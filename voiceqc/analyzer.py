"""主流程：逐字发音判断 + 逐字声学问题检测 + 停顿。

所有来源的证据（Pronunciada 打分、实际听到的音素对比、识别模型、声学特征、停顿）
都统一成 Issue，并带一个 0~1 的「证据强度」sev（大致是"这个问题确实存在、听得出来"的概率）。
报告按证据强度在本段音频内排序，只挑最显著的几条 —— 不依赖某个绝对阈值。
"""
from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass, field
from functools import lru_cache

import librosa
import numpy as np
import soundfile as sf

from . import acoustics, artifacts, asr, phonecheck
from .pinyin_like import like as py_like, pretty as py_pretty

TONE_NAME = {1: "一声", 2: "二声", 3: "三声", 4: "四声", 5: "轻声"}

DEFAULT_PRON = {
    "warn_sev": 0.30,      # 证据强度 ≥ 此值 → 标为「存疑」（界面「发音灵敏度」）
    "err_sev": 0.60,       # 证据强度 ≥ 此值 → 标为「读错」
}
# 声调模型在连续自然语流里误报较多（协同发音会让声调变形），所以声调证据打对折
TONE_RELIABILITY = 0.5
MIN_SEV = 0.25
# 语气词的声调本来就不固定，不查发音
_INTERJECTIONS = set("嗯啊哦呃唉哈嘛呢吧啦呀哇噢喔哎诶欸")


@dataclass
class Issue:
    t: float                    # 时间（秒）
    kind: str                   # 见 report.EN_TEMPLATES
    sev: float                  # 证据强度 0~1
    zh: str                     # 中文描述
    cat: str = "pron"           # pron / audio / pause / extra
    char_idx: int | None = None
    like: str = ""              # 听起来像（带调拼音）
    extra: dict = field(default_factory=dict)


@dataclass
class CharResult:
    idx: int
    char: str
    start: float
    end: float
    word: str = ""              # 所在的词
    pinyin: str = ""            # 应读拼音（带声调数字）
    prob: float = 1.0           # Pronunciada 发音得分 0~1
    tone_expected: int | None = None
    tone_heard: int | None = None
    tone_prob: float | None = None
    min_phone: float = 1.0
    worst_ipa: str = ""
    heard_ipa: str = ""          # 实际听到的音素
    asr_char: str | None = None
    issues: list[Issue] = field(default_factory=list)
    level: str = "ok"            # ok / warn / error
    _rime_start: float | None = field(default=None, repr=False)
    _plosive: bool | None = field(default=None, repr=False)   # 以塞音/塞擦音开头（英文用；中文看拼音）

    @property
    def sev(self) -> float:
        return max((i.sev for i in self.issues), default=0.0)

    @property
    def pron_issues(self) -> list[str]:
        return [i.zh + (f"（听起来像 {i.like}）" if i.like else "") for i in self.issues if i.cat == "pron"]

    @property
    def audio_issues(self) -> list[str]:
        return [i.zh for i in self.issues if i.cat == "audio"]


@dataclass
class Report:
    script: str
    duration: float
    overall: float
    chars: list[CharResult]
    issues: list[Issue]                 # 全部候选问题（含停顿、多读、底噪等不属于单个字的）
    noise_floor: float | None
    warnings: list[str]
    auto_script: bool = False
    asr_alt: str = ""                   # 第二个识别模型的结果（自动识别模式）
    lang: str = "zh"                    # zh：单位是字；en：单位是词


def mmss(t: float) -> str:
    t = max(0.0, t)
    return f"{int(t // 60):02d}:{t % 60:04.1f}"


@lru_cache(maxsize=4)
def _scorer(device: str = "cpu", lang: str = "zh"):
    from pronunciada import Scorer
    return Scorer(lang, device=device)


def _to_wav16k(path: str) -> tuple[str, np.ndarray, int]:
    """读入任意格式音频；返回 (16k 单声道临时 wav 路径, 原采样率波形, 原采样率)。"""
    try:
        y, sr = librosa.load(path, sr=None, mono=True)
    except Exception:
        # m4a/aac/mp4 等 libsndfile 不支持的格式：用自带的 ffmpeg 解码
        import subprocess
        import imageio_ffmpeg
        sr = 44100
        raw = subprocess.run(
            [imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-i", path, "-f", "f32le",
             "-ac", "1", "-ar", str(sr), "-"], capture_output=True, check=True).stdout
        y = np.frombuffer(raw, dtype=np.float32).copy()
        if len(y) == 0:
            raise ValueError("无法解码该音频文件")
    y16 = librosa.resample(y, orig_sr=sr, target_sr=16000) if sr != 16000 else y
    fd, tmp = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    sf.write(tmp, y16, 16000, subtype="PCM_16")
    return tmp, y, sr


_INITIAL_IPA = {"p", "pʰ", "t", "tʰ", "k", "kʰ", "m", "n", "f", "l", "x", "h", "s", "ʂ", "ɕ",
                "ts", "tsʰ", "tʂ", "tʂʰ", "ʈʂ", "ʈʂʰ", "tɕ", "tɕʰ", "ʐ", "ɻ", "ʔ"}
_SIBILANT_PY = ("zh", "ch", "sh", "z", "c", "s", "j", "q", "x")


def _assign_phones(word: dict) -> list[list[dict]]:
    """把一个词的音素按时间分配给它的各个音节（按音素中点落在哪个音节里，否则取最近）。"""
    syls = word["syllables"]
    out = [[] for _ in syls]
    for p in word.get("phones") or []:
        mid = (p["start"] + p["end"]) / 2
        k = min(range(len(syls)), key=lambda i: 0 if syls[i]["start"] <= mid <= syls[i]["end"]
                else min(abs(mid - syls[i]["start"]), abs(mid - syls[i]["end"])))
        out[k].append(p)
    return out


def _char_spans(chars: list[CharResult], dur: float) -> list[acoustics.CharSpan]:
    """声学检测用的时间段：覆盖声母+韵母，过短的字向后扩展到下一个字（最多 0.25s）。"""
    spans = []
    for i, c in enumerate(chars):
        s, e = c.start, c.end
        nxt = chars[i + 1].start if i + 1 < len(chars) else dur
        if e - s < 0.12:
            e = min(max(nxt, e), s + 0.25)
        e = max(e, s + 0.03)
        rime = c._rime_start if c._rime_start is not None else s + 0.4 * (e - s)
        spans.append(acoustics.CharSpan(s, e, min(max(rime, s), e - 0.02),
                                        c.pinyin.startswith(_SIBILANT_PY)))
    return spans


def _trim_script(script: str, heard_chars: list[str]) -> tuple[str, str, str]:
    """原文比音频多的部分（开头/结尾没读）裁掉，避免强行对齐（会占用几十 GB 内存）。"""
    pos = [i for i, ch in enumerate(script) if asr._KEEP.match(ch)]
    sc = [script[i] for i in pos]
    if not sc or not heard_chars:
        return script, "", ""
    per_char, _ = asr.align(sc, heard_chars)
    eq = [k for k, x in enumerate(per_char) if x and x[0] == "equal"]
    if len(eq) < 2:
        return script, "", ""
    eqs = set(eq)
    first = next((k for k in eq if k + 1 in eqs), eq[0])
    last = next((k for k in reversed(eq) if k - 1 in eqs), eq[-1])
    # 只有识别结果在那个位置也几乎没有字时，才算"没读"；否则是读错了，不能裁掉
    head_heard = per_char[first][2] or 0
    tail_heard = len(heard_chars) - 1 - (per_char[last][2] or 0)
    if first <= 3 or head_heard > 0.3 * first:
        first = 0
    if last >= len(sc) - 4 or tail_heard > 0.3 * (len(sc) - 1 - last):
        last = len(sc) - 1
    a, b = pos[first], pos[last] + 1
    while b < len(script) and not asr._KEEP.match(script[b]) and b - pos[last] < 3:
        b += 1
    return script[a:b], script[:a].strip(), script[b:].strip()


def _punct_after(script: str) -> list[str]:
    out = []
    for i, ch in enumerate(script):
        if asr._KEEP.match(ch):
            j, p = i + 1, ""
            while j < len(script) and not asr._KEEP.match(script[j]):
                p += script[j]
                j += 1
            out.append(p.strip())
    return out


_PUNCT_GROUP = {"，": "，", ",": "，", "、": "、", "。": "。", ".": "。", "！": "。", "？": "。",
                "!": "。", "?": "。", "；": "；", ";": "；", "：": "：", ":": "："}
MAX_PAUSE = 3.0


def _find_pauses(chars: list[CharResult], punct: list[str]) -> list[Issue]:
    """不自然停顿。参照物取本段音频自己的停顿习惯（同类标点处的中位数），不用绝对时长：
    - 无标点处停顿 ≥ 0.3s
    - 某处停顿 > 参照的 1.5 倍（有标点）/ 1.8 倍（无标点，分不清句末，放宽），且 ≥ 0.6s
    - 无标点时：1~3 个字被前后两个长停顿孤立出来"""
    gaps = []
    for i in range(len(chars) - 1):
        g = chars[i + 1].start - chars[i].end
        p = punct[i] if i < len(punct) else ""
        grp = next((_PUNCT_GROUP[ch] for ch in p if ch in _PUNCT_GROUP), "" if not p else "，")
        gaps.append((i, g, grp))
    has_punct = any(grp for _, _, grp in gaps)
    med = {}
    for grp in {g for _, _, g in gaps if g}:
        vals = [g for _, g, gg in gaps if gg == grp and g > 0.1]
        if len(vals) >= 3:
            med[grp] = float(np.median(vals))
    real = [g for _, g, _ in gaps if 0.25 <= g <= MAX_PAUSE]
    med_all = float(np.median(real)) if len(real) >= 3 else None

    def mk(i, g, ratio, zh):
        # 通过了停顿规则就已经是"明显"（0.5），超出参照越多越强
        a = chars[i]
        return Issue(a.end, "pause", float(min(0.9, 0.5 + 0.25 * ratio)), zh, cat="pause",
                     char_idx=i, extra={"after": a.word or a.char, "gap": g})

    out, flagged = [], set()
    for i, g, grp in gaps:
        if g > MAX_PAUSE:
            continue
        a, b = chars[i], chars[i + 1]
        if has_punct and not grp and g >= 0.30:
            out.append(mk(i, g, g / 0.3 - 1, f"「{a.char}」和「{b.char}」之间句中停顿 {g:.1f} 秒（无标点处不应停顿）"))
            flagged.add(i)
        elif has_punct and grp in med and g >= 0.6 and g > 1.5 * med[grp]:
            out.append(mk(i, g, g / med[grp] - 1.5, f"「{a.char}」后停顿过长 {g:.1f} 秒（同类标点处一般 {med[grp]:.1f} 秒）"))
            flagged.add(i)
        elif not has_punct and med_all and g >= 0.6 and g > 1.8 * med_all:
            out.append(mk(i, g, g / med_all - 1.8, f"「{a.char}」后停顿过长 {g:.1f} 秒（本段停顿一般 {med_all:.1f} 秒）"))
            flagged.add(i)
    if not has_punct:
        long_gap = sorted(i for i, g, _ in gaps if 0.6 <= g <= MAX_PAUSE)
        for x, y_ in zip(long_gap, long_gap[1:]):
            if 1 <= y_ - x <= 3 and x not in flagged and y_ not in flagged:
                word = "".join(c.char for c in chars[x + 1:y_ + 1])
                out.append(mk(y_, gaps[y_][1], 0.0,
                              f"「{word}」前后都停顿很久（{gaps[x][1]:.1f} 秒 / {gaps[y_][1]:.1f} 秒），被孤立出来"))
    return out


def _add(c: CharResult, kind: str, sev: float, zh: str, like: str = "", cat: str = "pron", **extra):
    if sev >= MIN_SEV:
        c.issues.append(Issue(c.start, kind, float(min(1.0, sev)), zh, cat, c.idx, like, extra))


def analyze(audio_path: str, script: str, use_asr: bool = True,
            strictness: float = 0.5, pron_thresh: dict | None = None,
            audio_thresh: dict | None = None, device: str = "cpu", lang: str = "zh") -> Report:
    if lang == "en":
        from .analyzer_en import analyze_en
        return analyze_en(audio_path, script, use_asr, strictness, pron_thresh, audio_thresh, device)
    th = {**DEFAULT_PRON, **(pron_thresh or {})}
    wav16, y, sr = _to_wav16k(audio_path)
    try:
        warns: list[str] = []
        # ---- 0. 识别：自动生成原文 / 裁掉没读的原文 / 交叉验证 ----
        auto = not (script or "").strip()
        alt_text = ""
        if asr.SINGLE_ASR:
            # 省内存模式（小内存服务器）：只用 SenseVoice 一个识别模型（中英文共用），不加载 Paraformer。
            # 不需要识别模型给的时间戳：时间都来自 Pronunciada 的对齐
            sv = asr.recognize_alt(wav16, device=device)
            heard = [(ch, None, None) for ch in asr.clean_chars(asr.normalize_text(sv))]
            heard_chars = [h[0] for h in heard]
            if auto:
                script = sv
        else:
            heard = asr.recognize(wav16, device=device)
            heard_chars = [h[0] for h in heard]
        if auto and not asr.SINGLE_ASR:
            # 两个识别模型都跑：SenseVoice 文字准确率更高，作为原文；Paraformer 的结果用来找分歧
            sv = asr.recognize_alt(wav16, device=device)   # 没装 SenseVoice 时为空
            script = sv or "".join(heard_chars)
            alt_text = "".join(heard_chars) if sv else ""
        if auto:
            if not script:
                raise ValueError("没有识别出任何文字，请确认音频里有中文语音")
        script = asr.normalize_text(script)
        if not auto:
            script, skip_head, skip_tail = _trim_script(script, heard_chars)
            for where, s in (("开头", skip_head), ("结尾", skip_tail)):
                if s:
                    warns.append(f"原文{where}「{s[:20]}{'…' if len(s) > 20 else ''}」在音频中没有读到，已跳过")

        scorer = _scorer(device)
        res = scorer.score(wav16, script, strictness=strictness)
        d = res.to_dict()
        script_chars = asr.clean_chars(script)
        py_list = asr.pinyin(script_chars)

        # ---- 1. Pronunciada：逐字结果 ----
        chars: list[CharResult] = []
        exp_phones: list[list[str]] = []
        phone_spans: list[list[dict]] = []
        syl_key = {}
        for wi, w in enumerate(d["words"]):
            for si, (sy, ph) in enumerate(zip(w["syllables"], _assign_phones(w))):
                st = min([sy["start"]] + [p["start"] for p in ph])
                en = max([sy["end"]] + [p["end"] for p in ph])
                c = CharResult(idx=len(chars), char=sy["text"], start=st, end=en, word=w["text"],
                               prob=sy["prob"], tone_expected=sy["tone_expected"],
                               tone_heard=sy["tone_heard"], tone_prob=sy["tone_prob"])
                if ph:
                    wp = min(ph, key=lambda p: p["prob"])
                    c.min_phone, c.worst_ipa = float(wp["prob"]), wp["ipa"]
                vow = [p["start"] for p in ph if p["ipa"] not in _INITIAL_IPA]
                c._rime_start = vow[0] if vow else None
                if w.get("omitted"):
                    _add(c, "omitted", 0.9, "漏读")
                syl_key[(wi, si)] = len(chars)
                chars.append(c)
                exp_phones.append([p["ipa"] for p in ph])
                phone_spans.append(ph)
        aligned = len(chars) == len(py_list)
        if aligned:
            for c, p in zip(chars, py_list):
                c.pinyin = p
        skip = {c.idx for c in chars if c.char in _INTERJECTIONS}

        # Pronunciada 自己确认的错误（经过校准和门控）
        for it in res.coaching():
            k = syl_key.get((it.get("word_index"), it.get("syllable_index")))
            if k is None or k in skip:
                continue
            c = chars[k]
            sev = max(0.6, float(it.get("error_prob") or 0))
            if it["kind"] == "tone":
                _add(c, "tone", sev, f"声调错误：应为{TONE_NAME.get(it.get('expected'))}，"
                                     f"读成了{TONE_NAME.get(it.get('heard'))}",
                     py_like(c.pinyin, "tone", {}, it.get("heard")), heard_tone=it.get("heard"))
            elif it["kind"] in ("substitution", "deletion"):
                e_ = it.get("expected_ipa")
                h_ = it.get("heard_ipa") or (it.get("gate") or {}).get("candidate")
                if it.get("position") == "initial" and h_:
                    _add(c, "initial", sev, f"声母 /{e_}/ 听起来像 /{h_}/",
                         py_like(c.pinyin, "initial", {"to": h_}), to=h_)
                else:
                    _add(c, "unclear", sev, f"音素 /{e_}/ " + (f"读成了 /{h_}/" if h_ else "缺失"))

        # ---- 2. 实际听到的音 vs 应读的音（后验概率证据）----
        w16, _ = sf.read(wav16, dtype="float32")
        post = phonecheck.Posteriors(scorer, w16)
        spans_t = [(c.start, max(c.end, c.start + 0.08)) for c in chars]
        findings, heard_ipa = phonecheck.check(post, exp_phones, spans_t)
        for c, fs_, hh in zip(chars, findings, heard_ipa):
            c.heard_ipa = hh
            if c.idx in skip:
                continue
            for f in fs_:
                _add(c, f.kind, f.sev, f.zh, py_like(c.pinyin, f.kind, f.detail), **f.detail)

        # ---- 3. 打分偏低但没有更具体解释的字：指出最差的音素听起来像什么 ----
        for c, ph in zip(chars, phone_spans):
            if c.idx in skip or any(i.cat == "pron" for i in c.issues):
                continue
            sev_phone, sev_char = 1 - c.min_phone, 1 - c.prob
            if max(sev_phone, sev_char) >= MIN_SEV:
                wp = min(ph, key=lambda p: p["prob"]) if ph else None
                if wp is not None:
                    alt, _ = phonecheck.competitor(post, wp["ipa"], wp["start"], wp["end"])
                    is_init = wp is ph[0] and wp["ipa"] in _INITIAL_IPA
                    sev = max(sev_phone, sev_char)
                    if is_init and alt == "ʰ" and "ʰ" not in wp["ipa"]:
                        # 不送气声母不清晰、且最强的竞争者是送气 → 就是送气过重
                        _add(c, "aspiration", sev, "声母送气过重", py_like(c.pinyin, "aspiration", {}))
                    else:
                        lk = py_like(c.pinyin, "initial", {"to": alt}) if is_init and alt else ""
                        _add(c, "unclear", sev,
                             f"音素 /{wp['ipa']}/ 不清晰" + (f"，更像 /{alt}/" if alt else ""), lk)
                else:
                    _add(c, "unclear", sev_char, "整体发音不准")
            if (c.tone_prob is not None and c.tone_heard != c.tone_expected):
                _add(c, "tone", TONE_RELIABILITY * (1 - c.tone_prob),
                     f"声调可疑：应为{TONE_NAME.get(c.tone_expected)}，听起来像{TONE_NAME.get(c.tone_heard)}",
                     py_like(c.pinyin, "tone", {}, c.tone_heard), heard_tone=c.tone_heard)

        # ---- 4. 识别模型交叉验证 ----
        report_issues: list[Issue] = []
        if use_asr and not auto:
            per_char, inserts = asr.align(script_chars, heard_chars)
            if len(per_char) == len(chars):
                for c, (op, hc, _) in zip(chars, per_char):
                    if op == "replace" and c.idx not in skip:
                        hp = asr.pinyin([hc])[0]
                        c.asr_char = hc
                        if hp != c.pinyin:   # 同音字不算错
                            seg_diff = hp.rstrip("12345") != c.pinyin.rstrip("12345")
                            _add(c, "asr", 0.7 if seg_diff else 0.35,
                                 f"识别为「{hc}」({py_pretty(hp)})", py_pretty(hp), heard_char=hc)
                    elif op == "delete":
                        c.asr_char = ""
                        _add(c, "asr_missing", 0.5, "识别结果中缺失此字")
                    else:
                        c.asr_char = hc
            for pos_, hc, j in inserts:
                filler = hc in _INTERJECTIONS
                # 有识别时间戳就用；省内存模式下没有，用插入位置后面那个字的时间
                t_ins = heard[j][1] if heard[j][1] is not None else chars[min(pos_, len(chars) - 1)].start
                report_issues.append(Issue(t_ins, "extra", 0.35 if filler else 0.6,
                                           f"多读「{hc}」", cat="extra", extra={"heard_char": hc}))
        if auto and alt_text:
            # 两个识别模型意见不一致的地方：要么识别出错，要么发音本身就含糊
            per_char, _ = asr.align(script_chars, asr.clean_chars(asr.normalize_text(alt_text)))
            if len(per_char) == len(chars):
                diffs = []
                for c, (op, hc, _) in zip(chars, per_char):
                    if op == "replace" and c.idx not in skip:
                        hp = asr.pinyin([hc])[0]
                        diffs.append(f"{c.char}/{hc}")
                        if hp.rstrip("12345") != c.pinyin.rstrip("12345"):
                            _add(c, "asr_disagree", 0.45, f"两个识别模型分歧：「{c.char}」/「{hc}」",
                                 py_pretty(hp), heard_char=hc)
                if diffs:
                    warns.append("两个识别模型不一致的字（请核对原文框）：" + "、".join(diffs))

        # ---- 5. 停顿 ----
        if aligned:
            report_issues += _find_pauses(chars, _punct_after(script))

        # ---- 6. 逐字声学检测（发音时的尖锐/沙哑/噪音等；稳定的录音底噪只作参考）----
        dur = len(y) / sr
        cspans = _char_spans(chars, dur)
        feats = acoustics.analyze_chars(y, sr, cspans, audio_thresh)
        for c, f in zip(chars, feats):
            for key, sev in f.issues:
                _add(c, key, sev, AUDIO_ZH.get(key, key), cat="audio")
        floor, gaps = acoustics.gap_noise(y, sr, cspans)
        for s_, e_, db in gaps:
            report_issues.append(Issue(s_, "gap_noise", 0.5, f"停顿中突然出现噪声（{db:.0f} dB）", cat="audio"))
        report_issues += _scan_artifacts(y, sr, chars)

        # ---- 7. 录音在最后一个字中间被截断时，这个字的发音问题不算 ----
        dur16 = len(w16) / 16000
        if chars and chars[-1].end >= dur16 - 0.15:
            k = len(chars) - 1
            while k > 0 and chars[k - 1].word == chars[-1].word:   # 整个最后一个词都算
                k -= 1
            for c in chars[k:]:
                c.issues = [i for i in c.issues if i.cat != "pron"]
            tail = "".join(c.char for c in chars[k:])
            warns.append(f"录音在「{tail}」处结束（可能被截断），这几个字的发音未计入")

        # ---- 8. 每个字的颜色等级 ----
        for c in chars:
            ps = max((i.sev for i in c.issues if i.cat == "pron"), default=0)
            if ps >= th["err_sev"]:
                c.level = "error"
            elif c.sev >= th["warn_sev"]:
                c.level = "warn"

        warns += [str(w) for w in d.get("warnings") or []]
        if not aligned:
            warns.append(f"原文去标点后 {len(script_chars)} 字，模型切分出 {len(chars)} 个音节，"
                         "数字/英文可能被展开读法，拼音对照和停顿检测已跳过。")
        all_issues = [i for c in chars for i in c.issues] + report_issues
        return Report(script=script, duration=dur, overall=float(d["prob"]), chars=chars,
                      issues=all_issues, noise_floor=floor, warnings=warns,
                      auto_script=auto, asr_alt=alt_text)
    finally:
        try:
            os.remove(wav16)
        except OSError:
            pass


AUDIO_ZH = {"harsh": "尖锐/刺耳", "sibilance": "齿音过重", "noise": "噪音/沙哑/气声",
            "plosive": "爆破音", "clipping": "削波/破音", "volume_drop": "音量骤降",
            "volume_spike": "音量突增"}


_PLOSIVE_PY = ("b", "p", "d", "t", "g", "k", "j", "q", "zh", "ch", "z", "c")


def _char_at(chars: list[CharResult], t: float) -> tuple[int, bool]:
    """时间 t 落在哪个字上；返回 (字下标（停顿里则为前一个字）, 是否在停顿里)。"""
    prev = 0
    for i, c in enumerate(chars):
        if c.start - 0.03 <= t <= max(c.end, c.start + 0.08) + 0.02:
            return i, False
        if c.start <= t:
            prev = i
    return prev, True


def _scan_artifacts(y, sr, chars: list[CharResult]) -> list[Issue]:
    """整段扫描的咔哒声、混响拖尾 → Issue。"""
    out = []
    if not chars:
        return out
    for e in artifacts.clicks(y, sr):
        i, in_pause = _char_at(chars, e.t)
        c = chars[i]
        # 塞音/塞擦音（b p d t g k j q zh ch z c）的除阻本身就是一个小爆破，
        # 落在这类字开头的尖峰只有特别强时才算咔哒声
        plosive = c._plosive if c._plosive is not None else c.pinyin.startswith(_PLOSIVE_PY)
        if not in_pause and plosive and e.t <= c.start + 0.08 and e.value < 50:
            continue
        sev = min(0.9, e.sev + (0.1 if in_pause else 0.0))
        where = f"「{c.char}」后的停顿里" if in_pause else f"「{c.char}」上"
        out.append(Issue(e.t, "click", sev, f"{where}有咔哒声（尖峰 {e.value:.0f} 倍）", cat="audio",
                         char_idx=None if in_pause else i,
                         extra={"after": c.word or c.char, "in_pause": in_pause, "char": c.char,
                                "word": c.word}))
    for e in artifacts.reverb_tails(y, sr):
        i, _ = _char_at(chars, max(0.0, e.t - 0.05))
        c = chars[i]
        out.append(Issue(e.t, "reverb", e.sev, f"「{c.word or c.char}」之后混响拖尾（衰减 {e.value:.2f} 秒）",
                         cat="audio", extra={"after": c.word or c.char}))
    return out
