"""英文主流程：逐词发音判断 + 逐词音质检测 + 停顿 + 整段伪影扫描。

与中文版（analyzer.py）同一套框架和证据强度体系，区别只在语言相关的部分：
- 单位是「词」（CharResult.char 存的是一个英文词）
- 没有声调，改查重音（stress）
- 音素对比用英文规则：辅音替换（th→s/f、v→b…）、词尾辅音丢失、元音变化、多出来的音
- 「听起来像」用 IPA 表示；识别模型听成了别的词时直接给出那个词（如 sounds like "box"）
- 识别用 SenseVoice（Paraformer 只支持中文）
"""
from __future__ import annotations

import difflib
import os

import numpy as np
import soundfile as sf

from . import acoustics, asr, phonecheck
from .analyzer import (DEFAULT_PRON, MIN_SEV, TONE_RELIABILITY, AUDIO_ZH, CharResult, Issue, Report,
                       _find_pauses, _scan_artifacts, _scorer, _to_wav16k)

_FILLERS = {"um", "uh", "er", "erm", "hmm", "mm", "ah", "oh"}
_PLOSIVE_IPA = ("p", "b", "t", "d", "k", "g", "tʃ", "dʒ")
# 只算真正的咝音（s z sh zh ch j）；th/f/v 是弱擦音，能量低，不和它们一组
_SIBILANT_IPA = ("s", "z", "ʃ", "ʒ", "tʃ", "dʒ")


def _add(c: CharResult, kind: str, sev: float, zh: str, like: str = "", cat: str = "pron", **extra):
    if sev >= MIN_SEV:
        c.issues.append(Issue(c.start, kind, float(min(1.0, sev)), zh, cat, c.idx, like, extra))


def _trim_script_en(script: str, heard: list[str]) -> tuple[str, str, str]:
    """原文比音频多（开头/结尾没读）时裁掉，避免强行对齐。"""
    ms = list(asr._EN_WORD.finditer(script))
    words = [m.group(0).lower() for m in ms]
    if len(words) < 3 or len(heard) < 2:
        return script, "", ""
    sm = difflib.SequenceMatcher(a=words, b=heard, autojunk=False)
    blocks = [b for b in sm.get_matching_blocks() if b.size >= 2]
    if not blocks:
        return script, "", ""
    first, last = blocks[0].a, blocks[-1].a + blocks[-1].size - 1
    # 只有识别结果在那个位置也几乎没有词时，才算"没读"；
    # 否则是读错了（如结尾 bought very nice → bow berry nice），不能裁掉
    head_heard = blocks[0].b
    tail_heard = len(heard) - (blocks[-1].b + blocks[-1].size)
    if first <= 2 or head_heard > 0.3 * first:
        first = 0
    tail_script = len(words) - 1 - last
    if tail_script <= 2 or tail_heard > 0.3 * tail_script:
        last = len(words) - 1
    a, b = ms[first].start(), ms[last].end()
    while b < len(script) and not script[b].isalnum() and not script[b].isspace():
        b += 1
    return script[a:b], script[:a].strip(), script[b:].strip()


def analyze_en(audio_path: str, script: str, use_asr: bool = True, strictness: float = 0.5,
               pron_thresh: dict | None = None, audio_thresh: dict | None = None,
               device: str = "cpu") -> Report:
    th = {**DEFAULT_PRON, **(pron_thresh or {})}
    wav16, y, sr = _to_wav16k(audio_path)
    try:
        warns: list[str] = []
        # ---- 0. 识别（SenseVoice 英文）----
        heard_text = asr.recognize_alt(wav16, device=device, language="en")
        heard_words = asr.en_words(heard_text)
        auto = not (script or "").strip()
        if auto:
            if not heard_text:
                raise ValueError("英文自动识别需要 SenseVoice 模型（未找到），或者请填写原文")
            script = heard_text
        else:
            script, h, t = _trim_script_en(script, heard_words)
            for where, s in (("开头", h), ("结尾", t)):
                if s:
                    warns.append(f"原文{where}「{s[:30]}{'…' if len(s) > 30 else ''}」在音频中没有读到，已跳过")

        scorer = _scorer(device, "en")
        res = scorer.score(wav16, script, strictness=strictness)
        d = res.to_dict()

        # ---- 1. 逐词结果 ----
        chars: list[CharResult] = []
        exp_phones: list[list[str]] = []
        for wi, w in enumerate(d["words"]):
            ph = w.get("phones") or []
            ipa = [p["ipa"] for p in ph]
            c = CharResult(idx=wi, char=w["text"], start=w["start"], end=w["end"], word=w["text"],
                           pinyin="/" + "".join(ipa) + "/" if ipa else "", prob=w["prob"])
            if ph:
                wp = min(ph, key=lambda p: p["prob"])
                c.min_phone, c.worst_ipa = float(wp["prob"]), wp["ipa"]
            c._plosive = bool(ipa) and ipa[0].startswith(_PLOSIVE_IPA)
            if w.get("omitted"):
                _add(c, "omitted", 0.9, "漏读")
            chars.append(c)
            exp_phones.append(ipa)
        skip = {c.idx for c in chars if c.char.lower() in _FILLERS}

        # Pronunciada 自己确认的错误
        for it in res.coaching():
            k = it.get("word_index")
            if k is None or k >= len(chars) or k in skip or it["kind"] == "mispronounced_word":
                continue
            c = chars[k]
            sev = max(0.6, float(it.get("error_prob") or 0))
            e_, h_ = it.get("expected_ipa") or it.get("expected"), it.get("heard_ipa")
            if it["kind"] == "substitution" and h_:
                like = "/" + "".join(h_ if p == e_ else p for p in exp_phones[k]) + "/"
                _add(c, "sub", sev, f"/{e_}/ 读成了 /{h_}/", like, **{"from": e_, "to": h_})
            elif it["kind"] in ("substitution", "deletion") and it.get("position") == "final":
                _add(c, "final_drop", sev, f"词尾 /{e_}/ 没读清楚", gone=e_)
            elif it["kind"] in ("substitution", "deletion"):
                _add(c, "unclear", sev, f"/{e_}/ 读得不准")
            elif it["kind"] == "stress":
                _add(c, "stress", sev, "重音位置不对")

        # ---- 2. 实际听到的音 vs 应读的音 ----
        w16, _ = sf.read(wav16, dtype="float32")
        post = phonecheck.Posteriors(scorer, w16)
        findings, heard_ipa = phonecheck.check_en(post, exp_phones, [(c.start, max(c.end, c.start + 0.1)) for c in chars])
        for c, fs_, hh in zip(chars, findings, heard_ipa):
            c.heard_ipa = hh
            if c.idx in skip:
                continue
            for f in fs_:
                det = {k: v for k, v in f.detail.items() if k != "like"}
                _add(c, f.kind, f.sev, f.zh, f.detail.get("like", ""), **det)

        # 两个模型对"词尾辅音丢了"意见不一：音素识别器明明听到了这个音（或它的清化形式），证据减半
        for c in chars:
            for i in c.issues:
                g = i.extra.get("gone", "")
                if i.kind == "final_drop" and g and not i.like:
                    tail = c.heard_ipa[-len(g):] if c.heard_ipa else ""
                    if tail and (tail == g or tail == phonecheck._DEVOICE.get(g, g)):
                        i.sev *= 0.5
                        i.zh += "（音素识别器听到了这个音，证据减半）"

        # ---- 3. 打分偏低但没有更具体解释的词；以及重音 ----
        for wi, (c, w) in enumerate(zip(chars, d["words"])):
            if c.idx in skip:
                continue
            if not any(i.cat == "pron" for i in c.issues):
                sev = max(1 - c.min_phone, 1 - c.prob)
                if sev >= MIN_SEV:
                    _add(c, "unclear", sev, f"/{c.worst_ipa}/ 不清晰" if c.worst_ipa else "整体发音不准")
            for sy in w.get("syllables") or []:
                if sy.get("stress_prob") is not None and sy.get("stress_expected") == 1:
                    _add(c, "stress", TONE_RELIABILITY * (1 - sy["stress_prob"]), "重音位置可疑")
                    break

        # ---- 4. 识别模型交叉验证：听成了别的词 ----
        script_words = [m.group(0) for m in asr._EN_WORD.finditer(script)]
        extra_issues: list[Issue] = []
        if use_asr and not auto and heard_words and len(script_words) == len(chars):
            sm = difflib.SequenceMatcher(a=[w.lower() for w in script_words], b=heard_words, autojunk=False)
            for op, i1, i2, j1, j2 in sm.get_opcodes():
                if op == "replace":
                    for k in range(i2 - i1):
                        c = chars[i1 + k]
                        hw = heard_words[j1 + k] if j1 + k < j2 else None
                        c.asr_char = hw or ""
                        if hw and c.idx not in skip:
                            _add(c, "asr", 0.7, f"听成了「{hw}」", hw, heard_char=hw)
                elif op == "delete":
                    for k in range(i1, i2):
                        if k not in skip:
                            _add(chars[k], "asr_missing", 0.5, "识别结果中缺失这个词")
                elif op == "insert":
                    for j in range(j1, j2):
                        t = chars[min(i1, len(chars) - 1)].start if chars else 0.0
                        filler = heard_words[j] in _FILLERS
                        extra_issues.append(Issue(t, "extra", 0.35 if filler else 0.6, f"多读「{heard_words[j]}」",
                                                  cat="extra", extra={"heard_char": heard_words[j]}))

        # ---- 5. 停顿 ----
        punct = asr.en_punct_after(script)
        if len(punct) == len(chars):
            extra_issues += _find_pauses(chars, punct)

        # ---- 6. 逐词音质 + 整段伪影扫描 ----
        dur = len(y) / sr
        spans = []
        for i, c in enumerate(chars):
            e = max(c.end, c.start + 0.05)
            spans.append(acoustics.CharSpan(c.start, e, c.start + 0.3 * (e - c.start),
                                            bool(exp_phones[i]) and exp_phones[i][0].startswith(_SIBILANT_IPA)))
        feats = acoustics.analyze_chars(y, sr, spans, audio_thresh)
        for c, f in zip(chars, feats):
            for key, sev in f.issues:
                _add(c, key, sev, AUDIO_ZH.get(key, key), cat="audio")
        floor, gaps = acoustics.gap_noise(y, sr, spans)
        for s_, e_, db in gaps:
            extra_issues.append(Issue(s_, "gap_noise", 0.5, f"停顿中突然出现噪声（{db:.0f} dB）", cat="audio"))
        extra_issues += _scan_artifacts(y, sr, chars)

        # ---- 7. 录音在最后一个词中间被截断 ----
        if chars and chars[-1].end >= len(w16) / 16000 - 0.1:
            chars[-1].issues = [i for i in chars[-1].issues if i.cat != "pron"]
            warns.append(f"录音在「{chars[-1].char}」处结束（可能被截断），该词的发音未计入")

        for c in chars:
            ps = max((i.sev for i in c.issues if i.cat == "pron"), default=0)
            if ps >= th["err_sev"]:
                c.level = "error"
            elif c.sev >= th["warn_sev"]:
                c.level = "warn"

        warns += [str(w) for w in d.get("warnings") or []]
        all_issues = [i for c in chars for i in c.issues] + extra_issues
        return Report(script=script, duration=dur, overall=float(d["prob"]), chars=chars,
                      issues=all_issues, noise_floor=floor, warnings=warns, auto_script=auto, lang="en")
    finally:
        try:
            os.remove(wav16)
        except OSError:
            pass
