"""报告：Observed issues（最显著的 3~6 条）+ Summary（一段话），以及逐字高亮 HTML、明细表。"""
from __future__ import annotations

import base64
import html

from .analyzer import Issue, Report, mmss
from .pinyin_like import pretty

MAX_ITEMS, MIN_ITEMS = 6, 3
NOTABLE = 0.5            # 证据强度 ≥ 此值才算"明显"；不足 3 条时再从次强的里补

EN = {
    "aspiration": 'has heavy aspiration on the onset, sounding like "{like}"',
    "extra_onset": 'gains an extra "{onset}" onset, sounding like "{like}"',
    "rhotic": 'picks up an "er" (retroflex) coloring, sounding like "{like}"',
    "initial": 'has the wrong initial consonant, sounding like "{like}"',
    "nasal": 'confuses the front/back nasal ending, sounding like "{like}"',
    "medial_drop": 'drops the medial "{glide_py}", sounding like "{like}"',
    "vowel": 'has a distorted vowel, sounding like "{like}"',
    "tone": 'is read with the wrong tone, sounding like "{like}"',
    "unclear": "is slurred and unclear",
    "swallowed": "is swallowed and barely audible",
    "omitted": "is skipped",
    "asr": 'is mispronounced as "{like}"',
    "asr_missing": "is barely intelligible",
    "asr_disagree": 'is ambiguous and can be heard as "{like}"',
    "harsh": "has harsh, piercing brightness",
    "sibilance": "has harsh sibilance",
    "noise": "has a noticeable noisy / breathy quality",
    "plosive": "has a plosive pop",
    "clipping": "is clipped and distorted",
    "volume_drop": "has an abrupt volume drop",
    "volume_spike": "has an abrupt volume spike",
    "click": "has a click artifact",
    # 英文专用
    "sub": 'is mispronounced, sounding like "{like}"',
    "final_drop": 'drops the final "{gone}" sound, sounding like "{like}"',
    "stress": "has misplaced word stress",
    "extra_sound": 'has an extra sound at the onset, sounding like "{like}"',
}
_GLIDE_PY = {"w": "u", "j": "i", "ɥ": "ü"}
_MERGEABLE = {"asr", "asr_disagree", "swallowed", "omitted", "unclear", "asr_missing"}
_CAT_NAME = {"harsh": "harsh brightness", "sibilance": "harsh sibilance", "noise": "breathiness/noise",
             "plosive": "plosive pops", "clipping": "clipping", "volume_drop": "volume drops",
             "volume_spike": "volume spikes", "gap_noise": "background noise bursts",
             "click": "click artifacts", "reverb": "reverberation"}


def _sep(r: Report) -> str:
    """中文字之间不加空格，英文词之间加空格。"""
    return " " if getattr(r, "lang", "zh") == "en" else ""


def _disp(r: Report, py: str) -> str:
    """字下面显示的读音：中文显示带调拼音，英文显示 IPA。"""
    return py if getattr(r, "lang", "zh") == "en" else pretty(py)


def _ts(t: float) -> str:
    t = int(max(0.0, t))
    return f"{t}s" if t < 60 else f"{t // 60}:{t % 60:02d}"


def _en(r: Report, it: Issue) -> str:
    if it.kind == "pause":
        return f'{_ts(it.t)} unnatural pause after "{it.extra.get("after", "")}"'
    if it.kind == "extra":
        return f'{_ts(it.t)} an extra "{it.extra.get("heard_char", "")}" is inserted'
    if it.kind == "gap_noise":
        return f"{_ts(it.t)} a burst of background noise during the pause"
    if it.kind == "reverb":
        return f'{_ts(it.t)} noticeable reverberation tail after "{it.extra.get("after", "")}"'
    if it.kind == "click" and it.extra.get("in_pause"):
        return f'{_ts(it.t)} click artifact in the pause after "{it.extra.get("after", "")}"'
    c = r.chars[it.char_idx]
    n = it.extra.get("span", 1)
    chars = _sep(r).join(x.char for x in r.chars[it.char_idx:it.char_idx + n])
    where = f'"{chars}" in "{c.word}"' if len(c.word) > len(chars) else f'"{chars}"'
    tpl = EN.get(it.kind, "has a pronunciation issue")
    if "{like}" in tpl and not it.like:
        tpl = tpl.split(", sounding like")[0].split(' "{like}"')[0].replace(" as", "").strip()
    text = tpl.format(like=it.like, onset=it.extra.get("onset", ""), gone=it.extra.get("gone", ""),
                      glide_py=_GLIDE_PY.get(it.extra.get("glide", ""), ""))
    text = text.replace('"/', "/").replace('/"', "/")      # IPA 不加引号：sounding like /fɹi/
    return f"{_ts(it.t)} {where} {text}"


def candidates(r: Report) -> list[Issue]:
    """全部候选问题（已去重、合并），按证据强度从高到低。
    同一个字的发音问题/音频问题各只取最强的一条。"""
    best: dict = {}
    for it in r.issues:
        key = (it.char_idx, it.cat) if it.char_idx is not None and it.cat != "pause" else (id(it),)
        if key not in best or it.sev > best[key].sev:
            best[key] = it
    # 同一个字有多条发音证据时，若识别模型给出了整个音节听成什么（如 jīn → míng），
    # 用它来描述最完整；强度取该字所有发音证据里最强的
    for key, it in list(best.items()):
        if len(key) == 2 and key[1] == "pron" and it.kind != "asr":
            asr_it = next((i for i in r.chars[key[0]].issues if i.kind == "asr" and i.sev >= 0.6), None)
            if asr_it:
                best[key] = Issue(asr_it.t, "asr", it.sev, asr_it.zh, "pron", asr_it.char_idx,
                                  asr_it.like, asr_it.extra)
    # 同一个词里相邻几个字是同一种问题（如「一紧」整体被读成「理解」）→ 合并成一条，免得占多个名额
    merged, used = [], set()
    items = sorted(best.values(), key=lambda i: (i.char_idx if i.char_idx is not None else 1e9, i.t))
    for k, it in enumerate(items):
        if id(it) in used:
            continue
        group = [it]
        if it.char_idx is not None and it.cat == "pron" and it.kind in _MERGEABLE:
            for nx in items[k + 1:]:
                last = group[-1]
                gap = r.chars[nx.char_idx].start - r.chars[last.char_idx].end if nx.char_idx is not None else 9
                if (nx.char_idx == last.char_idx + 1 and nx.cat == "pron" and nx.kind == it.kind
                        and gap < 0.25):
                    group.append(nx)
                    used.add(id(nx))
                else:
                    break
        if len(group) > 1:
            it = Issue(group[0].t, it.kind, max(g.sev for g in group), "；".join(g.zh for g in group),
                       "pron", group[0].char_idx, " ".join(g.like for g in group if g.like),
                       {**group[0].extra, "span": len(group)})
        merged.append(it)
    return sorted(merged, key=lambda i: -i.sev)


def default_choice(ranked: list[Issue]) -> list[Issue]:
    """默认写进报告的 3~6 条。"""
    # SOP 分别评价发音、自然度（停顿）、音频质量三个维度：先保证每个维度里最显著的一条
    # （须达到"明显"）能进报告，剩下的名额再按证据强度从高到低补
    dims = {"pron": ("pron", "extra"), "pause": ("pause",), "audio": ("audio",)}
    chosen = []
    for cats in dims.values():
        top = next((i for i in ranked if i.cat in cats and i.sev >= NOTABLE), None)
        if top is not None:
            chosen.append(top)
    for i in ranked:
        if len(chosen) >= MAX_ITEMS or i.sev < NOTABLE:
            break
        if i not in chosen:
            chosen.append(i)
    for i in ranked:
        if len(chosen) >= MIN_ITEMS:
            break
        if i not in chosen:
            chosen.append(i)
    return chosen


def select(r: Report) -> list[Issue]:
    """挑最显著的 3~6 条（按时间排序）。"""
    return sorted(default_choice(candidates(r)), key=lambda i: i.t)


def _summary(r: Report, chosen: list[Issue]) -> str:
    pron = [i for i in chosen if i.cat in ("pron", "extra")]
    audio = [i for i in chosen if i.cat == "audio"]
    pause = [i for i in chosen if i.cat == "pause"]
    strong_pron = [i for i in pron if i.sev >= 0.6]

    first = []
    first.append("Overall, the speech is clear and intelligible" if len(strong_pron) <= 2
                 else "Overall, the speech is intelligible")
    first.append("with steady, natural pacing" if not pause else "with mostly natural pacing")
    s1 = " ".join(first) + (", and the audio is clean." if not audio else ".")

    def join(xs):
        return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]

    weak = all(i.sev < NOTABLE for i in chosen)
    adj = "minor, borderline" if weak else "noticeable"
    parts = []
    if pron:
        parts.append(f"{'a few' if len(pron) <= 3 else 'several'} {adj} pronunciation flaws")
    if audio:
        kinds = []
        for i in audio:
            n = _CAT_NAME.get(i.kind, i.kind)
            if n not in kinds:
                kinds.append(n)
        parts.append(f"{'subtle' if weak else 'localized'} audio artifacts such as {join(kinds[:3])}")
    if pause:
        parts.append("an awkward pause that breaks the flow" if len(pause) == 1 else "some awkward pauses")
    if not parts:
        return s1 + " No significant issues were detected."
    body = parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + ", along with " + parts[-1]
    tail = "which are worth a closer listen" if weak else "which detract from the overall quality"
    return f"{s1} However, the clip is affected by {body}, {tail}."


def sop_text(r: Report, chosen: list[Issue] | None = None, texts: dict | None = None) -> str:
    """chosen：要写进报告的问题（默认自动挑 3~6 条）；texts：{id(问题): 用户改过的英文表述}。"""
    chosen = sorted(chosen, key=lambda i: i.t) if chosen is not None else select(r)
    texts = texts or {}
    lines = ["Observed issues:", ""]
    lines += [f"* {texts.get(id(i)) or _en(r, i)}" for i in chosen] or ["* No noticeable issues"]
    lines += ["", f"Summary: {_summary(r, chosen)}"]
    notes = []
    if r.auto_script and getattr(r, "lang", "zh") == "en":
        notes.append("未提供原文：英文识别模型会把读错的词照实转写（如 three 读成 free 就识别成 free），"
                     "以它为原文对照时基本查不出读错，只能查音质和停顿。请填写原文后重新检测。")
    elif r.auto_script:
        notes.append("未提供原文，以自动识别结果为原文对照；读成另一个通顺的词这类错误可能查不出，"
                     "可在原文框改正识别结果后重新检测。")
    notes += r.warnings
    if r.noise_floor is not None and r.noise_floor > -50:
        notes.append(f"录音环境底噪约 {r.noise_floor:.0f} dB（稳定底噪，已忽略）。")
    if notes:
        lines += ["", "（注：" + " ".join(notes) + "）"]
    return "\n".join(lines)


# ------------------------------------------------------------------ 逐字高亮 + 点击播放
_COLORS = {"ok": "#1f9d55", "warn": "#d97706", "error": "#dc2626"}


def audio_data_uri(path: str) -> str:
    """把音频转成 16k 单声道 wav 并内嵌到页面里（点字播放用）。"""
    from .analyzer import _to_wav16k
    import os
    wav, _, _ = _to_wav16k(path)
    try:
        data = open(wav, "rb").read()
    finally:
        os.remove(wav)
    return "data:audio/wav;base64," + base64.b64encode(data).decode()


def char_html(r: Report, audio_uri: str = "", chosen: list[Issue] | None = None) -> str:
    chosen_list = chosen if chosen is not None else select(r)
    # 被选中的问题可能是合并出来的新对象，按（字下标, 类别）判断该字是否进了报告
    chosen_keys = {(i.char_idx + k, i.cat) for i in chosen_list if i.char_idx is not None
                   for k in range(i.extra.get("span", 1))}
    cells = []
    for c in r.chars:
        tip = [f"{mmss(c.start)}–{mmss(c.end)}", f"应读 {_disp(r, c.pinyin)}" if c.pinyin else "",
               f"听到的音素 /{c.heard_ipa}/" if c.heard_ipa else "",
               f"发音得分 {c.prob:.0%}"]
        tip += [f"[{i.sev:.0%}] {i.zh}" + (f"（像 {i.like}）" if i.like else "") for i in
                sorted(c.issues, key=lambda i: -i.sev)]
        col = _COLORS[c.level]
        star = any((c.idx, cat) in chosen_keys for cat in ("pron", "audio", "pause", "extra"))
        underline = "border-bottom:3px dotted #7c3aed;" if c.audio_issues else ""
        ring = "outline:2px solid #2563eb;" if star else ""
        s, e = max(0.0, c.start - 0.08), c.end + 0.12
        cells.append(
            f'<span class="qc-ch" data-s="{s:.3f}" data-e="{e:.3f}" '
            f'title="{html.escape(chr(10).join(t for t in tip if t))}" '
            f'style="display:inline-block;margin:3px;padding:4px 6px;border-radius:6px;'
            f'background:{col}22;color:{col};font-size:{"19px" if r.lang == "en" else "26px"};{underline}{ring}cursor:pointer">'
            f'{html.escape(c.char)}<div style="font-size:11px;color:#666;text-align:center">'
            f'{html.escape(_disp(r, c.pinyin))}</div></span>')
    player = (f'<audio id="qc-audio" src="{audio_uri}" preload="auto"></audio>' if audio_uri else "")
    legend = ('<div style="font-size:13px;color:#555;margin-top:8px">'
              '<b>点击任意字可单独播放该字</b>（可在下方选慢速）　'
              '<span style="color:#1f9d55">■ 正常</span>　<span style="color:#d97706">■ 存疑</span>　'
              '<span style="color:#dc2626">■ 读错</span>　'
              '<span style="outline:2px solid #2563eb">蓝框</span> = 写进报告的问题　'
              '<span style="border-bottom:3px dotted #7c3aed">紫色下划线</span> = 音频问题'
              '　（鼠标悬停看详情）</div>')
    return player + '<div style="line-height:1.2">' + "".join(cells) + "</div>" + legend


_CAT_ZH = {"pron": "发音", "audio": "音质", "pause": "停顿", "extra": "多读"}


def issue_span(r: Report, it: Issue) -> tuple[float, float]:
    """播放这个问题时的时间段（含前后各一点余量）。"""
    if it.char_idx is not None and it.cat != "pause":
        n = it.extra.get("span", 1)
        cs = r.chars[it.char_idx:it.char_idx + n]
        return max(0.0, cs[0].start - 0.08), cs[-1].end + 0.12
    if it.cat == "pause" and it.char_idx is not None:   # 停顿：播放停顿前后的两个字
        a = r.chars[it.char_idx]
        b = r.chars[min(it.char_idx + 1, len(r.chars) - 1)]
        return max(0.0, a.start - 0.1), b.end + 0.1
    return max(0.0, it.t - 0.3), it.t + 0.8


def issue_rows(r: Report, cands: list[Issue], chosen: list[Issue]) -> list[list]:
    """逐条问题明细（只列有问题的）：[写进报告, 播放, 时间, 字, 类别, 问题, 听起来像, 证据强度, 英文表述]"""
    ids = {id(i) for i in chosen}
    rows = []
    for it in cands:
        s, e = issue_span(r, it)
        if it.char_idx is not None and it.cat != "pause":
            n = it.extra.get("span", 1)
            ch = _sep(r).join(c.char for c in r.chars[it.char_idx:it.char_idx + n])
        elif it.cat == "pause":
            ch = it.extra.get("after", "")
        elif it.kind in ("click", "reverb"):
            ch = f'（{it.extra.get("after", "")}后）'
        else:
            ch = it.extra.get("heard_char", "")
        rows.append([id(it) in ids, f"▶ {s:.2f}–{e:.2f}", mmss(it.t), ch, _CAT_ZH.get(it.cat, it.cat),
                     it.zh, it.like, round(it.sev, 2), _en(r, it)])
    return rows


ISSUE_HEADERS = ["写进报告", "▶ 播放（点这一行）", "时间", "字", "类别", "问题", "听起来像", "证据强度", "英文表述（可修改）"]
ISSUE_TYPES = ["bool", "str", "str", "str", "str", "str", "str", "number", "str"]
