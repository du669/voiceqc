"""根据发现的问题，推出「听起来像」的拼音（带声调符号），用于报告。"""
from __future__ import annotations

import re

_MARKS = {"a": "āáǎà", "e": "ēéěè", "i": "īíǐì", "o": "ōóǒò", "u": "ūúǔù", "ü": "ǖǘǚǜ"}
_INITIALS = ["zh", "ch", "sh", "b", "p", "m", "f", "d", "t", "n", "l", "g", "k", "h",
             "j", "q", "x", "r", "z", "c", "s", "y", "w"]
# IPA 声母 → 拼音声母
_IPA_INIT = {"p": "b", "pʰ": "p", "t": "d", "tʰ": "t", "k": "g", "kʰ": "k", "m": "m", "n": "n",
             "f": "f", "l": "l", "x": "h", "h": "h", "s": "s", "ʂ": "sh", "ɕ": "x", "ʐ": "r",
             "ts": "z", "tsʰ": "c", "ʈ": "zh", "ʈʂ": "zh", "ʈʂʰ": "ch", "tʂ": "zh", "tʂʰ": "ch",
             "tɕ": "j", "tɕʰ": "q", "ɻ": "r"}
# IPA 元音 → 拼音里的元音字母
_IPA_VOWEL = {"ɤ": "e", "ə": "e", "e": "e", "ɛ": "e", "œ": "e", "a": "a", "ɑ": "a", "æ": "a",
              "ɐ": "a", "i": "i", "ɪ": "i", "u": "u", "ʊ": "o", "o": "o", "ɔ": "o", "y": "ü", "ɨ": "i"}


def split(py: str) -> tuple[str, str, int]:
    """'zhi2' → ('zh', 'i', 2)"""
    m = re.match(r"([a-zü]+)(\d)?$", py.replace("v", "ü"))
    if not m:
        return "", py, 5
    body, tone = m.group(1), int(m.group(2) or 5)
    ini = next((i for i in _INITIALS if body.startswith(i)), "")
    return ini, body[len(ini):], tone


def _zero_initial_final(ini: str, fin: str) -> str:
    """把 y/w 开头的零声母写法还原成韵母（yin→in, wan→uan, yu→ü, ye→ie）。"""
    if ini == "y":
        if fin.startswith("u"):
            return "ü" + fin[1:]
        return fin if fin.startswith("i") else "i" + fin
    if ini == "w":
        return fin if fin.startswith("u") else "u" + fin
    return fin


def _spell(ini: str, fin: str) -> str:
    """声母 + 韵母 → 合法拼音写法（处理 y/w、ü 的写法）。"""
    if not ini:
        if fin.startswith("i"):
            return ("y" + fin) if fin in ("i", "in", "ing") else "y" + fin[1:]
        if fin.startswith("u"):
            return "w" + fin if fin == "u" else "w" + fin[1:]
        if fin.startswith("ü"):
            return "yu" + fin[1:]
        return fin
    if ini in ("j", "q", "x") and fin.startswith("ü"):
        fin = "u" + fin[1:]
    return ini + fin


def mark(py_body: str, tone: int) -> str:
    """'zhi', 2 → 'zhí'"""
    if tone not in (1, 2, 3, 4):
        return py_body
    s = py_body
    for v in ("a", "e"):
        if v in s:
            return s.replace(v, _MARKS[v][tone - 1], 1)
    if "ou" in s:
        return s.replace("o", _MARKS["o"][tone - 1], 1)
    for i in range(len(s) - 1, -1, -1):
        if s[i] in _MARKS:
            return s[:i] + _MARKS[s[i]][tone - 1] + s[i + 1:]
    return s


def pretty(py: str) -> str:
    ini, fin, tone = split(py)
    return mark(ini + fin, tone)


def like(py: str, kind: str, detail: dict, tone_heard: int | None = None) -> str:
    """根据问题类型推出听起来像的拼音。推不出来时返回空串。"""
    if not py:
        return ""
    ini, fin, tone = split(py)
    t = tone_heard or tone
    fin0 = _zero_initial_final(ini, fin) if ini in ("y", "w") else fin
    if ini in ("j", "q", "x") and fin0.startswith("u"):
        fin0 = "ü" + fin0[1:]   # ju/que/xun 里的 u 实为 ü
    base_ini = "" if ini in ("y", "w") else ini
    if kind == "aspiration":
        asp = {"zh": "ch", "z": "c", "j": "q", "b": "p", "d": "t", "g": "k"}.get(ini)
        return mark(_spell(asp, fin), t) if asp else ""
    if kind == "extra_onset":
        return mark(_spell(detail.get("onset", "n"), fin0), t)
    if kind == "rhotic":
        return mark("er", t)
    if kind == "initial":
        to = _IPA_INIT.get(detail.get("to", ""), "")
        return mark(_spell(to, fin0), t) if to else ""
    if kind == "nasal":
        if detail.get("to") == "ŋ" and fin.endswith("n"):
            return mark(_spell(base_ini, fin0 + "g"), t)
        if detail.get("to") == "n" and fin.endswith("ng"):
            return mark(_spell(base_ini, fin0[:-1]), t)
        return ""
    if kind == "medial_drop":
        g = {"w": "u", "j": "i", "ɥ": "ü"}.get(detail.get("glide", ""), "")
        if g and fin0.startswith(g) and len(fin0) > 1:
            return mark(_spell(base_ini, fin0[1:]), t)
        return ""
    if kind == "vowel":
        v = _IPA_VOWEL.get(detail.get("to", ""), "")
        if not v:
            return ""
        if fin0.endswith("ong"):
            new = fin0[:-3] + ("eng" if v == "e" else v + "ng")
        else:
            m = re.search(r"[aeiouü]+", fin0)
            if not m:
                return ""
            nuc = m.group(0)
            # 保留介音，只换主元音
            keep = nuc[:-1] if len(nuc) > 1 and nuc[0] in "iuü" else ""
            new = fin0[:m.start()] + keep + v + fin0[m.end():]
        return mark(_spell(base_ini, new), t)
    if kind == "tone":
        return mark(ini + fin, t)
    return ""
