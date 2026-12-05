"""FunASR Paraformer 中文识别：输出逐字文本 + 时间戳，并与原文逐字比对。"""
from __future__ import annotations

import difflib
import os
import re
from functools import lru_cache

from pypinyin import Style, lazy_pinyin

# 省内存模式：只用 SenseVoice 一个识别模型（中英文共用），不加载 Paraformer（约省 1GB 内存）。
# 小内存服务器上设环境变量 QC_SINGLE_ASR=1
SINGLE_ASR = os.environ.get("QC_SINGLE_ASR", "0") == "1"

_KEEP = re.compile(r"[一-鿿A-Za-z0-9]")


_DIG = "零一二三四五六七八九"


def _int2cn(n: int) -> str:
    if n == 0:
        return "零"
    out, units, big = [], ["", "十", "百", "千"], ["", "万", "亿", "万亿"]
    gi = 0
    while n > 0:
        n, g = divmod(n, 10000)
        if g:
            s, z = "", False
            for i, d in enumerate(f"{g:04d}"):
                if d == "0":
                    z = bool(s)
                else:
                    s += ("零" if z else "") + _DIG[int(d)] + units[3 - i]
                    z = False
            out.insert(0, s + big[gi])
            if g < 1000 and n > 0:
                out.insert(0, "零")
        gi += 1
    s = "".join(out).strip("零")
    return s[1:] if s.startswith("一十") else s  # 十二 而不是 一十二


def normalize_text(text: str) -> str:
    """把阿拉伯数字转成汉字读法（70亿→七十亿，3.5→三点五，50%→百分之五十），
    让原文和语音里实际读出的字一一对应。年份/编号（4 位以上且无单位）按位读。"""
    def pct(m):
        return "百分之" + num(m.group(1))

    def num(s):
        if "." in s:
            a, b = s.split(".", 1)
            return _int2cn(int(a)) + "点" + "".join(_DIG[int(d)] for d in b)
        return _int2cn(int(s))

    text = re.sub(r"(\d+(?:\.\d+)?)%", pct, text)
    text = re.sub(r"(\d{4})年", lambda m: "".join(_DIG[int(d)] for d in m.group(1)) + "年", text)
    text = re.sub(r"\d+(?:\.\d+)?", lambda m: num(m.group(0)), text)
    return text


def clean_chars(text: str) -> list[str]:
    """只保留汉字/字母/数字，去掉标点空格。"""
    return [c for c in text if _KEEP.match(c)]


def pinyin(chars: list[str]) -> list[str]:
    # 带声调数字，如 hang2；按整句转换，让多音字取语境读音
    return lazy_pinyin("".join(chars), style=Style.TONE3, neutral_tone_with_five=True,
                       errors=lambda x: list(x))


def _local_model_dir() -> str | None:
    """已下载过就直接用本地目录，避免每次联网检查（离线可用）。"""
    import glob
    import os
    root = os.environ.get("MODELSCOPE_CACHE", os.path.expanduser("~/.cache/modelscope"))
    hits = glob.glob(os.path.join(root, "models", "iic--speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch", "snapshots", "*"))
    hits = [h for h in hits if os.path.exists(os.path.join(h, "model.pt"))]
    return hits[0] if hits else None


@lru_cache(maxsize=1)
def _model(device: str = "cpu"):
    from funasr import AutoModel
    return AutoModel(model=_local_model_dir() or "paraformer-zh", device=device,
                     disable_update=True, log_level="ERROR")


def _alt_model_dir() -> str | None:
    import glob
    import os
    root = os.environ.get("MODELSCOPE_CACHE", os.path.expanduser("~/.cache/modelscope"))
    for pat in ("models/iic/SenseVoiceSmall", "models/iic--SenseVoiceSmall/snapshots/*",
                "hub/iic/SenseVoiceSmall", "hub/models/iic/SenseVoiceSmall"):
        for h in glob.glob(os.path.join(root, pat)):
            if os.path.exists(os.path.join(h, "model.pt")):
                return h
    return None


@lru_cache(maxsize=1)
def _alt_model(device: str = "cpu"):
    from funasr import AutoModel
    d = _alt_model_dir()
    return AutoModel(model=d, device=device, disable_update=True, log_level="ERROR") if d else None


def recognize_alt(wav_path: str, device: str = "cpu", language: str = "zh") -> str:
    """第二个识别模型（SenseVoice，与 Paraformer 结构不同）的文字结果，用于交叉比对。
    模型未下载时返回空串（不会在分析过程中触发下载）。"""
    m = _alt_model(device)
    if m is None:
        return ""
    res = m.generate(input=wav_path, language=language, use_itn=False)
    text = res[0]["text"] if res else ""
    return re.sub(r"<\|[^|]*\|>", "", text).strip()


def recognize(wav_path: str, device: str = "cpu") -> list[tuple[str, float, float]]:
    """返回 [(字, 起秒, 止秒)]。"""
    res = _model(device).generate(input=wav_path)[0]
    toks = res["text"].split()
    ts = res.get("timestamp") or []
    out = []
    for tok, (s, e) in zip(toks, ts):
        # 英文单词是一个 token；中文是单字
        out.append((tok, s / 1000.0, e / 1000.0))
    return out


def align(script: list[str], heard: list[str]):
    """把识别结果按字对齐到原文。
    返回与 script 等长的列表，每项为 (操作, 识别到的字或 None, heard 下标或 None)：
      equal / replace / delete（漏读），以及额外的 insert 列表（多读）。
    """
    sm = difflib.SequenceMatcher(a=script, b=heard, autojunk=False)
    per_char = [None] * len(script)
    inserts = []
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "equal":
            for k in range(i2 - i1):
                per_char[i1 + k] = ("equal", heard[j1 + k], j1 + k)
        elif op == "replace":
            n, m = i2 - i1, j2 - j1
            for k in range(n):
                if k < m:
                    per_char[i1 + k] = ("replace", heard[j1 + k], j1 + k)
                else:
                    per_char[i1 + k] = ("delete", None, None)
            for k in range(n, m):
                inserts.append((i2, heard[j1 + k], j1 + k))
        elif op == "delete":
            for k in range(i2 - i1):
                per_char[i1 + k] = ("delete", None, None)
        elif op == "insert":
            for k in range(j2 - j1):
                inserts.append((i1, heard[j1 + k], j1 + k))
    return per_char, inserts


# ------------------------------------------------------------------ 英文
_EN_WORD = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)*|\d+(?:\.\d+)?")


def en_words(text: str) -> list[str]:
    """英文按词切分（保留 don't 这类缩写），统一小写，用于和识别结果比对。"""
    return [w.lower().replace("’", "'") for w in _EN_WORD.findall(text)]


def en_punct_after(text: str) -> list[str]:
    """英文原文中每个词后面紧跟的标点。"""
    out = []
    ms = list(_EN_WORD.finditer(text))
    for k, m in enumerate(ms):
        nxt = ms[k + 1].start() if k + 1 < len(ms) else len(text)
        out.append("".join(ch for ch in text[m.end():nxt] if not ch.isspace()))
    return out
