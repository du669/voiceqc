"""整段扫描的音频伪影检测（不依赖逐字切分）：咔哒声（click）、混响拖尾（reverberation）。

都在**本段音频内部**做比较，给出 0~1 的证据强度。

验证情况（人工标注样本 + 干净样本）：
- click：干净的 TTS 录音里该指标最大约 15，有咔哒声的录音里 40~110，阈值 20 两边分得开；
  标注过的 0:06 / 0:14 / 0:16-17 / 0:24 都能找到对应尖峰。
- reverb：两条标注样本的 0:07 / 0:14 都能找到。
闷响（thud）、起音截断、颤音（warble）、沙哑也试过，但和人工标注对不上，暂不启用。
"""
from __future__ import annotations

from dataclasses import dataclass

import librosa
import numpy as np
from scipy.signal import butter, sosfiltfilt

CLICK_RATIO = 20.0     # 尖峰比局部水平高多少倍才算候选（干净录音最大约 15）


@dataclass
class Event:
    t: float          # 秒
    end: float
    kind: str         # click / reverb
    sev: float        # 证据强度 0~1
    value: float      # 原始指标（click：尖峰倍数；reverb：衰减 20dB 用的秒数）


def _rz(x):
    med = np.median(x)
    mad = np.median(np.abs(x - med)) * 1.4826 + 1e-12
    return (x - med) / mad


def clicks(y, sr) -> list[Event]:
    """咔哒声：极短的宽带尖峰。取 3kHz 以上高通信号的二阶差分（语音是平滑的，尖峰会特别突出），
    1ms 分辨率，与前后 60ms 的局部中位数比；摩擦音是持续的高频，不会被当成尖峰。"""
    sos = butter(4, 3000, "highpass", fs=sr, output="sos")
    h = sosfiltfilt(sos, y)
    d2 = np.abs(np.diff(h, n=2))
    win = max(1, int(0.001 * sr))
    env = np.convolve(d2, np.ones(win) / win, mode="same")[::win]
    loc = np.array([np.median(env[max(0, i - 60):i + 60]) for i in range(len(env))]) + 1e-12
    ratio = env / loc
    out = []
    for i in np.where(ratio > CLICK_RATIO)[0]:
        t = i * 0.001
        if out and t - out[-1].end <= 0.01:
            out[-1].end = t
            out[-1].value = max(out[-1].value, float(ratio[i]))
        else:
            out.append(Event(t, t, "click", 0.0, float(ratio[i])))
    for e in out:
        # 倍数 20 → 0.35，40 → 0.6，80 → 0.85
        e.sev = float(min(0.9, 0.35 + 0.25 * np.log2(e.value / CLICK_RATIO)))
    return out


def _speech_mask(y, sr, hop):
    rms = librosa.feature.rms(y=y, frame_length=hop * 2, hop_length=hop)[0]
    db = 20 * np.log10(rms + 1e-9)
    floor = np.percentile(db, 10)
    return (db > max(db.max() - 40, floor + 12)), db


def reverb_tails(y, sr, z_thr=3.0) -> list[Event]:
    """混响拖尾：一句话结束后，能量衰减 20dB 所用的时间比本段其它句尾长很多。"""
    hop = int(0.005 * sr)
    mask, db = _speech_mask(y, sr, hop)
    ends = []
    for i in range(1, len(mask) - 40):
        if mask[i - 1] and not mask[i:i + 40].any():          # 之后 ≥200ms 没有语音
            start = db[max(0, i - 4):i].max()
            tail = db[i:i + 80]
            t20 = np.argmax(tail <= start - 20) * hop / sr if (tail <= start - 20).any() else 0.4
            ends.append((i * hop / sr, t20))
    if len(ends) < 4:
        return []
    z = _rz(np.array([b for _, b in ends]))
    return [Event(a, a + b, "reverb", float(min(0.9, 0.4 + 0.1 * (zz - z_thr))), b)
            for (a, b), zz in zip(ends, z) if zz > z_thr and b > 0.08]
