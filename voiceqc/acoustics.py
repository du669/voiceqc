"""逐字声学检测：尖锐/齿音、噪音、爆破音、削波、音量骤降。

思路：每个字按时间边界切片，计算若干声学指标，
再与整段音频里同类字的中位数比较（稳健 z 分数），明显偏离的才标出。
这样不同 TTS 音色、不同录音电平都能自适应，不需要绝对阈值。

关键点：j/q/x/s/sh/z/c 等擦音、塞擦音本身就是高频、类噪声的，
所以「尖锐」「噪音」主要在字的韵母（元音）段上测；
声母的齿音只和其它同类声母比较。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import librosa

# 各指标的判定阈值（稳健 z 分数，越大越严格），可在界面里调
DEFAULT_THRESH = {
    "sibilance": 3.0,   # 韵母段高频能量占比异常高 → 尖锐
    "noise": 3.0,       # 韵母段频谱平坦度异常高 → 噪音/沙哑/颗粒感
    "sib_initial": 3.0, # 齿音声母高频能量比同类声母异常高 → 齿音过重
    "plosive": 3.5,     # 字开头低频能量突发 → 爆破音
    "volume_drop": 3.0, # 响度异常低 → 音量骤降
    "volume_spike": 3.0,
    # 绝对下限：只做相对比较在短句里太敏感，必须同时超过这些绝对值才报
    # 用 16kHz TTS 和 44.1kHz 真人/克隆录音校准：正常字的高频占比 99% 在 0.12 以下，
    # 平坦度 99% 在 0.20 以下（压缩音频、带底噪的录音会偏高）
    "hf_floor": 0.12,       # 浊音帧 4kHz 以上能量占比
    "flat_floor": 0.20,     # 浊音帧 0~4kHz 频谱平坦度
    "init_ratio": 1.8,      # 齿音声母高频占比 ≥ 同类中位数的多少倍
}
CLIP_LEVEL = 0.99       # 采样绝对值 ≥ 此值视为削波
CLIP_MIN_SAMPLES = 3    # 连续削波样本数下限
# 稳定的录音底噪（手机/电脑环境噪声）不算问题，只报比整段平均底噪突然高出很多的停顿
GAP_NOISE_REL_DB = 10
MIN_GROUP = 4           # 做相对比较所需的最少样本数


@dataclass
class CharSpan:
    start: float
    end: float
    rime_start: float      # 韵母（元音段）开始时间
    sibilant_initial: bool # 声母是否为齿音类（z c s zh ch sh j q x）


@dataclass
class CharAcoustics:
    rms_db: float
    hf_ratio: float      # 韵母段高频(4kHz~)能量占比
    flatness: float      # 韵母段频谱平坦度（越高越像噪声）
    init_hf: float       # 声母段高频占比
    onset_lf_db: float   # 起始 40ms 低频(<150Hz)能量相对整字
    clip_runs: int
    issues: list = field(default_factory=list)   # [(类型, 证据强度)]


def _robust_z(x: np.ndarray) -> np.ndarray:
    med = np.median(x)
    mad = np.median(np.abs(x - med)) * 1.4826
    if mad < 1e-9:
        mad = np.std(x) + 1e-9
    return (x - med) / mad


def _clip_runs(seg: np.ndarray) -> int:
    hot = np.abs(seg) >= CLIP_LEVEL
    if not hot.any():
        return 0
    edges = np.diff(np.concatenate([[0], hot.astype(np.int8), [0]]))
    starts, ends = np.where(edges == 1)[0], np.where(edges == -1)[0]
    return int(np.sum((ends - starts) >= CLIP_MIN_SAMPLES))


def _spec(seg: np.ndarray, sr: int):
    n_fft = 512 if sr <= 16000 else 1024
    if len(seg) < n_fft:
        seg = np.pad(seg, (0, n_fft - len(seg)))
    S = np.abs(librosa.stft(seg, n_fft=n_fft, hop_length=n_fft // 4, center=False)) ** 2
    # 只保留有声帧（能量在最大帧 25dB 以内），避免静音帧把平坦度拉高
    e = S.sum(axis=0)
    act = e >= e.max() * 10 ** (-25 / 10) if e.max() > 0 else np.ones_like(e, bool)
    return S[:, act], librosa.fft_frequencies(sr=sr, n_fft=n_fft)


def _hf_flat(seg: np.ndarray, sr: int) -> tuple[float, float]:
    """只在浊音帧（能量主要集中在 1kHz 以下 = 元音/声带振动）上测量。
    s/sh/x 等摩擦音帧的能量在高频，会被自动排除，避免把正常的擦音当成尖锐/噪音。"""
    if len(seg) < sr * 0.02:
        return np.nan, np.nan
    S, f = _spec(seg, sr)
    if S.shape[1] == 0:
        return np.nan, np.nan
    tot = S.sum(axis=0) + 1e-12
    voiced = S[f < 1000].sum(axis=0) / tot >= 0.3
    if not voiced.any():
        return np.nan, np.nan
    S = S[:, voiced]
    hf = S[f >= 4000].sum() / (S.sum() + 1e-12)
    # 平坦度只在 0~4kHz 测：元音在这里应有清晰的谐波结构，噪声会把它抹平
    lo = S[(f > 80) & (f < 4000)]
    flat = np.mean(np.exp(np.mean(np.log(lo + 1e-12), axis=0)) / (np.mean(lo, axis=0) + 1e-12))
    return float(hf), float(flat)


def _features(y: np.ndarray, sr: int, sp: CharSpan) -> CharAcoustics:
    a, b = int(max(0, sp.start) * sr), int(max(sp.start + 0.02, sp.end) * sr)
    seg = y[a:b]
    r = int(min(max(sp.rime_start, sp.start), sp.end - 0.02) * sr)
    rime, init = y[r:b], y[a:r]
    hf, flat = _hf_flat(seg, sr)  # 整字，靠浊音帧筛选排除声母擦音
    init_hf, _ = _hf_flat(init, sr) if sp.sibilant_initial else (np.nan, np.nan)
    rms = float(np.sqrt(np.mean(seg ** 2)) + 1e-9) if len(seg) else 1e-9

    on = seg[: int(0.04 * sr)]
    if len(on) >= 64 and len(seg) > len(on):
        lf = lambda x: (np.abs(np.fft.rfft(x)) ** 2)[np.fft.rfftfreq(len(x), 1 / sr) < 150].sum() / len(x)
        onset_lf = 10 * np.log10((lf(on) + 1e-12) / (lf(seg) + 1e-12))
    else:
        onset_lf = np.nan

    return CharAcoustics(rms_db=20 * np.log10(rms), hf_ratio=hf, flatness=flat, init_hf=init_hf,
                         onset_lf_db=float(onset_lf), clip_runs=_clip_runs(seg))


def _z_masked(vals: list[float]) -> np.ndarray:
    """对非 NaN 的值做稳健 z；样本太少时返回全 0。"""
    x = np.array(vals, dtype=float)
    z = np.zeros_like(x)
    ok = ~np.isnan(x)
    if ok.sum() >= MIN_GROUP:
        z[ok] = _robust_z(x[ok])
    return z


def analyze_chars(y: np.ndarray, sr: int, spans: list[CharSpan],
                  thresh: dict | None = None) -> list[CharAcoustics]:
    th = {**DEFAULT_THRESH, **(thresh or {})}
    feats = [_features(y, sr, sp) for sp in spans]

    # 能量占比类指标分布极度偏斜（大多数字接近 0），直接做 z 分数会爆到几十。
    # 改在对数尺度上比较；并按声母类别分组（j/q/x/s/sh 等擦音字天然高频多，只和同类比）。
    def log_(v):
        return [np.log(x + 1e-4) if not np.isnan(x) else np.nan for x in v]

    groups = np.array([sp.sibilant_initial for sp in spans])

    def z_grouped(vals):
        x = np.array(vals, dtype=float)
        z = np.zeros_like(x)
        for g in (True, False):
            m = groups == g
            if m.sum() >= MIN_GROUP:
                z[m] = _z_masked(list(x[m]))
            else:   # 组里样本太少：和全体比
                z[m] = _z_masked(list(x))[m]
        return z

    z_hf = z_grouped(log_([f.hf_ratio for f in feats]))
    z_fl = z_grouped([f.flatness for f in feats])   # 平坦度分布不太偏斜，线性尺度即可
    z_ih = _z_masked(log_([f.init_hf for f in feats]))
    z_on = _z_masked([f.onset_lf_db for f in feats])
    z_db = _z_masked([f.rms_db for f in feats])

    ih = np.array([f.init_hf for f in feats], dtype=float)
    ih_med = np.nanmedian(ih) if np.any(~np.isnan(ih)) else np.nan

    def sev(z, t):
        """超出阈值的程度 → 证据强度：刚过阈值 0.4，每多 1 个标准差 +0.1，最高 0.9。"""
        return float(min(0.9, 0.4 + 0.1 * (z - t)))

    # issues: [(类型, 证据强度)]；类型见 report.AUDIO_TEXT
    for i, f in enumerate(feats):
        if z_hf[i] > th["sibilance"] and f.hf_ratio > th["hf_floor"]:
            f.issues.append(("harsh", sev(z_hf[i], th["sibilance"])))
        if z_ih[i] > th["sib_initial"] and f.init_hf > th["init_ratio"] * ih_med:
            f.issues.append(("sibilance", sev(z_ih[i], th["sib_initial"])))
        if z_fl[i] > th["noise"] and f.flatness > th["flat_floor"]:
            f.issues.append(("noise", sev(z_fl[i], th["noise"])))
        if z_on[i] > th["plosive"]:
            f.issues.append(("plosive", sev(z_on[i], th["plosive"])))
        if f.clip_runs:
            f.issues.append(("clipping", 0.9))
        if z_db[i] < -th["volume_drop"]:
            f.issues.append(("volume_drop", sev(-z_db[i], th["volume_drop"])))
        elif z_db[i] > th["volume_spike"]:
            f.issues.append(("volume_spike", sev(z_db[i], th["volume_spike"])))
    return feats


def gap_noise(y: np.ndarray, sr: int, spans: list[CharSpan],
              min_gap: float = 0.25) -> tuple[float | None, list[tuple[float, float, float]]]:
    """估计停顿中的底噪。
    返回 (整段底噪水平 dB（相对语音，越低越干净；无停顿时为 None),
          [(起, 止, 该停顿底噪 dB)] 只含明显偏高的停顿)。
    取停顿里最安静的 20% 帧的能量当底噪，避免停顿边缘残留的语音、呼吸声干扰。"""
    if not spans:
        return None, []
    speech = np.concatenate([y[int(s.start * sr):int(s.end * sr)] for s in spans])
    sp_db = 10 * np.log10(np.mean(speech ** 2) + 1e-12)
    edges = [(0.0, spans[0].start)] + [(spans[i].end, spans[i + 1].start) for i in range(len(spans) - 1)]         + [(spans[-1].end, len(y) / sr)]
    gaps = []
    for s, e in edges:
        if e - s < min_gap:
            continue
        seg = y[int((s + 0.03) * sr):int((e - 0.03) * sr)]  # 两端各去 30ms
        if len(seg) < sr * 0.1:
            continue
        fr = librosa.feature.rms(y=seg, frame_length=1024, hop_length=256)[0] ** 2
        gaps.append((s, e, float(10 * np.log10(np.percentile(fr, 20) + 1e-12) - sp_db)))
    if not gaps:
        return None, []
    floor = float(np.median([g[2] for g in gaps]))
    bad = [g for g in gaps if g[2] > floor + GAP_NOISE_REL_DB]
    return floor, bad
