import numpy as np, soundfile as sf
y, sr = sf.read("samples/correct.wav"); y = y.astype(np.float64)
rng = np.random.default_rng(0)
def seg(a, b): return slice(int(a*sr), int(b*sr))
peak = np.max(np.abs(y))
# 1) "办" 1.75-1.91：叠加 5.5-7.5kHz 的尖锐嘶声
from scipy.signal import butter, sosfilt
sos = butter(6, [5500, 7500], btype="band", fs=sr, output="sos")
s = seg(1.75, 1.95); hiss = sosfilt(sos, rng.standard_normal(s.stop - s.start))
y[s] += hiss / np.max(np.abs(hiss)) * peak * 0.6
# 2) "好" 3.59-3.79：宽带白噪声
s = seg(3.59, 3.79); y[s] += rng.standard_normal(s.stop - s.start) * peak * 0.15
# 3) "大" 4.25-4.35：放大后削波
s = seg(4.25, 4.35); y[s] = np.clip(y[s] * 6 / peak, -1, 1)
# 4) 停顿 3.85-4.2：背景底噪
s = seg(3.85, 4.2); y[s] += rng.standard_normal(s.stop - s.start) * peak * 0.03
sf.write("samples/artifacts.wav", y / max(1.0, np.max(np.abs(y))), sr, subtype="PCM_16")
print("ok")
