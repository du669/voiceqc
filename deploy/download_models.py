"""预先下载全部模型（约 2.5 GB），部署时跑一次，避免第一个用户检测时卡几十分钟。

用法：python deploy/download_models.py
"""
from modelscope import snapshot_download

# 中文识别（Paraformer，约 1 GB）+ 第二个识别模型（SenseVoice，中英文，约 0.9 GB）
for name in ("iic/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch",
             "iic/SenseVoiceSmall"):
    print("下载", name)
    snapshot_download(name)

# 发音打分模型（Pronunciada / ZIPA）：第一次创建 Scorer 时自动下载
from pronunciada import Scorer
for lang in ("zh", "en"):
    print("加载 Pronunciada", lang)
    Scorer(lang)

print("全部模型已就绪")
