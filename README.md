# 中文语音逐字质检（原型）

按 *Voice Audio Quality* SOP，对 TTS / 声音克隆生成的中文语音**逐字**检查发音、音频伪影和停顿，
输出 **Observed issues（最显著的 3~6 条）+ Summary（一段话）** 格式的报告。全部本地运行。

## 使用

双击 `启动.bat`，或：

```powershell
.venv\Scripts\python.exe app.py
```

浏览器打开 http://127.0.0.1:7860 ：

1. 点红色「录制」按钮直接录音（第一次会请求麦克风权限），再点一次停止；
   录完会自动存到 `recordings/录音_日期_时间.wav`，并出现「下载录音」按钮。
   也可以点下方的上传图标上传文件（wav / mp3 / m4a / flac 等）
2. 原文可填可不填：不填会自动识别并填回原文框，可改正后再检测一次
3. 点「开始检测」
4. 逐字结果里**点击任意字可单独播放该字**（可选 0.75 / 0.5 倍速）；鼠标悬停看该字的全部证据；
   蓝框 = 写进报告的问题
5. 下方「问题明细」只列出有问题的地方（按证据强度排序）：
   - 第一列勾选 = 写进报告；默认勾选最显著的 3~6 条，可以取消、改勾别的，报告实时更新
   - 最后一列英文表述可以直接改，报告里用你改过的
   - **点击任意一行播放该处**（停顿问题会播放停顿前后的两个字）

命令行：

```powershell
.venv\Scripts\python.exe -m voiceqc 音频.m4a              # 不给原文，自动识别
.venv\Scripts\python.exe -m voiceqc 音频.m4a @原文.txt     # 给原文
.venv\Scripts\python.exe -m voiceqc 音频.m4a @原文.txt --json   # 全部候选问题
```

## 部署到服务器（Ubuntu）

服务器建议：4 核以上 CPU、**8 GB 以上内存**、10 GB 磁盘；不需要 GPU。

```bash
git clone https://github.com/du669/<仓库名>.git voiceqc && cd voiceqc
QC_USERS="admin:改成强密码" DOMAIN="你的域名" bash deploy/setup.sh
sudo apt-get install -y certbot python3-certbot-nginx && sudo certbot --nginx -d 你的域名
```

`setup.sh` 会：装依赖 → 下载模型（约 2.5 GB）→ 注册成开机自启的系统服务 → 配置 nginx 反向代理。

- **必须用 HTTPS**：浏览器只允许 HTTPS 页面使用麦克风（本机 127.0.0.1 例外）
- **必须设账号密码**（`QC_USERS`）：否则任何人都能用你的服务器跑模型
- 一次只跑一个检测，其他人排队（模型很吃 CPU）
- 更新代码：`git pull && sudo systemctl restart voiceqc`；看日志：`journalctl -u voiceqc -f`

## 纯英文模式

界面最上方选 **English**（命令行加 `--lang en`）。和中文同一套检查和报告格式，区别：

| | 中文 | 英文 |
|---|---|---|
| 检查单位 | 字 | 词 |
| 声调 / 重音 | 声调 | 多音节词的重音 |
| 音素规则 | 多出声母、儿化、送气、介音、元音、前后鼻音 | 辅音替换（th→s/f、v→b…）、词尾辅音丢失（bank→bang，词尾浊音清化不算错）、元音变化、多出来的音 |
| 「听起来像」 | 带调拼音 | 识别模型听成的词（sounds like "box"），否则用 IPA（/fɹi/） |
| 识别模型 | Paraformer + SenseVoice | SenseVoice |
| 不填原文 | 可用（识别模型会把读歪的字纠正回来，再对照） | **基本查不出读错**：英文识别会照实转写读错的词，只能查音质和停顿。英文请务必填原文 |

```powershell
.venv\Scripts\python.exe -m voiceqc samples\en\wrong2_en.wav @samples\en\script2.txt --lang en
```

## 报告格式

```
Observed issues:

* 7s "直" in "直接" has heavy aspiration on the onset, sounding like "chí"
* 34s "浓" in "浓度" has a distorted vowel, sounding like "néng"
...

Summary: 一段总体评价（不重复上面的具体问题）
```

## 原理

所有证据都统一成「问题」，并带一个 **0~1 的证据强度**（大致是"这个问题确实存在、听得出来"的概率），
报告在本段音频内按强度排序、挑最显著的 3~6 条，**不依赖针对某个样本调出来的绝对阈值**：

| 证据来源 | 能发现的问题 | 文件 |
|---|---|---|
| [Pronunciada](https://github.com/moglearn/pronunciada)（按应读音素打分 + 声调模型） | 声母/韵母读错、声调错、漏读 | `analyzer.py` |
| ZIPA 音素识别器的**逐帧后验概率**（不看原文，听到什么就是什么），与应读音素对齐 | 多出来的声母（营→líng）、卷舌/儿化（额→ér）、送气过重（直→chí）、元音变了（浓→néng）、介音丢失、前后鼻音、吞字 | `phonecheck.py` |
| FunASR Paraformer（+ SenseVoice）识别 | 整个音节读成别的字、多读；无原文时两个模型的分歧 | `asr.py` |
| 声学特征（只在元音帧上测，按声母类别分组比较，对数尺度） | 尖锐、齿音、噪音/沙哑/气声、爆破、削波、音量突变 | `acoustics.py` |
| 停顿（参照本段自己同类标点处的停顿习惯） | 不自然停顿 | `analyzer.py` |
| 整段扫描：高频二阶差分尖峰（与局部比）、句尾能量衰减时间（与本段其它句尾比） | 咔哒声（click）、混响拖尾（reverberation） | `artifacts.py` |

报告挑选规则（`report.py`）：
- 同一个字的发音问题、音频问题各取最强的一条；相邻几个字同一种问题合并成一条（如「一紧」→「lǐ jiě」）
- 发音 / 停顿 / 音频三个维度（对应 SOP 的三项）各先保证最显著的一条，其余名额按强度补满，最多 6 条
- 证据强度 ≥ 0.5 才算"明显"；不足 3 条时从次强的里补到 3 条（完全干净的音频不会硬凑）
- 「听起来像」的拼音由问题类型推出（`pinyin_like.py`）

其它：
- 原文比音频多（例如原文含提问、音频只读了回答）会自动跳过没读的部分
- 录音最后一个词被截断时，不计它的发音
- 手机/电脑录音的稳定底噪只在注释里说明，不算问题
- 原文里的阿拉伯数字自动转汉字读法（70亿 → 七十亿）

## 测试样本

`samples/` 下：Windows TTS 合成的 `correct.wav`（正确）、`wrong_raw.wav`（今天→明天、天气→天七）、
`artifacts.wav`（人为加了尖锐/噪声/削波/底噪）；`samples/user/` 下是人工标注过的真实样本。

## 已知局限（目前检测不到或不可靠的）

- **金属音 / 电音（robotic / metallic）**：尚无可靠特征，暂不检测
- **闷响（muffled thud）、起音截断（clipped onset）、颤音（warble）、沙哑（hoarseness）**：
  写过检测器，但在人工标注样本上和标注位置对不上，暂未启用
- 咔哒声落在 b/p/d/t/g/k/j/q/zh/ch/z/c 开头时，和辅音本身的爆破分不开，只有特别强的才报
- 识别器自己也听成正确读音的错误（如某处「因」被标注为 ying，但识别器 99% 认为是 yīn；
  「暖」丢了介音，识别器仍听到 nwan）——超出当前模型的分辨能力
- 尖锐/齿音的判断对 s/sh/x 类字仍不够稳
- 不给原文时，读成另一个通顺的词（今天→明天）查不出
- 人工标注的时间点可能与本程序有固定偏移（播放器裁掉了开头静音）
