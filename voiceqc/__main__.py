"""命令行：python -m voiceqc 音频.wav "原文" [--no-asr] [--json]"""
import argparse
import json
import sys

from .analyzer import analyze
from .report import ISSUE_HEADERS, candidates, default_choice, issue_rows, sop_text


def main():
    ap = argparse.ArgumentParser(description="中文语音逐字发音与音质检测")
    ap.add_argument("audio")
    ap.add_argument("text", nargs="?", default="",
                    help="原文；以 @ 开头表示从文件读取，如 @script.txt；省略则自动识别")
    ap.add_argument("--no-asr", action="store_true", help="不用 FunASR 交叉验证（更快）")
    ap.add_argument("--strictness", type=float, default=0.5)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--lang", default="zh", choices=["zh", "en"], help="zh 纯中文 / en 纯英文")
    ap.add_argument("--json", action="store_true", help="输出全部候选问题 JSON")
    ap.add_argument("--sens", type=float, default=0.30, help="发音灵敏度（可疑度阈值，越小越敏感）")
    a = ap.parse_args()
    text = open(a.text[1:], encoding="utf-8").read() if a.text.startswith("@") else a.text
    r = analyze(a.audio, text, use_asr=not a.no_asr, strictness=a.strictness, device=a.device,
                pron_thresh={"warn_sev": a.sens}, lang=a.lang)
    sys.stdout.reconfigure(encoding="utf-8")
    cands = candidates(r)
    if a.json:
        print(json.dumps([dict(zip(ISSUE_HEADERS, row)) for row in issue_rows(r, cands, default_choice(cands))],
                         ensure_ascii=False, indent=1))
    else:
        print(sop_text(r, default_choice(cands)))


if __name__ == "__main__":
    main()
