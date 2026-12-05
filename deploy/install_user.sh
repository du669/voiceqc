#!/usr/bin/env bash
# 在服务器上用普通用户（不需要 sudo）安装/更新语音质检服务。适用于国内服务器：
#   - 代码从 GitHub 的 codeload 下载（github.com 本身在国内常连不上）
#   - Python 3.12 用 uv 从 npmmirror 镜像安装（不动系统自带的 Python）
#   - 依赖从腾讯云 PyPI 镜像、CPU 版 PyTorch 从阿里云镜像安装
#   - 模型从 ModelScope 下载（国内）
# 用法：bash install_user.sh [安装目录，默认 /opt/claude-app]
set -euo pipefail

BASE="${1:-/opt/claude-app}"
REPO="du669/voiceqc"
PYPI="https://mirrors.cloud.tencent.com/pypi/simple"
TORCH_IDX="https://mirrors.aliyun.com/pytorch-wheels/cpu/"
export UV_PYTHON_INSTALL_MIRROR="https://registry.npmmirror.com/-/binary/python-build-standalone"
export UV_INDEX_URL="$PYPI"
export UV_CACHE_DIR="$BASE/.uv-cache"
export UV_PYTHON_INSTALL_DIR="$BASE/python"
mkdir -p "$BASE/bin"

echo "== 1/5 下载最新代码（GitHub: $REPO main）"
tmp=$(mktemp -d)
curl -fsSL "https://codeload.github.com/$REPO/tar.gz/refs/heads/main" | tar -xz -C "$tmp"
mkdir -p "$BASE/app"
# 只覆盖代码文件，保留服务器上的 .venv、recordings 等
cp -a "$tmp"/voiceqc-main/. "$BASE/app/"
rm -rf "$tmp"

echo "== 2/5 安装 uv（Python 包管理工具，单个可执行文件）"
if [ ! -x "$BASE/bin/uv" ]; then
  url=$(curl -fsSL "$PYPI/uv/" | grep -o 'href="[^"]*manylinux[^"]*x86_64[^"]*\.whl[^"]*"' | grep -v musl | tail -1 | sed 's/href="//; s/"$//')
  case "$url" in http*) ;; *) url="$PYPI/uv/$url" ;; esac
  curl -fsSL "$url" -o "$BASE/uv.whl"
  python3 -c "import zipfile,sys; z=zipfile.ZipFile(sys.argv[1]); n=[x for x in z.namelist() if x.endswith('/scripts/uv')][0]; open(sys.argv[2],'wb').write(z.read(n))" "$BASE/uv.whl" "$BASE/bin/uv"
  chmod +x "$BASE/bin/uv"; rm -f "$BASE/uv.whl"
fi
UV="$BASE/bin/uv"; "$UV" --version

echo "== 3/5 Python 3.12 + 虚拟环境 + 依赖"
"$UV" python install 3.12
cd "$BASE/app"
[ -d .venv ] || "$UV" venv --python 3.12 .venv
"$UV" pip install --python .venv/bin/python torch==2.15.0 torchaudio==2.11.1 -f "$TORCH_IDX" --index-strategy unsafe-best-match
"$UV" pip install --python .venv/bin/python -r requirements.txt

echo "== 4/5 下载识别模型（SenseVoice，约 0.9 GB）"
.venv/bin/python -c "from modelscope import snapshot_download; print(snapshot_download('iic/SenseVoiceSmall'))"

echo "== 5/5 检查发音打分模型"
QC_SINGLE_ASR=1 .venv/bin/python -c "
from pronunciada import Scorer
for l in ('zh','en'): Scorer(l); print('Pronunciada', l, 'OK')
"
echo "安装完成：$BASE/app"
