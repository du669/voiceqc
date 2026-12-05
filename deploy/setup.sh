#!/usr/bin/env bash
# 在 Ubuntu 22.04 / 24.04 服务器上安装语音质检服务。
# 用法（用有 sudo 权限的普通用户执行）：
#   QC_USERS="admin:改成你的密码" DOMAIN="qc.example.com" bash deploy/setup.sh
set -euo pipefail

APP_DIR="$(cd "$(dirname "$0")/.." && pwd)"
DOMAIN="${DOMAIN:-}"
QC_USERS="${QC_USERS:-}"
RUN_USER="$(whoami)"

if [ -z "$QC_USERS" ]; then
  echo "请设置登录账号，例如：QC_USERS='admin:强密码' DOMAIN='你的域名' bash deploy/setup.sh"; exit 1
fi

echo "== 1/5 安装系统依赖"
sudo apt-get update
sudo apt-get install -y python3 python3-venv python3-pip nginx libsndfile1

echo "== 2/5 创建虚拟环境并安装 Python 依赖"
cd "$APP_DIR"
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install torch==2.15.0 torchaudio==2.11.1 --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install -r requirements.txt

echo "== 3/5 下载模型（约 2.5 GB，视网速需要几分钟到半小时）"
.venv/bin/python deploy/download_models.py

echo "== 4/5 注册为系统服务（开机自启、崩溃自动重启）"
sudo tee /etc/voiceqc.env >/dev/null <<EOF
QC_HOST=127.0.0.1
QC_PORT=7860
QC_USERS=$QC_USERS
EOF
sudo chmod 600 /etc/voiceqc.env
sed -e "s#__APP_DIR__#$APP_DIR#g" -e "s#__USER__#$RUN_USER#g" deploy/voiceqc.service \
  | sudo tee /etc/systemd/system/voiceqc.service >/dev/null
sudo systemctl daemon-reload
sudo systemctl enable --now voiceqc
sleep 5; sudo systemctl --no-pager status voiceqc | head -5

echo "== 5/5 配置 nginx 反向代理"
if [ -n "$DOMAIN" ]; then
  sed "s#__DOMAIN__#$DOMAIN#g" deploy/nginx.conf | sudo tee /etc/nginx/sites-available/voiceqc >/dev/null
  sudo ln -sf /etc/nginx/sites-available/voiceqc /etc/nginx/sites-enabled/voiceqc
  sudo nginx -t && sudo systemctl reload nginx
  echo
  echo "下一步：申请 HTTPS 证书（浏览器只允许 HTTPS 页面使用麦克风）："
  echo "  sudo apt-get install -y certbot python3-certbot-nginx"
  echo "  sudo certbot --nginx -d $DOMAIN"
else
  echo "没有设置 DOMAIN，跳过 nginx。服务只在服务器本机 127.0.0.1:7860 可访问。"
fi
echo "完成。"
