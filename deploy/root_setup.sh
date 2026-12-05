#!/usr/bin/env bash
# 需要 root 权限的一次性设置。请在服务器上手动运行（会提示输入 sudo 密码）：
#   sudo bash /opt/claude-app/app/deploy/root_setup.sh 你的域名
# 例如：sudo bash /opt/claude-app/app/deploy/root_setup.sh qc.lemonice.cn
#
# 它只做 5 件事，不删除任何东西：
#   1. 加 4GB 交换空间（swap），防止内存短暂冲高时进程被系统杀掉
#   2. 暂停 trip-backend 服务和 kds-demo 容器（只是停止 + 取消开机自启，文件都在，可随时恢复）
#   3. 把语音质检注册为系统服务（开机自启、崩溃自动重启、限制最多用 3GB 内存）
#   4. 新增一个 nginx 站点配置（不改动已有站点）
#   5. 申请 HTTPS 证书（Let's Encrypt，会让你确认服务条款）
set -euo pipefail

DOMAIN="${1:-}"
APP=/opt/claude-app/app
[ "$(id -u)" = 0 ] || { echo "请用 sudo 运行"; exit 1; }
[ -n "$DOMAIN" ] || { echo "用法：sudo bash $0 你的域名（需先把域名解析到本机 IP）"; exit 1; }
[ -x "$APP/.venv/bin/python" ] || { echo "请先用 deploy 用户运行 install_user.sh"; exit 1; }

echo "== 1/5 交换空间"
if ! swapon --show | grep -q /swapfile; then
  fallocate -l 4G /swapfile && chmod 600 /swapfile && mkswap /swapfile >/dev/null && swapon /swapfile
  grep -q '^/swapfile' /etc/fstab || echo '/swapfile none swap sw 0 0' >> /etc/fstab
  sysctl -q vm.swappiness=10; echo 'vm.swappiness=10' > /etc/sysctl.d/99-voiceqc-swap.conf
fi
swapon --show

echo "== 2/5 暂停其它项目（可恢复，见脚本末尾提示）"
if systemctl is-active --quiet trip-backend; then
  systemctl stop trip-backend && systemctl disable trip-backend
  echo "已暂停 trip-backend"
fi
CID=$(docker ps -q --filter publish=8766 || true)
if [ -n "$CID" ]; then
  NAME=$(docker inspect -f '{{.Name}}' "$CID" | tr -d /)
  docker update --restart=no "$CID" >/dev/null && docker stop "$CID" >/dev/null
  echo "已暂停容器 $NAME" ; echo "$NAME" > /opt/claude-app/paused_container.txt
fi

echo "== 3/5 系统服务 voiceqc"
if [ ! -f /etc/voiceqc.env ]; then
  PASS=$(openssl rand -base64 12 | tr -d '/+=' | cut -c1-14)
  cat > /etc/voiceqc.env <<EOF
QC_HOST=127.0.0.1
QC_PORT=7860
QC_USERS=admin:$PASS
QC_SINGLE_ASR=1
OMP_NUM_THREADS=4
MODELSCOPE_CACHE=/home/deploy/.cache/modelscope
EOF
  chmod 600 /etc/voiceqc.env
  echo "网站登录账号：admin  密码：$PASS   （保存在 /etc/voiceqc.env，可修改后 systemctl restart voiceqc）"
fi
cat > /etc/systemd/system/voiceqc.service <<EOF
[Unit]
Description=Voice QC (中文/英文语音逐字质检)
After=network.target

[Service]
Type=simple
User=deploy
WorkingDirectory=$APP
EnvironmentFile=/etc/voiceqc.env
ExecStart=$APP/.venv/bin/python app.py
Restart=on-failure
RestartSec=5
MemoryMax=3G

[Install]
WantedBy=multi-user.target
EOF
systemctl daemon-reload
systemctl enable --now voiceqc
sleep 3; systemctl --no-pager --lines=0 status voiceqc | head -3

echo "== 4/5 nginx 站点 $DOMAIN"
sed "s#__DOMAIN__#$DOMAIN#g" "$APP/deploy/nginx.conf" > /etc/nginx/sites-available/voiceqc
ln -sf /etc/nginx/sites-available/voiceqc /etc/nginx/sites-enabled/voiceqc
nginx -t && systemctl reload nginx

echo "== 5/5 HTTPS 证书"
command -v certbot >/dev/null || apt-get install -y certbot python3-certbot-nginx
certbot --nginx -d "$DOMAIN" --redirect

echo
echo "完成：https://$DOMAIN"
echo "恢复其它项目：sudo systemctl enable --now trip-backend"
[ -f /opt/claude-app/paused_container.txt ] && echo "             sudo docker update --restart=unless-stopped $(cat /opt/claude-app/paused_container.txt) && sudo docker start $(cat /opt/claude-app/paused_container.txt)"
