#!/usr/bin/env bash
# 需要 root 权限的一次性设置。请在服务器上手动运行（会提示输入 sudo 密码）：
#   挂在已有网站的子路径下（推荐，不用新域名、不用新证书）：
#     sudo bash /opt/claude-app/app/deploy/root_setup.sh tripmanager.cn/qc
#   或用单独的域名：
#     sudo bash /opt/claude-app/app/deploy/root_setup.sh qc.example.com
#
# 它只做 5 件事，不删除任何东西：
#   1. 加 4GB 交换空间（swap），防止内存短暂冲高时进程被系统杀掉
#   2. 暂停 trip-backend 服务和 kds-demo 容器（只是停止 + 取消开机自启，文件都在，可随时恢复）
#   3. 把语音质检注册为系统服务（开机自启、崩溃自动重启、限制最多用 3GB 内存）
#   4. nginx：子路径模式——新建 /etc/nginx/snippets/voiceqc.conf，并在该站点配置里加一行 include
#      （改之前先备份，nginx 自检不通过会自动还原）；单独域名模式——新增一个站点配置
#   5. 单独域名模式才需要：申请 HTTPS 证书（子路径模式沿用该站点已有的证书）
set -euo pipefail

TARGET="${1:-}"
DOMAIN="${TARGET%%/*}"                       # tripmanager.cn/qc → tripmanager.cn
SUBPATH=""; [ "$TARGET" != "$DOMAIN" ] && SUBPATH="/${TARGET#*/}"   # → /qc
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
QC_ROOT_PATH=$SUBPATH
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

if [ -n "$SUBPATH" ]; then
  echo "== 4/5 nginx：挂到 https://$DOMAIN$SUBPATH"
  SITE=/etc/nginx/sites-available/$DOMAIN
  [ -f "$SITE" ] || { echo "找不到 $SITE"; exit 1; }
  # 确保环境文件里的子路径和这次一致
  grep -q '^QC_ROOT_PATH=' /etc/voiceqc.env && sed -i "s#^QC_ROOT_PATH=.*#QC_ROOT_PATH=$SUBPATH#" /etc/voiceqc.env     || echo "QC_ROOT_PATH=$SUBPATH" >> /etc/voiceqc.env
  systemctl restart voiceqc
  sed "s#/qc#$SUBPATH#g" "$APP/deploy/nginx_qc_location.conf" > /etc/nginx/snippets/voiceqc.conf
  if ! grep -q 'snippets/voiceqc.conf' "$SITE"; then
    cp -a "$SITE" "$SITE.bak.$(date +%Y%m%d%H%M%S)"
    # 加在带证书的 443 server 块里（第一个 ssl_certificate 行之前）；cat > 写回以保留原文件属性
    awk '!d && /ssl_certificate /{print "    include /etc/nginx/snippets/voiceqc.conf;"; d=1} {print}' "$SITE" > /tmp/voiceqc_site.tmp
    cat /tmp/voiceqc_site.tmp > "$SITE"; rm -f /tmp/voiceqc_site.tmp
  fi
  if nginx -t; then
    systemctl reload nginx
  else
    echo "nginx 自检失败，还原配置"; BAK=$(ls -t "$SITE".bak.* | head -1); cp -a "$BAK" "$SITE"
    rm -f /etc/nginx/snippets/voiceqc.conf; nginx -t && systemctl reload nginx; exit 1
  fi
else
  echo "== 4/5 nginx 站点 $DOMAIN"
  sed "s#__DOMAIN__#$DOMAIN#g" "$APP/deploy/nginx.conf" > /etc/nginx/sites-available/voiceqc
  ln -sf /etc/nginx/sites-available/voiceqc /etc/nginx/sites-enabled/voiceqc
  nginx -t && systemctl reload nginx

  echo "== 5/5 HTTPS 证书"
  command -v certbot >/dev/null || apt-get install -y certbot python3-certbot-nginx
  certbot --nginx -d "$DOMAIN" --redirect
fi

echo
echo "完成：https://$DOMAIN$SUBPATH/"
echo "恢复其它项目：sudo systemctl enable --now trip-backend"
[ -f /opt/claude-app/paused_container.txt ] && echo "             sudo docker update --restart=unless-stopped $(cat /opt/claude-app/paused_container.txt) && sudo docker start $(cat /opt/claude-app/paused_container.txt)"
