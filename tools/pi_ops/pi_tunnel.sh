#!/bin/bash
set +e
cd /home/yellow

echo "== 1) 下载 cloudflared（如无）=="
if [ ! -x ./cloudflared ]; then
  curl -L --max-time 300 -o cloudflared https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-arm64
  chmod +x ./cloudflared
fi
./cloudflared --version 2>&1 | head -1

echo "== 2) 关掉旧隧道 =="
pkill -f "cloudflared tunnel" 2>/dev/null
sleep 1

echo "== 3) 启动隧道 =="
nohup ./cloudflared tunnel --url http://localhost:8321 --no-autoupdate > /home/yellow/cf.log 2>&1 &
sleep 15

echo "== 4) 公网网址 =="
URL=$(grep -o 'https://[-a-z0-9]*\.trycloudflare\.com' /home/yellow/cf.log | tail -1)
echo "PUBLIC_URL=$URL"

echo "== 5) 隧道日志尾部 =="
tail -6 /home/yellow/cf.log
