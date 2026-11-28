#!/bin/bash
set +e
echo "== 1) 开机自启 =="
sudo systemctl enable watchman-api watchman-serial watchman-app 2>&1 | tail -4

echo "== 2) cloudflared 做成 systemd 服务（重启后自动起）=="
sudo tee /etc/systemd/system/watchman-tunnel.service >/dev/null <<'EOF'
[Unit]
Description=Watchman Cloudflare Quick Tunnel
After=network-online.target watchman-api.service
Wants=network-online.target

[Service]
Type=simple
User=yellow
WorkingDirectory=/home/yellow
ExecStart=/home/yellow/cloudflared tunnel --url http://localhost:8321 --no-autoupdate
Restart=always
RestartSec=5
StandardOutput=append:/home/yellow/cf.log
StandardError=append:/home/yellow/cf.log

[Install]
WantedBy=multi-user.target
EOF

# 关掉手动起的那个，交给 systemd
pkill -f "cloudflared tunnel" 2>/dev/null
sleep 1
sudo systemctl daemon-reload
sudo systemctl enable watchman-tunnel 2>&1 | tail -2
sudo systemctl restart watchman-tunnel
sleep 14

echo "== 3) 隧道状态 =="
systemctl is-active watchman-tunnel
grep -o 'https://[-a-z0-9]*\.trycloudflare\.com' /home/yellow/cf.log 2>/dev/null | tail -1

echo "== 4) 本地接口 =="
curl -s http://127.0.0.1:8321/api/state | head -c 150; echo

echo "== 5) 服务总览 =="
systemctl is-active watchman-api watchman-serial watchman-app watchman-tunnel
echo "== 6) 端口 =="
ss -lntp 2>/dev/null | grep -E '8321|8080' | head -3
