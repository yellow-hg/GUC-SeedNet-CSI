#!/bin/bash
set +e
ENVFILE=/opt/watchman/watchman.env
KEY=/opt/watchman/watchman_seed/data/live_state.json

echo "== 1) 现有 SERIAL_PORT 配置 =="
grep -n "SERIAL_PORT" "$ENVFILE" || echo "(watchman.env 里没有 SERIAL_PORT)"

echo "== 2) run-serial.sh 里的端口来源 =="
grep -n "ttyACM\|SERIAL_PORT" /opt/watchman/run-serial.sh 2>/dev/null | head -8

echo "== 3) 改成 ttyACM0 =="
if grep -q "WATCHMAN_SERIAL_PORT" "$ENVFILE"; then
  sudo sed -i 's#^WATCHMAN_SERIAL_PORT=.*#WATCHMAN_SERIAL_PORT=/dev/ttyACM0#' "$ENVFILE"
else
  echo "WATCHMAN_SERIAL_PORT=/dev/ttyACM0" | sudo tee -a "$ENVFILE" >/dev/null
fi
grep -n "SERIAL_PORT" "$ENVFILE"

echo "== 4) 重启并等待 =="
sudo systemctl daemon-reload
sudo systemctl restart watchman-serial
sleep 14

echo "== 5) 日志 =="
sudo journalctl -u watchman-serial -n 12 --no-pager | tail -12

echo "== 6) 状态 mtime 与两次采样 =="
stat -c '%y' "$KEY"; date
curl -s http://127.0.0.1:8321/api/state | head -c 170; echo
sleep 4
curl -s http://127.0.0.1:8321/api/state | head -c 170; echo
