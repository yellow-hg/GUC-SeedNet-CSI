#!/bin/bash
set +e
S=/opt/watchman/run-serial.sh
KEY=/opt/watchman/watchman_seed/data/live_state.json

echo "== 1) 修改前 =="
sed -n '1,6p' "$S"

echo "== 2) 改为读环境变量，默认 ttyACM0 =="
sudo sed -i '3s#.*#PORT="${WATCHMAN_SERIAL_PORT:-/dev/ttyACM0}"#' "$S"
sed -n '1,6p' "$S"

echo "== 3) 重启 =="
sudo systemctl restart watchman-serial
sleep 14

echo "== 4) 日志 =="
sudo journalctl -u watchman-serial -n 14 --no-pager | tail -14

echo "== 5) 状态 =="
stat -c '%y' "$KEY"; date
curl -s http://127.0.0.1:8321/api/state | head -c 190; echo
sleep 4
curl -s http://127.0.0.1:8321/api/state | head -c 190; echo

echo "== 6) rooms =="
curl -s http://127.0.0.1:8321/api/rooms | head -c 300; echo
