#!/bin/bash
set +e
KEY=/opt/watchman/watchman_seed/data/live_state.json

echo "== 等待板子重连（45 秒）=="
sleep 45

echo "== 日志 =="
sudo journalctl -u watchman-serial -n 8 --no-pager | tail -8

echo "== 状态时间 =="
stat -c '%y' "$KEY"; date

echo "== 两次采样 =="
A=$(curl -s http://127.0.0.1:8321/api/state | head -c 120)
echo "$A"
sleep 5
B=$(curl -s http://127.0.0.1:8321/api/state | head -c 120)
echo "$B"
if [ "$A" = "$B" ]; then echo "RESULT:FROZEN"; else echo "RESULT:LIVE"; fi

echo "== 若无帧，重启一次服务再等 20 秒 =="
grep -q "无 CSI 帧" <(sudo journalctl -u watchman-serial -n 5 --no-pager) && {
  echo "(检测到无帧，重启服务)"
  sudo systemctl restart watchman-serial
  sleep 20
  sudo journalctl -u watchman-serial -n 6 --no-pager | tail -6
  C=$(curl -s http://127.0.0.1:8321/api/state | head -c 120)
  echo "$C"
  sleep 5
  D=$(curl -s http://127.0.0.1:8321/api/state | head -c 120)
  echo "$D"
  if [ "$C" = "$D" ]; then echo "RESULT2:FROZEN"; else echo "RESULT2:LIVE"; fi
}
