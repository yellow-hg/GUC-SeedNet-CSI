#!/bin/bash
set +e
KEY=/opt/watchman/watchman_seed/data/live_state.json
UNIT=/etc/systemd/system/watchman-serial.service

echo "== 1) 当前 unit 里的端口 =="
grep -n "ttyACM" "$UNIT"

echo "== 2) 统一改成 /dev/ttyACM0 =="
sudo sed -i 's#/dev/ttyACM1#/dev/ttyACM0#g' "$UNIT"
grep -n "ttyACM" "$UNIT"

echo "== 3) 修 rooms.json 的 Windows 端口 =="
sudo python3 -c "import json;p='/opt/watchman/watchman_seed/rooms.json';d=json.load(open(p,encoding='utf-8'));rs=d['rooms'] if isinstance(d,dict) and 'rooms' in d else d;rs[0]['port']='/dev/ttyACM0';rs[1]['port']='/dev/ttyACM1';json.dump(d,open(p,'w',encoding='utf-8'),ensure_ascii=False,indent=2);print('rooms.json ok')"

echo "== 4) 重启服务 =="
sudo systemctl daemon-reload
sudo systemctl restart watchman-serial
sleep 12

echo "== 5) 是否 active =="
systemctl is-active watchman-serial

echo "== 6) 最近日志 =="
sudo journalctl -u watchman-serial -n 14 --no-pager | tail -14

echo "== 7) 状态文件 mtime =="
stat -c '%y  %n' "$KEY"
date

echo "== 8) /api/state 两次 =="
curl -s http://127.0.0.1:8321/api/state | head -c 180; echo
sleep 4
curl -s http://127.0.0.1:8321/api/state | head -c 180; echo

echo "== 9) /api/rooms =="
curl -s http://127.0.0.1:8321/api/rooms | head -c 360; echo
