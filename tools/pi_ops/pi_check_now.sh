#!/bin/bash
set +e
KEY=/opt/watchman/watchman_seed/data/live_state.json
RX=/dev/serial/by-id/usb-1a86_USB_Single_Serial_5D31016072-if00
TX=/dev/serial/by-id/usb-1a86_USB_Single_Serial_5D28130488-if00

echo "== 1) 当前设备映射 =="
ls -l /dev/serial/by-id/ 2>/dev/null
echo "RX 存在: $([ -e $RX ] && echo yes || echo no)   TX 存在: $([ -e $TX ] && echo yes || echo no)"

echo "== 2) 服务与最近日志 =="
systemctl is-active watchman-serial
sudo journalctl -u watchman-serial -n 8 --no-pager | tail -8

echo "== 3) 状态时间与两次采样 =="
stat -c '%y' "$KEY"; date
A=$(curl -s http://127.0.0.1:8321/api/state | head -c 110)
echo "A: $A"
sleep 5
B=$(curl -s http://127.0.0.1:8321/api/state | head -c 110)
echo "B: $B"
[ "$A" = "$B" ] && echo "RESULT: FROZEN" || echo "RESULT: LIVE"

echo "== 4) 腾讯云服务器连通性 =="
ping -c 2 -W 2 1.14.125.247 2>&1 | tail -2
timeout 6 bash -c "echo > /dev/tcp/1.14.125.247/22" 2>/dev/null && echo "22端口: 开" || echo "22端口: 不通"
