#!/bin/bash
set +e
S=/opt/watchman/run-serial.sh
RX_BYID=/dev/serial/by-id/usb-1a86_USB_Single_Serial_5D31016072-if00
TX_BYID=/dev/serial/by-id/usb-1a86_USB_Single_Serial_5D28130488-if00

echo "== 1) 当前 by-id 映射 =="
ls -l /dev/serial/by-id/

echo "== 2) 把 RX 固定为 by-id（芯片 5D31016072）=="
sudo sed -i "s#^PORT=.*#PORT=\"${RX_BYID}\"#" "$S"
sed -n '1,6p' "$S"

echo "== 3) 记录 TX 的 by-id 供排查用 =="
echo "TX_BYID=${TX_BYID}" | sudo tee /opt/watchman/ports.env >/dev/null

echo "== 4) 重启服务 =="
sudo systemctl restart watchman-serial
sleep 8
sudo journalctl -u watchman-serial -n 6 --no-pager | tail -6
echo "== 5) 当前状态 =="
curl -s http://127.0.0.1:8321/api/state | head -c 130; echo
