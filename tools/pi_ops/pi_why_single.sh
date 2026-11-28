#!/bin/bash
set +e
TOOLS=/opt/watchman/csi_firmware/tools
RAW=$TOOLS/raw

echo "== 1) 服务实际启动参数 =="
pgrep -af "serial_live.py" | head -2

echo "== 2) run-serial.sh 的完整命令 =="
grep -n "serial_live" /opt/watchman/run-serial.sh

echo "== 3) 后端与 ensemble 状态（/health）=="
curl -s http://127.0.0.1:8321/health | python3 -m json.tool 2>/dev/null | head -30

echo "== 4) 当前 votes 明细 =="
curl -s http://127.0.0.1:8321/api/state | python3 -c "import sys,json;d=json.load(sys.stdin);print('route=',d.get('route'));print('votes=',json.dumps(d.get('votes'),ensure_ascii=False));print('agreement=',d.get('agreement'))" 2>/dev/null

echo "== 5) 三模型所需的文件是否存在 =="
ls -l $RAW/onsite_head_super.npz $RAW/onsite_head_P03.npz $RAW/unified_model.pth 2>&1
ls -l $RAW/*.onnx 2>/dev/null

echo "== 6) Pi 上是否有 torch / ensemble3 =="
/opt/watchman/venv/bin/python -c "import torch;print('torch',torch.__version__)" 2>&1 | head -2
ls -l $TOOLS/ensemble3.py 2>&1

echo "== 7) 启动日志里的 ensemble 相关行 =="
sudo journalctl -u watchman-serial -n 40 --no-pager | grep -iE "ensemble|后端就绪|route|threads" | tail -6
