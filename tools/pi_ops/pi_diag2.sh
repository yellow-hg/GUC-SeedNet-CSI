#!/bin/bash
set +e
echo "== 服务 =="
systemctl is-active watchman-serial watchman-api watchman-app watchman-tunnel
echo "== serial_live 进程 =="
pgrep -af "serial_live" | head -3
echo "(以上为空表示没在跑)"
echo "== 最近日志 =="
sudo journalctl -u watchman-serial -n 10 --no-pager | tail -10
echo "== 状态文件时间 =="
stat -c '%y' /opt/watchman/watchman_seed/data/live_state.json
date
echo "== 锁文件 =="
ls -l /opt/watchman/watchman_seed/data/.serial_live.lock 2>/dev/null
cat /opt/watchman/watchman_seed/data/.serial_live.lock 2>/dev/null; echo
echo "== 两次采样 =="
curl -s http://127.0.0.1:8321/api/state | head -c 130; echo
sleep 5
curl -s http://127.0.0.1:8321/api/state | head -c 130; echo
