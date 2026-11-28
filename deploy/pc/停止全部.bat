@echo off
chcp 65001 >nul
title 守望 · 停止全部服务
echo 正在停止 面板 / 推理 / 播报 ...
powershell -NoProfile -Command ^
  "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { $_.CommandLine -match 'seed_api|serial_live|supervise_inference|presence_announce_pc' } | ForEach-Object { try { Stop-Process -Id $_.ProcessId -Force -ErrorAction Stop; '  已停止 ' + $_.ProcessId } catch {} }"
echo.
echo 完成。按任意键关闭。
pause >nul
