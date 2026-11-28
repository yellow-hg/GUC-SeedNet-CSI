@echo off
chcp 65001 >nul
title 守望 · 有人/无人 语音演示
echo ============================================
echo   守望 · 有人/无人 语音播报（自动演示）
echo   无人 6 秒 -^> 有人 6 秒 循环
echo   状态页: http://127.0.0.1:8322/
echo   关闭本窗口即停止
echo ============================================
echo.
"F:\newwork\.venv-gpu\Scripts\python.exe" -X utf8 "%~dp0presence_announce_pc.py" --source demo --demo-dwell 6 --stable 1.0 --cooldown 1 --serve 8322
pause
