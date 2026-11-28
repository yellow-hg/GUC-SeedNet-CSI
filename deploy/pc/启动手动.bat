@echo off
chcp 65001 >nul
title 守望 · 手动测试（键盘控制）
echo ============================================
echo   守望 · 有人/无人 语音（手动）
echo   按 1 回车 = 有人（说"你好"）
echo   按 0 回车 = 无人（说"再见"）
echo   输入 q 回车 = 退出
echo   状态页: http://127.0.0.1:8322/
echo ============================================
echo.
"F:\newwork\.venv-gpu\Scripts\python.exe" -X utf8 "%~dp0presence_announce_pc.py" --source keys --stable 0.5 --cooldown 1 --serve 8322
pause
