@echo off
cd /d "%~dp0"

echo ==================================================
echo   当前电脑上的串口
echo ==================================================
echo.

python list_ports.py

echo.
echo 如果看不到任何串口，检查：
echo   1. 开发板是否插好、电源灯是否亮
echo   2. 串口驱动 CH340 或 CP210x 是否安装
echo   3. 数据线是否支持数据传输，不是纯充电线
echo.
echo 按任意键退出...
pause >nul
