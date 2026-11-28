@echo off
cd /d "%~dp0"

echo ==================================================
echo   WiFi CSI - 接收数据
echo ==================================================
echo.
echo 提示：先确认接收端 RX 的 COM 口
echo       不知道的话，先运行 3-查看串口.bat
echo.
set /p PORT=请输入 COM 口，例如 COM12: 

if "%PORT%"=="" (
    echo 没有输入端口，退出
    pause
    exit /b 1
)

echo.
set /p SECONDS=采集多少秒，直接回车默认 15: 
if "%SECONDS%"=="" set SECONDS=15

echo.
set /p OUTNAME=保存文件名，直接回车则只统计不保存: 

echo.
if "%OUTNAME%"=="" (
    echo 开始采集 %SECONDS% 秒，不保存...
    python receive.py --port %PORT% --seconds %SECONDS% --no-save
) else (
    if not exist raw mkdir raw
    echo 开始采集 %SECONDS% 秒，保存到 raw\%OUTNAME%.csv ...
    python receive.py --port %PORT% --seconds %SECONDS% --out raw\%OUTNAME%.csv
)

echo.
echo 按任意键退出...
pause >nul
