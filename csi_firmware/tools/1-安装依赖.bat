@echo off
cd /d "%~dp0"

echo ==================================================
echo   WiFi CSI - Python 依赖安装
echo ==================================================
echo.

python --version
if errorlevel 1 (
    echo.
    echo [错误] 找不到 python 命令
    echo 请先安装 Python 3.10 或 3.11，安装时勾选 "Add Python to PATH"
    echo.
    pause
    exit /b 1
)

echo.
echo [1/2] 正在安装依赖，使用清华源加速...
python -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

echo.
echo [2/2] 验证安装...
python -c "import serial, numpy, pandas, matplotlib, scipy, pywt; print('pyserial OK'); print('numpy OK'); print('pandas OK'); print('matplotlib OK'); print('scipy OK'); print('PyWavelets OK')"

if errorlevel 1 (
    echo.
    echo [警告] 上面的验证有失败项，请把报错信息发出来
) else (
    echo.
    echo 所有依赖安装成功
)

echo.
echo 按任意键退出...
pause >nul
