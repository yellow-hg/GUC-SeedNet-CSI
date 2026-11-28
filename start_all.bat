@echo off
chcp 65001 >nul
rem ============================================================
rem  Watchman - one-click start (API + dashboard + optional serial)
rem  Usage: start_all.bat [--no-serial] [--no-browser] [--check]
rem ============================================================
setlocal EnableExtensions EnableDelayedExpansion
cd /d "%~dp0"
set "ROOT=%~dp0"
set "WATCH=%ROOT%watchman_seed"
set "PY=%ROOT%.venv-gpu\Scripts\python.exe"
set "RAW=%ROOT%csi_firmware\tools\raw"
set "NO_SERIAL=0"
set "NO_BROWSER=0"
set "CHECKONLY=0"
set "FOREGROUND=0"
set "FOREGROUND=0"
:parse
if "%~1"=="" goto parsed
if /i "%~1"=="--no-serial"  set "NO_SERIAL=1"
if /i "%~1"=="--no-browser" set "NO_BROWSER=1"
if /i "%~1"=="--check"      set "CHECKONLY=1"
if /i "%~1"=="--foreground"  set "FOREGROUND=1"
if /i "%~1"=="--foreground"  set "FOREGROUND=1"
shift
goto parse
:parsed

echo ==============================================
echo   Watchman - one-click start
echo   Project: %ROOT%
echo ==============================================

if not exist "%PY%" (
  echo.
  echo [X] Python not found: %PY%
  echo     Run install.ps1 first, or edit PY in this file.
  goto :fail
)
echo [1/3] Python OK

if exist "%RAW%\seednet_onsite.pth" (
  echo [2/3] Model: seednet_onsite.pth  [field-calibrated]
) else if exist "%RAW%\seednet_final.pth" (
  echo [2/3] Model: seednet_final.pth  [generic - field calibration recommended]
) else (
  echo.
  echo [X] No model in: %RAW%
  echo     Run install.ps1 or copy the raw folder from delivery package v1.1.
  goto :fail
)

set "PORT="
set "PORTFILE=%TEMP%\watchman_ports.txt"
powershell -NoProfile -Command "[IO.File]::WriteAllLines('%PORTFILE%', [System.IO.Ports.SerialPort]::GetPortNames())" >nul 2>nul
if exist "%PORTFILE%" (
  for /f "usebackq delims=" %%p in ("%PORTFILE%") do if not defined PORT set "PORT=%%p"
  findstr /x /c:"COM12" "%PORTFILE%" >nul 2>nul && set "PORT=COM12"
)
if defined PORT (
  echo [3/3] Serial port: !PORT!
) else (
  echo [3/3] Serial port: not found ^(dashboard still works, no live data^)
  echo       Check: RX board plugged in / CH343 driver / not used by other software.
)

if "%CHECKONLY%"=="1" (
  echo.
  echo Check finished. Run without --check to start.
  exit /b 0
)

echo.
if "%FOREGROUND%"=="1" (
  echo Running API in foreground for testing ...
  pushd "%WATCH%"
  "%PY%" -m uvicorn seed_api:app --host 127.0.0.1 --port 8321
  popd
  exit /b %errorlevel%
)

echo Starting API on port 8321 ...
start "watchman-api" /min /d "%WATCH%" "%PY%" -m uvicorn seed_api:app --host 127.0.0.1 --port 8321
timeout /t 3 /nobreak >nul

if "%NO_SERIAL%"=="0" if defined PORT (
  echo Starting serial ingest on !PORT! ...
  start "watchman-serial" /min "%PY%" "%ROOT%csi_firmware\tools\serial_live.py" --port !PORT!
)

powershell -NoProfile -Command "try{$r=Invoke-RestMethod -Uri 'http://127.0.0.1:8321/health' -TimeoutSec 5; Write-Host ('[OK] Running. model=' + $r.model + ' calibrated=' + $r.calibrated)}catch{exit 1}"
if errorlevel 1 (
  echo.
  echo [X] API did not start. Try these fixes:
  echo     1^) Port busy:   netstat -ano ^| findstr :8321   then  taskkill /PID ^<pid^> /F
  echo     2^) Deps missing: run install.ps1
  echo     3^) Model path:   check %RAW%
  echo     4^) Firewall:     allow python.exe on 127.0.0.1
  echo     5^) Manual run:   "%PY%" -m uvicorn seed_api:app --host 127.0.0.1 --port 8321
  goto :fail
)

if "%NO_BROWSER%"=="0" (
  start "" http://127.0.0.1:8321/
) else (
  echo Open in browser: http://127.0.0.1:8321/
)

echo.
echo ==============================================
echo   Running. Dashboard: http://127.0.0.1:8321/
echo   To stop: close the two minimized command windows.
echo ==============================================
exit /b 0

:fail
echo.
echo Startup failed. Fix the message above and run start_all.bat again.
pause
exit /b 1