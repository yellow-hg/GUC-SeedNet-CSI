@echo off
REM ============================================================
REM  Watchman project engineering entry (Windows Makefile)
REM    make check    -> run_all_checks + pytest (all green exit 0)
REM    make papers   -> rebuild 10 journal-style docx
REM    make package  -> docs+code package (no data / no faces / no weights)
REM  Usage: run "make check" in F:\newwork
REM ============================================================
setlocal
set "PY=F:\newwork\.venv-gpu\Scripts\python.exe"
set "ROOT=F:\newwork"

if "%~1"=="" goto help
if /I "%~1"=="check" goto check
if /I "%~1"=="papers" goto papers
if /I "%~1"=="package" goto package
if /I "%~1"=="help" goto help
if /I "%~1"=="-h" goto help
if /I "%~1"=="--help" goto help
echo [make] unknown target: %~1
goto help

:check
echo [make check] run_all_checks.py
cd /d "%ROOT%"
"%PY%" tools\run_all_checks.py
if errorlevel 1 (
    echo [make check] FAILED: run_all_checks
    exit /b 1
)
echo.
echo [make check] pytest tests/
"%PY%" -m pytest "%ROOT%\tests" -q
if errorlevel 1 (
    echo [make check] FAILED: pytest
    exit /b 1
)
echo.
echo [make check] ALL GREEN
exit /b 0

:papers
echo [make papers] rebuild 10 journal-style docx
cd /d "%ROOT%"
"%PY%" tools\make_journal_docx.py --all
if errorlevel 1 (
    echo [make papers] FAILED
    exit /b 1
)
echo [make papers] done
exit /b 0

:package
echo [make package] build docs+code package (no data / no faces / no weights)
cd /d "%ROOT%"
"%PY%" tools\make_package.py
if errorlevel 1 (
    echo [make package] FAILED
    exit /b 1
)
exit /b 0

:help
echo Watchman project entry
echo   make check    run_all_checks + pytest
echo   make papers   rebuild 10 docx
echo   make package  build docs+code package
exit /b 0
