@echo off
chcp 65001 >nul
setlocal
set "PYTHONUTF8=1"
set "PYTHONUNBUFFERED=1"
set "SCRIPT_DIR=%~dp0"
set "PY_EXE=%SCRIPT_DIR%.venv\Scripts\python.exe"

if not exist "%PY_EXE%" (
    echo [ERROR] Python venv not found: "%PY_EXE%"
    exit /b 1
)

"%PY_EXE%" "%SCRIPT_DIR%scripts\ygo_webui.py" %*
exit /b %ERRORLEVEL%
