@echo off
chcp 65001 >nul
setlocal
set "PYTHONUTF8=1"
set "PYTHONUNBUFFERED=1"

cd /d "%~dp0"
set "PY_EXE=%~dp0.venv\Scripts\python.exe"
if not exist "%PY_EXE%" set "PY_EXE=python"

"%PY_EXE%" "%~dp0scripts\ygo_tui.py" %*
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" (
    echo.
    echo [ygo_tui] 控制台异常退出 (exit code=%RC%^)。
    pause
)
exit /b %RC%
