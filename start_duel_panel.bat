@echo off
chcp 65001 >nul
setlocal EnableExtensions

set "REPO_DIR=%~dp0"
if "%REPO_DIR:~-1%"=="\" set "REPO_DIR=%REPO_DIR:~0,-1%"
cd /d "%REPO_DIR%"

set "PY_EXE=%REPO_DIR%\.venv\Scripts\python.exe"
if not exist "%PY_EXE%" set "PY_EXE=python"

set "PYTHONUTF8=1"
set "PYTHONUNBUFFERED=1"

echo === ygo-duel-ai M20 一站式 AI 决斗面板 ===
echo 使用 Python: %PY_EXE%
echo.

"%PY_EXE%" "%REPO_DIR%\scripts\llm_duel_panel.py" %*
set "EXIT_CODE=%ERRORLEVEL%"
if not "%EXIT_CODE%"=="0" (
    echo.
    echo [ERROR] 面板进程异常退出（退出码 %EXIT_CODE%）。
    pause
)
exit /b %EXIT_CODE%
