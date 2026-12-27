@echo off
chcp 65001 >nul
setlocal EnableExtensions

set "REPO_DIR=%~dp0"
if "%REPO_DIR:~-1%"=="\" set "REPO_DIR=%REPO_DIR:~0,-1%"
cd /d "%REPO_DIR%"

set "PANEL_PORT=18788"
set "PANEL_URL=http://127.0.0.1:%PANEL_PORT%"

set "PY_EXE=%REPO_DIR%\.venv\Scripts\python.exe"
if not exist "%PY_EXE%" set "PY_EXE=python"

set "PYTHONUTF8=1"
set "PYTHONUNBUFFERED=1"

echo === ygo-duel-ai M20 一站式 AI 决斗面板 ===
echo 监听地址: %PANEL_URL%
echo 使用 Python: %PY_EXE%
echo.

REM Launch panel backend in the same console window (minimized or visible background process)
start "YGO AI Duel Panel Server" /MIN "%PY_EXE%" "%REPO_DIR%\scripts\llm_duel_panel.py" --port %PANEL_PORT% --no-browser

REM Wait for 127.0.0.1:18788 to become ready (up to 15s)
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "$ok = $false; for ($i = 0; $i -lt 60; $i++) { try { $c = New-Object System.Net.Sockets.TcpClient('127.0.0.1', %PANEL_PORT%); $c.Close(); $ok = $true; break } catch { Start-Sleep -Milliseconds 250 } }; if (-not $ok) { exit 1 }"
if errorlevel 1 (
    echo [WARN] 等待 %PANEL_URL% 就绪超时，请检查后台窗口日志。
    pause
    exit /b 1
)

REM Prefer Edge App standalone window -> Chrome App -> system default browser
set "BROWSER_EXE="
for %%P in (
    "%ProgramFiles(x86)%\Microsoft\Edge\Application\msedge.exe"
    "%ProgramFiles%\Microsoft\Edge\Application\msedge.exe"
) do (
    if not defined BROWSER_EXE if exist "%%~P" set "BROWSER_EXE=%%~P"
)
if not defined BROWSER_EXE (
    for %%P in (
        "%ProgramFiles%\Google\Chrome\Application\chrome.exe"
        "%ProgramFiles(x86)%\Google\Chrome\Application\chrome.exe"
        "%LOCALAPPDATA%\Google\Chrome\Application\chrome.exe"
    ) do (
        if not defined BROWSER_EXE if exist "%%~P" set "BROWSER_EXE=%%~P"
    )
)

if defined BROWSER_EXE (
    echo [OK] 正在以独立应用窗口打开: %BROWSER_EXE%
    start "" "%BROWSER_EXE%" --app=%PANEL_URL%
) else (
    echo [INFO] 未找到 Edge/Chrome，回退系统默认浏览器打开。
    start "" "%PANEL_URL%"
)

exit /b 0
