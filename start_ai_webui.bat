@echo off
chcp 65001 >nul
setlocal EnableExtensions
set "PYTHONUTF8=1"
set "PYTHONUNBUFFERED=1"

set "SCRIPT_DIR=%~dp0"
set "REPO_DIR=%SCRIPT_DIR%"
if "%REPO_DIR:~-1%"=="\" set "REPO_DIR=%REPO_DIR:~0,-1%"
cd /d "%REPO_DIR%"

set "PY_EXE=%REPO_DIR%\.venv\Scripts\python.exe"
if not exist "%PY_EXE%" set "PY_EXE=python"

set "WEBUI_PORT=18765"
set "TRAIN_DIR=data/selfplay/m13_arch"
set "NO_OPEN=0"
set "HAS_PORT_ARG=0"
for %%A in (%*) do (
    if /I "%%~A"=="--no-open" set "NO_OPEN=1"
    if /I "%%~A"=="--port" set "HAS_PORT_ARG=1"
)

if "%HAS_PORT_ARG%"=="0" (
    powershell -NoProfile -Command "try { $c = New-Object System.Net.Sockets.TcpClient; $ar = $c.BeginConnect('127.0.0.1', %WEBUI_PORT%, $null, $null); $ok = $ar.AsyncWaitHandle.WaitOne(800, $false); if ($ok) { $c.EndConnect($ar); $c.Close(); exit 0 } else { $c.Close(); exit 1 } } catch { exit 1 }" >nul 2>&1
    if not errorlevel 1 (
        echo [ygo-webui] http://127.0.0.1:%WEBUI_PORT%/ already running.
        if "%NO_OPEN%"=="0" start "" "http://127.0.0.1:%WEBUI_PORT%/"
        exit /b 0
    )
)

echo === ygo-duel-ai WebUI (M13-M18) ===
echo TrainDir : %TRAIN_DIR%
echo URL      : http://127.0.0.1:%WEBUI_PORT%/
echo Tabs     : train monitor / replay correction / mistake notebook / decks + DIY sandbox
echo.

"%PY_EXE%" "%REPO_DIR%\scripts\ygo_webui.py" --train-dir "%TRAIN_DIR%" %*
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" (
    echo.
    echo [ERROR] WebUI exited with code %RC%.
    pause
)
exit /b %RC%
