@echo off
chcp 65001 >nul
setlocal EnableExtensions

set "REPO_DIR=%~dp0"
if "%REPO_DIR:~-1%"=="\" set "REPO_DIR=%REPO_DIR:~0,-1%"
cd /d "%REPO_DIR%"

set "PS_SCRIPT=%REPO_DIR%\scripts\stop_m19_train.ps1"
set "PS_ARGS=-WorkDir data/selfplay/m19_text_v2"
set "NO_PAUSE=0"

if /I "%~1"=="--self-test" (
    set "PS_ARGS=%PS_ARGS% -DryRun"
    set "NO_PAUSE=1"
) else if /I "%~1"=="--force" (
    set "PS_ARGS=%PS_ARGS% -Force"
) else if /I "%~1"=="-f" (
    set "PS_ARGS=%PS_ARGS% -Force"
)

powershell -NoProfile -ExecutionPolicy Bypass -File "%PS_SCRIPT%" %PS_ARGS%
set "RC=%ERRORLEVEL%"

if "%NO_PAUSE%"=="1" exit /b %RC%
echo.
pause
exit /b %RC%
