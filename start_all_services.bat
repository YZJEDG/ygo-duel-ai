@echo off
chcp 65001 >nul
setlocal EnableExtensions

set "REPO_DIR=%~dp0"
if "%REPO_DIR:~-1%"=="\" set "REPO_DIR=%REPO_DIR:~0,-1%"
cd /d "%REPO_DIR%"

set "PS_ARGS="
if /I "%~1"=="--self-test" (
    set "PS_ARGS=-DryRun"
) else if /I "%~1"=="--no-open" (
    set "PS_ARGS=-NoOpen"
)

echo === ygo-duel-ai Full-Stack Detached Launcher (M13-M18) ===
echo Repo: %REPO_DIR%
echo.

powershell -NoProfile -ExecutionPolicy Bypass -File "%REPO_DIR%\scripts\start_all_services.ps1" %PS_ARGS%
set "RC=%ERRORLEVEL%"

if /I "%~1"=="--self-test" exit /b %RC%
if /I "%~1"=="--no-open" exit /b %RC%

echo.
pause
exit /b %RC%
