@echo off
chcp 65001 >nul
cd /d "%~dp0"
setlocal
set "SELF_TEST=0"
if /I "%~1"=="--self-test" (
    set "SELF_TEST=1"
    shift
)
if "%SELF_TEST%"=="1" (
    echo [self-test] Checking ygo-duel-ai 24/7 Live RL trainer ^(DryRun^)...
    powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\start_overnight_train.ps1" -LiveLoop -Continuous -DryRun %1 %2 %3 %4 %5 %6 %7 %8 %9
    set "RC=%ERRORLEVEL%"
    exit /b %RC%
)
if exist "%~dp0data\selfplay\m11_local\STOP" (
    del /q "%~dp0data\selfplay\m11_local\STOP" >nul 2>&1
)
echo Starting ygo-duel-ai 24/7 Continuous Live RL trainer...
echo (To stop gracefully: click Stop in WebUI or create data\selfplay\m11_local\STOP)
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\start_overnight_train.ps1" -LiveLoop -Continuous %*
set "RC=%ERRORLEVEL%"
echo.
echo Exited with code %RC%.
pause
exit /b %RC%
