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
    echo [self-test] Checking ygo-duel-ai M11 local relay trainer ^(DryRun^)...
    powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\start_overnight_train.ps1" -ExportRelayOnExit -DryRun %1 %2 %3 %4 %5 %6 %7 %8 %9
    set "RC=%ERRORLEVEL%"
    exit /b %RC%
)
echo Starting ygo-duel-ai M11 local offline relay trainer...
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\start_overnight_train.ps1" -ExportRelayOnExit %*
set "RC=%ERRORLEVEL%"
echo.
echo Finished with exit code %RC%.
echo Relay bundle: data\runs\relay_from_local.zip
echo Check LATEST_REPORT.md inside your work-dir (default: data\selfplay\m11_local\LATEST_REPORT.md).
pause
exit /b %RC%
