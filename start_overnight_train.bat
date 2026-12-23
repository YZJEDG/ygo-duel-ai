@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo Starting ygo-duel-ai offline overnight trainer...
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\start_overnight_train.ps1" %*
set "RC=%ERRORLEVEL%"
echo.
echo Finished with exit code %RC%.
echo Check LATEST_REPORT.md inside your work-dir (default: data\selfplay\ocg_meta_m75\LATEST_REPORT.md).
pause
exit /b %RC%
