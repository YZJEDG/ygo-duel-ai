@echo off
chcp 65001 >nul
setlocal EnableExtensions

set "REPO_DIR=%~dp0"
if "%REPO_DIR:~-1%"=="\" set "REPO_DIR=%REPO_DIR:~0,-1%"
cd /d "%REPO_DIR%"

set "PS_SCRIPT=%REPO_DIR%\scripts\start_overnight_train.ps1"
set "WORK_DIR=data/selfplay/m13_arch"
set "STOP_FILE=%REPO_DIR%\data\selfplay\m13_arch\STOP"

set "COMMON_ARGS=-WorkDir %WORK_DIR% -ArchPreset entity_crossattn_v1 -AuxLossWeight 0.15 -GateMinGoingSecondWr 0.30 -GateMinHoldoutWr 0.32 -InferBackend shm_gpu -InferPrecision fp32 -InferWorkers 12 -RootSearch gumbel -SearchBudget 16 -SearchMaxMs 180 -PcrFullProb 0.40 -PcrFastTemp 0.40 -GumbelM 8 -CorrectionShard data/annotations/corrections.csr.npz -CorrectionMixRatio 0.04 -CorrectionMaxRepeats 5 -CorrectionLabelSmoothing 0.05 -InitPt data/selfplay/m13_arch/models/init_champion.pt -InitOnnx data/selfplay/m13_arch/models/init_champion.onnx"

if /I "%~1"=="--self-test" (
    shift
    echo [self-test] Checking m13_arch 24/7 Live RL trainer ^(DryRun^)...
    powershell -NoProfile -ExecutionPolicy Bypass -File "%PS_SCRIPT%" %COMMON_ARGS% -LiveLoop -Continuous -DryRun %1 %2 %3 %4 %5 %6 %7 %8 %9
    exit /b %ERRORLEVEL%
)

powershell -NoProfile -Command "$hits = @(Get-CimInstance Win32_Process | Where-Object { $_.Name -match 'python' -and $_.CommandLine -match 'run_selfplay_loop\.py' -and $_.CommandLine -match 'm13_arch' }); if ($hits.Count -gt 0) { exit 0 } else { exit 1 }" >nul 2>&1
if not errorlevel 1 (
    echo [WARN] m13_arch training is already running in background.
    echo        Refusing to start a duplicate trainer.
    echo        Open WebUI: http://127.0.0.1:18765/
    pause
    exit /b 0
)

if exist "%STOP_FILE%" (
    del /q "%STOP_FILE%" >nul 2>&1
)

echo === ygo-duel-ai M13-M18 24/7 Continuous Live RL (m13_arch) ===
echo Recipe   : entity_crossattn_v1 / shm_gpu fp32 12w / Gumbel+PCR / M17 corrections
echo Isolation: DIY packs disabled on training track
echo Stop     : Click Stop in WebUI or create data\selfplay\m13_arch\STOP
echo.

powershell -NoProfile -ExecutionPolicy Bypass -File "%PS_SCRIPT%" %COMMON_ARGS% -LiveLoop -Continuous %*
set "RC=%ERRORLEVEL%"
echo.
echo Exited with code %RC%.
pause
exit /b %RC%
