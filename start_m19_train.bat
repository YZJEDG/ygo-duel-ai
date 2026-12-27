@echo off
chcp 65001 >nul
setlocal EnableExtensions

set "REPO_DIR=%~dp0"
if "%REPO_DIR:~-1%"=="\" set "REPO_DIR=%REPO_DIR:~0,-1%"
cd /d "%REPO_DIR%"

set "PS_SCRIPT=%REPO_DIR%\scripts\start_overnight_train.ps1"
set "WORK_DIR=data/selfplay/m19_text_v2"
set "STOP_FILE=%REPO_DIR%\data\selfplay\m19_text_v2\STOP"

set "COMMON_ARGS=-WorkDir %WORK_DIR% -Harness build_m19/headless_harness.exe -ArchPreset entity_crossattn_v2 -CardTextEmb data/cache/card_text_emb.npz -PrivLossWeight 0.25 -PrivDistillAlpha 0.10 -AuxLossWeight 0.15 -ValueLossWeight 0.5 -Lr 1.0e-4 -Dropout 0.20 -WeightDecay 1e-4 -CollectAgent neural_search -RootSearch gumbel -GumbelM 6 -SearchBudget 20 -SearchMaxMs 450 -PcrFullProb 0.45 -PcrFastTemp 0.35 -WindowShards 8 -KeepShards 12 -BatchSize 128 -Epochs 2 -Patience 1 -WarmStartLatest -InferBackend shm_gpu -InferPrecision fp16 -InferWorkers 12 -GateMinGoingSecondWr 0.30 -GateMinHoldoutWr 0.32 -InitPt data/selfplay/m13_arch/models/champion.pt -InitOnnx data/selfplay/m13_arch/models/champion.onnx"

if /I "%~1"=="--self-test" (
    shift
    echo [self-test] Checking m19_text_v2 full-stack trainer ^(DryRun^)...
    powershell -NoProfile -ExecutionPolicy Bypass -File "%PS_SCRIPT%" %COMMON_ARGS% -LiveLoop -Continuous -DryRun %1 %2 %3 %4 %5 %6 %7 %8 %9
    exit /b %ERRORLEVEL%
)

powershell -NoProfile -Command "$hits = @(Get-CimInstance Win32_Process | Where-Object { $_.Name -match 'python' -and $_.CommandLine -match 'run_selfplay_loop\.py' -and $_.CommandLine -match 'm19_text_v2' }); if ($hits.Count -gt 0) { exit 0 } else { exit 1 }" >nul 2>&1
if not errorlevel 1 (
    echo [WARN] m19_text_v2 training is already running in background.
    echo        Refusing to start a duplicate trainer.
    echo        Open WebUI: http://127.0.0.1:18765/
    pause
    exit /b 0
)

if exist "%STOP_FILE%" (
    del /q "%STOP_FILE%" >nul 2>&1
)

echo === ygo-duel-ai M19.1+M19.2+M19.4a Continuous Trainer (m19_text_v2) ===
echo Recipe   : entity_crossattn_v2 / ep=2 pat=1 lr=1.0e-4 vlw=0.5 / priv(lw=0.25,alpha=0.10) / shm_gpu fp16 12w / Gumbel+PCR
echo Harness  : build_m19/headless_harness.exe (isolated from live :7911)
echo InitFrom : data/selfplay/m13_arch/models/champion.{pt,onnx}
echo Stop     : Click Stop in WebUI or create data\selfplay\m19_text_v2\STOP
echo.

powershell -NoProfile -ExecutionPolicy Bypass -File "%PS_SCRIPT%" %COMMON_ARGS% -LiveLoop -Continuous %*
set "RC=%ERRORLEVEL%"
echo.
echo Exited with code %RC%.
pause
exit /b %RC%
