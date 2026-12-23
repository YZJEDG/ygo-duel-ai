param(
    [string]$WorkDir = "data/selfplay/ocg_meta_m75",
    [double]$MaxHours = 7.0,
    [int]$MaxIters = 80,
    [int]$Workers = 4,
    [int]$GamesPerIter = 300,
    [int]$WindowShards = 4,
    [int]$KeepShards = 8,
    [int]$MaxSamples = 350000,
    [int]$Epochs = 6,
    [int]$BatchSize = 128,
    [string]$Lr = "3e-4",
    [double]$Temp = 0.30,
    [int]$EvalPairs = 16,
    [double]$MirrorRatio = 0.25,
    [double]$PromoteThreshold = 0.55,
    [string]$DeckPool = "assets/decks/pool",
    [string]$HoldoutPool = "assets/decks/holdout",
    [string]$InitPt = "data/checkpoints/iter1/best.pt",
    [string]$InitOnnx = "data/checkpoints/ygo_pv_iter1.onnx",
    [switch]$DryRun
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

# Ensure UTF-8 console output without mojibake
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$env:PYTHONUTF8 = "1"
$env:PYTHONUNBUFFERED = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"

# Resolve repo root relative to this script (safe for Chinese paths)
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $RepoRoot

function Resolve-RepoPath([string]$RelOrAbs) {
    if ([System.IO.Path]::IsPathRooted($RelOrAbs)) {
        return $RelOrAbs
    }
    return (Join-Path $RepoRoot $RelOrAbs)
}

$PythonExe = Resolve-RepoPath ".venv\Scripts\python.exe"
$HarnessExe = Resolve-RepoPath "build\headless_harness.exe"
$LoopScript = Resolve-RepoPath "scripts\run_selfplay_loop.py"
$SummaryScript = Resolve-RepoPath "scripts\summarize_selfplay.py"
$DeckPoolAbs = Resolve-RepoPath $DeckPool
$HoldoutPoolAbs = Resolve-RepoPath $HoldoutPool
$InitPtAbs = Resolve-RepoPath $InitPt
$InitOnnxAbs = Resolve-RepoPath $InitOnnx
$WorkDirAbs = Resolve-RepoPath $WorkDir
$StateFile = Join-Path $WorkDirAbs "state.json"
$LogsDir = Join-Path $WorkDirAbs "logs"
$ReportFile = Join-Path $WorkDirAbs "LATEST_REPORT.md"

Write-Host "=== ygo-duel-ai Offline Overnight Trainer ===" -ForegroundColor Cyan
Write-Host "RepoRoot : $RepoRoot"
Write-Host "WorkDir  : $WorkDirAbs"

# 1. Offline pre-flight checks
$RequiredFiles = @(
    @{ Name = "Python venv"; Path = $PythonExe },
    @{ Name = "C++ harness"; Path = $HarnessExe },
    @{ Name = "Loop script"; Path = $LoopScript },
    @{ Name = "Summary script"; Path = $SummaryScript },
    @{ Name = "Init PT checkpoint"; Path = $InitPtAbs },
    @{ Name = "Init ONNX model"; Path = $InitOnnxAbs }
)
foreach ($item in $RequiredFiles) {
    if (-not (Test-Path -LiteralPath $item.Path -PathType Leaf)) {
        throw "Pre-flight check failed: missing $($item.Name) at '$($item.Path)'"
    }
}

if (-not (Test-Path -LiteralPath $DeckPoolAbs -PathType Container)) {
    throw "Pre-flight check failed: missing DeckPool directory '$DeckPoolAbs'"
}
$PoolCount = @(Get-ChildItem -LiteralPath $DeckPoolAbs -Filter "*.ydk" -File).Count
if ($PoolCount -le 0) {
    throw "Pre-flight check failed: DeckPool '$DeckPoolAbs' contains 0 .ydk files"
}

$HasHoldout = $false
$HoldoutCount = 0
if (Test-Path -LiteralPath $HoldoutPoolAbs -PathType Container) {
    $HoldoutCount = @(Get-ChildItem -LiteralPath $HoldoutPoolAbs -Filter "*.ydk" -File).Count
    if ($HoldoutCount -gt 0) {
        $HasHoldout = $true
    }
}

Write-Host "Checks   : OK (pool=$PoolCount decks, holdout=$HoldoutCount decks)" -ForegroundColor Green

# 2. Smart auto-resume detection
$AutoResume = Test-Path -LiteralPath $StateFile -PathType Leaf
$PyArgs = @(
    $LoopScript,
    "--harness", $HarnessExe,
    "--work-dir", $WorkDirAbs,
    "--deck-pool", $DeckPoolAbs,
    "--mirror-ratio", "$MirrorRatio",
    "--max-iters", "$MaxIters",
    "--max-hours", "$MaxHours",
    "--workers", "$Workers",
    "--games-per-iter", "$GamesPerIter",
    "--window-shards", "$WindowShards",
    "--keep-shards", "$KeepShards",
    "--max-samples", "$MaxSamples",
    "--epochs", "$Epochs",
    "--batch-size", "$BatchSize",
    "--lr", "$Lr",
    "--temp", "$Temp",
    "--eval-pairs", "$EvalPairs",
    "--promote-threshold", "$PromoteThreshold"
)
if ($HasHoldout) {
    $PyArgs += @("--holdout-pool", $HoldoutPoolAbs)
}
if ($AutoResume) {
    $PyArgs += "--resume"
    Write-Host "Mode     : RESUME (found existing $StateFile)" -ForegroundColor Yellow
} else {
    $PyArgs += @("--init-pt", $InitPtAbs, "--init-onnx", $InitOnnxAbs)
    Write-Host "Mode     : FRESH START (will initialize from $InitPt)" -ForegroundColor Green
}

# 3. Load Windows anti-sleep API (ES_CONTINUOUS | ES_SYSTEM_REQUIRED; screen can still sleep)
$PowerTypeLoaded = $false
try {
    if (-not ("YgoPowerGuard" -as [type])) {
        Add-Type -TypeDefinition @"
using System;
using System.Runtime.InteropServices;
public static class YgoPowerGuard {
    [DllImport("kernel32.dll", CharSet = CharSet.Auto, SetLastError = true)]
    public static extern uint SetThreadExecutionState(uint esFlags);
}
"@
    }
    $PowerTypeLoaded = $true
} catch {
    Write-Warning "Failed to load kernel32 SetThreadExecutionState: $_"
}

$Timestamp = Get-Date -Format "yyyyMMdd_HHmmss"
$LogFile = Join-Path $LogsDir "train_$Timestamp.log"
Write-Host "LogFile  : $LogFile"
Write-Host "Command  : `"$PythonExe`" $($PyArgs -join ' ')"

if ($DryRun) {
    if ($PowerTypeLoaded) {
        Write-Host "PowerGuard: SetThreadExecutionState API ready (dry-run, not invoked)" -ForegroundColor Green
    } else {
        Write-Host "PowerGuard: UNAVAILABLE" -ForegroundColor Yellow
    }
    Write-Host "[DryRun] All offline checks passed. Exiting with code 0." -ForegroundColor Cyan
    exit 0
}

# 4. Create logs directory, enable keep-awake, run trainer with dual-stream logging
New-Item -ItemType Directory -Path $LogsDir -Force | Out-Null

$ExitCode = 0
$KeepAwakeEnabled = $false
try {
    if ($PowerTypeLoaded) {
        $ES_CONTINUOUS = [uint32]0x80000000
        $ES_SYSTEM_REQUIRED = [uint32]0x00000001
        $prev = [YgoPowerGuard]::SetThreadExecutionState($ES_CONTINUOUS -bor $ES_SYSTEM_REQUIRED)
        if ($prev -ne 0) {
            $KeepAwakeEnabled = $true
            Write-Host "PowerGuard: System sleep prevented (display sleep still allowed)." -ForegroundColor Green
        }
    }

    "=== START $(Get-Date -Format o) | Mode=$(if ($AutoResume) { 'RESUME' } else { 'FRESH' }) ===" | Out-File -FilePath $LogFile -Encoding utf8
    & $PythonExe @PyArgs 2>&1 | Tee-Object -FilePath $LogFile -Append
    $ExitCode = $LASTEXITCODE
    "=== END $(Get-Date -Format o) | ExitCode=$ExitCode ===" | Out-File -FilePath $LogFile -Encoding utf8 -Append
} finally {
    if ($KeepAwakeEnabled -and $PowerTypeLoaded) {
        [void][YgoPowerGuard]::SetThreadExecutionState([uint32]0x80000000)
        Write-Host "PowerGuard: Default system power state restored." -ForegroundColor Green
    }

    if (Test-Path -LiteralPath $WorkDirAbs -PathType Container) {
        try {
            & $PythonExe $SummaryScript --work-dir $WorkDirAbs
            Write-Host "Report   : $ReportFile" -ForegroundColor Cyan
        } catch {
            Write-Warning "Failed to refresh LATEST_REPORT.md: $_"
        }
    }
}

exit $ExitCode
