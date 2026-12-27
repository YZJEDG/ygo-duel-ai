param(
    [string]$WorkDir = "data/selfplay/m11_local",
    [double]$MaxHours = 7.0,
    [int]$MaxIters = 80,
    [int]$Workers = 6,
    [int]$GamesPerIter = 200,
    [int]$WindowShards = 4,
    [int]$KeepShards = 8,
    [int]$MaxSamples = 350000,
    [int]$Epochs = 4,
    [int]$Patience = 2,
    [string]$OnnxTol = "5e-4",
    [int]$BatchSize = 256,
    [string]$Lr = "1.5e-4",
    [double]$Dropout = 0.20,
    [double]$WeightDecay = 1e-4,
    [double]$Temp = 0.30,
    [int]$EvalPairs = 32,
    [int]$ConfirmEvalPairs = 24,
    [double]$MirrorRatio = 0.25,
    [double]$PromoteThreshold = 0.55,
    [string]$SeedShards = "",
    [string]$DeckPool = "assets/decks/pool",
    [string]$HoldoutPool = "assets/decks/holdout",
    [string]$InitPt = "data/selfplay/m95_teacher_4m/models/champion.pt",
    [string]$InitOnnx = "data/selfplay/m95_teacher_4m/models/champion.onnx",
    [string]$ArchPreset = "teacher_4m",
    [string]$Harness = "build/headless_harness.exe",
    [string]$CardTextEmb = "",
    [double]$PrivLossWeight = 0.5,
    [double]$PrivDistillAlpha = 0.35,
    [double]$AuxLossWeight = 0.15,
    [double]$ValueLossWeight = 1.0,
    [string]$CollectAgent = "neural_search",
    [int]$SearchBudget = 20,
    [double]$SearchMaxMs = 450.0,
    [string]$RootSearch = "gumbel",
    [double]$PcrFullProb = 0.45,
    [double]$PcrFastTemp = 0.35,
    [int]$GumbelM = 6,
    [double]$GumbelCVisit = 50.0,
    [double]$GumbelCScale = 1.0,
    [string]$InferBackend = "local",
    [string]$InferPrecision = "fp32",
    [int]$InferWorkers = 0,
    [bool]$Amp = $true,
    [bool]$Pfsp = $true,
    [string]$RelayImport = "",
    [string]$RelayExportPath = "data/runs/relay_from_local.zip",
    [switch]$ExportRelayOnExit,
    [switch]$LiveLoop,
    [string]$LiveHumanDir = "data/replays/human/1v1",
    [string]$HumanShardsDir = "data/replays/human_shards",
    [string]$HumanDecksDir = "data/replays/human_decks",
    [string]$HumanManifest = "data/replays/human_manifest.json",
    [double]$HumanMixRatio = 0.15,
    [int]$HumanMaxRepeats = 3,
    [double]$HumanAwrBeta = 0.5,
    [string]$CorrectionShard = "",
    [double]$CorrectionMixRatio = 0.04,
    [int]$CorrectionMaxRepeats = 5,
    [double]$CorrectionLabelSmoothing = 0.05,
    [double]$L1HumanDeckRatio = 0.20,
    [int]$L2MaxReplaysPerGame = 2,
    [double]$L2Temp = 0.45,
    [double]$GateMinGoingSecondWr = 0.30,
    [double]$GateMinHoldoutWr = 0.32,
    [switch]$WarmStartLatest,
    [switch]$NoWarmStartLatest,
    [switch]$Continuous,
    [int]$RestartBackoffSec = 30,
    [switch]$DryRun
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

# Apply M12 LiveLoop tuned defaults when not explicitly overridden
if ($LiveLoop) {
    if (-not $PSBoundParameters.ContainsKey("Workers")) {
        $Workers = 8
    }
    if (-not $PSBoundParameters.ContainsKey("BatchSize")) {
        $BatchSize = 128
    }
}

# 24/7 continuous daemon mode defaults (practically unbounded unless STOP file is present)
if ($Continuous) {
    if (-not $PSBoundParameters.ContainsKey("MaxHours")) {
        $MaxHours = 8760.0
    }
    if (-not $PSBoundParameters.ContainsKey("MaxIters")) {
        $MaxIters = 999999
    }
}

# Ensure UTF-8 console output without mojibake (safe when launched without a console handle)
try {
    [Console]::OutputEncoding = [System.Text.Encoding]::UTF8
} catch {
}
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

function To-ArgPath([string]$RelOrAbs) {
    # Prefer repo-relative ASCII POSIX paths so C++ argv/nlohmann::json never hits GBK bytes on Chinese repo roots
    $abs = Resolve-RepoPath $RelOrAbs
    $rootNorm = $RepoRoot.TrimEnd('\', '/')
    if ($abs.StartsWith($rootNorm, [System.StringComparison]::OrdinalIgnoreCase)) {
        $rel = $abs.Substring($rootNorm.Length).TrimStart('\', '/')
        if ($rel) {
            return ($rel -replace '\\', '/')
        }
    }
    return ($abs -replace '\\', '/')
}

$PythonExe = Resolve-RepoPath ".venv\Scripts\python.exe"
$HarnessExe = Resolve-RepoPath $Harness
$LoopScript = Resolve-RepoPath "scripts\run_selfplay_loop.py"
$SummaryScript = Resolve-RepoPath "scripts\summarize_selfplay.py"
$RelayScript = Resolve-RepoPath "scripts\relay_sync.py"
$DeckPoolAbs = Resolve-RepoPath $DeckPool
$HoldoutPoolAbs = Resolve-RepoPath $HoldoutPool
$InitPtAbs = Resolve-RepoPath $InitPt
$InitOnnxAbs = Resolve-RepoPath $InitOnnx
$WorkDirAbs = Resolve-RepoPath $WorkDir
$StateFile = Join-Path $WorkDirAbs "state.json"
$StopFile = Join-Path $WorkDirAbs "STOP"
$LogsDir = Join-Path $WorkDirAbs "logs"
$ReportFile = Join-Path $WorkDirAbs "LATEST_REPORT.md"
$RelayExportAbs = Resolve-RepoPath $RelayExportPath

$HarnessArg = To-ArgPath $Harness
$LoopScriptArg = To-ArgPath "scripts/run_selfplay_loop.py"
$SummaryScriptArg = To-ArgPath "scripts/summarize_selfplay.py"
$RelayScriptArg = To-ArgPath "scripts/relay_sync.py"
$DeckPoolArg = To-ArgPath $DeckPool
$HoldoutPoolArg = To-ArgPath $HoldoutPool
$InitPtArg = To-ArgPath $InitPt
$InitOnnxArg = To-ArgPath $InitOnnx
$WorkDirArg = To-ArgPath $WorkDir
$RelayExportArg = To-ArgPath $RelayExportPath

$EnableWarmStartLatest = if ($NoWarmStartLatest) { $false } else { $true }

Write-Host "=== ygo-duel-ai M18.7 Offline Relay Trainer ===" -ForegroundColor Cyan
Write-Host "RepoRoot : $RepoRoot"
Write-Host "WorkDir  : $WorkDirAbs"
Write-Host "Recipe   : arch=$ArchPreset collect=$CollectAgent(root=$RootSearch,m=$GumbelM,budget=$SearchBudget,max_ms=$SearchMaxMs,pcr=$PcrFullProb) lr=$Lr epochs=$Epochs pat=$Patience drop=$Dropout wd=$WeightDecay vlw=$ValueLossWeight warm_start=$EnableWarmStartLatest amp=$Amp pfsp=$Pfsp gamma=0.995"

# 1. Offline pre-flight checks
$RequiredFiles = @(
    @{ Name = "Python venv"; Path = $PythonExe },
    @{ Name = "C++ harness"; Path = $HarnessExe },
    @{ Name = "Loop script"; Path = $LoopScript },
    @{ Name = "Summary script"; Path = $SummaryScript },
    @{ Name = "Relay sync script"; Path = $RelayScript }
)

$HasRelayImport = -not [string]::IsNullOrWhiteSpace($RelayImport)
$RelayImportAbs = ""
$RelayImportArg = ""
if ($HasRelayImport) {
    $RelayImportAbs = Resolve-RepoPath $RelayImport
    $RelayImportArg = To-ArgPath $RelayImport
    $RequiredFiles += @{ Name = "Relay import bundle"; Path = $RelayImportAbs }
}

$HasExistingState = Test-Path -LiteralPath $StateFile -PathType Leaf
if (-not $HasExistingState -and -not $HasRelayImport) {
    $RequiredFiles += @{ Name = "Init PT checkpoint"; Path = $InitPtAbs }
    $RequiredFiles += @{ Name = "Init ONNX model"; Path = $InitOnnxAbs }
}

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

$SeedShardArgs = @()
if (-not [string]::IsNullOrWhiteSpace($SeedShards)) {
    foreach ($rawTok in ($SeedShards -split ",")) {
        $tok = $rawTok.Trim()
        if (-not $tok) { continue }
        if ($tok -match '[\*\?\[]') {
            $globAbs = Resolve-RepoPath $tok
            $matches = @(Get-ChildItem -Path $globAbs -File -ErrorAction SilentlyContinue)
            if ($matches.Count -le 0) {
                throw "Pre-flight check failed: SeedShards glob '$tok' matched 0 files"
            }
            $SeedShardArgs += ($tok -replace '\\', '/')
        } else {
            $tokAbs = Resolve-RepoPath $tok
            if (Test-Path -LiteralPath $tokAbs -PathType Container) {
                $csrCount = @(Get-ChildItem -LiteralPath $tokAbs -Filter "*.csr.npz" -File).Count
                if ($csrCount -le 0) {
                    throw "Pre-flight check failed: SeedShards directory '$tokAbs' contains 0 *.csr.npz files"
                }
            } elseif (-not (Test-Path -LiteralPath $tokAbs -PathType Leaf)) {
                throw "Pre-flight check failed: SeedShards path not found '$tokAbs'"
            }
            $SeedShardArgs += (To-ArgPath $tok)
        }
    }
    if ($SeedShardArgs.Count -gt 0) {
        Write-Host "SeedShards: $($SeedShardArgs -join ', ')" -ForegroundColor Cyan
    }
}

# 1b. Optional relay import from Colab before auto-resume detection
if ($HasRelayImport) {
    $ImportArgs = @($RelayScriptArg, "import", "--bundle", $RelayImportArg, "--work-dir", $WorkDirArg)
    if ($DryRun) {
        Write-Host "RelayIn  : [DryRun] would run: `"$PythonExe`" $($ImportArgs -join ' ')" -ForegroundColor Cyan
    } else {
        Write-Host "RelayIn  : importing $RelayImportArg -> $WorkDirArg" -ForegroundColor Cyan
        $PrevEapImp = $ErrorActionPreference
        $ErrorActionPreference = "Continue"
        & $PythonExe @ImportArgs
        $ImpRc = $LASTEXITCODE
        $ErrorActionPreference = $PrevEapImp
        if ($ImpRc -ne 0) {
            throw "Relay import failed with exit code $ImpRc (bundle=$RelayImportArg)"
        }
    }
}

# 2. Smart auto-resume detection
$AutoResume = Test-Path -LiteralPath $StateFile -PathType Leaf
$PyArgs = @(
    $LoopScriptArg,
    "--harness", $HarnessArg,
    "--work-dir", $WorkDirArg,
    "--deck-pool", $DeckPoolArg,
    "--mirror-ratio", "$MirrorRatio",
    "--max-iters", "$MaxIters",
    "--max-hours", "$MaxHours",
    "--workers", "$Workers",
    "--games-per-iter", "$GamesPerIter",
    "--window-shards", "$WindowShards",
    "--keep-shards", "$KeepShards",
    "--max-samples", "$MaxSamples",
    "--epochs", "$Epochs",
    "--patience", "$Patience",
    "--onnx-tol", "$OnnxTol",
    "--batch-size", "$BatchSize",
    "--lr", "$Lr",
    "--temp", "$Temp",
    "--eval-pairs", "$EvalPairs",
    "--confirm-eval-pairs", "$ConfirmEvalPairs",
    "--promote-threshold", "$PromoteThreshold",
    "--gamma", "0.995",
    "--arch-preset", $ArchPreset,
    "--aux-loss-weight", "$AuxLossWeight",
    "--value-loss-weight", "$ValueLossWeight",
    "--dropout", "$Dropout",
    "--weight-decay", "$WeightDecay",
    "--collect-agent", $CollectAgent,
    "--search-budget", "$SearchBudget",
    "--search-max-ms", "$SearchMaxMs",
    "--root-search", $RootSearch,
    "--pcr-full-prob", "$PcrFullProb",
    "--pcr-fast-temp", "$PcrFastTemp",
    "--gumbel-m", "$GumbelM",
    "--gumbel-c-visit", "$GumbelCVisit",
    "--gumbel-c-scale", "$GumbelCScale",
    "--infer-backend", $InferBackend,
    "--infer-precision", $InferPrecision,
    "--infer-workers", "$InferWorkers"
)
if ($CardTextEmb -ne "") {
    $PyArgs += @("--card-text-emb", (To-ArgPath $CardTextEmb))
}
if ($ArchPreset -eq "entity_crossattn_v2") {
    $PyArgs += @(
        "--priv-loss-weight", "$PrivLossWeight",
        "--priv-distill-alpha", "$PrivDistillAlpha"
    )
}
if ($Amp) {
    $PyArgs += "--amp"
}
if ($Pfsp) {
    $PyArgs += "--pfsp"
}
if ($EnableWarmStartLatest) {
    $PyArgs += "--warm-start-latest"
}
if ($HasHoldout) {
    $PyArgs += @("--holdout-pool", $HoldoutPoolArg)
}
if ($SeedShardArgs.Count -gt 0) {
    $PyArgs += "--seed-shards"
    $PyArgs += $SeedShardArgs
}
if ($CorrectionShard -ne "") {
    $PyArgs += @(
        "--correction-shard", (To-ArgPath $CorrectionShard),
        "--correction-mix-ratio", "$CorrectionMixRatio",
        "--correction-max-repeats", "$CorrectionMaxRepeats",
        "--correction-label-smoothing", "$CorrectionLabelSmoothing"
    )
}
if ($LiveLoop) {
    $PyArgs += @(
        "--live-human-dir", (To-ArgPath $LiveHumanDir),
        "--human-shards-dir", (To-ArgPath $HumanShardsDir),
        "--human-decks-dir", (To-ArgPath $HumanDecksDir),
        "--human-manifest", (To-ArgPath $HumanManifest),
        "--human-mix-ratio", "$HumanMixRatio",
        "--human-max-repeats", "$HumanMaxRepeats",
        "--human-awr-beta", "$HumanAwrBeta",
        "--l1-human-deck-ratio", "$L1HumanDeckRatio",
        "--l2-max-replays-per-game", "$L2MaxReplaysPerGame",
        "--l2-temp", "$L2Temp",
        "--gate-min-going-second-wr", "$GateMinGoingSecondWr",
        "--gate-min-holdout-wr", "$GateMinHoldoutWr"
    )
    Write-Host "LiveRL   : ON (workers=$Workers, batch=$BatchSize, gates=g2>=$GateMinGoingSecondWr/ho>=$GateMinHoldoutWr, human_dir=$LiveHumanDir)" -ForegroundColor Cyan
}
if ($AutoResume) {
    $PyArgs += "--resume"
    Write-Host "Mode     : RESUME (found existing $StateFile)" -ForegroundColor Yellow
} elseif ($HasRelayImport -and $DryRun) {
    $PyArgs += "--resume"
    Write-Host "Mode     : RESUME after RelayImport (dry-run preview)" -ForegroundColor Yellow
} else {
    $PyArgs += @("--init-pt", $InitPtArg, "--init-onnx", $InitOnnxArg)
    Write-Host "Mode     : FRESH START (will initialize from $InitPtArg)" -ForegroundColor Green
}

if ($ExportRelayOnExit) {
    Write-Host "RelayOut : will export $RelayExportArg on exit" -ForegroundColor Cyan
}

# 3. Load Windows anti-sleep API (ES_CONTINUOUS | ES_SYSTEM_REQUIRED; screen can still sleep)
$PowerTypeLoaded = $false
try {
    if (-not ("YgoPowerGuard" -as [type])) {
        Add-Type -TypeDefinition @"
using System;
using System.Runtime.InteropServices;
public static class YgoPowerGuard {
    public const uint ES_CONTINUOUS = 0x80000000U;
    public const uint ES_SYSTEM_REQUIRED = 0x00000001U;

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
    if ($ExportRelayOnExit) {
        Write-Host "RelayOut : [DryRun] would run: `"$PythonExe`" $RelayScriptArg export --work-dir $WorkDirArg --out $RelayExportArg --source local" -ForegroundColor Cyan
    }
    if ($Continuous) {
        Write-Host "Daemon   : Continuous 24/7 ON (auto-resume + STOP sentinel at '$StopFile', backoff=${RestartBackoffSec}s)" -ForegroundColor Cyan
    }
    Write-Host "[DryRun] All offline checks passed. Exiting with code 0." -ForegroundColor Cyan
    exit 0
}

# 4. Create logs directory, enable keep-awake, run trainer with dual-stream logging
New-Item -ItemType Directory -Path $LogsDir -Force | Out-Null

$ExitCode = 0
$KeepAwakeEnabled = $false
$LogWriter = $null
$PrevEap = $ErrorActionPreference
try {
    $utf8NoBom = New-Object System.Text.UTF8Encoding($false)
    $LogWriter = New-Object System.IO.StreamWriter($LogFile, $true, $utf8NoBom)
    $LogWriter.AutoFlush = $true

    if ($PowerTypeLoaded) {
        $prev = [YgoPowerGuard]::SetThreadExecutionState([YgoPowerGuard]::ES_CONTINUOUS -bor [YgoPowerGuard]::ES_SYSTEM_REQUIRED)
        if ($prev -ne 0) {
            $KeepAwakeEnabled = $true
            Write-Host "PowerGuard: System sleep prevented (display sleep still allowed)." -ForegroundColor Green
        }
    }

    $Attempt = 0
    $FastFailStreak = 0
    while ($true) {
        $Attempt += 1
        if ($Continuous -and (Test-Path -LiteralPath $StopFile -PathType Leaf)) {
            $msg = "=== STOP SENTINEL DETECTED ($StopFile) at $(Get-Date -Format o), exiting cleanly ==="
            Write-Host $msg -ForegroundColor Yellow
            $LogWriter.WriteLine($msg)
            $ExitCode = 0
            break
        }
        $CurAutoResume = Test-Path -LiteralPath $StateFile -PathType Leaf
        $CurPyArgs = @($PyArgs)
        if ($Attempt -gt 1 -and $CurAutoResume -and ($CurPyArgs -notcontains "--resume")) {
            # Switch from FRESH START args to --resume on subsequent restarts
            $filtered = @()
            for ($i = 0; $i -lt $CurPyArgs.Count; $i++) {
                if ($CurPyArgs[$i] -eq "--init-pt" -or $CurPyArgs[$i] -eq "--init-onnx") {
                    $i += 1
                    continue
                }
                $filtered += $CurPyArgs[$i]
            }
            $filtered += "--resume"
            $CurPyArgs = $filtered
        }
        $runStart = Get-Date
        $LogWriter.WriteLine("=== START $(Get-Date -Format o) | Attempt=$Attempt | Continuous=$Continuous | Mode=$(if ($CurAutoResume) { 'RESUME' } else { 'FRESH' }) | Arch=$ArchPreset | Agent=$CollectAgent | Workers=$Workers ===")
        $LockConflict = $false
        # Avoid PS 5.1 turning native stderr warnings into terminating RemoteException
        $ErrorActionPreference = "Continue"
        & $PythonExe @CurPyArgs 2>&1 | ForEach-Object {
            $line = "$_"
            if ($line -like "*[lock]*is already owned by live PID=*") {
                $LockConflict = $true
            }
            Write-Host $line
            $LogWriter.WriteLine($line)
        }
        $ExitCode = $LASTEXITCODE
        $ErrorActionPreference = $PrevEap
        $runSec = [math]::Round(((Get-Date) - $runStart).TotalSeconds, 1)
        $LogWriter.WriteLine("=== END $(Get-Date -Format o) | Attempt=$Attempt | RunSec=$runSec | ExitCode=$ExitCode ===")

        if (-not $Continuous) {
            break
        }
        if ($LockConflict -and $ExitCode -eq 0) {
            $msg = "=== LOCK CONFLICT DETECTED (work_dir owned by another live trainer), exiting continuous guard cleanly ==="
            Write-Host $msg -ForegroundColor Yellow
            $LogWriter.WriteLine($msg)
            $ExitCode = 0
            break
        }
        if (Test-Path -LiteralPath $StopFile -PathType Leaf) {
            $msg = "=== STOP SENTINEL DETECTED ($StopFile) after attempt $Attempt, exiting cleanly ==="
            Write-Host $msg -ForegroundColor Yellow
            $LogWriter.WriteLine($msg)
            $ExitCode = 0
            break
        }
        if ($ExitCode -ne 0 -and $runSec -lt 60) {
            $FastFailStreak += 1
            if ($FastFailStreak -ge 5) {
                $msg = "=== ABORT: 5 consecutive fast failures (<60s), stopping continuous guard ==="
                Write-Host $msg -ForegroundColor Red
                $LogWriter.WriteLine($msg)
                break
            }
        } else {
            $FastFailStreak = 0
        }
        $sleepSec = if ($ExitCode -eq 0) { 5 } else { [math]::Max(5, $RestartBackoffSec) }
        $msg = "=== CONTINUOUS GUARD: retrying in ${sleepSec}s (exit=$ExitCode, run=${runSec}s, fast_fail=$FastFailStreak/5) ==="
        Write-Host $msg -ForegroundColor Cyan
        $LogWriter.WriteLine($msg)
        Start-Sleep -Seconds $sleepSec
    }
} finally {
    $ErrorActionPreference = $PrevEap
    if ($null -ne $LogWriter) {
        $LogWriter.Dispose()
    }
    if ($KeepAwakeEnabled -and $PowerTypeLoaded) {
        [void][YgoPowerGuard]::SetThreadExecutionState([YgoPowerGuard]::ES_CONTINUOUS)
        Write-Host "PowerGuard: Default system power state restored." -ForegroundColor Green
    }

    if (Test-Path -LiteralPath $WorkDirAbs -PathType Container) {
        try {
            & $PythonExe $SummaryScriptArg --work-dir $WorkDirArg
            Write-Host "Report   : $ReportFile" -ForegroundColor Cyan
        } catch {
            Write-Warning "Failed to refresh LATEST_REPORT.md: $_"
        }
    }

    if ($ExportRelayOnExit) {
        $ChampPt = Join-Path $WorkDirAbs "models\champion.pt"
        $ChampOnnx = Join-Path $WorkDirAbs "models\champion.onnx"
        if ((Test-Path -LiteralPath $ChampPt -PathType Leaf) -and (Test-Path -LiteralPath $ChampOnnx -PathType Leaf)) {
            try {
                $ErrorActionPreference = "Continue"
                & $PythonExe $RelayScriptArg export --work-dir $WorkDirArg --out $RelayExportArg --source local
                $ExpRc = $LASTEXITCODE
                $ErrorActionPreference = $PrevEap
                if ($ExpRc -ne 0) {
                    Write-Warning "Relay export failed with exit code $ExpRc"
                } else {
                    Write-Host "RelayOut : exported $RelayExportAbs" -ForegroundColor Green
                }
            } catch {
                $ErrorActionPreference = $PrevEap
                Write-Warning "Relay export exception: $_"
            }
        } else {
            Write-Warning "Relay export skipped: champion.pt or champion.onnx missing under '$WorkDirAbs\models'"
        }
    }
}

exit $ExitCode
