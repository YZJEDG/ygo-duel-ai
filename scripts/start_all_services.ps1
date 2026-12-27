param(
    [switch]$DryRun,
    [switch]$NoOpen,
    [switch]$UseM19
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$ts = Get-Date -Format "yyyyMMdd_HHmmss"

if ($UseM19) {
    $TrainName = "m19_text_v2"
    $TrainDirRel = "data/selfplay/m19_text_v2"
    $TrainDirWin = "data\selfplay\m19_text_v2"
} else {
    $TrainName = "m13_arch"
    $TrainDirRel = "data/selfplay/m13_arch"
    $TrainDirWin = "data\selfplay\m13_arch"
}

New-Item -ItemType Directory -Force -Path (Join-Path $RepoRoot "$TrainDirWin\logs") | Out-Null

function Test-PortOpen([int]$Port) {
    $client = New-Object System.Net.Sockets.TcpClient
    try {
        $ar = $client.BeginConnect("127.0.0.1", $Port, $null, $null)
        $ok = $ar.AsyncWaitHandle.WaitOne(700, $false)
        if ($ok) {
            $client.EndConnect($ar)
            return $true
        }
        return $false
    } catch {
        return $false
    } finally {
        $client.Close()
    }
}

$trainAlive = @(Get-CimInstance Win32_Process | Where-Object {
    $_.Name -match "python" -and
    $_.CommandLine -match "run_selfplay_loop\.py" -and
    $_.CommandLine -match $TrainName
}).Count -gt 0
$webuiAlive = Test-PortOpen 18765
$lobbyAlive = Test-PortOpen 7911

if ($DryRun) {
    $dryCdb = "assets/cards.cdb"
    $dryExtraScript = ""
    $dryManifest = Join-Path $RepoRoot "data\cache\expansions\manifest.json"
    if (Test-Path -LiteralPath $dryManifest -PathType Leaf) {
        try {
            $m = Get-Content -LiteralPath $dryManifest -Raw -Encoding UTF8 | ConvertFrom-Json
            if ($m -and $m.has_expansions -eq $true -and -not [string]::IsNullOrWhiteSpace([string]$m.active_cdb)) {
                $rawCdb = [string]$m.active_cdb
                $fullCdb = if ([System.IO.Path]::IsPathRooted($rawCdb)) { $rawCdb } else { Join-Path $RepoRoot $rawCdb }
                if (Test-Path -LiteralPath $fullCdb -PathType Leaf) {
                    $dryCdb = $rawCdb.Replace("\", "/")
                    $rawScr = [string]$m.extra_script_dir
                    if (-not [string]::IsNullOrWhiteSpace($rawScr)) {
                        $fullScr = if ([System.IO.Path]::IsPathRooted($rawScr)) { $rawScr } else { Join-Path $RepoRoot $rawScr }
                        if (Test-Path -LiteralPath $fullScr -PathType Container) {
                            $dryExtraScript = $rawScr.Replace("\", "/")
                        }
                    }
                }
            }
        } catch {
            # Fallback to base assets/cards.cdb
        }
    }
    Write-Host "[self-test] target=$TrainName trainAlive=$trainAlive webui18765=$webuiAlive lobby7911=$lobbyAlive cdb=$dryCdb extraScriptDir=$dryExtraScript"
    exit 0
}

if ($trainAlive) {
    Write-Host "[SKIP] $TrainName trainer already running."
} else {
    $stopFile = Join-Path $RepoRoot "$TrainDirWin\STOP"
    if (Test-Path -LiteralPath $stopFile) {
        Remove-Item -Force -LiteralPath $stopFile -ErrorAction SilentlyContinue
    }
    $trainLog = Join-Path $RepoRoot "$TrainDirWin\logs\detached_console_$ts.log"
    $psScript = Join-Path $RepoRoot "scripts\start_overnight_train.ps1"
    if ($UseM19) {
        # M19.4a recommended config: entity_crossattn_v2 + M19.2 priv critic + SHM v2 FP16 (-16.4% GPU latency, 50.2% vs FP32 over 512g)
        $trainCmd = "cmd.exe /c powershell.exe -NoProfile -ExecutionPolicy Bypass -File `"$psScript`" -WorkDir $TrainDirRel -Harness build_m19/headless_harness.exe -ArchPreset entity_crossattn_v2 -CardTextEmb data/cache/card_text_emb.npz -PrivLossWeight 0.25 -PrivDistillAlpha 0.10 -AuxLossWeight 0.15 -ValueLossWeight 0.5 -Lr 1.0e-4 -Dropout 0.20 -WeightDecay 1e-4 -CollectAgent neural_search -RootSearch gumbel -GumbelM 6 -SearchBudget 20 -SearchMaxMs 450 -PcrFullProb 0.45 -PcrFastTemp 0.35 -WindowShards 8 -KeepShards 12 -BatchSize 128 -Epochs 2 -Patience 1 -WarmStartLatest -InferBackend shm_gpu -InferPrecision fp16 -InferWorkers 12 -CorrectionShard data/annotations/corrections.csr.npz -CorrectionMixRatio 0.04 -CorrectionMaxRepeats 5 -CorrectionLabelSmoothing 0.05 -GateMinGoingSecondWr 0.30 -GateMinHoldoutWr 0.32 -InitPt data/selfplay/m13_arch/models/champion.pt -InitOnnx data/selfplay/m13_arch/models/champion.onnx -LiveLoop -Continuous > `"$trainLog`" 2>&1"
    } else {
        $trainCmd = "cmd.exe /c powershell.exe -NoProfile -ExecutionPolicy Bypass -File `"$psScript`" -WorkDir $TrainDirRel -ArchPreset entity_crossattn_v1 -AuxLossWeight 0.15 -ValueLossWeight 1.0 -Lr 1.5e-4 -Dropout 0.20 -WeightDecay 1e-4 -CollectAgent neural_search -RootSearch gumbel -GumbelM 6 -SearchBudget 20 -SearchMaxMs 450 -PcrFullProb 0.45 -PcrFastTemp 0.35 -WindowShards 8 -KeepShards 12 -Epochs 4 -Patience 2 -WarmStartLatest -InferBackend shm_gpu -InferPrecision fp32 -InferWorkers 12 -CorrectionShard data/annotations/corrections.csr.npz -CorrectionMixRatio 0.04 -CorrectionMaxRepeats 5 -CorrectionLabelSmoothing 0.05 -GateMinGoingSecondWr 0.30 -GateMinHoldoutWr 0.32 -InitPt data/selfplay/m13_arch/models/init_champion.pt -InitOnnx data/selfplay/m13_arch/models/init_champion.onnx -LiveLoop -Continuous > `"$trainLog`" 2>&1"
    }
    $r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{ CommandLine = $trainCmd; CurrentDirectory = $RepoRoot }
    if ($r.ReturnValue -ne 0) { throw "Failed to start $TrainName (WMI rc=$($r.ReturnValue))" }
    Write-Host "[OK] $TrainName started (WMI PID=$($r.ProcessId)) -> $trainLog"
}

if ($webuiAlive) {
    Write-Host "[SKIP] WebUI already listening on 127.0.0.1:18765."
} else {
    $webuiLog = Join-Path $RepoRoot "data\webui_detached_$ts.log"
    $pyExe = Join-Path $RepoRoot ".venv\Scripts\python.exe"
    $webuiScript = Join-Path $RepoRoot "scripts\ygo_webui.py"
    $webuiCmd = "cmd.exe /c `"`"$pyExe`" `"$webuiScript`" --no-open --train-dir $TrainDirRel > `"$webuiLog`" 2>&1`""
    $r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{ CommandLine = $webuiCmd; CurrentDirectory = $RepoRoot }
    if ($r.ReturnValue -ne 0) { throw "Failed to start WebUI (WMI rc=$($r.ReturnValue))" }
    Write-Host "[OK] WebUI started (WMI PID=$($r.ProcessId)) -> $webuiLog"
}

if ($lobbyAlive) {
    Write-Host "[SKIP] Lobby host already listening on 127.0.0.1:7911."
} else {
    $lobbyLog = Join-Path $RepoRoot "data\lobby_7911_detached_$ts.log"
    $harnessExe = Join-Path $RepoRoot "build\headless_harness.exe"
    $lobbyCdbArg = "assets/cards.cdb"
    $lobbyExtraScriptDir = ""
    $manifestPath = Join-Path $RepoRoot "data\cache\expansions\manifest.json"
    if (Test-Path -LiteralPath $manifestPath -PathType Leaf) {
        try {
            $manifest = Get-Content -LiteralPath $manifestPath -Raw -Encoding UTF8 | ConvertFrom-Json
            if ($manifest -and $manifest.has_expansions -eq $true -and -not [string]::IsNullOrWhiteSpace([string]$manifest.active_cdb)) {
                $rawCdb = [string]$manifest.active_cdb
                $cdbFull = if ([System.IO.Path]::IsPathRooted($rawCdb)) { $rawCdb } else { Join-Path $RepoRoot $rawCdb }
                if (Test-Path -LiteralPath $cdbFull -PathType Leaf) {
                    $lobbyCdbArg = $rawCdb.Replace("\", "/")
                    $rawScr = [string]$manifest.extra_script_dir
                    if (-not [string]::IsNullOrWhiteSpace($rawScr)) {
                        $scrFull = if ([System.IO.Path]::IsPathRooted($rawScr)) { $rawScr } else { Join-Path $RepoRoot $rawScr }
                        if (Test-Path -LiteralPath $scrFull -PathType Container) {
                            $lobbyExtraScriptDir = $rawScr.Replace("\", "/")
                        }
                    }
                } else {
                    Write-Warning "[WARN] expansion active_cdb missing: $cdbFull; falling back to assets/cards.cdb"
                }
            }
        } catch {
            Write-Warning "[WARN] failed to parse expansion manifest ($manifestPath): $_; falling back to assets/cards.cdb"
        }
    }
    $extraScriptClause = ""
    if (-not [string]::IsNullOrWhiteSpace($lobbyExtraScriptDir)) {
        $extraScriptClause = " --extra-script-dir `"$lobbyExtraScriptDir`""
    }
    $lobbyCmd = "cmd.exe /c `"`"$harnessExe`" --tcp-lobby-port 7911 --tcp-host-bind 127.0.0.1 --lobby-mode single --cdb `"$lobbyCdbArg`"$extraScriptClause > `"$lobbyLog`" 2>&1`""
    $r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{ CommandLine = $lobbyCmd; CurrentDirectory = $RepoRoot }
    if ($r.ReturnValue -ne 0) { throw "Failed to start Lobby :7911 (WMI rc=$($r.ReturnValue))" }
    $extraInfo = if ($lobbyExtraScriptDir) { ", extra_script_dir=$lobbyExtraScriptDir" } else { "" }
    Write-Host "[OK] Lobby :7911 started (WMI PID=$($r.ProcessId), cdb=$lobbyCdbArg$extraInfo) -> $lobbyLog"
}

if (-not $NoOpen) {
    Start-Sleep -Seconds 2
    Start-Process "http://127.0.0.1:18765/"
}
Write-Host ""
Write-Host "Done. WebUI: http://127.0.0.1:18765/  |  Lobby: 127.0.0.1:7911"
