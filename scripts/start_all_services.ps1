param(
    [switch]$DryRun,
    [switch]$NoOpen
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$ts = Get-Date -Format "yyyyMMdd_HHmmss"

New-Item -ItemType Directory -Force -Path (Join-Path $RepoRoot "data\selfplay\m13_arch\logs") | Out-Null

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
    $_.CommandLine -match "m13_arch"
}).Count -gt 0
$webuiAlive = Test-PortOpen 18765
$lobbyAlive = Test-PortOpen 7911

if ($DryRun) {
    Write-Host "[self-test] trainAlive=$trainAlive webui18765=$webuiAlive lobby7911=$lobbyAlive"
    exit 0
}

if ($trainAlive) {
    Write-Host "[SKIP] m13_arch trainer already running."
} else {
    $stopFile = Join-Path $RepoRoot "data\selfplay\m13_arch\STOP"
    if (Test-Path -LiteralPath $stopFile) {
        Remove-Item -Force -LiteralPath $stopFile -ErrorAction SilentlyContinue
    }
    $trainLog = Join-Path $RepoRoot "data\selfplay\m13_arch\logs\detached_console_$ts.log"
    $psScript = Join-Path $RepoRoot "scripts\start_overnight_train.ps1"
    $trainCmd = "cmd.exe /c powershell.exe -NoProfile -ExecutionPolicy Bypass -File `"$psScript`" -WorkDir data/selfplay/m13_arch -ArchPreset entity_crossattn_v1 -AuxLossWeight 0.15 -ValueLossWeight 2.5 -CollectAgent neural_search -RootSearch gumbel -GumbelM 4 -SearchBudget 12 -SearchMaxMs 350 -PcrFullProb 0.25 -PcrFastTemp 0.35 -WindowShards 8 -KeepShards 12 -Epochs 3 -InferBackend shm_gpu -InferPrecision fp32 -InferWorkers 12 -CorrectionShard data/annotations/corrections.csr.npz -CorrectionMixRatio 0.04 -CorrectionMaxRepeats 5 -CorrectionLabelSmoothing 0.05 -GateMinGoingSecondWr 0.30 -GateMinHoldoutWr 0.32 -InitPt data/selfplay/m13_arch/models/init_champion.pt -InitOnnx data/selfplay/m13_arch/models/init_champion.onnx -LiveLoop -Continuous > `"$trainLog`" 2>&1"
    $r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{ CommandLine = $trainCmd; CurrentDirectory = $RepoRoot }
    if ($r.ReturnValue -ne 0) { throw "Failed to start m13_arch (WMI rc=$($r.ReturnValue))" }
    Write-Host "[OK] m13_arch started (WMI PID=$($r.ProcessId)) -> $trainLog"
}

if ($webuiAlive) {
    Write-Host "[SKIP] WebUI already listening on 127.0.0.1:18765."
} else {
    $webuiLog = Join-Path $RepoRoot "data\webui_detached_$ts.log"
    $pyExe = Join-Path $RepoRoot ".venv\Scripts\python.exe"
    $webuiScript = Join-Path $RepoRoot "scripts\ygo_webui.py"
    $webuiCmd = "cmd.exe /c `"`"$pyExe`" `"$webuiScript`" --no-open --train-dir data/selfplay/m13_arch > `"$webuiLog`" 2>&1`""
    $r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{ CommandLine = $webuiCmd; CurrentDirectory = $RepoRoot }
    if ($r.ReturnValue -ne 0) { throw "Failed to start WebUI (WMI rc=$($r.ReturnValue))" }
    Write-Host "[OK] WebUI started (WMI PID=$($r.ProcessId)) -> $webuiLog"
}

if ($lobbyAlive) {
    Write-Host "[SKIP] Lobby host already listening on 127.0.0.1:7911."
} else {
    $lobbyLog = Join-Path $RepoRoot "data\lobby_7911_detached_$ts.log"
    $harnessExe = Join-Path $RepoRoot "build\headless_harness.exe"
    $lobbyCmd = "cmd.exe /c `"`"$harnessExe`" --tcp-lobby-port 7911 --tcp-host-bind 127.0.0.1 --lobby-mode single --cdb assets/cards.cdb > `"$lobbyLog`" 2>&1`""
    $r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{ CommandLine = $lobbyCmd; CurrentDirectory = $RepoRoot }
    if ($r.ReturnValue -ne 0) { throw "Failed to start Lobby :7911 (WMI rc=$($r.ReturnValue))" }
    Write-Host "[OK] Lobby :7911 started (WMI PID=$($r.ProcessId)) -> $lobbyLog"
}

if (-not $NoOpen) {
    Start-Sleep -Seconds 2
    Start-Process "http://127.0.0.1:18765/"
}
Write-Host ""
Write-Host "Done. WebUI: http://127.0.0.1:18765/  |  Lobby: 127.0.0.1:7911"
