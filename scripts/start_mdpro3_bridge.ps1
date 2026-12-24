param(
    [ValidateSet("copilot", "auto")]
    [string]$Mode = "copilot",
    [string]$HostAddr = "127.0.0.1",
    [int]$Port = 7911,
    [string]$Name = "YGO_AI",
    [string]$RoomPass = "",
    [string]$Deck = "assets/decks/fire_king_modern_ht.ydk",
    [string]$Model = "data/selfplay/m95_teacher_4m/models/champion.onnx",
    [string]$Cdb = "assets/cards.cdb",
    [string]$Version = "0x1360",
    [int]$TopK = 3,
    [ValidateSet("auto", "first", "second")]
    [string]$TurnOrder = "auto",
    [ValidateSet("random", "rock", "paper", "scissors")]
    [string]$HandChoice = "random",
    [string]$AdviceOut = "",
    [string]$StatusFile = "",
    [switch]$Observer
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$env:PYTHONUTF8 = "1"
$env:PYTHONUNBUFFERED = "1"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $RepoRoot

function Resolve-LocalPath([string]$RelOrAbs) {
    if ([string]::IsNullOrWhiteSpace($RelOrAbs)) {
        return ""
    }
    if ([System.IO.Path]::IsPathRooted($RelOrAbs)) {
        return $RelOrAbs
    }
    return (Join-Path $RepoRoot $RelOrAbs)
}

function Test-TcpPortOpen([string]$TargetHost, [int]$TargetPort, [int]$TimeoutMs = 1500) {
    $client = New-Object System.Net.Sockets.TcpClient
    try {
        $ar = $client.BeginConnect($TargetHost, $TargetPort, $null, $null)
        $waitOk = $ar.AsyncWaitHandle.WaitOne($TimeoutMs, $false)
        if (-not $waitOk) {
            return $false
        }
        $client.EndConnect($ar)
        return $true
    } catch {
        return $false
    } finally {
        $client.Close()
    }
}

$PythonExe = Resolve-LocalPath ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $PythonExe -PathType Leaf)) {
    $PythonExe = "python"
}
$BridgeScript = Resolve-LocalPath "scripts\ygo_tcp_bridge.py"
$HarnessExe = Resolve-LocalPath "build\headless_harness.exe"
$ModelAbs = Resolve-LocalPath $Model
$DeckAbs = Resolve-LocalPath $Deck

Write-Host "=== ygo-duel-ai MDPro3 / YGOPro TCP Bridge ===" -ForegroundColor Cyan
Write-Host ("Target : {0}:{1}  |  Mode: {2}  |  Version: {3}" -f $HostAddr, $Port, $Mode, $Version)
Write-Host ("Model  : {0}" -f $Model)

if (-not (Test-Path -LiteralPath $BridgeScript -PathType Leaf)) {
    Write-Host "[ERROR] Missing bridge script: $BridgeScript" -ForegroundColor Yellow
    exit 1
}
if (-not (Test-Path -LiteralPath $HarnessExe -PathType Leaf)) {
    Write-Host "[WARN] Missing build\headless_harness.exe; advisor will run in fallback mode." -ForegroundColor Yellow
}
if (-not (Test-Path -LiteralPath $ModelAbs -PathType Leaf)) {
    Write-Host "[WARN] Missing ONNX model at '$Model'; advisor will run in fallback mode." -ForegroundColor Yellow
}
if ($Mode -eq "auto" -and -not (Test-Path -LiteralPath $DeckAbs -PathType Leaf)) {
    Write-Host "[ERROR] Auto mode requires a valid deck file: $Deck" -ForegroundColor Yellow
    exit 1
}
if ($Mode -eq "auto" -and $Deck -like "*fire_king_modern_ht.ydk") {
    Write-Host "[NOTE] fire_king_modern_ht.ydk contains banned/limited cards under MDPro3 lflists (2026.7 / 2026.5 TCG / 2026.8 MD)." -ForegroundColor Yellow
    Write-Host "       Select 'N/A' (No Banlist) in MDPro3 room settings, or pass -Deck `"assets/decks/fire_king_p0.ydk`"." -ForegroundColor Gray
}

if (-not (Test-TcpPortOpen -TargetHost $HostAddr -TargetPort $Port -TimeoutMs 1500)) {
    Write-Host ""
    Write-Host ("[INFO] Port {0}:{1} is not reachable yet." -f $HostAddr, $Port) -ForegroundColor Yellow
    Write-Host "How to start MDPro3 / YGOPro host:" -ForegroundColor White
    Write-Host "  1. Open MDPro3 -> LAN Mode -> Create Host (default port 7911)." -ForegroundColor Gray
    Write-Host "  2. If using a room password, pass -RoomPass `"YOUR_PASS`"." -ForegroundColor Gray
    Write-Host "  3. Re-run: .\scripts\start_mdpro3_bridge.ps1 -Mode $Mode -HostAddr $HostAddr -Port $Port" -ForegroundColor Gray
    Write-Host ""
    exit 0
}

Write-Host ("[OK] Connected check passed for {0}:{1}. Starting bridge..." -f $HostAddr, $Port) -ForegroundColor Green

$ArgsList = @(
    $BridgeScript,
    "--host", $HostAddr,
    "--port", "$Port",
    "--name", $Name,
    "--deck", $Deck,
    "--model", $Model,
    "--harness", "build/headless_harness.exe",
    "--cdb", $Cdb,
    "--version", $Version,
    "--mode", $Mode,
    "--top-k", "$TopK",
    "--turn-order", $TurnOrder,
    "--hand-choice", $HandChoice
)
if (-not [string]::IsNullOrWhiteSpace($RoomPass)) {
    $ArgsList += @("--pass", $RoomPass)
}
if (-not [string]::IsNullOrWhiteSpace($AdviceOut)) {
    $ArgsList += @("--advice-out", $AdviceOut)
}
if (-not [string]::IsNullOrWhiteSpace($StatusFile)) {
    $ArgsList += @("--status-file", $StatusFile)
}
if ($Observer) {
    $ArgsList += @("--observer")
}

function Format-AdviceLine([string]$Line) {
    if ([string]::IsNullOrWhiteSpace($Line)) {
        return
    }
    try {
        $obj = $Line | ConvertFrom-Json
        if ($null -ne $obj.advice -and $null -ne $obj.advice.candidates) {
            $winPct = [math]::Round([double]$obj.advice.root_win_prob * 100.0, 1)
            $latMs = [math]::Round([double]$obj.advice.telemetry.search_ms, 2)
            $lpStr = ""
            if ($null -ne $obj.lp -and $obj.lp.Count -ge 2) {
                $lpStr = ("LP {0}/{1}" -f $obj.lp[0], $obj.lp[1])
            }
            Write-Host ""
            Write-Host ("[T{0} P=0x{1:X} {2}] WinProb={3}%  Eval={4}ms  ({5})" -f $obj.turn, [int]$obj.phase, $obj.decision_type, $winPct, $latMs, $lpStr) -ForegroundColor Cyan
            $rank = 1
            foreach ($cand in $obj.advice.candidates) {
                $cname = if ([string]::IsNullOrWhiteSpace([string]$cand.card_name)) { "-" } else { [string]$cand.card_name }
                $priorPct = [math]::Round([double]$cand.prior * 100.0, 1)
                $qPct = [math]::Round([double]$cand.q_value * 100.0, 1)
                Write-Host ("  #{0} {1,-14} | {2} (code={3}) | P={4}% Q={5}%" -f $rank, $cand.category, $cname, $cand.card_code, $priorPct, $qPct) -ForegroundColor White
                $rank++
            }
            return
        }
    } catch {
        # Plain text or summary JSON fallback
    }
    Write-Host $Line
}

& $PythonExe @ArgsList | ForEach-Object {
    if ($Mode -eq "copilot") {
        Format-AdviceLine $_
    } else {
        Write-Host $_
    }
}
exit $LASTEXITCODE
