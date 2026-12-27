param(
    [string]$WorkDir = "data/selfplay/m19_text_v2",
    [int]$WaitSec = 90,
    [switch]$Force,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$WorkDirAbs = if ([System.IO.Path]::IsPathRooted($WorkDir)) { $WorkDir } else { Join-Path $RepoRoot $WorkDir }
$WorkTag = Split-Path -Leaf $WorkDirAbs
$StopFile = Join-Path $WorkDirAbs "STOP"
$LockFile = Join-Path $WorkDirAbs ".train.lock"

function Get-TargetProcesses {
    $all = @(Get-CimInstance Win32_Process -ErrorAction SilentlyContinue)
    $selected = @{}

    # 1. Seed set: launcher / loop / trainer strictly scoped to WorkDir tag
    foreach ($p in $all) {
        $cmd = [string]$p.CommandLine
        if ([string]::IsNullOrWhiteSpace($cmd)) { continue }
        $isM19Owner = (
            ($p.Name -match "powershell|pwsh|cmd" -and $cmd -match "start_overnight_train\.ps1" -and $cmd -match [regex]::Escape($WorkTag)) -or
            ($p.Name -match "python" -and $cmd -match "run_selfplay_loop\.py" -and $cmd -match [regex]::Escape($WorkTag)) -or
            ($p.Name -match "python" -and $cmd -match "train_pv_smoke\.py" -and $cmd -match [regex]::Escape($WorkTag)) -or
            ($p.Name -eq "headless_harness.exe" -and $cmd -match "build_m19[/\\]headless_harness\.exe") -or
            ($p.Name -match "python" -and $cmd -match "batch_infer_server\.py" -and $cmd -match [regex]::Escape($WorkTag))
        )
        if ($isM19Owner -and $p.ProcessId -ne $PID) {
            $selected[[int]$p.ProcessId] = $p
        }
    }

    # 2. Expand strictly to descendants of matched loop/launcher processes (e.g. batch_infer_server.py)
    $changed = $true
    while ($changed) {
        $changed = $false
        foreach ($p in $all) {
            $ppid = [int]$p.ParentProcessId
            $pidInt = [int]$p.ProcessId
            if ($selected.ContainsKey($ppid) -and -not $selected.ContainsKey($pidInt) -and $pidInt -ne $PID) {
                $cmd = [string]$p.CommandLine
                # Never touch live lobby :7911 or WebUI :18765
                if ($cmd -match "--tcp-lobby-port|ygo_webui\.py") { continue }
                $selected[$pidInt] = $p
                $changed = $true
            }
        }
    }

    return @($selected.Values | Sort-Object ProcessId)
}

function Test-PortOpen([int]$Port) {
    $client = New-Object System.Net.Sockets.TcpClient
    try {
        $ar = $client.BeginConnect("127.0.0.1", $Port, $null, $null)
        if ($ar.AsyncWaitHandle.WaitOne(500, $false)) {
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

$targets = Get-TargetProcesses
Write-Host "=== ygo-duel-ai M19 Stop Tool ===" -ForegroundColor Cyan
Write-Host "WorkDir : $WorkDirAbs"
Write-Host "Mode    : $(if ($DryRun) { 'DRY-RUN' } elseif ($Force) { 'FORCE' } else { 'GRACEFUL (STOP sentinel)' })"
Write-Host "Matched : $($targets.Count) process(es)"
foreach ($p in $targets) {
    $shortCmd = [string]$p.CommandLine
    if ($shortCmd.Length -gt 120) { $shortCmd = $shortCmd.Substring(0, 120) + "..." }
    Write-Host ("  PID={0,-6} {1,-22} {2}" -f $p.ProcessId, $p.Name, $shortCmd)
}

if ($DryRun) {
    $w18765 = Test-PortOpen 18765
    $l7911 = Test-PortOpen 7911
    Write-Host "[self-test] stopFileExists=$(Test-Path -LiteralPath $StopFile) lockExists=$(Test-Path -LiteralPath $LockFile) webui18765=$w18765 lobby7911=$l7911"
    exit 0
}

if (-not (Test-Path -LiteralPath $WorkDirAbs)) {
    Write-Host "[SKIP] WorkDir does not exist: $WorkDirAbs" -ForegroundColor Yellow
    exit 0
}

# 1. Always write STOP sentinel first so daemon loop never auto-restarts
New-Item -ItemType File -Force -Path $StopFile | Out-Null
Write-Host "[OK] Created STOP sentinel: $StopFile" -ForegroundColor Green

if ($targets.Count -eq 0) {
    if (Test-Path -LiteralPath $LockFile) {
        Remove-Item -Force -LiteralPath $LockFile -ErrorAction SilentlyContinue
        Write-Host "[OK] Removed stale lock: $LockFile" -ForegroundColor Yellow
    }
    Write-Host "[DONE] No M19 training processes running."
    Write-Host "Status  : WebUI:18765=$(Test-PortOpen 18765)  Lobby:7911=$(Test-PortOpen 7911) (untouched)"
    exit 0
}

# 2. Wait for graceful exit
$deadline = (Get-Date).AddSeconds($(if ($Force) { 3 } else { [Math]::Max(5, $WaitSec) }))
while ((Get-Date) -lt $deadline) {
    Start-Sleep -Seconds 2
    $alive = Get-TargetProcesses
    if ($alive.Count -eq 0) {
        Write-Host "[DONE] All M19 training processes exited gracefully." -ForegroundColor Green
        break
    }
    $left = [int]($deadline - (Get-Date)).TotalSeconds
    if ($left -lt 0) { $left = 0 }
    Write-Host "  Waiting for $($alive.Count) process(es) to exit... (${left}s left)"
}

# 3. Force stop if requested and still alive
$remaining = Get-TargetProcesses
if ($remaining.Count -gt 0 -and $Force) {
    Write-Host "[FORCE] Terminating $($remaining.Count) remaining M19 process(es)..." -ForegroundColor Yellow
    # Kill deepest children first (harness/infer/train) before loop/launcher
    $ordered = @($remaining | Sort-Object @{ Expression = {
        if ($_.Name -eq "headless_harness.exe") { 0 }
        elseif ($_.CommandLine -match "batch_infer_server\.py|train_pv_smoke\.py") { 1 }
        elseif ($_.CommandLine -match "run_selfplay_loop\.py") { 2 }
        else { 3 }
    }})
    foreach ($p in $ordered) {
        try {
            Stop-Process -Id ([int]$p.ProcessId) -Force -ErrorAction SilentlyContinue
            Write-Host "  Killed PID=$($p.ProcessId) ($($p.Name))"
        } catch {
            Write-Warning "  Failed to kill PID=$($p.ProcessId): $_"
        }
    }
    Start-Sleep -Seconds 2
    $remaining = Get-TargetProcesses
}

# 4. Clean stale .train.lock only when zero matching processes remain
if ($remaining.Count -eq 0) {
    if (Test-Path -LiteralPath $LockFile) {
        Remove-Item -Force -LiteralPath $LockFile -ErrorAction SilentlyContinue
        Write-Host "[OK] Removed stale lock: $LockFile" -ForegroundColor Yellow
    }
    Write-Host "[DONE] M19 training stopped cleanly (0 residual processes, 0 lock)." -ForegroundColor Green
} else {
    Write-Host "[WARN] $($remaining.Count) process(es) still running (likely finishing current duel/step)." -ForegroundColor Yellow
    Write-Host "       Run 'stop_m19_train.bat --force' to terminate immediately." -ForegroundColor Yellow
}

Write-Host "Status  : WebUI:18765=$(Test-PortOpen 18765)  Lobby:7911=$(Test-PortOpen 7911) (untouched)"
exit $(if ($remaining.Count -eq 0) { 0 } else { 1 })
