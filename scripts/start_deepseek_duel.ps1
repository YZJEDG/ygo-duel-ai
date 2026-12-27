param(
    [string]$HostAddr = "127.0.0.1",
    [int]$Port = 7911,
    [string]$Name = "DeepSeek_AI",
    [string]$RoomPass = "",
    [string]$Deck = "random",
    [string]$Model = "deepseek-flash",
    [ValidateSet("off", "low", "smart", "high", "max")]
    [string]$ThinkLevel = "smart",
    [ValidateSet("llm", "hybrid")]
    [string]$Route = "llm",
    [ValidateSet("normal", "deep")]
    [string]$Depth = "normal",
    [double]$LookaheadMs = 600.0,
    [string]$BaseUrl = "https://api.deepseek.com/v1",
    [double]$LlmTimeout = 25.0,
    [string]$DeckPoolDir = "",
    [double]$SocketTimeout = 1800.0,
    [switch]$Stateless,
    [switch]$Reflect,
    [switch]$NoReflect,
    [switch]$NoLookahead,
    [switch]$Once,
    [double]$ReconnectDelaySec = 1.5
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

Write-Host "=== ygo-duel-ai DeepSeek Harness (DSH) 实机对战启动器 ===" -ForegroundColor Cyan
Write-Host ("目标大厅 : {0}:{1}  |  AI昵称: {2}  |  模型: {3}  |  思考档位: {4}  |  路由: {5}  |  深度: {6}" -f $HostAddr, $Port, $Name, $Model, $ThinkLevel, $Route, $Depth)
Write-Host ("卡组策略 : {0}  |  赛后自动换卡组: ON  |  常驻守房: {1}" -f $Deck, $(if ($Once) { "OFF(-Once)" } else { "ON" }))
Write-Host ("连续会话 : {0}  |  赛后复盘日志: {1}  |  沙盒前瞻: {2} ({3}ms)" -f $(if ($Stateless) { "OFF(-Stateless)" } else { "ON(Stateful)" }), $(if ($NoReflect) { "OFF(-NoReflect)" } else { "ON(默认)" }), $(if ($NoLookahead) { "OFF(-NoLookahead)" } else { "ON" }), $LookaheadMs)

# 1. Check DeepSeek API key / .env.deepseek
$EnvFile = Resolve-LocalPath ".env.deepseek"
$EnvExample = Resolve-LocalPath ".env.deepseek.example"
$HasKey = -not [string]::IsNullOrWhiteSpace($env:DEEPSEEK_API_KEY)
if (-not $HasKey -and (Test-Path -LiteralPath $EnvFile -PathType Leaf)) {
    foreach ($ln in (Get-Content -LiteralPath $EnvFile -Encoding UTF8)) {
        $t = $ln.Trim()
        if ($t -match '^DEEPSEEK_API_KEY\s*=\s*(.+)$') {
            $val = $matches[1].Trim().Trim('"').Trim("'")
            if (-not [string]::IsNullOrWhiteSpace($val) -and $val -notmatch 'your_deepseek_api_key') {
                $HasKey = $true
                break
            }
        }
    }
}
if ($HasKey) {
    Write-Host "[OK] 检测到 DEEPSEEK_API_KEY 已配置（不会在控制台打印明文 Key）。" -ForegroundColor Green
} else {
    if (-not (Test-Path -LiteralPath $EnvExample -PathType Leaf)) {
        $ExampleContent = @(
            "# DeepSeek Harness API 配置文件（复制为 .env.deepseek 后填入你的真实 Key）"
            "# 注意：.env.deepseek 已加入 .gitignore，不会被提交到 Git"
            "DEEPSEEK_API_KEY=your_deepseek_api_key_here"
            "DEEPSEEK_BASE_URL=https://api.deepseek.com/v1"
            "DEEPSEEK_MODEL=deepseek-flash"
        ) -join "`r`n"
        [System.IO.File]::WriteAllText($EnvExample, $ExampleContent + "`r`n", (New-Object System.Text.UTF8Encoding($false)))
    }
    Write-Host "[WARN] 未检测到 DEEPSEEK_API_KEY 或有效的 .env.deepseek！" -ForegroundColor Yellow
    Write-Host "       已准备模板文件: .env.deepseek.example" -ForegroundColor Gray
    Write-Host "       请复制为 .env.deepseek 并填入你的 DeepSeek API Key，否则将自动降级到本地备用决策。" -ForegroundColor Gray
}

# 2. Check DIY expansion manifest
$ManifestPath = Resolve-LocalPath "data\cache\expansions\manifest.json"
if (Test-Path -LiteralPath $ManifestPath -PathType Leaf) {
    try {
        $m = Get-Content -LiteralPath $ManifestPath -Raw -Encoding UTF8 | ConvertFrom-Json
        Write-Host ("[OK] DIY 扩展缓存已就绪: {0} 张扩展卡 / {1} 个脚本 ({2})" -f $m.expansion_cards_count, $m.expansion_scripts_count, $m.active_cdb) -ForegroundColor Green
    } catch {
        Write-Host "[WARN] 读取 manifest.json 失败，建议重新运行 scripts\expansion_sync.py" -ForegroundColor Yellow
    }
} else {
    Write-Host "[WARN] 未找到 data\cache\expansions\manifest.json，请先运行 scripts\expansion_sync.py 同步 DIY 扩展。" -ForegroundColor Yellow
}

# 3. Check local lobby connectivity
$LobbyUp = Test-TcpPortOpen -TargetHost $HostAddr -TargetPort $Port -TimeoutMs 1500
if (-not $LobbyUp) {
    Write-Host ("[WARN] 本地大厅 {0}:{1} 当前不可达！请先确认 headless_harness.exe 大厅已在监听 {1} 端口。" -f $HostAddr, $Port) -ForegroundColor Yellow
    exit 1
}
Write-Host ("[OK] 本地大厅 {0}:{1} 连通正常。" -f $HostAddr, $Port) -ForegroundColor Green

# 4. Check Sakura FRP status & remote address
$FrpProcs = Get-Process -ErrorAction SilentlyContinue | Where-Object {
    $_.ProcessName -match '^(SakuraLauncher|SakuraFrpService|frpc)$'
}
if ($FrpProcs) {
    $FrpNames = ($FrpProcs | Select-Object -ExpandProperty ProcessName -Unique) -join ", "
    Write-Host ("[OK] 樱花 FRP 进程运行中: {0}" -f $FrpNames) -ForegroundColor Green
} else {
    Write-Host "[INFO] 未检测到樱花 FRP 进程 (SakuraLauncher / SakuraFrpService / frpc)，仅支持本机直连。" -ForegroundColor Yellow
}

$RemoteAddr = "frp-tip.com:35017"
$LastCfgPath = Resolve-LocalPath "data\tui_last_config.json"
if (Test-Path -LiteralPath $LastCfgPath -PathType Leaf) {
    try {
        $lc = Get-Content -LiteralPath $LastCfgPath -Raw -Encoding UTF8 | ConvertFrom-Json
        if (-not [string]::IsNullOrWhiteSpace([string]$lc.remote_game_addr)) {
            $RemoteAddr = [string]$lc.remote_game_addr
        }
    } catch {}
}

Write-Host ""
Write-Host "连接方式：" -ForegroundColor Cyan
Write-Host ("  本机直连 : MDPro3 -> 联机模式 -> 地址填 127.0.0.1 端口 {0}" -f $Port) -ForegroundColor White
Write-Host ("  远程联机 : MDPro3 -> 联机模式 -> 地址填 {0}" -f $RemoteAddr) -ForegroundColor White
Write-Host "  房内指令 : !deck list | !deck random | !deck llm | !deck 灵征龙 | !deck 方界" -ForegroundColor Gray
Write-Host "  思考指令 : !think | !think off|low|smart|high|max" -ForegroundColor Gray
Write-Host "  路由指令 : !route | !route llm|hybrid" -ForegroundColor Gray
Write-Host "  深度指令 : !depth | !depth normal|deep" -ForegroundColor Gray
Write-Host ""

# 5. Locate Python, Bridge, Harness, Fallback Model
$PythonExe = Resolve-LocalPath ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $PythonExe -PathType Leaf)) {
    $PythonExe = "python"
}
$BridgeScript = Resolve-LocalPath "scripts\ygo_tcp_bridge.py"
$HarnessRel = "build_m20/headless_harness.exe"
if (-not (Test-Path -LiteralPath (Resolve-LocalPath $HarnessRel) -PathType Leaf)) {
    $HarnessRel = "build_m19/headless_harness.exe"
}
if (-not (Test-Path -LiteralPath (Resolve-LocalPath $HarnessRel) -PathType Leaf)) {
    $HarnessRel = "build/headless_harness.exe"
}
$FallbackModel = "data/selfplay/m19_text_v2/models/lobby_m19.onnx"
if (-not (Test-Path -LiteralPath (Resolve-LocalPath $FallbackModel) -PathType Leaf)) {
    $FallbackModel = "data/selfplay/m19_text_v2/models/champion.onnx"
}
if (-not (Test-Path -LiteralPath (Resolve-LocalPath $FallbackModel) -PathType Leaf)) {
    $FallbackModel = "data/selfplay/m11_local/models/champion.onnx"
}

$ArgsList = @(
    $BridgeScript,
    "--backend", "llm",
    "--name", $Name,
    "--mode", "auto",
    "--deck", $Deck,
    "--auto-redeck-after-duel",
    "--host", $HostAddr,
    "--port", "$Port",
    "--llm-model", $Model,
    "--think-level", $ThinkLevel,
    "--llm-route", $Route,
    "--llm-depth", $Depth,
    "--llm-lookahead-ms", "$LookaheadMs",
    "--llm-base-url", $BaseUrl,
    "--llm-timeout", "$LlmTimeout",
    "--timeout", "$SocketTimeout",
    "--harness", $HarnessRel,
    "--model", $FallbackModel
)
if (-not [string]::IsNullOrWhiteSpace($RoomPass)) {
    $ArgsList += @("--pass", $RoomPass)
}
if (-not [string]::IsNullOrWhiteSpace($DeckPoolDir)) {
    $ArgsList += @("--deck-pool-dir", $DeckPoolDir)
}
if ($Stateless) {
    $ArgsList += "--stateless-llm"
}
if (-not $NoReflect) {
    $ArgsList += "--post-duel-reflect"
}
if ($NoLookahead) {
    $ArgsList += "--no-llm-shadow-lookahead"
} else {
    $ArgsList += "--llm-shadow-lookahead"
}

$Round = 1
while ($true) {
    Write-Host ""
    Write-Host ("=== [DSH 常驻守房] 第 {0} 局准备进房（按 Ctrl+C 停止）===" -f $Round) -ForegroundColor Cyan
    & $PythonExe @ArgsList
    $LastCode = $LASTEXITCODE
    if ($Once) {
        exit $LastCode
    }
    Write-Host ("[INFO] 第 {0} 局已退出 (code={1})，{2}s 后自动重连守房并随机换卡组..." -f $Round, $LastCode, $ReconnectDelaySec) -ForegroundColor Yellow
    Start-Sleep -Milliseconds ([int]([math]::Max(0.2, $ReconnectDelaySec) * 1000))
    while (-not (Test-TcpPortOpen -TargetHost $HostAddr -TargetPort $Port -TimeoutMs 1500)) {
        Write-Host ("[WAIT] 大厅 {0}:{1} 暂不可达，3s 后重试（按 Ctrl+C 停止）..." -f $HostAddr, $Port) -ForegroundColor Gray
        Start-Sleep -Seconds 3
    }
    $Round++
}
