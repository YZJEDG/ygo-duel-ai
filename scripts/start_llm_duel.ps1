param(
    [string]$HostAddr = "127.0.0.1",
    [int]$Port = 7911,
    [string]$Name = "LLM_AI",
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

function Read-DotEnvPairs([string]$Path) {
    $map = @{}
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) {
        return $map
    }
    foreach ($ln in (Get-Content -LiteralPath $Path -Encoding UTF8)) {
        $t = $ln.Trim()
        if ([string]::IsNullOrWhiteSpace($t) -or $t.StartsWith("#")) {
            continue
        }
        if ($t -match '^([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$') {
            $k = $matches[1].Trim()
            $v = $matches[2].Trim()
            if (($v.StartsWith('"') -and $v.EndsWith('"') -and $v.Length -ge 2) -or
                ($v.StartsWith("'") -and $v.EndsWith("'") -and $v.Length -ge 2)) {
                $v = $v.Substring(1, $v.Length - 2)
            }
            $map[$k] = $v
        }
    }
    return $map
}

function Test-PlaceholderApiKey([string]$Val) {
    if ([string]::IsNullOrWhiteSpace($Val)) {
        return $true
    }
    if ($Val -match '(?i)(your_.*api_key|replace_me|placeholder|<.*>)') {
        return $true
    }
    return $false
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

# 1. Load LLM config: prefer .env.llm, seamlessly fall back to .env.deepseek
#    Generic aliases: LLM_API_KEY / LLM_BASE_URL / LLM_MODEL -> fallback DEEPSEEK_*
$EnvLlmFile = Resolve-LocalPath ".env.llm"
$EnvDsFile = Resolve-LocalPath ".env.deepseek"
$EnvLlmExample = Resolve-LocalPath ".env.llm.example"

$LoadedEnvSource = ""
$DotEnv = @{}
if (Test-Path -LiteralPath $EnvLlmFile -PathType Leaf) {
    $DotEnv = Read-DotEnvPairs -Path $EnvLlmFile
    $LoadedEnvSource = ".env.llm"
} elseif (Test-Path -LiteralPath $EnvDsFile -PathType Leaf) {
    $DotEnv = Read-DotEnvPairs -Path $EnvDsFile
    $LoadedEnvSource = ".env.deepseek"
}

function Get-ConfigValue([string[]]$Names, [string]$Fallback) {
    foreach ($n in $Names) {
        $ev = [Environment]::GetEnvironmentVariable($n)
        if (-not [string]::IsNullOrWhiteSpace($ev)) {
            return $ev.Trim()
        }
    }
    foreach ($n in $Names) {
        if ($DotEnv.ContainsKey($n) -and -not [string]::IsNullOrWhiteSpace([string]$DotEnv[$n])) {
            return ([string]$DotEnv[$n]).Trim()
        }
    }
    return $Fallback
}

$ResolvedApiKey = ""
$ApiKeySource = ""
foreach ($n in @("LLM_API_KEY", "DEEPSEEK_API_KEY")) {
    $ev = [Environment]::GetEnvironmentVariable($n)
    if (-not (Test-PlaceholderApiKey -Val $ev)) {
        $ResolvedApiKey = $ev.Trim()
        $ApiKeySource = "env:$n"
        break
    }
}
if ([string]::IsNullOrWhiteSpace($ResolvedApiKey) -and $LoadedEnvSource -ne "") {
    foreach ($n in @("LLM_API_KEY", "DEEPSEEK_API_KEY")) {
        if ($DotEnv.ContainsKey($n)) {
            $fv = [string]$DotEnv[$n]
            if (-not (Test-PlaceholderApiKey -Val $fv)) {
                $ResolvedApiKey = $fv.Trim()
                $ApiKeySource = "${LoadedEnvSource}:$n"
                break
            }
        }
    }
}

$EffectiveModel = $Model
if (-not $PSBoundParameters.ContainsKey("Model")) {
    $EffectiveModel = Get-ConfigValue -Names @("LLM_MODEL", "DEEPSEEK_MODEL") -Fallback $Model
}
$EffectiveBaseUrl = $BaseUrl
if (-not $PSBoundParameters.ContainsKey("BaseUrl")) {
    $EffectiveBaseUrl = Get-ConfigValue -Names @("LLM_BASE_URL", "DEEPSEEK_BASE_URL") -Fallback $BaseUrl
}

# Align environment variables expected by downstream scripts/deepseek_harness.py
if (-not [string]::IsNullOrWhiteSpace($ResolvedApiKey)) {
    $env:LLM_API_KEY = $ResolvedApiKey
    $env:DEEPSEEK_API_KEY = $ResolvedApiKey
}
if (-not [string]::IsNullOrWhiteSpace($EffectiveBaseUrl)) {
    $env:LLM_BASE_URL = $EffectiveBaseUrl
    $env:DEEPSEEK_BASE_URL = $EffectiveBaseUrl
}
if (-not [string]::IsNullOrWhiteSpace($EffectiveModel)) {
    $env:LLM_MODEL = $EffectiveModel
    $env:DEEPSEEK_MODEL = $EffectiveModel
}

Write-Host "=== ygo-duel-ai 通用 LLM Harness 实机对战启动器 ===" -ForegroundColor Cyan
Write-Host ("目标大厅 : {0}:{1}  |  AI昵称: {2}  |  模型: {3}  |  思考档位: {4}  |  路由: {5}  |  深度: {6}" -f $HostAddr, $Port, $Name, $EffectiveModel, $ThinkLevel, $Route, $Depth)
Write-Host ("接口地址 : {0}" -f $EffectiveBaseUrl) -ForegroundColor Gray
Write-Host ("卡组策略 : {0}  |  赛后自动换卡组: ON  |  常驻守房: {1}" -f $Deck, $(if ($Once) { "OFF(-Once)" } else { "ON" }))
Write-Host ("连续会话 : {0}  |  赛后复盘日志: {1}  |  沙盒前瞻: {2} ({3}ms)" -f $(if ($Stateless) { "OFF(-Stateless)" } else { "ON(Stateful)" }), $(if ($NoReflect) { "OFF(-NoReflect)" } else { "ON(默认)" }), $(if ($NoLookahead) { "OFF(-NoLookahead)" } else { "ON" }), $LookaheadMs)

if (-not [string]::IsNullOrWhiteSpace($ResolvedApiKey)) {
    Write-Host ("[OK] 检测到 LLM API Key 已配置（来源: {0}，不会在控制台打印明文 Key）。" -f $ApiKeySource) -ForegroundColor Green
} else {
    Write-Host "[WARN] 未检测到有效的 LLM_API_KEY / DEEPSEEK_API_KEY（已检查环境变量、.env.llm、.env.deepseek）！" -ForegroundColor Yellow
    if (Test-Path -LiteralPath $EnvLlmExample -PathType Leaf) {
        Write-Host "       请复制 .env.llm.example 为 .env.llm 并填入你的 API Key（或保留已有 .env.deepseek）。" -ForegroundColor Gray
    } else {
        Write-Host "       请参考 README_LLM_MCP.md 配置 .env.llm 或 .env.deepseek。" -ForegroundColor Gray
    }
    Write-Host "       未配置有效 Key 时将自动降级到本地备用决策。" -ForegroundColor Gray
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

$RemoteAddr = "frp.example.com:12345"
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
    "--llm-model", $EffectiveModel,
    "--think-level", $ThinkLevel,
    "--llm-route", $Route,
    "--llm-depth", $Depth,
    "--llm-lookahead-ms", "$LookaheadMs",
    "--llm-base-url", $EffectiveBaseUrl,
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
    Write-Host ("=== [LLM 常驻守房] 第 {0} 局准备进房（按 Ctrl+C 停止）===" -f $Round) -ForegroundColor Cyan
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
