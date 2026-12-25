# ygo-duel-ai LLM ↔ MCP 外交官实操指南

> **架构定位（沉默内核 + 薄外交官）**  
> `ygo-duel-ai` C++ 内核仅输出客观结构化数值（Top-K 候选动作、先验 `prior`、搜索估值 `q_value` / `visits`、当前胜率 `root_win_prob`、手坑信念概率、录像伏笔拐点与构筑胜率差）。  
> 外部 LLM（如 Antigravity、`dsh` / DSH Desktop、Claude Desktop 等）通过极薄的纯标准库 MCP 服务端 `scripts/mcp_diplomat_server.py`（`ygo-duel-ai-kernel v0.11.0`）调用内核，并负责将客观数值翻译为自然语言讲解、复盘建议或联机调度。

---

## 1. 快速接入与联通验证

### 1.1 Antigravity 接入配置

在以下任一配置文件中添加 `ygo-duel-ai` 服务（若使用本地 WebUI `scripts/ygo_webui.py` 的 MCP 面板，可直接检查挂载状态）：

- 主配置：`%USERPROFILE%\.gemini\config\mcp_config.json`
- 兼容配置：`%USERPROFILE%\.gemini\antigravity\mcp_config.json`

```json
{
  "mcpServers": {
    "ygo-duel-ai": {
      "command": "E:\\仓库\\代码项目\\YGO\\ygo-duel-ai\\.venv\\Scripts\\python.exe",
      "args": [
        "E:\\仓库\\代码项目\\YGO\\ygo-duel-ai\\scripts\\mcp_diplomat_server.py"
      ],
      "env": {
        "PYTHONUTF8": "1",
        "PYTHONUNBUFFERED": "1"
      }
    }
  }
}
```

### 1.2 DSH Desktop（`dsh`）接入配置

在 `%USERPROFILE%\.dsh\profiles\desktop\cordis.patch.yml` 中挂载同一 stdio MCP 入口（保持 `PYTHONUTF8=1` 与 `PYTHONUNBUFFERED=1`）：

```yaml
mcpServers:
  ygo-duel-ai:
    command: "E:\\仓库\\代码项目\\YGO\\ygo-duel-ai\\.venv\\Scripts\\python.exe"
    args:
      - "E:\\仓库\\代码项目\\YGO\\ygo-duel-ai\\scripts\\mcp_diplomat_server.py"
    env:
      PYTHONUTF8: "1"
      PYTHONUNBUFFERED: "1"
```

> **提示**：保存后重启 Antigravity / DSH，或启动 `scripts/ygo_webui.py`（`http://127.0.0.1:18765`）在 MCP 配置页确认状态显示已挂载。

### 1.3 本地联通自检命令

在仓库根目录 `E:\仓库\代码项目\YGO\ygo-duel-ai` 执行：

```powershell
# 1. 全量离线自检（校验 initialize / tools/list / 4 工具协议 / neural_search / persona 参数校验 / 本地 Mock TCP 会话）
.\.venv\Scripts\python.exe scripts\mcp_diplomat_server.py --self-test

# 2. 单次 CLI 直调验证（绕过客户端直接排查 MCP 工具入参与返回值）
.\.venv\Scripts\python.exe scripts\mcp_diplomat_server.py --cli-call advise_move --args-json '{"state_json":{"mode":"sample_duel","deck0":"assets/decks/fire_king_modern_ht.ydk","deck1":"assets/decks/fire_king_modern_ht.ydk","seed":42,"target_decision":0},"agent_mode":"neural_search","search_budget":8,"search_max_ms":40.0,"top_k":3}'
```

### 1.4 默认模型自动选择策略

`advise_move`、`analyze_replay` 与 `run_duel_session` 在**省略** `model_path` / `model` 参数时，均遵循统一默认策略：

1. 若本机存在 `data/selfplay/m11_local/models/champion.onnx`，**自动优先选用**该最新 M11 冠军模型；
2. 否则自动回退至基线模型 `data/selfplay/m95_teacher_4m/models/champion.onnx`；
3. 若显式传入 `model_path` / `model`，则始终严格使用指定路径。

---

## 2. 四大原子工具调用范例与典型对话指令

### 2.1 `advise_move` — 单步局面评估（支持 `onnx_pv` 与 `neural_search`）

用于对任意合法 FoW 局面（或 `sample_duel` 抽样局面）查询 Top-K 动作、胜率与手坑信念。

| 参数 | 类型 | 默认值 | 说明 |
| :--- | :--- | :--- | :--- |
| `state_json` | `object \| string` | *必填* | FoW 安全决策状态 JSON，或 `{"mode": "sample_duel", ...}` |
| `model_path` | `string` | 自动选择 | 可选 ONNX 模型路径 |
| `top_k` | `integer` | `3` | 返回前 K 个候选动作（1–20） |
| `agent_mode` | `string` | `"onnx_pv"` | `"onnx_pv"`（毫秒级前向）或 `"neural_search"`（PUCT 搜索） |
| `search_budget` | `integer` | `8` | `neural_search` 模式下的 PUCT 模拟预算 |
| `search_max_ms` | `number` | `40.0` | `neural_search` 模式下的搜索时间上限（毫秒） |

**MCP 调用范例（开启 `neural_search`）**：

```json
{
  "name": "advise_move",
  "arguments": {
    "state_json": {
      "mode": "sample_duel",
      "deck0": "assets/decks/fire_king_modern_ht.ydk",
      "deck1": "assets/decks/fire_king_modern_ht.ydk",
      "seed": 42,
      "target_decision": 0
    },
    "agent_mode": "neural_search",
    "search_budget": 16,
    "search_max_ms": 80.0,
    "top_k": 3
  }
}
```

**关键返回字段**：
- `model_mode`：`onnx_pv` 或 `neural_search`
- `root_win_prob` / `root_value`：当前视角终局胜率估计与价值输出
- `candidates[]`：每个候选动作的 `action_id`、`category`、`card_code`、`prior`、`q_value`、`visits`
- `belief_summary`：对手 6 轴原型威胁画像与 Top-5 手坑持有概率（如 `IMPERM_VEILER_TYPE`、`ASH_BLOSSOM_TYPE`、`MAXX_C_TYPE`）
- `telemetry`：`search_ms`、`tt_hits`（置换表命中数）、`folded_actions`（对称折叠动作数）

**典型对话指令**：
- “用 `neural_search`（预算 24、时限 150ms）帮我算一下这个炎王开局的 Top-3 走法和对手手坑概率，并解释为什么推荐第一手。”

---

### 2.2 `analyze_replay` — 录像全盘复盘（支持 `.yrp` / `.yrp2` / `.yrp3d`）

直接调用 `scripts/parse_yrp_to_jsonl.py` 的 `parse_yrp_bytes` 解析 YGOPro `.yrp` / `.yrp2` 与 MDPro3 `.yrp3d` 录像，并自动选择最精确的复盘路径：

- **客户端视角实盘 `.yrp3d`（`analysis_source = "yrp3d_stream"`）**：直接沿 `.yrp3d` 真实消息包流同步 `FoWBoardState` 并逐包对齐 `responses_hex`，通过常驻 `--advise-stdio` 对整局全部决策逐步估值（无需重建起手随机数，**零脱节全盘复盘**，`partial_replay = false`）。
- **`.yrp` / `.yrp2` 或无决策流观战 `.yrp3d`（`analysis_source = "headless_replay"`）**：送入无头 `ygopro-core`（`--analyze-yrp-json`）重放计算胜率曲线与伏笔点；若因 `yrp2` 扩展 `seed_sequence` 或残局脚本导致提前中断（`replay_stopped_step >= 0`），返回体将显式附带 **`partial_replay: true`** 与 **`warning`** 字段，提醒 LLM 切勿将截断残片误报为“整局零伏笔”。

| 参数 | 类型 | 默认值 | 说明 |
| :--- | :--- | :--- | :--- |
| `yrp_path` | `string` | *必填* | 录像路径（支持 `.yrp` / `.yrp2` / `.yrp3d`） |
| `model_path` | `string` | 自动选择 | 可选评估用 ONNX 模型路径 |
| `blunder_threshold` | `number` | `-0.15` | 胜率单步下跌判定为伏笔的阈值（如 `-0.15` 表示跌幅 ≥15%） |

**MCP 调用范例（复盘 MDPro3 录像）**：

```json
{
  "name": "analyze_replay",
  "arguments": {
    "yrp_path": "D:\\game\\MDPro3\\Replay\\12-24「17：14：14」.yrp3d",
    "blunder_threshold": -0.15
  }
}
```

**关键返回字段**：
- `analysis_source` / `partial_replay` / `warning`：复盘通路（`yrp3d_stream` 或 `headless_replay`）、是否为部分截断复盘及预警说明
- `source_yrp` / `source_format` / `players`：原始录像路径、容器格式与双方昵称
- `total_steps` / `turns` / `winner` / `replay_stopped_step` / `fog_of_war_violations`
- `win_prob_curve[]`：每步决策的 `turn`、`phase`、`player`、`win_prob`、`chosen_action`、`top1_action`、`delta_win_prob`
- `blunders[]`：跌幅超过阈值且未选 AI Top-1 的伏笔决策明细

**典型对话指令**：
- “帮我复盘刚打完的那局 MDPro3 录像 `D:\game\MDPro3\Replay\最新录像.yrp3d`，找出我胜率暴跌超过 15% 的关键伏笔，对比我当时选的动作和 AI 的 Top-1 走法。”

---

### 2.3 `evolve_deck` — 禁卡表合法构筑进化

调用 `scripts/deck_builder.py evolve` 在真实禁卡表约束下对种子卡组做多代进化评估，输出客观胜率对比。

| 参数 | 类型 | 默认值 | 说明 |
| :--- | :--- | :--- | :--- |
| `seed_deck` | `string` | *必填* | 初始 `.ydk` 卡组路径 |
| `output_path` | `string` | *必填* | 进化后输出 `.ydk` 路径 |
| `pool_dir` | `string` | `"assets/decks/pool"` | 对手测试卡组池目录 |
| `generations` | `integer` | `2` | 进化代数（≥1） |
| `pop_size` | `integer` | `4` | 每代种群大小（≥2） |
| `agent` | `string` | `"ir_heuristic"` | `"ir_heuristic"` 或 `"onnx_pv"` |
| `onnx_model` | `string` | `""` | `agent="onnx_pv"` 时的 ONNX 模型路径 |

**MCP 调用范例**：

```json
{
  "name": "evolve_deck",
  "arguments": {
    "seed_deck": "assets/decks/fire_king_p0.ydk",
    "output_path": "data/runs/fire_king_evolved.ydk",
    "pool_dir": "assets/decks/pool",
    "generations": 2,
    "pop_size": 4,
    "agent": "onnx_pv",
    "onnx_model": "data/selfplay/m11_local/models/champion.onnx"
  }
}
```

**典型对话指令**：
- “以 `assets/decks/fire_king_p0.ydk` 为种子，用最新的 M11 模型针对 `assets/decks/pool` 进化 2 代（种群 4），把结果存到 `data/runs/fire_king_evolved.ydk` 并总结换了哪些单卡、胜率涨了多少。”

---

### 2.4 `run_duel_session` — 联机对局与只读参谋会话（含 5 档 `persona`）

启动、查询或停止本地 `scripts/ygo_tcp_bridge.py` 联机进程，直连 MDPro3 本地房间（默认 `127.0.0.1:7911`）。

| 参数 | 类型 | 默认值 | 说明 |
| :--- | :--- | :--- | :--- |
| `action` | `string` | *必填* | `"start"` / `"status"` / `"stop"` |
| `session_id` | `string` | 自动生成 | 会话 ID（`status`/`stop` 必填） |
| `host` / `port` | `string` / `int` | `127.0.0.1` / `7911` | 目标房主地址与端口 |
| `mode` | `string` | `"copilot"` | `"auto"`（AI 亲自打牌）或 `"copilot"`（只读参谋，零操作回包） |
| `deck` | `string` | `""` | AI 所用 `.ydk` 卡组路径（推荐 `assets/decks/fire_king_p0.ydk`，MDPro3 默认表 0 违规） |
| `model` | `string` | 自动选择 | 可选 ONNX 模型路径 |
| `room_pass` | `string` | `""` | 房间密码（无密码留空） |
| `persona` | `string` | *省略* | 可选真人拟人难度档位（仅传入时透传 `--persona`） |

**5 档 `persona` 真人难度预设**：

| 档位 | 中文名 | 推理核心 | 决策风格与思考节奏 |
| :--- | :--- | :--- | :--- |
| `instant` | 极速 | `onnx_pv` | 贪心无延迟（压测 / 自动化调试） |
| `casual` | 休闲 | `onnx_pv` | 轻度温度采样 + 受控防自杀过滤，自然思考停顿 |
| `normal` | 进阶 | `neural_search` (`budget=8, max_ms=40`) | 轻度温度 + 严格胜率跌幅保护，拟人停顿 |
| `serious` | 认真 | `neural_search` (`budget=24, max_ms=150`) | 贪心最优 + 读牌节奏停顿 |
| `tryhard` | 全力 | `neural_search` (`budget=48, max_ms=400`) | 深度 PUCT 贪心全力应战 |

**MCP 调用范例（用“认真”档位进房对战）**：

```json
{
  "name": "run_duel_session",
  "arguments": {
    "action": "start",
    "host": "127.0.0.1",
    "port": 7911,
    "mode": "auto",
    "deck": "assets/decks/fire_king_p0.ydk",
    "persona": "serious"
  }
}
```

查询与结束会话：

```json
{"name": "run_duel_session", "arguments": {"action": "status", "session_id": "sess_xxxxxxxx"}}
{"name": "run_duel_session", "arguments": {"action": "stop", "session_id": "sess_xxxxxxxx"}}
```

**典型对话指令**：
- “我已经在 MDPro3 建好本地房（`127.0.0.1:7911`），用 `serious`（认真）档位、带 `assets/decks/fire_king_p0.ydk` 进房跟我打一局。”
- “以 `copilot` 只读参谋模式连上 `127.0.0.1:7911`，过程中随时汇报当前胜率与建议，打完后记得关闭会话。”

---

## 3. 安全边界与第一性原理说明

1. **FoW（战争迷雾）绝对零泄密**：
   - C++ 内核（`CheckJsonStateFoW` / `ExportFullState`）与 TCP 桥接层（`FoWBoardState`）严格遮罩对手所有隐藏区域（非公开手牌、卡组、里侧额外、盖卡、里侧除外均强制 `code=0, attack=0, defense=0, is_negated=False, is_masked=True`）。
   - 若外部调用方向 `advise_move` 传入含非零隐藏对手卡号的 JSON，内核会直接拒绝并报错，杜绝任何作弊或信息泄露。
2. **`copilot` 模式严格只读保证**：
   - 当 `run_duel_session` 运行于 `mode="copilot"` 时，桥接客户端**绝不发送任何 `CTOS_RESPONSE` 对局操作包**，仅将 FoW 安全的胜率、Top-K 动作与手坑信念写入 `advice_file` / `status_file`，不会抢占或干扰玩家手操。
3. **本机客户端零侵入**：
   - 复盘与联机过程对 `D:\game\MDPro3\` 下的录像、卡组与配置均保持**严格只读**，不会修改或覆盖用户的 MDPro3 文件。
4. **纯终局胜率第一性原理（无中间奖励塑形）**：
   - 模型仅以终局胜负 `+1/-1`（`gamma = 0.995`）为优化目标，没有人为拼凑的 LP 分、站场分或卡差分。因此 AI 在必要时会主动支付 LP、卖血或消耗手牌换取更高终局胜率，LLM 复盘时应以 `root_win_prob` 与 `q_value` 为核心客观依据向玩家解释。
