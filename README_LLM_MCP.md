# ygo-duel-ai M20 双模式 LLM & MCP 实战与安装手册

> 分支：`feat/m20-llm-mcp` · MCP Server 版本：`0.20.0` · **零第三方 Python pip 依赖**（纯标准库即可运行）

> [!TIP]
> **图形化一键面板（推荐）**：双击仓库根目录 **`start_duel_panel.bat`** 即可启动一站式暗色毛玻璃控制面板（监听 `http://127.0.0.1:18788`，优先以 Edge `--app=` 独立窗口打开），集成 **LLM API 配置与探测（6 大预设）**、**AI 决斗启动台与实时热切卡组/`!think`/`!depth`/`!route`**、**本地 `:7911` 大厅与 DIY 扩展管理（防强杀外部进程）**、**FRP 穿透与联机中心**、**MCP 一键体检与配置复制** 以及 **符号记忆 Diff 审阅进化**。命令行也可运行 `.\.venv\Scripts\python.exe scripts/llm_duel_panel.py --port 18788`。

---

## 1. 双模式简介（配 Key 直打 vs 接入 Agent MCP）

一套仓库同时支持 **模式 A（独立配 Key 直打）** 与 **模式 B（接入 AI Agent MCP 控局）**，底层共享同一套 `build_m20` 沙盒前瞻引擎、DIY 扩展卡文库与 FoW 零泄密保护。

| 对比维度 | 模式 A：配 Key 直打（`start_llm_duel`） | 模式 B：接入 Agent MCP（`mcp_diplomat_server.py`） |
| :--- | :--- | :--- |
| **启动方式** | 配置 `.env.llm`（或兼容 `.env.deepseek`）后双击 `start_llm_duel.bat` 或运行 `scripts/start_llm_duel.ps1` | 在 Antigravity / Gemini CLI / Claude Desktop / Cursor 中挂载 `ygo-duel-ai` MCP Server |
| **决策主体** | 外部 OpenAI 兼容 LLM API（默认 `deepseek-flash`，可切 OpenAI / OpenRouter / Ollama / vLLM） | 你当前正在使用的 AI Agent（直接对话调用工具控局） |
| **是否需要单独配 API Key** | 需要（写入本地 `.env.llm`，已在 `.gitignore` 中忽略） | 不需要（复用客户端自身模型额度） |
| **典型场景** | 常驻守房连打、朋友远程联机、低延迟自动对局、赛后自动复盘沉淀 | 人机协同推演、精细展开验线、教学讲解、复盘分析与组卡演化 |
| **核心能力** | **1200 字完整中文/DIY 卡文** · **`build_m20` 1-Ply 实测 + 20 步展开前瞻** · **Turn Plan 规划** · **`!depth deep` 两阶段验线** · **跨局符号记忆进化**（`dsh_deck_memory.json`） | 同左，额外通过 `mcp_gated` 门禁实现 **`inspect_state` → `verify_branches` → `commit_action`** 可控落子，并支持 `.yrp/.yrp2/.yrp3d` 复盘分析与禁卡表合规卡组演化 |

> **安全说明**：`.env.llm` 与 `.env.deepseek` 均已加入 `.gitignore`，严禁提交到仓库；所有状态导出与 MCP 快照均严格遵守 FoW（战争迷雾）遮罩，绝不读取对手未公开信息。

---

## 2. 方法一：懒人安装法（直接发给你的 AI Agent 自动安装）

把下面整段指令**直接复制粘贴**给你的 **Antigravity / Gemini CLI / Claude Code / Cursor**，让 Agent 自动帮你完成检查与配置：

````text
请帮我在本地部署并校验 ygo-duel-ai 的 M20 双模式 LLM & MCP 套件，严格按以下步骤执行：
1. 确认并切换到仓库分支 `feat/m20-llm-mcp`（如果尚未克隆，请询问我目标目录后再克隆；不要执行 git push）。
2. 运行环境一键体检：`python scripts/m20_kit_setup.py --check`（若存在 `.venv\Scripts\python.exe` 则优先用虚拟环境运行）。
   - 如果缺少 `.venv`，请用 Python 3.10+ 自动创建虚拟环境（本项目纯标准库，零第三方 pip 依赖，无需 pip install）。
   - 如果缺少 `build_m20/headless_harness.exe`，请先向我展示 CMake 编译命令 `cmake -B build_m20 -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build build_m20 --parallel` 并征求我确认后再执行。
   - 绝对不要读取、打印或覆盖任何已有的 `.env.llm` 或 `.env.deepseek` 内容。
3. 询问我要启用哪一种模式：
   - 若选【模式 A：配 Key 直打】：提示我手动把 `.env.llm.example` 复制为 `.env.llm` 并填入自己的 API Key（你绝不代填或回显明文 Key），然后告诉我双击 `start_llm_duel.bat` 或运行 `.\scripts\start_llm_duel.ps1 -Depth deep` 启动。
   - 若选【模式 B：接入 Agent MCP】：运行 `scripts/m20_kit_setup.py --print-mcp-config`，并征得我同意后把生成的 `mcpServers.ygo-duel-ai` 配置合并写入当前客户端的 MCP 配置文件（如 `~/.gemini/settings.json` / Claude Desktop / Cursor）。
4. 运行自测校验：
   - `m20_kit_setup.py --self-test`
   - `mcp_diplomat_server.py --self-test`
5. 汇总检查结果、当前缺失项（如有）与下一步开打命令给我。
````

---

## 3. 方法二：勤快安装法（人类手动分步安装）

### 3.1 环境前置

1. **Python 3.10+**（**零第三方 pip 依赖**，完全基于 Python 标准库）：
   ```powershell
   # 可选：创建独立虚拟环境（无需 pip install）
   python -m venv .venv
   .\.venv\Scripts\python.exe scripts/m20_kit_setup.py --check
   ```
2. **C++ 推理与沙盒前瞻内核 `build_m20/headless_harness.exe`**：
   - 若仓库已具备 `build_m20/headless_harness.exe`，`--check` 会直接显示 `OK`。
   - 若需从源码编译（Windows 需 CMake + Ninja + C++ 编译器）：
     ```powershell
     cmake -B build_m20 -G Ninja -DCMAKE_BUILD_TYPE=Release
     cmake --build build_m20 --parallel
     ```
3. **卡库与卡组**：
   - 官方卡库：`assets/cards.cdb`（如需 DIY 扩展卡文，同步生成 `data/cache/expansions/merged_cards.cdb`）。
   - 卡组目录：`assets/decks/*.ydk` 与 `assets/decks/pool/*.ydk`。
4. **（可选）调试 MCP 服务**：
   ```powershell
   npx @modelcontextprotocol/inspector .\.venv\Scripts\python.exe scripts/mcp_diplomat_server.py
   ```

---

### 3.2 模式 A：直接配 Key 开打（`start_llm_duel`）

1. **准备密钥配置**（`.env.llm` 已在 `.gitignore` 中忽略；已有 `.env.deepseek` 用户**无需改动**，启动脚本会自动无缝回退读取）：
   ```powershell
   Copy-Item .env.llm.example .env.llm
   ```
   编辑 `.env.llm`，填入你的真实 Key（默认 DeepSeek `deepseek-flash`）：
   ```ini
   LLM_API_KEY=你的真实密钥
   LLM_BASE_URL=https://api.deepseek.com/v1
   LLM_MODEL=deepseek-flash
   ```
   > 切换其他 OpenAI 兼容接口（OpenAI / OpenRouter / 本地 Ollama / vLLM）只需修改 `LLM_BASE_URL` 与 `LLM_MODEL`；模板 `.env.llm.example` 中已附完整注释示例。启动脚本支持通用变量 `LLM_*`，并自动回退兼容 `DEEPSEEK_*`。

2. **确认本地大厅端口（默认 `127.0.0.1:7911`）已启动**，然后启动对战 AI：
   - **双击方式**：直接双击根目录 `start_llm_duel.bat`（默认参数常驻守房、自动换卡组）。
   - **命令行方式**（支持 `-Depth deep` 等全部参数）：
     ```powershell
     # 开启 deep 两阶段验线模式
     .\scripts\start_llm_duel.ps1 -Depth deep

     # 常用参数示例
     .\scripts\start_llm_duel.ps1 -Deck random -ThinkLevel smart -Route llm -Depth normal
     .\scripts\start_llm_duel.ps1 -Once -NoReflect -Port 7911
     ```
   - 完整支持参数：`-HostAddr`、`-Port`、`-Name`、`-RoomPass`、`-Deck`、`-Model`、`-ThinkLevel`（`off|low|smart|high|max`）、`-Route`（`llm|hybrid`）、`-Depth`（`normal|deep`）、`-LookaheadMs`、`-BaseUrl`、`-LlmTimeout`、`-DeckPoolDir`、`-SocketTimeout`、`-Stateless`、`-Reflect`、`-NoReflect`、`-NoLookahead`、`-Once`、`-ReconnectDelaySec`。

3. **MDPro3 联机开打**：
   - MDPro3 → 联机模式 → 地址填 `127.0.0.1`、端口填 `7911`（或启动器提示的远程 FRP 地址）。

---

### 3.3 模式 B：接入 Agent MCP（`mcp_gated` 精细控局）

1. **生成标准 MCP 配置 JSON**：
   ```powershell
   .\.venv\Scripts\python.exe scripts/m20_kit_setup.py --print-mcp-config
   ```
   工具会自动解析仓库真实绝对路径与 `.venv\Scripts\python.exe`（无 `.venv` 时自动回退 `sys.executable`），输出可直接粘贴的 `mcpServers` JSON：
   ```json
   {
     "mcpServers": {
       "ygo-duel-ai": {
         "command": "<repo>/.venv/Scripts/python.exe",
         "args": ["<repo>/scripts/mcp_diplomat_server.py"],
         "env": {
           "PYTHONUTF8": "1",
           "PYTHONUNBUFFERED": "1"
         }
       }
     }
   }
   ```
2. **粘贴到你的 AI 客户端配置**：
   - **Antigravity / Gemini CLI**：`~/.gemini/settings.json` 的 `mcpServers` 节点；
   - **Claude Desktop / Cursor**：对应的 `mcpServers` 配置项。
   - 重启客户端并确认 `ygo-duel-ai`（版本 `0.20.0`）已上线。

3. **示例对话控局闭环**（`run_duel_session` → `inspect_state` → `verify_branches` → `commit_action`）：
   1. 发起受控会话：`run_duel_session(action="start", mode="mcp_gated", host="127.0.0.1", port=7911)`
   2. 查看当前决策快照与完整中文/DIY 卡文：`inspect_state(session_id="...", include_card_texts=True, max_desc_chars=1200)`
   3. 在 `build_m20` 沙盒中批量验证候选线（1-Ply `outcome_diff` + 20 步 `combo_rollout`）：`verify_branches(session_id="...", top_k=5, search_max_ms=600)`
   4. 按 `decision_id` 安全提交已验证动作：`commit_action(session_id="...", decision_id="...", action_index=0, reason="...")`
   5. 结束后停止会话：`run_duel_session(action="stop", session_id="...")`

---

## 4. 实战操控与进化速查

### 4.1 房间聊天热切换指令（无需重启）

| 指令 | 作用 | 示例 |
| :--- | :--- | :--- |
| `!deck` | 查看卡组列表或热切换卡组 | `!deck list` / `!deck random` / `!deck llm` / `!deck 灵征龙` / `!deck 方界` |
| `!think` | 查询或切换思考档位（`off\|low\|smart\|high\|max`） | `!think` / `!think high` |
| `!depth` | 查询或切换前瞻验线深度（`normal\|deep`） | `!depth` / `!depth deep` / `!depth normal` |
| `!route` | 查询或切换决策路由（`llm\|hybrid`） | `!route` / `!route hybrid` / `!route llm` |

### 4.2 赛后复盘记忆提炼（`curate_deck_memory.py`）

默认从 `data/replays/dsh_reflections.jsonl` 读取赛后复盘日志，先生成候选文件并**预览 Diff**，确认无误后再 `--apply` 自动备份并原子合并到 `data/dsh_deck_memory.json`：

```powershell
# 1. 仅生成候选并预览 Diff（不改动正式记忆文件）
.\.venv\Scripts\python.exe scripts/curate_deck_memory.py

#    可选：纯规则去重聚合（不调用 LLM）或指定单套卡组
.\.venv\Scripts\python.exe scripts/curate_deck_memory.py --no-llm --deck 灵征龙

# 2. 审阅候选 Diff 无误后，自动备份并安全合并写入 data/dsh_deck_memory.json
.\.venv\Scripts\python.exe scripts/curate_deck_memory.py --apply

# 3. 隔离临时目录自测
.\.venv\Scripts\python.exe scripts/curate_deck_memory.py --self-test
```

### 4.3 7 个 MCP 工具一览表（`ygo-duel-ai-kernel v0.20.0`）

| 工具名 | 核心功能 | 关键参数 |
| :--- | :--- | :--- |
| `advise_move` | 调用常驻 `build_m20 --advise-stdio` 内核返回 FoW 安全 Top-K 推荐、先验/Q/访问数、信念摘要与可选沙盒前瞻 | `state_json`、`model_path`、`agent_mode`（`onnx_pv\|neural_search`） |
| `analyze_replay` | 解析 `.yrp / .yrp2 / .yrp3d` 回放并经无头 `ygopro-core` 计算逐步胜率曲线与失误点 | `yrp_path`、`model_path` |
| `evolve_deck` | 调用 `scripts/deck_builder.py evolve` 运行禁卡表合规的 AI 卡组演化 | `seed_deck`、`output_path`、`pool_dir`、`generations`、`pop_size` |
| `run_duel_session` | 启动、查询或停止本地 `ygo_tcp_bridge.py` 会话（`auto` / 只读 `copilot` / 受控 `mcp_gated`） | `action`（`start\|status\|stop`）、`session_id`、`mode`、`host`、`port`、`deck` |
| `inspect_state` | 读取会话最新 FoW 安全 `decision_snapshot.json` 与 `status.json`，附完整中文/DIY 卡文与 `str1..str16` | `session_id`、`include_card_texts`、`max_desc_chars`（默认 `1200`） |
| `verify_branches` | 调用 `build_m20 --advise-stdio --shadow-lookahead` 批量执行 1-Ply `outcome_diff` 与 20 步 `combo_rollout` 验线 | `session_id` 或 `state_json`、`action_ids`、`top_k`、`search_max_ms` |
| `commit_action` | 向 `mcp_gated` 会话提交单步已验证动作并等待显式 ACK（`ok\|stale_decision_id\|invalid_index\|rejected_mode`） | `session_id`、`decision_id`、`action_index`/`action_id`、`reason`、`wait_ack_ms` |

---

## 5. 常用自测与排障命令

```powershell
.\.venv\Scripts\python.exe scripts/m20_kit_setup.py --check
.\.venv\Scripts\python.exe scripts/m20_kit_setup.py --self-test
.\.venv\Scripts\python.exe scripts/mcp_diplomat_server.py --self-test
```

> 说明：如本机根目录曾保留旧的未追踪文件 `start_deepseek_duel.bat`，本套件不会自动删除它，以免影响已有桌面快捷方式；确认迁移到 `start_llm_duel.bat` 后可自行删除。
