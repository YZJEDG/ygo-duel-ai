# ygo-duel-ai 项目总进度与路线图（PROGRESS）

> 最后更新：`2026-12-25` | 当前阶段：**M11.5 与 M12（一期）已完成**（M11 `iter_0039` 对 `ir_heuristic` 胜率 **`52.7%`** 首次反超基线；自建多房间 `:7911`、WebUI 樱花 Frp 托管与 Live RL Loop 实时强化训练闭环已验收通过）

## 核心原则与架构定位
- **第一性原理**：在规则内必须赢。纯 `+1/-1` 终局胜率优化（`gamma = 0.995`），**零中间奖励塑形**；LP、卡组与手牌皆可作为燃料，允许“先亏后赚”与不可康 Cost 启动。
- **引擎解耦**：无头 C++ `ygopro-core` 直读内存负责高频仿真、录像解析与自博弈；`MDPro3` 仅作为人机联机前端与卡库/脚本同步源。
- **五层神经符号架构**：
  - `L1 YGO-Bridge`：FoW 公平视野遮罩、时点捕获、重放与确定化沙盒
  - `L2 Card-IR v2`：卡号与效果语义解耦（支持新卡/DIY 卡零样本泛化）
  - `L3 Belief-Engine`：明牌账本 + 多轴手坑概率 + 6 轴对手原型推断
  - `L4 State-Encoder`：48 维全局特征 + 实体张量 + 16 步公开动作 History
  - `L5 Decision-Core`：Policy-Value 网络 + 对称动作折叠 + FoW 安全置换表 + 静止点 PUCT + 反事实手坑反思
- **沉默内核 + LLM 外交官（顶层接口共识）**：
  - 本项目死磕**沉默计算/决策内核**，只输出客观结构化数值（Top-K 动作、预测胜率 $Q/V$、手坑信念概率、录像伏笔点、构筑胜率差）；
  - 外部 LLM 仅作为**外交官**，通过极薄的 JSON / MCP 协议向内核发指令、将内核数值翻译为自然语言复盘与构筑建议，不将重型 UI 或对话逻辑耦合进内核。

---

## 里程碑总览

| 阶段 | 状态 | 关键提交 | 核心定位与产出 |
| :--- | :---: | :---: | :--- |
| **M1** | ✅ 已完成 | `5fc491a` | 编译 `ygopro-core`，打通无头 C++ 对局壳与 `ExportFullState` FoW 遮罩 |
| **M2** | ✅ 已完成 | `b556a30` | 修复 `MSG_SELECT_CARD` 协议，实现 `L2 Card-IR` 离线编译与加载 |
| **M3** | ✅ 已完成 | `67d46c7` / `2529e5b` | `TimingWindowEvent`、L3 `BeliefEngine`、L4 `SemanticEncoder`、`fire_king` 0 重试与 L5 启发式决策 |
| **M4** | ✅ 已完成 | `a80274c` | `Card-IR v2`、语义信念引擎、确定性重放沙盒、`RolloutSearchAgent` 与 CTest 硬不变量 |
| **M5** | ✅ 已完成 | `bb8c672` | L4 `TensorEncoder`、纯胜率数据集导出、轻量 Policy-Value 冒烟训练与 ONNX 闭环 |
| **M6** | ✅ 已完成 | `ae27c58` | 原生 C++20 `OnnxPolicyValueAgent`（含循环抑制）、`NeuralSearchAgent`、优势加权训练与 Iter-1 自博弈 |
| **M7 / M7.5** | ✅ 已完成 | `90732f1` / `cb995f8` / `86807b9` | OCG `2026.10` 多卡组自博弈管线（95+8 卡组）、`0.839M` 冠军 `iter_0023`、镜像换座去重与晋升底线修复 |
| **M8** | ✅ 已完成 | `8eddc12` | OCG 官方 BO3 + 15 张副卡组 FoW 安全换备、瑞士轮（Konami OMW%/OOMW%/GW%）+ Top Cut 世界赛框架与 8 套 `m8_stress` OTK/FTK 考场 |
| **M9** | ✅ 已完成 | `ba1dece` | `teacher_4m`（4.53M）+ 16 步 History + 6 轴原型推断 + ONNX v1/v2 自动双兼容 + 静止点 PUCT（反事实手坑反思）+ PFSP 联赛 + `.yrp` 解析管线 |
| **M9.5** | ✅ 已完成 | `0aead22` | 洁净室对称动作折叠 + 空间敏感守卫（Link/灵摆/泡影列）+ FoW 安全置换表（TT 命中率 `33.86%`–`75.8%`）+ 展开教科书合成器 + `teacher_4m` 6 代 PFSP 训练与 16 席位世界赛验兵 |
| **M10** | ✅ 已完成 | `0aead22` | 修复 ONNX `atol/rtol` 混合容差门控 + C++ 沉默内核 `MoveAdvice`/`.yrp` 复盘分析 + `YGOPro`/`MDPro3` TCP 联机桥（`auto` 全自动 + `copilot` 只读参谋）+ 薄 JSON/MCP 外交官服务端（4 原子工具） |
| **M10.5** | ✅ 已完成 | `6dfc93c` | C++ 常驻 `--advise-stdio`（热态 `1.09 ms`，提速 `493.9×`）+ TCP 协议全量加固（`ERRMSG_VERERROR` 重连、`MSG_RETRY` 备选轮换、本地卡名注释、`MSG_SELECT_CHAIN` 14 字节对齐）+ 真实 `ygopro-core` `--tcp-host-port` 端到端压测 + 一键 MDPro3 启动脚本 |
| **M10.6 / M10.7** | ✅ 已完成 | `90f1534` | 真实 MDPro3 1.4.9 完整完赛（2,601 帧、141/141 回包、0 重试、热态 `2.479 ms`）+ `MSG_UPDATE_DATA(6)`/`MSG_UPDATE_CARD(7)` 数据眼全量同步（`attack`/`defense`/`is_negated`/`my_deck_multiset`/`extra`/`current_chain`）+ Train-Serve 0 偏差对拍 + 猜拳随机/先后攻偏好/空连锁短路 |
| **M10.8** | ✅ 已完成 | `e2fa47b` | 纯标准库 CMD 可视化 TUI 控制台（`scripts/ygo_tui.py` + `start_ai_tui.bat`）：自动守候连接 + 共用只读 MDPro3 卡组池/禁卡表体检 + 大厅不断线热切卡组/席位 + 双轨录制（`.yrp` + `.advice.jsonl` + `.summary.json`）与局后 Top-3 伏笔复盘 + MCP 配置查看 |
| **M10.9** | ✅ 已完成 | `e2fa47b` | 零依赖本地 WebUI（`scripts/ygo_webui.py` + `start_ai_webui.bat`，`127.0.0.1:18765`）+ Antigravity & `dsh` MCP 外交官挂载 + DIY/扩展卡库增量热加载底座（`scripts/expansion_sync.py` + C++ `--cdb`/`--extra-script-dir`/`--card-ir`） |
| **M11** | 🔄 进行中 | `e4395cf` | Local ⇄ Colab 双端接力管线（`scripts/relay_sync.py`、`start_local_m11_train.bat`、升级版 `start_overnight_train.ps1` 与 `colab_m11_train.ipynb`）与长程夜跑：**`iter_0039`**（累计 `7,040` 局，对 `ir_heuristic` 胜率 **`52.7%`** 首次反超基线，`val_loss=0.5562`，`acc=0.858`；甜点 `-BatchSize 128`，显存仅 `767 MB`） |
| **M11.5** | ✅ 已完成 | `18d755f` / 本次提交 | 自建多房间 `:7911` 服务器（`S#` 单局 / `M#` BO3 换副卡组 / `T#` 2v2 双打 + 满员自动让位观战）、`ygo_tcp_bridge.py` 5 档拟人难度、`ygo_webui.py`（Material You + 樱花 Frp + HMAC 口令锁 + 托管 `:7911`）与 `scripts/yrp_to_shard.py` |
| **M12** | ✅ 一期已完成 | 本次提交 | 实时强化训练闭环（Live RL Loop）：服务端 `.yrp` 录制与 `STOC_REPLAY` 广播（`1v1/` 与 `tag/` 分流隔离）、增量批处理与脏局/非法卡过滤、`train_pv_smoke.py` 双上限混合（`min(15%, 3 repeats)`）+ 人类分片 AWR 优势加权（`v_pred.detach()`、`beta=0.5`、clip `[0.05, 4.0]`）、L1 同卡组自博弈 + L2 同 `seed` 限量反事实重演（上限 2 局、`temp=0.45`）、`HarnessAdvisor` 局间无锁快照热重载与 WebUI 强解耦状态卡片 |

---

## M9.5 vs M9 世界赛验收对照（同 seed `20261280`）
来源：`data/eval/m9_verify/REPORT.md` vs `data/eval/m95_verify/REPORT.md`（16 席位 OCG 世界赛，39 场 BO3，`script_errors=0`, `retry_count=0`, `fog_of_war_violations=0`, `draws=0`）

| 指标 | M9 基线 | M9.5 实测 | 变化 |
| :--- | ---: | ---: | ---: |
| 总耗时 | `130.59 s` | `174.09 s` | `+43.50 s`（`SelectPlace` 入搜） |
| `loop_breaks` / `anomalies` | `204 / 33` | **`146 / 24`** | **-28.4% / -27.3%** |
| `tt_hits`（命中率） / `folded_actions` | N/A | **`1,454 (33.86%)` / `1,481`** | 新遥测上线 |
| `Teacher4M_PV` Match WR | `42.11%` (8/19) | **`50.00%`** (10/20) | **+7.89%** |
| `onnx_pv` 先手小局胜率 | `16.22%` | **`23.91%`** | **+7.69%** |
| `Teacher4M_PUCT` Match WR | `50.00%` (10/20) | `44.44%` (8/18) | -5.56%（先手小局 `37.50% -> 40.91%`） |
| `ir_heuristic` Match WR | `68.18%` (15/22) | `61.90%` (13/21) | -6.28%（差距收窄） |
| `otk` 平均回合 / 后手小局胜率 | `8.69 / 65.71%` | **`7.50 / 81.08%`** | `-1.19` / **+15.37%** |
| T1 / T2 终结率 | `0.00% / 0.00%` | `0.00% / 0.00%` | 待 M11 长程训练突破 |

---

## M10 验收清单（全部通过）
- [x] **Part A（ONNX 门控修复与 `.gitignore`）**：`train_pv_smoke.py` / `run_selfplay_loop.py` 升级为 `atol + rtol` 混合容差门控；`.gitignore` 补充 `data/eval/` 与 `data/runs/`。
- [x] **Part B（C++ 沉默内核参谋与复盘分析）**：新增 `MoveAdvice` / `EvaluateAdvice(...)` 与 `headless_harness.exe --advise-json`、`--analyze-yrp-json`。
- [x] **Part C（YGOPro / MDPro3 TCP 联机桥）**：新建 `scripts/ygo_tcp_bridge.py`（纯标准库 CTOS/STOC 客户端，支持 `auto` 全自动实战与 `copilot` 只读参谋模式 + `--self-test` 本地回环自检通过）。
- [x] **Part D（外部 LLM 薄 JSON / MCP 外交官服务端）**：新建 `scripts/mcp_diplomat_server.py`（`ygo-duel-ai-kernel v0.10.0`），暴露 `advise_move`、`analyze_replay`、`evolve_deck`、`run_duel_session` 4 个原子工具 + `--self-test` 通过。
- [x] **Part E（单元测试与双模型兼容）**：`TestMoveAdviceInvariants` 与全部 C++ 核心不变量测试通过，兼容 `teacher_4m` 与旧 `0.839M` 模型。

---

## M10.5 实机联机加固与端到端压测（全部通过）
- [x] **Part A（C++ 常驻参谋 `--advise-stdio`）**：单次加载 IR/ONNX，热态查询均耗时 **`1.09 ms`**（最大 `1.40 ms`，较冷启动 `537.81 ms` 提速 **`493.9×`**），断管自动重启 1 次并保留安全回退。
- [x] **Part B（TCP 实机协议全量加固）**：新增 `--version` 与 `ERRMSG_VERERROR(4)` 自动协商重连、`MSG_RETRY(1)` 合法备选轮换、只读 `assets/cards.cdb` 中文卡名注释；补全 `SELECT_SUM`/`UNSELECT_CARD`/`SORT_CARD`/`SELECT_COUNTER`/`ANNOUNCE_*`/LP 变动解析，并修复 `MSG_SELECT_CHAIN(16)` 14 字节步长对齐。
- [x] **Part C（真实 `ygopro-core` TCP 宿主机端到端压测）**：新增 `src/bridge/tcp_host.h/.cpp`（Winsock2/POSIX，FoW 脱敏转发），`fire_king_modern_ht.ydk` 镜像实机压测全过：`auto`（9 回合、`226/226`、`0` retry、`5.884 ms`）、`copilot`（7 回合、`0` 回包、`166` 条带卡名建议、`5.362 ms`）、`ERRMSG_VERERROR` 重连（`0x1360 -> 0x1361`、8 回合、`0` 错包）。
- [x] **Part D（一键 MDPro3 联机启动脚本）**：新增 `scripts/start_mdpro3_bridge.ps1`（PS 5.1 兼容，端口探活 + 实时格式化打印胜率与 Top-3 卡名动作）。

---

## M10.6 / M10.7 真实 MDPro3 1.4.9 完赛与数据眼对齐（全部通过）
- [x] **真实 MDPro3 1.4.9 完整完赛**：修正 `STOC_TIME_LIMIT(0x18)` + 自动回发 `CTOS_TIME_CONFIRM(0x15)` + `STOC_DUEL_START(0x15)` + `STOC_DECK_COUNT(0x09)` + `EFFECT_FLAG_FIELD_ONLY(0x80000000)` 掩码与大厅包后，完整打完 1 局至 `MSG_WIN`（`2,601` 帧、`141/141` 回包、`0` 重试、热态 `2.479 ms`），问题清单沉淀至 `docs/MDPRO3_LIVE_TEST_ISSUES.md`。
- [x] **P0 数据眼全量补齐（FoW 零泄密）**：完整解析 `MSG_UPDATE_DATA(6)` / `MSG_UPDATE_CARD(7)` 同步表侧 `attack`/`defense`/`is_negated(STATUS_DISABLED=0x0001)`/`level`/`rank`/`link`、动态维护有序 `my_deck_multiset`、`LOCATION_EXTRA` 与 `MSG_CHAINING(70)`/`MSG_CHAIN_END(74)` `current_chain`；3 场真实 `ygopro-core` TCP 对拍全部 0 偏差、0 FoW 违规。
- [x] **P2 博弈与体验优化**：`secrets` 猜拳随机化（`--hand-choice`）、按卡组自动选先后攻（`--turn-order`，自动识别天杯龙等后攻卡组）、空 `SelectChain` 短路（免白调模型）、`src/bridge/tcp_host.cpp` 协议码与 `MSG_UPDATE_DATA` 全面对齐 MDPro3 1.4.9。

---

## M10.8 CMD 可视化人机控制台（TUI）与自动录制复盘（全部通过）
- [x] **Part A（`scripts/ygo_tcp_bridge.py` 大厅热控制与双轨录制）**：新增非阻塞 `--control-stdin` 通道支持大厅不断线热切卡组（`swap_deck`：`CTOS_HS_NOTREADY` → `CTOS_UPDATE_DECK` → `CTOS_HS_READY`）、热切席位（`switch_seat`：`observer` 强制锁死只读 `copilot` 零 `CTOS_RESPONSE`，`duelist`/`toggle_seat` 切回玩家席并重传卡组）、手动开局（`start_duel`）与优雅退出；新增 `--record-dir` 双轨自动落盘（`STOC_REPLAY(0x16)` `.yrp` + `.advice.jsonl` + `.summary.json`）。
- [x] **Part B（`scripts/ygo_tui.py` + `start_ai_tui.bat` 零依赖可视化控制台）**：纯标准库实现 Windows VT100 彩色界面与 `msvcrt` 按键交互；只读扫描本机 `D:\game\MDPro3\deck\` 与仓库卡组池并自动执行禁卡表体检与中文违禁卡明细查询（验收阶段补齐外部路径 `PermissionError`/`OSError` 安全回退）；支持配置持久化（`data/tui_last_config.json`）、1 秒端口探活自动守候进房、实战实时 HUD、局后 Top-3 胜率转折复盘、历史录像回看（联动 `--analyze-yrp-json`）与 MCP JSON 一键查看。
- [x] **Part C（全量回归验收）**：`test_core_invariants.exe`（13/13 PASS）、`start_ai_tui.bat --self-test`（`BAT_RC=0`）、`start_mdpro3_bridge.ps1 -Port 17999`（PASS），3 个代码文件均为 UTF-8 无 BOM，未触碰 `external/`、`third_party/`、`assets/` 与 `D:\game\MDPro3\`。

---

## M11 Local ⇄ Colab 双端接力管线 + 本机实机测速
- [x] **新增接力同步与离线启动脚本**：新增 `scripts/relay_sync.py`（支持 `export`/`import`/去重/防回退/`--force`/备份/SHA-256 校验/Zip-Slip 防护/`status` 优先读 `relay_history.csv`）与 `start_local_m11_train.bat`（一键离线续跑并在退出时导出接力包，含 `--self-test`）。
- [x] **升级训练脚本与 Colab Notebook**：升级 `scripts/start_overnight_train.ps1` 与 `notebooks/colab_m11_train.ipynb`（修复 `models/pool` 同步路径，统一接力包导出/导入协议，6 个代码 Cell 全部通过 `ast.parse`）。
- [x] **本机 RTX 5060 2 轮实机测速与闭环**：
  - 2 轮实测耗时 **`14m49s`**，`iter_0002` 成功晋级（`vs_champ=0.5833`、`vs_heur=0.4792`、`vs_rand=0.75`、`holdout=0.3125`）；
  - 按当前稳态吞吐，8 小时夜跑预估约 **~44 轮 / ~5,280 局**；
  - `relay_from_local.zip`（**`69.36 MB`**）导出/接力闭环已打通。
- [x] **M11 最新战果（`iter_0039` 首次反超基线）**：
  - 累计 **`7,040`** 局自博弈，对 `ir_heuristic` 胜率达 **`52.7%`**（首次反超基线）；
  - 验证指标：`val_loss=0.5562`，`acc=0.858`；
  - 吞吐甜点参数：`-BatchSize 128`，显存占用仅 **`767 MB`**。

---

## M11.5 多房间 `:7911` 服务器、拟人难度与 WebUI 托管（全部通过）
- [x] **自建多房间 `:7911` TCP 服务器（`src/bridge/tcp_host.h/.cpp`、`src/bridge/main.cpp`）**：支持 `S#` 单局、`M#` BO3（含换副卡组）与 `T#` 2v2 双打房间协议，以及满员自动让位观战。
- [x] **5 档拟人难度与录像分片管线（`scripts/ygo_tcp_bridge.py`、`scripts/yrp_to_shard.py`）**：补齐 `ygo_tcp_bridge.py` 5 档拟人难度，新增/完善 `scripts/yrp_to_shard.py`（`.yrp` 录像转训练分片）。
- [x] **零依赖 WebUI 升级（`scripts/ygo_webui.py`）**：Material You 界面风格 + 樱花 Frp 内网穿透集成 + HMAC 口令锁 + 托管 `:7911` 多房间服务器。

---

## M12 Live RL Loop 一期：实时强化训练闭环（全部通过）
- [x] **服务端 `.yrp` 录制与分流广播（`src/bridge/tcp_host.cpp`）**：服务端原生录制 `.yrp` 并广播 `STOC_REPLAY`，落盘按 `1v1/` 与 `tag/` 分流隔离。
- [x] **增量批处理与脏局过滤（`scripts/yrp_to_shard.py`）**：支持增量批处理转换并自动过滤脏局与非法卡。
- [x] **双上限混合与人类分片 AWR 优势加权（`scripts/train_pv_smoke.py`）**：实现双上限混合策略（`min(15%, 3 repeats)`），并对人类分片启用 AWR 优势加权（`v_pred.detach()`、`beta=0.5`、clip `[0.05, 4.0]`）。
- [x] **反事实重演闭环（`scripts/run_selfplay_loop.py`、`scripts/start_overnight_train.ps1`）**：集成 L1 同卡组自博弈 + L2 同 `seed` 限量反事实重演（上限 2 局、`temp=0.45`）。
- [x] **在线热重载与强解耦监控（`scripts/ygo_tcp_bridge.py`、`scripts/ygo_webui.py`）**：`HarnessAdvisor` 支持局间无锁快照热重载；WebUI 新增强解耦 Live RL Loop 状态卡片。

---

## 后续路线图（M12+）
- [x] **M10.8 CMD 可视化 TUI 控制台**：自动守候连接、共用 `D:\game\MDPro3\deck\` 卡组池与禁卡表体检、大厅不断线热切卡组/热切席位、自动双轨录制（`.yrp` + `.advice.jsonl`）与局后复盘面板。
- [ ] **长程 PFSP+PUCT 训练**：基于已反超基线的 `iter_0039` 与 M12 Live RL Loop 继续推进长程迭代（持续提升对 `ir_heuristic` 胜率与 T1/T2 终结率）。
- [ ] **模型蒸馏**：以满血 `teacher_4m` 蒸馏出高速 `0.3M–0.8M` 学生模型（兼顾低延迟联机与大规模环境仿真）。
- [ ] **构筑进化飞轮**：用高速模型驱动 `scripts/deck_builder.py evolve`，形成「自博弈变强 → 构筑自动进化 → 反哺新环境自博弈」的完整闭环。
