# MDPro3 1.4.9 实机联机测试问题与优化清单

> 记录时间：2026-12-24  
> 实测环境：`D:\game\MDPro3\MDPro3.exe`（`1.4.9`，协议 `0x1360`）+ `scripts/ygo_tcp_bridge.py` + `build/headless_harness.exe --advise-stdio`（`champion.onnx`）  
> 测试卡组：AI 使用 `assets/decks/pool/fire_king_02.ydk`（朱罗纪炎王，双表 0 违规）

---

## 一、实机联机已跑通指标（修复后，整局完赛）

修复 `STOC_TIME_LIMIT(0x18)` + 自动回发 `CTOS_TIME_CONFIRM(0x15)` + `STOC_DUEL_START(0x15)` + `STOC_DECK_COUNT(0x09)` 后，真实 MDPro3 1.4.9 已完整打完 1 局至 `MSG_WIN` 分出胜负（共 9 分 14 秒，3 回合，用户 `winner=0` 胜出，终局 LP `8000 : 1400`）：

| 指标 | 数值 |
| :--- | :--- |
| 协商协议版本 | `0x1360`（零重连） |
| 累计抓包帧数 | `2,601` 帧 |
| 连续决策 / 回包 | `141 / 141`（`MSG_RETRY = 0`，`UNPARSED_DECISION = 0`，`ERR = 0`） |
| 自动 `CTOS_TIME_CONFIRM(0x15)` | `141` 次 |
| 已覆盖决策类型（10 类） | `SelectChain(100)`、`SelectCard(10)`、`SelectPlace(8)`、`IdleCmd(7)`、`SelectPosition(5)`、`SelectEffectYN(4)`、`BattleCmd(3)`、`SelectUnselectCard(2)`、`SelectYesNo(1)`、`AnnounceNumber(1)` |
| 推理延迟 | 含冷启动平均 `6.54 ms`（首次 `502.188 ms`）；热态 `search_ms` 均值 **`2.479 ms`**（`1.329–4.261 ms`） |
| 终局报文 | `MSG_WIN`（`05 00 01`，用户战斗伤害胜出） |

---

## 二、用户实机发现的问题清单（按优先级排序）

### P0 — 场上状态严重缺失（直接导致“无效怪仍发效”与“低攻盲目撞怪”）

1. **怪兽攻击力 / 守备力未同步（AI 看到的攻防全是 `0`）**
   - **现象**：AI 主动用低攻怪兽撞向对方怪兽，白白扣自己 LP。
   - **代码根因**：
     - [`scripts/ygo_tcp_bridge.py`](file:///E:/仓库/代码项目/YGO/ygo-duel-ai/scripts/ygo_tcp_bridge.py#L486) / L502 / L512：`state.set_card(...)` 全部未传 `attack` / `defense`（默认为 `0`）。
     - [`scripts/ygo_tcp_bridge.py`](file:///E:/仓库/代码项目/YGO/ygo-duel-ai/scripts/ygo_tcp_bridge.py#L516)：`MSG_UPDATE_DATA(6)` 与 `MSG_UPDATE_CARD(7)` 被直接 `return None` 丢弃。
   - **修复方向**：在严守 FoW 零泄密前提下（仅解析己方与公开表侧怪兽），完整解析 `MSG_UPDATE_DATA(6)` / `MSG_UPDATE_CARD(7)` 的 `QUERY_CODE`、`QUERY_POSITION`、`QUERY_LEVEL`、`QUERY_RANK`、`QUERY_ATTACK`、`QUERY_DEFENSE`、`QUERY_IS_DISABLED` 等字段并写入 `FoWBoardState`。

2. **怪兽“效果无效（`is_negated`）”状态恒为 `false`**
   - **现象**：场上已被无效的怪兽，在特招诱发或可选发动窗口下仍盲目选择发动（如本局 4 次 `SelectEffectYN` 全选 `yes`，1 次 `SelectYesNo` 选 `yes`）。
   - **代码根因**：
     - [`scripts/ygo_tcp_bridge.py`](file:///E:/仓库/代码项目/YGO/ygo-duel-ai/scripts/ygo_tcp_bridge.py#L328)：`FoWBoardState.set_card` 将 `"is_negated": False` 硬编码写死。
     - 同样未同步 `MSG_UPDATE_DATA` / `MSG_UPDATE_CARD` 中的 `QUERY_IS_DISABLED`（及 `MSG_DISABLED` 等效果无效状态）。
   - **修复方向**：解析并维护 `is_negated`（同步表侧怪兽的 `QUERY_IS_DISABLED`），并在 C++ 决策/搜索侧核查无效状态是否真正参与了动作评分与先验抑制。

---

### P1 — 价值评估 / 训练策略缺陷

3. **LP / 战损权重不足，缺乏“攻防差与伤害收益”约束**
   - **现象**：即使能够避免自爆，AI 在 `BattleCmd` 中仍倾向于“能打就打”，不区分白撞扣血与有效解场/抢血；实测终局 **T3 战斗阶段 `LP=[8000, 1400]`（AI 濒死、对面满血）时，`root_win_prob` 仍报 `52.3%`**（严重失真，且整局几乎锁死在 `50%–65%` 区间）。
   - **排查方向**：
     - 核查 C++ `SemanticEncoder` 与训练奖励函数中 LP 差值、战损预估、自身怪兽被破坏代价（排除本身有遗言收益如炎王自爆的情况）的权重；
     - 为 `BattleCmd` 攻击决策补充显式攻防差/预计伤害/击破与反伤特征（同时区分“炎王破坏触发遗言赚牌” vs “无收益纯掉血”）；
     - 核查 `SelectEffectYN` / `SelectYesNo` 在训练数据中的正负样本比例，避免模型形成无条件点 `yes` 的偏置。

4. **空效果/无效诱发的“收益判断”未学好**
   - **现象**：对面场上存在低攻怪或己方怪兽已被无效后，特招诱发仍无条件选择发动（既暴露信息又浪费一次名额或自亏资源）。
   - **修复方向**：在修复 `is_negated` / `attack` / `defense` 同步后，补充专项自博弈/复盘评估用例（例如：已无效怪兽 vs 正常怪兽、高攻压制 vs 低攻自撞），并检查策略头对 `SelectEffectYN` / `SelectYesNo` 的训练质量。

---

### P2 — 开局博弈与工程细节

5. **开局猜拳与先后攻选择写死（无博弈策略）**
   - **代码根因**：
     - [`scripts/ygo_tcp_bridge.py`](file:///E:/仓库/代码项目/YGO/ygo-duel-ai/scripts/ygo_tcp_bridge.py#L1618)：`CTOS_HAND_RESULT` 硬编码 `bytes([2])`（永远出剪刀）。
     - [`scripts/ygo_tcp_bridge.py`](file:///E:/仓库/代码项目/YGO/ygo-duel-ai/scripts/ygo_tcp_bridge.py#L1621)：`CTOS_TP_RESULT` 硬编码 `bytes([1])`（永远选先攻）。
   - **修复方向**：
     - 猜拳至少改为安全随机（`secrets.randbelow(3) + 1`）并预留按对手历史分布进行频率反制/纳什均衡混合策略的接口；
     - 先后攻改为读取当前卡组类型偏好（先攻展开卡组选先攻、后攻 OTK 如天杯龙选后攻）。

6. **空 `SelectChain`（`chain_cnt = 0`）无需调用模型**
   - **现象**：实测 100 次 `SelectChain` 中包含大量 `chain_cnt=0` 的空询问（防信息泄露占位窗口），仍触发了 C++ 推理。
   - **修复方向**：`chain_cnt == 0` 且不可发动任何卡时，直接短路回传 `struct.pack("<i", -1)`，降低延迟与日志噪音。

7. **C++ 本地测试宿主 `src/bridge/tcp_host.cpp` 协议码同步**
   - **发现**：[`src/bridge/tcp_host.cpp`](file:///E:/仓库/代码项目/YGO/ygo-duel-ai/src/bridge/tcp_host.cpp#L70) 中 `kStocDuelStart` 仍为旧值 `0x16`（真实 MDPro3 1.4.9 为 `0x15`），后续需一并修正并与 `STOC_TIME_LIMIT(0x18)` / `STOC_DECK_COUNT(0x09)` 对齐。

---

## 三、待办验证顺序建议

1. **先修数据眼（P0）**：补全 `ygo_tcp_bridge.py` 的 `MSG_UPDATE_DATA(6)` / `MSG_UPDATE_CARD(7)` 解析（严格 FoW），同步真实 `attack`、`defense`、`is_negated`、`level/rank`；
2. **核查 C++ 端（P0 + P1）**：确认 `advise-stdio` 是否正确消费上述字段，并补充针对“无效怪兽发效”与“低攻无收益自撞”的单元回归；
3. **优化体验与博弈（P2）**：改造猜拳随机/博弈、按卡组选先后攻、短路空 `SelectChain`、同步 `tcp_host.cpp` 协议码；
4. **重新训练/微调评估（P1）**：强化 LP 权重、战损评估、`SelectEffectYN`/`SelectYesNo` 样本平衡，再回到 MDPro3 1.4.9 实机复测。
