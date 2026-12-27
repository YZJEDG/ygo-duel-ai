# 《AGY 任务单》M18.7：打破 14 代停滞（防 Value 过拟合 + 拉深 Gumbel 搜索 + 晋级门卫优化 + 止损 Arena 废代）

- **工作目录**：`E:\仓库\代码项目\YGO\ygo-duel-ai`
- **回执文件**：`E:\仓库\代码项目\YGO\ygo-duel-ai\M18_7_BREAKTHROUGH_RECEIPT.md`（独立 UTF-8 无 BOM Markdown，严禁覆盖 `docs/AGY_TASK.md` 或 `GEMINI_TASK.md`）

---

## 一、前置检查与安全红线

1. **先确认停训完成**：确认 `data/selfplay/m13_arch/.train.lock` 已消失且无残留 `run_selfplay_loop.py` / `train_pv_smoke.py` 进程后再改动训练脚本（若仍在收尾，等待收尾完成，**严禁强杀训练进程**）。
2. **严禁干扰 `7911` 大厅进程与 `:18765` WebUI**：若改动了 `ygo_webui.py` 的启动参数，仅改文件并记录「下次重启 WebUI 生效」，不要擅自强杀正在运行的 WebUI。
3. **保护历史资产**：严禁删除 `data/selfplay/m13_arch/models/champion.pt`、`champion.onnx` 及 `metrics.csv`；严禁自动 `git commit` / `git push`。

---

## 二、背景诊断摘要（截至 `iter_0054`）

- 当前已完成 `54` 代（`9,400` 局、`7.76` 小时），但 `champion_iter` 仍停留在 `14`（`vs_heur_wr=0.5357`, `champion_going_second_wr=0.5312`）。
- 后续出现 `iter_0044`（`vs_champ_wr=60.71%`, `vs_rand_wr=73.21%`, `holdout=56.25%`）与 `iter_0046`（`vs_champ_wr=58.04%`），均因 `vs_heur_wr` 为 `39.3%` / `41.1%` 未达 `heur_floor=0.45` 而被拒。
- `ValueLossWeight=2.5` + `dropout=0.1` + `lr=3e-4` 导致 Value Head 明显过拟合（`tr_val ~0.01` vs `va_val ~0.11–0.14`），`val_loss` 锁死在 `1.40–1.48`。
- `PcrFullProb=0.25` + `SearchBudget=12` 导致 `avg_puct_sims ≈ 2.43`，搜索增益不足；且每次未晋级均强制从 `champion.pt`（14 代）硬回滚，梯度无法跨代累积。
- `iter 19, 23, 32, 33, 37, 43, 47` 共 7 代在 Step 3 Arena 因 `script_errors=1`（如 `zenet_01`、`harpie_01`、`d_01`）直接中止废代。

---

## 三、四项核心改动

### 1. 治 Value Head 严重过拟合
- **`scripts/train_pv_smoke.py`**：
  - 确认并支持 `--weight-decay` 参数（如已存在则透传，不存在则加入 AdamW `weight_decay`，默认 `1e-4`），同时确保 `--dropout` 正确透传（默认 `0.1`）。
- **`scripts/run_selfplay_loop.py`、`scripts/start_overnight_train.ps1`、`scripts/start_all_services.ps1`、`scripts/ygo_webui.py`（M18.7 配方四处对齐）**：
  - `-ValueLossWeight`：`2.5` → **`1.0`**
  - `-Lr`：`3e-4` → **`1.5e-4`**
  - `-Epochs`：`3` → **`4`**，保持 `-Patience 2`
  - 新增/透传 `-Dropout 0.20`、`-WeightDecay 1e-4`

### 2. 拉深自博弈 Gumbel MCTS 搜索
- 在上述启动配方中调整为：
  - `-PcrFullProb`：`0.25` → **`0.45`**
  - `-SearchBudget`：`12` → **`20`**
  - `-GumbelM`：`4` → **`6`**
  - `-SearchMaxMs`：保持 `350`（若实测单步普遍撞超时可微调至 `450` 并在回执中记录）

### 3. 打破「永远硬回滚 14 代 + `heur_floor=0.45` 误杀」死锁（`scripts/run_selfplay_loop.py`）
- **晋级门卫分层放宽（`_evaluate_promotion_gate`）**：
  - 保留 `vs_rand_wr >= 0.65` 与 `going_second` / `holdout` 保护；
  - 当候选模型对当前冠军取得决定性胜利（`vs_champ_wr >= 0.58`）时，`heur_floor` 允许由 `max(0.45, prev_best_heur - 0.15)` 降至 **`0.38`**；常规 `0.55 <= vs_champ_wr < 0.58` 保持 `0.42` 下限；
  - 更新 `test_league_pipeline.py`（或新增单测）覆盖新门卫边界条件。
- **连续权重接力防退化（`--warm-start-latest` 开关，M18.7 配方默认开启）**：
  - 当本代未晋级、但 `vs_champ_wr >= 0.48`（未明显退化）时，保存 `models/latest.pt` 作为下一代训练的初始化起点，允许梯度跨迭代累积；
  - 若 `vs_champ_wr < 0.45` 或出现异常，自动回退至 `models/champion.pt` 防止策略塌缩；并在日志中明确打印 `[init] warm-start from latest.pt` 或 `champion.pt`。

### 4. 止损 Step 3 Arena `script_errors=1` 废代
- 检查 `data/selfplay/m13_arch/logs/` 中触发 `Invariant violation ... script_errors=1` 的具体卡组与卡号（如 `zenet_01`、`harpie_01`、`d_01`）。
- 定位根因：
  - 若为特定 1–2 张卡的官方/扩展 Lua 脚本运行时报错，将其所在问题 `.ydk` 从 `assets/decks/pool/` 移至 `assets/decks/quarantine/`（保留原文件不删除，在回执列出具体卡号与报错行）；
  - 若引擎侧有明确可修的保护逻辑，按最小改动说明并修复。

---

## 四、验收与回执要求

1. 运行相关单元测试（`pytest` 覆盖新门卫边界与 `warm-start` 回退逻辑）全部通过。
2. 跑一次 **M18.7 配方 1 代实测验证**（确认 `avg_puct_sims` 明显高于 `2.43`、`tr_val` 与 `va_val` 差距收敛、单代耗时合理、且无 Arena 报错）。
3. 确认四处入口（`start_overnight_train.ps1`、`start_all_services.ps1`、`ygo_webui.py` 及实际启动命令）的 M18.7 配方完全一致。
4. 将改动文件清单、废代根因排查结论、单测结果、1 代实测数据及一键恢复通宵训练的命令写入 `M18_7_BREAKTHROUGH_RECEIPT.md`。
