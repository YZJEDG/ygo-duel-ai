# 《AGY 任务单》M19.1：卡文语义先验嵌入（`entity_crossattn_v2`）+ 放宽后手跌落门卫

- **工作目录**：`E:\仓库\代码项目\YGO\ygo-duel-ai`
- **参考路线图**：`E:\仓库\代码项目\YGO\ygo-duel-ai\M19_ROADMAP.md`
- **回执文件**：`E:\仓库\代码项目\YGO\ygo-duel-ai\M19_1_CARD_TEXT_PRIOR_RECEIPT.md`（独立 UTF-8 无 BOM Markdown，严禁覆盖 `docs/AGY_TASK.md` 或 `GEMINI_TASK.md`）

---

## 一、前置检查与安全红线

1. **先确认停训完成**：确认 `data/selfplay/m13_arch/.train.lock` 已消失且无残留训练进程后再启动本任务中的 GPU 验证（若仍在收尾第 85 代，等待自然停机，**严禁强杀**）。
2. **保护历史资产**：**严禁修改或覆盖 `data/selfplay/m13_arch/` 下的 `champion.pt`、`champion.onnx`、`metrics.csv` 与 `state.json`**；M19.1 的新架构验证使用独立工作目录 `data/selfplay/m19_text_v2`（可只读复用 `m13_arch/shards/` 做离线训练对比）。
3. **严禁干扰线上服务**：全程不动 `:7911` 大厅进程与 `:18765` WebUI 进程。
4. **严禁自动 `git commit` / `git push`**；严格保持 `entity_crossattn_v1` 100% 向后兼容。

---

## 二、核心实施步骤

### 1. 离线卡文语义嵌入构建脚本：`scripts/build_card_text_embeddings.py`
从 `assets/cards.cdb` 与 `data/cache/expansions/merged_cards.cdb` 只读读取全部卡片记录（`datas` + `texts`），拼装标准结构化卡文描述：`卡名 | 卡种/属性/种族/星阶/刻度/攻守 | 效果文本`：
- **编码器选择（按优先级）**：
  1. **首选预训练双语/中文语义模型**（如 `BAAI/bge-small-zh-v1.5`，支持通过 `--hf-endpoint https://hf-mirror.com` 或本地缓存加载，在 RTX 5060 GPU 上 15,000+ 张卡仅需约 10–30 秒）；
  2. **离线兜底**：若环境缺少 `sentence-transformers` 且外网镜像不可达，自动回退为「游戏王核心机制关键词特征 + 字符/词组 N-gram TF-IDF + TruncatedSVD」，并在回执中明确标注实际使用的编码器（优先尽量安装/使用真实语义模型）。
- **降维与产物格式**：
  - 将高维向量经 PCA / SVD 压缩并 L2 归一化至 **`64` 维 `float16`**，保存至 `data/cache/card_text_emb.npz`（包含 `card_ids: int32[N]`、`embeddings: float16[N, 64]`、`meta` JSON）。
  - 同时生成轻量 JSON 索引或内存查表辅助函数，支持**增量模式**（当 `ygo-diy` 新增卡号时可快速补算）。
- **语义自检**：在脚本末尾打印 3 组近邻余弦相似度抽检（例如「灰流丽」最相近的 Top-5 卡、「增殖的 G」或「天丛云之巳剑」最相近的 Top-5 卡），验证语义空间确实学到了游戏王效果相关性。

### 2. 新架构预设 `entity_crossattn_v2`（`scripts/train_pv_smoke.py` + 推理适配）
1. **保持 `entity_crossattn_v1` 原样不动**，新增架构预设 **`entity_crossattn_v2`**（继承 `v1` 全部超参，新增 64 维卡文语义输入分支）：
   - 对每个 Entity 与每个合法 Action，按其 `card_id` 查表获取 64 维冻结卡文向量（未命中/隐藏卡/0 号返回全零向量）；
   - 经轻量可学习投影 `Linear(64 -> 64) + LayerNorm + GELU` 拼接进 Entity 编码器与 Action Cross-Attention 输入。
2. **推理与数据管线最小改动核对**：
   - 先检查现有 `.npz` 分片与 `shm_gpu` / ONNX 输入中是否已携带 `card_id`（或 `entity_card_ids` / `action_card_ids`）：
     - 若**已携带**：直接在训练数据加载器、`shm_gpu` 服务端与 ONNX 导出中按 `card_id` 查表注入，**无需改 C++ 协议**；
     - 若**尚未携带**：在 `src/bridge/` 特征提取与 `shm_gpu` 协议中以最小改动补传 `entity_card_ids` / `action_card_ids`（仅在 C++ 测试通过且不中断 `:7911` 大厅的前提下编译验证）。
   - 验证 ONNX 导出数值误差 `< 5e-4`。

### 3. 修复 `going_second_drop` 小样本误杀（`scripts/run_selfplay_loop.py`）
- 昨晚 `iter_0073` 打出 `vs_champ=62.50%`、`vs_heur=42.19%`、`vs_rand=68.75%`、`holdout=56.25%` 全面过线，却因 32 局后手样本 `40.62%` 比 14 代 `53.12%` 低 `12.5% > 10%` 被误杀。
- 将 `LeagueConfig.gate_max_second_drop` 默认值由 `0.10` 放宽至 **`0.15`**（保持 `gate_min_going_second_wr = 0.30` 与其他门卫不变），并在 `scripts/test_league_pipeline.py` 新增对应边界测试（验证 `iter_0073` 实数可通过门卫，而严重跌落 `> 0.15` 仍会被拦截）。

### 4. A/B 对比验收（不猜效果，直接拿数据说话）
1. **离线同数据 A/B 对比**：用 `data/selfplay/m13_arch/shards/` 最近 8 个分片，在相同超参（M18.7 配方：`vlw=1.0, lr=1.5e-4, drop=0.20, wd=1e-4, epochs=4`）下，对比 `entity_crossattn_v1` 与 `entity_crossattn_v2` 的 `best_val_loss`、`va_pol`、`va_val`、`val_acc`。
2. **Arena 实战对比**：用训练出的 `entity_crossattn_v2` ONNX（`data/selfplay/m19_text_v2/`）跑一轮标准 Arena（`vs_champ_14`、`vs_heur`、`vs_rand`、`holdout_heur`），重点观察 **`holdout_heur_wr`（未见卡组）** 与 **`vs_heur_wr`** 是否优于旧基线。
3. **1 代完整闭环验证**：在 `data/selfplay/m19_text_v2` 跑通 1 代完整的 `collect -> train -> export ONNX -> arena`（`0` script errors），验证 `v2` 端到端无任何兼容性报错（验收完停机即可，等我确认后再决定是否拉起通宵）。

---

## 三、回执要求

在 `E:\仓库\代码项目\YGO\ygo-duel-ai\M19_1_CARD_TEXT_PRIOR_RECEIPT.md` 中完整记录：
1. `card_text_emb.npz` 实际使用的编码器、覆盖卡数、文件大小及 3 组语义近邻抽检结果；
2. `entity_crossattn_v2` 改动清单（是否涉及 C++ 协议及 ONNX 误差）；
3. `gate_max_second_drop=0.15` 修改与全部单测结果；
4. `v1` vs `v2` 离线同数据 A/B 指标表 + `v2` Arena 实战与 1 代闭环实测数据；
5. 确认 `m13_arch/` 历史资产与 `:7911` / `:18765` 服务 100% 未受影响。
