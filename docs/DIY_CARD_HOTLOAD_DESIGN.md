# DIY 卡 LLM 沙盒验证与 Card-IR 增量热加载设计方案

- **适用仓库**：`ygo-duel-ai`
- **设计定位**：面向自定义/DIY 卡与实验性平衡补丁的轻量准入与热加载机制
- **核心原则**：
  1. **代码即真理**：直读 `.cdb` 与 `.lua` 复用现有三层 `Card-IR v2` 解析器，不引入额外的冻结文本 Embedding，零推理延迟与显存开销。
  2. **物理与运行时双隔离**：官方 OCG `cards.cdb`、`script/` 与 15,258 张基础 Card-IR 始终只读不动，DIY 资产严格隔离。
  3. **LLM 职责收敛**：LLM 仅负责在无头沙盒中验证/修复 Lua 报错，并对非标魔改脚本补充轻量 IR 覆写，不介入实时打牌决策。

---

## 1. 目录约定

在仓库根目录下新增独立工作区 `data/diy/`，通过目录流转表达准入状态：

```text
data/diy/
├── staging/                  # 待验区：放入未验证的 DIY 卡包
│   └── <pack_name>/
│       ├── pack_meta.json    # 卡包元数据与安全策略声明（含覆写白名单）
│       ├── cards.cdb         # 仅含本包 DIY 卡的增量 SQLite
│       ├── script/           # 对应 c<id>.lua
│       ├── decks/            # 可选：配套测试/实战 .ydk
│       └── ir_override.json  # 可选：LLM 审校后补充的 IR 覆写
├── verified/                 # 准入区：通过 L1–L5 沙盒验收的可用卡包
│   └── <pack_name>/
│       ├── pack_meta.json
│       ├── cards.cdb
│       ├── script/
│       ├── ir_override.json
│       ├── ir_delta.json     # 增量编译产物（仅含本包卡片的 Card-IR v2）
│       └── manifest.json     # SHA-256 校验和、验收时间、沙盒版本号
└── quarantine/               # 隔离区：验收失败的包与报错日志（供 LLM 返工修脚本）
```

---

## 2. 官方卡号覆写安全策略

针对 DIY 卡包是否允许覆写（Patch/Errata）官方 OCG 卡号，执行**“默认严禁、显式白名单放行、全程打标隔离”**四条红线：

1. **默认严禁撞号（Default Deny）**
   - L1 校验时自动将卡包 `cards.cdb` 中的所有 `id` 与官方基础 `cards.cdb` 比对；任何命中官方卡号的 ID 默认直接拦截并打回 `quarantine/`。
   - 纯原创 DIY 卡统一推荐使用高段非碰撞卡号（建议 `id >= 99000000`）。
2. **显式白名单放行（Explicit Patch Mode）**
   - 若确实需要测试官方卡的自定义 Errata、增强补丁或脚本热修，必须在 `pack_meta.json` 中显式声明：
     ```json
     {
       "pack": "ocg_balance_patch_v1",
       "allow_official_override": true,
       "patched_official_ids": [14558127, 23434538],
       "reason": "自定义环境平衡性测试"
     }
     ```
   - L1 校验仅放行同时满足 `allow_official_override == true` 且出现在 `patched_official_ids` 白名单中的官方卡号；白名单之外的撞号依然报错拦截。
3. **仅内存叠加，严禁落盘覆写**
   - 覆写仅在运行时内存叠加层生效（`CardIRStore` DIY 叠加表 + 引擎高优先级脚本路径）；官方 `cards.cdb`、`script/` 与基础 IR 缓存全程只读。卸载或切换卡包后，官方原版卡片行为与 IR 立即无损恢复。
4. **训练与录像回流硬隔离（防污染红线）**
   - **训练轨禁入**：标准 RL 自博弈训练（如 `m11_local`、`m13_arch`）与正式 BO3 世界赛验收轨默认屏蔽 `data/diy/`；若误传 `--diy-packs`，启动阶段直接抛出配置断言拒绝运行（除非显式开启独立的实验训练标志 `--allow-diy-training`）。
   - **录像防污染标签**：任何加载了 DIY 包（尤其是 `allow_official_override == true`）的对局，在房间提示与导出录像元数据中强制写入 `diy_packs` 与 `diy_patched: true` 标记。`run_selfplay_loop.py` 的 `live-scan` 与 `yrp_to_shard.py` 遇到含 DIY 标记的 `.yrp3d` 时**自动跳过**，严禁混入官方 OCG 的 `data/replays/human/1v1` AWR 训练池。

---

## 3. L1–L5 无头沙盒准入验收闭环

验收器以**独立隔离进程**拉起 `headless_harness`（配硬超时与步数上限），防止劣质 Lua 引发的死循环或段错误影响主训练进程、WebUI 或 `:7911` 宿主机。

| 阶段 | 检查项 | 通过标准 | 失败处置 |
| :--- | :--- | :--- | :--- |
| **L1 静态校验** | `.cdb` 表结构、`datas/texts` 完整性、官方卡号碰撞与白名单核验 | 合法 SQLite、位掩码合法、无未声明的官方卡号冲突 | 输出缺失字段或冲突 ID，退回 `quarantine/` |
| **L2 Lua 装载** | `luaL_loadfile` 语法校验 + `initial_effect(c)` 挂载 | 零语法错误、零未定义全局变量报错、效果注册正常返回 | 截取 `ocgcore` stderr 报错行交给 LLM 修复 |
| **L3 生命周期冒烟** | 最小沙盒局（配木桩卡）：起手/通召/特召 → 发动与接连锁 → 离场/送墓/除外/回卡组 | 单局消息步数 `<= 200`、耗时 `<= 3s`、零死循环与崩退 | 保存触发异常的动作序列与日志至 `quarantine/` |
| **L4 IR 抽取体检** | 运行现有三层 `Card-IR v2` 解析器 | 正常产出 IR；若注册了多个效果但静态解析全空，抛出 `IR_SPARSE_WARNING` | 触发 LLM 审校 Lua 与 IR 差异，按需生成 `ir_override.json` |
| **L5 张量与决策闭环** | 用测试 `.ydk` 对阵基线卡组跑 2 局无头对局（挂载 `TensorEncoder`） | 观测张量零 `NaN`/`Inf`、合法动作掩码无越界、对局正常结算 | 定位异常特征槽位并拦截准入 |

L1–L5 全部通过后，计算 `.cdb` / `script/` / `pack_meta.json` / `ir_override.json` 的联合 SHA-256 写入 `manifest.json`，并原子迁入 `data/diy/verified/<pack_name>/`。

---

## 4. IR 覆写协议（`ir_override.json`）

采用轻量 **Merge Patch** 机制：静态解析器能识别的标准效果全部保留，LLM 仅对非标自定义封装函数导致的漏抽/误判做增量补齐。

```json
{
  "schema_version": 1,
  "pack": "astral_abyss_diy",
  "overrides": {
    "99001001": {
      "mode": "merge",
      "flags_add": ["is_handtrap", "can_negate", "has_hopt"],
      "flags_remove": [],
      "effect_hints": [
        {
          "trigger_zone": "HAND",
          "timing": "QUICK",
          "cost": "DISCARD_SELF",
          "impact": ["NEGATE_EFFECT", "DESTROY"],
          "disruption_tier": 3
        }
      ],
      "reason": "Lua 使用了自定义封装函数 Astral.Negate，静态解析器未识别 CATEGORY_NEGATE",
      "verified_by": "llm_sandbox_v1"
    }
  }
}
```

- **`mode`**：默认 `"merge"`（叠加 `flags_add` / 剔除 `flags_remove` 并合并 `effect_hints`）；极端魔改脚本可设 `"replace"` 完全覆写。
- **白名单强校验**：加载覆写文件时严格校验所有字段与枚举值是否属于 `Card-IR v2` 合法集合，杜绝无效键名静默失效。

---

## 5. Card-IR 增量热加载与运行时集成

1. **哈希增量编译**
   - 启动或触发热重载时，仅比对 `verified/<pack>/manifest.json` 哈希；只对新增或变更卡包执行三层 IR 解析 + 应用 `ir_override.json` 生成 `ir_delta.json`（毫秒级完成），绝不重编 15,258 张基础 OCG 卡。
2. **双层内存叠加（`CardIRStore`）**
   - C++ 与 Python 侧均维持「只读基础表 + 可热替换 DIY 叠加表」双层字典；查询 `card_id` 时优先命中 DIY 叠加表，未命中再回退基础表。
3. **显式按需启用**
   - 通过 CLI 参数 `--diy-packs <pack1,pack2|all>` 或 `:7911` 房间配置按需挂载；启用时将 `verified/<pack>/script` 置于引擎脚本搜索路径最高优先级，并挂载对应增量 `.cdb` 只读连接。
4. **MCP 外交官原子工具接入（`mcp_diplomat_server.py`）**
   - 预留两个原子工具完成全自动闭环：
     - `verify_diy_pack(pack_name)`：执行 L1–L5 沙盒验收并返回结构化报错或 IR 体检报告；
     - `reload_diy_packs(packs)`：校验 `manifest.json` 并触发 `CardIRStore` 与实盘引擎热重载。