# ygo-duel-ai

游戏王对战 AI 研究项目。

## 第一性原理
**在规则内必须赢。** 纯 0/1 胜率目标，零中间奖励。

## 五层架构
- **L1 (`YGO-Bridge`)**：直读 `ygopro-core` 内存状态 + 公平视野遮罩 + 时点捕获 + 快照/回滚
- **L2 (`Card-IR`)**：离线联合解析 `cards.cdb` 与 `c{code}.lua` 为结构化逻辑与跨轴跳板 (`bridge_tags`)
- **L3 (`Belief-Engine`)**：明牌账本 + 多轴独立概率叠加 + 时点泄露贝叶斯更新
- **L4 (`State-Encoder`)**：融合我方精确状态、对手信念分布与 `Card-IR`
- **L5 (`Decision-Core`)**：起手自我审计 + 动态防坑/交坑 + 机会节点搏命推演

## 里程碑
- Milestone 1：编译 `ygopro-core`，完成无渲染 C++ 最小对局壳与 `ExportFullState`
- Milestone 2：跑通 `cards.cdb` + `lua` 到 `Card-IR` 的离线编译脚本
- Milestone 3：接入高层推理模型跑通完整对局闭环
