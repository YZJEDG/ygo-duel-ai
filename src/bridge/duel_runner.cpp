#include "bridge/duel_runner.h"
#include "bridge/state_exporter.h"

namespace ygo_ai {

DuelRunner::DuelRunner(DuelConfig config)
    : config_(std::move(config)) {}

DuelRunner::~DuelRunner() {
    // TODO(Milestone 1): 调用 end_duel(pduel_) 释放内核资源
    pduel_ = 0;
}

DuelResult DuelRunner::RunRandomMatch() {
    DuelResult result;
    // TODO(Milestone 1):
    // 1. 注册 set_script_reader / set_card_reader / set_message_handler
    // 2. create_duel(config_.seed) -> 加载 .ydk 调用 new_card -> start_duel(0)
    // 3. 循环 process() 处理 MSG_SELECT_IDLECMD / MSG_SELECT_CHAIN / MSG_SELECT_CARD 等消息
    // 4. 在每个决策点调用 ExportFullState(pduel_, player) 验证内存导出
    (void)ExportFullState(pduel_, 0);
    return result;
}

} // namespace ygo_ai
