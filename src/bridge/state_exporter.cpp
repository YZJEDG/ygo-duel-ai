#include "bridge/state_exporter.h"

namespace ygo_ai {

FullDuelState ExportFullState(intptr_t /*pduel*/, uint8_t perspective_player) {
    FullDuelState state;
    state.perspective_player = perspective_player;
    // TODO(Milestone 1): 接入 ygopro-core 源码后将 pduel 强转为 duel*，
    // 直读 pduel->game_field、core.current_chain、player.effects 与 flag_effect，
    // 并严格屏蔽对手未知手牌/里侧盖卡及我方卡组顺序。
    return state;
}

} // namespace ygo_ai
