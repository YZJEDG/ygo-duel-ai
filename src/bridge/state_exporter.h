#pragma once

#include <nlohmann/json.hpp>

#include <cstdint>
#include <string>
#include <vector>

namespace ygo_ai {

struct CardInstanceState {
    uint32_t code = 0;          // 卡号（对手未知手牌/里侧盖卡会被遮罩为 0）
    uint8_t controller = 0;
    uint8_t location = 0;
    uint8_t sequence = 0;
    uint8_t position = 0;
    int32_t attack = 0;
    int32_t defense = 0;
    bool is_masked = false;     // Fog-of-War 遮罩标记
    bool is_negated = false;    // 效果是否被无效化
    std::vector<uint32_t> active_flags; // 硬一回合一次等 flag_effect 记录
};

struct ChainLinkState {
    uint8_t chain_index = 0;
    uint8_t triggering_player = 0;
    uint32_t code = 0;
    uint16_t triggering_location = 0;
};

struct FullDuelState {
    uint8_t perspective_player = 0;
    uint8_t turn_player = 0;
    uint32_t turn_count = 0;
    uint16_t phase = 0;
    int32_t lp[2] = {8000, 8000};

    std::vector<CardInstanceState> field_cards;
    std::vector<uint32_t> my_deck_multiset;
    uint32_t opp_deck_count = 0;

    std::vector<ChainLinkState> current_chain;
    std::vector<std::string> active_locks;
    // Per-player publicly activated card codes during the current turn (cleared on MSG_NEW_TURN).
    // Strictly FoW-safe: populated only from public MSG_CHAINING / public effect activations.
    std::vector<uint32_t> used_hopt_codes[2];
};

FullDuelState ExportFullState(intptr_t pduel, uint8_t perspective_player);
nlohmann::json ToJson(const FullDuelState& state);

// M19.2 TRAINING-ONLY privileged snapshot (NO Fog-of-War masking).
// STRICT REDLINE: NEVER pass to any decision agent, TensorEncoder, SHM v2, or ONNX export.
struct PrivilegedCardInfo {
    uint32_t code = 0;
    uint32_t alias = 0;
    uint32_t type = 0;
    uint32_t level = 0;
    int32_t atk = 0;
    bool is_facedown = false;
    bool is_monster = false;
    bool is_spell = false;
    bool is_trap = false;
    bool is_quickplay = false;
    bool is_continuous = false;
    bool is_counter = false;
};

struct PrivilegedDuelState {
    uint8_t turn_player = 0;
    uint32_t turn_count = 0;
    bool is_main_phase = false;
    bool is_battle_phase = false;
    int32_t lp[2] = {8000, 8000};
    std::vector<PrivilegedCardInfo> hand[2];
    std::vector<PrivilegedCardInfo> mzone[2];
    std::vector<PrivilegedCardInfo> szone[2];
    std::vector<PrivilegedCardInfo> main_deck[2];
    std::vector<PrivilegedCardInfo> extra_deck[2];
};

// M19.2 TRAINING-ONLY: reads raw pduel without FoW masking for privileged critic targets.
PrivilegedDuelState ExportPrivilegedState(intptr_t pduel);

} // namespace ygo_ai
