#pragma once

#include "bridge/state_exporter.h"

#include <cstdint>
#include <string>
#include <vector>

namespace ygo_ai {

struct BeliefSnapshot;

enum class DecisionType {
    IdleCmd,
    BattleCmd,
    SelectChain,
    SelectEffectYN,
    SelectYesNo,
    SelectOption,
    SelectCard,
    SelectTribute,
    SelectPosition,
    SelectPlace,
    SelectDisfield,
    SelectUnselectCard,
    SortCard,
    SelectSum,
    SelectCounter,
    AnnounceRace,
    AnnounceAttrib,
    AnnounceCard,
    AnnounceNumber
};

struct LegalAction {
    uint32_t action_id = 0;
    std::string category;
    uint32_t card_code = 0;
    uint32_t desc_id = 0;
    uint8_t location = 0;
    uint8_t sequence = 0;
    int32_t raw_responsei = 0;
    std::vector<uint8_t> raw_responseb;
    bool is_bytes_response = false;
};

struct DecisionContext {
    DecisionType type = DecisionType::IdleCmd;
    uint8_t player = 0;
    bool cancelable = false;
    uint32_t min_select = 0;
    uint32_t max_select = 0;
    FullDuelState state;
    std::vector<LegalAction> legal_actions;
    const BeliefSnapshot* belief = nullptr;
};

struct TimingWindowEvent {
    uint32_t turn_count = 0;
    uint16_t phase = 0;
    uint8_t window_player = 0;
    bool had_optional_chain = false;
    bool player_activated = false;
    uint32_t last_chain_code = 0;
};

class IDecisionAgent {
public:
    virtual ~IDecisionAgent() = default;
    virtual uint32_t ChooseActionIndex(const DecisionContext& ctx) = 0;
};

} // namespace ygo_ai
