#pragma once

#include "bridge/state_exporter.h"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace ygo_ai {

struct BeliefSnapshot;
struct DuelConfig;
struct RecordedAction;

struct RecordedAction {
    uint8_t player = 0;
    bool is_bytes = false;
    int32_t responsei = 0;
    std::vector<uint8_t> responseb;
};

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
    // Candidate target controller (0 or 1) when known from MSG_SELECT_CARD/TRIBUTE/UNSELECT, else 0xFF.
    uint8_t target_controller = 0xFF;
};

struct PublicHistoryEvent {
    uint8_t actor = 0;
    uint32_t turn = 0;
    uint16_t phase = 0;
    uint8_t event_kind = 0; // 0=activate, 1=summon, 2=sp_summon, 3=attack, 4=set, 5=chain_negate, 6=other
    uint32_t card_code = 0; // Only populated for publicly visible cards; facedown/set MUST be 0
    uint8_t chain_depth = 0;
};

struct DecisionContext {
    DecisionType type = DecisionType::IdleCmd;
    uint8_t player = 0;
    bool cancelable = false;
    uint32_t min_select = 0;
    uint32_t max_select = 0;
    // Selection intent context from MSG_HINT(HINT_SELECTMSG) & MSG_SELECT_EFFECTYN/OPTION desc
    uint32_t hint_msg = 0;
    uint32_t select_desc = 0;
    uint8_t cand_self_count = 0;
    uint8_t cand_opp_count = 0;
    uint8_t cand_deck_gy_count = 0;
    FullDuelState state;
    std::vector<LegalAction> legal_actions;
    const BeliefSnapshot* belief = nullptr;
    const std::vector<PublicHistoryEvent>* public_history = nullptr;
    uint32_t turn_summon_count = 0;
};

struct TimingWindowEvent {
    uint32_t turn_count = 0;
    uint16_t phase = 0;
    uint8_t window_player = 0;
    bool had_optional_chain = false;
    bool player_activated = false;
    uint32_t last_chain_code = 0;
    uint32_t turn_summon_count = 0;
    bool is_summon_window = false;
};

class IDecisionAgent {
public:
    virtual ~IDecisionAgent() = default;
    virtual uint32_t ChooseActionIndex(const DecisionContext& ctx) = 0;
    virtual void BindReplayContext(const DuelConfig* /*cfg*/,
                                     const std::vector<RecordedAction>* /*prefix*/) {}
};

} // namespace ygo_ai
