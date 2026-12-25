#pragma once

#include "bridge/decision_agent.h"

#include <cstdint>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

namespace ygo_ai {

class CardIRDatabase;

using DecisionCallback = std::function<void(const DecisionContext&, uint32_t)>;
using ReplayDecisionCallback = std::function<void(size_t step_idx, const DecisionContext& ctx, const RecordedAction& chosen_rec)>;

struct DeckData {
    std::vector<uint32_t> main;
    std::vector<uint32_t> extra;
    std::vector<uint32_t> side;
};

struct DuelConfig {
    std::string cdb_path;
    std::string script_dir;
    std::string extra_script_dir;
    std::string deck0_path;
    std::string deck1_path;
    bool use_deck0_override = false;
    DeckData deck0_override;
    bool use_deck1_override = false;
    DeckData deck1_override;
    uint64_t seed = 42ULL;
    bool shuffle_decks_on_start = true;
    uint32_t start_lp = 8000;
    uint32_t start_hand = 5;
    uint32_t draw_count = 1;
    uint32_t duel_opt = (5U << 16);
    uint32_t max_turns = 200;
    uint32_t max_decisions = 5000;
    bool record_actions = false;
    bool fast_rollout_mode = false;
    bool eval_belief = false;
    DecisionCallback on_decision;
};

DeckData LoadYdkDeck(const std::string& path);
bool IsExtraDeckCard(const std::string& cdb_path, uint32_t code);
std::vector<LegalAction> BuildSelectPlaceActions(
    uint8_t player,
    uint32_t field_mask,
    const FullDuelState& state,
    bool link_summon_flow = false,
    const CardIRDatabase* ir_db = nullptr);
int ApplySideDeckSwap(
    const DeckData& base_deck,
    DeckData& out_deck,
    bool going_first,
    const std::string& cdb_path,
    const CardIRDatabase* ir_db,
    int max_swaps = 6);

struct BeliefEvalStats {
    double brier_sum = 0.0;
    uint64_t samples = 0;
    std::unordered_map<std::string, double> tag_brier_sum;
    std::unordered_map<std::string, uint64_t> tag_samples;

    void Merge(const BeliefEvalStats& other) {
        brier_sum += other.brier_sum;
        samples += other.samples;
        for (const auto& kv : other.tag_brier_sum) {
            tag_brier_sum[kv.first] += kv.second;
        }
        for (const auto& kv : other.tag_samples) {
            tag_samples[kv.first] += kv.second;
        }
    }
};

struct DuelResult {
    int winner = -1; // 0 或 1，-1 表示平局/未决
    uint32_t turns = 0;
    uint32_t decisions = 0;
    uint32_t retry_count = 0;
    uint32_t script_errors = 0;
    uint32_t fog_of_war_violations = 0;
    uint32_t chain_windows = 0;
    bool stall_timeout = false;
    std::vector<uint32_t> opening_hand_p0;
    std::vector<uint32_t> shuffled_main0;
    std::vector<uint32_t> shuffled_main1;
    std::vector<uint32_t> extra0;
    std::vector<uint32_t> extra1;
    int32_t replay_stopped_step = -1;
    std::string last_retry_msg;
    FullDuelState sample_state;
    bool has_sample_state = false;
    std::vector<PublicHistoryEvent> sample_history;
    DecisionContext sample_context;
    bool has_sample_context = false;
    std::vector<TimingWindowEvent> timing_events;
    std::vector<RecordedAction> recorded_actions;
    BeliefEvalStats belief_eval;
};

class DuelRunner {
public:
    explicit DuelRunner(DuelConfig config);
    ~DuelRunner();

    DuelRunner(const DuelRunner&) = delete;
    DuelRunner& operator=(const DuelRunner&) = delete;

    DuelResult RunMatch(IDecisionAgent& p0, IDecisionAgent& p1, const CardIRDatabase* ir_db = nullptr);
    DuelResult RunRandomMatch(const CardIRDatabase* ir_db = nullptr);

    static DuelResult ReplayExact(
        const DuelConfig& cfg,
        const std::vector<RecordedAction>& prefix_actions,
        uint8_t perspective_player,
        const CardIRDatabase* ir_db = nullptr);

    static DuelResult ReplayRawResponses(
        const DuelConfig& cfg,
        const std::vector<std::vector<uint8_t>>& raw_responses,
        const ReplayDecisionCallback& cb,
        const CardIRDatabase* ir_db = nullptr);

    static DuelResult SimulateFromReplay(
        const DuelConfig& cfg,
        const std::vector<RecordedAction>& prefix_actions,
        uint8_t perspective_player,
        uint32_t determinization_seed,
        uint32_t forced_first_action_index,
        bool has_forced_action,
        IDecisionAgent& p0_rollout,
        IDecisionAgent& p1_rollout,
        const CardIRDatabase* ir_db,
        const BeliefSnapshot* belief_hint = nullptr,
        uint32_t forced_opp_handtrap_code = 0);

    static DuelResult EvaluateAfterReplaySteps(
        const DuelConfig& cfg,
        const std::vector<RecordedAction>& prefix_actions,
        uint8_t perspective_player,
        uint32_t determinization_seed,
        uint32_t forced_first_action_index,
        uint32_t max_post_prefix_steps,
        IDecisionAgent& p0_rollout,
        IDecisionAgent& p1_rollout,
        const CardIRDatabase* ir_db,
        const BeliefSnapshot* belief_hint = nullptr,
        uint32_t quiescent_extra_steps = 4,
        uint32_t forced_opp_handtrap_code = 0);

private:
    DuelConfig config_;
    intptr_t pduel_ = 0;
};

} // namespace ygo_ai
