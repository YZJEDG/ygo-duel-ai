#pragma once

#include "belief/belief_engine.h"
#include "bridge/decision_agent.h"

#include <cstdint>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

namespace ygo_ai {

class CardIRDatabase;
class IPolicyValueEvaluator;

using DecisionCallback = std::function<void(const DecisionContext&, uint32_t)>;
// M19.2 TRAINING-ONLY: invoked strictly AFTER agent.ChooseActionIndex(ctx) returns.
using PrivilegedDecisionCallback = std::function<void(const DecisionContext&, uint32_t, intptr_t)>;
using ReplayDecisionCallback = std::function<void(size_t step_idx, const DecisionContext& ctx, const RecordedAction& chosen_rec)>;

struct DeckData {
    std::vector<uint32_t> main;
    std::vector<uint32_t> extra;
    std::vector<uint32_t> side;
};

struct DuelConfig {
    std::string cdb_path;
    std::vector<std::string> overlay_cdbs;
    std::string script_dir;
    std::string extra_script_dir;
    std::vector<std::string> extra_script_dirs;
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
    PrivilegedDecisionCallback on_decision_priv;
};

DeckData LoadYdkDeck(const std::string& path);
void ClearScriptCache();
bool ReloadCoreEnvironment(
    const std::string& cdb_path,
    const std::vector<std::string>& overlay_cdbs,
    const std::string& script_dir,
    const std::vector<std::string>& extra_script_dirs,
    const std::string& extra_script_dir = "");
bool LookupLoadedCardStats(uint32_t code, uint32_t* out_type, int32_t* out_atk, int32_t* out_def);
struct DiyVerifyReport {
    bool ok = false;
    bool l2_ok = false;
    uint32_t l2_checked_cards = 0;
    std::vector<std::string> l2_errors;
    bool l3_ok = false;
    uint32_t l3_steps = 0;
    uint32_t l3_turns = 0;
    double l3_elapsed_ms = 0.0;
    uint32_t l3_script_errors = 0;
    std::vector<std::string> l3_errors;
    bool l5_ok = false;
    uint32_t l5_games_played = 0;
    uint32_t l5_decisions_checked = 0;
    uint32_t l5_nonfinite_count = 0;
    uint32_t l5_oob_action_count = 0;
    uint32_t l5_script_errors = 0;
    std::vector<std::string> l5_errors;
};
DiyVerifyReport VerifyDiyPackCore(
    const std::string& base_cdb,
    const std::string& overlay_cdb,
    const std::string& base_script_dir,
    const std::string& overlay_script_dir,
    const std::vector<uint32_t>& pack_card_ids,
    const std::string& deck0_path,
    const std::string& deck1_path,
    const CardIRDatabase* ir_db);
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

struct ShadowSnapshotSpec {
    DecisionType decision_type = DecisionType::IdleCmd;
    uint8_t player = 0;
    uint32_t turn_summon_count = 0;
    FullDuelState state;
    std::vector<PublicHistoryEvent> public_history;
    std::vector<LegalAction> legal_actions;
    std::vector<uint32_t> opp_revealed_codes;
    BeliefSnapshot belief;
    bool has_belief = false;
    std::string cdb_path = "assets/cards.cdb";
    std::vector<std::string> overlay_cdbs;
    std::string script_dir = "third_party/ygopro-scripts";
    std::string extra_script_dir;
    std::vector<std::string> extra_script_dirs;
    uint32_t shadow_k = 3;
    double shadow_max_ms = 200.0;
    uint32_t lookahead_steps = 2;
    uint32_t quiescent_extra_steps = 2;
    std::string root_search_mode = "puct"; // "puct" or "gumbel"
    float c_puct = 1.25f;
    float gumbel_c_visit = 50.0f;
    float gumbel_c_scale = 1.0f;
    uint32_t gumbel_max_considered = 8;
    uint32_t seed = 42;
};

struct ShadowOutcomeDiff {
    bool has_outcome_diff = false;
    int lp_delta_me = 0;
    int lp_delta_opp = 0;
    int my_mzone_delta = 0;
    int opp_mzone_delta = 0;
    int my_szone_delta = 0;
    int opp_szone_delta = 0;
    int my_hand_delta = 0;
    int my_grave_delta = 0;
    int opp_grave_delta = 0;
    std::vector<uint32_t> my_mzone_added;
    std::vector<uint32_t> opp_mzone_removed;
    std::string next_decision_type;
    int next_legal_count = 0;
    bool opp_chain_window = false;
    bool has_random_event = false;
    bool duel_ended = false;
    int winner = -1;
};

struct ShadowComboRollout {
    bool has_combo_rollout = false;
    int steps_taken = 0;
    std::string stop_reason;
    std::vector<uint32_t> final_my_mzone;
    int final_my_total_atk = 0;
    int final_my_szone_count = 0;
    int final_my_hand_count = 0;
    int final_my_grave_count = 0;
    int lp_delta_me = 0;
    int lp_delta_opp = 0;
    float final_eval_win_prob = 0.5f;
    std::vector<std::string> step_trace;
};

struct ShadowLookaheadCandidate {
    uint32_t auth_action_index = 0;
    uint32_t auth_action_id = 0;
    uint32_t shadow_action_index = 0;
    double prior = 0.0;
    double q_value = 0.5;
    uint32_t visits = 0;
    ShadowOutcomeDiff outcome_diff;
    ShadowComboRollout combo_rollout;
};

struct ShadowLookaheadResult {
    bool shadow_used = false;
    uint32_t shadow_k = 0;
    uint32_t shadow_worlds_run = 0;
    uint32_t shadow_intersect_count = 0;
    double shadow_ms = 0.0;
    std::string fallback_reason;
    uint32_t recommended_auth_index = 0;
    uint32_t recommended_action_id = 0;
    float root_value = 0.0f;
    double root_win_prob = 0.5;
    std::vector<ShadowLookaheadCandidate> candidates;
    std::vector<double> auth_q_values;
    std::vector<uint32_t> auth_visits;
};

ShadowLookaheadResult EvaluateShadowLookahead(
    const ShadowSnapshotSpec& spec,
    const IPolicyValueEvaluator* evaluator,
    const CardIRDatabase* ir_db,
    const std::vector<float>* root_logits_opt = nullptr,
    float root_value_opt = 0.0f,
    bool has_root_eval = false);

} // namespace ygo_ai
