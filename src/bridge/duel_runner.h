#pragma once

#include "bridge/decision_agent.h"

#include <cstdint>
#include <string>

namespace ygo_ai {

class CardIRDatabase;

struct DuelConfig {
    std::string cdb_path;
    std::string script_dir;
    std::string deck0_path;
    std::string deck1_path;
    uint32_t seed = 42;
    uint32_t max_turns = 200;
    uint32_t max_decisions = 5000;
};

struct DuelResult {
    int winner = -1; // 0 或 1，-1 表示平局/未决
    uint32_t turns = 0;
    uint32_t decisions = 0;
    uint32_t retry_count = 0;
    uint32_t script_errors = 0;
    uint32_t fog_of_war_violations = 0;
    uint32_t chain_windows = 0;
    std::string last_retry_msg;
    FullDuelState sample_state;
    bool has_sample_state = false;
    DecisionContext sample_context;
    bool has_sample_context = false;
    std::vector<TimingWindowEvent> timing_events;
};

class DuelRunner {
public:
    explicit DuelRunner(DuelConfig config);
    ~DuelRunner();

    DuelRunner(const DuelRunner&) = delete;
    DuelRunner& operator=(const DuelRunner&) = delete;

    DuelResult RunMatch(IDecisionAgent& p0, IDecisionAgent& p1, const CardIRDatabase* ir_db = nullptr);
    DuelResult RunRandomMatch(const CardIRDatabase* ir_db = nullptr);

private:
    DuelConfig config_;
    intptr_t pduel_ = 0;
};

} // namespace ygo_ai
