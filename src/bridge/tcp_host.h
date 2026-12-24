#pragma once

#include "ir/card_ir.h"

#include <cstdint>
#include <string>

namespace ygo_ai {

struct TcpHostConfig {
    std::string bind_addr = "127.0.0.1";
    uint16_t port = 0;
    std::string cdb_path = "assets/cards.cdb";
    std::string script_dir = "third_party/ygopro-scripts";
    std::string extra_script_dir;
    std::string deck0_path;
    std::string deck1_path;
    std::string p1_agent_kind = "ir_heuristic";
    std::string p1_onnx_model_path;
    uint32_t seed = 20261299;
    uint32_t start_lp = 8000;
    uint32_t start_hand = 5;
    uint32_t draw_count = 1;
    uint32_t duel_opt = (5U << 16);
    uint32_t max_turns = 200;
    uint32_t max_decisions = 5000;
    uint32_t server_version = 0x1360;
    bool enforce_version = false;
    bool host_copilot_driver = false;
    uint32_t timeout_ms = 30000;
};

int RunTcpHostMode(const TcpHostConfig& cfg, const CardIRDatabase* ir_db);

} // namespace ygo_ai
