#pragma once

#include "ir/card_ir.h"

#include <cstdint>
#include <string>

namespace ygo_ai {

struct TcpHostConfig {
    std::string bind_addr = "127.0.0.1";
    uint16_t port = 0;
    std::string cdb_path = "assets/cards.cdb";
    std::vector<std::string> overlay_cdbs;
    std::string script_dir = "third_party/ygopro-scripts";
    std::string extra_script_dir;
    std::vector<std::string> extra_script_dirs;
    std::vector<std::string> diy_packs;
    bool diy_patched = false;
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

struct TcpLobbyConfig {
    std::string bind_addr = "127.0.0.1";
    uint16_t port = 7911;
    std::string cdb_path = "assets/cards.cdb";
    std::vector<std::string> overlay_cdbs;
    std::string script_dir = "third_party/ygopro-scripts";
    std::string extra_script_dir;
    std::vector<std::string> extra_script_dirs;
    std::vector<std::string> diy_packs;
    bool diy_patched = false;
    std::string default_mode = "single"; // single | match | tag (used when join password has no S#/M#/T# prefix)
    bool tag_mode = false;
    std::string room_pass;
    uint32_t start_lp = 0; // 0 => auto (8000 single/match / 16000 tag)
    uint32_t start_hand = 5;
    uint32_t draw_count = 1;
    uint16_t time_limit = 180;
    uint32_t server_version = 0x1360;
    bool auto_start_when_all_ready = true;
    uint32_t max_duels = 0; // 0 => serve indefinitely (across all rooms)
    std::string replay_dir = "data/replays/human"; // base dir (1v1/ & tag/); empty disables auto-save
};

void ClearHostScriptCache();
int RunTcpHostMode(const TcpHostConfig& cfg, const CardIRDatabase* ir_db);
int RunTcpLobbyMode(const TcpLobbyConfig& cfg);

} // namespace ygo_ai
