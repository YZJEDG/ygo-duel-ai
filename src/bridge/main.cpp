#include "belief/belief_engine.h"
#include "bridge/duel_runner.h"
#include "bridge/random_agent.h"
#include "bridge/state_exporter.h"
#include "decision/external_stdio_agent.h"
#include "decision/ir_heuristic_agent.h"
#include "decision/neural_search_agent.h"
#include "decision/onnx_pv_agent.h"
#include "decision/rollout_search_agent.h"
#include "encoder/semantic_encoder.h"
#include "encoder/tensor_encoder.h"
#include "ir/card_ir.h"

#include <nlohmann/json.hpp>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

namespace {

std::unique_ptr<ygo_ai::IDecisionAgent> CreateAgent(
    const std::string& kind,
    const ygo_ai::CardIRDatabase* ir_db,
    uint32_t seed,
    const std::string& name,
    uint32_t rollout_k,
    bool stdio_tensor,
    const std::shared_ptr<const ygo_ai::OnnxPolicyValueModel>& onnx_model,
    float nn_temp,
    uint32_t search_dets,
    uint32_t search_budget,
    double search_max_ms) {
    if (kind == "ir_heuristic") {
        return std::make_unique<ygo_ai::IRHeuristicAgent>(ir_db, seed);
    }
    if (kind == "stdio") {
        return std::make_unique<ygo_ai::ExternalStdioAgent>(ir_db, name, stdio_tensor);
    }
    if (kind == "onnx_pv") {
        return std::make_unique<ygo_ai::OnnxPolicyValueAgent>(onnx_model, ir_db, nn_temp, seed, true);
    }
    if (kind == "neural_search") {
        ygo_ai::NeuralSearchConfig ncfg;
        ncfg.determinizations = search_dets;
        ncfg.search_budget = search_budget;
        ncfg.max_candidates = 5;
        ncfg.lookahead_steps = 2;
        ncfg.quiescent_extra_steps = 4;
        ncfg.max_search_ms = search_max_ms;
        ncfg.seed = seed;
        return std::make_unique<ygo_ai::NeuralSearchAgent>(onnx_model, ir_db, ncfg);
    }
    if (kind == "rollout_search") {
        ygo_ai::RolloutSearchConfig scfg;
        scfg.determinizations = rollout_k;
        scfg.max_candidates = 4;
        scfg.max_rollout_turns = 25;
        scfg.max_rollout_decisions = 120;
        scfg.max_rollouts_per_match = 640;
        scfg.seed = seed;
        return std::make_unique<ygo_ai::RolloutSearchAgent>(ir_db, scfg);
    }
    return std::make_unique<ygo_ai::RandomHeuristicAgent>(seed);
}

} // namespace

int main(int argc, char* argv[]) {
    int matches = 10;
    uint32_t base_seed = 20261223;
    std::string deck0 = "assets/decks/test_vanilla_p0.ydk";
    std::string deck1 = "assets/decks/test_vanilla_p1.ydk";
    std::string ir_path = "data/card_ir/cards_ir.json";
    std::string p0_kind = "random";
    std::string p1_kind = "random";
    uint32_t rollout_k = 4;
    bool dump_state = false;
    bool dump_encoded_state = false;
    bool swap_seats = false;
    bool eval_belief = false;
    bool stdio_tensor = false;
    std::string dump_dataset_path;
    bool append_dataset = false;
    double gamma = 0.995;
    std::string onnx_model_path;
    std::string p0_onnx_model_path;
    std::string p1_onnx_model_path;
    float nn_temp = 0.0f;
    uint32_t search_dets = 4;
    uint32_t search_budget = 12;
    double search_max_ms = 60.0;
    std::string match_format = "bo1";
    bool p0_prefer_second = false;
    bool p1_prefer_second = false;
    bool enable_side = false;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--matches" && i + 1 < argc) {
            matches = std::stoi(argv[++i]);
        } else if (arg == "--seed" && i + 1 < argc) {
            base_seed = static_cast<uint32_t>(std::stoul(argv[++i]));
        } else if (arg == "--deck0" && i + 1 < argc) {
            deck0 = argv[++i];
        } else if (arg == "--deck1" && i + 1 < argc) {
            deck1 = argv[++i];
        } else if (arg == "--ir-path" && i + 1 < argc) {
            ir_path = argv[++i];
        } else if (arg == "--p0-agent" && i + 1 < argc) {
            p0_kind = argv[++i];
        } else if (arg == "--p1-agent" && i + 1 < argc) {
            p1_kind = argv[++i];
        } else if (arg == "--rollout-k" && i + 1 < argc) {
            rollout_k = static_cast<uint32_t>(std::stoul(argv[++i]));
        } else if (arg == "--dump-state") {
            dump_state = true;
        } else if (arg == "--dump-encoded-state") {
            dump_encoded_state = true;
        } else if (arg == "--swap-seats") {
            swap_seats = true;
        } else if (arg == "--eval-belief") {
            eval_belief = true;
        } else if (arg == "--stdio-tensor") {
            stdio_tensor = true;
        } else if (arg == "--dump-dataset" && i + 1 < argc) {
            dump_dataset_path = argv[++i];
        } else if (arg == "--append-dataset") {
            append_dataset = true;
        } else if (arg == "--gamma" && i + 1 < argc) {
            gamma = std::stod(argv[++i]);
        } else if (arg == "--onnx-model" && i + 1 < argc) {
            onnx_model_path = argv[++i];
        } else if (arg == "--p0-onnx-model" && i + 1 < argc) {
            p0_onnx_model_path = argv[++i];
        } else if (arg == "--p1-onnx-model" && i + 1 < argc) {
            p1_onnx_model_path = argv[++i];
        } else if (arg == "--nn-temp" && i + 1 < argc) {
            nn_temp = std::stof(argv[++i]);
        } else if (arg == "--search-dets" && i + 1 < argc) {
            search_dets = static_cast<uint32_t>(std::stoul(argv[++i]));
        } else if (arg == "--search-budget" && i + 1 < argc) {
            search_budget = static_cast<uint32_t>(std::stoul(argv[++i]));
        } else if (arg == "--search-max-ms" && i + 1 < argc) {
            search_max_ms = std::stod(argv[++i]);
        } else if (arg == "--match-format" && i + 1 < argc) {
            match_format = argv[++i];
        } else if (arg == "--p0-prefer-second") {
            p0_prefer_second = true;
        } else if (arg == "--p1-prefer-second") {
            p1_prefer_second = true;
        } else if (arg == "--enable-side") {
            enable_side = true;
        }
    }

    if (match_format != "bo1" && match_format != "bo3") {
        std::cerr << "[ygo-duel-ai] Invalid --match-format: " << match_format << " (expected bo1 or bo3)\n";
        return 1;
    }

    const bool stdio_mode = (p0_kind == "stdio" || p1_kind == "stdio");
    const bool need_record = (p0_kind == "rollout_search" || p1_kind == "rollout_search" ||
                              p0_kind == "neural_search" || p1_kind == "neural_search");
    const bool need_p0_onnx = (p0_kind == "onnx_pv" || p0_kind == "neural_search");
    const bool need_p1_onnx = (p1_kind == "onnx_pv" || p1_kind == "neural_search");
    if (p0_onnx_model_path.empty()) p0_onnx_model_path = onnx_model_path;
    if (p1_onnx_model_path.empty()) p1_onnx_model_path = onnx_model_path;

    std::shared_ptr<ygo_ai::OnnxPolicyValueModel> p0_model;
    std::shared_ptr<ygo_ai::OnnxPolicyValueModel> p1_model;
    if (need_p0_onnx) {
        p0_model = std::make_shared<ygo_ai::OnnxPolicyValueModel>();
        std::string oerr;
        if (!p0_model->Load(p0_onnx_model_path, &oerr)) {
            std::cerr << "[ygo-duel-ai] Failed to load p0 ONNX model: " << oerr << "\n";
            return 1;
        }
    }
    if (need_p1_onnx) {
        if (p0_model && p1_onnx_model_path == p0_onnx_model_path) {
            p1_model = p0_model;
        } else {
            p1_model = std::make_shared<ygo_ai::OnnxPolicyValueModel>();
            std::string oerr;
            if (!p1_model->Load(p1_onnx_model_path, &oerr)) {
                std::cerr << "[ygo-duel-ai] Failed to load p1 ONNX model: " << oerr << "\n";
                return 1;
            }
        }
    }

    ygo_ai::CardIRDatabase ir_db;
    bool ir_loaded = false;
    long long ir_load_ms = 0;
    if (std::filesystem::exists(ir_path)) {
        const auto ir_t0 = std::chrono::steady_clock::now();
        std::string err;
        ir_loaded = ir_db.LoadFromFile(ir_path, &err);
        const auto ir_t1 = std::chrono::steady_clock::now();
        ir_load_ms = std::chrono::duration_cast<std::chrono::milliseconds>(ir_t1 - ir_t0).count();
        if (!ir_loaded) {
            std::cerr << "[ygo-duel-ai] IR load warning: " << err << "\n";
        }
    }

    int wins_seat[3] = {0, 0, 0}; // p0_seat, p1_seat, draw
    int agent_a_wins = 0;
    int agent_b_wins = 0;
    int agent_a_match_wins = 0;
    int agent_b_match_wins = 0;
    int match_draws = 0;
    int total_games = 0;
    nlohmann::json game_records = nlohmann::json::array();
    uint64_t total_turns = 0;
    uint64_t total_decisions = 0;
    uint64_t total_retries = 0;
    uint64_t total_script_errors = 0;
    uint64_t total_fow_violations = 0;
    uint64_t total_chain_windows = 0;
    uint64_t total_search_calls = 0;
    uint64_t total_rollouts = 0;
    uint64_t total_leaf_evals = 0;
    double total_search_ms = 0.0;
    uint64_t total_inferences = 0;
    double total_infer_ms = 0.0;
    uint64_t total_loop_breaks = 0;
    ygo_ai::BeliefEvalStats belief_stats;
    std::string last_retry_msg;
    bool has_sample = false;
    ygo_ai::FullDuelState sample_state;
    ygo_ai::DecisionContext sample_context;
    ygo_ai::BeliefEngine belief(0, ir_loaded ? &ir_db : nullptr);
    bool has_belief_sample = false;
    ygo_ai::BeliefSnapshot sample_belief;

    std::ofstream dataset_ofs;
    uint64_t dataset_matches_written = 0;
    uint64_t dataset_samples_written = 0;
    if (!dump_dataset_path.empty()) {
        const std::filesystem::path dp(dump_dataset_path);
        if (dp.has_parent_path()) {
            std::filesystem::create_directories(dp.parent_path());
        }
        const auto mode = std::ios::out | (append_dataset ? std::ios::app : std::ios::trunc);
        dataset_ofs.open(dp, mode);
        if (!dataset_ofs.is_open()) {
            std::cerr << "[ygo-duel-ai] Failed to open dataset output: " << dump_dataset_path << "\n";
            return 1;
        }
    }
    const ygo_ai::TensorEncoder tensor_encoder(ir_loaded ? &ir_db : nullptr);

    struct PendingSample {
        uint8_t player = 0;
        uint32_t action_idx = 0;
        nlohmann::json tensor_json;
    };

    const std::string cdb_path = "assets/cards.cdb";
    const ygo_ai::DeckData base_deck_a = (match_format == "bo3" && enable_side) ? ygo_ai::LoadYdkDeck(deck0) : ygo_ai::DeckData{};
    const ygo_ai::DeckData base_deck_b = (match_format == "bo3" && enable_side) ? ygo_ai::LoadYdkDeck(deck1) : ygo_ai::DeckData{};

    auto run_one = [&](uint32_t seed,
                       bool swapped,
                       const ygo_ai::DeckData* deck_a_ovr,
                       const ygo_ai::DeckData* deck_b_ovr,
                       int match_idx,
                       int game_idx,
                       int side_swaps_a,
                       int side_swaps_b) -> int {
        const bool is_identical_mirror = (deck0 == deck1) && (p0_kind == p1_kind) && (p0_model == p1_model) &&
                                         (!deck_a_ovr && !deck_b_ovr);
        ygo_ai::DuelConfig cfg;
        cfg.cdb_path = cdb_path;
        cfg.script_dir = "third_party/ygopro-scripts";
        cfg.deck0_path = swapped ? deck1 : deck0;
        cfg.deck1_path = swapped ? deck0 : deck1;
        const ygo_ai::DeckData* seat0_ovr = swapped ? deck_b_ovr : deck_a_ovr;
        const ygo_ai::DeckData* seat1_ovr = swapped ? deck_a_ovr : deck_b_ovr;
        if (seat0_ovr && !seat0_ovr->main.empty()) {
            cfg.use_deck0_override = true;
            cfg.deck0_override = *seat0_ovr;
        }
        if (seat1_ovr && !seat1_ovr->main.empty()) {
            cfg.use_deck1_override = true;
            cfg.deck1_override = *seat1_ovr;
        }
        // Perturb shuffle seed only for identical mirror self-play swap-seats to prevent 100% duplicate trajectories
        cfg.seed = (swapped && is_identical_mirror) ? (seed ^ 0x7F4A7C15U) : seed;
        cfg.record_actions = need_record;
        cfg.eval_belief = eval_belief;

        std::vector<PendingSample> match_samples;
        if (dataset_ofs.is_open()) {
            match_samples.reserve(160);
            cfg.on_decision = [&](const ygo_ai::DecisionContext& ctx, uint32_t chosen_idx) {
                if (ctx.legal_actions.empty()) {
                    return;
                }
                PendingSample ps;
                ps.player = ctx.player;
                ps.action_idx = chosen_idx;
                ps.tensor_json = tensor_encoder.Encode(ctx, ctx.belief).ToJson();
                match_samples.push_back(std::move(ps));
            };
        }

        const std::string& seat0_kind = swapped ? p1_kind : p0_kind;
        const std::string& seat1_kind = swapped ? p0_kind : p1_kind;
        const auto& seat0_model = swapped ? p1_model : p0_model;
        const auto& seat1_model = swapped ? p0_model : p1_model;
        const uint32_t swap_salt = swapped ? 0x9E3779B9U : 0U;

        auto p0 = CreateAgent(seat0_kind, ir_loaded ? &ir_db : nullptr, seed ^ 0xA5A5A5A5U ^ swap_salt, "p0", rollout_k, stdio_tensor, seat0_model, nn_temp, search_dets, search_budget, search_max_ms);
        auto p1 = CreateAgent(seat1_kind, ir_loaded ? &ir_db : nullptr, seed ^ 0x5A5A5A5AU ^ swap_salt, "p1", rollout_k, stdio_tensor, seat1_model, nn_temp, search_dets, search_budget, search_max_ms);

        ygo_ai::DuelRunner runner(cfg);
        const ygo_ai::DuelResult r = runner.RunMatch(*p0, *p1, ir_loaded ? &ir_db : nullptr);

        uint64_t game_loop_breaks_a = 0;
        uint64_t game_loop_breaks_b = 0;
        auto accumulate_agent_stats = [&](ygo_ai::IDecisionAgent* agent, bool is_agent_a) {
            uint64_t& lb_dst = is_agent_a ? game_loop_breaks_a : game_loop_breaks_b;
            if (auto* rs = dynamic_cast<ygo_ai::RolloutSearchAgent*>(agent)) {
                total_search_calls += rs->SearchCalls();
                total_rollouts += rs->RolloutsRun();
                total_search_ms += rs->TotalSearchMs();
            }
            if (auto* ns = dynamic_cast<ygo_ai::NeuralSearchAgent*>(agent)) {
                total_search_calls += ns->SearchCalls();
                total_leaf_evals += ns->LeafEvals();
                total_search_ms += ns->TotalSearchMs();
                total_loop_breaks += ns->LoopBreaks();
                lb_dst += ns->LoopBreaks();
            }
            if (auto* oa = dynamic_cast<ygo_ai::OnnxPolicyValueAgent*>(agent)) {
                total_inferences += oa->InferencesRun();
                total_infer_ms += oa->TotalInferMs();
                total_loop_breaks += oa->LoopBreaks();
                lb_dst += oa->LoopBreaks();
            }
        };
        accumulate_agent_stats(p0.get(), !swapped);
        accumulate_agent_stats(p1.get(), swapped);

        if (dataset_ofs.is_open() && (r.winner == 0 || r.winner == 1) && !match_samples.empty()) {
            const std::string match_key = std::to_string(seed) + ":" + (swapped ? "1" : "0") + ":" +
                                          p0_kind + ":" + p1_kind + ":" + deck0 + ":" + deck1;
            uint64_t match_id = 14695981039346656037ULL;
            for (unsigned char ch : match_key) {
                match_id ^= static_cast<uint64_t>(ch);
                match_id *= 1099511628211ULL;
            }
            const size_t total_steps = match_samples.size();
            for (size_t t = 0; t < total_steps; ++t) {
                const auto& s = match_samples[t];
                const double r_final = (static_cast<int>(s.player) == r.winner) ? 1.0 : -1.0;
                const double z = r_final * std::pow(gamma, static_cast<double>(total_steps - 1 - t));
                nlohmann::json row = {
                    {"match_id", match_id},
                    {"player", s.player},
                    {"step", t},
                    {"total_steps", total_steps},
                    {"z", std::round(z * 1000000.0) / 1000000.0},
                    {"action_idx", s.action_idx},
                    {"global", s.tensor_json["global"]},
                    {"entities", s.tensor_json["entities"]},
                    {"actions", s.tensor_json["actions"]},
                    {"history", s.tensor_json["history"]}
                };
                dataset_ofs << row.dump() << "\n";
            }
            ++dataset_matches_written;
            dataset_samples_written += static_cast<uint64_t>(total_steps);
        }

        int winner_agent = -1;
        ++total_games;
        if (r.winner == 0) {
            ++wins_seat[0];
            if (swapped) {
                ++agent_b_wins;
                winner_agent = 1;
            } else {
                ++agent_a_wins;
                winner_agent = 0;
            }
        } else if (r.winner == 1) {
            ++wins_seat[1];
            if (swapped) {
                ++agent_a_wins;
                winner_agent = 0;
            } else {
                ++agent_b_wins;
                winner_agent = 1;
            }
        } else {
            ++wins_seat[2];
        }

        game_records.push_back({
            {"match_idx", match_idx},
            {"game_idx", game_idx},
            {"seed", cfg.seed},
            {"first_agent", swapped ? 1 : 0},
            {"winner_agent", winner_agent},
            {"turns", r.turns},
            {"decisions", r.decisions},
            {"t1_finish", r.turns <= 1},
            {"t2_finish", r.turns <= 2},
            {"side_swaps_a", side_swaps_a},
            {"side_swaps_b", side_swaps_b},
            {"script_errors", r.script_errors},
            {"retry_count", r.retry_count},
            {"fog_of_war_violations", r.fog_of_war_violations},
            {"loop_breaks", game_loop_breaks_a + game_loop_breaks_b},
            {"loop_breaks_a", game_loop_breaks_a},
            {"loop_breaks_b", game_loop_breaks_b}
        });

        total_turns += r.turns;
        total_decisions += r.decisions;
        total_retries += r.retry_count;
        total_script_errors += r.script_errors;
        total_fow_violations += r.fog_of_war_violations;
        total_chain_windows += r.chain_windows;
        if (eval_belief) {
            belief_stats.Merge(r.belief_eval);
        }
        if (!r.last_retry_msg.empty()) {
            last_retry_msg = r.last_retry_msg;
        }
        if (!has_sample && r.has_sample_state) {
            sample_state = r.sample_state;
            has_sample = true;
            if (r.has_sample_context) {
                sample_context = r.sample_context;
                belief.Reset(0);
                belief.ObserveState(r.sample_state);
                for (const auto& evt : r.timing_events) {
                    belief.ObserveTimingWindow(evt);
                }
                sample_belief = belief.GetSnapshot();
                has_belief_sample = true;
            }
        }
        if (stdio_mode) {
            nlohmann::json end_msg = {
                {"protocol", "ygo_ai_v1"},
                {"type", "match_end"},
                {"result", {
                    {"winner", r.winner},
                    {"swapped", swapped},
                    {"turns", r.turns},
                    {"decisions", r.decisions},
                    {"retry_count", r.retry_count},
                    {"script_errors", r.script_errors},
                    {"fog_of_war_violations", r.fog_of_war_violations}
                }}
            };
            std::cout << end_msg.dump() << "\n" << std::flush;
        }
        return winner_agent;
    };

    const auto t0 = std::chrono::steady_clock::now();
    if (match_format == "bo1") {
        for (int m = 0; m < matches; ++m) {
            const uint32_t seed = base_seed + static_cast<uint32_t>(m);
            run_one(seed, false, nullptr, nullptr, m, 0, 0, 0);
            if (swap_seats) {
                run_one(seed, true, nullptr, nullptr, m, 1, 0, 0);
            }
        }
        agent_a_match_wins = agent_a_wins;
        agent_b_match_wins = agent_b_wins;
        match_draws = wins_seat[2];
    } else {
        int match_counter = 0;
        const int rps_loops = swap_seats ? 2 : 1;
        for (int m = 0; m < matches; ++m) {
            const uint32_t mseed = base_seed + static_cast<uint32_t>(m);
            for (int rf = 0; rf < rps_loops; ++rf) {
                int games_won_a = 0;
                int games_won_b = 0;
                bool a_wins_rps = (((mseed ^ 0x517CC1B7U) & 1U) == 0U);
                if (rf == 1) a_wins_rps = !a_wins_rps;
                bool a_first = a_wins_rps ? !p0_prefer_second : p1_prefer_second;
                ygo_ai::DeckData cur_a;
                ygo_ai::DeckData cur_b;
                for (int g = 0; g < 5 && games_won_a < 2 && games_won_b < 2; ++g) {
                    int swaps_a = 0;
                    int swaps_b = 0;
                    const ygo_ai::DeckData* ovr_a = nullptr;
                    const ygo_ai::DeckData* ovr_b = nullptr;
                    if (g >= 1 && enable_side) {
                        swaps_a = ygo_ai::ApplySideDeckSwap(base_deck_a, cur_a, a_first, cdb_path, ir_loaded ? &ir_db : nullptr);
                        swaps_b = ygo_ai::ApplySideDeckSwap(base_deck_b, cur_b, !a_first, cdb_path, ir_loaded ? &ir_db : nullptr);
                        if (!cur_a.main.empty()) ovr_a = &cur_a;
                        if (!cur_b.main.empty()) ovr_b = &cur_b;
                    }
                    const uint32_t game_seed = mseed ^ (0x9E3779B9U * static_cast<uint32_t>(g + 1));
                    const int w = run_one(game_seed, !a_first, ovr_a, ovr_b, match_counter, g, swaps_a, swaps_b);
                    if (w == 0) {
                        ++games_won_a;
                        // Loser (Agent B) chooses turn order for next game
                        a_first = p1_prefer_second;
                    } else if (w == 1) {
                        ++games_won_b;
                        // Loser (Agent A) chooses turn order for next game
                        a_first = !p0_prefer_second;
                    }
                }
                if (games_won_a >= 2 || games_won_a > games_won_b) {
                    ++agent_a_match_wins;
                } else if (games_won_b >= 2 || games_won_b > games_won_a) {
                    ++agent_b_match_wins;
                } else {
                    ++match_draws;
                }
                ++match_counter;
            }
        }
    }
    const auto t1 = std::chrono::steady_clock::now();
    const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();
    const int total_matches = agent_a_match_wins + agent_b_match_wins + match_draws;

    nlohmann::json out = {
        {"match_format", match_format},
        {"matches", matches},
        {"swap_seats", swap_seats},
        {"pairs", swap_seats ? matches : 0},
        {"total_games", total_games},
        {"p0_agent", p0_kind},
        {"p1_agent", p1_kind},
        {"deck0", deck0},
        {"deck1", deck1},
        {"wins_p0", wins_seat[0]},
        {"wins_p1", wins_seat[1]},
        {"draws_or_unresolved", wins_seat[2]},
        {"p0_first_turn_win_rate", total_games > 0 ? static_cast<double>(wins_seat[0]) / total_games : 0.0},
        {"agent_a_wins", agent_a_wins},
        {"agent_b_wins", agent_b_wins},
        {"agent_a_win_rate", total_games > 0 ? static_cast<double>(agent_a_wins) / total_games : 0.0},
        {"agent_b_win_rate", total_games > 0 ? static_cast<double>(agent_b_wins) / total_games : 0.0},
        {"agent_a_match_wins", agent_a_match_wins},
        {"agent_b_match_wins", agent_b_match_wins},
        {"match_draws", match_draws},
        {"agent_a_match_win_rate", total_matches > 0 ? static_cast<double>(agent_a_match_wins) / total_matches : 0.0},
        {"game_records", std::move(game_records)},
        {"avg_turns", total_games > 0 ? static_cast<double>(total_turns) / total_games : 0.0},
        {"avg_decisions", total_games > 0 ? static_cast<double>(total_decisions) / total_games : 0.0},
        {"elapsed_ms", elapsed_ms},
        {"retry_count", total_retries},
        {"last_retry_msg", last_retry_msg},
        {"script_errors", total_script_errors},
        {"fog_of_war_violations", total_fow_violations},
        {"chain_windows", total_chain_windows},
        {"ir_loaded", ir_loaded},
        {"ir_count", ir_db.Size()},
        {"ir_load_ms", ir_load_ms}
    };

    if (need_record) {
        out["rollout_k"] = rollout_k;
        out["search_dets"] = search_dets;
        out["search_calls"] = total_search_calls;
        out["rollouts_run"] = total_rollouts;
        out["leaf_evals"] = total_leaf_evals;
        out["total_search_ms"] = total_search_ms;
    }

    if (need_p0_onnx || need_p1_onnx) {
        out["nn_temp"] = nn_temp;
        out["inferences_run"] = total_inferences;
        out["total_infer_ms"] = total_infer_ms;
        out["avg_infer_ms"] = total_inferences > 0 ? total_infer_ms / static_cast<double>(total_inferences) : 0.0;
        out["loop_breaks"] = total_loop_breaks;
    }

    if (eval_belief) {
        nlohmann::json per_tag = nlohmann::json::object();
        for (const auto& kv : belief_stats.tag_samples) {
            per_tag[kv.first] = belief_stats.tag_brier_sum[kv.first] / kv.second;
        }
        out["belief_samples"] = belief_stats.samples;
        out["brier_score"] = belief_stats.samples > 0
                                 ? belief_stats.brier_sum / static_cast<double>(belief_stats.samples)
                                 : 0.0;
        out["brier_by_tag"] = std::move(per_tag);
    }

    if (!dump_dataset_path.empty()) {
        dataset_ofs.flush();
        out["dataset_path"] = dump_dataset_path;
        out["dataset_gamma"] = gamma;
        out["dataset_matches_written"] = dataset_matches_written;
        out["dataset_samples_written"] = dataset_samples_written;
        out["dataset_append"] = append_dataset;
    }

    if (dump_encoded_state && has_belief_sample) {
        ygo_ai::SemanticEncoder encoder(ir_loaded ? &ir_db : nullptr);
        out["encoded_state"] = encoder.EncodeDecisionContext(sample_context, &sample_belief);
    } else if (dump_state && has_sample) {
        out["sample_state"] = ygo_ai::ToJson(sample_state);
    }

    if (stdio_mode) {
        std::cerr << out.dump(2) << "\n";
    } else {
        std::cout << out.dump(2) << "\n";
    }
    return (total_fow_violations == 0) ? 0 : 1;
}
