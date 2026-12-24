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
    uint32_t search_dets) {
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
        ncfg.max_candidates = 4;
        ncfg.lookahead_steps = 2;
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
        }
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
    int total_games = 0;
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

    auto run_one = [&](uint32_t seed, bool swapped) {
        const bool is_identical_mirror = (deck0 == deck1) && (p0_kind == p1_kind) && (p0_model == p1_model);
        ygo_ai::DuelConfig cfg;
        cfg.cdb_path = "assets/cards.cdb";
        cfg.script_dir = "third_party/ygopro-scripts";
        cfg.deck0_path = swapped ? deck1 : deck0;
        cfg.deck1_path = swapped ? deck0 : deck1;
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

        auto p0 = CreateAgent(seat0_kind, ir_loaded ? &ir_db : nullptr, seed ^ 0xA5A5A5A5U ^ swap_salt, "p0", rollout_k, stdio_tensor, seat0_model, nn_temp, search_dets);
        auto p1 = CreateAgent(seat1_kind, ir_loaded ? &ir_db : nullptr, seed ^ 0x5A5A5A5AU ^ swap_salt, "p1", rollout_k, stdio_tensor, seat1_model, nn_temp, search_dets);

        ygo_ai::DuelRunner runner(cfg);
        const ygo_ai::DuelResult r = runner.RunMatch(*p0, *p1, ir_loaded ? &ir_db : nullptr);

        auto accumulate_agent_stats = [&](ygo_ai::IDecisionAgent* agent) {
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
            }
            if (auto* oa = dynamic_cast<ygo_ai::OnnxPolicyValueAgent*>(agent)) {
                total_inferences += oa->InferencesRun();
                total_infer_ms += oa->TotalInferMs();
                total_loop_breaks += oa->LoopBreaks();
            }
        };
        accumulate_agent_stats(p0.get());
        accumulate_agent_stats(p1.get());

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
                    {"actions", s.tensor_json["actions"]}
                };
                dataset_ofs << row.dump() << "\n";
            }
            ++dataset_matches_written;
            dataset_samples_written += static_cast<uint64_t>(total_steps);
        }

        if (auto* rs = dynamic_cast<ygo_ai::RolloutSearchAgent*>(p0.get())) {
            total_search_calls += rs->SearchCalls();
            total_rollouts += rs->RolloutsRun();
            total_search_ms += rs->TotalSearchMs();
        }
        if (auto* rs = dynamic_cast<ygo_ai::RolloutSearchAgent*>(p1.get())) {
            total_search_calls += rs->SearchCalls();
            total_rollouts += rs->RolloutsRun();
            total_search_ms += rs->TotalSearchMs();
        }

        ++total_games;
        if (r.winner == 0) {
            ++wins_seat[0];
            if (swapped) ++agent_b_wins;
            else ++agent_a_wins;
        } else if (r.winner == 1) {
            ++wins_seat[1];
            if (swapped) ++agent_a_wins;
            else ++agent_b_wins;
        } else {
            ++wins_seat[2];
        }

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
    };

    const auto t0 = std::chrono::steady_clock::now();
    for (int m = 0; m < matches; ++m) {
        const uint32_t seed = base_seed + static_cast<uint32_t>(m);
        run_one(seed, false);
        if (swap_seats) {
            run_one(seed, true);
        }
    }
    const auto t1 = std::chrono::steady_clock::now();
    const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();

    nlohmann::json out = {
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
