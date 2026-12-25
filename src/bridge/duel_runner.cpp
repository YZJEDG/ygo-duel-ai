#include "bridge/duel_runner.h"
#include "belief/belief_engine.h"
#include "bridge/random_agent.h"
#include "ir/card_ir.h"

#include "card.h"
#include "card_data.h"
#include "common.h"
#include "duel.h"
#include "field.h"
#include "ocgapi.h"
#include <sqlite3.h>

#include <algorithm>
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>
#include <stack>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace ygo_ai {

namespace {

struct CoreEnv {
    std::unordered_map<uint32_t, card_data> cards;
    std::unordered_map<std::string, DeckData> deck_cache;
    std::unordered_map<std::string, std::vector<uint8_t>> script_cache;
    std::string script_dir;
    std::string extra_script_dir;
    uint32_t script_errors = 0;
    std::string loaded_cdb;
};

CoreEnv g_env;

uint32_t CardReaderCallback(uint32_t code, card_data* data) {
    if (!data) {
        return 0;
    }
    auto it = g_env.cards.find(code);
    if (it == g_env.cards.end()) {
        data->clear();
        return 0;
    }
    *data = it->second;
    return 0;
}

uint8_t* ScriptReaderCallback(const char* script_name, int* len) {
    if (!script_name || !len) {
        return nullptr;
    }
    std::string rel(script_name);
    if (rel.rfind("./script/", 0) == 0) {
        rel = rel.substr(9);
    } else if (rel.rfind("script/", 0) == 0) {
        rel = rel.substr(7);
    } else if (rel.rfind("./", 0) == 0) {
        rel = rel.substr(2);
    }
    auto it = g_env.script_cache.find(rel);
    if (it != g_env.script_cache.end()) {
        if (it->second.empty()) {
            *len = 0;
            return nullptr;
        }
        *len = static_cast<int>(it->second.size());
        return it->second.data();
    }
    auto try_read = [&](const std::string& base_dir, std::vector<uint8_t>& out_buf) -> bool {
        if (base_dir.empty()) {
            return false;
        }
        const std::string full_path = base_dir + "/" + rel;
        std::ifstream ifs(full_path, std::ios::binary | std::ios::ate);
        if (!ifs.is_open()) {
            return false;
        }
        const auto size = ifs.tellg();
        if (size <= 0) {
            return false;
        }
        out_buf.resize(static_cast<size_t>(size));
        ifs.seekg(0, std::ios::beg);
        ifs.read(reinterpret_cast<char*>(out_buf.data()), size);
        return true;
    };
    std::vector<uint8_t> buf;
    if (!try_read(g_env.extra_script_dir, buf) && !try_read(g_env.script_dir, buf)) {
        g_env.script_cache.emplace(rel, std::vector<uint8_t>{});
        *len = 0;
        return nullptr;
    }
    auto [ins_it, _] = g_env.script_cache.emplace(rel, std::move(buf));
    *len = static_cast<int>(ins_it->second.size());
    return ins_it->second.data();
}

uint32_t MessageHandlerCallback(intptr_t pduel, uint32_t msg_type) {
    (void)msg_type;
    char msg_buf[1024]{};
    get_log_message(pduel, msg_buf);
    ++g_env.script_errors;
    std::cerr << "[ocgcore error] " << msg_buf << "\n";
    return 0;
}

bool EnsureEnvLoaded(const std::string& cdb_path, const std::string& script_dir, const std::string& extra_script_dir = "") {
    if (g_env.script_dir != script_dir || g_env.extra_script_dir != extra_script_dir) {
        g_env.script_cache.clear();
        g_env.script_dir = script_dir;
        g_env.extra_script_dir = extra_script_dir;
    }
    if (g_env.loaded_cdb == cdb_path && !g_env.cards.empty()) {
        return true;
    }
    sqlite3* db = nullptr;
    if (sqlite3_open_v2(cdb_path.c_str(), &db, SQLITE_OPEN_READONLY, nullptr) != SQLITE_OK) {
        if (db) {
            sqlite3_close(db);
        }
        return false;
    }
    g_env.cards.clear();
    const char* sql = "SELECT id, ot, alias, setcode, type, atk, def, level, race, attribute FROM datas;";
    sqlite3_stmt* stmt = nullptr;
    if (sqlite3_prepare_v2(db, sql, -1, &stmt, nullptr) == SQLITE_OK) {
        while (sqlite3_step(stmt) == SQLITE_ROW) {
            card_data cd;
            cd.code = static_cast<uint32_t>(sqlite3_column_int64(stmt, 0));
            cd.alias = static_cast<uint32_t>(sqlite3_column_int64(stmt, 2));
            const uint64_t setcode_u64 = static_cast<uint64_t>(sqlite3_column_int64(stmt, 3));
            write_setcode(cd.setcode, setcode_u64);
            cd.type = static_cast<uint32_t>(sqlite3_column_int64(stmt, 4));
            cd.attack = sqlite3_column_int(stmt, 5);
            cd.defense = sqlite3_column_int(stmt, 6);
            const uint32_t raw_level = static_cast<uint32_t>(sqlite3_column_int64(stmt, 7));
            cd.level = raw_level & 0xffU;
            cd.lscale = (raw_level >> 24) & 0xffU;
            cd.rscale = (raw_level >> 16) & 0xffU;
            cd.race = static_cast<uint32_t>(sqlite3_column_int64(stmt, 8));
            cd.attribute = static_cast<uint32_t>(sqlite3_column_int64(stmt, 9));
            if (cd.type & TYPE_LINK) {
                cd.link_marker = static_cast<uint32_t>(cd.defense);
                cd.defense = 0;
            }
            g_env.cards[cd.code] = cd;
        }
        sqlite3_finalize(stmt);
    }
    sqlite3_close(db);
    g_env.loaded_cdb = cdb_path;
    return !g_env.cards.empty();
}

const DeckData& LoadYdkCached(const std::string& path) {
    auto it = g_env.deck_cache.find(path);
    if (it != g_env.deck_cache.end()) {
        return it->second;
    }
    DeckData d;
    std::ifstream ifs(path);
    if (ifs.is_open()) {
        std::string line;
        int section = 0;
        while (std::getline(ifs, line)) {
            if (!line.empty() && line.back() == '\r') {
                line.pop_back();
            }
            if (line.empty()) continue;
            if (line == "#main") { section = 1; continue; }
            if (line == "#extra") { section = 2; continue; }
            if (line == "!side") { section = 3; continue; }
            if (line[0] == '#') continue;
            uint32_t code = 0;
            try {
                code = static_cast<uint32_t>(std::stoul(line));
            } catch (...) {
                continue;
            }
            if (section == 1) d.main.push_back(code);
            else if (section == 2) d.extra.push_back(code);
            else if (section == 3 && d.side.size() < 15) d.side.push_back(code);
        }
    }
    return g_env.deck_cache.emplace(path, std::move(d)).first->second;
}

int ScoreSideCardForTurn(uint32_t code, bool going_first, bool is_extra, const CardIRDatabase* ir_db) {
    if (is_extra) {
        // Keep extra-deck swaps conservative unless IR strongly differentiates
        return 0;
    }
    const auto it = g_env.cards.find(code);
    const uint32_t ctype = (it != g_env.cards.end()) ? it->second.type : 0;
    const CardIR* ir = ir_db ? ir_db->Find(code) : nullptr;
    const bool is_trap = (ctype & TYPE_TRAP) != 0;
    const bool is_counter_trap = is_trap && ((ctype & TYPE_COUNTER) != 0);
    const bool is_quick_spell = ((ctype & TYPE_SPELL) != 0) && ((ctype & TYPE_QUICKPLAY) != 0);
    const bool is_normal_spell = ((ctype & TYPE_SPELL) != 0) && ((ctype & TYPE_NORMAL) != 0);
    const bool is_handtrap = ir && ir->is_handtrap;
    const bool has_negate = ir && (ir->HasCategory("NEGATE") || ir->HasCategory("DISABLE") ||
                                   ir->HasOpAction("NEGATE") || ir->HasOpAction("NEGATE_EFFECT"));
    const bool has_board_break = ir && (ir->HasCategory("DESTROY") || ir->HasCategory("REMOVE") ||
                                        ir->HasCategory("TOHAND") || ir->HasCategory("TODECK") ||
                                        ir->HasOpAction("DESTROY") || ir->HasOpAction("REMOVE"));
    const bool has_search = ir && (ir->HasCategory("SEARCH") || ir->HasCategory("DRAW") ||
                                   ir->HasOpAction("SEARCH") || ir->HasOpAction("DRAW"));

    if (going_first) {
        int s = 0;
        if (is_counter_trap) s += 5;
        else if (is_trap) s += 4;
        if (has_negate) s += 3;
        if (is_quick_spell && (has_negate || has_board_break)) s += 2;
        if (has_search) s += 1;
        if (is_handtrap && !is_trap) s += 1;
        if (is_normal_spell && has_board_break && !has_search) s -= 2;
        return s;
    }
    int s = 0;
    if (is_handtrap) s += 5;
    if (is_normal_spell && has_board_break) s += 4;
    if (is_quick_spell && has_board_break) s += 3;
    if (has_negate && !is_trap) s += 2;
    if (has_search) s += 1;
    if (is_trap && !is_handtrap) s -= 3;
    return s;
}

class BufReader {
public:
    BufReader(const uint8_t* data, int32_t len)
        : data_(data), len_(len), pos_(0) {}

    bool Has(int32_t n) const { return pos_ + n <= len_; }
    int32_t Remaining() const { return len_ - pos_; }

    uint8_t ReadU8() {
        if (!Has(1)) return 0;
        return data_[pos_++];
    }
    uint16_t ReadU16() {
        uint16_t v = 0;
        if (Has(2)) {
            std::memcpy(&v, data_ + pos_, 2);
            pos_ += 2;
        }
        return v;
    }
    uint32_t ReadU32() {
        uint32_t v = 0;
        if (Has(4)) {
            std::memcpy(&v, data_ + pos_, 4);
            pos_ += 4;
        }
        return v;
    }
    void Skip(int32_t n) {
        pos_ = std::min(len_, pos_ + n);
    }

private:
    const uint8_t* data_;
    int32_t len_;
    int32_t pos_;
};

uint32_t CheckFogOfWar(const FullDuelState& state) {
    uint32_t violations = 0;
    if (!std::is_sorted(state.my_deck_multiset.begin(), state.my_deck_multiset.end())) {
        ++violations;
    }
    for (const auto& c : state.field_cards) {
        if (c.controller == state.perspective_player) {
            continue;
        }
        if (c.location == LOCATION_HAND && !c.is_masked && !(c.position & POS_FACEUP)) {
            ++violations;
        }
        if ((c.location == LOCATION_MZONE || c.location == LOCATION_SZONE ||
             c.location == LOCATION_REMOVED || c.location == LOCATION_EXTRA) &&
            (c.position & POS_FACEDOWN) && (!c.is_masked || c.code != 0)) {
            ++violations;
        }
    }
    return violations;
}

void SkipInfoLoc(BufReader& r) {
    r.Skip(4);
}

bool SelectSumDFS(const std::vector<std::pair<int32_t, int32_t>>& params,
                  size_t idx,
                  int32_t acc,
                  int32_t min_cnt,
                  int32_t max_cnt,
                  std::vector<uint8_t>& chosen) {
    if (acc == 0 && static_cast<int32_t>(chosen.size()) >= min_cnt) {
        return true;
    }
    if (idx >= params.size() || acc < 0 || static_cast<int32_t>(chosen.size()) >= max_cnt) {
        return false;
    }
    if (SelectSumDFS(params, idx + 1, acc, min_cnt, max_cnt, chosen)) {
        return true;
    }
    const int32_t o1 = params[idx].first;
    const int32_t o2 = params[idx].second;
    if (o1 > 0 && o1 <= acc) {
        chosen.push_back(static_cast<uint8_t>(idx));
        if (SelectSumDFS(params, idx + 1, acc - o1, min_cnt, max_cnt, chosen)) {
            return true;
        }
        chosen.pop_back();
    }
    if (o2 > 0 && o2 != o1 && o2 <= acc) {
        chosen.push_back(static_cast<uint8_t>(idx));
        if (SelectSumDFS(params, idx + 1, acc - o2, min_cnt, max_cnt, chosen)) {
            return true;
        }
        chosen.pop_back();
    }
    return false;
}

void DeterminizeHiddenState(
    intptr_t pduel,
    uint8_t perspective_player,
    uint32_t det_seed,
    uint32_t forced_opp_handtrap_code = 0) {
    if (pduel == 0 || perspective_player > 1) {
        return;
    }
    auto* pd = reinterpret_cast<duel*>(pduel);
    field* gf = pd->game_field;
    if (!gf) {
        return;
    }
    std::mt19937 rng(det_seed);

    // 1. Fair-view iron rule: ALWAYS shuffle self main deck so search never peeks own top deck
    auto& my_main = gf->player[perspective_player].list_main;
    std::shuffle(my_main.begin(), my_main.end(), rng);
    for (size_t i = 0; i < my_main.size(); ++i) {
        if (my_main[i]) {
            my_main[i]->current.sequence = static_cast<uint8_t>(i);
        }
    }

    // 2. Shuffle opponent's hidden hand cards + opponent's main deck together
    const uint8_t opp = static_cast<uint8_t>(1 - perspective_player);
    auto& opp_hand = gf->player[opp].list_hand;
    auto& opp_main = gf->player[opp].list_main;

    std::vector<size_t> hidden_hand_slots;
    std::vector<card*> pool;
    for (size_t i = 0; i < opp_hand.size(); ++i) {
        card* c = opp_hand[i];
        if (c && !c->is_position(POS_FACEUP)) {
            hidden_hand_slots.push_back(i);
            pool.push_back(c);
        }
    }
    const size_t hidden_hand_cnt = hidden_hand_slots.size();
    for (card* c : opp_main) {
        pool.push_back(c);
    }
    if (pool.size() > 1) {
        std::shuffle(pool.begin(), pool.end(), rng);
        // Fair counterfactual handtrap injection: search the ENTIRE shuffled pool (hidden hand + deck)
        // so it behaves purely as conditional posterior sampling and NEVER peeks opponent's true hand.
        if (forced_opp_handtrap_code != 0 && hidden_hand_cnt > 0) {
            for (size_t i = 0; i < pool.size(); ++i) {
                if (pool[i] && pool[i]->data.code == forced_opp_handtrap_code) {
                    if (i != 0) {
                        std::swap(pool[0], pool[i]);
                    }
                    break;
                }
            }
        }
        for (size_t k = 0; k < hidden_hand_cnt; ++k) {
            card* c = pool[k];
            const size_t slot = hidden_hand_slots[k];
            opp_hand[slot] = c;
            if (c) {
                c->current.location = LOCATION_HAND;
                c->current.sequence = static_cast<uint8_t>(slot);
            }
        }
        for (size_t k = 0; k < opp_main.size(); ++k) {
            card* c = pool[hidden_hand_cnt + k];
            opp_main[k] = c;
            if (c) {
                c->current.location = LOCATION_DECK;
                c->current.sequence = static_cast<uint8_t>(k);
            }
        }
    }
}

// Side-channel evaluator ONLY (never fed back into BeliefEngine or agents)
void EvaluateBeliefSideChannel(intptr_t pduel,
                               const BeliefSnapshot& snap,
                               const CardIRDatabase* ir_db,
                               BeliefEvalStats& stats) {
    if (pduel == 0 || snap.perspective_player > 1) {
        return;
    }
    auto* pd = reinterpret_cast<duel*>(pduel);
    field* gf = pd->game_field;
    if (!gf) {
        return;
    }
    const uint8_t opp = static_cast<uint8_t>(1 - snap.perspective_player);
    std::unordered_set<std::string> true_tags;
    for (card* c : gf->player[opp].list_hand) {
        if (!c) continue;
        const std::string tag = BeliefEngine::ClassifyHandtrapTag(c->data.code, ir_db);
        if (!tag.empty()) {
            true_tags.insert(tag);
        }
    }
    for (const auto& hb : snap.handtrap_beliefs) {
        const double y = true_tags.count(hb.archetype_tag) ? 1.0 : 0.0;
        const double diff = hb.probability - y;
        const double b = diff * diff;
        stats.brier_sum += b;
        stats.samples += 1;
        stats.tag_brier_sum[hb.archetype_tag] += b;
        stats.tag_samples[hb.archetype_tag] += 1;
    }
}

inline uint64_t SplitMix64(uint64_t& x) {
    uint64_t z = (x += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

intptr_t CreateAndStartDuel(
    const DuelConfig& cfg,
    std::vector<uint32_t>* out_main0 = nullptr,
    std::vector<uint32_t>* out_main1 = nullptr,
    std::vector<uint32_t>* out_extra0 = nullptr,
    std::vector<uint32_t>* out_extra1 = nullptr) {
    if (!EnsureEnvLoaded(cfg.cdb_path, cfg.script_dir, cfg.extra_script_dir)) {
        return 0;
    }
    set_card_reader(CardReaderCallback);
    set_script_reader(ScriptReaderCallback);
    set_message_handler(MessageHandlerCallback);

    const DeckData& d0 = cfg.use_deck0_override ? cfg.deck0_override : LoadYdkCached(cfg.deck0_path);
    const DeckData& d1 = cfg.use_deck1_override ? cfg.deck1_override : LoadYdkCached(cfg.deck1_path);
    if (d0.main.empty() || d1.main.empty()) {
        return 0;
    }

    // Expand 64-bit seed into full SEED_COUNT (8 x 32-bit = 256-bit) sequence for create_duel_v2.
    uint64_t sm_state = cfg.seed;
    uint32_t seed_seq[SEED_COUNT]{};
    for (int i = 0; i < SEED_COUNT; i += 2) {
        const uint64_t w = SplitMix64(sm_state);
        seed_seq[i] = static_cast<uint32_t>(w & 0xFFFFFFFFULL);
        if (i + 1 < SEED_COUNT) {
            seed_seq[i + 1] = static_cast<uint32_t>((w >> 32) & 0xFFFFFFFFULL);
        }
    }
    intptr_t pd = create_duel_v2(seed_seq);
    if (pd == 0) {
        return 0;
    }
    set_player_info(pd, 0, cfg.start_lp, cfg.start_hand, cfg.draw_count);
    set_player_info(pd, 1, cfg.start_lp, cfg.start_hand, cfg.draw_count);

    std::vector<uint32_t> main0 = d0.main;
    std::vector<uint32_t> main1 = d1.main;
    if (cfg.shuffle_decks_on_start) {
        // ygopro-core start_duel() draws immediately without shuffling; shuffle copies deterministically here.
        std::mt19937_64 deck_rng(SplitMix64(sm_state));
        std::shuffle(main0.begin(), main0.end(), deck_rng);
        std::shuffle(main1.begin(), main1.end(), deck_rng);
    }
    if (out_main0) *out_main0 = main0;
    if (out_main1) *out_main1 = main1;
    if (out_extra0) *out_extra0 = d0.extra;
    if (out_extra1) *out_extra1 = d1.extra;

    for (auto it = main0.rbegin(); it != main0.rend(); ++it) {
        new_card(pd, *it, 0, 0, LOCATION_DECK, 0, POS_FACEDOWN_DEFENSE);
    }
    for (auto it = d0.extra.rbegin(); it != d0.extra.rend(); ++it) {
        new_card(pd, *it, 0, 0, LOCATION_EXTRA, 0, POS_FACEDOWN_DEFENSE);
    }
    for (auto it = main1.rbegin(); it != main1.rend(); ++it) {
        new_card(pd, *it, 1, 1, LOCATION_DECK, 0, POS_FACEDOWN_DEFENSE);
    }
    for (auto it = d1.extra.rbegin(); it != d1.extra.rend(); ++it) {
        new_card(pd, *it, 1, 1, LOCATION_EXTRA, 0, POS_FACEDOWN_DEFENSE);
    }
    // Strictly forbid DUEL_PSEUDO_SHUFFLE (0x10) on start_duel so all duels use true RNG shuffling.
    const uint32_t safe_duel_opt = cfg.duel_opt & ~static_cast<uint32_t>(DUEL_PSEUDO_SHUFFLE);
    start_duel(pd, safe_duel_opt);
    return pd;
}

DuelResult DriveDuelLoop(
    intptr_t pduel,
    const DuelConfig& cfg,
    IDecisionAgent& p0,
    IDecisionAgent& p1,
    const CardIRDatabase* ir_db,
    const std::vector<RecordedAction>* replay_prefix,
    bool do_determinize,
    uint8_t det_perspective,
    uint32_t det_seed,
    uint32_t forced_first_action_index,
    bool has_forced_action,
    bool stop_after_prefix,
    uint32_t stop_after_post_prefix_steps = 0,
    uint32_t quiescent_extra_steps = 0,
    uint32_t forced_opp_handtrap_code = 0,
    const ReplayDecisionCallback* replay_cb = nullptr) {
    DuelResult result;
    const uint32_t err_before = g_env.script_errors;

    BeliefEngine belief_p0(0, ir_db);
    BeliefEngine belief_p1(1, ir_db);
    if (!cfg.fast_rollout_mode) {
        const DeckData& d0 = cfg.use_deck0_override ? cfg.deck0_override : LoadYdkCached(cfg.deck0_path);
        const DeckData& d1 = cfg.use_deck1_override ? cfg.deck1_override : LoadYdkCached(cfg.deck1_path);
        belief_p0.LoadOpponentPriorDeck(d1.main);
        belief_p1.LoadOpponentPriorDeck(d0.main);
    }

    std::vector<uint8_t> msg_buf(0x20000);
    bool ended = false;
    std::string last_msg_name;
    std::string last_diag;
    uint32_t turn_summon_count = 0;
    uint16_t cur_phase = 0;
    uint8_t cur_chain_depth = 0;
    uint32_t pending_select_hint[2] = {0, 0};
    std::vector<uint32_t> used_hopt_codes[2];
    auto record_used_hopt = [&](uint8_t ctrl, uint32_t code) {
        const uint8_t p = static_cast<uint8_t>(ctrl & 1U);
        const uint32_t clean = code & 0x7FFFFFFFU;
        if (clean == 0) {
            return;
        }
        auto& vec = used_hopt_codes[p];
        if (std::find(vec.begin(), vec.end(), clean) == vec.end()) {
            vec.push_back(clean);
        }
    };
    auto is_select_intent_type = [](DecisionType t) -> bool {
        return t == DecisionType::SelectCard ||
               t == DecisionType::SelectUnselectCard ||
               t == DecisionType::SelectTribute ||
               t == DecisionType::SelectSum ||
               t == DecisionType::SelectEffectYN ||
               t == DecisionType::SelectOption ||
               t == DecisionType::SelectYesNo ||
               t == DecisionType::SortCard ||
               t == DecisionType::SelectCounter;
    };
    std::vector<uint8_t> chain_actors;
    std::vector<PublicHistoryEvent> public_history;
    public_history.reserve(64);
    auto push_history = [&](uint8_t actor, uint8_t event_kind, uint32_t card_code, uint8_t chain_depth) {
        PublicHistoryEvent ev;
        ev.actor = actor;
        ev.turn = result.turns;
        ev.phase = cur_phase;
        ev.event_kind = event_kind;
        // Strict FoW guard: set/facedown events MUST NEVER carry card_code
        ev.card_code = (event_kind == 4) ? 0U : card_code;
        ev.chain_depth = chain_depth;
        if (public_history.size() >= 64) {
            public_history.erase(public_history.begin());
        }
        public_history.push_back(ev);
    };
    bool last_was_summon = false;
    bool pending_opp_check = false;
    uint8_t pending_actor = 0;
    uint32_t pending_action_code = 0;
    size_t replay_idx = 0;
    uint32_t post_prefix_steps = 0;
    bool forced_pending = has_forced_action;
    bool determinized_done = false;
    const size_t prefix_len = replay_prefix ? replay_prefix->size() : 0;

    while (!ended && result.turns <= cfg.max_turns && result.decisions <= cfg.max_decisions) {
        const uint32_t res = process(pduel);
        const int32_t len = static_cast<int32_t>(res & PROCESSOR_BUFFER_LEN);
        if (len <= 0) {
            if (res & PROCESSOR_END) {
                break;
            }
            continue;
        }
        const int32_t got = get_message(pduel, msg_buf.data());
        BufReader r(msg_buf.data(), got);

        while (r.Remaining() > 0 && !ended) {
            const uint8_t msg = r.ReadU8();
            auto submit_decision = [&](DecisionContext& ctx, const std::string& diag) {
                const bool in_replay = (replay_prefix != nullptr && replay_idx < prefix_len);
                if (in_replay) {
                    const size_t cur_step = replay_idx;
                    const RecordedAction& rec = (*replay_prefix)[replay_idx++];
                    if (replay_cb && *replay_cb) {
                        ctx.state = ExportFullState(pduel, ctx.player);
                        ctx.state.used_hopt_codes[0] = used_hopt_codes[0];
                        ctx.state.used_hopt_codes[1] = used_hopt_codes[1];
                        if (is_select_intent_type(ctx.type)) {
                            const uint8_t sp = static_cast<uint8_t>(ctx.player & 1U);
                            if (ctx.hint_msg == 0 && pending_select_hint[sp] != 0) {
                                ctx.hint_msg = pending_select_hint[sp];
                            }
                            pending_select_hint[sp] = 0;
                        }
                        ctx.turn_summon_count = turn_summon_count;
                        ctx.public_history = &public_history;
                        if (!cfg.fast_rollout_mode) {
                            result.fog_of_war_violations += CheckFogOfWar(ctx.state);
                            BeliefEngine& my_belief = (ctx.player == 0) ? belief_p0 : belief_p1;
                            my_belief.ObserveState(ctx.state);
                            BeliefSnapshot snap = my_belief.GetSnapshot();
                            ctx.belief = &snap;
                            (*replay_cb)(cur_step, ctx, rec);
                            ctx.belief = nullptr;
                        } else {
                            (*replay_cb)(cur_step, ctx, rec);
                        }
                    }
                    if (rec.is_bytes) {
                        uint8_t resp_buf[512]{};
                        const size_t n = std::min(rec.responseb.size(), sizeof(resp_buf));
                        if (n > 0) std::memcpy(resp_buf, rec.responseb.data(), n);
                        set_responseb(pduel, resp_buf);
                    } else {
                        set_responsei(pduel, rec.responsei);
                    }
                    ++result.decisions;
                    if (stop_after_prefix && replay_idx >= prefix_len) {
                        result.sample_state = ExportFullState(pduel, det_perspective);
                        result.has_sample_state = true;
                        ended = true;
                    }
                    return;
                }
                if (replay_cb && *replay_cb) {
                    // Raw replay exhausted without MSG_WIN: stop cleanly instead of inventing moves.
                    result.replay_stopped_step = static_cast<int32_t>(replay_idx);
                    ended = true;
                    return;
                }

                if (do_determinize && !determinized_done) {
                    DeterminizeHiddenState(pduel, det_perspective, det_seed, forced_opp_handtrap_code);
                    determinized_done = true;
                }

                ctx.state = ExportFullState(pduel, ctx.player);
                ctx.state.used_hopt_codes[0] = used_hopt_codes[0];
                ctx.state.used_hopt_codes[1] = used_hopt_codes[1];
                if (is_select_intent_type(ctx.type)) {
                    const uint8_t sp = static_cast<uint8_t>(ctx.player & 1U);
                    if (ctx.hint_msg == 0 && pending_select_hint[sp] != 0) {
                        ctx.hint_msg = pending_select_hint[sp];
                    }
                    pending_select_hint[sp] = 0;
                }
                ctx.turn_summon_count = turn_summon_count;
                ctx.public_history = &public_history;
                if (!cfg.fast_rollout_mode) {
                    result.fog_of_war_violations += CheckFogOfWar(ctx.state);
                }

                BeliefSnapshot snap;
                if (!cfg.fast_rollout_mode) {
                    BeliefEngine& my_belief = (ctx.player == 0) ? belief_p0 : belief_p1;
                    my_belief.ObserveState(ctx.state);
                    snap = my_belief.GetSnapshot();
                    ctx.belief = &snap;

                    if (cfg.eval_belief) {
                        EvaluateBeliefSideChannel(pduel, snap, ir_db, result.belief_eval);
                    }

                    if (pending_opp_check && ctx.type != DecisionType::SelectChain) {
                        BeliefEngine& actor_belief = (pending_actor == 0) ? belief_p0 : belief_p1;
                        actor_belief.ObserveNoResponseOpportunity(pending_action_code);
                        pending_opp_check = false;
                    }

                    if (!result.has_sample_state && result.decisions == 2) {
                        result.sample_state = ctx.state;
                        result.has_sample_state = true;
                        result.sample_history = public_history;
                        result.sample_context = ctx;
                        result.sample_context.belief = nullptr;
                        result.sample_context.public_history = nullptr; // avoid dangling self-pointer on move/return
                        result.has_sample_context = true;
                    }
                }

                uint32_t idx = 0;
                if (!ctx.legal_actions.empty()) {
                    if (forced_pending) {
                        idx = std::min<uint32_t>(
                            forced_first_action_index,
                            static_cast<uint32_t>(ctx.legal_actions.size() - 1));
                        forced_pending = false;
                    } else {
                        IDecisionAgent& agent = (ctx.player == 0) ? p0 : p1;
                        if (cfg.record_actions) {
                            agent.BindReplayContext(&cfg, &result.recorded_actions);
                        }
                        idx = agent.ChooseActionIndex(ctx);
                        if (idx >= ctx.legal_actions.size()) {
                            idx = 0;
                        }
                        if (!cfg.fast_rollout_mode && cfg.on_decision) {
                            cfg.on_decision(ctx, idx);
                        }
                    }

                    const LegalAction& act = ctx.legal_actions[idx];
                    if (ctx.type == DecisionType::SelectChain && !cfg.fast_rollout_mode) {
                        TimingWindowEvent evt;
                        evt.turn_count = ctx.state.turn_count;
                        evt.phase = ctx.state.phase;
                        evt.window_player = ctx.player;
                        evt.had_optional_chain = ctx.cancelable;
                        evt.player_activated = (act.category != "cancel");
                        evt.last_chain_code = ctx.state.current_chain.empty()
                                                  ? 0
                                                  : ctx.state.current_chain.back().code;
                        evt.turn_summon_count = turn_summon_count;
                        evt.is_summon_window = last_was_summon;
                        last_was_summon = false;
                        result.timing_events.push_back(evt);
                        belief_p0.ObserveTimingWindow(evt);
                        belief_p1.ObserveTimingWindow(evt);
                        if (pending_opp_check && ctx.player != pending_actor) {
                            pending_opp_check = false;
                        }
                    } else if (!cfg.fast_rollout_mode &&
                               (ctx.type == DecisionType::IdleCmd || ctx.type == DecisionType::BattleCmd) &&
                               (act.category == "activate" || act.category == "spsummon") &&
                               act.card_code != 0) {
                        pending_opp_check = true;
                        pending_actor = ctx.player;
                        pending_action_code = act.card_code;
                    }

                    if (cfg.record_actions) {
                        RecordedAction rec;
                        rec.player = ctx.player;
                        rec.is_bytes = act.is_bytes_response;
                        rec.responsei = act.raw_responsei;
                        rec.responseb = act.raw_responseb;
                        result.recorded_actions.push_back(std::move(rec));
                    }

                    if (act.is_bytes_response) {
                        uint8_t resp_buf[512]{};
                        const size_t n = std::min(act.raw_responseb.size(), sizeof(resp_buf));
                        if (n > 0) std::memcpy(resp_buf, act.raw_responseb.data(), n);
                        last_diag = diag + " resp=bytes[" + std::to_string(n) + "]={" +
                                    std::to_string(resp_buf[0]) + "," +
                                    std::to_string(resp_buf[1]) + "}";
                        set_responseb(pduel, resp_buf);
                    } else {
                        last_diag = diag + " resp=i(" + std::to_string(act.raw_responsei) + ")";
                        set_responsei(pduel, act.raw_responsei);
                    }
                }
                ++result.decisions;
                if (!in_replay && stop_after_post_prefix_steps > 0) {
                    ++post_prefix_steps;
                    const bool in_chain = (cur_chain_depth > 0);
                    const bool in_damage_window =
                        (cur_phase == PHASE_BATTLE_STEP ||
                         cur_phase == PHASE_DAMAGE ||
                         cur_phase == PHASE_DAMAGE_CAL);
                    const uint32_t hard_cap = stop_after_post_prefix_steps + quiescent_extra_steps;
                    const bool should_stop =
                        (post_prefix_steps >= hard_cap) ||
                        (post_prefix_steps >= stop_after_post_prefix_steps && !in_chain && !in_damage_window);
                    if (should_stop) {
                        DecisionContext leaf_ctx;
                        leaf_ctx.type = DecisionType::IdleCmd;
                        leaf_ctx.player = det_perspective;
                        leaf_ctx.turn_summon_count = turn_summon_count;
                        leaf_ctx.state = ExportFullState(pduel, det_perspective);
                        result.fog_of_war_violations += CheckFogOfWar(leaf_ctx.state);
                        result.sample_state = leaf_ctx.state;
                        result.has_sample_state = true;
                        result.sample_history = public_history;
                        result.sample_context = std::move(leaf_ctx);
                        result.sample_context.belief = nullptr;
                        result.sample_context.public_history = nullptr; // caller binds &r.sample_history
                        result.has_sample_context = true;
                        ended = true;
                    }
                }
            };

            switch (msg) {
            case MSG_RETRY:
                ++result.retry_count;
                result.last_retry_msg = last_msg_name;
                if (replay_cb && *replay_cb) {
                    result.replay_stopped_step = static_cast<int32_t>(replay_idx > 0 ? replay_idx - 1 : 0);
                } else {
                    std::cerr << "[retry] turn=" << result.turns << " dec=" << result.decisions
                              << " last_msg=" << last_msg_name << " " << last_diag
                              << " pkt_len=" << got << " rem=" << r.Remaining() << "\n";
                }
                ended = true;
                break;
            case MSG_WIN: {
                const uint8_t winner = r.ReadU8();
                r.ReadU8();
                result.winner = (winner == 0 || winner == 1) ? static_cast<int>(winner) : -1;
                ended = true;
                break;
            }
            case MSG_HINT: {
                const uint8_t htype = r.ReadU8();
                const uint8_t hp = static_cast<uint8_t>(r.ReadU8() & 1U);
                const uint32_t hdata = r.ReadU32();
                if (htype == HINT_SELECTMSG) {
                    pending_select_hint[hp] = hdata;
                }
                break;
            }
            case MSG_CARD_HINT:
                r.Skip(9);
                break;
            case MSG_PLAYER_HINT:
                r.Skip(6);
                break;
            case MSG_NEW_TURN:
                r.ReadU8();
                ++result.turns;
                turn_summon_count = 0;
                last_was_summon = false;
                used_hopt_codes[0].clear();
                used_hopt_codes[1].clear();
                pending_select_hint[0] = 0;
                pending_select_hint[1] = 0;
                break;
            case MSG_NEW_PHASE:
                cur_phase = r.ReadU16();
                break;
            case MSG_DRAW: {
                const uint8_t p = r.ReadU8();
                const uint8_t count = r.ReadU8();
                if (p == 0 && result.opening_hand_p0.empty() && count > 0 && r.Remaining() >= static_cast<size_t>(4 * count)) {
                    result.opening_hand_p0.reserve(count);
                    for (uint8_t di = 0; di < count; ++di) {
                        result.opening_hand_p0.push_back(r.ReadU32() & 0x7FFFFFFFU);
                    }
                } else {
                    r.Skip(4 * count);
                }
                if (!cfg.fast_rollout_mode) {
                    belief_p0.ObserveDraw(p, count);
                    belief_p1.ObserveDraw(p, count);
                }
                break;
            }
            case MSG_SHUFFLE_DECK:
            case MSG_SWAP_GRAVE_DECK:
                r.ReadU8();
                break;
            case MSG_REVERSE_DECK:
                break;
            case MSG_DECK_TOP:
                r.Skip(6);
                break;
            case MSG_SHUFFLE_HAND:
            case MSG_SHUFFLE_EXTRA: {
                r.ReadU8();
                const uint8_t count = r.ReadU8();
                r.Skip(4 * count);
                break;
            }
            case MSG_SHUFFLE_SET_CARD: {
                r.ReadU8();
                const uint8_t count = r.ReadU8();
                r.Skip(8 * count);
                break;
            }
            case MSG_RANDOM_SELECTED: {
                r.ReadU8();
                const uint8_t count = r.ReadU8();
                r.Skip(4 * count);
                break;
            }
            case MSG_MISSED_EFFECT:
                r.Skip(8);
                break;
            case MSG_MATCH_KILL:
                r.Skip(4);
                break;
            case MSG_MOVE:
                r.Skip(16);
                break;
            case MSG_POS_CHANGE:
                r.Skip(9);
                break;
            case MSG_SET: {
                r.ReadU32(); // code intentionally discarded for strict FoW
                const uint32_t info_loc = r.ReadU32();
                const uint8_t actor = static_cast<uint8_t>(info_loc & 0xffU);
                push_history(actor, 4, 0U, cur_chain_depth);
                break;
            }
            case MSG_SWAP:
                r.Skip(16);
                break;
            case MSG_FIELD_DISABLED:
                r.Skip(4);
                break;
            case MSG_SUMMONING:
            case MSG_SPSUMMONING:
            case MSG_FLIPSUMMONING: {
                const uint32_t code = r.ReadU32();
                const uint32_t info_loc = r.ReadU32();
                const uint8_t actor = static_cast<uint8_t>(info_loc & 0xffU);
                const uint8_t pos = static_cast<uint8_t>((info_loc >> 24) & 0xffU);
                const bool is_public = (pos & POS_FACEDOWN) == 0;
                const uint8_t kind = (msg == MSG_SPSUMMONING) ? 2 : 1;
                push_history(actor, kind, is_public ? code : 0U, cur_chain_depth);
                break;
            }
            case MSG_SUMMONED:
            case MSG_SPSUMMONED:
            case MSG_FLIPSUMMONED:
                ++turn_summon_count;
                last_was_summon = true;
                break;
            case MSG_CHAINING: {
                const uint32_t code = r.ReadU32();
                r.ReadU32(); // info_loc
                const uint8_t ctrl = r.ReadU8();
                r.Skip(6); // loc(1) + seq(1) + desc(4)
                const uint8_t chain_count = r.ReadU8();
                cur_chain_depth = chain_count;
                chain_actors.push_back(ctrl);
                record_used_hopt(ctrl, code);
                push_history(ctrl, 0, code, chain_count);
                break;
            }
            case MSG_CHAINED:
            case MSG_CHAIN_SOLVING:
            case MSG_CHAIN_SOLVED:
                r.Skip(1);
                break;
            case MSG_CHAIN_NEGATED:
            case MSG_CHAIN_DISABLED: {
                const uint8_t idx = r.ReadU8();
                uint8_t neg_actor = 0;
                if (idx >= 1 && idx <= chain_actors.size()) {
                    // Opponent of the negated chain link acted as the negator
                    neg_actor = static_cast<uint8_t>(1 - (chain_actors[idx - 1] & 1U));
                }
                push_history(neg_actor, 5, 0U, idx);
                break;
            }
            case MSG_CHAIN_END:
                cur_chain_depth = 0;
                chain_actors.clear();
                break;
            case MSG_DAMAGE:
            case MSG_RECOVER:
            case MSG_LPUPDATE:
            case MSG_PAY_LPCOST:
                r.Skip(5);
                break;
            case MSG_ATTACK: {
                const uint32_t atk_loc = r.ReadU32();
                r.ReadU32(); // target_loc
                const uint8_t actor = static_cast<uint8_t>(atk_loc & 0xffU);
                push_history(actor, 3, 0U, cur_chain_depth);
                break;
            }
            case MSG_BATTLE:
                r.Skip(26);
                break;
            case MSG_ATTACK_DISABLED:
            case MSG_DAMAGE_STEP_START:
            case MSG_DAMAGE_STEP_END:
                break;
            case MSG_EQUIP:
            case MSG_CARD_TARGET:
            case MSG_CANCEL_TARGET:
                r.Skip(8);
                break;
            case MSG_CONFIRM_DECKTOP:
            case MSG_CONFIRM_EXTRATOP: {
                r.ReadU8();
                const uint8_t count = r.ReadU8();
                r.Skip(7 * count);
                break;
            }
            case MSG_CONFIRM_CARDS: {
                r.ReadU8();
                r.ReadU8();
                const uint8_t count = r.ReadU8();
                r.Skip(7 * count);
                break;
            }
            case MSG_ADD_COUNTER:
            case MSG_REMOVE_COUNTER:
                r.Skip(7);
                break;
            case MSG_TOSS_COIN:
            case MSG_TOSS_DICE: {
                r.ReadU8();
                const uint8_t count = r.ReadU8();
                r.Skip(count);
                break;
            }
            case MSG_HAND_RES:
                r.Skip(1);
                break;
            case MSG_BECOME_TARGET: {
                const uint8_t count = r.ReadU8();
                r.Skip(4 * count);
                break;
            }
            case MSG_SELECT_IDLECMD: {
                last_msg_name = "MSG_SELECT_IDLECMD";
                DecisionContext ctx;
                ctx.type = DecisionType::IdleCmd;
                ctx.player = r.ReadU8();
                uint32_t id = 0;
                auto read_cmd_list = [&](const char* cat, int32_t cmd_type, bool has_desc) {
                    const uint8_t count = r.ReadU8();
                    for (uint8_t i = 0; i < count; ++i) {
                        const uint32_t code = r.ReadU32();
                        r.ReadU8();
                        const uint8_t loc = r.ReadU8();
                        const uint8_t seq = r.ReadU8();
                        const uint32_t desc = has_desc ? r.ReadU32() : 0;
                        ctx.legal_actions.push_back({id++, cat, code, desc, loc, seq,
                                                     (static_cast<int32_t>(i) << 16) | cmd_type, {}, false});
                    }
                };
                read_cmd_list("summon", 0, false);
                read_cmd_list("spsummon", 1, false);
                read_cmd_list("reposition", 2, false);
                read_cmd_list("mset", 3, false);
                read_cmd_list("sset", 4, false);
                read_cmd_list("activate", 5, true);
                const uint8_t to_bp = r.ReadU8();
                const uint8_t to_ep = r.ReadU8();
                r.ReadU8();
                if (to_bp) ctx.legal_actions.push_back({id++, "to_bp", 0, 0, 0, 0, 6, {}, false});
                if (to_ep) ctx.legal_actions.push_back({id++, "to_ep", 0, 0, 0, 0, 7, {}, false});
                submit_decision(ctx, "actions=" + std::to_string(ctx.legal_actions.size()));
                break;
            }
            case MSG_SELECT_BATTLECMD: {
                last_msg_name = "MSG_SELECT_BATTLECMD";
                DecisionContext ctx;
                ctx.type = DecisionType::BattleCmd;
                ctx.player = r.ReadU8();
                uint32_t id = 0;
                const uint8_t act_count = r.ReadU8();
                for (uint8_t i = 0; i < act_count; ++i) {
                    const uint32_t code = r.ReadU32();
                    r.ReadU8();
                    const uint8_t loc = r.ReadU8();
                    const uint8_t seq = r.ReadU8();
                    const uint32_t desc = r.ReadU32();
                    ctx.legal_actions.push_back({id++, "activate", code, desc, loc, seq,
                                                 (static_cast<int32_t>(i) << 16) | 0, {}, false});
                }
                const uint8_t atk_count = r.ReadU8();
                for (uint8_t i = 0; i < atk_count; ++i) {
                    const uint32_t code = r.ReadU32();
                    r.ReadU8();
                    const uint8_t loc = r.ReadU8();
                    const uint8_t seq = r.ReadU8();
                    r.ReadU8();
                    ctx.legal_actions.push_back({id++, "attack", code, 0, loc, seq,
                                                 (static_cast<int32_t>(i) << 16) | 1, {}, false});
                }
                const uint8_t to_m2 = r.ReadU8();
                const uint8_t to_ep = r.ReadU8();
                if (to_m2) ctx.legal_actions.push_back({id++, "to_m2", 0, 0, 0, 0, 2, {}, false});
                if (to_ep) ctx.legal_actions.push_back({id++, "to_ep", 0, 0, 0, 0, 3, {}, false});
                submit_decision(ctx, "actions=" + std::to_string(ctx.legal_actions.size()));
                break;
            }
            case MSG_SELECT_CHAIN: {
                last_msg_name = "MSG_SELECT_CHAIN";
                ++result.chain_windows;
                DecisionContext ctx;
                ctx.type = DecisionType::SelectChain;
                ctx.player = r.ReadU8();
                const uint8_t count = r.ReadU8();
                r.ReadU8();
                r.Skip(8);
                bool any_forced = false;
                uint32_t id = 0;
                for (uint8_t i = 0; i < count; ++i) {
                    r.ReadU8();
                    const uint8_t forced = r.ReadU8();
                    if (forced != 0) any_forced = true;
                    const uint32_t code = r.ReadU32();
                    r.ReadU8();
                    const uint8_t loc = r.ReadU8();
                    const uint8_t seq = r.ReadU8();
                    r.ReadU8();
                    const uint32_t desc = r.ReadU32();
                    ctx.legal_actions.push_back({id++, "chain", code, desc, loc, seq,
                                                 static_cast<int32_t>(i), {}, false});
                }
                ctx.cancelable = !any_forced;
                if (!any_forced) {
                    ctx.legal_actions.push_back({id++, "cancel", 0, 0, 0, 0, -1, {}, false});
                }
                submit_decision(ctx, "count=" + std::to_string(count) + " forced=" + std::to_string(any_forced));
                break;
            }
            case MSG_SELECT_EFFECTYN: {
                last_msg_name = "MSG_SELECT_EFFECTYN";
                DecisionContext ctx;
                ctx.type = DecisionType::SelectEffectYN;
                ctx.player = r.ReadU8();
                const uint32_t code = r.ReadU32();
                SkipInfoLoc(r);
                const uint32_t desc = r.ReadU32();
                ctx.select_desc = desc;
                ctx.legal_actions = {
                    {0, "yes", code, desc, 0, 0, 1, {}, false},
                    {1, "no", code, desc, 0, 0, 0, {}, false}
                };
                submit_decision(ctx, "code=" + std::to_string(code));
                break;
            }
            case MSG_SELECT_YESNO: {
                last_msg_name = "MSG_SELECT_YESNO";
                DecisionContext ctx;
                ctx.type = DecisionType::SelectYesNo;
                ctx.player = r.ReadU8();
                const uint32_t desc = r.ReadU32();
                ctx.legal_actions = {
                    {0, "yes", 0, desc, 0, 0, 1, {}, false},
                    {1, "no", 0, desc, 0, 0, 0, {}, false}
                };
                submit_decision(ctx, "desc=" + std::to_string(desc));
                break;
            }
            case MSG_SELECT_OPTION: {
                last_msg_name = "MSG_SELECT_OPTION";
                DecisionContext ctx;
                ctx.type = DecisionType::SelectOption;
                ctx.player = r.ReadU8();
                const uint8_t count = r.ReadU8();
                for (uint8_t i = 0; i < count; ++i) {
                    const uint32_t desc = r.ReadU32();
                    if (i == 0) {
                        ctx.select_desc = desc;
                    }
                    ctx.legal_actions.push_back({i, "option", 0, desc, 0, 0, i, {}, false});
                }
                submit_decision(ctx, "count=" + std::to_string(count));
                break;
            }
            case MSG_SELECT_CARD: {
                last_msg_name = "MSG_SELECT_CARD";
                DecisionContext ctx;
                ctx.type = DecisionType::SelectCard;
                ctx.player = r.ReadU8();
                ctx.cancelable = (r.ReadU8() != 0);
                ctx.min_select = r.ReadU8();
                ctx.max_select = r.ReadU8();
                const uint8_t count = r.ReadU8();
                std::vector<uint32_t> codes;
                std::vector<uint8_t> cons, locs, seqs;
                codes.reserve(count);
                cons.reserve(count);
                locs.reserve(count);
                seqs.reserve(count);
                uint32_t self_c = 0, opp_c = 0, dg_c = 0;
                for (uint8_t i = 0; i < count; ++i) {
                    const uint32_t raw_code = r.ReadU32();
                    const uint8_t con = static_cast<uint8_t>(r.ReadU8() & 1U);
                    const uint8_t loc = r.ReadU8();
                    const uint8_t seq = r.ReadU8();
                    const uint8_t pos = r.ReadU8();
                    const bool hidden = (con != (ctx.player & 1U)) &&
                                        (loc == LOCATION_HAND || loc == LOCATION_DECK ||
                                         loc == LOCATION_EXTRA || (pos & POS_FACEDOWN) != 0);
                    codes.push_back(hidden ? 0U : (raw_code & 0x7FFFFFFFU));
                    cons.push_back(con);
                    locs.push_back(loc);
                    seqs.push_back(seq);
                    if (con == (ctx.player & 1U)) ++self_c; else ++opp_c;
                    if (loc == LOCATION_DECK || loc == LOCATION_GRAVE ||
                        loc == LOCATION_EXTRA || loc == LOCATION_REMOVED) ++dg_c;
                }
                ctx.cand_self_count = static_cast<uint8_t>(std::min<uint32_t>(255U, self_c));
                ctx.cand_opp_count = static_cast<uint8_t>(std::min<uint32_t>(255U, opp_c));
                ctx.cand_deck_gy_count = static_cast<uint8_t>(std::min<uint32_t>(255U, dg_c));
                const uint32_t effective_min = std::min<uint32_t>(std::max<uint32_t>(1, ctx.min_select), count);
                if (count == 0) {
                    ctx.legal_actions.push_back({0, "cancel", 0, 0, 0, 0, -1, {}, false, 0xFF});
                } else if (effective_min == 1) {
                    for (uint8_t i = 0; i < count; ++i) {
                        std::vector<uint8_t> resp = {1, i};
                        ctx.legal_actions.push_back({i, "select_card", codes[i], 0, locs[i], seqs[i], 0, std::move(resp), true, cons[i]});
                    }
                } else {
                    const uint8_t pick = static_cast<uint8_t>(effective_min);
                    std::vector<uint8_t> resp;
                    resp.push_back(pick);
                    for (uint8_t i = 0; i < pick; ++i) resp.push_back(i);
                    ctx.legal_actions.push_back({0, "select_cards", codes[0], 0, locs[0], seqs[0], 0, std::move(resp), true, cons[0]});
                }
                if (ctx.cancelable && count > 0) {
                    ctx.legal_actions.push_back({static_cast<uint32_t>(ctx.legal_actions.size()),
                                                 "cancel", 0, 0, 0, 0, -1, {}, false, 0xFF});
                }
                submit_decision(ctx, "min=" + std::to_string(ctx.min_select) +
                                         " max=" + std::to_string(ctx.max_select) +
                                         " count=" + std::to_string(count));
                break;
            }
            case MSG_SELECT_TRIBUTE: {
                last_msg_name = "MSG_SELECT_TRIBUTE";
                DecisionContext ctx;
                ctx.type = DecisionType::SelectTribute;
                ctx.player = r.ReadU8();
                ctx.cancelable = (r.ReadU8() != 0);
                ctx.min_select = r.ReadU8();
                ctx.max_select = r.ReadU8();
                const uint8_t count = r.ReadU8();
                std::vector<uint8_t> weights, cons, locs, seqs;
                std::vector<uint32_t> codes;
                uint32_t self_c = 0, opp_c = 0, dg_c = 0;
                for (uint8_t i = 0; i < count; ++i) {
                    const uint32_t raw_code = r.ReadU32();
                    const uint8_t con = static_cast<uint8_t>(r.ReadU8() & 1U);
                    const uint8_t loc = r.ReadU8();
                    const uint8_t seq = r.ReadU8();
                    const uint8_t rp = r.ReadU8();
                    const bool hidden = (con != (ctx.player & 1U)) && (loc == LOCATION_HAND);
                    codes.push_back(hidden ? 0U : (raw_code & 0x7FFFFFFFU));
                    cons.push_back(con);
                    locs.push_back(loc);
                    seqs.push_back(seq);
                    weights.push_back(static_cast<uint8_t>(std::max<uint8_t>(1, rp & 0xffU)));
                    if (con == (ctx.player & 1U)) ++self_c; else ++opp_c;
                    if (loc == LOCATION_DECK || loc == LOCATION_GRAVE ||
                        loc == LOCATION_EXTRA || loc == LOCATION_REMOVED) ++dg_c;
                }
                ctx.cand_self_count = static_cast<uint8_t>(std::min<uint32_t>(255U, self_c));
                ctx.cand_opp_count = static_cast<uint8_t>(std::min<uint32_t>(255U, opp_c));
                ctx.cand_deck_gy_count = static_cast<uint8_t>(std::min<uint32_t>(255U, dg_c));
                std::vector<uint8_t> picked;
                uint32_t sum = 0;
                for (uint8_t i = 0; i < count && sum < ctx.min_select; ++i) {
                    picked.push_back(i);
                    sum += weights[i];
                }
                if (picked.empty() && count > 0) picked.push_back(0);
                std::vector<uint8_t> resp;
                resp.push_back(static_cast<uint8_t>(picked.size()));
                for (uint8_t idx : picked) resp.push_back(idx);
                ctx.legal_actions.push_back({0, "select_tribute",
                                             codes.empty() ? 0 : codes[picked[0]],
                                             0,
                                             locs.empty() ? uint8_t(0) : locs[picked[0]],
                                             seqs.empty() ? uint8_t(0) : seqs[picked[0]],
                                             0, std::move(resp), true,
                                             cons.empty() ? uint8_t(0xFF) : cons[picked[0]]});
                if (ctx.cancelable) {
                    ctx.legal_actions.push_back({1, "cancel", 0, 0, 0, 0, -1, {}, false, 0xFF});
                }
                submit_decision(ctx, "count=" + std::to_string(count));
                break;
            }
            case MSG_SELECT_POSITION: {
                last_msg_name = "MSG_SELECT_POSITION";
                DecisionContext ctx;
                ctx.type = DecisionType::SelectPosition;
                ctx.player = r.ReadU8();
                const uint32_t code = r.ReadU32();
                const uint8_t positions = r.ReadU8();
                uint32_t id = 0;
                for (uint8_t p : {uint8_t(POS_FACEUP_ATTACK), uint8_t(POS_FACEDOWN_ATTACK),
                                  uint8_t(POS_FACEUP_DEFENSE), uint8_t(POS_FACEDOWN_DEFENSE)}) {
                    if (positions & p) {
                        ctx.legal_actions.push_back({id++, "position", code, 0, 0, 0, p, {}, false});
                    }
                }
                if (ctx.legal_actions.empty()) {
                    ctx.legal_actions.push_back({0, "position", code, 0, 0, 0, POS_FACEUP_ATTACK, {}, false});
                }
                submit_decision(ctx, "pos=" + std::to_string(positions));
                break;
            }
            case MSG_SELECT_PLACE:
            case MSG_SELECT_DISFIELD: {
                last_msg_name = (msg == MSG_SELECT_PLACE) ? "MSG_SELECT_PLACE" : "MSG_SELECT_DISFIELD";
                DecisionContext ctx;
                ctx.type = (msg == MSG_SELECT_PLACE) ? DecisionType::SelectPlace : DecisionType::SelectDisfield;
                ctx.player = r.ReadU8();
                const uint8_t count = r.ReadU8();
                const uint32_t field_mask = r.ReadU32();
                if (msg == MSG_SELECT_PLACE && count == 1) {
                    const FullDuelState snap_state = ExportFullState(pduel, ctx.player);
                    ctx.legal_actions = BuildSelectPlaceActions(ctx.player, field_mask, snap_state, false, ir_db);
                } else {
                    uint32_t selected = 0;
                    std::vector<uint8_t> resp;
                    uint8_t first_loc = LOCATION_MZONE;
                    uint8_t first_seq = 0;
                    if (count == 0) {
                        resp = {0, 0, 0};
                    } else {
                        const uint32_t scan_bits[] = {
                            0, 1, 2, 3, 4, 5, 6,
                            8, 9, 10, 11, 12, 13,
                            16, 17, 18, 19, 20, 21, 22,
                            24, 25, 26, 27, 28, 29
                        };
                        uint8_t picked = 0;
                        for (uint32_t bit : scan_bits) {
                            if (picked >= count) break;
                            const uint32_t mask = (1U << bit);
                            if ((field_mask & mask) || (selected & mask)) continue;
                            const uint8_t p = (bit < 16) ? ctx.player : static_cast<uint8_t>(1 - ctx.player);
                            const uint32_t local = bit % 16;
                            const uint8_t loc = (local < 8) ? LOCATION_MZONE : LOCATION_SZONE;
                            const uint8_t seq = static_cast<uint8_t>(local % 8);
                            resp.push_back(p);
                            resp.push_back(loc);
                            resp.push_back(seq);
                            if (picked == 0) {
                                first_loc = loc;
                                first_seq = seq;
                            }
                            selected |= mask;
                            if (bit == 5) selected |= (1U << (16 + 6));
                            else if (bit == 6) selected |= (1U << (16 + 5));
                            ++picked;
                        }
                        while (picked < count) {
                            resp.push_back(ctx.player);
                            resp.push_back(LOCATION_MZONE);
                            resp.push_back(0);
                            ++picked;
                        }
                    }
                    ctx.legal_actions.push_back({0, "place", 0, 0, first_loc, first_seq, 0, std::move(resp), true});
                }
                submit_decision(ctx, "count=" + std::to_string(count));
                break;
            }
            case MSG_SELECT_UNSELECT_CARD: {
                last_msg_name = "MSG_SELECT_UNSELECT_CARD";
                DecisionContext ctx;
                ctx.type = DecisionType::SelectUnselectCard;
                ctx.player = r.ReadU8();
                const uint8_t finishable = r.ReadU8();
                const uint8_t cancelable = r.ReadU8();
                ctx.min_select = r.ReadU8();
                ctx.max_select = r.ReadU8();
                const uint8_t sel_count = r.ReadU8();
                std::vector<uint32_t> codes;
                std::vector<uint8_t> cons, locs, seqs;
                uint32_t self_c = 0, opp_c = 0, dg_c = 0;
                for (uint8_t i = 0; i < sel_count; ++i) {
                    const uint32_t raw_code = r.ReadU32();
                    const uint8_t con = static_cast<uint8_t>(r.ReadU8() & 1U);
                    const uint8_t loc = r.ReadU8();
                    const uint8_t seq = r.ReadU8();
                    const uint8_t pos = r.ReadU8();
                    const bool hidden = (con != (ctx.player & 1U)) &&
                                        (loc == LOCATION_HAND || loc == LOCATION_DECK ||
                                         loc == LOCATION_EXTRA || (pos & POS_FACEDOWN) != 0);
                    codes.push_back(hidden ? 0U : (raw_code & 0x7FFFFFFFU));
                    cons.push_back(con);
                    locs.push_back(loc);
                    seqs.push_back(seq);
                    if (con == (ctx.player & 1U)) ++self_c; else ++opp_c;
                    if (loc == LOCATION_DECK || loc == LOCATION_GRAVE ||
                        loc == LOCATION_EXTRA || loc == LOCATION_REMOVED) ++dg_c;
                }
                const uint8_t unsel_count = r.ReadU8();
                for (uint8_t i = 0; i < unsel_count; ++i) {
                    r.ReadU32();
                    const uint8_t con = static_cast<uint8_t>(r.ReadU8() & 1U);
                    const uint8_t loc = r.ReadU8();
                    r.Skip(2);
                    if (con == (ctx.player & 1U)) ++self_c; else ++opp_c;
                    if (loc == LOCATION_DECK || loc == LOCATION_GRAVE ||
                        loc == LOCATION_EXTRA || loc == LOCATION_REMOVED) ++dg_c;
                }
                ctx.cand_self_count = static_cast<uint8_t>(std::min<uint32_t>(255U, self_c));
                ctx.cand_opp_count = static_cast<uint8_t>(std::min<uint32_t>(255U, opp_c));
                ctx.cand_deck_gy_count = static_cast<uint8_t>(std::min<uint32_t>(255U, dg_c));
                uint32_t id = 0;
                for (uint8_t i = 0; i < sel_count; ++i) {
                    std::vector<uint8_t> resp = {1, i};
                    ctx.legal_actions.push_back({id++, "select_card", codes[i], 0, locs[i], seqs[i], 0, std::move(resp), true, cons[i]});
                }
                if (finishable || cancelable || ctx.legal_actions.empty()) {
                    ctx.cancelable = true;
                    ctx.legal_actions.push_back({id++, "finish", 0, 0, 0, 0, -1, {}, false, 0xFF});
                }
                submit_decision(ctx, "sel=" + std::to_string(sel_count));
                break;
            }
            case MSG_SORT_CARD: {
                last_msg_name = "MSG_SORT_CARD";
                DecisionContext ctx;
                ctx.type = DecisionType::SortCard;
                ctx.player = r.ReadU8();
                const uint8_t count = r.ReadU8();
                for (uint8_t i = 0; i < count; ++i) r.Skip(7);
                std::vector<uint8_t> resp = {0xff};
                ctx.legal_actions.push_back({0, "keep_order", 0, 0, 0, 0, 0, std::move(resp), true});
                submit_decision(ctx, "count=" + std::to_string(count));
                break;
            }
            case MSG_SELECT_COUNTER: {
                last_msg_name = "MSG_SELECT_COUNTER";
                DecisionContext ctx;
                ctx.type = DecisionType::SelectCounter;
                ctx.player = r.ReadU8();
                r.ReadU16();
                uint16_t need = r.ReadU16();
                const uint8_t count = r.ReadU8();
                std::vector<uint16_t> avail(count, 0);
                for (uint8_t i = 0; i < count; ++i) {
                    r.Skip(7);
                    avail[i] = r.ReadU16();
                }
                std::vector<uint8_t> resp(count * 2, 0);
                for (uint8_t i = 0; i < count && need > 0; ++i) {
                    const uint16_t take = std::min<uint16_t>(avail[i], need);
                    std::memcpy(resp.data() + i * 2, &take, 2);
                    need = static_cast<uint16_t>(need - take);
                }
                ctx.legal_actions.push_back({0, "counter", 0, 0, 0, 0, 0, std::move(resp), true});
                submit_decision(ctx, "count=" + std::to_string(count));
                break;
            }
            case MSG_SELECT_SUM: {
                last_msg_name = "MSG_SELECT_SUM";
                DecisionContext ctx;
                ctx.type = DecisionType::SelectSum;
                const uint8_t select_mode = r.ReadU8();
                ctx.player = r.ReadU8();
                const int32_t acc = static_cast<int32_t>(r.ReadU32());
                const uint8_t min_s = r.ReadU8();
                const uint8_t max_s = r.ReadU8();
                ctx.min_select = min_s;
                ctx.max_select = max_s;
                uint32_t self_c = 0, opp_c = 0, dg_c = 0;
                const uint8_t must_count = r.ReadU8();
                int32_t rem = acc;
                for (uint8_t i = 0; i < must_count; ++i) {
                    r.Skip(4);
                    const uint8_t con = static_cast<uint8_t>(r.ReadU8() & 1U);
                    const uint8_t loc = r.ReadU8();
                    r.Skip(1);
                    if (con == (ctx.player & 1U)) ++self_c; else ++opp_c;
                    if (loc == LOCATION_DECK || loc == LOCATION_GRAVE ||
                        loc == LOCATION_EXTRA || loc == LOCATION_REMOVED) ++dg_c;
                    const uint32_t sp = r.ReadU32();
                    rem -= static_cast<int32_t>(sp & 0xffffU);
                }
                const uint8_t sel_count = r.ReadU8();
                std::vector<std::pair<int32_t, int32_t>> params;
                for (uint8_t i = 0; i < sel_count; ++i) {
                    r.Skip(4);
                    const uint8_t con = static_cast<uint8_t>(r.ReadU8() & 1U);
                    const uint8_t loc = r.ReadU8();
                    r.Skip(1);
                    if (con == (ctx.player & 1U)) ++self_c; else ++opp_c;
                    if (loc == LOCATION_DECK || loc == LOCATION_GRAVE ||
                        loc == LOCATION_EXTRA || loc == LOCATION_REMOVED) ++dg_c;
                    const uint32_t sp = r.ReadU32();
                    params.push_back({static_cast<int32_t>(sp & 0xffffU),
                                      static_cast<int32_t>((sp >> 16) & 0xffffU)});
                }
                ctx.cand_self_count = static_cast<uint8_t>(std::min<uint32_t>(255U, self_c));
                ctx.cand_opp_count = static_cast<uint8_t>(std::min<uint32_t>(255U, opp_c));
                ctx.cand_deck_gy_count = static_cast<uint8_t>(std::min<uint32_t>(255U, dg_c));
                std::vector<uint8_t> chosen;
                if (select_mode == 0) {
                    SelectSumDFS(params, 0, rem, min_s, max_s, chosen);
                } else {
                    int32_t sum = 0;
                    for (uint8_t i = 0; i < sel_count && sum < rem; ++i) {
                        chosen.push_back(i);
                        sum += std::max(1, params[i].first);
                    }
                }
                std::vector<uint8_t> resp;
                resp.push_back(static_cast<uint8_t>(must_count + chosen.size()));
                for (uint8_t i = 0; i < must_count; ++i) resp.push_back(0);
                for (uint8_t idx : chosen) resp.push_back(idx);
                ctx.legal_actions.push_back({0, "select_sum", 0, 0, 0, 0, 0, std::move(resp), true});
                submit_decision(ctx, "mode=" + std::to_string(select_mode));
                break;
            }
            case MSG_ANNOUNCE_RACE: {
                last_msg_name = "MSG_ANNOUNCE_RACE";
                DecisionContext ctx;
                ctx.type = DecisionType::AnnounceRace;
                ctx.player = r.ReadU8();
                const uint8_t count = r.ReadU8();
                const uint32_t avail = r.ReadU32();
                int32_t val = 0;
                uint8_t picked = 0;
                for (uint32_t bit = 1; bit < (1U << 26) && picked < count; bit <<= 1) {
                    if (avail & bit) { val |= static_cast<int32_t>(bit); ++picked; }
                }
                ctx.legal_actions.push_back({0, "announce_race", 0, 0, 0, 0, val, {}, false});
                submit_decision(ctx, "count=" + std::to_string(count));
                break;
            }
            case MSG_ANNOUNCE_ATTRIB: {
                last_msg_name = "MSG_ANNOUNCE_ATTRIB";
                DecisionContext ctx;
                ctx.type = DecisionType::AnnounceAttrib;
                ctx.player = r.ReadU8();
                const uint8_t count = r.ReadU8();
                const uint32_t avail = r.ReadU32();
                int32_t val = 0;
                uint8_t picked = 0;
                for (uint32_t bit = 1; bit < 0x80U && picked < count; bit <<= 1) {
                    if (avail & bit) { val |= static_cast<int32_t>(bit); ++picked; }
                }
                ctx.legal_actions.push_back({0, "announce_attrib", 0, 0, 0, 0, val, {}, false});
                submit_decision(ctx, "count=" + std::to_string(count));
                break;
            }
            case MSG_ANNOUNCE_CARD: {
                last_msg_name = "MSG_ANNOUNCE_CARD";
                DecisionContext ctx;
                ctx.type = DecisionType::AnnounceCard;
                ctx.player = r.ReadU8();
                const uint8_t count = r.ReadU8();
                std::vector<uint32_t> opcodes;
                opcodes.reserve(count);
                for (uint8_t i = 0; i < count; ++i) {
                    opcodes.push_back(r.ReadU32());
                }

                auto is_declarable = [&](const card_data& cd) -> bool {
                    if (cd.alias != 0) {
                        return false;
                    }
                    std::stack<int32_t> st;
                    for (uint32_t op : opcodes) {
                        switch (op) {
                        case OPCODE_ADD:
                            if (st.size() >= 2) {
                                const int32_t rhs = st.top(); st.pop();
                                const int32_t lhs = st.top(); st.pop();
                                st.push(lhs + rhs);
                            }
                            break;
                        case OPCODE_SUB:
                            if (st.size() >= 2) {
                                const int32_t rhs = st.top(); st.pop();
                                const int32_t lhs = st.top(); st.pop();
                                st.push(lhs - rhs);
                            }
                            break;
                        case OPCODE_MUL:
                            if (st.size() >= 2) {
                                const int32_t rhs = st.top(); st.pop();
                                const int32_t lhs = st.top(); st.pop();
                                st.push(lhs * rhs);
                            }
                            break;
                        case OPCODE_DIV:
                            if (st.size() >= 2) {
                                const int32_t rhs = st.top(); st.pop();
                                const int32_t lhs = st.top(); st.pop();
                                st.push(rhs != 0 ? lhs / rhs : 0);
                            }
                            break;
                        case OPCODE_AND:
                            if (st.size() >= 2) {
                                const int32_t rhs = st.top(); st.pop();
                                const int32_t lhs = st.top(); st.pop();
                                st.push(static_cast<int32_t>(lhs && rhs));
                            }
                            break;
                        case OPCODE_OR:
                            if (st.size() >= 2) {
                                const int32_t rhs = st.top(); st.pop();
                                const int32_t lhs = st.top(); st.pop();
                                st.push(static_cast<int32_t>(lhs || rhs));
                            }
                            break;
                        case OPCODE_NEG:
                            if (!st.empty()) {
                                const int32_t val = st.top(); st.pop();
                                st.push(-val);
                            }
                            break;
                        case OPCODE_NOT:
                            if (!st.empty()) {
                                const int32_t val = st.top(); st.pop();
                                st.push(static_cast<int32_t>(!val));
                            }
                            break;
                        case OPCODE_ISCODE:
                            if (!st.empty()) {
                                const int32_t code = st.top(); st.pop();
                                st.push(static_cast<int32_t>(cd.code == static_cast<uint32_t>(code)));
                            }
                            break;
                        case OPCODE_ISSETCARD:
                            if (!st.empty()) {
                                const int32_t sc = st.top(); st.pop();
                                st.push(static_cast<int32_t>(cd.is_setcode(sc)));
                            }
                            break;
                        case OPCODE_ISTYPE:
                            if (!st.empty()) {
                                const int32_t val = st.top(); st.pop();
                                st.push(static_cast<int32_t>(cd.type & static_cast<uint32_t>(val)));
                            }
                            break;
                        case OPCODE_ISRACE:
                            if (!st.empty()) {
                                const int32_t race = st.top(); st.pop();
                                st.push(static_cast<int32_t>(cd.race & static_cast<uint32_t>(race)));
                            }
                            break;
                        case OPCODE_ISATTRIBUTE:
                            if (!st.empty()) {
                                const int32_t attr = st.top(); st.pop();
                                st.push(static_cast<int32_t>(cd.attribute & static_cast<uint32_t>(attr)));
                            }
                            break;
                        default:
                            st.push(static_cast<int32_t>(op));
                            break;
                        }
                    }
                    if (st.size() != 1 || st.top() == 0) {
                        return false;
                    }
                    if (!second_code.count(cd.code) && (cd.rule_code || (cd.type & TYPE_TOKEN))) {
                        return false;
                    }
                    return true;
                };

                std::unordered_set<uint32_t> seen_codes;
                constexpr size_t kMaxAnnounceOptions = 16;
                auto try_push_code = [&](uint32_t code) {
                    if (ctx.legal_actions.size() >= kMaxAnnounceOptions || code == 0) {
                        return;
                    }
                    if (seen_codes.count(code)) {
                        return;
                    }
                    auto it = g_env.cards.find(code);
                    if (it == g_env.cards.end()) {
                        return;
                    }
                    if (opcodes.empty() || is_declarable(it->second)) {
                        seen_codes.insert(code);
                        const uint32_t aid = static_cast<uint32_t>(ctx.legal_actions.size());
                        ctx.legal_actions.push_back(
                            {aid, "announce_card", code, 0, 0, 0, static_cast<int32_t>(code), {}, false});
                    }
                };

                // Fair Fog-of-War: only check own private zones + public opponent zones
                auto* pd = reinterpret_cast<duel*>(pduel);
                if (pd && pd->game_field && ctx.player <= 1) {
                    const uint8_t me = ctx.player;
                    const uint8_t opp = static_cast<uint8_t>(1 - me);
                    const auto& my_p = pd->game_field->player[me];
                    for (card* c : my_p.list_main) { if (c) try_push_code(c->data.code); }
                    for (card* c : my_p.list_hand) { if (c) try_push_code(c->data.code); }
                    for (card* c : my_p.list_mzone) { if (c) try_push_code(c->data.code); }
                    for (card* c : my_p.list_szone) { if (c) try_push_code(c->data.code); }
                    for (card* c : my_p.list_grave) { if (c) try_push_code(c->data.code); }
                    const auto& opp_p = pd->game_field->player[opp];
                    for (card* c : opp_p.list_mzone) { if (c && (c->current.position & POS_FACEUP)) try_push_code(c->data.code); }
                    for (card* c : opp_p.list_szone) { if (c && (c->current.position & POS_FACEUP)) try_push_code(c->data.code); }
                    for (card* c : opp_p.list_grave) { if (c) try_push_code(c->data.code); }
                    for (card* c : opp_p.list_remove) { if (c && (c->current.position & POS_FACEUP)) try_push_code(c->data.code); }
                }
                for (uint32_t staple : {14558127U, 23434538U, 10045474U, 89631139U, 46986414U}) {
                    try_push_code(staple);
                }
                if (ctx.legal_actions.empty()) {
                    for (const auto& kv : g_env.cards) {
                        if (is_declarable(kv.second)) {
                            const uint32_t code = kv.first;
                            ctx.legal_actions.push_back(
                                {0, "announce_card", code, 0, 0, 0, static_cast<int32_t>(code), {}, false});
                            break;
                        }
                    }
                }
                if (ctx.legal_actions.empty()) {
                    ctx.legal_actions.push_back({0, "announce_card", 89631139, 0, 0, 0, 89631139, {}, false});
                }
                submit_decision(ctx, "op_count=" + std::to_string(count));
                break;
            }
            case MSG_ANNOUNCE_NUMBER: {
                last_msg_name = "MSG_ANNOUNCE_NUMBER";
                DecisionContext ctx;
                ctx.type = DecisionType::AnnounceNumber;
                ctx.player = r.ReadU8();
                const uint8_t count = r.ReadU8();
                for (uint8_t i = 0; i < count; ++i) {
                    r.ReadU32();
                    ctx.legal_actions.push_back({i, "announce_number", 0, 0, 0, 0, i, {}, false});
                }
                submit_decision(ctx, "count=" + std::to_string(count));
                break;
            }
            case MSG_ROCK_PAPER_SCISSORS: {
                last_msg_name = "MSG_ROCK_PAPER_SCISSORS";
                DecisionContext ctx;
                ctx.player = r.ReadU8();
                ctx.legal_actions.push_back({0, "rock", 0, 0, 0, 0, 2, {}, false});
                submit_decision(ctx, "rps");
                break;
            }
            default:
                std::cerr << "[unhandled msg] id=" << static_cast<int>(msg)
                          << " remaining=" << r.Remaining()
                          << " turn=" << result.turns << " dec=" << result.decisions << "\n";
                r.Skip(r.Remaining());
                break;
            }
        }
    }

    if (!ended && (result.turns > cfg.max_turns || result.decisions > cfg.max_decisions)) {
        result.stall_timeout = true;
    }
    result.script_errors = g_env.script_errors - err_before;
    return result;
}

} // namespace

DuelRunner::DuelRunner(DuelConfig config)
    : config_(std::move(config)) {}

DuelRunner::~DuelRunner() {
    if (pduel_ != 0) {
        end_duel(pduel_);
        pduel_ = 0;
    }
}

DuelResult DuelRunner::RunRandomMatch(const CardIRDatabase* ir_db) {
    const uint32_t s32 = static_cast<uint32_t>(config_.seed ^ (config_.seed >> 32));
    RandomHeuristicAgent p0(s32 ^ 0xA5A5A5A5U);
    RandomHeuristicAgent p1(s32 ^ 0x5A5A5A5AU);
    return RunMatch(p0, p1, ir_db);
}

DuelResult DuelRunner::RunMatch(IDecisionAgent& p0, IDecisionAgent& p1, const CardIRDatabase* ir_db) {
    if (pduel_ != 0) {
        end_duel(pduel_);
        pduel_ = 0;
    }
    std::vector<uint32_t> m0, m1, e0, e1;
    pduel_ = config_.record_actions
                 ? CreateAndStartDuel(config_, &m0, &m1, &e0, &e1)
                 : CreateAndStartDuel(config_);
    if (pduel_ == 0) {
        DuelResult err;
        err.script_errors = 1;
        return err;
    }
    DuelResult r = DriveDuelLoop(
        pduel_, config_, p0, p1, ir_db,
        nullptr, false, 0, 0, 0, false, false);
    if (config_.record_actions) {
        r.shuffled_main0 = std::move(m0);
        r.shuffled_main1 = std::move(m1);
        r.extra0 = std::move(e0);
        r.extra1 = std::move(e1);
    }
    end_duel(pduel_);
    pduel_ = 0;
    return r;
}

DuelResult DuelRunner::ReplayExact(
    const DuelConfig& cfg,
    const std::vector<RecordedAction>& prefix_actions,
    uint8_t perspective_player,
    const CardIRDatabase* ir_db) {
    intptr_t sandbox = CreateAndStartDuel(cfg);
    if (sandbox == 0) {
        DuelResult err;
        err.script_errors = 1;
        return err;
    }
    RandomHeuristicAgent dummy0(0);
    RandomHeuristicAgent dummy1(1);
    DuelConfig replay_cfg = cfg;
    replay_cfg.record_actions = false;
    replay_cfg.fast_rollout_mode = true;
    DuelResult r = DriveDuelLoop(
        sandbox, replay_cfg, dummy0, dummy1, ir_db,
        &prefix_actions, false, perspective_player, 0, 0, false, true);
    end_duel(sandbox);
    return r;
}

DuelResult DuelRunner::SimulateFromReplay(
    const DuelConfig& cfg,
    const std::vector<RecordedAction>& prefix_actions,
    uint8_t perspective_player,
    uint32_t determinization_seed,
    uint32_t forced_first_action_index,
    bool has_forced_action,
    IDecisionAgent& p0_rollout,
    IDecisionAgent& p1_rollout,
    const CardIRDatabase* ir_db,
    const BeliefSnapshot* /*belief_hint*/,
    uint32_t forced_opp_handtrap_code) {
    intptr_t sandbox = CreateAndStartDuel(cfg);
    if (sandbox == 0) {
        DuelResult err;
        err.script_errors = 1;
        return err;
    }
    DuelConfig sim_cfg = cfg;
    sim_cfg.record_actions = false;
    sim_cfg.fast_rollout_mode = true;
    DuelResult r = DriveDuelLoop(
        sandbox, sim_cfg, p0_rollout, p1_rollout, ir_db,
        &prefix_actions, true, perspective_player, determinization_seed,
        forced_first_action_index, has_forced_action, false, 0, 0, forced_opp_handtrap_code);
    end_duel(sandbox);
    return r;
}

DuelResult DuelRunner::EvaluateAfterReplaySteps(
    const DuelConfig& cfg,
    const std::vector<RecordedAction>& prefix_actions,
    uint8_t perspective_player,
    uint32_t determinization_seed,
    uint32_t forced_first_action_index,
    uint32_t max_post_prefix_steps,
    IDecisionAgent& p0_rollout,
    IDecisionAgent& p1_rollout,
    const CardIRDatabase* ir_db,
    const BeliefSnapshot* /*belief_hint*/,
    uint32_t quiescent_extra_steps,
    uint32_t forced_opp_handtrap_code) {
    intptr_t sandbox = CreateAndStartDuel(cfg);
    if (sandbox == 0) {
        DuelResult err;
        err.script_errors = 1;
        return err;
    }
    DuelConfig sim_cfg = cfg;
    sim_cfg.record_actions = false;
    sim_cfg.fast_rollout_mode = true;
    DuelResult r = DriveDuelLoop(
        sandbox, sim_cfg, p0_rollout, p1_rollout, ir_db,
        &prefix_actions, true, perspective_player, determinization_seed,
        forced_first_action_index, true, false,
        std::max<uint32_t>(1, max_post_prefix_steps),
        quiescent_extra_steps,
        forced_opp_handtrap_code);
    end_duel(sandbox);
    return r;
}

DuelResult DuelRunner::ReplayRawResponses(
    const DuelConfig& cfg,
    const std::vector<std::vector<uint8_t>>& raw_responses,
    const ReplayDecisionCallback& cb,
    const CardIRDatabase* ir_db) {
    // External .yrp replays already store post-shuffle deck order; never re-shuffle them.
    DuelConfig replay_cfg = cfg;
    replay_cfg.shuffle_decks_on_start = false;
    replay_cfg.record_actions = false;
    replay_cfg.fast_rollout_mode = false;
    intptr_t sandbox = CreateAndStartDuel(replay_cfg);
    if (sandbox == 0) {
        DuelResult err;
        err.script_errors = 1;
        err.replay_stopped_step = 0;
        return err;
    }
    std::vector<RecordedAction> prefix;
    prefix.reserve(raw_responses.size());
    for (const auto& raw : raw_responses) {
        RecordedAction rec;
        rec.is_bytes = true;
        rec.responseb = raw;
        if (raw.size() >= 4) {
            int32_t iv = 0;
            std::memcpy(&iv, raw.data(), 4);
            rec.responsei = iv;
        }
        prefix.push_back(std::move(rec));
    }
    RandomHeuristicAgent dummy0(0);
    RandomHeuristicAgent dummy1(1);
    DuelResult r = DriveDuelLoop(
        sandbox, replay_cfg, dummy0, dummy1, ir_db,
        &prefix, false, 0, 0, 0, false, false, 0, 0, 0, &cb);
    end_duel(sandbox);
    return r;
}

DeckData LoadYdkDeck(const std::string& path) {
    return LoadYdkCached(path);
}

namespace {
bool CardHasTypeMaskForPlace(uint32_t code, uint32_t type_mask, const CardIRDatabase* ir_db) {
    if (code == 0) {
        return false;
    }
    if (ir_db) {
        if (const CardIR* ir = ir_db->Find(code)) {
            return (ir->type & type_mask) != 0;
        }
    }
    auto it = g_env.cards.find(code);
    if (it != g_env.cards.end()) {
        return (it->second.type & type_mask) != 0;
    }
    return false;
}
} // namespace

std::vector<LegalAction> BuildSelectPlaceActions(
    uint8_t player,
    uint32_t field_mask,
    const FullDuelState& state,
    bool link_summon_flow,
    const CardIRDatabase* ir_db) {
    bool has_link_risk = link_summon_flow;
    bool has_pendulum_risk = false;
    bool opp_backrow_risk_col[5] = {false, false, false, false, false};
    const uint8_t opp = static_cast<uint8_t>(1 - player);

    // Strictly FoW-safe scan: never inspect masked card codes.
    for (const auto& c : state.field_cards) {
        if (!c.is_masked && c.code != 0) {
            if ((c.location == LOCATION_MZONE || c.location == LOCATION_SZONE) &&
                (c.position & POS_FACEDOWN) == 0 &&
                CardHasTypeMaskForPlace(c.code, TYPE_LINK, ir_db)) {
                has_link_risk = true;
            }
            if (c.controller == player &&
                (c.location == LOCATION_HAND || c.location == LOCATION_EXTRA ||
                 c.location == LOCATION_MZONE || c.location == LOCATION_SZONE) &&
                CardHasTypeMaskForPlace(c.code, TYPE_PENDULUM, ir_db)) {
                has_pendulum_risk = true;
            }
        }
        if (c.controller == opp && c.location == LOCATION_SZONE && c.sequence < 5 &&
            (c.is_masked || (c.position & POS_FACEDOWN) != 0)) {
            const uint8_t my_col = static_cast<uint8_t>(4 - c.sequence);
            opp_backrow_risk_col[my_col] = true;
        }
    }

    std::vector<LegalAction> actions;
    uint32_t next_id = 0;
    auto push_slot = [&](uint8_t p, uint8_t loc, uint8_t seq) {
        actions.push_back({next_id++, "place", 0, 0, loc, seq, 0, {p, loc, seq}, true});
    };

    // 1. EMZ (LOCATION_MZONE seq 5, 6): always keep individually.
    for (uint8_t seq : {uint8_t(5), uint8_t(6)}) {
        if ((field_mask & (1U << seq)) == 0) {
            push_slot(player, LOCATION_MZONE, seq);
        }
    }

    // 2. MMZ (LOCATION_MZONE seq 0..4): center-first ordering.
    constexpr uint8_t kCenterOrder[5] = {2, 1, 3, 0, 4};
    if (has_link_risk) {
        for (uint8_t seq : kCenterOrder) {
            if ((field_mask & (1U << seq)) == 0) {
                push_slot(player, LOCATION_MZONE, seq);
            }
        }
    } else {
        bool picked_safe = false;
        bool picked_risk = false;
        for (uint8_t seq : kCenterOrder) {
            if ((field_mask & (1U << seq)) != 0) {
                continue;
            }
            if (opp_backrow_risk_col[seq]) {
                if (!picked_risk) {
                    push_slot(player, LOCATION_MZONE, seq);
                    picked_risk = true;
                }
            } else {
                if (!picked_safe) {
                    push_slot(player, LOCATION_MZONE, seq);
                    picked_safe = true;
                }
            }
        }
    }

    // 3. SZONE (LOCATION_SZONE seq 0..4): respect link & pendulum endpoints.
    if (has_link_risk) {
        for (uint8_t seq : kCenterOrder) {
            if ((field_mask & (1U << (8U + seq))) == 0) {
                push_slot(player, LOCATION_SZONE, seq);
            }
        }
    } else if (has_pendulum_risk) {
        for (uint8_t seq : {uint8_t(0), uint8_t(4)}) {
            if ((field_mask & (1U << (8U + seq))) == 0) {
                push_slot(player, LOCATION_SZONE, seq);
            }
        }
        bool picked_safe = false;
        bool picked_risk = false;
        for (uint8_t seq : {uint8_t(2), uint8_t(1), uint8_t(3)}) {
            if ((field_mask & (1U << (8U + seq))) != 0) {
                continue;
            }
            if (opp_backrow_risk_col[seq]) {
                if (!picked_risk) {
                    push_slot(player, LOCATION_SZONE, seq);
                    picked_risk = true;
                }
            } else {
                if (!picked_safe) {
                    push_slot(player, LOCATION_SZONE, seq);
                    picked_safe = true;
                }
            }
        }
    } else {
        bool picked_safe = false;
        bool picked_risk = false;
        for (uint8_t seq : kCenterOrder) {
            if ((field_mask & (1U << (8U + seq))) != 0) {
                continue;
            }
            if (opp_backrow_risk_col[seq]) {
                if (!picked_risk) {
                    push_slot(player, LOCATION_SZONE, seq);
                    picked_risk = true;
                }
            } else {
                if (!picked_safe) {
                    push_slot(player, LOCATION_SZONE, seq);
                    picked_safe = true;
                }
            }
        }
    }

    // 4. Field Zone (LOCATION_SZONE seq 5).
    if ((field_mask & (1U << 13U)) == 0) {
        push_slot(player, LOCATION_SZONE, 5);
    }

    // 5. Opponent zones (if field_mask allows selecting opponent slots).
    const uint32_t opp_bits[] = {
        16, 17, 18, 19, 20, 21, 22,
        24, 25, 26, 27, 28, 29
    };
    for (uint32_t bit : opp_bits) {
        if ((field_mask & (1U << bit)) == 0) {
            const uint32_t local = bit % 16;
            const uint8_t loc = (local < 8) ? LOCATION_MZONE : LOCATION_SZONE;
            const uint8_t seq = static_cast<uint8_t>(local % 8);
            push_slot(opp, loc, seq);
        }
    }

    if (actions.empty()) {
        push_slot(player, LOCATION_MZONE, 0);
    }
    return actions;
}

bool IsExtraDeckCard(const std::string& cdb_path, uint32_t code) {
    if (!EnsureEnvLoaded(cdb_path, g_env.script_dir.empty() ? "third_party/ygopro-scripts" : g_env.script_dir, g_env.extra_script_dir)) {
        return false;
    }
    auto it = g_env.cards.find(code);
    if (it == g_env.cards.end()) {
        return false;
    }
    constexpr uint32_t kExtraMask = TYPE_FUSION | TYPE_SYNCHRO | TYPE_XYZ | TYPE_LINK;
    return (it->second.type & kExtraMask) != 0;
}

int ApplySideDeckSwap(
    const DeckData& base_deck,
    DeckData& out_deck,
    bool going_first,
    const std::string& cdb_path,
    const CardIRDatabase* ir_db,
    int max_swaps) {
    out_deck = base_deck;
    if (out_deck.side.empty() || max_swaps <= 0) {
        return 0;
    }
    EnsureEnvLoaded(cdb_path, g_env.script_dir.empty() ? "third_party/ygopro-scripts" : g_env.script_dir, g_env.extra_script_dir);

    auto swap_zone = [&](std::vector<uint32_t>& zone, bool is_extra, int budget) -> int {
        int swaps = 0;
        while (swaps < budget) {
            int best_side_idx = -1;
            int best_side_score = -1000;
            for (size_t i = 0; i < out_deck.side.size(); ++i) {
                const uint32_t scode = out_deck.side[i];
                if (IsExtraDeckCard(cdb_path, scode) != is_extra) {
                    continue;
                }
                const int sc = ScoreSideCardForTurn(scode, going_first, is_extra, ir_db);
                if (sc > best_side_score) {
                    best_side_score = sc;
                    best_side_idx = static_cast<int>(i);
                }
            }
            if (best_side_idx < 0) {
                break;
            }
            int worst_zone_idx = -1;
            int worst_zone_score = 1000;
            for (size_t j = 0; j < zone.size(); ++j) {
                const uint32_t zcode = zone[j];
                if (zcode == out_deck.side[static_cast<size_t>(best_side_idx)]) {
                    continue;
                }
                if (IsExtraDeckCard(cdb_path, zcode) != is_extra) {
                    continue;
                }
                const int zc = ScoreSideCardForTurn(zcode, going_first, is_extra, ir_db);
                if (zc < worst_zone_score) {
                    worst_zone_score = zc;
                    worst_zone_idx = static_cast<int>(j);
                }
            }
            if (worst_zone_idx < 0 || best_side_score <= worst_zone_score) {
                break;
            }
            std::swap(zone[static_cast<size_t>(worst_zone_idx)], out_deck.side[static_cast<size_t>(best_side_idx)]);
            ++swaps;
        }
        return swaps;
    };

    const int main_swaps = swap_zone(out_deck.main, false, max_swaps);
    const int extra_swaps = swap_zone(out_deck.extra, true, max_swaps - main_swaps);
    return main_swaps + extra_swaps;
}

} // namespace ygo_ai
