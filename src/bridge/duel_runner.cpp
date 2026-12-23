#include "bridge/duel_runner.h"
#include "bridge/random_agent.h"

#include "card_data.h"
#include "common.h"
#include "ocgapi.h"
#include <sqlite3.h>

#include <algorithm>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <unordered_map>
#include <vector>

namespace ygo_ai {

namespace {

struct CoreEnv {
    std::unordered_map<uint32_t, card_data> cards;
    std::string script_dir;
    std::vector<uint8_t> script_buf;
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
    std::string full_path = g_env.script_dir + "/" + rel;
    std::ifstream ifs(full_path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        *len = 0;
        return nullptr;
    }
    auto size = ifs.tellg();
    if (size <= 0) {
        *len = 0;
        return nullptr;
    }
    g_env.script_buf.resize(static_cast<size_t>(size));
    ifs.seekg(0, std::ios::beg);
    ifs.read(reinterpret_cast<char*>(g_env.script_buf.data()), size);
    *len = static_cast<int>(g_env.script_buf.size());
    return g_env.script_buf.data();
}

uint32_t MessageHandlerCallback(intptr_t pduel, uint32_t msg_type) {
    (void)msg_type;
    char msg_buf[1024]{};
    get_log_message(pduel, msg_buf);
    ++g_env.script_errors;
    std::cerr << "[ocgcore error] " << msg_buf << "\n";
    return 0;
}

bool EnsureEnvLoaded(const std::string& cdb_path, const std::string& script_dir) {
    g_env.script_dir = script_dir;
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

struct DeckData {
    std::vector<uint32_t> main;
    std::vector<uint32_t> extra;
};

DeckData LoadYdk(const std::string& path) {
    DeckData d;
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        return d;
    }
    std::string line;
    int section = 0; // 1 = main, 2 = extra, 3 = side
    while (std::getline(ifs, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (line.empty()) {
            continue;
        }
        if (line == "#main") {
            section = 1;
            continue;
        }
        if (line == "#extra") {
            section = 2;
            continue;
        }
        if (line == "!side") {
            section = 3;
            continue;
        }
        if (line[0] == '#') {
            continue;
        }
        uint32_t code = 0;
        try {
            code = static_cast<uint32_t>(std::stoul(line));
        } catch (...) {
            continue;
        }
        if (section == 1) {
            d.main.push_back(code);
        } else if (section == 2) {
            d.extra.push_back(code);
        }
    }
    return d;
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
    int32_t ReadI32() {
        int32_t v = 0;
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

void SkipCardLoc(BufReader& r) {
    r.Skip(7); // code(4) + con(1) + loc(1) + seq(1)
}

void SkipInfoLoc(BufReader& r) {
    r.Skip(4); // con(1) + loc(1) + seq(1) + pos(1)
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

DuelResult DuelRunner::RunRandomMatch() {
    RandomHeuristicAgent p0(config_.seed ^ 0xA5A5A5A5U);
    RandomHeuristicAgent p1(config_.seed ^ 0x5A5A5A5AU);
    return RunMatch(p0, p1);
}

DuelResult DuelRunner::RunMatch(IDecisionAgent& p0, IDecisionAgent& p1) {
    DuelResult result;

    if (!EnsureEnvLoaded(config_.cdb_path, config_.script_dir)) {
        result.script_errors = 1;
        return result;
    }

    set_card_reader(CardReaderCallback);
    set_script_reader(ScriptReaderCallback);
    set_message_handler(MessageHandlerCallback);

    const uint32_t err_before = g_env.script_errors;

    const DeckData d0 = LoadYdk(config_.deck0_path);
    const DeckData d1 = LoadYdk(config_.deck1_path);
    if (d0.main.empty() || d1.main.empty()) {
        result.script_errors = 1;
        return result;
    }

    if (pduel_ != 0) {
        end_duel(pduel_);
        pduel_ = 0;
    }

    pduel_ = create_duel(config_.seed);
    if (pduel_ == 0) {
        result.script_errors = 1;
        return result;
    }

    set_player_info(pduel_, 0, 8000, 5, 1);
    set_player_info(pduel_, 1, 8000, 5, 1);

    for (auto it = d0.main.rbegin(); it != d0.main.rend(); ++it) {
        new_card(pduel_, *it, 0, 0, LOCATION_DECK, 0, POS_FACEDOWN_DEFENSE);
    }
    for (auto it = d0.extra.rbegin(); it != d0.extra.rend(); ++it) {
        new_card(pduel_, *it, 0, 0, LOCATION_EXTRA, 0, POS_FACEDOWN_DEFENSE);
    }
    for (auto it = d1.main.rbegin(); it != d1.main.rend(); ++it) {
        new_card(pduel_, *it, 1, 1, LOCATION_DECK, 0, POS_FACEDOWN_DEFENSE);
    }
    for (auto it = d1.extra.rbegin(); it != d1.extra.rend(); ++it) {
        new_card(pduel_, *it, 1, 1, LOCATION_EXTRA, 0, POS_FACEDOWN_DEFENSE);
    }

    start_duel(pduel_, 5 << 16); // Master Rule 2020

    std::vector<uint8_t> msg_buf(0x20000);
    bool ended = false;
    std::string last_msg_name;

    while (!ended && result.turns <= config_.max_turns && result.decisions <= config_.max_decisions) {
        const uint32_t res = process(pduel_);
        const int32_t len = static_cast<int32_t>(res & PROCESSOR_BUFFER_LEN);
        if (len <= 0) {
            if (res & PROCESSOR_END) {
                break;
            }
            continue;
        }
        const int32_t got = get_message(pduel_, msg_buf.data());
        BufReader r(msg_buf.data(), got);

        while (r.Remaining() > 0 && !ended) {
            const uint8_t msg = r.ReadU8();
            auto submit_decision = [&](DecisionContext& ctx) {
                ctx.state = ExportFullState(pduel_, ctx.player);
                result.fog_of_war_violations += CheckFogOfWar(ctx.state);
                if (!result.has_sample_state && result.decisions == 2) {
                    result.sample_state = ctx.state;
                    result.has_sample_state = true;
                    result.sample_context = ctx;
                    result.has_sample_context = true;
                }
                IDecisionAgent& agent = (ctx.player == 0) ? p0 : p1;
                uint32_t idx = 0;
                if (!ctx.legal_actions.empty()) {
                    idx = agent.ChooseActionIndex(ctx);
                    if (idx >= ctx.legal_actions.size()) {
                        idx = 0;
                    }
                    const LegalAction& act = ctx.legal_actions[idx];
                    if (ctx.type == DecisionType::SelectChain) {
                        TimingWindowEvent evt;
                        evt.turn_count = ctx.state.turn_count;
                        evt.phase = ctx.state.phase;
                        evt.window_player = ctx.player;
                        evt.had_optional_chain = ctx.cancelable;
                        evt.player_activated = (act.category != "cancel");
                        evt.last_chain_code = ctx.state.current_chain.empty()
                                                  ? 0
                                                  : ctx.state.current_chain.back().code;
                        result.timing_events.push_back(evt);
                    }
                    if (act.is_bytes_response) {
                        uint8_t resp_buf[512]{};
                        const size_t n = std::min(act.raw_responseb.size(), sizeof(resp_buf));
                        if (n > 0) {
                            std::memcpy(resp_buf, act.raw_responseb.data(), n);
                        }
                        set_responseb(pduel_, resp_buf);
                    } else {
                        set_responsei(pduel_, act.raw_responsei);
                    }
                }
                ++result.decisions;
            };

            switch (msg) {
            case MSG_RETRY:
                ++result.retry_count;
                result.last_retry_msg = last_msg_name;
                std::cerr << "[retry] turn=" << result.turns << " dec=" << result.decisions
                          << " last_msg=" << last_msg_name << "\n";
                ended = true;
                break;
            case MSG_WIN: {
                const uint8_t winner = r.ReadU8();
                r.ReadU8(); // reason
                result.winner = (winner == 0 || winner == 1) ? static_cast<int>(winner) : -1;
                ended = true;
                break;
            }
            case MSG_HINT:
                r.Skip(6); // type(1) + player(1) + data(4)
                break;
            case MSG_NEW_TURN:
                r.ReadU8();
                ++result.turns;
                break;
            case MSG_NEW_PHASE:
                r.ReadU16();
                break;
            case MSG_DRAW: {
                r.ReadU8();
                const uint8_t count = r.ReadU8();
                r.Skip(4 * count);
                break;
            }
            case MSG_SHUFFLE_DECK:
                r.ReadU8();
                break;
            case MSG_SHUFFLE_HAND: {
                r.ReadU8();
                const uint8_t count = r.ReadU8();
                r.Skip(4 * count);
                break;
            }
            case MSG_SHUFFLE_EXTRA: {
                r.ReadU8();
                const uint8_t count = r.ReadU8();
                r.Skip(4 * count);
                break;
            }
            case MSG_MOVE:
                r.Skip(16); // code(4)+prev(4)+curr(4)+reason(4)
                break;
            case MSG_POS_CHANGE:
                r.Skip(9); // code(4)+con(1)+loc(1)+seq(1)+prev_pos(1)+curr_pos(1)
                break;
            case MSG_SET:
                r.Skip(8); // code(4)+loc_info(4)
                break;
            case MSG_SWAP:
                r.Skip(16);
                break;
            case MSG_FIELD_DISABLED:
                r.Skip(4);
                break;
            case MSG_SUMMONING:
            case MSG_SPSUMMONING:
            case MSG_FLIPSUMMONING:
                r.Skip(8);
                break;
            case MSG_SUMMONED:
            case MSG_SPSUMMONED:
            case MSG_FLIPSUMMONED:
                break;
            case MSG_CHAINING:
                r.Skip(16);
                break;
            case MSG_CHAINED:
            case MSG_CHAIN_SOLVING:
            case MSG_CHAIN_SOLVED:
            case MSG_CHAIN_NEGATED:
            case MSG_CHAIN_DISABLED:
                r.Skip(1);
                break;
            case MSG_CHAIN_END:
                break;
            case MSG_DAMAGE:
            case MSG_RECOVER:
            case MSG_LPUPDATE:
            case MSG_PAY_LPCOST:
                r.Skip(5);
                break;
            case MSG_ATTACK:
                r.Skip(8);
                break;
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
            case MSG_CONFIRM_EXTRATOP:
            case MSG_CONFIRM_CARDS: {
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
                        r.ReadU8(); // con
                        const uint8_t loc = r.ReadU8();
                        const uint8_t seq = r.ReadU8();
                        const uint32_t desc = has_desc ? r.ReadU32() : 0;
                        LegalAction a;
                        a.action_id = id++;
                        a.category = cat;
                        a.card_code = code;
                        a.location = loc;
                        a.sequence = seq;
                        a.desc_id = desc;
                        a.raw_responsei = (static_cast<int32_t>(i) << 16) | cmd_type;
                        ctx.legal_actions.push_back(std::move(a));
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
                r.ReadU8(); // can_shuffle
                if (to_bp) {
                    LegalAction a;
                    a.action_id = id++;
                    a.category = "to_bp";
                    a.raw_responsei = 6;
                    ctx.legal_actions.push_back(std::move(a));
                }
                if (to_ep) {
                    LegalAction a;
                    a.action_id = id++;
                    a.category = "to_ep";
                    a.raw_responsei = 7;
                    ctx.legal_actions.push_back(std::move(a));
                }
                submit_decision(ctx);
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
                    r.ReadU8(); // con
                    const uint8_t loc = r.ReadU8();
                    const uint8_t seq = r.ReadU8();
                    const uint32_t desc = r.ReadU32();
                    LegalAction a;
                    a.action_id = id++;
                    a.category = "activate";
                    a.card_code = code;
                    a.location = loc;
                    a.sequence = seq;
                    a.desc_id = desc;
                    a.raw_responsei = (static_cast<int32_t>(i) << 16) | 0;
                    ctx.legal_actions.push_back(std::move(a));
                }
                const uint8_t atk_count = r.ReadU8();
                for (uint8_t i = 0; i < atk_count; ++i) {
                    const uint32_t code = r.ReadU32();
                    r.ReadU8(); // con
                    const uint8_t loc = r.ReadU8();
                    const uint8_t seq = r.ReadU8();
                    r.ReadU8(); // diratt
                    LegalAction a;
                    a.action_id = id++;
                    a.category = "attack";
                    a.card_code = code;
                    a.location = loc;
                    a.sequence = seq;
                    a.raw_responsei = (static_cast<int32_t>(i) << 16) | 1;
                    ctx.legal_actions.push_back(std::move(a));
                }
                const uint8_t to_m2 = r.ReadU8();
                const uint8_t to_ep = r.ReadU8();
                if (to_m2) {
                    LegalAction a;
                    a.action_id = id++;
                    a.category = "to_m2";
                    a.raw_responsei = 2;
                    ctx.legal_actions.push_back(std::move(a));
                }
                if (to_ep) {
                    LegalAction a;
                    a.action_id = id++;
                    a.category = "to_ep";
                    a.raw_responsei = 3;
                    ctx.legal_actions.push_back(std::move(a));
                }
                submit_decision(ctx);
                break;
            }
            case MSG_SELECT_CHAIN: {
                last_msg_name = "MSG_SELECT_CHAIN";
                ++result.chain_windows;
                DecisionContext ctx;
                ctx.type = DecisionType::SelectChain;
                ctx.player = r.ReadU8();
                const uint8_t count = r.ReadU8();
                r.ReadU8(); // specount
                r.Skip(8); // hint0(4) + hint1(4)
                bool any_forced = false;
                uint32_t id = 0;
                for (uint8_t i = 0; i < count; ++i) {
                    r.ReadU8(); // edesc
                    const uint8_t forced = r.ReadU8();
                    if (forced != 0) {
                        any_forced = true;
                    }
                    const uint32_t code = r.ReadU32();
                    r.ReadU8(); // con
                    const uint8_t loc = r.ReadU8();
                    const uint8_t seq = r.ReadU8();
                    r.ReadU8(); // subseq
                    const uint32_t desc = r.ReadU32();
                    LegalAction a;
                    a.action_id = id++;
                    a.category = "chain";
                    a.card_code = code;
                    a.location = loc;
                    a.sequence = seq;
                    a.desc_id = desc;
                    a.raw_responsei = static_cast<int32_t>(i);
                    ctx.legal_actions.push_back(std::move(a));
                }
                ctx.cancelable = !any_forced;
                if (!any_forced) {
                    LegalAction cancel;
                    cancel.action_id = id++;
                    cancel.category = "cancel";
                    cancel.raw_responsei = -1;
                    ctx.legal_actions.push_back(std::move(cancel));
                }
                submit_decision(ctx);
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
                LegalAction yes{0, "yes", code, desc, 0, 0, 1, {}, false};
                LegalAction no{1, "no", code, desc, 0, 0, 0, {}, false};
                ctx.legal_actions = {yes, no};
                submit_decision(ctx);
                break;
            }
            case MSG_SELECT_YESNO: {
                last_msg_name = "MSG_SELECT_YESNO";
                DecisionContext ctx;
                ctx.type = DecisionType::SelectYesNo;
                ctx.player = r.ReadU8();
                const uint32_t desc = r.ReadU32();
                LegalAction yes{0, "yes", 0, desc, 0, 0, 1, {}, false};
                LegalAction no{1, "no", 0, desc, 0, 0, 0, {}, false};
                ctx.legal_actions = {yes, no};
                submit_decision(ctx);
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
                    ctx.legal_actions.push_back({i, "option", 0, desc, 0, 0, i, {}, false});
                }
                submit_decision(ctx);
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
                codes.reserve(count);
                for (uint8_t i = 0; i < count; ++i) {
                    const uint32_t code = r.ReadU32();
                    r.ReadU32(); // select_info_location
                    codes.push_back(code);
                }
                const uint32_t min_sel = std::max<uint32_t>(1, ctx.min_select);
                if (min_sel == 1) {
                    for (uint8_t i = 0; i < count; ++i) {
                        std::vector<uint8_t> resp = {1, i};
                        ctx.legal_actions.push_back({i, "select_card", codes[i], 0, 0, i, 0, std::move(resp), true});
                    }
                } else {
                    const uint8_t pick = static_cast<uint8_t>(std::min<uint32_t>(min_sel, count));
                    std::vector<uint8_t> resp;
                    resp.push_back(pick);
                    for (uint8_t i = 0; i < pick; ++i) {
                        resp.push_back(i);
                    }
                    ctx.legal_actions.push_back({0, "select_cards", 0, 0, 0, 0, 0, std::move(resp), true});
                }
                if (ctx.cancelable) {
                    ctx.legal_actions.push_back({static_cast<uint32_t>(ctx.legal_actions.size()), "cancel", 0, 0, 0, 0, -1, {}, false});
                }
                submit_decision(ctx);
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
                std::vector<uint8_t> weights;
                weights.reserve(count);
                for (uint8_t i = 0; i < count; ++i) {
                    r.ReadU32(); // code
                    r.Skip(3);   // con, loc, seq
                    const uint8_t release_param = r.ReadU8();
                    weights.push_back(static_cast<uint8_t>(std::max<uint8_t>(1, release_param & 0xffU)));
                }
                std::vector<uint8_t> picked;
                uint32_t sum = 0;
                for (uint8_t i = 0; i < count && sum < ctx.min_select; ++i) {
                    picked.push_back(i);
                    sum += weights[i];
                }
                if (picked.empty() && count > 0) {
                    picked.push_back(0);
                }
                std::vector<uint8_t> resp;
                resp.push_back(static_cast<uint8_t>(picked.size()));
                for (uint8_t idx : picked) {
                    resp.push_back(idx);
                }
                ctx.legal_actions.push_back({0, "select_tribute", 0, 0, 0, 0, 0, std::move(resp), true});
                if (ctx.cancelable) {
                    ctx.legal_actions.push_back({1, "cancel", 0, 0, 0, 0, -1, {}, false});
                }
                submit_decision(ctx);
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
                submit_decision(ctx);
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
                uint8_t target_p = ctx.player;
                uint8_t target_loc = LOCATION_MZONE;
                uint8_t target_seq = 0;
                bool found = false;
                for (int bit = 0; bit < 32 && !found; ++bit) {
                    if (((field_mask >> bit) & 1U) == 0) {
                        if (bit < 7) {
                            target_p = ctx.player;
                            target_loc = LOCATION_MZONE;
                            target_seq = static_cast<uint8_t>(bit);
                            found = true;
                        } else if (bit >= 8 && bit < 13) {
                            target_p = ctx.player;
                            target_loc = LOCATION_SZONE;
                            target_seq = static_cast<uint8_t>(bit - 8);
                            found = true;
                        }
                    }
                }
                std::vector<uint8_t> resp;
                for (uint8_t i = 0; i < std::max<uint8_t>(1, count); ++i) {
                    resp.push_back(target_p);
                    resp.push_back(target_loc);
                    resp.push_back(target_seq);
                }
                ctx.legal_actions.push_back({0, "place", 0, 0, target_loc, target_seq, 0, resp, true});
                submit_decision(ctx);
                break;
            }
            case MSG_SELECT_UNSELECT_CARD: {
                last_msg_name = "MSG_SELECT_UNSELECT_CARD";
                DecisionContext ctx;
                ctx.type = DecisionType::SelectUnselectCard;
                ctx.player = r.ReadU8();
                const uint8_t finishable = r.ReadU8();
                const uint8_t cancelable = r.ReadU8();
                r.Skip(2); // min + max
                const uint8_t sel_count = r.ReadU8();
                for (uint8_t i = 0; i < sel_count; ++i) {
                    SkipCardLoc(r);
                    r.ReadU8();
                }
                const uint8_t unsel_count = r.ReadU8();
                for (uint8_t i = 0; i < unsel_count; ++i) {
                    SkipCardLoc(r);
                    r.ReadU8();
                }
                if (finishable || cancelable) {
                    ctx.legal_actions.push_back({0, "finish", 0, 0, 0, 0, -1, {}, false});
                } else {
                    std::vector<uint8_t> resp = {1, 0};
                    ctx.legal_actions.push_back({0, "pick", 0, 0, 0, 0, 0, resp, true});
                }
                submit_decision(ctx);
                break;
            }
            case MSG_SORT_CARD: {
                last_msg_name = "MSG_SORT_CARD";
                DecisionContext ctx;
                ctx.type = DecisionType::SortCard;
                ctx.player = r.ReadU8();
                const uint8_t count = r.ReadU8();
                for (uint8_t i = 0; i < count; ++i) {
                    r.Skip(8);
                }
                ctx.legal_actions.push_back({0, "keep_order", 0, 0, 0, 0, -1, {}, false});
                submit_decision(ctx);
                break;
            }
            default:
                // Unknown or unparsed message in tail: abort packet safely
                r.Skip(r.Remaining());
                break;
            }
        }
    }

    result.script_errors = g_env.script_errors - err_before;
    end_duel(pduel_);
    pduel_ = 0;
    return result;
}

} // namespace ygo_ai
