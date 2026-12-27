#include "decision/onnx_pv_agent.h"

#include "common.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <string>
#include <vector>

#ifdef YGO_HAS_ONNXRUNTIME
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#define ORT_API_MANUAL_INIT
#endif
#include <onnxruntime_cxx_api.h>
#endif

namespace ygo_ai {

namespace {

uint64_t Fnv1aMix(uint64_t h, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        h ^= (v & 0xFFULL);
        h *= 1099511628211ULL;
        v >>= 8;
    }
    return h;
}

uint64_t Fnv1aMixStr(uint64_t h, const std::string& s) {
    for (unsigned char ch : s) {
        h ^= static_cast<uint64_t>(ch);
        h *= 1099511628211ULL;
    }
    h ^= 0xFFULL;
    h *= 1099511628211ULL;
    return h;
}

uint32_t Xorshift32(uint32_t& state) {
    if (state == 0) {
        state = 0x9E3779B9U;
    }
    uint32_t x = state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    state = x;
    return x;
}

uint32_t SampleFromLogits(const std::vector<float>& logits, float temperature, uint32_t& rng_state) {
    if (logits.empty()) {
        return 0;
    }
    if (logits.size() == 1 || temperature <= 1e-5f) {
        uint32_t best = 0;
        float best_v = logits[0];
        for (uint32_t i = 1; i < static_cast<uint32_t>(logits.size()); ++i) {
            if (logits[i] > best_v) {
                best_v = logits[i];
                best = i;
            }
        }
        return best;
    }

    float max_l = logits[0];
    for (float v : logits) {
        if (std::isfinite(v) && v > max_l) {
            max_l = v;
        }
    }
    std::vector<double> probs(logits.size(), 0.0);
    double sum = 0.0;
    const double inv_t = 1.0 / static_cast<double>(temperature);
    for (size_t i = 0; i < logits.size(); ++i) {
        const double shifted = (static_cast<double>(logits[i]) - static_cast<double>(max_l)) * inv_t;
        const double p = (std::isfinite(shifted) && shifted > -60.0) ? std::exp(shifted) : 0.0;
        probs[i] = p;
        sum += p;
    }
    if (!(sum > 0.0) || !std::isfinite(sum)) {
        return 0;
    }
    const double u = (static_cast<double>(Xorshift32(rng_state)) / 4294967296.0) * sum;
    double acc = 0.0;
    for (size_t i = 0; i < probs.size(); ++i) {
        acc += probs[i];
        if (u <= acc) {
            return static_cast<uint32_t>(i);
        }
    }
    return static_cast<uint32_t>(probs.size() - 1);
}

// M19.1: Zero-dependency IEEE-754 float16 -> float32 decoder & shared binary lookup cache
float HalfToFloat(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000U) << 16;
    const uint32_t exp = (h >> 10) & 0x1FU;
    const uint32_t mant = h & 0x03FFU;
    uint32_t f_bits = 0U;
    if (exp == 0U) {
        if (mant == 0U) {
            f_bits = sign;
        } else {
            uint32_t e = 127U - 14U;
            uint32_t m = mant;
            while ((m & 0x0400U) == 0U) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFU;
            f_bits = sign | (e << 23) | (m << 13);
        }
    } else if (exp == 31U) {
        f_bits = sign | 0x7F800000U | (mant << 13);
    } else {
        f_bits = sign | ((exp + (127U - 15U)) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &f_bits, sizeof(float));
    return std::isfinite(out) ? out : 0.0f;
}

class CardTextEmbBinCache {
public:
    static const CardTextEmbBinCache& Instance() {
        static std::once_flag flag;
        static CardTextEmbBinCache inst;
        std::call_once(flag, []() { inst.LoadDefault(); });
        return inst;
    }

    bool Loaded() const { return !card_ids_.empty() && dim_ > 0; }
    size_t Dim() const { return dim_; }

    void FillVector(uint32_t card_code, float* dst, size_t dst_dim) const {
        const uint32_t masked = card_code & 0x7FFFFFFFU;
        if (masked == 0U || masked > 0x7FFFFFFFU || card_ids_.empty() || dim_ == 0) {
            std::fill_n(dst, dst_dim, 0.0f);
            return;
        }
        const int32_t key = static_cast<int32_t>(masked);
        const auto it = std::lower_bound(card_ids_.begin(), card_ids_.end(), key);
        if (it == card_ids_.end() || *it != key) {
            std::fill_n(dst, dst_dim, 0.0f);
            return;
        }
        const size_t row = static_cast<size_t>(it - card_ids_.begin());
        const size_t copy_d = std::min<size_t>(dim_, dst_dim);
        std::copy_n(embs_.data() + row * dim_, copy_d, dst);
        if (copy_d < dst_dim) {
            std::fill(dst + copy_d, dst + dst_dim, 0.0f);
        }
    }

private:
    void LoadDefault() {
        const std::array<std::string, 3> candidates = {
            "data/cache/card_text_emb.bin",
            "../data/cache/card_text_emb.bin",
            "ygo-duel-ai/data/cache/card_text_emb.bin"
        };
        for (const auto& p : candidates) {
            if (TryLoad(p)) {
                return;
            }
        }
    }

    bool TryLoad(const std::string& path) {
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) {
            return false;
        }
        char magic[4] = {};
        uint32_t version = 0, dim = 0, count = 0;
        ifs.read(magic, 4);
        ifs.read(reinterpret_cast<char*>(&version), 4);
        ifs.read(reinterpret_cast<char*>(&dim), 4);
        ifs.read(reinterpret_cast<char*>(&count), 4);
        if (!ifs || std::memcmp(magic, "YGTE", 4) != 0 || version != 1U || dim == 0U || dim > 512U || count == 0U) {
            return false;
        }
        std::vector<int32_t> cids(count);
        ifs.read(reinterpret_cast<char*>(cids.data()), static_cast<std::streamsize>(count) * 4);
        std::vector<uint16_t> raw(static_cast<size_t>(count) * dim);
        ifs.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(raw.size()) * 2);
        if (!ifs) {
            return false;
        }
        std::vector<float> decoded(raw.size());
        for (size_t i = 0; i < raw.size(); ++i) {
            decoded[i] = HalfToFloat(raw[i]);
        }
        card_ids_ = std::move(cids);
        embs_ = std::move(decoded);
        dim_ = static_cast<size_t>(dim);
        return true;
    }

    std::vector<int32_t> card_ids_;
    std::vector<float> embs_;
    size_t dim_ = 0;
};

} // namespace

LoopSuppressor::LoopSuppressor(size_t window_size)
    : window_size_(std::max<size_t>(4, window_size)) {}

void LoopSuppressor::Reset() {
    history_.clear();
    counts_.clear();
}

uint64_t LoopSuppressor::ComputeSignature(const DecisionContext& ctx, const LegalAction& action) const {
    uint32_t my_hand_count = 0;
    uint32_t field_count = 0;
    const uint8_t me = ctx.state.perspective_player;
    for (const auto& c : ctx.state.field_cards) {
        if (c.controller == me && c.location == LOCATION_HAND) {
            ++my_hand_count;
        }
        if (c.location == LOCATION_MZONE || c.location == LOCATION_SZONE) {
            ++field_count;
        }
    }

    uint64_t h = 14695981039346656037ULL;
    h = Fnv1aMix(h, static_cast<uint64_t>(ctx.state.turn_count));
    h = Fnv1aMix(h, static_cast<uint64_t>(ctx.state.phase));
    h = Fnv1aMix(h, static_cast<uint64_t>(ctx.state.lp[0]));
    h = Fnv1aMix(h, static_cast<uint64_t>(ctx.state.lp[1]));
    h = Fnv1aMix(h, static_cast<uint64_t>(my_hand_count));
    h = Fnv1aMix(h, static_cast<uint64_t>(field_count));
    h = Fnv1aMix(h, static_cast<uint64_t>(ctx.type));
    h = Fnv1aMixStr(h, action.category);
    h = Fnv1aMix(h, static_cast<uint64_t>(action.card_code));
    return h;
}

uint32_t LoopSuppressor::CountRecent(uint64_t sig) const {
    auto it = counts_.find(sig);
    return (it == counts_.end()) ? 0U : it->second;
}

bool LoopSuppressor::ApplyPenalties(const DecisionContext& ctx, std::vector<float>& logits) const {
    if (ctx.legal_actions.size() <= 1 || logits.size() != ctx.legal_actions.size()) {
        return false;
    }
    bool modified = false;
    for (size_t i = 0; i < logits.size(); ++i) {
        const uint64_t sig = ComputeSignature(ctx, ctx.legal_actions[i]);
        const uint32_t cnt = CountRecent(sig);
        if (cnt >= 4) {
            logits[i] -= 1e6f;
            modified = true;
        } else if (cnt >= 2) {
            logits[i] -= 2.5f * static_cast<float>(cnt - 1);
            modified = true;
        }
    }
    return modified;
}

void LoopSuppressor::Record(const DecisionContext& ctx, const LegalAction& action) {
    const uint64_t sig = ComputeSignature(ctx, action);
    history_.push_back(sig);
    ++counts_[sig];
    while (history_.size() > window_size_) {
        const uint64_t old = history_.front();
        history_.pop_front();
        auto it = counts_.find(old);
        if (it != counts_.end()) {
            if (it->second <= 1) {
                counts_.erase(it);
            } else {
                --it->second;
            }
        }
    }
}

struct OnnxPolicyValueModel::Impl {
#ifdef YGO_HAS_ONNXRUNTIME
    std::unique_ptr<Ort::Env> env;
    std::unique_ptr<Ort::MemoryInfo> mem_info;
    std::unique_ptr<Ort::Session> session;
    bool loaded = false;

    static bool EnsureApiInit(std::string* err_msg) {
#ifdef _WIN32
        static bool initialized = false;
        static std::string init_err;
        if (initialized) {
            return true;
        }
        if (!init_err.empty()) {
            if (err_msg) *err_msg = init_err;
            return false;
        }
        // Locate onnxruntime.dll next to executable first, then repo external/onnxruntime/lib
        wchar_t exe_buf[MAX_PATH]{};
        const DWORD exe_len = GetModuleFileNameW(nullptr, exe_buf, MAX_PATH);
        std::vector<std::wstring> candidates;
        if (exe_len > 0 && exe_len < MAX_PATH) {
            const std::filesystem::path exe_dir = std::filesystem::path(exe_buf).parent_path();
            candidates.push_back((exe_dir / L"onnxruntime.dll").wstring());
        }
        candidates.push_back(std::filesystem::path("external/onnxruntime/lib/onnxruntime.dll").wstring());
        candidates.push_back(L"onnxruntime.dll");

        HMODULE mod = nullptr;
        for (const auto& cand : candidates) {
            mod = LoadLibraryW(cand.c_str());
            if (mod) {
                break;
            }
        }
        if (!mod) {
            init_err = "Failed to LoadLibraryW(onnxruntime.dll)";
            if (err_msg) *err_msg = init_err;
            return false;
        }
        using GetApiBaseFn = const OrtApiBase*(ORT_API_CALL*)();
        auto get_api_base = reinterpret_cast<GetApiBaseFn>(
            reinterpret_cast<void*>(GetProcAddress(mod, "OrtGetApiBase")));
        if (!get_api_base) {
            init_err = "OrtGetApiBase not found in onnxruntime.dll";
            if (err_msg) *err_msg = init_err;
            return false;
        }
        const OrtApiBase* base = get_api_base();
        const OrtApi* api = base ? base->GetApi(ORT_API_VERSION) : nullptr;
        if (!api) {
            init_err = "OrtApi version mismatch";
            if (err_msg) *err_msg = init_err;
            return false;
        }
        Ort::InitApi(api);
        initialized = true;
        return true;
#else
        (void)err_msg;
        return true;
#endif
    }
#endif
};

OnnxPolicyValueModel::OnnxPolicyValueModel()
    : impl_(std::make_unique<Impl>()) {}

OnnxPolicyValueModel::~OnnxPolicyValueModel() = default;

bool OnnxPolicyValueModel::IsCompiledWithOnnxRuntime() {
#ifdef YGO_HAS_ONNXRUNTIME
    return true;
#else
    return false;
#endif
}

bool OnnxPolicyValueModel::IsLoaded() const {
#ifdef YGO_HAS_ONNXRUNTIME
    return impl_ && impl_->loaded && impl_->session != nullptr;
#else
    return false;
#endif
}

bool OnnxPolicyValueModel::Load(const std::string& model_path, std::string* err_msg) {
#ifdef YGO_HAS_ONNXRUNTIME
    try {
        if (!Impl::EnsureApiInit(err_msg)) {
            return false;
        }
        if (!impl_->env) {
            impl_->env = std::make_unique<Ort::Env>(ORT_LOGGING_LEVEL_ERROR, "ygo_duel_ai");
        }
        if (!impl_->mem_info) {
            impl_->mem_info = std::make_unique<Ort::MemoryInfo>(
                Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault));
        }

        Ort::SessionOptions session_opts;
        session_opts.SetIntraOpNumThreads(1);
        session_opts.SetInterOpNumThreads(1);
        session_opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

        const std::filesystem::path p(model_path);
        if (!std::filesystem::exists(p)) {
            if (err_msg) {
                *err_msg = "ONNX model not found: " + model_path;
            }
            return false;
        }
#ifdef _WIN32
        const std::wstring wp = p.wstring();
        impl_->session = std::make_unique<Ort::Session>(*impl_->env, wp.c_str(), session_opts);
#else
        const std::string sp = p.string();
        impl_->session = std::make_unique<Ort::Session>(*impl_->env, sp.c_str(), session_opts);
#endif
        // Auto-detect ONNX input signature for seamless v1 (32), v2 (48), v3 (64), and M13 v4 (80/49/36) compatibility
        expected_global_dim_ = 32;
        expected_entity_dim_ = 48;
        expected_action_dim_ = 32;
        expected_card_text_dim_ = 64;
        has_history_input_ = false;
        has_card_text_input_ = false;
        bool saw_history = false;
        bool saw_history_mask = false;
        bool saw_ent_text = false;
        bool saw_act_text = false;
        Ort::AllocatorWithDefaultOptions allocator;
        const size_t n_inputs = impl_->session->GetInputCount();
        for (size_t i = 0; i < n_inputs; ++i) {
            auto name_alloc = impl_->session->GetInputNameAllocated(i, allocator);
            const std::string in_name = name_alloc.get() ? std::string(name_alloc.get()) : std::string();
            if (in_name == "global") {
                const auto ti = impl_->session->GetInputTypeInfo(i);
                const auto si = ti.GetTensorTypeAndShapeInfo();
                const auto shape = si.GetShape();
                if (shape.size() >= 2 && shape[1] > 0) {
                    expected_global_dim_ = static_cast<size_t>(shape[1]);
                }
            } else if (in_name == "entities") {
                const auto ti = impl_->session->GetInputTypeInfo(i);
                const auto si = ti.GetTensorTypeAndShapeInfo();
                const auto shape = si.GetShape();
                if (shape.size() >= 3 && shape[2] > 0) {
                    expected_entity_dim_ = static_cast<size_t>(shape[2]);
                }
            } else if (in_name == "actions") {
                const auto ti = impl_->session->GetInputTypeInfo(i);
                const auto si = ti.GetTensorTypeAndShapeInfo();
                const auto shape = si.GetShape();
                if (shape.size() >= 3 && shape[2] > 0) {
                    expected_action_dim_ = static_cast<size_t>(shape[2]);
                }
            } else if (in_name == "history") {
                saw_history = true;
            } else if (in_name == "history_mask") {
                saw_history_mask = true;
            } else if (in_name == "entity_text_emb") {
                saw_ent_text = true;
                const auto ti = impl_->session->GetInputTypeInfo(i);
                const auto si = ti.GetTensorTypeAndShapeInfo();
                const auto shape = si.GetShape();
                if (shape.size() >= 3 && shape[2] > 0) {
                    expected_card_text_dim_ = static_cast<size_t>(shape[2]);
                }
            } else if (in_name == "action_text_emb") {
                saw_act_text = true;
            }
        }
        has_history_input_ = saw_history && saw_history_mask;
        has_card_text_input_ = saw_ent_text && saw_act_text;
        impl_->loaded = true;
        return true;
    } catch (const std::exception& e) {
        impl_->loaded = false;
        impl_->session.reset();
        if (err_msg) {
            *err_msg = std::string("ONNX load failed: ") + e.what();
        }
        return false;
    }
#else
    (void)model_path;
    if (err_msg) {
        *err_msg = "Built without YGO_HAS_ONNXRUNTIME support";
    }
    return false;
#endif
}

OnnxEvalResult OnnxPolicyValueModel::Evaluate(const TensorObservation& obs) const {
    OnnxEvalResult res;
#ifdef YGO_HAS_ONNXRUNTIME
    if (!IsLoaded()) {
        res.logits.assign(obs.action_feats.size(), 0.0f);
        return res;
    }

    const auto t0 = std::chrono::steady_clock::now();

    // global: (1, expected_global_dim_) — slices 0..31 automatically for legacy v1 ONNX models
    const size_t g_dim = std::min<size_t>(expected_global_dim_, kGlobalFeatDim);
    std::vector<float> g_buf(expected_global_dim_, 0.0f);
    std::copy_n(obs.global_feats.begin(), g_dim, g_buf.begin());
    std::array<int64_t, 2> g_shape = {1, static_cast<int64_t>(expected_global_dim_)};

    // entities: (1, max(1, N), expected_entity_dim_); entity_mask: (1, max(1, N))
    const bool has_entities = !obs.entity_feats.empty();
    const size_t ne = has_entities ? obs.entity_feats.size() : 1;
    const size_t e_copy_dim = std::min<size_t>(expected_entity_dim_, kEntityFeatDim);
    std::vector<float> e_buf(ne * expected_entity_dim_, 0.0f);
    // Use uint8_t buffer backed as bool for safe non-vector<bool> contiguous memory
    std::vector<uint8_t> em_buf(ne, 0);
    if (has_entities) {
        for (size_t i = 0; i < obs.entity_feats.size(); ++i) {
            std::copy_n(obs.entity_feats[i].begin(), e_copy_dim,
                        e_buf.begin() + static_cast<std::ptrdiff_t>(i * expected_entity_dim_));
            em_buf[i] = 1;
        }
    }
    std::array<int64_t, 3> e_shape = {1, static_cast<int64_t>(ne), static_cast<int64_t>(expected_entity_dim_)};
    std::array<int64_t, 2> em_shape = {1, static_cast<int64_t>(ne)};

    // actions: (1, max(1, A), expected_action_dim_); action_mask: (1, max(1, A))
    const bool has_actions = !obs.action_feats.empty();
    const size_t na = has_actions ? obs.action_feats.size() : 1;
    const size_t a_copy_dim = std::min<size_t>(expected_action_dim_, kActionFeatDim);
    std::vector<float> a_buf(na * expected_action_dim_, 0.0f);
    std::vector<uint8_t> am_buf(na, 0);
    if (has_actions) {
        for (size_t i = 0; i < obs.action_feats.size(); ++i) {
            std::copy_n(obs.action_feats[i].begin(), a_copy_dim,
                        a_buf.begin() + static_cast<std::ptrdiff_t>(i * expected_action_dim_));
            am_buf[i] = 1;
        }
    } else {
        // Value-only leaf evaluation: mark single dummy slot valid so logits stay finite
        am_buf[0] = 1;
    }
    std::array<int64_t, 3> a_shape = {1, static_cast<int64_t>(na), static_cast<int64_t>(expected_action_dim_)};
    std::array<int64_t, 2> am_shape = {1, static_cast<int64_t>(na)};

    // history: (1, max(1, H), 24); history_mask: (1, max(1, H)) (only passed if model expects them)
    const bool has_history = !obs.history_feats.empty();
    const size_t nh = has_history ? std::min<size_t>(obs.history_feats.size(), kMaxHistory) : 1;
    std::vector<float> h_buf;
    std::vector<uint8_t> hm_buf;
    std::array<int64_t, 3> h_shape = {1, static_cast<int64_t>(nh), static_cast<int64_t>(kHistoryFeatDim)};
    std::array<int64_t, 2> hm_shape = {1, static_cast<int64_t>(nh)};

    std::vector<float> et_buf;
    std::vector<float> at_buf;
    std::array<int64_t, 3> et_shape = {1, static_cast<int64_t>(ne), static_cast<int64_t>(expected_card_text_dim_)};
    std::array<int64_t, 3> at_shape = {1, static_cast<int64_t>(na), static_cast<int64_t>(expected_card_text_dim_)};

    std::vector<Ort::Value> inputs;
    std::vector<const char*> input_names;
    const size_t n_reserve = 5 + (has_history_input_ ? 2 : 0) + (has_card_text_input_ ? 2 : 0);
    inputs.reserve(n_reserve);
    input_names.reserve(n_reserve);

    inputs.push_back(Ort::Value::CreateTensor<float>(*impl_->mem_info, g_buf.data(), g_buf.size(), g_shape.data(), g_shape.size()));
    input_names.push_back("global");
    inputs.push_back(Ort::Value::CreateTensor<float>(*impl_->mem_info, e_buf.data(), e_buf.size(), e_shape.data(), e_shape.size()));
    input_names.push_back("entities");
    inputs.push_back(Ort::Value::CreateTensor<bool>(*impl_->mem_info, reinterpret_cast<bool*>(em_buf.data()), em_buf.size(), em_shape.data(), em_shape.size()));
    input_names.push_back("entity_mask");
    inputs.push_back(Ort::Value::CreateTensor<float>(*impl_->mem_info, a_buf.data(), a_buf.size(), a_shape.data(), a_shape.size()));
    input_names.push_back("actions");
    inputs.push_back(Ort::Value::CreateTensor<bool>(*impl_->mem_info, reinterpret_cast<bool*>(am_buf.data()), am_buf.size(), am_shape.data(), am_shape.size()));
    input_names.push_back("action_mask");

    if (has_history_input_) {
        h_buf.assign(nh * kHistoryFeatDim, 0.0f);
        hm_buf.assign(nh, 0);
        if (has_history) {
            const size_t start = (obs.history_feats.size() > kMaxHistory)
                                     ? (obs.history_feats.size() - kMaxHistory)
                                     : 0;
            for (size_t i = 0; i < nh; ++i) {
                std::copy(obs.history_feats[start + i].begin(),
                          obs.history_feats[start + i].end(),
                          h_buf.begin() + static_cast<std::ptrdiff_t>(i * kHistoryFeatDim));
                hm_buf[i] = 1;
            }
        }
        inputs.push_back(Ort::Value::CreateTensor<float>(*impl_->mem_info, h_buf.data(), h_buf.size(), h_shape.data(), h_shape.size()));
        input_names.push_back("history");
        inputs.push_back(Ort::Value::CreateTensor<bool>(*impl_->mem_info, reinterpret_cast<bool*>(hm_buf.data()), hm_buf.size(), hm_shape.data(), hm_shape.size()));
        input_names.push_back("history_mask");
    }

    if (has_card_text_input_) {
        const auto& ct_cache = CardTextEmbBinCache::Instance();
        et_buf.assign(ne * expected_card_text_dim_, 0.0f);
        at_buf.assign(na * expected_card_text_dim_, 0.0f);
        if (has_entities && ct_cache.Loaded()) {
            for (size_t i = 0; i < obs.entity_feats.size(); ++i) {
                const uint32_t cid = (i < obs.entity_card_ids.size()) ? obs.entity_card_ids[i] : 0U;
                ct_cache.FillVector(cid, et_buf.data() + i * expected_card_text_dim_, expected_card_text_dim_);
            }
        }
        if (has_actions && ct_cache.Loaded()) {
            for (size_t i = 0; i < obs.action_feats.size(); ++i) {
                const uint32_t cid = (i < obs.action_card_ids.size()) ? obs.action_card_ids[i] : 0U;
                ct_cache.FillVector(cid, at_buf.data() + i * expected_card_text_dim_, expected_card_text_dim_);
            }
        }
        inputs.push_back(Ort::Value::CreateTensor<float>(*impl_->mem_info, et_buf.data(), et_buf.size(), et_shape.data(), et_shape.size()));
        input_names.push_back("entity_text_emb");
        inputs.push_back(Ort::Value::CreateTensor<float>(*impl_->mem_info, at_buf.data(), at_buf.size(), at_shape.data(), at_shape.size()));
        input_names.push_back("action_text_emb");
    }

    static constexpr const char* kOutputNames[2] = {
        "policy_logits", "value"
    };

    auto outputs = impl_->session->Run(
        Ort::RunOptions{nullptr},
        input_names.data(),
        inputs.data(),
        inputs.size(),
        kOutputNames,
        2);

    const float* logits_ptr = outputs[0].GetTensorData<float>();
    const float* val_ptr = outputs[1].GetTensorData<float>();

    if (has_actions) {
        res.logits.assign(logits_ptr, logits_ptr + obs.action_feats.size());
        for (float& v : res.logits) {
            if (!std::isfinite(v)) {
                v = 0.0f;
            }
        }
    }
    res.value = std::isfinite(val_ptr[0]) ? std::clamp(val_ptr[0], -1.0f, 1.0f) : 0.0f;

    const auto t1 = std::chrono::steady_clock::now();
    res.infer_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
#else
    res.logits.assign(obs.action_feats.size(), 0.0f);
    res.value = 0.0f;
#endif
    return res;
}

OnnxPolicyValueAgent::OnnxPolicyValueAgent(
    std::shared_ptr<const IPolicyValueEvaluator> model,
    const CardIRDatabase* ir_db,
    float temperature,
    uint32_t seed,
    bool enable_loop_suppression)
    : model_(std::move(model)),
      encoder_(ir_db),
      loop_(64),
      temperature_(std::max(0.0f, temperature)),
      rng_state_(seed),
      enable_loop_suppression_(enable_loop_suppression) {}

uint32_t OnnxPolicyValueAgent::ChooseActionIndex(const DecisionContext& ctx) {
    if (ctx.legal_actions.empty()) {
        return 0;
    }
    if (!model_ || !model_->IsLoaded()) {
        return 0;
    }

    const TensorObservation obs = encoder_.Encode(ctx, ctx.belief);
    OnnxEvalResult eval = model_->Evaluate(obs);
    ++inferences_run_;
    total_infer_ms_ += eval.infer_ms;

    if (eval.logits.size() != ctx.legal_actions.size()) {
        return 0;
    }

    uint32_t raw_best = 0;
    for (uint32_t i = 1; i < static_cast<uint32_t>(eval.logits.size()); ++i) {
        if (eval.logits[i] > eval.logits[raw_best]) {
            raw_best = i;
        }
    }

    bool penalized = false;
    if (enable_loop_suppression_) {
        penalized = loop_.ApplyPenalties(ctx, eval.logits);
    }

    const uint32_t chosen = SampleFromLogits(eval.logits, temperature_, rng_state_);
    if (penalized && chosen != raw_best) {
        ++loop_breaks_;
    }
    if (enable_loop_suppression_) {
        loop_.Record(ctx, ctx.legal_actions[chosen]);
    }
    return chosen;
}

MoveAdvice OnnxPolicyValueAgent::EvaluateAdvice(const DecisionContext& ctx, uint32_t top_k) const {
    MoveAdvice advice;
    if (ctx.legal_actions.empty()) {
        return advice;
    }

    const size_t n = ctx.legal_actions.size();
    const uint32_t k = static_cast<uint32_t>(std::min<size_t>(n, std::max<uint32_t>(1U, top_k)));

    if (!model_ || !model_->IsLoaded()) {
        advice.top_candidates.reserve(k);
        const double uniform = 1.0 / static_cast<double>(n);
        for (uint32_t i = 0; i < k; ++i) {
            const auto& act = ctx.legal_actions[i];
            ActionAdviceItem item;
            item.action_id = act.action_id;
            item.category = act.category;
            item.card_code = act.card_code;
            item.desc_id = act.desc_id;
            item.location = act.location;
            item.sequence = act.sequence;
            item.logit = 0.0f;
            item.prior = uniform;
            item.q_value = 0.5;
            item.visits = 0;
            advice.top_candidates.push_back(std::move(item));
        }
        return advice;
    }

    const TensorObservation obs = encoder_.Encode(ctx, ctx.belief);
    OnnxEvalResult eval = model_->Evaluate(obs);
    advice.search_ms = eval.infer_ms;
    advice.root_value = std::isfinite(eval.value) ? std::clamp(eval.value, -1.0f, 1.0f) : 0.0f;
    advice.root_win_prob = std::clamp(0.5 * (static_cast<double>(advice.root_value) + 1.0), 0.0, 1.0);

    if (eval.logits.size() != n) {
        eval.logits.assign(n, 0.0f);
    }

    // Softmax priors over all legal actions (pure read-only; no loop mutation)
    float max_l = eval.logits[0];
    for (size_t i = 1; i < n; ++i) {
        if (std::isfinite(eval.logits[i]) && eval.logits[i] > max_l) {
            max_l = eval.logits[i];
        }
    }
    if (!std::isfinite(max_l)) {
        max_l = 0.0f;
    }
    std::vector<double> priors(n, 0.0);
    double sum_exp = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const float lv = std::isfinite(eval.logits[i]) ? eval.logits[i] : -1e9f;
        const double shifted = std::clamp(static_cast<double>(lv) - static_cast<double>(max_l), -60.0, 0.0);
        const double e = std::exp(shifted);
        priors[i] = e;
        sum_exp += e;
    }
    if (sum_exp > 0.0 && std::isfinite(sum_exp)) {
        for (double& p : priors) {
            p /= sum_exp;
        }
    } else {
        std::fill(priors.begin(), priors.end(), 1.0 / static_cast<double>(n));
    }

    std::vector<uint32_t> order(n);
    for (uint32_t i = 0; i < static_cast<uint32_t>(n); ++i) {
        order[i] = i;
    }
    std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        if (priors[a] != priors[b]) return priors[a] > priors[b];
        return eval.logits[a] > eval.logits[b];
    });

    advice.recommended_index = order[0];
    advice.top_candidates.reserve(k);
    for (uint32_t idx = 0; idx < k; ++idx) {
        const uint32_t ai = order[idx];
        const auto& act = ctx.legal_actions[ai];
        ActionAdviceItem item;
        item.action_id = act.action_id;
        item.category = act.category;
        item.card_code = act.card_code;
        item.desc_id = act.desc_id;
        item.location = act.location;
        item.sequence = act.sequence;
        item.logit = std::isfinite(eval.logits[ai]) ? eval.logits[ai] : -1e9f;
        item.prior = priors[ai];
        item.q_value = advice.root_win_prob;
        item.visits = 0;
        advice.top_candidates.push_back(std::move(item));
    }
    return advice;
}

} // namespace ygo_ai
