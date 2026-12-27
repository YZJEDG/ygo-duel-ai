#include "decision/shm_pv_agent.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <thread>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace ygo_ai {

#ifdef _WIN32
namespace {

std::wstring ToWideUtf8(const std::string& s) {
    if (s.empty()) {
        return {};
    }
    const int needed = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), static_cast<int>(s.size()), nullptr, 0);
    if (needed <= 0) {
        return std::wstring(s.begin(), s.end());
    }
    std::wstring out(static_cast<size_t>(needed), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), static_cast<int>(s.size()), out.data(), needed);
    return out;
}

std::wstring NormalizeWinName(const std::string& base) {
    std::wstring w = ToWideUtf8(base);
    if (w.rfind(L"Local\\", 0) == 0 || w.rfind(L"Global\\", 0) == 0) {
        return w;
    }
    return L"Local\\" + w;
}

std::string FormatWinError(const char* prefix, DWORD code) {
    return std::string(prefix) + " (winerr=" + std::to_string(code) + ")";
}

inline uint32_t AtomicLoadU32(const uint32_t* ptr) {
    return static_cast<uint32_t>(
        InterlockedCompareExchange(reinterpret_cast<volatile LONG*>(const_cast<uint32_t*>(ptr)), 0, 0));
}

inline void AtomicStoreU32(uint32_t* ptr, uint32_t val) {
    InterlockedExchange(reinterpret_cast<volatile LONG*>(ptr), static_cast<LONG>(val));
}

inline uint64_t AtomicLoadU64(const uint64_t* ptr) {
    return static_cast<uint64_t>(
        InterlockedCompareExchange64(reinterpret_cast<volatile LONGLONG*>(const_cast<uint64_t*>(ptr)), 0, 0));
}

} // namespace

struct ShmPvConnection::Impl {
    HANDLE mapping = nullptr;
    void* view = nullptr;
    HANDLE req_event = nullptr;
    HANDLE resp_event = nullptr;
    ShmGlobalHeader* header = nullptr;
    uint8_t* slot_base = nullptr;
    ShmSlotControl* ctrl = nullptr;
    float* global_ptr = nullptr;
    float* entities_ptr = nullptr;
    float* actions_ptr = nullptr;
    float* history_ptr = nullptr;
    uint32_t* ent_card_ids_ptr = nullptr;
    uint32_t* act_card_ids_ptr = nullptr;
    float* resp_logits_ptr = nullptr;

    ~Impl() {
        Cleanup();
    }

    void Cleanup() {
        if (view) {
            UnmapViewOfFile(view);
            view = nullptr;
        }
        if (mapping) {
            CloseHandle(mapping);
            mapping = nullptr;
        }
        if (req_event) {
            CloseHandle(req_event);
            req_event = nullptr;
        }
        if (resp_event) {
            CloseHandle(resp_event);
            resp_event = nullptr;
        }
        header = nullptr;
        slot_base = nullptr;
        ctrl = nullptr;
        global_ptr = nullptr;
        entities_ptr = nullptr;
        actions_ptr = nullptr;
        history_ptr = nullptr;
        ent_card_ids_ptr = nullptr;
        act_card_ids_ptr = nullptr;
        resp_logits_ptr = nullptr;
    }
};

ShmPvConnection::ShmPvConnection() : impl_(std::make_unique<Impl>()) {}

ShmPvConnection::~ShmPvConnection() {
    Close();
}

bool ShmPvConnection::Connect(const std::string& shm_name,
                              uint32_t slot_id,
                              uint32_t timeout_ms,
                              uint32_t heartbeat_timeout_ms,
                              std::string* err_msg) {
    std::lock_guard<std::mutex> lock(mu_);
    impl_->Cleanup();
    fatal_error_ = false;
    last_error_.clear();
    shm_name_ = shm_name;
    slot_id_ = slot_id;
    timeout_ms_ = timeout_ms > 0 ? timeout_ms : 5000U;
    heartbeat_timeout_ms_ = heartbeat_timeout_ms > 0 ? heartbeat_timeout_ms : 3000U;

    auto fail = [&](const std::string& msg) -> bool {
        last_error_ = msg;
        if (err_msg) {
            *err_msg = msg;
        }
        impl_->Cleanup();
        return false;
    };

    if (shm_name.empty()) {
        return fail("Empty SHM name");
    }
    if (slot_id >= kShmMaxSlots) {
        return fail("SHM slot_id out of range: " + std::to_string(slot_id));
    }

    const std::wstring w_map = NormalizeWinName(shm_name);
    const std::wstring w_req = NormalizeWinName(shm_name + "_req");
    const std::wstring w_resp = NormalizeWinName(shm_name + "_resp_" + std::to_string(slot_id));

    const DWORD access = FILE_MAP_READ | FILE_MAP_WRITE;
    impl_->mapping = OpenFileMappingW(access, FALSE, w_map.c_str());
    if (!impl_->mapping) {
        return fail(FormatWinError("OpenFileMappingW failed", GetLastError()));
    }

    const size_t total_bytes = sizeof(ShmGlobalHeader) + static_cast<size_t>(kShmMaxSlots) * kShmSlotStride;
    impl_->view = MapViewOfFile(impl_->mapping, access, 0, 0, total_bytes);
    if (!impl_->view) {
        return fail(FormatWinError("MapViewOfFile failed", GetLastError()));
    }

    auto* hdr = reinterpret_cast<ShmGlobalHeader*>(impl_->view);
    if (hdr->magic != kShmMagic || hdr->protocol_version != kShmProtocolVersion) {
        return fail("SHM magic/version mismatch");
    }
    if (hdr->max_slots < kShmMaxSlots ||
        hdr->global_dim != kShmGlobalDim ||
        hdr->entity_dim != kShmEntityDim ||
        hdr->action_dim != kShmActionDim ||
        hdr->history_dim != kShmHistoryDim ||
        hdr->max_entities != kShmMaxEntities ||
        hdr->max_actions != kShmMaxActions ||
        hdr->max_history != kShmMaxHistory ||
        hdr->slot_stride != kShmSlotStride) {
        return fail("SHM layout dimension mismatch");
    }
    if (AtomicLoadU32(&hdr->server_alive) == 0U) {
        return fail("SHM inference server is not alive");
    }

    impl_->req_event = OpenEventW(EVENT_MODIFY_STATE | SYNCHRONIZE, FALSE, w_req.c_str());
    if (!impl_->req_event) {
        return fail(FormatWinError("OpenEventW(req) failed", GetLastError()));
    }
    impl_->resp_event = OpenEventW(EVENT_MODIFY_STATE | SYNCHRONIZE, FALSE, w_resp.c_str());
    if (!impl_->resp_event) {
        return fail(FormatWinError("OpenEventW(resp) failed", GetLastError()));
    }

    impl_->header = hdr;
    impl_->slot_base = reinterpret_cast<uint8_t*>(impl_->view) +
                       sizeof(ShmGlobalHeader) +
                       static_cast<size_t>(slot_id) * kShmSlotStride;
    impl_->ctrl = reinterpret_cast<ShmSlotControl*>(impl_->slot_base);
    impl_->global_ptr = reinterpret_cast<float*>(impl_->slot_base + kShmOffsetGlobal);
    impl_->entities_ptr = reinterpret_cast<float*>(impl_->slot_base + kShmOffsetEntities);
    impl_->actions_ptr = reinterpret_cast<float*>(impl_->slot_base + kShmOffsetActions);
    impl_->history_ptr = reinterpret_cast<float*>(impl_->slot_base + kShmOffsetHistory);
    impl_->ent_card_ids_ptr = reinterpret_cast<uint32_t*>(impl_->slot_base + kShmOffsetEntCardIds);
    impl_->act_card_ids_ptr = reinterpret_cast<uint32_t*>(impl_->slot_base + kShmOffsetActCardIds);
    impl_->resp_logits_ptr = reinterpret_cast<float*>(impl_->slot_base + kShmOffsetRespLogits);

    // Ensure slot starts clean and reset any stale signal.
    ResetEvent(impl_->resp_event);
    AtomicStoreU32(&impl_->ctrl->state, kShmSlotIdle);
    AtomicStoreU32(&impl_->ctrl->err_code, kShmErrOk);
    return true;
}

void ShmPvConnection::Close() {
    std::lock_guard<std::mutex> lock(mu_);
    impl_->Cleanup();
}

bool ShmPvConnection::IsConnected() const {
    std::lock_guard<std::mutex> lock(mu_);
    return impl_ && impl_->view != nullptr && impl_->header != nullptr && !fatal_error_;
}

std::string ShmPvConnection::LastError() const {
    std::lock_guard<std::mutex> lock(mu_);
    return last_error_;
}

OnnxEvalResult ShmPvConnection::Evaluate(uint32_t model_id, const TensorObservation& obs) {
    std::lock_guard<std::mutex> lock(mu_);
    if (!impl_ || !impl_->view || !impl_->header || fatal_error_) {
        throw std::runtime_error(last_error_.empty() ? "SHM evaluator is disconnected" : last_error_);
    }

    const auto t0 = std::chrono::steady_clock::now();
    const uint64_t now_tick_start = GetTickCount64();
    if (AtomicLoadU32(&impl_->header->server_alive) == 0U) {
        fatal_error_ = true;
        last_error_ = "SHM server marked dead before request";
        throw std::runtime_error(last_error_);
    }
    const uint64_t hb0 = AtomicLoadU64(&impl_->header->server_heartbeat_ms);
    if (hb0 > 0 && now_tick_start > hb0 && (now_tick_start - hb0) > heartbeat_timeout_ms_) {
        fatal_error_ = true;
        last_error_ = "SHM server heartbeat expired (" + std::to_string(now_tick_start - hb0) + "ms)";
        throw std::runtime_error(last_error_);
    }

    const size_t n_ent = std::min<size_t>(obs.entity_feats.size(), kShmMaxEntities);
    const size_t n_act = obs.action_feats.size();
    const size_t n_hist = std::min<size_t>(obs.history_feats.size(), kShmMaxHistory);

    if (n_act > kShmMaxActions) {
        fatal_error_ = true;
        last_error_ = "SHM num_actions exceeds limit: " + std::to_string(n_act) + " > " + std::to_string(kShmMaxActions);
        throw std::runtime_error(last_error_);
    }

    // Write compact contiguous float32 request buffers directly into SHM slot.
    std::memcpy(impl_->global_ptr, obs.global_feats.data(), kShmBytesGlobal);
    for (size_t i = 0; i < n_ent; ++i) {
        std::memcpy(impl_->entities_ptr + i * kShmEntityDim,
                    obs.entity_feats[i].data(),
                    kShmEntityDim * sizeof(float));
    }
    for (size_t i = 0; i < n_act; ++i) {
        std::memcpy(impl_->actions_ptr + i * kShmActionDim,
                    obs.action_feats[i].data(),
                    kShmActionDim * sizeof(float));
    }
    if (n_hist > 0) {
        const size_t h_start = (obs.history_feats.size() > kShmMaxHistory)
                                   ? (obs.history_feats.size() - kShmMaxHistory)
                                   : 0;
        for (size_t i = 0; i < n_hist; ++i) {
            std::memcpy(impl_->history_ptr + i * kShmHistoryDim,
                        obs.history_feats[h_start + i].data(),
                        kShmHistoryDim * sizeof(float));
        }
    }
    // M19.1: FoW-safe public card IDs for entity_crossattn_v2 card text lookup
    for (size_t i = 0; i < n_ent; ++i) {
        impl_->ent_card_ids_ptr[i] = (i < obs.entity_card_ids.size()) ? obs.entity_card_ids[i] : 0U;
    }
    for (size_t i = 0; i < n_act; ++i) {
        impl_->act_card_ids_ptr[i] = (i < obs.action_card_ids.size()) ? obs.action_card_ids[i] : 0U;
    }

    const uint32_t seq = ++seq_id_;
    impl_->ctrl->model_id = model_id;
    impl_->ctrl->num_entities = static_cast<uint32_t>(n_ent);
    impl_->ctrl->num_actions = static_cast<uint32_t>(n_act);
    impl_->ctrl->num_history = static_cast<uint32_t>(n_hist);
    impl_->ctrl->seq_id = seq;
    impl_->ctrl->err_code = kShmErrOk;
    impl_->ctrl->req_submit_us = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(t0.time_since_epoch()).count());

    ResetEvent(impl_->resp_event);
    std::atomic_thread_fence(std::memory_order_release);
    AtomicStoreU32(&impl_->ctrl->state, kShmSlotReqReady);
    SetEvent(impl_->req_event);

    // Short busy-spin (~40 us) to catch fast GPU replies without kernel sleep latency.
    uint32_t st = kShmSlotReqReady;
    const auto spin_deadline = t0 + std::chrono::microseconds(40);
    while (std::chrono::steady_clock::now() < spin_deadline) {
        st = AtomicLoadU32(&impl_->ctrl->state);
        if (st == kShmSlotRespReady || st == kShmSlotError) {
            break;
        }
        YieldProcessor();
    }

    // Kernel event wait loop with periodic heartbeat/liveness checks and hard timeout.
    const auto hard_deadline = t0 + std::chrono::milliseconds(timeout_ms_);
    while (st != kShmSlotRespReady && st != kShmSlotError) {
        const auto now = std::chrono::steady_clock::now();
        if (now >= hard_deadline) {
            fatal_error_ = true;
            last_error_ = "SHM request timeout after " + std::to_string(timeout_ms_) + "ms (slot=" +
                          std::to_string(slot_id_) + ", seq=" + std::to_string(seq) + ")";
            throw std::runtime_error(last_error_);
        }
        const auto rem_ms = static_cast<DWORD>(
            std::max<int64_t>(1, std::min<int64_t>(100, std::chrono::duration_cast<std::chrono::milliseconds>(hard_deadline - now).count())));
        WaitForSingleObject(impl_->resp_event, rem_ms);

        st = AtomicLoadU32(&impl_->ctrl->state);
        if (st == kShmSlotRespReady || st == kShmSlotError) {
            break;
        }
        if (AtomicLoadU32(&impl_->header->server_alive) == 0U) {
            fatal_error_ = true;
            last_error_ = "SHM server exited while waiting for response (slot=" + std::to_string(slot_id_) + ")";
            throw std::runtime_error(last_error_);
        }
        const uint64_t hb = AtomicLoadU64(&impl_->header->server_heartbeat_ms);
        const uint64_t now_tick = GetTickCount64();
        if (hb > 0 && now_tick > hb && (now_tick - hb) > heartbeat_timeout_ms_) {
            fatal_error_ = true;
            last_error_ = "SHM server heartbeat stalled for " + std::to_string(now_tick - hb) + "ms";
            throw std::runtime_error(last_error_);
        }
    }

    std::atomic_thread_fence(std::memory_order_acquire);
    if (st == kShmSlotError) {
        const uint32_t ecode = impl_->ctrl->err_code;
        AtomicStoreU32(&impl_->ctrl->state, kShmSlotIdle);
        fatal_error_ = true;
        last_error_ = "SHM server returned error code " + std::to_string(ecode) +
                      " (slot=" + std::to_string(slot_id_) + ", model_id=" + std::to_string(model_id) + ")";
        throw std::runtime_error(last_error_);
    }

    OnnxEvalResult res;
    if (n_act > 0) {
        res.logits.assign(impl_->resp_logits_ptr, impl_->resp_logits_ptr + n_act);
        for (float& v : res.logits) {
            if (!std::isfinite(v)) {
                v = 0.0f;
            }
        }
    }
    const float rv = impl_->ctrl->resp_value;
    res.value = std::isfinite(rv) ? std::clamp(rv, -1.0f, 1.0f) : 0.0f;

    AtomicStoreU32(&impl_->ctrl->state, kShmSlotIdle);
    const auto t1 = std::chrono::steady_clock::now();
    res.infer_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return res;
}

#else

struct ShmPvConnection::Impl {};

ShmPvConnection::ShmPvConnection() : impl_(std::make_unique<Impl>()) {}
ShmPvConnection::~ShmPvConnection() = default;

bool ShmPvConnection::Connect(const std::string&, uint32_t, uint32_t, uint32_t, std::string* err_msg) {
    last_error_ = "ShmPvConnection is only supported on Windows";
    if (err_msg) {
        *err_msg = last_error_;
    }
    return false;
}

void ShmPvConnection::Close() {}
bool ShmPvConnection::IsConnected() const { return false; }
std::string ShmPvConnection::LastError() const { return last_error_; }

OnnxEvalResult ShmPvConnection::Evaluate(uint32_t, const TensorObservation&) {
    throw std::runtime_error("ShmPvConnection is only supported on Windows");
}

#endif

ShmPvEvaluator::ShmPvEvaluator(std::shared_ptr<ShmPvConnection> conn, uint32_t model_id)
    : conn_(std::move(conn)), model_id_(model_id) {}

bool ShmPvEvaluator::IsLoaded() const {
    return conn_ && conn_->IsConnected();
}

OnnxEvalResult ShmPvEvaluator::Evaluate(const TensorObservation& obs) const {
    if (!conn_) {
        throw std::runtime_error("ShmPvEvaluator has null connection");
    }
    return conn_->Evaluate(model_id_, obs);
}

} // namespace ygo_ai
