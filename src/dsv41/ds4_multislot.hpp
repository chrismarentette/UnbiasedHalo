// src/dsv41/ds4_multislot.hpp - Pure host helpers for strata-dsv41 2-slot concurrent decode (unbiased-halo:652464).
//
// Zero CUDA/HIP dependencies and zero environment switches. Shared between:
//   - src/dsv41/ds4_model.cu  (per-sequence Seq state isolation, swap freeze, UMA accounting)
//   - src/dsv41/ds4_main.cpp  (BGEN/BGENI/BSTOP/BYIELD/BADM/BT/BDONE protocol + round-robin scheduler)
//   - tests/dsv41/ds4_multislot_test.cpp (host unit, TSan/ASan/UBSan, 0-ULP, and negctl checks)
//
// Wire protocol matches frontend/engine.hpp and src/qwen35/q36_engine.cu verbatim:
//   in:  BGEN <slot> <max_new> [key=value ...] <id,id,...>
//        BGENI <slot> <max_new> [key=value ...] <file> <id,id,...>
//        BSTOP <slot>
//        BYIELD
//   out: T <tok> / DONE ... / BADM <slot> <0|1>
//        BT <slot> <tok>
//        BDONE <slot> <produced> <finish> <decode_ms> <d_acc> <d_off> <verify_steps>
//
// Design invariants (from node2:~/house/reports/dsv41-multislot-uma-audit-2026-12-29.md):
//   - Maximum 2 active concurrent decode slots (kMaxActiveSlots = 2).
//   - Single existing CUDA/HIP stream; round-robin decode steps preserve 0-ULP bit-exact parity.
//   - Prefill admission is serialized (never concurrent prefill arena in Phase 0-1).
//   - Expert-cache swaps & store zc_tab updates are frozen whenever >= 2 slots co-decode or a
//     2nd slot is being admitted while another slot is active, preventing residency churn.
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_set>
#include <vector>

namespace strata::ds4::ms {

constexpr int kMaxActiveSlots = 2;
constexpr int kDefaultWin = 16;
constexpr int kDefaultChecks = 4;

// Row sizes matching ds4_kernels.cuh::kv_row_bytes() verbatim (padded to 16 bytes):
//   kKvFp8  (window ring):  d + d/32, rounded up to 16  -> 528 B for d=512
//   kKvFp4  (compressed):   d/2 + d/16, rounded up to 16 -> 288 B for d=512
//   kKvFp4p (index keys):   d/2 + d/32, rounded up to 16 ->  80 B for d=128
constexpr size_t kv_fp8_row_bytes(int d) {
    return (((size_t) d + (size_t) d / 32 + 15) / 16) * 16;
}
constexpr size_t kv_fp4_row_bytes(int d) {
    return (((size_t) d / 2 + (size_t) d / 16 + 15) / 16) * 16;
}
constexpr size_t kv_fp4p_row_bytes(int d) {
    return (((size_t) d / 2 + (size_t) d / 32 + 15) / 16) * 16;
}

// Per-sequence memory geometry for deterministic load-time UMA accounting.
struct SlotGeo {
    int64_t max_context = 0;
    int hd = 512;
    int ix_hd = 128;
    int win = 128;
    int kwin = kDefaultWin;
    int n_layers_total = 0;      // trunk + mtp
    int n_mtp = 0;
    int vocab = 0;
    size_t specq_elem_bytes = 0; // sizeof(SpecList)
    int n_checks = kDefaultChecks;
    std::vector<int> src_ratios;     // one per KV source (e.g. {2, 2, 2, 1})
    std::vector<int> comp_ratios;    // one per compressor layer with kv_src && ratio > 1
    int n_tp_members = 1;            // TP replicas per layer (1 on single GPU)
};

struct SlotBytes {
    size_t kv_ik_bytes = 0;
    size_t win_ring_bytes = 0;
    size_t comp_partial_bytes = 0;
    size_t check_bytes = 0;
    size_t spec_bak_bytes = 0;
    size_t tok_hist_bytes = 0;
    size_t logits_bytes = 0;
    size_t specq_bytes = 0;
    size_t snap_bytes = 0;
    size_t total_bytes = 0;
};

inline SlotBytes estimate_slot_bytes(const SlotGeo& g) {
    SlotBytes b;
    const size_t ckv_rb = kv_fp4_row_bytes(g.hd);
    const size_t ik_rb = kv_fp4p_row_bytes(g.ix_hd);
    const size_t win_rb = kv_fp8_row_bytes(g.hd);
    const size_t tp = (size_t) std::max(1, g.n_tp_members);
    for (int r : g.src_ratios) {
        const int rr = std::max(1, r);
        const size_t cap = (size_t) ((g.max_context + rr - 1) / rr + 1);
        b.kv_ik_bytes += cap * (ckv_rb + ik_rb) * tp;
    }
    const size_t one_win = (size_t) g.win * win_rb;
    b.win_ring_bytes = (size_t) std::max(0, g.n_layers_total) * one_win * tp;
    size_t one_comp = 0;
    for (int r : g.comp_ratios) {
        if (r > 1) one_comp += 2u * (size_t) r * (size_t) g.hd * sizeof(float);
    }
    b.comp_partial_bytes = one_comp * tp;
    b.check_bytes = (size_t) std::max(0, g.n_checks) * ((size_t) std::max(0, g.n_layers_total) * one_win + one_comp);
    if (g.n_mtp > 0) {
        const int n_trunk = std::max(0, g.n_layers_total - g.n_mtp);
        b.spec_bak_bytes += (size_t) n_trunk * (size_t) g.kwin * win_rb * tp;
        for (int r : g.comp_ratios) {
            if (r > 1) {
                b.spec_bak_bytes += (2u * (size_t) r * (size_t) g.hd + 2u * (size_t) g.kwin * (size_t) g.hd) *
                                    sizeof(float) * tp;
            }
        }
        b.specq_bytes = (size_t) g.kwin * g.specq_elem_bytes;
    }
    b.tok_hist_bytes = (size_t) std::max<int64_t>(0, g.max_context) * sizeof(int32_t);
    b.logits_bytes = (size_t) g.kwin * (size_t) std::max(0, g.vocab) * sizeof(float);
    b.snap_bytes = (size_t) std::max(0, g.n_layers_total - g.n_mtp) * one_win + one_comp;
    b.total_bytes = b.kv_ik_bytes + b.win_ring_bytes + b.comp_partial_bytes + b.check_bytes +
                    b.spec_bak_bytes + b.tok_hist_bytes + b.logits_bytes + b.specq_bytes + b.snap_bytes;
    return b;
}

// Validate requested active slot count against supported bound [1, kMaxActiveSlots].
inline bool validate_active_slots(int n_slots, std::string& err) {
    if (n_slots < 1 || n_slots > kMaxActiveSlots) {
        err = "active slots must be in [1, " + std::to_string(kMaxActiveSlots) + "] (got " +
              std::to_string(n_slots) + ")";
        return false;
    }
    return true;
}

// Check that adding `extra_slots` fits in `free_bytes - reserve_bytes`.
inline bool check_slot_budget(size_t free_bytes, size_t reserve_bytes, size_t per_slot_bytes, int extra_slots,
                              std::string& err) {
    if (extra_slots <= 0) return true;
    const size_t slack = free_bytes > reserve_bytes ? free_bytes - reserve_bytes : 0;
    const size_t need = per_slot_bytes * (size_t) extra_slots;
    if (need > slack) {
        char msg[256];
        std::snprintf(msg, sizeof msg,
                      "insufficient VRAM/UMA for %d extra slot(s): need %.1f MiB, slack above reserve is %.1f MiB",
                      extra_slots, (double) need / 1048576.0, (double) slack / 1048576.0);
        err = msg;
        return false;
    }
    return true;
}

// Tagged device pointer set for strict pairwise non-aliasing validation across all slots.
struct SlotPtrSet {
    std::vector<const void*> win;
    std::vector<const void*> c_kv;
    std::vector<const void*> c_score;
    std::vector<const void*> ring_bak;
    std::vector<const void*> c_snap;
    std::vector<const void*> c_rows;
    std::vector<const void*> snap_win;
    std::vector<const void*> snap_kv;
    std::vector<const void*> snap_sc;
    std::vector<const void*> ckv;
    std::vector<const void*> ik;
    const void* logits = nullptr;
    const void* d_specq = nullptr;
};

// Returns true iff every non-null pointer across all slots is globally unique (zero aliasing).
inline bool check_slot_isolation_ptrs(const std::vector<SlotPtrSet>& slots, std::string& err) {
    std::unordered_set<const void*> seen;
    auto take = [&](const void* ptr, const char* kind, size_t s, size_t idx) -> bool {
        if (ptr == nullptr) return true;
        if (!seen.insert(ptr).second) {
            err = std::string("slot pointer aliasing detected: ") + kind + " slot=" + std::to_string(s) +
                  " idx=" + std::to_string(idx);
            return false;
        }
        return true;
    };
    for (size_t s = 0; s < slots.size(); ++s) {
        const SlotPtrSet& p = slots[s];
        for (size_t i = 0; i < p.win.size(); ++i)
            if (!take(p.win[i], "win", s, i)) return false;
        for (size_t i = 0; i < p.c_kv.size(); ++i)
            if (!take(p.c_kv[i], "c_kv", s, i)) return false;
        for (size_t i = 0; i < p.c_score.size(); ++i)
            if (!take(p.c_score[i], "c_score", s, i)) return false;
        for (size_t i = 0; i < p.ring_bak.size(); ++i)
            if (!take(p.ring_bak[i], "ring_bak", s, i)) return false;
        for (size_t i = 0; i < p.c_snap.size(); ++i)
            if (!take(p.c_snap[i], "c_snap", s, i)) return false;
        for (size_t i = 0; i < p.c_rows.size(); ++i)
            if (!take(p.c_rows[i], "c_rows", s, i)) return false;
        for (size_t i = 0; i < p.snap_win.size(); ++i)
            if (!take(p.snap_win[i], "snap_win", s, i)) return false;
        for (size_t i = 0; i < p.snap_kv.size(); ++i)
            if (!take(p.snap_kv[i], "snap_kv", s, i)) return false;
        for (size_t i = 0; i < p.snap_sc.size(); ++i)
            if (!take(p.snap_sc[i], "snap_sc", s, i)) return false;
        for (size_t i = 0; i < p.ckv.size(); ++i)
            if (!take(p.ckv[i], "ckv", s, i)) return false;
        for (size_t i = 0; i < p.ik.size(); ++i)
            if (!take(p.ik[i], "ik", s, i)) return false;
        if (!take(p.logits, "logits", s, 0)) return false;
        if (!take(p.d_specq, "d_specq", s, 0)) return false;
    }
    return true;
}

// Deterministic round-robin scheduler over [0, n_slots).
// Enforces swap freeze whenever >= 2 slots co-decode OR admission is running beside an active slot.
class RoundRobinSched {
public:
    explicit RoundRobinSched(int n_slots = 1) : n_slots_(std::clamp(n_slots, 1, kMaxActiveSlots)) {}

    int capacity() const { return n_slots_; }

    bool activate(int slot) {
        if (slot < 0 || slot >= n_slots_ || active_[(size_t) slot]) return false;
        active_[(size_t) slot] = true;
        ++active_count_;
        return true;
    }

    bool deactivate(int slot) {
        if (slot < 0 || slot >= n_slots_ || !active_[(size_t) slot]) return false;
        active_[(size_t) slot] = false;
        --active_count_;
        return true;
    }

    bool is_active(int slot) const {
        return slot >= 0 && slot < n_slots_ && active_[(size_t) slot];
    }

    int active_count() const { return active_count_; }

    void set_admitting(bool v) { admitting_ = v; }
    bool admitting() const { return admitting_; }

    // Freeze expert-cache swaps and store zc_tab updates during co-decode window to protect 0-ULP
    // parity against expert residency churn across interleaved slots.
    bool swaps_frozen() const {
#ifdef STRATA_NEGCTL_DS4_NO_SWAP_FREEZE
        return false;
#else
        return active_count_ >= 2 || (admitting_ && active_count_ >= 1);
#endif
    }

    // Returns the next active slot in strict round-robin order, or -1 if none active.
    int next_slot() {
        if (active_count_ <= 0) return -1;
        for (int off = 0; off < n_slots_; ++off) {
            const int s = (cursor_ + off) % n_slots_;
            if (active_[(size_t) s]) {
                cursor_ = (s + 1) % n_slots_;
                return s;
            }
        }
        return -1;
    }

private:
    int n_slots_ = 1;
    int active_count_ = 0;
    int cursor_ = 0;
    bool admitting_ = false;
    std::array<bool, kMaxActiveSlots> active_{};
};

// Thread-safe per-slot stop/yield flags and serialized prefill mutex.
struct SlotControl {
    std::array<std::atomic<bool>, kMaxActiveSlots> slot_stop{};
    std::atomic<bool> global_stop{false};
    std::atomic<bool> yield_req{false};
    std::mutex prefill_mu;

    void request_stop_slot(int slot) {
#ifdef STRATA_NEGCTL_DS4_BSTOP_ALL
        (void) slot;
        request_stop_all();
#else
        if (slot >= 0 && slot < kMaxActiveSlots) slot_stop[(size_t) slot].store(true, std::memory_order_release);
#endif
    }

    void request_stop_all() {
        global_stop.store(true, std::memory_order_release);
        for (auto& f : slot_stop) f.store(true, std::memory_order_release);
    }

    void clear_slot_stop(int slot) {
        if (slot >= 0 && slot < kMaxActiveSlots) slot_stop[(size_t) slot].store(false, std::memory_order_release);
    }

    bool is_slot_stopped(int slot) const {
        if (slot < 0 || slot >= kMaxActiveSlots) return false;
        return slot_stop[(size_t) slot].load(std::memory_order_acquire);
    }
};

// Parse "BSTOP <slot>" -> true and slot_out in [0, kMaxActiveSlots).
inline bool try_parse_bstop(const std::string& line, int& slot_out) {
    if (line.rfind("BSTOP ", 0) != 0) return false;
    const char* p = line.c_str() + 6;
    char* e = nullptr;
    const long v = std::strtol(p, &e, 10);
    if (e == p) return false;
    while (*e == ' ') ++e;
    if (*e != '\0') return false;
    if (v < 0 || v >= kMaxActiveSlots) return false;
    slot_out = (int) v;
    return true;
}

// Parse "BGEN <slot> <rest...>" or "BGENI <slot> <rest...>".
// Returns true iff prefix matched; sets slot_out (may be out of [0, n_slots), caller validates)
// and rewrites `gen_equiv` to "GEN <rest...>" / "GENI <rest...>" so parse_gen() can be reused verbatim.
inline bool try_parse_bgen(const std::string& line, bool& is_geni, int& slot_out, std::string& gen_equiv) {
    is_geni = line.rfind("BGENI ", 0) == 0;
    const bool is_bgen = !is_geni && line.rfind("BGEN ", 0) == 0;
    if (!is_geni && !is_bgen) return false;
    const char* p = line.c_str() + (is_geni ? 6 : 5);
    char* e = nullptr;
    const long v = std::strtol(p, &e, 10);
    if (e == p || (*e != ' ' && *e != '\0')) return false;
    while (*e == ' ') ++e;
    slot_out = (int) v;
    gen_equiv = (is_geni ? "GENI " : "GEN ");
    gen_equiv.append(e);
    return true;
}

// Standard wire protocol formatters (matching frontend/engine.hpp verbatim).
inline std::string format_badm(int slot, bool ok) {
    return "BADM " + std::to_string(slot) + (ok ? " 1" : " 0");
}

inline std::string format_bt(int slot, int tok) {
    return "BT " + std::to_string(slot) + " " + std::to_string(tok);
}

inline std::string format_bdone(int slot, long long produced, const char* finish, double decode_ms,
                                long long d_acc, long long d_off, long long verify_steps) {
    char buf[256];
    std::snprintf(buf, sizeof buf, "BDONE %d %lld %s %.1f %lld %lld %lld",
                  slot, produced, finish != nullptr ? finish : "cancel", decode_ms,
                  d_acc, d_off, verify_steps);
    return std::string(buf);
}

inline std::string format_bgen_err(const std::string& msg) {
    return "ERR BGEN: " + msg;
}

// Compare two float buffers for strict 0-ULP bit-exact equality (memcmp on IEEE-754 bits).
inline bool bit_exact_equal(const std::vector<float>& a, const std::vector<float>& b, size_t* first_diff = nullptr) {
    if (a.size() != b.size()) {
        if (first_diff != nullptr) *first_diff = std::min(a.size(), b.size());
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        uint32_t ua = 0, ub = 0;
        std::memcpy(&ua, &a[i], 4);
        std::memcpy(&ub, &b[i], 4);
        if (ua != ub) {
            if (first_diff != nullptr) *first_diff = i;
            return false;
        }
    }
    return true;
}

}  // namespace strata::ds4::ms
