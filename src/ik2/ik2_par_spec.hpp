// src/ik2/ik2_par_spec.hpp - Pure-host helpers for per-slot lookup + DSpark speculative drafting
// under --parallel > 1 in strata-ik2 (unbiased-halo:216033).
//
// Invariants:
//   * Zero CUDA/HIP/llama dependencies and zero environment reads (host-unit-testable under
//     g++-15 and clang++-21 with -Wall -Wextra -Werror -fsanitize=address,undefined).
//   * 0-ULP exact target verify: drafts are speculative proposals only; verify_draft_window_greedy()
//     matches target argmax strictly left-to-right and truncates on the first mismatch or stop token.
//   * Complete slot isolation: bind_draft_slot_layer() / bind_draft_slot_f_rnn() swap every mutable
//     per-slot DSpark buffer (local F32 kc/vc, global FP16 kc16/vc16, cap, and f_rnn) while keeping
//     all read-only model/fold weights shared.
//   * Zero new STRATA_* or IK2_* environment switches.
//
// Planted negative controls (compile-time only; prove unit tests go RED):
//   -DSTRATA_NEGCTL_IK2_PAR_SPEC_SKIP_DRAFT_CHECK  blindly accept draft tokens without checking target argmax
//   -DSTRATA_NEGCTL_IK2_PAR_SPEC_ALIAS_SLOT_KV     alias slot > 0 global context cache onto slot 0
//   -DSTRATA_NEGCTL_IK2_PAR_SPEC_DROP_F_RNN        omit f_rnn when binding a slot's DSpark state
//   -DSTRATA_NEGCTL_IK2_PAR_SPEC_IGNORE_F_RNN_POS  allow DSpark propose() even when f_rnn_pos is stale
//   -DSTRATA_NEGCTL_IK2_PAR_SPEC_NO_INTERLEAVE_CAP ignore active decode writers when sizing prefill chunk
//   -DSTRATA_NEGCTL_IK2_PAR_SPEC_ALIAS_BATCH_ROWS  overlap row offsets in batched speculative verify plan
//   -DSTRATA_NEGCTL_IK2_PAR_SPEC_DROP_UNPACKED     silently drop overflow/duplicate slots instead of routing to unpacked
//   -DSTRATA_NEGCTL_IK2_PAR_SPEC_ALLOW_DUP_SLOT    allow duplicate slot IDs inside the same concurrent speculative batch
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace ik2 {
namespace par_spec {

/// Maximum speculative block width (matches ik2::draft::kBlock and kBlockMax).
constexpr int kMaxBlock = 8;

/// Maximum total verify rows packed into a single multi-slot batched speculative verify pass.
/// Sized to match W.logits (16 * n_rows) so default SpecCtl::wmax = 5 dual-slot {5, 5} = 10 rows
/// (and up to {8, 8} = 16 rows) batch cleanly in one forward pass.
constexpr int kParSpecMaxBatchRows = 16;

/// Effective row cap for batched speculative verify given Work::Tm scratch capacity.
inline int spec_batch_row_cap(int work_tm, int max_cap = kParSpecMaxBatchRows) {
    if (work_tm <= 0 || max_cap <= 0) return 0;
    return std::min(work_tm, max_cap);
}

/// Computes per-slot global context cache sizing for ik2::draft::init_slots().
/// When all n_slots slices of `slot_cap_out = min(ctx_s, d_cap)` fit in the existing global
/// buffer (`d_cap` rows), `reuse_base_out` is true so zero extra VRAM is allocated.
struct DraftSlicePlan {
    int slot_cap = 0;
    bool reuse_base = false;
};

inline DraftSlicePlan plan_draft_global_slices(int n_slots, int ctx_s, int d_cap) {
    DraftSlicePlan p;
    if (n_slots <= 0 || ctx_s <= 0 || d_cap <= 0) return p;
#ifdef STRATA_NEGCTL_IK2_PAR_SPEC_ALIAS_SLOT_KV
    p.slot_cap = d_cap;
    p.reuse_base = true;
    return p;
#else
    p.slot_cap = std::min(ctx_s, d_cap);
    p.reuse_base = (size_t) n_slots * (size_t) p.slot_cap <= (size_t) d_cap;
    return p;
#endif
}

/// Copies a slot's mutable DSpark KV pointers + ring capacity into a DLayer.
template <class DLayerT, class SlotLayerT>
inline void bind_draft_slot_layer(DLayerT& dst, const SlotLayerT& src) {
    dst.kc = src.kc;
    dst.vc = src.vc;
    dst.kc16 = src.kc16;
    dst.vc16 = src.vc16;
    dst.cap = src.cap;
}

/// Copies a slot's mutable DSpark f_rnn pointer into a Drafter.
template <class DrafterT>
inline void bind_draft_slot_f_rnn(DrafterT& d, float* slot_f_rnn) {
#ifndef STRATA_NEGCTL_IK2_PAR_SPEC_DROP_F_RNN
    d.f_rnn = slot_f_rnn;
#else
    (void) d;
    (void) slot_f_rnn;
#endif
}

/// Tracks per-slot DSpark `f_rnn` freshness so propose() never reads a stale Markov state
/// (e.g. after a snapshot rollback or partial prompt pass).
struct SlotDraftState {
    int f_rnn_pos = -1;

    void reset() { f_rnn_pos = -1; }

    void on_prompt_chunk(int p0, int n, bool last_chunk) {
        if (last_chunk && n > 0) f_rnn_pos = p0 + n - 1;
        else f_rnn_pos = -1;
    }

    void on_verify_commit(int p0, int kept_m) {
        if (kept_m > 0) f_rnn_pos = p0 + kept_m - 1;
    }

    void on_plain_commit(int pos) {
        if (pos >= 0) f_rnn_pos = pos;
    }

    void on_snapshot_restore() { f_rnn_pos = -1; }

    bool can_use_dspark(bool have_drafter, int anchor_pos) const {
        if (!have_drafter || anchor_pos < 0) return false;
#ifdef STRATA_NEGCTL_IK2_PAR_SPEC_IGNORE_F_RNN_POS
        return true;
#else
        return f_rnn_pos == anchor_pos - 1;
#endif
    }
};

/// Maximum verify window width B >= 0 allowed for a slot without overshooting `max_new` or `ctx_s`.
/// Invariant: `held_n` is the number of tokens already committed in KV before `anchor`; the engine
/// stops when `held_n + 2 > ctx_s`, so a window of B tokens commits up to B tokens and must keep
/// `held_n + B <= ctx_s - 1` (equivalently `B <= ctx_s - 1 - held_n`).
inline int slot_verify_room(int max_new, int n_out, size_t held_n, int ctx_s, int max_block = kMaxBlock) {
    const int rem_gen = max_new - n_out;
    if (rem_gen <= 0) return 0;
    const long long rem_ctx = (long long) ctx_s - 1LL - (long long) held_n;
    if (rem_ctx <= 0) return 0;
    int room = rem_gen;
    if ((long long) room > rem_ctx) room = (int) rem_ctx;
    if (room > max_block) room = max_block;
    return room;
}

/// Collision-free cache key for `g_bgraph_par` keyed by (slot, T, head_mode, out_mode).
/// Returns -1 if any field is out of its supported bit width.
inline int par_block_graph_key(int slot, int T, int head_mode, int out_mode) {
    if (slot < 0 || slot >= 16) return -1;
    if (T < 1 || T > kMaxBlock) return -1;
    if (head_mode < 0 || head_mode > 1) return -1;
    if (out_mode < 0 || out_mode > 3) return -1;
    return (slot << 8) | (T << 4) | (head_mode << 2) | out_mode;
}

/// Exact greedy speculative verify against the target model's window argmax row outputs.
/// `drafts` has `n_drafts = B - 1` tokens; `target_argmax` has `B` tokens (the target's prediction
/// after `anchor`, then after each draft).
/// Writes accepted drafts + target correction/bonus token into `next_out`, truncated immediately
/// after the first token found in `stops`. Returns `m = (int) next_out.size()` (positions to keep:
/// `anchor` + `next_out[0..m-2]`; caller must call `block_rollback(m, slot)` when `m < B`).
inline int verify_draft_window_greedy(const int* drafts, int n_drafts, const int* target_argmax,
                                      const std::vector<int>& stops, std::vector<int>& next_out) {
    next_out.clear();
    if (n_drafts < 0 || !target_argmax) return 0;
    int n = 0;
#ifdef STRATA_NEGCTL_IK2_PAR_SPEC_SKIP_DRAFT_CHECK
    n = n_drafts;
    (void) drafts;
#else
    while (n < n_drafts && drafts && drafts[n] == target_argmax[n]) ++n;
#endif
    next_out.reserve((size_t) n + 1);
    for (int j = 0; j < n; ++j) next_out.push_back(drafts[j]);
    next_out.push_back(target_argmax[n]);
    for (size_t j = 0; j + 1 < next_out.size(); ++j) {
        if (std::find(stops.begin(), stops.end(), next_out[j]) != stops.end()) {
            next_out.resize(j + 1);
            break;
        }
    }
    return (int) next_out.size();
}

/// Exact emission plan for a verified speculative step's `next[0..m-1]` tokens.
/// Ensures zero double-emit and zero overshoot across both BGEN and legacy `rid=` protocols.
struct SpecEmitPlan {
    int emit_count = 0;         // tokens from next[0..emit_count-1] to emit now
    int next_tok = -1;          // token kept as next turn's anchor (valid if finish == nullptr)
    const char* finish = nullptr;   // nullptr to continue, else "stop" | "length" | "cancel"
};

inline SpecEmitPlan plan_spec_emit_bgen(const std::vector<int>& next, const std::vector<int>& stops,
                                        bool cancelled, int n_out_before, int max_new,
                                        size_t held_after_commit, int ctx_s) {
    SpecEmitPlan p;
    if (next.empty()) {
        p.finish = cancelled ? "cancel" : "length";
        return p;
    }
    int emitted = 0;
    for (size_t j = 0; j < next.size(); ++j) {
        ++emitted;
        const int tok = next[j];
        const bool is_eos = std::find(stops.begin(), stops.end(), tok) != stops.end();
        const int n_out_now = n_out_before + emitted;
        // For intermediate tokens j < m-1, held grows by 1 each step.
        // At final token j == m-1, anchor + next[0..m-2] are already committed (held_after_commit).
        const size_t held_at_tok = held_after_commit - (next.size() - 1 - j);
        if (is_eos) {
            p.emit_count = emitted;
            p.finish = "stop";
            return p;
        }
        if (cancelled) {
            p.emit_count = emitted;
            p.finish = "cancel";
            return p;
        }
        if (n_out_now >= max_new || (int) held_at_tok + 2 > ctx_s) {
            p.emit_count = emitted;
            p.finish = "length";
            return p;
        }
    }
    p.emit_count = emitted;
    p.next_tok = next.back();
    return p;
}

/// Legacy `rid=` mode emits `r.tok` at the top of the next loop turn; therefore a speculative step
/// emits `next[0..m-2]` immediately and stores `next.back()` in `r.tok`.
inline int legacy_spec_emit_now_count(size_t next_size) {
    return next_size > 1 ? (int) (next_size - 1) : 0;
}

/// Splits active writing slots into batched plain slots (`par_step`) and per-slot speculative slots
/// (`fast_block` + `block_rollback`).
inline void partition_par_slots(const std::vector<int>& chosen_B,
                                std::vector<int>& plain_idx,
                                std::vector<int>& spec_idx) {
    plain_idx.clear();
    spec_idx.clear();
    for (size_t i = 0; i < chosen_B.size(); ++i) {
        if (chosen_B[i] >= 2) spec_idx.push_back((int) i);
        else plain_idx.push_back((int) i);
    }
}

/// Default prefill chunk cap when active decode writers (`phase == 2`) are waiting in `--parallel`.
/// Bounds worst-case peer-prefill stall while preserving full `chunk` speed for solo prefill.
constexpr size_t kInterleavePrefillChunk = 256;

/// Dynamically sizes the next prefill chunk for a `phase == 1` reader:
///   * When active decode writers exist, caps the chunk at `kInterleavePrefillChunk` so writers
///     are serviced after every bounded chunk (kills multi-second peer-prefill stalls).
///   * When `need_early_anchor` is true (724603 first-chunk rule), caps the chunk at 512.
///   * When neither applies (solo prefill), returns `min(base_chunk, rem)` (0% TTFT regression).
inline size_t interleave_prefill_chunk(size_t base_chunk, size_t rem,
                                       bool has_active_writers,
                                       bool need_early_anchor) {
    if (rem == 0 || base_chunk == 0) return 0;
    size_t lim = base_chunk;
#ifndef STRATA_NEGCTL_IK2_PAR_SPEC_NO_INTERLEAVE_CAP
    if (has_active_writers && lim > kInterleavePrefillChunk) {
        lim = kInterleavePrefillChunk;
    }
#else
    (void) has_active_writers;
#endif
    if (need_early_anchor && rem > 512 && lim > 512) {
        lim = 512;
    }
    return std::min(lim, rem);
}

/// One slot packed into a multi-slot batched speculative verify plan.
struct SpecBatchSlot {
    int req_idx = -1;
    int slot = -1;
    int pos0 = 0;
    int B = 0;
    int src = 0;
    int row_offset = 0;
};

/// Contiguous row-packing plan for multi-slot batched speculative verify.
/// Guarantees strictly non-overlapping `[row_offset, row_offset + B)` slices within `max_batch_rows`,
/// distinct slot IDs across `slots[]`, and an exact partition of valid input requests across
/// `slots[]` (batched) and `unpacked_req_idx[]` (serial fallback).
struct SpecBatchPlan {
    std::vector<SpecBatchSlot> slots;
    std::vector<int> unpacked_req_idx;
    int n_unpacked = 0;
    int total_rows = 0;
    int max_rows = 0;
    bool can_batch() const { return slots.size() >= 2; }
};

inline SpecBatchPlan plan_spec_batch(const std::vector<int>& spec_req_idx,
                                     const std::vector<int>& req_slots,
                                     const std::vector<int>& req_pos0,
                                     const std::vector<int>& chosen_B,
                                     const std::vector<int>& chosen_src,
                                     int max_batch_rows = kParSpecMaxBatchRows) {
    SpecBatchPlan plan;
    plan.max_rows = max_batch_rows;
    std::vector<int> seen_slots;
    seen_slots.reserve(spec_req_idx.size());
    int off = 0;
    for (int ri : spec_req_idx) {
        if (ri < 0 || (size_t) ri >= chosen_B.size() || (size_t) ri >= req_slots.size() ||
            (size_t) ri >= req_pos0.size() || (size_t) ri >= chosen_src.size()) {
            continue;
        }
        const int slot = req_slots[(size_t) ri];
        const int B = chosen_B[(size_t) ri];
        bool dup_slot = false;
#ifndef STRATA_NEGCTL_IK2_PAR_SPEC_ALLOW_DUP_SLOT
        dup_slot = std::find(seen_slots.begin(), seen_slots.end(), slot) != seen_slots.end();
#endif
        // Signed-overflow-safe bounds check: 0 <= off <= max_batch_rows when max_batch_rows > 0.
        if (slot < 0 || dup_slot || max_batch_rows <= 0 || B < 2 || B > max_batch_rows - off) {
#ifndef STRATA_NEGCTL_IK2_PAR_SPEC_DROP_UNPACKED
            plan.unpacked_req_idx.push_back(ri);
#endif
            continue;
        }
        seen_slots.push_back(slot);
        SpecBatchSlot s;
        s.req_idx = ri;
        s.slot = slot;
        s.pos0 = req_pos0[(size_t) ri];
        s.B = B;
        s.src = chosen_src[(size_t) ri];
#ifdef STRATA_NEGCTL_IK2_PAR_SPEC_ALIAS_BATCH_ROWS
        s.row_offset = 0;
#else
        s.row_offset = off;
#endif
        off += B;
        plan.slots.push_back(s);
    }
    plan.n_unpacked = (int) plan.unpacked_req_idx.size();
    plan.total_rows = off;
    return plan;
}

/// Rollback position count for a verified speculative slot of width `B` that kept `m` tokens.
/// Returns `m` when rollback is required (`m < B`), or `-1` when all `B` tokens were accepted.
inline int spec_batch_rollback_offset(int B, int m) {
    if (B <= 0 || m < 0) return -1;
    return m < B ? m : -1;
}

}  // namespace par_spec
}  // namespace ik2
