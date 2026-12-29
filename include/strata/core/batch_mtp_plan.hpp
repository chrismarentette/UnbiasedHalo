// UnbiasedHalo card 971142 ([batch-mtp-shared-draft]):
// Pure-host planner and invariant definitions for batched multi-slot MTP drafting.
// Zero CUDA/HIP dependencies, zero new STRATA_* environment switches.
#pragma once

#include <algorithm>
#include <cstdint>

namespace strata::core {

/// Maximum number of concurrent slots supported by the batched MTP draft planner.
/// Matches kVerifyMaxT / batch_step slot capacity.
inline constexpr int kBatchMtpMaxSlots = 8;

/// Per-slot input descriptor for planning a batched multi-slot MTP draft round.
struct BatchMtpSlotInput {
    int slot_id = -1;       ///< Logical batch slot index (must be >= 0 and unique across the batch).
    int n_rows = 0;         ///< Number of verify rows produced for this slot (1 + n_drafts).
    int accept_idx = 0;     ///< Last accepted row index within [0, n_rows) (i.e. keep[b] - 1).
    int64_t pos = 0;        ///< Window base position p for this slot.
    int64_t max_cells = 0;  ///< Capacity of this slot's KV cache (st_.max_cells).
    int max_drafts = 0;     ///< Configured maximum drafts per window for this slot.
    bool coupled = false;   ///< True iff coupled T>0 sampling (STRATA_SPEC_COUPLED) is active for this slot.
};

/// Maximum slot_id that fits cleanly in the uint64_t graph key's slot mask (5 bits reserved for active_count/coupled).
inline constexpr int kBatchMtpMaxMaskSlotId = 59;

/// Active slot layout for one batched draft step j (T = active_count).
struct BatchMtpStepPlan {
    int active_count = 0;
    int slot_indices[kBatchMtpMaxSlots] = {};  ///< Indices into the caller's BatchMtpSlotInput array, sorted by ascending slot_id.
    uint64_t slot_mask = 0;                    ///< Bitmask of active logical slot_ids (bit slot_id set when slot_id < 59).
    uint64_t coupled_mask = 0;                 ///< Bitmask of active coupled logical slot_ids (subset of slot_mask).
    bool slot_mask_valid = true;               ///< False if any active slot_id >= kBatchMtpMaxMaskSlotId (skip graph cache).
    bool any_coupled = false;                  ///< True if at least one active slot uses coupled sampling.
    bool all_coupled = false;                  ///< True if every active slot uses coupled sampling.
};

/// Complete plan for a batched multi-slot MTP draft round.
struct BatchMtpPlan {
    int n_steps = 0;                                  ///< Number of draft steps to execute (0 if all clamped to 0).
    int clamped_max_steps[kBatchMtpMaxSlots] = {};    ///< Per-slot clamped draft count (14dd53).
    BatchMtpStepPlan steps[kBatchMtpMaxSlots] = {};   ///< Per-step active-row mapping.
    bool use_batched = false;                         ///< True iff S >= 2 and at least one step has active_count >= 2.
};

/// Clamp a slot's draft count to respect max_t - 1, max_drafts, and remaining KV capacity (14dd53).
inline int batch_mtp_clamp_steps(int64_t pos, int accept_idx, int64_t max_cells, int max_t, int max_drafts) {
    if (max_t <= 1 || max_drafts <= 0) return 0;
    const int64_t next_pos = pos + (int64_t) accept_idx;
    if (next_pos >= max_cells) return 0;
    const int64_t room = max_cells - next_pos;
    int limit = max_t - 1;
    if (max_drafts < limit) limit = max_drafts;
    if (room < (int64_t) limit) limit = (int) room;
    return limit > 0 ? limit : 0;
}

/// Exact KV cell index for draft step j of a slot (used for Philox counter key = cell + 1, bfeafd).
inline int64_t batch_mtp_coupled_cell(int64_t pos, int accept_idx, int step_j) {
    return pos + (int64_t) accept_idx + (int64_t) step_j;
}

/// Compute a compact graph cache key for a batched draft step.
/// Keyed on active_count, any_coupled, and the canonical active logical slot_id bitmask so captured graphs
/// never alias across different per-slot QsaState pool pointers.
inline uint64_t batch_mtp_graph_key(int active_count, bool any_coupled, uint64_t slot_mask) {
    return (slot_mask << 5) | (((uint64_t) (active_count & 0xF)) << 1) | (any_coupled ? 1ull : 0ull);
}

/// Exact collision-free graph cache key for a batched multi-slot MTP draft step.
/// Pure-greedy steps use step_j == -1 (step-invariant, no coupled_draft_stage baked in).
/// Coupled/mixed steps bake step_j (ring offset cap + j and j == 0 staging) and coupled_mask
/// (so greedy/coupled row epilogues never alias on the same slot_mask).
struct BatchMtpGraphKey {
    uint64_t base_key = 0;      ///< batch_mtp_graph_key(active_count, any_coupled, slot_mask).
    uint64_t coupled_mask = 0;  ///< Canonical logical slot_id bitmask of coupled active slots.
    int step_j = -1;            ///< -1 for pure-greedy, >= 0 for coupled/mixed draft step j.

    bool operator==(const BatchMtpGraphKey& o) const {
        return base_key == o.base_key && coupled_mask == o.coupled_mask && step_j == o.step_j;
    }
    bool operator!=(const BatchMtpGraphKey& o) const { return !(*this == o); }
};

inline BatchMtpGraphKey make_batch_mtp_graph_key(const BatchMtpStepPlan& step, int step_j) {
    BatchMtpGraphKey k;
    k.base_key = batch_mtp_graph_key(step.active_count, step.any_coupled, step.slot_mask);
    k.coupled_mask = step.any_coupled ? step.coupled_mask : 0ull;
    k.step_j = step.any_coupled ? step_j : -1;
    return k;
}

/// Per-slot coupled sampler buffer pointers checked for completeness and pairwise non-aliasing
/// before entering the shared-weight batched coupled MTP path.
struct BatchMtpCoupledBufs {
    const void* cparams = nullptr;
    const void* m_cparams = nullptr;
    const void* m_chist = nullptr;
    const void* cring = nullptr;
    const void* cscratch = nullptr;
    const void* dinv = nullptr;
};

/// Validate that every coupled slot in a batch owns complete, pairwise-disjoint mutable coupled
/// sampling buffers (and dinv when a subset draft head is active).
inline bool batch_mtp_coupled_bufs_valid(const BatchMtpCoupledBufs* bufs, const bool* is_coupled, int n,
                                         bool has_subset_head, const char** err = nullptr) {
    if (n <= 0) return true;
    if (!bufs || !is_coupled) {
        if (err) *err = "batch_mtp_plan: null coupled buffer descriptor array";
        return false;
    }
    for (int i = 0; i < n; ++i) {
        if (!is_coupled[i]) continue;
        const BatchMtpCoupledBufs& b = bufs[i];
        if (!b.cparams || !b.m_cparams || !b.m_chist || !b.cring || !b.cscratch) {
            if (err) *err = "batch_mtp_plan: coupled slot missing required buffer";
            return false;
        }
        if (has_subset_head && !b.dinv) {
            if (err) *err = "batch_mtp_plan: coupled slot missing subset inverse map";
            return false;
        }
        for (int k = 0; k < i; ++k) {
            if (!is_coupled[k]) continue;
            const BatchMtpCoupledBufs& a = bufs[k];
            if (a.cparams == b.cparams || a.m_cparams == b.m_cparams || a.m_chist == b.m_chist ||
                a.cring == b.cring || a.cscratch == b.cscratch) {
                if (err) *err = "batch_mtp_plan: coupled slots alias mutable sampler buffer";
                return false;
            }
        }
    }
    return true;
}

/// Plan a batched multi-slot MTP draft round from S slot descriptors.
/// Returns false (with optional static error string) if any invariant is violated:
///   - in == nullptr when S > 0
///   - S < 0 or S > kBatchMtpMaxSlots
///   - max_t <= 0
///   - duplicate or negative slot_id
///   - n_rows <= 0 or accept_idx < 0 or accept_idx >= n_rows
///   - pos < 0 or max_cells <= 0
/// When S == 0 or S == 1, succeeds with out.use_batched == false (caller uses serial fallback).
inline bool plan_batch_mtp_draft(const BatchMtpSlotInput* in, int S, int max_t, BatchMtpPlan& out,
                                 const char** err = nullptr) {
    out = BatchMtpPlan{};
    if (S < 0 || S > kBatchMtpMaxSlots) {
        if (err) *err = "batch_mtp_plan: S out of range";
        return false;
    }
    if (max_t <= 0) {
        if (err) *err = "batch_mtp_plan: max_t must be positive";
        return false;
    }
    if (S == 0) return true;
    if (!in) {
        if (err) *err = "batch_mtp_plan: null slot array";
        return false;
    }
    // Note: max_t - 1 must fit in out.steps (kBatchMtpMaxSlots).
    const int step_cap = std::min(max_t - 1, kBatchMtpMaxSlots);

    int max_steps_overall = 0;
    for (int i = 0; i < S; ++i) {
        const BatchMtpSlotInput& sl = in[i];
        if (sl.slot_id < 0) {
            if (err) *err = "batch_mtp_plan: negative slot_id";
            return false;
        }
        for (int k = 0; k < i; ++k) {
            if (in[k].slot_id == sl.slot_id) {
                if (err) *err = "batch_mtp_plan: duplicate slot_id";
                return false;
            }
        }
        if (sl.n_rows <= 0) {
            if (err) *err = "batch_mtp_plan: n_rows must be positive";
            return false;
        }
        if (sl.accept_idx < 0 || sl.accept_idx >= sl.n_rows) {
            if (err) *err = "batch_mtp_plan: accept_idx out of [0, n_rows)";
            return false;
        }
        if (sl.pos < 0 || sl.max_cells <= 0) {
            if (err) *err = "batch_mtp_plan: invalid pos or max_cells";
            return false;
        }
        const int clamped = batch_mtp_clamp_steps(sl.pos, sl.accept_idx, sl.max_cells, step_cap + 1, sl.max_drafts);
        out.clamped_max_steps[i] = clamped;
        if (clamped > max_steps_overall) max_steps_overall = clamped;
    }

    out.n_steps = max_steps_overall;
    for (int j = 0; j < max_steps_overall; ++j) {
        BatchMtpStepPlan& step = out.steps[j];
        int active = 0;
        uint64_t mask = 0;
        uint64_t c_mask = 0;
        bool mask_valid = true;
        bool any_c = false;
        bool all_c = true;
        for (int i = 0; i < S; ++i) {
            if (j < out.clamped_max_steps[i]) {
                step.slot_indices[active++] = i;
                if (in[i].slot_id >= 0 && in[i].slot_id < kBatchMtpMaxMaskSlotId) {
                    const uint64_t bit = (1ull << in[i].slot_id);
                    mask |= bit;
                    if (in[i].coupled) c_mask |= bit;
                } else {
                    mask_valid = false;
                }
                if (in[i].coupled) {
                    any_c = true;
                } else {
                    all_c = false;
                }
            }
        }
        // Canonicalize active slot ordering by ascending logical slot_id so slot_mask uniquely identifies
        // the exact ordered row -> per-slot QsaState binding for graph caching.
        std::sort(step.slot_indices, step.slot_indices + active,
                  [in](int a, int b) { return in[a].slot_id < in[b].slot_id; });
        step.active_count = active;
        step.slot_mask = mask;
        step.coupled_mask = mask_valid ? c_mask : 0ull;
        step.slot_mask_valid = mask_valid;
        step.any_coupled = any_c;
        step.all_coupled = active > 0 && all_c;
        if (S >= 2 && active >= 2) out.use_batched = true;
    }
    return true;
}

}  // namespace strata::core
