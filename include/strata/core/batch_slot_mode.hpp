#pragma once
// The per-SLOT head mode and loop-passes policy of a batch window (unbiased-halo:f7e966), as pure logic so a CPU
// test can pin it down.  Pure C++20 with zero CUDA/HIP runtime dependencies: the host CTest and the engine's hipcc
// compile both take this header unchanged.
//
// One captured graph bank (exec_[pass_slot][T][head slot]) runs a whole batch window, so EVERY row of a window
// shares one head and one loop-pass count.  A slot's request may have asked for a different one than a slot that
// is already live in the batch:
//   * head_vocab_subset_: a full-head slot's excluded tokens have NO row in the compact head, so any active row
//     that needs the full head must force the whole window onto the full bank (a subset row would sample over a
//     vocabulary that silently dropped those tokens); a subset slot running on the full bank is merely the wider
//     distribution its request would have gotten without --head-vocab, and its SamplerParams live in the FULL
//     vocabulary's id space (map_head_sampling is applied per row only when the window ran the compact head).
//   * loop_passes: strata::kernels::loop_adapter_set_passes mutates ONE global pass count; two co-resident slots
//     with different passes cannot both be right, so batch admission refuses the mismatch instead of corrupting
//     the window of the slot that is already live.

#include <cstdint>

namespace strata::core {

/// The head mode a batch window runs: true ONLY when EVERY active row's slot requests the compact subset head
/// (a conservative logical AND: any active slot that needs the full head forces the window to the full bank, so
/// its excluded tokens are never sampled from a head that has no row for them).  `slot_use_subset[s]` is slot s's
/// requested mode, `row_slots[t]` row t's slot; `max_slots` bounds the slot IDs.  An empty window (n_rows <= 0),
/// a null array, or an out-of-range slot ID cannot be decided from the per-slot table: the caller's
/// `fallback_subset` (its current global mode, the pre-f7e966 behaviour) decides.
inline bool batch_window_use_subset_head(const bool* slot_use_subset, const int* row_slots, int n_rows,
                                         int max_slots, bool fallback_subset) {
    if (slot_use_subset == nullptr || row_slots == nullptr || n_rows <= 0 || max_slots <= 0) return fallback_subset;
    for (int t = 0; t < n_rows; ++t) {
        const int s = row_slots[t];
        if (s < 0 || s >= max_slots) return fallback_subset;   // an untracked slot: the caller's fallback decides
#ifdef STRATA_NEGCTL_BATCH_HEAD_OR
        // PLANTED FAULT (negative control, tests/core/batch_slot_mode_test.cpp): an OR would let an all-subset
        // row run the compact bank beside a slot whose excluded tokens have no row there.  The tests must go RED.
        if (slot_use_subset[s]) return true;
#else
        if (!slot_use_subset[s]) return false;
#endif
    }
#ifdef STRATA_NEGCTL_BATCH_HEAD_OR
    return false;   // PLANTED FAULT: the OR's "no row wants the subset" branch
#else
    return true;    // every active row requests the subset head
#endif
}

/// Effective head mode for a batch window after applying the compact-only clamp: when only the compact subset head
/// is loaded (`has_full_head == false`), the window MUST run the subset head even if a slot requested full.
inline bool batch_window_effective_subset_head(const bool* slot_use_subset, const int* row_slots, int n_rows,
                                               int max_slots, bool fallback_subset, bool has_full_head) {
    if (!has_full_head) return true;
    return batch_window_use_subset_head(slot_use_subset, row_slots, n_rows, max_slots, fallback_subset);
}

/// Why batch admission must refuse a request whose windows would share the batch graph banks with the slots that
/// are already live (`Ok` = admit).  A request may join the batch windows only when its graph bank is the one the
/// live slots' windows use:
///   1. a request whose `req_loop_passes` differs from the passes the live windows run (`active_or_boot_loop_passes`:
///      a live slot's passes, or the engine's current/boot value when none is live) while a loop adapter is active
///      - admitting it would silently mutate the GLOBAL loop_adapter_set_passes count under the co-resident slots;
///   2. a request that needs the full head (`needs_full_head`) when only the compact subset head is loaded
///      (`has_full_head` false) - there is no full bank to force the window onto.
enum class BatchAdmit : int { Ok = 0, LoopPassesMismatch = 1, NeedsFullHeadUnavailable = 2 };

inline BatchAdmit batch_admit_check(int req_loop_passes, int active_or_boot_loop_passes, bool has_loop_adapter,
                                    bool needs_full_head, bool has_full_head) {
#ifndef STRATA_NEGCTL_BATCH_LOOP_BYPASS
    if (has_loop_adapter && req_loop_passes != active_or_boot_loop_passes) return BatchAdmit::LoopPassesMismatch;
#else
    // PLANTED FAULT (negative control, tests/core/batch_slot_mode_test.cpp): bypassing the loop-passes guard
    // lets a second slot silently retune the global pass count of the live slots' windows.  The tests must go RED.
    static_cast<void>(req_loop_passes);
    static_cast<void>(active_or_boot_loop_passes);
    static_cast<void>(has_loop_adapter);
#endif
    if (needs_full_head && !has_full_head) return BatchAdmit::NeedsFullHeadUnavailable;
    return BatchAdmit::Ok;
}

}  // namespace strata::core
