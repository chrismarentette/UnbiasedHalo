// include/strata/core/batch_mtp_budget.hpp - dynamic --batch-mtp depth budget & multi-draft accept loop.
//
// Pure C++20 header (zero CUDA/HIP runtime deps): host CTest compiles cleanly.
//
// batch_mtp_max_drafts: per-slot draft depth D for slot_mtp initialization.
// batch_mtp_step_drafts: how many draft rows a slot may place in the current verify window.
// batch_mtp_accept_prefix: greedy longest-prefix accepted draft count.
#pragma once

#include <algorithm>
#include <cstdint>

namespace strata::core {

/// Compute per-slot draft depth D for --batch-mtp slot drafter initialization.
///
/// Returns the number of draft tokens each slot may generate per round, such that
/// configured_slots * (1 + D) <= verify_max_t.
///
/// Returns 0 (no drafts) when any input is <= 0 or when the budget cannot fit
/// even one draft row per slot.
inline int batch_mtp_max_drafts(int requested_max_t, int configured_slots, int verify_max_t) {
#ifdef STRATA_NEGCTL_MTP_DEPTH_ONE
    // PLANTED FAULT (negative control): clamp back to 1, ignoring the budget.
    // Tests MUST go RED when this is compiled in.
    (void) requested_max_t;
    (void) configured_slots;
    (void) verify_max_t;
    return 1;
#else
    if (configured_slots <= 0 || verify_max_t <= 1 || requested_max_t <= 1) return 0;
    const int per_slot_rows = verify_max_t / configured_slots;
    if (per_slot_rows < 1) return 0;
    const int budget_drafts = per_slot_rows > 1 ? (per_slot_rows - 1) : 0;
    const int req_drafts = requested_max_t - 1;
    return std::min(req_drafts, budget_drafts);
#endif
}

/// Compute how many draft rows (0..max_drafts_cap) a slot may place in the current
/// verify window without exceeding any budget.
///
/// Capped by:
///   - slot_avail_drafts: draft tokens actually produced by slot_mtp
///   - remaining_gen_budget - 1: never emit beyond max_new
///   - remaining_window_rows - 1: never exceed kVerifyMaxT total rows across active slots
///   - max_drafts_cap: the per-slot depth budget D
///
/// Returns the number of draft rows to place (0 if any budget is exhausted).
inline int batch_mtp_step_drafts(int slot_avail_drafts, int remaining_gen_budget,
                                 int max_drafts_cap, int remaining_window_rows) {
    if (slot_avail_drafts <= 0 || remaining_gen_budget <= 1 || remaining_window_rows <= 1 || max_drafts_cap <= 0)
        return 0;
    const int gen_cap = remaining_gen_budget - 1;
    const int window_cap = remaining_window_rows - 1;
    return std::min({slot_avail_drafts, gen_cap, window_cap, max_drafts_cap});
}

/// Compute greedy longest-prefix accepted draft count and return keep = 1 + a.
///
/// out_tokens[k] is the verifier's output at row i+k (the prediction after the
/// token at row i+k-1).  draft_tokens[k] is the k-th draft token placed at row
/// i+k+1.  The accept check is out_tokens[k] == draft_tokens[k] for k = 0..a-1.
///
/// Returns keep = 1 + a (the number of tokens to commit for this slot).
/// The caller handles EOS/stop-token/max_new checks separately.
inline int batch_mtp_accept_prefix(const int32_t* out_tokens, const int32_t* draft_tokens,
                                   int n_drafts,
                                   int32_t /*eos_or_stop_guard_unused_if_handled_by_caller*/) {
    if (out_tokens == nullptr || draft_tokens == nullptr || n_drafts <= 0)
        return 1;  // no drafts -> keep = 1 (base token only)
#ifdef STRATA_NEGCTL_MTP_ACCEPT_OFF1
    // PLANTED FAULT (negative control): break prefix match by comparing
    // out_tokens[k] against draft_tokens[k+1] instead of draft_tokens[k].
    // Tests MUST go RED when this is compiled in.
    int a = 0;
    while (a + 1 < n_drafts && out_tokens[a] == draft_tokens[a + 1]) ++a;
    return 1 + a;
#else
    int a = 0;
    while (a < n_drafts && out_tokens[a] == draft_tokens[a]) ++a;
    return 1 + a;
#endif
}

}  // namespace strata::core