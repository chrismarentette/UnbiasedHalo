// include/strata/core/batch_penalty_rows.hpp - the batch window's per-row penalty histories (unbiased-halo:bfeafd).
//
// A batch verify window holds several slots, some of its slots spanning several rows (the fed-back token plus its
// --batch-mtp drafts).  `Verifier::sample_rows` used to drop the requests' repetition penalties silently
// (`sp.penalty_last_n = 0`): penalized requests sampled WITHOUT their histories in batch, so their picks diverged
// from the same request decoded solo.  This header builds the per-row histories a batch window needs, so a row's
// pick sees EXACTLY the history solo `strata::kernels::penalty_rows` would stage for that token position:
//
//   * row (slot s, intra-slot offset k) counts the trailing window of up to min(penalty_last_n, cap) tokens of
//     `tail_s` (the tokens slot s's state has consumed) followed by `window_s[0..k]` (the fed-back token at [0]
//     and the drafts before that row), most recent LAST - including the earlier draft tokens of the same slot;
//   * a slot with penalty_last_n <= 0 yields hist_len == 0 rows (the greedy / unpenalized path is untouched);
//   * no token of slot A ever enters a row of slot B.
//
// PURE: no CUDA or HIP header is included here, so the host unit test (tests/core/batch_penalty_rows_test.cpp)
// compiles and runs it on the plain CPU toolchain (and the engine's hot path stays allocation-free: the caller
// owns the device buffer and re-uploads this matrix before every window).
//
// Planted negative controls for the unit test (compile-time only, NEVER runtime switches - the closed-world
// STRATA_* env ceiling is unchanged):
//   -DSTRATA_NEGCTL_BATCH_PENALTY_ZERO : every row is built as if penalty_last_n == 0 (the pre-bfeafd bug:
//                                        penalties dropped); the parity tests MUST fail (RED).
//   -DSTRATA_NEGCTL_BATCH_PENALTY_LEAK : rows read the PREVIOUS slot's tail (cross-slot contamination); the
//                                        multi-slot isolation tests MUST fail (RED).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::core {

/// The penalty_last_n a batch row actually applies: clamped safely to [0, min(row_hist_len, cap)]. 0 whenever the
/// slot has no penalties (penalty_last_n <= 0), its row holds no history, or cap <= 0.
inline int batch_row_effective_penalty_n(int slot_penalty_last_n, int row_hist_len, int cap) {
    int hi = std::min(row_hist_len, cap);
    if (hi < 0) hi = 0;
    if (slot_penalty_last_n <= 0 || hi <= 0) return 0;
    return slot_penalty_last_n < hi ? slot_penalty_last_n : hi;
}

/// One slot's inputs for one verify window.
struct BatchPenaltySlot {
    const int32_t* tail = nullptr;   ///< the tokens the slot's state consumed BEFORE the window (null when n_tail == 0)
    long long n_tail = 0;            ///< how many
    const int32_t* window = nullptr; ///< the slot's rows, in order: the fed-back token at [0], its drafts at [1..]
    int n_window = 0;                ///< tokens in `window`; a row's k is clamped into it (never read past the end)
    int penalty_last_n = 0;          ///< the slot's request penalty_last_n; <= 0: no penalties, hist_len stays 0
};

/// One window row: which slot it samples, and its offset inside that slot's window tokens (0 = the fed-back token,
/// k > 0 = a draft row, whose history also counts window[0..k-1] of the same slot).
struct BatchPenaltyRow {
    int slot = -1;   ///< index into the slots array (out of range: the row gets hist_len 0)
    int k = 0;       ///< intra-slot window offset (negative: the row gets hist_len 0)
};

/// The flat (n_rows x cap) penalty-history matrix for one batch window, plus the per-row effective lengths -
/// the batch analogue of what solo `strata::kernels::penalty_rows` stages into the engine's history buffer.
struct BatchPenaltyRows {
    std::vector<int32_t> hist;   ///< rows of `cap` slots; the row's LAST hist_len[t] entries are its trailing
                                 ///< window (most recent last), every other slot -1 (never counted, always safe)
    std::vector<int> hist_len;   ///< per row: the stored window's length == the penalty_last_n that row applies
                                 ///< (0: no penalties, the sampler call stays byte-for-byte the neutral one)
};

/// Build the matrix INTO `out` (the hot-loop form: `out`'s vectors keep their capacity, so a reused
/// BatchPenaltyRows allocates nothing after warm-up).  `rows` are the window's rows in window order; slot s may
/// own several rows with rising k, and slots need not appear at all. A null/empty argument or an out-of-range
/// row yields all-zero rows rather than a crash. Deterministic.
inline void build_batch_penalty_rows(const BatchPenaltySlot* slots, int n_slots, const BatchPenaltyRow* rows,
                                     int n_rows, int cap, BatchPenaltyRows& out) {
    out.hist.clear();
    out.hist_len.clear();
    if (n_rows <= 0 || cap <= 0) return;
    out.hist.assign((size_t) n_rows * (size_t) cap, -1);
    out.hist_len.assign((size_t) n_rows, 0);
    if (rows == nullptr || slots == nullptr || n_slots <= 0) return;
#if defined(STRATA_NEGCTL_BATCH_PENALTY_ZERO)   // planted break (bfeafd negctl): penalties dropped, as pre-bfeafd
    (void) slots;
    (void) n_slots;
    (void) rows;
    return;
#endif
    for (int t = 0; t < n_rows; ++t) {
        const int s = rows[t].slot;
        const int k = rows[t].k;
        if (s < 0 || s >= n_slots || k < 0) continue;   // a broken row: hist_len 0, the row stays -1
        const BatchPenaltySlot& sl = slots[(size_t) s];
        if (sl.penalty_last_n <= 0 || sl.window == nullptr || sl.n_window <= 0) continue;   // unpenalized: no work
        const int k_eff = k < sl.n_window ? k : sl.n_window - 1;        // never index past the caller's window
        const long long n_tail = sl.n_tail > 0 && sl.tail != nullptr ? sl.n_tail : 0;
        const long long avail = n_tail + k_eff + 1;                     // tail + window[0..k], as solo's penalty_rows
        const int h = std::min(sl.penalty_last_n, cap);                 // the window solo would stage
        if (h <= 0) continue;
        const int take = (int) std::min<long long>(h, avail);
        int32_t* row = out.hist.data() + (size_t) t * (size_t) cap;
#if defined(STRATA_NEGCTL_BATCH_PENALTY_LEAK)   // planted break: read the PREVIOUS slot's tail into this row
        const BatchPenaltySlot& leak = slots[(size_t) ((s + n_slots - 1) % n_slots)];
        const int32_t* ltail = leak.n_tail > 0 && leak.tail != nullptr ? leak.tail : nullptr;
        const long long lcount = ltail != nullptr ? std::min<long long>({leak.n_tail, avail, (long long) cap}) : 0;
        for (long long i = 0; i < lcount; ++i) row[cap - lcount + i] = ltail[(size_t) (leak.n_tail - lcount + i)];
        const int32_t* lwin = ltail != nullptr ? nullptr : leak.window;
        const int lk = leak.n_window > 0 ? std::min({k_eff, leak.n_window - 1, cap - 1}) : -1;
        if (lwin != nullptr && lk >= 0)
            for (int i = 0; i <= lk; ++i) row[cap - 1 - i] = lwin[(size_t) i];
        out.hist_len[(size_t) t] = take;
        continue;
#endif
        // the trailing window, most recent LAST: walk back k + 1 + (take - 1) at most through window then tail
        for (int j = 0; j < take; ++j) {
            const long long i = avail - take + j;                       // index into (tail, window[0..k])
            row[cap - take + j] = i < n_tail ? sl.tail[(size_t) i] : sl.window[(size_t) (i - n_tail)];
        }
        out.hist_len[(size_t) t] = take;
    }
}

/// The convenience form (unit tests, cold paths): builds into a fresh BatchPenaltyRows.
inline BatchPenaltyRows build_batch_penalty_rows(const BatchPenaltySlot* slots, int n_slots,
                                                 const BatchPenaltyRow* rows, int n_rows, int cap) {
    BatchPenaltyRows out;
    build_batch_penalty_rows(slots, n_slots, rows, n_rows, cap, out);
    return out;
}

}  // namespace strata::core
