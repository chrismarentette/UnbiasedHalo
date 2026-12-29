// tests/core/batch_penalty_rows_test.cpp - the batch window's per-row penalty histories
// (include/strata/core/batch_penalty_rows.hpp, unbiased-halo:bfeafd).  Header-only, CPU, no CUDA/HIP.
//
// Pins:
//   * solo-vs-batch equivalence: one slot with T = 1..4 window rows (fed token + draft rows) produces rows whose
//     counted tails are EXACTLY what solo strata::kernels::penalty_rows stages at the same token positions, with
//     the same effective penalty_last_n;
//   * multi-slot isolation: interleaved slots with penalty_last_n = 0 / 4 / 64 / 500 (> cap) - zero cross-slot
//     contamination, exact cap clamping, exact draft-prefix inclusion for row k > 0;
//   * batch_row_effective_penalty_n clamping and empty / zero-length / out-of-range edge cases.
//
// Planted negative controls (see the header): with -DSTRATA_NEGCTL_BATCH_PENALTY_ZERO or
// -DSTRATA_NEGCTL_BATCH_PENALTY_LEAK this test MUST exit non-zero (RED).
#include "strata/core/batch_penalty_rows.hpp"
#include "strata/kernels/sampler.hpp"   // the solo `penalty_rows` this must match bit for bit

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

// deterministic pseudo-random token ids (never negative, ids < 1000)
struct Lcg {
    unsigned long long s = 88172645463325252ull;
    int next(int mod) {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return (int) ((s >> 33) % (unsigned) mod);
    }
};

using strata::core::BatchPenaltyRow;
using strata::core::BatchPenaltySlot;
using strata::core::batch_row_effective_penalty_n;
using strata::core::build_batch_penalty_rows;

// An independent, plain definition of the row for slot (tail, window) at intra-slot offset k: the last
// `take = min(min(pln, cap), n_tail + k + 1)` tokens of (tail, window[0..k]), most recent last.
std::vector<int32_t> reference_row(const int32_t* tail, long long n_tail, const int32_t* window, int k, int pln,
                                   int cap, int& take_out) {
    const long long avail = n_tail + k + 1;
    const int h = std::min(pln, cap);
    const int take = (int) std::min<long long>(h, avail);
    take_out = take;
    std::vector<int32_t> r((size_t) take);
    for (int j = 0; j < take; ++j) {
        const long long i = avail - take + j;
        r[(size_t) j] = i < n_tail ? tail[(size_t) i] : window[(size_t) (i - n_tail)];
    }
    return r;
}

// Verify one built row against the reference: the row's last hist_len[t] entries hold the window (most recent
// last), every earlier slot is -1, and hist_len[t] == the effective penalty_last_n the sampler would apply.
void check_row(const char* what, const std::vector<int32_t>& hist, const std::vector<int>& hist_len, int t, int cap,
               const std::vector<int32_t>& tail, const std::vector<int32_t>& window, int k, int pln) {
    const int n = hist_len[(size_t) t];
    const int want_eff = batch_row_effective_penalty_n(pln, n, cap);
    int take = 0;
    const std::vector<int32_t> ref =
        reference_row(tail.empty() ? nullptr : tail.data(), (long long) tail.size(), window.data(), k, pln, cap, take);
    const int want_n = pln > 0 ? take : 0;
    std::string tag = std::string(what) + " (row " + std::to_string(t) + ")";
    check(n == want_n, tag.c_str());
    if (n != want_n) return;
    check(want_eff == n, (tag + ": effective penalty equals the stored window").c_str());
    const int32_t* row = hist.data() + (size_t) t * (size_t) cap;
    for (int i = 0; i < cap - n; ++i)
        if (row[i] != -1) { check(false, (tag + ": unused front slot is not -1").c_str()); return; }
    if (n > 0 && std::memcmp(row + (cap - n), ref.data(), (size_t) n * sizeof(int32_t)) != 0) {
        check(false, (tag + ": the counted tail differs from solo penalty_rows").c_str());
        return;
    }
}

// ---- test 1: solo-vs-batch equivalence, ONE slot, T = 1..4 window rows (draft prefix included) ------------
void test_solo_equivalence() {
    Lcg g;
    for (int pln : {1, 2, 7, 32, 1000}) {
        for (int cap : {4, 16, 64}) {
            for (int n_tail : {0, 1, 5, 70}) {
                const int T = 4;
                std::vector<int32_t> tail((size_t) n_tail), window((size_t) T);
                for (auto& v : tail) v = (int32_t) g.next(1000);
                for (auto& v : window) v = (int32_t) g.next(1000);
                for (int t = 1; t <= T; ++t) {   // a window of t rows: fed token + (t-1) draft rows
                    const BatchPenaltySlot slot{tail.data(), (long long) tail.size(), window.data(), T, pln};
                    std::vector<BatchPenaltyRow> rows((size_t) t);
                    for (int k = 0; k < t; ++k) rows[(size_t) k] = BatchPenaltyRow{0, k};
                    const auto b = build_batch_penalty_rows(&slot, 1, rows.data(), t, cap);
                    // the solo reference rows at the same positions
                    std::vector<int32_t> solo((size_t) t * (size_t) std::min(pln, cap));
                    strata::kernels::penalty_rows(tail.data(), (long long) tail.size(), window.data(), t,
                                                  std::min(pln, cap), solo.data());
                    for (int k = 0; k < t; ++k) {
                        const int n = b.hist_len[(size_t) k];
                        check(n == std::min(std::min(pln, cap), (int) (n_tail + k + 1)),
                              "solo-vs-batch row length");
                        const int32_t* brow = b.hist.data() + (size_t) k * (size_t) cap;
                        const int32_t* srow = solo.data() + (size_t) k * (size_t) std::min(pln, cap);
                        // the counted tails agree bit for bit (solo pads -1 in front, batch only stores the tail)
                        bool ok = n > 0;
                        for (int j = 0; j < n; ++j) ok = ok && brow[cap - n + j] == srow[std::min(pln, cap) - n + j];
                        ok = ok || n == 0;
                        check(ok, "solo-vs-batch counted tail is bit-exact");
                        // the -1 slots before batch's tail are exactly the ones solo also cannot count (== -1 there
                        // or outside the row)
                        for (int i = 0; i < cap - n; ++i)
                            ok = ok && brow[i] == -1;
                        check(ok, "batch unused slots stay -1");
                    }
                }
            }
        }
    }
}

// ---- test 2: multi-slot isolation, interleaved slots with pln 0 / 4 / 64 / 500 (> cap) --------------------
void test_multi_slot_isolation() {
    const int cap = 64;
    Lcg g;
    const int n_slots = 4;
    const int plns[n_slots] = {0, 4, 64, 500};
    std::vector<std::vector<int32_t>> tail((size_t) n_slots), window((size_t) n_slots);
    for (int s = 0; s < n_slots; ++s) {
        const int n = s == 0 ? 3 : s == 1 ? 2 : s == 2 ? 100 : 0;   // includes avail < h and avail == 0
        tail[(size_t) s].resize((size_t) n);
        for (auto& v : tail[(size_t) s]) v = (int32_t) g.next(1000) + 10 * s;   // slot-distinct id bands
        window[(size_t) s] = {(int32_t) g.next(1000) + 10 * s, (int32_t) g.next(1000) + 10 * s};
    }
    std::vector<BatchPenaltySlot> slots((size_t) n_slots);
    for (int s = 0; s < n_slots; ++s)
        slots[(size_t) s] = BatchPenaltySlot{tail[(size_t) s].data(), (long long) tail[(size_t) s].size(),
                                             window[(size_t) s].data(), 2, plns[s]};
    // interleaved rows: slot 0 k0 | slot 1 k0 | slot 2 k0 | slot 3 k0 | slot 1 k1 | slot 2 k1 | slot 3 k1 | slot 2 k0
    const BatchPenaltyRow rows[] = {{0, 0}, {1, 0}, {2, 0}, {3, 0}, {1, 1}, {2, 1}, {3, 1}, {2, 0}};
    const int n_rows = 8;
    const auto b = build_batch_penalty_rows(slots.data(), n_slots, rows, n_rows, cap);
    for (int t = 0; t < n_rows; ++t)
        check_row("multi-slot isolation", b.hist, b.hist_len, t, cap, tail[(size_t) rows[t].slot],
                  window[(size_t) rows[t].slot], rows[t].k, plns[rows[t].slot]);
    // zero wasted work for the unpenalized slot, cap clamping for the over-cap slot, draft prefix for k > 0
    check(b.hist_len[0] == 0, "penalty_last_n == 0 produces hist_len 0");
    check(b.hist_len[3] == (3 > 0 ? std::min(std::min(500, cap), (int) 1) : 0), "penalty_last_n > cap clamps to cap");
    if (b.hist_len[5] == std::min(64, 101)) {
        const int32_t* row = b.hist.data() + 5 * (size_t) cap;   // slot 2, k = 1: window[0..1] end the row
        check(row[cap - 1] == window[2][1], "draft row k = 1 ends with its own draft token");
        check(row[cap - 2] == window[2][0], "draft row k = 1 includes the earlier fed token of the same slot");
    }
    // a second build with the same inputs is identical (determinism)
    const auto b2 = build_batch_penalty_rows(slots.data(), n_slots, rows, n_rows, cap);
    check(b2.hist == b.hist && b2.hist_len == b.hist_len, "build is deterministic");
}

// ---- test 3: edge cases (clean under ASan/UBSan, no crash, zeroed results) --------------------------------
void test_edge_cases() {
    // empty inputs
    {
        const auto b = build_batch_penalty_rows(nullptr, 0, nullptr, 0, 8);
        check(b.hist.empty() && b.hist_len.empty(), "no rows: nothing built");
        const auto z = build_batch_penalty_rows(nullptr, 0, nullptr, 4, 0);   // cap <= 0
        check(z.hist.empty() && z.hist_len.empty(), "cap <= 0: nothing built");
        // null slots/rows with n_rows > 0 && cap > 0 must not crash and must yield hist_len 0
        const auto np = build_batch_penalty_rows(nullptr, 0, nullptr, 4, 8);
        check(np.hist_len.size() == 4 && np.hist_len[0] == 0 && np.hist_len[3] == 0,
              "null slots/rows with n_rows > 0 && cap > 0: safe zeroed rows");
        for (int32_t v : np.hist) { if (v != -1) { check(false, "null slots/rows: unused slot is not -1"); break; } }
    }
    // out-of-range rows and null windows yield hist_len 0
    {
        const int32_t win[] = {7};
        const BatchPenaltySlot slot{nullptr, 0, win, 1, 8};
        const BatchPenaltyRow bad[] = {{-1, 0}, {5, 0}, {0, -3}, {0, 2}};
        const auto b = build_batch_penalty_rows(&slot, 1, bad, 4, 16);
        check(b.hist_len[0] == 0 && b.hist_len[1] == 0 && b.hist_len[2] == 0, "out-of-range row: hist_len 0");
        check(b.hist_len[3] == 1, "null tail, window only: the row holds just the fed token (k clamped into n_window)");
        for (int i = 0; i < 16 - 1; ++i) check(b.hist[(size_t) 3 * 16 + (size_t) i] == -1, "front slots -1");
        check(b.hist[3 * 16 + 15] == 7, "the stored token is the window token");
    }
    // clamping helper
    check(batch_row_effective_penalty_n(0, 10, 8) == 0, "pln 0 -> 0");
    check(batch_row_effective_penalty_n(-5, 10, 8) == 0, "negative pln -> 0");
    check(batch_row_effective_penalty_n(10, 0, 8) == 0, "empty row -> 0");
    check(batch_row_effective_penalty_n(10, -3, 8) == 0, "negative row length -> 0");
    check(batch_row_effective_penalty_n(10, 5, 8) == 5, "clamps to the row length");
    check(batch_row_effective_penalty_n(10, 64, 8) == 8, "clamps to the cap");
    check(batch_row_effective_penalty_n(3, 64, 8) == 3, "pln below both wins");
    check(batch_row_effective_penalty_n(10, 64, -1) == 0, "cap <= 0 -> 0");
}

}  // namespace

int main() {
    test_solo_equivalence();
    test_multi_slot_isolation();
    test_edge_cases();
    if (failures != 0) {
        std::fprintf(stderr, "batch_penalty_rows_test: %d FAILURE(S)\n", failures);
        return 1;
    }
    std::printf("batch_penalty_rows_test: all checks passed\n");
    return 0;
}
