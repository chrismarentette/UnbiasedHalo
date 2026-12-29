// include/strata/core/sampler_topk.hpp - fast CPU top-k DIRECT-LOGIT EXTRACTION for the host samplers.
//
// The host decode samplers (src/qwen35/q36_engine.cu's `sample()` is the hot one) pick the k best logits of a
// 151k-262k vocabulary EVERY TOKEN.  The straightforward form builds an index vector of the whole vocabulary
// and `std::partial_sort`s it: a ~1 MB allocation per step, one dependent indirection per comparison, and a
// sort that touches all n_vocab entries - while k is 20, 40, 64.  The upstream win this mirrors
// (ggml-org/llama.cpp@fd36a77c) extracts the top-k DIRECTLY from the logits in one bounded pass: a
// k-slot ordered buffer, and a token that cannot beat the current k-th best - the overwhelming majority -
// costs one compare and nothing else.
//
// THE CONTRACT IS EXACTNESS, not approximation:
//
//   * Canonical order is logit DESCENDING, id ASCENDING on ties.  That comparator is a STRICT TOTAL ORDER
//     (no two entries compare equal), so the extracted list equals the head of a full std::sort of the whole
//     vocabulary, in order, element for element.  Ties therefore break deterministically at ANY k, and a
//     T=0 greedy pick (the head) equals std::max_element's first-maximum = the LOWEST tied id.
//   * Probability chains downstream see the same values in the same order, so sampled paths (T>0) are
//     bit-exact against the full-sort reference, not "equal up to tie shuffling" - an UNORDERED tie
//     comparator (plain `lg[a] > lg[b]`) leaves the tie order up to the algorithm, and equal-probability
//     tokens drawn against a cumulative threshold are NOT then reproducible: the tie order is part of the
//     sample.  The total order is what makes the draw reproducible.
//   * NaN/Inf guard: `topk_before()` / `topk_value_better()` use an explicit NaN-aware strict weak ordering
//     so NaN sorts strictly after every non-NaN value including `-inf` (never mapped to `-inf`, which would
//     let a lower-id NaN beat `-inf`).  A NaN logit is ranked last and only surfaces when fewer than k
//     non-NaN logits exist; +Inf ranks first.  No UB, deterministic on garbage input.
//
// Complexity: one pass, O(n) compares; shifts are bounded by the k window.  For k beyond kDirectWindow
// (or k >= n) the direct buffer would do O(n*k) adjacent shifts, so those paths sort a DIRECT (logit, id)
// pair array with the same total comparator via partial_sort - still no index-vector indirection, and the
// total order makes partial_sort's answer unique.
//
// The unit test tests/core/sampler_topk_test.cpp pins bit-exact parity against a full-sort reference across
// ties, NaN/Inf, k in {1, 5, 40, n_vocab}, T=0 greedy and seeded T>0 sampling.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace strata::core {

struct TopKPick {
    float logit;      // the ORIGINAL value (a NaN is preserved for the caller to see; only RANKING avoids it)
    int32_t id;
};

// k above this, the bounded insertion window would cost more shifting than sorting a pair array; sampled
// chains never ask for a k near this in practice (top_k is 1..64).
inline constexpr int kTopKDirectWindow = 256;

/// True iff logit `a` strictly beats logit `b` in canonical order (any non-NaN, including -inf, beats NaN).
inline bool topk_value_better(float a, float b) {
    const bool a_nan = std::isnan(a);
    const bool b_nan = std::isnan(b);
    if (a_nan != b_nan) return !a_nan;
    return !a_nan && a > b;
}

/// The canonical total order: logit descending (NaN strictly after every non-NaN including -inf),
/// id ascending on equal values (including two NaNs or two -infs).
inline bool topk_before(const TopKPick& a, const TopKPick& b) {
    const bool a_nan = std::isnan(a.logit);
    const bool b_nan = std::isnan(b.logit);
    if (a_nan != b_nan) return !a_nan;
    if (a_nan) return a.id < b.id;
    return a.logit != b.logit ? a.logit > b.logit : a.id < b.id;
}

/// Extract the k highest (logit, id) pairs of `logits[0..n)` into `out` (capacity >= k), in canonical order.
/// Returns m = min(k, n); `out[0..m)` is EXACTLY the head of the full sort of all n pairs.  Writes nothing
/// and returns 0 on empty/null input or k <= 0.
inline int top_k_extract(const float* logits, int n, int k, TopKPick* out) {
    if (logits == nullptr || out == nullptr || n <= 0 || k <= 0) return 0;
    if (k >= n) {                                   // whole vocabulary: sort the pairs directly
        for (int i = 0; i < n; ++i) out[i] = TopKPick{logits[i], i};
        std::sort(out, out + n, topk_before);
        return n;
    }
    if (k > kTopKDirectWindow) {                    // large k: direct pair array, no index indirection
        std::vector<TopKPick> all((size_t) n);
        for (int i = 0; i < n; ++i) all[(size_t) i] = TopKPick{logits[i], i};
        std::partial_sort(all.begin(), all.begin() + k, all.end(), topk_before);
        for (int i = 0; i < k; ++i) out[i] = all[(size_t) i];
        return k;
    }
    // Direct extraction: one pass, a k-slot window kept in canonical order, `worst` cached.  A candidate
    // that does not strictly beat the k-th best can never enter (an equal with a higher id is worse, and
    // ids arrive ascending, so every tie after the window's first pass is already decided).
    int cnt = 0;
    for (int i = 0; i < n; ++i) {
        const float v = logits[i];
        if (cnt == k && !topk_value_better(v, out[k - 1].logit)) continue;
        const TopKPick cand{v, i};
        int pos = cnt < k ? cnt : k - 1;
        while (pos > 0 && topk_before(cand, out[pos - 1])) {
            out[pos] = out[pos - 1];
            --pos;
        }
        out[pos] = cand;
        if (cnt < k) ++cnt;
    }
    return cnt;
}

}  // namespace strata::core
