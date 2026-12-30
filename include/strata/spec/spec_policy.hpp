// include/strata/spec/spec_policy.hpp - shared speculative decoding policy & per-request telemetry core.
//
// Header-only C++17/20.  Mirrors the proven UnbiasedHalo speculative controller (src/hy4flash/run/hy4_spec.hip.h)
// and the spec telemetry fields of include/strata/spec/draft_source.hpp in a reusable host/device-friendly form:
//
//   * SpecRequestStats     - per-request delta counters, saturating/monotonic safe, with the 0..8 acceptance histogram;
//   * AdaptiveKPolicy      - deterministic adaptive-K selection + EMA plain-step backoff/probe/recovery state machine
//                            (fixed-K mode when adaptive == false), clamped to [0, k_max];
//   * TreeVerifyBudget     - clamped effective K and tree/verify slot budget from DraftCaps + SpecTelemetry.
//
// Planted negative controls (each compiles a real defect; the test MUST exit non-zero under them):
//   -DSTRATA_NEGCTL_SPEC_POLICY_LEAK        : reset() leaks the previous request's drafts/histogram;
//   -DSTRATA_NEGCTL_SPEC_POLICY_K_UNCLAMPED : effective K ignores k_max / hard cap;
//   -DSTRATA_NEGCTL_SPEC_POLICY_BAD_DELTA   : delta_since() underflows (wraps) when current < prev.
#pragma once

#include "strata/spec/draft_source.hpp"

#include <array>
#include <cstdint>

namespace strata::spec {

// ---------------------------------------------------------------------------------------------------------------
// Saturating uint64 helpers (zero wrap-through, safe under adversarial/overflow counters).
// ---------------------------------------------------------------------------------------------------------------
namespace detail {

inline constexpr uint64_t sat_max_u64 = ~uint64_t{0};

inline uint64_t sat_add(uint64_t a, uint64_t b) noexcept {
    return b > sat_max_u64 - a ? sat_max_u64 : a + b;
}

inline uint64_t sat_inc(uint64_t a) noexcept { return a == sat_max_u64 ? sat_max_u64 : a + 1; }

inline uint64_t sat_sub(uint64_t a, uint64_t b) noexcept {
#if defined(STRATA_NEGCTL_SPEC_POLICY_BAD_DELTA)
    return a - b;  // planted break: unsigned wrap when a < b
#else
    return a >= b ? a - b : 0;
#endif
}

inline bool finite_positive(double x) noexcept { return x > 0.0 && x < 1.0e300; }

inline double finite_or(double x, double fallback) noexcept {
    return (x <= 1.0e300 && x >= -1.0e300) ? x : fallback;
}

inline int clamp_int(int v, int lo, int hi) noexcept { return v < lo ? lo : (v > hi ? hi : v); }

inline int effective_k_clamp(int requested, int k_max) noexcept {
#if defined(STRATA_NEGCTL_SPEC_POLICY_K_UNCLAMPED)
    (void) k_max;
    return requested < 0 ? 0 : requested;  // planted break: ignores k_max
#else
    k_max = clamp_int(k_max, 0, 8);
    if (requested < 0) return 0;
    return requested > k_max ? k_max : requested;
#endif
}

}  // namespace detail

// ---------------------------------------------------------------------------------------------------------------
// SpecRequestStats: exact per-request speculative accounting (no cross-request leakage on reset / delta).
// ---------------------------------------------------------------------------------------------------------------
struct SpecRequestStats {
    static constexpr int kAcceptHistBins = 9;  // accepted drafts per verify step, bins 0..8 (8 = capped)

    uint64_t verify_steps = 0;           ///< speculative verify steps executed (draft window > 0)
    uint64_t draft_tokens_offered = 0;   ///< total draft tokens offered to verify
    uint64_t draft_tokens_accepted = 0;  ///< total draft tokens accepted by verify
    uint64_t plain_steps = 0;            ///< plain (non-speculative) decode steps
    uint64_t backoff_events = 0;         ///< adaptive controller backoff transitions
    uint64_t probe_events = 0;           ///< adaptive controller probe transitions
    std::array<uint64_t, kAcceptHistBins> acceptance_histogram{};  ///< accepted drafts per verify step, 0..8

    /// Record one speculative verify step.  `offered` is clamped at 0; `accepted` is clamped to [0, offered].
    void record_verify_step(int offered, int accepted) noexcept {
        verify_steps = detail::sat_inc(verify_steps);
        const uint64_t off = offered > 0 ? static_cast<uint64_t>(offered) : 0;
        draft_tokens_offered = detail::sat_add(draft_tokens_offered, off);
        uint64_t acc = accepted > 0 ? static_cast<uint64_t>(accepted) : 0;
        if (acc > off) acc = off;
        draft_tokens_accepted = detail::sat_add(draft_tokens_accepted, acc);
        const uint64_t bin64 = acc > 8 ? 8 : acc;
        acceptance_histogram[static_cast<size_t>(bin64)] =
            detail::sat_inc(acceptance_histogram[static_cast<size_t>(bin64)]);
    }

    /// Record one plain decode step (--draft off: verify/offered/accepted/histogram stay zero).
    void record_plain_step() noexcept { plain_steps = detail::sat_inc(plain_steps); }
    void record_backoff() noexcept { backoff_events = detail::sat_inc(backoff_events); }
    void record_probe() noexcept { probe_events = detail::sat_inc(probe_events); }

    /// Fresh request: zero every counter and histogram bin.
    void reset() noexcept {
#if defined(STRATA_NEGCTL_SPEC_POLICY_LEAK)
        // planted break: previous request's draft totals and histogram survive reset
        const uint64_t off = draft_tokens_offered;
        const uint64_t acc = draft_tokens_accepted;
        const auto hist = acceptance_histogram;
        *this = SpecRequestStats{};
        draft_tokens_offered = off;
        draft_tokens_accepted = acc;
        acceptance_histogram = hist;
#else
        *this = SpecRequestStats{};
#endif
    }

    /// Point-in-time copy for per-request snapshots.
    SpecRequestStats snapshot() const noexcept { return *this; }

    /// Saturating field-by-field delta from an earlier snapshot (monotonic safe: never wraps).
    SpecRequestStats delta_since(const SpecRequestStats& prev) const noexcept {
        SpecRequestStats d;
        d.verify_steps = detail::sat_sub(verify_steps, prev.verify_steps);
        d.draft_tokens_offered = detail::sat_sub(draft_tokens_offered, prev.draft_tokens_offered);
        d.draft_tokens_accepted = detail::sat_sub(draft_tokens_accepted, prev.draft_tokens_accepted);
        d.plain_steps = detail::sat_sub(plain_steps, prev.plain_steps);
        d.backoff_events = detail::sat_sub(backoff_events, prev.backoff_events);
        d.probe_events = detail::sat_sub(probe_events, prev.probe_events);
        for (int i = 0; i < kAcceptHistBins; ++i)
            d.acceptance_histogram[static_cast<size_t>(i)] =
                detail::sat_sub(acceptance_histogram[static_cast<size_t>(i)],
                                prev.acceptance_histogram[static_cast<size_t>(i)]);
        return d;
    }

    double acceptance_rate() const noexcept {
        return draft_tokens_offered == 0
                   ? 0.0
                   : static_cast<double>(draft_tokens_accepted) / static_cast<double>(draft_tokens_offered);
    }

    /// Tokens committed per decode step: each verify step commits 1 + accepted drafts; each plain step commits 1.
    double tokens_per_step() const noexcept {
        const uint64_t steps = detail::sat_add(verify_steps, plain_steps);
        if (steps == 0) return 0.0;
        const uint64_t committed =
            detail::sat_add(detail::sat_add(verify_steps, draft_tokens_accepted), plain_steps);
        return static_cast<double>(committed) / static_cast<double>(steps);
    }
};

// ---------------------------------------------------------------------------------------------------------------
// AdaptiveKPolicy: deterministic adaptive-K + EMA backoff/probe/recovery state machine.
//
// Thresholds mirror src/hy4flash/run/hy4_spec.hip.h:
//   * warm-up window: last 8 speculative iterations (ms, committed tokens);
//   * no decision before 3 observations; slow threshold = plain EMA * 1.25 for n < 5, else plain EMA * 1.0;
//   * backoff: plain_left = P, P doubles up to 256 (plain_left reset when it reaches 0 -> probe);
//   * recovery: after a full 8-observation window with ms/token < 0.9 * plain EMA, P resets to the initial 8.
// Cost model for adaptive K matches hy4's choose_k: argmax_k (1 + E_k) / tver(k + 1) against plain 1/tp using
// the calibrated per-position conditional acceptances and the DM shape prior.  Zero floating-point UB: NaN/inf
// inputs are ignored/clamped, never divide by zero.
// ---------------------------------------------------------------------------------------------------------------
struct AdaptiveKConfig {
    int k_max = 7;                      // drafted tokens per step (clamped to [0, kHardMaxK])
    bool adaptive = true;               // false: fixed-K mode (no cost model, no backoff)
    int initial_plain_steps = 2;        // calibrate plain step time first (matches hy4 Spec ctor)
    int plain_backoff_init = 8;         // P
    int plain_backoff_max = 256;        // P ceiling
    int window_size = 8;                // speculative iteration window
    int warmup_iters = 3;               // no backoff decision below this window fill
    double slow_ratio_warmup = 1.25;    // slow threshold multiplier while n < 5
    double slow_ratio = 1.0;            // slow threshold multiplier at steady state
    double recover_ratio = 0.9;         // recovery threshold against plain EMA
    double plain_ema = 0.2;             // EMA weight for plain step ms (hy4: 0.8 old + 0.2 new)
    double plain_default_ms = 46.0;     // verify cost prior when plain ms not measured yet
};

class AdaptiveKPolicy {
public:
    static constexpr int kHardMaxK = 8;         // histogram spans accepted drafts 0..8
    static constexpr int kHardMaxWindow = 16;   // iteration window cap
    static constexpr int kHardMaxBackoff = 65536;
    using Config = AdaptiveKConfig;

    enum class IterOutcome { None, Backoff, Recovery };

    explicit AdaptiveKPolicy(Config cfg = {}) noexcept : cfg_(sanitize(cfg)) { reset_request(); }

    void reset_request() noexcept {
        plain_left_ = cfg_.adaptive ? cfg_.initial_plain_steps : 0;
        backoff_len_ = cfg_.plain_backoff_init;
        plain_ms_ = 0.0;
        win_count_ = 0;
        probing_ = false;
        backoff_events_ = 0;
        probe_events_ = 0;
        recovery_events_ = 0;
    }

    int k_max() const noexcept { return cfg_.k_max; }
    bool adaptive() const noexcept { return cfg_.adaptive; }
    int plain_left() const noexcept { return plain_left_; }
    int backoff_span() const noexcept { return backoff_len_; }
    bool probing() const noexcept { return probing_; }
    double plain_ms() const noexcept { return plain_ms_; }
    uint64_t backoff_events() const noexcept { return backoff_events_; }
    uint64_t probe_events() const noexcept { return probe_events_; }
    uint64_t recovery_events() const noexcept { return recovery_events_; }

    bool use_plain() const noexcept { return cfg_.adaptive && plain_left_ > 0; }

    /// Record one plain step: update plain ms EMA; when the plain window expires enter probe state.
    void note_plain_step(double ms) noexcept {
        if (detail::finite_positive(ms)) {
            plain_ms_ = detail::finite_positive(plain_ms_)
                            ? (1.0 - cfg_.plain_ema) * plain_ms_ + cfg_.plain_ema * ms
                            : ms;
        }
        if (plain_left_ > 0) {
            --plain_left_;
            if (plain_left_ == 0) {
                probing_ = true;
                win_count_ = 0;
                probe_events_ = detail::sat_inc(probe_events_);
            }
        }
    }

    /// Choose the draft window K for this step, clamped to [0, k_max] and [0, kHardMaxK].
    /// Fixed-K mode returns min(k_cap, k_max) regardless of probabilities/backoff.  Adaptive mode returns 0 while
    /// in a plain phase and otherwise picks argmax_k (1 + E_k) / tver(k + 1) against 1/tp.
    int choose_k(int k_cap = -1, const float* conditional_accept = nullptr, int n_accept = 0) const noexcept {
        if (!cfg_.adaptive) {
            const int cap = k_cap < 0 ? cfg_.k_max : k_cap;
            return detail::effective_k_clamp(cap, cfg_.k_max);
        }
        if (plain_left_ > 0) return 0;
        const int K = detail::effective_k_clamp(k_cap < 0 ? cfg_.k_max : k_cap, cfg_.k_max);
        if (K <= 0) return 0;
        double tp = detail::finite_positive(plain_ms_) ? plain_ms_ : cfg_.plain_default_ms;
        if (!detail::finite_positive(tp)) tp = 46.0;
        int best = 0;
        double best_rate = 1.0 / tp;
        double expected = 0.0;
        double reach = 1.0;
        for (int k = 1; k <= K; ++k) {
            float pf = (conditional_accept != nullptr && k - 1 < n_accept) ? conditional_accept[k - 1] : 0.0f;
            double p = 0.0;
            if (pf > 0.0f) p = pf > 1.0f ? 1.0 : static_cast<double>(pf);
            reach *= p;
            expected += reach;
            const double dm = k < 8 ? kDm[k] : kDm[7];
            const double tver = tp * (5.1 + 0.127 * dm) / 7.13;
            const double rate = (1.0 + expected) / tver;
            if (rate > best_rate) {
                best_rate = rate;
                best = k;
            }
        }
        return best;
    }

    /// Observe one speculative verify iteration (`ms`, committed tokens): updates the EMA backoff state machine.
    IterOutcome observe_spec_iter(double ms, int tokens_committed) noexcept {
        if (!cfg_.adaptive) return IterOutcome::None;
        if (!detail::finite_positive(ms) || tokens_committed <= 0) return IterOutcome::None;
        if (plain_left_ > 0) return IterOutcome::None;  // plain phase: no speculative iteration to judge
        push_window(ms, tokens_committed);
        const int n = win_count_;
        if (n < cfg_.warmup_iters || !detail::finite_positive(plain_ms_)) return IterOutcome::None;
        double sum_ms = 0.0;
        double sum_tok = 0.0;
        for (int i = 0; i < n; ++i) {
            sum_ms += win_ms_[static_cast<size_t>(i)];
            sum_tok += win_tok_[static_cast<size_t>(i)];
        }
        if (!detail::finite_positive(sum_tok)) return IterOutcome::None;
        const double ratio = sum_ms / sum_tok;
        const double thr = plain_ms_ * (n < 5 ? cfg_.slow_ratio_warmup : cfg_.slow_ratio);
        if (ratio > thr) {
            backoff_events_ = detail::sat_inc(backoff_events_);
            plain_left_ = backoff_len_;
            const int next = backoff_len_ <= cfg_.plain_backoff_max / 2 ? backoff_len_ * 2 : cfg_.plain_backoff_max;
            backoff_len_ = next > cfg_.plain_backoff_max ? cfg_.plain_backoff_max : next;
            win_count_ = 0;
            probing_ = false;
            return IterOutcome::Backoff;
        }
        if (n >= cfg_.window_size && ratio < cfg_.recover_ratio * plain_ms_) {
            const bool recovered = backoff_len_ > cfg_.plain_backoff_init;
            backoff_len_ = cfg_.plain_backoff_init;
            if (recovered) {
                recovery_events_ = detail::sat_inc(recovery_events_);
                return IterOutcome::Recovery;
            }
        }
        return IterOutcome::None;
    }

private:
    // hy4 Spec::DM[1..7] verify ms shape prior for m = k + 1 tokens (m = 1..8).
    static constexpr double kDm[8] = {16.0, 26.5, 35.6, 43.9, 51.4, 58.2, 64.8, 70.8};

    static Config sanitize(Config c) noexcept {
        c.k_max = detail::clamp_int(c.k_max, 0, kHardMaxK);
        c.initial_plain_steps = detail::clamp_int(c.initial_plain_steps, 0, kHardMaxBackoff);
        c.plain_backoff_max = detail::clamp_int(c.plain_backoff_max, 1, kHardMaxBackoff);
        c.plain_backoff_init = detail::clamp_int(c.plain_backoff_init, 1, c.plain_backoff_max);
        c.window_size = detail::clamp_int(c.window_size, 1, kHardMaxWindow);
        c.warmup_iters = detail::clamp_int(c.warmup_iters, 1, c.window_size);
        c.slow_ratio_warmup = detail::finite_or(c.slow_ratio_warmup, 1.25);
        c.slow_ratio = detail::finite_or(c.slow_ratio, 1.0);
        c.recover_ratio = detail::finite_or(c.recover_ratio, 0.9);
        c.plain_ema = detail::finite_or(c.plain_ema, 0.2);
        c.plain_ema = c.plain_ema < 0.0 ? 0.0 : (c.plain_ema > 1.0 ? 1.0 : c.plain_ema);
        c.plain_default_ms = detail::finite_positive(c.plain_default_ms) ? c.plain_default_ms : 46.0;
        return c;
    }

    void push_window(double ms, int tok) noexcept {
        if (win_count_ == cfg_.window_size) {
            for (int i = 1; i < win_count_; ++i) {
                win_ms_[static_cast<size_t>(i - 1)] = win_ms_[static_cast<size_t>(i)];
                win_tok_[static_cast<size_t>(i - 1)] = win_tok_[static_cast<size_t>(i)];
            }
            --win_count_;
        }
        win_ms_[static_cast<size_t>(win_count_)] = ms;
        win_tok_[static_cast<size_t>(win_count_)] = static_cast<double>(tok);
        ++win_count_;
    }

    Config cfg_;
    int plain_left_ = 0;
    int backoff_len_ = 8;
    double plain_ms_ = 0.0;
    int win_count_ = 0;
    std::array<double, kHardMaxWindow> win_ms_{};
    std::array<double, kHardMaxWindow> win_tok_{};
    bool probing_ = false;
    uint64_t backoff_events_ = 0;
    uint64_t probe_events_ = 0;
    uint64_t recovery_events_ = 0;
};

// ---------------------------------------------------------------------------------------------------------------
// TreeVerifyBudget: pure host/shared helper computing clamped effective K and verify/tree slot budgets.
// ---------------------------------------------------------------------------------------------------------------
struct TreeVerifyBudget {
    int requested_k = 0;    ///< caller's requested draft window (after requested_k >= 0 normalization)
    int effective_k = 0;    ///< clamped to [0, min(caps.max_k, kHardMaxK)] (0 = no drafts)
    int verify_slots = 1;   ///< linear verify tile slots including the anchor: 1 + effective_k (<= 9)
    int tree_slots = 1;     ///< branching/tree verify slot budget including the anchor (<= 8 when tree)
    bool allow_chain = false;
    bool allow_tree = false;
    bool allow_slots = false;
};

/// Compute the clamped draft window and verify slot budget for `requested_k` given the source's DraftCaps.
/// caps.max_k <= 0 means "unspecified" (hard-capped at 8).  When supports_tree is set the tree slot budget is
/// scaled by the observed SpecTelemetry acceptance rate (once warmed: >= 8 proposals and >= 16 draft tokens);
/// supports_slots enables extra independent branch slots (up to the 8-slot tree tile), otherwise the tree budget
/// stays on the linear chain slots.  Telemetry nullptr / cold leaves the full 8-slot tree tile.
inline TreeVerifyBudget tree_verify_budget(int requested_k, const DraftCaps& caps,
                                           const SpecTelemetry* telemetry = nullptr) noexcept {
    constexpr int kHardMaxK = AdaptiveKPolicy::kHardMaxK;
    constexpr int kHardTreeSlots = 8;
    TreeVerifyBudget b;
    b.requested_k = requested_k < 0 ? 0 : requested_k;
    const int cap = caps.max_k > 0 ? detail::clamp_int(caps.max_k, 0, kHardMaxK) : kHardMaxK;
    b.effective_k = detail::effective_k_clamp(b.requested_k, cap);
    b.allow_chain = caps.supports_chain;
    b.allow_tree = caps.supports_tree;
    b.allow_slots = caps.supports_slots;
    b.verify_slots = 1 + b.effective_k;
    if (b.verify_slots > kHardMaxK + 1) b.verify_slots = kHardMaxK + 1;

    int tree_cap = kHardTreeSlots;
    if (telemetry != nullptr && telemetry->proposals >= 8 && telemetry->draft_tokens >= 16) {
        uint64_t acc = telemetry->accepted > telemetry->draft_tokens ? telemetry->draft_tokens : telemetry->accepted;
        // 1 + round((kHardTreeSlots - 1) * acc / draft_tokens), integer-only and deterministic.
        const uint64_t num = static_cast<uint64_t>(kHardTreeSlots - 1) * acc + telemetry->draft_tokens / 2;
        uint64_t scaled = 1 + num / telemetry->draft_tokens;
        if (scaled < 1) scaled = 1;
        if (scaled > static_cast<uint64_t>(kHardTreeSlots)) scaled = static_cast<uint64_t>(kHardTreeSlots);
        tree_cap = static_cast<int>(scaled);
    }

    if (b.allow_tree) {
        int raw = b.allow_slots ? (1 + 2 * b.effective_k) : b.verify_slots;
        if (raw < 1) raw = 1;
        if (raw > tree_cap) raw = tree_cap;
        if (raw > kHardTreeSlots) raw = kHardTreeSlots;
        b.tree_slots = raw;
    } else {
        b.tree_slots = b.verify_slots;
    }
    return b;
}

}  // namespace strata::spec