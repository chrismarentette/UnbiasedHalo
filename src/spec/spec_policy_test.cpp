// src/spec/spec_policy_test.cpp - shared speculative decoding policy & telemetry core.
//
// Covers:
//   * SpecRequestStats: per-request snapshot/delta isolation (multi-request zero-leakage, --draft off zeros),
//     histogram bounds, saturating overflow/wrap safety;
//   * AdaptiveKPolicy: fixed-K vs adaptive-K backoff -> probe -> recovery transitions, P doubling capped at 256,
//     zero floating-point UB (NaN/inf inputs);
//   * TreeVerifyBudget: clamping against DraftCaps (DSpark, DFly2, DFly2-B6, MTP, unspecified), telemetry-scaled
//     tree slots, and the draft_verify_budget adapter bridge.
//
// Planted negative controls (this test MUST exit non-zero under each):
//   -DSTRATA_NEGCTL_SPEC_POLICY_LEAK, -DSTRATA_NEGCTL_SPEC_POLICY_K_UNCLAMPED,
//   -DSTRATA_NEGCTL_SPEC_POLICY_BAD_DELTA
#include "strata/spec/draft_adapters.hpp"
#include "strata/spec/spec_policy.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>

using strata::spec::AdaptiveKPolicy;
using strata::spec::DFly2Adapter;
using strata::spec::DFly2B6Adapter;
using strata::spec::DraftCaps;
using strata::spec::DraftSource;
using strata::spec::MtpAdapter;
using strata::spec::SpecRequestStats;
using strata::spec::SpecTelemetry;
using strata::spec::TreeVerifyBudget;
using strata::spec::DSparkAdapter;
using strata::spec::draft_verify_budget;
using strata::spec::tree_verify_budget;

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-72s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}
bool near(double a, double b, double eps = 1e-9) { return std::fabs(a - b) < eps; }
}  // namespace

int main() {
    std::printf("spec_policy_test\n");

    // 1. SpecRequestStats: basic accounting, snapshot/delta isolation, multi-request zero-leakage, --draft off zeros.
    {
        SpecRequestStats s;
        check(s.verify_steps == 0 && s.draft_tokens_offered == 0 && s.draft_tokens_accepted == 0 &&
                  s.plain_steps == 0 && s.backoff_events == 0 && s.probe_events == 0 &&
                  s.acceptance_rate() == 0.0 && s.tokens_per_step() == 0.0,
              "empty SpecRequestStats: zero counters, zero rates, no div-by-zero");

        s.record_plain_step();
        s.record_verify_step(6, 4);
        s.record_backoff();
        s.record_probe();
        check(s.verify_steps == 1 && s.draft_tokens_offered == 6 && s.draft_tokens_accepted == 4 &&
                  s.plain_steps == 1 && s.backoff_events == 1 && s.probe_events == 1,
              "record_* accumulates exact per-request counters");
        check(near(s.acceptance_rate(), 4.0 / 6.0), "acceptance_rate = accepted / offered");
        check(near(s.tokens_per_step(), (1.0 + 4.0 + 1.0) / (1.0 + 1.0)),
              "tokens_per_step = (verify*1 + accepted + plain) / (verify + plain)");
        check(s.acceptance_histogram[4] == 1 && s.acceptance_histogram[0] == 0,
              "acceptance_histogram records accepted drafts in bin 4");

        const SpecRequestStats snap = s.snapshot();
        s.record_plain_step();
        s.record_verify_step(5, 5);
        s.record_backoff();
        s.record_probe();
        const SpecRequestStats d = s.delta_since(snap);
        check(d.verify_steps == 1 && d.draft_tokens_offered == 5 && d.draft_tokens_accepted == 5 &&
                  d.plain_steps == 1 && d.backoff_events == 1 && d.probe_events == 1 &&
                  d.acceptance_histogram[5] == 1 && d.acceptance_histogram[4] == 0,
              "delta_since(snapshot) isolates exact incremental counters and histogram bins");

        // Saturation when current < prev (e.g. stale/replayed snapshot): never wrap.
        SpecRequestStats big;
        big.record_verify_step(100, 80);
        big.acceptance_histogram[8] = 7;
        SpecRequestStats small;
        small.record_verify_step(1, 1);
        const SpecRequestStats stale = small.delta_since(big);
        check(stale.verify_steps == 0 && stale.draft_tokens_offered == 0 && stale.draft_tokens_accepted == 0 &&
                  stale.acceptance_histogram[8] == 0,
              "delta_since saturates to zero when current field < previous snapshot");

        // Multi-request zero-leakage on reset.
        s.reset();
        check(s.verify_steps == 0 && s.draft_tokens_offered == 0 && s.draft_tokens_accepted == 0 &&
                  s.plain_steps == 0 && s.backoff_events == 0 && s.probe_events == 0 &&
                  s.acceptance_rate() == 0.0 && s.tokens_per_step() == 0.0,
              "reset() zeroes counters and rates for a new request");
        bool hist_zero = true;
        for (int i = 0; i < SpecRequestStats::kAcceptHistBins; ++i) hist_zero &= s.acceptance_histogram[i] == 0;
        check(hist_zero, "reset() zeroes the entire acceptance histogram (zero cross-request leakage)");

        // --draft off: plain steps only -> offered/accepted/verify/histogram stay zero.
        SpecRequestStats off;
        for (int i = 0; i < 5; ++i) off.record_plain_step();
        bool off_hist_zero = true;
        for (int i = 0; i < SpecRequestStats::kAcceptHistBins; ++i)
            off_hist_zero &= off.acceptance_histogram[i] == 0;
        check(off.plain_steps == 5 && off.verify_steps == 0 && off.draft_tokens_offered == 0 &&
                  off.draft_tokens_accepted == 0 && off.acceptance_rate() == 0.0 && near(off.tokens_per_step(), 1.0) &&
                  off_hist_zero,
              "--draft off (plain only): draft/verify/histogram zeros and 1 token/step");
    }

    // 2. Histogram bounds + saturating overflow/wrap safety.
    {
        SpecRequestStats h;
        h.record_verify_step(0, 0);    // bin 0
        h.record_verify_step(10, 9);   // bin 8 (capped)
        h.record_verify_step(10, -5);  // accepted clamped to 0 -> bin 0
        h.record_verify_step(4, 7);    // accepted clamped to offered 4 -> bin 4
        check(h.acceptance_histogram[0] == 2 && h.acceptance_histogram[4] == 1 &&
                  h.acceptance_histogram[8] == 1 && h.acceptance_histogram[9 - 1] == 1,
              "histogram clamps bins to 0..8 and clamps accepted to [0, offered]");
        check(h.draft_tokens_offered == 0 + 10 + 10 + 4 && h.draft_tokens_accepted == 0 + 9 + 0 + 4,
              "offered/accepted normalization clamps negative and over-offer inputs");
        bool no_other_bins = true;
        for (int i = 0; i < SpecRequestStats::kAcceptHistBins; ++i)
            if (i != 0 && i != 4 && i != 8) no_other_bins &= h.acceptance_histogram[i] == 0;
        check(no_other_bins, "histogram only touches expected bins");

        SpecRequestStats ov;
        const uint64_t umax = ~uint64_t{0};
        ov.verify_steps = umax - 1;
        ov.draft_tokens_offered = umax - 1;
        ov.draft_tokens_accepted = umax;
        ov.plain_steps = umax - 1;
        ov.backoff_events = umax;
        ov.probe_events = umax - 1;
        ov.acceptance_histogram[8] = umax;
        ov.record_verify_step(100, 50);
        ov.record_plain_step();
        ov.record_backoff();
        ov.record_probe();
        check(ov.verify_steps == umax && ov.draft_tokens_offered == umax &&
                  ov.draft_tokens_accepted == umax && ov.plain_steps == umax && ov.backoff_events == umax &&
                  ov.probe_events == umax && ov.acceptance_histogram[8] == umax,
              "uint64 counters saturate at UINT64_MAX instead of wrapping");
    }

    // 3. AdaptiveKPolicy: fixed-K mode ignores adaptive backoff and clamps to k_max.
    {
        AdaptiveKPolicy::Config cfg;
        cfg.k_max = 7;
        cfg.adaptive = false;
        AdaptiveKPolicy fixed(cfg);
        check(fixed.k_max() == 7 && !fixed.adaptive() && !fixed.use_plain() && fixed.plain_left() == 0,
              "fixed-K policy starts with no plain phase");

        float probs[7] = {0.99f, 0.99f, 0.99f, 0.99f, 0.99f, 0.99f, 0.99f};
        check(fixed.choose_k(8, probs, 7) == 7 && fixed.choose_k(3, probs, 7) == 3 &&
                  fixed.choose_k(-1, probs, 7) == 7,
              "fixed-K choose_k returns min(k_cap, k_max) regardless of probabilities");
        for (int i = 0; i < 4; ++i) fixed.note_plain_step(10.0);
        for (int i = 0; i < 8; ++i)
            check(fixed.observe_spec_iter(1000.0, 1) == AdaptiveKPolicy::IterOutcome::None,
                  "fixed-K observe_spec_iter never backs off");
        check(fixed.backoff_events() == 0 && fixed.probe_events() == 0 && fixed.plain_left() == 0 &&
                  fixed.choose_k(8, probs, 7) == 7,
              "fixed-K state stays fixed after slow steps");
    }

    // 4. AdaptiveKPolicy: adaptive choose_k clamps to k_max and handles NaN / inf probabilities safely.
    {
        AdaptiveKPolicy::Config cfg;
        cfg.k_max = 3;
        cfg.adaptive = true;
        AdaptiveKPolicy p(cfg);
        p.note_plain_step(10.0);
        p.note_plain_step(10.0);
        check(!p.use_plain() && p.probe_events() == 1,
              "adaptive two-step initial plain calibration enters probe");

        float good[8] = {0.9f, 0.9f, 0.9f, 0.9f, 0.9f, 0.9f, 0.9f, 0.9f};
        const int k_over = p.choose_k(12, good, 8);
        check(k_over >= 0 && k_over <= 3, "adaptive choose_k clamps requested K to configured k_max=3");

        float nan_probs[8];
        for (int i = 0; i < 8; ++i) nan_probs[i] = std::numeric_limits<float>::quiet_NaN();
        const int k_nan = p.choose_k(12, nan_probs, 8);
        check(k_nan >= 0 && k_nan <= 3, "adaptive choose_k with NaN probabilities stays clamped and finite");

        float inf_probs[8];
        for (int i = 0; i < 8; ++i) inf_probs[i] = std::numeric_limits<float>::infinity();
        const int k_inf = p.choose_k(12, inf_probs, 8);
        check(k_inf >= 0 && k_inf <= 3, "adaptive choose_k clamps +inf probabilities to 1.0");

        AdaptiveKPolicy::Config clamp_cfg;
        clamp_cfg.k_max = 99;
        AdaptiveKPolicy clamped(clamp_cfg);
        check(clamped.k_max() == AdaptiveKPolicy::kHardMaxK,
              "configured k_max above hard cap clamps to kHardMaxK");
        AdaptiveKPolicy::Config neg_cfg;
        neg_cfg.k_max = -4;
        AdaptiveKPolicy neg(neg_cfg);
        check(neg.k_max() == 0 && neg.choose_k(-1, good, 8) == 0,
              "negative configured k_max clamps to 0");
    }

    // 5. AdaptiveKPolicy: backoff -> probe -> recovery + P doubling capped at 256.
    {
        AdaptiveKPolicy p;
        p.reset_request();
        check(p.use_plain() && p.plain_left() == 2 && !p.probing() && p.probe_events() == 0,
              "fresh adaptive policy starts in 2-step plain calibration");
        p.note_plain_step(10.0);
        check(p.plain_left() == 1 && !p.probing() && p.probe_events() == 0,
              "first plain calibration step leaves one remaining, no probe yet");
        p.note_plain_step(10.0);
        check(p.plain_left() == 0 && p.probing() && p.probe_events() == 1 && !p.use_plain() &&
                  near(p.plain_ms(), 10.0),
              "second plain step expires calibration, sets probe, EMA plain ms=10");

        float probs[7] = {0.9f, 0.9f, 0.9f, 0.9f, 0.9f, 0.9f, 0.9f};
        const int k_probe = p.choose_k(7, probs, 7);
        check(k_probe >= 1 && k_probe <= 7, "probing step chooses a positive adaptive K within bounds");

        // Warm-up needs 3 observations; slow ratio 40 ms/token > 10 * 1.25.
        check(p.observe_spec_iter(40.0, 1) == AdaptiveKPolicy::IterOutcome::None,
              "adaptive backoff waits for warmup observation 1");
        check(p.observe_spec_iter(40.0, 1) == AdaptiveKPolicy::IterOutcome::None,
              "adaptive backoff waits for warmup observation 2");
        check(p.observe_spec_iter(40.0, 1) == AdaptiveKPolicy::IterOutcome::Backoff,
              "third slow observation triggers Backoff");
        check(p.backoff_events() == 1 && p.plain_left() == 8 && p.backoff_span() == 16 && !p.probing(),
              "backoff sets plain_left=P=8 and doubles P to 16");

        for (int i = 0; i < 7; ++i) p.note_plain_step(10.0);
        check(p.plain_left() == 1 && p.probe_events() == 1 && !p.probing(),
              "7 of 8 backoff plain steps: no probe yet");
        p.note_plain_step(10.0);
        check(p.plain_left() == 0 && p.probing() && p.probe_events() == 2,
              "8th backoff plain step enters probe and increments probe_events");

        // 8 good speculative observations: ratio 6 ms / 2 tok = 3 ms/tok < 9 ms/tok -> Recovery at n == 8.
        AdaptiveKPolicy::IterOutcome last = AdaptiveKPolicy::IterOutcome::None;
        for (int i = 0; i < 8; ++i) last = p.observe_spec_iter(6.0, 2);
        check(last == AdaptiveKPolicy::IterOutcome::Recovery && p.recovery_events() == 1 &&
                  p.backoff_span() == 8,
              "full good window recovers P to initial 8 and emits Recovery");

        // Invalid/finite-UB safety: NaN/inf/zero observations leave state untouched.
        const int left_before = p.plain_left();
        const uint64_t back_before = p.backoff_events();
        check(p.observe_spec_iter(std::numeric_limits<double>::quiet_NaN(), 2) ==
                  AdaptiveKPolicy::IterOutcome::None &&
                  p.observe_spec_iter(std::numeric_limits<double>::infinity(), 2) ==
                      AdaptiveKPolicy::IterOutcome::None &&
                  p.observe_spec_iter(0.0, 2) == AdaptiveKPolicy::IterOutcome::None &&
                  p.observe_spec_iter(5.0, 0) == AdaptiveKPolicy::IterOutcome::None &&
                  p.plain_left() == left_before && p.backoff_events() == back_before,
              "zero/NaN/inf/token<=0 observations are ignored without UB");

        // Repeated failures double P up to the 256 ceiling.
        AdaptiveKPolicy cap;
        cap.reset_request();
        cap.note_plain_step(10.0);
        cap.note_plain_step(10.0);
        for (int cycle = 0; cycle < 6; ++cycle) {
            const int expect_left = 8 << cycle;
            cap.observe_spec_iter(100.0, 1);
            cap.observe_spec_iter(100.0, 1);
            const AdaptiveKPolicy::IterOutcome out = cap.observe_spec_iter(100.0, 1);
            check(out == AdaptiveKPolicy::IterOutcome::Backoff && cap.plain_left() == expect_left &&
                      cap.backoff_span() == (expect_left * 2 > 256 ? 256 : expect_left * 2),
                  "repeated backoff doubles P up to 256");
            for (int i = 0; i < expect_left; ++i) cap.note_plain_step(10.0);
        }
        cap.observe_spec_iter(100.0, 1);
        cap.observe_spec_iter(100.0, 1);
        const AdaptiveKPolicy::IterOutcome cap_out = cap.observe_spec_iter(100.0, 1);
        check(cap_out == AdaptiveKPolicy::IterOutcome::Backoff && cap.plain_left() == 256 &&
                  cap.backoff_span() == 256,
              "P ceiling stays 256 on further backoffs");
    }

    // 6. TreeVerifyBudget clamping across DraftCaps (DSpark, DFly2, DFly2-B6, MTP) + telemetry scaling + bridge.
    {
        DSparkAdapter dspark({}, 7);
        DFly2Adapter dfly2({}, 7);
        DFly2B6Adapter b6;
        MtpAdapter mtp({}, 7);

        const DraftCaps dc_spark = dspark.caps();
        const DraftCaps dc_dfly2 = dfly2.caps();
        const DraftCaps dc_b6 = b6.caps();
        const DraftCaps dc_mtp = mtp.caps();
        check(dc_spark.max_k == 7 && !dc_spark.supports_tree && dc_spark.supports_slots,
              "DSparkAdapter caps: max_k=7, slots, no tree");
        check(dc_dfly2.max_k == 7 && dc_dfly2.supports_tree && !dc_dfly2.supports_slots,
              "DFly2Adapter caps: max_k=7, tree, no independent slots");
        check(dc_b6.max_k == 5 && dc_b6.supports_tree && dc_b6.supports_slots && !dc_b6.supports_chain,
              "DFly2B6Adapter caps: default max_k=5, tree+slots, no chain");
        check(dc_mtp.max_k == 7 && !dc_mtp.supports_tree && dc_mtp.supports_slots && !dc_mtp.supports_chain,
              "MtpAdapter caps: max_k=7, slots, no tree");

        const TreeVerifyBudget bs = tree_verify_budget(12, dc_spark, nullptr);
        check(bs.effective_k == 7 && bs.verify_slots == 8 && bs.tree_slots == 8 &&
                  !bs.allow_tree && bs.allow_slots && !bs.allow_chain,
              "DSpark clamps requested K=12 -> 7 and linear verify slots=8");

        const TreeVerifyBudget bd = tree_verify_budget(9, dc_dfly2, nullptr);
        check(bd.effective_k == 7 && bd.verify_slots == 8 && bd.tree_slots == 8 && bd.allow_tree &&
                  !bd.allow_slots,
              "DFly2 clamps K=9 -> 7; tree without independent slots stays on 8 linear slots");

        const TreeVerifyBudget bb = tree_verify_budget(9, dc_b6, nullptr);
        check(bb.effective_k == 5 && bb.verify_slots == 6 && bb.tree_slots == 8 && bb.allow_tree &&
                  bb.allow_slots,
              "DFly2-B6 clamps K=9 -> 5 and grants full 8-slot tree budget with independent slots");

        const TreeVerifyBudget bm = tree_verify_budget(4, dc_mtp, nullptr);
        check(bm.effective_k == 4 && bm.verify_slots == 5 && bm.tree_slots == 5 && !bm.allow_tree,
              "MTP honors K=4 with 5 linear verify slots and no tree budget");

        // Telemetry-scaled tree slot budget (warmed: >= 8 proposals, >= 16 draft tokens).
        SpecTelemetry low;
        low.proposals = 10;
        low.hits = 10;
        low.draft_tokens = 100;
        low.accepted = 5;  // 5% acceptance -> tree budget scales to 1 + round(7*0.05) = 1
        const TreeVerifyBudget b_low = tree_verify_budget(5, dc_b6, &low);
        check(b_low.tree_slots == 1 && b_low.effective_k == 5 && b_low.verify_slots == 6,
              "low SpecTelemetry acceptance scales tree slot budget down to anchor-only (1)");

        SpecTelemetry high;
        high.proposals = 10;
        high.hits = 10;
        high.draft_tokens = 100;
        high.accepted = 100;  // 100% acceptance -> full 8-slot tree budget
        const TreeVerifyBudget b_high = tree_verify_budget(5, dc_b6, &high);
        check(b_high.tree_slots == 8 && b_high.effective_k == 5,
              "high SpecTelemetry acceptance keeps full 8-slot tree budget");
        const TreeVerifyBudget b_bridge = draft_verify_budget(b6, 5, &high);
        check(b_bridge.effective_k == b_high.effective_k && b_bridge.verify_slots == b_high.verify_slots &&
                  b_bridge.tree_slots == b_high.tree_slots && b_bridge.allow_tree == b_high.allow_tree,
              "draft_verify_budget adapter bridge matches tree_verify_budget caps result");

        // Unspecified caps.max_k == 0 means hard cap 8; negative requested clamps to 0.
        DraftCaps unspecified;
        const TreeVerifyBudget bu = tree_verify_budget(12, unspecified, nullptr);
        check(bu.effective_k == 8 && bu.verify_slots == 9 && bu.tree_slots == 9 && !bu.allow_tree,
              "caps.max_k=0 unspecified clamps requested K to hard cap 8");
        const TreeVerifyBudget bneg = tree_verify_budget(-5, dc_spark, nullptr);
        check(bneg.requested_k == 0 && bneg.effective_k == 0 && bneg.verify_slots == 1 && bneg.tree_slots == 1,
              "negative requested K clamps to 0 drafts with anchor-only verify slot");

        // DraftSource base caps (max_k=0, all false) through the bridge.
        DraftSource* src = &dspark;
        const TreeVerifyBudget bsrc = draft_verify_budget(*src, 12, nullptr);
        check(bsrc.effective_k == 7 && bsrc.effective_k <= dc_spark.max_k,
              "draft_verify_budget resolves virtual caps() and clamps to 7");
    }

    std::printf(g_fail ? "FAIL\n" : "PASS\n");
    return g_fail ? 1 : 0;
}