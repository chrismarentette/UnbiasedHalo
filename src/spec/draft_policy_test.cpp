// src/spec/draft_policy_test.cpp - DraftPolicy: when does a lookup window beat the MTP's?
//
// Simulated rounds with the costs measured on the RTX 5070 (window-cost: ~10 ms more per token) check that
//   1. with no lookup proposal the MTP window is kept;
//   2. lookup drafts that are mostly rejected stop being taken (their bucket's rate falls);
//   3. lookup drafts that are always accepted are taken, and the window grows with them;
//   4. match-length buckets learn separately (short matches failing does not stop long ones);
//   5. the policy never proposes a window beyond its cap.
#include "strata/spec/draft_policy.hpp"

#include <cstdio>

using strata::spec::DraftPolicy;

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-66s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}
double cost(int t) { return 19.0 + 10.5 * (t - 1); }   // ms per round, measured shape
}  // namespace

int main() {
    std::printf("draft_policy_test\n");
    {
        DraftPolicy p(6);
        for (int i = 0; i < 50; ++i) p.observe(false, 4, 2, 0, cost(4));   // MTP windows of 4: 3 tokens each
        const DraftPolicy::Pick k = p.choose(4, 0, 0);
        check(!k.lookup && k.t == 4, "no proposal: the MTP window");
    }
    {
        DraftPolicy p(6);
        for (int i = 0; i < 50; ++i) p.observe(false, 4, 2, 0, cost(4));
        for (int t = 2; t <= 6; ++t) p.observe(false, t, 0, 0, cost(t));
        for (int i = 0; i < 40; ++i) p.observe(true, 6, 0, 4, cost(6));      // short matches, all rejected
        check(p.lookup_rate(4) < 0.15, "rejected short-match drafts: their rate falls below 0.15");
        check(!p.choose(4, 5, 4).lookup, "rejected short-match drafts: no longer taken");
        for (int i = 0; i < 40; ++i) p.observe(true, 6, 5, 30, cost(6));     // long matches, all accepted
        check(p.lookup_rate(30) > 0.9, "accepted long-match drafts: their rate rises above 0.9");
        const DraftPolicy::Pick k = p.choose(4, 5, 30);
        check(k.lookup && k.t == 6, "accepted long matches: the full lookup window is taken");
        check(!p.choose(4, 5, 4).lookup, "buckets are separate: short matches still not taken");
        check(p.choose(4, 20, 30).t <= 6, "never beyond the window cap");
    }
    {
        DraftPolicy p(8);
        for (int i = 0; i < 50; ++i) p.observe(false, 3, 2, 0, cost(3));      // a very good MTP: 3 of 3 tokens
        for (int t = 2; t <= 8; ++t) p.observe(false, t, t - 1, 0, cost(t));
        for (int i = 0; i < 40; ++i) p.observe(true, 4, 2, 8, cost(4));       // lookup at q ~ 0.67
        check(!p.choose(3, 7, 8).lookup, "a mediocre lookup does not replace a strong MTP window");
    }
    {
        DraftPolicy p(6);
        for (int i = 0; i < 50; ++i) p.observe(false, 4, 3, 0, cost(4));      // a near-perfect MTP, only size 4 seen
        const DraftPolicy::Pick k = p.choose(4, 5, 40);
        check(k.lookup && k.t == 6, "an unmeasured size is probed for a confident lookup");
        for (int i = 0; i < 3; ++i) p.observe(true, 6, 5, 40, 3.0 * cost(6));   // it turns out very expensive
        check(!p.choose(4, 5, 40).lookup, "after the probes, the measured cost decides");
    }
    {
        // #1252: a wide size priced high in one slow stretch is measured again after a while
        DraftPolicy p(6);
        for (int i = 0; i < 50; ++i) p.observe(false, 4, 3, 0, cost(4));      // a strong MTP
        for (int t = 2; t <= 6; ++t) for (int i = 0; i < 4; ++i) p.observe(false, t, t - 1, 0, cost(t));
        for (int i = 0; i < 6; ++i) p.observe(true, 6, 5, 40, 4.0 * cost(6));  // the wide size, in a slow stretch
        for (int i = 0; i < 30; ++i) p.observe(true, 4, 3, 40, cost(4));       // and the short window's rate is fine
        bool saw6 = false;
        for (int i = 0; i < 400 && !saw6; ++i) {
            const DraftPolicy::Pick k = p.choose(4, 5, 40);
            if (k.lookup && k.t == 6) { saw6 = true; p.observe(true, 6, 5, 40, cost(6)); }
            else p.observe(k.lookup, k.t, k.t - 1, 40, cost(k.t));
        }
        check(saw6, "a stale wide size is tried again within a few hundred rounds");
    }
    {
        // --lookup-chain: rows cheap (UMA-like) and the chain always accepted -> chained; rows dear or the chain
        // always rejected -> not
        auto cheap = [](int t) { return 40.0 + 2.0 * (t - 1); };
        DraftPolicy p(8);
        for (int t = 2; t <= 8; ++t)
            for (int i = 0; i < 5; ++i) p.observe(false, t, 1, 0, cheap(t));
        for (int i = 0; i < 30; ++i) p.observe(false, 4, 2, 0, cheap(4));
        for (int i = 0; i < 30; ++i) p.observe_chain(4, 3, 6, 12, cheap(7));    // every chained token accepted
        check(p.chain(4, 0.9, 3, 12) == 3, "chain: cheap rows, always accepted -> all 3 chained");
        DraftPolicy q(8);
        for (int t = 2; t <= 8; ++t)
            for (int i = 0; i < 5; ++i) q.observe(false, t, 1, 0, cost(t));
        for (int i = 0; i < 30; ++i) q.observe_chain(4, 3, 3, 4, cost(7));       // reached, never accepted
        check(q.chain(4, 0.9, 3, 4) == 0, "chain: dear rows, never accepted -> none");
        check(q.chain(4, 0.9, 0, 4) == 0 && q.chain(8, 1.0, 3, 40) == 0, "chain: nothing proposed / no room -> none");
    }
    {
        // The stale-size check must also run when a shorter chain already pays. Synthetic costs isolate the
        // selection policy: even a size that stays expensive is retried, but only once per stale interval.
        DraftPolicy p(6);
        for (int i = 0; i < 3; ++i) p.observe(false, 4, 3, 0, 40.0);
        for (int i = 0; i < 3; ++i) p.observe_chain(4, 1, 4, 40, 42.0);
        for (int i = 0; i < 3; ++i) p.observe_chain(4, 2, 5, 40, 1000.0);
        check(p.chain(4, 1.0, 2, 40) == 1, "chain: the profitable shorter chain initially wins");
        int probes = 0, last_probe = -1;
        bool spaced = true, confident = true;
        for (int i = 0; i < 1000; ++i) {
            const int k = p.chain(4, 1.0, 2, 40);
            if (k == 2) {
                ++probes;
                spaced &= last_probe < 0 ? i >= 300 : i - last_probe > 300;
                last_probe = i;
                confident &= p.chain(4, 0.5, 2, 40) < 2;
            }
            p.observe_chain(4, k, 3 + k, 40, k == 2 ? 1000.0 : 42.0);
        }
        check(probes > 0 && probes <= 3 && spaced,
              "chain: stale full size is re-probed despite a profitable shorter chain, once per stale interval");
        check(probes > 0 && confident, "chain: stale re-probes retain the MTP confidence gate");
    }
    {
        // BC-6 (Strata@4179c749): a profitable SHORTER lookup must not permanently starve the unmeasured wider
        // sizes. Size 5 - the full window here - has never been measured (and size 6 was measured EXPENSIVE, so
        // its scaled guess prices 5 high too): only the probe gate can reach 5, and a guess may not veto a size
        // before kProbes real rounds of it exist. PLANTED NEGATIVE CONTROL: with the old early return (stale()
        // alone) the first check FAILS - the unmeasured t_full = 5 stays starved forever.
        DraftPolicy p(6);
        for (int i = 0; i < 50; ++i) p.observe(false, 4, 2, 0, cost(4));        // MTP at 4: 3 tokens each
        for (int t = 2; t <= 4; ++t) p.observe(false, t, t - 1, 0, cost(t));    // sizes up to 4 measured
        for (int i = 0; i < 3; ++i) p.observe(false, 6, 5, 0, 10.0 * cost(6));  // a cold stretch priced size 6 high
        for (int i = 0; i < 40; ++i) p.observe(true, 4, 3, 40, cost(4));        // a shorter lookup at 4, always accepted
        const DraftPolicy::Pick k = p.choose(4, 4, 40);                        // the full window here is 5, unmeasured
        check(k.lookup && k.t == 5, "BC-6 choose: an unmeasured wide size is probed even when a shorter lookup wins");
        for (int i = 0; i < 3; ++i) p.observe(true, 5, 4, 40, 6.0 * cost(5));   // it turns out expensive too
        const DraftPolicy::Pick k2 = p.choose(4, 4, 40);
        check(k2.lookup && k2.t == 4, "BC-6 choose: after the probes the measured cost picks the shorter window");
    }
    {
        // BC-6: chain() carries the EXACT same starvation. Size t_mtp + kmax = 6 is unmeasured while the
        // shorter chain (k=1) is already profitable. PLANTED NEGATIVE CONTROL: with the old stale()-only gate
        // this FAILS - the unmeasured full chain size is starved forever.
        DraftPolicy p(6);
        for (int t = 2; t <= 5; ++t)
            for (int i = 0; i < 5; ++i) p.observe(false, t, 1, 0, 40.0 + 2.0 * (t - 1));
        for (int i = 0; i < 3; ++i) p.observe_chain(4, 1, 4, 40, 42.0);        // t=5 measured cheap, t=6 never
        check(p.chain(4, 1.0, 2, 40) == 2, "BC-6 chain: an unmeasured full size is probed even when a shorter chain wins");
        for (int i = 0; i < 3; ++i) p.observe_chain(4, 2, 4, 40, 1000.0);      // it turns out expensive
        check(p.chain(4, 1.0, 2, 40) == 1, "BC-6 chain: after the probes the measured cost picks the shorter chain");
    }
    {
        // BC-6 (Strata@1080bd06): a width whose first rounds coincided with a cold stretch (capture, refill)
        // must return after a short retry interval, double backoff if still dear, and reprice cleanly once warm;
        // settled expensive sizes and MTP-measured sizes keep the 300-round stale interval (no early retries).
        auto run = [](bool retry, bool dear, int& wide, int& first) {
            DraftPolicy p(6);
            p.set_lookup_retry(retry);
            for (int i = 0; i < 60; ++i) p.observe(false, 4, 2, 0, 12.0);
            for (const double ms : {60.0, 50.0, 45.0}) p.observe(true, 6, 5, 40, ms);
            wide = 0, first = -1;
            for (int i = 0; i < 280; ++i) {
                const DraftPolicy::Pick k = p.choose(4, 5, 40);
                if (k.t == 6) { ++wide; if (first < 0) first = i; }
                p.observe(k.lookup, k.t, k.t - 1, 40, k.t == 6 ? (dear ? 90.0 : 17.0) : 12.0);
            }
        };
        int wide = 0, first = 0;
        run(true, false, wide, first);
        check(first >= 0 && first <= 20 && wide > 250,
              "BC-6 cold first rounds: unsettled lookup width retries at ~16 rounds and reprices warm");
        run(false, false, wide, first);
        check(wide == 0, "BC-6 cold first rounds: without retry it stays out for 280 rounds");
        run(true, true, wide, first);
        check(wide >= 1 && wide <= 5,
              "BC-6 cold first rounds: still-dear lookup width retries at doubling intervals only");
        // Settled dear lookup width (cost_n >= 16) and MTP-measured size keep kStaleRounds = 300.
        auto quiet = [](bool retry, bool mtp_size, int rounds) {
            DraftPolicy p(6);
            p.set_lookup_retry(retry);
            for (int i = 0; i < 60; ++i) p.observe(false, 4, 2, 0, 12.0);
            if (mtp_size) p.observe(false, 6, 5, 0, 90.0);
            for (int i = 0; i < (mtp_size ? 3 : 40); ++i) p.observe(true, 6, 5, 40, 90.0);
            int wide_n = 0;
            for (int i = 0; i < rounds; ++i) {
                const DraftPolicy::Pick k = p.choose(4, 5, 40);
                wide_n += k.t == 6;
                p.observe(k.lookup, k.t, k.t - 1, 40, k.t == 6 ? 90.0 : 12.0);
            }
            return wide_n;
        };
        check(quiet(true, false, 1000) <= 3,
              "BC-6 settled dear lookup width: not retried early (<= 3 per 1000 rounds)");
        check(quiet(true, false, 280) == quiet(false, false, 280),
              "BC-6 settled dear lookup width: retry toggle changes nothing");
        check(quiet(true, true, 280) == quiet(false, true, 280),
              "BC-6 MTP-measured width: no early retry");
    }
    {
        // STRATA_SUFFIX_HYST window-size check: comparing lookup against o.suffix_draft (e.g. 3) instead of
        // S_mtp (e.g. 4, 3-draft MTP) prematurely picks a mediocre lookup; capping hk at o.suffix_draft (3)
        // instead of S - 1 (5) hides a confident long continuation that beats S_mtp.
        auto flat = [](int t) { return 40.0 + 2.0 * (t - 1); };
        DraftPolicy p(6);
        for (int t = 2; t <= 6; ++t)
            for (int i = 0; i < 5; ++i) p.observe(false, t, t - 1, 0, flat(t));
        for (int i = 0; i < 40; ++i) p.observe(false, 3, 2, 0, flat(3));   // 3/44 = 0.0682 tok/ms
        for (int i = 0; i < 40; ++i) p.observe(false, 4, 3, 0, flat(4));   // 4/46 = 0.0870 tok/ms
        for (int i = 0; i < 40; ++i) p.observe(true, 6, 4, 10, flat(6));   // q ~ 0.80 (bucket 1)
        const bool wrong_t = p.choose(3, 5, 10).lookup;
        const bool true_t = p.choose(4, 5, 10).lookup;
        check(wrong_t && !true_t, "hyst: S_mtp=4 keeps strong MTP where t_mtp=3 picks mediocre lookup");
        for (int i = 0; i < 40; ++i) p.observe(true, 6, 5, 30, flat(6));   // q > 0.95 (bucket 3)
        const bool capped_hk = p.choose(4, 3, 30).lookup;
        const bool full_hk = p.choose(4, 5, 30).lookup;
        check(!capped_hk && full_hk, "hyst: hk=S-1 (5) beats S_mtp=4 where hk=3 does not");
    }
    std::printf(g_fail ? "FAIL\n" : "PASS\n");
    return g_fail ? 1 : 0;
}
