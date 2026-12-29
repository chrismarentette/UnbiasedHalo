// tests/core/refill_drain_test.cpp - host-only unit test for the failed-refill drain decision
// (strata/core/refill_drain.hpp, jesdga95/basalt@11ff19f7 ported as 7d8f78).  Fakes the stream/device waits:
// a failed refill must confirm the accepted copies (stream), escalate to the device when the stream wait itself
// fails, and call the device faulted (wedged) when neither lands - it must never report "drained" while a copy
// could still be in flight, because the caller hands the slots to the next borrower on its return.
//
// Planted negative controls:
//   -DSTRATA_NEGCTL_NO_DRAIN                : the drain confirms NOTHING => "stream failed" cases MUST fail (RED)
//   -DSTRATA_NEGCTL_DRAIN_ALWAYS_IGNORED    : a failed refill never needs a drain => its checks MUST fail (RED)
//   -DSTRATA_NEGCTL_PARTIAL_PIECE_SKIP_DRAIN: ignore pieces accepted on failing slot => C2-1 check MUST fail (RED)
//   -DSTRATA_NEGCTL_MULTISTAGE_SKIP_DRAIN   : leave other stages undrained on failure => C2-2 checks MUST fail (RED)
//   -DSTRATA_NEGCTL_COMMIT_BEFORE_SYNC      : commit state even on sync failure => C2-3 check MUST fail (RED)
//   -DSTRATA_NEGCTL_PICK_FROM_HOST_RES      : pick from raw host_res => R3 C2-3 dup-pick check MUST fail (RED)
//   -DSTRATA_NEGCTL_REFILL_ONLY_UNDER_FULL  : skip refill when mapped == full => R3 C2-3 retry check MUST fail (RED)
//   -DSTRATA_NEGCTL_SWAP_HOST_RES           : swap host_res with next_res => R4 pointer-stability check MUST fail (RED)
#include "strata/core/refill_drain.hpp"

#include <algorithm>
#include <cstdio>
#include <vector>

namespace {

int g_fail = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_fail;
    }
}

using strata::core::refill_detail::commit_refill_if_synced;
using strata::core::refill_detail::drain_failed_refill;
using strata::core::refill_detail::partial_fill_needs_drain;
using strata::core::refill_detail::pick_refill_expert;
using strata::core::refill_detail::refill_needs_drain;
using strata::core::refill_detail::refill_stages;
using strata::core::refill_detail::RefillDrain;
using strata::core::refill_detail::should_refill_cache;

struct FakeApi {
    int stream_rc;
    int device_rc;
    int stream_calls = 0;
    int device_calls = 0;
};

}  // namespace

int main() {
    // 1. the stream confirms: completed, and the device is never touched (the expensive hammer stays sheathed)
    {
        FakeApi f{0, 0};
        const RefillDrain r = drain_failed_refill([&] { return ++f.stream_calls, f.stream_rc; },
                                                  [&] { return ++f.device_calls, f.device_rc; });
        check(r == RefillDrain::completed, "a confirming stream drains");
        check(f.stream_calls == 1 && f.device_calls == 0, "a confirming stream never reaches the device wait");
    }
    // 2. the stream wait fails, the device lands: drained_after_fault - nothing is in flight, but the refill FAILED
    {
        FakeApi f{7 /*cudaErrorLaunchFailure-shaped*/, 0};
        const RefillDrain r = drain_failed_refill([&] { return ++f.stream_calls, f.stream_rc; },
                                                  [&] { return ++f.device_calls, f.device_rc; });
        check(r == RefillDrain::drained_after_fault, "a failed stream wait escalates to the device");
        check(f.device_calls == 1, "the escalation calls the device wait exactly once");
    }
    // 3. neither wait lands: wedged.  The caller retires the process - it must NOT be mistaken for a drain,
    //    because the slots would then be lent while a faulted card may still write them.
    {
        FakeApi f{7, 13 /*cudaErrorMemoryAllocation-shaped*/};
        const RefillDrain r = drain_failed_refill([&] { return ++f.stream_calls, f.stream_rc; },
                                                  [&] { return ++f.device_calls, f.device_rc; });
        check(r == RefillDrain::wedged, "a failing device wait is wedged, not drained");
    }
    // 4. a failure before the first accepted copy queues nothing: nothing to drain
    check(!refill_needs_drain(false), "a refill that accepted no copy needs no drain");
    check(refill_needs_drain(true), "a refill that accepted a copy must drain before its slots are reused");

    // 5. (C2-1) partial-piece failure on slot 0 still queues piece 0 and MUST drain
    check(!partial_fill_needs_drain(false, 0), "no prior copy and zero pieces accepted needs no drain");
    check(partial_fill_needs_drain(false, 1), "partial-piece fail on slot 0 with 1 piece accepted MUST drain");
    check(partial_fill_needs_drain(true, 0), "prior accepted copy still requires drain even if failing slot queued 0");

    // 6. (C2-2) multi-stage refill drains all already-issued stages on issue failure
    {
        struct Stage { int id; bool issue_ok; bool wait_ok; int drained = 0; };
        Stage s[3] = {{0, true, true, 0}, {1, true, true, 0}, {2, false, true, 0}};
        const bool ok = refill_stages(s, 3,
            [](Stage& st) { return st.issue_ok; },
            [](Stage& st) { return st.wait_ok; },
            [](Stage& st) { ++st.drained; });
        check(!ok, "multi-stage refill returns false on issue failure");
        check(s[0].drained == 1 && s[1].drained == 1 && s[2].drained == 0,
              "issue failure on stage 2 drains stages 0 and 1 exactly once");
    }
    // 7. (C2-2) multi-stage refill drains remaining issued stages on wait failure
    {
        struct Stage { int id; bool issue_ok; bool wait_ok; int drained = 0; };
        Stage s[3] = {{0, true, false, 0}, {1, true, true, 0}, {2, true, true, 0}};
        const bool ok = refill_stages(s, 3,
            [](Stage& st) { return st.issue_ok; },
            [](Stage& st) { return st.wait_ok; },
            [](Stage& st) { ++st.drained; });
        check(!ok, "multi-stage refill returns false on wait failure");
        check(s[0].drained == 0 && s[1].drained == 1 && s[2].drained == 1,
              "wait failure on stage 0 drains stages 1 and 2 exactly once");
    }
    // 8. (C2-3) staged residency/evicted state commits ONLY when sync_queued succeeds
    {
        int host_res_slot = -1;
        int evicted_count = 2;
        const bool failed = commit_refill_if_synced(false, [&] {
            host_res_slot = 7;
            evicted_count = 0;
        });
        check(!failed, "commit_refill_if_synced returns false when sync fails");
        check(host_res_slot == -1 && evicted_count == 2,
              "sync failure preserves host_res and vram_evicted intact");
        const bool ok = commit_refill_if_synced(true, [&] {
            host_res_slot = 7;
            evicted_count = 0;
        });
        check(ok && host_res_slot == 7 && evicted_count == 0,
              "sync success commits host_res and swaps vram_evicted");
    }
    // 9. (R3 C2-3) staged next_res prevents same-layer evicted slots from picking the same expert twice
    {
        const std::vector<int32_t> host_res = {10, 11, -1, -1};
        std::vector<int32_t> next_res = host_res;
        const std::vector<float> usage = {0.1f, 0.2f, 0.9f, 0.5f};
        auto ufn = [&](std::size_t j) { return usage[j]; };
        const int64_t p1 = pick_refill_expert(0, 0, 4, host_res, next_res, ufn);
        check(p1 == 2, "first evicted slot picks highest-usage missing expert (2)");
        if (p1 >= 0) next_res[(std::size_t) p1] = 20;
        const int64_t p2 = pick_refill_expert(1, 0, 4, host_res, next_res, ufn);
        check(p2 == 3, "second evicted slot skips staged expert 2 and picks expert 3");
    }
    // 10. (R3 C2-3) retry after full xcache.grow() whose fill/sync failed still refills orphaned vram_evicted
    {
        check(should_refill_cache(100, 200, false), "under-full cache triggers refill");
        check(should_refill_cache(200, 200, true), "full cache with orphaned vram_evicted still triggers refill");
        check(!should_refill_cache(200, 200, false), "full cache with no vram_evicted skips refill");
    }
    // 11. (R4) committing next_res into host_res MUST preserve host_res.data() pointer identity
    //     (cached pointers held by drive.d.host_res, sp m.host_res, and ver.h_res_ must not be invalidated)
    {
        std::vector<int32_t> host_res = {10, 11, -1, -1};
        std::vector<int32_t> next_res = {10, 11, 20, 21};
        const int32_t* const orig_ptr = host_res.data();
        const bool ok = commit_refill_if_synced(true, [&] {
#ifdef STRATA_NEGCTL_SWAP_HOST_RES
            host_res.swap(next_res);
#else
            std::copy(next_res.begin(), next_res.end(), host_res.begin());
#endif
        });
        check(ok, "commit_refill_if_synced returns true on sync success");
        check(host_res.data() == orig_ptr, "host_res.data() pointer identity preserved across refill commit");
        check(host_res[2] == 20 && host_res[3] == 21, "host_res updated in-place from next_res");
    }

    std::printf("refill_drain_test: %s\n", g_fail == 0 ? "PASS" : "FAIL");
    return g_fail == 0 ? 0 : 1;
}
