// tests/core/refill_drain_test.cpp - host-only unit test for the failed-refill drain decision
// (strata/core/refill_drain.hpp, jesdga95/basalt@11ff19f7 ported as 7d8f78).  Fakes the stream/device waits:
// a failed refill must confirm the accepted copies (stream), escalate to the device when the stream wait itself
// fails, and call the device faulted (wedged) when neither lands - it must never report "drained" while a copy
// could still be in flight, because the caller hands the slots to the next borrower on its return.
//
// Planted negative controls:
//   -DSTRATA_NEGCTL_NO_DRAIN             : the drain confirms NOTHING => "stream failed" cases MUST fail (RED)
//   -DSTRATA_NEGCTL_DRAIN_ALWAYS_IGNORED : a failed refill never needs a drain => its checks MUST fail (RED)
#include "strata/core/refill_drain.hpp"

#include <cstdio>

namespace {

int g_fail = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_fail;
    }
}

using strata::core::refill_detail::drain_failed_refill;
using strata::core::refill_detail::refill_needs_drain;
using strata::core::refill_detail::RefillDrain;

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

    std::printf("refill_drain_test: %s\n", g_fail == 0 ? "PASS" : "FAIL");
    return g_fail == 0 ? 0 : 1;
}
