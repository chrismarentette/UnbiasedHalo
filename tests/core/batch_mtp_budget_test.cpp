// tests/core/batch_mtp_budget_test.cpp - exhaustive test for include/strata/core/batch_mtp_budget.hpp.
//
// Header-only, CPU, zero CUDA/HIP deps.  The two planted negative controls (compile with
// -DSTRATA_NEGCTL_MTP_DEPTH_ONE or -DSTRATA_NEGCTL_MTP_ACCEPT_OFF1) must make THIS test exit non-zero.
#include "strata/core/batch_mtp_budget.hpp"

#include <cstdio>
#include <cstdint>

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}
}  // namespace

int main() {
    using strata::core::batch_mtp_max_drafts;
    using strata::core::batch_mtp_step_drafts;
    using strata::core::batch_mtp_accept_prefix;

    // ---- batch_mtp_max_drafts ---------------------------------------------------------------
    // (req=5, slots=2, maxT=8) -> D=3: per_slot_rows=4, budget=3, req=4, min(4,3)=3
    check(batch_mtp_max_drafts(5, 2, 8) == 3, "max_drafts(5,2,8)=3");
    // (req=4, slots=2, maxT=8) -> D=3: per_slot_rows=4, budget=3, req=3, min(3,3)=3
    check(batch_mtp_max_drafts(4, 2, 8) == 3, "max_drafts(4,2,8)=3");
    // (req=2, slots=2, maxT=8) -> D=1: per_slot_rows=4, budget=3, req=1, min(1,3)=1
    check(batch_mtp_max_drafts(2, 2, 8) == 1, "max_drafts(2,2,8)=1");
    // (req=5, slots=4, maxT=8) -> D=1: per_slot_rows=2, budget=1, req=4, min(4,1)=1
    check(batch_mtp_max_drafts(5, 4, 8) == 1, "max_drafts(5,4,8)=1");
    // (req=5, slots=8, maxT=8) -> D=0: per_slot_rows=1, budget=0, min(4,0)=0
    check(batch_mtp_max_drafts(5, 8, 8) == 0, "max_drafts(5,8,8)=0");
    // (req=1, slots=2, maxT=8) -> D=0: req<=1 -> 0
    check(batch_mtp_max_drafts(1, 2, 8) == 0, "max_drafts(1,2,8)=0");
    // invalid inputs -> 0
    check(batch_mtp_max_drafts(0, 2, 8) == 0, "max_drafts(0,2,8)=0");
    check(batch_mtp_max_drafts(-1, 2, 8) == 0, "max_drafts(-1,2,8)=0");
    check(batch_mtp_max_drafts(5, 0, 8) == 0, "max_drafts(5,0,8)=0");
    check(batch_mtp_max_drafts(5, -1, 8) == 0, "max_drafts(5,-1,8)=0");
    check(batch_mtp_max_drafts(5, 2, 0) == 0, "max_drafts(5,2,0)=0");
    check(batch_mtp_max_drafts(5, 2, 1) == 0, "max_drafts(5,2,1)=0");
    check(batch_mtp_max_drafts(5, 2, -1) == 0, "max_drafts(5,2,-1)=0");

    // ---- batch_mtp_step_drafts ---------------------------------------------------------------
    // tight max_new boundary: remaining_gen_budget=1 -> 0 drafts; =2 -> 1 draft
    check(batch_mtp_step_drafts(3, 1, 3, 8) == 0, "step_drafts(gen=1)=0");
    check(batch_mtp_step_drafts(3, 2, 3, 8) == 1, "step_drafts(gen=2)=1");
    // tight remaining_window_rows boundary
    check(batch_mtp_step_drafts(3, 10, 3, 1) == 0, "step_drafts(window=1)=0");
    check(batch_mtp_step_drafts(3, 10, 3, 2) == 1, "step_drafts(window=2)=1");
    check(batch_mtp_step_drafts(3, 10, 3, 4) == 3, "step_drafts(window=4)=3");
    // avail < cap: only 2 drafts available, cap is 3
    check(batch_mtp_step_drafts(2, 10, 3, 8) == 2, "step_drafts(avail=2,cap=3)=2");
    // avail > cap: 5 drafts available, cap is 3
    check(batch_mtp_step_drafts(5, 10, 3, 8) == 3, "step_drafts(avail=5,cap=3)=3");
    // zero avail
    check(batch_mtp_step_drafts(0, 10, 3, 8) == 0, "step_drafts(avail=0)=0");
    // zero cap
    check(batch_mtp_step_drafts(3, 10, 0, 8) == 0, "step_drafts(cap=0)=0");
    // negative inputs
    check(batch_mtp_step_drafts(-1, 10, 3, 8) == 0, "step_drafts(avail=-1)=0");
    check(batch_mtp_step_drafts(3, -1, 3, 8) == 0, "step_drafts(gen=-1)=0");
    check(batch_mtp_step_drafts(3, 10, 3, -1) == 0, "step_drafts(window=-1)=0");

    // ---- batch_mtp_accept_prefix -------------------------------------------------------------
    // 0 drafts -> keep=1
    {
        const int32_t out[] = {42};
        check(batch_mtp_accept_prefix(out, nullptr, 0, 0) == 1, "accept_prefix(n=0)=1");
    }
    // mismatch at 0 -> keep=1
    {
        const int32_t out[] = {10, 20, 30};
        const int32_t drafts[] = {99, 20, 30};
        check(batch_mtp_accept_prefix(out, drafts, 3, 0) == 1, "accept_prefix(mismatch@0)=1");
    }
    // partial match at 1 -> keep=2
    {
        const int32_t out[] = {10, 20, 30};
        const int32_t drafts[] = {10, 99, 30};
        check(batch_mtp_accept_prefix(out, drafts, 3, 0) == 2, "accept_prefix(match@0)=2");
    }
    // partial match at 2 -> keep=3
    {
        const int32_t out[] = {10, 20, 30};
        const int32_t drafts[] = {10, 20, 99};
        check(batch_mtp_accept_prefix(out, drafts, 3, 0) == 3, "accept_prefix(match@0,1)=3");
    }
    // partial match at 3 -> keep=4
    {
        const int32_t out[] = {10, 20, 30, 40};
        const int32_t drafts[] = {10, 20, 30, 99};
        check(batch_mtp_accept_prefix(out, drafts, 4, 0) == 4, "accept_prefix(match@0,1,2)=4");
    }
    // full match of 3 drafts -> keep=4
    {
        const int32_t out[] = {10, 20, 30, 40};
        const int32_t drafts[] = {10, 20, 30};
        check(batch_mtp_accept_prefix(out, drafts, 3, 0) == 4, "accept_prefix(full match 3)=4");
    }
    // null pointers -> keep=1
    check(batch_mtp_accept_prefix(nullptr, nullptr, 3, 0) == 1, "accept_prefix(null)=1");

    // mid-prefix EOS truncation (mirroring generate.cpp cap before commit_slot_prefixes)
    {
        const int32_t eos_id = 2;
        const int32_t out[] = {10, eos_id, 30, 40};
        const int32_t drafts[] = {10, eos_id, 30};
        int prefix_keep = batch_mtp_accept_prefix(out, drafts, 3, 0);
        for (int k = 1; k < prefix_keep; ++k) {
            if (out[k] == eos_id) {
                prefix_keep = k + 1;
                break;
            }
        }
        check(prefix_keep == 2, "accept_prefix(mid-prefix EOS at 1)=2");
    }

    if (failures > 0) {
        std::fprintf(stderr, "%d test(s) FAILED\n", failures);
        return 1;
    }
    std::printf("batch_mtp_budget_test: all tests PASSED\n");
    return 0;
}