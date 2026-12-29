// tests/core/ik2_launch_policy_test.cpp - Host-only unit test for ik2's launch-bounds policy (id:6b9ddf).
// Pins the minBlocksPerCU hints the two hot kernels' __launch_bounds__ use, on both platform branches
// (compiled with and without -DSTRATA_USE_HIP=1).  Negative control: flipping any value in
// src/ik2/ik2_launch_policy.hpp turns this test RED.
#include "../../src/ik2/ik2_launch_policy.hpp"

#include <cstdio>

namespace {

int g_passed = 0;
int g_failed = 0;

void check_case(const char* name, int got, int expected) {
    if (got == expected) {
        ++g_passed;
    } else {
        ++g_failed;
        std::fprintf(stderr, "FAIL [%s]: got=%d expected=%d\n", name, got, expected);
    }
}

}  // namespace

int main() {
#ifdef STRATA_USE_HIP
    // HIP/RDNA3.5 branch (id:6b9ddf C1/C2): the relaxed hints.
    check_case("gu_iq_split3_relaxed", ik2::k::ik2_gu_iq_min_blocks(3), 4);
    check_case("gu_iq_split6_relaxed", ik2::k::ik2_gu_iq_min_blocks(6), 3);
    check_case("gu_iq_split9_kept", ik2::k::ik2_gu_iq_min_blocks(9), 4);
    check_case("attn_nt1_kept", ik2::k::ik2_attn_block_min_blocks(1), 4);
    check_case("attn_nt2_relaxed", ik2::k::ik2_attn_block_min_blocks(2), 1);
    check_case("attn_nt3_relaxed", ik2::k::ik2_attn_block_min_blocks(3), 1);
#else
    // CUDA branch: the pre-6b9ddf hints, unchanged (the triage is AMD-only).
    check_case("gu_iq_split3_cuda", ik2::k::ik2_gu_iq_min_blocks(3), 12);
    check_case("gu_iq_split6_cuda", ik2::k::ik2_gu_iq_min_blocks(6), 6);
    check_case("gu_iq_split9_cuda", ik2::k::ik2_gu_iq_min_blocks(9), 4);
    check_case("attn_nt1_cuda", ik2::k::ik2_attn_block_min_blocks(1), 4);
    check_case("attn_nt2_cuda", ik2::k::ik2_attn_block_min_blocks(2), 2);
    check_case("attn_nt3_cuda", ik2::k::ik2_attn_block_min_blocks(3), 2);
#endif
    // Both branches must stay within sane bounds whatever the platform.
    check_case("gu_iq_split_floor", ik2::k::ik2_gu_iq_min_blocks(3) >= 1 ? 1 : 0, 1);
    check_case("attn_nt_floor", ik2::k::ik2_attn_block_min_blocks(2) >= 1 ? 1 : 0, 1);

    std::printf("ik2_launch_policy_test: %d/%d passed\n", g_passed, g_passed + g_failed);
    return g_failed == 0 ? 0 : 1;
}
