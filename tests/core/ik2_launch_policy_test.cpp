// tests/core/ik2_launch_policy_test.cpp - Host-only unit test for ik2's launch-bounds policy (id:6b9ddf,
// extended id:968258, id:532b4b).  Pins the minBlocksPerCU hints the hot kernels' __launch_bounds__ use, on both
// platform branches (compiled with and without -DSTRATA_USE_HIP=1).  Negative control: flipping any value in
// src/ik2/ik2_launch_policy.hpp turns this test RED.  Planted negative controls (prove the test goes RED):
//   g++/clang++ -DSTRATA_USE_HIP=1 -DSTRATA_NEGCTL_IK2_BLOCK_GU_CAP    must exit NON-ZERO
//     (experts_block_gu_iq_kernel's min_blocks forced to 8 - too high, the allocator re-spills).
//   g++/clang++ -DSTRATA_USE_HIP=1 -DSTRATA_NEGCTL_IK2_EXPERTS_G_CAP   must exit NON-ZERO
//     (the grouped experts g kernels' min_blocks forced to 8 - the 192-VGPR spill cap comes back).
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
    check_case("attn_nt3_kept", ik2::k::ik2_attn_block_min_blocks(3), 2);
    // id:968258: experts_block_gu_iq_kernel relaxes to 1 for every SPLIT (full 256-VGPR headroom).
    check_case("block_gu_iq_split3_hip", ik2::k::ik2_block_gu_iq_min_blocks(3), 1);
    check_case("block_gu_iq_split6_hip", ik2::k::ik2_block_gu_iq_min_blocks(6), 1);
    check_case("block_gu_iq_split9_hip", ik2::k::ik2_block_gu_iq_min_blocks(9), 1);
    // id:532b4b: the grouped experts g kernels take min_blocks 1 on HIP (256-VGPR file, no 192-VGPR default cap).
    check_case("experts_g_hip", ik2::k::ik2_experts_g_min_blocks(), 1);
#else
    // CUDA branch: the pre-6b9ddf hints, unchanged (the triage is AMD-only).
    check_case("gu_iq_split3_cuda", ik2::k::ik2_gu_iq_min_blocks(3), 12);
    check_case("gu_iq_split6_cuda", ik2::k::ik2_gu_iq_min_blocks(6), 6);
    check_case("gu_iq_split9_cuda", ik2::k::ik2_gu_iq_min_blocks(9), 4);
    check_case("attn_nt1_cuda", ik2::k::ik2_attn_block_min_blocks(1), 4);
    check_case("attn_nt2_cuda", ik2::k::ik2_attn_block_min_blocks(2), 2);
    check_case("attn_nt3_cuda", ik2::k::ik2_attn_block_min_blocks(3), 2);
    // id:968258: the CUDA branch defines the symbol (so it maps on both platforms) but ik2_kernels.cu never
    // references it there - the bare __launch_bounds__(SPLIT * 32) stays byte-for-byte unchanged.
    check_case("block_gu_iq_split3_cuda", ik2::k::ik2_block_gu_iq_min_blocks(3), 1);
    check_case("block_gu_iq_split6_cuda", ik2::k::ik2_block_gu_iq_min_blocks(6), 1);
    check_case("block_gu_iq_split9_cuda", ik2::k::ik2_block_gu_iq_min_blocks(9), 1);
    // id:532b4b: the CUDA branch defines the symbol (so it maps on both platforms) but ik2_kernels.cu never
    // references it there - the three experts g kernels keep the bare __global__ byte-for-byte unchanged.
    check_case("experts_g_cuda", ik2::k::ik2_experts_g_min_blocks(), 1);
#endif
    // Both branches must stay within sane bounds whatever the platform.
    check_case("gu_iq_split_floor", ik2::k::ik2_gu_iq_min_blocks(3) >= 1 ? 1 : 0, 1);
    check_case("attn_nt_floor", ik2::k::ik2_attn_block_min_blocks(2) >= 1 ? 1 : 0, 1);
    check_case("block_gu_iq_floor", ik2::k::ik2_block_gu_iq_min_blocks(6) >= 1 ? 1 : 0, 1);
    check_case("experts_g_floor", ik2::k::ik2_experts_g_min_blocks() >= 1 ? 1 : 0, 1);

    std::printf("ik2_launch_policy_test: %d/%d passed\n", g_passed, g_passed + g_failed);
    return g_failed == 0 ? 0 : 1;
}
