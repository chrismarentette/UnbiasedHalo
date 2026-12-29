// src/ik2/ik2_launch_policy.hpp - Pure launch-bounds policy for ik2's spill-bound hot kernels (id:6b9ddf,
// extended id:968258, id:532b4b).
//
// Pillar C (unbiased-halo:a04f18) fatbin triage of the gfx1151 strata-ik2 bundle started this policy with two
// hot kernels (experts_gu_iq_mma_kernel 189-204 spill dwords/lane at SPLIT 3, attn_block_mma_kernel 288-480 at
// NT 2/3); the follow-up triages (7f7ed7 Wave-4, 968258; and the 532b4b re-triage after 968258 killed 36 of 45
// spilling kernels) extended it to the grouped experts kernels.  Every hint here caps or frees the VGPR
// allocator below/above a kernel's live set.  The hints relax on HIP/RDNA3.5 - the triaged platform - and the
// CUDA hints stay (the triage is AMD-only, so NVIDIA's occupancy behavior is unchanged).  The values are pure
// constexpr so tests/core/ik2_launch_policy_test.cpp can pin them on the host under both platform branches.
#pragma once

#if defined(__CUDACC__) || defined(__HIPCC__)
#define IK2_LAUNCH_POLICY_HD __host__ __device__
#else
#define IK2_LAUNCH_POLICY_HD
#endif

namespace ik2::k {

/// experts_gu_iq_mma_kernel's __launch_bounds__ minBlocksPerCU hint (id:6b9ddf Pillar C C1).  The old hints
/// (SPLIT 3/6/9 -> 12/6/4) capped the gfx1151 allocator at 120/240/256 VGPRs: SPLIT 3 spilled 189-204 dwords
/// per lane every decode launch (the IQ superblock dequant + gate/up live set needs ~180-200).  On
/// HIP/RDNA3.5 SPLIT 3 and 6 relax to 4 and 3 - the 256-VGPR ceiling covers their live sets - and SPLIT 9
/// keeps 4 (it already allocates the ceiling).  The kernel's LDS (part[SPLIT][8] float2 = SPLIT * 64 bytes)
/// is never the binding resource.
#ifdef STRATA_USE_HIP
IK2_LAUNCH_POLICY_HD constexpr int ik2_gu_iq_min_blocks(int split) { return split == 9 ? 4 : (split == 6 ? 3 : 4); }
#else
IK2_LAUNCH_POLICY_HD constexpr int ik2_gu_iq_min_blocks(int split) { return split == 9 ? 4 : (split == 6 ? 6 : 12); }
#endif

/// experts_block_gu_iq_kernel's __launch_bounds__ minBlocksPerCU hint (id:968258).  The grouped verify-window
/// sibling of experts_gu_iq_mma_kernel above carried NO minBlocksPerCU policy at all (__launch_bounds__
/// (SPLIT * 32)); the 7f7ed7 Wave-4 fatbin triage measured 252-279 spill dwords per lane on gfx1151 across
/// <29/22/21, SPLIT 3/6/9, NT 1> (the iq_superblock_mma dequant + NT-limb live sets blew past any tighter
/// cap).  On HIP/RDNA3.5 the hint is 1 for every SPLIT: the full 256-VGPR ceiling covers the live set once
/// the kernel's 8-iteration superblock ib loops stop being fully unrolled (ik2_kernels.cu, HIP-only
/// `#pragma unroll 1`), so occupancy pressure no longer forces scratch.  The CUDA branch exists so the
/// symbol maps on both platforms but is NEVER referenced there (the kernel keeps the bare
/// __launch_bounds__(SPLIT * 32) there, byte-for-byte - NVIDIA occupancy unchanged).
/// Planted negative control (tests only - never defined in an engine build; prove the test goes RED):
///   g++/clang++ -DSTRATA_USE_HIP=1 -DSTRATA_NEGCTL_IK2_BLOCK_GU_CAP  caps min_blocks at 8 (too high: the
///   allocator would clamp below the live set and re-spill; tests/core/ik2_launch_policy_test.cpp must fail).
#ifdef STRATA_USE_HIP
#ifdef STRATA_NEGCTL_IK2_BLOCK_GU_CAP
IK2_LAUNCH_POLICY_HD constexpr int ik2_block_gu_iq_min_blocks(int split) { (void) split; return 8; }   // PLANTED NEGATIVE CONTROL: never define outside the gate build
#else
IK2_LAUNCH_POLICY_HD constexpr int ik2_block_gu_iq_min_blocks(int split) { (void) split; return 1; }
#endif
#else
IK2_LAUNCH_POLICY_HD constexpr int ik2_block_gu_iq_min_blocks(int split) { (void) split; return 1; }
#endif

/// experts_gate_up_g_kernel / experts_gate_up_swiglu_g_kernel / experts_down_g_kernel's __launch_bounds__
/// minBlocksPerCU hint (id:532b4b).  These three grouped MoE kernels carried NO minBlocksPerCU policy at all
/// (bare __global__, no __launch_bounds__); on HIP/RDNA3.5 the backend's default occupancy assumption capped
/// the allocator at 192 VGPRs, and the 532b4b fatbin re-triage measured the trio spilling 246 (swiglu), 14
/// (gate_up) and 6 (down) dwords per lane every grouped decode launch.  On HIP/RDNA3.5 the hint is 1: the
/// kernels launch kGroupWarps * 32 = 128 threads, so minBlocksPerCU 1 opens the full 256-VGPR file over the
/// row_dot_multi/row_dot_pair_multi live sets.  The CUDA branch exists so the symbol maps on both platforms
/// but is NEVER referenced there (the kernels keep the bare __global__ there, byte-for-byte - NVIDIA
/// occupancy unchanged).
/// Planted negative control (tests only - never defined in an engine build; prove the test goes RED):
///   g++/clang++ -DSTRATA_USE_HIP=1 -DSTRATA_NEGCTL_IK2_EXPERTS_G_CAP  caps min_blocks at 8 (too high: the
///   allocator would clamp to 32 VGPRs and re-spill; tests/core/ik2_launch_policy_test.cpp must fail).
#ifdef STRATA_USE_HIP
#ifdef STRATA_NEGCTL_IK2_EXPERTS_G_CAP
IK2_LAUNCH_POLICY_HD constexpr int ik2_experts_g_min_blocks() { return 8; }   // PLANTED NEGATIVE CONTROL: never define outside the gate build
#else
IK2_LAUNCH_POLICY_HD constexpr int ik2_experts_g_min_blocks() { return 1; }
#endif
#else
IK2_LAUNCH_POLICY_HD constexpr int ik2_experts_g_min_blocks() { return 1; }
#endif

/// attn_block_mma_kernel's __launch_bounds__ minBlocksPerCU hint (id:6b9ddf Pillar C C2).  NT 2/3 spilled
/// 288-480 dwords per lane at the 256-VGPR ceiling on the hot verify/block path; the NT >= 2 floor relaxes
/// 2 -> 1 on HIP/RDNA3.5 (NT 1 keeps 4, untouched).  The kernel's per-step query-fragment reload (the QK
/// tile loop) retires the held qf[NT][8][2] live range that pushed NT 2/3 past the ceiling.
#ifdef STRATA_USE_HIP
IK2_LAUNCH_POLICY_HD constexpr int ik2_attn_block_min_blocks(int nt) { return nt == 1 ? 4 : (nt == 2 ? 1 : 2); }
#else
IK2_LAUNCH_POLICY_HD constexpr int ik2_attn_block_min_blocks(int nt) { return nt == 1 ? 4 : 2; }
#endif

}  // namespace ik2::k

#undef IK2_LAUNCH_POLICY_HD
