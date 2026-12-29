// src/ik2/ik2_launch_policy.hpp - Pure launch-bounds policy for ik2's two hot spill-bound kernels (id:6b9ddf).
//
// Pillar C (unbiased-halo:a04f18) fatbin triage of the gfx1151 strata-ik2 bundle measured the two kernels'
// VGPR spills: experts_gu_iq_mma_kernel (hot decode MoE experts, 189-204 spill dwords/lane at SPLIT 3) and
// attn_block_mma_kernel (hot verify/block attention, 288-480 spill dwords/lane at NT 2/3).  Both kernels'
// __launch_bounds__ minBlocksPerCU hints capped the allocator below their live sets.  The hints relax on
// HIP/RDNA3.5 - the triaged platform - and the CUDA hints stay (the triage is AMD-only, so NVIDIA's
// occupancy behavior is unchanged).  The values are pure constexpr so tests/core/ik2_launch_policy_test.cpp
// can pin them on the host under both platform branches.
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
