// include/strata/prefill/hc_upmix_order.hpp - pure K-order helper for the exact hipBLASLt-1177 HC up-mix.
//
// gfx1151's hipBLASLt tuning table picks solution 1177 for the Qwen4 hyper-connection up projection
// (bf16 N=8192 K=256 on q4_lite, N=10240 K=320 on flash_next).  That solution sums K in tiles of 32
// starting at k tile 4 * (token tile of 96 % 32) and wrapping (the same StaggerU contract that
// src/prefill/wmma_gemm.cu's hcd_exact kernel reproduces for solution 1176 / 1177).  This helper is
// header-only and GPU-free so the rotation can be table-tested on the host; kernels.cu uses it to make
// the opt-in STRATA_HC_UPMIX fused read bit-identical to the default hipBLASLt pair (and prefill.cpp
// refuses the fused kernel when the loaded table would pick another solution).
#pragma once

#include <cstdint>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRATA_HC_UPMIX_HOST_DEVICE __host__ __device__
#else
#define STRATA_HC_UPMIX_HOST_DEVICE
#endif

namespace strata::prefill {

inline constexpr int64_t kHcUpmixTokenTile = 96;   // solution 1177's M tile (MT96x96)
inline constexpr int64_t kHcUpmixStagger = 32;     // StaggerU: token tile index modulo 32
inline constexpr int64_t kHcUpmixStartStride = 128; // 4 k-tiles of 32 values per staggered token tile

/// First K value (multiple of 64) the solution-1177 GEMM accumulates for a row in `token_tile`
/// (row / kHcUpmixTokenTile).  K must be a positive multiple of 64.
inline STRATA_HC_UPMIX_HOST_DEVICE int64_t hc_upmix_rot_k(int64_t k, int64_t token_tile) {
#if defined(STRATA_NEGCTL_HC_UPMIX_LINEAR_ORDER)
    (void) k;
    (void) token_tile;
    return 0;   // planted defect: the old linear K order, not solution 1177's stagger
#else
    if (k <= 0) return 0;
    const int64_t tile = ((token_tile % kHcUpmixStagger) + kHcUpmixStagger) % kHcUpmixStagger;
    return (kHcUpmixStartStride * tile) % k;
#endif
}

}  // namespace strata::prefill
