// include/strata/kernels/qsa_pairfold.hpp - streaming pair-fold helper for QSA LANE_CELL.
//
// Folds the second half of a 32-element lane vector (l = 16..31) immediately into the first
// half (a[l - 16] += s), keeping the exact same binary add-tree order as the original o=16..1
// butterfly reduction while halving per-head live state from float a[HPT][32] to float a[HPT][16].
//
// Host-compilable (no CUDA/HIP headers) so tests/qsa_pairfold_test.cpp exercises THIS code,
// not a copy of it.
#pragma once

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRATA_QSA_PAIRFOLD_HD __host__ __device__ __forceinline__
#else
#define STRATA_QSA_PAIRFOLD_HD inline
#endif

namespace strata::kernels {

/// Streaming pair-fold step: store l in [0, 15], fold l in [16, 31] into slot l - 16.
STRATA_QSA_PAIRFOLD_HD void qsa_pairfold_step(float (&a)[16], int l, float s) {
    if (l < 16) a[l] = s;
    else a[l - 16] = a[l - 16] + s;
}

/// Finish the binary reduction over the 16 folded slots (o = 8, 4, 2, 1) and scale.
STRATA_QSA_PAIRFOLD_HD float qsa_pairfold_reduce16(float (&a)[16], float scale) {
#if defined(__CUDACC__) || defined(__HIPCC__)
#pragma unroll
#endif
    for (int o = 8; o > 0; o >>= 1) {
#if defined(__CUDACC__) || defined(__HIPCC__)
#pragma unroll
#endif
        for (int l = 0; l < o; ++l) {
            a[l] = a[l] + a[l + o];
        }
    }
    return a[0] * scale;
}

}  // namespace strata::kernels
