// include/strata/kernels/native_rope_policy.hpp - unbiased-halo:796487: the PURE HOST fused norm+RoPE
// fold and enable policy for the #783 `native_qsa_rms_norm_rope` kernel on gfx1151.
//
// Root cause (ISA-verified): the UNFUSED `apply` kernel (src/kernels/cuda/native_rope.cu) writes
// `a * s + b * c`, which AMD LLVM with -ffp-contract=fast compiles to `v_mul(a, s); v_fmac(b, c)`
// = `fmaf(b, c, RN(a * s))`. The FUSED `norm_rope_kernel` instead pinned the NVCC fold
// `fmaf(a, s, RN(b * c))`, which differs from `apply()` by 1 ULP on ~34.3% of inputs - the fused
// kernel was bit-exact on CUDA (where both folds survive as written) but off-by-1-ULP on HIP, so
// `native_norm_rope_usable` stayed opt-in and rope_parity check 6 never ran there. Witness:
//   a=0xbfeedd07 s=0xbe9ebf4d b=0x3f433602 c=0xbf2e1ddd
//   AMD apply() fold  fmaf(b, c, RN(a*s)) -> out1 = 0x3d7596e0   (correct, matches apply())
//   pinned NVCC fold  fmaf(a, s, RN(b*c)) -> out1 = 0x3d7596e1   (the 1-ULP breakage)
// `out0 = fmaf(a, c, -RN(b * s))` already matches `apply()` bit-for-bit on both compilers.
//
// This header holds the two pure decisions - no CUDA/HIP runtime dependency, pure C++20, so the
// host CTest (tests/kernels/native_rope_policy_test.cpp) compiles and runs it directly with zero
// shadow copies; the device-callable fold is marked `__host__ __device__` under __CUDACC__/__HIPCC__.
// The CUDA codegen stays byte-for-byte untouched: only the __HIP_DEVICE_COMPILE__ branch of
// norm_rope_kernel adopts this fold, and the enable policy reuses the EXISTING STRATA_NO_NORM_ROPE
// and STRATA_NORM_ROPE switch reads (no new env names; `switches.h` closed world, ceiling 852).
//
// Two planted negative controls (compile-time, tests only - never defined in an engine build) prove
// the gates have teeth; tests/kernels/native_rope_policy_test.cpp must go RED (rc=1) when either is:
//   -DSTRATA_NEGCTL_ROPE_OLD_FOLD  restores the broken pinned NVCC fold on the HIP lane
//   -DSTRATA_NEGCTL_ROPE_HIP_OFF   restores the pre-796487 HIP default-OFF policy
#pragma once

#include <cmath>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRATA_ROPE_POLICY_CD __host__ __device__
#else
#define STRATA_ROPE_POLICY_CD
#endif

namespace strata::kernels {

/// The fused-kernel enable policy, evaluated from the caller's two std::getenv results (the switch
/// reads stay in src/kernels/cuda/native_rope.cu; this is the pure decision):
///   * STRATA_NO_NORM_ROPE: any value that is nonempty and does not start with '0' turns the fused
///     kernel OFF on BOTH builds (the exact pre-registered contract, unchanged);
///   * CUDA build: on otherwise (exact pre-registered contract, unchanged);
///   * HIP build (#796487): DEFAULT ON - the fold above is bit-exact against `apply()` - with an
///     explicit opt-out through STRATA_NORM_ROPE=0 (nonempty and starting with '0').
inline bool rope_fused_usable_decision(bool is_hip, const char* env_no_norm_rope, const char* env_norm_rope) {
    if (env_no_norm_rope != nullptr && env_no_norm_rope[0] != '\0' && env_no_norm_rope[0] != '0') return false;
    if (is_hip) {
#if defined(STRATA_NEGCTL_ROPE_HIP_OFF)
        // planted negative control: the pre-796487 HIP contract, opt-IN only through STRATA_NORM_ROPE=1
        return env_norm_rope != nullptr && env_norm_rope[0] != '\0' && env_norm_rope[0] != '0';
#else
        if (env_norm_rope != nullptr && env_norm_rope[0] != '\0' && env_norm_rope[0] == '0') return false;
        return true;
#endif
    }
    (void) env_norm_rope;
    return true;
}

/// The second rotated-half pair of the fused norm+RoPE exactly as the AMD `apply()` kernel folds it:
/// out0 = fmaf(a, c, -RN(b * s)) (already bit-exact on both compilers), out1 = fmaf(b, c, RN(a * s))
/// (`v_mul(a,s); v_fmac(b,c)`, NOT the pinned NVCC `fmaf(a, s, RN(b * c))`). The products are named
/// locals so neither -ffp-contract=off nor -ffp-contract=fast can merge them into the explicit fma
/// (an explicit fma call is never re-contracted; verified on GCC 15 and Clang 21, both modes).
STRATA_ROPE_POLICY_CD inline void rope_rotate_pair_hip(float a, float b, float c, float s, float& out0, float& out1) {
    const float bs = b * s;
    [[maybe_unused]] const float as_ = a * s;  // unused only on the planted OLD_FOLD negative control lane
#if defined(STRATA_NEGCTL_ROPE_OLD_FOLD)
    // planted negative control: the broken pinned NVCC fold on the HIP lane
#  if defined(__CUDACC__) || defined(__HIPCC__)
    const float bc = b * c;
    out0 = fmaf(a, c, -bs);
    out1 = fmaf(a, s, bc);
#  else
    out0 = std::fma(a, c, -bs);
    out1 = std::fma(a, s, b * c);
#  endif
#elif defined(__CUDACC__) || defined(__HIPCC__)
    out0 = fmaf(a, c, -bs);
    out1 = fmaf(b, c, as_);
#else
    out0 = std::fma(a, c, -bs);
    out1 = std::fma(b, c, as_);
#endif
}

}  // namespace strata::kernels
