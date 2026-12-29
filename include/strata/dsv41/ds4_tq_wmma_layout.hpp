// include/strata/dsv41/ds4_tq_wmma_layout.hpp - the trellis-expert GEMV's WMMA lane layout and reference
// helpers (src/dsv41/ds4_tq.cu's tile_dot): the D-row mappings of the gfx12 (hv8 operand, D row 8 * hi + q)
// and the gfx11 Wave32 (h16v operand, D row 2 * q + hi) WMMA, the gfx11 fragment K-pack mapping, and the
// F16 hi + residual lo activation split (~2^-22) the WMMA path uses.  Pure C++20 - no CUDA / HIP runtime
// dependencies - so the host CTest compiles it directly (tests/dsv41/ds4_tq_wmma_layout_test.cpp); the
// device-callable helpers are marked __host__ __device__ under CUDA / HIP.  One source of truth: the kernel
// and the test share these, no shadow copies.
#pragma once

#include <cstdint>

// The helpers are called from the device kernels too (ds4_tq.cu's tile_dot); mark them for both passes when
// compiling as CUDA / HIP, plain inline for a host-only build (the unit test).
#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRATA_TQ_WMMA_LAYOUT_HD __host__ __device__
#else
#define STRATA_TQ_WMMA_LAYOUT_HD
#endif

namespace strata::ds4::gguf::iq::tq {

/// The row of the 16 x 16 D matrix a WMMA fragment element q (0..7) of a lane with hi (lane >> 4) holds,
/// for one 16-row tile: the gfx11 Wave32 WMMA lays D's rows 2 * q + hi out over the lane, the gfx12 one
/// 8 * hi + q (the same mapping as ds4_gguf.cu's set_wmma_row / ds4_hipk_policy.hpp's hipk_wmma_d_row).
/// Bijective over rows 0..15 for either mapping (each (hi, q) at a fixed column lane % 16 hits a distinct
/// row).
STRATA_TQ_WMMA_LAYOUT_HD inline constexpr int tq_wmma_d_row(bool is_gfx11, int hi, int q) {
#if defined(STRATA_NEGCTL_TQ_DROW)
    (void) is_gfx11;
    return 8 * hi + q;   // planted negative control: the gfx12 mapping on both archs (wrong on gfx11)
#else
    return is_gfx11 ? (2 * q + hi) : (8 * hi + q);
#endif
}

/// The k index (0..15) of the gfx11 Wave32 fragment element `step` (0..15) inside the instruction's
/// 16-k-step, for the operand's row / column `lane16` (lane & 15): both half-warps hold the row's /
/// column's whole 16 K values, packed as two 8-half K packs (elements 0..7 = K 0..7, elements 8..15 =
/// K 8..15) - the trellis GEMV's A (activation) and B (decoded weight) fragments both follow it.
STRATA_TQ_WMMA_LAYOUT_HD inline constexpr int tq_wmma_k_index_gfx11(int lane16, int step) {
    (void) lane16;   // (the mapping is the same for every row / column of the fragment)
#if defined(STRATA_NEGCTL_TQ_HALF_SWAP)
    return (step & 8) ? (step & 7) : (step + 8);   // planted negative control: swap the two 8-half K packs
#else
    return step;
#endif
}

namespace tq_wmma_layout_detail {

/// F16 bits -> F32, exact (subnormals included; the same conversion as tq_states.hpp's tq_half_to_float).
STRATA_TQ_WMMA_LAYOUT_HD inline float tq_f16_bits_to_f32(uint32_t h) {
    const uint32_t sign = (h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu, man = h & 0x3ffu;
    if (exp == 0x1fu) {   // inf / nan
        const uint32_t bits = sign | 0x7f800000u | (man << 13);
        return __builtin_bit_cast(float, bits);
    }
    if (exp != 0) {   // normal
        const uint32_t bits = sign | ((exp + 112u) << 23) | (man << 13);
        return __builtin_bit_cast(float, bits);
    }
    if (man == 0) return __builtin_bit_cast(float, sign);   // zero
    const float m = (float) man * (1.0f / 16777216.0f);   // subnormal: man * 2^-24, exact in float
    return (h & 0x8000u) ? -m : m;
}

/// F32 -> F16 bits, round-to-nearest-even - exactly the device's `(_Float16) v` conversion (inf / nan
/// handled, subnormal results and the ties-to-even rounding included).
STRATA_TQ_WMMA_LAYOUT_HD inline uint32_t tq_f32_to_f16_bits(float v) {
    const uint32_t b = __builtin_bit_cast(uint32_t, v);
    const uint32_t sign = (b >> 16) & 0x8000u;
    const int e32 = (int) ((b >> 23) & 0xffu);
    const uint32_t m32 = b & 0x7fffffu;
    if (e32 == 0xff) return sign | 0x7c00u | (m32 ? ((m32 >> 13) | 0x200u) : 0u);   // inf (m32 == 0) / nan (payload shifted, quiet bit forced)
    if (e32 == 0) return sign;   // an f32 subnormal (< 2^-126) rounds to the f16 zero
    const int e = e32 - 112;   // the f16 exponent (unbiased + 15)
    if (e >= 31) return sign | 0x7c00u;   // >= 2^16: overflow to inf
    if (e > 0) {   // normal f16: round the 23-bit mantissa to 10 bits, ties-to-even
        uint32_t m = m32 >> 13;
        const uint32_t rem = m32 & 0x1fffu, half = 0x1000u;
        if (rem > half || (rem == half && (m & 1u))) ++m;
        if (m == 0x400u) {   // the mantissa carried out: the exponent bumps (2^16 -> inf)
            if (e + 1 >= 31) return sign | 0x7c00u;
            return sign | ((uint32_t) (e + 1) << 10);
        }
        return sign | ((uint32_t) e << 10) | m;
    }
    if (e < -10) return sign;   // < 2^-25: rounds to the f16 zero
    // subnormal f16: round the 24-bit significand to m10 * 2^-24, ties-to-even
    const uint32_t full = (1u << 23) | m32;
    const int rshift = 14 - e;   // 14..24 here
    uint32_t m10 = full >> rshift;
    const uint32_t rem = full & ((1u << rshift) - 1u), half = 1u << (rshift - 1);
    if (rem > half || (rem == half && (m10 & 1u))) ++m10;
    if (m10 == 0x400u) return sign | (1u << 10);   // carried into the minimum normal (2^-14)
    return sign | m10;
}

}  // namespace tq_wmma_layout_detail

/// The activation split the trellis GEMV's WMMA path uses (~2^-22): the value's F16 round-to-nearest-even
/// image (hi) plus the F16 image of the residual (lo), both returned as the floats they hold - the exact
/// reference of the device's `(_Float16) v` / `(_Float16) (v - (float) h)` split (ds4_tq.cu's tile_dot).
/// hi + lo reproduces v to ~2^-22 relative; the WMMA sums the hi and lo products separately in F32.
STRATA_TQ_WMMA_LAYOUT_HD inline void tq_wmma_hi_lo_split(float v, float& hi_f16, float& lo_f16) {
    hi_f16 = tq_wmma_layout_detail::tq_f16_bits_to_f32(tq_wmma_layout_detail::tq_f32_to_f16_bits(v));
    lo_f16 = tq_wmma_layout_detail::tq_f16_bits_to_f32(tq_wmma_layout_detail::tq_f32_to_f16_bits(v - hi_f16));
}

}  // namespace strata::ds4::gguf::iq::tq