// include/strata/hip_wmma/wave32_wmma.hpp - shared gfx11/gfx12 Wave32 16x16x16 FP16 WMMA tile primitives.
//
// Single verified source of truth for the AMD Wave32 WMMA tile contract shared across Strata engines:
//   * gfx11 (RDNA 3 / 3.5, e.g. gfx1151) and gfx12 (RDNA 4) operand/accumulator vector types
//     (`hv_t`, `fv8`, `fv8_zero`), fragment loaders (`ld_hv`), WMMA `wmma_f16`, accumulator lane
//     mappings (`acc_m`, `acc_n`), and padded LDS tile helpers (`ld_b_pad`).
//   * A pure-host, bit-accurate reference `wmma_f16_ref_16x16x16` (and lane-register variant)
//     so any engine's host unit test can validate WMMA tile math on machine without ROCm.
//
// Operand contract: Y[m][n] = sum_k A[m][k] * B[n][k], with A and B 16x16 binary16 tiles and
// FP32 accumulation (D = A * B + C).  The reference accumulates in ascending k order with fmaf.
//
// Pure C++17/20; device-only declarations are gated behind __HIPCC__ (no HIP headers required).
// No environment switches are read or defined by this header.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

#if !defined(STRATA_WMMA_HD)
#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRATA_WMMA_HD __host__ __device__ __forceinline__
#else
#define STRATA_WMMA_HD inline
#endif
#endif

namespace strata::hip_wmma {

inline constexpr int kTileM = 16;
inline constexpr int kTileN = 16;
inline constexpr int kTileK = 16;
inline constexpr int kLanes = 32;
inline constexpr int kAccRegsPerLane = 8;

enum class Arch : int {
    Gfx11 = 11,  // RDNA 3 / 3.5 Wave32 WMMA (gfx1151, ...)
    Gfx12 = 12,  // RDNA 4 Wave32 WMMA (gfx1200 / gfx1201)
};

#if defined(STRATA_WMMA_ARCH_GFX12) || defined(__gfx1200__) || defined(__gfx1201__)
inline constexpr Arch kDefaultArch = Arch::Gfx12;
#else
inline constexpr Arch kDefaultArch = Arch::Gfx11;
#endif

// ---- Accumulator lane mappings ----
// Each lane owns 8 FP32 accumulator registers for one 16x16 output tile; 32 lanes x 8 regs
// cover the 256 (m, n) positions exactly once (bijection, verified by the host parity test).
//   gfx11: acc_m = 2*r + (lane >> 4), acc_n = lane & 15
//   gfx12: acc_m = 8*(lane >> 4) + r, acc_n = lane & 15
STRATA_WMMA_HD constexpr int acc_m_for(Arch arch, int r, int lane) noexcept {
#ifdef STRATA_NEGCTL_UNIFY_WMMA_LANE
    // Negative control: collapse high accumulator rows (breaks the 256-position bijection).
    return (arch == Arch::Gfx12) ? (8 * (lane >> 4) + (r & 3)) : (2 * (r & 3) + (lane >> 4));
#else
    return (arch == Arch::Gfx12) ? (8 * (lane >> 4) + r) : (2 * r + (lane >> 4));
#endif
}

STRATA_WMMA_HD constexpr int acc_n_for(Arch arch, int r, int lane) noexcept {
    (void)arch;
    (void)r;
    return lane & 15;
}

STRATA_WMMA_HD constexpr int acc_m(int r, int lane) noexcept { return acc_m_for(kDefaultArch, r, lane); }
STRATA_WMMA_HD constexpr int acc_n(int r, int lane) noexcept { return acc_n_for(kDefaultArch, r, lane); }

// ---- LDS tile stride/padding helpers ----
// Padded row pitch in halves: BK + 8 (e.g. 264, 136, 72 for BK = 256, 128, 64).  The extra
// 8 halves (16 bytes) keeps every row start 16-byte aligned and avoids LDS bank conflicts.
STRATA_WMMA_HD constexpr int lds_pad_stride(int bk, int pad_halves = 8) noexcept {
    return bk + pad_halves;
}

STRATA_WMMA_HD constexpr int lds_tile_halves(int rows, int ldw) noexcept {
    return rows * ldw;
}

// ---- Exact bit-level fp16 -> fp32 (reference helper; matches Quant codec exactly) ----
inline float f16_bits_to_f32_ref(uint16_t h) noexcept {
    const uint32_t sign = ((uint32_t)h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t man = h & 0x3FFu;
    uint32_t bits = 0;
    if (exp == 0u) {
        if (man == 0u) {
            bits = sign;
        } else {
            exp = 113u;
            while ((man & 0x400u) == 0u) {
                man <<= 1;
                --exp;
            }
            man &= 0x3FFu;
            bits = sign | (exp << 23) | (man << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (man << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (man << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

// ---- Device Wave32 WMMA primitives (HIP/AMD only; no HIP headers required) ----
#if defined(__HIPCC__)
#define STRATA_WMMA_DEVICE_INLINE __device__ __forceinline__

using half_t = _Float16;
using fv8 = float __attribute__((ext_vector_type(8)));

#if defined(STRATA_WMMA_ARCH_GFX12) || defined(__gfx1200__) || defined(__gfx1201__)
// gfx12: 8 halves (128 bits) per lane; upper lane half selects the second 8 k values.
using hv_t = half_t __attribute__((ext_vector_type(8)));
using wmma_u32x4 = uint32_t __attribute__((ext_vector_type(4)));
#else
// gfx11: 16 halves (256 bits) per lane (one full A/B row of 16 k halves, duplicated across hi).
using hv_t = half_t __attribute__((ext_vector_type(16)));
using wmma_u32x4 = uint32_t __attribute__((ext_vector_type(4)));
using wmma_u32x8 = uint32_t __attribute__((ext_vector_type(8)));
#endif

STRATA_WMMA_DEVICE_INLINE fv8 fv8_zero() {
    return fv8{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
}

STRATA_WMMA_DEVICE_INLINE hv_t ld_hv(const void* p, int hi) {
#if defined(STRATA_WMMA_ARCH_GFX12) || defined(__gfx1200__) || defined(__gfx1201__)
    const uint8_t* src = static_cast<const uint8_t*>(p) + (size_t)hi * 16u;
    wmma_u32x4 a{};
    __builtin_memcpy(&a, src, sizeof(a));
    return __builtin_bit_cast(hv_t, a);
#else
    (void)hi;
    const uint8_t* src = static_cast<const uint8_t*>(p);
    wmma_u32x4 a{}, b{};
    __builtin_memcpy(&a, src, sizeof(a));
    __builtin_memcpy(&b, src + 16, sizeof(b));
    const wmma_u32x8 v = {a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]};
    return __builtin_bit_cast(hv_t, v);
#endif
}

STRATA_WMMA_DEVICE_INLINE fv8 wmma_f16(hv_t a, hv_t b, fv8 c) {
#if defined(__HIP_DEVICE_COMPILE__)
#if defined(STRATA_WMMA_ARCH_GFX12) || defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
#else
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#endif
#else
    (void)a;
    (void)b;
    return c;
#endif
}

// Load the 16x16 B fragment from a padded LDS tile `[rows][ldw halves]` for the WMMA at
// weight-row base `row_base` and k step `k_step` (16 halves per step).
STRATA_WMMA_DEVICE_INLINE hv_t ld_b_pad(const half_t* lds_base,
                                       int ldw,
                                       int row_base,
                                       int k_step,
                                       int lane,
                                       int hi) {
    const int row = row_base + (lane & 15);
    const half_t* p = lds_base + (size_t)row * (size_t)ldw + (size_t)k_step * 16u;
    return ld_hv(p, hi);
}

#undef STRATA_WMMA_DEVICE_INLINE
#endif  // __HIPCC__

// ---- Pure-host bit-accurate WMMA reference ----
// Accumulates into `c[m][n]` in place: C = A * B + C with A[m][k], B[n][k] binary16 and FP32
// accumulation (ascending k, fused multiply-add).  Caller zeroes c for a fresh tile.
inline void wmma_f16_ref_16x16x16(const uint16_t a[16][16],
                                  const uint16_t b[16][16],
                                  float c[16][16]) noexcept {
    for (int m = 0; m < 16; ++m) {
        for (int n = 0; n < 16; ++n) {
            float acc = c[m][n];
            for (int k = 0; k < 16; ++k) {
                const float av = f16_bits_to_f32_ref(a[m][k]);
                const float bv = f16_bits_to_f32_ref(b[n][k]);
                acc = __builtin_fmaf(av, bv, acc);
            }
            c[m][n] = acc;
        }
    }
}

// Reference variant producing the per-lane, per-register accumulator view for an explicit
// architecture mapping (useful for validating acc_m/acc_n packing/unpacking on host).
template <Arch A>
inline void wmma_f16_ref_lane_regs(const uint16_t a[16][16],
                                   const uint16_t b[16][16],
                                   const float acc_in[32][8],
                                   float acc_out[32][8]) noexcept {
    for (int lane = 0; lane < 32; ++lane) {
        for (int r = 0; r < 8; ++r) {
            const int m = acc_m_for(A, r, lane);
            const int n = acc_n_for(A, r, lane);
            float acc = acc_in[lane][r];
            for (int k = 0; k < 16; ++k) {
                const float av = f16_bits_to_f32_ref(a[m][k]);
                const float bv = f16_bits_to_f32_ref(b[n][k]);
                acc = __builtin_fmaf(av, bv, acc);
            }
            acc_out[lane][r] = acc;
        }
    }
}

}  // namespace strata::hip_wmma
