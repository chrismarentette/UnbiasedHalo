// Wave32 DPP butterfly lane exchange (halo-opt-6 Rank 4, id:7a67a0).
//
// `__shfl_xor_sync(0xffffffffu, v, o)` lowers to `ds_bpermute_b32` on RDNA: an LDS-crossbar round trip that
// shares the LDS pipe the attention kernels' own reads run on.  On a wave32 RDNA wave the same exchange is a
// register move: DPP `row_xmask:o` for o in {1,2,4,8} (the xor stays inside a 16-lane row) and
// `v_permlanex16_b32` for o = 16 (the exchange across the two rows).  Only the transport differs - the same
// 32 bits arrive at the same lane, so every butterfly built from it is bit for bit the ds_bpermute version,
// NaN payloads and -0 included.  Every lane must be active, as the full-mask callers already require.
//
// The gate falls back to `__shfl_xor_sync` everywhere the DPP encodings do not apply: CUDA builds, the wave64
// gfx906 HIP backend, and any future wave64 target (`__AMDGCN_WAVEFRONT_SIZE != 32` - on a wave64 wave the
// row/perm16 shapes would wrap inside 32 lanes and double-sum the wave, the AMD-AUDIT row-28 mistake the
// hip_compat tripwire traps; here they are simply never emitted).  Width-64 `o` values passed to the runtime
// entry points keep the intrinsic fallback too.  Proven shapes: s26_tsum.cuh (tsum butterflies), the PRE75
// attn fork's shfl_x, and the WMMA d4/d32 halves - all live in `build-hip`.
// CI tripwire: tools/amd_audit/check_wave32_dpp_guard.py (device IR: no ds_bpermute in the guarded shapes).
#pragma once

#include <cstdint>
#if !defined(__HIPCC__)
#include <cuda_runtime.h>   // (CUDA: declares __shfl_xor_sync / __float_as_int before these bodies; HIP: the
                            // hip_compat shim is force-included by the build, and test TUs include hip_runtime.h)
#endif
#include <type_traits>

// The gate names the RDNA wave32 targets explicitly (the `intrinsics.hpp` idiom): DPP `row_xmask` and
// `v_permlanex16` exist on gfx10+ and the waves here are wave32 (`oclc_wavefrontsize64_off` is linked;
// nothing in this repo builds a wave64 RDNA or a CDNA HIP target - and the gfx906 HIP backend stays out
// by macro and by its absence from the list).  Everywhere else the helpers compile to plain
// __shfl_xor_sync, bit-for-bit the same values.
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && (defined(__gfx1010__) || defined(__gfx1012__) || \
    defined(__gfx1013__) || defined(__gfx1030__) || defined(__gfx1032__) || defined(__gfx1034__) || \
    defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__))
#define STRATA_W32_DPP_ACTIVE 1   // (device pass only: the __gfxNNNN__ macros are per-target)
#endif

namespace strata {
namespace kernels {
namespace w32 {

// Raw 32-bit lane exchange, compile-time xor mask: 1, 2, 4, 8 (DPP row_xmask) or 16 (permlanex16).
template <int O>
__device__ __forceinline__ uint32_t xor_bits(uint32_t v) {
    static_assert(O == 1 || O == 2 || O == 4 || O == 8 || O == 16,
                  "w32::xor_bits takes the butterfly masks 1/2/4/8/16");
#if defined(STRATA_W32_DPP_ACTIVE)
    if constexpr (O == 16)
        return static_cast<uint32_t>(
            __builtin_amdgcn_permlanex16(static_cast<int>(v), static_cast<int>(v), 0x76543210u, 0xfedcba98u,
                                         false, false));
    else
        return static_cast<uint32_t>(
            __builtin_amdgcn_update_dpp(0, static_cast<int>(v), 0x160 + O, 0xf, 0xf, false));   // row_xmask:O
#else
    return static_cast<uint32_t>(__shfl_xor_sync(0xffffffffu, static_cast<int>(v), O));
#endif
}

__device__ __forceinline__ uint32_t xor_bits(uint32_t v, int o) {
    switch (o) {
        case 16: return xor_bits<16>(v);
        case 8:  return xor_bits<8>(v);
        case 4:  return xor_bits<4>(v);
        case 2:  return xor_bits<2>(v);
        case 1:  return xor_bits<1>(v);
        default: return static_cast<uint32_t>(__shfl_xor_sync(0xffffffffu, static_cast<int>(v), o));
    }
}

__device__ __forceinline__ int xor_int(int v, int o) { return static_cast<int>(xor_bits(static_cast<uint32_t>(v), o)); }
template <int O>
__device__ __forceinline__ int xor_int(int v) { return static_cast<int>(xor_bits<O>(static_cast<uint32_t>(v))); }

__device__ __forceinline__ float xor_float(float v, int o) {
    return __int_as_float(static_cast<int>(xor_bits(__float_as_int(v), o)));
}
template <int O>
__device__ __forceinline__ float xor_float(float v) {
    return __int_as_float(static_cast<int>(xor_bits<O>(__float_as_int(v))));
}

}  // namespace w32
}  // namespace kernels
}  // namespace strata
