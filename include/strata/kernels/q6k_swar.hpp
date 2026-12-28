// include/strata/kernels/q6k_swar.hpp - the Q6_K / Q3_K per-byte weight unpack as plain 32-bit word arithmetic.
//
// The Q6_K dot (llama.cpp vecdotq.cuh vec_dot_q6_K_q8_1_impl_mmvq, ported verbatim in iq_kernels.cu and as
// q6_q8_dot_impl in native_mmvq.cu) turns four 6-bit quants into four signed bytes with
//
//     vi = __vsubss4(vil | vih, 0x20202020);        // each byte: (vil | vih) - 32, signed-saturated
//
// On NVIDIA that is a short emulated sequence; on HIP it is hip_compat::vsubss4 (intrinsics.hpp): a 6-op SWAR
// vsub4 plus a 10-12-op signed-overflow clamp, ~16-18 VALU ops per call, and Q6_K calls it twice per dot.
//
// THE PRECONDITION THAT MAKES THE CLAMP DEAD: every byte of `x = vil | vih` is in [0x00, 0x3F] - vil is masked with
// 0x0f0f0f0f (bytes 0..15) and vih with 0x30303030 (bytes 0, 16, 32, 48), so their OR is 0..63 per byte whatever the
// loaded words hold.  x - 32 is then in [-32, 31]: no byte can saturate, and no borrow needs to cross a lane.  So:
//
//     x + 0x60 per byte : [0x00, 0x3F] -> [0x60, 0x9F]   (max 0x9F < 0x100: NO carry into the next byte)
//     ^ 0x80 per byte   : [0x60, 0x7F] -> [0xE0, 0xFF]   (x = 0..31  -> -32..-1)
//                         [0x80, 0x9F] -> [0x00, 0x1F]   (x = 32..63 ->   0..31)
//
// i.e. (x + 0x60606060) ^ 0x80808080 == __vsubss4(x, 0x20202020) bit for bit, in 2 VALU ops instead of ~18.  The
// helpers below take the raw (vl, vh) words and apply the masks THEMSELVES, so no call site can hand the SWAR a byte
// outside [0x00, 0x3F].  tests/core/q6k_swar_parity_test.cpp checks all 64 byte values in every lane, all 64^4 packed
// 4-byte words, and 2^24 random (vl, vh) word pairs through q6k_vi / q3k_vi, against a verbatim host port of
// hip_compat::vsubss4 and a naive per-byte saturating subtract, plus the negative controls (a byte >= 0x80, a
// perturbed constant) that MUST fail.
//
// Q3_K's unpack is the same idea and was already used by IlQ3K: vi = vil - vih with vil = 0..3 and vih in {0, 4}
// cannot saturate either, and vil - 4 == vil | 0xFC for vil < 4, so vi = vil | (bit * 252) (252 < 256: no carry).
//
// Host-compilable (no CUDA/HIP headers) so the CPU parity test exercises THIS code, not a copy of it.
#pragma once

#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRATA_Q6K_SWAR_HD __host__ __device__ __forceinline__
#else
#define STRATA_Q6K_SWAR_HD inline
#endif

namespace strata::kernels {

/// Each byte of `x` minus 32, as signed bytes.  PRECONDITION (established by the masks in q6k_vi at every call site):
/// every byte of `x` is in [0x00, 0x3F]; then this is bitwise __vsubss4(x, 0x20202020).  (The identity in fact holds
/// for every byte in [0x00, 0x7F] - x + 0x60 <= 0xDF carries nowhere and x - 32 >= -32 cannot saturate - and breaks
/// from 0x80 up: 0x80..0x9F saturate, 0xA0.. carry into the next byte.  The parity test pins both edges.)
STRATA_Q6K_SWAR_HD int q6k_sub32_swar(int x) {
    return static_cast<int>((static_cast<uint32_t>(x) + 0x60606060u) ^ 0x80808080u);
}

/// Q6_K: the four signed weights of half `i` (0 or 1) of a thread's (vl, vh) words - q6_q8_dot_impl's
/// `__vsubss4(vil | vih, 0x20202020)` with its masks, which establish q6k_sub32_swar's precondition here.
/// (Unsigned shifts: after the masks they select the same bits as the original signed `>>`, and `<< 4` of a negative
/// int is not left to the compiler.)
STRATA_Q6K_SWAR_HD int q6k_vi(int vl, int vh, int i) {
    const uint32_t vil = (static_cast<uint32_t>(vl) >> (4 * i)) & 0x0f0f0f0fu;
    const uint32_t vih = ((static_cast<uint32_t>(vh) >> (4 * i)) << 4) & 0x30303030u;
    return q6k_sub32_swar(static_cast<int>(vil | vih));
}

/// Q3_K: the four signed weights of step `i` (0..3) - q3_q8_dot_impl's `__vsubss4(vil, vih)` with
/// vil = (vl >> 2i) & 0x03030303 and vih = ((vh >> i) << 2) & 0x04040404 (vh is the inverted hmask): vil - 4 never
/// saturates and equals vil | 0xFC, the form IlQ3K already uses.
/// (uint32 arithmetic: 0x01000000 * 252 does not fit an int.)
STRATA_Q6K_SWAR_HD int q3k_vi(int vl, int vh, int i) {
    const uint32_t vil = (static_cast<uint32_t>(vl) >> (2 * i)) & 0x03030303u;
    const uint32_t bit = (static_cast<uint32_t>(vh) >> i) & 0x01010101u;
    return static_cast<int>(vil | (bit * 252u));
}

}  // namespace strata::kernels
