// src/prefill/moe_f16_kq_decode.hpp - the pure bit/index helpers shared by moe_f16_kq.cu's K-quant prompt
// kernels and tests/core/moe_f16_kq_decode_test.cpp.  Host/device-safe, no CUDA/HIP types, so the host test
// exercises the same header decode the gfx11 kernels call.
//
// Layouts (ggml 3cf03257):
//   block_q5_K (176 B / 256 values): fp16 d, fp16 dmin, scales[12] (get_scale_min_k4's 6-bit scales/mins),
//     qh[32] (bit s of byte l is value-bit 4 of sub-block s, element l), qs[128] (4 groups of 32 bytes:
//     byte l's low nibble is value l, high nibble is value l+32).
//   block_q6_K (210 B / 256 values): ql[128] (two 64-byte halves), qh[64] (two 32-byte halves; 2-bit high
//     field), scales[16] (int8, two per 32-value sub-block, one per 16 values), fp16 d LAST.
//
// Planted negative controls:
//   -DSTRATA_NEGCTL_KQ_DECODE_BAD_Q5K_MIN   flips the high bit of Q5_K's 6-bit minimum decode
//   -DSTRATA_NEGCTL_KQ_DECODE_BAD_Q6K_SCALE swaps the two 16-value scales of a Q6_K 32-value sub-block
#pragma once

#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRATA_KQ_HD __host__ __device__
#else
#define STRATA_KQ_HD
#endif

namespace strata::prefill::fused::f16kq::decode {

// Byte i of the 16-byte K-quant header word (d, dmin, scales[12] for Q4_K/Q5_K).
STRATA_KQ_HD inline uint32_t header_byte(uint32_t x, uint32_t y, uint32_t z, uint32_t w, uint32_t i) {
    const uint32_t word = i < 4 ? x : i < 8 ? y : i < 12 ? z : w;
    return (word >> (8U * (i & 3U))) & 0xFFU;
}

// Bit s of each of the four bytes of w, packed into bits 0-3.
STRATA_KQ_HD inline uint32_t gather_bit(uint32_t w, int s) { return (((w >> s) & 0x01010101U) * 0x01020408U) >> 24U; }

// Bits 0-3 of `bits` to bit 4 of each byte.
STRATA_KQ_HD inline uint32_t spread_high_bits(uint32_t bits) { return ((bits * 0x00204081U) & 0x01010101U) << 4U; }

// Q5_K sub-block `j` (0..7): the 6-bit scale `sc` and minimum `mn` from the 12 scale bytes (header bytes 4..15).
STRATA_KQ_HD inline void q5k_scale_min(int j, uint32_t hx, uint32_t hy, uint32_t hz, uint32_t hw, uint32_t& sc, uint32_t& mn) {
    if (j < 4) {
        sc = header_byte(hx, hy, hz, hw, (uint32_t) j + 4U) & 63U;
        mn = header_byte(hx, hy, hz, hw, (uint32_t) j + 8U) & 63U;
    } else {
        sc = (header_byte(hx, hy, hz, hw, (uint32_t) j + 8U) & 0x0FU) |
             ((header_byte(hx, hy, hz, hw, (uint32_t) j) >> 6U) << 4U);
        mn = (header_byte(hx, hy, hz, hw, (uint32_t) j + 8U) >> 4U) |
             ((header_byte(hx, hy, hz, hw, (uint32_t) j + 4U) >> 6U) << 4U);
    }
#ifdef STRATA_NEGCTL_KQ_DECODE_BAD_Q5K_MIN
    mn ^= 1U;
#endif
}

// Q6_K down: local 64-value stage within a 256-value block (0..3), sub-block kb (0..1).
// The stage's nibble plane is low (stage 0,2) or high (stage 1,3) of ql.
STRATA_KQ_HD inline int q6k_down_nibble_shift(int local_stage) { return 4 * (local_stage & 1); }
// The selected 2-bit high field in qh: bits 0-1/2-3 (stage 0) .. 4-5/6-7 (stage 3).
STRATA_KQ_HD inline int q6k_down_field_shift(int local_stage, int kb) { return 4 * (local_stage & 1) + 2 * kb; }
// ql byte offset of kb's 32-value sub-block within the block.
STRATA_KQ_HD inline int q6k_down_ql_offset(int local_stage, int kb) { return 64 * (local_stage / 2) + 32 * kb; }
// qh byte offset loaded by a row's kb thread (16 bytes each, covering the half's 32 bytes).
STRATA_KQ_HD inline int q6k_down_qh_offset(int local_stage, int kb) { return 128 + 32 * (local_stage / 2) + 16 * kb; }
// Scale byte index (0..15 in the block's scales[16]) for sub-block kb, 16-value half `half16`.
STRATA_KQ_HD inline int q6k_down_scale_index(int local_stage, int kb, int half16) {
    const int sb = 2 * local_stage + kb;
    int idx = 2 * sb + half16;
#ifdef STRATA_NEGCTL_KQ_DECODE_BAD_Q6K_SCALE
    idx = 2 * sb + (1 - half16);
#endif
    return idx;
}

// FP16-activation stage addressing (moe_f16_kq.cu's ActStage16): a row holds F16 values, 64 per stage
// (128 bytes); each 16-byte chunk c carries values c*8..c*8+7 of the stage.  The staged LDS tile is
// [chunk][row] with stride (BN + 1) uint4 slots, the same layout ActStage builds for the int8 path.
// Planted negative control: swaps adjacent 16-byte chunks within a stage.
STRATA_KQ_HD inline int f16_act_row_offset(int stage, int chunk) {
    int c = chunk;
#ifdef STRATA_NEGCTL_KQ_F16_ACT_BAD_STAGE
    c ^= 1;
#endif
    return stage * 128 + c * 16;
}
STRATA_KQ_HD inline int f16_act_slot(int chunk, int row, int stride) { return chunk * stride + row; }

}  // namespace strata::prefill::fused::f16kq::decode
