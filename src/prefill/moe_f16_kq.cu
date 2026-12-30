// src/prefill/moe_f16_kq.cu - see moe_f16_kq.hpp.  gfx11 only (opt-in STRATA_PF_F16=1 with STRATA_PF_FUSED_KQ=1).
//
// gufo's routed-expert kernels for the K-quants, on Strata's tables (the work item, the WMMA and the down epilogue
// are moe_f16_common.cuh's):
//   - gate/up (Q4_K, Q5_K): the weight codes stay packed in LDS (one 32-byte nibble group per row and stage) and
//     each wave turns its own 16 rows into F16 right after the LDS read: w = q * (d sc) - dmin m as one packed FMA;
//   - down (Q5_1): a K block's 16 code bytes and its high-bit word in LDS, w = q d + m per wave.
//   - down (Q5_K, Q6_K): UD-Q4_K_XL's Q5_K / Q6_K downs (q4_lite geometry, K = n_ff a multiple of 256): Q5_K
//     shares the gate/up header/qh/qs decode (same 6-bit scale/min, 5th bit plane); Q6_K's two ql halves, qh 2-bit
//     fields and two int8 scales per 32-value sub-block are decoded per stage (moe_f16_kq_decode.hpp's helpers).
//   - the FP16-activation pair (F16A=true, native_f16_act): when both products are K-quant kernels, the activation
//     (mixed_h) and the intermediate H are staged as the saturated FP16 the baseline FP16 prompt path uses
//     (ActStage16 / gu_epilogue_f16), removing the fused path's int8 activation/H quantization, and each weight is
//     decoded with the baseline FP32 dequant formula and one RN FP16 conversion (codes_to_halves_exact* /
//     moe_f16_kq_decode.hpp's kq/q51/q6k_weight_f32); the WMMA reduction runs K ascending in 16-value steps, the
//     same order as the baseline strata_pf_gemm_f16 kernel.  The old int8 path stays for mixed-format pairs (e.g.
//     Q4_K gate/up with Q8_0 down) and MMQ-fallback cases where the caller supplies no FP16 H buffer.
// The output differs from native_w11_kernel's (F16 weights instead of int8 sub-blocks), like STRATA_PF_FUSED_KQ's
// does from the MMQ path.
//
// Adapted from gufo 97b8645f: src/models/qwen38_flash_next/kernels/rocm/kernels.hip.cpp
// (RoutedF16GEMMKernel and its helpers).
// MIT License
// Copyright (c) 2026 gufo contributors
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
#include "moe_f16_kq.hpp"

#include "moe_f16_common.cuh"
#include "moe_f16_kq_decode.hpp"

#include "ggml.h"

#include <algorithm>

namespace strata::prefill::fused::f16kq {
namespace {

using namespace f16;

constexpr int T_Q4_K = GGML_TYPE_Q4_K, T_Q5_K = GGML_TYPE_Q5_K, T_Q5_1 = GGML_TYPE_Q5_1,
              T_Q6_K = GGML_TYPE_Q6_K;
constexpr int GU_NS = kF16N / 64, D_NS = kF16FF / 64;   // stages of 64 values
constexpr int FEAT = 64;                             // features (gate rows = up rows) per gate/up item

// Bit s of each of the four bytes of w, packed into bits 0-3.
__device__ __forceinline__ uint32_t gather_bit(uint32_t w, int s) { return decode::gather_bit(w, s); }
// Bits 0-3 of `bits` to bit 4 of each byte.
__device__ __forceinline__ uint32_t spread_high_bits(uint32_t bits) {
#if STRATA_F16_DEVICE
    return ((__umul24(bits, 0x00204081U) & 0x01010101U) << 4U);
#else
    return decode::spread_high_bits(bits);
#endif
}

constexpr uint32_t HALF_MAGIC = 0x64646464U;   // the high bytes of 1024.0 as F16
// Four code bytes (< 32) to four halves: 1024 + q exactly, minus 1024, then q * scale + bias.
__device__ __forceinline__ void codes_to_halves(uint32_t codes, __half2 magic, __half2 scale2, __half2 bias2, __half2& lo,
                                                __half2& hi) {
#if STRATA_F16_DEVICE
    const uint32_t p0 = __builtin_amdgcn_perm(codes, HALF_MAGIC, 0x01050004U);
    const uint32_t p1 = __builtin_amdgcn_perm(codes, HALF_MAGIC, 0x03070206U);
    lo = __hfma2(__hadd2(__builtin_bit_cast(__half2, p0), magic), scale2, bias2);
    hi = __hfma2(__hadd2(__builtin_bit_cast(__half2, p1), magic), scale2, bias2);
#else
    (void) codes; (void) magic; (void) scale2; (void) bias2; lo = hi = __half2{};
#endif
}

// F16A: exact baseline FP32 weight decode -> one RN FP16 conversion per weight (moe_f16_kq_decode.hpp's
// kq_weight_f32 / q51_weight_f32 / q6k_weight_f32; same byte order as codes_to_halves: b0,b1 -> lo, b2,b3 -> hi).
__device__ __forceinline__ void codes_to_halves_exact(uint32_t codes, float d1, float m1, __half2& lo, __half2& hi) {
#if STRATA_F16_DEVICE
    lo = __floats2half2_rn(decode::kq_weight_f32(d1, m1, codes & 0xFFu),
                           decode::kq_weight_f32(d1, m1, (codes >> 8) & 0xFFu));
    hi = __floats2half2_rn(decode::kq_weight_f32(d1, m1, (codes >> 16) & 0xFFu),
                           decode::kq_weight_f32(d1, m1, codes >> 24));
#else
    (void) codes; (void) d1; (void) m1; lo = hi = __half2{};
#endif
}
__device__ __forceinline__ void codes_to_halves_q51_exact(uint32_t codes, float d, float m, __half2& lo, __half2& hi) {
#if STRATA_F16_DEVICE
    lo = __floats2half2_rn(decode::q51_weight_f32(d, m, codes & 0xFFu),
                           decode::q51_weight_f32(d, m, (codes >> 8) & 0xFFu));
    hi = __floats2half2_rn(decode::q51_weight_f32(d, m, (codes >> 16) & 0xFFu),
                           decode::q51_weight_f32(d, m, codes >> 24));
#else
    (void) codes; (void) d; (void) m; lo = hi = __half2{};
#endif
}
__device__ __forceinline__ void codes_to_halves_q6k_exact(uint32_t codes, float dsc, __half2& lo, __half2& hi) {
#if STRATA_F16_DEVICE
    lo = __floats2half2_rn(decode::q6k_weight_f32(dsc, codes & 0xFFu),
                           decode::q6k_weight_f32(dsc, (codes >> 8) & 0xFFu));
    hi = __floats2half2_rn(decode::q6k_weight_f32(dsc, (codes >> 16) & 0xFFu),
                           decode::q6k_weight_f32(dsc, codes >> 24));
#else
    (void) codes; (void) dsc; lo = hi = __half2{};
#endif
}

// Saturated F16 store for the FP16-activation path's H: the same conversion as kernels.cu's hf_sat (finite
// values clamp to +-65504, NaN stays NaN) so the down product sees the baseline FP16 path's H values.
__device__ __forceinline__ uint16_t f16_sat(float f) {
    return __half_as_ushort(__float2half_rn(isnan(f) ? f : fminf(fmaxf(f, -65504.0f), 65504.0f)));
}

// Direct FP16 activation (or H) staging for the quality-preserving variant (F16A): BN rows x 8 chunks of 8 halves
// per 64-value stage, read straight from the row-major F16 source into the same LDS layout ActStage builds.  The
// source row stride is a multiple of 16 bytes (kF16N*2 / kF16FF*2), and the base is 256-byte aligned.
template <int BN> struct ActStage16 {
    static constexpr int FETCH = BN * 8 / THREADS, STRIDE = BN + 1, BYTES = 2 * 4 * STRIDE * 16;
    const uint8_t* rowptr[FETCH];
    int chunk[FETCH], slot[FETCH];
    uint4 frag[FETCH];
    __device__ __forceinline__ void init(const uint8_t* base, size_t ld, const int* rows, int tid) {
#pragma unroll
        for (int i = 0; i < FETCH; ++i) {
            const int id = tid + i * THREADS, t = id >> 3, c = id & 7;
            rowptr[i] = rows[t] >= 0 ? base + (size_t) rows[t] * ld : nullptr;
            chunk[i] = c;
            slot[i] = decode::f16_act_slot(c, t, STRIDE);
        }
    }
    __device__ __forceinline__ void fetch(int s) {
#pragma unroll
        for (int i = 0; i < FETCH; ++i)
            frag[i] = rowptr[i] != nullptr
                          ? *reinterpret_cast<const uint4*>(rowptr[i] + decode::f16_act_row_offset(s, chunk[i]))
                          : make_uint4(0u, 0u, 0u, 0u);
    }
    __device__ __forceinline__ void commit(uint4* s_act) const {
#pragma unroll
        for (int i = 0; i < FETCH; ++i) s_act[slot[i]] = frag[i];
    }
};
template <bool F16A, int BN> struct ActSel { using type = ActStage<BN>; };
template <int BN> struct ActSel<true, BN> { using type = ActStage16<BN>; };

// FP16-activation gate/up epilogue: SwiGLU and saturated F16 H (row-major [routed row][kF16FF]) for the next stage.
template <int BN>
__device__ __forceinline__ void gu_epilogue_f16(const v8f (&acc)[BN / 16], uint8_t* lds, int tid, int live_tiles, int nrows,
                                                int row0, int fb, uint16_t* __restrict__ out) {
    const int wave = tid >> 5, lane = tid & 31, sub_lane = lane & 15, half_id = lane >> 4;
    float* base = reinterpret_cast<float*>(lds);
    float* scratch = base + wave * GU_EPI_PLANE;
#pragma unroll
    for (int j = 0; j < BN / 16; ++j) {
        if (j >= live_tiles) break;   // uniform
#pragma unroll
        for (int l = 0; l < 8; ++l) scratch[sub_lane * GU_EPI_STRIDE + 2 * l + half_id] = acc[j][l];
        __syncthreads();
        if (tid < 32) {
            const int t = tid >> 1, hh = tid & 1, r = j * 16 + t;
            if (r < nrows) {
                uint16_t* o = out + (size_t) (row0 + r) * kF16FF + (size_t) fb * 64 + 32 * hh;
#pragma unroll
                for (int f = 0; f < 32; ++f) {
                    const int ft = 32 * hh + f;
                    const int idx = (ft >> 4) * GU_EPI_PLANE + t * GU_EPI_STRIDE + (ft & 15);
                    const float gt = base[idx], up = base[idx + 4 * GU_EPI_PLANE];
                    o[f] = f16_sat(gt / (1.0f + __expf(-gt)) * up);
                }
            }
        }
        __syncthreads();
    }
}

// Gate/up (Q4_K / Q5_K): code rows 0..63 are the item's gate rows, 64..127 its up rows; a thread pair per row.
// F16A=false keeps the int8-activation/H path native_w11_kernel uses; F16A=true stages the row-major FP16
// activation (mixed_h) directly and writes saturated FP16 H for the FP16-activation down kernels.
template <int WT, int BN, bool F16A>
__global__ void __launch_bounds__(THREADS) gate_up_kernel(const Batch b, const NativeGeom geo, const int32_t* __restrict__ ts,
                                                          const int2* __restrict__ tiles, const int32_t* __restrict__ off,
                                                          const uint8_t* __restrict__ act, const int32_t* __restrict__ src,
                                                          uint8_t* __restrict__ out) {
#if STRATA_F16_DEVICE
    using AS = typename ActSel<F16A, BN>::type;
    constexpr bool Q5K = WT == T_Q5_K;
    constexpr int BLOCK_CHUNKS = Q5K ? 11 : 9;   // 16-byte chunks per 256-value block
    constexpr int CODE_CHUNK = Q5K ? 3 : 1;      // the first chunk of qs
    // LDS (bytes): codes ROWS x 2 chunks (swizzled); Q5_K's high bits and the (scale, bias) half2 per row and K
    // block; the activations.  The epilogue reuses the front.
    constexpr int CODE_BYTES = ROWS * 2 * 16;
    constexpr int HIGH_BYTES = Q5K ? 2 * ROWS * 4 : 0;
    constexpr int SCALE_BYTES = F16A ? 2 * ROWS * 8 : 2 * ROWS * 4;   // F16A: float2 (d1, m1) exact baseline decode
    constexpr int STAGE_BYTES = CODE_BYTES + HIGH_BYTES + SCALE_BYTES + AS::BYTES;
    static_assert(GU_EPI_BYTES <= STAGE_BYTES, "the epilogue fits the stage");
    __shared__ __attribute__((aligned(16))) uint8_t lds[STAGE_BYTES];
    __shared__ int srow[BN];
    auto* s_codes = reinterpret_cast<uint4*>(lds);
    auto* s_high = reinterpret_cast<uint32_t*>(lds + CODE_BYTES);
    auto* s_scale = reinterpret_cast<uint32_t*>(lds + CODE_BYTES + HIGH_BYTES);
    auto* s_act = reinterpret_cast<uint4*>(lds + CODE_BYTES + HIGH_BYTES + SCALE_BYTES);

    const int tid = threadIdx.x, wave = tid >> 5, sub_lane = tid & 15;
    const int f_c = tid & 1;   // this thread's chunk (and K block) of its weight row
    const auto swizzle = [](int row, int c) { return row * 2 + (c ^ ((row >> 2) & 1)); };
    [[maybe_unused]] const __half2 magic = __floats2half2_rn(-1024.0f, -1024.0f);

    int fb, e, row0, nrows;
    if (!work_item<BN, GU_NFB>(b, ts, tiles, off, blockIdx.x, fb, e, row0, nrows)) return;
    const int live_tiles = (nrows + 15) / 16;
    const uint8_t* blob = b.blob[e - b.e0];
    if (tid < BN) srow[tid] = tid < nrows ? src[row0 + tid] : -1;
    __syncthreads();

    const uint8_t* f_ptr = blob + ((tid >> 1) >= FEAT ? geo.up_off : 0) + (size_t) (fb * FEAT + ((tid >> 1) & (FEAT - 1))) * geo.gu_row;
    uint4 f_header = make_uint4(0u, 0u, 0u, 0u), f_codes, f_qh[2] = {};
    uint4 code_cache[4];   // the block's four nibble groups, this thread's chunk of each
    uint32_t f_high = 0;
    int f_sb32 = 0;
    AS as;
    if constexpr (F16A) as.init(act, (size_t) kF16N * 2, srow, tid);   // FP16 mixed_h rows (token stride)
    else as.init(act, GU_ACT_LD, srow, tid);                            // the int8 activation rows

    const auto fetch_stage = [&](int s) {
        const int kb0 = 2 * s;
        const uint4* blk = reinterpret_cast<const uint4*>(f_ptr) + (kb0 / 8) * BLOCK_CHUNKS;
        if (kb0 % 8 == 0) {   // a new 256-value block every four stages
            f_header = blk[0];
#pragma unroll
            for (int group = 0; group < 4; ++group) code_cache[group] = blk[CODE_CHUNK + group * 2 + f_c];
            if constexpr (Q5K) {
                f_qh[0] = blk[1];
                f_qh[1] = blk[2];
            }
        }
        const int sb32 = (kb0 % 8) + f_c;
        {
            const int group = sb32 / 2;   // uniform across the wave
            const uint32_t low = 0u - (group & 1u), high = 0u - ((group >> 1u) & 1u);
            const auto select = [](uint32_t a, uint32_t bb, uint32_t mask) {
                uint32_t value;
                asm("v_cndmask_b32_e64 %0, %1, %2, %3" : "=v"(value) : "v"(a), "v"(bb), "s"(mask));
                return value;
            };
            const uint4 &c0 = code_cache[0], &c1 = code_cache[1], &c2 = code_cache[2], &c3 = code_cache[3];
            f_codes = make_uint4(select(select(c0.x, c1.x, low), select(c2.x, c3.x, low), high),
                                 select(select(c0.y, c1.y, low), select(c2.y, c3.y, low), high),
                                 select(select(c0.z, c1.z, low), select(c2.z, c3.z, low), high),
                                 select(select(c0.w, c1.w, low), select(c2.w, c3.w, low), high));
        }
        f_sb32 = sb32;
        if constexpr (Q5K) {
            const uint32_t qh[8] = {f_qh[0].x, f_qh[0].y, f_qh[0].z, f_qh[0].w, f_qh[1].x, f_qh[1].y, f_qh[1].z, f_qh[1].w};
            uint32_t hb = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) hb |= gather_bit(qh[i], sb32) << (4 * i);
            f_high = hb;
        }
        as.fetch(s);
    };

    const auto commit_stage = [&]() {
        const int row = tid >> 1;
        s_codes[swizzle(row, f_c)] = f_codes;
        if constexpr (Q5K) s_high[f_c * ROWS + row] = f_high;
        const int sb32 = f_sb32;
        uint32_t sc, mn;
        decode::q5k_scale_min(sb32, f_header.x, f_header.y, f_header.z, f_header.w, sc, mn);
        const __half2 dm = __builtin_bit_cast(__half2, f_header.x);
        const float scale = __low2float(dm) * (float) sc, offset = __high2float(dm) * (float) mn;
        if constexpr (F16A)
            reinterpret_cast<float2*>(s_scale)[f_c * ROWS + row] = make_float2(scale, offset);
        else
            s_scale[f_c * ROWS + row] = __builtin_bit_cast(uint32_t, __floats2half2_rn(scale, -offset));
        as.commit(s_act);
    };

    v8f acc[BN / 16];
#pragma unroll
    for (int j = 0; j < BN / 16; ++j) acc[j] = v8f{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const auto compute_stage = [&]() {
        const int row = wave * 16 + sub_lane;   // waves 0-3: gate rows, 4-7: the matching up rows
        const uint4 raw0 = s_codes[swizzle(row, 0)], raw1 = s_codes[swizzle(row, 1)];
#pragma unroll
        for (int kb = 0; kb < 2; ++kb) {
            [[maybe_unused]] __half2 scale2{}, bias2{};
            [[maybe_unused]] float2 sm{};
            if constexpr (F16A)
                sm = reinterpret_cast<const float2*>(s_scale)[kb * ROWS + row];
            else {
                const __half2 sb = __builtin_bit_cast(__half2, s_scale[kb * ROWS + row]);
                scale2 = __low2half2(sb); bias2 = __high2half2(sb);
            }
            // elements 0-15 of K block 2s + kb are the low (kb = 0) or high (kb = 1) nibbles of chunk 0, 16-31 of chunk 1
            const unsigned shift = 4U * (unsigned) kb;
            const uint32_t words[8] = {raw0.x, raw0.y, raw0.z, raw0.w, raw1.x, raw1.y, raw1.z, raw1.w};
            const uint32_t hb = Q5K ? s_high[kb * ROWS + row] : 0U;
            __half2 h[16];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                uint32_t nib = (words[i] >> shift) & 0x0F0F0F0FU;
                if constexpr (Q5K) nib |= spread_high_bits((hb >> (4 * i)) & 0xFU);
                if constexpr (F16A) codes_to_halves_exact(nib, sm.x, sm.y, h[2 * i], h[2 * i + 1]);
                else codes_to_halves(nib, magic, scale2, bias2, h[2 * i], h[2 * i + 1]);
            }
            v16h a_lo, a_hi;
            __builtin_memcpy(&a_lo, &h[0], 32);
            __builtin_memcpy(&a_hi, &h[8], 32);
            mma_tiles<BN>(acc, a_lo, a_hi, s_act, kb, sub_lane, live_tiles);
        }
    };

    fetch_stage(0);
    for (int s = 0; s < GU_NS; ++s) {
        commit_stage();
        __syncthreads();
        if (s + 1 < GU_NS) fetch_stage(s + 1);
        compute_stage();
        __syncthreads();
    }
    if constexpr (F16A) gu_epilogue_f16<BN>(acc, lds, tid, live_tiles, nrows, row0, fb, reinterpret_cast<uint16_t*>(out));
    else gu_epilogue<BN>(acc, lds, tid, live_tiles, nrows, row0, fb, out);
#else
    (void) b; (void) geo; (void) ts; (void) tiles; (void) off; (void) act; (void) src; (void) out;
    __builtin_trap();
#endif
}

// Q5_1 down: 128 of the 2560 output rows against a tile's (or pair's) H rows, K = 640 in 10 stages; the routed rows'
// FP32 outputs in `dm` (native_w11_kernel<T_Q5_1, false>'s).
template <int BN, bool F16A>
__global__ void __launch_bounds__(THREADS) down_kernel(const Batch b, const NativeGeom geo, const int32_t* __restrict__ ts,
                                                       const int2* __restrict__ tiles, const int32_t* __restrict__ off,
                                                       const uint8_t* __restrict__ h, float* __restrict__ dm) {
#if STRATA_F16_DEVICE
    using AS = typename ActSel<F16A, BN>::type;
    constexpr int CODE_BYTES = ROWS * 2 * 16, HIGH_BYTES = 2 * ROWS * 4;
    constexpr int SCALE_BYTES = F16A ? 2 * ROWS * 8 : 2 * ROWS * 4;   // F16A: float2 (d, m) exact baseline decode
    constexpr int STAGE_BYTES = CODE_BYTES + HIGH_BYTES + SCALE_BYTES + AS::BYTES;
    static_assert(D_EPI_BYTES <= STAGE_BYTES, "the epilogue fits the stage");
    __shared__ __attribute__((aligned(16))) uint8_t lds[STAGE_BYTES];
    __shared__ int srow[BN];
    auto* s_codes = reinterpret_cast<uint4*>(lds);
    auto* s_high = reinterpret_cast<uint32_t*>(lds + CODE_BYTES);
    auto* s_scale = reinterpret_cast<uint32_t*>(lds + CODE_BYTES + HIGH_BYTES);
    auto* s_act = reinterpret_cast<uint4*>(lds + CODE_BYTES + HIGH_BYTES + SCALE_BYTES);

    const int tid = threadIdx.x, wave = tid >> 5, sub_lane = tid & 15;
    const int f_c = tid & 1;   // this thread's K block of its weight row
    const auto swizzle = [](int row, int c) { return row * 2 + (c ^ ((row >> 2) & 1)); };
    [[maybe_unused]] const __half2 magic = __floats2half2_rn(-1024.0f, -1024.0f);

    int fb, e, row0, nrows;
    if (!work_item<BN, D_NFB>(b, ts, tiles, off, blockIdx.x, fb, e, row0, nrows)) return;
    const int live_tiles = (nrows + 15) / 16;
    if (tid < BN) srow[tid] = tid < nrows ? row0 + tid : -1;   // H is indexed by the routed row
    __syncthreads();

    const uint2* f_ptr = reinterpret_cast<const uint2*>(b.blob[e - b.e0] + geo.down_off + (size_t) (fb * ROWS + (tid >> 1)) * geo.d_row);
    uint4 f_codes;
    uint32_t f_high = 0, f_dm = 0;
    AS as;
    if constexpr (F16A) as.init(h, (size_t) kF16FF * 2, srow, tid);   // FP16 H rows (routed-row stride)
    else as.init(h, H_LD, srow, tid);                                 // int8 H blocks
    const auto fetch_stage = [&](int s) {
        const uint2* words = f_ptr + (2 * s + f_c) * 3;   // block_q5_1: {d, m}, qh, qs[16]
        const uint2 w0 = words[0], w1 = words[1], w2 = words[2];
        f_codes = make_uint4(w1.x, w1.y, w2.x, w2.y);
        f_high = w0.y;
        f_dm = w0.x;
        as.fetch(s);
    };
    const auto commit_stage = [&]() {
        const int row = tid >> 1;
        s_codes[swizzle(row, f_c)] = f_codes;
        s_high[f_c * ROWS + row] = f_high;
        if constexpr (F16A) {
            const __half2 dm = __builtin_bit_cast(__half2, f_dm);
            reinterpret_cast<float2*>(s_scale)[f_c * ROWS + row] = make_float2(__low2float(dm), __high2float(dm));
        } else {
            s_scale[f_c * ROWS + row] = f_dm;   // the half2 (d, m): w = q d + m
        }
        as.commit(s_act);
    };
    v8f acc[BN / 16];
#pragma unroll
    for (int j = 0; j < BN / 16; ++j) acc[j] = v8f{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const auto compute_stage = [&]() {
        const int row = wave * 16 + sub_lane;
        const uint4 raw[2] = {s_codes[swizzle(row, 0)], s_codes[swizzle(row, 1)]};
#pragma unroll
        for (int kb = 0; kb < 2; ++kb) {
            [[maybe_unused]] __half2 scale2{}, bias2{};
            [[maybe_unused]] float2 dm{};
            if constexpr (F16A)
                dm = reinterpret_cast<const float2*>(s_scale)[kb * ROWS + row];
            else {
                const __half2 sb = __builtin_bit_cast(__half2, s_scale[kb * ROWS + row]);
                scale2 = __low2half2(sb); bias2 = __high2half2(sb);
            }
            // elements 0-15 are the low nibbles of the 16 code bytes, 16-31 the high, plus bit j of the high-bit word
            const uint32_t words[4] = {raw[kb].x, raw[kb].y, raw[kb].z, raw[kb].w};
            const uint32_t hb = s_high[kb * ROWS + row];
            __half2 hh[16];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t lo = (words[i] & 0x0F0F0F0FU) | spread_high_bits((hb >> (4 * i)) & 0xFU);
                const uint32_t hi = ((words[i] >> 4U) & 0x0F0F0F0FU) | spread_high_bits((hb >> (16 + 4 * i)) & 0xFU);
                if constexpr (F16A) {
                    codes_to_halves_q51_exact(lo, dm.x, dm.y, hh[2 * i], hh[2 * i + 1]);
                    codes_to_halves_q51_exact(hi, dm.x, dm.y, hh[8 + 2 * i], hh[8 + 2 * i + 1]);
                } else {
                    codes_to_halves(lo, magic, scale2, bias2, hh[2 * i], hh[2 * i + 1]);
                    codes_to_halves(hi, magic, scale2, bias2, hh[8 + 2 * i], hh[8 + 2 * i + 1]);
                }
            }
            v16h a_lo, a_hi;
            __builtin_memcpy(&a_lo, &hh[0], 32);
            __builtin_memcpy(&a_hi, &hh[8], 32);
            mma_tiles<BN>(acc, a_lo, a_hi, s_act, kb, sub_lane, live_tiles);
        }
    };
    fetch_stage(0);
    for (int s = 0; s < D_NS; ++s) {
        commit_stage();
        __syncthreads();
        if (s + 1 < D_NS) fetch_stage(s + 1);
        compute_stage();
        __syncthreads();
    }
    down_epilogue<BN>(acc, lds, tid, live_tiles, nrows, row0, fb, dm);
#else
    (void) b; (void) geo; (void) ts; (void) tiles; (void) off; (void) h; (void) dm;
    __builtin_trap();
#endif
}

// Q5_K down: the same header/qh/qs decode as the Q5_K gate/up kernel (BLOCK_CHUNKS 11, qh chunks 1-2, qs from
// chunk 3), 128 output rows per item, stages of 64 values (two 32-value sub-blocks).  n_ff must be a multiple of
// 256 (checked by covers_down); q4_lite's 512 is two blocks, eight stages.
template <int BN, bool F16A>
__global__ void __launch_bounds__(THREADS) down_q5k_kernel(const Batch b, const NativeGeom geo, const int32_t* __restrict__ ts,
                                                           const int2* __restrict__ tiles, const int32_t* __restrict__ off,
                                                           const uint8_t* __restrict__ h, float* __restrict__ dm) {
#if STRATA_F16_DEVICE
    using AS = typename ActSel<F16A, BN>::type;
    constexpr int BLOCK_CHUNKS = 11, CODE_CHUNK = 3;
    constexpr int CODE_BYTES = ROWS * 2 * 16, HIGH_BYTES = 2 * ROWS * 4;
    constexpr int SCALE_BYTES = F16A ? 2 * ROWS * 8 : 2 * ROWS * 4;   // F16A: float2 (d1, m1) exact baseline decode
    constexpr int STAGE_BYTES = CODE_BYTES + HIGH_BYTES + SCALE_BYTES + AS::BYTES;
    static_assert(D_EPI_BYTES <= STAGE_BYTES, "the epilogue fits the stage");
    __shared__ __attribute__((aligned(16))) uint8_t lds[STAGE_BYTES];
    __shared__ int srow[BN];
    auto* s_codes = reinterpret_cast<uint4*>(lds);
    auto* s_high = reinterpret_cast<uint32_t*>(lds + CODE_BYTES);
    auto* s_scale = reinterpret_cast<uint32_t*>(lds + CODE_BYTES + HIGH_BYTES);
    auto* s_act = reinterpret_cast<uint4*>(lds + CODE_BYTES + HIGH_BYTES + SCALE_BYTES);

    const int tid = threadIdx.x, wave = tid >> 5, sub_lane = tid & 15;
    const int f_c = tid & 1;
    const auto swizzle = [](int row, int c) { return row * 2 + (c ^ ((row >> 2) & 1)); };
    [[maybe_unused]] const __half2 magic = __floats2half2_rn(-1024.0f, -1024.0f);

    int fb, e, row0, nrows;
    if (!work_item<BN, D_NFB>(b, ts, tiles, off, blockIdx.x, fb, e, row0, nrows)) return;
    const int live_tiles = (nrows + 15) / 16;
    if (tid < BN) srow[tid] = tid < nrows ? row0 + tid : -1;   // H is indexed by the routed row
    __syncthreads();

    const uint8_t* f_ptr = b.blob[e - b.e0] + geo.down_off + (size_t) (fb * ROWS + (tid >> 1)) * geo.d_row;
    uint4 f_header = make_uint4(0u, 0u, 0u, 0u), f_codes, f_qh[2] = {};
    uint4 code_cache[4];
    uint32_t f_high = 0;
    int f_sb32 = 0;
    AS as;
    if constexpr (F16A) as.init(h, (size_t) kF16FF * 2, srow, tid);
    else as.init(h, H_LD, srow, tid);
    const auto fetch_stage = [&](int s) {
        const int kb0 = 2 * s;
        const uint4* blk = reinterpret_cast<const uint4*>(f_ptr) + (kb0 / 8) * BLOCK_CHUNKS;
        if (kb0 % 8 == 0) {
            f_header = blk[0];
#pragma unroll
            for (int group = 0; group < 4; ++group) code_cache[group] = blk[CODE_CHUNK + group * 2 + f_c];
            f_qh[0] = blk[1];
            f_qh[1] = blk[2];
        }
        const int sb32 = (kb0 % 8) + f_c;
        {
            const int group = sb32 / 2;
            const uint32_t low = 0u - (group & 1u), high = 0u - ((group >> 1u) & 1u);
            const auto select = [](uint32_t a, uint32_t bb, uint32_t mask) {
                uint32_t value;
                asm("v_cndmask_b32_e64 %0, %1, %2, %3" : "=v"(value) : "v"(a), "v"(bb), "s"(mask));
                return value;
            };
            const uint4 &c0 = code_cache[0], &c1 = code_cache[1], &c2 = code_cache[2], &c3 = code_cache[3];
            f_codes = make_uint4(select(select(c0.x, c1.x, low), select(c2.x, c3.x, low), high),
                                 select(select(c0.y, c1.y, low), select(c2.y, c3.y, low), high),
                                 select(select(c0.z, c1.z, low), select(c2.z, c3.z, low), high),
                                 select(select(c0.w, c1.w, low), select(c2.w, c3.w, low), high));
        }
        f_sb32 = sb32;
        const uint32_t qh[8] = {f_qh[0].x, f_qh[0].y, f_qh[0].z, f_qh[0].w, f_qh[1].x, f_qh[1].y, f_qh[1].z, f_qh[1].w};
        uint32_t hb = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) hb |= gather_bit(qh[i], sb32) << (4 * i);
        f_high = hb;
        as.fetch(s);
    };
    const auto commit_stage = [&]() {
        const int row = tid >> 1;
        s_codes[swizzle(row, f_c)] = f_codes;
        s_high[f_c * ROWS + row] = f_high;
        uint32_t sc, mn;
        decode::q5k_scale_min(f_sb32, f_header.x, f_header.y, f_header.z, f_header.w, sc, mn);
        const __half2 dm = __builtin_bit_cast(__half2, f_header.x);
        const float scale = __low2float(dm) * (float) sc, offset = __high2float(dm) * (float) mn;
        if constexpr (F16A)
            reinterpret_cast<float2*>(s_scale)[f_c * ROWS + row] = make_float2(scale, offset);
        else
            s_scale[f_c * ROWS + row] = __builtin_bit_cast(uint32_t, __floats2half2_rn(scale, -offset));
        as.commit(s_act);
    };
    v8f acc[BN / 16];
#pragma unroll
    for (int j = 0; j < BN / 16; ++j) acc[j] = v8f{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const auto compute_stage = [&]() {
        const int row = wave * 16 + sub_lane;
        const uint4 raw0 = s_codes[swizzle(row, 0)], raw1 = s_codes[swizzle(row, 1)];
#pragma unroll
        for (int kb = 0; kb < 2; ++kb) {
            [[maybe_unused]] __half2 scale2{}, bias2{};
            [[maybe_unused]] float2 sm{};
            if constexpr (F16A)
                sm = reinterpret_cast<const float2*>(s_scale)[kb * ROWS + row];
            else {
                const __half2 sb = __builtin_bit_cast(__half2, s_scale[kb * ROWS + row]);
                scale2 = __low2half2(sb); bias2 = __high2half2(sb);
            }
            const unsigned shift = 4U * (unsigned) kb;
            const uint32_t words[8] = {raw0.x, raw0.y, raw0.z, raw0.w, raw1.x, raw1.y, raw1.z, raw1.w};
            const uint32_t hb = s_high[kb * ROWS + row];
            __half2 hh[16];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                uint32_t nib = (words[i] >> shift) & 0x0F0F0F0FU;
                nib |= spread_high_bits((hb >> (4 * i)) & 0xFU);
                if constexpr (F16A) codes_to_halves_exact(nib, sm.x, sm.y, hh[2 * i], hh[2 * i + 1]);
                else codes_to_halves(nib, magic, scale2, bias2, hh[2 * i], hh[2 * i + 1]);
            }
            v16h a_lo, a_hi;
            __builtin_memcpy(&a_lo, &hh[0], 32);
            __builtin_memcpy(&a_hi, &hh[8], 32);
            mma_tiles<BN>(acc, a_lo, a_hi, s_act, kb, sub_lane, live_tiles);
        }
    };
    fetch_stage(0);
    for (int s = 0; s < D_NS; ++s) {
        commit_stage();
        __syncthreads();
        if (s + 1 < D_NS) fetch_stage(s + 1);
        compute_stage();
        __syncthreads();
    }
    down_epilogue<BN>(acc, lds, tid, live_tiles, nrows, row0, fb, dm);
#else
    (void) b; (void) geo; (void) ts; (void) tiles; (void) off; (void) h; (void) dm;
    __builtin_trap();
#endif
}

__device__ __forceinline__ uint32_t ld16u(const uint8_t* p) {
    uint16_t v;
    __builtin_memcpy(&v, p, 2);
    return v;
}
__device__ __forceinline__ uint32_t ld32u(const uint8_t* p) { return ld16u(p) | (ld16u(p + 2) << 16); }

// Q6_K down: 210-byte / 256-value blocks (ql[128], qh[64], scales[16] int8, fp16 d last); four 64-value stages
// per block.  Each kb thread loads its 32 ql bytes (two uint4) and half the half's qh (16 bytes); stages t and t+1
// share the ql/qh half and differ only in nibble/2-bit field selection, so they reload only on even t.  Each 32-value
// sub-block has two int8 scales (first and second 16 values) folded into half2 (d*sc, -32*d*sc) for the code
// conversion; q6k_down_* helpers are shared with the host decode test.
template <int BN, bool F16A>
__global__ void __launch_bounds__(THREADS) down_q6k_kernel(const Batch b, const NativeGeom geo, const int32_t* __restrict__ ts,
                                                           const int2* __restrict__ tiles, const int32_t* __restrict__ off,
                                                           const uint8_t* __restrict__ h, float* __restrict__ dm) {
#if STRATA_F16_DEVICE
    using AS = typename ActSel<F16A, BN>::type;
    constexpr int CODE_BYTES = ROWS * 4 * 16, QH_BYTES = ROWS * 2 * 16;
    // F16A: float2 (d*sc0, d*sc1) per (kb, row) - the same 2 x ROWS x 8 bytes as the old two half2 words
    constexpr int SCALE_BYTES = 2 * ROWS * 2 * 4;
    constexpr int STAGE_BYTES = CODE_BYTES + QH_BYTES + SCALE_BYTES + AS::BYTES;
    static_assert(D_EPI_BYTES <= STAGE_BYTES, "the epilogue fits the stage");
    __shared__ __attribute__((aligned(16))) uint8_t lds[STAGE_BYTES];
    __shared__ int srow[BN];
    auto* s_codes = reinterpret_cast<uint4*>(lds);
    auto* s_qh = reinterpret_cast<uint4*>(lds + CODE_BYTES);
    auto* s_scale = reinterpret_cast<uint32_t*>(lds + CODE_BYTES + QH_BYTES);
    auto* s_act = reinterpret_cast<uint4*>(lds + CODE_BYTES + QH_BYTES + SCALE_BYTES);

    const int tid = threadIdx.x, wave = tid >> 5, sub_lane = tid & 15;
    const int f_c = tid & 1;
    [[maybe_unused]] const __half2 magic = __floats2half2_rn(-1024.0f, -1024.0f);

    int fb, e, row0, nrows;
    if (!work_item<BN, D_NFB>(b, ts, tiles, off, blockIdx.x, fb, e, row0, nrows)) return;
    const int live_tiles = (nrows + 15) / 16;
    if (tid < BN) srow[tid] = tid < nrows ? row0 + tid : -1;   // H is indexed by the routed row
    __syncthreads();

    const uint8_t* f_ptr = b.blob[e - b.e0] + geo.down_off + (size_t) (fb * ROWS + (tid >> 1)) * geo.d_row;
    uint4 f_ql0 = make_uint4(0u, 0u, 0u, 0u), f_ql1 = make_uint4(0u, 0u, 0u, 0u), f_qh_chunk = make_uint4(0u, 0u, 0u, 0u);
    [[maybe_unused]] uint32_t f_sc[2] = {0u, 0u};
    [[maybe_unused]] float f_scf[2] = {0.0f, 0.0f};
    AS as;
    if constexpr (F16A) as.init(h, (size_t) kF16FF * 2, srow, tid);
    else as.init(h, H_LD, srow, tid);
    const auto fetch_stage = [&](int s) {
        const int blk = s / 4, t = s % 4;
        const uint8_t* bp = f_ptr + (size_t) blk * 210;
        if ((t & 1) == 0) {
            const uint8_t* qlp = bp + decode::q6k_down_ql_offset(t, f_c);
            f_ql0 = make_uint4(ld32u(qlp), ld32u(qlp + 4), ld32u(qlp + 8), ld32u(qlp + 12));
            f_ql1 = make_uint4(ld32u(qlp + 16), ld32u(qlp + 20), ld32u(qlp + 24), ld32u(qlp + 28));
            const uint8_t* qhp = bp + decode::q6k_down_qh_offset(t, f_c);
            f_qh_chunk = make_uint4(ld32u(qhp), ld32u(qhp + 4), ld32u(qhp + 8), ld32u(qhp + 12));
        }
        const float d = __half2float(__ushort_as_half((unsigned short) ld16u(bp + 208)));
        const int8_t sc0 = (int8_t) bp[192 + decode::q6k_down_scale_index(t, f_c, 0)];
        const int8_t sc1 = (int8_t) bp[192 + decode::q6k_down_scale_index(t, f_c, 1)];
        const float s0 = d * (float) sc0, s1 = d * (float) sc1;
        f_scf[0] = s0; f_scf[1] = s1;
        if constexpr (!F16A) {
            f_sc[0] = __builtin_bit_cast(uint32_t, __floats2half2_rn(s0, -32.0f * s0));
            f_sc[1] = __builtin_bit_cast(uint32_t, __floats2half2_rn(s1, -32.0f * s1));
        }
        as.fetch(s);
    };
    const auto commit_stage = [&]() {
        const int row = tid >> 1;
        s_codes[row * 4 + f_c * 2 + 0] = f_ql0;
        s_codes[row * 4 + f_c * 2 + 1] = f_ql1;
        s_qh[row * 2 + f_c] = f_qh_chunk;
        if constexpr (F16A)
            reinterpret_cast<float2*>(s_scale)[f_c * ROWS + row] = make_float2(f_scf[0], f_scf[1]);
        else {
            s_scale[(f_c * ROWS + row) * 2 + 0] = f_sc[0];
            s_scale[(f_c * ROWS + row) * 2 + 1] = f_sc[1];
        }
        as.commit(s_act);
    };
    v8f acc[BN / 16];
#pragma unroll
    for (int j = 0; j < BN / 16; ++j) acc[j] = v8f{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const auto compute_stage = [&](int s) {
        const int row = wave * 16 + sub_lane;
        const int t = s % 4;
        const uint4 qh0 = s_qh[row * 2 + 0], qh1 = s_qh[row * 2 + 1];
        const uint32_t qhw[8] = {qh0.x, qh0.y, qh0.z, qh0.w, qh1.x, qh1.y, qh1.z, qh1.w};
        const int nib_shift = decode::q6k_down_nibble_shift(t);
#pragma unroll
        for (int kb = 0; kb < 2; ++kb) {
            const uint4 r0 = s_codes[row * 4 + kb * 2 + 0], r1 = s_codes[row * 4 + kb * 2 + 1];
            const uint32_t qlw[8] = {r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w};
            [[maybe_unused]] __half2 scale0{}, bias0{}, scale1{}, bias1{};
            [[maybe_unused]] float2 dsc{};
            if constexpr (F16A)
                dsc = reinterpret_cast<const float2*>(s_scale)[kb * ROWS + row];
            else {
                const __half2 sb0 = __builtin_bit_cast(__half2, s_scale[(kb * ROWS + row) * 2 + 0]);
                const __half2 sb1 = __builtin_bit_cast(__half2, s_scale[(kb * ROWS + row) * 2 + 1]);
                scale0 = __low2half2(sb0); bias0 = __high2half2(sb0);
                scale1 = __low2half2(sb1); bias1 = __high2half2(sb1);
            }
            const int field_shift = decode::q6k_down_field_shift(t, kb);
            __half2 hh[16];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t nib = (qlw[i] >> nib_shift) & 0x0F0F0F0FU;
                const uint32_t high = ((qhw[i] >> field_shift) & 0x03030303U) << 4U;
                const uint32_t codes = nib | high;
                if constexpr (F16A)
                    codes_to_halves_q6k_exact(codes, i < 4 ? dsc.x : dsc.y, hh[2 * i], hh[2 * i + 1]);
                else
                    codes_to_halves(codes, magic, i < 4 ? scale0 : scale1, i < 4 ? bias0 : bias1, hh[2 * i], hh[2 * i + 1]);
            }
            v16h a_lo, a_hi;
            __builtin_memcpy(&a_lo, &hh[0], 32);
            __builtin_memcpy(&a_hi, &hh[8], 32);
            mma_tiles<BN>(acc, a_lo, a_hi, s_act, kb, sub_lane, live_tiles);
        }
    };
    fetch_stage(0);
    for (int s = 0; s < D_NS; ++s) {
        commit_stage();
        __syncthreads();
        if (s + 1 < D_NS) fetch_stage(s + 1);
        compute_stage(s);
        __syncthreads();
    }
    down_epilogue<BN>(acc, lds, tid, live_tiles, nrows, row0, fb, dm);
#else
    (void) b; (void) geo; (void) ts; (void) tiles; (void) off; (void) h; (void) dm;
    __builtin_trap();
#endif
}

}  // namespace

bool covers(int gu_type) { return gu_type == T_Q4_K || gu_type == T_Q5_K; }

bool covers_down(int d_type) {
    // Q5_1 is 32-value blocks (any n_ff % 32); Q5_K/Q6_K are 256-value blocks, so they are only valid when n_ff
    // is a multiple of 256 (q4_lite's 512; the flash_next geometry's 640 has no such layers).
    if (d_type == T_Q5_1) return true;
    return (d_type == T_Q5_K || d_type == T_Q6_K) && (kF16FF % 256 == 0);
}

void gate_up(const Batch& b, const NativeGeom& g, const int32_t* ts, const int2* tiles, const int32_t* off, int64_t n,
             int n_expert, int64_t work_bound, const uint8_t* act, const int32_t* src, uint8_t* out, cudaStream_t s,
             bool f16_act) {
    // one block per work item, the grid the batch's bound (gufo's launch: the hardware balances the blocks; the items
    // of a tile are consecutive, so they meet its activations in L2)
    const unsigned grid = (unsigned) std::max<int64_t>(1, work_bound * GU_NFB);
    const bool q5k = g.gu_type == T_Q5_K;
#define STRATA_KQ_GU(WT, BN)                                                                                         \
    do {                                                                                                             \
        if (f16_act) gate_up_kernel<WT, BN, true><<<grid, THREADS, 0, s>>>(b, g, ts, tiles, off, act, src, out);    \
        else gate_up_kernel<WT, BN, false><<<grid, THREADS, 0, s>>>(b, g, ts, tiles, off, act, src, out);           \
    } while (0)
    if (pick_bn(n, n_expert) == 2 * kTileRows) {
        if (q5k) STRATA_KQ_GU(T_Q5_K, 2 * kTileRows);
        else STRATA_KQ_GU(T_Q4_K, 2 * kTileRows);
    } else {
        if (q5k) STRATA_KQ_GU(T_Q5_K, kTileRows);
        else STRATA_KQ_GU(T_Q4_K, kTileRows);
    }
#undef STRATA_KQ_GU
}

void down(const Batch& b, const NativeGeom& g, const int32_t* ts, const int2* tiles, const int32_t* off, int64_t n, int n_expert,
          int64_t work_bound, const uint8_t* h, float* dm, cudaStream_t s, bool f16_act) {
    const unsigned grid = (unsigned) std::max<int64_t>(1, work_bound * D_NFB);
    const bool wide = pick_bn(n, n_expert) == 2 * kTileRows;
#define STRATA_KQ_DN(K, BN)                                                                        \
    do {                                                                                           \
        if (f16_act) K<BN, true><<<grid, THREADS, 0, s>>>(b, g, ts, tiles, off, h, dm);            \
        else K<BN, false><<<grid, THREADS, 0, s>>>(b, g, ts, tiles, off, h, dm);                   \
    } while (0)
    if (g.d_type == T_Q5_1) {
        if (wide) STRATA_KQ_DN(down_kernel, 2 * kTileRows);
        else STRATA_KQ_DN(down_kernel, kTileRows);
    } else if (g.d_type == T_Q5_K) {
        if (wide) STRATA_KQ_DN(down_q5k_kernel, 2 * kTileRows);
        else STRATA_KQ_DN(down_q5k_kernel, kTileRows);
    } else {
        if (wide) STRATA_KQ_DN(down_q6k_kernel, 2 * kTileRows);
        else STRATA_KQ_DN(down_q6k_kernel, kTileRows);
    }
#undef STRATA_KQ_DN
}

}  // namespace strata::prefill::fused::f16kq
