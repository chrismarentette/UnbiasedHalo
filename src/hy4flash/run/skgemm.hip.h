// skgemm.hip.h - HIP linear-algebra primitives for the Hy4-Flash runner on gfx1151 (wave32, RDNA 3.5)
//
// Phase 1 (correctness): straightforward wave-per-row kernels that dequantize S_K / Q8ROW weights on the fly.
//   Y[m][n] = sum_k W[n][k] * X[m][k]   (X: __half [M][K], Y: float [M][N], fp32 accumulation)
//   w = (q - H) * D * (u/255)  per 64-weight sub-group, H = 1.5/3.5/7.5/15.5/31.5 (S2..S6), 0 for S8 (q signed int8)
// Header-only (one translation unit per program).
#pragma once
#include "hy4_gpu.h"
#include "hy4_gguf_quants.h"
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace hy4 {

// Fmt values for S_K are the .strata code ids (0 = S1.25, 1 = S1.5, 2..6 = S2_K..S6_K, 8 = S8_K).
// GGUF formats use the 200+ range (see hy4_gguf_quants.h) to avoid colliding with .strata codes.
enum Fmt {
    FMT_S1_25 = 0, FMT_S1_5 = 1, FMT_S2 = 2, FMT_S3 = 3, FMT_S4 = 4, FMT_S5 = 5, FMT_S6 = 6, FMT_S8 = 8,
    FMT_Q8ROW = 100, FMT_F32 = 101,
    FMT_F16 = HY4_FMT_F16,
    FMT_Q4_0 = HY4_FMT_Q4_0,
    FMT_Q8_0 = HY4_FMT_Q8_0,
    FMT_BF16 = HY4_FMT_BF16,
    FMT_ROCMFP4_FAST = HY4_FMT_ROCMFP4_FAST,
    FMT_Q8_0_ROCMFPX = HY4_FMT_Q8_0_ROCMFPX,
};

// GGUF formats with a native Wave32 WMMA prefill path (LDS FP16 dequant -> wmma_f16).
inline bool is_gguf_wmma_fmt(int fmt) {
    return fmt == FMT_Q4_0 || fmt == FMT_Q8_0 || fmt == FMT_ROCMFP4_FAST || fmt == FMT_Q8_0_ROCMFPX;
}

constexpr int sk_sb_bytes(int f) {
    return f == FMT_S1_25 ? 48 : f == FMT_S1_5 ? 58 : f == FMT_S2 ? 70 : f == FMT_S3 ? 102 : f == FMT_S4 ? 134 : f == FMT_S5 ? 166 : f == FMT_S6 ? 198
         : f == FMT_S8 ? 262 : 0;
}
// bytes of a weight [N rows][K cols] in the .strata trunk/expert or GGUF wire format
constexpr size_t weight_bytes(int fmt, int N, int K) {
    return fmt == FMT_Q8ROW ? (size_t)N * 4 + (size_t)N * K
         : fmt == FMT_F32 ? (size_t)N * K * 4
         : fmt == FMT_F16 ? (size_t)N * K * 2
         : fmt == FMT_BF16 ? (size_t)N * K * 2
         : fmt == FMT_Q4_0 ? (size_t)N * (K / 32) * sizeof(block_q4_0_hy4)
         : fmt == FMT_Q8_0 ? (size_t)N * (K / 32) * sizeof(block_q8_0_hy4)
         : fmt == FMT_ROCMFP4_FAST ? (size_t)N * (K / 32) * sizeof(block_rocmfp4_fast_hy4)
         : fmt == FMT_Q8_0_ROCMFPX ? (size_t)N * (K / 32) * sizeof(block_rocmfp8_hy4)
         : (size_t)N * (K / 256) * sk_sb_bytes(fmt);
}

namespace skd {

__device__ __forceinline__ uint16_t ld16(const uint8_t* p) { return (uint16_t)p[0] | ((uint16_t)p[1] << 8); }
__device__ __forceinline__ float h2f_bits(uint16_t b) { return __half2float(__ushort_as_half(b)); }

template <int FMT> constexpr float sk_half() {
    return FMT == FMT_S2 ? 1.5f : FMT == FMT_S3 ? 3.5f : FMT == FMT_S4 ? 7.5f : FMT == FMT_S5 ? 15.5f : FMT == FMT_S6 ? 31.5f : 0.0f;
}

// quantized integer of weight i (0..255) of a super-block payload `pl` (blk + 6)
template <int FMT> __device__ __forceinline__ int sk_q(const uint8_t* pl, int i) {
    if (FMT == FMT_S2) return (pl[i >> 2] >> ((i & 3) * 2)) & 3;
    if (FMT == FMT_S3) return ((pl[i >> 2] >> ((i & 3) * 2)) & 3) | (((pl[64 + (i >> 3)] >> (i & 7)) & 1) << 2);
    if (FMT == FMT_S4) return (pl[i >> 1] >> ((i & 1) * 4)) & 15;
    if (FMT == FMT_S5) return ((pl[i >> 1] >> ((i & 1) * 4)) & 15) | (((pl[128 + (i >> 3)] >> (i & 7)) & 1) << 4);
    if (FMT == FMT_S6) return ((pl[i >> 1] >> ((i & 1) * 4)) & 15) | (((pl[128 + (i >> 2)] >> ((i & 3) * 2)) & 3) << 4);
    return (int)(int8_t)pl[i];  // S8
}

// ---- the two sub-2-bit codes (S1.25 = lattice codebook + fine nibbles, S1.5 = base-3 ternary), exact as in src/quant/sk_codecs.cpp
__constant__ int8_t kS125CB[32][4] = {
    {-1, -1, -1, -1}, {-1, -1, -1,  1}, {-1, -1,  1, -1}, {-1, -1,  1,  1},
    {-1,  1, -1, -1}, {-1,  1, -1,  1}, {-1,  1,  1, -1}, {-1,  1,  1,  1},
    { 1, -1, -1, -1}, { 1, -1, -1,  1}, { 1, -1,  1, -1}, { 1, -1,  1,  1},
    { 1,  1, -1, -1}, { 1,  1, -1,  1}, { 1,  1,  1, -1}, { 1,  1,  1,  1},
    { 2,  0,  0,  0}, {-2,  0,  0,  0}, { 0,  2,  0,  0}, { 0, -2,  0,  0},
    { 0,  0,  2,  0}, { 0,  0, -2,  0}, { 0,  0,  0,  2}, { 0,  0,  0, -2},
    { 0,  0,  0,  0}, { 2,  2,  0,  0}, {-2, -2,  0,  0}, { 0,  0,  2,  2},
    { 0,  0, -2, -2}, { 2, -2,  0,  0}, { 0,  0,  2, -2}, { 2,  0,  2,  0},
};
constexpr uint32_t s125_hb(int v) { return v == 1 ? 0x3C00u : v == -1 ? 0xBC00u : v == 2 ? 0x4000u : v == -2 ? 0xC000u : 0u; }
constexpr uint32_t s125_h2(int a, int b) { return s125_hb(a) | (s125_hb(b) << 16); }
#define HY4_CB(a, b, c, d) {s125_h2(a, b), s125_h2(c, d)}
// the same codebook as packed fp16 pairs: .x = (c0, c1), .y = (c2, c3)
__constant__ uint2 kS125H2[32] = {
    HY4_CB(-1, -1, -1, -1), HY4_CB(-1, -1, -1, 1), HY4_CB(-1, -1, 1, -1), HY4_CB(-1, -1, 1, 1),
    HY4_CB(-1, 1, -1, -1),  HY4_CB(-1, 1, -1, 1),  HY4_CB(-1, 1, 1, -1),  HY4_CB(-1, 1, 1, 1),
    HY4_CB(1, -1, -1, -1),  HY4_CB(1, -1, -1, 1),  HY4_CB(1, -1, 1, -1),  HY4_CB(1, -1, 1, 1),
    HY4_CB(1, 1, -1, -1),   HY4_CB(1, 1, -1, 1),   HY4_CB(1, 1, 1, -1),   HY4_CB(1, 1, 1, 1),
    HY4_CB(2, 0, 0, 0),     HY4_CB(-2, 0, 0, 0),   HY4_CB(0, 2, 0, 0),    HY4_CB(0, -2, 0, 0),
    HY4_CB(0, 0, 2, 0),     HY4_CB(0, 0, -2, 0),   HY4_CB(0, 0, 0, 2),    HY4_CB(0, 0, 0, -2),
    HY4_CB(0, 0, 0, 0),     HY4_CB(2, 2, 0, 0),    HY4_CB(-2, -2, 0, 0),  HY4_CB(0, 0, 2, 2),
    HY4_CB(0, 0, -2, -2),   HY4_CB(2, -2, 0, 0),   HY4_CB(0, 0, 2, -2),   HY4_CB(2, 0, 2, 0),
};
#undef HY4_CB

// LDS copy of kS125H2 (one per kernel). s125_lut_init() must be followed by a __syncthreads() before the first use.
__device__ __forceinline__ uint2* s125_lut() {
    __shared__ uint2 lut[32];
    return lut;
}
__device__ __forceinline__ void s125_lut_init() {
    if (threadIdx.x < 32) s125_lut()[threadIdx.x] = kS125H2[threadIdx.x];
}

// trit d (0..4) of a base-3 byte, minus 1 (bytes >= 243 decode to 0 like the CPU table)
__device__ __forceinline__ int s15_trit(uint32_t b, int d) {
    if (b >= 243u) return 0;
    const uint32_t m = d == 0 ? 65536u : d == 1 ? 21846u : d == 2 ? 7282u : d == 3 ? 2428u : 810u;
    const uint32_t x = (b * m) >> 16;  // floor(b / 3^d), exact for b < 243
    const uint32_t x3 = (x * 21846u) >> 16;
    return (int)(x - 3u * x3) - 1;
}

// S1.25: the 5-bit codebook index of weight group n (4 weights each, n = 0..63) of payload pl
__device__ __forceinline__ uint32_t s125_index(const uint8_t* pl, int n) {
    const int G = n >> 3, j = n & 7;
    const int bit = 5 * j;
    const uint8_t* p = pl + G * 5 + (bit >> 3);
    const uint32_t v = (uint32_t)p[0] | ((uint32_t)p[1] << 8);  // bit + 5 <= 40, so 2 bytes always cover the field
    return (v >> (bit & 7)) & 31u;
}
__device__ __forceinline__ float s125_fine(const uint8_t* pl, int g) {
    const uint32_t fb = pl[40 + (g >> 1)];
    return 0.5f + (float)((fb >> ((g & 1) * 4)) & 15u) / 15.0f;
}

// one weight of super-block `blk` at index i (0..255)
template <int FMT> __device__ __forceinline__ float sk_weight(const uint8_t* blk, int i) {
    const float D = h2f_bits(ld16(blk));
    const int g = i >> 6;
    if constexpr (FMT == FMT_S1_25) {
        const float eff = D * ((float)blk[2 + g] / 255.0f) * s125_fine(blk + 6, g);
        return (float)kS125CB[s125_index(blk + 6, i >> 2)][i & 3] * eff;
    } else if constexpr (FMT == FMT_S1_5) {
        const float eff = D * ((float)blk[2 + g] / 255.0f);
        return (float)s15_trit(blk[6 + i / 5], i % 5) * eff;
    } else {
        const float eff = D * ((float)blk[2 + g] / 255.0f);
        return ((float)sk_q<FMT>(blk + 6, i) - sk_half<FMT>()) * eff;
    }
}

// sub-group scale used by the fast kernels: D * u[g]/255 (and * fine_g for S1.25). The S2..S8 expression is unchanged from before.
template <int FMT> __device__ __forceinline__ float sk_eff(const uint8_t* blk, int g) {
    const float D = h2f_bits(ld16(blk));
    float eff = D * ((float)blk[2 + g] * (1.0f / 255.0f));
    if constexpr (FMT == FMT_S1_25) eff *= s125_fine(blk + 6, g);
    return eff;
}

// ---- Phase 1 GEMV/GEMM: one wave computes one output row for up to MT tokens per pass
template <int FMT, int MT>
__global__ void __launch_bounds__(256) k_linear_sk(const uint8_t* __restrict__ W, int N, int K, const __half* __restrict__ X,
                                                    float* __restrict__ Y, int M) {
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + wave;
    if (row >= N) return;
    constexpr int SB = sk_sb_bytes(FMT);
    const int nsb = K >> 8;
    const uint8_t* rp = W + (size_t)row * nsb * SB;
    for (int m0 = 0; m0 < M; m0 += MT) {
        float acc[MT];
#pragma unroll
        for (int i = 0; i < MT; ++i) acc[i] = 0.f;
        for (int unit = lane; unit < nsb * 32; unit += 32) {
            const int sbi = unit >> 5, u = unit & 31, g = u >> 3, j = (g << 6) + ((u & 7) << 3);
            const uint8_t* blk = rp + (size_t)sbi * SB;
            float w[8];
            if constexpr (FMT == FMT_S1_25 || FMT == FMT_S1_5) {
#pragma unroll
                for (int t = 0; t < 8; ++t) w[t] = sk_weight<FMT>(blk, j + t);
            } else {
                const float D = h2f_bits(ld16(blk));
                const float eff = D * ((float)blk[2 + g] / 255.0f);
#pragma unroll
                for (int t = 0; t < 8; ++t) w[t] = ((float)sk_q<FMT>(blk + 6, j + t) - sk_half<FMT>()) * eff;
            }
#pragma unroll
            for (int mm = 0; mm < MT; ++mm) {
                if (m0 + mm < M) {
                    const __half* xp = X + (size_t)(m0 + mm) * K + sbi * 256 + j;
                    float a = 0.f;
#pragma unroll
                    for (int t = 0; t < 8; ++t) a += w[t] * __half2float(xp[t]);
                    acc[mm] += a;
                }
            }
        }
#pragma unroll
        for (int mm = 0; mm < MT; ++mm) {
            float v = acc[mm];
#pragma unroll
            for (int off = 16; off >= 1; off >>= 1) v += __shfl_xor(v, off);
            if (lane == 0 && m0 + mm < M) Y[(size_t)(m0 + mm) * N + row] = v;
        }
    }
}

// Q8ROW: [N f32 scales][N*K int8]
template <int MT>
__global__ void __launch_bounds__(256) k_linear_q8row(const uint8_t* __restrict__ W, int N, int K, const __half* __restrict__ X,
                                                       float* __restrict__ Y, int M) {
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + wave;
    if (row >= N) return;
    const float scale = ((const float*)W)[row];
    const int8_t* q = (const int8_t*)(W + (size_t)N * 4) + (size_t)row * K;
    for (int m0 = 0; m0 < M; m0 += MT) {
        float acc[MT];
#pragma unroll
        for (int i = 0; i < MT; ++i) acc[i] = 0.f;
        for (int k = lane; k < K; k += 32) {
            const float w = (float)q[k];
#pragma unroll
            for (int mm = 0; mm < MT; ++mm)
                if (m0 + mm < M) acc[mm] += w * __half2float(X[(size_t)(m0 + mm) * K + k]);
        }
#pragma unroll
        for (int mm = 0; mm < MT; ++mm) {
            float v = acc[mm];
#pragma unroll
            for (int off = 16; off >= 1; off >>= 1) v += __shfl_xor(v, off);
            if (lane == 0 && m0 + mm < M) Y[(size_t)(m0 + mm) * N + row] = v * scale;
        }
    }
}

// F32 weights, F32 activations
template <int MT>
__global__ void __launch_bounds__(256) k_linear_f32(const float* __restrict__ W, int N, int K, const float* __restrict__ X,
                                                     float* __restrict__ Y, int M) {
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + wave;
    if (row >= N) return;
    const float* wp = W + (size_t)row * K;
    for (int m0 = 0; m0 < M; m0 += MT) {
        float acc[MT];
#pragma unroll
        for (int i = 0; i < MT; ++i) acc[i] = 0.f;
        for (int k = lane; k < K; k += 32) {
            const float w = wp[k];
#pragma unroll
            for (int mm = 0; mm < MT; ++mm)
                if (m0 + mm < M) acc[mm] += w * X[(size_t)(m0 + mm) * K + k];
        }
#pragma unroll
        for (int mm = 0; mm < MT; ++mm) {
            float v = acc[mm];
#pragma unroll
            for (int off = 16; off >= 1; off >>= 1) v += __shfl_xor(v, off);
            if (lane == 0 && m0 + mm < M) Y[(size_t)(m0 + mm) * N + row] = v;
        }
    }
}

template <int FMT>
__global__ void k_embed_sk(const uint8_t* __restrict__ W, int K, const int32_t* __restrict__ ids, float* __restrict__ out) {
    const int t = blockIdx.x;
    const int64_t id = ids[t];
    constexpr int SB = sk_sb_bytes(FMT);
    const uint8_t* rp = W + (size_t)id * (K >> 8) * SB;
    for (int k = threadIdx.x; k < K; k += blockDim.x) out[(size_t)t * K + k] = sk_weight<FMT>(rp + (size_t)(k >> 8) * SB, k & 255);
}

__global__ void k_embed_q8row(const uint8_t* __restrict__ W, int N, int K, const int32_t* __restrict__ ids, float* __restrict__ out) {
    const int t = blockIdx.x;
    const int64_t id = ids[t];
    const float scale = ((const float*)W)[id];
    const int8_t* q = (const int8_t*)(W + (size_t)N * 4) + (size_t)id * K;
    for (int k = threadIdx.x; k < K; k += blockDim.x) out[(size_t)t * K + k] = (float)q[k] * scale;
}

__device__ __forceinline__ void hy4_wave_barrier() {
#if HY4_CUDA
    __syncwarp();
#else
    __builtin_amdgcn_wave_barrier();
#endif
}

// ---- Vectorized 16B-aligned GGUF block streaming & exact packed-fp16 / fp32 decode helpers ----
// Handles odd block strides (ROCMFP4_FAST=17B, Q4_0=18B, Q8_0_ROCMFPX=33B, Q8_0=34B) with zero
// unaligned global/LDS accesses: each wave32 cooperatively loads aligned uint4 chunks into its
// private LDS slice wbuf[kRawU32], then extracts aligned uint32 words via byte_funnel.
// Every quant value in Q4_0 ([-8,7]), ROCMFP4_FAST ([-10,10]), and Q8_0/Q8_0_ROCMFPX ([-128,127])
// converts EXACTLY into IEEE-754 fp16 so h2_dot_f32 (v_dot2_f32_f16 on gfx1151) accumulates in
// exact fp32 with zero quantization loss.

constexpr int GGUF_RAW_U4_MAX_Q8_NB16 = 35;  // ceil((15 + 16*33)/16) = 34; ceil((15 + 16*34)/16) = 35
constexpr int GGUF_RAW_U4_MAX_Q4_NB16 = 19;  // ceil((15 + 16*18)/16) = 19 -> 304 B/wave (Q4_0 16 blks)
constexpr int GGUF_RAW_U32_MAX_Q4_NB16 = GGUF_RAW_U4_MAX_Q4_NB16 * 4;
constexpr int GGUF_RAW_U4_MAX_NB8 = 18;      // ceil((15 + 8*34)/16) = 18 -> 288 B/wave (Q8 8 blks)
constexpr int GGUF_RAW_U32_MAX_NB8 = GGUF_RAW_U4_MAX_NB8 * 4;

template <int FMT>
constexpr int gguf_tile_blocks() {
    return 16;  // BK = 512 for all 4 quant formats -> full Wave32 coalescing (34-35 u4 for Q8, 18-19 u4 for Q4)
}
template <int FMT>
constexpr int gguf_block_bytes_ct() {
    return (FMT == FMT_F16 || FMT == FMT_BF16) ? 2
         : (FMT == FMT_Q4_0) ? (int)sizeof(block_q4_0_hy4)
         : (FMT == FMT_Q8_0) ? (int)sizeof(block_q8_0_hy4)
         : (FMT == FMT_ROCMFP4_FAST) ? (int)sizeof(block_rocmfp4_fast_hy4)
         : (FMT == FMT_Q8_0_ROCMFPX) ? (int)sizeof(block_rocmfp8_hy4)
         : 4;
}
template <int FMT>
constexpr int gguf_raw_u4_cap() {
    return (15 + gguf_tile_blocks<FMT>() * gguf_block_bytes_ct<FMT>() + 15) >> 4;
}

__device__ __forceinline__ uint32_t gguf_ld_u8_u32(const uint32_t* base, uint32_t off) {
    return (base[off >> 2] >> ((off & 3u) * 8u)) & 0xFFu;
}
__device__ __forceinline__ uint32_t gguf_ld_u32_u32(const uint32_t* base, uint32_t off) {
    const uint32_t wi = off >> 2;
    const uint32_t sh = off & 3u;
    const uint32_t lo = base[wi];
    if (sh == 0u) return lo;
    return byte_funnel(base[wi + 1], lo, sh);
}
__device__ __forceinline__ void gguf_ld_u64_u32(const uint32_t* base, uint32_t off, uint32_t& out0, uint32_t& out1) {
    const uint32_t wi = off >> 2;
    const uint32_t sh = off & 3u;
    const uint32_t w0 = base[wi];
    const uint32_t w1 = base[wi + 1];
    if (sh == 0u) {
        out0 = w0;
        out1 = w1;
        return;
    }
    const uint32_t w2 = base[wi + 2];
    out0 = byte_funnel(w1, w0, sh);
    out1 = byte_funnel(w2, w1, sh);
}

// Branchless exact ROCmFP4 Codebook10 nibble -> biased uint8 in [6..26] (value + 16, exact for fp16 magic 1040.0f).
__device__ __forceinline__ uint32_t gguf_rocmfp4_nib_biased16(uint32_t q) {
    const uint32_t nib = q & 0x0Fu;
    const uint32_t mag3 = nib & 0x07u;
    const uint32_t mag = mag3 <= 4u ? mag3 : (2u * mag3 - 4u);
    return (nib & 0x08u) ? (16u - mag) : (16u + mag);
}

// Cooperatively loads `nbytes` starting at `p0` into 16B-aligned `wbuf_u32` (wave32 coalesced uint4 loads on GPU).
// Returns leading alignment offset `mis` in [0..15] so payload starts at byte `mis` inside `wbuf_u32`.
__device__ __forceinline__ uint32_t gguf_load_wave_u4(const uint8_t* p0, int nbytes, int lane, uint32_t* wbuf_u32) {
    const uint32_t mis = (uint32_t)((uintptr_t)p0 & 15u);
    const int n_u4 = ((int)mis + nbytes + 15) >> 4;
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
    const uint4* aligned = reinterpret_cast<const uint4*>(p0 - mis);
    uint4* dst = reinterpret_cast<uint4*>(wbuf_u32);
    for (int j = lane; j < n_u4; j += 32) dst[j] = aligned[j];
#else
    if (lane == 0) {
        uint8_t* b = reinterpret_cast<uint8_t*>(wbuf_u32);
        for (int i = 0; i < n_u4 * 16; ++i) b[i] = 0;
        for (int i = 0; i < nbytes; ++i) b[mis + i] = p0[i];
    }
#endif
    return mis;
}

// Unpack 8 exact weights (sub in 0..3 selects slice within 32-element block) as 4 packed half2 words + block scale `d`.
template <int FMT>
__device__ __forceinline__ void gguf_unpack_8_h2(const uint32_t* wbuf, uint32_t blk_off, int sub, uint32_t (&wp)[4], float& d) {
    if constexpr (FMT == FMT_Q8_0_ROCMFPX) {
        d = ue4m3_to_f32_rocmfpx((uint8_t)gguf_ld_u8_u32(wbuf, blk_off + 32u));
        uint32_t u0, u1;
        gguf_ld_u64_u32(wbuf, blk_off + (uint32_t)(sub * 8), u0, u1);
        const uint32_t x0 = u0 ^ 0x80808080u;
        const uint32_t x1 = u1 ^ 0x80808080u;
        const uint32_t mag = h2_splat(1152.0f);
        wp[0] = h2_sub(0x64006400u | (x0 & 0xFFu) | ((x0 & 0xFF00u) << 8), mag);
        wp[1] = h2_sub(0x64006400u | ((x0 >> 16) & 0xFFu) | ((x0 >> 8) & 0xFF0000u), mag);
        wp[2] = h2_sub(0x64006400u | (x1 & 0xFFu) | ((x1 & 0xFF00u) << 8), mag);
        wp[3] = h2_sub(0x64006400u | ((x1 >> 16) & 0xFFu) | ((x1 >> 8) & 0xFF0000u), mag);
    } else if constexpr (FMT == FMT_Q8_0) {
        d = fp16_to_f32_hy4((uint16_t)(gguf_ld_u32_u32(wbuf, blk_off) & 0xFFFFu));
        uint32_t u0, u1;
        gguf_ld_u64_u32(wbuf, blk_off + 2u + (uint32_t)(sub * 8), u0, u1);
        const uint32_t x0 = u0 ^ 0x80808080u;
        const uint32_t x1 = u1 ^ 0x80808080u;
        const uint32_t mag = h2_splat(1152.0f);
        wp[0] = h2_sub(0x64006400u | (x0 & 0xFFu) | ((x0 & 0xFF00u) << 8), mag);
        wp[1] = h2_sub(0x64006400u | ((x0 >> 16) & 0xFFu) | ((x0 >> 8) & 0xFF0000u), mag);
        wp[2] = h2_sub(0x64006400u | (x1 & 0xFFu) | ((x1 & 0xFF00u) << 8), mag);
        wp[3] = h2_sub(0x64006400u | ((x1 >> 16) & 0xFFu) | ((x1 >> 8) & 0xFF0000u), mag);
    } else if constexpr (FMT == FMT_Q4_0) {
        d = fp16_to_f32_hy4((uint16_t)(gguf_ld_u32_u32(wbuf, blk_off) & 0xFFFFu));
        uint32_t u0, u1;
        gguf_ld_u64_u32(wbuf, blk_off + 2u + (uint32_t)((sub & 1) * 8), u0, u1);
        if (sub >= 2) { u0 >>= 4; u1 >>= 4; }
        const uint32_t mag = h2_splat(1032.0f);
        wp[0] = h2_sub(0x64006400u | (u0 & 0x0Fu) | ((u0 & 0x0F00u) << 8), mag);
        wp[1] = h2_sub(0x64006400u | ((u0 >> 16) & 0x0Fu) | ((u0 >> 8) & 0x0F0000u), mag);
        wp[2] = h2_sub(0x64006400u | (u1 & 0x0Fu) | ((u1 & 0x0F00u) << 8), mag);
        wp[3] = h2_sub(0x64006400u | ((u1 >> 16) & 0x0Fu) | ((u1 >> 8) & 0x0F0000u), mag);
    } else if constexpr (FMT == FMT_ROCMFP4_FAST) {
        d = ue4m3_to_f32_rocmfpx((uint8_t)gguf_ld_u8_u32(wbuf, blk_off + 16u));
        uint32_t u0, u1;
        gguf_ld_u64_u32(wbuf, blk_off + (uint32_t)((sub & 1) * 8), u0, u1);
        if (sub >= 2) { u0 >>= 4; u1 >>= 4; }
        const uint32_t mag = h2_splat(1040.0f);
        wp[0] = h2_sub(0x64006400u | gguf_rocmfp4_nib_biased16(u0) | (gguf_rocmfp4_nib_biased16(u0 >> 8) << 16), mag);
        wp[1] = h2_sub(0x64006400u | gguf_rocmfp4_nib_biased16(u0 >> 16) | (gguf_rocmfp4_nib_biased16(u0 >> 24) << 16), mag);
        wp[2] = h2_sub(0x64006400u | gguf_rocmfp4_nib_biased16(u1) | (gguf_rocmfp4_nib_biased16(u1 >> 8) << 16), mag);
        wp[3] = h2_sub(0x64006400u | gguf_rocmfp4_nib_biased16(u1 >> 16) | (gguf_rocmfp4_nib_biased16(u1 >> 24) << 16), mag);
    } else {
        d = 0.0f;
        wp[0] = wp[1] = wp[2] = wp[3] = 0u;
    }
}

// Unpack 8 exact weights as fp32 + block scale `d` (used by down-projection where h_in is fp32).
template <int FMT>
__device__ __forceinline__ void gguf_unpack_8_f32(const uint32_t* wbuf, uint32_t blk_off, int sub, float (&wf)[8], float& d) {
    if constexpr (FMT == FMT_Q8_0_ROCMFPX) {
        d = ue4m3_to_f32_rocmfpx((uint8_t)gguf_ld_u8_u32(wbuf, blk_off + 32u));
        uint32_t u0, u1;
        gguf_ld_u64_u32(wbuf, blk_off + (uint32_t)(sub * 8), u0, u1);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            wf[i] = (float)(int8_t)((u0 >> (8 * i)) & 0xFFu);
            wf[4 + i] = (float)(int8_t)((u1 >> (8 * i)) & 0xFFu);
        }
    } else if constexpr (FMT == FMT_Q8_0) {
        d = fp16_to_f32_hy4((uint16_t)(gguf_ld_u32_u32(wbuf, blk_off) & 0xFFFFu));
        uint32_t u0, u1;
        gguf_ld_u64_u32(wbuf, blk_off + 2u + (uint32_t)(sub * 8), u0, u1);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            wf[i] = (float)(int8_t)((u0 >> (8 * i)) & 0xFFu);
            wf[4 + i] = (float)(int8_t)((u1 >> (8 * i)) & 0xFFu);
        }
    } else if constexpr (FMT == FMT_Q4_0) {
        d = fp16_to_f32_hy4((uint16_t)(gguf_ld_u32_u32(wbuf, blk_off) & 0xFFFFu));
        uint32_t u0, u1;
        gguf_ld_u64_u32(wbuf, blk_off + 2u + (uint32_t)((sub & 1) * 8), u0, u1);
        if (sub >= 2) { u0 >>= 4; u1 >>= 4; }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            wf[i] = (float)((int)((u0 >> (8 * i)) & 0x0Fu) - 8);
            wf[4 + i] = (float)((int)((u1 >> (8 * i)) & 0x0Fu) - 8);
        }
    } else if constexpr (FMT == FMT_ROCMFP4_FAST) {
        d = ue4m3_to_f32_rocmfpx((uint8_t)gguf_ld_u8_u32(wbuf, blk_off + 16u));
        uint32_t u0, u1;
        gguf_ld_u64_u32(wbuf, blk_off + (uint32_t)((sub & 1) * 8), u0, u1);
        if (sub >= 2) { u0 >>= 4; u1 >>= 4; }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            wf[i] = (float)rocmfp4_decode_nibble_hy4((uint8_t)((u0 >> (8 * i)) & 0x0Fu));
            wf[4 + i] = (float)rocmfp4_decode_nibble_hy4((uint8_t)((u1 >> (8 * i)) & 0x0Fu));
        }
    } else {
        d = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) wf[i] = 0.0f;
    }
}

__device__ __forceinline__ float gguf_dot8_h2(const uint32_t (&wp)[4], const uint4& xv) {
    float p = h2_dot_f32(wp[0], xv.x, 0.f);
    p = h2_dot_f32(wp[1], xv.y, p);
    p = h2_dot_f32(wp[2], xv.z, p);
    return h2_dot_f32(wp[3], xv.w, p);
}

// Fast wave32 coalesced GGUF linear kernel (F16, BF16, Q4_0, Q8_0, Q4_0_ROCMFP4_FAST=101, Q8_0_ROCMFPX=103).
// - Quantized 32-elem formats use 16B-aligned uint4 wave loads into per-wave LDS, exact fp16 weight unpack
//   with h2_dot_f32 (v_dot2_f32_f16 on gfx1151, fp32 accum), shared X tile in LDS across all 8 waves,
//   and multi-token register reuse (each weight block is read ONCE per MT tokens).
// - Guarded with `valid_row` (no early return before __syncthreads()) so tail blocks with N % 8 != 0 stay deadlock-free.
template <int FMT, int MT>
__global__ void __launch_bounds__(256) k_linear_gguf(const uint8_t* __restrict__ W, int N, int K, const __half* __restrict__ X,
                                                      float* __restrict__ Y, int M, float tensor_scale) {
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + wave;
    const bool valid_row = (row < N);
    constexpr bool kIsQuant32 = (FMT == FMT_Q4_0 || FMT == FMT_Q8_0 || FMT == FMT_ROCMFP4_FAST || FMT == FMT_Q8_0_ROCMFPX);
    if constexpr (kIsQuant32) {
        constexpr int kBlockBytes = gguf_block_bytes_ct<FMT>();
        constexpr int kTileBlocks = gguf_tile_blocks<FMT>();   // 16 for Q4 (BK=512), 8 for Q8 (BK=256)
        constexpr int kTileU4 = kTileBlocks * 4;               // 64 or 32 uint4s (8 halves each) per token
        constexpr int kRawU32 = gguf_raw_u4_cap<FMT>() * 4;
        const int nb = K >> 5;
        if ((K & 31) == 0 && nb > 0) {
            const uint8_t* rp = valid_row ? (W + (size_t)row * (size_t)nb * (size_t)kBlockBytes) : nullptr;
            __shared__ __attribute__((aligned(16))) uint4 xs[MT * kTileU4];
            __shared__ __attribute__((aligned(16))) uint32_t wraw[8][kRawU32];
            uint32_t* my_w = wraw[wave];
            const int ib_lane = lane >> 2;   // 0..7 (8 blocks processed per sub-pass)
            const int sub = lane & 3;        // 0..3 (8 weights per lane)
            const bool x_aligned = (((uintptr_t)X & 15u) == 0u) && ((K & 7) == 0);

            for (int m0 = 0; m0 < M; m0 += MT) {
                float acc[MT];
#pragma unroll
                for (int mm = 0; mm < MT; ++mm) acc[mm] = 0.f;
                const int mcnt = (M - m0) < MT ? (M - m0) : MT;

                for (int ib0 = 0; ib0 < nb; ib0 += kTileBlocks) {
                    const int nbc = (nb - ib0) < kTileBlocks ? (nb - ib0) : kTileBlocks;
                    const int k0 = ib0 << 5;
                    const int nu4_x = nbc << 2;  // 4 uint4 (32 halves) per block
                    // Cooperatively load X[m0..m0+mcnt-1][k0..k0+nbc*32-1] into LDS (shared by all 8 waves).
                    if (x_aligned) {
                        for (int i = threadIdx.x; i < mcnt * nu4_x; i += 256) {
                            const int mm = i / nu4_x;
                            const int c = i - mm * nu4_x;
                            xs[mm * kTileU4 + c] = *reinterpret_cast<const uint4*>(X + (size_t)(m0 + mm) * K + k0 + c * 8);
                        }
                    } else {
                        for (int i = threadIdx.x; i < mcnt * nu4_x; i += 256) {
                            const int mm = i / nu4_x;
                            const int c = i - mm * nu4_x;
                            const __half* xp = X + (size_t)(m0 + mm) * K + k0 + c * 8;
                            uint16_t h[8];
#pragma unroll
                            for (int j = 0; j < 8; ++j) h[j] = __half_as_ushort(xp[j]);
                            xs[mm * kTileU4 + c] = make_uint4(
                                (uint32_t)h[0] | ((uint32_t)h[1] << 16),
                                (uint32_t)h[2] | ((uint32_t)h[3] << 16),
                                (uint32_t)h[4] | ((uint32_t)h[5] << 16),
                                (uint32_t)h[6] | ((uint32_t)h[7] << 16));
                        }
                    }
                    // Each valid wave issues a single coalesced 16B-aligned uint4 load for this tile's weight blocks.
                    uint32_t mis = 0u;
                    if (valid_row) {
                        mis = gguf_load_wave_u4(rp + (size_t)ib0 * (size_t)kBlockBytes, nbc * kBlockBytes, lane, my_w);
                    }
                    __syncthreads();

                    if (valid_row) {
                        constexpr int kPasses = kTileBlocks / 8;  // 2 for Q4 (16 blks), 1 for Q8 (8 blks)
#pragma unroll
                        for (int ps = 0; ps < kPasses; ++ps) {
                            const int ib_local = ps * 8 + ib_lane;
                            if (ib_local < nbc) {
                                uint32_t wp[4];
                                float d = 0.f;
                                gguf_unpack_8_h2<FMT>(my_w, mis + (uint32_t)(ib_local * kBlockBytes), sub, wp, d);
                                const int x_col = ib_local * 4 + sub;
                                if (mcnt == MT) {
#pragma unroll
                                    for (int mm = 0; mm < MT; ++mm) {
                                        acc[mm] += d * gguf_dot8_h2(wp, xs[mm * kTileU4 + x_col]);
                                    }
                                } else {
                                    for (int mm = 0; mm < mcnt; ++mm) {
                                        acc[mm] += d * gguf_dot8_h2(wp, xs[mm * kTileU4 + x_col]);
                                    }
                                }
                            }
                        }
                    }
                    __syncthreads();
                }

                if (valid_row) {
#pragma unroll
                    for (int mm = 0; mm < MT; ++mm) {
                        float v = acc[mm];
#pragma unroll
                        for (int off = 16; off >= 1; off >>= 1) v += __shfl_xor(v, off);
                        if (lane == 0 && mm < mcnt) Y[(size_t)(m0 + mm) * N + row] = v * tensor_scale;
                    }
                }
            }
            return;
        }
    }

    // F16 / BF16 / F32 (or non-32-multiple K fallback)
    if (!valid_row) return;
    constexpr int kBlockElems = (FMT == FMT_F16 || FMT == FMT_BF16 || FMT == FMT_F32) ? 1 : 32;
    constexpr size_t kBlockBytes = (size_t)gguf_block_bytes_ct<FMT>();
    const uint8_t* rp = W + (size_t)row * ((size_t)K / (size_t)kBlockElems) * kBlockBytes;
    for (int m0 = 0; m0 < M; m0 += MT) {
        float acc[MT];
#pragma unroll
        for (int i = 0; i < MT; ++i) acc[i] = 0.f;
        for (int k = lane; k < K; k += 32) {
            const float w = gguf_decode_weight_elem(FMT, rp, k, 1.0f);
#pragma unroll
            for (int mm = 0; mm < MT; ++mm) {
                if (m0 + mm < M) acc[mm] += w * __half2float(X[(size_t)(m0 + mm) * K + k]);
            }
        }
#pragma unroll
        for (int mm = 0; mm < MT; ++mm) {
            float v = acc[mm];
#pragma unroll
            for (int off = 16; off >= 1; off >>= 1) v += __shfl_xor(v, off);
            if (lane == 0 && m0 + mm < M) Y[(size_t)(m0 + mm) * N + row] = v * tensor_scale;
        }
    }
}

// Fast M=1..8 direct-register GGUF Q8_0 / Q8_0_ROCMFPX GEMV (zero LDS, zero __syncthreads(), exact h2_dot_f32).
// Preserves the exact ib_lane/sub block order and shfl_xor(16..1) reduction order of k_linear_gguf for 0-ULP parity.
template <int FMT, int NWAVES, int MT>
__global__ void __launch_bounds__(NWAVES * 32)
k_linear_gguf_mt_q8(const uint8_t* __restrict__ W, int N, int K, const __half* __restrict__ X,
                    float* __restrict__ Y, int M, float tensor_scale) {
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * NWAVES + wave;
    if (row >= N) return;
    constexpr uint32_t kBB = (FMT == FMT_Q8_0_ROCMFPX) ? 33u : 34u;
    constexpr uint32_t kQOff = (FMT == FMT_Q8_0_ROCMFPX) ? 0u : 2u;
    const int nb = K >> 5;
    const uint8_t* rp = W + (size_t)row * (size_t)nb * kBB;
    const uint32_t mis = (uint32_t)((uintptr_t)rp & 3u);
    const uint32_t* rp32 = reinterpret_cast<const uint32_t*>(rp - mis);
    const int ib_lane = lane >> 2;
    const int sub = lane & 3;
    const bool x_aligned = (((uintptr_t)X & 15u) == 0u) && ((K & 7) == 0);
    const uint32_t mag = h2_splat(1152.0f);
    float acc[MT];
#pragma unroll
    for (int mm = 0; mm < MT; ++mm) acc[mm] = 0.0f;
    for (int ib = ib_lane; ib < nb; ib += 8) {
        const uint32_t blk_off = mis + (uint32_t)ib * kBB;
        const uint32_t off = blk_off + kQOff + (uint32_t)(sub * 8);
        const uint32_t wi = off >> 2, sh = off & 3u;
        const uint32_t w0 = rp32[wi], w1 = rp32[wi + 1];
        uint32_t u0, u1;
        if (sh == 0u) {
            u0 = w0;
            u1 = w1;
        } else {
            const uint32_t w2 = rp32[wi + 2];
            u0 = byte_funnel(w1, w0, sh);
            u1 = byte_funnel(w2, w1, sh);
        }
        float d = 0.0f;
        if constexpr (FMT == FMT_Q8_0_ROCMFPX) {
            const uint32_t soff = blk_off + 32u;
            d = ue4m3_to_f32_rocmfpx((uint8_t)((rp32[soff >> 2] >> ((soff & 3u) * 8u)) & 0xFFu));
        } else {
            const uint32_t swi = blk_off >> 2, ssh = blk_off & 3u;
            uint32_t sw = rp32[swi];
            if (ssh != 0u) sw = byte_funnel(rp32[swi + 1], sw, ssh);
            d = fp16_to_f32_hy4((uint16_t)(sw & 0xFFFFu));
        }
        const uint32_t x0 = u0 ^ 0x80808080u;
        const uint32_t x1 = u1 ^ 0x80808080u;
        uint32_t wp[4];
        wp[0] = h2_sub(0x64006400u | (x0 & 0xFFu) | ((x0 & 0xFF00u) << 8), mag);
        wp[1] = h2_sub(0x64006400u | ((x0 >> 16) & 0xFFu) | ((x0 >> 8) & 0xFF0000u), mag);
        wp[2] = h2_sub(0x64006400u | (x1 & 0xFFu) | ((x1 & 0xFF00u) << 8), mag);
        wp[3] = h2_sub(0x64006400u | ((x1 >> 16) & 0xFFu) | ((x1 >> 8) & 0xFF0000u), mag);
        const int xoff = ib * 32 + sub * 8;
        if (M == MT) {
#pragma unroll
            for (int mm = 0; mm < MT; ++mm) {
                const __half* xp = X + (size_t)mm * K + xoff;
                uint4 xv;
                if (x_aligned) {
                    xv = *reinterpret_cast<const uint4*>(xp);
                } else {
                    uint16_t h[8];
#pragma unroll
                    for (int j = 0; j < 8; ++j) h[j] = __half_as_ushort(xp[j]);
                    xv = make_uint4((uint32_t)h[0] | ((uint32_t)h[1] << 16), (uint32_t)h[2] | ((uint32_t)h[3] << 16),
                                    (uint32_t)h[4] | ((uint32_t)h[5] << 16), (uint32_t)h[6] | ((uint32_t)h[7] << 16));
                }
                acc[mm] += d * gguf_dot8_h2(wp, xv);
            }
        } else {
            for (int mm = 0; mm < M; ++mm) {
                const __half* xp = X + (size_t)mm * K + xoff;
                uint4 xv;
                if (x_aligned) {
                    xv = *reinterpret_cast<const uint4*>(xp);
                } else {
                    uint16_t h[8];
#pragma unroll
                    for (int j = 0; j < 8; ++j) h[j] = __half_as_ushort(xp[j]);
                    xv = make_uint4((uint32_t)h[0] | ((uint32_t)h[1] << 16), (uint32_t)h[2] | ((uint32_t)h[3] << 16),
                                    (uint32_t)h[4] | ((uint32_t)h[5] << 16), (uint32_t)h[6] | ((uint32_t)h[7] << 16));
                }
                acc[mm] += d * gguf_dot8_h2(wp, xv);
            }
        }
    }
#pragma unroll
    for (int mm = 0; mm < MT; ++mm) {
        float v = acc[mm];
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) v += __shfl_xor(v, off);
        if (lane == 0 && mm < M) Y[(size_t)mm * N + row] = v * tensor_scale;
    }
}

// Fast M=1..8 double-buffered wave32-coalesced GGUF Q8_0 / Q8_0_ROCMFPX GEMV/GEMM.
// - ZERO cross-wave __syncthreads(): every wave runs independently using wave-private LDS + hy4_wave_barrier().
// - 100% coalesced 128-bit uint4 global loads (max 2 uint4s/lane per 16-block tile) with register prefetch
//   overlapping tile ib0+16's DRAM latency behind tile ib0's h2_sub + h2_dot_f32 ALU.
// - Preserves the exact ib_lane/sub block order, h2_dot_f32 order, and shfl_xor(16..1) reduction order
//   of k_linear_gguf for strict 0-ULP parity across M=1 and M=2..8.
template <int FMT, int NWAVES, int MT>
__global__ void __launch_bounds__(NWAVES * 32)
k_linear_gguf_u4_q8(const uint8_t* __restrict__ W, int N, int K, const __half* __restrict__ X,
                    float* __restrict__ Y, int M, float tensor_scale) {
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * NWAVES + wave;
    if (row >= N) return;
    constexpr int kBB = (FMT == FMT_Q8_0_ROCMFPX) ? (int)sizeof(block_rocmfp8_hy4) : (int)sizeof(block_q8_0_hy4);
    constexpr int kTB = 16;
    constexpr int kRawU4 = (15 + kTB * kBB + 15) >> 4;  // 34 (ROCMFPX) or 35 (Q8_0), <= 64 -> <= 2 uint4/lane
    constexpr int kRawU32 = kRawU4 * 4;
    static_assert(kRawU4 <= 64, "k_linear_gguf_u4_q8 assumes <= 2 uint4 per lane");
    const int nb = K >> 5;
    const uint8_t* rp = W + (size_t)row * (size_t)nb * (size_t)kBB;
    const int ib_lane = lane >> 2;
    const int sub = lane & 3;
    const bool x_aligned = (((uintptr_t)X & 15u) == 0u) && ((K & 7) == 0);

    __shared__ __attribute__((aligned(16))) uint32_t wraw[NWAVES][2][kRawU32];

    auto calc_tile_span = [&](int ib0, const uint4*& aligned, int& n_u4, uint32_t& mis) {
        const int nbc = (nb - ib0) < kTB ? (nb - ib0) : kTB;
        const uint8_t* p0 = rp + (size_t)ib0 * (size_t)kBB;
        mis = (uint32_t)((uintptr_t)p0 & 15u);
        n_u4 = ((int)mis + nbc * kBB + 15) >> 4;
        aligned = reinterpret_cast<const uint4*>(p0 - mis);
        return nbc;
    };

    float acc[MT];
#pragma unroll
    for (int mm = 0; mm < MT; ++mm) acc[mm] = 0.0f;

    int buf = 0;
    const uint4* cur_al = nullptr;
    int cur_nu4 = 0;
    uint32_t cur_mis = 0u;
    int cur_nbc = calc_tile_span(0, cur_al, cur_nu4, cur_mis);
    {
        uint4* dst = reinterpret_cast<uint4*>(wraw[wave][0]);
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
        if (lane < cur_nu4) dst[lane] = cur_al[lane];
        if (lane + 32 < cur_nu4) dst[lane + 32] = cur_al[lane + 32];
#else
        if (lane == 0) {
            for (int j = 0; j < cur_nu4; ++j) dst[j] = cur_al[j];
        }
#endif
    }

    for (int ib0 = 0; ib0 < nb; ib0 += kTB) {
        const int next_ib0 = ib0 + kTB;
        const bool has_next = (next_ib0 < nb);
        const uint4* nxt_al = nullptr;
        int nxt_nu4 = 0;
        uint32_t nxt_mis = 0u;
        int nxt_nbc = 0;
        uint4 nr0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 nr1 = make_uint4(0u, 0u, 0u, 0u);
        if (has_next) {
            nxt_nbc = calc_tile_span(next_ib0, nxt_al, nxt_nu4, nxt_mis);
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
            if (lane < nxt_nu4) nr0 = nxt_al[lane];
            if (lane + 32 < nxt_nu4) nr1 = nxt_al[lane + 32];
#endif
        }

        hy4_wave_barrier();
        const uint32_t* my_w = wraw[wave][buf];

#pragma unroll
        for (int ps = 0; ps < 2; ++ps) {
            const int ib_local = ps * 8 + ib_lane;
            if (ib_local < cur_nbc) {
                uint32_t wp[4];
                float d = 0.0f;
                gguf_unpack_8_h2<FMT>(my_w, cur_mis + (uint32_t)(ib_local * kBB), sub, wp, d);
                const int xoff = (ib0 + ib_local) * 32 + sub * 8;
                if constexpr (MT == 1) {
                    const __half* xp = X + xoff;
                    uint4 xv;
                    if (x_aligned) {
                        xv = *reinterpret_cast<const uint4*>(xp);
                    } else {
                        uint16_t h[8];
#pragma unroll
                        for (int j = 0; j < 8; ++j) h[j] = __half_as_ushort(xp[j]);
                        xv = make_uint4((uint32_t)h[0] | ((uint32_t)h[1] << 16), (uint32_t)h[2] | ((uint32_t)h[3] << 16),
                                        (uint32_t)h[4] | ((uint32_t)h[5] << 16), (uint32_t)h[6] | ((uint32_t)h[7] << 16));
                    }
                    acc[0] += d * gguf_dot8_h2(wp, xv);
                } else if (M == MT) {
#pragma unroll
                    for (int mm = 0; mm < MT; ++mm) {
                        const __half* xp = X + (size_t)mm * K + xoff;
                        uint4 xv;
                        if (x_aligned) {
                            xv = *reinterpret_cast<const uint4*>(xp);
                        } else {
                            uint16_t h[8];
#pragma unroll
                            for (int j = 0; j < 8; ++j) h[j] = __half_as_ushort(xp[j]);
                            xv = make_uint4((uint32_t)h[0] | ((uint32_t)h[1] << 16), (uint32_t)h[2] | ((uint32_t)h[3] << 16),
                                            (uint32_t)h[4] | ((uint32_t)h[5] << 16), (uint32_t)h[6] | ((uint32_t)h[7] << 16));
                        }
                        acc[mm] += d * gguf_dot8_h2(wp, xv);
                    }
                } else {
                    for (int mm = 0; mm < M; ++mm) {
                        const __half* xp = X + (size_t)mm * K + xoff;
                        uint4 xv;
                        if (x_aligned) {
                            xv = *reinterpret_cast<const uint4*>(xp);
                        } else {
                            uint16_t h[8];
#pragma unroll
                            for (int j = 0; j < 8; ++j) h[j] = __half_as_ushort(xp[j]);
                            xv = make_uint4((uint32_t)h[0] | ((uint32_t)h[1] << 16), (uint32_t)h[2] | ((uint32_t)h[3] << 16),
                                            (uint32_t)h[4] | ((uint32_t)h[5] << 16), (uint32_t)h[6] | ((uint32_t)h[7] << 16));
                        }
                        acc[mm] += d * gguf_dot8_h2(wp, xv);
                    }
                }
            }
        }

        if (has_next) {
            const int nbuf = buf ^ 1;
            uint4* dst = reinterpret_cast<uint4*>(wraw[wave][nbuf]);
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
            if (lane < nxt_nu4) dst[lane] = nr0;
            if (lane + 32 < nxt_nu4) dst[lane + 32] = nr1;
#else
            if (lane == 0) {
                for (int j = 0; j < nxt_nu4; ++j) dst[j] = nxt_al[j];
            }
#endif
            buf = nbuf;
            cur_mis = nxt_mis;
            cur_nbc = nxt_nbc;
        }
    }

#pragma unroll
    for (int mm = 0; mm < MT; ++mm) {
        float v = acc[mm];
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) v += __shfl_xor(v, off);
        if (lane == 0 && mm < M) Y[(size_t)mm * N + row] = v * tensor_scale;
    }
}

template <int FMT>
__global__ void k_embed_gguf(const uint8_t* __restrict__ W, int K, const int32_t* __restrict__ ids, float* __restrict__ out, float tensor_scale) {
    const int t = blockIdx.x;
    const int64_t id = ids[t];
    constexpr int kBlockElems = (FMT == FMT_F16 || FMT == FMT_BF16 || FMT == FMT_F32) ? 1 : 32;
    constexpr size_t kBlockBytes = (FMT == FMT_F16 || FMT == FMT_BF16) ? 2u
                                 : (FMT == FMT_Q4_0) ? sizeof(block_q4_0_hy4)
                                 : (FMT == FMT_Q8_0) ? sizeof(block_q8_0_hy4)
                                 : (FMT == FMT_ROCMFP4_FAST) ? sizeof(block_rocmfp4_fast_hy4)
                                 : (FMT == FMT_Q8_0_ROCMFPX) ? sizeof(block_rocmfp8_hy4)
                                 : 4u;
    const uint8_t* rp = W + (size_t)id * ((size_t)K / (size_t)kBlockElems) * kBlockBytes;
    if constexpr (kBlockElems == 32) {
        const int nb = K >> 5;
        for (int ib = threadIdx.x; ib < nb; ib += blockDim.x) {
            float w[32];
            gguf_dequant_block32(FMT, rp + (size_t)ib * kBlockBytes, w);
            float* dst = out + (size_t)t * K + (ib << 5);
#pragma unroll
            for (int j = 0; j < 32; ++j) dst[j] = w[j] * tensor_scale;
        }
    } else {
        for (int k = threadIdx.x; k < K; k += blockDim.x) {
            out[(size_t)t * K + k] = gguf_decode_weight_elem(FMT, rp, k, tensor_scale);
        }
    }
}

}  // namespace skd

#define HY4_LAUNCH_SK(F)                                                                                                    \
    case F: hipLaunchKernelGGL((skd::k_linear_sk<F, 8>), grid, block, 0, s, (const uint8_t*)W, N, K, X, Y, M); break

#define HY4_LAUNCH_GGUF_MT(F, MT)                                                                                           \
    hipLaunchKernelGGL((skd::k_linear_gguf<F, MT>), grid, block, 0, s, (const uint8_t*)W, N, K, X, Y, M, tensor_scale)

#define HY4_LAUNCH_GGUF(F)                                                                                                  \
    case F:                                                                                                                 \
        if (M <= 1) HY4_LAUNCH_GGUF_MT(F, 1);                                                                               \
        else if (M <= 2) HY4_LAUNCH_GGUF_MT(F, 2);                                                                          \
        else if (M <= 4) HY4_LAUNCH_GGUF_MT(F, 4);                                                                          \
        else if (M <= 6) HY4_LAUNCH_GGUF_MT(F, 6);                                                                          \
        else if (M <= 8) HY4_LAUNCH_GGUF_MT(F, 8);                                                                          \
        else HY4_LAUNCH_GGUF_MT(F, 16);                                                                                     \
        break

#define HY4_LAUNCH_GGUF_Q8_U4(F, MT)                                                                                        \
    hipLaunchKernelGGL((skd::k_linear_gguf_u4_q8<F, 4, MT>), dim3((N + 3) / 4), dim3(128), 0, s, (const uint8_t*)W, N, K, X, Y, M, tensor_scale)

// Y[m][n] = sum_k W[n][k] * X[m][k]. W: device pointer to the raw .strata or GGUF bytes of the [N,K] weight.
// reference (phase 1) kernels; the production dispatcher linear_h() is in skhy4.hip.h
inline void linear_h_ref(hipStream_t s, int fmt, const void* W, int N, int K, const __half* X, float* Y, int M, float tensor_scale = 1.0f) {
    dim3 grid((N + 7) / 8), block(256);
    switch (fmt) {
        HY4_LAUNCH_SK(FMT_S1_25);
        HY4_LAUNCH_SK(FMT_S1_5);
        HY4_LAUNCH_SK(FMT_S2);
        HY4_LAUNCH_SK(FMT_S3);
        HY4_LAUNCH_SK(FMT_S4);
        HY4_LAUNCH_SK(FMT_S5);
        HY4_LAUNCH_SK(FMT_S6);
        HY4_LAUNCH_SK(FMT_S8);
        HY4_LAUNCH_GGUF(FMT_F16);
        HY4_LAUNCH_GGUF(FMT_BF16);
        HY4_LAUNCH_GGUF(FMT_Q4_0);
        case FMT_Q8_0:
            if ((K & 31) == 0 && K > 0 && M <= 8) {
                if (M <= 1) HY4_LAUNCH_GGUF_Q8_U4(FMT_Q8_0, 1);
                else if (M <= 2) HY4_LAUNCH_GGUF_Q8_U4(FMT_Q8_0, 2);
                else if (M <= 4) HY4_LAUNCH_GGUF_Q8_U4(FMT_Q8_0, 4);
                else if (M <= 6) HY4_LAUNCH_GGUF_Q8_U4(FMT_Q8_0, 6);
                else HY4_LAUNCH_GGUF_Q8_U4(FMT_Q8_0, 8);
            } else if (M <= 1) HY4_LAUNCH_GGUF_MT(FMT_Q8_0, 1);
            else if (M <= 2) HY4_LAUNCH_GGUF_MT(FMT_Q8_0, 2);
            else if (M <= 4) HY4_LAUNCH_GGUF_MT(FMT_Q8_0, 4);
            else if (M <= 6) HY4_LAUNCH_GGUF_MT(FMT_Q8_0, 6);
            else if (M <= 8) HY4_LAUNCH_GGUF_MT(FMT_Q8_0, 8);
            else HY4_LAUNCH_GGUF_MT(FMT_Q8_0, 16);
            break;
        HY4_LAUNCH_GGUF(FMT_ROCMFP4_FAST);
        case FMT_Q8_0_ROCMFPX:
            if ((K & 31) == 0 && K > 0 && M <= 8) {
                if (M <= 1) HY4_LAUNCH_GGUF_Q8_U4(FMT_Q8_0_ROCMFPX, 1);
                else if (M <= 2) HY4_LAUNCH_GGUF_Q8_U4(FMT_Q8_0_ROCMFPX, 2);
                else if (M <= 4) HY4_LAUNCH_GGUF_Q8_U4(FMT_Q8_0_ROCMFPX, 4);
                else if (M <= 6) HY4_LAUNCH_GGUF_Q8_U4(FMT_Q8_0_ROCMFPX, 6);
                else HY4_LAUNCH_GGUF_Q8_U4(FMT_Q8_0_ROCMFPX, 8);
            } else if (M <= 1) HY4_LAUNCH_GGUF_MT(FMT_Q8_0_ROCMFPX, 1);
            else if (M <= 2) HY4_LAUNCH_GGUF_MT(FMT_Q8_0_ROCMFPX, 2);
            else if (M <= 4) HY4_LAUNCH_GGUF_MT(FMT_Q8_0_ROCMFPX, 4);
            else if (M <= 6) HY4_LAUNCH_GGUF_MT(FMT_Q8_0_ROCMFPX, 6);
            else if (M <= 8) HY4_LAUNCH_GGUF_MT(FMT_Q8_0_ROCMFPX, 8);
            else HY4_LAUNCH_GGUF_MT(FMT_Q8_0_ROCMFPX, 16);
            break;
        case FMT_Q8ROW: hipLaunchKernelGGL((skd::k_linear_q8row<8>), grid, block, 0, s, (const uint8_t*)W, N, K, X, Y, M); break;
        default: fprintf(stderr, "linear_h: unsupported fmt %d\n", fmt); abort();
    }
}

// F32 weights with fp32 activations: Y[m][n] = sum_k Wf[n][k] * X[m][k]
inline void linear_f32(hipStream_t s, const float* W, int N, int K, const float* X, float* Y, int M) {
    dim3 grid((N + 7) / 8), block(256);
    hipLaunchKernelGGL((skd::k_linear_f32<8>), grid, block, 0, s, W, N, K, X, Y, M);
}

// Row gather + dequant: out[t][:] = fp32 row ids[t] of W [N,K]
inline void embed_rows(hipStream_t s, int fmt, const void* W, int N, int K, const int32_t* ids, float* out, int T, float tensor_scale = 1.0f) {
    dim3 grid(T), block(256);
    const uint8_t* w = (const uint8_t*)W;
    switch (fmt) {
        case FMT_S1_25: hipLaunchKernelGGL((skd::k_embed_sk<FMT_S1_25>), grid, block, 0, s, w, K, ids, out); break;
        case FMT_S1_5: hipLaunchKernelGGL((skd::k_embed_sk<FMT_S1_5>), grid, block, 0, s, w, K, ids, out); break;
        case FMT_S2: hipLaunchKernelGGL((skd::k_embed_sk<FMT_S2>), grid, block, 0, s, w, K, ids, out); break;
        case FMT_S3: hipLaunchKernelGGL((skd::k_embed_sk<FMT_S3>), grid, block, 0, s, w, K, ids, out); break;
        case FMT_S4: hipLaunchKernelGGL((skd::k_embed_sk<FMT_S4>), grid, block, 0, s, w, K, ids, out); break;
        case FMT_S5: hipLaunchKernelGGL((skd::k_embed_sk<FMT_S5>), grid, block, 0, s, w, K, ids, out); break;
        case FMT_S6: hipLaunchKernelGGL((skd::k_embed_sk<FMT_S6>), grid, block, 0, s, w, K, ids, out); break;
        case FMT_S8: hipLaunchKernelGGL((skd::k_embed_sk<FMT_S8>), grid, block, 0, s, w, K, ids, out); break;
        case FMT_F16: hipLaunchKernelGGL((skd::k_embed_gguf<FMT_F16>), grid, block, 0, s, w, K, ids, out, tensor_scale); break;
        case FMT_BF16: hipLaunchKernelGGL((skd::k_embed_gguf<FMT_BF16>), grid, block, 0, s, w, K, ids, out, tensor_scale); break;
        case FMT_Q4_0: hipLaunchKernelGGL((skd::k_embed_gguf<FMT_Q4_0>), grid, block, 0, s, w, K, ids, out, tensor_scale); break;
        case FMT_Q8_0: hipLaunchKernelGGL((skd::k_embed_gguf<FMT_Q8_0>), grid, block, 0, s, w, K, ids, out, tensor_scale); break;
        case FMT_ROCMFP4_FAST: hipLaunchKernelGGL((skd::k_embed_gguf<FMT_ROCMFP4_FAST>), grid, block, 0, s, w, K, ids, out, tensor_scale); break;
        case FMT_Q8_0_ROCMFPX: hipLaunchKernelGGL((skd::k_embed_gguf<FMT_Q8_0_ROCMFPX>), grid, block, 0, s, w, K, ids, out, tensor_scale); break;
        case FMT_Q8ROW: hipLaunchKernelGGL((skd::k_embed_q8row), grid, block, 0, s, w, N, K, ids, out); break;
        default: fprintf(stderr, "embed_rows: unsupported fmt %d\n", fmt); abort();
    }
}

}  // namespace hy4
