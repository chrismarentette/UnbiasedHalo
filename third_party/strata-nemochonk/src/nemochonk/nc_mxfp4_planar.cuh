// third_party/strata-nemochonk/src/nemochonk/nc_mxfp4_planar.cuh
// Load-time planar MXFP4 + lossless UE8M0 delta-packing + column-major sparse W2 zero-skipping decode.
//
// Grounding: id:0e8738 empirical audit (docs/nemochonk-0e8738-ident2-and-delta-pack.md):
//   - W1 UE8M0 scales: 12 x 2-bit deltas + 8-bit base per uint32_t (3.00x, 100.00% hit on UD-Q4_K_XL).
//   - W2 UE8M0 scales: 16 x 2-bit fixed palette [119..122] per uint32_t (4.00x, 100.00% hit on UD-Q4_K_XL).
//   - Lossless escape tag: (word & 0xffff0000u) == 0xffff0000u, low 16 bits = index into raw escape table.
//   - W1 weights: 16B-aligned row-major planar OCP E2M1 nibbles (eliminates 17B unaligned block_mxfp4 loads).
//   - W2 weights: 16B-aligned column-major transposed planar E2M1 nibbles + column-major packed scales,
//     unlocking __ballot_sync + __builtin_ctzll zero-column skipping over clamped ReLU^2 sparsity (~70-85%).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__CUDACC__) || defined(__HIPCC__)
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#define NC_PLANAR_HD __host__ __device__ __forceinline__
#else
#define NC_PLANAR_HD inline
#endif

namespace strata::nemochonk {

static constexpr uint32_t NC_UE8M0_ESC       = 0xffff0000u;
static constexpr uint8_t  NC_W2_SCALE_BASE   = 119u;   // fixed palette [119, 120, 121, 122]
static constexpr int      NC_W1_SCALE_GRP    = 12;     // 12 x 2-bit deltas + 8-bit base / uint32_t
static constexpr int      NC_W2_SCALE_GRP    = 16;     // 16 x 2-bit fixed palette / uint32_t
static constexpr uint32_t NC_UE8M0_MAX_ESC   = 0x10000u;

NC_PLANAR_HD size_t nc_planar_align16(size_t x) noexcept {
    return (x + 15u) & ~size_t(15);
}

// Per-expert 16B-aligned planar MXFP4 + delta-packed UE8M0 geometry.
struct NcPlanarMxfp4Layout {
    int L = 0;                  // latent_dim (multiple of 32)
    int I = 0;                  // inter_dim (multiple of 32)
    int nb1 = 0;                // L / 32 (scale blocks per W1 row)
    int nb2 = 0;                // I / 32 (column scale blocks in W2)
    int g1_row = 0;             // (nb1 + 11) / 12 (uint32_t words per W1 row)
    int g2_col = 0;             // (L + 15) / 16 (uint32_t words per W2 column block)
    size_t w1_packed_bytes = 0; // nc_planar_align16(I * (L / 2))
    size_t w1_scale_bytes  = 0; // nc_planar_align16(I * g1_row * 4)
    size_t w2_packed_bytes = 0; // nc_planar_align16(I * (L / 2))  (column-major: I cols x L/2 B)
    size_t w2_scale_bytes  = 0; // nc_planar_align16(nb2 * g2_col * 4) (column-major: nb2 x g2_col u32)
    size_t total() const noexcept {
        return w1_packed_bytes + w1_scale_bytes + w2_packed_bytes + w2_scale_bytes;
    }
};

NC_PLANAR_HD NcPlanarMxfp4Layout nc_planar_mxfp4_layout(int L, int I) noexcept {
    NcPlanarMxfp4Layout pl;
    pl.L = L;
    pl.I = I;
    pl.nb1 = L >> 5;
    pl.nb2 = I >> 5;
    pl.g1_row = (pl.nb1 + NC_W1_SCALE_GRP - 1) / NC_W1_SCALE_GRP;
    pl.g2_col = (L + NC_W2_SCALE_GRP - 1) / NC_W2_SCALE_GRP;
    pl.w1_packed_bytes = nc_planar_align16((size_t)I * (size_t)(L >> 1));
    pl.w1_scale_bytes  = nc_planar_align16((size_t)I * (size_t)pl.g1_row * sizeof(uint32_t));
    pl.w2_packed_bytes = nc_planar_align16((size_t)I * (size_t)(L >> 1));
    pl.w2_scale_bytes  = nc_planar_align16((size_t)pl.nb2 * (size_t)pl.g2_col * sizeof(uint32_t));
    return pl;
}

// Optional per-group escape table pointers (nullptr on 100%-hit models such as UD-Q4_K_XL).
struct GpuExpertEsc {
    const uint8_t* w1_esc = nullptr; // 12 raw UE8M0 bytes per escaped W1 group
    const uint8_t* w2_esc = nullptr; // 16 raw UE8M0 bytes per escaped W2 group
};

// ============================================================================
// Lossless UE8M0 Delta-Pack Encoders / Decoders (Host + Device)
// ============================================================================

// Try to pack 12 UE8M0 scales as (base8 << 24) | (12 x 2-bit delta).
// Returns false if (max - min > 3) OR if the encoded word would collide with NC_UE8M0_ESC.
NC_PLANAR_HD bool nc_ue8m0_try_pack_w1(const uint8_t s[12], uint32_t& out_word) noexcept {
    uint8_t mn = s[0];
    uint8_t mx = s[0];
    for (int i = 1; i < 12; ++i) {
        if (s[i] < mn) mn = s[i];
        if (s[i] > mx) mx = s[i];
    }
    if ((uint32_t)mx - (uint32_t)mn > 3u) return false;
    uint32_t w = (uint32_t)mn << 24;
    for (int i = 0; i < 12; ++i) {
        w |= (uint32_t)(s[i] - mn) << (i << 1);
    }
    if ((w & 0xffff0000u) == NC_UE8M0_ESC) return false;
    out_word = w;
    return true;
}

// Decode one W1 UE8M0 scale byte at block index `blk` within a row.
NC_PLANAR_HD uint8_t nc_ue8m0_decode_w1(const uint32_t* row_words,
                                         const uint8_t*  esc_bytes,
                                         int blk) noexcept {
    const int g = blk / NC_W1_SCALE_GRP;
    const int s = blk - g * NC_W1_SCALE_GRP;
    const uint32_t w = row_words[g];
    if ((w & 0xffff0000u) == NC_UE8M0_ESC) {
        return esc_bytes[(size_t)(w & 0xffffu) * NC_W1_SCALE_GRP + (size_t)s];
    }
    const uint32_t base = (w >> 24) & 0xffu;
    const uint32_t d = (w >> (s << 1)) & 3u;
    return (uint8_t)(base + d);
}

// Try to pack 16 UE8M0 scales using fixed palette [119..122].
// Returns false if any scale is outside [119..122] OR if the encoded word collides with NC_UE8M0_ESC
// (e.g., s[8..15] == 122 sets upper 16 bits to 0xffff).
NC_PLANAR_HD bool nc_ue8m0_try_pack_w2(const uint8_t s[16], uint32_t& out_word) noexcept {
    uint32_t w = 0u;
    for (int i = 0; i < 16; ++i) {
        const uint32_t v = (uint32_t)s[i];
        if (v < NC_W2_SCALE_BASE || v > (uint32_t)(NC_W2_SCALE_BASE + 3u)) return false;
        w |= (v - NC_W2_SCALE_BASE) << (i << 1);
    }
    if ((w & 0xffff0000u) == NC_UE8M0_ESC) return false;
    out_word = w;
    return true;
}

// Decode one W2 UE8M0 scale byte at row index `r` within column-block `col_words` (`w2_scale_dp + blk * g2_col`).
NC_PLANAR_HD uint8_t nc_ue8m0_decode_w2(const uint32_t* col_words,
                                         const uint8_t*  esc_bytes,
                                         int r) noexcept {
    const int rg = r >> 4;
    const int slot = r & 15;
    const uint32_t w = col_words[rg];
    if ((w & 0xffff0000u) == NC_UE8M0_ESC) {
        return esc_bytes[(size_t)(w & 0xffffu) * NC_W2_SCALE_GRP + (size_t)slot];
    }
    return (uint8_t)(NC_W2_SCALE_BASE + ((w >> (slot << 1)) & 3u));
}

// Host convenience: encode a full W1 scale matrix [rows, nb1] -> words [rows * g1_row] + escape bytes.
inline bool nc_ue8m0_encode_w1_host(const uint8_t* scales, int rows, int nb1,
                                    uint32_t* out_words,
                                    uint8_t* esc_out, uint32_t max_esc_slots,
                                    uint32_t& out_esc_count) noexcept {
    const int g1_row = (nb1 + NC_W1_SCALE_GRP - 1) / NC_W1_SCALE_GRP;
    uint32_t n_esc = 0;
    for (int r = 0; r < rows; ++r) {
        const uint8_t* srow = scales + (size_t)r * (size_t)nb1;
        uint32_t* wrow = out_words + (size_t)r * (size_t)g1_row;
        for (int g = 0; g < g1_row; ++g) {
            uint8_t tmp[NC_W1_SCALE_GRP];
            const int base = g * NC_W1_SCALE_GRP;
            const uint8_t pad = (base < nb1) ? srow[base] : 120u;
            for (int i = 0; i < NC_W1_SCALE_GRP; ++i) {
                tmp[i] = (base + i < nb1) ? srow[base + i] : pad;
            }
            uint32_t w = 0u;
            if (!nc_ue8m0_try_pack_w1(tmp, w)) {
                if (n_esc >= max_esc_slots || n_esc >= NC_UE8M0_MAX_ESC) return false;
                if (esc_out) {
                    std::memcpy(esc_out + (size_t)n_esc * NC_W1_SCALE_GRP, tmp, NC_W1_SCALE_GRP);
                }
                w = NC_UE8M0_ESC | n_esc;
                ++n_esc;
            }
            wrow[g] = w;
        }
    }
    out_esc_count = n_esc;
    return true;
}

// Host convenience: encode a W2 scale matrix [L, nb2] into column-major packed words [nb2 * g2_col] + escape bytes.
inline bool nc_ue8m0_encode_w2_colmajor_host(const uint8_t* scales_rowmajor, int L, int nb2,
                                             uint32_t* out_words,
                                             uint8_t* esc_out, uint32_t max_esc_slots,
                                             uint32_t& out_esc_count) noexcept {
    const int g2_col = (L + NC_W2_SCALE_GRP - 1) / NC_W2_SCALE_GRP;
    uint32_t n_esc = 0;
    for (int b = 0; b < nb2; ++b) {
        uint32_t* wcol = out_words + (size_t)b * (size_t)g2_col;
        for (int rg = 0; rg < g2_col; ++rg) {
            uint8_t tmp[NC_W2_SCALE_GRP];
            const int r0 = rg * NC_W2_SCALE_GRP;
            for (int i = 0; i < NC_W2_SCALE_GRP; ++i) {
                const int r = r0 + i;
                tmp[i] = (r < L) ? scales_rowmajor[(size_t)r * (size_t)nb2 + (size_t)b] : NC_W2_SCALE_BASE;
            }
            uint32_t w = 0u;
            if (!nc_ue8m0_try_pack_w2(tmp, w)) {
                if (n_esc >= max_esc_slots || n_esc >= NC_UE8M0_MAX_ESC) return false;
                if (esc_out) {
                    std::memcpy(esc_out + (size_t)n_esc * NC_W2_SCALE_GRP, tmp, NC_W2_SCALE_GRP);
                }
                w = NC_UE8M0_ESC | n_esc;
                ++n_esc;
            }
            wcol[rg] = w;
        }
    }
    out_esc_count = n_esc;
    return true;
}

// Host convenience: transpose row-major OCP MXFP4 nibbles [L, I/2] -> column-major [I, L/2].
inline void nc_transpose_mxfp4_ocp_to_colmajor_host(const uint8_t* src_rowmajor,
                                                    uint8_t* dst_colmajor,
                                                    int L, int I) noexcept {
    const int src_rb = I >> 1;
    const int dst_cb = L >> 1;
    for (int c = 0; c < I; ++c) {
        uint8_t* dcol = dst_colmajor + (size_t)c * (size_t)dst_cb;
        const int sb = c >> 1;
        const int sh = (c & 1) << 2;
        for (int r2 = 0; r2 < dst_cb; ++r2) {
            const int r0 = r2 << 1;
            const uint8_t n0 = (src_rowmajor[(size_t)r0 * (size_t)src_rb + (size_t)sb] >> sh) & 0x0Fu;
            const uint8_t n1 = (src_rowmajor[(size_t)(r0 + 1) * (size_t)src_rb + (size_t)sb] >> sh) & 0x0Fu;
            dcol[r2] = (uint8_t)(n0 | (n1 << 4));
        }
    }
}

// ============================================================================
// Device Kernels (HIP gfx1151 Wave32 & CUDA sm_75..sm_120)
// ============================================================================
#if defined(__CUDACC__) || defined(__HIPCC__)

__device__ __forceinline__ int nc_planar_ctz64(unsigned long long mask) noexcept {
#if defined(STRATA_USE_HIP) || !defined(__CUDA_ARCH__)
    return __builtin_ctzll(mask);
#else
    return __ffsll(static_cast<long long>(mask)) - 1;
#endif
}

__device__ __forceinline__ float nc_planar_bf16_to_f32(__nv_bfloat16 x) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    return __bfloat162float(x);
#else
    uint16_t raw;
    memcpy(&raw, &x, 2);
    return __uint_as_float(static_cast<uint32_t>(raw) << 16);
#endif
}

__device__ __forceinline__ __nv_bfloat16 nc_planar_f32_to_bf16(float x) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    return __float2bfloat16(x);
#else
    uint32_t i = __float_as_uint(x);
    uint16_t raw = ((i & 0x7FFFFFFFu) > 0x7F800000u)
        ? static_cast<uint16_t>((i >> 16) | 64u)
        : static_cast<uint16_t>((i + ((i >> 16) & 1u) + 0x7FFFu) >> 16);
    __nv_bfloat16 out;
    memcpy(&out, &raw, 2);
    return out;
#endif
}

__device__ __forceinline__ float2 nc_planar_bf162_to_f32x2(uint32_t pair_bits) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    __nv_bfloat162 b2;
    memcpy(&b2, &pair_bits, 4);
    return __bfloat1622float2(b2);
#else
    float2 r;
    r.x = __uint_as_float((pair_bits & 0xFFFFu) << 16);
    r.y = __uint_as_float(pair_bits & 0xFFFF0000u);
    return r;
#endif
}

__device__ __forceinline__ float nc_planar_e8m0_to_f32(uint8_t e) noexcept {
    if (e == 0u) return 0.0f;
    return __uint_as_float(static_cast<uint32_t>(e) << 23);
}

// Branchless register-only 2x OCP MXFP4 E2M1 decode (0 const-mem serialization).
__device__ __forceinline__ float nc_planar_e2m1_2x_reg(uint32_t nib) noexcept {
    const uint32_t mag = (0xC8643210u >> ((nib & 7u) << 2)) & 0xFu;
    const float v = __uint2float_rn(mag);
    return __uint_as_float(__float_as_uint(v) | ((nib & 8u) << 28));
}

__device__ __forceinline__ float nc_planar_clamped_relu2(float x, float clamp_scale, float inv_clamp) noexcept {
    if (x <= 0.0f) return 0.0f;
    float c = clamp_scale * tanhf(x * inv_clamp);
    c = nc_planar_bf16_to_f32(nc_planar_f32_to_bf16(c));
    return (c > 0.0f) ? (c * c) : 0.0f;
}

// ============================================================================
// Decode & Grouped Kernels (zero-spill gfx1151 Wave32, 1..4 routes/group)
// ============================================================================

// Planar MXFP4 W1 + clamped ReLU^2: 16B-aligned uint4 nibble loads + 12x2b delta-packed UE8M0 scales.
// 8 lanes/row (16 rows per 128-thread block) = exact 128B cache-line coalescing on gfx1151.
template <int CNT, bool HAS_ESC>
__global__ void __launch_bounds__(128, 4) k_mxfp4_w1_planar_grouped(
    const __nv_bfloat16* __restrict__ latent_in,
    const GpuExpertGroup* __restrict__ groups,
    const GpuExpertEsc* __restrict__ group_esc,
    const int32_t* __restrict__ group_tok_ids,
    __nv_bfloat16* __restrict__ inter_out,
    int inter_dim, int latent_dim, float clamp_scale, float inv_clamp) {

    const GpuExpertGroup grp = groups[blockIdx.y];
    const int cnt = grp.count;
    const int sub_wid  = threadIdx.x >> 3;
    const int sub_lane = threadIdx.x & 7;
    const int row      = blockIdx.x * 16 + sub_wid;
    const uint8_t* esc_ptr = HAS_ESC ? group_esc[blockIdx.y].w1_esc : nullptr;

    __shared__ int32_t s_toks[CNT];
    if constexpr (CNT == 1) {
        if (threadIdx.x == 0) s_toks[0] = group_tok_ids[grp.tok_offset];
    } else {
        if (threadIdx.x < CNT) {
            const int src_i = (threadIdx.x < cnt) ? threadIdx.x : 0;
            s_toks[threadIdx.x] = group_tok_ids[grp.tok_offset + src_i];
        }
    }
    __syncthreads();
    if (row >= inter_dim) return;

    const int n_blocks = latent_dim >> 5;
    const int g1_row = (n_blocks + NC_W1_SCALE_GRP - 1) / NC_W1_SCALE_GRP;
    const uint4* wp = reinterpret_cast<const uint4*>(grp.w1_packed + (int64_t)row * (int64_t)(latent_dim >> 1));
    const uint32_t* sp = reinterpret_cast<const uint32_t*>(grp.w1_scale) + (int64_t)row * (int64_t)g1_row;

    float acc[CNT];
    #pragma unroll
    for (int m = 0; m < CNT; ++m) acc[m] = 0.0f;

    for (int blk = sub_lane; blk < n_blocks; blk += 8) {
        const uint4 wv = __ldg(wp + blk);
        uint8_t sb;
        if constexpr (HAS_ESC) {
            sb = nc_ue8m0_decode_w1(sp, esc_ptr, blk);
        } else {
            const int g = blk / NC_W1_SCALE_GRP;
            const int s = blk - g * NC_W1_SCALE_GRP;
            const uint32_t w = __ldg(sp + g);
            sb = (uint8_t)(((w >> 24) & 0xffu) + ((w >> (s << 1)) & 3u));
        }
        const float sc_half = 0.5f * nc_planar_e8m0_to_f32(sb);

        float bsum[CNT];
        #pragma unroll
        for (int m = 0; m < CNT; ++m) bsum[m] = 0.0f;

        const uint32_t wwords[4] = {wv.x, wv.y, wv.z, wv.w};
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const uint32_t p = wwords[u];
            const float w0 = nc_planar_e2m1_2x_reg(p);
            const float w1 = nc_planar_e2m1_2x_reg(p >> 4);
            const float w2 = nc_planar_e2m1_2x_reg(p >> 8);
            const float w3 = nc_planar_e2m1_2x_reg(p >> 12);
            const float w4 = nc_planar_e2m1_2x_reg(p >> 16);
            const float w5 = nc_planar_e2m1_2x_reg(p >> 20);
            const float w6 = nc_planar_e2m1_2x_reg(p >> 24);
            const float w7 = nc_planar_e2m1_2x_reg(p >> 28);
            const int xoff = (blk << 2) + u;
            #pragma unroll
            for (int m = 0; m < CNT; ++m) {
                if (m < cnt) {
                    const uint4 xv = __ldg(reinterpret_cast<const uint4*>(
                        latent_in + (int64_t)s_toks[m] * (int64_t)latent_dim) + xoff);
                    const float2 x0 = nc_planar_bf162_to_f32x2(xv.x);
                    const float2 x1 = nc_planar_bf162_to_f32x2(xv.y);
                    const float2 x2 = nc_planar_bf162_to_f32x2(xv.z);
                    const float2 x3 = nc_planar_bf162_to_f32x2(xv.w);
                    bsum[m] = fmaf(w0, x0.x,
                              fmaf(w1, x0.y,
                              fmaf(w2, x1.x,
                              fmaf(w3, x1.y,
                              fmaf(w4, x2.x,
                              fmaf(w5, x2.y,
                              fmaf(w6, x3.x,
                              fmaf(w7, x3.y, bsum[m]))))))));
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < CNT; ++m) {
            if (m < cnt) acc[m] = fmaf(bsum[m], sc_half, acc[m]);
        }
    }

    #pragma unroll
    for (int m = 0; m < CNT; ++m) {
        float s = acc[m];
        s += __shfl_xor_sync(0xFFFFFFFFu, s, 4);
        s += __shfl_xor_sync(0xFFFFFFFFu, s, 2);
        s += __shfl_xor_sync(0xFFFFFFFFu, s, 1);
        if (sub_lane == 0 && m < cnt) {
            inter_out[(int64_t)(grp.tok_offset + m) * (int64_t)inter_dim + row] =
                nc_planar_f32_to_bf16(nc_planar_clamped_relu2(s, clamp_scale, inv_clamp));
        }
    }
}

// Column-major sparse W2 zero-skipping decode (gfx1151 Wave32, 0 B spill, 1..4 routes/group).
// Each 128-thread CTA (4 warps) owns 256 output rows (8 rows/lane -> 128B coalesced uint32_t load per column!).
// Warps split column blocks `blk` (32 columns each); gridDim.z enables additional split-K across CUs.
// Within each 32-column block:
//   - All 32 lanes check inter[m, blk*32 + lane] != 0 (skipping both +0.0 and -0.0 via (raw & 0x7fffu)).
//   - __ballot_sync + nc_planar_ctz64 skip ALL zero columns and skip empty 32-column blocks entirely
//     without touching a single byte of W2 weights or W2 scales.
//   - Active column activations are broadcast in registers via __shfl_sync (zero extra global loads!).
//   - Final 4-warp reduction runs in 4 KiB shared memory (one route at a time) -> 1 atomicAdd/output.
template <int CNT, bool HAS_ESC>
__global__ void __launch_bounds__(128, 2) k_mxfp4_w2_sparse_grouped(
    const __nv_bfloat16* __restrict__ inter_in,
    const GpuExpertGroup* __restrict__ groups,
    const GpuExpertEsc* __restrict__ group_esc,
    const int32_t* __restrict__ group_tok_ids,
    const float* __restrict__ group_weights,
    float* __restrict__ latent_accum,
    int latent_dim, int inter_dim) {

    const GpuExpertGroup grp = groups[blockIdx.y];
    const int cnt = grp.count;
    const int wid  = threadIdx.x >> 5;  // 0..3
    const int lane = threadIdx.x & 31;  // 0..31
    const int r_base = blockIdx.x * 256;
    const int lane_r0 = r_base + (lane << 3); // 8 consecutive output rows per lane
    const bool row_ok = (lane_r0 < latent_dim);

    const int nb2 = inter_dim >> 5;
    const int g2_col = (latent_dim + NC_W2_SCALE_GRP - 1) / NC_W2_SCALE_GRP;
    const int64_t col_bytes = (int64_t)(latent_dim >> 1);
    const int rg = lane_r0 >> 4;
    const int half_shift = (lane_r0 & 8) ? 16 : 0;

    const uint8_t* __restrict__ w2_col = grp.w2_packed;
    const uint32_t* __restrict__ w2_sc = reinterpret_cast<const uint32_t*>(grp.w2_scale);
    const uint8_t* __restrict__ esc_ptr = HAS_ESC ? group_esc[blockIdx.y].w2_esc : nullptr;

    float acc[CNT][8];
    #pragma unroll
    for (int m = 0; m < CNT; ++m) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[m][j] = 0.0f;
    }

    const int blk_start = wid + blockIdx.z * 4;
    const int blk_step  = 4 * gridDim.z;
    for (int blk = blk_start; blk < nb2; blk += blk_step) {
        const int col_base = blk << 5;
        float xl[CNT];
        uint32_t any_nz = 0u;
        #pragma unroll
        for (int m = 0; m < CNT; ++m) {
            if (m < cnt) {
                const uint16_t raw_b = __ldg(
                    reinterpret_cast<const uint16_t*>(inter_in) +
                    (int64_t)(grp.tok_offset + m) * (int64_t)inter_dim + col_base + lane);
                any_nz |= (uint32_t)(raw_b & 0x7FFFu);
                xl[m] = __uint_as_float(static_cast<uint32_t>(raw_b) << 16);
            } else {
                xl[m] = 0.0f;
            }
        }
        // ALL 32 lanes must execute __ballot_sync and __shfl_sync regardless of row_ok.
        unsigned long long nz_mask = static_cast<unsigned long long>(
            __ballot_sync(0xFFFFFFFFu, any_nz != 0u));
        if (nz_mask == 0ULL) continue;

        float sc_h[8];
        if (row_ok) {
            const uint32_t* scol = w2_sc + (int64_t)blk * (int64_t)g2_col;
            if constexpr (HAS_ESC) {
                const uint32_t sw = __ldg(scol + rg);
                if ((sw & 0xffff0000u) == NC_UE8M0_ESC) {
                    const uint8_t* ep = esc_ptr + (size_t)(sw & 0xffffu) * NC_W2_SCALE_GRP + ((lane_r0 & 8) ? 8 : 0);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) sc_h[j] = 0.5f * nc_planar_e8m0_to_f32(ep[j]);
                } else {
                    const uint32_t nibs = sw >> half_shift;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        sc_h[j] = 0.5f * __uint_as_float((NC_W2_SCALE_BASE + ((nibs >> (j << 1)) & 3u)) << 23);
                    }
                }
            } else {
                const uint32_t sw = __ldg(scol + rg);
                const uint32_t nibs = sw >> half_shift;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    sc_h[j] = 0.5f * __uint_as_float((NC_W2_SCALE_BASE + ((nibs >> (j << 1)) & 3u)) << 23);
                }
            }
        }

        if constexpr (CNT == 1) {
            float b_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            while (nz_mask != 0ULL) {
                const int bit = nc_planar_ctz64(nz_mask);
                nz_mask &= (nz_mask - 1ULL);
                const float x0 = __shfl_sync(0xFFFFFFFFu, xl[0], bit);
                if (row_ok) {
                    const uint32_t p = __ldg(reinterpret_cast<const uint32_t*>(
                        w2_col + (int64_t)(col_base + bit) * col_bytes + (lane_r0 >> 1)));
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        b_acc[j] = fmaf(nc_planar_e2m1_2x_reg(p >> (j << 2)), x0, b_acc[j]);
                    }
                }
            }
            if (row_ok) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) acc[0][j] = fmaf(b_acc[j], sc_h[j], acc[0][j]);
            }
        } else {
            while (nz_mask != 0ULL) {
                const int bit = nc_planar_ctz64(nz_mask);
                nz_mask &= (nz_mask - 1ULL);
                float xc[CNT];
                #pragma unroll
                for (int m = 0; m < CNT; ++m) {
                    xc[m] = __shfl_sync(0xFFFFFFFFu, xl[m], bit);
                }
                if (row_ok) {
                    const uint32_t p = __ldg(reinterpret_cast<const uint32_t*>(
                        w2_col + (int64_t)(col_base + bit) * col_bytes + (lane_r0 >> 1)));
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const float wj = nc_planar_e2m1_2x_reg(p >> (j << 2)) * sc_h[j];
                        #pragma unroll
                        for (int m = 0; m < CNT; ++m) {
                            acc[m][j] = fmaf(wj, xc[m], acc[m][j]);
                        }
                    }
                }
            }
        }
    }

    // 4-warp reduction in 4 KiB LDS (one route at a time to minimize LDS footprint).
    __shared__ float s_red[4][256];
    const int loc_r0 = lane << 3;
    #pragma unroll
    for (int m = 0; m < CNT; ++m) {
        if (m < cnt) {
            if (row_ok) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) s_red[wid][loc_r0 + j] = acc[m][j];
            }
            __syncthreads();
            if (wid == 0 && row_ok) {
                const int tok = group_tok_ids[grp.tok_offset + m];
                const float wt = group_weights[grp.tok_offset + m];
                float* dst = latent_accum + (int64_t)tok * (int64_t)latent_dim + lane_r0;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float sum = s_red[0][loc_r0 + j] + s_red[1][loc_r0 + j]
                                    + s_red[2][loc_r0 + j] + s_red[3][loc_r0 + j];
                    if (sum != 0.0f) atomicAdd(dst + j, sum * wt);
                }
            }
            if (m + 1 < cnt) __syncthreads();
        }
    }
}

#endif // __CUDACC__ || __HIPCC__

}  // namespace strata::nemochonk
