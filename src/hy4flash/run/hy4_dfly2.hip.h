// hy4_dfly2.hip.h - the DFly2 drafter of Hy4-Flash on the Runner's kernels (serving procedure of the owner, phaseA-tests/hy4/DFLY2-PROCEDURE-OWNER.md).
//
// One draft step (target processed positions 0..a-1, anchor token x_a emitted but not processed, h_{a-1} = target h_final of position a-1):
//   block  = [x_a, 120009 x K] at positions a..a+K, rows E(.) of the target's embed_tokens
//   slot 0 : H[0] += gate * eh_proj([enorm(E(x_a)) ; hnorm(h_{a-1})])             (raw gate, no sigmoid)
//   5 layers once over the B = K+1 rows; layer d reads the cached latents of target layer 25+4d (all rows < a, or its top-2048 picks at a-1) plus the block's own latents,
//     both through the draft layer's own kv_b_proj (absorbed form, the decode MLA kernels); intra-block causal; per-head sink in the denominator
//   final_norm, then for j = 1..K: hc_in = [hidden_norm(Hf[j]) ; embed_norm(E(prev))], h_corr = Hf[j] + down(silu(gate(hc_in)) * up(hc_in)), y_j = argmax lm_head(h_corr),
//     prev = y_j, conf_j = sigmoid(confidence_head(h_corr))
// The own block rows are written into the TARGET layer's cache slots a..a+K (free slots: the verify pass rewrites a..a+K' before it reads them, later positions write before they read).
#pragma once
#include "hy4_sampling.h"
#include <algorithm>
#include <cmath>
#include <functional>
#include <memory>
#include <numeric>
#include <random>
#include <unordered_map>
#include <utility>
#include <vector>
#include "hy4_graph.hip.h"

namespace hy4 {

constexpr int DFLY_MASK_ID = 120009;
constexpr int DFLY_KMAX = 7;
constexpr int DFLY_BMAX = DFLY_KMAX + 1;
constexpr int DFLY_LAYERS[5] = {25, 29, 33, 37, 41};

// P2b (hy4_angelspec_draft): 3L 128E top-3 MoE + 1 shared expert, block_size=6, ZERO persistent draft KV cache.
constexpr int DFLY_B6_LAYERS[3] = {33, 37, 41};
constexpr int DFLY_B6_KV_SLOTS[3] = {2, 3, 4};       // indices into Runner::dkeys/dnkc/cap_list for [33,37,41]
constexpr int DFLY_B6_HID_LAYERS[3] = {32, 36, 40};
constexpr int DFLY_B6_E = 128;
constexpr int DFLY_B6_TOPK = 3;
constexpr int DFLY_B6_MOE_D = 1536;
constexpr int DFLY_B6_BLK_BIAS_W = 16;

// norm_adjacent RoPE rotation for one (x0, x1) pair at position `pos` and pair index `i` in [0, 32).
__device__ __forceinline__ void dfly_b6_rope_pair(float x0, float x1, int pos, int i, float theta, float& o0, float& o1) {
    const float inv_freq = powf(theta, -(2.0f * (float)i) / 64.0f);
    const float ang = (float)pos * inv_freq;
    const float cs = cosf(ang), sn = sinf(ang);
    o0 = x0 * cs - x1 * sn;
    o1 = x0 * sn + x1 * cs;
}

// Write B latent KV rows [B][576] (RMSNorm on 0..511 + RoPE on 512..575) into ephemeral scratch (ZERO persistent draft KV cache).
__global__ void k_dfly_b6_write_kv_scratch(const float* __restrict__ kva, const float* __restrict__ w_norm,
                                           __half* __restrict__ dst_kv, int B, int p0, float theta, float eps) {
    __shared__ float sh[32];
    const int m = blockIdx.x;
    if (m >= B) return;
    const float* src = kva + (size_t)m * 576;
    __half* dst = dst_kv + (size_t)m * 576;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < 512; i += blockDim.x) ss += src[i] * src[i];
    ss = block_sum(ss, sh);
    const float inv = rsqrtf(ss / 512.0f + eps);
    for (int i = threadIdx.x; i < 512; i += blockDim.x) dst[i] = __float2half(src[i] * inv * w_norm[i]);
    for (int i = threadIdx.x; i < 32; i += blockDim.x) {
        float o0 = 0.0f, o1 = 0.0f;
        dfly_b6_rope_pair(src[512 + 2 * i], src[512 + 2 * i + 1], p0 + m, i, theta, o0, o1);
        dst[512 + 2 * i] = __float2half(o0);
        dst[512 + 2 * i + 1] = __float2half(o1);
    }
}

// Fast Q8_0 helper: unpack 8 signed int8 quants + fp16 scale into 4 packed half2 words (exact for v_dot2_f32_f16).
__device__ __forceinline__ void dfly_b6_q8_unpack8_h2(const uint8_t* blk, int sub, uint32_t (&wp)[4], float& d) {
    d = fp16_to_f32_hy4(hy4_ld_u16_le(blk));
    uint32_t u0, u1;
    memcpy(&u0, blk + 2 + sub * 8, 4);
    memcpy(&u1, blk + 2 + sub * 8 + 4, 4);
    const uint32_t x0 = u0 ^ 0x80808080u;
    const uint32_t x1 = u1 ^ 0x80808080u;
    const uint32_t mag = h2_splat(1152.0f);
    wp[0] = h2_sub(0x64006400u | (x0 & 0xFFu) | ((x0 & 0xFF00u) << 8), mag);
    wp[1] = h2_sub(0x64006400u | ((x0 >> 16) & 0xFFu) | ((x0 >> 8) & 0xFF0000u), mag);
    wp[2] = h2_sub(0x64006400u | (x1 & 0xFFu) | ((x1 & 0xFF00u) << 8), mag);
    wp[3] = h2_sub(0x64006400u | ((x1 >> 16) & 0xFFu) | ((x1 >> 8) & 0xFF0000u), mag);
}

// Fast Q8_0 helper: unpack 8 signed int8 quants + fp16 scale into float[8].
__device__ __forceinline__ void dfly_b6_q8_unpack8_f32(const uint8_t* blk, int sub, float (&w)[8], float& d) {
    d = fp16_to_f32_hy4(hy4_ld_u16_le(blk));
    uint32_t u0, u1;
    memcpy(&u0, blk + 2 + sub * 8, 4);
    memcpy(&u1, blk + 2 + sub * 8 + 4, 4);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        w[i] = (float)(int8_t)((u0 >> (8 * i)) & 0xFFu);
        w[4 + i] = (float)(int8_t)((u1 >> (8 * i)) & 0xFFu);
    }
}

// Prepare absorbed queries qa[M][NH][576] directly from fused GGUF kv_b_proj [NH*(192+256)][512] (rows 0..191 per head = K_b).
// Reads each K_b weight ONCE and reuses across all m = 0..M-1 in registers; vectorized uint32 Q8_0 decode.
__global__ void __launch_bounds__(256) k_dfly_b6_prep_q_fused(int fmt, const uint8_t* __restrict__ kv_b, float scale,
                                                              const float* __restrict__ q_b, __half* __restrict__ qa,
                                                              int M, int NH, int p0, float theta) {
    const int h = blockIdx.x, tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int c = blockIdx.y * 8 + wave;
    const int bb = gguf_block_bytes_for_fmt(fmt);
    const int be = gguf_block_elems_for_fmt(fmt);
    if (c < 512 && bb > 0) {
        const size_t rb = (size_t)(512 / be) * (size_t)bb;
        const uint8_t* kb_h = kv_b + (size_t)h * 448 * rb;
        const int ib_c = c >> 5;
        const int sub_c = c & 31;
        const int max_m = M < DFLY_BMAX ? M : DFLY_BMAX;
        float acc[DFLY_BMAX];
        for (int m = 0; m < max_m; ++m) acc[m] = 0.0f;
        if (fmt == FMT_Q8_0) {
            for (int i = lane; i < 192; i += 32) {
                const uint8_t* blk = kb_h + (size_t)i * rb + (size_t)ib_c * 34u;
                const float w = (float)(int8_t)blk[2 + sub_c] * fp16_to_f32_hy4(hy4_ld_u16_le(blk));
                for (int m = 0; m < max_m; ++m) {
                    acc[m] += q_b[((size_t)m * NH + h) * 256 + i] * w;
                }
            }
        } else {
            for (int i = lane; i < 192; i += 32) {
                const float w = gguf_decode_weight_elem(fmt, kb_h + (size_t)i * rb, c, 1.0f);
                for (int m = 0; m < max_m; ++m) {
                    acc[m] += q_b[((size_t)m * NH + h) * 256 + i] * w;
                }
            }
        }
        for (int m = 0; m < max_m; ++m) {
            float sum = acc[m];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor(sum, off, 32);
            if (lane == 0) qa[((size_t)m * NH + h) * 576 + c] = __float2half(sum * scale);
        }
    }
    if (blockIdx.y != 0) return;
    for (int idx = tid; idx < M * 32; idx += 256) {
        const int m = idx / 32, i = idx % 32;
        const float* qp = q_b + ((size_t)m * NH + h) * 256 + 192 + 2 * i;
        float o0 = 0.0f, o1 = 0.0f;
        dfly_b6_rope_pair(qp[0], qp[1], p0 + m, i, theta, o0, o1);
        qa[((size_t)m * NH + h) * 576 + 512 + 2 * i] = __float2half(o0);
        qa[((size_t)m * NH + h) * 576 + 512 + 2 * i + 1] = __float2half(o1);
    }
}

// Up-project ctx[M][NH][512] -> o[M][NH][256] directly from fused GGUF kv_b_proj [NH*(192+256)][512] (rows 192..447 per head = V_b).
// Vectorized Q8_0 4-lanes/block + h2_dot_f32 (v_dot2_f32_f16) + single weight load reused across all m = 0..M-1!
__global__ void __launch_bounds__(256) k_dfly_b6_vup_fused(int fmt, const uint8_t* __restrict__ kv_b, float scale,
                                                           const __half* __restrict__ ctx, const float* __restrict__ gate,
                                                           __half* __restrict__ o, int M, int NH) {
    const int h = blockIdx.x, tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int j = blockIdx.y * 8 + wave;
    if (j >= 256) return;
    const int bb = gguf_block_bytes_for_fmt(fmt);
    const int be = gguf_block_elems_for_fmt(fmt);
    if (bb <= 0) return;
    const size_t rb = (size_t)(512 / be) * (size_t)bb;
    const uint8_t* row = kv_b + ((size_t)h * 448 + 192 + (size_t)j) * rb;
    const int max_m = M < DFLY_BMAX ? M : DFLY_BMAX;
    float acc[DFLY_BMAX];
    for (int m = 0; m < max_m; ++m) acc[m] = 0.0f;
    if (fmt == FMT_Q8_0) {
        const int ib_lane = lane >> 2;
        const int sub = lane & 3;
        const bool c_aligned = (((uintptr_t)ctx & 15u) == 0u);
#pragma unroll
        for (int ib = ib_lane; ib < 16; ib += 8) {
            uint32_t wp[4];
            float d = 0.0f;
            dfly_b6_q8_unpack8_h2(row + (size_t)ib * 34u, sub, wp, d);
            const int coff = ib * 32 + sub * 8;
            for (int m = 0; m < max_m; ++m) {
                const __half* cp = ctx + ((size_t)m * NH + h) * 512 + coff;
                uint4 xv;
                if (c_aligned) {
                    xv = *reinterpret_cast<const uint4*>(cp);
                } else {
                    uint16_t h8[8];
#pragma unroll
                    for (int k = 0; k < 8; ++k) h8[k] = __half_as_ushort(cp[k]);
                    xv = make_uint4((uint32_t)h8[0] | ((uint32_t)h8[1] << 16), (uint32_t)h8[2] | ((uint32_t)h8[3] << 16),
                                    (uint32_t)h8[4] | ((uint32_t)h8[5] << 16), (uint32_t)h8[6] | ((uint32_t)h8[7] << 16));
                }
                float p = h2_dot_f32(wp[0], xv.x, 0.f);
                p = h2_dot_f32(wp[1], xv.y, p);
                p = h2_dot_f32(wp[2], xv.z, p);
                p = h2_dot_f32(wp[3], xv.w, p);
                acc[m] += d * p;
            }
        }
    } else if (be == 32) {
        const int nb = 512 >> 5;
        for (int ib = lane; ib < nb; ib += 32) {
            float w[32];
            gguf_dequant_block32(fmt, row + (size_t)ib * (size_t)bb, w);
            for (int m = 0; m < max_m; ++m) {
                const __half* cblk = ctx + ((size_t)m * NH + h) * 512 + (ib << 5);
                float bsum = 0.0f;
#pragma unroll
                for (int k = 0; k < 32; ++k) bsum += w[k] * __half2float(cblk[k]);
                acc[m] += bsum;
            }
        }
    } else {
        for (int c = lane; c < 512; c += 32) {
            const float wv = gguf_decode_weight_elem(fmt, row, c, 1.0f);
            for (int m = 0; m < max_m; ++m) acc[m] += wv * __half2float(ctx[((size_t)m * NH + h) * 512 + c]);
        }
    }
    for (int m = 0; m < max_m; ++m) {
        float sum = acc[m];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor(sum, off, 32);
        if (lane == 0) {
            float v = sum * scale;
            const size_t gi = ((size_t)m * NH + (size_t)h) * 256 + (size_t)j;
            if (gate) v *= 1.0f / (1.0f + expf(-gate[gi]));
            o[gi] = __float2half(v);
        }
    }
}

// 0-draft-KV MLA attention (1-pass online softmax, 8 waves parallel over KV rows, ZERO barriers per KV row!).
// Reads target KV cache READ-ONLY (via top-k list or causal [0, a)) + optional ephemeral intra-block scratch blk_kv[0..n_blk_self-1].
// One block (256 threads = 8 waves) per (m, h). Pass blk_kv=nullptr (or n_blk_self=0) for context-only attention (e.g., attentive_correction).
__global__ void __launch_bounds__(256) k_dfly_b6_attend_zero_kv(const __half* __restrict__ qa,
                                                                const __half* __restrict__ target_kv, int target_slots,
                                                                const int32_t* __restrict__ ckeys, const int32_t* __restrict__ cnk,
                                                                const __half* __restrict__ blk_kv, int a, int B, int n_blk_self,
                                                                const float* __restrict__ sinks, __half* __restrict__ ctx_out) {
    const int m = blockIdx.x, h = blockIdx.y;
    const int NH = gridDim.y;
    if (m >= B) return;
    __shared__ float sq[576];
    __shared__ float wm[8], wl[8];
    __shared__ float wacc[8][512];
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const __half* qp = qa + ((size_t)m * NH + h) * 576;
    for (int i = tid; i < 576; i += 256) sq[i] = __half2float(qp[i]);
    __syncthreads();
    const float qscale = 0.0625f;  // 1 / sqrt(256)
    const int n_ctx = cnk ? cnk[0] : a;
    const int n_self = blk_kv ? (n_blk_self < 0 ? (m + 1) : n_blk_self) : 0;
    const int total = n_ctx + n_self;

    // Each lane owns 16 output dims: lane + 32*k (k=0..15) for V (0..511), plus rope dims lane + 32*16..17 (512..575).
    float q_reg[18];
#pragma unroll
    for (int k = 0; k < 18; ++k) q_reg[k] = sq[lane + (k << 5)];
    float acc[16];
#pragma unroll
    for (int k = 0; k < 16; ++k) acc[k] = 0.0f;
    float m_w = -3.0e38f;
    float l_w = 0.0f;

    for (int idx = wave; idx < total; idx += 8) {
        const __half* kv = nullptr;
        if (idx < n_ctx) {
            const int slot = ckeys ? ckeys[idx] : idx;
            if (slot < 0 || slot >= target_slots) continue;
            kv = target_kv + (size_t)slot * 576;
        } else {
            kv = blk_kv + (size_t)(idx - n_ctx) * 576;
        }
        float v_reg[16];
        float dot = 0.0f;
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            const float v = __half2float(kv[lane + (k << 5)]);
            v_reg[k] = v;
            dot += q_reg[k] * v;
        }
        dot += q_reg[16] * __half2float(kv[512 + lane]);
        dot += q_reg[17] * __half2float(kv[544 + lane]);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor(dot, off, 32);
        const float sc = dot * qscale;
        const float m_new = fmaxf(m_w, sc);
        const float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
        const float w_att = expf(sc - m_new);
        l_w = l_w * alpha + w_att;
        m_w = m_new;
#pragma unroll
        for (int k = 0; k < 16; ++k) acc[k] = acc[k] * alpha + w_att * v_reg[k];
    }

    if (lane == 0) {
        wm[wave] = m_w;
        wl[wave] = l_w;
    }
#pragma unroll
    for (int k = 0; k < 16; ++k) wacc[wave][lane + (k << 5)] = acc[k];
    __syncthreads();

    float gmax = sinks ? sinks[h] : -3.0e38f;
    for (int w = 0; w < 8; ++w) {
        if (wl[w] > 0.0f) gmax = fmaxf(gmax, wm[w]);
    }
    float w_scale[8];
    float gden = sinks ? expf(sinks[h] - gmax) : 0.0f;
    for (int w = 0; w < 8; ++w) {
        w_scale[w] = (wl[w] > 0.0f) ? expf(wm[w] - gmax) : 0.0f;
        gden += wl[w] * w_scale[w];
    }
    const float inv_l = gden > 0.0f ? (1.0f / gden) : 0.0f;
    __half* dst = ctx_out + ((size_t)m * NH + h) * 512;
    for (int i = tid; i < 512; i += 256) {
        float s = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) s += wacc[w][i] * w_scale[w];
        dst[i] = __float2half(s * inv_l);
    }
}

// Attentive correction block-prefix gated attention (block_mode="gated", block_kv_in="hidden_embed").
// Combines target context attention (L=41) with gated intra-block prefix attention over ac_kv[0..j] using block_rel_bias + block_sink + block_gate.
__global__ void __launch_bounds__(256) k_dfly_b6_block_attn_combine(const __half* __restrict__ qa_ac,
                                                                    const __half* __restrict__ ac_kv,
                                                                    const int32_t* __restrict__ slot_chain, int j,
                                                                    const float* __restrict__ blk_gate_logits,
                                                                    const float* __restrict__ blk_gate_bias,
                                                                    const float* __restrict__ blk_rel_bias,
                                                                    const float* __restrict__ blk_sink,
                                                                    __half* __restrict__ ctx_io) {
    if (j < 0 || j >= DFLY_BMAX) return;
    const int h = blockIdx.x;
    __shared__ float sq[576], sh_acc[512], rsum[8][DFLY_BMAX + 1], sh_m;
    const __half* qp = qa_ac + (size_t)h * 576;
    for (int i = threadIdx.x; i < 576; i += blockDim.x) sq[i] = __half2float(qp[i]);
    for (int i = threadIdx.x; i < 512; i += blockDim.x) sh_acc[i] = 0.0f;
    const float qscale = 0.0625f;
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    __syncthreads();
    const int n_blk = j + 1;
    // Compute all n_blk dot products in a single pass with ONE barrier total (instead of 2*n_blk barriers).
    for (int k = 0; k < n_blk; ++k) {
        const int kv_idx = slot_chain ? slot_chain[k] : k;
        float dot = 0.0f;
        if (kv_idx >= 0 && kv_idx <= DFLY_BMAX) {
            const __half* kv = ac_kv + (size_t)kv_idx * 576;
            for (int i = threadIdx.x; i < 576; i += blockDim.x) dot += sq[i] * __half2float(kv[i]);
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor(dot, off, 32);
        }
        if (lane == 0) rsum[wave][k] = dot;
    }
    __syncthreads();
    float scores[DFLY_BMAX + 1];
    float gmax = blk_sink[h];
    for (int k = 0; k < n_blk; ++k) {
        const int kv_idx = slot_chain ? slot_chain[k] : k;
        if (kv_idx < 0 || kv_idx > DFLY_BMAX) { scores[k] = -3.0e38f; continue; }
        float td = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) td += rsum[w][k];
        const int dist = min(j - k, DFLY_B6_BLK_BIAS_W - 1);
        const float sc = td * qscale + blk_rel_bias[h * DFLY_B6_BLK_BIAS_W + dist];
        scores[k] = sc;
        if (sc > gmax) gmax = sc;
    }
    if (threadIdx.x == 0) sh_m = gmax;
    __syncthreads();
    gmax = sh_m;
    float denom = expf(blk_sink[h] - gmax);
    for (int k = 0; k < n_blk; ++k) {
        const int kv_idx = slot_chain ? slot_chain[k] : k;
        if (kv_idx < 0 || kv_idx > DFLY_BMAX) continue;
        const float w_att = expf(scores[k] - gmax);
        denom += w_att;
        const __half* kv = ac_kv + (size_t)kv_idx * 576;
        for (int i = threadIdx.x; i < 512; i += blockDim.x) sh_acc[i] += w_att * __half2float(kv[i]);
    }
    const int g_dist = min(j, DFLY_B6_BLK_BIAS_W - 1);
    const float gate = 1.0f / (1.0f + expf(-(blk_gate_logits[h] + blk_gate_bias[h * DFLY_B6_BLK_BIAS_W + g_dist])));
    const float inv_d = denom > 0.0f ? (gate / denom) : 0.0f;
    __half* dst = ctx_io + (size_t)h * 512;
    for (int i = threadIdx.x; i < 512; i += blockDim.x) {
        dst[i] = __float2half(__half2float(dst[i]) + sh_acc[i] * inv_d);
    }
}

// DFly2-B6 router: E=128, top_k=3, sigmoid + bias, optional route_norm, multiplied by router_scaling_factor (3.998).
__global__ void k_dfly_b6_router_topk(const float* __restrict__ logits, const float* __restrict__ bias,
                                      int32_t* __restrict__ idx, float* __restrict__ w,
                                      int E, int K, bool route_norm, float scale) {
    __shared__ float sp[DFLY_B6_E], ss[DFLY_B6_E];
    const float* lg = logits + (size_t)blockIdx.x * E;
    for (int e = threadIdx.x; e < E; e += blockDim.x) {
        const float p = 1.0f / (1.0f + expf(-lg[e]));
        sp[e] = p;
        ss[e] = p + (bias ? bias[e] : 0.0f);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int chosen[8] = {};
        for (int k = 0; k < K; ++k) {
            float bv = -3.0e38f;
            int bi = 0;
            for (int e = 0; e < E; ++e) {
                if (ss[e] > bv || (ss[e] == bv && e < bi)) { bv = ss[e]; bi = e; }
            }
            chosen[k] = bi;
            ss[bi] = -3.0e38f;
        }
        float sum = 0.0f;
        for (int k = 0; k < K; ++k) sum += sp[chosen[k]];
        for (int k = 0; k < K; ++k) {
            idx[(size_t)blockIdx.x * K + k] = chosen[k];
            w[(size_t)blockIdx.x * K + k] = route_norm ? (sp[chosen[k]] / (sum + 1e-20f) * scale) : (sp[chosen[k]] * scale);
        }
    }
}

// Single-block counting sort for DFly2-B6 3D stacked experts (E=128, P=B*K<=24; zero atomics after count).
__global__ void __launch_bounds__(128) k_dfly_b6_moe_route(const int32_t* __restrict__ idx, int P,
                                                            int* __restrict__ cnt, int* __restrict__ off,
                                                            int* __restrict__ pairs, int* __restrict__ active,
                                                            int* __restrict__ nact) {
    __shared__ int c[DFLY_B6_E], sc[DFLY_B6_E], fl[DFLY_B6_E], fill[DFLY_B6_E];
    const int t = threadIdx.x;
    c[t] = 0;
    fill[t] = 0;
    __syncthreads();
    for (int i = t; i < P; i += 128) {
        const int e = idx[i];
        if ((unsigned)e < (unsigned)DFLY_B6_E) atomicAdd(&c[e], 1);
    }
    __syncthreads();
    const int cv = c[t];
    const int f = cv > 0;
    sc[t] = cv;
    fl[t] = f;
    __syncthreads();
    for (int d = 1; d < DFLY_B6_E; d <<= 1) {
        int a = 0, b = 0;
        if (t >= d) { a = sc[t - d]; b = fl[t - d]; }
        __syncthreads();
        sc[t] += a;
        fl[t] += b;
        __syncthreads();
    }
    const int incl = sc[t], inclf = fl[t];
    cnt[t] = cv;
    off[t] = incl - cv;
    if (t == DFLY_B6_E - 1) {
        off[DFLY_B6_E] = incl;
        *nact = inclf;
    }
    if (f) active[inclf - 1] = t;
    __syncthreads();
    sc[t] = incl - cv;
    __syncthreads();
    for (int i = t; i < P; i += 128) {
        const int e = idx[i];
        if ((unsigned)e >= (unsigned)DFLY_B6_E) continue;
        const int pos = atomicAdd(&fill[e], 1);
        pairs[sc[e] + pos] = i;
    }
}

// Unique-expert grouped DFly2-B6 gate+up (gate_up_proj [E, 2*D, D]) with clamped SwiGLU.
// Reads each active expert's gate & up row EXACTLY ONCE into wave-private LDS and unpacks each Q8 block
// ONCE per chunk of <= 8 (token, slot) pairs sharing expert e (0-ULP bit-exact with k_dfly_b6_moe_gu).
// Grid: dim3(B * K, D / 4) (blocks with blockIdx.x >= *nact exit immediately; zero host sync).
__global__ void __launch_bounds__(128) k_dfly_b6_moe_gu_grouped(int gu_fmt, const uint8_t* __restrict__ gu_w,
                                                                const __half* __restrict__ z,
                                                                const int* __restrict__ cnt, const int* __restrict__ off,
                                                                const int* __restrict__ pairs, const int* __restrict__ active,
                                                                const int* __restrict__ nact, float* __restrict__ h_out,
                                                                int K, float swiglu_limit) {
    if ((int)blockIdx.x >= *nact) return;
    const int e = active[blockIdx.x];
    const int n = cnt[e];
    if (n <= 0) return;
    const int base = off[e];
    const int gu_bb = gguf_block_bytes_for_fmt(gu_fmt), gu_be = gguf_block_elems_for_fmt(gu_fmt);
    if (gu_bb <= 0) return;
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.y * 4 + wave;
    if (row >= DFLY_B6_MOE_D) return;
    const size_t gu_rb = (size_t)(DFLY_B6_MOE_D / gu_be) * (size_t)gu_bb;
    const size_t gu_eb = gu_rb * (size_t)(2 * DFLY_B6_MOE_D);
    const uint8_t* gr = gu_w + (size_t)e * gu_eb + (size_t)row * gu_rb;
    const uint8_t* ur = gr + (size_t)DFLY_B6_MOE_D * gu_rb;
    const bool z_aligned = (((uintptr_t)z & 15u) == 0u);
    if (gu_fmt == FMT_Q8_0 || gu_fmt == FMT_Q8_0_ROCMFPX) {
        // 15 + 48*34 + 15 = 1662 <= 104*16 = 1664 B per row per wave
        __shared__ __attribute__((aligned(16))) uint32_t sg[4][104 * 4];
        __shared__ __attribute__((aligned(16))) uint32_t su[4][104 * 4];
        const uint32_t mg = (uint32_t)((uintptr_t)gr & 15u);
        const uint32_t mu = (uint32_t)((uintptr_t)ur & 15u);
        const uint4* gp4 = reinterpret_cast<const uint4*>(gr - mg);
        const uint4* up4 = reinterpret_cast<const uint4*>(ur - mu);
        uint4* dg4 = reinterpret_cast<uint4*>(sg[wave]);
        uint4* du4 = reinterpret_cast<uint4*>(su[wave]);
        const int ng = ((int)mg + (int)gu_rb + 15) >> 4;
        const int nu = ((int)mu + (int)gu_rb + 15) >> 4;
        for (int j = lane; j < ng; j += 32) dg4[j] = gp4[j];
        for (int j = lane; j < nu; j += 32) du4[j] = up4[j];
        skd::hy4_wave_barrier();
        const int ib_lane = lane >> 2;
        const int sub = lane & 3;
        const uint32_t* g32 = sg[wave];
        const uint32_t* u32 = su[wave];
        if (n == 1) {
            const int pid = pairs[base];
            const __half* zm = z + (size_t)(pid / K) * DFLY_B6_MOE_D;
            float gv = 0.0f, uv = 0.0f;
            for (int ib = ib_lane; ib < (DFLY_B6_MOE_D >> 5); ib += 8) {
                uint32_t wgp[4], wup[4];
                float dg = 0.0f, du = 0.0f;
                if (gu_fmt == FMT_Q8_0) {
                    skd::gguf_unpack_8_h2<FMT_Q8_0>(g32, mg + (uint32_t)(ib * 34), sub, wgp, dg);
                    skd::gguf_unpack_8_h2<FMT_Q8_0>(u32, mu + (uint32_t)(ib * 34), sub, wup, du);
                } else {
                    skd::gguf_unpack_8_h2<FMT_Q8_0_ROCMFPX>(g32, mg + (uint32_t)(ib * 33), sub, wgp, dg);
                    skd::gguf_unpack_8_h2<FMT_Q8_0_ROCMFPX>(u32, mu + (uint32_t)(ib * 33), sub, wup, du);
                }
                const uint4 xv = skd::fp4_load_h4(zm + (ib << 5) + sub * 8, z_aligned);
                gv += dg * skd::gguf_dot8_h2(wgp, xv);
                uv += du * skd::gguf_dot8_h2(wup, xv);
            }
#pragma unroll
            for (int off_s = 16; off_s > 0; off_s >>= 1) {
                gv += __shfl_xor(gv, off_s, 32);
                uv += __shfl_xor(uv, off_s, 32);
            }
            if (lane == 0) {
                float sil = gv / (1.0f + expf(-gv));
                if (sil > swiglu_limit) sil = swiglu_limit;
                if (uv > swiglu_limit) uv = swiglu_limit;
                if (uv < -swiglu_limit) uv = -swiglu_limit;
                h_out[(size_t)pid * DFLY_B6_MOE_D + row] = sil * uv;
            }
            return;
        }
        // n > 1: unpack each Q8 block ONCE and reuse across all mcnt pairs sharing expert e!
        for (int m0 = 0; m0 < n; m0 += 8) {
            const int mcnt = (n - m0) < 8 ? (n - m0) : 8;
            int pids[8], toks[8];
            float ag[8] = {}, au[8] = {};
            for (int mm = 0; mm < mcnt; ++mm) {
                pids[mm] = pairs[base + m0 + mm];
                toks[mm] = pids[mm] / K;
            }
            for (int ib = ib_lane; ib < (DFLY_B6_MOE_D >> 5); ib += 8) {
                uint32_t wgp[4], wup[4];
                float dg = 0.0f, du = 0.0f;
                if (gu_fmt == FMT_Q8_0) {
                    skd::gguf_unpack_8_h2<FMT_Q8_0>(g32, mg + (uint32_t)(ib * 34), sub, wgp, dg);
                    skd::gguf_unpack_8_h2<FMT_Q8_0>(u32, mu + (uint32_t)(ib * 34), sub, wup, du);
                } else {
                    skd::gguf_unpack_8_h2<FMT_Q8_0_ROCMFPX>(g32, mg + (uint32_t)(ib * 33), sub, wgp, dg);
                    skd::gguf_unpack_8_h2<FMT_Q8_0_ROCMFPX>(u32, mu + (uint32_t)(ib * 33), sub, wup, du);
                }
                const int zoff = (ib << 5) + sub * 8;
                for (int mm = 0; mm < mcnt; ++mm) {
                    const uint4 xv = skd::fp4_load_h4(z + (size_t)toks[mm] * DFLY_B6_MOE_D + zoff, z_aligned);
                    ag[mm] += dg * skd::gguf_dot8_h2(wgp, xv);
                    au[mm] += du * skd::gguf_dot8_h2(wup, xv);
                }
            }
            for (int mm = 0; mm < mcnt; ++mm) {
                float gv = ag[mm], uv = au[mm];
#pragma unroll
                for (int off_s = 16; off_s > 0; off_s >>= 1) {
                    gv += __shfl_xor(gv, off_s, 32);
                    uv += __shfl_xor(uv, off_s, 32);
                }
                if (lane == 0) {
                    float sil = gv / (1.0f + expf(-gv));
                    if (sil > swiglu_limit) sil = swiglu_limit;
                    if (uv > swiglu_limit) uv = swiglu_limit;
                    if (uv < -swiglu_limit) uv = -swiglu_limit;
                    h_out[(size_t)pids[mm] * DFLY_B6_MOE_D + row] = sil * uv;
                }
            }
        }
        return;
    }
    for (int mi = 0; mi < n; ++mi) {
        const int pid = pairs[base + mi];
        const __half* zm = z + (size_t)(pid / K) * DFLY_B6_MOE_D;
        float gv = 0.0f, uv = 0.0f;
        for (int i = lane; i < DFLY_B6_MOE_D; i += 32) {
            const float xv = __half2float(zm[i]);
            gv += gguf_decode_weight_elem(gu_fmt, gr, i, 1.0f) * xv;
            uv += gguf_decode_weight_elem(gu_fmt, ur, i, 1.0f) * xv;
        }
#pragma unroll
        for (int off_s = 16; off_s > 0; off_s >>= 1) {
            gv += __shfl_xor(gv, off_s, 32);
            uv += __shfl_xor(uv, off_s, 32);
        }
        if (lane == 0) {
            float sil = gv / (1.0f + expf(-gv));
            if (sil > swiglu_limit) sil = swiglu_limit;
            if (uv > swiglu_limit) uv = swiglu_limit;
            if (uv < -swiglu_limit) uv = -swiglu_limit;
            h_out[(size_t)pid * DFLY_B6_MOE_D + row] = sil * uv;
        }
    }
}

// Unique-expert grouped DFly2-B6 down (down_proj [E, D, D]) writing disjoint pair_out[P][D] (zero atomics).
// Loads each active expert's row ONCE into wave-private LDS and unpacks each Q8 block ONCE per chunk of <= 8 pairs.
// Grid: dim3(B * K, D / 4).
__global__ void __launch_bounds__(128) k_dfly_b6_moe_dn_grouped(int dn_fmt, const uint8_t* __restrict__ dn_w,
                                                                const float* __restrict__ h_in,
                                                                const float* __restrict__ topk_w,
                                                                const int* __restrict__ cnt, const int* __restrict__ off,
                                                                const int* __restrict__ pairs, const int* __restrict__ active,
                                                                const int* __restrict__ nact, float* __restrict__ pair_out) {
    if ((int)blockIdx.x >= *nact) return;
    const int e = active[blockIdx.x];
    const int n = cnt[e];
    if (n <= 0) return;
    const int base = off[e];
    const int dn_bb = gguf_block_bytes_for_fmt(dn_fmt), dn_be = gguf_block_elems_for_fmt(dn_fmt);
    if (dn_bb <= 0) return;
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.y * 4 + wave;
    if (row >= DFLY_B6_MOE_D) return;
    const size_t dn_rb = (size_t)(DFLY_B6_MOE_D / dn_be) * (size_t)dn_bb;
    const size_t dn_eb = dn_rb * (size_t)DFLY_B6_MOE_D;
    const uint8_t* dr = dn_w + (size_t)e * dn_eb + (size_t)row * dn_rb;
    const bool h_aligned = (((uintptr_t)h_in & 15u) == 0u);
    if (dn_fmt == FMT_Q8_0 || dn_fmt == FMT_Q8_0_ROCMFPX) {
        __shared__ __attribute__((aligned(16))) uint32_t sd[4][104 * 4];
        const uint32_t md = (uint32_t)((uintptr_t)dr & 15u);
        const uint4* dp4 = reinterpret_cast<const uint4*>(dr - md);
        uint4* dd4 = reinterpret_cast<uint4*>(sd[wave]);
        const int nd = ((int)md + (int)dn_rb + 15) >> 4;
        for (int j = lane; j < nd; j += 32) dd4[j] = dp4[j];
        skd::hy4_wave_barrier();
        const int ib_lane = lane >> 2;
        const int sub = lane & 3;
        const uint32_t* d32 = sd[wave];
        if (n == 1) {
            const int pid = pairs[base];
            const float* hp = h_in + (size_t)pid * DFLY_B6_MOE_D;
            float yv = 0.0f;
            for (int ib = ib_lane; ib < (DFLY_B6_MOE_D >> 5); ib += 8) {
                float w[8], d = 0.0f;
                if (dn_fmt == FMT_Q8_0) skd::gguf_unpack_8_f32<FMT_Q8_0>(d32, md + (uint32_t)(ib * 34), sub, w, d);
                else skd::gguf_unpack_8_f32<FMT_Q8_0_ROCMFPX>(d32, md + (uint32_t)(ib * 33), sub, w, d);
                float4 h0, h1;
                skd::fp4_load_f4_pair(hp + (ib << 5) + sub * 8, h_aligned, h0, h1);
                const float bsum = w[0] * h0.x + w[1] * h0.y + w[2] * h0.z + w[3] * h0.w
                                 + w[4] * h1.x + w[5] * h1.y + w[6] * h1.z + w[7] * h1.w;
                yv += d * bsum;
            }
#pragma unroll
            for (int off_s = 16; off_s > 0; off_s >>= 1) yv += __shfl_xor(yv, off_s, 32);
            if (lane == 0) pair_out[(size_t)pid * DFLY_B6_MOE_D + row] = skd::hy4_fmul_rn(topk_w[pid], yv);
            return;
        }
        // n > 1: unpack each Q8 block ONCE and reuse across all mcnt pairs sharing expert e!
        for (int m0 = 0; m0 < n; m0 += 8) {
            const int mcnt = (n - m0) < 8 ? (n - m0) : 8;
            int pids[8];
            float acc[8] = {};
            for (int mm = 0; mm < mcnt; ++mm) pids[mm] = pairs[base + m0 + mm];
            for (int ib = ib_lane; ib < (DFLY_B6_MOE_D >> 5); ib += 8) {
                float w[8], d = 0.0f;
                if (dn_fmt == FMT_Q8_0) skd::gguf_unpack_8_f32<FMT_Q8_0>(d32, md + (uint32_t)(ib * 34), sub, w, d);
                else skd::gguf_unpack_8_f32<FMT_Q8_0_ROCMFPX>(d32, md + (uint32_t)(ib * 33), sub, w, d);
                const int hoff = (ib << 5) + sub * 8;
                for (int mm = 0; mm < mcnt; ++mm) {
                    float4 h0, h1;
                    skd::fp4_load_f4_pair(h_in + (size_t)pids[mm] * DFLY_B6_MOE_D + hoff, h_aligned, h0, h1);
                    const float bsum = w[0] * h0.x + w[1] * h0.y + w[2] * h0.z + w[3] * h0.w
                                     + w[4] * h1.x + w[5] * h1.y + w[6] * h1.z + w[7] * h1.w;
                    acc[mm] += d * bsum;
                }
            }
            for (int mm = 0; mm < mcnt; ++mm) {
                float yv = acc[mm];
#pragma unroll
                for (int off_s = 16; off_s > 0; off_s >>= 1) yv += __shfl_xor(yv, off_s, 32);
                if (lane == 0) {
                    const int pid = pids[mm];
                    pair_out[(size_t)pid * DFLY_B6_MOE_D + row] = skd::hy4_fmul_rn(topk_w[pid], yv);
                }
            }
        }
        return;
    }
    for (int mi = 0; mi < n; ++mi) {
        const int pid = pairs[base + mi];
        const float* hp = h_in + (size_t)pid * DFLY_B6_MOE_D;
        float yv = 0.0f;
        for (int i = lane; i < DFLY_B6_MOE_D; i += 32) yv += gguf_decode_weight_elem(dn_fmt, dr, i, 1.0f) * hp[i];
#pragma unroll
        for (int off_s = 16; off_s > 0; off_s >>= 1) yv += __shfl_xor(yv, off_s, 32);
        if (lane == 0) pair_out[(size_t)pid * DFLY_B6_MOE_D + row] = skd::hy4_fmul_rn(topk_w[pid], yv);
    }
}

// Deterministic fixed slot-order (0..K-1) reduction directly into __half z_out_h[B][D] (eliminates k_f2h launch & round-trip).
__global__ void __launch_bounds__(256) k_dfly_b6_moe_reduce_pairs_h(const float* __restrict__ pair_out,
                                                                     const int32_t* __restrict__ topk_idx,
                                                                     __half* __restrict__ z_out_h, int B, int K) {
    const int m = blockIdx.x;
    if (m >= B) return;
    const int idx = blockIdx.y * 256 + threadIdx.x;
    if (idx >= DFLY_B6_MOE_D) return;
    float acc = 0.0f;
    for (int s = 0; s < K; ++s) {
        const int p = m * K + s;
        const int e = topk_idx[p];
        if ((unsigned)e >= (unsigned)DFLY_B6_E) continue;
        acc = skd::hy4_fadd_rn(acc, pair_out[(size_t)p * DFLY_B6_MOE_D + idx]);
    }
    z_out_h[(size_t)m * DFLY_B6_MOE_D + idx] = __float2half(acc);
}

// Parallel vectorized DFly2-B6 3D stacked GGUF MoE gate+up (gate_up_proj [E, 2*D, D]) with clamped SwiGLU.
// For Q8_0 (34 B/blk, 1632 B/row): wave32-coalesced uint4 load of the full row into wave-private LDS + wave_barrier!
// Grid: dim3(B * K, D / 4) -> 18 * 384 = 6912 workgroups at B=6, K=3.
__global__ void __launch_bounds__(128) k_dfly_b6_moe_gu(int gu_fmt, const uint8_t* __restrict__ gu_w,
                                                        const __half* __restrict__ z,
                                                        const int32_t* __restrict__ topk_idx,
                                                        float* __restrict__ h_out,
                                                        int B, int K, float swiglu_limit) {
    const int p = blockIdx.x;
    if (p >= B * K) return;
    const int m = p / K;
    const int e = topk_idx[p];
    if ((unsigned)e >= (unsigned)DFLY_B6_E) return;
    const int gu_bb = gguf_block_bytes_for_fmt(gu_fmt), gu_be = gguf_block_elems_for_fmt(gu_fmt);
    if (gu_bb <= 0) return;
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.y * 4 + wave;
    if (row >= DFLY_B6_MOE_D) return;
    const size_t gu_rb = (size_t)(DFLY_B6_MOE_D / gu_be) * (size_t)gu_bb;
    const size_t gu_eb = gu_rb * (size_t)(2 * DFLY_B6_MOE_D);
    const uint8_t* gr = gu_w + (size_t)e * gu_eb + (size_t)row * gu_rb;
    const uint8_t* ur = gr + (size_t)DFLY_B6_MOE_D * gu_rb;
    const __half* zm = z + (size_t)m * DFLY_B6_MOE_D;
    float gv = 0.0f, uv = 0.0f;
    if (gu_fmt == FMT_Q8_0) {
        __shared__ __attribute__((aligned(16))) uint32_t sg[4][106 * 4];
        __shared__ __attribute__((aligned(16))) uint32_t su[4][106 * 4];
        const uint32_t mg = (uint32_t)((uintptr_t)gr & 15u);
        const uint32_t mu = (uint32_t)((uintptr_t)ur & 15u);
        const uint4* gp4 = reinterpret_cast<const uint4*>(gr - mg);
        const uint4* up4 = reinterpret_cast<const uint4*>(ur - mu);
        uint4* dg4 = reinterpret_cast<uint4*>(sg[wave]);
        uint4* du4 = reinterpret_cast<uint4*>(su[wave]);
        const int ng = ((int)mg + (int)gu_rb + 15) >> 4;
        const int nu = ((int)mu + (int)gu_rb + 15) >> 4;
        for (int j = lane; j < ng; j += 32) dg4[j] = gp4[j];
        for (int j = lane; j < nu; j += 32) du4[j] = up4[j];
        skd::hy4_wave_barrier();
        const int ib_lane = lane >> 2;
        const int sub = lane & 3;
        const bool z_aligned = (((uintptr_t)zm & 15u) == 0u);
        const uint8_t* gb = reinterpret_cast<const uint8_t*>(sg[wave]) + mg;
        const uint8_t* ub = reinterpret_cast<const uint8_t*>(su[wave]) + mu;
        for (int ib = ib_lane; ib < (DFLY_B6_MOE_D >> 5); ib += 8) {
            uint32_t wgp[4], wup[4];
            float dg = 0.0f, du = 0.0f;
            dfly_b6_q8_unpack8_h2(gb + (size_t)ib * 34u, sub, wgp, dg);
            dfly_b6_q8_unpack8_h2(ub + (size_t)ib * 34u, sub, wup, du);
            const uint4 xv = skd::fp4_load_h4(zm + (ib << 5) + sub * 8, z_aligned);
            float pg = h2_dot_f32(wgp[0], xv.x, 0.f);
            pg = h2_dot_f32(wgp[1], xv.y, pg);
            pg = h2_dot_f32(wgp[2], xv.z, pg);
            pg = h2_dot_f32(wgp[3], xv.w, pg);
            float pu = h2_dot_f32(wup[0], xv.x, 0.f);
            pu = h2_dot_f32(wup[1], xv.y, pu);
            pu = h2_dot_f32(wup[2], xv.z, pu);
            pu = h2_dot_f32(wup[3], xv.w, pu);
            gv += dg * pg;
            uv += du * pu;
        }
    } else {
        for (int i = lane; i < DFLY_B6_MOE_D; i += 32) {
            const float xv = __half2float(zm[i]);
            gv += gguf_decode_weight_elem(gu_fmt, gr, i, 1.0f) * xv;
            uv += gguf_decode_weight_elem(gu_fmt, ur, i, 1.0f) * xv;
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        gv += __shfl_xor(gv, off, 32);
        uv += __shfl_xor(uv, off, 32);
    }
    if (lane == 0) {
        float sil = gv / (1.0f + expf(-gv));
        if (sil > swiglu_limit) sil = swiglu_limit;
        if (uv > swiglu_limit) uv = swiglu_limit;
        if (uv < -swiglu_limit) uv = -swiglu_limit;
        h_out[(size_t)p * DFLY_B6_MOE_D + row] = sil * uv;
    }
}

// Parallel vectorized DFly2-B6 3D stacked GGUF MoE down+reduce (down_proj [E, D, D]).
// For Q8_0 (34 B/blk, 1632 B/row): wave32-coalesced uint4 load of the full row into wave-private LDS + wave_barrier!
// Grid: dim3(D / 4, B) -> 384 * 6 = 2304 workgroups at B=6 (deterministic slot order 0..K-1).
__global__ void __launch_bounds__(128) k_dfly_b6_moe_dn_reduce(int dn_fmt, const uint8_t* __restrict__ dn_w,
                                                               const float* __restrict__ h_in,
                                                               const int32_t* __restrict__ topk_idx,
                                                               const float* __restrict__ topk_w,
                                                               float* __restrict__ z_out,
                                                               int B, int K) {
    const int m = blockIdx.y;
    if (m >= B) return;
    const int dn_bb = gguf_block_bytes_for_fmt(dn_fmt), dn_be = gguf_block_elems_for_fmt(dn_fmt);
    if (dn_bb <= 0) return;
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + wave;
    if (row >= DFLY_B6_MOE_D) return;
    const size_t dn_rb = (size_t)(DFLY_B6_MOE_D / dn_be) * (size_t)dn_bb;
    const size_t dn_eb = dn_rb * (size_t)DFLY_B6_MOE_D;
    const bool h_aligned = (((uintptr_t)h_in & 15u) == 0u);
    __shared__ __attribute__((aligned(16))) uint32_t sd[4][106 * 4];
    float acc = 0.0f;
    for (int s = 0; s < K; ++s) {
        const int p = m * K + s;
        const int e = topk_idx[p];
        if ((unsigned)e >= (unsigned)DFLY_B6_E) continue;
        const float wt = topk_w[p];
        const uint8_t* dr = dn_w + (size_t)e * dn_eb + (size_t)row * dn_rb;
        const float* hp = h_in + (size_t)p * DFLY_B6_MOE_D;
        float yv = 0.0f;
        if (dn_fmt == FMT_Q8_0) {
            const uint32_t md = (uint32_t)((uintptr_t)dr & 15u);
            const uint4* dp4 = reinterpret_cast<const uint4*>(dr - md);
            uint4* dd4 = reinterpret_cast<uint4*>(sd[wave]);
            const int nd = ((int)md + (int)dn_rb + 15) >> 4;
            for (int j = lane; j < nd; j += 32) dd4[j] = dp4[j];
            skd::hy4_wave_barrier();
            const uint8_t* db = reinterpret_cast<const uint8_t*>(sd[wave]) + md;
            const int ib_lane = lane >> 2;
            const int sub = lane & 3;
            for (int ib = ib_lane; ib < (DFLY_B6_MOE_D >> 5); ib += 8) {
                float w[8], d = 0.0f;
                dfly_b6_q8_unpack8_f32(db + (size_t)ib * 34u, sub, w, d);
                float4 h0, h1;
                skd::fp4_load_f4_pair(hp + (ib << 5) + sub * 8, h_aligned, h0, h1);
                const float bsum = w[0] * h0.x + w[1] * h0.y + w[2] * h0.z + w[3] * h0.w
                                 + w[4] * h1.x + w[5] * h1.y + w[6] * h1.z + w[7] * h1.w;
                yv += d * bsum;
            }
            skd::hy4_wave_barrier();
        } else {
            for (int i = lane; i < DFLY_B6_MOE_D; i += 32) yv += gguf_decode_weight_elem(dn_fmt, dr, i, 1.0f) * hp[i];
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) yv += __shfl_xor(yv, off, 32);
        if (lane == 0) acc += wt * yv;
    }
    if (lane == 0) z_out[(size_t)m * DFLY_B6_MOE_D + row] = acc;
}

// h = Hf + D_mlp + D_attn ; hc_h = half(h) ; *conf = default_conf (hy4_angelspec_draft has no trained confidence_head).
__global__ void k_dfly_b6_corr_add(const float* __restrict__ Hf, const float* __restrict__ D_mlp,
                                   const float* __restrict__ D_attn, __half* __restrict__ hc_h,
                                   float* __restrict__ conf, float default_conf) {
    for (int i = threadIdx.x; i < HID; i += blockDim.x) {
        hc_h[i] = __float2half(Hf[i] + D_mlp[i] + D_attn[i]);
    }
    if (threadIdx.x == 0 && conf) *conf = default_conf;
}

// out[m] = rms(a[m] + b[m]) * w + H[m]  (sandwich norm residual for MoE + shared expert output)
__global__ void k_dfly_b6_add_rms_resid(const float* __restrict__ a, const float* __restrict__ b,
                                        const float* __restrict__ w, float* __restrict__ H, float eps) {
    __shared__ float sh[32];
    const size_t o = (size_t)blockIdx.x * HID;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < HID; i += blockDim.x) {
        const float v = a[o + i] + b[o + i];
        ss += v * v;
    }
    ss = block_sum(ss, sh);
    const float inv = rsqrtf(ss / HID + eps);
    for (int i = threadIdx.x; i < HID; i += blockDim.x) {
        const float v = a[o + i] + b[o + i];
        H[o + i] += v * inv * w[i];
    }
}

// out[0:3072) = rms(a) * wa, out[3072:6144) = rms(b) * wb ; one block of 256 threads
__global__ void k_dfly_cat2(const float* __restrict__ a, const float* __restrict__ wa, const float* __restrict__ b, const float* __restrict__ wb, __half* __restrict__ out, float eps) {
    __shared__ float sh[32];
    float sa = 0, sb = 0;
    for (int i = threadIdx.x; i < HID; i += blockDim.x) {
        sa += a[i] * a[i];
        sb += b[i] * b[i];
    }
    sa = block_sum(sa, sh);
    sb = block_sum(sb, sh);
    const float ia = rsqrtf(sa / HID + eps), ib = rsqrtf(sb / HID + eps);
    for (int i = threadIdx.x; i < HID; i += blockDim.x) {
        out[i] = __float2half(a[i] * ia * wa[i]);
        out[HID + i] = __float2half(b[i] * ib * wb[i]);
    }
}

// h0[i] += gate[i] * f[i]
__global__ void k_dfly_fuse(float* __restrict__ h0, const float* __restrict__ gate, const float* __restrict__ f) {
    for (int i = threadIdx.x; i < HID; i += blockDim.x) h0[i] += gate[i] * f[i];
}

// H[row] += rms(o[row]) * w   (blockDim 256)
__global__ void k_dfly_rms_resid(const float* __restrict__ o, const float* __restrict__ w, float* __restrict__ H, float eps) {
    __shared__ float sh[32];
    const float* x = o + (size_t)blockIdx.x * HID;
    float ss = 0;
    for (int i = threadIdx.x; i < HID; i += blockDim.x) ss += x[i] * x[i];
    ss = block_sum(ss, sh);
    const float inv = rsqrtf(ss / HID + eps);
    float* h = H + (size_t)blockIdx.x * HID;
    for (int i = threadIdx.x; i < HID; i += blockDim.x) h[i] += x[i] * inv * w[i];
}

// h = Hf + D ; hc_h = half(h) ; conf = sigmoid(dot(cw, h) + cb)    (one block of 256)
__global__ void k_dfly_corr(const float* __restrict__ Hf, const float* __restrict__ D, const float* __restrict__ cw, const float* __restrict__ cb, __half* __restrict__ hc_h,
                            float* __restrict__ conf) {
    __shared__ float sh[32];
    float dot = 0;
    for (int i = threadIdx.x; i < HID; i += blockDim.x) {
        const float v = Hf[i] + D[i];
        hc_h[i] = __float2half(v);
        dot += v * cw[i];
    }
    dot = block_sum(dot, sh);
    if (threadIdx.x == 0) *conf = 1.0f / (1.0f + expf(-(dot + cb[0])));
}

__global__ void k_dfly_h2f(const __half* __restrict__ in, float* __restrict__ out, int n) {
    for (int i = threadIdx.x; i < n; i += blockDim.x) out[i] = __half2float(in[i]);
}

// per-slot key lists: slot j sees the context list (n entries, ckeys[0..n)) followed by its own slots a..a+j
__global__ void k_dfly_lists(const int32_t* __restrict__ ckeys, const int32_t* __restrict__ cnk, int a, int32_t* __restrict__ dlist, int32_t* __restrict__ dnk, int lstride) {
    const int j = blockIdx.x;
    const int n = cnk[0];
    int32_t* l = dlist + (size_t)j * lstride;
    for (int i = threadIdx.x; i < n; i += blockDim.x) l[i] = ckeys[i];
    for (int i = threadIdx.x; i <= j; i += blockDim.x) l[n + i] = a + i;
    if (threadIdx.x == 0) dnk[j] = n + j + 1;
}
__global__ void k_dfly_lists_d(const int32_t* __restrict__ ckeys_base, const int32_t* __restrict__ cnk_base, int index_topk, const int* __restrict__ a_dev, const int* __restrict__ row_dev,
                               int32_t* __restrict__ dlist, int32_t* __restrict__ dnk, int lstride) {
    const int j = blockIdx.x;
    const int a = *a_dev;
    const int row = *row_dev;
    const int n = cnk_base[row];
    const int32_t* ck = ckeys_base + (size_t)row * index_topk;
    int32_t* l = dlist + (size_t)j * lstride;
    for (int i = threadIdx.x; i < n; i += blockDim.x) l[i] = ck[i];
    for (int i = threadIdx.x; i <= j; i += blockDim.x) l[n + i] = a + i;
    if (threadIdx.x == 0) dnk[j] = n + j + 1;
}

// argmax of each logits row [n][V] -> out[n]
__global__ void k_argmax_rows(const float* __restrict__ logits, int V, int32_t* __restrict__ out) {
    __shared__ float sv[32];
    __shared__ int si[32];
    const float* lg = logits + (size_t)blockIdx.x * V;
    float bv = -3.0e38f;
    int bi = 0;
    for (int i = threadIdx.x; i < V; i += blockDim.x)
        if (lg[i] > bv) { bv = lg[i]; bi = i; }
    for (int o = 16; o > 0; o >>= 1) {
        float ov = __shfl_xor(bv, o);
        int oi = __shfl_xor(bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if ((threadIdx.x & 31) == 0) { sv[threadIdx.x >> 5] = bv; si[threadIdx.x >> 5] = bi; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float b2 = sv[0]; int i2 = si[0];
        for (int q = 1; q < (int)(blockDim.x >> 5); ++q)
            if (sv[q] > b2 || (sv[q] == b2 && si[q] < i2)) { b2 = sv[q]; i2 = si[q]; }
        out[blockIdx.x] = i2;
    }
}

// ---- reduced-vocabulary chain: candidate ids = the top-N of the base logits lm_head(final_norm(H)[j]); the chain scores only those rows with the corrected hidden state.
__device__ __forceinline__ uint32_t dfly_f2key(float f) {
    uint32_t b = __float_as_uint(f);
    return b ^ ((b >> 31) ? 0xFFFFFFFFu : 0x80000000u);
}
// top-N ids of one logits row (block of 1024): 4-pass MSB-first 8-bit radix select (8x faster than 33-round binary search), then emit all > thr followed by == thr up to N
__global__ void __launch_bounds__(1024) k_dfly_topn(const float* __restrict__ logits, int V, int N, int32_t* __restrict__ cand) {
    __shared__ int hist[256];
    __shared__ uint32_t prefix_s;
    __shared__ int need_s;
    __shared__ int cnt;
    __shared__ uint32_t thr_s;
    const float* lg = logits + (size_t)blockIdx.x * V;
    int32_t* out = cand + (size_t)blockIdx.x * N;
    if (threadIdx.x == 0) { prefix_s = 0; need_s = N; }
    __syncthreads();
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - 8 * pass;
        if (threadIdx.x < 256) hist[threadIdx.x] = 0;
        __syncthreads();
        const uint32_t pre = prefix_s;
        for (int i = threadIdx.x; i < V; i += 1024) {
            const uint32_t k = dfly_f2key(lg[i]);
            if (pass == 0 || (k >> (shift + 8)) == (pre >> (shift + 8))) atomicAdd(&hist[(k >> shift) & 255u], 1);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            int acc = 0, d = 255;
            const int need = need_s;
            for (; d > 0; --d) {
                if (acc + hist[d] >= need) break;
                acc += hist[d];
            }
            need_s = need - acc;
            prefix_s = pre | ((uint32_t)d << shift);
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) { thr_s = prefix_s; cnt = 0; }
    __syncthreads();
    const uint32_t thr = thr_s;
    for (int i = threadIdx.x; i < V; i += 1024) {
        if (dfly_f2key(lg[i]) > thr) {
            const int s = atomicAdd(&cnt, 1);
            if (s < N) out[s] = i;
        }
    }
    __syncthreads();
    if (cnt < N) {
        for (int i = threadIdx.x; i < V; i += 1024) {
            if (dfly_f2key(lg[i]) == thr) {
                const int s = atomicAdd(&cnt, 1);
                if (s < N) out[s] = i;
            }
        }
    }
}

// score[k] = lm_head row cand[k] . h   (lm_head S8_K [V][3072], row = 12 super-blocks of 262 B); 8 waves per block share h[3072] in LDS (6 KB) + packed fdot2
__global__ void __launch_bounds__(256) k_dfly_cand_score(const uint8_t* __restrict__ W, const int32_t* __restrict__ cand, const __half* __restrict__ h, float* __restrict__ score, int N) {
    __shared__ __align__(16) uint4 sh[384];
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const uint4* h4 = reinterpret_cast<const uint4*>(h);
    for (int i = tid; i < 384; i += 256) sh[i] = h4[i];
    __syncthreads();
    const int k = blockIdx.x * 8 + wave;
    if (k >= N) return;
    const uint8_t* row = W + (size_t)cand[k] * 12 * 262;
    const uint32_t mag = h2_splat(1152.0f);
    float acc = 0.f;
#pragma unroll 4
    for (int sb = 0; sb < 12; ++sb) {
        const uint8_t* blk = row + sb * 262;
        uint16_t dbits;
        memcpy(&dbits, blk, 2);
        const float eff = __half2float(__ushort_as_half(dbits)) * ((float)blk[2 + (lane >> 3)] * (1.0f / 255.0f));
        uint32_t d0, d1;
        memcpy(&d0, blk + 6 + 8 * lane, 4);
        memcpy(&d1, blk + 6 + 8 * lane + 4, 4);
        const uint32_t q0 = ((d0) & 0xFFu) ^ 0x80u, q1 = ((d0 >> 8) & 0xFFu) ^ 0x80u;
        const uint32_t q2 = ((d0 >> 16) & 0xFFu) ^ 0x80u, q3 = ((d0 >> 24) & 0xFFu) ^ 0x80u;
        const uint32_t q4 = ((d1) & 0xFFu) ^ 0x80u, q5 = ((d1 >> 8) & 0xFFu) ^ 0x80u;
        const uint32_t q6 = ((d1 >> 16) & 0xFFu) ^ 0x80u, q7 = ((d1 >> 24) & 0xFFu) ^ 0x80u;
        const uint32_t w0 = h2_sub(0x64006400u | q0 | (q1 << 16), mag);
        const uint32_t w1 = h2_sub(0x64006400u | q2 | (q3 << 16), mag);
        const uint32_t w2 = h2_sub(0x64006400u | q4 | (q5 << 16), mag);
        const uint32_t w3 = h2_sub(0x64006400u | q6 | (q7 << 16), mag);
        const uint4 xv = sh[sb * 32 + lane];
        float p = h2_dot_f32(w0, xv.x, 0.f);
        p = h2_dot_f32(w1, xv.y, p);
        p = h2_dot_f32(w2, xv.z, p);
        p = h2_dot_f32(w3, xv.w, p);
        acc += eff * p;
    }
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor(acc, o);
    if (lane == 0) score[k] = acc;
}
// score[k] = lm_head row cand[k] . h   (lm_head GGUF [V][HID], block-wise fp32 dot matching k_linear_gguf + tensor_scale)
__global__ void __launch_bounds__(256) k_dfly_cand_score_gguf(int fmt, const uint8_t* __restrict__ W, int K, const int32_t* __restrict__ cand,
                                                              const __half* __restrict__ h, float* __restrict__ score, int N, float tensor_scale) {
    __shared__ __align__(16) uint4 sh[384];
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const uint4* h4 = reinterpret_cast<const uint4*>(h);
    const int n4 = K >> 3;
    for (int i = tid; i < n4 && i < 384; i += 256) sh[i] = h4[i];
    __syncthreads();
    const int k = blockIdx.x * 8 + wave;
    if (k >= N) return;
    const int bb = gguf_block_bytes_for_fmt(fmt);
    const int be = gguf_block_elems_for_fmt(fmt);
    if (bb <= 0) {
        if (lane == 0) score[k] = 0.0f;
        return;
    }
    const __half* h_sh = reinterpret_cast<const __half*>(sh);
    const uint8_t* row = W + (size_t)cand[k] * ((size_t)K / (size_t)be) * (size_t)bb;
    const uint32_t* row32 = reinterpret_cast<const uint32_t*>(row - ((uintptr_t)row & 3u));
    const uint32_t row_mis = (uint32_t)((uintptr_t)row & 3u);
    float acc = 0.f;
    if (be == 32 && (K & 31) == 0 && n4 <= 384) {
        const int nb = K >> 5;
        const int ib_lane = lane >> 2;
        const int sub = lane & 3;
        if (fmt == FMT_Q8_0) {
            for (int ib = ib_lane; ib < nb; ib += 8) {
                uint32_t wp[4]; float d = 0.f;
                skd::gguf_unpack_8_h2<FMT_Q8_0>(row32, row_mis + (uint32_t)ib * 34u, sub, wp, d);
                acc += d * skd::gguf_dot8_h2(wp, sh[ib * 4 + sub]);
            }
        } else if (fmt == FMT_Q8_0_ROCMFPX) {
            for (int ib = ib_lane; ib < nb; ib += 8) {
                uint32_t wp[4]; float d = 0.f;
                skd::gguf_unpack_8_h2<FMT_Q8_0_ROCMFPX>(row32, row_mis + (uint32_t)ib * 33u, sub, wp, d);
                acc += d * skd::gguf_dot8_h2(wp, sh[ib * 4 + sub]);
            }
        } else if (fmt == FMT_Q4_0) {
            for (int ib = ib_lane; ib < nb; ib += 8) {
                uint32_t wp[4]; float d = 0.f;
                skd::gguf_unpack_8_h2<FMT_Q4_0>(row32, row_mis + (uint32_t)ib * 18u, sub, wp, d);
                acc += d * skd::gguf_dot8_h2(wp, sh[ib * 4 + sub]);
            }
        } else if (fmt == FMT_ROCMFP4_FAST) {
            for (int ib = ib_lane; ib < nb; ib += 8) {
                uint32_t wp[4]; float d = 0.f;
                skd::gguf_unpack_8_h2<FMT_ROCMFP4_FAST>(row32, row_mis + (uint32_t)ib * 17u, sub, wp, d);
                acc += d * skd::gguf_dot8_h2(wp, sh[ib * 4 + sub]);
            }
        } else {
            for (int i = lane; i < K; i += 32) acc += gguf_decode_weight_elem(fmt, row, i, 1.0f) * __half2float(h_sh[i]);
        }
    } else {
        for (int i = lane; i < K; i += 32) acc += gguf_decode_weight_elem(fmt, row, i, 1.0f) * __half2float(h_sh[i]);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor(acc, o);
    if (lane == 0) score[k] = acc * tensor_scale;
}

__global__ void __launch_bounds__(1024) k_dfly_cand_argmax(const float* __restrict__ score, const int32_t* __restrict__ cand, int N, int32_t* __restrict__ out) {
    __shared__ float sv[32];
    __shared__ int si[32];
    float bv = -3.0e38f;
    int bi = 0x7fffffff;
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        const int id = cand[i];
        if (score[i] > bv || (score[i] == bv && id < bi)) { bv = score[i]; bi = id; }
    }
    for (int o = 16; o > 0; o >>= 1) {
        float ov = __shfl_xor(bv, o);
        int oi = __shfl_xor(bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if ((threadIdx.x & 31) == 0) { sv[threadIdx.x >> 5] = bv; si[threadIdx.x >> 5] = bi; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float b2 = sv[0]; int i2 = si[0];
        for (int q = 1; q < (int)(blockDim.x >> 5); ++q)
            if (sv[q] > b2 || (sv[q] == b2 && si[q] < i2)) { b2 = sv[q]; i2 = si[q]; }
        *out = i2;
    }
}

struct DFly2 {
    Runner& r;
    const Cfg& c;
    bool ok = false;
    bool is_b6 = false;  // true for P2b (hy4_angelspec_draft: 3L 128E top-3 MoE, 0-draft-KV, attentive_correction)
    int b6_kmax = 5;     // block_size - 1 (B6 -> 5 draft tokens)
    int rv = 0;  // reduced-vocabulary chain: candidates per slot (0 = full lm_head per slot)
    int mask_id = DFLY_MASK_ID;
    bool split_kvb[5] = {};
    bool isolate = getenv("HY4_DRAFT_ISOLATE") != nullptr;  // debug: the drafter works on private copies of the target cache layers
    int skip = getenv("HY4_DRAFT_SKIP") ? atoi(getenv("HY4_DRAFT_SKIP")) : 0;  // debug bisect: 1 skip the 5 layers, 2 skip the base-logit pass, 4 skip the chain loop
    __half* shadow[5] = {};
    // P2b ephemeral per-step scratch buffers (ZERO persistent draft KV cache!)
    __half* b6_blk_kv = nullptr;   // [DFLY_BMAX][576] ephemeral draft-block latents (reused per layer; never written to target kcache)
    __half* b6_ac_kv = nullptr;    // [DFLY_BMAX + 1][576] ephemeral attentive_correction block latents (0=anchor, u+1=tree node u)
    int32_t* d_b6_ac_chain = nullptr;  // [DFLY_BMAX + 1] device ancestor KV slot indices for current slot
    int32_t* h_b6_ac_chain = nullptr;  // [DFLY_BMAX + 1] pinned host ancestor KV slot indices
    float* b6_moe_logits = nullptr;
    float* b6_moe_w = nullptr;
    float* b6_moe_z = nullptr;
    float* b6_moe_h = nullptr;
    float* b6_moe_pair_out = nullptr;
    float* b6_moe_zout = nullptr;
    __half* b6_moe_zh = nullptr;
    __half* b6_moe_zouth = nullptr;
    __half* b6_sh_h = nullptr;
    int32_t* b6_moe_idx = nullptr;
    int* b6_moe_cnt = nullptr;
    int* b6_moe_off = nullptr;
    int* b6_moe_pairs = nullptr;
    int* b6_moe_active = nullptr;
    int* b6_moe_nact = nullptr;
    float* b6_ac_gate = nullptr;
    float* b6_ac_dn = nullptr;
    __half* b6_ac_qr = nullptr;
    __half* b6_ac_qa = nullptr;
    __half* b6_ac_ctx = nullptr;
    __half* b6_ac_o = nullptr;
    int32_t* d_cand = nullptr;
    float* d_cscore = nullptr;
    hipStream_t st;
    // device buffers
    float *H = nullptr, *Hf = nullptr, *F1 = nullptr, *F2 = nullptr, *F3 = nullptr, *F4 = nullptr, *Ec = nullptr, *Dn = nullptr, *G = nullptr, *U = nullptr, *d_conf = nullptr, *hprev_f = nullptr;
    __half *Hf_h = nullptr, *hn = nullptr, *qr_h = nullptr, *qa_h = nullptr, *ctx_h = nullptr, *o_h = nullptr, *mlp_h = nullptr, *hcin = nullptr, *act = nullptr, *hc_h = nullptr;
    __half* hprev_h = nullptr;
    int32_t *d_bids = nullptr, *d_chain = nullptr, *dlist = nullptr, *dnk = nullptr;
    int32_t *h_bids = nullptr, *h_chain = nullptr;  // pinned
    float* h_conf = nullptr;
    int32_t* h_cand = nullptr;    // pinned [DFLY_BMAX * 1024] for Tree-8 / probabilistic chain
    float* h_cscore = nullptr;    // pinned [1024]
    int32_t* d_prev_one = nullptr;
    int lstride = 0;
    LinMulti lm_attn[5], lm_mlp[5], lm_hc;
    int attn_fuse[5] = {}, mlp_fuse[5] = {};
    // stats
    double t_draft = 0;
    long n_draft = 0;
    long n_chain_evals = 0;
    long n_early_exits = 0;
#if HY4_HAS_GRAPH
    struct DevDraftArgs { int a; int row; };
    DevDraftArgs *h_dargs = nullptr, *d_dargs = nullptr;
    struct DgKey {
        int K, list_mask, s_causal, rv, kv_is_host, slots_sparse, lin_gemv_max, int8_mma, dp4a, mla_ws_gen, bb_only;
        uint64_t kv_gen;
        bool operator==(const DgKey& o) const { return std::memcmp(this, &o, sizeof(DgKey)) == 0; }
    };
    struct DgEntry {
        DgKey key;
        hy4_graph_exec_t exec = nullptr;
    };
    std::vector<DgEntry> dg_cache;
    void dg_clear() {
        for (auto& e : dg_cache) if (e.exec) (void)hy4_graph_exec_destroy(e.exec);
        dg_cache.clear();
    }
    ~DFly2() { dg_clear(); }
#endif

    explicit DFly2(Runner& rr) : r(rr), c(rr.c), st(rr.st) {}

    template <class T> T* al(size_t n) { return r.dalloc<T>(n); }
    const float* wf(const std::string& n) const { return (const float*)r.tw(n); }

    int kmax() const { return is_b6 ? b6_kmax : DFLY_KMAX; }

    int cand_n_for(const TInfo& lm) const {
        if (rv <= 0 || lm.cols() != HID) return 0;
        if (lm.fmt == FMT_S8 || is_gguf_hy4_fmt(lm.fmt) || lm.fmt == HY4_FMT_F32) return std::min(rv, 1024);
        return 0;
    }

    void launch_cand_score(const TInfo& lm, const void* lmw, const int32_t* cand_ptr, int N) {
        if (lm.fmt == FMT_S8) {
            hipLaunchKernelGGL(k_dfly_cand_score, dim3((N + 7) / 8), dim3(256), 0, st, (const uint8_t*)lmw, cand_ptr, (const __half*)hc_h, d_cscore, N);
        } else {
            hipLaunchKernelGGL(k_dfly_cand_score_gguf, dim3((N + 7) / 8), dim3(256), 0, st, lm.fmt, (const uint8_t*)lmw, (int)lm.cols(), cand_ptr, (const __half*)hc_h, d_cscore, N, lm.tensor_scale);
        }
    }

    void prep_q_layer(int d, const std::string& pa, int B, int a, const int* p0_dev) {
        if (split_kvb[d]) {
            const TInfo& tk = r.ti(pa + ".k_b_proj.weight");
            mla_prep_q_dec_gguf(st, tk.fmt, r.tw(pa + ".k_b_proj.weight"), tk.tensor_scale, F2, qa_h, B, 32, a, (float)c.theta_sparse, {}, p0_dev, nullptr);
        } else {
            const int kvfmt = r.ti(pa + ".kv_b_proj.weight").fmt;
            if (p0_dev) mla_prep_q_dec_d(st, kvfmt, r.tw(pa + ".kv_b_proj.weight"), F2, qa_h, B, 32, p0_dev, (float)c.theta_sparse);
            else mla_prep_q_dec(st, kvfmt, r.tw(pa + ".kv_b_proj.weight"), F2, qa_h, B, 32, a, (float)c.theta_sparse);
        }
    }

    void vup_layer(int d, const std::string& pa, int B) {
        if (split_kvb[d]) {
            const TInfo& tv = r.ti(pa + ".v_b_proj.weight");
            mla_vup_dec_gguf(st, tv.fmt, r.tw(pa + ".v_b_proj.weight"), tv.tensor_scale, ctx_h, F4, o_h, B, 32);
        } else {
            const int kvfmt = r.ti(pa + ".kv_b_proj.weight").fmt;
            mla_vup_dec(st, kvfmt, r.tw(pa + ".kv_b_proj.weight"), ctx_h, F4, o_h, B, 32);
        }
    }

    bool init_b6(std::string& err) {
        const std::string pf = "model.dfly_b6.";
        auto has = [&](const std::string& n) { return r.g.man.T.count(n) != 0; };
        const char* req_globals[] = {
            "final_norm.weight", "mtp_fusion.eh_proj.weight", "mtp_fusion.enorm.weight",
            "mtp_fusion.hnorm.weight", "mtp_fusion.gate",
            "hidden_correction.down_proj.weight", "hidden_correction.embed_norm.weight",
            "hidden_correction.gate_proj.weight", "hidden_correction.hidden_norm.weight",
            "hidden_correction.up_proj.weight",
            "hidden_correction.attention.block_gate.weight",
            "hidden_correction.attention.block_gate_bias",
            "hidden_correction.attention.block_rel_bias",
            "hidden_correction.attention.block_sink",
            "hidden_correction.attention.kv_a_layernorm.weight",
            "hidden_correction.attention.kv_b_proj.weight",
            "hidden_correction.attention.kv_in.weight",
            "hidden_correction.attention.learnable_sink_param",
            "hidden_correction.attention.o_proj.weight",
            "hidden_correction.attention.q_a_layernorm.weight",
            "hidden_correction.attention.q_b_proj.weight",
            "hidden_correction.attention.q_in.weight",
        };
        for (const char* gn : req_globals) {
            if (!has(pf + gn)) { err = "DFly2-B6 missing tensor: " + pf + gn; return false; }
        }
        for (int d = 0; d < 3; ++d) {
            const std::string p = pf + std::to_string(d) + ".";
            const char* req_blk[] = {
                "input_layernorm.weight", "post_attention_layernorm.weight",
                "self_attn.post_proj_norm.weight", "self_attn.q_a_proj.weight",
                "self_attn.q_a_layernorm.weight", "self_attn.q_b_proj.weight",
                "self_attn.kv_a_proj_with_mqa.weight", "self_attn.kv_a_layernorm.weight",
                "self_attn.kv_b_proj.weight", "self_attn.linear_gate.weight",
                "self_attn.o_proj.weight", "self_attn.learnable_sink_param",
                "mlp.combine_output_norm.weight", "mlp.expert_bias", "mlp.gate.weight",
                "mlp.experts.gate_up_proj", "mlp.experts.down_proj",
                "mlp.routed_expert_down_proj.weight", "mlp.routed_expert_up_proj.weight",
                "mlp.shared_experts.down_proj.weight", "mlp.shared_experts.gate_proj.weight",
                "mlp.shared_experts.up_proj.weight",
            };
            for (const char* bn : req_blk) {
                if (!has(p + bn)) { err = "DFly2-B6 missing tensor: " + p + bn; return false; }
            }
        }
        mask_id = r.g.dfly_mask_id;
        if (mask_id < 0 || (c.vocab > 0 && mask_id >= c.vocab)) {
            err = "DFly2-B6 mask_token_id out of vocab bounds: " + std::to_string(mask_id);
            return false;
        }
        b6_kmax = std::max(1, std::min(r.g.dfly_cfg.block_size - 1, DFLY_KMAX));
        // Reuse target index captures [33, 37, 41]; ZERO persistent draft KV cache.
        r.dfly_capture_alloc();
        const size_t B = DFLY_BMAX;
        H = al<float>(B * HID);
        Hf = al<float>(B * HID);
        F1 = al<float>(B * 16384);
        F2 = al<float>(B * 16384);
        F3 = al<float>(B * 16384);
        F4 = al<float>(B * 16384);
        Ec = al<float>(HID);
        Dn = al<float>(HID);
        G = al<float>(HID);
        U = al<float>(HID);
        d_conf = al<float>(16);
        hprev_f = al<float>(HID);
        Hf_h = al<__half>(B * HID);
        hn = al<__half>(B * HID);
        qr_h = al<__half>(B * 1024);
        qa_h = al<__half>(B * 32 * 576);
        ctx_h = al<__half>(B * 32 * 512);
        o_h = al<__half>(B * 8192);
        hcin = al<__half>(2 * HID);
        act = al<__half>(HID);
        hc_h = al<__half>(HID);
        hprev_h = al<__half>(HID);
        d_bids = al<int32_t>(16);
        d_chain = al<int32_t>(16);
        lstride = r.index_topk + 8;
        dlist = al<int32_t>((size_t)B * lstride);
        dnk = al<int32_t>(16);
        d_cand = al<int32_t>((size_t)B * 1024);
        d_cscore = al<float>(1024);
        d_prev_one = al<int32_t>(4);
        // Tiny per-step ephemeral scratch ONLY (0 persistent draft KV cache bytes).
        b6_blk_kv = al<__half>(B * 576);
        b6_ac_kv = al<__half>((B + 1) * 576);
        d_b6_ac_chain = al<int32_t>(DFLY_BMAX + 1);
        b6_moe_logits = al<float>(B * DFLY_B6_E);
        b6_moe_w = al<float>(B * DFLY_B6_TOPK);
        b6_moe_idx = al<int32_t>(B * DFLY_B6_TOPK);
        b6_moe_z = al<float>(B * DFLY_B6_MOE_D);
        b6_moe_h = al<float>(B * DFLY_B6_TOPK * DFLY_B6_MOE_D);
        b6_moe_pair_out = al<float>(B * DFLY_B6_TOPK * DFLY_B6_MOE_D);
        b6_moe_zout = al<float>(B * DFLY_B6_MOE_D);
        b6_moe_zh = al<__half>(B * DFLY_B6_MOE_D);
        b6_moe_zouth = al<__half>(B * DFLY_B6_MOE_D);
        b6_sh_h = al<__half>(B * DFLY_B6_MOE_D);
        b6_moe_cnt = al<int>(DFLY_B6_E);
        b6_moe_off = al<int>(DFLY_B6_E + 1);
        b6_moe_pairs = al<int>(B * DFLY_B6_TOPK);
        b6_moe_active = al<int>(B * DFLY_B6_TOPK);
        b6_moe_nact = al<int>(1);
        b6_ac_gate = al<float>(64);
        b6_ac_dn = al<float>(HID);
        b6_ac_qr = al<__half>(1024);
        b6_ac_qa = al<__half>(32 * 576);
        b6_ac_ctx = al<__half>(32 * 512);
        b6_ac_o = al<__half>(8192);
        HCK(hipHostMalloc((void**)&h_bids, 64, hipHostMallocDefault));
        HCK(hipHostMalloc((void**)&h_chain, 64, hipHostMallocDefault));
        HCK(hipHostMalloc((void**)&h_conf, 64, hipHostMallocDefault));
        HCK(hipHostMalloc((void**)&h_cand, (size_t)B * 1024 * 4, hipHostMallocDefault));
        HCK(hipHostMalloc((void**)&h_cscore, (size_t)1024 * 4, hipHostMallocDefault));
        HCK(hipHostMalloc((void**)&h_b6_ac_chain, (size_t)(DFLY_BMAX + 1) * 4, hipHostMallocDefault));
        is_b6 = true;
        ok = true;
        fprintf(stderr, "[dfly-b6] initialized 3L 128E top-3 MoE drafter (block_size=%d, mask_id=%d, draft_kv=0, attentive_correction=gated/hidden_embed)\n",
                r.g.dfly_cfg.block_size, mask_id);
        return true;
    }

    bool init(std::string& err) {
        if (r.g.dfly_is_b6 || r.g.man.T.count("model.dfly_b6.0.self_attn.q_a_proj.weight") != 0) {
            return init_b6(err);
        }
        const std::string pf = "model.dfly_layers.";
        auto has = [&](const std::string& n) { return r.g.man.T.count(n) != 0; };
        if (!has(pf + "0.self_attn.q_a_proj.weight")) {
            err = "this model has no DFly2 drafter tensors (pass --dfly-override hy4-flash_dfly_Q8_0.gguf)";
            return false;
        }
        const char* req_globals[] = {
            "final_norm.weight", "mtp_fusion.eh_proj.weight", "mtp_fusion.enorm.weight",
            "mtp_fusion.hnorm.weight", "mtp_fusion.gate", "hidden_correction.down_proj.weight",
            "hidden_correction.gate_proj.weight", "hidden_correction.up_proj.weight",
            "hidden_correction.embed_norm.weight", "hidden_correction.hidden_norm.weight",
            "confidence_head.proj.weight", "confidence_head.proj.bias",
        };
        for (const char* gn : req_globals) {
            if (!has(pf + gn)) { err = "DFly2 missing tensor: " + pf + gn; return false; }
        }
        for (int d = 0; d < 5; ++d) {
            const std::string p = pf + std::to_string(d) + ".";
            const char* req_blk[] = {
                "input_layernorm.weight", "post_attention_layernorm.weight",
                "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight",
                "self_attn.q_a_proj.weight", "self_attn.q_a_layernorm.weight", "self_attn.q_b_proj.weight",
                "self_attn.kv_a_proj_with_mqa.weight", "self_attn.kv_a_layernorm.weight",
                "self_attn.o_proj.weight", "self_attn.linear_gate.weight",
                "self_attn.post_proj_norm.weight", "self_attn.learnable_sink_param",
            };
            for (const char* bn : req_blk) {
                if (!has(p + bn)) { err = "DFly2 missing tensor: " + p + bn; return false; }
            }
            const bool has_split = has(p + "self_attn.k_b_proj.weight") && has(p + "self_attn.v_b_proj.weight");
            const bool has_fused = has(p + "self_attn.kv_b_proj.weight");
            if (!has_split && !has_fused) {
                err = "DFly2 layer " + std::to_string(d) + " missing kv_b_proj (or split k_b_proj + v_b_proj)";
                return false;
            }
            split_kvb[d] = has_split;
        }
        mask_id = r.g.dfly_mask_id;
        if (mask_id < 0 || (c.vocab > 0 && mask_id >= c.vocab)) {
            err = "DFly2 mask_token_id out of vocab bounds: " + std::to_string(mask_id);
            return false;
        }
        r.dfly_capture_alloc();
        const size_t B = DFLY_BMAX;
        H = al<float>(B * HID);
        Hf = al<float>(B * HID);
        F1 = al<float>(B * 16384);
        F2 = al<float>(B * 16384);
        F3 = al<float>(B * 16384);
        F4 = al<float>(B * 16384);
        Ec = al<float>(HID);
        Dn = al<float>(HID);
        G = al<float>(HID);
        U = al<float>(HID);
        d_conf = al<float>(16);
        hprev_f = al<float>(HID);
        Hf_h = al<__half>(B * HID);
        hn = al<__half>(B * HID);
        qr_h = al<__half>(B * 1024);
        qa_h = al<__half>(B * 32 * 576);
        ctx_h = al<__half>(B * 32 * 512);
        o_h = al<__half>(B * 8192);
        mlp_h = al<__half>(B * 9216);
        hcin = al<__half>(2 * HID);
        act = al<__half>(HID);
        hc_h = al<__half>(HID);
        hprev_h = al<__half>(HID);
        d_bids = al<int32_t>(16);
        d_chain = al<int32_t>(16);
        lstride = r.index_topk + 8;
        dlist = al<int32_t>((size_t)B * lstride);
        dnk = al<int32_t>(16);
        d_cand = al<int32_t>((size_t)B * 1024);
        d_cscore = al<float>(1024);
        d_prev_one = al<int32_t>(4);
        HCK(hipHostMalloc((void**)&h_bids, 64, hipHostMallocDefault));
        HCK(hipHostMalloc((void**)&h_chain, 64, hipHostMallocDefault));
        HCK(hipHostMalloc((void**)&h_conf, 64, hipHostMallocDefault));
        HCK(hipHostMalloc((void**)&h_cand, (size_t)B * 1024 * 4, hipHostMallocDefault));
        HCK(hipHostMalloc((void**)&h_cscore, (size_t)1024 * 4, hipHostMallocDefault));
#if HY4_HAS_GRAPH
        HCK(hipHostMalloc((void**)&h_dargs, sizeof(DevDraftArgs), hipHostMallocDefault));
        d_dargs = al<DevDraftArgs>(1);
#endif
        // build LinMulti tables for drafter layers + hidden_correction (fused kernels are .strata S_K only)
        for (int d = 0; d < 5; ++d) {
            const std::string pa = pf + std::to_string(d) + ".self_attn";
            const TInfo& tq = r.ti(pa + ".q_a_proj.weight");
            const TInfo& tk = r.ti(pa + ".kv_a_proj_with_mqa.weight");
            const TInfo& tg = r.ti(pa + ".linear_gate.weight");
            if (tq.fmt != FMT_Q8ROW && !is_gguf_hy4_fmt(tq.fmt) && tq.fmt != HY4_FMT_F32 &&
                tq.fmt == tk.fmt && tq.cols() == HID && tk.cols() == HID) {
                if (tg.fmt == tq.fmt && tg.cols() == HID) {
                    const void* W[3] = {r.tw(pa + ".q_a_proj.weight"), r.tw(pa + ".kv_a_proj_with_mqa.weight"), r.tw(pa + ".linear_gate.weight")};
                    float* Y[3] = {F1, F3, F4};
                    int N[3] = {(int)tq.rows(), (int)tk.rows(), (int)tg.rows()};
                    lm_attn[d] = linear_multi_build(tq.fmt, HID, 3, W, Y, N);
                    if (lm_attn[d].d_jobs) attn_fuse[d] = 3;
                } else {
                    const void* W[2] = {r.tw(pa + ".q_a_proj.weight"), r.tw(pa + ".kv_a_proj_with_mqa.weight")};
                    float* Y[2] = {F1, F3};
                    int N[2] = {(int)tq.rows(), (int)tk.rows()};
                    lm_attn[d] = linear_multi_build(tq.fmt, HID, 2, W, Y, N);
                    if (lm_attn[d].d_jobs) attn_fuse[d] = 2;
                }
            }
            const std::string pm = pf + std::to_string(d) + ".mlp";
            const TInfo& t0 = r.ti(pm + ".gate_proj.weight");
            const TInfo& t1 = r.ti(pm + ".up_proj.weight");
            if (t0.fmt != FMT_Q8ROW && !is_gguf_hy4_fmt(t0.fmt) && t0.fmt != HY4_FMT_F32 &&
                t0.fmt == t1.fmt && t0.cols() == HID && t1.cols() == HID) {
                const void* W[2] = {r.tw(pm + ".gate_proj.weight"), r.tw(pm + ".up_proj.weight")};
                float* Y[2] = {F1, F2};
                int N[2] = {(int)t0.rows(), (int)t1.rows()};
                lm_mlp[d] = linear_multi_build(t0.fmt, HID, 2, W, Y, N);
                if (lm_mlp[d].d_jobs) mlp_fuse[d] = 2;
            }
        }
        {
            const TInfo& tg = r.ti(pf + "hidden_correction.gate_proj.weight");
            const TInfo& tu = r.ti(pf + "hidden_correction.up_proj.weight");
            if (tg.fmt != FMT_Q8ROW && !is_gguf_hy4_fmt(tg.fmt) && tg.fmt != HY4_FMT_F32 &&
                tg.fmt == tu.fmt && tg.cols() == 2 * HID && tu.cols() == 2 * HID) {
                const void* W[2] = {r.tw(pf + "hidden_correction.gate_proj.weight"), r.tw(pf + "hidden_correction.up_proj.weight")};
                float* Y[2] = {G, U};
                int N[2] = {(int)tg.rows(), (int)tu.rows()};
                lm_hc = linear_multi_build(tg.fmt, 2 * HID, 2, W, Y, N);
            }
        }
        ok = true;
        return true;
    }

    // keep h_final row `row` of the last r.head() (fp16 [n][3072]) as the drafter's h_{a-1}
    void snap_h(int row) {
        HCK(hipMemcpyAsync(hprev_h, r.hfin + (size_t)row * HID, HID * sizeof(__half), hipMemcpyDeviceToDevice, st));
    }

    // can the block at anchor position a be drafted (a context list is needed for every layer above index_topk)
    bool can_draft(int a, int K) const {
        if (!ok || K < 1 || K > DFLY_KMAX) return false;
        if (is_b6 && K > b6_kmax) return false;
        if (!r.kv_ensure(a + K + 2)) return false;
        if (a + K + 1 > r.slots_sparse) return false;
        if (r.cap_p0 < 0) return false;
        const int row = a - 1 - r.cap_p0;
        if (row < 0 || row >= r.cap_rows) return false;
        return true;
    }

    // P2b backbone: run 3 MoE layers (0..2) reading target KV/index at [33,37,41] READ-ONLY (0 draft KV cache).
    bool run_block_backbone_b6(int a, int xa, int K, int& N_out) {
        if (!can_draft(a, K)) return false;
        const int B = K + 1;
        const int V = c.vocab;
        const int row = a - 1 - r.cap_p0;
        const DflyCfg& dc = r.g.dfly_cfg;
        h_bids[0] = xa;
        for (int i = 1; i <= K; ++i) h_bids[i] = mask_id;
        HCK(hipMemcpyAsync(d_bids, h_bids, B * 4, hipMemcpyHostToDevice, st));
        const std::string pf = "model.dfly_b6.";
        const TInfo& emb = r.ti("model.embed_tokens.weight");
        embed_rows(st, emb.fmt, r.tw("model.embed_tokens.weight"), (int)emb.rows(), (int)emb.cols(), d_bids, H, B, emb.tensor_scale);
        hipLaunchKernelGGL(k_dfly_h2f, dim3(1), dim3(256), 0, st, hprev_h, hprev_f, HID);
        hipLaunchKernelGGL(k_dfly_cat2, dim3(1), dim3(256), 0, st, (const float*)H, wf(pf + "mtp_fusion.enorm.weight"),
                           (const float*)hprev_f, wf(pf + "mtp_fusion.hnorm.weight"), hcin, c.rms_eps);
        r.lin(pf + "mtp_fusion.eh_proj.weight", hcin, F1, 1);
        hipLaunchKernelGGL(k_dfly_fuse, dim3(1), dim3(256), 0, st, H, wf(pf + "mtp_fusion.gate"), (const float*)F1);
        std::unique_ptr<Runner::PS> pl(new Runner::PS(&r, "dfly_b6_layers"));
        for (int d = 0; d < 3; ++d) {
            const int L = DFLY_B6_LAYERS[d];
            const int kslot = DFLY_B6_KV_SLOTS[d];
            const std::string p = pf + std::to_string(d) + ".";
            const std::string pa = p + "self_attn";
            const std::string pm = p + "mlp";
            const bool use_list = r.cap_list[kslot];
            hipLaunchKernelGGL(k_rms_rows, dim3(B), dim3(256), 0, st, (const float*)H, wf(p + "input_layernorm.weight"), (float*)nullptr, hn, HID, c.rms_eps);
            r.lin(pa + ".q_a_proj.weight", hn, F1, B);
            hipLaunchKernelGGL(k_rms_rows, dim3(B), dim3(256), 0, st, (const float*)F1, wf(pa + ".q_a_layernorm.weight"), (float*)nullptr, qr_h, c.q_lora, c.rms_eps);
            r.lin(pa + ".q_b_proj.weight", qr_h, F2, B);
            r.lin(pa + ".kv_a_proj_with_mqa.weight", hn, F3, B);
            // Ephemeral scratch KV ONLY — never writes into target r.kcache[L]!
            hipLaunchKernelGGL(k_dfly_b6_write_kv_scratch, dim3(B), dim3(256), 0, st, F3, wf(pa + ".kv_a_layernorm.weight"),
                               b6_blk_kv, B, a, (float)dc.rope_theta, dc.rms_eps);
            const TInfo& tkvb = r.ti(pa + ".kv_b_proj.weight");
            hipLaunchKernelGGL(k_dfly_b6_prep_q_fused, dim3(32, 512 / 8), dim3(256), 0, st, tkvb.fmt, (const uint8_t*)r.tw(pa + ".kv_b_proj.weight"),
                               tkvb.tensor_scale, F2, qa_h, B, 32, a, (float)dc.rope_theta);
            r.lin(pa + ".linear_gate.weight", hn, F4, B);
            const int32_t* ck_ptr = nullptr;
            const int32_t* cn_ptr = nullptr;
            if (use_list) {
                ck_ptr = (const int32_t*)(r.dkeys[kslot] + (size_t)row * r.index_topk);
                cn_ptr = (const int32_t*)(r.dnkc[kslot] + row);
            }
            hipLaunchKernelGGL(k_dfly_b6_attend_zero_kv, dim3(B, 32), dim3(256), 0, st, qa_h, r.kcache[L], r.slots_sparse,
                               ck_ptr, cn_ptr, b6_blk_kv, a, B, -1, wf(pa + ".learnable_sink_param"), ctx_h);
            hipLaunchKernelGGL(k_dfly_b6_vup_fused, dim3(32, 256 / 8), dim3(256), 0, st, tkvb.fmt, (const uint8_t*)r.tw(pa + ".kv_b_proj.weight"),
                               tkvb.tensor_scale, ctx_h, F4, o_h, B, 32);
            r.lin(pa + ".o_proj.weight", o_h, F1, B);
            hipLaunchKernelGGL(k_dfly_rms_resid, dim3(B), dim3(256), 0, st, (const float*)F1, wf(pa + ".post_proj_norm.weight"), H, c.rms_eps);
            // MoE sublayer (128E top-3 + 1 shared expert, sandwich_norm=true, swiglu_limit=10.0)
            const TInfo& tgate = r.ti(pm + ".gate.weight");
            if (tgate.fmt == HY4_FMT_F32) {
                hipLaunchKernelGGL(k_rms_rows, dim3(B), dim3(256), 0, st, (const float*)H, wf(p + "post_attention_layernorm.weight"), F1, hn, HID, c.rms_eps);
                linear_f32(st, (const float*)r.tw(pm + ".gate.weight"), (int)tgate.rows(), (int)tgate.cols(), F1, b6_moe_logits, B);
            } else {
                hipLaunchKernelGGL(k_rms_rows, dim3(B), dim3(256), 0, st, (const float*)H, wf(p + "post_attention_layernorm.weight"), (float*)nullptr, hn, HID, c.rms_eps);
                r.lin(pm + ".gate.weight", hn, b6_moe_logits, B);
            }
            hipLaunchKernelGGL(k_dfly_b6_router_topk, dim3(B), dim3(128), 0, st, b6_moe_logits, wf(pm + ".expert_bias"),
                               b6_moe_idx, b6_moe_w, DFLY_B6_E, DFLY_B6_TOPK, dc.route_norm, dc.router_scaling_factor);
            r.lin(pm + ".routed_expert_down_proj.weight", hn, b6_moe_z, B);
            hipLaunchKernelGGL(k_f2h, dim3(((size_t)B * DFLY_B6_MOE_D + 255) / 256), dim3(256), 0, st, b6_moe_z, b6_moe_zh, (size_t)B * DFLY_B6_MOE_D);
            const TInfo& tgu = r.ti(pm + ".experts.gate_up_proj");
            const TInfo& tdn = r.ti(pm + ".experts.down_proj");
            const int b6_P = B * DFLY_B6_TOPK;
            hipLaunchKernelGGL(k_dfly_b6_moe_route, dim3(1), dim3(128), 0, st, b6_moe_idx, b6_P,
                               b6_moe_cnt, b6_moe_off, b6_moe_pairs, b6_moe_active, b6_moe_nact);
            hipLaunchKernelGGL(k_dfly_b6_moe_gu_grouped, dim3(b6_P, DFLY_B6_MOE_D / 4), dim3(128), 0, st,
                               tgu.fmt, (const uint8_t*)r.tw(pm + ".experts.gate_up_proj"),
                               b6_moe_zh, b6_moe_cnt, b6_moe_off, b6_moe_pairs, b6_moe_active, b6_moe_nact,
                               b6_moe_h, DFLY_B6_TOPK, dc.swiglu_limit);
            hipLaunchKernelGGL(k_dfly_b6_moe_dn_grouped, dim3(b6_P, DFLY_B6_MOE_D / 4), dim3(128), 0, st,
                               tdn.fmt, (const uint8_t*)r.tw(pm + ".experts.down_proj"),
                               b6_moe_h, b6_moe_w, b6_moe_cnt, b6_moe_off, b6_moe_pairs, b6_moe_active, b6_moe_nact,
                               b6_moe_pair_out);
            hipLaunchKernelGGL(k_dfly_b6_moe_reduce_pairs_h, dim3(B, (DFLY_B6_MOE_D + 255) / 256), dim3(256), 0, st,
                               b6_moe_pair_out, b6_moe_idx, b6_moe_zouth, B, DFLY_B6_TOPK);
            r.lin(pm + ".routed_expert_up_proj.weight", b6_moe_zouth, F1, B);
            r.lin(pm + ".shared_experts.gate_proj.weight", hn, F2, B);
            r.lin(pm + ".shared_experts.up_proj.weight", hn, F3, B);
            const size_t ns = (size_t)B * DFLY_B6_MOE_D;
            hipLaunchKernelGGL(k_swiglu_h, dim3((ns + 255) / 256), dim3(256), 0, st, F2, F3, b6_sh_h, ns);
            r.lin(pm + ".shared_experts.down_proj.weight", b6_sh_h, F4, B);
            hipLaunchKernelGGL(k_dfly_b6_add_rms_resid, dim3(B), dim3(256), 0, st, F1, F4, wf(pm + ".combine_output_norm.weight"), H, c.rms_eps);
        }
        hipLaunchKernelGGL(k_rms_rows, dim3(B), dim3(256), 0, st, (const float*)H, wf(pf + "final_norm.weight"), Hf, Hf_h, HID, c.rms_eps);
        // Populate anchor slot 0 of ephemeral attentive_correction block KV scratch (hidden_embed for xa)
        {
            const std::string ac = pf + "hidden_correction.attention";
            embed_rows(st, emb.fmt, r.tw("model.embed_tokens.weight"), (int)emb.rows(), (int)emb.cols(), d_bids, Ec, 1, emb.tensor_scale);
            hipLaunchKernelGGL(k_dfly_cat2, dim3(1), dim3(256), 0, st, (const float*)Hf, wf(pf + "hidden_correction.hidden_norm.weight"),
                               (const float*)Ec, wf(pf + "hidden_correction.embed_norm.weight"), hcin, c.rms_eps);
            r.lin(ac + ".kv_in.weight", hcin, F3, 1);
            hipLaunchKernelGGL(k_dfly_b6_write_kv_scratch, dim3(1), dim3(256), 0, st, F3, wf(ac + ".kv_a_layernorm.weight"),
                               b6_ac_kv, 1, a, (float)dc.rope_theta, dc.rms_eps);
        }
        pl.reset();
        const TInfo& lm = r.ti("lm_head.weight");
        const int N = cand_n_for(lm);
        N_out = N;
        if (N > 0) {
            linear_h(st, lm.fmt, r.tw("lm_head.weight"), (int)lm.rows(), (int)lm.cols(), Hf_h + HID, r.logits, K, lm.tensor_scale);
            hipLaunchKernelGGL(k_dfly_topn, dim3(K), dim3(1024), 0, st, (const float*)r.logits, V, N, d_cand);
            HCK(hipMemcpyAsync(h_cand, d_cand, (size_t)K * N * 4, hipMemcpyDeviceToHost, st));
        }
        return true;
    }

    // P2b slot evaluation: hidden_correction SwiGLU + attentive_correction (gated, hidden_embed, source layer 41 + block prefix).
    // b6_ac_kv is indexed by unique tree node slot (0=anchor xa, parent_node+1=expansion of node) so Tree-8 siblings never collide.
    float eval_slot_host_b6(int a, int j, int32_t prev_tok, int N, std::vector<float>& full_lg,
                            int parent_node = -1, const int8_t* parents = nullptr) {
        if (parent_node < 0) parent_node = j - 1;
        int32_t write_slot = dfly_b6_ac_kv_slot(parent_node);
        if (parents) {
            if (!dfly_b6_build_ac_chain(parents, parent_node, j, h_b6_ac_chain, DFLY_BMAX + 1)) {
                fprintf(stderr, "[dfly-b6] invalid AC tree chain parent=%d depth=%d\n", parent_node, j);
                abort();
            }
            write_slot = h_b6_ac_chain[j];
        } else {
            if (j < 1 || j > DFLY_BMAX || write_slot != j) {
                fprintf(stderr, "[dfly-b6] invalid linear AC slot parent=%d depth=%d\n", parent_node, j);
                abort();
            }
            for (int k = 0; k <= j; ++k) h_b6_ac_chain[k] = k;
        }
        HCK(hipMemcpyAsync(d_b6_ac_chain, h_b6_ac_chain, (size_t)(j + 1) * 4, hipMemcpyHostToDevice, st));
        const std::string pf = "model.dfly_b6.";
        const std::string ac = pf + "hidden_correction.attention";
        const TInfo& emb = r.ti("model.embed_tokens.weight");
        const TInfo& lm = r.ti("lm_head.weight");
        const void* lmw = r.tw("lm_head.weight");
        const DflyCfg& dc = r.g.dfly_cfg;
        const int row = a - 1 - r.cap_p0;
        h_chain[0] = prev_tok;
        HCK(hipMemcpyAsync(d_prev_one, h_chain, 4, hipMemcpyHostToDevice, st));
        embed_rows(st, emb.fmt, r.tw("model.embed_tokens.weight"), (int)emb.rows(), (int)emb.cols(), d_prev_one, Ec, 1, emb.tensor_scale);
        hipLaunchKernelGGL(k_dfly_cat2, dim3(1), dim3(256), 0, st, (const float*)(Hf + (size_t)j * HID), wf(pf + "hidden_correction.hidden_norm.weight"),
                           (const float*)Ec, wf(pf + "hidden_correction.embed_norm.weight"), hcin, c.rms_eps);
        // MLP correction branch
        r.lin(pf + "hidden_correction.gate_proj.weight", hcin, G, 1);
        r.lin(pf + "hidden_correction.up_proj.weight", hcin, U, 1);
        hipLaunchKernelGGL(k_swiglu_h, dim3((HID + 255) / 256), dim3(256), 0, st, (const float*)G, (const float*)U, act, (size_t)HID);
        r.lin(pf + "hidden_correction.down_proj.weight", act, Dn, 1);
        // Attentive correction branch (block_mode="gated", block_kv_in="hidden_embed", target layer 41 read-only)
        r.lin(ac + ".q_in.weight", hcin, F1, 1);
        hipLaunchKernelGGL(k_rms_rows, dim3(1), dim3(256), 0, st, (const float*)F1, wf(ac + ".q_a_layernorm.weight"), (float*)nullptr, b6_ac_qr, c.q_lora, c.rms_eps);
        r.lin(ac + ".q_b_proj.weight", b6_ac_qr, F2, 1);
        r.lin(ac + ".kv_in.weight", hcin, F3, 1);
        hipLaunchKernelGGL(k_dfly_b6_write_kv_scratch, dim3(1), dim3(256), 0, st, F3, wf(ac + ".kv_a_layernorm.weight"),
                           b6_ac_kv + (size_t)write_slot * 576, 1, a + j, (float)dc.rope_theta, dc.rms_eps);
        const TInfo& tac_kvb = r.ti(ac + ".kv_b_proj.weight");
        hipLaunchKernelGGL(k_dfly_b6_prep_q_fused, dim3(32, 512 / 8), dim3(256), 0, st, tac_kvb.fmt, (const uint8_t*)r.tw(ac + ".kv_b_proj.weight"),
                           tac_kvb.tensor_scale, F2, b6_ac_qa, 1, 32, a + j, (float)dc.rope_theta);
        const int32_t* ck_ptr = r.cap_list[4] ? (const int32_t*)(r.dkeys[4] + (size_t)row * r.index_topk) : nullptr;
        const int32_t* cn_ptr = r.cap_list[4] ? (const int32_t*)(r.dnkc[4] + row) : nullptr;
        // Context-only attention from target layer 41 (n_blk_self=0 so b6_ac_kv[0] is never double-counted; block prefix runs in k_dfly_b6_block_attn_combine).
        hipLaunchKernelGGL(k_dfly_b6_attend_zero_kv, dim3(1, 32), dim3(256), 0, st, b6_ac_qa, r.kcache[41], r.slots_sparse,
                           ck_ptr, cn_ptr, nullptr, a, 1, 0, wf(ac + ".learnable_sink_param"), b6_ac_ctx);
        r.lin(ac + ".block_gate.weight", hcin, b6_ac_gate, 1);
        hipLaunchKernelGGL(k_dfly_b6_block_attn_combine, dim3(32), dim3(256), 0, st, b6_ac_qa, b6_ac_kv, d_b6_ac_chain, j,
                           b6_ac_gate, wf(ac + ".block_gate_bias"), wf(ac + ".block_rel_bias"), wf(ac + ".block_sink"), b6_ac_ctx);
        hipLaunchKernelGGL(k_dfly_b6_vup_fused, dim3(32, 256 / 8), dim3(256), 0, st, tac_kvb.fmt, (const uint8_t*)r.tw(ac + ".kv_b_proj.weight"),
                           tac_kvb.tensor_scale, b6_ac_ctx, (const float*)nullptr, b6_ac_o, 1, 32);
        r.lin(ac + ".o_proj.weight", b6_ac_o, b6_ac_dn, 1);
        hipLaunchKernelGGL(k_dfly_b6_corr_add, dim3(1), dim3(256), 0, st, (const float*)(Hf + (size_t)j * HID), Dn, b6_ac_dn, hc_h, d_conf, 0.75f);
        if (N > 0) {
            launch_cand_score(lm, lmw, (const int32_t*)(d_cand + (size_t)(j - 1) * N), N);
            HCK(hipMemcpyAsync(h_cscore, d_cscore, (size_t)N * 4, hipMemcpyDeviceToHost, st));
            HCK(hipMemcpyAsync(h_conf, d_conf, 4, hipMemcpyDeviceToHost, st));
            HCK(hipStreamSynchronize(st));
        } else {
            linear_h(st, lm.fmt, lmw, (int)lm.rows(), (int)lm.cols(), hc_h, r.logits, 1, lm.tensor_scale);
            full_lg.resize((size_t)c.vocab);
            HCK(hipMemcpyAsync(full_lg.data(), r.logits, (size_t)c.vocab * 4, hipMemcpyDeviceToHost, st));
            HCK(hipMemcpyAsync(h_conf, d_conf, 4, hipMemcpyDeviceToHost, st));
            HCK(hipStreamSynchronize(st));
        }
        ++n_chain_evals;
        return h_conf[0];
    }

    // P2b draft loop: block_size=6 -> K <= 5 tokens; zero persistent draft KV cache.
    bool draft_b6(int a, int xa, int K, int* y, float* conf) {
        const double t0 = now_s();
        int N = 0;
        if (!run_block_backbone_b6(a, xa, K, N)) return false;
        std::vector<float> full_lg;
        int32_t prev = xa;
        for (int j = 1; j <= K; ++j) {
            const float cf = eval_slot_host_b6(a, j, prev, N, full_lg, j - 1, nullptr);
            int32_t best_id = 0;
            float best_s = -3.0e38f;
            if (N > 0) {
                const int32_t* cids = h_cand + (size_t)(j - 1) * N;
                for (int i = 0; i < N; ++i) {
                    if (h_cscore[i] > best_s || (h_cscore[i] == best_s && cids[i] < best_id)) {
                        best_s = h_cscore[i];
                        best_id = cids[i];
                    }
                }
            } else {
                for (int i = 0; i < c.vocab; ++i) {
                    if (full_lg[i] > best_s) { best_s = full_lg[i]; best_id = i; }
                }
            }
            y[j] = best_id;
            conf[j] = cf;
            prev = best_id;
        }
        t_draft += now_s() - t0;
        ++n_draft;
        return true;
    }

    // Draft K tokens. y[1..K] and conf[1..K] (host) after a stream sync. Returns false when the target state does not allow it.
    bool draft(int a, int xa, int K, int* y, float* conf) {
        if (is_b6) return draft_b6(a, xa, K, y, conf);
        if (!can_draft(a, K)) return false;
        const double t0 = now_s();
        const int B = K + 1;
        const int V = c.vocab;
        const int row = a - 1 - r.cap_p0;
        h_bids[0] = xa;
        for (int i = 1; i <= K; ++i) h_bids[i] = mask_id;
        HCK(hipMemcpyAsync(d_bids, h_bids, B * 4, hipMemcpyHostToDevice, st));
        HCK(hipMemcpyAsync(d_chain, h_bids, 4, hipMemcpyHostToDevice, st));
#if HY4_HAS_GRAPH
        if (r.cuda_graph_on && !isolate && skip == 0 && !r.prof && !r.prof2 && !r.dump) {
            int lmask = 0;
            for (int d = 0; d < 5; ++d) if (r.cap_list[d]) lmask |= (1 << d);
            MlaAttnArgs ma_c;
            ma_c.M = B; ma_c.NH = 32; ma_c.p0 = a; ma_c.mode = MLA_CAUSAL;
            const int s_causal = (lmask == 31) ? 0 : mla_choose_splits(ma_c);
            const size_t need_ws = mla_workspace_bytes(B, 32, std::max(lstride, a + B));
            r.ensure_mla_ws(need_ws);
#if HY4_CUDA && HY4_MMA
            if (skd::lin_int8_mma()) skd::int8_act_buf().ensure((size_t)B * 16384, skd::lin_int8_mma() >= 2);
#endif
            DgKey key{};
            key.K = K; key.list_mask = lmask; key.s_causal = s_causal; key.rv = std::min(rv, 1024);
            key.kv_is_host = r.kv_is_host ? 1 : 0;
            key.slots_sparse = r.slots_sparse;
            key.lin_gemv_max = skd::lin_gemv_max_m();
#if HY4_CUDA && HY4_MMA
            key.int8_mma = skd::lin_int8_mma();
            key.dp4a = skd::lin_dp4a();
#endif
            key.mla_ws_gen = r.mla_ws_gen;
            key.bb_only = 0;
            key.kv_gen = r.kv_gen;
            if (!dg_cache.empty() && dg_cache.front().key.kv_gen != r.kv_gen) dg_clear();
            hy4_graph_exec_t exec = nullptr;
            for (auto& e : dg_cache) if (e.key == key) { exec = e.exec; break; }
            if (!exec) {
                if (dg_cache.size() >= 12) {
                    if (dg_cache.front().exec) (void)hy4_graph_exec_destroy(dg_cache.front().exec);
                    dg_cache.erase(dg_cache.begin());
                }
                const std::string pf = "model.dfly_layers.";
                const TInfo& emb = r.ti("model.embed_tokens.weight");
                const TInfo& lm = r.ti("lm_head.weight");
                const void* lmw = r.tw("lm_head.weight");
                const int N = cand_n_for(lm);
                hy4_graph_t gr = nullptr;
                HCK(hy4_stream_begin_capture(st));
                embed_rows(st, emb.fmt, r.tw("model.embed_tokens.weight"), (int)emb.rows(), (int)emb.cols(), d_bids, H, B, emb.tensor_scale);
                hipLaunchKernelGGL(k_dfly_h2f, dim3(1), dim3(256), 0, st, hprev_h, hprev_f, HID);
                hipLaunchKernelGGL(k_dfly_cat2, dim3(1), dim3(256), 0, st, (const float*)H, wf(pf + "mtp_fusion.enorm.weight"), (const float*)hprev_f, wf(pf + "mtp_fusion.hnorm.weight"), hcin, c.rms_eps);
                r.lin(pf + "mtp_fusion.eh_proj.weight", hcin, F1, 1);
                hipLaunchKernelGGL(k_dfly_fuse, dim3(1), dim3(256), 0, st, H, wf(pf + "mtp_fusion.gate"), (const float*)F1);
                for (int d = 0; d < 5; ++d) {
                    const int L = DFLY_LAYERS[d];
                    const std::string pa = pf + std::to_string(d) + ".self_attn";
                    const std::string pm = pf + std::to_string(d) + ".mlp";
                    const bool use_list = r.cap_list[d];
                    __half* dcache = r.kcache[L];
                    hipLaunchKernelGGL(k_rms_rows, dim3(B), dim3(256), 0, st, (const float*)H, wf(pf + std::to_string(d) + ".input_layernorm.weight"), (float*)nullptr, hn, HID, c.rms_eps);
                    r.lin(pa + ".q_a_proj.weight", hn, F1, B);
                    hipLaunchKernelGGL(k_rms_rows, dim3(B), dim3(256), 0, st, (const float*)F1, wf(pa + ".q_a_layernorm.weight"), (float*)nullptr, qr_h, c.q_lora, c.rms_eps);
                    r.lin(pa + ".q_b_proj.weight", qr_h, F2, B);
                    r.lin(pa + ".kv_a_proj_with_mqa.weight", hn, F3, B);
                    mla_write_kv_d(st, F3, wf(pa + ".kv_a_layernorm.weight"), dcache, r.slots_sparse, B, &d_dargs->a, 0, (float)c.theta_sparse, c.rms_eps);
                    prep_q_layer(d, pa, B, a, &d_dargs->a);
                    r.lin(pa + ".linear_gate.weight", hn, F4, B);
                    MlaAttnArgs ma;
                    ma.M = B; ma.NH = 32; ma.p0 = a; ma.p0_dev = &d_dargs->a; ma.cache_slots = r.slots_sparse;
                    if (use_list) {
                        hipLaunchKernelGGL(k_dfly_lists_d, dim3(B), dim3(256), 0, st, (const int32_t*)r.dkeys[d], (const int32_t*)r.dnkc[d], r.index_topk, &d_dargs->a, &d_dargs->row, dlist, dnk, lstride);
                        ma.mode = MLA_LIST; ma.keys = dlist; ma.nkeys = dnk; ma.kmax = lstride;
                    } else {
                        ma.mode = MLA_CAUSAL;
                    }
                    mla_attend(st, qa_h, dcache, wf(pa + ".learnable_sink_param"), ctx_h, ma, r.mla_ws, r.mla_ws_bytes);
                    vup_layer(d, pa, B);
                    r.lin(pa + ".o_proj.weight", o_h, F1, B);
                    hipLaunchKernelGGL(k_dfly_rms_resid, dim3(B), dim3(256), 0, st, (const float*)F1, wf(pa + ".post_proj_norm.weight"), H, c.rms_eps);
                    hipLaunchKernelGGL(k_rms_rows, dim3(B), dim3(256), 0, st, (const float*)H, wf(pf + std::to_string(d) + ".post_attention_layernorm.weight"), (float*)nullptr, hn, HID, c.rms_eps);
                    r.lin(pm + ".gate_proj.weight", hn, F1, B);
                    r.lin(pm + ".up_proj.weight", hn, F2, B);
                    const size_t n9 = (size_t)B * 9216;
                    hipLaunchKernelGGL(k_swiglu_h, dim3((n9 + 255) / 256), dim3(256), 0, st, (const float*)F1, (const float*)F2, mlp_h, n9);
                    r.lin(pm + ".down_proj.weight", mlp_h, F3, B);
                    hipLaunchKernelGGL(k_add_inplace, dim3(((size_t)B * HID + 255) / 256), dim3(256), 0, st, H, (const float*)F3, (size_t)B * HID);
                }
                hipLaunchKernelGGL(k_rms_rows, dim3(B), dim3(256), 0, st, (const float*)H, wf(pf + "final_norm.weight"), Hf, Hf_h, HID, c.rms_eps);
                if (N > 0) {
                    linear_h(st, lm.fmt, lmw, (int)lm.rows(), (int)lm.cols(), Hf_h + HID, r.logits, K, lm.tensor_scale);
                    hipLaunchKernelGGL(k_dfly_topn, dim3(K), dim3(1024), 0, st, (const float*)r.logits, V, N, d_cand);
                }
                for (int j = 1; j <= K; ++j) {
                    embed_rows(st, emb.fmt, r.tw("model.embed_tokens.weight"), (int)emb.rows(), (int)emb.cols(), d_chain + (j - 1), Ec, 1, emb.tensor_scale);
                    hipLaunchKernelGGL(k_dfly_cat2, dim3(1), dim3(256), 0, st, (const float*)(Hf + (size_t)j * HID), wf(pf + "hidden_correction.hidden_norm.weight"), (const float*)Ec,
                                       wf(pf + "hidden_correction.embed_norm.weight"), hcin, c.rms_eps);
                    r.lin(pf + "hidden_correction.gate_proj.weight", hcin, G, 1);
                    r.lin(pf + "hidden_correction.up_proj.weight", hcin, U, 1);
                    hipLaunchKernelGGL(k_swiglu_h, dim3((HID + 255) / 256), dim3(256), 0, st, (const float*)G, (const float*)U, act, (size_t)HID);
                    r.lin(pf + "hidden_correction.down_proj.weight", act, Dn, 1);
                    hipLaunchKernelGGL(k_dfly_corr, dim3(1), dim3(256), 0, st, (const float*)(Hf + (size_t)j * HID), (const float*)Dn, wf(pf + "confidence_head.proj.weight"),
                                       wf(pf + "confidence_head.proj.bias"), hc_h, d_conf + j);
                    if (N > 0) {
                        launch_cand_score(lm, lmw, (const int32_t*)(d_cand + (size_t)(j - 1) * N), N);
                        hipLaunchKernelGGL(k_dfly_cand_argmax, dim3(1), dim3(1024), 0, st, (const float*)d_cscore, (const int32_t*)(d_cand + (size_t)(j - 1) * N), N, d_chain + j);
                    } else {
                        linear_h(st, lm.fmt, lmw, (int)lm.rows(), (int)lm.cols(), hc_h, r.logits, 1, lm.tensor_scale);
                        hipLaunchKernelGGL(k_argmax, dim3(1), dim3(1024), 0, st, (const float*)r.logits, V, d_chain + j);
                    }
                }
                HCK(hy4_stream_end_capture(st, &gr));
                HCK(hy4_graph_instantiate(&exec, gr));
                HCK(hy4_graph_destroy(gr));
                dg_cache.push_back({key, exec});
            }
            h_dargs->a = a;
            h_dargs->row = row;
            HCK(hipMemcpyAsync(d_dargs, h_dargs, sizeof(DevDraftArgs), hipMemcpyHostToDevice, st));
            HCK(hy4_graph_launch(exec, st));
            HCK(hipMemcpyAsync(h_chain, d_chain, B * 4, hipMemcpyDeviceToHost, st));
            HCK(hipMemcpyAsync(h_conf, d_conf, B * 4, hipMemcpyDeviceToHost, st));
            HCK(hipStreamSynchronize(st));
            for (int j = 1; j <= K; ++j) { y[j] = h_chain[j]; conf[j] = h_conf[j]; }
            t_draft += now_s() - t0;
            ++n_draft;
            return true;
        }
#endif
        const std::string pf = "model.dfly_layers.";
        const TInfo& emb = r.ti("model.embed_tokens.weight");
        embed_rows(st, emb.fmt, r.tw("model.embed_tokens.weight"), (int)emb.rows(), (int)emb.cols(), d_bids, H, B, emb.tensor_scale);
        // slot 0: mtp_fusion
        hipLaunchKernelGGL(k_dfly_h2f, dim3(1), dim3(256), 0, st, hprev_h, hprev_f, HID);
        hipLaunchKernelGGL(k_dfly_cat2, dim3(1), dim3(256), 0, st, (const float*)H, wf(pf + "mtp_fusion.enorm.weight"), (const float*)hprev_f, wf(pf + "mtp_fusion.hnorm.weight"), hcin, c.rms_eps);
        r.lin(pf + "mtp_fusion.eh_proj.weight", hcin, F1, 1);
        hipLaunchKernelGGL(k_dfly_fuse, dim3(1), dim3(256), 0, st, H, wf(pf + "mtp_fusion.gate"), (const float*)F1);
        // 5 layers
        std::unique_ptr<Runner::PS> pl(new Runner::PS(&r, "dfly_layers"));
        for (int d = 0; d < ((skip & 1) ? 0 : 5); ++d) {
            const int L = DFLY_LAYERS[d];
            const std::string pa = pf + std::to_string(d) + ".self_attn";
            const std::string pm = pf + std::to_string(d) + ".mlp";
            const bool use_list = r.cap_list[d];
            __half* dcache = r.kcache[L];
            if (isolate) {  // debug: work on a private copy of the target layer's cache so the target cache is never written by the drafter
                const size_t by = mla_cache_bytes(r.slots_sparse);
                if (!shadow[d]) HCK(hipMalloc((void**)&shadow[d], by));
                HCK(hipMemcpyAsync(shadow[d], r.kcache[L], by, hipMemcpyDeviceToDevice, st));
                dcache = shadow[d];
            }
            hipLaunchKernelGGL(k_rms_rows, dim3(B), dim3(256), 0, st, (const float*)H, wf(pf + std::to_string(d) + ".input_layernorm.weight"), (float*)nullptr, hn, HID, c.rms_eps);
            const int daf = (!(skip & 32) && lm_attn[d].d_jobs) ? attn_fuse[d] : 0;
            if (daf > 0) linear_h_multi(st, lm_attn[d], hn, B);
            else if (!(skip & 32)) r.lin(pa + ".q_a_proj.weight", hn, F1, B);  // [B][1024]
            hipLaunchKernelGGL(k_rms_rows, dim3(B), dim3(256), 0, st, (const float*)F1, wf(pa + ".q_a_layernorm.weight"), (float*)nullptr, qr_h, c.q_lora, c.rms_eps);
            if (!(skip & 32)) r.lin(pa + ".q_b_proj.weight", qr_h, F2, B);  // [B][8192]
            if (daf == 0 && !(skip & 32)) r.lin(pa + ".kv_a_proj_with_mqa.weight", hn, F3, B);  // [B][576]
            if (!(skip & 8)) mla_write_kv(st, F3, wf(pa + ".kv_a_layernorm.weight"), dcache, r.slots_sparse, B, a, 0, (float)c.theta_sparse, c.rms_eps);
            if (!(skip & 8)) prep_q_layer(d, pa, B, a, nullptr);
            if (daf < 3 && !(skip & 32)) r.lin(pa + ".linear_gate.weight", hn, F4, B);  // [B][8192]
            MlaAttnArgs ma;
            ma.M = B;
            ma.NH = 32;
            ma.p0 = a;
            ma.cache_slots = r.slots_sparse;
            if (use_list) {
                hipLaunchKernelGGL(k_dfly_lists, dim3(B), dim3(256), 0, st, (const int32_t*)(r.dkeys[d] + (size_t)row * r.index_topk), (const int32_t*)(r.dnkc[d] + row), a, dlist, dnk, lstride);
                ma.mode = MLA_LIST;
                ma.keys = dlist;
                ma.nkeys = dnk;
                ma.kmax = lstride;
            } else {
                ma.mode = MLA_CAUSAL;
            }
            if (!(skip & 64)) r.ensure_mla_ws(mla_workspace_bytes(ma));
            if (!(skip & 8)) mla_attend(st, qa_h, dcache, wf(pa + ".learnable_sink_param"), ctx_h, ma, r.mla_ws, r.mla_ws_bytes);
            if (!(skip & 8)) vup_layer(d, pa, B);
            if (!(skip & 32)) r.lin(pa + ".o_proj.weight", o_h, F1, B);  // [B][3072]
            hipLaunchKernelGGL(k_dfly_rms_resid, dim3(B), dim3(256), 0, st, (const float*)F1, wf(pa + ".post_proj_norm.weight"), H, c.rms_eps);
            // dense SwiGLU
            hipLaunchKernelGGL(k_rms_rows, dim3(B), dim3(256), 0, st, (const float*)H, wf(pf + std::to_string(d) + ".post_attention_layernorm.weight"), (float*)nullptr, hn, HID, c.rms_eps);
            if (!(skip & 16)) {
                if (mlp_fuse[d] == 2 && lm_mlp[d].d_jobs) linear_h_multi(st, lm_mlp[d], hn, B);
                else {
                    r.lin(pm + ".gate_proj.weight", hn, F1, B);  // [B][9216]
                    r.lin(pm + ".up_proj.weight", hn, F2, B);
                }
            }
            const size_t n9 = (size_t)B * 9216;
            hipLaunchKernelGGL(k_swiglu_h, dim3((n9 + 255) / 256), dim3(256), 0, st, (const float*)F1, (const float*)F2, mlp_h, n9);
            if (!(skip & 16)) r.lin(pm + ".down_proj.weight", mlp_h, F3, B);  // [B][3072]
            hipLaunchKernelGGL(k_add_inplace, dim3(((size_t)B * HID + 255) / 256), dim3(256), 0, st, H, (const float*)F3, (size_t)B * HID);
        }
        hipLaunchKernelGGL(k_rms_rows, dim3(B), dim3(256), 0, st, (const float*)H, wf(pf + "final_norm.weight"), Hf, Hf_h, HID, c.rms_eps);
        pl.reset();
        // hidden_correction + lm_head, unrolled
        Runner::PS pc(&r, "dfly_chain");
        const TInfo& lm = r.ti("lm_head.weight");
        const void* lmw = r.tw("lm_head.weight");
        const int N = cand_n_for(lm);
        if (N > 0 && !(skip & 2)) {
            // base logits of slots 1..K in ONE lm_head pass, candidate ids per slot
            linear_h(st, lm.fmt, lmw, (int)lm.rows(), (int)lm.cols(), Hf_h + HID, r.logits, K, lm.tensor_scale);
            hipLaunchKernelGGL(k_dfly_topn, dim3(K), dim3(1024), 0, st, (const float*)r.logits, V, N, d_cand);
        }
        for (int j = 1; j <= ((skip & 4) ? 0 : K); ++j) {
            embed_rows(st, emb.fmt, r.tw("model.embed_tokens.weight"), (int)emb.rows(), (int)emb.cols(), d_chain + (j - 1), Ec, 1, emb.tensor_scale);
            hipLaunchKernelGGL(k_dfly_cat2, dim3(1), dim3(256), 0, st, (const float*)(Hf + (size_t)j * HID), wf(pf + "hidden_correction.hidden_norm.weight"), (const float*)Ec,
                               wf(pf + "hidden_correction.embed_norm.weight"), hcin, c.rms_eps);
            if (lm_hc.d_jobs) {
                linear_h_multi(st, lm_hc, hcin, 1);
            } else {
                r.lin(pf + "hidden_correction.gate_proj.weight", hcin, G, 1);
                r.lin(pf + "hidden_correction.up_proj.weight", hcin, U, 1);
            }
            hipLaunchKernelGGL(k_swiglu_h, dim3((HID + 255) / 256), dim3(256), 0, st, (const float*)G, (const float*)U, act, (size_t)HID);
            r.lin(pf + "hidden_correction.down_proj.weight", act, Dn, 1);
            hipLaunchKernelGGL(k_dfly_corr, dim3(1), dim3(256), 0, st, (const float*)(Hf + (size_t)j * HID), (const float*)Dn, wf(pf + "confidence_head.proj.weight"),
                               wf(pf + "confidence_head.proj.bias"), hc_h, d_conf + j);
            if (N > 0) {
                launch_cand_score(lm, lmw, (const int32_t*)(d_cand + (size_t)(j - 1) * N), N);
                hipLaunchKernelGGL(k_dfly_cand_argmax, dim3(1), dim3(1024), 0, st, (const float*)d_cscore, (const int32_t*)(d_cand + (size_t)(j - 1) * N), N, d_chain + j);
            } else {
                linear_h(st, lm.fmt, lmw, (int)lm.rows(), (int)lm.cols(), hc_h, r.logits, 1, lm.tensor_scale);
                hipLaunchKernelGGL(k_argmax, dim3(1), dim3(1024), 0, st, (const float*)r.logits, V, d_chain + j);
            }
        }
        HCK(hipMemcpyAsync(h_chain, d_chain, B * 4, hipMemcpyDeviceToHost, st));
        HCK(hipMemcpyAsync(h_conf, d_conf, B * 4, hipMemcpyDeviceToHost, st));
        HCK(hipStreamSynchronize(st));
        for (int j = 1; j <= K; ++j) {
            y[j] = h_chain[j];
            conf[j] = h_conf[j];
        }
        t_draft += now_s() - t0;
        ++n_draft;
        return true;
    }

    // Run the 5 DFly2 layers once for [xa, MASK x K] + batched base-logits top-N candidates (when N > 0).
    bool run_block_backbone(int a, int xa, int K, int& N_out) {
        if (is_b6) return run_block_backbone_b6(a, xa, K, N_out);
        if (!can_draft(a, K)) return false;
        const int B = K + 1;
        const int V = c.vocab;
        const int row = a - 1 - r.cap_p0;
        h_bids[0] = xa;
        for (int i = 1; i <= K; ++i) h_bids[i] = mask_id;
        HCK(hipMemcpyAsync(d_bids, h_bids, B * 4, hipMemcpyHostToDevice, st));
#if HY4_HAS_GRAPH
        if (r.cuda_graph_on && !isolate && skip == 0 && !r.prof && !r.prof2 && !r.dump) {
            int lmask = 0;
            for (int d = 0; d < 5; ++d) if (r.cap_list[d]) lmask |= (1 << d);
            MlaAttnArgs ma_c;
            ma_c.M = B; ma_c.NH = 32; ma_c.p0 = a; ma_c.mode = MLA_CAUSAL;
            const int s_causal = (lmask == 31) ? 0 : mla_choose_splits(ma_c);
            const size_t need_ws = mla_workspace_bytes(B, 32, std::max(lstride, a + B));
            r.ensure_mla_ws(need_ws);
#if HY4_CUDA && HY4_MMA
            if (skd::lin_int8_mma()) skd::int8_act_buf().ensure((size_t)B * 16384, skd::lin_int8_mma() >= 2);
#endif
            const int N = cand_n_for(r.ti("lm_head.weight"));
            N_out = N;
            DgKey key{};
            key.K = K; key.list_mask = lmask; key.s_causal = s_causal; key.rv = N;
            key.kv_is_host = r.kv_is_host ? 1 : 0;
            key.slots_sparse = r.slots_sparse;
            key.lin_gemv_max = skd::lin_gemv_max_m();
#if HY4_CUDA && HY4_MMA
            key.int8_mma = skd::lin_int8_mma();
            key.dp4a = skd::lin_dp4a();
#endif
            key.mla_ws_gen = r.mla_ws_gen;
            key.bb_only = 1;
            key.kv_gen = r.kv_gen;
            if (!dg_cache.empty() && dg_cache.front().key.kv_gen != r.kv_gen) dg_clear();
            hy4_graph_exec_t exec = nullptr;
            for (auto& e : dg_cache) if (e.key == key) { exec = e.exec; break; }
            if (!exec) {
                if (dg_cache.size() >= 16) {
                    if (dg_cache.front().exec) (void)hy4_graph_exec_destroy(dg_cache.front().exec);
                    dg_cache.erase(dg_cache.begin());
                }
                const std::string pf = "model.dfly_layers.";
                const TInfo& emb = r.ti("model.embed_tokens.weight");
                const TInfo& lm = r.ti("lm_head.weight");
                const void* lmw = r.tw("lm_head.weight");
                hy4_graph_t gr = nullptr;
                HCK(hy4_stream_begin_capture(st));
                embed_rows(st, emb.fmt, r.tw("model.embed_tokens.weight"), (int)emb.rows(), (int)emb.cols(), d_bids, H, B, emb.tensor_scale);
                hipLaunchKernelGGL(k_dfly_h2f, dim3(1), dim3(256), 0, st, hprev_h, hprev_f, HID);
                hipLaunchKernelGGL(k_dfly_cat2, dim3(1), dim3(256), 0, st, (const float*)H, wf(pf + "mtp_fusion.enorm.weight"), (const float*)hprev_f, wf(pf + "mtp_fusion.hnorm.weight"), hcin, c.rms_eps);
                r.lin(pf + "mtp_fusion.eh_proj.weight", hcin, F1, 1);
                hipLaunchKernelGGL(k_dfly_fuse, dim3(1), dim3(256), 0, st, H, wf(pf + "mtp_fusion.gate"), (const float*)F1);
                for (int d = 0; d < 5; ++d) {
                    const int L = DFLY_LAYERS[d];
                    const std::string pa = pf + std::to_string(d) + ".self_attn";
                    const std::string pm = pf + std::to_string(d) + ".mlp";
                    const bool use_list = r.cap_list[d];
                    __half* dcache = r.kcache[L];
                    hipLaunchKernelGGL(k_rms_rows, dim3(B), dim3(256), 0, st, (const float*)H, wf(pf + std::to_string(d) + ".input_layernorm.weight"), (float*)nullptr, hn, HID, c.rms_eps);
                    r.lin(pa + ".q_a_proj.weight", hn, F1, B);
                    hipLaunchKernelGGL(k_rms_rows, dim3(B), dim3(256), 0, st, (const float*)F1, wf(pa + ".q_a_layernorm.weight"), (float*)nullptr, qr_h, c.q_lora, c.rms_eps);
                    r.lin(pa + ".q_b_proj.weight", qr_h, F2, B);
                    r.lin(pa + ".kv_a_proj_with_mqa.weight", hn, F3, B);
                    mla_write_kv_d(st, F3, wf(pa + ".kv_a_layernorm.weight"), dcache, r.slots_sparse, B, &d_dargs->a, 0, (float)c.theta_sparse, c.rms_eps);
                    prep_q_layer(d, pa, B, a, &d_dargs->a);
                    r.lin(pa + ".linear_gate.weight", hn, F4, B);
                    MlaAttnArgs ma;
                    ma.M = B; ma.NH = 32; ma.p0 = a; ma.p0_dev = &d_dargs->a; ma.cache_slots = r.slots_sparse;
                    if (use_list) {
                        hipLaunchKernelGGL(k_dfly_lists_d, dim3(B), dim3(256), 0, st, (const int32_t*)r.dkeys[d], (const int32_t*)r.dnkc[d], r.index_topk, &d_dargs->a, &d_dargs->row, dlist, dnk, lstride);
                        ma.mode = MLA_LIST; ma.keys = dlist; ma.nkeys = dnk; ma.kmax = lstride;
                    } else {
                        ma.mode = MLA_CAUSAL;
                    }
                    mla_attend(st, qa_h, dcache, wf(pa + ".learnable_sink_param"), ctx_h, ma, r.mla_ws, r.mla_ws_bytes);
                    vup_layer(d, pa, B);
                    r.lin(pa + ".o_proj.weight", o_h, F1, B);
                    hipLaunchKernelGGL(k_dfly_rms_resid, dim3(B), dim3(256), 0, st, (const float*)F1, wf(pa + ".post_proj_norm.weight"), H, c.rms_eps);
                    hipLaunchKernelGGL(k_rms_rows, dim3(B), dim3(256), 0, st, (const float*)H, wf(pf + std::to_string(d) + ".post_attention_layernorm.weight"), (float*)nullptr, hn, HID, c.rms_eps);
                    r.lin(pm + ".gate_proj.weight", hn, F1, B);
                    r.lin(pm + ".up_proj.weight", hn, F2, B);
                    const size_t n9 = (size_t)B * 9216;
                    hipLaunchKernelGGL(k_swiglu_h, dim3((n9 + 255) / 256), dim3(256), 0, st, (const float*)F1, (const float*)F2, mlp_h, n9);
                    r.lin(pm + ".down_proj.weight", mlp_h, F3, B);
                    hipLaunchKernelGGL(k_add_inplace, dim3(((size_t)B * HID + 255) / 256), dim3(256), 0, st, H, (const float*)F3, (size_t)B * HID);
                }
                hipLaunchKernelGGL(k_rms_rows, dim3(B), dim3(256), 0, st, (const float*)H, wf(pf + "final_norm.weight"), Hf, Hf_h, HID, c.rms_eps);
                if (N > 0) {
                    linear_h(st, lm.fmt, lmw, (int)lm.rows(), (int)lm.cols(), Hf_h + HID, r.logits, K, lm.tensor_scale);
                    hipLaunchKernelGGL(k_dfly_topn, dim3(K), dim3(1024), 0, st, (const float*)r.logits, V, N, d_cand);
                }
                HCK(hy4_stream_end_capture(st, &gr));
                HCK(hy4_graph_instantiate(&exec, gr));
                HCK(hy4_graph_destroy(gr));
                dg_cache.push_back({key, exec});
            }
            h_dargs->a = a;
            h_dargs->row = row;
            HCK(hipMemcpyAsync(d_dargs, h_dargs, sizeof(DevDraftArgs), hipMemcpyHostToDevice, st));
            HCK(hy4_graph_launch(exec, st));
            if (N > 0) HCK(hipMemcpyAsync(h_cand, d_cand, (size_t)K * N * 4, hipMemcpyDeviceToHost, st));
            return true;
        }
#endif
        const std::string pf = "model.dfly_layers.";
        const TInfo& emb = r.ti("model.embed_tokens.weight");
        embed_rows(st, emb.fmt, r.tw("model.embed_tokens.weight"), (int)emb.rows(), (int)emb.cols(), d_bids, H, B, emb.tensor_scale);
        hipLaunchKernelGGL(k_dfly_h2f, dim3(1), dim3(256), 0, st, hprev_h, hprev_f, HID);
        hipLaunchKernelGGL(k_dfly_cat2, dim3(1), dim3(256), 0, st, (const float*)H, wf(pf + "mtp_fusion.enorm.weight"), (const float*)hprev_f, wf(pf + "mtp_fusion.hnorm.weight"), hcin, c.rms_eps);
        r.lin(pf + "mtp_fusion.eh_proj.weight", hcin, F1, 1);
        hipLaunchKernelGGL(k_dfly_fuse, dim3(1), dim3(256), 0, st, H, wf(pf + "mtp_fusion.gate"), (const float*)F1);
        std::unique_ptr<Runner::PS> pl(new Runner::PS(&r, "dfly_layers"));
        for (int d = 0; d < ((skip & 1) ? 0 : 5); ++d) {
            const int L = DFLY_LAYERS[d];
            const std::string pa = pf + std::to_string(d) + ".self_attn";
            const std::string pm = pf + std::to_string(d) + ".mlp";
            const bool use_list = r.cap_list[d];
            __half* dcache = r.kcache[L];
            if (isolate) {
                const size_t by = mla_cache_bytes(r.slots_sparse);
                if (!shadow[d]) HCK(hipMalloc((void**)&shadow[d], by));
                HCK(hipMemcpyAsync(shadow[d], r.kcache[L], by, hipMemcpyDeviceToDevice, st));
                dcache = shadow[d];
            }
            hipLaunchKernelGGL(k_rms_rows, dim3(B), dim3(256), 0, st, (const float*)H, wf(pf + std::to_string(d) + ".input_layernorm.weight"), (float*)nullptr, hn, HID, c.rms_eps);
            const int daf = (!(skip & 32) && lm_attn[d].d_jobs) ? attn_fuse[d] : 0;
            if (daf > 0) linear_h_multi(st, lm_attn[d], hn, B);
            else if (!(skip & 32)) r.lin(pa + ".q_a_proj.weight", hn, F1, B);
            hipLaunchKernelGGL(k_rms_rows, dim3(B), dim3(256), 0, st, (const float*)F1, wf(pa + ".q_a_layernorm.weight"), (float*)nullptr, qr_h, c.q_lora, c.rms_eps);
            if (!(skip & 32)) r.lin(pa + ".q_b_proj.weight", qr_h, F2, B);
            if (daf == 0 && !(skip & 32)) r.lin(pa + ".kv_a_proj_with_mqa.weight", hn, F3, B);
            if (!(skip & 8)) mla_write_kv(st, F3, wf(pa + ".kv_a_layernorm.weight"), dcache, r.slots_sparse, B, a, 0, (float)c.theta_sparse, c.rms_eps);
            if (!(skip & 8)) prep_q_layer(d, pa, B, a, nullptr);
            if (daf < 3 && !(skip & 32)) r.lin(pa + ".linear_gate.weight", hn, F4, B);
            MlaAttnArgs ma;
            ma.M = B;
            ma.NH = 32;
            ma.p0 = a;
            ma.cache_slots = r.slots_sparse;
            if (use_list) {
                hipLaunchKernelGGL(k_dfly_lists, dim3(B), dim3(256), 0, st, (const int32_t*)(r.dkeys[d] + (size_t)row * r.index_topk), (const int32_t*)(r.dnkc[d] + row), a, dlist, dnk, lstride);
                ma.mode = MLA_LIST;
                ma.keys = dlist;
                ma.nkeys = dnk;
                ma.kmax = lstride;
            } else {
                ma.mode = MLA_CAUSAL;
            }
            if (!(skip & 64)) r.ensure_mla_ws(mla_workspace_bytes(ma));
            if (!(skip & 8)) mla_attend(st, qa_h, dcache, wf(pa + ".learnable_sink_param"), ctx_h, ma, r.mla_ws, r.mla_ws_bytes);
            if (!(skip & 8)) vup_layer(d, pa, B);
            if (!(skip & 32)) r.lin(pa + ".o_proj.weight", o_h, F1, B);
            hipLaunchKernelGGL(k_dfly_rms_resid, dim3(B), dim3(256), 0, st, (const float*)F1, wf(pa + ".post_proj_norm.weight"), H, c.rms_eps);
            hipLaunchKernelGGL(k_rms_rows, dim3(B), dim3(256), 0, st, (const float*)H, wf(pf + std::to_string(d) + ".post_attention_layernorm.weight"), (float*)nullptr, hn, HID, c.rms_eps);
            if (!(skip & 16)) {
                if (mlp_fuse[d] == 2 && lm_mlp[d].d_jobs) linear_h_multi(st, lm_mlp[d], hn, B);
                else {
                    r.lin(pm + ".gate_proj.weight", hn, F1, B);
                    r.lin(pm + ".up_proj.weight", hn, F2, B);
                }
            }
            const size_t n9 = (size_t)B * 9216;
            hipLaunchKernelGGL(k_swiglu_h, dim3((n9 + 255) / 256), dim3(256), 0, st, (const float*)F1, (const float*)F2, mlp_h, n9);
            if (!(skip & 16)) r.lin(pm + ".down_proj.weight", mlp_h, F3, B);
            hipLaunchKernelGGL(k_add_inplace, dim3(((size_t)B * HID + 255) / 256), dim3(256), 0, st, H, (const float*)F3, (size_t)B * HID);
        }
        hipLaunchKernelGGL(k_rms_rows, dim3(B), dim3(256), 0, st, (const float*)H, wf(pf + "final_norm.weight"), Hf, Hf_h, HID, c.rms_eps);
        pl.reset();
        const TInfo& lm = r.ti("lm_head.weight");
        const int N = cand_n_for(lm);
        N_out = N;
        if (N > 0 && !(skip & 2)) {
            linear_h(st, lm.fmt, r.tw("lm_head.weight"), (int)lm.rows(), (int)lm.cols(), Hf_h + HID, r.logits, K, lm.tensor_scale);
            hipLaunchKernelGGL(k_dfly_topn, dim3(K), dim3(1024), 0, st, (const float*)r.logits, V, N, d_cand);
            HCK(hipMemcpyAsync(h_cand, d_cand, (size_t)K * N * 4, hipMemcpyDeviceToHost, st));
        }
        return true;
    }

    // Evaluate ONE hidden_correction + lm_head slot j (1..K) given previous token prev_tok.
    // Returns confidence; fills cand scores in h_cscore[0..N-1] (if N > 0) or full logits in full_lg (if N == 0).
    float eval_slot_host(int j, int32_t prev_tok, int N, std::vector<float>& full_lg, int a = 0,
                         int parent_node = -1, const int8_t* parents = nullptr) {
        if (is_b6) return eval_slot_host_b6(a, j, prev_tok, N, full_lg, parent_node, parents);
        const std::string pf = "model.dfly_layers.";
        const TInfo& emb = r.ti("model.embed_tokens.weight");
        const TInfo& lm = r.ti("lm_head.weight");
        const void* lmw = r.tw("lm_head.weight");
        h_chain[0] = prev_tok;
        HCK(hipMemcpyAsync(d_prev_one, h_chain, 4, hipMemcpyHostToDevice, st));
        embed_rows(st, emb.fmt, r.tw("model.embed_tokens.weight"), (int)emb.rows(), (int)emb.cols(), d_prev_one, Ec, 1, emb.tensor_scale);
        hipLaunchKernelGGL(k_dfly_cat2, dim3(1), dim3(256), 0, st, (const float*)(Hf + (size_t)j * HID), wf(pf + "hidden_correction.hidden_norm.weight"), (const float*)Ec,
                           wf(pf + "hidden_correction.embed_norm.weight"), hcin, c.rms_eps);
        if (lm_hc.d_jobs) {
            linear_h_multi(st, lm_hc, hcin, 1);
        } else {
            r.lin(pf + "hidden_correction.gate_proj.weight", hcin, G, 1);
            r.lin(pf + "hidden_correction.up_proj.weight", hcin, U, 1);
        }
        hipLaunchKernelGGL(k_swiglu_h, dim3((HID + 255) / 256), dim3(256), 0, st, (const float*)G, (const float*)U, act, (size_t)HID);
        r.lin(pf + "hidden_correction.down_proj.weight", act, Dn, 1);
        hipLaunchKernelGGL(k_dfly_corr, dim3(1), dim3(256), 0, st, (const float*)(Hf + (size_t)j * HID), (const float*)Dn, wf(pf + "confidence_head.proj.weight"),
                           wf(pf + "confidence_head.proj.bias"), hc_h, d_conf);
        if (N > 0) {
            launch_cand_score(lm, lmw, (const int32_t*)(d_cand + (size_t)(j - 1) * N), N);
            HCK(hipMemcpyAsync(h_cscore, d_cscore, (size_t)N * 4, hipMemcpyDeviceToHost, st));
            HCK(hipMemcpyAsync(h_conf, d_conf, 4, hipMemcpyDeviceToHost, st));
            HCK(hipStreamSynchronize(st));
        } else {
            linear_h(st, lm.fmt, lmw, (int)lm.rows(), (int)lm.cols(), hc_h, r.logits, 1, lm.tensor_scale);
            full_lg.resize((size_t)c.vocab);
            HCK(hipMemcpyAsync(full_lg.data(), r.logits, (size_t)c.vocab * 4, hipMemcpyDeviceToHost, st));
            HCK(hipMemcpyAsync(h_conf, d_conf, 4, hipMemcpyDeviceToHost, st));
            HCK(hipStreamSynchronize(st));
        }
        ++n_chain_evals;
        return h_conf[0];
    }

    // Tree-8 + Early-Exit + Probabilistic-aware drafter.
    // Produces a connected topological tree of M <= K + 1 <= 8 nodes rooted at node 0 (xa).
    // - Greedy mode (samp == nullptr || (samp->greedy() && !samp->penalties())):
    //   Uses confidence_head + top-256 lm_head margins to branch top-2 at uncertain slot(s), ordered by decreasing expected reach probability.
    // - Probabilistic mode:
    //   Computes exact sparse draft distributions q_c for each child (without-replacement top-2 branching when enable_tree) for lossless SpecInfer rejection sampling.
    // - Early-exit: stops unrolling hidden_correction + lm_head once the best frontier reach probability drops below early_cut.
    bool draft_tree(int a, int xa, int K, TreeSpec& tree, float* node_conf, float* node_reach, const SampleOpts* samp, const std::vector<int32_t>* tok_hist, std::mt19937_64* rng,
                    std::vector<SparseDist>* node_qdist, float early_cut, bool enable_tree, const std::function<double(float)>& pcal_fn) {
        const double t0 = now_s();
        int N = 0;
        if (!run_block_backbone(a, xa, K, N)) return false;
        Runner::PS pc(&r, "dfly_chain");
        const bool prob_mode = samp != nullptr && (!samp->greedy() || samp->penalties());
        tree = TreeSpec{};
        tree.M = 1;
        tree.tok[0] = xa;
        tree.parent[0] = -1;
        tree.depth[0] = 0;
        node_conf[0] = 1.0f;
        node_reach[0] = 1.0f;
        if (node_qdist) {
            node_qdist->clear();
            node_qdist->resize(1);
        }
        struct Cand {
            int parent;
            int depth;
            int32_t tok;
            float conf;
            float reach;
            SparseDist qdist;
        };
        std::vector<Cand> frontier;
        std::vector<float> full_lg;
        std::vector<int32_t> branch_hist;
        auto expand = [&](int u) {
            const int d_next = (int)tree.depth[u] + 1;
            if (d_next > K) return;
            const float cf = eval_slot_host(d_next, tree.tok[u], N, full_lg, a, u, tree.parent);
            const double p_acc = std::clamp(pcal_fn(cf), 0.02, 0.995);
            const float r_u = node_reach[u];
            if (!prob_mode) {
                // Find top-1 and top-2 tokens + logit gap -> softmax share
                int32_t id1 = 0, id2 = -1;
                float s1 = -3e38f, s2 = -3e38f;
                if (N > 0) {
                    const int32_t* cids = h_cand + (size_t)(d_next - 1) * N;
                    for (int i = 0; i < N; ++i) {
                        const float sc = h_cscore[i];
                        const int32_t id = cids[i];
                        if (sc > s1 || (sc == s1 && id < id1)) { s2 = s1; id2 = id1; s1 = sc; id1 = id; }
                        else if (id != id1 && (sc > s2 || (sc == s2 && id < id2))) { s2 = sc; id2 = id; }
                    }
                } else {
                    for (int i = 0; i < c.vocab; ++i) {
                        const float sc = full_lg[i];
                        if (sc > s1) { s2 = s1; id2 = id1; s1 = sc; id1 = i; }
                        else if (sc > s2) { s2 = sc; id2 = i; }
                    }
                }
                const float r1 = (float)(r_u * p_acc);
                frontier.push_back({u, d_next, id1, cf, r1, {}});
                if (enable_tree && id2 >= 0 && id2 != id1) {
                    const double gap = std::max(0.0, (double)(s1 - s2));
                    const double ratio2 = std::exp(-gap);  // q2 / q1
                    const double p2 = std::min(1.0 - p_acc, p_acc * ratio2 * 0.85);
                    if (p2 > 0.05) {
                        frontier.push_back({u, d_next, id2, (float)std::clamp(p2, 0.01, 0.95), (float)(r_u * p2), {}});
                    }
                }
            } else {
                // Probabilistic mode: build branch history if penalties are active
                const std::vector<int32_t>* hptr = tok_hist;
                if (samp->penalties() && tok_hist) {
                    branch_hist = *tok_hist;
                    int chain_nodes[8], nc = 0;
                    for (int cur = u; cur > 0; cur = tree.parent[cur]) chain_nodes[nc++] = cur;
                    for (int k = nc - 1; k >= 0; --k) branch_hist.push_back(tree.tok[chain_nodes[k]]);
                    hptr = &branch_hist;
                }
                static const std::vector<int32_t> empty_h;
                SparseDist q1;
                if (N > 0) compute_dist_cand(h_cand + (size_t)(d_next - 1) * N, h_cscore, N, *samp, hptr ? *hptr : empty_h, q1);
                else compute_dist_full(full_lg.data(), c.vocab, *samp, hptr ? *hptr : empty_h, q1);
                if (q1.empty()) return;
                const int32_t y1 = sample_from_dist(q1, *rng);
                const float r1 = (float)(r_u * p_acc);
                frontier.push_back({u, d_next, y1, cf, r1, q1});
                if (enable_tree && q1.size() >= 2) {
                    // Second sibling drawn without replacement from q1 \ {y1} (SpecInfer exact tree residual)
                    SparseDist q2;
                    double z2 = 0.0;
                    for (const auto& kv : q1)
                        if (kv.first != y1) z2 += kv.second;
                    if (z2 > 0.08) {
                        q2.reserve(q1.size() - 1);
                        for (const auto& kv : q1)
                            if (kv.first != y1) q2.push_back({kv.first, kv.second / z2});
                        const int32_t y2 = sample_from_dist(q2, *rng);
                        const double p2 = std::min(1.0 - p_acc, z2 * 0.75);
                        if (p2 > 0.05) {
                            frontier.push_back({u, d_next, y2, (float)std::clamp(p2, 0.01, 0.95), (float)(r_u * p2), std::move(q2)});
                        }
                    }
                }
            }
        };

        // Expand root 0 first
        expand(0);
        const int max_nodes = std::min(K + 1, DFLY_BMAX);
        while (tree.M < max_nodes && !frontier.empty()) {
            // Pick frontier node with maximum reach probability (preserves topological order since reach[child] <= reach[parent])
            int best_i = 0;
            for (int i = 1; i < (int)frontier.size(); ++i)
                if (frontier[i].reach > frontier[best_i].reach) best_i = i;
            if (early_cut > 0.f && tree.M > 1 && frontier[best_i].reach < early_cut) {
                ++n_early_exits;
                break;
            }
            Cand chosen = std::move(frontier[best_i]);
            frontier.erase(frontier.begin() + best_i);
            const int idx = tree.M++;
            tree.tok[idx] = chosen.tok;
            tree.parent[idx] = (int8_t)chosen.parent;
            tree.depth[idx] = (uint8_t)chosen.depth;
            node_conf[idx] = chosen.conf;
            node_reach[idx] = chosen.reach;
            if (node_qdist) node_qdist->push_back(std::move(chosen.qdist));
            // Expand newly added node only if we still have room in the tree and its children could beat early_cut
            if (tree.M < max_nodes && chosen.depth < K && (early_cut <= 0.f || chosen.reach >= early_cut)) {
                expand(idx);
            }
        }
        tree.build_anc();
        t_draft += now_s() - t0;
        ++n_draft;
        return true;
    }
};

}  // namespace hy4
