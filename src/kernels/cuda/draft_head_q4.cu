// src/kernels/cuda/draft_head_q4.cu - see include/strata/kernels/draft_head_q4.hpp.
//
// Ported from the PolyStrata engine's curated draft-head kernels (libosmos f8f9c86 / e7767d7): the planar-Q4_0
// activation quantizer and the fused GEMV + per-CTA top-16 kernel (`dhq4_gemv_topk_nc_kernel` there), with three
// deliberate deltas.  (1) The shared-memory activation tile is 80 blocks wide instead of 64, so the strata QFN
// geometry (n_embd = 2560) fits the single-tile path beside the strata-q4 Qwen4 one (2048).  (2) Each CTA also
// accumulates an ONLINE (max, sum) over the logits it scored and hands its sum to the merge, which rescales it to
// the global max: the top probability keeps the full softmax denominator even though the logits never reach DRAM,
// which is what `--spec-min-p`'s chain gating reads.  (3) Only the single-column instantiation exists - this
// engine scores ONE draft row per chain step (the MTP chain's `record_rest` is T = 1 by construction) - and the
// merge maps the winning row through the draft vocabulary itself, so no separate `map_ids` launch follows.
#include "strata/kernels/draft_head_q4.hpp"
#include "strata/kernels/dp4a.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace strata::kernels {
namespace {

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e)); std::exit(1); }
}

constexpr int kTileBlks = kQ4FusedMaxNIn / 32;   // 80: one smem tile holds the whole activation row

inline size_t align256(size_t n) { return (n + 255u) & ~size_t(255u); }

__device__ __forceinline__ float dhq4_warp_sum_f32(float x) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o, 32);
    return x;
}

__device__ __forceinline__ float dhq4_warp_max_f32(float x) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, o, 32));
    return x;
}

__device__ __forceinline__ int dhq4_warp_sum_i32(int x) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o, 32);
    return x;
}

template <typename T>
__device__ __forceinline__ T dhq4_ldg(const T* p) {
#if defined(__HIPCC__)
    return *p;
#else
    return __ldg(p);
#endif
}

// Quantizes one FP32 row of `n_in` elements into planar int8 `xq`, FP32 block scales `xd`, and the precomputed
// `xsum_neg8 = -8 * sum(q)` per block - the Q4_0 dot product's -8 bias term, hoisted out of the row loop over
// the (10K..250K) vocabulary rows into the one time the activation is touched.
// Grid: (nb + 7) / 8 blocks of 256, one warp per 32-element block.
__global__ void __launch_bounds__(256) dhq4_quant_act_kernel(const float* __restrict__ x, int n_in, int8_t* __restrict__ xq,
                                                             float* __restrict__ xd, int32_t* __restrict__ xsum_neg8) {
    const int nb = n_in >> 5;
    const int blk = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (blk >= nb) return;
    const float v = dhq4_ldg(x + (size_t) blk * 32u + lane);
    const float amax = dhq4_warp_max_f32(fabsf(v));
    const float d = amax / 127.0f;
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * inv);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    xq[(size_t) blk * 32u + lane] = (int8_t) q;
    const int qsum = dhq4_warp_sum_i32(q);
    if (lane == 0) {
        xd[(size_t) blk] = d;
        xsum_neg8[(size_t) blk] = -8 * qsum;
    }
}

// Repacks interleaved ggml Q4_0 rows (18 bytes per 32-element block: fp16 d, 16 bytes of nibbles) into the planar
// (codes, scales) layout, byte-exactly. One thread per block; the nibble loads are byte-wise because an 18-byte
// stride never aligns the 16-byte payload.
__global__ void dhq4_pack_planar_kernel(const uint8_t* __restrict__ rows, int64_t total_blocks,
                                        uint4* __restrict__ codes_u4, uint16_t* __restrict__ scales) {
    const int64_t bi = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (bi >= total_blocks) return;
    const uint8_t* blk = rows + bi * 18u;
    scales[bi] = (uint16_t) blk[0] | ((uint16_t) blk[1] << 8);
    const uint8_t* q = blk + 2;
    uint32_t w[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int o = k * 4;
        w[k] = (uint32_t) q[o] | ((uint32_t) q[o + 1] << 8) | ((uint32_t) q[o + 2] << 16) | ((uint32_t) q[o + 3] << 24);
    }
    codes_u4[bi] = make_uint4(w[0], w[1], w[2], w[3]);
}

// One CTA = 8 warps striding its row range; each lane takes every 32nd of the row's `nb` 32-element blocks, the
// block's dot product against the staged int8 activation is eight `dp4a` instructions, and the lane group's
// descending top-16 lives in registers (lanes 0..15), merging through the dead activation tile in shared memory
// at the end into `cval` / `cidx`. The (value, row) insertion order matches the sampler's greedy argmax: greater
// wins, equal takes the lower row. The online (max, sum) pair every lane keeps over its CTA's logits is the
// per-CTA softmax partial; all lanes see the same reduced logit, so lane 0 alone reports it.
__global__ void __launch_bounds__(256) dhq4_gemv_topk_kernel(const uint4* __restrict__ codes_u4,
                                                             const uint16_t* __restrict__ scales,
                                                             const int32_t* __restrict__ xq_i32,
                                                             const float* __restrict__ xd,
                                                             const int32_t* __restrict__ xsum_neg8, int n_in,
                                                             int64_t n_rows, int n_blocks, float scale, float* cval,
                                                             int32_t* cidx, float* bsum) {
    union Smem {
        struct {
            int32_t xq[8][kTileBlks];
            float xd[kTileBlks];
            int32_t xs[kTileBlks];
        } act;
        struct {
            float wv[8][kQ4FusedTopK];
            int32_t wi[8][kQ4FusedTopK];
        } top;
    };
    __shared__ Smem smem;
    __shared__ float wm[8], wp[8];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nb = n_in >> 5;
    const int tot_words = nb * 8;
    for (int i = tid; i < tot_words; i += 256) {
        const int w = i & 7;
        const int tb = i >> 3;
        smem.act.xq[w][tb] = xq_i32[(size_t) tb * 8 + w];
    }
    for (int i = tid; i < nb; i += 256) {
        smem.act.xd[i] = xd[i];
        smem.act.xs[i] = xsum_neg8[i];
    }
    __syncthreads();
    float top_v = -INFINITY;
    int32_t top_i = 0x7fffffff;
    float min_v = -INFINITY;
    float run_m = -FLT_MAX;   // online (max, sum) over this CTA's logits; -FLT_MAX keeps empty CTAs out of NaN
    float run_s = 0.0f;
    const int64_t chunk = (n_rows + n_blocks - 1) / n_blocks;
    const int64_t r_begin = (int64_t) blockIdx.x * chunk;
    const int64_t r_end = r_begin + chunk > n_rows ? n_rows : r_begin + chunk;
    for (int64_t r = r_begin + (int64_t) warp; r < r_end; r += 8) {
        float acc = 0.0f;
        for (int tb = lane; tb < nb; tb += 32) {
            const size_t idx = (size_t) r * nb + (size_t) tb;
            const uint4 w = dhq4_ldg(codes_u4 + idx);
            const float dw = __half2float(__ushort_as_half(dhq4_ldg(scales + idx)));
            const int lo0 = (int) (w.x & 0x0F0F0F0Fu);
            const int lo1 = (int) (w.y & 0x0F0F0F0Fu);
            const int lo2 = (int) (w.z & 0x0F0F0F0Fu);
            const int lo3 = (int) (w.w & 0x0F0F0F0Fu);
            const int hi0 = (int) ((w.x >> 4) & 0x0F0F0F0Fu);
            const int hi1 = (int) ((w.y >> 4) & 0x0F0F0F0Fu);
            const int hi2 = (int) ((w.z >> 4) & 0x0F0F0F0Fu);
            const int hi3 = (int) ((w.w >> 4) & 0x0F0F0F0Fu);
            // Operand order swapped from the PolyStrata original (the signed int8 activation in the signed
            // slot, the 0..15 nibbles in the other): identical results on this HIP target, where the
            // hip_compat `__dp4a` signs BOTH operands (v_dot4_i32_iu8 with both `signed` flags set), and
            // bitwise-safe on CUDA, whose dp4a treats only its FIRST operand as signed.
            int s = smem.act.xs[tb];
            s = STRATA_DP4A(smem.act.xq[0][tb], lo0, s);
            s = STRATA_DP4A(smem.act.xq[1][tb], lo1, s);
            s = STRATA_DP4A(smem.act.xq[2][tb], lo2, s);
            s = STRATA_DP4A(smem.act.xq[3][tb], lo3, s);
            s = STRATA_DP4A(smem.act.xq[4][tb], hi0, s);
            s = STRATA_DP4A(smem.act.xq[5][tb], hi1, s);
            s = STRATA_DP4A(smem.act.xq[6][tb], hi2, s);
            s = STRATA_DP4A(smem.act.xq[7][tb], hi3, s);
            acc = fmaf(dw * smem.act.xd[tb], (float) s, acc);
        }
        const float val = dhq4_warp_sum_f32(acc) * scale;
        const int32_t ri = (int32_t) r;
        if (val >= min_v) {
            const int32_t min_i = __shfl_sync(0xffffffffu, top_i, 15, 32);
            if (val > min_v || ri < min_i) {
                const bool beat = (lane < 16) && (val > top_v || (val == top_v && ri < top_i));
                const unsigned mask = __ballot_sync(0xffffffffu, beat) & 0xFFFFu;
                const int pos = __ffs(mask) - 1;
                const float prev_v = __shfl_up_sync(0xffffffffu, top_v, 1, 32);
                const int32_t prev_i = __shfl_up_sync(0xffffffffu, top_i, 1, 32);
                if (lane == pos) {
                    top_v = val;
                    top_i = ri;
                } else if (lane > pos && lane < 16) {
                    top_v = prev_v;
                    top_i = prev_i;
                }
                min_v = __shfl_sync(0xffffffffu, top_v, 15, 32);
            }
        }
        // every lane holds the same `val` (the full butterfly reduction above), so the online pair stays
        // lane-identical without a rescaling shuffle - lane 0 is the warp's reporter
        const float nm = fmaxf(run_m, val);
        run_s = run_s * __expf(run_m - nm) + __expf(val - nm);
        run_m = nm;
    }
    __syncthreads();
    if (lane < kQ4FusedTopK) {
        smem.top.wv[warp][lane] = top_v;
        smem.top.wi[warp][lane] = top_i;
    }
    if (lane == 0) {
        wm[warp] = run_m;
        wp[warp] = run_s;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        // the CTA's (max, sum) = rescale the 8 warps' partials onto wm[0]; equals its top-1 (cval entry 0)
        float m = wm[0], s = wp[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) {
            const float nm = fmaxf(m, wm[w]);
            s = s * __expf(m - nm) + wp[w] * __expf(wm[w] - nm);
            m = nm;
        }
        bsum[blockIdx.x] = s;
    }
    if (warp == 0) {
        int head = 0;
        for (int k = 0; k < kQ4FusedTopK; ++k) {
            float bv = (lane < 8 && head < kQ4FusedTopK) ? smem.top.wv[lane][head] : -INFINITY;
            int32_t bi = (lane < 8 && head < kQ4FusedTopK) ? smem.top.wi[lane][head] : 0x7fffffff;
            int bwho = lane;
#pragma unroll
            for (int o = 4; o >= 1; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, o, 32);
                const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, o, 32);
                const int owho = __shfl_xor_sync(0xffffffffu, bwho, o, 32);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                    bwho = owho;
                }
            }
            if (lane == 0) {
                const size_t out_o = (size_t) blockIdx.x * kQ4FusedTopK + (size_t) k;
                cval[out_o] = bv;
                cidx[out_o] = (bv == -INFINITY) ? -1 : bi;
            }
            if (lane == bwho && head < kQ4FusedTopK) ++head;
        }
    }
}

// The merge over the CTAs' candidate lists: one 256-thread block strides the n_blocks * 16 (value, row) pairs,
// keeps the global argmax (ties: lower row, the sampler's order), then rescales every CTA's softmax partial onto
// the winning logit: prob = 1 / sum_b bsum[b] * exp(lmax_b - lmax), `lmax_b = cval[b][0]` (the lists are sorted).
__global__ void __launch_bounds__(256) dhq4_topk_merge_kernel(const float* __restrict__ cval,
                                                              const int32_t* __restrict__ cidx,
                                                              const float* __restrict__ bsum, int n_blocks,
                                                              const int32_t* __restrict__ vocab_dev,
                                                              int32_t* __restrict__ out_id,
                                                              float* __restrict__ out_prob) {
    __shared__ float sv[8];
    __shared__ int si[8];
    __shared__ float smax;
    __shared__ float spart[8];
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int total = n_blocks * kQ4FusedTopK;
    float bv = -INFINITY;
    int32_t bi = 0x7fffffff;
    for (int j = tid; j < total; j += 256) {
        const int32_t i = cidx[j];
        if (i < 0) continue;
        const float v = cval[j];
        if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, bv, o, 32);
        const int32_t oi = __shfl_down_sync(0xffffffffu, bi, o, 32);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { sv[warp] = bv; si[warp] = bi; }
    __syncthreads();
    if (warp == 0) {
        bv = lane < 8 ? sv[lane] : -INFINITY;
        bi = lane < 8 ? si[lane] : 0x7fffffff;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, o, 32);
            const int32_t oi = __shfl_down_sync(0xffffffffu, bi, o, 32);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) smax = bv;
    }
    __syncthreads();
    const float M = smax;
    float s = 0.0f;
    if (M > -INFINITY) {
        for (int b = tid; b < n_blocks; b += 256) {
            if (cidx[b * kQ4FusedTopK] < 0) continue;   // a CTA that scored no rows contributes nothing
            s += bsum[b] * __expf(cval[b * kQ4FusedTopK] - M);
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o, 32);
    if (lane == 0) spart[warp] = s;
    __syncthreads();
    if (tid != 0) return;
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot += spart[w];
    *out_id = (bi < 0x7fffffff) ? (vocab_dev ? vocab_dev[bi] : bi) : 0;
    *out_prob = tot > 0.0f ? (1.0f / tot) : 0.0f;
}

}  // namespace

std::size_t q4_fused_head_bytes(int n_in, int64_t n_rows) {
    const size_t nb = (size_t) (n_in / 32);
    return align256((size_t) n_rows * nb * 16u) + align256((size_t) n_rows * nb * sizeof(uint16_t));
}

std::size_t q4_fused_act_bytes(int n_in) {
    const size_t nb = (size_t) (n_in / 32);
    return align256((size_t) n_in) + align256(nb * sizeof(float)) + align256(nb * sizeof(int32_t));
}

std::size_t q4_fused_cval_bytes(int n_blocks) { return (size_t) n_blocks * kQ4FusedTopK * sizeof(float); }
std::size_t q4_fused_cidx_bytes(int n_blocks) { return (size_t) n_blocks * kQ4FusedTopK * sizeof(int32_t); }
std::size_t q4_fused_bsum_bytes(int n_blocks) { return (size_t) n_blocks * sizeof(float); }

int q4_fused_n_blocks(int64_t n_rows, int sm_count) {
    int max_b = (int) ((n_rows + 255) / 256);
    if (max_b < 1) max_b = 1;
    if (max_b > kQ4FusedMaxBlocks) max_b = kQ4FusedMaxBlocks;
    if (sm_count > 0 && sm_count <= max_b) return (max_b / sm_count) * sm_count;
    return max_b;
}

void q4_fused_pack(const void* q4_rows, int n_in, int64_t n_rows, void* planar, void* stream) {
    if (!q4_rows || !planar || !q4_fused_head_supported(n_in) || n_rows <= 0) {
        std::fprintf(stderr, "q4_fused_pack: invalid pointer or shape\n");
        return;
    }
    const size_t codes_bytes = align256((size_t) n_rows * (size_t) (n_in / 2));
    uint4* codes_u4 = reinterpret_cast<uint4*>(planar);
    uint16_t* scales = reinterpret_cast<uint16_t*>(static_cast<uint8_t*>(planar) + codes_bytes);
    const int64_t total_blocks = n_rows * (int64_t) (n_in / 32);
    const unsigned grid = (unsigned) ((total_blocks + 255) / 256);
    dhq4_pack_planar_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>((const uint8_t*) q4_rows, total_blocks, codes_u4,
                                                                      scales);
    check("q4_fused_pack");
}

void q4_fused_gemv_topk(const void* planar, const float* x, void* act, float* cval, int32_t* cidx, float* bsum,
                        int n_in, int64_t n_rows, int n_blocks, float scale, void* stream) {
    if (!planar || !x || !act || !cval || !cidx || !bsum || !q4_fused_head_supported(n_in) || n_rows <= 0 ||
        n_blocks < 1 || n_blocks > kQ4FusedMaxBlocks) {
        std::fprintf(stderr, "q4_fused_gemv_topk: invalid pointer or shape\n");
        return;
    }
    const int nb = n_in / 32;
    const size_t codes_bytes = align256((size_t) n_rows * (size_t) (n_in / 2));
    const uint4* codes_u4 = reinterpret_cast<const uint4*>(planar);
    const uint16_t* scales = reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(planar) + codes_bytes);
    uint8_t* ab = static_cast<uint8_t*>(act);
    const size_t xq_bytes = align256((size_t) n_in);
    const size_t xd_bytes = align256((size_t) nb * sizeof(float));
    int8_t* xq = reinterpret_cast<int8_t*>(ab);
    float* xd = reinterpret_cast<float*>(ab + xq_bytes);
    int32_t* xs = reinterpret_cast<int32_t*>(ab + xq_bytes + xd_bytes);
    dhq4_quant_act_kernel<<<(unsigned) ((nb + 7) / 8), 256, 0, (cudaStream_t) stream>>>(x, n_in, xq, xd, xs);
    check("q4_fused_quant_act");
    dhq4_gemv_topk_kernel<<<(unsigned) n_blocks, 256, 0, (cudaStream_t) stream>>>(
        codes_u4, scales, reinterpret_cast<const int32_t*>(xq), xd, xs, n_in, n_rows, n_blocks, scale, cval, cidx, bsum);
    check("q4_fused_gemv_topk");
}

void q4_fused_topk_merge(const float* cval, const int32_t* cidx, const float* bsum, int n_blocks,
                         const int32_t* vocab_dev, int32_t* out_id, float* out_prob, void* stream) {
    if (!cval || !cidx || !bsum || !out_id || !out_prob || n_blocks < 1 || n_blocks > kQ4FusedMaxBlocks) {
        std::fprintf(stderr, "q4_fused_topk_merge: invalid pointer or shape\n");
        return;
    }
    dhq4_topk_merge_kernel<<<1, 256, 0, (cudaStream_t) stream>>>(cval, cidx, bsum, n_blocks, vocab_dev, out_id,
                                                                 out_prob);
    check("q4_fused_topk_merge");
}

}  // namespace strata::kernels
