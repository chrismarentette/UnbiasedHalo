// engine/src/nemochonk/nc_kernels.cuh - Native multi-SM (sm_75..sm_120) CUDA kernel interface for Mistral 5 NemoChonk.
#pragma once

#include "nc_gguf.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace strata::nemochonk {

// Runtime SM capability query (cached per device): BF16-TC on sm_80+, FP16-TC on sm_70+, FP32-SIMT on sm < 70 (Pascal)
bool nc_device_has_bf16_tc(int dev_id);
bool nc_use_fp32_prefill(int dev_id);
int  nc_device_sm_version(int dev_id);

inline void nc_check_cublas(cublasStatus_t st, const char* where) {
    if (st != CUBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "[nc] FATAL cuBLAS error %d in %s\n", (int)st, where);
        std::fflush(stderr);
        std::abort();
    }
}

// Decode Q8_1 activation image geometry (16-byte aligned: int8 q[K], float d[K/32], float s[K/32])
inline size_t nc_act_img_dsz(int K) noexcept {
    return ((((size_t)(K >> 5)) * 4u) + 15u) & ~size_t(15);
}
inline size_t nc_act_img_col_bytes(int K) noexcept {
    return (size_t)K + 2u * nc_act_img_dsz(K);
}

// ---- Wide Residual (3 FP32 streams) ----
void nc_embed_to_wide_streams(const __nv_bfloat16* emb_rows, float* streams,
                              int T, int H, int R, cudaStream_t stream);

void nc_wide_read_rmsnorm(const float* streams, const float* d_read_param,
                          const __nv_bfloat16* norm_w, __nv_bfloat16* out,
                          int T, int H, int R, float eps, cudaStream_t stream,
                          bool prebaked = false, uint8_t* out_act_q8 = nullptr);

void nc_wide_write(float* streams, const __nv_bfloat16* update,
                   const __nv_bfloat16* extra_update,
                   const float* d_write_param, const float* d_ret_param,
                   float max_forget, int T, int H, int R, cudaStream_t stream,
                   bool prebaked = false);

// ---- Norms, Activations, Elementwise & Fused Projection Splitters ----
void nc_rmsnorm_bf16(const __nv_bfloat16* in, const __nv_bfloat16* w,
                     __nv_bfloat16* out, int T, int H, float eps, cudaStream_t stream);

void nc_rmsnorm_f32_to_bf16(const float* in, const __nv_bfloat16* w,
                            __nv_bfloat16* out, int T, int H, float eps, cudaStream_t stream,
                            uint8_t* out_act_q8 = nullptr);

void nc_layernorm_bf16(const __nv_bfloat16* in, const __nv_bfloat16* w,
                       const __nv_bfloat16* b, __nv_bfloat16* out,
                       int T, int H, float eps, cudaStream_t stream,
                       uint8_t* out_act_q8 = nullptr);

void nc_clamped_relu2_inplace(__nv_bfloat16* x, int64_t n, float clamp_scale, cudaStream_t stream,
                              uint8_t* out_act_q8 = nullptr, int K_per_tok = 0);

void nc_add_bf16(const __nv_bfloat16* a, const __nv_bfloat16* b,
                 __nv_bfloat16* out, int64_t n, cudaStream_t stream);

void nc_add_f32(float* dst, const float* src, int64_t n, cudaStream_t stream);

void nc_bf16_to_f32(const __nv_bfloat16* in, float* out, int64_t n, cudaStream_t stream,
                    uint8_t* out_act_q8 = nullptr, int K_per_tok = 0);

void nc_concat_bf16(const __nv_bfloat16* a, const __nv_bfloat16* b,
                    __nv_bfloat16* out, int T, int H, cudaStream_t stream);

// Deinterleave fused [T, N_total] into contiguous output buffers (used for T>1 prefill; T=1 is zero-copy!)
void nc_split_6_bf16(const __nv_bfloat16* fused,
                     __nv_bfloat16* o0, int d0,
                     __nv_bfloat16* o1, int d1,
                     __nv_bfloat16* o2, int d2,
                     __nv_bfloat16* o3, int d3,
                     __nv_bfloat16* o4, int d4,
                     __nv_bfloat16* o5, int d5,
                     int T, cudaStream_t stream);

void nc_split_5_bf16(const __nv_bfloat16* fused,
                     __nv_bfloat16* o0, int d0,
                     __nv_bfloat16* o1, int d1,
                     __nv_bfloat16* o2, int d2,
                     __nv_bfloat16* o3, int d3,
                     __nv_bfloat16* o4, int d4,
                     int T, cudaStream_t stream);

void nc_split_4_bf16(const __nv_bfloat16* fused,
                     __nv_bfloat16* o0, int d0,
                     __nv_bfloat16* o1, int d1,
                     __nv_bfloat16* o2, int d2,
                     __nv_bfloat16* o3, int d3,
                     int T, cudaStream_t stream);

void nc_split_2_bf16(const __nv_bfloat16* fused,
                     __nv_bfloat16* o0, int d0,
                     __nv_bfloat16* o1, int d1,
                     int T, cudaStream_t stream);

// ---- BF16 Linear Projections (Vectorized GEMV for M<=4, cuBLAS BF16-TC on sm_80+ / FP16-TC on sm_75 for M>4) ----
void nc_bf16_linear(cublasHandle_t handle,
                    const __nv_bfloat16* A, const __nv_bfloat16* W,
                    __nv_bfloat16* C, int M, int N, int K, cudaStream_t stream,
                    __nv_bfloat16* sm75_scratch = nullptr);

void nc_bf16_linear_f32(cublasHandle_t handle,
                        const __nv_bfloat16* A, const __nv_bfloat16* W,
                        float* C, int M, int N, int K, cudaStream_t stream,
                        __nv_bfloat16* sm75_scratch = nullptr);

#if defined(STRATA_USE_HIP)
// Direct gfx11/gfx12 Wave32 WMMA dense prefill entry points (0 global dequant scratch).
// Return false if unsupported on the current device/alignment/env toggle (caller falls back).
bool nc_hip_bf16_wmma_enabled();
bool nc_hip_q8_0_linear(const __nv_bfloat16* A, const uint8_t* W_q8_0,
                        __nv_bfloat16* C, int M, int N, int K, cudaStream_t stream);
bool nc_hip_q8_0_linear_f32(const __nv_bfloat16* A, const uint8_t* W_q8_0,
                            float* C, int M, int N, int K, int out_stride, cudaStream_t stream);
#endif

// Unified dense linear weight: supports BF16, FP8-E4M3 block-32, F16, F32, Q8_0, Q3_K, Q4_K, Q5_K, Q6_K
struct NcLinearWeight {
    NcQuantType    qtype  = NcQuantType::BF16;
    __nv_bfloat16* bf16   = nullptr;      // [N, K] BF16 when qtype == BF16
    union {
        uint8_t*   raw    = nullptr;      // [N, row_bytes] for FP8_B32 / F16 / F32 / Q*_K / Q8_0
        uint8_t*   fp8;                   // alias for FP8_B32 callers
    };
    uint8_t*       e8m0   = nullptr;      // [N, K/32] UE8M0 block scales when qtype == FP8_B32
    int            N      = 0;
    int            K      = 0;
    bool           is_fp8 = false;        // kept in sync with qtype == FP8_B32 for unit tests
    bool           q6k_packed = false;    // true when raw stores planar [P1 | P2 | P3] Q6_K (210 B/sb)
    int            q6k_plane_rows = 0;    // full allocated N used for nc_q6k_plane_layout when q6k_packed
};

// Dispatch ANY NcLinearWeight type (optional pre-quantized Q8_1 activation image A_act_img + scratch act_scratch)
void nc_linear(cublasHandle_t handle,
               const __nv_bfloat16* A, const NcLinearWeight& W,
               __nv_bfloat16* C, int M,
               __nv_bfloat16* scratch, cudaStream_t stream,
               const uint8_t* A_act_img = nullptr, uint8_t* act_scratch = nullptr,
               size_t scratch_elems = 0);

void nc_linear_f32(cublasHandle_t handle,
                   const __nv_bfloat16* A, const NcLinearWeight& W,
                   float* C, int M,
                   __nv_bfloat16* scratch, cudaStream_t stream,
                   const uint8_t* A_act_img = nullptr, uint8_t* act_scratch = nullptr,
                   size_t scratch_elems = 0, int out_stride = 0);

bool nc_can_cache_linear_bf16(const NcLinearWeight& W);
void nc_cache_linear_bf16(const NcLinearWeight& W, __nv_bfloat16* dst_bf16, cudaStream_t stream);

// ---- K-Quant DP4A / Prefill Dequant / MoE K-Quant CUDA API (nc_kquant_kernels.cu) ----
void nc_quant_bf16_to_act_img(const __nv_bfloat16* x, uint8_t* act_img,
                              int M, int K, cudaStream_t stream);

void nc_dequant_to_bf16(NcQuantType qt, const uint8_t* src, __nv_bfloat16* dst,
                        int64_t total_elems, cudaStream_t stream, bool q6k_packed = false,
                        int64_t q6k_plane_sb = 0);

void nc_dequant_to_f16(NcQuantType qt, const uint8_t* src, __half* dst,
                       int64_t total_elems, cudaStream_t stream, bool q6k_packed = false,
                       int64_t q6k_plane_sb = 0);

void nc_dequant_to_f32(NcQuantType qt, const uint8_t* src, float* dst,
                       int64_t total_elems, cudaStream_t stream, bool q6k_packed = false,
                       int64_t q6k_plane_sb = 0);

void nc_kquant_linear(cublasHandle_t handle,
                      const __nv_bfloat16* A, const uint8_t* A_act_img,
                      const NcLinearWeight& W, __nv_bfloat16* C, int M,
                      __nv_bfloat16* deq_scratch, uint8_t* act_scratch,
                      cudaStream_t stream, size_t scratch_elems = 0);

void nc_kquant_linear_f32(cublasHandle_t handle,
                          const __nv_bfloat16* A, const uint8_t* A_act_img,
                          const NcLinearWeight& W, float* C, int M,
                          __nv_bfloat16* deq_scratch, uint8_t* act_scratch,
                          cudaStream_t stream, size_t scratch_elems = 0, int out_stride = 0);

// Load-time GPU dense repacking: Q8_0 (34B/32w) -> Q4_K (144B/256w), Q5_K (176B/256w), or Q6_K (210B/256w).
// total_elems must be a multiple of 256.
void nc_repack_q8_0_to_kquant(const uint8_t* src_q8_0, uint8_t* dst_kq,
                              int64_t total_elems, NcQuantType dst_qt, cudaStream_t stream);
void nc_repack_f32_to_q8_0(const float* src_f32, uint8_t* dst_q8_0, int64_t total_elems, cudaStream_t stream);

// Load-time Q6_K plane repack (Card C1): 210 B/sb -> planar [P1:192B | P2:16B | P3:2B] (0 extra bytes, 0-ULP).
// dst_planes must not alias src_q6k. total_elems must be a multiple of 256.
void nc_repack_q6k_to_planes(const uint8_t* src_q6k, uint8_t* dst_planes,
                             int64_t total_elems, cudaStream_t stream);

// ---- GDP (Gated Delta Product, num_householder=3, conv_k=4, mamba2 output gate) ----
void nc_gdp_conv1d_silu(const __nv_bfloat16* in, __nv_bfloat16* out,
                        __nv_bfloat16* conv_state, const __nv_bfloat16* conv_w,
                        int T, int C, cudaStream_t stream,
                        __nv_bfloat16* conv_hist = nullptr);

void nc_gdp_conv1d_silu_qkv(const __nv_bfloat16* q_in, __nv_bfloat16* q_out, __nv_bfloat16* q_st, const __nv_bfloat16* q_w, int dq,
                            const __nv_bfloat16* k_in, __nv_bfloat16* k_out, __nv_bfloat16* k_st, const __nv_bfloat16* k_w, int dk,
                            const __nv_bfloat16* v_in, __nv_bfloat16* v_out, __nv_bfloat16* v_st, const __nv_bfloat16* v_w, int dv,
                            int T, cudaStream_t stream,
                            __nv_bfloat16* q_hist = nullptr, __nv_bfloat16* k_hist = nullptr, __nv_bfloat16* v_hist = nullptr);

void nc_gdp_recurrence(const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
                       const __nv_bfloat16* decay_raw, const __nv_bfloat16* beta_raw,
                       const float* A_log, const float* dt_bias,
                       float* ssm_state, __nv_bfloat16* out,
                       int T, int n_heads, int dk, int dv, int n_hh, float decay_lower_bound, cudaStream_t stream,
                       float* ssm_hist = nullptr, bool neg_exp_a_prebaked = false, bool hh_outer = false);

// sp-mega: conv1d+SiLU + recurrence + gated o-norm of one decode token (T = 1) in one launch (bit-identical to the three launches)
void nc_gdp_t1_fused(const __nv_bfloat16* q_in, __nv_bfloat16* q_st, const __nv_bfloat16* q_w,
                     const __nv_bfloat16* k_in, __nv_bfloat16* k_st, const __nv_bfloat16* k_w,
                     const __nv_bfloat16* v_in, __nv_bfloat16* v_st, const __nv_bfloat16* v_w,
                     const __nv_bfloat16* decay_raw, const __nv_bfloat16* beta_raw, const float* A_log, const float* dt_bias,
                     float* ssm_state, const __nv_bfloat16* gate, const __nv_bfloat16* o_norm_w, __nv_bfloat16* out,
                     int n_heads, float decay_lower_bound, float eps, cudaStream_t stream);

size_t nc_gdp_wy_workspace_bytes(int max_sub_T, int n_heads);
bool nc_gdp_wy_prefill(cublasHandle_t cublas, void* workspace, size_t workspace_bytes,
                       const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
                       const __nv_bfloat16* decay_raw, const __nv_bfloat16* beta_raw,
                       const float* A_log, const float* dt_bias,
                       float* ssm_state, __nv_bfloat16* out,
                       int T, int n_heads, float decay_lower_bound, cudaStream_t stream,
                       bool neg_exp_a_prebaked = false, bool hh_outer = false);

// gfx11 Wave32 WMMA fused strided GDP prefill (in-place conv1d+SiLU + WY16 WMMA scan + gated o-norm,
// reading/writing d_fused[T, H*772] directly; eliminates nc_split_6_bf16 and hipBLAS overhead).
bool nc_gdp_prefill_fused_strided_hip(
    void* workspace, size_t workspace_bytes,
    __nv_bfloat16* d_fused,
    __nv_bfloat16* q_conv, __nv_bfloat16* k_conv, __nv_bfloat16* v_conv,
    const __nv_bfloat16* q_w, const __nv_bfloat16* k_w, const __nv_bfloat16* v_w,
    const float* A_log, const float* dt_bias,
    float* ssm_state, const __nv_bfloat16* o_norm_w,
    __nv_bfloat16* d_o, __nv_bfloat16* d_onorm,
    __nv_bfloat16* halo_scratch, size_t halo_elems,
    int T, int n_heads, float decay_lower_bound, float eps, cudaStream_t stream,
    bool neg_exp_a_prebaked = false, bool hh_outer = false);

void nc_gdp_o_norm_gated(const __nv_bfloat16* x, const __nv_bfloat16* z,
                         const __nv_bfloat16* w, __nv_bfloat16* out,
                         int T, int n_heads, int head_v_dim, float eps, cudaStream_t stream,
                         uint8_t* out_act_q8 = nullptr);

// ---- DSA Lightning Indexer + Sparse/Full MQA Attention (NoPE, n_kv=1, d=256) ----
enum class NcKvType : uint8_t {
    BF16 = 0,
    Q8_0 = 1,
    Q4_0 = 2,
};

inline size_t nc_kv_row_bytes(int head_dim, NcKvType kv_type) {
    switch (kv_type) {
        case NcKvType::Q8_0: return (size_t)(head_dim / 32) * 34u;
        case NcKvType::Q4_0: return (size_t)(head_dim / 32) * 18u;
        case NcKvType::BF16:
        default:             return (size_t)head_dim * sizeof(uint16_t);
    }
}

inline const char* nc_kv_type_name(NcKvType kv_type) {
    switch (kv_type) {
        case NcKvType::Q8_0: return "q8_0";
        case NcKvType::Q4_0: return "q4_0";
        case NcKvType::BF16:
        default:             return "bf16";
    }
}

void nc_kv_cache_append(const __nv_bfloat16* k, const __nv_bfloat16* v,
                        void* k_cache, void* v_cache,
                        int pos_start, int T, int head_dim, cudaStream_t stream,
                        NcKvType kv_type = NcKvType::BF16);

void nc_idx_k_cache_append(const __nv_bfloat16* k_idx, __nv_bfloat16* idx_k_cache,
                           int pos_start, int T, int idx_dim, cudaStream_t stream);

void nc_dsa_indexer_topk(const __nv_bfloat16* q_idx, const __nv_bfloat16* w_idx,
                         const __nv_bfloat16* idx_k_cache,
                         float* score_scratch, int32_t* topk_out,
                         int pos_start, int T, int idx_heads, int idx_dim, int topk,
                         cudaStream_t stream, uint32_t* topk_scratch = nullptr,
                         bool use_tc = false, bool scores_only = false);  // nc-fastmtp: scores_only leaves the selection to the caller

void nc_mqa_attention(const __nv_bfloat16* q,
                      const void* k_cache, const void* v_cache,
                      const int32_t* sparse_idx, int topk,
                      __nv_bfloat16* out,
                      float* split_out_scratch, float* split_ml_scratch,
                      int pos_start, int T, int n_heads, int head_dim,
                      cudaStream_t stream,
                      uint8_t* out_act_q8 = nullptr,
                      NcKvType kv_type = NcKvType::BF16,
                      bool use_tc = false);

// ---- Latent Shortcut MoE Router & Native CUDA MXFP4 / K-Quant / Strata S_K Routed Experts ----
void nc_moe_router_topk(const float* router_logits, const float* router_biases,
                        int32_t* topk_ids, float* topk_weights,
                        int T, int E, int K, float routed_scale,
                        bool bias_in_score_space, cudaStream_t stream);

void nc_mxfp4_experts_gpu_batched(
    const __nv_bfloat16* latent_in,
    const uint8_t* const* d_w1_ptrs,
    const uint8_t* const* d_s1_ptrs,
    const uint8_t* const* d_w2_ptrs,
    const uint8_t* const* d_s2_ptrs,
    const int32_t* d_tok_idx,
    const float* d_weights,
    __nv_bfloat16* inter_scratch,
    float* latent_accum,
    int n_tasks, int latent_dim, int inter_dim, float clamp_scale,
    cudaStream_t stream);

struct GpuExpertGroup {
    const uint8_t* w1_packed;
    const uint8_t* w1_scale;
    const uint8_t* w2_packed;
    const uint8_t* w2_scale;
    int32_t tok_offset;
    int32_t count;        // 1..8 tokens in this group
};

// Include planar MXFP4 and Q6_K headers at global scope after GpuExpertGroup is complete.
}  // namespace strata::nemochonk
#include "nc_mxfp4_planar.cuh"
#include "nc_q6k_planar.cuh"
namespace strata::nemochonk {

void nc_mxfp4_w1_act_grouped(
    const __nv_bfloat16* latent_in,
    const GpuExpertGroup* d_groups, int n_groups,
    const int32_t* d_group_tok_ids,
    __nv_bfloat16* inter_out,
    int latent_dim, int inter_dim, float clamp_scale, cudaStream_t stream);

void nc_mxfp4_experts_gpu_grouped(
    const __nv_bfloat16* latent_in,
    const GpuExpertGroup* d_groups, int n_groups,
    const int32_t* d_group_tok_ids,
    const float* d_group_weights,
    __nv_bfloat16* inter_scratch,
    float* latent_accum,
    int latent_dim, int inter_dim, float clamp_scale,
    cudaStream_t stream, bool use_tc = false);

// ---- Planar MXFP4 + UE8M0 delta-packing + column-major sparse W2 zero-skipping decode ----
// Load-time GPU repack from raw GGUF 17B MXFP4_BLK buffers into a 16B-aligned planar expert slot.
void nc_repack_mxfp4_blk_to_planar_gpu(
    const uint8_t* d_raw_w1, const uint8_t* d_raw_w2,
    uint8_t* d_dst_slot, int latent_dim, int inter_dim,
    uint8_t* d_w1_esc_scratch, uint32_t* d_w1_esc_cnt,
    uint8_t* d_w2_esc_scratch, uint32_t* d_w2_esc_cnt,
    uint32_t max_esc_slots, cudaStream_t stream);

// GPU repack from an existing OCP MXFP4 slot (for dynamic LRU promotions) into a planar expert slot.
void nc_repack_mxfp4_ocp_to_planar_gpu(
    const uint8_t* d_ocp_slot,
    size_t w1p_off, size_t w1s_off, size_t w2p_off, size_t w2s_off,
    uint8_t* d_dst_slot, int latent_dim, int inter_dim,
    uint8_t* d_w1_esc_scratch, uint32_t* d_w1_esc_cnt,
    uint8_t* d_w2_esc_scratch, uint32_t* d_w2_esc_cnt,
    uint32_t max_esc_slots, cudaStream_t stream);

// Planar MXFP4 W1 + column-major sparse W2 zero-skipping decode (1..4 routes/group).
// `d_group_esc` may be nullptr when zero escapes exist (100% hit on UD-Q4_K_XL).
void nc_mxfp4_experts_planar_grouped(
    const __nv_bfloat16* latent_in,
    const GpuExpertGroup* d_groups,
    const GpuExpertEsc* d_group_esc,
    int n_groups, int max_group_count,
    const int32_t* d_group_tok_ids,
    const float* d_group_weights,
    __nv_bfloat16* inter_scratch,
    float* latent_accum,
    int latent_dim, int inter_dim, float clamp_scale,
    cudaStream_t stream,
    bool force_split_k_1 = false);

// id:8075d1: engine records the current forward's token count once per forward so the
// grouped-MXFP4 dispatch can pick legacy INT8 for prefill and fp16 for small-M forwards.
void nc_mxfp4_set_forward_tokens(int T);
#if defined(STRATA_USE_HIP)
// hip_wmma_mode: 1 = direct FP16/BF16 WMMA w/ dynamic e<114||e>133 BF16 fallback,
//                2 = zero-spill double-buffered INT8 WMMA.
void nc_mxfp4_experts_gpu_grouped_hip_mode(
    const __nv_bfloat16* latent_in,
    const GpuExpertGroup* d_groups, int n_groups,
    const int32_t* d_group_tok_ids,
    const float* d_group_weights,
    __nv_bfloat16* inter_scratch,
    float* latent_accum,
    int latent_dim, int inter_dim, float clamp_scale,
    cudaStream_t stream, int hip_wmma_mode);
#endif

void nc_kquant_experts_gpu_batched(
    NcQuantType w1_qt, NcQuantType w2_qt,
    const __nv_bfloat16* latent_in, int n_tokens,
    const uint8_t* const* d_w1_ptrs,
    const uint8_t* const* d_w2_ptrs,
    const int32_t* d_tok_idx,
    const float* d_weights,
    __nv_bfloat16* inter_scratch,
    uint8_t* latent_act_scratch,
    uint8_t* inter_act_scratch,
    float* latent_accum,
    int n_tasks, int latent_dim, int inter_dim, float clamp_scale,
    cudaStream_t stream,
    const uint8_t* latent_act_pre = nullptr,
    bool w1_q6k_packed = false,
    bool w2_q6k_packed = false);

void nc_kquant_experts_gpu_grouped(
    NcQuantType w1_qt, NcQuantType w2_qt,
    const __nv_bfloat16* latent_in, int n_tokens,
    const GpuExpertGroup* d_groups, int n_groups, int total_tasks,
    const int32_t* d_group_tok_ids,
    const float* d_group_weights,
    __nv_bfloat16* inter_scratch,
    uint8_t* latent_act_scratch,
    uint8_t* grouped_latent_scratch,
    uint8_t* inter_act_scratch,
    float* latent_accum,
    int latent_dim, int inter_dim, float clamp_scale,
    cudaStream_t stream,
    bool w1_q6k_packed = false,
    bool w2_q6k_packed = false);

// ---- Native CUDA Strata S_K (S4_K / S3_K / S2_K) fwht64 + Q8_1_G64 + DP4A GEMV ----
struct NcBlockQ8_1_G64 {
    int8_t qs[64];
    float d;
    float s;
};

void nc_fwht64_quant_q8_1_gpu(const float* x, NcBlockQ8_1_G64* out, int T, int K, cudaStream_t stream);

void nc_sk_gemv_gpu(const uint8_t* weights, int sk_bits,
                    const NcBlockQ8_1_G64* x_q8, float* out,
                    int nrows, int ncols, cudaStream_t stream);

// Fast GPU argmax for greedy decoding
void nc_argmax_f32(const float* logits, int V, int32_t* d_out_id, float* d_out_val, cudaStream_t stream);
void nc_sample_gumbel_f32(const float* logits, int V, float temp, float min_p, uint64_t seed,
                          int32_t* d_out_id, float* d_out_val, cudaStream_t stream);
void nc_filter_logits_f32(const float* logits, int V, float temp, float min_p,
                          float* d_max_val, int32_t* d_cand_cnt,
                          float* d_cand_val, int32_t* d_cand_id, int max_cands,
                          cudaStream_t stream);

// ---- Vocab Shortlist Projection & Exact Fallback Trigger (QFN --head-vocab / --mtp-draft-vocab port) ----
void nc_gather_rows_bytes(const uint8_t* src, const int32_t* d_row_ids, int row_offset,
                          uint8_t* dst, int n_rows, size_t row_bytes, cudaStream_t stream);

void nc_bf16_row_norm_f32(const __nv_bfloat16* h, int K, float* d_out_norm, cudaStream_t stream);

void nc_weight_tail_max_l2_norm(const NcLinearWeight& W, int row_offset,
                                const uint8_t* d_in_shortlist, int full_vocab,
                                uint32_t* d_max_norm_bits, cudaStream_t stream);

void nc_argmax_remap_f32(const float* logits, int n_short, const int32_t* d_sub_to_id,
                         int32_t* d_out_id, float* d_out_val, cudaStream_t stream);

void nc_head_shortlist_trigger_f32(const float* logits, int n_short, const int32_t* d_sub_to_id,
                                   const float* d_h_norm, float tail_max_norm,
                                   float margin_thresh, bool check_exact_bound,
                                   int32_t* d_out_id, float* d_out_val, int32_t* d_fallback_flag,
                                   float* d_scratch_val, int32_t* d_scratch_id,
                                   cudaStream_t stream);

void nc_scatter_logits_f32(const float* src, int n_short, const int32_t* d_sub_to_id,
                           float* dst, int full_vocab, cudaStream_t stream);

// Asymmetric Peer Experts direct hardware signaling (mapped portable host flags, zero host sync)
void nc_peer_copy_and_signal(const float* src, float* dst_mapped, int n_floats,
                             int* d_blocks_finished, uint32_t* d_flag_dev, uint32_t val,
                             cudaStream_t stream);

// MTP verify rollback: every descriptor copies `bytes` from `hist + accepted * bytes` to `dst` (one launch per GPU
// instead of four cudaMemcpyAsync per GDP block). Byte-exact.
struct NcRollbackDesc {
    void* dst;
    const void* hist;
    unsigned long long bytes;
};
void nc_rollback_copy(const NcRollbackDesc* d_desc, int n_desc, int accepted, size_t max_bytes, cudaStream_t stream);

void nc_wait_flag_ge(const volatile uint32_t* d_flag_dev, uint32_t want_val, cudaStream_t stream,
                     const volatile uint32_t* d_abort_dev = nullptr,
                     uint64_t timeout_ns = 5000000000ULL,
                     uint32_t* d_timed_out = nullptr);

// sp-trunk: fused T == 1 kernels of the MoE routed branch (nc_trunk_fused.inc); bit-identical to the unfused chains
void nc_route_down_fused(const float* streams, const float* read_param, const __nv_bfloat16* norm_w, const __nv_bfloat16* Wg, const __nv_bfloat16* Wd,
                         float* router, __nv_bfloat16* latent, int NG, int ND, float eps, cudaStream_t stream);
void nc_rmsnorm_up_fused(const __nv_bfloat16* in, const __nv_bfloat16* nw, const __nv_bfloat16* Wu, __nv_bfloat16* out, int N, float eps, cudaStream_t stream);

}  // namespace strata::nemochonk
