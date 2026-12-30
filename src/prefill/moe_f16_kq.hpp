// src/prefill/moe_f16_kq.hpp - gfx11: the K-quant prompt experts on the F16 matrix cores (moe_f16_kq.cu; the switch,
// STRATA_PF_F16=1 with STRATA_PF_FUSED_KQ=1, is moe_f16_common.cuh's).  The F16-activation pair (mixed_h -> FP16 H)
// is selected by native_f16_act() when both products are K-quant kernels.
// Internal to moe_fused_iq.cu, which owns the native experts' tables and launches.
#pragma once

#include <cstdint>

#include <cuda_runtime.h>

#include "strata/prefill/moe_fused.hpp"
#include "strata/prefill/moe_fused_iq.hpp"

namespace strata::prefill::fused::f16kq {

/// The gate/up type has a kernel here (and this build has gfx11 device code).
bool covers(int gu_type);

/// Gate/up, SwiGLU and H for experts [b.e0, b.e1).  `ts`, `tiles`, `off` are fused::group's tables (at most
/// `work_bound` tiles); `n` the layer's routed rows over `n_expert` experts; `src` maps routed rows to token rows.
/// f16_act=false: `act` is the int8 activation (quantize_act_native) and `out` is int8 H (act_bytes).  f16_act=true:
/// `act` is the row-major FP16 activation (mixed_h, stride kF16N*2 bytes), `out` is saturated FP16 H
/// ([routed row][kF16FF], stride kF16FF*2 bytes) for the matching down call, and weights use the exact baseline
/// FP32 dequant formula with one RN FP16 conversion (kernels/cuda/iq_kernels.cu dq_q4_k/dq_q5_k/dq_q5_1/dq_q6_k).
void gate_up(const Batch& b, const NativeGeom& g, const int32_t* ts, const int2* tiles, const int32_t* off, int64_t n,
             int n_expert, int64_t work_bound, const uint8_t* act, const int32_t* src, uint8_t* out, cudaStream_t s,
             bool f16_act);

/// The down type has a kernel here (Q5_1; Q5_K / Q6_K when the compiled n_ff is a multiple of 256).
bool covers_down(int d_type);
/// Down for the same experts and tiles: H (`h`; int8 blocks when f16_act=false, row-major FP16 when true) to the
/// routed rows' FP32 outputs in `dm`.  f16_act=true uses the same exact-baseline FP32 weight decode.
void down(const Batch& b, const NativeGeom& g, const int32_t* ts, const int2* tiles, const int32_t* off, int64_t n, int n_expert,
          int64_t work_bound, const uint8_t* h, float* dm, cudaStream_t s, bool f16_act);

}  // namespace strata::prefill::fused::f16kq
