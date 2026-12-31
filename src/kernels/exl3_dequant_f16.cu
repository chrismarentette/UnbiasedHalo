// src/kernels/exl3_dequant_f16.cu - bounded gfx1151 device-gate hooks for the EXL3 W3 integration seam
// (card 6f3272).  Synthetic/small-tensor integration only; not a full LFM3 model path.
//
// dequant_expert_f16 sequence per matrix:
//   1) existing Wave32 reconstruct_inner kernel decodes the 16x16 trellis tiles into inner FP16 bits [k][n]
//      (no rotations/scales; same portable lane mapping as the host parity harness);
//   2) left Hadamard-128 finish kernel (one block per 128-input band per column, 128 threads): inner -> F32,
//      H_128, multiply suh into f32_scratch;
//   3) right Hadamard-128 finish kernel (one block per 128-output band per row): H_128, multiply svh, convert to
//      FP16 RNE and write the transposed engine layout (interleaved gate/up rows 2r/2r+1; plain down rows).
// GEMM and swiglu are minimal reference-shaped kernels so the prompt orchestration can be captured in a HIP graph
// and compared against the host reference.  All buffers are caller-provided (capture-safe: no allocations/copies).
#include "strata/kernels/exl3_wave32.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/prefill/exl3_integration.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>

namespace strata::prefill::exl3 {
namespace {

using strata::kernels::f16_from_f32;
using strata::kernels::f32_from_f16;
using namespace strata::kernels::exl3_w32;

constexpr int kHad = 128;
constexpr float kHadScale = 0.08838834764831845f;   // 1/sqrt(128)

__device__ __forceinline__ void had128_block(float* v, int idx) {
#pragma unroll
    for (int h = 1; h < kHad; h <<= 1) {
        const float a = v[idx];
        const float b = v[idx ^ h];
        __syncthreads();
        v[idx] = (idx & h) ? (b - a) : (a + b);
        __syncthreads();
    }
    v[idx] *= kHadScale;
}

__global__ void exl3_w3_left_had_kernel(const uint16_t* __restrict__ inner16, const uint16_t* __restrict__ suh,
                                         float* __restrict__ out32, int k, int n) {
    __shared__ float v[kHad];
    const int col = (int) blockIdx.x;       // 0..n-1
    const int kb = (int) blockIdx.y * kHad; // 0..k-1 in 128-row bands
    const int r = (int) threadIdx.x;
    v[r] = f32_from_f16(inner16[(size_t) (kb + r) * n + col]);
    __syncthreads();
    had128_block(v, r);
    out32[(size_t) (kb + r) * n + col] = v[r] * f32_from_f16(suh[kb + r]);
}

// role 0=gate, 1=up (interleaved rows 2*n_idx+role), 2=down (row n_idx); dst row stride = k (input count).
__global__ void exl3_w3_right_had_kernel(const float* __restrict__ in32, const uint16_t* __restrict__ svh,
                                         uint16_t* __restrict__ dst, int k, int n, int role) {
    __shared__ float v[kHad];
    const int row = (int) blockIdx.x;       // 0..k-1 (input index)
    const int nb = (int) blockIdx.y * kHad; // 0..n-1 in 128-output bands
    const int c = (int) threadIdx.x;
    v[c] = in32[(size_t) row * n + (nb + c)];
    __syncthreads();
    had128_block(v, c);
    const float scaled = v[c] * f32_from_f16(svh[nb + c]);
    const int n_idx = nb + c;
    const size_t out_row = (role == 2) ? (size_t) n_idx : (size_t) (2 * n_idx + role);
    dst[out_row * (size_t) k + (size_t) row] = f16_from_f32(scaled);
}

__global__ void exl3_w3_gemm_f16_kernel(const uint16_t* __restrict__ x, const uint16_t* __restrict__ w,
                                        float* __restrict__ y, int64_t T, int64_t N, int64_t K) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * N) return;
    const int64_t t = i / N, n = i % N;
    float acc = 0.0f;
    for (int64_t k = 0; k < K; ++k) {
        acc += f32_from_f16(x[t * K + k]) * f32_from_f16(w[n * K + k]);
    }
    y[i] = acc;
}

__global__ void exl3_w3_swiglu_kernel(const float* __restrict__ gu, uint16_t* __restrict__ h16, int64_t rows,
                                      int64_t n_ff) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * n_ff) return;
    const int64_t r = i / n_ff, j = i % n_ff;
    const float g = gu[r * (2 * n_ff) + 2 * j];
    const float u = gu[r * (2 * n_ff) + 2 * j + 1];
    h16[i] = f16_from_f32(g / (1.0f + expf(-g)) * u);
}

bool launch_checked(const char* where) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "exl3_w3 %s launch: %s\n", where, cudaGetErrorString(e));
        return false;
    }
    return true;
}

bool dequant_one_matrix(Exl3DevicePromptCtx* ctx, const uint8_t* blob, const MatrixLayout& m, int role,
                        uint16_t* dst, cudaStream_t stream) {
    const int k = (int) m.shape.k, n = (int) m.shape.n;
    const int K = m.shape.K, k2 = 2 * K, cb = m.shape.cb;
    if (k <= 0 || n <= 0 || k % kHad || n % kHad || K < 1 || K > 8 || cb < 0 || cb > 2) {
        std::fprintf(stderr, "exl3_w3 dequant: unsupported matrix k=%d n=%d K=%d cb=%d\n", k, n, K, cb);
        return false;
    }
    const size_t elems = (size_t) k * (size_t) n;
    if (!ctx->inner_f16 || !ctx->f32_scratch || ctx->inner_elems < elems || ctx->f32_elems < elems) {
        std::fprintf(stderr, "exl3_w3 dequant: scratch too small for k=%d n=%d\n", k, n);
        return false;
    }
    const uint8_t* base = blob + m.suh_off;
    Wave32ReconstructArgs ra;
    ra.m = make_wave32_mat(reinterpret_cast<const uint32_t*>(base + 2 * (k + n)),
                           reinterpret_cast<const uint16_t*>(base),
                           reinterpret_cast<const uint16_t*>(base + 2 * k), k, n, k2, cb);
    ra.dst = ctx->inner_f16;
    ra.dst_stride = n;
    if (!supported_wave32(ra.m)) {
        std::fprintf(stderr, "exl3_w3 dequant: Wave32 dispatch refuses k=%d n=%d k2=%d cb=%d\n", k, n, k2, cb);
        return false;
    }
    if (!launch_wave32_reconstruct_inner(ra, stream)) return false;
    const dim3 left_grid((unsigned) n, (unsigned) (k / kHad));
    exl3_w3_left_had_kernel<<<left_grid, kHad, 0, stream>>>(
        ctx->inner_f16, reinterpret_cast<const uint16_t*>(base), ctx->f32_scratch, k, n);
    if (!launch_checked("left_had")) return false;
    const dim3 right_grid((unsigned) k, (unsigned) (n / kHad));
    exl3_w3_right_had_kernel<<<right_grid, kHad, 0, stream>>>(
        ctx->f32_scratch, reinterpret_cast<const uint16_t*>(base + 2 * k), dst, k, n, role);
    return launch_checked("right_had");
}

bool device_dequant(void* raw, const uint8_t* blob, const ExpertDequantLayout& lay, uint16_t* gu16,
                    uint16_t* down16, void* stream_v) {
    auto* ctx = static_cast<Exl3DevicePromptCtx*>(raw);
    if (!ctx || !blob || !gu16 || !down16) return false;
    ++ctx->dequant_calls;
    std::string err;
    if (!validate_expert_dequant_layout(lay, lay.gate.shape.k, lay.up.shape.n, &err)) {
        std::fprintf(stderr, "exl3_w3 dequant: %s\n", err.c_str());
        return false;
    }
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(
        stream_v != nullptr ? stream_v : ctx->stream);
    if (!dequant_one_matrix(ctx, blob, lay.gate, 0, gu16, stream)) return false;
    if (!dequant_one_matrix(ctx, blob, lay.up, 1, gu16, stream)) return false;
    if (!dequant_one_matrix(ctx, blob, lay.down, 2, down16, stream)) return false;
    return true;
}

bool device_gemm(void* raw, const uint16_t* x, const uint16_t* w, float* y, int64_t T, int64_t N, int64_t K,
                 void* stream_v) {
    auto* ctx = static_cast<Exl3DevicePromptCtx*>(raw);
    if (!ctx || !x || !w || !y || T <= 0 || N <= 0 || K <= 0) return false;
    ++ctx->gemm_calls;
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(
        stream_v != nullptr ? stream_v : ctx->stream);
    const int64_t total = T * N;
    const int threads = 256;
    const unsigned blocks = (unsigned) ((total + threads - 1) / threads);
    exl3_w3_gemm_f16_kernel<<<blocks, threads, 0, stream>>>(x, w, y, T, N, K);
    return launch_checked("gemm_f16");
}

bool device_swiglu(void* raw, const float* gu, uint16_t* h16, int64_t rows, int64_t n_ff, void* stream_v) {
    auto* ctx = static_cast<Exl3DevicePromptCtx*>(raw);
    if (!ctx || !gu || !h16 || rows <= 0 || n_ff <= 0) return false;
    ++ctx->swiglu_calls;
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(
        stream_v != nullptr ? stream_v : ctx->stream);
    const int64_t total = rows * n_ff;
    const int threads = 256;
    const unsigned blocks = (unsigned) ((total + threads - 1) / threads);
    exl3_w3_swiglu_kernel<<<blocks, threads, 0, stream>>>(gu, h16, rows, n_ff);
    return launch_checked("swiglu");
}

}  // namespace

Exl3PromptHooks make_exl3_device_prompt_hooks(Exl3DevicePromptCtx* ctx) {
    Exl3PromptHooks h;
    h.ctx = ctx;
    h.resolve_expert = &exl3_device_resolve_expert;
    h.dequant_expert_f16 = &device_dequant;
    h.gemm_f16 = &device_gemm;
    h.swiglu_interleaved = &device_swiglu;
    return h;
}

}  // namespace strata::prefill::exl3
