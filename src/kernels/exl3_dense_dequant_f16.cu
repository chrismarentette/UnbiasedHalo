// src/kernels/exl3_dense_dequant_f16.cu - gfx1151 device dense EXL3 dequant-once FP16 row-layout hook (card bc7a5a).
// Math matches tests/hip/exl3_dense_tiny_gate.cu and the CPU reference dequant_dense_exl3_matrix_cpu:
//   Wave32 reconstruct inner W' -> left Hadamard-128 + suh -> right Hadamard-128 + svh -> w16[j*k + i] (engine row
//   layout [n][k]).  Stream-ordered on the caller stream; all buffers caller-provided (capture-safe; no alloc).
#include "strata/kernels/exl3_dense_dequant_f16.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>

#include "strata/kernels/exl3_wave32.hpp"
#include "strata/kernels/f16_bits.hpp"

namespace strata::kernels::exl3_dense {
namespace {

using strata::prefill::exl3::DenseDequantLayout;
using namespace strata::kernels::exl3_w32;

constexpr int kHad = 128;
constexpr float kHadScale = 0.08838834764831845f;

__device__ __forceinline__ void dense_dequant_had128(float* v, int idx) {
#pragma unroll
    for (int h = 1; h < kHad; h <<= 1) {
        const float a = v[idx], b = v[idx ^ h];
        __syncthreads();
        v[idx] = (idx & h) ? (b - a) : (a + b);
        __syncthreads();
    }
    v[idx] *= kHadScale;
}

__global__ void exl3_dense_dequant_left_had_kernel(const uint16_t* __restrict__ inner16,
                                                   const uint16_t* __restrict__ suh,
                                                   float* __restrict__ out32, int k, int n) {
    __shared__ float v[kHad];
    const int col = (int) blockIdx.x;
    const int kb = (int) blockIdx.y * kHad;
    const int r = (int) threadIdx.x;
    v[r] = strata::kernels::f32_from_f16(inner16[(size_t) (kb + r) * n + col]);
    __syncthreads();
    dense_dequant_had128(v, r);
    out32[(size_t) (kb + r) * n + col] = v[r] * strata::kernels::f32_from_f16(suh[kb + r]);
}

__global__ void exl3_dense_dequant_right_had_kernel(const float* __restrict__ in32,
                                                    const uint16_t* __restrict__ svh,
                                                    uint16_t* __restrict__ dst, int k, int n) {
    __shared__ float v[kHad];
    const int row = (int) blockIdx.x;
    const int nb = (int) blockIdx.y * kHad;
    const int c = (int) threadIdx.x;
    v[c] = in32[(size_t) row * n + (nb + c)];
    __syncthreads();
    dense_dequant_had128(v, c);
    const float scaled = v[c] * strata::kernels::f32_from_f16(svh[nb + c]);
    const int n_idx = nb + c;
    dst[(size_t) n_idx * (size_t) k + (size_t) row] = strata::kernels::f16_from_f32(scaled);
}

bool launch_ok(const char* where, std::string* err) {
    const hipError_t e = hipGetLastError();
    if (e == hipSuccess) return true;
    if (err) *err = std::string("exl3 dense device dequant ") + where + ": " + hipGetErrorString(e);
    return false;
}

}  // namespace

bool dequant_dense_f16_device(const uint8_t* blob, const DenseDequantLayout& lay, uint16_t* w16,
                              uint16_t* inner_f16, size_t inner_elems, float* f32_scratch, size_t f32_elems,
                              void* stream, std::string* err) {
    if (err) err->clear();
    auto fail = [&](const std::string& why) {
        if (err) *err = why;
        return false;
    };
    if (!blob || !w16) return fail("exl3 dense device dequant: null blob or output");
    const int64_t k64 = lay.matrix.shape.k, n64 = lay.matrix.shape.n;
    const int K = lay.matrix.shape.K, k2 = 2 * K, cb = lay.matrix.shape.cb;
    if (k64 <= 0 || n64 <= 0 || (k64 % kHad) != 0 || (n64 % kHad) != 0 || K < 1 || K > 8 || cb < 0 || cb > 2) {
        return fail("exl3 dense device dequant: unsupported k/n/K/cb");
    }
    if (k64 > 1 << 20 || n64 > 1 << 20) return fail("exl3 dense device dequant: dimension too large");
    // Blob-layout/bounds validation before any pointer arithmetic (fail-closed for direct API callers).
    const uint64_t kU = (uint64_t) k64, nU = (uint64_t) n64;
    const uint64_t suh_bytes = strata::exl3load::exl3_suh_bytes(kU);
    const uint64_t svh_bytes = strata::exl3load::exl3_svh_bytes(nU);
    const uint64_t trellis_bytes = strata::exl3load::exl3_trellis_bytes(kU, nU, (uint64_t) K);
    const uint64_t want = strata::exl3load::exl3_canonical_matrix_bytes(kU, nU, (uint64_t) k2);
    if (want == 0 || lay.blob_bytes != want || lay.matrix.bytes != want) {
        return fail("exl3 dense device dequant: layout blob_bytes/matrix.bytes do not match canonical size");
    }
    if (lay.matrix.suh_off != 0 || lay.matrix.svh_off != suh_bytes ||
        lay.matrix.trellis_off != suh_bytes + svh_bytes) {
        return fail("exl3 dense device dequant: layout offsets do not match canonical [suh|svh|trellis] layout");
    }
    if ((lay.matrix.trellis_off % 4u) != 0 || lay.matrix.trellis_off > lay.blob_bytes ||
        trellis_bytes > lay.blob_bytes - lay.matrix.trellis_off ||
        svh_bytes > lay.blob_bytes - lay.matrix.svh_off ||
        suh_bytes > lay.blob_bytes - lay.matrix.suh_off) {
        return fail("exl3 dense device dequant: layout offsets/sizes exceed blob_bytes");
    }
    const int k = (int) k64, n = (int) n64;
    const uint64_t elems = kU * nU;
    if (!inner_f16 || !f32_scratch || inner_elems < elems || f32_elems < elems) {
        return fail("exl3 dense device dequant: scratch too small");
    }
    const uint32_t* trellis = reinterpret_cast<const uint32_t*>(blob + lay.matrix.trellis_off);
    const uint16_t* suh = reinterpret_cast<const uint16_t*>(blob + lay.matrix.suh_off);
    const uint16_t* svh = reinterpret_cast<const uint16_t*>(blob + lay.matrix.svh_off);
    Wave32ReconstructArgs ra;
    ra.m = make_wave32_mat(trellis, suh, svh, k, n, k2, cb);
    ra.dst = inner_f16;
    ra.dst_stride = n;
    if (!supported_wave32(ra.m)) return fail("exl3 dense device dequant: Wave32 refused geometry/type");
    const hipStream_t hs = reinterpret_cast<hipStream_t>(stream);
    if (!launch_wave32_reconstruct_inner(ra, reinterpret_cast<cudaStream_t>(hs))) {
        return fail("exl3 dense device dequant: Wave32 reconstruct launch failed");
    }
    const dim3 left_grid((unsigned) n, (unsigned) (k / kHad));
    exl3_dense_dequant_left_had_kernel<<<left_grid, kHad, 0, hs>>>(inner_f16, suh, f32_scratch, k, n);
    if (!launch_ok("left_had", err)) return false;
    const dim3 right_grid((unsigned) k, (unsigned) (n / kHad));
    exl3_dense_dequant_right_had_kernel<<<right_grid, kHad, 0, hs>>>(f32_scratch, svh, w16, k, n);
    return launch_ok("right_had", err);
}

bool device_dequant_hook(void* raw, const uint8_t* blob, const DenseDequantLayout& lay, uint16_t* w16,
                         void* stream) {
    auto* ctx = static_cast<DeviceDequantCtx*>(raw);
    if (!ctx || ctx->fail) return false;
    void* st = stream != nullptr ? stream : ctx->default_stream;
    std::string err;
    const bool ok = dequant_dense_f16_device(blob, lay, w16, ctx->inner_f16, ctx->inner_elems, ctx->f32_scratch,
                                             ctx->f32_elems, st, &err);
    if (ok) ++ctx->dequant_calls;   // count only a successful (launched) dequant
    return ok;
}

}  // namespace strata::kernels::exl3_dense
