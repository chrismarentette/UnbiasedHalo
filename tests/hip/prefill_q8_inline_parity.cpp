// tests/hip/prefill_q8_inline_parity.cpp - halo-opt-6a: the inline Q8_0->F16 WMMA prefill GEMM
// (strata_pf_gemm_q8f16) against its scratch reference, BITWISE: strata::kernels::dequant_f16(8, ...) followed
// by strata_pf_gemm_f16_ld.  The kernel dequantizes the Q8_0 blocks into the same LDS slots kernel_bk64's raw
// copy fills, with the value math of dequant_q8_0_kernel (__half2float(scale), __float2half_rn(qs_f * d));
// the products are exact in FP32 (7-bit by 11-bit significands), so the gfx1151 arithmetic-fed F32 -> F16 cvt
// quirk can never split the two paths - and the tie-rich pattern below (scale 0x3C01 with qs +-3: an exact F16
// midpoint) is there to prove it on this GPU, not to hope.
#include <cuda_runtime.h>
#include <hip/hip_fp16.h>

#include "wmma_gemm.h"
#include "strata/kernels/dequant_bf16.hpp"
#include "strata/kernels/gfx_arch.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define HIP_CHECK(call) do { \
    const hipError_t status_ = (call); \
    if (status_ != hipSuccess) { \
        std::fprintf(stderr, "HIP failure at %s:%d: %s: %s\n", __FILE__, __LINE__, #call, hipGetErrorString(status_)); \
        std::exit(2); \
    } \
} while (0)

namespace {

int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)

// Q8_0 weight: N rows x K values, K a multiple of 32, block = f16 scale + 32 int8.  Scales and qs hit the
// interesting corners: 1.0, denormals, the max finite, zero, negative - and 0x3C01 (1 + 1 ulp), whose product
// with qs = +-3 is an exact FP16 rounding midpoint.
std::vector<uint8_t> make_q8(int64_t N, int64_t K, uint32_t seed, bool tie_storm) {
    std::vector<uint8_t> w((size_t) N * (K / 32) * 34);
    std::mt19937 rng(seed);
    static const uint16_t scales[] = {0x3C00u, 0x3C01u, 0x3401u, 0xBC01u, 0x3800u, 0x0001u, 0x7BFFu, 0x0000u, 0xBBFFu};
    static const int8_t qss[] = {-128, -3, -1, 0, 1, 3, 7, 64, 127};
    for (size_t i = 0; i < w.size(); ++i) w[i] = (uint8_t) (rng() & 0xFF);   // random base: every byte moves
    for (int64_t n = 0; n < N; ++n) {
        for (int64_t b = 0; b < K / 32; ++b) {
            uint8_t* blk = w.data() + (size_t) n * (K / 32) * 34 + (size_t) b * 34;
            const uint16_t s = tie_storm && (b & 1) ? 0x3C01u : scales[(size_t) rng() % (sizeof(scales) / sizeof(scales[0]))];
            blk[0] = (uint8_t) (s & 0xFF);
            blk[1] = (uint8_t) (s >> 8);
            for (int j = 0; j < 32; ++j) {
                const int8_t q = tie_storm ? ((j & 1) ? -3 : 3) : qss[(size_t) rng() % (sizeof(qss) / sizeof(qss[0]))];
                blk[2 + j] = (uint8_t) q;
            }
        }
    }
    return w;
}

// FP16 activations: quarters, random sign - exact halves, the pattern the WMMA parity suite uses.
std::vector<uint16_t> make_x(int64_t T, int64_t ldx, int64_t K, uint32_t seed) {
    std::vector<uint16_t> x((size_t) T * ldx, 0);
    std::mt19937 rng(seed);
    for (int64_t t = 0; t < T; ++t)
        for (int64_t k = 0; k < K; ++k) {
            const int v = (int) (rng() % 17) - 8;                      // k/16, k in [-8, 8]
            const float f = (float) v / 16.0f;
            __half h = __float2half_rn(f);
            uint16_t bits;
            std::memcpy(&bits, &h, sizeof(bits));
            x[(size_t) t * ldx + k] = bits;
        }
    return x;
}

// One (T, N, K, ldx, beta, tie_storm) case: reference = dequant_f16 + strata_pf_gemm_f16_ld (the bk64 branch:
// the environment forces it below), new = strata_pf_gemm_q8f16.  Bitwise or FAIL.
void run_case(hipStream_t stream, int64_t T, int64_t N, int64_t K, int64_t pad, float beta, bool tie_storm) {
    const int64_t ldx = K + pad, ldy = N;
    const auto w = make_q8(N, K, 0x51EEDu + (uint32_t) (N * 131 + K), tie_storm);
    const auto x = make_x(T, ldx, K, 0xBEEFu + (uint32_t) (T * 17 + pad));

    std::vector<uint8_t> dw((size_t) N * (K / 32) * 34);
    std::vector<uint16_t> dx((size_t) T * ldx), dscratch((size_t) N * K);
    std::vector<float> dy_ref((size_t) T * ldy), dy_new((size_t) T * ldy);
    void* pw; void* px; void* pscratch; void* py_ref; void* py_new;
    HIP_CHECK(hipMalloc(&pw, dw.size()));
    HIP_CHECK(hipMalloc(&px, dx.size() * sizeof(uint16_t)));
    HIP_CHECK(hipMalloc(&pscratch, dscratch.size() * sizeof(uint16_t)));
    HIP_CHECK(hipMalloc(&py_ref, dy_ref.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&py_new, dy_new.size() * sizeof(float)));
    HIP_CHECK(hipMemcpy(pw, w.data(), dw.size(), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(px, x.data(), dx.size() * sizeof(uint16_t), hipMemcpyHostToDevice));

    // beta = 1 starts from the same image on both sides (a random FP32 grid, copied)
    if (beta != 0.0f) {
        std::mt19937 rng(0xC0FFEEu + (uint32_t) (T + N));
        for (auto& f : dy_ref) f = ((float) (rng() % 2001) - 1000.0f) / 64.0f;
        HIP_CHECK(hipMemcpy(py_ref, dy_ref.data(), dy_ref.size() * sizeof(float), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(py_new, dy_ref.data(), dy_new.size() * sizeof(float), hipMemcpyHostToDevice));
    }

    // the reference pair: exactly what Gemm::native did before the inline kernel (unpadded weight scratch)
    strata::kernels::dequant_f16(8 /* GGML_TYPE_Q8_0 */, pw, 0, N, K, (uint16_t*) pscratch, stream);
    const bool ref_ok = strata_pf_gemm_f16_ld((const uint16_t*) px, ldx, (const uint16_t*) pscratch, K,
                                              (float*) py_ref, T, N, K, ldy, beta, stream);
    CHECK(ref_ok);
    const bool new_ok = strata_pf_gemm_q8f16((const uint16_t*) px, ldx, pw, (float*) py_new, T, N, K, ldy, beta,
                                             stream);
    CHECK(new_ok);
    HIP_CHECK(hipStreamSynchronize(stream));
    HIP_CHECK(hipMemcpy(dy_ref.data(), py_ref, dy_ref.size() * sizeof(float), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(dy_new.data(), py_new, dy_new.size() * sizeof(float), hipMemcpyDeviceToHost));

    size_t first_diff = (size_t) -1;
    for (size_t i = 0; i < dy_ref.size(); ++i) {
        if (std::memcmp(&dy_ref[i], &dy_new[i], sizeof(float)) != 0) { first_diff = i; break; }
    }
    if (first_diff != (size_t) -1) {
        std::printf("MISMATCH T=%lld N=%lld K=%lld ldx=%lld beta=%.1f tie=%d at [%zu] (row %zu col %zu): ref %.9g new %.9g\n",
                    (long long) T, (long long) N, (long long) K, (long long) ldx, beta, (int) tie_storm, first_diff,
                    first_diff / (size_t) ldy, first_diff % (size_t) ldy, dy_ref[first_diff], dy_new[first_diff]);
        ++fails;
    } else {
        std::printf("  case T=%lld N=%lld K=%lld ldx=%lld beta=%.1f tie=%d: BITWISE\n",
                    (long long) T, (long long) N, (long long) K, (long long) ldx, beta, (int) tie_storm);
    }
    hipFree(pw); hipFree(px); hipFree(pscratch); hipFree(py_ref); hipFree(py_new);
}

}  // namespace

int main() {
    // the reference must land on kernel_bk64 (the same kernel the inline variant mirrors): pin the A/B away
    unsetenv("STRATA_PF_BK64");

    int device = 0;
    HIP_CHECK(hipGetDevice(&device));
    hipDeviceProp_t properties{};
    HIP_CHECK(hipGetDeviceProperties(&properties, device));
    std::printf("Device %d: %s (arch %s)\n", device, properties.name, properties.gcnArchName);
    if (!strata::kernels::gfx_arch_is_gfx11_wmma(properties.gcnArchName)) {
        std::printf("prefill_q8_inline_parity SKIPPED: %s has no WMMA matrix cores\n", properties.gcnArchName);
        return 77;
    }
    hipStream_t stream = nullptr;
    HIP_CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));

    // shapes around the real dense projections (10240 x 2560, 12288 x 2560, 2560 x 6144 scaled down), a partial
    // N tile (1152), a partial M tile (T = 128 with BM 128 exact; T = 192 below covers the ragged case), both
    // X strides (packed and the PF_PAD 64-pad), beta 0 and 1, and the tie storm.
    run_case(stream, 64, 1024, 64, 0, 0.0f, false);
    run_case(stream, 128, 1024, 64, 64, 0.0f, false);
    run_case(stream, 128, 1152, 256, 0, 1.0f, false);
    run_case(stream, 192, 2048, 256, 64, 0.0f, true);
    run_case(stream, 64, 1024, 640, 0, 1.0f, false);
    run_case(stream, 128, 2560, 640, 64, 0.0f, true);
    run_case(stream, 64, 12288, 256, 0, 0.0f, false);
    run_case(stream, 256, 1024, 128, 64, 1.0f, true);

    // negative cases: every declined configuration must return false and write nothing
    {
        const int64_t T = 64, N = 1024, K = 64;
        const auto w = make_q8(N, K, 1, false);
        const auto x = make_x(T, K, K, 2);
        void *pw, *px, *py;
        HIP_CHECK(hipMalloc(&pw, w.size()));
        HIP_CHECK(hipMalloc(&px, x.size() * sizeof(uint16_t)));
        HIP_CHECK(hipMalloc(&py, (size_t) T * N * sizeof(float)));
        HIP_CHECK(hipMemcpy(pw, w.data(), w.size(), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(px, x.data(), x.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
        std::vector<float> sentinel((size_t) T * N, -1234.5f);
        HIP_CHECK(hipMemcpy(py, sentinel.data(), sentinel.size() * sizeof(float), hipMemcpyHostToDevice));

        CHECK(!strata_pf_gemm_q8f16((const uint16_t*) px, K, pw, (float*) py, T, 512, K, N, 0.0f, stream));
        CHECK(!strata_pf_gemm_q8f16((const uint16_t*) px, K, pw, (float*) py, T, N, 96, N, 0.0f, stream));
        CHECK(!strata_pf_gemm_q8f16((const uint16_t*) px, K, pw, (float*) py, 32, N, K, N, 0.0f, stream));
        CHECK(!strata_pf_gemm_q8f16((const uint16_t*) px, K, pw, (float*) py, T, N, K, N, 0.5f, stream));
        CHECK(!strata_pf_gemm_q8f16((const uint16_t*) px, K - 8, pw, (float*) py, T, N, K, N, 0.0f, stream));
        CHECK(!strata_pf_gemm_q8f16((const uint16_t*) px, K + 2, pw, (float*) py, T, N, K, N, 0.0f, stream));
        HIP_CHECK(hipStreamSynchronize(stream));
        HIP_CHECK(hipMemcpy(sentinel.data(), py, sentinel.size() * sizeof(float), hipMemcpyDeviceToHost));
        const float s = -1234.5f;
        bool untouched = true;
        for (size_t i = 0; i < sentinel.size(); ++i)
            if (std::memcmp(&sentinel[i], &s, sizeof(s)) != 0) { untouched = false; break; }
        CHECK(untouched);   // a launch would have rewritten the grid
        hipFree(pw); hipFree(px); hipFree(py);
    }

    std::printf(fails ? "prefill_q8_inline_parity: %d FAILED\n" : "prefill_q8_inline_parity: OK\n", fails);
    return fails ? 1 : 0;
}
