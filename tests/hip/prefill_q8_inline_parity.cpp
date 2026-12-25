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
#include "strata/prefill/gemm.hpp"   // halo-opt-6a-max-t: Gemm::native route checks

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>
#if !defined(_WIN32)
#include <sys/wait.h>
#include <unistd.h>   // halo-opt-6a-max-t: fork/exec/readlink for the per-process-env route checks
#endif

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
// halo-opt-6a-max-t: Y carries canaries - 8 guard columns past N (ldy = N + 8) and 4 guard rows past T, sentried
// with k_canary - that must survive untouched on both paths, so a kernel can never write past row T / column N
// (the ragged ceil(T / 128) M tile at T = 135, 2903, 4097).
void run_case(hipStream_t stream, int64_t T, int64_t N, int64_t K, int64_t pad, float beta, bool tie_storm) {
    const float k_canary = -1234.5f;
    const int64_t ldx = K + pad, ldy = N + 8, out_rows = T + 4;
    const auto w = make_q8(N, K, 0x51EEDu + (uint32_t) (N * 131 + K), tie_storm);
    const auto x = make_x(T, ldx, K, 0xBEEFu + (uint32_t) (T * 17 + pad));

    std::vector<uint8_t> dw((size_t) N * (K / 32) * 34);
    std::vector<uint16_t> dx((size_t) T * ldx), dscratch((size_t) N * K);
    std::vector<float> dy_ref((size_t) out_rows * ldy, k_canary), dy_new((size_t) out_rows * ldy, k_canary);
    void* pw; void* px; void* pscratch; void* py_ref; void* py_new;
    HIP_CHECK(hipMalloc(&pw, dw.size()));
    HIP_CHECK(hipMalloc(&px, dx.size() * sizeof(uint16_t)));
    HIP_CHECK(hipMalloc(&pscratch, dscratch.size() * sizeof(uint16_t)));
    HIP_CHECK(hipMalloc(&py_ref, dy_ref.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&py_new, dy_new.size() * sizeof(float)));
    HIP_CHECK(hipMemcpy(pw, w.data(), dw.size(), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(px, x.data(), dx.size() * sizeof(uint16_t), hipMemcpyHostToDevice));

    // beta = 1 starts from the same image on both sides (a random FP32 grid, copied; the canary keeps its
    // sentinel).  The copy is unconditional: at beta = 0 the valid region is overwritten anyway, but the canary
    // rows/cols must hold the sentinel on the device for the untouched-check below.
    if (beta != 0.0f) {
        std::mt19937 rng(0xC0FFEEu + (uint32_t) (T + N));
        for (int64_t t = 0; t < T; ++t)
            for (int64_t n = 0; n < N; ++n)
                dy_ref[(size_t) t * ldy + n] = ((float) (rng() % 2001) - 1000.0f) / 64.0f;
    }
    HIP_CHECK(hipMemcpy(py_ref, dy_ref.data(), dy_ref.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(py_new, dy_ref.data(), dy_new.size() * sizeof(float), hipMemcpyHostToDevice));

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
    for (int64_t t = 0; t < T && first_diff == (size_t) -1; ++t)
        for (int64_t n = 0; n < N; ++n) {
            const size_t i = (size_t) t * ldy + n;
            if (std::memcmp(&dy_ref[i], &dy_new[i], sizeof(float)) != 0) { first_diff = i; break; }
        }
    // every cell outside [0, T) x [0, N) must still hold the sentinel in BOTH buffers: an out-of-bounds write
    // with the same value on both paths would sail through the diff above, never through this scan.
    for (size_t i = 0; i < dy_ref.size(); ++i) {
        const bool inside = (int64_t) (i / (size_t) ldy) < T && (int64_t) (i % (size_t) ldy) < N;
        if (!inside && (std::memcmp(&dy_ref[i], &k_canary, sizeof(float)) != 0 ||
                        std::memcmp(&dy_new[i], &k_canary, sizeof(float)) != 0)) {
            std::printf("FAIL OOB canary T=%lld at flat [%zu] (row %zu col %zu): ref %.9g new %.9g\n",
                        (long long) T, i, i / (size_t) ldy, i % (size_t) ldy, dy_ref[i], dy_new[i]);
            ++fails;
            break;
        }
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

// halo-opt-6a-max-t: one Gemm::native Q8_0 product in a process whose environment was set BEFORE the first
// native() call (the gate statics cache once per process, so expect_route re-execs this binary per case).
// Which route ran is read from the scratch: the inline route never touches the Gemm scratch, the scratch
// dequant route rewrites it, so a 0xA5 poison tells them apart.  beta = 1.0f also skips the beta == 0
// native_mmq branch, so the choice is exactly inline vs scratch dequant.  Y must be bitwise the
// dequant_f16 + strata_pf_gemm_f16_ld pair either way - the same pair an explicit STRATA_PF_Q8_INLINE=0
// product runs (strata_pf_gemm_f16 delegates to _ld at ld = K), which is what makes the ceiling lossless.
int run_route_child(const char* t_str, const char* expect) {
    fails = 0;   // the parent's tally is not our verdict
    const int64_t T = std::strtoll(t_str, nullptr, 10);
    const bool want_inline = std::strcmp(expect, "inline") == 0;
    const int64_t N = 1024, K = 64;
    hipStream_t stream = nullptr;
    HIP_CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    strata::prefill::Gemm gemm;
    std::string err;
    if (!gemm.init(stream, N * K, err)) {
        std::fprintf(stderr, "route child: Gemm::init: %s\n", err.c_str());
        return 2;
    }
    const auto w = make_q8(N, K, 0x51EEDu, false);
    const auto x = make_x(T, K, K, 0xBEEFu);
    std::vector<float> y0((size_t) T * N);
    std::mt19937 rng(0xC0FFEEu + (uint32_t) T);
    for (auto& f : y0) f = ((float) (rng() % 2001) - 1000.0f) / 64.0f;
    void *pw, *px, *py, *py_ref, *pscratch;
    HIP_CHECK(hipMalloc(&pw, w.size()));
    HIP_CHECK(hipMalloc(&px, x.size() * sizeof(uint16_t)));
    HIP_CHECK(hipMalloc(&py, y0.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&py_ref, y0.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&pscratch, (size_t) N * K * sizeof(uint16_t)));
    HIP_CHECK(hipMemcpy(pw, w.data(), w.size(), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(px, x.data(), x.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(py, y0.data(), y0.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(py_ref, y0.data(), y0.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemset(gemm.scratch(), 0xA5, (size_t) N * K * sizeof(uint16_t)));   // the route tell

    gemm.native((const uint16_t*) px, 8 /* GGML_TYPE_Q8_0 */, pw, (float*) py, T, N, K, N, 1.0f, 0);
    strata::kernels::dequant_f16(8, pw, 0, N, K, (uint16_t*) pscratch, stream);
    CHECK(strata_pf_gemm_f16_ld((const uint16_t*) px, K, (const uint16_t*) pscratch, K, (float*) py_ref,
                                T, N, K, N, 1.0f, stream));
    HIP_CHECK(hipStreamSynchronize(stream));

    std::vector<uint16_t> scr((size_t) N * K);
    HIP_CHECK(hipMemcpy(scr.data(), gemm.scratch(), scr.size() * sizeof(uint16_t), hipMemcpyDeviceToHost));
    bool scratch_dirty = false;
    for (const uint16_t h : scr)
        if (h != 0xA5A5u) { scratch_dirty = true; break; }
    std::vector<float> out((size_t) T * N), refv((size_t) T * N);
    HIP_CHECK(hipMemcpy(out.data(), py, out.size() * sizeof(float), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(refv.data(), py_ref, refv.size() * sizeof(float), hipMemcpyDeviceToHost));
    bool bitwise = true;
    for (size_t i = 0; i < out.size(); ++i)
        if (std::memcmp(&out[i], &refv[i], sizeof(float)) != 0) { bitwise = false; break; }

    const bool ok_route = scratch_dirty != want_inline;
    const char* cap = std::getenv("STRATA_PF_Q8_INLINE_MAX_T");
    if (!ok_route)
        std::printf("FAIL route T=%lld MAX_T=%s: scratch %s => %s route, want %s\n", (long long) T,
                    cap ? cap : "(unset)", scratch_dirty ? "dirty" : "clean",
                    scratch_dirty ? "scratch" : "inline", expect);
    if (!bitwise)
        std::printf("FAIL route T=%lld: native() output is not bitwise the reference pair\n", (long long) T);
    std::printf("  route child T=%lld MAX_T=%s: %s route, Y %s\n", (long long) T, cap ? cap : "(unset)",
                scratch_dirty ? "scratch" : "inline", bitwise ? "BITWISE" : "MISMATCH");
    if (!ok_route || !bitwise) ++fails;
    hipFree(pw); hipFree(px); hipFree(py); hipFree(py_ref); hipFree(pscratch);
    return fails ? 1 : 0;
}

// the parent side: set the per-case engine environment, re-exec this binary, the child's exit code is the verdict
void expect_route(int64_t T, const char* max_t_env, const char* expect) {
#if defined(_WIN32)
    std::printf("  route checks skipped on Windows (fork/exec)\n");
#else
    setenv("STRATA_PF_GEMM", "1", 1);   // the WMMA prefill route is opt-in, as the gfx1151 default table sets it
    if (max_t_env != nullptr) setenv("STRATA_PF_Q8_INLINE_MAX_T", max_t_env, 1);
    else unsetenv("STRATA_PF_Q8_INLINE_MAX_T");
    char exe[4096];
    const ssize_t n = readlink("/proc/self/exe", exe, sizeof(exe) - 1);
    CHECK(n > 0);
    if (n <= 0) return;
    exe[n] = '\0';
    const std::string t = std::to_string(T);
    const pid_t pid = fork();
    CHECK(pid >= 0);
    if (pid < 0) return;
    if (pid == 0) {
        char* const av[] = {exe, (char*) "--route-child", (char*) t.c_str(), (char*) expect, nullptr};
        execv(exe, av);
        _exit(127);
    }
    int status = 0;
    CHECK(waitpid(pid, &status, 0) == pid);
    const bool ok = WIFEXITED(status) && WEXITSTATUS(status) == 0;
    if (!ok) ++fails;
    std::printf("  route T=%lld MAX_T=%s want %s: %s\n", (long long) T, max_t_env ? max_t_env : "(unset)",
                expect, ok ? "OK" : "FAILED");
#endif
}

}  // namespace

int main(int argc, char** argv) {
    // the reference must land on kernel_bk64 (the same kernel the inline variant mirrors): pin the A/B away
    unsetenv("STRATA_PF_BK64");

    // halo-opt-6a-max-t: per-process-env route child (see expect_route)
    if (argc >= 4 && std::strcmp(argv[1], "--route-child") == 0) return run_route_child(argv[2], argv[3]);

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

    // halo-opt-6a-max-t: cases around the new STRATA_PF_Q8_INLINE_MAX_T ceiling (default 4096).  Below it
    // (aligned 4096; unaligned 135 / 2903, both mod 16 = 7 - short_mixed_T1's ragged 2903 and the 2ed2ee
    // polish's T = 135) the engine keeps the inline route; above it (4097, 4224 - and every 16k / deep-context
    // prompt) the engine falls back to the scratch dequant, and this fallback is lossless only while these
    // direct calls prove that route stays bitwise the inline kernel (an explicit STRATA_PF_Q8_INLINE=0 product
    // runs exactly this dequant_f16 + strata_pf_gemm_f16_ld pair: strata_pf_gemm_f16 delegates to _ld at K).
    run_case(stream, 135, 1024, 64, 0, 1.0f, false);
    run_case(stream, 4096, 1024, 64, 0, 0.0f, false);
    run_case(stream, 2903, 1024, 128, 64, 1.0f, false);
    run_case(stream, 4097, 1024, 64, 0, 0.0f, true);
    run_case(stream, 4224, 1024, 128, 0, 1.0f, false);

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

    // halo-opt-6a-max-t: route selection through Gemm::native (fresh child process per case, real environment):
    // 4096 stays inline under the default ceiling, 4097 takes the amortized scratch dequant, and the
    // STRATA_PF_Q8_INLINE_MAX_T=0 override puts 4097 back inline.
    expect_route(4096, nullptr, "inline");
    expect_route(4097, nullptr, "scratch");
    expect_route(4097, "0", "inline");

    std::printf(fails ? "prefill_q8_inline_parity: %d FAILED\n" : "prefill_q8_inline_parity: OK\n", fails);
    return fails ? 1 : 0;
}
