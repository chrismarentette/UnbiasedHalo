// Copyright (c) 2026 Peasant Smith and the Project Maya contributors (MIT; https://github.com/mw00/project-maya, v1.2.26).
// Parity + timing test for strata-dsv41's RDNA 3/4 Wave32 WMMA FP4 KV sparse attention kernel (kAttnWmma)
// against the unpack_sel_kernel reference path (heads_per_block = -1), the BF16 KV reference, and a CPU double ref.
// No model weights required; runs directly on gfx11/gfx12 (skips cleanly with exit 0 if WMMA is unavailable).
#include "../../src/dsv41/ds4_kernels.cuh"
#include "strata/dsv41/hip_or_cuda.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace dk = strata::ds4;

#define CK(x)                                                                                                  \
    do {                                                                                                       \
        cudaError_t e_ = (x);                                                                                  \
        if (e_ != cudaSuccess) {                                                                               \
            std::fprintf(stderr, "attn_wmma_test: error %s at line %d\n", cudaGetErrorString(e_), __LINE__);  \
            std::exit(2);                                                                                      \
        }                                                                                                      \
    } while (0)

template <typename T>
static T* to_dev(const std::vector<T>& v) {
    T* p = nullptr;
    CK(cudaMalloc(&p, std::max<size_t>(1, v.size()) * sizeof(T)));
    if (!v.empty()) CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}

template <typename T>
static std::vector<T> from_dev(const T* p, size_t n) {
    std::vector<T> v(n);
    if (n > 0) CK(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
}

static float bf16_to_f(uint16_t b) {
    uint32_t u = (uint32_t) b << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

static uint16_t f_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}

static float e4m3_to_f(uint8_t c) {
    const float s = (c & 0x80u) ? -1.0f : 1.0f;
    const int e = (c >> 3) & 15;
    const int m = c & 7;
    if (e == 0) return s * std::ldexp((float) m, -9);
    if (e == 15 && m == 7) return 0.0f;
    return s * std::ldexp(1.0f + m / 8.0f, e - 7);
}

static float e2m1_to_f(uint8_t c) {
    static constexpr float lut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float v = lut[c & 7u];
    return (c & 8u) ? -v : v;
}

// Decode a packed kKvFp4 row (512 values: 256 code bytes + 32 E4M3 scale bytes) identically to unpack32.
// (unpack32 multiplies e2m1 * 2^-14 by e4m3 * 2^14, so the net value is simply e2m1 * e4m3.)
static void decode_fp4_row(const uint8_t* row, uint16_t* dst_bf16) {
    for (int g = 0; g < 32; ++g) {
        const float ks = e4m3_to_f(row[256 + g]);
        for (int j = 0; j < 8; ++j) {
            const uint8_t b = row[g * 8 + j];
            dst_bf16[g * 16 + 2 * j] = f_to_bf16(e2m1_to_f(b & 0x0fu) * ks);
            dst_bf16[g * 16 + 2 * j + 1] = f_to_bf16(e2m1_to_f((b >> 4) & 0x0fu) * ks);
        }
    }
}

static std::vector<double> cpu_sparse_attn_ref(const std::vector<float>& q, const std::vector<uint16_t>& win,
                                               const std::vector<uint16_t>& c16, const std::vector<int>& sel,
                                               int sel_stride, const dk::AttnRows& ar, const std::vector<float>& sink,
                                               int heads, int d, int T, float scale) {
    std::vector<double> out((size_t) T * heads * d, 0.0);
    for (int t = 0; t < T; ++t) {
        int n_win, n_sel, w0;
        if (ar.gen) {
            const long long ta = ar.t0 + t, pa = ar.p0 + ta;
            const long long first = std::max<long long>((long long) ar.win - ar.p0, ta + 1);
            w0 = (int) first;
            n_win = (int) (ar.win + ta - first + 1);
            n_sel = ar.R > 0 ? (int) std::min<long long>((long long) ar.kcap, (pa + 1) / ar.R) : 0;
        } else {
            n_win = ar.nwin[t];
            n_sel = ar.nsel[t];
            w0 = ar.win0[t];
        }
        const int total = n_win + n_sel;
        std::vector<double> scores(total);
        for (int h = 0; h < heads; ++h) {
            const float* qh = &q[((size_t) t * heads + h) * d];
            double mx = sink[h];
            for (int j = 0; j < total; ++j) {
                const uint16_t* kv = j < n_win ? &win[(size_t) (w0 + j) * d]
                                               : &c16[(size_t) sel[(size_t) t * sel_stride + (j - n_win)] * d];
                double dot = 0.0;
                for (int c = 0; c < d; ++c) dot += (double) qh[c] * (double) bf16_to_f(kv[c]);
                scores[j] = dot * (double) scale;
                mx = std::max(mx, scores[j]);
            }
            double den = std::exp((double) sink[h] - mx);
            std::vector<double> acc(d, 0.0);
            for (int j = 0; j < total; ++j) {
                const double p = std::exp(scores[j] - mx);
                den += p;
                const uint16_t* kv = j < n_win ? &win[(size_t) (w0 + j) * d]
                                               : &c16[(size_t) sel[(size_t) t * sel_stride + (j - n_win)] * d];
                for (int c = 0; c < d; ++c) acc[c] += p * (double) bf16_to_f(kv[c]);
            }
            double* oh = &out[((size_t) t * heads + h) * d];
            for (int c = 0; c < d; ++c) oh[c] = acc[c] / den;
        }
    }
    return out;
}

static bool check_case(const char* name, int heads, int T, int n_win_base, int n_sel_base, int gen, int win_cap,
                       int nc, int sel_stride, float scale, const std::vector<float>& q,
                       const std::vector<uint16_t>& win, const std::vector<uint8_t>& c4,
                       const std::vector<uint16_t>& c16, const std::vector<int>& sel,
                       const std::vector<float>& sink, float* d_q, uint16_t* d_win, uint8_t* d_c4, uint16_t* d_c16,
                       int* d_sel, float* d_sink, float* d_ref, float* d_wmma, dk::AttnScratch* scr, cudaStream_t s,
                       bool do_cpu_ref, bool do_bench) {
    constexpr int d = 512;
    dk::AttnRows ar{};
    if (gen) {
        ar.gen = 1;
        ar.p0 = 40000;
        ar.t0 = 0;
        ar.win = win_cap;
        ar.R = 4;
        ar.kcap = n_sel_base;
    } else {
        for (int t = 0; t < T; ++t) {
            ar.win0[t] = (win_cap > 0) ? (t % std::max(1, win_cap)) : 0;
            ar.nwin[t] = n_win_base;
            ar.nsel[t] = std::max(0, n_sel_base - ((n_sel_base > 31 && t > 0) ? (t % 7) * 5 : 0));
        }
    }
    const size_t n = (size_t) T * heads * d;
    CK(cudaMemsetAsync(d_ref, 0xff, n * sizeof(float), s));
    CK(cudaMemsetAsync(d_wmma, 0xff, n * sizeof(float), s));

    // Reference: unpack_sel_kernel + BF16 sparse_attn_kernel (when T <= scr->max_t), else packed/BF16 ref.
    const bool use_unpack = (T <= scr->max_t && sel_stride <= scr->cap);
    dk::sparse_attn(d_q, d_win, d_c4, d_sel, sel_stride, ar, d_sink, heads, d, T, scale, d_ref, s, dk::kKvFp4,
                    use_unpack ? -1 : 0, use_unpack ? scr : nullptr);
    dk::sparse_attn(d_q, d_win, d_c4, d_sel, sel_stride, ar, d_sink, heads, d, T, scale, d_wmma, s, dk::kKvFp4,
                    dk::kAttnWmma, scr);
    CK(cudaStreamSynchronize(s));

    const std::vector<float> ref = from_dev(d_ref, n);
    const std::vector<float> got = from_dev(d_wmma, n);

    double max_abs = 0.0, max_rel = 0.0, l2_err = 0.0, l2_ref = 0.0;
    int bad_nan = 0;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) {
            ++bad_nan;
            continue;
        }
        const double ae = std::fabs((double) got[i] - (double) ref[i]);
        const double re = ae / std::max(1.0, std::fabs((double) ref[i]));
        max_abs = std::max(max_abs, ae);
        max_rel = std::max(max_rel, re);
        l2_err += ae * ae;
        l2_ref += (double) ref[i] * (double) ref[i];
    }
    const double rel_l2 = (l2_ref > 0.0) ? std::sqrt(l2_err / l2_ref) : std::sqrt(l2_err);

    double cpu_abs = 0.0, cpu_rel_l2 = 0.0;
    if (do_cpu_ref) {
        const std::vector<double> cpu =
            cpu_sparse_attn_ref(q, win, c16, sel, sel_stride, ar, sink, heads, d, T, scale);
        double ce = 0.0, cr = 0.0;
        for (size_t i = 0; i < n; ++i) {
            const double ae = std::fabs((double) got[i] - cpu[i]);
            cpu_abs = std::max(cpu_abs, ae);
            ce += ae * ae;
            cr += cpu[i] * cpu[i];
        }
        cpu_rel_l2 = (cr > 0.0) ? std::sqrt(ce / cr) : std::sqrt(ce);
    }

    // Dual-BF16 high/low WMMA preserves ~16 bits of mantissa (~1e-5..1e-4 rel_l2, worst-element rel depends on
    // softmax cancellation when scores are large; verify tightly against both unpack_sel and CPU double reference).
    const bool ok = (bad_nan == 0) && (max_rel <= 3e-3) && (rel_l2 <= 1e-4) && (!do_cpu_ref || cpu_rel_l2 <= 1e-4);

    if (do_bench) {
        const int iters = (T >= 64) ? 20 : 200;
        // Warmup
        for (int i = 0; i < 5; ++i) {
            dk::sparse_attn(d_q, d_win, d_c4, d_sel, sel_stride, ar, d_sink, heads, d, T, scale, d_ref, s, dk::kKvFp4,
                            use_unpack ? -1 : 0, use_unpack ? scr : nullptr);
            dk::sparse_attn(d_q, d_win, d_c4, d_sel, sel_stride, ar, d_sink, heads, d, T, scale, d_wmma, s, dk::kKvFp4,
                            dk::kAttnWmma, scr);
        }
        CK(cudaStreamSynchronize(s));
        cudaEvent_t e0, e1;
        CK(cudaEventCreate(&e0));
        CK(cudaEventCreate(&e1));
        float ms_ref = 0.0f, ms_wmma = 0.0f;
        CK(cudaEventRecord(e0, s));
        for (int i = 0; i < iters; ++i)
            dk::sparse_attn(d_q, d_win, d_c4, d_sel, sel_stride, ar, d_sink, heads, d, T, scale, d_ref, s, dk::kKvFp4,
                            use_unpack ? -1 : 0, use_unpack ? scr : nullptr);
        CK(cudaEventRecord(e1, s));
        CK(cudaEventSynchronize(e1));
        CK(cudaEventElapsedTime(&ms_ref, e0, e1));

        CK(cudaEventRecord(e0, s));
        for (int i = 0; i < iters; ++i)
            dk::sparse_attn(d_q, d_win, d_c4, d_sel, sel_stride, ar, d_sink, heads, d, T, scale, d_wmma, s, dk::kKvFp4,
                            dk::kAttnWmma, scr);
        CK(cudaEventRecord(e1, s));
        CK(cudaEventSynchronize(e1));
        CK(cudaEventElapsedTime(&ms_wmma, e0, e1));
        CK(cudaEventDestroy(e0));
        CK(cudaEventDestroy(e1));
        std::printf("%-30s %s  max_abs=%.3e max_rel=%.3e rel_l2=%.3e  %s=%.1f us  wmma=%.1f us (%.2fx)\n",
                    name, ok ? "ok  " : "FAIL", max_abs, max_rel, rel_l2,
                    use_unpack ? "unpack_sel" : "packed",
                    ms_ref * 1000.0f / iters, ms_wmma * 1000.0f / iters,
                    (ms_wmma > 0.0f) ? (ms_ref / ms_wmma) : 0.0f);
    } else if (do_cpu_ref) {
        std::printf("%-30s %s  max_abs=%.3e max_rel=%.3e rel_l2=%.3e  cpu_abs=%.3e cpu_rel_l2=%.3e\n",
                    name, ok ? "ok  " : "FAIL", max_abs, max_rel, rel_l2, cpu_abs, cpu_rel_l2);
    } else {
        std::printf("%-30s %s  max_abs=%.3e max_rel=%.3e rel_l2=%.3e\n",
                    name, ok ? "ok  " : "FAIL", max_abs, max_rel, rel_l2);
    }
    (void) nc;
    (void) d_c16;
    return ok;
}

int main() {
    constexpr int d = 512, NH_MAX = 64, T_MAX = 64, WIN = 128, NC = 1024, SEL = 512, ST = 8;
    const char* share_env = std::getenv("DS4_ATTN_SHARE");
    if (!dk::sparse_attn_wmma_ready(64, d)) {
        std::printf("attn_wmma_test: WMMA kernel not enabled/supported on this device, skipped\n");
        return 0;
    }
    std::printf("attn_wmma_test: ready=1 DS4_ATTN_SHARE=%s\n", share_env ? share_env : "auto");

    std::mt19937 rng(0x55c3dcu);
    std::uniform_real_distribution<float> uq(-1.0f, 1.0f);
    std::uniform_real_distribution<float> usink(-2.0f, 2.0f);
    std::uniform_int_distribution<int> ubyte(0, 255);
    std::uniform_int_distribution<int> usel(0, NC - 1);

    std::vector<float> q((size_t) T_MAX * NH_MAX * d);
    for (float& v : q) v = uq(rng);
    std::vector<float> sink(NH_MAX);
    for (float& v : sink) v = usink(rng);

    std::vector<uint16_t> win((size_t) (WIN + T_MAX) * d);
    for (uint16_t& v : win) v = f_to_bf16(uq(rng) * 0.5f);

    const size_t ckb = dk::kv_row_bytes(dk::kKvFp4, d);
    std::vector<uint8_t> c4((size_t) NC * ckb, 0);
    std::vector<uint16_t> c16((size_t) NC * d, 0);
    for (int r = 0; r < NC; ++r) {
        uint8_t* row = c4.data() + (size_t) r * ckb;
        for (int i = 0; i < 256; ++i) row[i] = (uint8_t) ubyte(rng);
        // Keep E4M3 scales normal and moderate (avoid NaN 0x7f/0xff and huge overflow).
        for (int i = 0; i < 32; ++i) row[256 + i] = (uint8_t) (0x20u + (rng() % 0x38u));
        decode_fp4_row(row, c16.data() + (size_t) r * d);
    }

    std::vector<int> sel((size_t) T_MAX * SEL);
    for (int& v : sel) v = usel(rng);

    float* d_q = to_dev(q);
    float* d_sink = to_dev(sink);
    uint16_t* d_win = to_dev(win);
    uint8_t* d_c4 = to_dev(c4);
    uint16_t* d_c16 = to_dev(c16);
    int* d_sel = to_dev(sel);
    float *d_ref = nullptr, *d_wmma = nullptr;
    CK(cudaMalloc(&d_ref, q.size() * sizeof(float)));
    CK(cudaMalloc(&d_wmma, q.size() * sizeof(float)));

    dk::AttnScratch scr;
    scr.max_t = ST;
    scr.cap = SEL;
    CK(cudaMalloc(&scr.rows, (size_t) ST * SEL * d * sizeof(uint16_t)));

    cudaStream_t s = nullptr;
    CK(cudaStreamCreate(&s));
    const float scale = 1.0f / std::sqrt((float) d);

    int fails = 0;
    // Decode/verify T=1..7: compares directly against unpack_sel_kernel + BF16 kernel (and CPU double ref on small cases)
    fails += !check_case("T=1 H=64 win=128 sel=512", 64, 1, 128, 512, 0, WIN, NC, SEL, scale, q, win, c4, c16, sel,
                         sink, d_q, d_win, d_c4, d_c16, d_sel, d_sink, d_ref, d_wmma, &scr, s, true, true);
    fails += !check_case("T=2 H=64 win=128 sel=512", 64, 2, 128, 512, 0, WIN, NC, SEL, scale, q, win, c4, c16, sel,
                         sink, d_q, d_win, d_c4, d_c16, d_sel, d_sink, d_ref, d_wmma, &scr, s, true, true);
    fails += !check_case("T=4 H=64 win=128 sel=512", 64, 4, 128, 512, 0, WIN, NC, SEL, scale, q, win, c4, c16, sel,
                         sink, d_q, d_win, d_c4, d_c16, d_sel, d_sink, d_ref, d_wmma, &scr, s, false, true);
    fails += !check_case("T=7 H=64 win=128 sel=512", 64, 7, 128, 512, 0, WIN, NC, SEL, scale, q, win, c4, c16, sel,
                         sink, d_q, d_win, d_c4, d_c16, d_sel, d_sink, d_ref, d_wmma, &scr, s, false, true);
    // Edge cases: tail rows (non-multiple of 16), zero n_sel, zero n_win, empty total, H=16, gen=1
    fails += !check_case("T=3 H=64 win=19 sel=37", 64, 3, 19, 37, 0, WIN, NC, SEL, scale, q, win, c4, c16, sel,
                         sink, d_q, d_win, d_c4, d_c16, d_sel, d_sink, d_ref, d_wmma, &scr, s, true, false);
    fails += !check_case("T=2 H=64 win=128 sel=0", 64, 2, 128, 0, 0, WIN, NC, SEL, scale, q, win, c4, c16, sel,
                         sink, d_q, d_win, d_c4, d_c16, d_sel, d_sink, d_ref, d_wmma, &scr, s, true, false);
    fails += !check_case("T=2 H=64 win=0 sel=45", 64, 2, 0, 45, 0, WIN, NC, SEL, scale, q, win, c4, c16, sel,
                         sink, d_q, d_win, d_c4, d_c16, d_sel, d_sink, d_ref, d_wmma, &scr, s, true, false);
    fails += !check_case("T=2 H=64 win=0 sel=0", 64, 2, 0, 0, 0, WIN, NC, SEL, scale, q, win, c4, c16, sel,
                         sink, d_q, d_win, d_c4, d_c16, d_sel, d_sink, d_ref, d_wmma, &scr, s, true, false);
    fails += !check_case("T=2 H=16 win=64 sel=100", 16, 2, 64, 100, 0, WIN, NC, SEL, scale, q, win, c4, c16, sel,
                         sink, d_q, d_win, d_c4, d_c16, d_sel, d_sink, d_ref, d_wmma, &scr, s, true, false);
    // T=64 gen=1 triggers G=4, PAD=8 shared-tile path on gfx11 by default
    fails += !check_case("T=64 H=64 gen=1 sel=512", 64, 64, WIN, 512, 1, WIN, NC, SEL, scale, q, win, c4, c16, sel,
                         sink, d_q, d_win, d_c4, d_c16, d_sel, d_sink, d_ref, d_wmma, &scr, s, false, true);

    CK(cudaStreamDestroy(s));
    CK(cudaFree(d_q));
    CK(cudaFree(d_sink));
    CK(cudaFree(d_win));
    CK(cudaFree(d_c4));
    CK(cudaFree(d_c16));
    CK(cudaFree(d_sel));
    CK(cudaFree(d_ref));
    CK(cudaFree(d_wmma));
    CK(cudaFree(scr.rows));
    std::printf("attn_wmma_test: %s (fails=%d)\n", fails == 0 ? "PASS" : "FAIL", fails);
    return fails == 0 ? 0 : 1;
}
