// Copyright (c) 2026 Peasant Smith and the Project Maya contributors (MIT; https://github.com/mw00/project-maya, v1.2.39, cc01646f2).
// Parity test for DS4_INDEX_TC int8 Wave32 WMMA indexer (src/dsv41/ds4_kernels.cu) against CPU double reference
// and the scalar index_score_kernel (`tc = false` / `DS4_INDEX_TC=0`).
#include "ds4_kernels.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

constexpr int kHD = 128;
constexpr size_t kRowBytes = strata::ds4::kv_row_bytes(strata::ds4::kKvFp4p, kHD);

inline void gpu_check(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "FAIL GPU %s: %s\n", what, cudaGetErrorString(err));
        std::exit(1);
    }
}

inline float e2m1_decode(uint32_t code) {
    static constexpr float kMag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float v = kMag[code & 7u];
    return (code & 8u) ? -v : v;
}

inline uint32_t e2m1_encode(float v) {
    const float a = std::fabs(v);
    uint32_t m = 0;
    if (a <= 0.25f) m = 0;
    else if (a < 0.75f) m = 1;
    else if (a <= 1.25f) m = 2;
    else if (a < 1.75f) m = 3;
    else if (a <= 2.5f) m = 4;
    else if (a < 3.5f) m = 5;
    else if (a <= 5.0f) m = 6;
    else m = 7;
    return m | (std::signbit(v) ? 8u : 0u);
}

inline float ue8m0_decode(uint8_t b) {
    if (b == 0) return 0.0f;
    return std::ldexp(1.0f, (int) b - 127);
}

// Quantize a 32-value block onto the FP4 grid with UE8M0 power-of-two scale (matches finish quant=3).
inline void quant_fp4p_q_block(float* vals) {
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(vals[i]));
    if (amax == 0.0f) return;
    uint32_t bits = 0;
    std::memcpy(&bits, &amax, sizeof(bits));
    const int e = (int) ((bits >> 23) & 0xffu) - 127;
    // Scale so max fits comfortably inside E2M1 range (<= 6)
    const float sc = std::ldexp(1.0f, e - 2);
    const float inv = 1.0f / sc;
    for (int i = 0; i < 32; ++i) {
        const uint32_t c = e2m1_encode(vals[i] * inv);
        vals[i] = e2m1_decode(c) * sc;
    }
}

inline void rows_at_host(const strata::ds4::Rows& r, int t, int& n, int& k) {
    if (r.gen == 0) {
        n = r.n[t];
        k = r.k[t];
        return;
    }
    const int nn = (int) ((r.p0 + t + 1) / r.R);
    const int cb = std::min(r.ccap, (nn + r.blk - 1) / r.blk);
    switch (r.gen) {
    case 1: n = nn; k = std::min(r.kcap, nn); break;
    case 2: n = nn; k = cb; break;
    case 3: n = cb * r.blk; k = std::min(r.kcap, nn); break;
    default: n = (nn + r.blk - 1) / r.blk; k = r.kcap; break;
    }
}

void cpu_ref_index_score(const std::vector<float>& q, const std::vector<float>& w,
                         const std::vector<uint8_t>& k_packed, int heads, int T, int n,
                         const int* cand, int cand_stride, int blk,
                         const strata::ds4::Rows& lim, std::vector<float>& out, int out_stride) {
    for (int t = 0; t < T; ++t) {
        int ln = 0, lk = 0;
        rows_at_host(lim, t, ln, lk);
        for (int i = 0; i < n; ++i) {
            int p = i;
            if (cand != nullptr) {
                if (i >= lk * blk) {
                    out[(size_t) t * out_stride + i] = -INFINITY;
                    continue;
                }
                p = cand[(size_t) t * cand_stride + i / blk] * blk + i % blk;
            }
            if (p >= ln) {
                out[(size_t) t * out_stride + i] = -INFINITY;
                continue;
            }
            const uint8_t* kr = k_packed.data() + (size_t) p * kRowBytes;
            double kv[kHD];
            for (int c = 0; c < kHD; c += 2) {
                const uint8_t byte = kr[c / 2];
                const float ks = ue8m0_decode(kr[kHD / 2 + c / 32]);
                kv[c] = (double) e2m1_decode(byte & 15u) * (double) ks;
                kv[c + 1] = (double) e2m1_decode(byte >> 4) * (double) ks;
            }
            double s = 0.0;
            for (int h = 0; h < heads; ++h) {
                const float* qh = q.data() + ((size_t) t * heads + h) * kHD;
                double dot = 0.0;
                for (int c = 0; c < kHD; ++c) dot += (double) qh[c] * kv[c];
                if (dot > 0.0) s += dot * (double) w[(size_t) t * 64 + h];
            }
            out[(size_t) t * out_stride + i] = (float) s;
        }
    }
}

struct CaseStats {
    double max_abs = 0.0;
    double max_rel = 0.0;
    int inf_mismatches = 0;
    int checked = 0;
};

CaseStats run_case(const char* name, int heads, int T, int n, bool use_cand, int gen,
                   int n_keys_alloc, int blk, int cand_k, float rel_tol,
                   std::mt19937& rng, bool inject_edge_scales, bool q_exact_fp4) {
    std::uniform_real_distribution<float> qdist(-2.0f, 2.0f);
    std::uniform_real_distribution<float> wdist(0.0f, 0.5f);
    std::uniform_int_distribution<int> code_dist(0, 15);
    std::uniform_int_distribution<int> scale_dist(120, 134);

    std::vector<float> q((size_t) T * heads * kHD);
    std::vector<float> w((size_t) T * 64, 0.0f);
    std::vector<uint8_t> kp((size_t) n_keys_alloc * kRowBytes, 0);

    for (size_t i = 0; i < q.size(); ++i) q[i] = qdist(rng);
    if (q_exact_fp4) {
        for (size_t t = 0; t < (size_t) T * heads; ++t) {
            for (int b = 0; b < kHD / 32; ++b) {
                quant_fp4p_q_block(q.data() + t * kHD + b * 32);
            }
        }
    }
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < heads; ++h) w[(size_t) t * 64 + h] = wdist(rng);
    }
    for (int p = 0; p < n_keys_alloc; ++p) {
        uint8_t* kr = kp.data() + (size_t) p * kRowBytes;
        for (int j = 0; j < kHD / 2; ++j) {
            kr[j] = (uint8_t) (code_dist(rng) | (code_dist(rng) << 4));
        }
        for (int b = 0; b < kHD / 32; ++b) {
            uint8_t sb = (uint8_t) scale_dist(rng);
            if (inject_edge_scales && p == 0 && b == 0) sb = 0;       // unwritten/zero block
            if (inject_edge_scales && p == 0 && b == 1) sb = 1;       // subnormal scale 2^-126
            if (inject_edge_scales && p == 1 && b == 2) sb = 128;     // scale 2^1
            kr[kHD / 2 + b] = sb;
        }
    }
    if (inject_edge_scales && T > 0 && heads > 0) {
        // Zero head 0 block 0 to exercise a == 0 path in query quantization.
        std::fill_n(q.data(), 32, 0.0f);
    }

    strata::ds4::Rows lim{};
    lim.gen = gen;
    lim.blk = blk;
    lim.R = 1;
    lim.kcap = std::min(n, 32);
    lim.ccap = cand_k;
    lim.p0 = std::max(0, n_keys_alloc - T);
    if (gen == 0) {
        for (int t = 0; t < T; ++t) {
            lim.n[t] = std::max(1, n_keys_alloc - (T - 1 - t));
            if (use_cand) lim.k[t] = std::max(1, cand_k - (t % 2));
            else lim.k[t] = std::min(lim.n[t], 32);
        }
    }

    const int cand_stride = use_cand ? cand_k : 0;
    std::vector<int> cand_h;
    if (use_cand) {
        const int max_blocks = std::max(1, n_keys_alloc / blk);
        std::uniform_int_distribution<int> bdist(0, max_blocks - 1);
        cand_h.resize((size_t) T * cand_stride);
        for (int t = 0; t < T; ++t) {
            for (int c = 0; c < cand_k; ++c) cand_h[(size_t) t * cand_stride + c] = bdist(rng);
        }
    }

    const int out_stride = ((n + 31) / 32) * 32;
    std::vector<float> ref_cpu((size_t) T * out_stride, 12345.0f);
    std::vector<float> out_tc((size_t) T * out_stride, -999.0f);
    std::vector<float> out_sc((size_t) T * out_stride, -999.0f);

    cpu_ref_index_score(q, w, kp, heads, T, n, use_cand ? cand_h.data() : nullptr, cand_stride, blk,
                        lim, ref_cpu, out_stride);

    float *dq = nullptr, *dw = nullptr, *do_tc = nullptr, *do_sc = nullptr;
    uint8_t* dk = nullptr;
    int* dcand = nullptr;
    gpu_check(cudaMalloc(&dq, q.size() * sizeof(float)), "malloc q");
    gpu_check(cudaMalloc(&dw, w.size() * sizeof(float)), "malloc w");
    gpu_check(cudaMalloc(&dk, kp.size()), "malloc k");
    gpu_check(cudaMalloc(&do_tc, out_tc.size() * sizeof(float)), "malloc out_tc");
    gpu_check(cudaMalloc(&do_sc, out_sc.size() * sizeof(float)), "malloc out_sc");
    gpu_check(cudaMemcpy(dq, q.data(), q.size() * sizeof(float), cudaMemcpyHostToDevice), "memcpy q");
    gpu_check(cudaMemcpy(dw, w.data(), w.size() * sizeof(float), cudaMemcpyHostToDevice), "memcpy w");
    gpu_check(cudaMemcpy(dk, kp.data(), kp.size(), cudaMemcpyHostToDevice), "memcpy k");
    if (use_cand) {
        gpu_check(cudaMalloc(&dcand, cand_h.size() * sizeof(int)), "malloc cand");
        gpu_check(cudaMemcpy(dcand, cand_h.data(), cand_h.size() * sizeof(int), cudaMemcpyHostToDevice), "memcpy cand");
    }

    // Run default/WMMA path (tc=true) and scalar path (tc=false).
    strata::ds4::index_score(dq, dw, dk, heads, kHD, T, n, dcand, cand_stride, blk, lim, do_tc, out_stride,
                             nullptr, strata::ds4::kKvFp4p, true);
    strata::ds4::index_score(dq, dw, dk, heads, kHD, T, n, dcand, cand_stride, blk, lim, do_sc, out_stride,
                             nullptr, strata::ds4::kKvFp4p, false);
    gpu_check(cudaDeviceSynchronize(), name);

    gpu_check(cudaMemcpy(out_tc.data(), do_tc, out_tc.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h tc");
    gpu_check(cudaMemcpy(out_sc.data(), do_sc, out_sc.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h sc");

    (void) cudaFree(dq);
    (void) cudaFree(dw);
    (void) cudaFree(dk);
    (void) cudaFree(do_tc);
    (void) cudaFree(do_sc);
    if (dcand) (void) cudaFree(dcand);

    CaseStats st;
    for (int t = 0; t < T; ++t) {
        for (int i = 0; i < n; ++i) {
            const float r = ref_cpu[(size_t) t * out_stride + i];
            const float tc = out_tc[(size_t) t * out_stride + i];
            const float sc = out_sc[(size_t) t * out_stride + i];
            const bool r_inf = std::isinf(r) && r < 0;
            const bool tc_inf = std::isinf(tc) && tc < 0;
            const bool sc_inf = std::isinf(sc) && sc < 0;
            if (r_inf != tc_inf || r_inf != sc_inf) {
                ++st.inf_mismatches;
                if (st.inf_mismatches <= 5) {
                    std::fprintf(stderr, "INF mismatch [%s] t=%d i=%d ref=%g tc=%g sc=%g\n", name, t, i, r, tc, sc);
                }
                continue;
            }
            if (r_inf) {
                ++st.checked;
                continue;
            }
            const double diff_cpu = std::fabs((double) tc - (double) r);
            const double diff_sc = std::fabs((double) tc - (double) sc);
            const double d = std::max(diff_cpu, diff_sc);
            const double denom = std::max(1e-6, std::fabs((double) r));
            st.max_abs = std::max(st.max_abs, d);
            st.max_rel = std::max(st.max_rel, d / denom);
            ++st.checked;
        }
    }

    const bool ok = st.inf_mismatches == 0 && st.max_rel <= rel_tol;
    std::printf("[%s] %s  T=%2d H=%2d n=%4d cand=%d gen=%d edge=%d qfp4=%d  checked=%6d  max_abs=%.3e  max_rel=%.3e\n",
                ok ? "PASS" : "FAIL", name, T, heads, n, use_cand ? 1 : 0, gen,
                inject_edge_scales ? 1 : 0, q_exact_fp4 ? 1 : 0,
                st.checked, st.max_abs, st.max_rel);
    if (!ok) {
        std::fprintf(stderr, "FAILED case %s: inf_mismatches=%d max_rel=%.3e tol=%.3e\n",
                     name, st.inf_mismatches, st.max_rel, rel_tol);
        std::exit(1);
    }
    return st;
}

void bench_indexer(int heads, int T, int n, std::mt19937& rng) {
    std::uniform_real_distribution<float> qdist(-2.0f, 2.0f);
    std::uniform_real_distribution<float> wdist(0.0f, 0.5f);
    std::uniform_int_distribution<int> code_dist(0, 15);
    std::uniform_int_distribution<int> scale_dist(122, 132);
    std::vector<float> q((size_t) T * heads * kHD);
    std::vector<float> w((size_t) T * 64, 0.0f);
    std::vector<uint8_t> kp((size_t) n * kRowBytes, 0);
    for (auto& v : q) v = qdist(rng);
    for (int t = 0; t < T; ++t) {
        for (int b = 0; b < heads * (kHD / 32); ++b) quant_fp4p_q_block(q.data() + ((size_t) t * heads * kHD) + b * 32);
        for (int h = 0; h < heads; ++h) w[(size_t) t * 64 + h] = wdist(rng);
    }
    for (int p = 0; p < n; ++p) {
        uint8_t* kr = kp.data() + (size_t) p * kRowBytes;
        for (int j = 0; j < kHD / 2; ++j) kr[j] = (uint8_t) (code_dist(rng) | (code_dist(rng) << 4));
        for (int b = 0; b < kHD / 32; ++b) kr[kHD / 2 + b] = (uint8_t) scale_dist(rng);
    }
    float *dq = nullptr, *dw = nullptr, *dout = nullptr;
    uint8_t* dk = nullptr;
    gpu_check(cudaMalloc(&dq, q.size() * sizeof(float)), "bench malloc q");
    gpu_check(cudaMalloc(&dw, w.size() * sizeof(float)), "bench malloc w");
    gpu_check(cudaMalloc(&dk, kp.size()), "bench malloc k");
    gpu_check(cudaMalloc(&dout, (size_t) T * n * sizeof(float)), "bench malloc out");
    gpu_check(cudaMemcpy(dq, q.data(), q.size() * sizeof(float), cudaMemcpyHostToDevice), "bench h2d q");
    gpu_check(cudaMemcpy(dw, w.data(), w.size() * sizeof(float), cudaMemcpyHostToDevice), "bench h2d w");
    gpu_check(cudaMemcpy(dk, kp.data(), kp.size(), cudaMemcpyHostToDevice), "bench h2d k");
    strata::ds4::Rows lim{};
    for (int t = 0; t < T; ++t) { lim.n[t] = n; lim.k[t] = 32; }

    auto time_ms = [&](bool tc) {
        for (int i = 0; i < 5; ++i)
            strata::ds4::index_score(dq, dw, dk, heads, kHD, T, n, nullptr, 0, 1, lim, dout, n, nullptr, strata::ds4::kKvFp4p, tc);
        gpu_check(cudaDeviceSynchronize(), "bench warmup");
        cudaEvent_t a, b;
        gpu_check(cudaEventCreate(&a), "ev a");
        gpu_check(cudaEventCreate(&b), "ev b");
        constexpr int kIters = 30;
        gpu_check(cudaEventRecord(a), "rec a");
        for (int i = 0; i < kIters; ++i)
            strata::ds4::index_score(dq, dw, dk, heads, kHD, T, n, nullptr, 0, 1, lim, dout, n, nullptr, strata::ds4::kKvFp4p, tc);
        gpu_check(cudaEventRecord(b), "rec b");
        gpu_check(cudaEventSynchronize(b), "sync b");
        float ms = 0.0f;
        gpu_check(cudaEventElapsedTime(&ms, a, b), "elapsed");
        (void) cudaEventDestroy(a);
        (void) cudaEventDestroy(b);
        return ms / kIters;
    };

    const float ms_sc = time_ms(false);
    const float ms_tc = time_ms(true);
    std::printf("[BENCH] T=%2d H=%2d n=%5d  scalar=%.4f ms  wmma=%.4f ms  speedup=%.2fx\n",
                T, heads, n, ms_sc, ms_tc, ms_tc > 0.0f ? ms_sc / ms_tc : 0.0f);
    (void) cudaFree(dq);
    (void) cudaFree(dw);
    (void) cudaFree(dk);
    (void) cudaFree(dout);
}

}  // namespace

int main(int argc, char** argv) {
    bool do_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) do_bench = true;
    }

    int dev = 0;
    cudaDeviceProp prop{};
    gpu_check(cudaGetDevice(&dev), "getDevice");
    gpu_check(cudaGetDeviceProperties(&prop, dev), "getDeviceProperties");
    std::printf("ds4_index_tc_test: GPU%d %s (arch=%s)\n", dev, prop.name, prop.gcnArchName);

    std::mt19937 rng(0xD5417C01u);

    // Exact FP4-grid queries: WMMA integer dots are mathematically exact, only FP32 sum order differs (~1e-6).
    const float exact_tol = 2e-5f;
    run_case("exact_T1_n1",       32,  1,   1, false, 0,   16, 1, 0, exact_tol, rng, true,  true);
    run_case("exact_T1_n127",     32,  1, 127, false, 0,  127, 1, 0, exact_tol, rng, true,  true);
    run_case("exact_T1_n128",     32,  1, 128, false, 0,  128, 1, 0, exact_tol, rng, true,  true);
    run_case("exact_T1_n129",     32,  1, 129, false, 0,  129, 1, 0, exact_tol, rng, true,  true);
    run_case("exact_T2_n257",     32,  2, 257, false, 0,  257, 1, 0, exact_tol, rng, true,  true);
    run_case("exact_T3_n384",     32,  3, 384, false, 0,  384, 1, 0, exact_tol, rng, false, true);
    run_case("exact_T4_n513",     32,  4, 513, false, 0,  513, 1, 0, exact_tol, rng, false, true);
    run_case("exact_T5_n300",     32,  5, 300, false, 0,  300, 1, 0, exact_tol, rng, false, true);
    run_case("exact_T6_n640",     32,  6, 640, false, 0,  640, 1, 0, exact_tol, rng, false, true);
    run_case("exact_T8_n1025",    32,  8, 1025, false, 0, 1025, 1, 0, exact_tol, rng, false, true);
    run_case("exact_T16_n512",    32, 16, 512, false, 0,  512, 1, 0, exact_tol, rng, false, true);
    run_case("exact_H16_T4_n260", 16,  4, 260, false, 0,  260, 1, 0, exact_tol, rng, true,  true);
    run_case("exact_H19_T3_n200", 19,  3, 200, false, 0,  200, 1, 0, exact_tol, rng, true,  true);
    run_case("exact_gen1_T8",     32,  8, 520, false, 1,  520, 1, 0, exact_tol, rng, false, true);
    run_case("exact_cand_T4",     32,  4, 256, true,  0,  512, 8, 32, exact_tol, rng, true, true);
    run_case("exact_cand_gen2",   32,  6, 256, true,  2,  512, 8, 32, exact_tol, rng, false, true);

    // Smoke test with general (non-FP4) float queries to confirm no NaN/crash/saturation; quantization rounds to 4-bit mantissa.
    run_case("smoke_genq_T4",     32,  4, 256, false, 0,  256, 1, 0, 0.25f, rng, true, false);

    if (do_bench) {
        bench_indexer(32, 1, 4096, rng);
        bench_indexer(32, 4, 8192, rng);
        bench_indexer(32, 8, 16384, rng);
    }

    std::printf("ds4_index_tc_test: ALL PASSED\n");
    return 0;
}
