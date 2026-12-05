#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace k = strata::kernels;

namespace {
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_wmma_parity: %s: %s\n", w, cudaGetErrorString(e));
        std::exit(2);
    }
}
template <typename T> T* up(const std::vector<T>& h) {
    T* d = nullptr;
    ck(cudaMalloc(&d, h.size() * sizeof(T) + 64), "malloc");
    ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    return d;
}
float h2f(uint16_t b) { __half h; *reinterpret_cast<uint16_t*>(&h) = b; return __half2float(h); }
uint16_t f2h(float f) { __half h = __float2half(f); return *reinterpret_cast<uint16_t*>(&h); }

std::vector<float> ref_fp64(const std::vector<float>& q, const std::vector<int8_t>& kq, const std::vector<uint16_t>& ks,
                            const std::vector<int8_t>& vq, const std::vector<uint16_t>& vs,
                            const std::vector<int32_t>& table, const std::vector<int32_t>& ids,
                            const std::vector<int32_t>& steps, int64_t cap, const k::QsaShapes& s, int64_t n_q) {
    const int64_t HD = s.head_dim, NH = s.n_head, NKV = s.n_head_kv, G = NH / NKV, PS = s.page_size;
    const double scale = 1.0 / std::sqrt((double) HD);
    std::vector<float> out((size_t) (n_q * NH * HD), 0.0f);
    for (int64_t t = 0; t < n_q; ++t) {
        const int64_t width = steps[t * k::kStepCount + k::kStepWidth];
        for (int64_t kvh = 0; kvh < NKV; ++kvh) {
            for (int64_t hl = 0; hl < G; ++hl) {
                const int64_t h = kvh * G + hl;
                const float* qp = q.data() + (t * NH + h) * HD;
                std::vector<double> scores;
                std::vector<int64_t> rows;
                scores.reserve((size_t) width);
                rows.reserve((size_t) width);
                double mx = -1e300;
                for (int64_t c = 0; c < width; ++c) {
                    const int32_t cell = ids[t * cap + c];
                    const int32_t page = table[cell / PS];
                    if (page < 0) continue;
                    const int64_t row = ((int64_t) page * NKV + kvh) * PS + (cell % PS);
                    double dot = 0.0;
                    for (int64_t d = 0; d < HD; ++d) {
                        const double kd = (double) kq[row * HD + d] * (double) h2f(ks[row * 4 + d / 64]);
                        dot += (double) qp[d] * kd;
                    }
                    const double sc = dot * scale;
                    if (sc > mx) mx = sc;
                    scores.push_back(sc);
                    rows.push_back(row);
                }
                if (rows.empty()) continue;
                double sum = 0.0;
                std::vector<double> acc((size_t) HD, 0.0);
                for (size_t i = 0; i < rows.size(); ++i) {
                    const double w = std::exp(scores[i] - mx);
                    sum += w;
                    const int64_t row = rows[i];
                    for (int64_t d = 0; d < HD; ++d) {
                        const double vd = (double) vq[row * HD + d] * (double) h2f(vs[row * 4 + d / 64]);
                        acc[(size_t) d] += w * vd;
                    }
                }
                for (int64_t d = 0; d < HD; ++d) {
                    out[(t * NH + h) * HD + d] = (float) (acc[(size_t) d] / sum);
                }
            }
        }
    }
    return out;
}
}  // namespace

int main(int argc, char** argv) {
    bool do_bench = (argc > 1 && std::strcmp(argv[1], "--bench") == 0);
    hipDeviceProp_t prop{};
    if (hipGetDeviceProperties(&prop, 0) != hipSuccess) return 77;
    if (prop.warpSize != 32 || std::strncmp(prop.gcnArchName, "gfx11", 5) != 0) {
        std::printf("SKIP: %s warpSize=%d\n", prop.gcnArchName, prop.warpSize);
        return 77;
    }

    const k::QsaShapes s = k::qsa_real_shapes();
    const int64_t HD = s.head_dim, NH = s.n_head, NKV = s.n_head_kv, PS = s.page_size;
    const int64_t ctx = 4096, pages = (ctx + PS - 1) / PS, rows = pages * NKV * PS;
    const int64_t cap = 2051;

    std::mt19937 rng(20261205);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_int_distribution<int> code(-127, 127);
    std::uniform_real_distribution<float> sc(0.005f, 0.03f);

    std::vector<int8_t> kq(rows * HD), vq(rows * HD);
    std::vector<uint16_t> ks(rows * 4), vs(rows * 4);
    for (auto& x : kq) x = (int8_t) code(rng);
    for (auto& x : vq) x = (int8_t) code(rng);
    for (auto& x : ks) x = f2h(sc(rng));
    for (auto& x : vs) x = f2h(sc(rng));

    std::vector<int32_t> table(pages);
    for (int64_t i = 0; i < pages; ++i) table[i] = (int32_t) i;
    std::shuffle(table.begin(), table.end(), rng);
    // Leave two non-resident blocks (-1) to verify masked-block handling.
    table[7] = -1;
    table[19] = -1;

    constexpr int kMaxQ = 16;
    std::vector<float> hq((size_t) (kMaxQ * NH * HD));
    for (int i = 0; i < (int) hq.size(); ++i) hq[i] = nd(rng) * ((i / (NH * HD) == 1) ? 0.01f : 2.0f);

    std::vector<int32_t> hids((size_t) (kMaxQ * cap), 0);
    std::vector<int32_t> hsteps((size_t) (kMaxQ * k::kStepCount), 0);
    const int widths[kMaxQ] = {2051, 17, 65, 193, 513, 2051, 129, 1025, 2051, 77, 144, 255, 64, 1, 2050, 2051};
    for (int t = 0; t < kMaxQ; ++t) {
        const int w = widths[t];
        hsteps[t * k::kStepCount + k::kStepWidth] = w;
        for (int c = 0; c < w; ++c) hids[t * cap + c] = (c * 3 + t * 17) % (int) ctx;
    }

    auto* d_q = up(hq);
    auto* d_kq = up(kq); auto* d_vq = up(vq);
    auto* d_ks = up(ks); auto* d_vs = up(vs);
    auto* d_tab = up(table);
    auto* d_ids = up(hids); auto* d_steps = up(hsteps);
    const size_t scr_f = (size_t) k::qsa_decode_attn_scratch_floats(cap, s);
    float* d_scr = nullptr; float* d_out = nullptr;
    ck(cudaMalloc(&d_scr, scr_f * kMaxQ * sizeof(float)), "malloc scr");
    ck(cudaMalloc(&d_out, (size_t) kMaxQ * NH * HD * sizeof(float)), "malloc out");

    k::QsaAttnPools pools{};
    pools.k_q = d_kq; pools.v_q = d_vq; pools.k_scale = d_ks; pools.v_scale = d_vs; pools.page_table = d_tab;

    const auto ref = ref_fp64(hq, kq, ks, vq, vs, table, hids, hsteps, cap, s, kMaxQ);

    for (int n_q : {1, 2, 4, 5, 8, 16}) {
        ck(cudaMemset(d_out, 0, (size_t) n_q * NH * HD * sizeof(float)), "zero");
        k::qsa_decode_attn_batch(d_q, pools, d_ids, d_steps, cap, s, d_scr, d_out, n_q, nullptr);
        ck(cudaDeviceSynchronize(), "sync");
        std::vector<float> got((size_t) n_q * NH * HD);
        ck(cudaMemcpy(got.data(), d_out, got.size() * sizeof(float), cudaMemcpyDeviceToHost), "dl");
        double max_abs = 0.0, max_ref = 0.0;
        for (size_t i = 0; i < got.size(); ++i) {
            max_abs = std::max(max_abs, (double) std::fabs(got[i] - ref[i]));
            max_ref = std::max(max_ref, (double) std::fabs(ref[i]));
        }
        const double rel = max_abs / std::max(1e-6, max_ref);
        std::printf("n_q=%2d max_abs=%.6f max_ref=%.6f rel=%.6f\n", n_q, max_abs, max_ref, rel);
        if (!std::isfinite(rel) || rel > 5e-3) {
            std::fprintf(stderr, "FAIL: n_q=%d rel=%.6f > 5e-3\n", n_q, rel);
            return 1;
        }
    }

    // Also verify qsa_decode_attn_step (n_q=1)
    ck(cudaMemset(d_out, 0, NH * HD * sizeof(float)), "zero step");
    k::qsa_decode_attn_step(d_q, pools, d_ids, d_steps, cap, s, d_scr, d_out, nullptr);
    ck(cudaDeviceSynchronize(), "sync step");
    std::vector<float> got1(NH * HD);
    ck(cudaMemcpy(got1.data(), d_out, got1.size() * sizeof(float), cudaMemcpyDeviceToHost), "dl step");
    double max_abs1 = 0.0, max_ref1 = 0.0;
    for (size_t i = 0; i < got1.size(); ++i) {
        max_abs1 = std::max(max_abs1, (double) std::fabs(got1[i] - ref[i]));
        max_ref1 = std::max(max_ref1, (double) std::fabs(ref[i]));
    }
    const double rel1 = max_abs1 / std::max(1e-6, max_ref1);
    std::printf("step   max_abs=%.6f max_ref=%.6f rel=%.6f\n", max_abs1, max_ref1, rel1);
    if (!std::isfinite(rel1) || rel1 > 5e-3) return 1;

    if (do_bench) {
        cudaEvent_t ev0, ev1;
        ck(cudaEventCreate(&ev0), "ev0");
        ck(cudaEventCreate(&ev1), "ev1");
        for (int n_q : {1, 2, 4, 8, 16}) {
            for (int w = 0; w < 5; ++w)
                k::qsa_decode_attn_batch(d_q, pools, d_ids, d_steps, cap, s, d_scr, d_out, n_q, nullptr);
            ck(cudaDeviceSynchronize(), "warm");
            ck(cudaEventRecord(ev0, nullptr), "e0");
            for (int it = 0; it < 100; ++it)
                k::qsa_decode_attn_batch(d_q, pools, d_ids, d_steps, cap, s, d_scr, d_out, n_q, nullptr);
            ck(cudaEventRecord(ev1, nullptr), "e1");
            ck(cudaEventSynchronize(ev1), "sync");
            float ms = 0.0f;
            ck(cudaEventElapsedTime(&ms, ev0, ev1), "elapsed");
            std::printf("bench cap=%lld n_q=%2d: %.2f us\n", (long long) cap, n_q, ms * 1000.0f / 100.0f);
        }
        cudaEventDestroy(ev0);
        cudaEventDestroy(ev1);
    }
    std::puts("qsa_decode_wmma_parity: ok");
    return 0;
}
