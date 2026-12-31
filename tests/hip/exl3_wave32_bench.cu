// tests/hip/exl3_wave32_bench.cu - node2/gfx1151 microbenchmark for the Wave32 EXL3 decode/verify kernel
// (card 54aa90 / c48f90, workstream c). Run ONLY inside an approved node2 exclusive window via
// tools/exl3_wave32_node2_prereg.py.
//
// Measurement protocol v2 ("paired-median", frozen in PREREG-node2.md / docs/EXL3_WAVE32_KERNEL.md):
//   * QFN-shaped 2560x640 K=4 T=1 (L2-resident reference, not a gate) and DRAM-sized 16384x8192 K=4 T=1/T=4;
//   * fixed buffer sizes and deterministic seed (0x9e3779b97f4a7c15 ^ words); every device buffer is
//     over-allocated and aligned to a 4096-byte boundary, and the aligned pointer residue is recorded;
//   * fixed warmup (5 launches of each kernel) per case, then R=7 independent paired reps; each rep times
//     30 back-to-back GEMV launch() calls (which includes its xhat + reduce kernels) and 30 stream-read
//     launches over the SAME trellis buffer with CUDA events, alternating which kernel goes first each rep
//     so clock/thermal drift cancels instead of always penalizing the first-measured kernel;
//   * the gate uses medians over the 7 reps: median_gbs >= 0.85 * median_stream_gbs AND median of the
//     per-rep ratios >= 0.85 (threshold NEVER relaxed). Per-kernel spread (max-min)/median must be <= 5%
//     or the run is marked unstable and fails closed (retry the phase once; never lower the threshold).
// PREREG performance gate: T=1 large-matrix achieved GB/s >= 0.85 * stream-read baseline GB/s on the same buffer.
// The parity gate is tests/hip/exl3_wave32_parity.cu; compile/VGPR/spill gate is the prereg script's build stage.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "strata/kernels/exl3_wave32.hpp"

using namespace strata::kernels::exl3_w32;

namespace {

constexpr size_t kAlignBytes = 4096;
constexpr double kGateThreshold = 0.85;
constexpr double kMaxSpread = 0.05;
constexpr int kWarmupIters = 5;

template <typename T>
struct DevBuf {
    T* p = nullptr;
    void* raw = nullptr;
    size_t count = 0;
};

template <typename T>
bool dev_alloc_aligned(DevBuf<T>& b, size_t count) {
    const size_t bytes = count * sizeof(T);
    void* raw = nullptr;
    if (hipMalloc(&raw, bytes + kAlignBytes) != hipSuccess) return false;
    const uintptr_t addr = (reinterpret_cast<uintptr_t>(raw) + kAlignBytes - 1) & ~(uintptr_t)(kAlignBytes - 1);
    b.raw = raw;
    b.p = reinterpret_cast<T*>(addr);
    b.count = count;
    return true;
}

template <typename T>
bool dev_upload(DevBuf<T>& b, const std::vector<T>& h) {
    if (!dev_alloc_aligned(b, h.size())) return false;
    return hipMemcpy(b.p, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice) == hipSuccess;
}

template <typename T>
void dev_free(DevBuf<T>& b) {
    if (b.raw != nullptr) (void) hipFree(b.raw);
    b.raw = nullptr;
    b.p = nullptr;
    b.count = 0;
}

template <typename T>
bool dev_alloc_zero(DevBuf<T>& b, size_t count) {
    if (!dev_alloc_aligned(b, count)) return false;
    return hipMemset(b.p, 0, count * sizeof(T)) == hipSuccess;
}

__global__ void stream_read_kernel(const uint32_t* __restrict__ data, size_t words,
                                   uint32_t* __restrict__ sink) {
    uint32_t acc = 0;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < words; i += stride)
        acc ^= __ldg(data + i);
    if (acc == 0xdeadbeefu) atomicXor(sink, acc);
}

bool sample_stream(const uint32_t* d_tr, size_t words, uint32_t* d_sink, int iters, float& ms) {
    const int block = 256;
    int blocks = static_cast<int>((words + block - 1) / block);
    if (blocks > 4096) blocks = 4096;
    if (blocks < 1) blocks = 1;
    if (hipDeviceSynchronize() != hipSuccess) return false;
    hipEvent_t a, b;
    if (hipEventCreate(&a) != hipSuccess) return false;
    if (hipEventCreate(&b) != hipSuccess) {
        hipEventDestroy(a);
        return false;
    }
    bool ok = hipEventRecord(a, nullptr) == hipSuccess;
    for (int i = 0; ok && i < iters; ++i) stream_read_kernel<<<blocks, block>>>(d_tr, words, d_sink);
    if (ok) ok = hipEventRecord(b, nullptr) == hipSuccess;
    if (ok) ok = hipEventSynchronize(b) == hipSuccess;
    if (ok) ok = hipDeviceSynchronize() == hipSuccess;
    float elapsed = 0.0f;
    if (ok) ok = hipEventElapsedTime(&elapsed, a, b) == hipSuccess;
    hipEventDestroy(a);
    hipEventDestroy(b);
    ms = elapsed;
    return ok && ms > 0.0f;
}

bool sample_gemv(const Wave32Args& a, int iters, float& ms) {
    if (hipDeviceSynchronize() != hipSuccess) return false;
    hipEvent_t e0, e1;
    if (hipEventCreate(&e0) != hipSuccess) return false;
    if (hipEventCreate(&e1) != hipSuccess) {
        hipEventDestroy(e0);
        return false;
    }
    bool ok = hipEventRecord(e0, nullptr) == hipSuccess;
    for (int i = 0; ok && i < iters; ++i) ok = launch_wave32_gemv(a, nullptr);
    if (ok) ok = hipEventRecord(e1, nullptr) == hipSuccess;
    if (ok) ok = hipEventSynchronize(e1) == hipSuccess;
    if (ok) ok = hipDeviceSynchronize() == hipSuccess;
    float elapsed = 0.0f;
    if (ok) ok = hipEventElapsedTime(&elapsed, e0, e1) == hipSuccess;
    hipEventDestroy(e0);
    hipEventDestroy(e1);
    ms = elapsed;
    return ok && ms > 0.0f;
}

bool warmup_stream(const uint32_t* d_tr, size_t words, uint32_t* d_sink, int iters) {
    const int block = 256;
    int blocks = static_cast<int>((words + block - 1) / block);
    if (blocks > 4096) blocks = 4096;
    if (blocks < 1) blocks = 1;
    for (int i = 0; i < iters; ++i) stream_read_kernel<<<blocks, block>>>(d_tr, words, d_sink);
    return hipDeviceSynchronize() == hipSuccess;
}

bool warmup_gemv(const Wave32Args& a, int iters) {
    for (int i = 0; i < iters; ++i)
        if (!launch_wave32_gemv(a, nullptr)) return false;
    return hipDeviceSynchronize() == hipSuccess;
}

double median_of(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n % 2) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

double spread_of(const std::vector<double>& v, double med) {
    if (v.empty() || med <= 0.0) return 1.0;
    const auto mm = std::minmax_element(v.begin(), v.end());
    return (*mm.second - *mm.first) / med;
}

struct Case {
    std::string name;
    int k, n, K, T;
    bool gate;
};

}  // namespace

int main(int argc, char** argv) {
    const char* json_path = nullptr;
    int iters = 30;
    int stream_iters = 30;
    int reps = 7;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--json") == 0 && i + 1 < argc) json_path = argv[++i];
        else if (std::strcmp(argv[i], "--iters") == 0 && i + 1 < argc) iters = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--stream-iters") == 0 && i + 1 < argc) stream_iters = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--reps") == 0 && i + 1 < argc) reps = std::atoi(argv[++i]);
    }
    if (iters < 1 || stream_iters < 1 || reps < 5) {
        std::fprintf(stderr, "bench: need --iters>=1 --stream-iters>=1 --reps>=5 (got %d %d %d)\n",
                     iters, stream_iters, reps);
        return 2;
    }
    const Case cases[] = {
        {"qfn_2560x640_K4_T1_L2", 2560, 640, 4, 1, false},
        {"large_16384x8192_K4_T1", 16384, 8192, 4, 1, true},
        {"large_16384x8192_K4_T4", 16384, 8192, 4, 4, false},
    };
    bool ok = true;
    double gate_ratio = 0.0;          // ratio of medians: median_gbs / median_stream_gbs
    double gate_median_ratio = 0.0;   // median of the per-rep ratios
    double gate_gbs = 0.0, gate_stream_gbs = 0.0;
    double gate_gbs_spread = 0.0, gate_stream_spread = 0.0;
    std::string json_cases;
    for (const auto& c : cases) {
        const int k2 = 2 * c.K;
        const size_t nw = static_cast<size_t>(tile_words(k2));
        const size_t words = static_cast<size_t>(c.k / 16) * static_cast<size_t>(c.n / 16) * nw;
        std::vector<uint32_t> h_tr(words);
        uint64_t s = 0x9e3779b97f4a7c15ull ^ static_cast<uint64_t>(words);
        for (auto& w : h_tr) {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            w = static_cast<uint32_t>(s >> 16);
        }
        std::vector<uint16_t> h_suh(c.k, 0x2000), h_svh(c.n, 0x3800);   // 0.03125, 0.5: finite
        std::vector<float> h_x(static_cast<size_t>(c.T) * c.k);
        for (size_t i = 0; i < h_x.size(); ++i)
            h_x[i] = static_cast<float>((static_cast<int>(i % 97) - 48)) / 32.0f;

        DevBuf<uint32_t> d_tr, d_sink;
        DevBuf<uint16_t> d_suh, d_svh;
        DevBuf<float> d_x, d_y;
        bool alloc_ok = dev_upload(d_tr, h_tr) && dev_upload(d_suh, h_suh) &&
                        dev_upload(d_svh, h_svh) && dev_upload(d_x, h_x);
        if (alloc_ok) alloc_ok = dev_alloc_aligned(d_y, static_cast<size_t>(c.T) * c.n);
        if (alloc_ok) alloc_ok = dev_alloc_zero(d_sink, 1);
        if (!alloc_ok) {
            std::fprintf(stderr, "bench: allocation failed for %s\n", c.name.c_str());
            return 2;
        }
        const uintptr_t tr_addr = reinterpret_cast<uintptr_t>(d_tr.p);
        const uint64_t tr_align_ok = (tr_addr % kAlignBytes) == 0 ? 1 : 0;

        Wave32Args a;
        a.m = make_wave32_mat(d_tr.p, d_suh.p, d_svh.p, c.k, c.n, k2, 2);
        a.x = d_x.p;
        a.x_stride = c.k;
        a.y = d_y.p;
        a.y_stride = c.n;
        a.T = c.T;
        a.alpha = 1.0f;
        const double weight_bytes = static_cast<double>(words) * 4.0 +
                                    static_cast<double>(c.k + c.n) * 2.0;
        const double act_bytes = static_cast<double>(c.T) * (c.k + c.n) * 4.0;
        const double bytes_per_token = weight_bytes + act_bytes / c.T;

        std::vector<double> v_gbs, v_stream_gbs, v_ratio, v_ms, v_stream_ms;
        bool reps_ok = warmup_gemv(a, kWarmupIters) &&
                       warmup_stream(d_tr.p, words, d_sink.p, kWarmupIters);
        for (int r = 0; reps_ok && r < reps; ++r) {
            float g_ms = 0.0f, s_ms = 0.0f;
            // Alternate order each rep so neither kernel is systematically measured first (clock ramp bias).
            if (r % 2 == 0) {
                reps_ok = sample_gemv(a, iters, g_ms) &&
                          sample_stream(d_tr.p, words, d_sink.p, stream_iters, s_ms);
            } else {
                reps_ok = sample_stream(d_tr.p, words, d_sink.p, stream_iters, s_ms) &&
                          sample_gemv(a, iters, g_ms);
            }
            if (!reps_ok) break;
            const double gbs = bytes_per_token * a.T * iters / (static_cast<double>(g_ms) * 1.0e6);
            const double sgbs = static_cast<double>(words) * 4.0 * stream_iters /
                                (static_cast<double>(s_ms) * 1.0e6);
            v_ms.push_back(g_ms);
            v_stream_ms.push_back(s_ms);
            v_gbs.push_back(gbs);
            v_stream_gbs.push_back(sgbs);
            v_ratio.push_back(sgbs > 0.0 ? gbs / sgbs : 0.0);
        }
        const double med_gbs = median_of(v_gbs);
        const double med_stream = median_of(v_stream_gbs);
        const double med_ratio = median_of(v_ratio);
        const double ratio_of_med = med_stream > 0.0 ? med_gbs / med_stream : 0.0;
        const double gbs_spread = spread_of(v_gbs, med_gbs);
        const double stream_spread = spread_of(v_stream_gbs, med_stream);
        const bool stable = reps_ok && gbs_spread <= kMaxSpread && stream_spread <= kMaxSpread;
        const bool perf_ok = med_gbs > 0.0 && med_stream > 0.0 &&
                             med_gbs >= kGateThreshold * med_stream &&
                             med_ratio >= kGateThreshold;
        bool case_ok = reps_ok;
        if (c.gate) {
            gate_ratio = ratio_of_med;
            gate_median_ratio = med_ratio;
            gate_gbs = med_gbs;
            gate_stream_gbs = med_stream;
            gate_gbs_spread = gbs_spread;
            gate_stream_spread = stream_spread;
            case_ok = reps_ok && perf_ok && stable;
            ok &= case_ok;
        }
        std::printf("%-28s K=%d T=%d: med %.3f ms  %.1f GB/s  stream med %.1f GB/s  ratio %.3f "
                    "(med-rep-ratio %.3f, spreads %.3f/%.3f) %s%s\n",
                    c.name.c_str(), c.K, c.T, median_of(v_ms), med_gbs, med_stream, ratio_of_med,
                    med_ratio, gbs_spread, stream_spread, case_ok ? "PASS" : "FAIL",
                    stable ? "" : " UNSTABLE");
        if (!json_cases.empty()) json_cases += ",\n";
        {
            std::string reps_json;
            for (size_t i = 0; i < v_gbs.size(); ++i) {
                char buf[256];
                std::snprintf(buf, sizeof(buf),
                              "%s{\"rep\": %zu, \"gemv_first\": %s, \"ms\": %.4f, \"gbs\": %.3f, "
                              "\"stream_ms\": %.4f, \"stream_gbs\": %.3f, \"ratio\": %.4f}",
                              i ? ", " : "", i, (i % 2 == 0) ? "true" : "false", v_ms[i], v_gbs[i],
                              v_stream_ms[i], v_stream_gbs[i], v_ratio[i]);
                reps_json += buf;
            }
            char buf[512];
            std::snprintf(buf, sizeof(buf),
                          "  {\"name\": \"%s\", \"k\": %d, \"n\": %d, \"K\": %d, \"T\": %d, \"gate\": %s, "
                          "\"ok\": %s, \"stable\": %s, \"reps_ok\": %s, \"reps\": %d, "
                          "\"ms\": %.4f, \"gbs\": %.3f, \"stream_ms\": %.4f, \"stream_gbs\": %.3f, "
                          "\"ratio\": %.4f, \"median_rep_ratio\": %.4f, \"gbs_spread\": %.4f, "
                          "\"stream_spread\": %.4f, \"tr_align_ok\": %llu, \"samples\": [%s]}",
                          c.name.c_str(), c.k, c.n, c.K, c.T, c.gate ? "true" : "false",
                          case_ok ? "true" : "false", stable ? "true" : "false", reps_ok ? "true" : "false",
                          reps, median_of(v_ms), med_gbs, median_of(v_stream_ms), med_stream,
                          ratio_of_med, med_ratio, gbs_spread, stream_spread,
                          static_cast<unsigned long long>(tr_align_ok), reps_json.c_str());
            json_cases += buf;
        }
        dev_free(d_tr);
        dev_free(d_sink);
        dev_free(d_suh);
        dev_free(d_svh);
        dev_free(d_x);
        dev_free(d_y);
    }
    std::printf("BENCH %s (PREREG gate v2 paired-median: T=1 large median ratio>=0.85 and median-of-rep-ratios>=0.85, "
                "spread<=0.05; observed ratio=%.4f med_ratio=%.4f)\n",
                ok ? "OK" : "FAILED", gate_ratio, gate_median_ratio);
    if (json_path != nullptr) {
        FILE* f = std::fopen(json_path, "w");
        if (f != nullptr) {
            std::fprintf(f,
                         "{\"ok\": %s, \"bench_protocol\": \"v2-paired-median\", "
                         "\"gate\": \"T1_large_median_gbs>=0.85*median_stream_gbs AND median_rep_ratio>=0.85\", "
                         "\"threshold\": 0.85, \"max_spread\": 0.05, \"reps\": %d, \"iters\": %d, "
                         "\"stream_iters\": %d, \"warmup_iters\": %d, \"alignment_bytes\": %zu, "
                         "\"seed\": \"0x9e3779b97f4a7c15 ^ words\", "
                         "\"gate_ratio\": %.4f, \"gate_median_ratio\": %.4f, \"gate_gbs\": %.3f, "
                         "\"gate_stream_gbs\": %.3f, \"gate_gbs_spread\": %.4f, \"gate_stream_spread\": %.4f, "
                         "\"cases\": [\n%s\n]}\n",
                         ok ? "true" : "false", reps, iters, stream_iters, kWarmupIters, kAlignBytes,
                         gate_ratio, gate_median_ratio, gate_gbs, gate_stream_gbs,
                         gate_gbs_spread, gate_stream_spread, json_cases.c_str());
            std::fclose(f);
        }
    }
    return ok ? 0 : 1;
}
