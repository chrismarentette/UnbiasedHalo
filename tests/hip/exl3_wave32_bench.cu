// tests/hip/exl3_wave32_bench.cu - node2/gfx1151 microbenchmark for the Wave32 EXL3 decode/verify kernel
// (card 54aa90, workstream c). Run ONLY inside an approved node2 exclusive window via tools/exl3_wave32_node2_prereg.py.
//
// Measures:
//   * QFN-shaped 2560x640 K=4 T=1 (L2-resident reference, not a gate);
//   * DRAM-sized 16384x8192 K=4 T=1 and T=4 (bytes > 64 MB) against a same-buffer stream-read roofline kernel.
// PREREG performance gate: T=1 large-matrix achieved GB/s >= 0.85 * stream-read baseline GB/s on the same buffers.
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

template <typename T>
bool dev_alloc_copy(T** d, const std::vector<T>& h) {
    if (hipMalloc(reinterpret_cast<void**>(d), h.size() * sizeof(T)) != hipSuccess) return false;
    return hipMemcpy(*d, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice) == hipSuccess;
}

__global__ void stream_read_kernel(const uint32_t* __restrict__ data, size_t words,
                                   uint32_t* __restrict__ sink) {
    uint32_t acc = 0;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < words; i += stride)
        acc ^= __ldg(data + i);
    if (acc == 0xdeadbeefu) atomicXor(sink, acc);
}

float time_stream(const uint32_t* d_tr, size_t words, uint32_t* d_sink, int iters) {
    const int block = 256;
    int blocks = static_cast<int>((words + block - 1) / block);
    if (blocks > 4096) blocks = 4096;
    if (blocks < 1) blocks = 1;
    for (int i = 0; i < 3; ++i) stream_read_kernel<<<blocks, block>>>(d_tr, words, d_sink);
    hipDeviceSynchronize();
    hipEvent_t a, b;
    hipEventCreate(&a);
    hipEventCreate(&b);
    hipEventRecord(a, nullptr);
    for (int i = 0; i < iters; ++i) stream_read_kernel<<<blocks, block>>>(d_tr, words, d_sink);
    hipEventRecord(b, nullptr);
    hipEventSynchronize(b);
    float ms = 0.0f;
    hipEventElapsedTime(&ms, a, b);
    hipEventDestroy(a);
    hipEventDestroy(b);
    return ms;
}

struct RunResult {
    float ms = 0.0f;
    double gbs = 0.0;
    double token_gbs = 0.0;
    bool ok = false;
};

RunResult time_gemv(const Wave32Args& a, int iters, double bytes_per_token) {
    RunResult r;
    // Warmup + timing (events around the loop; launch checks happen inside launch_wave32_gemv).
    for (int i = 0; i < 3; ++i)
        if (!launch_wave32_gemv(a, nullptr)) return r;
    hipDeviceSynchronize();
    hipEvent_t e0, e1;
    hipEventCreate(&e0);
    hipEventCreate(&e1);
    hipEventRecord(e0, nullptr);
    bool launched = true;
    for (int i = 0; i < iters; ++i)
        if (!launch_wave32_gemv(a, nullptr)) {
            launched = false;
            break;
        }
    hipEventRecord(e1, nullptr);
    hipEventSynchronize(e1);
    if (!launched || hipDeviceSynchronize() != hipSuccess) return r;
    float ms = 0.0f;
    hipEventElapsedTime(&ms, e0, e1);
    hipEventDestroy(e0);
    hipEventDestroy(e1);
    r.ms = ms;
    r.gbs = bytes_per_token * a.T * iters / (static_cast<double>(ms) * 1.0e6);   // bytes / ns? ms*1e6 ns -> GB/s
    r.token_gbs = r.gbs / a.T;
    r.ok = ms > 0.0f;
    return r;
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
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--json") == 0 && i + 1 < argc) json_path = argv[++i];
        else if (std::strcmp(argv[i], "--iters") == 0 && i + 1 < argc) iters = std::atoi(argv[++i]);
    }
    const Case cases[] = {
        {"qfn_2560x640_K4_T1_L2", 2560, 640, 4, 1, false},
        {"large_16384x8192_K4_T1", 16384, 8192, 4, 1, true},
        {"large_16384x8192_K4_T4", 16384, 8192, 4, 4, false},
    };
    bool ok = true;
    double gate_ratio = 0.0;
    double gate_gbs = 0.0, gate_stream_gbs = 0.0;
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

        uint32_t *d_tr = nullptr, *d_sink = nullptr;
        uint16_t *d_suh = nullptr, *d_svh = nullptr;
        float *d_x = nullptr, *d_y = nullptr;
        bool alloc_ok = dev_alloc_copy(&d_tr, h_tr) && dev_alloc_copy(&d_suh, h_suh) &&
                        dev_alloc_copy(&d_svh, h_svh) && dev_alloc_copy(&d_x, h_x);
        if (alloc_ok) alloc_ok = hipMalloc(reinterpret_cast<void**>(&d_y),
                                          static_cast<size_t>(c.T) * c.n * sizeof(float)) == hipSuccess;
        if (alloc_ok) alloc_ok = hipMalloc(reinterpret_cast<void**>(&d_sink), sizeof(uint32_t)) == hipSuccess;
        if (!alloc_ok) {
            std::fprintf(stderr, "bench: allocation failed for %s\n", c.name.c_str());
            return 2;
        }
        if (hipMemset(d_sink, 0, sizeof(uint32_t)) != hipSuccess) return 2;
        Wave32Args a;
        a.m = make_wave32_mat(d_tr, d_suh, d_svh, c.k, c.n, k2, 2);
        a.x = d_x;
        a.x_stride = c.k;
        a.y = d_y;
        a.y_stride = c.n;
        a.T = c.T;
        a.alpha = 1.0f;
        const double weight_bytes = static_cast<double>(words) * 4.0 +
                                    static_cast<double>(c.k + c.n) * 2.0;
        const double act_bytes = static_cast<double>(c.T) * (c.k + c.n) * 4.0;
        const double bytes_per_token = weight_bytes + act_bytes / c.T;
        const RunResult r = time_gemv(a, iters, bytes_per_token);
        const float stream_ms = time_stream(d_tr, words, d_sink, std::max(5, iters / 2));
        const double stream_gbs = static_cast<double>(words) * 4.0 * std::max(5, iters / 2) /
                                  (static_cast<double>(stream_ms) * 1.0e6);
        bool case_ok = r.ok;
        double ratio = stream_gbs > 0.0 ? r.gbs / stream_gbs : 0.0;
        if (c.gate) {
            gate_ratio = ratio;
            gate_gbs = r.gbs;
            gate_stream_gbs = stream_gbs;
            case_ok = r.ok && ratio >= 0.85;
            ok &= case_ok;
        }
        std::printf("%-28s K=%d T=%d: %.3f ms  %.1f GB/s  (%.1f GB/s/token)  stream %.1f GB/s  ratio %.3f %s\n",
                    c.name.c_str(), c.K, c.T, r.ms, r.gbs, r.token_gbs, stream_gbs, ratio,
                    case_ok ? "PASS" : "FAIL");
        if (!json_cases.empty()) json_cases += ",\n";
        char buf[512];
        std::snprintf(buf, sizeof(buf),
                      "  {\"name\": \"%s\", \"k\": %d, \"n\": %d, \"K\": %d, \"T\": %d, \"ms\": %.4f, "
                      "\"gbs\": %.3f, \"token_gbs\": %.3f, \"stream_gbs\": %.3f, \"ratio\": %.4f, "
                      "\"gate\": %s, \"ok\": %s}",
                      c.name.c_str(), c.k, c.n, c.K, c.T, r.ms, r.gbs, r.token_gbs, stream_gbs, ratio,
                      c.gate ? "true" : "false", case_ok ? "true" : "false");
        json_cases += buf;
        hipFree(d_tr);
        hipFree(d_sink);
        hipFree(d_suh);
        hipFree(d_svh);
        hipFree(d_x);
        hipFree(d_y);
    }
    std::printf("BENCH %s (PREREG gate: T=1 large ratio >= 0.85, observed %.4f)\n", ok ? "OK" : "FAILED", gate_ratio);
    if (json_path != nullptr) {
        FILE* f = std::fopen(json_path, "w");
        if (f != nullptr) {
            std::fprintf(f,
                         "{\"ok\": %s, \"gate\": \"T1_large_gbs_vs_stream_gbs>=0.85\", \"gate_ratio\": %.4f, "
                         "\"gate_gbs\": %.3f, \"gate_stream_gbs\": %.3f, \"iters\": %d, \"cases\": [\n%s\n]}\n",
                         ok ? "true" : "false", gate_ratio, gate_gbs, gate_stream_gbs, iters, json_cases.c_str());
            std::fclose(f);
        }
    }
    return ok ? 0 : 1;
}
