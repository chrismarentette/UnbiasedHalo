// tests/prefill/hc_upmix_order_test.cpp - CPU-only host test for the exact gfx11 HC up-mix K order.
#include "strata/prefill/hc_upmix_order.hpp"

#include <cstdio>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

namespace {
int g_checks = 0;
int g_fails = 0;
void check(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fails;
    }
}
std::string read_text(const std::string& path) {
    std::ifstream f(path);
    if (!f) return {};
    return std::string(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}
}  // namespace

int main(int argc, char** argv) {
    using strata::prefill::hc_upmix_rot_k;

    // 1. The solution-1177 stagger: 128 values per token tile (4 k tiles of 32), modulo 32 tiles, wrapping at K.
    check(hc_upmix_rot_k(256, 0) == 0, "K=256 tile 0 starts at 0");
    check(hc_upmix_rot_k(256, 1) == 128, "K=256 tile 1 starts at 128");
    check(hc_upmix_rot_k(256, 2) == 0, "K=256 tile 2 wraps to 0");
    check(hc_upmix_rot_k(320, 0) == 0, "K=320 tile 0 starts at 0");
    check(hc_upmix_rot_k(320, 1) == 128, "K=320 tile 1 starts at 128");
    check(hc_upmix_rot_k(320, 2) == 256, "K=320 tile 2 starts at 256");
    check(hc_upmix_rot_k(320, 3) == 64, "K=320 tile 3 wraps to 64");
    check(hc_upmix_rot_k(320, 32) == hc_upmix_rot_k(320, 0), "32-tile stagger period");

    // 2. Every rotated 16-value walk covers K once, and agrees with the HCD_EXACT slab rotation formula.
    for (int64_t K : {256, 320, 512, 10240}) {
        const int64_t slabs = K / 64;
        for (int64_t tt = 0; tt < 64; ++tt) {
            const int64_t start = hc_upmix_rot_k(K, tt);
            check(start >= 0 && start < K && start % 16 == 0, "rotation is an aligned in-range K offset");
            std::vector<int> seen((size_t) K, 0);
            int bad = 0;
            for (int64_t ks = 0; ks < K; ks += 16) {
                int64_t k = start + ks;
                if (k >= K) k -= K;
                for (int j = 0; j < 16; ++j) {
                    if (++seen[(size_t) (k + j) % (size_t) K] != 1) ++bad;
                }
            }
            check(bad == 0, "rotated walk visits every K position exactly once");
            const int64_t slab_rot = (2 * (tt % 32)) % slabs;
            check(start == (slab_rot * 64) % K, "matches HCD_EXACT solution 1176/1177 slab rotation");
        }
    }

    // 3. Source wiring: kernels.cu uses the shared helper and 96-row token tile; prefill.cpp gates on exact solution
    //    and a non-F16 activation image; gemm.cu fails closed on HIP without hipBLASLt and on f16_io.
    const std::string kernels = read_text(argc > 1 ? argv[1] : "src/prefill/kernels.cu");
    const std::string prefill = read_text(argc > 2 ? argv[2] : "src/prefill/prefill.cpp");
    const std::string gemm = read_text(argc > 3 ? argv[3] : "src/prefill/gemm.cu");
    check(!kernels.empty() && !prefill.empty() && !gemm.empty(),
          "must be able to read kernels.cu, prefill.cpp and gemm.cu");
    if (!kernels.empty()) {
        check(kernels.find("hc_upmix_order.hpp") != std::string::npos, "kernels.cu includes hc_upmix_order.hpp");
        check(kernels.find("UM_T = 96") != std::string::npos, "gr_upmix uses the 96-row solution tile");
        check(kernels.find("hc_upmix_rot_k(LR, blockIdx.y)") != std::string::npos,
              "gr_upmix derives its K start from the shared helper");
        check(kernels.find("16 * wave;\n    const int d0") != std::string::npos, "gr_upmix keeps 16-row warps");
    }
    if (!prefill.empty()) {
        check(prefill.find("m.gemm.bf16_upmix_exact(T, D, LR)") != std::string::npos,
              "prefill gates STRATA_HC_UPMIX on the exact hipBLASLt solution");
        check(prefill.find("hc_upmix() && !m.f16_io") != std::string::npos,
              "prefill HC_UPMIX gate requires a non-F16 activation image (!m.f16_io)");
    }
    if (!gemm.empty()) {
        const size_t up = gemm.find("Gemm::bf16_upmix_exact");
        check(up != std::string::npos, "gemm.cu defines Gemm::bf16_upmix_exact");
        if (up != std::string::npos) {
            const std::string body = gemm.substr(up, 1400);
            check(body.find("if (f16_io_) return false") != std::string::npos,
                  "bf16_upmix_exact fails closed on FP16 activation image (f16_io_)");
            check(body.find("#elif defined(__HIPCC__)") != std::string::npos &&
                      body.find("return false;   // HIP without hipBLASLt") != std::string::npos,
                  "bf16_upmix_exact fails closed on HIP builds without hipBLASLt");
            check(body.find("return true;   // CUDA's fused") != std::string::npos,
                  "bf16_upmix_exact preserves the CUDA true contract");
        }
    }

    std::printf("hc_upmix_order_test: %d checks, %d failed\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
