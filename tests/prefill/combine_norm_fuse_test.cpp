// tests/prefill/combine_norm_fuse_test.cpp - CPU-only host test for the opt-in exact
// moe_combine + gr_write_norm_rs fusion (card 754b96).
//
// Planted negative controls (compile with -D... -> MUST exit rc=1 with a failing check):
//   -DSTRATA_NEGCTL_COMBINE_NORM_ELIGIBILITY  (header drops the peer/cvec/loop/steer/PLE/debug/unfused guards)
//   -DSTRATA_NEGCTL_COMBINE_NORM_SUM_ORDER    (fused host model sums experts in reverse k order)
//   -DSTRATA_NEGCTL_COMBINE_NORM_NORM_ORDER   (fused host model uses a different block reduction order)
#include "strata/prefill/combine_norm_fuse.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <random>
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

float sigm_host(float x) { return 1.0f / (1.0f + std::exp(-x)); }

uint16_t bf_host(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}

float bf_to_float_host(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

uint16_t bf_lo_host(float f, uint16_t hi) { return bf_host(f - bf_to_float_host(hi)); }

// Stand-in for the FP16 image conversion: deliberately not the identity so a fused path that drops f16img differs.
uint16_t f16img_host(uint16_t h) { return (uint16_t) (h ^ 0x5a5au); }

float rsqrt_host(float x) { return 1.0f / std::sqrt(x); }

// Faithful host model of block_sum (256 threads, 8 warps, xor butterfly, lane 0 result).
float warp_sum_lane0(const float* vals) {
    float a[32], b[32];
    for (int i = 0; i < 32; ++i) a[i] = vals[i];
    for (int o = 16; o > 0; o >>= 1) {
        for (int i = 0; i < 32; ++i) b[i] = a[i] + a[i ^ o];
        for (int i = 0; i < 32; ++i) a[i] = b[i];
    }
    return a[0];
}

float block_sum_host(const float* thread_vals) {
    float sh[8];
    for (int w = 0; w < 8; ++w) {
        float lane_vals[32];
        for (int l = 0; l < 32; ++l) lane_vals[l] = thread_vals[w * 32 + l];
        sh[w] = warp_sum_lane0(lane_vals);
    }
    float tvals[32];
    for (int i = 0; i < 32; ++i) tvals[i] = i < 8 ? sh[i] : 0.0f;
    return warp_sum_lane0(tvals);
}

#ifdef STRATA_NEGCTL_COMBINE_NORM_NORM_ORDER
// Planted wrong reduction: linear sum over all 256 thread partials.
float block_sum_wrong_host(const float* thread_vals) {
    float s = 0.0f;
    for (int i = 0; i < 256; ++i) s += thread_vals[i];
    return s;
}
#endif

template <int N, int HC, int KU>
struct Case {
    static constexpr int GRW_PER = (N + 255) / 256;
    int64_t T = 0;
    int64_t ldx = 0;
    bool f16img = false;
    bool use_lo = false;
    bool row_sd = false;
};

template <int N, int HC, int KU>
void run_case(const Case<N, HC, KU>& cs, unsigned seed) {
    constexpr int GRW_PER = (N + 255) / 256;
    const int64_t T = cs.T, D = (int64_t) N * HC;
    const int64_t rows = T * KU;
    const int64_t ldx = cs.ldx > 0 ? cs.ldx : D;

    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    auto fill = [&](std::vector<float>& v) {
        for (float& x : v) x = dist(rng);
    };

    std::vector<float> Dm((size_t) rows * N), shared((size_t) T * N), w((size_t) rows), sg((size_t) T);
    std::vector<float> inj((size_t) T * HC), R0((size_t) T * D), wn((size_t) HC * N);
    std::vector<int32_t> slot((size_t) rows);
    std::vector<float> row_sd_v((size_t) rows);
    fill(Dm); fill(shared); fill(w); fill(sg); fill(inj); fill(R0); fill(wn); fill(row_sd_v);
    std::uniform_int_distribution<int32_t> sdist(0, (int32_t) rows - 1);
    for (int32_t& s : slot) s = sdist(rng);

    // ---- reference path: moe_combine (k order) then gr_write_norm_rs (one block per (t, c) row) ----
    std::vector<float> bo_ref((size_t) T * N);
    for (int64_t t = 0; t < T; ++t) {
        const float g = sigm_host(sg[(size_t) t]);
        for (int64_t d = 0; d < N; ++d) {
            float s = 0.0f;
            for (int j = 0; j < KU; ++j) {
                const int64_t r = slot[(size_t) (t * KU + j)];
                const float x = cs.row_sd ? Dm[(size_t) r * N + d] * row_sd_v[(size_t) r] : Dm[(size_t) r * N + d];
                s = std::fmaf(w[(size_t) (t * KU + j)], x, s);
            }
            bo_ref[(size_t) t * N + d] = s + shared[(size_t) t * N + d] * g;
        }
    }
    std::vector<float> R_ref = R0;
    std::vector<float> rs_ref((size_t) T * HC);
    std::vector<uint16_t> xn16_ref((size_t) T * ldx);
    std::vector<uint16_t> xn16_lo_ref((size_t) T * ldx);
    for (int64_t t = 0; t < T; ++t) {
        for (int c = 0; c < HC; ++c) {
            const float sc = 2.0f * sigm_host(inj[(size_t) (t * HC + c)] / (float) HC);
            std::vector<float> ss_threads(256, 0.0f);
            std::vector<float> vflat((size_t) 256 * GRW_PER);
            for (int tid = 0; tid < 256; ++tid) {
                int k = 0;
                for (int d = tid; d < N; d += 256, ++k) {
                    const int64_t j = t * D + (int64_t) c * N + d;
                    const float x = std::fmaf(bo_ref[(size_t) t * N + d], sc, R_ref[(size_t) j]);
                    R_ref[(size_t) j] = x;
                    vflat[(size_t) tid * GRW_PER + k] = x;
                    ss_threads[(size_t) tid] += x * x;
                }
            }
            const float rs = rsqrt_host(block_sum_host(ss_threads.data()) / (float) N + 1e-6f);
            rs_ref[(size_t) (t * HC + c)] = rs;
            for (int tid = 0; tid < 256; ++tid) {
                int k = 0;
                for (int d = tid; d < N; d += 256, ++k) {
                    const float x = vflat[(size_t) tid * GRW_PER + k] * rs * wn[(size_t) c * N + d];
                    const uint16_t h = bf_host(x);
                    const int64_t xo = t * ldx + (int64_t) c * N;
                    xn16_ref[(size_t) (xo + d)] = cs.f16img ? f16img_host(h) : h;
                    if (cs.use_lo) xn16_lo_ref[(size_t) (xo + d)] = bf_lo_host(x, h);
                }
            }
        }
    }

    // ---- fused path: one block per token, bo computed once and reused by all HC streams ----
    std::vector<float> bo_fused((size_t) T * N);
    std::vector<float> R_fused = R0;
    std::vector<float> rs_fused((size_t) T * HC);
    std::vector<uint16_t> xn16_fused((size_t) T * ldx);
    std::vector<uint16_t> xn16_lo_fused((size_t) T * ldx);
    for (int64_t t = 0; t < T; ++t) {
        const float g = sigm_host(sg[(size_t) t]);
        float sc[HC];
        for (int c = 0; c < HC; ++c) sc[c] = 2.0f * sigm_host(inj[(size_t) (t * HC + c)] / (float) HC);
        std::vector<float> vflat((size_t) 256 * HC * GRW_PER);
        std::vector<float> ss_threads((size_t) HC * 256, 0.0f);
        for (int tid = 0; tid < 256; ++tid) {
            int k = 0;
            for (int d = tid; d < N; d += 256, ++k) {
                float s = 0.0f;
#ifdef STRATA_NEGCTL_COMBINE_NORM_SUM_ORDER
                for (int j = KU - 1; j >= 0; --j) {
#else
                for (int j = 0; j < KU; ++j) {
#endif
                    const int64_t r = slot[(size_t) (t * KU + j)];
                    const float x = cs.row_sd ? Dm[(size_t) r * N + d] * row_sd_v[(size_t) r] : Dm[(size_t) r * N + d];
                    s = std::fmaf(w[(size_t) (t * KU + j)], x, s);
                }
                const float bo = s + shared[(size_t) t * N + d] * g;
                bo_fused[(size_t) t * N + d] = bo;
                for (int c = 0; c < HC; ++c) {
                    const int64_t j = t * D + (int64_t) c * N + d;
                    const float x = std::fmaf(bo, sc[c], R_fused[(size_t) j]);
                    R_fused[(size_t) j] = x;
                    vflat[((size_t) tid * HC + c) * GRW_PER + k] = x;
                    ss_threads[(size_t) c * 256 + tid] += x * x;
                }
            }
        }
        float rs[HC];
        for (int c = 0; c < HC; ++c) {
#ifdef STRATA_NEGCTL_COMBINE_NORM_NORM_ORDER
            const float bs = block_sum_wrong_host(&ss_threads[(size_t) c * 256]);
#else
            const float bs = block_sum_host(&ss_threads[(size_t) c * 256]);
#endif
            rs[c] = rsqrt_host(bs / (float) N + 1e-6f);
            rs_fused[(size_t) (t * HC + c)] = rs[c];
        }
        for (int tid = 0; tid < 256; ++tid) {
            int k = 0;
            for (int d = tid; d < N; d += 256, ++k) {
                for (int c = 0; c < HC; ++c) {
                    const float x = vflat[((size_t) tid * HC + c) * GRW_PER + k] * rs[c] * wn[(size_t) c * N + d];
                    const uint16_t h = bf_host(x);
                    const int64_t xo = t * ldx + (int64_t) c * N;
                    xn16_fused[(size_t) (xo + d)] = cs.f16img ? f16img_host(h) : h;
                    if (cs.use_lo) xn16_lo_fused[(size_t) (xo + d)] = bf_lo_host(x, h);
                }
            }
        }
    }

    auto eq_f = [](const std::vector<float>& a, const std::vector<float>& b) {
        return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
    };
    auto eq_u16 = [](const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
        return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(uint16_t)) == 0;
    };
    char msg[160];
    std::snprintf(msg, sizeof msg, "N=%d HC=%d KU=%d T=%lld ldx=%lld f16=%d lo=%d sd=%d: bo bitwise",
                  N, HC, KU, (long long) T, (long long) ldx, (int) cs.f16img, (int) cs.use_lo, (int) cs.row_sd);
    check(eq_f(bo_ref, bo_fused), msg);
    std::snprintf(msg, sizeof msg, "N=%d HC=%d KU=%d T=%lld ldx=%lld f16=%d lo=%d sd=%d: R bitwise",
                  N, HC, KU, (long long) T, (long long) ldx, (int) cs.f16img, (int) cs.use_lo, (int) cs.row_sd);
    check(eq_f(R_ref, R_fused), msg);
    std::snprintf(msg, sizeof msg, "N=%d HC=%d KU=%d T=%lld ldx=%lld f16=%d lo=%d sd=%d: rs bitwise",
                  N, HC, KU, (long long) T, (long long) ldx, (int) cs.f16img, (int) cs.use_lo, (int) cs.row_sd);
    check(eq_f(rs_ref, rs_fused), msg);
    std::snprintf(msg, sizeof msg, "N=%d HC=%d KU=%d T=%lld ldx=%lld f16=%d lo=%d sd=%d: xn16 bitwise",
                  N, HC, KU, (long long) T, (long long) ldx, (int) cs.f16img, (int) cs.use_lo, (int) cs.row_sd);
    check(eq_u16(xn16_ref, xn16_fused), msg);
    if (cs.use_lo) {
        std::snprintf(msg, sizeof msg, "N=%d HC=%d KU=%d T=%lld ldx=%lld f16=%d lo=%d sd=%d: xn16_lo bitwise",
                      N, HC, KU, (long long) T, (long long) ldx, (int) cs.f16img, (int) cs.use_lo, (int) cs.row_sd);
        check(eq_u16(xn16_lo_ref, xn16_lo_fused), msg);
    }
}

}  // namespace

int main(int argc, char** argv) {
    using strata::prefill::CombineNormFuseInputs;
    using strata::prefill::combine_norm_fuse_eligible;

    // 1. Eligibility truth table: all 2^11 boolean combinations.
    int bad = 0;
    for (unsigned mask = 0; mask < (1u << 11); ++mask) {
        CombineNormFuseInputs x;
        x.enabled = (mask >> 0) & 1u;
        x.half_is_moe = (mask >> 1) & 1u;
        x.peer_now = (mask >> 2) & 1u;
        x.cv_fused = (mask >> 3) & 1u;
        x.loop_mat = (mask >> 4) & 1u;
        x.steered = (mask >> 5) & 1u;
        x.next_exists = (mask >> 6) & 1u;
        x.ple_block = (mask >> 7) & 1u;
        x.debug_nan = (mask >> 8) & 1u;
        x.gr_unfused = (mask >> 9) & 1u;
        x.have_wnn = (mask >> 10) & 1u;
        const bool expect = x.enabled && x.half_is_moe && !x.peer_now && !x.cv_fused && !x.loop_mat &&
                            !x.steered && x.next_exists && !x.ple_block && !x.debug_nan && !x.gr_unfused &&
                            x.have_wnn;
        if (combine_norm_fuse_eligible(x) != expect) ++bad;
    }
    check(bad == 0, "eligibility truth table matches the exact write-path guards");

    CombineNormFuseInputs ok;
    ok.enabled = ok.half_is_moe = ok.next_exists = ok.have_wnn = true;
    check(combine_norm_fuse_eligible(ok), "plain MoE half with next norm is eligible");
    for (int i = 0; i < 7; ++i) {
        CombineNormFuseInputs x = ok;
        switch (i) {
            case 0: x.peer_now = true; break;
            case 1: x.cv_fused = true; break;
            case 2: x.loop_mat = true; break;
            case 3: x.steered = true; break;
            case 4: x.ple_block = true; break;
            case 5: x.debug_nan = true; break;
            case 6: x.gr_unfused = true; break;
        }
        check(!combine_norm_fuse_eligible(x), "each fallback guard disables the fusion");
    }
    {
        CombineNormFuseInputs x = ok;
        x.enabled = false;
        check(!combine_norm_fuse_eligible(x), "compile-time opt-in is required");
        x = ok; x.half_is_moe = false;
        check(!combine_norm_fuse_eligible(x), "only the MoE half is eligible");
        x = ok; x.next_exists = false;
        check(!combine_norm_fuse_eligible(x), "a next half is required");
        x = ok; x.have_wnn = false;
        check(!combine_norm_fuse_eligible(x), "the next norm weight is required");
    }

    // 2. Bitwise host model: two-kernel reference vs fused, q4_lite (N=2048, KU=8) and flash_next (N=2560, KU=10).
    run_case<2048, 4, 8>({3, 2048 * 4, false, false, false}, 754961u);
    run_case<2048, 4, 8>({3, 2048 * 4 + 64, true, true, true}, 754962u);
    run_case<2560, 4, 10>({2, 2560 * 4, false, true, false}, 754963u);
    run_case<2560, 4, 10>({2, 2560 * 4 + 64, true, false, true}, 754964u);
    run_case<2048, 4, 8>({1, 2048 * 4, false, false, true}, 754965u);

    // 3. Source wiring: the fusion is compile-time opt-in, the kernel keeps the exact arithmetic order, and the
    //    default two-kernel path remains present.
    const std::string kernels = read_text(argc > 1 ? argv[1] : "src/prefill/kernels.cu");
    const std::string prefill = read_text(argc > 2 ? argv[2] : "src/prefill/prefill.cpp");
    const std::string khpp = read_text(argc > 3 ? argv[3] : "include/strata/prefill/kernels.hpp");
    const std::string chpp = read_text(argc > 4 ? argv[4] : "include/strata/prefill/combine_norm_fuse.hpp");
    check(!kernels.empty() && !prefill.empty() && !khpp.empty() && !chpp.empty(),
          "must be able to read kernels.cu, prefill.cpp, kernels.hpp and combine_norm_fuse.hpp");
    if (!kernels.empty()) {
        check(kernels.find("#ifdef STRATA_COMBINE_NORM_FUSE") != std::string::npos,
              "kernels.cu guards the fused kernel with STRATA_COMBINE_NORM_FUSE");
        check(kernels.find("moe_combine_norm_rs_kernel") != std::string::npos,
              "kernels.cu defines moe_combine_norm_rs_kernel");
        check(kernels.find("s = fmaf(w[t * KU + j], x, s);") != std::string::npos,
              "fused kernel keeps the expert k-order fmaf");
        check(kernels.find("rs[c] = rsqrtf(block_sum(ss[c], sh) / (float) N + eps);") != std::string::npos,
              "fused kernel keeps gr_write_norm_rs's block_sum and rsqrtf expression");
        check(kernels.find("const float x = v[c][k] * rs[c] * wn[c * N + d];") != std::string::npos,
              "fused kernel keeps the norm multiply order");
        check(kernels.find("xn16[xo + d] = f16img ? bf_to_hf_conv(h) : h;") != std::string::npos,
              "fused kernel keeps the activation image branch");
        check(kernels.find("if (xn16_lo) xn16_lo[xo + d] = bf_lo(x, h);") != std::string::npos,
              "fused kernel keeps the optional BF16 low part");
        check(kernels.find("const float x = row_sd ? Dm[r * N + d] * row_sd[r] : Dm[r * N + d];") != std::string::npos,
              "fused kernel keeps the row_sd multiply before the fmaf");
    }
    if (!prefill.empty()) {
        check(prefill.find("#include \"strata/prefill/combine_norm_fuse.hpp\"") != std::string::npos,
              "prefill.cpp includes combine_norm_fuse.hpp");
        check(prefill.find("combine_norm_fuse_eligible(cni)") != std::string::npos,
              "prefill.cpp gates the fused call on the eligibility helper");
        check(prefill.find("moe_combine_norm_rs(m.Dm") != std::string::npos,
              "prefill.cpp calls moe_combine_norm_rs");
        check(prefill.find("combined_fused") != std::string::npos,
              "prefill.cpp tracks the fused write so the later write block is skipped");
        check(prefill.find("moe_combine(m.Dm") != std::string::npos,
              "prefill.cpp keeps the default moe_combine path");
        check(prefill.find("gr_write_norm_rs(m.R, m.bo") != std::string::npos,
              "prefill.cpp keeps the default gr_write_norm_rs path");
        check(prefill.find("lay.fmt[(size_t) l].tail_off ? m.row_sd : nullptr") != std::string::npos,
              "prefill.cpp passes row_sd under the same MMQ tail condition");
    }
    if (!khpp.empty()) {
        check(khpp.find("#ifdef STRATA_COMBINE_NORM_FUSE") != std::string::npos &&
                  khpp.find("void moe_combine_norm_rs(") != std::string::npos,
              "kernels.hpp declares moe_combine_norm_rs only under the opt-in macro");
    }
    if (!chpp.empty()) {
        check(chpp.find("!x.peer_now && !x.cv_fused && !x.loop_mat && !x.steered") != std::string::npos &&
                  chpp.find("!x.ple_block && !x.debug_nan && !x.gr_unfused && x.have_wnn") != std::string::npos,
              "eligibility header carries every fallback guard");
    }

    std::printf("combine_norm_fuse_test: %d checks, %d failed\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
