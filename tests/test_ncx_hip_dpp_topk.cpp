// Host-only 0-ULP unit test for unbiased-halo:c5ffdb (Niko1221/Strata@0f97bb8b3):
//   1. ncx_hip_dpp.cuh: compile-time arch/flag guards (incl. RDNA3.5 gfx1151) and exact 32-lane
//      bit-identical XOR exchange for k in {1, 2, 4, 8, 16}, plus fallback paths (non-4B, width!=32,
//      non-pow2, runtime k).
//   2. ncx_topk_par.cuh: launch-guard boundaries (tkp_launch_ok, overflow-safe) and direct 256-thread
//      CTA execution of all 5 production kernels (k_tkp_hist, k_tkp_find, k_tkp_count, k_tkp_scan,
//      k_tkp_emit) covering the full 11+11+10-bit radix path, ascending index order, lowest-index
//      tie-breaking across chunk boundaries, signed zero, inf, subnormals, and odd strides.
//
// Planted negative controls (each must fail / exit non-zero):
//   -DNEGCTL_DPP_SWAP_LANE    : corrupts permlane16 lane map (k=8 -> lane^4 instead of lane^8).
//   -DNEGCTL_TOPK_SKIP_PASS2  : omits 3rd (10-bit) radix pass (k_tkp_hist<2>/find<2>).
//   -DNEGCTL_TOPK_BAD_ORD     : omits negative-float bit inversion in ord_u32.
//   -DNEGCTL_TOPK_TIE_HIGH    : compares production output against highest-index tie-break oracle.
//   -DTEST_DPP_EXPECT_ACTIVE=1 with -DNCX_HIP_DPP=0 or unsupported arch (e.g. -D__gfx90a__=1).

#include <algorithm>
#include <atomic>
#include <barrier>
#include <bit>
#include <cassert>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <numeric>
#include <thread>
#include <vector>

// ---------------- Minimal CUDA/HIP host-execution shim ----------------
struct Dim3 {
    uint32_t x = 0, y = 0, z = 0;
};

#ifndef __device__
#define __device__
#endif
#ifndef __global__
#define __global__
#endif
#ifndef __forceinline__
#define __forceinline__ inline
#endif
#ifndef __launch_bounds__
#define __launch_bounds__(...)
#endif
#ifndef __restrict__
#define __restrict__ __restrict
#endif
#ifndef __shared__
#define __shared__ static
#endif

static thread_local Dim3 tl_blockIdx{};
static thread_local Dim3 tl_threadIdx{};
#define blockIdx  tl_blockIdx
#define threadIdx tl_threadIdx

// Deterministic 256-thread CTA executor for unmodified straight-line __global__ kernels.
struct CtaRunner {
    static constexpr int kThreads = 256;
    std::barrier<> bar{kThreads};
    std::barrier<> start_bar{kThreads + 1};
    std::barrier<> done_bar{kThreads + 1};
    std::function<void()> fn;
    Dim3 cur_block{};
    std::atomic<bool> quit{false};
    std::vector<std::thread> workers;

    CtaRunner() {
        workers.reserve(kThreads);
        for (int t = 0; t < kThreads; ++t) {
            workers.emplace_back([this, t]() {
                tl_threadIdx = Dim3{static_cast<uint32_t>(t), 0u, 0u};
                for (;;) {
                    start_bar.arrive_and_wait();
                    if (quit.load(std::memory_order_acquire)) break;
                    tl_blockIdx = cur_block;
                    fn();
                    done_bar.arrive_and_wait();
                }
            });
        }
    }

    ~CtaRunner() {
        quit.store(true, std::memory_order_release);
        start_bar.arrive_and_wait();
        for (auto& w : workers) w.join();
    }

    template <typename Fn>
    void launch_grid(Dim3 grid, Fn&& f) {
        fn = std::forward<Fn>(f);
        for (uint32_t by = 0; by < grid.y; ++by) {
            for (uint32_t bx = 0; bx < grid.x; ++bx) {
                cur_block = Dim3{bx, by, 0u};
                start_bar.arrive_and_wait();
                done_bar.arrive_and_wait();
            }
        }
    }
};

static CtaRunner* g_cta = nullptr;
static uint32_t g_warp_buf[8][32];

static inline void __syncthreads() {
    g_cta->bar.arrive_and_wait();
}

static inline uint32_t atomicAdd(uint32_t* addr, uint32_t val) {
    return std::atomic_ref<uint32_t>(*addr).fetch_add(val, std::memory_order_relaxed);
}

static inline uint32_t __float_as_uint(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

template <typename T>
static inline T __ldg(const T* p) {
    return *p;
}

static inline int __popc(uint32_t x) {
    return std::popcount(x);
}

static inline int __ffs(int x) {
    return x == 0 ? 0 : (std::countr_zero(static_cast<uint32_t>(x)) + 1);
}

static inline uint32_t __shfl_up_sim(uint32_t v, int delta) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    g_warp_buf[warp][lane] = v;
    __syncthreads();
    const uint32_t out = (lane >= delta) ? g_warp_buf[warp][lane - delta] : v;
    __syncthreads();
    return out;
}

#define __shfl_up(v, d, w) __shfl_up_sim((v), (d))
#define __shfl_up_sync(m, v, d) __shfl_up_sim((v), (d))

using std::min;

// ---------------- ncx_hip_dpp.cuh hardware intrinsic mocks ----------------
static int g_dpp_calls = 0;
static int g_fallback_calls = 0;
static int g_sim_lane = 0;
static uint32_t g_wave_vals[32]{};

namespace strata::hip_compat {
template <typename T>
__device__ __forceinline__ T shfl_xor_sync(uint32_t /*mask*/, T /*value*/, int k, int /*width*/ = 32) {
    ++g_fallback_calls;
    T out{};
    const uint32_t r = g_wave_vals[g_sim_lane ^ k];
    if constexpr (sizeof(T) == 4) {
        std::memcpy(&out, &r, 4);
    } else {
        out = static_cast<T>(r);
    }
    return out;
}
}  // namespace strata::hip_compat

#define __shfl_xor_sync(...) (::strata::hip_compat::shfl_xor_sync(__VA_ARGS__))

[[maybe_unused]] static inline uint32_t __builtin_amdgcn_permlanex16(
    uint32_t /*old*/, uint32_t /*src*/, uint32_t sel_lo, uint32_t sel_hi, bool /*fi*/, bool /*bc*/) {
    ++g_dpp_calls;
    const int l = g_sim_lane;
    const int half_src = (l < 16) ? 16 : 0;
    const int idx = l & 15;
    const uint32_t sel = (idx < 8) ? (sel_lo >> (4 * idx)) : (sel_hi >> (4 * (idx - 8)));
    return g_wave_vals[half_src + static_cast<int>(sel & 0xfu)];
}

[[maybe_unused]] static inline uint32_t __builtin_amdgcn_permlane16(
    uint32_t /*old*/, uint32_t /*src*/, uint32_t sel_lo, uint32_t sel_hi, bool /*fi*/, bool /*bc*/) {
    ++g_dpp_calls;
#ifdef NEGCTL_DPP_SWAP_LANE
    (void)sel_lo;
    (void)sel_hi;
    return g_wave_vals[g_sim_lane ^ 4];
#else
    const int l = g_sim_lane;
    const int half_src = (l < 16) ? 0 : 16;
    const int idx = l & 15;
    const uint32_t sel = (idx < 8) ? (sel_lo >> (4 * idx)) : (sel_hi >> (4 * (idx - 8)));
    return g_wave_vals[half_src + static_cast<int>(sel & 0xfu)];
#endif
}

[[maybe_unused]] static inline uint32_t __builtin_amdgcn_mov_dpp8(uint32_t /*src*/, uint32_t sel) {
    ++g_dpp_calls;
    const int l = g_sim_lane;
    const int grp = l & ~7;
    const int idx = l & 7;
    const int src_in_grp = static_cast<int>((sel >> (3 * idx)) & 0x7u);
    return g_wave_vals[grp + src_in_grp];
}

// Include production ncx_hip_dpp.cuh
#include "ncx_hip_dpp.cuh"

static bool test_dpp_guard_and_exchanges() {
    // Check compile-time guard activation matches expectation.
#ifndef TEST_DPP_EXPECT_ACTIVE
#define TEST_DPP_EXPECT_ACTIVE 1
#endif

#if defined(NCX_HIP_DPP) && NCX_HIP_DPP && defined(STRATA_USE_HIP) && defined(__HIP_DEVICE_COMPILE__) && ( \
    defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || \
    defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || \
    defined(__gfx1200__) || defined(__gfx1201__))
    constexpr bool actually_active = true;
#else
    constexpr bool actually_active = false;
#endif
    if (actually_active != (TEST_DPP_EXPECT_ACTIVE != 0)) {
        std::fprintf(stderr, "FAIL: ncx_hip_dpp guard mismatch (actual=%d expected=%d)\n",
                     actually_active ? 1 : 0, TEST_DPP_EXPECT_ACTIVE);
        return false;
    }

    // Build 32 distinct bit patterns including -0.0f, +0.0f, inf, subnormals, NaN payload.
    uint32_t patterns[32];
    for (int l = 0; l < 32; ++l) {
        patterns[l] = 0xA5000000u ^ (static_cast<uint32_t>(l) * 0x01010101u);
    }
    patterns[0] = 0x00000000u;  // +0.0f
    patterns[1] = 0x80000000u;  // -0.0f
    patterns[2] = 0x7f800000u;  // +inf
    patterns[3] = 0xff800000u;  // -inf
    patterns[4] = 0x00000001u;  // smallest +subnormal
    patterns[5] = 0x80000001u;  // smallest -subnormal
    patterns[6] = 0x7fc01234u;  // quiet NaN payload
    for (int l = 0; l < 32; ++l) g_wave_vals[l] = patterns[l];

    auto check_k = [&](auto k_tag, int k_val) -> bool {
        g_dpp_calls = 0;
        g_fallback_calls = 0;
        for (int l = 0; l < 32; ++l) {
            g_sim_lane = l;
            const uint32_t got_u = __shfl_xor_sync(0xffffffffu, patterns[l], k_tag());
            if (got_u != patterns[l ^ k_val]) {
                std::fprintf(stderr, "FAIL: dpp u32 k=%d lane=%d got=0x%08x want=0x%08x\n",
                             k_val, l, got_u, patterns[l ^ k_val]);
                return false;
            }
            float f_in = 0.0f;
            std::memcpy(&f_in, &patterns[l], 4);
            const float got_f = __shfl_xor_sync(0xffffffffu, f_in, k_tag());
            uint32_t got_fb = 0;
            std::memcpy(&got_fb, &got_f, 4);
            if (got_fb != patterns[l ^ k_val]) {
                std::fprintf(stderr, "FAIL: dpp f32 k=%d lane=%d got=0x%08x want=0x%08x\n",
                             k_val, l, got_fb, patterns[l ^ k_val]);
                return false;
            }
        }
        if constexpr (TEST_DPP_EXPECT_ACTIVE != 0) {
            if (g_dpp_calls != 64 || g_fallback_calls != 0) {
                std::fprintf(stderr, "FAIL: dpp k=%d expected 64 dpp / 0 fallback, got %d / %d\n",
                             k_val, g_dpp_calls, g_fallback_calls);
                return false;
            }
        } else {
            if (g_dpp_calls != 0 || g_fallback_calls != 64) {
                std::fprintf(stderr, "FAIL: inactive dpp k=%d expected 0 dpp / 64 fallback, got %d / %d\n",
                             k_val, g_dpp_calls, g_fallback_calls);
                return false;
            }
        }
        return true;
    };

    if (!check_k([]() constexpr { return 1; }, 1)) return false;
    if (!check_k([]() constexpr { return 2; }, 2)) return false;
    if (!check_k([]() constexpr { return 4; }, 4)) return false;
    if (!check_k([]() constexpr { return 8; }, 8)) return false;
    if (!check_k([]() constexpr { return 16; }, 16)) return false;

    // Fallback checks: sizeof != 4, width != 32, non-pow2 k, runtime k.
    {
        g_dpp_calls = 0;
        g_fallback_calls = 0;
        g_sim_lane = 5;
        const uint64_t r64 = __shfl_xor_sync(0xffffffffu, static_cast<uint64_t>(patterns[5]), 8);
        if (r64 != static_cast<uint64_t>(patterns[5 ^ 8]) || g_dpp_calls != 0 || g_fallback_calls != 1) {
            std::fprintf(stderr, "FAIL: dpp 64-bit fallback\n");
            return false;
        }
        g_dpp_calls = 0;
        g_fallback_calls = 0;
        const uint32_t rw = __shfl_xor_sync(0xffffffffu, patterns[5], 8, 16);
        if (rw != patterns[5 ^ 8] || g_dpp_calls != 0 || g_fallback_calls != 1) {
            std::fprintf(stderr, "FAIL: dpp width=16 fallback\n");
            return false;
        }
        g_dpp_calls = 0;
        g_fallback_calls = 0;
        const uint32_t r3 = __shfl_xor_sync(0xffffffffu, patterns[5], 3);
        if (r3 != patterns[5 ^ 3] || g_dpp_calls != 0 || g_fallback_calls != 1) {
            std::fprintf(stderr, "FAIL: dpp k=3 fallback\n");
            return false;
        }
        g_dpp_calls = 0;
        g_fallback_calls = 0;
        volatile int vk = 8;
        const uint32_t rv = __shfl_xor_sync(0xffffffffu, patterns[5], static_cast<int>(vk));
        if (rv != patterns[5 ^ 8] || g_dpp_calls != 0 || g_fallback_calls != 1) {
            std::fprintf(stderr, "FAIL: dpp runtime k fallback\n");
            return false;
        }
    }
    return true;
}

// ---------------- Production ncx_dsa_prefill helpers + ncx_topk_par.cuh ----------------
namespace ncx {
namespace dsapp {

__device__ __forceinline__ uint32_t ord_u32(float f) {
    const uint32_t u = __float_as_uint(f);
#ifdef NEGCTL_TOPK_BAD_ORD
    return u ^ 0x80000000u;
#else
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
#endif
}

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunknown-pragmas"
#endif
__device__ __forceinline__ uint32_t warp_inc_scan(uint32_t v, int lane) {
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t n = __shfl_up(v, off, 32);
        if (lane >= off) v += n;
    }
    return v;
}

template <int N_BINS>
__device__ __forceinline__ void find_bin_desc(const uint32_t* s_hist, uint32_t* s_grp, int tid, uint32_t rem_in,
                                              uint32_t& bin_out, uint32_t& rem_out, uint32_t& cnt_out) {
    constexpr int BPT = N_BINS / 256;
    const int b_hi = (N_BINS - 1) - tid * BPT;
    uint32_t gsum = 0;
    #pragma unroll
    for (int k = 0; k < BPT; ++k) gsum += s_hist[b_hi - k];
    s_grp[tid] = gsum;
    __syncthreads();
    if (tid == 0) {
        uint32_t rem = rem_in;
        uint32_t chosen = 0;
        for (int g = 0; g < 256; ++g) {
            const uint32_t gs = s_grp[g];
            if (gs >= rem) {
                const int bh = (N_BINS - 1) - g * BPT;
                for (int k = 0; k < BPT; ++k) {
                    const uint32_t c = s_hist[bh - k];
                    if (c >= rem) { chosen = static_cast<uint32_t>(bh - k); break; }
                    rem -= c;
                }
                break;
            }
            rem -= gs;
        }
        bin_out = chosen;
        rem_out = rem;
        cnt_out = s_hist[chosen];
    }
    __syncthreads();
}

}  // namespace dsapp
}  // namespace ncx

#include "ncx_topk_par.cuh"
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif

static uint32_t ref_ord_u32(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

static std::vector<int32_t> ref_topk_row(const float* row, int kv_len, int topk) {
    std::vector<int32_t> idx(static_cast<size_t>(kv_len));
    std::iota(idx.begin(), idx.end(), 0);
    std::sort(idx.begin(), idx.end(), [&](int32_t a, int32_t b) {
        const uint32_t ka = ref_ord_u32(row[a]);
        const uint32_t kb = ref_ord_u32(row[b]);
        if (ka != kb) return ka > kb;
#ifdef NEGCTL_TOPK_TIE_HIGH
        return a > b;
#else
        return a < b;
#endif
    });
    idx.resize(static_cast<size_t>(topk));
    std::sort(idx.begin(), idx.end());
    return idx;
}

static bool test_topk_launch_guard() {
    using namespace ncx::dsapp;
    const int min_pos = 4 * TKP_CHUNK;
    const size_t min_words_1 = static_cast<size_t>(TKP_ROW_WORDS);
    const size_t min_words_8 = static_cast<size_t>(8) * TKP_ROW_WORDS;

    if (tkp_launch_ok(min_pos, 0, 128, min_words_1)) return false;
    if (tkp_launch_ok(min_pos, 9, 128, min_words_8 * 2)) return false;
    if (tkp_launch_ok(min_pos, 1, 0, min_words_1)) return false;
    if (tkp_launch_ok(min_pos, 1, -1, min_words_1)) return false;
    if (tkp_launch_ok(min_pos - 1, 1, 128, min_words_1)) return false;
    if (tkp_launch_ok(min_pos, 1, min_pos + 1, min_words_1)) return false;
    if (tkp_launch_ok(min_pos, 1, 128, min_words_1 - 1)) return false;
    if (tkp_launch_ok(min_pos, 8, 128, min_words_8 - 1)) return false;
    if (tkp_launch_ok(TKP_MAX_CHUNKS * TKP_CHUNK, 1, 128, min_words_1)) return false;
    if (tkp_launch_ok(INT_MAX, 8, 128, min_words_8)) return false;
    if (tkp_launch_ok(INT_MIN, 1, 128, min_words_1)) return false;

    if (!tkp_launch_ok(min_pos, 1, 128, min_words_1)) return false;
    if (!tkp_launch_ok(min_pos, 8, 128, min_words_8)) return false;
    if (!tkp_launch_ok(TKP_MAX_CHUNKS * TKP_CHUNK - 1, 1, 128, min_words_1)) return false;
    if (!tkp_launch_ok(TKP_MAX_CHUNKS * TKP_CHUNK - 8, 8, 128, min_words_8)) return false;
    return true;
}

static bool run_topk_par_case(const char* name, const std::vector<float>& scores,
                              int stride, int pos_start, int T, int topk) {
    using namespace ncx::dsapp;
    const int chunks = (pos_start + T + TKP_CHUNK - 1) / TKP_CHUNK;
    std::vector<uint32_t> scratch(static_cast<size_t>(T) * TKP_ROW_WORDS, 0u);
    std::vector<int32_t> out(static_cast<size_t>(T) * topk, -999);

    const Dim3 grid{static_cast<uint32_t>(chunks), static_cast<uint32_t>(T), 1u};
    const Dim3 tgrid{static_cast<uint32_t>(T), 1u, 1u};

    g_cta->launch_grid(grid, [&]() { k_tkp_hist<0>(scores.data(), stride, pos_start, scratch.data()); });
    g_cta->launch_grid(tgrid, [&]() { k_tkp_find<0>(scratch.data(), topk); });
    g_cta->launch_grid(grid, [&]() { k_tkp_hist<1>(scores.data(), stride, pos_start, scratch.data()); });
    g_cta->launch_grid(tgrid, [&]() { k_tkp_find<1>(scratch.data(), topk); });
#ifndef NEGCTL_TOPK_SKIP_PASS2
    g_cta->launch_grid(grid, [&]() { k_tkp_hist<2>(scores.data(), stride, pos_start, scratch.data()); });
    g_cta->launch_grid(tgrid, [&]() { k_tkp_find<2>(scratch.data(), topk); });
#endif
    g_cta->launch_grid(grid, [&]() { k_tkp_count(scores.data(), stride, pos_start, scratch.data()); });
    g_cta->launch_grid(tgrid, [&]() { k_tkp_scan(scratch.data(), chunks); });
    g_cta->launch_grid(grid, [&]() { k_tkp_emit(scores.data(), stride, out.data(), pos_start, topk, scratch.data()); });

    for (int t = 0; t < T; ++t) {
        const int kv_len = pos_start + t + 1;
        const auto ref = ref_topk_row(scores.data() + static_cast<size_t>(t) * stride, kv_len, topk);
        const int32_t* got = out.data() + static_cast<size_t>(t) * topk;
        for (int i = 0; i < topk; ++i) {
            if (got[i] != ref[static_cast<size_t>(i)]) {
                std::fprintf(stderr, "FAIL: topk_par case=%s row=%d pos=%d got=%d want=%d\n",
                             name, t, i, got[i], ref[static_cast<size_t>(i)]);
                return false;
            }
        }
    }
    return true;
}

static uint32_t lcg(uint32_t& s) {
    s = s * 1664525u + 1013904223u;
    return s;
}

static bool test_topk_par_exact() {
    using namespace ncx::dsapp;
    uint32_t seed = 0xc5ffdb01u;

    // Case 1: Multi-chunk mixed positive/negative floats with odd unaligned stride, T=3.
    {
        const int pos_start = 4 * TKP_CHUNK;
        const int T = 3;
        const int stride = pos_start + T + 7;
        std::vector<float> s(static_cast<size_t>(T) * stride, 0.0f);
        for (int t = 0; t < T; ++t) {
            for (int j = 0; j < pos_start + t + 1; ++j) {
                const int32_t r = static_cast<int32_t>(lcg(seed) >> 8) - (1 << 23);
                s[static_cast<size_t>(t) * stride + j] = static_cast<float>(r) / 65536.0f;
            }
        }
        if (!run_topk_par_case("multi_chunk_random", s, stride, pos_start, T, 257)) return false;
    }

    // Case 2: All-equal ties across 5 chunks (lowest-index tie-breaking must pick 0..topk-1).
    {
        const int pos_start = 4 * TKP_CHUNK + 37;
        const int T = 2;
        const int stride = pos_start + T;
        std::vector<float> s(static_cast<size_t>(T) * stride, -3.25f);
        if (!run_topk_par_case("all_equal_neg_ties", s, stride, pos_start, T, 133)) return false;
    }

    // Case 3: Low-10-bit precision discrimination (same upper 22 bits!) + tie-breaking across chunks.
    {
        const int pos_start = 4 * TKP_CHUNK;
        const int T = 1;
        const int kv_len = pos_start + 1;
        const uint32_t base_bits = 0x3F800000u;  // 1.0f
        std::vector<float> s(static_cast<size_t>(kv_len), 0.0f);
        for (int j = 0; j < kv_len; ++j) {
            const uint32_t lo = static_cast<uint32_t>(j % 1024);
            const uint32_t bits = base_bits | lo;
            std::memcpy(&s[static_cast<size_t>(j)], &bits, 4);
        }
        if (!run_topk_par_case("low10bit_radix_pass2", s, kv_len, pos_start, T, 64)) return false;
    }

    // Case 4: Special IEEE-754 values: -inf, -subnormal, -0.0, +0.0, +subnormal, +inf, negatives.
    {
        const int pos_start = 4 * TKP_CHUNK;
        const int T = 1;
        const int kv_len = pos_start + 1;
        std::vector<float> s(static_cast<size_t>(kv_len), -0.0f);
        const float inf = std::numeric_limits<float>::infinity();
        const float sub = std::numeric_limits<float>::denorm_min();
        s[3] = -inf;
        s[17] = -sub;
        s[4095] = 0.0f;       // +0.0 > -0.0 under ord_u32
        s[4096] = 0.0f;
        s[8191] = sub;
        s[12288] = 1.0f;
        s[kv_len - 1] = inf;
        s[500] = -100.0f;
        s[9000] = -0.5f;
        if (!run_topk_par_case("special_ieee754", s, kv_len, pos_start, T, 12)) return false;
    }

    // Case 5: Negative-only ordering stress (verifies sign inversion in ord_u32).
    {
        const int pos_start = 4 * TKP_CHUNK;
        const int T = 1;
        const int kv_len = pos_start + 1;
        std::vector<float> s(static_cast<size_t>(kv_len), -1000.0f);
        s[100] = -1.0f;
        s[5000] = -2.0f;
        s[9000] = -0.25f;
        s[13000] = -10.0f;
        s[16384] = -0.125f;
        if (!run_topk_par_case("neg_only_order", s, kv_len, pos_start, T, 4)) return false;
    }

    // Case 6: Exact topk == 1 with winner at very last index in 1-elem tail chunk.
    {
        const int pos_start = 4 * TKP_CHUNK;
        const int T = 1;
        const int kv_len = pos_start + 1;
        std::vector<float> s(static_cast<size_t>(kv_len), -1.0f);
        s[kv_len - 1] = 42.0f;
        if (!run_topk_par_case("tail_single_winner", s, kv_len, pos_start, T, 1)) return false;
    }

    return true;
}

int main() {
    if (!test_dpp_guard_and_exchanges()) return 1;
    if (!test_topk_launch_guard()) {
        std::fprintf(stderr, "FAIL: tkp_launch_ok guard test\n");
        return 1;
    }
    CtaRunner runner;
    g_cta = &runner;
    const bool ok = test_topk_par_exact();
    g_cta = nullptr;
    if (!ok) return 1;
    std::printf("PASS: test_ncx_hip_dpp_topk (dpp_active=%d, guard=OK, topk_par=6/6 0-ULP exact)\n",
                TEST_DPP_EXPECT_ACTIVE);
    return 0;
}
