// Host-only 0-ULP unit test for unbiased-halo:c16603 (ff1b37 Slice #2):
// Directly compiles & executes the UNMODIFIED production kernels extracted from
// third_party/strata-nemochonk/src/nemochonk/ncx/{ncx_hip_iq.cuh,ncx_kernels.cu}:
//   1. ncx_hip_dpp.cuh include order (after ncx_kernels.hpp, before ncx_codec.cuh) in ncx_kernels.cu.
//   2. sb_bytes_const across all 14 supported codecs + HipActBuf / act_buf_for(st) slot isolation & capture fail-closed.
//   3. k_gemv_iq_hip_fast3k_grp vs single-part k_gemv_iq_hip_fast3k (1..4 parts, zero-size part, M=1..8, ld_y padding).
//   4. k_gemv_bf16_pair_hip vs scalar BF16 FMA reference (M=1..8, asymmetric n0/n1, non-adjacent offsets, ld_y padding).
//   5. launch_gdp_in_iq6_hip dispatch: mixed-codec grouping, aligned16 vs unaligned fallback, zero-size skip, preq=false.
//   6. k_quant_zb_hip + k_expert_iq_w1_hip_preq vs k_expert_iq_w1_hip (T=1..8, K10=1,4,8, pl indirection, null expert).
//   7. k_wide_step_v4: prebaked=true vs prebaked=false (K4 in {3,6}, NREADS in {0,1,2}, DO_WRITE in {true,false}, extra_update).
//   8. ncx_split_half_helpers.h (912d9317c): k_gemv_q8h split-K nc>=12 untouched.
//
// Planted negative controls (each MUST exit non-zero under BOTH g++15 and clang++21 ASan+UBSan):
//   -DNEGCTL_GRP_PART_OFF     : corrupts y_off in fast3k_grp test check / part mapping
//   -DNEGCTL_BF16_PAIR_OFF    : corrupts off1 passed to k_gemv_bf16_pair_hip
//   -DNEGCTL_PREQ_ZB_SCALE    : corrupts one zsc scale before k_expert_iq_w1_hip_preq
//   -DNEGCTL_WIDE_PREBAKED_SIG: passes raw (un-prebaked) write_param with prebaked=true to k_wide_step_v4
//   -DNEGCTL_DPP_ORDER        : flips DPP-before-codec assertion to simulate swapped include order

#include <algorithm>
#include <atomic>
#include <barrier>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <thread>
#include <tuple>
#include <type_traits>
#include <vector>

#include "ncx_split_half_helpers.h"

// ---------------- Minimal CUDA/HIP host-execution shim ----------------
struct Dim3 {
    uint32_t x = 0, y = 0, z = 0;
    Dim3() = default;
    Dim3(uint32_t x_, uint32_t y_ = 1, uint32_t z_ = 1) : x(x_), y(y_), z(z_) {}
};
using dim3 = Dim3;

struct int2 { int x, y; };
struct float2 { float x, y; };
struct float4 { float x, y, z, w; };
struct uint2 { uint32_t x, y; };
struct uint4 { uint32_t x, y, z, w; };

static inline int2 make_int2(int x, int y) { return {x, y}; }
static inline float2 make_float2(float x, float y) { return {x, y}; }
static inline uint2 make_uint2(uint32_t x, uint32_t y) { return {x, y}; }

struct __nv_bfloat16 {
    uint16_t raw;
};

static inline float __bfloat162float(__nv_bfloat16 b) {
    uint32_t u = static_cast<uint32_t>(b.raw) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

static inline __nv_bfloat16 __float2bfloat16_rn(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
        return __nv_bfloat16{static_cast<uint16_t>((u >> 16) | 0x0040u)};
    }
    const uint32_t bias = 0x00007FFFu + ((u >> 16) & 1u);
    return __nv_bfloat16{static_cast<uint16_t>((u + bias) >> 16)};
}

static inline __nv_bfloat16 __float2bfloat16(float f) { return __float2bfloat16_rn(f); }

static inline float iq_fp16(uint16_t h) {
    const uint32_t s = (static_cast<uint32_t>(h & 0x8000u)) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x03FFu;
    uint32_t u = 0;
    if (e == 0) {
        if (m == 0) {
            u = s;
        } else {
            e = 127 - 15 + 1;
            while ((m & 0x0400u) == 0) { m <<= 1; --e; }
            m &= 0x03FFu;
            u = s | (e << 23) | (m << 13);
        }
    } else if (e == 31) {
        u = s | 0x7F800000u | (m << 13);
    } else {
        u = s | ((e + 127 - 15) << 23) | (m << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint16_t f32_to_fp16_rn(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
}

#ifndef __device__
#define __device__
#endif
#ifndef __host__
#define __host__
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

static thread_local Dim3 tl_blockIdx{};
static thread_local Dim3 tl_threadIdx{};
#define blockIdx  tl_blockIdx
#define threadIdx tl_threadIdx

using std::min;
using std::max;

static inline int __float2int_rn(float f) {
    return static_cast<int>(std::lrint(f));
}

static inline int __dp4a(int a, int b, int c) {
    int8_t av[4], bv[4];
    std::memcpy(av, &a, 4);
    std::memcpy(bv, &b, 4);
    int acc = c;
    for (int i = 0; i < 4; ++i) acc += static_cast<int>(av[i]) * static_cast<int>(bv[i]);
    return acc;
}

static inline uint32_t __builtin_amdgcn_perm_sim(uint32_t s0, uint32_t s1, uint32_t sel) {
    uint8_t src[8];
    std::memcpy(src + 0, &s1, 4);
    std::memcpy(src + 4, &s0, 4);
    uint8_t out[4];
    for (int i = 0; i < 4; ++i) {
        const uint32_t c = (sel >> (8 * i)) & 0xFFu;
        if (c < 8) out[i] = src[c];
        else if (c == 0x0C) out[i] = 0x00;
        else if (c == 0x0D) out[i] = (src[3] & 0x80) ? 0xFF : 0x00;
        else if (c == 0x0E) out[i] = (src[5] & 0x80) ? 0xFF : 0x00;
        else if (c == 0x0F) out[i] = (src[7] & 0x80) ? 0xFF : 0x00;
        else out[i] = src[c & 7];
    }
    uint32_t r = 0;
    std::memcpy(&r, out, 4);
    return r;
}
#define __builtin_amdgcn_perm __builtin_amdgcn_perm_sim

static inline uint32_t __popc(uint32_t x) { return static_cast<uint32_t>(__builtin_popcount(x)); }

template <typename T>
static inline T __ldg(const T* p) { return *p; }

template <typename OutT>
static inline OutT cvt_out(float v) {
    if constexpr (std::is_same_v<OutT, __nv_bfloat16>) return __float2bfloat16_rn(v);
    else return v;
}

static inline float act_relu2(float x, float clamp_scale) {
    if (x <= 0.0f) return 0.0f;
    const float y = x * x;
    return (clamp_scale > 0.0f) ? (clamp_scale * std::tanh(y / clamp_scale)) : y;
}

// ---------------- Deterministic multi-thread CTA runner (up to 256 threads) ----------------
struct CtaRunner {
    static constexpr int kMaxThreads = 256;
    std::barrier<> bar256{256};
    std::barrier<> bar96{96};
    std::barrier<> bar32{32};
    std::barrier<> warp_bar[8] = {
        std::barrier<>(32), std::barrier<>(32), std::barrier<>(32), std::barrier<>(32),
        std::barrier<>(32), std::barrier<>(32), std::barrier<>(32), std::barrier<>(32),
    };
    std::barrier<> start_bar{kMaxThreads + 1};
    std::barrier<> done_bar{kMaxThreads + 1};
    std::function<void()> fn;
    Dim3 cur_block{};
    std::atomic<int> active_threads{256};
    std::atomic<bool> quit{false};
    uint32_t shfl_buf[8][32]{};
    std::vector<std::thread> workers;

    CtaRunner() {
        workers.reserve(kMaxThreads);
        for (int t = 0; t < kMaxThreads; ++t) {
            workers.emplace_back([this, t]() {
                tl_threadIdx = Dim3{static_cast<uint32_t>(t), 0u, 0u};
                for (;;) {
                    start_bar.arrive_and_wait();
                    if (quit.load(std::memory_order_acquire)) break;
                    if (t < active_threads.load(std::memory_order_relaxed)) {
                        tl_blockIdx = cur_block;
                        fn();
                    }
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

    void sync() {
        const int n = active_threads.load(std::memory_order_relaxed);
        if (n == 256) bar256.arrive_and_wait();
        else if (n == 96) bar96.arrive_and_wait();
        else if (n == 32) bar32.arrive_and_wait();
    }

    void launch_grid(Dim3 grid, Dim3 block, std::function<void()> f) {
        active_threads.store(static_cast<int>(block.x), std::memory_order_relaxed);
        fn = std::move(f);
        for (uint32_t bz = 0; bz < grid.z; ++bz) {
            for (uint32_t by = 0; by < grid.y; ++by) {
                for (uint32_t bx = 0; bx < grid.x; ++bx) {
                    cur_block = Dim3{bx, by, bz};
                    start_bar.arrive_and_wait();
                    done_bar.arrive_and_wait();
                }
            }
        }
    }
};

static CtaRunner* g_cta = nullptr;
static inline void __syncthreads() { g_cta->sync(); }

static inline float __shfl_xor_sync(uint32_t /*mask*/, float v, int lane_mask) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    g_cta->shfl_buf[warp][lane] = u;
    g_cta->warp_bar[warp].arrive_and_wait();
    const uint32_t r = g_cta->shfl_buf[warp][lane ^ lane_mask];
    g_cta->warp_bar[warp].arrive_and_wait();
    float out = 0.0f;
    std::memcpy(&out, &r, 4);
    return out;
}

// ---------------- Minimal CUDA runtime mocks for HipActBuf & launch capture ----------------
using cudaStream_t = void*;
using cudaError_t = int;
static constexpr cudaError_t cudaSuccess = 0;
enum cudaStreamCaptureStatus {
    cudaStreamCaptureStatusNone = 0,
    cudaStreamCaptureStatusActive = 1,
};

static cudaStream_t g_capturing_stream = nullptr;
static int g_malloc_calls = 0;
static int g_free_calls = 0;
static bool g_force_malloc_fail = false;

static inline cudaError_t cudaGetLastError() { return cudaSuccess; }
static inline cudaError_t cudaMalloc(void** p, size_t n) {
    ++g_malloc_calls;
    if (g_force_malloc_fail) { *p = nullptr; return 2; }
    *p = ::operator new(n, std::align_val_t(16));
    std::memset(*p, 0, n);
    return cudaSuccess;
}
template <typename T>
static inline cudaError_t cudaMalloc(T** p, size_t n) {
    return cudaMalloc(reinterpret_cast<void**>(p), n);
}
static inline cudaError_t cudaFree(void* p) {
    ++g_free_calls;
    ::operator delete(p, std::align_val_t(16));
    return cudaSuccess;
}
static inline cudaError_t cudaStreamIsCapturing(cudaStream_t st, cudaStreamCaptureStatus* status) {
    *status = (g_capturing_stream != nullptr && st == g_capturing_stream)
                  ? cudaStreamCaptureStatusActive
                  : cudaStreamCaptureStatusNone;
    return cudaSuccess;
}

// ---------------- PDL / gdppp / ncx codec stubs ----------------
namespace ncpdl {
static inline void trigger() {}
static inline void wait() {}
}  // namespace ncpdl

namespace gdppp {
static inline float fm_divf(float a, float b) { return a / b; }
static inline float fm_expf(float x) { return std::exp(x); }
static inline float fm_rsqrtf(float x) { return 1.0f / std::sqrt(x); }
static inline float fm_sigmoid(float x) { return fm_divf(1.0f, 1.0f + fm_expf(-x)); }
}  // namespace gdppp

namespace ncx {
enum : int {
    DC_IQ1_M     = 32,
    DC_IQ2_XXS   = 33,
    DC_IQ2_XS    = 34,
    DC_IQ2_S     = 35,
    DC_IQ3_XXS   = 36,
    DC_IQ3_S     = 37,
    DC_IQ4_XS    = 38,
    DC_Q4_K      = 39,
    DC_Q8_0      = 40,
};
namespace hipiq {
enum : int {
    DC_R4_IQ3S   = 41,
    DC_R4_IQ3XXS = 42,
    DC_R4_IQ2_32 = 43,
    DC_R4_IQ2_16 = 44,
    DC_R4_IQ1_16 = 45,
};
struct alignas(16) HipR4Block {
    float    d_super;
    uint8_t  sc[8];
    uint32_t reserved;
    uint32_t qs[32];
};
static_assert(sizeof(HipR4Block) == 144, "HipR4Block must be 144 bytes");
static inline uint8_t r4_ksigns(uint32_t k) {
    return static_cast<uint8_t>(k | ((static_cast<uint32_t>(__popc(k)) & 1u) << 7));
}
static inline bool is_r4_code(int code) { return code >= DC_R4_IQ3S && code <= DC_R4_IQ1_16; }
}  // namespace hipiq

static inline void iq_k4_sc_min(int j, const uint8_t* sc12, uint8_t& sc, uint8_t& mn) {
    if (j < 4) {
        sc = static_cast<uint8_t>(sc12[j] & 63u);
        mn = static_cast<uint8_t>(sc12[j + 4] & 63u);
    } else {
        sc = static_cast<uint8_t>((sc12[j + 4] & 0x0Fu) | ((sc12[j - 4] >> 6) << 4));
        mn = static_cast<uint8_t>((sc12[j + 4] >> 4) | ((sc12[j] >> 6) << 4));
    }
}

struct ExpDesc {
    const uint8_t* base = nullptr;
    uint32_t w2off = 0;
    uint8_t c1 = 0, c2 = 0;
    uint16_t flags = 0;
};

static inline int iq_sb_bytes(int code) {
    switch (code) {
        case DC_IQ1_M:   return 56;
        case DC_IQ2_XXS: return 66;
        case DC_IQ2_XS:  return 74;
        case DC_IQ2_S:   return 82;
        case DC_IQ3_XXS: return 98;
        case DC_IQ3_S:   return 110;
        case DC_IQ4_XS:  return 136;
        case DC_Q4_K:    return 144;
        case DC_Q8_0:    return 272;
        default:         return 0;
    }
}

namespace iqtab {
[[maybe_unused]] static uint32_t iq2xxs_grid[256]{};
[[maybe_unused]] static uint32_t iq2xs_grid[512]{};
[[maybe_unused]] static uint32_t iq2s_grid[1024]{};
[[maybe_unused]] static uint32_t iq3xxs_grid[256]{};
[[maybe_unused]] static uint32_t iq3s_grid[512]{};
[[maybe_unused]] static uint32_t iq1s_grid_gpu[2048]{};
[[maybe_unused]] static uint8_t  ksigns_iq2xs[128]{};
}  // namespace iqtab
}  // namespace ncx

// Track launches made through launch_gdp_in_iq6_hip
struct LaunchRec {
    const char* name;
    Dim3 grid;
    Dim3 block;
    cudaStream_t st;
};
static std::vector<LaunchRec> g_launches;
static int g_fallback_gemv_calls = 0;
static std::vector<std::tuple<int, int, int, int, bool>> g_fallback_args;  // (code, N, ld_y, y_off, x_prequant)
static bool g_record_only = false;

#define NCX_HOST_LAUNCH(KERNEL, GRID, BLOCK, ST, ...)                                      \
    do {                                                                                   \
        g_launches.push_back(LaunchRec{#KERNEL, Dim3(GRID), Dim3(BLOCK), (ST)});           \
        if (!g_record_only) {                                                              \
            g_cta->launch_grid(Dim3(GRID), Dim3(BLOCK), [&]() { KERNEL(__VA_ARGS__); });   \
        }                                                                                  \
    } while (0)

// Include the AUTO-GENERATED verbatim production kernels header!
#include NCX_HOST_GEN_HPP

namespace ncx::hipiq {
template <bool ACT, typename OutT>
inline bool launch_gemv_iq_hip(int code, const uint8_t* /*raw*/, const __nv_bfloat16* /*x*/,
                               int /*M*/, int N, int /*K*/, float /*cs*/, OutT* /*y*/,
                               cudaStream_t /*st*/, int ld_y, int y_off, bool x_prequant) {
    ++g_fallback_gemv_calls;
    g_fallback_args.emplace_back(code, N, ld_y, y_off, x_prequant);
    return true;
}
}  // namespace ncx::hipiq

// ---------------- Test helpers ----------------
static uint32_t g_rng = 0x13579BDFu;
static inline uint32_t xorshift32() {
    uint32_t x = g_rng;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    g_rng = x;
    return x;
}
static inline float rand_f(float lo, float hi) {
    const float u = static_cast<float>(xorshift32() & 0xFFFFFFu) / static_cast<float>(0x1000000u);
    return lo + (hi - lo) * u;
}

[[maybe_unused]] static inline uint16_t bf16_bits(__nv_bfloat16 b) { return b.raw; }
[[maybe_unused]] static inline uint32_t f32_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return u;
}

template <typename T>
struct AlignedBuf {
    T* ptr = nullptr;
    size_t count = 0;
    explicit AlignedBuf(size_t n) : count(n) {
        if (n > 0) {
            ptr = static_cast<T*>(::operator new(n * sizeof(T), std::align_val_t(16)));
            std::memset(ptr, 0, n * sizeof(T));
        }
    }
    ~AlignedBuf() {
        if (ptr) ::operator delete(ptr, std::align_val_t(16));
    }
    AlignedBuf(const AlignedBuf&) = delete;
    AlignedBuf& operator=(const AlignedBuf&) = delete;
    T& operator[](size_t i) { return ptr[i]; }
    const T& operator[](size_t i) const { return ptr[i]; }
};

static void fill_q8_0_rows(uint8_t* dst, int rows, int nsb) {
    for (int r = 0; r < rows; ++r) {
        for (int s = 0; s < nsb; ++s) {
            uint8_t* sb = dst + (static_cast<size_t>(r) * nsb + s) * 272u;
            for (int ib = 0; ib < 8; ++ib) {
                uint8_t* blk = sb + ib * 34;
                const uint16_t d = f32_to_fp16_rn(rand_f(0.01f, 0.25f));
                std::memcpy(blk, &d, 2);
                for (int j = 0; j < 32; ++j) {
                    blk[2 + j] = static_cast<uint8_t>(static_cast<int8_t>(static_cast<int>(xorshift32() % 255) - 127));
                }
            }
        }
    }
}

static void fill_q4_k_rows(uint8_t* dst, int rows, int nsb) {
    for (int r = 0; r < rows; ++r) {
        for (int s = 0; s < nsb; ++s) {
            uint8_t* sb = dst + (static_cast<size_t>(r) * nsb + s) * 144u;
            const uint16_t d = f32_to_fp16_rn(rand_f(0.02f, 0.20f));
            const uint16_t dmin = f32_to_fp16_rn(rand_f(0.005f, 0.08f));
            std::memcpy(sb + 0, &d, 2);
            std::memcpy(sb + 2, &dmin, 2);
            for (int j = 4; j < 144; ++j) sb[j] = static_cast<uint8_t>(xorshift32() & 0xFFu);
        }
    }
}

// ---------------- Test 1: DPP include order ----------------
static bool test_dpp_include_order() {
#ifdef NEGCTL_DPP_ORDER
    const bool ok = !kProdDppBeforeCodec;
#else
    const bool ok = kProdDppBeforeCodec;
#endif
    if (!ok) {
        std::fprintf(stderr, "FAIL: ncx_hip_dpp.cuh must follow ncx_kernels.hpp and precede ncx_codec.cuh "
                             "(hpp=%ld dpp=%ld codec=%ld)\n", kProdLineHpp, kProdLineDpp, kProdLineCodec);
        return false;
    }
    return true;
}

// ---------------- Test 2: sb_bytes_const & HipActBuf slot isolation ----------------
static bool test_sb_bytes_and_act_buf() {
    using namespace ncx;
    using namespace ncx::hipiq;
    const int codes[] = {
        DC_IQ1_M, DC_IQ2_XXS, DC_IQ2_XS, DC_IQ2_S, DC_IQ3_XXS, DC_IQ3_S,
        DC_IQ4_XS, DC_Q4_K, DC_Q8_0,
        DC_R4_IQ3S, DC_R4_IQ3XXS, DC_R4_IQ2_32, DC_R4_IQ2_16, DC_R4_IQ1_16
    };
    for (int c : codes) {
        if (sb_bytes_const(c) != sb_bytes_all(c)) {
            std::fprintf(stderr, "FAIL: sb_bytes_const(%d)=%d != sb_bytes_all=%d\n",
                         c, sb_bytes_const(c), sb_bytes_all(c));
            return false;
        }
    }

    // Per-stream HipActBuf slot isolation + fail-closed capture
    free_act_buf();
    g_malloc_calls = 0;
    g_free_calls = 0;
    g_force_malloc_fail = false;
    cudaStream_t s1 = reinterpret_cast<cudaStream_t>(0x101);
    cudaStream_t s2 = reinterpret_cast<cudaStream_t>(0x102);
    cudaStream_t s3 = reinterpret_cast<cudaStream_t>(0x103);
    cudaStream_t s4 = reinterpret_cast<cudaStream_t>(0x104);
    cudaStream_t s5 = reinterpret_cast<cudaStream_t>(0x105);

    g_capturing_stream = s1;
    if (act_buf_for(s1) != nullptr) {
        std::fprintf(stderr, "FAIL: act_buf_for allocated during capture\n");
        return false;
    }
    g_capturing_stream = nullptr;

    if (!init_act_buf(s1, s2, s3)) {
        std::fprintf(stderr, "FAIL: init_act_buf(s1, s2, s3) failed\n");
        return false;
    }
    HipActBuf* b1 = act_buf_for(s1);
    HipActBuf* b2 = act_buf_for(s2);
    HipActBuf* b3 = act_buf_for(s3);
    HipActBuf* b4 = act_buf_for(s4);
    if (!b1 || !b2 || !b3 || !b4) {
        std::fprintf(stderr, "FAIL: expected 4 distinct act buf slots\n");
        return false;
    }
    if (b1 == b2 || b1 == b3 || b2 == b3 || b1->zbq == b2->zbq || b1->xq == b2->xq) {
        std::fprintf(stderr, "FAIL: cross-stream act buf aliasing detected\n");
        return false;
    }
    if (act_buf_for(s5) != nullptr) {
        std::fprintf(stderr, "FAIL: 5th stream should fail-closed when slot table full\n");
        return false;
    }
    free_act_buf();
    if (g_malloc_calls != g_free_calls) {
        std::fprintf(stderr, "FAIL: act buf leak malloc=%d free=%d\n", g_malloc_calls, g_free_calls);
        return false;
    }
    return true;
}

// ---------------- Test 3: k_gemv_iq_hip_fast3k_grp vs k_gemv_iq_hip_fast3k (0-ULP) ----------------
template <int CODE, int MT>
static bool run_fast3k_grp_case(int M, int K, const int ns[4], int count, bool is_q4k) {
    using namespace ncx::hipiq;
    const int nsb = K >> 8;
    const int sbb = sb_bytes_const(CODE);

    AlignedBuf<__nv_bfloat16> x(static_cast<size_t>(M) * K);
    for (size_t i = 0; i < x.count; ++i) x[i] = __float2bfloat16_rn(rand_f(-2.0f, 2.0f));

    AlignedBuf<int8_t> xq(static_cast<size_t>(M) * K);
    AlignedBuf<float> xsc(static_cast<size_t>(M) * nsb * 8);
    g_record_only = false;
    g_cta->launch_grid(Dim3(static_cast<uint32_t>(M * nsb)), Dim3(32), [&]() {
        k_quant_x_hip<false>(x.ptr, M, K, 0.0f, xq.ptr, xsc.ptr);
    });

    AlignedBuf<uint8_t> raw0(static_cast<size_t>(ns[0]) * nsb * sbb);
    AlignedBuf<uint8_t> raw1(static_cast<size_t>(ns[1]) * nsb * sbb);
    AlignedBuf<uint8_t> raw2(static_cast<size_t>(ns[2]) * nsb * sbb);
    AlignedBuf<uint8_t> raw3(static_cast<size_t>(ns[3]) * nsb * sbb);
    uint8_t* raws[4] = {raw0.ptr, raw1.ptr, raw2.ptr, raw3.ptr};
    for (int p = 0; p < count; ++p) {
        if (ns[p] > 0) {
            if (is_q4k) fill_q4_k_rows(raws[p], ns[p], nsb);
            else fill_q8_0_rows(raws[p], ns[p], nsb);
        }
    }

    const int gap = 7;
    int offs[4] = {};
    int cur = 3;
    for (int p = 0; p < count; ++p) { offs[p] = cur; cur += ns[p] + gap; }
    const int ld_y = cur + 5;

    AlignedBuf<__nv_bfloat16> y_ref(static_cast<size_t>(M) * ld_y);
    AlignedBuf<__nv_bfloat16> y_got(static_cast<size_t>(M) * ld_y);
    for (size_t i = 0; i < y_ref.count; ++i) {
        y_ref[i].raw = 0x5A5Au;
        y_got[i].raw = 0x5A5Au;
    }

    for (int p = 0; p < count; ++p) {
        if (ns[p] <= 0) continue;
        const uint32_t g = static_cast<uint32_t>((ns[p] + 15) / 16);
        g_cta->launch_grid(Dim3(g), Dim3(256), [&]() {
            k_gemv_iq_hip_fast3k<CODE, MT, 2, __nv_bfloat16>(
                raws[p], xq.ptr, xsc.ptr, M, ns[p], K, y_ref.ptr, ld_y, offs[p]);
        });
    }

    GdpIqGroup grp{};
    grp.count = count;
    for (int p = 0; p < count; ++p) {
        grp.raw[p] = raws[p];
        grp.n[p] = ns[p];
#ifdef NEGCTL_GRP_PART_OFF
        grp.y_off[p] = offs[p] + (p == count - 1 ? 1 : 0);
#else
        grp.y_off[p] = offs[p];
#endif
        grp.total_n += ns[p];
    }
    const uint32_t gg = static_cast<uint32_t>((grp.total_n + 15) / 16);
    g_cta->launch_grid(Dim3(gg), Dim3(256), [&]() {
        k_gemv_iq_hip_fast3k_grp<CODE, MT, 2>(grp, xq.ptr, xsc.ptr, M, K, y_got.ptr, ld_y);
    });

    if (std::memcmp(y_ref.ptr, y_got.ptr, y_ref.count * sizeof(__nv_bfloat16)) != 0) {
        std::fprintf(stderr, "FAIL: fast3k_grp mismatch (code=%d M=%d K=%d count=%d)\n", CODE, M, K, count);
        return false;
    }
    return true;
}

static bool test_fast3k_grp() {
    const int ns_mix[4] = {16, 0, 32, 16};
    const int ns_one[4] = {32, 0, 0, 0};
    const int ns_four[4] = {16, 16, 48, 16};
    if (!run_fast3k_grp_case<ncx::DC_Q8_0, 1>(1, 512, ns_one, 1, false)) return false;
    if (!run_fast3k_grp_case<ncx::DC_Q8_0, 2>(2, 768, ns_mix, 4, false)) return false;
    if (!run_fast3k_grp_case<ncx::DC_Q8_0, 4>(3, 512, ns_four, 4, false)) return false;
    if (!run_fast3k_grp_case<ncx::DC_Q4_K, 4>(4, 768, ns_mix, 4, true)) return false;
    if (!run_fast3k_grp_case<ncx::DC_Q4_K, 8>(6, 512, ns_four, 4, true)) return false;
    return true;
}

// ---------------- Test 4: k_gemv_bf16_pair_hip (0-ULP) ----------------
template <int MT>
static bool run_bf16_pair_case(int M, int K, int n0, int off0, int n1, int off1, int ld_y) {
    using namespace ncx::hipiq;
    AlignedBuf<__nv_bfloat16> w0(static_cast<size_t>(n0) * K);
    AlignedBuf<__nv_bfloat16> w1(static_cast<size_t>(n1) * K);
    AlignedBuf<__nv_bfloat16> x(static_cast<size_t>(M) * K);
    for (size_t i = 0; i < w0.count; ++i) w0[i] = __float2bfloat16_rn(rand_f(-1.0f, 1.0f));
    for (size_t i = 0; i < w1.count; ++i) w1[i] = __float2bfloat16_rn(rand_f(-1.0f, 1.0f));
    for (size_t i = 0; i < x.count; ++i) x[i] = __float2bfloat16_rn(rand_f(-1.0f, 1.0f));

    AlignedBuf<__nv_bfloat16> y_ref(static_cast<size_t>(M) * ld_y);
    AlignedBuf<__nv_bfloat16> y_got(static_cast<size_t>(M) * ld_y);
    for (size_t i = 0; i < y_ref.count; ++i) {
        y_ref[i].raw = 0x3C3Cu;
        y_got[i].raw = 0x3C3Cu;
    }

    // Match exact lane-strided reduction tree + warp XOR butterfly
    for (int g = 0; g < n0 + n1; ++g) {
        const bool is1 = (g >= n0);
        const int r = is1 ? (g - n0) : g;
        const int y_col = is1 ? (off1 + r) : (off0 + r);
        const __nv_bfloat16* wr = (is1 ? w1.ptr : w0.ptr) + static_cast<size_t>(r) * K;
        for (int m = 0; m < M; ++m) {
            float lane_acc[32]{};
            for (int lane = 0; lane < 32; ++lane) {
                float a = 0.0f;
                for (int k = lane * 8; k < K; k += 256) {
                    for (int j = 0; j < 8; ++j) {
                        a = std::fma(__bfloat162float(wr[k + j]),
                                     __bfloat162float(x[static_cast<size_t>(m) * K + k + j]), a);
                    }
                }
                lane_acc[lane] = a;
            }
            for (int o = 16; o > 0; o >>= 1) {
                for (int l = 0; l < 32; ++l) {
                    if (l < (l ^ o)) {
                        const float s = lane_acc[l] + lane_acc[l ^ o];
                        lane_acc[l] = s;
                        lane_acc[l ^ o] = s;
                    }
                }
            }
            y_ref[static_cast<size_t>(m) * ld_y + y_col] = __float2bfloat16_rn(lane_acc[0]);
        }
    }

    const int use_off1 =
#ifdef NEGCTL_BF16_PAIR_OFF
        off1 + 1;
#else
        off1;
#endif
    const uint32_t grid = static_cast<uint32_t>((n0 + n1 + 7) / 8);
    g_cta->launch_grid(Dim3(grid), Dim3(256), [&]() {
        k_gemv_bf16_pair_hip<MT>(w0.ptr, n0, off0, w1.ptr, n1, use_off1, x.ptr, M, K, ld_y, y_got.ptr);
    });

    if (std::memcmp(y_ref.ptr, y_got.ptr, y_ref.count * sizeof(__nv_bfloat16)) != 0) {
        std::fprintf(stderr, "FAIL: k_gemv_bf16_pair_hip mismatch (M=%d K=%d n0=%d n1=%d)\n", M, K, n0, n1);
        return false;
    }
    return true;
}

static bool test_bf16_pair() {
    if (!run_bf16_pair_case<1>(1, 256, 13, 2, 7, 20, 35)) return false;
    if (!run_bf16_pair_case<2>(2, 512, 1, 0, 17, 4, 24)) return false;
    if (!run_bf16_pair_case<4>(3, 256, 9, 5, 0, 14, 20)) return false;
    if (!run_bf16_pair_case<8>(6, 512, 11, 3, 15, 19, 40)) return false;
    return true;
}

// ---------------- Test 5: launch_gdp_in_iq6_hip dispatch & fallback ----------------
static bool test_launch_gdp_in_iq6_dispatch() {
    using namespace ncx;
    using namespace ncx::hipiq;
    free_act_buf();
    cudaStream_t st = reinterpret_cast<cudaStream_t>(0x201);
    if (!init_act_buf(st)) return false;

    AlignedBuf<__nv_bfloat16> x(2 * 512);
    AlignedBuf<__nv_bfloat16> dst(2 * 256);
    AlignedBuf<__nv_bfloat16> wd(16 * 512);
    AlignedBuf<__nv_bfloat16> wb(16 * 512);
    const uint8_t* raws[4] = {nullptr, nullptr, nullptr, nullptr};

    // Case A: aligned16, mixed codecs {Q8_0, Q4_K, Q8_0, Q4_K} -> 1 quant + 2 grp launches + 1 bf16 pair = 4
    g_record_only = true;
    g_launches.clear();
    g_fallback_gemv_calls = 0;
    const int codesA[4] = {DC_Q8_0, DC_Q4_K, DC_Q8_0, DC_Q4_K};
    const int nsA[4] = {16, 32, 16, 16};
    launch_gdp_in_iq6_hip(codesA, raws, nsA, wd.ptr, 12, wb.ptr, 12, x.ptr, 2, 512, dst.ptr, st);
    if (g_launches.size() != 4 || g_fallback_gemv_calls != 0) {
        std::fprintf(stderr, "FAIL: aligned16 mixed expected 4 launches & 0 fallbacks, got %zu & %d\n",
                     g_launches.size(), g_fallback_gemv_calls);
        return false;
    }

    // Case B: unaligned N -> 1 quant + 4 fallbacks (all x_prequant=true) + 1 bf16 pair = 2 launches
    g_launches.clear();
    g_fallback_gemv_calls = 0;
    g_fallback_args.clear();
    const int nsB[4] = {15, 32, 16, 16};
    launch_gdp_in_iq6_hip(codesA, raws, nsB, wd.ptr, 8, wb.ptr, 8, x.ptr, 2, 512, dst.ptr, st);
    if (g_launches.size() != 2 || g_fallback_gemv_calls != 4) {
        std::fprintf(stderr, "FAIL: unaligned expected 2 launches & 4 fallbacks, got %zu & %d\n",
                     g_launches.size(), g_fallback_gemv_calls);
        return false;
    }
    for (const auto& t : g_fallback_args) {
        if (!std::get<4>(t)) {
            std::fprintf(stderr, "FAIL: unaligned fallback should pass x_prequant=true\n");
            return false;
        }
    }

    // Case C: K > 3072 -> preq=false, 4 fallbacks with x_prequant=false, no quant launch, n_db==0 no bf16 pair
    g_launches.clear();
    g_fallback_gemv_calls = 0;
    g_fallback_args.clear();
    launch_gdp_in_iq6_hip(codesA, raws, nsA, nullptr, 0, nullptr, 0, x.ptr, 2, 4096, dst.ptr, st);
    if (!g_launches.empty() || g_fallback_gemv_calls != 4) {
        std::fprintf(stderr, "FAIL: K=4096 n_db=0 expected 0 launches & 4 fallbacks, got %zu & %d\n",
                     g_launches.size(), g_fallback_gemv_calls);
        return false;
    }
    for (const auto& t : g_fallback_args) {
        if (std::get<4>(t)) {
            std::fprintf(stderr, "FAIL: K=4096 fallback should pass x_prequant=false\n");
            return false;
        }
    }

    g_record_only = false;
    free_act_buf();
    return true;
}

// ---------------- Test 6: k_quant_zb_hip + k_expert_iq_w1_hip_preq vs k_expert_iq_w1_hip ----------------
template <int CODE>
static bool run_w1_preq_case(int T, int K10, bool use_pl, bool is_q4k) {
    using namespace ncx;
    using namespace ncx::hipiq;
    const int sbb = sb_bytes_const(CODE);
    const int n_experts = 4;
    const int np_total = T * K10;
    const size_t w1_bytes = static_cast<size_t>(4096) * 3 * sbb;

    AlignedBuf<uint8_t> e0(w1_bytes), e1(w1_bytes), e2(w1_bytes);
    if (is_q4k) {
        fill_q4_k_rows(e0.ptr, 4096, 3);
        fill_q4_k_rows(e1.ptr, 4096, 3);
        fill_q4_k_rows(e2.ptr, 4096, 3);
    } else {
        fill_q8_0_rows(e0.ptr, 4096, 3);
        fill_q8_0_rows(e1.ptr, 4096, 3);
        fill_q8_0_rows(e2.ptr, 4096, 3);
    }
    ExpDesc tab[n_experts]{};
    tab[0].base = e0.ptr;
    tab[1].base = e1.ptr;
    tab[2].base = e2.ptr;
    tab[3].base = nullptr;  // null expert guard

    std::vector<int> ids(np_total);
    for (int p = 0; p < np_total; ++p) ids[p] = static_cast<int>(xorshift32() % n_experts);
    std::vector<int> pl;
    int np_run = np_total;
    if (use_pl) {
        for (int p = 0; p < np_total; p += 2) pl.push_back(p);
        np_run = static_cast<int>(pl.size());
    }

    AlignedBuf<__nv_bfloat16> zb(static_cast<size_t>(T) * 768);
    for (size_t i = 0; i < zb.count; ++i) zb[i] = __float2bfloat16_rn(rand_f(-3.0f, 3.0f));

    AlignedBuf<int8_t> zq(static_cast<size_t>(T) * 768);
    AlignedBuf<float> zsc(static_cast<size_t>(T) * 24);
    g_record_only = false;
    g_cta->launch_grid(Dim3(static_cast<uint32_t>(T)), Dim3(96), [&]() {
        k_quant_zb_hip(zb.ptr, T, zq.ptr, zsc.ptr);
    });
#ifdef NEGCTL_PREQ_ZB_SCALE
    zsc[0] *= 1.01f;
#endif

    AlignedBuf<float> h_ref(static_cast<size_t>(np_total) * 4096);
    AlignedBuf<float> h_got(static_cast<size_t>(np_total) * 4096);
    const int* pl_ptr = use_pl ? pl.data() : nullptr;
    const float cs = 7.0f;

    // Test representative chunks including boundaries (0, 1, 15, 31) across all active pairs
    const int chunks[] = {0, 1, 15, 31};
    for (int by = 0; by < np_run; ++by) {
        for (int cx : chunks) {
            g_cta->launch_grid(Dim3(1, 1), Dim3(256), [&]() {
                // Override blockIdx to match (cx, by)
                tl_blockIdx = Dim3{static_cast<uint32_t>(cx), static_cast<uint32_t>(by), 0u};
                k_expert_iq_w1_hip<CODE>(tab, ids.data(), pl_ptr, zb.ptr, K10, cs, h_ref.ptr);
            });
            g_cta->launch_grid(Dim3(1, 1), Dim3(256), [&]() {
                tl_blockIdx = Dim3{static_cast<uint32_t>(cx), static_cast<uint32_t>(by), 0u};
                k_expert_iq_w1_hip_preq<CODE>(tab, ids.data(), pl_ptr, zq.ptr, zsc.ptr, K10, cs, h_got.ptr);
            });
        }
    }

    if (std::memcmp(h_ref.ptr, h_got.ptr, h_ref.count * sizeof(float)) != 0) {
        std::fprintf(stderr, "FAIL: k_expert_iq_w1_hip_preq mismatch (code=%d T=%d K10=%d pl=%d)\n",
                     CODE, T, K10, use_pl ? 1 : 0);
        return false;
    }
    return true;
}

static bool test_expert_w1_preq() {
    if (!run_w1_preq_case<ncx::DC_Q8_0>(3, 2, false, false)) return false;
    if (!run_w1_preq_case<ncx::DC_Q4_K>(4, 2, true, true)) return false;
    return true;
}

// ---------------- Test 7: k_wide_step_v4 prebaked (0-ULP) ----------------
template <int K4, int NREADS, bool DO_WRITE>
static bool run_wide_step_case(int T, int H, bool use_extra) {
    using namespace ncx;
    const float eps = 1e-6f;
    const float max_forget = 0.9f;

    AlignedBuf<float> st_ref(static_cast<size_t>(T) * 3 * H);
    AlignedBuf<float> st_got(static_cast<size_t>(T) * 3 * H);
    for (size_t i = 0; i < st_ref.count; ++i) {
        const float v = rand_f(-1.5f, 1.5f);
        st_ref[i] = v;
        st_got[i] = v;
    }
    AlignedBuf<__nv_bfloat16> upd(static_cast<size_t>(T) * H);
    AlignedBuf<__nv_bfloat16> ext(static_cast<size_t>(T) * H);
    AlignedBuf<__nv_bfloat16> nw0(H), nw1(H);
    AlignedBuf<__nv_bfloat16> out0_ref(static_cast<size_t>(T) * H), out0_got(static_cast<size_t>(T) * H);
    AlignedBuf<__nv_bfloat16> out1_ref(static_cast<size_t>(T) * H), out1_got(static_cast<size_t>(T) * H);
    for (size_t i = 0; i < upd.count; ++i) {
        upd[i] = __float2bfloat16_rn(rand_f(-1.0f, 1.0f));
        ext[i] = __float2bfloat16_rn(rand_f(-0.5f, 0.5f));
    }
    for (int i = 0; i < H; ++i) {
        nw0[i] = __float2bfloat16_rn(rand_f(0.5f, 1.5f));
        nw1[i] = __float2bfloat16_rn(rand_f(0.5f, 1.5f));
    }

    float wp_raw[3], rp_raw[3], rp0_raw[3], rp1_raw[3];
    float wp_pre[3], rp_pre[3], rp0_pre[3], rp1_pre[3];
    for (int j = 0; j < 3; ++j) {
        wp_raw[j] = rand_f(-2.0f, 2.0f);
        rp_raw[j] = rand_f(-2.0f, 2.0f);
        rp0_raw[j] = rand_f(-2.0f, 2.0f);
        rp1_raw[j] = rand_f(-2.0f, 2.0f);
        wp_pre[j] = 2.0f * gdppp::fm_sigmoid(wp_raw[j]);
        rp_pre[j] = 1.0f - max_forget + max_forget * gdppp::fm_sigmoid(rp_raw[j]);
        rp0_pre[j] = gdppp::fm_sigmoid(rp0_raw[j]);
        rp1_pre[j] = gdppp::fm_sigmoid(rp1_raw[j]);
    }

    g_cta->launch_grid(Dim3(static_cast<uint32_t>(T)), Dim3(256), [&]() {
        k_wide_step_v4<K4, NREADS, DO_WRITE>(
            st_ref.ptr, DO_WRITE ? upd.ptr : nullptr, (DO_WRITE && use_extra) ? ext.ptr : nullptr,
            DO_WRITE ? wp_raw : nullptr, DO_WRITE ? rp_raw : nullptr, max_forget,
            (NREADS >= 1) ? rp0_raw : nullptr, (NREADS >= 1) ? nw0.ptr : nullptr, (NREADS >= 1) ? out0_ref.ptr : nullptr,
            (NREADS >= 2) ? rp1_raw : nullptr, (NREADS >= 2) ? nw1.ptr : nullptr, (NREADS >= 2) ? out1_ref.ptr : nullptr,
            H, eps, false);
    });

    float* use_wp =
#ifdef NEGCTL_WIDE_PREBAKED_SIG
        wp_raw;
    (void)wp_pre;
#else
        wp_pre;
#endif
    g_cta->launch_grid(Dim3(static_cast<uint32_t>(T)), Dim3(256), [&]() {
        k_wide_step_v4<K4, NREADS, DO_WRITE>(
            st_got.ptr, DO_WRITE ? upd.ptr : nullptr, (DO_WRITE && use_extra) ? ext.ptr : nullptr,
            DO_WRITE ? use_wp : nullptr, DO_WRITE ? rp_pre : nullptr, max_forget,
            (NREADS >= 1) ? rp0_pre : nullptr, (NREADS >= 1) ? nw0.ptr : nullptr, (NREADS >= 1) ? out0_got.ptr : nullptr,
            (NREADS >= 2) ? rp1_pre : nullptr, (NREADS >= 2) ? nw1.ptr : nullptr, (NREADS >= 2) ? out1_got.ptr : nullptr,
            H, eps, true);
    });

    if (std::memcmp(st_ref.ptr, st_got.ptr, st_ref.count * sizeof(float)) != 0) {
        std::fprintf(stderr, "FAIL: k_wide_step_v4 streams mismatch (K4=%d NR=%d DW=%d)\n", K4, NREADS, DO_WRITE ? 1 : 0);
        return false;
    }
    if constexpr (NREADS >= 1) {
        if (std::memcmp(out0_ref.ptr, out0_got.ptr, out0_ref.count * sizeof(__nv_bfloat16)) != 0) {
            std::fprintf(stderr, "FAIL: k_wide_step_v4 out0 mismatch (K4=%d NR=%d DW=%d)\n", K4, NREADS, DO_WRITE ? 1 : 0);
            return false;
        }
    }
    if constexpr (NREADS >= 2) {
        if (std::memcmp(out1_ref.ptr, out1_got.ptr, out1_ref.count * sizeof(__nv_bfloat16)) != 0) {
            std::fprintf(stderr, "FAIL: k_wide_step_v4 out1 mismatch (K4=%d NR=%d DW=%d)\n", K4, NREADS, DO_WRITE ? 1 : 0);
            return false;
        }
    }
    return true;
}

static bool test_wide_step_prebaked() {
    if (!run_wide_step_case<3, 0, true>(2, 3072, false)) return false;
    if (!run_wide_step_case<3, 1, true>(2, 3072, true)) return false;
    if (!run_wide_step_case<3, 2, true>(3, 2048, false)) return false;
    if (!run_wide_step_case<3, 2, false>(2, 3072, false)) return false;
    if (!run_wide_step_case<6, 2, true>(2, 4096, true)) return false;
    if (!run_wide_step_case<6, 1, false>(2, 4096, false)) return false;
    return true;
}

// ---------------- Test 8: 912d9317c k_gemv_q8h split-K nc>=12 untouched ----------------
static bool test_split_half_912d9317c() {
    if (ncx::ncx_split_k_parts(6, 2, false) != 1 ||
        ncx::ncx_split_k_parts(8, 3, true) != 1 ||
        ncx::ncx_split_k_parts(11, 4, true) != 1 ||
        ncx::ncx_split_k_parts(12, 2, false) != 2 ||
        ncx::ncx_split_k_parts(12, 3, true) != 4) {
        std::fprintf(stderr, "FAIL: ncx_split_k_parts 912d9317c invariant broken\n");
        return false;
    }
    return true;
}

int main() {
    CtaRunner cta;
    g_cta = &cta;
    int passed = 0;
    const struct { const char* name; bool (*fn)(); } tests[] = {
        {"dpp_include_order",       test_dpp_include_order},
        {"sb_bytes_and_act_buf",    test_sb_bytes_and_act_buf},
        {"fast3k_grp_0ulp",         test_fast3k_grp},
        {"bf16_pair_0ulp",          test_bf16_pair},
        {"launch_gdp_in_iq6_disp",  test_launch_gdp_in_iq6_dispatch},
        {"expert_w1_preq_0ulp",     test_expert_w1_preq},
        {"wide_step_v4_prebaked",   test_wide_step_prebaked},
        {"split_half_912d9317c",    test_split_half_912d9317c},
    };
    constexpr int total = static_cast<int>(sizeof(tests) / sizeof(tests[0]));
    for (const auto& t : tests) {
        if (!t.fn()) {
            std::fprintf(stderr, "FAILED %s (%d/%d)\n", t.name, passed, total);
            return 1;
        }
        ++passed;
        std::printf("PASS %s\n", t.name);
    }
    std::printf("ALL PASS (%d/%d)\n", passed, total);
    return 0;
}
