// src/kernels/exl3_wave32.cu - gfx1151 Wave32 EXL3 decode/verify kernel (card 54aa90, workstream c).
//
// Isolated from the vendored EXL3 kernels: new file, new namespace strata::kernels::exl3_w32. The design and the
// node2 PREREG gates live in docs/EXL3_WAVE32_KERNEL.md; the portable lane mapping and trellis extraction live in
// include/strata/kernels/exl3_wave32.hpp and are exercised on the host by tests/kernels/exl3_wave32_parity.cpp.
//
// Geometry (gfx1151, Wave32, 256 workitems = 8 waves per block, target <= 64 VGPR/lane, zero spills):
//   * one 32-lane wave owns one 16x16 EXL3 tile (256 weights, 8 weights per lane);
//   * one block owns 128 outputs = 8 tiles = one Hadamard-128 band; blockIdx.x selects the band;
//   * each lane holds two FP16x2 accumulators per activation (columns g and g+8 of its tile); the four lanes with
//     the same g = lane >> 2 sum their input-row quartets with a xor1/xor2 reduction;
//   * T=1 is the single-token decode GEMV, T=2..4 is the verify window (one weight decode serves all T tokens);
//   * input rotation xhat = H(x * suh) is computed FP32 then converted FP16 with a v_mov_b32 settling move
//     (gfx1151's F32->F16 tie-rounding workaround from src/ik2/ik2_kernels.cu), or supplied pre-rotated (hook e).
#include "strata/kernels/exl3_wave32.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <vector>

#include "strata/kernels/wave32_xor.hpp"

namespace strata::kernels::exl3_w32 {
namespace {

constexpr int kThreads = kWarpsPerBlock * kWaveLanes;
constexpr int kStageWordsPerWarp = 64;   // max tile: k2=16 -> 4*16 = 64 uint32 words
constexpr int kTileWordsMax = 64;

struct BlockSmem {
    // Double-buffered [2][T][128] rotated FP16 activations (2 KB): a chunk writes the opposite buffer while
    // sibling warps may still read the current one, so only one __syncthreads per chunk is needed.
    __half xhat[2][kMaxVerifyT * kChunkInputs];
    uint32_t stage[kWarpsPerBlock * kStageWordsPerWarp];   // per-wave tile staging for K != 4 (2 KB)
    // Per-lane FP32 chunk accumulators (columns g, g+8 per token, 8 KB). Kept in LDS because the T=4 register
    // array alone costs 8 VGPR per lane; only touched once per 128-input chunk, so the LDS traffic is negligible
    // and the GEMV kernels stay under the 64-VGPR budget with zero spills.
    float facc[kWarpsPerBlock][kMaxVerifyT][2][kWaveLanes];
};

// Split-K partial-sum workspace. One buffer per (device, stream): launches on one stream run in order, so a
// stream reuses its buffer with no sync, and two streams (or two devices) never share one. The cache is guarded by
// a mutex so concurrent host threads cannot clobber a slot; no caller-visible API change. Growth allocates a new
// buffer and retires the old one instead of synchronizing the device (a growth sync would block unrelated streams
// and is illegal during graph capture); doubling keeps a slot's retired buffers smaller than its live one. Failed
// growth is not cached (caller sees the diagnostic and returns false). All live and retired buffers are freed by
// an atexit handler (bounded leak fix). Pre-warm the workspace size before capturing a stream into a graph: a
// cudaMalloc cannot run inside capture, while a warm slot never allocates.
constexpr int kMaxDevices = 64;

struct SplitWorkspaceCache {
    struct Slot {
        int device;
        cudaStream_t stream;
        float* ptr;
        size_t floats;
    };
    struct Retired {
        int device;
        float* ptr;
    };
    std::mutex mu;
    std::vector<Slot> slots;
    std::vector<Retired> retired;
    bool atexit_registered = false;
};

SplitWorkspaceCache& split_workspace_cache() {
    static SplitWorkspaceCache cache;
    return cache;
}

void free_split_workspace_at_exit() {
    SplitWorkspaceCache& cache = split_workspace_cache();
    std::lock_guard<std::mutex> lock(cache.mu);
    int current = -1;
    auto release = [&](int device, float* ptr) {
        if (ptr == nullptr) return;
        if (device != current) {
            if (cudaSetDevice(device) != cudaSuccess) {
                (void) cudaGetLastError();
                return;
            }
            current = device;
        }
        (void) cudaFree(ptr);
        (void) cudaGetLastError();
    };
    for (auto& s : cache.slots) {
        release(s.device, s.ptr);
        s.ptr = nullptr;
        s.floats = 0;
    }
    for (const auto& r : cache.retired) release(r.device, r.ptr);
    cache.retired.clear();
    cache.slots.clear();
}

float* split_partial_workspace(int device, cudaStream_t stream, size_t floats) {
    if (device < 0 || device >= kMaxDevices || floats == 0 || floats > SIZE_MAX / sizeof(float)) return nullptr;
    SplitWorkspaceCache& cache = split_workspace_cache();
    std::lock_guard<std::mutex> lock(cache.mu);
    if (!cache.atexit_registered) {
        cache.atexit_registered = true;
        std::atexit(free_split_workspace_at_exit);
    }
    SplitWorkspaceCache::Slot* slot = nullptr;
    for (auto& s : cache.slots) {
        if (s.device == device && s.stream == stream) {
            slot = &s;
            break;
        }
    }
    if (slot == nullptr) {
        cache.slots.push_back(SplitWorkspaceCache::Slot{device, stream, nullptr, 0});
        slot = &cache.slots.back();
    }
    if (slot->ptr != nullptr && floats <= slot->floats) return slot->ptr;
    size_t want = slot->floats > 0 ? slot->floats * 2 : floats;
    if (want < floats) want = floats;
    void* p = nullptr;
    if (cudaMalloc(&p, want * sizeof(float)) != cudaSuccess) {
        (void) cudaGetLastError();
        want = floats;
        if (cudaMalloc(&p, want * sizeof(float)) != cudaSuccess) {
            (void) cudaGetLastError();
            return nullptr;
        }
    }
    if (slot->ptr != nullptr) cache.retired.push_back(SplitWorkspaceCache::Retired{device, slot->ptr});
    slot->ptr = static_cast<float*>(p);
    slot->floats = want;
    return slot->ptr;
}

__device__ __forceinline__ uint32_t h2u(__half2 h) {
    uint32_t u = 0;
    __builtin_memcpy(&u, &h, sizeof(u));
    return u;
}

__device__ __forceinline__ __half2 u2h(uint32_t u) {
    __half2 h;
    __builtin_memcpy(&h, &u, sizeof(u));
    return h;
}

// gfx1151: a bare F32->F16 conversion can read an unrounded add result and drop an exact tie away from even.
// A register move before the conversion restores RN-even (measured on the card in src/ik2/ik2_kernels.cu).
__device__ __forceinline__ float settle_f32(float v) {
#if defined(__HIPCC__) && defined(__gfx1151__)
    float r;
    asm volatile("v_mov_b32 %0, %1" : "=v"(r) : "v"(v));
    return r;
#else
    return v;
#endif
}

// mul1_bytesum on gfx1151: v_dot4_u32_u8 computes the exact sum of the 4 unsigned bytes of (state*kMul1Mult)
// against 0x01010101 in one instruction (same integer result as the portable header definition); the CB==1/0
// paths and the host/portable model keep the scalar implementation.
__device__ __forceinline__ uint32_t mul1_bytesum_dev(uint32_t state) {
#if defined(__HIPCC__) && defined(__gfx1151__)
    uint32_t r;
    asm("v_dot4_u32_u8 %0, %1, 0x01010101, 0" : "=v"(r) : "v"(state * kMul1Mult));
    return r;
#else
    return mul1_bytesum(state);
#endif
}

template <int CB>
__device__ __forceinline__ __half2 decode2h_dev(uint32_t s0, uint32_t s1) {
    if constexpr (CB == 2) {
        // CB==2 bit-preserving pack: each byte-sum is in [0, 1020] (< 0x400), so the two 16-bit
        // codebook indices (0x6400 + sum) fit in the low/high halves with no carry between them. One
        // 32-bit `sum0 | (sum1 << 16)` plus 0x64006400 is bit-identical to packing two 16-bit adds
        // and lets the compiler emit one add per pair instead of two adds + masks.
        const uint32_t lo = mul1_bytesum_dev(s0);
        const uint32_t hi = mul1_bytesum_dev(s1);
        const uint32_t packed = (lo | (hi << 16)) + 0x64006400u;
        return __hfma2(u2h(packed), __half2half2(__ushort_as_half(0x1eee)),
                       __half2half2(__ushort_as_half(0xc931)));
    } else {
        uint32_t x0 = CB == 1 ? s0 * 0xCBAC1FEDu : s0 * 89226354u + 64248484u;
        uint32_t x1 = CB == 1 ? s1 * 0xCBAC1FEDu : s1 * 89226354u + 64248484u;
        x0 = (x0 & 0x8fff8fffu) ^ 0x3b603b60u;
        x1 = (x1 & 0x8fff8fffu) ^ 0x3b603b60u;
        const __half2 lo = __halves2half2(__ushort_as_half((unsigned short) (x0 & 0xffffu)),
                                          __ushort_as_half((unsigned short) (x1 & 0xffffu)));
        const __half2 hi = __halves2half2(__ushort_as_half((unsigned short) (x0 >> 16)),
                                          __ushort_as_half((unsigned short) (x1 >> 16)));
        return __hadd2(lo, hi);
    }
}

template <int CB>
__device__ __forceinline__ void decode_states_dev(const uint32_t (&s)[8], uint32_t (&f)[4]) {
#pragma unroll
    for (int i = 0; i < 4; ++i)
        f[i] = h2u(decode2h_dev<CB>(s[2 * i] & 0xffffu, s[2 * i + 1] & 0xffffu));
}

// K >= 5: decode one state pair/quad at a time and fence between chunks. The fence pins the decoded f words
// and orders the next LDS state loads, preventing the scheduler from interleaving all 8 CB decode/mul1-bytesum
// chains at once (that schedule used up to 85 VGPR); arithmetic order and bits are unchanged. K=1..4 stay on
// the compact lane_states_full path.
template <int K, int CB>
__device__ __forceinline__ void frag8_dev(const uint32_t* w, int lane, uint32_t (&f)[4]) {
    if constexpr (K < 5) {
        uint32_t s[8];
        lane_states_full<K>(w, lane, s);
        decode_states_dev<CB>(s, f);
    } else {
        const int p = lane * 8;
        auto fence = [&](int n) {
#if defined(__HIPCC__)
            if (n == 1) asm volatile("" : "+v"(f[0]) :: "memory");
            if (n == 2) asm volatile("" : "+v"(f[0]), "+v"(f[1]) :: "memory");
            if (n == 3) asm volatile("" : "+v"(f[0]), "+v"(f[1]), "+v"(f[2]) :: "memory");
            if (n == 4) asm volatile("" : "+v"(f[0]), "+v"(f[1]), "+v"(f[2]), "+v"(f[3]) :: "memory");
#endif
        };
        if constexpr (K == 7) {
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                uint32_t s2[2];
                states_group<7, 2>(w, p + 2 * g, s2);
                f[g] = h2u(decode2h_dev<CB>(s2[0] & 0xffffu, s2[1] & 0xffffu));
                fence(g + 1);
            }
        } else {   // K == 5, 6, 8
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                uint32_t s4[4];
                states_group<K, 4>(w, p + 4 * h, s4);
                f[2 * h] = h2u(decode2h_dev<CB>(s4[0] & 0xffffu, s4[1] & 0xffffu));
                f[2 * h + 1] = h2u(decode2h_dev<CB>(s4[2] & 0xffffu, s4[3] & 0xffffu));
                fence(2 * h + 2);
            }
        }
    }
}

// Decode one slice's 16x16 tile for this wave. K=4 keeps its single word per lane in registers and gets the
// previous lane's word through a wave shuffle (no LDS round-trip); other K stage the tile in the wave's LDS
// slot (at most 64 words = 256 B) and use the shared portable extraction.
template <int K, int CB>
__device__ __forceinline__ void slice_frag_dev(const uint32_t* tile, uint32_t* stage, int lane, uint32_t (&f)[4]) {
    constexpr int W = 8 * K;
    if constexpr (K == 4) {
        const uint32_t w0 = __ldg(tile + lane);
        const uint32_t wp = __shfl_sync(0xffffffffu, w0, (lane + 31) & 31);
        uint32_t s[8];
        states4_local(wp, w0, s);
        decode_states_dev<CB>(s, f);
    } else {
        constexpr int R = (W + 31) / 32;
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int i = lane + 32 * r;
            if (W % 32 == 0 || i < W) stage[i] = __ldg(tile + i);
        }
        __syncwarp();
        frag8_dev<K, CB>(stage, lane, f);
        __syncwarp();
    }
}

// The 128-point Sylvester Hadamard over sqrt(128) on 4 values per lane, in the same butterfly order as the
// existing exl3.cu had128 (uses wave32 DPP exchanges on gfx11 through wave32_xor.hpp, shuffle fallback elsewhere).
__device__ __forceinline__ void had128_dev(float (&v)[4], int lane) {
    const float s0 = v[0] + v[1], d0 = v[0] - v[1], s1 = v[2] + v[3], d1 = v[2] - v[3];
    v[0] = s0 + s1;
    v[1] = d0 + d1;
    v[2] = s0 - s1;
    v[3] = d0 - d1;
#pragma unroll
    for (int m = 1; m < 32; m <<= 1) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float o = strata::kernels::w32::xor_float(v[i], m);
            v[i] = (lane & m) ? o - v[i] : v[i] + o;
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] *= kHad;
}

// Pre-rotate each token's 128-input chunks once (xhat = H(x*suh) in FP16) instead of redundantly in every
// (band, split) block. Grid = (ceil(chunks/8), T), block = 8 waves; one warp per (token, 128-input chunk).
__global__ void __launch_bounds__(kThreads) wave32_gemv_xhat_kernel(Wave32Args a, uint16_t* xhat) {
    const int lane = (int) (threadIdx.x & 31u);
    const int warp = (int) (threadIdx.x >> 5);
    const int chunks = a.m.k / kChunkInputs;
    const int chunk = (int) blockIdx.x * kWarpsPerBlock + warp;
    const int tok = (int) blockIdx.y;
    if (chunk >= chunks || tok >= a.T) return;
    const int k0 = chunk * kChunkInputs;
    const float* xr = a.x + (size_t) tok * a.x_stride + k0;
    float v[4], sc[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i] = xr[lane * 4 + i];
        sc[i] = strata::kernels::f32_from_f16(a.m.suh[k0 + lane * 4 + i]);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = __fmul_rn(v[i], sc[i]);
    had128_dev(v, lane);
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = settle_f32(v[i]);
    __half2* dst = reinterpret_cast<__half2*>(xhat + (size_t) tok * a.m.k + k0);
    dst[lane * 2] = __floats2half2_rn(v[0], v[1]);
    dst[lane * 2 + 1] = __floats2half2_rn(v[2], v[3]);
}

template <int K, int CB, int TX = 0>
__global__ void __launch_bounds__(kThreads, 4) wave32_gemv_kernel(Wave32Args a, float* partial, int splits) {
    __shared__ __align__(16) BlockSmem sm;
    const int lane = (int) (threadIdx.x & 31u);
    const int warp = (int) (threadIdx.x >> 5);
    // TX==1 is the compile-time single-token specialization (decode path); TX==0 keeps the runtime T=1..4
    // verify window. The tok=0 arithmetic/order/bits are identical between both instantiations.
    constexpr int kTMax = (TX == 1) ? 1 : kMaxVerifyT;
    const int T = (TX == 1) ? 1 : a.T;
    const int n_tiles = a.m.ld != 0 ? a.m.ld : a.m.n / kTile;
    constexpr int W = 8 * K;
    const size_t slice_stride = (size_t) n_tiles * W;
    const int tc = (int) blockIdx.x * kWarpsPerBlock + warp;
    const int t4 = lane & 3;
    const int g = lane >> 2;
    const int split = (int) blockIdx.y;
    const int total_chunks = a.m.k / kChunkInputs;
    const int chunk_begin = (int) ((long long) total_chunks * split / splits);
    const int chunk_end = (int) ((long long) total_chunks * (split + 1) / splits);

    __half2 hacc_a[kTMax], hacc_b[kTMax];
    // TX==1 keeps the two per-token FP32 chunk accumulators in registers (bit-identical __fadd_rn order) and
    // never touches the T-token LDS facc array; TX==0 keeps the T-token LDS facc array for the verify window.
    float facc_reg_a = 0.0f, facc_reg_b = 0.0f;
#pragma unroll
    for (int tok = 0; tok < kTMax; ++tok) {
        hacc_a[tok] = __float2half2_rn(0.0f);
        hacc_b[tok] = __float2half2_rn(0.0f);
        if constexpr (TX != 1) {
            sm.facc[warp][tok][0][lane] = 0.0f;
            sm.facc[warp][tok][1][lane] = 0.0f;
        }
    }

    // Pipelined xhat staging: each chunk's pre-rotated 128-input row is loaded into registers (one 64-bit
    // coalesced load per lane by the warp<T token owners) while the PREVIOUS chunk decodes, then stored into the
    // opposite LDS parity buffer after decode. The single barrier per chunk therefore waits only on an LDS store,
    // not on xhat global-load latency; decoded xhat bits and all arithmetic are unchanged. Misaligned caller hook
    // buffers fall back to scalar half loads.
    const bool xhat8 = ((reinterpret_cast<uintptr_t>(a.xhat) & 7u) == 0) && (a.xhat_stride % 4 == 0);
    uint32_t xn0 = 0, xn1 = 0;
    auto load_xchunk = [&](int k0) {
        if (warp < T) {
            const uint16_t* src = a.xhat + (size_t) warp * a.xhat_stride + k0 + lane * 4;
            if (xhat8) {
                const uint2 v = *reinterpret_cast<const uint2*>(src);
                xn0 = v.x;
                xn1 = v.y;
            } else {
                xn0 = (uint32_t) src[0] | ((uint32_t) src[1] << 16);
                xn1 = (uint32_t) src[2] | ((uint32_t) src[3] << 16);
            }
        }
    };
    auto store_xchunk = [&](int par) {
        if (warp < T) {
            uint16_t* dst = reinterpret_cast<uint16_t*>(sm.xhat[par]) + warp * kChunkInputs + lane * 4;
            if (xhat8) {
                uint2 v;
                v.x = xn0;
                v.y = xn1;
                *reinterpret_cast<uint2*>(dst) = v;
            } else {
                dst[0] = (uint16_t) (xn0 & 0xffffu);
                dst[1] = (uint16_t) (xn0 >> 16);
                dst[2] = (uint16_t) (xn1 & 0xffffu);
                dst[3] = (uint16_t) (xn1 >> 16);
            }
        }
    };
    if (chunk_begin < chunk_end) {
        load_xchunk(chunk_begin * kChunkInputs);
        store_xchunk(0);
    }
    __syncthreads();
    int parity = 0;
    // TX==1 K==4 prefetches trellis words one chunk ahead: the first chunk's eight slice words are loaded
    // before the loop, and each slice's next-chunk load is issued after the current slice consumes its word
    // (so the next chunk's loads are already in flight across the xhat store + barrier). Load timing only; the
    // trellis words and arithmetic order are unchanged.
    uint32_t wpre[8];
    const uint32_t* k4_base = nullptr;
    const size_t k4_chunk_step = (size_t) 8 * slice_stride;
    if constexpr (K == 4 && TX == 1) {
        k4_base = a.m.trellis + (size_t) (chunk_begin * 8) * slice_stride + (size_t) tc * W + lane;
        if (chunk_begin < chunk_end) {
#pragma unroll
            for (int s = 0; s < 8; ++s) wpre[s] = __ldg(k4_base + (size_t) s * slice_stride);
        }
    }
    for (int ci = chunk_begin; ci < chunk_end; ++ci) {
        const int k0 = ci * kChunkInputs;
        const bool has_next = ci + 1 < chunk_end;
        // K=4 TX==0: issue all 8 slice tile-word loads up front so their latency overlaps decode; next-chunk
        // xhat load is issued here too and only consumed by store_xchunk after this chunk's decode.
        const uint32_t* k4_next_base = nullptr;
        if constexpr (K == 4 && TX == 1) {
            // Clamp to the current chunk on the final iteration so the per-slice prefetch load is
            // unconditional (no per-slice branch); the redundant last-chunk reads hit cache and are unused.
            k4_next_base = k4_base + (has_next ? k4_chunk_step : (size_t) 0);
        } else if constexpr (K == 4) {
            const uint32_t* base =
                a.m.trellis + (size_t) (k0 / kTile) * slice_stride + (size_t) tc * W + lane;
#pragma unroll
            for (int s = 0; s < 8; ++s) wpre[s] = __ldg(base + (size_t) s * slice_stride);
        }
        if constexpr (K == 4 && TX == 1) {
            load_xchunk(k0 + (has_next ? kChunkInputs : 0));
        } else if (has_next) {
            load_xchunk((ci + 1) * kChunkInputs);
        }

        // Eight 16-row slices = the 128 inputs of this chunk.
        const __half* xbuf = sm.xhat[parity];
        auto do_slice = [&](int s) {
            uint32_t f[4];
            if constexpr (K == 4) {
                const uint32_t w0 = wpre[s];
                const uint32_t wp = __shfl_sync(0xffffffffu, w0, (lane + 31) & 31);
                uint32_t st[8];
                states4_local(wp, w0, st);
                decode_states_dev<CB>(st, f);
            } else {
                const int ks = k0 / kTile + s;
                const uint32_t* tp = a.m.trellis + (size_t) ks * slice_stride + (size_t) tc * W;
                slice_frag_dev<K, CB>(tp, sm.stage + warp * kStageWordsPerWarp, lane, f);
            }
            const __half2 w0 = u2h(f[0]);   // col g,     rows 2t4, 2t4+1
            const __half2 w1 = u2h(f[1]);   // col g,     rows 2t4+8, 2t4+9
            const __half2 w2 = u2h(f[2]);   // col g+8,   rows 2t4, 2t4+1
            const __half2 w3 = u2h(f[3]);   // col g+8,   rows 2t4+8, 2t4+9
#pragma unroll
            for (int tok = 0; tok < kTMax; ++tok) {
                if (TX == 1 || tok < T) {
                    const __half2* xh =
                        reinterpret_cast<const __half2*>(xbuf + tok * kChunkInputs + s * kTile);
                    const __half2 x0 = xh[t4];       // rows 2*t4, 2*t4+1
                    const __half2 x8 = xh[t4 + 4];   // rows 2*t4+8, 2*t4+9
                    hacc_a[tok] = __hfma2(w0, x0, hacc_a[tok]);
                    hacc_a[tok] = __hfma2(w1, x8, hacc_a[tok]);
                    hacc_b[tok] = __hfma2(w2, x0, hacc_b[tok]);
                    hacc_b[tok] = __hfma2(w3, x8, hacc_b[tok]);
                }
            }
        };
        // K=4's register/shuffle slice path stays fully unrolled; staging K != 4 paths run unrolled-by-1 so
        // the compiler does not pipeline eight separate LDS-stage/decode iterations across each other.
        if constexpr (K == 4 && TX == 1) {
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                do_slice(s);
                wpre[s] = __ldg(k4_next_base + (size_t) s * slice_stride);
                // Keep the compiler from interleaving all 8 unrolled slices (VGPR 96 -> 37); no code emitted.
                asm volatile("" : "+v"(hacc_a[0]), "+v"(hacc_b[0]));
            }
        } else if constexpr (K == 4) {
#pragma unroll
            for (int s = 0; s < 8; ++s) do_slice(s);
        } else {
#pragma unroll 1
            for (int s = 0; s < 8; ++s) do_slice(s);
        }

        // Widen the FP16x2 accumulators to F32 once per 128-input chunk.
#pragma unroll
        for (int tok = 0; tok < kTMax; ++tok) {
            if (TX == 1 || tok < T) {
                const __half2 za = hacc_a[tok];
                const __half2 zb = hacc_b[tok];
                if constexpr (TX == 1) {
                    facc_reg_a = __fadd_rn(facc_reg_a, __fadd_rn(__low2float(za), __high2float(za)));
                    facc_reg_b = __fadd_rn(facc_reg_b, __fadd_rn(__low2float(zb), __high2float(zb)));
                } else {
                    sm.facc[warp][tok][0][lane] = __fadd_rn(
                        sm.facc[warp][tok][0][lane], __fadd_rn(__low2float(za), __high2float(za)));
                    sm.facc[warp][tok][1][lane] = __fadd_rn(
                        sm.facc[warp][tok][1][lane], __fadd_rn(__low2float(zb), __high2float(zb)));
                }
                hacc_a[tok] = __float2half2_rn(0.0f);
                hacc_b[tok] = __float2half2_rn(0.0f);
            }
        }
        if (has_next) {
            store_xchunk(parity ^ 1);
            __syncthreads();
            parity ^= 1;
            if constexpr (K == 4 && TX == 1) k4_base = k4_next_base;
        }
    }

    // Sum the four input-row quartets (lanes with the same g = lane >> 2, differing in t4 = lane & 3) and
    // write this split's partial output (one raw sum per output column per token) to global workspace.
#pragma unroll
    for (int tok = 0; tok < kTMax; ++tok) {
        if (TX == 1 || tok < T) {
            float sa, sb;
            if constexpr (TX == 1) {
                sa = facc_reg_a;
                sb = facc_reg_b;
            } else {
                sa = sm.facc[warp][tok][0][lane];
                sb = sm.facc[warp][tok][1][lane];
            }
            sa = __fadd_rn(sa, strata::kernels::w32::xor_float(sa, 1));
            sa = __fadd_rn(sa, strata::kernels::w32::xor_float(sa, 2));
            sb = __fadd_rn(sb, strata::kernels::w32::xor_float(sb, 1));
            sb = __fadd_rn(sb, strata::kernels::w32::xor_float(sb, 2));
            if (t4 == 0) {
                const int c = (int) blockIdx.x * kBand + warp * kTile + g;
                float* dst = partial + ((size_t) split * T + tok) * (size_t) a.m.n;
                dst[c] = sa;
                dst[c + 8] = sb;
            }
        }
    }
}

// Merge the split-K partials in deterministic split order, then run the output rotation H(raw) * svh with
// optional alpha/bias. One wave per (Hadamard-128 band, token); grid = (n/128, T).
__global__ void __launch_bounds__(kWaveLanes) wave32_gemv_reduce_kernel(Wave32Args a, const float* partial,
                                                                        int splits) {
    const int lane = (int) threadIdx.x;
    const int band = (int) blockIdx.x;
    const int tok = (int) blockIdx.y;
    const int base = band * kBand;
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = 0.0f;
    for (int s = 0; s < splits; ++s) {
        const float4 pv = reinterpret_cast<const float4*>(
            partial + ((size_t) s * a.T + tok) * (size_t) a.m.n + base)[lane];
        if (s == 0) {
            v[0] = pv.x;
            v[1] = pv.y;
            v[2] = pv.z;
            v[3] = pv.w;
        } else {
            v[0] = __fadd_rn(v[0], pv.x);
            v[1] = __fadd_rn(v[1], pv.y);
            v[2] = __fadd_rn(v[2], pv.z);
            v[3] = __fadd_rn(v[3], pv.w);
        }
    }
    had128_dev(v, lane);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int c = base + lane * 4 + i;
        const float sv = strata::kernels::f32_from_f16(a.m.svh[c]);
        const float b = a.bias != nullptr ? a.bias[c] : 0.0f;
        a.y[(size_t) tok * a.y_stride + c] = __fmaf_rn(__fmul_rn(a.alpha, v[i]), sv, b);
    }
}

// Prompt-path hook (e): inner decoded values W' [k][n] as FP16 bits, one wave per 16x16 tile (no rotations).
template <int K, int CB>
__global__ void __launch_bounds__(kThreads, 4) wave32_reconstruct_inner_kernel(Wave32ReconstructArgs a) {
    __shared__ uint32_t stage[kWarpsPerBlock * kStageWordsPerWarp];
    const int lane = (int) (threadIdx.x & 31u);
    const int warp = (int) (threadIdx.x >> 5);
    const int n_tiles = a.m.ld != 0 ? a.m.ld : a.m.n / kTile;
    constexpr int W = 8 * K;
    const int ks = (int) blockIdx.y;
    const int tc = (int) blockIdx.x * kWarpsPerBlock + warp;
    const uint32_t* tp = a.m.trellis + ((size_t) ks * n_tiles + tc) * W;
    uint32_t f[4];
    slice_frag_dev<K, CB>(tp, stage + warp * kStageWordsPerWarp, lane, f);
    const int t4 = lane & 3;
    const int g = lane >> 2;
    const int r0 = ks * kTile + 2 * t4;
    const int c0 = tc * kTile + g;
    const int ds = a.dst_stride;
    a.dst[(size_t) r0 * ds + c0] = (uint16_t) (f[0] & 0xffffu);
    a.dst[(size_t) (r0 + 1) * ds + c0] = (uint16_t) (f[0] >> 16);
    a.dst[(size_t) (r0 + 8) * ds + c0] = (uint16_t) (f[1] & 0xffffu);
    a.dst[(size_t) (r0 + 9) * ds + c0] = (uint16_t) (f[1] >> 16);
    a.dst[(size_t) r0 * ds + c0 + 8] = (uint16_t) (f[2] & 0xffffu);
    a.dst[(size_t) (r0 + 1) * ds + c0 + 8] = (uint16_t) (f[2] >> 16);
    a.dst[(size_t) (r0 + 8) * ds + c0 + 8] = (uint16_t) (f[3] & 0xffffu);
    a.dst[(size_t) (r0 + 9) * ds + c0 + 8] = (uint16_t) (f[3] >> 16);
}

// Per-device SM count cache. Different devices in a layer-split run can report different SM counts, so one global
// cached value is wrong for the second device; the value is keyed by device and out-of-range/failed queries fall
// back to 1 safely.
int sm_count_cached(int device) {
    if (device < 0 || device >= kMaxDevices) return 1;
    static std::atomic<int> cache[kMaxDevices] = {};
    int v = cache[device].load(std::memory_order_relaxed);
    if (v > 0) return v;
    int q = 0;
    if (cudaDeviceGetAttribute(&q, cudaDevAttrMultiProcessorCount, device) != cudaSuccess || q <= 0) {
        (void) cudaGetLastError();
        q = 1;
    }
    cache[device].store(q, std::memory_order_relaxed);
    return q;
}

// Choose the split-K factor. The GEMV grid owns one block per (128-output band, K split); with only n/128
// blocks the T=1 large-matrix launch ran at ~40% occupancy (~0.45x stream). Split at 128-input chunk
// boundaries so blocks = bands*splits fills the resident block budget (4 blocks/SM from launch_bounds) with
// minimal wave tail and negligible partial-buffer traffic. Splits depend only on shape and the current device's
// SM count (not on T), so T=1 and T=4 on the same device use the identical arithmetic tree and remain bitwise
// equal; across devices with different SM counts the split count can differ, so cross-device bitwise equality is
// not guaranteed.
int choose_splits(const Wave32Args& a, int device) {
    const int bands = a.m.n / kBand;
    const int chunks = a.m.k / kChunkInputs;
    const int resident = 4 * sm_count_cached(device);
    const int max_splits = chunks < 32 ? chunks : 32;
    if (max_splits <= 1) return 1;
    int best = 1;
    // Normalized time ~ ceil(bands*s / resident) * (chunks / s); minimize batches/s, tie -> smaller s.
    double best_score = 1e30;
    for (int s = 1; s <= max_splits; ++s) {
        const int blocks = bands * s;
        const int batches = (blocks + resident - 1) / resident;
        const double score = static_cast<double>(batches) / static_cast<double>(s);
        if (score < best_score - 1e-12) {
            best_score = score;
            best = s;
        }
    }
    return best;
}

template <int K, int CB>
bool launch_gemv_k(const Wave32Args& a, cudaStream_t stream) {
    int device = -1;
    if (cudaGetDevice(&device) != cudaSuccess) {
        (void) cudaGetLastError();
        std::fprintf(stderr, "exl3_wave32 gemv: cudaGetDevice failed\n");
        return false;
    }
    if (device < 0 || device >= kMaxDevices) {
        std::fprintf(stderr, "exl3_wave32 gemv: device %d outside 0..%d\n", device, kMaxDevices - 1);
        return false;
    }
    const int splits = choose_splits(a, device);
    const size_t need = (size_t) splits * (size_t) a.T * (size_t) a.m.n;
    const bool need_xhat = a.xhat == nullptr;
    const size_t xhat_halfs = need_xhat ? (size_t) a.T * (size_t) a.m.k : 0;
    const size_t xhat_floats = (xhat_halfs * sizeof(uint16_t) + sizeof(float) - 1) / sizeof(float);
    float* partial = split_partial_workspace(device, stream, need + xhat_floats);
    if (partial == nullptr) {
        std::fprintf(stderr, "exl3_wave32 gemv: split-K workspace allocation failed\n");
        return false;
    }
    Wave32Args ga = a;
    if (need_xhat) {
        uint16_t* xh = reinterpret_cast<uint16_t*>(partial + need);
        const dim3 xgrid((unsigned) ((a.m.k / kChunkInputs + kWarpsPerBlock - 1) / kWarpsPerBlock),
                         (unsigned) a.T);
        wave32_gemv_xhat_kernel<<<xgrid, kThreads, 0, stream>>>(a, xh);
        cudaError_t xe = cudaGetLastError();
        if (xe != cudaSuccess) {
            std::fprintf(stderr, "exl3_wave32 gemv xhat K=%d cb=%d launch: %s\n", K, CB,
                         cudaGetErrorString(xe));
            return false;
        }
        ga.xhat = xh;
        ga.xhat_stride = a.m.k;
    }
    const dim3 grid((unsigned) (a.m.n / kBand), (unsigned) splits);
    const dim3 block(kThreads);
    if constexpr (K == 4) {
        if (a.T == 1) {
            wave32_gemv_kernel<K, CB, 1><<<grid, block, 0, stream>>>(ga, partial, splits);
        } else {
            wave32_gemv_kernel<K, CB, 0><<<grid, block, 0, stream>>>(ga, partial, splits);
        }
    } else {
        wave32_gemv_kernel<K, CB, 0><<<grid, block, 0, stream>>>(ga, partial, splits);
    }
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "exl3_wave32 gemv K=%d cb=%d launch: %s\n", K, CB,
                     cudaGetErrorString(e));
        return false;
    }
    const dim3 rgrid((unsigned) (a.m.n / kBand), (unsigned) a.T);
    wave32_gemv_reduce_kernel<<<rgrid, kWaveLanes, 0, stream>>>(a, partial, splits);
    e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "exl3_wave32 gemv reduce K=%d cb=%d launch: %s\n", K, CB,
                     cudaGetErrorString(e));
        return false;
    }
    return true;
}

template <int K, int CB>
bool launch_recon_k(const Wave32ReconstructArgs& a, cudaStream_t stream) {
    const dim3 grid((unsigned) (a.m.n / kBand), (unsigned) (a.m.k / kTile));
    const dim3 block(kThreads);
    wave32_reconstruct_inner_kernel<K, CB><<<grid, block, 0, stream>>>(a);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "exl3_wave32 reconstruct K=%d cb=%d launch: %s\n", K, CB,
                     cudaGetErrorString(e));
        return false;
    }
    return true;
}

template <int K>
bool dispatch_cb_gemv(const Wave32Args& a, cudaStream_t stream) {
    switch (a.m.cb) {
        case 0: return launch_gemv_k<K, 0>(a, stream);
        case 1: return launch_gemv_k<K, 1>(a, stream);
        case 2: return launch_gemv_k<K, 2>(a, stream);
        default: return false;
    }
}

template <int K>
bool dispatch_cb_recon(const Wave32ReconstructArgs& a, cudaStream_t stream) {
    switch (a.m.cb) {
        case 0: return launch_recon_k<K, 0>(a, stream);
        case 1: return launch_recon_k<K, 1>(a, stream);
        case 2: return launch_recon_k<K, 2>(a, stream);
        default: return false;
    }
}

}  // namespace

bool launch_wave32_gemv(const Wave32Args& in, cudaStream_t stream) {
    if (!supported_wave32(in.m)) {
        std::fprintf(stderr,
                     "exl3_wave32: unsupported matrix (k=%d n=%d k2=%d cb=%d) or null buffers; need "
                     "k,n multiples of 128, integer K=1..8 (k2 even 2..16), cb 0..2\n",
                     in.m.k, in.m.n, in.m.k2, in.m.cb);
        return false;
    }
    if (in.T < 1 || in.T > kMaxVerifyT) {
        std::fprintf(stderr, "exl3_wave32: T=%d outside 1..%d\n", in.T, kMaxVerifyT);
        return false;
    }
    if (in.y == nullptr || (in.x == nullptr && in.xhat == nullptr)) {
        std::fprintf(stderr, "exl3_wave32: y and one of x/xhat are required\n");
        return false;
    }
    Wave32Args a = in;
    if (a.x_stride == 0) a.x_stride = a.m.k;
    if (a.xhat_stride == 0) a.xhat_stride = a.m.k;
    if (a.y_stride == 0) a.y_stride = a.m.n;
    if (a.m.ld == 0) a.m.ld = a.m.n / kTile;
    const int K = a.m.k2 / 2;
    switch (K) {
        case 1: return dispatch_cb_gemv<1>(a, stream);
        case 2: return dispatch_cb_gemv<2>(a, stream);
        case 3: return dispatch_cb_gemv<3>(a, stream);
        case 4: return dispatch_cb_gemv<4>(a, stream);
        case 5: return dispatch_cb_gemv<5>(a, stream);
        case 6: return dispatch_cb_gemv<6>(a, stream);
        case 7: return dispatch_cb_gemv<7>(a, stream);
        case 8: return dispatch_cb_gemv<8>(a, stream);
        default:
            std::fprintf(stderr, "exl3_wave32: K=%d outside 1..8\n", K);
            return false;
    }
}

bool launch_wave32_reconstruct_inner(const Wave32ReconstructArgs& in, cudaStream_t stream) {
    if (!supported_wave32(in.m) || in.dst == nullptr) {
        std::fprintf(stderr, "exl3_wave32 reconstruct: unsupported matrix or null dst\n");
        return false;
    }
    Wave32ReconstructArgs a = in;
    if (a.dst_stride == 0) a.dst_stride = a.m.n;
    if (a.m.ld == 0) a.m.ld = a.m.n / kTile;
    const int K = a.m.k2 / 2;
    switch (K) {
        case 1: return dispatch_cb_recon<1>(a, stream);
        case 2: return dispatch_cb_recon<2>(a, stream);
        case 3: return dispatch_cb_recon<3>(a, stream);
        case 4: return dispatch_cb_recon<4>(a, stream);
        case 5: return dispatch_cb_recon<5>(a, stream);
        case 6: return dispatch_cb_recon<6>(a, stream);
        case 7: return dispatch_cb_recon<7>(a, stream);
        case 8: return dispatch_cb_recon<8>(a, stream);
        default:
            std::fprintf(stderr, "exl3_wave32 reconstruct: K=%d outside 1..8\n", K);
            return false;
    }
}

}  // namespace strata::kernels::exl3_w32
