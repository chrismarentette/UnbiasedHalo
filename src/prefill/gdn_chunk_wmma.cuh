#include "strata/kernels/gdn_pairing.hpp"
// src/prefill/gdn_chunk_wmma.cuh
// 64-token WY chunked GDN scan for gfx11 (RDNA3 / RDNA3.5) wave32 WMMA,
// adapted from radiance/libhalo (halo_gdn_kkt_solve.hip + halo_gdn_chunk_scan.hip)
// using FP16 matrix-core operands (wmma_f32_16x16x16_f16_w32) and FP32 state/accumulation.
//
// MIT License (radiance/libhalo lineage)
#pragma once

#if defined(__HIPCC__)

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
#define STRATA_GDN64_WMMA 1
#endif

namespace strata::prefill::gdn64 {

constexpr int BT = 64;
constexpr int KD = 128;
constexpr int VD = 128;
constexpr int BV = 64;
constexpr int KP = 136;   // 16-byte aligned row pitch in _Float16 elements (272 B)
constexpr int AP = 72;    // 16-byte aligned row pitch in _Float16 elements (144 B)
constexpr int WP = AP;
constexpr int TMPP = 40;
constexpr int NW_KKT = 4;
constexpr int NTHR_KKT = NW_KKT * 32;
constexpr int NW_SCAN = 8;
constexpr int NTHR_SCAN = NW_SCAN * 32;
constexpr int NTV = 2;
constexpr int SKT = 2;
constexpr int SVT = 2;
constexpr int NST = SKT * SVT;
constexpr int NBK = 4;
constexpr int NTILE_KKT = 10;
constexpr int MAXT_KKT = (NTILE_KKT + NW_KKT - 1) / NW_KKT;

typedef _Float16 g64_h16 __attribute__((ext_vector_type(16)));
typedef _Float16 g64_h8 __attribute__((ext_vector_type(8)));
typedef float g64_f8 __attribute__((ext_vector_type(8)));
typedef float g64_f4 __attribute__((ext_vector_type(4)));

__device__ __forceinline__ g64_f8 g64_mma(g64_h16 a, g64_h16 b, g64_f8 c) {
#if defined(STRATA_GDN64_WMMA)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#else
    (void) a; (void) b;
    __builtin_trap();
    return c;
#endif
}

__device__ __forceinline__ void g64_lds_barrier() {
#if defined(STRATA_GDN64_WMMA)
    __asm__ volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ g64_h16 g64_frag_p(const _Float16* p) {
    union { uint4 w[2]; g64_h16 f; } u;
    u.w[0] = reinterpret_cast<const uint4*>(p)[0];
    u.w[1] = reinterpret_cast<const uint4*>(p)[1];
    return u.f;
}

__device__ __forceinline__ const _Float16* g64_row_p(const _Float16* src, int pitch, int base, int lane) {
    return src + (size_t) (base + (lane & 15)) * pitch;
}

__device__ __forceinline__ g64_h16 g64_frag(const _Float16* src, int pitch, int base, int kbase, int lane) {
    return g64_frag_p(g64_row_p(src, pitch, base, lane) + kbase);
}

__device__ __forceinline__ g64_h16 g64_frag_t(const _Float16* src, int pitch, int base, int kbase, int lane) {
    const int idx = base + (lane & 15);
    union { _Float16 h[16]; g64_h16 f; } u;
#pragma unroll
    for (int e = 0; e < 16; ++e) u.h[e] = src[(size_t) (kbase + e) * pitch + idx];
    return u.f;
}

__device__ __forceinline__ g64_h16 g64_frag_o(const char* sb, unsigned off) {
    return g64_frag_p(reinterpret_cast<const _Float16*>(sb + off));
}

__device__ __forceinline__ unsigned g64_row_o(unsigned buf_off, int pitch, int base, int lane) {
    return buf_off + (unsigned) (((base + (lane & 15)) * pitch) * 2);
}

// Reassemble 16 consecutive columns/rows across the half-wave pair via v_permlanex16 + v_perm, packing to FP16.
__device__ __forceinline__ uint4 g64_acc_pack_f16(const float v[8], int lane) {
#if defined(STRATA_GDN64_WMMA)
    const bool hi = (lane >> 4) != 0;
    uint32_t p[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        typedef _Float16 h2_t __attribute__((ext_vector_type(2)));
        const h2_t pair = {(_Float16) v[2 * i], (_Float16) v[2 * i + 1]};
        p[i] = __builtin_bit_cast(uint32_t, pair);
    }
    const uint32_t k0 = hi ? p[2] : p[0], k1 = hi ? p[3] : p[1];
    const uint32_t s0 = hi ? p[0] : p[2], s1 = hi ? p[1] : p[3];
    const uint32_t g0 = __builtin_amdgcn_permlanex16(s0, s0, 0x76543210u, 0xfedcba98u, false, false);
    const uint32_t g1 = __builtin_amdgcn_permlanex16(s1, s1, 0x76543210u, 0xfedcba98u, false, false);
    const uint32_t sl = hi ? 0x01000504u : 0x05040100u;
    const uint32_t sh = hi ? 0x03020706u : 0x07060302u;
    return make_uint4(__builtin_amdgcn_perm(g0, k0, sl), __builtin_amdgcn_perm(g0, k0, sh),
                      __builtin_amdgcn_perm(g1, k1, sl), __builtin_amdgcn_perm(g1, k1, sh));
#else
    (void) v; (void) lane;
    return make_uint4(0, 0, 0, 0);
#endif
}

__device__ __forceinline__ void g64_acc_st(_Float16* dst, g64_f8 v, int lane) {
    union { g64_f8 f; float s[8]; } u;
    u.f = v;
    const uint4 w = g64_acc_pack_f16(u.s, lane);
    *reinterpret_cast<uint2*>(dst) = make_uint2(w.x, w.y);
    *reinterpret_cast<uint2*>(dst + 4) = make_uint2(w.z, w.w);
}

__device__ __forceinline__ void g64_acc_st(_Float16* dst, const float v[8], int lane) {
    const uint4 w = g64_acc_pack_f16(v, lane);
    *reinterpret_cast<uint2*>(dst) = make_uint2(w.x, w.y);
    *reinterpret_cast<uint2*>(dst + 4) = make_uint2(w.z, w.w);
}

__device__ __forceinline__ void g64_kkt_tile(int ti, int* mt, int* nt) {
    int m = 0, n = ti;
    while (n >= NBK - m) { n -= (NBK - m); ++m; }
    *mt = m;
    *nt = n + m;
}

template <int HK, int HV, int HDIM, int C>
__global__ void __launch_bounds__(NTHR_KKT) gdn64_kkt_prep_kernel(
    const float* __restrict__ h, const float* __restrict__ gate, const float* __restrict__ beta,
    _Float16* __restrict__ Ao, _Float16* __restrict__ q16_out, float* __restrict__ gcs_out, int64_t T) {
#if defined(STRATA_GDN64_WMMA)
    constexpr int HG_RATIO = HV / HK;
    struct KkSmem {
        _Float16 K[BT][KP];
        _Float16 A[BT][AP];
        _Float16 TMP[32][TMPP];
        float gb[BT], bt[BT];
    };
    __shared__ __attribute__((aligned(16))) KkSmem s;
    const int qh = blockIdx.x, ch = blockIdx.y;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int lo = lane & 15, hi = lane >> 4;
    const int64_t t0 = (int64_t) ch * BT;
    const int rows = (int) min<int64_t>(BT, T - t0);
    if (rows <= 0) return;

    // Stage K[rows][128] FP32 -> _Float16 in LDS once for all 3 value heads sharing qh.
    // 128 threads: 2 threads per token row, 64 floats (16 float4) per thread? Even simpler:
    // tid -> (tok = tid >> 1, half = tid & 1), each reads 16 float4 = 64 floats -> 4 uint4 FP16 stores.
    {
        const int tok = tid >> 1, hhalf = tid & 1;
        const bool live = tok < rows;
        const float* hp_t = h + (live ? (t0 + tok) : 0) * C;
        const float* kp = hp_t + HK * HDIM + qh * HDIM + hhalf * 64;
        const float* qp = hp_t + qh * HDIM + hhalf * 64;
        _Float16* kd = &s.K[tok][hhalf * 64];
        _Float16* qd = q16_out + ((size_t) (t0 + tok) * HK + qh) * HDIM + hhalf * 64;
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            const g64_f4 v0 = live ? *reinterpret_cast<const g64_f4*>(kp + g * 8) : g64_f4{0, 0, 0, 0};
            const g64_f4 v1 = live ? *reinterpret_cast<const g64_f4*>(kp + g * 8 + 4) : g64_f4{0, 0, 0, 0};
            typedef _Float16 h8_t __attribute__((ext_vector_type(8)));
            h8_t out_h;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                out_h[e] = (_Float16) v0[e];
                out_h[e + 4] = (_Float16) v1[e];
            }
            *reinterpret_cast<uint4*>(kd + g * 8) = __builtin_bit_cast(uint4, out_h);
            if (live) {
                const g64_f4 q0 = *reinterpret_cast<const g64_f4*>(qp + g * 8);
                const g64_f4 q1 = *reinterpret_cast<const g64_f4*>(qp + g * 8 + 4);
                h8_t q_h;
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    q_h[e] = (_Float16) q0[e];
                    q_h[e + 4] = (_Float16) q1[e];
                }
                *reinterpret_cast<uint4*>(qd + g * 8) = __builtin_bit_cast(uint4, q_h);
            }
        }
    }
    for (int i = tid; i < BT * AP / 8; i += NTHR_KKT) {
        reinterpret_cast<uint4*>(&s.A[0][0])[i] = make_uint4(0, 0, 0, 0);
    }
    g64_lds_barrier();

    // Gram K . K^T once for all HG_RATIO value heads of key head qh.
    g64_f8 P[MAXT_KKT];
#pragma unroll
    for (int t = 0; t < MAXT_KKT; ++t) P[t] = g64_f8{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int t = 0; t < MAXT_KKT; ++t) {
        const int ti = warp + t * NW_KKT;
        if (ti < NTILE_KKT) {
            int mt, nt;
            g64_kkt_tile(ti, &mt, &nt);
#pragma unroll
            for (int sk = 0; sk < KD / 16; ++sk) {
                P[t] = g64_mma(g64_frag(&s.K[0][0], KP, mt * 16, sk * 16, lane),
                               g64_frag(&s.K[0][0], KP, nt * 16, sk * 16, lane), P[t]);
            }
        }
    }

    for (int hh = 0; hh < HG_RATIO; ++hh) {
        const int vh = STRATA_GDN_VH(qh, hh, HK, HV);

        // Per-head gate prefix sum (two 32-token halves -> 64 tokens) and beta.
        if (tid < BT) {
            const bool live = tid < rows;
            const float g_raw = live ? gate[(t0 + tid) * HV + vh] : 0.0f;
            float g_scan = g_raw;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const float u = __shfl_up_sync(0xffffffffu, g_scan, o, 32);
                if (lane >= o) g_scan += u;
            }
            s.gb[tid] = g_scan;
            s.bt[tid] = live ? beta[(t0 + tid) * HV + vh] : 0.0f;
        }
        g64_lds_barrier();
        if (tid >= 32 && tid < BT) {
            const float g_full = s.gb[31] + s.gb[tid];
            s.gb[tid] = g_full;
        }
        g64_lds_barrier();
        if (tid < rows) {
            gcs_out[(t0 + tid) * HV + vh] = s.gb[tid];
        }

#pragma unroll
        for (int t = 0; t < MAXT_KKT; ++t) {
            const int ti = warp + t * NW_KKT;
            if (ti < NTILE_KKT) {
                int mt, nt;
                g64_kkt_tile(ti, &mt, &nt);
                const int i = nt * 16 + lo;
                const int j0 = mt * 16 + 8 * hi;
                const bool live = (i < rows);
                const float bi = live ? s.bt[i] : 0.0f;
                const float gi = live ? s.gb[i] : 0.0f;
                float vv[8];
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int j = mt * 16 + 2 * e + hi;
                    const float d = (live && i > j && j < rows) ? (gi - s.gb[j]) : -INFINITY;
                    vv[e] = bi * __expf(d) * P[t][e];
                }
                g64_acc_st(&s.A[i][j0], vv, lane);
            }
        }
        g64_lds_barrier();

        // 1. Diagonal 16x16 blocks via FP32 forward substitution.
        for (int p = warp; p < NBK; p += NW_KKT) {
            const int b0 = p * 16;
            float d[16];
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                float acc = 0.0f;
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    if (j < i) acc += (float) s.A[b0 + i][b0 + j] * d[j];
                }
                d[i] = ((lo == i) ? 1.0f : 0.0f) - acc;
            }
            if (lane < 16) {
#pragma unroll
                for (int i = 0; i < 16; ++i) s.A[b0 + i][b0 + lo] = (_Float16) d[i];
            }
        }
        g64_lds_barrier();

        // 2. Two 32-merges: M10 = -D1 A10 D0.
        for (int blk = warp; blk < 2; blk += NW_KKT) {
            const int r0 = blk * 32;
            g64_f8 X = {};
            X = g64_mma(g64_frag(&s.A[0][0], AP, r0 + 16, r0, lane),
                        g64_frag_t(&s.A[0][0], AP, r0, r0, lane), X);
            g64_acc_st(&s.TMP[blk * 16 + lo][8 * hi], X, lane);
            __builtin_amdgcn_wave_barrier();
            g64_f8 Y = {};
            Y = g64_mma(g64_frag(&s.TMP[0][0], TMPP, blk * 16, 0, lane),
                        g64_frag(&s.A[0][0], AP, r0 + 16, r0 + 16, lane), Y);
            float yv[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) yv[e] = -Y[e];
            g64_acc_st(&s.A[r0 + 16 + lo][r0 + 8 * hi], yv, lane);
        }
        g64_lds_barrier();

        // 3. 64-merge: M[32:,:32] = -Q^-1 (R P^-1).
        for (int t = warp; t < 4; t += NW_KKT) {
            const int mt = t >> 1, nt = t & 1;
            g64_f8 Y = {};
#pragma unroll
            for (int sk = 0; sk < 2; ++sk) {
                Y = g64_mma(g64_frag(&s.A[0][0], AP, 32 + mt * 16, sk * 16, lane),
                            g64_frag_t(&s.A[0][0], AP, nt * 16, sk * 16, lane), Y);
            }
            g64_acc_st(&s.TMP[nt * 16 + lo][mt * 16 + 8 * hi], Y, lane);
        }
        g64_lds_barrier();
        for (int t = warp; t < 4; t += NW_KKT) {
            const int mt = t >> 1, nt = t & 1;
            g64_f8 Z = {};
#pragma unroll
            for (int sk = 0; sk < 2; ++sk) {
                Z = g64_mma(g64_frag(&s.TMP[0][0], TMPP, nt * 16, sk * 16, lane),
                            g64_frag(&s.A[0][0], AP, 32 + mt * 16, 32 + sk * 16, lane), Z);
            }
            float zv[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) zv[e] = -Z[e];
            g64_acc_st(&s.A[32 + mt * 16 + lo][nt * 16 + 8 * hi], zv, lane);
        }
        g64_lds_barrier();

        // Store A_inv[rows][64] contiguous per head: Ao[((t0 + r) * HV + vh) * BT + c]
        _Float16* op = Ao + (t0 * HV + vh) * BT;
        const size_t orow = (size_t) HV * BT;
        for (int r = tid >> 3; r < rows; r += NTHR_KKT >> 3) {
            const int c8 = (tid & 7) * 8;
            *reinterpret_cast<uint4*>(op + (size_t) r * orow + c8) = *reinterpret_cast<const uint4*>(&s.A[r][c8]);
        }
        if (hh + 1 < HG_RATIO) g64_lds_barrier();
    }
#else
    (void) h; (void) gate; (void) beta; (void) Ao; (void) gcs_out; (void) T;
    __builtin_trap();
#endif
}

template <int HK, int HV, int HDIM, int C>
__global__ void __launch_bounds__(NTHR_SCAN) gdn64_chunk_scan_kernel(
    float* __restrict__ state, const float* __restrict__ h, const _Float16* __restrict__ q16,
    const float* __restrict__ gcs, const float* __restrict__ beta,
    const _Float16* __restrict__ Amat, _Float16* __restrict__ o_raw, int64_t T) {
#if defined(STRATA_GDN64_WMMA)
    struct Smem {
        _Float16 k[BT][KP];
        _Float16 A[BT][AP];
        union {
            _Float16 S[BV][KP];
            _Float16 KT[KD][AP];
        };
        _Float16 W[BV][WP];
        _Float16 D[BV][AP];
        float ge[BT], gv[BT], gg[BT], bt[BT];
    };
    __shared__ __attribute__((aligned(16))) Smem s;
    const int bv = blockIdx.x, vh = blockIdx.y;
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    const int qh = vh % HK, v0 = bv * BV;
    const int nchunk = (int) ((T + BT - 1) / BT);
    const int lo = lane & 15, hi = lane >> 4;
    const int mt = (w >> 1) ^ (w >> 2), ntb = ((w ^ (w >> 2)) & 1) * 2;
    const int kt0 = (w >> 1) * 2, vt0 = (w & 1) * 2;

    // Load state[k][vh][v0 + v] (K-major in Strata) into F[v][k] LDS tile, then into St[NST] accumulators.
    constexpr int FP = KD + 4;
    static_assert(sizeof(Smem) >= sizeof(float) * BV * FP, "f32 state tile must fit Smem");
    float (*const F)[FP] = reinterpret_cast<float (*)[FP]>(&s);
    const size_t st_row = (size_t) HV * HDIM;
    const int wu = __builtin_amdgcn_readfirstlane(tid >> 5);
    {
        // 256 threads: 64 V columns, 128 K rows -> read coalesced along V (8 waves, 4 rows/iter? No: k = wu + 8*u, v = lane)
        // Actually 32 lanes cover v = 0..31 (hi=0) or 32..63? Let's map: k = tid >> 4 (0..15), v4 = (tid & 15) * 4 (0..60).
        const int k0 = tid >> 4, v4 = (tid & 15) * 4;
        for (int u = 0; u < KD / 16; ++u) {
            const int kk = k0 + 16 * u;
            const g64_f4 stv = *reinterpret_cast<const g64_f4*>(state + (size_t) kk * st_row + (size_t) vh * HDIM + v0 + v4);
            F[v4 + 0][kk] = stv[0];
            F[v4 + 1][kk] = stv[1];
            F[v4 + 2][kk] = stv[2];
            F[v4 + 3][kk] = stv[3];
        }
    }
    g64_lds_barrier();
    g64_f8 St[NST];
#define G64_KT(t) (kt0 + (t) / SVT)
#define G64_VT(t) (vt0 + (t) % SVT)
#define G64_SF(t, e) F[G64_VT(t) * 16 + lo][G64_KT(t) * 16 + 2 * (e) + hi]
#pragma unroll
    for (int t = 0; t < NST; ++t)
#pragma unroll
        for (int e = 0; e < 8; ++e) St[t][e] = G64_SF(t, e);
    g64_lds_barrier();

    // Prefetch buffers for next chunk's Q, K, V (FP32 -> FP16 on commit).
    constexpr int PFW = 8;
    constexpr int NKB = (BT * KD) / (NTHR_SCAN * PFW);   // 4
    constexpr int NVB = (BT * BV) / (NTHR_SCAN * PFW);   // 2
    g64_f4 kb0[NKB], kb1[NKB], vb0[NVB], vb1[NVB];
    const int kc = (tid * PFW) & (KD - 1), vc = (tid * PFW) & (BV - 1);
    const int kr0 = 2 * wu + ((tid >> 4) & 1), vr0 = 4 * wu + ((tid >> 3) & 3);
    constexpr int KRU = 2 * NW_SCAN;
    constexpr int VRU = 4 * NW_SCAN;

    auto prefetch_chunk = [&](int ch) {
        const int64_t pc0 = (int64_t) ch * BT;
        const int pnv = (int) min<int64_t>(BT, T - pc0);
#pragma unroll
        for (int u = 0; u < NKB; ++u) {
            const int r = kr0 + KRU * u, rc = min(r, pnv - 1);
            const float* hp = h + (pc0 + rc) * C;
            kb0[u] = *reinterpret_cast<const g64_f4*>(hp + HK * HDIM + qh * HDIM + kc);
            kb1[u] = *reinterpret_cast<const g64_f4*>(hp + HK * HDIM + qh * HDIM + kc + 4);
        }
#pragma unroll
        for (int u = 0; u < NVB; ++u) {
            const int r = vr0 + VRU * u, rc = min(r, pnv - 1);
            const float* vp = h + (pc0 + rc) * C + 2 * HK * HDIM + vh * HDIM + v0 + vc;
            vb0[u] = *reinterpret_cast<const g64_f4*>(vp);
            vb1[u] = *reinterpret_cast<const g64_f4*>(vp + 4);
        }
    };

    auto store_f4_to_f16 = [&](_Float16* dst, const g64_f4& a, const g64_f4& b, bool live) {
        typedef _Float16 h8_t __attribute__((ext_vector_type(8)));
        h8_t out_h;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            out_h[e] = live ? (_Float16) a[e] : (_Float16) 0.0f;
            out_h[e + 4] = live ? (_Float16) b[e] : (_Float16) 0.0f;
        }
        *reinterpret_cast<uint4*>(dst) = __builtin_bit_cast(uint4, out_h);
    };

    if (nchunk > 0) prefetch_chunk(0);

    const char* const sbase = reinterpret_cast<const char*>(&s);
    const float out_scale = rsqrtf((float) HDIM);
    const float lgs = 0.0f;   // Q is not scaled by 1/sqrt(d) in UnbiasedHalo's GDN recurrence (scaling is in out_norm)

    for (int ci = 0; ci < nchunk; ++ci) {
        const int64_t c0 = (int64_t) ci * BT;
        const int nval = (int) min<int64_t>(BT, T - c0);
        const int lim = nval - 1;
        const float gl = gcs[(c0 + lim) * HV + vh];

        float ggr = 0.0f, btr = 0.0f;
        if (tid < BT) {
            const bool ok = tid < nval;
            ggr = ok ? gcs[(c0 + tid) * HV + vh] : 0.0f;
            btr = ok ? beta[(c0 + tid) * HV + vh] : 0.0f;
        }
        // Stage S[v][k] into s.S as FP16.
#pragma unroll
        for (int t = 0; t < NST; ++t) {
            g64_acc_st(&s.S[G64_VT(t) * 16 + lo][G64_KT(t) * 16 + 8 * hi], St[t], lane);
        }
        // Commit prefetched Q, K, V into LDS (zeroing padding rows past nval).
#pragma unroll
        for (int u = 0; u < NKB; ++u) {
            const int r = kr0 + KRU * u;
            const bool live = r < nval;
            store_f4_to_f16(&s.k[r][kc], kb0[u], kb1[u], live);
        }
#pragma unroll
        for (int u = 0; u < NVB; ++u) {
            const int r = vr0 + VRU * u;
            store_f4_to_f16(&s.D[r][vc], vb0[u], vb1[u], r < nval);
        }
        if (tid < BT) {
            const bool ok = tid < nval;
            s.bt[tid] = btr;
            s.ge[tid] = __expf(ggr);
            s.gg[tid] = ok ? ggr : gl;
            s.gv[tid] = ok ? __expf(gl - ggr) : 0.0f;
        }
        g64_lds_barrier();   // (1)
        if (ci + 1 < nchunk) prefetch_chunk(ci + 1);

        // Main loop: U = K @ S, O^T = S @ Q^T, P^T = K @ Q^T.
        g64_f8 O[NTV], u_acc[NTV], p_acc[NTV];
#pragma unroll
        for (int i = 0; i < NTV; ++i) { O[i] = g64_f8{}; u_acc[i] = g64_f8{}; p_acc[i] = g64_f8{}; }
        {
            const char* sb = sbase;
            unsigned okm = g64_row_o((unsigned) ((const char*) &s.k[0][0] - sb), KP, mt * 16, lane);
            unsigned oSn = g64_row_o((unsigned) ((const char*) &s.S[0][0] - sb), KP, ntb * 16, lane);
            unsigned okn = g64_row_o((unsigned) ((const char*) &s.k[0][0] - sb), KP, ntb * 16, lane);
            const int qr = min(mt * 16 + lo, lim);
            const _Float16* qg = q16 + ((size_t) (c0 + qr) * HK + qh) * KD;
            asm("" : "+v"(okm), "+v"(oSn), "+v"(okn));
            auto mainloop = [&](auto npc) {
                constexpr int NP = decltype(npc)::value;
#pragma unroll
                for (int sk = 0; sk < KD / 16; ++sk) {
                    const unsigned ko = (unsigned) sk * 32u;
                    const g64_h16 ak = g64_frag_o(sb, okm + ko);
                    const g64_h16 aq = g64_frag_p(qg + sk * 16);
#pragma unroll
                    for (int i = 0; i < NTV; ++i) {
                        const g64_h16 b = g64_frag_o(sb, oSn + (unsigned) (i * 16 * KP) * 2u + ko);
                        u_acc[i] = g64_mma(ak, b, u_acc[i]);
                        O[i] = g64_mma(b, aq, O[i]);
                        if (i < NP) p_acc[i] = g64_mma(g64_frag_o(sb, okn + (unsigned) (i * 16 * KP) * 2u + ko), aq, p_acc[i]);
                    }
                }
            };
            const int np = __builtin_amdgcn_readfirstlane(min(max(mt - ntb + 1, 0), NTV));
            if (np == NTV) mainloop(std::integral_constant<int, NTV>{});
            else if (np) mainloop(std::integral_constant<int, 1>{});
            else mainloop(std::integral_constant<int, 0>{});
        }

        {
            const float g = s.ge[mt * 16 + lo];
#pragma unroll
            for (int i = 0; i < NTV; ++i)
#pragma unroll
                for (int e = 0; e < 8; ++e) O[i][e] *= g;
        }

        // Prefetch A_inv[mt*16..][0..63] from global memory.
        g64_h16 af[BT / 16];
        {
            int r = mt * 16 + lo;
            r = r < lim ? r : lim;
            const _Float16* ag = Amat + ((size_t) (c0 + r) * HV + vh) * BT;
#pragma unroll
            for (int sk = 0; sk < BT / 16; ++sk) af[sk] = g64_frag_p(ag + sk * 16);
        }

        // W = beta * (V - ge * U) -> s.W transposed
        {
            const _Float16* dv = &s.D[mt * 16 + hi][ntb * 16 + lo];
            const float* bp = &s.bt[mt * 16 + hi];
            const float* gp = &s.ge[mt * 16 + hi];
            float wa[NTV][8];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float f = bp[2 * e], g = gp[2 * e];
#pragma unroll
                for (int i = 0; i < NTV; ++i) wa[i][e] = f * ((float) dv[2 * e * AP + i * 16] - g * u_acc[i][e]);
            }
#pragma unroll
            for (int i = 0; i < NTV; ++i) g64_acc_st(&s.W[(ntb + i) * 16 + lo][mt * 16 + 8 * hi], wa[i], lane);
        }

        // sA = exp(g_i - g_j) * tril(P) -> s.A
        {
            const int ii = mt * 16 + lo;
            const float gis = s.gg[ii] + lgs;
            const float* gj = &s.gg[ntb * 16 + hi];
#pragma unroll
            for (int i = 0; i < NTV; ++i) {
                float a[8], x[8];
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    x[e] = p_acc[i][e] * __expf(gis - gj[i * 16 + 2 * e]);
                    asm volatile("" : "+v"(x[e]));
                }
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int j = (ntb + i) * 16 + 2 * e + hi;
                    a[e] = (j <= ii) ? x[e] : 0.0f;
                }
                g64_acc_st(&s.A[ii][(ntb + i) * 16 + 8 * hi], a, lane);
            }
        }
        g64_lds_barrier();   // (2)

        // V' = A @ W -> s.D (transposed)
        {
            g64_f8 d[NTV];
#pragma unroll
            for (int i = 0; i < NTV; ++i) d[i] = g64_f8{};
            const _Float16* pwn = g64_row_p(&s.W[0][0], WP, ntb * 16, lane);
#pragma unroll
            for (int sk = 0; sk < BT / 16; ++sk) {
                if (sk <= mt) {
                    const int ko = sk * 16;
#pragma unroll
                    for (int i = 0; i < NTV; ++i) d[i] = g64_mma(af[sk], g64_frag_p(pwn + i * 16 * WP + ko), d[i]);
                }
            }
#pragma unroll
            for (int i = 0; i < NTV; ++i) g64_acc_st(&s.D[(ntb + i) * 16 + lo][mt * 16 + 8 * hi], d[i], lane);
        }

        // KT = (gs * K)^T (aliases s.S).
        {
            const int t0 = 2 * lane;
            const float f0 = s.gv[t0], f1 = s.gv[t0 + 1];
#pragma unroll
            for (int it = 0; it < KD / (8 * NW_SCAN); ++it) {
                const int c = (it * NW_SCAN + wu) * 8;
                const uint4 a = *reinterpret_cast<const uint4*>(&s.k[t0][c]);
                const uint4 b = *reinterpret_cast<const uint4*>(&s.k[t0 + 1][c]);
                const unsigned av[4] = {a.x, a.y, a.z, a.w}, bw[4] = {b.x, b.y, b.z, b.w};
                unsigned* kt = reinterpret_cast<unsigned*>(&s.KT[c][t0]);
                typedef _Float16 h2_t __attribute__((ext_vector_type(2)));
#pragma unroll
                for (int h_i = 0; h_i < 4; ++h_i) {
                    const h2_t ah = __builtin_bit_cast(h2_t, av[h_i]);
                    const h2_t bh = __builtin_bit_cast(h2_t, bw[h_i]);
                    const h2_t r0 = {(_Float16) ((float) ah[0] * f0), (_Float16) ((float) bh[0] * f1)};
                    const h2_t r1 = {(_Float16) ((float) ah[1] * f0), (_Float16) ((float) bh[1] * f1)};
                    kt[(2 * h_i) * (AP / 2)] = __builtin_bit_cast(unsigned, r0);
                    kt[(2 * h_i + 1) * (AP / 2)] = __builtin_bit_cast(unsigned, r1);
                }
            }
        }
        g64_lds_barrier();   // (3)

        // O += sA @ V' and store raw (scaled by 1/sqrt(S)) FP16 O[c0 + tok, vh, v0..] into o_raw.
        {
            const _Float16* pA = g64_row_p(&s.A[0][0], AP, mt * 16, lane);
            const _Float16* pdn = g64_row_p(&s.D[0][0], AP, ntb * 16, lane);
#pragma unroll
            for (int sk = 0; sk < BT / 16; ++sk) {
                if (sk <= mt) {
                    const int ko = sk * 16;
                    const g64_h16 b = g64_frag_p(pA + ko);
#pragma unroll
                    for (int i = 0; i < NTV; ++i) O[i] = g64_mma(g64_frag_p(pdn + i * 16 * AP + ko), b, O[i]);
                }
            }
        }
        {
            const int tok = mt * 16 + lo;
            uint4 w_out[NTV];
#pragma unroll
            for (int i = 0; i < NTV; ++i) {
                float scaled[8];
                for (int e = 0; e < 8; ++e) scaled[e] = O[i][e] * out_scale;
                w_out[i] = g64_acc_pack_f16(scaled, lane);
            }
            if (tok < nval) {
                _Float16* op = o_raw + ((size_t) (c0 + tok) * HV + vh) * VD + v0;
#pragma unroll
                for (int i = 0; i < NTV; ++i) *reinterpret_cast<uint4*>(op + (ntb + i) * 16 + 8 * hi) = w_out[i];
            }
        }

        // State update: S = exp(gl) * S + V'^T @ (gs * K)
        {
            const float ec = __expf(gl);
#pragma unroll
            for (int t = 0; t < NST; ++t)
#pragma unroll
                for (int e = 0; e < 8; ++e) St[t][e] *= ec;
            const _Float16* pvn = g64_row_p(&s.D[0][0], AP, vt0 * 16, lane);
            const _Float16* pkt = g64_row_p(&s.KT[0][0], AP, kt0 * 16, lane);
#pragma unroll
            for (int sk = 0; sk < BT / 16; ++sk) {
                g64_h16 bv[SVT];
#pragma unroll
                for (int j = 0; j < SVT; ++j) bv[j] = g64_frag_p(pvn + j * 16 * AP + sk * 16);
#pragma unroll
                for (int ki = 0; ki < SKT; ++ki) {
                    const g64_h16 ak = g64_frag_p(pkt + ki * 16 * AP + sk * 16);
#pragma unroll
                    for (int j = 0; j < SVT; ++j) St[ki * SVT + j] = g64_mma(ak, bv[j], St[ki * SVT + j]);
                }
            }
        }
        g64_lds_barrier();   // (4)
    }

#pragma unroll
    for (int t = 0; t < NST; ++t)
#pragma unroll
        for (int e = 0; e < 8; ++e) G64_SF(t, e) = St[t][e];
    g64_lds_barrier();
    {
        const int k0 = tid >> 4, v4 = (tid & 15) * 4;
        for (int u = 0; u < KD / 16; ++u) {
            const int kk = k0 + 16 * u;
            *reinterpret_cast<g64_f4*>(state + (size_t) kk * st_row + (size_t) vh * HDIM + v0 + v4) =
                g64_f4{F[v4 + 0][kk], F[v4 + 1][kk], F[v4 + 2][kk], F[v4 + 3][kk]};
        }
    }
#undef G64_KT
#undef G64_VT
#undef G64_SF
#else
    (void) state; (void) h; (void) gcs; (void) beta; (void) Amat; (void) o_raw; (void) T;
    __builtin_trap();
#endif
}

template <int HV, int HDIM>
__global__ void __launch_bounds__(HDIM) gdn64_out_norm16_kernel(
    const float* __restrict__ z, const float* __restrict__ gamma, float eps,
    const _Float16* __restrict__ o_raw, uint16_t* __restrict__ y16, int64_t n_rows, int64_t ld16) {
    __shared__ float wsum[4];
    const int col = threadIdx.x;
    const float g_col = gamma[col];
    for (int64_t row = blockIdx.x; row < n_rows; row += gridDim.x) {
        const int64_t t = row / HV;
        const int head = (int) (row - t * HV);
        const float oc = (float) o_raw[row * HDIM + col];
        float sp = oc * oc;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sp += __shfl_xor_sync(0xffffffffu, sp, o);
        if ((col & 31) == 0) wsum[col >> 5] = sp;
        __syncthreads();
        const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
        const float zv = z[row * HDIM + col];
        const float sig = 1.0f / (1.0f + __expf(-zv));
        const float v = oc * rsqrtf(ss / (float) HDIM + eps) * g_col * sig;
        y16[t * ld16 + (int64_t) head * HDIM + col] = __builtin_bit_cast(uint16_t, (_Float16) v);
    }
}

}  // namespace strata::prefill::gdn64
#endif  // __HIPCC__
