// src/ik2/ik2_rdna.inc - maya-ik2's kernels for AMD's matrix cores (RDNA 3 / 3.5 gfx11, RDNA 4 gfx12, wave32), the
// paths where the CUDA kernels' mma.sync has no AMD instruction to map to (ik2_kernels.cu includes this inside
// ik2::k; the interface is in ik2_kernels.cuh).  The products: maya::kernels::wmma_f16 (16 x 16 x 16, F16 in, F32
// sums; include/strata/kernels/rdna_wmma.hpp).  Every sum runs in a fixed order, so a GPU's answers repeat; they are
// not the CUDA kernels' bits (another order of the same sums).
//
// The prompt's routed experts: a layer's experts over a chunk in three launches, straight from their blocks (NVFP4 or
// Q8_0, made FP16 in shared memory - exact: a code times its scale is an FP16), instead of a decode to FP16 and two
// BLAS products an expert.  The rows (a token's pick each) lie grouped by expert, in expert order; a tile is up to 32
// rows of one expert.  gate / up: a block 64 rows of gate and the same 64 of up against a tile's rows, SwiGLU in the
// registers (a lane holds a row's gate and up); down: 128 rows of down.  Then each token's picks summed in expert
// order (the order the CUDA path adds them in).
// (AMD builds only: ik2_kernels.cu includes it under STRATA_USE_HIP, after rdna_wmma.hpp)

namespace {
constexpr int kRmBM = 32, kRmBN = 128, kRmBK = 64, kRmLd = kRmBK + 8;   // (row pad: Xs/Ws banks)

#if defined(MAYA_RDNA_WMMA)
__device__ __forceinline__ maya::kernels::wmma_h16 rm_frag(const uint16_t* p) {
    union {
        uint4 u[2];
        maya::kernels::wmma_h16 v;
    } f;
    f.u[0] = *(const uint4*) p, f.u[1] = *(const uint4*) (p + 8);
    return f.v;
}

__device__ __forceinline__ int8_t rm_iq4nl_byte(uint32_t nib) {
    const uint32_t lo = __byte_perm(0xbfad9881u, 0xf6eaddcfu, nib & 7u);
    const uint32_t hi = __byte_perm(0x26190d01u, 0x71594535u, nib & 7u);
    return (int8_t) (uint8_t) ((nib & 8u) ? hi : lo);
}

__device__ __forceinline__ uint32_t rm_pack_f2_h2(float a, float b) {
    return (uint32_t) f2h(a) | ((uint32_t) f2h(b) << 16);
}
#endif

// Coalesced W loader + LDS transpose path (kRmBM=32, low-VGPR 1-bf-at-a-time, lds_sync()) covering NVFP4/Q8_0/IQ4_XS/Q5_K/Q6_K
template <int TY>
__device__ __forceinline__ void rm_load_w(const uint8_t* row, int ks, uint32_t (&w)[17]) {
    if constexpr (TY == kNVFP4) {
        const uint32_t* p = (const uint32_t*) (row + (size_t) ks * 36);
#pragma unroll
        for (int i = 0; i < 9; ++i) w[i] = __ldg(p + i);
    } else if constexpr (TY == kQ8_0) {
        const uint32_t* p = (const uint32_t*) (row + (size_t) ks * 68);
#pragma unroll
        for (int i = 0; i < 17; ++i) w[i] = __ldg(p + i);
    }
}

template <int TY>
__device__ __forceinline__ void rm_store_w(const uint8_t* row, int ks, const uint32_t (&w)[17], uint16_t* dst) {
    uint4* d4 = (uint4*) dst;
    if constexpr (TY == kNVFP4) {
#pragma unroll
        for (int sb = 0; sb < 4; ++sb) {
            const uint32_t sc = ue4m3_h2((w[0] >> (8 * sb)) & 0xFFu);
            const uint32_t w0 = w[1 + 2 * sb], w1 = w[2 + 2 * sb];
            d4[2 * sb + 0] = make_uint4(nv_pair_h2(w0, sc), nv_pair_h2(w0 >> 16, sc),
                                        nv_pair_h2(w1, sc), nv_pair_h2(w1 >> 16, sc));
            d4[2 * sb + 1] = make_uint4(nv_pair_h2(w0 >> 4, sc), nv_pair_h2(w0 >> 20, sc),
                                        nv_pair_h2(w1 >> 4, sc), nv_pair_h2(w1 >> 20, sc));
        }
    } else if constexpr (TY == kQ8_0) {
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            const int o0 = 34 * b;
            const uint32_t d = (w[o0 >> 2] >> ((o0 & 2) * 8)) & 0xFFFFu;
            const uint32_t sc = d | (d << 16);
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                uint32_t u[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int o = o0 + 2 + 2 * (4 * q + i);
                    u[i] = q8_h2((w[o >> 2] >> ((o & 2) * 8)) & 0xFFFFu, sc);
                }
                d4[4 * b + q] = make_uint4(u[0], u[1], u[2], u[3]);
            }
        }
    }
}

template <int TY, bool GU>
__global__ void __launch_bounds__(128) experts_rdna_kernel(const uint8_t* const* __restrict__ eptr,
                                                           const int4* __restrict__ tiles, size_t off, size_t rb,
                                                           const uint16_t* __restrict__ x16, int K, int F, int C,
                                                           const float* __restrict__ sg, const float* __restrict__ su,
                                                           float gcap, float ucap, uint16_t* __restrict__ h16,
                                                           float* __restrict__ y32) {
#if defined(MAYA_RDNA_WMMA)
    using namespace maya::kernels;
    __shared__ __align__(16) uint16_t Xs[kRmBM * kRmLd];
    __shared__ __align__(16) uint16_t Ws[kRmBN * kRmLd];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, mh = warp & 1, nh = warp >> 1;
    const int4 tl = tiles[blockIdx.y];
    const int row0 = tl.y, nrows = tl.z;
    const uint8_t* blob = eptr[tl.x];
    const uint8_t* wrow;
    if constexpr (GU) {
        const int r0 = blockIdx.x * 64;
        wrow = blob + (tid < 64 ? 0 : off) + (size_t) (r0 + (tid & 63)) * rb;
    } else {
        wrow = blob + off + (size_t) (blockIdx.x * 128 + tid) * rb;
    }
    const int xr = tid >> 2, xc = (tid & 3) * 16;
    const bool xok = xr < nrows;
    const uint4* xsrc = (const uint4*) (x16 + (size_t) (row0 + (xok ? xr : 0)) * K + xc);
    const int nk = K / kRmBK;
    uint32_t w[17];
    uint4 xa, xb;
    if constexpr (TY == kNVFP4 || TY == kQ8_0) rm_load_w<TY>(wrow, 0, w);
    xa = xok ? xsrc[0] : make_uint4(0u, 0u, 0u, 0u);
    xb = xok ? xsrc[1] : make_uint4(0u, 0u, 0u, 0u);
    wmma_f8 acc[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[j] = wmma_f8{};
    for (int ks = 0; ks < nk; ++ks) {
        lds_sync();
        *(uint4*) (Xs + xr * kRmLd + xc) = xa;
        *(uint4*) (Xs + xr * kRmLd + xc + 8) = xb;
        if constexpr (TY == kNVFP4 || TY == kQ8_0) {
            rm_store_w<TY>(wrow, ks, w, Ws + tid * kRmLd);
        } else if constexpr (TY == kIQ4_XS) {
            const uint8_t* bl = wrow + (size_t) (ks >> 2) * 136;
            const uint32_t h = __ldg((const uint32_t*) bl);
            const uint32_t sl = __ldg((const uint32_t*) (bl + 4));
            const float d = half_bits_to_float((uint16_t) (h & 0xFFFFu));
            const int ib0 = 2 * (ks & 3);
            uint4* d4 = (uint4*) (Ws + tid * kRmLd);
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int ib = ib0 + half;
                const int ls = (int) ((sl >> (4 * ib)) & 0xFu) | (int) (((h >> (16 + 2 * ib)) & 3u) << 4);
                const float dl = d * (float) (ls - 32);
                const uint32_t* qp = (const uint32_t*) (bl + 8 + 16 * ib);
                uint32_t lo_h[8], hi_h[8];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t qw = __ldg(qp + i);
                    lo_h[2 * i + 0] = rm_pack_f2_h2(dl * (float) rm_iq4nl_byte(qw), dl * (float) rm_iq4nl_byte(qw >> 8));
                    lo_h[2 * i + 1] = rm_pack_f2_h2(dl * (float) rm_iq4nl_byte(qw >> 16), dl * (float) rm_iq4nl_byte(qw >> 24));
                    hi_h[2 * i + 0] = rm_pack_f2_h2(dl * (float) rm_iq4nl_byte(qw >> 4), dl * (float) rm_iq4nl_byte(qw >> 12));
                    hi_h[2 * i + 1] = rm_pack_f2_h2(dl * (float) rm_iq4nl_byte(qw >> 20), dl * (float) rm_iq4nl_byte(qw >> 28));
                }
                d4[4 * half + 0] = make_uint4(lo_h[0], lo_h[1], lo_h[2], lo_h[3]);
                d4[4 * half + 1] = make_uint4(lo_h[4], lo_h[5], lo_h[6], lo_h[7]);
                d4[4 * half + 2] = make_uint4(hi_h[0], hi_h[1], hi_h[2], hi_h[3]);
                d4[4 * half + 3] = make_uint4(hi_h[4], hi_h[5], hi_h[6], hi_h[7]);
            }
        } else if constexpr (TY == kQ5_K) {
            const uint8_t* bl = wrow + (size_t) (ks >> 2) * 176;
            const uint16_t* bh = (const uint16_t*) bl;
            const float d = half_bits_to_float(__ldg(bh));
            const float mn = half_bits_to_float(__ldg(bh + 1));
            const uint8_t* sc_ptr = bl + 4;
            const int j64 = ks & 3;
            uint4* d4 = (uint4*) (Ws + tid * kRmLd);
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int is = 2 * j64 + half;
                int sc, m;
                if (is < 4) sc = sc_ptr[is] & 63, m = sc_ptr[is + 4] & 63;
                else sc = (sc_ptr[is + 4] & 0xF) | ((sc_ptr[is - 4] >> 6) << 4), m = (sc_ptr[is + 4] >> 4) | ((sc_ptr[is] >> 6) << 4);
                const float dl = d * (float) sc, ml = mn * (float) m;
                const uint8_t* qh_p = bl + 16;
                const uint8_t* qs_p = bl + 48 + 32 * j64;
                const int bit = 2 * j64 + half;
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    uint32_t u[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const int l = 8 * q + 2 * i;
                        const uint8_t lo0 = __ldg(qs_p + l), lo1 = __ldg(qs_p + l + 1);
                        const int v0 = (half ? (lo0 >> 4) : (lo0 & 0xF)) + (((__ldg(qh_p + l) >> bit) & 1) ? 16 : 0);
                        const int v1 = (half ? (lo1 >> 4) : (lo1 & 0xF)) + (((__ldg(qh_p + l + 1) >> bit) & 1) ? 16 : 0);
                        u[i] = rm_pack_f2_h2(dl * (float) v0 - ml, dl * (float) v1 - ml);
                    }
                    d4[4 * half + q] = make_uint4(u[0], u[1], u[2], u[3]);
                }
            }
        } else if constexpr (TY == kQ6_K) {
            const uint8_t* bl = wrow + (size_t) (ks >> 2) * 210;
            const float d = half_bits_to_float((uint16_t) (__ldg(bl + 208) | ((uint16_t) __ldg(bl + 209) << 8)));
            const int sub64 = ks & 3, n = sub64 >> 1, qd_base = (sub64 & 1) * 2;
            const int8_t* sc = (const int8_t*) bl + 192 + n * 8;
            const uint8_t* ql_base = bl + n * 64, *qh_base = bl + 128 + n * 32;
            uint4* d4 = (uint4*) (Ws + tid * kRmLd);
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int qd = qd_base + half, sh = 2 * qd;
                const uint8_t* ql = ql_base + ((qd & 1) ? 32 : 0);
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float d_sc = d * (float) sc[(q >> 1) + 2 * qd];
                    uint32_t u[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const int l = 8 * q + 2 * i;
                        const uint8_t lo0 = __ldg(ql + l), lo1 = __ldg(ql + l + 1);
                        const uint8_t qh0 = __ldg(qh_base + l), qh1 = __ldg(qh_base + l + 1);
                        const int n0 = qd >= 2 ? (lo0 >> 4) : (lo0 & 0xF);
                        const int n1 = qd >= 2 ? (lo1 >> 4) : (lo1 & 0xF);
                        const int q0 = (int) (n0 | (((qh0 >> sh) & 3) << 4)) - 32;
                        const int q1 = (int) (n1 | (((qh1 >> sh) & 3) << 4)) - 32;
                        u[i] = rm_pack_f2_h2(d_sc * (float) q0, d_sc * (float) q1);
                    }
                    d4[4 * half + q] = make_uint4(u[0], u[1], u[2], u[3]);
                }
            }
        }
        lds_sync();
        if (ks + 1 < nk) {
            if constexpr (TY == kNVFP4 || TY == kQ8_0) rm_load_w<TY>(wrow, ks + 1, w);
            xa = xok ? xsrc[(ks + 1) * (kRmBK / 8)] : make_uint4(0u, 0u, 0u, 0u);
            xb = xok ? xsrc[(ks + 1) * (kRmBK / 8) + 1] : make_uint4(0u, 0u, 0u, 0u);
        }
#pragma unroll
        for (int kk = 0; kk < kRmBK / 16; ++kk) {
            const wmma_h16 af = rm_frag(Xs + (16 * mh + (lane & 15)) * kRmLd + kk * 16);
            if constexpr (GU) {
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const wmma_h16 bg = rm_frag(Ws + (32 * nh + 16 * j + (lane & 15)) * kRmLd + kk * 16);
                    acc[j] = wmma_f16(af, bg, acc[j]);
                    const wmma_h16 bu = rm_frag(Ws + (64 + 32 * nh + 16 * j + (lane & 15)) * kRmLd + kk * 16);
                    acc[j + 2] = wmma_f16(af, bu, acc[j + 2]);
                }
            } else {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const wmma_h16 bf = rm_frag(Ws + (64 * nh + 16 * j + (lane & 15)) * kRmLd + kk * 16);
                    acc[j] = wmma_f16(af, bf, acc[j]);
                }
            }
        }
    }
    const int hi = lane >> 4;
    if constexpr (GU) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int col = blockIdx.x * 64 + 32 * nh + 16 * j + (lane & 15);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int m = 16 * mh + wmma_row(i, hi);
                if (m >= nrows) continue;
                const int r = row0 + m;
                const float g = acc[j][i] * sg[r], u = acc[j + 2][i] * su[r];
                h16[(size_t) r * F + col] =
                    f2h(gcap * tanhf(g / gcap) * (1.0f / (1.0f + expf(-g))) * ucap * tanhf(u / ucap));
            }
        }
    } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int col = blockIdx.x * 128 + 64 * nh + 16 * j + (lane & 15);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int m = 16 * mh + wmma_row(i, hi);
                if (m < nrows) y32[(size_t) (row0 + m) * C + col] = acc[j][i];
            }
        }
    }
#else
    __trap();
#endif
}

// Register-direct (ZERO Ws LDS, 4.6 KiB Xs only, 4 independent warps nh=0..3, 2 M-halves mh=0..1 reusing decoded B,
// hi=0/1 split-load + __shfl_xor(16), ks+1 prefetch, lds_sync()) for kNVFP4 & kQ8_0 (kRmBM=32).
template <int TY, bool GU>
__global__ void __launch_bounds__(128, 8) experts_rdna_reg32_kernel(
    const uint8_t* const* __restrict__ eptr, const int4* __restrict__ tiles, size_t off, size_t rb,
    const uint16_t* __restrict__ x16, int K, int F, int C, const float* __restrict__ sg,
    const float* __restrict__ su, float gcap, float ucap, uint16_t* __restrict__ h16, float* __restrict__ y32) {
#if defined(MAYA_RDNA_WMMA)
    using namespace maya::kernels;
    __shared__ __align__(16) uint16_t Xs[kRmBM * kRmLd];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, ln = lane & 15, hi = lane >> 4;
    const int4 tl = tiles[blockIdx.y];
    const int row0 = tl.y, nrows = tl.z;
    const uint8_t* blob = eptr[tl.x];
    const uint8_t* w0_row;
    const uint8_t* w1_row;
    if constexpr (GU) {
        const int r = blockIdx.x * 64 + 16 * warp + ln;
        w0_row = blob + (size_t) r * rb;
        w1_row = blob + off + (size_t) r * rb;
    } else {
        const int r = blockIdx.x * 128 + 32 * warp + ln;
        w0_row = blob + off + (size_t) r * rb;
        w1_row = blob + off + (size_t) (r + 16) * rb;
    }
    const int xr = tid >> 2, xc = (tid & 3) * 16;
    const bool xok = xr < nrows;
    const uint4* xsrc = (const uint4*) (x16 + (size_t) (row0 + (xok ? xr : 0)) * K + xc);
    const int nk = K / kRmBK;
    uint4 xa = xok ? xsrc[0] : make_uint4(0u, 0u, 0u, 0u);
    uint4 xb = xok ? xsrc[1] : make_uint4(0u, 0u, 0u, 0u);
    wmma_f8 acc0_0 = wmma_f8{}, acc0_1 = wmma_f8{};
    wmma_f8 acc1_0 = wmma_f8{}, acc1_1 = wmma_f8{};
    const bool m1_on = nrows > 16;

    if constexpr (TY == kNVFP4) {
        auto ld_nv = [hi](const uint8_t* row, int ks, uint32_t (&d)[5]) {
            const uint32_t* p = (const uint32_t*) (row + (size_t) ks * 36);
            if (!hi) {
                d[0] = __ldg(p + 0); d[1] = __ldg(p + 1); d[2] = __ldg(p + 2); d[3] = __ldg(p + 3); d[4] = __ldg(p + 4);
            } else {
                d[0] = 0u; d[1] = __ldg(p + 5); d[2] = __ldg(p + 6); d[3] = __ldg(p + 7); d[4] = __ldg(p + 8);
            }
        };
        auto run_nv = [&](const uint32_t (&d)[5], wmma_f8& a0, wmma_f8& a1) {
            const uint32_t sc4 = __shfl_sync(0xffffffffu, d[0], ln);
            const uint32_t d1_a = d[1], d2_a = d[2], d3_a = d[3], d4_a = d[4];
            const uint32_t o1 = __shfl_xor_sync(0xffffffffu, d1_a, 16);
            const uint32_t o2 = __shfl_xor_sync(0xffffffffu, d2_a, 16);
            const uint32_t o3 = __shfl_xor_sync(0xffffffffu, d3_a, 16);
            const uint32_t o4 = __shfl_xor_sync(0xffffffffu, d4_a, 16);
            const uint32_t w0s[4] = {hi ? o1 : d1_a, hi ? o3 : d3_a, hi ? d1_a : o1, hi ? d3_a : o3};
            const uint32_t w1s[4] = {hi ? o2 : d2_a, hi ? o4 : d4_a, hi ? d2_a : o2, hi ? d4_a : o4};
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const uint32_t sc = ue4m3_h2((sc4 >> (8 * kk)) & 0xFFu);
                const uint32_t w0 = w0s[kk], w1 = w1s[kk];
                union { uint32_t u[8]; wmma_h16 v; } b;
                b.u[0] = nv_pair_h2(w0, sc);       b.u[1] = nv_pair_h2(w0 >> 16, sc);
                b.u[2] = nv_pair_h2(w1, sc);       b.u[3] = nv_pair_h2(w1 >> 16, sc);
                b.u[4] = nv_pair_h2(w0 >> 4, sc);  b.u[5] = nv_pair_h2(w0 >> 20, sc);
                b.u[6] = nv_pair_h2(w1 >> 4, sc);  b.u[7] = nv_pair_h2(w1 >> 20, sc);
                a0 = wmma_f16(rm_frag(Xs + ln * kRmLd + kk * 16), b.v, a0);
                if (m1_on) a1 = wmma_f16(rm_frag(Xs + (16 + ln) * kRmLd + kk * 16), b.v, a1);
            }
        };
        uint32_t cur0[5], cur1[5];
        ld_nv(w0_row, 0, cur0);
        for (int ks = 0; ks < nk; ++ks) {
            lds_sync();
            *(uint4*) (Xs + xr * kRmLd + xc) = xa;
            *(uint4*) (Xs + xr * kRmLd + xc + 8) = xb;
            lds_sync();
            ld_nv(w1_row, ks, cur1);
            if (ks + 1 < nk) {
                xa = xok ? xsrc[(ks + 1) * (kRmBK / 8)] : make_uint4(0u, 0u, 0u, 0u);
                xb = xok ? xsrc[(ks + 1) * (kRmBK / 8) + 1] : make_uint4(0u, 0u, 0u, 0u);
            }
            run_nv(cur0, acc0_0, acc1_0);
            if (ks + 1 < nk) ld_nv(w0_row, ks + 1, cur0);
            run_nv(cur1, acc0_1, acc1_1);
        }
    } else if constexpr (TY == kQ8_0) {
        // hi=0 loads blk 0 (bytes 0..33), hi=1 loads blk 1 (bytes 34..67) via 17 uint16_t loads
        auto ld_q8 = [hi](const uint8_t* row, int ks, uint16_t (&h)[17]) {
            const uint16_t* p = (const uint16_t*) (row + (size_t) ks * 68 + (hi ? 34 : 0));
#pragma unroll
            for (int i = 0; i < 17; ++i) h[i] = __ldg(p + i);
        };
        auto run_q8 = [&](const uint16_t (&h)[17], wmma_f8& a0, wmma_f8& a1) {
            uint16_t o[17];
#pragma unroll
            for (int i = 0; i < 17; ++i) o[i] = (uint16_t) __shfl_xor_sync(0xffffffffu, (uint32_t) h[i], 16);
#pragma unroll
            for (int b_idx = 0; b_idx < 2; ++b_idx) {
                const bool use_other = ((bool) hi) != (bool) b_idx;
                const uint32_t d = (uint32_t) (use_other ? o[0] : h[0]);
                const uint32_t sc = d | (d << 16);
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    union { uint32_t u[8]; wmma_h16 v; } b;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const uint32_t pair = (uint32_t) (use_other ? o[1 + 8 * half + i] : h[1 + 8 * half + i]);
                        b.u[i] = q8_h2(pair, sc);
                    }
                    const int kk = 2 * b_idx + half;
                    a0 = wmma_f16(rm_frag(Xs + ln * kRmLd + kk * 16), b.v, a0);
                    if (m1_on) a1 = wmma_f16(rm_frag(Xs + (16 + ln) * kRmLd + kk * 16), b.v, a1);
                }
            }
        };
        uint16_t cur0[17], cur1[17];
        ld_q8(w0_row, 0, cur0);
        for (int ks = 0; ks < nk; ++ks) {
            lds_sync();
            *(uint4*) (Xs + xr * kRmLd + xc) = xa;
            *(uint4*) (Xs + xr * kRmLd + xc + 8) = xb;
            lds_sync();
            ld_q8(w1_row, ks, cur1);
            if (ks + 1 < nk) {
                xa = xok ? xsrc[(ks + 1) * (kRmBK / 8)] : make_uint4(0u, 0u, 0u, 0u);
                xb = xok ? xsrc[(ks + 1) * (kRmBK / 8) + 1] : make_uint4(0u, 0u, 0u, 0u);
            }
            run_q8(cur0, acc0_0, acc1_0);
            if (ks + 1 < nk) ld_q8(w0_row, ks + 1, cur0);
            run_q8(cur1, acc0_1, acc1_1);
        }
    }

    if constexpr (GU) {
        const int col = blockIdx.x * 64 + 16 * warp + ln;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m0 = wmma_row(i, hi);
            if (m0 < nrows) {
                const int r = row0 + m0;
                const float g = acc0_0[i] * sg[r], u = acc0_1[i] * su[r];
                h16[(size_t) r * F + col] =
                    f2h(gcap * tanhf(g / gcap) * (1.0f / (1.0f + expf(-g))) * ucap * tanhf(u / ucap));
            }
            if (m1_on) {
                const int m1 = 16 + m0;
                if (m1 < nrows) {
                    const int r = row0 + m1;
                    const float g = acc1_0[i] * sg[r], u = acc1_1[i] * su[r];
                    h16[(size_t) r * F + col] =
                        f2h(gcap * tanhf(g / gcap) * (1.0f / (1.0f + expf(-g))) * ucap * tanhf(u / ucap));
                }
            }
        }
    } else {
        const int col0 = blockIdx.x * 128 + 32 * warp + ln;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m0 = wmma_row(i, hi);
            if (m0 < nrows) {
                y32[(size_t) (row0 + m0) * C + col0] = acc0_0[i];
                y32[(size_t) (row0 + m0) * C + col0 + 16] = acc0_1[i];
            }
            if (m1_on) {
                const int m1 = 16 + m0;
                if (m1 < nrows) {
                    y32[(size_t) (row0 + m1) * C + col0] = acc1_0[i];
                    y32[(size_t) (row0 + m1) * C + col0 + 16] = acc1_1[i];
                }
            }
        }
    }
#else
    __trap();
#endif
}

// out [T][C] = sum of a token's picks' wtr[row] y[row], in row order (= expert order); a block a token
__global__ void moe_rows_combine_kernel(const float* __restrict__ y, const int* __restrict__ inv,
                                        const float* __restrict__ wtr, int K, int C, float* __restrict__ out) {
    const int t = blockIdx.x;
    int r[16];
    const int kk = K < 16 ? K : 16;
    for (int k = 0; k < kk; ++k) {
        int v = inv[(size_t) t * K + k], j = k;
        while (j > 0 && r[j - 1] > v) r[j] = r[j - 1], --j;
        r[j] = v;
    }
    for (int c4 = threadIdx.x; c4 < C / 4; c4 += blockDim.x) {
        float4 a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int k = 0; k < kk; ++k) {
            const float w = wtr[r[k]];
            const float4 v = ((const float4*) (y + (size_t) r[k] * C))[c4];
            a.x = fmaf(w, v.x, a.x), a.y = fmaf(w, v.y, a.y), a.z = fmaf(w, v.z, a.z), a.w = fmaf(w, v.w, a.w);
        }
        ((float4*) (out + (size_t) t * C))[c4] = a;
    }
}

#if defined(MAYA_RDNA_WMMA)
// The lane exchange of attn_flash_rdna_kernel's softmax reductions below: register DPP (row_xor) on gfx1151 wave32
// instead of the LDS ds_bpermute round trip - the port of strix-halo-engine-lab 28c5122 (P4).  The exchange names
// DppExchange: this build defines no STRIX_DPP_REDUCE, so the default policy would compile the shuffle form here.
// An exchange of distance 1..8 keeps every lane inside its 16-lane DPP row, so xor32 and __shfl_xor_sync agree bit
// for bit; the header falls back to __shfl_xor(v, D, 32) on wave64, on other ISAs and on the host pass.
template <unsigned D>
__device__ __forceinline__ float rdna_lane_xor(float x) {
    return strix::hip_wave32_dpp::xor32<D, strix::hip_wave32_dpp::DppExchange>(x);
}
#endif

// The prompt's fused attention (attn_flash_f16_kernel's job and outputs: a split's unnormalised rows and (max, sum),
// merged with the sink by attn_flash_combine_kernel) on the matrix cores.  A block: 64 queries (4 warps x 16) of one
// head against a split of its keys in tiles of 32; S = Q K^T (Q in the registers, K as it lies), the online softmax
// in the log2 domain on S's layout (a lane: 8 query rows x one key a 16-key column; the relative bias read where it
// lies), P through the warp's own shared memory into the A layout, O += P V from V stored transposed.  24 KB of
// shared memory a block, so that several blocks share a CU (64 keys a tile with the bias in shared memory: 54 KB,
// one block a CU, 1.3x slower).
__device__ __forceinline__ uint4 q4x8_h8(uint32_t w, float sc) {
    return make_uint4(
        ((uint32_t) f2h((float) ((int) (w & 0xFu) - 8) * sc)) |
            ((uint32_t) f2h((float) ((int) ((w >> 4) & 0xFu) - 8) * sc) << 16),
        ((uint32_t) f2h((float) ((int) ((w >> 8) & 0xFu) - 8) * sc)) |
            ((uint32_t) f2h((float) ((int) ((w >> 12) & 0xFu) - 8) * sc) << 16),
        ((uint32_t) f2h((float) ((int) ((w >> 16) & 0xFu) - 8) * sc)) |
            ((uint32_t) f2h((float) ((int) ((w >> 20) & 0xFu) - 8) * sc) << 16),
        ((uint32_t) f2h((float) ((int) ((w >> 24) & 0xFu) - 8) * sc)) |
            ((uint32_t) f2h((float) ((int) ((w >> 28) & 0xFu) - 8) * sc) << 16));
}

constexpr int kRfNW = 4, kRfBN = 32, kRfLd = kFaD + 8, kRfVld = kRfBN + 8;
template <class KVT, bool Q4 = false>
__global__ void __launch_bounds__(kRfNW * 32)
attn_flash_rdna_kernel(const uint16_t* __restrict__ q16, int q_ld, const KVT* __restrict__ kc,
                       const KVT* __restrict__ vc, int kv_cap, int H, int KV, int Tq, int qpos0, float qk_scale,
                       const float* __restrict__ bias, int extent, int window, int n_split, float* __restrict__ o_part,
                       float2* __restrict__ ml_part, const uint16_t* __restrict__ ksc4 = nullptr,
                       const uint16_t* __restrict__ vsc4 = nullptr) {
#if defined(MAYA_RDNA_WMMA)
    using namespace maya::kernels;
    __shared__ __align__(16) uint16_t Ks[kRfBN * kRfLd];          // [key][dim]
    __shared__ __align__(16) uint16_t Vt[kFaD * kRfVld];          // [dim][key]
    __shared__ __align__(16) uint16_t Pss[kRfNW * 16 * kRfVld];   // each warp's P [16][key]
    constexpr bool F8 = sizeof(KVT) == 1;
    const int tid = threadIdx.x, warp = tid >> 5, hi = (tid & 31) >> 4, ln = tid & 15;
    uint16_t* Ps = Pss + warp * 16 * kRfVld;
    const int h = blockIdx.y, split = blockIdx.z, g = h / (H / KV), KD = KV * kFaD;
    constexpr int BM = 16 * kRfNW;
    // (the tiles are the CUDA kernel's 64-key ones cut in two: the same keys, so attn_flash_splits' counts hold)
    const int i0 = blockIdx.x * BM, i_last = min(Tq, i0 + BM) - 1;
    const int k_hi = qpos0 + i_last + 1, k_lo = max(0, qpos0 + i0 - window + 1);
    const int n_tiles = (k_hi - k_lo + kRfBN - 1) / kRfBN;
    const int per = (n_tiles + n_split - 1) / n_split;
    const int t0 = min(n_tiles, split * per), t1 = min(n_tiles, t0 + per);
    const int wi = i0 + warp * 16;
    wmma_h16 qf[kFaD / 16];   // (the lane's query row wi + ln, its 128 dims)
    {
        const int iq = wi + ln;
        const uint16_t* qr = q16 + (size_t) (iq < Tq ? iq : 0) * q_ld + (size_t) h * kFaD;
#pragma unroll
        for (int kk = 0; kk < kFaD / 16; ++kk) qf[kk] = iq < Tq ? rm_frag(qr + kk * 16) : wmma_h16{};
    }
    wmma_f8 o[kFaD / 16];
#pragma unroll
    for (int j = 0; j < kFaD / 16; ++j) o[j] = wmma_f8{};
    float mx[8], ls[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) mx[i] = -INFINITY, ls[i] = 0.0f;
    const float sc = qk_scale * kLog2e;
    // A tile's values: K by (key c / 16, 8 dims from 8 (c % 16)), V by a pair of keys (tid % 16) x 16 dims (tid / 16),
    // so that the transposed V goes in as words, a half-warp a row's 16 words.
    using Raw = typename std::conditional<Q4, uint32_t, typename std::conditional<F8, uint2, uint4>::type>::type;
    Raw zr;
    std::memset(&zr, 0, sizeof zr);
    const int vp = tid & 15, vg = tid >> 4;
    const int KD4 = KV * 64, SC4 = KV * 4;
    auto h8 = [&](const Raw& r) -> uint4 {
        if constexpr (Q4) return make_uint4(0u, 0u, 0u, 0u);
        else if constexpr (F8) return e4m3x8_h8(r);
        else return r;
    };
    for (int t = t0; t < t1; ++t) {
        const int kt = k_lo + t * kRfBN;
        lds_sync();   // (the previous tile's reads done)
#pragma unroll
        for (int it = 0; it < (kRfBN * kFaD / 8) / (kRfNW * 32); ++it) {
            const int c = it * kRfNW * 32 + tid, row = c >> 4, col = (c & 15) * 8, kp = kt + row;
            const bool ok = kp < k_hi;
            const int pr = ok ? (kv_cap > 0 ? kp % kv_cap : kp) : 0;
            if constexpr (Q4) {
                const uint32_t w = ok ? *(const uint32_t*) (kc + (size_t) pr * KD4 + (size_t) g * 64 + (col >> 1)) : 0x88888888u;
                const float ksc = ok ? h2f(ksc4[(size_t) pr * SC4 + (size_t) g * 4 + (col >> 5)]) : 0.0f;
                *(uint4*) (Ks + row * kRfLd + col) = q4x8_h8(w, ksc);
            } else {
                *(uint4*) (Ks + row * kRfLd + col) = h8(ok ? *(const Raw*) (kc + (size_t) pr * KD + (size_t) g * kFaD + col) : zr);
            }
        }
        {
            Raw vr[2][2];
            float vsc[2] = {0.0f, 0.0f};
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int kp = kt + 2 * vp + j;
                const bool ok = kp < k_hi;
                const int pr = ok ? (kv_cap > 0 ? kp % kv_cap : kp) : 0;
                if constexpr (Q4) {
                    const KVT* src = vc + (size_t) pr * KD4 + (size_t) g * 64 + 8 * vg;
                    vr[j][0] = ok ? *(const uint32_t*) src : 0x88888888u;
                    vr[j][1] = ok ? *(const uint32_t*) (src + 4) : 0x88888888u;
                    vsc[j] = ok ? h2f(vsc4[(size_t) pr * SC4 + (size_t) g * 4 + (vg >> 1)]) : 0.0f;
                } else {
                    const KVT* src = vc + (size_t) pr * KD + (size_t) g * kFaD + 16 * vg;
                    vr[j][0] = ok ? *(const Raw*) src : zr;
                    vr[j][1] = ok ? *(const Raw*) (src + 8) : zr;
                }
            }
            uint32_t* Vt32 = (uint32_t*) Vt;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                uint4 a, b;
                if constexpr (Q4) {
                    a = q4x8_h8(vr[0][i], vsc[0]);
                    b = q4x8_h8(vr[1][i], vsc[1]);
                } else {
                    a = h8(vr[0][i]);
                    b = h8(vr[1][i]);
                }
                const uint32_t aw[4] = {a.x, a.y, a.z, a.w}, bw[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
                for (int m = 0; m < 4; ++m) {
                    const int d = 16 * vg + 8 * i + 2 * m;
                    Vt32[d * (kRfVld / 2) + vp] = __byte_perm(aw[m], bw[m], 0x5410);
                    Vt32[(d + 1) * (kRfVld / 2) + vp] = __byte_perm(aw[m], bw[m], 0x7632);
                }
            }
        }
        __syncthreads();
        // does this warp's rows see any key of the tile, and is any distance within the bias's extent?
        const bool any = !(kt > qpos0 + wi + 15 || kt + kRfBN - 1 < qpos0 + wi - window + 1) && wi < Tq;
        const bool near = qpos0 + wi - (kt + kRfBN - 1) < extent;
        if (!any) continue;
        wmma_f8 s[kRfBN / 16];
#pragma unroll
        for (int j = 0; j < kRfBN / 16; ++j) s[j] = wmma_f8{};
#pragma unroll
        for (int kk = 0; kk < kFaD / 16; ++kk)
#pragma unroll
            for (int j = 0; j < kRfBN / 16; ++j)
                s[j] = wmma_f16(qf[kk], rm_frag(Ks + (16 * j + ln) * kRfLd + kk * 16), s[j]);
        // logits (log2 units): scale, bias (the table's value at the distance, 0 out of its extent), mask; the rows'
        // new maxima, the output's rescale
        float u[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m = wmma_row(i, hi), ia = wi + m, qa = qpos0 + ia;
            const float* brow = bias + ((size_t) (ia < Tq ? ia : 0) * H + h) * extent;
            float mxi = -INFINITY;
#pragma unroll
            for (int j = 0; j < kRfBN / 16; ++j) {
                const int kp = kt + 16 * j + ln, dist = qa - kp;
                float v = s[j][i] * sc;
                if (near && ia < Tq && dist >= 0 && dist < extent) v += brow[dist] * kLog2e;
                v = (dist < 0 || kp < qa - window + 1 || ia >= Tq) ? -INFINITY : v;
                s[j][i] = v;
                mxi = fmaxf(mxi, v);
            }
            mxi = fmaxf(mxi, rdna_lane_xor<1>(mxi));
            mxi = fmaxf(mxi, rdna_lane_xor<2>(mxi));
            mxi = fmaxf(mxi, rdna_lane_xor<4>(mxi));
            mxi = fmaxf(mxi, rdna_lane_xor<8>(mxi));
            const float mn = fmaxf(mx[i], mxi);
            const float cf = mn == -INFINITY ? 1.0f : exp2f(mx[i] - mn);
            u[i] = mn == -INFINITY ? 0.0f : mn;
            mx[i] = mn;
            // the rescale stays unconditional (every row times cf, which is exactly 1.0f where no maximum moved):
            // a branch to SKIP it - per-row, or the wave-uniform __any form of strix-halo-engine-lab 28c5122 (P4) -
            // re-cuts the blocks of the logits above and moves them by a ulp (on long prompts the very row maxima
            // shift), so the skip is not bit-identical for THIS kernel on this compiler.  Proven bitwise with the
            // attn_flash dumps of the five ik2_kernels_test shapes (gfx1151): the DPP exchange and a deferred
            // unbranched rescale both repeat the base's bits, every branch form (skipping anymoved rows) does not.
            ls[i] *= cf;
#pragma unroll
            for (int j = 0; j < kFaD / 16; ++j) o[j][i] *= cf;
        }
#pragma unroll
        for (int j = 0; j < kRfBN / 16; ++j)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float p = exp2f(s[j][i] - u[i]);
                ls[i] += p;
                Ps[wmma_row(i, hi) * kRfVld + 16 * j + ln] = f2h(p);
            }
        __syncwarp();
#pragma unroll
        for (int kk = 0; kk < kRfBN / 16; ++kk) {
            const wmma_h16 a = rm_frag(Ps + ln * kRfVld + kk * 16);
#pragma unroll
            for (int j = 0; j < kFaD / 16; ++j) o[j] = wmma_f16(a, rm_frag(Vt + (16 * j + ln) * kRfVld + kk * 16), o[j]);
        }
    }
    // the row sums exchanged on the same register DPP route as the maxima (same pairing, same ascending order)
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        ls[i] += rdna_lane_xor<1>(ls[i]);
        ls[i] += rdna_lane_xor<2>(ls[i]);
        ls[i] += rdna_lane_xor<4>(ls[i]);
        ls[i] += rdna_lane_xor<8>(ls[i]);
    }
    // the split's partials: o_part [split][Tq][H][D], ml_part [split][Tq][H] = (max in log2 units, sum)
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int ia = wi + wmma_row(i, hi);
        if (ia >= Tq) continue;
        float* op = o_part + (((size_t) split * Tq + ia) * H + h) * kFaD + ln;
#pragma unroll
        for (int j = 0; j < kFaD / 16; ++j) op[16 * j] = o[j][i];
        if (ln == 0) ml_part[((size_t) split * Tq + ia) * H + h] = make_float2(mx[i], ls[i]);
    }
#else
    __trap();   // (never launched: attn_flash_available() is false without the matrix cores)
#endif
}

// an RDNA 3 / 3.5 / 4 GPU (the current one), whose matrix-core kernels this build has
bool rdna_wmma_gpu() {
    int dev = 0;
    cudaDeviceProp p{};
    if (cudaGetDevice(&dev) != cudaSuccess || cudaGetDeviceProperties(&p, dev) != cudaSuccess) return false;
    const std::string a = p.gcnArchName;
    return a.rfind("gfx11", 0) == 0 || a.rfind("gfx12", 0) == 0;
}

template <class KVT, bool Q4 = false>
void attn_flash_rdna(const uint16_t* q16, int q_ld, const KVT* kc, const KVT* vc, int kv_cap, int H, int KV, int Tq,
                     int qpos0, float qk_scale, const float* bias, int extent, int window, int n_split, float* o_part,
                     float2* ml_part, cudaStream_t s, const uint16_t* ksc4 = nullptr, const uint16_t* vsc4 = nullptr) {
    const dim3 grid((unsigned) ((Tq + 16 * kRfNW - 1) / (16 * kRfNW)), (unsigned) H, (unsigned) n_split);
    attn_flash_rdna_kernel<KVT, Q4><<<grid, kRfNW * 32, 0, s>>>(q16, q_ld, kc, vc, kv_cap, H, KV, Tq, qpos0, qk_scale,
                                                                bias, extent, window, n_split, o_part, ml_part, ksc4,
                                                                vsc4);
    check("attn_flash_rdna");
}

// y [T][ldy] = x [T][K] . W [N][K]^T in BF16 for a few tokens (TT >= T): a warp R rows, a lane 8 values a step (16
// bytes of each row and of each token's x), every token's sum in its own register, then the warp's sum.
template <int WARPS, int R, int TT>
__global__ void __launch_bounds__(WARPS * 32)
gemm_bf16_cols_kernel(const uint16_t* __restrict__ W, int N, int K, const uint16_t* __restrict__ x, int T,
                      float* __restrict__ y, int ldy) {
    const int row0 = (blockIdx.x * WARPS + (threadIdx.x >> 5)) * R, lane = threadIdx.x & 31;
    if (row0 >= N) return;
    const uint4* wr[R];
#pragma unroll
    for (int i = 0; i < R; ++i) wr[i] = (const uint4*) (W + (size_t) min(row0 + i, N - 1) * K);
    float acc[R][TT];
#pragma unroll
    for (int i = 0; i < R; ++i)
#pragma unroll
        for (int t = 0; t < TT; ++t) acc[i][t] = 0.0f;
    auto lo = [](uint32_t v) { return __uint_as_float(v << 16); };
    auto hi = [](uint32_t v) { return __uint_as_float(v & 0xFFFF0000u); };
    for (int c = lane; c < (K >> 3); c += 32) {
        float wf[R][8];
#pragma unroll
        for (int i = 0; i < R; ++i) {
            const uint4 w = __ldg(wr[i] + c);
            wf[i][0] = lo(w.x), wf[i][1] = hi(w.x), wf[i][2] = lo(w.y), wf[i][3] = hi(w.y);
            wf[i][4] = lo(w.z), wf[i][5] = hi(w.z), wf[i][6] = lo(w.w), wf[i][7] = hi(w.w);
        }
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            if (t >= T) break;
            const uint4 v = __ldg((const uint4*) (x + (size_t) t * K) + c);
            const float xf[8] = {lo(v.x), hi(v.x), lo(v.y), hi(v.y), lo(v.z), hi(v.z), lo(v.w), hi(v.w)};
#pragma unroll
            for (int i = 0; i < R; ++i)
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[i][t] = fmaf(wf[i][j], xf[j], acc[i][t]);
        }
    }
#pragma unroll
    for (int i = 0; i < R; ++i)
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            if (t >= T) break;
            const float a = wsum(acc[i][t]);
            if (lane == 0 && row0 + i < N) y[(size_t) t * ldy + row0 + i] = a;
        }
}
}  // namespace

bool gemm_bf16_cols(const uint16_t* W, int N, int K, const uint16_t* x, int T, float* y, int ldy, cudaStream_t s) {
    if (N <= 0 || T <= 0 || T > 8 || K % 8 || ((uintptr_t) W & 15) || ((uintptr_t) x & 15)) return false;
    constexpr int WARPS = 4, R = 4;
    const unsigned g = (unsigned) ((N + WARPS * R - 1) / (WARPS * R));
    if (T <= 4) gemm_bf16_cols_kernel<WARPS, R, 4><<<g, WARPS * 32, 0, s>>>(W, N, K, x, T, y, ldy);
    else gemm_bf16_cols_kernel<WARPS, R, 8><<<g, WARPS * 32, 0, s>>>(W, N, K, x, T, y, ldy);
    check("gemm_bf16_cols");
    return true;
}


bool experts_rdna_available(int ty_gate, int ty_up, int ty_down, int C, int F) {
    static const int on = [] {
        if (std::getenv("IK2_RDNA_MOE") && !std::atoi(std::getenv("IK2_RDNA_MOE"))) return 0;
        return rdna_wmma_gpu() ? 1 : 0;
    }();
    auto ok_fmt = [](int t) {
        return t == kNVFP4 || t == kQ8_0 || t == kIQ4_XS || t == kQ5_K || t == kQ6_K;
    };
    const bool need_256 = (ty_gate == kIQ4_XS || ty_gate == kQ5_K || ty_gate == kQ6_K ||
                           ty_down == kIQ4_XS || ty_down == kQ5_K || ty_down == kQ6_K);
    const bool align_ok = need_256 ? (C % 256 == 0 && F % 256 == 0) : (C % kRmBN == 0 && F % kRmBN == 0);
    return on && ok_fmt(ty_gate) && ty_up == ty_gate && ok_fmt(ty_down) && align_ok;
}
void experts_rdna_gu(const uint8_t* const* eptr, const int* tiles, int n_tiles, int ty, size_t off_up,
                     const uint16_t* x16, int C, int F, const float* sg, const float* su, float gcap, float ucap,
                     uint16_t* h16, cudaStream_t s) {
    if (n_tiles <= 0) return;
    static const int reg_mode = std::getenv("IK2_RDNA_REG") ? std::atoi(std::getenv("IK2_RDNA_REG")) : 0;
    const dim3 g((unsigned) (F / 64), (unsigned) n_tiles);
    const size_t rb = mv_row_bytes(ty, C);
    if (reg_mode && (ty == kNVFP4 || ty == kQ8_0)) {
        if (ty == kNVFP4) experts_rdna_reg32_kernel<kNVFP4, true><<<g, 128, 0, s>>>(eptr, (const int4*) tiles, off_up, rb, x16, C, F, C, sg, su, gcap, ucap, h16, nullptr);
        else experts_rdna_reg32_kernel<kQ8_0, true><<<g, 128, 0, s>>>(eptr, (const int4*) tiles, off_up, rb, x16, C, F, C, sg, su, gcap, ucap, h16, nullptr);
        check("experts_rdna_gu_reg32");
        return;
    }
    switch (ty) {
    case kNVFP4:
        experts_rdna_kernel<kNVFP4, true><<<g, 128, 0, s>>>(eptr, (const int4*) tiles, off_up, rb, x16, C, F, C, sg, su, gcap, ucap, h16, nullptr);
        break;
    case kQ8_0:
        experts_rdna_kernel<kQ8_0, true><<<g, 128, 0, s>>>(eptr, (const int4*) tiles, off_up, rb, x16, C, F, C, sg, su, gcap, ucap, h16, nullptr);
        break;
    case kIQ4_XS:
        experts_rdna_kernel<kIQ4_XS, true><<<g, 128, 0, s>>>(eptr, (const int4*) tiles, off_up, rb, x16, C, F, C, sg, su, gcap, ucap, h16, nullptr);
        break;
    case kQ5_K:
        experts_rdna_kernel<kQ5_K, true><<<g, 128, 0, s>>>(eptr, (const int4*) tiles, off_up, rb, x16, C, F, C, sg, su, gcap, ucap, h16, nullptr);
        break;
    case kQ6_K:
        experts_rdna_kernel<kQ6_K, true><<<g, 128, 0, s>>>(eptr, (const int4*) tiles, off_up, rb, x16, C, F, C, sg, su, gcap, ucap, h16, nullptr);
        break;
    default:
        std::abort();
    }
    check("experts_rdna_gu");
}
void experts_rdna_down(const uint8_t* const* eptr, const int* tiles, int n_tiles, int ty, size_t off_down,
                       const uint16_t* h16, int C, int F, float* y32, cudaStream_t s) {
    if (n_tiles <= 0) return;
    static const int reg_mode = std::getenv("IK2_RDNA_REG") ? std::atoi(std::getenv("IK2_RDNA_REG")) : 0;
    const dim3 g((unsigned) (C / 128), (unsigned) n_tiles);
    const size_t rb = mv_row_bytes(ty, F);
    if (reg_mode && (ty == kNVFP4 || ty == kQ8_0)) {
        if (ty == kNVFP4) experts_rdna_reg32_kernel<kNVFP4, false><<<g, 128, 0, s>>>(eptr, (const int4*) tiles, off_down, rb, h16, F, F, C, nullptr, nullptr, 0.0f, 0.0f, nullptr, y32);
        else experts_rdna_reg32_kernel<kQ8_0, false><<<g, 128, 0, s>>>(eptr, (const int4*) tiles, off_down, rb, h16, F, F, C, nullptr, nullptr, 0.0f, 0.0f, nullptr, y32);
        check("experts_rdna_down_reg32");
        return;
    }
    switch (ty) {
    case kNVFP4:
        experts_rdna_kernel<kNVFP4, false><<<g, 128, 0, s>>>(eptr, (const int4*) tiles, off_down, rb, h16, F, F, C, nullptr, nullptr, 0.0f, 0.0f, nullptr, y32);
        break;
    case kQ8_0:
        experts_rdna_kernel<kQ8_0, false><<<g, 128, 0, s>>>(eptr, (const int4*) tiles, off_down, rb, h16, F, F, C, nullptr, nullptr, 0.0f, 0.0f, nullptr, y32);
        break;
    case kIQ4_XS:
        experts_rdna_kernel<kIQ4_XS, false><<<g, 128, 0, s>>>(eptr, (const int4*) tiles, off_down, rb, h16, F, F, C, nullptr, nullptr, 0.0f, 0.0f, nullptr, y32);
        break;
    case kQ5_K:
        experts_rdna_kernel<kQ5_K, false><<<g, 128, 0, s>>>(eptr, (const int4*) tiles, off_down, rb, h16, F, F, C, nullptr, nullptr, 0.0f, 0.0f, nullptr, y32);
        break;
    case kQ6_K:
        experts_rdna_kernel<kQ6_K, false><<<g, 128, 0, s>>>(eptr, (const int4*) tiles, off_down, rb, h16, F, F, C, nullptr, nullptr, 0.0f, 0.0f, nullptr, y32);
        break;
    default:
        std::abort();
    }
    check("experts_rdna_down");
}
void moe_rows_combine(const float* y32, const int* inv, const float* wtr, int T, int K, int C, float* out,
                      cudaStream_t s) {
    if (T <= 0) return;
    moe_rows_combine_kernel<<<T, 256, 0, s>>>(y32, inv, wtr, K, C, out);
    check("moe_rows_combine");
}
