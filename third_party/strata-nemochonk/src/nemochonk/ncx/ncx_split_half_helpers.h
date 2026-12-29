// ncx_split_half_helpers.h - Pure host/device constexpr indexing & boundary helpers
// for Pillar C C4+C5 split-half prefetch and WMMA accumulator scoping (unbiased-halo:1d6874).
// Included by ncx_hip_trunk.cuh, ncx_hip_iq.cuh, and tests/test_ncx_spills_wmma_0ulp.cpp.
#pragma once

#if defined(__CUDACC__) || defined(__HIPCC__)
#define NCX_SH_HD __host__ __device__ __forceinline__
#else
#define NCX_SH_HD inline
#endif

namespace ncx {

// (C5) Split NC weight-prefetch chunks into two halves [0..NC_H0) and [NC_H0..NC).
// Preserves exact c=0..NC-1 order while halving live prefetch VGPRs.
NCX_SH_HD constexpr int ncx_split_half_h0(int nc) {
    return (nc > 1) ? (nc / 2) : nc;
}

NCX_SH_HD constexpr int ncx_split_half_h1(int nc) {
    return nc - ncx_split_half_h0(nc);
}

// Byte/element offset for chunk c within half (0 or 1) for a Wave32 lane (0..31).
NCX_SH_HD constexpr int ncx_split_half_base(int half_idx, int c, int nc_h0, int lane) {
    return ((half_idx == 0 ? 0 : nc_h0) + c) * 512 + lane * 16;
}

// (C4) Non-sub16 IQ WMMA `else` branch indexing helpers (two sub16 steps per 32-elem ib).
NCX_SH_HD constexpr int ncx_iq_else_sub16(int ib, int t) {
    return ib * 2 + t;
}

NCX_SH_HD constexpr int ncx_iq_else_koff(int sbi_or_sl, int sub16) {
    return sbi_or_sl * 256 + sub16 * 16;
}

NCX_SH_HD constexpr int ncx_iq_else_ch(int sbi_or_sl, int ib) {
    return (sbi_or_sl * 256 + ib * 32) >> 7;
}

}  // namespace ncx

#undef NCX_SH_HD
