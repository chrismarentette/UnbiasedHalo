// ncx_split_half_helpers.h - Pure host/device constexpr indexing & boundary helpers
// for Pillar C C4+C5 split-half prefetch and WMMA accumulator scoping (unbiased-halo:1d6874),
// extended with the deterministic P-part split-K streaming helpers (unbiased-halo:5c8328).
// Included at top level by ncx_kernels.cu (never inside `namespace ncx` - 1d6874 R2/R3) and by
// tests/test_ncx_spills_wmma_0ulp.cpp; ncx_hip_trunk.cuh and ncx_hip_iq.cuh resolve the helpers
// through the enclosing `namespace ncx` of their include point in ncx_kernels.cu.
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

// (5c8328) Deterministic P-part split-K streaming of the [0, nc) weight-prefetch chunks.
// k_gemv_q8h streams one part at a time so only <= max_part chunks are live at once:
// P=4 when nc >= 8 && rw >= 3 && x16 (halves the live prefetch VGPRs vs the 1d6874 two-half
// split - at K=6144/NC=12/RW=4/X16=true: qq[4][3]+e[4][3] = 60 VGPRs instead of 120, absorbing
// the 53-dword spill), P=2 when nc >= 6 (reproduces the 1d6874 6+6 behavior for X16=false),
// else P=1 (single part == whole-row streaming). Pure constexpr: zero CUDA/HIP runtime deps.
NCX_SH_HD constexpr int ncx_split_k_parts(int nc, int rw, bool x16) {
    // Only K>=6144 (nc>=12) spills on gfx1151; keeping nc<12 (K=3072/4096) at P=1 avoids -34%..-52% split overhead.
    if (nc >= 12 && rw >= 3 && x16) return 4;
    if (nc >= 12) return 2;
    return 1;
}

// Exact contiguous partition boundaries of [0, nc) into `parts` parts:
// start(0) == 0, end(parts-1) == nc, start(p+1) == end(p), strictly increasing coverage
// of c = 0..nc-1 with zero gaps and zero overlaps. Precondition: 0 <= p < parts, parts >= 1.
NCX_SH_HD constexpr int ncx_split_k_start(int nc, int parts, int p) {
    return (p * nc) / parts;
}

NCX_SH_HD constexpr int ncx_split_k_end(int nc, int parts, int p) {
    return ((p + 1) * nc) / parts;
}

// Compile-time upper bound on the chunk count of any one part - sizes the qq[RW][MAX_PART]
// and e[RW][MAX_PART] prefetch staging arrays.
NCX_SH_HD constexpr int ncx_split_k_max_part(int nc, int parts) {
    return (nc + parts - 1) / parts;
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
