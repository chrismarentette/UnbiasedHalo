// include/strata/quant/gguf_codecs.hpp - shared host+CUDA+HIP GGUF quant codecs and Q6_K planar repack.
//
// Single verified source of truth for the GGUF v3 quant codecs shared across Strata engines:
//   * exact bit-level fp16 -> fp32 and ROCmFPX UE4M3 -> fp32 scale decoding (0-ULP, all inputs)
//   * exact packed block structs and unpackers for Q4_0 (2), Q8_0 (8), ROCMFP4_FAST (101),
//     Q8_0_ROCMFPX (103)
//   * lossless Q6_K 3-plane repack (P1: 192 B/sb, P2: 16 B/sb, P3: 2 B/sb; 210 B/sb total)
//     with an explicit `plane_rows` allocation extent so prefix slices (MTP draft_out_w.N < full_N)
//     keep their plane offsets anchored to the full allocation, plus exact `d * (float)(sc * q)`
//     element unpacking.
//
// Pure C++17/20, zero external dependencies.  Host builds use std::memcpy for strict-aliasing
// safety (no reinterpret_cast UB); CUDA/HIP device builds use __ldg / aligned accesses and
// __uint_as_float.  No environment switches are read or defined by this header.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

#if !defined(STRATA_QUANT_HD)
#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRATA_QUANT_HD __host__ __device__ __forceinline__
#else
#define STRATA_QUANT_HD inline
#endif
#endif

namespace strata::quant::gguf {

// ---- GGML quant type IDs (verified against ROCmFPX ggml/include/ggml.h) ----
inline constexpr uint32_t kGgmlTypeF32 = 0;
inline constexpr uint32_t kGgmlTypeF16 = 1;
inline constexpr uint32_t kGgmlTypeQ4_0 = 2;
inline constexpr uint32_t kGgmlTypeQ8_0 = 8;
inline constexpr uint32_t kGgmlTypeBF16 = 30;
inline constexpr uint32_t kGgmlTypeQ4_0RocmFp4Fast = 101;
inline constexpr uint32_t kGgmlTypeQ8_0RocmFpx = 103;

inline constexpr int kQK4_0 = 32;
inline constexpr int kQK8_0 = 32;
inline constexpr int kQKRocmFp4 = 32;
inline constexpr int kQKRocmFp8 = 32;

// ---- Exact packed block structs (zero padding, matches ggml-common.h / rocmfp4.h / rocmfpx.h) ----
struct block_q4_0 {
    uint16_t d;                        // IEEE-754 binary16 delta
    uint8_t qs[kQK4_0 / 2];            // split-half packed nibbles (offset by 8)
};
static_assert(sizeof(block_q4_0) == 18, "block_q4_0 must be 18 bytes");

struct block_q8_0 {
    uint16_t d;                        // IEEE-754 binary16 delta
    int8_t qs[kQK8_0];                 // signed int8 quants
};
static_assert(sizeof(block_q8_0) == 34, "block_q8_0 must be 34 bytes");

// GGML_TYPE_Q4_0_ROCMFP4_FAST (101): 32 split-half Codebook10 nibbles + 1 UE4M3 scale byte.
struct block_rocmfp4_fast {
    uint8_t qs[kQKRocmFp4 / 2];
    uint8_t e;
};
static_assert(sizeof(block_rocmfp4_fast) == 17, "block_rocmfp4_fast must be 17 bytes");

// GGML_TYPE_Q8_0_ROCMFPX (103): 32 signed int8 quants + 1 UE4M3 scale byte.
struct block_rocmfp8 {
    int8_t qs[kQKRocmFp8];
    uint8_t e;
};
static_assert(sizeof(block_rocmfp8) == 33, "block_rocmfp8 must be 33 bytes");

// ---- Strict-aliasing-safe host loads/stores + aligned device loads ----
STRATA_QUANT_HD float u32_as_f32(uint32_t bits) noexcept {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __uint_as_float(bits);
#else
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
#endif
}

STRATA_QUANT_HD uint16_t ld_u16_le(const uint8_t* p) noexcept {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

STRATA_QUANT_HD uint32_t ld_u32_le(const uint8_t* p) noexcept {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

STRATA_QUANT_HD uint16_t q6k_ld_u16_aligned(const uint8_t* p) noexcept {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __ldg(reinterpret_cast<const uint16_t*>(p));
#else
    uint16_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
#endif
}

STRATA_QUANT_HD uint32_t q6k_ld_u32_unaligned2(const uint8_t* p) noexcept {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    const uint16_t* h = reinterpret_cast<const uint16_t*>(p);
    return (uint32_t)__ldg(h) | ((uint32_t)__ldg(h + 1) << 16);
#else
    uint16_t lo = 0, hi = 0;
    std::memcpy(&lo, p, sizeof(lo));
    std::memcpy(&hi, p + 2, sizeof(hi));
    return (uint32_t)lo | ((uint32_t)hi << 16);
#endif
}

STRATA_QUANT_HD uint32_t q6k_ld_u32_aligned(const uint8_t* p) noexcept {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __ldg(reinterpret_cast<const uint32_t*>(p));
#else
    uint32_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
#endif
}

STRATA_QUANT_HD uint8_t q6k_ld_u8(const uint8_t* p) noexcept {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __ldg(p);
#else
    return *p;
#endif
}

STRATA_QUANT_HD void q6k_st_u32_aligned(uint8_t* p, uint32_t v) noexcept {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    *reinterpret_cast<uint32_t*>(p) = v;
#else
    std::memcpy(p, &v, sizeof(v));
#endif
}

STRATA_QUANT_HD void q6k_st_u16_aligned(uint8_t* p, uint16_t v) noexcept {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    *reinterpret_cast<uint16_t*>(p) = v;
#else
    std::memcpy(p, &v, sizeof(v));
#endif
}

// ---- Exact bit-level fp16 -> fp32 (all 65,536 inputs exact, including +/-0, subnormals, Inf, NaN) ----
STRATA_QUANT_HD float fp16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = ((uint32_t)h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t man = h & 0x3FFu;
    uint32_t bits = 0;
#ifdef STRATA_NEGCTL_UNIFY_FP16
    // Negative control: corrupt subnormal exponent base (0x0001 no longer exact).
    exp = (exp == 0 && man != 0) ? 114u : exp;
#endif
    if (exp == 0) {
        if (man == 0) {
            bits = sign;
        } else {
            // Restore implicit leading 1 and normalize into binary32.
            exp = 113u;
            while ((man & 0x400u) == 0u) {
                man <<= 1;
                --exp;
            }
            man &= 0x3FFu;
            bits = sign | (exp << 23) | (man << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (man << 13);
    } else {
#ifdef STRATA_NEGCTL_UNIFY_FP16
        bits = sign | ((exp + 113u) << 23) | (man << 13);
#else
        bits = sign | ((exp + 112u) << 23) | (man << 13);
#endif
    }
    return u32_as_f32(bits);
}

// ---- Exact ROCmFPX UE4M3 scale -> fp32 (all 256 byte values exact) ----
// ROCmFP4 / ROCmFPX unsigned E4M3 scale validity: 0x00..0x7E are finite,
// 0x7F (NaN) and >= 0x80 (sign bit set) are invalid and decode to +0.0f.
STRATA_QUANT_HD bool rocmfpx_scale_is_valid(uint8_t e) noexcept {
    return e <= 0x7Eu;
}

STRATA_QUANT_HD float ue4m3_to_f32_rocmfpx(uint8_t e) noexcept {
    const uint32_t exp = (uint32_t)((e >> 3) & 0x0Fu);
    const uint32_t man = (uint32_t)(e & 0x07u);
    const float sub = (float)man * (1.0f / 1024.0f);
#ifdef STRATA_NEGCTL_UNIFY_UE4M3
    // Negative control: wrong exponent bias for normal UE4M3 scales.
    const float nrm = u32_as_f32(((exp + 120u) << 23) | (man << 20));
#else
    const float nrm = u32_as_f32(((exp + 119u) << 23) | (man << 20));
#endif
    return (e <= 0x7Eu) ? ((exp == 0u) ? sub : nrm) : 0.0f;
}

// Exact ROCmFP4 Codebook10: [0, 1, 2, 3, 4, 6, 8, 10, 0, -1, -2, -3, -4, -6, -8, -10].
STRATA_QUANT_HD int8_t rocmfp4_decode_nibble(uint8_t q) noexcept {
    q &= 0x0Fu;
    const int mag3 = (int)(q & 0x07u);
    const int mag = mag3 <= 4 ? mag3 : (2 * mag3 - 4);
    return (int8_t)((q & 0x08u) ? -mag : mag);
}

// ---- Exact block unpackers (one 32-element block -> 32 fp32 values) ----
inline void unpack_q4_0_block(const void* blk, float out[kQK4_0]) noexcept {
    const uint8_t* p = (const uint8_t*)blk;
    const float d = fp16_to_f32(ld_u16_le(p));
    for (int j = 0; j < kQK4_0 / 2; ++j) {
        const uint8_t byte = p[2 + j];
        out[j] = (float)((int)(byte & 0x0Fu) - 8) * d;
        out[j + kQK4_0 / 2] = (float)((int)(byte >> 4) - 8) * d;
    }
}

inline void unpack_q8_0_block(const void* blk, float out[kQK8_0]) noexcept {
    const uint8_t* p = (const uint8_t*)blk;
    const float d = fp16_to_f32(ld_u16_le(p));
    for (int j = 0; j < kQK8_0; ++j) {
        out[j] = (float)(int8_t)p[2 + j] * d;
    }
}

inline void unpack_rocmfp4_fast_block(const void* blk, float out[kQKRocmFp4]) noexcept {
    const uint8_t* p = (const uint8_t*)blk;
    const float d = ue4m3_to_f32_rocmfpx(p[16]);
    for (int j = 0; j < kQKRocmFp4 / 2; ++j) {
        const uint8_t byte = p[j];
        out[j] = (float)rocmfp4_decode_nibble((uint8_t)(byte & 0x0Fu)) * d;
        out[j + kQKRocmFp4 / 2] = (float)rocmfp4_decode_nibble((uint8_t)(byte >> 4)) * d;
    }
}

inline void unpack_q8_0_rocmfpx_block(const void* blk, float out[kQKRocmFp8]) noexcept {
    const uint8_t* p = (const uint8_t*)blk;
    const float d = ue4m3_to_f32_rocmfpx(p[32]);
    for (int j = 0; j < kQKRocmFp8; ++j) {
        out[j] = (float)(int8_t)p[j] * d;
    }
}

// ---- Q6_K lossless 3-plane layout ----
// Canonical Q6_K superblock: 256 elements / 210 bytes:
//   ql[128] (offset 0), qh[64] (offset 128), scales[16] (offset 192), d fp16 (offset 208).
// Planar [P1 | P2 | P3]:
//   P1: 192 B/sb (16 lanes x 3 aligned u32 {qla, qlb, qh})
//   P2:  16 B/sb (4 aligned u32 scale words {s0..s3} indexed by (n << 1) | sub)
//   P3:   2 B/sb (1 aligned u16 fp16 d)
// Total: 192 + 16 + 2 == 210 B/sb (0 extra bytes, 0-ULP bit-identical decode).
inline constexpr int kQ6kElemsPerSb = 256;
inline constexpr size_t kQ6kSbBytes = 210u;
inline constexpr size_t kQ6kP1Bytes = 192u;
inline constexpr size_t kQ6kP2Bytes = 16u;
inline constexpr size_t kQ6kP3Bytes = 2u;
static_assert(kQ6kP1Bytes + kQ6kP2Bytes + kQ6kP3Bytes == kQ6kSbBytes,
              "Q6_K plane repack must add zero bytes per superblock");

// Explicit `plane_rows` is the full allocated row count used to size and offset every plane.
// `slice_rows` is the active prefix row count (<= plane_rows; 0 means full plane_rows), so a
// truncated prefix view (e.g. MTP draft_out_w.N < full_N) never moves P2/P3 into P1.
struct Q6KPlaneLayout {
    int64_t plane_rows = 0;
    int64_t nsb_per_row = 0;
    int64_t slice_rows = 0;
    int64_t n_sb = 0;        // full allocation superblocks = plane_rows * nsb_per_row
    int64_t slice_sb = 0;    // active prefix superblocks = slice_rows * nsb_per_row
    size_t p1_bytes = 0;
    size_t p2_bytes = 0;
    size_t p3_bytes = 0;
    size_t p1_off = 0;
    size_t p2_off = 0;
    size_t p3_off = 0;

    STRATA_QUANT_HD size_t total_bytes() const noexcept {
        return p1_bytes + p2_bytes + p3_bytes;
    }
};

// Build planar layout for a [plane_rows, nsb_per_row] Q6_K tensor.  Offsets/sizes always use
// `plane_rows`; `slice_rows` (0 => plane_rows) records the active prefix extent only.
STRATA_QUANT_HD Q6KPlaneLayout q6k_plane_layout(int64_t plane_rows,
                                                int64_t nsb_per_row,
                                                int64_t slice_rows = 0) noexcept {
    Q6KPlaneLayout lay{};
    if (plane_rows <= 0 || nsb_per_row <= 0) return lay;
    if (slice_rows <= 0 || slice_rows > plane_rows) slice_rows = plane_rows;
#ifdef STRATA_NEGCTL_UNIFY_Q6K_SLICE
    // Negative control: erroneously anchor plane offsets to the truncated slice extent.
    const size_t layout_sb = (size_t)slice_rows * (size_t)nsb_per_row;
#else
    const size_t layout_sb = (size_t)plane_rows * (size_t)nsb_per_row;
#endif
    lay.plane_rows = plane_rows;
    lay.nsb_per_row = nsb_per_row;
    lay.slice_rows = slice_rows;
    lay.n_sb = plane_rows * nsb_per_row;
    lay.slice_sb = slice_rows * nsb_per_row;
    lay.p1_bytes = layout_sb * kQ6kP1Bytes;
    lay.p2_bytes = layout_sb * kQ6kP2Bytes;
    lay.p3_bytes = layout_sb * kQ6kP3Bytes;
    lay.p1_off = 0u;
    lay.p2_off = lay.p1_bytes;
    lay.p3_off = lay.p1_bytes + lay.p2_bytes;
    return lay;
}

STRATA_QUANT_HD void q6k_lane_coords(int u, int& n, int& up, int& sub, int& sc_idx) noexcept {
    n = u >> 3;
    up = u & 7;
    sub = up >> 2;
    sc_idx = (n << 1) | sub;
}

// Signed (x - 32) across 4 bytes where each input byte is in 0..63.
// 2-op SWAR: (b + 96) ^ 128 == int8(b - 32); max b + 96 = 159 < 256 (no cross-lane carry).
STRATA_QUANT_HD int q6k_bias32_bytes(uint32_t x) noexcept {
    return (int)((x + 0x60606060u) ^ 0x80808080u);
}

STRATA_QUANT_HD void q6k_unpack_p1_qv(uint32_t qla, uint32_t qlb, uint32_t qh, int (&qv)[4]) noexcept {
    qv[0] = q6k_bias32_bytes((qla & 0x0F0F0F0Fu) | ((qh & 0x03030303u) << 4));
    qv[1] = q6k_bias32_bytes((qlb & 0x0F0F0F0Fu) | (((qh >> 2) & 0x03030303u) << 4));
    qv[2] = q6k_bias32_bytes(((qla >> 4) & 0x0F0F0F0Fu) | (((qh >> 4) & 0x03030303u) << 4));
    qv[3] = q6k_bias32_bytes(((qlb >> 4) & 0x0F0F0F0Fu) | (((qh >> 6) & 0x03030303u) << 4));
}

STRATA_QUANT_HD void q6k_unpack_p2_sc(uint32_t sw, int (&sc)[4]) noexcept {
    sc[0] = (int)(int8_t)(sw & 0xFFu);
    sc[1] = (int)(int8_t)((sw >> 8) & 0xFFu);
    sc[2] = (int)(int8_t)((sw >> 16) & 0xFFu);
    sc[3] = (int)(int8_t)((sw >> 24) & 0xFFu);
}

// Per-lane repack for one Q6_K superblock (u in 0..15).
STRATA_QUANT_HD void repack_q6k_sb_lane(const uint8_t* src_sb,
                                        uint8_t* dst_p1_sb,
                                        uint8_t* dst_p2_sb,
                                        uint8_t* dst_p3_sb,
                                        int u) noexcept {
    int n = 0, up = 0, sub = 0, sc_idx = 0;
    q6k_lane_coords(u, n, up, sub, sc_idx);

    uint8_t* p1 = dst_p1_sb + (size_t)12 * (size_t)u;
    q6k_st_u32_aligned(p1 + 0, q6k_ld_u32_unaligned2(src_sb + 64 * n + 4 * up));
    q6k_st_u32_aligned(p1 + 4, q6k_ld_u32_unaligned2(src_sb + 64 * n + 32 + 4 * up));
    q6k_st_u32_aligned(p1 + 8, q6k_ld_u32_unaligned2(src_sb + 128 + 32 * n + 4 * up));

    if ((up & 3) == 0) {
        const uint8_t* sp = src_sb + 192 + 8 * n + sub;
        const uint32_t sw = (uint32_t)q6k_ld_u8(sp + 0)
                          | ((uint32_t)q6k_ld_u8(sp + 2) << 8)
                          | ((uint32_t)q6k_ld_u8(sp + 4) << 16)
                          | ((uint32_t)q6k_ld_u8(sp + 6) << 24);
        q6k_st_u32_aligned(dst_p2_sb + (size_t)4 * (size_t)sc_idx, sw);
    }

    if (u == 0) {
        q6k_st_u16_aligned(dst_p3_sb, q6k_ld_u16_aligned(src_sb + 208));
    }
}

// Repack one complete 210 B Q6_K superblock into its P1/P2/P3 plane fragments.
STRATA_QUANT_HD void repack_q6k_sb(const uint8_t* src_sb,
                                   uint8_t* dst_p1_sb,
                                   uint8_t* dst_p2_sb,
                                   uint8_t* dst_p3_sb) noexcept {
    for (int u = 0; u < 16; ++u) {
        repack_q6k_sb_lane(src_sb, dst_p1_sb, dst_p2_sb, dst_p3_sb, u);
    }
}

// Per-lane decode from legacy 210 B/sb Q6_K layout (u in 0..15).
STRATA_QUANT_HD void q6k_decode_legacy_lane(const uint8_t* src_sb,
                                            int u,
                                            int (&qv)[4],
                                            int (&sc)[4],
                                            uint16_t& d_bits) noexcept {
    int n = 0, up = 0, sub = 0, sc_idx = 0;
    q6k_lane_coords(u, n, up, sub, sc_idx);
    (void)sc_idx;

    const uint32_t qla = q6k_ld_u32_unaligned2(src_sb + 64 * n + 4 * up);
    const uint32_t qlb = q6k_ld_u32_unaligned2(src_sb + 64 * n + 32 + 4 * up);
    const uint32_t qh  = q6k_ld_u32_unaligned2(src_sb + 128 + 32 * n + 4 * up);
    d_bits = q6k_ld_u16_aligned(src_sb + 208);
    q6k_unpack_p1_qv(qla, qlb, qh, qv);
    for (int k = 0; k < 4; ++k) {
        sc[k] = (int)(int8_t)q6k_ld_u8(src_sb + 192 + 8 * n + 2 * k + sub);
    }
}

// Per-lane decode from planar P1/P2/P3 plane fragments (u in 0..15).
STRATA_QUANT_HD void q6k_decode_planar_lane(const uint8_t* p1_sb,
                                            const uint8_t* p2_sb,
                                            const uint8_t* p3_sb,
                                            int u,
                                            int (&qv)[4],
                                            int (&sc)[4],
                                            uint16_t& d_bits) noexcept {
    int n = 0, up = 0, sub = 0, sc_idx = 0;
    q6k_lane_coords(u, n, up, sub, sc_idx);
    (void)n; (void)up; (void)sub;

    const uint8_t* p1 = p1_sb + (size_t)12 * (size_t)u;
    const uint32_t qla = q6k_ld_u32_aligned(p1 + 0);
    const uint32_t qlb = q6k_ld_u32_aligned(p1 + 4);
    const uint32_t qh  = q6k_ld_u32_aligned(p1 + 8);
    const uint32_t sw  = q6k_ld_u32_aligned(p2_sb + (size_t)4 * (size_t)sc_idx);
    d_bits = q6k_ld_u16_aligned(p3_sb);
    q6k_unpack_p1_qv(qla, qlb, qh, qv);
    q6k_unpack_p2_sc(sw, sc);
}

// Repack the active slice (`layout.slice_rows * layout.nsb_per_row` superblocks) from legacy
// Q6_K source into the packed planar buffer, using the layout's full-allocation plane offsets.
inline void repack_q6k_planes_host(const uint8_t* src_q6k,
                                   uint8_t* dst_planes,
                                   const Q6KPlaneLayout& layout) noexcept {
    const size_t n_sb = (size_t)layout.slice_sb;
    uint8_t* dst_p1 = dst_planes + layout.p1_off;
    uint8_t* dst_p2 = dst_planes + layout.p2_off;
    uint8_t* dst_p3 = dst_planes + layout.p3_off;
    for (size_t sb = 0; sb < n_sb; ++sb) {
        repack_q6k_sb(src_q6k + sb * kQ6kSbBytes,
                      dst_p1 + sb * kQ6kP1Bytes,
                      dst_p2 + sb * kQ6kP2Bytes,
                      dst_p3 + sb * kQ6kP3Bytes);
    }
}

// Exact planar element unpack: returns `d * (float)(sc * q)` for element `col` of `row`.
// `p1_base`/`p2_base`/`p3_base` are the plane base pointers (add layout.p1_off/p2_off/p3_off
// when starting from a single packed allocation).  `row` must be < layout.slice_rows and
// `col` < layout.nsb_per_row * 256.
STRATA_QUANT_HD float unpack_q6k_planar_elem(const uint8_t* p1_base,
                                             const uint8_t* p2_base,
                                             const uint8_t* p3_base,
                                             const Q6KPlaneLayout& layout,
                                             int64_t row,
                                             int64_t col) noexcept {
    const int64_t sb_in_row = col / kQ6kElemsPerSb;
    const int64_t elem = col % kQ6kElemsPerSb;
    const size_t sb = (size_t)(row * layout.nsb_per_row + sb_in_row);

    const int n = (int)(elem >> 7);
    const int k = (int)((elem >> 5) & 3);
    const int b = (int)(elem & 3);
    const int up = (int)((elem >> 2) & 7);
    const int u = n * 8 + up;
    const int sub = up >> 2;
    const int sc_idx = (n << 1) | sub;

    const uint8_t* p1 = p1_base + sb * kQ6kP1Bytes + (size_t)12 * (size_t)u;
    const uint32_t qla = q6k_ld_u32_aligned(p1 + 0);
    const uint32_t qlb = q6k_ld_u32_aligned(p1 + 4);
    const uint32_t qh  = q6k_ld_u32_aligned(p1 + 8);

    const uint32_t ql = (k & 1) ? qlb : qla;
    const uint32_t nib_words = (k < 2) ? (ql & 0x0F0F0F0Fu) : ((ql >> 4) & 0x0F0F0F0Fu);
    const uint32_t qh_bits = (qh >> (2 * k)) & 0x03030303u;
    const uint32_t bytes = (nib_words | (qh_bits << 4));
    const int q_raw = (int)((bytes >> (8 * b)) & 0x3Fu);
    const int q = q_raw - 32;

    const uint32_t sw = q6k_ld_u32_aligned(p2_base + sb * kQ6kP2Bytes + (size_t)4 * (size_t)sc_idx);
    const int sc = (int)(int8_t)((sw >> (8 * k)) & 0xFFu);

    const uint16_t d_bits = q6k_ld_u16_aligned(p3_base + sb * kQ6kP3Bytes);
    const float d = fp16_to_f32(d_bits);
    return d * (float)(sc * q);
}

// ---- Block geometry helpers ----
inline bool block_geometry(uint32_t ggml_type, int& elems, int& bytes) noexcept {
    switch (ggml_type) {
        case kGgmlTypeQ4_0: elems = kQK4_0; bytes = (int)sizeof(block_q4_0); return true;
        case kGgmlTypeQ8_0: elems = kQK8_0; bytes = (int)sizeof(block_q8_0); return true;
        case kGgmlTypeQ4_0RocmFp4Fast: elems = kQKRocmFp4; bytes = (int)sizeof(block_rocmfp4_fast); return true;
        case kGgmlTypeQ8_0RocmFpx: elems = kQKRocmFp8; bytes = (int)sizeof(block_rocmfp8); return true;
        case kGgmlTypeF32: elems = 1; bytes = 4; return true;
        case kGgmlTypeF16: elems = 1; bytes = 2; return true;
        case kGgmlTypeBF16: elems = 1; bytes = 2; return true;
        default: return false;
    }
}

inline bool validate_block_bytes(uint32_t ggml_type, const void* data, size_t nbytes) noexcept {
    int elems = 0, bytes = 0;
    if (!data || !block_geometry(ggml_type, elems, bytes) || (nbytes % (size_t)bytes) != 0) return false;
    const uint8_t* p = (const uint8_t*)data;
    const size_t nb = nbytes / (size_t)bytes;
    if (ggml_type == kGgmlTypeQ4_0RocmFp4Fast) {
        for (size_t i = 0; i < nb; ++i) {
            if (!rocmfpx_scale_is_valid(p[i * sizeof(block_rocmfp4_fast) + 16])) return false;
        }
    } else if (ggml_type == kGgmlTypeQ8_0RocmFpx) {
        for (size_t i = 0; i < nb; ++i) {
            if (!rocmfpx_scale_is_valid(p[i * sizeof(block_rocmfp8) + 32])) return false;
        }
    }
    return true;
}

}  // namespace strata::quant::gguf
