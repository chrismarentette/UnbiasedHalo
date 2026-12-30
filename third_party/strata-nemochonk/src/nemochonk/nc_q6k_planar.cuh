// third_party/strata-nemochonk/src/nemochonk/nc_q6k_planar.cuh
// Shared host/device Q6_K load-time plane repack & decode helpers (unbiased-halo:2e8b61 / Card C1).
//
// Transforms 210 B/superblock Q6_K layout into zero-overhead planar [P1 | P2 | P3]:
//   P1: 192 B/sb (16 lanes x 3x aligned uint32 {qla, qlb, qh})
//   P2:  16 B/sb (4x aligned uint32 {s0, s1, s2, s3} indexed by (n << 1) | sub)
//   P3:   2 B/sb (1x aligned uint16 fp16 scale d)
// Total: 192 + 16 + 2 == 210 B/sb (0 extra VRAM bytes, 0-ULP bit-identical decode).
//
// Included by BOTH nc_kquant_kernels.cu (CUDA/HIP) and tests/test_nc_q6k_repack_0ulp.cpp (host).
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define NC_Q6K_HD __host__ __device__ __forceinline__
#else
#define NC_Q6K_HD inline
#endif

namespace strata::nemochonk {

static constexpr int    NC_Q6K_ELEMS_PER_SB = 256;
static constexpr size_t NC_Q6K_SB_BYTES     = 210u;
static constexpr size_t NC_Q6K_P1_BYTES     = 192u;
static constexpr size_t NC_Q6K_P2_BYTES     = 16u;
static constexpr size_t NC_Q6K_P3_BYTES     = 2u;

static_assert(NC_Q6K_P1_BYTES + NC_Q6K_P2_BYTES + NC_Q6K_P3_BYTES == NC_Q6K_SB_BYTES,
              "Q6_K plane repack must add zero bytes per superblock");

struct NcQ6kPlaneLayout {
    int64_t n_sb     = 0;
    size_t  p1_bytes = 0;
    size_t  p2_bytes = 0;
    size_t  p3_bytes = 0;
    size_t  p1_off   = 0;
    size_t  p2_off   = 0;
    size_t  p3_off   = 0;

    NC_Q6K_HD size_t total_bytes() const noexcept {
        return p1_bytes + p2_bytes + p3_bytes;
    }
};

// Contiguous planar layout for `n_sb` superblocks: [P1 (192*n_sb) | P2 (16*n_sb) | P3 (2*n_sb)].
// Since 192 % 64 == 0 and 208 % 16 == 0, every plane start is at least 16-byte aligned.
NC_Q6K_HD NcQ6kPlaneLayout nc_q6k_plane_layout(int64_t n_sb) noexcept {
    NcQ6kPlaneLayout lay{};
    if (n_sb <= 0) return lay;
    const size_t n = (size_t)n_sb;
    lay.n_sb     = n_sb;
    lay.p1_bytes = n * NC_Q6K_P1_BYTES;
    lay.p2_bytes = n * NC_Q6K_P2_BYTES;
    lay.p3_bytes = n * NC_Q6K_P3_BYTES;
    lay.p1_off   = 0u;
    lay.p2_off   = lay.p1_bytes;
    lay.p3_off   = lay.p1_bytes + lay.p2_bytes;
    return lay;
}

NC_Q6K_HD void nc_q6k_lane_coords(int u, int& n, int& up, int& sub, int& sc_idx) noexcept {
    n      = u >> 3;
    up     = u & 7;
    sub    = up >> 2;
    sc_idx = (n << 1) | sub;
}

// Strict-aliasing-safe host loads/stores via memcpy; __ldg / aligned stores on GPU device.
NC_Q6K_HD uint16_t nc_q6k_ld_u16(const uint8_t* p) noexcept {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __ldg(reinterpret_cast<const uint16_t*>(p));
#else
    uint16_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
#endif
}

NC_Q6K_HD uint32_t nc_q6k_ld_u32_a2(const uint8_t* p) noexcept {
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

NC_Q6K_HD uint32_t nc_q6k_ld_u32_a4(const uint8_t* p) noexcept {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __ldg(reinterpret_cast<const uint32_t*>(p));
#else
    uint32_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
#endif
}

NC_Q6K_HD uint8_t nc_q6k_ld_u8(const uint8_t* p) noexcept {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __ldg(p);
#else
    return *p;
#endif
}

NC_Q6K_HD void nc_q6k_st_u32_a4(uint8_t* p, uint32_t v) noexcept {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    *reinterpret_cast<uint32_t*>(p) = v;
#else
    std::memcpy(p, &v, sizeof(v));
#endif
}

NC_Q6K_HD void nc_q6k_st_u16_a2(uint8_t* p, uint16_t v) noexcept {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    *reinterpret_cast<uint16_t*>(p) = v;
#else
    std::memcpy(p, &v, sizeof(v));
#endif
}

// Signed (x - 32) across all 4 bytes where each input byte is in 0..63.
// 2-op SWAR: (b + 96) ^ 128 == int8(b - 32); max b+96 = 159 < 256 (no cross-lane carry).
NC_Q6K_HD int nc_q6k_bias32_bytes(uint32_t x) noexcept {
    return (int)((x + 0x60606060u) ^ 0x80808080u);
}

NC_Q6K_HD void nc_q6k_unpack_p1_qv(uint32_t qla, uint32_t qlb, uint32_t qh, int (&qv)[4]) noexcept {
    qv[0] = nc_q6k_bias32_bytes((qla & 0x0F0F0F0Fu) | ((qh & 0x03030303u) << 4));
    qv[1] = nc_q6k_bias32_bytes((qlb & 0x0F0F0F0Fu) | (((qh >> 2) & 0x03030303u) << 4));
    qv[2] = nc_q6k_bias32_bytes(((qla >> 4) & 0x0F0F0F0Fu) | (((qh >> 4) & 0x03030303u) << 4));
    qv[3] = nc_q6k_bias32_bytes(((qlb >> 4) & 0x0F0F0F0Fu) | (((qh >> 6) & 0x03030303u) << 4));
}

NC_Q6K_HD void nc_q6k_unpack_p2_sc(uint32_t sw, int (&sc)[4]) noexcept {
    sc[0] = (int)(int8_t)(sw & 0xFFu);
    sc[1] = (int)(int8_t)((sw >> 8) & 0xFFu);
    sc[2] = (int)(int8_t)((sw >> 16) & 0xFFu);
    sc[3] = (int)(int8_t)((sw >> 24) & 0xFFu);
}

// Per-lane repack for one Q6_K superblock (u in 0..15).
// Called directly by GPU kernel k_repack_q6k_to_planes AND host parity test.
NC_Q6K_HD void nc_q6k_repack_sb_lane(const uint8_t* src_sb,
                                     uint8_t* dst_p1_sb,
                                     uint8_t* dst_p2_sb,
                                     uint8_t* dst_p3_sb,
                                     int u) noexcept {
    int n = 0, up = 0, sub = 0, sc_idx = 0;
    nc_q6k_lane_coords(u, n, up, sub, sc_idx);

    uint8_t* p1 = dst_p1_sb + (size_t)12 * (size_t)u;
    nc_q6k_st_u32_a4(p1 + 0, nc_q6k_ld_u32_a2(src_sb + 64 * n + 4 * up));
    nc_q6k_st_u32_a4(p1 + 4, nc_q6k_ld_u32_a2(src_sb + 64 * n + 32 + 4 * up));
    nc_q6k_st_u32_a4(p1 + 8, nc_q6k_ld_u32_a2(src_sb + 128 + 32 * n + 4 * up));

    if ((up & 3) == 0) {
        const uint8_t* sp = src_sb + 192 + 8 * n + sub;
        const uint32_t sw = (uint32_t)nc_q6k_ld_u8(sp + 0)
                          | ((uint32_t)nc_q6k_ld_u8(sp + 2) << 8)
                          | ((uint32_t)nc_q6k_ld_u8(sp + 4) << 16)
                          | ((uint32_t)nc_q6k_ld_u8(sp + 6) << 24);
        nc_q6k_st_u32_a4(dst_p2_sb + (size_t)4 * (size_t)sc_idx, sw);
    }

    if (u == 0) {
        nc_q6k_st_u16_a2(dst_p3_sb, nc_q6k_ld_u16(src_sb + 208));
    }
}

// Per-lane decode from legacy 210 B/sb Q6_K layout (u in 0..15).
NC_Q6K_HD void nc_q6k_decode_legacy_lane(const uint8_t* src_sb,
                                         int u,
                                         int (&qv)[4],
                                         int (&sc)[4],
                                         uint16_t& d_bits) noexcept {
    int n = 0, up = 0, sub = 0, sc_idx = 0;
    nc_q6k_lane_coords(u, n, up, sub, sc_idx);
    (void)sc_idx;

    const uint32_t qla = nc_q6k_ld_u32_a2(src_sb + 64 * n + 4 * up);
    const uint32_t qlb = nc_q6k_ld_u32_a2(src_sb + 64 * n + 32 + 4 * up);
    const uint32_t qh  = nc_q6k_ld_u32_a2(src_sb + 128 + 32 * n + 4 * up);
    d_bits = nc_q6k_ld_u16(src_sb + 208);
    nc_q6k_unpack_p1_qv(qla, qlb, qh, qv);
    for (int k = 0; k < 4; ++k) {
        sc[k] = (int)(int8_t)nc_q6k_ld_u8(src_sb + 192 + 8 * n + 2 * k + sub);
    }
}

// Per-lane decode from planar [P1 | P2 | P3] Q6_K layout (u in 0..15).
NC_Q6K_HD void nc_q6k_decode_packed_lane(const uint8_t* p1_base,
                                         const uint8_t* p2_base,
                                         const uint8_t* p3_base,
                                         size_t sb,
                                         int u,
                                         int (&qv)[4],
                                         int (&sc)[4],
                                         uint16_t& d_bits) noexcept {
    int n = 0, up = 0, sub = 0, sc_idx = 0;
    nc_q6k_lane_coords(u, n, up, sub, sc_idx);
    (void)n; (void)up; (void)sub;

    const uint8_t* p1 = p1_base + sb * NC_Q6K_P1_BYTES + (size_t)12 * (size_t)u;
    const uint32_t qla = nc_q6k_ld_u32_a4(p1 + 0);
    const uint32_t qlb = nc_q6k_ld_u32_a4(p1 + 4);
    const uint32_t qh  = nc_q6k_ld_u32_a4(p1 + 8);
    const uint32_t sw  = nc_q6k_ld_u32_a4(p2_base + sb * NC_Q6K_P2_BYTES + (size_t)4 * (size_t)sc_idx);
    d_bits = nc_q6k_ld_u16(p3_base + sb * NC_Q6K_P3_BYTES);
    nc_q6k_unpack_p1_qv(qla, qlb, qh, qv);
    nc_q6k_unpack_p2_sc(sw, sc);
}

// Host convenience: repack `n_sb` superblocks from legacy Q6_K into separate P1/P2/P3 plane buffers.
inline void nc_q6k_repack_planes_host(const uint8_t* src_q6k,
                                      uint8_t* dst_p1,
                                      uint8_t* dst_p2,
                                      uint8_t* dst_p3,
                                      size_t n_sb) noexcept {
    for (size_t sb = 0; sb < n_sb; ++sb) {
        const uint8_t* src_sb = src_q6k + sb * NC_Q6K_SB_BYTES;
        uint8_t* p1_sb = dst_p1 + sb * NC_Q6K_P1_BYTES;
        uint8_t* p2_sb = dst_p2 + sb * NC_Q6K_P2_BYTES;
        uint8_t* p3_sb = dst_p3 + sb * NC_Q6K_P3_BYTES;
        for (int u = 0; u < 16; ++u) {
            nc_q6k_repack_sb_lane(src_sb, p1_sb, p2_sb, p3_sb, u);
        }
    }
}

}  // namespace strata::nemochonk
