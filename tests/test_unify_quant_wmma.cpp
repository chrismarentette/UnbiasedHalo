// Host parity test + RED negative controls for unbiased-halo:ac40da (unify-quant-wmma).
//
// Validates the shared header-only Strata quant codecs & Wave32 WMMA tile primitive library:
//   * exhaustive 65,536-value fp16 -> fp32 and 256-value ROCmFPX UE4M3 -> fp32 0-ULP checks
//   * exact 0-ULP unpack for Q4_0 (2), Q8_0 (8), ROCMFP4_FAST (101), Q8_0_ROCMFPX (103)
//   * exact 0-ULP Q6_K planar repack including truncated prefix slice (slice_rows < plane_rows)
//     and -0.0f sign-bit parity
//   * WMMA 16x16x16 reference + acc_m/acc_n bijection for both gfx11 and gfx12 lane mappings
//
// Negative controls (MUST fail RED with rc=1 when defined):
//   -DSTRATA_NEGCTL_UNIFY_FP16       (corrupts fp16 subnormal/normal exponent bias)
//   -DSTRATA_NEGCTL_UNIFY_UE4M3      (corrupts UE4M3 scale exponent bias)
//   -DSTRATA_NEGCTL_UNIFY_Q6K_SLICE  (anchors Q6_K plane offsets to slice_rows, not plane_rows)
//   -DSTRATA_NEGCTL_UNIFY_WMMA_LANE  (collapses WMMA accumulator row mapping)

#include "strata/quant/gguf_codecs.hpp"
#include "strata/hip_wmma/wave32_wmma.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace qg = strata::quant::gguf;
namespace hw = strata::hip_wmma;

static int g_failures = 0;
static void check_true(bool cond, const char* msg, int line) {
    if (!cond) {
        if (g_failures < 20) {
            std::fprintf(stderr, "FAIL [line %d]: %s\n", line, msg);
        }
        ++g_failures;
    }
}
#define CHECK(cond) check_true((cond), #cond, __LINE__)

static inline uint32_t xorshift32(uint32_t& state) {
    uint32_t x = state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    state = x;
    return x;
}

static inline uint32_t f32_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

static inline float bits_f32(uint32_t u) {
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

// Independent bit-exact fp16 -> fp32 reference bits (no shared code with the header).
static uint32_t ref_fp16_bits(uint16_t h) {
    const uint32_t sign = ((uint32_t)h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t man = h & 0x3FFu;
    if (exp == 0u) {
        if (man == 0u) return sign;
        uint32_t e = 113u;
        while ((man & 0x400u) == 0u) {
            man <<= 1;
            --e;
        }
        man &= 0x3FFu;
        return sign | (e << 23) | (man << 13);
    }
    if (exp == 31u) return sign | 0x7F800000u | (man << 13);
    return sign | ((exp + 112u) << 23) | (man << 13);
}

// Independent UE4M3 -> fp32 reference bits computed with exact powers of two.
static uint32_t ref_ue4m3_bits(uint8_t e) {
    if (e > 0x7Eu) return 0u;
    const uint32_t exp = (uint32_t)((e >> 3) & 0x0Fu);
    const uint32_t man = (uint32_t)(e & 0x07u);
    const float v = (exp == 0u) ? std::ldexp((float)man, -10)
                                : std::ldexp((float)(8u + man), (int)exp - 11);
    return f32_bits(v);
}

// Round-to-nearest-even f32 -> fp16 for small exact test values.
static uint16_t f32_to_f16_rn(float f) {
    uint32_t u = f32_bits(f);
    const uint32_t sign = (u >> 16) & 0x8000u;
    int32_t exp = (int32_t)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t man = u & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        man |= 0x800000u;
        const uint32_t shift = (uint32_t)(14 - exp);
        const uint32_t round_bit = 1u << (shift - 1);
        const uint32_t sticky = man & (round_bit - 1);
        uint32_t q = man >> shift;
        if ((man & round_bit) && (sticky || (q & 1u))) ++q;
        return (uint16_t)(sign | q);
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    const uint32_t round_bit = 0x1000u;
    const uint32_t sticky = man & 0x0FFFu;
    uint32_t q = man >> 13;
    if ((man & round_bit) && (sticky || (q & 1u))) {
        ++q;
        if (q == 0x400u) {
            q = 0;
            ++exp;
            if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
        }
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | q);
}

// ---- 1. Exhaustive fp16 + UE4M3 ----
static void test_scalar_scale_codecs() {
    for (uint32_t h = 0; h <= 0xFFFFu; ++h) {
        const float got = qg::fp16_to_f32((uint16_t)h);
        if (f32_bits(got) != ref_fp16_bits((uint16_t)h)) {
            check_true(false, "fp16_to_f32 mismatch", __LINE__);
            if (g_failures >= 20) break;
        }
    }
    for (uint32_t e = 0; e <= 0xFFu; ++e) {
        const float got = qg::ue4m3_to_f32_rocmfpx((uint8_t)e);
        if (f32_bits(got) != ref_ue4m3_bits((uint8_t)e)) {
            check_true(false, "ue4m3_to_f32_rocmfpx mismatch", __LINE__);
        }
        CHECK(qg::rocmfpx_scale_is_valid((uint8_t)e) == (e <= 0x7Eu));
    }
    // Explicit sign-bit sanity for +/-0.0f.
    CHECK(f32_bits(qg::fp16_to_f32(0x0000u)) == 0x00000000u);
    CHECK(f32_bits(qg::fp16_to_f32(0x8000u)) == 0x80000000u);
}

// ---- 2. Block unpackers 0-ULP ----
static void test_block_unpackers() {
    static const int8_t kCodebook10[16] = {
        0, 1, 2, 3, 4, 6, 8, 10, 0, -1, -2, -3, -4, -6, -8, -10
    };
    uint32_t rng = 0xAC40DA01u;

    // Q4_0 (18 B) and Q8_0 (34 B) blocks: random payloads + finite fp16 scales.
    {
        constexpr int kBlocks = 257;
        std::vector<uint8_t> raw((size_t)kBlocks * sizeof(qg::block_q4_0));
        for (auto& b : raw) b = (uint8_t)xorshift32(rng);
        for (int ib = 0; ib < kBlocks; ++ib) {
            uint16_t h = (uint16_t)(xorshift32(rng) & 0xFFFFu);
            if ((h & 0x7C00u) == 0x7C00u) h &= 0x7BFFu;  // finite scales only
            if (ib == 0) h = 0x8000u;                    // -0.0f
            if (ib == 1) h = 0x0001u;                    // smallest subnormal
            std::memcpy(raw.data() + (size_t)ib * sizeof(qg::block_q4_0), &h, sizeof(h));
        }
        for (int ib = 0; ib < kBlocks; ++ib) {
            const uint8_t* p = raw.data() + (size_t)ib * sizeof(qg::block_q4_0);
            const uint16_t db = (uint16_t)(p[0] | ((uint16_t)p[1] << 8));
            const float d = bits_f32(ref_fp16_bits(db));
            float got[qg::kQK4_0];
            qg::unpack_q4_0_block(p, got);
            for (int j = 0; j < 16; ++j) {
                const uint8_t byte = p[2 + j];
                const float e0 = (float)((int)(byte & 0x0Fu) - 8) * d;
                const float e1 = (float)((int)(byte >> 4) - 8) * d;
                CHECK(f32_bits(got[j]) == f32_bits(e0));
                CHECK(f32_bits(got[j + 16]) == f32_bits(e1));
            }
        }
    }
    {
        constexpr int kBlocks = 257;
        std::vector<uint8_t> raw((size_t)kBlocks * sizeof(qg::block_q8_0));
        for (auto& b : raw) b = (uint8_t)xorshift32(rng);
        for (int ib = 0; ib < kBlocks; ++ib) {
            uint16_t h = (uint16_t)(xorshift32(rng) & 0xFFFFu);
            if ((h & 0x7C00u) == 0x7C00u) h &= 0x7BFFu;
            if (ib == 0) h = 0x8000u;
            std::memcpy(raw.data() + (size_t)ib * sizeof(qg::block_q8_0), &h, sizeof(h));
        }
        for (int ib = 0; ib < kBlocks; ++ib) {
            const uint8_t* p = raw.data() + (size_t)ib * sizeof(qg::block_q8_0);
            const uint16_t db = (uint16_t)(p[0] | ((uint16_t)p[1] << 8));
            const float d = bits_f32(ref_fp16_bits(db));
            float got[qg::kQK8_0];
            qg::unpack_q8_0_block(p, got);
            for (int j = 0; j < 32; ++j) {
                const float ex = (float)(int8_t)p[2 + j] * d;
                CHECK(f32_bits(got[j]) == f32_bits(ex));
            }
        }
    }
    // ROCMFP4_FAST (17 B) with UE4M3 scale in byte 16.
    {
        constexpr int kBlocks = 257;
        std::vector<uint8_t> raw((size_t)kBlocks * sizeof(qg::block_rocmfp4_fast));
        for (auto& b : raw) b = (uint8_t)xorshift32(rng);
        for (int ib = 0; ib < kBlocks; ++ib) {
            uint8_t e = (uint8_t)(xorshift32(rng) & 0xFFu);
            if (ib == 0) e = 0x00u;
            if (ib == 1) e = 0x7Eu;
            if (ib == 2) e = 0x7Fu;  // invalid -> 0.0f
            raw[(size_t)ib * sizeof(qg::block_rocmfp4_fast) + 16] = e;
        }
        for (int ib = 0; ib < kBlocks; ++ib) {
            const uint8_t* p = raw.data() + (size_t)ib * sizeof(qg::block_rocmfp4_fast);
            const float d = bits_f32(ref_ue4m3_bits(p[16]));
            float got[qg::kQKRocmFp4];
            qg::unpack_rocmfp4_fast_block(p, got);
            for (int j = 0; j < 16; ++j) {
                const uint8_t byte = p[j];
                const float e0 = (float)kCodebook10[byte & 0x0Fu] * d;
                const float e1 = (float)kCodebook10[byte >> 4] * d;
                CHECK(f32_bits(got[j]) == f32_bits(e0));
                CHECK(f32_bits(got[j + 16]) == f32_bits(e1));
            }
        }
    }
    // Q8_0_ROCMFPX (33 B) with UE4M3 scale in byte 32.
    {
        constexpr int kBlocks = 257;
        std::vector<uint8_t> raw((size_t)kBlocks * sizeof(qg::block_rocmfp8));
        for (auto& b : raw) b = (uint8_t)xorshift32(rng);
        for (int ib = 0; ib < kBlocks; ++ib) {
            uint8_t e = (uint8_t)(xorshift32(rng) & 0xFFu);
            if (ib == 0) e = 0x00u;
            if (ib == 1) e = 0x7Eu;
            if (ib == 2) e = 0x80u;  // invalid -> 0.0f
            raw[(size_t)ib * sizeof(qg::block_rocmfp8) + 32] = e;
        }
        for (int ib = 0; ib < kBlocks; ++ib) {
            const uint8_t* p = raw.data() + (size_t)ib * sizeof(qg::block_rocmfp8);
            const float d = bits_f32(ref_ue4m3_bits(p[32]));
            float got[qg::kQKRocmFp8];
            qg::unpack_q8_0_rocmfpx_block(p, got);
            for (int j = 0; j < 32; ++j) {
                const float ex = (float)(int8_t)p[j] * d;
                CHECK(f32_bits(got[j]) == f32_bits(ex));
            }
        }
    }
    CHECK(sizeof(qg::block_q4_0) == 18);
    CHECK(sizeof(qg::block_q8_0) == 34);
    CHECK(sizeof(qg::block_rocmfp4_fast) == 17);
    CHECK(sizeof(qg::block_rocmfp8) == 33);
}

// ---- 3. Q6_K planar repack 0-ULP + prefix slice + -0.0f sign ----
// Independent canonical ggml Q6_K element decode for element `col_in_sb` (0..255).
static float ref_q6k_legacy_elem(const uint8_t* sb, int col_in_sb) {
    const int n = col_in_sb >> 7;
    const int l = col_in_sb & 31;
    const int is = l >> 4;
    const int grp = (col_in_sb >> 5) & 3;
    const uint8_t ql = sb[(grp & 1) * 32 + l + n * 64];
    const uint8_t qh = sb[128 + n * 32 + l];
    const int q_lo = (grp >= 2) ? (ql >> 4) : (ql & 0x0Fu);
    const int q = (int)(q_lo | (((qh >> (2 * grp)) & 3u) << 4)) - 32;
    const int sc = (int)(int8_t)sb[192 + n * 8 + is + 2 * grp];
    const uint16_t db = (uint16_t)(sb[208] | ((uint16_t)sb[209] << 8));
    const float d = bits_f32(ref_fp16_bits(db));
    return d * (float)(sc * q);
}

static void fill_random_q6k(std::vector<uint8_t>& src, uint32_t& rng, bool include_edge_zero) {
    for (auto& b : src) b = (uint8_t)xorshift32(rng);
    const size_t n_sb = src.size() / qg::kQ6kSbBytes;
    for (size_t sb = 0; sb < n_sb; ++sb) {
        uint8_t* p = src.data() + sb * qg::kQ6kSbBytes;
        uint16_t h = (uint16_t)(xorshift32(rng) & 0xFFFFu);
        if ((h & 0x7C00u) == 0x7C00u) h &= 0x7BFFu;
        std::memcpy(p + 208, &h, sizeof(h));
    }
    if (include_edge_zero && n_sb > 0) {
        // q == 0 for every element (ql nibbles 0, qh 0xAA -> high bits 2 -> raw 32 -> q=0)
        // with d = -0.0f: d * (float)(sc * 0) must preserve the -0.0f sign bit.
        uint8_t* p = src.data();
        std::memset(p, 0x00, 128);
        std::memset(p + 128, 0xAA, 64);
        for (size_t i = 0; i < 16; ++i) p[192 + i] = (uint8_t)(i & 1 ? 0x80u : 0x7Fu);
        const uint16_t neg_zero = 0x8000u;
        std::memcpy(p + 208, &neg_zero, sizeof(neg_zero));
    }
}

static void test_q6k_planar() {
    uint32_t rng = 0xAC40DA02u;
    // Full tensor case.
    {
        const int64_t rows = 32, nsb_row = 3;
        const int64_t n_sb = rows * nsb_row;
        std::vector<uint8_t> src((size_t)n_sb * qg::kQ6kSbBytes);
        fill_random_q6k(src, rng, true);
        const qg::Q6KPlaneLayout lay = qg::q6k_plane_layout(rows, nsb_row);
        CHECK(lay.plane_rows == rows);
        CHECK(lay.slice_rows == rows);
        CHECK(lay.n_sb == n_sb);
        CHECK(lay.total_bytes() == (size_t)n_sb * qg::kQ6kSbBytes);
        std::vector<uint8_t> packed(lay.total_bytes(), 0u);
        qg::repack_q6k_planes_host(src.data(), packed.data(), lay);
        const uint8_t* p1 = packed.data() + lay.p1_off;
        const uint8_t* p2 = packed.data() + lay.p2_off;
        const uint8_t* p3 = packed.data() + lay.p3_off;
        for (int64_t row = 0; row < rows; ++row) {
            for (int64_t col = 0; col < nsb_row * 256; ++col) {
                const int64_t sb_in_row = col / 256;
                const int elem = (int)(col % 256);
                const uint8_t* legacy = src.data() + (size_t)(row * nsb_row + sb_in_row) * qg::kQ6kSbBytes;
                const float got = qg::unpack_q6k_planar_elem(p1, p2, p3, lay, row, col);
                const float ex = ref_q6k_legacy_elem(legacy, elem);
                if (f32_bits(got) != f32_bits(ex)) {
                    check_true(false, "q6k full planar elem mismatch", __LINE__);
                    if (g_failures >= 20) return;
                }
            }
        }
        // Explicit -0.0f sign-bit check on the edge superblock.
        const float edge = qg::unpack_q6k_planar_elem(p1, p2, p3, lay, 0, 0);
        CHECK((f32_bits(edge) & 0x7FFFFFFFu) == 0u);
        CHECK(f32_bits(edge) == 0x80000000u);
    }
    // Truncated prefix-slice case: plane offsets must stay anchored to plane_rows.
    {
        const int64_t plane_rows = 64, nsb_row = 4, slice_rows = 16;
        const int64_t full_sb = plane_rows * nsb_row;
        std::vector<uint8_t> src((size_t)full_sb * qg::kQ6kSbBytes);
        fill_random_q6k(src, rng, true);
        const qg::Q6KPlaneLayout alloc_lay = qg::q6k_plane_layout(plane_rows, nsb_row);
        std::vector<uint8_t> packed(alloc_lay.total_bytes(), 0u);
        qg::repack_q6k_planes_host(src.data(), packed.data(), alloc_lay);
        const qg::Q6KPlaneLayout slice_lay = qg::q6k_plane_layout(plane_rows, nsb_row, slice_rows);
        CHECK(slice_lay.plane_rows == plane_rows);
        CHECK(slice_lay.slice_rows == slice_rows);
        CHECK(slice_lay.slice_sb == slice_rows * nsb_row);
        CHECK(slice_lay.p1_off == alloc_lay.p1_off);
        CHECK(slice_lay.p2_off == alloc_lay.p2_off);
        CHECK(slice_lay.p3_off == alloc_lay.p3_off);
        CHECK(slice_lay.total_bytes() == alloc_lay.total_bytes());
        const uint8_t* p1 = packed.data() + slice_lay.p1_off;
        const uint8_t* p2 = packed.data() + slice_lay.p2_off;
        const uint8_t* p3 = packed.data() + slice_lay.p3_off;
        for (int64_t row = 0; row < slice_rows; ++row) {
            for (int64_t col = 0; col < nsb_row * 256; ++col) {
                const int64_t sb_in_row = col / 256;
                const int elem = (int)(col % 256);
                const uint8_t* legacy = src.data() + (size_t)(row * nsb_row + sb_in_row) * qg::kQ6kSbBytes;
                const float got = qg::unpack_q6k_planar_elem(p1, p2, p3, slice_lay, row, col);
                const float ex = ref_q6k_legacy_elem(legacy, elem);
                if (f32_bits(got) != f32_bits(ex)) {
                    check_true(false, "q6k slice planar elem mismatch", __LINE__);
                    if (g_failures >= 20) return;
                }
            }
        }
        // Prefix repack directly through slice layout (only slice rows written).
        std::vector<uint8_t> packed_slice(slice_lay.total_bytes(), 0u);
        qg::repack_q6k_planes_host(src.data(), packed_slice.data(), slice_lay);
        for (int64_t row = 0; row < slice_rows; ++row) {
            for (int64_t col = 0; col < nsb_row * 256; ++col) {
                const int64_t sb_in_row = col / 256;
                const int elem = (int)(col % 256);
                const uint8_t* legacy = src.data() + (size_t)(row * nsb_row + sb_in_row) * qg::kQ6kSbBytes;
                const float got = qg::unpack_q6k_planar_elem(
                    packed_slice.data() + slice_lay.p1_off,
                    packed_slice.data() + slice_lay.p2_off,
                    packed_slice.data() + slice_lay.p3_off,
                    slice_lay, row, col);
                const float ex = ref_q6k_legacy_elem(legacy, elem);
                if (f32_bits(got) != f32_bits(ex)) {
                    check_true(false, "q6k slice repack elem mismatch", __LINE__);
                    if (g_failures >= 20) return;
                }
            }
        }
    }
}

// ---- 4. WMMA lane mappings + tile reference ----
static void test_wmma() {
    const hw::Arch archs[2] = {hw::Arch::Gfx11, hw::Arch::Gfx12};
    for (hw::Arch arch : archs) {
        int seen[16][16] = {};
        bool bijection = true;
        for (int lane = 0; lane < 32; ++lane) {
            for (int r = 0; r < 8; ++r) {
                const int m = hw::acc_m_for(arch, r, lane);
                const int n = hw::acc_n_for(arch, r, lane);
                if (m < 0 || m >= 16 || n < 0 || n >= 16) {
                    bijection = false;
                    continue;
                }
                if (seen[m][n] != 0) bijection = false;
                ++seen[m][n];
                // Explicit cross-check against production formulas.
                if (arch == hw::Arch::Gfx11) {
                    bijection = bijection && (m == 2 * r + (lane >> 4)) && (n == (lane & 15));
                } else {
                    bijection = bijection && (m == 8 * (lane >> 4) + r) && (n == (lane & 15));
                }
            }
        }
        for (int m = 0; m < 16; ++m) {
            for (int n = 0; n < 16; ++n) {
                if (seen[m][n] != 1) bijection = false;
            }
        }
        CHECK(bijection);
    }

    uint32_t rng = 0xAC40DA03u;
    uint16_t a[16][16], b[16][16];
    int ai[16][16], bi[16][16];
    for (int m = 0; m < 16; ++m) {
        for (int k = 0; k < 16; ++k) {
            ai[m][k] = (int)(xorshift32(rng) % 17u) - 8;  // -8..8
            bi[m][k] = (int)(xorshift32(rng) % 17u) - 8;
            a[m][k] = f32_to_f16_rn((float)ai[m][k] * 0.0625f);
            b[m][k] = f32_to_f16_rn((float)bi[m][k] * 0.0625f);
        }
    }
    // Direct 16x16x16 reference vs exact integer accumulation (values are k/16, products exact).
    float c[16][16] = {};
    hw::wmma_f16_ref_16x16x16(a, b, c);
    for (int m = 0; m < 16; ++m) {
        for (int n = 0; n < 16; ++n) {
            int sum = 0;
            for (int k = 0; k < 16; ++k) sum += ai[m][k] * bi[n][k];
            const float ex = (float)sum * (1.0f / 256.0f);
            CHECK(f32_bits(c[m][n]) == f32_bits(ex));
        }
    }
    // Accumulation into a pre-existing exact accumulator tile.
    float cin[16][16], cout[16][16];
    for (int m = 0; m < 16; ++m) {
        for (int n = 0; n < 16; ++n) {
            const int ci = (m * 5 + n * 3) % 17 - 8;
            cin[m][n] = (float)ci * 0.0625f;
            cout[m][n] = cin[m][n];
        }
    }
    hw::wmma_f16_ref_16x16x16(a, b, cout);
    for (int m = 0; m < 16; ++m) {
        for (int n = 0; n < 16; ++n) {
            int sum = 0;
            for (int k = 0; k < 16; ++k) sum += ai[m][k] * bi[n][k];
            const int ci = (m * 5 + n * 3) % 17 - 8;
            const float ex = (float)(sum + ci * 16) * (1.0f / 256.0f);
            CHECK(f32_bits(cout[m][n]) == f32_bits(ex));
        }
    }
    // Lane-register reference + inverse mapping reconstruction under both architectures.
    // Use zero accumulators (non-zero accumulation is verified above via direct ref).
    {
        float zero_in[32][8] = {};
        float regs11[32][8], regs12[32][8];
        hw::wmma_f16_ref_lane_regs<hw::Arch::Gfx11>(a, b, zero_in, regs11);
        hw::wmma_f16_ref_lane_regs<hw::Arch::Gfx12>(a, b, zero_in, regs12);
        for (int lane = 0; lane < 32; ++lane) {
            for (int r = 0; r < 8; ++r) {
                const int m11 = hw::acc_m_for(hw::Arch::Gfx11, r, lane);
                const int n11 = hw::acc_n_for(hw::Arch::Gfx11, r, lane);
                const int m12 = hw::acc_m_for(hw::Arch::Gfx12, r, lane);
                const int n12 = hw::acc_n_for(hw::Arch::Gfx12, r, lane);
                if (m11 >= 0 && m11 < 16) CHECK(f32_bits(regs11[lane][r]) == f32_bits(c[m11][n11]));
                if (m12 >= 0 && m12 < 16) CHECK(f32_bits(regs12[lane][r]) == f32_bits(c[m12][n12]));
            }
        }
    }
    // LDS padding helpers.
    CHECK(hw::lds_pad_stride(256) == 264);
    CHECK(hw::lds_pad_stride(128) == 136);
    CHECK(hw::lds_pad_stride(64) == 72);
    CHECK(hw::lds_tile_halves(64, 264) == 64 * 264);
}

int main() {
    test_scalar_scale_codecs();
    test_block_unpackers();
    test_q6k_planar();
    test_wmma();
    if (g_failures != 0) {
        std::fprintf(stderr, "FAIL test_unify_quant_wmma: %d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("PASS test_unify_quant_wmma: scalar codecs (65536 fp16 + 256 UE4M3), "
                "Q4_0/Q8_0/ROCMFP4_FAST/Q8_0_ROCMFPX 0-ULP, Q6_K planar+slice 0-ULP, "
                "gfx11+gfx12 WMMA bijection+ref 0-ULP\n");
    return 0;
}
