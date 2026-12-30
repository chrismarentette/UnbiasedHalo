// Host-only 0-ULP parity & RED negctl test for NemoChonk Q6_K load-time plane repack
// (unbiased-halo:2e8b61 / Card C1).
//
// Exercises the exact production bit-packing & unpacking helpers from nc_q6k_planar.cuh
// (zero copy-pasted math) and avoids all strict-aliasing UB via std::memcpy.
// Compiles cleanly under g++-15 and clang++-21 with -Wall -Wextra -Werror -Wstrict-aliasing=2
// and -fsanitize=address,undefined / -fsanitize=thread.
#include "nc_q6k_planar.cuh"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace strata::nemochonk;

static inline uint32_t xorshift32(uint32_t& state) {
    uint32_t x = state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    state = x;
    return x;
}

static inline uint32_t f32_to_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

static inline float bits_to_f32(uint32_t u) {
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

static inline float f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    int32_t exp = (int32_t)((h >> 10) & 0x1Fu);
    uint32_t mant = h & 0x03FFu;
    if (exp == 0) {
        if (mant == 0u) return bits_to_f32(sign);
        while ((mant & 0x0400u) == 0u) {
            mant <<= 1;
            exp -= 1;
        }
        exp += 1;
        mant &= ~0x0400u;
    } else if (exp == 31) {
        return bits_to_f32(sign | 0x7F800000u | (mant << 13));
    }
    const uint32_t fexp = (uint32_t)(exp + 112) << 23;
    return bits_to_f32(sign | fexp | (mant << 13));
}

// Strict-aliasing-safe signed int8 dot product (no reinterpret_cast).
static inline int dp4a_s8(int a, int b, int c) {
    int8_t pa[4] = {};
    int8_t pb[4] = {};
    std::memcpy(pa, &a, sizeof(pa));
    std::memcpy(pb, &b, sizeof(pb));
    uint32_t acc = (uint32_t)c;
    for (int i = 0; i < 4; ++i) {
        acc += (uint32_t)((int32_t)pa[i] * (int32_t)pb[i]);
    }
    return (int)acc;
}

enum class NegCtlMode {
    None,
    FlipP1,
    FlipP2,
    FlipP3,
};

static int run_parity_case(const char* name, size_t n_rows, size_t nsb_row,
                           const std::vector<uint8_t>& src,
                           NegCtlMode negctl, uint32_t& rng, int& total_checks) {
    const size_t n_sb = n_rows * nsb_row;
    const NcQ6kPlaneLayout lay = nc_q6k_plane_layout((int64_t)n_sb);
    if (lay.total_bytes() != n_sb * NC_Q6K_SB_BYTES) {
        std::fprintf(stderr, "FAIL layout size mismatch case=%s\n", name);
        return 1;
    }
    if ((lay.p1_off & 15u) != 0u || (lay.p2_off & 15u) != 0u || (lay.p3_off & 15u) != 0u) {
        std::fprintf(stderr, "FAIL plane alignment case=%s\n", name);
        return 1;
    }

    // Repack into contiguous planar [P1 | P2 | P3] layout matching GPU production buffers.
    std::vector<uint8_t> packed(lay.total_bytes(), 0u);
    uint8_t* p1 = packed.data() + lay.p1_off;
    uint8_t* p2 = packed.data() + lay.p2_off;
    uint8_t* p3 = packed.data() + lay.p3_off;
    nc_q6k_repack_planes_host(src.data(), p1, p2, p3, n_sb);

    if (negctl == NegCtlMode::FlipP1) {
        p1[0] ^= 0x01u;
    } else if (negctl == NegCtlMode::FlipP2) {
        p2[0] ^= 0x01u;
    } else if (negctl == NegCtlMode::FlipP3) {
        p3[0] ^= 0x01u;
    }

    for (size_t row = 0; row < n_rows; ++row) {
        const size_t row_sb0 = row * nsb_row;
        const uint8_t* rp1 = p1 + row_sb0 * NC_Q6K_P1_BYTES;
        const uint8_t* rp2 = p2 + row_sb0 * NC_Q6K_P2_BYTES;
        const uint8_t* rp3 = p3 + row_sb0 * NC_Q6K_P3_BYTES;
        for (size_t sb = 0; sb < nsb_row; ++sb) {
            const uint8_t* p = src.data() + (row_sb0 + sb) * NC_Q6K_SB_BYTES;
            for (int u = 0; u < 16; ++u) {
                int qv_ref[4] = {}, sc_ref[4] = {};
                int qv_got[4] = {}, sc_got[4] = {};
                uint16_t d_bits_ref = 0, d_bits_got = 0;

                nc_q6k_decode_legacy_lane(p, u, qv_ref, sc_ref, d_bits_ref);
                nc_q6k_decode_packed_lane(rp1, rp2, rp3, sb, u, qv_got, sc_got, d_bits_got);

                const float d_ref = f16_to_f32(d_bits_ref);
                const float d_got = f16_to_f32(d_bits_got);
                ++total_checks;

                if (d_bits_ref != d_bits_got || f32_to_bits(d_ref) != f32_to_bits(d_got)) {
                    std::fprintf(stderr, "FAIL d mismatch case=%s row=%zu sb=%zu u=%d (0x%04x vs 0x%04x)\n",
                                 name, row, sb, u, (unsigned)d_bits_ref, (unsigned)d_bits_got);
                    return 1;
                }
                for (int k = 0; k < 4; ++k) {
                    if (qv_ref[k] != qv_got[k] || sc_ref[k] != sc_got[k]) {
                        std::fprintf(stderr, "FAIL qv/sc mismatch case=%s row=%zu sb=%zu u=%d k=%d\n",
                                     name, row, sb, u, k);
                        return 1;
                    }
                }
                const int aq[4] = {
                    (int)xorshift32(rng), (int)xorshift32(rng),
                    (int)xorshift32(rng), (int)xorshift32(rng)
                };
                const float da[4] = {0.25f, -0.5f, 0.75f, -1.0f};
                float a_ref = 0.0f, a_got = 0.0f;
                for (int k = 0; k < 4; ++k) {
                    a_ref = std::fmaf((float)(sc_ref[k] * dp4a_s8(qv_ref[k], aq[k], 0)), d_ref * da[k], a_ref);
                    a_got = std::fmaf((float)(sc_got[k] * dp4a_s8(qv_got[k], aq[k], 0)), d_got * da[k], a_got);
                }
                if (f32_to_bits(a_ref) != f32_to_bits(a_got)) {
                    std::fprintf(stderr, "FAIL dot mismatch case=%s row=%zu sb=%zu u=%d\n",
                                 name, row, sb, u);
                    return 1;
                }

                // Also verify element-wise dequant layout matches canonical ggml Q6_K formula.
                int n = 0, up = 0, sub = 0, sc_idx = 0;
                nc_q6k_lane_coords(u, n, up, sub, sc_idx);
                (void)sub; (void)sc_idx;
                for (int k = 0; k < 4; ++k) {
                    uint8_t qbytes[4] = {};
                    const uint32_t word = (uint32_t)qv_got[k];
                    std::memcpy(qbytes, &word, sizeof(qbytes));
                    for (int b = 0; b < 4; ++b) {
                        const int l = 4 * up + b;
                        const uint8_t ql = (k & 1) ? p[64 * n + 32 + l] : p[64 * n + l];
                        const uint8_t qh = p[128 + 32 * n + l];
                        const int q_lo = (k < 2) ? (ql & 0x0Fu) : ((ql >> 4) & 0x0Fu);
                        const int q_hi = ((qh >> (2 * k)) & 0x03u) << 4;
                        const int q_canon = (q_lo | q_hi) - 32;
                        const int q_packed = (int)(int8_t)qbytes[b];
                        if (q_canon != q_packed) {
                            std::fprintf(stderr, "FAIL elem q mismatch case=%s row=%zu sb=%zu u=%d k=%d b=%d (%d vs %d)\n",
                                         name, row, sb, u, k, b, q_canon, q_packed);
                            return 1;
                        }
                    }
                }
            }
        }
    }
    return 0;
}

int main(int argc, char** argv) {
    NegCtlMode negctl = NegCtlMode::None;
    if (argc > 1) {
        if (std::strcmp(argv[1], "--negctl-p1") == 0) {
            negctl = NegCtlMode::FlipP1;
        } else if (std::strcmp(argv[1], "--negctl-p2") == 0 || std::strcmp(argv[1], "--negctl") == 0) {
            negctl = NegCtlMode::FlipP2;
        } else if (std::strcmp(argv[1], "--negctl-p3") == 0) {
            negctl = NegCtlMode::FlipP3;
        } else {
            std::fprintf(stderr, "Usage: %s [--negctl-p1|--negctl-p2|--negctl-p3]\n", argv[0]);
            return 2;
        }
    }

    uint32_t rng = 0x2E8B61C1u;
    int total_checks = 0;

    // Case 1: Bulk randomized multi-row matrix (2048 superblocks across 256 rows x 8 sb/row).
    {
        constexpr size_t kRows = 256, kNsbRow = 8, kNSb = kRows * kNsbRow;
        std::vector<uint8_t> src(kNSb * NC_Q6K_SB_BYTES);
        for (size_t i = 0; i < src.size(); ++i) {
            src[i] = (uint8_t)(xorshift32(rng) & 0xFFu);
        }
        // Avoid NaN/Inf in d half values for deterministic 0-ULP bit compare.
        for (size_t sb = 0; sb < kNSb; ++sb) {
            uint16_t h = (uint16_t)(xorshift32(rng) & 0x7BFFu);
            if ((h & 0x7C00u) == 0x7C00u) h &= 0x7BFFu;
            std::memcpy(src.data() + sb * NC_Q6K_SB_BYTES + 208u, &h, sizeof(h));
        }
        if (run_parity_case("bulk_256x8", kRows, kNsbRow, src, negctl, rng, total_checks) != 0) {
            return 1;
        }
    }

    // Case 2: Odd superblock count & edge values (zeros, 0xFF, subnormal fp16 d, -0.0f, -128..127 scales).
    {
        constexpr size_t kRows = 17, kNsbRow = 1, kNSb = kRows * kNsbRow;
        std::vector<uint8_t> src(kNSb * NC_Q6K_SB_BYTES, 0u);
        for (size_t sb = 0; sb < kNSb; ++sb) {
            uint8_t* p = src.data() + sb * NC_Q6K_SB_BYTES;
            if (sb == 0) {
                // all-zero + +0.0f
            } else if (sb == 1) {
                std::memset(p, 0xFF, 208u);
                const uint16_t neg_zero = 0x8000u;
                std::memcpy(p + 208u, &neg_zero, sizeof(neg_zero));
            } else if (sb == 2) {
                // smallest positive subnormal fp16
                for (size_t i = 0; i < 208u; ++i) p[i] = (uint8_t)(i & 0xFFu);
                const uint16_t sub = 0x0001u;
                std::memcpy(p + 208u, &sub, sizeof(sub));
            } else if (sb == 3) {
                // largest negative subnormal fp16 + extreme signed scales
                for (size_t i = 0; i < 192u; ++i) p[i] = (uint8_t)((i * 37u) & 0xFFu);
                for (size_t i = 0; i < 16u; ++i) p[192u + i] = (uint8_t)((i & 1u) ? 0x80u : 0x7Fu);
                const uint16_t sub_neg = 0x83FFu;
                std::memcpy(p + 208u, &sub_neg, sizeof(sub_neg));
            } else {
                for (size_t i = 0; i < 208u; ++i) p[i] = (uint8_t)(xorshift32(rng) & 0xFFu);
                uint16_t h = (uint16_t)(xorshift32(rng) & 0xFFFFu);
                if ((h & 0x7C00u) == 0x7C00u) h &= 0x7BFFu;
                std::memcpy(p + 208u, &h, sizeof(h));
            }
        }
        if (run_parity_case("edge_17x1", kRows, kNsbRow, src, NegCtlMode::None, rng, total_checks) != 0) {
            return 1;
        }
    }

    // Case 3: Multi-row odd stride (16 rows x 3 sb/row = 48 sb, K = 768).
    {
        constexpr size_t kRows = 16, kNsbRow = 3, kNSb = kRows * kNsbRow;
        std::vector<uint8_t> src(kNSb * NC_Q6K_SB_BYTES);
        for (size_t i = 0; i < src.size(); ++i) src[i] = (uint8_t)(xorshift32(rng) & 0xFFu);
        for (size_t sb = 0; sb < kNSb; ++sb) {
            uint16_t h = (uint16_t)(xorshift32(rng) & 0xFFFFu);
            if ((h & 0x7C00u) == 0x7C00u) h &= 0x7BFFu;
            std::memcpy(src.data() + sb * NC_Q6K_SB_BYTES + 208u, &h, sizeof(h));
        }
        if (run_parity_case("stride_16x3", kRows, kNsbRow, src, NegCtlMode::None, rng, total_checks) != 0) {
            return 1;
        }
    }

    std::printf("PASS test_nc_q6k_repack_0ulp: %d/%d checks 0-ULP exact (210B/sb, shared nc_q6k_planar.cuh)\n",
                total_checks, total_checks);
    return 0;
}
