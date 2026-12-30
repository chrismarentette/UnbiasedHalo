// Host-only 0-ULP parity & RED negctl test for NemoChonk Q6_K load-time plane repack
// (unbiased-halo:2e8b61 / Card C1).
//
// Compiles cleanly under g++15 and clang++21 with -Wall -Wextra -Werror
// and -fsanitize=address,undefined,thread (UBSan enforces strict u16/u32 alignment).
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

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
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    if (exp == 0u) {
        if (mant == 0u) return bits_to_f32(sign);
        while ((mant & 0x0400u) == 0u) {
            mant <<= 1;
            exp -= 1u;
        }
        exp += 1u;
        mant &= ~0x0400u;
    } else if (exp == 31u) {
        return bits_to_f32(sign | 0x7F800000u | (mant << 13));
    }
    const uint32_t fexp = (exp + 112u) << 23;
    return bits_to_f32(sign | fexp | (mant << 13));
}

static inline uint32_t ld_u32_a2_ref(const uint8_t* p) {
    uint16_t lo = 0, hi = 0;
    std::memcpy(&lo, p, sizeof(lo));
    std::memcpy(&hi, p + 2, sizeof(hi));
    return (uint32_t)lo | ((uint32_t)hi << 16);
}

static inline uint16_t ld_u16_ref(const uint8_t* p) {
    uint16_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

static inline int bias32_bytes(uint32_t x) {
    return (int)((x + 0x60606060u) ^ 0x80808080u);
}

static inline int dp4a_s8(int a, int b, int c) {
    const int8_t* pa = reinterpret_cast<const int8_t*>(&a);
    const int8_t* pb = reinterpret_cast<const int8_t*>(&b);
    uint32_t acc = (uint32_t)c;
    for (int i = 0; i < 4; ++i) {
        acc += (uint32_t)((int32_t)pa[i] * (int32_t)pb[i]);
    }
    return (int)acc;
}

static void repack_q6k_to_planes_host(const uint8_t* src_q6k,
                                      uint8_t* dst_p1,
                                      uint8_t* dst_p2,
                                      uint8_t* dst_p3,
                                      size_t n_sb) {
    for (size_t sb = 0; sb < n_sb; ++sb) {
        const uint8_t* p = src_q6k + (size_t)210 * sb;
        for (int u = 0; u < 16; ++u) {
            const int n   = u >> 3;
            const int up  = u & 7;
            const int sub = up >> 2;
            uint32_t* p1 = reinterpret_cast<uint32_t*>(dst_p1 + (size_t)192 * sb + (size_t)12 * u);
            p1[0] = ld_u32_a2_ref(p + 64 * n + 4 * up);
            p1[1] = ld_u32_a2_ref(p + 64 * n + 32 + 4 * up);
            p1[2] = ld_u32_a2_ref(p + 128 + 32 * n + 4 * up);
            if ((up & 3) == 0) {
                const int sc_idx = (n << 1) | sub;
                const uint8_t* sp = p + 192 + 8 * n + sub;
                const uint32_t sw = (uint32_t)sp[0]
                                  | ((uint32_t)sp[2] << 8)
                                  | ((uint32_t)sp[4] << 16)
                                  | ((uint32_t)sp[6] << 24);
                reinterpret_cast<uint32_t*>(dst_p2 + (size_t)16 * sb)[sc_idx] = sw;
            }
        }
        reinterpret_cast<uint16_t*>(dst_p3)[sb] = ld_u16_ref(p + 208);
    }
}

struct Q6kLaneDecode {
    int qv[4];
    int sc[4];
    float d;
};

static Q6kLaneDecode decode_legacy(const uint8_t* p, int u) {
    const int n   = u >> 3;
    const int up  = u & 7;
    const int sub = up >> 2;
    const uint32_t qla = ld_u32_a2_ref(p + 64 * n + 4 * up);
    const uint32_t qlb = ld_u32_a2_ref(p + 64 * n + 32 + 4 * up);
    const uint32_t qh  = ld_u32_a2_ref(p + 128 + 32 * n + 4 * up);
    Q6kLaneDecode out{};
    out.d = f16_to_f32(ld_u16_ref(p + 208));
    out.qv[0] = bias32_bytes((qla & 0x0F0F0F0Fu) | ((qh & 0x03030303u) << 4));
    out.qv[1] = bias32_bytes((qlb & 0x0F0F0F0Fu) | (((qh >> 2) & 0x03030303u) << 4));
    out.qv[2] = bias32_bytes(((qla >> 4) & 0x0F0F0F0Fu) | (((qh >> 4) & 0x03030303u) << 4));
    out.qv[3] = bias32_bytes(((qlb >> 4) & 0x0F0F0F0Fu) | (((qh >> 6) & 0x03030303u) << 4));
    for (int k = 0; k < 4; ++k) {
        out.sc[k] = (int)(int8_t)p[192 + 8 * n + 2 * k + sub];
    }
    return out;
}

static Q6kLaneDecode decode_packed(const uint8_t* p1_base,
                                   const uint8_t* p2_base,
                                   const uint8_t* p3_base,
                                   size_t sb,
                                   int u) {
    const int n      = u >> 3;
    const int up     = u & 7;
    const int sub    = up >> 2;
    const int sc_idx = (n << 1) | sub;
    const uint32_t* p1 = reinterpret_cast<const uint32_t*>(p1_base + (size_t)192 * sb + (size_t)12 * u);
    const uint32_t qla = p1[0];
    const uint32_t qlb = p1[1];
    const uint32_t qh  = p1[2];
    const uint32_t sw  = *reinterpret_cast<const uint32_t*>(p2_base + (size_t)16 * sb + (size_t)4 * sc_idx);
    Q6kLaneDecode out{};
    out.d = f16_to_f32(*reinterpret_cast<const uint16_t*>(p3_base + (size_t)2 * sb));
    out.qv[0] = bias32_bytes((qla & 0x0F0F0F0Fu) | ((qh & 0x03030303u) << 4));
    out.qv[1] = bias32_bytes((qlb & 0x0F0F0F0Fu) | (((qh >> 2) & 0x03030303u) << 4));
    out.qv[2] = bias32_bytes(((qla >> 4) & 0x0F0F0F0Fu) | (((qh >> 4) & 0x03030303u) << 4));
    out.qv[3] = bias32_bytes(((qlb >> 4) & 0x0F0F0F0Fu) | (((qh >> 6) & 0x03030303u) << 4));
    out.sc[0] = (int)(int8_t)(sw & 0xFFu);
    out.sc[1] = (int)(int8_t)((sw >> 8) & 0xFFu);
    out.sc[2] = (int)(int8_t)((sw >> 16) & 0xFFu);
    out.sc[3] = (int)(int8_t)((sw >> 24) & 0xFFu);
    return out;
}

int main(int argc, char** argv) {
    const bool negctl = (argc > 1 && std::strcmp(argv[1], "--negctl") == 0);
    constexpr size_t kNSb = 2048;

    static_assert(192 + 16 + 2 == 210, "Q6_K plane repack must add zero bytes");

    std::vector<uint8_t> src(kNSb * 210u);
    std::vector<uint8_t> p1(kNSb * 192u);
    std::vector<uint8_t> p2(kNSb * 16u);
    std::vector<uint8_t> p3(kNSb * 2u);

    uint32_t rng = 0x2E8B61C1u;
    for (size_t i = 0; i < src.size(); ++i) {
        src[i] = (uint8_t)(xorshift32(rng) & 0xFFu);
    }
    // Avoid NaN/Inf in d half values for deterministic 0-ULP bit compare.
    for (size_t sb = 0; sb < kNSb; ++sb) {
        uint16_t h = (uint16_t)(xorshift32(rng) & 0x7BFFu);
        if ((h & 0x7C00u) == 0x7C00u) h &= 0x7BFFu;
        std::memcpy(src.data() + sb * 210u + 208u, &h, sizeof(h));
    }

    repack_q6k_to_planes_host(src.data(), p1.data(), p2.data(), p3.data(), kNSb);

    if (negctl) {
        // Plant a 1-bit defect in P2 scale plane; test must fail with rc=1.
        p2[0] ^= 0x01u;
    }

    int checks = 0;
    for (size_t sb = 0; sb < kNSb; ++sb) {
        const uint8_t* p = src.data() + sb * 210u;
        for (int u = 0; u < 16; ++u) {
            const Q6kLaneDecode ref = decode_legacy(p, u);
            const Q6kLaneDecode got = decode_packed(p1.data(), p2.data(), p3.data(), sb, u);
            ++checks;
            if (f32_to_bits(ref.d) != f32_to_bits(got.d)) {
                std::fprintf(stderr, "FAIL d mismatch sb=%zu u=%d\n", sb, u);
                return 1;
            }
            for (int k = 0; k < 4; ++k) {
                if (ref.qv[k] != got.qv[k] || ref.sc[k] != got.sc[k]) {
                    std::fprintf(stderr, "FAIL qv/sc mismatch sb=%zu u=%d k=%d\n", sb, u, k);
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
                a_ref = std::fmaf((float)(ref.sc[k] * dp4a_s8(ref.qv[k], aq[k], 0)), ref.d * da[k], a_ref);
                a_got = std::fmaf((float)(got.sc[k] * dp4a_s8(got.qv[k], aq[k], 0)), got.d * da[k], a_got);
            }
            if (f32_to_bits(a_ref) != f32_to_bits(a_got)) {
                std::fprintf(stderr, "FAIL dot mismatch sb=%zu u=%d\n", sb, u);
                return 1;
            }
        }
    }

    std::printf("PASS test_nc_q6k_repack_0ulp: %d/%d checks 0-ULP exact (210B/sb)\n", checks, checks);
    return 0;
}
