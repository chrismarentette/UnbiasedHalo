// Host-only 0-ULP parity & RED negctl test for NemoChonk Q5_1 wide-load rewrite
// (unbiased-halo:74a6ec / Card C3).
//
// Compiles cleanly under g++15 and clang++21 with -Wall -Wextra -Werror
// and -fsanitize=address,undefined (UBSan enforces strict u32/u64 alignment).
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

static inline uint64_t xorshift64(uint64_t& state) {
    uint64_t x = state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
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

static inline float ld_f16_f32_ref(const uint8_t* p) {
    uint16_t h = 0;
    std::memcpy(&h, p, sizeof(h));
    return f16_to_f32(h);
}

static inline uint32_t ld_u32_a2_ref(const uint8_t* p) {
    uint16_t lo = 0, hi = 0;
    std::memcpy(&lo, p, sizeof(lo));
    std::memcpy(&hi, p + 2, sizeof(hi));
    return (uint32_t)lo | ((uint32_t)hi << 16);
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

static inline float warp_sum_ref(float v, int lane) {
    float buf[32] = {};
    buf[lane] = v;
    for (int off = 16; off > 0; off >>= 1) {
        const float other = buf[lane ^ off];
        buf[lane] = buf[lane] + other;
    }
    return buf[0];
}

struct Q51Words {
    int wl;
    int wh;
};

static inline Q51Words decode_q51_legacy(const uint8_t* block, int l) {
    const int hi_nib = l >> 1;
    const int sub8 = l & 1;
    const uint32_t qh = ld_u32_a2_ref(block + 4u);
    const uint8_t* qp = block + 8u + (size_t)(sub8 * 8);
    int wl = 0, wh = 0;
    for (int k = 0; k < 4; ++k) {
        const int j0 = sub8 * 8 + k, j1 = j0 + 4;
        const uint8_t b0 = qp[k], b1 = qp[4 + k];
        const int q0 = hi_nib ? ((b0 >> 4) | ((qh >> (j0 + 12)) & 0x10u))
                              : ((b0 & 15u) | (((qh >> j0) << 4) & 0x10u));
        const int q1 = hi_nib ? ((b1 >> 4) | ((qh >> (j1 + 12)) & 0x10u))
                              : ((b1 & 15u) | (((qh >> j1) << 4) & 0x10u));
        wl |= q0 << (8 * k);
        wh |= q1 << (8 * k);
    }
    return {wl, wh};
}

static inline Q51Words decode_q51_wide(const uint8_t* block, int l) {
    const int hi_nib = l >> 1;
    const int sub8 = l & 1;
    const uint32_t qh = *reinterpret_cast<const uint32_t*>(block + 4u);
#ifdef NEGCTL_Q51_MISALIGN_QP
    const uint64_t qp8 = *reinterpret_cast<const uint64_t*>(block + 8u + (size_t)(sub8 * 8) + 1u);
#else
    const uint64_t qp8 = *reinterpret_cast<const uint64_t*>(block + 8u + (size_t)(sub8 * 8));
#endif
    int wl = 0, wh = 0;
    for (int k = 0; k < 4; ++k) {
        const int j0 = sub8 * 8 + k, j1 = j0 + 4;
        const uint8_t b0 = (uint8_t)(qp8 >> (8 * k));
        const uint8_t b1 = (uint8_t)(qp8 >> (8 * (4 + k)));
#ifdef NEGCTL_Q51_SWAP_NIB
        const int sel = !hi_nib;
#else
        const int sel = hi_nib;
#endif
#ifdef NEGCTL_Q51_QH_BYTE
        (void)j0;
        (void)j1;
        const int q0 = sel ? ((b0 >> 4) | ((qh >> (k + 12)) & 0x10u))
                           : ((b0 & 15u) | (((qh >> k) << 4) & 0x10u));
        const int q1 = sel ? ((b1 >> 4) | ((qh >> (k + 16)) & 0x10u))
                           : ((b1 & 15u) | (((qh >> (k + 4)) << 4) & 0x10u));
#else
        const int q0 = sel ? ((b0 >> 4) | ((qh >> (j0 + 12)) & 0x10u))
                           : ((b0 & 15u) | (((qh >> j0) << 4) & 0x10u));
        const int q1 = sel ? ((b1 >> 4) | ((qh >> (j1 + 12)) & 0x10u))
                           : ((b1 & 15u) | (((qh >> j1) << 4) & 0x10u));
#endif
        wl |= q0 << (8 * k);
        wh |= q1 << (8 * k);
    }
    return {wl, wh};
}

static inline float q51_block_dot(const uint8_t* block, const uint8_t* act_q, float da,
                                  int lane, bool wide) {
    const int l = lane & 3;
    const int hi_nib = l >> 1;
    const int sub8 = l & 1;
    const int q_off = (hi_nib << 4) + (sub8 << 3);
    const float d = ld_f16_f32_ref(block);
    const float mn = ld_f16_f32_ref(block + 2u);
    const Q51Words w = wide ? decode_q51_wide(block, l) : decode_q51_legacy(block, l);
    int a_lo = 0, a_hi = 0;
    std::memcpy(&a_lo, act_q + q_off, sizeof(a_lo));
    std::memcpy(&a_hi, act_q + q_off + 4u, sizeof(a_hi));
    int sa = dp4a_s8(0x01010101, a_lo, 0);
    sa = dp4a_s8(0x01010101, a_hi, sa);
    int isum = dp4a_s8(w.wl, a_lo, 0);
    isum = dp4a_s8(w.wh, a_hi, isum);
#ifdef NEGCTL_Q51_DROP_MN
    const float term_mn = wide ? 0.0f : (mn * (float)sa);
#else
    const float term_mn = mn * (float)sa;
#endif
    return std::fmaf(da, d * (float)isum + term_mn, 0.0f);
}

static inline bool bits_equal(float a, float b) {
    return f32_to_bits(a) == f32_to_bits(b);
}

int main() {
    int passed = 0;
    int total = 0;

    // 1. Exhaustive 2^16 qh patterns (lower 16 bits + shifted upper 16 bits) across all 4 lanes
    //    with random 64-bit qs per lane.
    ++total;
    {
        alignas(16) uint8_t block[24] = {};
        uint64_t rng = 0x74A6EC51C3ULL;
        for (uint32_t qh16 = 0; qh16 < 65536u; ++qh16) {
            const uint32_t qh = qh16 | ((qh16 ^ 0xA55Au) << 16);
            std::memcpy(block + 4u, &qh, sizeof(qh));
            const uint64_t qs0 = xorshift64(rng);
            const uint64_t qs1 = xorshift64(rng);
            std::memcpy(block + 8u, &qs0, sizeof(qs0));
            std::memcpy(block + 16u, &qs1, sizeof(qs1));
            for (int l = 0; l < 4; ++l) {
                const Q51Words ref = decode_q51_legacy(block, l);
                const Q51Words got = decode_q51_wide(block, l);
                if (ref.wl != got.wl || ref.wh != got.wh) {
                    std::fprintf(stderr,
                                 "FAIL exhaustive qh16=0x%04x qh=0x%08x l=%d "
                                 "ref=(0x%08x,0x%08x) got=(0x%08x,0x%08x)\n",
                                 qh16, qh, l,
                                 (uint32_t)ref.wl, (uint32_t)ref.wh,
                                 (uint32_t)got.wl, (uint32_t)got.wh);
                    return 1;
                }
            }
        }
        ++passed;
    }

    // 2. Full GEMV 0-ULP parity across odd N, multi-block K (partial b += 8 tail),
    //    and extreme fp16 d/mn (zero, neg zero, subnormal, negative, normal).
    ++total;
    {
        const int N = 7;
        const int K = 160; // 5 blocks (partial b += 8 tail)
        const int nb = K >> 5;
        const size_t row_bytes = (size_t)nb * 24u;
        alignas(16) std::vector<uint8_t> W((size_t)N * row_bytes, 0);
        alignas(16) std::vector<uint8_t> act_q((size_t)K, 0);
        std::vector<float> act_d((size_t)nb, 0.0f);

        const uint16_t extreme_f16[] = {
            0x0000u, 0x8000u, 0x0001u, 0x03FFu, 0x3C00u, 0xBC00u, 0x4200u, 0xC200u
        };
        uint32_t rng = 0x51A1C374u;
        for (int r = 0; r < N; ++r) {
            for (int b = 0; b < nb; ++b) {
                uint8_t* blk = W.data() + (size_t)r * row_bytes + (size_t)b * 24u;
                const uint16_t dh = extreme_f16[(r + b) & 7];
                const uint16_t mh = extreme_f16[(r * 3 + b + 1) & 7];
                const uint32_t qh = xorshift32(rng);
                std::memcpy(blk, &dh, sizeof(dh));
                std::memcpy(blk + 2u, &mh, sizeof(mh));
                std::memcpy(blk + 4u, &qh, sizeof(qh));
                for (int i = 0; i < 16; ++i) {
                    blk[8u + i] = (uint8_t)(xorshift32(rng) & 0xFFu);
                }
            }
        }
        for (int i = 0; i < K; ++i) {
            act_q[i] = (uint8_t)(xorshift32(rng) & 0xFFu);
        }
        for (int b = 0; b < nb; ++b) {
            act_d[b] = 0.015625f * (float)(b + 1);
        }

        for (int r = 0; r < N; ++r) {
            const uint8_t* wr = W.data() + (size_t)r * row_bytes;
            float lane_ref[32] = {};
            float lane_got[32] = {};
            for (int lane = 0; lane < 32; ++lane) {
                float acc_r = 0.0f;
                float acc_g = 0.0f;
                for (int b = (lane >> 2); b < nb; b += 8) {
                    const uint8_t* blk = wr + (size_t)b * 24u;
                    const uint8_t* aq = act_q.data() + (size_t)(b << 5);
                    acc_r += q51_block_dot(blk, aq, act_d[b], lane, false);
                    acc_g += q51_block_dot(blk, aq, act_d[b], lane, true);
                }
                lane_ref[lane] = acc_r;
                lane_got[lane] = acc_g;
            }
            float sum_ref = 0.0f, sum_got = 0.0f;
            for (int lane = 0; lane < 32; ++lane) {
                sum_ref = warp_sum_ref(lane_ref[lane], lane);
                sum_got = warp_sum_ref(lane_got[lane], lane);
                if (!bits_equal(lane_ref[lane], lane_got[lane])) {
                    std::fprintf(stderr, "FAIL gemv lane r=%d lane=%d ref=0x%08x got=0x%08x\n",
                                 r, lane, f32_to_bits(lane_ref[lane]), f32_to_bits(lane_got[lane]));
                    return 1;
                }
            }
            if (!bits_equal(sum_ref, sum_got)) {
                std::fprintf(stderr, "FAIL gemv sum r=%d ref=0x%08x got=0x%08x\n",
                             r, f32_to_bits(sum_ref), f32_to_bits(sum_got));
                return 1;
            }
        }
        ++passed;
    }

    std::printf("PASS test_nc_q51_wide_load_0ulp: %d/%d checks 0-ULP exact\n", passed, total);
    return 0;
}
