#include <cstdint>
#include <cstdio>
#include <cstdlib>

static inline int bias32_ref(uint32_t x) {
    const uint32_t mk = (~x) & 0x20202020u;
    return (int)((x & 0x1F1F1F1Fu) | (mk * 7u));
}

static inline int bias32_swar(uint32_t x) {
#ifdef NEGCTL_BIAS32_MAGIC
    return (int)((x + 0x40404040u) ^ 0x80808080u);
#else
    return (int)((x + 0x60606060u) ^ 0x80808080u);
#endif
}

static inline bool check_domain_6bit(uint32_t x) {
    return ((x & 0xC0C0C0C0u) == 0u);
}

static inline uint32_t xorshift32(uint32_t& state) {
    uint32_t x = state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    state = x;
    return x;
}

int main() {
    int passed = 0;
    int total = 0;

    // 1. Per-lane exhaustive over b in [0, 63]
    ++total;
    {
        bool ok = true;
        for (uint32_t b = 0; b < 64u; ++b) {
            for (int lane = 0; lane < 4; ++lane) {
                const uint32_t x = b << (lane * 8);
                const int r = bias32_ref(x);
                const int s = bias32_swar(x);
                if (r != s) {
                    std::fprintf(stderr, "FAIL lane=%d b=%u ref=0x%08x swar=0x%08x\n",
                                 lane, b, (uint32_t)r, (uint32_t)s);
                    ok = false;
                    break;
                }
            }
            if (!ok) break;
        }
        if (!ok) return 1;
        ++passed;
    }

    // 2. Exhaustive 64^4 = 16,777,216 word-level 0-ULP parity
    ++total;
    {
        uint64_t count = 0;
        for (uint32_t b3 = 0; b3 < 64u; ++b3) {
            const uint32_t w3 = b3 << 24;
            for (uint32_t b2 = 0; b2 < 64u; ++b2) {
                const uint32_t w2 = w3 | (b2 << 16);
                for (uint32_t b1 = 0; b1 < 64u; ++b1) {
                    const uint32_t w1 = w2 | (b1 << 8);
                    for (uint32_t b0 = 0; b0 < 64u; ++b0) {
                        const uint32_t x = w1 | b0;
                        const int r = bias32_ref(x);
                        const int s = bias32_swar(x);
                        if (r != s) {
                            std::fprintf(stderr, "FAIL exhaustive x=0x%08x ref=0x%08x swar=0x%08x\n",
                                         x, (uint32_t)r, (uint32_t)s);
                            return 1;
                        }
                        ++count;
                    }
                }
            }
        }
        if (count != 16777216ULL) {
            std::fprintf(stderr, "FAIL exhaustive count=%llu\n", (unsigned long long)count);
            return 1;
        }
        ++passed;
    }

    // 3. Randomized callsite composition (Q6_K exact masks & shifts 0/2/4/6) + domain check
    ++total;
    {
        uint32_t rng = 0xC09C135Au;
        for (int i = 0; i < 100000; ++i) {
            const uint32_t ql = xorshift32(rng);
            const uint32_t qh = xorshift32(rng);
            const uint32_t lo[4] = {
                ql & 0x0F0F0F0Fu,
                (ql >> 4) & 0x0F0F0F0Fu,
                ql & 0x0F0F0F0Fu,
                (ql >> 4) & 0x0F0F0F0Fu,
            };
            const int shifts[4] = {0, 2, 4, 6};
            for (int k = 0; k < 4; ++k) {
                uint32_t x = lo[k] | (((qh >> shifts[k]) & 0x03030303u) << 4);
#ifdef NEGCTL_BIAS32_DOMAIN
                if (i == 0 && k == 0) x |= 0x40u;
#endif
                if (!check_domain_6bit(x)) {
                    std::fprintf(stderr, "FAIL domain check i=%d k=%d x=0x%08x\n", i, k, x);
                    return 1;
                }
                const int r = bias32_ref(x);
                const int s = bias32_swar(x);
                if (r != s) {
                    std::fprintf(stderr, "FAIL callsite i=%d k=%d x=0x%08x ref=0x%08x swar=0x%08x\n",
                                 i, k, x, (uint32_t)r, (uint32_t)s);
                    return 1;
                }
            }
        }
        ++passed;
    }

    std::printf("PASS test_nc_q6k_bias32_swar_0ulp: %d/%d (16777216 exhaustive + 400000 callsite)\n",
                passed, total);
    return 0;
}
