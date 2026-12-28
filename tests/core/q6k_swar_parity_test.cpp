// tests/core/q6k_swar_parity_test.cpp - the Q6_K / Q3_K 2-op SWAR unpack (include/strata/kernels/q6k_swar.hpp) is
// bitwise the __vsubss4 forms it replaced, over its whole input domain; and the negative controls that MUST fail do.
//
// CPU only: the header is host-compilable, so this exercises the SAME q6k_sub32_swar / q6k_vi / q3k_vi the kernels
// (native_mmvq.cu, iq_kernels.cu) call.  Two independent references:
//   * ref_vsubss4_hip - a verbatim host port of include/strata/hip_compat/intrinsics.hpp's vsub4 + vsubss4 (the code
//     the gfx1151 build ran before this change);
//   * ref_vsubss4_naive - per signed byte, clamp(a - b, -128, 127): CUDA's documented __vsubss4.
#include "strata/kernels/q6k_swar.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>

using strata::kernels::q3k_vi;
using strata::kernels::q6k_sub32_swar;
using strata::kernels::q6k_vi;

namespace {

int g_fail = 0;
#define CHECK(cond, ...)                                              \
    do {                                                              \
        if (!(cond)) {                                                \
            ++g_fail;                                                 \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
            std::fprintf(stderr, __VA_ARGS__);                        \
            std::fprintf(stderr, "\n");                               \
        }                                                             \
    } while (0)

constexpr uint32_t kHigh = 0x80808080u;
uint32_t ref_vsub4_hip(uint32_t ua, uint32_t ub) { return ((ua | kHigh) - (ub & ~kHigh)) ^ ((ua ^ ~ub) & kHigh); }
uint32_t ref_vsubss4_hip(uint32_t ua, uint32_t ub) {
    const uint32_t d = ref_vsub4_hip(ua, ub);
    const uint32_t overflow = (ua ^ ub) & (ua ^ d) & kHigh;
    const uint32_t mask = (overflow >> 7) * 0xffu;
    const uint32_t bound = 0x7f7f7f7fu + ((ua & kHigh) >> 7);
    return (d & ~mask) | (bound & mask);
}
uint32_t ref_vsubss4_naive(uint32_t ua, uint32_t ub) {
    uint32_t r = 0;
    for (int lane = 0; lane < 4; ++lane) {
        const int a = (int8_t) (uint8_t) (ua >> (8 * lane));
        const int b = (int8_t) (uint8_t) (ub >> (8 * lane));
        int d = a - b;
        d = d < -128 ? -128 : d > 127 ? 127 : d;
        r |= (uint32_t) (uint8_t) (int8_t) d << (8 * lane);
    }
    return r;
}
uint32_t swar(uint32_t x) { return (uint32_t) q6k_sub32_swar((int) x); }
// the same 2-op form with a perturbed constant: the negative control's "wrong constant" kernel
uint32_t swar_perturbed(uint32_t x, uint32_t add, uint32_t xr) { return (x + add) ^ xr; }

// The kernels' ORIGINAL expressions (before this change), as written there, with the saturating subtract spelled by
// the HIP port: the oracle for q6k_vi / q3k_vi on whole loaded words.
uint32_t orig_q6_vi(int vl, int vh, int i) {
    const int vil = (int) ((uint32_t) (vl >> (4 * i)) & 0x0f0f0f0fu);
    const int vih = (int) (((uint32_t) (vh >> (4 * i)) << 4) & 0x30303030u);
    return ref_vsubss4_hip((uint32_t) (vil | vih), 0x20202020u);
}
uint32_t orig_q3_vi(int vl, int vh, int i) {
    const uint32_t vil = (uint32_t) (vl >> (2 * i)) & 0x03030303u;
    const uint32_t vih = ((uint32_t) (vh >> i) << 2) & 0x04040404u;
    return ref_vsubss4_hip(vil, vih);
}

uint64_t g_rng = 0x9E3779B97F4A7C15ull;
uint32_t rnd() {   // splitmix64, fixed seed: the run is reproducible
    uint64_t z = (g_rng += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return (uint32_t) (z ^ (z >> 31));
}

}  // namespace

int main() {
    // ---- 1. all 64 single-byte inputs, in every lane (the other lanes 0) and broadcast to all four ----
    int single = 0;
    for (uint32_t b = 0; b < 64; ++b) {
        for (int lane = 0; lane < 4; ++lane) {
            const uint32_t x = b << (8 * lane);
            const uint32_t s = swar(x), h = ref_vsubss4_hip(x, 0x20202020u), n = ref_vsubss4_naive(x, 0x20202020u);
            CHECK(s == h && h == n, "single byte 0x%02x lane %d: swar %08x hip %08x naive %08x", b, lane, s, h, n);
            single += s == h && h == n;
        }
        const uint32_t x = b * 0x01010101u;
        CHECK(swar(x) == ref_vsubss4_naive(x, 0x20202020u), "broadcast byte 0x%02x", b);
        CHECK((int8_t) (uint8_t) swar(b) == (int) b - 32, "byte 0x%02x: %d != %d", b, (int8_t) (uint8_t) swar(b), (int) b - 32);
    }
    std::printf("single bytes [0..63] x 4 lanes: %d / 256 bitwise equal (hip port == naive == swar)\n", single);

    // ---- 2. EVERY packed word whose four bytes are in [0, 63]: 64^4 = 16,777,216 words ----
    uint64_t packed = 0, packed_bad = 0;
    for (uint32_t b3 = 0; b3 < 64; ++b3)
        for (uint32_t b2 = 0; b2 < 64; ++b2)
            for (uint32_t b1 = 0; b1 < 64; ++b1)
                for (uint32_t b0 = 0; b0 < 64; ++b0) {
                    const uint32_t x = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
                    const bool ok = swar(x) == ref_vsubss4_hip(x, 0x20202020u);
                    packed_bad += !ok;
                    ++packed;
                }
    CHECK(packed_bad == 0, "%llu of %llu packed words differ", (unsigned long long) packed_bad, (unsigned long long) packed);
    // the two references agree with each other on a stride of the same domain (the naive one is slow)
    for (uint32_t x = 0; x < 0x40404040u; x += 0x00010307u)
        if (((x & 0xC0C0C0C0u) == 0)) CHECK(ref_vsubss4_hip(x, 0x20202020u) == ref_vsubss4_naive(x, 0x20202020u), "refs %08x", x);
    std::printf("packed words [0..63]^4: %llu / %llu bitwise equal\n", (unsigned long long) (packed - packed_bad),
                (unsigned long long) packed);

    // ---- 3. the call-site helpers on whole loaded words: q6k_vi (i = 0, 1) and q3k_vi (i = 0..3) against the
    //         kernels' original expressions, edge words and 2^24 random (vl, vh) pairs ----
    const uint32_t edge[] = {0u, 0xffffffffu, 0x80000000u, 0x7fffffffu, 0x0f0f0f0fu, 0xf0f0f0f0u, 0x30303030u,
                             0xcfcfcfcfu, 0x55555555u, 0xaaaaaaaau, 0x01010101u, 0xfefefefeu, 0x80808080u, 0x7f7f7f7fu};
    uint64_t q6_n = 0, q6_bad = 0, q3_n = 0, q3_bad = 0;
    auto one = [&](uint32_t vl, uint32_t vh) {
        for (int i = 0; i < 2; ++i) {
            ++q6_n;
            if ((uint32_t) q6k_vi((int) vl, (int) vh, i) != orig_q6_vi((int) vl, (int) vh, i)) {
                if (q6_bad++ < 4) std::fprintf(stderr, "q6k_vi vl=%08x vh=%08x i=%d\n", vl, vh, i);
            }
        }
        for (int i = 0; i < 4; ++i) {
            ++q3_n;
            if ((uint32_t) q3k_vi((int) vl, (int) vh, i) != orig_q3_vi((int) vl, (int) vh, i)) {
                if (q3_bad++ < 4) std::fprintf(stderr, "q3k_vi vl=%08x vh=%08x i=%d\n", vl, vh, i);
            }
        }
    };
    for (uint32_t a : edge)
        for (uint32_t b : edge) one(a, b);
    for (int k = 0; k < (1 << 24); ++k) one(rnd(), rnd());
    CHECK(q6_bad == 0, "q6k_vi: %llu of %llu differ", (unsigned long long) q6_bad, (unsigned long long) q6_n);
    CHECK(q3_bad == 0, "q3k_vi: %llu of %llu differ", (unsigned long long) q3_bad, (unsigned long long) q3_n);
    std::printf("q6k_vi: %llu / %llu equal; q3k_vi: %llu / %llu equal (edge words + 2^24 random pairs)\n",
                (unsigned long long) (q6_n - q6_bad), (unsigned long long) q6_n, (unsigned long long) (q3_n - q3_bad),
                (unsigned long long) q3_n);

    // ---- 4. NEGATIVE CONTROLS: each MUST find a mismatch, or the checks above prove nothing ----
    // 4a. the domain edge, exactly: lane 0 alone (others 0), the identity holds for 0x00..0x7F and for no byte above
    //     (0x80..0x9F saturate to -128; 0xA0.. carry into lane 1).  The call sites' masks keep x in [0, 0x3F].
    int lo_ok = 0, hi_ok = 0;
    for (uint32_t b = 0; b < 256; ++b) {
        const bool ok = swar(b) == ref_vsubss4_naive(b, 0x20202020u);
        (b < 0x80 ? lo_ok : hi_ok) += ok;
    }
    CHECK(lo_ok == 128, "lane-0 bytes 0x00..0x7F: %d of 128 equal", lo_ok);
    CHECK(hi_ok == 0, "negative control: lane-0 bytes 0x80..0xFF: %d of 128 still equal (must be 0)", hi_ok);
    CHECK(swar(0x80u) != ref_vsubss4_naive(0x80u, 0x20202020u), "negative control: 0x80 (saturating) did not fail");
    CHECK(swar(0xC0u) != ref_vsubss4_naive(0xC0u, 0x20202020u), "negative control: 0xC0 (cross-lane carry) did not fail");
    std::printf("negative control (domain): lane-0 bytes 0x00..0x7F %d/128 equal, 0x80..0xFF %d/128 equal (expected 0)\n",
                lo_ok, hi_ok);
    // 4b. a perturbed constant, in either op, fails somewhere in [0, 63] (one byte, lane 0)
    const uint32_t perturb[][2] = {{0x60606061u, 0x80808080u}, {0x5f606060u, 0x80808080u}, {0x60606060u, 0x80808081u},
                                   {0x60606060u, 0x00808080u}, {0x20202020u, 0x00000000u}, {0x40404040u, 0x80808080u}};
    int perturb_caught = 0;
    for (const auto& p : perturb) {
        bool caught = false;
        for (uint32_t b3 = 0; b3 < 64 && !caught; ++b3)
            for (uint32_t b0 = 0; b0 < 64 && !caught; ++b0) {
                const uint32_t x = b0 | (b0 << 8) | (b3 << 16) | (b3 << 24);
                caught = swar_perturbed(x, p[0], p[1]) != ref_vsubss4_hip(x, 0x20202020u);
            }
        CHECK(caught, "negative control: perturbed constants add=%08x xor=%08x were never caught", p[0], p[1]);
        perturb_caught += caught;
    }
    std::printf("negative control (perturbed constants): %d / %d caught\n", perturb_caught,
                (int) (sizeof perturb / sizeof perturb[0]));
    // 4c. the oracle can see a wrong q6 unpack: drop the vih mask's top bit and it must disagree
    bool q6_mask_caught = false;
    for (int k = 0; k < 4096 && !q6_mask_caught; ++k) {
        const int vl = (int) rnd(), vh = (int) rnd();
        const uint32_t bad = swar(((uint32_t) vl & 0x0f0f0f0fu) | (((uint32_t) vh << 4) & 0x10101010u));
        q6_mask_caught = bad != orig_q6_vi(vl, vh, 0);
    }
    CHECK(q6_mask_caught, "negative control: a q6 unpack missing vih bit 5 was never caught");
    std::printf("negative control (wrong q6 mask): %s\n", q6_mask_caught ? "caught" : "NOT caught");

    if (g_fail != 0) {
        std::printf("q6k_swar_parity_test: FAIL (%d checks)\n", g_fail);
        return 1;
    }
    std::printf("q6k_swar_parity_test: PASS\n");
    return 0;
}
