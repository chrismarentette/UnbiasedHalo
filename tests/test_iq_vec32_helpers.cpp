// Host-only unit test for src/kernels/cuda/iq_vec32_helpers.hpp.
// Build:
//   g++ -std=c++17 -Wall -Wextra -Werror -fsanitize=address,undefined -Isrc/kernels/cuda tests/test_iq_vec32_helpers.cpp -o /tmp/test_iq_vec32_helpers && /tmp/test_iq_vec32_helpers
// Negative control:
//   g++ ... -DNEG_CTL_FAIL ... (must exit non-zero)

#include "iq_vec32_helpers.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace {

int g_pass = 0;
int g_fail = 0;

void check_close(const char* name, float got, float want) {
    if (std::fabs(got - want) <= 1e-6f) {
        ++g_pass;
    } else {
        std::fprintf(stderr, "FAIL %s: got=%.8f want=%.8f\n", name, got, want);
        ++g_fail;
    }
}

void check_eq_u32(const char* name, uint32_t got, uint32_t want) {
    if (got == want) {
        ++g_pass;
    } else {
        std::fprintf(stderr, "FAIL %s: got=0x%08x want=0x%08x\n", name, got, want);
        ++g_fail;
    }
}

void test_thresholds() {
    check_eq_u32("kRdna35DenseVerifyMaxM",
                 static_cast<uint32_t>(strata::iq_vec32::kRdna35DenseVerifyMaxM), 8u);
    check_eq_u32("kRdna35SparseMoeMaxM",
                 static_cast<uint32_t>(strata::iq_vec32::kRdna35SparseMoeMaxM), 16u);
}

void test_unaligned_loads() {
    const uint8_t buf[9] = {0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88};
    // Unaligned 16-bit and 32-bit little-endian loads
    check_eq_u32("ld16u_off1", strata::iq_vec32::ld16u(buf + 1), 0x2211u);
    check_eq_u32("ld32u_off1", strata::iq_vec32::ld32u(buf + 1), 0x44332211u);
    check_eq_u32("ld32u_off3", strata::iq_vec32::ld32u(buf + 3), 0x66554433u);
}

void test_unpack_q8_0_8() {
    const uint8_t q[8] = {0x01, 0x7F, 0x80, 0xFF, 0x00, 0x05, 0xFB, 0x10};
    const float d = 0.25f;
    float w[8] = {};
    strata::iq_vec32::unpack_q8_0_8(q, d, w);
    for (int i = 0; i < 8; ++i) {
        float want = d * static_cast<float>(static_cast<int8_t>(q[i]));
#ifdef NEG_CTL_FAIL
        if (i == 3) want += 1.0f;  // planted negative control
#endif
        check_close("q8_0_8", w[i], want);
    }
}

void test_unpack_q6_k_8() {
    const uint8_t ql[8] = {0x12, 0x34, 0x56, 0x78, 0x9A, 0xBC, 0xDE, 0xF0};
    const uint8_t qh[8] = {0x03, 0x02, 0x01, 0x00, 0x0C, 0x08, 0x04, 0x00};
    const float eff = 0.5f;
    float w[8] = {};
    strata::iq_vec32::unpack_q6_k_8(ql, qh, 0, 0, eff, w);
    for (int i = 0; i < 8; ++i) {
        const int lo = static_cast<int>(ql[i] & 0xFu);
        const int hi = static_cast<int>(qh[i] & 3u);
        const float want = eff * static_cast<float>((lo | (hi << 4)) - 32);
        check_close("q6_k_8", w[i], want);
    }
}

void test_unpack_q3_k_8() {
    const uint8_t qs[8] = {0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07};
    const uint8_t hm[8] = {0x00, 0x01, 0x00, 0x01, 0x01, 0x00, 0x01, 0x00};
    const float eff = 0.125f;
    float w[8] = {};
    strata::iq_vec32::unpack_q3_k_8(qs, hm, 0, 0, eff, w);
    for (int i = 0; i < 8; ++i) {
        const int q2 = static_cast<int>(qs[i] & 3u);
        const int mb = static_cast<int>(hm[i] & 1u);
        const float want = eff * static_cast<float>(q2 - (mb ? 0 : 4));
        check_close("q3_k_8", w[i], want);
    }
}

void test_unpack_iq2_xxs_8() {
    const uint64_t gval = 0x0807060504030201ULL;
    const uint32_t sgn = 0xAAu;
    const float db = 0.5f;
    float w[8] = {};
    strata::iq_vec32::unpack_iq2_xxs_8(gval, sgn, db, w);
    for (int i = 0; i < 8; ++i) {
        const float mag = static_cast<float>((gval >> (8 * i)) & 0xFFu);
        const float want = (((sgn >> i) & 1u) ? -db : db) * mag;
        check_close("iq2_xxs_8", w[i], want);
    }
}

void test_unpack_iq3_xxs_8() {
    const uint32_t g0 = 0x04030201u;
    const uint32_t g1 = 0x08070605u;
    const uint32_t sgn = 0x55u;
    const float db = 0.25f;
    float w[8] = {};
    strata::iq_vec32::unpack_iq3_xxs_8(g0, g1, sgn, db, w);
    for (int i = 0; i < 4; ++i) {
        check_close("iq3_xxs_8_lo", w[i],
                    (((sgn >> i) & 1u) ? -db : db) * static_cast<float>((g0 >> (8 * i)) & 0xFFu));
        check_close("iq3_xxs_8_hi", w[i + 4],
                    (((sgn >> (i + 4)) & 1u) ? -db : db) * static_cast<float>((g1 >> (8 * i)) & 0xFFu));
    }
}

}  // namespace

int main() {
    test_thresholds();
    test_unaligned_loads();
    test_unpack_q8_0_8();
    test_unpack_q6_k_8();
    test_unpack_q3_k_8();
    test_unpack_iq2_xxs_8();
    test_unpack_iq3_xxs_8();

    std::printf("test_iq_vec32_helpers: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
