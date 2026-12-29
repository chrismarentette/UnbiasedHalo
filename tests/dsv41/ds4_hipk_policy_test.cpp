// tests/dsv41/ds4_hipk_policy_test.cpp - host unit test for the dsv41 hipk Wave32 WMMA policy
// (include/strata/dsv41/ds4_hipk_policy.hpp).  No GPU, no model: pure policy / layout / LDS-budget logic plus a
// bijective 16x16 WMMA D-row parity reference.  Included directly (NO shadow copies of the header).
//
// Planted negative controls (compile with -D to prove the test goes RED):
//   -DSTRATA_NEGCTL_DS4_DROW : hipk_wmma_d_row returns a wrong, out-of-range D-row mapping -> the exact-value /
//                              bijectivity / matrix-parity checks MUST fail.
//   -DSTRATA_NEGCTL_DS4_LDS  : hipk_select_mode skips the LDS fit guard, so the run path is (wrongly) allowed on
//                              gfx11 -> the "run rejected on gfx11" check MUST fail.
#include "strata/dsv41/ds4_hipk_policy.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#define CHECK(expr)                                                                              \
    do {                                                                                         \
        if (!(expr)) {                                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr);                  \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

namespace {

using namespace strata::dsv41k::hipk;
using strata::kernels::iq_lds::lds_fits;

bool bits_equal(float a, float b) {
    std::uint32_t ua = 0, ub = 0;
    static_assert(sizeof(float) == sizeof(std::uint32_t));
    std::memcpy(&ua, &a, sizeof(ua));
    std::memcpy(&ub, &b, sizeof(ub));
    return ua == ub;
}

// 1. hipk_arch_supported: gfx11 wave32 WMMA parts and gfx12 parts are supported; everything else is not.
void test_arch_supported() {
    CHECK(hipk_arch_supported("gfx1151"));
    CHECK(hipk_arch_supported("gfx1100"));
    CHECK(hipk_arch_supported("gfx1101"));
    CHECK(hipk_arch_supported("gfx1102"));
    CHECK(hipk_arch_supported("gfx1103"));
    CHECK(hipk_arch_supported("gfx1150"));
    CHECK(hipk_arch_supported("gfx1200"));
    CHECK(hipk_arch_supported("gfx1201"));
    CHECK(hipk_arch_supported("gfx1151:sramecc-:xnack-"));   // the ":feature" suffix form
    CHECK(!hipk_arch_supported("gfx906"));
    CHECK(!hipk_arch_supported("gfx1030"));
    CHECK(!hipk_arch_supported("gfx1152"));   // a gfx11 part outside the compiled WMMA list
    CHECK(!hipk_arch_supported(nullptr));
    CHECK(!hipk_arch_supported(""));
}

// 2. hipk_select_mode: gfx12 default unchanged; gfx11 runr default; the run 128x64 GU config rejected on gfx11.
void test_select_mode() {
    // gfx11 (gfx1151): runr enabled whenever STRATA_DS4_HIPK is not 0.
    CHECK(hipk_select_mode(nullptr, true, false) == kHipkRunr);
    CHECK(hipk_select_mode("", true, false) == kHipkRunr);
    CHECK(hipk_select_mode("1", true, false) == kHipkRunr);
    CHECK(hipk_select_mode("0", true, false) == kHipkOff);
    // gfx11 + STRATA_DS4_HIPK=2 would select the run kernel, but its 128x64 GU config needs 76288 B > 65536 B,
    // so run is rejected and falls back to runr (never fails at launch).
    CHECK(hipk_select_mode("2", true, false) == kHipkRunr);

    // gfx12 (gfx1201): the default is unchanged (runr; =2 selects run; =0 off).
    CHECK(hipk_select_mode(nullptr, false, true) == kHipkRunr);
    CHECK(hipk_select_mode("", false, true) == kHipkRunr);
    CHECK(hipk_select_mode("1", false, true) == kHipkRunr);
    CHECK(hipk_select_mode("0", false, true) == kHipkOff);
    CHECK(hipk_select_mode("2", false, true) == kHipkRun);

    // an arch the kernels are not built for is always off.
    CHECK(hipk_select_mode(nullptr, false, false) == kHipkOff);
    CHECK(hipk_select_mode("1", false, false) == kHipkOff);
    CHECK(hipk_select_mode("2", false, false) == kHipkOff);
}

// 3. The LDS budget: runr BM=128 (39424 B) fits; the run 128x64 GU config (76288 B) is rejected via lds_fits.
void test_lds() {
    CHECK(kLdsMaxBytes == 65536);
    CHECK(kRunrBm128LdsBytes == 39424);
    CHECK(kRun128x64GuLdsBytes == 76288);
    CHECK(kRunrBm128LdsBytes <= kLdsMaxBytes);       // runr BM=128 fits cleanly
    CHECK(kRun128x64GuLdsBytes > kLdsMaxBytes);      // run 128x64 GU does not
    CHECK(lds_fits(kRunrBm128LdsBytes, 0));
    CHECK(!lds_fits(kRun128x64GuLdsBytes, 0));       // 76288 > 65536 rejected
    CHECK(lds_fits(65536, 0));
    CHECK(!lds_fits(65537, 0));
}

// 4. hipk_wmma_d_row: exact gfx11 (2 * q + hi) / gfx12 (8 * hi + q) values, and bijective coverage of rows 0..15.
void test_d_row() {
    for (int hi = 0; hi < 2; ++hi) {
        for (int q = 0; q < 8; ++q) {
            CHECK(hipk_wmma_d_row(true, hi, q) == 2 * q + hi);    // gfx11
            CHECK(hipk_wmma_d_row(false, hi, q) == 8 * hi + q);   // gfx12
        }
    }
    // Bijectivity over the full 16x16 (row, col): the 32 lanes x 8 fragment elements hit each (row, col) exactly
    // once (row = the mapping at a fixed column lane % 16; col = lane % 16).
    for (int gfx = 0; gfx < 2; ++gfx) {
        const bool is_gfx11 = gfx == 0;
        bool seen[16][16] = {};
        for (int lane = 0; lane < 32; ++lane) {
            const int hi = lane >> 4, col = lane & 15;
            for (int q = 0; q < 8; ++q) {
                const int row = hipk_wmma_d_row(is_gfx11, hi, q);
                CHECK(row >= 0 && row < 16);
                CHECK(!seen[row][col]);
                seen[row][col] = true;
            }
        }
        int covered = 0;
        for (int r = 0; r < 16; ++r)
            for (int c = 0; c < 16; ++c)
                if (seen[r][c]) ++covered;
        CHECK(covered == 256);   // every one of the 16 x 16 outputs placed exactly once
    }
}

// 5. Bijective 16x16 matrix-multiply reference parity: a deterministic F16-representable A x B (F32 accumulate, the
// WMMA's), distributed over the 32 lanes by each arch's hardware row map and reconstructed through
// hipk_wmma_d_row - the output matrix must match the reference bit for bit (0-ULP) on BOTH archs.
void test_matrix_parity() {
    float A[16][16], B[16][16], Dref[16][16];
    for (int i = 0; i < 16; ++i) {
        for (int j = 0; j < 16; ++j) {
            // small integers: exactly representable in F16 (the WMMA takes F16 operands)
            A[i][j] = (float) (((i * 7 + j * 5) % 13) - 6);
            B[i][j] = (float) (((i * 5 + j * 7) % 11) - 5);
        }
    }
    for (int i = 0; i < 16; ++i) {
        for (int j = 0; j < 16; ++j) {
            float s = 0.0f;
            for (int k = 0; k < 16; ++k) s += A[i][k] * B[k][j];   // F32 accumulation
            Dref[i][j] = s;
        }
    }
    for (int gfx = 0; gfx < 2; ++gfx) {
        const bool is_gfx11 = gfx == 0;
        float Drec[16][16] = {};
        for (int lane = 0; lane < 32; ++lane) {
            const int hi = lane >> 4, col = lane & 15;
            for (int q = 0; q < 8; ++q) {
                // the hardware places Dref's element at (hw_row, col) into this lane's register q
                const int hw_row = is_gfx11 ? (2 * q + hi) : (8 * hi + q);
                const float v = Dref[hw_row][col];
                // reconstruct through the function under test
                const int row = hipk_wmma_d_row(is_gfx11, hi, q);
                CHECK(row >= 0 && row < 16);
                Drec[row][col] = v;
            }
        }
        for (int i = 0; i < 16; ++i) {
            for (int j = 0; j < 16; ++j) {
                CHECK(bits_equal(Drec[i][j], Dref[i][j]));   // 0-ULP exact bit match on the output matrix
            }
        }
    }
}

// 6. hipk_type_supported_gfx11: kIQ4_NL (20) and kIQ4_XS (23) excluded on gfx11; the 7 hi-independent IQ types allowed.
void test_type_supported_gfx11() {
    CHECK(hipk_type_supported_gfx11(16));    // kIQ2_XXS
    CHECK(hipk_type_supported_gfx11(17));    // kIQ2_XS
    CHECK(hipk_type_supported_gfx11(18));    // kIQ3_XXS
    CHECK(hipk_type_supported_gfx11(19));    // kIQ1_S
    CHECK(hipk_type_supported_gfx11(21));    // kIQ3_S
    CHECK(hipk_type_supported_gfx11(22));    // kIQ2_S
    CHECK(hipk_type_supported_gfx11(29));    // kIQ1_M
    CHECK(!hipk_type_supported_gfx11(20));   // kIQ4_NL
    CHECK(!hipk_type_supported_gfx11(23));   // kIQ4_XS
    CHECK(!hipk_type_supported_gfx11(0));
    CHECK(!hipk_type_supported_gfx11(12));   // kQ4_K
}

}  // namespace

int main() {
    test_arch_supported();
    test_select_mode();
    test_lds();
    test_d_row();
    test_matrix_parity();
    test_type_supported_gfx11();
    std::printf("ds4_hipk_policy_test: OK\n");
    return 0;
}