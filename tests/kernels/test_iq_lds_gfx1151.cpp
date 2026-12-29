#include "strata/kernels/iq_lds_gfx1151.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* name) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s\n", name);
    }
}

bool bits_equal(float a, float b) {
    std::uint32_t ua = 0;
    std::uint32_t ub = 0;
    static_assert(sizeof(float) == sizeof(std::uint32_t));
    std::memcpy(&ua, &a, sizeof(ua));
    std::memcpy(&ub, &b, sizeof(ub));
    return ua == ub;
}

float ref_wave32_reduce(const float* values, int count) {
    float lanes[32];
    for (int lane = 0; lane < 32; ++lane) {
        float s = 0.0f;
        for (int k = lane; k < count; k += 32) {
            s += values[k];
        }
        lanes[lane] = s;
    }
    return strata::kernels::iq_lds::wave32_butterfly_sum(lanes);
}

void test_wave32_zero_ulp() {
    const int kCounts[] = {32, 64, 96, 128, 256, 2048};
    for (int n : kCounts) {
        std::vector<float> vals(static_cast<std::size_t>(n));
        for (int i = 0; i < n; ++i) {
            // Non-zero distinct pattern across all lanes including 32..63.
            vals[static_cast<std::size_t>(i)] = static_cast<float>((i % 17) - 8) * 0.25f + 1.0f;
        }
        const float got = strata::kernels::iq_lds::wave32_strided_reduce(vals.data(), n);
        const float ref = ref_wave32_reduce(vals.data(), n);
        check(bits_equal(got, ref), "wave32_strided_reduce 0-ULP memcmp parity");
    }

    // Explicit lanes 32..63 non-drop check: only indices [32, 64) are non-zero.
    std::vector<float> upper_half(64, 0.0f);
    for (int i = 32; i < 64; ++i) upper_half[static_cast<std::size_t>(i)] = 1.0f;
    const float got_upper = strata::kernels::iq_lds::wave32_strided_reduce(upper_half.data(), 64);
    const float ref_upper = 32.0f;
    check(bits_equal(got_upper, ref_upper), "wave32 lanes 32..63 not dropped (exact 32.0f)");
}

void test_lds_fits() {
    using strata::kernels::iq_lds::kLdsMaxBytes;
    using strata::kernels::iq_lds::lds_fits;

    constexpr std::size_t kFusedIq2sStatic = 8192 + 1024;  // sgrid[1024] u64 + res[4][64] f32 = 9216B
    check(kLdsMaxBytes == 65536, "kLdsMaxBytes == 65536");
    check(lds_fits(65536, 0), "lds_fits(65536, 0) == true");
    check(!lds_fits(65537, 0), "lds_fits(65537, 0) == false");
    check(lds_fits(65536 - kFusedIq2sStatic, kFusedIq2sStatic), "lds_fits exact boundary with 9216B static");
    check(!lds_fits(65536 - kFusedIq2sStatic + 1, kFusedIq2sStatic), "lds_fits rejects boundary+1 with 9216B static");
    check(!lds_fits(60000, kFusedIq2sStatic), "lds_fits rejects 60000+9216 > 65536");
    check(!lds_fits(std::numeric_limits<std::size_t>::max(), 1), "lds_fits overflow-safe (max, 1)");
    check(!lds_fits(1, std::numeric_limits<std::size_t>::max()), "lds_fits overflow-safe (1, max)");
}

void test_arch_match() {
    using strata::kernels::iq_lds::is_gfx1151_arch_name;
    check(is_gfx1151_arch_name("gfx1151"), "is_gfx1151 exact");
    check(is_gfx1151_arch_name("gfx1151:sramecc-:xnack-"), "is_gfx1151 with suffix");
    check(!is_gfx1151_arch_name("gfx1150"), "reject gfx1150");
    check(!is_gfx1151_arch_name("gfx1152"), "reject gfx1152");
    check(!is_gfx1151_arch_name("gfx906"), "reject gfx906");
    check(!is_gfx1151_arch_name(""), "reject empty");
    check(!is_gfx1151_arch_name(nullptr), "reject nullptr");
}

}  // namespace

int main() {
    test_wave32_zero_ulp();
    test_lds_fits();
    test_arch_match();
    std::printf("test_iq_lds_gfx1151: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
