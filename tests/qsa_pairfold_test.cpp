// Host-only bit-exactness test for QSA LANE_CELL streaming pair-fold (unbiased-halo:af3cdb).
// Verifies 0-ULP memcmp equality between the original 32-element butterfly fold (o=16..1)
// and the streaming 16-element pair-fold (fold l+16 immediately, then o=8..1) across
// HPT=1..4, adversarial magnitudes, denormals, negative values, signed zeros, all -0.0f,
// NaN/Inf, and planted negative controls (sequential sum and dot8 FMA contraction must fail
// bit-exactness).

#include "strata/kernels/qsa_pairfold.hpp"

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>

namespace {

template <int HPT>
void butterfly32_ref(const float s[HPT][32], float scale, float out[HPT]) {
    float a[HPT][32];
    for (int l = 0; l < 32; ++l) {
        for (int j = 0; j < HPT; ++j) {
            a[j][l] = s[j][l];
        }
    }
    for (int j = 0; j < HPT; ++j) {
        for (int o = 16; o > 0; o >>= 1) {
            for (int l = 0; l < o; ++l) {
                a[j][l] = a[j][l] + a[j][l + o];
            }
        }
        out[j] = a[j][0] * scale;
    }
}

template <int HPT>
void streaming_pairfold16(const float s[HPT][32], float scale, float out[HPT]) {
    float a[HPT][16];
    for (int l = 0; l < 32; ++l) {
        for (int j = 0; j < HPT; ++j) {
            strata::kernels::qsa_pairfold_step(a[j], l, s[j][l]);
        }
    }
    for (int j = 0; j < HPT; ++j) {
        out[j] = strata::kernels::qsa_pairfold_reduce16(a[j], scale);
    }
}

// Dot8 helper: exact IEEE mul+add chain vs FMA-contracted negative control.
float dot8_exact(const float k[8], const float q[8]) {
    volatile float p0 = k[0] * q[0], p1 = k[1] * q[1], p2 = k[2] * q[2], p3 = k[3] * q[3];
    volatile float p4 = k[4] * q[4], p5 = k[5] * q[5], p6 = k[6] * q[6], p7 = k[7] * q[7];
    return ((((((p0 + p1) + p2) + p3) + p4) + p5) + p6) + p7;
}

float dot8_fma_negctl(const float k[8], const float q[8]) {
    float s = k[0] * q[0];
    for (int i = 1; i < 8; ++i) s = std::fmaf(k[i], q[i], s);
    return s;
}

// Planted negative control: sequential sum changes the add-tree order.
template <int HPT>
void sequential_sum_negctl(const float s[HPT][32], float scale, float out[HPT]) {
    for (int j = 0; j < HPT; ++j) {
        float acc = 0.0f;
        for (int l = 0; l < 32; ++l) {
            acc = acc + s[j][l];
        }
        out[j] = acc * scale;
    }
}

bool bits_equal(const float* a, const float* b, int n) {
    for (int i = 0; i < n; ++i) {
        if (std::isnan(a[i]) && std::isnan(b[i])) {
            continue;
        }
        if (std::memcmp(&a[i], &b[i], sizeof(float)) != 0) {
            return false;
        }
    }
    return true;
}

uint32_t xorshift32(uint32_t& state) {
    uint32_t x = state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    state = x;
    return x;
}

template <int HPT>
int run_suite(const char* name, int& passed, int& total) {
    const float scale = 0.0625f;
    int fails = 0;

    auto check = [&](const char* case_name, const float s[HPT][32]) {
        float ref[HPT], got[HPT];
        butterfly32_ref<HPT>(s, scale, ref);
        streaming_pairfold16<HPT>(s, scale, got);
        ++total;
        if (bits_equal(ref, got, HPT)) {
            ++passed;
        } else {
            ++fails;
            std::fprintf(stderr, "FAIL [%s/%s]: bit mismatch\n", name, case_name);
        }
    };

    // 1. Adversarial magnitudes (catastrophic cancellation)
    {
        float s[HPT][32]{};
        for (int j = 0; j < HPT; ++j) {
            s[j][0] = 1e20f;
            s[j][1] = 1.0f;
            s[j][16] = -1e20f;
            s[j][17] = 1e-7f;
            s[j][31] = -0.5f;
        }
        check("adversarial_magnitudes", s);
    }

    // 2. Denormals
    {
        float s[HPT][32]{};
        const float den = std::numeric_limits<float>::denorm_min();
        for (int j = 0; j < HPT; ++j) {
            for (int l = 0; l < 32; ++l) {
                s[j][l] = (l & 1) ? -den * float(l + 1) : den * float(l + 1);
            }
        }
        check("denormals", s);
    }

    // 3. Negative values and signed zeros
    {
        float s[HPT][32]{};
        for (int j = 0; j < HPT; ++j) {
            for (int l = 0; l < 32; ++l) {
                s[j][l] = (l % 3 == 0) ? -0.0f : -float(l + j + 1) * 0.125f;
            }
        }
        check("negative_and_signed_zero", s);
    }

    // 3b. All -0.0f (must preserve -0.0f sign bit)
    {
        float s[HPT][32]{};
        for (int j = 0; j < HPT; ++j) {
            for (int l = 0; l < 32; ++l) {
                s[j][l] = -0.0f;
            }
        }
        check("all_neg_zero", s);
    }

    // 4. NaN / Inf edge cases (volatile copies prevent asymmetric const-folding)
    {
        float s[HPT][32]{};
        volatile float inf = std::numeric_limits<float>::infinity();
        volatile float ninf = -std::numeric_limits<float>::infinity();
        volatile float qnan = std::numeric_limits<float>::quiet_NaN();
        for (int j = 0; j < HPT; ++j) {
            s[j][0] = inf;
            s[j][16] = ninf; // inf + (-inf) -> NaN
            s[j][1] = qnan;
            s[j][2] = ninf;
        }
        check("nan_inf", s);
    }

    // 5. Random stress vectors
    {
        const int fails_before = fails;
        uint32_t rng = 0xAF3CDB01u + static_cast<uint32_t>(HPT) * 17u;
        float s[HPT][32]{};
        for (int t = 0; t < 200; ++t) {
            for (int j = 0; j < HPT; ++j) {
                for (int l = 0; l < 32; ++l) {
                    int32_t v = static_cast<int32_t>(xorshift32(rng) % 20001u) - 10000;
                    s[j][l] = static_cast<float>(v) * 1e-3f;
                }
            }
            float ref[HPT], got[HPT];
            butterfly32_ref<HPT>(s, scale, ref);
            streaming_pairfold16<HPT>(s, scale, got);
            if (!bits_equal(ref, got, HPT)) {
                ++fails;
                std::fprintf(stderr, "FAIL [%s/random_%d]: bit mismatch\n", name, t);
                break;
            }
        }
        ++total;
        if (fails == fails_before) ++passed;
    }

    return fails;
}

} // namespace

int main() {
    int passed = 0;
    int total = 0;
    int fails = 0;

    fails += run_suite<1>("HPT=1", passed, total);
    fails += run_suite<2>("HPT=2", passed, total);
    fails += run_suite<3>("HPT=3", passed, total);
    fails += run_suite<4>("HPT=4", passed, total);

    // Planted negative control 1: sequential sum differs from the binary butterfly tree.
    {
        float s[1][32]{};
        s[0][0] = 1e20f;
        s[0][1] = 1.0f;
        s[0][16] = -1e20f;
        float ref[1], bad[1], good[1];
        butterfly32_ref<1>(s, 1.0f, ref);
        sequential_sum_negctl<1>(s, 1.0f, bad);
        streaming_pairfold16<1>(s, 1.0f, good);
        const bool negctl_red = !bits_equal(ref, bad, 1);
        const bool fix_green = bits_equal(ref, good, 1);
        ++total;
        if (negctl_red && fix_green) {
            ++passed;
            std::printf("negctl: RED->GREEN PASS (ref=%g, seq=%g, pairfold=%g)\n",
                        ref[0], bad[0], good[0]);
        } else {
            ++fails;
            std::fprintf(stderr, "FAIL [negctl]: negctl_red=%d fix_green=%d\n",
                         negctl_red, fix_green);
        }
    }

    // Planted negative control 2: dot8 FMA contraction differs from exact IEEE mul+add.
    {
        const float eps = std::ldexp(1.0f, -13);
        const float k[8] = {1.0f, 1.0f + eps, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        const float q[8] = {-1.0f, 1.0f - eps, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float s_exact[1][32]{}, s_fma[1][32]{};
        s_exact[0][0] = dot8_exact(k, q);
        s_fma[0][0] = dot8_fma_negctl(k, q);
        float ref[1], bad[1], good[1];
        butterfly32_ref<1>(s_exact, 1.0f, ref);
        streaming_pairfold16<1>(s_fma, 1.0f, bad);
        streaming_pairfold16<1>(s_exact, 1.0f, good);
        const bool negctl_red = !bits_equal(ref, bad, 1);
        const bool fix_green = bits_equal(ref, good, 1);
        ++total;
        if (negctl_red && fix_green) {
            ++passed;
            std::printf("negctl_fma: RED->GREEN PASS (ref=%g, fma=%g, exact=%g)\n",
                        ref[0], bad[0], good[0]);
        } else {
            ++fails;
            std::fprintf(stderr, "FAIL [negctl_fma]: negctl_red=%d fix_green=%d\n",
                         negctl_red, fix_green);
        }
    }

    std::printf("qsa_pairfold_test: %d/%d PASS\n", passed, total);
    return fails == 0 ? 0 : 1;
}
