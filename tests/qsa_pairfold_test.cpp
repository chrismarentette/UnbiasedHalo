// Host-only bit-exactness test for QSA LANE_CELL streaming pair-fold (unbiased-halo:af3cdb).
// Verifies 0-ULP memcmp equality between the original 32-element butterfly fold (o=16..1)
// and the streaming 16-element pair-fold (fold l+16 immediately, then o=8..1) across
// HPT=1..3, adversarial magnitudes, denormals, negative values, signed zeros, NaN/Inf,
// and a planted negative control (sequential sum must fail bit-exactness).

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
            if (l < 16) a[j][l] = s[j][l];
            else a[j][l - 16] = a[j][l - 16] + s[j][l];
        }
    }
    for (int j = 0; j < HPT; ++j) {
        for (int o = 8; o > 0; o >>= 1) {
            for (int l = 0; l < o; ++l) {
                a[j][l] = a[j][l] + a[j][l + o];
            }
        }
        out[j] = a[j][0] * scale;
    }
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
    return std::memcmp(a, b, static_cast<size_t>(n) * sizeof(float)) == 0;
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

    // 4. NaN / Inf edge cases
    {
        float s[HPT][32]{};
        const float inf = std::numeric_limits<float>::infinity();
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        for (int j = 0; j < HPT; ++j) {
            s[j][0] = inf;
            s[j][16] = -inf; // inf + (-inf) -> NaN
            s[j][1] = qnan;
            s[j][2] = -inf;
        }
        check("nan_inf", s);
    }

    // 5. Random stress vectors
    {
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
        if (fails == 0) ++passed;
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

    // Planted negative control: sequential sum differs from the binary butterfly tree.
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

    std::printf("qsa_pairfold_test: %d/%d PASS\n", passed, total);
    return fails == 0 ? 0 : 1;
}
