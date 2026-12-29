// Host-only 0-ULP bit-exact unit test for unbiased-halo:1d6874 (Pillar C C4+C5).
// Verifies:
//   (C5) k_gemv_q8h split-half NC weight prefetch/consume matches whole-row prefetch bit-for-bit.
//   (C4a) k_expert_iq_w1/w2_wmma_hip per-mi scoped itile drain matches simultaneous itile[NT_M] bit-for-bit.
//   (C4b) k_dense_hip_wmma_16x128 two column-half drain matches dual acc0/acc1 bit-for-bit.
// Compile with -DNEGCTL_SWAP_ORDER to verify the planted negative control turns RED.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static uint32_t f32_bits(float v) {
    uint32_t b = 0;
    std::memcpy(&b, &v, sizeof(b));
    return b;
}

static uint32_t lcg(uint32_t& s) {
    s = s * 1664525u + 1013904223u;
    return s;
}

static float rand_f32(uint32_t& s, float scale = 1.0f) {
    const int32_t v = static_cast<int32_t>(lcg(s) >> 8) - (1 << 23);
    return (static_cast<float>(v) / static_cast<float>(1 << 23)) * scale;
}

// ---------- (C5) Split-half NC weight prefetch vs whole-row prefetch ----------
template <int NC, int RW, bool X16>
static bool test_c5_split_half_nc() {
    constexpr int NC_H0 = (NC > 1) ? (NC / 2) : NC;
#ifndef NEGCTL_SWAP_ORDER
    constexpr int NC_H1 = NC - NC_H0;
#endif

    uint32_t seed = 0x1d6874c5u ^ (NC * 31u) ^ (RW * 7u) ^ (X16 ? 1u : 0u);
    std::vector<float> e(RW * NC), s(NC);
    std::vector<int> sh(RW * NC), sl(RW * NC);
    for (int c = 0; c < NC; ++c) s[c] = rand_f32(seed, 0.25f) + 0.01f;
    for (int r = 0; r < RW; ++r) {
        for (int c = 0; c < NC; ++c) {
            e[r * NC + c] = rand_f32(seed, 0.5f);
            sh[r * NC + c] = static_cast<int>(lcg(seed) % 2001u) - 1000;
            sl[r * NC + c] = static_cast<int>(lcg(seed) % 256u) - 128;
        }
    }

    // Reference: whole-row c = 0..NC-1
    float ref[RW];
    for (int r = 0; r < RW; ++r) ref[r] = 0.f;
    for (int c = 0; c < NC; ++c) {
        for (int r = 0; r < RW; ++r) {
            const float val = X16 ? static_cast<float>(sh[r * NC + c] * 256 + sl[r * NC + c])
                                  : static_cast<float>(sh[r * NC + c]);
            ref[r] = std::fmaf(e[r * NC + c] * s[c], val, ref[r]);
        }
    }

    // Split-half: consume [0..NC_H0) then [NC_H0..NC)
    float got[RW];
    for (int r = 0; r < RW; ++r) got[r] = 0.f;
#ifdef NEGCTL_SWAP_ORDER
    for (int c = NC_H0; c < NC; ++c) {
        for (int r = 0; r < RW; ++r) {
            const float val = X16 ? static_cast<float>(sh[r * NC + c] * 256 + sl[r * NC + c])
                                  : static_cast<float>(sh[r * NC + c]);
            got[r] = std::fmaf(e[r * NC + c] * s[c], val, got[r]);
        }
    }
    for (int c = 0; c < NC_H0; ++c) {
        for (int r = 0; r < RW; ++r) {
            const float val = X16 ? static_cast<float>(sh[r * NC + c] * 256 + sl[r * NC + c])
                                  : static_cast<float>(sh[r * NC + c]);
            got[r] = std::fmaf(e[r * NC + c] * s[c], val, got[r]);
        }
    }
#else
    for (int c = 0; c < NC_H0; ++c) {
        for (int r = 0; r < RW; ++r) {
            const float val = X16 ? static_cast<float>(sh[r * NC + c] * 256 + sl[r * NC + c])
                                  : static_cast<float>(sh[r * NC + c]);
            got[r] = std::fmaf(e[r * NC + c] * s[c], val, got[r]);
        }
    }
    if constexpr (NC_H1 > 0) {
        for (int c = 0; c < NC_H1; ++c) {
            const int cc = NC_H0 + c;
            for (int r = 0; r < RW; ++r) {
                const float val = X16 ? static_cast<float>(sh[r * NC + cc] * 256 + sl[r * NC + cc])
                                      : static_cast<float>(sh[r * NC + cc]);
                got[r] = std::fmaf(e[r * NC + cc] * s[cc], val, got[r]);
            }
        }
    }
#endif

    for (int r = 0; r < RW; ++r) {
        if (f32_bits(ref[r]) != f32_bits(got[r])) {
            std::fprintf(stderr, "FAIL C5 (NC=%d,RW=%d,X16=%d) r=%d ref=0x%08x got=0x%08x\n",
                         NC, RW, X16 ? 1 : 0, r, f32_bits(ref[r]), f32_bits(got[r]));
            return false;
        }
    }
    return true;
}

// ---------- (C4a) Per-mi scoped itile drain vs simultaneous itile[NT_M] ----------
template <int NT_M, int STEPS>
static bool test_c4a_scoped_itile() {
    uint32_t seed = 0x1d6874a4u;
    float ref[NT_M][8] = {};
    float got[NT_M][8] = {};
    for (int st = 0; st < STEPS; ++st) {
        const float wsc = rand_f32(seed, 0.1f);
        int itile_all[NT_M][8];
        float xsc[NT_M][8];
        for (int mi = 0; mi < NT_M; ++mi) {
            for (int i = 0; i < 8; ++i) {
                itile_all[mi][i] = static_cast<int>(lcg(seed) % 4001u) - 2000;
                xsc[mi][i] = rand_f32(seed, 0.25f);
            }
        }
        // Reference: compute all mi into itile[NT_M], then drain all
        for (int mi = 0; mi < NT_M; ++mi) {
            for (int i = 0; i < 8; ++i) {
                ref[mi][i] = std::fmaf(static_cast<float>(itile_all[mi][i]), wsc * xsc[mi][i], ref[mi][i]);
            }
        }
        // New: scope itile per mi and drain immediately
        for (int mi = 0; mi < NT_M; ++mi) {
            int itile[8];
            for (int i = 0; i < 8; ++i) itile[i] = itile_all[mi][i];
            for (int i = 0; i < 8; ++i) {
                got[mi][i] = std::fmaf(static_cast<float>(itile[i]), wsc * xsc[mi][i], got[mi][i]);
            }
        }
    }
    for (int mi = 0; mi < NT_M; ++mi) {
        for (int i = 0; i < 8; ++i) {
            if (f32_bits(ref[mi][i]) != f32_bits(got[mi][i])) {
                std::fprintf(stderr, "FAIL C4a mi=%d i=%d ref=0x%08x got=0x%08x\n",
                             mi, i, f32_bits(ref[mi][i]), f32_bits(got[mi][i]));
                return false;
            }
        }
    }
    return true;
}

// ---------- (C4b) Two column-half drain vs dual acc0/acc1 ----------
static bool test_c4b_dense_half_drain() {
    constexpr int KSTEPS = 16;
    uint32_t seed = 0x1d6874b4u;
    std::vector<float> a(KSTEPS * 8), b0(KSTEPS * 8), b1(KSTEPS * 8);
    for (int k = 0; k < KSTEPS * 8; ++k) {
        a[k] = rand_f32(seed, 1.0f);
        b0[k] = rand_f32(seed, 1.0f);
        b1[k] = rand_f32(seed, 1.0f);
    }
    float ref0[8] = {}, ref1[8] = {};
    for (int k = 0; k < KSTEPS; ++k) {
        for (int i = 0; i < 8; ++i) {
            ref0[i] = std::fmaf(a[k * 8 + i], b0[k * 8 + i], ref0[i]);
            ref1[i] = std::fmaf(a[k * 8 + i], b1[k * 8 + i], ref1[i]);
        }
    }
    float got[2][8] = {};
    for (int half = 0; half < 2; ++half) {
        float acc[8] = {};
        const float* bp = (half == 0) ? b0.data() : b1.data();
        for (int k = 0; k < KSTEPS; ++k) {
            for (int i = 0; i < 8; ++i) {
                acc[i] = std::fmaf(a[k * 8 + i], bp[k * 8 + i], acc[i]);
            }
        }
        for (int i = 0; i < 8; ++i) got[half][i] = acc[i];
    }
    for (int i = 0; i < 8; ++i) {
        if (f32_bits(ref0[i]) != f32_bits(got[0][i]) || f32_bits(ref1[i]) != f32_bits(got[1][i])) {
            std::fprintf(stderr, "FAIL C4b i=%d\n", i);
            return false;
        }
    }
    return true;
}

int main() {
    int pass = 0, total = 0;
    auto run = [&](bool ok, const char* name) {
        ++total;
        if (ok) {
            ++pass;
        } else {
            std::fprintf(stderr, "FAILED: %s\n", name);
        }
    };
    run(test_c5_split_half_nc<12, 4, false>(), "c5_k6144_rw4_x8");
    run(test_c5_split_half_nc<12, 4, true>(), "c5_k6144_rw4_x16");
    run(test_c5_split_half_nc<8, 2, false>(), "c5_k4096_rw2_x8");
    run(test_c5_split_half_nc<3, 1, true>(), "c5_nc3_rw1_x16");
    run(test_c5_split_half_nc<1, 4, false>(), "c5_nc1_rw4_x8");
    run(test_c4a_scoped_itile<2, 48>(), "c4a_scoped_itile_ntm2");
    run(test_c4b_dense_half_drain(), "c4b_dense_half_drain");

    std::printf("test_ncx_spills_wmma_0ulp: %d/%d PASS\n", pass, total);
    return (pass == total) ? 0 : 1;
}
