// Host-only 0-ULP bit-exact unit test for unbiased-halo:1d6874 (Pillar C C4+C5).
// Includes the production header ncx_split_half_helpers.h directly.
// Verifies:
//   (C5) k_gemv_q8h split-half NC weight prefetch/consume matches whole-row prefetch bit-for-bit.
//   (C4) k_expert_iq_w1/w2_wmma_hip non-sub16 `else` branch per-mi scoped itile drain matches
//        simultaneous itile[NT_M] bit-for-bit.
//   (Helpers) Boundary & indexing invariants for ncx_split_half_h0/h1/base and ncx_iq_else_*.
// Negative controls:
//   -DNEGCTL_C5_SWAP_ORDER : planted C5 half-order swap must fail (RED).
//   -DNEGCTL_C4_SWAP_PAIR  : planted C4 channel-scale mismatch must fail (RED).

#include "ncx_split_half_helpers.h"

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

// ---------- (Helpers) Production header boundary & indexing invariants ----------
static bool test_production_helpers() {
    if (ncx::ncx_split_half_h0(1) != 1 || ncx::ncx_split_half_h1(1) != 0) return false;
    if (ncx::ncx_split_half_h0(3) != 1 || ncx::ncx_split_half_h1(3) != 2) return false;
    if (ncx::ncx_split_half_h0(8) != 4 || ncx::ncx_split_half_h1(8) != 4) return false;
    if (ncx::ncx_split_half_h0(12) != 6 || ncx::ncx_split_half_h1(12) != 6) return false;

    for (int nc : {1, 2, 3, 8, 12}) {
        const int h0 = ncx::ncx_split_half_h0(nc);
        const int h1 = ncx::ncx_split_half_h1(nc);
        if (h0 + h1 != nc) return false;
        for (int c = 0; c < h0; ++c) {
            if (ncx::ncx_split_half_base(0, c, h0, 7) != c * 512 + 7 * 16) return false;
        }
        for (int c = 0; c < h1; ++c) {
            if (ncx::ncx_split_half_base(1, c, h0, 7) != (h0 + c) * 512 + 7 * 16) return false;
        }
    }

    for (int sbi = 0; sbi < 3; ++sbi) {
        for (int ib = 0; ib < 8; ++ib) {
            const int ch = ncx::ncx_iq_else_ch(sbi, ib);
            if (ch != ((sbi * 256 + ib * 32) >> 7)) return false;
            for (int t = 0; t < 2; ++t) {
                const int sub16 = ncx::ncx_iq_else_sub16(ib, t);
                if (sub16 != ib * 2 + t) return false;
                if (ncx::ncx_iq_else_koff(sbi, sub16) != sbi * 256 + sub16 * 16) return false;
            }
        }
    }
    return true;
}

// ---------- (C5) Split-half NC weight prefetch vs whole-row prefetch ----------
template <int NC, int RW, bool X16>
static bool test_c5_split_half_nc() {
    constexpr int NC_H0 = ncx::ncx_split_half_h0(NC);
#ifndef NEGCTL_C5_SWAP_ORDER
    constexpr int NC_H1 = ncx::ncx_split_half_h1(NC);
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

    // Split-half using production ncx_split_half_base indexing
    float got[RW];
    for (int r = 0; r < RW; ++r) got[r] = 0.f;
#ifdef NEGCTL_C5_SWAP_ORDER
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
        const int cc = ncx::ncx_split_half_base(0, c, NC_H0, 0) / 512;
        for (int r = 0; r < RW; ++r) {
            const float val = X16 ? static_cast<float>(sh[r * NC + cc] * 256 + sl[r * NC + cc])
                                  : static_cast<float>(sh[r * NC + cc]);
            got[r] = std::fmaf(e[r * NC + cc] * s[cc], val, got[r]);
        }
    }
    if constexpr (NC_H1 > 0) {
        for (int c = 0; c < NC_H1; ++c) {
            const int cc = ncx::ncx_split_half_base(1, c, NC_H0, 0) / 512;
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

// ---------- (C4) Non-sub16 `else` branch per-mi scoped itile vs simultaneous itile[NT_M] ----------
template <int NT_M, int NSB>
static bool test_c4_iq_else_scoped_itile() {
    uint32_t seed = 0x1d6874a4u ^ (NT_M * 17u) ^ (NSB * 5u);
    float ref[NT_M][8] = {};
    float got[NT_M][8] = {};
    constexpr int MAX_CH = (NSB * 256) >> 7;
    std::vector<float> xsc(NT_M * 8 * (MAX_CH + 1));
    for (float& v : xsc) v = rand_f32(seed, 0.25f);

    for (int sbi = 0; sbi < NSB; ++sbi) {
        for (int ib = 0; ib < 8; ++ib) {
            const float wsc = rand_f32(seed, 0.1f);
            int part[2][NT_M][8];
            for (int t = 0; t < 2; ++t) {
                for (int mi = 0; mi < NT_M; ++mi) {
                    for (int i = 0; i < 8; ++i) {
                        part[t][mi][i] = static_cast<int>(lcg(seed) % 2001u) - 1000;
                    }
                }
            }

            // Reference: simultaneous itile[NT_M] across t=0,1 then drain
            {
                int itile[NT_M][8] = {};
                for (int t = 0; t < 2; ++t) {
                    for (int mi = 0; mi < NT_M; ++mi) {
                        for (int i = 0; i < 8; ++i) itile[mi][i] += part[t][mi][i];
                    }
                }
                const int ch = (sbi * 256 + ib * 32) >> 7;
                for (int mi = 0; mi < NT_M; ++mi) {
                    for (int i = 0; i < 8; ++i) {
                        const float s = xsc[((mi * 8 + i) * (MAX_CH + 1)) + ch];
                        ref[mi][i] = std::fmaf(static_cast<float>(itile[mi][i]), wsc * s, ref[mi][i]);
                    }
                }
            }

            // New: per-mi single scoped itile using production ncx_iq_else_* helpers
            {
#ifdef NEGCTL_C4_SWAP_PAIR
                const int ch = (ncx::ncx_iq_else_ch(sbi, ib) + 1) % (MAX_CH + 1);
#else
                const int ch = ncx::ncx_iq_else_ch(sbi, ib);
#endif
                for (int mi = 0; mi < NT_M; ++mi) {
                    int itile[8] = {};
                    for (int t = 0; t < 2; ++t) {
                        (void)ncx::ncx_iq_else_koff(sbi, ncx::ncx_iq_else_sub16(ib, t));
                        for (int i = 0; i < 8; ++i) itile[i] += part[t][mi][i];
                    }
                    for (int i = 0; i < 8; ++i) {
                        const float s = xsc[((mi * 8 + i) * (MAX_CH + 1)) + ch];
                        got[mi][i] = std::fmaf(static_cast<float>(itile[i]), wsc * s, got[mi][i]);
                    }
                }
            }
        }
    }

    for (int mi = 0; mi < NT_M; ++mi) {
        for (int i = 0; i < 8; ++i) {
            if (f32_bits(ref[mi][i]) != f32_bits(got[mi][i])) {
                std::fprintf(stderr, "FAIL C4 (NT_M=%d,NSB=%d) mi=%d i=%d ref=0x%08x got=0x%08x\n",
                             NT_M, NSB, mi, i, f32_bits(ref[mi][i]), f32_bits(got[mi][i]));
                return false;
            }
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
    run(test_production_helpers(), "production_helpers");
    run(test_c5_split_half_nc<12, 4, false>(), "c5_k6144_rw4_x8");
    run(test_c5_split_half_nc<12, 4, true>(), "c5_k6144_rw4_x16");
    run(test_c5_split_half_nc<8, 2, false>(), "c5_k4096_rw2_x8");
    run(test_c5_split_half_nc<3, 1, true>(), "c5_nc3_rw1_x16");
    run(test_c5_split_half_nc<1, 4, false>(), "c5_nc1_rw4_x8");
    run(test_c4_iq_else_scoped_itile<2, 3>(), "c4_w1_else_ntm2_nsb3");
    run(test_c4_iq_else_scoped_itile<2, 2>(), "c4_w2_else_ntm2_nsb2");

    std::printf("test_ncx_spills_wmma_0ulp: %d/%d PASS\n", pass, total);
    return (pass == total) ? 0 : 1;
}
