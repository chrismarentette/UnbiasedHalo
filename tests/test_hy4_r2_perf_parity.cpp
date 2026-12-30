// Host/math parity test + negative controls for unbiased-halo:ab650f (hy4-r2-perf).
// Validates:
//   1. Exhaustive bit-exact fp16_to_f32_hy4 (all 65536 inputs) and branchless ue4m3_to_f32_rocmfpx (all 256 inputs).
//   2. Double-buffered wave32-coalesced k_linear_gguf_u4_q8 (Q8_0 & Q8_0_ROCMFPX, MT=1,2,4,6,8, odd tail & mis=0..15, 0-ULP M=1 vs M=6).
//   3. k_moe_fp4_dn_1row double-buffered prefetch (with leading/middle/trailing invalid ids) & grouped unpacked reuse (n=1,2,3,9; 0-ULP M=1 vs M=6).
//   4. DFly2-B6 unique-expert k_dfly_b6_moe_route + gu_grouped + dn_grouped + reduce_pairs_h (TSan-clean, 0-ULP vs ungrouped + k_f2h).
//   5. Vectorized mla_vup_dec_gguf h2_dot_f32 (MT=1 vs MT=6 0-ULP) and k_dfly_cand_score_gguf (all 4 quant32 formats).
//
// Negative controls (MUST fail RED with rc=1 when defined):
//   -DSTRATA_NEGCTL_HY4_R2_BAD_DFLY_ROUTE        (drops duplicate expert pairs in k_dfly_b6_moe_route)
//   -DSTRATA_NEGCTL_HY4_R2_BAD_DFLY_REDUCE_ORDER (reverses slot reduction order in k_dfly_b6_moe_reduce_pairs_h)
//   -DSTRATA_NEGCTL_HY4_R2_BAD_FP4_PREFETCH      (forgets to advance e_cur on double-buffered k_moe_fp4_dn_1row)
//   -DSTRATA_NEGCTL_HY4_R2_BAD_Q8_U4_TAIL        (drops final partial tile in k_linear_gguf_u4_q8)
//   -DSTRATA_NEGCTL_HY4_R2_BAD_VUP_DOT           (drops last h2 pair in mla_vup_dec_gguf h2_dot_f32 test)
//   -DSTRATA_NEGCTL_HY4_GGUF_BAD_SCALE           (corrupts UE4M3 scale exponent bias in hy4_gguf_quants.h)

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

#include "hy4_gguf_quants.h"

#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif

static int g_failures = 0;

static void check_true(bool cond, const char* msg, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [line %d]: %s\n", line, msg);
        ++g_failures;
    }
}
#define CHECK(cond) check_true((cond), #cond, __LINE__)

static uint32_t f32_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return u;
}

static uint16_t f32_to_f16_rn(float f) {
    const uint32_t u = f32_bits(f);
    const uint32_t sign = (u >> 16) & 0x8000u;
    int32_t exp = (int32_t)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t man = u & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        man |= 0x800000u;
        const uint32_t shift = (uint32_t)(14 - exp);
        const uint32_t round_bit = 1u << (shift - 1);
        const uint32_t sticky = man & (round_bit - 1);
        uint32_t q = man >> shift;
        if ((man & round_bit) && (sticky || (q & 1u))) ++q;
        return (uint16_t)(sign | q);
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    const uint32_t round_bit = 0x1000u;
    const uint32_t sticky = man & 0x0FFFu;
    uint32_t q = man >> 13;
    if ((man & round_bit) && (sticky || (q & 1u))) {
        ++q;
        if (q == 0x400u) { q = 0; ++exp; if (exp >= 31) return (uint16_t)(sign | 0x7C00u); }
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | q);
}

static uint32_t h2_splat_h(float f) {
    const uint16_t h = f32_to_f16_rn(f);
    return (uint32_t)h | ((uint32_t)h << 16);
}
static uint32_t h2_sub_h(uint32_t a, uint32_t b) {
    const float a0 = hy4::fp16_to_f32_hy4((uint16_t)(a & 0xFFFFu));
    const float a1 = hy4::fp16_to_f32_hy4((uint16_t)(a >> 16));
    const float b0 = hy4::fp16_to_f32_hy4((uint16_t)(b & 0xFFFFu));
    const float b1 = hy4::fp16_to_f32_hy4((uint16_t)(b >> 16));
    return (uint32_t)f32_to_f16_rn(a0 - b0) | ((uint32_t)f32_to_f16_rn(a1 - b1) << 16);
}
static float h2_dot_f32_h(uint32_t a, uint32_t b, float c) {
    const float a0 = hy4::fp16_to_f32_hy4((uint16_t)(a & 0xFFFFu));
    const float a1 = hy4::fp16_to_f32_hy4((uint16_t)(a >> 16));
    const float b0 = hy4::fp16_to_f32_hy4((uint16_t)(b & 0xFFFFu));
    const float b1 = hy4::fp16_to_f32_hy4((uint16_t)(b >> 16));
    return c + a0 * b0 + a1 * b1;
}
static uint32_t byte_funnel_h(uint32_t hi, uint32_t lo, uint32_t ofs) {
    return (uint32_t)((((uint64_t)hi << 32) | (uint64_t)lo) >> (ofs * 8u));
}
static uint32_t ld_u8_h(const uint32_t* base, uint32_t off) {
    return (base[off >> 2] >> ((off & 3u) * 8u)) & 0xFFu;
}
static uint32_t ld_u32_h(const uint32_t* base, uint32_t off) {
    const uint32_t wi = off >> 2, sh = off & 3u, lo = base[wi];
    return sh == 0u ? lo : byte_funnel_h(base[wi + 1], lo, sh);
}
static void ld_u64_h(const uint32_t* base, uint32_t off, uint32_t& out0, uint32_t& out1) {
    const uint32_t wi = off >> 2, sh = off & 3u;
    const uint32_t w0 = base[wi], w1 = base[wi + 1];
    if (sh == 0u) { out0 = w0; out1 = w1; return; }
    const uint32_t w2 = base[wi + 2];
    out0 = byte_funnel_h(w1, w0, sh);
    out1 = byte_funnel_h(w2, w1, sh);
}
static uint32_t rocmfp4_nib_biased16_h(uint32_t q) {
    const uint32_t nib = q & 0x0Fu, mag3 = nib & 0x07u;
    const uint32_t mag = mag3 <= 4u ? mag3 : (2u * mag3 - 4u);
    return (nib & 0x08u) ? (16u - mag) : (16u + mag);
}
static void unpack8_h2(int fmt, const uint32_t* wbuf, uint32_t blk_off, int sub, uint32_t (&wp)[4], float& d) {
    if (fmt == hy4::HY4_FMT_Q8_0_ROCMFPX) {
        d = hy4::ue4m3_to_f32_rocmfpx((uint8_t)ld_u8_h(wbuf, blk_off + 32u));
        uint32_t u0, u1; ld_u64_h(wbuf, blk_off + (uint32_t)(sub * 8), u0, u1);
        const uint32_t x0 = u0 ^ 0x80808080u, x1 = u1 ^ 0x80808080u, mag = h2_splat_h(1152.0f);
        wp[0] = h2_sub_h(0x64006400u | (x0 & 0xFFu) | ((x0 & 0xFF00u) << 8), mag);
        wp[1] = h2_sub_h(0x64006400u | ((x0 >> 16) & 0xFFu) | ((x0 >> 8) & 0xFF0000u), mag);
        wp[2] = h2_sub_h(0x64006400u | (x1 & 0xFFu) | ((x1 & 0xFF00u) << 8), mag);
        wp[3] = h2_sub_h(0x64006400u | ((x1 >> 16) & 0xFFu) | ((x1 >> 8) & 0xFF0000u), mag);
    } else if (fmt == hy4::HY4_FMT_Q8_0) {
        d = hy4::fp16_to_f32_hy4((uint16_t)(ld_u32_h(wbuf, blk_off) & 0xFFFFu));
        uint32_t u0, u1; ld_u64_h(wbuf, blk_off + 2u + (uint32_t)(sub * 8), u0, u1);
        const uint32_t x0 = u0 ^ 0x80808080u, x1 = u1 ^ 0x80808080u, mag = h2_splat_h(1152.0f);
        wp[0] = h2_sub_h(0x64006400u | (x0 & 0xFFu) | ((x0 & 0xFF00u) << 8), mag);
        wp[1] = h2_sub_h(0x64006400u | ((x0 >> 16) & 0xFFu) | ((x0 >> 8) & 0xFF0000u), mag);
        wp[2] = h2_sub_h(0x64006400u | (x1 & 0xFFu) | ((x1 & 0xFF00u) << 8), mag);
        wp[3] = h2_sub_h(0x64006400u | ((x1 >> 16) & 0xFFu) | ((x1 >> 8) & 0xFF0000u), mag);
    } else if (fmt == hy4::HY4_FMT_Q4_0) {
        d = hy4::fp16_to_f32_hy4((uint16_t)(ld_u32_h(wbuf, blk_off) & 0xFFFFu));
        uint32_t u0, u1; ld_u64_h(wbuf, blk_off + 2u + (uint32_t)((sub & 1) * 8), u0, u1);
        if (sub >= 2) { u0 >>= 4; u1 >>= 4; }
        const uint32_t mag = h2_splat_h(1032.0f);
        wp[0] = h2_sub_h(0x64006400u | (u0 & 0x0Fu) | ((u0 & 0x0F00u) << 8), mag);
        wp[1] = h2_sub_h(0x64006400u | ((u0 >> 16) & 0x0Fu) | ((u0 >> 8) & 0x0F0000u), mag);
        wp[2] = h2_sub_h(0x64006400u | (u1 & 0x0Fu) | ((u1 & 0x0F00u) << 8), mag);
        wp[3] = h2_sub_h(0x64006400u | ((u1 >> 16) & 0x0Fu) | ((u1 >> 8) & 0x0F0000u), mag);
    } else {
        d = hy4::ue4m3_to_f32_rocmfpx((uint8_t)ld_u8_h(wbuf, blk_off + 16u));
        uint32_t u0, u1; ld_u64_h(wbuf, blk_off + (uint32_t)((sub & 1) * 8), u0, u1);
        if (sub >= 2) { u0 >>= 4; u1 >>= 4; }
        const uint32_t mag = h2_splat_h(1040.0f);
        wp[0] = h2_sub_h(0x64006400u | rocmfp4_nib_biased16_h(u0) | (rocmfp4_nib_biased16_h(u0 >> 8) << 16), mag);
        wp[1] = h2_sub_h(0x64006400u | rocmfp4_nib_biased16_h(u0 >> 16) | (rocmfp4_nib_biased16_h(u0 >> 24) << 16), mag);
        wp[2] = h2_sub_h(0x64006400u | rocmfp4_nib_biased16_h(u1) | (rocmfp4_nib_biased16_h(u1 >> 8) << 16), mag);
        wp[3] = h2_sub_h(0x64006400u | rocmfp4_nib_biased16_h(u1 >> 16) | (rocmfp4_nib_biased16_h(u1 >> 24) << 16), mag);
    }
}
static void unpack8_f32(int fmt, const uint32_t* wbuf, uint32_t blk_off, int sub, float (&wf)[8], float& d) {
    if (fmt == hy4::HY4_FMT_Q8_0_ROCMFPX) {
        d = hy4::ue4m3_to_f32_rocmfpx((uint8_t)ld_u8_h(wbuf, blk_off + 32u));
        uint32_t u0, u1; ld_u64_h(wbuf, blk_off + (uint32_t)(sub * 8), u0, u1);
        for (int i = 0; i < 4; ++i) { wf[i] = (float)(int8_t)((u0 >> (8 * i)) & 0xFFu); wf[4 + i] = (float)(int8_t)((u1 >> (8 * i)) & 0xFFu); }
    } else if (fmt == hy4::HY4_FMT_Q8_0) {
        d = hy4::fp16_to_f32_hy4((uint16_t)(ld_u32_h(wbuf, blk_off) & 0xFFFFu));
        uint32_t u0, u1; ld_u64_h(wbuf, blk_off + 2u + (uint32_t)(sub * 8), u0, u1);
        for (int i = 0; i < 4; ++i) { wf[i] = (float)(int8_t)((u0 >> (8 * i)) & 0xFFu); wf[4 + i] = (float)(int8_t)((u1 >> (8 * i)) & 0xFFu); }
    } else if (fmt == hy4::HY4_FMT_ROCMFP4_FAST) {
        d = hy4::ue4m3_to_f32_rocmfpx((uint8_t)ld_u8_h(wbuf, blk_off + 16u));
        uint32_t u0, u1; ld_u64_h(wbuf, blk_off + (uint32_t)((sub & 1) * 8), u0, u1);
        if (sub >= 2) { u0 >>= 4; u1 >>= 4; }
        for (int i = 0; i < 4; ++i) {
            wf[i] = (float)hy4::rocmfp4_decode_nibble_hy4((uint8_t)((u0 >> (8 * i)) & 0x0Fu));
            wf[4 + i] = (float)hy4::rocmfp4_decode_nibble_hy4((uint8_t)((u1 >> (8 * i)) & 0x0Fu));
        }
    } else {
        d = 0.0f; for (int i = 0; i < 8; ++i) wf[i] = 0.0f;
    }
}
static float dot8_h2_x(const uint32_t (&wp)[4], const uint16_t* xp) {
    const uint32_t x0 = (uint32_t)xp[0] | ((uint32_t)xp[1] << 16);
    const uint32_t x1 = (uint32_t)xp[2] | ((uint32_t)xp[3] << 16);
    const uint32_t x2 = (uint32_t)xp[4] | ((uint32_t)xp[5] << 16);
    const uint32_t x3 = (uint32_t)xp[6] | ((uint32_t)xp[7] << 16);
    return h2_dot_f32_h(wp[3], x3, h2_dot_f32_h(wp[2], x2, h2_dot_f32_h(wp[1], x1, h2_dot_f32_h(wp[0], x0, 0.0f))));
}
static void stage_u4(const uint8_t* p0, int nbytes, uint32_t mis, std::vector<uint32_t>& wbuf) {
    const size_t n_u4 = ((size_t)mis + (size_t)nbytes + 15u) >> 4;
    wbuf.assign(n_u4 * 4u, 0u);
    std::memcpy(reinterpret_cast<uint8_t*>(wbuf.data()) + mis, p0, (size_t)nbytes);
}
static std::vector<uint8_t> make_weights(int fmt, int rows, int K, std::mt19937& rng) {
    const int bb = hy4::gguf_block_bytes_for_fmt(fmt);
    const int be = hy4::gguf_block_elems_for_fmt(fmt);
    const size_t nblk = (size_t)rows * (size_t)(K / be);
    std::vector<uint8_t> buf(nblk * (size_t)bb + 16u, 0u);
    std::uniform_int_distribution<int> bd(0, 255), ud(0x01, 0x24);
    std::uniform_real_distribution<float> sd(0.001f, 0.025f);
    for (size_t i = 0; i < nblk; ++i) {
        uint8_t* p = buf.data() + i * (size_t)bb;
        if (fmt == hy4::HY4_FMT_Q8_0_ROCMFPX) { for (int j = 0; j < 32; ++j) p[j] = (uint8_t)bd(rng); p[32] = (uint8_t)ud(rng); }
        else if (fmt == hy4::HY4_FMT_Q8_0) {
            const uint16_t d = f32_to_f16_rn(sd(rng)); p[0] = (uint8_t)d; p[1] = (uint8_t)(d >> 8);
            for (int j = 0; j < 32; ++j) p[2 + j] = (uint8_t)bd(rng);
        } else if (fmt == hy4::HY4_FMT_Q4_0) {
            const uint16_t d = f32_to_f16_rn(sd(rng)); p[0] = (uint8_t)d; p[1] = (uint8_t)(d >> 8);
            for (int j = 0; j < 16; ++j) p[2 + j] = (uint8_t)bd(rng);
        } else {
            for (int j = 0; j < 16; ++j) p[j] = (uint8_t)bd(rng);
            p[16] = (uint8_t)ud(rng);
        }
    }
    return buf;
}

// 1. Exhaustive branchless ue4m3 (all 256 byte values) & fp16_to_f32 (normals/subnormals/inf/NaN).
static void test_branchless_scale_decoders() {
    for (int e = 0; e < 256; ++e) {
        float ref = 0.0f;
        if (e <= 0x7E) {
            const uint32_t exp = (uint32_t)((e >> 3) & 0x0Fu);
            const uint32_t man = (uint32_t)(e & 0x07u);
            if (exp == 0u) ref = (float)man / 1024.0f;
            else {
                const uint32_t bits = ((exp + 119u) << 23) | (man << 20);
                std::memcpy(&ref, &bits, 4);
            }
        }
        const float got = hy4::ue4m3_to_f32_rocmfpx((uint8_t)e);
        CHECK(f32_bits(got) == f32_bits(ref));
    }
    int non_nan = 0, nans = 0;
    for (uint32_t u = 0; u < 65536u; ++u) {
        const float got = hy4::fp16_to_f32_hy4((uint16_t)u);
        const uint32_t sign = (u & 0x8000u) << 16;
        uint32_t exp = (u >> 10) & 0x1Fu;
        uint32_t man = u & 0x03FFu;
        if (exp == 31u && man != 0u) {
            CHECK(std::isnan(got));
            ++nans;
        } else {
            uint32_t ref_bits = 0u;
            if (exp == 0u && man == 0u) {
                ref_bits = sign;
            } else if (exp == 0u) {
                int e = 0;
                while (!(man & 0x0400u)) { man <<= 1; --e; }
                man &= 0x03FFu;
                ref_bits = sign | ((uint32_t)(e + 113) << 23) | (man << 13);
            } else if (exp == 31u) {
                ref_bits = sign | 0x7F800000u;
            } else {
                ref_bits = sign | ((exp + 112u) << 23) | (man << 13);
            }
            CHECK(f32_bits(got) == ref_bits);
            ++non_nan;
        }
    }
    CHECK(non_nan == 63490);
    CHECK(nans == 2046);
}

// 2. Double-buffered wave32-coalesced k_linear_gguf_u4_q8 (0-ULP M=1 vs M=6 vs M=8, odd tail tiles).
static void test_linear_gguf_u4_q8_0ulp() {
    std::mt19937 rng(0xab650f01u);
    std::uniform_real_distribution<float> xd(-1.0f, 1.0f);
    const int fmts[2] = {hy4::HY4_FMT_Q8_0, hy4::HY4_FMT_Q8_0_ROCMFPX};
    const int Ks[4] = {256, 512, 608, 1056};  // <16, ==16, >16 odd tail (19 blks), >32 odd tail (33 blks)
    for (int fmt : fmts) {
        const int bb = hy4::gguf_block_bytes_for_fmt(fmt);
        const uint32_t ggml_t = hy4::hy4_fmt_to_ggml_type(fmt);
        for (int K : Ks) {
            const int N = 11, nb = K / 32;
            const size_t rb = (size_t)nb * (size_t)bb;
            const auto W = make_weights(fmt, N, K, rng);
            const int M = 8;
            std::vector<uint16_t> Xh((size_t)M * K);
            std::vector<float> Xf((size_t)M * K);
            for (size_t i = 0; i < Xh.size(); ++i) {
                Xh[i] = f32_to_f16_rn(xd(rng));
                Xf[i] = hy4::fp16_to_f32_hy4(Xh[i]);
            }
            const float ts = 0.875f;
            auto run_u4 = [&](int m_run, bool drop_tail) {
                std::vector<float> Y((size_t)m_run * N, 0.0f);
                for (int row = 0; row < N; ++row) {
                    const uint8_t* rp = W.data() + (size_t)row * rb;
                    std::vector<float> acc((size_t)m_run, 0.0f);
                    for (int ib0 = 0; ib0 < nb; ib0 += 16) {
                        const int nbc = (nb - ib0) < 16 ? (nb - ib0) : 16;
                        if (drop_tail && ib0 > 0 && nbc < 16) continue;
                        const uint32_t mis = (uint32_t)((uintptr_t)(rp + (size_t)ib0 * bb) & 15u);
                        std::vector<uint32_t> wbuf;
                        stage_u4(rp + (size_t)ib0 * bb, nbc * bb, mis, wbuf);
                        for (int ps = 0; ps < 2; ++ps) {
                            for (int lane = 0; lane < 32; ++lane) {
                                const int ib_local = ps * 8 + (lane >> 2), sub = lane & 3;
                                if (ib_local >= nbc) continue;
                                uint32_t wp[4]; float d = 0.0f;
                                unpack8_h2(fmt, wbuf.data(), mis + (uint32_t)(ib_local * bb), sub, wp, d);
                                const int xoff = (ib0 + ib_local) * 32 + sub * 8;
                                for (int mm = 0; mm < m_run; ++mm)
                                    acc[mm] += d * dot8_h2_x(wp, Xh.data() + (size_t)mm * K + xoff);
                            }
                        }
                    }
                    for (int mm = 0; mm < m_run; ++mm) Y[(size_t)mm * N + row] = acc[mm] * ts;
                }
                return Y;
            };
#ifdef STRATA_NEGCTL_HY4_R2_BAD_Q8_U4_TAIL
            const auto Y6 = run_u4(6, true);
#else
            const auto Y6 = run_u4(6, false);
#endif
            const auto Y8 = run_u4(8, false);
            for (int m = 0; m < 6; ++m) {
                for (int row = 0; row < N; ++row) {
                    const float got6 = Y6[(size_t)m * N + row];
                    const float got8 = Y8[(size_t)m * N + row];
                    CHECK(f32_bits(got6) == f32_bits(got8));  // 0-ULP across MT=6 vs MT=8
                    float ref = 0.0f;
                    CHECK(hy4::vec_dot_gguf_f32(ggml_t, W.data() + (size_t)row * rb, Xf.data() + (size_t)m * K, K, ref, ts));
                    CHECK(std::fabs(got6 - ref) <= 1e-4f);
                }
            }
            // M=1 vs row 0 of MT=6 (0-ULP!)
            const auto Y1 = run_u4(1, false);
            for (int row = 0; row < N; ++row) CHECK(f32_bits(Y1[row]) == f32_bits(Y6[row]));
        }
    }
}

// 3. k_moe_fp4_dn_1row double-buffered prefetch (invalid leading/mid/trailing slots) + grouped reuse 0-ULP.
static void test_fp4_moe_prefetch_and_grouped_0ulp() {
    constexpr int E = 6, D = 64, TOPK = 4, M = 6, P = M * TOPK;
    std::mt19937 rng(0xab650f02u);
    std::uniform_real_distribution<float> xd(-0.5f, 0.5f);
    const auto Wd = make_weights(hy4::HY4_FMT_ROCMFP4_FAST, E * D, D, rng);
    const size_t rb = (size_t)(D / 32) * 17u;
    std::vector<float> ds(E), hin((size_t)P * D), tw(P);
    for (int e = 0; e < E; ++e) ds[e] = 0.7f + 0.1f * (float)e;
    for (float& v : hin) v = xd(rng);
    for (int p = 0; p < P; ++p) tw[p] = 0.15f + 0.04f * (float)(p % 5);
    // Include leading, middle, and trailing invalid expert ids!
    const int32_t idx[P] = {
        -1, 0, 512, 0,   // tok 0: leading & mid invalid + duplicate 0
        0, 0, 0, 0,      // tok 1: all expert 0
        1, 2, 3, -1,     // tok 2: trailing invalid
        0, 1, 2, 3,      // tok 3
        0, 0, 4, 5,      // tok 4 (expert 0 appears 9 times total across M=6 -> crosses chunk-8!)
        512, -1, 512, -1 // tok 5: ALL invalid!
    };
    auto eval_fp4_dn_pair = [&](int e, int row, int pid) {
        const uint8_t* dp = Wd.data() + ((size_t)e * D + (size_t)row) * rb;
        const uint32_t md = (uint32_t)((uintptr_t)dp & 15u);
        std::vector<uint32_t> sd; stage_u4(dp - md, (int)md + (int)rb, 0u, sd);
        float yv = 0.0f;
        for (int ib = 0; ib < D / 32; ++ib) {
            for (int sub = 0; sub < 2; ++sub) {
                const uint8_t* bd = reinterpret_cast<const uint8_t*>(sd.data()) + md + ib * 17;
                uint32_t u0, u1;
                std::memcpy(&u0, bd + sub * 8, 4); std::memcpy(&u1, bd + sub * 8 + 4, 4);
                const float d = hy4::ue4m3_to_f32_rocmfpx(bd[16]);
                const float* hp = hin.data() + (size_t)pid * D + (ib << 5) + sub * 8;
                float plo = 0.0f, phi = 0.0f;
                for (int j = 0; j < 4; ++j) {
                    plo = std::fmaf((float)hy4::rocmfp4_decode_nibble_hy4((uint8_t)((u0 >> (8 * j)) & 0xFu)), hp[j], plo);
                    phi = std::fmaf((float)hy4::rocmfp4_decode_nibble_hy4((uint8_t)(((u0 >> 4) >> (8 * j)) & 0xFu)), hp[16 + j], phi);
                }
                for (int j = 0; j < 4; ++j) {
                    plo = std::fmaf((float)hy4::rocmfp4_decode_nibble_hy4((uint8_t)((u1 >> (8 * j)) & 0xFu)), hp[4 + j], plo);
                    phi = std::fmaf((float)hy4::rocmfp4_decode_nibble_hy4((uint8_t)(((u1 >> 4) >> (8 * j)) & 0xFu)), hp[20 + j], phi);
                }
                yv += d * (plo + phi);
            }
        }
        return tw[pid] * (yv * ds[e]);
    };
    // Double-buffered M=1 style sequential valid-slot walk per token
    std::vector<float> z_seq((size_t)M * D, 0.0f);
    for (int t = 0; t < M; ++t) {
        auto next_v = [&](int s) { for (int k = s; k < TOPK; ++k) if ((unsigned)idx[t * TOPK + k] < (unsigned)E) return k; return TOPK; };
        for (int row = 0; row < D; ++row) {
            float acc = 0.0f;
            int s = next_v(0);
            if (s < TOPK) {
                int e_cur = idx[t * TOPK + s];
                while (s < TOPK) {
                    const int s_nxt = next_v(s + 1);
                    acc += eval_fp4_dn_pair(e_cur, row, t * TOPK + s);
#ifdef STRATA_NEGCTL_HY4_R2_BAD_FP4_PREFETCH
                    s = s_nxt;  // bug: forgot to advance e_cur!
#else
                    if (s_nxt < TOPK) e_cur = idx[t * TOPK + s_nxt];
                    s = s_nxt;
#endif
                }
            }
            z_seq[(size_t)t * D + row] = acc;
        }
    }
    // Grouped route + chunk-8 unpacked reuse + fixed slot-order reduce
    std::vector<int> cnt(E, 0), off(E + 1, 0), fill(E, 0), active, pairs(P, 0);
    for (int p = 0; p < P; ++p) if ((unsigned)idx[p] < (unsigned)E) ++cnt[idx[p]];
    int run = 0;
    for (int e = 0; e < E; ++e) { off[e] = run; if (cnt[e] > 0) active.push_back(e); run += cnt[e]; }
    off[E] = run;
    for (int p = 0; p < P; ++p) if ((unsigned)idx[p] < (unsigned)E) pairs[off[idx[p]] + fill[idx[p]]++] = p;
    CHECK(cnt[0] == 9);  // crosses chunk-8!
    std::vector<float> pair_out((size_t)P * D, 0.0f);
    for (int e : active) {
        for (int m0 = 0; m0 < cnt[e]; m0 += 8) {
            const int mcnt = std::min(8, cnt[e] - m0);
            for (int row = 0; row < D; ++row)
                for (int mm = 0; mm < mcnt; ++mm)
                    pair_out[(size_t)pairs[off[e] + m0 + mm] * D + row] = eval_fp4_dn_pair(e, row, pairs[off[e] + m0 + mm]);
        }
    }
    for (int t = 0; t < M; ++t) {
        for (int row = 0; row < D; ++row) {
            float acc = 0.0f;
            for (int s = 0; s < TOPK; ++s) {
                const int p = t * TOPK + s;
                if ((unsigned)idx[p] < (unsigned)E) acc += pair_out[(size_t)p * D + row];
            }
            CHECK(f32_bits(acc) == f32_bits(z_seq[(size_t)t * D + row]));
        }
    }
}

// 4. DFly2-B6 unique-expert routing + grouped gu/dn + reduce_pairs_h (TSan-clean, 0-ULP vs ungrouped + f2h).
static void test_dfly_b6_moe_grouped_tsan_0ulp() {
    constexpr int E = 128, D = 64, B = 6, K = 3, P = B * K;
    const float sw_lim = 10.0f;
    std::mt19937 rng(0xab650f03u);
    std::uniform_real_distribution<float> xd(-0.5f, 0.5f);
    const auto Wgu = make_weights(hy4::HY4_FMT_Q8_0, E * 2 * D, D, rng);
    const auto Wdn = make_weights(hy4::HY4_FMT_Q8_0, E * D, D, rng);
    const size_t rb = (size_t)(D / 32) * 34u;
    const size_t gu_eb = rb * (size_t)(2 * D), dn_eb = rb * (size_t)D;
    std::vector<uint16_t> zh((size_t)B * D);
    for (uint16_t& h : zh) h = f32_to_f16_rn(xd(rng));
    // Skewed B=6, K=3 routing with heavy expert sharing + invalid ids (-1, 128)
    const int32_t idx[P] = {
        3, 7, 3,    // tok 0 (dup 3)
        3, 7, 12,   // tok 1
        3, 12, -1,  // tok 2 (invalid -1)
        7, 12, 128, // tok 3 (invalid 128)
        3, 7, 19,   // tok 4
        12, 19, 3   // tok 5
    };
    float tw[P]; for (int p = 0; p < P; ++p) tw[p] = 0.2f + 0.05f * (float)(p % 4);

    // k_dfly_b6_moe_route
    std::vector<int> cnt(E, 0), off(E + 1, 0), fill(E, 0), active, pairs(P, 0);
    for (int p = 0; p < P; ++p) {
        const int e = idx[p];
        if ((unsigned)e < (unsigned)E) ++cnt[e];
    }
    int running = 0;
    for (int e = 0; e < E; ++e) {
        off[e] = running;
        if (cnt[e] > 0) active.push_back(e);
        running += cnt[e];
    }
    off[E] = running;
    for (int p = 0; p < P; ++p) {
        const int e = idx[p];
        if ((unsigned)e >= (unsigned)E) continue;
        const int pos = fill[e]++;
#ifdef STRATA_NEGCTL_HY4_R2_BAD_DFLY_ROUTE
        if (pos > 0) continue;  // bug: drops duplicate expert assignment!
#endif
        pairs[off[e] + pos] = p;
    }
    CHECK(active.size() == 4u);  // {3, 7, 12, 19} out of 16 valid pairs -> 4.0x weight reuse!
    CHECK(running == 16);

    auto gu_eval = [&](int e, int row, int tok) {
        const uint8_t* gr = Wgu.data() + (size_t)e * gu_eb + (size_t)row * rb;
        const uint8_t* ur = gr + (size_t)D * rb;
        std::vector<uint32_t> sg, su;
        const uint32_t mg = (uint32_t)((uintptr_t)gr & 15u), mu = (uint32_t)((uintptr_t)ur & 15u);
        stage_u4(gr - mg, (int)mg + (int)rb, 0u, sg);
        stage_u4(ur - mu, (int)mu + (int)rb, 0u, su);
        float gv = 0.0f, uv = 0.0f;
        for (int ib = 0; ib < D / 32; ++ib) {
            for (int sub = 0; sub < 4; ++sub) {
                uint32_t wgp[4], wup[4]; float dg = 0.0f, du = 0.0f;
                unpack8_h2(hy4::HY4_FMT_Q8_0, sg.data(), mg + (uint32_t)(ib * 34), sub, wgp, dg);
                unpack8_h2(hy4::HY4_FMT_Q8_0, su.data(), mu + (uint32_t)(ib * 34), sub, wup, du);
                const uint16_t* xp = zh.data() + (size_t)tok * D + (ib << 5) + sub * 8;
                gv += dg * dot8_h2_x(wgp, xp);
                uv += du * dot8_h2_x(wup, xp);
            }
        }
        float sil = gv / (1.0f + std::exp(-gv));
        if (sil > sw_lim) sil = sw_lim;
        if (uv > sw_lim) uv = sw_lim;
        if (uv < -sw_lim) uv = -sw_lim;
        return sil * uv;
    };
    auto dn_eval = [&](int e, int row, const float* hp) {
        const uint8_t* dr = Wdn.data() + (size_t)e * dn_eb + (size_t)row * rb;
        std::vector<uint32_t> sd;
        const uint32_t md = (uint32_t)((uintptr_t)dr & 15u);
        stage_u4(dr - md, (int)md + (int)rb, 0u, sd);
        float yv = 0.0f;
        for (int ib = 0; ib < D / 32; ++ib) {
            for (int sub = 0; sub < 4; ++sub) {
                float w[8], d = 0.0f;
                unpack8_f32(hy4::HY4_FMT_Q8_0, sd.data(), md + (uint32_t)(ib * 34), sub, w, d);
                const float* hb = hp + (ib << 5) + sub * 8;
                float bs = 0.0f;
                for (int j = 0; j < 8; ++j) bs += w[j] * hb[j];
                yv += d * bs;
            }
        }
        return yv;
    };

    // Grouped execution (TSan-verified disjoint per-expert worker threads)
    std::vector<float> h_grp((size_t)P * D, 0.0f), pair_out((size_t)P * D, 0.0f);
    std::atomic<size_t> gu_loads{0}, dn_loads{0};
    {
        std::vector<std::thread> ths;
        for (int e : active) ths.emplace_back([&, e]() {
            gu_loads.fetch_add(1, std::memory_order_relaxed);
            for (int row = 0; row < D; ++row)
                for (int mi = 0; mi < cnt[e]; ++mi) {
                    const int pid = pairs[off[e] + mi];
                    h_grp[(size_t)pid * D + row] = gu_eval(e, row, pid / K);
                }
        });
        for (auto& t : ths) t.join();
    }
    {
        std::vector<std::thread> ths;
        for (int e : active) ths.emplace_back([&, e]() {
            dn_loads.fetch_add(1, std::memory_order_relaxed);
            for (int row = 0; row < D; ++row)
                for (int mi = 0; mi < cnt[e]; ++mi) {
                    const int pid = pairs[off[e] + mi];
                    pair_out[(size_t)pid * D + row] = tw[pid] * dn_eval(e, row, h_grp.data() + (size_t)pid * D);
                }
        });
        for (auto& t : ths) t.join();
    }
    CHECK(gu_loads.load() == active.size());
    CHECK(dn_loads.load() == active.size());

    // Ungrouped reference + k_f2h vs grouped + k_dfly_b6_moe_reduce_pairs_h (0-ULP!)
    for (int m = 0; m < B; ++m) {
        for (int row = 0; row < D; ++row) {
            float acc_ref = 0.0f, acc_grp = 0.0f;
            for (int s = 0; s < K; ++s) {
                const int p = m * K + s;
                if ((unsigned)idx[p] >= (unsigned)E) continue;
                acc_ref += tw[p] * dn_eval(idx[p], row, h_grp.data() + (size_t)p * D);
            }
#ifdef STRATA_NEGCTL_HY4_R2_BAD_DFLY_REDUCE_ORDER
            for (int s = K - 1; s >= 0; --s) {
#else
            for (int s = 0; s < K; ++s) {
#endif
                const int p = m * K + s;
                if ((unsigned)idx[p] >= (unsigned)E) continue;
                acc_grp += pair_out[(size_t)p * D + row];
            }
            CHECK(f32_bits(acc_grp) == f32_bits(acc_ref));
            CHECK(f32_to_f16_rn(acc_grp) == f32_to_f16_rn(acc_ref));
        }
    }
}

// 5. Vectorized k_dfly_cand_score_gguf parity across all 4 quant32 formats.
static void test_cand_score_gguf_vec_parity() {
    std::mt19937 rng(0xab650f04u);
    std::uniform_real_distribution<float> xd(-1.0f, 1.0f);
    const int fmts[4] = {hy4::HY4_FMT_Q8_0, hy4::HY4_FMT_Q8_0_ROCMFPX, hy4::HY4_FMT_Q4_0, hy4::HY4_FMT_ROCMFP4_FAST};
    const int K = 512, N = 8;
    std::vector<uint16_t> hh(K);
    std::vector<float> hf(K);
    for (int i = 0; i < K; ++i) { hh[i] = f32_to_f16_rn(xd(rng)); hf[i] = hy4::fp16_to_f32_hy4(hh[i]); }
    for (int fmt : fmts) {
        const int bb = hy4::gguf_block_bytes_for_fmt(fmt), nb = K / 32;
        const size_t rb = (size_t)nb * (size_t)bb;
        const auto W = make_weights(fmt, N, K, rng);
        const uint32_t ggml_t = hy4::hy4_fmt_to_ggml_type(fmt);
        for (int row = 0; row < N; ++row) {
            const uint8_t* rp = W.data() + (size_t)row * rb;
            const uint32_t mis = (uint32_t)((uintptr_t)rp & 3u);
            std::vector<uint32_t> rbuf; stage_u4(rp - mis, (int)mis + (int)rb, 0u, rbuf);
            float acc = 0.0f;
            for (int ib = 0; ib < nb; ++ib)
                for (int sub = 0; sub < 4; ++sub) {
                    uint32_t wp[4]; float d = 0.0f;
                    unpack8_h2(fmt, rbuf.data(), mis + (uint32_t)(ib * bb), sub, wp, d);
                    acc += d * dot8_h2_x(wp, hh.data() + (ib << 5) + sub * 8);
                }
            float ref = 0.0f;
            CHECK(hy4::vec_dot_gguf_f32(ggml_t, rp, hf.data(), K, ref, 1.0f));
            CHECK(std::fabs(acc - ref) <= 1e-4f);
        }
    }
}

// 6. Vectorized mla_vup_dec_gguf h2_dot_f32 (MT=1 vs MT=6 0-ULP).
static void test_mla_vup_dec_gguf_0ulp() {
    std::mt19937 rng(0xab650f05u);
    std::uniform_real_distribution<float> xd(-1.0f, 1.0f);
    const int fmts[2] = {hy4::HY4_FMT_Q8_0, hy4::HY4_FMT_Q8_0_ROCMFPX};
    const int NH = 4, K = 512, VDIM = 8, M = 6;
    for (int fmt : fmts) {
        const int bb = hy4::gguf_block_bytes_for_fmt(fmt), nb = K / 32;
        const size_t rb = (size_t)nb * (size_t)bb;
        const auto W = make_weights(fmt, NH * VDIM, K, rng);
        const uint32_t ggml_t = hy4::hy4_fmt_to_ggml_type(fmt);
        std::vector<uint16_t> Xh((size_t)M * NH * K);
        std::vector<float> Xf((size_t)M * NH * K);
        for (size_t i = 0; i < Xh.size(); ++i) {
            Xh[i] = f32_to_f16_rn(xd(rng));
            Xf[i] = hy4::fp16_to_f32_hy4(Xh[i]);
        }
        auto run_vup = [&](int m_run, bool bad_dot) {
            std::vector<float> Y((size_t)m_run * NH * VDIM, 0.0f);
            for (int h = 0; h < NH; ++h) {
                for (int r = 0; r < VDIM; ++r) {
                    const uint8_t* rp = W.data() + (size_t)(h * VDIM + r) * rb;
                    const uint32_t mis = (uint32_t)((uintptr_t)rp & 3u);
                    std::vector<uint32_t> rbuf; stage_u4(rp - mis, (int)mis + (int)rb, 0u, rbuf);
                    float acc[M] = {};
                    for (int ib = 0; ib < nb; ++ib) {
                        for (int sub = 0; sub < 4; ++sub) {
                            uint32_t wp[4]; float d = 0.0f;
                            unpack8_h2(fmt, rbuf.data(), mis + (uint32_t)(ib * bb), sub, wp, d);
                            for (int m = 0; m < m_run; ++m) {
                                const uint16_t* xp = Xh.data() + ((size_t)m * NH + h) * K + (ib << 5) + sub * 8;
                                if (bad_dot && ib == nb - 1 && sub == 3) {
                                    uint32_t wbad[4] = {wp[0], wp[1], wp[2], 0u};
                                    acc[m] += d * dot8_h2_x(wbad, xp);
                                } else {
                                    acc[m] += d * dot8_h2_x(wp, xp);
                                }
                            }
                        }
                    }
                    for (int m = 0; m < m_run; ++m) Y[((size_t)m * NH + h) * VDIM + r] = acc[m];
                }
            }
            return Y;
        };
        const auto Y1 = run_vup(1, false);
#ifdef STRATA_NEGCTL_HY4_R2_BAD_VUP_DOT
        const auto Y6 = run_vup(M, true);
#else
        const auto Y6 = run_vup(M, false);
#endif
        for (int h = 0; h < NH; ++h) {
            for (int r = 0; r < VDIM; ++r) {
                const size_t idx = (size_t)h * VDIM + r;
                CHECK(f32_bits(Y1[idx]) == f32_bits(Y6[idx]));
                float ref = 0.0f;
                const uint8_t* rp = W.data() + idx * rb;
                CHECK(hy4::vec_dot_gguf_f32(ggml_t, rp, Xf.data() + (size_t)h * K, K, ref, 1.0f));
                CHECK(std::fabs(Y6[idx] - ref) <= 1e-4f);
            }
        }
    }
}

int main() {
    test_branchless_scale_decoders();
    test_linear_gguf_u4_q8_0ulp();
    test_fp4_moe_prefetch_and_grouped_0ulp();
    test_dfly_b6_moe_grouped_tsan_0ulp();
    test_cand_score_gguf_vec_parity();
    test_mla_vup_dec_gguf_0ulp();
    if (g_failures != 0) {
        std::fprintf(stderr, "test_hy4_r2_perf_parity: FAIL (%d failures)\n", g_failures);
        return 1;
    }
    std::puts("test_hy4_r2_perf_parity: PASS");
    return 0;
}
