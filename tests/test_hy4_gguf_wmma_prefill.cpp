// Host/math parity test + negative controls for unbiased-halo:ed97c7 (hy4-gguf-wmma-prefill).
// Validates the exact GGUF LDS FP16-dequant loaders (Q4_0=202, Q8_0=208, ROCMFP4_FAST=241,
// Q8_0_ROCMFPX=243) feeding the Wave32 16x16x16 WMMA prefill path, tiled accumulation against
// FP32 references for non-multiple M and K divisibility, tensor_scale handling, grouped MoE
// routing / WMMA tile buckets / deterministic slot-order reduce, and the chunk_cap = alloc_m / 2
// pair_out aliasing invariant (<= 2 chunks at M=8192, zero overflow into the y region).
//
// Negative controls (MUST fail RED with rc=1 when defined):
//   -DSTRATA_NEGCTL_HY4_WMMA_PREFILL_BAD_DEQUANT     (corrupts FP4/FP8 nibble offsets in the LDS loader)
//   -DSTRATA_NEGCTL_HY4_WMMA_PREFILL_BAD_TSCALE      (drops tensor_scale in the dense WMMA epilogue)
//   -DSTRATA_NEGCTL_HY4_WMMA_PREFILL_PAIR_OUT_OVERFLOW (uses chunk_cap = alloc_m, overflowing h2 into y)

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "hy4_gguf_quants.h"

static int g_failures = 0;
static void check_true(bool cond, const char* msg, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [line %d]: %s\n", line, msg);
        ++g_failures;
    }
}
#define CHECK(cond) check_true((cond), #cond, __LINE__)

// ---- exact IEEE-754 fp16 helpers mirroring hy4_gpu.h / skgemm.hip.h on gfx1151 ----
static uint16_t f32_to_f16_rn(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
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
        if (q == 0x400u) {
            q = 0;
            ++exp;
            if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
        }
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | q);
}

static uint32_t h2_splat_host(float f) {
    const uint16_t h = f32_to_f16_rn(f);
    return (uint32_t)h | ((uint32_t)h << 16);
}
static uint32_t h2_sub_host(uint32_t a, uint32_t b) {
    const float a0 = hy4::fp16_to_f32_hy4((uint16_t)(a & 0xFFFFu));
    const float a1 = hy4::fp16_to_f32_hy4((uint16_t)(a >> 16));
    const float b0 = hy4::fp16_to_f32_hy4((uint16_t)(b & 0xFFFFu));
    const float b1 = hy4::fp16_to_f32_hy4((uint16_t)(b >> 16));
    return (uint32_t)f32_to_f16_rn(a0 - b0) | ((uint32_t)f32_to_f16_rn(a1 - b1) << 16);
}
static uint32_t byte_funnel_host(uint32_t hi, uint32_t lo, uint32_t ofs) {
    const uint64_t v = ((uint64_t)hi << 32) | (uint64_t)lo;
    return (uint32_t)(v >> (ofs * 8u));
}
static uint32_t ld_u8_u32_host(const uint32_t* base, uint32_t off) {
    return (base[off >> 2] >> ((off & 3u) * 8u)) & 0xFFu;
}
static uint32_t ld_u32_u32_host(const uint32_t* base, uint32_t off) {
    const uint32_t wi = off >> 2;
    const uint32_t sh = off & 3u;
    const uint32_t lo = base[wi];
    if (sh == 0u) return lo;
    return byte_funnel_host(base[wi + 1], lo, sh);
}
static void ld_u64_u32_host(const uint32_t* base, uint32_t off, uint32_t& out0, uint32_t& out1) {
    const uint32_t wi = off >> 2;
    const uint32_t sh = off & 3u;
    const uint32_t w0 = base[wi];
    const uint32_t w1 = base[wi + 1];
    if (sh == 0u) { out0 = w0; out1 = w1; return; }
    const uint32_t w2 = base[wi + 2];
    out0 = byte_funnel_host(w1, w0, sh);
    out1 = byte_funnel_host(w2, w1, sh);
}
static uint32_t rocmfp4_nib_biased16_host(uint32_t q) {
    const uint32_t nib = q & 0x0Fu;
    const uint32_t mag3 = nib & 0x07u;
    const uint32_t mag = mag3 <= 4u ? mag3 : (2u * mag3 - 4u);
    return (nib & 0x08u) ? (16u - mag) : (16u + mag);
}

// Mirrors skgemm.hip.h skd::gguf_unpack_8_h2 for the 4 GGUF prefill formats.
static void unpack_8_h2_gguf(int fmt, const uint32_t* wbuf, uint32_t blk_off, int sub, uint32_t (&wp)[4], float& d) {
    if (fmt == hy4::HY4_FMT_Q8_0_ROCMFPX) {
        d = hy4::ue4m3_to_f32_rocmfpx((uint8_t)ld_u8_u32_host(wbuf, blk_off + 32u));
        uint32_t u0, u1;
#ifdef STRATA_NEGCTL_HY4_WMMA_PREFILL_BAD_DEQUANT
        ld_u64_u32_host(wbuf, blk_off + (uint32_t)(sub * 8) + 1u, u0, u1);
#else
        ld_u64_u32_host(wbuf, blk_off + (uint32_t)(sub * 8), u0, u1);
#endif
        const uint32_t x0 = u0 ^ 0x80808080u;
        const uint32_t x1 = u1 ^ 0x80808080u;
        const uint32_t mag = h2_splat_host(1152.0f);
        wp[0] = h2_sub_host(0x64006400u | (x0 & 0xFFu) | ((x0 & 0xFF00u) << 8), mag);
        wp[1] = h2_sub_host(0x64006400u | ((x0 >> 16) & 0xFFu) | ((x0 >> 8) & 0xFF0000u), mag);
        wp[2] = h2_sub_host(0x64006400u | (x1 & 0xFFu) | ((x1 & 0xFF00u) << 8), mag);
        wp[3] = h2_sub_host(0x64006400u | ((x1 >> 16) & 0xFFu) | ((x1 >> 8) & 0xFF0000u), mag);
    } else if (fmt == hy4::HY4_FMT_Q8_0) {
        d = hy4::fp16_to_f32_hy4((uint16_t)(ld_u32_u32_host(wbuf, blk_off) & 0xFFFFu));
        uint32_t u0, u1;
        ld_u64_u32_host(wbuf, blk_off + 2u + (uint32_t)(sub * 8), u0, u1);
        const uint32_t x0 = u0 ^ 0x80808080u;
        const uint32_t x1 = u1 ^ 0x80808080u;
        const uint32_t mag = h2_splat_host(1152.0f);
        wp[0] = h2_sub_host(0x64006400u | (x0 & 0xFFu) | ((x0 & 0xFF00u) << 8), mag);
        wp[1] = h2_sub_host(0x64006400u | ((x0 >> 16) & 0xFFu) | ((x0 >> 8) & 0xFF0000u), mag);
        wp[2] = h2_sub_host(0x64006400u | (x1 & 0xFFu) | ((x1 & 0xFF00u) << 8), mag);
        wp[3] = h2_sub_host(0x64006400u | ((x1 >> 16) & 0xFFu) | ((x1 >> 8) & 0xFF0000u), mag);
    } else if (fmt == hy4::HY4_FMT_Q4_0) {
        d = hy4::fp16_to_f32_hy4((uint16_t)(ld_u32_u32_host(wbuf, blk_off) & 0xFFFFu));
        uint32_t u0, u1;
        ld_u64_u32_host(wbuf, blk_off + 2u + (uint32_t)((sub & 1) * 8), u0, u1);
        if (sub >= 2) { u0 >>= 4; u1 >>= 4; }
        const uint32_t mag = h2_splat_host(1032.0f);
        wp[0] = h2_sub_host(0x64006400u | (u0 & 0x0Fu) | ((u0 & 0x0F00u) << 8), mag);
        wp[1] = h2_sub_host(0x64006400u | ((u0 >> 16) & 0x0Fu) | ((u0 >> 8) & 0x0F0000u), mag);
        wp[2] = h2_sub_host(0x64006400u | (u1 & 0x0Fu) | ((u1 & 0x0F00u) << 8), mag);
        wp[3] = h2_sub_host(0x64006400u | ((u1 >> 16) & 0x0Fu) | ((u1 >> 8) & 0x0F0000u), mag);
    } else if (fmt == hy4::HY4_FMT_ROCMFP4_FAST) {
        d = hy4::ue4m3_to_f32_rocmfpx((uint8_t)ld_u8_u32_host(wbuf, blk_off + 16u));
        uint32_t u0, u1;
#ifdef STRATA_NEGCTL_HY4_WMMA_PREFILL_BAD_DEQUANT
        ld_u64_u32_host(wbuf, blk_off + (uint32_t)((sub & 1) * 4), u0, u1);
#else
        ld_u64_u32_host(wbuf, blk_off + (uint32_t)((sub & 1) * 8), u0, u1);
#endif
        if (sub >= 2) { u0 >>= 4; u1 >>= 4; }
        const uint32_t mag = h2_splat_host(1040.0f);
        wp[0] = h2_sub_host(0x64006400u | rocmfp4_nib_biased16_host(u0) | (rocmfp4_nib_biased16_host(u0 >> 8) << 16), mag);
        wp[1] = h2_sub_host(0x64006400u | rocmfp4_nib_biased16_host(u0 >> 16) | (rocmfp4_nib_biased16_host(u0 >> 24) << 16), mag);
        wp[2] = h2_sub_host(0x64006400u | rocmfp4_nib_biased16_host(u1) | (rocmfp4_nib_biased16_host(u1 >> 8) << 16), mag);
        wp[3] = h2_sub_host(0x64006400u | rocmfp4_nib_biased16_host(u1 >> 16) | (rocmfp4_nib_biased16_host(u1 >> 24) << 16), mag);
    } else {
        d = 0.0f;
        wp[0] = wp[1] = wp[2] = wp[3] = 0u;
    }
}

// Mirrors skwmma.hip.h gguf_stage_block_sh + gguf_dequant_block_h (LDS staging in aligned words + fp16 scale folding).
static constexpr int STAGE_WORDS = 10;
static void stage_block_host(const uint8_t* p, int bb, uint32_t (&raw)[STAGE_WORDS], uint32_t& mis) {
    mis = (uint32_t)((uintptr_t)p & 3u);
    const int nw = (int)((mis + (uint32_t)bb + 3u) >> 2);
    for (int i = 0; i < STAGE_WORDS; ++i) raw[i] = 0u;
    for (int i = 0; i < nw; ++i) raw[i] = hy4::hy4_ld_u32_le(p - mis + (size_t)i * 4);
}

static void dequant_block_h_host(int fmt, const uint8_t* blk, bool safe_last, const uint32_t (&raw)[STAGE_WORDS],
                                 uint32_t mis, uint16_t (&out)[32]) {
    if (safe_last) {
        float wf[32];
        hy4::gguf_dequant_block32(fmt, blk, wf);
        for (int j = 0; j < 32; ++j) out[j] = f32_to_f16_rn(wf[j]);
        return;
    }
    for (int sub = 0; sub < 4; ++sub) {
        uint32_t wp[4];
        float d = 0.0f;
        unpack_8_h2_gguf(fmt, raw, mis, sub, wp, d);
        for (int i = 0; i < 4; ++i) {
            const float a = hy4::fp16_to_f32_hy4((uint16_t)(wp[i] & 0xFFFFu)) * d;
            const float b = hy4::fp16_to_f32_hy4((uint16_t)(wp[i] >> 16)) * d;
            out[sub * 8 + 2 * i] = f32_to_f16_rn(a);
            out[sub * 8 + 2 * i + 1] = f32_to_f16_rn(b);
        }
    }
}

// Pre-dequantize a [N, K] weight matrix to fp16 exactly as the WMMA LDS loader does.
static std::vector<uint16_t> dequant_matrix_wmma_host(int fmt, int N, int K, const std::vector<uint8_t>& W) {
    const int bb = hy4::gguf_block_bytes_for_fmt(fmt);
    const int nb = K / 32;
    std::vector<uint16_t> W16((size_t)N * K);
    for (int row = 0; row < N; ++row) {
        for (int ib = 0; ib < nb; ++ib) {
            const uint8_t* blk = W.data() + ((size_t)row * (size_t)nb + (size_t)ib) * (size_t)bb;
            const bool safe_last = (row == N - 1 && ib == nb - 1);
            uint32_t raw[STAGE_WORDS];
            uint32_t mis = 0u;
            if (!safe_last) stage_block_host(blk, bb, raw, mis);
            uint16_t h[32];
            dequant_block_h_host(fmt, blk, safe_last, raw, mis, h);
            std::memcpy(&W16[(size_t)row * K + (size_t)ib * 32], h, 32 * sizeof(uint16_t));
        }
    }
    return W16;
}

static std::vector<uint8_t> make_random_weights(int fmt, int N, int K, std::mt19937& rng) {
    const int bb = hy4::gguf_block_bytes_for_fmt(fmt);
    const int be = hy4::gguf_block_elems_for_fmt(fmt);
    const size_t nblk = (size_t)N * (size_t)(K / be);
    std::vector<uint8_t> buf(nblk * (size_t)bb);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_int_distribution<int> ue_dist(0x01, 0x30);
    std::uniform_real_distribution<float> scale_dist(0.002f, 0.02f);
    for (size_t i = 0; i < nblk; ++i) {
        uint8_t* p = buf.data() + i * (size_t)bb;
        if (fmt == hy4::HY4_FMT_Q8_0_ROCMFPX) {
            for (int j = 0; j < 32; ++j) p[j] = (uint8_t)byte_dist(rng);
            p[32] = (uint8_t)ue_dist(rng);
        } else if (fmt == hy4::HY4_FMT_Q8_0) {
            const uint16_t d = f32_to_f16_rn(scale_dist(rng));
            p[0] = (uint8_t)(d & 0xFFu); p[1] = (uint8_t)(d >> 8);
            for (int j = 0; j < 32; ++j) p[2 + j] = (uint8_t)byte_dist(rng);
        } else if (fmt == hy4::HY4_FMT_Q4_0) {
            const uint16_t d = f32_to_f16_rn(scale_dist(rng));
            p[0] = (uint8_t)(d & 0xFFu); p[1] = (uint8_t)(d >> 8);
            for (int j = 0; j < 16; ++j) p[2 + j] = (uint8_t)byte_dist(rng);
        } else {
            for (int j = 0; j < 16; ++j) p[j] = (uint8_t)byte_dist(rng);
            p[16] = (uint8_t)ue_dist(rng);
        }
    }
    return buf;
}

// Dense GGUF WMMA kernel host simulation: covers all tile geometries (128x64 blocks, 8 waves 2x2,
// exact 16-k WMMA accumulation order) and fp32 epilogue tensor_scale.
static void dense_wmma_host(int fmt, int N, int K, int M, float tscale, const std::vector<uint8_t>& W,
                            const std::vector<uint16_t>& Xh, std::vector<float>& Y) {
    const std::vector<uint16_t> W16 = dequant_matrix_wmma_host(fmt, N, K, W);
    (void)tscale;
    Y.assign((size_t)M * N, 0.0f);
    const int gx = (N + 63) / 64;
    const int gy = (M + 127) / 128;
    for (int bx = 0; bx < gx; ++bx) {
        for (int by = 0; by < gy; ++by) {
            for (int wave = 0; wave < 8; ++wave) {
                const int wm = wave & 3, wn = wave >> 2;
                for (int lane = 0; lane < 32; ++lane) {
                    for (int r = 0; r < 8; ++r) {
                        const int am = 2 * r + (lane >> 4);  // gfx11 acc_m(r, lane)
                        const int an = lane & 15;            // gfx11 acc_n(r, lane)
                        for (int i = 0; i < 2; ++i) {
                            for (int j = 0; j < 2; ++j) {
                                const int n = bx * 64 + wn * 32 + j * 16 + an;
                                const int m = by * 128 + wm * 32 + i * 16 + am;
                                if (m >= M || n >= N) continue;
                                float acc = 0.0f;
                                for (int k0 = 0; k0 < K; k0 += 16) {
                                    for (int kk = 0; kk < 16; ++kk) {
                                        const float xv = hy4::fp16_to_f32_hy4(Xh[(size_t)m * K + k0 + kk]);
                                        const float wv = hy4::fp16_to_f32_hy4(W16[(size_t)n * K + k0 + kk]);
                                        acc += xv * wv;
                                    }
                                }
#ifdef STRATA_NEGCTL_HY4_WMMA_PREFILL_BAD_TSCALE
                                Y[(size_t)m * N + n] = acc;
#else
                                Y[(size_t)m * N + n] = acc * tscale;
#endif
                            }
                        }
                    }
                }
            }
        }
    }
}

static void test_dense_wmma_parity() {
    std::mt19937 rng(0xed97c701u);
    std::uniform_real_distribution<float> x_dist(-1.0f, 1.0f);
    const int fmts[4] = {hy4::HY4_FMT_Q4_0, hy4::HY4_FMT_Q8_0, hy4::HY4_FMT_ROCMFP4_FAST, hy4::HY4_FMT_Q8_0_ROCMFPX};
    const int Ms[4] = {17, 63, 129, 300};
    const int Ks[3] = {1536, 2048, 4096};
    const int N = 9;  // odd N plus clamped tail rows in the 64-row weight tiles
    const float tscale = 0.73f;

    float worst_norm = 0.0f;
    for (int fmt : fmts) {
        const uint32_t ggml_t = hy4::hy4_fmt_to_ggml_type(fmt);
        for (int K : Ks) {
            const auto W = make_random_weights(fmt, N, K, rng);
            const std::vector<float> Wf = [&]() {
                std::vector<float> wf((size_t)N * K);
                const int bb = hy4::gguf_block_bytes_for_fmt(fmt);
                for (int r = 0; r < N; ++r)
                    CHECK(hy4::dequant_row_gguf(ggml_t, W.data() + (size_t)r * (K / 32) * bb, wf.data() + (size_t)r * K, K, 1.0f));
                return wf;
            }();
            // Exact LDS fp16 dequant check against the scalar decoder (catches any loader corruption)
            const std::vector<uint16_t> W16 = dequant_matrix_wmma_host(fmt, N, K, W);
            for (size_t i = 0; i < Wf.size(); ++i) {
                if (W16[i] != f32_to_f16_rn(Wf[i])) {
                    std::fprintf(stderr, "FAIL: LDS fp16 dequant mismatch fmt=%d K=%d i=%zu got=%04x exp=%04x\n",
                                 fmt, K, i, (unsigned)W16[i], (unsigned)f32_to_f16_rn(Wf[i]));
                    ++g_failures;
                    break;
                }
            }
            for (int Mi = 0; Mi < 4; ++Mi) {
                const int M = (Ks[0] == K) ? Ms[Mi] : Ms[Mi % 2];
                if (Mi > 0 && Ks[0] != K) continue;  // K variants use M=17 only to keep runtime bounded
                std::vector<uint16_t> Xh((size_t)M * K);
                for (size_t i = 0; i < Xh.size(); ++i) Xh[i] = f32_to_f16_rn(x_dist(rng));
                std::vector<float> Y;
                dense_wmma_host(fmt, N, K, M, tscale, W, Xh, Y);
                float worst = 0.0f;
                for (int m = 0; m < M; ++m) {
                    for (int n = 0; n < N; ++n) {
                        float ref = 0.0f, l1 = 0.0f;
                        for (int k = 0; k < K; ++k) {
                            const float xv = hy4::fp16_to_f32_hy4(Xh[(size_t)m * K + k]);
                            const float p = xv * Wf[(size_t)n * K + k];
                            ref += p;
                            l1 += std::fabs(p);
                        }
                        ref *= tscale;
                        const float rel = std::fabs(Y[(size_t)m * N + n] - ref) / (l1 + 1e-6f);
                        if (rel > worst) worst = rel;
                    }
                }
                if (worst > worst_norm) worst_norm = worst;
                CHECK(worst <= 2.0e-3f);
            }
        }
    }
    std::printf("dense GGUF WMMA parity (4 fmts, M=17/63/129/300, K=1536/2048/4096): worst_norm_err=%.3e (limit 2.000e-3)\n", worst_norm);
}

// ---- Grouped MoE host simulation: route worklists + WMMA tile buckets + deterministic reduce ----
static constexpr int T_MOE_E = 8;
static constexpr int T_MOE_D = 256;
static constexpr int T_MOE_TOPK = 16;
static constexpr int T_MOE_M = 32;
static inline float host_mul_rn(float a, float b) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    return a * b;
}
static inline float host_add_rn(float a, float b) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    return a + b;
}
static inline int moe_max128_host(int P) {
    const int a = P >> 7;
    const int b = P / 65 < 512 ? P / 65 : 512;
    return a + b + 1;
}

static void test_moe_wmma_grouped() {
    std::mt19937 rng(0xed97c702u);
    std::uniform_real_distribution<float> x_dist(-0.7f, 0.7f);
    std::uniform_real_distribution<float> sc_dist(0.5f, 1.5f);
    const int fmt = hy4::HY4_FMT_ROCMFP4_FAST;
    const int D = T_MOE_D, E = T_MOE_E, TOPK = T_MOE_TOPK, M = T_MOE_M;
    const int P = M * TOPK;
    const int bb = hy4::gguf_block_bytes_for_fmt(fmt);
    const int nb = D / 32;
    const size_t rb = (size_t)nb * (size_t)bb;
    const auto Wg = make_random_weights(fmt, E * D, D, rng);
    const auto Wu = make_random_weights(fmt, E * D, D, rng);
    const auto Wd = make_random_weights(fmt, E * D, D, rng);
    std::vector<float> gs(E), us(E), ds(E);
    for (int e = 0; e < E; ++e) { gs[e] = sc_dist(rng); us[e] = sc_dist(rng); ds[e] = sc_dist(rng); }
    std::vector<uint16_t> zh((size_t)M * D);
    std::vector<float> zf((size_t)M * D);
    for (size_t i = 0; i < zh.size(); ++i) {
        zh[i] = f32_to_f16_rn(x_dist(rng));
        zf[i] = hy4::fp16_to_f32_hy4(zh[i]);
    }

    // Skewed counts spanning all WMMA buckets: 17..32 (wl32), 33..64 (wl64), >64 (wl128 multi-tile)
    const int target_cnt[T_MOE_E] = {17, 25, 31, 40, 60, 80, 110, 149};  // sum = 512 == P
    std::vector<int32_t> topk_idx(P, -1);
    std::vector<int> fill_cnt(E, 0);
    int pcur = 0;
    for (int e = 0; e < E; ++e) {
        int need = target_cnt[e];
        while (need > 0 && pcur < P) {
            const int tok = pcur / TOPK;
            // place one slot of this expert into token tok if free, else next free slot
            int slot = pcur % TOPK;
            while (slot < TOPK && topk_idx[(size_t)tok * TOPK + slot] >= 0) ++slot;
            if (slot >= TOPK) { ++pcur; continue; }
            topk_idx[(size_t)tok * TOPK + slot] = e;
            ++fill_cnt[e];
            --need;
            ++pcur;
        }
    }
    // fill remaining with round-robin valid experts
    for (int p = 0; p < P; ++p) {
        if (topk_idx[p] < 0) topk_idx[p] = p % E;
    }
    std::vector<float> topk_w(P);
    for (int p = 0; p < P; ++p) topk_w[p] = 0.25f + 0.03f * (float)(p % 5);

    // Host route (mirrors k_moe_gguf_route worklist construction)
    std::vector<int> cnt(512, 0), off(513, 0), pairs(P, 0);
    for (int p = 0; p < P; ++p) if ((unsigned)topk_idx[p] < 512u) ++cnt[topk_idx[p]];
    int run = 0;
    for (int e = 0; e < 512; ++e) { off[e] = run; run += cnt[e]; }
    off[512] = run;
    std::vector<int> fill(512, 0);
    for (int p = 0; p < P; ++p) {
        const int e = topk_idx[p];
        if ((unsigned)e >= 512u) continue;
        pairs[off[e] + fill[e]++] = p;
    }
    std::vector<int> wl16, wl32, wl64, wl128_e, wl128_ty;
    for (int e = 0; e < 512; ++e) {
        const int cv = cnt[e];
        if (cv <= 0) continue;
        if (cv <= 16) wl16.push_back(e);
        else if (cv <= 32) wl32.push_back(e);
        else if (cv <= 64) wl64.push_back(e);
        else {
            const int b128 = (cv + 127) >> 7;
            for (int ty = 0; ty < b128; ++ty) { wl128_e.push_back(e); wl128_ty.push_back(ty); }
        }
    }
    CHECK(wl16.empty());  // all test experts route to WMMA buckets
    CHECK(wl32.size() == 3u && wl64.size() == 2u && wl128_e.size() == 4u);  // ceil(80/128)=1 + ceil(110/128)=1 + ceil(149/128)=2
    // verify pair partition across buckets is complete
    size_t covered = 0;
    for (int e : wl32) covered += (size_t)cnt[e];
    for (int e : wl64) covered += (size_t)cnt[e];
    std::vector<int> seen(512, 0);
    for (int e : wl128_e) if (!seen[e]) { covered += (size_t)cnt[e]; seen[e] = 1; }
    CHECK(covered == (size_t)P);

    // Pre-dequantize expert matrices to fp16 with the exact WMMA LDS loader
    const auto Wg16 = dequant_matrix_wmma_host(fmt, E * D, D, Wg);
    const auto Wu16 = dequant_matrix_wmma_host(fmt, E * D, D, Wu);
    const auto Wd16 = dequant_matrix_wmma_host(fmt, E * D, D, Wd);

    std::vector<float> h_out((size_t)P * D, 0.0f);
    auto dot16 = [&](const uint16_t* wrow, const uint16_t* xrow) {
        float acc = 0.0f;
        for (int k0 = 0; k0 < D; k0 += 16) {
            for (int kk = 0; kk < 16; ++kk) {
                const float xv = hy4::fp16_to_f32_hy4(xrow[k0 + kk]);
                const float wv = hy4::fp16_to_f32_hy4(wrow[k0 + kk]);
                acc += xv * wv;
            }
        }
        return acc;
    };
    // Down WMMA reads fp32 h_out and converts to fp16 A fragments on the fly (ld_hv_f32 -> h2_pack).
    auto dot16_f32x = [&](const uint16_t* wrow, const float* xrow) {
        float acc = 0.0f;
        for (int k0 = 0; k0 < D; k0 += 16) {
            for (int kk = 0; kk < 16; ++kk) {
                const uint16_t xh = f32_to_f16_rn(xrow[k0 + kk]);
                const float xv = hy4::fp16_to_f32_hy4(xh);
                const float wv = hy4::fp16_to_f32_hy4(wrow[k0 + kk]);
                acc += xv * wv;
            }
        }
        return acc;
    };
    const float lim = 10.0f;
    // gate+up WMMA bucket simulation (tile geometry selects 32 / 64 / 128-token blocks)
    for (int e = 0; e < E; ++e) {
        const int n = cnt[e];
        if (n <= 0) continue;
        int BMT = 0;
        if (n <= 32) BMT = 32;
        else if (n <= 64) BMT = 64;
        else BMT = 128;
        int ty = 0;
        while (ty * BMT < n) {
            const int m0 = ty * BMT;
            const int m1 = (m0 + BMT) < n ? (m0 + BMT) : n;
            for (int ml = m0; ml < m1; ++ml) {
                const int pid = pairs[off[e] + ml];
                const int tok = pid / TOPK;
                const uint16_t* zt = zh.data() + (size_t)tok * D;
                for (int c = 0; c < D; ++c) {
                    const float g = dot16(Wg16.data() + ((size_t)e * D + (size_t)c) * D, zt) * gs[e];
                    const float u = dot16(Wu16.data() + ((size_t)e * D + (size_t)c) * D, zt) * us[e];
                    float sil = g / (1.0f + std::exp(-g));
                    if (sil > lim) sil = lim;
                    const float uc = u > lim ? lim : (u < -lim ? -lim : u);
                    h_out[(size_t)pid * D + c] = sil * uc;
                }
            }
            ++ty;
        }
    }
    // down WMMA bucket simulation (BN_W = 64, deterministic per-pair pair_out)
    std::vector<float> pair_out((size_t)P * D, 0.0f);
    for (int e = 0; e < E; ++e) {
        const int n = cnt[e];
        if (n <= 0) continue;
        int BMT = 0;
        if (n <= 32) BMT = 32;
        else if (n <= 64) BMT = 64;
        else BMT = 128;
        int ty = 0;
        while (ty * BMT < n) {
            const int m0 = ty * BMT;
            const int m1 = (m0 + BMT) < n ? (m0 + BMT) : n;
            for (int ml = m0; ml < m1; ++ml) {
                const int pid = pairs[off[e] + ml];
                for (int r = 0; r < D; ++r) {
                    const float yv = dot16_f32x(Wd16.data() + ((size_t)e * D + (size_t)r) * D, h_out.data() + (size_t)pid * D);
                    pair_out[(size_t)pid * D + r] = host_mul_rn(topk_w[pid], host_mul_rn(yv, ds[e]));
                }
            }
            ++ty;
        }
    }
    // Deterministic fixed slot-order reduce (mirrors k_moe_gguf_reduce_pairs) + repeat determinism
    std::vector<float> zout((size_t)M * D, 0.0f), zout2((size_t)M * D, 0.0f);
    for (int rep = 0; rep < 2; ++rep) {
        std::vector<float>& out = rep == 0 ? zout : zout2;
        for (int t = 0; t < M; ++t)
            for (int r = 0; r < D; ++r) {
                float acc = 0.0f;
                for (int s = 0; s < TOPK; ++s) {
                    const int p = t * TOPK + s;
                    const int e = topk_idx[p];
                    if ((unsigned)e >= (unsigned)512) continue;
                    acc = host_add_rn(acc, pair_out[(size_t)p * D + r]);
                }
                out[(size_t)t * D + r] = acc;
            }
    }
    CHECK(std::memcmp(zout.data(), zout2.data(), zout.size() * sizeof(float)) == 0);

    // Reference check via gguf_moe_eval_pair_ref (FP32 dequant)
    float worst_norm = 0.0f;
    const uint32_t ggml_t = hy4::hy4_fmt_to_ggml_type(fmt);
    for (int t = 0; t < M; ++t) {
        std::vector<float> ref(D, 0.0f);
        for (int s = 0; s < TOPK; ++s) {
            const int p = t * TOPK + s;
            const int e = topk_idx[p];
            if ((unsigned)e >= (unsigned)512) continue;
            CHECK(hy4::gguf_moe_eval_pair_ref(
                ggml_t, Wg.data(), gs.data(), ggml_t, Wu.data(), us.data(), ggml_t, Wd.data(), ds.data(),
                D, e, zf.data() + (size_t)t * D, topk_w[p], ref.data(), lim));
        }
        float l1 = 0.0f;
        for (int r = 0; r < D; ++r) l1 += std::fabs(ref[r]);
        for (int r = 0; r < D; ++r) {
            const float err = std::fabs(zout[(size_t)t * D + r] - ref[r]);
            const float rel = err / (l1 + 1e-6f);
            if (rel > worst_norm) worst_norm = rel;
        }
    }
    CHECK(worst_norm <= 2.0e-2f);
    (void)rb;
    std::printf("grouped MoE GGUF WMMA buckets + deterministic reduce: worst_norm_err=%.3e (limit 2.000e-2)\n", worst_norm);
}

// ---- chunk_cap = alloc_m / 2 pair_out aliasing invariant + R3 grid bounds ----
static void test_chunk_cap_and_grid_r3() {
    const size_t D = 1536;
    const auto align = [](size_t x) { return (x + 255) & ~(size_t)255; };
    const auto ws_bytes = [&](int M) {
        const size_t P = (size_t)M * 16;
        const size_t m128 = (size_t)moe_max128_host((int)P);
        return align(sizeof(int) * 3596) + align(P * 4) + align(m128 * 8) + align(P * D * 2) + align(P * D * 4);
    };
    const auto layout = [&](int alloc_m, size_t& off_h2, size_t& h2_bytes, size_t& off_y, size_t& total) {
        const size_t P = (size_t)alloc_m * 16;
        const size_t m128 = (size_t)moe_max128_host((int)P);
        const size_t a0 = align(sizeof(int) * 3596);
        const size_t a1 = align(P * 4);
        const size_t a2 = align(m128 * 8);
        const size_t h2b = align(P * D * 2);
        const size_t a4 = align(P * D * 4);
        off_h2 = a0 + a1 + a2;
        h2_bytes = h2b;
        off_y = off_h2 + h2b;
        total = off_y + a4;
    };

    for (int M : {8, 32, 1024, 4096, 8192}) {
        const int alloc_m = (M <= 8) ? 16 : (M == 32 ? 8192 : M);  // verify path uses moe_ws_dec(16); prefill uses Tc
        size_t off_h2 = 0, h2_bytes = 0, off_y = 0, total = 0;
        layout(alloc_m, off_h2, h2_bytes, off_y, total);
        CHECK(total == ws_bytes(alloc_m));
#ifdef STRATA_NEGCTL_HY4_WMMA_PREFILL_PAIR_OUT_OVERFLOW
        const int chunk_cap = alloc_m;  // bug: overflows pair_out out of h2 into the y region
#else
        const int chunk_cap = alloc_m / 2;  // normal: pair_out aliases h2 (float needs 2x half) with zero extra VRAM
#endif
        CHECK(chunk_cap >= 1);
        const int chunks = (M + chunk_cap - 1) / chunk_cap;
        if (M == 8192 && alloc_m == 8192) {
            CHECK(chunk_cap == 4096);
            CHECK(chunks == 2);  // down from 32 sub-chunks caused by the removed 256-token clamp
        }
        if (M <= 8) CHECK(chunks == 1);
        // Emulate pair_out writes into an actual workspace buffer and ensure the y sentinel is untouched.
        std::vector<uint8_t> workspace(total, 0);
        for (size_t i = 0; i < 256 && off_y + i < total; ++i) workspace[off_y + i] = 0xAB;
        for (int m0 = 0; m0 < M; m0 += chunk_cap) {
            const int cm = (M - m0) < chunk_cap ? (M - m0) : chunk_cap;
            const size_t cP = (size_t)cm * 16;
            const size_t need_bytes = cP * D * sizeof(float);
            CHECK(need_bytes <= h2_bytes);  // fails under overflow negctl (chunk_cap = alloc_m)
            CHECK(off_h2 + need_bytes <= off_y);
            if (need_bytes <= h2_bytes) {
                std::memset(workspace.data() + off_h2, 0x5A, need_bytes);
            }
        }
        for (size_t i = 0; i < 256 && off_y + i < total; ++i) CHECK(workspace[off_y + i] == 0xAB);
    }
    // R3 gridDim.y / gridDim.x bounds for Tc = 8192 chunk P = 65536
    const int cP = 4096 * 16;
    const int g32 = cP / 17 < 512 ? cP / 17 : 512;
    const int g64 = cP / 33 < 512 ? cP / 33 : 512;
    const int g128 = moe_max128_host(cP);
    CHECK(g32 > 0 && g32 <= 65535);
    CHECK(g64 > 0 && g64 <= 65535);
    CHECK(g128 > 0 && g128 <= 65535);
    CHECK(1536 / 64 <= 65535 && 1536 / 32 <= 65535);
    for (int eb : {1, 512, 65535}) {
        const int gy_gu[3] = {g32, g64, g128};
        for (int gy : gy_gu) {
            CHECK(eb <= 65535 && gy <= 65535);
        }
    }
}

int main() {
    test_dense_wmma_parity();
    test_moe_wmma_grouped();
    test_chunk_cap_and_grid_r3();
    if (g_failures != 0) {
        std::fprintf(stderr, "test_hy4_gguf_wmma_prefill: FAIL (%d failures)\n", g_failures);
        return 1;
    }
    std::puts("test_hy4_gguf_wmma_prefill: PASS");
    return 0;
}
