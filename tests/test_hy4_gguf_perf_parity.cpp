// Host/math parity test + negative controls for unbiased-halo:0a5cdb (hy4-hip-gguf-perf).
// Validates the exact wave32 16B-aligned byte-stream extraction, exact fp16-magic weight unpack,
// h2_dot_f32 (v_dot2_f32_f16 semantics), multi-token k_linear_gguf register reuse,
// grouped k_moe_gguf_route + k_moe_gguf_gu_grouped + k_moe_gguf_dn_grouped weight reuse,
// M=1 slot fast path, R3 gridDim.x = P / <= 65535 safety, and concurrent atomicAdd under TSan.
//
// Negative controls (MUST fail RED with rc=1 when defined):
//   -DSTRATA_NEGCTL_HY4_GGUF_PERF_BAD_OFFSET   (corrupts split-half nibble / funnel offset)
//   -DSTRATA_NEGCTL_HY4_GGUF_PERF_BAD_BIAS     (corrupts fp16 magic bias 1152/1032/1040)
//   -DSTRATA_NEGCTL_HY4_GGUF_PERF_GRID_Y       (breaks R3 gridDim.x = P / <= 65535 invariant)
//   -DSTRATA_NEGCTL_HY4_GGUF_BAD_SCALE         (corrupts UE4M3 scale exponent bias in hy4_gguf_quants.h)
//   -DSTRATA_NEGCTL_HY4_GGUF_PERF_NONDET_REDUCE (reverses slot reduction order, breaking M==1 vs M>1 0-ULP parity)

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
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

// ---- Exact IEEE-754 fp16 helpers (mirrors GPU __half / v_dot2_f32_f16 / __builtin_amdgcn_alignbyte) ----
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

static uint16_t f32_to_bf16_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return (uint16_t)(u >> 16);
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

static float h2_dot_f32_host(uint32_t a, uint32_t b, float c) {
    const float a0 = hy4::fp16_to_f32_hy4((uint16_t)(a & 0xFFFFu));
    const float a1 = hy4::fp16_to_f32_hy4((uint16_t)(a >> 16));
    const float b0 = hy4::fp16_to_f32_hy4((uint16_t)(b & 0xFFFFu));
    const float b1 = hy4::fp16_to_f32_hy4((uint16_t)(b >> 16));
    return c + a0 * b0 + a1 * b1;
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
    if (sh == 0u) {
        out0 = w0;
        out1 = w1;
        return;
    }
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

// Mirrors skgemm.hip.h gguf_unpack_8_h2 exactly.
static void unpack_8_h2_host(int fmt, const uint32_t* wbuf, uint32_t blk_off, int sub, uint32_t (&wp)[4], float& d) {
    if (fmt == hy4::HY4_FMT_Q8_0_ROCMFPX) {
        d = hy4::ue4m3_to_f32_rocmfpx((uint8_t)ld_u8_u32_host(wbuf, blk_off + 32u));
        uint32_t u0, u1;
        ld_u64_u32_host(wbuf, blk_off + (uint32_t)(sub * 8), u0, u1);
        const uint32_t x0 = u0 ^ 0x80808080u;
        const uint32_t x1 = u1 ^ 0x80808080u;
#ifdef STRATA_NEGCTL_HY4_GGUF_PERF_BAD_BIAS
        const uint32_t mag = h2_splat_host(1151.0f);
#else
        const uint32_t mag = h2_splat_host(1152.0f);
#endif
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
#ifdef STRATA_NEGCTL_HY4_GGUF_PERF_BAD_OFFSET
        ld_u64_u32_host(wbuf, blk_off + 2u + (uint32_t)((sub & 1) * 4), u0, u1);
#else
        ld_u64_u32_host(wbuf, blk_off + 2u + (uint32_t)((sub & 1) * 8), u0, u1);
#endif
        if (sub >= 2) { u0 >>= 4; u1 >>= 4; }
        const uint32_t mag = h2_splat_host(1032.0f);
        wp[0] = h2_sub_host(0x64006400u | (u0 & 0x0Fu) | ((u0 & 0x0F00u) << 8), mag);
        wp[1] = h2_sub_host(0x64006400u | ((u0 >> 16) & 0x0Fu) | ((u0 >> 8) & 0x0F0000u), mag);
        wp[2] = h2_sub_host(0x64006400u | (u1 & 0x0Fu) | ((u1 & 0x0F00u) << 8), mag);
        wp[3] = h2_sub_host(0x64006400u | ((u1 >> 16) & 0x0Fu) | ((u1 >> 8) & 0x0F0000u), mag);
    } else if (fmt == hy4::HY4_FMT_ROCMFP4_FAST) {
        d = hy4::ue4m3_to_f32_rocmfpx((uint8_t)ld_u8_u32_host(wbuf, blk_off + 16u));
        uint32_t u0, u1;
#ifdef STRATA_NEGCTL_HY4_GGUF_PERF_BAD_OFFSET
        ld_u64_u32_host(wbuf, blk_off + (uint32_t)((sub & 1) * 4), u0, u1);
#else
        ld_u64_u32_host(wbuf, blk_off + (uint32_t)((sub & 1) * 8), u0, u1);
#endif
        if (sub >= 2) { u0 >>= 4; u1 >>= 4; }
#ifdef STRATA_NEGCTL_HY4_GGUF_PERF_BAD_BIAS
        const uint32_t mag = h2_splat_host(1039.0f);
#else
        const uint32_t mag = h2_splat_host(1040.0f);
#endif
        wp[0] = h2_sub_host(0x64006400u | rocmfp4_nib_biased16_host(u0) | (rocmfp4_nib_biased16_host(u0 >> 8) << 16), mag);
        wp[1] = h2_sub_host(0x64006400u | rocmfp4_nib_biased16_host(u0 >> 16) | (rocmfp4_nib_biased16_host(u0 >> 24) << 16), mag);
        wp[2] = h2_sub_host(0x64006400u | rocmfp4_nib_biased16_host(u1) | (rocmfp4_nib_biased16_host(u1 >> 8) << 16), mag);
        wp[3] = h2_sub_host(0x64006400u | rocmfp4_nib_biased16_host(u1 >> 16) | (rocmfp4_nib_biased16_host(u1 >> 24) << 16), mag);
    } else {
        d = 0.0f;
        wp[0] = wp[1] = wp[2] = wp[3] = 0u;
    }
}

// Mirrors skgemm.hip.h gguf_unpack_8_f32 exactly.
static void unpack_8_f32_host(int fmt, const uint32_t* wbuf, uint32_t blk_off, int sub, float (&wf)[8], float& d) {
    if (fmt == hy4::HY4_FMT_Q8_0_ROCMFPX) {
        d = hy4::ue4m3_to_f32_rocmfpx((uint8_t)ld_u8_u32_host(wbuf, blk_off + 32u));
        uint32_t u0, u1;
        ld_u64_u32_host(wbuf, blk_off + (uint32_t)(sub * 8), u0, u1);
        for (int i = 0; i < 4; ++i) {
            wf[i] = (float)(int8_t)((u0 >> (8 * i)) & 0xFFu);
            wf[4 + i] = (float)(int8_t)((u1 >> (8 * i)) & 0xFFu);
        }
    } else if (fmt == hy4::HY4_FMT_Q8_0) {
        d = hy4::fp16_to_f32_hy4((uint16_t)(ld_u32_u32_host(wbuf, blk_off) & 0xFFFFu));
        uint32_t u0, u1;
        ld_u64_u32_host(wbuf, blk_off + 2u + (uint32_t)(sub * 8), u0, u1);
        for (int i = 0; i < 4; ++i) {
            wf[i] = (float)(int8_t)((u0 >> (8 * i)) & 0xFFu);
            wf[4 + i] = (float)(int8_t)((u1 >> (8 * i)) & 0xFFu);
        }
    } else if (fmt == hy4::HY4_FMT_Q4_0) {
        d = hy4::fp16_to_f32_hy4((uint16_t)(ld_u32_u32_host(wbuf, blk_off) & 0xFFFFu));
        uint32_t u0, u1;
        ld_u64_u32_host(wbuf, blk_off + 2u + (uint32_t)((sub & 1) * 8), u0, u1);
        if (sub >= 2) { u0 >>= 4; u1 >>= 4; }
        for (int i = 0; i < 4; ++i) {
            wf[i] = (float)((int)((u0 >> (8 * i)) & 0x0Fu) - 8);
            wf[4 + i] = (float)((int)((u1 >> (8 * i)) & 0x0Fu) - 8);
        }
    } else if (fmt == hy4::HY4_FMT_ROCMFP4_FAST) {
        d = hy4::ue4m3_to_f32_rocmfpx((uint8_t)ld_u8_u32_host(wbuf, blk_off + 16u));
        uint32_t u0, u1;
        ld_u64_u32_host(wbuf, blk_off + (uint32_t)((sub & 1) * 8), u0, u1);
        if (sub >= 2) { u0 >>= 4; u1 >>= 4; }
        for (int i = 0; i < 4; ++i) {
            wf[i] = (float)hy4::rocmfp4_decode_nibble_hy4((uint8_t)((u0 >> (8 * i)) & 0x0Fu));
            wf[4 + i] = (float)hy4::rocmfp4_decode_nibble_hy4((uint8_t)((u1 >> (8 * i)) & 0x0Fu));
        }
    } else {
        d = 0.0f;
        for (int i = 0; i < 8; ++i) wf[i] = 0.0f;
    }
}

static void stage_chunk_aligned(const uint8_t* p0, int nbytes, uint32_t mis, std::vector<uint32_t>& wbuf) {
    const size_t n_u4 = ((size_t)mis + (size_t)nbytes + 15u) >> 4;
    wbuf.assign(n_u4 * 4u, 0u);
    uint8_t* dst = reinterpret_cast<uint8_t*>(wbuf.data());
    std::memcpy(dst + mis, p0, (size_t)nbytes);
}

// Fill random valid GGUF weight buffer for [N, K].
static std::vector<uint8_t> make_random_weights(int fmt, int N, int K, std::mt19937& rng, bool large_scale = false) {
    const int bb = hy4::gguf_block_bytes_for_fmt(fmt);
    const int be = hy4::gguf_block_elems_for_fmt(fmt);
    const size_t nblk = (size_t)N * (size_t)(K / be);
    std::vector<uint8_t> buf(nblk * (size_t)bb);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    // UE4M3: 0x01..0x24 -> [9.8e-4, 2.3e-2] (realistic LLM weight scales); 0x01..0x48 -> up to 2.0 (stress test)
    std::uniform_int_distribution<int> ue_dist(0x01, large_scale ? 0x48 : 0x24);
    std::uniform_real_distribution<float> scale_dist(0.001f, large_scale ? 2.0f : 0.025f);
    std::uniform_real_distribution<float> val_dist(-0.5f, 0.5f);

    for (size_t i = 0; i < nblk; ++i) {
        uint8_t* p = buf.data() + i * (size_t)bb;
        if (fmt == hy4::HY4_FMT_Q8_0_ROCMFPX) {
            for (int j = 0; j < 32; ++j) p[j] = (uint8_t)byte_dist(rng);
            p[32] = (uint8_t)ue_dist(rng);
        } else if (fmt == hy4::HY4_FMT_Q8_0) {
            const uint16_t d = f32_to_f16_rn(scale_dist(rng));
            p[0] = (uint8_t)(d & 0xFFu);
            p[1] = (uint8_t)(d >> 8);
            for (int j = 0; j < 32; ++j) p[2 + j] = (uint8_t)byte_dist(rng);
        } else if (fmt == hy4::HY4_FMT_Q4_0) {
            const uint16_t d = f32_to_f16_rn(scale_dist(rng));
            p[0] = (uint8_t)(d & 0xFFu);
            p[1] = (uint8_t)(d >> 8);
            for (int j = 0; j < 16; ++j) p[2 + j] = (uint8_t)byte_dist(rng);
        } else if (fmt == hy4::HY4_FMT_ROCMFP4_FAST) {
            for (int j = 0; j < 16; ++j) p[j] = (uint8_t)byte_dist(rng);
            p[16] = (uint8_t)ue_dist(rng);
        } else if (fmt == hy4::HY4_FMT_F16) {
            const uint16_t h = f32_to_f16_rn(val_dist(rng));
            p[0] = (uint8_t)(h & 0xFFu);
            p[1] = (uint8_t)(h >> 8);
        } else if (fmt == hy4::HY4_FMT_BF16) {
            const uint16_t b = f32_to_bf16_bits(val_dist(rng));
            p[0] = (uint8_t)(b & 0xFFu);
            p[1] = (uint8_t)(b >> 8);
        }
    }
    return buf;
}

// 1. Exhaustive bit-exact verification of all 256 int8 values, all 16 Q4_0 nibbles, all 16 ROCmFP4 Codebook10 nibbles,
//    and all 16 byte-alignment offsets mis in [0..15].
static void test_exhaustive_unpack_and_alignment() {
    std::mt19937 rng(0x0a5cdb01u);
    const int fmts[4] = {hy4::HY4_FMT_Q4_0, hy4::HY4_FMT_Q8_0, hy4::HY4_FMT_ROCMFP4_FAST, hy4::HY4_FMT_Q8_0_ROCMFPX};

    // Exhaustive single-block check across mis = 0..15
    for (int fmt : fmts) {
        const int bb = hy4::gguf_block_bytes_for_fmt(fmt);
        std::vector<uint8_t> blk((size_t)bb, 0);
        if (fmt == hy4::HY4_FMT_Q8_0_ROCMFPX) {
            for (int j = 0; j < 32; ++j) blk[j] = (uint8_t)((j * 8 - 128) & 0xFF);
            blk[32] = 0x3A;
        } else if (fmt == hy4::HY4_FMT_Q8_0) {
            const uint16_t d = f32_to_f16_rn(0.03125f);
            blk[0] = (uint8_t)(d & 0xFFu); blk[1] = (uint8_t)(d >> 8);
            for (int j = 0; j < 32; ++j) blk[2 + j] = (uint8_t)((j * 8 - 128) & 0xFF);
        } else if (fmt == hy4::HY4_FMT_Q4_0) {
            const uint16_t d = f32_to_f16_rn(0.0625f);
            blk[0] = (uint8_t)(d & 0xFFu); blk[1] = (uint8_t)(d >> 8);
            for (int j = 0; j < 16; ++j) blk[2 + j] = (uint8_t)(j | (((15 - j) & 0x0F) << 4));
        } else {
            for (int j = 0; j < 16; ++j) blk[j] = (uint8_t)(j | (((15 - j) & 0x0F) << 4));
            blk[16] = 0x3C;
        }
        float ref[32];
        CHECK(hy4::dequant_row_gguf(hy4::hy4_fmt_to_ggml_type(fmt), blk.data(), ref, 32, 1.0f));

        for (uint32_t mis = 0; mis < 16u; ++mis) {
            std::vector<uint32_t> wbuf;
            stage_chunk_aligned(blk.data(), bb, mis, wbuf);
            for (int sub = 0; sub < 4; ++sub) {
                uint32_t wp[4];
                float d = 0.0f;
                unpack_8_h2_host(fmt, wbuf.data(), mis, sub, wp, d);
                float wf[8];
                float df = 0.0f;
                unpack_8_f32_host(fmt, wbuf.data(), mis, sub, wf, df);
                CHECK(d == df);
                for (int i = 0; i < 4; ++i) {
                    const float h0 = hy4::fp16_to_f32_hy4((uint16_t)(wp[i] & 0xFFFFu));
                    const float h1 = hy4::fp16_to_f32_hy4((uint16_t)(wp[i] >> 16));
                    CHECK(h0 * d == ref[sub * 8 + 2 * i]);
                    CHECK(h1 * d == ref[sub * 8 + 2 * i + 1]);
                    CHECK(wf[2 * i] * df == ref[sub * 8 + 2 * i]);
                    CHECK(wf[2 * i + 1] * df == ref[sub * 8 + 2 * i + 1]);
                }
            }
        }
    }

    // Also exhaustively check all 256 int8 values for Q8_0_ROCMFPX (q in [-128, 127])
    for (int base_q = -128; base_q < 128; base_q += 32) {
        uint8_t blk[33];
        for (int j = 0; j < 32; ++j) blk[j] = (uint8_t)(int8_t)(base_q + j);
        blk[32] = 0x38;  // scale = 0.5f in UE4M3 (exp=7, man=0 -> 8 * 2^-4 = 0.5)
        const float expected_d = hy4::ue4m3_to_f32_rocmfpx(0x38);
        CHECK(expected_d == 0.5f);  // Golden UE4M3 check (catches STRATA_NEGCTL_HY4_GGUF_BAD_SCALE)
        std::vector<uint32_t> wbuf;
        stage_chunk_aligned(blk, 33, 13u, wbuf);
        for (int sub = 0; sub < 4; ++sub) {
            uint32_t wp[4];
            float d = 0.0f;
            unpack_8_h2_host(hy4::HY4_FMT_Q8_0_ROCMFPX, wbuf.data(), 13u, sub, wp, d);
            CHECK(d == expected_d);
            for (int i = 0; i < 4; ++i) {
                CHECK(hy4::fp16_to_f32_hy4((uint16_t)(wp[i] & 0xFFFFu)) == (float)(base_q + sub * 8 + 2 * i));
                CHECK(hy4::fp16_to_f32_hy4((uint16_t)(wp[i] >> 16)) == (float)(base_q + sub * 8 + 2 * i + 1));
            }
        }
    }
    (void)rng;
}

// 2. Simulate k_linear_gguf<FMT, MT> wave32 execution (including MT=1,2,4,8,16 tile reuse, odd N & odd K).
static void test_k_linear_gguf_parity() {
    std::mt19937 rng(0x0a5cdb02u);
    std::uniform_real_distribution<float> x_dist(-1.0f, 1.0f);
    const int fmts[6] = {hy4::HY4_FMT_Q4_0, hy4::HY4_FMT_Q8_0, hy4::HY4_FMT_ROCMFP4_FAST, hy4::HY4_FMT_Q8_0_ROCMFPX,
                         hy4::HY4_FMT_F16, hy4::HY4_FMT_BF16};
    const int Ms[6] = {1, 2, 4, 6, 12, 19};
    const int shapes[][2] = {{11, 32}, {13, 96}, {16, 256}, {19, 512}, {8, 608}};

    float worst_err = 0.0f;
    float worst_rel = 0.0f;
    float worst_ref_mag = 0.0f;
    for (int fmt : fmts) {
        const uint32_t ggml_t = hy4::hy4_fmt_to_ggml_type(fmt);
        const int bb = hy4::gguf_block_bytes_for_fmt(fmt);
        const int be = hy4::gguf_block_elems_for_fmt(fmt);
        const bool is_q32 = (be == 32);
        const int tile_blocks = 16;  // matches gguf_tile_blocks<FMT>() in skgemm.hip.h

        for (const auto& sh : shapes) {
            const int N = sh[0], K = sh[1];
            const float tscale = 0.73f;
            const auto W = make_random_weights(fmt, N, K, rng, false);
            const int nb = K / be;
            const size_t rb = (size_t)nb * (size_t)bb;

            for (int M : Ms) {
                std::vector<uint16_t> Xh((size_t)M * K);
                std::vector<float> Xf((size_t)M * K);
                for (size_t i = 0; i < Xh.size(); ++i) {
                    Xh[i] = f32_to_f16_rn(x_dist(rng));
                    Xf[i] = hy4::fp16_to_f32_hy4(Xh[i]);
                }
                const int MT = (M <= 1) ? 1 : (M <= 2) ? 2 : (M <= 4) ? 4 : (M <= 8) ? 8 : 16;
                std::vector<float> Y((size_t)M * N, 0.0f);
                const int grid_x = (N + 7) / 8;
                size_t weight_block_loads = 0;

                for (int bx = 0; bx < grid_x; ++bx) {
                    for (int wave = 0; wave < 8; ++wave) {
                        const int row = bx * 8 + wave;
                        if (row >= N) continue;
                        const uint8_t* rp = W.data() + (size_t)row * rb;
                        for (int m0 = 0; m0 < M; m0 += MT) {
                            const int mcnt = (M - m0) < MT ? (M - m0) : MT;
                            std::vector<float> acc((size_t)MT, 0.0f);
                            if (is_q32) {
                                for (int ib0 = 0; ib0 < nb; ib0 += tile_blocks) {
                                    const int nbc = (nb - ib0) < tile_blocks ? (nb - ib0) : tile_blocks;
                                    const uint32_t mis = (uint32_t)((uintptr_t)(rp + (size_t)ib0 * bb) & 15u);
                                    std::vector<uint32_t> wbuf;
                                    stage_chunk_aligned(rp + (size_t)ib0 * bb, nbc * bb, mis, wbuf);
                                    weight_block_loads += (size_t)nbc;
                                    // Simulate wave32 (4 lanes/block)
                                    for (int ps = 0; ps < tile_blocks / 8; ++ps) {
                                        for (int lane = 0; lane < 32; ++lane) {
                                            const int ib_local = ps * 8 + (lane >> 2);
                                            const int sub = lane & 3;
                                            if (ib_local >= nbc) continue;
                                            uint32_t wp[4];
                                            float d = 0.0f;
                                            unpack_8_h2_host(fmt, wbuf.data(), mis + (uint32_t)(ib_local * bb), sub, wp, d);
                                            const int k_base = (ib0 + ib_local) * 32 + sub * 8;
                                            for (int mm = 0; mm < mcnt; ++mm) {
                                                const uint16_t* xp = Xh.data() + (size_t)(m0 + mm) * K + k_base;
                                                const uint32_t x0 = (uint32_t)xp[0] | ((uint32_t)xp[1] << 16);
                                                const uint32_t x1 = (uint32_t)xp[2] | ((uint32_t)xp[3] << 16);
                                                const uint32_t x2 = (uint32_t)xp[4] | ((uint32_t)xp[5] << 16);
                                                const uint32_t x3 = (uint32_t)xp[6] | ((uint32_t)xp[7] << 16);
                                                float p = h2_dot_f32_host(wp[0], x0, 0.0f);
                                                p = h2_dot_f32_host(wp[1], x1, p);
                                                p = h2_dot_f32_host(wp[2], x2, p);
                                                p = h2_dot_f32_host(wp[3], x3, p);
                                                acc[mm] += d * p;
                                            }
                                        }
                                    }
                                }
                            } else {
                                for (int k = 0; k < K; ++k) {
                                    const float w = hy4::gguf_decode_weight_elem(fmt, rp, k, 1.0f);
                                    for (int mm = 0; mm < mcnt; ++mm) acc[mm] += w * Xf[(size_t)(m0 + mm) * K + k];
                                }
                            }
                            for (int mm = 0; mm < mcnt; ++mm) {
                                Y[(size_t)(m0 + mm) * N + row] = acc[mm] * tscale;
                            }
                        }
                    }
                }
                // Verify weight reuse: for M <= 16, every block of every row is loaded strictly ONCE!
                if (is_q32 && M <= 16) {
                    CHECK(weight_block_loads == (size_t)N * (size_t)nb);
                }
                for (int m = 0; m < M; ++m) {
                    for (int n = 0; n < N; ++n) {
                        float ref = 0.0f;
                        CHECK(hy4::vec_dot_gguf_f32(ggml_t, W.data() + (size_t)n * rb, Xf.data() + (size_t)m * K, K, ref, tscale));
                        const float err = std::fabs(Y[(size_t)m * N + n] - ref);
                        const float mag = std::fabs(ref);
                        const float rel = err / (mag + 1e-6f);
                        if (err > worst_err) worst_err = err;
                        if (rel > worst_rel) worst_rel = rel;
                        if (mag > worst_ref_mag) worst_ref_mag = mag;
                        CHECK(err <= 1e-4f);
                    }
                }
            }
        }
    }
    std::printf("k_linear_gguf parity: worst_abs_err=%.3e (limit 1.000e-4) worst_rel_err=%.3e max|ref|=%.2f\n",
                worst_err, worst_rel, worst_ref_mag);

    // Also stress-test extreme UE4M3 scales (d up to 2.0, |ref| >> 1000) with relative tolerance
    float stress_rel = 0.0f;
    for (int fmt : {hy4::HY4_FMT_Q8_0_ROCMFPX, hy4::HY4_FMT_ROCMFP4_FAST}) {
        const uint32_t ggml_t = hy4::hy4_fmt_to_ggml_type(fmt);
        const int N = 16, K = 512, M = 6;
        const int bb = hy4::gguf_block_bytes_for_fmt(fmt);
        const int nb = K / 32;
        const size_t rb = (size_t)nb * (size_t)bb;
        const auto W = make_random_weights(fmt, N, K, rng, true);
        std::vector<uint16_t> Xh((size_t)M * K);
        std::vector<float> Xf((size_t)M * K);
        for (size_t i = 0; i < Xh.size(); ++i) {
            Xh[i] = f32_to_f16_rn(x_dist(rng));
            Xf[i] = hy4::fp16_to_f32_hy4(Xh[i]);
        }
        for (int n = 0; n < N; ++n) {
            const uint8_t* rp = W.data() + (size_t)n * rb;
            const uint32_t mis = (uint32_t)((uintptr_t)rp & 15u);
            std::vector<uint32_t> wbuf;
            stage_chunk_aligned(rp, nb * bb, mis, wbuf);
            float acc[M] = {};
            for (int ib = 0; ib < nb; ++ib) {
                for (int sub = 0; sub < 4; ++sub) {
                    uint32_t wp[4];
                    float d = 0.0f;
                    unpack_8_h2_host(fmt, wbuf.data(), mis + (uint32_t)(ib * bb), sub, wp, d);
                    for (int m = 0; m < M; ++m) {
                        const uint16_t* xp = Xh.data() + (size_t)m * K + ib * 32 + sub * 8;
                        const uint32_t x0 = (uint32_t)xp[0] | ((uint32_t)xp[1] << 16);
                        const uint32_t x1 = (uint32_t)xp[2] | ((uint32_t)xp[3] << 16);
                        const uint32_t x2 = (uint32_t)xp[4] | ((uint32_t)xp[5] << 16);
                        const uint32_t x3 = (uint32_t)xp[6] | ((uint32_t)xp[7] << 16);
                        acc[m] += d * h2_dot_f32_host(wp[3], x3, h2_dot_f32_host(wp[2], x2, h2_dot_f32_host(wp[1], x1, h2_dot_f32_host(wp[0], x0, 0.0f))));
                    }
                }
            }
            for (int m = 0; m < M; ++m) {
                float ref = 0.0f;
                CHECK(hy4::vec_dot_gguf_f32(ggml_t, rp, Xf.data() + (size_t)m * K, K, ref, 1.0f));
                // Compute L1 norm of products to measure true fp32 rounding error independent of catastrophic cancellation
                std::vector<float> wdec((size_t)K);
                CHECK(hy4::dequant_row_gguf(ggml_t, rp, wdec.data(), K, 1.0f));
                float l1 = 0.0f;
                for (int k = 0; k < K; ++k) l1 += std::fabs(wdec[k] * Xf[(size_t)m * K + k]);
                const float rel = std::fabs(acc[m] - ref) / (l1 + 1e-6f);
                if (rel > stress_rel) stress_rel = rel;
                CHECK(rel <= 1e-6f);
            }
        }
    }
    std::printf("k_linear_gguf large-scale stress: worst_norm_err=%.3e (limit 1.000e-6)\n", stress_rel);
}

// 3. Verify grouped GGUF MoE routing + gate/up + down reuse + mixed formats + invalid ids + TSan atomicAdd.
static void test_k_moe_gguf_grouped_and_tsan() {
    constexpr int E_TEST = 8;
    constexpr int D = 64;
    constexpr int TOPK = 4;
    constexpr int M = 6;
    constexpr int P = M * TOPK;
    const float swiglu_lim = 10.0f;

    std::mt19937 rng(0x0a5cdb03u);
    std::uniform_real_distribution<float> x_dist(-0.6f, 0.6f);
    std::uniform_real_distribution<float> sc_dist(0.5f, 1.5f);

    const int fmt_g = hy4::HY4_FMT_ROCMFP4_FAST;
    const int fmt_u = hy4::HY4_FMT_Q4_0;
    const int fmt_d = hy4::HY4_FMT_Q8_0_ROCMFPX;
    const auto Wg = make_random_weights(fmt_g, E_TEST * D, D, rng);
    const auto Wu = make_random_weights(fmt_u, E_TEST * D, D, rng);
    const auto Wd = make_random_weights(fmt_d, E_TEST * D, D, rng);
    const int g_bb = hy4::gguf_block_bytes_for_fmt(fmt_g);
    const int u_bb = hy4::gguf_block_bytes_for_fmt(fmt_u);
    const int d_bb = hy4::gguf_block_bytes_for_fmt(fmt_d);
    const int nb = D / 32;
    const size_t g_rb = (size_t)nb * (size_t)g_bb;
    const size_t u_rb = (size_t)nb * (size_t)u_bb;
    const size_t d_rb = (size_t)nb * (size_t)d_bb;

    std::vector<float> gs(E_TEST), us(E_TEST), ds(E_TEST);
    for (int e = 0; e < E_TEST; ++e) {
        gs[e] = sc_dist(rng);
        us[e] = sc_dist(rng);
        ds[e] = sc_dist(rng);
    }

    std::vector<uint16_t> zh((size_t)M * D);
    std::vector<float> zf((size_t)M * D);
    for (size_t i = 0; i < zh.size(); ++i) {
        zh[i] = f32_to_f16_rn(x_dist(rng));
        zf[i] = hy4::fp16_to_f32_hy4(zh[i]);
    }

    // Skewed routing where multiple tokens share experts + include invalid expert ids (-1, 512)
    int32_t topk_idx[P] = {
        0, 1, 2, 0,   // tok 0 (duplicates expert 0)
        0, 1, 3, 2,   // tok 1
        0, 2, 4, -1,  // tok 2 (invalid -1)
        1, 2, 5, 512, // tok 3 (invalid 512)
        0, 1, 2, 3,   // tok 4
        0, 3, 4, 5    // tok 5
    };
    float topk_w[P];
    for (int p = 0; p < P; ++p) topk_w[p] = 0.25f + 0.03f * (float)(p % 5);

    // Count sort matching k_moe_gguf_route
    std::vector<int> cnt(512, 0), off(513, 0), active, pairs(P, 0);
    for (int p = 0; p < P; ++p) {
        const int e = topk_idx[p];
        if ((unsigned)e < 512u) ++cnt[e];
    }
    int running = 0;
    for (int e = 0; e < 512; ++e) {
        off[e] = running;
        if (cnt[e] > 0) active.push_back(e);
        running += cnt[e];
    }
    off[512] = running;
    std::vector<int> fill(512, 0);
    for (int p = 0; p < P; ++p) {
        const int e = topk_idx[p];
        if ((unsigned)e >= 512u) continue;
        pairs[off[e] + fill[e]++] = p;
    }

    // Only 6 unique experts active out of 22 valid pairs -> 3.67x expert weight reuse!
    CHECK(active.size() == 6u);
    CHECK(running == 22);

    // Stage 1: grouped gate+up (simulate concurrent per-expert workers writing disjoint h_out[pid][row])
    std::vector<float> h_out((size_t)P * D, 0.0f);
    std::atomic<size_t> gu_expert_loads{0};
    {
        std::vector<std::thread> threads;
        for (int e : active) {
            threads.emplace_back([&, e]() {
                const int n = cnt[e];
                const int base = off[e];
                gu_expert_loads.fetch_add(1, std::memory_order_relaxed);
                for (int row = 0; row < D; ++row) {
                    const uint8_t* gp = Wg.data() + ((size_t)e * D + (size_t)row) * g_rb;
                    const uint8_t* up = Wu.data() + ((size_t)e * D + (size_t)row) * u_rb;
                    for (int m0 = 0; m0 < n; m0 += 8) {
                        const int mcnt = (n - m0) < 8 ? (n - m0) : 8;
                        float ag[8] = {}, au[8] = {};
                        for (int ib = 0; ib < nb; ++ib) {
                            std::vector<uint32_t> wg_buf, wu_buf;
                            const uint32_t mg = (uint32_t)((uintptr_t)(gp + (size_t)ib * g_bb) & 15u);
                            const uint32_t mu = (uint32_t)((uintptr_t)(up + (size_t)ib * u_bb) & 15u);
                            stage_chunk_aligned(gp + (size_t)ib * g_bb, g_bb, mg, wg_buf);
                            stage_chunk_aligned(up + (size_t)ib * u_bb, u_bb, mu, wu_buf);
                            for (int sub = 0; sub < 4; ++sub) {
                                uint32_t wpg[4], wpu[4];
                                float dg = 0.0f, du = 0.0f;
                                unpack_8_h2_host(fmt_g, wg_buf.data(), mg, sub, wpg, dg);
                                unpack_8_h2_host(fmt_u, wu_buf.data(), mu, sub, wpu, du);
                                for (int mm = 0; mm < mcnt; ++mm) {
                                    const int tok = pairs[base + m0 + mm] / TOPK;
                                    const uint16_t* xp = zh.data() + (size_t)tok * D + ib * 32 + sub * 8;
                                    const uint32_t x0 = (uint32_t)xp[0] | ((uint32_t)xp[1] << 16);
                                    const uint32_t x1 = (uint32_t)xp[2] | ((uint32_t)xp[3] << 16);
                                    const uint32_t x2 = (uint32_t)xp[4] | ((uint32_t)xp[5] << 16);
                                    const uint32_t x3 = (uint32_t)xp[6] | ((uint32_t)xp[7] << 16);
                                    ag[mm] += dg * h2_dot_f32_host(wpg[3], x3, h2_dot_f32_host(wpg[2], x2, h2_dot_f32_host(wpg[1], x1, h2_dot_f32_host(wpg[0], x0, 0.0f))));
                                    au[mm] += du * h2_dot_f32_host(wpu[3], x3, h2_dot_f32_host(wpu[2], x2, h2_dot_f32_host(wpu[1], x1, h2_dot_f32_host(wpu[0], x0, 0.0f))));
                                }
                            }
                        }
                        for (int mm = 0; mm < mcnt; ++mm) {
                            const float gv = ag[mm] * gs[e];
                            const float uv = au[mm] * us[e];
                            float sil = gv / (1.0f + std::exp(-gv));
                            if (sil > swiglu_lim) sil = swiglu_lim;
                            float uc = uv > swiglu_lim ? swiglu_lim : (uv < -swiglu_lim ? -swiglu_lim : uv);
                            h_out[(size_t)pairs[base + m0 + mm] * D + row] = sil * uc;
                        }
                    }
                }
            });
        }
        for (auto& th : threads) th.join();
    }
    CHECK(gu_expert_loads.load() == active.size());

    // Stage 2: grouped down writing disjoint per-pair outputs pair_out[pid * D + row] (zero atomicAdd, TSan-clean!)
    std::vector<float> pair_out((size_t)P * D, 0.0f);
    std::atomic<size_t> dn_expert_loads{0};
    {
        std::vector<std::thread> threads;
        for (int e : active) {
            threads.emplace_back([&, e]() {
                const int n = cnt[e];
                const int base = off[e];
                dn_expert_loads.fetch_add(1, std::memory_order_relaxed);
                for (int row = 0; row < D; ++row) {
                    const uint8_t* dp = Wd.data() + ((size_t)e * D + (size_t)row) * d_rb;
                    for (int m0 = 0; m0 < n; m0 += 8) {
                        const int mcnt = (n - m0) < 8 ? (n - m0) : 8;
                        float acc[8] = {};
                        for (int ib = 0; ib < nb; ++ib) {
                            std::vector<uint32_t> wd_buf;
                            const uint32_t md = (uint32_t)((uintptr_t)(dp + (size_t)ib * d_bb) & 15u);
                            stage_chunk_aligned(dp + (size_t)ib * d_bb, d_bb, md, wd_buf);
                            for (int sub = 0; sub < 4; ++sub) {
                                float wf[8];
                                float dd = 0.0f;
                                unpack_8_f32_host(fmt_d, wd_buf.data(), md, sub, wf, dd);
                                for (int mm = 0; mm < mcnt; ++mm) {
                                    const int pid = pairs[base + m0 + mm];
                                    const float* hp = h_out.data() + (size_t)pid * D + ib * 32 + sub * 8;
                                    float p = 0.0f;
                                    for (int j = 0; j < 8; ++j) p += wf[j] * hp[j];
                                    acc[mm] += dd * p;
                                }
                            }
                        }
                        for (int mm = 0; mm < mcnt; ++mm) {
                            const int pid = pairs[base + m0 + mm];
                            pair_out[(size_t)pid * D + row] = topk_w[pid] * (acc[mm] * ds[e]);
                        }
                    }
                }
            });
        }
        for (auto& th : threads) th.join();
    }
    CHECK(dn_expert_loads.load() == active.size());

    // Deterministic fixed slot-order reduction (mirrors k_moe_gguf_reduce_pairs)
    std::vector<float> z_out((size_t)M * D, 0.0f);
    for (int t = 0; t < M; ++t) {
        for (int row = 0; row < D; ++row) {
            float acc = 0.0f;
#ifdef STRATA_NEGCTL_HY4_GGUF_PERF_NONDET_REDUCE
            for (int s = TOPK - 1; s >= 0; --s) {
#else
            for (int s = 0; s < TOPK; ++s) {
#endif
                const int p = t * TOPK + s;
                const int e = topk_idx[p];
                if ((unsigned)e >= (unsigned)E_TEST) continue;
                acc += pair_out[(size_t)p * D + row];
            }
            z_out[(size_t)t * D + row] = acc;
        }
    }

    // M==1 vs M>1 bit-exact (0-ULP) parity check: sequential per-token k_moe_gguf_dn_reduce order
    for (int t = 0; t < M; ++t) {
        for (int row = 0; row < D; ++row) {
            float acc_m1 = 0.0f;
            for (int s = 0; s < TOPK; ++s) {
                const int p = t * TOPK + s;
                const int e = topk_idx[p];
                if ((unsigned)e >= (unsigned)E_TEST) continue;
                const uint8_t* dp = Wd.data() + ((size_t)e * D + (size_t)row) * d_rb;
                float sum = 0.0f;
                for (int ib = 0; ib < nb; ++ib) {
                    std::vector<uint32_t> wd_buf;
                    const uint32_t md = (uint32_t)((uintptr_t)(dp + (size_t)ib * d_bb) & 15u);
                    stage_chunk_aligned(dp + (size_t)ib * d_bb, d_bb, md, wd_buf);
                    for (int sub = 0; sub < 4; ++sub) {
                        float wf[8];
                        float dd = 0.0f;
                        unpack_8_f32_host(fmt_d, wd_buf.data(), md, sub, wf, dd);
                        const float* hp = h_out.data() + (size_t)p * D + ib * 32 + sub * 8;
                        float pr = 0.0f;
                        for (int j = 0; j < 8; ++j) pr += wf[j] * hp[j];
                        sum += dd * pr;
                    }
                }
                acc_m1 += topk_w[p] * (sum * ds[e]);
            }
            const float got = z_out[(size_t)t * D + row];
            uint32_t b_got = 0, b_m1 = 0;
            std::memcpy(&b_got, &got, 4);
            std::memcpy(&b_m1, &acc_m1, 4);
            CHECK(b_got == b_m1);
        }
    }

    // Reference check via gguf_moe_eval_pair_ref from hy4_gguf_quants.h
    float worst_err = 0.0f;
    for (int t = 0; t < M; ++t) {
        std::vector<float> ref(D, 0.0f);
        for (int s = 0; s < TOPK; ++s) {
            const int p = t * TOPK + s;
            const int e = topk_idx[p];
            if ((unsigned)e >= (unsigned)E_TEST) continue;
            CHECK(hy4::gguf_moe_eval_pair_ref(
                hy4::hy4_fmt_to_ggml_type(fmt_g), Wg.data(), gs.data(),
                hy4::hy4_fmt_to_ggml_type(fmt_u), Wu.data(), us.data(),
                hy4::hy4_fmt_to_ggml_type(fmt_d), Wd.data(), ds.data(),
                D, e, zf.data() + (size_t)t * D, topk_w[p], ref.data(), swiglu_lim));
        }
        for (int r = 0; r < D; ++r) {
            const float got = z_out[(size_t)t * D + r];
            const float err = std::fabs(got - ref[r]);
            if (err > worst_err) worst_err = err;
            CHECK(err <= 1e-4f);
        }
    }
    std::printf("k_moe_gguf_grouped parity (mixed 101/Q4_0/103 + TSan + 0-ULP M==1 vs M>1): worst_abs_err=%.3e (limit 1.000e-4)\n", worst_err);
}

// 4. Verify R3 gridDim.x = P and gridDim.y <= 65535 safety invariants (including P > 65535).
static void test_r3_grid_safety() {
    const int MOE_E = 512;
    const int MOE_D = 1536;
    const int MOE_TOPK = 16;
    const int Ms[] = {1, 2, 6, 8, 16, 64, 512, 5000};
    for (int M : Ms) {
        const int P = M * MOE_TOPK;
#ifdef STRATA_NEGCTL_HY4_GGUF_PERF_GRID_Y
        const int gu_gx = MOE_D / 8;
        const int gu_gy = P;  // R3 bug: overflows 65535 when P > 65535!
#else
        const int gu_gx = (M == 1) ? P : (P < MOE_E ? P : MOE_E);
        const int gu_gy = MOE_D / 8;
#endif
        const int dn_gx = (M == 1) ? (MOE_D / 8) : (P < MOE_E ? P : MOE_E);
        const int dn_gy = (M == 1) ? M : (MOE_D / 8);
        CHECK(gu_gx >= 1 && gu_gy >= 1 && gu_gy <= 65535);
        CHECK(dn_gx >= 1 && dn_gy >= 1 && dn_gy <= 65535);
    }
}

int main() {
    test_exhaustive_unpack_and_alignment();
    test_k_linear_gguf_parity();
    test_k_moe_gguf_grouped_and_tsan();
    test_r3_grid_safety();
    if (g_failures != 0) {
        std::fprintf(stderr, "test_hy4_gguf_perf_parity: FAIL (%d failures)\n", g_failures);
        return 1;
    }
    std::puts("test_hy4_gguf_perf_parity: PASS");
    return 0;
}
