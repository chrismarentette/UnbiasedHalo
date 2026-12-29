// Host-only unit tests + negative controls for Hy4-Flash native GGUF v3 loader,
// ROCmFPX types 101 (Q4_0_ROCMFP4_FAST) & 103 (Q8_0_ROCMFPX), Q4_0/Q8_0 codecs,
// and inline Q4_0 EngramIO reader.
//
// Negative controls (MUST fail RED when defined):
//   -DSTRATA_NEGCTL_HY4_GGUF_BAD_SCALE   (corrupts UE4M3 scale exponent bias)
//   -DSTRATA_NEGCTL_HY4_ENGRAM_BAD_OFFSET (corrupts 54-byte Q4_0 row stride in EngramIO)

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

#include "hy4_engram.h"
#include "hy4_gguf_loader.h"
#include "hy4_gguf_quants.h"

namespace fs = std::filesystem;

static int g_failures = 0;

static void check_true(bool cond, const char* msg, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [line %d]: %s\n", line, msg);
        ++g_failures;
    }
}

#define CHECK(cond) check_true((cond), #cond, __LINE__)

static void check_near(float a, float b, float tol, const char* msg, int line) {
    if (!(std::fabs(a - b) <= tol)) {
        std::fprintf(stderr, "FAIL [line %d]: %s (got %.8g vs expected %.8g, tol %.8g)\n", line, msg, a, b, tol);
        ++g_failures;
    }
}

#define CHECK_NEAR(a, b, tol) check_near((a), (b), (tol), #a " ~= " #b, __LINE__)

// Simple IEEE-754 f32 -> f16 encoder for deterministic test vectors.
static uint16_t f32_to_f16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    const uint32_t s = (u >> 16) & 0x8000u;
    int32_t e = (int32_t)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t m = u & 0x7FFFFFu;
    if (e <= 0) {
        if (e < -10) return (uint16_t)s;
        m |= 0x800000u;
        const uint32_t shift = (uint32_t)(14 - e);
        return (uint16_t)(s | (m >> shift));
    }
    if (e >= 31) return (uint16_t)(s | 0x7C00u);
    return (uint16_t)(s | ((uint32_t)e << 10) | (m >> 13));
}

static uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return (uint16_t)(u >> 16);
}

// ------------------------------------------------------------------ GGUF writer helpers
static void wb_u8(std::vector<uint8_t>& b, uint8_t v) { b.push_back(v); }
static void wb_u32(std::vector<uint8_t>& b, uint32_t v) {
    for (int i = 0; i < 4; ++i) b.push_back((uint8_t)((v >> (i * 8)) & 0xFFu));
}
static void wb_i32(std::vector<uint8_t>& b, int32_t v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    wb_u32(b, u);
}
static void wb_u64(std::vector<uint8_t>& b, uint64_t v) {
    for (int i = 0; i < 8; ++i) b.push_back((uint8_t)((v >> (i * 8)) & 0xFFu));
}
static void wb_f32(std::vector<uint8_t>& b, float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    wb_u32(b, u);
}
static void wb_str(std::vector<uint8_t>& b, const std::string& s) {
    wb_u64(b, s.size());
    b.insert(b.end(), s.begin(), s.end());
}
static void wb_kv_str(std::vector<uint8_t>& b, const std::string& k, const std::string& v) {
    wb_str(b, k);
    wb_u32(b, hy4::gguf_detail::GV_STRING);
    wb_str(b, v);
}
static void wb_kv_u32(std::vector<uint8_t>& b, const std::string& k, uint32_t v) {
    wb_str(b, k);
    wb_u32(b, hy4::gguf_detail::GV_UINT32);
    wb_u32(b, v);
}
static void wb_kv_f32(std::vector<uint8_t>& b, const std::string& k, float v) {
    wb_str(b, k);
    wb_u32(b, hy4::gguf_detail::GV_FLOAT32);
    wb_f32(b, v);
}
static void wb_kv_arr_i32(std::vector<uint8_t>& b, const std::string& k, const std::vector<int32_t>& vals) {
    wb_str(b, k);
    wb_u32(b, hy4::gguf_detail::GV_ARRAY);
    wb_u32(b, hy4::gguf_detail::GV_INT32);
    wb_u64(b, vals.size());
    for (int32_t x : vals) wb_i32(b, x);
}
static void wb_kv_arr_u64(std::vector<uint8_t>& b, const std::string& k, const std::vector<uint64_t>& vals) {
    wb_str(b, k);
    wb_u32(b, hy4::gguf_detail::GV_ARRAY);
    wb_u32(b, hy4::gguf_detail::GV_UINT64);
    wb_u64(b, vals.size());
    for (uint64_t x : vals) wb_u64(b, x);
}
static void wb_kv_arr_bool(std::vector<uint8_t>& b, const std::string& k, const std::vector<bool>& vals) {
    wb_str(b, k);
    wb_u32(b, hy4::gguf_detail::GV_ARRAY);
    wb_u32(b, hy4::gguf_detail::GV_BOOL);
    wb_u64(b, vals.size());
    for (bool x : vals) wb_u8(b, x ? 1 : 0);
}
static void wb_kv_arr_f32(std::vector<uint8_t>& b, const std::string& k, const std::vector<float>& vals) {
    wb_str(b, k);
    wb_u32(b, hy4::gguf_detail::GV_ARRAY);
    wb_u32(b, hy4::gguf_detail::GV_FLOAT32);
    wb_u64(b, vals.size());
    for (float x : vals) wb_f32(b, x);
}

struct TensorSpec {
    std::string name;
    std::vector<uint64_t> dims;
    uint32_t type = 0;
    std::vector<uint8_t> data;
};

static bool write_gguf_file(const fs::path& path, const std::vector<uint8_t>& kv_bytes, uint64_t n_kv,
                            const std::vector<TensorSpec>& tensors, uint64_t alignment = 32, uint32_t version = 3,
                            uint32_t magic = hy4::gguf_detail::kGgufMagic) {
    std::vector<uint8_t> buf;
    wb_u32(buf, magic);
    wb_u32(buf, version);
    wb_u64(buf, tensors.size());
    wb_u64(buf, n_kv);
    buf.insert(buf.end(), kv_bytes.begin(), kv_bytes.end());

    std::vector<uint64_t> offs(tensors.size(), 0);
    uint64_t cur = 0;
    for (size_t i = 0; i < tensors.size(); ++i) {
        if (alignment > 1) {
            const uint64_t rem = cur % alignment;
            if (rem) cur += alignment - rem;
        }
        offs[i] = cur;
        cur += tensors[i].data.size();
    }
    for (size_t i = 0; i < tensors.size(); ++i) {
        wb_str(buf, tensors[i].name);
        wb_u32(buf, (uint32_t)tensors[i].dims.size());
        for (uint64_t d : tensors[i].dims) wb_u64(buf, d);
        wb_u32(buf, tensors[i].type);
        wb_u64(buf, offs[i]);
    }
    if (alignment > 1) {
        const uint64_t rem = buf.size() % alignment;
        if (rem) buf.resize(buf.size() + (size_t)(alignment - rem), 0);
    }
    const size_t data_base = buf.size();
    buf.resize(data_base + (size_t)cur, 0);
    for (size_t i = 0; i < tensors.size(); ++i) {
        if (!tensors[i].data.empty()) {
            std::memcpy(buf.data() + data_base + (size_t)offs[i], tensors[i].data.data(), tensors[i].data.size());
        }
    }
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) return false;
    out.write(reinterpret_cast<const char*>(buf.data()), (std::streamsize)buf.size());
    return out.good();
}

// ------------------------------------------------------------------ 1. Codec Tests
static void test_ue4m3_and_codebook() {
    static const int8_t kRefCb[16] = {0, 1, 2, 3, 4, 6, 8, 10, 0, -1, -2, -3, -4, -6, -8, -10};
    for (uint8_t q = 0; q < 16; ++q) {
        CHECK(hy4::rocmfp4_decode_nibble_hy4(q) == kRefCb[q]);
        CHECK(hy4::rocmfp4_decode_nibble_hy4((uint8_t)(q | 0xF0u)) == kRefCb[q]);
    }

    // Exhaustive check across all 256 UE4M3 scale bytes
    for (int e = 0; e < 256; ++e) {
        const float got = hy4::ue4m3_to_f32_rocmfpx((uint8_t)e);
        if (e > 0x7E) {
            CHECK(!hy4::rocmfpx_scale_is_valid_hy4((uint8_t)e));
            CHECK(got == 0.0f);
        } else {
            CHECK(hy4::rocmfpx_scale_is_valid_hy4((uint8_t)e));
            const int exp = (e >> 3) & 0xF;
            const int man = e & 0x7;
            const float expected = (exp == 0)
                ? std::ldexp((float)man, -10)
                : std::ldexp((float)(8 + man), exp - 11);
            CHECK(std::memcmp(&got, &expected, 4) == 0);
        }
    }
    // Check specific landmarks: subnormal 0x01, normal 0x40 (exp=8, man=0 -> 8 * 2^-3 = 1.0f), max finite 0x7E (224.0f)
    CHECK(hy4::ue4m3_to_f32_rocmfpx(0x00) == 0.0f);
    CHECK(hy4::ue4m3_to_f32_rocmfpx(0x01) == std::ldexp(1.0f, -10));
    CHECK(hy4::ue4m3_to_f32_rocmfpx(0x40) == 1.0f);
    CHECK(hy4::ue4m3_to_f32_rocmfpx(0x7E) == 224.0f);
}

static void test_codec_dequant_and_dot() {
    float x[64];
    for (int i = 0; i < 64; ++i) x[i] = (float)(i - 32) * 0.125f + (i % 3 == 0 ? 0.5f : -0.25f);

    // ---- Q4_0 (type 2): 2 blocks of 32 = 36 bytes
    {
        hy4::block_q4_0_hy4 blk[2]{};
        blk[0].d = f32_to_f16(0.5f);
        blk[1].d = f32_to_f16(-0.25f);
        for (int j = 0; j < 16; ++j) {
            const uint8_t lo0 = (uint8_t)j;         // -> j - 8
            const uint8_t hi0 = (uint8_t)(15 - j);  // -> 7 - j
            blk[0].qs[j] = (uint8_t)(lo0 | (hi0 << 4));
            const uint8_t lo1 = (uint8_t)((j * 3) & 15);
            const uint8_t hi1 = (uint8_t)((j * 5 + 1) & 15);
            blk[1].qs[j] = (uint8_t)(lo1 | (hi1 << 4));
        }
        float got[64];
        CHECK(hy4::dequant_q4_0_row(blk, got, 64, 1.0f));
        for (int j = 0; j < 16; ++j) {
            CHECK(got[j] == (float)((int)j - 8) * 0.5f);
            CHECK(got[16 + j] == (float)(7 - (int)j) * 0.5f);
            CHECK(got[32 + j] == (float)(((j * 3) & 15) - 8) * (-0.25f));
            CHECK(got[48 + j] == (float)(((j * 5 + 1) & 15) - 8) * (-0.25f));
        }
        float ref_dot = 0.0f;
        for (int i = 0; i < 64; ++i) ref_dot += got[i] * x[i];
        float dot = 0.0f;
        CHECK(hy4::vec_dot_q4_0_f32(blk, x, 64, dot, 1.0f));
        CHECK_NEAR(dot, ref_dot, 1e-5f);
        for (int i = 0; i < 64; ++i) {
            CHECK(hy4::gguf_decode_weight_elem(hy4::HY4_FMT_Q4_0, (const uint8_t*)blk, i, 1.0f) == got[i]);
        }
    }

    // ---- Q8_0 (type 8): 2 blocks of 32 = 68 bytes
    {
        hy4::block_q8_0_hy4 blk[2]{};
        blk[0].d = f32_to_f16(0.125f);
        blk[1].d = f32_to_f16(2.0f);
        for (int j = 0; j < 32; ++j) {
            blk[0].qs[j] = (int8_t)(j * 4 - 64);
            blk[1].qs[j] = (int8_t)(j == 0 ? -128 : (j == 31 ? 127 : (j - 16)));
        }
        float got[64];
        CHECK(hy4::dequant_q8_0_row(blk, got, 64, 1.0f));
        float ref_dot = 0.0f;
        for (int i = 0; i < 32; ++i) {
            CHECK(got[i] == (float)(int8_t)(i * 4 - 64) * 0.125f);
            ref_dot += got[i] * x[i];
        }
        CHECK(got[32] == -256.0f);
        CHECK(got[63] == 254.0f);
        for (int i = 32; i < 64; ++i) ref_dot += got[i] * x[i];
        float dot = 0.0f;
        CHECK(hy4::vec_dot_q8_0_f32(blk, x, 64, dot, 1.0f));
        CHECK_NEAR(dot, ref_dot, 1e-4f);
        for (int i = 0; i < 64; ++i) {
            CHECK(hy4::gguf_decode_weight_elem(hy4::HY4_FMT_Q8_0, (const uint8_t*)blk, i, 1.0f) == got[i]);
        }
    }

    // ---- Q4_0_ROCMFP4_FAST (type 101): 2 blocks of 32 = 34 bytes, companion .scale
    {
        static const int8_t kCb[16] = {0, 1, 2, 3, 4, 6, 8, 10, 0, -1, -2, -3, -4, -6, -8, -10};
        hy4::block_rocmfp4_fast_hy4 blk[2]{};
        blk[0].e = 0x05;  // subnormal: 5 * 2^-10
        blk[1].e = 0x7E;  // max finite: 224.0f
        for (int j = 0; j < 16; ++j) {
            blk[0].qs[j] = (uint8_t)((j & 15) | (((15 - j) & 15) << 4));
            blk[1].qs[j] = (uint8_t)(((j + 7) & 15) | (((j + 15) & 15) << 4));
        }
        CHECK(hy4::validate_rocmfp4_fast_bytes(blk, sizeof(blk)));
        const float tscale = 0.25f;
        float got[64];
        CHECK(hy4::dequant_rocmfp4_fast_row(blk, got, 64, tscale));
        const float s0 = std::ldexp(5.0f, -10) * tscale;
        const float s1 = 224.0f * tscale;
        for (int j = 0; j < 16; ++j) {
            CHECK_NEAR(got[j], (float)kCb[j & 15] * s0, 0.0f);
            CHECK_NEAR(got[16 + j], (float)kCb[(15 - j) & 15] * s0, 0.0f);
            CHECK_NEAR(got[32 + j], (float)kCb[(j + 7) & 15] * s1, 0.0f);
            CHECK_NEAR(got[48 + j], (float)kCb[(j + 15) & 15] * s1, 0.0f);
        }
        float ref_dot = 0.0f;
        for (int i = 0; i < 64; ++i) ref_dot += got[i] * x[i];
        float dot = 0.0f;
        CHECK(hy4::vec_dot_rocmfp4_fast_f32(blk, x, 64, dot, tscale));
        CHECK_NEAR(dot, ref_dot, 1e-3f);
        for (int i = 0; i < 64; ++i) {
            CHECK(hy4::gguf_decode_weight_elem(hy4::HY4_FMT_ROCMFP4_FAST, (const uint8_t*)blk, i, tscale) == got[i]);
        }
        // Invalid scale bytes must fail validation and decode to 0.0f
        blk[1].e = 0x7F;
        CHECK(!hy4::validate_rocmfp4_fast_bytes(blk, sizeof(blk)));
        CHECK(hy4::dequant_rocmfp4_fast_row(blk, got, 64, tscale));
        for (int i = 32; i < 64; ++i) CHECK(got[i] == 0.0f);
        blk[1].e = 0x80;
        CHECK(!hy4::validate_rocmfp4_fast_bytes(blk, sizeof(blk)));
        CHECK(!hy4::validate_rocmfp4_fast_bytes(blk, sizeof(blk) - 1));
    }

    // ---- Q8_0_ROCMFPX (type 103): 2 blocks of 32 = 66 bytes, companion .scale
    {
        hy4::block_rocmfp8_hy4 blk[2]{};
        blk[0].e = 0x40;  // 1.0f (exp=8, man=0 -> 8 * 2^-3)
        blk[1].e = 0x01;  // 2^-10
        for (int j = 0; j < 32; ++j) {
            blk[0].qs[j] = (int8_t)(j * 3 - 48);
            blk[1].qs[j] = (int8_t)(j == 0 ? -128 : (j == 1 ? 127 : (j - 10)));
        }
        CHECK(hy4::validate_rocmfp8_bytes(blk, sizeof(blk)));
        const float tscale = -2.5f;
        float got[64];
        CHECK(hy4::dequant_rocmfp8_row(blk, got, 64, tscale));
        for (int j = 0; j < 32; ++j) {
            CHECK_NEAR(got[j], (float)(int8_t)(j * 3 - 48) * 1.0f * tscale, 0.0f);
            CHECK_NEAR(got[32 + j], (float)blk[1].qs[j] * std::ldexp(1.0f, -10) * tscale, 0.0f);
        }
        float ref_dot = 0.0f;
        for (int i = 0; i < 64; ++i) ref_dot += got[i] * x[i];
        float dot = 0.0f;
        CHECK(hy4::vec_dot_rocmfp8_f32(blk, x, 64, dot, tscale));
        CHECK_NEAR(dot, ref_dot, 1e-6f * std::fabs(ref_dot) + 1e-5f);
        for (int i = 0; i < 64; ++i) {
            CHECK(hy4::gguf_decode_weight_elem(hy4::HY4_FMT_Q8_0_ROCMFPX, (const uint8_t*)blk, i, tscale) == got[i]);
        }
        blk[0].e = 0xFF;
        CHECK(!hy4::validate_rocmfp8_bytes(blk, sizeof(blk)));
        CHECK(!hy4::validate_rocmfp8_bytes(blk, sizeof(blk) - 3));
    }

    // ---- F32 / F16 / BF16 dispatch parity
    {
        float f32[4] = {1.5f, -2.0f, 0.0f, 3.25f};
        uint16_t f16[4], bf16[4];
        for (int i = 0; i < 4; ++i) {
            f16[i] = f32_to_f16(f32[i]);
            bf16[i] = f32_to_bf16(f32[i]);
        }
        float out[4];
        CHECK(hy4::dequant_row_gguf(hy4::GGML_TYPE_F32_ID, f32, out, 4, 2.0f));
        CHECK(out[0] == 3.0f && out[1] == -4.0f && out[3] == 6.5f);
        CHECK(hy4::dequant_row_gguf(hy4::GGML_TYPE_F16_ID, f16, out, 4, 2.0f));
        CHECK(out[0] == 3.0f && out[1] == -4.0f && out[3] == 6.5f);
        CHECK(hy4::dequant_row_gguf(hy4::GGML_TYPE_BF16_ID, bf16, out, 4, 2.0f));
        CHECK(out[0] == 3.0f && out[1] == -4.0f && out[3] == 6.5f);
        CHECK(!hy4::dequant_row_gguf(999, f32, out, 4, 1.0f));
        CHECK(!hy4::dequant_q4_0_row(f32, out, 31, 1.0f));
        CHECK(!hy4::dequant_rocmfp4_fast_row(f32, out, 33, 1.0f));
    }
}

// ------------------------------------------------------------------ 2. Multi-shard GGUF + Inline Engram Tests
static void test_multishard_and_inline_engram(const fs::path& dir) {
    fs::create_directories(dir);
    const fs::path s1 = dir / "synth-00001-of-00002.gguf";
    const fs::path s2 = dir / "synth-00002-of-00002.gguf";

    // Metadata for shard 1 (general.architecture = hy_v4_flash + minimal valid PLE/engram arrays)
    std::vector<uint8_t> kv1;
    uint64_t nkv1 = 0;
    wb_kv_str(kv1, "general.architecture", "hy_v4_flash"); ++nkv1;
    wb_kv_str(kv1, "general.name", "SynthHy4"); ++nkv1;
    wb_kv_u32(kv1, "general.file_type", 111); ++nkv1;
    wb_kv_u32(kv1, "hy_v4_flash.block_count", 2); ++nkv1;
    wb_kv_u32(kv1, "hy_v4_flash.embedding_length", 64); ++nkv1;
    wb_kv_u32(kv1, "hy_v4_flash.vocab_size", 16); ++nkv1;
    wb_kv_u32(kv1, "hy_v4_flash.expert_count", 3); ++nkv1;
    wb_kv_u32(kv1, "hy_v4_flash.expert_used_count", 2); ++nkv1;
    wb_kv_f32(kv1, "hy_v4_flash.expert_weights_scale", 3.5f); ++nkv1;
    wb_kv_arr_bool(kv1, "hy_v4_flash.attention.sliding_window_pattern", {false, true}); ++nkv1;
    wb_kv_arr_i32(kv1, "hy_v4_flash.attention.head_count", {32, 64}); ++nkv1;
    wb_kv_arr_f32(kv1, "hy_v4_flash.swiglu_clamp_exp", {10.0f, 10.0f}); ++nkv1;
    wb_kv_arr_i32(kv1, "hy_v4_flash.ple.layers", {0, 1, 2, 3}); ++nkv1;
    wb_kv_u32(kv1, "hy_v4_flash.ple.ngram_size", 3); ++nkv1;
    wb_kv_u32(kv1, "hy_v4_flash.ple.heads_per_ngram", 8); ++nkv1;
    wb_kv_u32(kv1, "hy_v4_flash.engram.pad_token_id", 2); ++nkv1;
    wb_kv_arr_i32(kv1, "hy_v4_flash.engram.token_map", {0, 1, 2, 3, 4, 5, 6, 7}); ++nkv1;
    wb_kv_arr_u64(kv1, "hy_v4_flash.ple.layer_multipliers", std::vector<uint64_t>(12, 131ull)); ++nkv1;
    wb_kv_arr_u64(kv1, "hy_v4_flash.ple.head_vocab_sizes", std::vector<uint64_t>(64, 17ull)); ++nkv1;
    wb_kv_arr_u64(kv1, "hy_v4_flash.ple.head_offsets", std::vector<uint64_t>(64, 0ull)); ++nkv1;

    // Shard 1 tensors:
    //   token_embd.weight: Q8_0 (64, 16)
    //   per_layer_token_embd.weight: Q4_0 (96, 100)  -> 100 * 54 = 5400 bytes (crosses 4 KiB page boundary!)
    //   blk.0.attn_q_a.weight: Q8_0_ROCMFPX (64, 4) + .scale (1,) = 0.125f
    std::vector<TensorSpec> t1;
    {
        TensorSpec emb{"token_embd.weight", {64, 16}, hy4::GGML_TYPE_Q8_0_ID, {}};
        emb.data.resize(16 * 2 * sizeof(hy4::block_q8_0_hy4), 0);
        t1.push_back(std::move(emb));
    }
    const uint64_t kEngramRows = 100;
    std::vector<uint8_t> engram_table(kEngramRows * hy4::ENGRAM_Q4_0_ROW_BYTES, 0);
    for (uint64_t r = 0; r < kEngramRows; ++r) {
        for (int bi = 0; bi < hy4::ENGRAM_Q4_0_BLOCKS_PER_ROW; ++bi) {
            hy4::block_q4_0_hy4 b{};
            b.d = f32_to_f16(0.25f * (float)((bi + 1) + (r % 3)));
            for (int j = 0; j < 16; ++j) {
                const uint8_t lo = (uint8_t)((r + bi * 5 + j) & 15);
                const uint8_t hi = (uint8_t)((r * 3 + bi + j) & 15);
                b.qs[j] = (uint8_t)(lo | (hi << 4));
            }
            std::memcpy(engram_table.data() + r * hy4::ENGRAM_Q4_0_ROW_BYTES + bi * sizeof(b), &b, sizeof(b));
        }
    }
    t1.push_back(TensorSpec{"per_layer_token_embd.weight", {96, kEngramRows}, hy4::GGML_TYPE_Q4_0_ID, engram_table});
    {
        TensorSpec qa{"blk.0.attn_q_a.weight", {64, 4}, hy4::GGML_TYPE_Q8_0_ROCMFPX_ID, {}};
        qa.data.resize(4 * 2 * sizeof(hy4::block_rocmfp8_hy4), 0);
        for (size_t i = 0; i < 8; ++i) {
            hy4::block_rocmfp8_hy4 b{};
            for (int j = 0; j < 32; ++j) b.qs[j] = (int8_t)((int)i + j - 16);
            b.e = 0x40;  // 1.0f
            std::memcpy(qa.data.data() + i * sizeof(b), &b, sizeof(b));
        }
        t1.push_back(std::move(qa));
        TensorSpec qas{"blk.0.attn_q_a.scale", {1}, hy4::GGML_TYPE_F32_ID, {}};
        wb_f32(qas.data, 0.125f);
        t1.push_back(std::move(qas));
    }
    CHECK(write_gguf_file(s1, kv1, nkv1, t1, 32));

    // Shard 2 tensors:
    //   blk.1.ffn_gate_exps.weight: Q4_0_ROCMFP4_FAST (64, 4, 3) + .scale (3,) = {0.5, 1.5, 2.0}
    //   output.weight: Q8_0_ROCMFPX (64, 16) + output.scale (1,) = 0.5f
    std::vector<TensorSpec> t2;
    const float exp_scales[3] = {0.5f, 1.5f, 2.0f};
    {
        TensorSpec exps{"blk.1.ffn_gate_exps.weight", {64, 4, 3}, hy4::GGML_TYPE_Q4_0_ROCMFP4_FAST_ID, {}};
        const size_t slice_blocks = 4 * 2;
        exps.data.resize(3 * slice_blocks * sizeof(hy4::block_rocmfp4_fast_hy4), 0);
        for (int e = 0; e < 3; ++e) {
            for (size_t bi = 0; bi < slice_blocks; ++bi) {
                hy4::block_rocmfp4_fast_hy4 b{};
                for (int j = 0; j < 16; ++j) b.qs[j] = (uint8_t)(((e + j) & 15) | (((bi + j) & 15) << 4));
                b.e = 0x40;  // 1.0f
                std::memcpy(exps.data.data() + (e * slice_blocks + bi) * sizeof(b), &b, sizeof(b));
            }
        }
        t2.push_back(std::move(exps));
        TensorSpec es{"blk.1.ffn_gate_exps.scale", {3}, hy4::GGML_TYPE_F32_ID, {}};
        for (float v : exp_scales) wb_f32(es.data, v);
        t2.push_back(std::move(es));
    }
    {
        TensorSpec outw{"output.weight", {64, 16}, hy4::GGML_TYPE_Q8_0_ROCMFPX_ID, {}};
        outw.data.resize(16 * 2 * sizeof(hy4::block_rocmfp8_hy4), 0);
        t2.push_back(std::move(outw));
        TensorSpec outs{"output.scale", {1}, hy4::GGML_TYPE_F32_ID, {}};
        wb_f32(outs.data, 0.5f);
        t2.push_back(std::move(outs));
    }
    CHECK(write_gguf_file(s2, {}, 0, t2, 32));

    // Discovery tests (dir, shard 1, shard 2)
    CHECK(hy4::is_gguf_path(dir.string()));
    CHECK(hy4::is_gguf_path(s1.string()));
    std::vector<std::string> found;
    std::string err;
    CHECK(hy4::discover_gguf_shards(dir.string(), found, err));
    CHECK(found.size() == 2 && found[0] == s1.string() && found[1] == s2.string());
    CHECK(hy4::discover_gguf_shards(s2.string(), found, err));
    CHECK(found.size() == 2 && found[0] == s1.string() && found[1] == s2.string());

    // Load model index + manifest
    hy4::GgufModelIndex idx;
    CHECK(hy4::open_hy4_gguf_model(dir.string(), idx, err));
    if (!err.empty()) std::fprintf(stderr, "open_hy4_gguf_model err: %s\n", err.c_str());
    CHECK(idx.architecture == "hy_v4_flash");
    CHECK(idx.cfg.n_layers == 2 && idx.cfg.hidden == 64 && idx.cfg.vocab == 16);
    CHECK(idx.cfg.n_experts == 3 && idx.cfg.top_k == 2);
    CHECK_NEAR(idx.cfg.routed_scale, 3.5f, 0.0f);
    CHECK(idx.cfg.heads_sparse == 32 && idx.cfg.heads_swa == 64);
    CHECK(idx.cfg.is_swa.size() == 2 && idx.cfg.is_swa[0] == 0 && idx.cfg.is_swa[1] == 1);
    CHECK(idx.has_engram_meta && idx.engram_meta.pad_id == 2 && idx.engram_meta.n_mod == 4);
    CHECK(idx.has_engram_table && idx.engram_table_rows == kEngramRows && idx.engram_table_dim == 96);

    // Mapped tensor names & companion .scale binding
    const auto* qa = idx.find_mapped("model.layers.0.self_attn.q_a_proj.weight");
    CHECK(qa != nullptr && qa->ggml_type == hy4::GGML_TYPE_Q8_0_ROCMFPX_ID);
    CHECK(qa && qa->has_scale && qa->scale_count == 1 && qa->tensor_scale == 0.125f);

    const auto* lm = idx.find_mapped("lm_head.weight");
    CHECK(lm != nullptr && lm->shard_idx == 1 && lm->has_scale && lm->tensor_scale == 0.5f);

    const auto* ex = idx.find_mapped("model.layers.1.mlp.experts.gate_proj.weight");
    CHECK(ex != nullptr && ex->shard_idx == 1 && ex->ggml_type == hy4::GGML_TYPE_Q4_0_ROCMFP4_FAST_ID);
    CHECK(ex && ex->has_scale && ex->scale_count == 3);
    if (ex) {
        std::vector<float> sv;
        CHECK(hy4::read_gguf_scale_values(idx, *ex, sv, err));
        CHECK(sv.size() == 3 && sv[0] == 0.5f && sv[1] == 1.5f && sv[2] == 2.0f);
        // 3D expert slicing + dequant check
        uint64_t off2 = 0, len2 = 0;
        CHECK(hy4::gguf_expert_slice(*ex, 2, off2, len2, err));
        CHECK(len2 == 4 * 2 * sizeof(hy4::block_rocmfp4_fast_hy4));
        std::vector<uint8_t> sbuf((size_t)len2);
        CHECK(hy4::read_gguf_range(idx.shard_paths[ex->shard_idx], off2, sbuf.data(), sbuf.size(), err));
        float row0[64];
        CHECK(hy4::dequant_rocmfp4_fast_row(sbuf.data(), row0, 64, sv[2]));
        CHECK(row0[0] == (float)hy4::rocmfp4_decode_nibble_hy4(2) * 1.0f * 2.0f);
        CHECK(row0[1] == (float)hy4::rocmfp4_decode_nibble_hy4(3) * 1.0f * 2.0f);
        // Out-of-range expert must fail closed
        CHECK(!hy4::gguf_expert_slice(*ex, 3, off2, len2, err));
    }

    hy4::Manifest man;
    hy4::fill_manifest_from_gguf(idx, man);
    CHECK(man.is_gguf && man.shard_paths.size() == 2);
    CHECK(man.T.count("model.embed_tokens.weight") == 1);
    CHECK(man.T.count("model.layers.0.self_attn.q_a_proj.weight") == 1);
    CHECK(man.T.count("model.layers.1.mlp.experts.gate_proj.weight") == 1);
    CHECK(man.T.count("lm_head.weight") == 1);

    // Inline Q4_0 EngramIO test (includes rows straddling 4 KiB boundary + LRU hit + out-of-bounds rejection)
    {
        hy4::EngramIO eio;
        CHECK(eio.open_gguf(idx.shard_paths[idx.engram_table_shard_idx],
                            idx.engram_table_file_offset, idx.engram_table_rows, 32, 4, 1, err));
        CHECK(eio.is_open() && eio.is_gguf_q4() && eio.gguf_num_rows() == kEngramRows);

        const uint64_t rids[6] = {0, 1, 75, 76, 99, 75};  // 75->76 straddles 4096 B, 75 repeats for LRU hit
        uint8_t got_raw[6 * hy4::ENGRAM_Q4_0_ROW_BYTES]{};
        CHECK(eio.fetch_q4_0_raw(rids, 6, got_raw, err));
        for (int i = 0; i < 6; ++i) {
            const uint8_t* exp_row = engram_table.data() + rids[i] * hy4::ENGRAM_Q4_0_ROW_BYTES;
            CHECK(std::memcmp(got_raw + i * hy4::ENGRAM_Q4_0_ROW_BYTES, exp_row, hy4::ENGRAM_Q4_0_ROW_BYTES) == 0);
        }
        const hy4::EngramStats st = eio.stats();
        CHECK(st.lookups == 6 && st.lru_hits == 0);  // first batch inserts after misses
        // Second fetch hits LRU cache
        CHECK(eio.fetch_q4_0_raw(rids, 6, got_raw, err));
        CHECK(eio.stats().lru_hits == 6);

        // Exact FP32 dequant parity (0-ULP)
        float got_f32[6 * hy4::ENGRAM_ROW_DIM]{};
        CHECK(eio.fetch_q4_0_f32(rids, 6, got_f32, err));
        for (int i = 0; i < 6; ++i) {
            float exp_f32[hy4::ENGRAM_ROW_DIM];
            CHECK(hy4::dequant_q4_0_row(engram_table.data() + rids[i] * hy4::ENGRAM_Q4_0_ROW_BYTES, exp_f32, hy4::ENGRAM_ROW_DIM));
            CHECK(std::memcmp(got_f32 + i * hy4::ENGRAM_ROW_DIM, exp_f32, sizeof(exp_f32)) == 0);
        }

        // Seamless 100-byte fetch_raw conversion parity
        uint8_t got_q8[2 * hy4::ENGRAM_ROW_BYTES]{};
        CHECK(eio.fetch_raw(rids, 2, got_q8, err));
        for (int i = 0; i < 2; ++i) {
            float sc = 0.0f;
            std::memcpy(&sc, got_q8 + i * hy4::ENGRAM_ROW_BYTES, 4);
            for (int d = 0; d < hy4::ENGRAM_ROW_DIM; ++d) {
                const float recon = (float)(int8_t)got_q8[i * hy4::ENGRAM_ROW_BYTES + 4 + d] * sc;
                CHECK_NEAR(recon, got_f32[i * hy4::ENGRAM_ROW_DIM + d], sc * 1.01f + 1e-6f);
            }
        }

        // Out-of-range row id must fail closed
        const uint64_t bad_id = kEngramRows;
        CHECK(!eio.fetch_q4_0_raw(&bad_id, 1, got_raw, err));
        eio.close();
        CHECK(!eio.is_open());

        // Table extending past EOF must fail closed
        CHECK(!eio.open_gguf(idx.shard_paths[idx.engram_table_shard_idx],
                             idx.engram_table_file_offset, kEngramRows + 1000, 0, 1, 1, err));
    }
}

// ------------------------------------------------------------------ 3. Malformed / Fail-Closed Tests
static void test_malformed_rejection(const fs::path& dir) {
    fs::create_directories(dir);
    std::string err;
    hy4::GgufModelIndex idx;

    std::vector<uint8_t> good_kv;
    wb_kv_str(good_kv, "general.architecture", "hy_v4_flash");
    wb_kv_u32(good_kv, "hy_v4_flash.block_count", 1);
    wb_kv_u32(good_kv, "hy_v4_flash.embedding_length", 32);
    wb_kv_u32(good_kv, "hy_v4_flash.vocab_size", 8);

    // Bad magic
    {
        const fs::path p = dir / "bad_magic.gguf";
        CHECK(write_gguf_file(p, good_kv, 4, {}, 32, 3, 0xDEADBEEFu));
        CHECK(!hy4::open_hy4_gguf_model(p.string(), idx, err));
    }
    // Wrong version (v2)
    {
        const fs::path p = dir / "bad_ver.gguf";
        CHECK(write_gguf_file(p, good_kv, 4, {}, 32, 2));
        CHECK(!hy4::open_hy4_gguf_model(p.string(), idx, err));
    }
    // Unknown quant type (999)
    {
        const fs::path p = dir / "bad_type.gguf";
        std::vector<TensorSpec> ts{TensorSpec{"blk.0.attn_q_a.weight", {32, 4}, 999, std::vector<uint8_t>(64, 0)}};
        CHECK(write_gguf_file(p, good_kv, 4, ts));
        CHECK(!hy4::open_hy4_gguf_model(p.string(), idx, err));
    }
    // Truncated file
    {
        const fs::path p = dir / "trunc.gguf";
        std::ofstream out(p, std::ios::binary | std::ios::trunc);
        const uint8_t tiny[10] = {'G', 'G', 'U', 'F', 3, 0, 0, 0, 1, 0};
        out.write(reinterpret_cast<const char*>(tiny), sizeof(tiny));
        out.close();
        CHECK(!hy4::open_hy4_gguf_model(p.string(), idx, err));
    }
    // Wrong architecture
    {
        std::vector<uint8_t> bad_kv;
        wb_kv_str(bad_kv, "general.architecture", "llama");
        const fs::path p = dir / "bad_arch.gguf";
        CHECK(write_gguf_file(p, bad_kv, 1, {}));
        CHECK(!hy4::open_hy4_gguf_model(p.string(), idx, err));
    }
    // Missing shard 2 of 2
    {
        const fs::path sd = dir / "missing_shard";
        fs::create_directories(sd);
        const fs::path p1 = sd / "m-00001-of-00002.gguf";
        CHECK(write_gguf_file(p1, good_kv, 4, {}));
        std::vector<std::string> found;
        CHECK(!hy4::discover_gguf_shards(p1.string(), found, err));
        CHECK(!hy4::discover_gguf_shards(sd.string(), found, err));
    }
    // Duplicate tensor across shards
    {
        const fs::path sd = dir / "dup_tensor";
        fs::create_directories(sd);
        std::vector<TensorSpec> ts{TensorSpec{"output_norm.weight", {32}, hy4::GGML_TYPE_F32_ID, std::vector<uint8_t>(128, 0)}};
        CHECK(write_gguf_file(sd / "d-00001-of-00002.gguf", good_kv, 4, ts));
        CHECK(write_gguf_file(sd / "d-00002-of-00002.gguf", {}, 0, ts));
        CHECK(!hy4::open_hy4_gguf_model(sd.string(), idx, err));
    }
    // Non-F32 companion .scale tensor
    {
        const fs::path p = dir / "bad_scale_type.gguf";
        std::vector<TensorSpec> ts{
            TensorSpec{"output.weight", {32, 4}, hy4::GGML_TYPE_Q8_0_ROCMFPX_ID, std::vector<uint8_t>(4 * 33, 0)},
            TensorSpec{"output.scale", {1}, hy4::GGML_TYPE_F16_ID, std::vector<uint8_t>(2, 0)},
        };
        CHECK(write_gguf_file(p, good_kv, 4, ts));
        CHECK(!hy4::open_hy4_gguf_model(p.string(), idx, err));
    }
    // Mismatched .scale element count on 3D expert tensor
    {
        const fs::path p = dir / "bad_scale_count.gguf";
        std::vector<TensorSpec> ts{
            TensorSpec{"blk.0.ffn_gate_exps.weight", {32, 2, 3}, hy4::GGML_TYPE_Q4_0_ROCMFP4_FAST_ID, std::vector<uint8_t>(3 * 2 * 17, 0)},
            TensorSpec{"blk.0.ffn_gate_exps.scale", {2}, hy4::GGML_TYPE_F32_ID, std::vector<uint8_t>(8, 0)},
        };
        CHECK(write_gguf_file(p, good_kv, 4, ts));
        CHECK(!hy4::open_hy4_gguf_model(p.string(), idx, err));
    }
    // Tensor byte span beyond EOF
    {
        const fs::path p = dir / "tensor_oob.gguf";
        std::vector<TensorSpec> ts{TensorSpec{"output_norm.weight", {32}, hy4::GGML_TYPE_F32_ID, std::vector<uint8_t>(128, 0)}};
        CHECK(write_gguf_file(p, good_kv, 4, ts));
        const uint64_t fsz = (uint64_t)fs::file_size(p);
        fs::resize_file(p, fsz - 16);
        CHECK(!hy4::open_hy4_gguf_model(p.string(), idx, err));
    }
    // Bad per_layer_token_embd.weight dim[0] != 96
    {
        const fs::path p = dir / "bad_ple_dim.gguf";
        std::vector<TensorSpec> ts{
            TensorSpec{"per_layer_token_embd.weight", {64, 4}, hy4::GGML_TYPE_Q4_0_ID, std::vector<uint8_t>(4 * 2 * 18, 0)},
        };
        CHECK(write_gguf_file(p, good_kv, 4, ts));
        CHECK(!hy4::open_hy4_gguf_model(p.string(), idx, err));
    }
    // Orphan companion .scale tensor with no matching weight
    {
        const fs::path p = dir / "orphan_scale.gguf";
        std::vector<TensorSpec> ts{
            TensorSpec{"blk.0.attn_q_a.scale", {1}, hy4::GGML_TYPE_F32_ID, std::vector<uint8_t>(4, 0)},
        };
        CHECK(write_gguf_file(p, good_kv, 4, ts));
        CHECK(!hy4::open_hy4_gguf_model(p.string(), idx, err));
    }
}

static void test_real_1926_tensor_mapping() {
    // Exact 1926 tensor inventory matching Hy4-flash-Q4_0_STRIXFAST (1380 weights + 546 scales = 1926).
    const int sparse_arr[] = {0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41};
    const int engram_arr[] = {1, 11, 21, 31};
    auto in_list = [](int v, const int* arr, size_t n) {
        for (size_t i = 0; i < n; ++i) if (arr[i] == v) return true;
        return false;
    };

    std::vector<std::string> all_names;
    all_names.reserve(1926);
    std::vector<std::string> scales;
    scales.reserve(546);

    auto add_w = [&](const std::string& n, bool has_scale) {
        all_names.push_back(n);
        if (has_scale) {
            const std::string sn = n.substr(0, n.size() - 7) + ".scale";
            all_names.push_back(sn);
            scales.push_back(sn);
        }
    };

    add_w("token_embd.weight", false);
    add_w("output.weight", true);
    all_names.push_back("output_norm.weight");
    all_names.push_back("output_hc_fn.weight");
    all_names.push_back("output_hc_scale.weight");
    all_names.push_back("output_hc_base.weight");
    all_names.push_back("per_layer_token_embd.weight");

    for (int l = 0; l < 42; ++l) {
        const std::string b = "blk." + std::to_string(l) + ".";
        all_names.push_back(b + "attn_norm.weight");
        all_names.push_back(b + "post_attention_norm.weight");
        all_names.push_back(b + "ffn_norm.weight");
        all_names.push_back(b + "post_ffw_norm.weight");
        add_w(b + "attn_q_a.weight", true);
        all_names.push_back(b + "attn_q_a_norm.weight");
        add_w(b + "attn_q_b.weight", true);
        add_w(b + "attn_kv_a_mqa.weight", true);
        all_names.push_back(b + "attn_kv_a_norm.weight");
        all_names.push_back(b + "attn_k_b.weight");
        all_names.push_back(b + "attn_v_b.weight");
        add_w(b + "attn_output.weight", true);
        add_w(b + "attn_gate.weight", true);
        all_names.push_back(b + "attn_sinks.weight");
        all_names.push_back(b + "hc_attn_fn.weight");
        all_names.push_back(b + "hc_attn_scale.weight");
        all_names.push_back(b + "hc_attn_base.weight");
        all_names.push_back(b + "hc_ffn_fn.weight");
        all_names.push_back(b + "hc_ffn_scale.weight");
        all_names.push_back(b + "hc_ffn_base.weight");
        if (l == 0) {
            add_w(b + "ffn_gate.weight", true);
            add_w(b + "ffn_up.weight", true);
            add_w(b + "ffn_down.weight", true);
        } else {
            all_names.push_back(b + "ffn_gate_inp.weight");
            all_names.push_back(b + "exp_probs_b.bias");
            add_w(b + "ffn_gate_shexp.weight", true);
            add_w(b + "ffn_up_shexp.weight", true);
            add_w(b + "ffn_down_shexp.weight", true);
            add_w(b + "ffn_routed_up.weight", true);
            add_w(b + "ffn_routed_down.weight", true);
            add_w(b + "ffn_gate_exps.weight", true);
            add_w(b + "ffn_up_exps.weight", true);
            add_w(b + "ffn_down_exps.weight", true);
        }
        if (in_list(l, sparse_arr, sizeof(sparse_arr) / sizeof(sparse_arr[0]))) {
            all_names.push_back(b + "indexer.attn_k.weight");
            all_names.push_back(b + "indexer.k_norm.weight");
            all_names.push_back(b + "indexer.attn_q_b.weight");
            all_names.push_back(b + "indexer.proj.weight");
            all_names.push_back(b + "indexer_compressor_ape.weight");
            all_names.push_back(b + "indexer_compressor_gate.weight");
            all_names.push_back(b + "indexer_compressor_norm.weight");
            all_names.push_back(b + "indexer_compressor_value.weight");
        }
        if (in_list(l, engram_arr, sizeof(engram_arr) / sizeof(engram_arr[0]))) {
            all_names.push_back(b + "engram_gate.weight");
            all_names.push_back(b + "engram_hc_scale.weight");
            add_w(b + "engram_kv.weight", true);
            all_names.push_back(b + "engram_kv_b.weight");
            all_names.push_back(b + "engram_lookup_norm.weight");
            all_names.push_back(b + "engram_pre_gamma.weight");
        }
    }

    CHECK(all_names.size() == 1926);
    CHECK(scales.size() == 546);

    std::unordered_map<std::string, int> raw_set;
    for (const auto& n : all_names) raw_set[n] = 1;
    std::unordered_map<std::string, int> mapped_set;
    for (const auto& n : all_names) {
        if (hy4::ends_with_scale_suffix(n)) {
            CHECK(raw_set.count(hy4::scale_to_weight_name(n)) == 1);
            continue;
        }
        const std::string mn = hy4::map_hy4_gguf_tensor_name(n);
        if (n != "per_layer_token_embd.weight") CHECK(mn != n);
        CHECK(mapped_set.count(mn) == 0);
        mapped_set[mn] = 1;
    }
    CHECK(mapped_set.size() == 1380);

    // Build exact expected set of canonical hy4_graph.hip.h names
    std::vector<std::string> expected{
        "model.embed_tokens.weight", "lm_head.weight", "model.norm.weight",
        "model.hc_head.hc_head_fn", "model.hc_head.hc_head_scale", "model.hc_head.hc_head_base",
        "per_layer_token_embd.weight",
    };
    for (int l = 0; l < 42; ++l) {
        const std::string pf = "model.layers." + std::to_string(l) + ".";
        expected.push_back(pf + "input_layernorm.weight");
        expected.push_back(pf + "self_attn.post_proj_norm.weight");
        expected.push_back(pf + "post_attention_layernorm.weight");
        expected.push_back(pf + (l == 0 ? "mlp.post_fc2_norm.weight" : "mlp.combine_output_norm.weight"));
        expected.push_back(pf + "self_attn.q_a_proj.weight");
        expected.push_back(pf + "self_attn.q_a_layernorm.weight");
        expected.push_back(pf + "self_attn.q_b_proj.weight");
        expected.push_back(pf + "self_attn.kv_a_proj_with_mqa.weight");
        expected.push_back(pf + "self_attn.kv_a_layernorm.weight");
        expected.push_back(pf + "self_attn.k_b_proj.weight");
        expected.push_back(pf + "self_attn.v_b_proj.weight");
        expected.push_back(pf + "self_attn.o_proj.weight");
        expected.push_back(pf + "self_attn.linear_gate.weight");
        expected.push_back(pf + "self_attn.learnable_sink_param");
        expected.push_back(pf + "hc_attn_layer.hc_pre.hc_fn");
        expected.push_back(pf + "hc_attn_layer.hc_pre.hc_scale");
        expected.push_back(pf + "hc_attn_layer.hc_pre.hc_base");
        expected.push_back(pf + "hc_mlp_layer.hc_pre.hc_fn");
        expected.push_back(pf + "hc_mlp_layer.hc_pre.hc_scale");
        expected.push_back(pf + "hc_mlp_layer.hc_pre.hc_base");
        if (l == 0) {
            expected.push_back(pf + "mlp.gate_proj.weight");
            expected.push_back(pf + "mlp.up_proj.weight");
            expected.push_back(pf + "mlp.down_proj.weight");
        } else {
            expected.push_back(pf + "mlp.gate.weight");
            expected.push_back(pf + "mlp.gate.e_score_correction_bias");
            expected.push_back(pf + "mlp.shared_experts.gate_proj.weight");
            expected.push_back(pf + "mlp.shared_experts.up_proj.weight");
            expected.push_back(pf + "mlp.shared_experts.down_proj.weight");
            expected.push_back(pf + "mlp.routed_expert_up_proj.weight");
            expected.push_back(pf + "mlp.routed_expert_down_proj.weight");
            expected.push_back(pf + "mlp.experts.gate_proj.weight");
            expected.push_back(pf + "mlp.experts.up_proj.weight");
            expected.push_back(pf + "mlp.experts.down_proj.weight");
        }
        if (in_list(l, sparse_arr, sizeof(sparse_arr) / sizeof(sparse_arr[0]))) {
            const std::string cp = pf + "self_attn.compressed_indexer.";
            expected.push_back(cp + "token_key_projection.weight");
            expected.push_back(cp + "token_key_norm.weight");
            expected.push_back(cp + "key_value_projection.weight");
            expected.push_back(cp + "key_gate_projection.weight");
            expected.push_back(cp + "intra_group_ape");
            expected.push_back(cp + "key_norm.weight");
            expected.push_back(cp + "query_projection.weight");
            expected.push_back(cp + "head_weight_projection.weight");
        }
        if (in_list(l, engram_arr, sizeof(engram_arr) / sizeof(engram_arr[0]))) {
            const std::string ep = pf + "engram_layer.";
            expected.push_back(ep + "egate");
            expected.push_back(ep + "unified_per_hc_scales");
            expected.push_back(ep + "kv_proj.weight");
            expected.push_back(ep + "kv_proj.bias");
            expected.push_back(ep + "lookup_per_head_norms.weight");
            expected.push_back(ep + "unified_pre_gamma");
        }
    }
    CHECK(expected.size() == 1380);
    for (const auto& en : expected) CHECK(mapped_set.count(en) == 1);
}

static void test_layout_plan_block32_moe_and_overflow() {
    // 1. plan_gguf_layout upgrades hc_*_fn from Q8_0_ROCMFPX (103) to F32, separates 3D experts & excludes PLE table
    hy4::GgufModelIndex gx;
    gx.cfg.n_layers = 2;
    gx.cfg.hidden = 32;
    gx.cfg.vocab = 4;
    gx.shard_paths.push_back("dummy.gguf");
    auto add_te = [&](const std::string& gn, std::vector<uint64_t> dims, uint32_t gt, uint64_t bytes) {
        hy4::GgufTensorEntry te;
        te.gguf_name = gn;
        te.mapped_name = hy4::map_hy4_gguf_tensor_name(gn);
        te.dims = std::move(dims);
        te.ggml_type = gt;
        te.fmt = hy4::ggml_type_to_hy4_fmt(gt);
        te.bytes = bytes;
        gx.tensors[gn] = te;
    };
    add_te("output_hc_fn.weight", {32, 4}, hy4::GGML_TYPE_Q8_0_ROCMFPX_ID, 4 * 33);
    add_te("blk.1.ffn_gate_exps.weight", {32, 32, 2}, hy4::GGML_TYPE_Q4_0_ROCMFP4_FAST_ID, 2 * 32 * 17);
    add_te("per_layer_token_embd.weight", {96, 8}, hy4::GGML_TYPE_Q4_0_ID, 8 * 54);

    hy4::Manifest m;
    hy4::GgufLayoutPlan plan;
    hy4::plan_gguf_layout(gx, m, plan);
    const auto& hc = m.T.at("model.hc_head.hc_head_fn");
    CHECK(hc.fmt == hy4::HY4_FMT_F32);
    CHECK(hc.bytes == 32 * 4 * sizeof(float));
    CHECK(plan.trunk_bytes == 4096);
    CHECK(plan.expert_bytes == 4096);
    CHECK(plan.trunk_names.size() == 1);
    CHECK(plan.expert_names.size() == 1);

    // 2. gguf_dequant_block32 bit-exact match with dequant_row_gguf
    {
        uint8_t blk_q4[18];
        blk_q4[0] = 0x00u; blk_q4[1] = 0x38u;  // fp16 0.5
        for (int j = 0; j < 16; ++j) blk_q4[2 + j] = (uint8_t)((j & 15) | (((15 - j) & 15) << 4));
        float a[32], b[32];
        hy4::gguf_dequant_block32(hy4::HY4_FMT_Q4_0, blk_q4, a);
        CHECK(hy4::dequant_row_gguf(hy4::GGML_TYPE_Q4_0_ID, blk_q4, b, 32, 1.0f));
        for (int i = 0; i < 32; ++i) CHECK(std::memcmp(&a[i], &b[i], 4) == 0);

        uint8_t blk_q8[34];
        blk_q8[0] = 0x00u; blk_q8[1] = 0x34u;  // fp16 0.25
        for (int j = 0; j < 32; ++j) blk_q8[2 + j] = (uint8_t)(int8_t)(j - 16);
        hy4::gguf_dequant_block32(hy4::HY4_FMT_Q8_0, blk_q8, a);
        CHECK(hy4::dequant_row_gguf(hy4::GGML_TYPE_Q8_0_ID, blk_q8, b, 32, 1.0f));
        for (int i = 0; i < 32; ++i) CHECK(std::memcmp(&a[i], &b[i], 4) == 0);

        uint8_t blk_fp4[17];
        for (int j = 0; j < 16; ++j) blk_fp4[j] = (uint8_t)((j & 15) | (((j * 3 + 1) & 15) << 4));
        blk_fp4[16] = 0x3Cu;
        hy4::gguf_dequant_block32(hy4::HY4_FMT_ROCMFP4_FAST, blk_fp4, a);
        CHECK(hy4::dequant_row_gguf(hy4::GGML_TYPE_Q4_0_ROCMFP4_FAST_ID, blk_fp4, b, 32, 1.0f));
        for (int i = 0; i < 32; ++i) CHECK(std::memcmp(&a[i], &b[i], 4) == 0);

        uint8_t blk_fp8[33];
        for (int j = 0; j < 32; ++j) blk_fp8[j] = (uint8_t)(int8_t)(j * 3 - 40);
        blk_fp8[32] = 0x38u;
        hy4::gguf_dequant_block32(hy4::HY4_FMT_Q8_0_ROCMFPX, blk_fp8, a);
        CHECK(hy4::dequant_row_gguf(hy4::GGML_TYPE_Q8_0_ROCMFPX_ID, blk_fp8, b, 32, 1.0f));
        for (int i = 0; i < 32; ++i) CHECK(std::memcmp(&a[i], &b[i], 4) == 0);
    }

    // 3. gguf_moe_eval_pair_ref with 3D ROCmFP4_FAST (101) + per-expert scales
    {
        constexpr int D = 32, E = 2;
        std::vector<uint8_t> g(E * D * 17, 0), u(E * D * 17, 0), dn(E * D * 17, 0);
        for (int e = 0; e < E; ++e) {
            for (int r = 0; r < D; ++r) {
                uint8_t* gb = g.data() + ((e * D + r) * 17);
                uint8_t* ub = u.data() + ((e * D + r) * 17);
                uint8_t* db = dn.data() + ((e * D + r) * 17);
                for (int j = 0; j < 16; ++j) {
                    gb[j] = (uint8_t)((e == 1 ? 0x11 : 0x22));  // codebook[1]=1, [2]=2
                    ub[j] = 0x11;
                    db[j] = 0x11;
                }
                gb[16] = ub[16] = db[16] = 0x40u;  // ue4m3(0x40) = 1.0
            }
        }
        CHECK_NEAR(hy4::ue4m3_to_f32_rocmfpx(0x40u), 1.0f, 0.0f);
        const float gs[2] = {0.5f, 0.25f};
        const float us[2] = {2.0f, 1.0f};
        const float ds[2] = {1.5f, 0.5f};
        float z[D], out[D] = {};
        for (int i = 0; i < D; ++i) z[i] = 0.1f;
        CHECK(hy4::gguf_moe_eval_pair_ref(
            hy4::GGML_TYPE_Q4_0_ROCMFP4_FAST_ID, g.data(), gs,
            hy4::GGML_TYPE_Q4_0_ROCMFP4_FAST_ID, u.data(), us,
            hy4::GGML_TYPE_Q4_0_ROCMFP4_FAST_ID, dn.data(), ds,
            D, 1, z, 2.0f, out, 10.0f));
        // For expert 1: every g_row = 32 * 0.1 * 1.0 * 0.25 = 0.8; u_row = 32 * 0.1 * 1.0 * 1.0 = 3.2
        const float gv = 32.0f * 0.1f * 0.25f;
        const float uv = 32.0f * 0.1f * 1.0f;
        const float hv = (gv / (1.0f + std::exp(-gv))) * uv;
        const float yv = 32.0f * hv * 0.5f;
        const float exp_val = 2.0f * yv;
        for (int i = 0; i < D; ++i) CHECK_NEAR(out[i], exp_val, 1e-4f);
    }

    // 4. Overflow guard in EngramIO::fetch_q4_0_f32 (also verify fetch_raw fails closed)
    {
        hy4::EngramIO eio;
        std::string err;
        float dummy_f = 0.0f;
        uint8_t dummy_u = 0;
        const size_t huge_n = std::numeric_limits<size_t>::max() / 10u;
        CHECK(!eio.fetch_q4_0_f32(nullptr, huge_n, &dummy_f, err));
        CHECK(err.find("overflow") != std::string::npos);
        err.clear();
        CHECK(!eio.fetch_raw(nullptr, huge_n, &dummy_u, err));
    }
}

static void test_dfly2_92_tensor_map_and_layout(const fs::path& dir) {
    // 1. Verify all 92 hy_v4_next_dfly tensor mappings (12 global + 5 * 16 per-block)
    constexpr uint64_t H = 3072, FF = 9216, NH = 32, QL = 1024, KL = 512, NOPE = 192, VH = 256, KVL = 576, QKH = 256;
    struct DflySpec { std::string gn; std::string mn; std::vector<uint64_t> dims; uint32_t gt; };
    std::vector<DflySpec> specs = {
        {"output_norm.weight", "model.dfly_layers.final_norm.weight", {H}, hy4::GGML_TYPE_F32_ID},
        {"dfly_fusion_eh.weight", "model.dfly_layers.mtp_fusion.eh_proj.weight", {2 * H, H}, hy4::GGML_TYPE_Q8_0_ID},
        {"dfly_fusion_enorm.weight", "model.dfly_layers.mtp_fusion.enorm.weight", {H}, hy4::GGML_TYPE_F32_ID},
        {"dfly_fusion_hnorm.weight", "model.dfly_layers.mtp_fusion.hnorm.weight", {H}, hy4::GGML_TYPE_F32_ID},
        {"dfly_fusion_gate.weight", "model.dfly_layers.mtp_fusion.gate", {H}, hy4::GGML_TYPE_F32_ID},
        {"dfly_correction_down.weight", "model.dfly_layers.hidden_correction.down_proj.weight", {H, H}, hy4::GGML_TYPE_Q8_0_ID},
        {"dfly_correction_gate.weight", "model.dfly_layers.hidden_correction.gate_proj.weight", {2 * H, H}, hy4::GGML_TYPE_Q8_0_ID},
        {"dfly_correction_up.weight", "model.dfly_layers.hidden_correction.up_proj.weight", {2 * H, H}, hy4::GGML_TYPE_Q8_0_ID},
        {"dfly_correction_enorm.weight", "model.dfly_layers.hidden_correction.embed_norm.weight", {H}, hy4::GGML_TYPE_F32_ID},
        {"dfly_correction_hnorm.weight", "model.dfly_layers.hidden_correction.hidden_norm.weight", {H}, hy4::GGML_TYPE_F32_ID},
        {"dfly_confidence.weight", "model.dfly_layers.confidence_head.proj.weight", {H, 1}, hy4::GGML_TYPE_F32_ID},
        {"dfly_confidence.bias", "model.dfly_layers.confidence_head.proj.bias", {1}, hy4::GGML_TYPE_F32_ID},
    };
    for (int l = 0; l < 5; ++l) {
        const std::string gp = "blk." + std::to_string(l) + ".";
        const std::string mp = "model.dfly_layers." + std::to_string(l) + ".";
        specs.push_back({gp + "attn_norm.weight", mp + "input_layernorm.weight", {H}, hy4::GGML_TYPE_F32_ID});
        specs.push_back({gp + "post_attention_norm.weight", mp + "self_attn.post_proj_norm.weight", {H}, hy4::GGML_TYPE_F32_ID});
        specs.push_back({gp + "ffn_norm.weight", mp + "post_attention_layernorm.weight", {H}, hy4::GGML_TYPE_F32_ID});
        specs.push_back({gp + "ffn_gate.weight", mp + "mlp.gate_proj.weight", {H, FF}, hy4::GGML_TYPE_Q8_0_ID});
        specs.push_back({gp + "ffn_up.weight", mp + "mlp.up_proj.weight", {H, FF}, hy4::GGML_TYPE_Q8_0_ID});
        specs.push_back({gp + "ffn_down.weight", mp + "mlp.down_proj.weight", {FF, H}, hy4::GGML_TYPE_Q8_0_ID});
        specs.push_back({gp + "attn_q_a.weight", mp + "self_attn.q_a_proj.weight", {H, QL}, hy4::GGML_TYPE_Q8_0_ID});
        specs.push_back({gp + "attn_q_a_norm.weight", mp + "self_attn.q_a_layernorm.weight", {QL}, hy4::GGML_TYPE_F32_ID});
        specs.push_back({gp + "attn_q_b.weight", mp + "self_attn.q_b_proj.weight", {QL, NH * QKH}, hy4::GGML_TYPE_Q8_0_ID});
        specs.push_back({gp + "attn_kv_a_mqa.weight", mp + "self_attn.kv_a_proj_with_mqa.weight", {H, KVL}, hy4::GGML_TYPE_Q8_0_ID});
        specs.push_back({gp + "attn_kv_a_norm.weight", mp + "self_attn.kv_a_layernorm.weight", {KL}, hy4::GGML_TYPE_F32_ID});
        specs.push_back({gp + "attn_k_b.weight", mp + "self_attn.k_b_proj.weight", {NOPE, KL, NH}, hy4::GGML_TYPE_Q8_0_ID});
        specs.push_back({gp + "attn_v_b.weight", mp + "self_attn.v_b_proj.weight", {KL, VH, NH}, hy4::GGML_TYPE_Q8_0_ID});
        specs.push_back({gp + "attn_output.weight", mp + "self_attn.o_proj.weight", {NH * VH, H}, hy4::GGML_TYPE_Q8_0_ID});
        specs.push_back({gp + "attn_gate.weight", mp + "self_attn.linear_gate.weight", {H, NH * VH}, hy4::GGML_TYPE_Q8_0_ID});
        specs.push_back({gp + "attn_sinks.weight", mp + "self_attn.learnable_sink_param", {NH}, hy4::GGML_TYPE_F32_ID});
    }
    CHECK(specs.size() == 92u);

    hy4::GgufModelIndex gx;
    gx.is_dfly = true;
    gx.architecture = "hy_v4_next_dfly";
    gx.dfly_cfg.target_kv_layers = {25, 29, 33, 37, 41};
    gx.dfly_cfg.target_index_layers = {25, 29, 33, 37, 41};
    for (const auto& s : specs) {
        const std::string mapped = hy4::map_hy4_dfly_gguf_tensor_name(s.gn);
        CHECK(mapped == s.mn);
        CHECK(mapped.rfind("model.dfly_layers.", 0) == 0);
        CHECK(mapped.find("kv_b_proj") == std::string::npos);
        uint64_t bytes = 0;
        CHECK(hy4::gguf_hy4_tensor_bytes(s.gt, s.dims.data(), s.dims.size(), bytes));
        hy4::GgufTensorEntry te;
        te.gguf_name = s.gn;
        te.mapped_name = mapped;
        te.dims = s.dims;
        te.ggml_type = s.gt;
        te.fmt = hy4::ggml_type_to_hy4_fmt(s.gt);
        te.bytes = bytes;
        gx.tensors[s.gn] = te;
        gx.by_mapped_name[mapped] = s.gn;
    }
    CHECK(gx.tensors.size() == 92u);
    CHECK(gx.by_mapped_name.size() == 92u);

    std::vector<std::pair<std::string, hy4::TInfo>> planned;
    uint64_t total_bytes = 0;
    std::string err;
    CHECK(hy4::plan_hy4_dfly_gguf_layout(gx, planned, total_bytes, err));
    CHECK(planned.size() == 92u);
    CHECK(total_bytes > 800ull * 1000ull * 1000ull);
    CHECK((total_bytes & 4095ull) == 0ull);
    for (const auto& kv : planned) {
        CHECK(kv.second.in_dfly);
        CHECK((kv.second.off & 4095ull) == 0ull);
        if (kv.first == "blk.0.attn_k_b.weight") {
            CHECK(kv.second.shape.size() == 3u && kv.second.shape[0] == 32 && kv.second.shape[1] == 512 && kv.second.shape[2] == 192);
        }
        if (kv.first == "blk.0.attn_v_b.weight") {
            CHECK(kv.second.shape.size() == 3u && kv.second.shape[0] == 32 && kv.second.shape[1] == 256 && kv.second.shape[2] == 512);
        }
    }

    // 2. Negative controls on plan_hy4_dfly_gguf_layout
    {
        hy4::GgufModelIndex bad = gx;
        bad.tensors.erase("blk.4.attn_v_b.weight");
        CHECK(!hy4::plan_hy4_dfly_gguf_layout(bad, planned, total_bytes, err));
        CHECK(err.find("blk.4.attn_v_b.weight") != std::string::npos);

        bad = gx;
        bad.tensors["blk.0.attn_k_b.weight"].dims = {128, 512, 32};
        CHECK(!hy4::plan_hy4_dfly_gguf_layout(bad, planned, total_bytes, err));
        CHECK(err.find("shape mismatch") != std::string::npos);

        bad = gx;
        bad.tensors["blk.0.attn_norm.weight"].ggml_type = hy4::GGML_TYPE_Q8_0_ID;
        bad.tensors["blk.0.attn_norm.weight"].fmt = hy4::HY4_FMT_Q8_0;
        CHECK(!hy4::plan_hy4_dfly_gguf_layout(bad, planned, total_bytes, err));
        CHECK(err.find("must be F32") != std::string::npos);

        bad = gx;
        bad.tensors["blk.0.ffn_gate.weight"].ggml_type = hy4::GGML_TYPE_F32_ID;
        bad.tensors["blk.0.ffn_gate.weight"].fmt = hy4::HY4_FMT_F32;
        CHECK(!hy4::plan_hy4_dfly_gguf_layout(bad, planned, total_bytes, err));
        CHECK(err.find("unsupported linear tensor fmt") != std::string::npos);

        bad = gx;
        bad.is_dfly = false;
        CHECK(!hy4::plan_hy4_dfly_gguf_layout(bad, planned, total_bytes, err));
    }

    // 3. Synthetic on-disk hy_v4_next_dfly GGUF v3 header parse + metadata negative controls
    fs::create_directories(dir);
    auto kv_bool = [](std::vector<uint8_t>& b, const std::string& k, bool v) {
        wb_str(b, k);
        wb_u32(b, hy4::gguf_detail::GV_BOOL);
        wb_u8(b, v ? 1u : 0u);
    };
    auto make_dfly_kvs = [&](const std::string& rope_layout, const std::string& mtp_fusion,
                             uint32_t block_size, uint32_t block_count,
                             const std::vector<int32_t>& target_kv, bool has_conf, bool causal) {
        std::vector<uint8_t> kv;
        wb_kv_str(kv, "general.architecture", "hy_v4_next_dfly");
        wb_kv_u32(kv, "hy_v4_next_dfly.schema_version", 1);
        wb_kv_u32(kv, "hy_v4_next_dfly.block_size", block_size);
        wb_kv_u32(kv, "hy_v4_next_dfly.block_count", block_count);
        wb_kv_u32(kv, "hy_v4_next_dfly.embedding_length", 3072);
        wb_kv_u32(kv, "hy_v4_next_dfly.feed_forward_length", 9216);
        wb_kv_u32(kv, "hy_v4_next_dfly.attention.head_count", 32);
        wb_kv_u32(kv, "hy_v4_next_dfly.attention.head_count_kv", 1);
        wb_kv_u32(kv, "hy_v4_next_dfly.attention.q_lora_rank", 1024);
        wb_kv_u32(kv, "hy_v4_next_dfly.attention.kv_lora_rank", 512);
        wb_kv_u32(kv, "hy_v4_next_dfly.attention.key_length", 576);
        wb_kv_u32(kv, "hy_v4_next_dfly.attention.value_length", 512);
        wb_kv_u32(kv, "hy_v4_next_dfly.attention.key_length_mla", 256);
        wb_kv_u32(kv, "hy_v4_next_dfly.attention.value_length_mla", 256);
        wb_kv_u32(kv, "hy_v4_next_dfly.rope.dimension_count", 64);
        wb_kv_f32(kv, "hy_v4_next_dfly.rope.freq_base", 10000000.0f);
        wb_kv_f32(kv, "hy_v4_next_dfly.attention.layer_norm_rms_epsilon", 1e-5f);
        wb_kv_arr_i32(kv, "hy_v4_next_dfly.target_kv_layers", target_kv);
        wb_kv_arr_i32(kv, "hy_v4_next_dfly.target_index_layers", target_kv);
        wb_kv_u32(kv, "hy_v4_next_dfly.target_index_top_k", 2048);
        wb_kv_u32(kv, "hy_v4_next_dfly.hidden_correction_length", 3072);
        kv_bool(kv, "hy_v4_next_dfly.has_confidence_head", has_conf);
        kv_bool(kv, "hy_v4_next_dfly.attention.causal", causal);
        wb_kv_str(kv, "hy_v4_next_dfly.mtp_fusion", mtp_fusion);
        wb_kv_str(kv, "hy_v4_next_dfly.rope_layout", rope_layout);
        wb_kv_u32(kv, "tokenizer.ggml.mask_token_id", 120009);
        return kv;
    };
    auto write_dfly_file = [&](const fs::path& fp, const std::vector<uint8_t>& kvs) {
        std::vector<TensorSpec> ts;
        ts.push_back({"dfly_confidence.bias", {1}, hy4::GGML_TYPE_F32_ID, std::vector<uint8_t>(4, 0)});
        ts.push_back({"blk.0.attn_k_b.weight", {32, 1, 1}, hy4::GGML_TYPE_Q8_0_ID, std::vector<uint8_t>(34, 0)});
        CHECK(write_gguf_file(fp, kvs, 26, ts));
    };
    const fs::path good_p = dir / "dfly_ok.gguf";
    write_dfly_file(good_p, make_dfly_kvs("norm_adjacent", "slot0", 8, 5, {25, 29, 33, 37, 41}, true, true));
    hy4::GgufModelIndex parsed;
    CHECK(hy4::open_hy4_gguf_model(good_p.string(), parsed, err));
    CHECK(parsed.is_dfly);
    CHECK(parsed.dfly_cfg.block_size == 8);
    CHECK(parsed.dfly_cfg.block_count == 5);
    CHECK(parsed.dfly_cfg.mask_token_id == 120009);
    CHECK(parsed.dfly_cfg.target_kv_layers == (std::vector<int>{25, 29, 33, 37, 41}));
    CHECK(parsed.find_mapped("model.dfly_layers.confidence_head.proj.bias") != nullptr);
    CHECK(parsed.find_mapped("model.dfly_layers.0.self_attn.k_b_proj.weight") != nullptr);

    const fs::path bad_rope = dir / "dfly_bad_rope.gguf";
    write_dfly_file(bad_rope, make_dfly_kvs("split_half", "slot0", 8, 5, {25, 29, 33, 37, 41}, true, true));
    CHECK(!hy4::open_hy4_gguf_model(bad_rope.string(), parsed, err));

    const fs::path bad_bs = dir / "dfly_bad_bs.gguf";
    write_dfly_file(bad_bs, make_dfly_kvs("norm_adjacent", "slot0", 12, 5, {25, 29, 33, 37, 41}, true, true));
    CHECK(!hy4::open_hy4_gguf_model(bad_bs.string(), parsed, err));

    const fs::path bad_layers = dir / "dfly_bad_layers.gguf";
    write_dfly_file(bad_layers, make_dfly_kvs("norm_adjacent", "slot0", 8, 5, {1, 2, 3, 4, 5}, true, true));
    CHECK(!hy4::open_hy4_gguf_model(bad_layers.string(), parsed, err));

    const fs::path bad_conf = dir / "dfly_bad_conf.gguf";
    write_dfly_file(bad_conf, make_dfly_kvs("norm_adjacent", "slot0", 8, 5, {25, 29, 33, 37, 41}, false, true));
    CHECK(!hy4::open_hy4_gguf_model(bad_conf.string(), parsed, err));

    const fs::path bad_causal = dir / "dfly_bad_causal.gguf";
    write_dfly_file(bad_causal, make_dfly_kvs("norm_adjacent", "slot0", 8, 5, {25, 29, 33, 37, 41}, true, false));
    CHECK(!hy4::open_hy4_gguf_model(bad_causal.string(), parsed, err));
}

static void test_dfly2_b6_88_tensor_map_and_layout(const fs::path& dir) {
    // 1. Verify all 88 hy4_angelspec_draft tensor mappings (5 global + 17 hidden_correction + 3 * 22 per-layer)
    constexpr uint64_t H = 3072, NH = 32, QL = 1024, KL = 512, NOPE = 192, VH = 256, KVL = 576, QKH = 256;
    constexpr uint64_t E = 128, MOE_D = 1536, ROUTED_D = 1536, HC_D = 3072, BLK_W = 16;
    struct B6Spec { std::string gn; std::string mn; std::vector<uint64_t> dims; uint32_t gt; };
    std::vector<B6Spec> specs = {
        {"output_norm.weight", "model.dfly_b6.final_norm.weight", {H}, hy4::GGML_TYPE_F32_ID},
        {"dfly_fusion_eh.weight", "model.dfly_b6.mtp_fusion.eh_proj.weight", {2 * H, H}, hy4::GGML_TYPE_Q8_0_ID},
        {"dfly_fusion_enorm.weight", "model.dfly_b6.mtp_fusion.enorm.weight", {H}, hy4::GGML_TYPE_F32_ID},
        {"dfly_fusion_hnorm.weight", "model.dfly_b6.mtp_fusion.hnorm.weight", {H}, hy4::GGML_TYPE_F32_ID},
        {"dfly_fusion_gate.weight", "model.dfly_b6.mtp_fusion.gate", {H}, hy4::GGML_TYPE_F32_ID},
        {"dfly_correction_down.weight", "model.dfly_b6.hidden_correction.down_proj.weight", {HC_D, H}, hy4::GGML_TYPE_Q8_0_ID},
        {"dfly_correction_enorm.weight", "model.dfly_b6.hidden_correction.embed_norm.weight", {H}, hy4::GGML_TYPE_F32_ID},
        {"dfly_correction_gate.weight", "model.dfly_b6.hidden_correction.gate_proj.weight", {2 * H, HC_D}, hy4::GGML_TYPE_Q8_0_ID},
        {"dfly_correction_hnorm.weight", "model.dfly_b6.hidden_correction.hidden_norm.weight", {H}, hy4::GGML_TYPE_F32_ID},
        {"dfly_correction_up.weight", "model.dfly_b6.hidden_correction.up_proj.weight", {2 * H, HC_D}, hy4::GGML_TYPE_Q8_0_ID},
        {"dfly_correction_attn_block_gate.weight", "model.dfly_b6.hidden_correction.attention.block_gate.weight", {2 * H, NH}, hy4::GGML_TYPE_Q8_0_ID},
        {"dfly_correction_attn_block_gate.bias", "model.dfly_b6.hidden_correction.attention.block_gate_bias", {BLK_W, NH}, hy4::GGML_TYPE_F32_ID},
        {"dfly_correction_attn_block_rel.bias", "model.dfly_b6.hidden_correction.attention.block_rel_bias", {BLK_W, NH}, hy4::GGML_TYPE_F32_ID},
        {"dfly_correction_attn_block_sink.weight", "model.dfly_b6.hidden_correction.attention.block_sink", {NH}, hy4::GGML_TYPE_F32_ID},
        {"dfly_correction_attn_kv_a_norm.weight", "model.dfly_b6.hidden_correction.attention.kv_a_layernorm.weight", {KL}, hy4::GGML_TYPE_F32_ID},
        {"dfly_correction_attn_kv_b.weight", "model.dfly_b6.hidden_correction.attention.kv_b_proj.weight", {KL, NH * (NOPE + VH)}, hy4::GGML_TYPE_Q8_0_ID},
        {"dfly_correction_attn_kv_in.weight", "model.dfly_b6.hidden_correction.attention.kv_in.weight", {2 * H, KVL}, hy4::GGML_TYPE_Q8_0_ID},
        {"dfly_correction_attn_sinks.weight", "model.dfly_b6.hidden_correction.attention.learnable_sink_param", {NH}, hy4::GGML_TYPE_F32_ID},
        {"dfly_correction_attn_output.weight", "model.dfly_b6.hidden_correction.attention.o_proj.weight", {NH * VH, H}, hy4::GGML_TYPE_Q8_0_ID},
        {"dfly_correction_attn_q_a_norm.weight", "model.dfly_b6.hidden_correction.attention.q_a_layernorm.weight", {QL}, hy4::GGML_TYPE_F32_ID},
        {"dfly_correction_attn_q_b.weight", "model.dfly_b6.hidden_correction.attention.q_b_proj.weight", {QL, NH * QKH}, hy4::GGML_TYPE_Q8_0_ID},
        {"dfly_correction_attn_q_in.weight", "model.dfly_b6.hidden_correction.attention.q_in.weight", {2 * H, QL}, hy4::GGML_TYPE_Q8_0_ID},
    };
    for (int l = 0; l < 3; ++l) {
        const std::string gp = "blk." + std::to_string(l) + ".";
        const std::string mp = "model.dfly_b6." + std::to_string(l) + ".";
        specs.push_back({gp + "attn_norm.weight", mp + "input_layernorm.weight", {H}, hy4::GGML_TYPE_F32_ID});
        specs.push_back({gp + "ffn_norm.weight", mp + "post_attention_layernorm.weight", {H}, hy4::GGML_TYPE_F32_ID});
        specs.push_back({gp + "post_attention_norm.weight", mp + "self_attn.post_proj_norm.weight", {H}, hy4::GGML_TYPE_F32_ID});
        specs.push_back({gp + "post_ffw_norm.weight", mp + "mlp.combine_output_norm.weight", {H}, hy4::GGML_TYPE_F32_ID});
        specs.push_back({gp + "attn_q_a.weight", mp + "self_attn.q_a_proj.weight", {H, QL}, hy4::GGML_TYPE_Q8_0_ID});
        specs.push_back({gp + "attn_q_a_norm.weight", mp + "self_attn.q_a_layernorm.weight", {QL}, hy4::GGML_TYPE_F32_ID});
        specs.push_back({gp + "attn_q_b.weight", mp + "self_attn.q_b_proj.weight", {QL, NH * QKH}, hy4::GGML_TYPE_Q8_0_ID});
        specs.push_back({gp + "attn_kv_a_mqa.weight", mp + "self_attn.kv_a_proj_with_mqa.weight", {H, KVL}, hy4::GGML_TYPE_Q8_0_ID});
        specs.push_back({gp + "attn_kv_a_norm.weight", mp + "self_attn.kv_a_layernorm.weight", {KL}, hy4::GGML_TYPE_F32_ID});
        specs.push_back({gp + "attn_kv_b.weight", mp + "self_attn.kv_b_proj.weight", {KL, NH * (NOPE + VH)}, hy4::GGML_TYPE_Q8_0_ID});
        specs.push_back({gp + "attn_gate.weight", mp + "self_attn.linear_gate.weight", {H, NH * VH}, hy4::GGML_TYPE_Q8_0_ID});
        specs.push_back({gp + "attn_output.weight", mp + "self_attn.o_proj.weight", {NH * VH, H}, hy4::GGML_TYPE_Q8_0_ID});
        specs.push_back({gp + "attn_sinks.weight", mp + "self_attn.learnable_sink_param", {NH}, hy4::GGML_TYPE_F32_ID});
        specs.push_back({gp + "exp_probs_b.bias", mp + "mlp.expert_bias", {E}, hy4::GGML_TYPE_F32_ID});
        specs.push_back({gp + "ffn_gate_inp.weight", mp + "mlp.gate.weight", {H, E}, hy4::GGML_TYPE_F32_ID});
        specs.push_back({gp + "ffn_gate_up_exps.weight", mp + "mlp.experts.gate_up_proj", {ROUTED_D, 2 * MOE_D, E}, hy4::GGML_TYPE_Q8_0_ID});
        specs.push_back({gp + "ffn_down_exps.weight", mp + "mlp.experts.down_proj", {MOE_D, ROUTED_D, E}, hy4::GGML_TYPE_Q8_0_ID});
        specs.push_back({gp + "ffn_routed_down.weight", mp + "mlp.routed_expert_down_proj.weight", {H, ROUTED_D}, hy4::GGML_TYPE_Q8_0_ID});
        specs.push_back({gp + "ffn_routed_up.weight", mp + "mlp.routed_expert_up_proj.weight", {ROUTED_D, H}, hy4::GGML_TYPE_Q8_0_ID});
        specs.push_back({gp + "ffn_down_shexp.weight", mp + "mlp.shared_experts.down_proj.weight", {MOE_D, H}, hy4::GGML_TYPE_Q8_0_ID});
        specs.push_back({gp + "ffn_gate_shexp.weight", mp + "mlp.shared_experts.gate_proj.weight", {H, MOE_D}, hy4::GGML_TYPE_Q8_0_ID});
        specs.push_back({gp + "ffn_up_shexp.weight", mp + "mlp.shared_experts.up_proj.weight", {H, MOE_D}, hy4::GGML_TYPE_Q8_0_ID});
    }
    CHECK(specs.size() == 88u);

    hy4::GgufModelIndex gx;
    gx.is_dfly = true;
    gx.architecture = "hy4_angelspec_draft";
    gx.dfly_cfg.is_b6 = true;
    gx.dfly_cfg.block_size = 6;
    gx.dfly_cfg.block_count = 3;
    gx.dfly_cfg.hidden = (int)H;
    gx.dfly_cfg.hidden_corr_len = (int)HC_D;
    gx.dfly_cfg.heads = (int)NH;
    gx.dfly_cfg.heads_kv = 1;
    gx.dfly_cfg.q_lora = (int)QL;
    gx.dfly_cfg.kv_lora = (int)KL;
    gx.dfly_cfg.key_len = (int)KVL;
    gx.dfly_cfg.value_len = (int)KL;
    gx.dfly_cfg.qk_head = (int)QKH;
    gx.dfly_cfg.v_head = (int)VH;
    gx.dfly_cfg.qk_rope = 64;
    gx.dfly_cfg.draft_mlp_type = "moe";
    gx.dfly_cfg.expert_count = (int)E;
    gx.dfly_cfg.expert_used_count = 3;
    gx.dfly_cfg.moe_intermediate_size = (int)MOE_D;
    gx.dfly_cfg.routed_expert_hidden_size = (int)ROUTED_D;
    gx.dfly_cfg.num_shared_experts = 1;
    gx.dfly_cfg.route_norm = true;
    gx.dfly_cfg.router_scaling_factor = 3.998f;
    gx.dfly_cfg.swiglu_limit = 10.0f;
    gx.dfly_cfg.sandwich_norm = true;
    gx.dfly_cfg.target_layer_ids = {32, 36, 40};
    gx.dfly_cfg.target_kv_layers = {33, 37, 41};
    gx.dfly_cfg.target_index_layers = {33, 37, 41};
    gx.dfly_cfg.attentive_correction = true;
    gx.dfly_cfg.attentive_correction_block_mode = "gated";
    gx.dfly_cfg.attentive_correction_block_kv_in = "hidden_embed";

    int n_f32 = 0, n_q8 = 0;
    for (const auto& s : specs) {
        const std::string mapped = hy4::map_hy4_dfly_b6_gguf_tensor_name(s.gn);
        CHECK(mapped == s.mn);
        CHECK(mapped.rfind("model.dfly_b6.", 0) == 0);
        // Coexistence invariant: zero overlap with P2a namespace (model.dfly_layers.*)
        CHECK(mapped.rfind("model.dfly_layers.", 0) != 0);
        uint64_t bytes = 0;
        CHECK(hy4::gguf_hy4_tensor_bytes(s.gt, s.dims.data(), s.dims.size(), bytes));
        if (s.gt == hy4::GGML_TYPE_F32_ID) ++n_f32;
        else if (s.gt == hy4::GGML_TYPE_Q8_0_ID) ++n_q8;
        hy4::GgufTensorEntry te;
        te.gguf_name = s.gn;
        te.mapped_name = mapped;
        te.dims = s.dims;
        te.ggml_type = s.gt;
        te.fmt = hy4::ggml_type_to_hy4_fmt(s.gt);
        te.bytes = bytes;
        gx.tensors[s.gn] = te;
        gx.by_mapped_name[mapped] = s.gn;
    }
    CHECK(n_f32 == 39);
    CHECK(n_q8 == 49);
    CHECK(gx.tensors.size() == 88u);
    CHECK(gx.by_mapped_name.size() == 88u);

    std::vector<std::pair<std::string, hy4::TInfo>> planned;
    uint64_t total_bytes = 0;
    std::string err;
    CHECK(hy4::plan_hy4_dfly_b6_gguf_layout(gx, planned, total_bytes, err));
    CHECK(planned.size() == 88u);
    // ~3.09 GiB total (3,318 MB raw + 4 KiB alignment)
    CHECK(total_bytes > 3ull * 1000ull * 1000ull * 1000ull);
    CHECK((total_bytes & 4095ull) == 0ull);
    for (const auto& kv : planned) {
        CHECK(kv.second.in_dfly);
        CHECK((kv.second.off & 4095ull) == 0ull);
        if (kv.first == "blk.0.ffn_gate_up_exps.weight") {
            CHECK(kv.second.shape.size() == 3u && kv.second.shape[0] == 128 && kv.second.shape[1] == 3072 && kv.second.shape[2] == 1536);
        }
        if (kv.first == "blk.0.ffn_down_exps.weight") {
            CHECK(kv.second.shape.size() == 3u && kv.second.shape[0] == 128 && kv.second.shape[1] == 1536 && kv.second.shape[2] == 1536);
        }
    }

    // 2. Negative controls on plan_hy4_dfly_b6_gguf_layout & P2a/P2b planner separation
    {
        hy4::GgufModelIndex bad = gx;
        bad.tensors.erase("blk.2.ffn_gate_up_exps.weight");
        CHECK(!hy4::plan_hy4_dfly_b6_gguf_layout(bad, planned, total_bytes, err));
        CHECK(err.find("blk.2.ffn_gate_up_exps.weight") != std::string::npos);

        bad = gx;
        bad.tensors["blk.0.ffn_gate_up_exps.weight"].dims = {1024, 3072, 128};
        CHECK(!hy4::plan_hy4_dfly_b6_gguf_layout(bad, planned, total_bytes, err));
        CHECK(err.find("shape mismatch") != std::string::npos);

        bad = gx;
        bad.tensors["blk.0.ffn_gate_inp.weight"].ggml_type = hy4::GGML_TYPE_Q8_0_ID;
        bad.tensors["blk.0.ffn_gate_inp.weight"].fmt = hy4::HY4_FMT_Q8_0;
        CHECK(!hy4::plan_hy4_dfly_b6_gguf_layout(bad, planned, total_bytes, err));
        CHECK(err.find("must be F32") != std::string::npos);

        bad = gx;
        bad.tensors["blk.0.attn_q_a.weight"].ggml_type = hy4::GGML_TYPE_F32_ID;
        bad.tensors["blk.0.attn_q_a.weight"].fmt = hy4::HY4_FMT_F32;
        CHECK(!hy4::plan_hy4_dfly_b6_gguf_layout(bad, planned, total_bytes, err));
        CHECK(err.find("unsupported linear tensor fmt") != std::string::npos);

        bad = gx;
        bad.dfly_cfg.is_b6 = false;
        CHECK(!hy4::plan_hy4_dfly_b6_gguf_layout(bad, planned, total_bytes, err));

        // Passing P2b index to P2a planner must fail cleanly
        CHECK(!hy4::plan_hy4_dfly_gguf_layout(gx, planned, total_bytes, err));
    }

    // 3. Synthetic on-disk hy4_angelspec_draft GGUF v3 header parse + metadata negative controls
    fs::create_directories(dir);
    auto kv_bool = [](std::vector<uint8_t>& b, const std::string& k, bool v) {
        wb_str(b, k);
        wb_u32(b, hy4::gguf_detail::GV_BOOL);
        wb_u8(b, v ? 1u : 0u);
    };
    auto kv_i32 = [](std::vector<uint8_t>& b, const std::string& k, int32_t v) {
        wb_str(b, k);
        wb_u32(b, hy4::gguf_detail::GV_INT32);
        wb_u32(b, (uint32_t)v);
    };
    auto make_b6_kvs = [&](uint32_t block_count, const std::string& mlp_type,
                           uint32_t n_exp, bool route_norm, float rscale, float slim,
                           bool sandwich_norm, const std::vector<int32_t>& t_hid,
                           const std::vector<int32_t>& t_kv,
                           const std::string& ac_mode, const std::string& ac_kvin) {
        std::vector<uint8_t> kv;
        const std::string p = "hy4_angelspec_draft.";
        wb_kv_str(kv, "general.architecture", "hy4_angelspec_draft");
        wb_kv_u32(kv, p + "schema_version", 1);
        wb_kv_u32(kv, p + "block_size", 6);
        wb_kv_u32(kv, p + "block_count", block_count);
        wb_kv_u32(kv, p + "vocab_size", 120832);
        wb_kv_u32(kv, p + "embedding_length", 3072);
        wb_kv_u32(kv, p + "feed_forward_length", 14336);
        wb_kv_u32(kv, p + "attention.head_count", 32);
        wb_kv_u32(kv, p + "attention.head_count_kv", 1);
        wb_kv_u32(kv, p + "attention.q_lora_rank", 1024);
        wb_kv_u32(kv, p + "attention.kv_lora_rank", 512);
        wb_kv_u32(kv, p + "attention.key_length", 576);
        wb_kv_u32(kv, p + "attention.value_length", 512);
        wb_kv_u32(kv, p + "attention.key_length_mla", 256);
        wb_kv_u32(kv, p + "attention.value_length_mla", 256);
        wb_kv_u32(kv, p + "rope.dimension_count", 64);
        wb_kv_f32(kv, p + "rope.freq_base", 10000000.0f);
        wb_kv_f32(kv, p + "attention.layer_norm_rms_epsilon", 1e-5f);
        kv_bool(kv, p + "attention.gated_mla", true);
        kv_bool(kv, p + "attention.learnable_sink", true);
        kv_bool(kv, p + "attention.post_proj_norm", true);
        kv_bool(kv, p + "attention.causal", true);
        wb_kv_str(kv, p + "draft_mlp_type", mlp_type);
        wb_kv_u32(kv, p + "expert_count", n_exp);
        wb_kv_u32(kv, p + "expert_used_count", 3);
        wb_kv_u32(kv, p + "expert_feed_forward_length", 1536);
        wb_kv_u32(kv, p + "routed_expert_hidden_size", 1536);
        wb_kv_u32(kv, p + "expert_shared_count", 1);
        kv_bool(kv, p + "route_norm", route_norm);
        wb_kv_f32(kv, p + "router_scaling_factor", rscale);
        wb_kv_f32(kv, p + "swiglu_limit", slim);
        kv_bool(kv, p + "sandwich_norm", sandwich_norm);
        wb_kv_arr_i32(kv, p + "target_layer_ids", t_hid);
        wb_kv_arr_i32(kv, p + "target_kv_layers", t_kv);
        wb_kv_arr_i32(kv, p + "target_index_layers", t_kv);
        wb_kv_u32(kv, p + "target_index_top_k", 2048);
        wb_kv_arr_i32(kv, p + "rope.mrope_section", {12, 10, 10});
        wb_kv_str(kv, p + "mtp_fusion", "slot0");
        kv_bool(kv, p + "enable_hidden_correction", true);
        wb_kv_u32(kv, p + "hidden_correction_length", 3072);
        kv_bool(kv, p + "attentive_correction", true);
        kv_i32(kv, p + "attentive_correction_source_layer", -1);
        kv_bool(kv, p + "attentive_correction_block_keys", true);
        wb_kv_str(kv, p + "attentive_correction_block_mode", ac_mode);
        wb_kv_str(kv, p + "attentive_correction_block_kv_in", ac_kvin);
        kv_bool(kv, p + "has_confidence_head", false);
        wb_kv_str(kv, p + "rope_layout", "norm_adjacent");
        wb_kv_u32(kv, "tokenizer.ggml.mask_token_id", 120009);
        return kv;
    };
    auto write_b6_file = [&](const fs::path& fp, const std::vector<uint8_t>& kvs, uint64_t n_kv) {
        std::vector<TensorSpec> ts;
        ts.push_back({"dfly_correction_attn_block_sink.weight", {32}, hy4::GGML_TYPE_F32_ID, std::vector<uint8_t>(128, 0)});
        ts.push_back({"blk.0.ffn_gate_up_exps.weight", {32, 2, 2}, hy4::GGML_TYPE_Q8_0_ID, std::vector<uint8_t>(34 * 4, 0)});
        CHECK(write_gguf_file(fp, kvs, n_kv, ts));
    };
    const fs::path good_p = dir / "dfly_b6_ok.gguf";
    write_b6_file(good_p, make_b6_kvs(3, "moe", 128, true, 3.998f, 10.0f, true, {32, 36, 40}, {33, 37, 41}, "gated", "hidden_embed"), 48);
    hy4::GgufModelIndex parsed;
    CHECK(hy4::open_hy4_gguf_model(good_p.string(), parsed, err));
    CHECK(parsed.is_dfly && parsed.dfly_cfg.is_b6);
    CHECK(parsed.dfly_cfg.block_size == 6 && parsed.dfly_cfg.block_count == 3);
    CHECK(parsed.dfly_cfg.expert_count == 128 && parsed.dfly_cfg.expert_used_count == 3);
    CHECK(std::fabs(parsed.dfly_cfg.router_scaling_factor - 3.998f) < 1e-4f);
    CHECK(std::fabs(parsed.dfly_cfg.swiglu_limit - 10.0f) < 1e-4f);
    CHECK(parsed.dfly_cfg.target_layer_ids == (std::vector<int>{32, 36, 40}));
    CHECK(parsed.dfly_cfg.target_kv_layers == (std::vector<int>{33, 37, 41}));
    CHECK(parsed.dfly_cfg.attentive_correction_block_mode == "gated");
    CHECK(parsed.dfly_cfg.attentive_correction_block_kv_in == "hidden_embed");
    CHECK(parsed.find_mapped("model.dfly_b6.hidden_correction.attention.block_sink") != nullptr);
    CHECK(parsed.find_mapped("model.dfly_b6.0.mlp.experts.gate_up_proj") != nullptr);

    // Negative controls on metadata parsing
    struct BadCase { const char* name; std::vector<uint8_t> kvs; };
    std::vector<BadCase> bad_cases = {
        {"bad_bc", make_b6_kvs(5, "moe", 128, true, 3.998f, 10.0f, true, {32, 36, 40}, {33, 37, 41}, "gated", "hidden_embed")},
        {"bad_mlp", make_b6_kvs(3, "dense", 128, true, 3.998f, 10.0f, true, {32, 36, 40}, {33, 37, 41}, "gated", "hidden_embed")},
        {"bad_exp", make_b6_kvs(3, "moe", 64, true, 3.998f, 10.0f, true, {32, 36, 40}, {33, 37, 41}, "gated", "hidden_embed")},
        {"bad_rnorm", make_b6_kvs(3, "moe", 128, false, 3.998f, 10.0f, true, {32, 36, 40}, {33, 37, 41}, "gated", "hidden_embed")},
        {"bad_rscale", make_b6_kvs(3, "moe", 128, true, -1.0f, 10.0f, true, {32, 36, 40}, {33, 37, 41}, "gated", "hidden_embed")},
        {"bad_slim", make_b6_kvs(3, "moe", 128, true, 3.998f, 0.0f, true, {32, 36, 40}, {33, 37, 41}, "gated", "hidden_embed")},
        {"bad_snorm", make_b6_kvs(3, "moe", 128, true, 3.998f, 10.0f, false, {32, 36, 40}, {33, 37, 41}, "gated", "hidden_embed")},
        {"bad_thid", make_b6_kvs(3, "moe", 128, true, 3.998f, 10.0f, true, {33, 37, 41}, {33, 37, 41}, "gated", "hidden_embed")},
        {"bad_tkv", make_b6_kvs(3, "moe", 128, true, 3.998f, 10.0f, true, {32, 36, 40}, {25, 29, 33}, "gated", "hidden_embed")},
        {"bad_acmode", make_b6_kvs(3, "moe", 128, true, 3.998f, 10.0f, true, {32, 36, 40}, {33, 37, 41}, "linear", "hidden_embed")},
        {"bad_ackvin", make_b6_kvs(3, "moe", 128, true, 3.998f, 10.0f, true, {32, 36, 40}, {33, 37, 41}, "gated", "hidden")},
    };
    for (const auto& bc : bad_cases) {
        const fs::path bp = dir / (std::string("dfly_b6_") + bc.name + ".gguf");
        write_b6_file(bp, bc.kvs, 48);
        CHECK(!hy4::open_hy4_gguf_model(bp.string(), parsed, err));
    }

    // 4. Pure-host P2b MoE top-3 router (E=128, route_norm=true, router_scaling_factor=3.998) + clamped SwiGLU (10.0)
    {
        std::vector<float> logits(128, 0.0f), bias(128, 0.0f);
        logits[7] = 2.0f;
        logits[42] = 2.0f;  // exact tie with 7 -> lower index 7 must come first
        logits[100] = 1.5f;
        bias[5] = 0.45f;    // sigmoid(0)+0.45 = 0.95 > sigmoid(1.5)=0.817 -> expert 5 must beat 100
        int32_t idx[3] = {-1, -1, -1};
        float w[3] = {0.0f, 0.0f, 0.0f};
        CHECK(hy4::dfly_b6_route_topk_ref(logits.data(), bias.data(), 128, 3, true, 3.998f, idx, w));
        CHECK(idx[0] == 5 && idx[1] == 7 && idx[2] == 42);
        const float wsum = w[0] + w[1] + w[2];
        CHECK(std::fabs(wsum - 3.998f) < 1e-4f);  // catches STRATA_NEGCTL_HY4_DFLY_B6_BAD_ROUTE
        CHECK(std::fabs(hy4::dfly_b6_clamped_swiglu_ref(50.0f, 50.0f, 10.0f) - 100.0f) < 1e-5f);
        CHECK(std::fabs(hy4::dfly_b6_clamped_swiglu_ref(50.0f, -50.0f, 10.0f) + 100.0f) < 1e-5f);
        CHECK(std::fabs(hy4::dfly_b6_clamped_swiglu_ref(0.0f, 3.0f, 10.0f)) < 1e-6f);
    }

    // 5. P2b SpecCfg::K clamping (P0-4) and Tree-8 attentive_correction unique KV slot/chain (P1-1)
    {
        // B6 kmax=5 must clamp default K=7 down to 5; P2a kmax=7 keeps 7; lower bounds clamp to 1.
        CHECK(hy4::dfly_b6_effective_k(7, 5) == 5);   // catches STRATA_NEGCTL_HY4_DFLY_B6_NO_K_CLAMP
        CHECK(hy4::dfly_b6_effective_k(5, 5) == 5);
        CHECK(hy4::dfly_b6_effective_k(3, 5) == 3);
        CHECK(hy4::dfly_b6_effective_k(0, 5) == 1);
        CHECK(hy4::dfly_b6_effective_k(7, 7) == 7);
        CHECK(hy4::dfly_b6_effective_k(9, 7) == 7);

        // Tree with siblings at depth 1 (nodes 1 & 2 under root 0) and children at depth 2 (node 3 under 1, node 4 under 2).
        const int8_t parents[6] = {-1, 0, 0, 1, 2, 3};
        int32_t chain[9] = {};
        // Expanding root 0 (depth 1): slot 1, chain [0, 1]
        CHECK(hy4::dfly_b6_build_ac_chain(parents, 0, 1, chain, 9));
        CHECK(chain[0] == 0 && chain[1] == 1);
        // Expanding node 1 (depth 2): slot 2, chain [0, 1, 2]
        CHECK(hy4::dfly_b6_build_ac_chain(parents, 1, 2, chain, 9));
        CHECK(chain[0] == 0 && chain[1] == 1 && chain[2] == 2);
        const int32_t node1_write = chain[2];
        // Expanding sibling node 2 (depth 2): MUST get unique slot 3 (NOT 2) and chain [0, 1, 3]
        CHECK(hy4::dfly_b6_build_ac_chain(parents, 2, 2, chain, 9));
        CHECK(chain[0] == 0 && chain[1] == 1 && chain[2] == 3);
        const int32_t node2_write = chain[2];
        CHECK(node2_write != node1_write);  // catches STRATA_NEGCTL_HY4_DFLY_B6_TREE_KV_COLLIDE
        // Expanding node 3 (child of node 1, depth 3): MUST read [0, 1, 2, 4] (node 1's slot 2, NOT sibling slot 3)
        CHECK(hy4::dfly_b6_build_ac_chain(parents, 3, 3, chain, 9));
        CHECK(chain[0] == 0 && chain[1] == 1 && chain[2] == 2 && chain[3] == 4);
        // Expanding node 4 (child of node 2, depth 3): MUST read [0, 1, 3, 5] (node 2's slot 3, NOT sibling slot 2)
        CHECK(hy4::dfly_b6_build_ac_chain(parents, 4, 3, chain, 9));
        CHECK(chain[0] == 0 && chain[1] == 1 && chain[2] == 3 && chain[3] == 5);
        // Bounds/invalid parent checks
        CHECK(!hy4::dfly_b6_build_ac_chain(parents, 0, 0, chain, 9));
        CHECK(!hy4::dfly_b6_build_ac_chain(parents, 8, 1, chain, 9));
        CHECK(!hy4::dfly_b6_build_ac_chain(parents, 1, 1, chain, 9));  // depth mismatch
        CHECK(!hy4::dfly_b6_build_ac_chain(nullptr, 0, 1, chain, 9));
    }
}

int main() {
    test_ue4m3_and_codebook();
    test_codec_dequant_and_dot();
    test_real_1926_tensor_mapping();
    test_layout_plan_block32_moe_and_overflow();

    const fs::path tmp_root = fs::temp_directory_path() / ("hy4_gguf_test_" + std::to_string((unsigned long long)(uintptr_t)&g_failures));
    std::error_code ec;
    fs::remove_all(tmp_root, ec);
    test_multishard_and_inline_engram(tmp_root / "valid");
    test_dfly2_92_tensor_map_and_layout(tmp_root / "dfly");
    test_dfly2_b6_88_tensor_map_and_layout(tmp_root / "dfly_b6");
    test_malformed_rejection(tmp_root / "bad");
    fs::remove_all(tmp_root, ec);

    if (g_failures != 0) {
        std::fprintf(stderr, "test_hy4_gguf_loader: FAIL (%d failures)\n", g_failures);
        return 1;
    }
    std::puts("test_hy4_gguf_loader: PASS");
    return 0;
}
