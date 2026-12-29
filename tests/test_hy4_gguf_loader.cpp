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
}

int main() {
    test_ue4m3_and_codebook();
    test_codec_dequant_and_dot();

    const fs::path tmp_root = fs::temp_directory_path() / ("hy4_gguf_test_" + std::to_string((unsigned long long)(uintptr_t)&g_failures));
    std::error_code ec;
    fs::remove_all(tmp_root, ec);
    test_multishard_and_inline_engram(tmp_root / "valid");
    test_malformed_rejection(tmp_root / "bad");
    fs::remove_all(tmp_root, ec);

    if (g_failures != 0) {
        std::fprintf(stderr, "test_hy4_gguf_loader: FAIL (%d failures)\n", g_failures);
        return 1;
    }
    std::puts("test_hy4_gguf_loader: PASS");
    return 0;
}
