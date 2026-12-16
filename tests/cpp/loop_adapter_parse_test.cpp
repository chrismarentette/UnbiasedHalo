// tests/cpp/loop_adapter_parse_test.cpp - CPU-only unit test for loop_adapter safetensors & sidecar JSON hardening.
// Zero GPU execution: defines STRATA_LOOP_ADAPTER_CPU_ONLY and includes loop_adapter.cu directly.

#define STRATA_LOOP_ADAPTER_CPU_ONLY 1
#include "../../src/kernels/cuda/loop_adapter.cu"

#include <sys/resource.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool ok, const std::string& name, const std::string& detail = {}) {
    if (ok) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s%s%s\n", name.c_str(), detail.empty() ? "" : " — ", detail.c_str());
    }
}

struct TempDir {
    fs::path path;
    TempDir() {
        const auto ns = std::chrono::steady_clock::now().time_since_epoch().count();
        path = fs::temp_directory_path() / ("strata-loop-parse-test-" + std::to_string(ns));
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

void write_bytes(const fs::path& p, const void* data, size_t n) {
    std::ofstream f(p, std::ios::binary);
    f.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(n));
}

void write_text(const fs::path& p, const std::string& s) {
    write_bytes(p, s.data(), s.size());
}

void write_safetensors_raw(const fs::path& p, uint64_t claimed_hdr_len, const std::string& hdr,
                           const std::vector<uint8_t>& payload) {
    std::ofstream f(p, std::ios::binary);
    f.write(reinterpret_cast<const char*>(&claimed_hdr_len), 8);
    f.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    if (!payload.empty()) {
        f.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
    }
}

void write_safetensors(const fs::path& p, const std::string& hdr, const std::vector<uint8_t>& payload) {
    write_safetensors_raw(p, static_cast<uint64_t>(hdr.size()), hdr, payload);
}

long max_rss_kib() {
    struct rusage ru{};
    if (getrusage(RUSAGE_SELF, &ru) != 0) return -1;
    return ru.ru_maxrss;
}

void test_json_parser() {
    using strata::kernels::JsonVal;
    using strata::kernels::parse_json;

    // 1. Depth cap (kMaxDepth = 64): depth 64 succeeds, depth 65 and depth 10k fail without stack overflow.
    {
        std::string d64(64, '[');
        d64 += "1";
        d64 += std::string(64, ']');
        JsonVal v;
        check(parse_json(d64, v), "json_depth_64_ok");

        std::string d65(65, '[');
        d65 += "1";
        d65 += std::string(65, ']');
        check(!parse_json(d65, v), "json_depth_65_reject");

        std::string d10k(10000, '[');
        d10k += "1";
        d10k += std::string(10000, ']');
        check(!parse_json(d10k, v), "json_depth_10k_array_reject");

        std::string obj10k;
        for (int i = 0; i < 10000; ++i) obj10k += "{\"a\":";
        obj10k += "1";
        obj10k += std::string(10000, '}');
        check(!parse_json(obj10k, v), "json_depth_10k_obj_reject");
    }

    // 2. Strict numbers: no nan/inf/hex/overflow/leading-+/.
    {
        const char* bad_nums[] = {"NaN", "nan", "-nan", "Inf", "inf", "-inf", "infinity",
                                  "0x10", "-0x10", "0X1p4", "+1", ".5", "-", "1e999", "-1e999"};
        for (const char* s : bad_nums) {
            JsonVal v;
            check(!parse_json(s, v), std::string("json_reject_bad_num_") + s);
        }
        JsonVal v;
        check(parse_json("-42.5e1", v) && v.type == JsonVal::kNum && std::abs(v.num + 425.0) < 1e-9,
              "json_valid_neg_sci_num");
    }

    // 3. Trailing garbage check
    {
        const char* trailing[] = {"{\"a\":1} garbage", "[1,2] 3", "123abc", "true false", "null]"};
        for (const char* s : trailing) {
            JsonVal v;
            check(!parse_json(s, v), std::string("json_reject_trailing_") + s);
        }
        JsonVal v;
        check(parse_json("  {\"a\": 1}  \n\t ", v) && v.type == JsonVal::kObj, "json_trailing_ws_ok");
    }

    // 4. Duplicate keys in object
    {
        JsonVal v;
        check(!parse_json("{\"k\":1,\"k\":2}", v), "json_reject_duplicate_key");
    }

    // 5. \uXXXX decoding & malformed escape rejection
    {
        JsonVal v;
        check(parse_json("\"\\u0041\\u03B1\\uD83D\\uDE00\"", v) && v.type == JsonVal::kStr &&
                  v.str == "A\xCE\xB1\xF0\x9F\x98\x80",
              "json_decode_uXXXX_and_surrogate_pair");

        const char* bad_strs[] = {"\"\\u123\"", "\"\\uZZZZ\"", "\"\\uD800\"", "\"\\uDC00\"",
                                  "\"\\uD800\\u0041\"", "\"\\z\""};
        for (const char* s : bad_strs) {
            JsonVal sv;
            check(!parse_json(s, sv), std::string("json_reject_bad_escape_") + s);
        }
    }
}

void test_safetensors_malformed(const fs::path& dir) {
    using strata::kernels::HostTensor;
    using strata::kernels::load_safetensors_cpu;

    auto expect_fail = [&](const fs::path& p, const std::string& label) {
        std::map<std::string, HostTensor> out;
        std::string err;
        const bool ok = load_safetensors_cpu(p.string(), out, err);
        check(!ok && !err.empty(), label, err);
    };

    // hdr_len > fsize
    {
        const fs::path p = dir / "hdr_gt_fsize.safetensors";
        write_safetensors_raw(p, 1000000ULL, "{\"a\":1}", {});
        expect_fail(p, "st_hdr_len_gt_fsize");
    }

    // hdr_len huge (2^40)
    {
        const fs::path p = dir / "hdr_2p40.safetensors";
        write_safetensors_raw(p, 1ULL << 40, "{\"a\":1}", {});
        expect_fail(p, "st_hdr_len_2p40");
    }

    // hdr_len == 0
    {
        const fs::path p = dir / "hdr_zero.safetensors";
        write_safetensors_raw(p, 0ULL, "", {});
        expect_fail(p, "st_hdr_len_zero");
    }

    // truncated < 8 bytes
    {
        const fs::path p = dir / "short.safetensors";
        write_bytes(p, "abc", 3);
        expect_fail(p, "st_file_lt_8");
    }

    // depth-10k header inside safetensors
    {
        const fs::path p = dir / "depth10k.safetensors";
        std::string hdr = "{\"x\":";
        hdr += std::string(10000, '[');
        hdr += "1";
        hdr += std::string(10000, ']');
        hdr += "}";
        write_safetensors(p, hdr, {});
        expect_fail(p, "st_depth_10k_hdr");
    }

    // trailing garbage after JSON header
    {
        const fs::path p = dir / "hdr_trailing.safetensors";
        const std::string hdr = "{\"t\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}GARBAGE";
        write_safetensors(p, hdr, {0, 0, 0, 0});
        expect_fail(p, "st_hdr_trailing_garbage");
    }

    // off1 > fsize
    {
        const fs::path p = dir / "off1_gt_fsize.safetensors";
        const std::string hdr = "{\"t\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[0,16]}}";
        write_safetensors(p, hdr, {0, 0, 0, 0});  // only 4 payload bytes, claims 16
        expect_fail(p, "st_off1_gt_fsize");
    }

    // negative dim
    {
        const fs::path p = dir / "neg_dim.safetensors";
        const std::string hdr = "{\"t\":{\"dtype\":\"F32\",\"shape\":[-1,4],\"data_offsets\":[0,0]}}";
        write_safetensors(p, hdr, {});
        expect_fail(p, "st_neg_dim");
    }

    // 2^40 x 2^40 overflow
    {
        const fs::path p = dir / "overflow_2p40.safetensors";
        const std::string hdr =
            "{\"t\":{\"dtype\":\"F32\",\"shape\":[1099511627776,1099511627776],\"data_offsets\":[0,0]}}";
        write_safetensors(p, hdr, {});
        expect_fail(p, "st_shape_2p40_x_2p40_overflow");
    }

    // 2^30 * 2^30 * 2^30 __builtin_mul_overflow with valid dim bounds (< 2^31)
    {
        const fs::path p = dir / "overflow_2p30_3.safetensors";
        const std::string hdr =
            "{\"t\":{\"dtype\":\"F32\",\"shape\":[1073741824,1073741824,1073741824],\"data_offsets\":[0,0]}}";
        write_safetensors(p, hdr, {});
        expect_fail(p, "st_shape_2p30_cubed_mul_overflow");
    }

    // >8 dims
    {
        const fs::path p = dir / "gt8_dims.safetensors";
        const std::string hdr = "{\"t\":{\"dtype\":\"F32\",\"shape\":[1,1,1,1,1,1,1,1,1],\"data_offsets\":[0,4]}}";
        write_safetensors(p, hdr, {0, 0, 0, 0});
        expect_fail(p, "st_gt8_dims");
    }

    // non-string dtype
    {
        const fs::path p = dir / "non_str_dtype.safetensors";
        const std::string hdr = "{\"t\":{\"dtype\":32,\"shape\":[1],\"data_offsets\":[0,4]}}";
        write_safetensors(p, hdr, {0, 0, 0, 0});
        expect_fail(p, "st_non_str_dtype");
    }

    // NaN offset
    {
        const fs::path p = dir / "nan_off.safetensors";
        const std::string hdr = "{\"t\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[NaN,4]}}";
        write_safetensors(p, hdr, {0, 0, 0, 0});
        expect_fail(p, "st_nan_offset");
    }

    // validate nbytes == nelem * esz BEFORE allocating ht.data (2^30 elements with 0 payload bytes)
    {
        const fs::path p = dir / "huge_nelem_zero_bytes.safetensors";
        const std::string hdr = "{\"t\":{\"dtype\":\"F32\",\"shape\":[1073741824],\"data_offsets\":[0,0]}}";
        write_safetensors(p, hdr, {});
        expect_fail(p, "st_nelem_2p30_zero_bytes_no_alloc");
    }

    // duplicate tensor key
    {
        const fs::path p = dir / "dup_tensor.safetensors";
        const std::string hdr =
            "{\"t\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]},"
            "\"t\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[4,8]}}";
        write_safetensors(p, hdr, std::vector<uint8_t>(8, 0));
        expect_fail(p, "st_duplicate_tensor");
    }

    // overlapping offsets [0,8) and [4,12)
    {
        const fs::path p = dir / "overlap.safetensors";
        const std::string hdr =
            "{\"a\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,8]},"
            "\"b\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[4,12]}}";
        write_safetensors(p, hdr, std::vector<uint8_t>(12, 0));
        expect_fail(p, "st_overlapping_offsets");
    }

    // malformed \uXXXX in tensor name
    {
        const fs::path p = dir / "bad_u_esc.safetensors";
        const std::string hdr = "{\"t\\uZZZZ\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}";
        write_safetensors(p, hdr, {0, 0, 0, 0});
        expect_fail(p, "st_malformed_uXXXX");
    }
}

void test_sidecar_and_roundtrip(const fs::path& dir) {
    using strata::kernels::bf16_from_f32;
    using strata::kernels::f16_from_f32;
    using strata::kernels::HostTensor;
    using strata::kernels::load_safetensors_cpu;
    using strata::kernels::loop_adapter_free;
    using strata::kernels::loop_adapter_load;

    // 1. Valid synthetic safetensors roundtrip (F32 + BF16 + F16 + scalar + empty + __metadata__ + \uXXXX + ws pad)
    const fs::path valid_st = dir / "valid.safetensors";
    {
        std::vector<uint8_t> payload;
        auto append_raw = [&](const void* ptr, size_t n) {
            const auto* b = reinterpret_cast<const uint8_t*>(ptr);
            payload.insert(payload.end(), b, b + n);
        };
        const float f32_vals[6] = {1.5f, -2.25f, 0.0f, 3.5f, 100.0f, -0.125f};
        append_raw(f32_vals, sizeof(f32_vals));  // [0, 24)
        const uint16_t bf16_vals[4] = {bf16_from_f32(1.0f), bf16_from_f32(-4.0f), bf16_from_f32(0.5f),
                                       bf16_from_f32(8.0f)};
        append_raw(bf16_vals, sizeof(bf16_vals));  // [24, 32)
        const uint16_t f16_vals[4] = {f16_from_f32(2.0f), f16_from_f32(-0.5f), f16_from_f32(0.25f),
                                      f16_from_f32(16.0f)};
        append_raw(f16_vals, sizeof(f16_vals));  // [32, 40)
        const float scalar_val = 42.0f;
        append_raw(&scalar_val, sizeof(scalar_val));  // [40, 44)

        const std::string hdr =
            "{\"__metadata__\":{\"format\":\"pt\"},"
            "\"empty\":{\"dtype\":\"F32\",\"shape\":[0,3],\"data_offsets\":[0,0]},"
            "\"w_\\u006632\":{\"dtype\":\"F32\",\"shape\":[2,3],\"data_offsets\":[0,24]},"
            "\"w_bf16\":{\"dtype\":\"BF16\",\"shape\":[4],\"data_offsets\":[24,32]},"
            "\"w_f16\":{\"dtype\":\"F16\",\"shape\":[4],\"data_offsets\":[32,40]},"
            "\"scalar\":{\"dtype\":\"F32\",\"shape\":[],\"data_offsets\":[40,44]}}   ";

        write_safetensors(valid_st, hdr, payload);

        std::map<std::string, HostTensor> tensors;
        std::string err;
        const bool ok = load_safetensors_cpu(valid_st.string(), tensors, err);
        check(ok && err.empty(), "st_valid_roundtrip_load", err);
        check(tensors.size() == 5, "st_valid_roundtrip_count");
        if (ok && tensors.size() == 5) {
            const auto& tf = tensors.at("w_f32");
            check(tf.shape == std::vector<int64_t>({2, 3}) && tf.data.size() == 6 && tf.data[0] == 1.5f &&
                      tf.data[5] == -0.125f,
                  "st_valid_roundtrip_f32_decoded_key");
            const auto& tb = tensors.at("w_bf16");
            check(tb.shape == std::vector<int64_t>({4}) && tb.data[1] == -4.0f && tb.data[2] == 0.5f,
                  "st_valid_roundtrip_bf16");
            const auto& th = tensors.at("w_f16");
            check(th.shape == std::vector<int64_t>({4}) && th.data[0] == 2.0f && th.data[2] == 0.25f &&
                      th.data[3] == 16.0f,
                  "st_valid_roundtrip_f16");
            const auto& ts = tensors.at("scalar");
            check(ts.shape.empty() && ts.data.size() == 1 && ts.data[0] == 42.0f, "st_valid_roundtrip_scalar");
            const auto& te = tensors.at("empty");
            check(te.shape == std::vector<int64_t>({0, 3}) && te.data.empty(), "st_valid_roundtrip_empty");
        }
    }

    // 2. Sidecar tests via loop_adapter_load(..., default_passes=1, max_passes=1, ...)
    const fs::path valid_json = dir / "valid.json";
    {
        std::string summary, err;
        // Without sidecar: succeeds with defaults
        check(loop_adapter_load(valid_st.string(), 1, 1, 0.0f, 48, 2560, 4, summary, err), "sidecar_absent_ok", err);

        // Malformed sidecar: fails closed with clear err
        write_text(valid_json, "{bad json");
        summary.clear();
        err.clear();
        check(!loop_adapter_load(valid_st.string(), 1, 1, 0.0f, 48, 2560, 4, summary, err) &&
                  err.find("malformed sidecar") != std::string::npos,
              "sidecar_malformed_fails_closed", err);

        // Non-integral core_start
        write_text(valid_json, "{\"core_start\":16.5}");
        check(!loop_adapter_load(valid_st.string(), 1, 1, 0.0f, 48, 2560, 4, summary, err),
              "sidecar_non_integral_int_reject");

        // Out-of-range integer (> INT_MAX)
        write_text(valid_json, "{\"core_start\":1e20}");
        check(!loop_adapter_load(valid_st.string(), 1, 1, 0.0f, 48, 2560, 4, summary, err),
              "sidecar_int_overflow_reject");

        // Wrong type for core_start
        write_text(valid_json, "{\"core_start\":\"16\"}");
        check(!loop_adapter_load(valid_st.string(), 1, 1, 0.0f, 48, 2560, 4, summary, err),
              "sidecar_wrong_type_reject");

        // t_max out of [1, 8]
        write_text(valid_json, "{\"t_max\":0}");
        check(!loop_adapter_load(valid_st.string(), 1, 1, 0.0f, 48, 2560, 4, summary, err), "sidecar_tmax_0_reject");

        write_text(valid_json, "{\"t_max\":9}");
        check(!loop_adapter_load(valid_st.string(), 1, 1, 0.0f, 48, 2560, 4, summary, err), "sidecar_tmax_9_reject");

        // coda_lora_layers < 0
        write_text(valid_json, "{\"coda_lora_layers\":-1}");
        check(!loop_adapter_load(valid_st.string(), 1, 1, 0.0f, 48, 2560, 4, summary, err),
              "sidecar_neg_coda_reject");

        // Valid sidecar with nested loop_config
        write_text(valid_json,
                   "{\"loop_config\":{\"core_start\":8,\"core_end\":16,\"coda_lora_layers\":4,"
                   "\"t_max\":3,\"lora_alpha\":16.0,\"mode\":\"gated_workspace\"}}");
        summary.clear();
        err.clear();
        const bool ok = loop_adapter_load(valid_st.string(), 1, 1, 0.0f, 48, 2560, 4, summary, err);
        check(ok && summary.find("core=[8,16) coda=4 t_max=3") != std::string::npos, "sidecar_valid_ok",
              ok ? summary : err);
    }

    loop_adapter_free();
}

}  // namespace

int main() {
    TempDir dir;
    const long rss_before = max_rss_kib();
    test_json_parser();
    test_safetensors_malformed(dir.path);
    test_sidecar_and_roundtrip(dir.path);
    const long rss_after = max_rss_kib();
    const long rss_delta = (rss_before >= 0 && rss_after >= 0) ? (rss_after - rss_before) : -1;
    check(rss_delta >= 0 && rss_delta < 10 * 1024, "rss_growth_under_10MiB",
          "delta=" + std::to_string(rss_delta) + " KiB");

    std::printf("loop_adapter_parse_test: %d passed, %d failed (max_rss delta=%ld KiB)\n", g_pass, g_fail, rss_delta);
    return g_fail == 0 ? 0 : 1;
}
