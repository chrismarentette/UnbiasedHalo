// tests/cpp/loop_adapter_parse_test.cpp - CPU-only unit test for loop_adapter safetensors & sidecar JSON hardening.
// Zero GPU execution: defines STRATA_LOOP_ADAPTER_CPU_ONLY and includes loop_adapter.cu directly.

#define STRATA_LOOP_ADAPTER_CPU_ONLY 1
#include "../../src/kernels/cuda/loop_adapter.cu"
#include "strata/core/expert_cache.hpp"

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
        std::map<std::string, std::string> metadata;
        std::string err;
        const bool ok = load_safetensors_cpu(valid_st.string(), tensors, err, &metadata);
        check(ok && err.empty(), "st_valid_roundtrip_load", err);
        check(metadata.count("format") == 1 && metadata["format"] == "pt", "st_valid_roundtrip_metadata");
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
    // Build a minimal valid alesha-v3 safetensors file so strict tensor accounting passes when sidecar is valid.
    auto write_synthetic_adapter = [&](const fs::path& p, int64_t hc_dim, int rank,
                                       const std::vector<int>& core_steps,
                                       const std::string& extra_metadata_kv,
                                       const std::vector<std::pair<std::string, std::vector<float>>>& extra_tensors,
                                       const std::vector<std::pair<std::string, std::vector<int64_t>>>& extra_shapes,
                                       const std::string& omit_key = {},
                                       const std::string& format_name = "alesha-v3") {
        struct EntryMeta {
            std::string name;
            std::vector<int64_t> shape;
            size_t nelem;
            int extra_idx;  // -1 => all-zero tensor streamed directly
        };
        std::vector<EntryMeta> entries;
        auto add = [&](const std::string& name, std::vector<int64_t> shape, int extra_idx = -1) {
            if (!omit_key.empty() && name == omit_key) return;
            size_t n = 1;
            for (int64_t d : shape) n *= static_cast<size_t>(d);
            entries.push_back(EntryMeta{name, std::move(shape), n, extra_idx});
        };
        add("workspace_entry.entry_a", {rank, 2 * hc_dim});
        add("workspace_entry.entry_b", {hc_dim, rank});
        add("workspace_entry.g_mix_base", {hc_dim});
        add("workspace_entry.g_mix_pass", {7, hc_dim});
        add("workspace_entry.g_mix_rem", {7, hc_dim});
        add("workspace_entry.g_state_base", {hc_dim});
        add("workspace_entry.g_state_pass", {7, hc_dim});
        add("workspace_entry.g_state_rem", {7, hc_dim});
        add("workspace_entry.norm_a.weight", {hc_dim});
        add("workspace_entry.norm_s.weight", {hc_dim});
        for (int cs : core_steps) {
            const std::string pfx = "core_steps." + std::to_string(cs) + ".mixer.";
            add(pfx + "delta_kappa", {hc_dim});
            add(pfx + "dkappa_pass", {7, hc_dim});
            add(pfx + "dkappa_rem", {7, hc_dim});
            add(pfx + "gamma", {hc_dim});
            add(pfx + "gamma_pass", {7, hc_dim});
            add(pfx + "gamma_rem", {7, hc_dim});
            add(pfx + "mix_a", {rank, hc_dim});
            add(pfx + "mix_b", {hc_dim, rank});
            add(pfx + "norm.weight", {hc_dim});
        }
        for (size_t i = 0; i < extra_tensors.size(); ++i) {
            add(extra_tensors[i].first, extra_shapes[i].second, static_cast<int>(i));
        }

        std::string hdr = "{\"__metadata__\":{\"format\":\"" + format_name + "\"";
        if (!extra_metadata_kv.empty()) hdr += "," + extra_metadata_kv;
        hdr += "}";
        uint64_t off = 0;
        for (const auto& e : entries) {
            const uint64_t nbytes = static_cast<uint64_t>(e.nelem) * sizeof(float);
            hdr += ",\"" + e.name + "\":{\"dtype\":\"F32\",\"shape\":[";
            for (size_t si = 0; si < e.shape.size(); ++si) {
                if (si > 0) hdr += ",";
                hdr += std::to_string(e.shape[si]);
            }
            hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + nbytes) + "]}";
            off += nbytes;
        }
        hdr += "}";
        std::ofstream f(p, std::ios::binary);
        const uint64_t hdr_len = static_cast<uint64_t>(hdr.size());
        f.write(reinterpret_cast<const char*>(&hdr_len), 8);
        f.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
        const std::vector<float> zero_chunk(4096, 0.0f);
        for (const auto& e : entries) {
            if (e.extra_idx >= 0) {
                const auto& data = extra_tensors[static_cast<size_t>(e.extra_idx)].second;
                f.write(reinterpret_cast<const char*>(data.data()),
                        static_cast<std::streamsize>(data.size() * sizeof(float)));
            } else {
                size_t rem = e.nelem;
                while (rem > 0) {
                    const size_t n = std::min(rem, zero_chunk.size());
                    f.write(reinterpret_cast<const char*>(zero_chunk.data()),
                            static_cast<std::streamsize>(n * sizeof(float)));
                    rem -= n;
                }
            }
        }
    };

    const fs::path sidecar_st = dir / "sidecar_alesha.safetensors";
    const fs::path sidecar_json = dir / "sidecar_alesha.json";
    write_synthetic_adapter(sidecar_st, /*hc_dim=*/8, /*rank=*/2, {3, 7}, "", {}, {});
    {
        std::string summary, err;
        // Without sidecar on n_layers=40 (q4_lite): geometry-aware default core=[12,28), coda=0
        check(loop_adapter_load(sidecar_st.string(), 1, 1, 0.0f, 40, 2, 4, summary, err) &&
                  summary.find("core=[12,28) coda=0") != std::string::npos &&
                  summary.find("28 tensors read, 0 skipped (all-zero), 0 unread") != std::string::npos,
              "sidecar_absent_q4_defaults_ok", err.empty() ? summary : err);

        // Malformed sidecar: fails closed with clear err
        write_text(sidecar_json, "{bad json");
        summary.clear();
        err.clear();
        check(!loop_adapter_load(sidecar_st.string(), 1, 1, 0.0f, 40, 2, 4, summary, err) &&
                  err.find("malformed sidecar") != std::string::npos,
              "sidecar_malformed_fails_closed", err);

        // Non-integral core_start
        write_text(sidecar_json, "{\"core_start\":16.5}");
        check(!loop_adapter_load(sidecar_st.string(), 1, 1, 0.0f, 40, 2, 4, summary, err),
              "sidecar_non_integral_int_reject");

        // Out-of-range integer (> INT_MAX)
        write_text(sidecar_json, "{\"core_start\":1e20}");
        check(!loop_adapter_load(sidecar_st.string(), 1, 1, 0.0f, 40, 2, 4, summary, err),
              "sidecar_int_overflow_reject");

        // Wrong type for core_start
        write_text(sidecar_json, "{\"core_start\":\"16\"}");
        check(!loop_adapter_load(sidecar_st.string(), 1, 1, 0.0f, 40, 2, 4, summary, err),
              "sidecar_wrong_type_reject");

        // t_max out of [1, 8]
        write_text(sidecar_json, "{\"t_max\":0}");
        check(!loop_adapter_load(sidecar_st.string(), 1, 1, 0.0f, 40, 2, 4, summary, err), "sidecar_tmax_0_reject");

        write_text(sidecar_json, "{\"t_max\":9}");
        check(!loop_adapter_load(sidecar_st.string(), 1, 1, 0.0f, 40, 2, 4, summary, err), "sidecar_tmax_9_reject");

        // coda_lora_layers < 0
        write_text(sidecar_json, "{\"coda_lora_layers\":-1}");
        check(!loop_adapter_load(sidecar_st.string(), 1, 1, 0.0f, 40, 2, 4, summary, err),
              "sidecar_neg_coda_reject");

        // Valid sidecar with nested loop_config overriding core range
        write_text(sidecar_json,
                   "{\"loop_config\":{\"core_start\":8,\"core_end\":16,\"coda_lora_layers\":4,"
                   "\"t_max\":3,\"lora_alpha\":16.0,\"lora_rank\":0,\"mode\":\"gated_workspace\"}}");
        summary.clear();
        err.clear();
        const bool ok = loop_adapter_load(sidecar_st.string(), 1, 1, 0.0f, 48, 2, 4, summary, err);
        check(ok && summary.find("core=[8,16) coda=4 t_max=3") != std::string::npos, "sidecar_valid_ok",
              ok ? summary : err);
    }

    // 3. Exact 46-tensor alesha-v3 schema (q4_lite: n_layers=40, n_embd=2048, hc=4 -> hc_dim=8192,
    //    core=[12,28), core_steps.{3,7,11,15} -> model layers {15,19,23,27}, max_passes=8 -> dim 7, lora_rank=0).
    //    Use rank=1 for synthetic payload so host test stays well under the 10 MiB RSS growth guard.
    {
        const fs::path a3_st = dir / "ckpt_best_alesha_v3.safetensors";
        const fs::path a3_json = dir / "ckpt_best_alesha_v3.json";
        write_synthetic_adapter(a3_st, /*hc_dim=*/8192, /*rank=*/1, {3, 7, 11, 15}, "", {}, {});
        write_text(a3_json,
                   "{\"version\":3,\"T_max\":3,\"num_tensors\":46,"
                   "\"loop_config\":{"
                   "\"mode\":\"gated_workspace\","
                   "\"core_start\":12,\"core_end\":28,"
                   "\"num_passes\":3,\"max_passes\":8,\"max_trained_passes\":3,"
                   "\"hc_count\":4,\"hidden_size\":2048,"
                   "\"entry_rank\":128,\"mixer_rank\":128,"
                   "\"lora_rank\":0,\"lora_alpha\":32.0,"
                   "\"coda_lora_rank\":0,\"coda_lora_layers\":0,"
                   "\"per_pass_conditioning\":true,\"delta_rms_match\":true,"
                   "\"mixer_layers\":[15,19,23,27],"
                   "\"mixer_source\":\"core_exit\",\"s_hat_mode\":\"rms_match\"}}");
        std::string summary, err;
        const bool ok = loop_adapter_load(a3_st.string(), 1, 1, 0.0f, 40, 2048, 4, summary, err);
        const auto& la = strata::kernels::loop_adapter();
        const std::vector<int> want_layers = {15, 19, 23, 27};
        check(ok && la.format == "alesha-v3" && la.core_start == 12 && la.core_end == 28 &&
                  la.hc_dim == 8192 && la.coda_lora_layers == 0 &&
                  la.delta_rms_match && la.s_hat_mode == "rms_match" &&
                  la.tensors_total == 46 && la.tensors_read == 46 && la.tensors_unread == 0 &&
                  la.skipped_zero_loras == 0 && la.mixer_layers == want_layers &&
                  summary.find("delta_rms=1") != std::string::npos,
              "alesha_v3_46_tensors_pass", ok ? summary : err);

        // delta_rms_match explicit override & legacy v2 backward-compat default
        {
            // alesha-v3 without explicit delta_rms_match defaults to true
            const fs::path a3_def_st = dir / "alesha_drm_default.safetensors";
            write_synthetic_adapter(a3_def_st, /*hc_dim=*/8, /*rank=*/2, {3, 7, 11, 15}, "", {}, {});
            summary.clear();
            err.clear();
            const bool a3_def_ok = loop_adapter_load(a3_def_st.string(), 1, 1, 0.0f, 40, 2, 4, summary, err);
            check(a3_def_ok && strata::kernels::loop_adapter().delta_rms_match &&
                      strata::kernels::loop_adapter().s_hat_mode == "rms_match",
                  "alesha_v3_delta_rms_match_default_true", a3_def_ok ? summary : err);

            // alesha-v3 with explicit "delta_rms_match": false honors explicit false
            const fs::path a3_off_json = dir / "alesha_drm_default.json";
            write_text(a3_off_json, "{\"loop_config\":{\"delta_rms_match\":false,\"s_hat_mode\":\"rms_match\"}}");
            summary.clear();
            err.clear();
            const bool a3_off_ok = loop_adapter_load(a3_def_st.string(), 1, 1, 0.0f, 40, 2, 4, summary, err);
            check(a3_off_ok && !strata::kernels::loop_adapter().delta_rms_match &&
                      summary.find("delta_rms=0") != std::string::npos,
                  "alesha_v3_delta_rms_match_explicit_false", a3_off_ok ? summary : err);

            // Legacy v2 format defaults delta_rms_match to false
            const fs::path v2_st = dir / "legacy_v2.safetensors";
            const fs::path v2_json = dir / "legacy_v2.json";
            write_synthetic_adapter(v2_st, /*hc_dim=*/8, /*rank=*/2, {0, 1}, "", {}, {}, "", "v2");
            write_text(v2_json, "{\"core_start\":12,\"core_end\":14,\"coda_lora_layers\":0}");
            summary.clear();
            err.clear();
            const bool v2_ok = loop_adapter_load(v2_st.string(), 1, 1, 0.0f, 40, 2, 4, summary, err);
            check(v2_ok && !strata::kernels::loop_adapter().delta_rms_match &&
                      summary.find("delta_rms=0") != std::string::npos,
                  "legacy_v2_delta_rms_match_default_false", v2_ok ? summary : err);

            // Unsupported s_hat_mode fails closed
            write_text(v2_json,
                       "{\"core_start\":12,\"core_end\":14,\"coda_lora_layers\":0,\"s_hat_mode\":\"bogus\"}");
            summary.clear();
            err.clear();
            const bool bad_shat = loop_adapter_load(v2_st.string(), 1, 1, 0.0f, 40, 2, 4, summary, err);
            check(!bad_shat && err.find("s_hat_mode") != std::string::npos,
                  "unsupported_s_hat_mode_fails_closed", err);
        }

        // Negative control: heterogeneous mixer_rank across core steps -> FAIL CLOSED
        {
            const fs::path hetero_st = dir / "alesha_hetero_rank.safetensors";
            const fs::path hetero_json = dir / "alesha_hetero_rank.json";
            std::vector<std::pair<std::string, std::vector<float>>> mdata = {
                {"core_steps.7.mixer.delta_kappa", std::vector<float>(8, 0.0f)},
                {"core_steps.7.mixer.dkappa_pass", std::vector<float>(7 * 8, 0.0f)},
                {"core_steps.7.mixer.dkappa_rem", std::vector<float>(7 * 8, 0.0f)},
                {"core_steps.7.mixer.gamma", std::vector<float>(8, 0.0f)},
                {"core_steps.7.mixer.gamma_pass", std::vector<float>(7 * 8, 0.0f)},
                {"core_steps.7.mixer.gamma_rem", std::vector<float>(7 * 8, 0.0f)},
                {"core_steps.7.mixer.mix_a", std::vector<float>(4 * 8, 0.0f)},
                {"core_steps.7.mixer.mix_b", std::vector<float>(8 * 4, 0.0f)},
                {"core_steps.7.mixer.norm.weight", std::vector<float>(8, 0.0f)},
            };
            std::vector<std::pair<std::string, std::vector<int64_t>>> mshapes = {
                {"", {8}}, {"", {7, 8}}, {"", {7, 8}},
                {"", {8}}, {"", {7, 8}}, {"", {7, 8}},
                {"", {4, 8}}, {"", {8, 4}}, {"", {8}},
            };
            write_synthetic_adapter(hetero_st, /*hc_dim=*/8, /*rank=*/2, {3}, "", mdata, mshapes);
            write_text(hetero_json, "{\"loop_config\":{\"core_start\":12,\"core_end\":28,\"mixer_layers\":[15,19]}}");
            summary.clear();
            err.clear();
            const bool h_ok = loop_adapter_load(hetero_st.string(), 1, 1, 0.0f, 40, 2, 4, summary, err);
            check(!h_ok && err.find("heterogeneous mixer_rank") != std::string::npos,
                  "heterogeneous_mixer_rank_fails_closed", err);
        }

        // Negative control: all-zero lora_a MUST NOT mask NaN/Inf in paired lora_b or pass_delta
        {
            const float nan_v = std::numeric_limits<float>::quiet_NaN();
            const float inf_v = std::numeric_limits<float>::infinity();
            auto test_nonfinite_pair = [&](const char* fname, const char* label,
                                           const std::vector<std::pair<std::string, std::vector<float>>>& data,
                                           const std::vector<std::pair<std::string, std::vector<int64_t>>>& shapes) {
                const fs::path nf_st = dir / fname;
                write_synthetic_adapter(nf_st, /*hc_dim=*/8, /*rank=*/2, {3, 7, 11, 15}, "", data, shapes);
                std::string s, e;
                const bool ok_nf = loop_adapter_load(nf_st.string(), 1, 1, 0.0f, 40, 2, 4, s, e);
                check(!ok_nf && e.find("non-finite") != std::string::npos, label, ok_nf ? s : e);
            };
            test_nonfinite_pair("nan_in_b.safetensors", "zero_a_nan_b_fails_closed",
                                {{"core_steps.3.layer.self_attn.q_proj.lora_a", {0.0f, 0.0f, 0.0f, 0.0f}},
                                 {"core_steps.3.layer.self_attn.q_proj.lora_b", {0.0f, nan_v, 0.0f, 0.0f}}},
                                {{"", {2, 2}}, {"", {2, 2}}});
            test_nonfinite_pair("inf_in_b.safetensors", "zero_a_inf_b_fails_closed",
                                {{"core_steps.3.layer.self_attn.q_proj.lora_a", {0.0f, 0.0f, 0.0f, 0.0f}},
                                 {"core_steps.3.layer.self_attn.q_proj.lora_b", {0.0f, inf_v, 0.0f, 0.0f}}},
                                {{"", {2, 2}}, {"", {2, 2}}});
            test_nonfinite_pair("nan_in_a.safetensors", "nan_a_zero_b_fails_closed",
                                {{"core_steps.3.layer.self_attn.q_proj.lora_a", {0.0f, 0.0f, nan_v, 0.0f}},
                                 {"core_steps.3.layer.self_attn.q_proj.lora_b", {0.0f, 0.0f, 0.0f, 0.0f}}},
                                {{"", {2, 2}}, {"", {2, 2}}});
            test_nonfinite_pair("nan_in_delta.safetensors", "zero_a_nan_pass_delta_fails_closed",
                                {{"core_steps.3.layer.self_attn.q_proj.lora_a", {0.0f, 0.0f, 0.0f, 0.0f}},
                                 {"core_steps.3.layer.self_attn.q_proj.lora_b", {0.0f, 0.0f, 0.0f, 0.0f}},
                                 {"core_steps.3.layer.self_attn.q_proj.pass_delta", {0.0f, nan_v}},
                                 {"core_steps.3.layer.self_attn.q_proj.rem_delta", {0.0f, 0.0f}}},
                                {{"", {2, 2}}, {"", {2, 2}}, {"", {1, 2}}, {"", {1, 2}}});
        }

        // Negative control: extra unknown tensor -> FAIL CLOSED (unread > 0)
        const fs::path unread_st = dir / "alesha_unread.safetensors";
        write_synthetic_adapter(unread_st, /*hc_dim=*/8, /*rank=*/2, {3, 7, 11, 15}, "",
                                {{"core_steps.3.mixer.mystery", {0.0f, 1.0f}}},
                                {{"core_steps.3.mixer.mystery", {2}}});
        summary.clear();
        err.clear();
        const bool unread_ok = loop_adapter_load(unread_st.string(), 1, 1, 0.0f, 40, 2, 4, summary, err);
        check(!unread_ok && err.find("1 unread") != std::string::npos &&
                  err.find("core_steps.3.mixer.mystery") != std::string::npos,
              "alesha_v3_unread_fails_closed", err);

        // Negative control: missing required tensor -> FAIL CLOSED
        const fs::path missing_st = dir / "alesha_missing.safetensors";
        write_synthetic_adapter(missing_st, /*hc_dim=*/8, /*rank=*/2, {3, 7, 11, 15}, "", {}, {},
                                "workspace_entry.entry_a");
        summary.clear();
        err.clear();
        const bool miss_ok = loop_adapter_load(missing_st.string(), 1, 1, 0.0f, 40, 2, 4, summary, err);
        check(!miss_ok && err.find("workspace_entry.entry_a") != std::string::npos,
              "alesha_v3_missing_required_fails_closed", err);

        // Skip-all-zero LoRA test (Gap B):
        //   q_proj: nonzero (kept)
        //   k_proj: all-zero lora_a (skipped)
        //   v_proj: all-zero lora_b (skipped)
        //   o_proj: nonzero lora_a/b folded to zero by pass_delta = -1 (skipped)
        //   mlp.gate: near-zero 1e-7f (MUST NOT be skipped)
        const fs::path zero_st = dir / "alesha_zero_lora.safetensors";
        std::vector<std::pair<std::string, std::vector<float>>> ldata = {
            {"core_steps.3.layer.self_attn.q_proj.lora_a", {1.0f, 0.0f, 0.0f, 1.0f}},
            {"core_steps.3.layer.self_attn.q_proj.lora_b", {0.5f, 0.0f, 0.0f, 0.5f}},
            {"core_steps.3.layer.self_attn.k_proj.lora_a", {0.0f, 0.0f, 0.0f, 0.0f}},
            {"core_steps.3.layer.self_attn.k_proj.lora_b", {1.0f, 1.0f, 1.0f, 1.0f}},
            {"core_steps.3.layer.self_attn.v_proj.lora_a", {1.0f, 1.0f, 1.0f, 1.0f}},
            {"core_steps.3.layer.self_attn.v_proj.lora_b", {0.0f, 0.0f, 0.0f, 0.0f}},
            {"core_steps.3.layer.self_attn.o_proj.lora_a", {1.0f, 0.0f, 0.0f, 1.0f}},
            {"core_steps.3.layer.self_attn.o_proj.lora_b", {1.0f, 0.0f, 0.0f, 1.0f}},
            {"core_steps.3.layer.self_attn.o_proj.pass_delta", {-1.0f, -1.0f}},
            {"core_steps.3.layer.self_attn.o_proj.rem_delta", {0.0f, 0.0f}},
            {"core_steps.3.layer.mlp.gate.lora_a", {1e-7f, 0.0f, 0.0f, 0.0f}},
            {"core_steps.3.layer.mlp.gate.lora_b", {1.0f, 0.0f, 0.0f, 0.0f}},
        };
        std::vector<std::pair<std::string, std::vector<int64_t>>> lshapes = {
            {"", {2, 2}}, {"", {2, 2}},
            {"", {2, 2}}, {"", {2, 2}},
            {"", {2, 2}}, {"", {2, 2}},
            {"", {2, 2}}, {"", {2, 2}},
            {"", {1, 2}}, {"", {1, 2}},
            {"", {2, 2}}, {"", {2, 2}},
        };
        write_synthetic_adapter(zero_st, /*hc_dim=*/8, /*rank=*/2, {3, 7, 11, 15}, "", ldata, lshapes);
        summary.clear();
        err.clear();
        const bool z_ok = loop_adapter_load(zero_st.string(), 1, 1, 0.0f, 40, 2, 4, summary, err);
        const auto& zl = strata::kernels::loop_adapter();
        check(z_ok && zl.tensors_unread == 0 && zl.skipped_zero_loras == 3 && zl.total_lora_hooks == 2 &&
                  zl.tensors_read == 46 + 12,
              "skip_all_zero_loras_and_keep_near_zero", z_ok ? summary : err);
    }

    // 4. --loop-expert-weight reweighting tests (Gap C)
    {
        using Pair = std::pair<int32_t, int32_t>;
        const std::vector<Pair> orig = {{0, 1}, {5, 2}, {35, 3}, {12, 4}, {27, 5}, {28, 6}};
        std::vector<Pair> v1 = orig;
        std::string err;
        check(strata::core::reweight_loop_expert_profile(v1, 12, 28, 1.0f, err) && v1 == orig,
              "loop_expert_weight_identity_noop");

        std::vector<Pair> v2 = orig;
        // Core layers [12,28): (12,4) at r=3 -> eff=(4/2)=2.0; (27,5) at r=4 -> eff=(5/2)=2.5
        // Non-core: (0,1) eff=1.0, (5,2) eff=2.0 (tie w/ (12,4) -> orig rank 1 < 3!), (35,3) eff=3.0, (28,6) eff=6.0
        const std::vector<Pair> want = {{0, 1}, {5, 2}, {12, 4}, {27, 5}, {35, 3}, {28, 6}};
        check(strata::core::reweight_loop_expert_profile(v2, 12, 28, 2.0f, err) && v2 == want,
              "loop_expert_weight_boost_and_stable_ties");

        std::vector<Pair> vbad = orig;
        check(!strata::core::reweight_loop_expert_profile(vbad, 12, 28, 0.0f, err), "loop_expert_weight_reject_0");
        check(!strata::core::reweight_loop_expert_profile(vbad, 12, 28, -2.0f, err), "loop_expert_weight_reject_neg");
        check(!strata::core::reweight_loop_expert_profile(vbad, 12, 28, std::numeric_limits<float>::quiet_NaN(), err),
              "loop_expert_weight_reject_nan");
        check(!strata::core::reweight_loop_expert_profile(vbad, 12, 28, std::numeric_limits<float>::infinity(), err),
              "loop_expert_weight_reject_inf");
    }

    // 5. Bug 1 invariant: kCublasMinTok > kVerifyMaxT
    static_assert(strata::kernels::kCublasMinTok > strata::kernels::kVerifyMaxT,
                  "kCublasMinTok must exceed kVerifyMaxT");
    check(strata::kernels::kCublasMinTok > strata::kernels::kVerifyMaxT, "kCublasMinTok_gt_kVerifyMaxT");

    // 6. Bug 3 schedule invariants: core_start == 0 emits save_anchor_before
    {
        strata::kernels::g_pub = strata::kernels::LoopAdapter{};
        strata::kernels::g_pub.is_loaded = true;
        strata::kernels::g_pub.num_passes = 2;
        strata::kernels::g_pub.max_passes = 8;
        strata::kernels::g_pub.core_start = 0;
        strata::kernels::g_pub.core_end = 4;
        const auto sched = strata::kernels::build_loop_schedule(8, 4, 0, 8);
        check(!sched.empty() && sched[0].save_anchor_before && sched[0].layer == 0 && sched[0].pass == 0,
              "schedule_core_start_0_sets_save_anchor_before");
        check(sched.size() == 12 && sched.back().layer == 7 && sched.back().materialize_after,
              "schedule_core_start_0_counts_and_materialize");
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
