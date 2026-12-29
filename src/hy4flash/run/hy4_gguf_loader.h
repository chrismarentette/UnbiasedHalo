// hy4_gguf_loader.h - Bounded multi-shard GGUF v3 loader for Hy4-Flash (hy_v4_flash).
// Plain C++17 host-only header (no HIP/CUDA/ggml dependency).
//
// Features:
//   - Auto-detects single GGUF files, split shards (*-00001-of-NNNNN.gguf), and directories of shards.
//   - Bounded little-endian GGUF v3 header parsing with strict overflow checks and fail-closed rejection
//     of truncated files, malformed metadata, duplicate tensors, and unsupported quant types.
//   - Parses all hy_v4_flash.* metadata (incl. Engram/PLE tables, attention, RoPE, hyper-connections).
//   - Maps GGUF tensor names (token_embd, output, blk.{L}.*) to canonical hy4 runner names.
//   - Binds companion F32 .scale tensors for ROCmFPX types 101 (Q4_0_ROCMFP4_FAST) and 103 (Q8_0_ROCMFPX).
//   - Provides overflow-safe 3D expert slicing for ffn_{gate,up,down}_exps.weight.
#pragma once

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

#include "hy4_engram.h"
#include "hy4_gguf_quants.h"
#include "hy4_manifest.h"

namespace hy4 {

namespace gguf_detail {

constexpr uint32_t kGgufMagic = 0x46554747u;  // "GGUF" LE
constexpr uint32_t kGgufVersion3 = 3u;
constexpr uint64_t kMaxStringLen = 16ull << 20;   // 16 MiB cap (chat templates/tokens fit easily)
constexpr uint64_t kMaxArrayLen = 1ull << 24;     // 16M elements cap
constexpr uint64_t kMaxTensorsPerShard = 1u << 20;
constexpr uint64_t kMaxKvPerShard = 1u << 20;

// GGUF metadata value types
enum GgufValType : uint32_t {
    GV_UINT8 = 0,
    GV_INT8 = 1,
    GV_UINT16 = 2,
    GV_INT16 = 3,
    GV_UINT32 = 4,
    GV_INT32 = 5,
    GV_FLOAT32 = 6,
    GV_BOOL = 7,
    GV_STRING = 8,
    GV_ARRAY = 9,
    GV_UINT64 = 10,
    GV_INT64 = 11,
    GV_FLOAT64 = 12,
};

inline bool scalar_type_size(uint32_t t, uint64_t& sz) {
    switch (t) {
        case GV_UINT8:
        case GV_INT8:
        case GV_BOOL:
            sz = 1;
            return true;
        case GV_UINT16:
        case GV_INT16:
            sz = 2;
            return true;
        case GV_UINT32:
        case GV_INT32:
        case GV_FLOAT32:
            sz = 4;
            return true;
        case GV_UINT64:
        case GV_INT64:
        case GV_FLOAT64:
            sz = 8;
            return true;
        default:
            return false;
    }
}

inline int seek_abs(FILE* f, uint64_t off) {
#if defined(_WIN32)
    return _fseeki64(f, (long long)off, SEEK_SET);
#else
    return fseeko(f, (off_t)off, SEEK_SET);
#endif
}

inline bool file_size_of(FILE* f, uint64_t& out_size) {
#if defined(_WIN32)
    if (_fseeki64(f, 0, SEEK_END) != 0) return false;
    const long long sz = _ftelli64(f);
    if (sz < 0) return false;
    if (_fseeki64(f, 0, SEEK_SET) != 0) return false;
    out_size = (uint64_t)sz;
    return true;
#else
    if (fseeko(f, 0, SEEK_END) != 0) return false;
    const off_t sz = ftello(f);
    if (sz < 0) return false;
    if (fseeko(f, 0, SEEK_SET) != 0) return false;
    out_size = (uint64_t)sz;
    return true;
#endif
}

struct BoundedReader {
    FILE* f = nullptr;
    uint64_t pos = 0;
    uint64_t size = 0;

    bool read_bytes(void* dst, size_t n) {
        if (n > size || pos > size - n) return false;
        if (n == 0) return true;
        if (std::fread(dst, 1, n, f) != n) return false;
        pos += n;
        return true;
    }

    bool skip(uint64_t n) {
        if (n > size || pos > size - n) return false;
        if (n == 0) return true;
        pos += n;
        return seek_abs(f, pos) == 0;
    }

    bool read_u8(uint8_t& v) { return read_bytes(&v, 1); }
    bool read_i8(int8_t& v) { return read_bytes(&v, 1); }

    bool read_u16(uint16_t& v) {
        uint8_t b[2];
        if (!read_bytes(b, 2)) return false;
        v = (uint16_t)((uint16_t)b[0] | ((uint16_t)b[1] << 8));
        return true;
    }

    bool read_i16(int16_t& v) {
        uint16_t u = 0;
        if (!read_u16(u)) return false;
        std::memcpy(&v, &u, 2);
        return true;
    }

    bool read_u32(uint32_t& v) {
        uint8_t b[4];
        if (!read_bytes(b, 4)) return false;
        v = (uint32_t)b[0] | ((uint32_t)b[1] << 8) | ((uint32_t)b[2] << 16) | ((uint32_t)b[3] << 24);
        return true;
    }

    bool read_i32(int32_t& v) {
        uint32_t u = 0;
        if (!read_u32(u)) return false;
        std::memcpy(&v, &u, 4);
        return true;
    }

    bool read_u64(uint64_t& v) {
        uint8_t b[8];
        if (!read_bytes(b, 8)) return false;
        v = 0;
        for (int i = 0; i < 8; ++i) v |= (uint64_t)b[i] << (i * 8);
        return true;
    }

    bool read_i64(int64_t& v) {
        uint64_t u = 0;
        if (!read_u64(u)) return false;
        std::memcpy(&v, &u, 8);
        return true;
    }

    bool read_f32(float& v) {
        uint32_t u = 0;
        if (!read_u32(u)) return false;
        std::memcpy(&v, &u, 4);
        return true;
    }

    bool read_f64(double& v) {
        uint64_t u = 0;
        if (!read_u64(u)) return false;
        std::memcpy(&v, &u, 8);
        return true;
    }

    bool read_str(std::string& out, uint64_t max_len = kMaxStringLen) {
        uint64_t len = 0;
        if (!read_u64(len) || len > max_len) return false;
        if (len > size || pos > size - len) return false;
        out.resize((size_t)len);
        return len == 0 || read_bytes(&out[0], (size_t)len);
    }

    bool skip_str(uint64_t max_len = kMaxStringLen) {
        uint64_t len = 0;
        if (!read_u64(len) || len > max_len) return false;
        return skip(len);
    }
};

struct KvVal {
    uint32_t type = 0;
    uint32_t elem_type = 0;  // for GV_ARRAY
    uint64_t u = 0;
    int64_t i = 0;
    double f = 0.0;
    bool b = false;
    std::string s;
    std::vector<uint64_t> au;
    std::vector<int64_t> ai;
    std::vector<double> af;
    std::vector<uint8_t> ab;

    bool is_int() const {
        return type == GV_UINT8 || type == GV_INT8 || type == GV_UINT16 || type == GV_INT16 ||
               type == GV_UINT32 || type == GV_INT32 || type == GV_UINT64 || type == GV_INT64;
    }
    int64_t as_i64() const {
        if (type == GV_UINT8 || type == GV_UINT16 || type == GV_UINT32 || type == GV_UINT64) return (int64_t)u;
        return i;
    }
    uint64_t as_u64() const {
        if (type == GV_INT8 || type == GV_INT16 || type == GV_INT32 || type == GV_INT64) return (uint64_t)i;
        return u;
    }
    double as_f64() const {
        if (type == GV_FLOAT32 || type == GV_FLOAT64) return f;
        return (double)as_i64();
    }
};

inline bool should_keep_array_kv(const std::string& key) {
    return key == "hy_v4_flash.swiglu_clamp_exp" ||
           key == "hy_v4_flash.attention.head_count" ||
           key == "hy_v4_flash.attention.sliding_window_pattern" ||
           key == "hy_v4_flash.attention.indexer.types" ||
           key == "hy_v4_flash.ple.layers" ||
           key == "hy_v4_flash.ple.layer_multipliers" ||
           key == "hy_v4_flash.ple.head_offsets" ||
           key == "hy_v4_flash.ple.head_vocab_sizes" ||
           key == "hy_v4_flash.engram.token_map" ||
           key == "hy_v4_next_dfly.target_kv_layers" ||
           key == "hy_v4_next_dfly.target_index_layers" ||
           key == "hy4_angelspec_draft.target_layer_ids" ||
           key == "hy4_angelspec_draft.target_kv_layers" ||
           key == "hy4_angelspec_draft.target_index_layers" ||
           key == "hy4_angelspec_draft.rope.mrope_section";
}

inline bool read_kv_val(BoundedReader& br, const std::string& key, uint32_t t, KvVal& out, bool& keep, std::string& err, int depth = 0) {
    out = KvVal{};
    out.type = t;
    keep = true;
    switch (t) {
        case GV_UINT8: { uint8_t x = 0; if (!br.read_u8(x)) { err = "truncated uint8 kv: " + key; return false; } out.u = x; return true; }
        case GV_INT8: { int8_t x = 0; if (!br.read_i8(x)) { err = "truncated int8 kv: " + key; return false; } out.i = x; return true; }
        case GV_UINT16: { uint16_t x = 0; if (!br.read_u16(x)) { err = "truncated uint16 kv: " + key; return false; } out.u = x; return true; }
        case GV_INT16: { int16_t x = 0; if (!br.read_i16(x)) { err = "truncated int16 kv: " + key; return false; } out.i = x; return true; }
        case GV_UINT32: { uint32_t x = 0; if (!br.read_u32(x)) { err = "truncated uint32 kv: " + key; return false; } out.u = x; return true; }
        case GV_INT32: { int32_t x = 0; if (!br.read_i32(x)) { err = "truncated int32 kv: " + key; return false; } out.i = x; return true; }
        case GV_UINT64: { uint64_t x = 0; if (!br.read_u64(x)) { err = "truncated uint64 kv: " + key; return false; } out.u = x; return true; }
        case GV_INT64: { int64_t x = 0; if (!br.read_i64(x)) { err = "truncated int64 kv: " + key; return false; } out.i = x; return true; }
        case GV_FLOAT32: { float x = 0.0f; if (!br.read_f32(x)) { err = "truncated float32 kv: " + key; return false; } out.f = x; return true; }
        case GV_FLOAT64: { double x = 0.0; if (!br.read_f64(x)) { err = "truncated float64 kv: " + key; return false; } out.f = x; return true; }
        case GV_BOOL: { uint8_t x = 0; if (!br.read_u8(x)) { err = "truncated bool kv: " + key; return false; } out.b = (x != 0); return true; }
        case GV_STRING:
            if (key == "tokenizer.ggml.tokens" || key == "tokenizer.ggml.merges") {
                keep = false;
                if (!br.skip_str()) { err = "truncated string kv: " + key; return false; }
                return true;
            }
            if (!br.read_str(out.s)) { err = "truncated string kv: " + key; return false; }
            return true;
        case GV_ARRAY: {
            if (depth > 2) { err = "GGUF array nesting too deep: " + key; return false; }
            uint32_t et = 0;
            uint64_t count = 0;
            if (!br.read_u32(et) || !br.read_u64(count)) { err = "truncated array header: " + key; return false; }
            if (count > kMaxArrayLen) { err = "implausible GGUF array length: " + key; return false; }
            out.elem_type = et;
            const bool store = (depth == 0) && should_keep_array_kv(key);
            if (!store) {
                keep = false;
                uint64_t esz = 0;
                if (scalar_type_size(et, esz)) {
                    if (count > std::numeric_limits<uint64_t>::max() / esz) { err = "array byte size overflow: " + key; return false; }
                    if (!br.skip(count * esz)) { err = "truncated array payload: " + key; return false; }
                    return true;
                }
                if (et == GV_STRING) {
                    for (uint64_t i = 0; i < count; ++i) {
                        if (!br.skip_str()) { err = "truncated string array element: " + key; return false; }
                    }
                    return true;
                }
                if (et == GV_ARRAY) {
                    for (uint64_t i = 0; i < count; ++i) {
                        KvVal dummy;
                        bool dk = false;
                        if (!read_kv_val(br, key, et, dummy, dk, err, depth + 1)) return false;
                    }
                    return true;
                }
                err = "unknown GGUF array element type " + std::to_string(et) + " for " + key;
                return false;
            }
            // Stored metadata array
            uint64_t esz = 0;
            if (!scalar_type_size(et, esz)) { err = "unsupported stored array type for " + key; return false; }
            if (count > std::numeric_limits<uint64_t>::max() / esz) { err = "array byte size overflow: " + key; return false; }
            if (count * esz > br.size || br.pos > br.size - count * esz) { err = "truncated array payload: " + key; return false; }
            if (et == GV_BOOL) {
                out.ab.resize((size_t)count);
                for (uint64_t i = 0; i < count; ++i) {
                    uint8_t v = 0;
                    if (!br.read_u8(v)) { err = "truncated bool array: " + key; return false; }
                    out.ab[(size_t)i] = v ? 1 : 0;
                }
            } else if (et == GV_FLOAT32 || et == GV_FLOAT64) {
                out.af.resize((size_t)count);
                for (uint64_t i = 0; i < count; ++i) {
                    if (et == GV_FLOAT32) {
                        float v = 0.0f;
                        if (!br.read_f32(v)) { err = "truncated f32 array: " + key; return false; }
                        out.af[(size_t)i] = v;
                    } else {
                        double v = 0.0;
                        if (!br.read_f64(v)) { err = "truncated f64 array: " + key; return false; }
                        out.af[(size_t)i] = v;
                    }
                }
            } else if (et == GV_UINT8 || et == GV_UINT16 || et == GV_UINT32 || et == GV_UINT64) {
                out.au.resize((size_t)count);
                for (uint64_t i = 0; i < count; ++i) {
                    uint64_t v = 0;
                    bool ok = false;
                    if (et == GV_UINT8) { uint8_t x = 0; ok = br.read_u8(x); v = x; }
                    else if (et == GV_UINT16) { uint16_t x = 0; ok = br.read_u16(x); v = x; }
                    else if (et == GV_UINT32) { uint32_t x = 0; ok = br.read_u32(x); v = x; }
                    else { ok = br.read_u64(v); }
                    if (!ok) { err = "truncated uint array: " + key; return false; }
                    out.au[(size_t)i] = v;
                }
            } else {
                out.ai.resize((size_t)count);
                for (uint64_t i = 0; i < count; ++i) {
                    int64_t v = 0;
                    bool ok = false;
                    if (et == GV_INT8) { int8_t x = 0; ok = br.read_i8(x); v = x; }
                    else if (et == GV_INT16) { int16_t x = 0; ok = br.read_i16(x); v = x; }
                    else if (et == GV_INT32) { int32_t x = 0; ok = br.read_i32(x); v = x; }
                    else { ok = br.read_i64(v); }
                    if (!ok) { err = "truncated int array: " + key; return false; }
                    out.ai[(size_t)i] = v;
                }
            }
            return true;
        }
        default:
            err = "unknown GGUF metadata value type " + std::to_string(t) + " for " + key;
            return false;
    }
}

inline bool parse_split_suffix(const std::string& filename, std::string& stem, int& shard_idx, int& shard_count) {
    // Matches "<stem>-NNNNN-of-MMMMM.gguf" (exactly 5 ASCII digits each)
    const std::string suf = ".gguf";
    if (filename.size() <= 19) return false;  // min: "x-00001-of-00001.gguf" (21 bytes)
    if (filename.compare(filename.size() - suf.size(), suf.size(), suf) != 0) return false;
    const size_t base = filename.size() - suf.size();  // points at ".gguf"
    if (base < 16) return false;
    const size_t p_cnt = base - 5;
    const size_t p_of = p_cnt - 4;
    const size_t p_idx = p_of - 5;
    const size_t p_dash = p_idx - 1;
    if (p_dash == 0 || filename[p_dash] != '-') return false;
    if (filename.compare(p_of, 4, "-of-") != 0) return false;
    auto parse5 = [&](size_t off, int& out) -> bool {
        int val = 0;
        for (int i = 0; i < 5; ++i) {
            const char c = filename[off + (size_t)i];
            if (c < '0' || c > '9') return false;
            val = val * 10 + (c - '0');
        }
        out = val;
        return true;
    };
    if (!parse5(p_idx, shard_idx) || !parse5(p_cnt, shard_count)) return false;
    if (shard_idx < 1 || shard_count < 1 || shard_idx > shard_count) return false;
    stem = filename.substr(0, p_dash);
    return true;
}

}  // namespace gguf_detail

// ---- Tensor suffix helpers ----
inline bool ends_with_scale_suffix(const std::string& name) {
    return name.size() > 6 && name.compare(name.size() - 6, 6, ".scale") == 0;
}

inline std::string scale_to_weight_name(const std::string& scale_name) {
    if (!ends_with_scale_suffix(scale_name)) return scale_name;
    return scale_name.substr(0, scale_name.size() - 6) + ".weight";
}

// ---- Canonical GGUF -> hy4 (.strata) tensor name mapping ----
inline std::string map_hy4_gguf_tensor_name(const std::string& g) {
    if (g == "token_embd.weight") return "model.embed_tokens.weight";
    if (g == "output.weight") return "lm_head.weight";
    if (g == "output_norm.weight") return "model.norm.weight";
    if (g == "output_hc_fn.weight") return "model.hc_head.hc_head_fn";
    if (g == "output_hc_scale.weight") return "model.hc_head.hc_head_scale";
    if (g == "output_hc_base.weight") return "model.hc_head.hc_head_base";
    if (g == "per_layer_token_embd.weight") return g;  // inline Q4_0 Engram table

    if (g.rfind("blk.", 0) == 0) {
        const size_t dot2 = g.find('.', 4);
        if (dot2 != std::string::npos) {
            const std::string lstr = g.substr(4, dot2 - 4);
            bool all_digits = !lstr.empty();
            for (char ch : lstr) {
                if (!std::isdigit((unsigned char)ch)) { all_digits = false; break; }
            }
            if (all_digits) {
                const std::string suf = g.substr(dot2 + 1);
                const std::string pf = "model.layers." + lstr + ".";
                if (suf == "attn_norm.weight") return pf + "input_layernorm.weight";
                if (suf == "post_attention_norm.weight") return pf + "self_attn.post_proj_norm.weight";
                if (suf == "ffn_norm.weight") return pf + "post_attention_layernorm.weight";
                if (suf == "post_ffw_norm.weight") {
                    return (lstr == "0") ? (pf + "mlp.post_fc2_norm.weight")
                                         : (pf + "mlp.combine_output_norm.weight");
                }
                if (suf == "attn_q_a.weight") return pf + "self_attn.q_a_proj.weight";
                if (suf == "attn_q_a_norm.weight") return pf + "self_attn.q_a_layernorm.weight";
                if (suf == "attn_q_b.weight") return pf + "self_attn.q_b_proj.weight";
                if (suf == "attn_kv_a_mqa.weight") return pf + "self_attn.kv_a_proj_with_mqa.weight";
                if (suf == "attn_kv_a_norm.weight") return pf + "self_attn.kv_a_layernorm.weight";
                if (suf == "attn_k_b.weight") return pf + "self_attn.k_b_proj.weight";
                if (suf == "attn_v_b.weight") return pf + "self_attn.v_b_proj.weight";
                if (suf == "attn_output.weight") return pf + "self_attn.o_proj.weight";
                if (suf == "attn_gate.weight") return pf + "self_attn.linear_gate.weight";
                if (suf == "attn_sinks.weight") return pf + "self_attn.learnable_sink_param";
                if (suf == "hc_attn_fn.weight") return pf + "hc_attn_layer.hc_pre.hc_fn";
                if (suf == "hc_attn_scale.weight") return pf + "hc_attn_layer.hc_pre.hc_scale";
                if (suf == "hc_attn_base.weight") return pf + "hc_attn_layer.hc_pre.hc_base";
                if (suf == "hc_ffn_fn.weight") return pf + "hc_mlp_layer.hc_pre.hc_fn";
                if (suf == "hc_ffn_scale.weight") return pf + "hc_mlp_layer.hc_pre.hc_scale";
                if (suf == "hc_ffn_base.weight") return pf + "hc_mlp_layer.hc_pre.hc_base";
                if (suf == "ffn_gate.weight") return pf + "mlp.gate_proj.weight";
                if (suf == "ffn_up.weight") return pf + "mlp.up_proj.weight";
                if (suf == "ffn_down.weight") return pf + "mlp.down_proj.weight";
                if (suf == "ffn_gate_inp.weight") return pf + "mlp.gate.weight";
                if (suf == "exp_probs_b.bias") return pf + "mlp.gate.e_score_correction_bias";
                if (suf == "ffn_gate_shexp.weight") return pf + "mlp.shared_experts.gate_proj.weight";
                if (suf == "ffn_up_shexp.weight") return pf + "mlp.shared_experts.up_proj.weight";
                if (suf == "ffn_down_shexp.weight") return pf + "mlp.shared_experts.down_proj.weight";
                if (suf == "ffn_routed_up.weight") return pf + "mlp.routed_expert_up_proj.weight";
                if (suf == "ffn_routed_down.weight") return pf + "mlp.routed_expert_down_proj.weight";
                if (suf == "ffn_gate_exps.weight") return pf + "mlp.experts.gate_proj.weight";
                if (suf == "ffn_up_exps.weight") return pf + "mlp.experts.up_proj.weight";
                if (suf == "ffn_down_exps.weight") return pf + "mlp.experts.down_proj.weight";
                if (suf == "indexer.attn_k.weight") return pf + "self_attn.compressed_indexer.token_key_projection.weight";
                if (suf == "indexer.k_norm.weight") return pf + "self_attn.compressed_indexer.token_key_norm.weight";
                if (suf == "indexer.attn_q_b.weight") return pf + "self_attn.compressed_indexer.query_projection.weight";
                if (suf == "indexer.proj.weight") return pf + "self_attn.compressed_indexer.head_weight_projection.weight";
                if (suf == "indexer_compressor_ape.weight") return pf + "self_attn.compressed_indexer.intra_group_ape";
                if (suf == "indexer_compressor_gate.weight") return pf + "self_attn.compressed_indexer.key_gate_projection.weight";
                if (suf == "indexer_compressor_norm.weight") return pf + "self_attn.compressed_indexer.key_norm.weight";
                if (suf == "indexer_compressor_value.weight") return pf + "self_attn.compressed_indexer.key_value_projection.weight";
                if (suf == "engram_gate.weight") return pf + "engram_layer.egate";
                if (suf == "engram_hc_scale.weight") return pf + "engram_layer.unified_per_hc_scales";
                if (suf == "engram_kv.weight") return pf + "engram_layer.kv_proj.weight";
                if (suf == "engram_kv_b.weight") return pf + "engram_layer.kv_proj.bias";
                if (suf == "engram_lookup_norm.weight") return pf + "engram_layer.lookup_per_head_norms.weight";
                if (suf == "engram_pre_gamma.weight") return pf + "engram_layer.unified_pre_gamma";
            }
        }
    }
    return g;
}

inline bool is_gguf_expert_tensor_name(const std::string& gguf_name) {
    return gguf_name.find(".ffn_gate_exps.weight") != std::string::npos ||
           gguf_name.find(".ffn_up_exps.weight") != std::string::npos ||
           gguf_name.find(".ffn_down_exps.weight") != std::string::npos;
}

inline bool is_gguf_hc_fn_mapped_name(const std::string& mapped_name) {
    return mapped_name == "model.hc_head.hc_head_fn" ||
           (mapped_name.size() > 6 && mapped_name.compare(mapped_name.size() - 6, 6, ".hc_fn") == 0);
}

inline bool is_gguf_engram_table_name(const std::string& gguf_name) {
    return gguf_name == "per_layer_token_embd.weight";
}

// ---- Canonical DFly2 (hy_v4_next_dfly) GGUF -> model.dfly_layers.* tensor name mapping ----
inline std::string map_hy4_dfly_gguf_tensor_name(const std::string& g) {
    if (g == "output_norm.weight") return "model.dfly_layers.final_norm.weight";
    if (g == "dfly_fusion_eh.weight") return "model.dfly_layers.mtp_fusion.eh_proj.weight";
    if (g == "dfly_fusion_enorm.weight") return "model.dfly_layers.mtp_fusion.enorm.weight";
    if (g == "dfly_fusion_hnorm.weight") return "model.dfly_layers.mtp_fusion.hnorm.weight";
    if (g == "dfly_fusion_gate.weight") return "model.dfly_layers.mtp_fusion.gate";
    if (g == "dfly_correction_down.weight") return "model.dfly_layers.hidden_correction.down_proj.weight";
    if (g == "dfly_correction_gate.weight") return "model.dfly_layers.hidden_correction.gate_proj.weight";
    if (g == "dfly_correction_up.weight") return "model.dfly_layers.hidden_correction.up_proj.weight";
    if (g == "dfly_correction_enorm.weight") return "model.dfly_layers.hidden_correction.embed_norm.weight";
    if (g == "dfly_correction_hnorm.weight") return "model.dfly_layers.hidden_correction.hidden_norm.weight";
    if (g == "dfly_confidence.weight") return "model.dfly_layers.confidence_head.proj.weight";
    if (g == "dfly_confidence.bias") return "model.dfly_layers.confidence_head.proj.bias";

    if (g.rfind("blk.", 0) == 0) {
        const size_t dot2 = g.find('.', 4);
        if (dot2 != std::string::npos) {
            const std::string lstr = g.substr(4, dot2 - 4);
            bool all_digits = !lstr.empty();
            for (char ch : lstr) {
                if (!std::isdigit((unsigned char)ch)) { all_digits = false; break; }
            }
            if (all_digits) {
                const std::string suf = g.substr(dot2 + 1);
                const std::string pf = "model.dfly_layers." + lstr + ".";
                if (suf == "attn_norm.weight") return pf + "input_layernorm.weight";
                if (suf == "post_attention_norm.weight") return pf + "self_attn.post_proj_norm.weight";
                if (suf == "ffn_norm.weight") return pf + "post_attention_layernorm.weight";
                if (suf == "ffn_gate.weight") return pf + "mlp.gate_proj.weight";
                if (suf == "ffn_up.weight") return pf + "mlp.up_proj.weight";
                if (suf == "ffn_down.weight") return pf + "mlp.down_proj.weight";
                if (suf == "attn_q_a.weight") return pf + "self_attn.q_a_proj.weight";
                if (suf == "attn_q_a_norm.weight") return pf + "self_attn.q_a_layernorm.weight";
                if (suf == "attn_q_b.weight") return pf + "self_attn.q_b_proj.weight";
                if (suf == "attn_kv_a_mqa.weight") return pf + "self_attn.kv_a_proj_with_mqa.weight";
                if (suf == "attn_kv_a_norm.weight") return pf + "self_attn.kv_a_layernorm.weight";
                if (suf == "attn_k_b.weight") return pf + "self_attn.k_b_proj.weight";
                if (suf == "attn_v_b.weight") return pf + "self_attn.v_b_proj.weight";
                if (suf == "attn_output.weight") return pf + "self_attn.o_proj.weight";
                if (suf == "attn_gate.weight") return pf + "self_attn.linear_gate.weight";
                if (suf == "attn_sinks.weight") return pf + "self_attn.learnable_sink_param";
            }
        }
    }
    return g;
}

// ---- Canonical DFly2-B6 (hy4_angelspec_draft, 3L 128E top-3 MoE, 0-draft-KV, 88 tensors) GGUF -> model.dfly_b6.* mapping ----
inline std::string map_hy4_dfly_b6_gguf_tensor_name(const std::string& g) {
    if (g == "output_norm.weight") return "model.dfly_b6.final_norm.weight";
    if (g == "dfly_fusion_eh.weight") return "model.dfly_b6.mtp_fusion.eh_proj.weight";
    if (g == "dfly_fusion_enorm.weight") return "model.dfly_b6.mtp_fusion.enorm.weight";
    if (g == "dfly_fusion_hnorm.weight") return "model.dfly_b6.mtp_fusion.hnorm.weight";
    if (g == "dfly_fusion_gate.weight") return "model.dfly_b6.mtp_fusion.gate";
    if (g == "dfly_correction_down.weight") return "model.dfly_b6.hidden_correction.down_proj.weight";
    if (g == "dfly_correction_gate.weight") return "model.dfly_b6.hidden_correction.gate_proj.weight";
    if (g == "dfly_correction_up.weight") return "model.dfly_b6.hidden_correction.up_proj.weight";
    if (g == "dfly_correction_enorm.weight") return "model.dfly_b6.hidden_correction.embed_norm.weight";
    if (g == "dfly_correction_hnorm.weight") return "model.dfly_b6.hidden_correction.hidden_norm.weight";
    if (g == "dfly_correction_attn_block_gate.weight") return "model.dfly_b6.hidden_correction.attention.block_gate.weight";
    if (g == "dfly_correction_attn_block_gate.bias") return "model.dfly_b6.hidden_correction.attention.block_gate_bias";
    if (g == "dfly_correction_attn_block_rel.bias") return "model.dfly_b6.hidden_correction.attention.block_rel_bias";
    if (g == "dfly_correction_attn_block_sink.weight") return "model.dfly_b6.hidden_correction.attention.block_sink";
    if (g == "dfly_correction_attn_kv_a_norm.weight") return "model.dfly_b6.hidden_correction.attention.kv_a_layernorm.weight";
    if (g == "dfly_correction_attn_kv_b.weight") return "model.dfly_b6.hidden_correction.attention.kv_b_proj.weight";
    if (g == "dfly_correction_attn_kv_in.weight") return "model.dfly_b6.hidden_correction.attention.kv_in.weight";
    if (g == "dfly_correction_attn_sinks.weight") return "model.dfly_b6.hidden_correction.attention.learnable_sink_param";
    if (g == "dfly_correction_attn_output.weight") return "model.dfly_b6.hidden_correction.attention.o_proj.weight";
    if (g == "dfly_correction_attn_q_a_norm.weight") return "model.dfly_b6.hidden_correction.attention.q_a_layernorm.weight";
    if (g == "dfly_correction_attn_q_b.weight") return "model.dfly_b6.hidden_correction.attention.q_b_proj.weight";
    if (g == "dfly_correction_attn_q_in.weight") return "model.dfly_b6.hidden_correction.attention.q_in.weight";

    if (g.rfind("blk.", 0) == 0) {
        const size_t dot2 = g.find('.', 4);
        if (dot2 != std::string::npos) {
            const std::string lstr = g.substr(4, dot2 - 4);
            bool all_digits = !lstr.empty();
            for (char ch : lstr) {
                if (!std::isdigit((unsigned char)ch)) { all_digits = false; break; }
            }
            if (all_digits) {
                const std::string suf = g.substr(dot2 + 1);
                const std::string pf = "model.dfly_b6." + lstr + ".";
                if (suf == "attn_norm.weight") return pf + "input_layernorm.weight";
                if (suf == "ffn_norm.weight") return pf + "post_attention_layernorm.weight";
                if (suf == "post_attention_norm.weight") return pf + "self_attn.post_proj_norm.weight";
                if (suf == "post_ffw_norm.weight") return pf + "mlp.combine_output_norm.weight";
                if (suf == "attn_q_a.weight") return pf + "self_attn.q_a_proj.weight";
                if (suf == "attn_q_a_norm.weight") return pf + "self_attn.q_a_layernorm.weight";
                if (suf == "attn_q_b.weight") return pf + "self_attn.q_b_proj.weight";
                if (suf == "attn_kv_a_mqa.weight") return pf + "self_attn.kv_a_proj_with_mqa.weight";
                if (suf == "attn_kv_a_norm.weight") return pf + "self_attn.kv_a_layernorm.weight";
                if (suf == "attn_kv_b.weight") return pf + "self_attn.kv_b_proj.weight";
                if (suf == "attn_gate.weight") return pf + "self_attn.linear_gate.weight";
                if (suf == "attn_output.weight") return pf + "self_attn.o_proj.weight";
                if (suf == "attn_sinks.weight") return pf + "self_attn.learnable_sink_param";
                if (suf == "exp_probs_b.bias") return pf + "mlp.expert_bias";
                if (suf == "ffn_gate_inp.weight") return pf + "mlp.gate.weight";
                if (suf == "ffn_gate_up_exps.weight") return pf + "mlp.experts.gate_up_proj";
                if (suf == "ffn_down_exps.weight") return pf + "mlp.experts.down_proj";
                if (suf == "ffn_routed_down.weight") return pf + "mlp.routed_expert_down_proj.weight";
                if (suf == "ffn_routed_up.weight") return pf + "mlp.routed_expert_up_proj.weight";
                if (suf == "ffn_down_shexp.weight") return pf + "mlp.shared_experts.down_proj.weight";
                if (suf == "ffn_gate_shexp.weight") return pf + "mlp.shared_experts.gate_proj.weight";
                if (suf == "ffn_up_shexp.weight") return pf + "mlp.shared_experts.up_proj.weight";
            }
        }
    }
    return g;
}

struct DflyCfg {
    int schema_version = 0;
    int block_size = 8;
    int block_count = 5;
    int context_length = 0;
    int hidden = 3072;
    int ffn_hidden = 9216;
    int heads = 32;
    int heads_kv = 1;
    int q_lora = 1024;
    int kv_lora = 512;
    int key_len = 576;
    int value_len = 512;
    int qk_head = 256;
    int v_head = 256;
    int qk_rope = 64;
    double rope_theta = 1e7;
    float rms_eps = 1e-5f;
    std::vector<int> target_kv_layers;
    std::vector<int> target_index_layers;
    int target_index_top_k = 2048;
    int hidden_corr_len = 3072;
    bool has_confidence_head = true;
    bool causal = true;
    std::string mtp_fusion = "slot0";
    std::string rope_layout = "norm_adjacent";
    int mask_token_id = 120009;
    // P2b (hy4_angelspec_draft) MoE + 0-draft-KV + attentive_correction fields:
    bool is_b6 = false;
    bool sample_from_anchor = false;
    bool gated_mla = true;
    std::string gating_type = "elementwise";
    bool learnable_sink = true;
    bool attn_post_proj_norm = true;
    std::string draft_mlp_type = "dense";
    int expert_count = 0;
    int expert_used_count = 0;
    int moe_intermediate_size = 0;
    int routed_expert_hidden_size = 0;
    int num_shared_experts = 0;
    bool route_norm = false;
    float router_scaling_factor = 1.0f;
    float swiglu_limit = 10.0f;
    bool sandwich_norm = false;
    std::string hidden_act = "silu";
    int num_target_layers = 0;
    int target_hidden_size = 0;
    int target_num_hidden_layers = 0;
    std::vector<int> target_layer_ids;
    bool enable_hidden_correction = true;
    bool attentive_correction = false;
    int attentive_correction_source_layer = -1;
    bool attentive_correction_block_keys = false;
    std::string attentive_correction_block_mode;
    std::string attentive_correction_block_kv_in;
    bool mrope_interleaved = false;
    std::vector<int> mrope_section;
    int vocab_size = 0;
    int bos_token_id = 0;
    int eos_token_id = 0;
    int pad_token_id = 0;
};

// ---- Path detection & multi-shard discovery ----
inline bool is_gguf_path(const std::string& path) {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (fs::is_regular_file(path, ec)) {
        const std::string ext = fs::path(path).extension().string();
        std::string lo = ext;
        for (char& ch : lo) ch = (char)std::tolower((unsigned char)ch);
        return lo == ".gguf";
    }
    if (fs::is_directory(path, ec)) {
        for (const auto& ent : fs::directory_iterator(path, ec)) {
            if (ent.is_regular_file(ec)) {
                std::string lo = ent.path().extension().string();
                for (char& ch : lo) ch = (char)std::tolower((unsigned char)ch);
                if (lo == ".gguf") return true;
            }
        }
    }
    return false;
}

inline bool discover_gguf_shards(const std::string& path, std::vector<std::string>& out_shards, std::string& err) {
    namespace fs = std::filesystem;
    out_shards.clear();
    std::error_code ec;
    const fs::path p(path);
    if (!fs::exists(p, ec)) {
        err = "GGUF path does not exist: " + path;
        return false;
    }
    if (fs::is_directory(p, ec)) {
        std::vector<fs::path> ggufs;
        for (const auto& ent : fs::directory_iterator(p, ec)) {
            if (ec) { err = "failed to iterate directory: " + path; return false; }
            if (!ent.is_regular_file(ec)) continue;
            std::string lo = ent.path().extension().string();
            for (char& ch : lo) ch = (char)std::tolower((unsigned char)ch);
            if (lo == ".gguf") ggufs.push_back(ent.path());
        }
        if (ggufs.empty()) { err = "no .gguf files found in directory: " + path; return false; }
        std::sort(ggufs.begin(), ggufs.end());
        // If directory contains split shards, validate stem/index/count contiguity
        std::string stem0;
        int idx0 = 0, cnt0 = 0;
        if (gguf_detail::parse_split_suffix(ggufs[0].filename().string(), stem0, idx0, cnt0)) {
            std::map<int, std::string> by_idx;
            for (const auto& gp : ggufs) {
                std::string st;
                int si = 0, sc = 0;
                if (gguf_detail::parse_split_suffix(gp.filename().string(), st, si, sc) && st == stem0) {
                    if (sc != cnt0) { err = "inconsistent GGUF shard count in " + gp.string(); return false; }
                    if (by_idx.count(si)) { err = "duplicate GGUF shard index " + std::to_string(si); return false; }
                    by_idx[si] = gp.string();
                }
            }
            if ((int)by_idx.size() != cnt0) {
                err = "missing GGUF shard(s): found " + std::to_string(by_idx.size()) + " of " + std::to_string(cnt0);
                return false;
            }
            for (int i = 1; i <= cnt0; ++i) {
                auto it = by_idx.find(i);
                if (it == by_idx.end()) { err = "missing GGUF shard " + std::to_string(i) + " of " + std::to_string(cnt0); return false; }
                out_shards.push_back(it->second);
            }
            return true;
        }
        if (ggufs.size() > 1) {
            err = "multiple non-split .gguf files in directory " + path + "; pass explicit shard path";
            return false;
        }
        out_shards.push_back(ggufs[0].string());
        return true;
    }
    if (!fs::is_regular_file(p, ec)) {
        err = "GGUF path is neither a regular file nor directory: " + path;
        return false;
    }
    std::string stem;
    int idx = 0, cnt = 0;
    if (!gguf_detail::parse_split_suffix(p.filename().string(), stem, idx, cnt)) {
        out_shards.push_back(p.string());
        return true;
    }
    const fs::path dir = p.parent_path().empty() ? fs::path(".") : p.parent_path();
    for (int i = 1; i <= cnt; ++i) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "-%05d-of-%05d.gguf", i, cnt);
        const fs::path sp = dir / (stem + buf);
        if (!fs::is_regular_file(sp, ec)) {
            err = "missing GGUF shard: " + sp.string();
            return false;
        }
        out_shards.push_back(sp.string());
    }
    return true;
}

// ---- Parsed GGUF tensor record ----
struct GgufTensorEntry {
    std::string gguf_name;
    std::string mapped_name;
    std::vector<uint64_t> dims;   // GGUF order: dims[0] varies fastest (K)
    uint32_t ggml_type = 0;
    int fmt = -1;
    uint32_t shard_idx = 0;
    uint64_t data_offset = 0;     // relative to shard data section
    uint64_t file_offset = 0;     // absolute byte offset in shard file
    uint64_t bytes = 0;

    // Companion F32 .scale tensor (for ROCmFPX types 101 / 103)
    bool has_scale = false;
    std::string scale_name;
    uint32_t scale_shard_idx = 0;
    uint64_t scale_file_offset = 0;
    uint64_t scale_bytes = 0;
    uint64_t scale_count = 0;
    float tensor_scale = 1.0f;    // loaded scalar when scale_count == 1
};

// Overflow-safe byte offset & size of expert slice `expert_id` in a 3D GGUF tensor shaped (K, N, E).
inline bool gguf_expert_slice(const GgufTensorEntry& t, uint64_t expert_id, uint64_t& abs_file_off, uint64_t& slice_bytes, std::string& err) {
    if (t.dims.size() != 3) { err = "gguf_expert_slice: tensor is not 3D: " + t.gguf_name; return false; }
    if (expert_id >= t.dims[2]) { err = "gguf_expert_slice: expert_id out of range for " + t.gguf_name; return false; }
    uint64_t rb = 0;
    if (!gguf_hy4_row_bytes(t.ggml_type, t.dims[0], rb)) { err = "gguf_expert_slice: bad row geometry for " + t.gguf_name; return false; }
    if (t.dims[1] > std::numeric_limits<uint64_t>::max() / rb) { err = "gguf_expert_slice: slice size overflow for " + t.gguf_name; return false; }
    const uint64_t sb = rb * t.dims[1];
    if (expert_id > std::numeric_limits<uint64_t>::max() / sb) { err = "gguf_expert_slice: offset overflow for " + t.gguf_name; return false; }
    const uint64_t rel = expert_id * sb;
    if (rel > t.bytes || sb > t.bytes - rel) { err = "gguf_expert_slice: slice exceeds tensor bytes for " + t.gguf_name; return false; }
    if (t.file_offset > std::numeric_limits<uint64_t>::max() - rel) { err = "gguf_expert_slice: file offset overflow"; return false; }
    abs_file_off = t.file_offset + rel;
    slice_bytes = sb;
    return true;
}

struct GgufShardMeta {
    std::string path;
    uint64_t file_size = 0;
    uint64_t data_offset = 0;
    uint64_t alignment = 32;
    uint64_t tensor_count = 0;
};

struct GgufModelIndex {
    std::vector<std::string> shard_paths;
    std::vector<GgufShardMeta> shard_meta;
    std::string architecture;
    std::string model_name;
    uint32_t file_type = 0;
    std::string chat_template;

    Cfg cfg;
    DflyCfg dfly_cfg;
    bool is_dfly = false;
    EngramCfg engram_cfg;
    EngramMeta engram_meta;
    bool has_engram_meta = false;

    std::unordered_map<std::string, GgufTensorEntry> tensors;
    std::unordered_map<std::string, std::string> by_mapped_name;  // mapped -> gguf_name

    // Inline Q4_0 Engram table (per_layer_token_embd.weight)
    bool has_engram_table = false;
    uint32_t engram_table_shard_idx = 0;
    uint64_t engram_table_file_offset = 0;
    uint64_t engram_table_rows = 0;
    uint64_t engram_table_dim = 0;
    uint32_t engram_table_type = 0;

    const GgufTensorEntry* find_gguf(const std::string& name) const {
        auto it = tensors.find(name);
        return it == tensors.end() ? nullptr : &it->second;
    }
    const GgufTensorEntry* find_mapped(const std::string& mapped_name) const {
        auto it = by_mapped_name.find(mapped_name);
        if (it == by_mapped_name.end()) return nullptr;
        return find_gguf(it->second);
    }
};

// Bounded read of raw bytes from a shard file.
inline bool read_gguf_range(const std::string& shard_path, uint64_t file_offset, void* dst, size_t nbytes, std::string& err) {
    if (nbytes == 0) return true;
    if (!dst) { err = "read_gguf_range: null destination"; return false; }
    FILE* f = std::fopen(shard_path.c_str(), "rb");
    if (!f) { err = "read_gguf_range: cannot open " + shard_path; return false; }
    uint64_t fsz = 0;
    if (!gguf_detail::file_size_of(f, fsz)) { std::fclose(f); err = "read_gguf_range: stat failed for " + shard_path; return false; }
    if (nbytes > fsz || file_offset > fsz - nbytes) {
        std::fclose(f);
        err = "read_gguf_range: out of bounds in " + shard_path;
        return false;
    }
    if (gguf_detail::seek_abs(f, file_offset) != 0 || std::fread(dst, 1, nbytes, f) != nbytes) {
        std::fclose(f);
        err = "read_gguf_range: short read in " + shard_path;
        return false;
    }
    std::fclose(f);
    return true;
}

inline bool read_gguf_scale_values(const GgufModelIndex& idx, const GgufTensorEntry& t, std::vector<float>& out, std::string& err) {
    out.clear();
    if (!t.has_scale) {
        out.push_back(1.0f);
        return true;
    }
    if (t.scale_shard_idx >= idx.shard_paths.size()) {
        err = "read_gguf_scale_values: invalid shard idx for " + t.scale_name;
        return false;
    }
    if (t.scale_count == 0 || t.scale_bytes != t.scale_count * 4u) {
        err = "read_gguf_scale_values: bad scale byte size for " + t.scale_name;
        return false;
    }
    std::vector<uint8_t> raw((size_t)t.scale_bytes);
    if (!read_gguf_range(idx.shard_paths[t.scale_shard_idx], t.scale_file_offset, raw.data(), raw.size(), err)) return false;
    out.resize((size_t)t.scale_count);
    for (uint64_t i = 0; i < t.scale_count; ++i) {
        const float v = hy4_u32_as_f32(hy4_ld_u32_le(raw.data() + (size_t)i * 4));
        if (!std::isfinite(v)) {
            err = "read_gguf_scale_values: non-finite scale in " + t.scale_name;
            return false;
        }
        out[(size_t)i] = v;
    }
    return true;
}

inline bool parse_hy4_dfly_gguf_metadata(const std::map<std::string, gguf_detail::KvVal>& kvs, GgufModelIndex& idx, std::string& err) {
    auto get = [&](const std::string& k) -> const gguf_detail::KvVal* {
        auto it = kvs.find(k);
        return it == kvs.end() ? nullptr : &it->second;
    };
    idx.is_dfly = true;
    DflyCfg& d = idx.dfly_cfg;
    d = DflyCfg{};
    if (const auto* v = get("hy_v4_next_dfly.schema_version"); v && v->is_int()) d.schema_version = (int)v->as_i64();
    if (const auto* v = get("hy_v4_next_dfly.block_size"); v && v->is_int()) d.block_size = (int)v->as_i64();
    if (const auto* v = get("hy_v4_next_dfly.block_count"); v && v->is_int()) d.block_count = (int)v->as_i64();
    if (const auto* v = get("hy_v4_next_dfly.context_length"); v && v->is_int()) d.context_length = (int)v->as_i64();
    if (const auto* v = get("hy_v4_next_dfly.embedding_length"); v && v->is_int()) d.hidden = (int)v->as_i64();
    if (const auto* v = get("hy_v4_next_dfly.feed_forward_length"); v && v->is_int()) d.ffn_hidden = (int)v->as_i64();
    if (const auto* v = get("hy_v4_next_dfly.attention.head_count"); v && v->is_int()) d.heads = (int)v->as_i64();
    if (const auto* v = get("hy_v4_next_dfly.attention.head_count_kv"); v && v->is_int()) d.heads_kv = (int)v->as_i64();
    if (const auto* v = get("hy_v4_next_dfly.attention.q_lora_rank"); v && v->is_int()) d.q_lora = (int)v->as_i64();
    if (const auto* v = get("hy_v4_next_dfly.attention.kv_lora_rank"); v && v->is_int()) d.kv_lora = (int)v->as_i64();
    if (const auto* v = get("hy_v4_next_dfly.attention.key_length"); v && v->is_int()) d.key_len = (int)v->as_i64();
    if (const auto* v = get("hy_v4_next_dfly.attention.value_length"); v && v->is_int()) d.value_len = (int)v->as_i64();
    if (const auto* v = get("hy_v4_next_dfly.attention.key_length_mla"); v && v->is_int()) d.qk_head = (int)v->as_i64();
    if (const auto* v = get("hy_v4_next_dfly.attention.value_length_mla"); v && v->is_int()) d.v_head = (int)v->as_i64();
    if (const auto* v = get("hy_v4_next_dfly.rope.dimension_count"); v && v->is_int()) d.qk_rope = (int)v->as_i64();
    if (const auto* v = get("hy_v4_next_dfly.rope.freq_base")) d.rope_theta = v->as_f64();
    if (const auto* v = get("hy_v4_next_dfly.attention.layer_norm_rms_epsilon")) d.rms_eps = (float)v->as_f64();
    if (const auto* v = get("hy_v4_next_dfly.target_index_top_k"); v && v->is_int()) d.target_index_top_k = (int)v->as_i64();
    if (const auto* v = get("hy_v4_next_dfly.hidden_correction_length"); v && v->is_int()) d.hidden_corr_len = (int)v->as_i64();
    if (const auto* v = get("hy_v4_next_dfly.has_confidence_head"); v && v->type == gguf_detail::GV_BOOL) d.has_confidence_head = v->b;
    if (const auto* v = get("hy_v4_next_dfly.attention.causal"); v && v->type == gguf_detail::GV_BOOL) d.causal = v->b;
    if (const auto* v = get("hy_v4_next_dfly.mtp_fusion"); v && v->type == gguf_detail::GV_STRING) d.mtp_fusion = v->s;
    if (const auto* v = get("hy_v4_next_dfly.rope_layout"); v && v->type == gguf_detail::GV_STRING) d.rope_layout = v->s;
    if (const auto* v = get("tokenizer.ggml.mask_token_id"); v && v->is_int()) d.mask_token_id = (int)v->as_i64();

    auto read_iarr = [&](const char* key, std::vector<int>& out) {
        const auto* a = get(key);
        if (!a || a->type != gguf_detail::GV_ARRAY) return;
        const size_t n = !a->ai.empty() ? a->ai.size() : a->au.size();
        out.resize(n);
        for (size_t i = 0; i < n; ++i) out[i] = !a->ai.empty() ? (int)a->ai[i] : (int)a->au[i];
    };
    read_iarr("hy_v4_next_dfly.target_kv_layers", d.target_kv_layers);
    read_iarr("hy_v4_next_dfly.target_index_layers", d.target_index_layers);

    if (d.block_count != 5) { err = "DFly2 GGUF block_count must be 5 (got " + std::to_string(d.block_count) + ")"; return false; }
    if (d.block_size < 2 || d.block_size > 8) { err = "DFly2 GGUF block_size must be in [2, 8] (got " + std::to_string(d.block_size) + ")"; return false; }
    if (d.hidden <= 0 || d.ffn_hidden <= 0 || d.heads != 32 || d.heads_kv != 1) {
        err = "DFly2 GGUF invalid attention/hidden dimensions";
        return false;
    }
    if (d.q_lora != 1024 || d.kv_lora != 512 || d.key_len != 576 || d.value_len != 512 || d.qk_head != 256 || d.v_head != 256 || d.qk_rope != 64) {
        err = "DFly2 GGUF unsupported MLA geometry";
        return false;
    }
    if (d.hidden_corr_len != d.hidden) { err = "DFly2 GGUF hidden_correction_length must equal embedding_length"; return false; }
    if (!d.has_confidence_head) { err = "DFly2 GGUF missing confidence_head"; return false; }
    if (!d.causal) { err = "DFly2 GGUF requires causal intra-block attention"; return false; }
    if (!d.mtp_fusion.empty() && d.mtp_fusion != "slot0") {
        err = "DFly2 GGUF unsupported mtp_fusion '" + d.mtp_fusion + "' (expected 'slot0')";
        return false;
    }
    if (!d.rope_layout.empty() && d.rope_layout != "norm_adjacent") {
        err = "DFly2 GGUF unsupported rope_layout '" + d.rope_layout + "' (expected 'norm_adjacent')";
        return false;
    }
    const std::vector<int> want_layers = {25, 29, 33, 37, 41};
    if (d.target_kv_layers != want_layers) {
        err = "DFly2 GGUF target_kv_layers must be [25, 29, 33, 37, 41]";
        return false;
    }
    if (!d.target_index_layers.empty() && d.target_index_layers != want_layers) {
        err = "DFly2 GGUF target_index_layers must match [25, 29, 33, 37, 41]";
        return false;
    }
    if (d.mask_token_id < 0) { err = "DFly2 GGUF invalid mask_token_id"; return false; }

    // Mirror key dimensions into idx.cfg so generic readers (--info etc.) see coherent values
    idx.cfg.n_layers = d.block_count;
    idx.cfg.hidden = d.hidden;
    idx.cfg.q_lora = d.q_lora;
    idx.cfg.kv_lora = d.kv_lora;
    idx.cfg.qk_head = d.qk_head;
    idx.cfg.v_head = d.v_head;
    idx.cfg.qk_rope = d.qk_rope;
    idx.cfg.qk_nope = d.qk_head - d.qk_rope;
    idx.cfg.rms_eps = d.rms_eps;
    idx.cfg.theta_sparse = d.rope_theta;
    idx.cfg.heads_sparse = d.heads;
    idx.cfg.index_topk = d.target_index_top_k;
    return true;
}

inline bool parse_hy4_dfly_b6_gguf_metadata(const std::map<std::string, gguf_detail::KvVal>& kvs, GgufModelIndex& idx, std::string& err) {
    auto get = [&](const std::string& k) -> const gguf_detail::KvVal* {
        auto it = kvs.find(k);
        return it == kvs.end() ? nullptr : &it->second;
    };
    idx.is_dfly = true;
    DflyCfg& d = idx.dfly_cfg;
    d = DflyCfg{};
    d.is_b6 = true;
    d.block_size = 6;
    d.block_count = 3;
    d.ffn_hidden = 14336;
    d.has_confidence_head = false;
    d.draft_mlp_type = "moe";
    const std::string p = "hy4_angelspec_draft.";
    if (const auto* v = get(p + "schema_version"); v && v->is_int()) d.schema_version = (int)v->as_i64();
    if (const auto* v = get(p + "block_size"); v && v->is_int()) d.block_size = (int)v->as_i64();
    if (const auto* v = get(p + "block_count"); v && v->is_int()) d.block_count = (int)v->as_i64();
    if (const auto* v = get(p + "sample_from_anchor"); v && v->type == gguf_detail::GV_BOOL) d.sample_from_anchor = v->b;
    if (const auto* v = get(p + "vocab_size"); v && v->is_int()) d.vocab_size = (int)v->as_i64();
    if (const auto* v = get(p + "context_length"); v && v->is_int()) d.context_length = (int)v->as_i64();
    if (const auto* v = get(p + "embedding_length"); v && v->is_int()) d.hidden = (int)v->as_i64();
    if (const auto* v = get(p + "feed_forward_length"); v && v->is_int()) d.ffn_hidden = (int)v->as_i64();
    if (const auto* v = get(p + "attention.head_count"); v && v->is_int()) d.heads = (int)v->as_i64();
    if (const auto* v = get(p + "attention.head_count_kv"); v && v->is_int()) d.heads_kv = (int)v->as_i64();
    if (const auto* v = get(p + "attention.q_lora_rank"); v && v->is_int()) d.q_lora = (int)v->as_i64();
    if (const auto* v = get(p + "attention.kv_lora_rank"); v && v->is_int()) d.kv_lora = (int)v->as_i64();
    if (const auto* v = get(p + "attention.key_length"); v && v->is_int()) d.key_len = (int)v->as_i64();
    if (const auto* v = get(p + "attention.value_length"); v && v->is_int()) d.value_len = (int)v->as_i64();
    if (const auto* v = get(p + "attention.key_length_mla"); v && v->is_int()) d.qk_head = (int)v->as_i64();
    if (const auto* v = get(p + "attention.value_length_mla"); v && v->is_int()) d.v_head = (int)v->as_i64();
    if (const auto* v = get(p + "attention.layer_norm_rms_epsilon")) d.rms_eps = (float)v->as_f64();
    if (const auto* v = get(p + "attention.gated_mla"); v && v->type == gguf_detail::GV_BOOL) d.gated_mla = v->b;
    if (const auto* v = get(p + "attention.gating_type"); v && v->type == gguf_detail::GV_STRING) d.gating_type = v->s;
    if (const auto* v = get(p + "attention.learnable_sink"); v && v->type == gguf_detail::GV_BOOL) d.learnable_sink = v->b;
    if (const auto* v = get(p + "attention.post_proj_norm"); v && v->type == gguf_detail::GV_BOOL) d.attn_post_proj_norm = v->b;
    if (const auto* v = get(p + "attention.causal"); v && v->type == gguf_detail::GV_BOOL) d.causal = v->b;
    if (const auto* v = get(p + "draft_mlp_type"); v && v->type == gguf_detail::GV_STRING) d.draft_mlp_type = v->s;
    if (const auto* v = get(p + "expert_count"); v && v->is_int()) d.expert_count = (int)v->as_i64();
    if (const auto* v = get(p + "expert_used_count"); v && v->is_int()) d.expert_used_count = (int)v->as_i64();
    if (const auto* v = get(p + "expert_feed_forward_length"); v && v->is_int()) d.moe_intermediate_size = (int)v->as_i64();
    if (const auto* v = get(p + "routed_expert_hidden_size"); v && v->is_int()) d.routed_expert_hidden_size = (int)v->as_i64();
    if (const auto* v = get(p + "expert_shared_count"); v && v->is_int()) d.num_shared_experts = (int)v->as_i64();
    if (const auto* v = get(p + "route_norm"); v && v->type == gguf_detail::GV_BOOL) d.route_norm = v->b;
    if (const auto* v = get(p + "router_scaling_factor")) d.router_scaling_factor = (float)v->as_f64();
    if (const auto* v = get(p + "swiglu_limit")) d.swiglu_limit = (float)v->as_f64();
    if (const auto* v = get(p + "sandwich_norm"); v && v->type == gguf_detail::GV_BOOL) d.sandwich_norm = v->b;
    if (const auto* v = get(p + "hidden_act"); v && v->type == gguf_detail::GV_STRING) d.hidden_act = v->s;
    if (const auto* v = get(p + "num_target_layers"); v && v->is_int()) d.num_target_layers = (int)v->as_i64();
    if (const auto* v = get(p + "target_hidden_size"); v && v->is_int()) d.target_hidden_size = (int)v->as_i64();
    if (const auto* v = get(p + "target_num_hidden_layers"); v && v->is_int()) d.target_num_hidden_layers = (int)v->as_i64();
    if (const auto* v = get(p + "target_index_top_k"); v && v->is_int()) d.target_index_top_k = (int)v->as_i64();
    if (const auto* v = get(p + "rope.dimension_count"); v && v->is_int()) d.qk_rope = (int)v->as_i64();
    if (const auto* v = get(p + "rope.freq_base")) d.rope_theta = v->as_f64();
    if (const auto* v = get(p + "rope.mrope_interleaved"); v && v->type == gguf_detail::GV_BOOL) d.mrope_interleaved = v->b;
    if (const auto* v = get(p + "mtp_fusion"); v && v->type == gguf_detail::GV_STRING) d.mtp_fusion = v->s;
    if (const auto* v = get(p + "enable_hidden_correction"); v && v->type == gguf_detail::GV_BOOL) d.enable_hidden_correction = v->b;
    if (const auto* v = get(p + "hidden_correction_length"); v && v->is_int()) d.hidden_corr_len = (int)v->as_i64();
    if (const auto* v = get(p + "attentive_correction"); v && v->type == gguf_detail::GV_BOOL) d.attentive_correction = v->b;
    if (const auto* v = get(p + "attentive_correction_source_layer"); v && v->is_int()) d.attentive_correction_source_layer = (int)v->as_i64();
    if (const auto* v = get(p + "attentive_correction_block_keys"); v && v->type == gguf_detail::GV_BOOL) d.attentive_correction_block_keys = v->b;
    if (const auto* v = get(p + "attentive_correction_block_mode"); v && v->type == gguf_detail::GV_STRING) d.attentive_correction_block_mode = v->s;
    if (const auto* v = get(p + "attentive_correction_block_kv_in"); v && v->type == gguf_detail::GV_STRING) d.attentive_correction_block_kv_in = v->s;
    if (const auto* v = get(p + "has_confidence_head"); v && v->type == gguf_detail::GV_BOOL) d.has_confidence_head = v->b;
    if (const auto* v = get(p + "rope_layout"); v && v->type == gguf_detail::GV_STRING) d.rope_layout = v->s;
    if (const auto* v = get("tokenizer.ggml.mask_token_id"); v && v->is_int()) d.mask_token_id = (int)v->as_i64();
    if (const auto* v = get("tokenizer.ggml.bos_token_id"); v && v->is_int()) d.bos_token_id = (int)v->as_i64();
    if (const auto* v = get("tokenizer.ggml.eos_token_id"); v && v->is_int()) d.eos_token_id = (int)v->as_i64();
    if (const auto* v = get("tokenizer.ggml.pad_token_id"); v && v->is_int()) d.pad_token_id = (int)v->as_i64();

    auto read_iarr = [&](const std::string& key, std::vector<int>& out) {
        const auto* a = get(key);
        if (!a || a->type != gguf_detail::GV_ARRAY) return;
        const size_t n = !a->ai.empty() ? a->ai.size() : a->au.size();
        out.resize(n);
        for (size_t i = 0; i < n; ++i) out[i] = !a->ai.empty() ? (int)a->ai[i] : (int)a->au[i];
    };
    read_iarr(p + "target_layer_ids", d.target_layer_ids);
    read_iarr(p + "target_kv_layers", d.target_kv_layers);
    read_iarr(p + "target_index_layers", d.target_index_layers);
    read_iarr(p + "rope.mrope_section", d.mrope_section);

    if (d.block_count != 3) { err = "DFly2-B6 GGUF block_count must be 3 (got " + std::to_string(d.block_count) + ")"; return false; }
    if (d.block_size < 2 || d.block_size > 8) { err = "DFly2-B6 GGUF block_size must be in [2, 8] (got " + std::to_string(d.block_size) + ")"; return false; }
    if (d.hidden != 3072 || d.heads != 32 || d.heads_kv != 1) {
        err = "DFly2-B6 GGUF invalid attention/hidden dimensions";
        return false;
    }
    if (d.q_lora != 1024 || d.kv_lora != 512 || d.key_len != 576 || d.value_len != 512 || d.qk_head != 256 || d.v_head != 256 || d.qk_rope != 64) {
        err = "DFly2-B6 GGUF unsupported MLA geometry";
        return false;
    }
    if (d.draft_mlp_type != "moe") {
        err = "DFly2-B6 GGUF draft_mlp_type must be 'moe' (got '" + d.draft_mlp_type + "')";
        return false;
    }
    if (d.expert_count != 128 || d.expert_used_count != 3 || d.moe_intermediate_size != 1536 ||
        d.routed_expert_hidden_size != 1536 || d.num_shared_experts != 1) {
        err = "DFly2-B6 GGUF unsupported MoE geometry (expected 128E top-3, dim=1536, 1 shared)";
        return false;
    }
    if (!d.route_norm || !std::isfinite(d.router_scaling_factor) || d.router_scaling_factor <= 0.0f) {
        err = "DFly2-B6 GGUF requires route_norm=true and positive finite router_scaling_factor";
        return false;
    }
    if (!std::isfinite(d.swiglu_limit) || d.swiglu_limit <= 0.0f) {
        err = "DFly2-B6 GGUF requires positive finite swiglu_limit";
        return false;
    }
    if (!d.sandwich_norm) { err = "DFly2-B6 GGUF requires sandwich_norm=true"; return false; }
    if (!d.gated_mla || !d.learnable_sink || !d.attn_post_proj_norm || !d.causal) {
        err = "DFly2-B6 GGUF requires gated_mla, learnable_sink, post_proj_norm, causal";
        return false;
    }
    if (!d.attentive_correction || !d.enable_hidden_correction) {
        err = "DFly2-B6 GGUF requires attentive_correction=true and enable_hidden_correction=true";
        return false;
    }
    if (d.attentive_correction_block_mode != "gated") {
        err = "DFly2-B6 GGUF unsupported attentive_correction_block_mode '" + d.attentive_correction_block_mode + "' (expected 'gated')";
        return false;
    }
    if (d.attentive_correction_block_kv_in != "hidden_embed") {
        err = "DFly2-B6 GGUF unsupported attentive_correction_block_kv_in '" + d.attentive_correction_block_kv_in + "' (expected 'hidden_embed')";
        return false;
    }
    if (d.hidden_corr_len != d.hidden) { err = "DFly2-B6 GGUF hidden_correction_length must equal embedding_length"; return false; }
    if (!d.mtp_fusion.empty() && d.mtp_fusion != "slot0") {
        err = "DFly2-B6 GGUF unsupported mtp_fusion '" + d.mtp_fusion + "' (expected 'slot0')";
        return false;
    }
    if (!d.rope_layout.empty() && d.rope_layout != "norm_adjacent") {
        err = "DFly2-B6 GGUF unsupported rope_layout '" + d.rope_layout + "' (expected 'norm_adjacent')";
        return false;
    }
    const std::vector<int> want_kv = {33, 37, 41};
    const std::vector<int> want_hid = {32, 36, 40};
    if (d.target_kv_layers != want_kv) {
        err = "DFly2-B6 GGUF target_kv_layers must be [33, 37, 41]";
        return false;
    }
    if (!d.target_index_layers.empty() && d.target_index_layers != want_kv) {
        err = "DFly2-B6 GGUF target_index_layers must match [33, 37, 41]";
        return false;
    }
    if (d.target_layer_ids != want_hid) {
        err = "DFly2-B6 GGUF target_layer_ids must be [32, 36, 40]";
        return false;
    }
    if (d.mask_token_id < 0) { err = "DFly2-B6 GGUF invalid mask_token_id"; return false; }

    idx.cfg.n_layers = d.block_count;
    idx.cfg.hidden = d.hidden;
    idx.cfg.vocab = d.vocab_size > 0 ? d.vocab_size : 120832;
    idx.cfg.n_experts = d.expert_count;
    idx.cfg.top_k = d.expert_used_count;
    idx.cfg.routed_scale = d.router_scaling_factor;
    idx.cfg.swiglu_limit = d.swiglu_limit;
    idx.cfg.q_lora = d.q_lora;
    idx.cfg.kv_lora = d.kv_lora;
    idx.cfg.qk_head = d.qk_head;
    idx.cfg.v_head = d.v_head;
    idx.cfg.qk_rope = d.qk_rope;
    idx.cfg.qk_nope = d.qk_head - d.qk_rope;
    idx.cfg.rms_eps = d.rms_eps;
    idx.cfg.theta_sparse = d.rope_theta;
    idx.cfg.heads_sparse = d.heads;
    idx.cfg.index_topk = d.target_index_top_k;
    return true;
}

inline bool parse_hy4_gguf_metadata(const std::map<std::string, gguf_detail::KvVal>& kvs, GgufModelIndex& idx, std::string& err) {
    auto get = [&](const std::string& k) -> const gguf_detail::KvVal* {
        auto it = kvs.find(k);
        return it == kvs.end() ? nullptr : &it->second;
    };
    const auto* arch = get("general.architecture");
    if (!arch || arch->type != gguf_detail::GV_STRING) {
        err = "GGUF missing general.architecture";
        return false;
    }
    idx.architecture = arch->s;
    if (const auto* nm = get("general.name"); nm && nm->type == gguf_detail::GV_STRING) idx.model_name = nm->s;
    if (const auto* ft = get("general.file_type"); ft && ft->is_int()) idx.file_type = (uint32_t)ft->as_u64();
    if (const auto* ct = get("tokenizer.chat_template"); ct && ct->type == gguf_detail::GV_STRING) idx.chat_template = ct->s;
    if (idx.architecture == "hy_v4_next_dfly") {
        return parse_hy4_dfly_gguf_metadata(kvs, idx, err);
    }
    if (idx.architecture == "hy4_angelspec_draft") {
        return parse_hy4_dfly_b6_gguf_metadata(kvs, idx, err);
    }
    if (idx.architecture != "hy_v4_flash") {
        err = "GGUF unsupported architecture '" + idx.architecture + "' (expected 'hy_v4_flash', 'hy_v4_next_dfly', or 'hy4_angelspec_draft')";
        return false;
    }

    Cfg& c = idx.cfg;
    if (const auto* v = get("hy_v4_flash.block_count"); v && v->is_int()) c.n_layers = (int)v->as_i64();
    if (const auto* v = get("hy_v4_flash.embedding_length"); v && v->is_int()) c.hidden = (int)v->as_i64();
    if (const auto* v = get("hy_v4_flash.vocab_size"); v && v->is_int()) c.vocab = (int)v->as_i64();
    if (const auto* v = get("hy_v4_flash.expert_count"); v && v->is_int()) c.n_experts = (int)v->as_i64();
    if (const auto* v = get("hy_v4_flash.expert_used_count"); v && v->is_int()) c.top_k = (int)v->as_i64();
    if (const auto* v = get("hy_v4_flash.expert_weights_scale")) c.routed_scale = (float)v->as_f64();
    if (const auto* v = get("hy_v4_flash.attention.q_lora_rank"); v && v->is_int()) c.q_lora = (int)v->as_i64();
    if (const auto* v = get("hy_v4_flash.attention.kv_lora_rank"); v && v->is_int()) c.kv_lora = (int)v->as_i64();
    if (const auto* v = get("hy_v4_flash.attention.key_length_mla"); v && v->is_int()) c.qk_head = (int)v->as_i64();
    if (const auto* v = get("hy_v4_flash.attention.value_length_mla"); v && v->is_int()) c.v_head = (int)v->as_i64();
    if (const auto* v = get("hy_v4_flash.rope.dimension_count"); v && v->is_int()) c.qk_rope = (int)v->as_i64();
    if (c.qk_head > c.qk_rope) c.qk_nope = c.qk_head - c.qk_rope;
    if (const auto* v = get("hy_v4_flash.attention.layer_norm_rms_epsilon")) c.rms_eps = (float)v->as_f64();
    if (const auto* v = get("hy_v4_flash.attention.sliding_window"); v && v->is_int()) c.window = (int)v->as_i64();
    if (const auto* v = get("hy_v4_flash.attention.indexer.head_count"); v && v->is_int()) c.n_idx_head = (int)v->as_i64();
    if (const auto* v = get("hy_v4_flash.attention.indexer.key_length"); v && v->is_int()) c.idx_dim = (int)v->as_i64();
    if (const auto* v = get("hy_v4_flash.attention.indexer.top_k"); v && v->is_int()) c.index_topk = (int)v->as_i64();
    if (const auto* v = get("hy_v4_flash.attention.indexer.kpool"); v && v->is_int()) c.kpool = (int)v->as_i64();
    if (const auto* v = get("hy_v4_flash.rope.freq_base")) c.theta_sparse = v->as_f64();
    if (const auto* v = get("hy_v4_flash.rope.freq_base_swa")) c.theta_swa = v->as_f64();
    if (const auto* v = get("hy_v4_flash.hyper_connection.count"); v && v->is_int()) c.hc = (int)v->as_i64();
    if (const auto* v = get("hy_v4_flash.hyper_connection.epsilon")) c.hc_eps = (float)v->as_f64();
    if (const auto* v = get("hy_v4_flash.hyper_connection.magnitude")) c.hc_mag = (float)v->as_f64();
    if (const auto* v = get("tokenizer.ggml.bos_token_id"); v && v->is_int()) c.bos = (int)v->as_i64();
    if (const auto* v = get("tokenizer.ggml.eos_token_id"); v && v->is_int()) c.eos = (int)v->as_i64();

    if (c.n_layers <= 0 || c.hidden <= 0 || c.vocab <= 0) {
        err = "GGUF invalid hy_v4_flash core dimensions";
        return false;
    }

    if (const auto* sw = get("hy_v4_flash.swiglu_clamp_exp"); sw && !sw->af.empty()) {
        c.swiglu_limit = (float)sw->af[0];
    }

    c.is_swa.assign((size_t)c.n_layers, 0);
    if (const auto* swa = get("hy_v4_flash.attention.sliding_window_pattern"); swa && swa->type == gguf_detail::GV_ARRAY) {
        if ((int)swa->ab.size() != c.n_layers) {
            err = "GGUF sliding_window_pattern size mismatch";
            return false;
        }
        for (int i = 0; i < c.n_layers; ++i) c.is_swa[(size_t)i] = swa->ab[(size_t)i] ? 1 : 0;
    }

    if (const auto* hc_arr = get("hy_v4_flash.attention.head_count"); hc_arr && hc_arr->type == gguf_detail::GV_ARRAY) {
        const size_t n = !hc_arr->ai.empty() ? hc_arr->ai.size() : hc_arr->au.size();
        if ((int)n != c.n_layers) {
            err = "GGUF attention.head_count size mismatch";
            return false;
        }
        bool got_sparse = false, got_swa = false;
        for (int i = 0; i < c.n_layers; ++i) {
            const int h = !hc_arr->ai.empty() ? (int)hc_arr->ai[(size_t)i] : (int)hc_arr->au[(size_t)i];
            if (c.is_swa[(size_t)i]) {
                if (!got_swa) { c.heads_swa = h; got_swa = true; }
            } else {
                if (!got_sparse) { c.heads_sparse = h; got_sparse = true; }
            }
        }
    }

    // Engram / PLE metadata (optional for minimal synthetic tests, required when present)
    const auto* ple_layers = get("hy_v4_flash.ple.layers");
    if (ple_layers && ple_layers->type == gguf_detail::GV_ARRAY) {
        EngramCfg& ec = idx.engram_cfg;
        EngramMeta& em = idx.engram_meta;
        em = EngramMeta{};
        ec = EngramCfg{};

        const size_t nl = !ple_layers->ai.empty() ? ple_layers->ai.size() : ple_layers->au.size();
        ec.layers.resize(nl);
        for (size_t i = 0; i < nl; ++i) {
            ec.layers[i] = !ple_layers->ai.empty() ? (int)ple_layers->ai[i] : (int)ple_layers->au[i];
        }
        ec.n_mod = (int)nl;
        if (const auto* ng = get("hy_v4_flash.ple.ngram_size"); ng && ng->is_int()) ec.n_gram = (int)ng->as_i64();
        if (const auto* nh = get("hy_v4_flash.ple.heads_per_ngram"); nh && nh->is_int()) ec.n_head = (int)nh->as_i64();
        ec.n_cols = (ec.n_gram - 1) * ec.n_head;
        if (const auto* pid = get("hy_v4_flash.engram.pad_token_id"); pid && pid->is_int()) ec.pad_id = (int)pid->as_i64();

        if (const auto* tm = get("hy_v4_flash.engram.token_map"); tm && tm->type == gguf_detail::GV_ARRAY) {
            const size_t n = !tm->ai.empty() ? tm->ai.size() : tm->au.size();
            ec.token_map.resize(n);
            em.token_map.resize(n);
            for (size_t i = 0; i < n; ++i) {
                const int64_t val = !tm->ai.empty() ? tm->ai[i] : (int64_t)tm->au[i];
                ec.token_map[i] = val;
                em.token_map[i] = (int32_t)val;
            }
        }
        if (const auto* mu = get("hy_v4_flash.ple.layer_multipliers"); mu && mu->type == gguf_detail::GV_ARRAY) {
            const size_t n = !mu->ai.empty() ? mu->ai.size() : mu->au.size();
            ec.mult.resize(n);
            for (size_t i = 0; i < n; ++i) ec.mult[i] = !mu->ai.empty() ? (uint64_t)mu->ai[i] : mu->au[i];
        }
        if (const auto* pr = get("hy_v4_flash.ple.head_vocab_sizes"); pr && pr->type == gguf_detail::GV_ARRAY) {
            const size_t n = !pr->ai.empty() ? pr->ai.size() : pr->au.size();
            ec.primes.resize(n);
            for (size_t i = 0; i < n; ++i) ec.primes[i] = !pr->ai.empty() ? (uint64_t)pr->ai[i] : pr->au[i];
        }
        if (const auto* of = get("hy_v4_flash.ple.head_offsets"); of && of->type == gguf_detail::GV_ARRAY) {
            const size_t n = !of->ai.empty() ? of->ai.size() : of->au.size();
            ec.offs.resize(n);
            for (size_t i = 0; i < n; ++i) ec.offs[i] = !of->ai.empty() ? of->ai[i] : (int64_t)of->au[i];
        }

        em.n_mod = ec.n_mod;
        em.n_gram = ec.n_gram;
        em.n_head = ec.n_head;
        em.layers = ec.layers;
        em.pad_id = ec.pad_id;
        if (!em.token_map.empty()) {
            if (em.pad_id < 0 || (size_t)em.pad_id >= em.token_map.size()) {
                err = "GGUF engram.pad_token_id out of token_map bounds";
                return false;
            }
            em.pad_cid = em.token_map[(size_t)em.pad_id];
        }
        if (em.n_mod == ENGRAM_MODULES && ec.n_gram == 3 && ec.n_head * 2 == ENGRAM_COLS &&
            ec.mult.size() == (size_t)(ENGRAM_MODULES * 3) &&
            ec.primes.size() == (size_t)(ENGRAM_MODULES * ENGRAM_COLS) &&
            ec.offs.size() == (size_t)(ENGRAM_MODULES * ENGRAM_COLS)) {
            int64_t max_end = 0;
            for (int a = 0; a < ENGRAM_MODULES; ++a) {
                for (int b = 0; b < 3; ++b) em.mult[a][b] = ec.mult[(size_t)(a * 3 + b)];
                for (int h = 0; h < ENGRAM_COLS; ++h) {
                    em.primes[a][h] = ec.primes[(size_t)(a * ENGRAM_COLS + h)];
                    em.offsets[a][h] = ec.offs[(size_t)(a * ENGRAM_COLS + h)];
                    const int64_t end = em.offsets[a][h] + (int64_t)em.primes[a][h];
                    if (end > max_end) max_end = end;
                }
            }
            em.total_rows = max_end;
            idx.has_engram_meta = true;
        }
    }
    return true;
}

inline bool open_hy4_gguf_model(const std::string& path, GgufModelIndex& idx, std::string& err, bool load_scalar_scales = true) {
    idx = GgufModelIndex{};
    if (!discover_gguf_shards(path, idx.shard_paths, err)) return false;

    std::map<std::string, gguf_detail::KvVal> kvs;
    idx.shard_meta.reserve(idx.shard_paths.size());

    for (size_t si = 0; si < idx.shard_paths.size(); ++si) {
        const std::string& sp = idx.shard_paths[si];
        FILE* f = std::fopen(sp.c_str(), "rb");
        if (!f) { err = "cannot open GGUF shard: " + sp; return false; }

        uint64_t fsz = 0;
        if (!gguf_detail::file_size_of(f, fsz)) {
            std::fclose(f);
            err = "cannot stat GGUF shard: " + sp;
            return false;
        }
        gguf_detail::BoundedReader br{f, 0, fsz};

        uint32_t magic = 0, version = 0;
        uint64_t n_tensors = 0, n_kv = 0;
        if (!br.read_u32(magic) || !br.read_u32(version) || !br.read_u64(n_tensors) || !br.read_u64(n_kv)) {
            std::fclose(f);
            err = "GGUF header truncated: " + sp;
            return false;
        }
        if (magic != gguf_detail::kGgufMagic) {
            std::fclose(f);
            err = "not a GGUF file (bad magic): " + sp;
            return false;
        }
        if (version != gguf_detail::kGgufVersion3) {
            std::fclose(f);
            err = "unsupported GGUF version " + std::to_string(version) + " (expected 3): " + sp;
            return false;
        }
        if (n_tensors > gguf_detail::kMaxTensorsPerShard || n_kv > gguf_detail::kMaxKvPerShard) {
            std::fclose(f);
            err = "implausible GGUF header counts: " + sp;
            return false;
        }

        uint64_t alignment = 32;
        for (uint64_t ki = 0; ki < n_kv; ++ki) {
            std::string key;
            uint32_t vt = 0;
            if (!br.read_str(key) || !br.read_u32(vt)) {
                std::fclose(f);
                err = "truncated GGUF kv entry in " + sp;
                return false;
            }
            gguf_detail::KvVal val;
            bool keep = false;
            if (!gguf_detail::read_kv_val(br, key, vt, val, keep, err)) {
                std::fclose(f);
                return false;
            }
            if (key == "general.alignment" && val.is_int()) {
                const uint64_t al = val.as_u64();
                if (al == 0 || (al & (al - 1)) != 0) {
                    std::fclose(f);
                    err = "invalid general.alignment in " + sp;
                    return false;
                }
                alignment = al;
            }
            if (si == 0 && keep) {
                kvs[key] = std::move(val);
            }
        }

        std::vector<GgufTensorEntry> shard_tensors;
        shard_tensors.reserve((size_t)n_tensors);
        for (uint64_t ti = 0; ti < n_tensors; ++ti) {
            GgufTensorEntry te;
            uint32_t nd = 0;
            if (!br.read_str(te.gguf_name) || !br.read_u32(nd)) {
                std::fclose(f);
                err = "truncated GGUF tensor header in " + sp;
                return false;
            }
            if (nd == 0 || nd > 4) {
                std::fclose(f);
                err = "invalid tensor rank " + std::to_string(nd) + " for " + te.gguf_name;
                return false;
            }
            te.dims.resize(nd);
            for (uint32_t d = 0; d < nd; ++d) {
                if (!br.read_u64(te.dims[d]) || te.dims[d] == 0) {
                    std::fclose(f);
                    err = "invalid tensor dim for " + te.gguf_name;
                    return false;
                }
            }
            if (!br.read_u32(te.ggml_type) || !br.read_u64(te.data_offset)) {
                std::fclose(f);
                err = "truncated GGUF tensor descriptor for " + te.gguf_name;
                return false;
            }
            te.fmt = ggml_type_to_hy4_fmt(te.ggml_type);
            if (te.fmt < 0) {
                std::fclose(f);
                err = "unsupported GGUF quant type " + std::to_string(te.ggml_type) + " for tensor " + te.gguf_name;
                return false;
            }
            if (!gguf_hy4_tensor_bytes(te.ggml_type, te.dims.data(), te.dims.size(), te.bytes)) {
                std::fclose(f);
                err = "invalid/overflow tensor byte size for " + te.gguf_name;
                return false;
            }
            te.shard_idx = (uint32_t)si;
            te.mapped_name = map_hy4_gguf_tensor_name(te.gguf_name);
            shard_tensors.push_back(std::move(te));
        }

        // Compute aligned data section start
        const uint64_t rem = br.pos % alignment;
        const uint64_t pad = rem ? (alignment - rem) : 0;
        if (pad > fsz || br.pos > fsz - pad) {
            std::fclose(f);
            err = "GGUF data section alignment overflows EOF in " + sp;
            return false;
        }
        const uint64_t data_off = br.pos + pad;
        std::fclose(f);

        idx.shard_meta.push_back(GgufShardMeta{sp, fsz, data_off, alignment, n_tensors});

        for (auto& te : shard_tensors) {
            if (te.data_offset > fsz - data_off || te.bytes > (fsz - data_off - te.data_offset)) {
                err = "GGUF tensor '" + te.gguf_name + "' exceeds shard EOF in " + sp;
                return false;
            }
            te.file_offset = data_off + te.data_offset;
            if (idx.tensors.count(te.gguf_name)) {
                err = "duplicate GGUF tensor across shards: " + te.gguf_name;
                return false;
            }
            idx.by_mapped_name[te.mapped_name] = te.gguf_name;
            idx.tensors.emplace(te.gguf_name, std::move(te));
        }
    }

    if (!parse_hy4_gguf_metadata(kvs, idx, err)) return false;

    // Remap tensor names using the DFly2 (P2a) or DFly2-B6 (P2b) mapping when applicable.
    if (idx.is_dfly) {
        idx.by_mapped_name.clear();
        for (auto& kv : idx.tensors) {
            kv.second.mapped_name = idx.dfly_cfg.is_b6
                ? map_hy4_dfly_b6_gguf_tensor_name(kv.second.gguf_name)
                : map_hy4_dfly_gguf_tensor_name(kv.second.gguf_name);
            idx.by_mapped_name[kv.second.mapped_name] = kv.second.gguf_name;
        }
    }

    // Bind companion F32 .scale tensors to their base weight tensors (fail closed on orphans).
    // Group scalar .scale reads by shard_idx so each shard file is opened at most once (avoids 423x reopen).
    std::vector<std::vector<GgufTensorEntry*>> scalar_scales_by_shard(idx.shard_paths.size());
    for (const auto& kv : idx.tensors) {
        if (!ends_with_scale_suffix(kv.first)) continue;
        const GgufTensorEntry& st = kv.second;
        if (st.ggml_type != GGML_TYPE_F32_ID) {
            err = "companion .scale tensor is not F32: " + st.gguf_name;
            return false;
        }
        const std::string wname = scale_to_weight_name(st.gguf_name);
        auto wit = idx.tensors.find(wname);
        if (wit == idx.tensors.end()) {
            err = "orphan companion .scale tensor with no matching weight: " + st.gguf_name;
            return false;
        }
        GgufTensorEntry& wt = wit->second;
        uint64_t sc_elems = 1;
        for (uint64_t d : st.dims) {
            if (d == 0 || sc_elems > std::numeric_limits<uint64_t>::max() / d) {
                err = "companion .scale element count overflow for " + st.gguf_name;
                return false;
            }
            sc_elems *= d;
        }
        const uint64_t expected = (wt.dims.size() == 3 && sc_elems > 1) ? wt.dims[2] : 1u;
        if (sc_elems != expected) {
            err = "companion .scale element count mismatch for " + wt.gguf_name +
                  " (got " + std::to_string(sc_elems) + ", expected " + std::to_string(expected) + ")";
            return false;
        }
        wt.has_scale = true;
        wt.scale_name = st.gguf_name;
        wt.scale_shard_idx = st.shard_idx;
        wt.scale_file_offset = st.file_offset;
        wt.scale_bytes = st.bytes;
        wt.scale_count = sc_elems;
        if (load_scalar_scales && sc_elems == 1) {
            if (st.shard_idx >= scalar_scales_by_shard.size() || st.bytes != 4u) {
                err = "invalid scalar .scale tensor descriptor: " + st.gguf_name;
                return false;
            }
            scalar_scales_by_shard[st.shard_idx].push_back(&wt);
        }
    }
    if (load_scalar_scales) {
        for (size_t si = 0; si < scalar_scales_by_shard.size(); ++si) {
            auto& list = scalar_scales_by_shard[si];
            if (list.empty()) continue;
            FILE* sf = std::fopen(idx.shard_paths[si].c_str(), "rb");
            if (!sf) {
                err = "cannot open shard for scalar .scale reads: " + idx.shard_paths[si];
                return false;
            }
            uint64_t fsz = 0;
            if (!gguf_detail::file_size_of(sf, fsz)) {
                std::fclose(sf);
                err = "cannot stat shard for scalar .scale reads: " + idx.shard_paths[si];
                return false;
            }
            // Sort by file offset for sequential seek locality
            std::sort(list.begin(), list.end(), [](const GgufTensorEntry* a, const GgufTensorEntry* b) {
                return a->scale_file_offset < b->scale_file_offset;
            });
            for (GgufTensorEntry* wt : list) {
                if (4u > fsz || wt->scale_file_offset > fsz - 4u) {
                    std::fclose(sf);
                    err = "scalar .scale out of bounds: " + wt->scale_name;
                    return false;
                }
                uint8_t raw[4];
                if (gguf_detail::seek_abs(sf, wt->scale_file_offset) != 0 || std::fread(raw, 1, 4, sf) != 4) {
                    std::fclose(sf);
                    err = "short read for scalar .scale: " + wt->scale_name;
                    return false;
                }
                const float v = hy4_u32_as_f32(hy4_ld_u32_le(raw));
                if (!std::isfinite(v)) {
                    std::fclose(sf);
                    err = "non-finite scalar .scale in " + wt->scale_name;
                    return false;
                }
                wt->tensor_scale = v;
            }
            std::fclose(sf);
        }
    }

    // Locate inline Q4_0 Engram table if present
    if (const auto* ple = idx.find_gguf("per_layer_token_embd.weight")) {
        if (ple->ggml_type != GGML_TYPE_Q4_0_ID || ple->dims.size() != 2) {
            err = "per_layer_token_embd.weight must be 2D Q4_0 (got type " + std::to_string(ple->ggml_type) + ")";
            return false;
        }
        if (ple->dims[0] != (uint64_t)ENGRAM_ROW_DIM) {
            err = "per_layer_token_embd.weight dim[0] must be 96 (got " + std::to_string(ple->dims[0]) + ")";
            return false;
        }
        idx.has_engram_table = true;
        idx.engram_table_shard_idx = ple->shard_idx;
        idx.engram_table_file_offset = ple->file_offset;
        idx.engram_table_dim = ple->dims[0];
        idx.engram_table_rows = ple->dims[1];
        idx.engram_table_type = ple->ggml_type;
    }

    return true;
}

// Populate a Manifest compatible with hy4 runner lookups from a parsed GgufModelIndex.
// Also computes aligned trunk and expert-arena byte footprints (with hc_*_fn upgraded to F32).
struct GgufLayoutPlan {
    uint64_t trunk_bytes = 0;
    uint64_t expert_bytes = 0;
    std::vector<std::string> trunk_names;   // sorted deterministic order
    std::vector<std::string> expert_names;  // 3D ffn_*_exps.weight tensors
};

inline void plan_gguf_layout(const GgufModelIndex& idx, Manifest& m, GgufLayoutPlan& plan) {
    m = Manifest{};
    plan = GgufLayoutPlan{};
    m.c = idx.cfg;
    m.e = idx.engram_cfg;
    m.chat_template = idx.chat_template;
    m.is_gguf = true;
    m.shard_paths = idx.shard_paths;

    std::vector<std::string> keys;
    keys.reserve(idx.tensors.size());
    for (const auto& kv : idx.tensors) keys.push_back(kv.first);
    std::sort(keys.begin(), keys.end());

    auto align4k = [](uint64_t x) -> uint64_t { return (x + 4095ull) & ~4095ull; };
    uint64_t trunk_off = 0;
    for (const std::string& gname : keys) {
        const GgufTensorEntry& te = idx.tensors.at(gname);
        if (ends_with_scale_suffix(te.gguf_name)) continue;
        TInfo ti;
        ti.name = te.mapped_name;
        ti.fmt = te.fmt;
        ti.ggml_type = (int)te.ggml_type;
        // Convert GGUF fastest-first (K, N, [E]) -> row-major ([E], N, K)
        ti.shape.resize(te.dims.size());
        for (size_t i = 0; i < te.dims.size(); ++i) {
            ti.shape[i] = (int64_t)te.dims[te.dims.size() - 1 - i];
        }
        ti.file_off = te.file_offset;
        ti.shard_idx = te.shard_idx;
        ti.bytes = te.bytes;
        ti.has_scale = te.has_scale;
        ti.tensor_scale = te.tensor_scale;

        if (is_gguf_engram_table_name(te.gguf_name)) {
            ti.off = te.file_offset;  // streamed directly from shard by EngramIO::open_gguf
        } else if (is_gguf_expert_tensor_name(te.gguf_name)) {
            ti.off = plan.expert_bytes;
            plan.expert_bytes += align4k(te.bytes);
            plan.expert_names.push_back(te.gguf_name);
        } else {
            // Dequantize quantized hc_*_fn tensors (Q8_0_ROCMFPX=103 in Q4_0_STRIXFAST) to FP32 on load
            // so k_hc_mix / k_hc_mix_part* read exact float* weights directly.
            if (is_gguf_hc_fn_mapped_name(ti.name) && is_gguf_hy4_fmt(ti.fmt)) {
                uint64_t elems = 1;
                for (uint64_t d : te.dims) elems *= d;
                ti.bytes = elems * sizeof(float);
                ti.fmt = HY4_FMT_F32;
                ti.tensor_scale = 1.0f;
            }
            ti.off = trunk_off;
            trunk_off += align4k(ti.bytes);
            plan.trunk_names.push_back(te.gguf_name);
        }
        m.T[ti.name] = std::move(ti);
    }
    plan.trunk_bytes = trunk_off;
}

inline void fill_manifest_from_gguf(const GgufModelIndex& idx, Manifest& m) {
    GgufLayoutPlan plan;
    plan_gguf_layout(idx, m, plan);
}

// Validate all 92 DFly2 tensors and build a 4 KiB-aligned device layout plan (all marked TInfo::in_dfly = true).
inline bool plan_hy4_dfly_gguf_layout(const GgufModelIndex& idx, std::vector<std::pair<std::string, TInfo>>& out_tensors, uint64_t& out_bytes, std::string& err) {
    out_tensors.clear();
    out_bytes = 0;
    if (!idx.is_dfly) {
        err = "plan_hy4_dfly_gguf_layout: GGUF architecture is '" + idx.architecture + "' (expected 'hy_v4_next_dfly')";
        return false;
    }
    const DflyCfg& d = idx.dfly_cfg;
    const uint64_t H = (uint64_t)d.hidden;
    const uint64_t FF = (uint64_t)d.ffn_hidden;
    const uint64_t NH = (uint64_t)d.heads;
    const uint64_t QL = (uint64_t)d.q_lora;
    const uint64_t KL = (uint64_t)d.kv_lora;
    const uint64_t NOPE = (uint64_t)(d.qk_head - d.qk_rope);
    const uint64_t VH = (uint64_t)d.v_head;
    const uint64_t KVL = (uint64_t)d.key_len;

    struct Req { std::string gguf_name; std::vector<uint64_t> dims; bool require_f32; };
    std::vector<Req> reqs = {
        {"output_norm.weight", {H}, true},
        {"dfly_fusion_eh.weight", {2 * H, H}, false},
        {"dfly_fusion_enorm.weight", {H}, true},
        {"dfly_fusion_hnorm.weight", {H}, true},
        {"dfly_fusion_gate.weight", {H}, true},
        {"dfly_correction_down.weight", {H, H}, false},
        {"dfly_correction_gate.weight", {2 * H, H}, false},
        {"dfly_correction_up.weight", {2 * H, H}, false},
        {"dfly_correction_enorm.weight", {H}, true},
        {"dfly_correction_hnorm.weight", {H}, true},
        {"dfly_confidence.weight", {H, 1}, true},
        {"dfly_confidence.bias", {1}, true},
    };
    for (int l = 0; l < d.block_count; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        reqs.push_back({p + "attn_norm.weight", {H}, true});
        reqs.push_back({p + "post_attention_norm.weight", {H}, true});
        reqs.push_back({p + "ffn_norm.weight", {H}, true});
        reqs.push_back({p + "ffn_gate.weight", {H, FF}, false});
        reqs.push_back({p + "ffn_up.weight", {H, FF}, false});
        reqs.push_back({p + "ffn_down.weight", {FF, H}, false});
        reqs.push_back({p + "attn_q_a.weight", {H, QL}, false});
        reqs.push_back({p + "attn_q_a_norm.weight", {QL}, true});
        reqs.push_back({p + "attn_q_b.weight", {QL, NH * d.qk_head}, false});
        reqs.push_back({p + "attn_kv_a_mqa.weight", {H, KVL}, false});
        reqs.push_back({p + "attn_kv_a_norm.weight", {KL}, true});
        reqs.push_back({p + "attn_k_b.weight", {NOPE, KL, NH}, false});
        reqs.push_back({p + "attn_v_b.weight", {KL, VH, NH}, false});
        reqs.push_back({p + "attn_output.weight", {NH * VH, H}, false});
        reqs.push_back({p + "attn_gate.weight", {H, NH * VH}, false});
        reqs.push_back({p + "attn_sinks.weight", {NH}, true});
    }

    auto align4k = [](uint64_t x) -> uint64_t { return (x + 4095ull) & ~4095ull; };
    std::sort(reqs.begin(), reqs.end(), [](const Req& a, const Req& b) { return a.gguf_name < b.gguf_name; });

    uint64_t off = 0;
    out_tensors.reserve(reqs.size());
    for (const Req& rq : reqs) {
        const GgufTensorEntry* te = idx.find_gguf(rq.gguf_name);
        if (!te) {
            err = "DFly2 GGUF missing required tensor: " + rq.gguf_name;
            return false;
        }
        if (te->dims != rq.dims) {
            err = "DFly2 GGUF shape mismatch for tensor: " + rq.gguf_name;
            return false;
        }
        if (rq.require_f32 && te->ggml_type != GGML_TYPE_F32_ID) {
            err = "DFly2 GGUF tensor must be F32: " + rq.gguf_name;
            return false;
        }
        if (!rq.require_f32 && !is_gguf_hy4_fmt(te->fmt)) {
            err = "DFly2 GGUF unsupported linear tensor fmt for: " + rq.gguf_name + " (type " + std::to_string(te->ggml_type) + ")";
            return false;
        }
        TInfo ti;
        ti.name = te->mapped_name;
        ti.fmt = te->fmt;
        ti.ggml_type = (int)te->ggml_type;
        ti.shape.resize(te->dims.size());
        for (size_t i = 0; i < te->dims.size(); ++i) ti.shape[i] = (int64_t)te->dims[te->dims.size() - 1 - i];
        ti.file_off = te->file_offset;
        ti.shard_idx = te->shard_idx;
        ti.bytes = te->bytes;
        ti.has_scale = te->has_scale;
        ti.in_dfly = true;
        ti.tensor_scale = te->tensor_scale;
        ti.off = off;
        const uint64_t aligned = align4k(te->bytes);
        if (aligned < te->bytes || off > std::numeric_limits<uint64_t>::max() - aligned) {
            err = "DFly2 GGUF buffer size overflow at tensor: " + rq.gguf_name;
            return false;
        }
        off += aligned;
        out_tensors.emplace_back(rq.gguf_name, std::move(ti));
    }
    out_bytes = off;
    return true;
}

// Validate all 88 DFly2-B6 (hy4_angelspec_draft) tensors and build a 4 KiB-aligned device layout plan (all marked TInfo::in_dfly = true).
// Zero persistent draft KV cache is allocated: layers 0..2 share target KV/index at [33, 37, 41] and hidden states at [32, 36, 40].
inline bool plan_hy4_dfly_b6_gguf_layout(const GgufModelIndex& idx, std::vector<std::pair<std::string, TInfo>>& out_tensors, uint64_t& out_bytes, std::string& err) {
    out_tensors.clear();
    out_bytes = 0;
    if (!idx.is_dfly || !idx.dfly_cfg.is_b6) {
        err = "plan_hy4_dfly_b6_gguf_layout: GGUF architecture is '" + idx.architecture + "' (expected 'hy4_angelspec_draft')";
        return false;
    }
    const DflyCfg& d = idx.dfly_cfg;
    const uint64_t H = (uint64_t)d.hidden;
    const uint64_t NH = (uint64_t)d.heads;
    const uint64_t QL = (uint64_t)d.q_lora;
    const uint64_t KL = (uint64_t)d.kv_lora;
    const uint64_t NOPE = (uint64_t)(d.qk_head - d.qk_rope);
    const uint64_t VH = (uint64_t)d.v_head;
    const uint64_t KVL = (uint64_t)d.key_len;
    const uint64_t E = (uint64_t)d.expert_count;
    const uint64_t MOE_D = (uint64_t)d.moe_intermediate_size;
    const uint64_t ROUTED_D = (uint64_t)d.routed_expert_hidden_size;
    const uint64_t HC_D = (uint64_t)d.hidden_corr_len;
    constexpr uint64_t BLK_W = 16;

    struct Req { std::string gguf_name; std::vector<uint64_t> dims; bool require_f32; };
    std::vector<Req> reqs = {
        {"output_norm.weight", {H}, true},
        {"dfly_fusion_eh.weight", {2 * H, H}, false},
        {"dfly_fusion_enorm.weight", {H}, true},
        {"dfly_fusion_hnorm.weight", {H}, true},
        {"dfly_fusion_gate.weight", {H}, true},
        {"dfly_correction_down.weight", {HC_D, H}, false},
        {"dfly_correction_enorm.weight", {H}, true},
        {"dfly_correction_gate.weight", {2 * H, HC_D}, false},
        {"dfly_correction_hnorm.weight", {H}, true},
        {"dfly_correction_up.weight", {2 * H, HC_D}, false},
        {"dfly_correction_attn_block_gate.weight", {2 * H, NH}, false},
        {"dfly_correction_attn_block_gate.bias", {BLK_W, NH}, true},
        {"dfly_correction_attn_block_rel.bias", {BLK_W, NH}, true},
        {"dfly_correction_attn_block_sink.weight", {NH}, true},
        {"dfly_correction_attn_kv_a_norm.weight", {KL}, true},
        {"dfly_correction_attn_kv_b.weight", {KL, NH * (NOPE + VH)}, false},
        {"dfly_correction_attn_kv_in.weight", {2 * H, KVL}, false},
        {"dfly_correction_attn_sinks.weight", {NH}, true},
        {"dfly_correction_attn_output.weight", {NH * VH, H}, false},
        {"dfly_correction_attn_q_a_norm.weight", {QL}, true},
        {"dfly_correction_attn_q_b.weight", {QL, NH * (uint64_t)d.qk_head}, false},
        {"dfly_correction_attn_q_in.weight", {2 * H, QL}, false},
    };
    for (int l = 0; l < d.block_count; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        reqs.push_back({p + "attn_norm.weight", {H}, true});
        reqs.push_back({p + "ffn_norm.weight", {H}, true});
        reqs.push_back({p + "post_attention_norm.weight", {H}, true});
        reqs.push_back({p + "post_ffw_norm.weight", {H}, true});
        reqs.push_back({p + "attn_q_a.weight", {H, QL}, false});
        reqs.push_back({p + "attn_q_a_norm.weight", {QL}, true});
        reqs.push_back({p + "attn_q_b.weight", {QL, NH * (uint64_t)d.qk_head}, false});
        reqs.push_back({p + "attn_kv_a_mqa.weight", {H, KVL}, false});
        reqs.push_back({p + "attn_kv_a_norm.weight", {KL}, true});
        reqs.push_back({p + "attn_kv_b.weight", {KL, NH * (NOPE + VH)}, false});
        reqs.push_back({p + "attn_gate.weight", {H, NH * VH}, false});
        reqs.push_back({p + "attn_output.weight", {NH * VH, H}, false});
        reqs.push_back({p + "attn_sinks.weight", {NH}, true});
        reqs.push_back({p + "exp_probs_b.bias", {E}, true});
        reqs.push_back({p + "ffn_gate_inp.weight", {H, E}, true});
        reqs.push_back({p + "ffn_gate_up_exps.weight", {ROUTED_D, 2 * MOE_D, E}, false});
        reqs.push_back({p + "ffn_down_exps.weight", {MOE_D, ROUTED_D, E}, false});
        reqs.push_back({p + "ffn_routed_down.weight", {H, ROUTED_D}, false});
        reqs.push_back({p + "ffn_routed_up.weight", {ROUTED_D, H}, false});
        reqs.push_back({p + "ffn_down_shexp.weight", {MOE_D, H}, false});
        reqs.push_back({p + "ffn_gate_shexp.weight", {H, MOE_D}, false});
        reqs.push_back({p + "ffn_up_shexp.weight", {H, MOE_D}, false});
    }

    auto align4k = [](uint64_t x) -> uint64_t { return (x + 4095ull) & ~4095ull; };
    std::sort(reqs.begin(), reqs.end(), [](const Req& a, const Req& b) { return a.gguf_name < b.gguf_name; });

    uint64_t off = 0;
    out_tensors.reserve(reqs.size());
    for (const Req& rq : reqs) {
        const GgufTensorEntry* te = idx.find_gguf(rq.gguf_name);
        if (!te) {
            err = "DFly2-B6 GGUF missing required tensor: " + rq.gguf_name;
            return false;
        }
        if (te->dims != rq.dims) {
            err = "DFly2-B6 GGUF shape mismatch for tensor: " + rq.gguf_name;
            return false;
        }
        if (rq.require_f32 && te->ggml_type != GGML_TYPE_F32_ID) {
            err = "DFly2-B6 GGUF tensor must be F32: " + rq.gguf_name;
            return false;
        }
        if (!rq.require_f32 && !is_gguf_hy4_fmt(te->fmt)) {
            err = "DFly2-B6 GGUF unsupported linear tensor fmt for: " + rq.gguf_name + " (type " + std::to_string(te->ggml_type) + ")";
            return false;
        }
        TInfo ti;
        ti.name = te->mapped_name;
        ti.fmt = te->fmt;
        ti.ggml_type = (int)te->ggml_type;
        ti.shape.resize(te->dims.size());
        for (size_t i = 0; i < te->dims.size(); ++i) ti.shape[i] = (int64_t)te->dims[te->dims.size() - 1 - i];
        ti.file_off = te->file_offset;
        ti.shard_idx = te->shard_idx;
        ti.bytes = te->bytes;
        ti.has_scale = te->has_scale;
        ti.in_dfly = true;
        ti.tensor_scale = te->tensor_scale;
        ti.off = off;
        const uint64_t aligned = align4k(te->bytes);
        if (aligned < te->bytes || off > std::numeric_limits<uint64_t>::max() - aligned) {
            err = "DFly2-B6 GGUF buffer size overflow at tensor: " + rq.gguf_name;
            return false;
        }
        off += aligned;
        out_tensors.emplace_back(rq.gguf_name, std::move(ti));
    }
    out_bytes = off;
    return true;
}

// Pure-host reference for DFly2-B6 MoE top-K router (E=128, top_k=3, sigmoid+bias, route_norm, router_scaling_factor=3.998).
inline bool dfly_b6_route_topk_ref(const float* logits, const float* bias, int E, int K,
                                   bool route_norm, float scale,
                                   int32_t* out_idx, float* out_w) {
    if (!logits || !out_idx || !out_w || E <= 0 || K <= 0 || K > E || E > 512) return false;
    float p[512];
    float s[512];
    for (int e = 0; e < E; ++e) {
        const float pv = 1.0f / (1.0f + std::exp(-logits[e]));
        p[e] = pv;
        s[e] = pv + (bias ? bias[e] : 0.0f);
    }
    for (int k = 0; k < K; ++k) {
        float bv = -3.0e38f;
        int bi = 0;
        for (int e = 0; e < E; ++e) {
            if (s[e] > bv || (s[e] == bv && e < bi)) { bv = s[e]; bi = e; }
        }
        out_idx[k] = bi;
        s[bi] = -3.0e38f;
    }
    float sum = 0.0f;
    for (int k = 0; k < K; ++k) sum += p[out_idx[k]];
    for (int k = 0; k < K; ++k) {
        const float pv = p[out_idx[k]];
#ifdef STRATA_NEGCTL_HY4_DFLY_B6_BAD_ROUTE
        (void)route_norm;
        out_w[k] = pv * scale;  // intentional negative control: drops route_norm
#else
        out_w[k] = route_norm ? (pv / (sum + 1e-20f) * scale) : (pv * scale);
#endif
    }
    return true;
}

// Pure-host reference for DFly2-B6 clamped SwiGLU (min(silu(g), limit) * clamp(u, -limit, limit)).
inline float dfly_b6_clamped_swiglu_ref(float g, float u, float limit = 10.0f) {
    float sil = g / (1.0f + std::exp(-g));
    if (sil > limit) sil = limit;
    if (u > limit) u = limit;
    if (u < -limit) u = -limit;
    return sil * u;
}

// Clamp requested speculative draft window K to [1, kmax] (5 for DFly2-B6, 7 for P2a).
inline int dfly_b6_effective_k(int requested_k, int kmax) {
#ifdef STRATA_NEGCTL_HY4_DFLY_B6_NO_K_CLAMP
    (void)kmax;
    return requested_k < 1 ? 1 : requested_k;  // intentional negative control: ignores drafter kmax
#else
    if (kmax < 1) kmax = 1;
    if (requested_k > kmax) return kmax;
    if (requested_k < 1) return 1;
    return requested_k;
#endif
}

// Unique ephemeral attentive_correction block-KV slot for expanding tree node `parent_node` (slot 0 = anchor xa).
inline int32_t dfly_b6_ac_kv_slot(int parent_node) {
    return (int32_t)(parent_node + 1);
}

// Build the exact root-to-parent attentive_correction KV slot chain of length (depth + 1):
//   out_slots[0] = 0 (anchor), out_slots[1..depth] = unique node slots along the path from root 0 to parent_node.
inline bool dfly_b6_build_ac_chain(const int8_t* parents, int parent_node, int depth,
                                   int32_t* out_slots, int max_slots) {
    if (!out_slots || depth < 1 || max_slots <= depth) return false;
#ifdef STRATA_NEGCTL_HY4_DFLY_B6_TREE_KV_COLLIDE
    (void)parents;
    (void)parent_node;
    // intentional negative control: indexes b6_ac_kv by depth only (Tree-8 sibling KV corruption)
    for (int k = 0; k <= depth; ++k) out_slots[k] = k;
    return true;
#else
    if (!parents || parent_node < 0 || parent_node >= max_slots - 1) return false;
    int32_t rev[16];
    int n = 0;
    int cur = parent_node;
    while (cur >= 0) {
        if (cur >= max_slots - 1 || n >= depth || n >= 16) return false;
        rev[n++] = cur;
        cur = (int)parents[cur];
    }
    if (n != depth || rev[n - 1] != 0) return false;
    out_slots[0] = 0;
    for (int i = 0; i < n; ++i) {
        out_slots[i + 1] = dfly_b6_ac_kv_slot(rev[n - 1 - i]);
    }
    return true;
#endif
}

}  // namespace hy4
