// src/kernels/cuda/loop_adapter.cu - Looped Qwen3.8-Flash-Next (qwen4_exp) safetensors loader & CUDA kernels.
#include "strata/kernels/loop_adapter.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/verify_kernels.hpp"

#if !defined(STRATA_LOOP_ADAPTER_CPU_ONLY)
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace strata::kernels {
namespace {

constexpr int kChunkTok = 256;
constexpr int kMaxRank = 128;
constexpr int kMaxDevices = 16;
constexpr int kCublasMinTok = kLoopCublasMinTok;  // strictly > kVerifyMaxT (8) so verify windows never switch to cuBLAS/rocBLAS
static_assert(kCublasMinTok > kVerifyMaxT, "kCublasMinTok must exceed kVerifyMaxT");
constexpr float kRmsEps = 1e-6f;

struct HostTensor {
    std::vector<int64_t> shape;
    std::vector<float> data;
};

// Minimal, zero-dependency JSON parser for safetensors header & sidecar ckpt_*.json.
struct JsonVal {
    enum Type { kNull, kBool, kNum, kStr, kArr, kObj } type = kNull;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<JsonVal> arr;
    std::map<std::string, JsonVal> obj;
};

struct JsonParser {
    static constexpr int kMaxDepth = 64;
    const char* p = nullptr;
    const char* end = nullptr;
    int depth = 0;

    void skip_ws() {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p;
    }

    static bool hex_val(char c, uint32_t& v) {
        if (c >= '0' && c <= '9') { v = static_cast<uint32_t>(c - '0'); return true; }
        if (c >= 'a' && c <= 'f') { v = static_cast<uint32_t>(c - 'a' + 10); return true; }
        if (c >= 'A' && c <= 'F') { v = static_cast<uint32_t>(c - 'A' + 10); return true; }
        return false;
    }

    bool parse_hex4(uint32_t& cp) {
        if (end - p < 4) return false;
        cp = 0;
        for (int i = 0; i < 4; ++i) {
            uint32_t d = 0;
            if (!hex_val(p[i], d)) return false;
            cp = (cp << 4) | d;
        }
        p += 4;
        return true;
    }

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp <= 0x7Fu) {
            out.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FFu) {
            out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp <= 0xFFFFu) {
            out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else {
            out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
    }

    bool parse_str(std::string& out) {
        skip_ws();
        if (p >= end || *p != '"') return false;
        ++p;
        out.clear();
        while (p < end && *p != '"') {
            if (*p == '\\') {
                ++p;
                if (p >= end) return false;
                const char esc = *p++;
                switch (esc) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = 0;
                        if (!parse_hex4(cp)) return false;
                        if (cp >= 0xD800u && cp <= 0xDBFFu) {
                            if (end - p < 2 || p[0] != '\\' || p[1] != 'u') return false;
                            p += 2;
                            uint32_t lo = 0;
                            if (!parse_hex4(lo) || lo < 0xDC00u || lo > 0xDFFFu) return false;
                            cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                        } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
                            return false;
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default: return false;
                }
            } else {
                out.push_back(*p++);
            }
        }
        if (p >= end || *p != '"') return false;
        ++p;
        return true;
    }

    bool parse_val(JsonVal& out) {
        skip_ws();
        if (p >= end) return false;
        out = JsonVal{};
        if (*p == '"') {
            out.type = JsonVal::kStr;
            return parse_str(out.str);
        }
        if (*p == '{') {
            if (++depth > kMaxDepth) return false;
            out.type = JsonVal::kObj;
            ++p;
            skip_ws();
            if (p < end && *p == '}') { ++p; --depth; return true; }
            for (;;) {
                std::string k;
                if (!parse_str(k)) return false;
                skip_ws();
                if (p >= end || *p != ':') return false;
                ++p;
                JsonVal v;
                if (!parse_val(v)) return false;
                if (!out.obj.emplace(std::move(k), std::move(v)).second) return false;
                skip_ws();
                if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == '}') { ++p; --depth; return true; }
                return false;
            }
        }
        if (*p == '[') {
            if (++depth > kMaxDepth) return false;
            out.type = JsonVal::kArr;
            ++p;
            skip_ws();
            if (p < end && *p == ']') { ++p; --depth; return true; }
            for (;;) {
                JsonVal v;
                if (!parse_val(v)) return false;
                out.arr.push_back(std::move(v));
                skip_ws();
                if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == ']') { ++p; --depth; return true; }
                return false;
            }
        }
        if (end - p >= 4 && std::memcmp(p, "true", 4) == 0) {
            out.type = JsonVal::kBool; out.b = true; p += 4; return true;
        }
        if (end - p >= 5 && std::memcmp(p, "false", 5) == 0) {
            out.type = JsonVal::kBool; out.b = false; p += 5; return true;
        }
        if (end - p >= 4 && std::memcmp(p, "null", 4) == 0) {
            out.type = JsonVal::kNull; p += 4; return true;
        }
        if (*p != '-' && (*p < '0' || *p > '9')) return false;
        const char* q = (*p == '-') ? (p + 1) : p;
        if (q >= end || *q < '0' || *q > '9') return false;
        if (q[0] == '0' && q + 1 < end && (q[1] == 'x' || q[1] == 'X')) return false;
        char* ep = nullptr;
        out.type = JsonVal::kNum;
        out.num = std::strtod(p, &ep);
        if (ep == p || ep > end || !std::isfinite(out.num)) return false;
        p = ep;
        return true;
    }
};

bool parse_json(const std::string& text, JsonVal& root) {
    JsonParser jp{text.data(), text.data() + text.size(), 0};
    if (!jp.parse_val(root)) return false;
    jp.skip_ws();
    return jp.p == jp.end;
}

bool as_u64(const JsonVal& v, uint64_t& out) {
    if (v.type != JsonVal::kNum || !std::isfinite(v.num)) return false;
    if (v.num < 0.0 || v.num > 9007199254740992.0) return false;  // 2^53
    if (v.num != std::floor(v.num)) return false;
    out = static_cast<uint64_t>(v.num);
    return true;
}

bool load_safetensors_cpu(const std::string& path, std::map<std::string, HostTensor>& out, std::string& err,
                          std::map<std::string, std::string>* metadata_out = nullptr) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { err = "loop_adapter: cannot open " + path; return false; }
    f.seekg(0, std::ios::end);
    const std::streamoff fsize_off = f.tellg();
    if (!f || fsize_off < 8) {
        err = "loop_adapter: invalid safetensors file size in " + path;
        return false;
    }
    const uint64_t fsize = static_cast<uint64_t>(fsize_off);
    f.seekg(0, std::ios::beg);
    uint64_t hdr_len = 0;
    f.read(reinterpret_cast<char*>(&hdr_len), 8);
    if (!f || hdr_len == 0 || hdr_len > (128ull << 20) || hdr_len > fsize - 8ull) {
        err = "loop_adapter: invalid safetensors header length in " + path;
        return false;
    }
    std::string hdr(static_cast<size_t>(hdr_len), '\0');
    f.read(hdr.data(), static_cast<std::streamsize>(hdr_len));
    if (!f) { err = "loop_adapter: truncated safetensors header in " + path; return false; }
    JsonVal root;
    if (!parse_json(hdr, root) || root.type != JsonVal::kObj) {
        err = "loop_adapter: failed to parse safetensors JSON header in " + path;
        return false;
    }
    const uint64_t data_base = 8ull + hdr_len;

    struct TensorSpec {
        std::string name;
        std::string dtype;
        uint64_t off0 = 0;
        uint64_t off1 = 0;
        uint64_t nelem = 0;
        std::vector<int64_t> shape;
    };
    std::vector<TensorSpec> specs;
    std::vector<std::pair<uint64_t, uint64_t>> ranges;
    specs.reserve(root.obj.size());
    ranges.reserve(root.obj.size());

    for (const auto& [name, val] : root.obj) {
        if (name == "__metadata__") {
            if (metadata_out != nullptr && val.type == JsonVal::kObj) {
                for (const auto& [mk, mv] : val.obj) {
                    if (mv.type == JsonVal::kStr) (*metadata_out)[mk] = mv.str;
                }
            }
            continue;
        }
        if (val.type != JsonVal::kObj) {
            err = "loop_adapter: malformed tensor entry '" + name + "'";
            return false;
        }
        auto it_dt = val.obj.find("dtype");
        auto it_sh = val.obj.find("shape");
        auto it_of = val.obj.find("data_offsets");
        if (it_dt == val.obj.end() || it_dt->second.type != JsonVal::kStr ||
            it_sh == val.obj.end() || it_sh->second.type != JsonVal::kArr ||
            it_of == val.obj.end() || it_of->second.type != JsonVal::kArr ||
            it_of->second.arr.size() != 2) {
            err = "loop_adapter: malformed tensor entry '" + name + "'";
            return false;
        }
        uint64_t off0 = 0, off1 = 0;
        if (!as_u64(it_of->second.arr[0], off0) || !as_u64(it_of->second.arr[1], off1) || off1 < off0) {
            err = "loop_adapter: invalid offsets for " + name;
            return false;
        }
        if (off1 > fsize - data_base) {
            err = "loop_adapter: tensor offsets exceed file size for " + name;
            return false;
        }
        const uint64_t nbytes = off1 - off0;

        if (it_sh->second.arr.size() > 8) {
            err = "loop_adapter: too many dimensions for " + name;
            return false;
        }
        uint64_t nelem = 1;
        std::vector<int64_t> shape;
        shape.reserve(it_sh->second.arr.size());
        for (const auto& d : it_sh->second.arr) {
            uint64_t dim_u = 0;
            if (!as_u64(d, dim_u) || dim_u >= (1ull << 31)) {
                err = "loop_adapter: invalid shape dimension for " + name;
                return false;
            }
            shape.push_back(static_cast<int64_t>(dim_u));
            if (__builtin_mul_overflow(nelem, dim_u, &nelem)) {
                err = "loop_adapter: shape element count overflow for " + name;
                return false;
            }
        }

        const std::string& dtype = it_dt->second.str;
        uint64_t esz = 0;
        if (dtype == "F32") esz = 4;
        else if (dtype == "BF16" || dtype == "F16") esz = 2;
        else {
            err = "loop_adapter: unsupported dtype '" + dtype + "' for " + name;
            return false;
        }
        uint64_t expected_bytes = 0;
        if (__builtin_mul_overflow(nelem, esz, &expected_bytes) || nbytes != expected_bytes) {
            err = "loop_adapter: " + dtype + " byte size mismatch for " + name;
            return false;
        }
        if (nelem > std::numeric_limits<size_t>::max() / sizeof(float)) {
            err = "loop_adapter: tensor element count exceeds host size_t for " + name;
            return false;
        }

        ranges.emplace_back(off0, off1);
        specs.push_back(TensorSpec{name, dtype, off0, off1, nelem, std::move(shape)});
    }

    std::sort(ranges.begin(), ranges.end());
    uint64_t prev_end = 0;
    for (const auto& r : ranges) {
        if (r.first < prev_end) {
            err = "loop_adapter: overlapping tensor data_offsets in " + path;
            return false;
        }
        if (r.second > prev_end) prev_end = r.second;
    }

    std::vector<uint8_t> raw;
    for (auto& spec : specs) {
        const uint64_t nbytes = spec.off1 - spec.off0;
        raw.resize(static_cast<size_t>(nbytes));
        if (nbytes > 0) {
            f.seekg(static_cast<std::streamoff>(data_base + spec.off0), std::ios::beg);
            f.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(nbytes));
            if (!f) { err = "loop_adapter: truncated tensor data for " + spec.name; return false; }
        }
        HostTensor ht;
        ht.shape = std::move(spec.shape);
        ht.data.resize(static_cast<size_t>(spec.nelem));
        if (spec.dtype == "F32") {
            if (nbytes > 0) std::memcpy(ht.data.data(), raw.data(), static_cast<size_t>(nbytes));
        } else if (spec.dtype == "BF16") {
            const auto* src = reinterpret_cast<const uint16_t*>(raw.data());
            for (uint64_t i = 0; i < spec.nelem; ++i) ht.data[i] = f32_from_bf16(src[i]);
        } else {
            const auto* src = reinterpret_cast<const uint16_t*>(raw.data());
            for (uint64_t i = 0; i < spec.nelem; ++i) ht.data[i] = f32_from_f16(src[i]);
        }
        if (!out.emplace(spec.name, std::move(ht)).second) {
            err = "loop_adapter: duplicate tensor '" + spec.name + "'";
            return false;
        }
    }
    return true;
}

int clamp_slot(int idx, int n_slots, int max_slot) {
    int cap = n_slots - 1;
    if (max_slot >= 0) cap = std::min(cap, max_slot);
    return std::max(0, std::min(idx, cap));
}

bool has_non_finite_f32(const std::vector<float>& v) {
    for (float x : v) {
        if (!std::isfinite(x)) return true;
    }
    return false;
}

bool is_all_zero_f32(const std::vector<float>& v) {
    for (float x : v) {
        if (x != 0.0f) return false;
    }
    return true;
}

const char* target_suffix(LoopTarget t) {
    switch (t) {
        case LoopTarget::kGdnQkv: return "linear_attn.in_proj_qkv";
        case LoopTarget::kGdnZ: return "linear_attn.in_proj_z";
        case LoopTarget::kGdnA: return "linear_attn.in_proj_a";
        case LoopTarget::kGdnB: return "linear_attn.in_proj_b";
        case LoopTarget::kGdnOut: return "linear_attn.out_proj";
        case LoopTarget::kQsaQ: return "self_attn.q_proj";
        case LoopTarget::kQsaK: return "self_attn.k_proj";
        case LoopTarget::kQsaV: return "self_attn.v_proj";
        case LoopTarget::kQsaO: return "self_attn.o_proj";
        case LoopTarget::kMoeGate: return "mlp.gate";
        case LoopTarget::kShGate: return "mlp.shared_expert.gate_proj";
        case LoopTarget::kShUp: return "mlp.shared_expert.up_proj";
        case LoopTarget::kShDown: return "mlp.shared_expert.down_proj";
        default: return "";
    }
}

struct FoldedLoraCpu {
    bool present = false;
    bool skipped_zero = false;
    int in_dim = 0;
    int out_dim = 0;
    int rank = 0;
    const std::vector<float>* a_data = nullptr;
    std::vector<float> b_eff;
};

bool fold_lora_cpu(const std::map<std::string, HostTensor>& tensors, const std::string& pfx, float lora_alpha,
                   int p_idx, int rem_idx, bool per_pass, int max_slot, std::set<std::string>* consumed,
                   FoldedLoraCpu& out, std::string& err) {
    out = FoldedLoraCpu{};
    const std::string key_a = pfx + ".lora_a";
    const std::string key_b = pfx + ".lora_b";
    auto ita = tensors.find(key_a);
    auto itb = tensors.find(key_b);
    if (ita == tensors.end() && itb == tensors.end()) return true;  // absent is normal (e.g. GDN vs QSA, lora_rank=0)
    if (ita == tensors.end() || itb == tensors.end()) {
        err = "loop_adapter: incomplete LoRA pair for " + pfx;
        return false;
    }
    if (consumed) {
        consumed->insert(key_a);
        consumed->insert(key_b);
    }
    const HostTensor& ta = ita->second;
    const HostTensor& tb = itb->second;
    if (ta.shape.size() != 2 || tb.shape.size() != 2 || ta.shape[0] != tb.shape[1]) {
        err = "loop_adapter: invalid LoRA shapes for " + pfx;
        return false;
    }
    const int rank = (int) ta.shape[0];
    const int in_dim = (int) ta.shape[1];
    const int out_dim = (int) tb.shape[0];
    if (rank < 0 || rank > kMaxRank) {
        err = "loop_adapter: unsupported LoRA rank " + std::to_string(rank) + " for " + pfx;
        return false;
    }
    out.present = true;
    out.in_dim = in_dim;
    out.out_dim = out_dim;
    out.rank = rank;

    // Optional per-pass conditioning deltas are part of the tensor schema even if LoRA is all-zero.
    const std::string key_p = pfx + ".pass_delta";
    const std::string key_r = pfx + ".rem_delta";
    auto itp = tensors.find(key_p);
    auto itr = tensors.find(key_r);
    if ((itp != tensors.end()) != (itr != tensors.end())) {
        err = "loop_adapter: incomplete pass/rem delta pair for " + pfx;
        return false;
    }
    const bool has_deltas = (itp != tensors.end() && itr != tensors.end());
    if (has_deltas) {
        if (itp->second.shape.size() != 2 || itr->second.shape.size() != 2 ||
            itp->second.shape[0] < 1 || itr->second.shape[0] != itp->second.shape[0] ||
            itp->second.shape[1] != rank || itr->second.shape[1] != rank) {
            err = "loop_adapter: invalid pass/rem delta shape for " + pfx;
            return false;
        }
        if (consumed) {
            consumed->insert(key_p);
            consumed->insert(key_r);
        }
    }

    // Validate finiteness across ALL paired tensors BEFORE any all-zero short-circuit skip
    // so an all-zero matrix can never mask NaN/Inf in its partner or conditioning deltas.
    if (has_non_finite_f32(ta.data)) {
        err = "loop_adapter: non-finite value in '" + key_a + "'";
        return false;
    }
    if (has_non_finite_f32(tb.data)) {
        err = "loop_adapter: non-finite value in '" + key_b + "'";
        return false;
    }
    if (has_deltas) {
        if (has_non_finite_f32(itp->second.data)) {
            err = "loop_adapter: non-finite value in '" + key_p + "'";
            return false;
        }
        if (has_non_finite_f32(itr->second.data)) {
            err = "loop_adapter: non-finite value in '" + key_r + "'";
            return false;
        }
    }

    if (rank == 0 || is_all_zero_f32(ta.data) || is_all_zero_f32(tb.data)) {
        out.skipped_zero = true;
        return true;
    }

    const float scale = (lora_alpha > 0.0f) ? (lora_alpha / (float) rank) : 1.0f;
    std::vector<float> gate((size_t) rank, 1.0f);
    if (per_pass && has_deltas && p_idx >= 0 && rem_idx >= 0) {
        const int ns = (int) itp->second.shape[0];
        const int pi = clamp_slot(p_idx, ns, max_slot);
        const int ri = clamp_slot(rem_idx, ns, max_slot);
        for (int r = 0; r < rank; ++r) {
            gate[(size_t) r] += itp->second.data[(size_t) pi * (size_t) rank + (size_t) r] +
                                itr->second.data[(size_t) ri * (size_t) rank + (size_t) r];
        }
    }
    out.b_eff.resize((size_t) out_dim * (size_t) rank);
    for (int o = 0; o < out_dim; ++o) {
        for (int r = 0; r < rank; ++r) {
            out.b_eff[(size_t) o * (size_t) rank + (size_t) r] =
                tb.data[(size_t) o * (size_t) rank + (size_t) r] * (gate[(size_t) r] * scale);
        }
    }
    if (has_non_finite_f32(out.b_eff)) {
        out.b_eff.clear();
        err = "loop_adapter: non-finite value produced when folding '" + pfx + "'";
        return false;
    }
    if (is_all_zero_f32(out.b_eff)) {
        out.b_eff.clear();
        out.skipped_zero = true;
        return true;
    }
    out.a_data = &ta.data;
    return true;
}

bool validate_and_account_cpu(const std::map<std::string, HostTensor>& tensors, LoopAdapter& cfg,
                              bool per_pass_cond, const std::vector<int>& expected_mixer_layers,
                              std::vector<bool>& has_mixer_step, std::string& err) {
    std::set<std::string> consumed;
    auto req = [&](const std::string& name) -> const HostTensor* {
        auto it = tensors.find(name);
        if (it == tensors.end()) {
            err = "loop_adapter: missing tensor '" + name + "'";
            return nullptr;
        }
        consumed.insert(name);
        return &it->second;
    };
    auto check_pair_2d = [&](const std::string& kp, const std::string& kr, int64_t cols,
                             const HostTensor** out_p, const HostTensor** out_r) -> bool {
        auto ip = tensors.find(kp);
        auto ir = tensors.find(kr);
        if ((ip != tensors.end()) != (ir != tensors.end())) {
            err = "loop_adapter: incomplete pass/rem tensor pair '" + kp + "' / '" + kr + "'";
            return false;
        }
        if (ip == tensors.end()) {
            if (out_p) *out_p = nullptr;
            if (out_r) *out_r = nullptr;
            return true;
        }
        if (ip->second.shape.size() != 2 || ir->second.shape.size() != 2 ||
            ip->second.shape[0] < 1 || ip->second.shape[0] != ir->second.shape[0] ||
            ip->second.shape[1] != cols || ir->second.shape[1] != cols) {
            err = "loop_adapter: invalid pass/rem shape for '" + kp + "' / '" + kr + "'";
            return false;
        }
        consumed.insert(kp);
        consumed.insert(kr);
        if (out_p) *out_p = &ip->second;
        if (out_r) *out_r = &ir->second;
        return true;
    };

    const int core_len = cfg.core_end - cfg.core_start;
    const int max_slot = (cfg.t_max >= 2) ? std::max(0, cfg.t_max - 2) : -1;

    // 1. WorkspaceEntry (required: 6 base + optional: 4 _pass/_rem)
    const HostTensor* ns_w = req("workspace_entry.norm_s.weight");
    const HostTensor* na_w = req("workspace_entry.norm_a.weight");
    const HostTensor* ea = req("workspace_entry.entry_a");
    const HostTensor* eb = req("workspace_entry.entry_b");
    const HostTensor* gsb = req("workspace_entry.g_state_base");
    const HostTensor* gmb = req("workspace_entry.g_mix_base");
    if (!ns_w || !na_w || !ea || !eb || !gsb || !gmb) return false;
    if ((int64_t) ns_w->data.size() != cfg.hc_dim || (int64_t) na_w->data.size() != cfg.hc_dim ||
        (int64_t) gsb->data.size() != cfg.hc_dim || (int64_t) gmb->data.size() != cfg.hc_dim ||
        ea->shape.size() != 2 || ea->shape[1] != 2 * cfg.hc_dim ||
        eb->shape.size() != 2 || eb->shape[0] != cfg.hc_dim || eb->shape[1] != ea->shape[0]) {
        err = "loop_adapter: workspace_entry tensor shape mismatch";
        return false;
    }
    cfg.entry_rank = (int) ea->shape[0];
    if (cfg.entry_rank <= 0 || cfg.entry_rank > kMaxRank) {
        err = "loop_adapter: workspace_entry rank out of range (1.." + std::to_string(kMaxRank) + ")";
        return false;
    }
    if (!check_pair_2d("workspace_entry.g_state_pass", "workspace_entry.g_state_rem", cfg.hc_dim, nullptr, nullptr) ||
        !check_pair_2d("workspace_entry.g_mix_pass", "workspace_entry.g_mix_rem", cfg.hc_dim, nullptr, nullptr)) {
        return false;
    }

    // 2. CrossPassMixers (sparse optional for alesha-v3 / explicit mixer_layers, dense otherwise)
    has_mixer_step.assign((size_t) core_len, false);
    std::vector<bool> want_mixer_step((size_t) core_len, false);
    const bool has_explicit_mixers = !expected_mixer_layers.empty();
    if (has_explicit_mixers) {
        for (int ml : expected_mixer_layers) {
            const int step = ml - cfg.core_start;
            if (step < 0 || step >= core_len) {
                err = "loop_adapter: mixer_layers entry " + std::to_string(ml) +
                      " outside core [" + std::to_string(cfg.core_start) + "," + std::to_string(cfg.core_end) + ")";
                return false;
            }
            want_mixer_step[(size_t) step] = true;
        }
    }
    const bool allow_sparse_mixers = has_explicit_mixers || (cfg.format == "alesha-v3");
    int active_mixers = 0;
    cfg.mixer_layers.clear();
    for (int i = 0; i < core_len; ++i) {
        const std::string pfx = "core_steps." + std::to_string(i) + ".mixer.";
        bool any_key = false;
        for (auto it = tensors.lower_bound(pfx); it != tensors.end() && it->first.rfind(pfx, 0) == 0; ++it) {
            any_key = true;
            break;
        }
        const bool require_step = has_explicit_mixers ? want_mixer_step[(size_t) i]
                                                      : (!allow_sparse_mixers || any_key);
        if (!require_step) continue;

        const HostTensor* nw = req(pfx + "norm.weight");
        const HostTensor* ma = req(pfx + "mix_a");
        const HostTensor* mb = req(pfx + "mix_b");
        const HostTensor* gm = req(pfx + "gamma");
        const HostTensor* dk = req(pfx + "delta_kappa");
        if (!nw || !ma || !mb || !gm || !dk) return false;
        if ((int64_t) nw->data.size() != cfg.hc_dim ||
            (int64_t) gm->data.size() != cfg.hc_dim || (int64_t) dk->data.size() != cfg.hc_dim ||
            ma->shape.size() != 2 || ma->shape[1] != cfg.hc_dim ||
            mb->shape.size() != 2 || mb->shape[0] != cfg.hc_dim || mb->shape[1] != ma->shape[0]) {
            err = "loop_adapter: mixer shape mismatch at core step " + std::to_string(i);
            return false;
        }
        const int mr = (int) ma->shape[0];
        if (mr <= 0 || mr > kMaxRank) {
            err = "loop_adapter: mixer rank out of range at core step " + std::to_string(i);
            return false;
        }
        if (active_mixers == 0) {
            cfg.mixer_rank = mr;
        } else if (mr != cfg.mixer_rank) {
            err = "loop_adapter: heterogeneous mixer_rank at core step " + std::to_string(i) +
                  " (got " + std::to_string(mr) + ", expected " + std::to_string(cfg.mixer_rank) + ")";
            return false;
        }
        if (!check_pair_2d(pfx + "gamma_pass", pfx + "gamma_rem", cfg.hc_dim, nullptr, nullptr) ||
            !check_pair_2d(pfx + "dkappa_pass", pfx + "dkappa_rem", cfg.hc_dim, nullptr, nullptr)) {
            return false;
        }
        has_mixer_step[(size_t) i] = true;
        cfg.mixer_layers.push_back(cfg.core_start + i);
        ++active_mixers;
    }
    if (allow_sparse_mixers && active_mixers == 0) {
        err = "loop_adapter: no core_steps.*.mixer.* tensors found in checkpoint";
        return false;
    }

    // 3. Core LoRAs (optional; lora_rank=0 checkpoints like alesha-v3 have none)
    int total_hooks = 0;
    int skipped_zero = 0;
    const int check_p_idx = 0;
    const int check_rem_idx = 0;
    for (int i = 0; i < core_len; ++i) {
        const std::string lpfx = "core_steps." + std::to_string(i) + ".layer.";
        for (int t = 0; t < (int) LoopTarget::kCount; ++t) {
            FoldedLoraCpu folded;
            if (!fold_lora_cpu(tensors, lpfx + target_suffix((LoopTarget) t), cfg.lora_alpha,
                               check_p_idx, check_rem_idx, per_pass_cond, max_slot, &consumed, folded, err)) {
                return false;
            }
            if (folded.present) {
                if (folded.skipped_zero) ++skipped_zero;
                else ++total_hooks;
            }
        }
    }

    // 4. Coda LoRAs (optional; coda_lora_layers=0 in alesha-v3)
    const int n_coda = std::max(0, std::min(cfg.coda_lora_layers, (int) (cfg.n_layers - cfg.core_end)));
    cfg.coda_lora_layers = n_coda;
    for (int j = 0; j < n_coda; ++j) {
        const std::string cpfx = "coda." + std::to_string(j) + ".";
        for (int t = 0; t < (int) LoopTarget::kCount; ++t) {
            FoldedLoraCpu folded;
            if (!fold_lora_cpu(tensors, cpfx + target_suffix((LoopTarget) t), cfg.lora_alpha,
                               -1, -1, false, max_slot, &consumed, folded, err)) {
                return false;
            }
            if (folded.present) {
                if (folded.skipped_zero) ++skipped_zero;
                else ++total_hooks;
            }
        }
    }

    // 5. Strict unread-tensor accounting (fail closed on any unrecognized key)
    std::vector<std::string> unread;
    for (const auto& [name, _] : tensors) {
        if (consumed.find(name) == consumed.end()) unread.push_back(name);
    }
    cfg.tensors_total = (int) tensors.size();
    cfg.tensors_read = (int) consumed.size();
    cfg.tensors_unread = (int) unread.size();
    cfg.skipped_zero_loras = skipped_zero;
    cfg.total_lora_hooks = total_hooks;

    if (!unread.empty()) {
        std::string sample;
        const size_t show = std::min<size_t>(unread.size(), 5);
        for (size_t k = 0; k < show; ++k) {
            if (k > 0) sample += ", ";
            sample += unread[k];
        }
        if (unread.size() > show) sample += ", ...";
        err = "loop_adapter: " + std::to_string(cfg.tensors_read) + " tensors read, " +
              std::to_string(cfg.skipped_zero_loras) + " skipped (all-zero), " +
              std::to_string(cfg.tensors_unread) + " unread (failing closed): " + sample;
        return false;
    }
    return true;
}

#if !defined(STRATA_LOOP_ADAPTER_CPU_ONLY)

struct WorkspaceEntryDev {
    float* norm_s_w = nullptr;   // [hc_dim]
    float* norm_a_w = nullptr;   // [hc_dim]
    float* entry_a = nullptr;    // [entry_rank, 2 * hc_dim]
    float* entry_b = nullptr;    // [hc_dim, entry_rank]
};

struct CrossPassMixerStepDev {
    bool present = false;
    int rank = 0;
    float* norm_w = nullptr;     // [hc_dim]
    float* mix_a = nullptr;      // [rank, hc_dim]
    float* mix_b = nullptr;      // [hc_dim, rank]
};

// Pre-folded pass plan for a specific total pass count T (2 .. max_passes).
// `rem_idx = T - 1 - p` depends on T, so each T keeps its own folded gates & LoRA B_eff tables while sharing lora_a.
struct PassPlan {
    int total_passes = 0;
    std::vector<float*> we_gs_eff;     // [T - 1][hc_dim] (already tanh-folded)
    std::vector<float*> we_gm_eff;     // [T - 1][hc_dim]
    std::vector<float*> mix_g_eff;     // [(T - 1) * core_len][hc_dim]
    std::vector<float*> mix_dk_eff;    // [(T - 1) * core_len][hc_dim]
    std::vector<LoopLoraPair> core_loras;  // [(T - 1) * core_len * kCount]
};

struct LoopAdapterStore {
    bool ready = false;
    int device = -1;
    cublasHandle_t blas = nullptr;
    cublasHandle_t sh_blas = nullptr;  // dedicated for shared-expert stream (STRATA_SH_STREAM=1)
    std::vector<void*> dev_allocs;
    WorkspaceEntryDev we;
    std::vector<CrossPassMixerStepDev> mixers;  // [core_len]

    // Plans indexed by total passes T (2 .. max_passes); shared lora_a pointers cached across T.
    std::vector<PassPlan> plans;
    // Coda LoRAs: [coda_lora_layers][kCount]
    std::vector<LoopLoraPair> coda_loras;

    // Fixed scratch buffers (zero token-path allocs, CUDA-Graph safe)
    float* d_lora_tmp = nullptr;     // [kChunkTok, kMaxRank]
    float* d_sh_lora_tmp = nullptr;  // [kChunkTok, kMaxRank] (dedicated for shared-expert stream!)
    float* d_f16_tmp = nullptr;      // [kChunkTok, max_f16_in_dim] (cuBLAS FP16->FP32 staging for prefill)
    float* d_sh_f16_tmp = nullptr;   // [kChunkTok, max_sh_f16_in_dim] (dedicated for shared-expert stream)
    int max_f16_in_dim = 0;
    int max_sh_f16_in_dim = 0;
    float* d_ws_ns = nullptr;        // [kChunkTok, hc_dim]
    float* d_ws_na = nullptr;        // [kChunkTok, hc_dim]
    float* d_ws_rms = nullptr;       // [kChunkTok, hc]

    void* alloc_dev(size_t bytes, std::string& err) {
        void* p = nullptr;
        const cudaError_t e = cudaMalloc(&p, bytes);
        if (e != cudaSuccess) {
            err = std::string("loop_adapter: cudaMalloc failed (") + std::to_string(bytes >> 20) + " MiB): " +
                  cudaGetErrorString(e);
            return nullptr;
        }
        dev_allocs.push_back(p);
        return p;
    }

    float* upload_f32(const std::vector<float>& v, std::string& err) {
        float* p = static_cast<float*>(alloc_dev(v.size() * sizeof(float), err));
        if (!p) return nullptr;
        const cudaError_t e = cudaMemcpy(p, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice);
        if (e != cudaSuccess) {
            err = std::string("loop_adapter: cudaMemcpy failed: ") + cudaGetErrorString(e);
            return nullptr;
        }
        return p;
    }

    void reset() {
        if (device >= 0) {
            int prev = -1;
            cudaGetDevice(&prev);
            cudaSetDevice(device);
            if (blas != nullptr) { cublasDestroy(blas); blas = nullptr; }
            if (sh_blas != nullptr) { cublasDestroy(sh_blas); sh_blas = nullptr; }
            for (void* p : dev_allocs) cudaFree(p);
            if (prev >= 0 && prev != device) cudaSetDevice(prev);
        } else {
            if (blas != nullptr) { cublasDestroy(blas); blas = nullptr; }
            if (sh_blas != nullptr) { cublasDestroy(sh_blas); sh_blas = nullptr; }
            for (void* p : dev_allocs) cudaFree(p);
        }
        dev_allocs.clear();
        we = WorkspaceEntryDev{};
        mixers.clear();
        plans.clear();
        coda_loras.clear();
        d_lora_tmp = nullptr;
        d_sh_lora_tmp = nullptr;
        d_f16_tmp = nullptr;
        d_sh_f16_tmp = nullptr;
        max_f16_in_dim = 0;
        max_sh_f16_in_dim = 0;
        d_ws_ns = nullptr;
        d_ws_na = nullptr;
        d_ws_rms = nullptr;
        ready = false;
        device = -1;
    }
};

#endif  // !STRATA_LOOP_ADAPTER_CPU_ONLY

LoopAdapter g_pub;
bool g_per_pass_cond = true;

#if !defined(STRATA_LOOP_ADAPTER_CPU_ONLY)
LoopAdapterStore g_stores[kMaxDevices];

int current_dev() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxDevices) dev = 0;
    return dev;
}

LoopAdapterStore& current_store() { return g_stores[current_dev()]; }

// ================================ CUDA KERNELS ================================

__device__ __forceinline__ float warp_sum_f(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    return __shfl_sync(0xFFFFFFFFu, v, 0);
}

// Grouped RMSNorm: x [n_tok, hc * n_embd] -> out [n_tok, hc * n_embd]
// Optional rms_out [n_tok, hc] stores sqrt(mean(x^2) + eps) per (tok, stream).
// Launch: grid(hc, n_tok), block(256)
__global__ void grouped_rmsnorm_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                       float* __restrict__ out, float* __restrict__ rms_out, int n_embd, int hc,
                                       float eps) {
    const int c = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const size_t base = ((size_t) t * (size_t) hc + (size_t) c) * (size_t) n_embd;
    const float* xr = x + base;
    const float* wr = w + (size_t) c * (size_t) n_embd;
    float* yr = out + base;

    float sum = 0.0f;
    for (int i = tid; i < n_embd; i += blockDim.x) {
        const float v = xr[i];
        sum += v * v;
    }
    __shared__ float smem[8];
    const int lane = tid & 31, warp = tid >> 5;
    sum = warp_sum_f(sum);
    if (lane == 0) smem[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float tot = (tid < (int) (blockDim.x >> 5)) ? smem[tid] : 0.0f;
        tot = warp_sum_f(tot);
        if (tid == 0) {
            const float ms = tot / (float) n_embd + eps;
            smem[0] = rsqrtf(ms);
            if (rms_out != nullptr) rms_out[(size_t) t * (size_t) hc + (size_t) c] = sqrtf(ms);
        }
    }
    __syncthreads();
    const float inv = smem[0];
    for (int i = tid; i < n_embd; i += blockDim.x) {
        yr[i] = xr[i] * inv * wr[i];
    }
}

// Project A: tmp[t, r] = sum_k x[t, k] * A[r, k]
// Launch: grid(rank, n_tok), block(256)
__global__ void lora_proj_a_f32_kernel(const float* __restrict__ x, int x_ld, const float* __restrict__ a,
                                       float* __restrict__ tmp, int in_dim, int rank) {
    const int r = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const float* xr = x + (size_t) t * (size_t) x_ld;
    const float* ar = a + (size_t) r * (size_t) in_dim;
    float sum = 0.0f;
    for (int k = tid; k < in_dim; k += blockDim.x) sum += xr[k] * ar[k];
    __shared__ float smem[8];
    const int lane = tid & 31, warp = tid >> 5;
    sum = warp_sum_f(sum);
    if (lane == 0) smem[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float tot = (tid < (int) (blockDim.x >> 5)) ? smem[tid] : 0.0f;
        tot = warp_sum_f(tot);
        if (tid == 0) tmp[(size_t) t * (size_t) rank + (size_t) r] = tot;
    }
}

__global__ void lora_proj_a_f16_kernel(const uint16_t* __restrict__ x_f16, int x_ld, const float* __restrict__ a,
                                       float* __restrict__ tmp, int in_dim, int rank) {
    const int r = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const uint16_t* xr = x_f16 + (size_t) t * (size_t) x_ld;
    const float* ar = a + (size_t) r * (size_t) in_dim;
    float sum = 0.0f;
    for (int k = tid; k < in_dim; k += blockDim.x) {
        const float xv = __half2float(*reinterpret_cast<const __half*>(&xr[k]));
        sum += xv * ar[k];
    }
    __shared__ float smem[8];
    const int lane = tid & 31, warp = tid >> 5;
    sum = warp_sum_f(sum);
    if (lane == 0) smem[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float tot = (tid < (int) (blockDim.x >> 5)) ? smem[tid] : 0.0f;
        tot = warp_sum_f(tot);
        if (tid == 0) tmp[(size_t) t * (size_t) rank + (size_t) r] = tot;
    }
}

// Project A over concatenated [ns, na] of width 2 * hc_dim
// Launch: grid(rank, n_tok), block(256)
__global__ void workspace_proj_a_kernel(const float* __restrict__ ns, const float* __restrict__ na,
                                        const float* __restrict__ entry_a, float* __restrict__ tmp, int hc_dim,
                                        int rank) {
    const int r = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const float* nsr = ns + (size_t) t * (size_t) hc_dim;
    const float* nar = na + (size_t) t * (size_t) hc_dim;
    const float* ar = entry_a + (size_t) r * (size_t) (2 * hc_dim);
    float sum = 0.0f;
    for (int k = tid; k < hc_dim; k += blockDim.x) {
        sum += nsr[k] * ar[k] + nar[k] * ar[hc_dim + k];
    }
    __shared__ float smem[8];
    const int lane = tid & 31, warp = tid >> 5;
    sum = warp_sum_f(sum);
    if (lane == 0) smem[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float tot = (tid < (int) (blockDim.x >> 5)) ? smem[tid] : 0.0f;
        tot = warp_sum_f(tot);
        if (tid == 0) tmp[(size_t) t * (size_t) rank + (size_t) r] = tot;
    }
}

// Project B and accumulate into y: y[t, o] += sum_r tmp[t, r] * b_eff[o, r]
// Launch: grid((out_dim + 255) / 256, n_tok), block(256)
__global__ void lora_proj_b_add_kernel(const float* __restrict__ tmp, const float* __restrict__ b_eff,
                                       float* __restrict__ y, int y_ld, int out_dim, int rank) {
    const int o = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (o >= out_dim) return;
    const float* tr = tmp + (size_t) t * (size_t) rank;
    const float* br = b_eff + (size_t) o * (size_t) rank;
    float acc = 0.0f;
    for (int r = 0; r < rank; ++r) acc += tr[r] * br[r];
    y[(size_t) t * (size_t) y_ld + (size_t) o] += acc;
}

// WorkspaceEntry combine:
//   s_hat[t, j] = ns[t, j] * rms_a[t, j / n_embd]
//   delta[t, j] = sum_r tmp[t, r] * entry_b[j, r]
//   R_out[t, j] = anchor[t, j] + gs_eff[j] * (s_hat - anchor[t, j]) + gm_eff[j] * delta
// Launch: grid((hc_dim + 255) / 256, n_tok), block(256)
__global__ void workspace_combine_kernel(const float* __restrict__ anchor, const float* __restrict__ ns,
                                         const float* __restrict__ rms_a, const float* __restrict__ tmp,
                                         const float* __restrict__ entry_b, const float* __restrict__ gs_eff,
                                         const float* __restrict__ gm_eff, float* __restrict__ R_out, int n_embd,
                                         int hc, int hc_dim, int rank) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (j >= hc_dim) return;
    const int c = j / n_embd;
    const size_t idx = (size_t) t * (size_t) hc_dim + (size_t) j;
    const float a = anchor[idx];
    const float s_hat = ns[idx] * rms_a[(size_t) t * (size_t) hc + (size_t) c];
    const float* tr = tmp + (size_t) t * (size_t) rank;
    const float* br = entry_b + (size_t) j * (size_t) rank;
    float delta = 0.0f;
    for (int r = 0; r < rank; ++r) delta += tr[r] * br[r];
    R_out[idx] = a + gs_eff[j] * (s_hat - a) + gm_eff[j] * delta;
}

// CrossPassMixer combine:
//   delta[t, j] = sum_r tmp[t, r] * mix_b[j, r]
//   R_out[t, j] = x[t, j] + dk_eff[j] * x[t, j] + g_eff[j] * delta
// Launch: grid((hc_dim + 255) / 256, n_tok), block(256)
__global__ void mixer_combine_kernel(const float* __restrict__ x, const float* __restrict__ tmp,
                                     const float* __restrict__ mix_b, const float* __restrict__ g_eff,
                                     const float* __restrict__ dk_eff, float* __restrict__ R_out, int hc_dim,
                                     int rank) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (j >= hc_dim) return;
    const size_t idx = (size_t) t * (size_t) hc_dim + (size_t) j;
    const float xv = x[idx];
    const float* tr = tmp + (size_t) t * (size_t) rank;
    const float* br = mix_b + (size_t) j * (size_t) rank;
    float delta = 0.0f;
    for (int r = 0; r < rank; ++r) delta += tr[r] * br[r];
    R_out[idx] = xv + dk_eff[j] * xv + g_eff[j] * delta;
}

// Elementwise FP16 -> FP32 row pack for cuBLAS prefill LoRA path
__global__ void f16_to_f32_rows_kernel(const uint16_t* __restrict__ src, int src_ld, float* __restrict__ dst,
                                       int cols, int rows) {
    const size_t idx = (size_t) blockIdx.x * (size_t) blockDim.x + (size_t) threadIdx.x;
    const size_t total = (size_t) rows * (size_t) cols;
    if (idx >= total) return;
    const int r = (int) (idx / (size_t) cols);
    const int c = (int) (idx % (size_t) cols);
    dst[idx] = __half2float(*reinterpret_cast<const __half*>(&src[(size_t) r * (size_t) src_ld + (size_t) c]));
}

// WorkspaceEntry elementwise combine after cuBLAS computed delta [nt, hc_dim]
__global__ void workspace_combine_delta_kernel(const float* __restrict__ anchor, const float* __restrict__ ns,
                                               const float* __restrict__ rms_a, const float* __restrict__ delta,
                                               const float* __restrict__ gs_eff, const float* __restrict__ gm_eff,
                                               float* __restrict__ R_out, int n_embd, int hc, int hc_dim) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (j >= hc_dim) return;
    const int c = j / n_embd;
    const size_t idx = (size_t) t * (size_t) hc_dim + (size_t) j;
    const float a = anchor[idx];
    const float s_hat = ns[idx] * rms_a[(size_t) t * (size_t) hc + (size_t) c];
    R_out[idx] = a + gs_eff[j] * (s_hat - a) + gm_eff[j] * delta[idx];
}

// CrossPassMixer elementwise combine after cuBLAS computed delta [nt, hc_dim]
__global__ void mixer_combine_delta_kernel(const float* __restrict__ x, const float* __restrict__ delta,
                                           const float* __restrict__ g_eff, const float* __restrict__ dk_eff,
                                           float* __restrict__ R_out, int hc_dim) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (j >= hc_dim) return;
    const size_t idx = (size_t) t * (size_t) hc_dim + (size_t) j;
    const float xv = x[idx];
    R_out[idx] = xv + dk_eff[j] * xv + g_eff[j] * delta[idx];
}

// WorkspaceEntry combine with per-stream delta_rms_match (scales delta to rms_a[t, c]).
// Launch: grid(hc, n_tok), block(256). `delta_buf` [n_tok, hc_dim] is dead scratch (st.d_ws_na).
__global__ void workspace_combine_rms_match_kernel(const float* __restrict__ anchor, const float* __restrict__ ns,
                                                   const float* __restrict__ rms_a, const float* __restrict__ tmp,
                                                   const float* __restrict__ entry_b, float* __restrict__ delta_buf,
                                                   const float* __restrict__ gs_eff, const float* __restrict__ gm_eff,
                                                   float* __restrict__ R_out, int n_embd, int hc, int hc_dim,
                                                   int rank) {
    const int c = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const size_t row_base = (size_t) t * (size_t) hc_dim;
    const int j0 = c * n_embd;
    const float* tr = tmp + (size_t) t * (size_t) rank;

    float sd = 0.0f;
    for (int i = tid; i < n_embd; i += blockDim.x) {
        const int j = j0 + i;
        const float* br = entry_b + (size_t) j * (size_t) rank;
        float d = 0.0f;
        for (int r = 0; r < rank; ++r) d += tr[r] * br[r];
        delta_buf[row_base + (size_t) j] = d;
        sd += d * d;
    }
    __shared__ float smem[8];
    const int lane = tid & 31, warp = tid >> 5;
    sd = warp_sum_f(sd);
    if (lane == 0) smem[warp] = sd;
    __syncthreads();
    if (warp == 0) {
        float tot = (tid < (int) (blockDim.x >> 5)) ? smem[tid] : 0.0f;
        tot = warp_sum_f(tot);
        if (tid == 0) {
            const float ra = rms_a[(size_t) t * (size_t) hc + (size_t) c];
            const float rd = sqrtf(tot / (float) n_embd + kRmsEps);
            smem[0] = ra / rd;
        }
    }
    __syncthreads();
    const float dscale = smem[0];
    const float ra = rms_a[(size_t) t * (size_t) hc + (size_t) c];
    for (int i = tid; i < n_embd; i += blockDim.x) {
        const int j = j0 + i;
        const size_t idx = row_base + (size_t) j;
        const float a = anchor[idx];
        const float s_hat = ns[idx] * ra;
        R_out[idx] = a + gs_eff[j] * (s_hat - a) + gm_eff[j] * (delta_buf[idx] * dscale);
    }
}

// WorkspaceEntry combine with per-stream delta_rms_match after cuBLAS computed delta [n_tok, hc_dim].
// Launch: grid(hc, n_tok), block(256).
__global__ void workspace_combine_delta_rms_match_kernel(const float* __restrict__ anchor,
                                                         const float* __restrict__ ns,
                                                         const float* __restrict__ rms_a,
                                                         const float* __restrict__ delta,
                                                         const float* __restrict__ gs_eff,
                                                         const float* __restrict__ gm_eff,
                                                         float* __restrict__ R_out, int n_embd, int hc, int hc_dim) {
    const int c = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const size_t row_base = (size_t) t * (size_t) hc_dim;
    const int j0 = c * n_embd;

    float sd = 0.0f;
    for (int i = tid; i < n_embd; i += blockDim.x) {
        const float d = delta[row_base + (size_t) (j0 + i)];
        sd += d * d;
    }
    __shared__ float smem[8];
    const int lane = tid & 31, warp = tid >> 5;
    sd = warp_sum_f(sd);
    if (lane == 0) smem[warp] = sd;
    __syncthreads();
    if (warp == 0) {
        float tot = (tid < (int) (blockDim.x >> 5)) ? smem[tid] : 0.0f;
        tot = warp_sum_f(tot);
        if (tid == 0) {
            const float ra = rms_a[(size_t) t * (size_t) hc + (size_t) c];
            const float rd = sqrtf(tot / (float) n_embd + kRmsEps);
            smem[0] = ra / rd;
        }
    }
    __syncthreads();
    const float dscale = smem[0];
    const float ra = rms_a[(size_t) t * (size_t) hc + (size_t) c];
    for (int i = tid; i < n_embd; i += blockDim.x) {
        const int j = j0 + i;
        const size_t idx = row_base + (size_t) j;
        const float a = anchor[idx];
        const float s_hat = ns[idx] * ra;
        R_out[idx] = a + gs_eff[j] * (s_hat - a) + gm_eff[j] * (delta[idx] * dscale);
    }
}

// CrossPassMixer combine with per-stream delta_rms_match (scales delta to rms(x[t, c])).
// Launch: grid(hc, n_tok), block(256). `delta_buf` [n_tok, hc_dim] is dead scratch (st.d_ws_na).
__global__ void mixer_combine_rms_match_kernel(const float* __restrict__ x, const float* __restrict__ tmp,
                                               const float* __restrict__ mix_b, float* __restrict__ delta_buf,
                                               const float* __restrict__ g_eff, const float* __restrict__ dk_eff,
                                               float* __restrict__ R_out, int n_embd, int hc_dim, int rank) {
    const int c = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const size_t row_base = (size_t) t * (size_t) hc_dim;
    const int j0 = c * n_embd;
    const float* tr = tmp + (size_t) t * (size_t) rank;

    float sx = 0.0f, sd = 0.0f;
    for (int i = tid; i < n_embd; i += blockDim.x) {
        const int j = j0 + i;
        const float xv = x[row_base + (size_t) j];
        const float* br = mix_b + (size_t) j * (size_t) rank;
        float d = 0.0f;
        for (int r = 0; r < rank; ++r) d += tr[r] * br[r];
        delta_buf[row_base + (size_t) j] = d;
        sx += xv * xv;
        sd += d * d;
    }
    __shared__ float s1[8], s2[8];
    const int lane = tid & 31, warp = tid >> 5;
    sx = warp_sum_f(sx);
    sd = warp_sum_f(sd);
    if (lane == 0) { s1[warp] = sx; s2[warp] = sd; }
    __syncthreads();
    if (warp == 0) {
        float tx = (tid < (int) (blockDim.x >> 5)) ? s1[tid] : 0.0f;
        float td = (tid < (int) (blockDim.x >> 5)) ? s2[tid] : 0.0f;
        tx = warp_sum_f(tx);
        td = warp_sum_f(td);
        if (tid == 0) {
            const float rx = sqrtf(tx / (float) n_embd + kRmsEps);
            const float rd = sqrtf(td / (float) n_embd + kRmsEps);
            s1[0] = rx / rd;
        }
    }
    __syncthreads();
    const float dscale = s1[0];
    for (int i = tid; i < n_embd; i += blockDim.x) {
        const int j = j0 + i;
        const size_t idx = row_base + (size_t) j;
        const float xv = x[idx];
        R_out[idx] = xv + dk_eff[j] * xv + g_eff[j] * (delta_buf[idx] * dscale);
    }
}

// CrossPassMixer combine with per-stream delta_rms_match after cuBLAS computed delta [n_tok, hc_dim].
// Launch: grid(hc, n_tok), block(256).
__global__ void mixer_combine_delta_rms_match_kernel(const float* __restrict__ x, const float* __restrict__ delta,
                                                     const float* __restrict__ g_eff,
                                                     const float* __restrict__ dk_eff, float* __restrict__ R_out,
                                                     int n_embd, int hc_dim) {
    const int c = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const size_t row_base = (size_t) t * (size_t) hc_dim;
    const int j0 = c * n_embd;

    float sx = 0.0f, sd = 0.0f;
    for (int i = tid; i < n_embd; i += blockDim.x) {
        const size_t idx = row_base + (size_t) (j0 + i);
        const float xv = x[idx];
        const float dv = delta[idx];
        sx += xv * xv;
        sd += dv * dv;
    }
    __shared__ float s1[8], s2[8];
    const int lane = tid & 31, warp = tid >> 5;
    sx = warp_sum_f(sx);
    sd = warp_sum_f(sd);
    if (lane == 0) { s1[warp] = sx; s2[warp] = sd; }
    __syncthreads();
    if (warp == 0) {
        float tx = (tid < (int) (blockDim.x >> 5)) ? s1[tid] : 0.0f;
        float td = (tid < (int) (blockDim.x >> 5)) ? s2[tid] : 0.0f;
        tx = warp_sum_f(tx);
        td = warp_sum_f(td);
        if (tid == 0) {
            const float rx = sqrtf(tx / (float) n_embd + kRmsEps);
            const float rd = sqrtf(td / (float) n_embd + kRmsEps);
            s1[0] = rx / rd;
        }
    }
    __syncthreads();
    const float dscale = s1[0];
    for (int i = tid; i < n_embd; i += blockDim.x) {
        const int j = j0 + i;
        const size_t idx = row_base + (size_t) j;
        const float xv = x[idx];
        R_out[idx] = xv + dk_eff[j] * xv + g_eff[j] * (delta[idx] * dscale);
    }
}

// GDN alpha/beta epilogue: gate = softplus(alpha + dt) * ssm_a; beta = sigmoid(beta)
__global__ void gdn_ab_epilogue_kernel(const float* __restrict__ alpha, const float* __restrict__ beta,
                                       const float* __restrict__ dt, const float* __restrict__ ssm_a,
                                       float* __restrict__ gate_out, float* __restrict__ beta_out, int hv,
                                       int n_tok) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_tok * hv) return;
    const int h = idx % hv;
    const float a = alpha[idx] + dt[h];
    const float sp = (a > 20.0f) ? a : log1pf(expf(a));
    gate_out[idx] = sp * ssm_a[h];
    const float b = beta[idx];
    beta_out[idx] = 1.0f / (1.0f + expf(-b));
}

// Ratio-preserving LoopCD-Hidden with per-stream RMS match
// Launch: grid(hc, n_tok), block(256)
__global__ void loop_cd_hidden_kernel(const float* __restrict__ m_cur, const float* __restrict__ m_ref,
                                      float* __restrict__ R_out, float omega, int n_embd, int hc) {
    const int c = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const size_t base = ((size_t) t * (size_t) hc + (size_t) c) * (size_t) n_embd;
    const float* cr = m_cur + base;
    const float* rr = m_ref + base;
    float* yr = R_out + base;

    float sc = 0.0f, sb = 0.0f;
    for (int i = tid; i < n_embd; i += blockDim.x) {
        const float cv = cr[i];
        const float bv = cv + omega * (cv - rr[i]);
        sc += cv * cv;
        sb += bv * bv;
    }
    __shared__ float s1[8], s2[8];
    const int lane = tid & 31, warp = tid >> 5;
    sc = warp_sum_f(sc);
    sb = warp_sum_f(sb);
    if (lane == 0) { s1[warp] = sc; s2[warp] = sb; }
    __syncthreads();
    if (warp == 0) {
        float t1 = (tid < (int) (blockDim.x >> 5)) ? s1[tid] : 0.0f;
        float t2 = (tid < (int) (blockDim.x >> 5)) ? s2[tid] : 0.0f;
        t1 = warp_sum_f(t1);
        t2 = warp_sum_f(t2);
        if (tid == 0) {
            const float rms_c = sqrtf(t1 / (float) n_embd + 1e-6f);
            const float rms_b = sqrtf(t2 / (float) n_embd + 1e-6f);
            s1[0] = rms_c / rms_b;
        }
    }
    __syncthreads();
    const float scale = s1[0];
    for (int i = tid; i < n_embd; i += blockDim.x) {
        const float cv = cr[i];
        const float bv = cv + omega * (cv - rr[i]);
        yr[i] = bv * scale;
    }
}

bool upload_folded_lora(LoopAdapterStore& st, const std::map<std::string, HostTensor>& tensors,
                        const std::string& pfx, float lora_alpha, int p_idx, int rem_idx, bool per_pass, int max_slot,
                        std::map<std::string, float*>& shared_a, LoopLoraPair& dst, int* skipped_zero_out,
                        std::string& err) {
    FoldedLoraCpu folded;
    if (!fold_lora_cpu(tensors, pfx, lora_alpha, p_idx, rem_idx, per_pass, max_slot, nullptr, folded, err)) {
        return false;
    }
    if (!folded.present) return true;
    if (folded.skipped_zero) {
        if (skipped_zero_out) ++(*skipped_zero_out);
        return true;  // keep dst empty; zero VRAM allocated & fused kernels stay active
    }
    float* d_a = nullptr;
    auto it_sa = shared_a.find(pfx);
    if (it_sa != shared_a.end()) {
        d_a = it_sa->second;
    } else {
        d_a = st.upload_f32(*folded.a_data, err);
        if (!d_a) return false;
        shared_a.emplace(pfx, d_a);
    }
    dst.a = d_a;
    dst.b_eff = st.upload_f32(folded.b_eff, err);
    if (!dst.b_eff) return false;
    dst.in_dim = folded.in_dim;
    dst.out_dim = folded.out_dim;
    dst.rank = folded.rank;
    return true;
}

bool upload_to_store(LoopAdapterStore& st, int dev, const std::map<std::string, HostTensor>& tensors, LoopAdapter& cfg,
                     bool per_pass_cond, const std::vector<bool>& has_mixer_step, std::string& err) {
    st.reset();
    st.device = dev;

    auto req = [&](const std::string& name) -> const HostTensor* {
        auto it = tensors.find(name);
        if (it == tensors.end()) { err = "loop_adapter: missing tensor '" + name + "'"; return nullptr; }
        return &it->second;
    };

    const int max_passes = std::max(cfg.max_passes, 2);
    const int core_len = cfg.core_end - cfg.core_start;
    const int max_slot = (cfg.t_max >= 2) ? std::max(0, cfg.t_max - 2) : -1;

    // 1. WorkspaceEntry shared weights
    const HostTensor* gsb = req("workspace_entry.g_state_base");
    const HostTensor* gmb = req("workspace_entry.g_mix_base");
    {
        const HostTensor* ns_w = req("workspace_entry.norm_s.weight");
        const HostTensor* na_w = req("workspace_entry.norm_a.weight");
        const HostTensor* ea = req("workspace_entry.entry_a");
        const HostTensor* eb = req("workspace_entry.entry_b");
        if (!ns_w || !na_w || !ea || !eb || !gsb || !gmb) { st.reset(); return false; }
        cfg.entry_rank = (int) ea->shape[0];
        st.we.norm_s_w = st.upload_f32(ns_w->data, err);
        st.we.norm_a_w = st.upload_f32(na_w->data, err);
        st.we.entry_a = st.upload_f32(ea->data, err);
        st.we.entry_b = st.upload_f32(eb->data, err);
        if (!st.we.norm_s_w || !st.we.norm_a_w || !st.we.entry_a || !st.we.entry_b) {
            st.reset();
            return false;
        }
    }

    // 2. CrossPassMixers shared weights [core_len] (sparse optional per core step)
    st.mixers.resize((size_t) core_len);
    std::vector<const HostTensor*> mix_gm((size_t) core_len, nullptr), mix_dk((size_t) core_len, nullptr);
    for (int i = 0; i < core_len; ++i) {
        if ((size_t) i >= has_mixer_step.size() || !has_mixer_step[(size_t) i]) continue;
        const std::string pfx = "core_steps." + std::to_string(i) + ".mixer.";
        const HostTensor* nw = req(pfx + "norm.weight");
        const HostTensor* ma = req(pfx + "mix_a");
        const HostTensor* mb = req(pfx + "mix_b");
        const HostTensor* gm = req(pfx + "gamma");
        const HostTensor* dk = req(pfx + "delta_kappa");
        if (!nw || !ma || !mb || !gm || !dk) { st.reset(); return false; }
        const int mr = (int) ma->shape[0];
        if (mr <= 0 || mr > kMaxRank || (cfg.mixer_rank > 0 && mr != cfg.mixer_rank)) {
            err = "loop_adapter: mixer rank mismatch/OOB at core step " + std::to_string(i);
            st.reset();
            return false;
        }
        cfg.mixer_rank = mr;
        auto& mx = st.mixers[(size_t) i];
        mx.present = true;
        mx.rank = mr;
        mx.norm_w = st.upload_f32(nw->data, err);
        mx.mix_a = st.upload_f32(ma->data, err);
        mx.mix_b = st.upload_f32(mb->data, err);
        if (!mx.norm_w || !mx.mix_a || !mx.mix_b) { st.reset(); return false; }
        mix_gm[(size_t) i] = gm;
        mix_dk[(size_t) i] = dk;
    }

    // 3. Per-T folded PassPlans (T = 2 .. max_passes), sharing lora_a across T and pass
    st.plans.resize((size_t) max_passes + 1);
    std::map<std::string, float*> shared_a;
    const size_t n_tgt = (size_t) LoopTarget::kCount;
    int max_in_dim = (int) cfg.n_embd;
    int max_sh_in_dim = 0;
    int total_hooks = 0;
    int skipped_zero = 0;
    auto it_gsp = tensors.find("workspace_entry.g_state_pass");
    auto it_gsr = tensors.find("workspace_entry.g_state_rem");
    auto it_gmp = tensors.find("workspace_entry.g_mix_pass");
    auto it_gmr = tensors.find("workspace_entry.g_mix_rem");

    for (int T = 2; T <= max_passes; ++T) {
        const int extra_p = T - 1;
        PassPlan& plan = st.plans[(size_t) T];
        plan.total_passes = T;
        plan.we_gs_eff.resize((size_t) extra_p, nullptr);
        plan.we_gm_eff.resize((size_t) extra_p, nullptr);
        plan.mix_g_eff.resize((size_t) extra_p * (size_t) core_len, nullptr);
        plan.mix_dk_eff.resize((size_t) extra_p * (size_t) core_len, nullptr);
        plan.core_loras.resize((size_t) extra_p * (size_t) core_len * n_tgt);

        for (int p = 1; p < T; ++p) {
            const int p_idx = p - 1;
            const int rem_idx = T - 1 - p;
            std::vector<float> gs = gsb->data;
            std::vector<float> gm = gmb->data;
            if (per_pass_cond && it_gsp != tensors.end() && it_gsr != tensors.end() && it_gmp != tensors.end() &&
                it_gmr != tensors.end()) {
                const int nsl = (int) it_gsp->second.shape[0];
                const int pi = clamp_slot(p_idx, nsl, max_slot);
                const int ri = clamp_slot(rem_idx, nsl, max_slot);
                for (int64_t j = 0; j < cfg.hc_dim; ++j) {
                    gs[(size_t) j] += it_gsp->second.data[(size_t) pi * (size_t) cfg.hc_dim + (size_t) j] +
                                      it_gsr->second.data[(size_t) ri * (size_t) cfg.hc_dim + (size_t) j];
                    gm[(size_t) j] += it_gmp->second.data[(size_t) pi * (size_t) cfg.hc_dim + (size_t) j] +
                                      it_gmr->second.data[(size_t) ri * (size_t) cfg.hc_dim + (size_t) j];
                }
            }
            for (float& v : gs) v = std::tanh(v);
            plan.we_gs_eff[(size_t) p_idx] = st.upload_f32(gs, err);
            plan.we_gm_eff[(size_t) p_idx] = st.upload_f32(gm, err);
            if (!plan.we_gs_eff[(size_t) p_idx] || !plan.we_gm_eff[(size_t) p_idx]) { st.reset(); return false; }

            for (int i = 0; i < core_len; ++i) {
                const size_t mi = (size_t) p_idx * (size_t) core_len + (size_t) i;
                if (st.mixers[(size_t) i].present) {
                    const std::string pfx = "core_steps." + std::to_string(i) + ".mixer.";
                    auto it_gp = tensors.find(pfx + "gamma_pass");
                    auto it_gr = tensors.find(pfx + "gamma_rem");
                    auto it_dp = tensors.find(pfx + "dkappa_pass");
                    auto it_dr = tensors.find(pfx + "dkappa_rem");
                    std::vector<float> gv = mix_gm[(size_t) i]->data;
                    std::vector<float> dv = mix_dk[(size_t) i]->data;
                    if (per_pass_cond && it_gp != tensors.end() && it_gr != tensors.end() && it_dp != tensors.end() &&
                        it_dr != tensors.end()) {
                        const int nsl = (int) it_gp->second.shape[0];
                        const int pi = clamp_slot(p_idx, nsl, max_slot);
                        const int ri = clamp_slot(rem_idx, nsl, max_slot);
                        for (int64_t j = 0; j < cfg.hc_dim; ++j) {
                            gv[(size_t) j] += it_gp->second.data[(size_t) pi * (size_t) cfg.hc_dim + (size_t) j] +
                                              it_gr->second.data[(size_t) ri * (size_t) cfg.hc_dim + (size_t) j];
                            dv[(size_t) j] += it_dp->second.data[(size_t) pi * (size_t) cfg.hc_dim + (size_t) j] +
                                              it_dr->second.data[(size_t) ri * (size_t) cfg.hc_dim + (size_t) j];
                        }
                    }
                    plan.mix_g_eff[mi] = st.upload_f32(gv, err);
                    plan.mix_dk_eff[mi] = st.upload_f32(dv, err);
                    if (!plan.mix_g_eff[mi] || !plan.mix_dk_eff[mi]) { st.reset(); return false; }
                }

                const std::string lpfx = "core_steps." + std::to_string(i) + ".layer.";
                for (int t = 0; t < (int) LoopTarget::kCount; ++t) {
                    LoopLoraPair& dst = plan.core_loras[mi * n_tgt + (size_t) t];
                    if (!upload_folded_lora(st, tensors, lpfx + target_suffix((LoopTarget) t), cfg.lora_alpha, p_idx,
                                            rem_idx, per_pass_cond, max_slot, shared_a, dst,
                                            (T == 2) ? &skipped_zero : nullptr, err)) {
                        st.reset();
                        return false;
                    }
                    if (dst.valid()) {
                        if (T == 2) ++total_hooks;
                        if (dst.in_dim > max_in_dim) max_in_dim = dst.in_dim;
                        if (is_shared_expert_target((LoopTarget) t) && dst.in_dim > max_sh_in_dim)
                            max_sh_in_dim = dst.in_dim;
                    }
                }
            }
        }
    }

    // 4. Coda LoRAs (pass == 0, shared across T >= 2)
    const int n_coda = std::min(cfg.coda_lora_layers, (int) (cfg.n_layers - cfg.core_end));
    cfg.coda_lora_layers = std::max(0, n_coda);
    st.coda_loras.resize((size_t) cfg.coda_lora_layers * n_tgt);
    for (int j = 0; j < cfg.coda_lora_layers; ++j) {
        const std::string cpfx = "coda." + std::to_string(j) + ".";
        for (int t = 0; t < (int) LoopTarget::kCount; ++t) {
            LoopLoraPair& dst = st.coda_loras[(size_t) j * n_tgt + (size_t) t];
            if (!upload_folded_lora(st, tensors, cpfx + target_suffix((LoopTarget) t), cfg.lora_alpha, -1, -1, false,
                                    max_slot, shared_a, dst, &skipped_zero, err)) {
                st.reset();
                return false;
            }
            if (dst.valid()) {
                ++total_hooks;
                if (dst.in_dim > max_in_dim) max_in_dim = dst.in_dim;
                if (is_shared_expert_target((LoopTarget) t) && dst.in_dim > max_sh_in_dim)
                    max_sh_in_dim = dst.in_dim;
            }
        }
    }

    // 5. Fixed scratch buffers + cuBLAS handles for fast batched prefill
    st.max_f16_in_dim = max_in_dim;
    st.max_sh_f16_in_dim = max_sh_in_dim;
    st.d_lora_tmp = static_cast<float*>(st.alloc_dev((size_t) kChunkTok * kMaxRank * sizeof(float), err));
    st.d_sh_lora_tmp = static_cast<float*>(st.alloc_dev((size_t) kChunkTok * kMaxRank * sizeof(float), err));
    st.d_f16_tmp = static_cast<float*>(st.alloc_dev((size_t) kChunkTok * (size_t) max_in_dim * sizeof(float), err));
    if (max_sh_in_dim > 0) {
        st.d_sh_f16_tmp =
            static_cast<float*>(st.alloc_dev((size_t) kChunkTok * (size_t) max_sh_in_dim * sizeof(float), err));
    }
    st.d_ws_ns = static_cast<float*>(st.alloc_dev((size_t) kChunkTok * (size_t) cfg.hc_dim * sizeof(float), err));
    st.d_ws_na = static_cast<float*>(st.alloc_dev((size_t) kChunkTok * (size_t) cfg.hc_dim * sizeof(float), err));
    st.d_ws_rms = static_cast<float*>(st.alloc_dev((size_t) kChunkTok * (size_t) cfg.hc * sizeof(float), err));
    if (!st.d_lora_tmp || !st.d_sh_lora_tmp || !st.d_f16_tmp || (max_sh_in_dim > 0 && !st.d_sh_f16_tmp) ||
        !st.d_ws_ns || !st.d_ws_na || !st.d_ws_rms) {
        st.reset();
        return false;
    }
    if (cublasCreate(&st.blas) != CUBLAS_STATUS_SUCCESS) {
        st.blas = nullptr;  // graceful fallback to custom kernels
    }
    if (max_sh_in_dim > 0) {
        if (cublasCreate(&st.sh_blas) != CUBLAS_STATUS_SUCCESS) {
            st.sh_blas = nullptr;  // graceful fallback to custom kernels for shared-expert lane
        }
    }

    cfg.total_lora_hooks = total_hooks;
    cfg.skipped_zero_loras = skipped_zero;
    st.ready = true;
    return true;
}
#endif  // !STRATA_LOOP_ADAPTER_CPU_ONLY

}  // namespace

const LoopAdapter& loop_adapter() { return g_pub; }

const LoopLoraPair* LoopAdapter::lora(int pass, int64_t layer, LoopTarget target) const {
#if defined(STRATA_LOOP_ADAPTER_CPU_ONLY)
    (void) pass;
    (void) layer;
    (void) target;
    return nullptr;
#else
    if (!loaded()) return nullptr;
    const LoopAdapterStore& st = current_store();
    if (!st.ready) return nullptr;
    const int ti = (int) target;
    if (ti < 0 || ti >= (int) LoopTarget::kCount) return nullptr;
    if (pass >= 1 && pass < num_passes && layer >= core_start && layer < core_end) {
        if ((size_t) num_passes >= st.plans.size()) return nullptr;
        const auto& plan = st.plans[(size_t) num_passes];
        const size_t idx =
            ((size_t) (pass - 1) * (size_t) core_len() + (size_t) (layer - core_start)) * (size_t) LoopTarget::kCount +
            (size_t) ti;
        if (idx < plan.core_loras.size() && plan.core_loras[idx].valid()) return &plan.core_loras[idx];
        return nullptr;
    }
    if (pass == 0 && layer >= core_end && layer < core_end + coda_lora_layers) {
        const size_t idx = (size_t) (layer - core_end) * (size_t) LoopTarget::kCount + (size_t) ti;
        if (idx < st.coda_loras.size() && st.coda_loras[idx].valid()) return &st.coda_loras[idx];
        return nullptr;
    }
    return nullptr;
#endif
}

void loop_adapter_free() {
#if !defined(STRATA_LOOP_ADAPTER_CPU_ONLY)
    for (int d = 0; d < kMaxDevices; ++d) g_stores[d].reset();
#endif
    g_pub = LoopAdapter{};
}

bool loop_adapter_load(const std::string& safetensors_path, int default_passes, int max_passes, float cd_omega,
                       int64_t n_layers, int64_t n_embd, int64_t hc, std::string& summary, std::string& err) {
    loop_adapter_free();
    if (default_passes < 1) {
        err = "loop_adapter: --loop-passes must be >= 1 (got " + std::to_string(default_passes) + ")";
        return false;
    }
    if (max_passes < default_passes) max_passes = default_passes;
    if (max_passes > 8) {
        err = "loop_adapter: --loop-passes > 8 is not supported";
        return false;
    }

    LoopAdapter cfg;
    cfg.num_passes = default_passes;
    cfg.max_passes = max_passes;
    cfg.cd_omega = cd_omega;
    cfg.n_layers = n_layers;
    cfg.n_embd = n_embd;
    cfg.hc = hc;
    cfg.hc_dim = n_embd * hc;
    cfg.ckpt_path = safetensors_path;
    // Geometry-aware defaults when neither __metadata__ nor sidecar JSON overrides them.
    if (n_layers == 40) {  // q4_lite (Qwen4-35B-A3B)
        cfg.core_start = 12;
        cfg.core_end = 28;
    } else if (n_layers == 48) {  // flash_next (Qwen3.8-Flash-Next)
        cfg.core_start = 16;
        cfg.core_end = 32;
    }
    bool per_pass_cond = true;
    bool has_coda_override = false;
    bool has_delta_rms_override = false;
    std::vector<int> expected_mixer_layers;

    std::map<std::string, HostTensor> tensors;
    std::map<std::string, std::string> metadata;
    if (!load_safetensors_cpu(safetensors_path, tensors, err, &metadata)) return false;

    // Apply safetensors __metadata__ first (sidecar JSON overrides below if present).
    {
        auto parse_meta_int = [&](const char* k, int& dst) -> bool {
            auto it = metadata.find(k);
            if (it == metadata.end()) return true;
            char* ep = nullptr;
            const long v = std::strtol(it->second.c_str(), &ep, 10);
            if (ep == it->second.c_str() || *ep != '\0' || v < std::numeric_limits<int>::min() ||
                v > std::numeric_limits<int>::max()) {
                err = "loop_adapter: invalid integer metadata '" + std::string(k) + "'='" + it->second + "'";
                return false;
            }
            dst = static_cast<int>(v);
            return true;
        };
        auto parse_meta_flt = [&](const char* k, float& dst) -> bool {
            auto it = metadata.find(k);
            if (it == metadata.end()) return true;
            char* ep = nullptr;
            const float v = std::strtof(it->second.c_str(), &ep);
            if (ep == it->second.c_str() || *ep != '\0' || !std::isfinite(v)) {
                err = "loop_adapter: invalid float metadata '" + std::string(k) + "'='" + it->second + "'";
                return false;
            }
            dst = v;
            return true;
        };
        auto it_fmt = metadata.find("format");
        if (it_fmt != metadata.end()) cfg.format = it_fmt->second;
        auto it_mode = metadata.find("mode");
        if (it_mode != metadata.end()) cfg.mode = it_mode->second;
        auto it_shat = metadata.find("s_hat_mode");
        if (it_shat != metadata.end()) cfg.s_hat_mode = it_shat->second;
        auto it_coda = metadata.find("coda_lora_layers");
        if (it_coda != metadata.end()) has_coda_override = true;
        auto it_drm = metadata.find("delta_rms_match");
        if (it_drm != metadata.end()) {
            has_delta_rms_override = true;
            if (it_drm->second == "true" || it_drm->second == "1") cfg.delta_rms_match = true;
            else if (it_drm->second == "false" || it_drm->second == "0") cfg.delta_rms_match = false;
            else {
                err = "loop_adapter: invalid boolean metadata 'delta_rms_match'='" + it_drm->second + "'";
                return false;
            }
        }
        if (!parse_meta_int("core_start", cfg.core_start) ||
            !parse_meta_int("core_end", cfg.core_end) ||
            !parse_meta_int("coda_lora_layers", cfg.coda_lora_layers) ||
            !parse_meta_int("t_max", cfg.t_max) ||
            !parse_meta_int("T_max", cfg.t_max) ||
            !parse_meta_int("max_trained_passes", cfg.t_max) ||
            !parse_meta_flt("lora_alpha", cfg.lora_alpha)) {
            return false;
        }
        auto it_ppc = metadata.find("per_pass_conditioning");
        if (it_ppc != metadata.end()) {
            if (it_ppc->second == "true" || it_ppc->second == "1") per_pass_cond = true;
            else if (it_ppc->second == "false" || it_ppc->second == "0") per_pass_cond = false;
            else {
                err = "loop_adapter: invalid boolean metadata 'per_pass_conditioning'='" + it_ppc->second + "'";
                return false;
            }
        }
    }

    // Try sidecar JSON (<stem>.json) for core_start, core_end, coda_lora_layers, lora_alpha, t_max, mode, mixer_layers.
    {
        std::string jpath = safetensors_path;
        const size_t dot = jpath.rfind(".safetensors");
        if (dot != std::string::npos && dot + 12 == jpath.size()) {
            jpath.replace(dot, 12, ".json");
            std::ifstream jf(jpath);
            if (jf) {
                std::string jtxt((std::istreambuf_iterator<char>(jf)), std::istreambuf_iterator<char>());
                if (jf.bad()) {
                    err = "loop_adapter: failed to read sidecar " + jpath;
                    return false;
                }
                JsonVal jroot;
                if (!parse_json(jtxt, jroot) || jroot.type != JsonVal::kObj) {
                    err = "loop_adapter: malformed sidecar " + jpath;
                    return false;
                }
                auto read_cfg_obj = [&](const JsonVal& obj_val) -> bool {
                    if (obj_val.type != JsonVal::kObj) {
                        err = "loop_adapter: malformed sidecar " + jpath;
                        return false;
                    }
                    auto get_int = [&](const char* k, int& dst) -> bool {
                        auto it = obj_val.obj.find(k);
                        if (it == obj_val.obj.end()) return true;
                        const JsonVal& v = it->second;
                        if (v.type != JsonVal::kNum || !std::isfinite(v.num) || v.num != std::floor(v.num) ||
                            v.num < static_cast<double>(std::numeric_limits<int>::min()) ||
                            v.num > static_cast<double>(std::numeric_limits<int>::max())) {
                            err = "loop_adapter: invalid integer '" + std::string(k) + "' in sidecar " + jpath;
                            return false;
                        }
                        dst = static_cast<int>(v.num);
                        return true;
                    };
                    auto get_flt = [&](const char* k, float& dst) -> bool {
                        auto it = obj_val.obj.find(k);
                        if (it == obj_val.obj.end()) return true;
                        const JsonVal& v = it->second;
                        if (v.type != JsonVal::kNum || !std::isfinite(v.num) ||
                            !std::isfinite(static_cast<float>(v.num))) {
                            err = "loop_adapter: invalid float '" + std::string(k) + "' in sidecar " + jpath;
                            return false;
                        }
                        dst = static_cast<float>(v.num);
                        return true;
                    };
                    auto get_bool = [&](const char* k, bool& dst) -> bool {
                        auto it = obj_val.obj.find(k);
                        if (it == obj_val.obj.end()) return true;
                        if (it->second.type != JsonVal::kBool) {
                            err = "loop_adapter: invalid boolean '" + std::string(k) + "' in sidecar " + jpath;
                            return false;
                        }
                        dst = it->second.b;
                        return true;
                    };
                    auto get_str = [&](const char* k, std::string& dst) -> bool {
                        auto it = obj_val.obj.find(k);
                        if (it == obj_val.obj.end()) return true;
                        if (it->second.type != JsonVal::kStr) {
                            err = "loop_adapter: invalid string '" + std::string(k) + "' in sidecar " + jpath;
                            return false;
                        }
                        dst = it->second.str;
                        return true;
                    };
                    auto get_int_arr = [&](const char* k, std::vector<int>& dst) -> bool {
                        auto it = obj_val.obj.find(k);
                        if (it == obj_val.obj.end()) return true;
                        if (it->second.type != JsonVal::kArr) {
                            err = "loop_adapter: invalid array '" + std::string(k) + "' in sidecar " + jpath;
                            return false;
                        }
                        dst.clear();
                        for (const auto& elem : it->second.arr) {
                            if (elem.type != JsonVal::kNum || !std::isfinite(elem.num) ||
                                elem.num != std::floor(elem.num) ||
                                elem.num < static_cast<double>(std::numeric_limits<int>::min()) ||
                                elem.num > static_cast<double>(std::numeric_limits<int>::max())) {
                                err = "loop_adapter: invalid integer in '" + std::string(k) + "' in sidecar " + jpath;
                                return false;
                            }
                            dst.push_back(static_cast<int>(elem.num));
                        }
                        return true;
                    };
                    if (obj_val.obj.find("coda_lora_layers") != obj_val.obj.end()) has_coda_override = true;
                    if (obj_val.obj.find("delta_rms_match") != obj_val.obj.end()) has_delta_rms_override = true;
                    int lora_rank_dummy = 0;
                    if (!get_int("lora_rank", lora_rank_dummy)) return false;
                    if (lora_rank_dummy < 0 || lora_rank_dummy > kMaxRank) {
                        err = "loop_adapter: invalid lora_rank=" + std::to_string(lora_rank_dummy) +
                              " (expected [0, " + std::to_string(kMaxRank) + "])";
                        return false;
                    }
                    return get_int("core_start", cfg.core_start) && get_int("core_end", cfg.core_end) &&
                           get_int("coda_lora_layers", cfg.coda_lora_layers) && get_int("t_max", cfg.t_max) &&
                           get_int("T_max", cfg.t_max) && get_int("max_trained_passes", cfg.t_max) &&
                           get_flt("lora_alpha", cfg.lora_alpha) &&
                           get_bool("per_pass_conditioning", per_pass_cond) &&
                           get_bool("delta_rms_match", cfg.delta_rms_match) &&
                           get_str("mode", cfg.mode) && get_str("s_hat_mode", cfg.s_hat_mode) &&
                           get_int_arr("mixer_layers", expected_mixer_layers);
                };
                if (!read_cfg_obj(jroot)) return false;
                auto it_lc = jroot.obj.find("loop_config");
                if (it_lc != jroot.obj.end()) {
                    if (!read_cfg_obj(it_lc->second)) return false;
                }
            }
        }
    }

    if (!has_coda_override && cfg.format == "alesha-v3") {
        bool any_coda = false;
        for (const auto& [k, _] : tensors) {
            if (k.rfind("coda.", 0) == 0) { any_coda = true; break; }
        }
        if (!any_coda) cfg.coda_lora_layers = 0;
    }
    if (!has_delta_rms_override) {
        cfg.delta_rms_match = (cfg.format == "alesha-v3");
    }

    if (cfg.core_start < 0 || cfg.core_end <= cfg.core_start || cfg.core_end > n_layers) {
        err = "loop_adapter: invalid core range [" + std::to_string(cfg.core_start) + ", " +
              std::to_string(cfg.core_end) + ") for n_layers=" + std::to_string(n_layers);
        return false;
    }
    if (cfg.t_max < 1 || cfg.t_max > 8) {
        err = "loop_adapter: invalid t_max=" + std::to_string(cfg.t_max) + " (expected [1, 8])";
        return false;
    }
    if (cfg.coda_lora_layers < 0) {
        err = "loop_adapter: invalid coda_lora_layers=" + std::to_string(cfg.coda_lora_layers) + " (expected >= 0)";
        return false;
    }
    if (cfg.mode != "gated_workspace") {
        err = "loop_adapter: only mode='gated_workspace' is currently implemented (got '" + cfg.mode + "')";
        return false;
    }
    if (cfg.s_hat_mode != "rms_match") {
        err = "loop_adapter: only s_hat_mode='rms_match' is currently implemented (got '" + cfg.s_hat_mode + "')";
        return false;
    }

    // Strict schema + unread-tensor accounting + zero-LoRA check on CPU before any GPU allocation.
    std::vector<bool> has_mixer_step;
    if (!validate_and_account_cpu(tensors, cfg, per_pass_cond, expected_mixer_layers, has_mixer_step, err)) {
        return false;
    }

    if (max_passes == 1) {
        g_pub = cfg;
        g_per_pass_cond = per_pass_cond;
        char buf[384];
        std::snprintf(buf, sizeof buf,
                      "T=1 (stock parity) core=[%d,%d) coda=%d t_max=%d mode=%s delta_rms=%d; "
                      "%d tensors read, %d skipped (all-zero), %d unread",
                      cfg.core_start, cfg.core_end, cfg.coda_lora_layers, cfg.t_max, cfg.mode.c_str(),
                      cfg.delta_rms_match ? 1 : 0, cfg.tensors_read, cfg.skipped_zero_loras, cfg.tensors_unread);
        summary = buf;
        return true;
    }

#if defined(STRATA_LOOP_ADAPTER_CPU_ONLY)
    err = "loop_adapter: GPU upload disabled in CPU-only build";
    return false;
#else
    const int dev = current_dev();
    if (!upload_to_store(g_stores[dev], dev, tensors, cfg, per_pass_cond, has_mixer_step, err)) return false;
#endif

    cfg.is_loaded = true;
    g_pub = cfg;
    g_per_pass_cond = per_pass_cond;

    char buf[384];
    std::snprintf(buf, sizeof buf,
                  "T=%d (max=%d) core=[%d,%d) coda=%d hooks=%d mode=%s delta_rms=%d cd_omega=%.3f; "
                  "%d tensors read, %d skipped (all-zero), %d unread",
                  cfg.num_passes, cfg.max_passes, cfg.core_start, cfg.core_end, cfg.coda_lora_layers,
                  cfg.total_lora_hooks, cfg.mode.c_str(), cfg.delta_rms_match ? 1 : 0, cfg.cd_omega,
                  cfg.tensors_read, cfg.skipped_zero_loras, cfg.tensors_unread);
    summary = buf;
    return true;
}

bool loop_adapter_set_passes(int num_passes, std::string& err) {
    if (num_passes == g_pub.num_passes) return true;
    if (num_passes < 1) {
        err = "loop_adapter: loop_passes must be >= 1";
        return false;
    }
    if (!g_pub.capable()) {
        if (num_passes == 1) return true;
        err = "loop_adapter: loop_passes=" + std::to_string(num_passes) + " requires --loop-adapter";
        return false;
    }
    if (num_passes > g_pub.max_passes) {
        err = "loop_adapter: loop_passes=" + std::to_string(num_passes) + " exceeds loaded max_passes=" +
              std::to_string(g_pub.max_passes);
        return false;
    }
    g_pub.num_passes = num_passes;
    return true;
}

bool loop_adapter_replicate(std::string& err) {
#if defined(STRATA_LOOP_ADAPTER_CPU_ONLY)
    err = "loop_adapter: GPU replicate disabled in CPU-only build";
    return false;
#else
    if (!g_pub.capable()) return true;
    const int dev = current_dev();
    if (g_stores[dev].ready) return true;
    std::map<std::string, HostTensor> tensors;
    if (!load_safetensors_cpu(g_pub.ckpt_path, tensors, err)) return false;
    const std::vector<int> expected_mixers = g_pub.mixer_layers;
    LoopAdapter cfg_copy = g_pub;
    std::vector<bool> has_mixer_step;
    if (!validate_and_account_cpu(tensors, cfg_copy, g_per_pass_cond, expected_mixers, has_mixer_step, err)) {
        return false;
    }
    return upload_to_store(g_stores[dev], dev, tensors, cfg_copy, g_per_pass_cond, has_mixer_step, err);
#endif
}

int64_t loop_extra_gdn_slots(int64_t layer_lo, int64_t layer_hi, int64_t qsa_interval) {
    const LoopAdapter& la = g_pub;
    if (!la.capable()) return 0;
    const int64_t I = std::max<int64_t>(qsa_interval, 1);
    int64_t n_core_gdn = 0;
    for (int64_t l = std::max<int64_t>(layer_lo, la.core_start); l < std::min<int64_t>(layer_hi, la.core_end); ++l) {
        if ((l % I) != (I - 1)) ++n_core_gdn;
    }
    return n_core_gdn * (int64_t) la.max_extra_passes();
}

int64_t loop_extra_qsa_slots(int64_t layer_lo, int64_t layer_hi, int64_t qsa_interval) {
    const LoopAdapter& la = g_pub;
    if (!la.capable()) return 0;
    const int64_t I = std::max<int64_t>(qsa_interval, 1);
    int64_t n_core_qsa = 0;
    for (int64_t l = std::max<int64_t>(layer_lo, la.core_start); l < std::min<int64_t>(layer_hi, la.core_end); ++l) {
        if ((l % I) == (I - 1)) ++n_core_qsa;
    }
    return n_core_qsa * (int64_t) la.max_extra_passes();
}

std::vector<LoopStep> build_loop_schedule(int64_t n_layers, int64_t qsa_interval, int64_t layer_lo, int64_t layer_hi) {
    const int64_t I = std::max<int64_t>(qsa_interval, 1);
    if (layer_hi < 0 || layer_hi > n_layers) layer_hi = n_layers;
    if (layer_lo < 0) layer_lo = 0;

    std::vector<int64_t> base_gdn((size_t) n_layers, -1);
    std::vector<int64_t> base_qsa((size_t) n_layers, -1);
    int64_t gi = 0, qi = 0;
    for (int64_t l = 0; l < n_layers; ++l) {
        if ((l % I) == (I - 1)) base_qsa[(size_t) l] = qi++;
        else base_gdn[(size_t) l] = gi++;
    }

    const LoopAdapter& la = g_pub;
    std::vector<LoopStep> out;
    if (!la.loaded()) {
        out.reserve((size_t) (layer_hi - layer_lo));
        for (int64_t l = layer_lo; l < layer_hi; ++l) {
            LoopStep s;
            s.layer = l;
            s.pass = 0;
            s.gdn_slot = base_gdn[(size_t) l];
            s.qsa_slot = base_qsa[(size_t) l];
            s.materialize_after = (l == n_layers - 1) || (l == layer_hi - 1 && layer_hi < n_layers);
            s.pending_before = (l > layer_lo);
            out.push_back(s);
        }
        return out;
    }

    // Extra slots in SessionState immediately follow this stage's base range [ord0, ord0 + base_range).
    int64_t next_extra_gdn = layer_hi - layer_hi / I;
    int64_t next_extra_qsa = layer_hi / I;
    // Prelude + Core pass 0
    for (int64_t l = layer_lo; l < std::min<int64_t>(layer_hi, (int64_t) la.core_end); ++l) {
        LoopStep s;
        s.layer = l;
        s.pass = 0;
        s.gdn_slot = base_gdn[(size_t) l];
        s.qsa_slot = base_qsa[(size_t) l];
        s.save_anchor_before = (layer_lo == la.core_start && l == la.core_start);
        s.save_anchor_after = (l == la.core_start - 1 && layer_hi >= la.core_end);
        s.save_mprev_after = (l == la.core_end - 1 && layer_lo <= la.core_start);
        out.push_back(s);
    }
    // Extra passes p = 1..T-1 over [core_start, core_end)
    if (layer_lo <= la.core_start && layer_hi >= la.core_end) {
        for (int p = 1; p < la.num_passes; ++p) {
            for (int i = 0; i < la.core_len(); ++i) {
                const int64_t l = la.core_start + i;
                LoopStep s;
                s.layer = l;
                s.pass = p;
                s.core_step = i;
                if ((l % I) == (I - 1)) s.qsa_slot = next_extra_qsa++;
                else s.gdn_slot = next_extra_gdn++;
                s.run_workspace_entry = (i == 0);
                s.run_cross_pass_mixer = true;
                s.save_mprev_after = (i == la.core_len() - 1);
                out.push_back(s);
            }
        }
    }
    // Coda [core_end, layer_hi)
    for (int64_t l = std::max<int64_t>(layer_lo, (int64_t) la.core_end); l < layer_hi; ++l) {
        LoopStep s;
        s.layer = l;
        s.pass = 0;
        s.gdn_slot = base_gdn[(size_t) l];
        s.qsa_slot = base_qsa[(size_t) l];
        out.push_back(s);
    }

    // Mark materialization and pending FFN write flags consistently across all step boundaries
    for (size_t idx = 0; idx < out.size(); ++idx) {
        LoopStep& cur = out[idx];
        const bool next_needs_r =
            (idx + 1 < out.size()) &&
            (out[idx + 1].run_workspace_entry || out[idx + 1].run_cross_pass_mixer || out[idx + 1].save_anchor_before);
        const bool stage_exit = (idx + 1 == out.size() && layer_hi < n_layers);
        cur.materialize_after = (cur.layer == n_layers - 1 && cur.pass == 0) || stage_exit || cur.save_anchor_after ||
                                cur.save_mprev_after || next_needs_r;
        cur.pending_before = (idx > 0) && !out[idx - 1].materialize_after;
    }
    return out;
}

bool loop_split_cyclic(const std::vector<int64_t>& stage_begin) {
    const LoopAdapter& la = g_pub;
    if (!la.loaded()) return false;
    for (size_t i = 1; i < stage_begin.size(); ++i)
        if (stage_begin[i] > la.core_start && stage_begin[i] < la.core_end) return true;
    return false;
}

std::vector<LoopVisit> build_loop_itinerary(int64_t n_layers, int64_t qsa_interval, const std::vector<int64_t>& stage_begin) {
    std::vector<LoopVisit> visits;
    const LoopAdapter& la = g_pub;
    if (!la.loaded() || stage_begin.empty() || stage_begin[0] != 0) return visits;
    const int64_t I = std::max<int64_t>(qsa_interval, 1);
    const int64_t A = la.core_start, B = la.core_end;
    const int P = la.num_passes;
    const int S = (int) stage_begin.size();
    auto is_q = [&](int64_t l) { return (l % I) == (I - 1); };
    auto owner_of = [&](int64_t l) {
        int o = 0;
        while (o + 1 < S && l >= stage_begin[(size_t) o + 1]) ++o;
        return o;
    };
    auto stage_end = [&](int o) { return o + 1 < S ? stage_begin[(size_t) o + 1] : n_layers; };
    auto F = [&](bool q, int64_t x) { return q ? x / I : x - x / I; };   // layers of the type in [0, x)
    // per owner and type: the core layers it holds (h) and each one's rank (r)
    std::vector<int64_t> rank((size_t) n_layers, 0), h_g((size_t) S, 0), h_q((size_t) S, 0);
    for (int64_t l = A; l < B; ++l) {
        const int o = owner_of(l);
        rank[(size_t) l] = is_q(l) ? h_q[(size_t) o]++ : h_g[(size_t) o]++;
    }
    auto base_step = [&](int64_t l) {
        LoopStep s;
        s.layer = l;
        s.pass = 0;
        if (is_q(l)) s.qsa_slot = F(true, l);
        else s.gdn_slot = F(false, l);
        return s;
    };
    std::vector<LoopStep> order;
    for (int64_t l = 0; l < B; ++l) order.push_back(base_step(l));
    for (int p = 1; p < P; ++p)
        for (int64_t l = A; l < B; ++l) {
            const int o = owner_of(l);
            const bool q = is_q(l);
            LoopStep s;
            s.layer = l;
            s.pass = p;
            s.core_step = (int) (l - A);
            const int64_t slot = F(q, stage_end(o)) + (int64_t) (p - 1) * (q ? h_q[(size_t) o] : h_g[(size_t) o]) + rank[(size_t) l];
            if (q) s.qsa_slot = slot;
            else s.gdn_slot = slot;
            s.run_workspace_entry = l == A;
            s.run_cross_pass_mixer = true;
            order.push_back(s);
        }
    for (int64_t l = B; l < n_layers; ++l) order.push_back(base_step(l));
    // the anchor is the core's materialized input on pass 0, kept by the core's first owner
    if (A > 0 && owner_of(A - 1) == owner_of(A)) order[(size_t) A - 1].save_anchor_after = true;
    else order[(size_t) A].save_anchor_before = true;
    for (LoopStep& s : order)
        if (s.layer == B - 1) s.save_mprev_after = true;   // every pass: the next pass's m_prev, and LoopCD on the last
    // coalesce consecutive steps of one owner
    for (const LoopStep& s : order) {
        const int o = owner_of(s.layer);
        if (visits.empty() || visits.back().owner != o) {
            visits.emplace_back();
            visits.back().owner = o;
        }
        visits.back().steps.push_back(s);
    }
    const int last_core_owner = owner_of(B - 1);
    std::vector<bool> seen((size_t) S, false);
    for (size_t j = 0; j < visits.size(); ++j) {
        LoopVisit& v = visits[j];
        v.embed = j == 0;
        v.head = j + 1 == visits.size();
        v.owner_first = !seen[(size_t) v.owner];
        seen[(size_t) v.owner] = true;
        const LoopStep& first = v.steps.front();
        if (first.pass >= 1) {
            if (first.run_workspace_entry) v.mprev_in = 1;
            else if (v.owner != last_core_owner) {
                v.mprev_in = 2;
                visits[j - 1].mprev_out = true;
            }
        }
        for (const LoopStep& s : v.steps) v.ple = v.ple || (s.layer == 1 && s.pass == 0);
        for (size_t i = 0; i < v.steps.size(); ++i) {
            LoopStep& cur = v.steps[i];
            const bool next_needs_r = i + 1 < v.steps.size() &&
                                      (v.steps[i + 1].run_workspace_entry || v.steps[i + 1].run_cross_pass_mixer ||
                                       v.steps[i + 1].save_anchor_before);
            const bool exit = i + 1 == v.steps.size() && !v.head;
            cur.materialize_after = (cur.layer == n_layers - 1 && cur.pass == 0) || exit || cur.save_anchor_after ||
                                    cur.save_mprev_after || next_needs_r;
            cur.pending_before = i > 0 && !v.steps[i - 1].materialize_after;
        }
    }
    std::fill(seen.begin(), seen.end(), false);
    for (size_t j = visits.size(); j-- > 0;) {
        visits[j].owner_last = !seen[(size_t) visits[j].owner];
        seen[(size_t) visits[j].owner] = true;
    }
    return visits;
}

#if !defined(STRATA_LOOP_ADAPTER_CPU_ONLY)
void loop_workspace_entry(const float* anchor, const float* m_prev, float* R_out, int pass_idx, int n_tok,
                          void* stream) {
    const LoopAdapter& la = g_pub;
    if (!la.loaded() || n_tok <= 0) return;
    LoopAdapterStore& st = current_store();
    if (!st.ready || (size_t) la.num_passes >= st.plans.size()) return;
    const auto& plan = st.plans[(size_t) la.num_passes];
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const int hc_dim = (int) la.hc_dim;
    const int n_embd = (int) la.n_embd;
    const int hc = (int) la.hc;
    const int rank = la.entry_rank;
    if (rank <= 0 || rank > kMaxRank) return;
    const bool use_blas = (n_tok >= kCublasMinTok && st.blas != nullptr);
    const float one = 1.0f, zero = 0.0f;
    if (use_blas) cublasSetStream(st.blas, cs);

    for (int t0 = 0; t0 < n_tok; t0 += kChunkTok) {
        const int nt = std::min(kChunkTok, n_tok - t0);
        const float* a_ptr = anchor + (size_t) t0 * (size_t) hc_dim;
        const float* s_ptr = m_prev + (size_t) t0 * (size_t) hc_dim;
        float* o_ptr = R_out + (size_t) t0 * (size_t) hc_dim;

        grouped_rmsnorm_kernel<<<dim3((unsigned) hc, (unsigned) nt), 256, 0, cs>>>(
            s_ptr, st.we.norm_s_w, st.d_ws_ns, nullptr, n_embd, hc, kRmsEps);
        grouped_rmsnorm_kernel<<<dim3((unsigned) hc, (unsigned) nt), 256, 0, cs>>>(
            a_ptr, st.we.norm_a_w, st.d_ws_na, st.d_ws_rms, n_embd, hc, kRmsEps);
        if (use_blas) {
            // entry_a is [rank, 2*hc_dim] row-major; split into A_left and A_right with lda = 2*hc_dim
            cublasSgemm(st.blas, CUBLAS_OP_T, CUBLAS_OP_N, rank, nt, hc_dim, &one, st.we.entry_a, 2 * hc_dim,
                        st.d_ws_ns, hc_dim, &zero, st.d_lora_tmp, rank);
            cublasSgemm(st.blas, CUBLAS_OP_T, CUBLAS_OP_N, rank, nt, hc_dim, &one, st.we.entry_a + hc_dim, 2 * hc_dim,
                        st.d_ws_na, hc_dim, &one, st.d_lora_tmp, rank);
            // Reuse st.d_ws_na as delta [nt, hc_dim] = tmp @ entry_b^T
            cublasSgemm(st.blas, CUBLAS_OP_T, CUBLAS_OP_N, hc_dim, nt, rank, &one, st.we.entry_b, rank, st.d_lora_tmp,
                        rank, &zero, st.d_ws_na, hc_dim);
            if (la.delta_rms_match) {
                workspace_combine_delta_rms_match_kernel<<<dim3((unsigned) hc, (unsigned) nt), 256, 0, cs>>>(
                    a_ptr, st.d_ws_ns, st.d_ws_rms, st.d_ws_na, plan.we_gs_eff[(size_t) pass_idx],
                    plan.we_gm_eff[(size_t) pass_idx], o_ptr, n_embd, hc, hc_dim);
            } else {
                workspace_combine_delta_kernel<<<dim3((unsigned) ((hc_dim + 255) / 256), (unsigned) nt), 256, 0, cs>>>(
                    a_ptr, st.d_ws_ns, st.d_ws_rms, st.d_ws_na, plan.we_gs_eff[(size_t) pass_idx],
                    plan.we_gm_eff[(size_t) pass_idx], o_ptr, n_embd, hc, hc_dim);
            }
        } else {
            workspace_proj_a_kernel<<<dim3((unsigned) rank, (unsigned) nt), 256, 0, cs>>>(
                st.d_ws_ns, st.d_ws_na, st.we.entry_a, st.d_lora_tmp, hc_dim, rank);
            if (la.delta_rms_match) {
                workspace_combine_rms_match_kernel<<<dim3((unsigned) hc, (unsigned) nt), 256, 0, cs>>>(
                    a_ptr, st.d_ws_ns, st.d_ws_rms, st.d_lora_tmp, st.we.entry_b, st.d_ws_na,
                    plan.we_gs_eff[(size_t) pass_idx], plan.we_gm_eff[(size_t) pass_idx], o_ptr, n_embd, hc, hc_dim,
                    rank);
            } else {
                workspace_combine_kernel<<<dim3((unsigned) ((hc_dim + 255) / 256), (unsigned) nt), 256, 0, cs>>>(
                    a_ptr, st.d_ws_ns, st.d_ws_rms, st.d_lora_tmp, st.we.entry_b, plan.we_gs_eff[(size_t) pass_idx],
                    plan.we_gm_eff[(size_t) pass_idx], o_ptr, n_embd, hc, hc_dim, rank);
            }
        }
    }
}

void loop_cross_pass_mixer(const float* x, const float* m_prev, float* R_out, int pass_idx, int core_step, int n_tok,
                           void* stream) {
    const LoopAdapter& la = g_pub;
    if (!la.loaded() || n_tok <= 0) return;
    LoopAdapterStore& st = current_store();
    if (!st.ready || (size_t) la.num_passes >= st.plans.size()) return;
    const auto& plan = st.plans[(size_t) la.num_passes];
    const size_t mi = (size_t) pass_idx * (size_t) la.core_len() + (size_t) core_step;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const auto& mx = st.mixers[(size_t) core_step];
    if (!mx.present || plan.mix_g_eff[mi] == nullptr || plan.mix_dk_eff[mi] == nullptr) return;
    const int hc_dim = (int) la.hc_dim;
    const int n_embd = (int) la.n_embd;
    const int hc = (int) la.hc;
    const int rank = mx.rank;
    if (rank <= 0 || rank > kMaxRank) return;
    const bool use_blas = (n_tok >= kCublasMinTok && st.blas != nullptr);
    const float one = 1.0f, zero = 0.0f;
    if (use_blas) cublasSetStream(st.blas, cs);

    for (int t0 = 0; t0 < n_tok; t0 += kChunkTok) {
        const int nt = std::min(kChunkTok, n_tok - t0);
        const float* x_ptr = x + (size_t) t0 * (size_t) hc_dim;
        const float* mp_ptr = m_prev + (size_t) t0 * (size_t) hc_dim;
        float* o_ptr = R_out + (size_t) t0 * (size_t) hc_dim;

        grouped_rmsnorm_kernel<<<dim3((unsigned) hc, (unsigned) nt), 256, 0, cs>>>(
            mp_ptr, mx.norm_w, st.d_ws_ns, nullptr, n_embd, hc, kRmsEps);
        if (use_blas) {
            cublasSgemm(st.blas, CUBLAS_OP_T, CUBLAS_OP_N, rank, nt, hc_dim, &one, mx.mix_a, hc_dim, st.d_ws_ns,
                        hc_dim, &zero, st.d_lora_tmp, rank);
            cublasSgemm(st.blas, CUBLAS_OP_T, CUBLAS_OP_N, hc_dim, nt, rank, &one, mx.mix_b, rank, st.d_lora_tmp, rank,
                        &zero, st.d_ws_na, hc_dim);
            if (la.delta_rms_match) {
                mixer_combine_delta_rms_match_kernel<<<dim3((unsigned) hc, (unsigned) nt), 256, 0, cs>>>(
                    x_ptr, st.d_ws_na, plan.mix_g_eff[mi], plan.mix_dk_eff[mi], o_ptr, n_embd, hc_dim);
            } else {
                mixer_combine_delta_kernel<<<dim3((unsigned) ((hc_dim + 255) / 256), (unsigned) nt), 256, 0, cs>>>(
                    x_ptr, st.d_ws_na, plan.mix_g_eff[mi], plan.mix_dk_eff[mi], o_ptr, hc_dim);
            }
        } else {
            lora_proj_a_f32_kernel<<<dim3((unsigned) rank, (unsigned) nt), 256, 0, cs>>>(
                st.d_ws_ns, hc_dim, mx.mix_a, st.d_lora_tmp, hc_dim, rank);
            if (la.delta_rms_match) {
                mixer_combine_rms_match_kernel<<<dim3((unsigned) hc, (unsigned) nt), 256, 0, cs>>>(
                    x_ptr, st.d_lora_tmp, mx.mix_b, st.d_ws_na, plan.mix_g_eff[mi], plan.mix_dk_eff[mi], o_ptr,
                    n_embd, hc_dim, rank);
            } else {
                mixer_combine_kernel<<<dim3((unsigned) ((hc_dim + 255) / 256), (unsigned) nt), 256, 0, cs>>>(
                    x_ptr, st.d_lora_tmp, mx.mix_b, plan.mix_g_eff[mi], plan.mix_dk_eff[mi], o_ptr,
                    hc_dim, rank);
            }
        }
    }
}

void loop_lora_add(const float* x, int x_ld, float* y, int y_ld, int pass, int64_t layer, LoopTarget target,
                   int n_tok, void* stream) {
    const LoopLoraPair* lp = g_pub.lora(pass, layer, target);
    if (!lp || n_tok <= 0) return;
    LoopAdapterStore& st = current_store();
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const LoopLoraDispatch disp = select_loop_lora_dispatch(
        target, n_tok, kCublasMinTok, st.blas != nullptr, st.sh_blas != nullptr, /*need_f16_stage=*/false, false,
        false, lp->in_dim, st.max_f16_in_dim, st.max_sh_f16_in_dim);
    float* tmp = disp.use_sh_lora_tmp ? st.d_sh_lora_tmp : st.d_lora_tmp;
    cublasHandle_t blas = disp.use_sh_blas ? st.sh_blas : st.blas;
    const bool use_blas = disp.use_blas;
    const float one = 1.0f, zero = 0.0f;
    if (use_blas) cublasSetStream(blas, cs);

    for (int t0 = 0; t0 < n_tok; t0 += kChunkTok) {
        const int nt = std::min(kChunkTok, n_tok - t0);
        const float* xp = x + (size_t) t0 * (size_t) x_ld;
        float* yp = y + (size_t) t0 * (size_t) y_ld;
        if (use_blas) {
            cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, lp->rank, nt, lp->in_dim, &one, lp->a, lp->in_dim, xp, x_ld,
                        &zero, tmp, lp->rank);
            cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, lp->out_dim, nt, lp->rank, &one, lp->b_eff, lp->rank, tmp,
                        lp->rank, &one, yp, y_ld);
        } else {
            lora_proj_a_f32_kernel<<<dim3((unsigned) lp->rank, (unsigned) nt), 256, 0, cs>>>(xp, x_ld, lp->a, tmp,
                                                                                             lp->in_dim, lp->rank);
            lora_proj_b_add_kernel<<<dim3((unsigned) ((lp->out_dim + 255) / 256), (unsigned) nt), 256, 0, cs>>>(
                tmp, lp->b_eff, yp, y_ld, lp->out_dim, lp->rank);
        }
    }
}

void loop_lora_add_f16(const uint16_t* x_f16, int x_ld, float* y, int y_ld, int pass, int64_t layer,
                       LoopTarget target, int n_tok, void* stream) {
    const LoopLoraPair* lp = g_pub.lora(pass, layer, target);
    if (!lp || n_tok <= 0) return;
    LoopAdapterStore& st = current_store();
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const LoopLoraDispatch disp = select_loop_lora_dispatch(
        target, n_tok, kCublasMinTok, st.blas != nullptr, st.sh_blas != nullptr, /*need_f16_stage=*/true,
        st.d_f16_tmp != nullptr, st.d_sh_f16_tmp != nullptr, lp->in_dim, st.max_f16_in_dim, st.max_sh_f16_in_dim);
    float* tmp = disp.use_sh_lora_tmp ? st.d_sh_lora_tmp : st.d_lora_tmp;
    float* f16_tmp = disp.use_sh_f16_tmp ? st.d_sh_f16_tmp : st.d_f16_tmp;
    cublasHandle_t blas = disp.use_sh_blas ? st.sh_blas : st.blas;
    const bool use_blas = disp.use_blas;
    const float one = 1.0f, zero = 0.0f;
    if (use_blas) cublasSetStream(blas, cs);

    for (int t0 = 0; t0 < n_tok; t0 += kChunkTok) {
        const int nt = std::min(kChunkTok, n_tok - t0);
        const uint16_t* xp = x_f16 + (size_t) t0 * (size_t) x_ld;
        float* yp = y + (size_t) t0 * (size_t) y_ld;
        if (use_blas) {
            const size_t total = (size_t) nt * (size_t) lp->in_dim;
            f16_to_f32_rows_kernel<<<(unsigned) ((total + 255) / 256), 256, 0, cs>>>(xp, x_ld, f16_tmp, lp->in_dim, nt);
            cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, lp->rank, nt, lp->in_dim, &one, lp->a, lp->in_dim, f16_tmp,
                        lp->in_dim, &zero, tmp, lp->rank);
            cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, lp->out_dim, nt, lp->rank, &one, lp->b_eff, lp->rank, tmp,
                        lp->rank, &one, yp, y_ld);
        } else {
            lora_proj_a_f16_kernel<<<dim3((unsigned) lp->rank, (unsigned) nt), 256, 0, cs>>>(xp, x_ld, lp->a, tmp,
                                                                                             lp->in_dim, lp->rank);
            lora_proj_b_add_kernel<<<dim3((unsigned) ((lp->out_dim + 255) / 256), (unsigned) nt), 256, 0, cs>>>(
                tmp, lp->b_eff, yp, y_ld, lp->out_dim, lp->rank);
        }
    }
}

void loop_gdn_ab_epilogue(const float* alpha, const float* beta, const float* dt, const float* ssm_a,
                          float* gate_out, float* beta_out, int hv, int n_tok, void* stream) {
    if (n_tok <= 0 || hv <= 0) return;
    const int n = n_tok * hv;
    gdn_ab_epilogue_kernel<<<(unsigned) ((n + 127) / 128), 128, 0, static_cast<cudaStream_t>(stream)>>>(
        alpha, beta, dt, ssm_a, gate_out, beta_out, hv, n_tok);
}

void loop_cd_hidden(const float* m_cur, const float* m_ref, float* R_out, float omega, int n_tok, void* stream) {
    const LoopAdapter& la = g_pub;
    if (!la.loaded() || omega == 0.0f || n_tok <= 0) return;
    loop_cd_hidden_kernel<<<dim3((unsigned) la.hc, (unsigned) n_tok), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        m_cur, m_ref, R_out, omega, (int) la.n_embd, (int) la.hc);
}

#endif  // !STRATA_LOOP_ADAPTER_CPU_ONLY

}  // namespace strata::kernels
