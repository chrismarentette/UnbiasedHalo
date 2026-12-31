// src/prefill/exl3_qfn_model_attach.cpp - see include/strata/prefill/exl3_qfn_model_attach.hpp.
#include "strata/prefill/exl3_qfn_model_attach.hpp"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <set>
#include <system_error>

namespace strata::prefill::exl3 {
namespace {

using strata::exl3load::Exl3Pack;

// ---- minimal strict JSON object parser (config.json surface only) -----------------------------------------------
struct JVal {
    enum class T { Null, Bool, Num, Str, Arr, Obj };
    T t = T::Null;
    bool b = false;
    double d = 0.0;
    bool is_int = false;
    int64_t i = 0;
    std::string s;
    std::vector<JVal> arr;
    std::map<std::string, JVal> obj;
};

class JParser {
public:
    explicit JParser(const std::string& s) : s_(s) {}
    bool parse(JVal& out, std::string& err) {
        skip();
        if (!value(out, 0)) { err = err_.empty() ? "invalid JSON" : err_; return false; }
        skip();
        if (pos_ != s_.size()) { err = at("trailing characters after JSON value"); return false; }
        return true;
    }
private:
    const std::string& s_;
    size_t pos_ = 0;
    std::string err_;
    std::string at(const std::string& m) const { return "JSON byte " + std::to_string(pos_) + ": " + m; }
    bool fail(const std::string& m) { if (err_.empty()) err_ = at(m); return false; }
    void skip() { while (pos_ < s_.size() && (s_[pos_] == ' ' || s_[pos_] == '\t' || s_[pos_] == '\n' || s_[pos_] == '\r')) ++pos_; }
    bool lit(const char* l) {
        const size_t n = std::strlen(l);
        if (s_.compare(pos_, n, l) != 0) return fail("bad literal");
        pos_ += n; return true;
    }
    bool str(std::string& out) {
        if (pos_ >= s_.size() || s_[pos_] != '"') return fail("expected string");
        ++pos_; out.clear();
        while (pos_ < s_.size()) {
            const unsigned char c = (unsigned char) s_[pos_++];
            if (c == '"') return true;
            if (c < 0x20u) return fail("control char in string");
            if (c != '\\') { out.push_back((char) c); continue; }
            if (pos_ >= s_.size()) return fail("short escape");
            const char e = s_[pos_++];
            switch (e) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    if (pos_ + 4 > s_.size()) return fail("short \\u escape");
                    unsigned cp = 0;
                    for (int k = 0; k < 4; ++k) {
                        const char h = s_[pos_++];
                        cp <<= 4;
                        if (h >= '0' && h <= '9') cp |= (unsigned) (h - '0');
                        else if (h >= 'a' && h <= 'f') cp |= (unsigned) (h - 'a' + 10);
                        else if (h >= 'A' && h <= 'F') cp |= (unsigned) (h - 'A' + 10);
                        else return fail("bad \\u hex");
                    }
                    if (cp <= 0x7Fu) out.push_back((char) cp);
                    else if (cp <= 0x7FFu) { out.push_back((char) (0xC0u | (cp >> 6))); out.push_back((char) (0x80u | (cp & 0x3Fu))); }
                    else if (cp <= 0xFFFFu) { out.push_back((char) (0xE0u | (cp >> 12))); out.push_back((char) (0x80u | ((cp >> 6) & 0x3Fu))); out.push_back((char) (0x80u | (cp & 0x3Fu))); }
                    else { out.push_back((char) (0xF0u | (cp >> 18))); out.push_back((char) (0x80u | ((cp >> 12) & 0x3Fu))); out.push_back((char) (0x80u | ((cp >> 6) & 0x3Fu))); out.push_back((char) (0x80u | (cp & 0x3Fu))); }
                    break;
                }
                default: return fail("unknown escape");
            }
        }
        return fail("unterminated string");
    }
    bool num(JVal& out) {
        const size_t start = pos_;
        if (pos_ < s_.size() && s_[pos_] == '-') ++pos_;
        if (pos_ >= s_.size()) return fail("short number");
        if (s_[pos_] == '0') ++pos_;
        else if (s_[pos_] >= '1' && s_[pos_] <= '9') { while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_; }
        else return fail("bad number");
        bool is_int = true;
        if (pos_ < s_.size() && s_[pos_] == '.') { is_int = false; ++pos_; if (pos_ >= s_.size() || s_[pos_] < '0' || s_[pos_] > '9') return fail("bad fraction"); while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_; }
        if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
            is_int = false; ++pos_;
            if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
            if (pos_ >= s_.size() || s_[pos_] < '0' || s_[pos_] > '9') return fail("bad exponent");
            while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
        }
        const std::string tok = s_.substr(start, pos_ - start);
        errno = 0;
        if (is_int) {
            char* end = nullptr;
            const long long v = std::strtoll(tok.c_str(), &end, 10);
            if (errno != 0 || end == nullptr || *end != '\0') return fail("integer out of range");
            out.is_int = true; out.i = (int64_t) v; out.d = (double) v;
        } else {
            char* end = nullptr;
            const double v = std::strtod(tok.c_str(), &end);
            if (errno != 0 || end == nullptr || *end != '\0' || !std::isfinite(v)) return fail("float out of range");
            out.is_int = false; out.d = v;
        }
        out.t = JVal::T::Num;
        return true;
    }
    bool arr(JVal& out, int depth) {
        if (depth > 32) return fail("JSON depth limit");
        out.t = JVal::T::Arr; out.arr.clear(); ++pos_; skip();
        if (pos_ < s_.size() && s_[pos_] == ']') { ++pos_; return true; }
        for (;;) {
            JVal v; if (!value(v, depth + 1)) return false;
            out.arr.push_back(std::move(v)); skip();
            if (pos_ >= s_.size()) return fail("unterminated array");
            if (s_[pos_] == ',') { ++pos_; skip(); continue; }
            if (s_[pos_] == ']') { ++pos_; return true; }
            return fail("expected , or ]");
        }
    }
    bool obj(JVal& out, int depth) {
        if (depth > 32) return fail("JSON depth limit");
        out.t = JVal::T::Obj; out.obj.clear(); ++pos_; skip();
        if (pos_ < s_.size() && s_[pos_] == '}') { ++pos_; return true; }
        for (;;) {
            std::string k;
            if (!str(k)) return false;
            if (out.obj.find(k) != out.obj.end()) return fail("duplicate object key");
            skip();
            if (pos_ >= s_.size() || s_[pos_] != ':') return fail("expected :");
            ++pos_; skip();
            JVal v; if (!value(v, depth + 1)) return false;
            out.obj.emplace(std::move(k), std::move(v)); skip();
            if (pos_ >= s_.size()) return fail("unterminated object");
            if (s_[pos_] == ',') { ++pos_; skip(); continue; }
            if (s_[pos_] == '}') { ++pos_; return true; }
            return fail("expected , or }");
        }
    }
    bool value(JVal& out, int depth) {
        skip();
        if (pos_ >= s_.size()) return fail("unexpected end");
        const char c = s_[pos_];
        if (c == '{') return obj(out, depth);
        if (c == '[') return arr(out, depth);
        if (c == '"') { out.t = JVal::T::Str; return str(out.s); }
        if (c == 't') { if (!lit("true")) return false; out.t = JVal::T::Bool; out.b = true; return true; }
        if (c == 'f') { if (!lit("false")) return false; out.t = JVal::T::Bool; out.b = false; return true; }
        if (c == 'n') { if (!lit("null")) return false; out.t = JVal::T::Null; return true; }
        if (c == '-' || (c >= '0' && c <= '9')) return num(out);
        return fail("unexpected character");
    }
};

const JVal* pick_val(const JVal& root, const JVal* tc, const char* key) {
    if (tc) {
        const auto it = tc->obj.find(key);
        if (it != tc->obj.end()) return &it->second;
    }
    const auto it = root.obj.find(key);
    if (it != root.obj.end()) return &it->second;
    return nullptr;
}

bool qfn_pos_int(const JVal& root, const JVal* tc, const char* key, bool required, int64_t& out, bool& present,
                 std::string& err) {
    present = false;
    const JVal* v = pick_val(root, tc, key);
    if (!v) {
        if (required) { err = std::string("QFN config: missing required key '") + key + "'"; return false; }
        return true;
    }
    present = true;
    if (v->t != JVal::T::Num || !v->is_int) {
        err = std::string("QFN config: key '") + key + "' must be an integer";
        return false;
    }
    if (v->i <= 0) {
        err = std::string("QFN config: key '") + key + "' must be positive";
        return false;
    }
    out = v->i;
    return true;
}

bool qfn_first_pos_int(const JVal& root, const JVal* tc, const char* const* keys, size_t nkeys, const char* what,
                       int64_t& out, std::string& err) {
    for (size_t i = 0; i < nkeys; ++i) {
        const JVal* v = pick_val(root, tc, keys[i]);
        if (!v) continue;
        if (v->t != JVal::T::Num || !v->is_int) {
            err = std::string("QFN config: '") + keys[i] + "' must be an integer";
            return false;
        }
        if (v->i <= 0) {
            err = std::string("QFN config: '") + keys[i] + "' must be positive";
            return false;
        }
        out = v->i;
        return true;
    }
    err = std::string("QFN config: missing required key (one of ") + what + ")";
    return false;
}

bool read_pack_range(const std::string& path, uint64_t off, uint64_t bytes, std::vector<uint8_t>& out,
                     std::string& err) {
    out.clear();
    if (bytes > (uint64_t) std::numeric_limits<size_t>::max()) {
        err = "exl3 qfn attach: blob range too large";
        return false;
    }
    std::ifstream f(path, std::ios::binary);
    if (!f) { err = "exl3 qfn attach: cannot open pack file " + path; return false; }
    f.seekg(0, std::ios::end);
    const std::streamoff end = f.tellg();
    if (end < 0 || off > (uint64_t) end || bytes > (uint64_t) end - off) {
        err = "exl3 qfn attach: blob range past end of pack file";
        return false;
    }
    out.resize((size_t) bytes);
    if (bytes == 0) return true;
    f.seekg((std::streamoff) off, std::ios::beg);
    f.read(reinterpret_cast<char*>(out.data()), (std::streamsize) bytes);
    if (!f || (uint64_t) f.gcount() != bytes) { out.clear(); err = "exl3 qfn attach: short pack read"; return false; }
    return true;
}

[[maybe_unused]] bool is_allowed_qfn_layer_type(const std::string& s) {
    return s == "linear_attention" || s == "full_attention";
}

bool attach_layer_is_expert(void* raw, int64_t layer) {
    auto* a = static_cast<QfnModelAttach*>(raw);
    if (!a || !a->has_expert) return false;
    for (const auto& b : a->expert_bindings) if (b.layer == layer) return true;
    return false;
}

bool attach_expert_resolve(void* raw, int64_t layer, int64_t expert, const uint8_t** blob, uint64_t* bytes) {
    auto* a = static_cast<QfnModelAttach*>(raw);
    if (!a || !a->has_expert) return false;
    const Exl3PromptHooks hooks = make_host_prompt_hooks(&a->expert_cpu_ctx);
    return hooks.resolve_expert && hooks.resolve_expert(&a->expert_cpu_ctx, layer, expert, blob, bytes);
}

bool attach_expert_dequant(void* raw, const uint8_t* blob, const ExpertDequantLayout& lay, uint16_t* gu16,
                           uint16_t* down16, void* stream) {
    auto* a = static_cast<QfnModelAttach*>(raw);
    if (!a || !a->has_expert) return false;
    const Exl3PromptHooks hooks = make_host_prompt_hooks(&a->expert_cpu_ctx);
    return hooks.dequant_expert_f16 &&
           hooks.dequant_expert_f16(&a->expert_cpu_ctx, blob, lay, gu16, down16, stream);
}

}  // namespace

bool parse_qfn_model_config(const std::string& config_json, QfnModelConfig& out, std::string& err) {
    out = QfnModelConfig{};
    err.clear();
    if (config_json.empty()) { err = "QFN config: empty config JSON"; return false; }
    JVal root;
    JParser p(config_json);
    if (!p.parse(root, err)) { err = "QFN config: " + err; return false; }
    if (root.t != JVal::T::Obj) { err = "QFN config: root must be a JSON object"; return false; }
    const auto mtit = root.obj.find("model_type");
    if (mtit == root.obj.end() || mtit->second.t != JVal::T::Str) {
        err = "QFN config: missing/invalid model_type";
        return false;
    }
    out.model_type = mtit->second.s;
#if !defined(STRATA_NEGCTL_EXL3_QFN_ATTACH_ALLOW_NON_QFN)
    if (out.model_type != "qwen4exp") {
        err = "QFN config: model_type is '" + out.model_type + "', expected 'qwen4exp'";
        return false;
    }
#endif
    const JVal* tc = nullptr;
    const auto tcit = root.obj.find("text_config");
    if (tcit != root.obj.end()) {
        if (tcit->second.t != JVal::T::Obj) {
            err = "QFN config: 'text_config' must be an object";
            return false;
        }
        tc = &tcit->second;
        out.nested_text_config = true;
    }
    if (const JVal* arch = pick_val(root, tc, "architectures")) {
        if (arch->t != JVal::T::Arr || arch->arr.empty()) {
            err = "QFN config: 'architectures' must be a non-empty array";
            return false;
        }
        bool known = false;
        for (const auto& a : arch->arr) {
            if (a.t != JVal::T::Str || a.s.empty()) {
                err = "QFN config: 'architectures' entries must be non-empty strings";
                return false;
            }
            if (a.s == "Qwen4ExpForCausalLM" || a.s == "Qwen4ExpForConditionalGeneration") known = true;
        }
        if (!known) {
            err = "QFN config: 'architectures' must name Qwen4ExpForCausalLM or Qwen4ExpForConditionalGeneration";
            return false;
        }
    }
    bool present = false;
    const std::pair<const char*, int64_t*> req_ints[] = {
        {"hidden_size", &out.hidden_size},
        {"num_hidden_layers", &out.num_hidden_layers},
        {"num_attention_heads", &out.num_attention_heads},
        {"vocab_size", &out.vocab_size},
    };
    for (const auto& kv : req_ints) {
        if (!qfn_pos_int(root, tc, kv.first, true, *kv.second, present, err)) return false;
    }
    int64_t nkv = 0, hd = 0;
    bool nkv_present = false, hd_present = false;
    if (!qfn_pos_int(root, tc, "num_key_value_heads", false, nkv, nkv_present, err)) return false;
    if (!qfn_pos_int(root, tc, "head_dim", false, hd, hd_present, err)) return false;
    out.num_key_value_heads = nkv_present ? nkv : out.num_attention_heads;
    if (hd_present) {
        out.head_dim = hd;
    } else {
        if (out.hidden_size % out.num_attention_heads != 0) {
            err = "QFN config: hidden_size not divisible by num_attention_heads and no head_dim";
            return false;
        }
        out.head_dim = out.hidden_size / out.num_attention_heads;
    }
    if (out.num_key_value_heads <= 0 || out.head_dim <= 0) {
        err = "QFN config: num_key_value_heads/head_dim must be positive";
        return false;
    }
    {
        const char* const ff_keys[] = {"moe_intermediate_size", "expert_intermediate_size", "intermediate_size"};
        if (!qfn_first_pos_int(root, tc, ff_keys, 3, "moe_intermediate_size/expert_intermediate_size/intermediate_size",
                               out.intermediate_size, err))
            return false;
        const char* const ne_keys[] = {"num_experts", "num_local_experts", "n_routed_experts", "expert_count"};
        if (!qfn_first_pos_int(root, tc, ne_keys, 4, "num_experts/num_local_experts/n_routed_experts/expert_count",
                               out.num_experts, err))
            return false;
    }
    {
        const JVal* eps = pick_val(root, tc, "rms_norm_eps");
        if (!eps) eps = pick_val(root, tc, "norm_eps");
        if (!eps || eps->t != JVal::T::Num) {
            err = "QFN config: missing/invalid rms_norm_eps (or norm_eps)";
            return false;
        }
        out.norm_eps = eps->d;
        if (!(out.norm_eps > 0.0) || !std::isfinite(out.norm_eps)) {
            err = "QFN config: rms_norm_eps must be positive finite";
            return false;
        }
    }
    if (const JVal* tie = pick_val(root, tc, "tie_word_embeddings")) {
        if (tie->t != JVal::T::Bool) { err = "QFN config: 'tie_word_embeddings' must be a boolean"; return false; }
        out.tie_word_embeddings = tie->b;
    }
    // Optional QFN hparams: validated as positive integers when present.
    static const char* const kOptionalGeomKeys[] = {
        "hc_count", "hc_lowrank", "indexer_n_heads", "indexer_head_dim",
        "linear_key_head_dim", "linear_value_head_dim", "linear_num_key_heads",
        "linear_num_value_heads", "linear_conv_kernel_dim", "ple_conv_kernel_size",
        "embedding_length_per_layer_input", "ngram_size", "heads_per_ngram",
    };
    for (const char* k : kOptionalGeomKeys) {
        int64_t dummy = 0;
        if (!qfn_pos_int(root, tc, k, false, dummy, present, err)) return false;
    }
    const JVal* lt = pick_val(root, tc, "layer_types");
#if !defined(STRATA_NEGCTL_EXL3_QFN_ATTACH_SKIP_LAYER_TYPES)
    if (!lt || lt->t != JVal::T::Arr) {
        err = "QFN config: missing/invalid layer_types array";
        return false;
    }
    if ((int64_t) lt->arr.size() != out.num_hidden_layers) {
        err = "QFN config: layer_types length " + std::to_string(lt->arr.size()) +
              " != num_hidden_layers " + std::to_string(out.num_hidden_layers);
        return false;
    }
    out.layer_types.clear();
    for (const auto& v : lt->arr) {
        if (v.t != JVal::T::Str || !is_allowed_qfn_layer_type(v.s)) {
            err = "QFN config: invalid layer_types entry";
            return false;
        }
        out.layer_types.push_back(v.s);
    }
#else
    (void) lt;
#endif
    if (out.hidden_size > std::numeric_limits<int64_t>::max() / out.num_attention_heads ||
        out.num_attention_heads > std::numeric_limits<int64_t>::max() / out.head_dim) {
        err = "QFN config: geometry overflow";
        return false;
    }
    const int64_t q_dim = out.num_attention_heads * out.head_dim;
    if (out.num_key_value_heads > std::numeric_limits<int64_t>::max() / out.head_dim) {
        err = "QFN config: geometry overflow";
        return false;
    }
    const int64_t kv_dim = out.num_key_value_heads * out.head_dim;
    if ((out.hidden_size % 128) != 0 || (q_dim % 128) != 0 || (kv_dim % 128) != 0 ||
        (out.intermediate_size % 128) != 0) {
        err = "QFN config: dense projection axes must be multiples of 128 (H=" +
              std::to_string(out.hidden_size) + ", q=" + std::to_string(q_dim) + ", kv=" +
              std::to_string(kv_dim) + ", ff=" + std::to_string(out.intermediate_size) + ")";
        return false;
    }
    out.dense_geometry = DenseProjectionGeometry{out.hidden_size, q_dim, kv_dim, out.intermediate_size};
    return true;
}

bool exl3_qfn_stage_dense_subset(QfnModelAttach* attach, uint32_t max_matrices, uint64_t max_bytes,
                                 std::string& err) {
    err.clear();
    if (!attach) { err = "exl3 qfn attach: null attach for staging"; return false; }
    attach->dense_loader.staged.clear();
    attach->scheduled_matrices = 0;
    attach->scheduled_bytes = 0;
    if (max_matrices == 0 || max_bytes == 0) return true;
    uint64_t total = 0;
    uint32_t n = 0;
    bool cap_stop = false;
    std::vector<uint8_t> blob;
    for (const auto& b : attach->dense_loader.layers) {
        for (size_t r = 0; r < kDenseProjectionRoles; ++r) {
            const DenseProjectionRole role = (DenseProjectionRole) r;
            if (!b.present[r]) continue;
            const DenseDequantLayout& lay = b.layouts[r];
#if defined(STRATA_NEGCTL_EXL3_QFN_ATTACH_IGNORE_SCHEDULED_CAP)
            // Planted negative control: ignore the bounded scheduled-blob cap and stage everything.
            (void) max_matrices;
            (void) max_bytes;
#else
            if (n >= max_matrices || lay.blob_bytes > max_bytes - total) {
                cap_stop = true;   // deterministic cap stop: do not skip a large role for a later smaller one
                break;
            }
#endif
            if (!read_pack_range(attach->pack.pack_path, lay.blob_offset, lay.blob_bytes, blob, err)) return false;
            if (!exl3_dense_loader_stage_blob(&attach->dense_loader, b.layer, role, blob.data(), blob.size(), err))
                return false;
            total += lay.blob_bytes;
            ++n;
        }
        if (cap_stop) break;
    }
    attach->scheduled_matrices = n;
    attach->scheduled_bytes = total;
    return true;
}

bool load_qfn_model_attach(const std::string& pack_path, QfnModelAttach& out, std::string& err,
                           const QfnAttachOptions& options) {
    err.clear();
    out.pack = Exl3Pack{};
    out.config = QfnModelConfig{};
    out.layer_geometry.clear();
    out.dense_loader = Exl3DenseLoaderHost{};
    out.expert_bindings.clear();
    out.expert_cpu_ctx = HostPackPromptCtx{};
    out.has_dense = false;
    out.has_expert = false;
    out.scheduled_matrices = 0;
    out.scheduled_bytes = 0;
    out.dense_binding_layers = 0;
    out.dense_role_count = 0;
    out.expert_layer_count = 0;
    out.mixed_family_layers = 0;
    out.non_uniform_expert_layers = 0;
    out.expert_uniform_layout = true;
    out.expert_profile_limitation.clear();
    if (pack_path.empty()) { err = "exl3 qfn attach: empty pack path"; return false; }
    if (!strata::exl3load::load_exl3_pack(pack_path, out.pack, err)) {
        err = "exl3 qfn attach: " + err;
        return false;
    }
    if (out.pack.schema != strata::exl3load::Exl3PackSchema::CanonicalSingleFileV1) {
        err = "exl3 qfn attach: canonical single-file pack required";
        return false;
    }
    if (out.pack.config_json.empty()) { err = "exl3 qfn attach: pack has no embedded model config"; return false; }
    if (out.pack.tokenizer_json.empty()) { err = "exl3 qfn attach: pack has no embedded tokenizer"; return false; }
    if (!parse_qfn_model_config(out.pack.config_json, out.config, err)) return false;
    out.layer_geometry.reserve((size_t) out.config.num_hidden_layers);
    for (int64_t l = 0; l < out.config.num_hidden_layers; ++l) {
        out.layer_geometry.emplace_back(l, out.config.dense_geometry);
    }
    if (!build_exl3_dense_loader_host(out.pack, out.layer_geometry, out.dense_loader, err)) {
        err = "exl3 qfn attach: " + err;
        return false;
    }
    out.has_dense = !out.dense_loader.layers.empty();
    out.dense_binding_layers = out.dense_loader.layers.size();
    out.dense_role_count = 0;
    for (const auto& b : out.dense_loader.layers) {
        for (size_t r = 0; r < kDenseProjectionRoles; ++r) if (b.present[r]) ++out.dense_role_count;
    }
    if (!out.has_dense) { err = "exl3 qfn attach: no EXL3 dense projection layers"; return false; }
#if defined(STRATA_NEGCTL_EXL3_QFN_ATTACH_SKIP_SCHEDULED)
    (void) options;
    out.scheduled_matrices = 0;
    out.scheduled_bytes = 0;
#else
    if (options.stage_scheduled_blobs &&
        !exl3_qfn_stage_dense_subset(&out, options.max_scheduled_matrices, options.max_scheduled_bytes, err))
        return false;
#endif
    // ---- canonical expert_layouts family (QFN packs carry routed experts on every layer) ----
    const size_t want_expert_layers = (size_t) out.config.num_hidden_layers;
    const bool expert_required =
#if defined(STRATA_NEGCTL_EXL3_QFN_ATTACH_SKIP_EXPERT_LAYOUT_REQUIRE)
        false;
#else
        options.require_canonical_expert_layouts;
#endif
    if (expert_required && out.pack.expert_layouts.empty()) {
        err = "exl3 qfn attach: QFN pack has no canonical expert_layouts (routed-expert family required)";
        return false;
    }
#if defined(STRATA_NEGCTL_EXL3_QFN_ATTACH_SKIP_EXPERT_HOST)
    out.has_expert = false;
    out.expert_bindings.clear();
    (void) want_expert_layers;
#else
    if (!out.pack.expert_layouts.empty()) {
        if (!build_exl3_prefill_bindings(out.pack, out.expert_bindings, err)) {
            err = "exl3 qfn attach: " + err;
            return false;
        }
        // Validate every configured layer's expert family against the config (partial/missing/extra fail closed).
        std::map<int64_t, const Exl3PrefillLayerBinding*> by_layer;
        for (const auto& b : out.expert_bindings) {
            if (b.layer < 0 || b.layer >= out.config.num_hidden_layers) {
                err = "exl3 qfn attach: expert binding layer " + std::to_string(b.layer) +
                      " outside configured layers";
                return false;
            }
            if (by_layer.find(b.layer) != by_layer.end()) {
                err = "exl3 qfn attach: duplicate expert binding layer " + std::to_string(b.layer);
                return false;
            }
            if (b.n_embd != out.config.hidden_size || b.n_ff != out.config.intermediate_size) {
                err = "exl3 qfn attach: expert geometry mismatch on layer " + std::to_string(b.layer) +
                      " (n_embd=" + std::to_string(b.n_embd) + " n_ff=" + std::to_string(b.n_ff) +
                      " != config " + std::to_string(out.config.hidden_size) + "/" +
                      std::to_string(out.config.intermediate_size) + ")";
                return false;
            }
            if ((int64_t) b.experts.size() != out.config.num_experts) {
                err = "exl3 qfn attach: expert count mismatch on layer " + std::to_string(b.layer) +
                      " (" + std::to_string(b.experts.size()) + " != " + std::to_string(out.config.num_experts) + ")";
                return false;
            }
            by_layer.emplace(b.layer, &b);
        }
        if (expert_required && by_layer.size() != want_expert_layers) {
            err = "exl3 qfn attach: partial expert_layouts family (" + std::to_string(by_layer.size()) + "/" +
                  std::to_string(want_expert_layers) + " configured layers)";
            return false;
        }
        if (expert_required) {
            for (int64_t l = 0; l < out.config.num_hidden_layers; ++l) {
                if (by_layer.find(l) == by_layer.end()) {
                    err = "exl3 qfn attach: missing expert_layouts for configured layer " + std::to_string(l);
                    return false;
                }
            }
        }
        out.expert_cpu_ctx.pack = &out.pack;
        out.has_expert = !out.expert_bindings.empty();
        out.expert_layer_count = out.expert_bindings.size();
        for (const auto& b : out.expert_bindings) {
            if (!b.v8_summary.valid) {
                err = "exl3 qfn attach: invalid v8 summary on layer " + std::to_string(b.layer);
                return false;
            }
            if (!b.v8_summary.uniform_stride || b.v8_summary.has_variable_rate) {
                ++out.non_uniform_expert_layers;
            }
        }
        out.expert_uniform_layout = (out.non_uniform_expert_layers == 0);
    }
#endif
    // Mixed-family placement count: layers carrying both dense EXL3 projections and routed experts.
    {
        std::set<int64_t> dense_layers, expert_layers;
        for (const auto& b : out.dense_loader.layers) dense_layers.insert(b.layer);
        for (const auto& b : out.expert_bindings) expert_layers.insert(b.layer);
        for (int64_t l : dense_layers) if (expert_layers.count(l)) ++out.mixed_family_layers;
    }
    if (!out.expert_uniform_layout) {
        out.expert_profile_limitation =
            "expert_profile ranks (layer, expert) pairs by routing only and assumes a uniform expert cost; "
            "v8 per-expert blob_bytes/strides vary on this QFN pack, so placement must weight each pair by its "
            "blob_bytes (sized per-expert slots; peer mode / uniform cache open refused)";
    }
    return true;
}

Exl3DensePrefillHost make_qfn_dense_host(QfnModelAttach* attach) {
    if (!attach || !attach->has_dense) return Exl3DensePrefillHost{};
    return make_exl3_dense_loader_host_hooks(&attach->dense_loader);
}

bool make_qfn_expert_host(QfnModelAttach* attach, Exl3PrefillHost& out, std::string& err) {
    out = Exl3PrefillHost{};
    err.clear();
    if (!attach || !attach->has_expert) return true;   // default-off: no routed-expert family in this pack
    const Exl3PromptHooks hooks = make_host_prompt_hooks(&attach->expert_cpu_ctx);
    if (!hooks.resolve_expert || !hooks.dequant_expert_f16) {
        err = "exl3 qfn attach: host prompt hooks missing for expert host";
        return false;
    }
    out.ctx = attach;
    out.layers = attach->expert_bindings.data();
    out.n_layers = attach->expert_bindings.size();
    out.layer_is_exl3 = &attach_layer_is_expert;
    out.resolve_expert = &attach_expert_resolve;
    out.dequant_expert_f16 = &attach_expert_dequant;
    if (!validate_exl3_prefill_host(out, false, false, err)) {
        err = "exl3 qfn attach: " + err;
        return false;
    }
    return true;
}

bool wire_qfn_model_attach(QfnModelAttach* attach, QfnWiredHosts& out, std::string& err) {
    out = QfnWiredHosts{};
    err.clear();
    if (!attach) return true;   // default-off
    if (attach->has_dense) {
        out.dense = make_qfn_dense_host(attach);
        if (!validate_dense_prefill_host(out.dense, err)) {
            err = "exl3 qfn attach: " + err;
            return false;
        }
        out.has_dense = true;
    }
    if (attach->has_expert) {
        if (!make_qfn_expert_host(attach, out.expert, err)) return false;
        out.has_expert = true;
    }
    return true;
}

bool validate_qfn_model_attach_profile(const QfnModelAttach& attach, const QfnAttachProfile& profile,
                                       std::string& err) {
    err.clear();
    if (!attach.has_expert) {
        err = "exl3 qfn attach: expert host not attached for profile validation";
        return false;
    }
#if defined(STRATA_NEGCTL_EXL3_QFN_ATTACH_ALLOW_MIXED_PEER)
    // Planted negative control: allow peer/uniform-cache on mixed/non-uniform v8 layers.
    (void) profile;
    return true;
#else
    if (attach.mixed_family_layers > 0 && !attach.expert_uniform_layout &&
        (profile.peer_mode || profile.uniform_cache_open)) {
        err = "exl3 qfn attach: mixed-family expert profile refused: peer_mode/uniform_cache_open on mixed/"
              "non-uniform v8 layers (sized per-expert slots required)";
        return false;
    }
    Exl3PrefillHost host;
    std::string herr;
    if (!make_qfn_expert_host(const_cast<QfnModelAttach*>(&attach), host, herr)) {
        err = "exl3 qfn attach: " + herr;
        return false;
    }
    if (!validate_exl3_prefill_host(host, profile.peer_mode, profile.uniform_cache_open, err)) {
        err = "exl3 qfn attach mixed-family peer/profile refusal: " + err;
        return false;
    }
    for (const auto& b : attach.expert_bindings) {
        std::string serr;
        if (!validate_exl3_prefill_scheduling(b, profile.engine_staging_or_cache_active,
                                              profile.engine_layer_blob_bytes, profile.uniform_cache_open, serr)) {
            err = "exl3 qfn attach mixed-family profile scheduling refused: " + serr;
            return false;
        }
    }
    return true;
#endif
}

}  // namespace strata::prefill::exl3
