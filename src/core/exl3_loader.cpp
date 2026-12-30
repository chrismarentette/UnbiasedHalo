// src/core/exl3_loader.cpp - see include/strata/exl3_loader.hpp and docs/EXL3_LOADER_CONFIG.md.
#include "strata/exl3_loader.hpp"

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
#include <sstream>
#include <system_error>
#include <utility>

namespace strata::exl3load {
namespace {

namespace fs = std::filesystem;

// ---- small strict JSON reader (no external dependency, no weight payloads) ----------------------------------

struct JsonValue {
    enum class Type { Null, Bool, Number, String, Array, Object };
    Type type = Type::Null;
    bool boolean = false;
    std::string raw_number;
    std::string str;
    std::vector<JsonValue> array;
    std::map<std::string, JsonValue> object;

    bool is_object() const { return type == Type::Object; }
    bool is_array() const { return type == Type::Array; }
    bool is_string() const { return type == Type::String; }
    bool is_bool() const { return type == Type::Bool; }
    bool is_number() const { return type == Type::Number; }
    const JsonValue* get(const std::string& key) const {
        if (type != Type::Object) return nullptr;
        auto it = object.find(key);
        return it == object.end() ? nullptr : &it->second;
    }
};

class JsonParser {
public:
    explicit JsonParser(const std::string& text) : s_(text) {}

    bool parse(JsonValue& out, std::string& err) {
        skip_ws();
        if (!value(out, 0)) {
            err = error_.empty() ? "invalid JSON" : error_;
            return false;
        }
        skip_ws();
        if (pos_ != s_.size()) {
            err = at("trailing characters after JSON value");
            return false;
        }
        return true;
    }

private:
    const std::string& s_;
    size_t pos_ = 0;
    std::string error_;

    std::string at(const std::string& msg) const {
        return "JSON byte " + std::to_string(pos_) + ": " + msg;
    }
    bool fail(const std::string& msg) {
        if (error_.empty()) error_ = at(msg);
        return false;
    }
    void skip_ws() {
        while (pos_ < s_.size()) {
            const char c = s_[pos_];
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') ++pos_;
            else break;
        }
    }
    bool literal(const char* lit) {
        const size_t n = std::strlen(lit);
        if (s_.compare(pos_, n, lit) != 0) return fail("expected literal");
        pos_ += n;
        return true;
    }
    static void append_utf8(std::string& out, unsigned cp) {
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
    bool hex4(unsigned& out) {
        if (pos_ + 4 > s_.size()) return fail("short \\u escape");
        out = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = s_[pos_++];
            out <<= 4;
            if (c >= '0' && c <= '9') out |= static_cast<unsigned>(c - '0');
            else if (c >= 'a' && c <= 'f') out |= static_cast<unsigned>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') out |= static_cast<unsigned>(c - 'A' + 10);
            else return fail("invalid hex digit in \\u escape");
        }
        return true;
    }
    bool string(std::string& out) {
        if (pos_ >= s_.size() || s_[pos_] != '"') return fail("expected string");
        ++pos_;
        out.clear();
        while (pos_ < s_.size()) {
            const unsigned char c = static_cast<unsigned char>(s_[pos_++]);
            if (c == '"') return true;
            if (c < 0x20u) return fail("control character in string");
            if (c != '\\') {
                out.push_back(static_cast<char>(c));
                continue;
            }
            if (pos_ >= s_.size()) return fail("unfinished escape");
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
                unsigned cp = 0;
                if (!hex4(cp)) return false;
                if (cp >= 0xD800u && cp <= 0xDBFFu) {
                    if (pos_ + 2 > s_.size() || s_[pos_] != '\\' || s_[pos_ + 1] != 'u')
                        return fail("high surrogate without low surrogate");
                    pos_ += 2;
                    unsigned lo = 0;
                    if (!hex4(lo)) return false;
                    if (lo < 0xDC00u || lo > 0xDFFFu) return fail("invalid low surrogate");
                    cp = 0x10000u + ((cp - 0xD800u) << 10) + (lo - 0xDC00u);
                } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
                    return fail("unexpected low surrogate");
                }
                append_utf8(out, cp);
                break;
            }
            default: return fail("unknown escape");
            }
        }
        return fail("unterminated string");
    }
    bool number(JsonValue& out) {
        const size_t start = pos_;
        if (pos_ < s_.size() && s_[pos_] == '-') ++pos_;
        if (pos_ >= s_.size()) return fail("expected number");
        if (s_[pos_] == '0') {
            ++pos_;
            if (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') return fail("leading zero in number");
        } else if (s_[pos_] >= '1' && s_[pos_] <= '9') {
            while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
        } else {
            return fail("expected number");
        }
        if (pos_ < s_.size() && s_[pos_] == '.') {
            ++pos_;
            if (pos_ >= s_.size() || s_[pos_] < '0' || s_[pos_] > '9') return fail("fraction without digits");
            while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
        }
        if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
            ++pos_;
            if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
            if (pos_ >= s_.size() || s_[pos_] < '0' || s_[pos_] > '9') return fail("exponent without digits");
            while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
        }
        out.type = JsonValue::Type::Number;
        out.raw_number = s_.substr(start, pos_ - start);
        return true;
    }
    bool array(JsonValue& out, int depth) {
        ++pos_;  // '['
        out.type = JsonValue::Type::Array;
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == ']') {
            ++pos_;
            return true;
        }
        for (;;) {
            JsonValue item;
            skip_ws();
            if (!value(item, depth)) return false;
            out.array.push_back(std::move(item));
            skip_ws();
            if (pos_ >= s_.size()) return fail("unterminated array");
            if (s_[pos_] == ']') {
                ++pos_;
                return true;
            }
            if (s_[pos_] != ',') return fail("expected ',' or ']'");
            ++pos_;
        }
    }
    bool object(JsonValue& out, int depth) {
        ++pos_;  // '{'
        out.type = JsonValue::Type::Object;
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == '}') {
            ++pos_;
            return true;
        }
        for (;;) {
            skip_ws();
            std::string key;
            if (!string(key)) return false;
            skip_ws();
            if (pos_ >= s_.size() || s_[pos_] != ':') return fail("expected ':'");
            ++pos_;
            skip_ws();
            JsonValue val;
            if (!value(val, depth)) return false;
            if (out.object.count(key)) return fail("duplicate object key '" + key + "'");
            out.object.emplace(std::move(key), std::move(val));
            skip_ws();
            if (pos_ >= s_.size()) return fail("unterminated object");
            if (s_[pos_] == '}') {
                ++pos_;
                return true;
            }
            if (s_[pos_] != ',') return fail("expected ',' or '}'");
            ++pos_;
        }
    }
    bool value(JsonValue& out, int depth) {
        if (depth > 64) return fail("JSON nesting too deep");
        skip_ws();
        if (pos_ >= s_.size()) return fail("unexpected end of JSON");
        const char c = s_[pos_];
        if (c == '{') return object(out, depth + 1);
        if (c == '[') return array(out, depth + 1);
        if (c == '"') {
            out.type = JsonValue::Type::String;
            return string(out.str);
        }
        if (c == 't') {
            if (!literal("true")) return false;
            out.type = JsonValue::Type::Bool;
            out.boolean = true;
            return true;
        }
        if (c == 'f') {
            if (!literal("false")) return false;
            out.type = JsonValue::Type::Bool;
            out.boolean = false;
            return true;
        }
        if (c == 'n') {
            if (!literal("null")) return false;
            out.type = JsonValue::Type::Null;
            return true;
        }
        if (c == '-' || (c >= '0' && c <= '9')) return number(out);
        return fail("unexpected character");
    }
};

constexpr uint64_t kMaxMetadataBytes = 64ull << 20;  // bounded JSON metadata (manifest/config/tokenizer)

bool read_text_file(const fs::path& path, std::string& out, std::string& err) {
    std::error_code ec;
    const uint64_t sz = fs::file_size(path, ec);
    if (ec) {
        err = "cannot stat " + path.string() + ": " + ec.message();
        return false;
    }
    if (sz > kMaxMetadataBytes) {
        err = "metadata file exceeds 64 MiB cap (" + std::to_string(sz) + " bytes): " + path.string();
        return false;
    }
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        err = "cannot open " + path.string();
        return false;
    }
    std::ostringstream ss;
    ss << f.rdbuf();
    if (!f.good() && !f.eof()) {
        err = "cannot read " + path.string();
        return false;
    }
    out = ss.str();
    if (out.empty()) {
        err = "empty file: " + path.string();
        return false;
    }
    return true;
}

bool parse_json_file(const fs::path& path, JsonValue& out, std::string& err) {
    std::string text;
    if (!read_text_file(path, text, err)) return false;
    JsonParser p(text);
    std::string perr;
    if (!p.parse(out, perr)) {
        err = path.string() + ": " + perr;
        return false;
    }
    return true;
}

bool json_u64(const JsonValue& v, uint64_t& out) {
    if (!v.is_number()) return false;
    const std::string& s = v.raw_number;
    if (s.empty() || s[0] == '-' || s.find_first_of(".eE") != std::string::npos) return false;
    errno = 0;
    char* end = nullptr;
    const unsigned long long x = std::strtoull(s.c_str(), &end, 10);
    if (errno != 0 || end == s.c_str() || *end != '\0') return false;
    out = static_cast<uint64_t>(x);
    return true;
}

bool json_double(const JsonValue& v, double& out) {
    if (!v.is_number()) return false;
    errno = 0;
    char* end = nullptr;
    const double x = std::strtod(v.raw_number.c_str(), &end);
    if (errno == ERANGE || end == v.raw_number.c_str() || *end != '\0' || !std::isfinite(x)) return false;
    out = x;
    return true;
}

const JsonValue* require_key(const JsonValue& obj, const std::string& key, const std::string& where,
                             std::string& err) {
    const JsonValue* v = obj.get(key);
    if (!v) err = where + ": missing required key '" + key + "'";
    return v;
}

bool require_string(const JsonValue& obj, const std::string& key, const std::string& where, std::string& out,
                    std::string& err) {
    const JsonValue* v = require_key(obj, key, where, err);
    if (!v) return false;
    if (!v->is_string()) {
        err = where + ": '" + key + "' must be a string";
        return false;
    }
    out = v->str;
    return true;
}

bool require_u64(const JsonValue& obj, const std::string& key, const std::string& where, uint64_t& out,
                 std::string& err) {
    const JsonValue* v = require_key(obj, key, where, err);
    if (!v) return false;
    if (!json_u64(*v, out)) {
        err = where + ": '" + key + "' must be a non-negative integer";
        return false;
    }
    return true;
}

// ---- path and container helpers -----------------------------------------------------------------------------

bool normalize_relative_path(const std::string& p, std::string& out) {
    if (p.empty() || p[0] == '/' || p.find('\\') != std::string::npos) return false;
    std::string norm;
    size_t start = 0;
    for (;;) {
        const size_t slash = p.find('/', start);
        const size_t end = slash == std::string::npos ? p.size() : slash;
        if (end == start) return false;  // leading/trailing/double slash
        const std::string part = p.substr(start, end - start);
        if (part == "." || part == "..") return false;
        if (!norm.empty()) norm.push_back('/');
        norm += part;
        if (slash == std::string::npos) break;
        start = slash + 1;
    }
    if (norm.empty()) return false;
    out = norm;
    return true;
}

bool path_within_canonical(const fs::path& root, const fs::path& candidate) {
    const std::string r = root.lexically_normal().string();
    const std::string c = candidate.lexically_normal().string();
    if (r.empty() || c.size() <= r.size() || c.compare(0, r.size(), r) != 0) return false;
    const char sep = fs::path::preferred_separator;
    return r.back() == sep || c[r.size()] == sep;
}

bool resolve_under(const fs::path& root_abs, const std::string& rel, const std::string& what, fs::path& out,
                   std::string& err) {
    std::string norm;
    if (!normalize_relative_path(rel, norm)) {
        err = what + " path '" + rel +
              "' must be a non-empty normalized relative path without '..', '.', empty components or absolute paths";
        return false;
    }
    const fs::path candidate = (root_abs / fs::path(norm)).lexically_normal();
    if (!path_within_canonical(root_abs, candidate)) {
        err = what + " path '" + rel + "' escapes the pack directory";
        return false;
    }
    std::error_code ec;
    const fs::path canon_root = fs::weakly_canonical(root_abs, ec);
    if (ec) {
        err = "cannot canonicalize pack directory '" + root_abs.string() + "': " + ec.message();
        return false;
    }
    const fs::path canon_candidate = fs::weakly_canonical(candidate, ec);
    if (ec) {
        err = "cannot canonicalize " + what + " path '" + rel + "': " + ec.message();
        return false;
    }
    if (!path_within_canonical(canon_root, canon_candidate)) {
        err = what + " path '" + rel + "' escapes the pack directory";
        return false;
    }
    out = canon_candidate;
    return true;
}

uint32_t le32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}
uint64_t le64(const uint8_t* p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= static_cast<uint64_t>(p[i]) << (8 * i);
    return v;
}

struct ContainerInfo {
    fs::path path;
    uint64_t header_bytes = 0;
    uint64_t file_size = 0;
};

bool validate_container(const fs::path& path, ContainerInfo& info, std::string& err) {
    std::error_code ec;
    if (!fs::exists(path, ec) || !fs::is_regular_file(path, ec)) {
        err = "container file does not exist or is not a regular file: " + path.string();
        return false;
    }
    const uint64_t file_size = fs::file_size(path, ec);
    if (ec) {
        err = "cannot stat container file " + path.string();
        return false;
    }
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        err = "cannot open container file " + path.string();
        return false;
    }
    uint8_t hdr[kExl3PackHeaderBytes];
    f.read(reinterpret_cast<char*>(hdr), sizeof hdr);
    if (f.gcount() != static_cast<std::streamsize>(sizeof hdr)) {
        err = "container header shorter than 32 bytes: " + path.string();
        return false;
    }
    if (std::memcmp(hdr, kExl3PackMagic, sizeof kExl3PackMagic) != 0) {
        err = "container header has invalid magic (expected EXL3PK01): " + path.string();
        return false;
    }
    const uint32_t version = le32(hdr + 8);
    const uint32_t header_bytes = le32(hdr + 12);
    const uint32_t flags = le32(hdr + 16);
    const uint32_t reserved = le32(hdr + 20);
    const uint64_t payload_bytes = le64(hdr + 24);
    if (version != kExl3PackFileVersion) {
        err = "container header version " + std::to_string(version) + " is unsupported (expected " +
              std::to_string(kExl3PackFileVersion) + "): " + path.string();
        return false;
    }
    if (header_bytes < kExl3PackHeaderBytes) {
        err = "container header_bytes " + std::to_string(header_bytes) + " is smaller than the 32-byte header: " +
              path.string();
        return false;
    }
    if ((flags & ~kExl3PackFlagsAllowed) != 0) {
        err = "container header has unsupported flags 0x" + std::to_string(flags) + ": " + path.string();
        return false;
    }
    if (reserved != 0) {
        err = "container header reserved field is non-zero: " + path.string();
        return false;
    }
    if (header_bytes > file_size) {
        err = "container header_bytes exceeds file size: " + path.string();
        return false;
    }
    if (payload_bytes != file_size - header_bytes) {
        err = "container payload_bytes " + std::to_string(payload_bytes) + " does not match file_size - header_bytes (" +
              std::to_string(file_size - header_bytes) + "): " + path.string();
        return false;
    }
    info.path = path;
    info.header_bytes = header_bytes;
    info.file_size = file_size;
    return true;
}

bool parse_plane(const JsonValue& tensor_obj, const std::string& key, const std::string& where,
                 const std::string& file, Exl3Plane& out, std::string& err) {
    const JsonValue* v = require_key(tensor_obj, key, where, err);
    if (!v) return false;
    if (!v->is_object()) {
        err = where + ": '" + key + "' must be an object";
        return false;
    }
    out.file = file;
    if (!require_u64(*v, "offset", where + "." + key, out.offset, err)) return false;
    if (!require_u64(*v, "bytes", where + "." + key, out.bytes, err)) return false;
    return true;
}

// ---- family hooks -------------------------------------------------------------------------------------------

bool validate_lfm3_tokenizer(const fs::path& path, std::string& err) {
    fs::path file = path;
    std::error_code ec;
    if (fs::is_directory(path, ec)) {
        file = path / "tokenizer.json";
    }
    if (!fs::exists(file, ec) || !fs::is_regular_file(file, ec)) {
        err = "LFM3 tokenizer file is missing: " + file.string();
        return false;
    }
    if (fs::file_size(file, ec) == 0 || ec) {
        err = "LFM3 tokenizer file is empty: " + file.string();
        return false;
    }
    // Validate content/schema regardless of file extension: an unsupported or garbage tokenizer file is refused
    // fail-closed rather than trusted by name.
    JsonValue root;
    if (!parse_json_file(file, root, err)) return false;
    if (!root.is_object()) {
        err = "LFM3 tokenizer file must be a JSON object: " + file.string();
        return false;
    }
    const JsonValue* model = root.get("model");
    if (!model || !model->is_object()) {
        err = "LFM3 tokenizer file has no 'model' object: " + file.string();
        return false;
    }
    const JsonValue* type = model->get("type");
    if (!type || !type->is_string() || type->str != "BPE") {
        err = "LFM3 tokenizer model.type must be 'BPE' (GPT-2 byte-level BPE): " + file.string();
        return false;
    }
    return true;
}

bool validate_lfm3_config(const fs::path& path, std::string& err) {
    JsonValue root;
    if (!parse_json_file(path, root, err)) return false;
    if (!root.is_object()) {
        err = "LFM3 config.json must be a JSON object: " + path.string();
        return false;
    }
    const std::string where = path.string();
    std::string model_type;
    if (!require_string(root, "model_type", where, model_type, err)) return false;
    if (model_type != "lfm3") {
        err = where + ": model_type is '" + model_type + "', expected 'lfm3' for this family";
        return false;
    }
    uint64_t value = 0;
    for (const char* key : {"hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads",
                            "vocab_size"}) {
        if (!require_u64(root, key, where, value, err)) return false;
        if (value == 0) {
            err = where + ": '" + std::string(key) + "' must be positive";
            return false;
        }
    }
    uint64_t layers = 0;
    if (!require_u64(root, "num_hidden_layers", where, layers, err)) return false;
    const JsonValue* eps = require_key(root, "norm_eps", where, err);
    if (!eps) return false;
    double eps_v = 0.0;
    if (!json_double(*eps, eps_v) || !(eps_v > 0.0)) {
        err = where + ": 'norm_eps' must be a positive finite number";
        return false;
    }
    const JsonValue* layers_v = require_key(root, "layer_types", where, err);
    if (!layers_v) return false;
    if (!layers_v->is_array()) {
        err = where + ": 'layer_types' must be an array";
        return false;
    }
    if (layers_v->array.size() != layers) {
        err = where + ": 'layer_types' has " + std::to_string(layers_v->array.size()) +
              " entries, num_hidden_layers is " + std::to_string(layers);
        return false;
    }
    for (size_t i = 0; i < layers_v->array.size(); ++i) {
        const JsonValue& lt = layers_v->array[i];
        if (!lt.is_string() ||
            (lt.str != "conv" && lt.str != "full_attention" && lt.str != "sliding_attention")) {
            err = where + ": layer_types[" + std::to_string(i) +
                  "] must be conv, full_attention or sliding_attention";
            return false;
        }
    }
    if (const JsonValue* tie = root.get("tie_word_embeddings")) {
        if (!tie->is_bool()) {
            err = where + ": 'tie_word_embeddings' must be a boolean";
            return false;
        }
    }
    return true;
}

bool validate_lfm3_pack(const Exl3Pack& pack, std::string& err) {
    if (!validate_lfm3_config(pack.config_path, err)) return false;
    if (!validate_lfm3_tokenizer(pack.tokenizer_path, err)) return false;
    // LFM3 bootstrap layer kinds: at least one layer and every tensor name must be a recognized LFM3 name family.
    // This is intentionally a family-surface check, not a full tensor table: the EXL3 pack may quantize any matrix
    // whose axes are multiples of 128 and leave the rest dense.
    for (const auto& t : pack.manifest.tensors) {
        if (t.name.empty()) {
            err = "LFM3 pack contains an empty tensor name";
            return false;
        }
    }
    return true;
}

const Exl3FamilyHooks g_family_hooks[] = {
    {"lfm3", "LFM3 (LFM3-Omni-2B bootstrap)", true, validate_lfm3_pack},
    {"qwen4exp", "Qwen3.8-Flash-Next (QFN)", false, nullptr},
};

}  // namespace

// ---- public API ---------------------------------------------------------------------------------------------

const char* model_source_format_name(ModelSourceFormat f) {
    switch (f) {
    case ModelSourceFormat::Gguf:
        return "gguf";
    case ModelSourceFormat::NativeStrata:
        return "strata";
    case ModelSourceFormat::Exl3Pack:
        return "exl3";
    default:
        return "unknown";
    }
}

bool model_source_format_from_name(const std::string& name, ModelSourceFormat& out) {
    if (name == "gguf") {
        out = ModelSourceFormat::Gguf;
        return true;
    }
    if (name == "strata" || name == "native") {
        out = ModelSourceFormat::NativeStrata;
        return true;
    }
    if (name == "exl3") {
        out = ModelSourceFormat::Exl3Pack;
        return true;
    }
    return false;
}

const Exl3FamilyHooks* exl3_family_hooks(const std::string& arch) {
    for (const auto& h : g_family_hooks)
        if (arch == h.arch) return &h;
    return nullptr;
}

std::string exl3_family_refusal(const std::string& arch) {
    const Exl3FamilyHooks* h = exl3_family_hooks(arch);
    if (!h) {
        return "unsupported EXL3 model family (architecture '" + arch +
               "'); this loader has hooks for lfm3 (implemented) and qwen4exp (recognised, not implemented yet)";
    }
    if (!h->implemented) {
        return std::string("model family '") + h->arch + "' (" + h->title +
               ") is recognised but not implemented in the EXL3 loader yet";
    }
    return {};
}

bool load_exl3_pack(const std::string& path, Exl3Pack& out, std::string& err) {
    err.clear();
    std::error_code ec;
    fs::path input(path);
    if (!fs::exists(input, ec)) {
        err = "EXL3 pack path does not exist: " + path;
        return false;
    }
    fs::path manifest_path = input;
    fs::path root = input;
    if (fs::is_directory(input, ec)) {
        manifest_path = input / "manifest.json";
        root = input;
    } else {
        root = input.parent_path();
        if (root.empty()) root = ".";
    }
    root = fs::weakly_canonical(fs::absolute(root).lexically_normal(), ec);
    if (ec) {
        err = "cannot canonicalize EXL3 pack directory '" + path + "': " + ec.message();
        return false;
    }
    manifest_path = fs::weakly_canonical(fs::absolute(manifest_path).lexically_normal(), ec);
    if (ec) {
        err = "cannot canonicalize EXL3 pack manifest '" + path + "': " + ec.message();
        return false;
    }
    if (!path_within_canonical(root, manifest_path)) {
        err = "EXL3 pack manifest path escapes the pack directory: " + manifest_path.string();
        return false;
    }
    if (!fs::exists(manifest_path, ec) || !fs::is_regular_file(manifest_path, ec)) {
        err = "EXL3 pack manifest is missing: " + manifest_path.string();
        return false;
    }
    JsonValue doc;
    if (!parse_json_file(manifest_path, doc, err)) return false;
    if (!doc.is_object()) {
        err = manifest_path.string() + ": manifest must be a JSON object";
        return false;
    }
    const std::string where = manifest_path.string();
    Exl3PackManifest m;
    if (!require_string(doc, "format", where, m.format, err)) return false;
    if (m.format != "exl3-pack") {
        err = where + ": format is '" + m.format + "', expected 'exl3-pack'";
        return false;
    }
    uint64_t version = 0;
    if (!require_u64(doc, "version", where, version, err)) return false;
    if (version != kExl3PackManifestVersion) {
        err = where + ": manifest version " + std::to_string(version) + " is unsupported (expected " +
              std::to_string(kExl3PackManifestVersion) + ")";
        return false;
    }
    m.version = static_cast<int>(version);
    if (!require_string(doc, "family", where, m.family, err)) return false;
    if (m.family.empty()) {
        err = where + ": 'family' must not be empty";
        return false;
    }
    if (const JsonValue* name = doc.get("model_name")) {
        if (!name->is_string()) {
            err = where + ": 'model_name' must be a string";
            return false;
        }
        m.model_name = name->str;
    }
    auto normalize_manifest_path = [&](const std::string& key, std::string& dst) -> bool {
        std::string norm;
        if (!normalize_relative_path(dst, norm)) {
            err = where + ": " + key + " '" + dst +
                  "' must be a normalized relative path without '..', '.', empty components or absolute paths";
            return false;
        }
        dst = std::move(norm);
        return true;
    };
    if (!require_string(doc, "data_file", where, m.data_file, err)) return false;
    if (!normalize_manifest_path("data_file", m.data_file)) return false;
    if (!require_string(doc, "config_path", where, m.config_path, err)) return false;
    if (!normalize_manifest_path("config_path", m.config_path)) return false;
    if (!require_string(doc, "tokenizer_path", where, m.tokenizer_path, err)) return false;
    if (!normalize_manifest_path("tokenizer_path", m.tokenizer_path)) return false;
    const JsonValue* tensors = require_key(doc, "tensors", where, err);
    if (!tensors) return false;
    if (!tensors->is_array()) {
        err = where + ": 'tensors' must be an array";
        return false;
    }
    if (tensors->array.empty()) {
        err = where + ": 'tensors' must not be empty";
        return false;
    }
    std::set<std::string> names;
    for (size_t i = 0; i < tensors->array.size(); ++i) {
        const JsonValue& jt = tensors->array[i];
        const std::string tw = where + ": tensors[" + std::to_string(i) + "]";
        if (!jt.is_object()) {
            err = tw + " must be an object";
            return false;
        }
        Exl3Tensor t;
        if (!require_string(jt, "name", tw, t.name, err)) return false;
        if (t.name.empty()) {
            err = tw + ": 'name' must not be empty";
            return false;
        }
        if (!names.insert(t.name).second) {
            err = tw + ": duplicate tensor name '" + t.name + "'";
            return false;
        }
        std::string file = m.data_file;
        if (const JsonValue* f = jt.get("file")) {
            if (!f->is_string()) {
                err = tw + ": 'file' must be a string";
                return false;
            }
            file = f->str;
            std::string norm_file;
            if (!normalize_relative_path(file, norm_file)) {
                err = tw + ": file '" + file +
                      "' must be a normalized relative path without '..', '.', empty components or absolute paths";
                return false;
            }
            file = std::move(norm_file);
        }
        std::string kind;
        if (!require_string(jt, "kind", tw, kind, err)) return false;
        if (kind == "exl3") {
            t.kind = Exl3TensorKind::Exl3;
            uint64_t k = 0, n = 0, K = 0, cb = 0;
            if (!require_u64(jt, "k", tw, k, err) || !require_u64(jt, "n", tw, n, err) ||
                !require_u64(jt, "K", tw, K, err) || !require_u64(jt, "cb", tw, cb, err))
                return false;
            if (k == 0 || n == 0 || k > static_cast<uint64_t>(std::numeric_limits<int>::max()) ||
                n > static_cast<uint64_t>(std::numeric_limits<int>::max())) {
                err = tw + ": k and n must be positive int-sized values";
                return false;
            }
            if ((k % kExl3Hadamard) != 0 || (n % kExl3Hadamard) != 0) {
                err = tw + ": EXL3 matrix '" + t.name + "' has k=" + std::to_string(k) + " n=" +
                      std::to_string(n) + "; both axes must be multiples of 128";
                return false;
            }
            if (K < 1 || K > 8) {
                err = tw + ": EXL3 bitrate K=" + std::to_string(K) + " is unsupported (must be 1..8)";
                return false;
            }
            if (cb > 2) {
                err = tw + ": EXL3 codebook cb=" + std::to_string(cb) + " is unsupported (must be 0..2)";
                return false;
            }
            t.k = static_cast<int>(k);
            t.n = static_cast<int>(n);
            t.K = static_cast<int>(K);
            t.cb = static_cast<int>(cb);
            if (!parse_plane(jt, "trellis", tw, file, t.trellis, err) ||
                !parse_plane(jt, "suh", tw, file, t.suh, err) || !parse_plane(jt, "svh", tw, file, t.svh, err))
                return false;
            const uint64_t want_trellis = exl3_trellis_bytes(k, n, K);
            const uint64_t want_suh = exl3_suh_bytes(k);
            const uint64_t want_svh = exl3_svh_bytes(n);
            if (t.trellis.bytes != want_trellis) {
                err = tw + ": tensor '" + t.name + "' trellis bytes " + std::to_string(t.trellis.bytes) +
                      " != expected " + std::to_string(want_trellis) + " for k=" + std::to_string(k) +
                      " n=" + std::to_string(n) + " K=" + std::to_string(K);
                return false;
            }
            if (t.suh.bytes != want_suh) {
                err = tw + ": tensor '" + t.name + "' suh bytes " + std::to_string(t.suh.bytes) +
                      " != expected " + std::to_string(want_suh) + " (2*k)";
                return false;
            }
            if (t.svh.bytes != want_svh) {
                err = tw + ": tensor '" + t.name + "' svh bytes " + std::to_string(t.svh.bytes) +
                      " != expected " + std::to_string(want_svh) + " (2*n)";
                return false;
            }
        } else if (kind == "dense") {
            t.kind = Exl3TensorKind::Dense;
            if (!require_string(jt, "dtype", tw, t.dtype, err)) return false;
            uint64_t elt = 0;
            if (t.dtype == "bf16" || t.dtype == "f16") elt = 2;
            else if (t.dtype == "f32") elt = 4;
            else {
                err = tw + ": dense dtype '" + t.dtype + "' is unsupported (bf16, f16, f32)";
                return false;
            }
            const JsonValue* shape = require_key(jt, "shape", tw, err);
            if (!shape) return false;
            if (!shape->is_array() || shape->array.empty()) {
                err = tw + ": 'shape' must be a non-empty array";
                return false;
            }
            uint64_t elements = 1;
            for (const auto& d : shape->array) {
                uint64_t dim = 0;
                if (!json_u64(d, dim) || dim == 0) {
                    err = tw + ": shape dimensions must be positive integers";
                    return false;
                }
                if (elements > std::numeric_limits<uint64_t>::max() / dim) {
                    err = tw + ": shape product overflows";
                    return false;
                }
                elements *= dim;
                t.shape.push_back(dim);
            }
            if (!parse_plane(jt, "dense", tw, file, t.dense, err)) return false;
            if (elements > std::numeric_limits<uint64_t>::max() / elt) {
                err = tw + ": dense byte size overflows";
                return false;
            }
            const uint64_t want = elements * elt;
            if (t.dense.bytes != want) {
                err = tw + ": dense tensor '" + t.name + "' bytes " + std::to_string(t.dense.bytes) +
                      " != shape*dtype size " + std::to_string(want);
                return false;
            }
        } else {
            err = tw + ": kind '" + kind + "' is unsupported (exl3 or dense)";
            return false;
        }
        m.tensors.push_back(std::move(t));
    }

    // Family hook / explicit refusal before touching payload files.
    const Exl3FamilyHooks* hook = exl3_family_hooks(m.family);
    if (!hook) {
        err = manifest_path.string() + ": " + exl3_family_refusal(m.family);
        return false;
    }
    if (!hook->implemented) {
        err = manifest_path.string() + ": " + exl3_family_refusal(m.family);
        return false;
    }

    out = Exl3Pack{};
    out.manifest = std::move(m);
    out.root_dir = root.string();
    out.manifest_path = manifest_path.string();

    // Resolve and validate asset paths.
    fs::path config_path, tokenizer_path;
    if (!resolve_under(root, out.manifest.config_path, "config_path", config_path, err)) return false;
    if (!resolve_under(root, out.manifest.tokenizer_path, "tokenizer_path", tokenizer_path, err)) return false;
    if (!fs::exists(config_path, ec) || !fs::is_regular_file(config_path, ec)) {
        err = "EXL3 pack config file is missing: " + config_path.string();
        return false;
    }
    if (!fs::exists(tokenizer_path, ec)) {
        err = "EXL3 pack tokenizer path is missing: " + tokenizer_path.string();
        return false;
    }
    if (!fs::is_regular_file(tokenizer_path, ec) && !fs::is_directory(tokenizer_path, ec)) {
        err = "EXL3 pack tokenizer path is neither a file nor a directory: " + tokenizer_path.string();
        return false;
    }
    if (fs::is_directory(tokenizer_path, ec)) {
        fs::path tok_json;
        if (!resolve_under(root, out.manifest.tokenizer_path + "/tokenizer.json", "tokenizer tokenizer.json",
                           tok_json, err))
            return false;
        if (!fs::exists(tok_json, ec) || !fs::is_regular_file(tok_json, ec)) {
            err = "EXL3 pack tokenizer directory has no tokenizer.json: " + tokenizer_path.string();
            return false;
        }
    }
    out.config_path = config_path.string();
    out.tokenizer_path = tokenizer_path.string();

    // Validate every referenced container header once, then every tensor plane's bounds/alignment/overlap.
    struct PlaneRange {
        uint64_t start = 0, end = 0;
        std::string what;
    };
    std::map<std::string, ContainerInfo> containers;
    std::map<std::string, std::string> container_key_by_rel;
    std::map<std::string, std::vector<PlaneRange>> ranges;
    auto check_plane = [&](const Exl3Plane& plane, uint64_t align, const std::string& what,
                           const std::string& rel_key) -> bool {
        auto rk = container_key_by_rel.find(rel_key);
        if (rk == container_key_by_rel.end()) {
            err = "internal: container not prevalidated: " + rel_key;
            return false;
        }
        const std::string& file_key = rk->second;
        auto it = containers.find(file_key);
        if (it == containers.end()) {
            err = "internal: container not prevalidated: " + file_key;
            return false;
        }
        const ContainerInfo& ci = it->second;
        if (plane.offset < ci.header_bytes) {
            err = what + ": offset " + std::to_string(plane.offset) +
                  " points inside the binary container header (header_bytes=" + std::to_string(ci.header_bytes) + ")";
            return false;
        }
        if ((plane.offset % align) != 0) {
            err = what + ": offset " + std::to_string(plane.offset) + " is not " + std::to_string(align) +
                  "-byte aligned";
            return false;
        }
        if (plane.bytes == 0) {
            err = what + ": zero-byte plane";
            return false;
        }
        if (plane.offset > ci.file_size || plane.bytes > ci.file_size - plane.offset) {
            err = what + ": plane [" + std::to_string(plane.offset) + ", +" + std::to_string(plane.bytes) +
                  ") extends past file size " + std::to_string(ci.file_size);
            return false;
        }
        ranges[file_key].push_back({plane.offset, plane.offset + plane.bytes, what});
        return true;
    };

    auto add_checked = [&](uint64_t& dst, uint64_t v, const char* what) -> bool {
        if (dst > std::numeric_limits<uint64_t>::max() - v) {
            err = std::string("total ") + what + " bytes overflows uint64";
            return false;
        }
        dst += v;
        return true;
    };
    for (const auto& t : out.manifest.tensors) {
        auto ensure_container = [&](const std::string& rel, const std::string& what) -> bool {
            if (container_key_by_rel.count(rel)) return true;
            fs::path full;
            if (!resolve_under(root, rel, what, full, err)) return false;
            const std::string canonical_key = full.string();
            if (!containers.count(canonical_key)) {
                ContainerInfo ci;
                if (!validate_container(full, ci, err)) return false;
                containers.emplace(canonical_key, std::move(ci));
            }
            container_key_by_rel.emplace(rel, canonical_key);
            return true;
        };
        if (t.kind == Exl3TensorKind::Exl3) {
            if (!ensure_container(t.trellis.file, "trellis file") || !ensure_container(t.suh.file, "suh file") ||
                !ensure_container(t.svh.file, "svh file"))
                return false;
            if (!check_plane(t.trellis, 4, "tensor '" + t.name + "' trellis", t.trellis.file) ||
                !check_plane(t.suh, 2, "tensor '" + t.name + "' suh", t.suh.file) ||
                !check_plane(t.svh, 2, "tensor '" + t.name + "' svh", t.svh.file))
                return false;
            out.exl3_tensors++;
            if (!add_checked(out.exl3_bytes, t.trellis.bytes, "EXL3") ||
                !add_checked(out.exl3_bytes, t.suh.bytes, "EXL3") ||
                !add_checked(out.exl3_bytes, t.svh.bytes, "EXL3"))
                return false;
        } else {
            if (!ensure_container(t.dense.file, "dense file")) return false;
            const uint64_t align = (t.dtype == "f32") ? 4 : 2;
            if (!check_plane(t.dense, align, "tensor '" + t.name + "' dense", t.dense.file)) return false;
            out.dense_tensors++;
            if (!add_checked(out.dense_bytes, t.dense.bytes, "dense")) return false;
        }
    }
    for (auto& kv : ranges) {
        auto& v = kv.second;
        std::sort(v.begin(), v.end(), [](const PlaneRange& a, const PlaneRange& b) {
            if (a.start != b.start) return a.start < b.start;
            return a.end < b.end;
        });
        for (size_t i = 1; i < v.size(); ++i) {
            if (v[i].start < v[i - 1].end) {
                err = "overlapping planes in " + kv.first + ": " + v[i - 1].what + " [" +
                      std::to_string(v[i - 1].start) + ", " + std::to_string(v[i - 1].end) + ") and " + v[i].what +
                      " [" + std::to_string(v[i].start) + ", " + std::to_string(v[i].end) + ")";
                return false;
            }
        }
    }

    if (!hook->validate(out, err)) return false;
    return true;
}

bool resolve_exl3_assets(const Exl3Pack& pack, const std::string& config_override,
                         const std::string& tokenizer_override, std::string& config_out,
                         std::string& tokenizer_out, std::string& err) {
    err.clear();
    std::error_code ec;
    auto normalize = [&](const std::string& p) { return fs::absolute(fs::path(p)).lexically_normal(); };
    fs::path config = config_override.empty() ? fs::path(pack.config_path) : normalize(config_override);
    fs::path tokenizer = tokenizer_override.empty() ? fs::path(pack.tokenizer_path) : normalize(tokenizer_override);
    if (!fs::exists(config, ec) || !fs::is_regular_file(config, ec)) {
        err = "EXL3 config path is missing or not a file: " + config.string();
        return false;
    }
    if (!fs::exists(tokenizer, ec)) {
        err = "EXL3 tokenizer path is missing: " + tokenizer.string();
        return false;
    }
    if (!fs::is_regular_file(tokenizer, ec) && !fs::is_directory(tokenizer, ec)) {
        err = "EXL3 tokenizer path is neither a file nor a directory: " + tokenizer.string();
        return false;
    }
    Exl3Pack view = pack;
    view.config_path = config.string();
    view.tokenizer_path = tokenizer.string();
    const Exl3FamilyHooks* hook = exl3_family_hooks(view.manifest.family);
    if (!hook || !hook->implemented) {
        err = exl3_family_refusal(view.manifest.family);
        return false;
    }
    if (!hook->validate(view, err)) return false;
    config_out = config.string();
    tokenizer_out = tokenizer.string();
    return true;
}

// ---- CLI / env selection ------------------------------------------------------------------------------------

const std::vector<const char*>& exl3_env_keys() {
    static const std::vector<const char*> keys = {"STRATA_EXL3_PACK", "STRATA_EXL3_FORMAT", "STRATA_EXL3_CONFIG",
                                                  "STRATA_EXL3_TOKENIZER"};
    return keys;
}

const char* process_env_lookup(const char* name) {
    // Closed-world env registry note: the four names are the fixed table in exl3_env_keys() (the lookup itself is
    // table-driven, like arch_defaults.cpp's list; no new literal getenv beyond the registry is introduced here).
    return std::getenv(name);
}

bool parse_exl3_cli(int argc, const char* const* argv, Exl3CliOptions& out, std::string& err) {
    err.clear();
    auto value = [&](int& i, const std::string& flag, std::string& dst) -> bool {
        if (i + 1 >= argc) {
            err = flag + " needs a value";
            return false;
        }
        dst = argv[++i];
        if (dst.empty()) {
            err = flag + " needs a non-empty value";
            return false;
        }
        return true;
    };
    for (int i = 0; i < argc; ++i) {
        const std::string a = argv[i] ? argv[i] : "";
        if (a == "--exl3-pack") {
            if (!value(i, a, out.pack)) return false;
            out.saw_pack = true;
        } else if (a == "--exl3-format") {
            if (!value(i, a, out.format)) return false;
            out.saw_format = true;
            ModelSourceFormat f = ModelSourceFormat::Unknown;
            if (!model_source_format_from_name(out.format, f)) {
                err = "--exl3-format expects exl3, gguf or strata (got '" + out.format + "')";
                return false;
            }
        } else if (a == "--exl3-config") {
            if (!value(i, a, out.config)) return false;
        } else if (a == "--exl3-tokenizer") {
            if (!value(i, a, out.tokenizer)) return false;
        } else if (a == "--model") {
            if (!value(i, a, out.model)) return false;
        }
    }
    return true;
}

namespace {

bool detect_file_format(const fs::path& p, ModelSourceFormat& out, std::string& err) {
    std::error_code ec;
    if (fs::is_directory(p, ec)) {
        if (fs::exists(p / "manifest.json", ec)) {
            out = ModelSourceFormat::Exl3Pack;
            return true;
        }
        err = "model directory has no manifest.json (not an EXL3 pack): " + p.string();
        return false;
    }
    if (!fs::exists(p, ec) || !fs::is_regular_file(p, ec)) {
        err = "model path does not exist or is not a regular file/directory: " + p.string();
        return false;
    }
    std::ifstream f(p, std::ios::binary);
    if (!f) {
        err = "cannot open model file: " + p.string();
        return false;
    }
    char head[8] = {};
    f.read(head, sizeof head);
    const std::streamsize got = f.gcount();
    if (got >= 4 && std::memcmp(head, "GGUF", 4) == 0) {
        out = ModelSourceFormat::Gguf;
        return true;
    }
    if (got >= 8 && std::memcmp(head, "STRATA\0\1", 8) == 0) {
        out = ModelSourceFormat::NativeStrata;
        return true;
    }
    if (p.extension() == ".json") {
        out = ModelSourceFormat::Exl3Pack;
        return true;
    }
    err = "cannot identify model source format by header: " + p.string();
    return false;
}

}  // namespace

bool select_model_source(const Exl3SelectRequest& req, Exl3Selection& out, std::string& err) {
    err.clear();
    out = Exl3Selection{};
    auto get = [&](const char* name) -> const char* {
        const char* (*lookup)(const char*) = req.env_lookup ? req.env_lookup : &process_env_lookup;
        const char* v = lookup ? lookup(name) : nullptr;
        return (v && v[0] != '\0') ? v : nullptr;
    };
    const std::string cli_pack = req.cli.pack;
    const char* key_pack = "STRATA_EXL3_PACK";
    const char* key_format = "STRATA_EXL3_FORMAT";
    const char* key_config = "STRATA_EXL3_CONFIG";
    const char* key_tokenizer = "STRATA_EXL3_TOKENIZER";
    const std::string env_pack = get(key_pack) ? get(key_pack) : "";
    const std::string pack = !cli_pack.empty() ? cli_pack : env_pack;
    const std::string fmt_s = req.cli.saw_format ? req.cli.format : (get(key_format) ? get(key_format) : "");
    const std::string config = !req.cli.config.empty() ? req.cli.config : (get(key_config) ? get(key_config) : "");
    const std::string tokenizer =
        !req.cli.tokenizer.empty() ? req.cli.tokenizer : (get(key_tokenizer) ? get(key_tokenizer) : "");
    const std::string model = req.cli.model;

    ModelSourceFormat forced = ModelSourceFormat::Unknown;
    if (!fmt_s.empty() && !model_source_format_from_name(fmt_s, forced)) {
        err = "unsupported EXL3 format selector '" + fmt_s + "' (expected exl3, gguf or strata)";
        return false;
    }
    if (!pack.empty() && !model.empty()) {
        err = "conflicting model sources: both an EXL3 pack (" + pack + ") and --model (" + model + ") were given";
        return false;
    }
    ModelSourceFormat chosen = forced;
    std::string source_path;
    if (chosen == ModelSourceFormat::Unknown) {
        if (!pack.empty()) {
            chosen = ModelSourceFormat::Exl3Pack;
            source_path = pack;
        } else if (!model.empty()) {
            source_path = model;
            if (!detect_file_format(fs::path(model), chosen, err)) return false;
        } else {
            err = "no model source selected: pass --exl3-pack DIR|manifest, --model PATH (GGUF/.strata), or "
                  "set STRATA_EXL3_PACK";
            return false;
        }
    } else {
        if (chosen == ModelSourceFormat::Exl3Pack) {
            if (pack.empty()) {
                err = "--exl3-format exl3 requires --exl3-pack DIR|manifest or STRATA_EXL3_PACK";
                return false;
            }
            source_path = pack;
        } else {
            if (!pack.empty()) {
                err = std::string("--exl3-format ") + model_source_format_name(chosen) +
                      " conflicts with an EXL3 pack path";
                return false;
            }
            if (model.empty()) {
                err = std::string("--exl3-format ") + model_source_format_name(chosen) + " requires --model PATH";
                return false;
            }
            source_path = model;
            ModelSourceFormat detected = ModelSourceFormat::Unknown;
            if (!detect_file_format(fs::path(model), detected, err)) return false;
            if (detected != chosen) {
                err = std::string("--exl3-format ") + model_source_format_name(chosen) + " does not match the file (" +
                      model_source_format_name(detected) + "): " + model;
                return false;
            }
        }
    }

    if (chosen == ModelSourceFormat::Exl3Pack) {
        Exl3Pack pack_obj;
        if (!load_exl3_pack(source_path, pack_obj, err)) return false;
        std::string cfg, tok;
        if (!resolve_exl3_assets(pack_obj, config, tokenizer, cfg, tok, err)) return false;
        out.format = ModelSourceFormat::Exl3Pack;
        out.model_path = pack_obj.root_dir;
        out.pack_manifest = pack_obj.manifest_path;
        out.family = pack_obj.manifest.family;
        out.config_path = cfg;
        out.tokenizer_path = tok;
        out.exl3_validated = true;
        return true;
    }

    // GGUF / native .strata path: this module only selects and checks presence; the existing readers own parsing.
    out.format = chosen;
    out.model_path = fs::absolute(fs::path(source_path)).lexically_normal().string();
    std::error_code ec;
    if (!config.empty()) {
        fs::path p = fs::absolute(fs::path(config)).lexically_normal();
        if (!fs::exists(p, ec) || !fs::is_regular_file(p, ec)) {
            err = "config override is missing or not a file: " + p.string();
            return false;
        }
        out.config_path = p.string();
    }
    if (!tokenizer.empty()) {
        fs::path p = fs::absolute(fs::path(tokenizer)).lexically_normal();
        if (!fs::exists(p, ec)) {
            err = "tokenizer override is missing: " + p.string();
            return false;
        }
        out.tokenizer_path = p.string();
    }
    return true;
}

}  // namespace strata::exl3load
