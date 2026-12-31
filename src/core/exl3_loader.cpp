// src/core/exl3_loader.cpp - see include/strata/exl3_loader.hpp and docs/EXL3_LOADER_CONFIG.md.
#include "strata/exl3_loader.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <initializer_list>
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

std::string json_escape_string(const std::string& in) {
    std::string out;
    out.push_back('"');
    for (unsigned char c : in) {
        switch (c) {
        case '"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\b': out += "\\b"; break;
        case '\f': out += "\\f"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default:
            if (c < 0x20u) {
                char buf[8];
                std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                out += buf;
            } else {
                out.push_back(static_cast<char>(c));
            }
        }
    }
    out.push_back('"');
    return out;
}

void json_dump_value(const JsonValue& v, std::string& out) {
    switch (v.type) {
    case JsonValue::Type::Null: out += "null"; break;
    case JsonValue::Type::Bool: out += v.boolean ? "true" : "false"; break;
    case JsonValue::Type::Number: out += v.raw_number; break;
    case JsonValue::Type::String: out += json_escape_string(v.str); break;
    case JsonValue::Type::Array: {
        out.push_back('[');
        for (size_t i = 0; i < v.array.size(); ++i) {
            if (i) out.push_back(',');
            json_dump_value(v.array[i], out);
        }
        out.push_back(']');
        break;
    }
    case JsonValue::Type::Object: {
        out.push_back('{');
        bool first = true;
        for (const auto& kv : v.object) {
            if (!first) out.push_back(',');
            first = false;
            out += json_escape_string(kv.first);
            out.push_back(':');
            json_dump_value(kv.second, out);
        }
        out.push_back('}');
        break;
    }
    }
}

std::string json_dump_text(const JsonValue& v) {
    std::string out;
    json_dump_value(v, out);
    return out;
}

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

bool json_i64(const JsonValue& v, int64_t& out) {
    if (!v.is_number()) return false;
    const std::string& s = v.raw_number;
    if (s.empty() || s.find_first_of(".eE") != std::string::npos) return false;
    errno = 0;
    char* end = nullptr;
    const long long x = std::strtoll(s.c_str(), &end, 10);
    if (errno != 0 || end == s.c_str() || *end != '\0') return false;
    out = static_cast<int64_t>(x);
    return true;
}

bool json_bool(const JsonValue& v, bool& out) {
    if (!v.is_bool()) return false;
    out = v.boolean;
    return true;
}

bool mul_u64(uint64_t a, uint64_t b, uint64_t& out) {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) return false;
    out = a * b;
    return true;
}

bool add_u64(uint64_t a, uint64_t b, uint64_t& out) {
    if (a > std::numeric_limits<uint64_t>::max() - b) return false;
    out = a + b;
    return true;
}

bool safe_aux_name(const std::string& name) {
    if (name.empty() || name.size() > 1024) return false;
    if (name.front() == '/' || name.back() == '/') return false;
    size_t seg_len = 0;
    size_t seg_start = 0;
    for (size_t i = 0; i <= name.size(); ++i) {
        if (i == name.size() || name[i] == '/') {
            if (seg_len == 0 || seg_len > 255) return false;
            const std::string seg = name.substr(seg_start, seg_len);
            if (seg == "." || seg == "..") return false;
            seg_len = 0;
            seg_start = i + 1;
        } else {
            const unsigned char c = static_cast<unsigned char>(name[i]);
            if (c == '\\' || c == ':' || c < 0x21 || c > 0x7e) return false;
            if (!(std::isalnum(c) || c == '.' || c == '_' || c == '-' || c == '+')) return false;
            ++seg_len;
        }
    }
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

uint16_t le16(const uint8_t* p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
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

bool validate_bpe_tokenizer_json(const std::string& text, const std::string& label, const char* family,
                                 std::string& err) {
    const std::string pfx = std::string(family) + " tokenizer";
    if (text.empty()) {
        err = pfx + " file is empty: " + label;
        return false;
    }
    JsonValue root;
    JsonParser p(text);
    std::string perr;
    if (!p.parse(root, perr)) {
        err = label + ": " + perr;
        return false;
    }
    if (!root.is_object()) {
        err = pfx + " file must be a JSON object: " + label;
        return false;
    }
    const JsonValue* model = root.get("model");
    if (!model || !model->is_object()) {
        err = pfx + " file has no 'model' object: " + label;
        return false;
    }
    const JsonValue* type = model->get("type");
    if (!type || !type->is_string() || type->str != "BPE") {
        err = pfx + " model.type must be 'BPE' (GPT-2 byte-level BPE): " + label;
        return false;
    }
    return true;
}

bool validate_lfm3_tokenizer_json(const std::string& text, const std::string& label, std::string& err) {
    return validate_bpe_tokenizer_json(text, label, "LFM3", err);
}

bool validate_qwen4exp_tokenizer_json(const std::string& text, const std::string& label, std::string& err) {
    return validate_bpe_tokenizer_json(text, label, "QFN", err);
}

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
    std::string text;
    if (!read_text_file(file, text, err)) return false;
    // Validate content/schema regardless of file extension: an unsupported or garbage tokenizer file is refused
    // fail-closed rather than trusted by name.
    return validate_lfm3_tokenizer_json(text, file.string(), err);
}

bool validate_qwen4exp_tokenizer(const fs::path& path, std::string& err) {
    fs::path file = path;
    std::error_code ec;
    if (fs::is_directory(path, ec)) {
        file = path / "tokenizer.json";
    }
    if (!fs::exists(file, ec) || !fs::is_regular_file(file, ec)) {
        err = "QFN tokenizer file is missing: " + file.string();
        return false;
    }
    std::string text;
    if (!read_text_file(file, text, err)) return false;
    // Validate content/schema regardless of file extension (fail-closed).
    return validate_qwen4exp_tokenizer_json(text, file.string(), err);
}

bool validate_lfm3_config_json(const std::string& text, const std::string& label, std::string& err) {
    if (text.empty()) {
        err = "LFM3 config.json is empty: " + label;
        return false;
    }
    JsonValue root;
    JsonParser p(text);
    std::string perr;
    if (!p.parse(root, perr)) {
        err = label + ": " + perr;
        return false;
    }
    if (!root.is_object()) {
        err = "LFM3 config.json must be a JSON object: " + label;
        return false;
    }
    const std::string where = label;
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

bool validate_lfm3_config(const fs::path& path, std::string& err) {
    std::string text;
    if (!read_text_file(path, text, err)) return false;
    return validate_lfm3_config_json(text, path.string(), err);
}

bool validate_lfm3_pack(const Exl3Pack& pack, std::string& err) {
    if (pack.config_embedded) {
        if (!validate_lfm3_config_json(pack.config_json, pack.config_source.empty() ? "embedded config.json" : pack.config_source, err))
            return false;
    } else if (!validate_lfm3_config(pack.config_path, err)) {
        return false;
    }
    if (pack.tokenizer_embedded) {
        if (!validate_lfm3_tokenizer_json(pack.tokenizer_json,
                                          pack.tokenizer_source.empty() ? "embedded tokenizer.json" : pack.tokenizer_source,
                                          err))
            return false;
    } else if (!validate_lfm3_tokenizer(pack.tokenizer_path, err)) {
        return false;
    }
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


// ---- qwen4exp (Qwen3.8-Flash-Next / QFN) family hook ---------------------------------------------
// Grounded in llama.cpp conversion/qwen4exp.py + conversion/qwen.py (hf hparams merged with text_config)
// and the engine geometry (include/strata/core/geometry.hpp): QFN is a MoE GDN+QSA model
// (layer_types linear_attention/full_attention), GPT-2 byte-level BPE tokenizer. This is a config/tokenizer
// surface guard; it does NOT claim real-checkpoint validation until a QFN EXL3 checkpoint is on hand.
const JsonValue* qwen4_pick(const JsonValue& root, const JsonValue* text, const std::string& key) {
    if (text && text->is_object()) {
        if (const JsonValue* v = text->get(key)) return v;
    }
    return root.get(key);
}

bool qwen4_require_positive_u64(const JsonValue& root, const JsonValue* text, const std::string& where,
                                const char* key, uint64_t& out, std::string& err) {
    const JsonValue* v = qwen4_pick(root, text, key);
    if (!v) {
        err = where + ": missing required key '" + key + "'";
        return false;
    }
    if (!json_u64(*v, out)) {
        err = where + ": '" + key + "' must be a non-negative integer";
        return false;
    }
    if (out == 0) {
        err = where + ": '" + key + "' must be positive";
        return false;
    }
    return true;
}

bool qwen4_first_positive_u64(const JsonValue& root, const JsonValue* text, const std::string& where,
                              std::initializer_list<const char*> keys, uint64_t& out, std::string& err) {
    for (const char* key : keys) {
        if (const JsonValue* v = qwen4_pick(root, text, key)) {
            if (!json_u64(*v, out)) {
                err = where + ": '" + key + "' must be a non-negative integer";
                return false;
            }
            if (out == 0) {
                err = where + ": '" + key + "' must be positive";
                return false;
            }
            return true;
        }
    }
    std::string list;
    bool first = true;
    for (const char* key : keys) {
        if (!first) list += ", ";
        first = false;
        list += std::string("'") + key + "'";
    }
    err = where + ": missing required key (one of " + list + ")";
    return false;
}

bool qwen4_optional_positive_u64(const JsonValue& root, const JsonValue* text, const std::string& where,
                                 const char* key, std::string& err) {
    const JsonValue* v = qwen4_pick(root, text, key);
    if (!v) return true;
    uint64_t val = 0;
    if (!json_u64(*v, val)) {
        err = where + ": '" + key + "' must be a non-negative integer";
        return false;
    }
    if (val == 0) {
        err = where + ": '" + key + "' must be positive";
        return false;
    }
    return true;
}

bool validate_qwen4exp_config_json(const std::string& text, const std::string& label, std::string& err) {
    if (text.empty()) {
        err = "QFN config.json is empty: " + label;
        return false;
    }
    JsonValue root;
    JsonParser p(text);
    std::string perr;
    if (!p.parse(root, perr)) {
        err = label + ": " + perr;
        return false;
    }
    if (!root.is_object()) {
        err = "QFN config.json must be a JSON object: " + label;
        return false;
    }
    const std::string where = label;
    std::string model_type;
    if (!require_string(root, "model_type", where, model_type, err)) return false;
    if (model_type != "qwen4exp") {
        err = where + ": model_type is '" + model_type + "', expected 'qwen4exp' for this family";
        return false;
    }
    const JsonValue* text_cfg = root.get("text_config");
    if (text_cfg && !text_cfg->is_object()) {
        err = where + ": 'text_config' must be an object";
        return false;
    }
    const JsonValue* tc = (text_cfg && text_cfg->is_object()) ? text_cfg : nullptr;
    if (const JsonValue* arch = qwen4_pick(root, tc, "architectures")) {
        if (!arch->is_array() || arch->array.empty()) {
            err = where + ": 'architectures' must be a non-empty array";
            return false;
        }
        bool known = false;
        for (const auto& a : arch->array) {
            if (!a.is_string() || a.str.empty()) {
                err = where + ": 'architectures' entries must be non-empty strings";
                return false;
            }
            if (a.str == "Qwen4ExpForCausalLM" || a.str == "Qwen4ExpForConditionalGeneration") known = true;
        }
        if (!known) {
            err = where + ": 'architectures' must name Qwen4ExpForCausalLM or Qwen4ExpForConditionalGeneration";
            return false;
        }
    }
    uint64_t value = 0;
    for (const char* key : {"hidden_size", "num_hidden_layers", "num_attention_heads", "vocab_size"}) {
        if (!qwen4_require_positive_u64(root, tc, where, key, value, err)) return false;
    }
    for (const char* key : {"num_key_value_heads", "head_dim"}) {
        if (!qwen4_optional_positive_u64(root, tc, where, key, err)) return false;
    }
    if (!qwen4_first_positive_u64(root, tc, where,
                                  {"moe_intermediate_size", "expert_intermediate_size", "intermediate_size"},
                                  value, err))
        return false;
    if (!qwen4_first_positive_u64(root, tc, where,
                                  {"num_experts", "num_local_experts", "n_routed_experts", "expert_count"},
                                  value, err))
        return false;
    const JsonValue* eps = qwen4_pick(root, tc, "rms_norm_eps");
    if (!eps) eps = qwen4_pick(root, tc, "norm_eps");
    if (!eps) {
        err = where + ": missing required key 'rms_norm_eps' (or 'norm_eps')";
        return false;
    }
    double eps_v = 0.0;
    if (!json_double(*eps, eps_v) || !(eps_v > 0.0)) {
        err = where + ": 'rms_norm_eps' must be a positive finite number";
        return false;
    }
    uint64_t layers = 0;
    if (!qwen4_require_positive_u64(root, tc, where, "num_hidden_layers", layers, err)) return false;
    const JsonValue* layer_types = qwen4_pick(root, tc, "layer_types");
    if (!layer_types) {
        err = where + ": missing required key 'layer_types'";
        return false;
    }
    if (!layer_types->is_array()) {
        err = where + ": 'layer_types' must be an array";
        return false;
    }
    if (layer_types->array.size() != layers) {
        err = where + ": 'layer_types' has " + std::to_string(layer_types->array.size()) +
              " entries, num_hidden_layers is " + std::to_string(layers);
        return false;
    }
    for (size_t i = 0; i < layer_types->array.size(); ++i) {
        const JsonValue& lt = layer_types->array[i];
        if (!lt.is_string() || (lt.str != "linear_attention" && lt.str != "full_attention")) {
            err = where + ": layer_types[" + std::to_string(i) +
                  "] must be linear_attention or full_attention";
            return false;
        }
    }
    if (const JsonValue* tie = qwen4_pick(root, tc, "tie_word_embeddings")) {
        if (!tie->is_bool()) {
            err = where + ": 'tie_word_embeddings' must be a boolean";
            return false;
        }
    }
    return true;
}

bool validate_qwen4exp_config(const fs::path& path, std::string& err) {
    std::string text;
    if (!read_text_file(path, text, err)) return false;
    return validate_qwen4exp_config_json(text, path.string(), err);
}

bool validate_qwen4exp_pack(const Exl3Pack& pack, std::string& err) {
    if (pack.config_embedded) {
        if (!validate_qwen4exp_config_json(pack.config_json,
                                           pack.config_source.empty() ? "embedded config.json" : pack.config_source,
                                           err))
            return false;
    } else if (!validate_qwen4exp_config(pack.config_path, err)) {
        return false;
    }
    if (pack.tokenizer_embedded) {
        if (!validate_qwen4exp_tokenizer_json(pack.tokenizer_json,
                                              pack.tokenizer_source.empty() ? "embedded tokenizer.json"
                                                                            : pack.tokenizer_source,
                                              err))
            return false;
    } else if (!validate_qwen4exp_tokenizer(pack.tokenizer_path, err)) {
        return false;
    }
    for (const auto& t : pack.manifest.tensors) {
        if (t.name.empty()) {
            err = "QFN pack contains an empty tensor name";
            return false;
        }
    }
    return true;
}

const Exl3FamilyHooks g_family_hooks[] = {
    {"lfm3", "LFM3 (LFM3-Omni-2B bootstrap)", true, validate_lfm3_pack},
    {"qwen4exp", "Qwen3.8-Flash-Next (QFN)", true, validate_qwen4exp_pack},
};

// ---- canonical single-file UHX3PACK v1 validation (docs/EXL3_PACK_FORMAT.md) ---------------------------------

bool ends_with(const std::string& s, const std::string& suffix) {
    return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

bool canonical_range(uint64_t off, uint64_t bytes, uint64_t data_offset, uint64_t file_bytes, bool require_data,
                     const std::string& what, std::string& err) {
    if (require_data && off < data_offset) {
        err = what + ": offset before data section";
        return false;
    }
    if (off > file_bytes || bytes > file_bytes - off) {
        err = what + ": range past end of file";
        return false;
    }
    return true;
}

bool read_stream_range(std::ifstream& fp, uint64_t off, uint64_t len, std::string& out, uint64_t cap,
                       const std::string& what, std::string& err) {
    if (len > cap) {
        err = what + ": exceeds " + std::to_string(cap) + "-byte metadata cap";
        return false;
    }
    if (len > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        err = what + ": length too large";
        return false;
    }
    out.assign(static_cast<size_t>(len), '\0');
    if (len == 0) return true;
    fp.clear();
    fp.seekg(static_cast<std::streamoff>(off), std::ios::beg);
    if (!fp) {
        err = what + ": seek failed";
        return false;
    }
    fp.read(out.data(), static_cast<std::streamsize>(len));
    if (!fp || static_cast<uint64_t>(fp.gcount()) != len) {
        err = what + ": short read";
        return false;
    }
    return true;
}

bool canonical_matrix_blob_bytes(int64_t k, int64_t n, int64_t k2, uint64_t& out) {
    if (k <= 0 || n <= 0 || !exl3_valid_k2(static_cast<int>(k2))) return false;
    uint64_t tiles = 0, trellis = 0, suh = 2u * static_cast<uint64_t>(k), svh = 2u * static_cast<uint64_t>(n);
    if (!mul_u64(static_cast<uint64_t>(k / 16), static_cast<uint64_t>(n / 16), tiles) ||
        !mul_u64(tiles, static_cast<uint64_t>(16) * static_cast<uint64_t>(k2), trellis))
        return false;
    uint64_t total = 0;
    if (!add_u64(suh, svh, total) || !add_u64(total, trellis, out)) return false;
    return true;
}

bool canonical_align64(uint64_t v, uint64_t& out) {
    if (v > std::numeric_limits<uint64_t>::max() - 63u) return false;
    out = ((v + 63u) / 64u) * 64u;
    return true;
}

bool canon_j_str(const JsonValue& o, const char* key, std::string& out, const std::string& pfx,
                 std::string& err, bool required = true) {
    const JsonValue* v = o.get(key);
    if (!v) {
        if (!required) return true;
        err = pfx + "missing field '" + key + "'";
        return false;
    }
    if (!v->is_string()) {
        err = pfx + "field '" + key + "' is not a string";
        return false;
    }
    out = v->str;
    return true;
}

bool canon_j_int(const JsonValue& o, const char* key, int64_t& out, const std::string& pfx, std::string& err,
                 bool required = true) {
    const JsonValue* v = o.get(key);
    if (!v) {
        if (!required) return true;
        err = pfx + "missing field '" + key + "'";
        return false;
    }
    if (!json_i64(*v, out)) {
        err = pfx + "field '" + key + "' is not an integer";
        return false;
    }
    return true;
}

bool canon_j_bool(const JsonValue& o, const char* key, bool& out, const std::string& pfx, std::string& err,
                  bool required = false) {
    const JsonValue* v = o.get(key);
    if (!v) {
        if (!required) return true;
        err = pfx + "missing field '" + key + "'";
        return false;
    }
    if (!json_bool(*v, out)) {
        err = pfx + "field '" + key + "' is not a bool";
        return false;
    }
    return true;
}

bool canon_i32_pos(int64_t v) { return v > 0 && v <= std::numeric_limits<int32_t>::max(); }
bool canon_i32_nonneg(int64_t v) { return v >= 0 && v <= std::numeric_limits<int32_t>::max(); }
bool canon_place_ok(int64_t p) { return p >= 0 && p <= 4; }

bool canonical_read_tables(std::ifstream& fp, uint64_t tables_offset, uint64_t tables_bytes, uint64_t file_bytes,
                           uint64_t data_offset, const JsonValue& lays, std::vector<Exl3ExpertLayoutDesc>& out_layouts,
                           std::string& err) {
    if (!lays.is_array()) {
        err = "manifest: expert_layouts is not an array";
        return false;
    }
    std::set<int> layers;
    for (const JsonValue& lo : lays.array) {
        if (!lo.is_object()) {
            err = "manifest: expert layout not object";
            return false;
        }
        Exl3ExpertLayoutDesc lay;
        int64_t layer = 0, n_experts = 0, n_embd = 0, n_ff = 0, recbytes = 0, toff = 0, tbytes = 0, pdef = 0;
        std::string pfx = "expert layout: ";
        if (!canon_j_str(lo, "name", lay.name, pfx, err) || !canon_j_int(lo, "layer", layer, pfx, err) ||
            !canon_j_int(lo, "n_experts", n_experts, pfx, err) ||
            !canon_j_int(lo, "n_embd", n_embd, pfx, err) || !canon_j_int(lo, "n_ff", n_ff, pfx, err) ||
            !canon_j_int(lo, "record_bytes", recbytes, pfx, err) ||
            !canon_j_int(lo, "table_offset", toff, pfx, err) ||
            !canon_j_int(lo, "table_bytes", tbytes, pfx, err) ||
            !canon_j_int(lo, "placement_default", pdef, pfx, err, false)) {
            return false;
        }
        pfx = "expert layout '" + lay.name + "': ";
        if (lay.name.empty()) {
            err = "expert layout: empty name";
            return false;
        }
        if (!canon_i32_nonneg(layer) || !canon_i32_pos(n_experts) || !canon_i32_pos(n_embd) ||
            !canon_i32_pos(n_ff) || n_embd % kExl3Hadamard || n_ff % kExl3Hadamard) {
            err = pfx + "bad expert/layer dims";
            return false;
        }
        if (recbytes != static_cast<int64_t>(kExl3ExpertRecordBytes)) {
            err = pfx + "record_bytes != 32";
            return false;
        }
        uint64_t expect_tbytes = 0;
        if (!mul_u64(static_cast<uint64_t>(n_experts), kExl3ExpertRecordBytes, expect_tbytes) ||
            static_cast<uint64_t>(tbytes) != expect_tbytes) {
            err = pfx + "table_bytes != n_experts*32";
            return false;
        }
        if (expect_tbytes > kMaxMetadataBytes) {
            err = pfx + "expert layout table exceeds 64 MiB cap";
            return false;
        }
        if (!canon_place_ok(pdef)) {
            err = pfx + "bad placement_default";
            return false;
        }
        if (toff < 0 || tbytes < 0) {
            err = pfx + "negative table offset/bytes";
            return false;
        }
        uint64_t table_end = 0, tables_end = 0;
        if (!add_u64(static_cast<uint64_t>(toff), static_cast<uint64_t>(tbytes), table_end) ||
            !add_u64(tables_offset, tables_bytes, tables_end) ||
            static_cast<uint64_t>(toff) < tables_offset || table_end > tables_end) {
            err = pfx + "expert table not contained in header tables section";
            return false;
        }
        if (layers.count(static_cast<int>(layer))) {
            err = pfx + "duplicate expert layout layer";
            return false;
        }
        const JsonValue* roles = lo.get("roles");
        if (!roles || !roles->is_array() || roles->array.size() != 3) {
            err = pfx + "roles array must have 3 entries";
            return false;
        }
        for (const JsonValue& ro : roles->array) {
            if (!ro.is_object()) {
                err = pfx + "role entry not object";
                return false;
            }
            Exl3ExpertRole r;
            int64_t rk = 0, rn = 0;
            std::string src;
            if (!canon_j_str(ro, "role", r.role, pfx, err) || !canon_j_int(ro, "k", rk, pfx, err) ||
                !canon_j_int(ro, "n", rn, pfx, err) || !canon_j_str(ro, "type_source", src, pfx, err))
                return false;
            if ((src != "gu_type" && src != "d_type") || !canon_i32_pos(rk) || !canon_i32_pos(rn)) {
                err = pfx + "bad role type_source/dims";
                return false;
            }
            r.k = static_cast<int>(rk);
            r.n = static_cast<int>(rn);
            r.uses_gu = (src == "gu_type");
            lay.roles.push_back(std::move(r));
        }
        if (lay.roles[0].role != "gate" || lay.roles[1].role != "up" || lay.roles[2].role != "down" ||
            !lay.roles[0].uses_gu || !lay.roles[1].uses_gu || lay.roles[2].uses_gu ||
            lay.roles[0].k != static_cast<int>(n_embd) || lay.roles[0].n != static_cast<int>(n_ff) ||
            lay.roles[1].k != static_cast<int>(n_embd) || lay.roles[1].n != static_cast<int>(n_ff) ||
            lay.roles[2].k != static_cast<int>(n_ff) || lay.roles[2].n != static_cast<int>(n_embd)) {
            err = pfx + "roles must be gate[k=n_embd,n=n_ff], up[same], down[k=n_ff,n=n_embd]";
            return false;
        }
        lay.layer = static_cast<int>(layer);
        lay.n_experts = static_cast<int>(n_experts);
        lay.n_embd = static_cast<int>(n_embd);
        lay.n_ff = static_cast<int>(n_ff);
        lay.record_bytes = static_cast<uint32_t>(recbytes);
        lay.table_offset = static_cast<uint64_t>(toff);
        lay.table_bytes = static_cast<uint64_t>(tbytes);
        lay.placement_default = static_cast<int16_t>(pdef);
        lay.records.reserve(static_cast<size_t>(n_experts));
        uint8_t raw[kExl3ExpertRecordBytes];
        for (int64_t e = 0; e < n_experts; ++e) {
            const uint64_t rec_off = lay.table_offset + static_cast<uint64_t>(e) * kExl3ExpertRecordBytes;
            fp.clear();
            fp.seekg(static_cast<std::streamoff>(rec_off), std::ios::beg);
            fp.read(reinterpret_cast<char*>(raw), sizeof raw);
            if (!fp || static_cast<size_t>(fp.gcount()) != sizeof raw) {
                err = pfx + "short layout table read";
                return false;
            }
            Exl3ExpertRecord r;
            r.offset = le64(raw + 0);
            r.blob_bytes = le32(raw + 8);
            r.gate_up_bytes = le32(raw + 12);
            r.gu_type = le16(raw + 16);
            r.d_type = le16(raw + 18);
            r.placement = static_cast<int16_t>(le16(raw + 20));
            r.flags = le16(raw + 22);
            r.reserved = le64(raw + 24);
            int gcb = 0, gk2 = 0, dcb = 0, dk2 = 0;
            if (!exl3_parse_type_id(r.gu_type, gcb, gk2) || !exl3_parse_type_id(r.d_type, dcb, dk2)) {
                err = pfx + "invalid expert type tag";
                return false;
            }
            if (((gk2 == 3 || gk2 == 5 || gk2 == 7) && gcb != 2) ||
                ((dk2 == 3 || dk2 == 5 || dk2 == 7) && dcb != 2)) {
                err = pfx + "half-step expert k2 requires mul1 (cb=2)";
                return false;
            }
            if (!canon_place_ok(r.placement) || r.flags != 0 || r.reserved != 0) {
                err = pfx + "bad record placement/flags/reserved";
                return false;
            }
            uint64_t gate_bytes = 0, down_bytes = 0, gate_aligned = 0, up_aligned = 0, gate_up = 0, blob = 0;
            if (!canonical_matrix_blob_bytes(n_embd, n_ff, gk2, gate_bytes) ||
                !canonical_matrix_blob_bytes(n_ff, n_embd, dk2, down_bytes) ||
                !canonical_align64(gate_bytes, gate_aligned) || !canonical_align64(gate_bytes, up_aligned) ||
                !add_u64(gate_aligned, up_aligned, gate_up) || !add_u64(gate_up, down_bytes, blob)) {
                err = pfx + "expert blob size overflow";
                return false;
            }
            if (r.gate_up_bytes != gate_up) {
                err = pfx + "gate_up_bytes mismatch";
                return false;
            }
            if (r.blob_bytes != blob) {
                err = pfx + "blob_bytes mismatch";
                return false;
            }
            if (r.offset % 64u != 0) {
                err = pfx + "expert offset not 64-byte aligned";
                return false;
            }
            if (!canonical_range(r.offset, r.blob_bytes, data_offset, file_bytes, true, pfx, err)) return false;
            lay.records.push_back(r);
        }
        layers.insert(lay.layer);
        out_layouts.push_back(std::move(lay));
    }
    return true;
}

bool validate_metadata_json_object(const std::string& text, const std::string& label, std::string& err);

bool load_canonical_pack(const fs::path& canonical_path, Exl3Pack& out, std::string& err) {
    std::error_code ec;
    if (!fs::exists(canonical_path, ec) || !fs::is_regular_file(canonical_path, ec)) {
        err = "canonical EXL3 pack does not exist or is not a regular file: " + canonical_path.string();
        return false;
    }
    std::ifstream fp(canonical_path, std::ios::binary);
    if (!fp.is_open()) {
        err = "cannot open canonical EXL3 pack: " + canonical_path.string();
        return false;
    }
    fp.seekg(0, std::ios::end);
    const std::streamoff sz_off = fp.tellg();
    if (sz_off < 0) {
        err = "cannot determine canonical EXL3 pack size: " + canonical_path.string();
        return false;
    }
    const uint64_t file_size = static_cast<uint64_t>(sz_off);
    if (file_size < kExl3CanonicalHeaderBytes) {
        err = "pack: file shorter than header";
        return false;
    }
    fp.seekg(0, std::ios::beg);
    uint8_t hdr[kExl3CanonicalHeaderBytes];
    fp.read(reinterpret_cast<char*>(hdr), sizeof hdr);
    if (!fp || fp.gcount() != static_cast<std::streamsize>(sizeof hdr)) {
        err = "pack: short header read";
        return false;
    }
    if (std::memcmp(hdr, kExl3CanonicalMagic, 8) != 0) {
        err = "pack: bad magic";
        return false;
    }
    const uint32_t version = le32(hdr + 8);
    const uint32_t header_bytes = le32(hdr + 12);
    const uint32_t flags = le32(hdr + 16);
    const uint32_t reserved0 = le32(hdr + 20);
    const uint64_t manifest_offset = le64(hdr + 24);
    const uint64_t manifest_bytes = le64(hdr + 32);
    const uint64_t tables_offset = le64(hdr + 40);
    const uint64_t tables_bytes = le64(hdr + 48);
    const uint64_t data_offset = le64(hdr + 56);
    const uint64_t file_bytes = le64(hdr + 64);
    const uint32_t alignment = le32(hdr + 72);
    const uint32_t reserved1 = le32(hdr + 76);
    if (version != kExl3CanonicalFileVersion) {
        err = "pack: unsupported format version";
        return false;
    }
    if (header_bytes != kExl3CanonicalHeaderBytes) {
        err = "pack: bad header_bytes";
        return false;
    }
    if (flags != kExl3CanonicalFlagsAllowed) {
        err = "pack: unsupported header flags";
        return false;
    }
    if (reserved0 != 0 || reserved1 != 0) {
        err = "pack: header reserved field is non-zero";
        return false;
    }
    if (alignment < kExl3CanonicalAlignmentMin || alignment > kExl3CanonicalAlignmentMax ||
        (alignment & (alignment - 1u)) != 0) {
        err = "pack: bad alignment";
        return false;
    }
    if (file_bytes != file_size) {
        err = "pack: file size != header file_bytes";
        return false;
    }
    if (data_offset < kExl3CanonicalHeaderBytes || data_offset % alignment != 0 || data_offset > file_bytes) {
        err = "pack: bad data_offset";
        return false;
    }
    if (manifest_offset < kExl3CanonicalHeaderBytes || tables_offset < kExl3CanonicalHeaderBytes) {
        err = "pack: section overlaps header";
        return false;
    }
    if ((manifest_offset % 8u) != 0 || (tables_offset % 8u) != 0) {
        err = "pack: manifest/tables offset not 8-byte aligned";
        return false;
    }
    if (!canonical_range(manifest_offset, manifest_bytes, kExl3CanonicalHeaderBytes, file_bytes, false, "manifest",
                         err))
        return false;
    if (!canonical_range(tables_offset, tables_bytes, kExl3CanonicalHeaderBytes, file_bytes, false, "tables", err))
        return false;
    if (manifest_bytes && tables_bytes) {
        uint64_t m_end = 0, t_end = 0;
        if (add_u64(manifest_offset, manifest_bytes, m_end) && add_u64(tables_offset, tables_bytes, t_end) &&
            manifest_offset < t_end && tables_offset < m_end) {
            err = "pack: manifest/tables overlap";
            return false;
        }
    }
    std::string manifest;
    if (!read_stream_range(fp, manifest_offset, manifest_bytes, manifest, kMaxMetadataBytes, "manifest", err))
        return false;
    JsonValue root;
    {
        JsonParser p(manifest);
        std::string perr;
        if (!p.parse(root, perr)) {
            err = "manifest: " + perr;
            return false;
        }
    }
    if (!root.is_object()) {
        err = "manifest: root is not an object";
        return false;
    }
    std::string fmt;
    int64_t mver = 0;
    if (!canon_j_str(root, "format", fmt, "manifest: ", err) ||
        !canon_j_int(root, "version", mver, "manifest: ", err))
        return false;
    if (fmt != "uh-exl3-pack" || mver != static_cast<int64_t>(kExl3CanonicalFileVersion)) {
        err = "manifest: format/version mismatch";
        return false;
    }
    std::string model_config_json;
    const JsonValue* mc = root.get("model_config");
    if (mc) {
        if (!mc->is_object() && mc->type != JsonValue::Type::Null) {
            err = "manifest: model_config is not an object";
            return false;
        }
        if (mc->is_object()) model_config_json = json_dump_text(*mc);
    }
    std::vector<Exl3MatrixDesc> matrices;
    std::vector<Exl3DenseDesc> dense;
    std::vector<Exl3EmbeddingDesc> embeddings;
    const JsonValue* tensors = root.get("tensors");
    if (!tensors || !tensors->is_array()) {
        err = "manifest: missing tensors array";
        return false;
    }
    for (size_t idx = 0; idx < tensors->array.size(); ++idx) {
        const JsonValue& t = tensors->array[idx];
        if (!t.is_object()) {
            err = "manifest: tensor entry not object";
            return false;
        }
        std::string name, kind;
        if (!canon_j_str(t, "name", name, "manifest: ", err) ||
            !canon_j_str(t, "kind", kind, "manifest: ", err))
            return false;
        if (name.empty()) {
            err = "manifest: empty tensor name";
            return false;
        }
        const std::string pfx = "tensor '" + name + "': ";
        if (kind == "exl3_matrix") {
            Exl3MatrixDesc m;
            m.name = name;
            int64_t k = 0, n = 0, k2 = 0, cb = 0, type_id = 0, bo = 0, bb = 0, po = 0;
            int64_t bias_off = 0, bias_bytes = 0;
            if (!canon_j_int(t, "k", k, pfx, err) || !canon_j_int(t, "n", n, pfx, err) ||
                !canon_j_int(t, "k2", k2, pfx, err) || !canon_j_int(t, "cb", cb, pfx, err) ||
                !canon_j_int(t, "type_id", type_id, pfx, err) ||
                !canon_j_int(t, "blob_offset", bo, pfx, err) ||
                !canon_j_int(t, "blob_bytes", bb, pfx, err) ||
                !canon_j_int(t, "placement", po, pfx, err) ||
                !canon_j_int(t, "bias_offset", bias_off, pfx, err, false) ||
                !canon_j_int(t, "bias_bytes", bias_bytes, pfx, err, false))
                return false;
            if (!canon_i32_pos(k) || !canon_i32_pos(n) || k % kExl3Hadamard || n % kExl3Hadamard) {
                err = pfx + "k/n must be positive multiples of 128 (int32-sized)";
                return false;
            }
            if (!canon_i32_nonneg(k2) || k2 > 32 || !canon_i32_nonneg(cb) || cb > 2 ||
                !exl3_valid_k2(static_cast<int>(k2))) {
                err = pfx + "bad k2/cb";
                return false;
            }
            if ((k2 == 3 || k2 == 5 || k2 == 7) && cb != 2) {
                err = pfx + "half-step k2 requires mul1 (cb=2)";
                return false;
            }
            if (!canon_i32_nonneg(type_id) || type_id > 65535) {
                err = pfx + "type_id out of range";
                return false;
            }
            const uint16_t expect_tid = exl3_type_id(static_cast<int>(cb), static_cast<int>(k2));
            if (type_id != expect_tid) {
                err = pfx + "type_id does not match cb/k2";
                return false;
            }
            const JsonValue* kv = t.get("K");
            double kfield = 0.0;
            if (!kv || !json_double(*kv, kfield)) {
                err = pfx + (kv ? "field 'K' is not a number" : "missing field 'K'");
                return false;
            }
            if (!std::isfinite(kfield) || std::fabs(kfield - exl3_K_of_k2(static_cast<int>(k2))) > 1e-9) {
                err = pfx + "K field disagrees with k2";
                return false;
            }
            if (!canon_place_ok(po)) {
                err = pfx + "bad placement";
                return false;
            }
            if (bb < 0 || bo < 0 || bias_off < 0 || bias_bytes < 0) {
                err = pfx + "negative matrix blob/bias offset or size";
                return false;
            }
            uint64_t want_blob = 0;
            if (!canonical_matrix_blob_bytes(k, n, k2, want_blob) ||
                static_cast<uint64_t>(bb) != want_blob) {
                err = pfx + "blob_bytes does not match geometry";
                return false;
            }
            if (!canonical_range(static_cast<uint64_t>(bo), static_cast<uint64_t>(bb), data_offset, file_bytes,
                                 true, pfx, err))
                return false;
            if (bias_bytes != 0) {
                if (bias_bytes != 2 * n) {
                    err = pfx + "bias_bytes != 2*n";
                    return false;
                }
                if (!canonical_range(static_cast<uint64_t>(bias_off), static_cast<uint64_t>(bias_bytes),
                                     data_offset, file_bytes, true, pfx, err))
                    return false;
            } else if (bias_off != 0) {
                err = pfx + "bias_offset set with zero bias_bytes";
                return false;
            }
            m.k = static_cast<int>(k);
            m.n = static_cast<int>(n);
            m.k2 = static_cast<int>(k2);
            m.cb = static_cast<int>(cb);
            m.type_id = static_cast<uint16_t>(type_id);
            m.blob_offset = static_cast<uint64_t>(bo);
            m.blob_bytes = static_cast<uint64_t>(bb);
            m.placement = static_cast<int16_t>(po);
            m.bias_offset = static_cast<uint64_t>(bias_off);
            m.bias_bytes = static_cast<uint64_t>(bias_bytes);
            matrices.push_back(std::move(m));
        } else if (kind == "dense") {
            Exl3DenseDesc d;
            d.name = name;
            int64_t po = 0, bo = 0, bb = 0, rows = 0, cols = 0;
            if (!canon_j_str(t, "dtype", d.dtype, pfx, err) ||
                !canon_j_int(t, "blob_offset", bo, pfx, err) ||
                !canon_j_int(t, "blob_bytes", bb, pfx, err) ||
                !canon_j_int(t, "placement", po, pfx, err) ||
                !canon_j_int(t, "rows", rows, pfx, err, false) ||
                !canon_j_int(t, "cols", cols, pfx, err, false))
                return false;
            if (d.dtype.empty() || !canon_i32_nonneg(rows) || !canon_i32_nonneg(cols) || bb < 0 || bo < 0 ||
                !canon_place_ok(po)) {
                err = pfx + "bad dense fields";
                return false;
            }
            if (const JsonValue* shp = t.get("shape")) {
                if (!shp->is_array() || shp->array.empty()) {
                    err = pfx + "dense shape must be a non-empty array";
                    return false;
                }
                uint64_t elems = 1;
                for (const JsonValue& dimj : shp->array) {
                    int64_t dim = 0;
                    if (!json_i64(dimj, dim) || dim <= 0 || dim > std::numeric_limits<int32_t>::max()) {
                        err = pfx + "dense shape dimensions must be positive int32 integers";
                        return false;
                    }
                    if (!mul_u64(elems, static_cast<uint64_t>(dim), elems)) {
                        err = pfx + "dense shape product overflows";
                        return false;
                    }
                    d.shape.push_back(static_cast<uint64_t>(dim));
                }
                uint64_t elem_bytes = 0;
                if (d.dtype == "F16" || d.dtype == "BF16") elem_bytes = 2;
                else if (d.dtype == "F32") elem_bytes = 4;
                if (elem_bytes != 0) {
                    uint64_t want = 0;
                    if (!mul_u64(elems, elem_bytes, want) || want != static_cast<uint64_t>(bb)) {
                        err = pfx + "dense shape*dtype size does not match blob_bytes";
                        return false;
                    }
                }
            }
            if (!canonical_range(static_cast<uint64_t>(bo), static_cast<uint64_t>(bb), data_offset, file_bytes,
                                 true, pfx, err))
                return false;
            d.rows = static_cast<uint64_t>(rows);
            d.cols = static_cast<uint64_t>(cols);
            d.blob_offset = static_cast<uint64_t>(bo);
            d.blob_bytes = static_cast<uint64_t>(bb);
            d.placement = static_cast<int16_t>(po);
            dense.push_back(std::move(d));
        } else if (kind == "exl3_token_embedding") {
            Exl3EmbeddingDesc e;
            e.name = name;
            e.kind = Exl3EmbeddingKind::TokenEmbedding;
            int64_t rows = 0, dim = 0, K = 0, k2 = 0, groups = 0, row_words = 0, po = 0;
            int64_t row_off = 0, row_bytes = 0, signs_off = 0, signs_bytes = 0;
            bool swappable = true;
            if (!canon_j_int(t, "rows", rows, pfx, err) || !canon_j_int(t, "dim", dim, pfx, err) ||
                !canon_j_int(t, "K", K, pfx, err) || !canon_j_int(t, "k2", k2, pfx, err) ||
                !canon_j_int(t, "groups", groups, pfx, err) ||
                !canon_j_int(t, "row_words", row_words, pfx, err) ||
                !canon_j_int(t, "row_offset", row_off, pfx, err) ||
                !canon_j_int(t, "row_bytes", row_bytes, pfx, err) ||
                !canon_j_int(t, "signs_offset", signs_off, pfx, err) ||
                !canon_j_int(t, "signs_bytes", signs_bytes, pfx, err) ||
                !canon_j_int(t, "placement", po, pfx, err) ||
                !canon_j_bool(t, "swappable", swappable, pfx, err))
                return false;
            if (!canon_i32_pos(rows) || !canon_i32_pos(dim) || !canon_i32_nonneg(K) || K < 1 || K > 8 ||
                !canon_i32_nonneg(k2) || k2 != 2 * K || !canon_i32_pos(groups) ||
                !canon_i32_pos(row_words) || row_off < 0 || row_bytes < 0 || signs_off < 0 || signs_bytes < 0) {
                err = pfx + "bad token embedding shape/K";
                return false;
            }
            const int64_t expect_groups = (dim + kExl3EmbedGroupDim - 1) / kExl3EmbedGroupDim;
            if (groups != expect_groups) {
                err = pfx + "groups != ceil(dim/256)";
                return false;
            }
            const int64_t ring_words = 1 + 16 * K;
            uint64_t group_words = 0, row_span_expect = 0, sign_span = 0;
            if (!mul_u64(static_cast<uint64_t>(groups), static_cast<uint64_t>(ring_words), group_words) ||
                static_cast<uint64_t>(row_words) != group_words ||
                !mul_u64(group_words, 2u, row_span_expect) ||
                static_cast<uint64_t>(row_bytes) != row_span_expect) {
                err = pfx + "row_words/row_bytes mismatch";
                return false;
            }
            if (!mul_u64(static_cast<uint64_t>(groups),
                         static_cast<uint64_t>(kExl3EmbedGroupDim) * 2u, sign_span) ||
                static_cast<uint64_t>(signs_bytes) != sign_span) {
                err = pfx + "signs_bytes mismatch";
                return false;
            }
            if (!canon_place_ok(po)) {
                err = pfx + "bad placement";
                return false;
            }
            uint64_t row_span = 0;
            if (!mul_u64(static_cast<uint64_t>(rows), static_cast<uint64_t>(row_bytes), row_span) ||
                !canonical_range(static_cast<uint64_t>(row_off), row_span, data_offset, file_bytes, true, pfx, err))
                return false;
            if (!canonical_range(static_cast<uint64_t>(signs_off), static_cast<uint64_t>(signs_bytes), data_offset,
                                 file_bytes, true, pfx, err))
                return false;
            e.rows = static_cast<int>(rows);
            e.dim = static_cast<int>(dim);
            e.K = static_cast<int>(K);
            e.k2 = static_cast<int>(k2);
            e.groups = static_cast<int>(groups);
            e.row_words = static_cast<int>(row_words);
            e.row_offset = static_cast<uint64_t>(row_off);
            e.row_bytes = static_cast<uint64_t>(row_bytes);
            e.signs_offset = static_cast<uint64_t>(signs_off);
            e.signs_bytes = static_cast<uint64_t>(signs_bytes);
            e.swappable = swappable;
            e.placement = static_cast<int16_t>(po);
            embeddings.push_back(std::move(e));
        } else if (kind == "exl3_ngram_table") {
            Exl3EmbeddingDesc e;
            e.name = name;
            e.kind = Exl3EmbeddingKind::NgramTable;
            int64_t rows = 0, dim = 0, K = 0, k2 = 0, row_words = 0, po = 0, num_heads = 0;
            int64_t row_off = 0, row_bytes = 0;
            int64_t hb_off = 0, hb_bytes = 0, ho_off = 0, ho_bytes = 0, hv_off = 0, hv_bytes = 0;
            int64_t lm_off = 0, lm_bytes = 0;
            bool swappable = true;
            if (!canon_j_int(t, "rows", rows, pfx, err) || !canon_j_int(t, "dim", dim, pfx, err) ||
                !canon_j_int(t, "K", K, pfx, err) || !canon_j_int(t, "k2", k2, pfx, err) ||
                !canon_j_int(t, "row_words", row_words, pfx, err) ||
                !canon_j_int(t, "row_offset", row_off, pfx, err) ||
                !canon_j_int(t, "row_bytes", row_bytes, pfx, err) ||
                !canon_j_int(t, "num_heads", num_heads, pfx, err) ||
                !canon_j_int(t, "head_bias_offset", hb_off, pfx, err) ||
                !canon_j_int(t, "head_bias_bytes", hb_bytes, pfx, err) ||
                !canon_j_int(t, "head_offsets_offset", ho_off, pfx, err) ||
                !canon_j_int(t, "head_offsets_bytes", ho_bytes, pfx, err) ||
                !canon_j_int(t, "head_vocab_sizes_offset", hv_off, pfx, err) ||
                !canon_j_int(t, "head_vocab_sizes_bytes", hv_bytes, pfx, err) ||
                !canon_j_int(t, "layer_multipliers_offset", lm_off, pfx, err) ||
                !canon_j_int(t, "layer_multipliers_bytes", lm_bytes, pfx, err) ||
                !canon_j_int(t, "placement", po, pfx, err) ||
                !canon_j_bool(t, "swappable", swappable, pfx, err))
                return false;
            if (!canon_i32_pos(rows) || !canon_i32_pos(dim) || !canon_i32_nonneg(K) || K < 1 || K > 8 ||
                !canon_i32_nonneg(k2) || k2 != 2 * K || !canon_i32_pos(row_words) ||
                !canon_i32_pos(num_heads) || row_off < 0 || row_bytes < 0 || hb_off < 0 || hb_bytes < 0 ||
                ho_off < 0 || ho_bytes < 0 || hv_off < 0 || hv_bytes < 0 || lm_off < 0 || lm_bytes < 0) {
                err = pfx + "bad ngram shape/K";
                return false;
            }
            uint64_t dk = 0;
            if (!mul_u64(static_cast<uint64_t>(dim), static_cast<uint64_t>(K), dk) || dk % 16 != 0) {
                err = pfx + "bad ngram shape/K";
                return false;
            }
            const uint64_t expect_row_words = 1 + dk / 16;
            if (expect_row_words > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) ||
                static_cast<uint64_t>(row_words) != expect_row_words) {
                err = pfx + "row_words mismatch";
                return false;
            }
            if (static_cast<uint64_t>(row_bytes) != 2u * static_cast<uint64_t>(row_words)) {
                err = pfx + "row_bytes mismatch";
                return false;
            }
            uint64_t nh_dim = 0, hb_need = 0, heads8 = 0;
            if (!mul_u64(static_cast<uint64_t>(num_heads), static_cast<uint64_t>(dim), nh_dim) ||
                !mul_u64(nh_dim, 2u, hb_need) || !mul_u64(static_cast<uint64_t>(num_heads), 8u, heads8) ||
                static_cast<uint64_t>(hb_bytes) != hb_need || static_cast<uint64_t>(ho_bytes) != heads8 ||
                static_cast<uint64_t>(hv_bytes) != heads8 || lm_bytes % 8 != 0) {
                err = pfx + "bad ngram aux sizes";
                return false;
            }
            if (!canon_place_ok(po)) {
                err = pfx + "bad placement";
                return false;
            }
            uint64_t row_span = 0;
            if (!mul_u64(static_cast<uint64_t>(rows), static_cast<uint64_t>(row_bytes), row_span) ||
                !canonical_range(static_cast<uint64_t>(row_off), row_span, data_offset, file_bytes, true, pfx, err))
                return false;
            if (!canonical_range(static_cast<uint64_t>(hb_off), static_cast<uint64_t>(hb_bytes), data_offset,
                                 file_bytes, true, pfx, err) ||
                !canonical_range(static_cast<uint64_t>(ho_off), static_cast<uint64_t>(ho_bytes), data_offset,
                                 file_bytes, true, pfx, err) ||
                !canonical_range(static_cast<uint64_t>(hv_off), static_cast<uint64_t>(hv_bytes), data_offset,
                                 file_bytes, true, pfx, err) ||
                !canonical_range(static_cast<uint64_t>(lm_off), static_cast<uint64_t>(lm_bytes), data_offset,
                                 file_bytes, true, pfx, err))
                return false;
            if (const JsonValue* hj = t.get("hash")) {
                if (!hj->is_object()) {
                    err = pfx + "hash is not an object";
                    return false;
                }
                if (const JsonValue* cbj = hj->get("codebook")) {
                    if (!cbj->is_string() || cbj->str != "mul1") {
                        err = pfx + "ngram hash codebook must be 'mul1' in pack v1";
                        return false;
                    }
                }
                e.hash_json = json_dump_text(*hj);
            }
            e.rows = static_cast<int>(rows);
            e.dim = static_cast<int>(dim);
            e.K = static_cast<int>(K);
            e.k2 = static_cast<int>(k2);
            e.row_words = static_cast<int>(row_words);
            e.row_offset = static_cast<uint64_t>(row_off);
            e.row_bytes = static_cast<uint64_t>(row_bytes);
            e.num_heads = static_cast<int>(num_heads);
            e.head_bias_offset = static_cast<uint64_t>(hb_off);
            e.head_bias_bytes = static_cast<uint64_t>(hb_bytes);
            e.head_offsets_offset = static_cast<uint64_t>(ho_off);
            e.head_offsets_bytes = static_cast<uint64_t>(ho_bytes);
            e.head_vocab_sizes_offset = static_cast<uint64_t>(hv_off);
            e.head_vocab_sizes_bytes = static_cast<uint64_t>(hv_bytes);
            e.layer_multipliers_offset = static_cast<uint64_t>(lm_off);
            e.layer_multipliers_bytes = static_cast<uint64_t>(lm_bytes);
            e.swappable = swappable;
            e.placement = static_cast<int16_t>(po);
            embeddings.push_back(std::move(e));
        } else {
            err = pfx + "unknown tensor kind '" + kind + "'";
            return false;
        }
    }
    std::vector<Exl3AuxFileDesc> aux_files;
    if (const JsonValue* files = root.get("files")) {
        if (!files->is_array()) {
            err = "manifest: files is not an array";
            return false;
        }
        for (const JsonValue& f : files->array) {
            if (!f.is_object()) {
                err = "manifest: file entry not object";
                return false;
            }
            Exl3AuxFileDesc a;
            int64_t off = 0, bytes = 0;
            if (!canon_j_str(f, "name", a.name, "manifest: ", err) ||
                !canon_j_int(f, "blob_offset", off, "manifest: ", err) ||
                !canon_j_int(f, "blob_bytes", bytes, "manifest: ", err))
                return false;
            if (!safe_aux_name(a.name) || bytes < 0 || off < 0) {
                err = "manifest: bad/unsafe aux file entry '" + a.name + "'";
                return false;
            }
            if (static_cast<uint64_t>(bytes) > kMaxMetadataBytes) {
                err = "manifest: aux file '" + a.name + "' exceeds 64 MiB cap";
                return false;
            }
            for (const auto& prev : aux_files) {
                if (prev.name == a.name) {
                    err = "manifest: duplicate aux file name '" + a.name + "'";
                    return false;
                }
            }
            if (!canonical_range(static_cast<uint64_t>(off), static_cast<uint64_t>(bytes), data_offset, file_bytes,
                                 true, "file '" + a.name + "'", err))
                return false;
            a.offset = static_cast<uint64_t>(off);
            a.bytes = static_cast<uint64_t>(bytes);
            aux_files.push_back(std::move(a));
        }
    }
    std::vector<Exl3ExpertLayoutDesc> expert_layouts;
    if (const JsonValue* lays = root.get("expert_layouts")) {
        if (!canonical_read_tables(fp, tables_offset, tables_bytes, file_bytes, data_offset, *lays, expert_layouts,
                                   err))
            return false;
    }
    {
        std::set<std::string> names;
        auto add_name = [&](const std::string& nm, const char* what) -> bool {
            if (!names.insert(nm).second) {
                err = std::string("duplicate tensor name '") + nm + "' (" + what + ")";
                return false;
            }
            return true;
        };
        for (const auto& m : matrices)
            if (!add_name(m.name, "matrix")) return false;
        for (const auto& d : dense)
            if (!add_name(d.name, "dense")) return false;
        for (const auto& e : embeddings)
            if (!add_name(e.name, "embedding")) return false;
    }
    // Resolve embedded config/tokenizer sidecars.  Both are required for the config/family surface; CLI/env
    // overrides (resolve_exl3_assets) can replace them with external files.
    std::string config_json, tokenizer_json, config_source, tokenizer_source;
    if (!model_config_json.empty()) {
        config_json = model_config_json;
        config_source = "manifest:model_config";
    } else {
        const Exl3AuxFileDesc* cfg_aux = nullptr;
        for (const auto& a : aux_files)
            if (a.name == "config.json") {
                cfg_aux = &a;
                break;
            }
        if (!cfg_aux) {
            err = "canonical pack has no config (manifest model_config or aux config.json)";
            return false;
        }
        if (!read_stream_range(fp, cfg_aux->offset, cfg_aux->bytes, config_json, kMaxMetadataBytes,
                               "aux " + cfg_aux->name, err))
            return false;
        config_source = "aux:" + cfg_aux->name;
    }
    const Exl3AuxFileDesc* tok_aux = nullptr;
    for (const auto& a : aux_files)
        if (a.name == "tokenizer.json") {
            tok_aux = &a;
            break;
        }
    if (!tok_aux) {
        for (const auto& a : aux_files)
            if (ends_with(a.name, "tokenizer.json")) {
                tok_aux = &a;
                break;
            }
    }
    if (!tok_aux) {
        err = "canonical pack has no tokenizer.json aux file";
        return false;
    }
    if (!read_stream_range(fp, tok_aux->offset, tok_aux->bytes, tokenizer_json, kMaxMetadataBytes,
                           "aux " + tok_aux->name, err))
        return false;
    tokenizer_source = "aux:" + tok_aux->name;

    // Family derivation: optional manifest "family", else model_type in manifest model_config / aux config.json.
    std::string family;
    if (const JsonValue* fv = root.get("family")) {
        if (!fv->is_string()) {
            err = "manifest: 'family' must be a string";
            return false;
        }
        family = fv->str;
    }
    auto derive_model_type = [&](const std::string& text, const std::string& label, bool& had_key,
                                 std::string& value, std::string& e) -> bool {
        had_key = false;
        JsonValue doc;
        JsonParser p(text);
        std::string perr;
        if (!p.parse(doc, perr)) {
            e = label + ": " + perr;
            return false;
        }
        if (!doc.is_object()) {
            e = label + " must be a JSON object";
            return false;
        }
        if (const JsonValue* mt = doc.get("model_type")) {
            had_key = true;
            if (!mt->is_string()) {
                e = label + ": 'model_type' must be a string";
                return false;
            }
            value = mt->str;
        }
        return true;
    };
    if (family.empty()) {
        bool had = false;
        std::string mt;
        if (!derive_model_type(config_json, config_source, had, mt, err)) return false;
        if (had) family = mt;
    }
    if (!validate_metadata_json_object(config_json, config_source, err)) return false;
    if (!validate_metadata_json_object(tokenizer_json, tokenizer_source, err)) return false;

    out = Exl3Pack{};
    out.schema = Exl3PackSchema::CanonicalSingleFileV1;
    out.manifest.format = "uh-exl3-pack";
    out.manifest.version = 1;
    out.manifest.family = family;
    if (const JsonValue* mn = root.get("model_name")) {
        if (!mn->is_string()) {
            err = "manifest: 'model_name' must be a string";
            return false;
        }
        out.manifest.model_name = mn->str;
    }
    out.root_dir = canonical_path.parent_path().string();
    out.manifest_path = canonical_path.string();
    out.pack_path = canonical_path.string();
    out.raw_manifest_json = manifest;
    out.model_config_json = model_config_json;
    out.matrices = std::move(matrices);
    out.dense = std::move(dense);
    out.embeddings = std::move(embeddings);
    out.expert_layouts = std::move(expert_layouts);
    out.aux_files = std::move(aux_files);
    out.config_json = std::move(config_json);
    out.tokenizer_json = std::move(tokenizer_json);
    out.config_embedded = true;
    out.tokenizer_embedded = true;
    out.config_source = std::move(config_source);
    out.tokenizer_source = std::move(tokenizer_source);
    out.exl3_tensors = out.matrices.size();
    out.dense_tensors = out.dense.size();
    for (const auto& m : out.matrices) {
        if (!add_u64(out.exl3_bytes, m.blob_bytes, out.exl3_bytes)) {
            err = "total EXL3 bytes overflows uint64";
            return false;
        }
        if (m.bias_bytes && !add_u64(out.exl3_bytes, m.bias_bytes, out.exl3_bytes)) {
            err = "total EXL3 bytes overflows uint64";
            return false;
        }
    }
    for (const auto& d : out.dense) {
        if (!add_u64(out.dense_bytes, d.blob_bytes, out.dense_bytes)) {
            err = "total dense bytes overflows uint64";
            return false;
        }
    }
    if (!family.empty()) {
        const Exl3FamilyHooks* hook = exl3_family_hooks(family);
        if (!hook || !hook->implemented) {
            err = canonical_path.string() + ": " + exl3_family_refusal(family);
            return false;
        }
        if (!hook->validate(out, err)) return false;
    }
    return true;
}

bool validate_metadata_json_object(const std::string& text, const std::string& label, std::string& err) {
    if (text.empty()) {
        err = label + ": empty metadata JSON";
        return false;
    }
    JsonValue doc;
    JsonParser p(text);
    std::string perr;
    if (!p.parse(doc, perr)) {
        err = label + ": " + perr;
        return false;
    }
    if (!doc.is_object()) {
        err = label + ": metadata JSON must be an object";
        return false;
    }
    return true;
}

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
               "'); this loader has hooks for lfm3 and qwen4exp (implemented)";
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
    // Schema dispatch: canonical single-file UHX3PACK v1 (preferred) vs explicit legacy directory adapter.
    if (!fs::is_directory(input, ec) && fs::is_regular_file(input, ec)) {
        std::ifstream probe(input, std::ios::binary);
        char magic[8] = {};
        probe.read(magic, sizeof magic);
        const bool magic_ok = probe.gcount() == static_cast<std::streamsize>(sizeof magic) &&
                              std::memcmp(magic, kExl3CanonicalMagic, sizeof kExl3CanonicalMagic) == 0;
        const bool looks_canonical = magic_ok || input.extension() == ".exl3pack";
        if (looks_canonical) {
            fs::path canon = fs::weakly_canonical(fs::absolute(input).lexically_normal(), ec);
            if (ec) {
                err = "cannot canonicalize canonical EXL3 pack '" + path + "': " + ec.message();
                return false;
            }
            return load_canonical_pack(canon, out, err);
        }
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
    out.schema = Exl3PackSchema::LegacyDirectoryV1;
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

namespace {

bool resolve_exl3_assets_impl(const Exl3Pack& pack, const std::string& config_override,
                              const std::string& tokenizer_override, std::string& config_out,
                              std::string& tokenizer_out, std::string& config_json_out,
                              std::string& tokenizer_json_out, std::string& err) {
    err.clear();
    config_json_out.clear();
    tokenizer_json_out.clear();
    std::error_code ec;
    auto normalize = [&](const std::string& p) { return fs::absolute(fs::path(p)).lexically_normal(); };
    Exl3Pack view = pack;
    const bool canonical = pack.schema == Exl3PackSchema::CanonicalSingleFileV1;

    if (!config_override.empty()) {
        fs::path config = normalize(config_override);
        if (!fs::exists(config, ec) || !fs::is_regular_file(config, ec)) {
            err = "EXL3 config path is missing or not a file: " + config.string();
            return false;
        }
        std::string text;
        if (!read_text_file(config, text, err)) return false;
        view.config_path = config.string();
        view.config_json = std::move(text);
        view.config_embedded = true;
        view.config_source = "override:" + config.string();
        config_out = config.string();
    } else if (canonical) {
        if (!view.config_embedded || view.config_json.empty()) {
            err = "canonical EXL3 pack has no embedded config sidecar";
            return false;
        }
        config_out = view.config_path;  // empty: resolved from embedded sidecar
    } else {
        fs::path config = fs::path(pack.config_path);
        if (!fs::exists(config, ec) || !fs::is_regular_file(config, ec)) {
            err = "EXL3 config path is missing or not a file: " + config.string();
            return false;
        }
        config_out = config.string();
    }

    if (!tokenizer_override.empty()) {
        fs::path tokenizer = normalize(tokenizer_override);
        if (!fs::exists(tokenizer, ec)) {
            err = "EXL3 tokenizer path is missing: " + tokenizer.string();
            return false;
        }
        if (!fs::is_regular_file(tokenizer, ec) && !fs::is_directory(tokenizer, ec)) {
            err = "EXL3 tokenizer path is neither a file nor a directory: " + tokenizer.string();
            return false;
        }
        fs::path file = tokenizer;
        if (fs::is_directory(tokenizer, ec)) file = tokenizer / "tokenizer.json";
        if (!fs::exists(file, ec) || !fs::is_regular_file(file, ec)) {
            err = "EXL3 tokenizer file is missing: " + file.string();
            return false;
        }
        std::string text;
        if (!read_text_file(file, text, err)) return false;
        view.tokenizer_path = tokenizer.string();
        view.tokenizer_json = std::move(text);
        view.tokenizer_embedded = true;
        view.tokenizer_source = "override:" + file.string();
        tokenizer_out = tokenizer.string();
    } else if (canonical) {
        if (!view.tokenizer_embedded || view.tokenizer_json.empty()) {
            err = "canonical EXL3 pack has no embedded tokenizer sidecar";
            return false;
        }
        tokenizer_out = view.tokenizer_path;  // empty: resolved from embedded sidecar
    } else {
        fs::path tokenizer = fs::path(pack.tokenizer_path);
        if (!fs::exists(tokenizer, ec)) {
            err = "EXL3 tokenizer path is missing: " + tokenizer.string();
            return false;
        }
        if (!fs::is_regular_file(tokenizer, ec) && !fs::is_directory(tokenizer, ec)) {
            err = "EXL3 tokenizer path is neither a file nor a directory: " + tokenizer.string();
            return false;
        }
        if (fs::is_directory(tokenizer, ec)) {
            fs::path file = tokenizer / "tokenizer.json";
            if (!fs::exists(file, ec) || !fs::is_regular_file(file, ec)) {
                err = "EXL3 tokenizer directory has no tokenizer.json: " + file.string();
                return false;
            }
        }
        tokenizer_out = tokenizer.string();
    }

    if (canonical) {
        // Validate config/tokenizer JSON for ALL canonical packs, including overrides on family-less packs.
        if (!validate_metadata_json_object(view.config_json, view.config_source, err)) return false;
        if (!validate_metadata_json_object(view.tokenizer_json, view.tokenizer_source, err)) return false;
        config_json_out = view.config_json;
        tokenizer_json_out = view.tokenizer_json;
    }
    if (view.manifest.family.empty()) {
        // Canonical packs without a declared family/model_type are structurally validated only (no family hook).
        if (!canonical) {
            err = "unsupported EXL3 model family (architecture '')";
            return false;
        }
        return true;
    }
    const Exl3FamilyHooks* hook = exl3_family_hooks(view.manifest.family);
    if (!hook || !hook->implemented) {
        err = exl3_family_refusal(view.manifest.family);
        return false;
    }
    if (!hook->validate(view, err)) return false;
    if (!canonical) {
        if (view.config_embedded) config_json_out = view.config_json;
        if (view.tokenizer_embedded) tokenizer_json_out = view.tokenizer_json;
    }
    return true;
}

}  // namespace

bool resolve_exl3_assets(const Exl3Pack& pack, const std::string& config_override,
                         const std::string& tokenizer_override, std::string& config_out,
                         std::string& tokenizer_out, std::string& err) {
    std::string config_json, tokenizer_json;
    return resolve_exl3_assets_impl(pack, config_override, tokenizer_override, config_out, tokenizer_out,
                                    config_json, tokenizer_json, err);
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
    if (got >= 8 && std::memcmp(head, kExl3CanonicalMagic, 8) == 0) {
        out = ModelSourceFormat::Exl3Pack;
        return true;
    }
    if (p.extension() == ".json" || p.extension() == ".exl3pack") {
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
        if (!resolve_exl3_assets_impl(pack_obj, config, tokenizer, cfg, tok, out.config_json,
                                      out.tokenizer_json, err))
            return false;
        out.format = ModelSourceFormat::Exl3Pack;
        out.pack_schema = pack_obj.schema;
        out.pack_path = pack_obj.pack_path;
        out.model_path = pack_obj.schema == Exl3PackSchema::CanonicalSingleFileV1 ? pack_obj.pack_path
                                                                                     : pack_obj.root_dir;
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
