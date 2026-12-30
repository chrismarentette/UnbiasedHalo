// src/core/exl3_pack.cpp - UH EXL3 pack reader/writer and EXL3 tile/ring codecs.
// Format: docs/EXL3_PACK_FORMAT.md.  Upstream format: ExLlamaV3 (MIT, pinned v1.7.6
// ae654789ee8e6d836c6f9ff9f9fec0200454c850); independent implementation, no vendored code.
#include "strata/exl3_pack.hpp"

#include "strata/kernels/f16_bits.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <mutex>
#include <set>
#include <stdexcept>
#include <utility>

namespace strata::exl3pack {
namespace {

using strata::kernels::f16_from_f32;
using strata::kernels::f32_from_f16;

// ------------------------------------------------------------------------------------------------
// little-endian loads/stores and alignment
uint16_t rd16(const uint8_t* p) { return (uint16_t) (p[0] | ((uint16_t) p[1] << 8)); }
uint32_t rd32(const uint8_t* p) {
    return (uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24);
}
uint64_t rd64(const uint8_t* p) {
    return (uint64_t) rd32(p) | ((uint64_t) rd32(p + 4) << 32);
}
void wr16(uint8_t* p, uint16_t v) {
    p[0] = (uint8_t) (v & 0xff);
    p[1] = (uint8_t) (v >> 8);
}
void wr32(uint8_t* p, uint32_t v) {
    wr16(p, (uint16_t) (v & 0xffff));
    wr16(p + 2, (uint16_t) (v >> 16));
}
void wr64(uint8_t* p, uint64_t v) {
    wr32(p, (uint32_t) (v & 0xffffffffu));
    wr32(p + 4, (uint32_t) (v >> 32));
}
uint64_t align_up(uint64_t v, uint64_t a) { return (v + a - 1) / a * a; }

// exact double -> fp16 bits, round-to-nearest-even (used for exact codebook FMA/add)
uint16_t f16_from_double(double x) {
    uint16_t sign = 0;
    if (std::isnan(x)) return 0x7e00u;
    if (std::signbit(x)) {
        sign = 0x8000u;
        x = -x;
    }
    if (std::isinf(x)) return (uint16_t) (sign | 0x7c00u);
    if (x == 0.0) return sign;
    if (x >= 65520.0) return (uint16_t) (sign | 0x7c00u);
    int e = 0;
    double m = std::frexp(x, &e);   // x = m * 2^e, m in [0.5, 1)
    int he = e - 1 + 15;
    if (he <= 0) {
        // subnormal: value / 2^-24 = x * 2^24
        double q = std::rint(std::ldexp(x, 24));
        if (q >= 1024.0) return (uint16_t) (sign | 0x0400u);   // rounded up to smallest normal
        return (uint16_t) (sign | (uint16_t) q);
    }
    // normal: mantissa in [1, 2)
    double mant = std::ldexp(m, 1);
    double q = std::rint(mant * 1024.0);   // 1024..2048
    if (q >= 2048.0) {
        q = 1024.0;
        ++he;
        if (he >= 31) return (uint16_t) (sign | 0x7c00u);
    }
    return (uint16_t) (sign | ((uint16_t) he << 10) | ((uint16_t) q & 0x03ffu));
}

// ------------------------------------------------------------------------------------------------
// minimal deterministic JSON DOM
struct Json {
    enum Type { Null, Bool, Int, Double, String, Array, Object };
    Type type = Null;
    bool b = false;
    int64_t i = 0;
    double d = 0.0;
    std::string s;
    std::vector<Json> arr;
    std::map<std::string, Json> obj;

    static Json make_null() { return Json{}; }
    static Json make_bool(bool v) {
        Json j;
        j.type = Bool;
        j.b = v;
        return j;
    }
    static Json make_int(int64_t v) {
        Json j;
        j.type = Int;
        j.i = v;
        return j;
    }
    static Json make_double(double v) {
        Json j;
        j.type = Double;
        j.d = v;
        return j;
    }
    static Json make_str(const std::string& v) {
        Json j;
        j.type = String;
        j.s = v;
        return j;
    }
    static Json make_arr() {
        Json j;
        j.type = Array;
        return j;
    }
    static Json make_obj() {
        Json j;
        j.type = Object;
        return j;
    }
    Json& set(const std::string& k, Json v) {
        type = Object;
        obj[k] = std::move(v);
        return *this;
    }
    Json& push(Json v) {
        type = Array;
        arr.push_back(std::move(v));
        return *this;
    }
    const Json* get(const std::string& k) const {
        if (type != Object) return nullptr;
        auto it = obj.find(k);
        return it == obj.end() ? nullptr : &it->second;
    }
};

void json_escape(const std::string& in, std::string& out) {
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
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", (unsigned) c);
                    out += buf;
                } else {
                    out.push_back((char) c);
                }
        }
    }
    out.push_back('"');
}

void json_dump(const Json& j, std::string& out) {
    switch (j.type) {
        case Json::Null: out += "null"; break;
        case Json::Bool: out += j.b ? "true" : "false"; break;
        case Json::Int: out += std::to_string(j.i); break;
        case Json::Double: {
            char buf[64];
            std::snprintf(buf, sizeof(buf), "%.17g", j.d);
            out += buf;
            break;
        }
        case Json::String: json_escape(j.s, out); break;
        case Json::Array: {
            out.push_back('[');
            for (size_t k = 0; k < j.arr.size(); ++k) {
                if (k) out.push_back(',');
                json_dump(j.arr[k], out);
            }
            out.push_back(']');
            break;
        }
        case Json::Object: {
            out.push_back('{');
            bool first = true;
            for (const auto& kv : j.obj) {
                if (!first) out.push_back(',');
                first = false;
                json_escape(kv.first, out);
                out.push_back(':');
                json_dump(kv.second, out);
            }
            out.push_back('}');
            break;
        }
    }
}

std::string json_text(const Json& j) {
    std::string s;
    json_dump(j, s);
    return s;
}

void append_utf8(std::string& s, uint32_t cp) {
    if (cp <= 0x7f) s.push_back((char) cp);
    else if (cp <= 0x7ff) {
        s.push_back((char) (0xc0 | (cp >> 6)));
        s.push_back((char) (0x80 | (cp & 0x3f)));
    } else if (cp <= 0xffff) {
        s.push_back((char) (0xe0 | (cp >> 12)));
        s.push_back((char) (0x80 | ((cp >> 6) & 0x3f)));
        s.push_back((char) (0x80 | (cp & 0x3f)));
    } else {
        s.push_back((char) (0xf0 | (cp >> 18)));
        s.push_back((char) (0x80 | ((cp >> 12) & 0x3f)));
        s.push_back((char) (0x80 | ((cp >> 6) & 0x3f)));
        s.push_back((char) (0x80 | (cp & 0x3f)));
    }
}

struct JsonParser {
    const std::string& src;
    size_t pos = 0;
    std::string err;

    bool fail(const std::string& what) {
        if (err.empty()) err = what + " at byte " + std::to_string(pos);
        return false;
    }
    void ws() {
        while (pos < src.size() && (src[pos] == ' ' || src[pos] == '\n' || src[pos] == '\r' || src[pos] == '\t'))
            ++pos;
    }
    bool parse_string(std::string& out) {
        if (pos >= src.size() || src[pos] != '"') return fail("expected string");
        ++pos;
        while (pos < src.size()) {
            unsigned char c = (unsigned char) src[pos++];
            if (c == '"') return true;
            if (c == '\\') {
                if (pos >= src.size()) return fail("truncated escape");
                char e = src[pos++];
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
                        if (pos + 4 > src.size()) return fail("truncated \\u escape");
                        uint32_t cp = 0;
                        for (int k = 0; k < 4; ++k) {
                            char h = src[pos++];
                            cp <<= 4;
                            if (h >= '0' && h <= '9') cp |= (uint32_t) (h - '0');
                            else if (h >= 'a' && h <= 'f') cp |= (uint32_t) (h - 'a' + 10);
                            else if (h >= 'A' && h <= 'F') cp |= (uint32_t) (h - 'A' + 10);
                            else return fail("bad \\u hex");
                        }
                        if (cp >= 0xd800 && cp <= 0xdbff && pos + 6 <= src.size() && src[pos] == '\\' &&
                            src[pos + 1] == 'u') {
                            uint32_t lo = 0;
                            size_t save = pos;
                            pos += 2;
                            bool ok = true;
                            for (int k = 0; k < 4; ++k) {
                                char h = src[pos++];
                                lo <<= 4;
                                if (h >= '0' && h <= '9') lo |= (uint32_t) (h - '0');
                                else if (h >= 'a' && h <= 'f') lo |= (uint32_t) (h - 'a' + 10);
                                else if (h >= 'A' && h <= 'F') lo |= (uint32_t) (h - 'A' + 10);
                                else { ok = false; break; }
                            }
                            if (ok && lo >= 0xdc00 && lo <= 0xdfff) {
                                cp = 0x10000 + ((cp - 0xd800) << 10) + (lo - 0xdc00);
                            } else {
                                pos = save;
                            }
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default: return fail("bad escape");
                }
            } else {
                if (c < 0x20) return fail("control char in string");
                out.push_back((char) c);
            }
        }
        return fail("unterminated string");
    }
    bool parse_value(Json& out, int depth) {
        if (depth > 64) return fail("nesting too deep");
        ws();
        if (pos >= src.size()) return fail("unexpected end");
        char c = src[pos];
        if (c == '"') {
            out.type = Json::String;
            return parse_string(out.s);
        }
        if (c == '{') {
            ++pos;
            out.type = Json::Object;
            ws();
            if (pos < src.size() && src[pos] == '}') {
                ++pos;
                return true;
            }
            while (true) {
                ws();
                std::string key;
                if (!parse_string(key)) return false;
                ws();
                if (pos >= src.size() || src[pos] != ':') return fail("expected ':'");
                ++pos;
                Json v;
                if (!parse_value(v, depth + 1)) return false;
                out.obj[key] = std::move(v);
                ws();
                if (pos >= src.size()) return fail("unterminated object");
                if (src[pos] == ',') {
                    ++pos;
                    continue;
                }
                if (src[pos] == '}') {
                    ++pos;
                    return true;
                }
                return fail("expected ',' or '}'");
            }
        }
        if (c == '[') {
            ++pos;
            out.type = Json::Array;
            ws();
            if (pos < src.size() && src[pos] == ']') {
                ++pos;
                return true;
            }
            while (true) {
                Json v;
                if (!parse_value(v, depth + 1)) return false;
                out.arr.push_back(std::move(v));
                ws();
                if (pos >= src.size()) return fail("unterminated array");
                if (src[pos] == ',') {
                    ++pos;
                    continue;
                }
                if (src[pos] == ']') {
                    ++pos;
                    return true;
                }
                return fail("expected ',' or ']'");
            }
        }
        if (src.compare(pos, 4, "true") == 0) {
            out = Json::make_bool(true);
            pos += 4;
            return true;
        }
        if (src.compare(pos, 5, "false") == 0) {
            out = Json::make_bool(false);
            pos += 5;
            return true;
        }
        if (src.compare(pos, 4, "null") == 0) {
            out = Json::make_null();
            pos += 4;
            return true;
        }
        // number
        size_t start = pos;
        if (src[pos] == '-') ++pos;
        bool is_double = false;
        while (pos < src.size() && std::isdigit((unsigned char) src[pos])) ++pos;
        if (pos < src.size() && src[pos] == '.') {
            is_double = true;
            ++pos;
            while (pos < src.size() && std::isdigit((unsigned char) src[pos])) ++pos;
        }
        if (pos < src.size() && (src[pos] == 'e' || src[pos] == 'E')) {
            is_double = true;
            ++pos;
            if (pos < src.size() && (src[pos] == '+' || src[pos] == '-')) ++pos;
            while (pos < src.size() && std::isdigit((unsigned char) src[pos])) ++pos;
        }
        if (pos == start || (pos - start == 1 && src[start] == '-')) return fail("bad number");
        std::string tok = src.substr(start, pos - start);
        try {
            if (is_double) {
                out.type = Json::Double;
                out.d = std::stod(tok);
            } else {
                out.type = Json::Int;
                out.i = std::stoll(tok);
            }
        } catch (...) {
            return fail("number out of range");
        }
        return true;
    }
    bool parse(Json& out) {
        if (!parse_value(out, 0)) return false;
        ws();
        if (pos != src.size()) return fail("trailing bytes");
        return true;
    }
};

bool parse_json(const std::string& text, Json& out, std::string& err) {
    JsonParser p{text, 0, std::string()};
    if (!p.parse(out)) {
        err = "manifest: " + p.err;
        return false;
    }
    return true;
}

// ------------------------------------------------------------------------------------------------
// JSON field helpers (fail-closed)
bool j_int(const Json& o, const char* key, int64_t& out, std::string& err, bool required = true) {
    const Json* v = o.get(key);
    if (!v) {
        if (!required) return true;
        err = std::string("missing field '") + key + "'";
        return false;
    }
    if (v->type == Json::Int) {
        out = v->i;
        return true;
    }
    err = std::string("field '") + key + "' is not an integer";
    return false;
}
bool j_str(const Json& o, const char* key, std::string& out, std::string& err, bool required = true) {
    const Json* v = o.get(key);
    if (!v) {
        if (!required) return true;
        err = std::string("missing field '") + key + "'";
        return false;
    }
    if (v->type != Json::String) {
        err = std::string("field '") + key + "' is not a string";
        return false;
    }
    out = v->s;
    return true;
}
bool j_bool(const Json& o, const char* key, bool& out, std::string& err, bool required = true) {
    const Json* v = o.get(key);
    if (!v) {
        if (!required) return true;
        err = std::string("missing field '") + key + "'";
        return false;
    }
    if (v->type != Json::Bool) {
        err = std::string("field '") + key + "' is not a bool";
        return false;
    }
    out = v->b;
    return true;
}

bool j_double(const Json& o, const char* key, double& out, std::string& err, bool required = false) {
    const Json* v = o.get(key);
    if (!v) {
        if (!required) return true;
        err = std::string("missing field '") + key + "'";
        return false;
    }
    if (v->type == Json::Int) {
        out = (double) v->i;
        return true;
    }
    if (v->type == Json::Double) {
        out = v->d;
        return true;
    }
    err = std::string("field '") + key + "' is not a number";
    return false;
}

bool place_ok(int64_t p) { return p >= kPlaceUnplaced && p <= kPlaceCpuLane; }
constexpr int64_t kMaxI32 = 2147483647LL;
bool i32_pos(int64_t v) { return v > 0 && v <= kMaxI32; }
bool i32_nonneg(int64_t v) { return v >= 0 && v <= kMaxI32; }
bool mul_u64(uint64_t a, uint64_t b, uint64_t& out) {
    if (a != 0 && b > UINT64_MAX / a) return false;
    out = a * b;
    return true;
}

// Strict safe relative aux-file / sidecar path: one or more non-empty segments of
// [A-Za-z0-9._+-], no leading/trailing slash, no backslash, no ':', no '.'/'..' segments.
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
            const unsigned char c = (unsigned char) name[i];
            if (c == '\\' || c == ':' || c < 0x21 || c > 0x7e) return false;
            if (!(std::isalnum(c) || c == '.' || c == '_' || c == '-' || c == '+')) return false;
            ++seg_len;
        }
    }
    return true;
}

// ------------------------------------------------------------------------------------------------
// tile bitstream helpers (msb-first in little-endian uint32 words)
uint32_t tile_word32(const uint16_t* w16, int idx) {
    return (uint32_t) w16[idx * 2] | ((uint32_t) w16[idx * 2 + 1] << 16);
}
void set_tile_word32(uint16_t* w16, int idx, uint32_t v) {
    w16[idx * 2] = (uint16_t) (v & 0xffffu);
    w16[idx * 2 + 1] = (uint16_t) (v >> 16);
}

}  // namespace

// ------------------------------------------------------------------------------------------------
// public geometry / codec
bool valid_k2(int k2) {
    if (k2 == 3 || k2 == 5 || k2 == 7) return true;
    return k2 >= 2 && k2 <= 16 && (k2 % 2 == 0);
}
bool cb_k2_valid(int cb, int k2) {
    if (cb < 0 || cb > 2 || !valid_k2(k2)) return false;
    if ((k2 & 1) != 0 && cb != 2) return false;
    return true;
}
double K_of_k2(int k2) { return k2 / 2.0; }

uint16_t exl3_type_id(int cb, int k2) {
    if (!cb_k2_valid(cb, k2)) return 0;
    return (uint16_t) (kTypeBase | ((uint16_t) cb << 5) | (uint16_t) k2);
}
bool parse_exl3_type_id(uint16_t type_id, int& cb, int& k2) {
    if ((type_id & 0xff00u) != kTypeBase) return false;
    int c = (type_id >> 5) & 3;
    int k = type_id & 31;
    if (!cb_k2_valid(c, k)) return false;
    if ((type_id & ~(uint16_t) (kTypeBase | (3 << 5) | 31)) != 0) return false;
    cb = c;
    k2 = k;
    return true;
}
bool is_exl3_type(uint16_t type_id) {
    int cb = 0, k2 = 0;
    return parse_exl3_type_id(type_id, cb, k2);
}

size_t trellis_words16(int k2) { return valid_k2(k2) ? (size_t) (8 * k2) : 0; }
size_t trellis_bytes_per_tile(int k2) { return trellis_words16(k2) * 2; }

MatrixOffsets matrix_offsets(int k, int n, int k2) {
    MatrixOffsets o;
    if (k <= 0 || n <= 0 || !valid_k2(k2)) return o;
    o.suh = 0;
    o.svh = (size_t) 2 * (size_t) k;
    o.trellis = (size_t) 2 * ((size_t) k + (size_t) n);
    o.total = o.trellis + (size_t) (k / kTileDim) * (size_t) (n / kTileDim) * trellis_bytes_per_tile(k2);
    return o;
}
size_t matrix_blob_bytes(int k, int n, int k2) { return matrix_offsets(k, n, k2).total; }

int tile_step_new_bits(int k2, int p) {
    if (p < 0 || p >= kTileSteps) return 0;
    if (k2 % 2 == 0) return k2 / 2;
    int ka = k2 / 2;
    // mask 0xAAAA: bit (p & 15) == 0 -> KA, else KA+1
    return ka + (((0xAAAAu >> (p & 15)) & 1u) ? 1 : 0);
}

int tile_step_position(int p) {
    const int t = p >> 3, j = p & 7;
    const int r0 = (t & 3) * 2, c0 = t >> 2;
    const int r = r0 + ((j & 1) ? 1 : 0) + ((j & 2) ? 8 : 0);
    const int c = c0 + ((j & 4) ? 8 : 0);
    return r * 16 + c;
}

void unpack_tile_states(int k2, const uint16_t* words16, uint16_t states[kTileSteps]) {
    const int nw = 4 * k2;   // uint32 words = 8*k2 uint16 / 2
    const int ring_bits = nw * 32;
    int end = 0;
    for (int p = 0; p < kTileSteps; ++p) {
        end += tile_step_new_bits(k2, p);
        uint32_t st = 0;
        for (int m = 0; m < 16; ++m) {
            int bp = (end - 1 - m) % ring_bits;
            if (bp < 0) bp += ring_bits;
            uint32_t w = tile_word32(words16, bp >> 5);
            uint32_t bit = (w >> (31 - (bp & 31))) & 1u;
            st |= bit << m;
        }
        states[p] = (uint16_t) st;
    }
}

void pack_tile_states(int k2, const uint16_t states[kTileSteps], uint16_t* words16) {
    const int nw16 = 8 * k2;
    for (int i = 0; i < nw16; ++i) words16[i] = 0;
    const int nw = 4 * k2;
    int pos = 0;
    for (int p = 0; p < kTileSteps; ++p) {
        const int d = tile_step_new_bits(k2, p);
        const uint32_t v = (uint32_t) states[p] & ((1u << d) - 1u);
        for (int b = d - 1; b >= 0; --b, ++pos) {
            if ((v >> b) & 1u) {
                int wi = pos >> 5;
                if (wi >= nw) wi %= nw;
                uint32_t w = tile_word32(words16, wi);
                w |= 1u << (31 - (pos & 31));
                set_tile_word32(words16, wi, w);
            }
        }
    }
}

uint16_t codebook_value_f16_bits(int cb, uint16_t state) {
    if (cb == kCbMul1) {
        const uint32_t prod = (uint32_t) state * kMul1Mult;
        const uint32_t bsum = (prod & 0xffu) + ((prod >> 8) & 0xffu) + ((prod >> 16) & 0xffu) +
                              ((prod >> 24) & 0xffu);
        const uint16_t h_bits = (uint16_t) (0x6400u + bsum);   // fp16 1024 + bsum
        const double h = (double) f32_from_f16(h_bits);
        const double inv = (double) f32_from_f16(kMul1KInvBits);
        const double bias = (double) f32_from_f16(kMul1KBiasBits);
        return f16_from_double(h * inv + bias);
    }
    uint32_t x;
    if (cb == kCbMcG) x = (uint32_t) state * kMcGMult;
    else x = (uint32_t) state * kThreeInstMul + kThreeInstAdd;
    x = (x & 0x8fff8fffu) ^ 0x3b603b60u;
    const double lo = (double) f32_from_f16((uint16_t) (x & 0xffffu));
    const double hi = (double) f32_from_f16((uint16_t) (x >> 16));
    return f16_from_double(lo + hi);
}
float codebook_value_f32(int cb, uint16_t state) { return f32_from_f16(codebook_value_f16_bits(cb, state)); }

void hadamard_inplace(float* v, int n) {
    if (n <= 0 || (n & (n - 1)) != 0) return;
    for (int h = 1; h < n; h <<= 1) {
        for (int i = 0; i < n; i += 2 * h) {
            for (int j = i; j < i + h; ++j) {
                const float a = v[j], b = v[j + h];
                v[j] = a + b;
                v[j + h] = a - b;
            }
        }
    }
    const float scale = (float) (1.0 / std::sqrt((double) n));
    for (int i = 0; i < n; ++i) v[i] *= scale;
}

bool encode_matrix_blob(int k, int n, int k2, int cb, const uint16_t* suh_bits, const uint16_t* svh_bits,
                        const uint16_t* trellis_words, std::vector<uint8_t>& out, std::string& err) {
    if (k <= 0 || n <= 0 || k % kHadamard || n % kHadamard) {
        err = "EXL3 matrix: k and n must be positive multiples of 128";
        return false;
    }
    if (!valid_k2(k2)) {
        err = "EXL3 matrix: invalid k2";
        return false;
    }
    if (!cb_k2_valid(cb, k2)) {
        err = "EXL3 matrix: invalid codebook (half steps require mul1)";
        return false;
    }
    if (!suh_bits || !svh_bits || !trellis_words) {
        err = "EXL3 matrix: null input";
        return false;
    }
    const MatrixOffsets mo = matrix_offsets(k, n, k2);
    const size_t n_tiles = (size_t) (k / 16) * (size_t) (n / 16);
    const size_t nt_words = n_tiles * trellis_words16(k2);
    out.assign(mo.total, 0);
    for (int i = 0; i < k; ++i) wr16(out.data() + mo.suh + (size_t) i * 2, suh_bits[i]);
    for (int i = 0; i < n; ++i) wr16(out.data() + mo.svh + (size_t) i * 2, svh_bits[i]);
    for (size_t i = 0; i < nt_words; ++i) wr16(out.data() + mo.trellis + i * 2, trellis_words[i]);
    return true;
}

bool decode_matrix_inner_f16(int k, int n, int k2, int cb, const uint8_t* blob, size_t blob_bytes,
                             uint16_t* dst, std::string& err) {
    if (k <= 0 || n <= 0 || k % kHadamard || n % kHadamard) {
        err = "EXL3 decode: k and n must be positive multiples of 128";
        return false;
    }
    if (!cb_k2_valid(cb, k2)) {
        err = "EXL3 decode: invalid k2 or codebook (half steps require mul1)";
        return false;
    }
    const MatrixOffsets mo = matrix_offsets(k, n, k2);
    if (!blob || blob_bytes != mo.total) {
        err = "EXL3 decode: blob size mismatch";
        return false;
    }
    if (!dst) {
        err = "EXL3 decode: null output";
        return false;
    }
    const int kt = k / 16, nt = n / 16;
    const size_t tile_words = trellis_words16(k2);
    for (int ti = 0; ti < kt; ++ti) {
        for (int tj = 0; tj < nt; ++tj) {
            const size_t tile_idx = (size_t) ti * (size_t) nt + (size_t) tj;
            // copy tile words into host uint16 array (little-endian)
            uint16_t w[8 * 16];
            const uint8_t* tp = blob + mo.trellis + tile_idx * tile_words * 2;
            for (size_t i = 0; i < tile_words; ++i) w[i] = rd16(tp + i * 2);
            uint16_t states[kTileSteps];
            unpack_tile_states(k2, w, states);
            for (int p = 0; p < kTileSteps; ++p) {
                const int rc = tile_step_position(p);
                const int r = rc / 16, c = rc % 16;
                dst[(size_t) (ti * 16 + r) * (size_t) n + (size_t) (tj * 16 + c)] =
                    codebook_value_f16_bits(cb, states[p]);
            }
        }
    }
    return true;
}

bool decode_matrix_inner_f32(int k, int n, int k2, int cb, const uint8_t* blob, size_t blob_bytes,
                             float* dst, std::string& err) {
    if (!dst) {
        err = "EXL3 decode: null output";
        return false;
    }
    std::vector<uint16_t> bits((size_t) k * (size_t) n);
    if (!decode_matrix_inner_f16(k, n, k2, cb, blob, blob_bytes, bits.data(), err)) return false;
    for (size_t i = 0; i < bits.size(); ++i) dst[i] = f32_from_f16(bits[i]);
    return true;
}

bool decode_matrix_weight_f32(int k, int n, int k2, int cb, const uint8_t* blob, size_t blob_bytes,
                              float* dst, std::string& err) {
    if (k <= 0 || n <= 0 || k % kHadamard || n % kHadamard) {
        err = "EXL3 weight decode: k and n must be positive multiples of 128";
        return false;
    }
    if (!cb_k2_valid(cb, k2)) {
        err = "EXL3 weight decode: invalid k2 or codebook (half steps require mul1)";
        return false;
    }
    const MatrixOffsets mo = matrix_offsets(k, n, k2);
    if (!blob || blob_bytes != mo.total) {
        err = "EXL3 weight decode: blob size mismatch";
        return false;
    }
    if (!dst) {
        err = "EXL3 weight decode: null output";
        return false;
    }
    std::vector<uint16_t> inner_bits((size_t) k * (size_t) n);
    if (!decode_matrix_inner_f16(k, n, k2, cb, blob, blob_bytes, inner_bits.data(), err)) return false;
    std::vector<float> w((size_t) k * (size_t) n);
    for (size_t i = 0; i < inner_bits.size(); ++i) w[i] = f32_from_f16(inner_bits[i]);

    // left Hadamard over each 128-row block, per column
    std::vector<float> vec(kHadamard);
    for (int kb = 0; kb < k; kb += kHadamard) {
        for (int j = 0; j < n; ++j) {
            for (int r = 0; r < kHadamard; ++r) vec[r] = w[(size_t) (kb + r) * (size_t) n + (size_t) j];
            hadamard_inplace(vec.data(), kHadamard);
            for (int r = 0; r < kHadamard; ++r) w[(size_t) (kb + r) * (size_t) n + (size_t) j] = vec[r];
        }
    }
    // input scales suh
    for (int i = 0; i < k; ++i) {
        const float s = f32_from_f16(rd16(blob + mo.suh + (size_t) i * 2));
        for (int j = 0; j < n; ++j) w[(size_t) i * (size_t) n + (size_t) j] *= s;
    }
    // right Hadamard over each 128-column block, per row
    for (int i = 0; i < k; ++i) {
        for (int nb = 0; nb < n; nb += kHadamard) {
            for (int c = 0; c < kHadamard; ++c) vec[c] = w[(size_t) i * (size_t) n + (size_t) (nb + c)];
            hadamard_inplace(vec.data(), kHadamard);
            for (int c = 0; c < kHadamard; ++c) w[(size_t) i * (size_t) n + (size_t) (nb + c)] = vec[c];
        }
    }
    // output scales svh
    for (int j = 0; j < n; ++j) {
        const float s = f32_from_f16(rd16(blob + mo.svh + (size_t) j * 2));
        for (int i = 0; i < k; ++i) w[(size_t) i * (size_t) n + (size_t) j] *= s;
    }
    std::memcpy(dst, w.data(), w.size() * sizeof(float));
    return true;
}

// ------------------------------------------------------------------------------------------------
// ring codec
int ring_words_per_row(int K, int dim) {
    if (K < 1 || K > 8 || dim <= 0) return 0;
    const int64_t dk = (int64_t) dim * (int64_t) K;
    if (dk % 16 != 0) return 0;
    const int64_t w = 1 + dk / 16;
    if (w > 2147483647LL) return 0;
    return (int) w;
}

void unpack_ring_states(int K, int dim, const uint16_t* row_words, uint16_t* states) {
    if (K < 1 || K > 8 || dim <= 0 || !row_words || !states) return;
    const int64_t dk = (int64_t) dim * (int64_t) K;
    if (dk % 16 != 0) return;
    const uint16_t* stream = row_words + 1;
    const int64_t words64 = dk / 16;
    if (words64 <= 0 || words64 > 2147483647LL) return;
    const int64_t words = words64;
    for (int64_t i = 0; i < (int64_t) dim; ++i) {
        uint32_t st = 0;
        for (int m = 0; m < 16; ++m) {
            int64_t pos = i - m / K;
            while (pos < 0) pos += dim;
            pos %= dim;
            const int64_t sb = pos * K + (m % K);
            const int64_t wi = sb >> 4;
            if (wi < 0 || wi >= words) continue;
            const uint32_t bit = (stream[wi] >> (sb & 15)) & 1u;
            st |= bit << m;
        }
        states[i] = (uint16_t) st;
    }
}

void pack_ring_states(int K, int dim, const uint16_t* states, uint16_t scale_f16_bits, uint16_t* row_words) {
    if (K < 1 || K > 8 || dim <= 0 || !states || !row_words) return;
    const int64_t dk = (int64_t) dim * (int64_t) K;
    if (dk % 16 != 0) return;   // fail closed: row_words layout requires dim*K % 16 == 0
    const int64_t words64 = dk / 16;
    if (words64 <= 0 || words64 > 2147483647LL) return;
    const int64_t words = words64;
    row_words[0] = scale_f16_bits;
    for (int64_t w = 0; w < words; ++w) row_words[1 + w] = 0;
    for (int64_t i = 0; i < (int64_t) dim; ++i) {
        const uint32_t sym = (uint32_t) states[i] & ((1u << K) - 1u);
        for (int b = 0; b < K; ++b) {
            if ((sym >> b) & 1u) {
                const int64_t sb = i * K + b;
                row_words[1 + (sb >> 4)] |= (uint16_t) (1u << (sb & 15));
            }
        }
    }
}

uint16_t ring_row_scale_f16_bits(const uint16_t* row_words) { return row_words[0]; }

// ------------------------------------------------------------------------------------------------
// expert record on-disk encoding
void write_expert_record(const ExpertRecord& r, uint8_t* dst32) {
    wr64(dst32 + 0, r.offset);
    wr32(dst32 + 8, r.blob_bytes);
    wr32(dst32 + 12, r.gate_up_bytes);
    wr16(dst32 + 16, r.gu_type);
    wr16(dst32 + 18, r.d_type);
    wr16(dst32 + 20, (uint16_t) r.placement);
    wr16(dst32 + 22, r.flags);
    wr64(dst32 + 24, r.reserved);
}
bool read_expert_record(const uint8_t* src32, ExpertRecord& r) {
    r.offset = rd64(src32 + 0);
    r.blob_bytes = rd32(src32 + 8);
    r.gate_up_bytes = rd32(src32 + 12);
    r.gu_type = rd16(src32 + 16);
    r.d_type = rd16(src32 + 18);
    r.placement = (int16_t) rd16(src32 + 20);
    r.flags = rd16(src32 + 22);
    r.reserved = rd64(src32 + 24);
    return true;
}

// ------------------------------------------------------------------------------------------------
// Reader implementation
struct PackReader::Impl {
    std::ifstream fp;
    std::mutex mu;
    bool open = false;
    uint32_t version = 0;
    uint32_t alignment = kDefaultAlignment;
    uint32_t flags = 0;
    uint64_t file_bytes = 0;
    uint64_t manifest_offset = 0, manifest_bytes = 0;
    uint64_t tables_offset = 0, tables_bytes = 0;
    uint64_t data_offset = 0;
    std::string raw_manifest;
    std::string model_config_json;
    std::vector<MatrixDesc> matrices;
    std::vector<DenseDesc> dense;
    std::vector<EmbeddingDesc> embeddings;
    std::vector<ExpertLayout> expert_layouts;
    std::vector<AuxFile> aux_files;
};

PackReader::PackReader() : im_(std::make_unique<Impl>()) {}
PackReader::~PackReader() { close(); }
void PackReader::close() {
    std::lock_guard<std::mutex> lk(im_->mu);
    if (im_->fp.is_open()) im_->fp.close();
    im_->open = false;
}
bool PackReader::is_open() const { return im_->open; }
uint32_t PackReader::format_version() const { return im_->version; }
uint32_t PackReader::alignment() const { return im_->alignment; }
uint64_t PackReader::file_bytes() const { return im_->file_bytes; }
uint64_t PackReader::data_offset() const { return im_->data_offset; }
const std::string& PackReader::raw_manifest_json() const { return im_->raw_manifest; }
const std::string& PackReader::model_config_json() const { return im_->model_config_json; }
const std::vector<MatrixDesc>& PackReader::matrices() const { return im_->matrices; }
const std::vector<DenseDesc>& PackReader::dense_tensors() const { return im_->dense; }
const std::vector<EmbeddingDesc>& PackReader::embeddings() const { return im_->embeddings; }
const std::vector<ExpertLayout>& PackReader::expert_layouts() const { return im_->expert_layouts; }
const std::vector<AuxFile>& PackReader::aux_files() const { return im_->aux_files; }

const MatrixDesc* PackReader::find_matrix(const std::string& name) const {
    for (const auto& m : im_->matrices)
        if (m.name == name) return &m;
    return nullptr;
}
const EmbeddingDesc* PackReader::find_embedding(const std::string& name) const {
    for (const auto& e : im_->embeddings)
        if (e.name == name) return &e;
    return nullptr;
}
const ExpertLayout* PackReader::find_expert_layout(int layer) const {
    for (const auto& l : im_->expert_layouts)
        if (l.layer == layer) return &l;
    return nullptr;
}

bool PackReader::read_at(uint64_t offset, void* dst, size_t bytes, std::string& err) const {
    if (!dst && bytes) {
        err = "read_at: null destination";
        return false;
    }
    if (!im_->open || !im_->fp.is_open()) {
        err = "read_at: pack not open";
        return false;
    }
    if (bytes == 0) return true;
    if (offset > im_->file_bytes || bytes > im_->file_bytes - offset) {
        err = "read_at: range past end of pack";
        return false;
    }
    std::lock_guard<std::mutex> lk(im_->mu);
    im_->fp.clear();
    im_->fp.seekg((std::streamoff) offset, std::ios::beg);
    if (!im_->fp) {
        err = "read_at: seek failed";
        return false;
    }
    im_->fp.read((char*) dst, (std::streamsize) bytes);
    if (!im_->fp || (size_t) im_->fp.gcount() != bytes) {
        err = "read_at: short read";
        return false;
    }
    return true;
}

// Helper used during open() only.
static bool check_range(uint64_t off, uint64_t bytes, uint64_t data_offset, uint64_t file_bytes,
                        bool require_data, const char* what, std::string& err) {
    if (require_data && off < data_offset) {
        err = std::string(what) + ": offset before data section";
        return false;
    }
    if (off > file_bytes || bytes > file_bytes - off) {
        err = std::string(what) + ": range past end of file";
        return false;
    }
    return true;
}

bool PackReader::open(const std::string& path, std::string& err) {
    err.clear();
    auto next = std::make_unique<Impl>();
    std::ifstream fp(path, std::ios::binary);
    if (!fp.is_open()) {
        err = "cannot open pack: " + path;
        return false;
    }
    fp.seekg(0, std::ios::end);
    const std::streamoff sz = fp.tellg();
    if (sz < (std::streamoff) kHeaderBytes) {
        err = "pack: file shorter than header";
        return false;
    }
    fp.seekg(0, std::ios::beg);
    uint8_t hdr[kHeaderBytes];
    fp.read((char*) hdr, kHeaderBytes);
    if (!fp || fp.gcount() != kHeaderBytes) {
        err = "pack: short header read";
        return false;
    }
    if (std::memcmp(hdr, kMagic, 8) != 0) {
        err = "pack: bad magic";
        return false;
    }
    const uint32_t version = rd32(hdr + 8);
    const uint32_t header_bytes = rd32(hdr + 12);
    const uint32_t flags = rd32(hdr + 16);
    const uint32_t reserved0 = rd32(hdr + 20);
    const uint64_t manifest_offset = rd64(hdr + 24);
    const uint64_t manifest_bytes = rd64(hdr + 32);
    const uint64_t tables_offset = rd64(hdr + 40);
    const uint64_t tables_bytes = rd64(hdr + 48);
    const uint64_t data_offset = rd64(hdr + 56);
    const uint64_t file_bytes = rd64(hdr + 64);
    const uint32_t alignment = rd32(hdr + 72);
    const uint32_t reserved1 = rd32(hdr + 76);
    if (version != kFormatVersion) {
        err = "pack: unsupported format version";
        return false;
    }
    if (header_bytes != kHeaderBytes) {
        err = "pack: bad header_bytes";
        return false;
    }
    if (flags != 0) {
        err = "pack: unsupported header flags";
        return false;
    }
    if (reserved0 != 0 || reserved1 != 0) {
        err = "pack: header reserved field is non-zero";
        return false;
    }
    if (alignment < 16 || alignment > (1u << 20) || (alignment & (alignment - 1)) != 0) {
        err = "pack: bad alignment";
        return false;
    }
    if (file_bytes != (uint64_t) sz) {
        err = "pack: file size != header file_bytes";
        return false;
    }
    if (data_offset < kHeaderBytes || data_offset % alignment != 0) {
        err = "pack: bad data_offset";
        return false;
    }
    if (!check_range(manifest_offset, manifest_bytes, kHeaderBytes, file_bytes, false, "manifest", err)) return false;
    if (!check_range(tables_offset, tables_bytes, kHeaderBytes, file_bytes, false, "tables", err)) return false;
    if (manifest_offset < kHeaderBytes || tables_offset < kHeaderBytes) {
        err = "pack: section overlaps header";
        return false;
    }
    if (data_offset > file_bytes) {
        err = "pack: data_offset past EOF";
        return false;
    }
    // Overlap checks among sections (non-empty ranges)
    auto overlaps = [](uint64_t a0, uint64_t a1, uint64_t b0, uint64_t b1) {
        return a0 < b1 && b0 < a1;
    };
    if (manifest_bytes && tables_bytes &&
        overlaps(manifest_offset, manifest_offset + manifest_bytes, tables_offset, tables_offset + tables_bytes)) {
        err = "pack: manifest/tables overlap";
        return false;
    }

    std::string manifest(manifest_bytes, '\0');
    if (manifest_bytes) {
        fp.seekg((std::streamoff) manifest_offset, std::ios::beg);
        fp.read(manifest.data(), (std::streamsize) manifest_bytes);
        if (!fp || (uint64_t) fp.gcount() != manifest_bytes) {
            err = "pack: short manifest read";
            return false;
        }
    }
    Json root;
    if (!parse_json(manifest, root, err)) return false;
    if (root.type != Json::Object) {
        err = "manifest: root is not an object";
        return false;
    }
    std::string fmt;
    int64_t mver = 0;
    if (!j_str(root, "format", fmt, err) || !j_int(root, "version", mver, err)) return false;
    if (fmt != "uh-exl3-pack" || mver != (int64_t) kFormatVersion) {
        err = "manifest: format/version mismatch";
        return false;
    }
    // model_config optional
    if (const Json* mc = root.get("model_config")) {
        if (mc->type != Json::Object && mc->type != Json::Null) {
            err = "manifest: model_config is not an object";
            return false;
        }
        next->model_config_json = json_text(*mc);
    }

    // ---- tensors
    const Json* tensors = root.get("tensors");
    if (!tensors || tensors->type != Json::Array) {
        err = "manifest: missing tensors array";
        return false;
    }
    for (size_t idx = 0; idx < tensors->arr.size(); ++idx) {
        const Json& t = tensors->arr[idx];
        if (t.type != Json::Object) {
            err = "manifest: tensor entry not object";
            return false;
        }
        std::string name, kind;
        if (!j_str(t, "name", name, err) || !j_str(t, "kind", kind, err)) return false;
        if (name.empty()) {
            err = "manifest: empty tensor name";
            return false;
        }
        std::string pfx = "tensor '" + name + "': ";
        if (kind == "exl3_matrix") {
            MatrixDesc m;
            m.name = name;
            int64_t k = 0, n = 0, k2 = 0, cb = 0, type_id = 0, po = 0, bo = 0, bb = 0;
            int64_t bias_off = 0, bias_bytes = 0;
            if (!j_int(t, "k", k, err) || !j_int(t, "n", n, err) || !j_int(t, "k2", k2, err) ||
                !j_int(t, "cb", cb, err) || !j_int(t, "type_id", type_id, err) ||
                !j_int(t, "blob_offset", bo, err) || !j_int(t, "blob_bytes", bb, err) ||
                !j_int(t, "placement", po, err) || !j_int(t, "bias_offset", bias_off, err, false) ||
                !j_int(t, "bias_bytes", bias_bytes, err, false)) {
                err = pfx + err;
                return false;
            }
            if (!i32_pos(k) || !i32_pos(n) || k % kHadamard || n % kHadamard) {
                err = pfx + "k/n must be positive multiples of 128 (int32-sized)";
                return false;
            }
            if (!i32_nonneg(k2) || k2 > 32 || !i32_nonneg(cb) || cb > 2 ||
                !cb_k2_valid((int) cb, (int) k2)) {
                err = pfx + "bad k2/cb";
                return false;
            }
            if (!i32_nonneg(type_id) || type_id > 65535) {
                err = pfx + "type_id out of range";
                return false;
            }
            const uint16_t expect_tid = exl3_type_id((int) cb, (int) k2);
            if (type_id != expect_tid) {
                err = pfx + "type_id does not match cb/k2";
                return false;
            }
            double kfield = 0.0;
            if (!j_double(t, "K", kfield, err, true)) {
                err = pfx + err;
                return false;
            }
            if (!std::isfinite(kfield) || std::fabs(kfield - K_of_k2((int) k2)) > 1e-9) {
                err = pfx + "K field disagrees with k2";
                return false;
            }
            if (!place_ok(po)) {
                err = pfx + "bad placement";
                return false;
            }
            if (bb < 0 || bo < 0 || bias_off < 0 || bias_bytes < 0) {
                err = pfx + "negative matrix blob/bias offset or size";
                return false;
            }
            if ((uint64_t) bb != matrix_blob_bytes((int) k, (int) n, (int) k2)) {
                err = pfx + "blob_bytes does not match geometry";
                return false;
            }
            if (!check_range((uint64_t) bo, (uint64_t) bb, data_offset, file_bytes, true, pfx.c_str(), err))
                return false;
            if (bias_bytes != 0) {
                if (bias_bytes != 2 * n) {
                    err = pfx + "bias_bytes != 2*n";
                    return false;
                }
                if (!check_range((uint64_t) bias_off, (uint64_t) bias_bytes, data_offset, file_bytes, true,
                                 pfx.c_str(), err))
                    return false;
            } else if (bias_off != 0) {
                err = pfx + "bias_offset set with zero bias_bytes";
                return false;
            }
            m.k = (int) k;
            m.n = (int) n;
            m.k2 = (int) k2;
            m.cb = (int) cb;
            m.type_id = (uint16_t) type_id;
            m.blob_offset = (uint64_t) bo;
            m.blob_bytes = (uint64_t) bb;
            m.placement = (int16_t) po;
            m.bias_offset = (uint64_t) bias_off;
            m.bias_bytes = (uint64_t) bias_bytes;
            next->matrices.push_back(std::move(m));
        } else if (kind == "dense") {
            DenseDesc d;
            d.name = name;
            int64_t po = 0, bo = 0, bb = 0, rows = 0, cols = 0;
            if (!j_str(t, "dtype", d.dtype, err) || !j_int(t, "blob_offset", bo, err) ||
                !j_int(t, "blob_bytes", bb, err) || !j_int(t, "placement", po, err) ||
                !j_int(t, "rows", rows, err, false) || !j_int(t, "cols", cols, err, false)) {
                err = pfx + err;
                return false;
            }
            if (d.dtype.empty() || !i32_nonneg(rows) || !i32_nonneg(cols) || bb < 0 || bo < 0 ||
                !place_ok(po)) {
                err = pfx + "bad dense fields";
                return false;
            }
            if (const Json* shp = t.get("shape")) {
                if (shp->type != Json::Array || shp->arr.empty()) {
                    err = pfx + "dense shape must be a non-empty array";
                    return false;
                }
                uint64_t elems = 1;
                for (const Json& dimj : shp->arr) {
                    if (dimj.type != Json::Int || dimj.i <= 0 || dimj.i > kMaxI32) {
                        err = pfx + "dense shape dimensions must be positive int32 integers";
                        return false;
                    }
                    if (!mul_u64(elems, (uint64_t) dimj.i, elems)) {
                        err = pfx + "dense shape product overflows";
                        return false;
                    }
                    d.shape.push_back((uint64_t) dimj.i);
                }
                uint64_t elem_bytes = 0;
                if (d.dtype == "F16" || d.dtype == "BF16") elem_bytes = 2;
                else if (d.dtype == "F32") elem_bytes = 4;
                if (elem_bytes != 0) {
                    uint64_t want = 0;
                    if (!mul_u64(elems, elem_bytes, want) || want != (uint64_t) bb) {
                        err = pfx + "dense shape*dtype size does not match blob_bytes";
                        return false;
                    }
                }
            }
            if (!check_range((uint64_t) bo, (uint64_t) bb, data_offset, file_bytes, true, pfx.c_str(), err))
                return false;
            d.rows = (uint64_t) rows;
            d.cols = (uint64_t) cols;
            d.blob_offset = (uint64_t) bo;
            d.blob_bytes = (uint64_t) bb;
            d.placement = (int16_t) po;
            next->dense.push_back(std::move(d));
        } else if (kind == "exl3_token_embedding") {
            EmbeddingDesc e;
            e.name = name;
            e.kind = EmbeddingKind::TokenEmbedding;
            int64_t rows = 0, dim = 0, K = 0, k2 = 0, groups = 0, row_words = 0, po = 0;
            int64_t row_off = 0, row_bytes = 0, signs_off = 0, signs_bytes = 0;
            bool swappable = true;
            if (!j_int(t, "rows", rows, err) || !j_int(t, "dim", dim, err) || !j_int(t, "K", K, err) ||
                !j_int(t, "k2", k2, err) || !j_int(t, "groups", groups, err) ||
                !j_int(t, "row_words", row_words, err) || !j_int(t, "row_offset", row_off, err) ||
                !j_int(t, "row_bytes", row_bytes, err) || !j_int(t, "signs_offset", signs_off, err) ||
                !j_int(t, "signs_bytes", signs_bytes, err) || !j_int(t, "placement", po, err) ||
                !j_bool(t, "swappable", swappable, err, false)) {
                err = pfx + err;
                return false;
            }
            if (!i32_pos(rows) || !i32_pos(dim) || !i32_nonneg(K) || K < 1 || K > 8 ||
                !i32_nonneg(k2) || k2 != 2 * K || !i32_pos(groups) || !i32_pos(row_words) ||
                row_off < 0 || row_bytes < 0 || signs_off < 0 || signs_bytes < 0) {
                err = pfx + "bad token embedding shape/K";
                return false;
            }
            const int64_t expect_groups = ((int64_t) dim + kEmbedGroupDim - 1) / kEmbedGroupDim;
            if (groups != expect_groups) {
                err = pfx + "groups != ceil(dim/256)";
                return false;
            }
            const int64_t ring_words = 1 + 16 * (int64_t) K;   // words_per_row(K, 256)
            uint64_t group_words = 0, row_span_expect = 0, sign_span = 0;
            if (!mul_u64((uint64_t) groups, (uint64_t) ring_words, group_words) ||
                (uint64_t) row_words != group_words ||
                !mul_u64(group_words, 2u, row_span_expect) ||
                (uint64_t) row_bytes != row_span_expect) {
                err = pfx + "row_words/row_bytes mismatch";
                return false;
            }
            if (!mul_u64((uint64_t) groups, (uint64_t) kEmbedGroupDim * 2u, sign_span) ||
                (uint64_t) signs_bytes != sign_span) {
                err = pfx + "signs_bytes mismatch";
                return false;
            }
            if (!place_ok(po)) {
                err = pfx + "bad placement";
                return false;
            }
            uint64_t row_span = 0;
            if (!mul_u64((uint64_t) rows, (uint64_t) row_bytes, row_span) ||
                !check_range((uint64_t) row_off, row_span, data_offset, file_bytes, true, pfx.c_str(), err))
                return false;
            if (!check_range((uint64_t) signs_off, (uint64_t) signs_bytes, data_offset, file_bytes, true,
                             pfx.c_str(), err))
                return false;
            e.rows = (int) rows;
            e.dim = (int) dim;
            e.K = (int) K;
            e.k2 = (int) k2;
            e.groups = (int) groups;
            e.row_words = (int) row_words;
            e.row_offset = (uint64_t) row_off;
            e.row_bytes = (uint64_t) row_bytes;
            e.signs_offset = (uint64_t) signs_off;
            e.signs_bytes = (uint64_t) signs_bytes;
            e.swappable = swappable;
            e.placement = (int16_t) po;
            next->embeddings.push_back(std::move(e));
        } else if (kind == "exl3_ngram_table") {
            EmbeddingDesc e;
            e.name = name;
            e.kind = EmbeddingKind::NgramTable;
            int64_t rows = 0, dim = 0, K = 0, k2 = 0, row_words = 0, po = 0, num_heads = 0;
            int64_t row_off = 0, row_bytes = 0;
            int64_t hb_off = 0, hb_bytes = 0, ho_off = 0, ho_bytes = 0, hv_off = 0, hv_bytes = 0;
            int64_t lm_off = 0, lm_bytes = 0;
            bool swappable = true;
            if (!j_int(t, "rows", rows, err) || !j_int(t, "dim", dim, err) || !j_int(t, "K", K, err) ||
                !j_int(t, "k2", k2, err) || !j_int(t, "row_words", row_words, err) ||
                !j_int(t, "row_offset", row_off, err) || !j_int(t, "row_bytes", row_bytes, err) ||
                !j_int(t, "num_heads", num_heads, err) || !j_int(t, "head_bias_offset", hb_off, err) ||
                !j_int(t, "head_bias_bytes", hb_bytes, err) ||
                !j_int(t, "head_offsets_offset", ho_off, err) ||
                !j_int(t, "head_offsets_bytes", ho_bytes, err) ||
                !j_int(t, "head_vocab_sizes_offset", hv_off, err) ||
                !j_int(t, "head_vocab_sizes_bytes", hv_bytes, err) ||
                !j_int(t, "layer_multipliers_offset", lm_off, err) ||
                !j_int(t, "layer_multipliers_bytes", lm_bytes, err) || !j_int(t, "placement", po, err) ||
                !j_bool(t, "swappable", swappable, err, false)) {
                err = pfx + err;
                return false;
            }
            if (!i32_pos(rows) || !i32_pos(dim) || !i32_nonneg(K) || K < 1 || K > 8 ||
                !i32_nonneg(k2) || k2 != 2 * K || !i32_pos(row_words) ||
                !i32_pos(num_heads) || row_off < 0 || row_bytes < 0 || hb_off < 0 || hb_bytes < 0 ||
                ho_off < 0 || ho_bytes < 0 || hv_off < 0 || hv_bytes < 0 || lm_off < 0 || lm_bytes < 0) {
                err = pfx + "bad ngram shape/K";
                return false;
            }
            uint64_t dk = 0;
            if (!mul_u64((uint64_t) dim, (uint64_t) K, dk) || dk % 16 != 0) {
                err = pfx + "bad ngram shape/K";
                return false;
            }
            const uint64_t expect_row_words = 1 + dk / 16;
            if (expect_row_words > (uint64_t) kMaxI32 || (uint64_t) row_words != expect_row_words) {
                err = pfx + "row_words mismatch";
                return false;
            }
            if ((uint64_t) row_bytes != 2u * (uint64_t) row_words) {
                err = pfx + "row_bytes mismatch";
                return false;
            }
            uint64_t nh_dim = 0, hb_need = 0, heads8 = 0;
            if (!mul_u64((uint64_t) num_heads, (uint64_t) dim, nh_dim) ||
                !mul_u64(nh_dim, 2u, hb_need) || !mul_u64((uint64_t) num_heads, 8u, heads8) ||
                (uint64_t) hb_bytes != hb_need || (uint64_t) ho_bytes != heads8 ||
                (uint64_t) hv_bytes != heads8 || lm_bytes < 0 || lm_bytes % 8 != 0) {
                err = pfx + "bad ngram aux sizes";
                return false;
            }
            if (!place_ok(po)) {
                err = pfx + "bad placement";
                return false;
            }
            uint64_t row_span = 0;
            if (!mul_u64((uint64_t) rows, (uint64_t) row_bytes, row_span) ||
                !check_range((uint64_t) row_off, row_span, data_offset, file_bytes, true, pfx.c_str(), err))
                return false;
            if (!check_range((uint64_t) hb_off, (uint64_t) hb_bytes, data_offset, file_bytes, true,
                             pfx.c_str(), err))
                return false;
            if (!check_range((uint64_t) ho_off, (uint64_t) ho_bytes, data_offset, file_bytes, true,
                             pfx.c_str(), err))
                return false;
            if (!check_range((uint64_t) hv_off, (uint64_t) hv_bytes, data_offset, file_bytes, true,
                             pfx.c_str(), err))
                return false;
            if (!check_range((uint64_t) lm_off, (uint64_t) lm_bytes, data_offset, file_bytes, true,
                             pfx.c_str(), err))
                return false;
            if (const Json* hj = t.get("hash")) {
                if (hj->type != Json::Object) {
                    err = pfx + "hash is not an object";
                    return false;
                }
                if (const Json* cbj = hj->get("codebook")) {
                    if (cbj->type != Json::String || cbj->s != "mul1") {
                        err = pfx + "ngram hash codebook must be 'mul1' in pack v1";
                        return false;
                    }
                }
                e.hash_json = json_text(*hj);
            }
            e.rows = (int) rows;
            e.dim = (int) dim;
            e.K = (int) K;
            e.k2 = (int) k2;
            e.row_words = (int) row_words;
            e.row_offset = (uint64_t) row_off;
            e.row_bytes = (uint64_t) row_bytes;
            e.num_heads = (int) num_heads;
            e.head_bias_offset = (uint64_t) hb_off;
            e.head_bias_bytes = (uint64_t) hb_bytes;
            e.head_offsets_offset = (uint64_t) ho_off;
            e.head_offsets_bytes = (uint64_t) ho_bytes;
            e.head_vocab_sizes_offset = (uint64_t) hv_off;
            e.head_vocab_sizes_bytes = (uint64_t) hv_bytes;
            e.layer_multipliers_offset = (uint64_t) lm_off;
            e.layer_multipliers_bytes = (uint64_t) lm_bytes;
            e.swappable = swappable;
            e.placement = (int16_t) po;
            next->embeddings.push_back(std::move(e));
        } else {
            err = pfx + "unknown tensor kind '" + kind + "'";
            return false;
        }
    }

    // ---- files (aux)
    if (const Json* files = root.get("files")) {
        if (files->type != Json::Array) {
            err = "manifest: files is not an array";
            return false;
        }
        for (const Json& f : files->arr) {
            if (f.type != Json::Object) {
                err = "manifest: file entry not object";
                return false;
            }
            AuxFile a;
            int64_t off = 0, bytes = 0;
            if (!j_str(f, "name", a.name, err) || !j_int(f, "blob_offset", off, err) ||
                !j_int(f, "blob_bytes", bytes, err)) {
                return false;
            }
            if (!safe_aux_name(a.name) || bytes < 0 || off < 0) {
                err = "manifest: bad/unsafe aux file entry '" + a.name + "'";
                return false;
            }
            for (const auto& prev : next->aux_files) {
                if (prev.name == a.name) {
                    err = "manifest: duplicate aux file name '" + a.name + "'";
                    return false;
                }
            }
            if (!check_range((uint64_t) off, (uint64_t) bytes, data_offset, file_bytes, true,
                             ("file '" + a.name + "'").c_str(), err))
                return false;
            a.offset = (uint64_t) off;
            a.bytes = (uint64_t) bytes;
            next->aux_files.push_back(std::move(a));
        }
    }

    // ---- expert layouts
    if (const Json* lays = root.get("expert_layouts")) {
        if (lays->type != Json::Array) {
            err = "manifest: expert_layouts is not an array";
            return false;
        }
        for (const Json& lo : lays->arr) {
            if (lo.type != Json::Object) {
                err = "manifest: expert layout not object";
                return false;
            }
            ExpertLayout lay;
            int64_t layer = 0, n_experts = 0, n_embd = 0, n_ff = 0, recbytes = 0, toff = 0, tbytes = 0;
            int64_t pdef = 0;
            if (!j_str(lo, "name", lay.name, err) || !j_int(lo, "layer", layer, err) ||
                !j_int(lo, "n_experts", n_experts, err) || !j_int(lo, "n_embd", n_embd, err) ||
                !j_int(lo, "n_ff", n_ff, err) || !j_int(lo, "record_bytes", recbytes, err) ||
                !j_int(lo, "table_offset", toff, err) || !j_int(lo, "table_bytes", tbytes, err) ||
                !j_int(lo, "placement_default", pdef, err, false)) {
                return false;
            }
            std::string pfx = "expert layout '" + lay.name + "': ";
            if (lay.name.empty()) {
                err = "expert layout: empty name";
                return false;
            }
            if (!i32_nonneg(layer) || !i32_pos(n_experts) || !i32_pos(n_embd) || !i32_pos(n_ff) ||
                n_embd % kHadamard || n_ff % kHadamard) {
                err = pfx + "bad expert/layer dims";
                return false;
            }
            if (recbytes != (int64_t) kExpertRecordBytes) {
                err = pfx + "record_bytes != 32";
                return false;
            }
            if (n_experts > (int64_t) (UINT64_MAX / kExpertRecordBytes) ||
                tbytes != n_experts * (int64_t) kExpertRecordBytes) {
                err = pfx + "table_bytes != n_experts*32";
                return false;
            }
            if (!place_ok(pdef)) {
                err = pfx + "bad placement_default";
                return false;
            }
            if (toff < 0 || tbytes < 0 ||
                (uint64_t) toff < tables_offset ||
                (uint64_t) toff + (uint64_t) tbytes < (uint64_t) toff ||
                (uint64_t) toff + (uint64_t) tbytes > tables_offset + tables_bytes) {
                err = pfx + "expert table not contained in header tables section";
                return false;
            }
            for (const auto& prev : next->expert_layouts) {
                if (prev.layer == (int) layer) {
                    err = pfx + "duplicate expert layout layer";
                    return false;
                }
            }
            // roles array
            const Json* roles = lo.get("roles");
            if (!roles || roles->type != Json::Array || roles->arr.size() != 3) {
                err = pfx + "roles array must have 3 entries";
                return false;
            }
            lay.roles.clear();
            for (const Json& ro : roles->arr) {
                ExpertRole r;
                int64_t rk = 0, rn = 0;
                std::string src;
                if (!j_str(ro, "role", r.role, err) || !j_int(ro, "k", rk, err) || !j_int(ro, "n", rn, err) ||
                    !j_str(ro, "type_source", src, err)) {
                    return false;
                }
                if ((src != "gu_type" && src != "d_type") || !i32_pos(rk) || !i32_pos(rn)) {
                    err = pfx + "bad role type_source/dims";
                    return false;
                }
                r.k = (int) rk;
                r.n = (int) rn;
                r.uses_gu = (src == "gu_type");
                lay.roles.push_back(r);
            }
            if (lay.roles[0].role != "gate" || lay.roles[1].role != "up" || lay.roles[2].role != "down" ||
                lay.roles[0].uses_gu != true || lay.roles[1].uses_gu != true ||
                lay.roles[2].uses_gu != false || lay.roles[0].k != (int) n_embd ||
                lay.roles[0].n != (int) n_ff || lay.roles[1].k != (int) n_embd ||
                lay.roles[1].n != (int) n_ff || lay.roles[2].k != (int) n_ff ||
                lay.roles[2].n != (int) n_embd) {
                err = pfx + "roles must be gate[k=n_embd,n=n_ff], up[same], down[k=n_ff,n=n_embd]";
                return false;
            }
            lay.layer = (int) layer;
            lay.n_experts = (int) n_experts;
            lay.n_embd = (int) n_embd;
            lay.n_ff = (int) n_ff;
            lay.record_bytes = (uint32_t) recbytes;
            lay.table_offset = (uint64_t) toff;
            lay.table_bytes = (uint64_t) tbytes;
            lay.placement_default = (int16_t) pdef;
            // read records
            std::vector<uint8_t> raw((size_t) tbytes);
            if (tbytes > 0) {
                fp.clear();
                fp.seekg((std::streamoff) toff, std::ios::beg);
                fp.read((char*) raw.data(), (std::streamsize) tbytes);
                if (!fp || (int64_t) fp.gcount() != tbytes) {
                    err = pfx + "short layout table read";
                    return false;
                }
            }
            lay.records.resize((size_t) n_experts);
            for (int e = 0; e < (int) n_experts; ++e) {
                ExpertRecord r;
                read_expert_record(raw.data() + (size_t) e * 32, r);
                int gcb = 0, gk2 = 0, dcb = 0, dk2 = 0;
                if (!parse_exl3_type_id(r.gu_type, gcb, gk2) || !parse_exl3_type_id(r.d_type, dcb, dk2)) {
                    err = pfx + "invalid expert type tag";
                    return false;
                }
                if (!place_ok(r.placement) || r.flags != 0 || r.reserved != 0) {
                    err = pfx + "bad record placement/flags/reserved";
                    return false;
                }
                const uint64_t gate_bytes = matrix_blob_bytes((int) n_embd, (int) n_ff, gk2);
                const uint64_t up_bytes = gate_bytes;
                const uint64_t down_bytes = matrix_blob_bytes((int) n_ff, (int) n_embd, dk2);
                const uint64_t expect_gate_up = align_up(gate_bytes, 64) + align_up(up_bytes, 64);
                if (r.gate_up_bytes != expect_gate_up) {
                    err = pfx + "gate_up_bytes mismatch";
                    return false;
                }
                if (r.blob_bytes != expect_gate_up + down_bytes) {
                    err = pfx + "blob_bytes mismatch";
                    return false;
                }
                if (r.offset % 64 != 0) {
                    err = pfx + "expert offset not 64-byte aligned";
                    return false;
                }
                if (!check_range(r.offset, r.blob_bytes, data_offset, file_bytes, true, pfx.c_str(), err))
                    return false;
                lay.records[(size_t) e] = r;
            }
            next->expert_layouts.push_back(std::move(lay));
        }
    }

    // ---- duplicate name check across matrices/embeddings/dense
    {
        std::set<std::string> names;
        auto addname = [&](const std::string& nm, const char* what) -> bool {
            if (!names.insert(nm).second) {
                err = std::string("duplicate tensor name '") + nm + "' (" + what + ")";
                return false;
            }
            return true;
        };
        for (const auto& m : next->matrices)
            if (!addname(m.name, "matrix")) return false;
        for (const auto& d : next->dense)
            if (!addname(d.name, "dense")) return false;
        for (const auto& e : next->embeddings)
            if (!addname(e.name, "embedding")) return false;
    }

    // commit impl state transactionally: only a fully validated pack replaces the previous one
    next->version = version;
    next->alignment = alignment;
    next->flags = flags;
    next->file_bytes = file_bytes;
    next->manifest_offset = manifest_offset;
    next->manifest_bytes = manifest_bytes;
    next->tables_offset = tables_offset;
    next->tables_bytes = tables_bytes;
    next->data_offset = data_offset;
    next->raw_manifest = std::move(manifest);
    next->fp = std::move(fp);
    next->open = true;
    close();
    im_ = std::move(next);
    return true;
}

bool PackReader::read_matrix_blob(const MatrixDesc& m, std::vector<uint8_t>& out, std::string& err) const {
    if (m.blob_bytes == 0 || m.blob_bytes > (1ull << 34)) {
        err = "matrix blob: bad size";
        return false;
    }
    out.resize((size_t) m.blob_bytes);
    return read_at(m.blob_offset, out.data(), out.size(), err);
}
bool PackReader::read_dense(const DenseDesc& d, std::vector<uint8_t>& out, std::string& err) const {
    if (d.blob_bytes > (1ull << 34)) {
        err = "dense blob: bad size";
        return false;
    }
    out.resize((size_t) d.blob_bytes);
    return read_at(d.blob_offset, out.data(), out.size(), err);
}
bool PackReader::decode_inner_f16(const MatrixDesc& m, std::vector<uint16_t>& out, std::string& err) const {
    std::vector<uint8_t> blob;
    if (!read_matrix_blob(m, blob, err)) return false;
    out.resize((size_t) m.k * (size_t) m.n);
    return decode_matrix_inner_f16(m.k, m.n, m.k2, m.cb, blob.data(), blob.size(), out.data(), err);
}
bool PackReader::decode_inner_f32(const MatrixDesc& m, std::vector<float>& out, std::string& err) const {
    std::vector<uint8_t> blob;
    if (!read_matrix_blob(m, blob, err)) return false;
    out.resize((size_t) m.k * (size_t) m.n);
    return decode_matrix_inner_f32(m.k, m.n, m.k2, m.cb, blob.data(), blob.size(), out.data(), err);
}
bool PackReader::decode_weight_f32(const MatrixDesc& m, std::vector<float>& out, std::string& err) const {
    std::vector<uint8_t> blob;
    if (!read_matrix_blob(m, blob, err)) return false;
    out.resize((size_t) m.k * (size_t) m.n);
    return decode_matrix_weight_f32(m.k, m.n, m.k2, m.cb, blob.data(), blob.size(), out.data(), err);
}

bool PackReader::decode_embedding_rows(const EmbeddingDesc& e, const uint32_t* rows, int nrows,
                                       std::vector<float>& out, std::string& err) const {
    if (!rows || nrows < 0) {
        err = "embedding decode: bad arguments";
        return false;
    }
    out.assign((size_t) nrows * (size_t) e.dim, 0.0f);
    if (nrows == 0) return true;
    if (e.kind == EmbeddingKind::TokenEmbedding) {
        std::vector<uint16_t> signs((size_t) e.groups * kEmbedGroupDim);
        {
            std::vector<uint8_t> raw((size_t) e.signs_bytes);
            if (!read_at(e.signs_offset, raw.data(), raw.size(), err)) return false;
            for (size_t i = 0; i < signs.size(); ++i) signs[i] = rd16(raw.data() + i * 2);
        }
        const int ring_words = 1 + 16 * e.K;
        std::vector<uint16_t> ring((size_t) e.row_words);
        std::vector<uint16_t> states(kEmbedGroupDim);
        std::vector<float> vec(kEmbedGroupDim);
        for (int r = 0; r < nrows; ++r) {
            const uint32_t row = rows[r];
            if ((int) row >= e.rows) {
                err = "embedding decode: row out of range";
                return false;
            }
            std::vector<uint8_t> raw((size_t) e.row_bytes);
            if (!read_at(e.row_offset + (uint64_t) row * e.row_bytes, raw.data(), raw.size(), err)) return false;
            for (int i = 0; i < e.row_words; ++i) ring[(size_t) i] = rd16(raw.data() + (size_t) i * 2);
            float* dst = out.data() + (size_t) r * (size_t) e.dim;
            for (int g = 0; g < e.groups; ++g) {
                const uint16_t* rw = ring.data() + (size_t) g * (size_t) ring_words;
                const float scale = f32_from_f16(rw[0]);
                unpack_ring_states(e.K, kEmbedGroupDim, rw, states.data());
                for (int i = 0; i < kEmbedGroupDim; ++i)
                    vec[(size_t) i] = codebook_value_f32(kCbMul1, states[(size_t) i]) * scale;
                hadamard_inplace(vec.data(), kEmbedGroupDim);
                const uint16_t* sg = signs.data() + (size_t) g * kEmbedGroupDim;
                const int base = g * kEmbedGroupDim;
                for (int i = 0; i < kEmbedGroupDim; ++i) {
                    const int col = base + i;
                    if (col >= e.dim) break;
                    dst[col] = vec[(size_t) i] * f32_from_f16(sg[i]);
                }
            }
        }
        return true;
    }
    // ngram table
    if (e.num_heads <= 0) {
        err = "ngram decode: no heads";
        return false;
    }
    std::vector<int64_t> head_offsets((size_t) e.num_heads);
    std::vector<uint16_t> head_bias((size_t) e.num_heads * (size_t) e.dim);
    {
        std::vector<uint8_t> raw((size_t) e.head_offsets_bytes);
        if (!read_at(e.head_offsets_offset, raw.data(), raw.size(), err)) return false;
        for (int h = 0; h < e.num_heads; ++h) head_offsets[(size_t) h] = (int64_t) rd64(raw.data() + (size_t) h * 8);
        raw.resize((size_t) e.head_bias_bytes);
        if (!read_at(e.head_bias_offset, raw.data(), raw.size(), err)) return false;
        for (size_t i = 0; i < head_bias.size(); ++i) head_bias[i] = rd16(raw.data() + i * 2);
    }
    std::vector<uint16_t> ring((size_t) e.row_words);
    std::vector<uint16_t> states((size_t) e.dim);
    for (int r = 0; r < nrows; ++r) {
        const uint32_t row = rows[r];
        if ((int) row >= e.rows) {
            err = "ngram decode: row out of range";
            return false;
        }
        // head = searchsorted(head_offsets, row, right=True) - 1, clamped [0, num_heads-1]
        int head = (int) (std::upper_bound(head_offsets.begin(), head_offsets.end(), (int64_t) row) -
                          head_offsets.begin()) -
                   1;
        if (head < 0) head = 0;
        if (head >= e.num_heads) head = e.num_heads - 1;
        std::vector<uint8_t> raw((size_t) e.row_bytes);
        if (!read_at(e.row_offset + (uint64_t) row * e.row_bytes, raw.data(), raw.size(), err)) return false;
        for (int i = 0; i < e.row_words; ++i) ring[(size_t) i] = rd16(raw.data() + (size_t) i * 2);
        const float scale = f32_from_f16(ring[0]);
        unpack_ring_states(e.K, e.dim, ring.data(), states.data());
        float* dst = out.data() + (size_t) r * (size_t) e.dim;
        const uint16_t* bias = head_bias.data() + (size_t) head * (size_t) e.dim;
        for (int i = 0; i < e.dim; ++i) {
            dst[i] = codebook_value_f32(kCbMul1, states[(size_t) i]) * scale + f32_from_f16(bias[i]);
        }
    }
    return true;
}

bool PackReader::expert_matrix_desc(const ExpertLayout& lay, int expert, int role, MatrixDesc& out,
                                    std::string& err) const {
    if (expert < 0 || expert >= lay.n_experts) {
        err = "expert_matrix_desc: expert out of range";
        return false;
    }
    if (role < 0 || role >= 3 || lay.roles.size() != 3) {
        err = "expert_matrix_desc: bad role";
        return false;
    }
    const ExpertRecord& r = lay.records[(size_t) expert];
    const ExpertRole& rl = lay.roles[(size_t) role];
    const uint16_t tid = rl.uses_gu ? r.gu_type : r.d_type;
    int cb = 0, k2 = 0;
    if (!parse_exl3_type_id(tid, cb, k2)) {
        err = "expert_matrix_desc: bad type";
        return false;
    }
    uint64_t rel = 0;
    if (role == 0) rel = 0;
    else if (role == 1) {
        int gcb0 = 0, gk2 = 0;
        parse_exl3_type_id(r.gu_type, gcb0, gk2);
        rel = align_up(matrix_blob_bytes(lay.n_embd, lay.n_ff, gk2), 64);
    } else {
        rel = (uint64_t) r.gate_up_bytes;
    }
    out = MatrixDesc{};
    out.name = lay.name + "." + std::to_string(expert) + "." + rl.role;
    out.k = rl.k;
    out.n = rl.n;
    out.k2 = k2;
    out.cb = cb;
    out.type_id = tid;
    out.blob_offset = r.offset + rel;
    out.blob_bytes = matrix_blob_bytes(rl.k, rl.n, k2);
    out.placement = r.placement;
    if (out.blob_offset + out.blob_bytes > r.offset + r.blob_bytes) {
        err = "expert_matrix_desc: matrix exceeds expert blob";
        return false;
    }
    return true;
}

// ------------------------------------------------------------------------------------------------
// Writer implementation
struct PackWriter::Impl {
    std::string model_config;
    std::string source_json;
    std::vector<MatrixInput> matrices;
    std::vector<DenseInput> dense;
    std::vector<TokenEmbeddingInput> token_embeddings;
    std::vector<NgramTableInput> ngram_tables;
    std::vector<ExpertLayerInput> expert_layers;
    std::vector<AuxFileInput> aux_files;
};

PackWriter::PackWriter() : im_(std::make_unique<Impl>()) {}
PackWriter::~PackWriter() = default;
void PackWriter::set_model_config_json(const std::string& json) { im_->model_config = json; }
void PackWriter::set_source_json(const std::string& json) { im_->source_json = json; }
void PackWriter::add_matrix(const MatrixInput& m) { im_->matrices.push_back(m); }
void PackWriter::add_dense(const DenseInput& d) { im_->dense.push_back(d); }
void PackWriter::add_token_embedding(const TokenEmbeddingInput& e) { im_->token_embeddings.push_back(e); }
void PackWriter::add_ngram_table(const NgramTableInput& n) { im_->ngram_tables.push_back(n); }
void PackWriter::add_expert_layer(const ExpertLayerInput& lay) { im_->expert_layers.push_back(lay); }
void PackWriter::add_aux_file(const AuxFileInput& f) { im_->aux_files.push_back(f); }

namespace {

struct BlobSink {
    std::vector<uint8_t> data;
    uint64_t base = 128;
    uint64_t add(const std::vector<uint8_t>& bytes) {
        const uint64_t rel = align_up(data.size(), 64);
        data.resize((size_t) rel, 0);
        data.insert(data.end(), bytes.begin(), bytes.end());
        return base + rel;
    }
};

std::string type_name(int cb, int k2) {
    char buf[64];
    double K = K_of_k2(k2);
    if (std::floor(K) == K) std::snprintf(buf, sizeof(buf), "exl3_k%g_cb%d", K, cb);
    else std::snprintf(buf, sizeof(buf), "exl3_k%.1f_cb%d", K, cb);
    return buf;
}

}  // namespace

bool PackWriter::write(const std::string& path, std::string& err) const {
    err.clear();
    // deterministic ordering
    std::vector<MatrixInput> matrices = im_->matrices;
    std::sort(matrices.begin(), matrices.end(),
              [](const MatrixInput& a, const MatrixInput& b) { return a.name < b.name; });
    std::vector<DenseInput> dense = im_->dense;
    std::sort(dense.begin(), dense.end(),
              [](const DenseInput& a, const DenseInput& b) { return a.name < b.name; });
    std::vector<ExpertLayerInput> elites = im_->expert_layers;
    std::sort(elites.begin(), elites.end(),
              [](const ExpertLayerInput& a, const ExpertLayerInput& b) { return a.layer < b.layer; });
    std::vector<AuxFileInput> aux = im_->aux_files;
    std::sort(aux.begin(), aux.end(),
              [](const AuxFileInput& a, const AuxFileInput& b) { return a.name < b.name; });

    BlobSink sink;
    std::set<std::pair<int, int>> used_types;   // (cb, k2)

    Json manifest = Json::make_obj();
    manifest.set("format", Json::make_str("uh-exl3-pack"));
    manifest.set("version", Json::make_int(kFormatVersion));
    {
        Json ex = Json::make_obj();
        ex.set("tile", Json::make_str("16x16"));
        ex.set("steps", Json::make_int(256));
        ex.set("hadamard", Json::make_int(kHadamard));
        Json cbs = Json::make_obj();
        cbs.set("0", Json::make_str("3inst"));
        cbs.set("1", Json::make_str("mcg"));
        cbs.set("2", Json::make_str("mul1"));
        ex.set("codebooks", cbs);
        ex.set("type_id", Json::make_str("0xE300|(cb<<5)|k2"));
        ex.set("ring", Json::make_str("ngram_codec"));
        manifest.set("exl3", ex);
    }
    if (!im_->model_config.empty()) {
        Json mc;
        std::string perr;
        if (!parse_json(im_->model_config, mc, perr)) {
            err = "writer: model_config JSON invalid: " + perr;
            return false;
        }
        manifest.set("model_config", mc);
    }
    if (!im_->source_json.empty()) {
        Json src;
        std::string perr;
        if (!parse_json(im_->source_json, src, perr)) {
            err = "writer: source JSON invalid: " + perr;
            return false;
        }
        manifest.set("source", src);
    }

    Json tensors = Json::make_arr();
    std::set<std::string> tensor_names;
    auto claim_tensor_name = [&](const std::string& nm, const char* what) -> bool {
        if (nm.empty()) {
            err = std::string("writer: empty ") + what + " name";
            return false;
        }
        if (!tensor_names.insert(nm).second) {
            err = std::string("writer: duplicate tensor name '") + nm + "' (" + what + ")";
            return false;
        }
        return true;
    };
    // ---- matrices
    for (const auto& m : matrices) {
        if (!claim_tensor_name(m.name, "matrix")) return false;
        if (m.k <= 0 || m.n <= 0 || m.k % kHadamard || m.n % kHadamard) {
            err = "writer: matrix '" + m.name + "' bad dims";
            return false;
        }
        if (!cb_k2_valid(m.cb, m.k2)) {
            err = "writer: matrix '" + m.name + "' bad k2/cb";
            return false;
        }
        const size_t expect_tw = (size_t) (m.k / 16) * (size_t) (m.n / 16) * trellis_words16(m.k2);
        if ((int) m.suh_bits.size() != m.k || (int) m.svh_bits.size() != m.n ||
            m.trellis_words.size() != expect_tw) {
            err = "writer: matrix '" + m.name + "' component sizes mismatch";
            return false;
        }
        std::vector<uint8_t> blob;
        if (!encode_matrix_blob(m.k, m.n, m.k2, m.cb, m.suh_bits.data(), m.svh_bits.data(),
                                m.trellis_words.data(), blob, err))
            return false;
        const uint64_t off = sink.add(blob);
        Json t = Json::make_obj();
        t.set("name", Json::make_str(m.name));
        t.set("kind", Json::make_str("exl3_matrix"));
        t.set("k", Json::make_int(m.k));
        t.set("n", Json::make_int(m.n));
        // K as int when integer, else double
        if (m.k2 % 2 == 0) t.set("K", Json::make_int(m.k2 / 2));
        else t.set("K", Json::make_double(K_of_k2(m.k2)));
        t.set("k2", Json::make_int(m.k2));
        t.set("cb", Json::make_int(m.cb));
        t.set("type_id", Json::make_int(exl3_type_id(m.cb, m.k2)));
        t.set("blob_offset", Json::make_int((int64_t) off));
        t.set("blob_bytes", Json::make_int((int64_t) blob.size()));
        t.set("placement", Json::make_int(m.placement));
        if (!m.bias_f16.empty()) {
            if (m.bias_f16.size() != (size_t) 2 * m.n) {
                err = "writer: matrix '" + m.name + "' bias size mismatch";
                return false;
            }
            const uint64_t boff = sink.add(m.bias_f16);
            t.set("bias_offset", Json::make_int((int64_t) boff));
            t.set("bias_bytes", Json::make_int((int64_t) m.bias_f16.size()));
        } else {
            t.set("bias_offset", Json::make_int(0));
            t.set("bias_bytes", Json::make_int(0));
        }
        tensors.push(t);
        used_types.insert({m.cb, m.k2});
    }
    // ---- dense
    for (const auto& d : dense) {
        if (!claim_tensor_name(d.name, "dense")) return false;
        if (d.dtype.empty()) {
            err = "writer: dense tensor missing dtype";
            return false;
        }
        if (!place_ok(d.placement)) {
            err = "writer: dense tensor '" + d.name + "' bad placement";
            return false;
        }
        if (d.rows > (uint64_t) kMaxI32 || d.cols > (uint64_t) kMaxI32) {
            err = "writer: dense tensor '" + d.name + "' rows/cols out of range";
            return false;
        }
        if (!d.shape.empty()) {
            uint64_t elems = 1;
            for (uint64_t dim : d.shape) {
                if (dim == 0 || dim > (uint64_t) kMaxI32) {
                    err = "writer: dense tensor '" + d.name + "' bad shape dimension";
                    return false;
                }
                if (!mul_u64(elems, dim, elems)) {
                    err = "writer: dense tensor '" + d.name + "' shape overflows";
                    return false;
                }
            }
            uint64_t eb = 0;
            if (d.dtype == "F16" || d.dtype == "BF16") eb = 2;
            else if (d.dtype == "F32") eb = 4;
            if (eb != 0) {
                uint64_t want = 0;
                if (!mul_u64(elems, eb, want) || want != d.bytes.size()) {
                    err = "writer: dense tensor '" + d.name + "' shape*dtype != bytes";
                    return false;
                }
            }
        }
        const uint64_t off = sink.add(d.bytes);
        Json t = Json::make_obj();
        t.set("name", Json::make_str(d.name));
        t.set("kind", Json::make_str("dense"));
        t.set("dtype", Json::make_str(d.dtype));
        t.set("rows", Json::make_int((int64_t) d.rows));
        t.set("cols", Json::make_int((int64_t) d.cols));
        if (!d.shape.empty()) {
            Json sj = Json::make_arr();
            for (uint64_t dim : d.shape) sj.push(Json::make_int((int64_t) dim));
            t.set("shape", sj);
        }
        t.set("blob_offset", Json::make_int((int64_t) off));
        t.set("blob_bytes", Json::make_int((int64_t) d.bytes.size()));
        t.set("placement", Json::make_int(d.placement));
        tensors.push(t);
    }
    // ---- token embeddings (sorted by name? preserve insertion; sort copy)
    std::vector<TokenEmbeddingInput> tembs = im_->token_embeddings;
    std::sort(tembs.begin(), tembs.end(),
              [](const TokenEmbeddingInput& a, const TokenEmbeddingInput& b) { return a.name < b.name; });
    for (const auto& e : tembs) {
        if (!claim_tensor_name(e.name, "token embedding")) return false;
        if (!i32_pos(e.rows) || !i32_pos(e.dim) || e.K < 1 || e.K > 8 || e.groups < 0 ||
            e.groups > kMaxI32) {
            err = "writer: token embedding '" + e.name + "' bad shape/K";
            return false;
        }
        const int64_t expect_groups = ((int64_t) e.dim + kEmbedGroupDim - 1) / kEmbedGroupDim;
        const int64_t groups = e.groups > 0 ? e.groups : expect_groups;
        if (groups != expect_groups || groups > kMaxI32) {
            err = "writer: token embedding '" + e.name + "' groups != ceil(dim/256)";
            return false;
        }
        const int64_t ring_words = 1 + 16 * (int64_t) e.K;
        uint64_t groups_ring = 0, expect_trellis = 0, expect_signs = 0;
        if (!mul_u64((uint64_t) groups, (uint64_t) ring_words, groups_ring) ||
            groups_ring > (uint64_t) kMaxI32) {
            err = "writer: token embedding '" + e.name + "' row_words overflow";
            return false;
        }
        const int64_t row_words = (int64_t) groups_ring;
        if (!mul_u64((uint64_t) e.rows, (uint64_t) row_words, expect_trellis) ||
            e.trellis_words.size() != (size_t) expect_trellis) {
            err = "writer: token embedding '" + e.name + "' trellis size mismatch";
            return false;
        }
        if (!mul_u64((uint64_t) groups, (uint64_t) kEmbedGroupDim, expect_signs) ||
            e.signs_bits.size() != (size_t) expect_signs) {
            err = "writer: token embedding '" + e.name + "' signs size mismatch";
            return false;
        }
        if (!place_ok(e.placement)) {
            err = "writer: token embedding '" + e.name + "' bad placement";
            return false;
        }
        std::vector<uint8_t> trellis_bytes(e.trellis_words.size() * 2);
        for (size_t i = 0; i < e.trellis_words.size(); ++i) wr16(trellis_bytes.data() + i * 2, e.trellis_words[i]);
        std::vector<uint8_t> signs_bytes(e.signs_bits.size() * 2);
        for (size_t i = 0; i < e.signs_bits.size(); ++i) wr16(signs_bytes.data() + i * 2, e.signs_bits[i]);
        const uint64_t roff = sink.add(trellis_bytes);
        const uint64_t soff = sink.add(signs_bytes);
        Json t = Json::make_obj();
        t.set("name", Json::make_str(e.name));
        t.set("kind", Json::make_str("exl3_token_embedding"));
        t.set("rows", Json::make_int(e.rows));
        t.set("dim", Json::make_int(e.dim));
        t.set("K", Json::make_int(e.K));
        t.set("k2", Json::make_int(2 * e.K));
        t.set("groups", Json::make_int(groups));
        t.set("row_words", Json::make_int(row_words));
        t.set("row_offset", Json::make_int((int64_t) roff));
        t.set("row_bytes", Json::make_int((int64_t) row_words * 2));
        t.set("signs_offset", Json::make_int((int64_t) soff));
        t.set("signs_bytes", Json::make_int((int64_t) signs_bytes.size()));
        t.set("swappable", Json::make_bool(e.swappable));
        t.set("placement", Json::make_int(e.placement));
        tensors.push(t);
        used_types.insert({kCbMul1, 2 * e.K});
    }
    // ---- ngram tables
    std::vector<NgramTableInput> ngrams = im_->ngram_tables;
    std::sort(ngrams.begin(), ngrams.end(),
              [](const NgramTableInput& a, const NgramTableInput& b) { return a.name < b.name; });
    for (const auto& n : ngrams) {
        if (!claim_tensor_name(n.name, "ngram table")) return false;
        if (!i32_pos(n.rows) || !i32_pos(n.dim) || n.K < 1 || n.K > 8 || !i32_pos(n.num_heads)) {
            err = "writer: ngram table '" + n.name + "' bad shape/K/heads";
            return false;
        }
        const int64_t dk = (int64_t) n.dim * (int64_t) n.K;
        if (dk % 16 != 0) {
            err = "writer: ngram table '" + n.name + "' dim*K not a multiple of 16";
            return false;
        }
        const int64_t row_words64 = 1 + dk / 16;
        if (row_words64 > kMaxI32) {
            err = "writer: ngram table '" + n.name + "' row_words overflow";
            return false;
        }
        const int row_words = (int) row_words64;
        uint64_t expect_trellis = 0, expect_bias = 0;
        if (!mul_u64((uint64_t) n.rows, (uint64_t) row_words, expect_trellis) ||
            n.trellis_words.size() != (size_t) expect_trellis) {
            err = "writer: ngram table '" + n.name + "' trellis size mismatch";
            return false;
        }
        if (!mul_u64((uint64_t) n.num_heads, (uint64_t) n.dim, expect_bias) ||
            n.head_bias_bits.size() != (size_t) expect_bias ||
            n.head_offsets.size() != (size_t) n.num_heads ||
            n.head_vocab_sizes.size() != (size_t) n.num_heads || n.layer_multipliers.empty()) {
            err = "writer: ngram table '" + n.name + "' aux size mismatch";
            return false;
        }
        if (!place_ok(n.placement)) {
            err = "writer: ngram table '" + n.name + "' bad placement";
            return false;
        }
        std::vector<uint8_t> row_bytes(n.trellis_words.size() * 2);
        for (size_t i = 0; i < n.trellis_words.size(); ++i) wr16(row_bytes.data() + i * 2, n.trellis_words[i]);
        std::vector<uint8_t> hb_bytes(n.head_bias_bits.size() * 2);
        for (size_t i = 0; i < n.head_bias_bits.size(); ++i) wr16(hb_bytes.data() + i * 2, n.head_bias_bits[i]);
        std::vector<uint8_t> ho_bytes((size_t) n.num_heads * 8);
        std::vector<uint8_t> hv_bytes((size_t) n.num_heads * 8);
        for (int h = 0; h < n.num_heads; ++h) {
            wr64(ho_bytes.data() + (size_t) h * 8, (uint64_t) n.head_offsets[(size_t) h]);
            wr64(hv_bytes.data() + (size_t) h * 8, (uint64_t) n.head_vocab_sizes[(size_t) h]);
        }
        std::vector<uint8_t> lm_bytes(n.layer_multipliers.size() * 8);
        for (size_t i = 0; i < n.layer_multipliers.size(); ++i)
            wr64(lm_bytes.data() + i * 8, (uint64_t) n.layer_multipliers[i]);
        const uint64_t roff = sink.add(row_bytes);
        const uint64_t hboff = sink.add(hb_bytes);
        const uint64_t hoo = sink.add(ho_bytes);
        const uint64_t hvo = sink.add(hv_bytes);
        const uint64_t lmo = sink.add(lm_bytes);
        Json t = Json::make_obj();
        t.set("name", Json::make_str(n.name));
        t.set("kind", Json::make_str("exl3_ngram_table"));
        t.set("rows", Json::make_int(n.rows));
        t.set("dim", Json::make_int(n.dim));
        t.set("K", Json::make_int(n.K));
        t.set("k2", Json::make_int(2 * n.K));
        t.set("row_words", Json::make_int(row_words));
        t.set("row_offset", Json::make_int((int64_t) roff));
        t.set("row_bytes", Json::make_int((int64_t) row_words * 2));
        t.set("num_heads", Json::make_int(n.num_heads));
        t.set("head_bias_offset", Json::make_int((int64_t) hboff));
        t.set("head_bias_bytes", Json::make_int((int64_t) hb_bytes.size()));
        t.set("head_offsets_offset", Json::make_int((int64_t) hoo));
        t.set("head_offsets_bytes", Json::make_int((int64_t) ho_bytes.size()));
        t.set("head_vocab_sizes_offset", Json::make_int((int64_t) hvo));
        t.set("head_vocab_sizes_bytes", Json::make_int((int64_t) hv_bytes.size()));
        t.set("layer_multipliers_offset", Json::make_int((int64_t) lmo));
        t.set("layer_multipliers_bytes", Json::make_int((int64_t) lm_bytes.size()));
        t.set("swappable", Json::make_bool(n.swappable));
        t.set("placement", Json::make_int(n.placement));
        if (!n.hash_json.empty()) {
            Json hj;
            std::string perr;
            if (!parse_json(n.hash_json, hj, perr)) {
                err = "writer: ngram hash JSON invalid: " + perr;
                return false;
            }
            if (hj.type != Json::Object) {
                err = "writer: ngram hash JSON must be an object";
                return false;
            }
            if (const Json* cbj = hj.get("codebook")) {
                if (cbj->type != Json::String || cbj->s != "mul1") {
                    err = "writer: ngram hash codebook must be 'mul1' in pack v1";
                    return false;
                }
            }
            t.set("hash", hj);
        }
        tensors.push(t);
        used_types.insert({kCbMul1, 2 * n.K});
    }
    manifest.set("tensors", tensors);

    // ---- aux files
    if (!aux.empty()) {
        Json files = Json::make_arr();
        std::set<std::string> aux_names;
        for (const auto& f : aux) {
            if (!safe_aux_name(f.name)) {
                err = "writer: unsafe aux file name '" + f.name + "'";
                return false;
            }
            if (!aux_names.insert(f.name).second) {
                err = "writer: duplicate aux file name '" + f.name + "'";
                return false;
            }
            const uint64_t off = sink.add(f.bytes);
            Json fj = Json::make_obj();
            fj.set("name", Json::make_str(f.name));
            fj.set("blob_offset", Json::make_int((int64_t) off));
            fj.set("blob_bytes", Json::make_int((int64_t) f.bytes.size()));
            files.push(fj);
        }
        manifest.set("files", files);
    }

    // ---- expert layers (data blobs first, then tables with absolute offsets)
    Json expert_layouts = Json::make_arr();
    struct PendingTable {
        Json meta;
        std::vector<uint8_t> bytes;
    };
    std::vector<PendingTable> pending_tables;
    std::set<int> seen_expert_layers;
    for (const auto& lay : elites) {
        if (lay.name.empty() || lay.layer < 0) {
            err = "writer: expert layer name/layer invalid";
            return false;
        }
        if (!seen_expert_layers.insert(lay.layer).second) {
            err = "writer: duplicate expert layer " + std::to_string(lay.layer);
            return false;
        }
        if (lay.n_embd <= 0 || lay.n_ff <= 0 || lay.n_embd % kHadamard || lay.n_ff % kHadamard ||
            lay.experts.empty()) {
            err = "writer: expert layer '" + lay.name + "' bad dims/experts";
            return false;
        }
        if ((int) lay.experts.size() > 1000000) {
            err = "writer: too many experts";
            return false;
        }
        PendingTable pt;
        Json lm = Json::make_obj();
        lm.set("layer", Json::make_int(lay.layer));
        lm.set("name", Json::make_str(lay.name));
        lm.set("n_experts", Json::make_int(lay.experts.size()));
        lm.set("n_embd", Json::make_int(lay.n_embd));
        lm.set("n_ff", Json::make_int(lay.n_ff));
        Json roles = Json::make_arr();
        auto add_role = [&](const char* role, int k, int n, const char* src) {
            Json r = Json::make_obj();
            r.set("role", Json::make_str(role));
            r.set("k", Json::make_int(k));
            r.set("n", Json::make_int(n));
            r.set("type_source", Json::make_str(src));
            roles.push(r);
        };
        add_role("gate", lay.n_embd, lay.n_ff, "gu_type");
        add_role("up", lay.n_embd, lay.n_ff, "gu_type");
        add_role("down", lay.n_ff, lay.n_embd, "d_type");
        lm.set("roles", roles);
        lm.set("record_bytes", Json::make_int(kExpertRecordBytes));
        lm.set("placement_default", Json::make_int(kPlaceUnplaced));
        std::vector<uint8_t> table_bytes;
        for (size_t ei = 0; ei < lay.experts.size(); ++ei) {
            const ExpertInput& ex = lay.experts[ei];
            // validate gate/up same type & dims, down swapped dims
            if (ex.gate.k != lay.n_embd || ex.gate.n != lay.n_ff || ex.up.k != lay.n_embd ||
                ex.up.n != lay.n_ff || ex.down.k != lay.n_ff || ex.down.n != lay.n_embd) {
                err = "writer: expert dims mismatch in '" + lay.name + "'";
                return false;
            }
            if (ex.gate.k2 != ex.up.k2 || ex.gate.cb != ex.up.cb) {
                err = "writer: gate/up type mismatch in '" + lay.name + "'";
                return false;
            }
            if (!cb_k2_valid(ex.gate.cb, ex.gate.k2) || !cb_k2_valid(ex.up.cb, ex.up.k2) ||
                !cb_k2_valid(ex.down.cb, ex.down.k2)) {
                err = "writer: expert invalid type in '" + lay.name + "'";
                return false;
            }
            if (!place_ok(ex.placement)) {
                err = "writer: expert bad placement";
                return false;
            }
            auto encode_part = [&](const ExpertMatrixInput& mi, std::vector<uint8_t>& out) {
                const size_t tw = (size_t) (mi.k / 16) * (size_t) (mi.n / 16) * trellis_words16(mi.k2);
                if ((int) mi.suh_bits.size() != mi.k || (int) mi.svh_bits.size() != mi.n ||
                    mi.trellis_words.size() != tw) {
                    err = "writer: expert matrix component sizes mismatch";
                    return false;
                }
                return encode_matrix_blob(mi.k, mi.n, mi.k2, mi.cb, mi.suh_bits.data(), mi.svh_bits.data(),
                                          mi.trellis_words.data(), out, err);
            };
            std::vector<uint8_t> gb, ub, db;
            if (!encode_part(ex.gate, gb) || !encode_part(ex.up, ub) || !encode_part(ex.down, db)) return false;
            const uint64_t up_rel = align_up(gb.size(), 64);
            const uint64_t down_rel = up_rel + align_up(ub.size(), 64);
            std::vector<uint8_t> blob(down_rel + db.size(), 0);
            std::memcpy(blob.data(), gb.data(), gb.size());
            std::memcpy(blob.data() + up_rel, ub.data(), ub.size());
            std::memcpy(blob.data() + down_rel, db.data(), db.size());
            const uint64_t off = sink.add(blob);
            ExpertRecord rec;
            rec.gu_type = exl3_type_id(ex.gate.cb, ex.gate.k2);
            rec.d_type = exl3_type_id(ex.down.cb, ex.down.k2);
            rec.offset = off;
            rec.blob_bytes = (uint32_t) blob.size();
            rec.placement = ex.placement;
            rec.flags = 0;
            rec.gate_up_bytes = (uint32_t) down_rel;
            rec.reserved = 0;
            uint8_t rb[32];
            write_expert_record(rec, rb);
            table_bytes.insert(table_bytes.end(), rb, rb + 32);
            used_types.insert({ex.gate.cb, ex.gate.k2});
            used_types.insert({ex.down.cb, ex.down.k2});
        }
        lm.set("table_bytes", Json::make_int((int64_t) table_bytes.size()));
        pt.meta = lm;
        pt.bytes = std::move(table_bytes);
        pending_tables.push_back(std::move(pt));
    }

    // Layout sections: header 80, data at 128, tables after data aligned 8, manifest after tables aligned 8.
    const uint64_t alignment = kDefaultAlignment;
    const uint64_t data_offset = align_up(kHeaderBytes, alignment);
    const uint64_t tables_offset = align_up(data_offset + sink.data.size(), 8);
    // assign table offsets
    uint64_t table_cur = tables_offset;
    std::vector<uint8_t> all_tables;
    for (auto& pt : pending_tables) {
        // add padding to reach table_cur
        const uint64_t rel = table_cur - tables_offset;
        if (all_tables.size() < (size_t) rel) all_tables.resize((size_t) rel, 0);
        pt.meta.set("table_offset", Json::make_int((int64_t) table_cur));
        all_tables.insert(all_tables.end(), pt.bytes.begin(), pt.bytes.end());
        table_cur += pt.bytes.size();
    }
    for (auto& pt : pending_tables) expert_layouts.push(pt.meta);
    if (!pending_tables.empty()) manifest.set("expert_layouts", expert_layouts);

    // types table (sorted by id since set<pair<int,int>> sorted cb,k2; sort manifest entries by id)
    {
        Json types = Json::make_arr();
        std::vector<std::pair<uint16_t, std::pair<int, int>>> tids;
        for (auto [cb, k2] : used_types) tids.push_back({exl3_type_id(cb, k2), {cb, k2}});
        std::sort(tids.begin(), tids.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        for (const auto& it : tids) {
            const int cb = it.second.first, k2 = it.second.second;
            Json tj = Json::make_obj();
            tj.set("id", Json::make_int(it.first));
            tj.set("codec", Json::make_str("exl3"));
            tj.set("cb", Json::make_int(cb));
            tj.set("k2", Json::make_int(k2));
            if (k2 % 2 == 0) tj.set("K", Json::make_int(k2 / 2));
            else tj.set("K", Json::make_double(K_of_k2(k2)));
            tj.set("name", Json::make_str(type_name(cb, k2)));
            types.push(tj);
        }
        manifest.set("types", types);
    }

    std::string manifest_str = json_text(manifest);
    const uint64_t manifest_offset = align_up(tables_offset + all_tables.size(), 8);
    const uint64_t file_bytes = manifest_offset + manifest_str.size();

    // write file
    std::vector<uint8_t> hdr(kHeaderBytes, 0);
    std::memcpy(hdr.data(), kMagic, 8);
    wr32(hdr.data() + 8, kFormatVersion);
    wr32(hdr.data() + 12, kHeaderBytes);
    wr32(hdr.data() + 16, 0);
    wr32(hdr.data() + 20, 0);
    wr64(hdr.data() + 24, manifest_offset);
    wr64(hdr.data() + 32, manifest_str.size());
    wr64(hdr.data() + 40, tables_offset);
    wr64(hdr.data() + 48, all_tables.size());
    wr64(hdr.data() + 56, data_offset);
    wr64(hdr.data() + 64, file_bytes);
    wr32(hdr.data() + 72, (uint32_t) alignment);
    wr32(hdr.data() + 76, 0);

    std::ofstream fp(path, std::ios::binary | std::ios::trunc);
    if (!fp.is_open()) {
        err = "writer: cannot open output: " + path;
        return false;
    }
    auto pad_to = [&](uint64_t target) {
        const uint64_t cur = (uint64_t) fp.tellp();
        if (cur < target) {
            std::vector<char> z((size_t) (target - cur), 0);
            fp.write(z.data(), (std::streamsize) z.size());
        }
    };
    fp.write((const char*) hdr.data(), hdr.size());
    pad_to(data_offset);
    if (!sink.data.empty()) fp.write((const char*) sink.data.data(), (std::streamsize) sink.data.size());
    pad_to(tables_offset);
    if (!all_tables.empty()) fp.write((const char*) all_tables.data(), (std::streamsize) all_tables.size());
    pad_to(manifest_offset);
    fp.write(manifest_str.data(), (std::streamsize) manifest_str.size());
    if (!fp) {
        err = "writer: write failed";
        return false;
    }
    return true;
}

}  // namespace strata::exl3pack
