// UnbiasedStrata: lone UTF-16 surrogate & invalid UTF-8 sanitization (clean-room MIT).
//
// Prevents HTTP 500 / nlohmann::json parse_error and serialization failures when
// incoming JSON bodies carry unpaired \uD800..\uDFFF escapes or outgoing text
// carries invalid UTF-8 / WTF-8 surrogate sequences.
//
// Header-only and free of llama.cpp so frontend/tests/frontend_hardening_test.cpp
// runs it without a model.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace strata_frontend {

namespace detail {

inline bool parse_hex4(std::string_view s, size_t at, uint32_t & out) {
    if (at + 4 > s.size()) return false;
    uint32_t v = 0;
    for (size_t j = 0; j < 4; ++j) {
        const char c = s[at + j];
        uint32_t d;
        if (c >= '0' && c <= '9') d = (uint32_t) (c - '0');
        else if (c >= 'a' && c <= 'f') d = (uint32_t) (c - 'a' + 10);
        else if (c >= 'A' && c <= 'F') d = (uint32_t) (c - 'A' + 10);
        else return false;
        v = (v << 4) | d;
    }
    out = v;
    return true;
}

inline bool is_high_surrogate(uint32_t cp) { return cp >= 0xD800u && cp <= 0xDBFFu; }
inline bool is_low_surrogate(uint32_t cp)  { return cp >= 0xDC00u && cp <= 0xDFFFu; }

} // namespace detail

// Replaces unpaired \uD800..\uDFFF JSON escapes with \uFFFD while leaving valid
// high+low surrogate pairs, escaped backslashes (\\uD800), and all other text intact.
inline std::string sanitize_json_surrogates(std::string_view raw) {
    if (raw.find("\\u") == std::string_view::npos &&
        raw.find("\\U") == std::string_view::npos &&
        raw.find('\xED') == std::string_view::npos) {
        return std::string(raw);
    }
    std::string out;
    out.reserve(raw.size());
    bool in_string = false;
    for (size_t i = 0; i < raw.size();) {
        const unsigned char ub = (unsigned char) raw[i];
        if (ub == 0xEDu && i + 2 < raw.size()) {
            const unsigned char b1 = (unsigned char) raw[i + 1];
            const unsigned char b2 = (unsigned char) raw[i + 2];
            if (b1 >= 0xA0u && b1 <= 0xBFu && b2 >= 0x80u && b2 <= 0xBFu) {
                // Raw WTF-8 / CESU-8 3-byte surrogate (U+D800..U+DFFF) -> U+FFFD.
                out.append("\xEF\xBF\xBD", 3);
                i += 3;
                continue;
            }
        }
        const char c = raw[i];
        if (!in_string) {
            if (c == '"') in_string = true;
            out.push_back(c);
            ++i;
            continue;
        }
        if (c == '"') {
            in_string = false;
            out.push_back(c);
            ++i;
            continue;
        }
        if (c == '\\' && i + 1 < raw.size()) {
            const char next = raw[i + 1];
            if (next != 'u') {
                // Consume the escaped character pair (e.g. \\, \", \n) verbatim so
                // \\uD800 is not mistaken for an escape sequence.
                out.push_back(c);
                out.push_back(next);
                i += 2;
                continue;
            }
            uint32_t cu = 0;
            if (!detail::parse_hex4(raw, i + 2, cu)) {
                out.push_back(c);
                out.push_back(next);
                i += 2;
                continue;
            }
            if (detail::is_high_surrogate(cu)) {
                uint32_t lo = 0;
                if (i + 12 <= raw.size() && raw[i + 6] == '\\' && raw[i + 7] == 'u' &&
                    detail::parse_hex4(raw, i + 8, lo) && detail::is_low_surrogate(lo)) {
                    // Valid surrogate pair: preserve verbatim.
                    out.append(raw.substr(i, 12));
                    i += 12;
                    continue;
                }
                // Lone high surrogate.
                out.append("\\uFFFD");
                i += 6;
                continue;
            }
            if (detail::is_low_surrogate(cu)) {
                // Lone low surrogate.
                out.append("\\uFFFD");
                i += 6;
                continue;
            }
            out.append(raw.substr(i, 6));
            i += 6;
            continue;
        }
        out.push_back(c);
        ++i;
    }
    return out;
}

// Replaces invalid UTF-8 byte sequences (including 3-byte WTF-8/CESU-8 encoded
// surrogates U+D800..U+DFFF) with U+FFFD (EF BF BD).
inline std::string sanitize_utf8(std::string_view s) {
    static constexpr char kReplacement[3] = { '\xEF', '\xBF', '\xBD' };
    std::string out;
    out.reserve(s.size());
    size_t i = 0;
    while (i < s.size()) {
        const unsigned char b0 = (unsigned char) s[i];
        if (b0 < 0x80u) {
            out.push_back((char) b0);
            ++i;
            continue;
        }
        if ((b0 & 0xE0u) == 0xC0u && i + 1 < s.size()) {
            const unsigned char b1 = (unsigned char) s[i + 1];
            if ((b1 & 0xC0u) == 0x80u && b0 >= 0xC2u) {
                out.push_back((char) b0);
                out.push_back((char) b1);
                i += 2;
                continue;
            }
        } else if ((b0 & 0xF0u) == 0xE0u && i + 2 < s.size()) {
            const unsigned char b1 = (unsigned char) s[i + 1];
            const unsigned char b2 = (unsigned char) s[i + 2];
            if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u) {
                const uint32_t cp = ((uint32_t) (b0 & 0x0Fu) << 12) |
                                    ((uint32_t) (b1 & 0x3Fu) << 6) |
                                    ((uint32_t) (b2 & 0x3Fu));
                if (cp >= 0xD800u && cp <= 0xDFFFu) {
                    out.append(kReplacement, 3);
                    i += 3;
                    continue;
                }
                if (cp >= 0x0800u) {
                    out.push_back((char) b0);
                    out.push_back((char) b1);
                    out.push_back((char) b2);
                    i += 3;
                    continue;
                }
            }
        } else if ((b0 & 0xF8u) == 0xF0u && i + 3 < s.size()) {
            const unsigned char b1 = (unsigned char) s[i + 1];
            const unsigned char b2 = (unsigned char) s[i + 2];
            const unsigned char b3 = (unsigned char) s[i + 3];
            if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u && (b3 & 0xC0u) == 0x80u) {
                const uint32_t cp = ((uint32_t) (b0 & 0x07u) << 18) |
                                    ((uint32_t) (b1 & 0x3Fu) << 12) |
                                    ((uint32_t) (b2 & 0x3Fu) << 6) |
                                    ((uint32_t) (b3 & 0x3Fu));
                if (cp >= 0x10000u && cp <= 0x10FFFFu) {
                    out.push_back((char) b0);
                    out.push_back((char) b1);
                    out.push_back((char) b2);
                    out.push_back((char) b3);
                    i += 4;
                    continue;
                }
            }
        }
        out.append(kReplacement, 3);
        ++i;
    }
    return out;
}

} // namespace strata_frontend
