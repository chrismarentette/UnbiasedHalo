// UnbiasedStrata: Hy4-Flash vision request helpers (image part decoding, GEN image=<path> protocol).
//
// Header-only and free of llama.cpp so host tests can run without a model or a GPU. The server passes its own
// file-name validator (llama.cpp's fs_validate_filename) to hy4_decode_image_url().
#pragma once

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

namespace strata_frontend {

// Hy4-Flash's chat template wraps a picture as these three special tokens (ids 120118, 120120, 120119);
// the engine expands the single pad token to the picture's run of pads after reading GEN image=<file>.
inline std::string hy4_image_tokens_text() {
    return "<\xEF\xBD\x9Chy_image\xE2\x96\x81" "start:opensource\xEF\xBD\x9C>"
           "<\xEF\xBD\x9Chy_image\xE2\x96\x81" "pad:opensource\xEF\xBD\x9C>"
           "<\xEF\xBD\x9Chy_image\xE2\x96\x81" "end:opensource\xEF\xBD\x9C>";
}

inline bool hy4_engine_is_hy4(const std::string & engine_exe, const std::string & model_path) {
    const bool is_pack = std::filesystem::path(model_path).extension() == ".strata";
    return is_pack || engine_exe.find("strata-hy4") != std::string::npos;
}

// The engine's --vision argument is "FILE"; a bare "--vision" (or another option after it) does not enable images.
inline bool hy4_vision_requested(const std::vector<std::string> & engine_args) {
    for (size_t i = 0; i + 1 < engine_args.size(); ++i) {
        if (engine_args[i] == "--vision" && !engine_args[i + 1].empty() && engine_args[i + 1].rfind("--", 0) != 0) {
            return true;
        }
    }
    return false;
}

// Strict base64: only the standard alphabet (with optional ASCII whitespace), padded to a multiple of 4.
inline bool hy4_base64_decode(const std::string & in, std::vector<uint8_t> & out, std::string & err) {
    static const char alphabet[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    auto val = [](char c) -> int {
        if (c >= 'A' && c <= 'Z') return c - 'A';
        if (c >= 'a' && c <= 'z') return c - 'a' + 26;
        if (c >= '0' && c <= '9') return c - '0' + 52;
        if (c == '+') return 62;
        if (c == '/') return 63;
        return -1;
    };
    (void) alphabet;
    std::string s;
    s.reserve(in.size());
    for (char c : in) {
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') continue;
        s.push_back(c);
    }
    if (s.empty()) {
        err = "empty base64 image data";
        return false;
    }
    if (s.size() % 4 != 0) {
        err = "invalid base64 image data (length is not a multiple of 4)";
        return false;
    }
    out.clear();
    out.reserve((s.size() / 4) * 3);
    for (size_t i = 0; i < s.size(); i += 4) {
        const bool last = i + 4 == s.size();
        char c0 = s[i], c1 = s[i + 1], c2 = s[i + 2], c3 = s[i + 3];
        if (c0 == '=' || c1 == '=') {
            err = "invalid base64 image data (misplaced padding)";
            return false;
        }
        const bool pad2 = c2 == '=';
        const bool pad3 = c3 == '=';
        if ((pad2 || pad3) && !last) {
            err = "invalid base64 image data (padding before the end)";
            return false;
        }
        if (pad2 && !pad3) {
            err = "invalid base64 image data (malformed padding)";
            return false;
        }
        const int v0 = val(c0), v1 = val(c1);
        if (v0 < 0 || v1 < 0) {
            err = "invalid base64 image data (unsupported character)";
            return false;
        }
        int v2 = 0, v3 = 0;
        if (!pad2) {
            v2 = val(c2);
            if (v2 < 0) {
                err = "invalid base64 image data (unsupported character)";
                return false;
            }
        }
        if (!pad3) {
            v3 = val(c3);
            if (v3 < 0) {
                err = "invalid base64 image data (unsupported character)";
                return false;
            }
        }
        out.push_back((uint8_t) ((v0 << 2) | (v1 >> 4)));
        if (!pad2) out.push_back((uint8_t) (((v1 & 15) << 4) | (v2 >> 2)));
        if (!pad3) out.push_back((uint8_t) (((v2 & 3) << 6) | v3));
    }
    return true;
}

// Decode an OpenAI image_url value into bytes. Supported: data:image/...;base64,..., file://<rel> under
// --media-path, and a bare base64 string. Any other URL scheme (http://, https://, ...) or malformed base64 is
// rejected instead of being truncated into a garbage temp file.
template <typename ValidateFn>
inline bool hy4_decode_image_url(const std::string & url, const std::string & media_path,
                                 std::vector<uint8_t> & out, std::string & err, ValidateFn && validate_filename) {
    if (url.rfind("data:", 0) == 0) {
        const size_t comma = url.find(',');
        if (comma == std::string::npos) {
            err = "Hy4 image data URL is missing ','";
            return false;
        }
        const std::string header = url.substr(5, comma - 5);
        const size_t semi = header.find(';');
        std::string mime = semi == std::string::npos ? header : header.substr(0, semi);
        std::transform(mime.begin(), mime.end(), mime.begin(), [](unsigned char c) { return (char) std::tolower(c); });
        if (mime.rfind("image/", 0) != 0 || mime.size() == 6) {
            err = "Hy4 image data URL must have an image/ media type";
            return false;
        }
        bool is_base64 = false;
        size_t pos = semi == std::string::npos ? std::string::npos : semi + 1;
        while (pos != std::string::npos && pos < header.size()) {
            size_t next = header.find(';', pos);
            std::string token = header.substr(pos, next == std::string::npos ? std::string::npos : next - pos);
            std::transform(token.begin(), token.end(), token.begin(), [](unsigned char c) { return (char) std::tolower(c); });
            if (token == "base64") is_base64 = true;
            pos = next == std::string::npos ? std::string::npos : next + 1;
        }
        if (!is_base64) {
            err = "Hy4 image data URL must be base64 encoded";
            return false;
        }
        return hy4_base64_decode(url.substr(comma + 1), out, err);
    }
    if (url.rfind("file://", 0) == 0) {
        if (media_path.empty()) {
            err = "file:// images need --media-path";
            return false;
        }
        const std::string rel = url.substr(7);
        if (!validate_filename(rel, true)) {
            err = "image path is not allowed: " + rel;
            return false;
        }
        std::ifstream f(media_path + rel, std::ios::binary);
        if (!f) {
            err = "cannot open image file: " + rel;
            return false;
        }
        out.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
        if (out.empty()) {
            err = "image file is empty: " + rel;
            return false;
        }
        return true;
    }
    // Any ':' outside a bare base64 string is a URL scheme we do not fetch.
    if (url.find(':') != std::string::npos) {
        const size_t colon = url.find(':');
        err = "unsupported Hy4 image URL scheme '" + url.substr(0, colon) + ":' (use data:image/...;base64, file:// or base64)";
        return false;
    }
    return hy4_base64_decode(url, out, err);
}

} // namespace strata_frontend
