// UnbiasedStrata: SVE1 (strata-vision records) reader for the DeepSeek-V4.1 engine (host-only, no llama.cpp).
//
// The C++ front end encodes a picture with llama.cpp's mtmd on the CPU and writes one SVE1 record per picture:
//   int32 0x31455653 ('SVE1'), rows, nx, ny, width, then rows * width float32 values.
// The engine takes those rows as the picture's span (BF16), so no built-in tower encode or tower VRAM is needed.
// This header holds the parser, the F32 -> BF16 conversion and the mapping of records to runs of the image token,
// so the logic is testable without a GPU or model.
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <new>
#include <string>
#include <utility>
#include <vector>

namespace strata::ds4::sve1 {

constexpr int32_t kMagic = 0x31455653;   // "SVE1"

// The front end caps a picture at 300 rows on the CPU (1024 with --mmproj-gpu); these parser ceilings keep a
// malformed record from asking for multi-gigabyte buffers (e.g. 1<<20 rows at width 5120 was ~21 GiB).
constexpr int64_t kMaxRows   = 1 << 16;  // 65,536 rows
constexpr int64_t kMaxValues = 1 << 26;  // 67,108,864 F32 values = 256 MiB per record

struct Record {
    int n = 0;
    uint64_t hash = 0;
    std::vector<uint16_t> rows;   // n * width BF16 values
};

inline uint16_t f32_to_bf16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    return (uint16_t) ((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

inline bool read(const std::string& path, int dim, std::vector<Record>& out, std::string& err) {
    out.clear();
    if (dim < 1) {
        err = "invalid embedding width " + std::to_string(dim);
        return false;
    }
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) {
        err = "cannot open the pictures' file " + path;
        return false;
    }
    for (;;) {
        int32_t hdr[5];   // 'SVE1', rows, rows of a line, lines, a row's floats
        const size_t got = std::fread(hdr, sizeof(int32_t), 5, f);
        if (got == 0) break;
        const int64_t rows = got == 5 ? (int64_t) hdr[1] : 0;
        const int64_t nx   = got == 5 ? (int64_t) hdr[2] : 0;
        const int64_t ny   = got == 5 ? (int64_t) hdr[3] : 0;
        if (got != 5 || hdr[0] != kMagic || rows < 1 || rows > kMaxRows || nx < 1 || ny < 1 ||
            nx * ny != rows || hdr[4] != dim || rows * (int64_t) dim > kMaxValues) {
            std::fclose(f);
            err = "bad embeddings file (expected SVE1 records of width " + std::to_string(dim) + ")";
            return false;
        }
        Record r;
        r.n = hdr[1];
        std::vector<float> fl;
        try {
            fl.resize((size_t) rows * (size_t) dim);
        } catch (const std::bad_alloc&) {
            std::fclose(f);
            err = "embeddings file record is too large";
            return false;
        }
        if (std::fread(fl.data(), sizeof(float), fl.size(), f) != fl.size()) {
            std::fclose(f);
            err = "short embeddings file";
            return false;
        }
        try {
            r.rows.resize(fl.size());
        } catch (const std::bad_alloc&) {
            std::fclose(f);
            err = "embeddings file record is too large";
            return false;
        }
        for (size_t i = 0; i < fl.size(); ++i) r.rows[i] = f32_to_bf16(fl[i]);
        uint64_t h = 1469598103934665603ull;
        for (int32_t x : hdr)
            for (int b = 0; b < 4; ++b) h = (h ^ (uint8_t) (x >> (8 * b))) * 1099511628211ull;
        for (uint8_t b : r.rows) h = (h ^ b) * 1099511628211ull;
        r.hash = h;
        out.push_back(std::move(r));
    }
    std::fclose(f);
    if (out.empty()) {
        err = "the embeddings file has no pictures";
        return false;
    }
    return true;
}

// Each record takes the next contiguous run of img_tok in ids; returns each record's start and length.
inline bool map(const std::vector<int>& ids, int img_tok, const std::vector<Record>& recs,
                std::vector<std::pair<int64_t, size_t>>& out, std::string& err) {
    out.clear();
    size_t cur = 0;
    for (size_t k = 0; k < recs.size(); ++k) {
        const Record& r = recs[k];
        while (cur < ids.size() && ids[cur] != img_tok) ++cur;
        if (cur >= ids.size() || cur + (size_t) r.n > ids.size()) {
            err = "picture " + std::to_string(k + 1) + " has " + std::to_string(r.n) +
                  " rows and the prompt has no matching image token span";
            return false;
        }
        for (int j = 0; j < r.n; ++j) {
            if (ids[cur + (size_t) j] != img_tok) {
                err = "picture " + std::to_string(k + 1) + " has " + std::to_string(r.n) +
                      " rows and the prompt fewer places for it";
                return false;
            }
        }
        out.push_back({(int64_t) cur, (size_t) r.n});
        cur += (size_t) r.n;
    }
    for (size_t i = cur; i < ids.size(); ++i)
        if (ids[i] == img_tok) {
            err = "the prompt has more pictures than the embeddings file";
            return false;
        }
    return true;
}

}  // namespace strata::ds4::sve1
