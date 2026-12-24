// Runtime vocabulary subset (--head-vocab) and DSpark shortlist helpers for strata-dsv41.
//
// Pure C++17 (no GPU headers) so tests/dsv41/head_vocab_test.cpp verifies loading, validation,
// row-gathering parity (Q6_K, Q8_0, BF16, F16), canonical/compact mapping, and the per-request
// mode matrix without a GPU or model files.
//
// Binary format (matches tools/head_vocab.py and docs/HEAD_VOCAB.md):
//   headerless file of strictly ascending, unique, little-endian int32 token ids in [0, n_vocab).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace strata::ds4::hv {

enum class Mode { Auto, Subset, Full };

inline bool parse_mode(const std::string& s, Mode& out) {
    if (s == "auto") {
        out = Mode::Auto;
        return true;
    }
    if (s == "subset") {
        out = Mode::Subset;
        return true;
    }
    if (s == "full") {
        out = Mode::Full;
        return true;
    }
    return false;
}

/// Validates and stores a compact vocabulary subset (sorted unique canonical ids in [0, n_vocab)).
struct Subset {
    std::vector<int32_t> sub_to_id;   // [compact_size] -> canonical id (strictly ascending)
    std::vector<int32_t> id_to_sub;   // [n_vocab] -> compact row, or -1 when excluded
    int32_t n_vocab = 0;

    bool loaded() const { return !sub_to_id.empty(); }
    int32_t size() const { return (int32_t) sub_to_id.size(); }

    void clear() {
        sub_to_id.clear();
        id_to_sub.clear();
        n_vocab = 0;
    }

    bool load_ids(std::vector<int32_t> ids, int32_t vocab, std::string& err) {
        if (vocab <= 0) {
            err = "head-vocab: invalid model vocab size " + std::to_string(vocab);
            return false;
        }
        if (ids.empty()) {
            err = "head-vocab: subset is empty";
            return false;
        }
        int32_t prev = -1;
        for (size_t i = 0; i < ids.size(); ++i) {
            const int32_t id = ids[i];
            if (id < 0 || id >= vocab) {
                err = "head-vocab: token id " + std::to_string(id) + " at index " + std::to_string(i) +
                      " out of range [0, " + std::to_string(vocab) + ")";
                return false;
            }
            if (i > 0 && id <= prev) {
                err = "head-vocab: token ids must be strictly ascending and unique (saw " + std::to_string(id) +
                      " after " + std::to_string(prev) + " at index " + std::to_string(i) + ")";
                return false;
            }
            prev = id;
        }
        std::vector<int32_t> inv((size_t) vocab, -1);
        for (size_t i = 0; i < ids.size(); ++i) inv[(size_t) ids[i]] = (int32_t) i;
        sub_to_id = std::move(ids);
        id_to_sub = std::move(inv);
        n_vocab = vocab;
        return true;
    }

    /// Reads a headerless little-endian int32 file produced by tools/head_vocab.py.
    bool load_file(const std::string& path, int32_t vocab, std::string& err) {
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) {
            err = "head-vocab: cannot open " + path;
            return false;
        }
        const std::streamoff nbytes = f.tellg();
        if (nbytes <= 0) {
            err = "head-vocab: " + path + " is empty";
            return false;
        }
        if ((nbytes & 3) != 0) {
            err = "head-vocab: " + path + " size (" + std::to_string((long long) nbytes) +
                  " bytes) is not a multiple of 4";
            return false;
        }
        f.seekg(0, std::ios::beg);
        std::vector<uint8_t> raw((size_t) nbytes);
        if (!f.read((char*) raw.data(), nbytes)) {
            err = "head-vocab: failed reading " + path;
            return false;
        }
        const size_t n = raw.size() / 4;
        std::vector<int32_t> ids(n);
        for (size_t i = 0; i < n; ++i) {
            const uint32_t u = (uint32_t) raw[i * 4 + 0] | ((uint32_t) raw[i * 4 + 1] << 8) |
                               ((uint32_t) raw[i * 4 + 2] << 16) | ((uint32_t) raw[i * 4 + 3] << 24);
            ids[i] = (int32_t) u;
        }
        return load_ids(std::move(ids), vocab, err);
    }

    bool contains(int32_t canonical_id) const {
        return canonical_id >= 0 && canonical_id < n_vocab && !id_to_sub.empty() &&
               id_to_sub[(size_t) canonical_id] >= 0;
    }

    int32_t to_compact(int32_t canonical_id) const {
        if (canonical_id < 0 || canonical_id >= n_vocab || id_to_sub.empty()) return -1;
        return id_to_sub[(size_t) canonical_id];
    }

    int32_t to_canonical(int32_t compact_id) const {
        if (compact_id < 0 || (size_t) compact_id >= sub_to_id.size()) return -1;
        return sub_to_id[(size_t) compact_id];
    }

    /// True iff every token in [ids, ids + n) is in range and present in the subset.
    bool prompt_covered(const int32_t* ids, size_t n) const {
        if (!loaded()) return false;
        for (size_t i = 0; i < n; ++i)
            if (!contains(ids[i])) return false;
        return true;
    }
};

/// Byte-exact row gather for any row-major weight matrix (head.weight in Q6_K/Q5_K/Q4_K/Q8_0/BF16,
/// or DSpark markov_head.head.weight in F16/BF16).
inline void gather_rows(const uint8_t* src, size_t row_bytes, const std::vector<int32_t>& sub_to_id, uint8_t* dst) {
    for (size_t i = 0; i < sub_to_id.size(); ++i)
        std::memcpy(dst + i * row_bytes, src + (size_t) sub_to_id[i] * row_bytes, row_bytes);
}

/// Validates CLI flags before opening model files (mirrors docs/HEAD_VOCAB.md).
inline bool validate_cli_flags(const std::string& head_vocab_path, bool fallback, bool wants_full_logits,
                               std::string& err) {
    if (fallback && head_vocab_path.empty()) {
        err = "--head-vocab-fallback needs --head-vocab FILE (without a subset the head is already full)";
        return false;
    }
    if (!head_vocab_path.empty() && !fallback && wants_full_logits) {
        err = "--dump-logits/--score want every vocabulary column, which --head-vocab releases; "
              "add --head-vocab-fallback (the full head stays resident) or drop --head-vocab";
        return false;
    }
    return true;
}

/// Per-request head-mode decision matrix (mirrors docs/HEAD_VOCAB.md).
/// Sets `use_subset`, `promoted` (true when a subset-resident engine serves a request from the full head),
/// and a short human-readable `reason` for stderr logs.
inline bool resolve_mode(Mode req, bool has_subset, bool has_fallback, bool prompt_cov, bool& use_subset,
                         bool& promoted, std::string& reason, std::string& err) {
    promoted = false;
    if (!has_subset) {
        if (req == Mode::Subset) {
            err = "head_vocab=subset requested, but the engine was started without --head-vocab";
            return false;
        }
        use_subset = false;
        reason = "full head (no --head-vocab)";
        return true;
    }
    switch (req) {
        case Mode::Subset:
            if (!prompt_cov) {
                err = "head_vocab=subset requested, but the prompt contains a token outside the subset";
                return false;
            }
            use_subset = true;
            reason = "compact head (requested)";
            return true;
        case Mode::Full:
            if (!has_fallback) {
                err = "head_vocab=full requested, but the full head was released (restart with --head-vocab-fallback)";
                return false;
            }
            use_subset = false;
            promoted = true;
            reason = "full head (requested)";
            return true;
        case Mode::Auto:
            if (prompt_cov) {
                use_subset = true;
                reason = "compact head (auto)";
                return true;
            }
            if (!has_fallback) {
                err = "prompt contains a token outside --head-vocab subset (restart with --head-vocab-fallback)";
                return false;
            }
            use_subset = false;
            promoted = true;
            reason = "full head (prompt outside the subset)";
            return true;
    }
    err = "invalid head_vocab mode";
    return false;
}

/// Host-side compact -> canonical remap (mirrors the device remap_ids kernel).
inline void remap_ids_inplace(int32_t* ids, size_t n, const std::vector<int32_t>& sub_to_id) {
    const int32_t sz = (int32_t) sub_to_id.size();
    for (size_t i = 0; i < n; ++i) {
        const int32_t c = ids[i];
        if (c >= 0 && c < sz) ids[i] = sub_to_id[(size_t) c];
    }
}

/// Host-side canonical -> compact remap (returns -1 for tokens outside the subset).
inline void to_compact_inplace(int32_t* ids, size_t n, const Subset& sub) {
    for (size_t i = 0; i < n; ++i) ids[i] = sub.to_compact(ids[i]);
}

/// Fills a point-mass speculative-verify SpecList entry for a mapped draft id.
/// Leaves n = 0 when compact_id < 0 (uncovered draft) so sampler.cu's qof() returns 0.0 (plain draw).
inline void fill_point_draft(int32_t compact_id, int32_t& n, int32_t& id0, double& p0) {
    if (compact_id >= 0) {
        n = 1;
        id0 = compact_id;
        p0 = 1.0;
    } else {
        n = 0;
        id0 = -1;
        p0 = 0.0;
    }
}

/// Computes the exact byte footprint of a head tensor when gathered to `compact_rows` rows.
inline size_t compact_matrix_bytes(size_t full_bytes, int32_t full_rows, int32_t compact_rows) {
    if (full_rows <= 0 || compact_rows <= 0) return 0;
    const size_t row_bytes = full_bytes / (size_t) full_rows;
    return row_bytes * (size_t) compact_rows;
}

}  // namespace strata::ds4::hv
