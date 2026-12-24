// Copyright (c) 2026 Peasant Smith and the Project Maya contributors
// (MIT; https://github.com/mw00/project-maya, v1.2.39, cc01646f2).
// Copyright (c) 2026 Niko1221 and the Strata contributors (MIT).
// Ported into UnbiasedHalo (third_party/project-maya/NOTICE.md, LICENSE);
// changes are in the git history of this file.
//
// src/dsv41/ds4_skip_unpicked.hpp - Pure-C++ policy and predicate helpers for
// DS4_SKIP_UNPICKED and DS4_READAHEAD_PICKED (ported from Project Maya v1.2.39
// src/ds4/ds4_model.cu:9454-9795 and docs/ds4-skip-unpicked.md).
#pragma once

#include <algorithm>
#include <atomic>
#include <climits>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace strata::ds4::skip_unpicked {

constexpr int kSkipFiles = -1;
constexpr int kSkipAlt = INT_MIN;
constexpr int kDefaultCudaRows = 1536;

// Parse DS4_SKIP_UNPICKED / DS4_SKIP_UNPICKED_ROWS into a per-chunk row threshold:
//   - "alt"  -> kSkipAlt (toggle off/on per run; for single-GPU parity testing)
//   - "0"    -> 0 (never skip unpicked experts)
//   - != "0" -> INT_MAX (skip unpicked experts on every chunk)
//   - unset:
//       * HIP:  kSkipFiles (resolved per run to file_experts ? INT_MAX : 0)
//       * CUDA: max(0, DS4_SKIP_UNPICKED_ROWS) if set, else kDefaultCudaRows (1536)
inline int parse_rows(const char* env_val, const char* env_rows, bool is_hip) {
    if (env_val != nullptr && std::strcmp(env_val, "alt") == 0) return kSkipAlt;
    if (env_val != nullptr) return std::atoi(env_val) != 0 ? INT_MAX : 0;
    if (is_hip) return kSkipFiles;
    return env_rows != nullptr ? std::max(0, std::atoi(env_rows)) : kDefaultCudaRows;
}

// Resolve kSkipFiles / kSkipAlt for a single forward_chunks run.
// When alt_toggled != nullptr, sets *alt_toggled = true iff kSkipAlt was resolved.
inline int resolve_rows(int raw, bool file_experts, std::atomic<unsigned>& alt_counter, bool* alt_toggled = nullptr) {
    if (alt_toggled != nullptr) *alt_toggled = false;
    if (raw == kSkipFiles) return file_experts ? INT_MAX : 0;
    if (raw == kSkipAlt) {
        if (alt_toggled != nullptr) *alt_toggled = true;
        return (alt_counter.fetch_add(1) % 2 == 1) ? INT_MAX : 0;
    }
    return raw;
}

// DS4_READAHEAD_PICKED=1 (opt-in; unset or 0: off).
inline bool parse_readahead_picked(const char* env_val) {
    return env_val != nullptr && std::atoi(env_val) != 0;
}

// Populate per-chunk skip mask for a run of chunk row counts `chunk_T`.
inline std::vector<char> make_skip_mask(const std::vector<int>& chunk_T, int sur) {
    std::vector<char> mask(chunk_T.size(), 0);
    for (size_t k = 0; k < chunk_T.size(); ++k)
        mask[k] = (chunk_T[k] <= sur) ? 1 : 0;
    return mask;
}

// True when chunk k's batch for layer il must wait for that layer/chunk's routing bounds.
inline bool must_wait_for_routing(bool skip_k, int bt_il, int bt_k, int routed_layer, int routed_chunk) {
    return skip_k && (bt_il != routed_layer || bt_k != routed_chunk);
}

// True when host_list[j] has at least one routed row in `routed_bounds`.
// Virtual slots are never compacted: streamed experts start at `n_slots`.
inline bool expert_picked(int n_slots, size_t j, const std::vector<int>& routed_bounds) {
    const size_t v = (size_t) n_slots + j;
    if (v + 1 >= routed_bounds.size()) return true;
    return routed_bounds[v + 1] > routed_bounds[v];
}

// Copy-ahead predicate for batch index i (offset bt_j0 within host_list).
inline bool batch_item_picked(bool skip_k, int bt_il, int bt_k, int routed_layer, int routed_chunk,
                              int n_slots, int bt_j0, int i, const std::vector<int>& routed_bounds) {
    if (!skip_k || bt_il != routed_layer || bt_k != routed_chunk) return true;
    return expert_picked(n_slots, (size_t) (bt_j0 + i), routed_bounds);
}

// Collect the picked expert IDs for a batch [j0, j0 + n) using the exact same
// virtual-slot predicate as copy_ahead (for DS4_READAHEAD_PICKED).
inline void collect_ra_picks(int n_slots, int j0, int n, const std::vector<int>& host_list,
                             const std::vector<int>& bounds, std::vector<int>& out) {
    out.clear();
    for (int i = 0; i < n; ++i) {
        const size_t j = (size_t) (j0 + i);
        if (j >= host_list.size()) break;
        if (!expert_picked(n_slots, j, bounds)) continue;
        out.push_back(host_list[j]);
    }
}

}  // namespace strata::ds4::skip_unpicked
