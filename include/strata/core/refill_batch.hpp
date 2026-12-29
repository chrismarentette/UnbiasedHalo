// include/strata/core/refill_batch.hpp - pure batch-pair collection, dedupe, and ordering helper (c18d7c / 1b).
//
// Collects lent (layer, expert) pairs from PfPart::lent, deduplicates them deterministically, and partitions
// them into ascending file-offset batches of up to 64 for FileExpertSource::prefetch_pairs().
// PURE: no CUDA or HIP headers, so tests/core/refill_batch_test.cpp can exercise it on the host.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace strata::core::refill_batch {

inline constexpr std::size_t kRefillBatchSize = 64;

/// Convert `(flat_idx, slot)` lent records into unique `(layer, expert)` pairs sorted by `(layer, expert)`.
inline std::vector<std::pair<int32_t, int32_t>> collect_refill_pairs(
    const std::vector<std::pair<int32_t, int32_t>>& lent,
    int32_t n_expert) {
    std::vector<std::pair<int32_t, int32_t>> pairs;
    if (n_expert <= 0 || lent.empty()) return pairs;
    pairs.reserve(lent.size());
    for (const auto& entry : lent) {
        if (entry.first < 0) continue;
        pairs.emplace_back(entry.first / n_expert, entry.first % n_expert);
    }
#if !defined(STRATA_NEGCTL_REFILL_NO_DEDUPE)
    std::sort(pairs.begin(), pairs.end());
    pairs.erase(std::unique(pairs.begin(), pairs.end()), pairs.end());
#endif
    return pairs;
}

/// Apply a file-read ordering permutation `order` to `pairs` and split into chunks of at most `batch_size`.
inline std::vector<std::vector<std::pair<int32_t, int32_t>>> order_refill_batches(
    const std::vector<std::pair<int32_t, int32_t>>& pairs,
    const std::vector<int64_t>& order,
    std::size_t batch_size = kRefillBatchSize) {
    std::vector<std::vector<std::pair<int32_t, int32_t>>> batches;
    if (pairs.empty() || batch_size == 0) return batches;

    std::vector<std::pair<int32_t, int32_t>> ordered;
    ordered.reserve(pairs.size());
    if (order.size() == pairs.size()) {
        for (int64_t idx : order) {
            if (idx >= 0 && static_cast<std::size_t>(idx) < pairs.size()) {
                ordered.push_back(pairs[static_cast<std::size_t>(idx)]);
            }
        }
    } else {
        ordered = pairs;
    }

    for (std::size_t off = 0; off < ordered.size(); off += batch_size) {
        const std::size_t end = std::min(off + batch_size, ordered.size());
        batches.emplace_back(ordered.begin() + static_cast<std::ptrdiff_t>(off),
                             ordered.begin() + static_cast<std::ptrdiff_t>(end));
    }
    return batches;
}

}  // namespace strata::core::refill_batch
