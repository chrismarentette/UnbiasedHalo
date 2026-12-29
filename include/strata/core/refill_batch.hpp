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

/// Partition `lent` `(flat_idx, slot)` entries into bounded chunks whose unique `(layer, expert)` pair count
/// never exceeds `std::min(batch_size, kRefillBatchSize)`. Interleaving prefetch and H2D per chunk keeps
/// staged blobs strictly below `FileExpertSource`'s `kStageSeq = 256` eviction window.
struct RefillChunk {
    std::vector<std::pair<int32_t, int32_t>> pairs;    ///< unique (layer, expert) pairs to prefetch (<= 64)
    std::vector<std::pair<int32_t, int32_t>> entries;  ///< corresponding (flat_idx, slot) entries to H2D
};

inline std::vector<RefillChunk> plan_refill_chunks(
    const std::vector<std::pair<int32_t, int32_t>>& lent,
    int32_t n_expert,
    const std::vector<std::vector<std::pair<int32_t, int32_t>>>& ordered_batches,
    std::size_t batch_size = kRefillBatchSize) {
    std::vector<RefillChunk> chunks;
    if (n_expert <= 0 || lent.empty() || ordered_batches.empty()) return chunks;
    const std::size_t cap = std::min(batch_size == 0 ? kRefillBatchSize : batch_size, kRefillBatchSize);

    // Group lent entries by flat_idx for O(1) lookup? Simple linear scan over sorted copy is fast and pure.
    std::vector<std::pair<int32_t, int32_t>> by_flat;
    by_flat.reserve(lent.size());
    for (const auto& entry : lent) {
        if (entry.first >= 0) by_flat.push_back(entry);
    }
    std::sort(by_flat.begin(), by_flat.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });

    for (const auto& batch : ordered_batches) {
        for (std::size_t off = 0; off < batch.size(); off += cap) {
            const std::size_t end = std::min(off + cap, batch.size());
            RefillChunk ch;
            ch.pairs.assign(batch.begin() + static_cast<std::ptrdiff_t>(off),
                            batch.begin() + static_cast<std::ptrdiff_t>(end));
            for (const auto& [layer, expert] : ch.pairs) {
                const int32_t flat = layer * n_expert + expert;
                auto it = std::lower_bound(
                    by_flat.begin(), by_flat.end(), flat,
                    [](const auto& e, int32_t key) { return e.first < key; });
                for (; it != by_flat.end() && it->first == flat; ++it) {
                    ch.entries.push_back(*it);
                }
            }
            if (!ch.entries.empty()) chunks.push_back(std::move(ch));
        }
    }
    return chunks;
}

}  // namespace strata::core::refill_batch
