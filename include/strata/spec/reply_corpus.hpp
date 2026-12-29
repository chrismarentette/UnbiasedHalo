// include/strata/spec/reply_corpus.hpp
//
// Cross-turn Reply Corpus Ring Buffer for speculative draft lookup.
//
// Ported with attribution from bpx03/QEngine@6292efc45 (FLASH_CORPUS), MIT License:
//   Copyright (c) bpx03 / QEngine contributors (MIT License)
//   A 1M-token ring buffer (4 MiB host RAM) of recent generated reply tokens across turns/conversations
//   used as a second source of copied speculative drafts. Output tokens are verified identically by the
//   target model, preserving 0-ULP bit-exact parity vs no-corpus execution.
//
// Design:
//   - Fixed 1M-token ring buffer (`1 << 20` int32_t = 4 MiB), allocated once per session.
//   - Fixed direct-bucket 4-way hash table indexed by the last `kMinMatch` (4) tokens.
//   - O(1) amortized append and O(1) strictly bounded lookup (no unbounded probe loops).
//   - Turn-boundary sentinel (`kSentinel = -1`) inserted between turns so matches and continuations
//     never bridge unrelated replies.
//   - Monotonic `uint64_t` logical head index so ring wrap-around age checks are exact.
//   - Zero steady-state allocations.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::spec {

class ReplyCorpus {
public:
    static constexpr size_t kCapacity = 1u << 20;          // 1,048,576 tokens = 4 MiB int32_t ring
    static constexpr size_t kMask = kCapacity - 1;
    static constexpr size_t kTableBuckets = 1u << 17;    // 131,072 direct-mapped 4-way buckets
    static constexpr size_t kTableMask = kTableBuckets - 1;
    static constexpr int kWays = 4;
    static constexpr int kMinMatch = 4;                  // n=4..6 suffix match (minimum 4)
    static constexpr int kMaxMatch = 6;                  // maximum suffix length extended
    static constexpr int32_t kSentinel = -1;             // turn boundary separator (never a valid token)

    ReplyCorpus() : ring_(kCapacity, kSentinel), buckets_(kTableBuckets) {}

    /// Reset ring buffer and index. Keeps allocated memory (zero reallocation).
    void reset() {
        std::fill(ring_.begin(), ring_.end(), kSentinel);
        std::fill(buckets_.begin(), buckets_.end(), Bucket{});
        head_ = 0;
        run_len_ = 0;
        turn_start_ = 0;
    }

    /// Insert a turn-boundary sentinel so drafts never bridge unrelated replies.
    void end_turn() {
        ring_[head_ & kMask] = kSentinel;
        ++head_;
        run_len_ = 0;
        turn_start_ = head_;
    }

    /// Append a single emitted/accepted token. Negative tokens are treated as turn boundaries.
    void append(int32_t token) {
        if (token < 0) {
            end_turn();
            return;
        }
        const uint64_t pos = head_;
        ring_[pos & kMask] = token;
        ++head_;
        ++run_len_;
        if (run_len_ < static_cast<uint64_t>(kMinMatch)) return;

        const uint64_t key = hash4_at(pos);
        Bucket& b = buckets_[key & kTableMask];
        for (int w = kWays - 1; w > 0; --w) {
            b.pos[w] = b.pos[w - 1];
            b.key[w] = b.key[w - 1];
        }
        b.pos[0] = pos;
        b.key[0] = key;
        if (b.n < kWays) ++b.n;
    }

    /// Append a batch of tokens.
    void append(const int32_t* tokens, size_t n) {
        if (tokens == nullptr || n == 0) return;
        for (size_t i = 0; i < n; ++i) append(tokens[i]);
    }

    /// Propose up to `max_k` continuation tokens following the most recent longest match
    /// (length `kMinMatch..kMaxMatch`) of the tail of `query[0..n_query-1]`.
    /// Returns the number of tokens written to `out` (0 on no match or invalid args).
    /// If `out_match_len` is non-null, writes the matched suffix length (0 on miss).
    int propose(const int32_t* query, size_t n_query, int max_k, int32_t* out,
                int* out_match_len = nullptr) const {
        if (out_match_len != nullptr) *out_match_len = 0;
        if (query == nullptr || out == nullptr || max_k <= 0 || n_query < static_cast<size_t>(kMinMatch)) {
            return 0;
        }
        if (head_ < static_cast<uint64_t>(kMinMatch)) return 0;

        // Reject if any of the last kMinMatch query tokens is negative / sentinel.
        const size_t q_end = n_query - 1;
        for (int i = 0; i < kMinMatch; ++i) {
            if (query[q_end - static_cast<size_t>(i)] < 0) return 0;
        }

        const uint64_t key = hash4(
            query[q_end - 3],
            query[q_end - 2],
            query[q_end - 1],
            query[q_end]);
        const Bucket& b = buckets_[key & kTableMask];
        const int max_ext = static_cast<int>(std::min<size_t>(n_query, static_cast<size_t>(kMaxMatch)));

        uint64_t best_pos = 0;
        int best_len = 0;

        for (int w = 0; w < b.n; ++w) {
            if (b.key[w] != key) continue;
            const uint64_t p = b.pos[w];
            // Exclude the active current turn (prevents self-shadowing while appending tokens).
            if (p >= turn_start_ || !is_live(p)) continue;
            // Skip matches with no continuation token (e.g. sentinel-ended turn tail) so they
            // do not shadow earlier turns in the same bucket that have continuations.
            const uint64_t next_p = p + 1;
            if (next_p >= head_ || !is_live(next_p) || ring_[next_p & kMask] == kSentinel) continue;

            int len = 0;
            while (len < max_ext) {
                if (len > 0 && p < static_cast<uint64_t>(len)) break;
                const uint64_t rp = p - static_cast<uint64_t>(len);
                if (!is_live(rp)) break;
                const int32_t rt = ring_[rp & kMask];
                const int32_t qt = query[q_end - static_cast<size_t>(len)];
                if (rt == kSentinel || qt < 0 || rt != qt) break;
                ++len;
            }
            // Buckets are ordered most-recent-first, so strict '>' keeps the most recent on ties.
            if (len >= kMinMatch && len > best_len) {
                best_len = len;
                best_pos = p;
            }
        }

        if (best_len < kMinMatch) return 0;

        int k = 0;
        for (int step = 1; step <= max_k; ++step) {
            const uint64_t q = best_pos + static_cast<uint64_t>(step);
            if (q >= head_ || !is_live(q)) break;
            const int32_t tok = ring_[q & kMask];
            if (tok == kSentinel) break;
            out[k++] = tok;
        }
        if (k > 0 && out_match_len != nullptr) *out_match_len = best_len;
        return k;
    }

    uint64_t total_appended() const { return head_; }
    size_t capacity() const { return kCapacity; }

private:
    struct Bucket {
        uint64_t key[kWays] = {};
        uint64_t pos[kWays] = {};
        uint8_t n = 0;
    };

    static uint64_t mix64(uint64_t x) {
        x ^= x >> 33;
        x *= 0xff51afd7ed558ccdull;
        x ^= x >> 33;
        x *= 0xc4ceb9fe1a85ec53ull;
        return x ^ (x >> 33);
    }

    static uint64_t hash4(int32_t a, int32_t b, int32_t c, int32_t d) {
        uint64_t h = static_cast<uint32_t>(a) * 0x9E3779B97F4A7C15ull;
        h ^= mix64(static_cast<uint32_t>(b) + 0x632BE59BD9B4E019ull);
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(c)) * 0xBF58476D1CE4E5B9ull;
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(d)) << 1;
        return mix64(h) | 1ull;  // never 0
    }

    uint64_t hash4_at(uint64_t pos) const {
        return hash4(
            ring_[(pos - 3) & kMask],
            ring_[(pos - 2) & kMask],
            ring_[(pos - 1) & kMask],
            ring_[pos & kMask]);
    }

    bool is_live(uint64_t pos) const {
        return pos < head_ && (head_ - pos) <= kCapacity;
    }

    std::vector<int32_t> ring_;
    std::vector<Bucket> buckets_;
    uint64_t head_ = 0;
    uint64_t run_len_ = 0;
    uint64_t turn_start_ = 0;
};

}  // namespace strata::spec
