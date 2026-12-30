// hy4_prefix_rollback.h - pure-host prefix-reuse policy and snapshot geometry for Hy4-Flash serving.
//
// `strata-hy4 --serve --session-reuse 1` can keep the KV prefix of the previous request and reuse it for the
// next prompt.  An exact append only has to advance `pos`; a shorter/shifted prompt (for example a chat template
// or client that strips a trailing <think:...>...</think:...> block from the previous assistant turn) needs the
// state that advances with position rolled back to a matching earlier point:
//
//   * Sparse-layer MLA KV (`kcache` rows 0..pos-1) is append-only by physical position: rows < pos are never
//     rewritten by later positions, so truncating `pos` is exact with no copy.
//   * The SWA layer MLA KV is a ring of `ring >= window + Tc` slots.  Rolling back to `pos` only needs the
//     window rows [pos - window, pos - 1] restored to their ring slots; rows outside that window can never be
//     read by a position >= pos.
//   * IndexPool `ivg` is indexed by physical token position and `pooled` groups are append-only by group.
//     Completed groups < pos/kpool stay valid; only the partial tail `pos % kpool` rows of the current group
//     need restoring (0..kpool-1 rows per sparse layer).  The group is re-pooled by the chunk that completes it.
//   * DFly2 / DFly2-B6 have zero persistent draft KV.  Their capture state (`cap_p0`, `cap_rows`, hprev) is
//     rewritten by the prefill of the delta and is cleared on restore (fail-closed).
//
// Snapshots are host-memory only (0 persistent VRAM bytes), bounded to kMaxSnapshots entries.  The eviction
// policy retains the prompt-end anchor (the key <think>-strip recovery point), the earliest anchor, and spreads
// the remaining slots over the sequence instead of behaving as a plain FIFO.  If the longest common prefix lies
// before every valid snapshot the result is a clean cold reset (start = 0).
//
// Written without HIP headers so the pure policy / geometry is covered by a host unit test.
//
// Planted negative controls (each test build MUST exit RED rc=1):
//   -DSTRATA_NEGCTL_HY4_PREFIX_SELECT_GT_LCP  allow select_best_snapshot() to choose a snapshot past the LCP
//   -DSTRATA_NEGCTL_HY4_PREFIX_CORRUPT_RESTORE flip a byte in the restored SWA/IndexPool host copy
//   -DSTRATA_NEGCTL_HY4_PREFIX_RING_UNBOUNDED append snapshots without enforcing the ring capacity
#pragma once

#include <algorithm>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace hy4 {
namespace psnap {

constexpr int kMaxSnapshots = 8;
constexpr int kPeriodTokens = 4096;
constexpr int kSwaRowBytes = 576 * 2;   // MLA_ROW halves -> bytes
constexpr int kIdxRowBytes = 256 * 2;   // iv[128] | ig[128] halves -> bytes
constexpr int kSwaLayersHy4 = 30;
constexpr int kSparseLayersHy4 = 12;

struct Meta {
    int pos = -1;
    bool prompt_end = false;
};

inline bool valid(const Meta& m) { return m.pos >= 0; }

// Geometry of one snapshot for a given model layout.
struct Layout {
    int swa_layers = 0;
    int sparse_layers = 0;
    int ring = 0;
    int window = 512;
    int kpool = 4;

    int swa_count(int pos) const { return pos > 0 ? std::min(pos, window) : 0; }
    int idx_tail_count(int pos) const { return pos > 0 ? (pos % kpool) : 0; }
    size_t swa_bytes(int pos) const { return (size_t)swa_layers * (size_t)swa_count(pos) * (size_t)kSwaRowBytes; }
    size_t idx_bytes(int pos) const { return (size_t)sparse_layers * (size_t)idx_tail_count(pos) * (size_t)kIdxRowBytes; }
    size_t total_bytes(int pos) const { return swa_bytes(pos) + idx_bytes(pos); }
    size_t max_total_bytes() const {
        return (size_t)swa_layers * (size_t)window * (size_t)kSwaRowBytes +
               (size_t)sparse_layers * (size_t)(kpool > 0 ? kpool - 1 : 0) * (size_t)kIdxRowBytes;
    }
    bool valid() const { return ring > window && window > 0 && kpool > 0 && swa_layers >= 0 && sparse_layers >= 0; }
};

// Split the circular slot range for logical positions [first_pos, first_pos + count) into at most two
// contiguous slot ranges of the SWA ring.  count <= window < ring is required.
struct Seg {
    int slot = 0;
    int count = 0;
};
inline int ring_segments(int first_pos, int count, int ring, Seg out[2]) {
    if (count <= 0 || ring <= 0) return 0;
    const int slot0 = ((first_pos % ring) + ring) % ring;
    const int c1 = std::min(count, ring - slot0);
    out[0].slot = slot0;
    out[0].count = c1;
    int n = 1;
    if (c1 < count) {
        out[1].slot = 0;
        out[1].count = count - c1;
        n = 2;
    }
    return n;
}

inline int lcp_len(const std::vector<int32_t>& held, int held_n, const std::vector<int32_t>& prompt) {
    held_n = std::min(held_n, (int)held.size());
    const int n = std::min(held_n, (int)prompt.size());
    int i = 0;
    while (i < n && held[(size_t)i] == prompt[(size_t)i]) ++i;
    return i;
}

inline int find_pos(const std::vector<Meta>& snaps, int pos) {
    for (int i = 0; i < (int)snaps.size(); ++i)
        if (snaps[(size_t)i].pos == pos) return i;
    return -1;
}

// Highest valid snapshot with 0 < pos <= lcp and pos < prompt_n (at least one token still has to be prefilled
// so the caller gets logits for the request).
inline int select_best_snapshot(const std::vector<Meta>& snaps, int lcp, int prompt_n) {
    (void)lcp;  // read below unless the negative-control macro removes the LCP guard
    int best = -1;
    int best_pos = -1;
    for (int i = 0; i < (int)snaps.size(); ++i) {
        const Meta& m = snaps[(size_t)i];
        if (!valid(m) || m.pos <= 0 || m.pos >= prompt_n) continue;
#ifndef STRATA_NEGCTL_HY4_PREFIX_SELECT_GT_LCP
        if (m.pos > lcp) continue;
#endif
        if (m.pos > best_pos) {
            best_pos = m.pos;
            best = i;
        }
    }
    return best;
}

// Pick the slot that must be overwritten (or grown) to add a snapshot.
// Capacity is enforced: a free slot is reused first; otherwise one existing snapshot is evicted, protecting the
// latest prompt-end anchor and the earliest anchor, choosing the interior point in the densest cluster so the
// retained anchors stay evenly spread.  The metadata vector is mutated in place; the caller then stores payload.
inline int plan_add_slot(std::vector<Meta>& snaps, int pos, bool prompt_end, int cap) {
    for (int i = 0; i < (int)snaps.size() && i < cap; ++i) {
        if (!valid(snaps[(size_t)i])) {
            snaps[(size_t)i] = Meta{pos, prompt_end};
            return i;
        }
    }
    if ((int)snaps.size() < cap) {
        snaps.push_back(Meta{pos, prompt_end});
        return (int)snaps.size() - 1;
    }
#ifdef STRATA_NEGCTL_HY4_PREFIX_RING_UNBOUNDED
    snaps.push_back(Meta{pos, prompt_end});
    return (int)snaps.size() - 1;
#else
    const int n = (int)snaps.size();
    int latest_pe = -1, lowest = -1, highest = -1;
    for (int i = 0; i < n; ++i) {
        if (!valid(snaps[(size_t)i])) continue;
        const int p = snaps[(size_t)i].pos;
        if (snaps[(size_t)i].prompt_end && (latest_pe < 0 || p > snaps[(size_t)latest_pe].pos)) latest_pe = i;
        if (lowest < 0 || p < snaps[(size_t)lowest].pos) lowest = i;
        if (highest < 0 || p > snaps[(size_t)highest].pos) highest = i;
    }
    std::vector<uint8_t> prot((size_t)n, 0);
    if (!prompt_end && latest_pe >= 0) prot[(size_t)latest_pe] = 1;
    if (lowest >= 0) prot[(size_t)lowest] = 1;
    int victim = -1;
    long long best_gap = LLONG_MAX;
    bool best_pe = true;
    int best_pos = 0;
    for (int i = 0; i < n; ++i) {
        if (!valid(snaps[(size_t)i]) || prot[(size_t)i]) continue;
        const int p = snaps[(size_t)i].pos;
        int left = INT_MAX / 4, right = INT_MAX / 4;
        for (int j = 0; j < n; ++j) {
            if (j == i || !valid(snaps[(size_t)j])) continue;
            const int q = snaps[(size_t)j].pos;
            if (q < p) left = std::min(left, p - q);
            if (q > p) right = std::min(right, q - p);
        }
        if (p < pos) left = std::min(left, pos - p);
        if (p > pos) right = std::min(right, p - pos);
        const long long gap = (long long)left + (long long)right;
        const bool pe = snaps[(size_t)i].prompt_end;
        if (victim < 0 || gap < best_gap || (gap == best_gap && (best_pe && !pe)) ||
            (gap == best_gap && best_pe == pe && p < best_pos)) {
            victim = i;
            best_gap = gap;
            best_pe = pe;
            best_pos = p;
        }
    }
    if (victim < 0) {
        // Degenerate cap (all slots protected): evict the lowest-position entry except the newest one if possible.
        victim = lowest >= 0 ? lowest : 0;
        if (highest >= 0 && highest != victim) {
            bool any = false;
            for (int i = 0; i < n; ++i)
                if (i != highest && valid(snaps[(size_t)i])) any = true;
            if (any) victim = (lowest >= 0 && lowest != highest) ? lowest : highest;
        }
    }
    snaps[(size_t)victim] = Meta{pos, prompt_end};
    return victim;
#endif
}

inline void invalidate_after(std::vector<Meta>& snaps, int keep_max_pos) {
    for (Meta& m : snaps)
        if (valid(m) && m.pos > keep_max_pos) m = Meta{};
}

inline void clear_all(std::vector<Meta>& snaps) {
    for (Meta& m : snaps) m = Meta{};
}

inline bool is_periodic_pos(int pos, int period = kPeriodTokens) { return pos > 0 && period > 0 && pos % period == 0; }

inline int next_periodic_after(int p0, int period = kPeriodTokens) {
    if (period <= 0) return INT_MAX;
    const int base = p0 > 0 ? p0 : 0;
    return (base / period + 1) * period;
}

// Decision for one incoming request against the resident host tokens + snapshot metadata.
struct PrefixReusePlan {
    int start = 0;              // first position to prefill (RESUME start when resumed)
    int lcp = 0;
    bool resumed = false;       // emit RESUME <start>
    bool from_snapshot = false; // restore snapshot_index before prefilling
    int snapshot_index = -1;
};

inline PrefixReusePlan plan_prefix_reuse(const std::vector<int32_t>& held, int held_n, const std::vector<int32_t>& prompt,
                                         const std::vector<Meta>& snaps, bool session_reuse) {
    PrefixReusePlan out;
    if (!session_reuse || held_n <= 0 || prompt.empty()) return out;
    held_n = std::min(held_n, (int)held.size());
    if (held_n <= 0) return out;
    out.lcp = lcp_len(held, held_n, prompt);
    if (out.lcp == held_n && held_n < (int)prompt.size()) {
        out.start = held_n;
        out.resumed = true;
        return out;
    }
    const int idx = select_best_snapshot(snaps, out.lcp, (int)prompt.size());
    if (idx >= 0) {
        out.start = snaps[(size_t)idx].pos;
        out.resumed = true;
        out.from_snapshot = true;
        out.snapshot_index = idx;
    }
    return out;
}

// ---- host byte-copy helpers (same layout the HIP Runner copies row segments with; exercised by the host test) ----
inline void capture_ring_to_host(const uint8_t* ring_base, int ring, int pos, int window, uint8_t* dst) {
    const int count = pos > 0 ? std::min(pos, window) : 0;
    const int first = pos - count;
    Seg segs[2];
    const int n = ring_segments(first, count, ring, segs);
    size_t off = 0;
    for (int i = 0; i < n; ++i) {
        const size_t bytes = (size_t)segs[i].count * (size_t)kSwaRowBytes;
        std::memcpy(dst + off, ring_base + (size_t)segs[i].slot * (size_t)kSwaRowBytes, bytes);
        off += bytes;
    }
}

inline void restore_ring_from_host(uint8_t* ring_base, int ring, int pos, int window, const uint8_t* src) {
    const int count = pos > 0 ? std::min(pos, window) : 0;
    const int first = pos - count;
    Seg segs[2];
    const int n = ring_segments(first, count, ring, segs);
    size_t off = 0;
    for (int i = 0; i < n; ++i) {
        const size_t bytes = (size_t)segs[i].count * (size_t)kSwaRowBytes;
        std::memcpy(ring_base + (size_t)segs[i].slot * (size_t)kSwaRowBytes, src + off, bytes);
        off += bytes;
    }
#ifdef STRATA_NEGCTL_HY4_PREFIX_CORRUPT_RESTORE
    if (n > 0 && segs[0].count > 0) ring_base[(size_t)segs[0].slot * (size_t)kSwaRowBytes] ^= 0x01u;
#endif
}

inline void capture_idx_tail_to_host(const uint8_t* ivg_base, int pos, int kpool, uint8_t* dst) {
    const int t = pos > 0 ? (pos % kpool) : 0;
    if (t <= 0) return;
    const int base = pos - t;
    std::memcpy(dst, ivg_base + (size_t)base * (size_t)kIdxRowBytes, (size_t)t * (size_t)kIdxRowBytes);
}

inline void restore_idx_tail_from_host(uint8_t* ivg_base, int pos, int kpool, const uint8_t* src) {
    const int t = pos > 0 ? (pos % kpool) : 0;
    if (t <= 0) return;
    const int base = pos - t;
    std::memcpy(ivg_base + (size_t)base * (size_t)kIdxRowBytes, src, (size_t)t * (size_t)kIdxRowBytes);
#ifdef STRATA_NEGCTL_HY4_PREFIX_CORRUPT_RESTORE
    ivg_base[(size_t)base * (size_t)kIdxRowBytes] ^= 0x01u;
#endif
}

}  // namespace psnap
}  // namespace hy4
