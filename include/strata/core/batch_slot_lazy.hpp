#pragma once
// include/strata/core/batch_slot_lazy.hpp - lazy multi-slot allocation & expert-cache budget coordination.
//
// Ported from bpx03/QEngine@f74809090 (v2.7.2 FLASH_SLOT_LAZY pattern), MIT License.
// Copyright (c) QEngine contributors. Adapted for UnbiasedHalo (0 new STRATA_* switches, 0-ULP parity).
//
// Pure C++20 header with zero CUDA/HIP runtime dependencies: both the host CTest and hipcc compile it unchanged.
//
// Problem solved:
//   Eagerly allocating all `--batch N` SessionState arenas at startup permanently shrinks the resident
//   ExpertCache by N * slot_bytes even when only 0 or 1 slot is active.  With lazy slot activation, slot arenas
//   are allocated strictly on admission (outside hipStreamBeginCapture!) and reclaimed when idle or under budget
//   pressure:
//     * If free VRAM already covers slot_bytes + reserve_bytes, allocate directly without touching ExpertCache
//       (zero expert residency change -> bit-exact 0-ULP output).
//     * Otherwise, reclaim any uncached idle allocated slot first (freeing dead memory before evicting experts).
//     * Next, if an elastic ExpertCache can spare segments down to its floor, shrink it and borrow that headroom.
//     * Otherwise, reclaim the oldest cached idle allocated slot before retrying.
//     * If none of those can cover the deficit (or if a stream capture is active), refuse fail-closed.

#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

namespace strata::core {

enum class BatchSlotAdmitAction : int {
    ReuseAllocated = 0,
    AllocateDirect = 1,
    ReclaimAndRetry = 2,
    BorrowFromCache = 3,
    RefuseInsufficientBudget = 4,
};

struct BatchSlotBudgetInput {
    uint64_t free_bytes = 0;          ///< Live free VRAM reported by the driver
    uint64_t reserve_bytes = 0;       ///< Headroom that must remain free (--vram-reserve-mib)
    uint64_t cache_mapped_bytes = 0;  ///< Currently backed ExpertCache bytes (0 if absent/non-elastic)
    uint64_t cache_floor_bytes = 0;   ///< Minimum backed ExpertCache bytes that must remain resident
    uint64_t cache_segment_bytes = 0; ///< Segment granularity for ExpertCache::shrink (0 = exact bytes)
    bool cache_elastic = false;       ///< True only when ExpertCache::shrink/grow is safe to invoke
    bool in_graph_capture = false;    ///< Must be false; allocations inside stream capture are illegal
};

struct BatchSlotAdmitPlan {
    BatchSlotAdmitAction action = BatchSlotAdmitAction::RefuseInsufficientBudget;
    int reclaim_slot = -1;            ///< Victim slot when action == ReclaimAndRetry
    uint64_t keep_cache_bytes = 0;    ///< Target size for ExpertCache::shrink when action == BorrowFromCache
    uint64_t borrow_bytes = 0;        ///< Bytes released from ExpertCache when action == BorrowFromCache
    uint64_t deficit_bytes = 0;       ///< Bytes missing beyond free_bytes
};

struct BatchSlotRestorePlan {
    bool should_grow_cache = false;
    uint64_t target_cache_bytes = 0;  ///< Mapped + recoverable headroom, capped at cache_full_bytes
};

class BatchSlotLazyState {
public:
    void configure(bool enabled, int max_slots, uint64_t slot_bytes) {
        enabled_ = enabled && max_slots > 0 && slot_bytes > 0;
        max_slots_ = max_slots > 0 ? max_slots : 0;
        slot_bytes_ = slot_bytes;
        total_borrowed_bytes_ = 0;
        alloc_count_ = 0;
        reclaim_count_ = 0;
        tick_ = 0;
        allocated_.assign((size_t) max_slots_, 0);
        active_.assign((size_t) max_slots_, 0);
        cached_.assign((size_t) max_slots_, 0);
        last_used_tick_.assign((size_t) max_slots_, 0);
    }

    bool enabled() const { return enabled_; }
    int max_slots() const { return max_slots_; }
    uint64_t slot_bytes() const { return slot_bytes_; }
    uint64_t total_borrowed_bytes() const { return total_borrowed_bytes_; }
    uint64_t alloc_count() const { return alloc_count_; }
    uint64_t reclaim_count() const { return reclaim_count_; }

    int allocated_count() const {
        int n = 0;
        for (uint8_t a : allocated_) n += a ? 1 : 0;
        return n;
    }

    bool is_allocated(int slot) const {
        return valid_slot(slot) && allocated_[(size_t) slot] != 0;
    }

    void mark_allocated(int slot) {
        if (!valid_slot(slot)) return;
        if (allocated_[(size_t) slot] == 0) ++alloc_count_;
        allocated_[(size_t) slot] = 1;
        last_used_tick_[(size_t) slot] = ++tick_;
    }

    void mark_active(int slot, bool active) {
        if (!valid_slot(slot)) return;
        active_[(size_t) slot] = active ? 1 : 0;
        last_used_tick_[(size_t) slot] = ++tick_;
    }

    void mark_cached(int slot, bool cached) {
        if (!valid_slot(slot)) return;
        cached_[(size_t) slot] = cached ? 1 : 0;
        if (cached) last_used_tick_[(size_t) slot] = ++tick_;
    }

    void mark_reclaimed(int slot) {
        if (!valid_slot(slot)) return;
        if (allocated_[(size_t) slot] != 0) ++reclaim_count_;
        allocated_[(size_t) slot] = 0;
        active_[(size_t) slot] = 0;
        cached_[(size_t) slot] = 0;
        last_used_tick_[(size_t) slot] = 0;
    }

    void record_borrow(uint64_t bytes) {
        const uint64_t max_u64 = std::numeric_limits<uint64_t>::max();
        total_borrowed_bytes_ = (bytes > max_u64 - total_borrowed_bytes_) ? max_u64 : (total_borrowed_bytes_ + bytes);
    }

    void record_return(uint64_t bytes) {
        total_borrowed_bytes_ = bytes >= total_borrowed_bytes_ ? 0 : (total_borrowed_bytes_ - bytes);
    }

    /// Pick the oldest idle allocated slot suitable for reclamation.
    /// When include_cached is false, only uncached idle slots are eligible.
    int pick_idle_reclaim_victim(int exclude_slot, bool include_cached) const {
        int best = -1;
        uint64_t best_tick = std::numeric_limits<uint64_t>::max();
        for (int s = 0; s < max_slots_; ++s) {
            if (s == exclude_slot) continue;
            if (allocated_[(size_t) s] == 0) continue;
#ifndef STRATA_NEGCTL_LAZY_RECLAIM_ACTIVE
            if (active_[(size_t) s] != 0) continue;
#endif
            if (!include_cached && cached_[(size_t) s] != 0) continue;
            const uint64_t t = last_used_tick_[(size_t) s];
            if (best < 0 || t < best_tick) {
                best = s;
                best_tick = t;
            }
        }
        return best;
    }

    BatchSlotAdmitPlan plan_admit(int slot, const BatchSlotBudgetInput& in) const {
        BatchSlotAdmitPlan plan;
        if (!valid_slot(slot) || slot_bytes_ == 0) return plan;
        if (allocated_[(size_t) slot] != 0) {
            plan.action = BatchSlotAdmitAction::ReuseAllocated;
            return plan;
        }
#ifndef STRATA_NEGCTL_LAZY_ALLOW_IN_CAPTURE
        // hipGraph capture safety: hipMalloc/cudaMalloc and ExpertCache::shrink are illegal during capture.
        if (in.in_graph_capture) return plan;
#else
        // PLANTED FAULT (negative control): permits slot allocation inside active stream capture.
        (void) in.in_graph_capture;
#endif
        const uint64_t max_u64 = std::numeric_limits<uint64_t>::max();
        if (slot_bytes_ > max_u64 - in.reserve_bytes) {
            plan.deficit_bytes = max_u64;
            return plan;
        }
        const uint64_t need = slot_bytes_ + in.reserve_bytes;
        if (in.free_bytes >= need) {
            plan.action = BatchSlotAdmitAction::AllocateDirect;
            return plan;
        }
        const uint64_t deficit = need - in.free_bytes;
        plan.deficit_bytes = deficit;

        // 1. Reclaim any uncached idle slot first: zero expert-cache or conversation-cache loss.
        if (const int victim = pick_idle_reclaim_victim(slot, /*include_cached=*/false); victim >= 0) {
            plan.action = BatchSlotAdmitAction::ReclaimAndRetry;
            plan.reclaim_slot = victim;
            return plan;
        }

        // 2. Borrow from an elastic ExpertCache down to its floor (segment-aligned when segmented).
        if (in.cache_elastic && in.cache_mapped_bytes > 0) {
#ifdef STRATA_NEGCTL_LAZY_IGNORE_FLOOR
            // PLANTED FAULT (negative control): ignores cache_floor_bytes when borrowing from the cache.
            const uint64_t effective_floor = 0;
#else
            const uint64_t effective_floor = in.cache_floor_bytes;
#endif
            if (in.cache_mapped_bytes > effective_floor && deficit <= in.cache_mapped_bytes) {
                uint64_t floor_bound = effective_floor;
                uint64_t keep = in.cache_mapped_bytes - deficit;
                if (in.cache_segment_bytes > 0) {
                    const uint64_t seg = in.cache_segment_bytes;
                    // Round floor UP so ExpertCache::shrink never drops below cache_floor_bytes.
                    if (effective_floor == 0) {
                        floor_bound = 0;
                    } else if (effective_floor <= max_u64 - (seg - 1)) {
                        floor_bound = ((effective_floor + seg - 1) / seg) * seg;
                    } else {
                        floor_bound = max_u64;
                    }
                    // Round keep DOWN so ExpertCache::shrink frees at least deficit bytes.
                    keep = (keep / seg) * seg;
                }
                if (keep >= floor_bound && keep < in.cache_mapped_bytes) {
                    plan.action = BatchSlotAdmitAction::BorrowFromCache;
                    plan.keep_cache_bytes = keep;
                    plan.borrow_bytes = in.cache_mapped_bytes - keep;
                    return plan;
                }
            }
        }

        // 3. Last resort before refusing: reclaim the oldest cached idle slot.
        if (const int victim = pick_idle_reclaim_victim(slot, /*include_cached=*/true); victim >= 0) {
            plan.action = BatchSlotAdmitAction::ReclaimAndRetry;
            plan.reclaim_slot = victim;
            return plan;
        }

        plan.action = BatchSlotAdmitAction::RefuseInsufficientBudget;
        return plan;
    }

    BatchSlotRestorePlan plan_cache_restore(uint64_t free_bytes, uint64_t reserve_bytes,
                                            uint64_t cache_mapped_bytes, uint64_t cache_full_bytes) const {
        BatchSlotRestorePlan plan;
        plan.target_cache_bytes = cache_mapped_bytes;
        if (total_borrowed_bytes_ == 0 || cache_mapped_bytes >= cache_full_bytes || free_bytes <= reserve_bytes)
            return plan;
        const uint64_t headroom = free_bytes - reserve_bytes;
        const uint64_t missing = cache_full_bytes - cache_mapped_bytes;
        const uint64_t recoverable = std::min({headroom, missing, total_borrowed_bytes_});
        if (recoverable == 0) return plan;
        plan.should_grow_cache = true;
        plan.target_cache_bytes = cache_mapped_bytes + recoverable;
        return plan;
    }

private:
    bool valid_slot(int slot) const { return slot >= 0 && slot < max_slots_; }

    bool enabled_ = false;
    int max_slots_ = 0;
    uint64_t slot_bytes_ = 0;
    uint64_t total_borrowed_bytes_ = 0;
    uint64_t alloc_count_ = 0;
    uint64_t reclaim_count_ = 0;
    uint64_t tick_ = 0;
    std::vector<uint8_t> allocated_;
    std::vector<uint8_t> active_;
    std::vector<uint8_t> cached_;
    std::vector<uint64_t> last_used_tick_;
};

}  // namespace strata::core
