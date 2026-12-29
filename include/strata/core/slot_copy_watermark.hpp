// include/strata/core/slot_copy_watermark.hpp - pure-host watermark bookkeeping for delta direct slot copies.
//
// UnbiasedHalo unbiased-halo:5a3089 (spec cccab5): avoid re-copying the unchanged page-aligned K/V prefix on the
// existing STRATA_SLOT_COPY_DIRECT path between the main sessions and batch slots.
// Header-only, zero CUDA/HIP runtime dependencies, zero new STRATA_* env switches.
//
// 0-ULP contract: a nonzero keep_tokens is returned ONLY when both source and destination are guaranteed by
// construction to hold byte-identical K/V pages strictly below floor(keep_tokens / page_size) * page_size
// (and completed indexer blocks strictly below floor(keep_tokens / idx_block)). For the MTP draft layer,
// slot_copy_draft_keep_tokens() subtracts 1 so the final cell's page is always refreshed (matching
// conversation_snapshot_save). Any unknown, invalidated, checkpoint-target, or mismatched state returns 0
// (conservative full copy).
#pragma once

#include <cstdint>

namespace strata::core {

struct SlotCopyWatermark {
    int64_t sync_upto = -1;      ///< Token count last synced between this slot and main (-1: invalid/unknown).
    uint64_t sync_conv = 0;      ///< Conversation epoch shared with main at last sync (0: none).
    uint64_t sync_main_gen = 0;  ///< Main prefix generation at last sync (guards in-direction delta).

    void reset() {
        sync_upto = -1;
        sync_conv = 0;
        sync_main_gen = 0;
    }
};

struct SlotCopyMainState {
    uint64_t conv = 0;        ///< Active conversation epoch in main (0: none / invalidated).
    uint64_t prefix_gen = 0;  ///< Monotonic generation bumped on every main write or invalidation.
    uint64_t next_conv = 0;   ///< Monotonic epoch allocator (never returns 0).
    int64_t valid_upto = -1;  ///< Prefix length in main guaranteed untouched for `conv` (-1: invalid).

    void invalidate() {
        conv = 0;
        valid_upto = -1;
        ++prefix_gen;
    }

    /// Call before main executes a prompt read or decode starting at `resume`.
    /// When continuing strictly from `from_live && resume >= valid_upto`, main only writes at/above `valid_upto`,
    /// so `conv` and `valid_upto` remain valid for a subsequent out-direction copy back into the paired slot.
    /// `prefix_gen` is always bumped because main's live tail/running state is about to change (forcing full
    /// copy on an in-direction copy unless re-synced first).
    void on_main_continue(int64_t resume, bool from_live) {
        if (!from_live || conv == 0 || valid_upto < 0 || resume < valid_upto) {
            invalidate();
            return;
        }
        ++prefix_gen;
    }

    uint64_t alloc_conv() {
        ++next_conv;
        if (next_conv == 0) ++next_conv;
        return next_conv;
    }
};

/// Returns the unchanged token watermark for main -> slot copy (`copy_to_slot`), or 0 for a full copy.
inline int64_t slot_copy_out_keep_tokens(const SlotCopyMainState& main, const SlotCopyWatermark& slot,
                                         int64_t upto) {
    if (upto <= 0 || main.conv == 0 || slot.sync_conv != main.conv) return 0;
    if (slot.sync_upto <= 0 || main.valid_upto < slot.sync_upto || upto < slot.sync_upto) return 0;
    return slot.sync_upto;
}

/// Returns the unchanged token watermark for slot -> main copy (`copy_from_slot`), or 0 for a full copy.
/// Checkpoint-target resumes (`from_checkpoint == true`) always return 0 (conservative full direct copy).
inline int64_t slot_copy_in_keep_tokens(const SlotCopyMainState& main, const SlotCopyWatermark& slot,
                                        int64_t upto, bool from_checkpoint) {
    if (from_checkpoint || upto <= 0 || main.conv == 0 || slot.sync_conv != main.conv) return 0;
    if (slot.sync_main_gen != main.prefix_gen) return 0;
    if (slot.sync_upto <= 0 || main.valid_upto < slot.sync_upto || upto < slot.sync_upto) return 0;
    return slot.sync_upto;
}

/// Draft KV final cell may not have been computed at sync time; subtract 1 so its page is always refreshed
/// (mirrors src/core/conversation_snapshot.cpp:324-328).
inline int64_t slot_copy_draft_keep_tokens(int64_t keep_tokens) {
    return keep_tokens > 1 ? keep_tokens - 1 : 0;
}

/// Record a successful direct main -> slot copy of `[0, upto)`.
inline void slot_copy_record_out(SlotCopyMainState& main, SlotCopyWatermark& slot, int64_t upto) {
    if (upto < 0) {
        slot.reset();
        return;
    }
    const uint64_t conv = (main.conv != 0 && slot.sync_conv == main.conv) ? main.conv : main.alloc_conv();
    main.conv = conv;
    main.valid_upto = upto;
    slot.sync_conv = conv;
    slot.sync_upto = upto;
    slot.sync_main_gen = main.prefix_gen;
}

/// Record a successful direct slot -> main copy of `[0, upto)`.
/// Checkpoint-target resumes (`from_checkpoint == true`) invalidate both main and slot watermarks.
inline void slot_copy_record_in(SlotCopyMainState& main, SlotCopyWatermark& slot, int64_t upto,
                                bool from_checkpoint) {
    if (from_checkpoint || upto < 0) {
        slot.reset();
        main.invalidate();
        return;
    }
    const uint64_t conv = (main.conv != 0 && slot.sync_conv == main.conv) ? main.conv : main.alloc_conv();
    ++main.prefix_gen;
    main.conv = conv;
    main.valid_upto = upto;
    slot.sync_conv = conv;
    slot.sync_upto = upto;
    slot.sync_main_gen = main.prefix_gen;
}

}  // namespace strata::core
