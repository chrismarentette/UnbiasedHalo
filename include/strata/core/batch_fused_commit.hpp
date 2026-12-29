// include/strata/core/batch_fused_commit.hpp - Pure-host state machine for deferred/fused batch commit+window
// and batch g_qfuse() GDN q8_1 slice offset calculation. Zero CUDA/HIP dependencies, zero new STRATA_* switches.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::core {

enum class BatchCommitAction : uint8_t {
    None = 0,
    Defer,
    Fuse,
    FlushAsync,
    FlushSync,
};

enum class BatchBoundaryEvent : uint8_t {
    Done = 0,
    Stop,
    Yield,
    Admission,
    SoloInterleave,
    SlotReuse,
    Eos,
    LoopAdapter,
    KvSaveRestore,
};

struct BatchDeferState {
    bool pending = false;
    uint64_t prev_bkey = 0;
    int prev_rows = 0;
    int prev_pass_slot = 0;
    int prev_head_slot = 0;

    void clear() noexcept {
        pending = false;
        prev_bkey = 0;
        prev_rows = 0;
        prev_pass_slot = 0;
        prev_head_slot = 0;
    }

    void record(uint64_t bkey, int rows, int pass_slot, int head_slot) noexcept {
        pending = true;
        prev_bkey = bkey;
        prev_rows = rows;
        prev_pass_slot = pass_slot;
        prev_head_slot = head_slot;
    }
};

/// Compute the byte offset into `xq_` for a slot group starting at token `first_tok`
/// within a window whose batch slice starts at `tb`.
/// Each q8_1 block covers 32 FP32 elements and occupies 36 bytes (2B scale + 2B sum + 32B quants).
inline size_t gdn_qfuse_q8_1_offset_bytes(int first_tok, int tb, size_t zv) noexcept {
    if (first_tok < tb || (zv & 31u) != 0) return 0;
    return static_cast<size_t>(first_tok - tb) * (zv / 32u) * 36u;
}

/// Decide what to do when a batch window's accepted slot prefixes are ready to commit.
/// Fail-closed: never defer on nan_flush, EOS/slot completion, non-resident doorbell mode,
/// or when loop_adapter is active.
inline BatchCommitAction on_batch_commit_ready(bool defer_enabled,
                                               bool ar_on,
                                               bool any_slot_done,
                                               bool nan_flush,
                                               bool loop_active) noexcept {
    if (nan_flush) return BatchCommitAction::FlushSync;
    if (!defer_enabled || !ar_on || any_slot_done || loop_active) {
        return BatchCommitAction::FlushSync;
    }
    return BatchCommitAction::Defer;
}

/// Decide how to handle a pending deferred batch commit when the next batch window starts.
inline BatchCommitAction on_next_batch_window(const BatchDeferState& st,
                                              uint64_t /*next_bkey*/,
                                              bool ar_on,
                                              int pass_slot,
                                              int head_slot,
                                              bool cache_has_room) noexcept {
    if (!st.pending) return BatchCommitAction::None;
    if (!ar_on || !cache_has_room || st.prev_pass_slot != pass_slot || st.prev_head_slot != head_slot) {
        return BatchCommitAction::FlushAsync;
    }
    return BatchCommitAction::Fuse;
}

/// Decide how to handle a pending deferred batch commit on a boundary event.
/// Every boundary event flushes synchronously if a commit is pending.
inline BatchCommitAction on_batch_boundary_event(const BatchDeferState& st,
                                                 BatchBoundaryEvent /*ev*/) noexcept {
    return st.pending ? BatchCommitAction::FlushSync : BatchCommitAction::None;
}

/// Pack two 64-bit bkeys into a single cache key for fused commit+window graphs.
inline uint64_t batch_fuse_graph_key(uint64_t prev_bkey, uint64_t next_bkey) noexcept {
    // Mix symmetrically with non-trivial shift so (A, B) != (B, A) and collisions are minimized.
    return (prev_bkey * 0x9e3779b97f4a7c15ULL) ^ (next_bkey + (prev_bkey << 6) + (prev_bkey >> 2));
}

}  // namespace strata::core
