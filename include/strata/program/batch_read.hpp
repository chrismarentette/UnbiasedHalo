// include/strata/program/batch_read.hpp - how --batch reads a prompt in pieces (header-only: it is arithmetic).
//
// A prompt read with --batch stops between two pieces to (a) let the slots decode and (b) look for a BYIELD (a
// shorter request is waiting).  The pieces always end on a multiple of the prompt chunk, so they read exactly the
// chunks a single run would.
#pragma once

#include <algorithm>
#include <cstdint>

namespace strata::program {

/// Tokens of the next piece of a --batch prompt read, or 0 for "the whole rest in one run".
///   beside_slots: some slot is decoding (its windows run between the pieces)
///   layer_split / piped: the read goes through a layer split's stages / the pipelined groups
///   chunks_per_piece: for a layer split with no slot decoding, the pieces' length in chunks (0: one run)
/// A layer split reads its stages as a pipeline over one run's chunks, so a piece costs a pipeline fill; with slots
/// decoding the pieces are single chunks anyway.  With no slot decoding a piece is `chunks_per_piece` chunks: long
/// enough to keep the pipeline full, short enough that a BYIELD is taken within a few chunks (it used to wait for the
/// whole prompt, and the long prompt then held its slot: "ERR BGEN: no such free slot" for the request that should
/// have taken over).
inline int64_t batch_read_piece(bool batch, bool piped, bool layer_split, bool beside_slots, int64_t chunk,
                                int64_t chunks_per_piece) {
    if (!batch || piped) return 0;
    chunk = std::max<int64_t>(chunk, 1);
    if (!layer_split || beside_slots) return chunk;
    return chunks_per_piece > 0 ? chunk * chunks_per_piece : 0;
}

/// What a configuration has that keeps the concurrent read (STRATA_PIPED_CONCURRENT=1) off.
struct ConcurrentReadSetup {
    bool prefill_help = false;      ///< STRATA_PREFILL_HELP: the idle stage's help allocates on the read's thread
    bool split_mtp_batch = false;   ///< STRATA_SPLIT_MTP_BATCH: the batched draft K/V frees there (a free waits)
    bool fs_slots = false;          ///< STRATA_FS_SLOTS (Foresight swap space): serving a doorbell makes a CUDA call
    bool pcie_dma = false;          ///< --pcie-mode dma: the same (its copies)
    bool helper_caches = false;     ///< --expert-cache-device1..3 (and --remote-expert-opt on them), a prompt source of
                                    ///< its own; --remote-expert-opt alone is inert on a plain layer split
    bool staged_source = false;     ///< the GGUF source stages its blobs (in place, unbuffered, STRATA_IO_PREFETCH):
                                    ///< it recycles the buffers it hands out, one thread at a time
    bool other_source = false;      ///< an expert source that is neither the GGUF source nor the arena
};

/// Why the concurrent read stays off with `s` (the first reason, for the log line), or nullptr when it can run.
inline const char* concurrent_read_off(const ConcurrentReadSetup& s) {
    if (s.prefill_help) return "STRATA_PREFILL_HELP";
    if (s.split_mtp_batch) return "STRATA_SPLIT_MTP_BATCH";
    if (s.fs_slots) return "STRATA_FS_SLOTS";
    if (s.pcie_dma) return "--pcie-mode dma";
    if (s.helper_caches) return "the helper caches (--expert-cache-device1..3)";
    if (s.staged_source)
        return "an expert source that stages its blobs (the GGUF in place, unbuffered, STRATA_IO_PREFETCH)";
    if (s.other_source) return "this expert source";
    return nullptr;
}

/// Tokens of the next piece of a prompt read on the pipelined slot groups (--batch-groups > 1 on a layer split, #1906),
/// or 0 for "the whole rest in one run" (the opt-in is off).
///   piece_tokens: STRATA_PIPED_READ_PIECE, rounded down to whole chunks (at least one, at most kPipedMaxChunks)
/// A piece is one pipelined run over its chunks, so the stages stay overlapped inside it and only its end drains the
/// pipeline.  At a piece's end the decoding slots decode, and a waiting shorter request can take over (BYIELD), as
/// between the pieces of a read off the pipeline.
inline constexpr int64_t kPipedMaxChunks = 32;
inline int64_t piped_read_piece(int64_t piece_tokens, int64_t chunk) {
    if (piece_tokens <= 0) return 0;
    chunk = std::max<int64_t>(chunk, 1);
    return std::clamp<int64_t>(piece_tokens / chunk, 1, kPipedMaxChunks) * chunk;
}

/// The slots' decode time between two pieces: share x the piece's time (STRATA_BATCH_DECODE_SHARE, the rule the
/// one-GPU path uses between chunks), at most cap_ms (STRATA_PIPED_DECODE_MAX_MS; <= 0: no cap), at least floor_ms
/// (STRATA_PIPED_DECODE_MIN_MS).
inline double piped_decode_budget_ms(double piece_ms, double share, double cap_ms, double floor_ms) {
    double b = std::max(0.0, share) * std::max(0.0, piece_ms);
    if (cap_ms > 0.0) b = std::min(b, cap_ms);
    return std::max(b, std::max(0.0, floor_ms));
}

/// Prompts arriving back to back: a piecewise read that starts within kPipedLeadInWindowMs + budget_ms of the
/// previous piecewise read's end first gives the slots one decode budget (otherwise they stop for both reads).
///   ms_since_prev_end: < 0 when there was no piecewise read yet
inline constexpr double kPipedLeadInWindowMs = 1000.0;
inline bool piped_read_lead_in(bool enabled, bool beside_slots, double ms_since_prev_end, double budget_ms) {
    return enabled && beside_slots && ms_since_prev_end >= 0.0 &&
           ms_since_prev_end <= kPipedLeadInWindowMs + std::max(0.0, budget_ms);
}

/// Minimum chunk token count for intra-chunk step-boundary decode yields (matches `on_layer_progress`'s floor).
inline constexpr int64_t kStepYieldMinTokens = 256;

/// Preconditions for single-device intra-chunk batch_step() yields between `loop_plan` steps on the same stream.
struct StepYieldSetup {
    bool batch = false;
    bool single_device = false;        ///< no layer split, not piped, not --split-device 0
    bool has_active_slots = false;
    bool same_stream = false;          ///< prefill stream == verifier stream (non-null)
    bool prefill_head_alias = false;   ///< --prefill-head-alias unloads the output head during prefill
    bool peer_device = false;          ///< --peer-device active
    bool has_images = false;           ///< multimodal prompt read
    bool piped_read = false;           ///< STRATA_PIPED_READ_PIECE path
    double decode_share = 0.0;         ///< STRATA_BATCH_DECODE_SHARE
    int64_t chunk_tokens = 0;
};

/// Whether intra-chunk step-boundary yielding is allowed for this chunk.
inline bool step_yield_allowed(const StepYieldSetup& s) {
    return s.batch && s.single_device && s.has_active_slots && s.same_stream && !s.prefill_head_alias &&
           !s.peer_device && !s.has_images && !s.piped_read && s.decode_share > 0.0 &&
           s.chunk_tokens >= kStepYieldMinTokens;
}

/// True strictly between two `loop_plan` steps (never after the final step, never for single-step plans).
inline bool step_yield_boundary(int64_t step_idx, int64_t total_steps) {
    return total_steps > 1 && step_idx >= 0 && (step_idx + 1) < total_steps;
}

/// Per-chunk budget tracker for intra-chunk step-boundary decode yields.
/// Keeps `decode_spent_ms` strictly equal to executed window time (excluding prefill stream sync drains)
/// so the remaining between-chunk budget never double-counts decode time.
struct StepYieldState {
    double prefill_measured_ms = 0.0;
    double decode_spent_ms = 0.0;
    double mean_step_ms = 0.0;
    int64_t synced_steps = 0;
    int64_t yields = 0;

    void reset() { *this = StepYieldState{}; }

    /// Estimated cumulative prefill time (host + GPU) through the end of `step_idx` (0-indexed).
    double est_prefill_ms(int64_t step_idx, double host_elapsed_ms) const {
        const double host_ms = std::max(0.0, host_elapsed_ms);
        if (synced_steps <= 0) return host_ms;
        const int64_t pending_steps = std::max<int64_t>(0, (step_idx + 1) - synced_steps);
        return std::max(prefill_measured_ms + (double) pending_steps * std::max(0.0, mean_step_ms), host_ms);
    }

    /// True if boundary `step_idx` should synchronize the stream and evaluate running one `batch_step()`.
    /// Before the first sync on a qualifying chunk, returns true to measure real GPU step latency.
    bool should_try_yield(double share, int64_t step_idx, int64_t total_steps, int64_t chunk_tokens,
                          double host_elapsed_ms) const {
        if (share <= 0.0 || chunk_tokens < kStepYieldMinTokens) return false;
        if (!step_yield_boundary(step_idx, total_steps)) return false;
        if (synced_steps <= 0) return true;
        return decode_spent_ms < share * est_prefill_ms(step_idx, host_elapsed_ms);
    }

    /// Record exact cumulative prefill time measured right after synchronizing the prefill stream at `step_idx`.
    /// Returns true if one `batch_step()` window should run now.
    bool commit_sync_and_should_run(double share, int64_t step_idx, double exact_prefill_ms) {
        const int64_t done_steps = step_idx + 1;
        prefill_measured_ms = std::max(prefill_measured_ms, std::max(0.0, exact_prefill_ms));
        if (done_steps > 0 && done_steps >= synced_steps) {
            synced_steps = done_steps;
            mean_step_ms = prefill_measured_ms / (double) done_steps;
        }
        return share > 0.0 && decode_spent_ms < share * prefill_measured_ms;
    }

    void record_window(double window_ms) {
        decode_spent_ms += std::max(0.0, window_ms);
        ++yields;
    }

    /// Remaining between-chunk decode budget from total chunk wall time `chunk_total_ms` (which includes
    /// `decode_spent_ms`). Subtracts `decode_spent_ms` first so decode windows are never double-counted.
    double remaining_chunk_budget_ms(double share, double chunk_total_ms) const {
        if (share <= 0.0) return 0.0;
        const double prefill_ms = std::max(0.0, chunk_total_ms - decode_spent_ms);
        return std::max(0.0, share * prefill_ms - decode_spent_ms);
    }
};

}  // namespace strata::program
