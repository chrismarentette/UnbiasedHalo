// include/strata/core/draft_fit.hpp - the draft-context fit budget (id:4174de): the llama.cpp #35189 rule
// (841b0c287, "measure the draft contexts before sizing") ported into the expert-cache reserve term.
//
// The reserve at src/program/generate.cpp ("expert cache auto") used to carry the drafter's BIND bytes alone
// (mtp_bind: the draft head + its logits over the draft-vocab subset).  The llama.cpp rule prices the whole
// draft context instead, itemised:
//   (i)   the drafter's KV ring (the window ring, or the fully-resident fallback when no pinned RAM is left),
//   (ii)  the draft-logit staging bind() allocates after the cache is sized,
//   (iii) the per-slot multipliers for --batch 2 --batch-mtp (one slot drafter per batch slot: its own ring,
//         its own bind, its own residual-row buffer),
//   (iv)  the drafter classes beyond MTP (DSpark / DFly2 / DFlash2 price their extras through `extra_bytes`).
//
// What the ring and the bind terms mean for the RESERVE depends on when each is allocated: the drafter's
// weights and its K/V ring are allocated at load(), BEFORE the free-memory figure the cache is sized from, so
// they are already out of that figure (generate.cpp: the load() call precedes the auto-sizing read).  What is
// allocated AFTER the sizing - bind()'s head/logits and the slot residual buffers - must come out of the
// reserve.  DraftFitBudget splits the two: `total_bytes` is the whole itemised draft context (what the startup
// log reports and the residency proof prices), `post_size_bytes` is the part the reserve must carry.
//
// Host-only and dependency-light on purpose (the geometry and the KV shape headers only): the unit test that
// pins this rule builds without a GPU backend.
#pragma once

#include "strata/core/geometry.hpp"

#include <cstdint>
#include <limits>
#include <string>

namespace strata::core {

/// The drafter classes the fit budget knows.  generate.cpp drafts with MTP; the others price their
/// class-specific allocations through DraftFitInputs::extra_bytes (a DFly2 confidence head, a DFlash2
/// tap/pack buffer) so the accounting shape stays one rule for every class.
enum class DrafterClass { Mtp = 0, DSpark, DFly2, DFlash2 };

const char* drafter_class_name(DrafterClass c);

/// The drafter's K/V format, as --kv leaves it (mtp.cpp: K8V4 never applies to the drafter - under k8v4 its
/// K/V is plain INT8; under --kv q4 it is Q4_0; otherwise FP16).
enum class DrafterKvFormat { Fp16 = 0, Int8, Q4 };

struct DraftFitInputs {
    ModelGeometry g;                    ///< the drafter's geometry (the canonical model's, for MTP)
    DrafterClass cls = DrafterClass::Mtp;
    DrafterKvFormat kv = DrafterKvFormat::Fp16;
    int64_t max_t = 0;                  ///< the solo drafter's rows per round (the chain depth: --spec, or kVerifyMaxT pipelined)
    int64_t slot_max_t = 0;             ///< a slot drafter's rows (--batch-mtp: o.spec; ignored when there are no slots)
    int64_t window = 0;                 ///< --mtp-window: the KV ring window in cells (0: fully resident)
    int64_t max_cells = 0;              ///< the session's cell capacity the ring is carved from
    int64_t n_slot_drafters = 0;        ///< the --batch-mtp slot drafters (0: solo only)
    uint64_t bind_bytes_solo = 0;       ///< MtpDrafter::bind_bytes() for the solo drafter (head + logits + vocab)
    uint64_t bind_bytes_slot_each = 0;  ///< MtpDrafter::bind_bytes() for ONE slot drafter
    uint64_t residual_row_bytes_each = 0; ///< a slot's residual-row buffer: spec * hc * n_embd * sizeof(float)
    uint64_t extra_bytes = 0;           ///< (iv) class-specific allocations beyond the generic terms
};

struct DraftFitBudget {
    uint64_t kv_ring_bytes = 0;     ///< (i) the K/V ring of every drafter (solo + slots)
    uint64_t bind_bytes = 0;        ///< (ii) bind() allocations of every drafter: draft head, logits, vocab, sampler
    uint64_t staging_bytes = 0;     ///< (iii)/(iv) the slot residual-row buffers + the class extras
    uint64_t total_bytes = 0;       ///< the itemised sum: the whole draft context
    uint64_t post_size_bytes = 0;   ///< bind + staging: allocated AFTER the cache sizing - the reserve term
    int64_t n_drafters = 0;         ///< 1 + n_slot_drafters
    bool ok = true;                 ///< false: fail closed - `error` names what oversubscribed or was out of range
    std::string error;
};

/// The itemised draft-context budget.  `ceiling_bytes` > 0: fail closed (ok = false, the error naming the
/// invariant and the terms) when the whole draft context would exceed it - the planted-oversubscription
/// control's gate.  Every term is an upper bound of what load()/bind() allocate, never a lower one: the
/// cache sized around it cannot be oversubscribed by a drafter the budget did not see.
DraftFitBudget draft_fit_budget(const DraftFitInputs& in, uint64_t ceiling_bytes = 0);

/// Convert a free-VRAM reading taken AFTER drafter `load()` (which already allocated `kv_ring_bytes`)
/// into the `ceiling_bytes` expected by `draft_fit_budget`, avoiding double-charging the KV ring.
/// Returns 0 when `free_after_load == 0` (headroom query unavailable) so dry-runs do not fail spuriously.
inline uint64_t draft_fit_ceiling_after_load(uint64_t free_after_load, uint64_t kv_ring_bytes) {
    if (free_after_load == 0) return 0;
    const uint64_t max_u64 = std::numeric_limits<uint64_t>::max();
    return (free_after_load > max_u64 - kv_ring_bytes) ? max_u64 : (free_after_load + kv_ring_bytes);
}

/// Total reserve bytes that native-pack `sized_slots` sizing must keep free on device:
/// `vram_reserve_bytes + pipe_first_bytes + post_size_bytes` (saturating on overflow).
inline uint64_t draft_fit_keep_free_bytes(uint64_t vram_reserve_bytes, uint64_t pipe_first_bytes,
                                          uint64_t post_size_bytes) {
    const uint64_t max_u64 = std::numeric_limits<uint64_t>::max();
    const uint64_t sum1 =
        (vram_reserve_bytes > max_u64 - pipe_first_bytes) ? max_u64 : (vram_reserve_bytes + pipe_first_bytes);
    return (sum1 > max_u64 - post_size_bytes) ? max_u64 : (sum1 + post_size_bytes);
}

}  // namespace strata::core
