// src/core/draft_fit.cpp - the draft-context fit budget (id:4174de, llama.cpp #35189 rule port).
//
// The KV term mirrors qsa_state_bytes (src/core/layer.cpp) for the drafter's call signature - the one
// MtpDrafter::load() makes (src/core/mtp.cpp): with_rope = false (the drafter keeps no rope table), the ring
// rule of load() (`window + 4 * max_t + 64` cells when --mtp-window is under the session's capacity, else
// fully resident), and the drafter never in hybrid K8V4 (mtp.cpp toggles it off: under k8v4 its K/V is plain
// INT8).  Every term is the allocation load()/bind() actually makes, so the budget is an upper bound of the
// draft context - never a lower one.
#include "strata/core/draft_fit.hpp"

#include "strata/core/layout.hpp"   // qsa_shapes
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/qsa.hpp"   // qsa_step_bytes

#include <cstdio>

namespace strata::core {
namespace {

uint64_t align_up16(uint64_t n) { return (n + 15) & ~static_cast<uint64_t>(15); }

/// One drafter's K/V state: the mirror of qsa_state_bytes(g, max_cells, false, ring) for the drafter's call
/// signature (see the file comment).  The pool's format follows --kv as mtp.cpp leaves it for the drafter.
uint64_t drafter_state_bytes(const ModelGeometry& g, int64_t max_cells, int64_t max_t, int64_t window,
                             DrafterKvFormat kv) {
    const strata::kernels::QsaShapes s = qsa_shapes(g);
    // the ring rule of MtpDrafter::load(): the window plus the cells a round writes ahead of its queries
    const int64_t ring = (window > 0 && window < max_cells) ? window + 4 * max_t + 64 : 0;
    const int64_t pages = ring > 0 ? (ring + s.page_size - 1) / s.page_size
                                   : (max_cells + s.page_size - 1) / s.page_size;
    // kv_plan(): a ring keeps 2 pooled rows; the fully-resident fallback pools every block
    const int64_t pooled_rows = ring > 0 ? 2 : max_cells / s.idx_block + 2;
    uint64_t n = 0;
    switch (kv) {
    case DrafterKvFormat::Q4:
        n += (uint64_t) pages * (uint64_t) s.page_size * strata::kernels::kv_q4_bytes_per_cell(s) + 64;
        break;
    case DrafterKvFormat::Int8:
        n += (uint64_t) pages * (uint64_t) s.page_size * strata::kernels::kv_q8_bytes_per_cell(s) + 64;
        break;
    case DrafterKvFormat::Fp16:
        n += (uint64_t) pages * (uint64_t) s.page_size * (uint64_t) s.n_head_kv * (uint64_t) s.head_dim * 2 * 2;
        break;
    }
    n += 4 * 16;                                                        // the pool's alignment slack
    n += (uint64_t) pages * 4;                                          // page_table
    n += (uint64_t) (s.idx_block - 1) * (uint64_t) s.idx_dim * 4;       // the indexer tail (the arena carries it)
    n += (uint64_t) s.idx_dim * 4;                                      // dead
    n += (uint64_t) pooled_rows * (uint64_t) s.idx_dim * 4;             // pooled
    n += 16;                                                            // block_pos
    n += strata::kernels::qsa_step_bytes() + 16;                        // counts and aligned attention status
    n += (uint64_t) s.n_head * 4;                                       // pos_dev
    return align_up16(n) + 256;
}

}  // namespace

const char* drafter_class_name(DrafterClass c) {
    switch (c) {
    case DrafterClass::Mtp: return "MTP";
    case DrafterClass::DSpark: return "DSpark";
    case DrafterClass::DFly2: return "DFly2";
    case DrafterClass::DFlash2: return "DFlash2";
    }
    return "unknown";
}

DraftFitBudget draft_fit_budget(const DraftFitInputs& in, uint64_t ceiling_bytes) {
    DraftFitBudget b;
    if (in.max_t < 1 || in.max_cells < 1 || in.n_slot_drafters < 0 || in.slot_max_t < 0) {
        b.ok = false;
        b.error = "draft-fit inputs out of range: max_t >= 1, max_cells >= 1, n_slot_drafters >= 0, "
                  "slot_max_t >= 0 required";
        return b;
    }
    // (i) the KV ring: the solo drafter's, then one per slot drafter (its own rows, the same window)
    b.kv_ring_bytes = drafter_state_bytes(in.g, in.max_cells, in.max_t, in.window, in.kv);
    if (in.n_slot_drafters > 0) {
        const uint64_t slot_ring = drafter_state_bytes(in.g, in.max_cells, in.slot_max_t, in.window, in.kv);
        b.kv_ring_bytes += (uint64_t) in.n_slot_drafters * slot_ring;
    }
    // (ii) the bind() allocations: the draft head + its logits over the draft-vocab subset + the coupled
    // sampler's bound - MtpDrafter::bind_bytes(), priced by the caller per drafter (it reads the vocab file)
    b.bind_bytes = in.bind_bytes_solo;
    if (in.n_slot_drafters > 0) b.bind_bytes += (uint64_t) in.n_slot_drafters * in.bind_bytes_slot_each;
    // (iii) the per-slot multipliers bind_bytes() does not carry: the slot residual-row buffer, and (iv) the
    // class extras (a DFly2 confidence head, a DFlash2 tap/pack buffer)
    b.staging_bytes = (uint64_t) in.n_slot_drafters * in.residual_row_bytes_each + in.extra_bytes;
    b.n_drafters = 1 + in.n_slot_drafters;
    b.total_bytes = b.kv_ring_bytes + b.bind_bytes + b.staging_bytes;
    // the reserve term: what load() leaves for AFTER the cache sizing.  The ring and the drafter weights are
    // allocated at load(), before the free figure the cache is sized from, so they are already out of it.
    b.post_size_bytes = b.bind_bytes + b.staging_bytes;
    if (ceiling_bytes > 0 && b.total_bytes > ceiling_bytes) {
        char buf[320];
        std::snprintf(buf, sizeof buf,
                      "draft-fit oversubscription: the %s draft context (%llu MiB over %lld drafters: KV ring "
                      "%llu MiB, bind %llu MiB, staging %llu MiB) exceeds the %llu MiB ceiling - raise the "
                      "ceiling or drop a drafter (--batch-mtp off, --mtp-window smaller)",
                      drafter_class_name(in.cls), (unsigned long long) (b.total_bytes >> 20),
                      (long long) b.n_drafters, (unsigned long long) (b.kv_ring_bytes >> 20),
                      (unsigned long long) (b.bind_bytes >> 20), (unsigned long long) (b.staging_bytes >> 20),
                      (unsigned long long) (ceiling_bytes >> 20));
        b.ok = false;
        b.error = buf;
    }
    return b;
}

}  // namespace strata::core
