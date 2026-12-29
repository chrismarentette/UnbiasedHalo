// include/strata/core/hip_graph_guard.hpp - ROCm 7.14.1 8192-node hang guardrail,
// contiguous layer-step chunk planner, and PR#12076 4-tier OOM eviction ordering.
//
// Pure host-only header (no CUDA/HIP runtime dependency) so unit tests and negative
// controls compile and run with plain g++/clang++ on CPU-only nodes.
//
// Zero new STRATA_* env switches (include/strata/core/switches.h is at ceiling 852/852).
// Planted compile-time negative controls:
//   -DSTRATA_NEGCTL_GRAPH_NODE_CAP[=N] : lowers effective cap (bare define => 1)
//   -DSTRATA_NEGCTL_NO_CHUNK           : disables multi-chunk splitting (forces 1 chunk)
//   -DSTRATA_NEGCTL_BAD_EVICT          : swaps Tier 1 / Tier 2 eviction priority
//   -DSTRATA_NEGCTL_EVICT_DEFERRED_COMMIT : drops deferred_commit_slot protection (R1 BLOCKER-2)
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace strata::core {

/// Hard fail-closed ceiling per instantiated hipGraphExec_t (50% safety margin below
/// ROCm 7.14.1's 8192-node/packet hang cliff).
inline constexpr size_t kHipGraphMaxNodes = 4096;

/// Target node count per chunk when auto-splitting decode verify graphs.
/// Keeps QFN 48L and Qwen4 loop=1..3 at T=4 in 1 chunk (zero extra launch tax).
inline constexpr size_t kHipGraphChunkTarget = 3072;

/// Maximum contiguous layer-step chunks in a single GraphSeq.
inline constexpr int kHipGraphMaxChunks = 8;

/// Effective runtime node cap, honoring compile-time -DSTRATA_NEGCTL_GRAPH_NODE_CAP.
inline constexpr size_t effective_hip_graph_max_nodes(size_t max_nodes = kHipGraphMaxNodes) {
#if defined(STRATA_NEGCTL_GRAPH_NODE_CAP)
    const size_t negcap = static_cast<size_t>(STRATA_NEGCTL_GRAPH_NODE_CAP);
    return (negcap < max_nodes) ? negcap : max_nodes;
#else
    return max_nodes;
#endif
}

struct GraphChunkRange {
    size_t begin = 0;          ///< Inclusive start sidx in loop_plan
    size_t end = 0;            ///< Exclusive end sidx in loop_plan
    bool with_prologue = false;
    bool with_epilogue = false;
};

struct GraphChunkPlan {
    GraphChunkRange chunks[kHipGraphMaxChunks] = {};
    int n_chunks = 0;
    size_t est_nodes = 0;
    size_t max_nodes = kHipGraphMaxNodes;
    size_t target_nodes = kHipGraphChunkTarget;
    bool valid() const { return n_chunks > 0 && n_chunks <= kHipGraphMaxChunks; }
};

/// Conservative upper-bound node estimator for a decode verify window.
/// Calibrated to design-spec.md §3.2 (gfx1151 arch_defaults.cpp):
///   - QFN 48L T=4: ~1,483 actual -> ~1,568 est (1 chunk)
///   - Qwen4 loop=1..3 T=4: ~1,565 / 2,185 / 2,806 actual -> 1 chunk each
///   - Qwen4 loop=4..8 T=4: >3,072 -> 2..3 chunks
///   - Qwen4 loop=8 T=4 + VERIFY_TRACE: ~10,918 actual -> 4 chunks
///   - QFN 48L T=4 + STRATA_DUMMY_NODES=100: ~6,283 actual -> 3 chunks
inline size_t estimate_window_nodes(size_t n_steps, int T, int G = 1, bool ar_on = true,
                                    bool trace_on = false, bool q4_like = false,
                                    int dummy_nodes_per_layer = 0,
                                    int extra_nodes_per_step = 0) {
    const int t_eff = (T > 0) ? T : 1;
    const int g_eff = (G > 1) ? G : 1;
    const size_t base_per_step = q4_like
        ? static_cast<size_t>(30 + 2 * (t_eff > 1 ? (t_eff - 1) : 0) + (t_eff > 1 ? 2 : 0))
        : 31u;
    const size_t hybrid_extra = ar_on ? 0u : 11u;
    const size_t trace_extra = trace_on ? 33u : 0u;
    const size_t dummy_extra = (dummy_nodes_per_layer > 0)
        ? static_cast<size_t>(dummy_nodes_per_layer) : 0u;
    const size_t user_extra = (extra_nodes_per_step > 0)
        ? static_cast<size_t>(extra_nodes_per_step) : 0u;
    const size_t per_step = (base_per_step + hybrid_extra + trace_extra + dummy_extra + user_extra) *
                            static_cast<size_t>(g_eff);
    const size_t fixed_overhead = static_cast<size_t>(60 + (t_eff > 4 ? 20 : 0));
    return fixed_overhead + n_steps * per_step;
}

/// Partition [0, n_steps) into balanced contiguous [begin, end) chunks so each chunk
/// targets <= target_nodes and stays safely under max_nodes.
///
/// Splits occur strictly between layer steps (never mid-SH_STREAM fork/join).
/// Returns an invalid plan (n_chunks == 0) only if max_nodes == 0.
inline GraphChunkPlan plan_graph_chunks(size_t est_nodes, size_t n_steps,
                                        size_t max_nodes = kHipGraphMaxNodes,
                                        size_t target_nodes = kHipGraphChunkTarget,
                                        int min_chunks = 1) {
    GraphChunkPlan plan;
    plan.est_nodes = est_nodes;
    plan.max_nodes = max_nodes;
    plan.target_nodes = target_nodes;
    if (max_nodes == 0) return plan;

    const size_t eff_target = (target_nodes == 0 || target_nodes > max_nodes)
        ? max_nodes : target_nodes;
    plan.target_nodes = eff_target;

    if (n_steps == 0) {
        plan.n_chunks = 1;
        plan.chunks[0] = {0, 0, true, true};
        return plan;
    }

#if defined(STRATA_NEGCTL_NO_CHUNK)
    (void) min_chunks;
    const int n_chunks = 1;
#else
    const size_t needed = (est_nodes == 0) ? 1u : ((est_nodes + eff_target - 1u) / eff_target);
    const size_t floor_chunks = (min_chunks > 1) ? static_cast<size_t>(min_chunks) : 1u;
    size_t want = (needed > floor_chunks) ? needed : floor_chunks;
    if (want > static_cast<size_t>(kHipGraphMaxChunks)) want = static_cast<size_t>(kHipGraphMaxChunks);
    if (want > n_steps) want = n_steps;
    const int n_chunks = static_cast<int>(want);
#endif

    plan.n_chunks = n_chunks;
    const size_t base = n_steps / static_cast<size_t>(n_chunks);
    const size_t rem = n_steps % static_cast<size_t>(n_chunks);
    size_t cur = 0;
    for (int i = 0; i < n_chunks; ++i) {
        const size_t len = base + (static_cast<size_t>(i) < rem ? 1u : 0u);
        plan.chunks[i].begin = cur;
        plan.chunks[i].end = cur + len;
        plan.chunks[i].with_prologue = (i == 0);
        plan.chunks[i].with_epilogue = (i == n_chunks - 1);
        cur += len;
    }
    return plan;
}

struct GraphNodeValidation {
    bool ok = false;
    size_t captured_nodes = 0;
    size_t effective_cap = kHipGraphMaxNodes;
    std::string error;
};

/// Fail-closed check run unconditionally after cudaStreamEndCapture / hipStreamEndCapture.
/// Never allows an oversized graph to reach hipGraphInstantiate.
inline GraphNodeValidation validate_captured_node_count(size_t nn,
                                                        size_t max_nodes = kHipGraphMaxNodes) {
    GraphNodeValidation res;
    res.captured_nodes = nn;
    res.effective_cap = effective_hip_graph_max_nodes(max_nodes);
    if (res.effective_cap == 0 || nn > res.effective_cap) {
        res.ok = false;
        res.error = "verify: HIP graph node count " + std::to_string(nn) +
                    " exceeds safe cap " + std::to_string(res.effective_cap) +
                    " (ROCm 7.14.1 8192-node hang guard)";
        return res;
    }
    res.ok = true;
    return res;
}

// ============================================================================
// PR#12076 4-Tier OOM Eviction Planner
// ============================================================================

/// Eviction tiers in strict priority order (lowest number evicted first):
///   Tier 1: Optional / split / fallback graphs (exec_dc_, non-active exec_nr_/exec_,
///           non-active multi-chunk graphs)
///   Tier 2: Inactive pass_slot / head_slot solo graphs
///   Tier 3: LRU batch-layout graph pairs (exec_bm_ / commit_bm_) excluding keep key
///   Tier 4: Active (pass_slot, T, head_slot) window graph + commit_exec_[pass_slot]
///           + commit_exec_[deferred_commit_slot] when deferred_commit_n > 0 (protected)
enum class EvictTier : uint8_t {
    OptionalOrSplit = 1,
    InactiveBank = 2,
    BatchLru = 3,
    Protected = 4,
};

/// Classifies a commit_exec_[pass_slot] graph under the 4-tier eviction policy.
/// Both the active pass's commit graph AND any pass holding an unflushed deferred
/// commit (deferred_commit_n > 0 && pass_slot == deferred_commit_slot) are Tier 4
/// (Protected / non-evictable).
inline constexpr EvictTier classify_commit_exec_tier(int pass_slot, int active_pass,
                                                     int deferred_commit_n,
                                                     int deferred_commit_slot,
                                                     bool protect_all_passes = false) {
    if (protect_all_passes || active_pass < 0 || pass_slot == active_pass) return EvictTier::Protected;
#if !defined(STRATA_NEGCTL_EVICT_DEFERRED_COMMIT)
    if (deferred_commit_n > 0 && pass_slot == deferred_commit_slot) return EvictTier::Protected;
#else
    (void) deferred_commit_n;
    (void) deferred_commit_slot;
#endif
    return EvictTier::InactiveBank;
}

struct EvictCandidate {
    EvictTier tier = EvictTier::Protected;
    uint64_t lru_tick = 0;   ///< Smaller = older (evicted first within the same tier)
    uint32_t id = 0;         ///< Caller-defined opaque identifier
};

inline uint8_t evict_tier_rank(EvictTier t) {
#if defined(STRATA_NEGCTL_BAD_EVICT)
    // Planted negative control: illegally evicts Tier 2 before Tier 1.
    if (t == EvictTier::OptionalOrSplit) return 2;
    if (t == EvictTier::InactiveBank) return 1;
#endif
    return static_cast<uint8_t>(t);
}

/// Returns the index of the next candidate to evict, or -1 if none are evictable.
inline int select_next_eviction(const std::vector<EvictCandidate>& candidates) {
    int best = -1;
    uint8_t best_rank = 255;
    uint64_t best_tick = UINT64_MAX;
    for (size_t i = 0; i < candidates.size(); ++i) {
        const EvictCandidate& c = candidates[i];
        if (c.tier == EvictTier::Protected) continue;
        const uint8_t r = evict_tier_rank(c.tier);
        if (best < 0 || r < best_rank || (r == best_rank && c.lru_tick < best_tick)) {
            best = static_cast<int>(i);
            best_rank = r;
            best_tick = c.lru_tick;
        }
    }
    return best;
}

/// Computes the complete eviction order across candidates (never includes Protected).
inline std::vector<int> plan_eviction_order(const std::vector<EvictCandidate>& candidates) {
    std::vector<int> order;
    order.reserve(candidates.size());
    for (size_t i = 0; i < candidates.size(); ++i) {
        if (candidates[i].tier != EvictTier::Protected) order.push_back(static_cast<int>(i));
    }
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        const uint8_t ra = evict_tier_rank(candidates[static_cast<size_t>(a)].tier);
        const uint8_t rb = evict_tier_rank(candidates[static_cast<size_t>(b)].tier);
        if (ra != rb) return ra < rb;
        return candidates[static_cast<size_t>(a)].lru_tick <
               candidates[static_cast<size_t>(b)].lru_tick;
    });
    return order;
}

}  // namespace strata::core
