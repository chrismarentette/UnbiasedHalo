// tests/core/hip_graph_guard_test.cpp - Host-only unit tests for WP 1D:
//   1. kHipGraphMaxNodes (4096) / kHipGraphChunkTarget (3072) chunk planner math
//   2. Contiguous layer-step invariants (QFN, Qwen4 loop=1..8, batch 8, trace, dummy, edge cases)
//   3. PR#12076 4-tier OOM eviction ordering (Tier 1 -> Tier 2 -> Tier 3, Tier 4 protected)
//   4. Planted negative controls:
//        -DSTRATA_NEGCTL_GRAPH_NODE_CAP[=N] : MUST fail closed (non-zero exit + "8192-node hang guard")
//        -DSTRATA_NEGCTL_NO_CHUNK           : MUST fail closed (chunk planner unable to split)
//        -DSTRATA_NEGCTL_BAD_EVICT          : MUST fail eviction order assertion
//        -DSTRATA_NEGCTL_EVICT_DEFERRED_COMMIT : MUST fail deferred_commit_slot protection assertion
#include "strata/core/hip_graph_guard.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

int g_checks = 0;
int g_fails = 0;

void check(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fails;
    }
}

void verify_contiguous(const strata::core::GraphChunkPlan& p, size_t n_steps, const char* label) {
    check(p.valid(), label);
    if (!p.valid()) return;
    check(p.chunks[0].begin == 0, label);
    check(p.chunks[0].with_prologue, label);
    check(p.chunks[p.n_chunks - 1].end == n_steps, label);
    check(p.chunks[p.n_chunks - 1].with_epilogue, label);
    for (int i = 0; i < p.n_chunks; ++i) {
        if (n_steps > 0) {
            check(p.chunks[i].end > p.chunks[i].begin, label);
        }
        if (i > 0) {
            check(p.chunks[i].begin == p.chunks[i - 1].end, label);
            check(!p.chunks[i].with_prologue, label);
        }
        if (i < p.n_chunks - 1) {
            check(!p.chunks[i].with_epilogue, label);
        }
    }
}

void test_chunk_planner() {
    using namespace strata::core;

    check(kHipGraphMaxNodes == 4096, "kHipGraphMaxNodes must be 4096");
    check(kHipGraphChunkTarget == 3072, "kHipGraphChunkTarget must be 3072");
    check(kHipGraphMaxChunks == 8, "kHipGraphMaxChunks must be 8");

    // QFN 48L, T=4: 1 chunk (zero extra launch tax)
    {
        const size_t est = estimate_window_nodes(48, 4, 1, true, false, false, 0);
        check(est <= kHipGraphChunkTarget, "QFN 48L T=4 est <= 3072");
        const auto p = plan_graph_chunks(est, 48);
        verify_contiguous(p, 48, "QFN 48L T=4 contiguous");
        check(p.n_chunks == 1, "QFN 48L T=4 must be 1 chunk");
    }

    // Qwen4-35B 40L loop=1..3, T=4: 1 chunk each
    for (int loop = 1; loop <= 3; ++loop) {
        const size_t steps = static_cast<size_t>(40 + (loop - 1) * 16);
        const size_t est = estimate_window_nodes(steps, 4, 1, true, false, true, 0);
        check(est <= kHipGraphChunkTarget, "Qwen4 loop=1..3 T=4 est <= 3072");
        const auto p = plan_graph_chunks(est, steps);
        verify_contiguous(p, steps, "Qwen4 loop=1..3 T=4 contiguous");
        check(p.n_chunks == 1, "Qwen4 loop=1..3 T=4 must be 1 chunk");
    }

    // Qwen4-35B alesha-v3 loop=4..8, T=4: auto-split into >= 2 chunks
    for (int loop = 4; loop <= 8; ++loop) {
        const size_t steps = static_cast<size_t>(40 + (loop - 1) * 16);
        const size_t est = estimate_window_nodes(steps, 4, 1, true, false, true, 0);
        const auto p = plan_graph_chunks(est, steps);
        verify_contiguous(p, steps, "Qwen4 loop=4..8 T=4 contiguous");
        check(p.n_chunks >= 2, "Qwen4 loop=4..8 T=4 must split into >=2 chunks");
        const size_t est_per_chunk = est / static_cast<size_t>(p.n_chunks);
        check(est_per_chunk <= kHipGraphMaxNodes, "Qwen4 loop=4..8 T=4 chunk est <= 4096");
    }

    // Qwen4 loop=8 T=8 (batch 8): 3 chunks
    {
        const size_t est = estimate_window_nodes(152, 8, 1, true, false, true, 0);
        const auto p = plan_graph_chunks(est, 152);
        verify_contiguous(p, 152, "Qwen4 loop=8 T=8 contiguous");
        check(p.n_chunks >= 3, "Qwen4 loop=8 T=8 must split into >=3 chunks");
    }

    // Qwen4 loop=8 T=4 + VERIFY_TRACE: ~10,918 -> 4 chunks
    {
        const size_t est = estimate_window_nodes(152, 4, 1, true, true, true, 0);
        check(est > 8192, "Qwen4 loop=8 T=4 VERIFY_TRACE est > 8192");
        const auto p = plan_graph_chunks(est, 152);
        verify_contiguous(p, 152, "Qwen4 loop=8 T=4 trace contiguous");
        check(p.n_chunks >= 4, "Qwen4 loop=8 T=4 trace must split into >=4 chunks");
    }

    // --batch 8 q4_lite loop=3 (T=8, 72 steps): > 3072 -> >= 2 chunks
    {
        const size_t est = estimate_window_nodes(72, 8, 1, true, false, true, 0);
        const auto p = plan_graph_chunks(est, 72);
        verify_contiguous(p, 72, "batch 8 q4_lite loop=3 contiguous");
        check(p.n_chunks >= 2, "batch 8 q4_lite loop=3 must split into >=2 chunks");
    }

    // STRATA_DUMMY_NODES=100 on QFN 48L T=4 (NEGCTL-2 runtime case)
    {
        const size_t est = estimate_window_nodes(48, 4, 1, true, false, false, 100);
        check(est > kHipGraphMaxNodes, "QFN dummy=100 est > 4096");
        const auto p = plan_graph_chunks(est, 48);
        verify_contiguous(p, 48, "QFN dummy=100 contiguous");
        check(p.n_chunks >= 2, "QFN dummy=100 must split into >=2 chunks");
    }

    // Edge cases
    {
        const auto p0 = plan_graph_chunks(100, 0);
        verify_contiguous(p0, 0, "n_steps=0");
        check(p0.n_chunks == 1, "n_steps=0 yields 1 empty chunk");

        const auto p1 = plan_graph_chunks(5000, 1);
        verify_contiguous(p1, 1, "n_steps=1 oversized");
        check(p1.n_chunks == 1, "n_steps=1 cannot split below 1");

        const auto pm = plan_graph_chunks(1000, 48, 0, 3072);
        check(!pm.valid(), "max_nodes=0 must return invalid plan");

        const auto pr = plan_graph_chunks(1000, 48, kHipGraphMaxNodes, kHipGraphChunkTarget, 2);
        verify_contiguous(pr, 48, "retry min_chunks=2");
        check(pr.n_chunks == 2, "retry min_chunks=2 produces 2 chunks");
    }
}

void test_node_validation() {
    using namespace strata::core;

    // Normal boundary checks (under -DSTRATA_NEGCTL_GRAPH_NODE_CAP, effective_cap is lowered!)
#if defined(STRATA_NEGCTL_GRAPH_NODE_CAP)
    const auto neg = validate_captured_node_count(1483, kHipGraphMaxNodes);
    if (!neg.ok) {
        std::fprintf(stderr, "NEGCTL FAIL-CLOSED: %s\n", neg.error.c_str());
    }
    check(neg.ok, "NEGCTL_GRAPH_NODE_CAP triggered fail-closed diagnostic");
    check(neg.error.find("8192-node hang guard") != std::string::npos,
          "NEGCTL diagnostic must mention 8192-node hang guard");
#else
    const auto ok_exact = validate_captured_node_count(4096);
    check(ok_exact.ok, "4096 nodes must be allowed");

    const auto fail_4097 = validate_captured_node_count(4097);
    check(!fail_4097.ok, "4097 nodes must fail closed");
    check(fail_4097.error.find("8192-node hang guard") != std::string::npos,
          "4097 error must mention 8192-node hang guard");

    const auto fail_8193 = validate_captured_node_count(8193);
    check(!fail_8193.ok, "8193 nodes must fail closed");
    check(fail_8193.error.find("8192-node hang guard") != std::string::npos,
          "8193 error must mention 8192-node hang guard");

    const auto fail_zero_cap = validate_captured_node_count(0, 0);
    check(!fail_zero_cap.ok, "max_nodes=0 must fail closed");
#endif
}

void test_tiered_eviction() {
    using namespace strata::core;

    const std::vector<EvictCandidate> cands = {
        {EvictTier::Protected,       1, 400},  // active window + commit (must never be evicted)
        {EvictTier::BatchLru,       20, 302},  // newer batch layout
        {EvictTier::InactiveBank,   10, 201},  // older inactive pass/head bank
        {EvictTier::BatchLru,        5, 301},  // older batch layout
        {EvictTier::OptionalOrSplit, 99, 102}, // newer optional exec_dc_
        {EvictTier::InactiveBank,   30, 202},  // newer inactive pass/head bank
        {EvictTier::OptionalOrSplit, 50, 101}, // older optional exec_nr_
        {EvictTier::Protected,       0, 401},  // active commit_exec_
    };

    const auto order = plan_eviction_order(cands);
    check(order.size() == 6, "Protected entries must be excluded from eviction plan");
    const uint32_t expected_ids[6] = {101, 102, 201, 202, 301, 302};
    for (size_t i = 0; i < 6 && i < order.size(); ++i) {
        check(cands[static_cast<size_t>(order[i])].id == expected_ids[i],
              "4-tier eviction order must be Tier1(LRU)->Tier2(LRU)->Tier3(LRU)");
    }

    const int first = select_next_eviction(cands);
    check(first >= 0 && cands[static_cast<size_t>(first)].id == 101,
          "select_next_eviction must pick oldest Tier 1 candidate first");

    const std::vector<EvictCandidate> only_protected = {
        {EvictTier::Protected, 0, 1},
        {EvictTier::Protected, 1, 2},
    };
    check(select_next_eviction(only_protected) == -1,
          "select_next_eviction must return -1 when only Protected entries remain");
    check(plan_eviction_order(only_protected).empty(),
          "plan_eviction_order must be empty when only Protected entries remain");
}

void test_deferred_commit_protection() {
    using namespace strata::core;

    const int active_pass = 2;
    const int deferred_slot = 0;
    const int idle_slot = 1;

    // With deferred_commit_n > 0 on slot 0 != active_pass (2), slot 0 MUST be Tier-4 Protected,
    // while active_pass (2) is Protected and idle slot (1) remains Tier-2 InactiveBank.
    const EvictTier t_def = classify_commit_exec_tier(deferred_slot, active_pass, 3, deferred_slot);
    const EvictTier t_idle = classify_commit_exec_tier(idle_slot, active_pass, 3, deferred_slot);
    const EvictTier t_act = classify_commit_exec_tier(active_pass, active_pass, 3, deferred_slot);
    check(t_def == EvictTier::Protected,
          "deferred_commit_slot must be Tier-4 Protected while deferred_commit_n > 0");
    check(t_idle == EvictTier::InactiveBank,
          "unrelated inactive commit_exec_ slot must remain Tier-2 InactiveBank");
    check(t_act == EvictTier::Protected,
          "active commit_exec_ slot must be Tier-4 Protected");

    // Simulate eviction selection with deferred_slot having the oldest tick (0) so it would
    // definitely be picked first if mistakenly classified as Tier-2.
    const std::vector<EvictCandidate> cands = {
        {t_def,  0, 1000},  // commit_exec_[deferred_slot] (oldest tick, MUST NOT be evicted)
        {t_idle, 1, 1001},  // commit_exec_[idle_slot]
        {t_act,  2, 1002},  // commit_exec_[active_pass]
        {EvictTier::BatchLru, 5, 3000},
    };
    const auto order = plan_eviction_order(cands);
    check(order.size() == 2,
          "only idle commit_exec_ and BatchLru should be evictable when deferred commit is live");
    bool saw_deferred = false;
    for (int idx : order) {
        if (cands[static_cast<size_t>(idx)].id == 1000) saw_deferred = true;
    }
    check(!saw_deferred, "commit_exec_[deferred_commit_slot] must NEVER be evicted while live");
    const int first = select_next_eviction(cands);
    check(first >= 0 && cands[static_cast<size_t>(first)].id == 1001,
          "select_next_eviction must pick idle commit_exec_ slot, never deferred_commit_slot");

    // Once flushed (deferred_commit_n == 0), deferred_slot becomes evictable as Tier-2 again.
    check(classify_commit_exec_tier(deferred_slot, active_pass, 0, deferred_slot) == EvictTier::InactiveBank,
          "flushed commit_exec_ slot must return to Tier-2 InactiveBank");

    // During capture_all() (protect_all_passes == true), ALL commit_exec_ slots are Protected.
    check(classify_commit_exec_tier(idle_slot, active_pass, 0, deferred_slot, true) == EvictTier::Protected,
          "capture_all() must protect all commit_exec_ slots from eviction");
    check(classify_commit_exec_tier(deferred_slot, active_pass, 0, deferred_slot, true) == EvictTier::Protected,
          "capture_all() must protect earlier pass commit_exec_ slots from eviction");

    // active_pass < 0 also keeps commit_exec_ Protected (matches existing contract).
    check(classify_commit_exec_tier(idle_slot, -1, 0, deferred_slot) == EvictTier::Protected,
          "commit_exec_ must stay Protected when active_pass < 0");
}

}  // namespace

int main() {
    test_chunk_planner();
    test_node_validation();
    test_tiered_eviction();
    test_deferred_commit_protection();
    std::printf("hip_graph_guard_test: %d checks, %d failed\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
