// tests/test_nc_check_batch_det_moe.cpp - Regression test + RED negctl for deterministic MoE W2
// combine in --check-batch (unbiased-halo:d0a57c).
//
// Root cause: order-nondeterministic cross-block f32 atomicAdd into d_latent_accum across K=10
// routed experts (plus timing-dependent LRU residency shifts) causes float drift that flips
// near-zero signs (~30k bf16 ULP / ~2e9 f32 ULP) and near-tie greedy/MTP argmax tokens between
// solo and interleaved --check-batch 2 runs (wave6: slot1 EXACT; wave6b: slot1 DIFF@tok8 on
// identical forward code).
//
// Zero CUDA/HIP dependencies; compiles cleanly under g++-15 and clang++-21 with:
//   -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined -pthread
//
// Planted negative control (MUST exit non-zero / RED):
//   -DSTRATA_NEGCTL_NC_DET_MOE_UNORDERED
#include "nc_multislot.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#ifndef NC_SRC_DIR
#define NC_SRC_DIR "third_party/strata-nemochonk/src/nemochonk"
#endif

namespace {

int g_passed = 0;
int g_failed = 0;

void check(bool cond, const char* name) {
    if (cond) {
        ++g_passed;
    } else {
        ++g_failed;
        std::fprintf(stderr, "FAIL [%s]\n", name);
    }
}

using strata::nemochonk::NcBatchStateRunResult;
using strata::nemochonk::NcSlotGdpSnapshot;
using strata::nemochonk::nc_dispatch_moe_ordered;
using strata::nemochonk::nc_effective_promote_thresh;
using strata::nemochonk::nc_verify_batch_state_ulp;

std::string slurp(const std::string& path) {
    std::ifstream ifs(path);
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

void test_dispatch_contract() {
    // count == 0: no launches
    {
        int ones = 0, alls = 0;
        nc_dispatch_moe_ordered(0, true, [&](int) { ++ones; }, [&](int) { ++alls; });
        nc_dispatch_moe_ordered(0, false, [&](int) { ++ones; }, [&](int) { ++alls; });
        check(ones == 0 && alls == 0, "dispatch_zero_noop");
    }

    // deterministic == false: single batched launch
    {
        int ones = 0, alls = 0, got_n = -1;
        nc_dispatch_moe_ordered(10, false,
                                [&](int) { ++ones; },
                                [&](int n) { ++alls; got_n = n; });
        check(ones == 0 && alls == 1 && got_n == 10, "dispatch_prod_single_launch");
    }

    // deterministic == true, count == 1: single launch
    {
        int ones = 0, alls = 0, got_n = -1;
        nc_dispatch_moe_ordered(1, true,
                                [&](int) { ++ones; },
                                [&](int n) { ++alls; got_n = n; });
        check((ones + alls) == 1 && (alls == 0 || got_n == 1), "dispatch_det_count1");
    }

    // deterministic == true, count == 10: strictly sequential 0..9
    {
        std::vector<int> order;
        int alls = 0;
        nc_dispatch_moe_ordered(10, true,
                                [&](int i) { order.push_back(i); },
                                [&](int) { ++alls; });
        const std::vector<int> expected = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
        check(alls == 0 && order == expected, "dispatch_det_sequential_order");
    }

    // promote_thresh frozen to 0 in deterministic mode, untouched in prod
    check(nc_effective_promote_thresh(3, false) == 3, "promote_prod_preserved");
    check(nc_effective_promote_thresh(3, true) == 0, "promote_det_frozen_zero");
    check(nc_effective_promote_thresh(0, true) == 0, "promote_det_zero_stays_zero");
}

void test_atomic_add_cancellation_and_determinism() {
    // 10 routed experts for one token with catastrophic near-zero cancellation:
    // true mathematical sum is ~0, so different summation orders flip sign (~2e9 f32 ULP).
    constexpr int K = 10;
    const std::array<float, K> contrib = {
        1.0e7f,  1.0f,   -1.0e7f,  3.5f,   -3.5f,
        2.0e6f, -2.0e6f,  1.0e-4f, -1.0f,  -1.0e-4f
    };

    const std::vector<int> perm_solo  = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
    const std::vector<int> perm_multi = {2, 0, 1, 5, 6, 8, 3, 4, 7, 9};

    auto run_combine = [&](bool deterministic, const std::vector<int>& sm_sched) -> float {
        float latent_accum = 0.0f;
        nc_dispatch_moe_ordered(
            K, deterministic,
            [&](int i) {
                // Sequential single-task launch enforces canonical index order regardless of SM schedule.
                latent_accum += contrib[static_cast<size_t>(i)];
            },
            [&](int) {
                // Unordered multi-block atomicAdd completes in SM arrival order (sm_sched).
                for (int idx : sm_sched) {
                    latent_accum += contrib[static_cast<size_t>(idx)];
                }
            });
        return latent_accum;
    };

    // Sanity: unordered path actually diverges between solo and multi SM schedules.
    const float unord_solo  = run_combine(false, perm_solo);
    const float unord_multi = run_combine(false, perm_multi);
    uint32_t ub_solo = 0, ub_multi = 0;
    std::memcpy(&ub_solo, &unord_solo, 4);
    std::memcpy(&ub_multi, &unord_multi, 4);
    check(ub_solo != ub_multi, "unordered_atomic_add_reproduces_divergence");

    // Deterministic path MUST produce bit-identical 0-ULP output across schedules.
    const float det_solo  = run_combine(true, perm_solo);
    const float det_multi = run_combine(true, perm_multi);
    uint32_t db_solo = 0, db_multi = 0;
    std::memcpy(&db_solo, &det_solo, 4);
    std::memcpy(&db_multi, &det_multi, 4);
    check(db_solo == db_multi, "det_moe_bit_exact_across_sm_schedules");

    // Feed into nc_verify_batch_state_ulp to confirm 0-ULP PASS (and RED under negctl).
    auto wrap = [](float v) -> NcBatchStateRunResult {
        NcBatchStateRunResult r;
        r.tokens = {42, 43};
        r.state.cur_pos = 2;
        NcSlotGdpSnapshot g;
        g.ssm.resize(4);
        std::memcpy(g.ssm.data(), &v, 4);
        r.state.gdp.push_back(std::move(g));
        return r;
    };
    const auto verdict = nc_verify_batch_state_ulp("slot0", wrap(det_solo), wrap(det_multi));
    check(verdict.ok && verdict.max_abs_ulp_f32 == 0u, "det_moe_verify_ulp_zero");
}

void test_grouped_multi_token_disjoint_distinct_experts() {
    // T=4 tokens, K=3 distinct experts/token grouped by expert ID (mirrors sync_and_dispatch_moe).
    constexpr int T = 4;
    constexpr int E = 5;
    struct Entry { int tok; float val; };
    std::vector<std::vector<Entry>> groups(E);
    // Token 0 selects {0, 2, 4}; Token 1 selects {0, 1, 2}; Token 2 selects {1, 2, 3}; Token 3 selects {0, 3, 4}.
    groups[0] = {{0, 1.0e6f}, {1, 3.0f}, {3, -5.0f}};
    groups[1] = {{1, -1.0e-3f}, {2, 1.0e6f}};
    groups[2] = {{0, -1.0e6f}, {1, 1.0e-3f}, {2, -1.0e6f}};
    groups[3] = {{2, 0.25f}, {3, 5.0f}};
    groups[4] = {{0, 0.125f}, {3, 0.5f}};

    // Verify invariant: within every group, token IDs are strictly distinct (no intra-group atomicAdd race).
    for (int e = 0; e < E; ++e) {
        std::vector<int> toks;
        for (const auto& en : groups[static_cast<size_t>(e)]) toks.push_back(en.tok);
        std::sort(toks.begin(), toks.end());
        check(std::adjacent_find(toks.begin(), toks.end()) == toks.end(), "group_toks_strictly_distinct");
    }

    auto run_grouped = [&](bool deterministic, const std::vector<int>& group_sched) -> std::vector<float> {
        std::vector<float> accum(T, 0.0f);
        nc_dispatch_moe_ordered(
            E, deterministic,
            [&](int gi) {
                for (const auto& en : groups[static_cast<size_t>(gi)]) {
                    accum[static_cast<size_t>(en.tok)] += en.val;
                }
            },
            [&](int) {
                for (int gi : group_sched) {
                    for (const auto& en : groups[static_cast<size_t>(gi)]) {
                        accum[static_cast<size_t>(en.tok)] += en.val;
                    }
                }
            });
        return accum;
    };

    const auto a = run_grouped(true, {0, 1, 2, 3, 4});
    const auto b = run_grouped(true, {4, 2, 3, 1, 0});
    check(std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0,
          "det_grouped_bit_exact_across_group_schedules");
}

void test_source_wiring() {
    const std::string base = NC_SRC_DIR;
    const std::string ms_hpp = slurp(base + "/nc_multislot.hpp");
    const std::string eng_hpp = slurp(base + "/nc_engine.hpp");
    const std::string eng_cu = slurp(base + "/nc_engine.cu");
    const std::string main_cpp = slurp(base + "/nc_main.cpp");

    check(!ms_hpp.empty() && !eng_hpp.empty() && !eng_cu.empty() && !main_cpp.empty(), "src_readable");
    check(ms_hpp.find("getenv(") == std::string::npos, "zero_env_reads_multislot");
    check(ms_hpp.find("__global__") == std::string::npos, "zero_global_kernels_multislot");
    check(ms_hpp.find("STRATA_NEGCTL_NC_DET_MOE_UNORDERED") != std::string::npos, "ms_has_det_moe_negctl");
    check(eng_hpp.find("void set_deterministic_moe(bool on);") != std::string::npos, "eng_hpp_declares_setter");
    check(eng_hpp.find("bool deterministic_moe() const;") != std::string::npos, "eng_hpp_declares_getter");
    check(eng_cu.find("std::atomic<bool> deterministic_moe{false};") != std::string::npos, "eng_cu_has_atomic_flag");
    check(eng_cu.find("nc_effective_promote_thresh(promote_thresh, det_moe)") != std::string::npos, "eng_cu_freezes_promo");
    check(eng_cu.find("void NcEngine::set_deterministic_moe(bool on)") != std::string::npos, "eng_cu_defines_setter");
    check(eng_cu.find("bool NcEngine::deterministic_moe() const") != std::string::npos, "eng_cu_defines_getter");
    check(main_cpp.find("eng.set_deterministic_moe(true)") != std::string::npos, "main_enables_det_moe_in_check_batch");
    check(main_cpp.find("eng.set_deterministic_moe(prev)") != std::string::npos, "main_restores_det_moe_on_exit");

    // Count nc_dispatch_moe_ordered call sites in nc_engine.cu:
    //   peer: kquant_batched, mxfp4_batched, kquant_grouped, planar_grouped, mxfp4_grouped (5)
    //   primary: kquant_batched, kquant_grouped, mxfp4_batched, planar_grouped, mxfp4_grouped (5)
    //   cold_pcie: kquant_grouped, mxfp4_grouped (2)
    // Total = 12 call sites.
    size_t count = 0;
    size_t pos = 0;
    const std::string needle = "nc_dispatch_moe_ordered(";
    while ((pos = eng_cu.find(needle, pos)) != std::string::npos) {
        ++count;
        pos += needle.size();
    }
    check(count == 12u, "eng_cu_all_12_moe_launch_sites_wrapped");
}

}  // namespace

int main() {
    test_dispatch_contract();
    test_atomic_add_cancellation_and_determinism();
    test_grouped_multi_token_disjoint_distinct_experts();
    test_source_wiring();
    std::printf("nc_check_batch_det_moe: %d passed, %d failed\n", g_passed, g_failed);
    return g_failed == 0 ? 0 : 1;
}
