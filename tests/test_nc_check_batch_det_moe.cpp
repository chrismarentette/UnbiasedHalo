// tests/test_nc_check_batch_det_moe.cpp - Regression test + RED negctls for deterministic MoE W2
// combine in --check-batch (unbiased-halo:d0a57c, R1 + R2).
//
// Root cause: order-nondeterministic cross-block f32 atomicAdd into d_latent_accum across K=10
// routed experts (plus timing-dependent LRU residency shifts, planar grouped split-K > 1, and
// dynamic CpuMxfp4Pool work-stealing) causes float drift that flips near-zero signs (~30k bf16
// ULP / ~2e9 f32 ULP) and near-tie greedy/MTP argmax tokens between solo and interleaved
// --check-batch 2 runs (wave6: slot1 EXACT; wave6b: slot1 DIFF@tok8 on identical forward code).
//
// Zero CUDA/HIP dependencies; compiles cleanly under g++-15 and clang++-21 with:
//   -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined -pthread
//
// Planted negative controls (each MUST exit non-zero / RED):
//   -DSTRATA_NEGCTL_NC_DET_MOE_UNORDERED
//   -DSTRATA_NEGCTL_NC_DET_MOE_PLANAR_SPLIT_K
//   -DSTRATA_NEGCTL_NC_DET_MOE_CPU_UNORDERED
#include "nc_cpu_mxfp4.hpp"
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

using strata::nemochonk::CpuExpertGroup;
using strata::nemochonk::CpuMxfp4Pool;
using strata::nemochonk::ExpertFmt;
using strata::nemochonk::NcBatchStateRunResult;
using strata::nemochonk::NcSlotGdpSnapshot;
using strata::nemochonk::nc_dispatch_moe_ordered;
using strata::nemochonk::nc_effective_promote_thresh;
using strata::nemochonk::nc_planar_grouped_split_k;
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

void test_planar_grouped_split_k_contract() {
    // Prod (force_split_k_1 == false) preserves split_k heuristic verbatim.
    check(nc_planar_grouped_split_k(1, 16, false) == 4, "planar_prod_ng1_nb16_sk4");
    check(nc_planar_grouped_split_k(16, 16, false) == 4, "planar_prod_ng16_nb16_sk4");
    check(nc_planar_grouped_split_k(17, 8, false) == 2, "planar_prod_ng17_nb8_sk2");
    check(nc_planar_grouped_split_k(32, 8, false) == 2, "planar_prod_ng32_nb8_sk2");
    check(nc_planar_grouped_split_k(33, 16, false) == 1, "planar_prod_ng33_nb16_sk1");
    check(nc_planar_grouped_split_k(1, 4, false) == 1, "planar_prod_ng1_nb4_sk1");

    // Deterministic mode (force_split_k_1 == true) MUST force split_k == 1 for ALL shapes,
    // including n_groups == 1 && nb2 >= 16 where prod would launch 4 racing blockIdx.z CTAs.
    check(nc_planar_grouped_split_k(1, 16, true) == 1, "planar_det_ng1_nb16_sk1");
    check(nc_planar_grouped_split_k(16, 16, true) == 1, "planar_det_ng16_nb16_sk1");
    check(nc_planar_grouped_split_k(17, 8, true) == 1, "planar_det_ng17_nb8_sk1");
    check(nc_planar_grouped_split_k(32, 8, true) == 1, "planar_det_ng32_nb8_sk1");
    check(nc_planar_grouped_split_k(33, 16, true) == 1, "planar_det_ng33_nb16_sk1");
    check(nc_planar_grouped_split_k(1, 4, true) == 1, "planar_det_ng1_nb4_sk1");

    // Default arg stays false (zero prod behavior change).
    check(nc_planar_grouped_split_k(1, 16) == 4, "planar_default_arg_false");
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

void test_cpu_mxfp4_pool_deterministic_run_groups() {
    // Construct synthetic MXFP4 experts that trigger catastrophic f32 cancellation in W2:
    //   latent_in[0] = 1.0f (all others 0.0f)
    //   W1 row 0 = +1.0f (all others 0.0f) -> clamped_relu2(1.0) = 1.0f in inter[0]
    //   W2 every row, col 0 = nibble (+1.0 or -1.0) * 2^(scale_exp - 127)
    // Group sequence uses {+2^22, +0.25, +0.25, -2^22} repeated 4x (16 groups total).
    // At 2^22, 1 ULP == 0.5f:
    //   - Canonical sequential order (((+2^22 + 0.25) + 0.25) - 2^22) = 0.0f
    //   - Any dynamic work-stealing split that accumulates {+0.25, +0.25} away from +2^22
    //     gives 0.50f (or 0.25f) instead of 0.0f!
    constexpr int T = 1;
    constexpr int H = 128;   // 4 W2 row-tiles of 32
    constexpr int I = 32;    // 1 W1 block of 32
    constexpr int G = 16;

    const size_t w1_pbytes = static_cast<size_t>(I) * (H / 2);
    const size_t w1_sbytes = static_cast<size_t>(I) * (H / 32);
    const size_t w2_pbytes = static_cast<size_t>(H) * (I / 2);
    const size_t w2_sbytes = static_cast<size_t>(H) * (I / 32);

    // OCP MXFP4 E2M1 nibble encoding: 0x0 = 0.0, 0x2 = +1.0, 0xA = -1.0.
    // UE8M0 scale byte: 127 = 2^0 = 1.0, 125 = 2^-2 = 0.25, 149 = 2^22 = 4194304.0.
    struct ExpertBuf {
        std::vector<uint8_t> w1p, w1s, w2p, w2s;
    };
    const uint8_t pattern_nib[4]   = {0x2u, 0x2u, 0x2u, 0xAu};
    const uint8_t pattern_scale[4] = {149u, 125u, 125u, 149u};

    std::vector<ExpertBuf> bufs(G);
    std::vector<CpuExpertGroup> grps(G);
    for (int g = 0; g < G; ++g) {
        bufs[g].w1p.assign(w1_pbytes, 0u);
        bufs[g].w1s.assign(w1_sbytes, 127u);
        bufs[g].w2p.assign(w2_pbytes, 0u);
        bufs[g].w2s.assign(w2_sbytes, pattern_scale[g & 3]);
        // W1 row 0, col 0 = +1.0f (low nibble of byte 0).
        bufs[g].w1p[0] = 0x2u;
        // W2 every row, col 0 = pattern_nib[g & 3].
        const uint8_t nib = pattern_nib[g & 3];
        for (int r = 0; r < H; ++r) {
            bufs[g].w2p[static_cast<size_t>(r) * (I / 2)] = nib;
        }
        grps[g].fmt = ExpertFmt::MXFP4;
        grps[g].w1_packed = bufs[g].w1p.data();
        grps[g].w1_scale = bufs[g].w1s.data();
        grps[g].w2_packed = bufs[g].w2p.data();
        grps[g].w2_scale = bufs[g].w2s.data();
        grps[g].count = 1;
        grps[g].token_idx[0] = 0;
        grps[g].weight[0] = 1.0f;
    }

    std::vector<float> lat(static_cast<size_t>(T) * H, 0.0f);
    lat[0] = 1.0f;

    // Canonical single-thread reference (strict group order 0..G-1).
    CpuMxfp4Pool pool_ref(1);
    std::vector<float> out_ref(static_cast<size_t>(T) * H, 0.0f);
    pool_ref.run_groups(grps.data(), G, lat.data(), out_ref.data(), T, H, I, 16.0f, true);

    // Multi-thread pools (2 and 4 threads) MUST match canonical 1-thread output bit-for-bit
    // across repeated sync runs, async runs, and immediately after a non-deterministic prod call
    // (verifying stale tls_out_ never leaks into deterministic mode).
    bool sync_all_exact = true;
    bool async_all_exact = true;
    bool post_prod_exact = true;

    for (int nt : {2, 4}) {
        CpuMxfp4Pool pool(nt);
        // Dirty tls_out_ via a prod (deterministic=false) call first.
        std::vector<float> out_prod(static_cast<size_t>(T) * H, 0.0f);
        pool.run_groups(grps.data(), G, lat.data(), out_prod.data(), T, H, I, 16.0f, false);

        std::vector<float> out_post(static_cast<size_t>(T) * H, 0.0f);
        pool.run_groups(grps.data(), G, lat.data(), out_post.data(), T, H, I, 16.0f, true);
        if (std::memcmp(out_post.data(), out_ref.data(), out_ref.size() * sizeof(float)) != 0) {
            post_prod_exact = false;
        }

        for (int iter = 0; iter < 12; ++iter) {
            std::vector<float> out_sync(static_cast<size_t>(T) * H, 0.0f);
            pool.run_groups(grps.data(), G, lat.data(), out_sync.data(), T, H, I, 16.0f, true);
            if (std::memcmp(out_sync.data(), out_ref.data(), out_ref.size() * sizeof(float)) != 0) {
                sync_all_exact = false;
            }

            std::vector<float> out_async(static_cast<size_t>(T) * H, 0.0f);
            pool.start_groups_async(grps.data(), G, lat.data(), out_async.data(), T, H, I, 16.0f, true);
            pool.wait_groups_async();
            if (std::memcmp(out_async.data(), out_ref.data(), out_ref.size() * sizeof(float)) != 0) {
                async_all_exact = false;
            }
        }
    }

    // Verify canonical value actually hit 0.0f (confirming the cancellation test setup).
    check(out_ref[0] == 0.0f, "cpu_pool_cancellation_setup_ref_zero");
    check(post_prod_exact, "cpu_pool_det_ignores_stale_tls_out");
    check(sync_all_exact, "cpu_pool_det_sync_bit_exact_multithread");
    check(async_all_exact, "cpu_pool_det_async_bit_exact_multithread");

    // Verify pre-existing non-zero out_accum is preserved and accumulated in canonical order.
    {
        CpuMxfp4Pool pool4(4);
        std::vector<float> out_bias(static_cast<size_t>(T) * H, 0.25f);
        pool4.run_groups(grps.data(), G, lat.data(), out_bias.data(), T, H, I, 16.0f, true);
        std::vector<float> ref_bias(static_cast<size_t>(T) * H, 0.25f);
        pool_ref.run_groups(grps.data(), G, lat.data(), ref_bias.data(), T, H, I, 16.0f, true);
        check(std::memcmp(out_bias.data(), ref_bias.data(), ref_bias.size() * sizeof(float)) == 0,
              "cpu_pool_det_preserves_nonzero_accum");
    }
}

void test_source_wiring() {
    const std::string base = NC_SRC_DIR;
    const std::string ms_hpp = slurp(base + "/nc_multislot.hpp");
    const std::string eng_hpp = slurp(base + "/nc_engine.hpp");
    const std::string eng_cu = slurp(base + "/nc_engine.cu");
    const std::string kern_cuh = slurp(base + "/nc_kernels.cuh");
    const std::string kern_cu = slurp(base + "/nc_kernels.cu");
    const std::string cpu_hpp = slurp(base + "/nc_cpu_mxfp4.hpp");
    const std::string cpu_cpp = slurp(base + "/nc_cpu_mxfp4.cpp");
    const std::string main_cpp = slurp(base + "/nc_main.cpp");

    check(!ms_hpp.empty() && !eng_hpp.empty() && !eng_cu.empty() &&
              !kern_cuh.empty() && !kern_cu.empty() &&
              !cpu_hpp.empty() && !cpu_cpp.empty() && !main_cpp.empty(),
          "src_readable");
    check(ms_hpp.find("getenv(") == std::string::npos, "zero_env_reads_multislot");
    check(ms_hpp.find("__global__") == std::string::npos, "zero_global_kernels_multislot");
    check(ms_hpp.find("STRATA_NEGCTL_NC_DET_MOE_UNORDERED") != std::string::npos, "ms_has_det_moe_negctl");
    check(ms_hpp.find("STRATA_NEGCTL_NC_DET_MOE_PLANAR_SPLIT_K") != std::string::npos, "ms_has_planar_split_k_negctl");
    check(ms_hpp.find("STRATA_NEGCTL_NC_DET_MOE_CPU_UNORDERED") != std::string::npos, "ms_has_cpu_unordered_negctl");
    check(eng_hpp.find("void set_deterministic_moe(bool on);") != std::string::npos, "eng_hpp_declares_setter");
    check(eng_hpp.find("bool deterministic_moe() const;") != std::string::npos, "eng_hpp_declares_getter");
    check(eng_cu.find("std::atomic<bool> deterministic_moe{false};") != std::string::npos, "eng_cu_has_atomic_flag");
    check(eng_cu.find("nc_effective_promote_thresh(promote_thresh, det_moe)") != std::string::npos, "eng_cu_freezes_promo");
    check(eng_cu.find("void NcEngine::set_deterministic_moe(bool on)") != std::string::npos, "eng_cu_defines_setter");
    check(eng_cu.find("bool NcEngine::deterministic_moe() const") != std::string::npos, "eng_cu_defines_getter");
    check(main_cpp.find("eng.set_deterministic_moe(true)") != std::string::npos, "main_enables_det_moe_in_check_batch");
    check(main_cpp.find("eng.set_deterministic_moe(prev)") != std::string::npos, "main_restores_det_moe_on_exit");

    // R2 BLOCKER-1 wiring: force_split_k_1 parameter + helper call + all 4 eng_cu call sites pass det_moe.
    check(kern_cuh.find("bool force_split_k_1 = false") != std::string::npos, "kern_cuh_declares_force_split_k_1");
    check(kern_cu.find("nc_planar_grouped_split_k(n_groups, nb2, force_split_k_1)") != std::string::npos,
          "kern_cu_uses_planar_split_k_helper");
    {
        size_t planar_det_args = 0;
        size_t pos = 0;
        const std::string needle = "nc_mxfp4_experts_planar_grouped(";
        while ((pos = eng_cu.find(needle, pos)) != std::string::npos) {
            const size_t semi = eng_cu.find(");", pos);
            if (semi != std::string::npos) {
                const std::string call = eng_cu.substr(pos, semi - pos);
                if (call.find("det_moe") != std::string::npos) ++planar_det_args;
            }
            pos += needle.size();
        }
        check(planar_det_args == 4u, "eng_cu_all_4_planar_calls_pass_det_moe");
    }

    // R2 FINDING-2 wiring: CpuMxfp4Pool default params + both eng_cu call sites pass det_moe.
    check(cpu_hpp.find("bool deterministic = false") != std::string::npos, "cpu_hpp_declares_det_param");
    check(cpu_cpp.find("STRATA_NEGCTL_NC_DET_MOE_CPU_UNORDERED") != std::string::npos, "cpu_cpp_has_negctl");
    check(eng_cu.find("cfg.expert_hidden_dim, cfg.clamp_scale, det_moe);") != std::string::npos,
          "eng_cu_cpu_async_passes_det_moe");
    check(eng_cu.find("h_lat_sync, h_cpu, T, L, I, cfg.clamp_scale, det_moe);") != std::string::npos,
          "eng_cu_cpu_sync_passes_det_moe");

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
    test_planar_grouped_split_k_contract();
    test_atomic_add_cancellation_and_determinism();
    test_grouped_multi_token_disjoint_distinct_experts();
    test_cpu_mxfp4_pool_deterministic_run_groups();
    test_source_wiring();
    std::printf("nc_check_batch_det_moe: %d passed, %d failed\n", g_passed, g_failed);
    return g_failed == 0 ? 0 : 1;
}
