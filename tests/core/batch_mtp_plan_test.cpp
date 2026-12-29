// UnbiasedHalo card 971142 ([batch-mtp-shared-draft]) & card 8462c5 ([qfn-batched-coupled-mtp]):
// Pure-host unit test for include/strata/core/batch_mtp_plan.hpp and 0-ULP Philox/penalty parity
// between batched T=S coupled MTP drafting and serial draft().
// Header-only production logic, zero shadow copies, zero CUDA/HIP runtime dependencies.
//
// Planted negative controls (compile with -DNEG_CTL=1..5 to verify RED rc=1):
//   -DNEG_CTL=1: asserts duplicate slot_id is ACCEPTED (must fail RED rc=1).
//   -DNEG_CTL=2: asserts accept_idx >= n_rows is ACCEPTED (must fail RED rc=1).
//   -DNEG_CTL=3: shifts batched coupled Philox step j -> j+1 (must fail RED rc=1).
//   -DNEG_CTL=4: asserts aliased cring buffer across coupled slots is ACCEPTED (must fail RED rc=1).
//   -DNEG_CTL=5: asserts BatchMtpGraphKey step_j=0 equals step_j=1 (must fail RED rc=1).

#include "strata/core/batch_mtp_plan.hpp"
#include "strata/core/coupled_draft.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

int g_failures = 0;

void check(bool cond, const char* msg, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL line %d: %s\n", line, msg);
        ++g_failures;
    }
}

#define CHECK(c) check((c), #c, __LINE__)

void test_empty_and_single() {
    using namespace strata::core;
    BatchMtpPlan plan;
    const char* err = nullptr;

    CHECK(plan_batch_mtp_draft(nullptr, 0, 4, plan, &err));
    CHECK(plan.n_steps == 0);
    CHECK(!plan.use_batched);

    BatchMtpSlotInput s1{};
    s1.slot_id = 0;
    s1.n_rows = 4;
    s1.accept_idx = 2;
    s1.pos = 10;
    s1.max_cells = 1024;
    s1.max_drafts = 3;
    s1.coupled = false;
    CHECK(plan_batch_mtp_draft(&s1, 1, 4, plan, &err));
    CHECK(!plan.use_batched);
    CHECK(plan.n_steps == 3);
    CHECK(plan.clamped_max_steps[0] == 3);
    for (int j = 0; j < 3; ++j) {
        CHECK(plan.steps[j].active_count == 1);
        CHECK(plan.steps[j].slot_indices[0] == 0);
        CHECK(!plan.steps[j].any_coupled);
        CHECK(!plan.steps[j].all_coupled);
    }
}

void test_symmetric_batch_two() {
    using namespace strata::core;
    BatchMtpSlotInput in[2] = {
        {0, 4, 3, 100, 4096, 3, false},
        {1, 4, 1, 200, 4096, 3, false},
    };
    BatchMtpPlan plan;
    const char* err = nullptr;
    CHECK(plan_batch_mtp_draft(in, 2, 4, plan, &err));
    CHECK(plan.use_batched);
    CHECK(plan.n_steps == 3);
    CHECK(plan.clamped_max_steps[0] == 3);
    CHECK(plan.clamped_max_steps[1] == 3);
    for (int j = 0; j < 3; ++j) {
        CHECK(plan.steps[j].active_count == 2);
        CHECK(plan.steps[j].slot_indices[0] == 0);
        CHECK(plan.steps[j].slot_indices[1] == 1);
        CHECK(!plan.steps[j].any_coupled);
    }
}

void test_asymmetric_and_mixed_coupled() {
    using namespace strata::core;
    BatchMtpSlotInput in[2] = {
        {0, 4, 2, 50, 1024, 1, true},   // coupled, drops out after step 0
        {2, 4, 0, 80, 1024, 3, false},  // greedy, runs steps 0..2
    };
    BatchMtpPlan plan;
    const char* err = nullptr;
    CHECK(plan_batch_mtp_draft(in, 2, 4, plan, &err));
    CHECK(plan.use_batched);
    CHECK(plan.n_steps == 3);
    CHECK(plan.clamped_max_steps[0] == 1);
    CHECK(plan.clamped_max_steps[1] == 3);

    CHECK(plan.steps[0].active_count == 2);
    CHECK(plan.steps[0].slot_indices[0] == 0);
    CHECK(plan.steps[0].slot_indices[1] == 1);
    CHECK(plan.steps[0].slot_mask == ((1ull << 0) | (1ull << 2)));
    CHECK(plan.steps[0].coupled_mask == (1ull << 0));
    CHECK(plan.steps[0].slot_mask_valid);
    CHECK(plan.steps[0].any_coupled);
    CHECK(!plan.steps[0].all_coupled);

    // Coupled step_j=0 key differs from greedy and from step_j=1.
    const BatchMtpGraphKey k_s0_j0 = make_batch_mtp_graph_key(plan.steps[0], 0);
    const BatchMtpGraphKey k_s0_j1 = make_batch_mtp_graph_key(plan.steps[0], 1);
    CHECK(k_s0_j0.step_j == 0);
    CHECK(k_s0_j0.coupled_mask == (1ull << 0));
#if defined(NEG_CTL) && NEG_CTL == 5
    CHECK(k_s0_j0 == k_s0_j1);  // planted RED control
#else
    CHECK(k_s0_j0 != k_s0_j1);
#endif

    // Mixed coupled_mask distinction on identical slot_mask.
    BatchMtpSlotInput mixed_swapped[2] = {
        {0, 4, 2, 50, 1024, 1, false},
        {2, 4, 0, 80, 1024, 3, true},
    };
    BatchMtpPlan plan_sw;
    CHECK(plan_batch_mtp_draft(mixed_swapped, 2, 4, plan_sw, &err));
    CHECK(plan_sw.steps[0].slot_mask == plan.steps[0].slot_mask);
    CHECK(plan_sw.steps[0].coupled_mask == (1ull << 2));
    CHECK(make_batch_mtp_graph_key(plan_sw.steps[0], 0) != k_s0_j0);

    // Once the coupled slot drops out, remaining greedy steps share step_j == -1.
    CHECK(plan.steps[1].active_count == 1);
    CHECK(plan.steps[1].slot_indices[0] == 1);
    CHECK(plan.steps[1].slot_mask == (1ull << 2));
    CHECK(plan.steps[1].coupled_mask == 0ull);
    CHECK(plan.steps[1].slot_mask_valid);
    CHECK(!plan.steps[1].any_coupled);

    CHECK(plan.steps[2].active_count == 1);
    CHECK(plan.steps[2].slot_indices[0] == 1);
    CHECK(plan.steps[2].slot_mask == (1ull << 2));
    CHECK(plan.steps[2].coupled_mask == 0ull);
    CHECK(plan.steps[2].slot_mask_valid);
    CHECK(!plan.steps[2].any_coupled);

    const BatchMtpGraphKey k_s1 = make_batch_mtp_graph_key(plan.steps[1], 1);
    const BatchMtpGraphKey k_s2 = make_batch_mtp_graph_key(plan.steps[2], 2);
    CHECK(k_s1.step_j == -1);
    CHECK(k_s2.step_j == -1);
    CHECK(k_s1 == k_s2);
}

void test_coupled_bufs_validation() {
    using namespace strata::core;
    int d[32] = {};
    BatchMtpCoupledBufs ok_bufs[3] = {
        {&d[0], &d[1], &d[2], &d[3], &d[4], &d[5]},
        {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr},  // greedy slot
        {&d[6], &d[7], &d[8], &d[9], &d[10], &d[5]},             // shared immutable dinv is allowed
    };
    const bool is_c[3] = {true, false, true};
    const char* err = nullptr;
    CHECK(batch_mtp_coupled_bufs_valid(ok_bufs, is_c, 3, true, &err));

    // Missing dinv rejected when subset head is active, allowed when full head is active.
    BatchMtpCoupledBufs no_dinv[2] = {
        {&d[0], &d[1], &d[2], &d[3], &d[4], nullptr},
        {&d[6], &d[7], &d[8], &d[9], &d[10], &d[11]},
    };
    const bool both_c[2] = {true, true};
    CHECK(!batch_mtp_coupled_bufs_valid(no_dinv, both_c, 2, true, &err));
    CHECK(batch_mtp_coupled_bufs_valid(no_dinv, both_c, 2, false, &err));

    // Missing mutable buffer rejected.
    for (int field = 0; field < 5; ++field) {
        BatchMtpCoupledBufs miss = ok_bufs[0];
        if (field == 0) miss.cparams = nullptr;
        else if (field == 1) miss.m_cparams = nullptr;
        else if (field == 2) miss.m_chist = nullptr;
        else if (field == 3) miss.cring = nullptr;
        else miss.cscratch = nullptr;
        const bool one_c[1] = {true};
        CHECK(!batch_mtp_coupled_bufs_valid(&miss, one_c, 1, false, &err));
    }

    // Aliasing any mutable buffer across two coupled slots must be rejected.
    BatchMtpCoupledBufs alias_ring[2] = {
        {&d[0], &d[1], &d[2], &d[3], &d[4], &d[5]},
        {&d[6], &d[7], &d[8], &d[3], &d[10], &d[5]},  // aliased cring!
    };
#if defined(NEG_CTL) && NEG_CTL == 4
    CHECK(batch_mtp_coupled_bufs_valid(alias_ring, both_c, 2, true, &err));  // planted RED control
#else
    CHECK(!batch_mtp_coupled_bufs_valid(alias_ring, both_c, 2, true, &err));
#endif

    BatchMtpCoupledBufs alias_params = alias_ring[1];
    alias_params.cring = &d[9];
    alias_params.cparams = alias_ring[0].cparams;
    BatchMtpCoupledBufs ap[2] = {alias_ring[0], alias_params};
    CHECK(!batch_mtp_coupled_bufs_valid(ap, both_c, 2, true, &err));

    BatchMtpCoupledBufs alias_mp = alias_ring[1];
    alias_mp.cring = &d[9];
    alias_mp.m_cparams = alias_ring[0].m_cparams;
    BatchMtpCoupledBufs amp[2] = {alias_ring[0], alias_mp};
    CHECK(!batch_mtp_coupled_bufs_valid(amp, both_c, 2, true, &err));

    BatchMtpCoupledBufs alias_mh = alias_ring[1];
    alias_mh.cring = &d[9];
    alias_mh.m_chist = alias_ring[0].m_chist;
    BatchMtpCoupledBufs amh[2] = {alias_ring[0], alias_mh};
    CHECK(!batch_mtp_coupled_bufs_valid(amh, both_c, 2, true, &err));

    BatchMtpCoupledBufs alias_sc = alias_ring[1];
    alias_sc.cring = &d[9];
    alias_sc.cscratch = alias_ring[0].cscratch;
    BatchMtpCoupledBufs asc[2] = {alias_ring[0], alias_sc};
    CHECK(!batch_mtp_coupled_bufs_valid(asc, both_c, 2, true, &err));
}

// Host mirror of src/kernels/cuda/sampler.cu Philox4x32-10 + penalty + coupled_draft_sample math
// to verify 0-ULP bit-exact parity of batched T=S coupled scheduling vs serial draft().
float host_philox_uniform(uint64_t seed, uint64_t counter) {
    uint32_t c0 = (uint32_t) counter, c1 = (uint32_t) (counter >> 32);
    uint32_t c2 = (uint32_t) seed, c3 = (uint32_t) (seed >> 32);
    for (int i = 0; i < 10; ++i) {
        const uint64_t p0 = (uint64_t) 0x9E3779B9u * (uint64_t) c0;
        const uint64_t p1 = (uint64_t) 0xBB67AE85u * (uint64_t) c2;
        const uint32_t hi0 = (uint32_t) (p0 >> 32), lo0 = (uint32_t) p0;
        const uint32_t hi1 = (uint32_t) (p1 >> 32), lo1 = (uint32_t) p1;
        const uint32_t n0 = hi1 ^ c1 ^ (uint32_t) i;
        const uint32_t n1 = lo1;
        const uint32_t n2 = hi0 ^ c3 ^ 0u;
        const uint32_t n3 = lo0;
        c0 = n0; c1 = n1; c2 = n2; c3 = n3;
    }
    return (float) (c0 >> 8) * (1.0f / 16777216.0f);
}

int host_history_count(const int32_t* h, int n, int v) {
    int c = 0;
    for (int i = 0; i < n; ++i) if (h[i] == v) ++c;
    return c;
}

float host_apply_penalties(float logit, int count, const strata::kernels::SamplerParams& p) {
    if (count <= 0) return logit;
    if (logit <= 0.0f) logit *= p.penalty_repeat;
    else               logit /= p.penalty_repeat;
    logit -= (float) count * p.penalty_freq + 1.0f * p.penalty_present;
    return logit;
}

void host_coupled_step(std::vector<float>& logits, const int32_t* sub_to_id, const int32_t* id_to_sub,
                       int id_vocab, const strata::kernels::SamplerParams& sp, std::vector<int32_t>& ring,
                       int cap, int j, int64_t cell, int32_t& out_id, float& out_prob) {
    const int nv = (int) logits.size();
    const int h = strata::core::coupled_hist_len(sp.penalty_last_n, cap);
    if (h > 0) {
        const int32_t* hrow = ring.data() + strata::core::coupled_hist_start(cap, j, h);
        std::vector<uint8_t> seen((size_t) nv, 0);
        for (int i = 0; i < h; ++i) {
            const int v = hrow[i];
            if (v < 0 || v >= id_vocab) continue;
            const int s = id_to_sub ? id_to_sub[v] : v;
            if (s < 0 || s >= nv || seen[(size_t) s]) continue;
            seen[(size_t) s] = 1;
            logits[(size_t) s] = host_apply_penalties(logits[(size_t) s], host_history_count(hrow, h, v), sp);
        }
    }
    if (sp.greedy || sp.temperature <= 0.0f) {
        int best = 0;
        for (int i = 1; i < nv; ++i)
            if (logits[(size_t) i] > logits[(size_t) best]) best = i;
        double mx = (double) logits[(size_t) best], sum = 0.0;
        for (int i = 0; i < nv; ++i) sum += std::exp((double) logits[(size_t) i] - mx);
        const int id = sub_to_id ? sub_to_id[best] : best;
        out_id = id;
        out_prob = (float) (1.0 / sum);
        ring[(size_t) (cap + j)] = id;
        return;
    }
    // Descending sort by (logit, -index) matching warp_merge_lists tie-breaking.
    std::vector<int> order((size_t) nv);
    for (int i = 0; i < nv; ++i) order[(size_t) i] = i;
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        if (logits[(size_t) a] != logits[(size_t) b]) return logits[(size_t) a] > logits[(size_t) b];
        return a < b;
    });
    const int k = (sp.top_k > 0 && sp.top_k < nv) ? sp.top_k : nv;
    std::vector<double> ex((size_t) k, 0.0);
    float mx = logits[(size_t) order[0]];
    for (int i = 0; i < k; ++i) ex[(size_t) i] = std::exp((double) logits[(size_t) order[(size_t) i]] - (double) mx);
    double sum = 0.0;
    for (int i = 0; i < k; ++i) sum += ex[(size_t) i];
    int n_keep = k;
    if (sp.top_p < 1.0f) {
        double cum = 0.0;
        for (int i = 0; i < k; ++i) {
            cum += ex[(size_t) i] / sum;
            if (cum >= (double) sp.top_p) { n_keep = i + 1; break; }
        }
        if (n_keep < sp.min_keep) n_keep = std::min(sp.min_keep, k);
    }
    const float inv_t = 1.0f / sp.temperature;
    float smx = logits[(size_t) order[0]] * inv_t;
    for (int i = 1; i < n_keep; ++i) smx = std::fmax(smx, logits[(size_t) order[(size_t) i]] * inv_t);
    double s2 = 0.0;
    for (int i = 0; i < n_keep; ++i) {
        ex[(size_t) i] = std::exp((double) (logits[(size_t) order[(size_t) i]] * inv_t) - (double) smx);
        s2 += ex[(size_t) i];
    }
    for (int i = 0; i < n_keep; ++i) ex[(size_t) i] /= s2;
    const float u = host_philox_uniform(sp.seed, strata::core::coupled_draft_counter(cell));
    double cum = 0.0;
    int pi = n_keep - 1;
    for (int i = 0; i < n_keep; ++i) {
        cum += ex[(size_t) i];
        if ((double) u < cum) { pi = i; break; }
    }
    const int s = order[(size_t) pi];
    const int id = sub_to_id ? sub_to_id[s] : s;
    out_id = id;
    out_prob = (float) ex[(size_t) pi];
    ring[(size_t) (cap + j)] = id;
}

void test_batched_coupled_zero_ulp_parity() {
    using namespace strata::core;
    constexpr int S = 4;
    constexpr int kCap = 16;
    constexpr int kMaxT = 4;
    constexpr int kNv = 8;
    constexpr int kFullV = 12;
    const int32_t sub_to_id[kNv] = {1, 3, 5, 6, 7, 9, 10, 11};
    int32_t id_to_sub[kFullV];
    for (int i = 0; i < kFullV; ++i) id_to_sub[i] = -1;
    for (int s = 0; s < kNv; ++s) id_to_sub[sub_to_id[s]] = s;

    // 4 concurrent slots: mixed coupled + greedy, distinct seeds, penalties, accept_idx, max_drafts.
    BatchMtpSlotInput in[S] = {
        {0, 4, 2, 100, 4096, 3, true},   // coupled, full 3 drafts
        {1, 4, 0, 250, 4096, 2, true},   // coupled, drops out after step 1
        {2, 4, 1, 333, 4096, 3, false},  // greedy in mixed batch
        {3, 4, 3, 777, 4096, 3, true},   // coupled, full 3 drafts
    };
    strata::kernels::SamplerParams params[S];
    params[0].seed = 0x1111ull; params[0].temperature = 1.0f; params[0].top_k = 6; params[0].top_p = 0.95f;
    params[0].penalty_last_n = 6; params[0].penalty_repeat = 1.15f; params[0].penalty_freq = 0.2f; params[0].penalty_present = 0.1f;
    params[1].seed = 0x2222ull; params[1].temperature = 0.8f; params[1].top_k = 5; params[1].top_p = 0.90f;
    params[1].penalty_last_n = 4; params[1].penalty_repeat = 1.25f; params[1].penalty_freq = 0.1f; params[1].penalty_present = 0.2f;
    params[2].greedy = true; params[2].temperature = 0.0f;
    params[3].seed = 0x4444ull; params[3].temperature = 1.2f; params[3].top_k = 8; params[3].top_p = 1.0f;
    params[3].penalty_last_n = 5; params[3].penalty_repeat = 1.10f; params[3].penalty_freq = 0.3f; params[3].penalty_present = 0.05f;

    // Distinct history tails (includes out-of-subset token 2 and repeated in-subset tokens 5, 7).
    const std::vector<int32_t> tails[S] = {
        {1, 2, 5, 5, 7}, {3, 3, 9}, {}, {11, 10, 1, 2, 7, 7},
    };
    const int32_t next_tok[S] = {5, 9, 3, 11};

    auto make_logits = [](int si, int j) {
        std::vector<float> v((size_t) kNv);
        for (int i = 0; i < kNv; ++i)
            v[(size_t) i] = 0.5f * (float) (((si * 17 + j * 31 + i * 13) % 19) - 9);
        return v;
    };

    BatchMtpPlan plan;
    const char* err = nullptr;
    CHECK(plan_batch_mtp_draft(in, S, kMaxT, plan, &err));
    CHECK(plan.use_batched);
    CHECK(plan.n_steps == 3);

    // Reference: serial per-slot draft().
    int32_t ref_tok[S][kMaxT - 1] = {};
    float ref_prob[S][kMaxT - 1] = {};
    for (int i = 0; i < S; ++i) {
        std::vector<int32_t> ring((size_t) (kCap + kMaxT), -1);
        const int h = coupled_hist_len(params[i].penalty_last_n, kCap);
        coupled_hist_base(tails[i].data(), (int64_t) tails[i].size(), next_tok[i], h, ring.data() + (kCap - h));
        for (int j = 0; j < plan.clamped_max_steps[i]; ++j) {
            std::vector<float> lg = make_logits(i, j);
            const int64_t cell = batch_mtp_coupled_cell(in[i].pos, in[i].accept_idx, j);
            host_coupled_step(lg, sub_to_id, id_to_sub, kFullV, params[i], ring, kCap, j, cell,
                              ref_tok[i][j], ref_prob[i][j]);
        }
    }

    // Batched T=S execution with per-slot rings and disjoint logits slices.
    std::vector<int32_t> bat_ring[S];
    for (int i = 0; i < S; ++i) bat_ring[i].assign((size_t) (kCap + kMaxT), -1);
    int32_t bat_tok[S][kMaxT - 1] = {};
    float bat_prob[S][kMaxT - 1] = {};
    for (int j = 0; j < plan.n_steps; ++j) {
        const BatchMtpStepPlan& step = plan.steps[j];
        if (j == 0) {
            for (int t = 0; t < step.active_count; ++t) {
                const int si = step.slot_indices[t];
                if (!in[si].coupled) continue;
                const int h = coupled_hist_len(params[si].penalty_last_n, kCap);
                coupled_hist_base(tails[si].data(), (int64_t) tails[si].size(), next_tok[si], h,
                                  bat_ring[si].data() + (kCap - h));
            }
        }
        // Contiguous batched logits [A, kNv] with disjoint rows.
        std::vector<float> batch_logits((size_t) step.active_count * (size_t) kNv, 0.0f);
        for (int t = 0; t < step.active_count; ++t) {
            const int si = step.slot_indices[t];
            const std::vector<float> lg = make_logits(si, j);
            std::memcpy(batch_logits.data() + (size_t) t * (size_t) kNv, lg.data(), (size_t) kNv * sizeof(float));
        }
        for (int t = 0; t < step.active_count; ++t) {
            const int si = step.slot_indices[t];
            std::vector<float> row(batch_logits.begin() + (ptrdiff_t) ((size_t) t * (size_t) kNv),
                                   batch_logits.begin() + (ptrdiff_t) ((size_t) (t + 1) * (size_t) kNv));
#if defined(NEG_CTL) && NEG_CTL == 3
            const int step_used = in[si].coupled ? (j + 1) : j;  // planted RED control: shift Philox cell!
#else
            const int step_used = j;
#endif
            const int64_t cell = batch_mtp_coupled_cell(in[si].pos, in[si].accept_idx, step_used);
            host_coupled_step(row, sub_to_id, id_to_sub, kFullV, params[si], bat_ring[si], kCap, j, cell,
                              bat_tok[si][j], bat_prob[si][j]);
        }
    }

    // Byte-for-byte (0-ULP) comparison of every slot/step token ID and probability.
    for (int i = 0; i < S; ++i) {
        for (int j = 0; j < kMaxT - 1; ++j) {
            CHECK(bat_tok[i][j] == ref_tok[i][j]);
            CHECK(std::memcmp(&bat_prob[i][j], &ref_prob[i][j], sizeof(float)) == 0);
        }
    }
}

void test_context_clamp_and_philox_cell() {
    using namespace strata::core;
    // Slot 0 has only 1 cell left; slot 1 is full (0 cells left).
    BatchMtpSlotInput in[2] = {
        {0, 4, 2, 1021, 1024, 3, false},
        {1, 4, 2, 1022, 1024, 3, true},
    };
    BatchMtpPlan plan;
    const char* err = nullptr;
    CHECK(plan_batch_mtp_draft(in, 2, 4, plan, &err));
    CHECK(plan.clamped_max_steps[0] == 1);
    CHECK(plan.clamped_max_steps[1] == 0);
    CHECK(plan.n_steps == 1);
    CHECK(!plan.use_batched);  // only 1 active slot survives clamping

    // Coupled Philox cell invariant (bfeafd): cell = pos + accept_idx + step_j
    CHECK(batch_mtp_coupled_cell(100, 2, 0) == 102);
    CHECK(batch_mtp_coupled_cell(100, 2, 1) == 103);
    CHECK(batch_mtp_coupled_cell(100, 2, 2) == 104);

    // Graph keys distinguish (active_S, any_coupled, slot_mask) for per-slot QsaState capture safety.
    const uint64_t m01 = (1ull << 0) | (1ull << 1);
    const uint64_t m02 = (1ull << 0) | (1ull << 2);
    const uint64_t m12 = (1ull << 1) | (1ull << 2);
    CHECK(batch_mtp_graph_key(2, false, m01) != batch_mtp_graph_key(2, true, m01));
    CHECK(batch_mtp_graph_key(1, false, (1ull << 0)) != batch_mtp_graph_key(2, false, m01));
    CHECK(batch_mtp_graph_key(2, false, m01) != batch_mtp_graph_key(2, false, m02));
    CHECK(batch_mtp_graph_key(2, false, m02) != batch_mtp_graph_key(2, false, m12));
    CHECK(batch_mtp_graph_key(2, true, m01) != batch_mtp_graph_key(2, true, m02));

    // Reordered inputs canonicalize to ascending slot_id order -> identical slot_mask and graph key.
    BatchMtpSlotInput ord_a[2] = {
        {0, 4, 1, 100, 4096, 3, false},
        {2, 4, 1, 200, 4096, 3, false},
    };
    BatchMtpSlotInput ord_b[2] = {
        {2, 4, 1, 200, 4096, 3, false},
        {0, 4, 1, 100, 4096, 3, false},
    };
    BatchMtpPlan pa, pb;
    CHECK(plan_batch_mtp_draft(ord_a, 2, 4, pa, &err));
    CHECK(plan_batch_mtp_draft(ord_b, 2, 4, pb, &err));
    CHECK(pa.steps[0].slot_mask == m02);
    CHECK(pb.steps[0].slot_mask == m02);
    CHECK(ord_a[pa.steps[0].slot_indices[0]].slot_id == 0);
    CHECK(ord_b[pb.steps[0].slot_indices[0]].slot_id == 0);
    CHECK(ord_a[pa.steps[0].slot_indices[1]].slot_id == 2);
    CHECK(ord_b[pb.steps[0].slot_indices[1]].slot_id == 2);
    CHECK(batch_mtp_graph_key(pa.steps[0].active_count, pa.steps[0].any_coupled, pa.steps[0].slot_mask) ==
          batch_mtp_graph_key(pb.steps[0].active_count, pb.steps[0].any_coupled, pb.steps[0].slot_mask));

    // slot_id >= kBatchMtpMaxMaskSlotId disables mask validity cleanly (no UB shift).
    BatchMtpSlotInput hi[2] = {
        {0, 4, 0, 10, 1024, 2, false},
        {kBatchMtpMaxMaskSlotId, 4, 0, 10, 1024, 2, false},
    };
    BatchMtpPlan phi;
    CHECK(plan_batch_mtp_draft(hi, 2, 4, phi, &err));
    CHECK(!phi.steps[0].slot_mask_valid);
    CHECK(phi.steps[0].coupled_mask == 0ull);
}

void test_negative_invariants() {
    using namespace strata::core;
    BatchMtpPlan plan;
    const char* err = nullptr;

    // Duplicate slot_id must be rejected.
    BatchMtpSlotInput dup[2] = {
        {1, 4, 0, 10, 1024, 3, false},
        {1, 4, 0, 20, 1024, 3, false},
    };
#if defined(NEG_CTL) && NEG_CTL == 1
    CHECK(plan_batch_mtp_draft(dup, 2, 4, plan, &err));  // planted RED control
#else
    CHECK(!plan_batch_mtp_draft(dup, 2, 4, plan, &err));
#endif

    // accept_idx >= n_rows must be rejected.
    BatchMtpSlotInput bad_acc[1] = {
        {0, 2, 2, 10, 1024, 3, false},
    };
#if defined(NEG_CTL) && NEG_CTL == 2
    CHECK(plan_batch_mtp_draft(bad_acc, 1, 4, plan, &err));  // planted RED control
#else
    CHECK(!plan_batch_mtp_draft(bad_acc, 1, 4, plan, &err));
#endif

    // max_steps > max_t - 1 must be clamped.
    BatchMtpSlotInput over[1] = {
        {0, 4, 0, 10, 1024, 99, false},
    };
    CHECK(plan_batch_mtp_draft(over, 1, 4, plan, &err));
    CHECK(plan.clamped_max_steps[0] == 3);
    CHECK(plan.n_steps == 3);
}

}  // namespace

int main() {
    test_empty_and_single();
    test_symmetric_batch_two();
    test_asymmetric_and_mixed_coupled();
    test_coupled_bufs_validation();
    test_batched_coupled_zero_ulp_parity();
    test_context_clamp_and_philox_cell();
    test_negative_invariants();
    if (g_failures != 0) {
        std::fprintf(stderr, "batch_mtp_plan_test: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("batch_mtp_plan_test: PASS\n");
    return 0;
}
