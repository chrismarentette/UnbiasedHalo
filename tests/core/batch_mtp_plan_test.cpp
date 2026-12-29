// UnbiasedHalo card 971142 ([batch-mtp-shared-draft]):
// Pure-host unit test for include/strata/core/batch_mtp_plan.hpp.
// Header-only, zero shadow copies, zero CUDA/HIP runtime dependencies.
//
// Planted negative controls (compile with -DNEG_CTL=1 or -DNEG_CTL=2 to verify RED rc=1):
//   -DNEG_CTL=1: asserts duplicate slot_id is ACCEPTED (must fail RED rc=1).
//   -DNEG_CTL=2: asserts accept_idx >= n_rows is ACCEPTED (must fail RED rc=1).

#include "strata/core/batch_mtp_plan.hpp"

#include <cstdio>
#include <cstdlib>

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
    CHECK(plan.steps[0].slot_mask_valid);
    CHECK(plan.steps[0].any_coupled);
    CHECK(!plan.steps[0].all_coupled);

    CHECK(plan.steps[1].active_count == 1);
    CHECK(plan.steps[1].slot_indices[0] == 1);
    CHECK(plan.steps[1].slot_mask == (1ull << 2));
    CHECK(plan.steps[1].slot_mask_valid);
    CHECK(!plan.steps[1].any_coupled);

    CHECK(plan.steps[2].active_count == 1);
    CHECK(plan.steps[2].slot_indices[0] == 1);
    CHECK(plan.steps[2].slot_mask == (1ull << 2));
    CHECK(plan.steps[2].slot_mask_valid);
    CHECK(!plan.steps[2].any_coupled);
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
    test_context_clamp_and_philox_cell();
    test_negative_invariants();
    if (g_failures != 0) {
        std::fprintf(stderr, "batch_mtp_plan_test: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("batch_mtp_plan_test: PASS\n");
    return 0;
}
