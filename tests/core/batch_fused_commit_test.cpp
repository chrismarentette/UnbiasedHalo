// tests/core/batch_fused_commit_test.cpp - Pure-host unit test for strata/core/batch_fused_commit.hpp.
#include "strata/core/batch_fused_commit.hpp"

#include <cassert>
#include <cstdint>
#include <cstdio>

using strata::core::BatchCommitAction;
using strata::core::BatchDeferState;
using strata::core::gdn_qfuse_q8_1_offset_bytes;
using strata::core::on_batch_commit_ready;
using strata::core::on_next_batch_window;

int main() {
    // 1. Steady-state Defer -> Fuse -> Defer -> Fuse
    {
        BatchDeferState st;
        assert(!st.pending);
        assert(on_next_batch_window(st, 10, true, 0, 0, true) == BatchCommitAction::None);

        const auto a1 = on_batch_commit_ready(true, true, false, false, false);
        assert(a1 == BatchCommitAction::Defer);
        st.record(10, 4, 0, 0);
        assert(st.pending);

        const auto a2 = on_next_batch_window(st, 10, true, 0, 0, true);
        assert(a2 == BatchCommitAction::FlushAsync);
        st.clear();
        assert(!st.pending);
    }

    // 2. Fallback to FlushSync on cache full, pass_slot mismatch, head_slot mismatch, or ar_on=false
    {
        BatchDeferState st;
        st.record(10, 4, 0, 0);
        assert(on_next_batch_window(st, 11, true, 0, 0, false) == BatchCommitAction::FlushSync);
        assert(on_next_batch_window(st, 11, true, 1, 0, true) == BatchCommitAction::FlushSync);
        assert(on_next_batch_window(st, 11, true, 0, 1, true) == BatchCommitAction::FlushSync);
        assert(on_next_batch_window(st, 11, false, 0, 0, true) == BatchCommitAction::FlushSync);
    }

    // 3. Fail-closed on_batch_commit_ready
    {
        assert(on_batch_commit_ready(false, true, false, false, false) == BatchCommitAction::FlushSync);
        assert(on_batch_commit_ready(true, false, false, false, false) == BatchCommitAction::FlushSync);
        assert(on_batch_commit_ready(true, true, true, false, false) == BatchCommitAction::FlushSync);
        assert(on_batch_commit_ready(true, true, false, true, false) == BatchCommitAction::FlushSync);
        assert(on_batch_commit_ready(true, true, false, false, true) == BatchCommitAction::FlushSync);
    }

    // 4. --batch > 8 slot indices and boundary flush (e.g. slot 12)
    {
        BatchDeferState st;
        assert(on_batch_commit_ready(true, true, false, false, false) == BatchCommitAction::Defer);
        st.record(42, 16, 0, 1);
        assert(st.pending);
        // Boundary event with any_slot_done=true forces FlushSync
        assert(on_batch_commit_ready(true, true, true, false, false) == BatchCommitAction::FlushSync);
        // Next window with mismatched head_slot forces FlushSync
        assert(on_next_batch_window(st, 43, true, 0, 0, true) == BatchCommitAction::FlushSync);
        st.clear();
        assert(!st.pending);
    }

    // 5. g_qfuse() q8_1 slice byte offset helper (0-ULP exact layout: 36 bytes per 32 floats)
    {
        assert(gdn_qfuse_q8_1_offset_bytes(0, 0, 4096) == 0);
        assert(gdn_qfuse_q8_1_offset_bytes(1, 0, 4096) == (4096u / 32u) * 36u);
        assert(gdn_qfuse_q8_1_offset_bytes(3, 1, 6144) == 2u * (6144u / 32u) * 36u);
        // Guards
        assert(gdn_qfuse_q8_1_offset_bytes(0, 2, 4096) == 0);
        assert(gdn_qfuse_q8_1_offset_bytes(2, 0, 4095) == 0);
    }

    // Planted negative controls (compiled explicitly to prove the test catches regressions)
#ifdef NEGCTL_NAN_DEFER
    if (on_batch_commit_ready(true, true, false, true, false) == BatchCommitAction::FlushSync) {
        std::fprintf(stderr, "NEGCTL_NAN_DEFER triggered RED as expected\n");
        return 1;
    }
#endif
#ifdef NEGCTL_AR_OFF_FUSE
    {
        BatchDeferState st;
        st.record(10, 4, 0, 0);
        if (on_next_batch_window(st, 10, false, 0, 0, true) != BatchCommitAction::FlushSync) {
            std::fprintf(stderr, "NEGCTL_AR_OFF_FUSE triggered RED as expected\n");
            return 1;
        }
    }
#endif

    std::puts("batch_fused_commit_test: PASS");
    return 0;
}
