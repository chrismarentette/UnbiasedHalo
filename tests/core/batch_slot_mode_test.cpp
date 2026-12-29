// The per-slot head mode and loop-passes policy of a batch window (include/strata/core/batch_slot_mode.hpp):
// the conservative AND that keeps a mixed full+subset window on the full bank, and the admission gates that keep a
// second slot from silently retuning the global loop passes or demanding a head the engine did not load.
// Header-only, CPU, zero CUDA/HIP deps.  The two planted negative controls (compile with
// -DSTRATA_NEGCTL_BATCH_HEAD_OR or -DSTRATA_NEGCTL_BATCH_LOOP_BYPASS) must make THIS test exit non-zero.
#include "strata/core/batch_slot_mode.hpp"

#include <cstdio>

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}
}  // namespace

int main() {
    using strata::core::batch_admit_check;
    using strata::core::batch_window_use_subset_head;
    using strata::core::BatchAdmit;

    // ---- batch_window_use_subset_head -----------------------------------------------
    // all-subset window -> the compact bank
    {
        const bool m[] = {true, true, true};
        const int r[] = {0, 1, 2};
        check(batch_window_use_subset_head(m, r, 3, 3, false), "all-subset window uses the subset head");
    }
    // all-full window -> the full bank
    {
        const bool m[] = {false, false};
        const int r[] = {0, 1};
        check(!batch_window_use_subset_head(m, r, 2, 2, true), "all-full window uses the full head");
    }
    // mixed window -> the full bank, whichever order the rows come in (conservative AND)
    {
        const bool m[] = {true, false};
        const int full_first[] = {1, 0};
        const int subset_first[] = {0, 1};
        check(!batch_window_use_subset_head(m, full_first, 2, 2, true), "mixed window (full row first) runs the full head");
        check(!batch_window_use_subset_head(m, subset_first, 2, 2, true), "mixed window (subset row first) runs the full head");
    }
    // three slots, one full: the AND holds regardless of how many subset rows outvote it
    {
        const bool m[] = {true, true, false, true};
        const int r[] = {0, 1, 2, 3};
        check(!batch_window_use_subset_head(m, r, 4, 4, true), "one full-head slot forces the whole window full");
    }
    // an INACTIVE slot (not in row_slots) holding false must not force active all-subset rows to the full bank
    {
        const bool m[] = {true, false, true};
        const int r[] = {0, 2};
        check(batch_window_use_subset_head(m, r, 2, 3, false), "an inactive full slot does not force active subset rows");
    }
    // the same slot listed by several rows (--batch-mtp group) is still one vote
    {
        const bool m[] = {true, false};
        const int r[] = {0, 0, 1, 1};
        check(!batch_window_use_subset_head(m, r, 4, 2, true), "a grouped full slot still forces the window full");
        const int sub_only[] = {0, 0};
        check(batch_window_use_subset_head(m, sub_only, 2, 2, false), "a grouped subset slot alone stays on the subset head");
    }
    // empty / degenerate windows fall back to the caller's current mode
    {
        const bool m[] = {true};
        const int r[] = {0};
        check(batch_window_use_subset_head(m, r, 0, 1, true), "n_rows 0: fallback true");
        check(!batch_window_use_subset_head(m, r, 0, 1, false), "n_rows 0: fallback false");
        check(!batch_window_use_subset_head(m, r, -3, 1, false), "negative n_rows: fallback false");
        check(batch_window_use_subset_head(nullptr, r, 1, 1, true), "null mode array: fallback true");
        check(!batch_window_use_subset_head(m, nullptr, 1, 1, false), "null row array: fallback false");
        check(!batch_window_use_subset_head(m, r, 1, 0, false), "max_slots 0: fallback false");
    }
    // out-of-range slot IDs fall back to the caller's current mode (both signs)
    {
        const bool m[] = {true, true};
        const int hi[] = {0, 2};      // slot 2 >= max_slots 2
        const int neg[] = {-1};
        check(batch_window_use_subset_head(m, hi, 2, 2, true), "out-of-range slot above: fallback true");
        check(!batch_window_use_subset_head(m, hi, 2, 2, false), "out-of-range slot above: fallback false");
        check(batch_window_use_subset_head(m, neg, 1, 2, true), "out-of-range slot below: fallback true");
        check(!batch_window_use_subset_head(m, neg, 1, 2, false), "out-of-range slot below: fallback false");
    }

    // ---- batch_admit_check -----------------------------------------------------------
    // loop adapter off: any pass count may join (the count is not in play)
    check(batch_admit_check(4, 1, /*has_loop_adapter=*/false, /*needs_full_head=*/false, true) == BatchAdmit::Ok,
          "loop adapter off: mismatched passes admit");
    // loop adapter on, matching passes -> Ok
    check(batch_admit_check(2, 2, true, false, true) == BatchAdmit::Ok, "loop adapter on, matching passes: Ok");
    check(batch_admit_check(1, 1, true, true, true) == BatchAdmit::Ok, "matching passes, full head present: Ok");
    // loop adapter on, mismatched passes -> LoopPassesMismatch (both directions)
    check(batch_admit_check(3, 2, true, false, true) == BatchAdmit::LoopPassesMismatch,
          "loop adapter on, more passes than the live slots: refuse");
    check(batch_admit_check(1, 2, true, false, true) == BatchAdmit::LoopPassesMismatch,
          "loop adapter on, fewer passes than the live slots: refuse");
    // compact-only head + a request that needs the full head -> refuse
    check(batch_admit_check(1, 1, false, /*needs_full_head=*/true, /*has_full_head=*/false) ==
              BatchAdmit::NeedsFullHeadUnavailable,
          "compact-only head, request needs full: refuse");
    // the full head loaded + a request that needs it -> Ok
    check(batch_admit_check(1, 1, false, true, true) == BatchAdmit::Ok, "full head loaded, request needs full: Ok");
    // a request content with the subset never needs the full head, even on a compact-only engine
    check(batch_admit_check(1, 1, true, false, false) == BatchAdmit::Ok, "subset-only request on a compact-only engine: Ok");
    // both gates armed: the loop-passes mismatch is reported first, the head problem still refuses when passes match
    check(batch_admit_check(2, 1, true, true, false) == BatchAdmit::LoopPassesMismatch,
          "both broken: the loop-passes gate names the first reason");
    check(batch_admit_check(2, 2, true, true, false) == BatchAdmit::NeedsFullHeadUnavailable,
          "passes match but only the compact head is loaded: refuse");

    // ---- R2 blocker regression tests -------------------------------------------------
    // Blocker 1: pre-mutation admission gate contract leaves active loop passes untouched on refusal.
    {
        int global_loop_passes = 2;
        const int req_loop_passes = 4;
        if (batch_admit_check(req_loop_passes, global_loop_passes, true, false, true) == BatchAdmit::Ok)
            global_loop_passes = req_loop_passes;
        check(global_loop_passes == 2, "pre-mutation gate refuses mismatch without mutating global loop passes");
    }
    // Blocker 2: pad / released / idle slots reset to true (neutral for conservative AND) do not force full head.
    {
        bool modes[] = {true, false, true};   // slot 1 was full-head
        modes[1] = true;                      // reset on BDONE / BYIELD / init_slots / pad row
        const int rows_with_pad[] = {0, 1, 2};
        check(batch_window_use_subset_head(modes, rows_with_pad, 3, 3, false),
              "pad/released slot reset to neutral true keeps subset window on subset head");
    }
    // Blocker 3: compact-only head (has_full_head == false) forces subset head even when a slot requests full.
    {
        const bool modes[] = {false, true};
        const int rows[] = {0, 1};
        check(strata::core::batch_window_effective_subset_head(modes, rows, 2, 2, false, /*has_full_head=*/false),
              "compact-only head clamps window to subset even when a slot requests full");
        check(!strata::core::batch_window_effective_subset_head(modes, rows, 2, 2, true, /*has_full_head=*/true),
              "full head available preserves conservative AND when a slot requests full");
    }

    if (failures != 0) {
        std::fprintf(stderr, "batch_slot_mode_test: %d FAILED\n", failures);
        return 1;
    }
    std::printf("batch_slot_mode_test: all checks passed\n");
    return 0;
}
