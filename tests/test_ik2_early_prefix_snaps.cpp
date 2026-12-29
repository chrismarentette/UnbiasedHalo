// tests/test_ik2_early_prefix_snaps.cpp - Unit tests for unbiased-halo:724603
// Tests early-prefix snapshot scheduling (should_save_early_snap) and rollback selection
// (select_best_snap) in src/ik2/ik2_multislot.hpp.
//
// Planted negative controls (compile-time, must go RED):
//   -DSTRATA_NEGCTL_IK2_EARLY_SNAP_DISABLE
//   -DSTRATA_NEGCTL_IK2_SNAP_IGNORE_EARLY

#include "ik2/ik2_multislot.hpp"

#include <cassert>
#include <cstdio>
#include <vector>

struct MockSnap {
    int slot = -1;
    int pos = -1;
};

int main() {
    // 1. should_save_early_snap saves once on the first non-final chunk past cached.
    assert(ik2::ms::should_save_early_snap(512, 0, 1024, false, false));
    assert(!ik2::ms::should_save_early_snap(512, 0, 1024, false, true));   // already saved once
    assert(!ik2::ms::should_save_early_snap(1024, 0, 1024, true, false));   // final chunk uses prompt_done()
    assert(!ik2::ms::should_save_early_snap(256, 256, 1024, false, false)); // no progress past cached

    // 2. Turn-2 divergence before Turn-1 prompt-end snapshot rolls back to early snapshot instead of -1 (L=0).
    {
        const std::vector<MockSnap> snaps = {
            {0, 512},   // early-prefix snapshot saved during Turn-1 prefill
            {0, 1024},  // Turn-1 prompt-end snapshot saved in prompt_done()
            {1, 600},   // other slot must be ignored
        };
        const int best = ik2::ms::select_best_snap(snaps, 0, 700, 900);
        assert(best == 0);
        assert(snaps[best].pos == 512);
    }

    // 3. Exact match on early snapshot pos <= L still selects it.
    {
        const std::vector<MockSnap> snaps = {
            {0, 512},
            {0, 1024},
        };
        const int best = ik2::ms::select_best_snap(snaps, 0, 512, 900);
        assert(best == 0);
    }

    // 4. Multiple early/periodic snapshots: picks the largest valid sn.pos <= L and < prompt_n.
    {
        const std::vector<MockSnap> snaps = {
            {0, 256},
            {0, 512},
            {0, 768},
            {0, 1024},
        };
        const int best = ik2::ms::select_best_snap(snaps, 0, 800, 900);
        assert(best == 2);
        assert(snaps[best].pos == 768);
    }

    // 5. Divergence before any saved snapshot returns -1 (triggers slot_reset(s), L = 0).
    {
        const std::vector<MockSnap> snaps = {
            {0, 512},
            {0, 1024},
        };
        const int best = ik2::ms::select_best_snap(snaps, 0, 128, 900);
        assert(best == -1);
    }

    // 6. Invalid/cleared snapshot (pos == -1) and wrong-slot snapshots are ignored.
    {
        const std::vector<MockSnap> snaps = {
            {0, -1},
            {1, 512},
        };
        const int best = ik2::ms::select_best_snap(snaps, 0, 600, 900);
        assert(best == -1);
    }

    // 7. Boundary: sn.pos must be strictly less than prompt_n so at least 1 token runs forward for logits.
    {
        const std::vector<MockSnap> snaps = {
            {0, 512},
            {0, 900},
        };
        const int best = ik2::ms::select_best_snap(snaps, 0, 900, 900);
        assert(best == 0);
        assert(snaps[best].pos == 512);
    }

    std::puts("PASS test_ik2_early_prefix_snaps (7/7)");
    return 0;
}
