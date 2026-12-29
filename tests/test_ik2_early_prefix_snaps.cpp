// tests/test_ik2_early_prefix_snaps.cpp - Unit tests for unbiased-halo:724603 R2
// Tests early-prefix & periodic snapshot scheduling (should_save_early_snap),
// per-slot ring partitioning + anchor retention (select_snap_victim),
// and rollback selection (select_best_snap) in src/ik2/ik2_multislot.hpp.
//
// Planted negative controls (compile-time, must go RED):
//   -DSTRATA_NEGCTL_IK2_EARLY_SNAP_DISABLE
//   -DSTRATA_NEGCTL_IK2_SNAP_IGNORE_EARLY
//   -DSTRATA_NEGCTL_IK2_SNAP_GLOBAL_FIFO

#include "ik2/ik2_multislot.hpp"

#include <cassert>
#include <cstdio>
#include <vector>

struct MockSnap {
    int slot = -1;
    int pos = -1;
};

int main() {
    // 1. should_save_early_snap saves on first non-final chunk past cached.
    assert(ik2::ms::should_save_early_snap(512, 0, 1024, false, false));
    assert(!ik2::ms::should_save_early_snap(512, 0, 1024, false, true));        // no periodic info yet
    assert(!ik2::ms::should_save_early_snap(1024, 0, 1024, true, false));        // final chunk uses prompt_done()
    assert(!ik2::ms::should_save_early_snap(256, 256, 1024, false, false));      // no progress past cached

    // 2. Guards: p0 > 0 && cached >= 0 enforced.
    assert(!ik2::ms::should_save_early_snap(0, 0, 1024, false, false));
    assert(!ik2::ms::should_save_early_snap(-1, 0, 1024, false, false));
    assert(!ik2::ms::should_save_early_snap(512, -1, 1024, false, false));

    // 3. Periodic snaps on long prompts.
    assert(!ik2::ms::should_save_early_snap(1024, 0, 8192, false, true, 512, 1024));
    assert(ik2::ms::should_save_early_snap(1536, 0, 8192, false, true, 512, 1024));
    assert(ik2::ms::should_save_early_snap(2560, 0, 8192, false, true, 1536, 1024));

    // 4. Turn-2 divergence before Turn-1 prompt-end snapshot rolls back to early snapshot instead of -1 (L=0).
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

    // 5. Exact match on early snapshot pos <= L still selects it.
    {
        const std::vector<MockSnap> snaps = {
            {0, 512},
            {0, 1024},
        };
        const int best = ik2::ms::select_best_snap(snaps, 0, 512, 900);
        assert(best == 0);
    }

    // 6. Multiple early/periodic snapshots: picks the largest valid sn.pos <= L and < prompt_n.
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

    // 7. Divergence before any saved snapshot returns -1 (triggers slot_reset(s), L = 0).
    {
        const std::vector<MockSnap> snaps = {
            {0, 512},
            {0, 1024},
        };
        const int best = ik2::ms::select_best_snap(snaps, 0, 128, 900);
        assert(best == -1);
    }

    // 8. Invalid/cleared snapshot (pos == -1) and wrong-slot snapshots are ignored.
    {
        const std::vector<MockSnap> snaps = {
            {0, -1},
            {1, 512},
        };
        const int best = ik2::ms::select_best_snap(snaps, 0, 600, 900);
        assert(best == -1);
    }

    // 9. Boundary: sn.pos must be strictly less than prompt_n so at least 1 token runs forward for logits.
    {
        const std::vector<MockSnap> snaps = {
            {0, 512},
            {0, 900},
        };
        const int best = ik2::ms::select_best_snap(snaps, 0, 900, 900);
        assert(best == 0);
        assert(snaps[best].pos == 512);
    }

    // 10. Cross-slot isolation: 4+ turns on slot 1 must NEVER evict idle slot 0 snapshots.
    {
        std::vector<MockSnap> snaps(8);
        int snap_next = 0;
        // Save anchor + prompt-end on slot 0.
        const int s0a = ik2::ms::select_snap_victim(snaps, 0, 2, snap_next);
        snaps[s0a] = {0, 512};
        const int s0b = ik2::ms::select_snap_victim(snaps, 0, 2, snap_next);
        snaps[s0b] = {0, 2048};

        // Churn 6 turns on slot 1.
        for (int t = 1; t <= 6; ++t) {
            const int s1 = ik2::ms::select_snap_victim(snaps, 1, 2, snap_next);
            assert(s1 >= 4 && s1 < 8);
            snaps[s1] = {1, t * 512};
        }

        // Slot 0 snapshots must still be intact and selectable.
        const int best0 = ik2::ms::select_best_snap(snaps, 0, 600, 1000);
        assert(best0 >= 0);
        assert(snaps[best0].slot == 0 && snaps[best0].pos == 512);
    }

    // 11. Anchor retention: repeated overwrites on slot 0 must retain the earliest valid snapshot.
    {
        std::vector<MockSnap> snaps(8);
        int snap_next = 0;
        const int a = ik2::ms::select_snap_victim(snaps, 0, 2, snap_next);
        snaps[a] = {0, 512};   // anchor
        for (int t = 2; t <= 10; ++t) {
            const int idx = ik2::ms::select_snap_victim(snaps, 0, 2, snap_next);
            assert(idx >= 0 && idx < 4);
            snaps[idx] = {0, t * 512};
        }
        const int best = ik2::ms::select_best_snap(snaps, 0, 600, 1000);
        assert(best >= 0);
        assert(snaps[best].slot == 0 && snaps[best].pos == 512);
    }

    // 12. Lifecycle: invalidated entry (pos == -1) is reused before evicting live snapshots.
    {
        std::vector<MockSnap> snaps = {
            {0, 512},
            {0, -1},    // freed
            {0, 1536},
            {0, 2048},
            {1, 512},
            {1, 1024},
            {1, 1536},
            {1, 2048},
        };
        int snap_next = 0;
        const int idx = ik2::ms::select_snap_victim(snaps, 0, 2, snap_next);
        assert(idx == 1);
    }

    std::puts("PASS test_ik2_early_prefix_snaps (12/12)");
    return 0;
}
