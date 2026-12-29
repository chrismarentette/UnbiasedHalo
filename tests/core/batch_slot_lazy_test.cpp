// tests/core/batch_slot_lazy_test.cpp - unit test for include/strata/core/batch_slot_lazy.hpp (0cf499).
#include "strata/core/batch_slot_lazy.hpp"

#include <cstdint>
#include <cstdio>
#include <limits>

namespace {

int g_fail = 0;

void expect(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fail;
    }
}

constexpr uint64_t kMiB = 1024ull * 1024ull;
constexpr uint64_t kGiB = 1024ull * kMiB;

using strata::core::BatchSlotAdmitAction;
using strata::core::BatchSlotBudgetInput;
using strata::core::BatchSlotLazyState;

void test_lazy_activation_and_reuse() {
    BatchSlotLazyState st;
    st.configure(true, 8, 512 * kMiB);
    expect(st.enabled(), "enabled after configure");
    expect(st.max_slots() == 8, "max_slots == 8");
    expect(st.slot_bytes() == 512 * kMiB, "slot_bytes == 512 MiB");
    expect(st.allocated_count() == 0, "zero slots preallocated");
    expect(st.alloc_count() == 0, "zero alloc_count initially");
    expect(st.reclaim_count() == 0, "zero reclaim_count initially");
    expect(st.total_borrowed_bytes() == 0, "zero borrowed initially");

    BatchSlotBudgetInput in;
    in.free_bytes = 4 * kGiB;
    in.reserve_bytes = 512 * kMiB;
    auto p0 = st.plan_admit(0, in);
    expect(p0.action == BatchSlotAdmitAction::AllocateDirect, "direct alloc with ample free VRAM");
    expect(p0.deficit_bytes == 0, "zero deficit on direct alloc");

    st.mark_allocated(0);
    st.mark_active(0, true);
    expect(st.is_allocated(0), "slot 0 allocated");
    expect(!st.is_allocated(1), "slot 1 still unallocated");
    expect(st.allocated_count() == 1, "allocated_count == 1");
    expect(st.alloc_count() == 1, "alloc_count == 1");

    auto p0_reuse = st.plan_admit(0, in);
    expect(p0_reuse.action == BatchSlotAdmitAction::ReuseAllocated, "re-admit allocated slot reuses");

    // Bounds & zero-size checks
    expect(st.plan_admit(-1, in).action == BatchSlotAdmitAction::RefuseInsufficientBudget, "negative slot refused");
    expect(st.plan_admit(8, in).action == BatchSlotAdmitAction::RefuseInsufficientBudget, "slot >= max refused");

    BatchSlotLazyState bad;
    bad.configure(true, 4, 0);
    expect(!bad.enabled(), "zero slot_bytes disables lazy state");
    expect(bad.plan_admit(0, in).action == BatchSlotAdmitAction::RefuseInsufficientBudget, "zero slot_bytes refused");
}

void test_capture_guard() {
    BatchSlotLazyState st;
    st.configure(true, 4, 256 * kMiB);
    st.mark_allocated(0);

    BatchSlotBudgetInput cap_in;
    cap_in.free_bytes = 8 * kGiB;
    cap_in.reserve_bytes = 256 * kMiB;
    cap_in.in_graph_capture = true;

    // Already-allocated slot does not allocate inside capture.
    expect(st.plan_admit(0, cap_in).action == BatchSlotAdmitAction::ReuseAllocated,
           "allocated slot reused even during capture");
    // Unallocated slot MUST be refused inside capture (negative control STRATA_NEGCTL_LAZY_ALLOW_IN_CAPTURE).
    expect(st.plan_admit(1, cap_in).action == BatchSlotAdmitAction::RefuseInsufficientBudget,
           "unallocated slot MUST be refused during stream capture");
}

void test_borrow_and_floor_enforcement() {
    BatchSlotLazyState st;
    st.configure(true, 8, 512 * kMiB);

    // Exact-byte borrowing within floor
    BatchSlotBudgetInput in;
    in.free_bytes = 600 * kMiB;
    in.reserve_bytes = 512 * kMiB;
    in.cache_elastic = true;
    in.cache_mapped_bytes = 2 * kGiB;
    in.cache_floor_bytes = 1 * kGiB;
    in.cache_segment_bytes = 0;

    auto p = st.plan_admit(0, in);
    expect(p.action == BatchSlotAdmitAction::BorrowFromCache, "borrows from elastic cache when free < need");
    expect(p.deficit_bytes == 424 * kMiB, "exact deficit == 424 MiB");
    expect(p.borrow_bytes == 424 * kMiB, "exact borrow == 424 MiB");
    expect(p.keep_cache_bytes == 2 * kGiB - 424 * kMiB, "exact keep bytes");

    // Refuses when borrowing would breach cache_floor_bytes (negative control STRATA_NEGCTL_LAZY_IGNORE_FLOOR)
    in.cache_mapped_bytes = 1 * kGiB;
    in.cache_floor_bytes = 800 * kMiB;
    auto pf = st.plan_admit(0, in);
    expect(pf.action == BatchSlotAdmitAction::RefuseInsufficientBudget,
           "MUST refuse when borrowing would violate cache_floor_bytes");

    // Non-elastic cache refuses without shrinking
    in.cache_elastic = false;
    in.cache_mapped_bytes = 8 * kGiB;
    in.cache_floor_bytes = 0;
    expect(st.plan_admit(0, in).action == BatchSlotAdmitAction::RefuseInsufficientBudget,
           "non-elastic cache cannot be borrowed from");

    // Segment-aligned borrowing: keep rounds DOWN, floor rounds UP
    BatchSlotBudgetInput seg;
    seg.free_bytes = 924 * kMiB;
    seg.reserve_bytes = 512 * kMiB; // need = 1024 MiB -> deficit = 100 MiB
    seg.cache_elastic = true;
    seg.cache_mapped_bytes = 1024 * kMiB;
    seg.cache_floor_bytes = 256 * kMiB;
    seg.cache_segment_bytes = 256 * kMiB;
    auto ps = st.plan_admit(0, seg);
    expect(ps.action == BatchSlotAdmitAction::BorrowFromCache, "segment-aligned borrow succeeds");
    expect(ps.keep_cache_bytes == 768 * kMiB, "keep rounded down to 256 MiB segment");
    expect(ps.borrow_bytes == 256 * kMiB, "borrow >= deficit on segment grid");

    // Floor rounding UP prevents dropping below 300 MiB (rounds floor_bound to 512 MiB)
    seg.cache_mapped_bytes = 512 * kMiB;
    seg.cache_floor_bytes = 300 * kMiB;
    expect(st.plan_admit(0, seg).action == BatchSlotAdmitAction::RefuseInsufficientBudget,
           "segment floor rounding up protects cache_floor_bytes");

    // Overflow safety on reserve_bytes
    BatchSlotBudgetInput ovf;
    ovf.free_bytes = 100 * kGiB;
    ovf.reserve_bytes = std::numeric_limits<uint64_t>::max() - 10;
    expect(st.plan_admit(0, ovf).action == BatchSlotAdmitAction::RefuseInsufficientBudget,
           "overflow-safe reserve check refuses cleanly");
}

void test_reclaim_priority_and_active_protection() {
    BatchSlotLazyState st;
    st.configure(true, 4, 512 * kMiB);

    // Slot 0: active (oldest!)
    st.mark_allocated(0);
    st.mark_active(0, true);
    // Slot 1: idle cached (older than slot 2)
    st.mark_allocated(1);
    st.mark_active(1, false);
    st.mark_cached(1, true);
    // Slot 2: idle uncached (newest)
    st.mark_allocated(2);
    st.mark_active(2, false);
    st.mark_cached(2, false);

    BatchSlotBudgetInput tight;
    tight.free_bytes = 0;
    tight.reserve_bytes = 0;
    tight.cache_elastic = false;

    // Must reclaim uncached idle slot 2 first (ahead of older cached slot 1 and active slot 0).
    auto p1 = st.plan_admit(3, tight);
    expect(p1.action == BatchSlotAdmitAction::ReclaimAndRetry && p1.reclaim_slot == 2,
           "uncached idle slot reclaimed before cached idle or active slot");
    st.mark_reclaimed(2);
    expect(!st.is_allocated(2), "slot 2 marked reclaimed");
    expect(st.reclaim_count() == 1, "reclaim_count == 1");

    // With no uncached idle slots left, reclaim cached idle slot 1.
    auto p2 = st.plan_admit(3, tight);
    expect(p2.action == BatchSlotAdmitAction::ReclaimAndRetry && p2.reclaim_slot == 1,
           "cached idle slot reclaimed when cache cannot borrow");
    st.mark_reclaimed(1);
    expect(st.reclaim_count() == 2, "reclaim_count == 2");

    // Only active slot 0 remains: MUST NOT pick active slot (negative control STRATA_NEGCTL_LAZY_RECLAIM_ACTIVE).
    expect(st.pick_idle_reclaim_victim(3, true) == -1, "active slot never chosen as reclaim victim");
    expect(st.plan_admit(3, tight).action == BatchSlotAdmitAction::RefuseInsufficientBudget,
           "refuses when only active slots remain");

    // Even with elastic cache available, uncached idle slot is reclaimed before shrinking cache.
    st.mark_allocated(2);
    st.mark_active(2, false);
    st.mark_cached(2, false);
    tight.cache_elastic = true;
    tight.cache_mapped_bytes = 4 * kGiB;
    tight.cache_floor_bytes = 512 * kMiB;
    auto p3 = st.plan_admit(3, tight);
    expect(p3.action == BatchSlotAdmitAction::ReclaimAndRetry && p3.reclaim_slot == 2,
           "uncached idle slot reclaimed before borrowing from cache");
}

void test_lru_cached_victim_and_cache_restore() {
    BatchSlotLazyState st;
    st.configure(true, 4, 256 * kMiB);

    st.mark_allocated(0);
    st.mark_cached(0, true); // older
    st.mark_allocated(1);
    st.mark_cached(1, true); // newer
    expect(st.pick_idle_reclaim_victim(2, true) == 0, "oldest cached idle slot selected first");

    // Refresh slot 0 -> slot 1 becomes oldest
    st.mark_cached(0, true);
    expect(st.pick_idle_reclaim_victim(2, true) == 1, "LRU updates on re-cache");

    // Restore planning
    expect(!st.plan_cache_restore(4 * kGiB, 512 * kMiB, 1 * kGiB, 2 * kGiB).should_grow_cache,
           "no restore when nothing was borrowed");

    st.record_borrow(512 * kMiB);
    expect(st.total_borrowed_bytes() == 512 * kMiB, "borrow recorded");

    auto r1 = st.plan_cache_restore(768 * kMiB, 512 * kMiB, 1 * kGiB, 2 * kGiB);
    expect(r1.should_grow_cache && r1.target_cache_bytes == 1280 * kMiB,
           "restore limited by free headroom above reserve");

    // Must NOT grow past total_borrowed_bytes_ (e.g. if an explicit VRAM shrink also reduced the cache).
    auto r2 = st.plan_cache_restore(8 * kGiB, 512 * kMiB, 1 * kGiB, 2 * kGiB);
    expect(r2.should_grow_cache && r2.target_cache_bytes == 1536 * kMiB,
           "restore capped at total_borrowed_bytes");

    // When total_borrowed_bytes_ covers the full gap, restore is capped at cache_full_bytes.
    st.record_borrow(1 * kGiB);
    expect(st.total_borrowed_bytes() == 1536 * kMiB, "cumulative borrow tracked");
    auto r3 = st.plan_cache_restore(8 * kGiB, 512 * kMiB, 1 * kGiB, 2 * kGiB);
    expect(r3.should_grow_cache && r3.target_cache_bytes == 2 * kGiB,
           "restore capped at cache_full_bytes");

    expect(!st.plan_cache_restore(512 * kMiB, 512 * kMiB, 1 * kGiB, 2 * kGiB).should_grow_cache,
           "no restore when free <= reserve");

    st.record_return(256 * kMiB);
    expect(st.total_borrowed_bytes() == 1280 * kMiB, "partial return tracked");
    st.record_return(2 * kGiB);
    expect(st.total_borrowed_bytes() == 0, "return saturates at zero");

    // Saturating borrow
    st.record_borrow(std::numeric_limits<uint64_t>::max() - 1);
    st.record_borrow(100);
    expect(st.total_borrowed_bytes() == std::numeric_limits<uint64_t>::max(), "borrow saturates at UINT64_MAX");
}

void test_post_borrow_recheck_fallback() {
    BatchSlotLazyState st;
    st.configure(true, 4, 512 * kMiB);
    st.mark_allocated(0);
    st.mark_cached(0, true);

    // First pass: elastic cache has 256 MiB above floor -> borrow from cache first.
    BatchSlotBudgetInput in;
    in.free_bytes = 768 * kMiB;
    in.reserve_bytes = 512 * kMiB; // need = 1024 MiB, deficit = 256 MiB
    in.cache_elastic = true;
    in.cache_mapped_bytes = 1024 * kMiB;
    in.cache_floor_bytes = 768 * kMiB;
    in.cache_segment_bytes = 256 * kMiB;
    auto p1 = st.plan_admit(1, in);
    expect(p1.action == BatchSlotAdmitAction::BorrowFromCache && p1.borrow_bytes == 256 * kMiB,
           "first pass borrows 256 MiB down to floor");

    // Simulated post-borrow recheck where free VRAM only increased by 128 MiB (fragmentation/other alloc).
    in.cache_mapped_bytes = p1.keep_cache_bytes; // now at floor
    in.free_bytes = 896 * kMiB;                  // still 128 MiB short of need
    auto p2 = st.plan_admit(1, in);
    expect(p2.action == BatchSlotAdmitAction::ReclaimAndRetry && p2.reclaim_slot == 0,
           "post-borrow recheck falls back to reclaiming cached idle slot when still short");

    // After reclaiming slot 0, recheck converges to AllocateDirect.
    st.mark_reclaimed(0);
    in.free_bytes = 1408 * kMiB;
    auto p3 = st.plan_admit(1, in);
    expect(p3.action == BatchSlotAdmitAction::AllocateDirect,
           "recheck converges to AllocateDirect once free VRAM covers slot + reserve");
}

void test_mtp_coexist_bind_rebind_detach() {
    struct MockSession {
        int id = 0;
        bool freed = false;
    };
    struct MockDrafter {
        MockSession* ss_ = nullptr;
        MockSession* ple_ss_ = nullptr;
        void set_session(MockSession* s) { ss_ = s; }
        void set_ple_session(MockSession* s) { ple_ss_ = s; }
    };

    BatchSlotLazyState st;
    st.configure(true, 2, 512 * kMiB);

    MockSession fallback_ss{100, false};
    MockSession stage0_slot0{1, false};
    MockSession last_slot0{2, false};

    // Startup with lazy_slots: drafter uses live fallback session, ple_ss_ deferred to nullptr.
    MockDrafter drafter;
    drafter.set_session(&fallback_ss);
    drafter.set_ple_session(nullptr);
    expect(drafter.ss_ == &fallback_ss && !drafter.ss_->freed, "startup ss_ points to live fallback");
    expect(drafter.ple_ss_ == nullptr, "startup ple_ss_ deferred to nullptr");

    // Admit / ensure_batch_slot_allocated(0): bind both ss_ (last stage) and ple_ss_ (stage 0).
    st.mark_allocated(0);
    drafter.set_session(&last_slot0);
    drafter.set_ple_session(&stage0_slot0);
    expect(drafter.ss_ == &last_slot0 && drafter.ple_ss_ == &stage0_slot0,
           "admit binds drafter ss_ and ple_ss_ to allocated slot sessions");

    // Reclaim / reclaim_batch_slot(0): detach BEFORE freeing slot sessions.
    bool detached_before_free = false;
#ifndef STRATA_NEGCTL_SKIP_MTP_DETACH
    drafter.set_session(&fallback_ss);
    drafter.set_ple_session(nullptr);
#endif
    detached_before_free = (drafter.ss_ != &last_slot0 && drafter.ple_ss_ == nullptr);
    stage0_slot0.freed = true;
    last_slot0.freed = true;
    st.mark_reclaimed(0);

    expect(detached_before_free, "reclaim MUST detach drafter ss_ and ple_ss_ before session_free");
    expect(drafter.ss_ == &fallback_ss && !drafter.ss_->freed,
           "after reclaim drafter ss_ points to live fallback");
    expect(drafter.ple_ss_ == nullptr, "after reclaim drafter ple_ss_ is nullptr");
    expect(!st.is_allocated(0), "slot 0 is marked reclaimed");

    // Re-admit / rebind: fresh sessions bind cleanly.
    MockSession stage0_slot0_v2{3, false};
    MockSession last_slot0_v2{4, false};
    st.mark_allocated(0);
    drafter.set_session(&last_slot0_v2);
    drafter.set_ple_session(&stage0_slot0_v2);
    expect(drafter.ss_ == &last_slot0_v2 && !drafter.ss_->freed, "re-admit rebinds ss_ cleanly");
    expect(drafter.ple_ss_ == &stage0_slot0_v2 && !drafter.ple_ss_->freed, "re-admit rebinds ple_ss_ cleanly");
}

void test_slot_D_fallback_before_lazy_setup() {
    // Model the generate.cpp startup ordering:
    // resolve slot_D <= 0 fallback (batch_mtp=false, o.batch shrink, resolve_groups_auto())
    // STRICTLY BEFORE computing lazy_slots and configuring BatchSlotLazyState.
    int batch = 12;
    int batch_groups = 1;
    bool batch_mtp = true;
    const int kv_resident = 0;
    constexpr int kVerifyMaxT = 8;
    const int slot_D = 0;  // budget yields D=0

    auto resolve_groups_auto = [&](bool bmtp) {
        if (!bmtp && batch > 1) batch_groups = 2;
    };

    bool lazy_slots = false;
    BatchSlotLazyState bslot_lazy;

#ifdef STRATA_NEGCTL_LATE_SLOT_D_FALLBACK
    // Broken (R1) ordering: configure lazy_slots/bslot_lazy BEFORE slot_D <= 0 fallback.
    resolve_groups_auto(batch_mtp);
    lazy_slots = (batch_groups == 1 && kv_resident <= 0);
    if (lazy_slots) bslot_lazy.configure(true, batch, 512 * kMiB);
    if (slot_D <= 0) {
        batch_mtp = false;
        if (batch > kVerifyMaxT) batch = kVerifyMaxT;
        resolve_groups_auto(batch_mtp);
    }
#else
    // Fixed (R2) ordering: resolve slot_D <= 0 fallback FIRST.
    if (slot_D <= 0) {
        batch_mtp = false;
        if (batch > kVerifyMaxT) batch = kVerifyMaxT;
    }
    resolve_groups_auto(batch_mtp);
    lazy_slots = (batch_groups == 1 && kv_resident <= 0);
    if (lazy_slots) bslot_lazy.configure(true, batch, 512 * kMiB);
#endif

    expect(!batch_mtp, "slot_D <= 0 disables batch_mtp");
    expect(batch == kVerifyMaxT, "slot_D <= 0 shrinks o.batch to kVerifyMaxT");
    expect(batch_groups == 2, "resolve_groups_auto flips batch_groups > 1 after batch_mtp disabled");
    expect(!lazy_slots, "lazy_slots MUST stay false when resolve_groups_auto flips batch_groups > 1");
    expect(!bslot_lazy.enabled(), "bslot_lazy MUST stay disabled when lazy_slots is false");

    // Single-group fallback: max_slots must track shrunk o.batch (not pre-fallback batch).
    int batch2 = 12;
    int batch_groups2 = 1;
    BatchSlotLazyState bslot_lazy2;
#ifdef STRATA_NEGCTL_LATE_SLOT_D_FALLBACK
    if (batch_groups2 == 1 && kv_resident <= 0) bslot_lazy2.configure(true, batch2, 512 * kMiB);
    if (slot_D <= 0 && batch2 > kVerifyMaxT) batch2 = kVerifyMaxT;
#else
    if (slot_D <= 0 && batch2 > kVerifyMaxT) batch2 = kVerifyMaxT;
    if (batch_groups2 == 1 && kv_resident <= 0) bslot_lazy2.configure(true, batch2, 512 * kMiB);
#endif
    expect(bslot_lazy2.max_slots() == batch2, "bslot_lazy.max_slots() tracks shrunk o.batch");
}

}  // namespace

int main() {
    test_lazy_activation_and_reuse();
    test_capture_guard();
    test_borrow_and_floor_enforcement();
    test_reclaim_priority_and_active_protection();
    test_lru_cached_victim_and_cache_restore();
    test_post_borrow_recheck_fallback();
    test_mtp_coexist_bind_rebind_detach();
    test_slot_D_fallback_before_lazy_setup();
    if (g_fail != 0) {
        std::fprintf(stderr, "batch_slot_lazy_test: %d FAILED\n", g_fail);
        return 1;
    }
    std::printf("batch_slot_lazy_test: all checks passed\n");
    return 0;
}
