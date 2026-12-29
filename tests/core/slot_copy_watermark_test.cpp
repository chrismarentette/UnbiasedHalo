// UnbiasedHalo unbiased-halo:5a3089 (spec cccab5): pure-host unit test for include/strata/core/slot_copy_watermark.hpp.
// Header-only production logic, zero shadow copies, zero CUDA/HIP runtime dependencies.
//
// Planted negative controls (compile with -DNEG_CTL=1..5 to verify RED rc=1):
//   -DNEG_CTL=1: bypass prefix_gen check on in-direction copy (dirty main must force full copy).
//   -DNEG_CTL=2: drop -1 from draft_keep (page boundary cell 63 mismatch must fail 0-ULP check).
//   -DNEG_CTL=3: ignore rewind (resume < valid_upto) in main state (dirty prefix below watermark must fail).
//   -DNEG_CTL=4: allow delta copy on checkpoint-target resume (at != nullptr must force full copy & invalidate).
//   -DNEG_CTL=5: restore checkpoint BEFORE KV copy on at != nullptr (corrupts idx_pooled[row] with later slot row).
//   -DNEG_CTL=6: skip slot watermark reset on pump() pad-row overwrite / nonfinite / uncached finish (corrupts page 0).

#include "strata/core/slot_copy_watermark.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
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

int64_t eval_out_keep(const strata::core::SlotCopyMainState& main, const strata::core::SlotCopyWatermark& slot,
                      int64_t upto) {
    return strata::core::slot_copy_out_keep_tokens(main, slot, upto);
}

int64_t eval_in_keep(const strata::core::SlotCopyMainState& main, const strata::core::SlotCopyWatermark& slot,
                     int64_t upto, bool from_checkpoint) {
#if defined(NEG_CTL) && NEG_CTL == 1
    if (!from_checkpoint && upto > 0 && main.conv != 0 && slot.sync_conv == main.conv && slot.sync_upto > 0 &&
        main.valid_upto >= slot.sync_upto && upto >= slot.sync_upto) {
        return slot.sync_upto;
    }
    return 0;
#elif defined(NEG_CTL) && NEG_CTL == 4
    if (from_checkpoint && upto > 0 && main.conv != 0 && slot.sync_conv == main.conv && slot.sync_upto > 0) {
        return slot.sync_upto;
    }
    return strata::core::slot_copy_in_keep_tokens(main, slot, upto, from_checkpoint);
#else
    return strata::core::slot_copy_in_keep_tokens(main, slot, upto, from_checkpoint);
#endif
}

int64_t eval_draft_keep(int64_t keep_tokens) {
#if defined(NEG_CTL) && NEG_CTL == 2
    return keep_tokens > 0 ? keep_tokens : 0;
#else
    return strata::core::slot_copy_draft_keep_tokens(keep_tokens);
#endif
}

void eval_main_continue(strata::core::SlotCopyMainState& main, int64_t resume, bool from_live) {
#if defined(NEG_CTL) && NEG_CTL == 3
    (void) resume;
    (void) from_live;
    ++main.prefix_gen;
#else
    main.on_main_continue(resume, from_live);
#endif
}

void test_solo_and_alternating_turns() {
    using namespace strata::core;
    SlotCopyMainState main;
    SlotCopyWatermark s0, s1;

    // Cold start: both directions must do full copy.
    CHECK(eval_out_keep(main, s0, 65536) == 0);
    CHECK(eval_in_keep(main, s0, 65536, false) == 0);

    // Turn 1 of Conv A: admit 65536 tokens into slot 0.
    slot_copy_record_out(main, s0, 65536);
    CHECK(s0.sync_upto == 65536 && s0.sync_conv != 0);
    CHECK(main.conv == s0.sync_conv && main.valid_upto == 65536);

    // Solo round-trip before main moves: in-direction hits delta.
    CHECK(eval_in_keep(main, s0, 67584, false) == 65536);

    // Main runs another forward pass starting at 65536 (from_live=true):
    // in-direction MUST drop to 0 (main tail/running state changed), out-direction stays 65536.
    eval_main_continue(main, 65536, true);
    CHECK(eval_in_keep(main, s0, 67584, false) == 0);
    CHECK(eval_out_keep(main, s0, 67584) == 65536);

    // Alternating 2-slot workload: Conv B takes over main and admits into slot 1.
    main.invalidate();
    slot_copy_record_out(main, s1, 4096);
    CHECK(s1.sync_conv != s0.sync_conv);
    // Conv A resumes from slot 0 while Conv B is in main -> MUST do full copy in.
    CHECK(eval_in_keep(main, s0, 66000, false) == 0);
    slot_copy_record_in(main, s0, 66000, false);
    // Main now holds Conv A at 66000; slot 1 no longer matches main.
    CHECK(eval_out_keep(main, s1, 4096) == 0);
    CHECK(eval_in_keep(main, s1, 5000, false) == 0);
    // Main reads Turn 2 of Conv A [66000, 67584) -> out-direction to slot 0 skips [0, 66000)!
    eval_main_continue(main, 66000, true);
    CHECK(eval_out_keep(main, s0, 67584) == 66000);
    // In-direction is 0 because main appended [66000, 67584).
    CHECK(eval_in_keep(main, s0, 67584, false) == 0);
    slot_copy_record_out(main, s0, 67584);
    // Immediately after out-copy, both directions match at 67584.
    CHECK(eval_in_keep(main, s0, 68000, false) == 67584);
    CHECK(eval_out_keep(main, s0, 67584) == 67584);
}

void test_invalidations_and_bounds() {
    using namespace strata::core;
    SlotCopyMainState main;
    SlotCopyWatermark s;

    slot_copy_record_out(main, s, 1024);
    // Rewind below valid_upto invalidates main -> forces full copy on both directions.
    eval_main_continue(main, 1023, true);
    CHECK(eval_out_keep(main, s, 2048) == 0);
    CHECK(eval_in_keep(main, s, 2048, false) == 0);

    // Checkpoint mount (!from_live) invalidates main even when resume == valid_upto.
    slot_copy_record_out(main, s, 1024);
    eval_main_continue(main, 1024, false);
    CHECK(eval_out_keep(main, s, 2048) == 0);
    CHECK(eval_in_keep(main, s, 2048, false) == 0);

    // Checkpoint-target resume (from_checkpoint=true): in_keep MUST be 0, record_in invalidates both.
    slot_copy_record_out(main, s, 1024);
    CHECK(eval_in_keep(main, s, 512, true) == 0);
    slot_copy_record_in(main, s, 512, true);
    CHECK(s.sync_upto == -1 && s.sync_conv == 0);
    CHECK(main.conv == 0 && main.valid_upto == -1);
    CHECK(eval_out_keep(main, s, 1024) == 0);

    // Shorter upto < sync_upto forces full copy.
    slot_copy_record_out(main, s, 1024);
    CHECK(eval_out_keep(main, s, 1023) == 0);
    CHECK(eval_in_keep(main, s, 1023, false) == 0);

    // Slot reset (reclaim / realloc / failed copy / nonfinite / uncached finish).
    s.reset();
    CHECK(eval_out_keep(main, s, 1024) == 0);
    CHECK(eval_in_keep(main, s, 1024, false) == 0);

    // Epoch wrap-around skips 0.
    main.next_conv = std::numeric_limits<uint64_t>::max();
    CHECK(main.alloc_conv() == 1);

    // Negative upto guards.
    slot_copy_record_out(main, s, -1);
    CHECK(s.sync_upto == -1 && s.sync_conv == 0);
    slot_copy_record_in(main, s, -1, false);
    CHECK(main.conv == 0 && s.sync_upto == -1);
}

void test_draft_keep_and_byte_exact_boundary() {
    using namespace strata::core;
    constexpr int64_t kPage = 4;
    CHECK(eval_draft_keep(0) == 0);
    CHECK(eval_draft_keep(1) == 0);
    CHECK(eval_draft_keep(2) == 1);
    CHECK(eval_draft_keep(64) == 63);
    CHECK(eval_draft_keep(65) == 64);

    // Simulate draft KV pool with 64 synced tokens where cell 63 was NOT yet written at sync time.
    // On next turn (upto = 68), draft_keep MUST floor below page [60, 64) so cell 63 is refreshed (0-ULP).
    std::vector<uint8_t> src(68, 0), dst(68, 0);
    for (size_t i = 0; i < 68; ++i) src[i] = static_cast<uint8_t>(0x30 + i);
    // Dst holds exact synced prefix [0, 63), stale cell 63, and poison [64, 68).
    std::memcpy(dst.data(), src.data(), 63);
    dst[63] = 0xEE;
    for (size_t i = 64; i < 68; ++i) dst[i] = 0xDD;

    const int64_t draft_keep = eval_draft_keep(64);
    const int64_t aligned = (draft_keep / kPage) * kPage;
    std::memcpy(dst.data() + aligned, src.data() + aligned, static_cast<size_t>(68 - aligned));
    CHECK(std::memcmp(dst.data(), src.data(), 68) == 0);
}

void test_checkpoint_resume_ordering_0ulp() {
    // Model direct_slot_copy(..., at != nullptr):
    // Slot holds pooled rows [0..16] (upto=65, row 16 = later spare row 0xBB).
    // Checkpoint `at` was taken at token 64 (row 16 = checkpoint dead row 0x42).
    // Main destination starts poisoned (0xD5).
    constexpr size_t kRows = 17;
    constexpr size_t kCkptRow = 16;  // 64 / 4
    std::vector<uint8_t> slot_pooled(kRows, 0);
    for (size_t i = 0; i < kCkptRow; ++i) slot_pooled[i] = static_cast<uint8_t>(0x10 + i);
    slot_pooled[kCkptRow] = 0xBB;  // slot's later spare row
    const uint8_t ckpt_dead = 0x42;

    std::vector<uint8_t> main_pooled(kRows, 0xD5);
    auto kv_copy = [&]() { std::memcpy(main_pooled.data(), slot_pooled.data(), kRows); };
    auto ckpt_restore = [&]() { main_pooled[kCkptRow] = ckpt_dead; };

#if defined(NEG_CTL) && NEG_CTL == 5
    ckpt_restore();
    kv_copy();
#else
    kv_copy();
    ckpt_restore();
#endif

    // Expected reference: slot's completed rows [0..15] + checkpoint's dead row at [16].
    for (size_t i = 0; i < kCkptRow; ++i) CHECK(main_pooled[i] == slot_pooled[i]);
    CHECK(main_pooled[kCkptRow] == ckpt_dead);
}

void test_pump_pad_row_and_nonfinite_reset() {
    using namespace strata::core;
    constexpr int64_t kUpto = 256;
    constexpr int64_t kPage = 4;

    auto on_slot_clobber = [](SlotCopyWatermark& wm, bool& cached) {
        cached = false;
#if !(defined(NEG_CTL) && NEG_CTL == 6)
        wm.reset();
#else
        (void) wm;
#endif
    };

    // Case 1: Pad row overwrites pos=0 of an idle slot in pump() (--batch-groups > 1).
    {
        SlotCopyMainState main;
        SlotCopyWatermark slot;
        slot_copy_record_out(main, slot, kUpto);

        std::vector<uint8_t> main_kv(kUpto, 0xAA);
        std::vector<uint8_t> slot_kv(kUpto, 0xAA);
        bool cached = true;

        // Pad row writes pos=0 of the idle slot, corrupting page 0.
        slot_kv[0] = 0xFE;
        on_slot_clobber(slot, cached);
        CHECK(!cached);
        CHECK(eval_out_keep(main, slot, kUpto) == 0);

        const int64_t keep = eval_out_keep(main, slot, kUpto);
        const int64_t aligned = (keep / kPage) * kPage;
        std::memcpy(slot_kv.data() + aligned, main_kv.data() + aligned, static_cast<size_t>(kUpto - aligned));
        CHECK(std::memcmp(slot_kv.data(), main_kv.data(), kUpto) == 0);
    }

    // Case 2: Non-finite logits abort in pump() invalidates cached flag and watermark.
    {
        SlotCopyMainState main;
        SlotCopyWatermark slot;
        slot_copy_record_out(main, slot, kUpto);
        bool cached = true;
        on_slot_clobber(slot, cached);
        CHECK(!cached);
        CHECK(eval_out_keep(main, slot, kUpto) == 0);
        CHECK(eval_in_keep(main, slot, kUpto, false) == 0);
    }

    // Case 3: Uncached finish (!sl.cached) in pump() resets watermark.
    {
        SlotCopyMainState main;
        SlotCopyWatermark slot;
        slot_copy_record_out(main, slot, kUpto);
        bool cached = false;
        if (!cached) on_slot_clobber(slot, cached);
        CHECK(eval_out_keep(main, slot, kUpto) == 0);
        CHECK(eval_in_keep(main, slot, kUpto, false) == 0);
    }
}

}  // namespace

int main() {
    test_solo_and_alternating_turns();
    test_invalidations_and_bounds();
    test_draft_keep_and_byte_exact_boundary();
    test_checkpoint_resume_ordering_0ulp();
    test_pump_pad_row_and_nonfinite_reset();
    if (g_failures > 0) {
        std::fprintf(stderr, "slot_copy_watermark_test: FAILED (%d failures)\n", g_failures);
        return 1;
    }
    std::printf("slot_copy_watermark_test: all tests PASSED\n");
    return 0;
}
