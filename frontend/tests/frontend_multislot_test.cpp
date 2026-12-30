// Pure-host unit test for frontend/multislot_router.hpp (card 91e5f5).
// Directly #includes the production header — zero shadow copy.
// Supports planted negative controls (all must compile cleanly and fail RED rc=1):
//   -DNEGCTL_1, -DNEGCTL_2, -DNEGCTL_PREFIX_FIFO, -DNEGCTL_BDONE_STATS (legacy)
//   -DNEGCTL_IGNORE_PREFIX_AFFINITY (header ignores prefix longest-match affinity)
//   -DNEGCTL_PREFIX_NO_EXACT       (header matches length/hash only, not exact tokens)
//   -DNEGCTL_RELEASE_CORRUPT       (header drops cached prefix on release/cancel)

#include "../multislot_router.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using strata_frontend::MultiSlotEvent;
using strata_frontend::MultiSlotEventKind;
using strata_frontend::MultiSlotRouter;
using strata_frontend::MultiSlotState;

static int g_fails = 0;

#define CHECK(cond, msg)                                                                 \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));       \
            ++g_fails;                                                                   \
        }                                                                                \
    } while (0)

static void test_admission_and_slots_accounting() {
    MultiSlotRouter r(4);
    CHECK(r.enabled(), "capacity=4 must enable multi-slot router");
    CHECK(r.capacity() == 4, "capacity must be 4");
    CHECK(r.active_count() == 0, "initially 0 active slots");
    CHECK(!r.any_active(), "initially no active slots");

    CHECK(r.find_free_slot() == 0, "first free slot must be 0");
    CHECK(r.try_admit(0, 100, 64), "admit slot 0");
    CHECK(r.try_admit(1, 101, 64), "admit slot 1");
    CHECK(r.try_admit(2, 102, 64), "admit slot 2");
    CHECK(r.try_admit(3, 103, 64), "admit slot 3");
    CHECK(r.active_count() == 4, "4 active slots after admitting 0..3");
    CHECK(r.find_free_slot() == -1, "no free slot when full");

    // Double-admit on an already active slot must be rejected.
#ifdef NEGCTL_1
    CHECK(r.try_admit(1, 999, 64), "NEGCTL_1: intentionally expects double-admit to succeed");
#else
    CHECK(!r.try_admit(1, 999, 64), "double-admit on active slot 1 must fail");
#endif

    CHECK(r.find_slot_by_task(102) == 2, "find_slot_by_task(102) == 2");
    CHECK(r.find_slot_by_task(999) == -1, "unknown task returns -1");

    r.release(1);
    CHECK(r.active_count() == 3, "active_count == 3 after releasing slot 1");
    CHECK(r.find_free_slot() == 1, "re-opened free slot must be 1");
    CHECK(r.try_admit(1, 104, 32), "re-admit slot 1");
    CHECK(r.active_count() == 4, "active_count == 4 after re-admit");
}

static void test_badm_refusal_and_confirm() {
    MultiSlotRouter r(2);
    CHECK(r.try_admit(0, 200, 16), "admit slot 0");
    CHECK(r.get(0)->state == MultiSlotState::ADMITTING, "slot 0 starts ADMITTING");

    MultiSlotEvent ev_refuse = r.route_line("BADM 0 0");
    CHECK(ev_refuse.kind == MultiSlotEventKind::ADM_REFUSED, "BADM 0 0 -> ADM_REFUSED");
    CHECK(ev_refuse.slot == 0, "BADM 0 0 slot == 0");
#ifdef NEGCTL_2
    CHECK(r.active_count() == 1, "NEGCTL_2: intentionally expects refused slot to stay active");
#else
    CHECK(r.active_count() == 0, "BADM 0 0 must release slot back to FREE");
#endif
    CHECK(r.get(0)->state == MultiSlotState::FREE, "slot 0 is FREE after refusal");

    CHECK(r.try_admit(0, 201, 16), "re-admit slot 0 after refusal");
    MultiSlotEvent ev_ok = r.route_line("BADM 0 1");
    CHECK(ev_ok.kind == MultiSlotEventKind::ADM_OK, "BADM 0 1 -> ADM_OK");
    CHECK(r.get(0)->state == MultiSlotState::ACTIVE, "slot 0 transitions to ACTIVE");
}

static void test_multiplexed_bt_bdone_and_0ulp_identity() {
    MultiSlotRouter r(3);
    CHECK(r.try_admit(0, 300, 8), "admit slot 0");
    CHECK(r.try_admit(2, 302, 8), "admit slot 2");
    r.route_line("BADM 0 1");
    r.route_line("BADM 2 1");

    // Interleaved token stream: integer token IDs must route verbatim (0-ULP identity).
    const std::vector<int32_t> expected0 = { 42, 1337, 99999 };
    const std::vector<int32_t> expected2 = { 7, 888 };
    std::vector<int32_t> got0, got2;

    const char * lines[] = {
        "BT 0 42",
        "BT 2 7",
        "BT 0 1337",
        "BT 2 888",
        "BT 0 99999",
        "BDONE 2 2 stop 12.5",
        "BDONE 0 3 length 19.0",
    };
    for (const char * ln : lines) {
        MultiSlotEvent ev = r.route_line(ln);
        if (ev.kind == MultiSlotEventKind::TOKEN) {
            if (ev.slot == 0) got0.push_back(ev.token);
            else if (ev.slot == 2) got2.push_back(ev.token);
        } else if (ev.kind == MultiSlotEventKind::DONE) {
            if (ev.slot == 2) {
                CHECK(ev.produced == 2, "slot 2 BDONE produced == 2");
                CHECK(ev.finish == "stop", "slot 2 finish == stop");
            } else if (ev.slot == 0) {
                CHECK(ev.produced == 3, "slot 0 BDONE produced == 3");
                CHECK(ev.finish == "length", "slot 0 finish == length");
            }
        }
    }

    CHECK(got0 == expected0, "slot 0 token sequence must be bit-exact");
    CHECK(got2 == expected2, "slot 2 token sequence must be bit-exact");
    CHECK(r.active_count() == 0, "all slots free after BDONE");
}

static void test_bstop_and_formatters() {
    MultiSlotRouter r(2);
    CHECK(r.try_admit(1, 401, 32), "admit slot 1");
    r.route_line("BADM 1 1");

    const std::string bstop = MultiSlotRouter::format_bstop(1);
    CHECK(bstop == "BSTOP 1\n", "format_bstop(1) exact wire format");
    CHECK(r.mark_stop_sent(1), "mark_stop_sent(1) succeeds");
    CHECK(r.get(1)->state == MultiSlotState::STOPPING, "slot 1 enters STOPPING");
    CHECK(r.get(1)->stop_sent, "slot 1 stop_sent flag set");

    MultiSlotEvent done = r.route_line("BDONE 1 0 cancel 3.1");
    CHECK(done.kind == MultiSlotEventKind::DONE, "BDONE cancel parsed");
    CHECK(done.finish == "cancel", "finish == cancel");
    CHECK(r.active_count() == 0, "slot 1 released after cancel");

    const std::vector<int32_t> ids = { 1, 2, 3 };
    CHECK(MultiSlotRouter::format_bgen(2, "GEN 64 temp=0.0", ids) == "BGEN 2 64 temp=0.0 1,2,3\n",
          "format_bgen for GEN header");
    CHECK(MultiSlotRouter::format_bgen(0, "GENI 32 img.bin", ids) == "BGENI 0 32 img.bin 1,2,3\n",
          "format_bgen for GENI header");
}

static void test_badm_refused_during_stopping() {
    MultiSlotRouter r(2);
    CHECK(r.try_admit(0, 500, 16), "admit slot 0 for stopping refusal test");
    CHECK(r.mark_stop_sent(0), "mark_stop_sent(0) while ADMITTING");
    CHECK(r.get(0)->state == MultiSlotState::STOPPING, "slot 0 is STOPPING");

    MultiSlotEvent ev = r.route_line("BADM 0 0");
    CHECK(ev.kind == MultiSlotEventKind::ADM_REFUSED, "BADM 0 0 during STOPPING -> ADM_REFUSED");
    CHECK(r.active_count() == 0, "BADM 0 0 during STOPPING must release slot without leak");
    CHECK(r.get(0)->state == MultiSlotState::FREE, "slot 0 is FREE after BADM 0 during STOPPING");
    CHECK(!r.get(0)->stop_sent, "stop_sent cleared after release");
}

static void test_record_token_includes_token0() {
    MultiSlotRouter r(2);
    CHECK(r.try_admit(0, 600, 16), "admit slot 0 for record_token test");
    r.record_token(0); // token 0 from T line
    CHECK(r.get(0)->produced == 1, "produced == 1 after token 0");
    r.route_line("BADM 0 1");
    r.route_line("BT 0 42");
    CHECK(r.get(0)->produced == 2, "produced == 2 after token 0 + BT");
    r.route_line("BDONE 0 2 stop 5.0");
    CHECK(r.active_count() == 0, "slot 0 released after BDONE");
}

static void test_badm_ok_preserves_stop_sent() {
    MultiSlotRouter r(2);
    CHECK(r.try_admit(0, 700, 16), "admit slot 0 for BADM 1 stop_sent test");
    CHECK(r.mark_stop_sent(0), "mark_stop_sent(0) during prefill");
    MultiSlotEvent ev = r.route_line("BADM 0 1");
    CHECK(ev.kind == MultiSlotEventKind::ADM_OK, "BADM 0 1 -> ADM_OK");
    CHECK(r.get(0)->stop_sent, "stop_sent stays true on BADM 1 so frontend can re-send BSTOP");
    r.route_line("BDONE 0 1 cancel 1.0");
    CHECK(r.active_count() == 0, "slot 0 released after BDONE cancel");
}

static void test_longest_prefix_slot_routing() {
    MultiSlotRouter r(3);

    // (b) Empty / cold-start prompts preserve exact FIFO lowest-index tie-breaker (0..cap-1).
    const std::vector<int32_t> p_empty;
    const std::vector<int32_t> p_a = { 10, 20, 30, 40 };
    const std::vector<int32_t> p_b = { 10, 20, 99, 100, 101 };
    const std::vector<int32_t> p_nomatch = { 777, 888 };

    CHECK(r.select_free_slot_for_prompt(p_empty) == 0, "empty prompt picks lowest free slot 0");
    CHECK(r.select_free_slot_for_prompt(p_a) == 0, "cold start picks lowest free slot 0");

    // Seed slot 0 with [10, 20, 30, 40] and slot 1 with [10, 20, 99, 100, 101].
    r.record_prompt_prefix(0, p_a);
    r.record_prompt_prefix(1, p_b);

    // (a) Free slot 1 has longer matching prefix (4 tokens) vs slot 0 (2 tokens).
    const std::vector<int32_t> q_b = { 10, 20, 99, 100, 555 };
#ifdef NEGCTL_PREFIX_FIFO
    const int picked_b = r.find_free_slot();
#else
    const int picked_b = r.select_free_slot_for_prompt(q_b);
#endif
    CHECK(picked_b == 1, "free slot 1 with longer matching prefix must beat free slot 0");

    // (b) Ties and non-matching prompts preserve exact FIFO lowest-index (0).
    const std::vector<int32_t> q_tie = { 10, 20, 500 }; // LCP=2 on both slot 0 and slot 1
    CHECK(r.select_free_slot_for_prompt(q_tie) == 0, "equal LCP tie must pick lowest free slot 0");
    CHECK(r.select_free_slot_for_prompt(p_nomatch) == 0, "0-token match must pick lowest free slot 0");
    CHECK(r.select_free_slot_for_prompt(p_empty) == 0, "empty prompt must pick lowest free slot 0");

    // (c) Busy slot with longer prefix is NEVER picked over a free slot.
    CHECK(r.try_admit(1, 801, 16), "admit slot 1");
    CHECK(r.select_free_slot_for_prompt(q_b) == 0, "busy slot 1 must never be picked over free slot 0");
    r.release(1);

    // (d) reset() clears cached prefix history.
    r.reset(3);
    CHECK(r.select_free_slot_for_prompt(q_b) == 0, "reset() must clear cached prefix history");
}

static void test_bdone_mtp_stats_and_2slot_overlap() {
    // 7-field BDONE carries drafts_accepted, drafts_offered, verify_steps.
    MultiSlotEvent ev7 = MultiSlotRouter::parse_line("BDONE 1 12 stop 45.6 7 9 4");
    CHECK(ev7.kind == MultiSlotEventKind::DONE, "7-field BDONE parsed");
    CHECK(ev7.slot == 1 && ev7.produced == 12 && ev7.finish == "stop", "7-field BDONE core fields");
#ifdef NEGCTL_BDONE_STATS
    CHECK(ev7.draft_accepted == 0 && ev7.draft_offered == 0 && ev7.verify_steps == 0,
          "NEGCTL_BDONE_STATS: intentionally expects zeroed MTP stats");
#else
    CHECK(ev7.draft_accepted == 7, "7-field BDONE draft_accepted == 7");
    CHECK(ev7.draft_offered == 9, "7-field BDONE draft_offered == 9");
    CHECK(ev7.verify_steps == 4, "7-field BDONE verify_steps == 4");
    CHECK(ev7.has_verify_steps, "7-field BDONE sets has_verify_steps");
#endif

    // 6-field BDONE parses drafts_accepted/drafts_offered without verify_steps.
    MultiSlotEvent ev6 = MultiSlotRouter::parse_line("BDONE 0 8 length 22.0 3 5");
    CHECK(ev6.kind == MultiSlotEventKind::DONE, "6-field BDONE parsed");
    CHECK(ev6.draft_accepted == 3 && ev6.draft_offered == 5, "6-field BDONE draft counts");
    CHECK(!ev6.has_verify_steps && ev6.verify_steps == 0, "6-field BDONE omits verify_steps");

    // 4-field legacy BDONE stays backwards-compatible with zeroed MTP fields.
    MultiSlotEvent ev4 = MultiSlotRouter::parse_line("BDONE 0 5 stop 10.0");
    CHECK(ev4.kind == MultiSlotEventKind::DONE, "4-field BDONE parsed");
    CHECK(ev4.draft_accepted == 0 && ev4.draft_offered == 0, "4-field BDONE zero drafts");
    CHECK(!ev4.has_verify_steps && ev4.verify_steps == 0, "4-field BDONE has_verify_steps == false");

    // 2-slot QFN overlap: once slot 0 receives BADM 0 1, a concurrent request must pick slot 1
    // (try_admit never serializes slot 1 behind an ACTIVE slot 0).
    MultiSlotRouter r(2);
    const std::vector<int32_t> p0 = { 1, 2, 3 };
    const std::vector<int32_t> p1 = { 4, 5, 6 };
    CHECK(r.select_free_slot_for_prompt(p0) == 0, "first request selects slot 0");
    CHECK(r.try_admit(0, 900, 16), "admit slot 0");
    r.record_prompt_prefix(0, p0);
    CHECK(r.route_line("BADM 0 1").kind == MultiSlotEventKind::ADM_OK, "BADM 0 1 activates slot 0");
    CHECK(r.select_free_slot_for_prompt(p1) == 1, "concurrent request selects slot 1 while slot 0 ACTIVE");
    CHECK(r.try_admit(1, 901, 16), "admit slot 1 concurrently with ACTIVE slot 0");
    CHECK(r.active_count() == 2, "both slots active concurrently");
    CHECK(r.route_line("BADM 1 1").kind == MultiSlotEventKind::ADM_OK, "BADM 1 1 activates slot 1");
    CHECK(r.route_line("BDONE 0 6 stop 12.0 3 4 2").has_verify_steps, "slot 0 BDONE 7-field");
    CHECK(r.route_line("BDONE 1 5 length 11.0 2 3 2").has_verify_steps, "slot 1 BDONE 7-field");
    CHECK(r.active_count() == 0, "both slots freed after BDONE");
}

static void test_slots_kv_metrics_lifecycle() {
    // 89573e R3: exercise the REAL MultiSlotRouter lifecycle end-to-end:
    // admit -> RESUME -> PP progress (clamped + monotonic) -> BADM -> decode -> release/reset
    // and verify aggregate /metrics kv_cache_usage_ratio uses (n_ctx * capacity) denominator.
    constexpr int64_t kNCtx = 1024;
    MultiSlotRouter r(2);
    CHECK(r.capacity() == 2, "capacity == 2");
    CHECK(r.get(0)->n_prompt_tokens == 0 && r.get(0)->prefill_done == 0, "default slot 0 zeroed");
    CHECK(r.get(1)->n_prompt_tokens == 0 && r.get(1)->prefill_done == 0, "default slot 1 zeroed");
    CHECK(r.kv_used_tokens() == 0, "idle kv_used == 0");
    CHECK(r.kv_cache_usage_ratio(kNCtx) == 0.0, "idle kv_ratio == 0.0");

    // 1. Admit slot 0 with 128 prompt tokens.
    CHECK(r.try_admit(0, 1001, 32, 128), "admit slot 0 with n_prompt_tokens=128");
    CHECK(r.get(0)->n_prompt_tokens == 128, "slot 0 n_prompt_tokens set on admit");
    CHECK(r.get(0)->prefill_done == 0, "slot 0 prefill_done starts at 0 on admit");
    CHECK(r.kv_used_tokens() == 128, "kv_used includes admitted prompt KV");
    CHECK(std::abs(r.kv_cache_usage_ratio(kNCtx) - (128.0 / 2048.0)) < 1e-9,
          "single active slot uses n_ctx * capacity (2048) denominator");

    // 2. RESUME (cached=32) -> prefill_done advances to 32.
    r.record_prefill_progress(0, 32);
    CHECK(r.get(0)->prefill_done == 32, "RESUME updates prefill_done to 32");

    // 3. PP progress (64), non-monotonic regression (48), and clamp (> n_prompt_tokens).
    r.record_prefill_progress(0, 64);
    CHECK(r.get(0)->prefill_done == 64, "PP progress updates prefill_done to 64");
    r.record_prefill_progress(0, 48);
    CHECK(r.get(0)->prefill_done == 64, "PP progress is monotonic");
    r.record_prefill_progress(0, 500);
    CHECK(r.get(0)->prefill_done == 128, "PP progress clamped <= n_prompt_tokens");

    // 4. BADM 0 1 completes handoff (and forces prefill_done == n_prompt_tokens on a partial slot).
    CHECK(r.route_line("BADM 0 1").kind == MultiSlotEventKind::ADM_OK, "BADM 0 1 -> ADM_OK");
    CHECK(r.get(0)->state == MultiSlotState::ACTIVE, "slot 0 ACTIVE after BADM 0 1");
    CHECK(r.get(0)->prefill_done == 128, "slot 0 prefill_done == n_prompt_tokens after BADM 0 1");

    // Admit slot 1 with 256 prompt tokens, partial PP=100, then BADM 1 1 -> prefill_done snaps to 256.
    CHECK(r.try_admit(1, 1002, 64, 256), "admit slot 1 with n_prompt_tokens=256");
    r.record_prefill_progress(1, 100);
    CHECK(r.get(1)->prefill_done == 100, "slot 1 partial PP == 100");
    CHECK(r.route_line("BADM 1 1").kind == MultiSlotEventKind::ADM_OK, "BADM 1 1 -> ADM_OK");
    CHECK(r.get(1)->prefill_done == 256, "BADM 1 1 sets prefill_done = n_prompt_tokens");

    // 5. Decode tokens on both slots (16 on slot 0, 32 on slot 1) and verify denominator = n_ctx * capacity.
    for (int i = 0; i < 16; ++i) {
        r.route_line("BT 0 42");
    }
    for (int i = 0; i < 32; ++i) {
        r.route_line("BT 1 77");
    }
    CHECK(r.get(0)->produced == 16 && r.get(1)->produced == 32, "decode produced counts");
    const uint64_t expected_kv = (128 + 16) + (256 + 32); // 432
    CHECK(r.kv_used_tokens() == expected_kv, "aggregate kv_used == 432");
    const double expected_ratio = static_cast<double>(expected_kv) / static_cast<double>(kNCtx * 2); // 0.2109375
    CHECK(std::abs(r.kv_cache_usage_ratio(kNCtx) - expected_ratio) < 1e-9,
          "multi-slot kv_cache_usage_ratio divides by n_ctx * capacity");

    // Edge cases: n_ctx==0, capacity==0, kv_used==0 -> 0.0; overflow clamps to 1.0.
    CHECK(strata_frontend::compute_kv_cache_usage_ratio(128, 0, 2) == 0.0, "n_ctx == 0 -> 0.0");
    CHECK(strata_frontend::compute_kv_cache_usage_ratio(128, kNCtx, 0) == 0.0, "capacity == 0 -> 0.0");
    CHECK(strata_frontend::compute_kv_cache_usage_ratio(0, kNCtx, 2) == 0.0, "kv_used == 0 -> 0.0");
    CHECK(strata_frontend::compute_kv_cache_usage_ratio(99999, kNCtx, 2) == 1.0, "ratio clamped <= 1.0");

    // 6. BDONE releases slot and resets BOTH n_prompt_tokens and prefill_done to 0.
    CHECK(r.route_line("BDONE 0 16 stop 10.0").kind == MultiSlotEventKind::DONE, "BDONE slot 0");
    CHECK(r.get(0)->state == MultiSlotState::FREE, "slot 0 FREE after BDONE");
    CHECK(r.get(0)->n_prompt_tokens == 0 && r.get(0)->prefill_done == 0 && r.get(0)->produced == 0,
          "slot 0 prompt/prefill/produced reset to 0 on BDONE");
    CHECK(r.kv_used_tokens() == (256 + 32), "kv_used drops slot 0 after BDONE");

    CHECK(r.route_line("BDONE 1 32 stop 12.0").kind == MultiSlotEventKind::DONE, "BDONE slot 1");
    CHECK(r.get(1)->n_prompt_tokens == 0 && r.get(1)->prefill_done == 0 && r.get(1)->produced == 0,
          "slot 1 prompt/prefill/produced reset to 0 on BDONE");
    CHECK(r.kv_cache_usage_ratio(kNCtx) == 0.0, "kv_ratio returns to 0.0 when all slots idle");

    // 7. BADM 0 (refusal), mark_prefill_done, release(), and reset() all maintain clean state.
    CHECK(r.try_admit(0, 1003, 16, 64), "admit slot 0 for BADM refusal");
    r.record_prefill_progress(0, 20);
    CHECK(r.route_line("BADM 0 0").kind == MultiSlotEventKind::ADM_REFUSED, "BADM 0 0 refused");
    CHECK(r.get(0)->n_prompt_tokens == 0 && r.get(0)->prefill_done == 0,
          "BADM 0 0 resets n_prompt_tokens and prefill_done");

    CHECK(r.try_admit(0, 1004, 16, 80), "admit slot 0 for mark_prefill_done");
    r.record_prefill_progress(0, 10);
    r.mark_prefill_done(0);
    CHECK(r.get(0)->prefill_done == 80, "mark_prefill_done snaps prefill_done to n_prompt_tokens");
    r.release(0);
    CHECK(r.get(0)->n_prompt_tokens == 0 && r.get(0)->prefill_done == 0,
          "release() resets n_prompt_tokens and prefill_done");

    CHECK(r.try_admit(1, 1005, 16, 96), "admit slot 1 for reset()");
    r.record_prefill_progress(1, 48);
    r.reset(2);
    CHECK(r.get(1)->n_prompt_tokens == 0 && r.get(1)->prefill_done == 0,
          "reset() clears n_prompt_tokens and prefill_done");
}

static void test_shared_prefix_metadata_and_donor_routing() {
    MultiSlotRouter r(3);
    std::vector<int32_t> big;
    big.reserve(800);
    for (int i = 0; i < 800; ++i) {
        big.push_back(1000 + i);
    }

    CHECK(r.try_admit(0, 1100, 64, (uint64_t) big.size()), "admit slot 0 for prefix metadata");
    r.record_prompt_prefix(0, big);

    CHECK(r.prefix_len(0) == 512, "prefix metadata bounded to first 512 tokens");
    CHECK(r.prefix_hash(0) != 0, "recorded prefix hash is nonzero");
    const auto * meta0 = r.shared_prefix(0);
    CHECK(meta0 != nullptr && meta0->valid(), "slot 0 shared prefix metadata valid");
    CHECK(meta0->prefix_tokens.size() == 512, "slot 0 prefix_tokens bounded to 512");
    CHECK(meta0->prefix_tokens.front() == 1000 && meta0->prefix_tokens.back() == 1511,
          "prefix_tokens retain exact first 512 IDs");

    // Deterministic hash: same first 512 tokens in another router gives byte-identical tag.
    MultiSlotRouter r_hash(2);
    CHECK(r_hash.try_admit(0, 1, 8, (uint64_t) big.size()), "admit r_hash slot 0");
    r_hash.record_prompt_prefix(0, big);
    CHECK(r_hash.prefix_hash(0) == r.prefix_hash(0), "prefix_hash is deterministic");
    std::vector<int32_t> flipped = big;
    flipped[0] += 1;
    r_hash.record_prompt_prefix(0, flipped);
    CHECK(r_hash.prefix_hash(0) != r.prefix_hash(0), "prefix_hash changes when retained prefix changes");

    // Active sibling sharing the prefix: admission picks free slot 1, tags active donor 0.
    CHECK(r.route_line("BADM 0 1").kind == MultiSlotEventKind::ADM_OK, "slot 0 ACTIVE");
    const strata_frontend::SlotSelection sel = r.pick_slot_for_tokens(big);
    CHECK(sel.slot == 1, "identical-prefix sibling selects free slot 1");
    CHECK(sel.cached_prefix_len == 0, "empty free slot has no own cached prefix");
    CHECK(sel.uncached_prompt_tokens == 800, "uncached estimate = full prompt for empty free slot");
    CHECK(sel.active_donor_slot == 0, "active sibling donor slot 0 tagged");
    CHECK(sel.active_donor_prefix_len == 512, "active sibling donor prefix length = bounded 512");

    const strata_frontend::PrefixDonorMatch donor = r.find_prefix_donor(big);
    CHECK(donor.slot == 0 && donor.matched_prefix_len == 512 && donor.active,
          "find_prefix_donor sees active sibling 0 with exact 512-token match");
    CHECK(donor.prefix_hash == r.prefix_hash(0), "donor match carries donor prefix hash");

    CHECK(r.try_admit(sel.slot, 1101, 64, (uint64_t) big.size()), "admit sibling slot 1");
    r.record_prompt_prefix(sel.slot, big);
    CHECK(r.donor_slot(1) == 0, "admitted slot 1 tags active donor slot 0");
    CHECK(r.donor_prefix_len(1) == 512, "admitted slot 1 donor prefix length 512");

    // Free slot reuse picks the free slot with longest matching prefix and estimates uncached tokens.
    MultiSlotRouter r_free(3);
    const std::vector<int32_t> p_short = { 1, 2, 3, 4 };
    const std::vector<int32_t> p_long  = { 1, 2, 3, 4, 5, 6, 7, 8, 9 };
    const std::vector<int32_t> q       = { 1, 2, 3, 4, 5, 6, 7, 8, 99 };
    r_free.record_prompt_prefix(0, p_short);
    r_free.record_prompt_prefix(1, p_long);
    const auto sel_free = r_free.pick_slot_for_tokens(q);
    CHECK(sel_free.slot == 1, "free slot 1 with 8-token prefix beats free slot 0 with 4");
    CHECK(sel_free.cached_prefix_len == 8, "selected free slot reports exact cached prefix 8");
    CHECK(sel_free.uncached_prompt_tokens == 1, "uncached estimate = 9 - 8 = 1");
    CHECK(sel_free.active_donor_slot == -1, "no active donor when all slots are free");
    CHECK(r_free.estimate_uncached_prompt_tokens(0, q.data(), q.size()) == 5, "slot 0 uncached = 9-4=5");
    CHECK(r_free.estimate_uncached_prompt_tokens(1, q.data(), q.size()) == 1, "slot 1 uncached = 9-8=1");
    CHECK(r_free.estimate_uncached_prompt_tokens(2, q.data(), q.size()) == 9, "empty slot 2 uncached = 9");
    const auto d_free = r_free.find_prefix_donor(q);
    CHECK(d_free.slot == 1 && d_free.matched_prefix_len == 8 && !d_free.active,
          "find_prefix_donor prefers longest exact free-slot match");

    // Equal-length match: FREE donor preferred over active sibling.
    MultiSlotRouter r_tie(3);
    r_tie.record_prompt_prefix(0, p_long);
    CHECK(r_tie.try_admit(1, 1200, 8, 9), "admit tie router slot 1");
    r_tie.record_prompt_prefix(1, p_long);
    const auto d_tie = r_tie.find_prefix_donor(q);
    CHECK(d_tie.slot == 0 && !d_tie.active && d_tie.matched_prefix_len == 8,
          "equal-length free donor beats active sibling");
}

static void test_diverging_prefix_no_false_donor() {
    MultiSlotRouter r(3);
    const std::vector<int32_t> p    = { 10, 20, 30, 40, 50 };
    const std::vector<int32_t> near = { 10, 20, 99, 40, 50 }; // exact LCP=2, not 5
    const std::vector<int32_t> none = { 777, 888, 999 };
    CHECK(r.try_admit(0, 1300, 32, 5), "admit slot 0");
    r.record_prompt_prefix(0, p);
    CHECK(r.route_line("BADM 0 1").kind == MultiSlotEventKind::ADM_OK, "slot 0 active");

    const auto d_near = r.find_prefix_donor(near);
    CHECK(d_near.slot == 0 && d_near.active && d_near.matched_prefix_len == 2,
          "diverging prefix donor exact LCP stops at first mismatch (2 not 5)");
    const auto sel_near = r.pick_slot_for_tokens(near);
    CHECK(sel_near.slot == 1, "near-prefix request falls back to free slot 1");
    CHECK(sel_near.active_donor_slot == 0 && sel_near.active_donor_prefix_len == 2,
          "near-prefix active donor metadata carries exact 2-token LCP");

    const auto d_none = r.find_prefix_donor(none);
    CHECK(d_none.slot == -1 && d_none.matched_prefix_len == 0 && !d_none.active,
          "diverging prompt has zero false donor match");
    const auto sel_none = r.pick_slot_for_tokens(none);
    CHECK(sel_none.slot == 1, "diverging prompt uses standard lowest-free slot admission");
    CHECK(sel_none.active_donor_slot == -1 && sel_none.active_donor_prefix_len == 0,
          "diverging prompt carries zero active donor metadata");
    CHECK(r.try_admit(1, 1301, 32, 3), "admit diverging prompt on slot 1");
    r.record_prompt_prefix(1, none);
    CHECK(r.donor_slot(1) == -1 && r.donor_prefix_len(1) == 0, "no donor tag on diverging slot");
}

static void test_solo_mode_prefix_untouched() {
    MultiSlotRouter r(1);
    const std::vector<int32_t> p = { 1, 2, 3, 4, 5 };
    const std::vector<int32_t> q = { 1, 2, 3, 4, 99 };
    CHECK(!r.enabled() && r.capacity() == 1, "capacity 1 solo router disabled");
    CHECK(r.select_free_slot_for_prompt(p) == 0, "solo select ignores prompt");
    r.record_prompt_prefix(0, p);
    CHECK(r.prefix_len(0) == 0 && r.prefix_hash(0) == 0 && r.donor_slot(0) == -1,
          "solo mode stores zero prefix metadata");
    const auto sel = r.pick_slot_for_tokens(q);
    CHECK(sel.slot == 0, "solo pick returns slot 0");
    CHECK(sel.cached_prefix_len == 0 && sel.uncached_prompt_tokens == q.size(),
          "solo pick does not consult prefix metadata");
    CHECK(sel.active_donor_slot == -1, "solo pick has no donor");
    CHECK(r.find_prefix_donor(p).slot == -1, "solo find_prefix_donor none");
    CHECK(r.estimate_uncached_prompt_tokens(0, q.data(), q.size()) == q.size(),
          "solo uncached full prompt");
    CHECK(r.try_admit(0, 1400, 16, 5), "solo admit slot 0");
    r.route_line("BADM 0 1");
    const auto sel2 = r.pick_slot_for_tokens(p);
    CHECK(sel2.slot == -1, "solo active returns -1 like find_free_slot");
}

static void test_release_preserves_prefix_and_clears_donor() {
    MultiSlotRouter r(3);
    const std::vector<int32_t> p = { 100, 101, 102, 103, 104, 105, 106, 107 };
    CHECK(r.try_admit(0, 1500, 64, (uint64_t) p.size()), "admit slot 0");
    r.record_prompt_prefix(0, p);
    CHECK(r.route_line("BADM 0 1").kind == MultiSlotEventKind::ADM_OK, "slot 0 active");
    const auto sel = r.pick_slot_for_tokens(p);
    CHECK(sel.slot == 1, "sibling selects free slot 1");
    CHECK(r.try_admit(1, 1501, 64, (uint64_t) p.size()), "admit slot 1");
    r.record_prompt_prefix(1, p);
    CHECK(r.donor_slot(1) == 0 && r.donor_prefix_len(1) == p.size(),
          "slot 1 tagged donor slot 0 before release");

    CHECK(r.route_line("BDONE 0 8 stop 10.0").kind == MultiSlotEventKind::DONE, "finish slot 0");
    CHECK(r.prefix_len(0) == p.size() && r.prefix_hash(0) != 0, "release preserves slot prefix cache");
    CHECK(r.donor_slot(0) == -1 && r.donor_prefix_len(0) == 0, "released slot own donor tag cleared");
    CHECK(r.donor_slot(1) == -1 && r.donor_prefix_len(1) == 0,
          "stale donor reference cleared on sibling");

    const auto sel_reuse = r.pick_slot_for_tokens(p);
    CHECK(sel_reuse.slot == 0, "new identical-prefix task reuses released slot 0 cache");
    CHECK(sel_reuse.cached_prefix_len == p.size(), "reused slot reports full cached prefix");
    CHECK(sel_reuse.uncached_prompt_tokens == 0, "reused slot has zero uncached prompt tokens");
    CHECK(sel_reuse.active_donor_slot == 1 && sel_reuse.active_donor_prefix_len == p.size(),
          "while sibling 1 still active, active donor metadata points to 1");

    // Cancel path: STOPPING -> BDONE cancel releases slot 1 but preserves its prefix metadata.
    CHECK(r.mark_stop_sent(1), "mark slot 1 stopping");
    CHECK(r.route_line("BDONE 1 0 cancel 1.0").kind == MultiSlotEventKind::DONE,
          "cancel releases slot 1");
    CHECK(r.prefix_len(1) == p.size() && r.prefix_hash(1) != 0, "cancel release preserves prefix cache");
    CHECK(r.donor_slot(0) == -1, "donor tag clean after cancel release");

    r.clear_prompt_prefix(0);
    CHECK(r.prefix_len(0) == 0 && r.prefix_hash(0) == 0 && r.donor_slot(0) == -1,
          "clear_prompt_prefix resets metadata cleanly");
}

int main() {
    test_admission_and_slots_accounting();
    test_badm_refusal_and_confirm();
    test_multiplexed_bt_bdone_and_0ulp_identity();
    test_bstop_and_formatters();
    test_badm_refused_during_stopping();
    test_record_token_includes_token0();
    test_badm_ok_preserves_stop_sent();
    test_longest_prefix_slot_routing();
    test_bdone_mtp_stats_and_2slot_overlap();
    test_slots_kv_metrics_lifecycle();
    test_shared_prefix_metadata_and_donor_routing();
    test_diverging_prefix_no_false_donor();
    test_solo_mode_prefix_untouched();
    test_release_preserves_prefix_and_clears_donor();

    if (g_fails != 0) {
        std::fprintf(stderr, "frontend_multislot_test: FAILED (%d checks)\n", g_fails);
        return 1;
    }
    std::printf("frontend_multislot_test: PASS (all checks)\n");
    return 0;
}
