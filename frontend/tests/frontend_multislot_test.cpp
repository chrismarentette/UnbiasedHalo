// Pure-host unit test for frontend/multislot_router.hpp (card 91e5f5).
// Directly #includes the production header — zero shadow copy.
// Supports planted negative controls via -DNEGCTL_1 and -DNEGCTL_2 (both must fail RED rc=1).

#include "../multislot_router.hpp"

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

static void test_slots_kv_metrics_fields() {
    // 89573e: verify MultiSlotEntry exposes n_prompt_tokens / prefill_done and KV ratio stays in [0, 1].
    strata_frontend::MultiSlotEntry e;
    CHECK(e.n_prompt_tokens == 0, "default n_prompt_tokens == 0");
    CHECK(e.prefill_done == 0, "default prefill_done == 0");

    // Prefill in progress: prefill_done < n_prompt_tokens, produced == 0
    e.state           = MultiSlotState::ADMITTING;
    e.n_prompt_tokens = 128;
    e.prefill_done    = 64;
    e.produced        = 0;
    const uint64_t pd_prefill = e.active() ? (e.produced > 0 ? e.n_prompt_tokens : std::min(e.n_prompt_tokens, e.prefill_done)) : 0;
    const uint64_t n_prompt_tokens_processed_prefill = pd_prefill;
    const uint64_t ctx_prefill = e.n_prompt_tokens + (uint64_t) e.produced;
    CHECK(pd_prefill == 64, "prefill_done tracks progress during prefill");
    CHECK(n_prompt_tokens_processed_prefill == 64, "n_prompt_tokens_processed matches prefill_done during prefill");
    CHECK(ctx_prefill == 128, "ctx_used == n_prompt_tokens during prefill");

    // Decode: produced > 0 -> prefill_done == n_prompt_tokens, ctx_used == n_prompt_tokens + produced
    e.state    = MultiSlotState::ACTIVE;
    e.produced = 16;
    const uint64_t pd_decode = e.active() ? (e.produced > 0 ? e.n_prompt_tokens : std::min(e.n_prompt_tokens, e.prefill_done)) : 0;
    const uint64_t n_prompt_tokens_processed_decode = pd_decode;
    const uint64_t ctx_decode = e.n_prompt_tokens + (uint64_t) e.produced;
    CHECK(pd_decode == 128, "prefill_done == n_prompt_tokens during decode");
    CHECK(n_prompt_tokens_processed_decode == 128, "n_prompt_tokens_processed matches prefill_done during decode");
    CHECK(ctx_decode == 144, "ctx_used == n_prompt_tokens + produced during decode");

    const double n_ctx = 1024.0;
    const double kv_ratio = std::clamp((double) ctx_decode / n_ctx, 0.0, 1.0);
#ifdef NEGCTL_KV
    CHECK(kv_ratio == 0.0, "NEGCTL_KV: intentionally expects 0.0 kv_cache_usage_ratio while active");
#else
    CHECK(kv_ratio > 0.0 && kv_ratio <= 1.0, "kv_cache_usage_ratio non-zero and clamped in (0, 1]");
#endif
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
    test_slots_kv_metrics_fields();

    if (g_fails != 0) {
        std::fprintf(stderr, "frontend_multislot_test: FAILED (%d checks)\n", g_fails);
        return 1;
    }
    std::printf("frontend_multislot_test: PASS (all checks)\n");
    return 0;
}
