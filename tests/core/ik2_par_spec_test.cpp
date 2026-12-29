// tests/core/ik2_par_spec_test.cpp - Host-only unit + parity test for strata-ik2 per-slot
// lookup + DSpark drafting under --parallel > 1 (unbiased-halo:216033).
//
// Zero CUDA/HIP/llama dependencies; tests ik2_par_spec.hpp directly alongside the real
// strata::spec::SuffixDrafter (src/spec/suffix_drafter.cpp) and MultiSlotRouter
// (frontend/multislot_router.hpp).
//
// Compile & run (both g++-15 and clang++-21):
//   g++-15 -std=c++17 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined -Iinclude -Isrc/ik2 -Ifrontend tests/core/ik2_par_spec_test.cpp src/spec/suffix_drafter.cpp -o /tmp/ik2_ps_test && /tmp/ik2_ps_test
//
// Planted negative controls (each MUST exit non-zero):
//   -DSTRATA_NEGCTL_IK2_PAR_SPEC_SKIP_DRAFT_CHECK
//   -DSTRATA_NEGCTL_IK2_PAR_SPEC_ALIAS_SLOT_KV
//   -DSTRATA_NEGCTL_IK2_PAR_SPEC_DROP_F_RNN
//   -DSTRATA_NEGCTL_IK2_PAR_SPEC_IGNORE_F_RNN_POS
//   -DSTRATA_NEGCTL_IK2_PAR_SPEC_NO_INTERLEAVE_CAP
//   -DSTRATA_NEGCTL_IK2_PAR_SPEC_ALIAS_BATCH_ROWS
//   -DSTRATA_NEGCTL_IK2_PAR_SPEC_DROP_UNPACKED
//   -DSTRATA_NEGCTL_IK2_PAR_SPEC_ALLOW_DUP_SLOT
#include "../../frontend/multislot_router.hpp"
#include "../../include/strata/spec/suffix_drafter.hpp"
#include "../../src/ik2/ik2_multislot.hpp"
#include "../../src/ik2/ik2_par_spec.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <set>
#include <string>
#include <vector>

namespace {

int g_passed = 0;
int g_failed = 0;

void check(bool cond, const char* name) {
    if (cond) {
        ++g_passed;
    } else {
        ++g_failed;
        std::fprintf(stderr, "FAIL [%s]\n", name);
    }
}

struct FakeDLayer {
    float *kc = nullptr, *vc = nullptr;
    uint16_t *kc16 = nullptr, *vc16 = nullptr;
    int cap = 0;
};

struct FakeDrafter {
    float* f_rnn = nullptr;
};

void test_draft_slice_plan_and_no_alias() {
    auto p2 = ik2::par_spec::plan_draft_global_slices(2, 4096, 8192);
    check(p2.slot_cap == 4096 && p2.reuse_base, "slice_plan_2slots_reuse_base");

    auto p4 = ik2::par_spec::plan_draft_global_slices(4, 4096, 16384);
    check(p4.slot_cap == 4096 && p4.reuse_base, "slice_plan_4slots_reuse_base");

    // Verify slices do not overlap when reused.
    const size_t s0_start = 0;
    const size_t s0_end = s0_start + (size_t) p2.slot_cap;
    const size_t s1_start = (size_t) p2.slot_cap;
    check(s1_start >= s0_end && s1_start + (size_t) p2.slot_cap <= 8192, "slice_plan_non_overlapping");

    // Smaller IK2_DRAFT_CTX than n_slots * ctx_s must allocate separate per-slot buffers.
    auto p_alloc = ik2::par_spec::plan_draft_global_slices(4, 4096, 8192);
    check(p_alloc.slot_cap == 4096 && !p_alloc.reuse_base, "slice_plan_fallback_alloc_when_small");

    // Invalid inputs return zero.
    auto p_bad = ik2::par_spec::plan_draft_global_slices(0, 4096, 8192);
    check(p_bad.slot_cap == 0 && !p_bad.reuse_base, "slice_plan_invalid_zero");
}

void test_bind_draft_slot_isolation() {
    constexpr size_t kCap = 16;
    constexpr size_t kKD = 8;
    constexpr size_t kC = 12;

    std::vector<float> kc_buf(2 * kCap * kKD, 1.0f);
    std::vector<float> vc_buf(2 * kCap * kKD, 2.0f);
    std::vector<uint16_t> kc16_buf(2 * kCap * kKD, 0x1111);
    std::vector<uint16_t> vc16_buf(2 * kCap * kKD, 0x2222);
    std::vector<float> f_rnn_buf(2 * kC, 0.0f);

    FakeDLayer s0_l{kc_buf.data(), vc_buf.data(), kc16_buf.data(), vc16_buf.data(), (int) kCap};
    FakeDLayer s1_l{kc_buf.data() + kCap * kKD, vc_buf.data() + kCap * kKD,
                    kc16_buf.data() + kCap * kKD, vc16_buf.data() + kCap * kKD, (int) kCap};
    float* s0_fr = f_rnn_buf.data();
    float* s1_fr = f_rnn_buf.data() + kC;

    FakeDLayer cur_l = s0_l;
    FakeDrafter cur_d{s0_fr};

    // Write slot 0 state.
    ik2::par_spec::bind_draft_slot_layer(cur_l, s0_l);
    ik2::par_spec::bind_draft_slot_f_rnn(cur_d, s0_fr);
    check(cur_d.f_rnn == s0_fr, "bind_draft_s0_f_rnn_ptr");
    for (size_t i = 0; i < kC; ++i) cur_d.f_rnn[i] = 10.0f + (float) i;
    for (size_t i = 0; i < kCap * kKD; ++i) {
        cur_l.kc[i] = 100.0f + (float) i;
        cur_l.vc[i] = 200.0f + (float) i;
        cur_l.kc16[i] = (uint16_t) (0x3000 + i);
        cur_l.vc16[i] = (uint16_t) (0x4000 + i);
    }

    // Bind slot 1 and overwrite its state.
    ik2::par_spec::bind_draft_slot_layer(cur_l, s1_l);
    ik2::par_spec::bind_draft_slot_f_rnn(cur_d, s1_fr);
    check(cur_l.kc == s1_l.kc && cur_l.vc == s1_l.vc && cur_l.kc16 == s1_l.kc16 &&
              cur_l.vc16 == s1_l.vc16 && cur_l.cap == (int) kCap,
          "bind_draft_s1_layer_ptrs");
    check(cur_d.f_rnn == s1_fr, "bind_draft_s1_f_rnn_ptr");
    for (size_t i = 0; i < kC; ++i) cur_d.f_rnn[i] = -5.0f - (float) i;
    for (size_t i = 0; i < kCap * kKD; ++i) {
        cur_l.kc[i] = -1.0f;
        cur_l.vc[i] = -2.0f;
        cur_l.kc16[i] = 0x5555;
        cur_l.vc16[i] = 0x6666;
    }

    // Slot 0 state MUST be untouched byte-for-byte.
    bool fr_ok = true;
    for (size_t i = 0; i < kC; ++i)
        if (s0_fr[i] != 10.0f + (float) i) fr_ok = false;
    check(fr_ok, "draft_s0_f_rnn_uncorrupted");
    check(s0_l.kc[0] == 100.0f && s0_l.vc[0] == 200.0f &&
              s0_l.kc16[0] == 0x3000 && s0_l.vc16[0] == 0x4000,
          "draft_s0_kv_uncorrupted");
}

void test_slot_draft_state_freshness() {
    ik2::par_spec::SlotDraftState st;
    check(!st.can_use_dspark(true, 10), "dstate_initial_invalid");
    check(!st.can_use_dspark(false, 10), "dstate_no_drafter_false");

    // Multi-chunk prompt: first chunk leaves f_rnn stale; last chunk sets f_rnn_pos = p0 + n - 1.
    st.on_prompt_chunk(0, 64, false);
    check(!st.can_use_dspark(true, 64), "dstate_nonfinal_chunk_stale");
    st.on_prompt_chunk(64, 16, true);
    check(st.f_rnn_pos == 79, "dstate_final_chunk_pos");
    check(st.can_use_dspark(true, 80), "dstate_ready_at_80");
    check(!st.can_use_dspark(true, 81), "dstate_rejects_wrong_pos");

    // Plain commit advances freshness by 1.
    st.on_plain_commit(80);
    check(st.can_use_dspark(true, 81), "dstate_after_plain_80");

    // Speculative commit of m=3 tokens at 81 advances freshness to 83 -> ready at 84.
    st.on_verify_commit(81, 3);
    check(st.can_use_dspark(true, 84), "dstate_after_verify_m3");

    // Snapshot restore invalidates f_rnn until refreshed.
    st.on_snapshot_restore();
    check(!st.can_use_dspark(true, 84), "dstate_stale_after_snap_restore");

    st.on_plain_commit(84);
    check(st.can_use_dspark(true, 85), "dstate_refreshed_after_plain");

    st.reset();
    check(!st.can_use_dspark(true, 85), "dstate_invalid_after_reset");
}

void test_slot_verify_room_and_graph_keys() {
    check(ik2::par_spec::slot_verify_room(10, 10, 100, 4096) == 0, "room_done_max_new");
    check(ik2::par_spec::slot_verify_room(10, 9, 100, 4096) == 1, "room_last_token");
    check(ik2::par_spec::slot_verify_room(20, 1, 100, 4096) == 8, "room_capped_max_block");
    check(ik2::par_spec::slot_verify_room(20, 1, 4095, 4096) == 0, "room_ctx_full");
    check(ik2::par_spec::slot_verify_room(20, 1, 4094, 4096) == 1, "room_ctx_1_left");
    check(ik2::par_spec::slot_verify_room(20, 1, 4093, 4096) == 2, "room_ctx_2_left");
    check(ik2::par_spec::slot_verify_room(20, 1, 4090, 4096, 5) == 5, "room_respects_custom_max");

    // All (slot=0..7, T=1..8, head=0..1, out=0..3) keys must be non-negative and strictly unique.
    std::set<int> keys;
    int expected = 0;
    bool all_valid = true;
    for (int s = 0; s < 8; ++s) {
        for (int T = 1; T <= 8; ++T) {
            for (int h = 0; h <= 1; ++h) {
                for (int o = 0; o <= 3; ++o) {
                    const int k = ik2::par_spec::par_block_graph_key(s, T, h, o);
                    if (k < 0) all_valid = false;
                    keys.insert(k);
                    ++expected;
                }
            }
        }
    }
    check(all_valid && (int) keys.size() == expected, "par_block_graph_keys_unique_512");
    check(ik2::par_spec::par_block_graph_key(-1, 2, 0, 0) == -1, "par_key_oob_neg_slot");
    check(ik2::par_spec::par_block_graph_key(16, 2, 0, 0) == -1, "par_key_oob_slot");
    check(ik2::par_spec::par_block_graph_key(0, 0, 0, 0) == -1, "par_key_oob_T0");
    check(ik2::par_spec::par_block_graph_key(0, 9, 0, 0) == -1, "par_key_oob_T9");
    check(ik2::par_spec::par_block_graph_key(0, 2, 2, 0) == -1, "par_key_oob_head");
    check(ik2::par_spec::par_block_graph_key(0, 2, 0, 4) == -1, "par_key_oob_out");
}

void test_verify_greedy_and_corrupted_draft_recovery() {
    const std::vector<int> stops = {999};
    std::vector<int> next;

    // Full accept: 3 drafts all match target argmax -> bonus 4th token kept.
    {
        const int drafts[3] = {11, 12, 13};
        const int target[4] = {11, 12, 13, 14};
        const int m = ik2::par_spec::verify_draft_window_greedy(drafts, 3, target, stops, next);
        check(m == 4 && next == std::vector<int>({11, 12, 13, 14}), "verify_full_accept");
    }

    // Partial accept / corrupted draft recovery (Card #6 negctl):
    // Draft #1 is corrupted (777 instead of 12); target MUST reject 777 and return [11, 12].
    {
        const int drafts[3] = {11, 777, 13};
        const int target[4] = {11, 12, 888, 999};
        const int m = ik2::par_spec::verify_draft_window_greedy(drafts, 3, target, stops, next);
        check(m == 2 && next == std::vector<int>({11, 12}), "verify_corrupted_draft_rejected_and_recovered");
    }

    // Stop token inside accepted drafts truncates immediately at stop.
    {
        const int drafts[3] = {11, 999, 13};
        const int target[4] = {11, 999, 13, 14};
        const int m = ik2::par_spec::verify_draft_window_greedy(drafts, 3, target, stops, next);
        check(m == 2 && next == std::vector<int>({11, 999}), "verify_stop_truncates_accepted");
    }

    // Stop token as correction token at index 0.
    {
        const int drafts[2] = {50, 51};
        const int target[3] = {999, 51, 52};
        const int m = ik2::par_spec::verify_draft_window_greedy(drafts, 2, target, stops, next);
        check(m == 1 && next == std::vector<int>({999}), "verify_stop_on_first_correction");
    }
}

void test_multislot_lookup_dspark_0ulp_parity_vs_solo() {
    // Ground-truth deterministic oracle sequences for 2 concurrent slots (distinct lengths & repeating patterns).
    const std::vector<int> prompt0 = {1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 1, 2, 3};
    const std::vector<int> prompt1 = {20, 21, 22, 23, 20, 21, 22, 23, 20};
    const std::vector<int> stops = {999};
    const int max_new = 16;

    auto oracle_next = [](int slot, int pos) -> int {
        if (slot == 0) {
            static const int seq0[5] = {4, 5, 1, 2, 3};
            return seq0[(pos - 13) % 5];
        }
        static const int seq1[4] = {21, 22, 23, 20};
        return seq1[(pos - 9) % 4];
    };

    // Build solo reference (no drafting).
    std::vector<std::vector<int>> want(2);
    for (int s = 0; s < 2; ++s) {
        const auto& p = s == 0 ? prompt0 : prompt1;
        int pos = (int) p.size();
        for (int n = 0; n < max_new; ++n) {
            want[(size_t) s].push_back(oracle_next(s, pos + n));
        }
    }

    // Simulate concurrent 2-slot decode with real SuffixDrafter + corrupted DSpark proposal on slot 0.
    strata::spec::SuffixDrafter lk[2];
    lk[0].append(prompt0.data(), prompt0.size());
    lk[1].append(prompt1.data(), prompt1.size());

    std::vector<std::vector<int>> got(2);
    std::vector<int> pos = {(int) prompt0.size(), (int) prompt1.size()};
    std::vector<int> anchor = {want[0][0], want[1][0]};
    got[0].push_back(anchor[0]);
    got[1].push_back(anchor[1]);
    bool injected_corruption = false;
    bool slot0_saw_lookup_hit = false;
    bool slot1_saw_lookup_hit = false;

    while ((int) got[0].size() < max_new || (int) got[1].size() < max_new) {
        std::vector<int> active;
        std::vector<int> chosen_B;
        std::vector<std::vector<int32_t>> drafts;
        for (int s = 0; s < 2; ++s) {
            if ((int) got[(size_t) s].size() >= max_new) continue;
            active.push_back(s);
            lk[s].append(anchor[(size_t) s]);
            const int room = ik2::par_spec::slot_verify_room(max_new, (int) got[(size_t) s].size(),
                                                             (size_t) pos[(size_t) s], 4096, 8);
            std::vector<int32_t> d(8, 0);
            const int k = room >= 2 ? lk[s].propose(std::min(room, 8) - 1, d.data()) : 0;
            if (k > 0) {
                if (s == 0) slot0_saw_lookup_hit = true;
                else slot1_saw_lookup_hit = true;
                // Deliberately corrupt 1 draft token in slot 0 to prove exact recovery.
                if (s == 0 && !injected_corruption) {
                    d[0] = 55555;
                    injected_corruption = true;
                }
                chosen_B.push_back(k + 1);
            } else {
                chosen_B.push_back(1);
            }
            drafts.push_back(std::move(d));
        }
        std::vector<int> plain_idx, spec_idx;
        ik2::par_spec::partition_par_slots(chosen_B, plain_idx, spec_idx);
        for (int idx : plain_idx) {
            const int s = active[(size_t) idx];
            const int next_tok = oracle_next(s, pos[(size_t) s] + 1);
            pos[(size_t) s] += 1;
            anchor[(size_t) s] = next_tok;
            got[(size_t) s].push_back(next_tok);
        }
        for (int idx : spec_idx) {
            const int s = active[(size_t) idx];
            const int B = chosen_B[(size_t) idx];
            int target[8];
            for (int j = 0; j < B; ++j) target[j] = oracle_next(s, pos[(size_t) s] + 1 + j);
            std::vector<int> next;
            const int m = ik2::par_spec::verify_draft_window_greedy(drafts[(size_t) idx].data(), B - 1, target,
                                                                    stops, next);
            for (int j = 0; j < m; ++j) {
                got[(size_t) s].push_back(next[(size_t) j]);
                if (j + 1 < m) lk[s].append(next[(size_t) j]);
            }
            pos[(size_t) s] += m;
            anchor[(size_t) s] = next.back();
        }
    }

    check(slot0_saw_lookup_hit && slot1_saw_lookup_hit, "multislot_both_slots_used_lookup");
    check(injected_corruption, "multislot_corruption_injected");
    const auto res = ik2::ms::compare_batch_tokens(want, got, max_new);
    check(res.ok && res.matched[0] == (size_t) max_new && res.matched[1] == (size_t) max_new,
          "multislot_spec_0ulp_parity_after_corrupted_draft");
}

void test_emit_plans_and_bgen_router_roundtrip() {
    const std::vector<int> stops = {999};

    // Normal continuation.
    {
        const std::vector<int> next = {10, 11, 12};
        const auto ep = ik2::par_spec::plan_spec_emit_bgen(next, stops, false, 1, 8, 20, 4096);
        check(ep.emit_count == 3 && ep.finish == nullptr && ep.next_tok == 12, "bgen_emit_continue");
    }

    // Hits max_new exactly on 2nd token of 3 -> stops without overshooting.
    {
        const std::vector<int> next = {10, 11, 12};
        const auto ep = ik2::par_spec::plan_spec_emit_bgen(next, stops, false, 4, 6, 20, 4096);
        check(ep.emit_count == 2 && ep.finish && std::strcmp(ep.finish, "length") == 0,
              "bgen_emit_max_new_no_overshoot");
    }

    // EOS on 1st token.
    {
        const std::vector<int> next = {999, 11};
        const auto ep = ik2::par_spec::plan_spec_emit_bgen(next, stops, false, 1, 8, 20, 4096);
        check(ep.emit_count == 1 && ep.finish && std::strcmp(ep.finish, "stop") == 0, "bgen_emit_eos_stop");
    }

    // Context boundary hit on final token.
    {
        const std::vector<int> next = {10, 11};
        const auto ep = ik2::par_spec::plan_spec_emit_bgen(next, stops, false, 1, 8, 4095, 4096);
        check(ep.emit_count == 2 && ep.finish && std::strcmp(ep.finish, "length") == 0, "bgen_emit_ctx_boundary");
    }

    // Cancel after emitting first token.
    {
        const std::vector<int> next = {10, 11};
        const auto ep = ik2::par_spec::plan_spec_emit_bgen(next, stops, true, 1, 8, 20, 4096);
        check(ep.emit_count == 1 && ep.finish && std::strcmp(ep.finish, "cancel") == 0, "bgen_emit_cancel");
    }

    // Legacy rid= emit count leaves next.back() for next turn's top-of-loop emit.
    check(ik2::par_spec::legacy_spec_emit_now_count(1) == 0, "legacy_emit_m1");
    check(ik2::par_spec::legacy_spec_emit_now_count(4) == 3, "legacy_emit_m4");

    // Partition mixed plain + speculative slots.
    std::vector<int> plain, spec;
    ik2::par_spec::partition_par_slots({1, 4, 1, 3, 2}, plain, spec);
    check(plain == std::vector<int>({0, 2}) && spec == std::vector<int>({1, 3, 4}), "partition_mixed_slots");

    // MultiSlotRouter round-trip for multi-token speculative BT burst followed by BDONE.
    strata_frontend::MultiSlotRouter router(2);
    check(router.try_admit(0, 501, 4), "router_admit_spec_s0");
    auto ev = router.route_line("BADM 0 1");
    check(ev.kind == strata_frontend::MultiSlotEventKind::ADM_OK, "router_badm_ok");
    for (int tok : {10, 11, 12}) {
        std::string line = ik2::ms::format_bt(0, tok);
        while (!line.empty() && (line.back() == '\n' || line.back() == '\r')) line.pop_back();
        ev = router.route_line(line);
        check(ev.kind == strata_frontend::MultiSlotEventKind::TOKEN && ev.slot == 0 && ev.token == tok,
              "router_spec_bt_stream");
    }
    std::string bdone = ik2::ms::format_bdone(0, 4, "length", 12.3);
    while (!bdone.empty() && (bdone.back() == '\n' || bdone.back() == '\r')) bdone.pop_back();
    ev = router.route_line(bdone);
    check(ev.kind == strata_frontend::MultiSlotEventKind::DONE && ev.produced == 4 &&
              router.get(0)->state == strata_frontend::MultiSlotState::FREE,
          "router_spec_bdone_free");
}

void test_prefill_decode_interleave_and_spec_batch_plan() {
    // Solo prefill keeps full unthrottled chunk (0% TTFT regression).
    check(ik2::par_spec::interleave_prefill_chunk(2048, 3000, false, false) == 2048,
          "interleave_solo_full_chunk");
    // Solo prefill with 724603 early-anchor rule caps first chunk at 512.
    check(ik2::par_spec::interleave_prefill_chunk(2048, 3000, false, true) == 512,
          "interleave_solo_early_anchor_512");
    // Concurrent prefill with active decode writers caps at kInterleavePrefillChunk (256).
    check(ik2::par_spec::interleave_prefill_chunk(2048, 3000, true, false) ==
              ik2::par_spec::kInterleavePrefillChunk,
          "interleave_active_writers_capped_256");
    check(ik2::par_spec::interleave_prefill_chunk(2048, 3000, true, true) ==
              ik2::par_spec::kInterleavePrefillChunk,
          "interleave_active_writers_and_early_anchor_256");
    // Short remainder and zero inputs.
    check(ik2::par_spec::interleave_prefill_chunk(2048, 100, true, false) == 100,
          "interleave_short_rem");
    check(ik2::par_spec::interleave_prefill_chunk(2048, 0, true, false) == 0,
          "interleave_zero_rem");

    // Effective row cap respects both Work::Tm and kParSpecMaxBatchRows (16).
    check(ik2::par_spec::kParSpecMaxBatchRows >= 10, "spec_batch_max_rows_ge_10");
    check(ik2::par_spec::spec_batch_row_cap(2048) == ik2::par_spec::kParSpecMaxBatchRows,
          "spec_batch_row_cap_clamped_max");
    check(ik2::par_spec::spec_batch_row_cap(8) == 8, "spec_batch_row_cap_respects_work_tm");
    check(ik2::par_spec::spec_batch_row_cap(0) == 0 && ik2::par_spec::spec_batch_row_cap(-4) == 0,
          "spec_batch_row_cap_nonpositive");

    // Default wmax=5 dual-slot {5, 5} = 10 rows MUST batch cleanly with default max_batch_rows.
    {
        const auto p55 = ik2::par_spec::plan_spec_batch({0, 1}, {0, 1}, {100, 200}, {5, 5}, {1, 2});
        check(p55.can_batch() && p55.total_rows == 10 && p55.slots.size() == 2 && p55.n_unpacked == 0 &&
                  p55.unpacked_req_idx.empty(),
              "spec_batch_default_wmax5_5_plus_5");
        check(p55.slots[0].row_offset == 0 && p55.slots[0].B == 5 &&
                  p55.slots[1].row_offset == 5 && p55.slots[1].B == 5,
              "spec_batch_5_plus_5_non_overlapping");
    }

    // Dual-slot batched speculative verify plan: non-overlapping contiguous row offsets.
    const std::vector<int> spec_idx = {0, 1};
    const std::vector<int> req_slots = {0, 1};
    const std::vector<int> req_pos0 = {100, 200};
    const std::vector<int> chosen_B = {3, 4};
    const std::vector<int> chosen_src = {1, 2};
    const auto plan = ik2::par_spec::plan_spec_batch(spec_idx, req_slots, req_pos0, chosen_B, chosen_src, 8);
    check(plan.can_batch() && plan.total_rows == 7 && plan.slots.size() == 2 && plan.n_unpacked == 0,
          "spec_batch_dual_slot_fits");
    check(plan.slots[0].row_offset == 0 && plan.slots[0].B == 3 &&
              plan.slots[1].row_offset == 3 && plan.slots[1].B == 4,
          "spec_batch_non_overlapping_offsets");
    check(plan.slots[0].slot == 0 && plan.slots[0].pos0 == 100 &&
              plan.slots[1].slot == 1 && plan.slots[1].pos0 == 200,
          "spec_batch_preserves_slot_metadata");

    // Overflow guard: {5, 5} with cap=8 routes ri=1 to unpacked_req_idx (zero silent drops).
    const auto over = ik2::par_spec::plan_spec_batch(spec_idx, req_slots, req_pos0, {5, 5}, chosen_src, 8);
    check(!over.can_batch() && over.total_rows == 5 && over.slots.size() == 1 &&
              over.n_unpacked == 1 && over.unpacked_req_idx == std::vector<int>({1}),
          "spec_batch_overflow_guard_routes_unpacked");

    // Exact partition invariant: {5, 5, 2} with max_batch_rows=8 keeps EVERY request in slots U unpacked.
    {
        const auto p3 = ik2::par_spec::plan_spec_batch({0, 1, 2}, {0, 1, 2}, {10, 20, 30}, {5, 5, 2}, {1, 1, 2}, 8);
        std::set<int> seen;
        for (const auto& s : p3.slots) seen.insert(s.req_idx);
        for (int ri : p3.unpacked_req_idx) seen.insert(ri);
        check(p3.can_batch() && p3.slots.size() == 2 && p3.total_rows == 7 &&
                  p3.n_unpacked == 1 && p3.unpacked_req_idx == std::vector<int>({1}) &&
                  p3.slots[0].req_idx == 0 && p3.slots[0].row_offset == 0 &&
                  p3.slots[1].req_idx == 2 && p3.slots[1].row_offset == 5 &&
                  seen == std::set<int>({0, 1, 2}) &&
                  (int) (p3.slots.size() + p3.unpacked_req_idx.size()) == 3,
              "spec_batch_5_5_2_exact_partition");
    }

    // Duplicate slot IDs {0, 0} MUST NEVER be packed into the same concurrent batch.
    {
        const auto dup = ik2::par_spec::plan_spec_batch({0, 1}, {0, 0}, {10, 20}, {3, 3}, {1, 2}, 16);
        check(!dup.can_batch() && dup.slots.size() == 1 && dup.slots[0].req_idx == 0 &&
                  dup.n_unpacked == 1 && dup.unpacked_req_idx == std::vector<int>({1}),
              "spec_batch_rejects_duplicate_slot");
    }

    // Negative slot ID is routed to unpacked instead of packed.
    {
        const auto neg_sl = ik2::par_spec::plan_spec_batch({0, 1}, {-1, 2}, {10, 20}, {3, 3}, {1, 2}, 16);
        check(!neg_sl.can_batch() && neg_sl.slots.size() == 1 && neg_sl.slots[0].slot == 2 &&
                  neg_sl.n_unpacked == 1 && neg_sl.unpacked_req_idx == std::vector<int>({0}),
              "spec_batch_rejects_negative_slot");
    }

    // Signed-overflow-safe bounds checks under extreme int values (UBSan clean).
    {
        const int imax = std::numeric_limits<int>::max();
        const int imin = std::numeric_limits<int>::min();
        const auto ov1 = ik2::par_spec::plan_spec_batch({0, 1}, {0, 1}, {0, 0}, {5, imax}, {1, 1}, 8);
        check(!ov1.can_batch() && ov1.total_rows == 5 && ov1.n_unpacked == 1 &&
                  ov1.unpacked_req_idx == std::vector<int>({1}),
              "spec_batch_signed_overflow_B_max");

        const auto ov2 = ik2::par_spec::plan_spec_batch({0, 1}, {0, 1}, {0, 0}, {imax, 2}, {1, 1}, imax);
        check(!ov2.can_batch() && ov2.total_rows == imax && ov2.n_unpacked == 1 &&
                  ov2.unpacked_req_idx == std::vector<int>({1}),
              "spec_batch_signed_overflow_cap_max");

        const auto ov3 = ik2::par_spec::plan_spec_batch({0, 1}, {0, 1}, {0, 0}, {3, 3}, {1, 1}, imin);
        check(!ov3.can_batch() && ov3.total_rows == 0 && ov3.n_unpacked == 2,
              "spec_batch_signed_overflow_cap_min");

        const auto ov4 = ik2::par_spec::plan_spec_batch({0, 1}, {0, 1}, {0, 0}, {3, 3}, {1, 1}, 0);
        check(!ov4.can_batch() && ov4.total_rows == 0 && ov4.n_unpacked == 2,
              "spec_batch_zero_cap_routes_all_unpacked");
    }

    // Rollback offset calculation.
    check(ik2::par_spec::spec_batch_rollback_offset(4, 4) == -1, "spec_rollback_full_accept");
    check(ik2::par_spec::spec_batch_rollback_offset(4, 2) == 2, "spec_rollback_partial_accept");
    check(ik2::par_spec::spec_batch_rollback_offset(4, 1) == 1, "spec_rollback_zero_drafts_accept");

    // Per-slot BDONE 7-field accounting round-trip for dual-slot batched verify (one partial rollback, one full accept).
    {
        strata_frontend::MultiSlotRouter router(2);
        check(router.try_admit(0, 601, 6), "bdone_router_admit_s0");
        check(router.try_admit(1, 602, 5), "bdone_router_admit_s1");
        const auto p55 = ik2::par_spec::plan_spec_batch({0, 1}, {0, 1}, {50, 80}, {5, 5}, {1, 2});
        const int kept[2] = {3, 5};
        int offered[2] = {0, 0}, accepted[2] = {0, 0}, vsteps[2] = {0, 0};
        for (size_t i = 0; i < p55.slots.size(); ++i) {
            const auto& bs = p55.slots[i];
            offered[bs.slot] += bs.B - 1;
            accepted[bs.slot] += kept[i] - 1;
            ++vsteps[bs.slot];
        }
        check(ik2::par_spec::spec_batch_rollback_offset(5, 3) == 3, "bdone_s0_needs_rollback_3");
        check(ik2::par_spec::spec_batch_rollback_offset(5, 5) == -1, "bdone_s1_full_accept_no_rollback");
        std::string b0 = ik2::ms::format_bdone(0, 6, "length", 9.5, accepted[0], offered[0], vsteps[0]);
        std::string b1 = ik2::ms::format_bdone(1, 5, "stop", 9.5, accepted[1], offered[1], vsteps[1]);
        check(b0.find(" 2 4 1") != std::string::npos, "bdone_7field_s0_counts");
        check(b1.find(" 4 4 1") != std::string::npos, "bdone_7field_s1_counts");
        while (!b0.empty() && (b0.back() == '\n' || b0.back() == '\r')) b0.pop_back();
        while (!b1.empty() && (b1.back() == '\n' || b1.back() == '\r')) b1.pop_back();
        const auto e0 = router.route_line(b0);
        const auto e1 = router.route_line(b1);
        check(e0.kind == strata_frontend::MultiSlotEventKind::DONE && e0.produced == 6 &&
                  e1.kind == strata_frontend::MultiSlotEventKind::DONE && e1.produced == 5,
              "bdone_7field_router_parse_ok");
    }
}

}  // namespace

int main() {
    test_draft_slice_plan_and_no_alias();
    test_bind_draft_slot_isolation();
    test_slot_draft_state_freshness();
    test_slot_verify_room_and_graph_keys();
    test_verify_greedy_and_corrupted_draft_recovery();
    test_multislot_lookup_dspark_0ulp_parity_vs_solo();
    test_emit_plans_and_bgen_router_roundtrip();
    test_prefill_decode_interleave_and_spec_batch_plan();

    std::printf("ik2_par_spec_test: %d/%d passed\n", g_passed, g_passed + g_failed);
    return g_failed == 0 ? 0 : 1;
}
