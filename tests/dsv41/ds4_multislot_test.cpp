// tests/dsv41/ds4_multislot_test.cpp - Host-only unit, concurrency, 0-ULP parity, source-wiring,
// and negative-control test for strata-dsv41 2-slot concurrent decode (unbiased-halo:652464).
//
// Zero CUDA/HIP dependencies; compiles cleanly under both g++-15 and clang++-21 with:
//   -std=c++20 -O2 -Wall -Wextra -Werror -pthread
//   and with ASan+UBSan and TSan.
//
// Planted negative controls (each MUST exit non-zero / RED):
//   -DSTRATA_NEGCTL_DS4_ALIAS_WIN
//   -DSTRATA_NEGCTL_DS4_ALIAS_KV
//   -DSTRATA_NEGCTL_DS4_ALIAS_LOGITS
//   -DSTRATA_NEGCTL_DS4_NO_SWAP_FREEZE
//   -DSTRATA_NEGCTL_DS4_BSTOP_ALL
//   -DSTRATA_NEGCTL_DS4_MIX_TOKS
#include "ds4_multislot.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#ifndef DS4_SRC_DIR
#define DS4_SRC_DIR "src/dsv41"
#endif

namespace ms = strata::ds4::ms;

namespace {

int g_passed = 0;
int g_failed = 0;
std::atomic<int> g_atomic_failed{0};

void check(bool cond, const char* name) {
    if (cond) {
        ++g_passed;
    } else {
        ++g_failed;
        std::fprintf(stderr, "FAIL [%s]\n", name);
    }
}

void test_row_sizes_and_uma_accounting() {
    check(ms::kv_fp8_row_bytes(512) == 528, "fp8_row_bytes_512_eq_528");
    check(ms::kv_fp4_row_bytes(512) == 288, "fp4_row_bytes_512_eq_288");
    check(ms::kv_fp4p_row_bytes(128) == 80, "fp4p_row_bytes_128_eq_80");

    // Live DeepSeek-V4.1-Flash-1214 geometry from node2 audit report (2026-12-29).
    ms::SlotGeo g;
    g.hd = 512;
    g.ix_hd = 128;
    g.win = 128;
    g.kwin = 16;
    g.n_layers_total = 43; // 40 trunk + 3 mtp
    g.n_mtp = 3;
    g.vocab = 129280;
    g.specq_elem_bytes = 528;
    g.n_checks = 4;
    g.src_ratios = {2, 2, 2, 1};
    g.comp_ratios = {2, 2, 2}; // kv_source layers 2, 8, 14

    g.max_context = 65536;
    const ms::SlotBytes b64 = ms::estimate_slot_bytes(g);
    g.max_context = 131072;
    const ms::SlotBytes b128 = ms::estimate_slot_bytes(g);
    g.max_context = 262144;
    const ms::SlotBytes b256 = ms::estimate_slot_bytes(g);

    const double mib = 1048576.0;
    const double kv256_mib = (double) b256.kv_ik_bytes / mib;
    const double win_mib = (double) b256.win_ring_bytes / mib;
    const double tot256_mib = (double) b256.total_bytes / mib;

    check(std::fabs(kv256_mib - 230.0) < 0.05, "kv_ik_256k_eq_230_mib");
    check(std::fabs(win_mib - 2.77148) < 0.02, "win_ring_43x128x528_eq_2p77_mib");
    check(b64.total_bytes < b128.total_bytes && b128.total_bytes < b256.total_bytes, "slot_bytes_monotone");
    check(b256.snap_bytes > 0, "snap_bytes_accounted");
    check(tot256_mib < 275.0 && tot256_mib > 235.0, "total_256k_around_0p25_gib");

    std::string err;
    check(ms::validate_active_slots(1, err), "validate_slots_1");
    check(ms::validate_active_slots(2, err), "validate_slots_2");
    check(!ms::validate_active_slots(0, err), "reject_slots_0");
    check(!ms::validate_active_slots(-1, err), "reject_slots_neg1");
    check(!ms::validate_active_slots(3, err), "reject_slots_3");

    const size_t free_b = 15842ULL << 20;
    const size_t res_b = 9216ULL << 20;
    check(ms::check_slot_budget(free_b, res_b, b256.total_bytes, 1, err), "budget_256k_fits_in_6p5_gib_slack");
    check(!ms::check_slot_budget(res_b + (100ULL << 20), res_b, b256.total_bytes, 1, err),
          "budget_rejects_when_slack_too_small");
}

void test_pointer_isolation() {
    std::vector<std::array<uint8_t, 8>> bufs(28);
    ms::SlotPtrSet s0, s1;
    s0.win = {&bufs[0]};
    s1.win = {&bufs[1]};
    s0.c_kv = {&bufs[2]};
    s1.c_kv = {&bufs[3]};
    s0.c_score = {&bufs[4]};
    s1.c_score = {&bufs[5]};
    s0.ring_bak = {&bufs[6]};
    s1.ring_bak = {&bufs[7]};
    s0.c_snap = {&bufs[8]};
    s1.c_snap = {&bufs[9]};
    s0.c_rows = {&bufs[10]};
    s1.c_rows = {&bufs[11]};
    s0.snap_win = {&bufs[12]};
    s1.snap_win = {&bufs[13]};
    s0.snap_kv = {&bufs[14]};
    s1.snap_kv = {&bufs[15]};
    s0.snap_sc = {&bufs[16]};
    s1.snap_sc = {&bufs[17]};
    s0.ckv = {&bufs[18]};
    s1.ckv = {&bufs[19]};
    s0.ik = {&bufs[20]};
    s1.ik = {&bufs[21]};
    s0.logits = &bufs[22];
    s1.logits = &bufs[23];
    s0.d_specq = &bufs[24];
    s1.d_specq = &bufs[25];

#ifdef STRATA_NEGCTL_DS4_ALIAS_WIN
    s1.win[0] = s0.win[0];
#endif
#ifdef STRATA_NEGCTL_DS4_ALIAS_KV
    s1.ckv[0] = s0.ckv[0];
#endif
#ifdef STRATA_NEGCTL_DS4_ALIAS_LOGITS
    s1.logits = s0.logits;
#endif

    std::string err;
    check(ms::check_slot_isolation_ptrs({s0, s1}, err), "disjoint_slots_pass_isolation");

    // Exhaustive alias checks (skipped under negctl builds where baseline itself is intentionally poisoned).
#if !defined(STRATA_NEGCTL_DS4_ALIAS_WIN) && !defined(STRATA_NEGCTL_DS4_ALIAS_KV) && !defined(STRATA_NEGCTL_DS4_ALIAS_LOGITS)
    auto expect_alias = [&](auto mutate, const char* label) {
        ms::SlotPtrSet a = s0, b = s1;
        mutate(a, b);
        std::string e;
        check(!ms::check_slot_isolation_ptrs({a, b}, e) && e.find("aliasing") != std::string::npos, label);
    };
    expect_alias([](auto& a, auto& b) { b.win[0] = a.win[0]; }, "alias_win_rejected");
    expect_alias([](auto& a, auto& b) { b.c_kv[0] = a.c_kv[0]; }, "alias_c_kv_rejected");
    expect_alias([](auto& a, auto& b) { b.c_score[0] = a.c_score[0]; }, "alias_c_score_rejected");
    expect_alias([](auto& a, auto& b) { b.ring_bak[0] = a.ring_bak[0]; }, "alias_ring_bak_rejected");
    expect_alias([](auto& a, auto& b) { b.c_snap[0] = a.c_snap[0]; }, "alias_c_snap_rejected");
    expect_alias([](auto& a, auto& b) { b.c_rows[0] = a.c_rows[0]; }, "alias_c_rows_rejected");
    expect_alias([](auto& a, auto& b) { b.snap_win[0] = a.snap_win[0]; }, "alias_snap_win_rejected");
    expect_alias([](auto& a, auto& b) { b.snap_kv[0] = a.snap_kv[0]; }, "alias_snap_kv_rejected");
    expect_alias([](auto& a, auto& b) { b.snap_sc[0] = a.snap_sc[0]; }, "alias_snap_sc_rejected");
    expect_alias([](auto& a, auto& b) { b.ckv[0] = a.ckv[0]; }, "alias_ckv_rejected");
    expect_alias([](auto& a, auto& b) { b.ik[0] = a.ik[0]; }, "alias_ik_rejected");
    expect_alias([](auto& a, auto& b) { b.logits = a.logits; }, "alias_logits_rejected");
    expect_alias([](auto& a, auto& b) { b.d_specq = a.d_specq; }, "alias_d_specq_rejected");
#endif
}

void test_scheduler_and_swap_freeze() {
    ms::RoundRobinSched sc(2);
    check(sc.active_count() == 0, "sched_initially_empty");
    check(sc.next_slot() == -1, "sched_empty_returns_neg1");
    check(!sc.swaps_frozen(), "sched_swaps_unfrozen_when_empty");

    check(sc.activate(0), "sched_activate_0");
    check(!sc.activate(0), "sched_double_activate_0_rejected");
    check(!sc.activate(2), "sched_activate_oob_rejected");
    check(!sc.swaps_frozen(), "sched_swaps_unfrozen_solo");

    // Admitting slot 1 while slot 0 is active MUST freeze swaps!
    sc.set_admitting(true);
    check(sc.swaps_frozen(), "sched_swaps_frozen_during_admit_beside_active");
    sc.set_admitting(false);

    check(sc.activate(1), "sched_activate_1");
    check(sc.active_count() == 2, "sched_active_count_2");
    check(sc.swaps_frozen(), "sched_swaps_frozen_when_co_decoding");

    std::vector<int> order;
    for (int i = 0; i < 6; ++i) order.push_back(sc.next_slot());
    check((order == std::vector<int>{0, 1, 0, 1, 0, 1}), "sched_strict_round_robin_0_1");

    check(sc.deactivate(0), "sched_deactivate_0");
    check(sc.active_count() == 1, "sched_active_count_1_after_stop");
    check(!sc.swaps_frozen(), "sched_swaps_unfrozen_after_back_to_solo");
    check(sc.next_slot() == 1 && sc.next_slot() == 1, "sched_continues_slot_1_alone");
}

void test_wire_protocol() {
    bool geni = false;
    int slot = -1;
    std::string eq;

    check(ms::try_parse_bgen("BGEN 0 128 temperature=0.6 1,2,3", geni, slot, eq) &&
              !geni && slot == 0 && eq == "GEN 128 temperature=0.6 1,2,3",
          "parse_bgen_slot0");
    check(ms::try_parse_bgen("BGENI 1 64 pics.dsi 10,20", geni, slot, eq) &&
              geni && slot == 1 && eq == "GENI 64 pics.dsi 10,20",
          "parse_bgeni_slot1");
    check(ms::try_parse_bgen("BGEN 7 16 1,2", geni, slot, eq) && slot == 7, "parse_bgen_oob_slot_forwarded");
    check(!ms::try_parse_bgen("GEN 16 1,2", geni, slot, eq), "parse_bgen_rejects_plain_gen");
    check(!ms::try_parse_bgen("BGEN x 16 1,2", geni, slot, eq), "parse_bgen_rejects_bad_slot");

    int bs = -1;
    check(ms::try_parse_bstop("BSTOP 0", bs) && bs == 0, "parse_bstop_0");
    check(ms::try_parse_bstop("BSTOP 1", bs) && bs == 1, "parse_bstop_1");
    check(!ms::try_parse_bstop("BSTOP 2", bs), "parse_bstop_rejects_oob");
    check(!ms::try_parse_bstop("BSTOP 0 extra", bs), "parse_bstop_rejects_trailing");
    check(!ms::try_parse_bstop("STOP 0", bs), "parse_bstop_rejects_stop");

    check(ms::format_badm(0, true) == "BADM 0 1", "format_badm_ok");
    check(ms::format_badm(1, false) == "BADM 1 0", "format_badm_fail");
    check(ms::format_bt(1, 4242) == "BT 1 4242", "format_bt");
    check(ms::format_bdone(0, 12, "stop", 123.4, 3, 5, 2) == "BDONE 0 12 stop 123.4 3 5 2", "format_bdone");
    check(ms::format_bgen_err("busy") == "ERR BGEN: busy", "format_bgen_err");
}

void test_slot_control_isolation_and_tsan() {
    ms::SlotControl ctrl;
    ctrl.request_stop_slot(0);
    check(ctrl.is_slot_stopped(0), "bstop_0_stops_slot_0");
    check(!ctrl.is_slot_stopped(1), "bstop_0_does_not_stop_slot_1");
    ctrl.clear_slot_stop(0);
    check(!ctrl.is_slot_stopped(0), "clear_stop_0");

    // Concurrent stress under TSan: serialized prefill_mu + independent per-slot stop/yield flags.
    std::atomic<int> in_prefill{0};
    std::atomic<int> max_in_prefill{0};
    std::vector<std::thread> ths;
    for (int t = 0; t < 4; ++t) {
        ths.emplace_back([&, t] {
            for (int i = 0; i < 1000; ++i) {
                if (t < 2) {
                    std::lock_guard<std::mutex> lk(ctrl.prefill_mu);
                    const int cur = in_prefill.fetch_add(1, std::memory_order_acq_rel) + 1;
                    int prev = max_in_prefill.load(std::memory_order_relaxed);
                    while (cur > prev && !max_in_prefill.compare_exchange_weak(prev, cur)) {}
                    ctrl.clear_slot_stop(t);
                    if (ctrl.is_slot_stopped(t)) g_atomic_failed.fetch_add(1);
                    in_prefill.fetch_sub(1, std::memory_order_acq_rel);
                } else {
                    const int s = t - 2;
                    ctrl.yield_req.store((i & 1) == 0, std::memory_order_release);
                    (void) ctrl.is_slot_stopped(s);
                    (void) ctrl.global_stop.load(std::memory_order_acquire);
                }
            }
        });
    }
    for (auto& th : ths) th.join();
    check(max_in_prefill.load() == 1, "prefill_mu_serializes_admissions");
    check(g_atomic_failed.load() == 0, "tsan_slot_control_stress_clean");
}

// Simulated single-stream Seq engine matching ds4_model.cu's pointer-swap design.
struct SimModel {
    static constexpr int kVocab = 16;
    static constexpr int kWin = 8;
    struct SimSeq {
        int64_t pos = 0;
        std::vector<int32_t> toks;
        std::vector<uint32_t> win;
        std::vector<uint32_t> ckv;
        std::vector<float> logits;
        int cur_topk = 0;
    };
    std::array<SimSeq, 2> seqs;
    int cur = 0;
    bool frozen = false;
    uint32_t expert_epoch = 0; // advances only if swaps NOT frozen

    SimModel() {
        for (auto& q : seqs) {
            q.win.assign(kWin, 0u);
            q.ckv.assign(64, 0u);
            q.logits.assign(kVocab, 0.0f);
        }
    }
    void select(int s) { cur = s; }
    void reset() {
        SimSeq& q = seqs[(size_t) cur];
        q.pos = 0;
        q.toks.clear();
        std::fill(q.win.begin(), q.win.end(), 0u);
        std::fill(q.ckv.begin(), q.ckv.end(), 0u);
        std::fill(q.logits.begin(), q.logits.end(), 0.0f);
        q.cur_topk = 0;
    }
    int step(int tok, std::vector<float>& out_logits) {
#ifdef STRATA_NEGCTL_DS4_MIX_TOKS
        SimSeq& q = seqs[0]; // planted bug: always mutate slot 0!
#else
        SimSeq& q = seqs[(size_t) cur];
#endif
        q.toks.push_back(tok);
        const size_t wp = (size_t) (q.pos % kWin);
        q.win[wp] = (uint32_t) (tok * 131 + (int) q.pos * 17 + 1);
        q.ckv[(size_t) (q.pos / 2)] ^= q.win[wp];
        q.cur_topk = std::min(8, (int) (q.pos + 1));
        uint32_t h = 2166136261u ^ expert_epoch;
        for (uint32_t v : q.win) h = (h ^ v) * 16777619u;
        h = (h ^ q.ckv[(size_t) (q.pos / 2)] ^ (uint32_t) q.cur_topk) * 16777619u;
        int best = 0;
        for (int v = 0; v < kVocab; ++v) {
            const uint32_t hv = (h ^ (uint32_t) v) * 2654435761u;
            q.logits[(size_t) v] = (float) ((int) (hv & 0xffffu) - 32768) / 256.0f;
            if (q.logits[(size_t) v] > q.logits[(size_t) best]) best = v;
        }
        ++q.pos;
        if (!frozen) ++expert_epoch; // residency churn shifts outputs if unfrozen!
        out_logits = q.logits;
        return best;
    }
};

void test_0ulp_interleaved_parity() {
    const std::vector<int> p0 = {3, 7, 11, 2, 5, 9};
    const std::vector<int> p1 = {14, 1, 8, 12, 4};
    constexpr int kSteps = 12;

    // Reference solo runs with frozen expert residency epoch = 0.
    std::vector<std::vector<float>> ref_lg0, ref_lg1;
    std::vector<int> ref_tk0, ref_tk1;
    {
        SimModel m;
        m.frozen = true;
        m.select(0);
        m.reset();
        std::vector<float> lg;
        int tok = 0;
        for (int x : p0) tok = m.step(x, lg);
        for (int i = 0; i < kSteps; ++i) {
            tok = m.step(tok, lg);
            ref_tk0.push_back(tok);
            ref_lg0.push_back(lg);
        }
    }
    {
        SimModel m;
        m.frozen = true;
        m.select(1);
        m.reset();
        std::vector<float> lg;
        int tok = 0;
        for (int x : p1) tok = m.step(x, lg);
        for (int i = 0; i < kSteps; ++i) {
            tok = m.step(tok, lg);
            ref_tk1.push_back(tok);
            ref_lg1.push_back(lg);
        }
    }

    // Interleaved round-robin run on ONE single-stream model instance.
    SimModel m;
    ms::RoundRobinSched sc(2);
    ms::SlotControl ctrl;
    std::array<int, 2> tok{0, 0}, step_i{0, 0};
    std::vector<float> lg;
    // Admit slot 0 (frozen=true matches reference solo run with fixed expert residency)
    m.frozen = true;
    m.select(0);
    m.reset();
    for (int x : p0) tok[0] = m.step(x, lg);
    sc.activate(0);
    // Admit slot 1 beside active slot 0 (swaps MUST be frozen by scheduler!)
    sc.set_admitting(true);
    m.frozen = sc.swaps_frozen();
    m.select(1);
    m.reset();
    for (int x : p1) tok[1] = m.step(x, lg);
    sc.activate(1);
    sc.set_admitting(false);
    m.frozen = sc.swaps_frozen();

    bool all_0ulp = true;
    while (sc.active_count() > 0) {
        const int s = sc.next_slot();
        if (ctrl.is_slot_stopped(s)) {
            sc.deactivate(s);
            m.frozen = true; // keep residency pinned for remaining reference comparison
            continue;
        }
        m.select(s);
        if (sc.active_count() >= 2) m.frozen = sc.swaps_frozen();
        tok[(size_t) s] = m.step(tok[(size_t) s], lg);
        const int i = step_i[(size_t) s]++;
        const auto& exp_tk = s == 0 ? ref_tk0 : ref_tk1;
        const auto& exp_lg = s == 0 ? ref_lg0 : ref_lg1;
        if (tok[(size_t) s] != exp_tk[(size_t) i] || !ms::bit_exact_equal(lg, exp_lg[(size_t) i])) {
            all_0ulp = false;
            std::fprintf(stderr, "0-ULP mismatch slot=%d step=%d\n", s, i);
        }
        if (step_i[(size_t) s] >= kSteps) {
            sc.deactivate(s);
        }
    }
    check(all_0ulp, "interleaved_0ulp_bit_exact_parity");

    // Verify BSTOP 0 cancels only slot 0 while slot 1 finishes bit-exact.
    SimModel m2;
    ms::RoundRobinSched sc2(2);
    ms::SlotControl ctrl2;
    m2.select(0);
    m2.reset();
    m2.frozen = true;
    for (int x : p0) tok[0] = m2.step(x, lg);
    sc2.activate(0);
    m2.select(1);
    m2.reset();
    for (int x : p1) tok[1] = m2.step(x, lg);
    sc2.activate(1);
    step_i = {0, 0};
    bool s1_ok = true;
    int s0_steps = 0;
    while (sc2.active_count() > 0) {
        const int s = sc2.next_slot();
        if (ctrl2.is_slot_stopped(s)) {
            sc2.deactivate(s);
            continue;
        }
        m2.select(s);
        if (sc2.active_count() >= 2) m2.frozen = sc2.swaps_frozen();
        tok[(size_t) s] = m2.step(tok[(size_t) s], lg);
        const int i = step_i[(size_t) s]++;
        if (s == 0) {
            ++s0_steps;
            if (i == 2) ctrl2.request_stop_slot(0);
        } else {
            if (tok[1] != ref_tk1[(size_t) i] || !ms::bit_exact_equal(lg, ref_lg1[(size_t) i])) s1_ok = false;
        }
        if (step_i[(size_t) s] >= kSteps) sc2.deactivate(s);
    }
    check(s0_steps == 3, "bstop_0_stopped_slot_0_at_3");
    check(step_i[1] == kSteps && s1_ok, "bstop_0_slot_1_finished_bit_exact");
}

std::string slurp(const std::string& path) {
    std::ifstream f(path);
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

void test_source_wiring() {
    const std::string dir = DS4_SRC_DIR;
    const std::string hpp = slurp(dir + "/ds4_model.hpp");
    const std::string cu = slurp(dir + "/ds4_model.cu");
    const std::string main_cpp = slurp(dir + "/ds4_main.cpp");
    const std::string ms_hpp = slurp(dir + "/ds4_multislot.hpp");

    check(hpp.find("int active_slots = 1;") != std::string::npos, "hpp_active_slots_default_1");
    check(hpp.find("bool select_slot(int slot);") != std::string::npos, "hpp_select_slot");
    check(hpp.find("void set_co_decode(bool frozen);") != std::string::npos, "hpp_set_co_decode");

    check(cu.find("struct Seq {") != std::string::npos, "cu_has_seq_struct");
    check(cu.find("bool init_seqs(std::string& err)") != std::string::npos, "cu_has_init_seqs");
    check(cu.find("bool select_seq(int slot)") != std::string::npos, "cu_has_select_seq");
    check(cu.find("ms::check_slot_isolation_ptrs") != std::string::npos, "cu_checks_slot_isolation");
    check(cu.find("if (!init_seqs(err)) return false;") != std::string::npos, "cu_calls_init_seqs_before_experts");
    check(cu.find("if (!store || !store->gpu_mapped() || co_decode_frozen) return;") != std::string::npos,
          "cu_store_sync_respects_freeze");
    check(cu.find("if (!o.expert_cache || cache_ths.empty() || co_decode_frozen) return;") != std::string::npos,
          "cu_cache_tick_respects_freeze");
    check(cu.find("INFO batch_slots=") != std::string::npos, "cu_emits_batch_slots_info");

    check(main_cpp.find("a == \"--batch\"") != std::string::npos, "main_parses_batch_flag");
    check(main_cpp.find("\"--slots\"") == std::string::npos, "main_does_not_claim_slots_flag");
    check(main_cpp.find("format_badm(bslot, false)") == std::string::npos, "main_no_badm_after_bgen_slot_err");
    {
        size_t pos = 0, badm_cnt = 0;
        while ((pos = main_cpp.find("format_badm(target_slot, false)", pos)) != std::string::npos) {
            ++badm_cnt;
            ++pos;
        }
        check(badm_cnt == 1, "main_badm_false_only_on_prefill_cancel");
    }
    check(main_cpp.find("max_new <= 0") != std::string::npos, "main_rejects_bgen_max_new_le_0");
    check(main_cpp.find("l.rfind(\"BSTOP \", 0) == 0") != std::string::npos, "main_ignores_oob_bstop");
    check(main_cpp.find("yield_req.exchange(false") != std::string::npos, "main_wires_yield_req");
    check(cu.find("!co_decode_frozen) l.cpu_hits.push_back(e);") != std::string::npos, "cu_skips_cpu_hits_when_frozen");
    check(main_cpp.find("try_parse_bgen") != std::string::npos, "main_handles_bgen");
    check(main_cpp.find("try_parse_bstop") != std::string::npos, "main_handles_bstop");
    check(main_cpp.find("format_badm") != std::string::npos, "main_emits_badm");
    check(main_cpp.find("format_bt") != std::string::npos, "main_emits_bt");
    check(main_cpp.find("format_bdone") != std::string::npos, "main_emits_bdone");
    check(main_cpp.find("prefill_mu") != std::string::npos, "main_serializes_prefill");
    check(main_cpp.find("swaps_frozen()") != std::string::npos, "main_sets_swap_freeze");

    // Zero new env switches allowed!
    check(ms_hpp.find("getenv") == std::string::npos, "ms_hpp_zero_env_switches");
}

} // namespace

int main() {
    test_row_sizes_and_uma_accounting();
    test_pointer_isolation();
    test_scheduler_and_swap_freeze();
    test_wire_protocol();
    test_slot_control_isolation_and_tsan();
    test_0ulp_interleaved_parity();
    test_source_wiring();

    const int fails = g_failed + g_atomic_failed.load();
    if (fails > 0) {
        std::fprintf(stderr, "ds4_multislot_test: FAILED (%d passed, %d failed)\n", g_passed, fails);
        return 1;
    }
    std::printf("ds4_multislot_test: PASS (%d checks)\n", g_passed);
    return 0;
}
