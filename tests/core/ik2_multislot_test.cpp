// tests/core/ik2_multislot_test.cpp - Host-only unit + parity test for strata-ik2 multi-slot Q4 KV
// bind_slot(), BGEN/BGENI/BT/BDONE/BADM/BSTOP/BYIELD protocol adapter, and --check-batch comparator
// (unbiased-halo:ac313a).
//
// Zero CUDA/HIP/llama dependencies; verifies wire-format compatibility directly against
// frontend/multislot_router.hpp (MultiSlotRouter::parse_line / route_line).
//
// Compile & run (both g++-15 and clang++-21):
//   g++-15 -std=c++17 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined -Isrc/ik2 -Ifrontend tests/core/ik2_multislot_test.cpp -o /tmp/ik2_ms_test && /tmp/ik2_ms_test
//
// Planted negative controls (each must exit non-zero):
//   -DSTRATA_NEGCTL_IK2_BIND_SLOT_DROP_Q4
//   -DSTRATA_NEGCTL_IK2_BGEN_SKIP_BUSY_CHECK
//   -DSTRATA_NEGCTL_IK2_BGEN_BADM_INVERT
//   -DSTRATA_NEGCTL_IK2_BGEN_DROP_PROMPT_N
//   -DSTRATA_NEGCTL_IK2_BDONE_DROP_SPEC
//   -DSTRATA_NEGCTL_IK2_PAR_SPEC_UNBOUND_RECS
#include "../../frontend/multislot_router.hpp"
#include "../../src/ik2/ik2_multislot.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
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

struct FakeVisit {
    uint8_t *kc8 = nullptr, *vc8 = nullptr;
    uint8_t *kc4 = nullptr, *vc4 = nullptr;
    uint16_t *ksc4 = nullptr, *vsc4 = nullptr;
    uint16_t *kc = nullptr, *vc = nullptr;
    float *h_k = nullptr, *h_v = nullptr, *h_attn = nullptr, *h_mlp = nullptr;
    float *rec_old[4] = {}, *rec_x[4] = {};
};

struct FakeSlotVisit {
    uint8_t *kc8 = nullptr, *vc8 = nullptr;
    uint8_t *kc4 = nullptr, *vc4 = nullptr;
    uint16_t *ksc4 = nullptr, *vsc4 = nullptr;
    uint16_t *kc = nullptr, *vc = nullptr;
    float *h_k = nullptr, *h_v = nullptr, *h_attn = nullptr, *h_mlp = nullptr;
    float *rec_old[4] = {}, *rec_x[4] = {};
};

std::string strip_nl(std::string s) {
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) s.pop_back();
    return s;
}

void test_bind_slot_all_pointers_and_q4_isolation() {
    constexpr size_t kKV = 4;
    constexpr size_t kCtxSlot = 8;
    constexpr size_t kQ4Row = kKV * 64;
    constexpr size_t kQ4ScaleRow = kKV * 4;
    constexpr size_t kRing = 8;
    constexpr size_t kHist = 16;

    // Backing buffers for 2 slots: slot 0 and slot 1 share contiguous full-layer Q4/FP8/F16 buffers,
    // matching slots_init() in src/ik2/ik2_main.cu.
    std::vector<uint8_t> kc4_buf(2 * kCtxSlot * kQ4Row, 0x11);
    std::vector<uint8_t> vc4_buf(2 * kCtxSlot * kQ4Row, 0x22);
    std::vector<uint16_t> ksc4_buf(2 * kCtxSlot * kQ4ScaleRow, 0x1111);
    std::vector<uint16_t> vsc4_buf(2 * kCtxSlot * kQ4ScaleRow, 0x2222);
    std::vector<uint8_t> kc8_buf(2 * kRing, 0x33), vc8_buf(2 * kRing, 0x44);
    std::vector<uint16_t> kc_buf(2 * kRing, 0x3333), vc_buf(2 * kRing, 0x4444);
    std::vector<float> hk_buf(2 * kHist, 1.0f), hv_buf(2 * kHist, 2.0f);
    std::vector<float> ha_buf(2 * kHist, 3.0f), hm_buf(2 * kHist, 4.0f);
    std::vector<float> rec_old_buf(2 * 4 * kHist, 0.0f);
    std::vector<float> rec_x_buf(2 * 4 * kHist, 0.0f);

    FakeSlotVisit s0{
        kc8_buf.data(), vc8_buf.data(),
        kc4_buf.data(), vc4_buf.data(),
        ksc4_buf.data(), vsc4_buf.data(),
        kc_buf.data(), vc_buf.data(),
        hk_buf.data(), hv_buf.data(), ha_buf.data(), hm_buf.data(),
        {rec_old_buf.data() + 0 * kHist, rec_old_buf.data() + 1 * kHist,
         rec_old_buf.data() + 2 * kHist, rec_old_buf.data() + 3 * kHist},
        {rec_x_buf.data() + 0 * kHist, rec_x_buf.data() + 1 * kHist,
         rec_x_buf.data() + 2 * kHist, rec_x_buf.data() + 3 * kHist},
    };
    FakeSlotVisit s1{
        kc8_buf.data() + kRing, vc8_buf.data() + kRing,
        kc4_buf.data() + kCtxSlot * kQ4Row, vc4_buf.data() + kCtxSlot * kQ4Row,
        ksc4_buf.data() + kCtxSlot * kQ4ScaleRow, vsc4_buf.data() + kCtxSlot * kQ4ScaleRow,
        kc_buf.data() + kRing, vc_buf.data() + kRing,
        hk_buf.data() + kHist, hv_buf.data() + kHist, ha_buf.data() + kHist, hm_buf.data() + kHist,
        {rec_old_buf.data() + 4 * kHist, rec_old_buf.data() + 5 * kHist,
         rec_old_buf.data() + 6 * kHist, rec_old_buf.data() + 7 * kHist},
        {rec_x_buf.data() + 4 * kHist, rec_x_buf.data() + 5 * kHist,
         rec_x_buf.data() + 6 * kHist, rec_x_buf.data() + 7 * kHist},
    };

    // Start Visit pointed at slot 0 (matching initial M.V state after slots_init()).
    FakeVisit v{
        s0.kc8, s0.vc8, s0.kc4, s0.vc4, s0.ksc4, s0.vsc4,
        s0.kc, s0.vc, s0.h_k, s0.h_v, s0.h_attn, s0.h_mlp,
        {s0.rec_old[0], s0.rec_old[1], s0.rec_old[2], s0.rec_old[3]},
        {s0.rec_x[0], s0.rec_x[1], s0.rec_x[2], s0.rec_x[3]},
    };
    ik2::ms::bind_slot_visit(v, s0);
    check(v.kc8 == s0.kc8 && v.vc8 == s0.vc8, "bind_slot_s0_fp8");
    check(v.kc4 == s0.kc4 && v.vc4 == s0.vc4, "bind_slot_s0_q4_data");
    check(v.ksc4 == s0.ksc4 && v.vsc4 == s0.vsc4, "bind_slot_s0_q4_scales");
    check(v.kc == s0.kc && v.vc == s0.vc, "bind_slot_s0_f16");
    check(v.h_k == s0.h_k && v.h_v == s0.h_v && v.h_attn == s0.h_attn && v.h_mlp == s0.h_mlp,
          "bind_slot_s0_convs");
    check(v.rec_old[0] == s0.rec_old[0] && v.rec_old[1] == s0.rec_old[1] &&
              v.rec_old[2] == s0.rec_old[2] && v.rec_old[3] == s0.rec_old[3] &&
              v.rec_x[0] == s0.rec_x[0] && v.rec_x[1] == s0.rec_x[1] &&
              v.rec_x[2] == s0.rec_x[2] && v.rec_x[3] == s0.rec_x[3],
          "bind_slot_s0_recs");

    // Simulate solo Q4 KV prefill into slot 0.
    std::vector<uint8_t> solo_k0(kCtxSlot * kQ4Row), solo_v0(kCtxSlot * kQ4Row);
    std::vector<uint16_t> solo_ks0(kCtxSlot * kQ4ScaleRow), solo_vs0(kCtxSlot * kQ4ScaleRow);
    for (size_t i = 0; i < solo_k0.size(); ++i) {
        solo_k0[i] = (uint8_t) (0xA0 ^ (i & 0x3F));
        solo_v0[i] = (uint8_t) (0x50 ^ (i & 0x3F));
    }
    for (size_t i = 0; i < solo_ks0.size(); ++i) {
        solo_ks0[i] = (uint16_t) (0x3C00 + i);
        solo_vs0[i] = (uint16_t) (0x3800 + i);
    }
    std::memcpy(v.kc4, solo_k0.data(), solo_k0.size());
    std::memcpy(v.vc4, solo_v0.data(), solo_v0.size());
    std::memcpy(v.ksc4, solo_ks0.data(), solo_ks0.size() * 2);
    std::memcpy(v.vsc4, solo_vs0.data(), solo_vs0.size() * 2);

    // Switch to slot 1 and prefill a DIFFERENT pattern (distinct prompt length / content).
    ik2::ms::bind_slot_visit(v, s1);
    check(v.kc8 == s1.kc8 && v.vc8 == s1.vc8, "bind_slot_s1_fp8");
    check(v.kc4 == s1.kc4 && v.vc4 == s1.vc4, "bind_slot_s1_q4_data");
    check(v.ksc4 == s1.ksc4 && v.vsc4 == s1.vsc4, "bind_slot_s1_q4_scales");
    check(v.kc == s1.kc && v.vc == s1.vc, "bind_slot_s1_f16");
    check(v.h_k == s1.h_k && v.h_v == s1.h_v && v.h_attn == s1.h_attn && v.h_mlp == s1.h_mlp,
          "bind_slot_s1_convs");
    check(v.rec_old[0] == s1.rec_old[0] && v.rec_old[1] == s1.rec_old[1] &&
              v.rec_old[2] == s1.rec_old[2] && v.rec_old[3] == s1.rec_old[3] &&
              v.rec_x[0] == s1.rec_x[0] && v.rec_x[1] == s1.rec_x[1] &&
              v.rec_x[2] == s1.rec_x[2] && v.rec_x[3] == s1.rec_x[3],
          "bind_slot_s1_recs");

    std::vector<uint8_t> solo_k1(kCtxSlot * kQ4Row, 0xCC), solo_v1(kCtxSlot * kQ4Row, 0xDD);
    std::vector<uint16_t> solo_ks1(kCtxSlot * kQ4ScaleRow, 0x4200), solo_vs1(kCtxSlot * kQ4ScaleRow, 0x4300);
    std::memcpy(v.kc4, solo_k1.data(), solo_k1.size());
    std::memcpy(v.vc4, solo_v1.data(), solo_v1.size());
    std::memcpy(v.ksc4, solo_ks1.data(), solo_ks1.size() * 2);
    std::memcpy(v.vsc4, solo_vs1.data(), solo_vs1.size() * 2);

    // 0-ULP byte-exactness: slot 0 Q4 KV MUST be untouched, slot 1 Q4 KV MUST match solo_k1/v1.
    check(std::memcmp(s0.kc4, solo_k0.data(), solo_k0.size()) == 0, "q4_s0_kc4_uncorrupted");
    check(std::memcmp(s0.vc4, solo_v0.data(), solo_v0.size()) == 0, "q4_s0_vc4_uncorrupted");
    check(std::memcmp(s0.ksc4, solo_ks0.data(), solo_ks0.size() * 2) == 0, "q4_s0_ksc4_uncorrupted");
    check(std::memcmp(s0.vsc4, solo_vs0.data(), solo_vs0.size() * 2) == 0, "q4_s0_vsc4_uncorrupted");
    check(std::memcmp(s1.kc4, solo_k1.data(), solo_k1.size()) == 0, "q4_s1_kc4_exact");
    check(std::memcmp(s1.vc4, solo_v1.data(), solo_v1.size()) == 0, "q4_s1_vc4_exact");
    check(std::memcmp(s1.ksc4, solo_ks1.data(), solo_ks1.size() * 2) == 0, "q4_s1_ksc4_exact");
    check(std::memcmp(s1.vsc4, solo_vs1.data(), solo_vs1.size() * 2) == 0, "q4_s1_vsc4_exact");
}

void test_info_and_command_parser() {
    check(ik2::ms::info_batch_slots(1) == 0, "info_batch_slots_solo");
    check(ik2::ms::info_batch_slots(2) == 2, "info_batch_slots_2");
    check(ik2::ms::info_batch_slots(8) == 8, "info_batch_slots_8");

    ik2::ms::ParCommand cmd;

    // Valid BGEN (greedy + sampling + head_vocab)
    check(ik2::ms::parse_par_command("BGEN 0 32 10,20,30", 4, 0u, cmd), "parse_bgen_greedy_ok");
    check(cmd.kind == ik2::ms::ParCmdKind::BGEN && cmd.bgen && !cmd.has_images &&
              cmd.slot == 0 && cmd.max_new == 32 && cmd.ids_str == "10,20,30" && cmd.temp == 0.0,
          "parse_bgen_greedy_fields");

    check(ik2::ms::parse_par_command(
              "BGEN 2 16 temperature=0.7 top_p=0.9 top_k=40 seed=42 head_vocab=subset 1,2,3,4",
              4, 0x3u, cmd),
          "parse_bgen_sampled_ok");
    check(cmd.slot == 2 && cmd.max_new == 16 && cmd.top_k == 40 && cmd.seed == 42 &&
              cmd.hv_req == 0 && cmd.ids_str == "1,2,3,4" && cmd.temp > 0.69 && cmd.top_p > 0.89,
          "parse_bgen_sampled_fields");

    // Valid BGENI with picture path
    check(ik2::ms::parse_par_command("BGENI 1 8 head_vocab=auto /tmp/img.sve 5,6,7", 4, 0u, cmd),
          "parse_bgeni_ok");
    check(cmd.kind == ik2::ms::ParCmdKind::BGENI && cmd.bgen && cmd.has_images &&
              cmd.slot == 1 && cmd.emb_path == "/tmp/img.sve" && cmd.ids_str == "5,6,7" && cmd.hv_req == -1,
          "parse_bgeni_fields");

    // BGEN invalid slot / busy slot / max_new=0 / bad syntax
    check(!ik2::ms::parse_par_command("BGEN 4 10 1,2,3", 4, 0u, cmd), "parse_bgen_oob_slot_fail");
    check(!ik2::ms::parse_par_command("BGEN -1 10 1,2,3", 4, 0u, cmd), "parse_bgen_neg_slot_fail");
    check(!ik2::ms::parse_par_command("BGEN 1 10 1,2,3", 4, 0x2u, cmd), "parse_bgen_busy_slot_fail");
    check(!ik2::ms::parse_par_command("BGEN 0 0 1,2,3", 4, 0u, cmd), "parse_bgen_zero_max_new_fail");
    check(!ik2::ms::parse_par_command("BGEN abc 10 1,2,3", 4, 0u, cmd), "parse_bgen_bad_slot_fail");

    // Legacy rid= GEN / GENI still work untouched
    check(ik2::ms::parse_par_command("GEN 20 rid=7 temperature=0.5 9,8,7", 4, 0xFu, cmd), "parse_legacy_gen_ok");
    check(cmd.kind == ik2::ms::ParCmdKind::GEN && !cmd.bgen && cmd.rid == 7 && cmd.max_new == 20 &&
              cmd.ids_str == "9,8,7",
          "parse_legacy_gen_fields");

    // BSTOP / BYIELD / STOP / QUIT
    check(ik2::ms::parse_par_command("BSTOP 3", 4, 0u, cmd) && cmd.kind == ik2::ms::ParCmdKind::BSTOP && cmd.slot == 3,
          "parse_bstop_valid");
    check(!ik2::ms::parse_par_command("BSTOP 4", 4, 0u, cmd), "parse_bstop_oob_fail");
    check(ik2::ms::parse_par_command("BYIELD", 4, 0u, cmd) && cmd.kind == ik2::ms::ParCmdKind::BYIELD,
          "parse_byield");
    check(ik2::ms::parse_par_command("STOP", 4, 0u, cmd) && cmd.kind == ik2::ms::ParCmdKind::STOP && cmd.stop_all,
          "parse_stop_all");
    check(ik2::ms::parse_par_command("STOP 99", 4, 0u, cmd) && cmd.kind == ik2::ms::ParCmdKind::STOP &&
              !cmd.stop_all && cmd.rid == 99,
          "parse_stop_rid");
    check(ik2::ms::parse_par_command("QUIT", 4, 0u, cmd) && cmd.kind == ik2::ms::ParCmdKind::QUIT,
          "parse_quit");
}

void test_admit_step_decisions_and_router_roundtrip() {
    // Admission decisions
    auto d1 = ik2::ms::decide_bgen_admit(false, false, 8, 10, 4096);
    check(d1.goes_on && std::strcmp(d1.finish, "length") == 0, "admit_normal_continues");

    auto d2 = ik2::ms::decide_bgen_admit(false, false, 1, 10, 4096);
    check(!d2.goes_on && std::strcmp(d2.finish, "length") == 0, "admit_max1_stops_length");

    auto d3 = ik2::ms::decide_bgen_admit(true, false, 8, 10, 4096);
    check(!d3.goes_on && std::strcmp(d3.finish, "stop") == 0, "admit_eos_stops");

    auto d4 = ik2::ms::decide_bgen_admit(true, false, 1, 10, 4096);
    check(!d4.goes_on && std::strcmp(d4.finish, "stop") == 0, "admit_eos_max1_stop");

    auto d5 = ik2::ms::decide_bgen_admit(false, true, 8, 10, 4096);
    check(!d5.goes_on && std::strcmp(d5.finish, "cancel") == 0, "admit_cancel");

    auto d6 = ik2::ms::decide_bgen_admit(false, false, 8, 4095, 4096);
    check(!d6.goes_on && std::strcmp(d6.finish, "length") == 0, "admit_ctx_limit_stops");

    auto d7 = ik2::ms::decide_bgen_admit(false, false, 8, 4094, 4096);
    check(d7.goes_on, "admit_ctx_exact_fit_continues");

    // Step finish decisions
    check(ik2::ms::decide_bgen_step_finish(false, false, 2, 8, 11, 4096) == nullptr, "step_continue");
    check(std::strcmp(ik2::ms::decide_bgen_step_finish(true, false, 2, 8, 11, 4096), "stop") == 0, "step_eos");
    check(std::strcmp(ik2::ms::decide_bgen_step_finish(false, true, 2, 8, 11, 4096), "cancel") == 0, "step_cancel");
    check(std::strcmp(ik2::ms::decide_bgen_step_finish(false, false, 8, 8, 11, 4096), "length") == 0, "step_length");
    check(std::strcmp(ik2::ms::decide_bgen_step_finish(false, false, 2, 8, 4095, 4096), "length") == 0, "step_ctx");

    // Wire-format round-trip against frontend/multislot_router.hpp
    strata_frontend::MultiSlotRouter router(2);
    check(router.try_admit(0, 101, 4), "router_admit_s0");
    check(router.try_admit(1, 102, 1), "router_admit_s1");

    const std::string done0 = strip_nl(ik2::ms::format_bgen_done(1, 12, 10.5, 0.0, "length", 3, 128, 128));
    long long d_prod = 0, d_prompt = 0;
    double d_pms = 0, d_dms = 0;
    char d_fin[32] = {};
    const int d_got = std::sscanf(done0.c_str(), "DONE %lld %lld %lf %lf %31s",
                                  &d_prod, &d_prompt, &d_pms, &d_dms, d_fin);
    check(d_got == 5 && d_prod == 1 && d_prompt == 12 && std::strcmp(d_fin, "length") == 0,
          "wire_done_preserves_prompt_n");

    const std::string pp = strip_nl(ik2::ms::format_bgen_pp(12, 12, 10.5, 1142.8, 0));
    long long pp_done = 0, pp_tot = 0;
    check(std::sscanf(pp.c_str(), "PP %lld %lld", &pp_done, &pp_tot) == 2 && pp_done == 12 && pp_tot == 12,
          "wire_pp_format");

    const std::string t0 = strip_nl(ik2::ms::format_bgen_first_token(9707));
    check(t0 == "T 9707", "wire_first_token_format");

    // Slot 0: BADM 0 1 -> BT 0 11 -> BDONE 0 4 length 25.0
    auto ev = router.route_line(strip_nl(ik2::ms::format_badm(0, true)));
    check(ev.kind == strata_frontend::MultiSlotEventKind::ADM_OK && ev.slot == 0 &&
              router.get(0)->state == strata_frontend::MultiSlotState::ACTIVE,
          "wire_badm_1_activates_slot0");

    ev = router.route_line(strip_nl(ik2::ms::format_bt(0, 11)));
    check(ev.kind == strata_frontend::MultiSlotEventKind::TOKEN && ev.slot == 0 && ev.token == 11,
          "wire_bt_token_parsed");

    ev = router.route_line(strip_nl(ik2::ms::format_bdone(0, 4, "length", 25.0)));
    check(ev.kind == strata_frontend::MultiSlotEventKind::DONE && ev.slot == 0 &&
              ev.produced == 4 && ev.finish == "length" &&
              ev.draft_accepted == 0 && ev.draft_offered == 0 && !ev.has_verify_steps &&
              router.get(0)->state == strata_frontend::MultiSlotState::FREE,
          "wire_bdone_releases_slot0");

    // 7-field BDONE with speculative telemetry (backward-compatible extension)
    check(router.try_admit(0, 103, 12), "router_admit_s0_spec");
    const std::string bdone_spec = strip_nl(ik2::ms::format_bdone(0, 12, "stop", 45.6, 7, 9, 4));
    check(bdone_spec == "BDONE 0 12 stop 45.6 7 9 4", "wire_bdone_spec_7field_format");
    ev = router.route_line(bdone_spec);
    check(ev.kind == strata_frontend::MultiSlotEventKind::DONE && ev.slot == 0 &&
              ev.produced == 12 && ev.finish == "stop" &&
              ev.draft_accepted == 7 && ev.draft_offered == 9 &&
              ev.verify_steps == 4 && ev.has_verify_steps &&
              router.get(0)->state == strata_frontend::MultiSlotState::FREE,
          "wire_bdone_spec_7field_parsed");

    // Slot 1: max_new=1 -> BADM 1 0 releases cleanly
    ev = router.route_line(strip_nl(ik2::ms::format_badm(1, false)));
    check(ev.kind == strata_frontend::MultiSlotEventKind::ADM_REFUSED && ev.slot == 1 &&
              router.get(1)->state == strata_frontend::MultiSlotState::FREE,
          "wire_badm_0_releases_slot1");
}

void test_check_batch_helpers() {
    const std::vector<int> base = {10, 20, 30, 40, 50};
    auto prompts = ik2::ms::make_check_batch_prompts(base, 3);
    check(prompts.size() == 3 && prompts[0].size() == 5 && prompts[1].size() == 4 && prompts[2].size() == 3,
          "check_batch_prompts_distinct_lengths");
    check(prompts[1][0] == 20 && prompts[2][0] == 30, "check_batch_prompts_values");
    check(ik2::ms::make_check_batch_prompts(base, 6).empty(), "check_batch_prompts_too_short_empty");

    std::vector<std::vector<int>> want = {{1, 2, 3, 4}, {5, 6, 7, 8}};
    std::vector<std::vector<int>> got_ok = {{1, 2, 3, 4}, {5, 6, 7, 8}};
    auto r_ok = ik2::ms::compare_batch_tokens(want, got_ok, 4);
    check(r_ok.ok && r_ok.matched[0] == 4 && r_ok.matched[1] == 4 && r_ok.first_bad_slot == -1,
          "check_batch_compare_pass");

    std::vector<std::vector<int>> got_bad = {{1, 2, 3, 4}, {5, 6, 99, 8}};
    auto r_bad = ik2::ms::compare_batch_tokens(want, got_bad, 4);
    check(!r_bad.ok && r_bad.matched[0] == 4 && r_bad.matched[1] == 2 &&
              r_bad.first_bad_slot == 1 && r_bad.first_bad_pos == 2,
          "check_batch_compare_detects_divergence");
}

}   // namespace

int main() {
    test_bind_slot_all_pointers_and_q4_isolation();
    test_info_and_command_parser();
    test_admit_step_decisions_and_router_roundtrip();
    test_check_batch_helpers();

    std::printf("ik2_multislot_test: %d/%d passed\n", g_passed, g_passed + g_failed);
    return g_failed == 0 ? 0 : 1;
}
