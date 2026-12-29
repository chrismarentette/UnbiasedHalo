// tests/program/merge_first_test.cpp - host-only unit test for merge_first decision gate (c18d7c / 1a).
#include "strata/program/merge_first.hpp"

#include <cstdio>

namespace {

int g_fail = 0;

#define CHECK(cond, msg)                                                                   \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, (msg));                   \
            ++g_fail;                                                                      \
        }                                                                                  \
    } while (0)

using strata::program::merge_first::MergeFirstInputs;
using strata::program::merge_first::merge_from_decision;
using strata::program::merge_first::merged_window_mtp_tokens;
using strata::program::merge_first::parse_merge_first_env;

MergeFirstInputs base_valid() {
    MergeFirstInputs in;
    in.env_on = true;
    in.is_serve = true;
    in.admit_slot = 0;
    in.max_new = 1;
    in.batch_mtp = false;
    in.pipe = false;
    in.a0 = 100;
    in.to = 104;
    in.n = 105;
    in.turn_at = -1;
    in.root_at = -1;
    in.message_at = -1;
    in.pin_at = -1;
    in.has_embd_rows = false;
    in.kvg_on = false;
    in.peer_valid = false;
    in.remote_caches = false;
    in.remote_opt = false;
    in.fs_swap = false;
    in.logpos_on = false;
    in.host_res_empty = false;
    in.pending_empty = true;
    in.has_unresident = false;
    in.all_stages_ar_live = true;
    in.loop_passes_match = true;
    in.min_stage_max_t = 8;
    in.max_t_cap = 8;
    return in;
}

}  // namespace

int main() {
    // 1-3: parse_merge_first_env default-on with explicit =0 opt-out
    CHECK(parse_merge_first_env(nullptr) == true, "env unset defaults to true");
    CHECK(parse_merge_first_env("1") == true, "env=1 is true");
    CHECK(parse_merge_first_env("0") == false, "env=0 opts out");

    // 4: baseline valid batch admission folds entire short tail (n - mt = 97, max(a0=100, 97) = 100)
    {
        auto in = base_valid();
        CHECK(merge_from_decision(in) == 100, "short tail <= mt folds from a0");
    }
    // 5: tail longer than mt folds only last mt tokens
    {
        auto in = base_valid();
        in.a0 = 50;
        CHECK(merge_from_decision(in) == 97, "long tail folds only last mt=8 tokens");
    }
    // 6: solo --serve multi-turn agentic request with max_new > 1 folds cleanly
    {
        auto in = base_valid();
        in.admit_slot = -1;
        in.max_new = 256;
        in.is_serve = true;
        CHECK(merge_from_decision(in) == 100, "solo --serve max_new=256 folds");
    }
    // 7: non-serve solo request rejected
    {
        auto in = base_valid();
        in.admit_slot = -1;
        in.is_serve = false;
        in.max_new = 256;
        CHECK(merge_from_decision(in) == -1, "non-serve solo rejected");
    }
    // 8: batch admission with max_new != 1 rejected
    {
        auto in = base_valid();
        in.admit_slot = 1;
        in.max_new = 10;
        CHECK(merge_from_decision(in) == -1, "admit_slot with max_new!=1 rejected");
    }
    // 9: max_new <= 0 rejected
    {
        auto in = base_valid();
        in.admit_slot = -1;
        in.max_new = 0;
        CHECK(merge_from_decision(in) == -1, "max_new=0 rejected");
    }
    // 10: env_on=false rejected
    {
        auto in = base_valid();
        in.env_on = false;
        CHECK(merge_from_decision(in) == -1, "env_on=false rejected");
    }
    // 11: batch_mtp rejected
    {
        auto in = base_valid();
        in.batch_mtp = true;
        CHECK(merge_from_decision(in) == -1, "batch_mtp rejected");
    }
    // 12: pipe rejected
    {
        auto in = base_valid();
        in.pipe = true;
        CHECK(merge_from_decision(in) == -1, "pipe rejected");
    }
    // 13: not final part (to != n-1) rejected
    {
        auto in = base_valid();
        in.to = 103;
        CHECK(merge_from_decision(in) == -1, "non-final part rejected");
    }
    // 14-17: checkpoint cut boundaries rejected
    {
        auto in = base_valid();
        in.turn_at = in.to;
        CHECK(merge_from_decision(in) == -1, "turn_at cut rejected");
    }
    {
        auto in = base_valid();
        in.root_at = in.to;
        CHECK(merge_from_decision(in) == -1, "root_at cut rejected");
    }
    {
        auto in = base_valid();
        in.message_at = in.to;
        CHECK(merge_from_decision(in) == -1, "message_at cut rejected");
    }
    {
        auto in = base_valid();
        in.pin_at = in.to;
        CHECK(merge_from_decision(in) == -1, "pin_at cut rejected");
    }
    // 18-24: unsupported modes rejected
    {
        auto in = base_valid();
        in.has_embd_rows = true;
        CHECK(merge_from_decision(in) == -1, "embd_rows rejected");
    }
    {
        auto in = base_valid();
        in.kvg_on = true;
        CHECK(merge_from_decision(in) == -1, "kvg_on rejected");
    }
    {
        auto in = base_valid();
        in.peer_valid = true;
        CHECK(merge_from_decision(in) == -1, "peer_valid rejected");
    }
    {
        auto in = base_valid();
        in.remote_caches = true;
        CHECK(merge_from_decision(in) == -1, "remote_caches rejected");
    }
    {
        auto in = base_valid();
        in.remote_opt = true;
        CHECK(merge_from_decision(in) == -1, "remote_opt rejected");
    }
    {
        auto in = base_valid();
        in.fs_swap = true;
        CHECK(merge_from_decision(in) == -1, "fs_swap rejected");
    }
    {
        auto in = base_valid();
        in.logpos_on = true;
        CHECK(merge_from_decision(in) == -1, "logpos_on rejected");
    }
    // 25-28: residency / loan / ar_live / loop_passes invariants
    {
        auto in = base_valid();
        in.host_res_empty = true;
        CHECK(merge_from_decision(in) == -1, "host_res_empty rejected");
    }
    {
        auto in = base_valid();
        in.pending_empty = false;
        CHECK(merge_from_decision(in) == -1, "pending non-empty rejected");
    }
    {
        auto in = base_valid();
        in.has_unresident = true;
        CHECK(merge_from_decision(in) == -1, "unresident host_res rejected");
    }
    {
        auto in = base_valid();
        in.all_stages_ar_live = false;
        CHECK(merge_from_decision(in) == -1, "not all_stages_ar_live rejected");
    }
    {
        auto in = base_valid();
        in.loop_passes_match = false;
        CHECK(merge_from_decision(in) == -1, "loop_passes mismatch rejected");
    }
    // 29-30: mt bounds
    {
        auto in = base_valid();
        in.min_stage_max_t = 1;
        CHECK(merge_from_decision(in) == -1, "min_stage_max_t < 2 rejected");
    }
    {
        auto in = base_valid();
        in.a0 = 50;
        in.min_stage_max_t = 4;
        CHECK(merge_from_decision(in) == 101, "min_stage_max_t=4 caps fold window");
    }
    // 31-33: mtp_max_t clamp when mtp_active is true
    {
        auto in = base_valid();
        in.a0 = 50;
        in.min_stage_max_t = 8;
        in.max_t_cap = 8;
        in.mtp_active = true;
        in.mtp_max_t = 5;
        CHECK(merge_from_decision(in) == 100, "mtp_active clamps fold window to mtp_max_t=5");
    }
    {
        auto in = base_valid();
        in.mtp_active = true;
        in.mtp_max_t = 1;
        CHECK(merge_from_decision(in) == -1, "mtp_active with mtp_max_t < 2 rejected");
    }
    {
        auto in = base_valid();
        in.a0 = 50;
        in.mtp_active = false;
        in.mtp_max_t = 1;
        CHECK(merge_from_decision(in) == 97, "mtp_max_t ignored when mtp_active=false");
    }
    // 34: merged window-0 committed MTP token sequence uses prompt window[1..T-1] + emitted outv[T-1]
    {
        const int32_t window[4] = {10, 20, 30, 40};
        const int32_t emitted = 99;
        const auto toks = merged_window_mtp_tokens(window, 4, emitted);
        CHECK(toks.size() == 4, "merged_window_mtp_tokens length == T");
        CHECK(toks.size() == 4 && toks[0] == 20 && toks[1] == 30 && toks[2] == 40 && toks[3] == 99,
              "merged_window_mtp_tokens == [window[1..T-1], emitted]");
    }

    std::printf("merge_first_test: %s (failures=%d)\n", g_fail == 0 ? "PASS" : "FAIL", g_fail);
    return g_fail == 0 ? 0 : 1;
}
