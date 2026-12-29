// tests/test_nc_decode_step1_head_q8.cpp - Regression test + RED negctl for Wave-5
// strata-nemochonk-pr decode-step-1 stale d_act_q8 bug (unbiased-halo:cc22bd).
//
// Root cause: 6ebafa replaced temporary `m.loaded = false` during MTP verify with per-slot
// `sl.skip_mtp_update = true`, but forward_input_impl's `head_q8` gate kept checking only
// `!impl_->mtp.loaded`. During MTP verify (Vlen <= 6, mtp_loaded=true, skip_mtp_update=true),
// nc_wide_read_rmsnorm skipped fusing Q8_1 quantization into gl.d_act_q8 while step_mtp_impl's
// v_head_q8/v_short_q8 still read gl.d_act_q8 -> stale MoE/FFN bytes -> garbage logits / EOS on
// decode step 1 (even in --batch 1) and solo-vs-multi divergence at first_diff_idx=1 in --check-batch 2.
//
// Zero CUDA/HIP dependencies; compiles cleanly under g++-15 and clang++-21 with:
//   -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined -pthread
//
// Planted negative control (MUST exit non-zero / RED):
//   -DSTRATA_NEGCTL_NC_HEAD_Q8_IGNORE_SKIP_MTP
#include "nc_multislot.hpp"

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#ifndef NC_SRC_DIR
#define NC_SRC_DIR "third_party/strata-nemochonk/src/nemochonk"
#endif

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

std::string slurp(const std::string& path) {
    std::ifstream ifs(path);
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

using strata::nemochonk::nc_should_prequant_head_q8;
using strata::nemochonk::nc_should_update_mtp;

void test_truth_table() {
    // Exhaustively verify the invariant:
    //   head_q8 is fused iff (chunk <= 6 && is_last_chunk && !nc_should_update_mtp && head_is_kquant).
    for (int chunk : {1, 2, 3, 5, 6, 7, 15, 19, 4096}) {
        for (int is_last = 0; is_last <= 1; ++is_last) {
            for (int has_tok = 0; has_tok <= 1; ++has_tok) {
                for (int mtp_loaded = 0; mtp_loaded <= 1; ++mtp_loaded) {
                    for (int skip_mtp = 0; skip_mtp <= 1; ++skip_mtp) {
                        for (int kquant = 0; kquant <= 1; ++kquant) {
                            const bool mtp_upd = nc_should_update_mtp(has_tok != 0, mtp_loaded != 0, skip_mtp != 0);
                            const bool expect_q8 = (chunk <= 6) && (is_last != 0) && !mtp_upd && (kquant != 0);
                            const bool got_q8 = nc_should_prequant_head_q8(
                                chunk, is_last != 0, has_tok != 0, mtp_loaded != 0, skip_mtp != 0, kquant != 0);
                            if (got_q8 != expect_q8) {
                                std::fprintf(stderr,
                                             "FAIL [truth_table] chunk=%d last=%d tok=%d mtp=%d skip=%d kq=%d got=%d exp=%d\n",
                                             chunk, is_last, has_tok, mtp_loaded, skip_mtp, kquant,
                                             (int)got_q8, (int)expect_q8);
                                ++g_failed;
                            } else {
                                ++g_passed;
                            }
                        }
                    }
                }
            }
        }
    }
}

void test_verify_step1_lifecycle_simulation() {
    // Simulate a slot's d_act_q8 buffer across:
    //   1. Prefill (chunk=19, mtp_loaded=true, skip_mtp_update=false) -> head_q8 NOT fused
    //   2. MTP draft (chunk=1, mtp_loaded=true, skip_mtp_update=false) -> MTP runs, clobbers d_act_q8
    //   3. MTP verify (Vlen=1..6, mtp_loaded=true, skip_mtp_update=true) -> MUST fuse head_q8 into d_act_q8
    //      before step_mtp_impl passes v_head_q8=d_act_q8 (or v_short_q8=d_act_q8) to lm_head!
    constexpr uint32_t kStaleMoeTag = 0xDEADBEEFu;
    constexpr uint32_t kFreshFinalHTag = 0xC0FFEE01u;
    constexpr uint32_t kMtpClobberTag = 0xBAD0F00Du;

    auto run_slot = [&](int slot_id, int prefill_len, int verify_len) {
        uint32_t d_act_q8 = kStaleMoeTag ^ static_cast<uint32_t>(slot_id * 0x100);

        // 1. Prefill: chunk > 6, mtp_loaded=true, skip_mtp_update=false.
        const bool pf_q8 = nc_should_prequant_head_q8(prefill_len, true, true, true, false, true);
        const bool pf_mtp = nc_should_update_mtp(true, true, false);
        check(!pf_q8, "sim_prefill_no_head_q8");
        check(pf_mtp, "sim_prefill_updates_mtp");
        if (pf_mtp) d_act_q8 = kMtpClobberTag;

        // 2. Verify (decode step 1): Vlen <= 6, mtp_loaded=true, skip_mtp_update=true.
        // Last block MoE/FFN leaves stale bytes in d_act_q8.
        d_act_q8 = kStaleMoeTag ^ static_cast<uint32_t>(slot_id * 0x100);
        const bool v_q8 = nc_should_prequant_head_q8(verify_len, true, true, true, true, true);
        const bool v_mtp = nc_should_update_mtp(true, true, true);
        check(v_q8, "sim_verify_fuses_head_q8");
        check(!v_mtp, "sim_verify_skips_mtp_update");
        if (v_q8) d_act_q8 = kFreshFinalHTag;
        if (v_mtp) d_act_q8 = kMtpClobberTag;

        // step_mtp_impl passes v_head_q8 = gl.d_act_q8 and v_short_q8 = gl.d_act_q8 for verify_len <= 6.
        check(d_act_q8 == kFreshFinalHTag, "sim_verify_lm_head_reads_fresh_q8");
    };

    // --batch 1 (new_1slot.log: pp=19, pp=15)
    run_slot(0, 19, 6);
    run_slot(0, 15, 6);
    // --batch 2 (check_batch_2.log: slot0 len=16, slot1 len=20, verify Vlen=1..6)
    for (int vlen = 1; vlen <= 6; ++vlen) {
        run_slot(0, 16, vlen);
        run_slot(1, 20, vlen);
    }

    // Plain decode fallback with MTP loaded (skip_mtp_update=false, chunk=1):
    // MTP update runs immediately after nc_wide_read_rmsnorm, so head_q8 MUST be nullptr.
    check(!nc_should_prequant_head_q8(1, true, true, true, false, true),
          "sim_plain_decode_with_mtp_does_not_prequant");
    // Plain decode with MTP off (mtp_loaded=false, chunk=1): head_q8 MUST fuse.
    check(nc_should_prequant_head_q8(1, true, true, false, false, true),
          "sim_plain_decode_without_mtp_prequants");
    // Non-kquant head (BF16/FP8): head_q8 MUST be nullptr even during verify.
    check(!nc_should_prequant_head_q8(6, true, true, true, true, false),
          "sim_non_kquant_verify_no_head_q8");
    // Non-last chunk: head_q8 MUST be nullptr.
    check(!nc_should_prequant_head_q8(6, false, true, true, true, true),
          "sim_non_last_chunk_no_head_q8");
}

void test_source_wiring() {
    const std::string eng_cu = slurp(std::string(NC_SRC_DIR) + "/nc_engine.cu");
    check(!eng_cu.empty(), "src_engine_cu_readable");

    check(eng_cu.find("nc_should_update_mtp(token_ids != nullptr, impl_->mtp.loaded, sl.skip_mtp_update)") !=
              std::string::npos,
          "src_uses_nc_should_update_mtp");
    check(eng_cu.find("nc_should_prequant_head_q8(") != std::string::npos,
          "src_uses_nc_should_prequant_head_q8");
    check(eng_cu.find("(!token_ids || !impl_->mtp.loaded)") == std::string::npos,
          "src_no_legacy_head_q8_bypass_missing_skip_mtp");
    check(eng_cu.find("if (do_mtp_update) {") != std::string::npos,
          "src_mtp_update_branch_uses_do_mtp_update");
    check(eng_cu.find("sl.skip_mtp_update = true;") != std::string::npos &&
              eng_cu.find("sl.skip_mtp_update = false;") != std::string::npos,
          "src_step_mtp_toggles_skip_mtp_update");
    // Verify consumers remain intact and aligned with chunk <= 6 prequant.
    check(eng_cu.find("const uint8_t* v_head_q8 = (rows <= 6 && impl_->is_gguf && nc_qtype_is_kquant(gl_shared.output_w.qtype)) ? gl.d_act_q8 : nullptr;") !=
              std::string::npos,
          "src_v_head_q8_consumer_aligned");
    check(eng_cu.find("const uint8_t* v_short_q8 = (Vlen <= 6 && impl_->is_gguf && gl_shared.head_vocab_active &&") !=
              std::string::npos,
          "src_v_short_q8_consumer_aligned");
    // Zero new __global__ kernels in nc_multislot.hpp / nc_engine.cu check:
    const std::string ms_hpp = slurp(std::string(NC_SRC_DIR) + "/nc_multislot.hpp");
    check(ms_hpp.find("__global__") == std::string::npos, "src_multislot_zero_global_kernels");
}

}  // namespace

int main() {
    test_truth_table();
    test_verify_step1_lifecycle_simulation();
    test_source_wiring();
    std::printf("nc_decode_step1_head_q8: %d passed, %d failed\n", g_passed, g_failed);
    return (g_failed == 0) ? 0 : 1;
}
