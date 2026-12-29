// tests/core/q36_gdn_group_policy_test.cpp - unbiased-halo:1b7c89: the host gate for the grouped packed
// Q8_0 launch eligibility behind Qwen3.6 GDN's attn_qkv + attn_gate (zg) pair. Pure host, CPU only, no GPU:
// it includes include/strata/qwen35/q36_gdn_group_policy.hpp directly (ZERO shadow copies) and pins
//   1. the real Qwen3.6-35B GDN shapes (qkv 10240x2048, zg 6144x2048, the engine's kGemmT = 8): T 1..8
//      eligible, T 0 / 9 not;
//   2. the eligibility boundaries on both sides, mirroring native_q8_0_packed_eligible EXACTLY
//      (src/kernels/cuda/native_mmvq.cu: n_in / 32 >= 2 * WARPS * WARP / 8 = 32 blocks, NOT 64;
//      n_in <= Q8P_PERSIST_MAX_IN = 4096; n_out >= 2048) and q8_packed_group_eligible's ncols 1..8;
//   3. the suppressions: non-Q8_0 type, mismatched k, n_out 2047, k 4128, k % 32 != 0;
//   4. the engine's verify convention: STRATA_Q36_VERIFY never bypasses the grouped path (the flag does
//      not change eligibility - q36_gdn_group_policy.hpp's documented convention);
//   5. the two planted negative controls - a gate whose controls never went RED proves nothing:
//        g++/clang++ -DSTRATA_NEGCTL_Q36_ALLOW_T9   must exit NON-ZERO (the T ceiling broken)
//        g++/clang++ -DSTRATA_NEGCTL_Q36_SKIP_TYPE  must exit NON-ZERO (the Q8_0 type check broken)
#include "strata/qwen35/q36_gdn_group_policy.hpp"

#include <cstdio>
#include <cstdlib>

using namespace strata::qwen35;

namespace {

int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", label);
        std::exit(1);
    }
}

// The engine's decode-batch ceiling (src/qwen35/q36_engine.cu's kGemmT) and the real Qwen3.6-35B GDN pair:
// attn_qkv 10240x2048 (n_out = ssm_conv_channels, n_in = n_embd), attn_gate 6144x2048 (n_out = ssm_value_dim).
constexpr int kGemmT = 8;
constexpr int kQkvN = 10240, kZgN = 6144, kK = 2048;

bool eligible(int T, bool verify_mode = false) {
    return q36_gdn_qkv_zg_group_eligible(kGgmlTypeQ8_0, kGgmlTypeQ8_0, kK, kK, kQkvN, kZgN, T, kGemmT,
                                         verify_mode);
}

void test_real_shapes() {
    for (int T = 1; T <= kGemmT; ++T) check(eligible(T), "real GDN pair, T 1..8 eligible");
    check(!eligible(0), "T 0 ineligible (no rows: apply() never runs with T 0)");
    check(!eligible(kGemmT + 1), "T 9 ineligible (above kGemmT: the engine runs the FP16 GEMM path)");
}

void test_boundaries() {
    // q36_gdn_qkv_zg_group_eligible mirrors native_q8_0_packed_eligible exactly (native_mmvq.cu):
    // n_in > 0, n_in % 32 == 0, n_in / 32 >= 32 (2 * WARPS * WARP / 8, WARPS = 4, WARP = 32 - NOT 64),
    // n_in <= 4096, n_out >= 2048.
    check(q36_gdn_qkv_zg_group_eligible(8, 8, 1024, 1024, kQkvN, kZgN, 1, kGemmT, false),
          "k 1024 (32 blocks, the real floor) eligible");
    check(!q36_gdn_qkv_zg_group_eligible(8, 8, 992, 992, kQkvN, kZgN, 1, kGemmT, false),
          "k 992 (31 blocks) ineligible");
    check(q36_gdn_qkv_zg_group_eligible(8, 8, 2016, 2016, kQkvN, kZgN, 1, kGemmT, false),
          "k 2016 (63 blocks) eligible");
    check(q36_gdn_qkv_zg_group_eligible(8, 8, 4096, 4096, kQkvN, kZgN, 1, kGemmT, false),
          "k 4096 (Q8P_PERSIST_MAX_IN) eligible");
    check(!q36_gdn_qkv_zg_group_eligible(8, 8, 4128, 4128, kQkvN, kZgN, 1, kGemmT, false),
          "k 4128 above Q8P_PERSIST_MAX_IN ineligible");
    check(!q36_gdn_qkv_zg_group_eligible(8, 8, 2050, 2050, kQkvN, kZgN, 1, kGemmT, false),
          "k % 32 != 0 ineligible");
    check(!q36_gdn_qkv_zg_group_eligible(8, 8, 0, 0, kQkvN, kZgN, 1, kGemmT, false), "k 0 ineligible");
    check(!q36_gdn_qkv_zg_group_eligible(8, 8, -2048, -2048, kQkvN, kZgN, 1, kGemmT, false),
          "negative k ineligible");
    check(q36_gdn_qkv_zg_group_eligible(8, 8, kK, kK, 2048, 2048, 1, kGemmT, false), "n_out 2048 eligible");
    check(!q36_gdn_qkv_zg_group_eligible(8, 8, kK, kK, 2047, kZgN, 1, kGemmT, false),
          "qkv n_out 2047 ineligible");
    check(!q36_gdn_qkv_zg_group_eligible(8, 8, kK, kK, kQkvN, 2047, 1, kGemmT, false),
          "zg n_out 2047 ineligible");
    check(!q36_gdn_qkv_zg_group_eligible(8, 8, kK, kK, 512, kZgN, 1, kGemmT, false),
          "n_out 512 (the K/V rows) ineligible");
    // the T window honours the caller's max_gemm_t (the engine passes kGemmT = 8)
    check(!q36_gdn_qkv_zg_group_eligible(8, 8, kK, kK, kQkvN, kZgN, 5, 4, false),
          "T 5 above max_gemm_t 4 ineligible");
    check(q36_gdn_qkv_zg_group_eligible(8, 8, kK, kK, kQkvN, kZgN, 4, 4, false), "T 4 == max_gemm_t eligible");
}

void test_suppressions() {
    // both matrices must be Q8_0 (the grouped kernel takes Q8_0 only; GGML_TYPE_Q8_0 = 8)
    check(!q36_gdn_qkv_zg_group_eligible(12, 8, kK, kK, kQkvN, kZgN, 1, kGemmT, false),
          "qkv Q4_K (12) ineligible");
    check(!q36_gdn_qkv_zg_group_eligible(8, 14, kK, kK, kQkvN, kZgN, 1, kGemmT, false),
          "zg Q6_K (14) ineligible");
    check(!q36_gdn_qkv_zg_group_eligible(12, 14, kK, kK, kQkvN, kZgN, 1, kGemmT, false),
          "both non-Q8_0 ineligible");
    // the grouped launch loads ONE x_q8_1 image: both matrices must share the reduction width
    check(!q36_gdn_qkv_zg_group_eligible(8, 8, 2048, 4096, kQkvN, kZgN, 1, kGemmT, false),
          "mismatched k ineligible");
    check(!q36_gdn_qkv_zg_group_eligible(8, 8, 4096, 2048, kQkvN, kZgN, 1, kGemmT, false),
          "mismatched k (reversed) ineligible");
}

void test_verify_convention() {
    // The engine's convention (q36_engine.cu:1577-1597): STRATA_Q36_VERIFY never bypasses a bit-exact
    // path - the grouped path stays cleanly wired under verify mode, so the flag does not change eligibility.
    for (int T = 0; T <= kGemmT + 1; ++T)
        check(eligible(T, true) == eligible(T, false), "verify mode does not bypass the grouped path");
    check(q36_gdn_qkv_zg_group_eligible(12, 8, kK, kK, kQkvN, kZgN, 1, kGemmT, true) == false,
          "verify mode does not weaken the type check");
    check(q36_gdn_qkv_zg_group_eligible(8, 8, kK, kK, kQkvN, kZgN, kGemmT + 1, kGemmT, true) == false,
          "verify mode does not weaken the T ceiling");
}

}  // namespace

int main() {
    test_real_shapes();
    test_boundaries();
    test_suppressions();
    test_verify_convention();
    std::printf("q36_gdn_group_policy_test: PASS (%d checks)\n", checks);
    return 0;
}