// tests/kernels/native_rope_policy_test.cpp - unbiased-halo:796487: the host gate for the fused norm+RoPE
// 0-ULP fold and enable policy on gfx1151. Pure host, CPU only, no GPU: it includes
// include/strata/kernels/native_rope_policy.hpp directly (ZERO shadow copies) and pins
//   1. rope_fused_usable_decision across CUDA and HIP for every combination of the two existing switch
//      reads (nullptr, "", "0", "1" for both STRATA_NO_NORM_ROPE and STRATA_NORM_ROPE): the exact
//      pre-registered contract on CUDA, default-ON on HIP with STRATA_NO_NORM_ROPE and an explicit
//      STRATA_NORM_ROPE=0 as the only opt-outs;
//   2. the exact 0-ULP bit witness of rope_rotate_pair_hip against the AMD `apply()` fold
//      fmaf(b, c, RN(a * s)) on the proven witness quadruple (out1 == 0x3d7596e0, NOT the broken
//      pinned NVCC fold's 0x3d7596e1) plus 10,000 deterministic random finite quadruples;
//   3. the two planted negative controls - a gate whose controls never went RED proves nothing:
//        g++/clang++ -DSTRATA_NEGCTL_ROPE_OLD_FOLD must exit rc=1 (the broken CUDA fold restored on HIP)
//        g++/clang++ -DSTRATA_NEGCTL_ROPE_HIP_OFF  must exit rc=1 (HIP defaults back to OFF)
#include "strata/kernels/native_rope_policy.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using strata::kernels::rope_fused_usable_decision;
using strata::kernels::rope_rotate_pair_hip;

namespace {

int checks = 0;
int failures = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", label);
        ++failures;
    }
}

std::uint32_t bits(float f) {
    std::uint32_t u = 0;
    std::memcpy(&u, &f, sizeof u);
    return u;
}

float from_bits(std::uint32_t u) {
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof f);
    return f;
}

// ---- 1. The enable policy: the two switch reads' full 2 x 4 x 4 matrix, expectations written from the
// contract itself (never by calling the function under test).
void test_usable_policy() {
    const char* const kVals[4] = {nullptr, "", "0", "1"};
    const char* const kNames[4] = {"unset", "empty", "\"0\"", "\"1\""};
    for (int hip = 0; hip < 2; ++hip) {
        for (int i = 0; i < 4; ++i) {
            for (int j = 0; j < 4; ++j) {
                const bool no_set = kVals[i] != nullptr && kVals[i][0] != '\0' && kVals[i][0] != '0';
                bool want = !no_set;                                   // the exact CUDA contract
                if (hip && want) {                                     // HIP #796487: default ON, ...
                    const bool opt_out = kVals[j] != nullptr && kVals[j][0] != '\0' && kVals[j][0] == '0';
                    want = !opt_out;                                   // ... explicit STRATA_NORM_ROPE=0 opts out
                }
                const bool got = rope_fused_usable_decision(hip != 0, kVals[i], kVals[j]);
                char label[160];
                std::snprintf(label, sizeof label, "usable(%s, NO_NORM_ROPE=%s, NORM_ROPE=%s) == %d",
                              hip ? "HIP" : "CUDA", kNames[i], kNames[j], static_cast<int>(want));
                check(got == want, label);
            }
        }
    }
    std::printf("  rope_fused_usable_decision, 32 env combos        %s\n", failures ? "*** WRONG ***" : "ok");
}

// ---- 2. The 0-ULP witness (ISA-verified in 7f7ed7): the AMD unfused `apply()` folds `a * s + b * c` as
// v_mul(a, s); v_fmac(b, c) = fmaf(b, c, RN(a * s)) -> out1 = 0x3d7596e0. The broken pinned NVCC fold
// fmaf(a, s, RN(b * c)) yields 0x3d7596e1 (1 ULP high) - exactly the #783 fusion breakage.
void test_witness() {
    const float a = from_bits(0xbfeedd07u), s = from_bits(0xbe9ebf4du);
    const float b = from_bits(0x3f433602u), c = from_bits(0xbf2e1dddu);
    float out0 = 0.0f, out1 = 0.0f;
    rope_rotate_pair_hip(a, b, c, s, out0, out1);
    check(bits(out1) == 0x3d7596e0u, "witness out1 == 0x3d7596e0 (AMD apply() fold, NOT the NVCC 0x3d7596e1)");
    check(bits(out1) != 0x3d7596e1u, "witness out1 != 0x3d7596e1 (broken pinned NVCC fold)");
    check(bits(out0) == 0x3fc0b965u, "witness out0 == 0x3fc0b965 (fmaf(a, c, -RN(b * s)), exact on both lanes)");
    std::printf("  witness a=0xbfeedd07 s=0xbe9ebf4d b=0x3f433602 c=0xbf2e1ddd -> out1=0x%08x %s\n",
                bits(out1), failures ? "*** WRONG ***" : "ok");
}

// ---- 3. 10,000 deterministic random finite quadruples: rope_rotate_pair_hip must be BIT-EXACT against
// the independently computed AMD fold out0 = fmaf(a, c, -RN(b*s)), out1 = fmaf(b, c, RN(a*s)). The
// products are named locals: an explicit fma call is never re-contracted under -ffp-contract=fast.
void test_random_0ulp() {
    constexpr int kWant = 10000;
    std::mt19937 rng(0x5eed7964u);
    int done = 0, mismatch = 0;
    while (done < kWant) {
        const float a = from_bits(rng()), b = from_bits(rng()), c = from_bits(rng()), s = from_bits(rng());
        if (!std::isfinite(a) || !std::isfinite(b) || !std::isfinite(c) || !std::isfinite(s)) continue;
        const float bs = b * s;
        const float as_ = a * s;
        const float want0 = std::fma(a, c, -bs);
        const float want1 = std::fma(b, c, as_);
        float out0 = 0.0f, out1 = 0.0f;
        rope_rotate_pair_hip(a, b, c, s, out0, out1);
        if (std::memcmp(&out0, &want0, sizeof out0) != 0 || std::memcmp(&out1, &want1, sizeof out1) != 0) {
            if (mismatch < 5)
                std::fprintf(stderr, "  0-ULP mismatch #%d a=0x%08x b=0x%08x c=0x%08x s=0x%08x -> got 0x%08x/0x%08x want 0x%08x/0x%08x\n",
                             mismatch, bits(a), bits(b), bits(c), bits(s), bits(out0), bits(out1), bits(want0), bits(want1));
            ++mismatch;
        }
        ++done;
    }
    char label[128];
    std::snprintf(label, sizeof label, "%d deterministic random quadruples are 0-ULP bit-exact (%d differ)", kWant, mismatch);
    check(mismatch == 0, label);
    std::printf("  rope_rotate_pair_hip vs AMD apply() fold, %d random   %s (%d differ)\n",
                kWant, mismatch ? "*** WRONG ***" : "bit-exact", mismatch);
}

}  // namespace

int main() {
    test_usable_policy();
    test_witness();
    test_random_0ulp();
    if (failures) {
        std::printf("native_rope_policy_test: %d FAILURES of %d checks\n", failures, checks);
        return 1;
    }
    std::printf("native_rope_policy_test OK (%d checks)\n", checks);
    return 0;
}
