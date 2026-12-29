// include/strata/qwen35/q36_gdn_group_policy.hpp - unbiased-halo:1b7c89: the PURE HOST eligibility policy
// behind the grouped packed Q8_0 launch for Qwen3.6 GDN's `attn_qkv` + `attn_gate` (zg) pair.
//
// The engine's GDN layer (src/qwen35/q36_engine.cu, layer()'s !L.attn branch) runs the two projections
// apply(L.qkv, xq, ...) and apply(L.zg, xq, ...) off the ONE q8_1 image xq for T <= kGemmT.  When both
// matrices are registered packed Q8_0, `strata::kernels::native_mmvq_q8_packed_group` (wave-2 e16246,
// src/core/verify.cpp's QFN GDN attn_qkv+attn_gate precedent) runs them in ONE launch, preserving the
// bit-exact per-row dot-product reduction order of native_q8_0_packed_kernel.  This header decides, purely
// on the host, WHEN that grouped attempt is worth making: no CUDA/HIP runtime dependency, pure C++20, so
// the host CTest (tests/core/q36_gdn_group_policy_test.cpp) compiles and runs it directly with zero shadow
// copies.  The caller passes the engine's verify flag in, keeping the env reads where they live
// (switches.h closed world; no new STRATA_* switch).
//
// The shape window mirrors `native_q8_0_packed_eligible` (src/kernels/cuda/native_mmvq.cu) EXACTLY:
//   n_in > 0, n_in % 32 == 0, n_in / 32 >= 2 * WARPS * WARP / 8 with WARPS = 4, WARP = 32 (so 32
//   quantization blocks, n_in >= 1024 - NOT 64; the same mirror include/strata/core/mtp_dense_pack_plan.hpp
//   documents, and its host test pins the boundary on both sides), n_in <= Q8P_PERSIST_MAX_IN = 4096,
//   n_out >= 2048.  A matrix outside that window is never registered (q36_engine.cu's mat() registers only
//   packed-eligible Q8_0), so the grouped launch - which requires BOTH weights registered with the SAME n_in
//   (q8_packed_group_dispatch checks both registry entries) - can never run for it.  The T window is the
//   engine's kGemmT = 8 (q36_engine.cu:1565): above it apply() runs the FP16 GEMM path, and the grouped
//   kernel's ncols limit is 1..8 (q8_packed_grouped.hpp) either way.
//
// The verify convention (src/qwen35/q36_engine.cu:1577-1597, the q8_small / shared_gu / route_group
// precedent): STRATA_Q36_VERIFY NEVER bypasses a bit-exact path - it keeps it wired and adds an additive
// comparison against the old kernel/product (the only verify bypass in the engine, `ext` at :2004, is a
// different weight product, not a bit-exact kernel substitution).  The grouped path is bit-exact by
// construction (wave-2 e16246 proved the reduction order for exactly this pair), and the packed path it
// replaces carries no verify comparison, so it stays CLEANLY WIRED under STRATA_Q36_VERIFY: the flag does
// NOT change eligibility.  `verify_mode_bypass_check` exists so the call site states that convention
// explicitly and the host test can pin it.
//
// Two planted negative controls (compile-time, tests only - never defined in an engine build) prove the
// guards have teeth; tests/core/q36_gdn_group_policy_test.cpp must go RED when either is defined:
//   -DSTRATA_NEGCTL_Q36_ALLOW_T9   lets T = max_gemm_t + 1 through (the T ceiling broken)
//   -DSTRATA_NEGCTL_Q36_SKIP_TYPE  ignores the Q8_0 type check (non-Q8_0 weights pass)
#pragma once

namespace strata::qwen35 {

/// The stable GGML type ID of Q8_0 (native_mmvq.hpp's dispatch table; the grouped kernel takes Q8_0 only).
inline constexpr int kGgmlTypeQ8_0 = 8;

/// The packed persistent kernel's shape window, mirrored EXACTLY from `native_q8_0_packed_eligible`
/// (src/kernels/cuda/native_mmvq.cu): `n_in / 32 >= 2 * WARPS * WARP / 8` with WARPS = 4, WARP = 32 (so 32
/// blocks, NOT 64), `n_in <= Q8P_PERSIST_MAX_IN = 4096`, `n_out >= 2048`.  If those constants move there,
/// move these (the host test pins the boundaries on both sides).
inline constexpr int kQ36GdnGroupMinBlocks = 2 * 4 * 32 / 8;   // 32 quantization blocks: n_in >= 1024
inline constexpr int kQ36GdnGroupMaxIn = 4096;                 // Q8P_PERSIST_MAX_IN
inline constexpr int kQ36GdnGroupMinOut = 2048;

/// True when the GDN qkv + zg pair may attempt the grouped packed Q8_0 launch
/// (`strata::kernels::native_mmvq_q8_packed_group`): both matrices Q8_0, the SAME reduction width k inside
/// the packed registration window, both n_out inside it, and T inside the engine's decode-batch ceiling
/// (`max_gemm_t`, the engine's kGemmT = 8).  The grouped call itself still decides at run time (STRATA_Q8_PACKED
/// off / an unregistered weight / ncols > 1 without the exact multi-column layout: it returns false and the
/// caller falls back to the two separate apply() calls), so this predicate only skips attempts that cannot
/// succeed.  `verify_mode_bypass_check` is the engine's verify flag: per the convention above it never
/// changes eligibility (the grouped path stays cleanly wired under STRATA_Q36_VERIFY).
inline constexpr bool q36_gdn_qkv_zg_group_eligible(int qkv_type, int zg_type, int qkv_k, int zg_k, int qkv_n,
                                                    int zg_n, int T, int max_gemm_t,
                                                    bool verify_mode_bypass_check) noexcept {
#if defined(STRATA_NEGCTL_Q36_SKIP_TYPE)
    (void) qkv_type;
    (void) zg_type;   // PLANTED NEGATIVE CONTROL: never define this macro outside the gate build
#else
    if (qkv_type != kGgmlTypeQ8_0 || zg_type != kGgmlTypeQ8_0) return false;
#endif
    if (qkv_k != zg_k) return false;   // the grouped launch loads ONE x_q8_1 image: both matrices share k
    if (qkv_k <= 0 || qkv_k % 32 != 0) return false;
    if (qkv_k / 32 < kQ36GdnGroupMinBlocks) return false;
    if (qkv_k > kQ36GdnGroupMaxIn) return false;
    if (qkv_n < kQ36GdnGroupMinOut || zg_n < kQ36GdnGroupMinOut) return false;
#if defined(STRATA_NEGCTL_Q36_ALLOW_T9)
    if (T < 1 || T > max_gemm_t + 1) return false;   // PLANTED NEGATIVE CONTROL: T = max_gemm_t + 1 passes
#else
    if (T < 1 || T > max_gemm_t) return false;
#endif
    (void) verify_mode_bypass_check;   // the engine's convention: verify mode never bypasses this path
    return true;
}

}  // namespace strata::qwen35