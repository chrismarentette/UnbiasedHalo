// src/prefill/q8_inline_gate.hpp - halo-opt-6a-max-t: the pure gate behind the inline Q8_0 WMMA prefill.
//
// halo-opt-6a runs a Q8_0 dense projection on the WMMA GEMM with the weight dequantized INLINE (gemm.cu,
// strata_pf_gemm_q8f16).  The inline kernel re-dequantizes every Q8_0 block once per M tile, so it wins on
// short and medium prompts but loses on long ones (ABBA #a f40c391: +4.69% pp at T 2903, -3.42% at
// medium_16k_T1, -2.85% at deep_context_T1 - the 16k-62k prompts re-dequantize each block 124-128 times per
// projection instead of amortizing one scratch dequant).  STRATA_PF_Q8_INLINE_MAX_T caps T for the inline
// route; above the cap Gemm::native falls through to the amortized scratch pair (dequant_f16 + strata_pf_gemm_f16).
//
// Both helpers here are pure (no environment, no stderr, no globals) so a host-only CTest can table-test
// the parse and the eligibility predicate without HIP or a GPU; the one stderr warning for a malformed value
// is the CALLER's job (gemm.cu caches the parse once on init, so the warning prints at most once per process).
#pragma once

#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <limits>

/// STRATA_PF_Q8_INLINE_MAX_T -> the inline route's inclusive T cap, int64_t like the T / pf_min_t it is
/// compared against at gemm.cu (zero mixed-width comparisons).  `raw` is the raw getenv value:
///   unset / ""                    -> 4096 (default; invalid = false)
///   positive 1..INT_MAX           -> the exact value
///   "0"                           -> std::numeric_limits<int64_t>::max(): uncapped, the A/B override that
///                                    restores the plain halo-opt-6a behaviour
///   above INT_MAX / strtoll range -> std::numeric_limits<int64_t>::max() (overflow clamps to uncapped)
///   negative / non-numeric / trailing or surrounding whitespace-junk (strtoll endptr)
///                                 -> 4096 fail-closed with *invalid_out = true (caller warns once)
inline int64_t strata_pf_parse_q8_inline_max_t(const char* raw, bool* invalid_out = nullptr) {
    constexpr int64_t k_default = 4096;
    const int64_t uncapped = std::numeric_limits<int64_t>::max();
    if (invalid_out) *invalid_out = false;
    if (raw == nullptr || raw[0] == '\0') return k_default;
    errno = 0;
    char* end = nullptr;
    const long long v = std::strtoll(raw, &end, 10);
    if (end == raw || *end != '\0') {   // non-numeric, or trailing junk ("4096x", the tail of " 4096 ")
        if (invalid_out) *invalid_out = true;
        return k_default;
    }
    if (errno == ERANGE) {
        if (v > 0) return uncapped;                // positive overflow clamps to uncapped
        if (invalid_out) *invalid_out = true;      // negative overflow fails closed like any negative
        return k_default;
    }
    if (v < 0) {                        // a negative cap has no meaning: fail closed to the default
        if (invalid_out) *invalid_out = true;
        return k_default;
    }
    if (v == 0) return uncapped;
    if (v > static_cast<long long>(std::numeric_limits<int>::max())) return uncapped;   // beyond int range: uncapped
    return v;
}

/// true when the inline Q8_0 WMMA route may run this projection: STRATA_PF_Q8_INLINE=0 (`inline_enabled`
/// false) always wins, then the existing floor T >= pf_min_t, then the new ceiling T <= max_t.  All int64_t.
inline bool strata_pf_q8_inline_eligible(int64_t T, int64_t pf_min_t, int64_t max_t, bool inline_enabled) {
    return inline_enabled && T >= pf_min_t && T <= max_t;
}
