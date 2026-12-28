// include/strata/prefill/hc_pad_policy.hpp - Pure policy guard for BF16 hyper-connection padded stride.
//
// STRATA_PF_HCDOWN / STRATA_HCD_EXACT launch BF16 WMMA kernels over `xn16` with stride `D + XN_PAD`.
// When `STRATA_HIP_PROMPT_F16=1` (`f16_io == true`), `xn16` holds IEEE FP16 bit patterns, so BF16 WMMA
// would silently garble prompts (Niko1221/Strata@632fdf5e / #11196).
#pragma once

#include <algorithm>
#include <cstdint>

namespace strata::prefill {

inline constexpr bool hc_pad_active(bool pf_hcdown, bool hcd_exact, bool f16_io) {
    return !f16_io && (pf_hcdown || hcd_exact);
}

inline int64_t hc_pad_ldx(int64_t D, int64_t xn_pad, bool pf_hcdown, bool hcd_exact, bool f16_io,
                          int64_t T, int64_t switch_min_t, bool gr_unfused, bool has_xn16_lo) {
    const bool use_pad = hc_pad_active(pf_hcdown, hcd_exact, f16_io) &&
                         T >= std::max<int64_t>(switch_min_t, 64) && !gr_unfused && !has_xn16_lo;
    return use_pad ? (D + xn_pad) : D;
}

}  // namespace strata::prefill
