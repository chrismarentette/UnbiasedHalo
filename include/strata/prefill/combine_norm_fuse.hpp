// include/strata/prefill/combine_norm_fuse.hpp - eligibility policy for the opt-in exact
// moe_combine + gr_write_norm_rs fusion (card 754b96).
//
// The fusion is additive and compile-time opt-in (STRATA_COMBINE_NORM_FUSE): the default build keeps the
// two-kernel path unchanged.  It is only legal where the existing write path would call gr_write_norm_rs
// on the same bo that moe_combine just produced, with no peer combine, no control-vector write, no loop
// materialization, no PLE block at layer 1, no debug read of bo, and no unfused gr_norm arm.
#pragma once

namespace strata::prefill {

struct CombineNormFuseInputs {
    bool enabled = false;      ///< compile-time opt-in (STRATA_COMBINE_NORM_FUSE)
    bool half_is_moe = false;  ///< half == 1: the MoE block produced bo this half
    bool peer_now = false;     ///< multi-GPU peer combine owns the bo arithmetic
    bool cv_fused = false;     ///< the write path is gr_write_cvec_norm_rs
    bool loop_mat = false;     ///< loop materialization must see R before the next half
    bool steered = false;      ///< a control vector must be applied to R
    bool next_exists = false;  ///< there is a next half/layer to norm for
    bool ple_block = false;    ///< layer 1's PLE block sits between the write and the next norm
    bool debug_nan = false;    ///< STRATA_DBG_NAN reads bo after combine
    bool gr_unfused = false;   ///< STRATA_GR_UNFUSED keeps the FP32 normalized copy
    bool have_wnn = false;     ///< the next half's norm weight was resolved
};

inline bool combine_norm_fuse_eligible(const CombineNormFuseInputs& x) {
#ifdef STRATA_NEGCTL_COMBINE_NORM_ELIGIBILITY
    // Planted negative control: drops the peer/cvec/loop/steer/PLE/debug/unfused guards.
    return x.enabled && x.half_is_moe && x.next_exists && x.have_wnn;
#else
    return x.enabled && x.half_is_moe && !x.peer_now && !x.cv_fused && !x.loop_mat && !x.steered &&
           x.next_exists && !x.ple_block && !x.debug_nan && !x.gr_unfused && x.have_wnn;
#endif
}

}  // namespace strata::prefill
