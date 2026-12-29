// include/strata/dsv41/ds4_hipk_policy.hpp - the pure policy / layout / LDS-budget helpers of the dsv41 hipk
// (ds4_iq_hip) Wave32 WMMA prompt-set kernels.  Shared by the host dispatch (ds4_iq_hip.inc's ok_device / launch,
// via ds4_iq.cu) and the host unit test (tests/dsv41/ds4_hipk_policy_test.cpp) - one source of truth, no shadow
// copies.  No HIP/CUDA headers: pure logic, usable from any build (host unit tests compile it directly).
//
// The hipk kernels run the prompt expert sets on the AMD matrix cores: gfx12 (RDNA4) natively and, since this
// card, gfx11 (RDNA3 / RDNA3.5, wave32 WMMA).  STRATA_DS4_HIPK selects the mode (0 off; 2 the shared-memory
// weights "run" kernel; anything else / unset the register-weights "runr" default).  gfx11 keeps the runr default
// and rejects the run path's 128x64 GU config (76288 B of shared memory > the 65536 B gfx11 budget) so it falls
// back cleanly instead of failing at launch.
#pragma once

#include <cstddef>

#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/iq_lds_gfx1151.hpp"

// The D-row helper is called from the device kernels too (ds4_iq_hip.inc / ds4_iq_hip_r.inc); mark it for both
// passes when compiling as CUDA / HIP, plain inline for a host-only build (the unit test).
#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRATA_HIPK_POLICY_HD __host__ __device__
#else
#define STRATA_HIPK_POLICY_HD
#endif

namespace strata::dsv41k::hipk {

// hipk_select_mode's return values.
inline constexpr int kHipkOff = 0;   // an unsupported arch, or STRATA_DS4_HIPK=0
inline constexpr int kHipkRunr = 1;  // the register-weights kernel (ds4_iq_hip_r.inc set_kernel_r); the default
inline constexpr int kHipkRun = 2;   // the shared-memory-weights kernel (ds4_iq_hip.inc set_kernel); STRATA_DS4_HIPK=2

// The gfx11 shared-memory budget (64 KiB) and the two paths' footprints at their BM=128 / 128x64 GU shapes:
// runr needs 39424 B (fits); the run path's 128x64 GU config needs 76288 B (does not, on gfx11).
inline constexpr std::size_t kLdsMaxBytes = strata::kernels::iq_lds::kLdsMaxBytes;   // 65536
inline constexpr std::size_t kRunrBm128LdsBytes = 39424;
inline constexpr std::size_t kRun128x64GuLdsBytes = 76288;

/// Whether `gcn` (hipDeviceProp_t::gcnArchName, e.g. "gfx1151" or "gfx1151:sramecc-:xnack-") is an arch the hipk
/// WMMA kernels are built for: a gfx11 wave32 WMMA part (gfx_arch_is_gfx11_wmma) or a gfx12 part
/// (gfx_arch_is_gfx12_wmma).  Pure string match (no HIP headers), host-safe.
inline bool hipk_arch_supported(const char* gcn_arch_name) {
    return strata::kernels::gfx_arch_is_gfx11_wmma(gcn_arch_name) || strata::kernels::gfx_arch_is_gfx12_wmma(gcn_arch_name);
}

/// Whether a ggml IQ type is supported by the gfx11 WMMA register-weights kernel (runr).
/// kIQ4_NL (20) and kIQ4_XS (23) are excluded on gfx11 because their decode path is not hi-independent;
/// launch() returns false for them on gfx11 so ds4_iq.cu falls back to its exact non-WMMA reference kernel.
constexpr inline bool hipk_type_supported_gfx11(int ggml_type) {
    return ggml_type == 16 || ggml_type == 17 || ggml_type == 18 || ggml_type == 19 ||
           ggml_type == 21 || ggml_type == 22 || ggml_type == 29;
}

/// The D-matrix row a WMMA fragment element `q` (0..7) of a lane with `hi` (lane >> 4) writes to, for one 16-row
/// tile: the gfx11 wave32 WMMA lays D's rows 2 * q + hi out over the lane, the gfx12 one 8 * hi + q (the same
/// mapping as ds4_gguf.cu's set_wmma_row / wmma_gemm.cu's store).  Bijective over rows 0..15 for either mapping
/// (each (hi, q) at a fixed column lane % 16 hits a distinct row).
STRATA_HIPK_POLICY_HD inline int hipk_wmma_d_row(bool is_gfx11, int hi, int q) {
#if defined(STRATA_NEGCTL_DS4_DROW)
    (void) is_gfx11;
    (void) hi;
    (void) q;
    return 8 * q + hi;   // planted negative control: a wrong, out-of-range D-row mapping
#else
    return is_gfx11 ? (2 * q + hi) : (8 * hi + q);
#endif
}

/// Select the hipk mode for a device.  `env_val` is STRATA_DS4_HIPK (nullptr / "" = unset).  The gfx12 default is
/// unchanged (runr unless STRATA_DS4_HIPK=2 selects the run kernel; =0 is off).  gfx11 enables the runr default
/// whenever STRATA_DS4_HIPK is not 0; its run path's 128x64 GU config needs 76288 B > the 65536 B budget, so run
/// is rejected there (via iq_lds::lds_fits) and falls back to runr instead of failing at launch.
inline int hipk_select_mode(const char* env_val, bool is_gfx11, bool is_gfx12) {
    if (!is_gfx11 && !is_gfx12) return kHipkOff;                    // an arch the kernels are not built for
    if (env_val != nullptr && env_val[0] == '0') return kHipkOff;   // STRATA_DS4_HIPK=0 off
    const int mode = (env_val != nullptr && env_val[0] == '2') ? kHipkRun : kHipkRunr;
    if (is_gfx12) return mode;   // gfx12 default unchanged
    // gfx11: the run path's 128x64 GU config exceeds the 65536 B LDS budget; reject run, fall back to runr.
    if (mode == kHipkRun) {
#if defined(STRATA_NEGCTL_DS4_LDS)
        // planted negative control: the LDS fit guard is skipped, so the run path is (wrongly) allowed on gfx11
#else
        if (!strata::kernels::iq_lds::lds_fits(kRun128x64GuLdsBytes, 0)) return kHipkRunr;
#endif
    }
    return mode;
}

}  // namespace strata::dsv41k::hipk