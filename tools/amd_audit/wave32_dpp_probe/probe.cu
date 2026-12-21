// audit/wave32_dpp_probe/probe.cu - device-IR probe for include/strata/kernels/wave32_xor.hpp
// (halo-opt-6 Rank 4, id:7a67a0). Checked by tools/amd_audit/check_wave32_dpp_guard.py:
// kBfly/kRuntime must lower the guarded butterflies to DPP row_xmask + v_permlanex16 with no ds_bpermute;
// kRef (the raw __shfl_xor_sync butterfly) documents the shape the guarded one replaced - on a toolchain
// where it too lowers without ds_bpermute the guard cannot tell the two apart and says so (setup error).
#include "strata/kernels/wave32_xor.hpp"

__global__ void kBfly(float* out, const float* in) {
    float v = in[threadIdx.x];
    v += strata::kernels::w32::xor_float<16>(v);
    v += strata::kernels::w32::xor_float<8>(v);
    v += strata::kernels::w32::xor_float<4>(v);
    v += strata::kernels::w32::xor_float<2>(v);
    v += strata::kernels::w32::xor_float<1>(v);
    uint32_t u = __float_as_uint(v);
    u |= strata::kernels::w32::xor_bits<16>(u);
    if (threadIdx.x == 0) out[0] = __uint_as_float(u);
}
__global__ void kRuntime(float* out, const float* in) {
    float v = in[threadIdx.x];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += strata::kernels::w32::xor_float(v, o);   // the patched warp_sum shape
    if (threadIdx.x == 0) out[0] = v;
}
__global__ void kRef(float* out, const float* in) {
    float v = in[threadIdx.x];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);      // the replaced shape
    if (threadIdx.x == 0) out[0] = v;
}
