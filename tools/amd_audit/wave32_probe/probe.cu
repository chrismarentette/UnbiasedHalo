// audit/wave32_probe/probe.cu - device-IR probe for the hip_compat/intrinsics.hpp width tripwire.
// k32: the legitimate shapes (default width, and the width-8 segmented reduction shape).
// k64: the audit row-28 mistake (width 64 on a wave32 target). The patched shim must lower
// require_wave32_width's __builtin_trap into k64's entry and keep k32 trap-free.
__global__ void k32(float* out, const float* in) {
    float v = in[threadIdx.x];
    v += __shfl_down_sync(0xffffffffu, v, 1u);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    float w = __shfl_down_sync(0xffffffffu, v, 1u, 8);  // legitimate sub-warp segment
    if (threadIdx.x == 0) out[0] = v + w;
}

__global__ void k64(float* out, const float* in) {
    float v = in[threadIdx.x];
    v += __shfl_down_sync(0xffffffffu, v, 1u, 64);  // the mistake: wave64 butterfly on wave32
    if (threadIdx.x == 0) out[0] = v;
}
