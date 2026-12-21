// Bitwise parity for the Wave32 DPP lane exchange of include/strata/kernels/wave32_xor.hpp (halo-opt-6 Rank 4,
// id:7a67a0): every guarded shape must move the SAME 32 bits to the SAME lane as __shfl_xor_sync - across all
// five butterfly masks, all 32 lanes of several waves, and adversarial bit patterns (NaN payloads, -0,
// infinities) that a numeric `==` compare would paper over.  Runs on the GPU; the compile-time half (DPP
// actually emitted, no ds_bpermute) is tools/amd_audit/check_wave32_dpp_guard.py.
#include <hip/hip_runtime.h>
#include "strata/kernels/wave32_xor.hpp"

#include <cstdint>
#include <cstdio>
#include <vector>

#define CHECK(call)                                                                                                  \
    do {                                                                                                             \
        const hipError_t error = (call);                                                                             \
        if (error != hipSuccess) {                                                                                   \
            std::fprintf(stderr, "%s: %s\n", #call, hipGetErrorString(error));                                       \
            return 2;                                                                                                \
        }                                                                                                            \
    } while (0)

namespace {

constexpr int kLanes = 32;
constexpr int kWaves = 8;                       // several full waves: per-wave semantics
constexpr int kPatterns = 16;                   // per-lane bit patterns

// The DPP encodings spelled out again here on purpose: the test's job is to prove the builtin's value
// semantics equal the intrinsic's, independently of the header's gate (which may or may not pick them).
__device__ __forceinline__ uint32_t dpp_xor(uint32_t v, int o) {
    switch (o) {
        case 1:  return (uint32_t) __builtin_amdgcn_update_dpp(0, (int) v, 0x161, 0xf, 0xf, false);
        case 2:  return (uint32_t) __builtin_amdgcn_update_dpp(0, (int) v, 0x162, 0xf, 0xf, false);
        case 4:  return (uint32_t) __builtin_amdgcn_update_dpp(0, (int) v, 0x164, 0xf, 0xf, false);
        case 8:  return (uint32_t) __builtin_amdgcn_update_dpp(0, (int) v, 0x168, 0xf, 0xf, false);
        default: return (uint32_t) __builtin_amdgcn_permlanex16((int) v, (int) v, 0x76543210u, 0xfedcba98u,
                                                                false, false);
    }
}

__global__ void exchange_parity(uint32_t* mismatches, const uint32_t* in) {
    const uint32_t v = in[threadIdx.x];
    // Every bit-pattern of every mask compared bit for bit: shfl_xor is the reference, the builtins and the
    // header's helpers are both the unit under test.
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const uint32_t ref = (uint32_t) __shfl_xor_sync(0xffffffffu, (int) v, o);
        if (dpp_xor(v, o) != ref) atomicAdd(mismatches, 1u);
        if (strata::kernels::w32::xor_bits(v, o) != ref) atomicAdd(mismatches, 1u);
        switch (o) {
            case 16: if (strata::kernels::w32::xor_bits<16>(v) != ref) atomicAdd(mismatches, 1u); break;
            case 8:  if (strata::kernels::w32::xor_bits<8>(v) != ref) atomicAdd(mismatches, 1u); break;
            case 4:  if (strata::kernels::w32::xor_bits<4>(v) != ref) atomicAdd(mismatches, 1u); break;
            case 2:  if (strata::kernels::w32::xor_bits<2>(v) != ref) atomicAdd(mismatches, 1u); break;
            default: if (strata::kernels::w32::xor_bits<1>(v) != ref) atomicAdd(mismatches, 1u); break;
        }
    }
}

// Adversarial bit patterns as floats too: xor_float must move bits, never convert or canonicalize them
// (a qNaN payload would "equal" itself under == while differing in every bit).
__global__ void exchange_float_bits(uint32_t* mismatches, const float* in) {
    const float v = in[threadIdx.x];
    const uint32_t bits = __float_as_uint(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const uint32_t ref = __float_as_uint(__shfl_xor_sync(0xffffffffu, v, o));
        if (__float_as_uint(strata::kernels::w32::xor_float(v, o)) != ref) atomicAdd(mismatches, 1u);
        // the int entry point on the same bits (compares integers, never == on a NaN payload)
        if (static_cast<uint32_t>(strata::kernels::w32::xor_int(static_cast<int>(bits), o)) != ref) atomicAdd(mismatches, 1u);
    }
}

// The full butterfly, both transports, bitwise: the exact reduction shapes the patched kernels use.
__global__ void butterfly_parity(uint32_t* mismatches, const float* f_in, const uint32_t* i_in) {
    float fv = f_in[threadIdx.x];
    uint32_t iv = i_in[threadIdx.x];
    float ref_f = fv;
    uint32_t ref_i = iv;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ref_f += __shfl_xor_sync(0xffffffffu, ref_f, o);
    float dpp_f = fv;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) dpp_f += strata::kernels::w32::xor_float(dpp_f, o);
    if (__float_as_uint(ref_f) != __float_as_uint(dpp_f)) atomicAdd(mismatches, 1u);

    // fmaxf butterfly, the fused_gr shape: ref walks the intrinsic, unit-under-test the header.
    float ref_m = f_in[threadIdx.x], dpp_m = ref_m;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ref_m = fmaxf(ref_m, __shfl_xor_sync(0xffffffffu, ref_m, o));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) dpp_m = fmaxf(dpp_m, strata::kernels::w32::xor_float(dpp_m, o));
    if (__float_as_uint(ref_m) != __float_as_uint(dpp_m)) atomicAdd(mismatches, 1u);

#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ref_i |= (uint32_t) __shfl_xor_sync(0xffffffffu, (int) ref_i, o);
    uint32_t dpp_i = iv;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) dpp_i |= (uint32_t) strata::kernels::w32::xor_int((int) dpp_i, o);
    if (ref_i != dpp_i) atomicAdd(mismatches, 1u);

    // prefill/kernels.cu top-k shape: runtime mask, float + int together
    float best = f_in[threadIdx.x];
    int ex = (int) threadIdx.x;
    float ref_b = best;
    int ref_x = ex;
#pragma unroll
    for (int m = 16; m; m >>= 1) {
        const float ob = __shfl_xor_sync(0xffffffffu, ref_b, m);
        const int oi = __shfl_xor_sync(0xffffffffu, ref_x, m);
        if (ob > ref_b || (ob == ref_b && oi < ref_x)) { ref_b = ob; ref_x = oi; }
    }
#pragma unroll
    for (int m = 16; m; m >>= 1) {
        const float ob = strata::kernels::w32::xor_float(best, m);
        const int oi = strata::kernels::w32::xor_int(ex, m);
        if (ob > best || (ob == best && oi < ex)) { best = ob; ex = oi; }
    }
    if (__float_as_uint(ref_b) != __float_as_uint(best) || ref_x != ex) atomicAdd(mismatches, 1u);
}

}  // namespace

int main() {
    std::vector<uint32_t> h_u32((size_t) kLanes * kWaves);
    std::vector<float> h_f32((size_t) kLanes * kWaves);
    const uint32_t adv[kPatterns] = {
        0x00000000u, 0xffffffffu, 0x80000000u /* -0 */, 0x7fc00000u /* qNaN */, 0x7fc00001u /* payload NaN */,
        0xffc00000u /* -NaN */, 0x7f800000u /* +inf */, 0xff800000u /* -inf */, 0x00000001u, 0x7f7fffffu,
        0x00800000u /* denormal */, 0x80800000u, 0xdeadbeefu, 0x10203040u, 0x0f0f0f0fu, 0xf0f0f0f0u};
    uint64_t s = 0x2545f4914f6cdd1dull;
    for (size_t i = 0; i < h_u32.size(); ++i) {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        h_u32[i] = (i % kPatterns == 0) ? adv[i / kLanes % kPatterns] : (uint32_t) (s >> 32);
        if (i < kPatterns) h_u32[i] = adv[i];
        h_f32[i] = (float) (int) (h_u32[i] ^ 0x40000000u) * (i & 1 ? 1e-30f : 1.0f);
    }
    // wave 0 lane i gets adv[i] exactly: NaN payloads must survive the five exchanges of the butterfly
    for (int i = 0; i < kPatterns; ++i) h_u32[i] = adv[i];

    uint32_t* d_bad = nullptr;
    uint32_t* d_in = nullptr;
    float* d_fin = nullptr;
    CHECK(hipMalloc(&d_bad, sizeof(uint32_t)));
    CHECK(hipMemset(d_bad, 0, sizeof(uint32_t)));
    CHECK(hipMalloc(&d_in, h_u32.size() * sizeof(uint32_t)));
    CHECK(hipMalloc(&d_fin, h_f32.size() * sizeof(float)));
    CHECK(hipMemcpy(d_in, h_u32.data(), h_u32.size() * sizeof(uint32_t), hipMemcpyHostToDevice));
    CHECK(hipMemcpy(d_fin, h_f32.data(), h_f32.size() * sizeof(float), hipMemcpyHostToDevice));

    exchange_parity<<<kWaves, kLanes>>>(d_bad, d_in);
    CHECK(hipGetLastError());
    exchange_float_bits<<<kWaves, kLanes>>>(d_bad, d_fin);
    CHECK(hipGetLastError());
    butterfly_parity<<<kWaves, kLanes>>>(d_bad, d_fin, d_in);
    CHECK(hipGetLastError());
    CHECK(hipDeviceSynchronize());

    uint32_t bad = 0;
    CHECK(hipMemcpy(&bad, d_bad, sizeof(uint32_t), hipMemcpyDeviceToHost));
    hipFree(d_bad); hipFree(d_in); hipFree(d_fin);
    if (bad != 0) {
        std::fprintf(stderr, "FAIL: %u bitwise mismatches between the DPP lane exchange and __shfl_xor_sync\n", bad);
        return 1;
    }
    std::printf("ok: wave32 DPP row_xmask/permlanex16 == __shfl_xor_sync bitwise (%d lanes x %d masks, adversarial bits)\n",
                kLanes * kWaves, 5);
    return 0;
}
