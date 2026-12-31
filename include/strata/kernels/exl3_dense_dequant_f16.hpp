// include/strata/kernels/exl3_dense_dequant_f16.hpp - gfx1151 device dense EXL3 dequant-once FP16 engine-row hook
// (card bc7a5a, exl3-dense-mlp-fullpath-impl).  Host declaration only; implementation is src/kernels/
// exl3_dense_dequant_f16.cu.  Reconstructs one dense EXL3 matrix blob into the FP16 engine row layout w16[n][k]
// (same math/layout as the CPU reference dequant_dense_exl3_matrix_cpu / tiny gate: Wave32 inner reconstruct +
// Hadamard-128 left/suh + right/svh finish), writing directly into caller scratch on the caller stream.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

#include "strata/prefill/exl3_dense_dispatch.hpp"

namespace strata::kernels::exl3_dense {

struct DeviceDequantCtx {
    uint16_t* inner_f16 = nullptr;   ///< [k][n] FP16 inner scratch (>= k*n elems)
    size_t inner_elems = 0;
    float* f32_scratch = nullptr;    ///< [k][n] F32 finish scratch (>= k*n elems)
    size_t f32_elems = 0;
    void* default_stream = nullptr;  ///< used when hook stream arg is null (opaque cudaStream_t/hipStream_t)
    int64_t dequant_calls = 0;
    bool fail = false;
};

/// Direct device dequantization of one dense EXL3 matrix blob into w16[n][k].  Fails closed on null/short scratch,
/// unsupported geometry/K/cb, invalid layout offsets/blob_bytes vs canonical [suh|svh|trellis] bounds, Wave32
/// refusal, launch error.  Caller guarantees blob points to a device buffer of at least lay.blob_bytes bytes and w16
/// has n*k uint16 capacity; the API validates all layout offsets/sizes against lay.blob_bytes before dereferencing.
bool dequant_dense_f16_device(const uint8_t* blob, const strata::prefill::exl3::DenseDequantLayout& lay,
                              uint16_t* w16, uint16_t* inner_f16, size_t inner_elems, float* f32_scratch,
                              size_t f32_elems, void* stream, std::string* err = nullptr);

/// Hook matching Exl3DensePrefillHost::dequant_dense_f16 with ctx = DeviceDequantCtx* (device dequant-once).
/// Counts dequant_calls only when the launch succeeds (fail-closed failures leave the counter untouched).
bool device_dequant_hook(void* ctx, const uint8_t* blob, const strata::prefill::exl3::DenseDequantLayout& lay,
                         uint16_t* w16, void* stream);

}  // namespace strata::kernels::exl3_dense
