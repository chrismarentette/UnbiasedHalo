// include/strata/prefill/exl3_dense_callsite.hpp - prefill.cpp dense-projection call-site adapter (card
// exl3-dense-callsite).  Host-only: no CUDA/HIP runtime dependency.
//
// Wires the merged dense EXL3 projection seam (exl3_dense_wiring.hpp) into prefill.cpp's dense projection call
// path with an explicit default-off contract:
//   * no dense host attached              -> handled=false (existing native/bf16 projection runs unchanged);
//   * host attached, layer not EXL3 dense -> handled=false (existing path unchanged, bit-identical);
//   * host attached, layer EXL3 dense      -> validate host + resolve role binding, reject padded strides
//     (ldx/ldy unsupported), dispatch resolve -> dequant-once per chunk -> existing FP16 GEMM callback
//     (`Exl3EngineOps::gemm_f16` = prefill.cpp's Gemm::f16), handled=true;
//   * EXL3 layer with a missing role/hook/scratch fails closed (never silently falls back to native).
//
// Planted negative controls (compile the host test with -D... -> binary MUST exit rc=1):
//   -DSTRATA_NEGCTL_EXL3_DENSE_CALLSITE_FALLBACK_ON_EXL3  (returns handled=false for an EXL3 dense layer)
//   -DSTRATA_NEGCTL_EXL3_DENSE_CALLSITE_ALLOW_STRIDES    (accepts nonzero ldx/ldy padded strides)
//   -DSTRATA_NEGCTL_EXL3_DENSE_CALLSITE_DEQUANT_PER_ROW  (dispatches one row at a time)
//   -DSTRATA_NEGCTL_EXL3_DENSE_CALLSITE_SKIP_HOST_VALIDATE (skips dense host hook validation)
#pragma once

#include <cstdint>
#include <string>

#include "strata/prefill/exl3_dense_wiring.hpp"

namespace strata::prefill::exl3 {

/// Attempts the EXL3 dense projection at a prefill.cpp call site.
/// `handled` is set true iff the EXL3 seam took the projection; false means the caller must run its existing
/// non-EXL3 path unchanged.  `ldx`/`ldy` are the prefill stride arguments (0 = contiguous); any nonzero stride on
/// an EXL3 dense projection is refused fail-closed (the seam's GEMM contract is contiguous [T][K]/[T][N]).
bool try_dispatch_dense_callsite(const Exl3DensePrefillHost* host, int64_t layer, DenseProjectionRole role,
                                 const uint16_t* x, float* y, int64_t rows, int64_t ldx, int64_t ldy,
                                 uint16_t* w16, uint64_t w_capacity_bytes, void* stream, const Exl3EngineOps& ops,
                                 DenseRunStats* stats, bool* handled, std::string& err);

}  // namespace strata::prefill::exl3
