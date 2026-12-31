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
// Scope / integration constraints (documented per cold review d27fd4):
//   * prefill.cpp wires the QSA attention dense projections attn_k/v/q/output.weight (roles
//     AttnK/AttnV/AttnQ/AttnO) AND the MLP dense projections ffn_gate/up/down_shexp.weight -> MlpGate/MlpUp/
//     MlpDown (canonical pack names `mlp.shared_expert.{gate,up,down}_proj[.weight]` and `feed_forward.w{1,3,2}`
//     / `mlp.{gate,up,down}_proj`).  Other dense weights (conv/ssm/indexer/norms/router/attn gate_proj) remain
//     native/bf16 and are not classified as dense EXL3 projection roles.
//   * Padded strides are refused fail-closed: with STRATA_PF_PAD=1 && STRATA_PF_GEMM=1 at T>=64 prefill.cpp passes
//     ld_a = ZV+ZV_PAD as ldx for attn_output; an EXL3 dense layer aborts with the explicit padded-stride error
//     (no fallback to native, which is absent for EXL3 dense weights).  Those opt-in switches are unsupported for
//     EXL3 dense layers until a contiguous-copy path is added.
//   * prefill.cpp supplies m.gemm.scratch() with capacity m.gemm.scratch_elems()*2 bytes (32M FP16 elems = 64 MiB
//     at GEMM_SCRATCH); a larger dense matrix fails closed at runtime (no dynamic fallback).  The dequant hook must
//     write w16 in stream order on m.cs because Gemm::native shares the same scratch buffer on that stream.
//
// Planted negative controls (compile the host test with -D... -> binary MUST exit rc=1):
//   -DSTRATA_NEGCTL_EXL3_DENSE_CALLSITE_FALLBACK_ON_EXL3  (returns handled=false for an EXL3 dense layer)
//   -DSTRATA_NEGCTL_EXL3_DENSE_CALLSITE_ALLOW_STRIDES    (accepts nonzero ldx/ldy padded strides)
//   -DSTRATA_NEGCTL_EXL3_DENSE_CALLSITE_DEQUANT_PER_ROW  (dispatches one row at a time)
//   -DSTRATA_NEGCTL_EXL3_DENSE_CALLSITE_SKIP_HOST_VALIDATE (skips dense host hook validation)
//   -DSTRATA_NEGCTL_EXL3_DENSE_CALLSITE_MLP_FALLBACK     (returns handled=false for MLP dense roles)
#pragma once

#include <cstdint>
#include <string>

#include "strata/prefill/exl3_dense_wiring.hpp"

namespace strata::prefill::exl3 {

/// True iff `binding` has a present EXL3 dense layout for `role`.  Partial-family layers (e.g. attention EXL3 +
/// native MLP or MLP-only EXL3) dispatch only their present EXL3 roles; absent roles fall back to native_proj.
inline bool dense_callsite_role_active(const DenseLayerBinding* binding, DenseProjectionRole role) {
    const int ridx = (int) role;
    return binding != nullptr && ridx >= 0 && (size_t) ridx < kDenseProjectionRoles &&
           binding->present[(size_t) ridx];
}

/// Attempts the EXL3 dense projection at a prefill.cpp call site.
/// `handled` is set true iff the EXL3 seam took the projection; false means the caller must run its existing
/// non-EXL3 path unchanged.  `ldx`/`ldy` are the prefill stride arguments (0 = contiguous); any nonzero stride on
/// an EXL3 dense projection is refused fail-closed (the seam's GEMM contract is contiguous [T][K]/[T][N]).
bool try_dispatch_dense_callsite(const Exl3DensePrefillHost* host, int64_t layer, DenseProjectionRole role,
                                 const uint16_t* x, float* y, int64_t rows, int64_t ldx, int64_t ldy,
                                 uint16_t* w16, uint64_t w_capacity_bytes, void* stream, const Exl3EngineOps& ops,
                                 DenseRunStats* stats, bool* handled, std::string& err,
                                 const uint8_t* scheduled_blob = nullptr, uint64_t scheduled_blob_bytes = 0);

}  // namespace strata::prefill::exl3
