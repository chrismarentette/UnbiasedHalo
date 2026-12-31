// src/prefill/exl3_dense_callsite.cpp - see include/strata/prefill/exl3_dense_callsite.hpp.
#include "strata/prefill/exl3_dense_callsite.hpp"

namespace strata::prefill::exl3 {

bool try_dispatch_dense_callsite(const Exl3DensePrefillHost* host, int64_t layer, DenseProjectionRole role,
                                 const uint16_t* x, float* y, int64_t rows, int64_t ldx, int64_t ldy,
                                 uint16_t* w16, uint64_t w_capacity_bytes, void* stream, const Exl3EngineOps& ops,
                                 DenseRunStats* stats, bool* handled, std::string& err,
                                 const uint8_t* scheduled_blob, uint64_t scheduled_blob_bytes) {
    if (stats) *stats = DenseRunStats{};
    if (handled) *handled = false;
    err.clear();
    if (host == nullptr) return true;   // default-off: no host attached, existing path unchanged
#if !defined(STRATA_NEGCTL_EXL3_DENSE_CALLSITE_SKIP_HOST_VALIDATE) && \
    !defined(STRATA_NEGCTL_EXL3_DENSE_FULLPATH_SKIP_HOST_VALIDATE)
    if (!validate_dense_prefill_host(*host, err)) return false;
#endif
    const DenseLayerBinding* binding = nullptr;
    bool is_exl3 = false;
    if (!resolve_dense_prefill_layer(*host, layer, &binding, &is_exl3, err)) return false;
#if defined(STRATA_NEGCTL_EXL3_DENSE_CALLSITE_FALLBACK_ON_EXL3)
    if (is_exl3) {
        // Planted negative control: silently fall back to the non-EXL3 path on an EXL3 dense layer.
        if (handled) *handled = false;
        return true;
    }
#endif
    if (!is_exl3) return true;   // non-EXL3 layer: existing path unchanged
    if (binding == nullptr) {
        err = "exl3 dense callsite: EXL3 layer " + std::to_string(layer) + " has no dense binding";
        return false;
    }
#if !defined(STRATA_NEGCTL_EXL3_DENSE_CALLSITE_ALLOW_STRIDES)
    if (ldx != 0 || ldy != 0) {
        err = "exl3 dense callsite: padded strides (ldx=" + std::to_string(ldx) + ", ldy=" + std::to_string(ldy) +
              ") are unsupported for EXL3 dense projections";
        return false;
    }
#else
    (void) ldx;
    (void) ldy;
#endif
    const int ridx = (int) role;
    if (ridx < 0 || (size_t) ridx >= kDenseProjectionRoles || !binding->present[(size_t) ridx]) {
        err = "exl3 dense callsite: layer " + std::to_string(layer) + " has no EXL3 dense binding for role " +
              dense_projection_role_name(role);
        return false;
    }
#if defined(STRATA_NEGCTL_EXL3_DENSE_CALLSITE_MLP_FALLBACK) || \
    defined(STRATA_NEGCTL_EXL3_DENSE_FULLPATH_MLP_FALLBACK)
    // Planted negative control: silently fall back to the native path for MLP dense roles.
    if (role == DenseProjectionRole::MlpGate || role == DenseProjectionRole::MlpUp ||
        role == DenseProjectionRole::MlpDown) {
        if (handled) *handled = false;
        return true;
    }
#endif
    DenseProjectionRun run;
    run.layer = layer;
    run.role = role;
    run.binding = binding;
    run.rows = rows;
    run.x = x;
    run.w16 = w16;
    run.w_capacity_bytes = w_capacity_bytes;
    run.y = y;
    run.stream = stream;
    run.scheduled_blob = scheduled_blob;
    run.scheduled_blob_bytes = scheduled_blob_bytes;

#if defined(STRATA_NEGCTL_EXL3_DENSE_CALLSITE_DEQUANT_PER_ROW) || \
    defined(STRATA_NEGCTL_EXL3_DENSE_FULLPATH_DEQUANT_PER_ROW)
    // Planted negative control: dispatch one activation row at a time (dequantizes once per row).
    DenseRunStats total;
    std::string rerr;
    for (int64_t r = 0; r < rows; ++r) {
        DenseProjectionRun rr = run;
        rr.rows = 1;
        const int64_t k = binding->layouts[(size_t) ridx].matrix.shape.k;
        const int64_t n = binding->layouts[(size_t) ridx].matrix.shape.n;
        rr.x = x + (size_t) r * (size_t) k;
        rr.y = y + (size_t) r * (size_t) n;
        DenseRunStats st;
        if (!dispatch_dense_projection(rr, *host, ops, &st, rerr)) {
            err = "exl3 dense callsite: " + rerr;
            return false;
        }
        total.dequant_calls += st.dequant_calls;
        total.gemm_calls += st.gemm_calls;
        total.rows += st.rows;
        total.blob_bytes = st.blob_bytes;
    }
    if (stats) *stats = total;
    if (handled) *handled = true;
    return true;
#else
    if (!dispatch_dense_projection(run, *host, ops, stats, err)) {
        err = "exl3 dense callsite: " + err;
        return false;
    }
    if (handled) *handled = true;
    return true;
#endif
}

}  // namespace strata::prefill::exl3
