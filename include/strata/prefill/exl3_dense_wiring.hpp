// include/strata/prefill/exl3_dense_wiring.hpp - production wiring seam for dense non-expert EXL3 projections
// (card 40a95b, exl3-dense-prefill-wiring).  Host-only: no CUDA/HIP runtime dependency.
//
// The merged dense dispatch seam (card d5f825, exl3_dense_dispatch.hpp) resolves ONE named `exl3_matrix`
// descriptor from a canonical `uh-exl3-pack` v1, validates it fail-closed, dequantizes it ONCE into the FP16
// engine row layout [n][k], and calls the existing FP16 GEMM contract `Y[T,N] = X[T,K] . W[N,K]^T`.
//
// This seam wires that contract into the engine's dense non-expert projection path (LFM3 / qwen4exp attention
// q/k/v/o and MLP gate/up/down):
//   * DenseLayerBinding: all dense EXL3 projections of one layer, resolved by exact pack descriptor name from a
//     strict role table (`self_attn.{q,k,v,o}_proj`, `feed_forward.w{1,2,3}` or `mlp.{gate,up,down}_proj`, each
//     with or without a trailing `.weight`), validated against caller geometry (`n_embd`, `q_dim`, `kv_dim`,
//     `n_ff`) and against the pack's raw `kind="dense"` tensors.
//   * resolve_dense_layer_binding(): default-off for non-EXL3 layers (`is_exl3=false`, no error).  When any
//     recognised dense projection role is an EXL3 matrix, the whole layer must be EXL3 dense matrices: mixed
//     EXL3+raw-dense roles, duplicate alias names for one role, missing family roles (partial attention/MLP),
//     overlapping matrix blob spans, wrong geometry, matrix bias, half-step bitrates and ambiguous names are all
//     refused fail-closed.
//   * Exl3DensePrefillHost + resolve_dense_prefill_layer() + validate_dense_prefill_host(): engine-attachment
//     contract mirroring Exl3PrefillHost (default off when no host is attached; existing non-EXL3 paths are
//     untouched).
//   * dispatch_dense_projection(): resolve -> dequantize ONCE per chunk/matrix -> existing engine FP16 GEMM
//     callback (`Exl3EngineOps::gemm_f16`, i.e. Gemm::f16 in prefill.cpp).  A scheduled device blob (when the
//     engine already staged the matrix) is honored explicitly; a shorter scheduled blob fails closed.  Zero rows
//     validates config and does no resolve/dequant/GEMM.
//
// Planted negative controls (compile the host test with -D... -> binary MUST exit rc=1):
//   -DSTRATA_NEGCTL_EXL3_DENSE_WIRING_ALLOW_BAD_GEOM     (accepts projection geometry mismatch)
//   -DSTRATA_NEGCTL_EXL3_DENSE_WIRING_ALLOW_MIXED        (accepts EXL3 matrix + raw dense mixed layer)
//   -DSTRATA_NEGCTL_EXL3_DENSE_WIRING_ALLOW_AMBIGUOUS    (accepts duplicate role aliases / overlapping blobs)
//   -DSTRATA_NEGCTL_EXL3_DENSE_WIRING_SKIP_HOST_HOOKS    (accepts missing host hooks/bindings)
//   -DSTRATA_NEGCTL_EXL3_DENSE_WIRING_SKIP_BIAS          (accepts a biased EXL3 dense matrix)
//   -DSTRATA_NEGCTL_EXL3_DENSE_WIRING_DEQUANT_PER_ROW    (dispatches dequant per activation row)
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "strata/exl3_loader.hpp"
#include "strata/prefill/exl3_dense_dispatch.hpp"
#include "strata/prefill/exl3_prefill_wiring.hpp"

namespace strata::prefill::exl3 {

/// Dense non-expert projection roles wired by this seam.  Values are stable indices into DenseLayerBinding.
enum class DenseProjectionRole : int {
    AttnQ = 0,
    AttnK = 1,
    AttnV = 2,
    AttnO = 3,
    MlpGate = 4,
    MlpUp = 5,
    MlpDown = 6,
};
inline constexpr size_t kDenseProjectionRoles = 7;

const char* dense_projection_role_name(DenseProjectionRole role);

/// Caller-supplied layer geometry (all axes are input/output features, both multiples of 128).
struct DenseProjectionGeometry {
    int64_t n_embd = 0;   ///< residual stream width H
    int64_t q_dim = 0;    ///< attention query projection output width (n_head * head_dim)
    int64_t kv_dim = 0;   ///< attention key/value projection output width (n_kv_head * head_dim)
    int64_t n_ff = 0;     ///< MLP intermediate width F
};

/// Resolves one role's expected (k, n) from the layer geometry; fails closed on non-positive/unsupported dims.
bool dense_projection_expected_geometry(DenseProjectionRole role, const DenseProjectionGeometry& geom, int64_t& k,
                                        int64_t& n, std::string& err);

/// One resolved layer binding: layouts indexed by DenseProjectionRole, `present[r]` true when resolved.
struct DenseLayerBinding {
    int64_t layer = -1;
    DenseProjectionGeometry geometry;
    std::array<DenseDequantLayout, kDenseProjectionRoles> layouts;
    std::array<bool, kDenseProjectionRoles> present{};
};

/// Resolves one dense EXL3 projection by exact matrix descriptor name and validates it against the role geometry.
/// Refuses raw `kind="dense"` names (mixed layout), missing/duplicate names, unsupported biases and geometry
/// mismatches fail-closed.
bool resolve_dense_projection_binding(const strata::exl3load::Exl3Pack& pack, const std::string& name,
                                      DenseProjectionRole role, const DenseProjectionGeometry& geom,
                                      DenseDequantLayout& out, std::string& err);

/// Scans the canonical pack for one layer's recognised dense projection roles (both EXL3 `matrices` and raw
/// `kind="dense"` entries).  Returns success with `*is_exl3 = false` and an empty binding when the layer has no
/// recognised dense EXL3 projections (default-off for non-EXL3 layers).  When the layer uses EXL3 dense matrices,
/// every role of each present family (attention q/k/v/o, MLP gate/up/down) must resolve as a unique EXL3 matrix
/// of the expected geometry; mixed raw-dense roles, partial families, duplicate aliases, overlapping matrix blob
/// spans and bias-carrying matrices fail closed with `err`.
bool resolve_dense_layer_binding(const strata::exl3load::Exl3Pack& pack, int64_t layer,
                                 const DenseProjectionGeometry& geom, DenseLayerBinding& out, bool* is_exl3,
                                 std::string& err);

/// Engine-attached host hooks / bindings for dense EXL3 projections (mirrors Exl3PrefillHost; default off).
struct Exl3DensePrefillHost {
    void* ctx = nullptr;
    const DenseLayerBinding* layers = nullptr;
    size_t n_layers = 0;
    /// Required: true iff `layer` is an EXL3 dense-projection layer.
    bool (*layer_is_exl3_dense)(void* ctx, int64_t layer) = nullptr;
    /// Resolve the named matrix blob bytes (host resident or device pointer, valid through dequant).
    bool (*resolve_dense)(void* ctx, const char* name, const uint8_t** blob, uint64_t* bytes) = nullptr;
    /// Dequantize one dense EXL3 matrix into FP16 engine row layout w16[n][k].  Called ONCE per chunk.
    bool (*dequant_dense_f16)(void* ctx, const uint8_t* blob, const DenseDequantLayout& lay, uint16_t* w16,
                              void* stream) = nullptr;
    /// Optional engine-scheduled blob lookup (loader host staged blob / device pointer).  Returns true with
    /// *blob=nullptr,*bytes=0 when no blob is scheduled; false on lookup error.  When non-null the prefill call site
    /// passes the scheduled pointer/bytes into try_dispatch_dense_callsite/dispatch_dense_projection.
    bool (*scheduled_dense_blob)(void* ctx, int64_t layer, DenseProjectionRole role, const uint8_t** blob,
                                 uint64_t* bytes) = nullptr;
};

/// One dense projection invocation at the engine call site (row-contiguous engine buffers, matching PromptRun).
struct DenseProjectionRun {
    int64_t layer = -1;
    DenseProjectionRole role = DenseProjectionRole::AttnQ;
    const DenseLayerBinding* binding = nullptr;
    int64_t rows = 0;
    const uint16_t* x = nullptr;     ///< [rows][k] FP16 bits
    uint16_t* w16 = nullptr;         ///< FP16 scratch [n][k]
    uint64_t w_capacity_bytes = 0;
    float* y = nullptr;              ///< [rows][n] F32 output
    void* stream = nullptr;
    /// Engine-scheduled device blob for this matrix (prefill staging/cache).  When non-null the seam honors it
    /// explicitly instead of calling the host resolver; a blob shorter than the layout fails closed.
    const uint8_t* scheduled_blob = nullptr;
    uint64_t scheduled_blob_bytes = 0;
};

/// Validates the attached dense host: required hooks + binding pointer when layers are declared.
bool validate_dense_prefill_host(const Exl3DensePrefillHost& host, std::string& err);

/// Looks up `layer` in the attached host: non-EXL3 layers return is_exl3=false/out=nullptr (existing engine path
/// unchanged); EXL3 layers require a valid binding and all hooks or fail closed with `err`.
bool resolve_dense_prefill_layer(const Exl3DensePrefillHost& host, int64_t layer, const DenseLayerBinding** out,
                                 bool* is_exl3, std::string& err);

/// Dispatches one dense EXL3 projection: validates the host/layer/role/layout/geometry/scratch, resolves the blob
/// (scheduled or host hook), dequantizes W ONCE, and calls the existing engine FP16 GEMM callback
/// (`ops.gemm_f16`, signature-identical to Gemm::f16).  Zero rows validates config and does no resolve/dequant/GEMM.
bool dispatch_dense_projection(const DenseProjectionRun& run, const Exl3DensePrefillHost& host,
                               const Exl3EngineOps& ops, DenseRunStats* stats, std::string& err);

}  // namespace strata::prefill::exl3
