// include/strata/prefill/exl3_dense_dispatch.hpp - host-only dense non-expert EXL3 matrix dispatch seam
// (card d5f825, exl3-dense-dispatch).
//
// Canonical `uh-exl3-pack` v1 packs (docs/EXL3_PACK_FORMAT.md) list dense non-expert EXL3 matrices (attention
// q/k/v/o, MLP gate/up/down, ...) as `kind = "exl3_matrix"` manifest entries (`Exl3Pack.matrices`).  The merged
// expert seams (exl3_integration.hpp / exl3_prefill_wiring.hpp) only consume routed-expert v8 blobs, and the
// raw dense seam (`resolve_dense_from_pack`) only reads `kind = "dense"` bytes.  This header is the bounded
// missing seam for one dense EXL3 matrix:
//
//   resolve_dense_exl3_matrix_from_pack()  name -> validated DenseDequantLayout (canonical single-file pack only)
//   plan_dense_exl3_dequant()              validates the layout + FP16 row-layout scratch fit fail-closed
//   dequant_dense_exl3_matrix_cpu()        CPU reference: EXL3 blob -> FP16 engine row layout [n][k]
//   run_dense_exl3_matrix()                resolve -> dequantize W ONCE -> existing FP16 GEMM hook
//   make_host_dense_hooks()                CPU reference hooks (resolve/read + dequant + GEMM)
//   make_exl3_dense_engine_hooks()         adapter from the merged Exl3EngineOps FP16 GEMM callback
//
// Orientation / target layout: an EXL3 matrix has `k` inputs and `n` outputs and the pack stores W[k][n]
// (input-features x output-features, docs/EXL3_PACK_FORMAT.md §3).  The engine FP16 GEMM hook contract
// (include/strata/prefill/exl3_prompt.hpp Exl3PromptHooks::gemm_f16 / exl3_prefill_wiring.hpp Exl3EngineOps)
// is Y[T,N] = X[T,K] . Wf16[N,K]^T with Wf16 row-major [n][k].  Dequantization therefore reconstructs
// W = diag(suh) Hk inner Hn diag(svh) and stores it transposed as w16[j*k + i] = fp16(W[i*n + j]).
// Dequantization runs ONCE per matrix per prompt chunk, independent of the number of activation rows T.
//
// Fail-closed rules (resolver): canonical single-file pack schema, exact unique matrix name in `matrices`,
// integer K=1..8 (k2 even 2..16; half-step k2=3/5/7 is refused even though the pack format accepts it),
// cb 0..2, type_id == 0xE300|(cb<<5)|k2, k/n positive multiples of 128, exact blob byte count
// 2*k + 2*n + (k/16)*(n/16)*16*k2, common matrix layout rules (suh/svh/trellis non-overlapping, trellis
// 4-byte aligned), and blob range inside the pack file.  Existing expert/raw-dense/default paths are untouched.
//
// Planted negative controls (compile the host test with -D...; the binary MUST exit rc=1):
//   -DSTRATA_NEGCTL_EXL3_DENSE_ALLOW_HALFSTEP  (accepts half-step k2)
//   -DSTRATA_NEGCTL_EXL3_DENSE_ALLOW_BAD_GEOM  (accepts non-128 / non-positive axes)
//   -DSTRATA_NEGCTL_EXL3_DENSE_SKIP_BYTES      (skips exact blob byte-count validation)
//   -DSTRATA_NEGCTL_EXL3_DENSE_SKIP_TYPEID     (skips type_id <-> (cb,k2) consistency)
//   -DSTRATA_NEGCTL_EXL3_DENSE_ALLOW_DUP_NAME  (returns the first duplicate matrix name)
//   -DSTRATA_NEGCTL_EXL3_DENSE_SKIP_RANGE      (skips file/blob range + short-blob checks)
//   -DSTRATA_NEGCTL_EXL3_DENSE_DEQUANT_PER_ROW (dequantizes once per activation row instead of once)
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "strata/exl3_loader.hpp"
#include "strata/prefill/exl3_prefill_wiring.hpp"
#include "strata/prefill/exl3_prompt.hpp"

namespace strata::prefill::exl3 {

/// Resolved dense EXL3 matrix descriptor (all offsets absolute in the canonical pack file; `matrix` offsets
/// are relative to the start of the matrix blob at `matrix.suh_off == 0`).
struct DenseDequantLayout {
    std::string name;
    uint64_t blob_offset = 0;   ///< absolute pack file offset of the matrix blob
    uint64_t blob_bytes = 0;
    MatrixLayout matrix;        ///< suh[2*k] @0, svh[2*n] @2k, trellis @2(k+n)
};

/// Resolves one dense EXL3 matrix by exact name from the loader-validated canonical pack and validates geometry,
/// type/storage rules and blob range fail-closed.  Legacy directory packs are refused.  Duplicate names are
/// refused defensively even though the loader already rejects them.
bool resolve_dense_exl3_matrix_from_pack(const strata::exl3load::Exl3Pack& pack, const std::string& name,
                                         DenseDequantLayout& out, std::string& err);

/// FP16 engine row-layout scratch plan for one dense matrix: w16 = [n][k] uint16 (row j = output j, columns
/// = input features).  Rejects invalid layouts and insufficient capacity before any dispatch.
struct DenseDequantPlan {
    bool eligible = false;
    std::string reason;
    int64_t k = 0, n = 0;
    uint64_t w_elems = 0, w_bytes = 0;
};

DenseDequantPlan plan_dense_exl3_dequant(const DenseDequantLayout& lay, uint64_t w_capacity_bytes);

/// CPU reference dequantization of one dense EXL3 matrix blob into the FP16 engine row layout w16[n][k].
/// `blob` starts at the matrix's suh vector (`layout.blob_offset`).  Fails closed on any layout/blob mismatch.
bool dequant_dense_exl3_matrix_cpu(const uint8_t* blob, uint64_t blob_bytes, const DenseDequantLayout& lay,
                                   uint16_t* w16, std::string& err);

/// Hooks: same host-only shape as the merged expert/engine hook contract (no GPU runtime types).
struct Exl3DenseHooks {
    void* ctx = nullptr;
    /// Resolve the named matrix's blob bytes (resident/staged pointer, must stay valid through dequant).
    bool (*resolve_dense)(void* ctx, const char* name, const uint8_t** blob, uint64_t* bytes) = nullptr;
    /// Dequantize one dense EXL3 matrix into FP16 engine row layout w16[n][k].  Called ONCE per matrix run.
    bool (*dequant_dense_f16)(void* ctx, const uint8_t* blob, const DenseDequantLayout& lay, uint16_t* w16,
                              void* stream) = nullptr;
    /// Existing FP16 GEMM: Y[T,N] = X[T,K] . W[N,K]^T (X/W FP16 bits, Y F32).  Signature-identical to
    /// Exl3PromptHooks::gemm_f16 and Exl3EngineOps::gemm_f16.
    bool (*gemm_f16)(void* ctx, const uint16_t* x, const uint16_t* w, float* y, int64_t T, int64_t N, int64_t K,
                     void* stream) = nullptr;
};

/// One dense matrix invocation: resolved layout + activations + FP16 weight scratch + output.
struct DensePromptRun {
    const char* name = nullptr;
    const DenseDequantLayout* layout = nullptr;
    int64_t k = 0, n = 0;
    const uint16_t* x = nullptr;   ///< [rows][k] FP16 bits
    int64_t rows = 0;              ///< activation rows T
    uint16_t* w16 = nullptr;       ///< FP16 scratch [n][k]
    uint64_t w_capacity_bytes = 0;
    float* y = nullptr;            ///< [rows][n] F32 output
    void* stream = nullptr;
};

struct DenseRunStats {
    int64_t dequant_calls = 0;
    int64_t gemm_calls = 0;
    int64_t rows = 0;
    int64_t blob_bytes = 0;
};

/// Execute one dense EXL3 matrix: validate layout/scratch/hooks -> resolve blob -> dequantize W once ->
/// existing FP16 GEMM.  Zero rows validates config and does no resolve/dequant/GEMM (matching the expert path).
/// Any null hook/buffer, short blob, or hook false fails closed with `err`.
bool run_dense_exl3_matrix(const DensePromptRun& run, const Exl3DenseHooks& hooks, DenseRunStats& stats,
                           std::string* err = nullptr);

/// CPU reference hook context (bounded name lookup + blob cache + exact call counters).
struct HostDenseCtx {
    const strata::exl3load::Exl3Pack* pack = nullptr;
    struct CachedBlob {
        std::string name;
        std::vector<uint8_t> bytes;
    };
    std::vector<CachedBlob> cache;
    int64_t resolve_calls = 0;
    int64_t dequant_calls = 0;
    int64_t gemm_calls = 0;
    bool fail_resolve = false;
    bool fail_dequant = false;
};

Exl3DenseHooks make_host_dense_hooks(HostDenseCtx* ctx);

/// Adapter context pairing the dense resolve/dequant context with the merged engine FP16 GEMM callback
/// (`Exl3EngineOps` from exl3_prefill_wiring.hpp).  Caller owns storage and keeps it alive for the run.
struct Exl3DenseEngineAdapter {
    void* dense_ctx = nullptr;
    Exl3DenseHooks dense_hooks;   ///< resolve_dense/dequant_dense_f16 read from here; gemm_f16 ignored
    Exl3EngineOps gemm_ops;       ///< engine FP16 GEMM callback (prefill.cpp m.gemm.f16)
};

Exl3DenseHooks make_exl3_dense_engine_hooks(Exl3DenseEngineAdapter* adapter);

}  // namespace strata::prefill::exl3
