// include/strata/prefill/exl3_dense_loader_host.hpp - canonical-pack dense EXL3 loader host + scheduled blob
// contract (card bc7a5a, exl3-dense-mlp-fullpath-impl).  Host-only: no CUDA/HIP runtime dependency.
//
// Builds validated DenseLayerBinding tables from a canonical `uh-exl3-pack` v1 (`Exl3Pack`) via the merged
// exl3_dense_wiring seam, exposes Exl3DensePrefillHost resolve/dequant hooks, and owns staged (scheduled) matrix
// blobs per (layer, role).  Scheduled-blob contract: the loader host owns the staged bytes and keeps them valid
// until the dequant kernel/CPU reference completes on the compute stream; the resolve hook prefers the scheduled
// pointer; a short staged blob fails closed at stage time and a short scheduled pointer fails closed at dispatch.
// `dequant_hook` (optional) lets a device implementation plug the Wave32 dense dequant-once FP16 hook while the
// loader host keeps ownership of resolve/scheduled lookup; null = CPU reference dequant.
//
// Planted negative controls for the full-path host test (compile with -D... -> binary MUST exit rc=1):
//   -DSTRATA_NEGCTL_EXL3_DENSE_FULLPATH_ALLOW_BAD_GEOM   (accepts projection geometry mismatch)
//   -DSTRATA_NEGCTL_EXL3_DENSE_FULLPATH_ALLOW_MIXED      (accepts mixed EXL3+raw-dense layer)
//   -DSTRATA_NEGCTL_EXL3_DENSE_FULLPATH_SKIP_RANGE       (skips pack blob range check)
//   -DSTRATA_NEGCTL_EXL3_DENSE_FULLPATH_SKIP_SHORT_BLOB  (accepts short staged blob)
//   -DSTRATA_NEGCTL_EXL3_DENSE_FULLPATH_ALLOW_HALFSTEP   (accepts half-step dense matrix)
// (DEQUANT_PER_ROW / MLP_FALLBACK / SKIP_HOST_VALIDATE are handled in exl3_dense_callsite.cpp with the same
// FULLPATH macro names.)
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "strata/exl3_loader.hpp"
#include "strata/prefill/exl3_dense_wiring.hpp"

namespace strata::prefill::exl3 {

struct StagedDenseBlob {
    int64_t layer = -1;
    DenseProjectionRole role = DenseProjectionRole::AttnQ;
    std::string name;
    std::vector<uint8_t> bytes;
};

struct StagedDeviceDenseBlob {
    int64_t layer = -1;
    DenseProjectionRole role = DenseProjectionRole::AttnQ;
    std::string name;
    const uint8_t* ptr = nullptr;   ///< caller/engine-owned device blob valid through dequant on compute stream
    uint64_t bytes = 0;
};

struct CachedDenseBlob {
    std::string name;
    std::vector<uint8_t> bytes;
};

struct Exl3DenseLoaderHost {
    strata::exl3load::Exl3Pack pack;
    std::vector<DenseLayerBinding> layers;
    std::vector<StagedDenseBlob> staged;
    std::vector<StagedDeviceDenseBlob> staged_device;
    std::vector<CachedDenseBlob> cache;
    /// Optional engine/device dequant override (e.g. exl3_dense_dequant_f16_device hook). Null = CPU reference.
    bool (*dequant_hook)(void* ctx, const uint8_t* blob, const DenseDequantLayout& lay, uint16_t* w16,
                         void* stream) = nullptr;
    void* dequant_ctx = nullptr;
    int64_t resolve_calls = 0;
    int64_t dequant_calls = 0;
    int64_t scheduled_lookup_calls = 0;
    bool fail_resolve = false;
    bool fail_dequant = false;
};

/// Builds validated layer bindings for every supplied `(layer, geometry)` pair (rejecting duplicate/negative
/// layers, legacy packs, missing pack file, mixed/partial/ambiguous layouts, bad geometry, half-step matrices and
/// blob ranges out of file).  Requires at least one EXL3 dense layer (fail-closed).
bool build_exl3_dense_loader_host(const strata::exl3load::Exl3Pack& pack,
                                  const std::vector<std::pair<int64_t, DenseProjectionGeometry>>& layer_geometry,
                                  Exl3DenseLoaderHost& out, std::string& err);

/// Returns an engine-attached host whose ctx is `host` and hooks are layer_is_exl3_dense/resolve_dense/
/// dequant_dense_f16/scheduled_dense_blob.
Exl3DensePrefillHost make_exl3_dense_loader_host_hooks(Exl3DenseLoaderHost* host);

/// Stages a copy of one matrix blob as the scheduled blob for (layer, role).  Requires a present EXL3 binding
/// for that role and exact byte count (short/long/null refused fail-closed).
bool exl3_dense_loader_stage_blob(Exl3DenseLoaderHost* host, int64_t layer, DenseProjectionRole role,
                                  const uint8_t* blob, uint64_t bytes, std::string& err);

/// Stages a caller/engine-owned DEVICE blob pointer for (layer, role) (no copy).  Ownership contract: caller keeps
/// the device allocation valid until the dequant kernel completes on the compute stream; exact layout blob_bytes
/// required.  Scheduled/resolve hooks return this device pointer (preferred over host staged blobs) for device hooks.
bool exl3_dense_loader_stage_device_blob(Exl3DenseLoaderHost* host, int64_t layer, DenseProjectionRole role,
                                         const uint8_t* device_blob, uint64_t bytes, std::string& err);

/// Scheduled blob lookup for a layer/role: returns true with *blob=nullptr,*bytes=0 when none staged; false only
/// on malformed arguments.
bool exl3_dense_loader_scheduled_blob(const Exl3DenseLoaderHost* host, int64_t layer, DenseProjectionRole role,
                                      const uint8_t** blob, uint64_t* bytes, std::string& err);

/// Resolves one matrix by exact name: staged blob preferred (validated size), else cached bounded read from the
/// canonical pack file at the layout's blob_offset/blob_bytes.  Fail-closed on missing/ambiguous name, range or read.
bool exl3_dense_loader_resolve_blob(Exl3DenseLoaderHost* host, const char* name, const uint8_t** blob,
                                    uint64_t* bytes, std::string& err);

// Validation helpers used by build/stage/resolve and exercised by the host test / planted negctls.
bool exl3_dense_fullpath_check_geometry(DenseProjectionRole role, const DenseProjectionGeometry& geom,
                                        const DenseDequantLayout& lay, std::string& err);
bool exl3_dense_fullpath_check_mixed(const strata::exl3load::Exl3Pack& pack, int64_t layer, std::string& err);
bool exl3_dense_fullpath_check_blob_range(const strata::exl3load::Exl3Pack& pack, const DenseDequantLayout& lay,
                                          std::string& err);
bool exl3_dense_fullpath_check_half_step(const strata::exl3load::Exl3Pack& pack, int64_t layer, std::string& err);

}  // namespace strata::prefill::exl3
