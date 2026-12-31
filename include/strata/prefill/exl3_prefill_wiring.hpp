// include/strata/prefill/exl3_prefill_wiring.hpp - production EXL3 prompt dispatch seam for src/prefill/prefill.cpp
// (card e52156, w3-prefill-wiring).  Host-only: no CUDA/HIP runtime dependency.
//
// The merged W3 integration contract (card 6f3272) exposes loader v8 expert records and the prompt orchestration
// run_exl3_prompt_expert().  This header is the engine-side call-site contract:
//   * Exl3PrefillLayerBinding: one layer's v8 table/summary plus its per-expert ExpertDequantLayout records
//     resolved from the canonical loader (per-expert offsets authoritative; never base + expert * stride).
//   * Exl3PrefillHost: attached to Prefill with set_exl3_prefill(); default-off.  Supplies the layer eligibility
//     predicate plus the loader resolve_expert and kernel dequant_expert_f16 hooks.
//   * Exl3EngineOps: the engine's existing FP16 GEMM / swiglu_interleaved callbacks, wrapped for the prompt hooks.
//   * dispatch_exl3_prefill_seam(): called from prefill.cpp at the per-expert compute seam; validates the v8
//     record/layout/geometry/scheduled blob and calls run_exl3_prompt_expert().  (The F16A small-expert branch
//     is not wired: EXL3 layers force the fused/F16A path off; a future hybrid must add that seam explicitly.)
//   * validate_exl3_prefill_host(): refuses mixed-v8 peer mode / uniform cache open through the merged
//     peer_refusal_reason() / v8_uniform_cache_open_verdict() policy and fails closed on missing/thin hooks.
//
// Planted negative controls (compile the host test with -D... -> MUST exit rc=1):
//   -DSTRATA_NEGCTL_EXL3_PREFILL_UNIFORM_OFFSET       (treats mixed v8 blobs as base + expert * stride)
//   -DSTRATA_NEGCTL_EXL3_PREFILL_SKIP_AUTHORITATIVE   (skips the layout-vs-v8-record consistency check)
//   -DSTRATA_NEGCTL_EXL3_PREFILL_ALLOW_MIXED_PEER     (allows peer mode on non-uniform v8)
//   -DSTRATA_NEGCTL_EXL3_PREFILL_ALLOW_UNIFORM_CACHE  (allows uniform ExpertCache::open on mixed v8)
//   -DSTRATA_NEGCTL_EXL3_PREFILL_SKIP_HOOK_CHECK      (accepts missing layer/resolve/dequant hooks)
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "strata/exl3_loader.hpp"
#include "strata/prefill/exl3_layout.hpp"
#include "strata/prefill/exl3_prompt.hpp"

namespace strata::prefill::exl3 {

/// One EXL3 layer's v8 record table + resolved prompt layouts (indexed by expert id).
/// Treated as IMMUTABLE after build_exl3_prefill_bindings(): validation is memoized on the binding/layout pointer
/// identity + geometry; any change requires rebuilding the bindings (a copy or new vector has a new key, so the
/// bounded cache misses and re-validates fail-closed).
struct Exl3PrefillLayerBinding {
    int64_t layer = -1;
    int64_t n_embd = 0;
    int64_t n_ff = 0;
    V8LayerTable v8_table;
    V8LayerSummary v8_summary;
    /// Per-expert layouts resolved from the canonical loader records.  `experts[e].blob_offset` and
    /// `experts[e].blob_bytes` are authoritative (the v8 record's own offset/size), never a uniform stride.
    std::vector<ExpertDequantLayout> experts;
};

/// Builds validated bindings for every expert layer of a canonical EXL3 pack through the merged loader v8 resolver
/// (build_v8_tables_from_pack + resolve_expert_layout_from_pack).  Fails closed on legacy packs, missing layers,
/// half-step k2, codebook mismatch, unsupported geometry, or any layout/record mismatch.
bool build_exl3_prefill_bindings(const strata::exl3load::Exl3Pack& pack,
                                 std::vector<Exl3PrefillLayerBinding>& layers, std::string& err);

/// Engine-attached host hooks / bindings for EXL3 layers.  Default off: Prefill runs its existing paths when no
/// host is attached.
struct Exl3PrefillHost {
    void* ctx = nullptr;
    /// Array of `n_layers` layer bindings owned by the caller for the lifetime of the Prefill.
    const Exl3PrefillLayerBinding* layers = nullptr;
    size_t n_layers = 0;
    /// True when the engine opened ExpertCache::open() with one uniform slot size (must be refused for mixed v8).
    bool uniform_cache_open = false;
    /// Required when the host is attached: true iff `layer` is an EXL3-format layer.
    bool (*layer_is_exl3)(void* ctx, int64_t layer) = nullptr;
    /// Merged W3 hook contract: loader v8 resolve_expert (device blob + bytes) and kernel dequant_expert_f16.
    bool (*resolve_expert)(void* ctx, int64_t layer, int64_t expert, const uint8_t** blob, uint64_t* bytes) = nullptr;
    bool (*dequant_expert_f16)(void* ctx, const uint8_t* blob, const ExpertDequantLayout& lay, uint16_t* gu16,
                               uint16_t* down16, void* stream) = nullptr;
};

/// Engine FP16 path callbacks wrapped into the prompt hook contract (prefill.cpp supplies m.gemm.f16 and
/// swiglu_interleaved; tests supply CPU reference callbacks).
struct Exl3EngineOps {
    void* ctx = nullptr;
    bool (*gemm_f16)(void* ctx, const uint16_t* x, const uint16_t* w, float* y, int64_t T, int64_t N, int64_t K,
                     void* stream) = nullptr;
    bool (*swiglu_interleaved)(void* ctx, const float* gu, uint16_t* h16, int64_t rows, int64_t n_ff,
                               void* stream) = nullptr;
};

/// The prefill.cpp call site wired through this seam.  Only the per-expert FP16 compute seam is production-reachable:
/// EXL3 layers force the fused/F16A path off in prefill.cpp, so the F16A small-expert fallback branch (which lives
/// inside the fused block) is intentionally NOT claimed as an EXL3 dispatch seam here; a future EXL3 F16A hybrid
/// must add and test that seam explicitly.
enum class Exl3PrefillSeam {
    PerExpertCompute = 0,   ///< per-expert FP16 compute seam (non-MMQ branch in prefill.cpp)
};

/// One seam invocation's buffers (all row-contiguous engine buffers, matching PromptRun).
struct Exl3SeamRun {
    int64_t layer = -1;
    const Exl3PrefillLayerBinding* binding = nullptr;
    int64_t expert = -1;
    int64_t n_embd = 0, n_ff = 0;
    int64_t routed_rows = 0;
    const uint16_t* x = nullptr;
    uint16_t* gu16 = nullptr;
    uint16_t* down16 = nullptr;
    float* gu_acc = nullptr;
    uint16_t* h16 = nullptr;
    float* down_acc = nullptr;
    uint64_t gu_capacity_bytes = 0, down_capacity_bytes = 0;
    void* stream = nullptr;
    /// Schedule context (prefill.cpp): the engine's already-scheduled device blob for this (layer, expert) and
    /// its guaranteed usable byte count (per-expert v8 record size).  When non-null the seam resolver honors this
    /// scheduled pointer explicitly instead of calling the loader hook; when null the loader resolve_expert hook
    /// supplies the blob.  A scheduled blob shorter than the v8 record fails closed.
    const uint8_t* scheduled_blob = nullptr;
    uint64_t scheduled_blob_bytes = 0;
};

/// Looks up `layer` in the attached host: non-EXL3 layers return is_exl3=false/out=nullptr (existing engine path
/// unchanged); EXL3 layers require a valid binding and all hooks or fail closed with `err`.
bool resolve_exl3_prefill_layer(const Exl3PrefillHost& host, int64_t layer,
                                const Exl3PrefillLayerBinding** out, bool* is_exl3, std::string& err);

/// Validates the attached host: missing hooks/bindings fail closed; mixed-v8 peer mode and uniform cache open are
/// refused through peer_refusal_reason() / v8_uniform_cache_open_verdict() (sized slots required).
bool validate_exl3_prefill_host(const Exl3PrefillHost& host, bool peer_mode, bool uniform_cache_open,
                                std::string& err);

/// Scheduling/cache precondition for one EXL3 layer (prefill.cpp):
///   * mixed/non-uniform v8 with an active engine staging/cache path is REFUSED fail-closed (the existing engine
///     staging ring/stager/cache copy uniform lay.blob_bytes; per-expert slot staging is not wired yet);
///   * a uniform v8 layer additionally requires engine_layer_blob_bytes == the v8 per-expert blob_bytes (never
///     silently mis-copy a shorter/longer blob); uniform cache open stays refused for mixed v8 by the policy above.
bool validate_exl3_prefill_scheduling(const Exl3PrefillLayerBinding& binding, bool engine_staging_or_cache_active,
                                      uint64_t engine_layer_blob_bytes, bool uniform_cache_open, std::string& err);

/// Dispatches one expert through the merged run_exl3_prompt_expert() contract at the named seam.  Validates the
/// authoritative per-expert v8 record/layout (memoized once per immutable binding), geometry, scheduled-blob size
/// and scratch fit before calling hooks.  PerExpertCompute accepts any non-negative routed count (zero does no work).
bool dispatch_exl3_prefill_seam(Exl3PrefillSeam seam, const Exl3PrefillHost& host, const Exl3EngineOps& ops,
                                const Exl3SeamRun& run, PromptRunStats* stats, std::string& err);

}  // namespace strata::prefill::exl3
