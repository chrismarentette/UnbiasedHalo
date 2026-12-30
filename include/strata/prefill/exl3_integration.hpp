// include/strata/prefill/exl3_integration.hpp - minimal integration seam between the merged EXL3 loader,
// prompt orchestration, and kernel hooks (card 6f3272, W3 integration gate).
//
// Scope (deliberately synthetic/small-tensor, NOT a full LFM3 model path):
//   * build_v8_tables_from_pack: expose canonical Exl3Pack expert_layouts records as the v8
//     (gu_type, d_type, offset, blob_bytes) tables the placement/peer policy consumes (per-expert offsets
//     authoritative; never base + expert*stride).
//   * resolve_expert_layout_from_pack: map one v8 record + n_embd/n_ff to the prompt path's
//     ExpertDequantLayout + PackedExpertHook.  Integer K=1..8 only and common codebook across gate/up/down;
//     half-step k2, non-128 axes, unsupported codebooks, or mismatched layouts fail closed with a diagnostic.
//   * load_pack_range / resolve_dense_from_pack: bounded reads of canonical pack payload bytes using the
//     loader-validated descriptors (used by the integration fixture and resolver; never reads a full model).
//   * HostPackPromptCtx + make_host_prompt_hooks: CPU reference hooks (resolve -> decode once to FP16 into the
//     existing gu16/down16 layout -> GEMM -> swiglu -> GEMM) so the host test and device gate share one reference.
//   * Exl3DevicePromptCtx + make_exl3_device_prompt_hooks: the bounded gfx1151 device gate hooks (implemented in
//     src/kernels/exl3_dequant_f16.cu; resolve is a pure host lookup over pre-staged blob pointers, dequant uses
//     Wave32 reconstruct_inner + left/right Hadamard finish kernels, GEMM/swiglu are minimal FP16 kernels).
//
// The real engine prefill dispatch (src/prefill/prefill.cpp per-expert branch) is intentionally NOT patched by
// this synthetic gate; docs/EXL3_W3_INTEGRATION.md records the exact supported scope/limitations and the call-site
// contract the engine wiring must honour.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "strata/exl3_loader.hpp"
#include "strata/kernels/exl3_wave32.hpp"
#include "strata/prefill/exl3_layout.hpp"
#include "strata/prefill/exl3_prompt.hpp"

namespace strata::prefill::exl3 {

/// Builds v8 layer tables + validated summaries from a canonical EXL3 pack loaded by load_exl3_pack().
/// Legacy directory packs (no canonical expert_layouts) are refused fail-closed.
bool build_v8_tables_from_pack(const strata::exl3load::Exl3Pack& pack, std::vector<V8LayerTable>& layers,
                               std::vector<V8LayerSummary>& summaries, std::string& err);

/// Resolves one routed expert's prompt dequant layout + pack-v1 zero-copy hook from the canonical loader table.
/// Fails closed for legacy packs, unknown layer/expert, half-step k2, non-128 axes, unsupported codebook, or a
/// gate/up/down codebook mismatch (the prompt path's validate_expert_dequant_layout requires a common codebook).
bool resolve_expert_layout_from_pack(const strata::exl3load::Exl3Pack& pack, int64_t layer, int64_t expert,
                                     ExpertDequantLayout& layout,
                                     strata::kernels::exl3_w32::PackedExpertHook* hook, std::string& err);

/// Bounded raw read of [offset, offset+bytes) from the canonical pack file (fails closed on bounds/read).
bool load_pack_range(const strata::exl3load::Exl3Pack& pack, uint64_t offset, uint64_t bytes,
                     std::vector<uint8_t>& out, std::string& err);

/// Resolves a dense tensor descriptor through the loader and reads its bytes (fail-closed on missing/overflow).
bool resolve_dense_from_pack(const strata::exl3load::Exl3Pack& pack, const std::string& name,
                             std::vector<uint8_t>& out, const strata::exl3load::Exl3DenseDesc** desc,
                             std::string& err);

/// CPU reference hooks for the synthetic integration gate.
struct HostPackPromptCtx {
    const strata::exl3load::Exl3Pack* pack = nullptr;
    struct CachedBlob {
        int64_t layer = -1;
        int64_t expert = -1;
        std::vector<uint8_t> bytes;
    };
    std::vector<CachedBlob> cache;
    int64_t resolve_calls = 0;
    int64_t dequant_calls = 0;
    int64_t gemm_calls = 0;
    int64_t swiglu_calls = 0;
    bool fail_resolve = false;
    bool fail_dequant = false;
};

Exl3PromptHooks make_host_prompt_hooks(HostPackPromptCtx* ctx);

/// Device-gate hook context: blob pointers are pre-staged/resolved in the host prepare zone.
struct Exl3DeviceExpertEntry {
    int64_t layer = -1;
    int64_t expert = -1;
    const uint8_t* blob = nullptr;
    uint64_t bytes = 0;
};

struct Exl3DevicePromptCtx {
    const Exl3DeviceExpertEntry* experts = nullptr;
    size_t n_experts = 0;
    uint16_t* inner_f16 = nullptr;    ///< scratch [max k*n] FP16 inner values (reconstruct_inner output)
    size_t inner_elems = 0;
    float* f32_scratch = nullptr;     ///< scratch [max k*n] F32 between left/right Hadamard finish passes
    size_t f32_elems = 0;
    void* stream = nullptr;           ///< cudaStream_t (nullptr = default stream)
    int64_t resolve_calls = 0;
    int64_t dequant_calls = 0;
    int64_t gemm_calls = 0;
    int64_t swiglu_calls = 0;
};

/// Pure host lookup over pre-staged entries (call in the host prepare zone, not inside a capture).
bool exl3_device_resolve_expert(void* ctx, int64_t layer, int64_t expert, const uint8_t** blob,
                                uint64_t* bytes);

/// Device-gate hooks (resolve + device dequant/GEMM/swiglu); implementation requires the HIP/CUDA toolchain.
Exl3PromptHooks make_exl3_device_prompt_hooks(Exl3DevicePromptCtx* ctx);

}  // namespace strata::prefill::exl3
