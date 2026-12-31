// include/strata/prefill/exl3_qfn_model_attach.hpp - canonical QFN/qwen4exp pack loader-host/model attach seam
// (card a2b5a8, exl3-qfn-expert-mixed-attach).  Host-only: no CUDA/HIP runtime dependency.
//
// Loads an existing synthetic/canonical `uh-exl3-pack` v1 QFN (`model_type == "qwen4exp"`) pack (NO downloads/
// real weights), validates and parses its embedded model config (flat or nested `text_config`), derives the
// engine dense-projection geometry from the config, builds the merged dense loader host
// (exl3_dense_loader_host) for every configured layer, deterministically stages a bounded subset of dense matrix
// blobs as scheduled blobs, and wires the canonical `expert_layouts` v8 routable-expert family (every configured
// layer, mixed-rate supported) through build_exl3_prefill_bindings + host CPU reference hooks.
//
// Default-off / non-EXL3: nothing here touches the engine unless an attach is explicitly attached; dense and
// expert hosts are zero-initialised when absent.  Packs that are not canonical QFN/qwen4exp or whose config/
// tokenizer/geometry/layouts are malformed, partial, mixed or over the scheduled-blob bounds fail closed.
//
// Mixed-family peer/profile guard: QFN packs routinely place dense shared-expert projections and routed-expert
// v8 layers on the same layer, and expert bitrates may vary per expert (mixed-rate v8).  `validate_qfn_model_attach_profile()`
// refuses peer mode / uniform ExpertCache::open on mixed/non-uniform layers through the merged
// peer_refusal_reason()/v8_uniform_cache_open_verdict()/validate_exl3_prefill_host() policy; sized per-expert
// slots remain allowed.
//
// Planted negative controls (compile the host test with -D... -> binary MUST exit rc=1):
//   -DSTRATA_NEGCTL_EXL3_QFN_ATTACH_ALLOW_NON_QFN             (accepts non-qwen4exp model_type/config)
//   -DSTRATA_NEGCTL_EXL3_QFN_ATTACH_SKIP_LAYER_TYPES          (accepts missing/mismatched layer_types)
//   -DSTRATA_NEGCTL_EXL3_QFN_ATTACH_SKIP_SCHEDULED            (skips bounded scheduled-blob staging)
//   -DSTRATA_NEGCTL_EXL3_QFN_ATTACH_SKIP_EXPERT_HOST          (leaves expert host unwired on an expert pack)
//   -DSTRATA_NEGCTL_EXL3_QFN_ATTACH_ALLOW_MIXED_PEER          (allows peer/uniform cache on mixed non-uniform v8)
//   -DSTRATA_NEGCTL_EXL3_QFN_ATTACH_SKIP_EXPERT_LAYOUT_REQUIRE (accepts missing/partial expert layouts)
//   -DSTRATA_NEGCTL_EXL3_QFN_ATTACH_IGNORE_SCHEDULED_CAP      (ignores max scheduled matrices/bytes cap)
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "strata/exl3_loader.hpp"
#include "strata/prefill/exl3_dense_loader_host.hpp"
#include "strata/prefill/exl3_dense_wiring.hpp"
#include "strata/prefill/exl3_integration.hpp"
#include "strata/prefill/exl3_prefill_wiring.hpp"

namespace strata::prefill::exl3 {

/// Parsed QFN/qwen4exp model config surface (embedded canonical pack config.json / model_config; flat or nested
/// under `text_config`).
struct QfnModelConfig {
    std::string model_type;
    bool nested_text_config = false;
    int64_t hidden_size = 0;
    int64_t intermediate_size = 0;   ///< moe_intermediate_size / expert_intermediate_size / intermediate_size
    int64_t num_hidden_layers = 0;
    int64_t num_attention_heads = 0;
    int64_t num_key_value_heads = 0;
    int64_t head_dim = 0;
    int64_t vocab_size = 0;
    int64_t num_experts = 0;
    double norm_eps = 0.0;
    bool tie_word_embeddings = false;
    std::vector<std::string> layer_types;
    DenseProjectionGeometry dense_geometry;
};

/// Strict config parse (top-level JSON object; optional nested `text_config`; rejects malformed JSON, duplicate
/// keys, bad types, missing required keys, non-qwen4exp model_type, layer_types length/value mismatch, non-128
/// dense projection axes, missing/partial expert geometry).
bool parse_qfn_model_config(const std::string& config_json, QfnModelConfig& out, std::string& err);

struct QfnAttachOptions {
    bool stage_scheduled_blobs = true;
    uint32_t max_scheduled_matrices = 4;
    uint64_t max_scheduled_bytes = 16ull << 20;   ///< bounded host staging cap; no copy above this
    bool require_canonical_expert_layouts = true; ///< QFN packs carry expert_layouts for every layer
};

/// Loaded canonical QFN model attach state.  Must stay alive (and not be moved/copied) for the lifetime of any
/// host hooks or Prefill attachment that references it.
struct QfnModelAttach {
    strata::exl3load::Exl3Pack pack;
    QfnModelConfig config;
    std::vector<std::pair<int64_t, DenseProjectionGeometry>> layer_geometry;
    Exl3DenseLoaderHost dense_loader;
    std::vector<Exl3PrefillLayerBinding> expert_bindings;
    HostPackPromptCtx expert_cpu_ctx;
    bool has_dense = false;
    bool has_expert = false;
    uint32_t scheduled_matrices = 0;
    uint64_t scheduled_bytes = 0;
    uint64_t dense_binding_layers = 0;
    uint64_t dense_role_count = 0;
    uint64_t expert_layer_count = 0;
    uint64_t mixed_family_layers = 0;     ///< layers carrying both dense EXL3 projections and routed experts
    uint64_t non_uniform_expert_layers = 0;
    bool expert_uniform_layout = true;
    std::string expert_profile_limitation;

    QfnModelAttach() = default;
    QfnModelAttach(const QfnModelAttach&) = delete;
    QfnModelAttach& operator=(const QfnModelAttach&) = delete;
};

/// Mixed-family peer/profile request surface for one QFN attach.
struct QfnAttachProfile {
    bool peer_mode = false;
    bool uniform_cache_open = false;
    bool engine_staging_or_cache_active = false;
    uint64_t engine_layer_blob_bytes = 0;
};

/// Loads the canonical QFN pack, parses its config, builds the dense loader host for all configured layers,
/// stages up to options.max_scheduled_matrices / options.max_scheduled_bytes scheduled dense blobs
/// deterministically (layer ascending, role ascending), and builds validated expert bindings for every
/// configured layer when the pack carries canonical `expert_layouts` (required fail-closed for QFN packs).
bool load_qfn_model_attach(const std::string& pack_path, QfnModelAttach& out, std::string& err,
                           const QfnAttachOptions& options = QfnAttachOptions{});

/// Stages up to max_matrices/max_bytes dense matrix blobs (from the pack file) as host scheduled blobs.  Each
/// staged blob is exact layout blob_bytes; on cap stop the subset is deterministic (never skips a large role for
/// a later smaller one).  Returns false fail-closed on a missing binding/role or short/corrupt pack read.
bool exl3_qfn_stage_dense_subset(QfnModelAttach* attach, uint32_t max_matrices, uint64_t max_bytes,
                                 std::string& err);

/// Engine-ready host structs wired from one attach.  Pointers reference `attach` and remain valid only while it
/// stays alive at the same address.  Missing dense/expert parts remain zero-initialised (default-off).
struct QfnWiredHosts {
    Exl3DensePrefillHost dense;
    Exl3PrefillHost expert;
    bool has_dense = false;
    bool has_expert = false;
};

/// Builds both host structs (dense loader host hooks; expert host hooks when expert bindings exist).  A null attach
/// or a dense-only QFN pack leaves expert.host zero/default-off.  Fails closed on malformed attach state.
bool wire_qfn_model_attach(QfnModelAttach* attach, QfnWiredHosts& out, std::string& err);

/// Validates one profile request against the attach: refuses peer mode / uniform cache open on mixed or
/// non-uniform expert layers (through the merged v8 peer/cache policy) and refuses engine staging/cache on
/// mixed/non-uniform layers unless per-expert sized slots are used; fails closed on a missing expert host.
bool validate_qfn_model_attach_profile(const QfnModelAttach& attach, const QfnAttachProfile& profile,
                                       std::string& err);

/// Convenience accessors for the individual hosts (same lifetime contract as wire_qfn_model_attach).
Exl3DensePrefillHost make_qfn_dense_host(QfnModelAttach* attach);
bool make_qfn_expert_host(QfnModelAttach* attach, Exl3PrefillHost& out, std::string& err);

}  // namespace strata::prefill::exl3
