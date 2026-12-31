// include/strata/prefill/exl3_lfm3_model_attach.hpp - canonical LFM3 pack loader-host/model attach seam
// (card 1c3dab, exl3-lfm3-model-attach).  Host-only: no CUDA/HIP runtime dependency.
//
// Loads an existing canonical `uh-exl3-pack` v1 LFM3 pack (no downloads/weights acquisition), validates and parses
// its embedded model config (`model_type == "lfm3"` + required geometry/layer_types/tokenizer via the loader),
// derives the engine dense-projection geometry from the config, builds the merged dense loader host
// (exl3_dense_loader_host) for every layer, optionally stages a bounded deterministic subset of dense matrix blobs
// as scheduled blobs, and wires the optional expert host (exl3_prefill_wiring + host CPU reference hooks) when the
// pack carries canonical expert layouts.  LFM3 W1 dense packs have no routed experts: expert host stays default-off.
//
// Default-off / non-EXL3: nothing here touches the engine unless an attach is explicitly attached; the dense and
// expert host structs are zero-initialised when absent.  Packs that are not canonical LFM3 or whose config/tokenizer/
// geometry/layouts are malformed fail closed.
//
// Planted negative controls (compile the host test with -D... -> binary MUST exit rc=1):
//   -DSTRATA_NEGCTL_EXL3_LFM3_ATTACH_ALLOW_NON_LFM3   (accepts non-lfm3 model_type/config)
//   -DSTRATA_NEGCTL_EXL3_LFM3_ATTACH_SKIP_LAYER_TYPES (accepts missing/mismatched layer_types)
//   -DSTRATA_NEGCTL_EXL3_LFM3_ATTACH_SKIP_SCHEDULED  (skips bounded scheduled-blob staging)
//   -DSTRATA_NEGCTL_EXL3_LFM3_ATTACH_SKIP_EXPERT_HOST (leaves expert host unwired on an expert pack)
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

/// Parsed LFM3 model config surface (embedded canonical pack config.json / model_config).
struct Lfm3ModelConfig {
    std::string model_type;
    int64_t hidden_size = 0;
    int64_t intermediate_size = 0;
    int64_t num_hidden_layers = 0;
    int64_t num_attention_heads = 0;
    int64_t num_key_value_heads = 0;
    int64_t head_dim = 0;
    int64_t vocab_size = 0;
    double norm_eps = 0.0;
    bool tie_word_embeddings = false;
    std::vector<std::string> layer_types;
    DenseProjectionGeometry dense_geometry;
};

/// Strict config parse (top-level JSON object keys only; rejects malformed JSON, duplicate keys, bad types, missing
/// required keys, non-lfm3 model_type, layer_types length/value mismatch, non-128 dense projection axes).
bool parse_lfm3_model_config(const std::string& config_json, Lfm3ModelConfig& out, std::string& err);

struct Lfm3AttachOptions {
    bool stage_scheduled_blobs = true;
    uint32_t max_scheduled_matrices = 4;
    uint64_t max_scheduled_bytes = 16ull << 20;   ///< bounded host staging cap; no copy above this
};

/// Loaded canonical LFM3 model attach state.  Must stay alive (and not be moved/copied) for the lifetime of any
/// host hooks or Prefill attachment that references it.
struct Lfm3ModelAttach {
    strata::exl3load::Exl3Pack pack;
    Lfm3ModelConfig config;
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

    Lfm3ModelAttach() = default;
    Lfm3ModelAttach(const Lfm3ModelAttach&) = delete;
    Lfm3ModelAttach& operator=(const Lfm3ModelAttach&) = delete;
};

/// Loads the canonical LFM3 pack, parses its config, builds the dense loader host for all configured layers and
/// stages up to options.max_scheduled_matrices / options.max_scheduled_bytes scheduled dense blobs deterministically
/// (layer ascending, role ascending).  Builds expert bindings/host state only when the pack has expert layouts.
bool load_lfm3_model_attach(const std::string& pack_path, Lfm3ModelAttach& out, std::string& err,
                            const Lfm3AttachOptions& options = Lfm3AttachOptions{});

/// Stages up to max_matrices/max_bytes dense matrix blobs (from the pack file) as host scheduled blobs.  Each
/// staged blob is exact layout blob_bytes; on cap stop the subset is deterministic.  Returns false fail-closed on a
/// missing binding/role or short/corrupt pack read.
bool exl3_lfm3_stage_dense_subset(Lfm3ModelAttach* attach, uint32_t max_matrices, uint64_t max_bytes,
                                  std::string& err);

/// Engine-ready host structs wired from one attach.  Pointers reference `attach` and remain valid only while it
/// stays alive at the same address.  Missing dense/expert parts remain zero-initialised (default-off).
struct Lfm3WiredHosts {
    Exl3DensePrefillHost dense;
    Exl3PrefillHost expert;
    bool has_dense = false;
    bool has_expert = false;
};

/// Builds both host structs (dense loader host hooks; expert host hooks when expert bindings exist).  A null attach
/// or a dense-only LFM3 pack leaves expert.host zero/default-off.  Fails closed on malformed attach state.
bool wire_lfm3_model_attach(Lfm3ModelAttach* attach, Lfm3WiredHosts& out, std::string& err);

/// Convenience accessors for the individual hosts (same lifetime contract as wire_lfm3_model_attach).
Exl3DensePrefillHost make_lfm3_dense_host(Lfm3ModelAttach* attach);
bool make_lfm3_expert_host(Lfm3ModelAttach* attach, Exl3PrefillHost& out, std::string& err);

}  // namespace strata::prefill::exl3
