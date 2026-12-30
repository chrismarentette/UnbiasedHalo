// include/strata/exl3_loader.hpp - host-side EXL3 pack selection, manifest validation and model-family hooks.
//
// This is the loader/config boundary for EXL3 packs (docs/EXL3_LOADER_CONFIG.md).  It does NOT decode weights or
// touch a GPU: it turns the CLI/env/config selection into exactly one validated source (GGUF, native .strata pack,
// or an EXL3 pack directory), validates an EXL3 pack's manifest, binary container headers, tensor descriptors,
// 16x16/128-wide tile geometry and byte extents fail-closed, and dispatches the family-specific model checks
// through a small hook table.
//
// I/O is deliberately limited to the pack's manifest and small metadata/config/tokenizer files; large weight
// payloads are only stat()ed / header-checked and never read into memory.
//
// Pack contract (v1, owned by this workstream; workstreams b/c/e/d build against it - see the doc for the full
// JSON schema and the interface notes):
//   <pack_dir>/manifest.json       format "exl3-pack", version 1, family, asset paths, tensor descriptors
//   <pack_dir>/<data_file>         binary container: 32 B header + payload, offsets in the manifest are absolute
//   <pack_dir>/<config_path>       HF-style config.json (derived from the on-hand GGUF metadata)
//   <pack_dir>/<tokenizer_path>    tokenizer.json (or a directory containing it)
// The binary header is:
//   bytes 0..7   magic "EXL3PK01"
//   u32 LE       version (1)
//   u32 LE       header_bytes (>= 32)
//   u32 LE       flags (must be 0 in v1; any unknown flag is refused)
//   u32 LE       reserved (must be 0)
//   u64 LE       payload_bytes (file_size - header_bytes, exact)
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace strata::exl3load {

inline constexpr char kExl3PackMagic[8] = {'E', 'X', 'L', '3', 'P', 'K', '0', '1'};
inline constexpr uint32_t kExl3PackFileVersion = 1;
inline constexpr uint32_t kExl3PackHeaderBytes = 32;
inline constexpr uint32_t kExl3PackFlagsAllowed = 0;
inline constexpr uint32_t kExl3PackManifestVersion = 1;
inline constexpr int kExl3Tile = 16;
inline constexpr int kExl3Hadamard = 128;

/// Trellis bytes of a k x n EXL3 matrix at K bits (k and n multiples of 16; callers require 128).
inline uint64_t exl3_trellis_bytes(uint64_t k, uint64_t n, uint64_t K) {
    return (k / 16u) * (n / 16u) * 32u * K;
}

/// Half-precision scale-vector bytes.
inline uint64_t exl3_suh_bytes(uint64_t k) { return 2u * k; }
inline uint64_t exl3_svh_bytes(uint64_t n) { return 2u * n; }

enum class ModelSourceFormat {
    Unknown = 0,
    Gguf,          ///< GGUF file (or split shard), read by the existing GGUF path
    NativeStrata,  ///< native .strata container (strata_reader)
    Exl3Pack,      ///< EXL3 pack directory / manifest handled here
};

const char* model_source_format_name(ModelSourceFormat f);
bool model_source_format_from_name(const std::string& name, ModelSourceFormat& out);

enum class Exl3TensorKind {
    Exl3 = 0,  ///< 16x16-tile EXL3 matrix (trellis + suh + svh)
    Dense,     ///< dense BF16/F16/F32 tensor (pass-through)
};

struct Exl3Plane {
    std::string file;       ///< relative path under the pack dir (resolved by the loader)
    uint64_t offset = 0;    ///< absolute byte offset in that container file
    uint64_t bytes = 0;     ///< exact plane byte length
};

struct Exl3Tensor {
    std::string name;
    Exl3TensorKind kind = Exl3TensorKind::Exl3;
    int k = 0, n = 0;       ///< EXL3: inputs (k) and outputs (n), both multiples of 128
    int K = 0;              ///< EXL3: bits per weight, 1..8
    int cb = 0;             ///< EXL3: codebook (0 3inst, 1 mcg, 2 mul1)
    std::string dtype;      ///< Dense: "bf16", "f16" or "f32"
    std::vector<uint64_t> shape;  ///< Dense: row-major shape (any positive rank)
    Exl3Plane trellis, suh, svh;  ///< Exl3
    Exl3Plane dense;              ///< Dense
};

struct Exl3PackManifest {
    std::string format;       ///< "exl3-pack"
    int version = 0;          ///< 1
    std::string family;       ///< architecture string: "lfm3" first; "qwen4exp" recognised, not implemented yet
    std::string model_name;
    std::string data_file;    ///< default container file for tensors that omit "file"
    std::string config_path;  ///< relative to the pack dir
    std::string tokenizer_path;  ///< relative to the pack dir; file or directory containing tokenizer.json
    std::vector<Exl3Tensor> tensors;
};

struct Exl3Pack {
    Exl3PackManifest manifest;
    std::string root_dir;       ///< absolute pack directory
    std::string manifest_path;  ///< absolute manifest.json path
    std::string config_path;    ///< absolute, validated
    std::string tokenizer_path; ///< absolute file or directory, validated
    size_t exl3_tensors = 0;
    size_t dense_tensors = 0;
    uint64_t exl3_bytes = 0;    ///< trellis+suh+svh bytes over all EXL3 tensors
    uint64_t dense_bytes = 0;
};

/// Model-family hook.  The table is intentionally conservative: a family is either implemented (has a validator)
/// or explicitly refused by name; an unknown family gets a distinct "unsupported family" error.
struct Exl3FamilyHooks {
    const char* arch;
    const char* title;
    bool implemented;
    /// Validates the family-specific manifest/config expectations.  May be nullptr when !implemented.
    bool (*validate)(const Exl3Pack& pack, std::string& err);
};

/// Returns the hook for `arch`, or nullptr when the family is unknown.  Check `implemented` before loading.
const Exl3FamilyHooks* exl3_family_hooks(const std::string& arch);

/// The explicit refusal for a family (empty when implemented).  Never returns silently for unknown families.
std::string exl3_family_refusal(const std::string& arch);

/// Loads and fail-closed validates an EXL3 pack directory (or a path to its manifest.json).  Validates the
/// manifest, every referenced container header, every tensor's kind/type/tile geometry/byte extent/alignment/
/// overlap, the config.json (through the family hook) and the tokenizer path.  Never reads weight payloads.
bool load_exl3_pack(const std::string& path, Exl3Pack& out, std::string& err);

/// Resolves the pack's config/tokenizer assets with CLI/env overrides taking precedence over the manifest.
/// `config_override`/`tokenizer_override` may be empty.  Overrides are validated (existence, JSON where required)
/// but are not forced to stay under the pack dir (an operator can point at an external GGUF-derived directory).
bool resolve_exl3_assets(const Exl3Pack& pack, const std::string& config_override,
                         const std::string& tokenizer_override, std::string& config_out,
                         std::string& tokenizer_out, std::string& err);

// ---- CLI / environment selection -----------------------------------------------------------------------------
//
// Flags (all exl3-prefixed so they do not collide with the engines' existing --model/--config):
//   --exl3-pack DIR|manifest.json    select an EXL3 pack
//   --exl3-format exl3|gguf|strata   force/validate the source format
//   --exl3-config FILE               config.json override
//   --exl3-tokenizer FILE|DIR        tokenizer path override
//   --model PATH                     recorded for selection/auto-detection (never required by this module)
struct Exl3CliOptions {
    std::string pack;
    std::string format;
    std::string config;
    std::string tokenizer;
    std::string model;
    bool saw_format = false;
    bool saw_pack = false;
};

struct Exl3SelectRequest {
    Exl3CliOptions cli;
    /// Environment lookup; nullptr means the process environment (only the documented STRATA_EXL3_* keys are read).
    const char* (*env_lookup)(const char* name) = nullptr;
};

struct Exl3Selection {
    ModelSourceFormat format = ModelSourceFormat::Unknown;
    std::string model_path;       ///< GGUF/native path, or the pack dir/manifest for Exl3Pack
    std::string pack_manifest;    ///< Exl3Pack only
    std::string family;           ///< Exl3Pack only (recognised/implemented family)
    std::string config_path;      ///< Exl3Pack only (resolved)
    std::string tokenizer_path;   ///< Exl3Pack only (resolved)
    bool exl3_validated = false;
};

/// Scans argv for the exl3-prefixed flags and --model, ignoring unknown arguments.  Fails on a missing value or an
/// invalid --exl3-format.  `args` excludes argv[0] (pass argc-1, argv+1).
bool parse_exl3_cli(int argc, const char* const* argv, Exl3CliOptions& out, std::string& err);

/// Selects one model source with precedence CLI > environment > auto-detection.  CLI and env for EXL3 are the
/// flags/environment above.  Environment keys: STRATA_EXL3_PACK, STRATA_EXL3_FORMAT, STRATA_EXL3_CONFIG,
/// STRATA_EXL3_TOKENIZER.  For an EXL3 source this also loads and validates the pack and resolves config/tokenizer.
bool select_model_source(const Exl3SelectRequest& req, Exl3Selection& out, std::string& err);

/// Default environment lookup (process environment, documented keys only).
const char* process_env_lookup(const char* name);

/// Exported for tests and engine help lines: the env keys read by this module.
const std::vector<const char*>& exl3_env_keys();

}  // namespace strata::exl3load
