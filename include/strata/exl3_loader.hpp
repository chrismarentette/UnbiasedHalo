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
// Two explicit pack schemas are accepted at this boundary:
//   1. Canonical single-file UH EXL3 pack v1 (preferred; docs/EXL3_PACK_FORMAT.md on feat/dd955f-exl3-packfmt):
//      magic "UHX3PACK", 80 B header, JSON manifest, binary per-expert v8 layout tables, EXL3 matrices with
//      integer or half-step bitrates (k2=3/5/7, mul1 only), token-embedding and n-gram ring tables, raw dense
//      tensors and aux sidecar files (config.json / tokenizer.json / ...).  Weight payloads are never read.
//   2. Legacy loader-v1 directory adapter ("exl3-pack" v1 + EXL3PK01 32 B container; explicit schema tag):
//      <pack_dir>/manifest.json, <data_file> (32 B header + payload), config_path, tokenizer_path.
// The canonical single-file header is:
//   bytes 0..7   magic "UHX3PACK"
//   u32 LE       version (1)
//   u32 LE       header_bytes (80)
//   u32 LE       flags (0)
//   u32 LE       reserved0 (0)
//   u64 LE       manifest_offset, manifest_bytes
//   u64 LE       tables_offset, tables_bytes
//   u64 LE       data_offset (multiple of alignment)
//   u64 LE       file_bytes (exact file size)
//   u32 LE       alignment (power of two, 16..1 MiB)
//   u32 LE       reserved1 (0)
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
inline constexpr char kExl3CanonicalMagic[8] = {'U', 'H', 'X', '3', 'P', 'A', 'C', 'K'};
inline constexpr uint32_t kExl3CanonicalFileVersion = 1;
inline constexpr uint32_t kExl3CanonicalHeaderBytes = 80;
inline constexpr uint32_t kExl3CanonicalFlagsAllowed = 0;
inline constexpr uint32_t kExl3CanonicalAlignmentMin = 16;
inline constexpr uint32_t kExl3CanonicalAlignmentMax = 1u << 20;
inline constexpr uint32_t kExl3CanonicalDefaultAlignment = 64;
inline constexpr int kExl3Tile = 16;
inline constexpr int kExl3Hadamard = 128;
inline constexpr int kExl3EmbedGroupDim = 256;
inline constexpr uint16_t kExl3TypeBase = 0xE300;
inline constexpr uint16_t kExl3TypeMask = 0xe3ff;
inline constexpr uint16_t kExl3TypeDenseBF16 = 0x0001;
inline constexpr uint16_t kExl3TypeDenseF16 = 0x0002;
inline constexpr uint16_t kExl3TypeDenseF32 = 0x0003;
inline constexpr uint32_t kExl3ExpertRecordBytes = 32;

/// Valid canonical k2 = 2*K: even 2..16 (K=1..8) plus odd half-steps 3/5/7 (K=1.5/2.5/3.5).
inline bool exl3_valid_k2(int k2) {
    if (k2 == 3 || k2 == 5 || k2 == 7) return true;
    return k2 >= 2 && k2 <= 16 && (k2 % 2 == 0);
}
inline double exl3_K_of_k2(int k2) { return k2 / 2.0; }
inline bool exl3_half_step_k2(int k2) { return k2 == 3 || k2 == 5 || k2 == 7; }
inline uint16_t exl3_type_id(int cb, int k2) {
    if (cb < 0 || cb > 2 || !exl3_valid_k2(k2)) return 0;
    if (exl3_half_step_k2(k2) && cb != 2) return 0;  // half-steps require mul1 (cb=2)
    return static_cast<uint16_t>(kExl3TypeBase | (static_cast<uint16_t>(cb) << 5) | static_cast<uint16_t>(k2));
}
inline bool exl3_parse_type_id(uint16_t type_id, int& cb, int& k2) {
    if ((type_id & 0xff00u) != kExl3TypeBase) return false;
    const int c = (type_id >> 5) & 3;
    const int k = type_id & 31;
    if (c > 2 || !exl3_valid_k2(k)) return false;
    if (exl3_half_step_k2(k) && c != 2) return false;  // half-steps require mul1 (cb=2)
    if ((type_id & ~static_cast<uint16_t>(kExl3TypeBase | (3 << 5) | 31)) != 0) return false;
    cb = c;
    k2 = k;
    return true;
}
/// Canonical matrix blob bytes: suh fp16[k] + svh fp16[n] + 16x16 trellis tiles (16*k2 bytes per tile).
inline uint64_t exl3_canonical_matrix_bytes(uint64_t k, uint64_t n, uint64_t k2) {
    return 2u * k + 2u * n + (k / 16u) * (n / 16u) * 16u * k2;
}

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

/// Which pack schema was validated/loaded.  Canonical is the preferred native single-file schema; legacy is
/// the explicit directory adapter from 16cab6.
enum class Exl3PackSchema {
    LegacyDirectoryV1 = 1,
    CanonicalSingleFileV1 = 2,
};

// ---- canonical single-file schema descriptors (docs/EXL3_PACK_FORMAT.md) ----
struct Exl3MatrixDesc {
    std::string name;
    int k = 0, n = 0;
    int k2 = 0;             ///< 2*K (integer or half-step 3/5/7)
    int cb = 0;             ///< 0 3inst, 1 mcg, 2 mul1
    uint16_t type_id = 0;   ///< 0xE300 | (cb << 5) | k2
    uint64_t blob_offset = 0, blob_bytes = 0;
    int16_t placement = 0;  ///< 0 unplaced, 1 vram, 2 ram, 3 nvme, 4 cpu_lane
    uint64_t bias_offset = 0, bias_bytes = 0;  ///< optional fp16 bias[n]
};

struct Exl3DenseDesc {
    std::string name, dtype;  ///< raw safetensors dtype string (F16/BF16/F32/raw)
    uint64_t rows = 0, cols = 0;
    std::vector<uint64_t> shape;
    uint64_t blob_offset = 0, blob_bytes = 0;
    int16_t placement = 0;
};

enum class Exl3EmbeddingKind { TokenEmbedding = 1, NgramTable = 2 };

struct Exl3EmbeddingDesc {
    std::string name;
    Exl3EmbeddingKind kind = Exl3EmbeddingKind::TokenEmbedding;
    int rows = 0, dim = 0, K = 0, k2 = 0, row_words = 0;
    uint64_t row_offset = 0, row_bytes = 0;  ///< array spans rows * row_bytes; row-addressable if swappable
    bool swappable = true;
    int16_t placement = 0;
    // token embedding
    int groups = 0;
    uint64_t signs_offset = 0, signs_bytes = 0;
    // ngram table
    int num_heads = 0;
    uint64_t head_bias_offset = 0, head_bias_bytes = 0;
    uint64_t head_offsets_offset = 0, head_offsets_bytes = 0;
    uint64_t head_vocab_sizes_offset = 0, head_vocab_sizes_bytes = 0;
    uint64_t layer_multipliers_offset = 0, layer_multipliers_bytes = 0;
    std::string hash_json;  ///< raw optional hash object (codebook must be "mul1" when present)
};

struct Exl3ExpertRecord {
    uint64_t offset = 0;
    uint32_t blob_bytes = 0;
    uint32_t gate_up_bytes = 0;
    uint16_t gu_type = 0;
    uint16_t d_type = 0;
    int16_t placement = 0;
    uint16_t flags = 0;
    uint64_t reserved = 0;
};

struct Exl3ExpertRole {
    std::string role;  ///< gate / up / down
    int k = 0, n = 0;
    bool uses_gu = true;
};

struct Exl3ExpertLayoutDesc {
    int layer = -1;
    std::string name;
    int n_experts = 0;
    int n_embd = 0, n_ff = 0;
    uint64_t table_offset = 0, table_bytes = 0;
    uint32_t record_bytes = kExl3ExpertRecordBytes;
    int16_t placement_default = 0;
    std::vector<Exl3ExpertRole> roles;
    std::vector<Exl3ExpertRecord> records;
};

struct Exl3AuxFileDesc {
    std::string name;  ///< validated safe relative segment path
    uint64_t offset = 0, bytes = 0;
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
    Exl3PackSchema schema = Exl3PackSchema::LegacyDirectoryV1;
    Exl3PackManifest manifest;
    std::string root_dir;       ///< absolute pack directory (canonical: parent directory of the pack file)
    std::string manifest_path;  ///< legacy: manifest.json; canonical: the single pack file path
    std::string pack_path;      ///< canonical single-file pack path (empty for legacy directory)
    std::string config_path;    ///< legacy: absolute validated path (canonical: empty when embedded)
    std::string tokenizer_path; ///< legacy: absolute file or directory (canonical: empty when embedded)
    size_t exl3_tensors = 0;    ///< legacy: EXL3 tensors; canonical: matrices.size()
    size_t dense_tensors = 0;   ///< legacy: dense tensors; canonical: dense.size()
    uint64_t exl3_bytes = 0;    ///< legacy trellis+suh+svh bytes; canonical matrix blob bytes
    uint64_t dense_bytes = 0;

    // Canonical single-file schema surface (empty for legacy directory packs).
    std::string raw_manifest_json;
    std::string model_config_json;  ///< canonical manifest "model_config" object (compact JSON; empty if absent)
    std::vector<Exl3MatrixDesc> matrices;
    std::vector<Exl3DenseDesc> dense;
    std::vector<Exl3EmbeddingDesc> embeddings;
    std::vector<Exl3ExpertLayoutDesc> expert_layouts;
    std::vector<Exl3AuxFileDesc> aux_files;
    /// Embedded config/tokenizer sidecar contents used by the config/family surface.
    std::string config_json;
    std::string tokenizer_json;
    bool config_embedded = false;
    bool tokenizer_embedded = false;
    std::string config_source;     ///< "model_config", "aux:config.json", "override:<path>" or legacy path
    std::string tokenizer_source;  ///< "aux:tokenizer.json", "override:<path>" or legacy path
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
    std::string pack_manifest;    ///< Exl3Pack only (legacy manifest.json or canonical pack file)
    Exl3PackSchema pack_schema = Exl3PackSchema::LegacyDirectoryV1;  ///< Exl3Pack only
    std::string pack_path;        ///< canonical single-file pack path (empty for legacy)
    std::string family;           ///< Exl3Pack only (derived/declared family; empty if canonical pack omits one)
    std::string config_path;      ///< Exl3Pack only (resolved path; empty when embedded in canonical pack)
    std::string tokenizer_path;   ///< Exl3Pack only (resolved path; empty when embedded)
    std::string config_json;      ///< resolved config JSON content (canonical embedded or override)
    std::string tokenizer_json;   ///< resolved tokenizer JSON content (canonical embedded or override)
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
