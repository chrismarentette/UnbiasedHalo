// include/strata/exl3_pack.hpp - Unbiased Halo EXL3 pack format (reader, writer, EXL3 tile/ring codec).
//
// Format specification: docs/EXL3_PACK_FORMAT.md (container header, JSON manifest, binary v8-style
// per-expert layout table, EXL3 trellis tiles / suh / svh, token-embedding rings, n-gram rings).
//
// The EXL3 weight format is ExLlamaV3's (https://github.com/turboderp-org/exllamav3, MIT, pinned
// v1.7.6 commit ae654789ee8e6d836c6f9ff9f9fec0200454c850); this file is an independent reader/writer
// implementation of that format plus the UH pack container and per-expert layout table.  It does
// not include or vendor ExLlamaV3 code.  See docs/EXL3_PACK_FORMAT.md "Upstream attribution".
//
// Host only: no GPU, CUDA, HIP or Python dependency.  Thread safety: PackReader::read_at locks an
// internal mutex; all decode helpers are const and safe to call concurrently on distinct outputs.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace strata::exl3pack {

// ------------------------------------------------------------------------------------------------
// constants / format identifiers
constexpr uint8_t kMagic[8] = {'U', 'H', 'X', '3', 'P', 'A', 'C', 'K'};
constexpr uint32_t kFormatVersion = 1;
constexpr uint32_t kHeaderBytes = 80;
constexpr uint32_t kDefaultAlignment = 64;
constexpr int kHadamard = 128;
constexpr int kEmbedGroupDim = 256;
constexpr int kTileDim = 16;
constexpr int kTileSteps = 256;

// Matrix type tags.  EXL3 types encode codebook and bitrate in one uint16:
//   type_id = kTypeBase | (cb << 5) | k2,  k2 = 2 * K (2..16; even = K 1..8, odd 3/5/7 = half steps).
constexpr uint16_t kTypeBase = 0xE300;
constexpr uint16_t kTypeMask = 0xE3FF;
constexpr uint16_t kTypeDenseBF16 = 0x0001;
constexpr uint16_t kTypeDenseF16 = 0x0002;
constexpr uint16_t kTypeDenseF32 = 0x0003;

constexpr uint32_t kMul1Mult = 0x83DCD12Du;
constexpr uint32_t kMcGMult = 0xCBAC1FEDu;
constexpr uint32_t kThreeInstMul = 89226354u;
constexpr uint32_t kThreeInstAdd = 64248484u;
constexpr uint16_t kMul1KInvBits = 0x1eee;
constexpr uint16_t kMul1KBiasBits = 0xc931;

enum Codebook : int {
    kCb3Inst = 0,
    kCbMcG = 1,
    kCbMul1 = 2,
};

enum Placement : int16_t {
    kPlaceUnplaced = 0,
    kPlaceVram = 1,
    kPlaceRam = 2,
    kPlaceNvme = 3,
    kPlaceCpuLane = 4,
};

constexpr uint32_t kExpertRecordBytes = 32;

// ------------------------------------------------------------------------------------------------
// EXL3 geometry helpers
/// Valid k2 = 2*K: even 2..16 (K=1..8) plus 3, 5, 7 (K=1.5, 2.5, 3.5).  Odd k2 >= 9 is invalid.
bool valid_k2(int k2);
/// Pack v1 codebook/bitrate rule: cb 0..2, valid k2; odd half-step k2 requires mul1 (cb=2).
bool cb_k2_valid(int cb, int k2);
/// K as a double for a valid k2 (k2 / 2.0).
double K_of_k2(int k2);
/// type_id for an EXL3 codebook (0..2) and k2; 0 when invalid.
uint16_t exl3_type_id(int cb, int k2);
/// Parses a type_id; false for dense/non-EXL3 or malformed EXL3 tags.
bool parse_exl3_type_id(uint16_t type_id, int& cb, int& k2);
bool is_exl3_type(uint16_t type_id);

/// uint16 words per 256-weight tile = 16*K = 8*k2.
size_t trellis_words16(int k2);
/// bytes per tile = 16*k2.
size_t trellis_bytes_per_tile(int k2);
/// EXL3 matrix blob bytes: suh fp16[k] + svh fp16[n] + trellis tiles.
size_t matrix_blob_bytes(int k, int n, int k2);
struct MatrixOffsets {
    size_t suh = 0;
    size_t svh = 0;
    size_t trellis = 0;
    size_t total = 0;
};
MatrixOffsets matrix_offsets(int k, int n, int k2);

// ------------------------------------------------------------------------------------------------
// EXL3 16x16 tail-biting tile bitstream (msb-first in little-endian uint32 words).
/// Bits added by step p (0..255): K for integer rates, alternating KA / KA+1 for half steps
/// (mask 0xAAAA: even p gets floor(K), odd p gets ceil(K)).
int tile_step_new_bits(int k2, int p);
/// Row-major tile element index (r*16+c) of step p (the tensor-core fragment permutation).
int tile_step_position(int p);
/// Extracts all 256 16-bit states from one tile (words16: 8*k2 uint16).
void unpack_tile_states(int k2, const uint16_t* words16, uint16_t states[kTileSteps]);
/// Inverse: packs the low new-bits of each state into a tile (all words overwritten, zero padded).
void pack_tile_states(int k2, const uint16_t states[kTileSteps], uint16_t* words16);

// Codebook: cb 0 (3inst), cb 1 (mcg), cb 2 (mul1), exact fp16 results as in exllamav3.
uint16_t codebook_value_f16_bits(int cb, uint16_t state);
float codebook_value_f32(int cb, uint16_t state);

// Orthonormal Sylvester Hadamard transform (v *= 1/sqrt(n)); n a power of two.
void hadamard_inplace(float* v, int n);

// ------------------------------------------------------------------------------------------------
// EXL3 matrix blob codec (memory buffers)
/// Builds an EXL3 matrix blob from fp16 suh[k], fp16 svh[n] bits and trellis words16
/// (k/16 * n/16 * 8*k2 uint16).  Validates every geometry/count.
bool encode_matrix_blob(int k, int n, int k2, int cb, const uint16_t* suh_bits, const uint16_t* svh_bits,
                        const uint16_t* trellis_words, std::vector<uint8_t>& out, std::string& err);

/// Decoded rotated-basis inner matrix [k][n] as fp16 bits (row-major).  No Hadamard / suh / svh.
bool decode_matrix_inner_f16(int k, int n, int k2, int cb, const uint8_t* blob, size_t blob_bytes,
                             uint16_t* dst, std::string& err);
/// Same, as float (exact fp16 values widened).
bool decode_matrix_inner_f32(int k, int n, int k2, int cb, const uint8_t* blob, size_t blob_bytes,
                             float* dst, std::string& err);
/// Full original-basis weight W[k][n] as float:
///   W = diag(suh) * Hk * inner * Hn * diag(svh)
/// (128-point Hadamard over each input block and each output block).
bool decode_matrix_weight_f32(int k, int n, int k2, int cb, const uint8_t* blob, size_t blob_bytes,
                              float* dst, std::string& err);

// ------------------------------------------------------------------------------------------------
// Token-embedding / n-gram ring codec (ExLlamaV3 ngram_codec / ngram.cu convention)
/// Row words incl. word 0 scale: 1 + dim*K/16 (K integer 1..8; dim*K % 16 == 0).
int ring_words_per_row(int K, int dim);
/// Extracts states[dim] from a packed ring row (row_words[0] is the fp16 scale, not read here).
void unpack_ring_states(int K, int dim, const uint16_t* row_words, uint16_t* states);
/// Packs states + fp16 scale bits into row_words (1 + dim*K/16 uint16).
void pack_ring_states(int K, int dim, const uint16_t* states, uint16_t scale_f16_bits, uint16_t* row_words);
/// Word 0 of a ring row as fp16 bits.
uint16_t ring_row_scale_f16_bits(const uint16_t* row_words);

// ------------------------------------------------------------------------------------------------
// Pack descriptors
struct MatrixDesc {
    std::string name;
    int k = 0, n = 0;
    int k2 = 0;   // 2 * K
    int cb = 2;
    uint16_t type_id = 0;
    uint64_t blob_offset = 0;
    uint64_t blob_bytes = 0;
    int16_t placement = kPlaceUnplaced;
    uint64_t bias_offset = 0;   // optional fp16 bias[n], 0 when absent
    uint64_t bias_bytes = 0;
};

struct DenseDesc {
    std::string name;
    std::string dtype;          // F16 / BF16 / F32 / raw safetensors dtype
    uint64_t rows = 0, cols = 0;   // 0 when unknown/rank != 2
    std::vector<uint64_t> shape;   // optional full row-major shape (positive dims)
    uint64_t blob_offset = 0, blob_bytes = 0;
    int16_t placement = kPlaceUnplaced;
};

enum class EmbeddingKind { TokenEmbedding = 1, NgramTable = 2 };

struct EmbeddingDesc {
    std::string name;
    EmbeddingKind kind = EmbeddingKind::TokenEmbedding;
    int rows = 0;
    int dim = 0;
    int K = 0;
    int k2 = 0;
    int row_words = 0;
    uint64_t row_offset = 0;    // rows * row_words uint16 (little-endian)
    uint64_t row_bytes = 0;     // bytes per row (= row_words * 2); the array spans rows * row_bytes
    bool swappable = true;
    int16_t placement = kPlaceUnplaced;
    // token embedding
    int groups = 0;
    uint64_t signs_offset = 0, signs_bytes = 0;
    // ngram table
    int num_heads = 0;
    uint64_t head_bias_offset = 0, head_bias_bytes = 0;
    uint64_t head_offsets_offset = 0, head_offsets_bytes = 0;
    uint64_t head_vocab_sizes_offset = 0, head_vocab_sizes_bytes = 0;
    uint64_t layer_multipliers_offset = 0, layer_multipliers_bytes = 0;
    std::string hash_json;   // raw JSON object, optional hashing params
};

struct ExpertRecord {
    uint64_t offset = 0;          // absolute pack offset of the expert blob
    uint32_t blob_bytes = 0;      // total expert blob bytes
    uint32_t gate_up_bytes = 0;   // offset of the down matrix inside the expert blob
    uint16_t gu_type = 0;         // EXL3 type tag of gate and up
    uint16_t d_type = 0;          // EXL3 type tag of down
    int16_t placement = kPlaceUnplaced;
    uint16_t flags = 0;           // must be 0
    uint64_t reserved = 0;        // must be 0
};
static_assert(sizeof(ExpertRecord) == kExpertRecordBytes, "ExpertRecord must be 32 B");
// Serialises/deserialises one record in little-endian byte order (the on-disk table encoding).
void write_expert_record(const ExpertRecord& r, uint8_t* dst32);
bool read_expert_record(const uint8_t* src32, ExpertRecord& r);

struct ExpertRole {
    std::string role;   // "gate", "up", "down"
    int k = 0, n = 0;
    bool uses_gu = true;   // true: type from record.gu_type, false: record.d_type
};

struct ExpertLayout {
    int layer = -1;
    std::string name;
    int n_experts = 0;
    int n_embd = 0, n_ff = 0;
    uint64_t table_offset = 0, table_bytes = 0;
    uint32_t record_bytes = kExpertRecordBytes;
    int16_t placement_default = kPlaceUnplaced;
    std::vector<ExpertRole> roles;
    std::vector<ExpertRecord> records;
};

struct AuxFile {
    std::string name;
    uint64_t offset = 0, bytes = 0;
};

// ------------------------------------------------------------------------------------------------
// Reader
class PackReader {
public:
    PackReader();
    ~PackReader();
    PackReader(const PackReader&) = delete;
    PackReader& operator=(const PackReader&) = delete;

    /// Opens and fully validates the container, manifest, layout tables and byte ranges.
    bool open(const std::string& path, std::string& err);
    void close();
    bool is_open() const;

    uint32_t format_version() const;
    uint32_t alignment() const;
    uint64_t file_bytes() const;
    uint64_t data_offset() const;
    const std::string& raw_manifest_json() const;
    const std::string& model_config_json() const;

    const std::vector<MatrixDesc>& matrices() const;
    const std::vector<DenseDesc>& dense_tensors() const;
    const std::vector<EmbeddingDesc>& embeddings() const;
    const std::vector<ExpertLayout>& expert_layouts() const;
    const std::vector<AuxFile>& aux_files() const;

    const MatrixDesc* find_matrix(const std::string& name) const;
    const EmbeddingDesc* find_embedding(const std::string& name) const;
    const ExpertLayout* find_expert_layout(int layer) const;

    /// Raw pread with range check.
    bool read_at(uint64_t offset, void* dst, size_t bytes, std::string& err) const;
    bool read_matrix_blob(const MatrixDesc& m, std::vector<uint8_t>& out, std::string& err) const;
    bool read_dense(const DenseDesc& d, std::vector<uint8_t>& out, std::string& err) const;

    bool decode_inner_f16(const MatrixDesc& m, std::vector<uint16_t>& out, std::string& err) const;
    bool decode_inner_f32(const MatrixDesc& m, std::vector<float>& out, std::string& err) const;
    bool decode_weight_f32(const MatrixDesc& m, std::vector<float>& out, std::string& err) const;

    /// Decodes selected rows of a token embedding or ngram table to float [nrows][dim].
    bool decode_embedding_rows(const EmbeddingDesc& e, const uint32_t* rows, int nrows, std::vector<float>& out,
                               std::string& err) const;

    /// Builds the MatrixDesc of a routed expert's role matrix (roles 0=gate, 1=up, 2=down).
    bool expert_matrix_desc(const ExpertLayout& lay, int expert, int role, MatrixDesc& out,
                            std::string& err) const;

private:
    struct Impl;
    std::unique_ptr<Impl> im_;
};

// ------------------------------------------------------------------------------------------------
// Writer (in-memory build -> deterministic pack file)
struct MatrixInput {
    std::string name;
    int k = 0, n = 0, k2 = 0, cb = 2;
    int16_t placement = kPlaceUnplaced;
    std::vector<uint16_t> suh_bits;      // [k]
    std::vector<uint16_t> svh_bits;      // [n]
    std::vector<uint16_t> trellis_words; // k/16 * n/16 * 8*k2 uint16
    std::vector<uint8_t> bias_f16;       // optional 2*n bytes
};

struct DenseInput {
    std::string name, dtype;
    uint64_t rows = 0, cols = 0;
    std::vector<uint64_t> shape;   // optional full shape (empty: emit rows/cols only)
    int16_t placement = kPlaceUnplaced;
    std::vector<uint8_t> bytes;
};

struct TokenEmbeddingInput {
    std::string name;
    int rows = 0, dim = 0, K = 0, groups = 0;
    bool swappable = true;
    int16_t placement = kPlaceUnplaced;
    std::vector<uint16_t> trellis_words;   // rows * (1 + dim*K/16) ... groups variant is per group
    std::vector<uint16_t> signs_bits;      // groups * 256
};

struct NgramTableInput {
    std::string name;
    int rows = 0, dim = 0, K = 0, num_heads = 0;
    bool swappable = true;
    int16_t placement = kPlaceUnplaced;
    std::vector<uint16_t> trellis_words;   // rows * (1 + dim*K/16)
    std::vector<uint16_t> head_bias_bits;  // num_heads * dim
    std::vector<int64_t> head_offsets;     // [num_heads]
    std::vector<int64_t> head_vocab_sizes; // [num_heads]
    std::vector<int64_t> layer_multipliers;
    std::string hash_json;                 // optional JSON object
};

struct ExpertMatrixInput {
    int k = 0, n = 0, k2 = 0, cb = 2;
    std::vector<uint16_t> suh_bits, svh_bits, trellis_words;
};

struct ExpertInput {
    int16_t placement = kPlaceUnplaced;
    ExpertMatrixInput gate, up, down;
};

struct ExpertLayerInput {
    int layer = -1;
    std::string name;
    int n_embd = 0, n_ff = 0;
    std::vector<ExpertInput> experts;
};

struct AuxFileInput {
    std::string name;
    std::vector<uint8_t> bytes;
};

class PackWriter {
public:
    PackWriter();
    ~PackWriter();

    void set_model_config_json(const std::string& json);
    void set_source_json(const std::string& json);
    void add_matrix(const MatrixInput& m);
    void add_dense(const DenseInput& d);
    void add_token_embedding(const TokenEmbeddingInput& e);
    void add_ngram_table(const NgramTableInput& n);
    void add_expert_layer(const ExpertLayerInput& lay);
    void add_aux_file(const AuxFileInput& f);

    /// Validates everything, lays out data/tables/manifest deterministically and writes `path`.
    bool write(const std::string& path, std::string& err) const;

private:
    struct Impl;
    std::unique_ptr<Impl> im_;
};

}  // namespace strata::exl3pack
