#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace strata::core {

class HeadSubset;    // include/strata/core/head_subset.hpp — the compact-vocab row subset (S27)

/// Opt-in native output projection. Uploads unchanged GGUF blocks once at startup and owns its
/// activation scratch. The normal canonical head remains available for numerical A/B comparisons.
/// Plan v0.3 P6: any type the native MMVQ takes (Q5_K in the Q2_0 / IQ3_XXS files, IQ4_XS in IQ2_XS).
/// `load` takes the model's shards (strata::gguf_split_paths): the architecture is checked on the first, the
/// tensor is read from the shard that holds it.
class NativeHead {
public:
    NativeHead() = default;
    ~NativeHead();
    NativeHead(const NativeHead&) = delete;
    NativeHead& operator=(const NativeHead&) = delete;

    bool load(const std::vector<std::string>& shards, int64_t n_in, int64_t n_out, std::string& err);
    void unload();
    bool run(const float* mixed, float* logits, void* stream, std::string& err) const;
    /// Bytes of GGUF-layout weight actually RESIDENT (the full matrix, the compact one, or both).
    uint64_t weight_bytes() const { return (weights_ ? bytes_ : 0) + sub_bytes_; }
    /// A head is loaded while SOME matrix is resident: `apply_subset(keep_full=false)` releases the
    /// full rows, and everything downstream keeps running through `run_subset` / the mapped sampler.
    bool loaded() const { return weights_ != nullptr || sub_weights_ != nullptr; }
    /// Plan v0.3 P6: the GGUF blocks, for the verify window's multi-column head (null once released).
    const void* weights() const { return weights_; }
    bool has_full() const { return weights_ != nullptr; }
    int type() const { return type_; }
    /// The device whose memory holds the weights (the one current when `load` ran; -1 before).
    int device() const { return device_; }
    /// Bytes of one vocabulary row.
    size_t row_bytes() const { return n_out_ > 0 ? (size_t) (bytes_ / (uint64_t) n_out_) : 0; }

    // ---- THE COMPACT-VOCAB HEAD (the head-vocab plan, S27) --------------------------------------
    /// Gathers the subset's rows out of the resident full matrix into a compact device matrix
    /// (`gather_rows`, exactly the MTP draft head's mechanism), and takes delivery of everything the
    /// subset implies: the Q6_K pack when that mode is on, and — under STRATA_Q8_PACKED=1 AND
    /// STRATA_HEAD_Q8_PACKED=1 (the plan's risk gate: planar + non-temporal wins only where measured)
    /// — a device-side repack into the packed planar Q8_0 layout registered for BOTH the compact
    /// matrix and, when `keep_full`, the full one (the `__builtin_nontemporal_load` MALL bypass of
    /// llama.cpp #1796006569; subsets under the 2048-row eligibility floor simply stay on the
    /// generic exact Q8_0 GEMV).  `keep_full=false` releases the full rows afterwards — the whole
    /// point of the exercise on a VRAM-starved second box.  `subset` must OUTLIVE the head or
    /// precede `release_subset()`/`unload()`: its device tables are borrowed, not copied.
    bool apply_subset(const HeadSubset& subset, bool keep_full, std::string& err);
    /// Drops the compact matrix (and its packed copy); the full head, if resident, is untouched.
    void release_subset();
    bool has_subset() const { return sub_weights_ != nullptr; }
    int32_t subset_size() const { return sub_n_out_; }
    const HeadSubset* subset() const { return sub_set_; }
    const void* sub_weights() const { return sub_weights_; }
    /// The head GEMV over the COMPACT rows: `logits` is [subset_size()] columns wide.  Same chain as
    /// `run` (same scratch, same packed/registry dispatch — the registry keys on the matrix pointer).
    bool run_subset(const float* mixed, float* logits, void* stream, std::string& err) const;
    /// The GEMVs from an ALREADY-QUANTIZED input: `xq` is a q8_1 image of `mixed` — exactly what
    /// `lm_head_mix_q8_1` writes into `scratch()` when the fused GR read runs.  Single column, and
    /// not available for Q5_K (whose GEMV consumes f32, not q8_1).
    bool run_prequant(const void* xq, float* logits, void* stream, std::string& err) const;
    bool run_subset_prequant(const void* xq, float* logits, void* stream, std::string& err) const;
    /// The fused-mix destination: the q8_1 image scratch (`native_q8_1_bytes(n_in, 1)` bytes) and the
    /// group counter it needs (`ensure_q8_counter` allocates and zeroes it once; the QFUSE tail
    /// self-resets).  `run(mixed, ...)` keeps using the same scratch after a fused mix without
    /// conflict: both write it fresh per call, and it is never read between calls.
    void* scratch() const { return scratch_; }
    bool ensure_q8_counter(std::string& err);
    unsigned* q8_counter() const { return qcnt_; }

private:
    void release_full();    // the full matrix, its Q6 pack, its packed Q8 copy (null-safe)

    void* weights_ = nullptr;
    void* scratch_ = nullptr;
    uint64_t bytes_ = 0;    ///< the FULL matrix's bytes (geometry: `row_bytes` works after a release)
    int n_in_ = 0, n_out_ = 0;
    int type_ = -1;
    int device_ = -1;
    // ---- S27 subset state (see `apply_subset`)
    void* sub_weights_ = nullptr;    ///< compact GGUF-layout matrix, `row_bytes() * sub_n_out_`
    uint64_t sub_bytes_ = 0;
    int32_t sub_n_out_ = 0;
    const HeadSubset* sub_set_ = nullptr;    ///< BORROWED (its device tables back the sampler mapping)
    void* q8_packed_ = nullptr;              ///< packed planar copy of `weights_` (registered under it)
    void* sub_q8_packed_ = nullptr;          ///< packed planar copy of `sub_weights_`
    unsigned* qcnt_ = nullptr;               ///< fused-mix QFUSE group counters (n_in / 32 words, zeroed once)
};

/// Plan v0.3 P6: `token_embd.weight` in its GGUF form (the IQ model files), in mapped pinned host memory: a row
/// is read over PCIe per token, so the table costs no VRAM.  `embed_row`, the verify window and the MTP drafter
/// use it instead of the canonical table when it is set (`set_native_embed`).
class NativeEmbed {
public:
    NativeEmbed() = default;
    ~NativeEmbed();
    NativeEmbed(const NativeEmbed&) = delete;
    NativeEmbed& operator=(const NativeEmbed&) = delete;
    bool load(const std::vector<std::string>& shards, int64_t n_embd, int64_t n_vocab, std::string& err);
    /// Rows for device token ids.
    void gather_dev(const int32_t* tokens, int64_t n_tok, float* out, void* stream) const;
    /// One row for a host token id.
    void gather_one(int64_t token, float* out, void* stream) const;
    uint64_t bytes() const { return bytes_; }
    int type() const { return type_; }

private:
    void* host_ = nullptr;
    const void* dev_ = nullptr;
    uint64_t bytes_ = 0;
    size_t row_ = 0;
    int64_t n_embd_ = 0, n_vocab_ = 0;
    int type_ = -1;
};
void set_native_embed(const NativeEmbed* e);
const NativeEmbed* native_embed();

}  // namespace strata::core
