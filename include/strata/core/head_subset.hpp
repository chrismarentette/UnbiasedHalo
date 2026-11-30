#pragma once
// strata/core/head_subset.hpp — the LM head's COMPACT VOCAB: a validated, sorted subset of the
// model's canonical token ids whose `output.weight` rows the runtime actually computes.
//
// WHY (the decode-wall-time plan): the full `output.weight` is [n_embd, n_vocab] and every decode
// step reads ALL n_vocab rows, but a conversation lives in the few thousand tokens its sampler
// histories actually reach.  The canary offline tool (tools/head_vocab.py) proves a ~53% row-drop
// corpus is stable; this class is the runtime mirror of its binary format - the SAME strictly-
// ascending unique int32 ids, so an on-disk subset file and this in-memory map are one and the
// same contract.  `NativeHead::apply_subset` gathers those rows into a compact matrix; the sampler
// maps compact logits back to canonical ids (`sub_to_id`/`id_to_sub` ride in `SamplerParams`), so
// penalties, `logit_bias`, and the Philox/Gumbel keys keep operating on the ids the REST OF THE
// ENGINE - sampler histories, KV bookkeeping, detokenization, draft vocab files - uses.  Compact
// indices are an internal detail of one forward pass and never leave the head.
//
// The tables are plain int32 arrays; the device pair is uploaded once (`upload`) and is
// capture-safe for CUDA graphs (no allocations between capture and replay).  A subset with
// `size() == n_vocab` and every id present IS the full head: callers may compare `size()` against
// `n_vocab()` to decide, but CONTAINMENT is what `prompt_covered` answers.
#include <cstdint>
#include <cstddef>
#include <string>
#include <vector>

namespace strata::core {

class HeadSubset {
  public:
    HeadSubset() = default;
    ~HeadSubset();
    HeadSubset(const HeadSubset&) = delete;             // owns device memory
    HeadSubset& operator=(const HeadSubset&) = delete;
    HeadSubset(HeadSubset&& o) noexcept;
    HeadSubset& operator=(HeadSubset&& o) noexcept;

    /// Reads `<ids: int32[size]>` (the tools/head_vocab.py binary format - NO header: a headerless
    /// blob is exactly what `--draft-vocab` files already are) and runs `load_ids`.  `path` and
    /// `n_vocab` feed the error strings.
    bool load_file(const char* path, int32_t n_vocab, std::string& err);
    /// Validates (NON-EMPTY, strictly ascending, every id in [0, n_vocab)) and builds the host
    /// inverse table.  Takes the ids by value so the caller's buffer is never aliased.  Device
    /// tables are NOT touched here - that is `upload`.
    bool load_ids(std::vector<int32_t> ids, int32_t n_vocab, std::string& err);

    /// Uploads both tables (idempotent, and const like a lazy view of them: `NativeHead::apply_subset`
    /// takes a `const HeadSubset&`).  Required before `dev_sub_to_id`/`dev_id_to_sub` are non-null;
    /// the sampler requires BOTH, so a half-uploaded subset can never reach a kernel.
    bool upload(std::string& err) const;
    /// Frees the device pair; the host tables (and `contains`) stay valid.
    void unload_device() const;
    /// Drops everything, device and host.
    void clear();

    int32_t size() const { return (int32_t) sub_to_id_.size(); }    ///< rows the compact head has
    int32_t n_vocab() const { return n_vocab_; }                    ///< the model's canonical vocab
    bool loaded() const { return !sub_to_id_.empty(); }

    bool contains(int32_t id) const;    ///< O(log size) binary search over the sorted ids
    const int32_t* sub_to_id() const { return sub_to_id_.empty() ? nullptr : sub_to_id_.data(); }
    const int32_t* id_to_sub() const { return id_to_sub_.empty() ? nullptr : id_to_sub_.data(); }
    ///< device [size]: compact row -> canonical id (null until `upload`)
    const int32_t* dev_sub_to_id() const { return (const int32_t*) d_sub_; }
    ///< device [n_vocab]: canonical id -> compact row, -1 when excluded (null until `upload`)
    const int32_t* dev_id_to_sub() const { return (const int32_t*) d_inv_; }

    /// Every id of the prompt (host array, `n` entries) is in the subset - i.e. a subset head can
    /// serve this request WITHOUT the full-head fallback.  Out-of-range ids count as NOT covered
    /// (the caller's sampler history is a red zone we must not index blindly).
    bool prompt_covered(const int32_t* ids, int64_t n) const;

    /// Sorted-set intersection with another strictly-ascending id list (e.g. a draft model's vocab
    /// file, which uses the SAME target-model tokenizer): `out` gets the ids in BOTH, ascending.
    /// `other` must be sorted-unique-in-range - like a subset file - and is validated as such.
    /// Returns false (and leaves `out` untouched) when `other` is malformed.
    bool intersect_ids(const std::vector<int32_t>& other, std::vector<int32_t>& out, std::string& err) const;

  private:
    void swap(HeadSubset& o) noexcept;

    std::vector<int32_t> sub_to_id_;    // canonical ids, strictly ascending
    std::vector<int32_t> id_to_sub_;    // [n_vocab], -1 when excluded; empty until a successful load
    int32_t n_vocab_ = 0;
    mutable void* d_sub_ = nullptr;     // device mirror of sub_to_id_ (lazily uploaded — see `upload`)
    mutable void* d_inv_ = nullptr;     // device mirror of id_to_sub_
};

}  // namespace strata::core
