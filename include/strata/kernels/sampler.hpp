// include/strata/kernels/sampler.hpp - the sampler chain, host-callable (P2.S2).
//
//     penalties -> top_k -> top_p -> min_p -> temperature -> pick
//
// llama.cpp's default chain (issue #53): ONE penalties stage, first, and temperature AFTER the truncation filters;
// top_p cuts before min_p.  `src/kernels/cuda/sampler.cu` has the details and `sampler_parity` pins them.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace strata::kernels {

struct SamplerParams {
    int top_k = 20;              // sampled path: 1..64 as given; 0 (off) or more than 64 keep the widest list, 64
    float top_p = 0.95f;         // 1.0 disables the filter
    float min_p = 0.0f;          // 0 disables; keeps tokens with p >= min_p * p_max (a prefix of the top_k list)
    float temperature = 1.0f;    // <= 0 means greedy
    int min_keep = 1;            // top_p keeps at least this many
    int penalty_last_n = 0;      // 0 disables; the window over `history` to count occurrences in
    float penalty_repeat = 1.0f;
    float penalty_freq = 0.0f;
    float penalty_present = 0.0f;
    uint64_t seed = 0;           // drives Philox, which is counter-based on (seed, token index)
    uint64_t counter = 0;        // absolute draw index of row 0; advance across decode calls
    bool greedy = false;
    const float* logit_bias = nullptr; // optional device array [n_vocab], added BEFORE penalties/filters; -inf bans
    bool gumbel = false;         // STRATA_SPEC_GUMBEL=1: Gumbel-max pick keyed by (seed, counter, token id) - see sampler.cu

    // ---- --relaxed-drafting (halo-opt-2, see core/spec_prob.hpp).  0 (default): the exact rejection-sampling rule.
    // > 0: a verify row ALSO keeps its draft d when p(d) >= relaxed_alpha * max_i p(i) - i.e. any draft inside the
    // nucleus the request already samples from may be kept without a coin flip.  Only the probabilistic verifier
    // reads it, and only for sampled requests (greedy/T=0 never reaches `sample_tokens_spec`); a request with a
    // logit_bias (grammar-, tool- or control-token masking) is never relaxed at all, and a masked token has p = 0,
    // which the rule can never accept.  Output distribution drifts from p by design - it is an opt-in speed knob.
    float relaxed_alpha = 0.0f;

    // ---- THE COMPACT-VOCAB HEAD (the head-vocab plan, S27).  A `NativeHead` running a row subset
    // produces logits [n_tokens, n_sub] where column s is the head row of CANONICAL id sub_to_id[s].
    // The engine keeps speaking canonical ids everywhere - `history`, `out`, `dtok`, and
    // `logit_bias` below - so the sampler takes the pair of device tables and does the mapping where
    // it already touches an id: penalties count via id_to_sub (excluded ids no-op; the SAME id twice
    // in a history can only be one column), `logit_bias` is read at the CANONICAL index a column
    // stands for, and the Philox/Gumbel keys use the canonical id so a draw is INVARIANT to which
    // rows the head happens to compute.  Both null (default): the whole vocabulary, today's exact
    // behaviour.  Set one without the other and sample_tokens exits (a half-map is a bug, not a mode).
    // `id_vocab` is the canonical n_vocab (the size of id_to_sub and of any logit_bias) and is only
    // read when the mapping is set.
    const int32_t* sub_to_id = nullptr;   // device [n_vocab argument]: column -> canonical id
    const int32_t* id_to_sub = nullptr;   // device [id_vocab]: canonical id -> column, -1 when excluded
    int id_vocab = 0;
};

// logits (n_tokens, n_vocab) -> one sampled token id per row in `out`.  With the subset mapping set
// (`p.sub_to_id`), `n_vocab` is the COMPACT width and the ids written to `out` are canonical.
// `n_vocab` MUST be exactly the row width the tables describe: `sub_to_id` is indexed by COLUMN, so
// rows wider than the table read it out of bounds - the same caller contract as passing a device
// pointer, not a mode the kernels defend at sample time.
//
// **`logits` AND `out` ARE DEVICE POINTERS.**  This is a CUDA kernel launch, not a host function, and nothing
// in the parameter names or the types says so - `const float* logits` reads exactly like a host buffer.
// Measured: passing host memory for `logits` faults inside the kernel with an ILLEGAL MEMORY ACCESS that is
// reported by whatever synchronising call happens NEXT, which will be somewhere else entirely and will name a
// buffer that has nothing to do with it.  A sticky async fault does not know where it came from.
//
// `history` is (n_tokens, history_len) int32 - ONE ROW PER TOKEN ROW, at a stride of `history_len` - the most
// recent tokens that row's pick follows, with any unused slots set to -1; only the last `p.penalty_last_n` of
// each row are counted, and ids outside [0, n_vocab) are ignored.  Pass nullptr and 0 when no penalties apply.
// A verify window's rows need DIFFERENT histories: row t follows the window's drafts 1..t (`penalty_rows`).
void sample_tokens(const float* logits, int n_tokens, int n_vocab, const int* history, int history_len,
                   const SamplerParams& p, int* out, void* stream);

// The greedy pick (no penalties) on a thread-block cluster of 8 CTAs per row (sm_90+, CUDA; S19): the same token as
// sample_tokens' one-block argmax, which takes it unless STRATA_ARGMAX_MULTI=0.  False (nothing launched) where it
// cannot run: HIP, a card or a build below sm_90.  Device pointers; capturable.
bool sample_greedy_cluster(const float* logits, int n_tokens, int n_vocab, int* out, void* stream);

// Maps `n` device-side token ids in place through `sub_to_id` (column -> canonical id; a null table
// is a no-op, so greedy paths can pass `p.sub_to_id` unconditionally).  This is the sampler's own
// output mapping, split out for the callers that sample outside the chain — the verify window's
// greedy `argmax_rows` answers "which column", and the engine only speaks canonical ids.  Device
// pointers, capturable; ids are read as columns, so garbage-in (id >= the table's length) is a
// caller bug in the same way an out-of-range argmax would be.
void remap_token_ids(int32_t* ids, int n, const int32_t* sub_to_id, void* stream);

// ---- COUPLED DRAFT SAMPLING (include/strata/core/coupled_draft.hpp, STRATA_SPEC_COUPLED=1).  Device pointers
// throughout; every per-request / per-round value comes from device memory, so the calls can be captured.
//
// The scratch `coupled_draft_sample` needs for `nv` logits (0: too wide for the split merge, coupled cannot run).
size_t coupled_draft_scratch_bytes(int nv);
// A round's inputs: `*params` <- `*mapped_params`, ring[cap - h, cap) <- mapped_hist[cap - h, cap) with h =
// coupled_hist_len(penalty_last_n, cap).  `mapped_*` are mapped host memory.
void coupled_draft_stage(const SamplerParams* mapped_params, const int32_t* mapped_hist, SamplerParams* params,
                         int32_t* ring, int cap, void* stream);
// Draft j of the chain from ONE row of `nv` logits (modified in place: the penalties): the target's chain with
// `*params`, the penalty window ring[cap + j - h, cap + j), Philox counter coupled_draft_counter(step_rec[0]).
// `sub_to_id` / `id_to_sub` map the draft head's subset to token ids and back (null: the whole vocabulary,
// `id_vocab` ids).  Writes the token id to *out_id, its probability under the final distribution to *out_prob, and
// the id to ring[cap + j].
void coupled_draft_sample(float* logits, int nv, const int32_t* sub_to_id, const int32_t* id_to_sub, int id_vocab,
                          const SamplerParams* params, int32_t* ring, int cap, int j, const int32_t* step_rec,
                          void* scratch, int32_t* out_id, float* out_prob, void* stream);

// ---- PROBABILISTIC DRAFT ACCEPTANCE (include/strata/core/spec_prob.hpp, STRATA_SPEC_PROB=1).  Device pointers.
// The drafter's last step in this mode: as coupled_draft_sample, but the draft is drawn from the chain's distribution
// q with the drafter's own Philox stream, and q's (id, probability) list goes to qrows + j * kSpecQStride (the
// drafter's mapped host memory; host-readable once the stream has synced).  *out_prob is q's top probability, or the
// drawn token's own when gate_pick (what --spec-min-p gates a further draft on).
void spec_draft_sample(float* logits, int nv, const int32_t* sub_to_id, const int32_t* id_to_sub, int id_vocab,
                       const SamplerParams* params, int32_t* ring, int cap, int j, const int32_t* step_rec,
                       void* scratch, int32_t* out_id, float* out_prob, int32_t* qrows, int gate_pick, float tscale, void* stream);
// The verify window's head under rejection sampling: row t (< n_tokens - 1) judges the draft dtok[t] (n_tokens - 1
// ids, device); rows < n_q have the drafter's list at qbuf + t * kSpecQStride (device), the others are point masses.
// out[t] = the draft when kept, the residual sample when not, a plain sample on the last row; `p.counter` is the
// window's first position, as sample_tokens.  False (nothing launched) where the split sampler cannot run - the
// caller then calls sample_tokens (exact match).
bool sample_tokens_spec(const float* logits, int n_tokens, int n_vocab, const int* history, int history_len,
                        const SamplerParams& p, const int32_t* dtok, const int32_t* qbuf, int n_q, int* out,
                        void* stream);

// The penalty-history rows of a verify window, on the host: row t of `out` (T rows of `h` slots) is the last `h`
// tokens of `tail[0..n_tail)` followed by `window[0..t]`, most recent LAST, -1 in the unused front slots.
// `tail` is what the state consumed before the window, `window[0]` the fed-back token and `window[1..]` the
// drafts: row t is exactly the history plain decode counts when it picks the token after `window[t]`, so drafting
// cannot change which tokens are penalised.  Row 0 alone is the single row the engine staged before 0.1.19.
inline void penalty_rows(const int32_t* tail, int64_t n_tail, const int32_t* window, int T, int h, int32_t* out) {
    for (int t = 0; t < T; ++t) {
        int32_t* row = out + (size_t) t * (size_t) h;
        const int64_t avail = n_tail + t + 1;                      // tail + window[0..t]
        const int take = (int) std::min<int64_t>(h, avail);
        std::fill(row, row + (h - take), -1);
        for (int j = 0; j < take; ++j) {
            const int64_t i = avail - take + j;                     // index into (tail, window)
            row[h - take + j] = i < n_tail ? tail[i] : window[i - n_tail];
        }
    }
}

}  // namespace strata::kernels
