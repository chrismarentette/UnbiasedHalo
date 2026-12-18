// include/strata/kernels/draft_head_q4.hpp - fused planar-Q4_0 draft LM head: GEMV + per-CTA top-16 + merge.
//
// Ported from the PolyStrata engine's curated draft-head work (libosmos f8f9c86 / e7767d7,
// `draft_head_q4.cuh`'s `dhq4_gemv_topk_nc_kernel`), adapted to this engine's MTP chain: the draft head over the
// curated vocabulary is quantized to Q4_0 at load (`--mtp-q4`'s `make_q4_head`), and one chain step scores ONE
// activation row against `n_dvocab` rows and answers the greedy pick plus its top probability WITHOUT ever
// materializing the FP32 logits in DRAM.  The old chain wrote a `[T, n_vocab]` logits buffer and read it back
// three times (argmax, top-probability, id remap); this path replaces all of that with one GEMV that keeps its
// top-16 per CTA in registers/shared and a 256-thread merge that turns the per-CTA candidate lists into the final
// (token, probability) pair.
//
// Planar Q4_0 layout for `n_rows` rows of `n_in` elements (`nb = n_in / 32`, the sizes are `q4_fused_head_bytes`):
//   codes   [0, align256(n_rows * nb * 16)): one `uint4` per 32-element block, standard ggml Q4_0 nibble order
//           (byte i low nibble = q[i], high nibble = q[i + 16], value (q - 8) * d).
//   scales  [codes_bytes, +align256(n_rows * nb * 2)): FP16 scale bits per block.
// `q4_fused_pack` repacks the interleaved 18-byte-per-block Q4_0 rows `make_q4_head` writes into this layout
// losslessly on device.
//
// Numerics: the dot product is the same int8-vs-int4 `dp4a` form as the native mmvq head (activations are
// quantized to int8 per 32-element block with an FP32 block scale, and the -8 bias of every block is precomputed
// into the quantization pass).  The merge also keeps the softmax denominator: each CTA accumulates an online
// (max, sum) over the logits IT scored, and the merge rescales the per-CTA sums to the global max, so
// `out_prob = 1 / sum_i exp(l_i - l_max)` - the same top probability `row_top_prob` produces - even though the
// logits never reach memory.  That is what keeps `--spec-min-p`'s early chain gating working on this path.
//
// Ties: "greater value wins, equal value the lower row" - the sampler's greedy argmax order, end to end.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::kernels {

inline constexpr int kQ4FusedTopK = 16;         // candidates each CTA hands the merge
inline constexpr int kQ4FusedMaxBlocks = 256;   // and the most CTAs the merge takes in one launch
inline constexpr int kQ4FusedMaxNIn = 2560;     // one smem tile of 80 blocks: strata-q4 N=2048 and strata QFN N=2560

/// True when `n_in` is a positive multiple of 32 that fits one smem activation tile.
inline bool q4_fused_head_supported(int n_in) { return n_in > 0 && (n_in % 32) == 0 && n_in <= kQ4FusedMaxNIn; }

/// Bytes of the planar head (codes + scales) for `n_rows` rows of `n_in` elements.
std::size_t q4_fused_head_bytes(int n_in, int64_t n_rows);

/// Bytes of the per-column activation scratch (xq / xd / xsum_neg8) for `n_in` elements.
std::size_t q4_fused_act_bytes(int n_in);

/// Bytes of one candidate column: `cval` and `cidx` (n_blocks * kQ4FusedTopK each) plus `bsum` (n_blocks floats).
std::size_t q4_fused_cval_bytes(int n_blocks);
std::size_t q4_fused_cidx_bytes(int n_blocks);
std::size_t q4_fused_bsum_bytes(int n_blocks);

/// The CTA count PolyStrata's MTP head uses for `n_rows` rows on a device with `sm_count` MPs (0: unknown):
/// ~one CTA per 256 rows up to kQ4FusedMaxBlocks, rounded down to a whole number of waves when the count is known.
int q4_fused_n_blocks(int64_t n_rows, int sm_count);

/// Repacks `n_rows` interleaved ggml Q4_0 rows (`n_in % 32 == 0`) into the planar layout at `planar`
/// (`q4_fused_head_bytes` bytes). Device pointers; capturable.
void q4_fused_pack(const void* q4_rows, int n_in, int64_t n_rows, void* planar, void* stream);

/// Scores the single FP32 row `x` (`n_in` elements) against the planar head and writes each CTA's top-16:
/// `cval[b * 16 + k]` descending, `cidx[b * 16 + k]` the row (or -1), and `bsum[b]` = the sum of
/// `exp(l - lmax_b)` over the rows CTA `b` scored (0 for a CTA with no rows). `act` is `q4_fused_act_bytes(n_in)`
/// bytes. `scale` multiplies the logits. Requires `q4_fused_head_supported(n_in)`, `n_rows > 0`,
/// `1 <= n_blocks <= kQ4FusedMaxBlocks`; a violation prints and launches nothing. Device pointers; capturable.
void q4_fused_gemv_topk(const void* planar, const float* x, void* act, float* cval, int32_t* cidx, float* bsum,
                        int n_in, int64_t n_rows, int n_blocks, float scale, void* stream);

/// The merge: the global (value, row) pick over `n_blocks * kQ4FusedTopK` candidates (ties: lower row), the
/// rescaled top probability `1 / sum_b bsum[b] * exp(lmax_b - lmax)`, and the token id `vocab_dev ?
/// vocab_dev[row] : row` (`vocab_dev` null: identity). `out_id` / `out_prob` are device pointers (out_prob may
/// be mapped host memory). 1 block, 256 threads. Capturable.
void q4_fused_topk_merge(const float* cval, const int32_t* cidx, const float* bsum, int n_blocks,
                         const int32_t* vocab_dev, int32_t* out_id, float* out_prob, void* stream);

}  // namespace strata::kernels
