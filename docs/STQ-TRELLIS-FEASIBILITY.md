# STQ-Trellis on gfx1151: feasibility and Wave32 VALU micro-design (halo-opt-4)

> **Update 2026-12-30 (ctmar GO; documentation-veracity):** The 2026-12-18 recommendation below (defer Wave32 trellis kernel; 'if ever built') is superseded for the EXL3 path by the active EXL3 converter/loader/Wave32 kernel project (cards 1ab8e6/dd955f/54aa90/270c54/0405f2/16cab6/dc1438/54b412; host pack/loader/kernel parity merged; W1 LFM3 quant running; W2/W3 node2 device gates pending). This document remains the 2026-12-18 feasibility/ROI reference; do not claim device/perf parity until W2/W3 receipts land.

Read-only design/ROI audit, 2026-12-18. Card: "Evaluate Basalt STQ-Trellis (PAIR1 /
experts.layout v8, 2.5-3.0 bpw routed experts + dense_i8/head_i8/hc_fp8) on RDNA 3.5 Wave32
VALU vs UD-Q4_K_XL (Flash-Next) and UD-IQ3_XXS (Qwen4-35B-A3B); estimate net bandwidth
reduction (~30-40% / ~15-25%), register/spill budget, converter path, and KLD floor."

## 1. Verdict

**Technically feasible, economically thin: the card's net-bandwidth numbers are routed-only
ratios, not net. At quality-parity rates the real net reduction is ~17-25% on Flash-Next
(QFN) and ~4-10% on Qwen4 - a third of what the card's band implies for QFN and less than a
third for Qwen4. Recommendation: do not commit Wave32 trellis-kernel build time now; run the
three cheap gates in section 9 first, and re-decide on the spike receipt.**

Why, in one line each:

1. The 30-40% / 15-25% bands equal the *routed-experts-only* byte reduction at 3.0-3.5 /
   2.65-3.0 bpw. Routed experts are 41-49% (QFN) and 31-38% (Qwen4) of the bytes a decode
   token streams, so the net lands far lower (section 4).
2. Most of QFN's routed-byte win is buyable *today with zero kernel work* by choosing a
   lower ggml rate; the trellis premium is only the quality-at-rate margin (~0.3-0.5 bpw)
   plus per-expert mixed-rate shaping, worth ~3-6% extra net at equal KLD (sections 4-5).
3. Qwen4 decode on gfx1151 is *not* at the bandwidth ceiling (implied 100-123 GB/s effective
   against a 256 GB/s bus), so byte cuts there translate to tok/s at well under 1:1; the same
   engine also has *more* headroom than its byte count on QFN (section 4.4).
4. `dense_i8 / head_i8 / hc_fp8` save nothing against *our* files: they are Basalt's savings
   versus its BF16-trunk packs; our files already carry Q6_K/Q8_0 dense and head and Q8_0
   hyper-connections, where int8-row storage is equal or *worse* in bytes (section 6).
5. There is no STQ (PAIR1) checkpoint or public quantizer for QFN or Qwen4. The live trellis
   source for both models is the published ExLlamaV3 checkpoint family, whose decode kernel
   shape differs from PAIR1 (section 7).
6. The Wave32 VALU side is not the blocker: `v_perm_b32` and `v_pk_fma_f16` were confirmed
   emitted for gfx1151 on the engine toolchain, and the op/register/LDS budget fits the
   existing ≤64-VGPR expert-kernel family with wide margin (section 8).

## 2. Baseline facts this audit is computed from

Live inventory (GGUF headers of the files the gfx1151 engines load, 2026-12-18; script and
receipts in Appendix A):

| | QFN `UD-Q4_K_XL` | Qwen4-35B-A3B `UD-IQ3_XXS` |
|---|---|---|
| architecture / layers | qwen4exp, 48 (36 GDN + 12 QSA) | qwen4exp, 40 (30 GDN + 10 QSA) |
| hidden / expert ffn / heads | 2560 / 640 / 24 (2 KV x 256) | 2048 / 512 / 16 (2 KV x 256) |
| routed experts | 512 per layer, top-10 | 256 per layer, top-8 |
| routed mix (bytes) | Q4_K 43.4 + Q5_1 26.4 + Q8_0 4.5 + Q5_K 1.2 GB | IQ3_XXS 4.9 + IQ3_S 4.6 + IQ4_XS 3.4 + Q4_K 1.2 GB |
| routed weights streamed / token | 2.359 B | 1.007 B |
| **routed bytes / token** | **1.504 GB** (effective 5.101 bpw) | **0.443 GB** (effective 3.521 bpw) |
| dense side read / verify window | 4.71 GB (attn+GDN 2.376, head 0.883, hyper-connections 0.337, shared-expert+router+norms 1.112) | 2.21 GB (attn+GDN 1.031 - partly Q6_K, head 0.511 - 0.417 of it Q6_K, hyper-connections 0.181, shared+router 0.489) |
| n-gram/PLE table | IQ4_NL 28.8 GB on disk, ~row-reads per token (MB-scale) | IQ4_NL table (shard 2), row-reads only |
| MTP drafter | 1 layer, Q4_K/Q5_1 experts (1.573 GB in file; ~25 MB read per window at its top-8) | `q4-mtp-native` sidecar (tens of MB per window) |

Measured decode on gfx1151 (committed bench artifacts):

- QFN `UD-Q4_K_XL`: `short_mixed` 48.2, `verbatim_edit` 60.9, `deep_context` 44.8 tok/s
  (v0.4.2 shootout, T=1 arm, MTP acceptance 75.4%); `deep_context` 55.97 tok/s is the v0.4.8
  ABBA baseline figure used in gate comparisons.
- Qwen4 `UD-IQ3_XXS`: 73.1 / 91.4 / 84.7 tok/s at 3.2k / 8k / 64k (v0.4.6, 4-stream
  hyper-connection MTP, acceptance 76.2-87.0%).
- The competing engine on the same box reaches 66.1 tok/s on QFN `deep_context` at 131k with
  *fp16* KV - i.e. the field is not pinned at 256 GB/s x bytes; engine-level efficiency
  matters as much as the byte count (v0.4.2 shootout).

## 3. What STQ-Trellis actually is

From the Basalt engine's file changelog, precision docs, and the streaming packer
(`tools/convert/stq_pack.py`) in the local Basalt checkout (all read-only, 2026-12-18):

- `experts.layout` **v8** stores per-expert `(gu_type, d_type, offset, blob_bytes)` records,
  so a pack may give *every expert its own bitrate* and pack tightly with no padding to the
  widest expert of the layer.
- STQ **PAIR1** expert types occupy ids `192..212`, `id = 192 + (n - 24)/2` for even `n` in
  `24..64` - rates `n/16` bpw from **1.50 to 4.00 in 0.125 steps**. A matrix of `n_in x n_out`
  occupies `n_in * n_out * n / 128` bytes, i.e. every *pair* of weights costs `n/8` bits;
  each blob adds only `6 * (n_embd + n_ff)` bytes of fp16 scale vectors. There are no
  per-32/128 block scales in the stream - the codebook is "LUT-free bit-arithmetic".
- Geometry: the Hadamard-128-rotated 16x16-tile layout shared with EXL3 (so the rotated
  activations and tile-reorder rules transfer; the code does not).
- Decode semantics (their Blackwell + AVX2 kernels): GPU decode is *fp32 activations, fp16x2
  codebook decode, fp32 accumulation*; CPU decode is `q15` rotated activations with
  pure-integer pair decode, bit-exact across scalar/AVX2/VNNI/AVX-512; the prompt path
  dequantizes to fp16 once and runs fp16 GEMM.
- Published evidence (DeepSeek-V4.1-Flash community packs, wikitext KLD against the BF16
  reference): STQ **1.75 bpw** reaches KLD 0.2153 / top-1 86.23%, beating `UD-IQ2_XXS`
  (2.625 bpw, KLD 0.2408 / 85.15%); STQ **2.14 bpw** (mixed-rate, "full-loop-coda") reaches
  KLD 0.1518 / 88.56%, matching `UD-Q2_K_XL` (KLD 0.1501 / 88.42%). I.e. PAIR1 buys roughly
  **0.3-0.5 bpw of rate for free** against ggml i-quants at equal KLD - a real but bounded
  gain.
- QFN **EXL3** packs (same tile layout, trellis + fp16 `suh`/`svh` codebooks, K in 1..8 +
  half steps) measured on the same ruler: **3.18 bpw** KLD 0.0968 / top-1 90.00%,
  **3.68 bpw** KLD 0.0624 / 91.95% (NVFP4-DQ8 at 4.5 bpw: 0.0558). Qwen4 also has published
  EXL3 checkpoints ("one branch per bitrate").
- Basalt's GPU decode does the Hadamard transform *per expert and matrix in fp32*; the
  gfx1151 design below instead rotates the activations once per token and decodes weights in
  the rotated basis, which is what makes the Wave32 GEMV cheap (section 8).

## 4. Bandwidth accounting

### 4.1 Bytes a token streams

Let `a` be accepted tokens per verify window (MTP: 2.2 conservatively, ~3.0 at v0.4.6-v0.4.8
acceptances). Per-token streamed bytes:

    bytes/token ~= routed(topk) + dense_side_per_window / a      (+ KV/n-gram/embd rows: MB-scale)

| QFN, tokens/window a=3 | GB/token | vs current |
|---|---:|---:|
| current `UD-Q4_K_XL` (5.101 bpw eff) | 3.074 | - |
| STQ 3.50 bpw | 2.611 | -15.1% |
| STQ 3.00 bpw | 2.463 | **-19.9%** |
| STQ 2.75 bpw | 2.389 | -22.3% |
| STQ 2.50 bpw | 2.316 | -24.7% |

| QFN, a=2.2 | GB/token | vs current |
|---|---:|---:|
| current | 3.645 | - |
| STQ 3.00 | 3.034 | -16.8% |
| STQ 2.50 | 2.887 | -20.8% |

| Qwen4, a=3 | GB/token | vs current |
|---|---:|---:|
| current `UD-IQ3_XXS` (3.521 bpw eff) | 1.180 | - |
| STQ 3.00 bpw | 1.120 | -5.1% |
| STQ 2.75 bpw | 1.088 | -7.8% |
| STQ 2.50 bpw | 1.057 | -10.5% |

| Qwen4, a=2.2 | GB/token | vs current |
|---|---:|---:|
| current | 1.448 | - |
| STQ 3.00 | 1.387 | -4.2% |
| STQ 2.50 | 1.325 | -8.5% |

The routed-only columns are where the card's numbers come from: QFN `(5.10-3.0)/5.10 = 41%`
and `(5.10-3.5)/5.10 = 31%` - the claimed "30-40%" is the routed-only band at 3.0-3.5 bpw,
and Qwen4's "15-25%" is the routed-only band at ~2.65-3.0 bpw. Net of the unchanged dense
side, KV and draft reads, the achievable reduction is roughly half those figures (and less
than half on Qwen4).

### 4.2 Where quality says you would actually sit

On the same wikitext KLD ruler, quality parity for today's files says:

- QFN `UD-Q4_K_XL` is ~0.056 mean KL against Q8_0 on the engine's own harness and the Q8_0
  reference itself sits ~0.02-0.03 against BF16, i.e. roughly KLD ~0.07-0.09 against BF16.
  The EXL3 curve on QFN crosses that band at **~3.4-3.7 bpw**; with PAIR1's ~0.3 bpw edge and
  v8 per-expert shaping, call the parity point **~3.0-3.4 bpw** -> net **-15 to -20%**.
- Qwen4 `UD-IQ3_XXS` sits at KLD ~0.20 against Q8_0 on the engine harness (an accepted lossy
  baseline). A trellis at **~2.75-3.0 bpw** matches it -> routed -14 to -21%, **net -4 to -8%**.

### 4.3 Bytes -> tok/s, with the coupling discount

Decode is bandwidth-*dominated* on gfx1151 but not pinned at the bus: the implied effective
read rates are

- QFN `deep_context` 55.97 tok/s x ~3.07-3.65 GB/token = **172-204 GB/s** (67-80% of 256),
- Qwen4 64k 84.7 tok/s x ~1.18-1.45 GB/token = **100-123 GB/s** (39-48% of 256).

So a byte cut converts at the current efficiency *plus* whatever the kernel still leaves on
the table. For QFN (kernels near their bound, per the R9700 decomposition: VRAM-resident
experts ~70% of peak, head 83%) a 20% routed-cut net (-15..-20%) should return roughly
**+13-18% decode** on long-context single-stream, e.g. 56 -> ~64-66 tok/s. For Qwen4 the
engine is bandwidth-light, so expect **+3-6%**, not the byte ratio. Both sit below the
+35-45% the card's framing implied.

### 4.4 The uncomfortable comparison

`UD-Q4_K_XL -> UD-IQ4_XS` (published, already on disk, zero new kernels) moves QFN routed
from 1.504 to ~1.16 GB/token (-23% routed, ~ -11% net) *right now*; the engine measured
IQ3_S-class files at 75-95 tok/s decode on a desktop R9700 with the same kernels. The trellis
kernel's *incremental* value over that free lever is only the quality-at-rate margin: at
equal KLD, STQ ~3.0-3.2 vs the ggml curve's ~3.4-3.7 - a further ~4-6% net - plus
per-expert v8 shaping. That is the honest size of the prize a Wave32 trellis kernel buys on
these two files.

## 5. KLD floor

- **QFN.** Card band lower bound (2.5 bpw uniform) extrapolates to KLD ~0.12-0.15 against
  BF16 (EXL3 slope -0.068 KLD/bpw between 3.18 and 3.68, minus ~0.2-0.3 bpw for PAIR1's
  edge) - an IQ4_XS-or-worse regression against today's ~0.07-0.09. The 3.0 bpw end is
  ~0.09-0.11: at or slightly beyond parity, *only* tolerable with v8 mixed-rate shaping that
  spends bits on the layers the router actually loads (the DeepSeek "full-loop-coda" pattern:
  cheap early layers, expensive late layers, average 2.14 at KLD 0.152). A defensible bar:
  **KLD <= current + 0.01 and top-1 within -0.5 pts**, which pins QFN at ~3.0-3.3 average.
- **Qwen4.** IQ3-equivalent parity pins the trellis at ~2.75-3.0; below 2.5 the DeepSeek
  curve falls off a cliff (KLD doubles per -0.45 bpw around 1.75-2.2), so the card's 2.5 end
  is ~IQ2_XXS-class KLD (~0.24+) - below any house floor.
- **Floor artifact.** Any build must re-measure on the engine's `tools/quant_quality.py`
  harness (KL vs Q8_0 over the top-64 set) - the cross-engine wikitext numbers above are
  orientation only; do not mix rulers in a gate.

## 6. `dense_i8 / head_i8 / hc_fp8` do not exist as savings here

Basalt's 8-bit levers are quoted against *BF16-trunk* packs. Against our files:

- dense projections: we are already Q8_0 (QFN) or mixed Q6_K (Qwen4). int8 rows with one
  fp32 scale per row cost ~8.03 bpw: -5% on Q8_0, **+22% on Q6_K**. Not a saving.
- output head: Q8_0 (QFN, 0.883 GB) / 82% Q6_K (Qwen4) - same conclusion.
- hyper-connections: Q8_0 0.337 GB (QFN) -> E4M3 with one fp16 scale per 32 is ~8.03 bpw,
  -5% of 0.337 GB = 17 MB per window. Rounding the hyper-connection *activations* to int8/
  q8_1 on every matmul is the bigger lever and the engine already does q8_1 activation
  quantization on the dense products.

Net: keep these out of the ROI math; they are rounding-policy items (Basalt chose them to
quantize *once* from BF16), not bandwidth on our tree.

## 7. Converter path

**Source availability (blocking, decided at audit time):** PAIR1 exists only as community
DeepSeek checkpoints; the packer ingests *pre-quantized* experts (it reorders into router
order via a cosine-1.0 bijection on the router weights and verifies biases bit-exact - note
that reordering is a real converter stage our loader must respect, not an afterthought). No
PAIR1 quantizer is public, and no PAIR1 pack exists for QFN or Qwen4. Therefore:

- **Path A (recommended if ever built): EXL3 checkpoint -> engine pack.** Published
  ExLlamaV3 checkpoints exist for *both* QFN and Qwen4 with one branch per bitrate; the blob
  is the checkpoint's trellis words plus six fp16 `suh`/`svh` vectors per matrix, tiles
  reordered by output. A converter is ~500-900 lines of Python (the Basalt `exl3.py` is an
  8.9 KB reference of exactly this shape) emitting our pack section + a v8-style per-expert
  layout table. Quality is measurable the same week from the checkpoint's own bitrate
  ladder.
- **Path B: write a PAIR1 quantizer.** Viterbi-style pair-trellis search per expert with a
  KLD-budgeted per-expert rate allocator over the v8 table. Multi-week, owns a research
  problem (rate allocation across 12k-24k experts under a shared KLD budget), and duplicates
  a community artifact that may simply *appear* for these models. Do not start it.
- **Engine work either way:** new expert type ids in the grouped-expert dispatch; a loader
  that takes per-expert `(type, offset, blob_bytes)` (our layout table is per-layer-uniform
  today); a Wave32 decode kernel (section 8); a CPU-side reference decoder (the parity
  oracle *and* the RAM-pool path); the prompt path dequantizes W once to fp16 into the
  existing FP16 expert path; graph capture; `expert_profile`/placement assumes uniform
  strides in places and needs the same audit Basalt hit (their peer mode is refused for v8
  because peer kernels take uniform per-layer strides).

## 8. Wave32 VALU micro-design (gfx1151)

### 8.1 Instruction evidence (probes run on the engine's own ROCm 7.14 install, device-only compiles, negative-control by absence)

- `__byte_perm` compiles to **`v_perm_b32`** on gfx1151 with this toolchain (already used by
  the in-tree IQ3 dequant). **`v_permb32` is not exposed** in this clang: `__permb` is
  undeclared and `__builtin_amdgcn_permb` does not exist (the compiler's own suggestion is
  `__builtin_amdgcn_perm` -> `v_perm_b32`). The design must treat `v_perm_b32` (3-source,
  4-byte shuffle) as the byte-permute primitive; 8-byte-window tricks need two of them.
- `__hfma2` compiles to **`v_pk_fma_f16`** (packed dual-fp16 FMA at full VALU rate). ✓
- Unaligned bitfield extraction lowers to `v_lshlrev_b32` / `v_and_b32` sequences - cheap
  VALU, no LDS round-trip.

### 8.2 Kernel shape (T=1..4 routed-expert GEMV, one wave per (row-slice, K-slice))

Per token, rotate the layer input once: `xhat = FWHT_128(x)` per 128-block (2560 values ->
5 KB LDS as f16 `hi/lo` pairs; fuse into the existing pre-norm/hc kernel to avoid a launch).
*This is where the gfx1151 F32->F16 tie-rounding trap bites*: values arriving at the f16
conversion come off adders; scope the register-move fix (`v_mov_b32` barrier) to the FWHT
epilogue and pin the CPU oracle's rounding in the parity test (see the quant-parity skill).

Weights stream: each lane reads 16 B of code stream per iteration (`global_load_dwordx4`).
A 16x16 tile at rate `n` holds `4n` words = `n` bytes per lane; rate changes change only the
trip count, not the code path (per-expert types dispatch on a function-pointer table).
Per pair (`n/8` bits, 3..8): one shift + mask (and one `v_perm_b32` when the pair straddles
a word boundary) -> pair code; the pair decode is pure integer: a few multiply-add steps on
(trellis state, code) produce two fp16 values packed in one b32 (the "LUT-free bit-arithmetic
codebook"), then **one `v_pk_fma_f16`** against `xhat` f16x2 from LDS into an f32 (or
f16x2 + periodic widen) accumulator. `suh`/`svh` fp16 scale vectors (6 per expert, a few KB)
stage in LDS beside `xhat`. Trellis next-state is carried in 1-2 registers per lane.

Budget check at QFN geometry (2.359 B routed weights/token): ~4.5 VALU lane-ops per pair
(~2.25/weight) -> ~5.3 G lane-ops/token; at 60 tok/s that is ~0.32 T lane-ops/s against a
~6.7 T lane-ops/s ceiling (40 CU x 4 SIMD x 32 lanes x ~1.3 GHz assumed GPU clock) -
**~5% of VALU**. The kernel binds LPDDR5X first as long as decode stays under ~20 ops per
weight; the risk is not throughput but *latency*: if the PAIR1 chain is serial along K, a
lane must retire ~8-pair chains (per tile row) back-to-back - the spike in section 9 exists
to measure exactly this.

### 8.3 Register / LDS / spill budget

- Register target ≤ 64 VGPR/lane with `__launch_bounds__(256, 4)`-class occupancy, matching
  the existing grouped-expert decode family; hot state is ~4-6 code registers + 4
  accumulators + 2 chain/scale registers + addressing - comfortably inside, *if* rows-per-
  lane R stays 1 (R=2 at 4.0 bpw is the pressure case - benchmark both).
- LDS ~7-8 KB/block (xhat f16 5 KB + scales + tail skip buffers): no occupancy cost.
- Spill gate: live production engine is 2545 kernels / **35 non-zero spills** today, equal to
  the committed U3 baseline - the new kernels enter through the established per-kernel
  spill-capture diff gate (0 new/grown spills) as always.
- Occupancy sanity: at 64 VGPR and ≥4 blocks/SM-wave-slots, the wave32 GEMV keeps ≥8 waves
  per SIMD, enough to cover LPDDR5X latency in the same regime the current q4k expert
  kernels live in.

## 9. Recommendation and the three cheap gates before any kernel build

**Defer the build.** Commit kernel-build wall-clock only if gates 1-3 come back green; each
is under a day and none needs a trellis kernel:

1. **Byte census on the box.** One exclusive-lane run with the engine's decode-timing probes:
   per-window bytes for routed/dense/head/KV on both files, accepted-tokens/window included.
   Kills every "a=" and "GB/token" assumption in section 4 and settles whether decode is
   67-80% (QFN) or 39-48% (Qwen4) of the bus. (The rival engine's 66 tok/s at 131k says a
   lot of QFN's gap to the bus is engine efficiency, not format.)
2. **Rate ladder on the house ruler.** `tools/quant_quality.py` runs for QFN at the ggml
   points we already own (Q4_K_XL, IQ4_XS, IQ3_S) and Qwen4 (IQ3_XXS, GSQ-RCO) -> the local
   KLD-vs-bpw curve. The trellis case *is* the vertical gap between this curve and the
   EXL3/STQ points in section 3; if the gap is < ~0.4 bpw, close the card permanently.
3. **One-day Wave32 tile-decode spike.** Decode one EXL3-3.18 QFN expert blob to an fp32
   oracle in a standalone jig (no engine, compile-and-run on the bench lane): proves the
   serial-chain latency story, the tie-rounding fix, and ≥85% of the q4k kernel's achieved
   bandwidth, with a negative control per the falsifiable-verification skill. GO only if it
   also holds a v8-shaped per-expert type table at ≤64 VGPR with 0 new spills.

If (and only if) a community STQ pack for QFN or Qwen4 appears, Path A's checkpoint
limitation disappears and the mixed-rate v8 story deserves a fresh card with this document's
measurements as its baseline.

## Appendix A - inventory and probe receipts (2026-12-18)

- Inventory: GGUF-header walk over the loaded `qwen4exp` files using the repo's
  `tools/gguf_reader` block-geometry table; per-token routed bytes = sum over layers of
  (layer routed bytes / experts_per_layer) x topk; weights likewise on element counts.
  QFN check: routed total 75.445 GB / 48 layers / 512 experts, per-expert 1.64 M elements
  1.02 MB; per-token 1.5043 GB at 2.359 B weights (5.101 bpw) - matches the per-file
  "1.50 GB per token" figure in the quantization doc to 0.3%.
  Qwen4: 40 layers / 256 experts, per-expert 1.05 M elements, per-token 0.4430 GB at
  1.007 B weights (3.521 bpw).
- ISA probes (device-only, `--offload-arch=gfx1151`, engine toolchain): `__byte_perm` ->
  `v_perm_b32` + `v_lshlrev_b32`/`v_and_b32` (+`v_or3_b32`); `__hfma2` -> `v_pk_fma_f16`;
  `__permb` / `__builtin_amdgcn_permb` -> compile error (not exposed); compiler hint names
  `__builtin_amdgcn_perm`. Scripts live in the audit scratch dir
  (`stq_inv2.py`, `stq-audit-probe.cu`, `probe.s`).
- Spill snapshot of the served engine binary: `kernels 2545, spill_nonzero 35` (jig:
  `u3_spillcount.py capture`), equal to the committed U3 gate baseline.
- External figures quoted with their source names: wikitext-KLD pack tables from the Basalt
  precision pages (DeepSeek-V4.1-Flash STQ rows, Flash-Next EXL3 rows, Qwen4-35B-A3B rows);
  in-house tok/s/KL from the v0.4.2 shootout JSON, the v0.4.6 MTP note, the v0.4.8 ABBA
  note, and the quantization doc's R9700 measurements. Rulers are not mixed inside a single
  table.
