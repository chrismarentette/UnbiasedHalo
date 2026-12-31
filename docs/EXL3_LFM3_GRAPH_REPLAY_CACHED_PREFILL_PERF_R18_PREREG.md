# FROZEN PREREG — UnbiasedHalo `9b5e16` [exl3-lfm3-graph-replay-cached-prefill-perf-r18]

Status: **FROZEN PREREG + prep landed on node3 (light edits + host-only python/unit/prevalidate checks +
node3 compile-only `hipcc -fsyntax-only` on the `.cu` probe + cheap host-only S1 planted-macro rc1 smoke;
NO heavy g++/hipcc prebuild compile on node3, NO node2/GPU/heavy compile, NO real weights/downloads, NO
external clone, NO merge/done); node2 BUILD-slot full_compile prevalidation + clean MEASURE gate NOT RUN.**
**AMENDMENT 1 (card 9b5e16 rework, §7): measure mode is split into 8 repeat-window chunks (`k/8`, k=0..7,
8 repeats each, ~237s <=4min) with aggregate verify preserving all 64 graph+cached parity rounds and all
thresholds unchanged; probe supports `--repeat-window k/8`; new measure-only split script
`tools/exl3_lfm3_graph_replay_cached_prefill_perf_r18_chunk.py`; S2 9874792f is historical/quarantined
and a fresh node2 S2 build is required after cold review (source changed).**
Branch `feat/9b5e16-lfm3-graph-replay-cached-prefill-perf-r18` off UH main `a088f33ee`; worktree
`/home/ctmar/work/wt/unbiased-halo/9b5e16-lfm3-graph-replay-cached-prefill-perf-r18`; scratch
`/home/ctmar/scratch/unbiased-halo/9b5e16-lfm3-graph-replay-cached-prefill-perf-r18`. No `.codegraph/` in this
repo (targeted `rg`/reads only; flagged in handoff).

Card: **Track B depth — R18 LONG-CONTEXT BATCH-PROMPT MULTI-REPEAT cached dense EXL3 prefill graph replay clean perf/parity
MEASURE harness on the existing W1/LFM3 `lfm3_q4.exl3pack`** (extends the merged R13 BATCH-PROMPT MULTI-REPEAT
and R14 LONG-CONTEXT BATCH-PROMPT arms to a **long-context batch-prompt multi-repeat family**: four distinct
frozen 5-token base families A `[597,5205,302,3980,355]`,
B `[355,3980,302,5205,597]`, C `[5205,302,355,597,3980]`, D `[3980,597,355,302,5205]`, each modulo-cycled to
its own frozen LONG-CONTEXT length in `[256,512,1024,2048]`, `prompt_count=4`, `total_prompt_tokens=3840`,
`prefill_repeats=64` (multi-repeat; 245760 timed tokens total); no prompt is a prefix of another and distinct prompt families
must produce distinct overlapping output rows (no conflation) for eager, graph replay, cached, and cached graph
replay; a `multi_repeat_parity` gate requires bitwise parity across ALL 64 repeats for both graph and cached graph; adds `batch_prompt_layout_refused` + `batch_prompt_parity_mismatch_refused` + `multi_repeat_parity_mismatch_refused` runtime negctls => 28
runtime negctls and `SKIP_BATCH_PROMPT_GUARD` + `SKIP_BATCH_PROMPT_PARITY` + `SKIP_MULTI_REPEAT_PARITY` planted macros => 16 planted
macros; quality-neutral, exact-equivalent; NO downloads, NO quant/precision change): frozen batch-prompt
family prompts, `prefill_repeats=64`, `replay_repeats=64`, capture-safe scheduled device blobs,
eager vs graph replay outputs BITWISE equal for all prompts/matrices at their per-prompt lengths (repeat bitwise across all prefill_repeats rounds), cached
dense FP16 prefill arm (materialize all selected matrices ONCE, per-forward GEMM-only with zero per-forward
dequant) outputs BITWISE equal to eager + repeat bitwise, cached GEMM-only graph replay outputs BITWISE equal
to cached + repeat bitwise, node budget guard (4096-node safe cap / ROCm 7.14.1 8192-node hang guard) on BOTH
graphs (batch-prompt single batched GEMM step per matrix: planned nodes eager `4*M`, cached `M`; real W1 M=143 => 572/143 nodes), timed eager/graph and cached/cached-graph prefill tok/s over the batched-prompt prompt batch (single contiguous 3840-token batch) (all
speedups >= 0.95: graph/eager, cached-graph/cached, cached/eager), unchanged 30685a numeric token/logit
parity `<= 1e-3` embedded, fail-closed negctls (28 runtime + 16 planted rc1 + 4 parity planted rc1), switches
852/docs PASS, forged upstream refs cited, clean MEASURE isolation boundary + >=20% GPU floor, frozen PREREG
+ node3 S1 prevalidation receipt `ok=true` with planted-macro rc1 smoke + node2 compile jobs reported for
pack-queue (source head `a088f33ee...`; amendment 1 repeat-window chunked measure mode).

## 1. Frozen source identity (one row per file; checked non-tautologically by tool/tests)

| File | sha256 |
|---|---|
| `tools/exl3_lfm3_graph_replay_cached_prefill_perf_r18.py` | `a0a9a55d22eef102955cbbb4d14d7aaf99ad68935232cddf6089198884d10b0b` |
| `tools/exl3_lfm3_graph_replay_cached_prefill_perf_r18_probe.cu` | `dc38ce7a646e4a991243a89232ef05525ff645e5132ac698403dd671e14ebe58` |
| `tools/exl3_lfm3_graph_replay_cached_prefill_perf_r18_phase.py` | `5d174c574685fec75f8268145cdc716f27f9ec91a134c6e195fbea10c739ea66` |
| `tools/exl3_lfm3_graph_replay_cached_prefill_perf_r18_prereg.py` | `8a62ac7f6a96a08c6cd7e014ef10d617ad0e6ec485e3b36e19cd37918a3df5cf` |
| `tools/exl3_lfm3_graph_replay_cached_prefill_perf_r18_prevalidate.py` | `298f74a8acd00262f3c13bed65f2961e93b1065fdc1a9e78a2864219533769f6` |
| `tools/exl3_lfm3_graph_replay_cached_prefill_perf_r18_chunk.py` | `6a55a3fa4f47870505b5b9aa2727b1de2bfbe08a8ab70012a4a58e50153fa6d8` |
| `tools/test_exl3_lfm3_graph_replay_cached_prefill_perf_r18.py` | `4c25b8f1ccd3dcd2e08d63fa27d1b1762869272347116a0e24e1c4ed7e288ad2` |
| `docs/EXL3_LFM3_PREFILL_GRAPH_REPLAY_PREREG.md` | `be9c95cf123ce580b049ab8a8a67c2c4240a317869ba3948476b6ddbcfe3743d` |
| `include/strata/core/hip_graph_guard.hpp` | `8a08f0684ee42712847b29685e9397f8a1fbc3f75555c1f4d08cb60d9dd13e0c` |
| `include/strata/prefill/exl3_prompt_graph.hpp` | `00466835c6a17f070e6e8f88001fb452fc763d20c2334245f3f9daf22205f79b` |
| `include/strata/prefill/exl3_dense_dispatch.hpp` | `f7b00168bcdb96eee0e91b7697530b2d8c9760866aad1b6b5ea5e11f2d4da70a` |
| `include/strata/prefill/exl3_integration.hpp` | `46d1365c5ca6af470e49074a9da6bc95fe683dcc478f4da203f7c67b91fdba53` |
| `include/strata/kernels/exl3_dense_dequant_f16.hpp` | `9fcfb27401db1df12dd34a1e3f750fefdfa5276be657b27ac900251ee08f5e38` |
| `src/prefill/exl3_dense_dispatch.cpp` | `1be563e5d11e746e15f347d63ea236910431ef1d58fde4164ca0215e699d867b` |
| `src/prefill/exl3_integration.cpp` | `137d4c684c3ad55b1b452db627856937ab20d9c67223606e60a23549be2cb2c7` |
| `src/prefill/exl3_prompt.cpp` | `3964b11540780b72dd5b1b36733ba20346e993a295c8acf3623ae9ecba0fbf77` |
| `src/core/exl3_loader.cpp` | `7bd7e04dd8d9c3f7ea60278bbe8d44ff036bb64551a862349114855f09e94acd` |
| `src/core/exl3_pack.cpp` | `c18dc9c6c87e0a6e1700b217e32e2703f37f91d63b97e9eff5cee0b66a03712e` |
| `src/kernels/exl3_dense_dequant_f16.cu` | `99ef3b05625bd924abc9fa77ef87888816853931de2254de64438a850e55464f` |
| `src/kernels/exl3_wave32.cu` | `2e97f7491f522c6c9f140297ce9772d38df2d7c28acd792cbfd1d09418ac4511` |
| `tools/exl3_lfm3_realprefill.py` | `c2f0b75a943d97643cf8ec951ed97191b31871d8435ac21ae1d3cf7ac0756078` |
| `tools/exl3_lfm3_realprefill_probe.cpp` | `9aa13ec179ef971e349bb829b3af7d52ed54f2f98d6eb2543eccfa327cb744a9` |
| `tools/exl3_lfm3_realprefill_perf_parity_probe.cpp` | `64bff3aec01db40feed333f8c6bd2252b9ed43ff99255208c307d8c8757e6804` |
| `docs/EXL3_LFM3_REALPREFILL_PARITY_PREREG.md` | `6d0521ff8e4131b5cda08f12fe3b332b3602a6d7403c92190c395a03d7e821a8` |
| `docs/EXL3_LFM3_REALPREFILL_PERF_PREREG.md` | `bbfd336dd476f42060c8b72fa4b2fd004596581c6ed6c4d21251de4950928036` |



PREREG sha256 is bound as gate receipt `prereg_sha256` (and `prevalidation.prereg_sha256`), checked against the
live PREREG file; PREREG does not hash itself. No product/quant/precision code or switch changes: only new
harness tools/probe + this doc; the merged graph guards (`hip_graph_guard.hpp`, `exl3_prompt_graph.hpp`), dense
dispatch/integration seam, Wave32 dequant, the unchanged `30685a` `tools/exl3_lfm3_realprefill.py` numeric parity
tool and the merged `45513a` `tools/exl3_lfm3_realprefill_perf_parity_probe.cpp` parity probe (read-only
precomputed CPU w16 cache, parallel setup; compiled by the driver `build` phase) are consumed read-only. The
cached dense FP16 prefill arm adapts the repo's existing `f2aff8` cheap-first cache design (materialize dense FP16
weights once, zero per-forward dequant; see `docs/EXL3_DENSE_DECODE_REMEDIATION_PREREG.md`) to the prefill fixture;
the cache is device-memory only in this probe (no disk cache, no weights changed).

## 2. Frozen fixed prompt / batch-prompt family selection / harness design

- **Fixed prompt family (numeric parity, unchanged 30685a):** text `"The capital of France is"`, ids
  `[597, 5205, 302, 3980, 355]`, sha256 of `json.dumps(ids)` =
  `7e0951f683c19a0c7c48ad17b6263833b2081a4be1e61e53086ccbb1878ab3e5`.
- **Frozen batch-prompt family:** four distinct frozen 5-token base families (A canonical, B reversed,
  C/D distinct rotations/permutations; each modulo-cycled to its own prompt length):

| Base family | Base ids | Base sha256 (json.dumps of ids) |
|---|---|---|
| A | `[597,5205,302,3980,355]` | `7e0951f683c19a0c7c48ad17b6263833b2081a4be1e61e53086ccbb1878ab3e5` |
| B | `[355,3980,302,5205,597]` | `3014af099a1521ff1b5e763800a0c8cbf82f50e2dca98f1fdcd6a551739d7ccc` |
| C | `[5205,302,355,597,3980]` | `d1957a7362b135fb2d3c8c6aab3c42ad1b819b8decf1b996f32d9569e745e332` |
| D | `[3980,597,355,302,5205]` | `9c42d6ba6d6f2d9a10156142d5f1370413322e199a5dc441e46fd7c059eea078` |

  Each prompt `i` is base family `i` modulo-cycled to its own frozen length:

| Prompt | Length | Base family | Full-prompt sha256 (json.dumps of ids) |
|---|---|---|---|
| prompt_0 | 256 | A | `8b9208a1f7b5b7802749fbc8d6879883d6ac253566c8a1bf412c94cabb7935be` |
| prompt_1 | 512 | B | `b859274c5c5bf389db407715013829751391858f6af686f7bfbfa68f867cf712` |
| prompt_2 | 1024 | C | `e4a3f1274d0ed43d636e12417f56242f3c4e5c4a443d4353c4f56036da750d85` |
| prompt_3 | 2048 | D | `98a799556373e385281f47dd251e50eaf2cdb5655c509e7f28a147d5551f2621` |

  Combined prompts sha256 (`json.dumps(PERF_PROMPTS)`) = `dd177d2e1b0373c8807a7b8ca5de036a5e82c04189c9621d06fdb41bdbbae870`.
  `PROMPT_COUNT=4`, `PROMPT_LENGTHS=[256,512,1024,2048]`, `BATCH_PROMPT_BASE_IDS` = A/B/C/D above,
  `BATCH_PROMPT_BASE_SHA256S` = the four base shas above, `TOTAL_PROMPT_TOKENS=3840`, `PREFILL_REPEATS=64`,
  `REPLAY_REPEATS=64`; `TOTAL_TOKENS = 3840 * 64 = 245760`. Every prompt `i` must equal the frozen base family `i`
  modulo-cycled to length `i` (`prompt_i[j] = base_i[j%5]`), the four base families must be distinct, and NO
  prompt may be a prefix of another (no prefix sharing / no nesting; fail-closed
  `batch_prompt_layout_refused`). Selection manifest `version 1` + `prompt_count 4` +
  `prompt_lengths 256 512 1024 2048` + `batch_prompt_family 1` + `batch_prompt_layout 1` + `batch_prompt_offsets 0 256 768 1792 3840` + `batch_prompt_base_shas <4 hex>` +
  `prefill_repeats 64` + `replay_repeats 64` + 4 ordered `prompt <ids>` lines + ordered `matrix <name>` rows.
  Prompts must be exactly 4, lengths must equal the frozen table in order, each length must equal the
  prompt's token count, valid token ids, pairwise distinct (fail-closed `bad_prompt_length_refused` /
  `duplicate_prompt_refused` / `wrong_prompt_count_refused`).
- **Batch-prompt layout / single batched GEMM:** the four frozen prompt slices are laid out contiguously
  in ONE batched prompt of `total_prompt_tokens=3840` tokens at frozen offsets `[0,256,768,1792,3840]`
  (`batch_prompt_layout=1`, contiguous no-gap/no-overlap cumulative layout, exact concatenation of the
  four frozen prompts; fail-closed `batch_prompt_layout_refused`). Every eager/cached forward executes
  ONE dequant-once hook + ONE batched FP16 `hipblasGemmEx` over the full `T_total=3840`-row batch per
  matrix (instead of one GEMM per prompt), so hook counts are `M` per forward, eager capture planned
  nodes `4*M`, cached capture planned nodes `M`.
- **Canonical pack (NO downloads, read-only):** on node2 the existing W1
  `/home/ctmar/scratch/unbiased-halo/5d640a-path-a-prep/node2-gate/lfm3_q4.exl3pack` (143 expected LFM3 dense
  EXL3 matrices); on node3 prevalidation the deterministic synthetic LFM3 fixture from
  `exl3_lfm3_realprefill.build_fixture_pack()` (13 canonical dense matrices, no real weights). Expected matrix
  list is computed fail-closed from the pack's embedded LFM3 graph (`expected_matrices`); all `k2` must be even
  (half-step refused); no quant/weight change.
- **Host prepare zone (outside capture):** load canonical pack + selection; resolve every selected dense matrix
  layout; parallel host blob read (`std::thread`, `hardware_concurrency()` capped at 32; records `setup_s`,
  `threads`, `host_pack_load_s`); allocate and H2D-copy every matrix blob into its scheduled device blob
  (`scheduled_blobs_resolved == M`, exact `blob_bytes`; `scheduled_blob_bytes`/`scheduled_blob_max_bytes`
  recorded); allocate stable device input/output/scratch buffers (`d_x` sized `total_prompt_tokens*sum(k)`, `d_y`
  sized `total_prompt_tokens*sum(n)`, shared `d_w16`/inner/f32 scratch; per-prompt slices at cumulative
  prefix offsets with GEMM `M` = that prompt's length) and fixed FP16 activations derived deterministically
  from each frozen prompt's ids. All pointers are resolved BEFORE `hipStreamBeginCapture`
  and stay stable for every replay.
- **Capture-safe hooks (eager graph):** the exact dense-EXL3 prefill projection hook sequence — dequant-once
  Wave32 device hook (`device_dequant_hook`, 3 kernel nodes: inner reconstruct + left/right Hadamard finish) then
  FP16 `hipblasGemmEx` (FP32 accumulation, 1 node) — executed only as device work on the captured stream over
  pre-resolved pointers, for all `P=4` prompts × `M` matrices. Host-only operations (allocation, sync, loader
  resolution/dynamic load, host H2D/D2H copy) are forbidden inside capture by `plan_exl3_graph_zone()` with
  `allowed_inside_capture == kCaptureOpNone` (default rules); any forbidden bit fails closed naming the exact
  operation and instructing it to move to the host prepare zone.
- **Eager path:** the multi-prompt projection sequence (for each prompt, all selected matrices) runs twice into
  the eager output buffer (bitwise repeat); host hook counters advance exactly `2*P*M` dequant + `2*P*M` GEMM
  across the two parity passes. Timed eager prefill then runs `prefill_repeats` full batch-prompt prompt
  forwards (warm-up untimed), advancing exactly `M*prefill_repeats` dequant + batched GEMM.
- **Eager graph path (multi-repeat parity):** identical multi-prompt hook sequence captured into a `hipGraph`
  (`hipStreamBeginCapture` / `hipStreamEndCapture`, thread-local mode), actual captured node count via
  `hipGraphGetNodes`, checked against the 4096-node safe cap / 8192-node hang guard
  (`validate_exl3_captured_nodes`; error text names the `8192-node hang guard`), instantiated
  (`hipGraphInstantiateWithFlags`), pointer stability verified against the captured pointer snapshot, then
  replayed: first replay must be BITWISE equal to eager across all prompts/matrices (`memcmp` on all
  `total_prompt_tokens*sum(n)` FP32 outputs; `max_rel <= 2e-2` also recorded, expected 0), all `prefill_repeats=64`
  multi-repeat rounds must be bitwise equal (incremental round predicate + final all-rounds predicate; fail-closed
  `multi_repeat_parity_mismatch_refused`, planted `SKIP_MULTI_REPEAT_PARITY`), and `replay_repeats=64` replays must
  be bitwise identical. Host hook counters advance exactly `M` dequant + `M` batched GEMM during capture and **0**
  during parity replays and **0** during timed replay (`replay_dequant_calls == 0`, `replay_gemm_calls == 0`).
- **Batch-prompt distinctness parity (batch-prompt layout gate):** for every selected matrix and every prompt
  pair `pi < pj`, the overlapping output rows (first `min(len_i, len_j)` tokens) of the two distinct prompt
  families must DIFFER bitwise (identical outputs would indicate prompt conflation / wrong per-prompt
  activations); enforced for eager pass 1, eager graph replay, cached pass 1, and cached graph replay via
  `batch_prompt_distinct_equal` (`memcmp != 0`, fail-closed `batch_prompt_parity_mismatch_refused`; planted
  `SKIP_BATCH_PROMPT_PARITY`).
- **Cached dense EXL3 prefill arm:** every selected dense matrix is materialized ONCE in the host prepare zone
  into its own dense FP16 device weight buffer (`cache_bytes_total = sum(k*n*2)`; `materialize_dequant_calls ==
  M`); per cached forward runs ONLY the FP16 `hipblasGemmEx` hook over the cached weights for all `P` prompts
  (`cached_dequant_calls == 0`, `cached_gemm_calls == M*prefill_repeats`). Cached parity passes run twice and
  must be BITWISE equal to each other and BITWISE equal to the eager outputs across all prompts
  (`eager_vs_cached_bitwise`, `cache_repeat_bitwise`, `cached_max_rel == 0.0`, finite).
- **Cached dense prefill graph path:** a second `hipGraph` captures the cached GEMM-only multi-prompt hook
  sequence over the pre-resolved cached FP16 weight pointers (request `dequant_nodes_per_expert=0,
  gemm_nodes_per_expert=1`, `n_steps = M` => `planned_nodes == M`, 1 batched-GEMM node per matrix), checked
  against the same 4096/8192 node guard, instantiated, cached pointer stability verified; first cached replay
  must be BITWISE equal to cached eager, all `prefill_repeats=64` multi-repeat rounds bitwise equal (incremental +
  final all-rounds predicate), and `replay_repeats=64` replays bitwise identical; capture counters
  advance `0` dequant + `M` batched-GEMM and replays advance **0/0** host hooks.
- **Throughput MEASURE:** tokens = `TOTAL_PROMPT_TOKENS * prefill_repeats = 3840 * 64 = 245760`.
  Timed eager prefill and timed eager graph replay plus timed cached prefill and timed cached graph replay each
  preceded by one untimed warm-up; wall times with stream sync; `eager_tok_s`, `graph_replay_tok_s`,
  `cached_tok_s`, `cached_graph_replay_tok_s` finite positive; `speedup = graph_replay_tok_s/eager_tok_s`,
  `cached_speedup = cached_graph_replay_tok_s/cached_tok_s`, `cache_vs_eager = cached_tok_s/eager_tok_s`;
  load/setup separated from measured throughput.
- **Node budget plan:** eager graph request `n_steps = M` => `planned_nodes == 4*M`; cached request =>
  `planned_nodes == M`; `kHipGraphMaxNodes == 4096`, chunk target `3072`; every planned chunk <= 4096 and
  both actual captured node counts <= 4096 fail-closed (real W1 M=143, P=4 => 572 eager / 143 cached <= 4096).
- **Pass class:** **MEASURE** (clean/exclusive node2 window; `throughput_claims: true`; sustained >=20% GPU
  floor enforced on the isolated `measure` gpu_gate receipt; isolation/PSI/MemAvail/elapsed recorded).

## 3. Frozen numeric / invariant gates (NEVER relaxed; fix lands in code)

- **Batch-prompt family/layout + distinctness parity:** `prompt_count == 4`, `prompt_lengths == [256,512,1024,2048]`,
  `batch_prompt_family == true`, `batch_prompt_layout == true`, `batch_prompt_offsets == [0,256,768,1792,3840]`, `batch_prompt_base_ids` == frozen A/B/C/D, `batch_prompt_base_sha256s` ==
  frozen base shas, `batch_prompt_distinct == true`, `no_prefix_sharing == true`, every prompt equals its
  frozen base family modulo-cycled to its length (`batch_prompt.batch_prompt_layout == true`, `batch_prompt.batch_prompt_family == true`,
  `batch_prompt.no_prefix_sharing == true`, `batch_prompt.prompt_count == 4`,
  `batch_prompt.base_family_count == 4`, `batch_prompt.base_sha256s` == frozen shas); distinct prompt output
  rows DIFFER bitwise across distinct families for eager/graph/cached/cached-graph
  (`batch_prompt.ok`, `batch_prompt_distinct`, `eager_batch_prompt_distinct`, `graph_batch_prompt_distinct`,
  `cached_batch_prompt_distinct`, `cached_graph_batch_prompt_distinct` all true).
- **Eager graph capture/replay bitwise parity (all prompts):** `graph.eager_vs_replay_bitwise == true`,
  `graph.replay_repeat_bitwise == true`, `graph.eager_repeat_bitwise == true`,
  `graph.parity.repeat_bitwise == true`, `graph.parity.prompt_count == 4`,
  `graph.parity.prompt_lengths == [256,512,1024,2048]`, `graph.parity.tokens == 3840`,
  `graph.parity.total_tokens == 3840`; eager vs replay `max_rel <= 2e-2` (falsy-zero safe, expected `0.0`) and
  all outputs finite at the 4 batch-prompt frozen prompts; `graph.multi_repeat_parity == true`,
  `graph.multi_repeat_rounds == 64`.
- **Cached dense parity + cached graph parity:** `cached.ok == true`, `cached.materialize_dequant_calls == M`,
  `cached.cache_materialize_ok == true`, `cached.eager_vs_cached_bitwise == true`,
  `cached.cache_repeat_bitwise == true`, `cached.cached_eager_repeat_bitwise == true`,
  `cached.cached_max_rel <= 2e-2` (expected 0.0), `cached.cached_finite == true`,
  `cached.cached_graph_vs_cached_bitwise == true`, `cached.cached_replay_repeat_bitwise == true`,
  `cached.cached_replay_finite == true`, `cached.cached_replay_max_rel <= 2e-2`, `cached.multi_repeat_parity == true`,
  `cached.multi_repeat_rounds == 64`; cached hooks
  `materialize_dequant_calls == M`, `cached_eager_dequant_calls == 0`,
  `cached_eager_gemm_calls == 2*M`, `capture_dequant_calls == 0`, `capture_gemm_calls == M`,
  `replay_dequant_calls == 0`, `replay_gemm_calls == 0`.
- **Throughput gate (MEASURE, eager graph):** `measure.tokens == 245760`,
  `prompt_lengths == [256,512,1024,2048]`, `total_prompt_tokens == 3840`,
  `prompt_count == 4`, `prefill_repeats == 64`, `eager_s > 0`, `graph_replay_s > 0`, `eager_tok_s > 0`,
  `graph_replay_tok_s > 0` (all finite, tok/s equals tokens/time within 2%), `min_speedup == 0.95`,
  `speedup_ok == true`, `throughput_ok == true`, `graph_replay_tok_s >= 0.95 * eager_tok_s`; measure eager hooks
  `== M*prefill_repeats`, graph-replay hooks `== 0`.
- **Throughput gate (MEASURE, cached/cached-graph and cached vs eager):** `cached.measure.cached_s > 0`,
  `cached_graph_replay_s > 0`, `cached_tok_s > 0`, `cached_graph_replay_tok_s > 0` (finite, tok/s equals
  tokens/time within 2%), `cached_speedup == cached_graph_replay_tok_s/cached_tok_s` (within 2%),
  `min_speedup == 0.95`, `cached_speedup_ok == true`, `cache_not_slower_ok == true`,
  `cached_throughput_ok == true`, `cache_vs_eager > 0`, `cached_tok_s >= 0.95 * eager_tok_s`,
  `cached_graph_replay_tok_s >= 0.95 * cached_tok_s`; measure cached `cached_dequant_calls == 0`,
  `cached_gemm_calls == M*prefill_repeats`, cached-graph-replay `0/0` hooks.
- **Node budget guard (both graphs):** `node_cap == 4096`, `hang_guard_nodes == 8192`,
  `chunk_target == 3072`, eager `planned_nodes == 4*M`, cached `planned_nodes == M`, `1 <= planned_chunks`,
  `M <= captured_nodes <= 4096` for both graphs, `nodes_within_cap == node_guard_ok == true`; planner refuses
  an oversized step with the `8192-node hang guard` diagnostic and `validate_exl3_captured_nodes(4097)` /
  `(8192)` refuse fail-closed.
- **Capture-safe hooks / scheduled blobs / pointer stability:** `capture_safe == true` (both graphs),
  `capture_zone.host_ops_inside_capture == 0`, `capture_zone.capture_ops_refused_all == true`,
  `scheduled_blobs_ok == true`, `setup.prepare_zone_ok == true`, `setup.scheduled_blobs_resolved == M`,
  `pointer_stability_verified == true` (both graphs), hook counters `eager 2*M/2*M`,
  `capture M/M`, `replay 0/0`, `parity.dequant_once == true`, per-matrix-per-pass dequant/gemm == 1.
- **Numeric token/logit parity (unchanged 30685a gate embedded as `numeric_parity`):** `executed == true`;
  both arms finite; `repeat_bitwise == true`; accept = `token_parity == true` OR `logits_rel <= 1e-3`
  (falsy-zero safe); `dequant_calls == gemm_calls == expected_matrices`; `scheduled_rows >= 1`;
  30685a runtime (13) + planted (4 rc=1) negctls all pass; pack sha matches.
- **Clean MEASURE isolation + GPU floor:** one driver-owned isolation boundary wraps the full GPU span
  `parity` + `planted` + `measure` (`phase_scope:"parity_planted_measure"`, `covered_phases` exact 3, `finally`
  exit/HUD restore); `measure` refuses fail-closed unless the driver sets
  `EXL3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R18_ISOLATED=1`; the isolated `measure` gpu_gate receipt MUST show
  `exit_code == 0`, `samples_n >= 1`, `psi_mem_avg10_max <= 5.0`, `mem_available_min_gib >= 2.0`,
  `gpu_busy_pct.mean >= 20.0`, `gpu_active_ratio >= 0.5` (wrapped with `--min-gpu-pct 20.0 --low-util-mean 20.0`)
  and no `LOW_GPU_UTIL` / `NO_GPU_SENSOR` / `LOW_GPU_ACTIVE_RATIO` flags. Outer `driver-all` gpu_gate wrapper is
  non-measured (`outer_gpu_gate_receipt_role:"non_measured_outer_wrapper_build_plus_measure_not_floor_gated"`).
- **Fail-closed negctls (named):**
  - 28 graph-probe runtime cases, each refused inside the probe: `missing_pack`, `truncated_pack`,
    `missing_selection`, `empty_selection`, `duplicate_selection`, `bad_prompt_token`, `missing_matrix`,
    `half_step_refused`, `non_finite_output_rejected`, `short_scheduled_blob`, `missing_scheduled_blob`,
    `capture_zone_host_op_refused`, `pointer_invalidation_refused`, `node_budget_exceeded_refused`,
    `replay_parity_mismatch_refused`, `bad_geometry_dequant`, `bad_prefill_repeats_refused`,
    `bad_prompt_length_refused`, `nonpositive_throughput_refused`, `speedup_regression_refused`,
    `cached_parity_mismatch_refused`, `cache_materialize_counter_refused`,
    `cached_speedup_regression_refused`, `duplicate_prompt_refused`, `wrong_prompt_count_refused`,
    `batch_prompt_layout_refused`, `batch_prompt_parity_mismatch_refused`,
    `multi_repeat_parity_mismatch_refused`.
  - 16 graph-probe planted compile macros (each binary MUST exit **rc=1**):
    `STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R18_ALLOW_CAPTURE_ZONE_HOST_OP`,
    `STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R18_SKIP_POINTER_STABILITY`,
    `STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R18_ALLOW_SHORT_SCHEDULED_BLOB`,
    `STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R18_SKIP_NODE_GUARD`,
    `STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R18_SKIP_REPLAY_BITWISE`,
    `STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R18_SKIP_GRAPH_PARITY`,
    `STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R18_SKIP_SPEEDUP_GATE`,
    `STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R18_SKIP_THROUGHPUT_POSITIVE`,
    `STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R18_SKIP_CACHED_PARITY`,
    `STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R18_SKIP_CACHE_MATERIALIZE_COUNTERS`,
    `STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R18_SKIP_CACHED_SPEEDUP_GATE`,
    `STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R18_SKIP_MIXED_PROMPT_PARITY`,
    `STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R18_SKIP_MIXED_LENGTH_GUARD`,
    `STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R18_SKIP_BATCH_PROMPT_GUARD`,
    `STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R18_SKIP_BATCH_PROMPT_PARITY`,
    `STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R18_SKIP_MULTI_REPEAT_PARITY`.
  - plus the 4 unchanged `30685a` parity planted binaries, each **rc=1**.
  - Node3 S1 cheap literal planted-macro rc1 smoke: each `-D<macro>` tiny host-only macro-smoke binary (whose
    `#if defined(...)` guard chain is source-checked to match the probe's `--negctl-smoke` block) MUST exit
    rc=1; normal smoke MUST exit rc=0 (recorded `planted_macro_rc1_smoke` in prevalidation; NO heavy node3
    prebuild compile).
- **Switches / docs:** `python3 tools/check_switches.py .` PASS **852 registered == 852 literal reads, ceiling
  852, zero new env switches** (probe/benchmark CLI/env-free tooling outside include/src/frontend); doc citations
  PASS.
- **Pinned single-kit SDK + node3 compile-only hipcc + parallel setup_s/threads:** single resolved SDK root
  (`ROCM_PATH` then `HIPCC` kit then pinned `/home/ctmar/rocm/install`; no `/opt/rocm` literals), recording
  `sdk_root`, `hipcc`, `hipcc_version`, `link_flags`; no SDK mixing. Node3 compile-only `hipcc -fsyntax-only`
  pass via `hipcc-prep-check.py --machine ""` records `hipcc_compile_only` + `sdk_fields` + runtime-resolved
  libhipblas negctl; parallel setup `setup_s > 0`/`threads >= 1`.
- **Node3 cheap S1 + node2 pack-queue compile jobs:** node3 does NOT run heavy g++/hipcc prebuild compiles.
  S1 receipt records `source_head` (`a088f33ee`), `compile_jobs` list (`id`, `n_tu`, `est_wall_s`,
  `s1_receipt`, `cmd`, `cwd`, `source_head`) for the node2 pack-queue full_compile BUILD job (21 binaries:
  graph probe + 16 planted, parity probe + 4 planted) plus `s2_build_data` (`n_tu`, `est_wall_s`,
  `build_cmd`, `s1_receipt`). Node3 S1 receipt is `ok:true`, `compile_mode:"lightweight_node3_prevalidation"`,
  `admission_ready:false`; it is sha-bound and copied to
  `~/scratch/unbiased-halo/9b5e16-lfm3-graph-replay-cached-prefill-perf-r18/prevalidation/<tool_sha>.json` +
  `~/house/receipts/prevalidation/<tool_sha>.json` (+ synced node2 paths by manager for node2 step-1).
  Node2 role `--prevalidate` validates that sha-bound node3 S1 receipt (`host=="node3"`, `ok`, `prereg_sha256`,
  tool/probe/phase/driver/prevalidate/test shas, `compile_jobs`, 16/16 planted-macro rc1 + normal rc0,
  `hipcc_compile_only`, `sdk_fields`, `parallel_setup`) AND node2 build outputs (`build_phase.json`: ok=true,
  21 binaries rc0 with on-disk sha256 match, compile_s/prebuild_s/compile_cmd/jobs/sdk fields), plus running-node
  `hipcc_compile_only`/sdk fields/unit tests/switches/docs. Phase `measure` re-hashes `--pack` and refuses on
  `pack_sha256` mismatch.

## 4. Upstream / forged-path comparison (design source, attribution, license)

Standing principle (roadmap `docs/ROADMAP-v0.6.0.md`): for a proven gap, first adapt the proven
upstream/community implementation on this hardware rather than reinventing. **No external source was copied or
downloaded into this tree; no network fetch / clone was performed** (PA GO required before any external
download). Attribution/license headers are carried in the new probe file header.

| Source (project / file) | Pinned commit | License | Design elements | How adapted here |
|---|---|---|---|---|
| `vcruz305/exllamav3-amd` `README.strix-halo.md` (watermark `e00ee9e2a`, recorded in `~/house/jigs/state/upstream-watermarks.json`) | `e00ee9e2a` | MIT (per `~/house/deploy/upstreams.yaml`; attribution required) | gfx1151 EXL3 dense projection path + device-resident weight blobs / pre-staged dequant path | Harness models the dense-EXL3 batch-prompt family prefill projection path over pre-resolved scheduled device blobs and a pre-materialized dense FP16 cache; no vendor file edited or copied |
| `turboderp-org/exllamav3` `master` (active upstream EXL3 + ROCm codec anchor) | `4a6d9e225` (watermark) | MIT (per upstreams.yaml) | EXL3 format/codec reference | consumed only through existing repo format loader/parity; unchanged |
| `CarouselAether/rocm_exl3` | **unresolved locally** — no local clone; exact commit resolution requires clone/network fetch -> **pending PA GO**; no source copied | verify before any reuse (no source copied here) | ROCm EXL3 reference implementation (fused decode/staging/cache family) | Design-family reference only; no source copied, no threshold/fixture derived from it |

Honest scope note: this card does **not** add a new kernel or change precision/quantization; it is a
throughput+parity MEASURE harness for (a) capturing the existing merged dense-EXL3 multi-prompt prefill
dequant-once + FP16 GEMM hook pipeline in a HIP graph and (b) caching the materialized dense FP16 weights once
and capturing the GEMM-only multi-prompt prefill hook pipeline in a second HIP graph, comparing eager vs graph
replay and cached vs cached graph replay throughput + bitwise parity across 4 batch-prompt family frozen
prompts (256/512/1024/2048, distinct base families, no shared prefixes) with batch-prompt distinctness parity
on the existing W1/LFM3 pack. No real
weights/downloads on node3; no real-model quality claim beyond embedded unchanged 30685a numeric parity.

## 5. Frozen gate receipt schema (validator `tools/exl3_lfm3_graph_replay_cached_prefill_perf_r18.py`)

- Top-level: `ok:true`, `gate:"exl3-lfm3-graph-replay-cached-prefill-perf-r18"`, `mode:"MEASURE"`,
  `pass_class:"MEASURE"`, `throughput_claims:true`, `model_config` exact LFM3 geometry, `fixed_prompt` (5-token
  numeric prompt), `perf_prompt` (`prompt_count:4`, `prompt_lengths:[256,512,1024,2048]`,
  `batch_prompt_family:true`, `batch_prompt_layout:true`, `batch_prompt_offsets:[0,256,768,1792,3840]`, `batch_prompt_base_ids`, `batch_prompt_base_sha256s`, `batch_prompt_distinct:true`,
  `no_prefix_sharing:true`, `total_prompt_tokens:3840`, `base_ids`, `prompt_sha256s`, `prompts_sha256`,
  `total_tokens:245760`),
  `pack_sha256`/`selection_sha256` 64-hex, `prereg_sha256` equal live PREREG sha, `source_head`.
- Probe receipt (validated by `validate_probe_obj`): `selection` includes `batch_prompt_family:true`, `batch_prompt_layout:true`, `batch_prompt_offsets:[0,256,768,1792,3840]` and
  `batch_prompt_base_sha256s`; top-level `batch_prompt:{ok:true, prompt_count:4, base_family_count:4,
  base_sha256s:[...], batch_prompt_family:true, no_prefix_sharing:true, batch_prompt_distinct:true,
  eager_batch_prompt_distinct:true, graph_batch_prompt_distinct:true, cached_batch_prompt_distinct:true,
  cached_graph_batch_prompt_distinct:true}`;
  plus graph/cached/measure/negctls blocks.
- `graph`: `{ok:true, mode:"MEASURE", isolation_verified:true, setup_s>0, threads>=1, matrices:M, elapsed_s>=0,
  multi_repeat_parity:true, multi_repeat_rounds:64,
  node_cap:4096, hang_guard_nodes:8192, chunk_target:3072, planned_nodes==4*M, planned_chunks>=1,
  M<=captured_nodes<=4096, capture_safe:true, nodes_within_cap:true, node_guard_ok:true,
  graph_nodes_query_ok:true, graph_instantiate_ok:true, pointer_stability_verified:true,
  scheduled_blobs_ok:true, eager_vs_replay_bitwise:true, replay_repeat_bitwise:true,
  eager_repeat_bitwise:true, replay_repeats:64, capture_zone:{host_ops_inside_capture:0,
  capture_ops_refused_all:true, capture_safe:true}, hooks:{eager_dequant_calls:2*M,
  eager_gemm_calls:2*M, capture_dequant_calls:M, capture_gemm_calls:M, replay_dequant_calls:0,
  replay_gemm_calls:0}, setup:{threads, setup_s, host_pack_load_s>0, device_load_s>0,
  scheduled_blobs_resolved:M, scheduled_blob_bytes>0, scheduled_blob_max_bytes>0, prepare_zone_ok:true},
  parity:{matrices:M, prompt_count:4, prompt_lengths:[256,512,1024,2048], tokens:3840, total_tokens:3840,
  0<=max_rel<=2e-2, tolerance:2e-2, finite:true, repeat_bitwise:true, eager_vs_replay_bitwise:true,
  replay_repeat_bitwise:true, eager_repeat_bitwise:true, dequant_once:true, dequant_calls_per_matrix_per_pass:1,
  gemm_calls_per_matrix_per_pass:1}, probe:{ok:true, rc:0, checks>=1, failed:0},
  probe_negctls:{ok:true, runtime:[28 named ok:true], planted:[16 named rc:1 ok:true]}}`.
- `cached`: `{ok:true, materialize_dequant_calls:M, cache_materialize_ok:true, cache_bytes_total>0,
  multi_repeat_parity:true, multi_repeat_rounds:64,
  eager_vs_cached_bitwise:true, cache_repeat_bitwise:true, cached_eager_repeat_bitwise:true,
  0<=cached_max_rel<=2e-2, cached_finite:true, node_cap:4096, hang_guard_nodes:8192, chunk_target:3072,
  planned_nodes==M, planned_chunks>=1, M<=captured_nodes<=4096, nodes_within_cap:true,
  node_guard_ok:true, graph_nodes_query_ok:true, graph_instantiate_ok:true,
  pointer_stability_verified:true, capture_safe:true, replay_repeats:64,
  cached_graph_vs_cached_bitwise:true, cached_replay_repeat_bitwise:true, cached_replay_finite:true,
  cached_replay_max_rel<=2e-2, multi_repeat_parity:true, multi_repeat_rounds:64, elapsed_s>=0, hooks:{materialize_dequant_calls:M,
  cached_eager_dequant_calls:0, cached_eager_gemm_calls:2*M, capture_dequant_calls:0,
  capture_gemm_calls:M, replay_dequant_calls:0, replay_gemm_calls:0},
  measure:{cached_s>0, cached_graph_replay_s>0, cached_tok_s>0, cached_graph_replay_tok_s>0,
  cached_speedup==cached_graph/cached, min_speedup:0.95, cached_speedup_ok:true, cache_vs_eager>0,
  cache_not_slower_ok:true, cached_throughput_ok:true, cached_dequant_calls:0,
  cached_gemm_calls:M*64, cached_graph_replay_dequant_calls:0, cached_graph_replay_gemm_calls:0}}`.
- `measure`: `{prompt_lengths:[256,512,1024,2048], total_prompt_tokens:3840, prompt_count:4, prefill_repeats:64, tokens:245760, eager_s>0,
  graph_replay_s>0, eager_tok_s>0, graph_replay_tok_s>0, speedup>0, min_speedup:0.95, speedup_ok:true,
  throughput_ok:true, eager_dequant_calls==eager_gemm_calls==M*64,
  graph_replay_dequant_calls==graph_replay_gemm_calls==0}`.
- `numeric_parity`: the 30685a `prefill` section (unchanged acceptance `token_parity` OR `logits_rel <= 1e-3`,
  repeat bitwise, finite, dequant-once counters, scheduled_rows>=1, 13 runtime + 4 planted rc=1 negctls) plus
  `pack_sha256 == rec.pack_sha256`.
- `isolation_verified:true` + `isolation:{driver_owned:true, phase_scope:"parity_planted_measure",
  covered_phases:["parity","planted","measure"], isolation_verified, cleanup_verified, hud_paused, hud_restored,
  targets_clear all true, enter_rc/status_rc/hud_stop_rc/exit_rc/hud_start_rc ==0, stopped_services:[...],
  psi_max<=5.0, window_ack, utc}`; `gpu_gate_receipt:{exit_code:0, samples_n>=1,
  psi_mem_avg10_max<=5.0, mem_available_min_gib>=2.0, gpu_busy_pct.mean>=20.0, gpu_active_ratio>=0.5,
  flags excluding LOW_GPU_UTIL/NO_GPU_SENSOR/LOW_GPU_ACTIVE_RATIO}`; `switches:{pass:true, registered:852,
  ceiling:852}`; `doc_citations:{pass:true}`; `prevalidation:{ok:true, admission_ready:true,
  compile_mode:"full_compile", script_sha256:<64hex>, prereg_sha256:<64hex equal to top-level>}`;
  `outer_gpu_gate_receipt:"exl3-lfm3-graph-replay-cached-prefill-perf-r18--driver-all.json"` +
  `outer_gpu_gate_receipt_role:"non_measured_outer_wrapper_build_plus_measure_not_floor_gated"`.
- Validator is falsy-zero safe (`max_rel == 0.0`, `logits_rel == 0.0` accepted) and refuses NaN/Inf/negative/
  threshold exceedance, wrong node caps/counters/hooks/prompt_count, non-bit-identical flags, missing/extra
  named negctls, stale/mismatched shas, non-full_compile admission, PSI/mem/GPU-floor failures, missing/present
  isolation fields, wrong speedup/measure/cached hooks, and bad outer receipt name/role.

## 6. One-command scripted pass + prevalidation plan

Two-step receipt flow (frozen): step 1 `--prevalidate` writes `gate_out/prevalidation_receipt.json`
(`compile_mode:"full_compile"`, `admission_ready:true`, `prereg_sha256`, bound driver/probe shas); step 2 `--stage
all` consumes it via `--prevalidation-receipt` (or the `gate_out` default path) and emits the validated gate
receipt.

```bash
# step 1: BUILD-slot full_compile prevalidation (writes gate_out/prevalidation_receipt.json)
ssh node2 'timeout --kill-after=5 2400 python3 ~/house/jigs/node2-run.py --mode script --max-jobs 4 --timeout 2100 -- python3 ~/house/jigs/gpu_gate.py --gate exl3-lfm3-graph-replay-cached-prefill-perf-r18 --phase driver-prevalidate --out ~/scratch/house/node2-gpu-gates -- python3 <NODE2_ROOT>/tools/exl3_lfm3_graph_replay_cached_prefill_perf_r18_prereg.py --window-ack <GO-id> --prevalidate --work /tmp/exl3_lfm3_graph_replay_cached_prefill_perf_r18_node2 --gate-out ~/scratch/house/node2-gpu-gates'
# step 2: frozen one-command MEASURE pass (writes exl3-lfm3-graph-replay-cached-prefill-perf-r18-gate-receipt.json)
ssh node2 'timeout --kill-after=5 3000 python3 ~/house/jigs/node2-run.py --mode script --max-jobs 4 --timeout 2700 -- python3 ~/house/jigs/gpu_gate.py --gate exl3-lfm3-graph-replay-cached-prefill-perf-r18 --phase driver-all --out ~/scratch/house/node2-gpu-gates -- python3 <NODE2_ROOT>/tools/exl3_lfm3_graph_replay_cached_prefill_perf_r18_prereg.py --window-ack <GO-id> --stage all --prevalidation-receipt ~/scratch/house/node2-gpu-gates/prevalidation_receipt.json --work /tmp/exl3_lfm3_graph_replay_cached_prefill_perf_r18_node2 --gate-out ~/scratch/house/node2-gpu-gates'
```

- Driver phases: `build` (parallel pinned-SDK hipcc gfx1151 graph replay cached-prefill R18 batch-prompt multi-repeat layout probe +
  16 planted binaries + g++ 30685a parity tool with merged 45513a `exl3_lfm3_realprefill_perf_parity_probe.cpp`
  + 4 parity planted binaries = 21 binaries, outside isolation) -> ONE driver-owned clean isolation boundary
  (enter/HUD-stop -> `parity` (30685a real-pack parity tool; freezes selection) -> `planted` (16 graph + 4 parity
  planted binaries each rc=1) -> `measure` (graph replay cached-prefill R18 batch-prompt multi-repeat layout probe; eager-vs-graph-replay
  + cached-vs-cached-graph-replay throughput + bitwise parity across 4 batch-prompt family prompts + batch-prompt
  distinctness parity + node guard, negctls) -> exit/HUD-start; `covered_phases:["parity","planted","measure"]`) ->
  `gate` (aggregate receipt validated fail-closed, outside isolation).
- Node3 light prevalidation (NO GPU/real weights/heavy node3 compile; node3 cheap S1):
  `python3 tools/exl3_lfm3_graph_replay_cached_prefill_perf_r18_prevalidate.py` writes script-sha-keyed receipt
  under `~/scratch/unbiased-halo/9b5e16-lfm3-graph-replay-cached-prefill-perf-r18/prevalidation/` +
  `~/house/receipts/prevalidation/` (`compile_mode:"lightweight_node3_prevalidation"`,
  `admission_ready:false`, `pass_class:"MEASURE"`, `source_head`, `s1_receipt` ok + `planted_macro_rc1_smoke` +
  `compile_jobs` + `s2_build_data`). Node2 step-1 `--prevalidate` invokes the same script in node2 role: it
  verifies the synced sha-bound node3 S1 receipt + node2 `build_phase.json` instead of node3-local prebuild paths
  (`node3_s1_receipt`, `node2_build`, `planted_macro_rc1_smoke` copied from the verified node3 receipt;
  `s2_build_data` carries node2 compile_s/prebuild_s/jobs/build_cmd + node3 S1 receipt path/sha and compile_jobs).
  Evidence: py_compile, unittest zero skips, switches 852, doc citations, frozen PREREG hashes,
  fixture determinism + batch-prompt family selection, aggregate/probe receipt round-trip + falsy-zero +
  mutations, missing/truncated pack refusal, `hipcc_compile_only` auto-local, pinned `sdk_fields` +
  runtime-resolved libhipblas negctl, parallel setup `setup_s`/`threads`, cheap host-only planted-macro rc1
  smoke (16/16) + probe source guard check, `compile_jobs` (id/n_tu/est_wall_s/s1_receipt/cmd/cwd/source_head)
  reported for node2 pack-queue. Only the node2 BUILD-slot driver `--prevalidate` emits `compile_mode:"full_compile"`,
  `admission_ready:true`.
- Resource safety: host/Python checks + synthetic fixture only; gfx1151 probe runs in the coordinator's approved
  node2 MEASURE window (clean/isolation, no downloads/real-weight mutation); abort on PSI memory avg10 >5.0 or
  MemAvailable <2.0 GiB; teardown `/tmp/exl3_lfm3_graph_replay_cached_prefill_perf_r18_*` unless `--keep-work`;
  receipts under `--gate-out`.
- Cold review before any node2 BUILD/MEASURE admission; no node2 GPU/perf claim is made by this node3 prep.

## 7. Amendment 1 — 8x8 repeat-window chunked measure mode (card 9b5e16 rework)

Reason: single-run 64-repeat MEASURE is ~1900s (29.65s/repeat x 64 measured from R17), exceeding the <=4min
per-gate chunk target. No threshold or parity criterion is relaxed; only the measure execution is split.

- **Repeat windows:** `PREFILL_REPEATS = REPLAY_REPEATS = 64` stays frozen; measure runs 8 windows
  `repeat-window k/8` for `k = 0..7` (`REPEAT_WINDOWS = 8`, `REPEATS_PER_WINDOW = 8`,
  `TOTAL_ROUNDS = 64`). Each window invokes the same built probe binary with
  `--repeat-window k/8` and the unchanged canonical selection manifest (no selection format change).
- **Probe repeat-window support (`exl3_lfm3_graph_replay_cached_prefill_perf_r18_probe.cu`):**
  `--repeat-window k/n` (default absent = `0/1` full 64-repeat legacy mode; `n` divides 64, `0<=k<n`;
  invalid refused rc2). For window mode each chunk executes 8 repeat rounds for graph parity and cached
  graph parity (incremental + final all-rounds predicates use `window_repeats` with the same 4096/8192
  node guard, capture-safe hooks, pointer stability, historical hook counts, and bitwise parity/tolerance
  checks) and 8-repeat timed eager/graph/cached/cached-graph arms (chunk tokens = 3840*8 = 30720;
  hooks per chunk = M*8; chunk receipts carry `repeat_window_index/count/repeats` and
  `total_prefill_repeats=64`). Thresholds inside each chunk stay unchanged (>=0.95, tolerance 2e-2,
  logits 1e-3, node cap 4096 / hang guard 8192).
- **New measure-only split script (`tools/exl3_lfm3_graph_replay_cached_prefill_perf_r18_chunk.py`):**
  `--mode run-chunk --pack P --probe B --workdir W --repeat-window k/8 --raw-receipt R --receipt C`
  runs one window; `--mode aggregate --pack P --chunks c0..c7 --raw-receipt R --receipt M` verifies all
  8 window receipts (unique indices 0..7, 8 rounds each = 64 graph + 64 cached parity rounds covered,
  all parity/node-guard/capture flags true, identical prompts/batch/negctls/pack/selection/probe sha),
  sums the four arm times, computes `tokens = 245760`, `eager_tok_s = tokens / sum(eager_s)`,
  `graph_replay_tok_s = tokens / sum(graph_replay_s)`, `cached_tok_s`, `cached_graph_replay_tok_s`,
  speedups with the SAME `min_speedup = 0.95` gates (graph/eager, cached-graph/cached, cached/eager),
  sums measure hooks to `M*64` and cached_gemm_calls to `M*64`, keeps per-chunk capture hooks (`2*M`,
  `M`) with both graphs' node guard verified per window, and emits the standard 64-repeat probe raw
  receipt plus final measure receipt validated by `validate_probe_obj` (including a
  `chunked_measure` block with `repeat_windows=8`, `repeats_per_window=8`, `parity_rounds=64`,
  `aggregate_verify=true`, 8 chunk entries with window indices and raw sha256s). Fail-closed negctls
  in the chunk script: wrong window string, missing/duplicate window receipt, incomplete round coverage,
  bad chunk parity/rounds/speedup/window metadata, differing chunk metadata, pack sha mismatch,
  unparseable/ok=false receipt.
- **Driver/phase chunk flags:** `exl3_lfm3_graph_replay_cached_prefill_perf_r18_phase.py` accepts
  `--repeat-window k/8` (measure stage runs that window under driver isolation, ~237s) and
  `--aggregate-chunks` (gate stage aggregates the 8 `gate_out/measure_chunks/chunk_*.json` receipts into
  the standard measure receipt before gate verification). `..._prereg.py` accepts the same
  `--repeat-window` / `--aggregate-chunks` and forwards them; `build_plan` reports
  `chunked_measure:{repeat_windows:8,repeats_per_window:8}`. Legacy full-mode measure remains available
  for compatibility, but the card's chunked workflow is parity/planted once + 8 repeat-window measure
  passes + aggregate gate.
- **Placement (PA un-invert):** CPU S1 prevalidation/prep routes to node2 while no MEASURE is active
  (`node2-run.py --mode script`, node2 gap scheduler); node3 stays RO/light edits. S1 receipt may be
  produced by node2 with `--host-role cheap_s1` (same cheap host-only checks/planted-macro rc1 smoke/
  hipcc compile-only; `host` records actual node2, `host_role=cheap_s1`).

### 7.1 Exact chunked gate workflow commands (F1/F2 rework)

All commands run ON node2 via `node2-run.py --mode script` (CPU/prep) or the bounded MEASURE wrapper; no
downloads/no node2 GPU in this prep. The build step produces the fresh 22-binary full_compile set (fresh S2
after review); no measurements in build.

```bash
# 0) fresh build (CPU BUILD, outside isolation) once
ssh node2 'cd <NODE2_ROOT> && python3 tools/exl3_lfm3_graph_replay_cached_prefill_perf_r18_phase.py --phase build --root <NODE2_ROOT> --build-dir <NODE2_WORK>/bin --gate-out <SHARED>/gate_out'
# 1) combined parity+planted+chunk stage, k = 0..7 (ONE clean isolation per chunk; scope=parity_planted_measure
#    covered_phases exactly [parity, planted, measure]; chunk receipt records isolation_verified + isolation block)
for k in 0 1 2 3 4 5 6 7; do
  ssh node2 'cd <NODE2_ROOT> && timeout --kill-after=5 900 python3 ~/house/jigs/node2-run.py --mode script --max-jobs 4 --timeout 800 -- python3 tools/exl3_lfm3_graph_replay_cached_prefill_perf_r18_prereg.py --window-ack <GO-id> --stage measure --repeat-window '"$k"'/8 --combined-parity-planted --work <NODE2_WORK> --gate-out <SHARED>/gate_out --prevalidation-receipt <PREVALIDATION_RECEIPT>'
done
# 2) aggregate verify + gate receipt (host-only, no GPU; aggregates 8 chunk_*.json receipts, verifies
#    windows 0..7 + 64 graph/cached parity rounds + thresholds, merges persisted per-chunk isolation history
#    into phase_scope=parity_planted_measure covered_phases exactly [parity, planted, measure])
ssh node2 'cd <NODE2_ROOT> && timeout --kill-after=5 600 python3 ~/house/jigs/node2-run.py --mode script --max-jobs 4 --timeout 500 -- python3 tools/exl3_lfm3_graph_replay_cached_prefill_perf_r18_prereg.py --window-ack <GO-id> --stage gate --aggregate-chunks --work <NODE2_WORK> --gate-out <SHARED>/gate_out --prevalidation-receipt <PREVALIDATION_RECEIPT>'
```

Alternative separate-phase chunk layout (supported; persisted `gate_out/isolation_history.jsonl` records each
driver isolation boundary and is merged at gate): run `--stage parity` and `--stage planted` (each writes
its own isolation history record), then `--stage measure --repeat-window k/8` for k=0..7 (measure-only chunks,
each records its own `isolation_verified` in `measure_chunks/chunk_<k>.json`), then
`--stage gate --aggregate-chunks`. `assemble_gate_receipt` merges the persisted/chunk isolation records and
requires all records verified+cleanup_verified, union of covered phases = {parity, planted, measure}, and
emits the validator-required `phase_scope: parity_planted_measure` / `covered_phases: [parity, planted,
measure]`; it includes `isolation_history_merged`, `merged_history_records`, and
`per_chunk_isolation_verified` in the gate receipt isolation block. Missing/failed per-chunk isolation is
refused fail-closed in aggregate verify and in gate assembly.

Fail-closed F2: `--aggregate-chunks` is detected with `is not None` (empty list no longer falls through to
the legacy 64-repeat probe); `tool.py` phase_measure refuses when chunk count != 8, `phase.py` measure-agg
refuses when `len(chunk_paths) != 8`, and `phase.py` gate aggregate requires exactly 8 `chunk_*.json`.

- **S2 binding:** the old S2 receipt `9874792f` bound the pre-amendment probe binary and is
  historical/quarantined; because probe.cu changed, a fresh node2 S2 build is required after cold
  review. No thresholds changed.
