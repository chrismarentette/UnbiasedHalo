# FROZEN PREREG — UnbiasedHalo `d74789` [exl3-lfm3-graph-replay-cached-prefill-perf-r20]

Status: **FROZEN PREREG + prep landed on node3 (light edits + RO/host-only checks; S1 lightweight
prevalidation executed on node2 per PA UN-INVERT (`--mode script` gap scheduler), recorded with explicit
`host=node2`/`host_role=node2`/`compile_mode=lightweight_node2_s1_prevalidation`; NO node2 GPU/heavy compile
in prep beyond S1, NO downloads/real-weight mutation, NO merge/done); node2 BUILD-slot full_compile
prevalidation + clean MEASURE gate NOT RUN.**

Rework 2026-12-31 (after gate FAIL correctness/harness defect `d74789-20261231T173220Z`, NOT a perf negative,
NO threshold/PREREG relaxation): fixed probe per-shape capture bookkeeping — removed the capture-time
`hipMemsetAsync(d_y,...)` that wiped earlier shapes' outputs within the same 4-shape cycle (causing parity
max_rel=1/bitwise FAIL), and replaced global `dctx.dequant_calls=0/gr.calls=0` resets inside
`capture_eager_shape` with local base/delta capture counters (causing negative -3*M=-429 replay/rehash hook
deltas). Frozen gates/thresholds unchanged.

Rework 2026-12-31 (receipt-only gate FAIL after probe rc0 ok=true checks=1061: all parity/correctness PASS,
only validator error `graph shape_cache block missing`): fixed `assemble_gate_receipt` to copy
`graph.shape_cache` from the raw probe into the assembled gate receipt; added gate-assembly regression tests
(tool unittest + prevalidate) asserting graph.shape_cache propagation and missing-block refusal. Frozen
thresholds/criteria unchanged.

Rework 2026-12-31 (FC-021 SECOND HIT class fix): added class-level schema-parity catcher. Validator
`tools/exl3_lfm3_graph_replay_cached_prefill_perf_r20.py` now defines the single required-field schema source
(`GATE_GRAPH_REQUIRED_FIELDS`, `GATE_GRAPH_NESTED_REQUIRED`, `GATE_CACHED_REQUIRED_FIELDS`,
`GATE_CACHED_NESTED_REQUIRED`, `GATE_SHAPE_CACHE_REQUIRED_FIELDS`, `schema_missing_fields`,
`schema_block_missing_fields`); `assemble_gate_receipt` imports those tuples/helpers and fails closed if ANY
required graph/cached (incl. nested) field is missing; validator enforces the same schema. Negative controls
omit every required graph/cached/nested field one-by-one and assert refusal (unittest + prevalidate
`schema_parity_class_negative_controls`, >60 cases), plus assembler-import and missing-shape_cache fail-closed
checks. Instance fix `graph.shape_cache` copy remains. Frozen thresholds/criteria unchanged.

Branch `feat/d74789-lfm3-graph-replay-cached-prefill-perf-r20` off UH main
`a088f33eed968859fa643d708434f3ed309554c6`; worktree
`/home/ctmar/work/wt/unbiased-halo/d74789-lfm3-graph-replay-cached-prefill-perf-r20`; scratch
`/home/ctmar/scratch/unbiased-halo/d74789-lfm3-graph-replay-cached-prefill-perf-r20`. No `.codegraph/` in this
repo (targeted `rg`/reads only; flagged in handoff).

Card: **Track B replacement for duplicate f5abdc — R20 genuinely new experimental variable:
MULTI-SHAPE ALTERNATING BATCH-PROMPT cached dense EXL3 prefill graph replay perf+parity MEASURE harness**
on the existing W1/LFM3 `lfm3_q4.exl3pack` (read-only, NO downloads, NO quant/precision change, quality-neutral,
exact-equivalent). New variable vs R17/R18/R19: instead of one long-context batched-prompt shape per forward,
each forward executes **one of four frozen shapes cycled alternating** through lengths `[256, 384, 512, 768]`
(`shape_cycle=4`, `prefill_repeats=16` four-shape cycles = 64 shape forwards = 1920*16 = 30720 timed tokens;
`replay_repeats=16` cycles), with a **dynamic shape graph cache keyed by shape length** (4 entries; lazy
capture on miss, hit on repeat) and a **graph-cache rehash parity** gate: generation-1 graphs are destroyed,
the cache is rehashed/rebuilt as generation 2, lazily recaptured, and gen2 outputs must be BITWISE equal to
gen1 and to eager/cached across all 16 cycles for both eager-graph and cached-graph caches. Adds runtime
negctls `shape_cycle_guard_refused`, `shape_cycle_order_refused`, `stale_shape_cache_refused`,
`shape_cache_rehash_parity_refused` (32 runtime total) and planted macros
`..._SKIP_SHAPE_CYCLE_GUARD`, `..._SKIP_STALE_SHAPE_CACHE_GUARD`, `..._SKIP_SHAPE_CACHE_REHASH_PARITY`
(19 planted total, each binary rc=1). Frozen prompt family: four distinct 5-token base families A/B/C/D
modulo-cycled to its shape length; no prompt is a prefix of another; distinct shapes must produce distinct
overlapping output rows (no conflation). Node budget guard 4096/8192 on all 4 shape graphs per cache;
4096-node safe cap / ROCm 7.14.1 8192-node hang guard.

## 1. Frozen source identity (one row per file; checked non-tautologically by tool/tests)

| File | sha256 |
|---|---|
| `tools/exl3_lfm3_graph_replay_cached_prefill_perf_r20.py` | `97c17d89206ff31061895e136a12eefed919313f587a415503d4009e1a251ecd` |
| `tools/exl3_lfm3_graph_replay_cached_prefill_perf_r20_probe.cu` | `a43e73c5188eaabf1a54021880b04f3f0e612082a649182212ba5c3f1b704505` |
| `tools/exl3_lfm3_graph_replay_cached_prefill_perf_r20_phase.py` | `9690c5249c7bb9353dad83b1bcbba45db56ca4f1c9877ce924ff7d51e4d63929` |
| `tools/exl3_lfm3_graph_replay_cached_prefill_perf_r20_prereg.py` | `6befdba453084f06b839751d4114d1cf3f654dab8f5568dcec7e4812b48c9a57` |
| `tools/exl3_lfm3_graph_replay_cached_prefill_perf_r20_prevalidate.py` | `77085951dcfa4dd2455a7328aa28d08c74e744f8621122528bb24ffff3474dc5` |
| `tools/test_exl3_lfm3_graph_replay_cached_prefill_perf_r20.py` | `98e33b47b1afe88bc6b746dc6c8794f334a3888e1460197e4d751be7c355542b` |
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
tool and merged `45513a` `tools/exl3_lfm3_realprefill_perf_parity_probe.cpp` parity probe (read-only precomputed
CPU w16 cache, parallel setup; compiled by the driver `build` phase) are consumed read-only. The cached dense
FP16 prefill arm adapts the repo's existing `f2aff8` cheap-first cache design (materialize dense FP16 weights
once, zero per-forward dequant) to the multi-shape fixture; cache and shape graph caches are device-memory only
in this probe (no disk cache, no weights changed).

## 2. Frozen fixed prompt / multi-shape alternating family / shape graph-cache design

- **Fixed prompt family (numeric parity, unchanged 30685a):** text `"The capital of France is"`, ids
  `[597, 5205, 302, 3980, 355]`, sha256 of `json.dumps(ids)` =
  `7e0951f683c19a0c7c48ad17b6263833b2081a4be1e61e53086ccbb1878ab3e5`.
- **Frozen multi-shape alternating batch-prompt family:** four distinct frozen 5-token base families
  (A canonical, B reversed, C/D distinct rotations/permutations; each modulo-cycled to its own shape length):

| Base family | Base ids | Base sha256 (json.dumps of ids) |
|---|---|---|
| A | `[597,5205,302,3980,355]` | `7e0951f683c19a0c7c48ad17b6263833b2081a4be1e61e53086ccbb1878ab3e5` |
| B | `[355,3980,302,5205,597]` | `3014af099a1521ff1b5e763800a0c8cbf82f50e2dca98f1fdcd6a551739d7ccc` |
| C | `[5205,302,355,597,3980]` | `d1957a7362b135fb2d3c8c6aab3c42ad1b819b8decf1b996f32d9569e745e332` |
| D | `[3980,597,355,302,5205]` | `9c42d6ba6d6f2d9a10156142d5f1370413322e199a5dc441e46fd7c059eea078` |

  Each shape `i` is base family `i` modulo-cycled to its own frozen length `[256,384,512,768]`:

| Shape | Length | Base family | Full-prompt sha256 (json.dumps of ids) |
|---|---|---|---|
| prompt_0 | 256 | A | `8b9208a1f7b5b7802749fbc8d6879883d6ac253566c8a1bf412c94cabb7935be` |
| prompt_1 | 384 | B | `75cd62995349c218301a79154eda2775f85190aabe542b93f6b829f663aaefda` |
| prompt_2 | 512 | C | `a108ea826f42ad69581a443ed98dbb00a499f081050caf5952b15c81b7a47506` |
| prompt_3 | 768 | D | `c3e4ad000929a57c8eaad3ebfcbf8b792d68be209234a1b24d12fa5e70cb5b89` |

  Combined prompts sha256 (`json.dumps(PERF_PROMPTS)`) = `8b4cb317df35f06847308fd1948e8d592ff6845f2bb378605fd9eb4e0a6ab72a`.
  `PROMPT_COUNT=4`, `PROMPT_LENGTHS=[256,384,512,768]`, `SHAPE_CYCLE=4`, `PREFILL_REPEATS=16`,
  `REPLAY_REPEATS=16`, `TOTAL_FORWARDS=64`, `TOTAL_PROMPT_TOKENS=1920`, `TOTAL_TOKENS=30720`.
  Selection manifest `version 1` + `prompt_count 4` + `prompt_lengths 256 384 512 768` +
  `multi_shape 1` + `shape_cycle 4` + `shape_cache 1` + `shape_cache_rehash_parity 1` +
  `batch_prompt_family 1` + `batch_prompt_layout 1` + `batch_prompt_offsets 0 256 640 1152 1920` +
  `batch_prompt_base_shas <4 hex>` + `prefill_repeats 16` + `replay_repeats 16` + 4 ordered `prompt <ids>`
  lines + ordered `matrix <name>` rows. Fail-closed `shape_cycle_guard_refused`,
  `bad_prompt_length_refused`, `duplicate_prompt_refused`, `wrong_prompt_count_refused`,
  `batch_prompt_layout_refused`.
- **Shape layout / per-forward single-shape GEMM:** the four frozen shape slices are laid out contiguously at
  frozen offsets `[0,256,640,1152,1920]` (`batch_prompt_layout=1`, contiguous no-gap/no-overlap cumulative
  layout). Every eager/cached forward executes the hook sequence for ONE shape `k` (shape index `step %
  SHAPE_CYCLE` in order 0,1,2,3): ONE dequant-once hook + ONE FP16 `hipblasGemmEx` over the `L_k`-row slice
  per matrix (`x = d_x + m.x_off + p_off[k]*k`, `y = d_y + m.y_off + p_off[k]*n`), so hook counts are `M` per
  shape forward, `SHAPE_CYCLE*M = 4*M` per 4-shape cycle; planned nodes per shape eager graph `4*M`, cached
  graph `M`.
- **Canonical pack (NO downloads, read-only):** on node2 the existing W1
  `/home/ctmar/scratch/unbiased-halo/5d640a-path-a-prep/node2-gate/lfm3_q4.exl3pack` (143 expected LFM3 dense
  EXL3 matrices); on S1/prevalidation the deterministic synthetic LFM3 fixture from
  `exl3_lfm3_realprefill.build_fixture_pack()` (13 canonical dense matrices, no real weights). Expected matrix
  list is computed fail-closed from the pack's embedded LFM3 graph (`expected_matrices`); all `k2` even.
- **Host prepare zone (outside capture):** load canonical pack + selection; resolve every selected dense matrix
  layout; parallel host blob read (`std::thread`, `hardware_concurrency()` capped at 32; records `setup_s`,
  `threads`, `host_pack_load_s`); allocate and H2D-copy every matrix blob into its scheduled device blob;
  allocate stable device input/output/scratch buffers (`d_x` sized `total_prompt_tokens*sum(k)`, `d_y` sized
  `total_prompt_tokens*sum(n)`, shared `d_w16`/inner/f32 scratch) and fixed FP16 activations derived
  deterministically from each frozen prompt's ids. All pointers resolved BEFORE `hipStreamBeginCapture` and
  stay stable for every replay.
- **Capture-safe hooks:** dequant-once Wave32 device hook (`device_dequant_hook`, 3 kernel nodes) then FP16
  `hipblasGemmEx` (FP32 accumulation, 1 node), device-only over pre-resolved pointers, per shape capture.
  `plan_exl3_graph_zone()` with `allowed_inside_capture==kCaptureOpNone` refuses any host op inside capture
  fail-closed naming the operation.
- **Eager path:** the 4-shape alternating cycle projection sequence runs twice into the eager output buffer
  (bitwise repeat); host hook counters advance `2*SHAPE_CYCLE*M` dequant + `2*SHAPE_CYCLE*M` GEMM across the
  two parity passes. Timed eager prefill then runs `PREFILL_REPEATS=16` four-shape cycles (`TOTAL_FORWARDS=64`
  shape forwards, warm-up untimed), advancing exactly `M*TOTAL_FORWARDS` dequant + GEMM.
- **Dynamic shape graph cache (eager) + rehash:** `unordered_map<int64_t, EagerShapeEntry>` keyed by shape
  length; each entry holds `hipGraph_t` + `hipGraphExec_t` + captured node count + pointer snapshot. First
  lookups miss (4 lazy captures per generation; each shape capture records exactly `M` dequant + `M` GEMM,
  captured nodes checked against 4096 cap / 8192 hang guard, instantiated with
  `hipGraphInstantiateWithFlags`, pointer stability verified); subsequent lookups hit and launch the matching
  shape graph. Gen1 parity loops `PREFILL_REPEATS=16` four-shape cycles (`replay_repeats=16`), zero host hooks
  during replays; every round must be BITWISE equal to eager (`multi_repeat_parity` across all 16 cycles) and
  distinct shape output rows must differ (`shape_output_distinct_equal`). **Rehash:** all gen1 graph/exec
  objects are destroyed, the table is cleared, generation increments to 2 (`rehash_count=1`), and gen2 lazily
  recaptures all 4 shapes; gen2 parity loops all 16 cycles and outputs must be BITWISE equal to gen1 and to
  eager (`shape_cache_rehash_parity_ok`), with `rehash_capture_dequant_calls == rehash_capture_gemm_calls ==
  SHAPE_CYCLE*M` and `rehash_replay_* == 0`.
- **Cached dense EXL3 prefill arm:** every selected dense matrix is materialized ONCE in the host prepare zone
  into its own dense FP16 device weight buffer (`cache_bytes_total = sum(k*n*2)`; `materialize_dequant_calls ==
  M`); per cached shape forward runs ONLY the FP16 `hipblasGemmEx` hook over cached weights for shape `k`
  (`cached_dequant_calls == 0`, parity passes `2*SHAPE_CYCLE*M` GEMM, timed `cached_gemm_calls ==
  M*TOTAL_FORWARDS`). Cached outputs BITWISE equal to eager across all shape slices.
- **Cached shape graph cache + rehash:** second dynamic shape graph cache captures GEMM-only hook sequences per
  shape (`dequant_nodes=0, gemm_nodes=1, n_steps=M` => planned nodes `M` per shape, total `4*M`), same
  4096/8192 guard, instantiated, cached pointer stability verified; gen1 replay parity + 16-cycle repeat
  bitwise; rehash to generation 2, recapture all 4 shapes, gen2 outputs BITWISE equal to gen1 and cached eager
  across 16 cycles; capture/replay hook counters as above with `rehash_capture_gemm_calls == SHAPE_CYCLE*M`.
- **Throughput MEASURE:** tokens = `TOTAL_PROMPT_TOKENS * PREFILL_REPEATS = 1920 * 16 = 30720`.
  Timed eager and timed eager shape-cache graph replay plus timed cached and timed cached shape-cache graph
  replay each preceded by one untimed 4-shape-cycle warm-up; wall times with stream sync; `eager_tok_s`,
  `graph_replay_tok_s`, `cached_tok_s`, `cached_graph_replay_tok_s` finite positive; `speedup =
  graph_replay_tok_s/eager_tok_s`, `cached_speedup = cached_graph_replay_tok_s/cached_tok_s`,
  `cache_vs_eager = cached_tok_s/eager_tok_s`; load/setup separated from measured throughput. Dynamic lookup
  happens per shape forward (4 lookups per cycle, all hits after gen1 capture in timed span).
- **Node budget plan:** per-shape eager graph `n_steps = M` => planned nodes `4*M` (total across 4 shapes
  `16*M` recorded as `planned_nodes=(3+1)*M*SHAPE_CYCLE`); cached request planned nodes `M` per shape (total
  `4*M` recorded as `planned_nodes=1*M*SHAPE_CYCLE`); `kHipGraphMaxNodes == 4096`, chunk target `3072`; every
  planned chunk <= 4096 and every shape captured graph node count <= 4096 fail-closed (real W1 M=143 =>
  eager 572 nodes/shape, cached 143 nodes/shape).
- **Pass class:** **MEASURE** (clean/exclusive node2 window; `throughput_claims: true`; sustained >=20% GPU
  floor enforced on isolated `measure` gpu_gate receipt; isolation/PSI/MemAvail/elapsed recorded).

## 3. Frozen numeric / invariant gates (NEVER relaxed; fix lands in code)

- **Multi-shape family/layout + shape cache cycle:** `prompt_count == 4`,
  `prompt_lengths == [256, 384, 512, 768]`, `shape_cycle == 4`, `shape_lengths == [256, 384, 512, 768]`,
  `multi_shape == true`, `shape_cache == true`, `shape_cache_rehash_parity == true`,
  `batch_prompt_family == true`, `batch_prompt_layout == true`,
  `batch_prompt_offsets == [0, 256, 640, 1152, 1920]`, `batch_prompt_base_ids` == frozen A/B/C/D,
  `batch_prompt_base_sha256s` == frozen base shas, `prompt_sha256s` == frozen shas,
  `prompts_sha256` == `8b4cb317df35f06847308fd1948e8d592ff6845f2bb378605fd9eb4e0a6ab72a`,
  `no_prefix_sharing == true`, every prompt equals its base family modulo-cycled to its length;
  distinct shape output rows DIFFER bitwise across distinct families for eager/graph/cached/cached-graph
  (`eager_batch_prompt_distinct`, `graph_batch_prompt_distinct`, `cached_batch_prompt_distinct`,
  `cached_graph_batch_prompt_distinct` all true), `shape_cycle_order_ok == true`.
- **Eager graph capture/replay bitwise parity (all 4 shape slices):**
  `graph.eager_vs_replay_bitwise == true`, `graph.replay_repeat_bitwise == true`,
  `graph.eager_repeat_bitwise == true`, `graph.parity.repeat_bitwise == true`, `graph.parity.prompt_count == 4`,
  `graph.parity.prompt_lengths == [256, 384, 512, 768]`, `graph.parity.tokens == 1920`,
  `graph.parity.total_tokens == 1920`; `graph.multi_repeat_parity == true`,
  `graph.multi_repeat_rounds == 16`; eager vs replay `max_rel <= 2e-2` (falsy-zero safe, expected `0.0`).
- **Dynamic shape graph cache + rehash gates (eager and cached):**
  `graph.shape_cache.ok == true`, `generations == 2`, `generation == 2`, `rehash_count == 1`,
  `cache_misses_gen1 == 4`, `cache_misses_gen2 == 4`, `cache_hits_gen1 > 0`, `cache_hits_gen2 > 0`,
  `rehash_parity_ok == true`, `gen1_vs_gen2_bitwise == true`, `gen1_vs_eager_bitwise == true`,
  `gen2_vs_eager_bitwise == true`, `rehash_multi_repeat_parity == true`,
  `rehash_multi_repeat_rounds == 16`, `shape_cycle_order_ok == true`,
  `stale_shape_cache_refused == true`, `planned_nodes_per_shape == [4*M,4*M,4*M,4*M]`,
  `captured_nodes_per_shape` each `M..4096`, `node_guard_ok_per_shape`, `instantiate_ok_per_shape`,
  `pointer_stability_ok_per_shape` all true. Cached shape cache same with
  `planned_nodes_per_shape == [M,M,M,M]` and `rehash_capture_gemm_calls == 4*M`.
- **Cached dense parity + cached graph parity:** `cached.ok == true`,
  `cached.materialize_dequant_calls == M`, `cached.cache_materialize_ok == true`,
  `cached.eager_vs_cached_bitwise == true`, `cached.cache_repeat_bitwise == true`,
  `cached.cached_eager_repeat_bitwise == true`, `cached.cached_max_rel <= 2e-2` (expected 0.0),
  `cached.cached_finite == true`, `cached.cached_graph_vs_cached_bitwise == true`,
  `cached.cached_replay_repeat_bitwise == true`, `cached.cached_replay_finite == true`,
  `cached.cached_replay_max_rel <= 2e-2`, `cached.multi_repeat_parity == true`,
  `cached.multi_repeat_rounds == 16`; cached hooks `materialize_dequant_calls == M`,
  `cached_eager_dequant_calls == 0`, `cached_eager_gemm_calls == 2*SHAPE_CYCLE*M`,
  `capture_dequant_calls == 0`, `capture_gemm_calls == SHAPE_CYCLE*M`,
  `replay_dequant_calls == 0`, `replay_gemm_calls == 0`,
  `rehash_capture_dequant_calls == 0`, `rehash_capture_gemm_calls == SHAPE_CYCLE*M`,
  `rehash_replay_dequant_calls == 0`, `rehash_replay_gemm_calls == 0`.
- **Throughput gate (MEASURE, eager graph):** `measure.tokens == 30720`,
  `prompt_lengths == [256, 384, 512, 768]`, `total_prompt_tokens == 1920`,
  `prompt_count == 4`, `shape_cycle == 4`, `total_forwards == 64`, `prefill_repeats == 16`,
  `eager_s > 0`, `graph_replay_s > 0`, `eager_tok_s > 0`, `graph_replay_tok_s > 0` (all finite, tok/s equals
  tokens/time within 2%), `min_speedup == 0.95`, `speedup_ok == true`, `throughput_ok == true`,
  `graph_replay_tok_s >= 0.95 * eager_tok_s`; measure eager hooks `== M*TOTAL_FORWARDS`,
  graph-replay hooks `== 0`.
- **Throughput gate (MEASURE, cached/cached-graph and cached vs eager):** `cached.measure.cached_s > 0`,
  `cached_graph_replay_s > 0`, `cached_tok_s > 0`, `cached_graph_replay_tok_s > 0` (finite, tok/s equals
  tokens/time within 2%), `cached_speedup == cached_graph_replay_tok_s/cached_tok_s` (within 2%),
  `min_speedup == 0.95`, `cached_speedup_ok == true`, `cache_not_slower_ok == true`,
  `cached_throughput_ok == true`, `cache_vs_eager > 0`, `cached_tok_s >= 0.95 * eager_tok_s`,
  `cached_graph_replay_tok_s >= 0.95 * cached_tok_s`; measure cached `cached_dequant_calls == 0`,
  `cached_gemm_calls == M*TOTAL_FORWARDS`, cached-graph-replay `0/0` hooks.
- **Node budget guard (all shape graphs):** `node_cap == 4096`, `hang_guard_nodes == 8192`,
  `chunk_target == 3072`, eager `planned_nodes == 4*M*4`, cached `planned_nodes == M*4`, planned chunks >=1,
  `M <= captured_nodes <= 4096` for both, `nodes_within_cap == node_guard_ok == true`; planner refuses
  oversized step with `8192-node hang guard` diagnostic; `validate_exl3_captured_nodes(4097)/(8192)` refuse.
- **Capture-safe hooks / scheduled blobs / pointer stability:** `capture_safe == true` (both),
  `capture_zone.host_ops_inside_capture == 0`, `capture_zone.capture_ops_refused_all == true`,
  `scheduled_blobs_ok == true`, `setup.prepare_zone_ok == true`, `scheduled_blobs_resolved == M`,
  `pointer_stability_verified == true` (both), hook counters eager `2*4*M/2*4*M`,
  capture `4*M/4*M`, replay `0/0`, rehash capture `4*M/4*M`, rehash replay `0/0`.
- **Numeric token/logit parity (unchanged 30685a gate embedded as `numeric_parity`):** `executed == true`;
  both arms finite; `repeat_bitwise == true`; accept = `token_parity == true` OR `logits_rel <= 1e-3`
  (falsy-zero safe); `dequant_calls == gemm_calls == expected_matrices`; `scheduled_rows >= 1`;
  30685a runtime (13) + planted (4 rc=1) negctls pass; pack sha matches.
- **Clean MEASURE isolation + GPU floor:** one driver-owned isolation boundary wraps full GPU span
  `parity` + `planted` + `measure` (`phase_scope:"parity_planted_measure"`, `covered_phases` exact 3,
  `finally` exit/HUD restore); `measure` refuses fail-closed unless driver sets
  `EXL3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_ISOLATED=1`; isolated `measure` gpu_gate receipt MUST show
  `exit_code == 0`, `samples_n >= 1`, `psi_mem_avg10_max <= 5.0`, `mem_available_min_gib >= 2.0`,
  `gpu_busy_pct.mean >= 20.0`, `gpu_active_ratio >= 0.5` (wrapped `--min-gpu-pct 20.0 --low-util-mean
  20.0`), no `LOW_GPU_UTIL`/`NO_GPU_SENSOR`/`LOW_GPU_ACTIVE_RATIO` flags. Outer `driver-all` wrapper is
  non-measured (`outer_gpu_gate_receipt_role:"non_measured_outer_wrapper_build_plus_measure_not_floor_gated"`).
- **Fail-closed negctls (named):**
  - 32 graph-probe runtime cases (`ok:true` each):
  - `missing_pack`,
  - `truncated_pack`,
  - `missing_selection`,
  - `empty_selection`,
  - `duplicate_selection`,
  - `bad_prompt_token`,
  - `missing_matrix`,
  - `half_step_refused`,
  - `non_finite_output_rejected`,
  - `short_scheduled_blob`,
  - `missing_scheduled_blob`,
  - `capture_zone_host_op_refused`,
  - `pointer_invalidation_refused`,
  - `node_budget_exceeded_refused`,
  - `replay_parity_mismatch_refused`,
  - `bad_geometry_dequant`,
  - `bad_prefill_repeats_refused`,
  - `bad_prompt_length_refused`,
  - `nonpositive_throughput_refused`,
  - `speedup_regression_refused`,
  - `cached_parity_mismatch_refused`,
  - `cache_materialize_counter_refused`,
  - `cached_speedup_regression_refused`,
  - `duplicate_prompt_refused`,
  - `wrong_prompt_count_refused`,
  - `batch_prompt_layout_refused`,
  - `batch_prompt_parity_mismatch_refused`,
  - `multi_repeat_parity_mismatch_refused`,
  - `shape_cycle_guard_refused`,
  - `shape_cycle_order_refused`,
  - `stale_shape_cache_refused`,
  - `shape_cache_rehash_parity_refused`,
  - 19 graph-probe planted compile macros (each binary MUST exit **rc=1**):
  - `STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_ALLOW_CAPTURE_ZONE_HOST_OP`, 
  - `STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_POINTER_STABILITY`, 
  - `STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_ALLOW_SHORT_SCHEDULED_BLOB`, 
  - `STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_NODE_GUARD`, 
  - `STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_REPLAY_BITWISE`, 
  - `STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_GRAPH_PARITY`, 
  - `STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_SPEEDUP_GATE`, 
  - `STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_THROUGHPUT_POSITIVE`, 
  - `STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_CACHED_PARITY`, 
  - `STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_CACHE_MATERIALIZE_COUNTERS`, 
  - `STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_CACHED_SPEEDUP_GATE`, 
  - `STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_MIXED_PROMPT_PARITY`, 
  - `STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_MIXED_LENGTH_GUARD`, 
  - `STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_BATCH_PROMPT_GUARD`, 
  - `STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_BATCH_PROMPT_PARITY`, 
  - `STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_MULTI_REPEAT_PARITY`, 
  - `STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_SHAPE_CYCLE_GUARD`, 
  - `STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_STALE_SHAPE_CACHE_GUARD`, 
  - `STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_SHAPE_CACHE_REHASH_PARITY`, 
  - plus the 4 unchanged `30685a` parity planted binaries, each **rc=1**.
  - S1 cheap literal planted-macro rc1 smoke: each `-D<macro>` tiny host-only macro-smoke binary (guard
    chain source-checked against probe `--negctl-smoke`) MUST exit rc=1; normal smoke rc=0 (recorded
    `planted_macro_rc1_smoke` in prevalidation; 19/19 cases).
- **Switches / docs:** `python3 tools/check_switches.py .` PASS **852 registered == 852 literal reads,
  ceiling 852, zero new env switches**; doc citations PASS.
- **Pinned single-kit SDK + compile-only hipcc + parallel setup_s/threads:** single resolved SDK root
  (`ROCM_PATH` then `HIPCC` kit then pinned `/home/ctmar/rocm/install`; no `/opt/rocm` literals), recording
  `sdk_root`, `hipcc`, `hipcc_version`, `link_flags`; no SDK mixing. Compile-only `hipcc -fsyntax-only` via
  `hipcc-prep-check.py --machine ""` records `hipcc_compile_only` + `sdk_fields` + runtime-resolved libhipblas
  negctl; parallel setup `setup_s > 0`/`threads >= 1`.
- **PA UN-INVERT S1 (Option B, confirmed by manager 2026-12-31):** lightweight CPU S1 prevalidation is valid
  on node2: `--lightweight-s1` (auto-on for node3) records `host=<actual node2>`, `host_role: node2`,
  `compile_mode: lightweight_node2_s1_prevalidation`, `lightweight_s1: true`, `admission_ready: false`,
  `ok: true`, `source_head == git rev-parse HEAD`, frozen PREREG hash, 19/19 planted-macro rc1 smoke,
  `hipcc_compile_only`, `sdk_fields`, `parallel_setup`, and `compile_jobs`/`s2_build_data` for the node2
  pack-queue full_compile BUILD job (25 binaries: graph probe + 19 planted + parity probe + 4 planted;
  `n_tu=14`, `est_wall_s` computed from the frozen formula, `build_cmd`, `s1_receipt` path). Node2 full_compile
  role accepts a sha-bound lightweight S1 receipt from either node3 or node2 (host/compile_mode must match),
  validates node2 `build_phase.json` (ok true, 25 binaries rc0 with on-disk sha256 match), and running-node
  hipcc/sdk/unit/switches/docs. The node2 pack-queue manifest binds the S1 receipt content sha256
  (`s1_receipt_sha256`). S1 receipt is written to
  `~/scratch/unbiased-halo/d74789-lfm3-graph-replay-cached-prefill-perf-r20/prevalidation/<tool_sha>.json`
  + `~/house/receipts/prevalidation/<tool_sha>.json`.

## 4. Upstream / forged-path comparison (design source, attribution, license)

Standing principle (roadmap `docs/ROADMAP-v0.6.0.md`): adapt proven upstream on this hardware rather than
reinventing. **No external source copied or downloaded into this tree; no network fetch/clone performed** (PA
GO required before external download). Attribution/license headers carried in the new probe file header.

| Source (project / file) | Pinned commit | License | Design elements | How adapted here |
|---|---|---|---|---|
| `vcruz305/exllamav3-amd` `README.strix-halo.md` (watermark `e00ee9e2a`) | `e00ee9e2a` | MIT | gfx1151 EXL3 dense projection path + device-resident weight blobs / pre-staged dequant path | Harness models dense-EXL3 multi-shape prefill projection over scheduled blobs and pre-materialized dense FP16 cache; no vendor file edited/copied |
| `turboderp-org/exllamav3` `master` (watermark `4a6d9e225`) | `4a6d9e225` | MIT | EXL3 format/codec reference | consumed read-only through existing loader/parity; unchanged |
| `CarouselAether/rocm_exl3` | **unresolved locally** — no local clone; exact commit requires network fetch -> **pending PA GO**; no source copied | verify before reuse | ROCm EXL3 reference implementation | design-family reference only; no source copied/threshold derived |

Honest scope note: this card does not add a new kernel or change precision/quantization; it is a
throughput+parity MEASURE harness for (a) dynamically caching per-shape HIP graphs of the existing merged
dense-EXL3 prefill dequant-once + FP16 GEMM hook pipeline and (b) caching materialized dense FP16 weights
once and dynamically caching per-shape GEMM-only graphs, cycling four alternating shapes
(256/384/512/768, 16 repeats) with graph-cache gen1/gen2 rehash parity on the existing W1/LFM3 pack. No real
weights/downloads on node3; no real-model quality claim beyond embedded unchanged 30685a numeric parity.

## 5. Frozen gate receipt schema (validator `tools/exl3_lfm3_graph_replay_cached_prefill_perf_r20.py`)

- Top-level: `ok:true`, `gate:"exl3-lfm3-graph-replay-cached-prefill-perf-r20"`, `mode:"MEASURE"`,
  `pass_class:"MEASURE"`, `throughput_claims:true`, `model_config` exact LFM3 geometry, `fixed_prompt`,
  `perf_prompt` (`prompt_count:4`, `prompt_lengths:[256,384,512,768]`, `multi_shape:true`,
  `shape_cycle:4`, `shape_lengths:[256,384,512,768]`, `shape_cache:true`,
  `shape_cache_rehash_parity:true`, `batch_prompt_family:true`, `batch_prompt_layout:true`,
  `batch_prompt_offsets:[0,256,640,1152,1920]`, `batch_prompt_base_ids`, `batch_prompt_base_sha256s`,
  `batch_prompt_distinct:true`, `no_prefix_sharing:true`, `total_prompt_tokens:1920`, `base_ids`,
  `prompt_sha256s`, `prompts_sha256`, `total_tokens:30720`), `pack_sha256`/`selection_sha256` 64-hex,
  `prereg_sha256` equal live PREREG sha, `source_head`.
- Probe receipt (validated by `validate_probe_obj`): `selection` includes `multi_shape:true`,
  `shape_cycle:4`, `shape_lengths:[256,384,512,768]`, `shape_cache:true`,
  `shape_cache_rehash_parity:true`, `batch_prompt_family:true`, `batch_prompt_layout:true`,
  `batch_prompt_offsets:[0,256,640,1152,1920]`, `batch_prompt_base_sha256s`;
  `batch_prompt:{ok:true, prompt_count:4, base_family_count:4, base_sha256s:[...],
  multi_shape:true, shape_cycle:4, shape_lengths:[...], shape_cycle_order_ok:true,
  shape_cache_rehash_parity:true, batch_prompt_family:true, no_prefix_sharing:true,
  batch_prompt_distinct:true, eager_batch_prompt_distinct:true, graph_batch_prompt_distinct:true,
  cached_batch_prompt_distinct:true, cached_graph_batch_prompt_distinct:true}`;
  plus graph/cached/measure/negctls blocks.
- `graph`: `{ok:true, mode:"MEASURE", isolation_verified:true, setup_s>0, threads>=1, matrices:M,
  elapsed_s>=0, multi_repeat_parity:true, multi_repeat_rounds:16, node_cap:4096,
  hang_guard_nodes:8192, chunk_target:3072, planned_nodes==4*M*4, planned_chunks>=1,
  M<=captured_nodes<=4096, capture_safe:true, nodes_within_cap:true, node_guard_ok:true,
  graph_nodes_query_ok:true, graph_instantiate_ok:true, pointer_stability_verified:true,
  scheduled_blobs_ok:true, eager_vs_replay_bitwise:true, replay_repeat_bitwise:true,
  eager_repeat_bitwise:true, replay_repeats:16, capture_zone:{host_ops_inside_capture:0,
  capture_ops_refused_all:true, capture_safe:true}, hooks:{eager_dequant_calls:2*4*M,
  eager_gemm_calls:2*4*M, capture_dequant_calls:4*M, capture_gemm_calls:4*M,
  replay_dequant_calls:0, replay_gemm_calls:0, rehash_capture_dequant_calls:4*M,
  rehash_capture_gemm_calls:4*M, rehash_replay_dequant_calls:0, rehash_replay_gemm_calls:0},
  shape_cache:{ok:true, generations:2, generation:2, rehash_count:1,
  shape_lengths:[256,384,512,768], shape_count:4, shape_cycle_order_ok:true,
  stale_shape_cache_refused:true, cache_misses_gen1:4, cache_hits_gen1>0, cache_misses_gen2:4,
  cache_hits_gen2>0, rehash_parity_ok:true, gen1_vs_gen2_bitwise:true, gen1_vs_eager_bitwise:true,
  gen2_vs_eager_bitwise:true, rehash_multi_repeat_parity:true, rehash_multi_repeat_rounds:16,
  planned_nodes_per_shape:[4*M x4], captured_nodes_per_shape:[M..4096 x4],
  node_guard_ok_per_shape/instantiate_ok_per_shape/pointer_stability_ok_per_shape all true x4},
  setup:{threads, setup_s, host_pack_load_s>0, device_load_s>0, scheduled_blobs_resolved:M,
  scheduled_blob_bytes>0, scheduled_blob_max_bytes>0, prepare_zone_ok:true},
  parity:{matrices:M, prompt_count:4, prompt_lengths:[256,384,512,768], tokens:1920, total_tokens:1920,
  0<=max_rel<=2e-2, tolerance:2e-2, finite:true, repeat_bitwise:true, eager_vs_replay_bitwise:true,
  replay_repeat_bitwise:true, eager_repeat_bitwise:true, dequant_once:true,
  dequant_calls_per_matrix_per_pass:1, gemm_calls_per_matrix_per_pass:1}, probe:{ok:true, rc:0, checks>=1,
  failed:0}, probe_negctls:{ok:true, runtime:[32 named ok:true], planted:[19 named rc:1 ok:true]}}`.
- `cached`: `{ok:true, materialize_dequant_calls:M, cache_materialize_ok:true, cache_bytes_total>0,
  multi_repeat_parity:true, multi_repeat_rounds:16, eager_vs_cached_bitwise:true,
  cache_repeat_bitwise:true, cached_eager_repeat_bitwise:true, 0<=cached_max_rel<=2e-2,
  cached_finite:true, node_cap:4096, hang_guard_nodes:8192, chunk_target:3072,
  planned_nodes==M*4, planned_chunks>=1, M<=captured_nodes<=4096, nodes_within_cap:true,
  node_guard_ok:true, graph_nodes_query_ok:true, graph_instantiate_ok:true,
  pointer_stability_verified:true, capture_safe:true, replay_repeats:16,
  cached_graph_vs_cached_bitwise:true, cached_replay_repeat_bitwise:true, cached_replay_finite:true,
  cached_replay_max_rel<=2e-2, elapsed_s>=0, hooks:{materialize_dequant_calls:M,
  cached_eager_dequant_calls:0, cached_eager_gemm_calls:2*4*M, capture_dequant_calls:0,
  capture_gemm_calls:4*M, replay_dequant_calls:0, replay_gemm_calls:0,
  rehash_capture_dequant_calls:0, rehash_capture_gemm_calls:4*M, rehash_replay_dequant_calls:0,
  rehash_replay_gemm_calls:0}, shape_cache:{same shape-cache schema with
  planned_nodes_per_shape:[M x4]}, measure:{cached_s>0, cached_graph_replay_s>0, cached_tok_s>0,
  cached_graph_replay_tok_s>0, cached_speedup==cached_graph/cached, min_speedup:0.95,
  cached_speedup_ok:true, cache_vs_eager>0, cache_not_slower_ok:true, cached_throughput_ok:true,
  cached_dequant_calls:0, cached_gemm_calls:M*64, cached_graph_replay_dequant_calls:0,
  cached_graph_replay_gemm_calls:0}}`.
- `measure`: `{prompt_lengths:[256,384,512,768], total_prompt_tokens:1920, prompt_count:4,
  shape_cycle:4, total_forwards:64, prefill_repeats:16, tokens:30720, eager_s>0, graph_replay_s>0,
  eager_tok_s>0, graph_replay_tok_s>0, speedup>0, min_speedup:0.95, speedup_ok:true,
  throughput_ok:true, eager_dequant_calls==eager_gemm_calls==M*64,
  graph_replay_dequant_calls==graph_replay_gemm_calls==0}`.
- `numeric_parity`: the 30685a `prefill` section (unchanged acceptance `token_parity` OR `logits_rel <=
  1e-3`, repeat bitwise, finite, dequant-once counters, scheduled_rows>=1, 13 runtime + 4 planted rc=1
  negctls) plus `pack_sha256 == rec.pack_sha256`.
- `isolation_verified:true` + `isolation:{driver_owned:true, phase_scope:"parity_planted_measure",
  covered_phases:["parity","planted","measure"], isolation_verified, cleanup_verified, hud_paused,
  hud_restored, targets_clear all true, enter/status/hud_stop/exit/hud_start rc==0, stopped_services,
  psi_max<=5.0, window_ack, utc}`; `gpu_gate_receipt:{exit_code:0, samples_n>=1,
  psi_mem_avg10_max<=5.0, mem_available_min_gib>=2.0, gpu_busy_pct.mean>=20.0, gpu_active_ratio>=0.5,
  flags excluding LOW_GPU_UTIL/NO_GPU_SENSOR/LOW_GPU_ACTIVE_RATIO}`; `switches:{pass:true, registered:852,
  ceiling:852}`; `doc_citations:{pass:true}`; `prevalidation:{ok:true, admission_ready:true,
  compile_mode:"full_compile", script_sha256:<64hex>, prereg_sha256:<64hex equal to top-level>}`.
- Validator is falsy-zero safe (`max_rel == 0.0`, `logits_rel == 0.0` accepted) and refuses NaN/Inf/negative/
  threshold exceedance, wrong node caps/counters/hooks/prompt_count/shape-cycle/shape-cache fields,
  non-bit-identical flags, missing/extra named negctls, stale/mismatched shas, non-full_compile admission,
  PSI/mem/GPU-floor failures, missing/present isolation fields, wrong speedup/measure/cached hooks, bad
  outer receipt name/role.

## 6. One-command scripted pass + prevalidation plan

Two-step receipt flow (frozen): step 1 `--prevalidate` writes `gate_out/prevalidation_receipt.json`
(`compile_mode:"full_compile"`, `admission_ready:true`, `prereg_sha256`, bound driver/probe shas); step 2
`--stage all` consumes it via `--prevalidation-receipt` (or gate_out default) and emits validated gate receipt.

```bash
# step 1: BUILD-slot full_compile prevalidation (writes gate_out/prevalidation_receipt.json)
ssh node2 'timeout --kill-after=5 2400 python3 ~/house/jigs/node2-run.py --mode script --max-jobs 4 --timeout 2100 -- python3 ~/house/jigs/gpu_gate.py --gate exl3-lfm3-graph-replay-cached-prefill-perf-r20 --phase driver-prevalidate --out ~/scratch/house/node2-gpu-gates -- python3 <NODE2_ROOT>/tools/exl3_lfm3_graph_replay_cached_prefill_perf_r20_prereg.py --window-ack <GO-id> --prevalidate --work /tmp/exl3_lfm3_graph_replay_cached_prefill_perf_r20_node2 --gate-out ~/scratch/house/node2-gpu-gates'
# step 2: frozen one-command MEASURE pass (writes exl3-lfm3-graph-replay-cached-prefill-perf-r20-gate-receipt.json)
ssh node2 'timeout --kill-after=5 3000 python3 ~/house/jigs/node2-run.py --mode script --max-jobs 4 --timeout 2700 -- python3 ~/house/jigs/gpu_gate.py --gate exl3-lfm3-graph-replay-cached-prefill-perf-r20 --phase driver-all --out ~/scratch/house/node2-gpu-gates -- python3 <NODE2_ROOT>/tools/exl3_lfm3_graph_replay_cached_prefill_perf_r20_prereg.py --window-ack <GO-id> --stage all --prevalidation-receipt ~/scratch/house/node2-gpu-gates/prevalidation_receipt.json --work /tmp/exl3_lfm3_graph_replay_cached_prefill_perf_r20_node2 --gate-out ~/scratch/house/node2-gpu-gates'
```

- Driver phases: `build` (parallel pinned-SDK hipcc gfx1151 graph replay cached-prefill R20 multi-shape
  alternating probe + 19 planted binaries + g++ 30685a parity tool with merged 45513a perf_parity probe + 4
  parity planted binaries = 25 binaries, outside isolation) -> ONE driver-owned clean isolation boundary
  (enter/HUD-stop -> `parity` -> `planted` (19 graph + 4 parity planted rc=1) -> `measure` (multi-shape
  alternating cached-prefill probe + shape graph-cache rehash parity) -> exit/HUD-start;
  `covered_phases:["parity","planted","measure"]`) -> `gate` (aggregate receipt validated fail-closed,
  outside isolation).
- Lightweight CPU S1 prevalidation (node2 per PA UN-INVERT; node3 also valid):
  `python3 tools/exl3_lfm3_graph_replay_cached_prefill_perf_r20_prevalidate.py --lightweight-s1` writes
  script-sha-keyed receipt under `~/scratch/unbiased-halo/d74789-lfm3-graph-replay-cached-prefill-perf-r20/
  prevalidation/` + `~/house/receipts/prevalidation/` (`compile_mode:"lightweight_node2_s1_prevalidation"`,
  `host=node2`, `host_role:"node2"`, `admission_ready:false`, `pass_class:"MEASURE"`, `source_head`,
  `s1_receipt` ok + `planted_macro_rc1_smoke` (19/19 rc1) + `compile_jobs` + `s2_build_data`). Node2 step-1
  `--prevalidate` invokes the same script in node2 full_compile role: verifies sha-bound lightweight S1
  receipt + node2 `build_phase.json`, plus running-node hipcc/sdk/unit/switches/docs.
- Resource safety: host/Python checks + synthetic fixture only; gfx1151 probe runs in coordinator-approved
  node2 MEASURE window (clean/isolation, no downloads/real-weight mutation); abort on PSI memory avg10 >5.0
  or MemAvailable <2.0 GiB; teardown `/tmp/exl3_lfm3_graph_replay_cached_prefill_perf_r20_*` unless
  `--keep-work`; receipts under `--gate-out`.
- Cold review before any node2 BUILD/MEASURE admission; no node2 GPU/perf claim is made by this prep.
