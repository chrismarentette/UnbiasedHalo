# FROZEN PREREG — UnbiasedHalo `88d1a3` [exl3-lfm3-graph-replay-perf-r1]

Status: **FROZEN PREREG (AMENDED R1 after cold review REWORK: node2 step-1 `--prevalidate` now validates the
sha-bound node3 S1 receipt + node2 build outputs and no longer requires node3-only prebuild paths; node3 S1
receipt re-issued) + prep landed on node3 (light edits + host-only python checks + node3 -j6 devkit prebuild
staging + planted-macro rc1 smoke + prevalidation receipt; NO node2/GPU/heavy node2 compile, NO real
weights/downloads, NO external clone, NO merge/done); node2 BUILD-slot full_compile prevalidation + clean
MEASURE gate NOT RUN.** Branch `feat/88d1a3-lfm3-graph-replay-perf-r1` off UH main `f121894c4`; worktree
`/home/ctmar/work/wt/unbiased-halo/88d1a3-lfm3-graph-replay-perf-r1`; scratch
`/home/ctmar/scratch/unbiased-halo/88d1a3-lfm3-graph-replay-perf-r1`.  No `.codegraph/` in this repo (targeted
`rg`/reads only; flagged in handoff).

Card: **Track B next depth — realprefill eager-vs-graph-replay throughput + bitwise parity MEASURE gate on the
existing W1/LFM3 pack** (quality-neutral, exact-equivalent; NO downloads, NO quant/precision change): frozen
fixed prompt family (`"The capital of France is"` ids cycled to `pp_tokens=250`, sha256 frozen),
`prefill_repeats=16`, capture-safe scheduled device blobs, eager vs graph replay outputs BITWISE equal, replay
repeat bitwise, node budget guard (4096-node safe cap / ROCm 7.14.1 8192-node hang guard), timed eager prefill
tok/s vs graph-replay prefill tok/s (`speedup >= 0.95` no material regression), unchanged 30685a numeric
token/logit parity `<= 1e-3` embedded, fail-closed negctls (19 runtime + 8 planted rc1 + 4 parity planted rc1),
switches 852/docs PASS, forged upstream refs cited, clean MEASURE isolation boundary + >=20% GPU floor, frozen
PREREG + node3 prevalidation receipt (with S1 planted-macro rc1 smoke + S2 build data).

## 1. Frozen source identity (one row per file; checked non-tautologically by tool/tests)

| File | sha256 |
|---|---|
| `tools/exl3_lfm3_graph_replay_perf_r1.py` | `1321161e2811cb7d08e8133e87dc1c5b3610315c58e7c87d6043ff103a222836` |
| `tools/exl3_lfm3_graph_replay_perf_r1_probe.cu` | `540bcb92fb6bd674bbc111ae35fcb905946d36a2433ef39dcf0dcc4ab479f446` |
| `tools/exl3_lfm3_graph_replay_perf_r1_phase.py` | `6d1a02978f4b5093f5cf958d51012550995c2c7d4e84ff6cc87c42ef8765428b` |
| `tools/exl3_lfm3_graph_replay_perf_r1_prereg.py` | `19dbdc624912aabe27b7cc431b68757150beebae8ef7b0a30b8d29ee20b23781` |
| `tools/exl3_lfm3_graph_replay_perf_r1_prevalidate.py` | `ce5765ff0618228bae2f2b3bfb67397fa2b07380b8c8270a9e987ef7bd699a7a` |
| `tools/test_exl3_lfm3_graph_replay_perf_r1.py` | `eebb4b44cc903779d3a59b3991a13eb0277faf00ceb8cee26e184918f7c1c9c0` |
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
live PREREG file; PREREG does not hash itself.  No product/quant/precision code or switch changes: only new
harness tools/probe + this doc; the merged graph guards (`hip_graph_guard.hpp`, `exl3_prompt_graph.hpp`), dense
dispatch/integration seam, Wave32 dequant, the unchanged `30685a` `tools/exl3_lfm3_realprefill.py` numeric parity
tool and the merged `45513a` `tools/exl3_lfm3_realprefill_perf_parity_probe.cpp` parity probe (read-only
precomputed CPU w16 cache, parallel setup; compiled by the driver `build` phase) are consumed read-only.

## 2. Frozen fixed prompt / selection / harness design

- **Fixed prompt family:** numeric parity prompt (unchanged 30685a) text `"The capital of France is"`, ids
  `[597, 5205, 302, 3980, 355]`, sha256 of `json.dumps(ids)` =
  `7e0951f683c19a0c7c48ad17b6263833b2081a4be1e61e53086ccbb1878ab3e5`.  **Prefill prompt (frozen):** the same 5
  ids cycled to `pp_tokens=250` (`PERF_PROMPT_IDS = FIXED_PROMPT_IDS * 50`, sha256 of `json.dumps(ids)` =
  `1fab8eee38d520bb98d9b4c282c2f077afdc5710edb318f67192105efdfb649e`), `prefill_repeats=16`,
  `replay_repeats=8`.  Selection manifest `version 1` + `pp_tokens 250` + `prefill_repeats 16` +
  `replay_repeats 8` + ordered `prompt <250 ids>` + ordered `matrix <name>` rows.
- **Canonical pack (NO downloads, read-only):** on node2 the existing W1
  `/home/ctmar/scratch/unbiased-halo/5d640a-path-a-prep/node2-gate/lfm3_q4.exl3pack` (143 expected LFM3 dense
  EXL3 matrices); on node3 prevalidation the deterministic synthetic LFM3 fixture from
  `exl3_lfm3_realprefill.build_fixture_pack()` (13 canonical dense matrices, no real weights).  Expected matrix
  list is computed fail-closed from the pack's embedded LFM3 graph (`expected_matrices`); all `k2` must be even
  (half-step refused); no quant/weight change.
- **Host prepare zone (outside capture):** load canonical pack + selection; resolve every selected dense matrix
  layout; parallel host blob read (`std::thread`, `hardware_concurrency()` capped at 32; records `setup_s`,
  `threads`, `host_pack_load_s`); allocate and H2D-copy every matrix blob into its scheduled device blob
  (`scheduled_blobs_resolved == M`, exact `blob_bytes`; `scheduled_blob_bytes`/`scheduled_blob_max_bytes`
  recorded); allocate stable device input/output/scratch buffers (`d_x`, `d_y`, shared `d_w16`/inner/f32
  scratch) and fixed FP16 activations derived deterministically from the frozen 250-token prompt ids.  All
  pointers are resolved BEFORE `hipStreamBeginCapture` and stay stable for every replay.
- **Capture-safe hooks:** the exact dense-EXL3 prefill projection hook sequence — dequant-once Wave32 device
  hook (`device_dequant_hook`, 3 kernel nodes: inner reconstruct + left/right Hadamard finish) then FP16
  `hipblasGemmEx` (FP32 accumulation, 1 node) — executed only as device work on the captured stream over
  pre-resolved pointers.  Host-only operations (allocation, sync, loader resolution/dynamic load, host H2D/D2H
  copy) are forbidden inside capture by `plan_exl3_graph_zone()` with `allowed_inside_capture == kCaptureOpNone`
  (default rules); any forbidden bit fails closed naming the exact operation and instructing it to move to the
  host prepare zone.
- **Eager path:** fixed-prompt projection sequence runs twice into the eager output buffer (bitwise repeat);
  host hook counters advance exactly `2*M` dequant + `2*M` GEMM across the two parity passes.  Timed eager
  prefill then runs `prefill_repeats` full forwards (warm-up untimed), advancing exactly `M*prefill_repeats`
  dequant + GEMM.
- **Graph path:** identical hook sequence captured into a `hipGraph` (`hipStreamBeginCapture` /
  `hipStreamEndCapture`, thread-local mode), actual captured node count via `hipGraphGetNodes`, checked against
  the 4096-node safe cap / 8192-node hang guard (`validate_exl3_captured_nodes` /
  `validate_graph_node_count`; error text names the `8192-node hang guard`), instantiated
  (`hipGraphInstantiateWithFlags`), pointer stability verified against the captured pointer snapshot, then
  replayed: first replay must be BITWISE equal to eager (`memcmp` on all `T*sum(n)` FP32 outputs; `max_rel <=
  2e-2` also recorded, expected 0), and `replay_repeats=8` replays must be bitwise identical.  Host hook
  counters advance exactly `M` dequant + `M` GEMM during capture and **0** during parity replays and **0**
  during timed graph replay (`graph_replay_dequant_calls == 0`, `graph_replay_gemm_calls == 0`).
- **Throughput MEASURE:** tokens = `pp_tokens * prefill_repeats = 250 * 16 = 4000`.  Timed eager prefill
  (`prefill_repeats` full forwards) and timed graph replay (`prefill_repeats` `hipGraphLaunch` replays) each
  preceded by one untimed warm-up; `eager_s` / `graph_replay_s` wall time with stream sync; `eager_tok_s` /
  `graph_replay_tok_s` finite positive; `speedup = graph_replay_tok_s / eager_tok_s`; load/setup separated from
  measured throughput.
- **Node budget plan:** `Exl3GraphRequest{n_steps=M, exl3_experts_per_step=1, dequant_nodes_per_expert=3,
  gemm_nodes_per_expert=1}` => `planned_nodes == 4*M`; `kHipGraphMaxNodes == 4096`, chunk target `3072`;
  every planned chunk <= 4096 and actual captured node count <= 4096 fail-closed.
- **Pass class:** **MEASURE** (clean/exclusive node2 window; `throughput_claims: true`; sustained >=20% GPU
  floor enforced on the isolated `measure` gpu_gate receipt; isolation/PSI/MemAvail/elapsed recorded).

## 3. Frozen numeric / invariant gates (NEVER relaxed; fix lands in code)

- **Capture/replay bitwise parity:** `graph.eager_vs_replay_bitwise == true`,
  `graph.replay_repeat_bitwise == true`, `graph.eager_repeat_bitwise == true`,
  `graph.parity.repeat_bitwise == true`; eager vs replay `max_rel <= 2e-2` (falsy-zero safe, expected `0.0`) and
  all outputs finite at the 250-token frozen prompt.
- **Throughput gate (MEASURE):** `measure.tokens == 4000`, `pp_tokens == 250`, `prefill_repeats == 16`,
  `eager_s > 0`, `graph_replay_s > 0`, `eager_tok_s > 0`, `graph_replay_tok_s > 0` (all finite, tok/s equals
  tokens/time within 2%), `min_speedup == 0.95`, `speedup_ok == true`, `throughput_ok == true`,
  `graph_replay_tok_s >= 0.95 * eager_tok_s` (no material regression; exact speedup recorded for ROI),
  measure eager hooks `== M*prefill_repeats`, graph-replay hooks `== 0`.
- **Node budget guard:** `node_cap == 4096`, `hang_guard_nodes == 8192`, `chunk_target == 3072`,
  `planned_nodes == 4*M`, `1 <= planned_chunks`, `M <= captured_nodes <= 4096`,
  `nodes_within_cap == node_guard_ok == true`; planner refuses an oversized step with the `8192-node hang guard`
  diagnostic and `validate_exl3_captured_nodes(4097)` / `(8192)` refuse fail-closed.
- **Capture-safe hooks / scheduled blobs / pointer stability:** `capture_safe == true`,
  `capture_zone.host_ops_inside_capture == 0`, `capture_zone.capture_ops_refused_all == true`,
  `scheduled_blobs_ok == true`, `setup.prepare_zone_ok == true`, `setup.scheduled_blobs_resolved == M`,
  `pointer_stability_verified == true`, hook counters `eager 2*M/2*M`, `capture M/M`, `replay 0/0`,
  `parity.dequant_once == true`, per-matrix-per-pass dequant/gemm == 1.
- **Numeric token/logit parity (unchanged 30685a gate embedded as `numeric_parity`):** `executed == true`;
  both arms finite; `repeat_bitwise == true`; accept = `token_parity == true` OR `logits_rel <= 1e-3`
  (falsy-zero safe); `dequant_calls == gemm_calls == expected_matrices`; `scheduled_rows >= 1`;
  30685a runtime (13) + planted (4 rc=1) negctls all pass; pack sha matches.
- **Clean MEASURE isolation + GPU floor:** one driver-owned isolation boundary wraps the full GPU span
  `parity` + `planted` + `measure` (`phase_scope:"parity_planted_measure"`, `covered_phases` exact 3, `finally`
  exit/HUD restore); `measure` refuses fail-closed unless the driver sets `EXL3_GRAPH_REPLAY_PERF_R1_ISOLATED=1`;
  the isolated `measure` gpu_gate receipt MUST show `exit_code == 0`, `samples_n >= 1`,
  `psi_mem_avg10_max <= 5.0`, `mem_available_min_gib >= 2.0`, `gpu_busy_pct.mean >= 20.0`,
  `gpu_active_ratio >= 0.5` (wrapped with `--min-gpu-pct 20.0 --low-util-mean 20.0`) and no `LOW_GPU_UTIL` /
  `NO_GPU_SENSOR` / `LOW_GPU_ACTIVE_RATIO` flags.  Outer `driver-all` gpu_gate wrapper is non-measured
  (`outer_gpu_gate_receipt_role:"non_measured_outer_wrapper_build_plus_measure_not_floor_gated"`).
- **Fail-closed negctls (named):**
  - 19 graph-probe runtime cases, each refused inside the probe: `missing_pack`, `truncated_pack`,
    `missing_selection`, `empty_selection`, `duplicate_selection`, `bad_prompt_token`, `missing_matrix`,
    `half_step_refused`, `non_finite_output_rejected`, `short_scheduled_blob`, `missing_scheduled_blob`,
    `capture_zone_host_op_refused`, `pointer_invalidation_refused`, `node_budget_exceeded_refused`,
    `replay_parity_mismatch_refused`, `bad_geometry_dequant`, `bad_prefill_repeats_refused`,
    `nonpositive_throughput_refused`, `speedup_regression_refused`.
  - 8 graph-probe planted compile macros (each binary MUST exit **rc=1**):
    `STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_PERF_R1_ALLOW_CAPTURE_ZONE_HOST_OP`,
    `STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_PERF_R1_SKIP_POINTER_STABILITY`,
    `STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_PERF_R1_ALLOW_SHORT_SCHEDULED_BLOB`,
    `STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_PERF_R1_SKIP_NODE_GUARD`,
    `STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_PERF_R1_SKIP_REPLAY_BITWISE`,
    `STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_PERF_R1_SKIP_GRAPH_PARITY`,
    `STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_PERF_R1_SKIP_SPEEDUP_GATE`,
    `STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_PERF_R1_SKIP_THROUGHPUT_POSITIVE`.
  - plus the 4 unchanged `30685a` parity planted binaries, each **rc=1**.
  - Node3 S1 literal planted-macro rc1 smoke: each staged `-D<macro>` binary run host-only `--negctl-smoke`
    MUST exit rc=1; normal staged probe MUST exit rc=0 (recorded `planted_macro_rc1_smoke` in prevalidation).
- **Switches / docs:** `python3 tools/check_switches.py .` PASS **852 registered == 852 literal reads, ceiling
  852, zero new env switches** (probe/benchmark CLI/env-free tooling outside include/src/frontend); doc citations
  PASS.
- **Pinned single-kit SDK + node3 compile-only hipcc + parallel setup_s/threads:** single resolved SDK root
  (`ROCM_PATH` then `HIPCC` kit then pinned `/home/ctmar/rocm/install`; no `/opt/rocm` literals), recording
  `sdk_root`, `hipcc`, `hipcc_version`, `link_flags`; no SDK mixing.  Node3 compile-only hipcc pass via
  `hipcc-prep-check.py --machine ""` records `hipcc_compile_only` + `sdk_fields` + runtime-resolved libhipblas
  negctl; parallel setup `setup_s > 0`/`threads >= 1`.
- **Node3 -j6 prebuild staging + S1/S2 data:** `ROCM_PATH=~/scratch/house/node3-rocm-devkit/install
  BUILD_JOBS=6 python3 tools/exl3_lfm3_graph_replay_perf_r1_phase.py --phase build --root "$PWD"
  --build-dir ~/scratch/unbiased-halo/88d1a3-lfm3-graph-replay-perf-r1/prebuild/bin --gate-out
  ~/scratch/unbiased-halo/88d1a3-lfm3-graph-replay-perf-r1/prebuild` under
  `systemd-run --user --scope -p MemoryMax=16G nice -n 19`, jobs capped at 6; stages 14 binaries (graph probe +
  8 planted; parity probe + 4 planted) with `SHA256SUMS`; `build_phase.json` records
  `compile_cmd`/`compile_s`/`prebuild_s`/`jobs<=6`/staged bins.  Prevalidation receipt records `s1_receipt`
  (`ok:true`, probe/test/negctl results) and `s2_build_data` (`n_tu`, `est_wall_s`, `build_cmd`, `s1_receipt`).
  Node2 authoritative full_compile remains link/verify + clean MEASURE gate.
- **Two-role prevalidation fix (cold-review REWORK amendment):** `prevalidate.py` is role-aware (`--host-role
  auto|node3|node2`, auto = node2 on node2 host else node3).  Node3 role enforces the node3 -j6 prebuild
  manifest, 14 staged binaries + SHA256SUMS and the literal planted-macro rc1 smoke.  **Node2 role** (frozen
  step-1 `--prevalidate` on node2) does NOT require node3 scratch paths: it validates the sha-bound node3 S1
  receipt (kind/host==node3/ok/prereg_sha256/tool+probe+phase+driver+prevalidate+test script shas, node3
  prebuild 14 bins + jobs 1..6, 8/8 planted-macro rc1 + normal rc0, hipcc_compile_only, sdk_fields,
  parallel_setup) AND the node2 build outputs (`build_phase.json`: ok=true, 14 binaries rc0 with on-disk
  sha256 match, compile_s/prebuild_s/compile_cmd/jobs/sdk fields), plus running-node hipcc_compile_only/sdk
  fields/unit tests/switches/docs.  The node3 S1 receipt is synced sha-bound to node2 at
  `~/house/receipts/prevalidation/88d1a3-s1-<tool_sha[:8]>-node3.json` and
  `~/scratch/unbiased-halo/88d1a3-lfm3-graph-replay-perf-r1/prevalidation/node3-s1-<tool_sha>.json` (or passed
  via `--node3-s1-receipt` / `NODE3_S1_RECEIPT`); driver `run_prevalidate` passes
  `--node2-build-receipt <gate_out>/build_phase.json` and accepts the receipt only when
  `host_role/ok/s1_receipt/node3_s1_receipt/node2_build` are all true.  Phase `measure` also re-hashes the
  `--pack` and refuses on `pack_sha256` mismatch against the frozen selection.

## 4. Upstream / forged-path comparison (design source, attribution, license)

Standing principle (roadmap `docs/ROADMAP-v0.6.0.md`): for a proven gap, first adapt the proven
upstream/community implementation on this hardware rather than reinventing.  **No external source was copied or
downloaded into this tree; no network fetch / clone was performed** (PA GO required before any external
download).  Attribution/license headers are carried in the new probe file header.

| Source (project / file) | Pinned commit | License | Design elements | How adapted here |
|---|---|---|---|---|
| `vcruz305/exllamav3-amd` `README.strix-halo.md` (earlier gfx1151 Strix Halo EXL3 port; watermark `e00ee9e2a`, recorded in `~/house/jigs/state/upstream-watermarks.json`) | `e00ee9e2a` | MIT (per `~/house/deploy/upstreams.yaml`; attribution required) | gfx1151 EXL3 dense projection path + device-resident weight blobs / pre-staged dequant path | Harness models the dense-EXL3 prefill projection path over pre-resolved scheduled device blobs; no vendor file edited or copied |
| `turboderp-org/exllamav3` `master` (active upstream EXL3 + ROCm codec anchor) | `4a6d9e225` (watermark) | MIT (per upstreams.yaml) | EXL3 format/codec reference | consumed only through existing repo format loader/parity; unchanged |
| `CarouselAether/rocm_exl3` | **unresolved locally** — no local clone; exact commit resolution requires clone/network fetch -> **pending PA GO**; no source copied | verify before any reuse (no source copied here) | ROCm EXL3 reference implementation (fused decode/staging/cache family) | Design-family reference only; no source copied, no threshold/fixture derived from it |

Honest scope note: this card does **not** add a new kernel or change precision/quantization; it is a
throughput+parity MEASURE harness for capturing the existing merged dense-EXL3 prefill dequant-once + FP16 GEMM
hook pipeline in a HIP graph with capture-safe scheduled device blobs and the existing 4096/8192 node budget
guard, comparing eager vs graph replay prefill throughput on the existing W1/LFM3 pack.  No real weights/downloads
on node3; no real-model quality claim beyond embedded unchanged 30685a numeric parity.

## 5. Frozen gate receipt schema (validator `tools/exl3_lfm3_graph_replay_perf_r1.py`)

- Top-level: `ok:true`, `gate:"exl3-lfm3-graph-replay-perf-r1"`, `mode:"MEASURE"`, `pass_class:"MEASURE"`,
  `throughput_claims:true`, `model_config` exact LFM3 geometry, `fixed_prompt` (5-token numeric prompt),
  `perf_prompt` (250-token frozen family + sha256), `pack_sha256`/`selection_sha256` 64-hex, `prereg_sha256`
  equal live PREREG sha.
- `graph`: `{ok:true, mode:"MEASURE", isolation_verified:true, setup_s>0, threads>=1, matrices:M, elapsed_s>=0,
  node_cap:4096, hang_guard_nodes:8192, chunk_target:3072, planned_nodes==4*M, planned_chunks>=1,
  M<=captured_nodes<=4096, capture_safe:true, nodes_within_cap:true, node_guard_ok:true,
  graph_nodes_query_ok:true, graph_instantiate_ok:true, pointer_stability_verified:true,
  scheduled_blobs_ok:true, eager_vs_replay_bitwise:true, replay_repeat_bitwise:true,
  eager_repeat_bitwise:true, replay_repeats:8, capture_zone:{host_ops_inside_capture:0,
  capture_ops_refused_all:true, capture_safe:true}, hooks:{eager_dequant_calls:2M, eager_gemm_calls:2M,
  capture_dequant_calls:M, capture_gemm_calls:M, replay_dequant_calls:0, replay_gemm_calls:0},
  setup:{threads, setup_s, host_pack_load_s>0, device_load_s>0, scheduled_blobs_resolved:M,
  scheduled_blob_bytes>0, scheduled_blob_max_bytes>0, prepare_zone_ok:true},
  parity:{matrices:M, tokens:250, 0<=max_rel<=2e-2, tolerance:2e-2, finite:true, repeat_bitwise:true,
  eager_vs_replay_bitwise:true, replay_repeat_bitwise:true, eager_repeat_bitwise:true, dequant_once:true,
  dequant_calls_per_matrix_per_pass:1, gemm_calls_per_matrix_per_pass:1},
  probe:{ok:true, rc:0, checks>=1, failed:0}, probe_negctls:{ok:true, runtime:[19 named ok:true],
  planted:[8 named rc:1 ok:true]}}`.
- `measure`: `{pp_tokens:250, prefill_repeats:16, tokens:4000, eager_s>0, graph_replay_s>0,
  eager_tok_s>0, graph_replay_tok_s>0, speedup>0, min_speedup:0.95, speedup_ok:true, throughput_ok:true,
  eager_dequant_calls==eager_gemm_calls==M*16, graph_replay_dequant_calls==graph_replay_gemm_calls==0}`.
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
  `outer_gpu_gate_receipt:"exl3-lfm3-graph-replay-perf-r1--driver-all.json"` +
  `outer_gpu_gate_receipt_role:"non_measured_outer_wrapper_build_plus_measure_not_floor_gated"`.
- Validator is falsy-zero safe (`max_rel == 0.0`, `logits_rel == 0.0` accepted) and refuses NaN/Inf/negative/
  threshold exceedance, wrong node caps/counters/hooks, non-bit-identical flags, missing/extra named negctls,
  stale/mismatched shas, non-full_compile admission, PSI/mem/GPU-floor failures, missing/present isolation
  fields, wrong speedup/measure hooks, and bad outer receipt name/role.

## 6. One-command scripted pass + prevalidation plan

Two-step receipt flow (frozen): step 1 `--prevalidate` writes `gate_out/prevalidation_receipt.json`
(`compile_mode:"full_compile"`, `admission_ready:true`, `prereg_sha256`, bound driver/probe shas); step 2 `--stage
all` consumes it via `--prevalidation-receipt` (or the `gate_out` default path) and emits the validated gate
receipt.

```bash
# step 1: BUILD-slot full_compile prevalidation (writes gate_out/prevalidation_receipt.json)
ssh node2 'timeout --kill-after=5 2400 python3 ~/house/jigs/node2-run.py --mode script --max-jobs 4 --timeout 2100 -- python3 ~/house/jigs/gpu_gate.py --gate exl3-lfm3-graph-replay-perf-r1 --phase driver-prevalidate --out ~/scratch/house/node2-gpu-gates -- python3 <NODE2_ROOT>/tools/exl3_lfm3_graph_replay_perf_r1_prereg.py --window-ack <GO-id> --prevalidate --work /tmp/exl3_lfm3_graph_replay_perf_r1_node2 --gate-out ~/scratch/house/node2-gpu-gates'
# step 2: frozen one-command MEASURE pass (writes exl3-lfm3-graph-replay-perf-r1-gate-receipt.json)
ssh node2 'timeout --kill-after=5 3000 python3 ~/house/jigs/node2-run.py --mode script --max-jobs 4 --timeout 2700 -- python3 ~/house/jigs/gpu_gate.py --gate exl3-lfm3-graph-replay-perf-r1 --phase driver-all --out ~/scratch/house/node2-gpu-gates -- python3 <NODE2_ROOT>/tools/exl3_lfm3_graph_replay_perf_r1_prereg.py --window-ack <GO-id> --stage all --prevalidation-receipt ~/scratch/house/node2-gpu-gates/prevalidation_receipt.json --work /tmp/exl3_lfm3_graph_replay_perf_r1_node2 --gate-out ~/scratch/house/node2-gpu-gates'
```

- Driver phases: `build` (parallel pinned-SDK hipcc gfx1151 graph replay perf R1 probe + 8 planted binaries +
  g++ 30685a parity tool with merged 45513a `exl3_lfm3_realprefill_perf_parity_probe.cpp` + 4 parity planted
  binaries, outside isolation) -> ONE driver-owned clean isolation boundary (enter/HUD-stop -> `parity` (30685a
  real-pack parity tool; freezes selection) -> `planted` (8 graph + 4 parity planted binaries each rc=1) ->
  `measure` (graph replay perf R1 probe; eager-vs-graph-replay throughput + bitwise parity + node guard,
  negctls) -> exit/HUD-start; `covered_phases:["parity","planted","measure"]`) -> `gate` (aggregate receipt
  validated fail-closed, outside isolation).
- Node3 light prevalidation (NO GPU/real weights/heavy node3 compile):
  `python3 tools/exl3_lfm3_graph_replay_perf_r1_prevalidate.py` writes script-sha-keyed receipt under
  `~/scratch/unbiased-halo/88d1a3-lfm3-graph-replay-perf-r1/prevalidation/` +
  `~/house/receipts/prevalidation/` (`compile_mode:"lightweight_node3_prevalidation"`,
  `admission_ready:false`, `pass_class:"MEASURE"`, `s1_receipt` ok + `planted_macro_rc1_smoke` + `s2_build_data`).
  Node2 step-1 `--prevalidate` invokes the same script in node2 role: it verifies the synced sha-bound node3 S1
  receipt + node2 `build_phase.json` instead of node3-local prebuild paths (`node3_s1_receipt`,
  `node2_build`, `planted_macro_rc1_smoke` copied from the verified node3 receipt; `s2_build_data` carries node2
  compile_s/prebuild_s/jobs/build_cmd + node3 S1 receipt path/sha).
  Evidence: py_compile, unittest zero skips, switches 852, doc citations, frozen PREREG hashes,
  fixture determinism + selection, aggregate/probe receipt round-trip + falsy-zero + mutations, missing/truncated
  pack refusal, `hipcc_compile_only` auto-local, pinned `sdk_fields` + runtime-resolved libhipblas negctl,
  parallel setup `setup_s`/`threads`, node3 -j6 prebuild staging (14 binaries + SHA256SUMS +
  compile_cmd/compile_s/prebuild_s/jobs), S1 planted-macro rc1 smoke.  Only the node2 BUILD-slot driver
  `--prevalidate` emits `compile_mode:"full_compile"`, `admission_ready:true`.
- Resource safety: host/Python checks + synthetic fixture only; gfx1151 probe runs in the coordinator's approved
  node2 MEASURE window (clean/isolation, no downloads/real-weight mutation); abort on PSI memory avg10 >5.0 or
  MemAvailable <2.0 GiB; teardown `/tmp/exl3_lfm3_graph_replay_perf_r1_*` unless `--keep-work`; receipts under
  `--gate-out`.
- Cold review before any node2 BUILD/MEASURE admission; no node2 GPU/perf claim is made by this node3 prep.
