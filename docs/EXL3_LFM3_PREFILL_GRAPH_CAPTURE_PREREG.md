# FROZEN PREREG — UnbiasedHalo `1082f7` [exl3-lfm3-prefill-graph-capture]

Status: **FROZEN PREREG + prep landed on node3 (light edits + host-only python/g++ synthetic-fixture checks +
node3 compile-only hipcc pass on the `.cu` probe; node3 CPU prebuild staging of all 12 harness binaries at -j6 on
the node3 ROCm devkit recorded in the prevalidation receipt; NO node2 GPU/merge/done, NO real weights/downloads,
NO external clone); node2 BUILD-slot authoritative full_compile prevalidation + clean FUNCTIONAL gate NOT RUN.**
Branch `feat/1082f7-lfm3-prefill-graph-capture` off UH main `e3c21e495`; worktree
`/home/ctmar/work/wt/unbiased-halo/1082f7-lfm3-prefill-graph-capture`; scratch
`/home/ctmar/scratch/unbiased-halo/1082f7-lfm3-prefill-graph-capture`.  No `.codegraph/` in this repo (targeted
`rg`/reads only; flagged in handoff).

Card: **graph capture/replay bitwise parity harness for the LFM3 dense-EXL3 prefill path** (quality-neutral,
FUNCTIONAL correctness pass; NO throughput claim): capture-safe hooks + scheduled device blobs resolved in the
host prepare zone, eager->replay outputs bitwise equal, replay repeat bitwise, node budget guard (4096-node safe
cap / ROCm 7.14.1 8192-node hang guard), fixed prompt, numeric token/logit parity <= 1e-3, fail-closed
capture-zone / pointer-invalidation / scheduled-blob negctls rc1, switches 852/docs PASS, forged upstream refs
cited, `hipcc-prep-check` auto-local + parallel `setup_s`/threads + pinned SDK, frozen PREREG + node3
prevalidation receipt.

## 1. Frozen source identity (one row per file; checked non-tautologically by tool/tests)

| File | sha256 |
|---|---|
| `tools/exl3_lfm3_prefill_graph_capture.py` | `13412aee94bf8e391fddfe54ed8b37c73c2a7be405c13a62855b9a0d38ac444d` |
| `tools/exl3_lfm3_prefill_graph_capture_probe.cu` | `2312499adb4de4580a0921701cbfd03e99d742e64a5f0be650f709041b70ec35` |
| `tools/exl3_lfm3_prefill_graph_capture_phase.py` | `7ba12a1342a4142ea138bb7ab1f3c51c6de2cbf1115a9427e36b636ee11e670a` |
| `tools/exl3_lfm3_prefill_graph_capture_prereg.py` | `f42da99c9c910224bb8c8bf091cb1845d631e94ce0c234220609f684af9c03f6` |
| `tools/exl3_lfm3_prefill_graph_capture_prevalidate.py` | `a99acccfea497b25a9c42a0e4ec013aa914190bcac704a00294a5acf6c76204f` |
| `tools/test_exl3_lfm3_prefill_graph_capture.py` | `7145f31b07156a469ce7ab9390979cad09e4aa097519872ef146a688b2db46e3` |
| `include/strata/core/hip_graph_guard.hpp` | `8a08f0684ee42712847b29685e9397f8a1fbc3f75555c1f4d08cb60d9dd13e0c` |
| `include/strata/prefill/exl3_prompt_graph.hpp` | `00466835c6a17f070e6e8f88001fb452fc763d20c2334245f3f9daf22205f79b` |
| `include/strata/prefill/exl3_dense_dispatch.hpp` | `f7b00168bcdb96eee0e91b7697530b2d8c9760866aad1b6b5ea5e11f2d4da70a` |
| `include/strata/prefill/exl3_integration.hpp` | `46d1365c5ca6af470e49074a9da6bc95fe683dcc478f4da203f7c67b91fdba53` |
| `include/strata/prefill/exl3_lfm3_model_attach.hpp` | `356f7d68f18ee15b29fc2ef436d116119f50bcafeb6cfd5047addaa059e4f06a` |
| `include/strata/prefill/exl3_dense_loader_host.hpp` | `204b8c01d6907bb6c0bc1cd5adfcf5b5e748f78074a038bbc1811bc90a171ce6` |
| `include/strata/prefill/exl3_dense_wiring.hpp` | `0d9181678619bf4fdc986643c61038f2cf4ff0f1c4db20312eebcd9c4f203316` |
| `include/strata/prefill/exl3_prefill_wiring.hpp` | `ea999eaae80d68dfacbf9a32202a8452de83fbcedb37c0dd081ce399497c79ff` |
| `include/strata/prefill/exl3_prompt.hpp` | `2dd478b4baa10324e6650ca81de39a707625e22f19c939c5b09902f56628d3a3` |
| `include/strata/kernels/exl3_dense_dequant_f16.hpp` | `9fcfb27401db1df12dd34a1e3f750fefdfa5276be657b27ac900251ee08f5e38` |
| `src/prefill/exl3_lfm3_model_attach.cpp` | `4383cdc2316c79b241a98c7c7a3603565fa71733aeecd30f7db534b815526d76` |
| `src/prefill/exl3_dense_loader_host.cpp` | `aa1ca3550a33390ff51caa42f783c21aa2d1c494053ac51cfd62930d155665e9` |
| `src/prefill/exl3_dense_wiring.cpp` | `65038984677271f5e3a7bd97568d396f279fc3f2234e2c4fd36ceeedfc1ecebd` |
| `src/prefill/exl3_dense_dispatch.cpp` | `1be563e5d11e746e15f347d63ea236910431ef1d58fde4164ca0215e699d867b` |
| `src/prefill/exl3_dense_callsite.cpp` | `d1b03cd99cdad18be61dda5478d60bbdf9a60683eff950253fd4f4f4a6701e1a` |
| `src/prefill/exl3_prefill_wiring.cpp` | `2545424300dba402eee2a7c1ea936e2a22ad6e6660d7c157fa3bdb6393982bde` |
| `src/prefill/exl3_integration.cpp` | `137d4c684c3ad55b1b452db627856937ab20d9c67223606e60a23549be2cb2c7` |
| `src/prefill/exl3_prompt.cpp` | `3964b11540780b72dd5b1b36733ba20346e993a295c8acf3623ae9ecba0fbf77` |
| `src/core/exl3_loader.cpp` | `7bd7e04dd8d9c3f7ea60278bbe8d44ff036bb64551a862349114855f09e94acd` |
| `src/core/exl3_pack.cpp` | `c18dc9c6c87e0a6e1700b217e32e2703f37f91d63b97e9eff5cee0b66a03712e` |
| `src/kernels/exl3_dense_dequant_f16.cu` | `99ef3b05625bd924abc9fa77ef87888816853931de2254de64438a850e55464f` |
| `src/kernels/exl3_wave32.cu` | `2e97f7491f522c6c9f140297ce9772d38df2d7c28acd792cbfd1d09418ac4511` |
| `tools/exl3_lfm3_realprefill.py` | `c2f0b75a943d97643cf8ec951ed97191b31871d8435ac21ae1d3cf7ac0756078` |
| `tools/exl3_lfm3_realprefill_perf_parity_probe.cpp` | `64bff3aec01db40feed333f8c6bd2252b9ed43ff99255208c307d8c8757e6804` |
| `tools/exl3_lfm3_realprefill_probe.cpp` | `9aa13ec179ef971e349bb829b3af7d52ed54f2f98d6eb2543eccfa327cb744a9` |
| `docs/EXL3_LFM3_REALPREFILL_PARITY_PREREG.md` | `6d0521ff8e4131b5cda08f12fe3b332b3602a6d7403c92190c395a03d7e821a8` |


PREREG sha256 is bound separately in the prevalidation receipts as both top-level `prereg_sha256` and
`scripts.prereg.sha256` (PREREG does not hash itself); the aggregate gate receipt copies it into
`prevalidation.prereg_sha256` and the validator requires it to equal the live frozen PREREG sha256.

**Actual compiled parity probe provenance (frozen, read-only):** the `parity` phase compiles and runs the
merged `45513a` parallel perf_parity probe `tools/exl3_lfm3_realprefill_perf_parity_probe.cpp`
(sha `64bff3aec01db40feed333f8c6bd2252b9ed43ff99255208c307d8c8757e6804`) together with the unchanged `30685a`
parity tool `tools/exl3_lfm3_realprefill.py`.  That probe is a parallelized variant of the `30685a` probe:
its `parity_dequant_hook` memcpys a precomputed CPU `w16` cache materialized once in parallel setup (not a
per-forward device dequant), while emitting the same logits/negctl schema consumed by the `30685a` validator.
The original `tools/exl3_lfm3_realprefill_probe.cpp` row is kept as reference provenance only (NOT compiled by
this harness).  The graph probe `tools/exl3_lfm3_prefill_graph_capture_probe.cu` is the new capture/replay
probe.  No product/quant/precision code or switch changes: only new harness tools/probe + this doc; the merged
graph guards (`hip_graph_guard.hpp`, `exl3_prompt_graph.hpp`), dense dispatch/integration seam, Wave32 dequant
and the unchanged `30685a` tool / `45513a` perf_parity probe are consumed read-only.

## 2. Frozen fixed prompt / selection / harness design

- **Fixed prompt (unchanged `30685a`):** text `"The capital of France is"`, token ids
  `[597, 5205, 302, 3980, 355]`, sha256 of `json.dumps(ids)` =
  `7e0951f683c19a0c7c48ad17b6263833b2081a4be1e61e53086ccbb1878ab3e5`.  Prefill token count `prompt_tokens=5`,
  `parity_tokens=5`, `replay_repeats=8` (frozen; selection manifest `version 1` + `prompt 597 5205 302 3980 355`
  + ordered `matrix <name>` rows).  Numeric token/logit parity is owned unchanged by the `30685a` tool
  (`token_parity` OR `logits_rel <= 1e-3`, both arms finite, repeat bitwise, dequant-once counters,
  `scheduled_rows >= 1`), driven by the frozen `45513a` parallel perf_parity probe (precomputed CPU w16 cache
  hook; read-only provenance above).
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
  recorded); allocate stable device input/output/scratch buffers (`d_x`, `d_y`, shared `d_w16`/inner/f32 scratch)
  and fixed FP16 activations derived deterministically from the fixed prompt ids.  All pointers are resolved
  BEFORE `hipStreamBeginCapture` and stay stable for every replay.
- **Capture-safe hooks:** the exact dense-EXL3 prefill projection hook sequence — dequant-once Wave32 device
  hook (`device_dequant_hook` / `dequant_dense_f16_device`, 3 kernel nodes: inner reconstruct + left/right
  Hadamard finish) then FP16 `hipblasGemmEx` (FP32 accumulation, 1 node) — executed only as device work on the
  captured stream over pre-resolved pointers.  Host-only operations (allocation, sync, loader resolution/dynamic
  load, host H2D/D2H copy) are forbidden inside capture by `plan_exl3_graph_zone()` with
  `allowed_inside_capture == kCaptureOpNone` (default rules); any forbidden bit fails closed naming the exact
  operation and instructing it to move to the host prepare zone.
- **Eager path:** the fixed-prompt projection sequence runs twice into the eager output buffer (bitwise repeat).
  Host hook counters advance exactly `2*M` dequant + `2*M` GEMM across the two eager passes.
- **Graph path:** the identical hook sequence is captured into a `hipGraph` (`hipStreamBeginCapture` /
  `hipStreamEndCapture`, thread-local mode), actual captured node count queried via `hipGraphGetNodes`, checked
  against the 4096-node safe cap / 8192-node hang guard (`validate_exl3_captured_nodes` /
  `validate_captured_node_count`; error text names the `8192-node hang guard`), instantiated
  (`hipGraphInstantiateWithFlags`), pointer stability verified against the captured pointer snapshot (scheduled
  blob table + x/w16/y), then replayed: first replay must be BITWISE equal to eager (`memcmp` on all `T*sum(n)`
  FP32 outputs; `max_rel <= 2e-2` also recorded, expected 0), and `replay_repeats=8` replays must be bitwise
  identical.  Host hook counters advance exactly `M` dequant + `M` GEMM during capture and **0** during replay
  (`replay_dequant_calls == 0`, `replay_gemm_calls == 0`), proving the graph carries the device work.
- **Node budget plan:** `Exl3GraphRequest{n_steps=M, exl3_experts_per_step=1, dequant_nodes_per_expert=3,
  gemm_nodes_per_expert=1}` => `planned_nodes == 4*M`; `kHipGraphMaxNodes == 4096`, chunk target `3072`;
  every planned chunk <= 4096 and the actual captured node count <= 4096 fail-closed.
- **Pass class:** **FUNCTIONAL** (deterministic graph capture/replay correctness; `throughput_claims: false`;
  NO GPU utilization floor enforced, no tok/s claim; isolation/PSI/MemAvail/elapsed recorded).
- **Isolation scope:** ONE driver-owned node2 test-mode enter + node1 HUD stop wraps the FULL GPU span
  `parity` + `planted` + `graph` (parity GPU forward and planted binaries execute GPU work, including
  `bad_geometry_dequant` allocations/dequant); `phase_scope="parity_planted_graph"`, enter before parity and
  cleanup exit/HUD restore in `finally` after graph.  `build` (node2 BUILD slot) and `gate` assembly run
  outside isolation.

## 3. Frozen numeric / invariant gates (NEVER relaxed; fix lands in code)

- **Capture/replay bitwise parity:** `graph.eager_vs_replay_bitwise == true`,
  `graph.replay_repeat_bitwise == true`, `graph.eager_repeat_bitwise == true`,
  `graph.parity.repeat_bitwise == true`; eager vs replay `max_rel <= 2e-2` (falsy-zero safe, expected `0.0`) and
  all outputs finite.
- **Node budget guard:** `node_cap == 4096`, `hang_guard_nodes == 8192`, `chunk_target == 3072`,
  `planned_nodes == 4*M`, `1 <= planned_chunks`, `M <= captured_nodes <= 4096`,
  `nodes_within_cap == node_guard_ok == true`; planner refuses an oversized step with the `8192-node hang guard`
  diagnostic and `validate_exl3_captured_nodes(4097)` / `(8192)` refuse fail-closed.
- **Capture-safe hooks / scheduled blobs / pointer stability:** `capture_safe == true`,
  `capture_zone.host_ops_inside_capture == 0`, `capture_zone.capture_ops_refused_all == true`,
  `scheduled_blobs_ok == true`, `setup.prepare_zone_ok == true`, `setup.scheduled_blobs_resolved == M`,
  `pointer_stability_verified == true`, hook counters `eager 2*M/2*M`, `capture M/M`, `replay 0/0`,
  `parity.dequant_once == true`, per-matrix-per-pass dequant/gemm == 1.
- **Numeric token/logit parity (unchanged 30685a tool; frozen 45513a parallel perf_parity probe):**
  `executed == true`; both arms finite; `repeat_bitwise == true`; accept = `token_parity == true` OR
  `logits_rel <= 1e-3` (falsy-zero safe); `dequant_calls == gemm_calls == expected_matrices`;
  `scheduled_rows >= 1`; 30685a runtime (13) + planted (4 rc=1) negctls all pass; pack sha matches.
- **Fail-closed negctls (named):**
  - 16 graph-probe runtime cases, each refused inside the probe: `missing_pack`, `truncated_pack`,
    `missing_selection`, `empty_selection`, `duplicate_selection`, `bad_prompt_token`, `missing_matrix`,
    `half_step_refused`, `non_finite_output_rejected`, `short_scheduled_blob`, `missing_scheduled_blob`,
    `capture_zone_host_op_refused`, `pointer_invalidation_refused`, `node_budget_exceeded_refused`,
    `replay_parity_mismatch_refused`, `bad_geometry_dequant`.
  - 6 graph-probe planted compile macros (each binary MUST exit **rc=1**):
    `STRATA_NEGCTL_EXL3_LFM3_PREFILL_GRAPH_ALLOW_CAPTURE_ZONE_HOST_OP`,
    `STRATA_NEGCTL_EXL3_LFM3_PREFILL_GRAPH_SKIP_POINTER_STABILITY`,
    `STRATA_NEGCTL_EXL3_LFM3_PREFILL_GRAPH_ALLOW_SHORT_SCHEDULED_BLOB`,
    `STRATA_NEGCTL_EXL3_LFM3_PREFILL_GRAPH_SKIP_NODE_GUARD`,
    `STRATA_NEGCTL_EXL3_LFM3_PREFILL_GRAPH_SKIP_REPLAY_BITWISE`,
    `STRATA_NEGCTL_EXL3_LFM3_PREFILL_GRAPH_SKIP_GRAPH_PARITY`.
  - plus the 4 parity planted macro binaries (30685a macro set compiled into the frozen 45513a perf_parity
    probe), each **rc=1**.
- **Switches / docs:** `python3 tools/check_switches.py .` PASS **852 registered == 852 literal reads, ceiling
  852, zero new env switches** (probe/benchmark CLI/env-free tooling outside include/src/frontend); doc citations
  PASS.
- **Pinned single-kit SDK + node3 compile-only hipcc + parallel setup_s/threads (MANDATORY):**
  - Probe compile uses one resolved SDK root (`ROCM_PATH` then `HIPCC` kit then pinned
    `/home/ctmar/rocm/install`; no `/opt/rocm` literals), recording `sdk_root`, `hipcc`, `hipcc_version`,
    `link_flags`; no SDK mixing.
  - Before any node2 BUILD slot, the `.cu` probe MUST pass node3 compile-only hipcc via the auto-local jig
    (`--machine ""`, never remote):
    `python3 ~/house/jigs/hipcc-prep-check.py --machine "" --root "$PWD" --probe tools/exl3_lfm3_prefill_graph_capture_probe.cu --json --out ~/scratch/unbiased-halo/1082f7-lfm3-prefill-graph-capture/prevalidation/hipcc_compile_only_<probe_sha>.json`.
    Receipt records `hipcc_compile_only` `{ok:true, probe_sha256==live probe sha, kit:"TheRock-7.14.1",
    offload_arch:"gfx1151", mode:"compile_only_fsyntax_only", ...}` + `sdk_fields` `{sdk_root, hipcc,
    hipcc_version, libhipblas_soname, libhipblas_realpath, runtime_resolved_libhipblas,
    negctl_runtime_resolved_libhipblas:{ok, under_sdk_root, not_under_opt_rocm, soname_matches},
    source_prep_root_consistent}`; runtime-resolved libhipblas negctl links/runs tiny `hipblasCreate` against
    the SAME SDK root with `LD_LIBRARY_PATH` stripped.
  - Parallel setup: probe uses `std::thread` with `hardware_concurrency()` capped at 32 to read all selected
    matrix blobs concurrently; probe JSON + graph/parity receipts + node3 prevalidation record `setup_s > 0` and
    `threads >= 1` (`parallel_setup` block; node3 threadpool blob-read probe + probe source feature checks).
  - Node3 CPU prebuild staging (PA node3 utilization directive): all 12 harness binaries (parity probe + 4 parity
    planted + gfx1151 graph probe + 6 graph planted, direct-to-binary, no separate objects) are prebuilt on
    node3 at full width `-j6` with `nice -n 19` / `MemoryMax=16G` using the node3 ROCm devkit
    (`~/scratch/house/node3-rocm-devkit/install`) and the `node3-build.sh` environment/verify wrapper; staged
    under `~/scratch/unbiased-halo/1082f7-lfm3-prefill-graph-capture/staging/{bin,gate_out}` with `SHA256SUMS`.
    Prevalidation receipt records `prebuild:{present, ok, compile_cmd, compile_s, prebuild_s, jobs=6, jobs_cap:6,
    staged_binaries:[{name, sha256} x12], staged_objects:[], staged_dir, sdk_root, hipcc, hipcc_version, gxx,
    link_flags, sha256sums_file/sha256sums_sha256/sha256sums_match, bin verify_cmd/verify_rc/verify_ok}` and
    top-level `compile_cmd`, `compile_s`, `prebuild_s`, `compile_jobs`, `staged_binaries`, `staged_objects`,
    `staged_dir`; node2 BUILD-slot full_compile remains authoritative for gate admission.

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
correctness harness for capturing the existing merged dense-EXL3 prefill dequant-once + FP16 GEMM hook pipeline
in a HIP graph with capture-safe scheduled device blobs and the existing 4096/8192 node budget guard.  No real
weights/downloads on node3; no real-model quality/perf claim.

## 5. Frozen gate receipt schema (validator `tools/exl3_lfm3_prefill_graph_capture.py`)

- Top-level: `ok:true`, `gate:"exl3-lfm3-prefill-graph-capture"`, `mode:"FUNCTIONAL"`,
  `pass_class:"FUNCTIONAL"`, `throughput_claims:false`, `model_config` exact LFM3 geometry,
  `fixed_prompt:{text, ids, length:5, sha256}`, `pack_sha256`/`selection_sha256` 64-hex.
- `graph`: `{ok:true, mode:"FUNCTIONAL", isolation_verified:true, setup_s>0, threads>=1, matrices:M,
  elapsed_s>=0, node_cap:4096, hang_guard_nodes:8192, chunk_target:3072, planned_nodes==4*M,
  planned_chunks>=1, M<=captured_nodes<=4096, capture_safe:true, nodes_within_cap:true, node_guard_ok:true,
  graph_nodes_query_ok:true, graph_instantiate_ok:true, pointer_stability_verified:true,
  scheduled_blobs_ok:true, eager_vs_replay_bitwise:true, replay_repeat_bitwise:true,
  eager_repeat_bitwise:true, replay_repeats:8, capture_zone:{host_ops_inside_capture:0,
  capture_ops_refused_all:true, capture_safe:true}, hooks:{eager_dequant_calls:2M, eager_gemm_calls:2M,
  capture_dequant_calls:M, capture_gemm_calls:M, replay_dequant_calls:0, replay_gemm_calls:0},
  setup:{threads, setup_s, host_pack_load_s>0, device_load_s>0, scheduled_blobs_resolved:M,
  scheduled_blob_bytes>0, scheduled_blob_max_bytes>0, prepare_zone_ok:true},
  parity:{matrices:M, tokens:5, 0<=max_rel<=2e-2, tolerance:2e-2, finite:true, repeat_bitwise:true,
  eager_vs_replay_bitwise:true, replay_repeat_bitwise:true, eager_repeat_bitwise:true, dequant_once:true,
  dequant_calls_per_matrix_per_pass:1, gemm_calls_per_matrix_per_pass:1},
  probe:{ok:true, rc:0, checks>=1, failed:0}, probe_negctls:{ok:true, runtime:[16 named ok:true],
  planted:[6 named rc:1 ok:true]}}`.
- `numeric_parity`: the 30685a `prefill` section (unchanged acceptance `token_parity` OR `logits_rel <= 1e-3`,
  repeat bitwise, finite, dequant-once counters, scheduled_rows>=1, 13 runtime + 4 planted rc=1 negctls) plus
  `pack_sha256 == rec.pack_sha256`.
- `isolation_verified:true` + `isolation:{driver_owned:true, phase_scope:"parity_planted_graph" (full GPU span
  parity+planted+graph in one enter/exit), isolation_verified, cleanup_verified, hud_paused, hud_restored,
  targets_clear all true, enter_rc/status_rc/hud_stop_rc/exit_rc/hud_start_rc ==0, stopped_services:[...],
  psi_max<=5.0, window_ack, utc}`;
  `gpu_gate_receipt:{exit_code:0, samples_n>=1, psi_mem_avg10_max<=5.0, mem_available_min_gib>=2.0}` (NO GPU
  floor requirement for FUNCTIONAL); `switches:{pass:true, registered:852, ceiling:852}`;
  `doc_citations:{pass:true}`; `prevalidation:{ok:true, admission_ready:true, compile_mode:"full_compile",
  script_sha256:<64hex>, prereg_sha256:<64hex == live frozen PREREG sha256>}`;
  `outer_gpu_gate_receipt:"exl3-lfm3-prefill-graph-capture--driver-all.json"` +
  `outer_gpu_gate_receipt_role:"non_measured_outer_wrapper_build_plus_functional_not_floor_gated"`.
- Validator is falsy-zero safe (`max_rel == 0.0`, `logits_rel == 0.0` accepted) and refuses NaN/Inf/negative/
  threshold exceedance, wrong node caps/counters/hooks, non-bit-identical flags, missing/extra named negctls,
  stale/mismatched shas (including PREREG sha), non-full_compile admission, PSI/mem failures, missing/present
  isolation fields (scope must be `parity_planted_graph`), and bad outer receipt name/role.

## 6. Frozen scripted two-step pass + prevalidation plan

Two-step receipt flow (frozen; enforced fail-closed by the driver):

1. **Step 1 — full_compile prevalidation** (node2 BUILD/GPU slot, same `--gate-out`):
   `python3 <NODE2_ROOT>/tools/exl3_lfm3_prefill_graph_capture_prereg.py --window-ack <GO-id> --prevalidate --gate-out ~/scratch/house/node2-gpu-gates`
   runs `build` outside isolation, then `parity`+`planted`+`graph` inside ONE driver-owned isolation window,
   and writes `~/scratch/house/node2-gpu-gates/prevalidation_receipt.json`
   (`compile_mode:"full_compile"`, `ok:true`, `admission_ready:true`, `script_sha256`,
   `prereg_sha256` = frozen PREREG sha).
2. **Step 2 — gate pass** (node2, same `--gate-out`; auto-resolves `<gate-out>/prevalidation_receipt.json`, or
   pass `--prevalidation-receipt <path>` explicitly; refuses fail-closed if missing):

```bash
ssh node2 'timeout --kill-after=5 2400 python3 ~/house/jigs/node2-run.py --mode script --max-jobs 4 --timeout 2100 -- python3 ~/house/jigs/gpu_gate.py --gate exl3-lfm3-prefill-graph-capture --phase driver-all --out ~/scratch/house/node2-gpu-gates -- python3 <NODE2_ROOT>/tools/exl3_lfm3_prefill_graph_capture_prereg.py --window-ack <GO-id> --stage all --work /tmp/exl3_lfm3_prefill_graph_capture_node2 --gate-out ~/scratch/house/node2-gpu-gates --prevalidation-receipt ~/scratch/house/node2-gpu-gates/prevalidation_receipt.json'
```

- Driver phases: `build` (parallel pinned-SDK hipcc gfx1151 graph probe + 6 planted binaries + g++ frozen
  45513a parallel perf_parity probe + 4 parity planted binaries, outside isolation) -> GPU isolation span ENTER
  -> `parity` (unchanged 30685a tool + frozen 45513a perf_parity probe; freezes selection) -> `planted`
  (6 graph + 4 parity planted binaries each rc=1) -> `graph` (graph capture/replay probe) -> GPU isolation span
  EXIT/HUD restore -> `gate` (aggregate receipt validated fail-closed).  `phase_scope="parity_planted_graph"`
  covers the whole GPU span in one enter/exit.
- Node3 light prevalidation (NO GPU/real weights/heavy compile):
  `python3 tools/exl3_lfm3_prefill_graph_capture_prevalidate.py` writes script-sha-keyed receipt under
  `~/scratch/unbiased-halo/1082f7-lfm3-prefill-graph-capture/prevalidation/` + `~/house/receipts/prevalidation/`
  (`compile_mode:"lightweight_node3_prevalidation"`, `admission_ready:false`, `pass_class:"FUNCTIONAL"`,
  top-level `prereg_sha256` + `scripts.prereg.sha256`).  Evidence: py_compile, unittest zero skips, switches
  852, doc citations, frozen PREREG hashes (32 rows incl. actual 45513a perf_parity probe), fixture determinism
  + selection, aggregate/probe receipt round-trip + falsy-zero + mutations, missing/truncated pack refusal,
  `hipcc_compile_only` auto-local via `hipcc-prep-check.py --machine ""`, pinned `sdk_fields` +
  runtime-resolved libhipblas negctl, parallel setup `setup_s`/`threads`, and node3 prebuild staging
  (`prebuild` block + top-level `compile_cmd`/`compile_s`/`prebuild_s`/`compile_jobs`/`staged_binaries`/
  `staged_objects`/`staged_dir`; `-j6`; node3-build.sh verify rc0).  Only the node2 BUILD-slot driver
  `--prevalidate` emits `compile_mode:"full_compile"`, `admission_ready:true`.
- Resource safety: host/Python checks + synthetic fixture only; gfx1151 probe runs in the coordinator's approved
  node2 window (clean/isolation, no downloads/real-weight mutation); abort on PSI memory avg10 >5.0 or
  MemAvailable <2.0 GiB (SIGTERM then SIGKILL process group); teardown `/tmp/exl3_lfm3_prefill_graph_capture_*`
  unless `--keep-work`; receipts under `--gate-out`.
- Cold review before any node2 BUILD/FUNCTIONAL admission; no node2 GPU/perf claim is made by this node3 prep.
