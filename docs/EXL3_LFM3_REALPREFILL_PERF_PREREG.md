# FROZEN PREREG — UnbiasedHalo `45513a` [exl3-dense-realprefill-perf]

Status: **FROZEN PREREG + prep landed on node3 (light edits + host-only g++/python synthetic-fixture smoke; NO
node2/GPU/hipcc heavy compile; NO real weights downloaded); node2 BUILD-slot full_compile prevalidation + clean
MEASURE gate NOT RUN.**  Branch `feat/45513a-dense-realprefill-perf` off `main 69e8d408e`.  Worktree
`/home/ctmar/work/wt/unbiased-halo/45513a-dense-realprefill-perf`; scratch
`/home/ctmar/scratch/unbiased-halo/45513a-dense-realprefill-perf`.  No `.codegraph/` in this repo (targeted
`rg`/reads only).

Card: clean **MEASURE** perf comparison of the dense-EXL3 projection path vs the dense/BF16 reference on the
existing W1 `lfm3_q4.exl3pack` (expected node2 path
`/home/ctmar/scratch/unbiased-halo/5d640a-path-a-prep/node2-gate/lfm3_q4.exl3pack`; **NO downloads, NO quant/quality
change, read-only pack access**): same fixed prompt family as card `30685a`, numeric parity unchanged
(`token_parity` OR `logits_rel <= 1e-3`, repeat bitwise, finite), clean/exclusive MEASURE with sustained >=20% GPU
floor, `load_s` / `prefill_tok_s` / `decode_tok_s` reported separately per arm, frozen one-command scripted PREREG +
prevalidation receipt, fail-closed negctls, cold review before node2 MEASURE admission.

## 1. Frozen source identity (one row per file; checked non-tautologically by tool/tests)

| File | sha256 |
|---|---|
| `tools/exl3_lfm3_realprefill_perf_probe.cu` | `0cefee0560d987b774968e401e0d6c29f3cdd52cce1145af20217f96637702b7` |
| `tools/exl3_lfm3_realprefill_perf_parity_probe.cpp` | `64bff3aec01db40feed333f8c6bd2252b9ed43ff99255208c307d8c8757e6804` |
| `tools/exl3_lfm3_realprefill_perf.py` | `730495626ba85979486038b6b9930819613646e4eae44318b2d48d1084bd3aa1` |
| `tools/exl3_lfm3_realprefill_perf_phase.py` | `7bd836add4e3d3454fe31d0368e2ad6c2a6657fa3a1e3f73c111c68bc68909df` |
| `tools/exl3_lfm3_realprefill_perf_prereg.py` | `000f96400d059d81b8854644da79ddfe19081540f494d9126483817ab7539b4a` |
| `tools/exl3_lfm3_realprefill_perf_prevalidate.py` | `8b08360e6dbd088b9645c60f4ca783a27de7715f2a9c76d5ca83c931d4f8a4ec` |
| `tools/test_exl3_lfm3_realprefill_perf.py` | `a3cd391dec5acd91783208d7ac83a1f1f9e6e03291d2820df79c52d37333454a` |

Baseline commit `69e8d408e`; unchanged upstream seams consumed (NO product/quant code changes in this card):
`tools/exl3_lfm3_realprefill.py` + `tools/exl3_lfm3_realprefill_probe.cpp` (unchanged card-30685a numeric parity
gate), `tools/exl3_pack.py`, `include/strata/exl3_loader.hpp`, `include/strata/prefill/exl3_dense_dispatch.hpp`,
`src/prefill/exl3_dense_dispatch.cpp`, `src/prefill/exl3_integration.cpp`, `src/kernels/exl3_dense_dequant_f16.cu`,
`src/kernels/exl3_wave32.cu`.

## 2. Frozen prompt / selection / arms (NEVER relaxed; fix lands in code)

- **Numeric parity prompt (unchanged, card 30685a):** text `"The capital of France is"`, token ids
  `[597, 5205, 302, 3980, 355]`, sha256 of `json.dumps(ids)` =
  `7e0951f683c19a0c7c48ad17b6263833b2081a4be1e61e53086ccbb1878ab3e5`.  Enforced by the unchanged 30685a parity
  tool (`tools/exl3_lfm3_realprefill.py --phase parity`) running in the same node2 pass (no skip, no download).
- **Perf prompt family (same family, frozen):** prefill prompt = the frozen 5 ids cycled to `pp_tokens = 250`
  (`PERF_PROMPT_IDS = FIXED_PROMPT_IDS * 50`, sha256 of `json.dumps(ids)` =
  `1fab8eee38d520bb98d9b4c282c2f077afdc5710edb318f67192105efdfb649e`); `prefill_repeats = 16`; decode `T = 1`,
  `decode_steps = 128`; arm parity `parity_tokens = 8`.  Deterministic activation values are fixed in the probe
  (`0.17*sin(0.001*i + 0.4)`, FP16 image for arm A, BF16 image for arm B).
- **Frozen matrix selection:** all `expected_matrices` of the pack's embedded LFM3 config in canonical order
  (143 matrices on the real W1 pack, 13 on the synthetic fixture; no half-step matrices; read-only).  Selection
  manifest is frozen text (`selection.txt`, sha256 in receipt).
- **Arm A — dense-EXL3 path (under test):** every selected EXL3 matrix blob stays resident on the gfx1151 device;
  per matrix per forward, the merged device dequant-once hook (`device_dequant_hook` /
  `dequant_dense_f16_device`, Wave32 reconstruct + Hadamard finish, EXL3 -> FP16 `w16[n][k]`) runs ONCE, then
  `hipblasGemmEx` FP16 x FP16 -> FP32 accumulation (`HIP_R_16F`, compute `HIPBLAS_COMPUTE_32F`) produces
  `Y[T,N] = X[T,K] . W[N,K]^T`.
- **Arm B — dense/BF16 reference:** the same EXL3 blobs are materialized ONCE at load into dense BF16 weight
  tensors on device (device dequant-once + `f16->bf16` round-to-nearest-even kernel); per forward only
  `hipblasGemmEx` BF16 x BF16 -> FP32 accumulation (`HIP_R_16BF`, compute `HIPBLAS_COMPUTE_32F`) runs (NO dequant).
- **Arithmetic / quant invariance:** the pack is opened read-only and never modified; no quantization change,
  no weight change, no arithmetic fusion; both arms are FP16/BF16 tensor-core GEMMs over the same dequantized
  weights.  Numeric token/logit parity is owned unchanged by the 30685a gate embedded in the same pass.

## 3. Frozen numeric / MEASURE gates (NEVER relaxed; fix lands in code)

- **Numeric parity (unchanged, 30685a gate embedded as `numeric_parity`):** `executed == true`; both arms finite;
  `repeat_bitwise == true`; accept = `token_parity == true` OR `logits_rel <= 1e-3` (falsy-zero safe);
  `dequant_calls == gemm_calls == expected_matrices`; `scheduled_rows >= 1`; 30685a runtime (13) and planted (4
  rc=1) negctls all pass; the 30685a parity receipt's acceptance/threshold fields are re-validated fail-closed
  by `tools/exl3_lfm3_realprefill_perf.py` against the real pack.
- **Arm parity (perf probe, all selected matrices at `parity_tokens=8`):** `max_rel <= 2e-2`, all outputs finite,
  repeat arm A and arm B outputs **bitwise identical** (`memcmp`); dequant-once counters: arm A dequant calls ==
  gemm calls == `matrices * repeats/steps`, arm B gemm calls == `matrices * repeats/steps`.
- **MEASURE clean/exclusive sustained >=20% GPU floor (driver-owned isolation boundary around MEASURE only):**
  the driver owns the isolation boundary for the `measure` phase ONLY: before measure it runs
  `bash ~/scripts/node2-test-mode.sh enter` (records stopped containers/units, status targets-clear) and pauses
  node1 `house-dashboard.service`; in a `finally`/trap it always runs `node2-test-mode.sh exit` and restarts
  `house-dashboard.service`, verifying restore.  BUILD (`build`), `parity` and `planted` run OUTSIDE the isolation
  boundary; `measure` refuses fail-closed unless the driver sets `EXL3_PERF_ISOLATED=1`, and is a standalone
  `--stage measure` pass.  The gate receipt records `isolation_verified:true` and an `isolation` block
  (`driver_owned:true, phase_scope:"measure_only", isolation_verified, cleanup_verified, hud_paused,
  hud_restored, enter_rc==0, status_rc==0, targets_clear:true, hud_stop_rc==0, exit_rc==0, hud_start_rc==0,
  stopped_services:[...], psi_max<=5.0, window_ack, utc`), enforced fail-closed by the validator.  One arm at a
  time inside the isolated measure phase with load separated; the `measure` gpu_gate receipt MUST show
  `exit_code == 0`, `samples_n >= 1`, `psi_mem_avg10_max <= 5.0`, `mem_available_min_gib >= 2.0`,
  `gpu_busy_pct.mean >= 20.0`, `gpu_active_ratio >= 0.5` (with `--min-gpu-pct 20.0`), and no `LOW_GPU_UTIL` /
  `NO_GPU_SENSOR` / `LOW_GPU_ACTIVE_RATIO` flags.  The outer `driver-all` gpu_gate wrapper is a MIXED
  non-measured wrapper (build+prep+measure); the receipt marks it
  `outer_gpu_gate_receipt_role:"non_measured_outer_wrapper_build_plus_measure_not_floor_gated"` and the GPU floor
  is enforced ONLY on the inner isolated `measure` phase receipt.
- **Reported separately per arm:** `load.exl3_s` (pack load + selection resolve + EXL3 blob device load +
  scratch/handle init), `load.dense_bf16_s` (additional dense BF16 device materialization from the same pack),
  `prefill.exl3_tok_s` / `prefill.dense_bf16_tok_s` (`pp_tokens * prefill_repeats / prefill_s`),
  `decode.exl3_tok_s` / `decode.dense_bf16_tok_s` (`decode_steps / decode_s`), all finite positive (load
  dense_bf16_s non-negative).  No quality claim is made; the card is a clean perf measurement only.
- **Fail-closed negctls (perf probe):** 12 named runtime cases (`missing_pack`, `truncated_pack`,
  `missing_selection`, `empty_selection`, `duplicate_selection`, `bad_count_selection`, `missing_matrix`,
  `half_step_refused`, `non_finite_output_rejected`, `short_blob_dequant`, `short_scratch_dequant`,
  `bad_geometry_dequant`) all refused; 4 planted compile macros
  (`STRATA_NEGCTL_EXL3_LFM3_PERF_{ALLOW_BAD_SELECTION,SKIP_FINITE,SKIP_ARM_PARITY,SKIP_REPEAT_BITWISE}`) each
  binary exits **rc=1**.  Plus the 4 unchanged 30685a planted negctl binaries each exit **rc=1**.
- **Single-SDK class rule (no SDK mixing):** `tools/exl3_lfm3_realprefill_perf_phase.py`
  `resolve_sdk_root()`/`resolve_hipcc()`/`compile_cmds()` honor `ROCM_PATH` then `HIPCC`, with pinned default
  `/home/ctmar/rocm/install`; there are NO other system-SDK literals in the phase script (no `/opt/rocm*`), and the
  perf probe link line is strictly `-L<sdk_root>/lib -Wl,-rpath,<sdk_root>/lib -lhipblas` from that single resolved
  root.  `build_phase.json` records `{sdk_root, hipcc, hipcc_env, rocm_path_env, link_flags}`.
- **Parallel host setup + BF16 reference cache (class fix):** both host-side setup paths must parallelize with
  `std::thread` (threads = `hardware_concurrency()` capped at 32, `>= 1`):
  - `tools/exl3_lfm3_realprefill_perf_probe.cu`: parallel host pack blob read across matrices (threads recorded),
    safe retained host buffers before H2D sync, and an on-disk dense BF16 reference cache in
    `<workdir>/dense_bf16_cache_v1/` (`manifest.txt` written last + `m<i>.bf16` per matrix; key binds pack size,
    path and every selected matrix's name/k/n/blob_offset/blob_bytes).  First run materializes device dequant +
    f16->bf16 and persists the cache (paid once); later runs / repeats reuse it (cache hit) instead of recomputing.
    Probe JSON records top-level `setup_s` (finite >0), `threads` (>=1), `setup:{threads, setup_s,
    host_pack_load_s, device_load_s, dense_bf16_load_s, dense_cache_write_s, dense_cache:{hit, saved, key, dir}}`;
    load_s is still reported separately per arm.
  - `tools/exl3_lfm3_realprefill_perf_parity_probe.cpp` (parallelized variant of the 30685a probe): identical
    numeric outputs/negctls (same per-output accumulation order), pre-dequantizes every pack matrix `w16` ONCE
    in parallel across up to 32 threads (cached and replayed bit-identically by all arms/repeats) and
    parallelizes the CPU GEMM row loops (`cpu_gemm_ref`, `dense_ref_gemm`) via `parallel_rows`; writes
    `setup_s` and `threads` into the probe receipt JSON.  The unchanged 30685a Python gate/validator consumes
    its outputs and thresholds; `parity_phase.json` records `setup_s`, `threads`, `parallel_setup{setup_s,
    threads, ok, probe}`.
  - `measure`/`parity` results and the gate receipt perf/numeric_parity blocks carry `setup_s` and `threads`;
    the prep prevalidation receipt carries `parallel_setup{setup_s, threads, single_core_est, items, ok,
    probe_source_features_ok, mode}` and the driver full_compile prevalidation receipt requires
    `parallel_setup_ok` (both parity and measure `setup_s>0`, `threads>=1`).
- **Node3 compile-only hipcc pass (PA directive `jigs/hipcc-prep-check.py`, auto-local):** before any node2 BUILD
  slot, `python3 ~/house/jigs/hipcc-prep-check.py --machine "" --root "$PWD" --probe
  tools/exl3_lfm3_realprefill_perf_probe.cu --json --out
  ~/scratch/unbiased-halo/45513a-dense-realprefill-perf/prevalidation/hipcc_compile_only_<probe_sha>.json`
  (auto-local: empty `--machine` disables the jig's remote branch on any host; never `--machine node3`) MUST
  pass (`ok:true`, `probe_sha256` == frozen probe sha, `kit:"TheRock-7.14.1"`, `offload_arch:"gfx1151"`,
  `mode:"compile_only_fsyntax_only"`).  The prevalidation receipt records `hipcc_compile_only`
  `{ok, probe_sha256, kit, offload_arch, mode, cmd, json_path, json_sha256, result}` AND top-level `sdk_fields`
  `{sdk_root, sdk_root_realpath, rocm_path, hipcc_env, hipcc, hipcc_version, kit, offload_arch, mode,
  libhipblas_soname, libhipblas_realpath, libhipblas_symlink, ldd, runtime_resolved_libhipblas,
  negctl_runtime_resolved_libhipblas{ok, link_cmd, link_rc, binary_rc, ldd_line, resolved_path,
  resolved_soname, under_sdk_root, not_under_opt_rocm, soname_matches}, source_root, jig_root, probe_path,
  source_prep_root_consistent}`.  The negctl builds and runs a tiny `hipblasCreate` probe against the SAME sdk
  root (with `LD_LIBRARY_PATH` stripped) and requires runtime-resolved `libhipblas.so.*` under `<sdk_root>/lib`, not
  an alternate system SDK, soname matching `readelf -d` SONAME, rc==0.  Both node3 lightweight and node2
  full_compile prevalidation receipts carry these blocks; a missing/failed hipcc or SDK check fails prevalidation
  closed.
- **Switches:** `python3 tools/check_switches.py .` PASS **852 registered == 852 reads, ceiling 852, zero new env
  switches**.  **Docs:** `python3 tools/check_doc_citations.py "$PWD"` PASS.
- **Evidence levels:** node3 lightweight prevalidation receipt (`compile_mode="lightweight_node3_prevalidation"`,
  `admission_ready=false`, `requires_hipcc_compile=true`, `requires_node2_measure_window=true`) records
  py_compile/unit tests/switches/docs/PREREG baseline hashes/fixture selection/driver dry-run/validator round-trip
  + falsy-zero/mutation negctls/missing+truncated pack refusals.  Gate admission requires a fresh
  **`compile_mode="full_compile"`, `ok=true`, `admission_ready=true`** receipt from the node2 BUILD/MEASURE slot
  plus cold review before any node2 MEASURE admission.

## 4. Frozen gate receipt schema (validator `tools/exl3_lfm3_realprefill_perf.py`)

- `ok:true`, `gate:"exl3-lfm3-realprefill-perf"`; `model_config` LFM3 positive ints; `fixed_prompt` exact
  (text/ids/length); `perf_prompt:{ids, ids_sha256, pp_tokens:250, prefill_repeats:16, decode_steps:128,
  parity_tokens:8, prompt_sha256:"1fab8eee...", prompt_len:250}`; `pack_sha256`, `selection_sha256` 64-hex.
- `perf:{ok:true, mode:"MEASURE", isolation_verified:true, setup_s>0 finite, threads int>=1, matrices:M>=1,
  load:{exl3_s>0 finite, dense_bf16_s>=0 finite, exl3_blob_bytes int>=1, dense_bf16_bytes int>=1},
  prefill:{exl3_s>0, dense_bf16_s>0, exl3_tok_s>0, dense_bf16_tok_s>0, tokens==250*16, repeats==16,
  dequant_calls==gemm_calls_exl3==gemm_calls_dense_bf16==M*16},
  decode:{exl3_s>0, dense_bf16_s>0, exl3_tok_s>0, dense_bf16_tok_s>0, steps==128,
  dequant_calls==gemm_calls_exl3==gemm_calls_dense_bf16==M*128},
  arm_parity:{matrices==M, tokens==8, 0<=max_rel<=2e-2, tolerance==2e-2, finite:true, repeat_bitwise:true,
  dequant_once:true, dequant_calls_per_forward==M, gemm_calls_per_forward==M},
  probe:{ok:true, rc:0, checks>=1, failed:0}, probe_negctls:{ok:true, runtime:[12 exact names ok:true],
  planted:[4 exact names rc:1 ok:true]}}`.
- `numeric_parity`: the 30685a `prefill` section (unchanged acceptance `token_parity` OR `logits_rel <= 1e-3`,
  repeat bitwise, finite, dequant-once counters, scheduled_rows>=1, 13 runtime + 4 planted rc=1 negctls) plus
  `pack_sha256 == rec.pack_sha256`.
- `switches:{pass:true, registered:852, ceiling:852}`; `doc_citations:{pass:true}`;
  `prevalidation:{ok:true, admission_ready:true, compile_mode:"full_compile", script_sha256:<64hex>}`;
  `isolation_verified:true` + `isolation` block as frozen in §3; `perf.isolation_verified:true`;
  `gpu_gate_receipt` (the inner isolated `measure` phase receipt) with exit_code 0, samples_n>=1, psi<=5.0,
  mem>=2.0 GiB, gpu_busy_pct.mean>=20.0, gpu_active_ratio>=0.5, no low-util flags;
  `outer_gpu_gate_receipt:"exl3-lfm3-realprefill-perf--driver-all.json"` +
  `outer_gpu_gate_receipt_role:"non_measured_outer_wrapper_build_plus_measure_not_floor_gated"`.
- Validator is **falsy-zero safe** (`logits_rel == 0.0`, `max_rel == 0.0` accepted) and refuses truncated JSON,
  missing/None/NaN/Inf/negative metrics, threshold exceedance, non-bool status fields, wrong counters, missing/extra
  named negctls, non-full_compile admission, wrong/missing outer receipt, PSI/mem failures and GPU-floor misses.

## 5. One-command scripted pass + prevalidation plan

- Inner phases: `tools/exl3_lfm3_realprefill_perf_phase.py --phase build|parity|measure|planted|gate`; perf tool
  `tools/exl3_lfm3_realprefill_perf.py --phase select|measure|gate|dry-run`; probes
  `tools/exl3_lfm3_realprefill_perf_probe.cu` (hipcc gfx1151) and
  `tools/exl3_lfm3_realprefill_perf_parity_probe.cpp` (g++ parallel numeric parity variant driving the unchanged
  30685a tool/validator).
- Build phase (node2 BUILD slot): parallel g++ compile of the 30685a parity probe + 4 parity planted binaries and
  hipcc gfx1151 compile of the perf probe + 4 perf planted binaries (links `-lhipblas`).
- One-command driver (node2 only, inside the coordinator's clean isolation window; outer wrapper receipt
  `exl3-lfm3-realprefill-perf--driver-all.json`):

```bash
ssh node2 'timeout --kill-after=5 3000 python3 ~/house/jigs/node2-run.py --mode script --max-jobs 4 --timeout 2700 -- python3 ~/house/jigs/gpu_gate.py --gate exl3-lfm3-realprefill-perf --phase driver-all --out ~/scratch/house/node2-gpu-gates -- python3 <NODE2_ROOT>/tools/exl3_lfm3_realprefill_perf_prereg.py --window-ack <GO-id> --stage all --work /tmp/exl3_lfm3_realprefill_perf_node2 --gate-out ~/scratch/house/node2-gpu-gates --pack /home/ctmar/scratch/unbiased-halo/5d640a-path-a-prep/node2-gate/lfm3_q4.exl3pack'
```

- Driver stages: `--stage all|build|parity|planted|measure|gate`; `all` order = `build` (BUILD slot, outside
  isolation) -> `parity` (unchanged 30685a real-pack parity tool; also freezes selection; outside isolation) ->
  `planted` (4 perf + 4 parity planted binaries each rc=1; outside isolation) -> `measure` (ONLY phase inside the
  driver-owned isolation boundary; clean MEASURE gfx1151 perf probe) -> `gate` (aggregate receipt assembled,
  numeric_parity + isolation attached, validated fail-closed by `validate_gate_receipt_obj`).  `--stage measure`
  runs ONLY the isolated measure phase (requires prebuilt binaries); `--stage build` never enters isolation.
- `--prevalidate` runs build/parity/planted outside isolation, then the driver-owned isolated measure phase
  (enter/HUD stop -> measure -> exit/HUD start), + unit tests/lightweight prep validation/switches/docs and
  writes `prevalidation_receipt.json` (`compile_mode="full_compile"`, `ok=true`, `admission_ready=true`, isolation
  verified/cleanup verified, driver sha256).
- Node3 light evidence (no node2/GPU/weights): `python3 -m unittest tools.test_exl3_lfm3_realprefill_perf -v`;
  `python3 tools/exl3_lfm3_realprefill_perf_prevalidate.py` writes the script-sha-keyed lightweight receipt under
  `~/scratch/unbiased-halo/45513a-dense-realprefill-perf/prevalidation/<tool_sha>.json` +
  `~/house/receipts/prevalidation/<tool_sha>.json` and runs the node3 compile-only hipcc pass
  (`jigs/hipcc-prep-check.py`; JSON under `.../prevalidation/hipcc_compile_only_<probe_sha>.json` + house copy);
  parallel_setup benchmark (synthetic fixture blob load serial vs thread pool, `{setup_s, threads, single_core_est, ok}`)
  + probe parallel/cache source-feature checks; synthetic finite LFM3 fixture (`exl3_lfm3_realprefill.build_fixture_pack`)
  selection = 13 matrices, frozen prompt sha256 `1fab8eee...`, driver `--dry-run` OK, validator round-trip +
  falsy-zero + mutation negctls PASS.  Real W1 `lfm3_q4.exl3pack` parity + MEASURE perf remain PENDING node2
  BUILD-slot full_compile prevalidation + clean MEASURE gate (pack not present on node3, no download performed).
- Resource safety: host-only prevalidation; no weights/model downloads, no live/prod changes; node2 prevalidation/
  gate obeys BUILD vs MEASURE isolation per `deploy/prompts/goal-loop.md` (build phase full-width BUILD; measure
  phase clean/exclusive MEASURE under `node2-test-mode.sh enter`); abort on PSI memory avg10 >5.0 or MemAvailable
  <2.0 GiB; teardown `/tmp/exl3_lfm3_realprefill_perf_*`; receipts under `--gate-out`.
