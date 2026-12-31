# FROZEN PREREG — UnbiasedHalo `f2aff8` [exl3-dense-decode-remediation]

Status: **FROZEN PREREG + prep landed on node3 (light edits + host-only python/g++ synthetic-fixture smoke; NO
node2/GPU/hipcc heavy compile; NO real weights downloaded; NO external clone); node2 BUILD-slot full_compile
prevalidation + clean MEASURE gate NOT RUN.**  Branch `feat/exl3-dense-decode-remediation` off `main 04b0d4bd8`
(+ roadmap docs commit `ec1c575fc`).  Worktree
`/home/ctmar/work/wt/unbiased-halo/exl3-dense-decode-remediation`; scratch
`/home/ctmar/scratch/unbiased-halo/exl3-dense-decode-remediation`.  No `.codegraph/` in this repo (targeted
`rg`/reads only).

P1 follow-on to `45513a` (merge `04b0d4bd8`; run-49 honest negative baseline kept; its PREREG-bound files are
NOT modified).  Roadmap priority order: `docs/ROADMAP-v0.6.0.md` (commit `643c43519` -> cherry-picked as
`ec1c575fc`) "EXL3 priority & forged-path override": (1) expert-offload/MoE path first; (2) **this card** —
bounded dense-seam experiment: cheap-first cached materialised weights (3.4 GB BF16/FP16 -> ~14.85 tok/s
reference) then fused dequant+GEMV forged-path port; no further dense wiring beyond this bounded experiment;
(3) dense prefill graph capture deferred.

Card: measure the dense-EXL3 decode remediation on the existing W1 `lfm3_q4.exl3pack` (expected node2 path
`/home/ctmar/scratch/unbiased-halo/5d640a-path-a-prep/node2-gate/lfm3_q4.exl3pack`; **NO downloads, NO quant/
quality change, read-only pack access**): (1) cheap-first cross-step materialised dense FP16 weight cache
(~3.456 GB = 1,728,046,848 fp16 elems on the real pack; 931,835,904 B EXL3 blob -> 143 matrices) + FP16 hipBLAS
GEMM only, measured against the in-run dense BF16 reference (~14.85 tok/s run-49 reference); (2) fused
dequant+GEMV adapted from the proven Wave32 EXL3 GEMV kernel (trellis decode in registers, pre-rotated xhat /
register staging, deterministic split-K reduction; upstream design cited below); fresh PREREG, fresh receipt and
gate, arm parity `max_rel <= 0.02` finite repeat bitwise, unchanged 30685a numeric token/logit parity.

## 1. Frozen 45513a run-49 baseline (read-only reference; NOT rewritten)

Run-49 honest baseline (143 matrices, fixed prompt family): decode EXL3 `1.5405 tok/s` vs dense BF16 `14.8463`;
prefill `334.617` vs `1263.248 tok/s`; load `0.139` vs `1.401 s`; `dequant_calls = 18304 = 143 * 128` (per-forward
per-token device dequant, NOT cached across steps); GPU mean `97.3%` active, ratio `.982` (ALU/dequant-bound).
Shapes: `48x2048x7680`, `35x2048x2048`, `24x7680x2048`, `22x2048x512`, `13x2048x6144`, `1x2048x128000`.  The
45513a harness files remain untouched and are re-used unchanged: `tools/exl3_lfm3_realprefill_perf_probe.cu`,
`tools/exl3_lfm3_realprefill_perf_parity_probe.cpp`, `tools/exl3_lfm3_realprefill.py` (numeric token/logit parity
gate), `src/kernels/exl3_dense_dequant_f16.cu`, `src/kernels/exl3_wave32.cu`.

## 2. Upstream / forged-path comparison (design source, attribution, license)

Standing principle (roadmap `docs/ROADMAP-v0.6.0.md`): for a proven performance gap, first adapt the proven
upstream/community implementation on this hardware rather than reinventing.  **No external source was copied or
downloaded into this tree; no network fetch / clone was performed** (PA GO required before any external
download).  All attribution/license headers are carried in the new probe file header.

| Source (project / file) | Pinned commit | License | Design elements | How adapted here |
|---|---|---|---|---|
| `vcruz305/exllamav3-amd` `README.strix-halo.md` (earlier gfx1151 port; watermark `e00ee9e2a`, recorded in `~/house/jigs/state/upstream-watermarks.json`, status quiet/superseded) | `e00ee9e2a` | MIT (per `~/house/deploy/upstreams.yaml`; attribution required) | gfx1151 WMMA GEMV, LDS staging, fused decode, `int8` mixers; same-hardware 4 bpw 8-34 tok/s reference | Arm D adapts the pre-rotated xhat LDS staging + register trellis decode + deterministic split-K reduction already bit-locked in this repo's `src/kernels/exl3_wave32.cu` (card `54aa90` / W2c v2 `ea9f945fd`); no vendor file edited |
| `CarouselAether/rocm_exl3` | **unresolved locally** — no local clone; exact commit resolution requires clone/network fetch -> **pending PA GO**; no source copied | verify before any reuse (no source copied here) | fused dequant+GEMV: SAD (`v_sad_u8`) trellis decode, pre-dequant / register staging, WMMA GEMV, int8 mixer; reported Qwen3.8 `4.27 -> 34.9 tok/s` on comparable hardware | Design mapped onto the existing fused Wave32 path; our CB=2 mul1 byte-sum already uses the exact integer `v_dot4_u32_u8` byte sum (bit-identical integer result to a SAD byte sum); a `v_sad_u8` A/B and WMMA-GEMV variant are documented follow-ups, NOT claimed measured here |
| `turboderp-org/exllamav3` `master` (active upstream EXL3 + ROCm 10 codec anchor) | `4a6d9e225` (watermark) | MIT (per upstreams.yaml) | EXL3 format/codec reference | consumed only through existing repo format loader/parity; unchanged |

Honest scope note: the adapted fused arm (D) re-uses this repo's proven gfx1151 Wave32 EXL3 GEMV implementation
(`src/kernels/exl3_wave32.cu`: register trellis decode, pre-rotated `xhat` kernel + double-buffered LDS staging,
`v_dot4_u32_u8` byte-sum, deterministic split-K reduction), which is the same design family as the cited upstream
README/rocm_exl3 work.  It does NOT include a new WMMA GEMV or `v_sad_u8` kernel in this card; if arm D misses its
frozen gate, that is reported as an honest negative with deciding numbers (no threshold relaxation), and the
upstream `v_sad_u8`/WMMA variant is a follow-up that first requires PA GO to clone/pin the exact commit.

## 3. Frozen prompt / selection / arms / counter semantics

- **Numeric parity prompt (unchanged, card 30685a):** text `"The capital of France is"`, token ids
  `[597, 5205, 302, 3980, 355]`, sha256 of `json.dumps(ids)` =
  `7e0951f683c19a0c7c48ad17b6263833b2081a4be1e61e53086ccbb1878ab3e5`.  Enforced by the unchanged 30685a parity
  tool (`tools/exl3_lfm3_realprefill.py --phase parity`) in the same pass (no skip, no download).
- **Perf prompt family (same family, frozen):** prefill prompt = the frozen 5 ids cycled to `pp_tokens = 250`
  (`PERF_PROMPT_IDS`, sha256 `1fab8eee38d520bb98d9b4c282c2f077afdc5710edb318f67192105efdfb649e`);
  `prefill_repeats = 16`; decode `T = 1`, `decode_steps = 128`; arm parity `parity_tokens = 8` for arms A/B/C
  and `fused_parity_tokens = 1` for fused arm D (Wave32 GEMV is T=1..4; decode is T=1).
- **Frozen matrix selection:** all `expected_matrices` of the pack's embedded LFM3 config in canonical order
  (143 matrices on the real W1 pack, 13 on the synthetic fixture; no half-step matrices; read-only).  Selection
  manifest text (`selection.txt`, sha256 in receipt) includes `version 1`, `pp_tokens 250`,
  `prefill_repeats 16`, `decode_steps 128`, `parity_tokens 8`, `fused_parity_tokens 1`, then `matrix <name>`.
- **Arm A — baseline dense-EXL3 (45513a path):** EXL3 blob resident on device; per matrix per forward device
  dequant-once (`device_dequant_hook` / `dequant_dense_f16_device`, Wave32 reconstruct + Hadamard finish, EXL3 ->
  FP16 `w16[n][k]`), then `hipblasGemmEx` FP16 x FP16 -> FP32 accumulation.
- **Arm B — dense/BF16 reference (45513a path):** same blobs materialized ONCE at load into dense BF16 weights
  on device (device dequant + `f16->bf16` RNE kernel) with on-disk workdir cache
  `<workdir>/dense_bf16_cache_v1/` (`manifest.txt` written last; key binds pack size, path, every selected
  matrix name/k/n/blob_offset/blob_bytes); per forward only `hipblasGemmEx` BF16 x BF16 -> FP32 accumulation.
- **Arm C — cheap-first remediation (new):** same blobs materialized ONCE across all decode steps into dense
  FP16 weights on device (~3.456 GB on the real pack) with on-disk workdir cache
  `<workdir>/dense_f16_cache_v1/` (same key/manifest-last discipline); per forward ONLY `hipblasGemmEx` FP16 x
  FP16 -> FP32 accumulation (NO dequant).  Separates weight bandwidth vs kernel gap: C vs B isolates FP16 vs BF16
  GEMM; C vs A isolates per-step dequant.
- **Arm D — fused dequant+GEMV (new):** resident EXL3 blob -> `launch_wave32_gemv` T=1 GEMV per matrix per step
  (trellis decode in registers per lane, pre-rotated `xhat` staging, FP16x2 chunk accumulation, deterministic
  split-K reduction); NO full-matrix materialization, NO hipBLAS call.  Prefill (T=250) is not run for D.
- **Fresh counter semantics (supersedes 45513a "dequant == gemm == M*steps" for the new arms):**
  - Arm A prefill: `baseline_dequant_calls == baseline_gemm_calls == M*16`; decode:
    `baseline_dequant_calls == baseline_gemm_calls == M*128`.
  - Arm B: `dense_bf16_gemm_calls == M*16` (prefill) / `M*128` (decode), zero dequant.
  - Arm C: `cached_fp16_gemm_calls == M*16` / `M*128`; `cached_dequant_calls == 0` (prefill);
    decode `cache_decode_dequant_calls == 0`; `cache_materialize_dequant_calls` equals `M` only when the FP16
    device dequant ran on a cold disk cache and `0` when the workdir cache hit (exactly once per process
    otherwise); validator checks `cache_materialize_dequant_calls == (0 if cache.hit else M)`.
  - Arm D: `fused_gemv_calls == M*128`; `fused_dequant_calls == 0`.
  - A planted negctl (`STRATA_NEGCTL_EXL3_DECODE_SKIP_CACHE_COUNTERS`) skips the tightened cross-step counter
    assertions and must exit rc=1.

## 4. Frozen gates (NEVER relaxed; fix lands in code)

- **Numeric parity (unchanged 30685a gate embedded as `numeric_parity`):** `executed == true`; both arms finite;
  `repeat_bitwise == true`; accept = `token_parity == true` OR `logits_rel <= 1e-3` (falsy-zero safe);
  `dequant_calls == gemm_calls == expected_matrices`; `scheduled_rows >= 1`; 30685a runtime (13) and planted (4
  rc=1) negctls all pass; the 30685a parity receipt fields are re-validated fail-closed against the real pack.
- **Arm parity (perf probe, all selected matrices):** A vs B at `parity_tokens=8` `max_rel <= 2e-2`, finite,
  repeat arm outputs bitwise identical (`memcmp`); C vs A at `parity_tokens=8` `cached_max_rel <= 2e-2`,
  finite, `cached_repeat_bitwise`; D vs A at `fused_parity_tokens=1` `fused_max_rel <= 2e-2`, `fused_finite`,
  `fused_repeat_bitwise`.  Each arm parity measured twice bitwise.
- **Performance decision gates (fresh, numeric, frozen; measured clean/exclusive):**
  - **G2 cheap-first remediation:** `decode.cached_fp16_tok_s / decode.dense_bf16_tok_s >= 0.85` (within 15% of
    the in-run dense BF16 reference; run-49 reference `14.8463 tok/s`, target approach `~14.85`), recorded in
    `probe.decision.cached_ratio` / `cached_gate_ok`.
  - **G3 fused path:** `decode.fused_tok_s >= 8.0` (lower bound of comparable gfx1151 4 bpw EXL3 decode
    reported in the card context; upstream Qwen3.8 `4.27 -> 34.9 tok/s`), recorded in
    `probe.decision.fused_gate_ok`.  A miss is an honest negative recorded with its deciding number; the gate is
    NOT relaxed and the receipt `ok` is false.
  - Ratios `cached_vs_baseline` and `fused_vs_baseline` are recorded; no summed-stack or quality claim is made.
- **MEASURE isolation (driver-owned around `measure` ONLY):** before measure the driver runs
  `bash ~/scripts/node2-test-mode.sh enter` (records stopped containers/units, targets-clear) and pauses node1
  `house-dashboard.service`; in a `finally` trap it always runs `node2-test-mode.sh exit` and restarts
  `house-dashboard.service`, verifying restore.  BUILD, parity and planted run OUTSIDE isolation; measure
  refuses fail-closed unless the driver sets `EXL3_DECODE_ISOLATED=1`.  Receipt records `isolation_verified:
  true` + `isolation` block (`driver_owned:true, phase_scope:"measure_only", isolation_verified,
  cleanup_verified, hud_paused, hud_restored, enter_rc==0, status_rc==0, targets_clear:true, hud_stop_rc==0,
  exit_rc==0, hud_start_rc==0, stopped_services:[...], psi_max<=5.0, window_ack, utc`).  The inner `measure`
  gpu_gate receipt MUST show `exit_code == 0`, `samples_n >= 1`, `psi_mem_avg10_max <= 5.0`,
  `mem_available_min_gib >= 2.0`, `gpu_busy_pct.mean >= 20.0`, `gpu_active_ratio >= 0.5`, no `LOW_GPU_UTIL` /
  `NO_GPU_SENSOR` / `LOW_GPU_ACTIVE_RATIO` flags; outer `driver-all` is marked
  `outer_gpu_gate_receipt_role:"non_measured_outer_wrapper_build_plus_measure_not_floor_gated"`.
- **Reported separately per arm:** prefill `baseline_s`/`dense_bf16_s`/`cached_fp16_s` and `*_tok_s`
  (`250 * 16 / s`); decode `baseline_s`/`dense_bf16_s`/`cached_fp16_s`/`fused_s` and `*_tok_s`
  (`128 / s`); load `exl3_s`, `dense_bf16_s`, `dense_f16_s`, plus bytes; all finite positive (loads non-negative).
- **Fail-closed negctls (decode probe):** 14 named runtime cases (`missing_pack`, `truncated_pack`,
  `missing_selection`, `empty_selection`, `duplicate_selection`, `bad_count_selection`, `missing_matrix`,
  `half_step_refused`, `non_finite_output_rejected`, `short_blob_dequant`, `short_scratch_dequant`,
  `bad_geometry_dequant`, `bad_fused_geometry_refused`, `fused_missing_input_refused`) all refused; 5 planted
  compile macros (`STRATA_NEGCTL_EXL3_DECODE_{ALLOW_BAD_SELECTION,SKIP_FINITE,SKIP_ARM_PARITY,
  SKIP_REPEAT_BITWISE,SKIP_CACHE_COUNTERS}`) each binary exits rc=1.  Plus the 4 unchanged 30685a planted
  negctl binaries each exit rc=1.
- **Single-SDK class rule:** `tools/exl3_dense_decode_remediation_phase.py` `resolve_sdk_root()`/`resolve_hipcc()`
  honor `ROCM_PATH` then `HIPCC`, pinned default `/home/ctmar/rocm/install`; no other system-SDK literals;
  probe link line is strictly `-L<sdk_root>/lib -Wl,-rpath,<sdk_root>/lib -lhipblas`.
- **Parallel host setup + dense caches:** both probes parallelize host pack blob read + cache I/O with
  `std::thread` (threads = `hardware_concurrency()` capped at 32, `>=1`); probe JSON records top-level
  `setup_s` (finite >0), `threads` (`>=1`), `setup:{threads, setup_s, host_pack_load_s, device_load_s,
  dense_bf16_load_s, dense_f16_load_s, dense_cache:{bf16:{...}, f16:{...}}}`.  Lightweight prevalidation
  receipt carries `parallel_setup{setup_s, threads, single_core_est, items, ok, probe_source_features_ok,
  mode}`; driver full_compile receipt requires `parallel_setup_ok`.
- **Node3 compile-only hipcc pass (`jigs/hipcc-prep-check.py`, auto-local):** before any node2 BUILD slot,
  `python3 ~/house/jigs/hipcc-prep-check.py --machine "" --root "$PWD" --probe
  tools/exl3_dense_decode_remediation_probe.cu --json --out
  ~/scratch/unbiased-halo/exl3-dense-decode-remediation/prevalidation/hipcc_compile_only_<probe_sha>.json`
  MUST pass (`ok:true`, `probe_sha256` == frozen probe sha, `kit:"TheRock-7.14.1"`, `offload_arch:"gfx1151"`,
  `mode:"compile_only_fsyntax_only"`).  Receipt records `hipcc_compile_only` and `sdk_fields` (incl. runtime-
  resolved `libhipblas` negctl under `<sdk_root>/lib`, not `/opt/rocm*`, soname matching, rc0, root consistent).
- **Switches:** `python3 tools/check_switches.py .` PASS **852 registered == 852 reads, ceiling 852, zero new
  env switches**.  **Docs:** `python3 tools/check_doc_citations.py "$PWD"` PASS.
- **Evidence levels:** node3 lightweight receipt (`compile_mode="lightweight_node3_prevalidation"`,
  `admission_ready=false`, `requires_hipcc_compile=true`, `requires_node2_measure_window=true`) records
  py_compile/unit tests/switches/docs/PREREG hashes/fixture selection/driver dry-run/validator round-trip +
  falsy-zero/mutation negctls/missing+truncated pack refusals/hipcc compile-only/parallel setup.  Gate admission
  requires a fresh `compile_mode="full_compile"`, `ok=true`, `admission_ready=true` node2 receipt + cold review.

## 5. Frozen gate receipt schema (validator `tools/exl3_dense_decode_remediation.py`)

- `ok:true`, `gate:"exl3-dense-decode-remediation"`; `model_config` LFM3 positive ints; `fixed_prompt` exact;
  `perf_prompt:{ids, ids_sha256, pp_tokens:250, prefill_repeats:16, decode_steps:128, parity_tokens:8,
  fused_parity_tokens:1, prompt_sha256:"1fab8eee...", prompt_len:250}`; `pack_sha256`, `selection_sha256`
  64-hex.
- `perf:{ok:true, mode:"MEASURE", isolation_verified:true, setup_s>0 finite, threads int>=1, matrices:M>=1,
  load:{exl3_s>0, dense_bf16_s>=0, dense_f16_s>=0, exl3_blob_bytes>0, dense_bf16_bytes>0, dense_f16_bytes>0},
  prefill:{baseline_s/dense_bf16_s/cached_fp16_s>0, baseline_tok_s/dense_bf16_tok_s/cached_fp16_tok_s>0,
  tokens==4000, repeats==16, baseline_dequant_calls==baseline_gemm_calls==dense_bf16_gemm_calls==
  cached_fp16_gemm_calls==M*16, cached_dequant_calls==0},
  decode:{baseline_s/dense_bf16_s/cached_fp16_s/fused_s>0, baseline_tok_s/dense_bf16_tok_s/
  cached_fp16_tok_s/fused_tok_s>0, steps==128, baseline_dequant_calls==baseline_gemm_calls==
  dense_bf16_gemm_calls==cached_fp16_gemm_calls==fused_gemv_calls==M*128, cache_materialize_dequant_calls in
  {0,M}, cache_decode_dequant_calls==0, fused_dequant_calls==0},
  decision:{cached_min_ratio:0.85, cached_ratio>=0.85, cached_gate_ok:true, cached_vs_baseline,
  fused_min_tok_s:8.0, fused_gate_ok:true, fused_vs_baseline},
  arm_parity:{matrices==M, tokens==8, max_rel<=2e-2, cached_max_rel<=2e-2, tolerance==2e-2, finite:true,
  repeat_bitwise:true, cached_finite:true, cached_repeat_bitwise:true, fused_tokens==1,
  fused_max_rel<=2e-2, fused_tolerance==2e-2, fused_finite:true, fused_repeat_bitwise:true},
  probe:{ok:true, rc:0, checks>=1, failed:0}, probe_negctls:{ok:true, runtime:[14 exact names ok:true],
  planted:[5 exact names rc:1 ok:true]}}`.
- `numeric_parity`: unchanged 30685a `prefill` section + `pack_sha256 == rec.pack_sha256`.
- `switches:{pass:true, registered:852, ceiling:852}`; `doc_citations:{pass:true}`;
  `prevalidation:{ok:true, admission_ready:true, compile_mode:"full_compile", script_sha256:<64hex>}`;
  `isolation_verified:true` + `isolation` block; `gpu_gate_receipt` inner isolated measure receipt; outer
  receipt fields as frozen in §4.
- Validator is falsy-zero safe (`logits_rel == 0.0`, `max_rel == 0.0` accepted) and refuses truncated JSON,
  missing/None/NaN/Inf/negative metrics, threshold exceedance, non-bool status fields, wrong counters, missing/
  extra named negctls, non-full_compile admission, wrong/missing outer receipt, PSI/mem failures, GPU floor.

## 6. One-command scripted pass + prevalidation plan

- Inner phases: `tools/exl3_dense_decode_remediation_phase.py --phase build|parity|measure|planted|gate`;
  tool `tools/exl3_dense_decode_remediation.py --phase select|measure|gate|dry-run`; probe
  `tools/exl3_dense_decode_remediation_probe.cu` (hipcc gfx1151).
- Build phase (node2 BUILD slot): parallel g++ compile of the 30685a parity probe + 4 parity planted binaries
  and hipcc gfx1151 compile of the decode remediation probe + 5 planted binaries (links `-lhipblas`).
- One-command driver (node2 only, inside coordinator's clean isolation window; outer wrapper receipt
  `exl3-dense-decode-remediation--driver-all.json`):

```bash
ssh node2 'timeout --kill-after=5 3600 python3 ~/house/jigs/node2-run.py --mode script --max-jobs 4 --timeout 3300 -- python3 ~/house/jigs/gpu_gate.py --gate exl3-dense-decode-remediation --phase driver-all --out ~/scratch/house/node2-gpu-gates -- python3 <NODE2_ROOT>/tools/exl3_dense_decode_remediation_prereg.py --window-ack <GO-id> --stage all --work /tmp/exl3_dense_decode_remediation_node2 --gate-out ~/scratch/house/node2-gpu-gates --pack /home/ctmar/scratch/unbiased-halo/5d640a-path-a-prep/node2-gate/lfm3_q4.exl3pack'
```

- Driver stages: `--stage all|build|parity|planted|measure|gate`; `all` order = `build` (BUILD slot, outside
  isolation) -> `parity` (unchanged 30685a real-pack parity tool; also freezes selection; outside isolation) ->
  `planted` (5 decode + 4 parity planted binaries each rc=1; outside isolation) -> `measure` (ONLY phase inside
  driver-owned isolation; clean MEASURE probe) -> `gate` (aggregate receipt assembled, numeric_parity +
  isolation attached, validated fail-closed).  `--stage measure` runs ONLY the isolated measure phase.
  `--prevalidate` runs build/parity/planted outside isolation, then the driver-owned isolated measure phase and
  writes `prevalidation_receipt.json` (`compile_mode="full_compile"`, `ok=true`, `admission_ready=true`).
- Node3 light evidence: `python3 -m unittest tools.test_exl3_dense_decode_remediation -v`;
  `python3 tools/exl3_dense_decode_remediation_prevalidate.py` writes the script-sha-keyed lightweight receipt
  under `~/scratch/unbiased-halo/exl3-dense-decode-remediation/prevalidation/<tool_sha>.json` +
  `~/house/receipts/prevalidation/<tool_sha>.json`, runs the compile-only hipcc pass (JSON under
  `.../prevalidation/hipcc_compile_only_<probe_sha>.json` + house copy), parallel_setup benchmark + source
  checks, synthetic finite LFM3 fixture (13 matrices) selection/dry-run, validator round-trip + mutations.
  Real W1 `lfm3_q4.exl3pack` parity + MEASURE perf remain PENDING node2 BUILD-slot full_compile prevalidation +
  clean MEASURE gate (pack not present on node3, no download performed).
- Resource safety: host-only prevalidation; no weights/model downloads; no live/prod changes; node2
  prevalidation/gate obeys BUILD vs MEASURE isolation per `deploy/prompts/goal-loop.md`; abort on PSI memory
  avg10 >5.0 or MemAvailable <2.0 GiB; teardown `/tmp/exl3_dense_decode_remediation_*`; receipts under
  `--gate-out`.

## 7. Frozen source identity (one row per file; checked non-tautologically by tool/tests)

| File | sha256 |
|---|---|
| `tools/exl3_dense_decode_remediation_probe.cu` | `4775b6c081ae1465fb353517d0cd3ec1ad40943b67aa1c532eaf6a53ecfb7ec7` |
| `tools/exl3_dense_decode_remediation.py` | `24ae2f89235809c47331cf7d51f67b242053197144beb6739818029e5047ea84` |
| `tools/exl3_dense_decode_remediation_phase.py` | `657013232b6de3cee592556be97bafac14998f548517f7c175244ac0a4a06df3` |
| `tools/exl3_dense_decode_remediation_prereg.py` | `7575877c5cacceb9eab6f62f65a74a098f732fdcfeacc771bcc2189aed261bb3` |
| `tools/exl3_dense_decode_remediation_prevalidate.py` | `6bf7c543b15402b0c5a044b3e4101406367814dc642358b6b790527d7df12d84` |
| `tools/test_exl3_dense_decode_remediation.py` | `fa63655e057eb473d12be27e05434e74292273271108fa89fa1ade21d252be1e` |

Baseline commit `04b0d4bd8` (+ roadmap docs `ec1c575fc`); unchanged upstream seams consumed (NO edits):
`tools/exl3_lfm3_realprefill_perf_parity_probe.cpp` (parallelized 30685a parity variant),
`tools/exl3_lfm3_realprefill.py`, `tools/exl3_pack.py`, `include/strata/exl3_loader.hpp`,
`include/strata/prefill/exl3_dense_dispatch.hpp`, `src/prefill/exl3_dense_dispatch.cpp`,
`src/prefill/exl3_integration.cpp`, `src/kernels/exl3_dense_dequant_f16.cu`, `src/kernels/exl3_wave32.cu`.
