# FROZEN PREREG — UnbiasedHalo `ec0f31` [exl3-expert-offload-bench]

Status: **FROZEN PREREG + prep landed on node3 (light edits + host-only python/synthetic-fixture checks + node3
compile-only hipcc pass on the `.cu` probe; NO node2/GPU/heavy compile, NO real weights/downloads); node2 BUILD-slot
full_compile prevalidation + clean MEASURE gate NOT RUN.**  Branch `feat/ec0f31-expert-offload-bench` off UH main
`ab0ed6775` (a2b5a8 merged); worktree `/home/ctmar/work/wt/unbiased-halo/ec0f31-expert-offload-bench`; scratch
`/home/ctmar/scratch/unbiased-halo/ec0f31-expert-offload-bench`.  No `.codegraph/` (targeted `rg`/reads).

Card: clean **MEASURE** benchmark of a synthetic QFN/qwen4exp canonical `expert_layouts` pack (NO real weights,
NO downloads) through the merged a2b5a8 canonical model attach/placement/peer guards; compare **resident** vs
**staged/offloaded expert blob streaming** on gfx1151 with fixed prompt/decode steps; numeric parity
exact/cross-arm bitwise + rel<=0.02, dequant-once semantics recorded, fail-closed named runtime + planted
(rc=1) negctls, switches 852/docs PASS, clean isolation floor>=20%, report `load_s` / `prefill_tok_s` /
`decode_tok_s` / **H2D bytes** separately, no quality/precision cuts; frozen PREREG + prevalidation receipt.

## 1. Frozen source identity (one row per file; checked non-tautologically by tool/tests)

| File | sha256 |
|---|---|
| `tools/exl3_expert_offload_bench.py` | `b7b9c435d429b831dd360ea63e907cd8d580d298ddf8fed25b801164e08c91b0` |
| `tools/exl3_expert_offload_bench_probe.cu` | `e3ba05ebf7526dbca463be07ec3637feecc13eafd2c0901466b721d0c1f6d3cf` |
| `tools/exl3_expert_offload_bench_phase.py` | `66c750c286a8c08a38ea578d2a773aff6e4531bfa57c256f512b38570ba307d0` |
| `tools/exl3_expert_offload_bench_prereg.py` | `f51a9cb457987c1f1147e7662f8f52723a14a02b39f45a6df8efb40d4edb1787` |
| `tools/exl3_expert_offload_bench_prevalidate.py` | `140f4f8391e2a9a4244ed558e1562e6684997c85e69923b79acde6385c4db464` |
| `tools/test_exl3_expert_offload_bench.py` | `bef49d13ffca3a0655ef3f3f667d4de343844a1b5f35ce5a771d147c7c1e4b41` |
| `include/strata/prefill/exl3_qfn_model_attach.hpp` | `76244afc905f9b733ce251cdb45b7632f976e223d89d52301b431b2fb7db305c` |
| `src/prefill/exl3_qfn_model_attach.cpp` | `89504570a325fcb0c00f5ab9fb06982abcdbcc654f17ede802a266782dd21021` |
| `include/strata/prefill/exl3_prefill_wiring.hpp` | `ea999eaae80d68dfacbf9a32202a8452de83fbcedb37c0dd081ce399497c79ff` |
| `src/prefill/exl3_prefill_wiring.cpp` | `2545424300dba402eee2a7c1ea936e2a22ad6e6660d7c157fa3bdb6393982bde` |
| `include/strata/prefill/exl3_prompt.hpp` | `2dd478b4baa10324e6650ca81de39a707625e22f19c939c5b09902f56628d3a3` |
| `src/prefill/exl3_prompt.cpp` | `3964b11540780b72dd5b1b36733ba20346e993a295c8acf3623ae9ecba0fbf77` |
| `include/strata/prefill/exl3_integration.hpp` | `46d1365c5ca6af470e49074a9da6bc95fe683dcc478f4da203f7c67b91fdba53` |
| `src/prefill/exl3_integration.cpp` | `137d4c684c3ad55b1b452db627856937ab20d9c67223606e60a23549be2cb2c7` |
| `src/kernels/exl3_dequant_f16.cu` | `18a2f03e834f8b52e31ae3a5a9b933d0734274f6767b1d5ba835a1b51ef669b0` |
| `src/kernels/exl3_wave32.cu` | `2e97f7491f522c6c9f140297ce9772d38df2d7c28acd792cbfd1d09418ac4511` |
| `tools/exl3_qfn_model_attach.py` | `426cce559bbf927fa3fea6b2d707a3a3146111223f48363b768f6d88f0cee9ac` |
| `tools/exl3_qfn_validate.py` | `6360afe2197e324a06b0153d5714b4f7ca9b3a1d47fa62ba84b3510b0662aa5d` |
| `docs/EXL3_QFN_MODEL_ATTACH_PREREG.md` | `e178fa46f0dd00b537a92bc91630e0dc594a157258f1fdcbb25ea7f6bd5c0930` |

PREREG sha256 is bound separately (`prevalidation.prereg_sha256` == live `docs/EXL3_EXPERT_OFFLOAD_BENCH_PREREG.md`
sha256; PREREG does not hash itself).  No product/quant/precision code changes: only new benchmark tools/docs;
a2b5a8 canonical attach/guard/wiring sources are consumed read-only.

## 2. Frozen synthetic fixture / fixed prompt-decode / arms (NEVER relaxed; fix lands in code)

- **Synthetic QFN/qwen4exp canonical pack (NO real weights/downloads):** deterministic fixture from
  `tools/exl3_qfn_model_attach.py::make_qfn_attach_fixture` (qwen4exp: `hidden_size=256`, `num_hidden_layers=2`,
  `num_attention_heads=4`, `num_key_value_heads=2`, `head_dim=64`, `vocab_size=128`, `moe_intermediate_size=128`,
  `num_experts=2`; dense shared-expert/attention matrices + canonical `expert_layouts` v8 mixed-rate; all-even
  non-half-step bitrates).  **Frozen fixture sha256 =**
  `e24be702f47552ca67df8e1359a051b4a5dae6cb569647478ac2a6d6da04b3b9`, **bytes = 722619**, deterministic double-build
  equality required.  Expert blobs (`(layer,expert)`: offset / blob_bytes / gu_k2 / d_k2):
  `(0,0): 358336 / 26880 / 4 / 4`, `(0,1): 385216 / 47360 / 8 / 6`, `(1,0): 638912 / 26880 / 4 / 4`,
  `(1,1): 665792 / 47360 / 8 / 6`; total expert blob bytes 148480, max blob 47360, mixed-rate (2 distinct
  blob_bytes) enforced fail-closed by `select_subset`.
- **Canonical attach/placement/peer guards (a2b5a8):** pack loaded through `load_qfn_model_attach` with
  `stage_scheduled_blobs=true`, `max_scheduled_matrices=4`, `max_scheduled_bytes=16 MiB`,
  `require_canonical_expert_layouts=true`; `wire_qfn_model_attach`; `mixed_family_layers==2`,
  `non_uniform_expert_layers>=1`, `expert_uniform_layout==false`.  `validate_qfn_model_attach_profile` must
  refuse `peer_mode=true`, refuse `uniform_cache_open=true`, refuse `engine_staging_or_cache_active=true`, and
  allow sized per-expert slots (default profile); `peer_refusal_reason()` non-empty,
  `v8_uniform_cache_open_verdict().allowed==false`, `v8_sized_cache_open_verdict().allowed==true`; bounded
  dense scheduled staging `0 < staged_matrices <= max_matrices`, `0 < staged_bytes <= max_bytes`.
- **Fixed prompt/decode steps (frozen):** prefill prompt **128 tokens** = **4 chunks x 32 tokens**, 32 repeats;
  per chunk each layer (2) x expert (2) dispatches with **16 routed rows/expert** (2 experts x 16 = 32 tokens/
  layer/chunk) => **512 prefill dispatches/arm**; `prefill_tok_s = (128 * 32) / prefill_s = 4096 / prefill_s`.
  Decode **128 steps x 16 repeats**, 1 row/step, 2 layer dispatches/step with expert routing
  `expert = (step + layer) % 2` => **4096 decode dispatches/arm**; `decode_tok_s = (128 * 16) / decode_s =
  2048 / decode_s`.  Fixed deterministic FP16 activation input `0.2*sin(0.31*i + 0.7)` (max 64 rows device
  buffer).
- **Arm `resident`:** all 4 expert blobs loaded once to device memory at load (H2D counted in `h2d_bytes.load`);
  every dispatch reads the resident device blob via the resolver hook (scheduled_blob=nullptr; resolver calls ==
  dispatches); zero per-step H2D.
- **Arm `staged`:** expert blobs held in pinned host buffers (`hipHostMalloc`, H2D=0 at load); one bounded
  per-expert device staging slot (max blob bytes 47360) filled by `hipMemcpyAsync` per dispatch (scheduled_blob
  override path, **zero resolver calls**), **H2D bytes counted exactly as the dispatched expert blob bytes**.
  Sizing is per-expert (mixed-rate), allowed by the a2b5a8 sized-per-expert-slot policy.
- **No quality/precision cuts:** fp16 GEMM/swiglu and EXL3 Wave32/Hadamard dequant-once kernels are unchanged
  production seam kernels; only weight-blob residency/streaming differs; no quantization or arithmetic change.

## 3. Frozen numeric / MEASURE gates (NEVER relaxed; fix lands in code)

- **Numeric parity (device vs host CPU reference seam, all 4 experts at 8 rows, both arms):** dequant
  **max_rel <= 1e-3**, gate/up->swiglu->down chain **max_rel <= 2e-2**, all finite; repeat dispatch (fresh
  dequant+chain per arm) **bitwise identical** (`gu16`/`down16`/`down_acc` memcmp); **cross-arm resident vs
  staged bitwise identical** (`cross_arm_rel <= 2e-2` required, bitwise exact required); parity rows detail
  (4 rows: `(0,0),(0,1),(1,0),(1,1)`) all thresholds/repeat/cross-arm/ok.
- **Dequant-once semantics (recorded per PREREG):** per expert dispatch `dequant_calls == 1`, `gemm_calls == 2`,
  `swiglu_calls == 1` independent of routed rows; aggregate counts: parity total 16 dispatches => dequant 16 /
  GEMM 32 / swiglu 16; per arm prefill 512 dispatches => dequant 512 / GEMM 1024 / swiglu 512; per arm decode
  4096 dispatches => dequant 4096 / GEMM 8192 / swiglu 4096; resolver calls resident = dispatches, staged = 0.
- **load_s / prefill / decode / H2D bytes reported separately:** `load_s.resident` and `load_s.staged` finite
  > 0 (pack load/guards + arm setup; `pack_guard_s`/`prefetch_s` recorded); per-arm prefill/decode tok/s
  finite > 0; H2D bytes separately per arm and phase: resident `{load:148480, prefill:0, decode:0,
  total:148480}`; staged `{load:0, prefill:19005440 (=128 chunks/repeats x 148480), decode:152043520
  (=16 repeats x 2 layers x 64/each expert x bytes), total:171048960}` — exact equality enforced.
- **Fail-closed negctls (named):**
  - Runtime (8, each refused `ok:true`): `missing_pack`, `truncated_pack`, `short_staged_blob`,
    `missing_expert`, `unknown_layer`, `mixed_peer_profile_peer`, `mixed_profile_uniform_cache`,
    `engine_staging_mixed_refused`.
  - Planted compile macros (5, each binary MUST exit **rc=1**):
    `STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_ALLOW_SHORT_STAGED_BLOB`,
    `STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_SKIP_CROSS_ARM_PARITY`,
    `STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_SKIP_REPEAT_BITWISE`,
    `STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_ALLOW_MIXED_PEER`,
    `STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_SKIP_DEQUANT_ONCE`.
- **Switches:** `python3 tools/check_switches.py .` PASS **852 registered == 852 literal reads, ceiling 852,
  zero new env switches** (benchmark is CLI/env-free opt-in tooling outside include/src/frontend).
- **Docs:** `python3 tools/check_doc_citations.py "$PWD"` PASS.
- **Clean MEASURE isolation + GPU floor (driver-owned boundary around `measure` ONLY):** the driver runs
  `bash ~/scripts/node2-test-mode.sh enter` + pauses node1 `house-dashboard.service` BEFORE measure and always
  runs `node2-test-mode.sh exit` + restarts `house-dashboard.service` in `finally`; `measure` refuses fail-closed
  unless `EXL3_OFFLOAD_ISOLATED=1` is set by the driver.  `build`/`parity`/`planted` run OUTSIDE isolation.
  The `measure` gpu_gate receipt MUST have `exit_code==0`, `samples_n>=1`, `psi_mem_avg10_max<=5.0`,
  `mem_available_min_gib>=2.0`, `gpu_busy_pct.mean>=20.0`, `gpu_active_ratio>=0.5`, no `LOW_GPU_UTIL` /
  `NO_GPU_SENSOR` / `LOW_GPU_ACTIVE_RATIO` flags (wrapped with `--min-gpu-pct 20.0 --low-util-mean 20.0`).
  Aggregate gate receipt records `isolation_verified:true` + isolation block (`driver_owned:true`,
  `phase_scope:"measure_only"`, `cleanup_verified`, `hud_paused`, `hud_restored`, `targets_clear`,
  `enter_rc==0`, `status_rc==0`, `hud_stop_rc==0`, `exit_rc==0`, `hud_start_rc==0`, `stopped_services`,
  `psi_max<=5.0`, `window_ack`, `utc`).  Outer `driver-all` wrapper is a MIXED non-measured wrapper marked
  `outer_gpu_gate_receipt_role:"non_measured_outer_wrapper_build_plus_measure_not_floor_gated"`; GPU floor is
  enforced ONLY on the inner isolated `measure` receipt.
- **Pinned single-kit SDK + node3 compile-only hipcc + parallel setup_s/threads (MANDATORY):**
  - Probe compile uses one resolved SDK root (`ROCM_PATH` then `HIPCC` kit then pinned
    `/home/ctmar/rocm/install`; no `/opt/rocm` literals), recording `sdk_root`, `hipcc`, `hipcc_version`,
    `link_flags`; no SDK mixing.
  - Before any node2 BUILD slot, `.cu` probe MUST pass node3 compile-only hipcc via the auto-local jig
    (`--machine ""`, never remote): `python3 ~/house/jigs/hipcc-prep-check.py --machine "" --root "$PWD" --probe
    tools/exl3_expert_offload_bench_probe.cu --json --out
    ~/scratch/unbiased-halo/ec0f31-expert-offload-bench/prevalidation/hipcc_compile_only_<probe_sha>.json`.
    Receipt records `hipcc_compile_only` `{ok:true, probe_sha256==live probe sha, kit:"TheRock-7.14.1",
    offload_arch:"gfx1151", mode:"compile_only_fsyntax_only", ...}` + `sdk_fields`
    `{sdk_root, hipcc, hipcc_version, libhipblas_soname, libhipblas_realpath, runtime_resolved_libhipblas,
    negctl_runtime_resolved_libhipblas:{ok, under_sdk_root, not_under_opt_rocm, soname_matches},
    source_prep_root_consistent}`; the runtime-resolved libhipblas negctl links/runs tiny `hipblasCreate`
    against the SAME SDK root with `LD_LIBRARY_PATH` stripped.
  - Parallel setup: probe uses `std::thread` with `hardware_concurrency()` capped at 32 to prefetch all 4 expert
    blobs concurrently; probe JSON + measure/parity receipts + node3 prevalidation record `setup_s > 0` and
    `threads >= 1` (`parallel_setup` block; node3 threadpool blob-read probe + source feature checks).

### Forged upstream reference citations (card directive; cited only, NOT fetched/verified offline, NOT thresholds)

The card asks the PREREG to cite forged upstream refs.  These are recorded as reference identifiers only — no
network fetch occurred on node3 and no threshold/fixture value is derived from them:
- `vcruz305/exllamav3-amd` — `README.strix-halo.md` (Strix Halo / gfx1151 AMD ROCm EXL3 inference reference).
- `CarouselAether/rocm_exl3` — ROCm EXL3 reference implementation.
(Existing repo `README.md` also lists `vcruz305/exllamav3-amd` as a Strix Halo reference.)

## 4. Frozen gate receipt schema (validator `tools/exl3_expert_offload_bench.py`)

- Top-level: `ok:true`, `gate:"exl3-expert-offload-bench"`, `mode:"MEASURE"`, `pack_sha256` == frozen fixture
  sha; `fixture:{sha256,bytes:722619,deterministic:true,family:"qwen4exp",no_real_weights:true}`;
  `model_config` exact frozen geometry; `fixed_config` exact frozen prompt/decode numbers; `expert_blobs` exact
  frozen 4-blob manifest.
- `mixed_family_guards:{ok, peer_mode_refused, uniform_cache_refused, sized_cache_allowed,
  engine_staging_refused all true, mixed_family_layers>=1, non_uniform_expert_layers>=1,
  scheduled_bounds:{ok:true, max_matrices,max_bytes,staged_matrices>0<=max,staged_bytes>0<=max}}`.
- `parity:{ok, setup_s>0, threads>=1, negctls:{ok, cases:[8 runtime all ok]},
  parity_block:{ok, dequant_max_rel<=1e-3, gemm_max_rel<=2e-2, cross_arm_max_rel<=2e-2, dequant_once:true,
  repeat_bitwise:true, cross_arm_bitwise:true, finite:true, layers:2, experts:4, rows:8,
  dequant_calls:16, gemm_calls:32, swiglu_calls:16, rows_detail:[4 rows ok]}}`.
- `measure:{ok, setup_s>0, threads>=1, load_s:{resident>0, staged>0, pack_guard_s>0},
  prefill:{resident, staged each {prefill_tok_s>0, prefill_s>0, load_s==load_s.<arm>, tokens:128, chunks:4,
  chunk_tokens:32, repeats:32, dispatches:512, dequant:512, gemm:1024, swiglu:512, resolve:512/0,
  h2d_bytes_load/prefill/total exact, ok:true}}, decode:{resident, staged each {decode_tok_s>0, decode_s>0,
  load_s==load_s.<arm>, steps:128, repeats:16, dispatches:4096, dequant:4096, gemm:8192, swiglu:4096,
  resolve:4096/0, h2d bytes exact, ok:true}}, h2d_bytes:{resident/staged exact frozen totals}}`.
- `fail_closed_negctls:{ok, all_rc1, runtime:[8 named all ok], planted:[5 named rc1 ok]}`;
  `switches:{pass:true, registered:852, ceiling:852}`; `doc_citations:{pass:true}`.
- `prevalidation:{ok:true, admission_ready:true, compile_mode:"full_compile",
  script_sha256==live driver sha, prereg_sha256==live PREREG sha,
  source_identity:{all 19 §1 rows == live sha}, binaries:{exact 6 compiled binaries: probe + neg_<5 macros>,
  each 64hex}, hipcc_compile_only:{ok, probe_sha256==live probe sha, kit, offload_arch:"gfx1151",
  mode:"compile_only_fsyntax_only"}, sdk_fields:{sdk_root, hipcc, hipcc_version, libhipblas_soname,
  negctl_runtime_resolved_libhipblas ok/under_sdk_root/not_under_opt_rocm/soname_matches,
  source_prep_root_consistent}}`.
- `gpu_gate_receipt:{exit_code:0, samples_n>=1, psi_mem_avg10_max<=5.0, mem_available_min_gib>=2.0,
  gpu_busy_pct.mean>=20.0, gpu_active_ratio>=0.5, flags without LOW_GPU_UTIL/NO_GPU_SENSOR/
  LOW_GPU_ACTIVE_RATIO}`; `isolation_verified:true`; `isolation` block as §3;
  `outer_gpu_gate_receipt:"exl3-expert-offload-bench--driver-all.json"`,
  `outer_gpu_gate_receipt_role:"non_measured_outer_wrapper_build_plus_measure_not_floor_gated"`.
- Validator is falsy-zero safe (`0.0` metrics accepted), refuses NaN/Inf/negative/threshold exceedance, wrong
  counters, wrong H2D bytes, non-bit-identical, missing/extra names/rows, stale shas, non-full_compile admission,
  PSI/mem/GPU-floor failures, missing/present isolation fields, and bad outer receipt name/role.

## 5. One-command scripted pass + prevalidation plan

```bash
ssh node2 'timeout --kill-after=5 2400 python3 ~/house/jigs/node2-run.py --mode script --max-jobs 4 --timeout 2100 -- python3 ~/house/jigs/gpu_gate.py --gate exl3-expert-offload-bench --phase driver-all --out ~/scratch/house/node2-gpu-gates -- python3 <NODE2_ROOT>/tools/exl3_expert_offload_bench_prereg.py --window-ack <GO-id> --stage all --work /tmp/exl3_expert_offload_bench_node2 --gate-out ~/scratch/house/node2-gpu-gates'
```

- Driver phases: `fixture` (deterministic synthetic pack) -> `build` (parallel pinned-SDK hipcc gfx1151 probe +
  5 planted negctls, outside isolation) -> `parity` (device vs host reference parity, repeat/cross-arm bitwise,
  dequant-once, guards, runtime negctls; outside isolation) -> `planted` (5 planted binaries each rc=1; outside
  isolation) -> `measure` (driver-owned clean MEASURE isolation boundary: enter/HUD-stop -> measure -> exit/
  HUD-start; resident then staged arms; load_s/prefill/decode/H2D separate; >=20% GPU floor) -> `gate`
  (aggregate receipt validated fail-closed).
- Node3 light prevalidation (NO GPU/real weights/heavy compile): `python3 tools/exl3_expert_offload_bench_prevalidate.py`
  writes script-sha-keyed receipt under `~/scratch/unbiased-halo/ec0f31-expert-offload-bench/prevalidation/` +
  `~/house/receipts/prevalidation/` (`compile_mode:"lightweight_node3_prevalidation"`, `admission_ready:false`).
  Evidence: py_compile, unittest zero skips, switches 852, doc citations, frozen PREREG hashes, fixture
  determinism + mixed-rate selection, aggregate receipt round-trip/falsy-zero/mutations, missing/truncated pack
  refusal, `hipcc_compile_only` auto-local via `hipcc-prep-check.py --machine ""`, pinned `sdk_fields` +
  runtime-resolved libhipblas negctl, parallel setup `setup_s`/`threads`.  Only the node2 BUILD-slot driver
  `--prevalidate` emits `compile_mode:"full_compile"`, `admission_ready:true`.
- Resource safety: host/Python checks + synthetic fixture only; gfx1151 device probe is clean MEASURE with no
  downloads/weights; abort on PSI memory avg10 >5.0 or MemAvailable <2.0 GiB (SIGTERM then SIGKILL process
  group); teardown `/tmp/exl3_expert_offload_bench_*` unless `--keep-work`; receipts under `--gate-out`.
- Cold review before any node2 BUILD/MEASURE admission; no node2 GPU/perf claim is made by this node3 prep card.
