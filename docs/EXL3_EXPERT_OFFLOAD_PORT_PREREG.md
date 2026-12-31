# FROZEN PREREG — UnbiasedHalo `833356` [exl3-expert-offload-port]

Status: **R1 REFROZEN PREREG (post run-59 source rework: probe arm_json per-phase cache counter serialization fixed; regression tests added) — prep landed on node3 (light edits + host-only python/synthetic-fixture checks + node3
compile-only hipcc pass on the `.cu` probe; NO node2/GPU/heavy compile, NO real weights/downloads, NO external
clone); node2 BUILD-slot full_compile prevalidation + clean MEASURE gate NOT RUN.**  Branch
`feat/833356-expert-offload-port` off UH main `e3c21e495` (ec0f31 merged at `b3dc0201c`); worktree
`/home/ctmar/work/wt/unbiased-halo/833356-expert-offload-port`; scratch
`/home/ctmar/scratch/unbiased-halo/833356-expert-offload-port`.  No `.codegraph/` (targeted `rg`/reads).

Card: forged upstream expert-offload/MoE cache path port for gfx1151 on the ec0f31 synthetic QFN `expert_layouts`
inputs through the a2b5a8 attach/placement guards: adapt the proven upstream expert-offload/MoE cache design
(cite exact project/file/commit below), add a bounded MoE expert-cache arm alongside the ec0f31 resident/staged
baseline arms, exact parity / rel<=0.02 / cross-arm + repeat bitwise where active, dequant semantics per PREREG,
12 runtime + 8 planted negctls rc1, switches 852/docs PASS, clean MEASURE vs ec0f31 resident/staged baseline
(floor>=20%), report `load_s` / `prefill_tok_s` / `decode_tok_s` / H2D bytes separately, no quality/precision
cuts, `hipcc-prep-check` auto-local + parallel `setup_s`/`threads` + pinned SDK, frozen PREREG + prevalidation
receipt.

## 1. Frozen source identity (one row per file; checked non-tautologically by tool/tests)

| File | sha256 |
|---|---|
| `tools/exl3_expert_offload_port.py` | `94d9eabaf1895e904448993be24d8f6fd4bab0af16f354c302830fc8d51b34e7` |
| `tools/exl3_expert_offload_port_probe.cu` | `55a43b9d269c3d0c9a3ccbd2ab644ce1acc9df29507e2ef96b051aa1848cabd5` |
| `tools/exl3_expert_offload_port_phase.py` | `3f2a1dfcabbbd6bc62f3e6970626c0a0c44789eac5917754c3d9b5e3b8921283` |
| `tools/exl3_expert_offload_port_prereg.py` | `2a2a3e318201f896b5acc2cdd8395d23ab401a11edc70e42777ebaaebb4e4f75` |
| `tools/exl3_expert_offload_port_prevalidate.py` | `19bcb97125a1ec502ad0a189dd6ef76ba46d763e09bc3461da896bd727cc768d` |
| `tools/test_exl3_expert_offload_port.py` | `76b7409ed95bc2a9545b1a945d64c32ae85bc18686ee4538ef97be2c781e727f` |
| `tools/exl3_expert_offload_bench.py` | `eeb70010af4114b2539447a3b58822c68dc75ee98b90229dfd614365f1c0ffa7` |
| `docs/EXL3_EXPERT_OFFLOAD_BENCH_PREREG.md` | `742f7f5ab630fbc970c792372a853c64adcef86e4c56d46d927ec8e7331d38b3` |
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

PREREG sha256 is bound separately (`prevalidation.prereg_sha256` == live `docs/EXL3_EXPERT_OFFLOAD_PORT_PREREG.md`
sha256; PREREG does not hash itself).  No product/quant/precision code changes: only new benchmark tools/docs;
ec0f31 baseline harness + a2b5a8 canonical attach/guard/wiring sources are consumed read-only.

## 2. Upstream / forged-path comparison (design source, attribution, license)

Standing principle (roadmap `docs/ROADMAP-v0.6.0.md`): for a proven performance gap, first adapt the proven
upstream/community implementation on this hardware rather than reinventing.  **No external source was copied or
downloaded into this tree; no network fetch / clone was performed** (PA GO required before any external
download).  Attribution/license headers are carried in the new probe file header.

| Source (project / file) | Pinned commit | License | Design elements | How adapted here |
|---|---|---|---|---|
| `vcruz305/exllamav3-amd` `README.strix-halo.md` (earlier gfx1151 Strix Halo EXL3 port; watermark `e00ee9e2a`, recorded in `~/house/jigs/state/upstream-watermarks.json`, status quiet/superseded) | `e00ee9e2a` | MIT (per `~/house/deploy/upstreams.yaml`; attribution required) | gfx1151 EXL3 expert/offload staging + cache design: host-resident expert store, bounded device slots, on-demand transfer, reuse of resident slots | New `cached` arm adapts the design onto the ec0f31 synthetic QFN mixed-rate `expert_layouts` inputs: pinned host store for all 4 experts + bounded per-expert-sized GPU slots (4 slots = 4-expert family, slot cap = max blob 47360 B, `max_cache_bytes` 189440 B) + deterministic LRU eviction, lazy first-access fill, hit/miss/eviction accounting, H2D bytes charged only on cache misses; compressed EXL3 blob cached unchanged; no vendor file edited or copied |
| `turboderp-org/exllamav3` `master` (active upstream EXL3 + ROCm codec anchor) | `4a6d9e225` (watermark) | MIT (per upstreams.yaml) | EXL3 format/codec + expert cache/materialization anchor | consumed only through existing repo format loader/parity and seam kernels; unchanged |
| `CarouselAether/rocm_exl3` | **unresolved locally** — no local clone; exact commit resolution requires clone/network fetch -> **pending PA GO**; no source copied | verify before any reuse (no source copied here) | ROCm EXL3 reference implementation (fused decode/staging/cache family) | Design-family reference only; no source copied, no threshold/fixture derived from it; any reuse requires PA GO + exact commit pin |

Honest scope note: this card does **not** add a new dequant/GEMM kernel or change precision/quantization; it ports
the forged upstream MoE expert-cache **residency/offload path** (bounded slots + host store + LRU + miss-only H2D)
around the unchanged EXL3 Wave32/Hadamard dequant-once + fp16 GEMM/swiglu production seam on the ec0f31 synthetic
fixture.  No real weights/downloads; no real-model quality/perf claim.

## 3. Frozen synthetic fixture / fixed prompt-decode / arms (NEVER relaxed; fix lands in code)

- **Synthetic QFN/qwen4exp canonical pack (identical to ec0f31, NO real weights/downloads):** deterministic
  fixture from `tools/exl3_qfn_model_attach.py::make_qfn_attach_fixture` (qwen4exp: `hidden_size=256`,
  `num_hidden_layers=2`, `num_attention_heads=4`, `num_key_value_heads=2`, `head_dim=64`, `vocab_size=128`,
  `moe_intermediate_size=128`, `num_experts=2`; canonical `expert_layouts` v8 mixed-rate; all-even non-half-step
  bitrates).  **Frozen fixture sha256 =**
  `e24be702f47552ca67df8e1359a051b4a5dae6cb569647478ac2a6d6da04b3b9`, **bytes = 722619**, deterministic
  double-build equality required.  Expert blobs (`(layer,expert)`: offset / blob_bytes / gu_k2 / d_k2):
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
- **Fixed prompt/decode steps (frozen, same as ec0f31):** prefill prompt **128 tokens** = **4 chunks x 32 tokens**,
  32 repeats; per chunk each layer (2) x expert (2) dispatches with **16 routed rows/expert** => **512 prefill
  dispatches/arm**; `prefill_tok_s = (128 * 32) / prefill_s`.  Decode **128 steps x 16 repeats**, 1 row/step,
  2 layer dispatches/step with expert routing `expert = (step + layer) % 2` => **4096 decode dispatches/arm**;
  `decode_tok_s = (128 * 16) / decode_s`.  Fixed deterministic FP16 activation input `0.2*sin(0.31*i + 0.7)`
  (max 64 rows device buffer).
- **Arm `resident` (ec0f31 baseline, unchanged):** all 4 expert blobs loaded once to device memory at load
  (resolver hook path; resolver calls == dispatches); H2D `{load:148480, prefill:0, decode:0, total:148480}`.
- **Arm `staged` (ec0f31 baseline, unchanged):** pinned host blobs + one bounded per-expert device staging slot
  filled by `hipMemcpyAsync` per dispatch (scheduled_blob path, zero resolver calls); H2D
  `{load:0, prefill:19005440, decode:152043520, total:171048960}` exact.
- **Arm `cached` (new forged upstream MoE expert-cache path):** pinned host store for all 4 expert blobs + bounded
  per-expert-sized GPU slots: `max_slots=4`, `slot_bytes=47360` (max mixed-rate blob), `max_cache_bytes=189440`,
  policy `lru_deterministic`; lazy first-access fill (miss -> `hipMemcpyAsync` into a slot; H2D bytes += blob_bytes),
  hit reuses the cached device slot with zero H2D; eviction picks deterministic least-recently-used slot on miss;
  scheduled_blob slot path (zero resolver calls); cache holds compressed EXL3 blob unchanged (dequant-once seam
  untouched).  Frozen access sequence (same fixed prompt/decode as above): prefill first chunk warms all 4 experts
  (4 misses = 148480 B H2D), remaining 508 prefill dispatches hit; decode all 4096 dispatches hit (warm slots
  persist from prefill).  Frozen cache expectations: `prefill {hits:508, misses:4, evictions:0, lookups:512,
  h2d:148480}`, `decode {hits:4096, misses:0, evictions:0, lookups:4096, h2d:0}`, `used_bytes_max=148480 <=
  max_cache_bytes`; H2D `{load:0, prefill:148480, decode:0, total:148480}` exact.  Parity also runs a dedicated
  2-slot LRU eviction exercise over sequence blob indices `{0,1,0,2,0,1}`: `hits=2, misses=4, evictions=2,
  h2d=148480`, plus parity cache warmup accounting `hits=4, misses=4, evictions=0, h2d=148480`.

## 4. Frozen numeric / MEASURE gates (NEVER relaxed; fix lands in code)

- **Numeric parity (device vs host CPU reference seam, all 4 experts at 8 rows, all 3 arms):** dequant
  **max_rel <= 1e-3**, gate/up->swiglu->down chain **max_rel <= 2e-2**, **cached arm max_rel <= 2e-2**, all
  finite; repeat dispatch (fresh dequant+chain per arm) **bitwise identical** (`gu16`/`down16`/`down_acc`
  memcmp) for resident, staged AND cached; **cross-arm bitwise identical** across all pairs (resident/staged,
  resident/cached, staged/cached; `cross_arm_max_rel <= 2e-2` required, bitwise exact required); parity rows
  detail (4 rows: `(0,0),(0,1),(1,0),(1,1)`) all thresholds/repeat/cross-arm/cached_rel/ok.
- **Dequant-once semantics (recorded per PREREG):** per expert dispatch `dequant_calls == 1`, `gemm_calls == 2`,
  `swiglu_calls == 1` independent of routed rows and of residency arm; aggregate counts: parity 3 arms x 4 experts
  x 2 repeats = **24 dispatches => dequant 24 / GEMM 48 / swiglu 24**; per arm prefill 512 dispatches => dequant
  512 / GEMM 1024 / swiglu 512; per arm decode 4096 dispatches => dequant 4096 / GEMM 8192 / swiglu 4096; resolver
  calls resident = dispatches, staged = 0, cached = 0.
- **load_s / prefill / decode / H2D bytes reported separately:** `load_s.{resident,staged,cached}` finite > 0
  (pack load/guards + arm setup; `pack_guard_s`/`prefetch_s` recorded); per-arm prefill/decode tok/s finite > 0;
  H2D bytes separately per arm and phase: resident `{load:148480, prefill:0, decode:0, total:148480}`; staged
  `{load:0, prefill:19005440, decode:152043520, total:171048960}`; cached `{load:0, prefill:148480, decode:0,
  total:148480}` — exact equality enforced.
- **Baseline comparison gate (frozen):** cached arm must not be slower than the ec0f31 staged baseline on the
  clean MEASURE: `prefill.cached.prefill_tok_s >= prefill.staged.prefill_tok_s` and
  `decode.cached.decode_tok_s >= decode.staged.decode_tok_s`; receipt records `comparison` block with
  `cache_prefill_not_slower`, `cache_decode_not_slower`, `ok`, and cached-vs-staged / cached-vs-resident ratios.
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
- **Fail-closed negctls (named, 12 runtime + 8 planted rc1):**
  - Runtime (12, each refused `ok:true`): `missing_pack`, `truncated_pack`, `short_staged_blob`,
    `missing_expert`, `unknown_layer`, `mixed_peer_profile_peer`, `mixed_profile_uniform_cache`,
    `engine_staging_mixed_refused`, `cache_oversized_slot_refused`, `cache_unknown_expert_refused`,
    `cache_capacity_zero_refused`, `cache_short_blob_refused`.
  - Planted compile macros (8, each binary MUST exit **rc=1**): the 5 ec0f31 macros
    (`STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_{ALLOW_SHORT_STAGED_BLOB,SKIP_CROSS_ARM_PARITY,SKIP_REPEAT_BITWISE,ALLOW_MIXED_PEER,SKIP_DEQUANT_ONCE}`)
    plus 3 cache macros
    `STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_PORT_{ALLOW_CACHE_OVERFLOW,SKIP_CACHE_HIT_ACCOUNTING,SKIP_CACHE_EVICTION_LRU}`.
- **Switches / docs:** `python3 tools/check_switches.py .` PASS **852 registered == 852 literal reads, ceiling
  852, zero new env switches** (benchmark CLI/env-free tooling outside include/src/frontend); doc citations PASS.
- **Pinned single-kit SDK + node3 compile-only hipcc + parallel setup_s/threads (MANDATORY):**
  - Probe compile uses one resolved SDK root (`ROCM_PATH` then `HIPCC` kit then pinned
    `/home/ctmar/rocm/install`; no `/opt/rocm` literals), recording `sdk_root`, `hipcc`, `hipcc_version`,
    `link_flags`; no SDK mixing.
  - Before any node2 BUILD slot, `.cu` probe MUST pass node3 compile-only hipcc via the auto-local jig
    (`--machine ""`, never remote):
    `python3 ~/house/jigs/hipcc-prep-check.py --machine "" --root "$PWD" --probe tools/exl3_expert_offload_port_probe.cu --json --out ~/scratch/unbiased-halo/833356-expert-offload-port/prevalidation/hipcc_compile_only_<probe_sha>.json`.
    Receipt records `hipcc_compile_only` `{ok:true, probe_sha256==live probe sha, kit:"TheRock-7.14.1",
    offload_arch:"gfx1151", mode:"compile_only_fsyntax_only", ...}` + `sdk_fields` `{sdk_root, hipcc,
    hipcc_version, libhipblas_soname, libhipblas_realpath, runtime_resolved_libhipblas,
    negctl_runtime_resolved_libhipblas:{ok, under_sdk_root, not_under_opt_rocm, soname_matches},
    source_prep_root_consistent}`; runtime-resolved libhipblas negctl links/runs tiny `hipblasCreate` against the
    SAME SDK root with `LD_LIBRARY_PATH` stripped.
  - Parallel setup: probe uses `std::thread` with `hardware_concurrency()` capped at 32 to prefetch all 4 expert
    blobs concurrently; probe JSON + measure/parity receipts + node3 prevalidation record `setup_s > 0` and
    `threads >= 1` (`parallel_setup` block; node3 threadpool blob-read probe + source feature checks including
    `ExpertCache`/`cache_acquire`/`cached` arm).

## 5. Frozen gate receipt schema (validator `tools/exl3_expert_offload_port.py`)

- Top-level: `ok:true`, `gate:"exl3-expert-offload-port"`, `mode:"MEASURE"`, `pack_sha256` == frozen fixture
  sha; `fixture:{sha256,bytes:722619,deterministic:true,family:"qwen4exp",no_real_weights:true}`;
  `model_config` exact frozen geometry; `fixed_config` exact frozen prompt/decode numbers; `expert_blobs` exact
  frozen 4-blob manifest.
- `mixed_family_guards:{ok, peer_mode_refused, uniform_cache_refused, sized_cache_allowed,
  engine_staging_refused all true, v8_peer_refusal_nonempty, v8_uniform_open_refused, v8_sized_open_allowed all
  true, mixed_family_layers>=1, non_uniform_expert_layers>=1, scheduled_bounds:{ok:true, max_matrices,max_bytes,
  staged_matrices>0<=max,staged_bytes>0<=max}}` (fail-closed union of parity+measure blocks).
- `parity:{ok, setup_s>0, threads>=1, negctls:{ok, cases:[12 runtime all ok]},
  parity_block:{ok, dequant_max_rel<=1e-3, gemm_max_rel<=2e-2, cross_arm_max_rel<=2e-2,
  cached_max_rel<=2e-2, dequant_once:true, repeat_bitwise:true, cross_arm_bitwise:true, cached_ok:true,
  cached_repeat_bitwise:true, cached_cross_arm_bitwise:true, cache_lru_eviction_ok:true, finite:true,
  layers:2, experts:4, rows:8, dequant_calls:24, gemm_calls:48, swiglu_calls:24, cache_parity_hits:4,
  cache_parity_misses:4, cache_parity_evictions:0, cache_parity_h2d_bytes:148480, cache_eviction_hits:2,
  cache_eviction_misses:4, cache_eviction_evictions:2, cache_eviction_h2d_bytes:148480,
  rows_detail:[4 rows ok incl cached_rel]}}`.
- `measure:{ok, setup_s>0, threads>=1, load_s:{resident>0, staged>0, cached>0, pack_guard_s>0},
  prefill/decode each {resident, staged, cached each {*_tok_s>0, *_s>0, load_s==load_s.<arm>, tokens:128,
  chunks:4, chunk_tokens:32, repeats:32, dispatches:512, dequant:512, gemm:1024, swiglu:512, resolve:512/0/0,
  h2d bytes exact, ok:true}; cached arm also cache_hits/cache_misses/cache_evictions/cache_lookups exact
  (prefill 508/4/0/512, decode 4096/0/0/4096)}, h2d_bytes:{resident,staged,cached exact frozen totals},
  cache:{ok, max_slots:4, slot_bytes:47360, max_cache_bytes:189440, policy:"lru_deterministic",
  used_bytes_max:148480, prefill_hits:508, prefill_misses:4, prefill_evictions:0, decode_hits:4096,
  decode_misses:0, decode_evictions:0}, comparison:{cache_prefill_not_slower:true,
  cache_decode_not_slower:true, ratios, ok:true}}`.
- `fail_closed_negctls:{ok, all_rc1, runtime:[12 named all ok], planted:[8 named rc1 ok]}`;
  `switches:{pass:true, registered:852, ceiling:852}`; `doc_citations:{pass:true}`.
- `prevalidation:{ok:true, admission_ready:true, compile_mode:"full_compile",
  script_sha256==live driver sha, prereg_sha256==live PREREG sha,
  source_identity:{all 21 §1 rows == live sha}, binaries:{exact 9 compiled binaries: probe + neg_<8 macros>,
  each 64hex}, hipcc_compile_only:{ok, probe_sha256==live probe sha, kit, offload_arch:"gfx1151",
  mode:"compile_only_fsyntax_only"}, sdk_fields:{sdk_root, hipcc, hipcc_version, libhipblas_soname,
  negctl_runtime_resolved_libhipblas ok/under_sdk_root/not_under_opt_rocm/soname_matches,
  source_prep_root_consistent}}`.
- `gpu_gate_receipt:{exit_code:0, samples_n>=1, psi_mem_avg10_max<=5.0, mem_available_min_gib>=2.0,
  gpu_busy_pct.mean>=20.0, gpu_active_ratio>=0.5, flags without LOW_GPU_UTIL/NO_GPU_SENSOR/
  LOW_GPU_ACTIVE_RATIO}`; `isolation_verified:true`; `isolation` block as §4;
  `outer_gpu_gate_receipt:"exl3-expert-offload-port--driver-all.json"`,
  `outer_gpu_gate_receipt_role:"non_measured_outer_wrapper_build_plus_measure_not_floor_gated"`.
- Validator is falsy-zero safe (`0.0` metrics accepted), refuses NaN/Inf/negative/threshold exceedance, wrong
  counters, wrong H2D bytes, wrong cache counters/config/comparison, non-bit-identical, missing/extra
  names/rows, stale shas, non-full_compile admission, PSI/mem/GPU-floor failures, missing/present isolation
  fields, and bad outer receipt name/role.

## 6. One-command scripted pass + prevalidation plan

```bash
ssh node2 'timeout --kill-after=5 2400 python3 ~/house/jigs/node2-run.py --mode script --max-jobs 4 --timeout 2100 -- python3 ~/house/jigs/gpu_gate.py --gate exl3-expert-offload-port --phase driver-all --out ~/scratch/house/node2-gpu-gates -- python3 <NODE2_ROOT>/tools/exl3_expert_offload_port_prereg.py --window-ack <GO-id> --stage all --work /tmp/exl3_expert_offload_port_node2 --gate-out ~/scratch/house/node2-gpu-gates'
```

- Driver phases: `fixture` -> `build` (parallel pinned-SDK hipcc gfx1151 probe + 8 planted negctls, outside
  isolation) -> `parity` (3-arm device vs host reference parity, repeat/cross-arm bitwise, dequant-once, cache
  LRU eviction exercise, guards, runtime negctls; outside isolation) -> `planted` (8 planted binaries each rc=1;
  outside isolation) -> `measure` (driver-owned clean MEASURE isolation boundary: enter/HUD-stop -> measure ->
  exit/HUD-start; resident then staged then cached arms; load_s/prefill/decode/H2D separate; >=20% GPU floor) ->
  `gate` (aggregate receipt validated fail-closed).
- Node3 light prevalidation (NO GPU/real weights/heavy compile):
  `python3 tools/exl3_expert_offload_port_prevalidate.py` writes script-sha-keyed receipt under
  `~/scratch/unbiased-halo/833356-expert-offload-port/prevalidation/` + `~/house/receipts/prevalidation/`
  (`compile_mode:"lightweight_node3_prevalidation"`, `admission_ready:false`).  Evidence: py_compile, unittest
  zero skips, switches 852, doc citations, frozen PREREG hashes (21 rows), fixture determinism + mixed-rate
  selection, aggregate receipt round-trip/falsy-zero/mutations (incl cache gates), missing/truncated pack
  refusal, `hipcc_compile_only` auto-local via `hipcc-prep-check.py --machine ""`, pinned `sdk_fields` +
  runtime-resolved libhipblas negctl, parallel setup `setup_s`/`threads`.  Only the node2 BUILD-slot driver
  `--prevalidate` emits `compile_mode:"full_compile"`, `admission_ready:true`.
- Resource safety: host/Python checks + synthetic fixture only; gfx1151 device probe is clean MEASURE with no
  downloads/weights; abort on PSI memory avg10 >5.0 or MemAvailable <2.0 GiB (SIGTERM then SIGKILL process
  group); teardown `/tmp/exl3_expert_offload_port_*` unless `--keep-work`; receipts under `--gate-out`.
- Cold review before any node2 BUILD/MEASURE admission; no node2 GPU/perf claim is made by this node3 prep card.
