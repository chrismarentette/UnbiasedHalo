# FROZEN PREREG — UnbiasedHalo `3e4412` [exl3-expert-offload-port-r2]

Status: **R1 REFROZEN PREREG (run-62 planted `SKIP_DEQUANT_ONCE` fail guard restored in probe + regression test; no threshold change) + prep landed on node3 (light edits + host-only python/synthetic-fixture checks + node3
compile-only hipcc pass on the `.cu` probe + node3 devkit parallel prebuild `-j6` into card scratch staging; NO
node2/GPU/heavy node2 compile, NO real weights/downloads, NO external clone); node2 BUILD-slot authoritative
full_compile/full_compile-verify + clean MEASURE gate NOT RUN.**  Branch `feat/3e4412-expert-offload-port-r2`
off UH main `d419a07c6`; worktree `/home/ctmar/work/wt/unbiased-halo/3e4412-expert-offload-port-r2`;
scratch `/home/ctmar/scratch/unbiased-halo/3e4412-expert-offload-port-r2`.  No `.codegraph/` (targeted `rg`/reads).

Card: Track A next-depth prep behind `833356`/`ec0f31`: multi-layer shaped synthetic QFN `expert_layouts`
fixture (4 layers x 2 experts = 8 shaped mixed-rate blobs) + eviction-boundary LRU stress; resident vs
staged/offload vs bounded MoE expert-cache arms through the merged a2b5a8 canonical attach/placement/peer guards
and the `833356` forged upstream expert-cache harness; numeric parity `rel<=0.02` cross-arm/repeat bitwise;
consistent per-phase cache counters; fail-closed named runtime + planted (rc=1) negctls; switches 852/docs PASS;
clean MEASURE floor>=20%; report `load_s` / `prefill_tok_s` / `decode_tok_s` / H2D bytes separately; forged
upstream refs cited; `hipcc-prep-check` auto-local + parallel `setup_s`/`threads` + pinned SDK + node3 devkit
prebuild; frozen PREREG + prevalidation receipt; cold review before node2 BUILD/MEASURE; no quality/precision cuts.

## 1. Frozen source identity (one row per file; checked non-tautologically by tool/tests)

| File | sha256 |
|---|---|
| `tools/exl3_expert_offload_port_r2.py` | `6a5af858034c50dbd6ee5d8e68c8e33d7ec0274f7eedaa941edbc755261032bb` |
| `tools/exl3_expert_offload_port_r2_probe.cu` | `1f9e6a70372e66a115c7736833b2a44fd1c5be5c079d9dffc74002df58f3b18e` |
| `tools/exl3_expert_offload_port_r2_phase.py` | `ee4a704b9f3d68942f06ef83998f843497eb02cf887cadb8dd30b36d7c14a04a` |
| `tools/exl3_expert_offload_port_r2_prereg.py` | `128ec4638910c18c28e0a235928e08af22fd632dd64371d8b2ab890c7de0ef9e` |
| `tools/exl3_expert_offload_port_r2_prevalidate.py` | `dbfd343dee81bb8fb9bd45af96dae4ff2cf40309fbf80a5b62e536ed45c224d7` |
| `tools/test_exl3_expert_offload_port_r2.py` | `983e47c01b9ebde10dae072ba7d0782419075c954d9312c678aea8a87db53409` |
| `tools/exl3_expert_offload_port.py` | `94d9eabaf1895e904448993be24d8f6fd4bab0af16f354c302830fc8d51b34e7` |
| `tools/exl3_expert_offload_port_probe.cu` | `55a43b9d269c3d0c9a3ccbd2ab644ce1acc9df29507e2ef96b051aa1848cabd5` |
| `tools/exl3_expert_offload_port_phase.py` | `3f2a1dfcabbbd6bc62f3e6970626c0a0c44789eac5917754c3d9b5e3b8921283` |
| `tools/exl3_expert_offload_port_prereg.py` | `2a2a3e318201f896b5acc2cdd8395d23ab401a11edc70e42777ebaaebb4e4f75` |
| `tools/exl3_expert_offload_port_prevalidate.py` | `19bcb97125a1ec502ad0a189dd6ef76ba46d763e09bc3461da896bd727cc768d` |
| `tools/test_exl3_expert_offload_port.py` | `76b7409ed95bc2a9545b1a945d64c32ae85bc18686ee4538ef97be2c781e727f` |
| `docs/EXL3_EXPERT_OFFLOAD_PORT_PREREG.md` | `526a46593ce1ba80ced0748b070fe8dfcc621412d9c5cb8d6b7b84e673e2705e` |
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

PREREG sha256 is bound separately (`prevalidation.prereg_sha256` == live
`docs/EXL3_EXPERT_OFFLOAD_PORT_R2_PREREG.md` sha256; PREREG does not hash itself).  No product/quant/precision
code changes: only new R2 benchmark tools/docs; the prior `833356` forged-cache port, `ec0f31` synthetic
baseline harness and a2b5a8 canonical attach/guard/wiring sources are consumed read-only.

## 2. Upstream / forged-path comparison (design source, attribution, license)

Standing principle (roadmap `docs/ROADMAP-v0.6.0.md`): for a proven performance gap, first adapt the proven
upstream/community implementation on this hardware rather than reinventing.  **No external source was copied or
downloaded into this tree; no network fetch / clone was performed** (PA GO required before any external
download).  Attribution/license headers are carried in the R2 probe file header.

| Source (project / file) | Pinned commit | License | Design elements | How adapted here |
|---|---|---|---|---|
| `vcruz305/exllamav3-amd` `README.strix-halo.md` (earlier gfx1151 Strix Halo EXL3 port; watermark `e00ee9e2a`, recorded in `~/house/jigs/state/upstream-watermarks.json`, status quiet/superseded) | `e00ee9e2a` | MIT (per `~/house/deploy/upstreams.yaml`; attribution required) | gfx1151 EXL3 expert/offload staging + cache design: host-resident expert store, bounded device slots, on-demand transfer, reuse of resident slots | R2 extends the `833356` cached arm to the multi-layer shaped 4x2=8-expert synthetic QFN family: pinned host store for all 8 experts + bounded per-expert-sized GPU slots (`max_slots=8`, `slot_bytes=51456`, `max_cache_bytes=411648`) + deterministic LRU eviction, lazy fill, hit/miss/eviction accounting, H2D charged only on misses, plus **eviction-boundary stress** at capacity `N-1=7` and exact capacity `N=8`; compressed EXL3 blob cached unchanged; no vendor file edited or copied |
| `turboderp-org/exllamav3` `master` (active upstream EXL3 + ROCm codec anchor) | `4a6d9e225` (watermark) | MIT (per upstreams.yaml) | EXL3 format/codec + expert cache/materialization anchor | consumed only through existing repo format loader/parity and seam kernels; unchanged |
| `CarouselAether/rocm_exl3` | **unresolved locally** — no local clone; exact commit resolution requires clone/network fetch -> **pending PA GO**; no source copied | verify before any reuse (no source copied here) | ROCm EXL3 reference implementation (fused decode/staging/cache family) | Design-family reference only; no source copied, no threshold/fixture derived from it; any reuse requires PA GO + exact commit pin |

Honest scope note: this card does **not** add a new dequant/GEMM kernel or change precision/quantization; it
extends the forged upstream MoE expert-cache **residency/offload path** (bounded slots + host store + LRU +
miss-only H2D + eviction-boundary stress) onto a multi-layer shaped synthetic QFN fixture through the unchanged
EXL3 Wave32/Hadamard dequant-once + fp16 GEMM/swiglu production seam.  No real weights/downloads; no real-model
quality/perf claim.

## 3. Frozen multi-layer shaped synthetic fixture / fixed prompt-decode / arms (NEVER relaxed; fix lands in code)

- **Multi-layer shaped synthetic QFN/qwen4exp canonical pack (identical builder semantics to ec0f31, NO real
  weights/downloads):** deterministic fixture from
  `tools/exl3_expert_offload_port_r2.py::make_fixture`: `hidden_size=256`, `num_hidden_layers=4`,
  `layer_types=["linear_attention","full_attention","linear_attention","full_attention"]`,
  `num_attention_heads=4`, `num_key_value_heads=2`, `head_dim=64`, `vocab_size=128`,
  `moe_intermediate_size=128`, `num_experts=2`; canonical `expert_layouts` v8 shaped mixed-rate with all-even
  non-half-step bitrates per `(layer, expert)`:
  `(0,0)=(4,4)`, `(0,1)=(8,6)`, `(1,0)=(6,4)`, `(1,1)=(8,8)`, `(2,0)=(4,6)`, `(2,1)=(8,6)`,
  `(3,0)=(6,6)`, `(3,1)=(4,4)` (gate/up K2 mul1, down K2 mul1).  **Frozen fixture sha256 =**
  `ad19b9c5a8ff4ed899d4356654495f374637c4cd89a7d7ca169126bf928396ad`, **bytes = 1420887**, deterministic
  double-build equality required.  Expert blobs `(layer,expert)`: `offset / blob_bytes / gu_k2 / d_k2`:
  `(0,0): 358336 / 26880 / 4 / 4`, `(0,1): 385216 / 47360 / 8 / 6`,
  `(1,0): 638912 / 35072 / 6 / 4`, `(1,1): 673984 / 51456 / 8 / 8`,
  `(2,0): 1054656 / 30976 / 4 / 6`, `(2,1): 1085632 / 47360 / 8 / 6`,
  `(3,0): 1339328 / 39168 / 6 / 6`, `(3,1): 1378496 / 26880 / 4 / 4`;
  total expert blob bytes `305152`, max blob `51456` (= slot_bytes cap), 6 distinct blob sizes
  (`26880,47360,35072,51456,30976,39168`) enforcing shaped mixed-rate fail-closed by `select_subset`.
- **Canonical attach/placement/peer guards (a2b5a8):** pack loaded through `load_qfn_model_attach` with
  `stage_scheduled_blobs=true`, `max_scheduled_matrices=4`, `max_scheduled_bytes=16 MiB`,
  `require_canonical_expert_layouts=true`; `wire_qfn_model_attach`; `mixed_family_layers==4`,
  `non_uniform_expert_layers>=1`, `expert_uniform_layout==false`.  `validate_qfn_model_attach_profile` must
  refuse `peer_mode=true`, refuse `uniform_cache_open=true`, refuse `engine_staging_or_cache_active=true`, and
  allow sized per-expert slots (default profile); `peer_refusal_reason()` non-empty,
  `v8_uniform_cache_open_verdict().allowed==false`, `v8_sized_cache_open_verdict().allowed==true`; bounded
  dense scheduled staging `0 < staged_matrices <= max_matrices`, `0 < staged_bytes <= max_bytes`.
- **Fixed prompt/decode steps (frozen):** prefill prompt **128 tokens** = **4 chunks x 32 tokens**, 32 repeats;
  per chunk each of 4 layers x 2 experts (8 per chunk) dispatches with **16 routed rows/expert** =>
  **1024 prefill dispatches/arm**; `prefill_tok_s = (128 * 32) / prefill_s`.  Decode **128 steps x 16 repeats**,
  1 row/step, 4 layer dispatches/step with expert routing `expert = (step + layer) % 2` => **8192 decode
  dispatches/arm**; `decode_tok_s = (128 * 16) / decode_s`.  Fixed deterministic FP16 activation input
  `0.2*sin(0.31*i + 0.7)` (max 64 rows device buffer).
- **Arm `resident` (ec0f31 baseline semantics):** all 8 expert blobs loaded once to device memory at load
  (resolver hook path; resolver calls == dispatches); H2D `{load:305152, prefill:0, decode:0, total:305152}`.
- **Arm `staged` (ec0f31 baseline semantics):** pinned host blobs (8) + one bounded per-expert device staging
  slot (max blob bytes `51456`) filled by `hipMemcpyAsync` per dispatch (scheduled_blob path, zero resolver
  calls); H2D `{load:0, prefill:39059456, decode:312475648, total:351535104}` exact
  (prefill = 128 x 305152; decode = 1024 x 305152).
- **Arm `cached` (forged upstream MoE expert-cache path, multi-layer shaped + boundary stress):** pinned host
  store for all 8 expert blobs + bounded per-expert-sized GPU slots: `max_slots=8`, `slot_bytes=51456`
  (max shaped blob), `max_cache_bytes=411648`, policy `lru_deterministic`; lazy first-access fill (miss ->
  `hipMemcpyAsync` into a slot; H2D bytes += blob_bytes), hit reuses cached device slot with zero H2D;
  eviction picks deterministic least-recently-used slot on miss; scheduled_blob slot path (zero resolver calls);
  cache holds compressed EXL3 blob unchanged (dequant-once seam untouched).  Frozen access sequence: prefill
  warms all 8 experts in chunk/repeat 1 (8 misses = 305152 B H2D) then remaining 1016 prefill dispatches hit;
  decode all 8192 dispatches hit.  Frozen cache expectations: `prefill {hits:1016, misses:8, evictions:0,
  lookups:1024, h2d:305152}`, `decode {hits:8192, misses:0, evictions:0, lookups:8192, h2d:0}`,
  `used_bytes_max=305152 <= max_cache_bytes`; H2D `{load:0, prefill:305152, decode:0, total:305152}` exact.
  Parity cache accounting `hits=8, misses=8, evictions=0, h2d=305152`, `used_bytes_max=305152`.
- **Eviction-boundary stress (frozen deterministic LRU exercises):**
  - capacity `N-1 = 7` over 8-expert shaped family with sequence indices `{0,1,2,3,4,5,6,0,7,1,0,7,7}`:
    `hits=4, misses=9, evictions=2, h2d=352512 (=305152+bytes[1])`.
  - exact capacity `N = 8` with sequence `{0,1,2,3,4,5,6,7,0,1,2,3,4,5,6,7}`: `hits=8, misses=8,
    evictions=0, h2d=305152`.

## 4. Frozen numeric / MEASURE gates (NEVER relaxed; fix lands in code)

- **Numeric parity (device vs host CPU reference seam, all 8 shaped experts at 8 rows, all 3 arms):** dequant
  **max_rel <= 1e-3**, gate/up->swiglu->down chain **max_rel <= 2e-2**, **cached arm max_rel <= 2e-2**, all
  finite; repeat dispatch (fresh dequant+chain per arm) **bitwise identical** (`gu16`/`down16`/`down_acc`
  memcmp) for resident, staged AND cached; **cross-arm bitwise identical** across all pairs (resident/staged,
  resident/cached, staged/cached; `cross_arm_max_rel <= 2e-2` required, bitwise exact required); parity rows
  detail (8 rows `(0,0)..(3,1)`) all thresholds/repeat/cross-arm/cached_rel/ok.
- **Dequant-once semantics:** per expert dispatch `dequant_calls == 1`, `gemm_calls == 2`, `swiglu_calls == 1`
  independent of routed rows and residency arm; aggregate: parity 3 arms x 8 experts x 2 repeats = **48
  dispatches => dequant 48 / GEMM 96 / swiglu 48**; per arm prefill 1024 dispatches => dequant 1024 / GEMM 2048
  / swiglu 1024; per arm decode 8192 dispatches => dequant 8192 / GEMM 16384 / swiglu 8192; resolver calls
  resident = dispatches, staged = 0, cached = 0.
- **load_s / prefill / decode / H2D bytes reported separately:** `load_s.{resident,staged,cached}` finite > 0
  (pack load/guards + arm setup; `pack_guard_s`/`prefetch_s` recorded); per-arm prefill/decode tok/s finite > 0;
  H2D bytes exact per arm/phase: resident `{load:305152, prefill:0, decode:0, total:305152}`; staged
  `{load:0, prefill:39059456, decode:312475648, total:351535104}`; cached
  `{load:0, prefill:305152, decode:0, total:305152}`.
- **Baseline comparison gate (frozen):** cached arm must not be slower than staged baseline on clean MEASURE:
  `prefill.cached.prefill_tok_s >= prefill.staged.prefill_tok_s` and
  `decode.cached.decode_tok_s >= decode.staged.decode_tok_s`; receipt comparison block records flags + ratios.
- **Clean MEASURE isolation + GPU floor (driver-owned boundary around `measure` ONLY):** driver runs
  `bash ~/scripts/node2-test-mode.sh enter` + pauses node1 `house-dashboard.service` BEFORE measure and always
  runs `node2-test-mode.sh exit` + restarts `house-dashboard.service` in `finally`; `measure` refuses fail-closed
  unless `EXL3_OFFLOAD_ISOLATED=1` is set by the driver.  `build`/`parity`/`planted` run OUTSIDE isolation.
  `measure` gpu_gate receipt MUST have `exit_code==0`, `samples_n>=1`, `psi_mem_avg10_max<=5.0`,
  `mem_available_min_gib>=2.0`, `gpu_busy_pct.mean>=20.0`, `gpu_active_ratio>=0.5`, no `LOW_GPU_UTIL` /
  `NO_GPU_SENSOR` / `LOW_GPU_ACTIVE_RATIO` flags (`--min-gpu-pct 20.0 --low-util-mean 20.0`).
  Aggregate gate receipt records `isolation_verified:true` + driver-owned isolation block; outer driver-all
  wrapper is marked `non_measured_outer_wrapper_build_plus_measure_not_floor_gated`.
- **Fail-closed negctls (named, 12 runtime + 8 planted rc1):**
  - Runtime (12, each refused `ok:true`): `missing_pack`, `truncated_pack`, `short_staged_blob`,
    `missing_expert`, `unknown_layer`, `mixed_peer_profile_peer`, `mixed_profile_uniform_cache`,
    `engine_staging_mixed_refused`, `cache_oversized_slot_refused`, `cache_unknown_expert_refused`,
    `cache_capacity_zero_refused`, `cache_short_blob_refused`.
  - Planted compile macros (8, each binary MUST exit **rc=1**): the 5 ec0f31 macros
    (`STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_{ALLOW_SHORT_STAGED_BLOB,SKIP_CROSS_ARM_PARITY,SKIP_REPEAT_BITWISE,ALLOW_MIXED_PEER,SKIP_DEQUANT_ONCE}`)
    plus 3 cache macros
    `STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_PORT_R2_{ALLOW_CACHE_OVERFLOW,SKIP_CACHE_HIT_ACCOUNTING,SKIP_CACHE_EVICTION_LRU}`.
- **Switches / docs:** `python3 tools/check_switches.py .` PASS **852 registered == 852 literal reads, ceiling
  852, zero new env switches**; `python3 tools/check_doc_citations.py "$PWD"` PASS.
- **Pinned single-kit SDK + node3 compile-only hipcc + parallel setup_s/threads + node3 devkit prebuild:**
  - Probe compile on node2 uses one resolved SDK root (`ROCM_PATH` then `HIPCC` kit then pinned
    `/home/ctmar/rocm/install`; no `/opt/rocm` literals), recording `sdk_root`, `hipcc`, `hipcc_version`,
    `link_flags`; no SDK mixing.
  - Before any node2 BUILD slot, `.cu` probe MUST pass node3 compile-only hipcc via auto-local jig
    (`--machine ""`, never remote):
    `python3 ~/house/jigs/hipcc-prep-check.py --machine "" --root "$PWD" --probe tools/exl3_expert_offload_port_r2_probe.cu --json --out ~/scratch/unbiased-halo/3e4412-expert-offload-port-r2/prevalidation/hipcc_compile_only_<probe_sha>.json`.
    Receipt records `hipcc_compile_only` `{ok:true, probe_sha256==live probe sha, kit:"TheRock-7.14.1",
    offload_arch:"gfx1151", mode:"compile_only_fsyntax_only", ...}` + `sdk_fields` with pinned SDK identity and
    runtime-resolved libhipblas negctl (`under_sdk_root`, `not_under_opt_rocm`, `soname_matches`).
  - **Node3 devkit parallel prebuild (manager directive):** prevalidation compiles the R2 probe + 8 planted
    negctl binaries + 12 core objects on node3 with the node3 ROCm devkit
    (`~/scratch/house/node3-rocm-devkit/install`, `node3-build.sh` TheRock-7.14.1 gfx1151) at full width
    **-j6** (`nice -n 19`, leaves ~1 core for nemo-speech; target node3 load 5-8), staging binaries/objects under
    `~/scratch/unbiased-halo/3e4412-expert-offload-port-r2/prebuild/` with `SHA256SUMS`; receipt `node3_prebuild`
    records `compile_cmd`, `compile_s`, `prebuild_s`, `jobs`/`j_width`, `sdk_root`, `kit`, `offload_arch`,
    `staged_binaries`, `staged_objects`, manifest sha.  Node2 authoritative full_compile remains link/verify.
  - Parallel setup: probe uses `std::thread` with `hardware_concurrency()` capped at 32 to prefetch all 8 expert
    blobs concurrently; probe JSON + measure/parity receipts + node3 prevalidation record `setup_s > 0` and
    `threads >= 1` (`parallel_setup` block; node3 threadpool blob-read probe + source feature checks including
    `ExpertCache`/`cache_acquire`/`cached` arm/eviction-boundary tokens).

### Forged upstream reference citations (card directive; cited only, NOT fetched/verified offline, NOT thresholds)

- `vcruz305/exllamav3-amd` — `README.strix-halo.md` @ `e00ee9e2a` (Strix Halo / gfx1151 AMD ROCm EXL3
  expert/offload staging + cache reference, MIT).
- `turboderp-org/exllamav3` `master` @ `4a6d9e225` (EXL3 codec/cache anchor, MIT).
- `CarouselAether/rocm_exl3` — ROCm EXL3 reference implementation (commit unresolved locally pending PA GO; no
  source copied).

## 5. Frozen gate receipt schema (validator `tools/exl3_expert_offload_port_r2.py`)

- Top-level: `ok:true`, `gate:"exl3-expert-offload-port-r2"`, `mode:"MEASURE"`, `pack_sha256` == frozen fixture
  sha `ad19b9c5...`; `fixture:{sha256,bytes:1420887,deterministic:true,family:"qwen4exp",no_real_weights:true}`;
  `model_config` exact frozen 4-layer geometry; `fixed_config` exact frozen prompt/decode numbers; `expert_blobs`
  exact frozen 8-blob manifest.
- `mixed_family_guards:{ok, peer_mode_refused, uniform_cache_refused, sized_cache_allowed,
  engine_staging_refused, v8_peer_refusal_nonempty, v8_uniform_open_refused, v8_sized_open_allowed all true,
  mixed_family_layers>=1, non_uniform_expert_layers>=1, scheduled_bounds ok/bounds}`.
- `parity:{ok, setup_s>0, threads>=1, negctls:{ok, cases:[12 runtime all ok]},
  parity_block:{ok, dequant_max_rel<=1e-3, gemm_max_rel<=2e-2, cross_arm_max_rel<=2e-2,
  cached_max_rel<=2e-2, dequant_once:true, repeat_bitwise:true, cross_arm_bitwise:true, cached_ok:true,
  cached_repeat_bitwise:true, cached_cross_arm_bitwise:true, cache_lru_eviction_ok:true,
  cache_eviction_boundary_ok:true, cache_exact_boundary_ok:true, finite:true, layers:4, experts:8, rows:8,
  dequant_calls:48, gemm_calls:96, swiglu_calls:48, cache_parity_hits:8, cache_parity_misses:8,
  cache_parity_evictions:0, cache_parity_h2d_bytes:305152, cache_eviction_capacity:7, cache_eviction_hits:4,
  cache_eviction_misses:9, cache_eviction_evictions:2, cache_eviction_h2d_bytes:352512, cache_exact_capacity:8,
  cache_exact_hits:8, cache_exact_misses:8, cache_exact_evictions:0, cache_exact_h2d_bytes:305152,
  rows_detail:[8 rows ok incl cached_rel]}}`.
- `measure:{ok, setup_s>0, threads>=1, load_s:{resident>0, staged>0, cached>0, pack_guard_s>0},
  prefill/decode each {resident, staged, cached each {*_tok_s>0, *_s>0, load_s==load_s.<arm>, tokens:128,
  chunks:4, chunk_tokens:32, repeats:32, dispatches:1024 (prefill)/8192 (decode), dequant/gemm/swiglu exact,
  resolve:1024/8192 resident else 0, h2d bytes exact, ok:true}; cached arm cache counters exact per phase:
  prefill 1016/8/0/1024, decode 8192/0/0/8192}, h2d_bytes:{resident,staged,cached exact frozen totals},
  cache:{ok, max_slots:8, slot_bytes:51456, max_cache_bytes:411648, policy:"lru_deterministic",
  used_bytes_max:305152, prefill_hits:1016, prefill_misses:8, prefill_evictions:0, decode_hits:8192,
  decode_misses:0, decode_evictions:0}, comparison:{cache_prefill_not_slower:true,
  cache_decode_not_slower:true, ratios, ok:true}}`.
- `fail_closed_negctls:{ok, all_rc1, runtime:[12 named all ok], planted:[8 named rc1 ok]}`;
  `switches:{pass:true, registered:852, ceiling:852}`; `doc_citations:{pass:true}`.
- `prevalidation:{ok:true, admission_ready:true, compile_mode:"full_compile",
  script_sha256==live driver sha, prereg_sha256==live PREREG sha,
  source_identity:{all 28 §1 rows == live sha}, binaries:{exact 9 compiled binaries: probe + neg_<8 macros>,
  each 64hex}, hipcc_compile_only:{ok, probe_sha256==live probe sha, kit, offload_arch:"gfx1151",
  mode:"compile_only_fsyntax_only"}, sdk_fields:{sdk_root, hipcc, hipcc_version, libhipblas_soname,
  negctl_runtime_resolved_libhipblas ok/under_sdk_root/not_under_opt_rocm/soname_matches,
  source_prep_root_consistent}}`.
- `gpu_gate_receipt:{exit_code:0, samples_n>=1, psi_mem_avg10_max<=5.0, mem_available_min_gib>=2.0,
  gpu_busy_pct.mean>=20.0, gpu_active_ratio>=0.5, flags without LOW_GPU_UTIL/NO_GPU_SENSOR/
  LOW_GPU_ACTIVE_RATIO}`; `isolation_verified:true`; `isolation` block as §4;
  `outer_gpu_gate_receipt:"exl3-expert-offload-port-r2--driver-all.json"`,
  `outer_gpu_gate_receipt_role:"non_measured_outer_wrapper_build_plus_measure_not_floor_gated"`.
- Validator is falsy-zero safe (`0.0` metrics accepted), refuses NaN/Inf/negative/threshold exceedance, wrong
  counters, wrong H2D bytes, wrong per-phase/global cache counters, wrong eviction-boundary/exact-boundary
  counters, wrong cache config/comparison, non-bit-identical, missing/extra names/rows, stale shas,
  non-full_compile admission, PSI/mem/GPU-floor failures, missing/present isolation fields, bad outer receipt.

## 6. One-command scripted pass + prevalidation plan

```bash
ssh node2 'timeout --kill-after=5 2400 python3 ~/house/jigs/node2-run.py --mode script --max-jobs 4 --timeout 2100 -- python3 ~/house/jigs/gpu_gate.py --gate exl3-expert-offload-port-r2 --phase driver-all --out ~/scratch/house/node2-gpu-gates -- python3 <NODE2_ROOT>/tools/exl3_expert_offload_port_r2_prereg.py --window-ack <GO-id> --stage all --work /tmp/exl3_expert_offload_port_r2_node2 --gate-out ~/scratch/house/node2-gpu-gates'
```

- Driver phases: `fixture` -> `build` (parallel pinned-SDK hipcc gfx1151 probe + 8 planted negctls, outside
  isolation) -> `parity` (3-arm device vs host reference parity, repeat/cross-arm bitwise, dequant-once, cache
  LRU + eviction-boundary + exact-boundary exercises, guards, runtime negctls; outside isolation) -> `planted`
  (8 planted binaries each rc=1; outside isolation) -> `measure` (driver-owned clean MEASURE isolation boundary:
  enter/HUD-stop -> measure -> exit/HUD-start; resident then staged then cached arms; load_s/prefill/decode/H2D
  separate; >=20% GPU floor) -> `gate` (aggregate receipt validated fail-closed).
- Node3 light prevalidation (NO GPU/real weights/heavy node2 compile):
  `python3 tools/exl3_expert_offload_port_r2_prevalidate.py` writes script-sha-keyed receipt under
  `~/scratch/unbiased-halo/3e4412-expert-offload-port-r2/prevalidation/` + `~/house/receipts/prevalidation/`
  (`compile_mode:"lightweight_node3_prevalidation"`, `admission_ready:false`).  Evidence: py_compile, unittest
  zero skips, switches 852, doc citations, frozen PREREG hashes (28 rows), fixture determinism + 8-expert shaped
  mixed-rate selection, aggregate receipt round-trip/falsy-zero/mutations (incl cache + boundary gates),
  missing/truncated pack refusal, `hipcc_compile_only` auto-local via `hipcc-prep-check.py --machine ""`,
  pinned `sdk_fields` + runtime-resolved libhipblas negctl, parallel setup `setup_s`/`threads`, and node3 devkit
  prebuild (`-j6`, nice 19, compile_cmd/compile_s/prebuild_s, staged binaries/objects, manifest sha).  Only the
  node2 BUILD-slot driver `--prevalidate` emits `compile_mode:"full_compile"`, `admission_ready:true`.
- Resource safety: host/Python checks + synthetic fixture only; gfx1151 device probe is clean MEASURE with no
  downloads/weights; abort on PSI memory avg10 >5.0 or MemAvailable <2.0 GiB; teardown
  `/tmp/exl3_expert_offload_port_r2_*` unless `--keep-work`; receipts under `--gate-out`.
- Cold review before any node2 BUILD/MEASURE admission; no node2 GPU/perf claim is made by this node3 prep card.
