# FROZEN PREREG-node2 UnbiasedHalo `ea35cb-dense-mlp-fullpath` [Dense-EXL3 MLP full-path integration]

Status: **FROZEN PREREG for implementation card `bc7a5a` (exl3-dense-mlp-fullpath-impl); implementation landed on node3
(light edits only, NO node3 compile); NOT RUN on node2 (BUILD/GPU/prevalidation later).**  Current post-P1/P2-fix tree:
branch `feat/exl3-review-p1-fixes` off main `1e8d80327`, worktree
`/home/ctmar/work/wt/unbiased-halo/exl3-review-p1-fixes`, scratch
`/home/ctmar/scratch/unbiased-halo/exl3-review-p1-fixes`; merged checkout default `/home/ctmar/work/UnbiasedHalo`.
Historical implementation header (superseded): branch `feat/bc7a5a-mlp-fullpath-impl` off main `382e7ef58`; worktree
`/home/ctmar/work/wt/unbiased-halo/bc7a5a-mlp-fullpath-impl`; scratch
`/home/ctmar/scratch/unbiased-halo/bc7a5a-mlp-fullpath-impl`.  No `.codegraph/` (targeted `rg`/reads).  This card implements the
dense-EXL3 MLP full-path integration per `docs/EXL3_DENSE_MLP_FULLPATH_SPEC.md` (loader host + scheduled/device blobs,
device dequant-once hook, prefill scheduled-blob wiring, host/device tests, named/planted negctls, frozen gate
driver); all code/test/device/real-pack gates below are frozen criteria for node2 BUILD/GPU admission, not claims
of node2 execution on node3.

## 1. Frozen implementation source identity (bc7a5a @554831a25->clean rework table, one row per file)

| File | sha256 |
|---|---|
| `include/strata/prefill/exl3_dense_wiring.hpp` | `0d9181678619bf4fdc986643c61038f2cf4ff0f1c4db20312eebcd9c4f203316` |
| `src/prefill/exl3_dense_wiring.cpp` | `65038984677271f5e3a7bd97568d396f279fc3f2234e2c4fd36ceeedfc1ecebd` |
| `include/strata/prefill/exl3_dense_callsite.hpp` | `0909a1914c4371a9eadd815042e1559960229ba7f04969d7782d53bd673355a5` |
| `src/prefill/exl3_dense_callsite.cpp` | `d1b03cd99cdad18be61dda5478d60bbdf9a60683eff950253fd4f4f4a6701e1a` |
| `src/prefill/prefill.cpp` | `bcad00fe516993987f6481ae78a4a98aeb58e31a2a75696149e4c11c7dc9214d` |
| `tests/prefill/exl3_dense_callsite_test.cpp` | `9677d206e64f6c6f91c9dceb8b30a94a8b9302d829151251f83b291d2c22c219` |
| `tools/exl3_dense_wiring_prereg.py` | `1253f43b60021cc541209c0684c03492bccbfd1ef7945d8642a99d3a600c09a5` |
| `tools/exl3_dense_wiring_prevalidate.py` | `183a53fbd07171a429a9f2be88fdbc449242e75fdc1bd3a01e5ee97523c4b8ff` |
| `tools/exl3_dense_mlp_fullpath.py` | `433fba9252a280c326563f784c42bb8eca1f218740d674d263deb15532ed6ccb` |
| `tools/test_exl3_dense_mlp_fullpath.py` | `46af8ea004f04dfca9169662c39328ff7952c00d848f8ab3426bfe625413f74b` |
| `include/strata/prefill/exl3_dense_loader_host.hpp` | `204b8c01d6907bb6c0bc1cd5adfcf5b5e748f78074a038bbc1811bc90a171ce6` |
| `src/prefill/exl3_dense_loader_host.cpp` | `aa1ca3550a33390ff51caa42f783c21aa2d1c494053ac51cfd62930d155665e9` |
| `include/strata/kernels/exl3_dense_dequant_f16.hpp` | `9fcfb27401db1df12dd34a1e3f750fefdfa5276be657b27ac900251ee08f5e38` |
| `src/kernels/exl3_dense_dequant_f16.cu` | `99ef3b05625bd924abc9fa77ef87888816853931de2254de64438a850e55464f` |
| `tests/prefill/exl3_dense_mlp_fullpath_test.cpp` | `23c87525fb81a8c55ad7082be144d0153ae383b6a724546961b0fec24d46a95b` |
| `tests/hip/exl3_dense_mlp_fullpath_gate.cu` | `9c04836105870c86374948bde669307b7b9d239547619d48195aafd5822f99f2` |
| `tools/exl3_dense_mlp_fullpath_phase.py` | `406c81f9e5530dc27b7a6cc177211e5a6f17a1f42d5aade4768fa30755c73fc0` |
| `tools/exl3_dense_mlp_fullpath_prereg.py` | `656997b3dbb17af43dae40367a0d35f2d391569823ae6edcadff556ac626bac8` |
| `tools/exl3_dense_lfm3_subset.py` | `df4408aba910643d771cdc584348d2e70c9cb05ca6f9a9cf75e727a5c54d8721` |
| `tools/exl3_dense_lfm3_subset_probe.cpp` | `fa6b5a89108f176051def281a4466126a4dd7352dbb47757adcdd2e01b2284c7` |
| `tools/test_exl3_dense_lfm3_subset.py` | `febf39403babf172407f1cc00e1a72a776a34877d035e2223bd66fa55854c26b` |
| `tools/exl3_dense_lfm3_subset_prevalidate.py` | `6c322551abfc1ca10180f2b2ee9377cebb0176f239ef5e081f01e7ea26ce01a9` |

## 2. Frozen thresholds / invariants (NEVER relaxed; fix lands in code)

- Host dequant parity vs independent reference (`exl3_ref.weight` or independent C++ reference): **max_rel <= 1e-3**.
- Host MLP GEMM/out parity (gate/up/down + swiglu MLP output): **max_rel <= 2e-2**.
- Device-vs-host parity on gfx1151 tiny synthetic MLP gate/up/down: **max_rel <= 5e-3**.
- Dequant-once: **dequant_calls == 1 per selected matrix per layer per chunk** (independent of T);
  `gemm_calls == 1` per projection call; repeat dispatch **bit-identical** (`w16` + `y`).
- **Non-EXL3 bit-identical fallback:** host parity `memcmp` bit-identical vs baseline when host absent or layer/role
  not EXL3-active (incl. partial-family absent roles); zero EXL3 hook calls; existing `native_proj` fallback
  preserved (`native_proj(m.gemm, w, X, Y, TT, nm, e, ldy, ldx)`).
- **No arithmetic/fusion/quantization change:** MLP sequence gate → up → `swiglu_pair` → down unchanged; only weight
  source (EXL3 dense dequant-once FP16 row layout → existing `Gemm::f16`) changes.
- **Fail-closed negctls:** runtime refusals for missing/short/corrupt pack/descriptor/offset, geometry mismatch,
  non-128/half-step, mixed EXL3+raw dense, partial/missing role, duplicate/ambiguous alias/overlap, bias, missing/short
  scheduled blob, short FP16 scratch, padded strides, malformed host hooks; 16 named runtime / 8 planted cases; compiled planted negctls
  (allow bad geometry, allow mixed, skip range/short blob, dequant-per-row, MLP fallback, skip host validation,
  allow half-step) MUST each exit **rc=1**.
- **Switches:** `tools/check_switches.py .` PASS **852 registered == 852 reads, ceiling 852, zero new env switches**
  (host attach is opt-in API; any new switch requires pruning+lower ceiling+policy approval, not allowed here).
- **Docs:** `tools/check_doc_citations.py "$PWD"` PASS.
- Conditional real LFM3 subset: existing W1 `lfm3_q4.exl3pack` only if locally present (NO downloads); deterministic
  subset <=8 layers/<=8 dense projections incl MLP; dequant<=1e-3, GEMM<=2e-2, dequant-once, repeat bitwise; absent ->
  explicit skip receipt with reason, never a fake pass.

## 2b. Frozen loader-host API + gate receipt schema / counter units

- **Loader-host API:** header `include/strata/prefill/exl3_dense_loader_host.hpp`; `struct Exl3DenseLoaderHost`;
  `bool build_exl3_dense_loader_host(const strata::exl3load::Exl3Pack& pack,
  const std::vector<std::pair<int64_t, DenseProjectionGeometry>>& layer_geometry, Exl3DenseLoaderHost& out,
  std::string& err)`; `Exl3DensePrefillHost make_exl3_dense_loader_host_hooks(Exl3DenseLoaderHost* host)`;
  `bool exl3_dense_loader_stage_blob(Exl3DenseLoaderHost* host, int64_t layer, DenseProjectionRole role,
  const uint8_t* blob, uint64_t bytes, std::string& err)`.  Scheduled-blob contract: engine/loader owns the staged
  blob valid through dequant completion on the compute stream; resolve hook prefers scheduled pointer; short
  scheduled blob fails closed; no extra copy; same ring/stager event discipline as expert path.
- **Frozen gate receipt schema (validator enforces):**
  - `host_parity`: `{ok:true, dequant_max_rel<=1e-3, gemm_max_rel<=2e-2, dequant_once:true, repeat_bitwise:true,
    matrices:M>=3, chunks:C>=1, dequant_calls:M*C, gemm_calls:M*C}`.
  - `device`: `{ok:true, max_rel<=5e-3, repeat_bitwise:true, matrices:M>=1, chunks:C>=1,
    dequant_calls:M*C, gemm_calls:M*C}`.
  - `real_lfm3_subset`: skipped `{ok:true, skipped:true, reason:"..."}` OR present
    `{ok:true, skipped:false, max_dequant_rel<=1e-3, max_gemm_rel<=2e-2, repeat_bitwise:true,
    matrices:M in 1..8, chunks:C>=1, dequant_calls:M*C, gemm_calls:M*C}` (multi-matrix subset allowed).
  - `non_exl3_bit_identical:true`; `switches:{pass:true, registered:852, ceiling:852}`;
    `doc_citations:{pass:true}`; `prevalidation:{ok:true, admission_ready:true, compile_mode:"full_compile",
    script_sha256:<64hex == current tools/exl3_dense_mlp_fullpath_prereg.py sha256>,
    driver_sha256:<64hex == script_sha256 == live driver sha>, prereg_sha256:<64hex == current PREREG-node2.md sha256>,
    source_identity:{<all 22 §1 file rows>:<current sha256>}, binaries:{<exactly the 11 expected compiled binary
    names: exl3_dense_mlp_fullpath_test, exl3_dense_mlp_fullpath_gate, exl3_dense_lfm3_subset_probe, neg_<8 planted
    macros> each 64-hex>}}` (stale driver/PREREG/source identity or missing/null/wrong-shape/stale-binary hashes
    rejected fail-closed; validator compares to live tree and enforces exact binary key set);
    `gpu_gate_receipt:{exit_code:0, samples_n>=1, psi_mem_avg10_max<=5.0, mem_available_min_gib>=2.0}` (embedded inner
    `exl3-dense-mlp-fullpath--gate.json` receipt; outer wrapper receipt name recorded in `outer_gpu_gate_receipt`
    must be exactly `exl3-dense-mlp-fullpath--functional-all.json` or `exl3-dense-mlp-fullpath--driver-all.json`;
    arbitrary/missing outer names rejected fail-closed).
  - `fail_closed_negctls:{ok:true, all_rc1:true, runtime:[{name,ok:true}...], planted:[{name,rc:1,ok:true}...]}`;
    required runtime names (16): `missing_pack`, `truncated_pack`, `missing_descriptor`, `short_blob`,
    `corrupt_descriptor`, `geometry_mismatch`, `mixed_layout`, `partial_role`, `ambiguous_alias_or_overlap`,
    `bias_unsupported`, `short_scratch`, `short_scheduled_blob`, `padded_stride`, `missing_hooks`,
    `non128_or_halfstep`, `malformed_host`.  Required planted macros (8, each rc=1):
    `STRATA_NEGCTL_EXL3_DENSE_FULLPATH_ALLOW_BAD_GEOM`, `..._ALLOW_MIXED`, `..._SKIP_RANGE`,
    `..._SKIP_SHORT_BLOB`, `..._DEQUANT_PER_ROW`, `..._MLP_FALLBACK`, `..._SKIP_HOST_VALIDATE`,
    `..._ALLOW_HALFSTEP`.
  - **Counter units frozen:** `dequant_calls == gemm_calls == matrices * chunks` (1 dequant + 1 GEMM per matrix per
    layer per chunk, independent of T).  Real subset accepts multi-matrix `M in 1..8`; a 2-matrix receipt has
    `dequant_calls==2`, `gemm_calls==2`, `repeat_bitwise==true` and must be accepted; 3 matrices/2 chunks on host
    parity => 6/6.

## 3. Prevalidation plan (implementation admission requires full_compile)

- Prep validator (from prep card): `--phase dry-run` prints plan/baseline sha256s; `--phase prevalidate` runs
  py_compile + prep unit tests + switches 852 + doc citations + non-tautological PREREG §1 hash equality over ALL
  22 rows (fail-closed on missing/extra rows) + synthetic gate receipt round-trip/falsy-zero/multi-matrix/
  named-negctl/device-negctl/stale-driver-sha/stale-PREREG-sha/stale-source-identity/arbitrary-outer-receipt
  negctls (writes a `spec_only`/non-admission prep receipt keyed to its own sha).
- Implementation prevalidation (node2 CPU BUILD slot): `tools/exl3_dense_mlp_fullpath_prereg.py --prevalidate`
  runs build (host fullpath test + 8 planted negctls + subset probe + hipcc gfx1151 device gate), host-parity,
  device-tiny, driver+subset unit tests, prep synthetic checks, switches/docs and writes `prevalidation_receipt.json`
  (`compile_mode=full_compile`, `ok=true`, `admission_ready=true`, driver `script_sha256` == live driver sha,
  `prereg_sha256` == live PREREG sha, all 22 `source_identity` rows == live tree, compiled `binaries` sha256);
  `--stage all` loads `--prevalidation-receipt` or `<gate-out>/prevalidation_receipt.json` and fails closed if
  missing/invalid/stale.
- Implementation card (node2 CPU BUILD slot, parallel compile pool honoring `BUILD_JOBS=30` over all 11 compile
  jobs; node2-run `--max-jobs` flag capped at its hard 12, `--allow-loaded`, `min_avail_gib=0.5` lowest valid/no
  high clamp): compile host full-path test + planted negctls + loader host/probe + device tiny gate; run
  unit tests/switches/docs/dry-run/synthetic round-trip; write
  fresh **`compile_mode=full_compile`, `ok=true`, `admission_ready=true`** script-sha-keyed receipt AND include it in
  the gate receipt (`prevalidation.script_sha256`).  `--from-existing`/incomplete compile is non-admission.
- Gate driver (implementation card): outer wrapper uses distinct outermost phase `driver-all` (one node2-run +
  gpu_gate invocation); the driver internally wraps phases `build` → `host-parity` → `device-tiny` →
  `real-lfm3-subset` (conditional no-download) → `gate` with distinct gpu_gate `--phase` names and validates the
  outer `exl3-dense-mlp-fullpath--driver-all.json` receipt as `gpu_gate_receipt` (no filename collision with inner
  `--phase gate`).  Prep driver
  `--phase gate --receipt <json>` validates the aggregate receipt fail-closed (host/device/real-subset thresholds,
  dequant-once, repeat bitwise, device negctls>=4/negctls_ok, non-EXL3 bit-identical, named fail-closed negctls,
  switches 852, doc citations, prevalidation full_compile/admission_ready, gpu_gate exit/samples/PSI/mem).

## 4. One-command scripted pass template (implementation card; GO + window required)

```bash
ssh node2 'timeout --kill-after=5 1800 python3 ~/house/jigs/node2-run.py --mode script --max-jobs 4 --timeout 1500 -- python3 ~/house/jigs/gpu_gate.py --gate exl3-dense-mlp-fullpath --phase driver-all --out ~/scratch/house/node2-gpu-gates -- python3 <NODE2_ROOT>/tools/exl3_dense_mlp_fullpath_prereg.py --window-ack <GO-id> --stage all --work /tmp/exl3_dense_mlp_fullpath_node2 --gate-out ~/scratch/house/node2-gpu-gates'
```

Outer receipt validated as `gpu_gate_receipt` in the aggregate gate receipt:
`~/scratch/house/node2-gpu-gates/exl3-dense-mlp-fullpath--driver-all.json`.

Dry-run from node3 (prep, no compile): `python3 tools/exl3_dense_mlp_fullpath.py --phase dry-run`.

## 5. Resource safety, isolation, teardown

Host/CPU parity + tiny synthetic device gate only; no weights/model downloads, no live/prod changes, no service stops
outside approved window procedure.  Preflight/monitor abort if PSI memory avg10 >5.0 or MemAvailable <2.0 GiB
(SIGTERM then SIGKILL phase process group).  FUTURE node2 phases follow goal-loop BUILD vs MEASURE separation
(build/prebuild outside measurement or declared BUILD; measured parity clean/exclusive; one arm/window where device);
teardown `/tmp/exl3_dense_mlp_fullpath_*` unless `--keep-work`; receipts under `--gate-out`.  No node2 GPU/perf claim is made by this card.


## 6. bc7a5a rework notes (cold review fixes)

- Real-LFM3 subset tooling included from `2ec34d284` (`tools/exl3_dense_lfm3_subset.py`, `_probe.cpp`, `_prevalidate.py`,
  `test_exl3_dense_lfm3_subset.py`); driver `build` compiles `exl3_dense_lfm3_subset_probe`; subset phase skips
  ONLY when the W1 pack is absent (NO downloads) and fails closed if pack is present but tool/probe missing.
- Prevalidation `--prevalidate` runs build/full-width compile, host-parity + device-tiny, driver+subset unit tests
  (zero skips), prep synthetic round-trip/falsy-zero checks, switches 852, doc citations; writes full_compile
  `prevalidation_receipt.json` (`ok=true`, `admission_ready=true`); `--stage all` takes `--prevalidation-receipt`
  (or finds `<gate-out>/prevalidation_receipt.json`) and refuses missing/invalid receipt.
- Device gate records measured dequant/gemm/repeat/negctl counters (no literal-only receipt fields) and validates
  all 4 device negctls; device full path proves loader-host **device staging** (`exl3_dense_loader_stage_device_blob`
  scheduled hook returns staged device pointers, no host ptr passed to device hook).
- Host/device swiglu uses the exact production `swiglu_pair_kernel` expression
  `f16_sat(a / (1 + exp(-a)) * u)` (host CPU reference uses float exp; device uses `__expf`); no arithmetic change
  in prefill (`swiglu_pair` itself untouched). Host + callsite partial-family tests are no longer self-compares:
  the test mirrors the per-role gate predicate and branches to a distinct test-side native sentinel output
  (inactive role -> test-side native branch only, zero EXL3 hook calls) and separately asserts a direct production
  `try_dispatch_dense_callsite` call on an inactive role fails closed (no silent fallback). Compiled production
  prefill `dense_proj` callback coverage remains backlog.
- Device dense dequant API validates layout offsets/blob_bytes vs canonical `[suh|svh|trellis]` bounds before any
  pointer arithmetic and counts `dequant_calls` only on successful launch; loader host hook likewise counts only
  success. Loader host rejects cross-layer matrix blob-span overlap. Device gate exercises 9 negctls including
  short/null scheduled device blob staging, short scheduled dispatch, and layout blob-bounds mismatches (>=4
  frozen minimum unchanged).
- `gpu_gate_receipt` embedded in final gate receipt is the inner `--gate` receipt; outer wrapper
  `--phase functional-all`/`driver-all` receipt is recorded separately as `outer_gpu_gate_receipt` (no collision).
