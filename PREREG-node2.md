# FROZEN PREREG-node2 UnbiasedHalo `ea35cb-dense-mlp-fullpath` [Dense-EXL3 MLP full-path integration]

Status: **FROZEN PREREG for implementation card `bc7a5a` (exl3-dense-mlp-fullpath-impl); implementation landed on node3
(light edits only, NO node3 compile); NOT RUN on node2 (BUILD/GPU/prevalidation later).**  Branch
`feat/bc7a5a-mlp-fullpath-impl` off main `382e7ef58` (includes spec/PREREG `d5ded95dc`); worktree
`/home/ctmar/work/wt/unbiased-halo/bc7a5a-mlp-fullpath-impl`; scratch
`/home/ctmar/scratch/unbiased-halo/bc7a5a-mlp-fullpath-impl`.  No `.codegraph/` (targeted `rg`/reads).  This card
delivers spec (`docs/EXL3_DENSE_MLP_FULLPATH_SPEC.md`), this PREREG draft, and prep driver/prevalidation
(`tools/exl3_dense_mlp_fullpath.py`, `tools/test_exl3_dense_mlp_fullpath.py`); all code/test/device/real-pack gates
below are **frozen criteria for the follow-up implementation card**, not claims of this prep card.

## 1. Frozen baseline source identity (5185101ab)

| File | sha256 |
|---|---|
| `include/strata/prefill/exl3_dense_wiring.hpp` | `0d9181678619bf4fdc986643c61038f2cf4ff0f1c4db20312eebcd9c4f203316` |
| `src/prefill/exl3_dense_wiring.cpp` | `65038984677271f5e3a7bd97568d396f279fc3f2234e2c4fd36ceeedfc1ecebd` |
| `include/strata/prefill/exl3_dense_callsite.hpp` | `0909a1914c4371a9eadd815042e1559960229ba7f04969d7782d53bd673355a5` |
| `src/prefill/exl3_dense_callsite.cpp` | `1bccc91056014a251c2886e41463a683dc1e111a7262ac25642998a74bcb7b4b` |
| `src/prefill/prefill.cpp` | `bcad00fe516993987f6481ae78a4a98aeb58e31a2a75696149e4c11c7dc9214d` |
| `tests/prefill/exl3_dense_callsite_test.cpp` | `4b7064b2e30288bff507bfce19fcb0e9b93b77bc7338ea82f0fc06bf82337053` |
| `tools/exl3_dense_wiring_prereg.py` | `1253f43b60021cc541209c0684c03492bccbfd1ef7945d8642a99d3a600c09a5` |
| `tools/exl3_dense_wiring_prevalidate.py` | `183a53fbd07171a429a9f2be88fdbc449242e75fdc1bd3a01e5ee97523c4b8ff` |
| `tools/exl3_dense_mlp_fullpath.py` | `84064a037718464f4f39c47d0222762d3d6f2844e47b83ce6d8de185ba28c99b` |
| `tools/test_exl3_dense_mlp_fullpath.py` | `7f3eba73901f81730d39495416d68259def87e9f4394713e622e56bfcbc7e81f` |
| `include/strata/prefill/exl3_dense_loader_host.hpp` | `1724de26f1847691f5e428e81167dba17bfa805ab208b8e2c3053e236d4e5f97` |
| `src/prefill/exl3_dense_loader_host.cpp` | `de87a994797c0474ad4a06fca7212e495a281bbe99f2118c8b2640680acd7c5a` |
| `include/strata/kernels/exl3_dense_dequant_f16.hpp` | `62126f8f47129206518dbd4e810cdd383f51ea2046277d18c19e9cbcaf93dac7` |
| `src/kernels/exl3_dense_dequant_f16.cu` | `49021390bc565bfe0b961f6c297f00ef61a8a9f222c8a1337751063730be3878` |
| `tests/prefill/exl3_dense_mlp_fullpath_test.cpp` | `328fb2c03ea18fd38211c2a0ec6b054c6df15f84814d9b769130f3ccbcb7dbea` |
| `tests/hip/exl3_dense_mlp_fullpath_gate.cu` | `ba08337b24c7cc5525ad256f98ff63f85df69e116016efed8bb677956fa51c93` |
| `tools/exl3_dense_mlp_fullpath_phase.py` | `55d20d99dd4cad2e697623f11149089037824121a00aaf983f98c75da7a21986` |
| `tools/exl3_dense_mlp_fullpath_prereg.py` | `99f7e4c83b0bd2d83ded01ec2a56778961bf25b8b7a6ad76373e1f5cd7649ccc` |
| `include/strata/prefill/exl3_dense_wiring.hpp` | `0d9181678619bf4fdc986643c61038f2cf4ff0f1c4db20312eebcd9c4f203316` |
| `src/prefill/exl3_dense_wiring.cpp` | `65038984677271f5e3a7bd97568d396f279fc3f2234e2c4fd36ceeedfc1ecebd` |
| `include/strata/prefill/exl3_dense_callsite.hpp` | `0909a1914c4371a9eadd815042e1559960229ba7f04969d7782d53bd673355a5` |
| `src/prefill/exl3_dense_callsite.cpp` | `1bccc91056014a251c2886e41463a683dc1e111a7262ac25642998a74bcb7b4b` |
| `src/prefill/prefill.cpp` | `bcad00fe516993987f6481ae78a4a98aeb58e31a2a75696149e4c11c7dc9214d` |
| `tests/prefill/exl3_dense_callsite_test.cpp` | `4b7064b2e30288bff507bfce19fcb0e9b93b77bc7338ea82f0fc06bf82337053` |
| `tools/exl3_dense_wiring_prereg.py` | `1253f43b60021cc541209c0684c03492bccbfd1ef7945d8642a99d3a600c09a5` |
| `tools/exl3_dense_wiring_prevalidate.py` | `183a53fbd07171a429a9f2be88fdbc449242e75fdc1bd3a01e5ee97523c4b8ff` |
| `tools/exl3_dense_mlp_fullpath.py` | `84064a037718464f4f39c47d0222762d3d6f2844e47b83ce6d8de185ba28c99b` |
| `tools/test_exl3_dense_mlp_fullpath.py` | `7f3eba73901f81730d39495416d68259def87e9f4394713e622e56bfcbc7e81f` |
| `include/strata/prefill/exl3_dense_loader_host.hpp` | `204b8c01d6907bb6c0bc1cd5adfcf5b5e748f78074a038bbc1811bc90a171ce6` |
| `src/prefill/exl3_dense_loader_host.cpp` | `3f3e24327f4d31181bf26752fe7cbe845499624486a5d7af0d3b05ee5005f61c` |
| `include/strata/kernels/exl3_dense_dequant_f16.hpp` | `62126f8f47129206518dbd4e810cdd383f51ea2046277d18c19e9cbcaf93dac7` |
| `src/kernels/exl3_dense_dequant_f16.cu` | `49021390bc565bfe0b961f6c297f00ef61a8a9f222c8a1337751063730be3878` |
| `tests/prefill/exl3_dense_mlp_fullpath_test.cpp` | `a80144f60c108ab2ae6892eed2ac8454becd995372b53f77b4cc129eb0c5da4c` |
| `tests/hip/exl3_dense_mlp_fullpath_gate.cu` | `81cb768adea5d4b49d35a6848764e81dec2f14e4aee811e00e3d13331e4de628` |
| `tools/exl3_dense_mlp_fullpath_phase.py` | `fdc4e7ff83edd07805d85bb9a7fac5a5a40badfb629b4b52577f8327814533e9` |
| `tools/exl3_dense_mlp_fullpath_prereg.py` | `6de5f3ea3372987e91725ef576ef27b8f7ed6db2b3b6c3edf111b95747d3928b` |
| `tools/exl3_dense_lfm3_subset.py` | `55aa9fe5f238e240503fd919b57fcbd46e57c11a78cbd3cf5b8907cf5a5b7e97` |
| `tools/exl3_dense_lfm3_subset_probe.cpp` | `87fd915b01f9b2281934e4036535e114f6a47f8975a45a7a9d6ed4834e2d5b77` |
| `tools/test_exl3_dense_lfm3_subset.py` | `70bd7a95a145add88b2096377904ceb3545a36e2458409f5837a2223bab9d159` |
| `tools/exl3_dense_lfm3_subset_prevalidate.py` | `6c322551abfc1ca10180f2b2ee9377cebb0176f239ef5e081f01e7ea26ce01a9` |

Implementation files delivered (see table above): `include/strata/prefill/exl3_dense_loader_host.hpp`,
`src/prefill/exl3_dense_loader_host.cpp`, `include/strata/kernels/exl3_dense_dequant_f16.hpp`,
`src/kernels/exl3_dense_dequant_f16.cu`, `tests/prefill/exl3_dense_mlp_fullpath_test.cpp`,
`tests/hip/exl3_dense_mlp_fullpath_gate.cu`, `tools/exl3_dense_mlp_fullpath_phase.py`,
`tools/exl3_dense_mlp_fullpath_prereg.py`; `src/prefill/prefill.cpp` passes loader-host `scheduled_dense_blob` into
`try_dispatch_dense_callsite`; `src/prefill/exl3_dense_callsite.cpp` accepts FULLPATH planted macro aliases; device
hook `src/kernels/exl3_dense_dequant_f16.cu` implements Wave32 + Hadamard finish into FP16 engine row layout.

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
    script_sha256:<64hex>}`; `gpu_gate_receipt:{exit_code:0, samples_n>=1, psi_mem_avg10_max<=5.0,
    mem_available_min_gib>=2.0}` (embedded inner `exl3-dense-mlp-fullpath--gate.json` receipt; outer wrapper
    `--phase functional-all`/`driver-all` receipt recorded in `outer_gpu_gate_receipt` name and validated by runner);
    `outer_gpu_gate_receipt:"exl3-dense-mlp-fullpath--functional-all.json"`.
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

- Prep (this card, lightweight node3): `python3 tools/exl3_dense_mlp_fullpath.py --phase dry-run` (frozen plan +
  baseline sha256s) and `--phase prevalidate` (py_compile + `tools/test_exl3_dense_mlp_fullpath.py` zero skips +
  switches 852==852 + doc citations + spec/PREREG present + **baseline file sha256 equality against this
  PREREG §1 frozen table (non-tautological; drift refused)** + synthetic gate receipt round-trip + falsy-zero
  `max_rel=0.0` + multi-matrix subset acceptance + truncated/missing-field/threshold/named-negctl/PSI/admission/
  non-EXL3-bit-identical/counter-unit/baseline-mismatch negctls;
  writes script-sha-keyed **prep** receipt under `<scratch>/prevalidation/` and `~/house/receipts/prevalidation/`
  with `compile_mode=lightweight_node3_prep_validation`, `implementation_status=spec_only`,
  `admission_ready=false`).
- Implementation card (node2 CPU BUILD slot, parallel `BUILD_JOBS=30`): compile host full-path test + planted
  negctls + loader host/probe + device tiny gate; run unit tests/switches/docs/dry-run/synthetic round-trip; write
  fresh **`compile_mode=full_compile`, `ok=true`, `admission_ready=true`** script-sha-keyed receipt AND include it in
  the gate receipt (`prevalidation.script_sha256`).  `--from-existing`/incomplete compile is non-admission.
- Gate driver (implementation card): outer wrapper uses distinct outermost phase `driver-all` (one node2-run +
  gpu_gate invocation); the driver internally wraps phases `build` → `host-parity` → `device-tiny` →
  `real-lfm3-subset` (conditional no-download) → `gate` with distinct gpu_gate `--phase` names and validates the
  outer `exl3-dense-mlp-fullpath--driver-all.json` receipt as `gpu_gate_receipt` (no filename collision with inner
  `--phase gate`).  Prep driver
  `--phase gate --receipt <json>` validates the aggregate receipt fail-closed (host/device/real-subset thresholds,
  dequant-once, non-EXL3 bit-identical, fail-closed negctls, switches 852, doc citations, prevalidation
  full_compile/admission_ready, gpu_gate exit/samples/PSI/mem).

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
teardown `/tmp/exl3_dense_mlp_fullpath_*` unless `--keep-work`; receipts under `--gate-out`.  No node2 GPU/perf claim is
made by this prep card.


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
  in prefill (`swiglu_pair` itself untouched). Host partial-family fallback test now executes the inactive-role
  fallback path with bit-identical check + zero EXL3 hook calls.
- `gpu_gate_receipt` embedded in final gate receipt is the inner `--gate` receipt; outer wrapper
  `--phase functional-all`/`driver-all` receipt is recorded separately as `outer_gpu_gate_receipt` (no collision).
