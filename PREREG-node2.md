# FROZEN PREREG-node2 DRAFT — UnbiasedHalo `ea35cb-dense-mlp-fullpath` [Dense-EXL3 MLP full-path integration]

Status: **FROZEN PREP/DRAFT — implementation card pending; NOT RUN on node2 (no implementation, no compile, no GPU/
weights/downloads/merge/done).**  Baseline commit `5185101ab` (`ea35cb` rework); branch
`feat/ea35cb-dense-mlp-fullpath` off `5185101ab`; worktree
`/home/ctmar/work/wt/unbiased-halo/ea35cb-dense-mlp-fullpath`; scratch
`/home/ctmar/scratch/unbiased-halo/ea35cb-dense-mlp-fullpath`.  No `.codegraph/` (targeted `rg`/reads).  This card
delivers spec (`docs/EXL3_DENSE_MLP_FULLPATH_SPEC.md`), this PREREG draft, and prep driver/prevalidation
(`tools/exl3_dense_mlp_fullpath.py`, `tools/test_exl3_dense_mlp_fullpath.py`); all code/test/device/real-pack gates
below are **frozen criteria for the follow-up implementation card**, not claims of this prep card.

## 1. Frozen baseline source identity (5185101ab)

| File | sha256 |
|---|---|
| `include/strata/prefill/exl3_dense_wiring.hpp` | `c8f49fcd09b39747856fe0535a2b081f2c21c3824bf48250975d151174029826` |
| `src/prefill/exl3_dense_wiring.cpp` | `65038984677271f5e3a7bd97568d396f279fc3f2234e2c4fd36ceeedfc1ecebd` |
| `include/strata/prefill/exl3_dense_callsite.hpp` | `0e7aea27763c9db845980aeebe71b46183ca2d067b8410af63add0f72721cfea` |
| `src/prefill/exl3_dense_callsite.cpp` | `cc7ea6251f9dd6465d7b2a3273da0c3adc1316bad4acfc0445a129b8b7a2882c` |
| `src/prefill/prefill.cpp` | `401e137a2c72fccf4d0bb29e625f52e0fdae18fb33dcec7d11238dc07a80769a` |
| `tests/prefill/exl3_dense_callsite_test.cpp` | `4b7064b2e30288bff507bfce19fcb0e9b93b77bc7338ea82f0fc06bf82337053` |
| `tools/exl3_dense_wiring_prereg.py` | `1253f43b60021cc541209c0684c03492bccbfd1ef7945d8642a99d3a600c09a5` |
| `tools/exl3_dense_wiring_prevalidate.py` | `183a53fbd07171a429a9f2be88fdbc449242e75fdc1bd3a01e5ee97523c4b8ff` |
| `tools/exl3_dense_mlp_fullpath.py` | `035f2ab39cdb0927ef0704a85ef8d84490e9c20051aa8b715332b5088709d3b9` |
| `tools/test_exl3_dense_mlp_fullpath.py` | `367a2f12443101d82a1f8285fd443ff1d2604997d4496e3bc84bbda5b9ae9661` |

Planned implementation files (pending; hashes frozen at implementation commit and verified before gate):
`include/strata/prefill/exl3_dense_loader_host.hpp`, `src/prefill/exl3_dense_loader_host.cpp`,
`src/kernels/exl3_dense_dequant_f16.cu`, `tests/prefill/exl3_dense_mlp_fullpath_test.cpp`,
`tests/hip/exl3_dense_mlp_fullpath_gate.cu`, `tools/exl3_dense_mlp_fullpath_prereg.py`.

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
  scheduled blob, short FP16 scratch, padded strides, malformed host hooks; >=8 cases; compiled planted negctls
  (allow bad geometry, allow mixed, skip range/short blob, dequant-per-row, MLP fallback, skip host validation,
  allow half-step) MUST each exit **rc=1**.
- **Switches:** `tools/check_switches.py .` PASS **852 registered == 852 reads, ceiling 852, zero new env switches**
  (host attach is opt-in API; any new switch requires pruning+lower ceiling+policy approval, not allowed here).
- **Docs:** `tools/check_doc_citations.py "$PWD"` PASS.
- Conditional real LFM3 subset: existing W1 `lfm3_q4.exl3pack` only if locally present (NO downloads); deterministic
  subset <=8 layers/<=8 dense projections incl MLP; dequant<=1e-3, GEMM<=2e-2, dequant-once, repeat bitwise; absent ->
  explicit skip receipt with reason, never a fake pass.

## 3. Prevalidation plan (implementation admission requires full_compile)

- Prep (this card, lightweight node3): `python3 tools/exl3_dense_mlp_fullpath.py --phase dry-run` (frozen plan +
  baseline sha256s) and `--phase prevalidate` (py_compile + `tools/test_exl3_dense_mlp_fullpath.py` zero skips +
  switches 852==852 + doc citations + spec/PREREG present + baseline hashes + synthetic gate receipt round-trip +
  falsy-zero `max_rel=0.0` + truncated/missing-field/threshold/negctl/PSI/admission/non-EXL3-bit-identical negctls;
  writes script-sha-keyed **prep** receipt under `<scratch>/prevalidation/` and `~/house/receipts/prevalidation/`
  with `compile_mode=lightweight_node3_prep_validation`, `implementation_status=spec_only`,
  `admission_ready=false`).
- Implementation card (node2 CPU BUILD slot, parallel `BUILD_JOBS=30`): compile host full-path test + planted
  negctls + loader host/probe + device tiny gate; run unit tests/switches/docs/dry-run/synthetic round-trip; write
  fresh **`compile_mode=full_compile`, `ok=true`, `admission_ready=true`** script-sha-keyed receipt AND include it in
  the gate receipt (`prevalidation.script_sha256`).  `--from-existing`/incomplete compile is non-admission.
- Gate driver (implementation card): `tools/exl3_dense_mlp_fullpath_prereg.py --window-ack <GO-id> --stage all`
  phases `build` → `host-parity` → `device-tiny` → `real-lfm3-subset` (conditional no-download) → `gate`; every phase
  wrapped by `node2-run.py --mode <build|bench|script> --max-jobs 4 --timeout <N> -- gpu_gate.py --gate
  exl3-dense-mlp-fullpath --phase <phase> --out ~/scratch/house/node2-gpu-gates -- <phase command>`.  Prep driver
  `--phase gate --receipt <json>` validates the aggregate receipt fail-closed (host/device/real-subset thresholds,
  dequant-once, non-EXL3 bit-identical, fail-closed negctls, switches 852, doc citations, prevalidation
  full_compile/admission_ready, gpu_gate exit/samples/PSI/mem).

## 4. One-command scripted pass template (implementation card; GO + window required)

```bash
ssh node2 'timeout --kill-after=5 1800 python3 ~/house/jigs/node2-run.py --mode script --max-jobs 4 --timeout 1500 -- python3 ~/house/jigs/gpu_gate.py --gate exl3-dense-mlp-fullpath --phase gate --out ~/scratch/house/node2-gpu-gates -- python3 <NODE2_ROOT>/tools/exl3_dense_mlp_fullpath_prereg.py --window-ack <GO-id> --stage all --work /tmp/exl3_dense_mlp_fullpath_node2 --gate-out ~/scratch/house/node2-gpu-gates'
```

Dry-run from node3 (prep, no compile): `python3 tools/exl3_dense_mlp_fullpath.py --phase dry-run`.

## 5. Resource safety, isolation, teardown

Host/CPU parity + tiny synthetic device gate only; no weights/model downloads, no live/prod changes, no service stops
outside approved window procedure.  Preflight/monitor abort if PSI memory avg10 >5.0 or MemAvailable <2.0 GiB
(SIGTERM then SIGKILL phase process group).  FUTURE node2 phases follow goal-loop BUILD vs MEASURE separation
(build/prebuild outside measurement or declared BUILD; measured parity clean/exclusive; one arm/window where device);
teardown `/tmp/exl3_dense_mlp_fullpath_*` unless `--keep-work`; receipts under `--gate-out`.  No node2 GPU/perf claim is
made by this prep card.
