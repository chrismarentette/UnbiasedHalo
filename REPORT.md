# REPORT — UnbiasedHalo `ea35cb-dense-mlp-fullpath` [Dense-EXL3 MLP full-path integration — spec/prep only]

Branch: `feat/ea35cb-dense-mlp-fullpath` off `5185101ab` (ea35cb rework)
Worktree: `/home/ctmar/work/wt/unbiased-halo/ea35cb-dense-mlp-fullpath`
Scratch: `/home/ctmar/scratch/unbiased-halo/ea35cb-dense-mlp-fullpath`
Scope: **light node3 prep only** — spec + frozen PREREG draft + prevalidation/plan driver.  NO implementation, NO
node3 heavy compile, NO node2 GPU/weights/downloads, NO live/prod change, NO merge/done.  No `.codegraph/` (targeted
`rg`/reads flagged).

## 1. Deliverables

| File | Role |
|---|---|
| `docs/EXL3_DENSE_MLP_FULLPATH_SPEC.md` | grounded baseline facts + gap beyond ea35cb callsite, scope (loader host from canonical pack + scheduled blobs, device dense dequant-once FP16 hook, prefill MLP gate/up/down full-path wiring preserving swiglu/GEMM arithmetic), out-of-scope, frozen quality-neutral/bit-preserving invariants, planned tests/negctls, prevalidation plan, risks |
| `PREREG-node2.md` | frozen PREREG draft for follow-up implementation card: baseline sha256s, planned files, frozen thresholds (host dequant<=1e-3, GEMM/out<=2e-2, device<=5e-3, dequant-once==1, repeat bitwise, non-EXL3 bit-identical, fail-closed negctls, switches 852==852, doc citations), prevalidation full_compile admission requirement, one-command pass template/wrappers, PSI/mem safety + teardown |
| `tools/exl3_dense_mlp_fullpath.py` | prep driver + one-command gate validator: `--phase dry-run` (plan + baseline hashes/planned files/thresholds/commands/safety), `--phase prevalidate` (lightweight checks + synthetic receipt round-trip/falsy-zero/negctls + script-sha-keyed prep receipt with honest `admission_ready=false`, `implementation_status=spec_only`), `--phase gate --receipt <json>` fail-closed future gate receipt validator |
| `tools/test_exl3_dense_mlp_fullpath.py` | 2 lightweight tests (extended): dry-run plan fields/baseline hashes; validator round-trip/falsy-zero + 22 mutation negctls (thresholds/missing fields/truncated/negctls/PSI/mem/admission/non-EXL3 bit-identical) |

## 1b. Rework 1d3eb8 (validator/schema freeze, non-tautological baseline check, doc fixes)

- **Gate schema + counter units frozen** in spec/PREREG and enforced by validator: `host_parity`/`device`/
  `real_lfm3_subset` require explicit `matrices` M and `chunks` C with `dequant_calls == gemm_calls == M*C`
  (1 dequant + 1 GEMM per matrix per layer per chunk, independent of T), `repeat_bitwise:true`, thresholds
  (host/real dequant<=1e-3, GEMM<=2e-2; device max_rel<=5e-3), host `matrices>=3`; real subset accepts multi-matrix
  M in 1..8 (e.g. 2-matrix 2/2 receipt accepted, wrong counts rejected).
- **Named fail-closed negctls:** receipt now requires `fail_closed_negctls.runtime` entries for all 16 frozen runtime
  names (missing_pack, truncated_pack, missing_descriptor, short_blob, corrupt_descriptor, geometry_mismatch,
  mixed_layout, partial_role, ambiguous_alias_or_overlap, bias_unsupported, short_scratch, short_scheduled_blob,
  padded_stride, missing_hooks, non128_or_halfstep, malformed_host) and `planted` entries for all 8 frozen
  `STRATA_NEGCTL_EXL3_DENSE_FULLPATH_*` macros with rc=1/ok (no self-reported count literal).
- **Non-tautological baseline check:** `--phase prevalidate` parses PREREG §1 frozen sha256 table and compares
  current baseline files against it (mismatch refused); dry-run plan still emits current baseline map.
- **Wrapper collision fixed:** PREREG/spec one-command template uses outer `gpu_gate --phase driver-all`; outer
  receipt `exl3-dense-mlp-fullpath--driver-all.json` is validated as `gpu_gate_receipt`; inner driver phases use
  distinct names (no `--phase gate` filename collision).
- **Loader-host API frozen** in spec/PREREG §2b (build stubs/bindings, make hooks, stage blob, scheduled-blob
  ownership/validity contract). Unit tests extended (multi-matrix/falsy-zero accepted; missing
  dequant_calls/repeat, chunk-count, named-negctl, baseline-drift mutations rejected). New prep receipt
  `84064a037718464f4f39c47d0222762d3d6f2844e47b83ce6d8de185ba28c99b.json` (23 checks PASS,
  `spec_only`, `admission_ready=false`); PREREG §1 hashes re-frozen for driver/test.

## 2. Node3 lightweight evidence (no compile)

- `python3 -m unittest tools/test_exl3_dense_mlp_fullpath.py` -> 2 tests OK.
- `python3 tools/exl3_dense_mlp_fullpath.py --phase dry-run` -> frozen plan JSON (baseline sha256s verified,
  planned files, thresholds, phases, one-command template, safety/teardown).
- `python3 tools/exl3_dense_mlp_fullpath.py --phase prevalidate` -> writes script-sha-keyed prep receipt under
  scratch `prevalidation/84064a037718464f4f39c47d0222762d3d6f2844e47b83ce6d8de185ba28c99b.json` and copies to `~/house/receipts/prevalidation/<driver_sha>.json`
  (`ok=true`, `compile_mode=lightweight_node3_prep_validation`, `implementation_status=spec_only`,
  `admission_ready=false`); checks include py_compile, unit tests zero skips, switches 852==852, doc citations,
  spec/PREREG presence, baseline hashes, synthetic receipt round-trip/falsy-zero and fail-closed negctls.
- `tools/check_switches.py .` PASS 852==852; `tools/check_doc_citations.py "$PWD"` PASS.
- No new env switch; `prefill.cpp` and baseline concurrent code untouched in this prep card (baseline hashes frozen in
  PREREG §1).

## 3. Deferred to follow-up implementation card (NOT RUN)

1. Implement loader host + device dense dequant hook + prefill MLP full-path staged/scheduled blob wiring per spec.
2. Host full-path test + planted negctls + device tiny gate + node2 one-command PREREG driver
   (`tools/exl3_dense_mlp_fullpath_prereg.py`).
3. Node2 CPU BUILD slot full_compile prevalidation receipt (`admission_ready=true`) then frozen gate with conditional
   real LFM3 subset (existing W1 `lfm3_q4.exl3pack`, NO downloads); no GPU/perf claim from this prep card.

## 2. Framework — bc7a5a implementation landing (spec/PREREG prepared in 1d3eb8; implemented here)

Branch: `feat/bc7a5a-mlp-fullpath-impl` off main `382e7ef58` (includes spec/PREREG `d5ded95dc`); worktree
`/home/ctmar/work/wt/unbiased-halo/bc7a5a-mlp-fullpath-impl`; scratch `~/scratch/unbiased-halo/bc7a5a-mlp-fullpath-impl`.
Light node3 edits/RO only; NO node3 heavy compile, NO node2 GPU/weights/downloads, NO merge/done.

| File | Role |
|---|---|
| `include/strata/prefill/exl3_dense_loader_host.hpp`, `src/prefill/exl3_dense_loader_host.cpp` | canonical-pack dense EXL3 loader host: builds validated MLP/attention `DenseLayerBinding`s from `Exl3Pack`, host hooks (`layer_is_exl3_dense`/resolve/dequant/scheduled), staged/scheduled blob ownership (`exl3_dense_loader_stage_blob`/`scheduled_blob`/`resolve_blob`), CPU-reference dequant default with device hook override, full-path validation helpers |
| `include/strata/kernels/exl3_dense_dequant_f16.hpp`, `src/kernels/exl3_dense_dequant_f16.cu` | gfx1151 device dense dequant-once FP16 engine-row hook: Wave32 inner reconstruct + Hadamard-128 left/suh + right/svh finish kernels writing `w16[n][k]` on caller stream, `DeviceDequantCtx` hook matching `dequant_dense_f16` |
| `include/strata/prefill/exl3_dense_wiring.hpp`, `src/prefill/prefill.cpp`, `src/prefill/exl3_dense_callsite.*` | `Exl3DensePrefillHost::scheduled_dense_blob` hook; prefill `dense_proj` queries staged/scheduled blob and passes explicit scheduled pointer/bytes into `try_dispatch_dense_callsite`/`dispatch_dense_projection`, preserving per-role gate/native fallback/swiglu_pair/GEMM order; FULLPATH planted macro aliases in callsite |
| `tests/prefill/exl3_dense_mlp_fullpath_test.cpp` | host full-path test: MLP gate/up->CPU swiglu->down across 2 chunks, dequant<=1e-3/GEMM/out<=2e-2, dequant/gemm calls 6/6 (M=3,C=2), repeat bitwise, scheduled/staged blob path, non-EXL3 bit-identical fallback, 16 named runtime negctls, source wiring check, JSON receipt (`host_parity` schema) |
| `tests/hip/exl3_dense_mlp_fullpath_gate.cu` | device tiny gate: 2 chunks x 3 MLP matrices through loader host -> device dequant-once hook -> FP16 GEMM -> device swiglu -> down, dequant/gemm 6/6, repeat bit-identical, host-vs-device max_rel<=5e-3, 4 device negctls, JSON receipt |
| `tools/exl3_dense_mlp_fullpath_phase.py`, `tools/exl3_dense_mlp_fullpath_prereg.py` | one-command scripted pass (build parallel host test + 8 planted FULLPATH negctls + hipcc device gate; host-parity runs test + 8 negctls rc1 and writes named runtime/planted schema; device-tiny; conditional subset skip no-download; gate assembles final receipt validated by prep frozen validator; `--prevalidate` full_compile receipt writer; node2-run/gpu_gate wrappers, PSI/mem abort, teardown) |
| `CMakeLists.txt` | registers `exl3_dense_mlp_fullpath_test`; adds loader host + HIP device hook to `strata_prefill` |

Frozen gates unchanged: host dequant<=1e-3, GEMM<=2e-2, device<=5e-3, dequant_calls==gemm_calls==M*C, repeat
bitwise, non-EXL3 bit-identical, 16 named runtime + 8 planted FULLPATH negctls, switches 852==852, doc citations.
Node3 lightweight checks: py_compile new tools OK; prep unittest 2/2 OK; switches 852==852 PASS; doc citations PASS;
driver `--dry-run --stage all` valid; prep prevalidate checks PASS (baseline table re-frozen to implementation files).
At bc7a5a landing time no node3 compile was run; node2 BUILD slot full_compile prevalidation + device/host gate were
NOT RUN by that card (no GPU/perf claim). The merge commit later cited "FUNCTIONAL gate PASS run-27", but no receipt
for it was located on node3/node1; it is treated as **unverified** until a fresh prevalidation + gate receipt is
produced from the post-P1/P2-fix tree (see §5).


## 3. Rework after cold review (bc7a5a)

- Real-LFM3 subset tool/probe/tests/prevalidate copied from `2ec34d284`; driver build compiles
  `exl3_dense_lfm3_subset_probe`; subset phase skips only when pack absent, fails closed when pack present and
  tool/probe missing.
- `--prevalidate` now runs build + host-parity + device-tiny + driver/subset unit tests + prep synthetic
  round-trip/falsy-zero checks + switches 852 + doc citations, writes full_compile `prevalidation_receipt.json`
  (`ok/admission_ready=true`); `--stage all` requires/inherits `--prevalidation-receipt` and refuses invalid/missing.
- Device gate writes measured dequant/gemm/repeat/negctl counters, validates 4 device negctls; loader host gains
  `exl3_dense_loader_stage_device_blob` (device pointer scheduled hook, preferred over host staged copy); device
  gate proves scheduled hook returns staged device pointers through callsite dispatch.
- Host partial-family fallback test (first rework) exercised gate predicate + self-baseline only; superseded in §5
  by a non-tautological test-side native-sentinel branch + direct production callsite fail-closed assertion
  (compiled prefill-path coverage remains backlog).
- PREREG/schema wording fixed (no DRAFT/`>=8` stale text; embedded `gpu_gate_receipt` is inner gate receipt,
  outer wrapper recorded in `outer_gpu_gate_receipt`; template passes `--prevalidation-receipt`); hashes re-frozen.
- Lightweight checks (no compile): py_compile OK; prep unittest 2/2 OK; subset unittest 6/6 OK; switches 852==852
  PASS; doc citations PASS; prep prevalidate PASS (baseline table re-frozen).


## 4. Rework 3 (build/bc7a5a)

- `tests/prefill/exl3_dense_mlp_fullpath_test.cpp` mixed_layout negctl: `Exl3DenseDesc` has no `bytes` member; use canonical descriptor fields (`blob_offset=0`, `blob_bytes=64`, rows/cols/shape) only. PREREG §1 test-file row and PREREG sha re-frozen; no threshold/PREREG-number change.


## 5. Post-merge adversarial-review fixes (branch `feat/exl3-review-p1-fixes` off main `1e8d80327`)

Fixes for remaining P1/P2 findings from `/home/ctmar/scratch/unbiased-halo/74e70f-adversarial-review/REPORT.md`
(P0 source-identity drift was already fixed on main `1e8d80327`). Thresholds/counters/PREREG-number unchanged.

- **Prevalidation covers all 22 PREREG §1 rows** (`tools/exl3_dense_mlp_fullpath.py`): `PREREG_IDENTITY_FILES`
  mirrors the frozen §1 table; `validate_baseline_hashes` fails closed on missing/extra/drifted rows; prep
  `--phase prevalidate` checks all 22 + PREREG row count == 22; dry-run emits all 22 + `prereg_sha256` +
  `driver_script_sha256`. Validator also requires `driver_sha256 == script_sha256 == live driver sha` and
  `binaries` to be exactly the 11 expected compiled binary keys each 64-hex (missing/null/wrong-shape/stale/
  extra-key refused; synthetic negctls added).
- **Gate validator identity/linkage fail-closed** (`tools/exl3_dense_mlp_fullpath.py`,
  `tools/exl3_dense_mlp_fullpath_prereg.py`): embedded `prevalidation` must carry `script_sha256` == live driver
  sha256, `prereg_sha256` == live PREREG sha256, and `source_identity` == live 22-row hashes; full_compile
  prevalidation receipt now also records all 22 source rows and compiled binary sha256s; `outer_gpu_gate_receipt`
  must be exactly `exl3-dense-mlp-fullpath--driver-all.json` or `...--functional-all.json` (arbitrary/missing
  rejected). Synthetic negctls added for stale driver sha / PREREG sha / source identity / arbitrary outer receipt.
- **BUILD/full-width consistency** (`tools/exl3_dense_mlp_fullpath_prereg.py`, `docs/bc7a5a-gpu-pipeline-plan.json`,
  `docs/BC7A5A_GATE_PLAN.md`): build phase now runs all 11 compile jobs in a rolling parallel pool honoring
  `BUILD_JOBS` (plan sets 30; no serial `;` chain); `run_wrapped` passes plan/env settings
  (`--max-jobs` clamped to node2-run hard cap 12, `--allow-loaded`, `--min-avail-gib 0.5` lowest valid/no high
  clamp for BUILD; functional phases keep max-jobs 4 / refusal of loaded / 16 GiB floor). Plan default `script_root`
  no longer points at the external `bc7a5a-mlp-fullpath-impl` worktree or the non-checkout `work/wt/unbiased-halo` container dir; default is the real merged checkout `/home/ctmar/work/UnbiasedHalo` (receipts_dirs default updated too, docs/runbook paths match).
- **Tests hardened**:
  - `tests/prefill/exl3_dense_mlp_fullpath_test.cpp` + `tests/prefill/exl3_dense_callsite_test.cpp`: partial-family
    tests are no longer self-compares — the test mirrors the per-role gate predicate (`dense_callsite_role_active`)
    and branches to a distinct test-side native sentinel output (zero EXL3 hook calls), and separately asserts a
    direct production `try_dispatch_dense_callsite` invocation on an inactive role fails closed (no silent
    fallback). This does not exercise the compiled production prefill `dense_proj` callback (documented backlog).
  - `tests/hip/exl3_dense_mlp_fullpath_gate.cu`: device negctls expanded 4 -> 9 (short/null scheduled device blob
    staging refused, short scheduled device blob dispatch refused, layout `blob_bytes` mismatch, layout offset past
    `blob_bytes`, failed dequant leaves `dequant_calls` untouched).
  - `tests/prefill/exl3_dense_mlp_fullpath_test.cpp`: cross-layer blob overlap refused fail-closed; loader host
    (`src/prefill/exl3_dense_loader_host.cpp`) now rejects overlapping matrix blob spans across layers.
- **Device dequant API blob bounds** (`src/kernels/exl3_dense_dequant_f16.cu`, header): validates `lay.blob_bytes`/
  `matrix.bytes` against canonical size and `[suh|svh|trellis]` offsets/sizes inside `blob_bytes` before any pointer
  arithmetic; device hook and loader host hook increment `dequant_calls` only on success.
- **Docs refreshed**: PREREG §1 rows re-frozen to post-fix tree (PREREG sha
  `7f67d3b7bec13da35a9f5542f72d2fd2123cd25db3b67ece03d1060a6131add2`); gate plan shas updated; stale worktree
  default removed. Prior merge-commit run-27 FUNCTIONAL PASS remains **unverified** on node3 (no receipt located);
  a fresh node2 prevalidation + gate receipt from this tree is required for gate admission.
- **Light node3 evidence (no compile/GPU)**: `python3 -m unittest tools/test_exl3_dense_mlp_fullpath.py
  tools/test_exl3_dense_lfm3_subset.py tools/test_exl3_dense_wiring_prereg.py` -> 14 tests OK; prep `--phase
  prevalidate` -> all checks PASS (40/40 incl. new binary/driver-sha binding negctls, `admission_ready=false`, prep-only); `check_switches.py` 852==852 PASS;
  `check_doc_citations.py` PASS; driver/prep `--dry-run` OK (parallel build command, 11 compile jobs, `BUILD_JOBS=30`, node2-run `--max-jobs 12`/allow-loaded/min-avail 0.5) and the build/functional plan argvs pass `node2-run.py` `validate_command_jobs` (no `bash -c` shell wrapper); synthetic gate-receipt assembly + validator round-trip PASS with live hashes and outer `--functional-all` allowlist.
- **Remaining backlog (not fixed here)**: P2-2 per-card PREREG chain retention; P2-4 loader-host hook `layers`
  pointer lifetime on moved/copied host; P1-4 carry `expert_layouts_present`/`expert_set` through aggregate subset
  phase; fresh node2 BUILD prevalidation + FUNCTIONAL/MEASURE gate execution.
