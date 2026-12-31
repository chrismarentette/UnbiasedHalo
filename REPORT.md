# REPORT — UnbiasedHalo `exl3-dense-mlp-callsite` [Dense EXL3 call-path integration: MLP up/gate/down alongside QSA O]

Branch: `feat/exl3-dense-mlp-callsite` off `c337ccb8d` (d27fd4 callsite rework-2)
Worktree: `/home/ctmar/work/wt/unbiased-halo/exl3-dense-mlp-callsite`
Scratch: `/home/ctmar/scratch/unbiased-halo/exl3-dense-mlp-callsite`
Scope: **node3 prep, light edits only** — NO heavy compile/g++ on node3 (manager single-core crawl pause), NO
node2 GPU/commands, NO downloads/weights, NO live/prod change, NO merge/done, no sudo, no agy, no background
waits.  No `.codegraph/` in this repo → targeted `rg`/reads flagged.  No node2 GPU/perf claim.

## 1. Delivered

| File | Role |
|---|---|
| `include/strata/prefill/exl3_dense_callsite.hpp` | call-site adapter contract `try_dispatch_dense_callsite` (default-off non-EXL3; EXL3 dense role -> validate/resolve -> refuse padded strides -> dequant-once -> existing FP16 GEMM; fail-closed) |
| `src/prefill/exl3_dense_callsite.cpp` | adapter implementation + 5 planted negctls (`FALLBACK_ON_EXL3`, `ALLOW_STRIDES`, `DEQUANT_PER_ROW`, `SKIP_HOST_VALIDATE`, `MLP_FALLBACK`) |
| `tests/prefill/exl3_dense_callsite_test.cpp` | host tests: positive q/k/v/o parity vs independent reference (dequant ≤1e-3 / GEMM ≤2e-2), dequant-once/hook counts, non-EXL3 fallback bit-identical + EXL3 hooks untouched, default-off null host, fail-closed strides/missing role/hooks/binding/scratch/null buffers, zero rows, raw-dense bytes unchanged, prefill.cpp source-wiring check |
| `include/strata/prefill/prefill.hpp` + `src/prefill/prefill.cpp` | `Prefill::set_exl3_dense_prefill` + default-off `exl3_dense_host_` preserved across reset/init; per-layer dense host validation/resolution; `dense_proj` wrapper; QSA attention `attn_k/attn_v/attn_q/attn_output.weight` routed through `try_dispatch_dense_callsite` (roles AttnK/AttnV/AttnQ/AttnO) with untouched `native_proj(m.gemm, w, X, Y, TT, nm, e, ldy, ldx)` fallback when `handled=false`; `need_proj`/`req_proj` avoid requiring native WeightRefs on EXL3 dense roles |
| `CMakeLists.txt` | registers `exl3_dense_callsite_test` (runs source check against `prefill.cpp`); adds `exl3_dense_callsite.cpp` to `strata_prefill` |
| `docs/EXL3_DENSE_CALLSITE.md` | contract + tests + gate record |
| `PREREG-node2.md` | updated frozen PREREG: callsite test + 5 callsite negctls added to build/tiny-parity; frozen sha256s; one-command runner unchanged (NOT RUN) |
| `tools/exl3_dense_wiring_prereg.py` / `_phase.py` / `_prevalidate.py` / `tests/test_exl3_dense_wiring_prereg.py` | build compiles callsite test + 5 callsite negctls in parallel (`BUILD_JOBS=30`); tiny-parity runs callsite test + all 11 negctls (rc=1) + tiny device gate; prevalidate compiles/runs callsite test/negctls (full mode) and unit tests updated |

## 1b. Rework after cold review d27fd4 (REWORK)

- **P0 fixed:** `tests/prefill/exl3_dense_callsite_test.cpp` now declares
  `const DenseDequantLayout& lay = binding.layouts[(size_t) rs.role];` in the positive role loop (undeclared `lay`
  compile error removed).  Callsite test + 5 callsite negctls must be compiled/run in the node2 BUILD slot (fresh
  `full_compile` prevalidation receipt; node3 compile remains paused).
- **P2a documented:** nonzero padded strides fail closed on EXL3 dense layers; with `STRATA_PF_PAD=1` +
  `STRATA_PF_GEMM=1` at `T>=64`, `attn_output` passes `ldx=ld_a=ZV+ZV_PAD` and aborts with the explicit
  padded-stride error (no native fallback for EXL3 dense weights) — documented in header/docs/PREREG.
- **P2b documented:** call-site scope is QSA attention `attn_k/v/q/output.weight` (AttnK/AttnV/AttnQ/AttnO)
  only; MLP dense roles are validated by the wiring seam but not dispatched here yet (follow-up card).
- **P2c documented:** prefill uses `m.gemm.scratch()` with `scratch_elems()*2` (64 MiB at GEMM_SCRATCH=32M);
  larger matrices fail closed at runtime (no dynamic fallback); dequant must write in stream order on `m.cs`
  (shared scratch with `Gemm::native`).
- **P2d fixed:** `phase_gate` now reruns BOTH host tests (`exl3_dense_wiring_test` + `exl3_dense_callsite_test`
  with `prefill.cpp`) and all 11 planted negctls, writing detailed `dense_gate_phase.json`; runner gate command
  passes `--root`; PREREG §4 matches.
- **P2e fixed:** prevalidation receipts now carry `compile_mode`, `admission_ready`, `requires_full_compile`;
  `--from-existing` marks deferred compile checks `ok=false`, so its receipt has `ok=false` /
  `admission_ready=false` when new C++ is uncompiled; admission requires fresh `full_compile` receipt with
  `ok=true`, `admission_ready=true`.
- **P3 fixed:** removed stray `dev_ok = dev_ok`; `validate_tiny_phase` now requires nonzero host/callsite check
  counts via summary regex and `device_tiny.failed==0` + `checks>0`; unit tests extended.

## 1c. Task4 changes (exl3-dense-mlp-callsite)

- **MLP classifier extended** in `src/prefill/exl3_dense_wiring.cpp`: canonical qwen4exp names
  `mlp.shared_expert.{gate,up,down}_proj` (+ optional `.weight`) now classify to MlpGate/MlpUp/MlpDown alongside
  `feed_forward.w{1,3,2}` and `mlp.{gate,up,down}_proj`; `mlp.shared_expert_gate` scalar gate remains unclassified.
- **prefill.cpp MLP call path wired:** MoE shared-expert dense projections `ffn_gate_shexp.weight` ->
  MlpGate, `ffn_up_shexp.weight` -> MlpUp, `ffn_down_shexp.weight` -> MlpDown now resolve via `need_proj`/`req_proj`
  and dispatch through the same `dense_proj` wrapper (`try_dispatch_dense_callsite` -> dequant-once -> Gemm::f16)
  alongside QSA attention O; non-EXL3 fallback remains the untouched `native_proj(m.gemm, w, X, Y, TT, nm, e, ldy,
  ldx)` bit-identical path.
- **New planted negctl** `STRATA_NEGCTL_EXL3_DENSE_CALLSITE_MLP_FALLBACK` (silently returns handled=false for MLP
  roles); callsite test fixture now includes complete layer-0 attention + shared-expert MLP matrices and positive
  parity/dequant-once/GEMM checks for all 7 roles, plus missing-MLP-role fail-closed + source-wiring checks for
  MLP gate/up/down dispatch and preserved fallback. Negctl count 6 wiring + 5 callsite = 11; runner/phase/prevalidate
  lists updated.
- Switches 852==852 PASS; doc citations PASS; prereg unit tests 6/6 OK. No node3 compile (callsite test + 5 negctls
  deferred to node2 BUILD slot); no fresh prevalidation receipt yet keyed to new runner sha (node2 BUILD pending).
- Docs/PREREG re-frozen for new branch/worktree/source shas.

## 1d. Rework ea35cb (P1 partial-family fallback + doc drift)

- `prefill.cpp` `dense_proj` now gates EXL3 dispatch on
  `exl3::dense_callsite_role_active(exl3_dense_binding, role)` (binding non-null + `present[role]`): partial-family
  layers (attention-only EXL3 + native MLP, or MLP-only EXL3 + native attention) use the untouched native_proj
  fallback for absent roles; present EXL3 roles still fail closed on hooks/stride/scratch errors.
- Added `dense_callsite_role_active` inline helper and `test_partial_family_fallback` (attention-only / MLP-only
  binding fallback bit-identical + EXL3 hooks untouched; active role still dispatches; source check asserts the
  per-role gate in prefill.cpp).
- Doc/tool drift fixed: all stale 4/10 negctl counts -> 5 callsite / 11 total; `MLP_FALLBACK` added to
  docs/REPORT lists; prereg/phase/prevalidate text updated; PREREG shas re-frozen.

## 2. Evidence on node3 (lightweight only; no new build)

- No g++/cc1plus/probe compile was run on node3 after manager pause.  `python3 -m py_compile` on runner/phase/
  prevalidate + `python3 -m unittest tools/test_exl3_dense_wiring_prereg.py` -> **6 tests OK**.
- `tools/check_switches.py .` -> PASS **852 == 852**, ceiling 852 (no new env switch).
- `tools/check_doc_citations.py "$PWD"` -> PASS.
- Runner `--dry-run --stage tiny|all` emit valid JSON plans (callsite test + 11 negctls in build/tiny-parity;
  conditional W1 subset skip path no-download); 6 unit tests PASS with added summary/failed/checks negctls.
- No `full_compile` prevalidation receipt exists yet after the rework (node3 compile paused; old
  `from_existing` receipts are explicitly non-admission: `admission_ready=false`). Fresh full_compile receipt keyed
  to runner sha `7d80a523...` must be produced in the node2 BUILD slot and attached before merge.
- Authored but **not compiled on node3** (queued for node2 BUILD slot): `exl3_dense_callsite_test` + 5 callsite
  negctl binaries + `prefill.cpp` compile integration.  Full prevalidation
  (`BUILD_JOBS=30 python3 tools/exl3_dense_wiring_prevalidate.py`) + frozen PREREG gate must run on node2.

## 3. Deferred / next

1. Node2 CPU BUILD slot: sync reworked tree to staged path and run full compile-mode prevalidation
   (`BUILD_JOBS=30`, parallel) + compile/run `exl3_dense_callsite_test` (P0 fixed) and 5 negctls; verify
   `prefill.cpp` compiles in the node2 BUILD-mode toolchain; attach fresh `admission_ready=true` receipt.
2. Frozen `PREREG-node2.md` §3 one-command gate (build / tiny-parity with callsite test+negctls+device tiny /
   conditional W1 subset / gate).  NOT RUN; no GPU/perf claim.
3. If any callsite compile warning/error appears on node2, fix minimally and re-run prevalidation before gate.

## 4. Handoff

Commit on `feat/exl3-dense-callsite`; no merge/done.  Task reply/ledger note + OOB manager/orchestrator to follow.
