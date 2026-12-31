# REPORT — UnbiasedHalo `exl3-dense-callsite` [Dense EXL3 wiring call-path integration]

Branch: `feat/exl3-dense-callsite` off `29ad7b3b0` (40a95b)
Worktree: `/home/ctmar/work/wt/unbiased-halo/exl3-dense-callsite`
Scratch: `/home/ctmar/scratch/unbiased-halo/exl3-dense-callsite`
Scope: **node3 prep, light edits only** — NO heavy compile/g++ on node3 (manager single-core crawl pause), NO
node2 GPU/commands, NO downloads/weights, NO live/prod change, NO merge/done, no sudo, no agy, no background
waits.  No `.codegraph/` in this repo → targeted `rg`/reads flagged.  No node2 GPU/perf claim.

## 1. Delivered

| File | Role |
|---|---|
| `include/strata/prefill/exl3_dense_callsite.hpp` | call-site adapter contract `try_dispatch_dense_callsite` (default-off non-EXL3; EXL3 dense role -> validate/resolve -> refuse padded strides -> dequant-once -> existing FP16 GEMM; fail-closed) |
| `src/prefill/exl3_dense_callsite.cpp` | adapter implementation + 4 planted negctls (`FALLBACK_ON_EXL3`, `ALLOW_STRIDES`, `DEQUANT_PER_ROW`, `SKIP_HOST_VALIDATE`) |
| `tests/prefill/exl3_dense_callsite_test.cpp` | host tests: positive q/k/v/o parity vs independent reference (dequant ≤1e-3 / GEMM ≤2e-2), dequant-once/hook counts, non-EXL3 fallback bit-identical + EXL3 hooks untouched, default-off null host, fail-closed strides/missing role/hooks/binding/scratch/null buffers, zero rows, raw-dense bytes unchanged, prefill.cpp source-wiring check |
| `include/strata/prefill/prefill.hpp` + `src/prefill/prefill.cpp` | `Prefill::set_exl3_dense_prefill` + default-off `exl3_dense_host_` preserved across reset/init; per-layer dense host validation/resolution; `dense_proj` wrapper; QSA attention `attn_k/attn_v/attn_q/attn_output.weight` routed through `try_dispatch_dense_callsite` (roles AttnK/AttnV/AttnQ/AttnO) with untouched `native_proj(m.gemm, w, X, Y, TT, nm, e, ldy, ldx)` fallback when `handled=false`; `need_proj`/`req_proj` avoid requiring native WeightRefs on EXL3 dense roles |
| `CMakeLists.txt` | registers `exl3_dense_callsite_test` (runs source check against `prefill.cpp`); adds `exl3_dense_callsite.cpp` to `strata_prefill` |
| `docs/EXL3_DENSE_CALLSITE.md` | contract + tests + gate record |
| `PREREG-node2.md` | updated frozen PREREG: callsite test + 4 negctls added to build/tiny-parity; frozen sha256s; one-command runner unchanged (NOT RUN) |
| `tools/exl3_dense_wiring_prereg.py` / `_phase.py` / `_prevalidate.py` / `tests/test_exl3_dense_wiring_prereg.py` | build compiles callsite test + 4 callsite negctls in parallel (`BUILD_JOBS=30`); tiny-parity runs callsite test + all 10 negctls (rc=1) + tiny device gate; prevalidate compiles/runs callsite test/negctls (full mode) and unit tests updated |

## 2. Evidence on node3 (lightweight only; no new build)

- No g++/cc1plus/probe compile was run on node3 after manager pause.  `python3 -m py_compile` on runner/phase/
  prevalidate + `python3 -m unittest tools/test_exl3_dense_wiring_prereg.py` -> **6 tests OK**.
- `tools/check_switches.py .` -> PASS **852 == 852**, ceiling 852 (no new env switch).
- `tools/check_doc_citations.py "$PWD"` -> PASS.
- Runner `--dry-run --stage tiny|all` emit valid JSON plans (callsite test + 10 negctls in build/tiny-parity;
  conditional W1 subset skip path no-download).
- Prevalidation receipt (script-sha-keyed to runner `a0645bf0...`, mode `from_existing_node3_binaries`,
  callsite compile explicitly deferred to node2 BUILD slot):
  `~/scratch/unbiased-halo/exl3-dense-callsite/prevalidation/a0645bf0516f6b45e9d27bd4592b3e350323dcbb1e0c39d05c15cc340721b1cf.json`
  (also copied to `~/house/receipts/prevalidation/`), `ok=true`, includes rerun of existing 40a95b wiring test
  (103/0), dispatch test (141/0), 6 wiring negctls rc=1, py_compile/unittest, switches/docs, dry-run, synthetic
  receipt round-trip/falsy-zero/truncated/missing-field negctls.
- Authored but **not compiled on node3** (queued for node2 BUILD slot): `exl3_dense_callsite_test` + 4 callsite
  negctl binaries + `prefill.cpp` compile integration.  Full prevalidation
  (`BUILD_JOBS=30 python3 tools/exl3_dense_wiring_prevalidate.py`) + frozen PREREG gate must run on node2.

## 3. Deferred / next

1. Node2 CPU BUILD slot: full compile-mode prevalidation (parallel) + compile/run `exl3_dense_callsite_test` and
   4 negctls; verify `prefill.cpp` compiles in the node2 BUILD-mode toolchain (no node3 compile).
2. Frozen `PREREG-node2.md` §3 one-command gate (build / tiny-parity with callsite test+negctls+device tiny /
   conditional W1 subset / gate).  NOT RUN; no GPU/perf claim.
3. If any callsite compile warning/error appears on node2, fix minimally and re-run prevalidation before gate.

## 4. Handoff

Commit on `feat/exl3-dense-callsite`; no merge/done.  Task reply/ledger note + OOB manager/orchestrator to follow.
