# REPORT — UnbiasedHalo `40a95b` [exl3-dense-prefill-wiring] (node3 prep)

Branch: `feat/40a95b-exl3-dense-wiring` off main `960b6e030`
Worktree: `/home/ctmar/work/wt/unbiased-halo/40a95b-exl3-dense-wiring`
Scratch: `/home/ctmar/scratch/unbiased-halo/40a95b-exl3-dense-wiring`
Scope: **node3 prep only** — NO node2 GPU/commands, NO downloads/weights, NO live/prod change, NO merge/done,
no sudo, no agy, no background waits.  No `.codegraph/` in this repo → targeted `rg`/reads flagged.
Node3 g++ compiles were paused by manager during prevalidation (single-core crawl incident); further full
compile validation runs in the node2 CPU BUILD slot (`BUILD_JOBS=30`, parallel ThreadPoolExecutor).  No node2
GPU/performance claim is made here.

## 1. Delivered (bounded production wiring seam + tests + frozen PREREG)

| File | Role |
|---|---|
| `include/strata/prefill/exl3_dense_wiring.hpp` | production dense non-expert EXL3 projection seam: role geometry, layer/role binding, `Exl3DensePrefillHost`, `dispatch_dense_projection` |
| `src/prefill/exl3_dense_wiring.cpp` | strict role/name resolver (LFM3 `feed_forward.w{1,2,3}` / `mlp.{gate,up,down}_proj`, attention q/k/v/o; optional `.weight`), fail-closed mixed/partial/ambiguous/bias/geometry/legacy refusals, resolve -> dequant-once -> existing FP16 GEMM (`Exl3EngineOps::gemm_f16` / `Gemm::f16` contract), scheduled-blob path, default-off non-EXL3 |
| `tests/prefill/exl3_dense_wiring_test.cpp` | host tests (103 checks) + 6 planted negctls + independent reference dequant/GEMM parity + raw-dense bit-identical check |
| `tools/exl3_dense_wiring_probe.cpp` | bounded real-pack host probe (loads canonical pack, resolves one layer, dispatches smallest dense EXL3 role, compares bitwise to direct CPU dequant+GEMM) |
| `tools/exl3_dense_wiring_prereg.py` | one-command node2 PREREG phaserunner (`build`/`tiny-parity`/conditional `subset`/`gate`) wrapping `node2-run.py` + `gpu_gate.py`, PSI/mem abort monitor, receipt validation, teardown, report |
| `tools/exl3_dense_wiring_phase.py` | inner phase script: host test + 6 negctls (rc=1) + tiny synthetic device gate; conditional W1 real-LFM3 subset (convert/oracle + probe, explicit skip when stage absent, NO download); gate rerun |
| `tools/exl3_dense_wiring_prevalidate.py` | node3 prevalidation receipt generator; **parallel compiles** via `ThreadPoolExecutor(max_workers=int(os.environ.get("BUILD_JOBS","30")))` (edited per manager: 9 g++ compiles parallel on node2 BUILD slot, ~30-60s), plus host/dispatch tests, 6 negctls, py_compile/unittest, switches/docs gates, dry-run plans, synthetic receipt round-trip/falsy-zero/truncated negctls; `--from-existing` reuses existing node3 binaries when compile is paused |
| `tools/test_exl3_dense_wiring_prereg.py` | 6 host unit tests for dry-run/refusal/receipt validation including falsy-zero and subset-skip |
| `docs/EXL3_DENSE_WIRING.md` | contract/evidence record |
| `PREREG-node2.md` | frozen node2 PREREG (frozen file sha256s, phases/gates, exact one-command pass, PSI/mem safety, teardown, conditional W1 subset no-download) |
| `CMakeLists.txt` | registers `exl3_dense_wiring_test`; adds dispatch+wiring host sources to `strata_prefill` |

`src/prefill/prefill.cpp` is deliberately untouched (existing non-EXL3 paths bit-identical by construction);
the wiring seam provides the engine call-site contract (`dispatch_dense_projection` + `make_exl3_dense_engine_hooks`
compatible FP16 GEMM callback).  No new environment switch (`check_switches.py` PASS 852==852).

## 2. Host evidence on node3 (before manager compile pause)

- `exl3_dense_wiring_test` (g++ `-std=c++20 -O2 -Wall -Wextra -Werror`): **103 checks, 0 failed**.
  Positive layer-0 roles (q 128x256 K4 mul1, k 128x128 K3 3inst, v 128x128 K4 mul1, o 256x128 K2 mcg,
  gate/up 128x256 K4/K8, down 256x128 K1):
  dequant `max_rel` **3.45e-4 .. 3.76e-4** (gate ≤1e-3; expected ≤1e-3), GEMM `max_rel`
  **1.46e-4 .. 2.50e-4** (gate ≤2e-2; expected ≤1e-3); `dequant_calls==1`, `gemm_calls==1`, hook counts 1/1/1
  per role; repeat dispatch bitwise equal; zero rows does no work; scheduled-blob path bypasses host resolve and
  refuses a one-byte-short scheduled blob; raw-dense layer-1 default-off and raw dense bytes bit-identical;
  mixed/partial/alias/overlap/bias/duplicate/legacy/geometry/half-step/missing-hook refusals fail closed.
- Existing `exl3_dense_dispatch_test`: **141 checks, 0 failed** (unchanged).
- Planted negctls (each compiled separately, all **rc=1**):
  `ALLOW_BAD_GEOM` 2 fails, `ALLOW_MIXED` 3, `ALLOW_AMBIGUOUS` 2, `SKIP_HOST_HOOKS` 2, `SKIP_BIAS` 1,
  `DEQUANT_PER_ROW` 15.
- `tools/check_switches.py .` PASS (852 registered == 852 literal reads, ceiling 852);
  `tools/check_doc_citations.py "$PWD"` PASS (42 anchors / 90 citations).
- `python3 -m unittest tools/test_exl3_dense_wiring_prereg.py`: 6 tests PASS.
- Runner `--dry-run --stage tiny|all`: plans emit valid JSON with expected phases/wrappers; conditional subset
  phase emits explicit skip receipt when W1 stage absent (`skipped=true`, reason names both paths, NO download).
- `tools/exl3_dense_wiring_probe.cpp` compiled to object cleanly before the pause (`probe.o`); full link runs in
  node2 `build` phase.
- Prevalidation receipt (script-sha-keyed; mode `from_existing_node3_binaries`, compile paused by manager):
  `~/scratch/unbiased-halo/40a95b-exl3-dense-wiring/prevalidation/9bfbf81159152e3267a8d29a6159c4a44e86ad02cd190f529832f2af971b5619.json`
  (copied to `~/house/receipts/prevalidation/9bfbf811...json`), `ok=true`, includes rerun of existing binaries
  (host/dispatch/negctls), py_compile/unittest, switches/docs, dry-run, synthetic receipt round-trip and
  falsy-zero (`max_rel=0.0`) checks.

## 3. Deferred to node2 BUILD/window (NOT RUN on node3)

1. Full compile-mode prevalidation on node2 CPU BUILD slot:
   `BUILD_JOBS=30 python3 tools/exl3_dense_wiring_prevalidate.py` (parallel compiles; fresh receipt).
2. Frozen node2 GPU gate via `PREREG-node2.md` §3 one-command script: build, tiny synthetic dense parity
   (device ≤5e-3, dequant-once, negctls rc1), conditional W1 `exl3_4.0bpw` subset parity (only if locally
   present, no downloads), aggregate gate + gpu_gate report.
3. Attach the seam to the production engine loader/call site in a follow-up card if full `prefill.cpp` dense
   projection integration is scheduled (bounded seam + tests delivered here; full engine loader/hook is large).

## 4. Handoff

Commit on `feat/40a95b-exl3-dense-wiring`; no merge/done.  Task note/state set to `review`; manager + orchestrator
notified OOB.  Reap: scratch/build evidence retained under card scratch; no worker panes/worktrees removed by this
card (manager reaps on close).
