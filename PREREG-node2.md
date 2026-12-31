# FROZEN PREREG-node2 — UnbiasedHalo `40a95b` [exl3-dense-prefill-wiring]

Status: **frozen node3 prep; NOT RUN on node2. Requires an orchestrator-approved node2 exclusive window + GO id.**
Branch `feat/40a95b-exl3-dense-wiring` off main `960b6e030`; worktree
`/home/ctmar/work/wt/unbiased-halo/40a95b-exl3-dense-wiring`; node3 scratch
`/home/ctmar/scratch/unbiased-halo/40a95b-exl3-dense-wiring`. No `.codegraph/` in this repo (targeted `rg`/reads
flagged). This card did NO node2 GPU/commands, NO downloads/weights, NO live/prod change, NO merge/done.
Node3 g++ compiles were paused by manager during prevalidation (single-core crawl incident); full compile-mode
prevalidation and the device build run in the node2 CPU BUILD slot / gate window below.

## 1. Frozen source identity (node3 branch)

| File | sha256 |
|---|---|
| `include/strata/prefill/exl3_dense_wiring.hpp` | `c8f49fcd09b39747856fe0535a2b081f2c21c3824bf48250975d151174029826` |
| `src/prefill/exl3_dense_wiring.cpp` | `441c385e2d808fa40c4c6886b1dbd53036cdc445ab7ab736163c9fc55b81a5c2` |
| `tests/prefill/exl3_dense_wiring_test.cpp` | `48b5e79b5d044200ada6d08cc189dae9bde8662e20f6b0ec9b15ea7937407944` |
| `tools/exl3_dense_wiring_prereg.py` | `9bfbf81159152e3267a8d29a6159c4a44e86ad02cd190f529832f2af971b5619` |
| `tools/exl3_dense_wiring_phase.py` | `8107f379eedaf0be1232e77a1aaeb8718909ae8385fb49eb1e8cfc633ea42722` |
| `tools/exl3_dense_wiring_prevalidate.py` | `050e32535c955e2d05f90989de538f1de4584b2f63dab4e3f10c699a34ca2922` |
| `tools/exl3_dense_wiring_probe.cpp` | `5da578f11e6eef58f8f64f87db434efe40a0d25543abd592676a3260e0ebf33c` |
| `tests/hip/exl3_dense_tiny_gate.cu` | `e241e53a5bf6690f82e2d20ae4da5d3112957965682932533e8cd821caf920d7` |
| `src/prefill/exl3_dense_dispatch.cpp` | `1be563e5d11e746e15f347d63ea236910431ef1d58fde4164ca0215e699d867b` |
| `include/strata/prefill/exl3_dense_dispatch.hpp` | `f7b00168bcdb96eee0e91b7697530b2d8c9760866aad1b6b5ea5e11f2d4da70a` |

Pre-window sync (orchestrator/manager handles; not performed by this prep card): copy the committed branch tree
to node2 at `<NODE2_ROOT>` (manager staging path `/home/ctmar/scratch/unbiased-halo/40a95b-build-src`), and
verify the file sha256s above before running.

## 2. Prevalidation / dry-run receipt (node3, no GPU)

- Runner script-sha-keyed prevalidation receipt:
  `~/scratch/unbiased-halo/40a95b-exl3-dense-wiring/prevalidation/9bfbf81159152e3267a8d29a6159c4a44e86ad02cd190f529832f2af971b5619.json`
  (copied to `~/house/receipts/prevalidation/`).  Mode `from_existing_node3_binaries` (manager compile pause):
  existing host wiring test **103 checks, 0 failed**, existing dispatch test **141 checks, 0 failed**, all 6
  planted negctls **rc=1**, `tools/test_exl3_dense_wiring_prereg.py` 6 tests PASS, `check_switches.py` PASS
  (852==852), `check_doc_citations.py` PASS, `--dry-run --stage tiny|all` plans emit valid JSON, synthetic
  full-receipt round-trip / falsy-zero (`max_rel=0.0`) / truncated / missing-field negctls PASS.
- Full compile-mode prevalidation (`tools/exl3_dense_wiring_prevalidate.py`, parallel `BUILD_JOBS=30`) runs in
  the node2 CPU BUILD slot outside any measurement window; it must pass (`ok=true`, writes a fresh receipt)
  before window admission.  `tests/hip/exl3_dense_tiny_gate.cu` and `tools/exl3_dense_wiring_probe.cpp` compile
  in the `build` phase below.

## 3. Exact node2 exclusive-window command (GO required; placeholder `<GO-id>`)

One-command scripted pass (outer `timeout --kill-after=5 1800` outermost).  The runner refuses non-node2 hosts,
missing `--window-ack <GO-id>`, missing `~/house/jigs/node2-run.py`/`gpu_gate.py`, or missing `hipcc`/`g++`.
It runs every phase wrapped as
`python3 ~/house/jigs/node2-run.py --mode <build|bench|script> --max-jobs 4 --timeout <N> -- python3 ~/house/jigs/gpu_gate.py --gate exl3-dense-wiring --phase <phase> --out ~/scratch/house/node2-gpu-gates -- <phase command>`.

```bash
ssh node2 'timeout --kill-after=5 1800 python3 /home/ctmar/scratch/unbiased-halo/40a95b-build-src/tools/exl3_dense_wiring_prereg.py --window-ack <GO-id> --stage all --work /tmp/exl3_dense_wiring_node2 --gate-out /home/ctmar/scratch/house/node2-gpu-gates'
```

Dry-run from node3 (no compile, no node2 job):
`python3 tools/exl3_dense_wiring_prereg.py --dry-run --stage all`.

Conditional subset stage paths (no downloads): checkpoint default
`/home/ctmar/scratch/unbiased-halo/270c54-exl3-quant/exl3_4.0bpw`; converted pack default
`/home/ctmar/scratch/unbiased-halo/5d640a-path-a-prep/node2-gate/lfm3_q4.exl3pack`.  If neither exists on node2,
the subset phase writes an explicit `skipped=true` receipt naming both paths and does **not** fail or download.

## 4. Phases, wrappers and frozen gates

- **build** (`--mode build`, timeout 1200s): parallel g++ compiles of `exl3_dense_wiring_test` + 6 planted negctl
  binaries + `exl3_dense_wiring_probe`, and `hipcc --offload-arch=gfx1151 -O3 -std=c++20 -ffp-contract=off`
  compile of `tests/hip/exl3_dense_tiny_gate.cu` + `src/kernels/exl3_wave32.cu` + dispatch/loader/pack sources.
  Gate: exit 0; gpu_gate receipt `exit_code==0`, `samples_n>=1`, `psi_mem_avg10_max<=5.0`,
  `mem_available_min_gib>=2.0`.
- **tiny-parity** (`--mode bench`, timeout 900s; cheap-first): host wiring test exit 0 with `0 failed` (dequant
  parity `<=1e-3`, GEMM parity `<=2e-2`, dequant-once); all 6 planted negctls exit **rc=1**; device tiny gate
  `--stage tiny` exit 0 with receipt `ok=true`, `failed=0`, `checks>0`, device-vs-host **`max_rel<=5e-3`**,
  `dequant_calls==matrices` and `gemm_calls==matrices` (dequant once per matrix), device negctls `>=4`; phase
  receipt `~/scratch/house/node2-gpu-gates/dense_tiny_phase.json` `ok=true`.
- **subset** (`--mode script`, timeout 1500s; conditional, no downloads): if W1 stage absent → explicit skip
  receipt `dense_subset.json` (`skipped=true`, `ok=true`, reason).  If present: existing
  `tools/exl3_lfm3_pack_gate.py` `convert-loader` (payload bytes byte-identical to source, loader check) +
  `oracle-subset` (independent numpy oracle `max_rel<=1e-9`, `selected_n>=2`) then bounded host wiring probe on
  a real LFM3 layer (smallest role `<=24M` elems, rows=2): dispatch-vs-direct dequant+GEMM **bitwise scratch** and
  `max_rel<=2e-2` (expect bitwise / `<=1e-3`), `dequant_calls==1`, `gemm_calls==1`; receipt
  `dense_subset.json` `ok=true`.
- **gate** (`--mode script`, timeout 300s): aggregate — host wiring test rerun exit 0; every phase gpu_gate
  receipt `exit_code==0`, `samples_n>=1`, `PSI<=5.0`, `MemAvailable_min>=2.0 GiB`; tiny-parity receipt valid;
  subset receipt valid (or explicit skip); runner writes `exl3_dense_wiring--prereg-report.json` and calls
  `gpu_gate.py --report` to emit `exl3_dense_wiring--report.md`.

## 5. Resource safety and teardown

- Preflight aborts if `PSI memory avg10 > 5.0` or `MemAvailable < 2.0 GiB`; a monitor thread aborts (SIGTERM then
  SIGKILL on the phase process group) on the same thresholds during every phase.  Tiny device gate uses only
  tiny synthetic 128x128/128x256 matrices (no model/weights); subset host probe is bounded to one small real
  matrix (`--max-elems 24M`, rows=2).  No node2 service stop/start, no live/default model swap, no downloads.
- Teardown: `/tmp/exl3_dense_wiring_node2*` work dir removed at exit unless `--keep-work`; the tiny gate's own
  fixture file is removed by the binary; receipts stay under `--gate-out`.
- No node2 GPU/perf claim is made by this prep card; outputs of the window are parity receipts only.
