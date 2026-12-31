# FROZEN PREREG-node2 — UnbiasedHalo `exl3-dense-callsite` [Dense EXL3 wiring call-path integration]

Status: **frozen node3 prep; NOT RUN on node2. Requires an orchestrator-approved node2 exclusive window + GO id.**
Branch `feat/exl3-dense-callsite` off `29ad7b3b0`; worktree
`/home/ctmar/work/wt/unbiased-halo/exl3-dense-callsite`; node3 scratch
`/home/ctmar/scratch/unbiased-halo/exl3-dense-callsite`. No `.codegraph/` in this repo (targeted `rg`/reads
flagged). Node3 heavy compiles are paused by manager (single-core crawl incident); all compiles/prevalidation
run in the node2 CPU BUILD slot / gate window below. This card did NO node2 GPU/commands, NO downloads/weights,
NO live/prod change, NO merge/done.

## 1. Frozen source identity (node3 branch)

| File | sha256 |
|---|---|
| `include/strata/prefill/exl3_dense_callsite.hpp` | `e9b630d5c1d5b8e1c447abaa71f24b29ea6a7f2b01ce73d7add6c916df4e116b` |
| `src/prefill/exl3_dense_callsite.cpp` | `4e7c868b2a9472a05a95ef803f165c251fc5b0525ee39e8d03dbc2cf6c516cb3` |
| `tests/prefill/exl3_dense_callsite_test.cpp` | `689becae96d03a8a7055c20dc180013a7c266759425981ab52a7b5eb6b19c7d0` |
| `include/strata/prefill/prefill.hpp` | `0aa3b8f4ba8587f91b0af7896243769f027c011563631bf1286254ba8244b9a4` |
| `src/prefill/prefill.cpp` | `79cb9467107be2fd77128230b07387995840ff85e325395db212c7f96e57029e` |
| `tools/exl3_dense_wiring_prereg.py` | `a0645bf0516f6b45e9d27bd4592b3e350323dcbb1e0c39d05c15cc340721b1cf` |
| `tools/exl3_dense_wiring_phase.py` | `fcfbb5a4d6d72b89243767fb1fb4f25bc44a08859bc7d03adf24fb2838992428` |
| `tools/exl3_dense_wiring_prevalidate.py` | `b286762519b08c67adfec6b2287bf501a4894ce31624de04bcfb10c49742ad31` |
| `tools/test_exl3_dense_wiring_prereg.py` | `035b41673cee03782176002f896e4fe6ba0b1470a3d643b6d1f8e6d714104325` |
| `include/strata/prefill/exl3_dense_wiring.hpp` | `c8f49fcd09b39747856fe0535a2b081f2c21c3824bf48250975d151174029826` |
| `src/prefill/exl3_dense_wiring.cpp` | `441c385e2d808fa40c4c6886b1dbd53036cdc445ab7ab736163c9fc55b81a5c2` |
| `tests/prefill/exl3_dense_wiring_test.cpp` | `48b5e79b5d044200ada6d08cc189dae9bde8662e20f6b0ec9b15ea7937407944` |

Pre-window sync: copy the committed branch tree to node2 `<NODE2_ROOT>` (e.g.
`/home/ctmar/scratch/unbiased-halo/exl3-dense-callsite-build-src`) and verify these sha256s before running.

## 2. Prevalidation / dry-run receipt

`tools/exl3_dense_wiring_prevalidate.py` (parallel ThreadPoolExecutor, `BUILD_JOBS` default 30) now also
compiles/runs `exl3_dense_callsite_test` (with `src/prefill/prefill.cpp` source-wiring arg) and the 4 callsite
negctls alongside the 40a95b wiring/dispatch tests, 6 wiring negctls, probe, switches/docs gates, dry-run plans
and synthetic receipt round-trip/falsy-zero/truncated negctls.  Full compile-mode prevalidation runs in the
node2 CPU BUILD slot and must pass (`ok=true`, fresh receipt keyed to the runner sha
`a0645bf0...` under `~/house/receipts/prevalidation/`); `--dry-run` plans are exercised on node3 (no compile).

## 3. Exact node2 exclusive-window command (GO required; placeholder `<GO-id>`)

One-command scripted pass (outer `timeout --kill-after=5 1800` outermost):

```bash
ssh node2 'timeout --kill-after=5 1800 python3 /home/ctmar/scratch/unbiased-halo/exl3-dense-callsite-build-src/tools/exl3_dense_wiring_prereg.py --window-ack <GO-id> --stage all --work /tmp/exl3_dense_wiring_node2 --gate-out /home/ctmar/scratch/house/node2-gpu-gates'
```

Dry-run from node3 (no compile): `python3 tools/exl3_dense_wiring_prereg.py --dry-run --stage all`.
Conditional subset paths (no download): checkpoint `/home/ctmar/scratch/unbiased-halo/270c54-exl3-quant/exl3_4.0bpw`,
converted pack `/home/ctmar/scratch/unbiased-halo/5d640a-path-a-prep/node2-gate/lfm3_q4.exl3pack`; if both absent
the subset phase records explicit `skipped=true` (reason names both paths, NO download).

## 4. Phases, wrappers and frozen gates

Every phase wrapped as `python3 ~/house/jigs/node2-run.py --mode <build|bench|script> --max-jobs 4 --timeout <N>
-- python3 ~/house/jigs/gpu_gate.py --gate exl3-dense-wiring --phase <phase> --out
/home/ctmar/scratch/house/node2-gpu-gates -- <phase command>`.

- **build** (`build`, 1200s): parallel g++ compiles of `exl3_dense_wiring_test`, `exl3_dense_callsite_test`,
  10 planted negctl binaries (6 wiring + 4 callsite), `exl3_dense_wiring_probe`, plus
  `hipcc --offload-arch=gfx1151 -O3 -std=c++20 -ffp-contract=off` compile of
  `tests/hip/exl3_dense_tiny_gate.cu` + `src/kernels/exl3_wave32.cu` + dispatch/loader/pack.  Gate: exit 0;
  gpu_gate receipt `exit_code==0`, `samples_n>=1`, `psi_mem_avg10_max<=5.0`, `mem_available_min_gib>=2.0`.
- **tiny-parity** (`bench`, 900s; cheap-first):
  - `exl3_dense_wiring_test`: 0 failed (dequant parity `<=1e-3`, GEMM parity `<=2e-2`, dequant-once);
  - `exl3_dense_callsite_test`: 0 failed (call-site dequant `<=1e-3`/GEMM `<=2e-2`, non-EXL3 fallback
    bit-identical, fail-closed strides/missing role/hooks/scratch, source wiring check);
  - all 10 planted negctls exit **rc=1**;
  - device tiny gate `--stage tiny` exit 0: receipt `ok=true`, `failed=0`, `checks>0`, device-vs-host
    **`max_rel<=5e-3`**, `dequant_calls==matrices`, `gemm_calls==matrices`, device negctls `>=4`;
  - phase receipt `dense_tiny_phase.json` `ok=true` (includes both host tests + all negctl rcs).
- **subset** (`script`, 1500s; conditional real LFM3 W1 `exl3_4.0bpw` parity, NO downloads): absent stage →
  explicit skip receipt (not a pass claim); present → `tools/exl3_lfm3_pack_gate.py` `convert-loader`
  (payload bytes byte-identical to source) + `oracle-subset` (independent oracle `max_rel<=1e-9`,
  `selected_n>=2`) + bounded host wiring probe (real layer, smallest role `<=24M` elems, rows=2:
  dispatch-vs-direct bitwise scratch, `max_rel<=2e-2`, dequant_calls==1, gemm_calls==1).
- **gate** (`script`, 300s): aggregate — callsite + wiring host tests rerun exit 0; every phase gpu_gate receipt
  `exit_code==0`, `samples_n>=1`, `PSI<=5.0`, `MemAvailable_min>=2.0 GiB`; tiny-parity receipt valid; subset
  receipt valid or explicit skip; runner writes `exl3_dense_wiring--prereg-report.json` and calls
  `gpu_gate.py --report` for `exl3_dense_wiring--report.md`.

## 5. Resource safety and teardown

Preflight and monitor abort if `PSI memory avg10 > 5.0` or `MemAvailable < 2.0 GiB` (SIGTERM then SIGKILL on the
phase process group).  Tiny device gate uses only tiny synthetic 128x128/128x256 matrices; subset host probe is
bounded (`--max-elems 24M`, rows=2).  No node2 service stop/start, no model swaps, no downloads/installs.
Teardown: `/tmp/exl3_dense_wiring_node2*` work dir removed unless `--keep-work`; receipts remain under
`--gate-out`.  No node2 GPU/perf claim is made by this prep card.
