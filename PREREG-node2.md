# FROZEN PREREG-node2 — UnbiasedHalo `exl3-dense-mlp-callsite` [Dense EXL3 call-path integration: MLP up/gate/down alongside QSA O]

Status: **frozen node3 prep; NOT RUN on node2. Requires an orchestrator-approved node2 exclusive window + GO id.**
Branch `feat/exl3-dense-mlp-callsite` off `c337ccb8d`; worktree
`/home/ctmar/work/wt/unbiased-halo/exl3-dense-mlp-callsite`; node3 scratch
`/home/ctmar/scratch/unbiased-halo/exl3-dense-mlp-callsite`. No `.codegraph/` in this repo (targeted `rg`/reads
flagged). Node3 heavy compiles are paused by manager (single-core crawl incident); all compiles/prevalidation
run in the node2 CPU BUILD slot / gate window below. This card did NO node2 GPU/commands, NO downloads/weights,
NO live/prod change, NO merge/done.

## 1. Frozen source identity (node3 branch)

| File | sha256 |
|---|---|
| `include/strata/prefill/exl3_dense_callsite.hpp` | `0e7aea27763c9db845980aeebe71b46183ca2d067b8410af63add0f72721cfea` |
| `src/prefill/exl3_dense_callsite.cpp` | `23951cf23ce1c59e98ac20e4e543bf81c0061fbaac62a27960433d119051522f` |
| `tests/prefill/exl3_dense_callsite_test.cpp` | `4b7064b2e30288bff507bfce19fcb0e9b93b77bc7338ea82f0fc06bf82337053` |
| `include/strata/prefill/prefill.hpp` | `0aa3b8f4ba8587f91b0af7896243769f027c011563631bf1286254ba8244b9a4` |
| `src/prefill/prefill.cpp` | `401e137a2c72fccf4d0bb29e625f52e0fdae18fb33dcec7d11238dc07a80769a` |
| `tools/exl3_dense_wiring_prereg.py` | `1253f43b60021cc541209c0684c03492bccbfd1ef7945d8642a99d3a600c09a5` |
| `tools/exl3_dense_wiring_phase.py` | `39193ad911eb40cf632d3d079219a58b3c68e27f5dfde939fbf2ddbcd8a1b04f` |
| `tools/exl3_dense_wiring_prevalidate.py` | `183a53fbd07171a429a9f2be88fdbc449242e75fdc1bd3a01e5ee97523c4b8ff` |
| `tools/test_exl3_dense_wiring_prereg.py` | `8efa4a7058f68a8750bbcf88d113d188b92e04ffd653930c0e43c51369b3d9a8` |
| `include/strata/prefill/exl3_dense_wiring.hpp` | `c8f49fcd09b39747856fe0535a2b081f2c21c3824bf48250975d151174029826` |
| `src/prefill/exl3_dense_wiring.cpp` | `65038984677271f5e3a7bd97568d396f279fc3f2234e2c4fd36ceeedfc1ecebd` |
| `tests/prefill/exl3_dense_wiring_test.cpp` | `48b5e79b5d044200ada6d08cc189dae9bde8662e20f6b0ec9b15ea7937407944` |

Pre-window sync: copy the committed branch tree to node2 `<NODE2_ROOT>` (e.g.
`/home/ctmar/scratch/unbiased-halo/exl3-dense-callsite-build-src`) and verify these sha256s before running.

## 2. Prevalidation / dry-run receipt

`tools/exl3_dense_wiring_prevalidate.py` (parallel ThreadPoolExecutor, `BUILD_JOBS` default 30) now also
compiles/runs `exl3_dense_callsite_test` (with `src/prefill/prefill.cpp` source-wiring arg) and the 5 callsite
negctls alongside the 40a95b wiring/dispatch tests, 6 wiring negctls, probe, switches/docs gates, dry-run plans
and synthetic receipt round-trip/falsy-zero/truncated negctls.  **Admission requires a fresh `full_compile`
receipt (`compile_mode=full_compile`, `ok=true`, `admission_ready=true`, callsite test + 5 callsite negctls
compiled/run) from the node2 CPU BUILD slot**; `--from-existing` sets `admission_ready=false` and fails
(`ok=false`) whenever any compile/run check is deferred.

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
  11 planted negctl binaries (6 wiring + 5 callsite), `exl3_dense_wiring_probe`, plus
  `hipcc --offload-arch=gfx1151 -O3 -std=c++20 -ffp-contract=off` compile of
  `tests/hip/exl3_dense_tiny_gate.cu` + `src/kernels/exl3_wave32.cu` + dispatch/loader/pack.  Gate: exit 0;
  gpu_gate receipt `exit_code==0`, `samples_n>=1`, `psi_mem_avg10_max<=5.0`, `mem_available_min_gib>=2.0`.
- **tiny-parity** (`bench`, 900s; cheap-first):
  - `exl3_dense_wiring_test`: 0 failed (dequant parity `<=1e-3`, GEMM parity `<=2e-2`, dequant-once);
  - `exl3_dense_callsite_test`: 0 failed (call-site dequant `<=1e-3`/GEMM `<=2e-2`, non-EXL3 fallback
    bit-identical, fail-closed strides/missing role/hooks/scratch, source wiring check);
  - all 11 planted negctls exit **rc=1**;
  - device tiny gate `--stage tiny` exit 0: receipt `ok=true`, `failed=0`, `checks>0`, device-vs-host
    **`max_rel<=5e-3`**, `dequant_calls==matrices`, `gemm_calls==matrices`, device negctls `>=4`;
  - phase receipt `dense_tiny_phase.json` `ok=true` (includes both host tests + all negctl rcs).
- **subset** (`script`, 1500s; conditional real LFM3 W1 `exl3_4.0bpw` parity, NO downloads): absent stage →
  explicit skip receipt (not a pass claim); present → `tools/exl3_lfm3_pack_gate.py` `convert-loader`
  (payload bytes byte-identical to source) + `oracle-subset` (independent oracle `max_rel<=1e-9`,
  `selected_n>=2`) + bounded host wiring probe (real layer, smallest role `<=24M` elems, rows=2:
  dispatch-vs-direct bitwise scratch, `max_rel<=2e-2`, dequant_calls==1, gemm_calls==1).
- **gate** (`script`, 300s): aggregate — `phase_gate` reruns BOTH `exl3_dense_wiring_test` and
  `exl3_dense_callsite_test` (with `prefill.cpp`) and all 11 planted negctls (expect rc=1), writes
  `dense_gate_phase.json`; every phase gpu_gate receipt `exit_code==0`, `samples_n>=1`, `PSI<=5.0`,
  `MemAvailable_min>=2.0 GiB`; tiny-parity receipt valid (nonzero host/callsite check counts, device failed=0,
  checks>0); subset receipt valid or explicit skip; runner writes `exl3_dense_wiring--prereg-report.json` and
  calls `gpu_gate.py --report` for `exl3_dense_wiring--report.md`.

Documented scope / fail-closed constraints (updated by exl3-dense-mlp-callsite): prefill.cpp wires QSA attention
dense projections `attn_k/v/q/output.weight` (roles AttnK/AttnV/AttnQ/AttnO) AND the MLP dense projections
`ffn_gate_shexp.weight` / `ffn_up_shexp.weight` / `ffn_down_shexp.weight` -> MlpGate/MlpUp/MlpDown; the wiring
classifier now recognizes canonical qwen4exp `mlp.shared_expert.{gate,up,down}_proj[.weight]` names alongside
`feed_forward.w{1,3,2}` and `mlp.{gate,up,down}_proj`; other dense weights (conv/ssm/indexer/norms/router/attn
gate_proj) remain native/bf16; nonzero padded strides (`STRATA_PF_PAD=1` + `STRATA_PF_GEMM=1` at
`T>=64`, `attn_output` `ldx=ZV+ZV_PAD`) are refused fail-closed on EXL3 dense layers; FP16 scratch is
`m.gemm.scratch()`/`scratch_elems()*2` (64 MiB at GEMM_SCRATCH=32M) with a hard fail-closed error above that
(no dynamic fallback), and the dequant hook must write in stream order on `m.cs` (shared scratch with
`Gemm::native`).  Prevalidation admission requires a fresh `admission_ready=true` full_compile receipt; a
`from_existing` node3 receipt has `admission_ready=false` and `ok=false` if any compile was deferred.

## 5. Resource safety and teardown

Preflight and monitor abort if `PSI memory avg10 > 5.0` or `MemAvailable < 2.0 GiB` (SIGTERM then SIGKILL on the
phase process group).  Tiny device gate uses only tiny synthetic 128x128/128x256 matrices; subset host probe is
bounded (`--max-elems 24M`, rows=2).  No node2 service stop/start, no model swaps, no downloads/installs.
Teardown: `/tmp/exl3_dense_wiring_node2*` work dir removed unless `--keep-work`; receipts remain under
`--gate-out`.  No node2 GPU/perf claim is made by this prep card.
