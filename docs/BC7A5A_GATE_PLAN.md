# bc7a5a coordinator gate-plan entry / checklist (`gpu_pipeline.plan/v1`)

Card: `bc7a5a` [exl3-dense-mlp-fullpath-impl], baseline merged main `1e8d80327` (P0 source-identity reconciliation)
plus the P1/P2 fix branch `feat/exl3-review-p1-fixes` (worktree
`/home/ctmar/work/wt/unbiased-halo/exl3-review-p1-fixes`).  Light node3 edits/RO only; NO node2 launch/compile/
GPU/weights; NO threshold/PREREG-number changes (thresholds unchanged; PREREG §1 rows re-frozen to the post-fix tree).
No `.codegraph/` (targeted rg/reads).

Plan entry file: **`docs/bc7a5a-gpu-pipeline-plan.json`** (`schema: gpu_pipeline.plan/v1`; JSON avoids PyYAML
dependency; coordinator can merge passes into `node2-uh.yaml`/ledger or run directly:
`python3 ~/house/jigs/gpu_pipeline.py --plan docs/bc7a5a-gpu-pipeline-plan.json --out <DIR> [--dry-run]`).

## 1. Passes

| order | pass id | mode/pass_class | purpose | throughput claims |
|---:|---|---|---|---|
| 10 | `bc7a5a-build` | **BUILD** | Full-width node2 BUILD mode compile: driver parallelizes all 11 compile jobs (host full-path test + subset probe + 8 planted negctl binaries + hipcc gfx1151 device tiny gate) honoring `BUILD_JOBS=30` (rolling pool, no serial compile); node2-run outer `--max-jobs` flag is 12 (its hard cap), `allow_loaded=true`, `min_avail_gib=0.5` (lowest valid, no high clamp); `--prevalidate` writes `full_compile` receipt (`admission_ready=true`) binding live driver sha + PREREG sha + all 22 §1 source rows + compiled binary sha256. | **no** |
| 20 | `bc7a5a-functional` | **FUNCTIONAL** | Deterministic correctness gate: host MLP gate/up/swiglu/down parity (dequant ≤1e-3, GEMM/out ≤2e-2, 2 chunks ×3 matrices => dequant_calls==gemm_calls==6, repeat bitwise, non-EXL3 bit-identical), device tiny gate (device≤5e-3, 6/6, repeat bitwise), 16 named runtime negctls + 8 planted `STRATA_NEGCTL_EXL3_DENSE_FULLPATH_*` rc=1, conditional real-LFM3 subset (skip receipt if W1 pack/tool absent, NO downloads), gate receipt validated by frozen PREREG validator; gpu_pass isolation envelope + PSI/SSH safety. | **no** (`throughput_claims: false`) |
| 30 | `bc7a5a-measure-throughput` | **MEASURE** (placeholder, `enabled:false`) | Optional separate sustained pass **≥20% GPU floor** ONLY if a throughput claim is intended; requires separate PERF PREREG/clean exclusive isolation; not enabled for this correctness gate. | only if enabled separately |

- BUILD pass has `require_gpu:false` (records no performance; may use whole machine; node3 stays light).
- FUNCTIONAL pass has `mode: FUNCTIONAL`, `throughput_claims:false`, `require_gpu:true`: gpu_pass enforces class
  contract (`pass_class=FUNCTIONAL`, floor not enforced, deterministic results recorded, isolation verified,
  no throughput quotes).
- Placeholder MEASURE pass records `enabled:false`/`placeholder:true` and is skipped by gpu_pipeline; enabling it
  requires a separate MEASURE PREREG and `gpu_floor_pct:20.0` sustained workload.

## 2. Binding: PREREG shas / prevalidation receipts / gate driver (unchanged thresholds)

- PREREG frozen baseline: `PREREG-node2.md` (one-row-per-file §1 table covering all 22 files; no threshold/
  PREREG-number changes, PREREG-node2.md sha `2e01229647e47af9508fd58e45b2e24e03babc3e82e47892e8869d5a06938667`).
  All §1 shas re-frozen to the post-P1/P2-fix tree; verify `sha256sum` against every PREREG §1 row before gate
  (fix code, never thresholds).  `script_root` defaults to the merged checkout `/home/ctmar/work/wt/unbiased-halo`
  (override with explicit `BC7A5A_ROOT`; stale worktree default removed) — verify driver sha `656997b3` and PREREG
  sha `2e012296` before running (fail closed on mismatch; prevalidation validator enforces live driver sha,
  PREREG sha, all 22 source rows, binaries, and outer receipt name allowlist `--functional-all`/`--driver-all`).
- Key implementation frozen sha256 (post-P1/P2-fix tree):
  - `tests/prefill/exl3_dense_mlp_fullpath_test.cpp`: `23c87525fb81a8c55ad7082be144d0153ae383b6a724546961b0fec24d46a95b`
  - `tests/hip/exl3_dense_mlp_fullpath_gate.cu`: `9c04836105870c86374948bde669307b7b9d239547619d48195aafd5822f99f2`
  - `src/kernels/exl3_dense_dequant_f16.cu`: `99ef3b05625bd924abc9fa77ef87888816853931de2254de64438a850e55464f`
  - `src/prefill/exl3_dense_loader_host.cpp`: `aa1ca3550a33390ff51caa42f783c21aa2d1c494053ac51cfd62930d155665e9`
  - `tools/exl3_dense_mlp_fullpath_prereg.py`: `656997b3dbb17af43dae40367a0d35f2d391569823ae6edcadff556ac626bac8`
  - `tools/exl3_dense_mlp_fullpath_phase.py`: `406c81f9e5530dc27b7a6cc177211e5a6f17a1f42d5aade4768fa30755c73fc0`
  - `tools/exl3_dense_lfm3_subset.py`: `df4408aba910643d771cdc584348d2e70c9cb05ca6f9a9cf75e727a5c54d8721`
  - `tools/exl3_dense_lfm3_subset_probe.cpp`: `fa6b5a89108f176051def281a4466126a4dd7352dbb47757adcdd2e01b2284c7`
  - `tools/exl3_dense_mlp_fullpath.py`: `3120c0484cb8a396845bd6156ff6ac15d8c32d16fceb95ba3034deb02c54d5ee`
  - `tools/test_exl3_dense_mlp_fullpath.py`: `ea2999b0213444f76b0cdba099291d2d20739cd822a16d5c15749608b85bf28d`
  - `PREREG-node2.md`: `2e01229647e47af9508fd58e45b2e24e03babc3e82e47892e8869d5a06938667`
- Prevalidation receipts:
  1. Node2/coordinator `gpu_pass` pre-validation receipt for declared script
     `tools/exl3_dense_mlp_fullpath_prereg.py` (sha `656997b3`) via
     `python3 ~/house/jigs/gpu_pass.py --validate-script <worktree>/tools/exl3_dense_mlp_fullpath_prereg.py --out /home/ctmar/scratch/house/prevalidation/bc7a5a`
     (receipt discovery path in plan `execution.receipts_dirs`).  `gpu_pipeline` admission fails closed without it.
  2. BUILD pass `--prevalidate` writes `/home/ctmar/scratch/house/node2-gpu-gates/prevalidation_receipt.json`
     (`kind=exl3-dense-mlp-fullpath-prevalidation`, `compile_mode=full_compile`, `ok=true`, `admission_ready=true`,
     `script_sha256` == live driver sha, `prereg_sha256` == live PREREG sha, `source_identity` == all 22 live §1
     rows, `binaries` == compiled sha256; records build tile host/parity pass + switches 852 + doc citations).
- Gate driver: `tools/exl3_dense_mlp_fullpath_prereg.py` (phases build / host-parity / device-tiny /
  real-lfm3-subset / gate; inner receipts under `--gate-out`; final aggregate receipt
  `exl3-dense-mlp-fullpath-gate-receipt.json` validated against frozen prep validator schema in
  `tools/exl3_dense_mlp_fullpath.py`, including `gpu_gate_receipt` exit_code/samples_n/PSI≤5/mem≥2 GiB,
  host/device/real-subset thresholds/counters, 16 named runtime + 8 planted negctls, non-EXL3 bit-identical,
  switches 852==852, doc citations).  Outer gpu_gate phase should use `driver-all` or the plan's declared
  `functional-all` (distinct from inner `gate` to avoid receipt-name collision); plan embeds inner gate receipt as
  `gpu_gate_receipt`.
- Wrapper commands (coordinator/operator; default `script_root` is `/home/ctmar/work/wt/unbiased-halo`; set `BC7A5A_ROOT` to the exact post-fix tree; verify `driver`/`PREREG` sha + 22 §1 rows match; default `BC7A5A_WINDOW_ACK=HOLD` is refused; clean stale inner receipts under `gate_out` before admission):
  - BUILD slot: `BC7A5A_ROOT=/home/ctmar/work/wt/unbiased-halo BC7A5A_WINDOW_ACK=<GO-id> python3 ~/house/jigs/gpu_pipeline.py --plan docs/bc7a5a-gpu-pipeline-plan.json --passes bc7a5a-build --out <DIR>` (node2 BUILD mode; driver parallel compile pool BUILD_JOBS=30 over 11 compiles, node2-run `--max-jobs 12` hard cap, allow_loaded, min_avail 0.5; 1500s max).
  - FUNCTIONAL gate: `BC7A5A_ROOT=/home/ctmar/work/wt/unbiased-halo BC7A5A_WINDOW_ACK=<GO-id> BC7A5A_PREVALIDATION_RECEIPT=/home/ctmar/scratch/house/node2-gpu-gates/prevalidation_receipt.json python3 ~/house/jigs/gpu_pipeline.py --plan docs/bc7a5a-gpu-pipeline-plan.json --passes bc7a5a-functional --out <DIR>` (isolation per gpu_pass; 2100s max; deterministic checks, no throughput claims; outer receipt `exl3-dense-mlp-fullpath--functional-all.json`).
- Do NOT change: PREREG thresholds (`host dequant<=1e-3`, `GEMM<=2e-2`, `device<=5e-3`, `dequant_calls==gemm_calls==M*C`, `repeat_bitwise`, `non_exl3_bit_identical`, negctl names/counts, switches 852==852, doc citations), PREREG schema/counter units, or driver validation semantics.  Any failure fixes code, not thresholds.

## 3. Coordinator checklist

- [ ] Verify post-fix worktree commit and all 22 PREREG §1 sha256s match live tree (PREREG-node2.md sha
      `2e012296`, driver sha `656997b3`); note merge-commit run-27 receipt was not found on node3 (unverified) — a
      fresh prevalidation + gate receipt from this tree is required.
- [ ] Run `gpu_pass.py --validate-script` on `tools/exl3_dense_mlp_fullpath_prereg.py` (sha `656997b3`) into
      receipts dir `/home/ctmar/scratch/house/prevalidation/bc7a5a`; confirm PASS receipt matching current sha.
- [ ] Plan dry-run: `BC7A5A_ROOT=/home/ctmar/work/wt/unbiased-halo python3 ~/house/jigs/gpu_pipeline.py --plan docs/bc7a5a-gpu-pipeline-plan.json --passes bc7a5a-build,bc7a5a-functional --dry-run`
      -> schema valid, passes ordered [10 BUILD, 20 FUNCTIONAL], placeholder MEASURE skipped, admission resolves
      receipt/driver sha `656997b3`; with env unset plan default points at `/home/ctmar/work/wt/unbiased-halo`
      (no stale worktree default); missing `BC7A5A_WINDOW_ACK` leaves default `HOLD` which driver refuses (no fake GO).
- [ ] BUILD pass executed in node2 MODE BUILD (parallel compile pool BUILD_JOBS=30 over 11 compiles,
      `allow_loaded=true`, `min_avail_gib=0.5` lowest valid/no high clamp) OUTSIDE any measured window; capture
      `prevalidation_receipt.json` (`compile_mode=full_compile`, `ok=true`, `admission_ready=true`) and verify it
      embeds live driver sha, PREREG sha, all 22 source rows, and compiled binary sha256s.
- [ ] FUNCTIONAL pass executed inside approved window with gpu_pass isolation envelope; confirm pass doc
      `pass_class=FUNCTIONAL`, `throughput_claims_allowed=false`, `floor_enforced=false`, `isolation_verified=true`,
      no throughput claims in report; final gate receipt `ok=true` and validation errors empty.
- [ ] Confirm no MEASURE/throughput claim: pass 30 remains `enabled:false`/placeholder; functional pass rebuild note: `--stage all` recompiles host/8 negctls/subset probe/hipcc device gate inside its work dir (FUNCTIONAL not MEASURE, permitted; clean stale inner receipts in gate_out first; outer receipt `exl3-dense-mlp-fullpath--functional-all.json`, embedded `gpu_gate_receipt` inner `exl3-dense-mlp-fullpath--gate.json`); only if a throughput claim is
      later intended, open separate MEASURE PREREG with sustained ≥20% GPU floor and clean/exclusive isolation.
- [ ] Teardown per gpu_pass/PREREG (`/tmp/exl3_dense_mlp_fullpath_*`, test-mode exit, HUD restart, work dirs);

## 4. Node3 light verification (post-P1/P2-fix tree)

Plan valid JSON with default root `/home/ctmar/work/wt/unbiased-halo` and `max_jobs: 12` (node2-run hard cap);
prep unit tests 14/14 PASS; prep `--phase prevalidate` PASS over all 22 PREREG §1 rows incl. stale-driver-sha /
stale-PREREG-sha / stale-source-identity / arbitrary-outer-receipt refusal; switches 852==852 PASS; doc citations
PASS; driver `--dry-run` shows parallel build (BUILD_JOBS honored, 11 compile jobs, no serial `;` chain); no node3
compile/GPU/weights.  No threshold or PREREG-number changes made.
