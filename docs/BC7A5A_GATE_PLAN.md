# bc7a5a coordinator gate-plan entry / checklist (`gpu_pipeline.plan/v1`)

Card: `bc7a5a` [exl3-dense-mlp-fullpath-impl], baseline commit `c0d1171bc` (docs-only branch; runtime gate tree = c0d1171bc) (branch
`feat/bc7a5a-gate-plan-prep` off `c0d1171bc`; worktree
`/home/ctmar/work/wt/unbiased-halo/bc7a5a-gate-plan-prep`, scratch
`~/scratch/unbiased-halo/bc7a5a-gate-plan-prep`).  Light node3 edits/RO only; NO node2 launch/compile/GPU/weights;
NO threshold/PREREG changes (PREREG-node2.md untouched).  No `.codegraph/` (targeted rg/reads).

Plan entry file: **`docs/bc7a5a-gpu-pipeline-plan.json`** (`schema: gpu_pipeline.plan/v1`; JSON avoids PyYAML
dependency; coordinator can merge passes into `node2-uh.yaml`/ledger or run directly:
`python3 ~/house/jigs/gpu_pipeline.py --plan docs/bc7a5a-gpu-pipeline-plan.json --out <DIR> [--dry-run]`).

## 1. Passes

| order | pass id | mode/pass_class | purpose | throughput claims |
|---:|---|---|---|---|
| 10 | `bc7a5a-build` | **BUILD** | Full-width node2 BUILD mode compile (32c/-j30/full RAM/no nice; `BUILD_JOBS=30`, `allow_loaded`, no min-avail clamp) of host full-path test + 8 planted negctl binaries + hipcc gfx1151 device tiny gate; `--prevalidate` writes `full_compile` receipt (`admission_ready=true`) binding PREREG shas + source/binary sha256. | **no** |
| 20 | `bc7a5a-functional` | **FUNCTIONAL** | Deterministic correctness gate: host MLP gate/up/swiglu/down parity (dequant ≤1e-3, GEMM/out ≤2e-2, 2 chunks ×3 matrices => dequant_calls==gemm_calls==6, repeat bitwise, non-EXL3 bit-identical), device tiny gate (device≤5e-3, 6/6, repeat bitwise), 16 named runtime negctls + 8 planted `STRATA_NEGCTL_EXL3_DENSE_FULLPATH_*` rc=1, conditional real-LFM3 subset (skip receipt if W1 pack/tool absent, NO downloads), gate receipt validated by frozen PREREG validator; gpu_pass isolation envelope + PSI/SSH safety. | **no** (`throughput_claims: false`) |
| 30 | `bc7a5a-measure-throughput` | **MEASURE** (placeholder, `enabled:false`) | Optional separate sustained pass **≥20% GPU floor** ONLY if a throughput claim is intended; requires separate PERF PREREG/clean exclusive isolation; not enabled for this correctness gate. | only if enabled separately |

- BUILD pass has `require_gpu:false` (records no performance; may use whole machine; node3 stays light).
- FUNCTIONAL pass has `mode: FUNCTIONAL`, `throughput_claims:false`, `require_gpu:true`: gpu_pass enforces class
  contract (`pass_class=FUNCTIONAL`, floor not enforced, deterministic results recorded, isolation verified,
  no throughput quotes).
- Placeholder MEASURE pass records `enabled:false`/`placeholder:true` and is skipped by gpu_pipeline; enabling it
  requires a separate MEASURE PREREG and `gpu_floor_pct:20.0` sustained workload.

## 2. Binding: PREREG shas / prevalidation receipts / gate driver (unchanged thresholds)

- PREREG frozen baseline: `PREREG-node2.md` @ `c0d1171bc` (clean one-row-per-file table; no threshold/PREREG-number
  changes, PREREG-node2.md sha `c91e45f7...`).  All shas frozen at implementation rework commit `c0d1171bc`; verify
  `sha256sum` against PREREG §1 before gate (fix code, never thresholds).  This gate-plan worktree carries only
  docs (`docs/`); `script_root` default points at `/home/ctmar/work/wt/unbiased-halo/bc7a5a-mlp-fullpath-impl`
  (c0d1171bc tree) and coordinator may set `BC7A5A_ROOT` to the merged equivalent — verify driver sha `6de5f3ea`
  and PREREG sha `c91e45f7` before running (fail closed on mismatch).
- Key implementation frozen sha256 (`c0d1171bc`):
  - `tests/prefill/exl3_dense_mlp_fullpath_test.cpp`: `89f2c8f5f5001e99e979ff6c4254982f0941de46995727a038a84b7a4a69f824`
  - `tests/hip/exl3_dense_mlp_fullpath_gate.cu`: `d514ee40edfb20e6fb60fdb57b39d4f1c2cabc03126d0e0d237eb130b04b7edf`
  - `src/kernels/exl3_dense_dequant_f16.cu`: `49021390bc565bfe0b961f6c297f00ef61a8a9f222c8a1337751063730be3878`
  - `src/prefill/exl3_dense_loader_host.cpp`: `3f3e24327f4d31181bf26752fe7cbe845499624486a5d7af0d3b05ee5005f61c`
  - `tools/exl3_dense_mlp_fullpath_prereg.py`: `6de5f3ea3372987e91725ef576ef27b8f7ed6db2b3b6c3edf111b95747d3928b`
  - `tools/exl3_dense_mlp_fullpath_phase.py`: `406c81f9e5530dc27b7a6cc177211e5a6f17a1f42d5aade4768fa30755c73fc0`
  - `tools/exl3_dense_lfm3_subset.py`: `55aa9fe5f238e240503fd919b57fcbd46e57c11a78cbd3cf5b8907cf5a5b7e97`
  - `tools/exl3_dense_lfm3_subset_probe.cpp`: `87fd915b01f9b2281934e4036535e114f6a47f8975a45a7a9d6ed4834e2d5b77`
  - `tools/exl3_dense_mlp_fullpath.py`: `9b507d212b2e4113f44773cda93d48e1d395bf0b31d3258c51731e2f655fae26`
  - `tools/test_exl3_dense_mlp_fullpath.py`: `b56fea3101dbb67aaf0bcada678fa7a494011a7059877a240e6b712a5b72f041`
  - `PREREG-node2.md`: `c91e45f7cdede98b646945b39eb774795cca74ca49a08d9645776408e779f5ac`
- Prevalidation receipts:
  1. Node2/coordinator `gpu_pass` pre-validation receipt for declared script
     `tools/exl3_dense_mlp_fullpath_prereg.py` (sha `6de5f3ea`) via
     `python3 ~/house/jigs/gpu_pass.py --validate-script <worktree>/tools/exl3_dense_mlp_fullpath_prereg.py --out /home/ctmar/scratch/house/prevalidation/bc7a5a`
     (receipt discovery path in plan `execution.receipts_dirs`).  `gpu_pipeline` admission fails closed without it.
  2. BUILD pass `--prevalidate` writes `/home/ctmar/scratch/house/node2-gpu-gates/prevalidation_receipt.json`
     (`kind=exl3-dense-mlp-fullpath-prevalidation`, `compile_mode=full_compile`, `ok=true`, `admission_ready=true`,
     `script_sha256` == driver sha; records build tile host/parity pass + switches 852 + doc citations).
- Gate driver: `tools/exl3_dense_mlp_fullpath_prereg.py` (phases build / host-parity / device-tiny /
  real-lfm3-subset / gate; inner receipts under `--gate-out`; final aggregate receipt
  `exl3-dense-mlp-fullpath-gate-receipt.json` validated against frozen prep validator schema in
  `tools/exl3_dense_mlp_fullpath.py`, including `gpu_gate_receipt` exit_code/samples_n/PSI≤5/mem≥2 GiB,
  host/device/real-subset thresholds/counters, 16 named runtime + 8 planted negctls, non-EXL3 bit-identical,
  switches 852==852, doc citations).  Outer gpu_gate phase should use `driver-all` or the plan's declared
  `functional-all` (distinct from inner `gate` to avoid receipt-name collision); plan embeds inner gate receipt as
  `gpu_gate_receipt`.
- Wrapper commands (coordinator/operator; set `BC7A5A_ROOT` to tree containing `c0d1171bc` or merged equivalent; verify `driver`/`PREREG` sha match; default `BC7A5A_WINDOW_ACK=HOLD` is refused; clean stale inner receipts under `gate_out` before admission):
  - BUILD slot: `BC7A5A_ROOT=/home/ctmar/work/wt/unbiased-halo/bc7a5a-mlp-fullpath-impl BC7A5A_WINDOW_ACK=<GO-id> python3 ~/house/jigs/gpu_pipeline.py --plan docs/bc7a5a-gpu-pipeline-plan.json --passes bc7a5a-build --out <DIR>` (node2 BUILD mode; full-width 32c/-j30/full RAM/no nice; 1500s max).
  - FUNCTIONAL gate: `BC7A5A_ROOT=/home/ctmar/work/wt/unbiased-halo/bc7a5a-mlp-fullpath-impl BC7A5A_WINDOW_ACK=<GO-id> BC7A5A_PREVALIDATION_RECEIPT=/home/ctmar/scratch/house/node2-gpu-gates/prevalidation_receipt.json python3 ~/house/jigs/gpu_pipeline.py --plan docs/bc7a5a-gpu-pipeline-plan.json --passes bc7a5a-functional --out <DIR>` (isolation per gpu_pass; 2100s max; deterministic checks, no throughput claims).
- Do NOT change: PREREG thresholds (`host dequant<=1e-3`, `GEMM<=2e-2`, `device<=5e-3`, `dequant_calls==gemm_calls==M*C`, `repeat_bitwise`, `non_exl3_bit_identical`, negctl names/counts, switches 852==852, doc citations), PREREG schema/counter units, or driver validation semantics.  Any failure fixes code, not thresholds.

## 3. Coordinator checklist

- [ ] Verify worktree commit `c0d1171bc` (or merged equivalent; bc7a5a rework 2) and PREREG §1 sha256s match; PREREG-node2.md unchanged by this card (bind c0d1171bc sha `c91e45f7`).
- [ ] Run `gpu_pass.py --validate-script` on `tools/exl3_dense_mlp_fullpath_prereg.py` (sha `6de5f3ea`) into
      receipts dir `/home/ctmar/scratch/house/prevalidation/bc7a5a`; confirm PASS receipt matching current sha.
- [ ] Plan dry-run: `BC7A5A_ROOT=/home/ctmar/work/wt/unbiased-halo/bc7a5a-mlp-fullpath-impl python3 ~/house/jigs/gpu_pipeline.py --plan docs/bc7a5a-gpu-pipeline-plan.json --passes bc7a5a-build,bc7a5a-functional --dry-run`
      -> schema valid, passes ordered [10 BUILD, 20 FUNCTIONAL], placeholder MEASURE skipped, admission resolves
      receipt/driver sha `6de5f3ea`; with env unset plan default points at c0d1171bc tree; missing `BC7A5A_WINDOW_ACK`
      leaves default `HOLD` which driver refuses (no fake GO).
- [ ] BUILD pass executed in node2 MODE BUILD full-width (32c/-j30/full RAM/no nice, `allow_loaded=true`,
      `min_avail_gib` not clamped) OUTSIDE any measured window; capture `prevalidation_receipt.json`
      (`compile_mode=full_compile`, `ok=true`, `admission_ready=true`) and verify it embeds source/binary sha256s + PREREG shas.
- [ ] FUNCTIONAL pass executed inside approved window with gpu_pass isolation envelope; confirm pass doc
      `pass_class=FUNCTIONAL`, `throughput_claims_allowed=false`, `floor_enforced=false`, `isolation_verified=true`,
      no throughput claims in report; final gate receipt `ok=true` and validation errors empty.
- [ ] Confirm no MEASURE/throughput claim: pass 30 remains `enabled:false`/placeholder; functional pass rebuild note: `--stage all` recompiles host/8 negctls/subset probe/hipcc device gate inside its work dir (FUNCTIONAL not MEASURE, permitted; clean stale inner receipts in gate_out first; outer receipt `exl3-dense-mlp-fullpath--functional-all.json`, embedded `gpu_gate_receipt` inner `exl3-dense-mlp-fullpath--gate.json`); only if a throughput claim is
      later intended, open separate MEASURE PREREG with sustained ≥20% GPU floor and clean/exclusive isolation.
- [ ] Teardown per gpu_pass/PREREG (`/tmp/exl3_dense_mlp_fullpath_*`, test-mode exit, HUD restart, work dirs);

## 4. Node3 light verification (this prep card)

Plan valid under `gpu_pass.load_plan`/`check_phase_script_binding` (no schema/binding errors; admission expected
to refuse until prevalidation receipt exists on node2); switches 852==852 PASS; doc citations PASS; no node3
compile/GPU/weights.  No threshold or PREREG changes made.
