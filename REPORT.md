# REPORT — UnbiasedHalo `exl3-dense-lfm3-subset` [Real LFM3 dense-EXL3 subset parity prep]

Branch: `feat/exl3-dense-lfm3-subset` off `29ad7b3b0`
Worktree: `/home/ctmar/work/wt/unbiased-halo/exl3-dense-lfm3-subset`
Scratch: `/home/ctmar/scratch/unbiased-halo/exl3-dense-lfm3-subset`
Scope: light edits/RO only — NO heavy compile on node3, NO node2 GPU, NO weights/downloads, NO merge/done.

## 1. Local pack availability (RO scan)

- Real W1 canonical pack `lfm3_q4.exl3pack` / `exl3_4.0bpw` is **not present on node3**; expected on node2 at
  `/home/ctmar/scratch/unbiased-halo/5d640a-path-a-prep/node2-gate/lfm3_q4.exl3pack` (secondary
  `.../270c54-exl3-quant/lfm3_q4.exl3pack`).  No download performed.
- Only archived LFM3-shaped synthetic canonical pack at
  `/home/ctmar/archive/dead/20261231-reap/scratch/5d640a-path-a-prep/gate-synth/lfm3.exl3pack` (H=256 F=768 L=2,
  all K=4 mul1, no experts), used solely for deterministic selection/dry-run self-test on node3.

## 2. Delivered

| File | Role |
|---|---|
| `tools/exl3_dense_lfm3_subset_probe.cpp` | host C++ probe: canonical pack loader -> merged `exl3_dense_wiring` seam -> raw FP16 W / F32 Y / FP16 X for fixed manifest; dequant-once/GEMM-once hook counts; repeat dispatch bit-identical; fail-closed negctls missing/short_blob/corrupt_descriptor; JSON receipt |
| `tools/exl3_dense_lfm3_subset.py` | deterministic subset selection (<=8 layers, <=8 dense projections, <=32M elems, fixed role/layer rule; expert set metadata <=2 layouts×2 experts; BF16 dense probe sha bit-identical), parity harness vs independent numpy `exl3_ref.weight` (dequant<=1e-3, GEMM/out<=2e-2), fail-closed missing/truncated/corrupt pack, gate validator, dry-run |
| `tools/test_exl3_dense_lfm3_subset.py` | 5 host unit tests: deterministic selection on synthetic LFM3 (2 layers -> q_proj each), dry-run plan/selection probe, missing+truncated pack fail-closed, parity missing probe fail-closed, gate receipt fail-closed incl. thresholds/falsy-zero-ish fields |
| `docs/EXL3_DENSE_LFM3_SUBSET.md` | contract + pack findings + evidence |
| `PREREG-node2.md` | frozen PREREG: source sha256s, deterministic selection rule, thresholds, prevalidation plan, exact node2 compile/parity/gate commands, PSI/mem safety, teardown, no GPU/perf claim |

## 3. Node3 lightweight evidence (no compile)

- `python3 -m py_compile tools/exl3_dense_lfm3_subset.py tools/test_exl3_dense_lfm3_subset.py` -> OK.
- `python3 -m unittest tools/test_exl3_dense_lfm3_subset.py` -> **5 tests OK**.
- `python3 tools/exl3_dense_lfm3_subset.py --phase dry-run --pack <archived synthetic lfm3.exl3pack>` ->
  `selection_probe.ok=true`, selects `model.layers.0.self_attn.q_proj`, `model.layers.1.self_attn.q_proj`,
  BF16 dense probe `model.layers.0.self_attn.gate_proj.weight` bit-identical reread (`dry_run_synth.json` in scratch).
- `tools/check_switches.py .` PASS 852==852; `tools/check_doc_citations.py "$PWD"` PASS.

## 4. Deferred to node2 BUILD slot / gate window (NOT RUN)

1. Compile `exl3_dense_lfm3_subset_probe` (g++ c++20 -Wall -Wextra -Werror, PREREG §3 command).
2. Real pack `--phase select` + `--phase parity` on existing node2 W1 `lfm3_q4.exl3pack` (NO downloads) under
   `node2-run.py` + `gpu_gate.py --gate exl3-dense-lfm3-subset`, then `--phase gate`.
3. Full prevalidation receipt (probe compile rc0 + unit tests + switches/docs + real select) before gate admission.
4. No node2 GPU/perf claim; subset is a host/CPU parity gate on real LFM3 dense EXL3 weights.
