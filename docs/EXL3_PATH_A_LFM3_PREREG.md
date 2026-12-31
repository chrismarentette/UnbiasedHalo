# PREREG — Path A LFM3 real-checkpoint conversion/loader/CPU-oracle gate (card `5d640a`)

Frozen **before** any node2 gate data exists (2026-12-30). This is the bounded host-only follow-on gate
that runs once the W1 LFM3 ExLlamaV3 quantizer window has produced `exl3_4.0bpw` on node2; it does **not**
replace the W1 quantize/score/KLD gate (`docs/EXL3_QUANT_RUNBOOK.md`, `docs/EXL3_NODE2_ROCM10_PLAN.md`)
and makes no quality/perf claim. No node2 job was started by the prep worker.

## 1. Scope, arms and revision binding

- Card/branch: `5d640a`, branch `feat/5d640a-path-a-prep` off `main 842bf7edc`; node2 worktree
  `~/work/wt/unbiased-halo/5d640a-path-a-prep` after cold review/merge (or the reviewed branch commit
  explicitly checked out there). Receipt records `git rev-parse HEAD`.
- **Input (on-hand only, no downloads):** W1 4.0 bpw LFM3 ExLlamaV3 checkpoint
  `/home/ctmar/scratch/unbiased-halo/270c54-exl3-quant/exl3_4.0bpw` (must contain `model.safetensors`/shards,
  `config.json` with `model_type: lfm3`, `quantization_config`); tokenizer fallback
  `/home/ctmar/scratch/unbiased-halo/270c54-exl3-quant/hf_lfm3_bf16/tokenizer.json` is allowed only when the
  quantizer output dir has no `tokenizer.json`. Config must come from the W1 output dir (or explicit `--config`;
  missing config fails closed).
- **Out of scope:** QFN/Qwen4 packs, GPU/Wave32 device work, full-model logits/KLD scoring (owned by W1),
  engine prefill wiring (`e52156`), any live/default mutation, installs, downloads.
- **Workload / numerics class:** bounded host/CPU+IO script (`CPU/IO bounded`, **class A bit-preserving**:
  converter copies bytes verbatim and the oracle check requires identity/rel<=1e-9; no arithmetic/quality
  change). Est wall: convert-loader ~30-60 s + oracle-subset ~20-40 s on node2 (timeouts 900 s each);
  pack output ~1.4 GiB, peak RAM < 2 GiB (128 GiB node2). No exclusive GPU window needed, but orchestrator
  admission GO + node2-run wrapper and PSI/Mem monitor remain mandatory.

## 2. Exact wrapped phases (node2, bounded)

Gate id `exl3-path-a-lfm3`; `gate-out=/home/ctmar/scratch/house/node2-gpu-gates`;
`OUT=/home/ctmar/scratch/unbiased-halo/5d640a-path-a-prep/node2-gate`; `N2=/home/ctmar/scratch/unbiased-halo/270c54-exl3-quant`;
`W=/home/ctmar/work/wt/unbiased-halo/5d640a-path-a-prep`.

**Phase 1 — convert-loader** (checkpoint -> pack, counts/payload vs source, merged C++ loader `--check`):

```sh
ssh node2 'timeout --kill-after=5 1000 python3 /home/ctmar/house/jigs/node2-run.py --mode script --max-jobs 4 --timeout 900 -- python3 /home/ctmar/house/jigs/gpu_gate.py --gate exl3-path-a-lfm3 --phase convert-loader --out /home/ctmar/scratch/house/node2-gpu-gates -- python3 /home/ctmar/work/wt/unbiased-halo/5d640a-path-a-prep/tools/exl3_lfm3_pack_gate.py --phase convert-loader --checkpoint /home/ctmar/scratch/unbiased-halo/270c54-exl3-quant/exl3_4.0bpw --hf-dir /home/ctmar/scratch/unbiased-halo/270c54-exl3-quant/hf_lfm3_bf16 --out-pack /home/ctmar/scratch/unbiased-halo/5d640a-path-a-prep/node2-gate/lfm3_q4.exl3pack --work-dir /home/ctmar/scratch/unbiased-halo/5d640a-path-a-prep/node2-gate/work --receipt /home/ctmar/scratch/house/node2-gpu-gates/pack_convert.json'
```

**Phase 2 — oracle-subset** (all matrix blobs byte-identical to source; dense headers match; bounded
mul1 integer-K decoder matrix oracle parity vs independent `tools/exl3_ref.py`, default 3 matrices,
`lm_head` full weight decode intentionally bounded out):

```sh
ssh node2 'timeout --kill-after=5 1000 python3 /home/ctmar/house/jigs/node2-run.py --mode script --max-jobs 4 --timeout 900 -- python3 /home/ctmar/house/jigs/gpu_gate.py --gate exl3-path-a-lfm3 --phase oracle-subset --out /home/ctmar/scratch/house/node2-gpu-gates -- python3 /home/ctmar/work/wt/unbiased-halo/5d640a-path-a-prep/tools/exl3_lfm3_pack_gate.py --phase oracle-subset --checkpoint /home/ctmar/scratch/unbiased-halo/270c54-exl3-quant/exl3_4.0bpw --out-pack /home/ctmar/scratch/unbiased-halo/5d640a-path-a-prep/node2-gate/lfm3_q4.exl3pack --work-dir /home/ctmar/scratch/unbiased-halo/5d640a-path-a-prep/node2-gate/work --receipt /home/ctmar/scratch/house/node2-gpu-gates/pack_oracle.json'
```

**Phase 3 — gate** (aggregate; reads both gpu_gate receipts + both pack receipts, fail-closed):

```sh
ssh node2 'timeout --kill-after=5 200 python3 /home/ctmar/house/jigs/node2-run.py --mode script --max-jobs 4 --timeout 120 -- python3 /home/ctmar/house/jigs/gpu_gate.py --gate exl3-path-a-lfm3 --phase gate --out /home/ctmar/scratch/house/node2-gpu-gates -- python3 /home/ctmar/work/wt/unbiased-halo/5d640a-path-a-prep/tools/exl3_lfm3_pack_gate.py --phase gate --gate-out /home/ctmar/scratch/house/node2-gpu-gates --receipt /home/ctmar/scratch/unbiased-halo/5d640a-path-a-prep/node2-gate/gate.json'
```

After the three phases: `python3 ~/house/jigs/gpu_gate.py --report /home/ctmar/scratch/house/node2-gpu-gates`
and copy the gate JSONs to node3 scratch; clean `/home/ctmar/scratch/unbiased-halo/5d640a-path-a-prep/node2-gate/work`
unless kept for review. No `sudo`, no service restart, no model-weight download.

## 3. Frozen gates (all fail-closed)

- **G1 convert-loader:** phase exits 0; `pack_convert.json` `ok=true`; pack `model_type=="lfm3"`, no
  `expert_layouts`, aux includes `config.json` + `tokenizer.json`; pack matrix set == source EXL3 matrix set
  and pack dense set == source remaining tensor set (no `.trellis/.suh/.svh` tensor leaked as dense);
  merged C++ loader `--check` rc=0 with `schema=canonical` and `family=lfm3` and exact
  `exl3_tensors=<source count>` / `dense_tensors=<source count>`; pack sha256/bytes recorded.
  A missing/malformed config or tokenizer fails closed (no fallback to a mismatched asset).
- **G2 oracle-subset:** phase exits 0; `pack_oracle.json` `ok=true`; `payload_fidelity.matrices_checked ==
  source matrix count` and all matrix blobs (suh+svh+trellis) byte-identical to source; dense header check
  count == source dense count; `selected_n >= 2` (default 3); every selected row `ok=true` with
  `rel <= 1e-9`; `max_rel <= 1e-9`.
- **G3 wrapper/aggregate:** every phase `gpu_gate` receipt exists with `exit_code==0`, `samples_n>=1`,
  `psi_mem_avg10_max<=5.0`, `mem_available_min_gib>=2.0`; gate phase aggregate `ok=true`.
- Any failure stops the sequence and is recorded verbatim; thresholds/phase list are frozen before data.

## 4. Pre-window host evidence (node3, synthetic LFM3 fixture, no real weights)

- `python3 -m unittest tools.test_exl3_pack -v`: **29 tests PASS** (includes `Lfm3EndToEndTests`: 19 EXL3
  matrices + 19 dense, C++ loader `family=lfm3`, payload identity, `exl3_ref` oracle rel=0.0, missing
  tokenizer/config fail-closed + override recovery, unknown-family loader refusal).
- `python3 -m unittest tools.test_exl3_lfm3_pack_gate -v`: **3 tests PASS** (dry-run plan; gate fail-closed
  on missing receipts; gate pass/tamper negctls).
- Synthetic gate tool phases (`tools/exl3_lfm3_pack_gate.py --phase convert-loader` / `--phase oracle-subset`)
  on `make_lfm3_fixture`: `CONVERT-LOADER OK`, `ORACLE-SUBSET OK` (`max_rel 0.0`, 19 matrices payload-identical,
  19 dense headers identical); receipts in node3 scratch
  `~/scratch/unbiased-halo/5d640a-path-a-prep/gate-synth/`.
- Switch/doc gates: `check_switches.py .` PASS (852==852), `check_doc_citations.py` PASS.
- No node2 work, no real LFM3 checkpoint was consumed in prep; G1/G2/G3 remain **PENDING** until the W1
  output exists and orchestrator admits the bounded node2 script window.
