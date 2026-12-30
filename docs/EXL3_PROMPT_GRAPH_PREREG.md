# PREREG — EXL3 prompt/graph/placement window (card `0405f2`, workstream e)

Frozen **before** any node2 window data exists. Any change after data exists is a new PREREG and the old run is
labeled exploratory. This workstream has run **no** node2 job and **no** device build/bench; only host-only
node3 compilation/tests (receipts below).

## 1. Scope and arms (refuse on mismatch)

- Card/branch: `0405f2-exl3-prompt`, worktree `~/work/wt/unbiased-halo/0405f2-exl3-prompt`, branch
  `feat/0405f2-exl3-prompt` off `main dedb03b97`; receipt records `git rev-parse HEAD`.
- **Phase A (host-only, runnable in any scheduled node2 window):**
  - `tests/prefill/exl3_prompt_graph_test.cpp` + `src/prefill/exl3_prompt.cpp` normal build (expect 131 checks,
    0 failed);
  - 8 planted negative controls (`STRATA_NEGCTL_EXL3_*`, each compiled separately, each MUST exit non-zero);
  - `bench/exl3_prompt_plan_bench.cpp` synthetic QFN-48x512 mixed-v8 / Qwen4-40x256 uniform plan bench (JSON
    lines; no model/weights/GPU/download/install).
- **Phase B (device, BLOCKED until merged):** requires the kernel workstream's `dequant_expert_f16` hook, the
  loader workstream's v8 `resolve_expert`, and the `prefill.cpp` integration call site. Until those exist,
  `bench/exl3_prompt_graph_window.sh --require-device` fails closed rc=3 with `BLOCK`; no device claim is made.

## 2. Window hygiene and exact command

- Node2 must be primed/exclusive per operator GO; use the sanctioned wrapper/jig, never direct compile/bench:
  `python3 ~/house/jigs/node2-run.py --mode script --timeout 900 -- bash ~/work/wt/unbiased-halo/0405f2-exl3-prompt/bench/exl3_prompt_graph_window.sh --go --out ~/scratch/unbiased-halo/0405f2-exl3-prompt/window-<utc>`
  (or the approved `node2-exclusive-window.py run --tag 0405f2-exl3-prompt-host -- ...` wrapper for the same
  command). Bounded jobs only; script uses `timeout --kill-after=5` on every compile/run; no weight/model
  downloads; no installs; no device build on node3.
- Receipts → `--out` dir: `window.log`, `unit_normal.txt`, per-negctl `.out/.err`, `plan_bench.jsonl`,
  `receipt.sha256`. Card note carries the receipt sha256 and phase status.

## 3. Gates (frozen)

- **A1 unit:** normal host build exits 0 and prints `exl3_prompt_graph_test: N checks, 0 failed` with N >= 131.
- **A2 negctls:** all 8 negctls exit non-zero; any rc=0 fails the window.
- **A3 plan bench:** emits 2 valid JSON lines (`qfn_mixed_v8`, `qwen4_uniform_v8`) with `ok=true`,
  `hooks_ok=true`, `graph_ok=true`, QFN `peer_allowed=false`/`profile_uniform=false`, Qwen4
  `peer_allowed=true`/`profile_uniform=true`; `plan_ms` is reported descriptively only (host planning, not a GPU
  throughput gate).
- **B (future device, not claimable now):** once merged hooks exist, require synthetic-shape dequant-to-FP16
  parity (dequant called once per expert; GEMM shapes `(rows,2F,N)` and `(rows,N,F)`; graph node count under
  4096/8192 guard) plus zero new kernel spills, all on approved node2 window with a fresh GO. This PREREG makes
  no device pass claim.

## 4. Pre-window host evidence (node3, already observed)

- Normal host suite: `exl3_prompt_graph_test: 131 checks, 0 failed`.
- All 8 negctls rc=1 with expected first failure lines.
- Synthetic plan bench: QFN mixed v8 48x512 (12,288 ranked) -> 7,769 VRAM / 2,603 RAM / 1,916 file,
  peer refused, 2,880 graph nodes 1 chunk; Qwen4 uniform 40x256 -> 7,125/2,385/730, peer allowed, 2,400 nodes
  1 chunk. Receipt dir `~/scratch/unbiased-halo/0405f2-exl3-prompt/host-preflight-test/`
  (`unit_normal.txt` sha256 `40a8a624a7d9152fcc07793a77eaa3526fa84a581153a76242bbc4dc7d1f8fdf`,
  `plan_bench.jsonl` sha256 `844a6f185f4d7d19fe05142448c1b938a996a57df203385b847b0865e0b3b26e`).
