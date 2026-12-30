# EXL3 W1b harness re-gate PREREG (card `527855`)

Status: **node3 prep complete — fixed scorer/gate + pure-Python host tests/negctls + bounded node2 driver/PREREG;
NO node2 execution (W2/kernel gate owns node2), no requant, no model download, no merge/done.** Branch
`feat/w1b-harness-regate` off UH main HEAD. No `.codegraph/` in this repo (targeted `rg`/reads only).

## 1. W1 failure root causes (from receipts/code)

W1 EXL3 M1 bootstrap (`270c54`, node3 `~/scratch/unbiased-halo/270c54-exl3-quant/w1-results/REPORT.md`) passed P1
quality (exl3_4 4.0bpw vs BF16 ref: mean KL `0.051585 <= 0.08`, PPL ratio `1.000430 <= 1.03`, top-1 `0.905706 >=
0.90`, 4,995 positions) and G0/G0b/G0c, but failed 3 P0 checks with unrelated harness/baseline defects. No requant
is needed.

1. **Greedy non-finite flag + repetition loop (`P0_greedy_terminates_{ref,exl3_4}`, identical on BF16 ref):**
   - ExLlamaV3 v1.7.6 `ArgmaxSampler`/`GreedySampler.forward` (`exllamav3/generator/sampler/custom.py:1215-1216`)
     writes `-inf` in-place into the padded vocabulary tail (`tokenizer.actual_vocab_size .. logits.shape[-1]`)
     before the job stores `return_logits` (`job.py:1023`). W1 `tools/exl3_score.py::_run_greedy` checked
     `torch.isfinite(lg)` over the whole padded tensor, so every greedy run (BF16 ref and EXL3) was flagged
     `logits_finite=false` while real-vocab argmax/margins were finite (`argmax_matches_tokens=true` everywhere).
   - The base LFM3-Omni-2B BF16 reference itself loops under naked-prompt greedy decoding (`" is"` x128 on prompt 0,
     21x pattern loops on prompts 1/2, `max_new_tokens=128`). This is intrinsic base-model greedy behavior, not a
     quant regression (exl3_4 loops with different text, e.g. `" France. The capital..."` x18).
   - W1 gate treated repetition as failure and rejected `max_new_tokens`? It accepted max_new_tokens but also flagged
     non-finite and loop; hence both ref and EXL3 failed identically.

2. **Reload mismatch (`P0_exl3_4_reload_matches` max topk delta `2.6236`, 19/500 argmax mismatch vs 1e-5):**
   - W1 full `exl3_4.tsv` scored each segment with **999 positions** (one full-sequence forward `[1,999]`), while W1
     `score-reload` used `--limit-positions 100` (**100 positions**, `[1,100]` geometry, fresh process). Different
     sequence/batch geometry on ROCm/gfx1151 changes kernel reduction/rounding; it is not a weight-corruption test
     and cannot be compared at `1e-5`.

## 2. Harness/gate fixes landed on branch

### 2.1 Greedy (`tools/exl3_score.py`, `tools/exl3_quant_pipeline.py`)
- Scorer slices returned greedy logits to `actual_vocab_size` before finiteness/argmax/margin checks; real-vocab logits
  must be finite. Records `actual_vocab_size` + `padded_logits_vocab_size` diagnostically.
- New `exl3_score.py greedy` subcommand + pipeline `greedy` wrapper: fixed 3 prompts, identical bounded policy
  (`max_new_tokens=128`, `GreedySampler(argmax)`, EOS stop list, `stop_on_loop=False`), and **2 independent
  load/generate repeats** per model (`greedy_repeat=2`) for deterministic-greedy evidence.
- Gate `P0_greedy_terminates_{ref,exl3_4}` now requires: valid bounded `eos_reason` (`stop_token`,
  `max_new_tokens`, `end_filter`; `loop_detected` only if policy enables `stop_on_loop`), no error, finite
  actual-vocab logits, non-empty output, `len(token_ids) <= max_new_tokens`, `new_tokens == len(token_ids)`,
  `argmax_matches_tokens` true / argmaxes equal tokens, and repeat token/EOS determinism (`repeat_matches` true,
  `repeat_token_ids` >= 2 identical runs).
- New `P0_greedy_policy_parity_ref_vs_exl3_4`: ref and EXL3 must share identical prompts/prompt ids and policy
  (`max_new_tokens`, sampler, stop_conditions, stop_on_loop, decode_special_tokens, greedy_repeats), canonical
  `GREEDY_PROMPTS` content (tampered identical trivial prompts fail closed), and identical per-prompt `eos_reason`
  termination behavior. Token divergence under greedy is reported descriptively (prefix
  equality/margins), not required exact, because BF16 ref vs quant near-tie token divergence is expected.
- **Repetition is not waived:** loop metrics remain in the receipt/report; it cannot fail a finite/bounded/
  deterministic/policy-parity run of this base model (rationale above), while non-finite/error/unbounded/partial/
  nondeterministic/argmax-mismatch/policy-or-EOS-mismatch cases fail closed.
- Negctls in `tools/test_exl3_quant_pipeline.py`: intrinsic bounded repetition passes; non-finite logits,
  nondeterministic repeats, >max_new_tokens length, loop_detected under non-loop policy, argmax mismatch, and
  policy/EOS mismatch all fail.

### 2.2 Reload determinism (`tools/exl3_quant_pipeline.py`)
- Gate now requires **same-policy** reload comparisons: same `ruler_sha256`, `topk`, `bos`, `scoring_convention`,
  `limit_positions`, `positions_total`, and same row count as the full base run. W1's `--limit-positions 100`
  comparison fails closed.
- Driver re-runs full default-policy (`--no-bos`, no limit, 4,995 positions) fresh-process scoring for **BF16 ref
  baseline first**, then **exl3_4**, against the existing W1 full base TSVs.
- New mandatory `P0_reload_baseline_noise_ok`: BF16 baseline same-policy fresh-process reload must be finite,
  same-policy, 4,995 positions, with target/topk `max_abs_logp_delta <= 0.05` and argmax mismatch fraction `<= 2%`
  (hard caps; otherwise environment noise is too high -> fail closed).
- `P0_exl3_4_reload_matches` uses noise-calibrated tolerances:
  - `tol_target = max(1e-5, 4.0 * baseline_target_delta)`
  - `tol_topk   = max(1e-5, 4.0 * baseline_topk_delta)`
  - `max_argmax_mismatch = 2 * baseline_argmax_mismatch` (zero when baseline is zero)
  plus same-policy/positions/finite checks and fail-closed missing baseline/receipt. Detail records baseline and
  EXL3 deltas/argmax/mean KL plus applied tolerances.
- Range/gate receipt bindings: greedy docs and reload TSVs are bound to their pipeline receipt `outputs[path].sha256`
  + size (fail-closed if receipt/path missing or bytes tampered). Greedy receipt paths are passed to `gate` via
  `--greedy-ref-receipt` / `--greedy-exl3-4-receipt`.
- Negctls/tamper tests: missing baseline, non-finite baseline/reload, noisy baseline > hard cap, reload delta
  above 4x calibrated baseline, topk delta 0.5 tamper, partial/wrong `limit_positions` policy mismatch all fail;
  calibrated in-noise delta passes (zero-baseline still enforces 1e-5 floor and 0 argmax mismatch).

## 3. Reused artifacts (unchanged; no requant)

Node2 staged under `/home/ctmar/scratch/unbiased-halo/270c54-exl3-quant/`:
- `exl3_4.0bpw/model.safetensors`: sha256 `90846e3bf847e578ac02e3c89bbec2d1910855719b3179957b35f17806f91d91`
- `exl3_3.0bpw/model.safetensors`: sha256 `0bb04b71ad2b95a55daf79e521129e9385381b2222820d869224fd8262983b2f`
- `hf_lfm3_bf16/model.safetensors`: sha256 `e7dfaca71cdeaf5496e372be69e94ddaa5b3ffda2933c866210090028d4189c4`
- frozen ruler: sha256 `0bad68ad9d77c8edf19d46b4cdc6bd4d57ea12ff875473388cf5c1d3a2df40c8`
- base full-policy TSVs/receipts: `scores/{ref,exl3_4,exl3_3}.tsv(+seg)` and `receipts/{preflight,quant4,quant3,
  score_ref,score_exl3_4,score_exl3_3}.json` from W1.
- existing W1 exl3_4 receipt check: K=4/mul1/head6/embed16, 143 EXL3 modules, 286 scale tensors, trellis count 143.

## 4. Bounded node2 re-gate driver + exact commands (GO required; NOT RUN)

Committed driver: `scripts/run_exl3_w1b.sh` (4 phases; `bash -n` + `--dry-run` verified on node3). Every phase wraps
`node2-run.py --mode bench --allow-loaded --min-avail-gib 80 --max-jobs 4 --timeout <N> -- gpu_gate.py
--gate exl3-w1b --phase <load|greedy|reload|gate> --out /home/ctmar/scratch/house/node2-gpu-gates -- ...`.
No requant, no model download, no full-prod DSV, no live/:8086 mutation; exclusive window restores :8086/lane in its
`finally` and leaves no temp background processes.

Pre-window sync from node3 branch worktree to node2 **new** code dir (does not overwrite W1 `code/`):

```sh
WT=/home/ctmar/work/wt/unbiased-halo/w1b-harness-regate
N2=/home/ctmar/scratch/unbiased-halo/270c54-exl3-quant
ssh node2 "mkdir -p $N2/code_w1b/tools"
scp "$WT/tools/exl3_score.py" "$WT/tools/exl3_quant_pipeline.py" "node2:$N2/code_w1b/tools/"
scp "$WT/scripts/run_exl3_w1b.sh" "node2:$N2/w1b_regate_driver.sh"
```

Exact exclusive-window command (outer `timeout --kill-after=5` outermost; wait for coordinator GO after W2 tears
down):

```sh
ssh node2 'timeout --kill-after=5 1500 python3 /home/ctmar/house/jigs/node2-exclusive-window.py run --tag exl3-w1b --ports 18092 --min-mem-gib 80 --timeout-s 1200 -- bash /home/ctmar/scratch/unbiased-halo/270c54-exl3-quant/w1b_regate_driver.sh'
```

Phase order / expected cost after model load (~2-3 min total, max 18 min watchdog):
1. `load` (<=180s, no weight load): preflight G0/G0b/G0c/env/host guard -> `w1b-results/receipts/preflight_w1b.json`;
   artifact sha256 + base TSV/receipt full-policy integrity check (PASS requires `W1B_LOAD_CHECK PASS`).
2. `greedy` (<=420s): `exl3_score.py greedy` for BF16 ref then exl3_4, 3 fixed prompts x 128 tokens, 2 fresh-load
   repeats each; writes `w1b-results/scores/greedy_{ref,exl3_4}.json` + receipts.
3. `reload` (<=900s, expected ~75s): full fresh-process same-policy score of BF16 ref baseline then exl3_4; writes
   `w1b-results/scores/{ref_reload,exl3_4_reload}.tsv` + receipts.
4. `gate` (<=120s, pure Python): evaluator over W1 base artifacts + new greedy/reload receipts; writes
   `w1b-results/receipts/gate.json`.

Abort/teardown: driver checks `/proc/pressure/memory avg10 > 5` before each phase (exit 97); node2-run wrapper
enforces timeout/mem; window jig restores `unbiased-strata.service` and `lane:node2`; results copied back to node3
`~/scratch/unbiased-halo/w1b-harness-regate/` after the window and `gpu_gate.py --report
/home/ctmar/scratch/house/node2-gpu-gates` captured.

## 5. GO ask

Requesting **orchestrator/coordinator admission** for one bounded node2 exclusive window (`exl3-w1b`, port 18092,
MemAvailable >= 80 GiB, ~2-3 min GPU/reload/greedy phases + load/teardown; no prod DSV, no requant) after W2 kernel
gate completes and cold review is green. **No node2 job was started by this worker.**

## 6. Node3 verification receipts (this branch)

- `python3 tools/test_exl3_quant_pipeline.py -v`: 23/23 PASS (includes new greedy determinism/nonfinite/bounded/
  policy-EOS negctls and reload baseline-calibration/tamper/missing/policy negctls).
- `python3 tools/exl3_quant_pipeline.py selftest`: PASS.
- `bash -n scripts/run_exl3_w1b.sh` + `bash scripts/run_exl3_w1b.sh --dry-run`: 4 phases
  `load,greedy,reload,gate` (`exl3-w1b`) PASS.
- Existing node3 selftests re-run: `tools/test_exl3_bootstrap.py`, `tools/test_exl3_ruler.py` (see report).

## 7. Cold-review rework (commit after 3d47df3f2)

- **P0 fixed:** `scripts/run_exl3_w1b.sh` `LOAD_CMD` embedded Python used single quotes inside the shell
  single-quoted script (bash stripped them -> `NameError` in load phase). Inner Python strings now use double quotes;
  added `test_w1b_driver_embedded_scripts_parse` which verifies `bash -n`, extracts every `*_CMD` block, rejects
  embedded single quotes, `bash -n` parses each embedded command, Python-compiles the embedded LOAD_CMD heredoc, and
  asserts `--dry-run` emits only `load,greedy,reload,gate` with `--gate exl3-w1b`.
- **P2 fixed:** `validate_greedy_pair` now enforces canonical `GREEDY_PROMPTS` for both docs; tampered identical
  non-canonical prompt docs fail parity (negctl added).
- **P3 fixed:** `validate_greedy` requires `repeat_eos_reasons` present (>=2) and identical; gate binds greedy docs
  and reload/base-reload TSVs to receipt output sha256+size with fail-closed tamper negctls.
