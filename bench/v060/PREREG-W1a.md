# PREREG-W1a — Window W1a pre-registration (binding, frozen BEFORE data)

Card: v0.6.0-W1a (orchestrator-run window via bg-detach + node2-exclusive-window; NEVER a worker session).
Authority: red-team review 2026-12-27 (`~/scratch/halo-mining/cold-review-20261227/REDTEAM-COLD-REVIEW.md`) M8/M10/M11/M12/M13/M14/M34; adjudicated-accepted by orchestrator pi-orch-node2.
This file is committed BEFORE the window runs. Any change after data exists = new pre-reg + the old run is labeled exploratory.

## 1. Arm identity (M14) — refuse to bench on mismatch
| arm | parent SHA | llama.cpp pin | binary sha256 (first 20) |
|---|---|---|---|
| HEAD frontend | b446e65b8 | 7b97450 | `6332127cd992790528a0` unbiased-strata |
| HEAD engine | b446e65b8 | 7b97450 | `6bc7ed730535e03f7c51` strata / `9cdd42bf742c3b0e7aaf` strata-poly |
| v0.4.8 frontend | 1c174db8f | efe5af6c2 | `517d731b3b014da3398c` unbiased-strata |
| v0.4.8 engine | 1c174db8f | efe5af6c2 | `ace9b92a88c9ece5f7be` strata / `9dd60b2d0a8d2a100801` strata-poly |

Paths: node2 `~/scratch/w1-arms/{head-b446e65,v048-1c174db8}/`. All re-hashed at window start; T=0 canary (3 fixed prompts, greedy, 96 tok) vs CURRENT PROD binary before any bench cell; canary mismatch on an arm = arm excluded (reported), not silently benched.
**NONCOMPARABLE**: node3 substitute-ggml arms (`w1-arm-manifest.json`, HEAD built with ggml e07415d62 ≠ pin) are labeled NONCOMPARABLE and may not feed any gate.
ROCm-10.2 arm: REMOVED from W1a (no prefix on node2; card 649067 restored as standalone prefix-build card). DSpark/ik2 arm: moved to W1c.

## 2. Instrument identity (single canonical path, refuse-on-mismatch)
- burst runner: node1 `~/work/UnbiasedHalo/deliverables/harness-v2/run_burst2.py` sha256 `3ac5b4311cdd28244c4f9ea5c2cb1c1`
- analyzer: same dir `analyze.py` sha256 `08531598d260a82bb0cab9b30a6a428`
Other copies (`bench/v060` kit at fa4dd70, `5d0269-v060-prep/run_burst.py`, node1 inbox) are NOT used for W1a verdicts.

## 3. Primary metric and statistics (M11/E13/L2)
- **PRIMARY: tokens/s per prompt, paired vs reference arm** (per-prompt geometric mean over ≥6 randomized Latin-square rounds).
- Secondary decomposition: tokens-per-window (a) and ms-per-window reported SEPARATELY; tok/s gates, decomposition explains. Acceptance is NEVER gated as an absolute constant (0.693 is retired as gate constant per M13; the in-window prod-baseline arm is the null).
- CI: 95% bootstrap on paired per-prompt ratios, ≥2000 resamples. Claim directions require CI lower bound > 0 (or TOST below).
- **R1 (HEAD vs v0.4.8) closes only by TOST equivalence: upper CI bound of Δtok/s% < +3% AND lower bound > −3%** on clean slots. Non-equivalence ⇒ R1 stays OPEN (no "closed analytically").

## 4. Clean-slot rule — FIXED NOW, before viewing any outcome
A round-slot is excluded iff ANY of (rule from harness-v2, thresholds frozen here):
(a) PSI delta > 0.2 between slot start/end; (b) foreign GPU/compute process present during slot; (c) ready_s > 1.2× median ready_s across the window; (d) decode_tps of any request in slot outside [median−15%, median+15%] for that arm-corpus cell.
Exclusions are reported per cell with reason; analyzer flags, analyzer drops; hand-editing results is forbidden.

## 5. Corpus
Current frozen kit: 12 prompts + 40k filler (`harness2.json`). DECLARED GAP (M12): kit lacks 64/100/140k REAL agentic tool-call replays with prefix reuse; W1a conclusions are therefore bounded to ≤40k context plus ONE live-shaped probe: the 108k agent-replay prompt (from a redacted session export, kept in scratch, never committed). Corpus upgrade is a hard prerequisite for W1b screens and any T2-E claim.

## 6. Cells (budget ≤ 90 min wall, inclusive of swaps)
| cell | content | decision rule |
|---|---|---|
| A | prod-baseline identity + T=0 canary + per-window telemetry {accepted-by-source (MTP/suffix/lookup), window T, ms} on prod config | telemetry feeds T1-A oracle (offline; oracle a<2.7 ⇒ T1-A killed before any prototype) |
| B | HEAD vs v0.4.8 paired tok/s, R1 TOST | §3 |
| C | T0-B bandwidth microbench: read-only HIP kernel, 64 GiB, 3 patterns (contiguous / 2MiB-strided expert-like / random 64KiB) | BW_eff_max replaces datasheet in roofline.yaml; report vs 256/210 |
| D | T0-C gufo decomposition: same 64k prompt, gufo vs strata, T=0 and T=1, per-window accepted tokens + verify ms + rocprofv3 bytes | gap attributed to argmax{a_eff, bytes/window, BW_eff, t_host}; output ranked list that re-sorts Tier 1 |
| E | rocprofv3 bytes census QFN: dense-GEMV vs routed-experts vs attention/KV share of bytes/window | T1-C GO iff dense share ≥ 15%; else KILL T1-C |
| F | host-submit gap (e64709 profiler, default-OFF) on the 108k probe | T2-D gate: host_submit_us/step_wall_us CI lower bound ≥ 5% else hipGraph decode CLOSED for v0.6.0 (receipt = this 108k run, not the old 16k PM4 cell) |
| G | VERIFY_TRACE on/off ABBA + expert-cache hit-rate over window traffic | VERIFY_TRACE cost ≥ 0.5% or CI includes 0-side loss ⇒ flag prod removal; expert-cache ~0 hits ⇒ +24 GiB reclaim feeds T1-B residency proof |

## 7. Window hygiene (M34 + fleet gates)
Drain = taskq lane:node2 empty AND no `reconciler.*`-owned session on ANY lane hitting node2:8086 (incl. lane:any workers on node3) for ≥2 ticks AND `/slots` idle ×2. Pre-window gates: MemAvailable ≥ 1536 MiB and vmstat si+so ≤ 5 MB/s sampled 60 s (node1 parity-window restart scheduled FIRST to clear its 1.8 GiB stale swap and validate v0.11 parity — no interaction with node2 window). Engine restart discipline: max 1 restart/30 min, 3× 5 s HTTP probes on :8086 before any restart decision.
Receipts → `~/scratch/halo-mining/w1a-<utc>/` (summary.json + results.jsonl + profiler csv + window log), card note carries sha256 of summary.json.

## 8. Reporting rules
gufo (and any best-known competitor) appears in every W1a receipt table with its comparability tag printed (M24). No summed-stack claims (§7.3 of review). UNRESOLVED label where IQR/median > 1%. T labels: `loop=N` for adapter passes, `temp=` for sampling — never bare `T=`.
