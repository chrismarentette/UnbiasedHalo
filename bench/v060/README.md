# v0.6.0 bench prep kit (card 5d0269, for c8f071)

CPU-only staged prep so the future exclusive GPU window runs nothing but the burst.

## Files
- `harness.json` — FROZEN config (arms, ABBA design, workload, server args, model pins). Do not edit between prep and window; `manifest.sha256` pins it.
- `run_burst.py` — single sequential runner. `--preflight` = CPU-only checks (files, binaries, worktree SHAs, manifest). `--go --out DIR` = the burst (GPU; refuses without `--go`). `--start-round N` resumes at even-round boundaries.
- `burst_driver.sh` — pre-baked one-shot for the window:
  `python3 ~/house/jigs/node2-exclusive-window.py run --tag v060-abba -- ~/scratch/halo-mining/5d0269-v060-prep/burst_driver.sh`
- `gen_manifest.sh` — regenerates `manifest.sha256` (kit files + 10 arm binaries + model inputs).
- `build_all.sh` — the CPU prep builds (already run; kept for reproducibility).

## Arms (isolated detached worktrees, zero commits)
`/home/ctmar/work/wt/UnbiasedHalo/bench-5d0269-{v0.4.6,v0.4.8,v0.4.10,v0.5.1,HEAD}`
Engine: `build-hip-q4/bin/strata` (make q4-hip, gfx1151). Frontend: `build-frontend/bin/unbiased-strata` (make frontend, CPU).

## Design
4 rounds x 5 arms = 20 launches; even rounds A→E, odd rounds E→A (equal slot balance).
95% two-sided Student-t CIs on per-round medians; paired delta vs reference arm v0.5.1.

## Window procedure (operator/grunt)
1. `python3 run_burst.py --preflight` must print `PREFLIGHT OK` (verifies manifest pins).
2. Drain -> burst -> restore via the exclusive-window jig (burst_driver.sh above).
3. Summary lands in `OUT/summary.json`, raw rows `OUT/results.jsonl`, per-launch logs `OUT/logs/`.
