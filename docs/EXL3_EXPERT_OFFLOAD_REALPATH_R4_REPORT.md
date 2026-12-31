# EXL3 Expert Offload Realpath R4 — Negative Baseline Report (77d788)

Status: **measured negative baseline** (gate-runner FAIL on frozen perf criterion; no code merged).
Source: card `77d788` branch `feat/77d788-expert-offload-realpath-bench-r4` @ `03a26c202` (preserved, default-off; not merged).
Gate: `77d788-20261231T124243Z` BUILD PASS 84.37s admission_ready=true; MEASURE FAIL 52.3s (isolation/GPU floor/parity/planted/binaries all OK; frozen PREREG criterion "cache/prefetch not slower than staged" failed).

## Finding
On the real on-hand W1 `lfm3_q4.exl3pack` fixture, async layer-prefetch/H2D-overlap and cache arms do **not** improve prefill over staged streaming; the measured prefill deltas are within 0.04% and slightly slower. Decode improves modestly, but prefill is the criterion gate.

## Numbers (same frozen gate, no threshold changes)
| Arm | Prefill tok/s | Ratio vs staged | Decode tok/s | Ratio vs staged |
|---|---:|---:|---:|---:|
| staged | 200.990257388 | 1.0000 | 101.8556 | 1.0000 |
| cache | 200.911421617 | 0.999607763 | 104.6794 | 1.02772 |
| prefetch | 200.922598369 | 0.999663372 | 104.7671 | 1.02858 |

H2D resident/cached = 25,264,128 B; staged = 4,850,712,576 B. Setup 50.7273s, 32 threads.
Parity/planted: 10/10 planted negctls rc1, parity PASS, binaries verify OK, isolation measure-only GPU mean 96.7% active 0.98.

## Disposition
Measured negative result, not a defect to tune. Keep code only if zero-cost/default-off; otherwise drop. No perf claim for cache/prefetch prefill; card closed as negative baseline with branch preserved. Follow the `45513a` pattern: record numbers in roadmap and taskq; do not relax PREREG thresholds.
