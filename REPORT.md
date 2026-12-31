# REPORT — UnbiasedHalo `726569` [w2c-g5-margin-r3] (node3 prep + bench-JSON rework)

Branch: `feat/726569-w2c-g5-margin-r3` off main `1921b6ade`
Worktree: `/home/ctmar/work/wt/unbiased-halo/726569-w2c-g5-margin-r3`
Scratch: `/home/ctmar/scratch/unbiased-halo/726569-w2c-g5-margin-r3`
Scope: **node3 only** — NO node2 GPU/commands, NO weights, NO live/prod change, NO merge/done, no sudo, no agy,
no background waits. Repo has **no `.codegraph/`** → targeted `rg`/reads + node3 devkit compile-only.

**Rework (post node2 NO VERDICT):** node2 window verified the prebuilt, passed kernel-build rc0 and parity rc0
(G1–G4 PASS), and bench stdout printed protocol-v2 PASS ratio 0.8844 (203.3 vs 229.9 GB/s, spreads .015/.007,
T4 3.245), **but the runner returned rc1 `missing_or_invalid_bench_json`**: the 7-rep v2 case object is > the old
fixed `char buf[512]` in `tests/hip/exl3_wave32_bench.cu`, so it truncated mid-string and the JSON was unparseable.
Fix (serialization only; no kernel/measurement behavior change): JSON now built with dynamically sized
`std::string` via `tests/hip/exl3_wave32_bench_json.hpp`; added host regression test
`tests/kernels/exl3_wave32_bench_json_test.cpp` compiled/run by `tools/test_exl3_wave32_node2_prereg.py`, which
asserts `json.loads` on the exact 7-rep writer output (>512 B, 7 samples) and `evaluate_bench` PASS. Node3 devkit
rebuild: parity/device.s/fatbin hashes unchanged (kernel untouched), bench hash now `9393fbed…`; new commit keeps
old commit ancestry. No node2 GPU/perf claim here.

**Class-level receipt integrity audit/fixes (second rework):**
- Root cause: one fixed `char buf[512]` in bench case JSON truncated the 7-rep object; class audit found sibling
  truncation in the runner (`stdout_tail`/`stderr_tail`/`diag_tail`/`log_tail`/report stderr `[-N:]`) and silent
  JSON parse failure paths (`json.loads` caught -> None/placeholder) in `internal_microbench`/`internal_kernel_build`
  and outer receipt parsing.
- Fixes: `tools/exl3_wave32_node2_prereg.py` now stores full outputs (no slicing), writes all receipts through
  `write_json_receipt` (`allow_nan=False`, pre-write parse, readback equality), parses every receipt via
  `parse_receipt_text`/`parse_receipt_file` with explicit `invalid-receipt:missing|short|truncated|json|not-object`
  defects, validates required fields for bench/gpu_gate/phase receipts, distinguishes `receipt-defect` from
  `gate-fail` in phase and top-level pass record (`verdict`, `failure_class`, `receipt_defects`, exit 4 for
  receipt-defect), and adds `validate_max_rel_receipt` falsy-zero safe (0.0 pass, >threshold gate-fail,
  None/missing receipt-defect). `tools/exl3_wave32_parity.py` validates its host parity JSON receipt loudly.
- Sibling audit: `tests/hip/exl3_wave32_bench.cu` uses dynamic `exl3_wave32_bench_json.hpp` (no fixed char
  buffers); `tests/kernels/exl3_wave32_parity.cpp` uses direct `fprintf` (no buffer); `tools/exl3_wave32_parity.py`
  full capture/no slice; `~/house/jigs/gpu_gate.py` uses full `json.dump` (no fixed buffer/truncation); no
  `gpu_pass.py`/`gpu_pipeline.py`/prevalidation jig exists on node3.
- Prevalidation: `tools/exl3_wave32_prevalidate.py` added and run — full receipt round-trip (synthetic 7-rep
  bench receipt emitted -> parsed back -> every required field + complete JSON), falsy-zero max_rel/zero-PSI
  checks, truncated/short/invalid/missing-file/missing-field/verdict negctls; writes script-sha256-keyed
  prevalidation receipt and parses it back. Receipt saved under
  `~/scratch/unbiased-halo/726569-w2c-g5-margin-r3/prevalidation/<script_sha256>.json` (and
  `~/house/receipts/prevalidation/<script_sha256>.json`).

## 1. Context and RO/asm gap analysis (aabe48 `8efbcc090` vs main)

Node2 handoff: aabe48 (pipelined xhat LDS staging + K4 T1 `TX=1` + register FP32 accumulators) passed parity/kernel
build but **G5 failed at T=1 large 188.5 vs stream 228.4 GB/s = ratio 0.8255 / median per-rep 0.8260**, spreads
0.008/0.006 (stable <0.05); gate is 0.85 unrelaxed, so the gap is ~3% (~+6 GB/s, ~10 us on the ~356 us GEMV loop).
c48f90 `292b159a5` was worse at 0.653 (root-caused in `docs/EXL3_WAVE32_KERNEL.md` §4b: direct per-slice xhat
global loads blew up loads/VGPR).

RO inputs: archived `aabe48` prebuilt `exl3_wave32_device.s` and `ro/main.s`/`ro/c48f90.s`, plus fresh node3 devkit
compiles of candidate variants in scratch `ro/` (`cand.s`, `cand.log`). K=4 cb=2 `TX=1` GEMV kernel comparison:

| K4 cb2 TX1 | main W2c v2 `<4,2>` | aabe48 `<4,2,1>` | r3 `<4,2,1>` |
|---|---|---|---|
| VGPR / LDS | 42 / 12288 B | 37 / 12288 B | **41** / 12288 B |
| static instructions | 1410 | 1029 | **1006** |
| chunk loop body instr | — | 513 | **447 (-12.9%)** |
| `v_add_nc_u32_e32` loop | 68 static | 64 (2/pair) | **32 (1/pair)** |
| `v_and_b32_e32` loop | 50 static | 48 | **16** |
| `s_waitcnt` / barriers static | 53 / 1 | 31 / 2 | 31 / 2 |
| slice trellis `global_load_b32` | 8 upfront/chunk | 8 upfront/chunk | 8 per slice, 1 chunk ahead |

Exact gap findings and candidate:
1. **CB=2 packed-index decode (exact integer):** each byte sum `mul1_bytesum_dev` is in `[0,1020]` (<0x400), so
   `(lo | (hi << 16)) + 0x64006400u` is bit-identical to `(0x6400+lo) | ((0x6400+hi)<<16)`. The compiler had emitted
   two 32-bit adds + masks per decoded pair; the packed form emits one add per pair. Loop body loses 32 `v_add_nc`
   and 32 `v_and_b32` per chunk (`64/48 -> 32/16`).
2. **TX=1 K=4 per-slice one-chunk-ahead trellis prefetch + hoisted chunk pointer:** each slice consumes `wpre[s]`
   then immediately `__ldg`s the next chunk's slice word into the same register; `k4_base += 8*slice_stride`
   replaces a per-chunk 64-bit multiply. Final-iteration pointer clamps to the current chunk so the prefetch is
   unconditional (no per-slice branches); redundant last-chunk reads are unused. All 8 next-chunk loads are in
   flight during the current decode and complete at the compiler's pre-`__syncthreads` `vmcnt(0)` fence, so load
   latency overlaps decode rather than stalling after the barrier. Load timing only; trellis words identical.
3. aabe48's pipelined xhat LDS double-buffer, TX=1 specialization, register FP32 chunk accumulators and zero-code
   slice fence are retained; TX=0/other K paths keep aabe48 behavior (CB2 decode also gets the exact packed add).

Bit-exactness argument: packed add has no carry between halves by the 1020 byte-sum bound; prefetch/pointer hoist
changes only load issue timing; lane states, FP16x2 `__hfma2` accumulation, chunk widening, xor reductions,
`choose_splits`, deterministic split-order reduction, and T=4==T=1 bitwise contract are unchanged. No thresholds or
API changed. **No node2 perf claim:** the ~3% gap may still not be fully closed; if the node2 window misses 0.85,
close negative with full data — do not relax.

## 2. Node3 devkit compile-only / fatbin gate (no GPU)

`node3-rocm-devkit/node3-build.sh exl3-kernel "$PWD" <scratch>/prebuilt 4` (TheRock 7.14.1 gfx1151, bounded
MemoryMax=16G nice -n 19):
- **53/53** wave32 `wave32_(gemv|reconstruct)` kernels: `wave32=true`, **max VGPR 53** (K7 cb0/1/2),
  K4CB2 TX1 **41 VGPR**, K4CB2 TX0 44 VGPR, **0 VGPR/SGPR spills**, **ScratchSize 0**, no dynamic stack,
  **LDS 12288 B**; `fatbin_triage` `spill_bound=[]`, `near_cliff=[]`.
- Frozen prebuilt digests in `PREREG-node2.md` §2 and embedded in `tools/exl3_wave32_node2_prereg.py::PREBUILT_EXPECTED`:
  parity `d557e041…`, bench `9393fbed…`, device.s `3b178997…`, fatbin `908f7246…` (rework: only bench changed).

## 3. Verification evidence (node3, raw outputs)

| Check | Command | Result |
|---|---|---|
| Host parity + negctls (full rows, pack hook, half-step, bootstrap golden, xhat hook model) | `python3 tools/exl3_wave32_parity.py --json <scratch>/checks/host_parity.json` | rc=0, `HOST PARITY OK` |
| ASAN/UBSAN parity build + run | `g++ -O1 -g -std=c++17 -ffp-contract=off -fsanitize=address,undefined -fno-omit-frame-pointer -I include -I tests/kernels tests/kernels/exl3_wave32_parity.cpp` | build rc=0, run rc=0, `HOST PARITY OK`, no sanitizer report |
| Switch ceiling | `python3 tools/check_switches.py .` | rc=0, `PASS: 852 registered switches == 852 literal env reads, ceiling 852` |
| Doc citations | `python3 tools/check_doc_citations.py "$PWD"` | rc=0, `PASS: 42 symbol anchors resolve, from 90 citations in 11 files` |
| Prereg unit tests incl. 7-rep bench-JSON writer, receipt integrity/fail-closed/falsy-zero/verdict tests | `python3 -m unittest tools/test_exl3_wave32_node2_prereg.py` | rc=0, 22 tests OK |
| Prereg dry-run (prebuilt plan) | `python3 tools/exl3_wave32_node2_prereg.py --dry-run --stage all --prebuilt-dir /tmp/exl3_w32_prebuilt --work /tmp/exl3_w32_node2` | rc=0, 3 wrapped phases |
| Node3 devkit compile-only + fatbin | `node3-build.sh exl3-kernel "$PWD" <scratch>/prebuilt 4` | rc=0, 53/53, max VGPR 53, 0 spills, wave32, ScratchSize 0 |

Logs in scratch `checks/`, `asan/`, `prebuilt/build.log`, `ro/`.

## 4. Firewall / handoff

- **No node2 execution:** zero perf claims for r3. Main W2c v2/aabe48 node2 records above are handoff context only.
- Sibling-audit/prevalidation evidence: `python3 tools/exl3_wave32_prevalidate.py --prebuilt-dir <scratch>/prebuilt`
  → rc=0 `PREVALIDATION OK`, all checks true (selftest_unit, host_parity, check_switches, doc_citations, dry_run,
  prebuilt_manifest, synthetic_roundtrip, falsy_zero, negctl), receipt parsed back complete, full receipt bytes
  >26 KB (no truncation).
- No merge/done; branch `feat/726569-w2c-g5-margin-r3` is review-ready. Files changed/added:
  `src/kernels/exl3_wave32.cu`, `tests/hip/exl3_wave32_bench.cu` (v2 protocol ported from aabe48 review line),
  `tools/exl3_wave32_node2_prereg.py` (v2 evaluator + prebuilt manifest for r3), `tools/test_exl3_wave32_node2_prereg.py`,
  `docs/EXL3_WAVE32_KERNEL.md`, `PREREG-node2.md`, `REPORT.md`.
- Next actionable step: cold review, then orchestrator-scheduled node2 exclusive window (`:8086` unloaded) with a
  GO id syncing frozen prebuilt + runner per `PREREG-node2.md` §3–§4 (GPU-exclusive bench, ~1 min GPU phase, no
  node2 compile); if G5 misses 0.85, close negative with full medians/spreads/receipts.
