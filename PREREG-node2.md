# FROZEN PREREG-node2 — UnbiasedHalo `726569` [w2c-g5-margin-r3]

Status: **frozen node3 prep; NOT RUN on node2. Requires an orchestrator-approved node2 exclusive window + GO id.**
Branch `feat/726569-w2c-g5-margin-r3` off main `1921b6ade`; worktree
`/home/ctmar/work/wt/unbiased-halo/726569-w2c-g5-margin-r3`; node3 scratch
`/home/ctmar/scratch/unbiased-halo/726569-w2c-g5-margin-r3`. No `.codegraph/` in this repo (targeted `rg`/reads
flagged). This card did NO node2 GPU/commands, NO weight downloads, NO live/prod change, NO merge/done.

Prior node2 context driving this margin prep: main W2c v2 PASS4A missed G5 at 0.8304/0.8273; c48f90 `292b159a5`
missed at 0.653; aabe48 `8efbcc090` missed at **T1 large 188.5 vs stream 228.4 GB/s = 0.8255 / med-rep 0.8260**
(spreads 0.008/0.006, stable <0.05). The frozen gate stays **0.85, NEVER relaxed**.

## 1. Frozen source identity (node3 branch)

| File | sha256 |
|---|---|
| `src/kernels/exl3_wave32.cu` | `2e97f7491f522c6c9f140297ce9772d38df2d7c28acd792cbfd1d09418ac4511` |
| `include/strata/kernels/exl3_wave32.hpp` | `eed73e805f195d18d23b214ec63785aa8269af114ab9f67a9d639a4b66c40cb8` |
| `tests/hip/exl3_wave32_bench.cu` | `4b6e16ad16b60227b65cbdad19d66227e27949d139535c9e808f634d2b02133f` |
| `tests/hip/exl3_wave32_bench_json.hpp` | `51fab1e685280d89591b481e572ea3a754ab700308dc56cf2f6dfc4e8b8a21c5` |
| `tests/hip/exl3_wave32_parity.cu` | `9d9db1c7f6618e5f543d717a55312aa79426aba3908b548d391419c871f0c858` |
| `tools/exl3_wave32_node2_prereg.py` | `85ca28a07f47a7212f9aa3dc776d6a7632ec902c535079efca33f28f62467200` |
| `tools/exl3_wave32_parity.py` | `0728fcf0eeea05d1ac1c6dff4d593db8eaeab6790a633b9922a22d070e694841` |
| `tools/exl3_wave32_prevalidate.py` | `06d968e7ec9f1fe79f40ca36bd7b7025d0e7c4cc8a6e9dfa7ca156aad7dd7d4f` |
| `tools/test_exl3_wave32_node2_prereg.py` | `e40ad4bb1512380902a10881bd0af1b21273b1434fef64d27334ee7b99bae8f0` |

Candidate vs main `1921b6ade` (W2c v2) and vs aabe48 `8efbcc090`: bit-preserving only —
1. **CB=2 packed-index decode**: each byte sum is in `[0,1020]` (`<0x400`), so
   `(lo | (hi<<16)) + 0x64006400u` is bit-identical to `(0x6400+lo) | ((0x6400+hi)<<16)` and emits one 32-bit add
   per decoded pair instead of two adds + masks (32 fewer adds and 32 fewer masks per 128-input chunk; exact integer
   equivalence).
2. **aabe48 pipelined xhat LDS staging** retained: next chunk's 128-half row loaded into registers during current
   decode and stored into the opposite LDS parity before the barrier; same coalesced b64 copy / scalar misaligned
   fallback / double buffer.
3. **K=4 T=1 (`TX=1`) specialization** retained: `TX=1` dispatched only when `a.T==1`, register FP32 chunk
   accumulators, zero-code slice fence; `TX=0` keeps runtime T=2..4/non-K4 path.
4. **TX=1 K=4 per-slice one-chunk-ahead trellis prefetch + hoisted chunk pointer**: the 8 slice `__ldg`s for the
   next chunk are issued into the same `wpre[]` registers as each current slice consumes its word, with
   `k4_base += 8*slice_stride` instead of a per-chunk 64-bit multiply; final-iteration prefetch clamps to the
   current chunk (unconditional, no per-slice branch, redundant reads unused). Load timing only.

Decode values, lane states, FP16x2 `__hfma2` accumulation order, chunk widening, xor reductions, `choose_splits`,
deterministic split-order reduction and the T=4==T=1 bitwise contract are unchanged; no API/threshold/gate change.
**Bench JSON writer + receipt-integrity rework (post node2 NO VERDICT):** the node2 runner returned rc1
`missing_or_invalid_bench_json` because the v2 7-rep case object exceeded the old fixed `char buf[512]` in
`tests/hip/exl3_wave32_bench.cu` and truncated mid-string (kernel-build/parity passed and bench stdout printed v2
PASS ratio 0.8844, but no gate verdict could be recorded). The bench now formats all JSON via the dynamic
`std::string` writer in `tests/hip/exl3_wave32_bench_json.hpp`; **no kernel or measurement behavior changed**
(and parity/device.s/fatbin prebuilt hashes are unchanged; only the bench binary hash changed). A host-only
regression test (`tests/kernels/exl3_wave32_bench_json_test.cpp`, run by
`tools/test_exl3_wave32_node2_prereg.py`) compiles the exact header writer, asserts `json.loads` on the 7-rep
output (`>512` bytes, 7 samples) and asserts `evaluate_bench` PASS.

**Class-level receipt integrity audit/fixes:** all truncating `[-N:]` tail slices were removed from
`tools/exl3_wave32_node2_prereg.py` (build/parity/bench stdout+stderr, assembly diag, monitor log, gpu_gate
report) and full outputs are stored; all receipt writes go through `write_json_receipt` (`allow_nan=False`,
pre-write parse, readback equality) and `write_phase_json`; `parse_receipt_text`/`parse_receipt_file` fail loudly
on `invalid-receipt:missing|short|truncated|json|not-object`; `validate_required_fields`,
`validate_gpu_gate_receipt`, `validate_phase_receipt`, `evaluate_bench` (receipt-defect vs gate-fail), and
`validate_max_rel_receipt` (falsy-zero: 0.0 passes, >threshold fails, None/missing is receipt-defect) are
fail-closed. Pass record carries `verdict`/`failure_class` (`receipt-defect` distinct from `gate-fail`,
exit code 4 for receipt-defect) and `receipt_defects`. `tools/exl3_wave32_parity.py` also validates its host
parity JSON receipt loudly. New `tools/exl3_wave32_prevalidate.py` runs selftest/host parity/switches/docs/
dry-run/prebuilt manifest + synthetic full-receipt round-trip (emits full 7-rep receipt, parses it back, asserts
complete JSON + every required field), falsy-zero checks and truncated/short/invalid/missing/missing-field
negctls, saves a prevalidation receipt (script sha256-keyed), and parses that receipt back before writing.
Audit note: `~/house/jigs/gpu_gate.py` has no fixed-buffer/truncating JSON formatter (full `json.dump`); no
`gpu_pass.py`/`gpu_pipeline.py`/prevalidation jig exists on node3.

## 2. Frozen node3-compiled artifacts (prebuilt; node2 verifies hashes, no node2 compile)

Built with node3 ROCm devkit TheRock 7.14.1 gfx1151 (`node3-rocm-devkit/node3-build.sh exl3-kernel`, compile-only,
no GPU) into `/home/ctmar/scratch/unbiased-halo/726569-w2c-g5-margin-r3/prebuilt/`. These digests are embedded in
`tools/exl3_wave32_node2_prereg.py::PREBUILT_EXPECTED`; the runner fails closed on any missing/mismatched byte.

| Artifact | sha256 | Notes |
|---|---|---|
| `exl3_wave32_parity` | `d557e0418e646fe8e2579a8573e6f8713c9522ec2869ce3b970367d011d7d4b0` | 53/53 wave32 kernels: max VGPR 53, 0 VGPR/SGPR spills, ScratchSize 0, wave32=true, no dynamic stack; K4CB2 TX1 41 VGPR; LDS 12288 B |
| `exl3_wave32_bench` | `9393fbedee9e44177d0088a3604b9b7d584fb337a2201d5793e0e0fa7db396dc` | protocol v2 `v2-paired-median` (7 reps, 30/30 iters, 4096 B aligned, fixed seed); dynamic JSON writer (7-rep output parseable) |
| `exl3_wave32_device.s` | `3b178997c27d0c05f953555150700e81d500dd487e0de3ac644d54da49bcfe35` | assembly resource receipt (ScratchSize 0, VGPR<=53, K4CB2 TX1 1006 static instr) |
| `fatbin_wave32.json` | `908f7246cd2aae7549317892842735589f36a41efae26edeb416579ae6492e18` | `fatbin_triage.py` receipt over real `.hip_fatbin` (`spill_bound=[]`, `near_cliff=[]`) |
| `BUILD_RECEIPT` | metadata only (not hash-frozen) | must contain `kit=TheRock-7.14.1` + `source_rev=`; source bound by §1 file sha256 |

After this branch commit, the prebuilt dir is rebuilt from the clean committed tree (expected 4 binary/assembly/
fatbin digests above unchanged at this checkout path); `BUILD_RECEIPT` then records the branch commit. If any frozen
digest differs, STOP and rebuild/update before any node2 window; never run an unverified binary.

## 3. Pre-window sync (orchestrator handles; not performed by this prep card)

```sh
WT=/home/ctmar/work/wt/unbiased-halo/726569-w2c-g5-margin-r3
PRE=/home/ctmar/scratch/unbiased-halo/726569-w2c-g5-margin-r3/prebuilt
N2=/home/ctmar/scratch/unbiased-halo/726569-w2c-g5-margin-r3
ssh node2 "mkdir -p $N2/code/tools $N2/prebuilt"
scp "$WT/tools/exl3_wave32_node2_prereg.py" "node2:$N2/code/tools/"
scp "$PRE/exl3_wave32_parity" "$PRE/exl3_wave32_bench" "$PRE/exl3_wave32_device.s" \
    "$PRE/fatbin_wave32.json" "$PRE/BUILD_RECEIPT" "$PRE/SHA256SUMS" "node2:$N2/prebuilt/"
```

Optional independent node2 hash check before the window:
`ssh node2 'cd <N2>/prebuilt && sha256sum -c SHA256SUMS'` (must match §2; runner re-verifies regardless).

## 4. Exact node2 exclusive-window command (GO required; placeholder `<GO-id>`)

Outer `timeout --kill-after=5 1800` is outermost. The runner requires node2 hostname, `--window-ack <GO-id>`,
`~/house/jigs/node2-run.py`, `~/house/jigs/gpu_gate.py`, and refuses non-node2 hosts. It does not stop/start any
service or model; only runs the prebuilt parity + bench binaries inside wrapped phases.

```sh
ssh node2 'timeout --kill-after=5 1800 env LD_LIBRARY_PATH=/home/ctmar/rocm/install/lib:/home/ctmar/rocm/install/lib/rocm_sysdeps/lib:/home/ctmar/rocm/install/lib/llvm/lib:$LD_LIBRARY_PATH python3 /home/ctmar/scratch/unbiased-halo/726569-w2c-g5-margin-r3/code/tools/exl3_wave32_node2_prereg.py --root /home/ctmar/scratch/unbiased-halo/726569-w2c-g5-margin-r3/code --prebuilt-dir /home/ctmar/scratch/unbiased-halo/726569-w2c-g5-margin-r3/prebuilt --window-ack <GO-id> --stage all --work /tmp/exl3_w32_node2 --json /home/ctmar/scratch/unbiased-halo/726569-w2c-g5-margin-r3/exl3-w2--726569-prereg-report.json'
```

Pre-validation (node3, no compile/GPU) that prints the exact wrapper plan:
`python3 tools/exl3_wave32_node2_prereg.py --dry-run --stage all --prebuilt-dir /tmp/exl3_w32_prebuilt --work /tmp/exl3_w32_node2`
(`tools/exl3_wave32_parity.py` host parity + ASAN/UBSAN, `tools/test_exl3_wave32_node2_prereg.py`, prebuilt hash gate,
`tools/check_switches.py .`, `tools/check_doc_citations.py "$PWD"` all PASS; see REPORT.md §3).

## 5. Phases, wrapper instrumentation, and gates

Every phase is wrapped as:
`python3 ~/house/jigs/node2-run.py --mode build|bench --max-jobs 4 --timeout 900 -- python3 ~/house/jigs/gpu_gate.py --gate exl3-w2 --phase <phase> --out ~/scratch/house/node2-gpu-gates -- env EXL3_W32_WRAPPED=1 python3 <code>/tools/exl3_wave32_node2_prereg.py --internal-phase <phase> --root <code> --work /tmp/exl3_w32_node2 --rocm /home/ctmar/rocm/install --hipcc hipcc --timeout 870 --window-ack <GO-id> --phase-json /tmp/exl3_w32_node2/phase_<phase>.json --prebuilt-dir <N2>/prebuilt`

Phases in order (fail-fast; runner requires gpu_gate receipt `exit_code==0`, `samples_n>=1`, non-null
MemAvailable/PSI, PSI<=5, MemAvailable>=2 GiB, no ABORT/NO_GPU flags, and phase JSON `ok`):

1. **kernel-build** (`--mode build`): verify frozen prebuilt manifest (§2/§3) + `fatbin_wave32.json` gate +
   `exl3_wave32_device.s` resource gate (VGPR<=64, 0 VGPR/SGPR spills, ScratchSize 0, wave32=true, no dynamic
   stack); fail-closed on missing/unparsed/tampered. No node2 compile.
2. **parity** (`--mode bench`): run prebuilt `exl3_wave32_parity` — G1 K=1..8 + rectangular/cb0/1/2 dev-vs-model
   <=1e-3 and dev-vs-ref <=5e-3; G2 **T=4 runtime == T=1 specialized bitwise per token** (validates TX=1 path);
   G3 reconstruct hook exact bits; G4 negctls svh*2 >0.1, trellis corrupt >1e-3, invalid shape/k2/T rejected.
3. **microbench** (`--mode bench`): run prebuilt `exl3_wave32_bench --json /tmp/exl3_w32_node2/bench.json --iters
   30 --stream-iters 30 --reps 7`; runner `evaluate_bench` fail-closed requires protocol `v2-paired-median`,
   frozen threshold 0.85, max_spread <=0.05, reps>=5, iters>=20, stream_iters>=20, alignment 4096,
   **T=1 large median(gbs) >= 0.85 * median(stream_gbs) AND median per-rep ratio >= 0.85**, per-kernel spread
   <=0.05, gate case ok/stable/aligned/7 samples. Threshold is NEVER relaxed.

## 6. Measurement protocol (frozen, `v2-paired-median`)

- Same trellis buffer for GEMV and stream read, size/seed fixed (`seed = 0x9e3779b97f4a7c15 ^ words`), every
  device buffer 4096-byte aligned, aligned residue recorded in JSON.
- 5 warmup launches per kernel per case, then R=7 independent paired reps; per rep 30 GEMV `launch_wave32_gemv`
  calls vs 30 stream-read kernel launches with CUDA events, device sync between samples; order alternates
  GEMV→stream (even reps) / stream→GEMV (odd reps).
- Report median gbs, median stream gbs, ratio-of-medians, median of per-rep ratios, spreads, and all per-rep
  samples in JSON. Gate on medians + spread <=5% (UNSTABLE fails closed). If UNSTABLE occurs, orchestration may
  rerun the **same frozen binary** once inside the same approved window/GO; both runs recorded; threshold stays
  0.85. No post-hoc threshold/sample-filter relaxation.

## 7. Safety, receipts, teardown

- **Window:** only after orchestrator GO with node2 `:8086` unloaded (node2-run default require-unloaded /
  min-avail checks); do not co-schedule heavy work.
- **PSI/memory:** preflight aborts if `/proc/pressure/memory` avg10 > 5.0 or MemAvailable < 2.0 GiB; a monitor
  thread samples every 0.5 s during each phase and kills the phase process group (SIGTERM→2 s→SIGKILL) on the
  same thresholds or timeout.
- **Footprint:** prebuilt parity small; bench large buffer 64 MiB trellis + small scales/activations/y/partial
  (~70 MB GPU + host vectors), expected <1 min total phase runtime; well within node2 headroom.
- **Receipts:** frozen manifest eval, `fatbin_wave32.json`, `bench.json`, per-phase JSON, gpu_gate receipts, GPU
  gate report table, and final `--json` report under `/home/ctmar/scratch/house/node2-gpu-gates` and
  `<N2>/exl3-w2--726569-prereg-report.json`.
- **Teardown:** runner removes `/tmp/exl3_w32_node2` at exit unless `--keep-work`; no background processes; no
  service/model mutation. Prebuilt `<N2>/prebuilt` and `<N2>/code` stay under scratch for audit.
- **On any failure (G0–G4 or G5):** stop and report the full medians/spreads/per-rep data + receipts on taskq; do
  NOT merge, do NOT relax 0.85, do NOT silently re-sample until pass.
