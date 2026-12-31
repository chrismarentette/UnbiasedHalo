# EXL3 Wave32 kernel on gfx1151 (card `54aa90`, workstream c; margin r3 card `726569`)

Status (node3, 2026-12-31, card `726569` r3 prep; node2 execution NOT RUN here):
**W2c v2 (`ea9f945fd`) is merged; PASS4A on main `ed156ab1a` failed the unrelaxed G5 perf gate on the single-sample
stream roofline (ratio 0.8304/0.8273 < 0.85; PASS3 0.8566).** Card `c48f90` candidate `292b159a5` regressed to
**0.653** (148.5 vs 227.5 GB/s, under protocol v2 `v2-paired-median`). Card `aabe48` candidate `8efbcc090`
(pipelined xhat LDS staging + K4 T1 `TX=1` specialization + register FP32 chunk accumulators) passed parity/kernel
build on node2 but **missed G5 at 188.5 vs stream 228.4 GB/s = ratio 0.8255 / median per-rep 0.8260**, spreads
0.008/0.006 (stable <0.05) — i.e. ~3% short of the unrelaxed 0.85 gate. Card `726569` r3 on branch
`feat/726569-w2c-g5-margin-r3` keeps the same frozen unrelaxed v2 protocol and prebuilt-manifest scheme, adds a
node3 RO/asm analysis of `aabe48` vs main, and implements a further bit-preserving candidate: **CB=2 packed-index
decode (one 32-bit add per decoded pair instead of two adds + masks, bit-identical integer packing)** plus **TX=1
K=4 per-slice one-chunk-ahead trellis prefetch with hoisted chunk pointer** on top of `aabe48`'s pipelined xhat
staging/TX=1 path. Node3 devkit compile-only: 53/53 wave32 kernels, max VGPR 53, 0 spills, ScratchSize 0, LDS
12288 B; K4CB2 TX1 **41 VGPR, 1006 static instr, loop body 447 instr/chunk (-12.9% vs aabe48 513, vs main ~1410
static / 42 VGPR)**. No node2 perf is claimed; the candidate must pass protocol v2 in an approved window, and if it
misses, stop/report negative — 0.85 is NEVER relaxed.

Historical W2c v1 (`feat/w2c-t1-bandwidth` off `8a780bba6`, `e427a81b1`) added the deterministic contiguous split-K
partition (5 splits for the large matrix on a 40-SM device → 320 blocks, two full 160-block waves) and the
split-order reduction kernel, lifting T=1 from W2b's 103.48 GB/s (0.4523x). W2c v1 node2 passed G0/G1–G4 and
T4==T1 bitwise but failed G5 at 171.16 GB/s (0.7492x of 228.46; T=4 624.74 GB/s). **W2c v2** (branch
`feat/a12540-rework-v2` off `e427a81b1`) keeps the split-K arithmetic tree and same-device T=4==T=1 bitwise
contract and changes only device-internal execution:

- `mul1_bytesum_dev` uses gfx1151 `v_dot4_u32_u8(state*kMul1Mult, 0x01010101, 0)` — the exact integer byte sum
  in one instruction instead of the scalar shifts/adds in the portable header (CB=2 mul1 codebook); bit-identical
  decode, header/portable model untouched.
- xhat (`H(x*suh)` FP16) is pre-rotated once per call by a new `wave32_gemv_xhat_kernel` into the same per-(device,
  stream) workspace (after the split partials), instead of being recomputed redundantly by all 320 blocks; the GEMV
  copies its token chunk from that L2-resident buffer into double-buffered LDS, so only one `__syncthreads` per
  chunk remains (down from two).
- K=4 issues all 8 slice tile-word `__ldg`s of a chunk up front (8 loads in flight per warp instead of one
  dependent load per slice), overlapped with the xhat copy/barrier.

Node3 ROCm-devkit compile-only fatbin/assembly gate now covers all 50 kernels:
**max VGPR 51 (was 55), 0 VGPR/SGPR spills, ScratchSize 0, no dynamic stack, wave32=true, max LDS 12288 B**
(reduce and xhat kernels 17 VGPR). Host parity/negctls/ASAN/UBSAN/check_switches/prereg/fatbin unit tests and
dry-run PASS on node3; node2 W2c v2 parity/bench re-run and cold review are still pending (no node2 GPU work,
no node2 perf numbers claimed for v2; expected gain is the removed decode instructions + prefetch MLP + removed
redundant rotation/barrier, hitting G5 requires T=1 >= 194.2 GB/s on that stream baseline).

Historical branches: `feat/54aa90-exl3-wave32` off `main` `dedb03b97`; W2b rework branch `feat/w2b-vgpr-rework`
off `main` `978177b49` (merged as `8a780bba6`); W2c v1 split-K branch `feat/w2c-t1-bandwidth` off `8a780bba6`
(`e427a81b1`); current W2c v2 bandwidth rework branch `feat/a12540-rework-v2` off `e427a81b1`.
W2b rework worktree `~/work/wt/unbiased-halo/w2b-vgpr-rework`; scratch `~/scratch/unbiased-halo/w2b-vgpr-rework`.
Current W2c v2 worktree `~/work/wt/unbiased-halo/a12540-rework-v2`; scratch
`~/scratch/unbiased-halo/a12540-rework-v2`.
Bootstrap branch `~/work/wt/unbiased-halo/exl3-bootstrap` (`tools/exl3_ref.py`, `tools/exl3_parity.py`,
`docs/EXL3_BOOTSTRAP.md`) was used **read-only** for format reference/golden generation; it was not modified.
No `.codegraph/` exists in this repo, so discovery used targeted `rg`/reads (flagged).

## 1. Files added (all isolated; no vendor edit)

| File | Role |
|---|---|
| `include/strata/kernels/exl3_wave32.hpp` | New Wave32 contract: `Wave32Mat`, `PackedExpertHook`+`packed_expert_mats` (pack hook b, pack v1 §5/§8.1), `Wave32Args`/`Wave32ReconstructArgs` (prompt hook e), `supported_wave32`, portable trellis/lane decode primitives (`lane_states_full`, `lane_frag_full`, `lane_frag_generic`, `decode_pair_bits`), launcher declarations under GPU builds |
| `src/kernels/exl3_wave32.cu` | New gfx1151 Wave32 decode/verify kernel (`wave32_gemv_kernel<K,CB>`) + prompt reconstruct hook kernel (`wave32_reconstruct_inner_kernel<K,CB>`), K=1..8 × cb 0..2 dispatch |
| `tests/kernels/exl3_wave32_ref.hpp` | Host-only independent float64 reference + Wave32 arithmetic model (FP16 rotation/xhat, FP16x2 block accumulation, xor1/xor2 reduction, FP32 output rotation) |
| `tests/kernels/exl3_wave32_parity.cpp` | Host-runnable parity harness (no ROCm/GPU/weights) with exact/tolerance gates, negative controls, K=1..8, rectangular shapes, T=4 verify, external bootstrap golden |
| `tools/exl3_wave32_parity.py` | Compiles and runs the host harness with `g++` on node3; writes optional JSON |
| `tests/hip/exl3_wave32_parity.cu` | Node2/GPU parity test (device vs host model/ref, T=4 vs T=1 bitwise, reconstruct hook, negctls) |
| `tests/hip/exl3_wave32_bench.cu` | Node2/gfx1151 microbench: QFN-shape L2 row + DRAM-sized T=1/T=4 vs stream-read roofline |
| `tools/exl3_wave32_node2_prereg.py` | Window-only phaserunner: wraps kernel-build/parity/microbench in `node2-run.py` + `gpu_gate.py`, fail-closed fatbin/assembly resource gate, PSI/mem abort monitor, `/tmp` teardown, PREREG JSON |
| `tools/test_exl3_wave32_node2_prereg.py` | Host-only tests for the resource parsers, fatbin receipt gates, fail-closed unparsed inputs, and wrapper plan |
| `CMakeLists.txt` | Registers `test_exl3_wave32_parity` as a pure-host test (no GPU) |

The vendored `include/strata/dsv41/exl3.hpp`, `include/strata/dsv41/exl3_cpu.hpp`,
`include/strata/kernels/cpu/exl3_cpu.hpp`, `src/dsv41/vendor/exl3.cu`, `exl3_cpu.cpp`, `exl3_legacy.cu` were **not**
modified. Format/geometry inherited from `docs/STQ-TRELLIS-FEASIBILITY.md` §8 and the vendored file headers.

## 2. Kernel design (gfx1151, RDNA 3.5 Wave32)

### 2.1 Geometry and lane mapping

- EXL3 tile = 16 input rows × 16 output columns, tail-biting K-bit trellis over 256 steps; little-endian
  `uint32` words, `8*K` words per tile (`4*k2` with `k2=2K`). One tile is 128 B at K=4.
- One 32-lane wave owns one 16×16 tile. Lane `l` decodes 8 steps `p=l*8..l*8+7` into four FP16×2 pairs
  `f[0..3]` in the same fragment order as the vendored EXL3 format (verified bit-exact against the bit-stream
  definition):
  - `f[0]`: column `g`, rows `2t, 2t+1`
  - `f[1]`: column `g`, rows `2t+8, 2t+9`
  - `f[2]`: column `g+8`, rows `2t, 2t+1`
  - `f[3]`: column `g+8`, rows `2t+8, 2t+9`
  with `g = lane >> 2` (0..7) and `t = lane & 3` (0..3).
- Reduction across `t` (`xor 1`, `xor 2`) sums the four input-row quartets per output column; `t==0` writes the
  two columns `g` and `g+8`. A block is 256 workitems = 8 Wave32 waves, owning 128 outputs = 8 tiles = one
  Hadamard-128 output band. `blockIdx.x` selects the band; each wave streams its tile column over all 16-row
  input slices.
- A 128-input chunk rotates one activation per wave (`warp<T`): `xhat = H(x * suh)` in FP32 with the same
  butterfly order/DPP exchanges as the existing `exl3.cu` `had128`, then FP16 conversion. The `v_mov_b32`
  settling move (gfx1151 F32→F16 tie-rounding workaround from `src/ik2/ik2_kernels.cu`) is applied only to the
  rotation epilogue, not to every arithmetic conversion.
- Weights are decoded once per launch and reused across `T≤4` activations (`T=1` decode, `T=2..4` verify).
  Per lane, per activation, two FP16×2 accumulators (columns `g`, `g+8`) take `__hfma2` against LDS `xhat`
  half2 pairs; every 128 inputs (8 slices) they widen once into FP32 accumulators, then the xor reduction and
  the Hadamard output epilogue (`H(raw) * svh`, optional `alpha`/`bias`) run in FP32.
- K=4 uses one word per lane + wave shuffle of the previous lane's word (register path, no LDS tile staging);
  other K stage the tile in a per-wave LDS slot (≤64 words = 256 B) and use the shared portable extractor.
- Register-pressure rework (card `1ed7f5`): per-lane FP32 chunk accumulators (`facc`) live in LDS (touched once
  per 128-input chunk), K=5..8 decode state pairs/quads one chunk at a time with a compile fence between chunks
  (prevents all 8 CB decode/mul1-bytesum chains from being interleaved), and K!=4 slice loops run unrolled-by-1.
  K=4 keeps its unrolled register/shuffle slice path.
- Split-K T=1 bandwidth rework (card `w2c-t1-bandwidth`): the GEMV grid is `(n/128, splits)` blocks, where each
  block processes a contiguous chunk range `[floor(chunks*s/splits), floor(chunks*(s+1)/splits))` and writes one
  raw partial value per output column/token to a launcher-cached workspace keyed per (device, stream; guarded by a
  mutex, grown by allocation with old buffers retired — no `cudaDeviceSynchronize()` — and freed at process
  exit; no caller API change). A
  second `wave32_gemv_reduce_kernel`, one 32-lane wave per (band, token), sums the partials in split order and
  runs the identical Hadamard-128 output rotation/epilogue. `splits` depends on `(k, n)` and the current
  device's runtime SM count, and is chosen to
  minimize the normalized block-wave cost (`ceil(bands*s / (4*SMs)) / s`, capped at 32): for the large
  16384x8192 gate matrix on a 40-SM device that gives `splits=5` → 320 blocks (2 x 160-block full-occupancy
  waves) instead of 64. Because the split count is device-dependent, bitwise outputs can vary across devices with
  different SM counts; on one device T=1 and T=4 still share the identical arithmetic tree and bitwise
  equality. Lane decode, FP16x2 per-chunk accumulation, and quartet xor1/xor2 reduction are unchanged; only the
  FP32 chunk-partial association across splits changes (well inside the 1e-3 device-vs-model gate).
- W2c v2 bandwidth rework (card `a12540`, branch `feat/a12540-rework-v2` off `e427a81b1`): (1) CB=2 mul1 byte sum
  uses `v_dot4_u32_u8` on gfx1151 (exact integer result; scalar header path remains for host/cb0/cb1); (2) a new
  `wave32_gemv_xhat_kernel` (grid `(ceil(chunks/8), T)`, one warp per (token, chunk)) pre-rotates xhat once into the
  workspace tail (`partial_floats + ceil(T*k*2/4)`, same (device, stream) cache/mutex/atexit/no-sync lifecycle and
  growth) when `a.xhat == nullptr`; the provided-`xhat` prompt-hook path skips that launch and is read directly;
  (3) the GEMV double-buffers `xhat[2][T][128]` in LDS and copies its token chunk from the pre-rotated buffer, so
  only one `__syncthreads` per chunk is needed (the next chunk writes the opposite buffer; the barrier at the start
  of the following chunk guarantees reuse safety); (4) the K=4 slice path prefetches the chunk's 8 tile-word loads
  before that barrier into 8 registers, replacing one dependent `__ldg` per slice. Chunk split ranges, decode
  values, FP16x2 accumulation, xor1/xor2 reduction, deterministic 0..splits-1 partial order, and same-device
  T=4==T=1 bitwise equality are unchanged.
- Odd half-step `k2=3/5/7` is valid in the portable reference (`lane_frag_generic`, `PackedExpertHook`) but is
  **not** in the native Wave32 GPU dispatch; `supported_wave32` requires integer K=1..8 (`k2` even 2..16).

### 2.2 Resource budget (W2c v2 measured on node3 devkit; node2 W2c v2 re-run pending)

- LDS per block: double-buffered `xhat[2][4][128]` FP16 = 2,048 B + stage `8 waves × 64 words` = 2,048 B +
  `facc[8][4][2][32]` FP32 = 8,192 B = **12,288 B (12.0 KB)** (`out` was removed when output rotation moved to
  the split-K reduction kernel). The 8 KB `facc` array is the trade for dropping 8 live VGPRs per lane; it is
  touched only once per 128-input chunk.
- Registers: `__launch_bounds__(256, 4)` target. Live state per lane at T=4: 8 FP16×2 `hacc` + 4 decoded fragment
  words + K=4 8-word slice prefetch + smem `facc` (no register array) + activation/addressing state. Node3 devkit
  compile-only result (TheRock 7.14.1 gfx1151 `-O3`, 50 kernels incl. `wave32_gemv_reduce_kernel` and
  `wave32_gemv_xhat_kernel`): **max VGPR 51** (`K7CB0/1/2`, down from 55), 0 VGPR/SGPR spills, ScratchSize 0,
  Dynamic Stack false, wave32=true; reduce and xhat kernels 17 VGPR; K4CB2 GEMV 42 VGPR; worst before rework was
  85 (`K7CB2`).
  **Gate (fail-closed): all `wave32_*` kernels ≤ 64 VGPR and 0 spills**, measured from gfx1151 device assembly
  metadata (`vgpr_count`, `vgpr_spill_count`) / `-Rpass-analysis=kernel-resource-usage` by the prereg runner.
- `v_pk_fma_f16` is emitted from `__hfma2`; `wave32_xor.hpp` supplies the gfx11 DPP exchanges for `had128`.

### 2.3 Interface hooks

- **Pack format (b), exact pack v1 contract:** `PackedExpertHook` matches the canonical pack v1 contract on the
  **unmerged pack workstream branch** `feat/dd955f-exl3-packfmt` @ `17a5f2805` — canonical reference paths
  `docs/EXL3_PACK_FORMAT.md` §3.2/§5/§8.1 and `src/core/exl3_pack.cpp::parse_exl3_type_id` (not present in this
  branch; reconcile when dd955f merges). Blob = gate (n_embd→n_ff, `gu_type`), pad-to-64, up (same shape/type),
  pad-to-64, down (transposed n_ff→n_embd, independent `d_type`). Each matrix blob is suh fp16[k] at 0, svh fp16[n]
  at 2k, trellis uint32[k/16][n/16][4*k2] at 2(k+n). Type tags are `0xE300|(cb<<5)|k2`
  (`pack_exl3_type_id`/`parse_pack_exl3_type`; canonical mask `0xE37F` + high-byte `0xE3` check rejects stray
  noncanonical tags `0xE388`/`0xE3A8`/`0xE3C8` and all bits in `0x1C80`; half steps require cb=2).
  `packed_expert_mats` resolves zero-copy
  gate/up/down views and validates exact blob bytes/offsets/shapes; `layout_ok` covers real v8 mixed-rate blobs
  (half-step representable) while `native_ok` additionally requires integer K=1..8 `supported_wave32` on all three.
  Host parity tests a realistic mixed blob: gate/up 256×512 K4 cb2 + transposed down 512×256 K3 cb1, every part
  decoded vs the float64 reference, plus half-step down K1.5 layout and negative controls (truncation/type
  tag/stray `0x1C80` tags `0xE388`/`0xE3A8`/`0xE3C8`/half-step-cb1/misaligned dims). Native GPU dispatch still covers integer K=1..8 only; half-step remains a
  follow-up template if (b) emits 1.5/2.5/3.5 bpw production packs.
- **Prompt path (e):** `Wave32ReconstructArgs` + `launch_wave32_reconstruct_inner` decode the inner `W'` values
  (no rotations/scales) to FP16 bits `[k][n]` row-major for a prompt-path FP16 GEMM; `Wave32Args.xhat`/
  `xhat_stride` accepts pre-rotated `H(x*suh)` FP16 rows so decode and prompt paths can share rotated activations.
  This hook is a dequant/rotation seam, not a full prompt GEMM.

## 3. Host parity harness (node3, no GPU/ROCm)

Run: `python3 tools/exl3_wave32_parity.py [--quick] [--json OUT]` (compiles with `g++ -O2 -std=c++17
-ffp-contract=off`, 4.5 s full run; node3 resource impact negligible — no GPU, no model weights, no node2 job).

Gates and observed results (full run, 43 shape rows, log in scratch `host_parity.log`/`host_parity.json`):

| Gate | Declared threshold | Observed |
|---|---|---|
| Lane fragment mapping, exact bits, K=1..8 mul1 + K=4 cb0/cb1 | mismatches == 0 | 0 for all, including K=4 register+shuffle path |
| Lane placement vs format `(row,col)` formula | 0 bad | 0 |
| Half-step `k2=3/5/7` generic lane decode (format-b hook) | 0 mismatches, native=false | 0 / PASS |
| All 65,536 mul1 codebook states vs bootstrap oracle digest (FNV-1a 64 of uint16 bits) | exact digest `0x65248af2541fe19d` | PASS |
| Wave32 model vs float64 reference, K=1..8 × 128×256, 256×128, 256×640, 640×256, 384×512 + cb0/1 K=4 | max relative ≤ **5e-3** | max **1.08e-3** (all 43 rows PASS) |
| Verify T=4 vs independent ref, and T=4 vs T=1 per token | rel ≤ 5e-3; bitwise_bad == 0 | rel worst 9.196e-4; **bitwise_bad=0** |
| Pre-rotated `xhat` prompt hook vs on-the-fly rotation | bitwise equal | PASS (max_abs 0) |
| External bootstrap oracle golden (`exl3_ref.py`, 128×256 K=3) | ref max_abs ≤ 1e-12; model rel ≤5e-3 | ref **2.8e-17**; model rel **5.9e-4** |
| Negctl `svh*2` | rel diff > 0.1 | 1.000 |
| Negctl corrupted trellis word | rel diff > 1e-3 | 1.4e-2 |
| Negctl wrong codebook (cb2 model vs cb2 ref, decode with cb0) | rel > 5e-2 | 1.39 |
| Negctl `supported_wave32` rejects k/n not ×128, k2 0/3/18, cb 3, null ptr, `ld` too small | all rejected | PASS |
| Pack hook (b) expert seam: gate/up 256×512 K4 cb2 + down 512×256 K3 cb1 (transposed) + half-step K1.5 layout + truncation/type-tag/stray-`0x1C80`-tags/half-step-cb1/dim negctls | layout/offsets exact; each part model vs ref ≤5e-3 | layout PASS; gate/up/down rel 7.5e-4/6.7e-4/7.9e-4; negctls PASS |

Tolerance rationale: FP16 weight codebook, FP16 xhat, and FP16×2 accumulation per 128-input chunk are the
documented kernel arithmetic; the float64 reference ignores those roundings, so 5e-3 relative is the declared
output gate, while lane state/placement and the T=4/T=1 verify contract are exact-bit gates.

## 4. Node2 build/bench PREREG (amended: root `PREREG-node2.md` freezes protocol v2 `v2-paired-median` +
node3 prebuilt manifest; NOT RUN)

The node2 runner is `tools/exl3_wave32_node2_prereg.py`; `--dry-run` on node3 prints the plan without compiling.
It refuses non-node2 hosts and requires `--window-ack <GO-id>`; it does not stop/restart any service or model.
Invocation in the approved window (outer SSH timeout mandatory; the runner itself wraps every phase):

```bash
ssh node2 'timeout --kill-after=5 1800 python3 <worktree>/tools/exl3_wave32_node2_prereg.py \
  --window-ack <GO-id> --stage all --work /tmp/exl3_w32_node2'
```

(Requires the branch checked out/synced on node2 at `<worktree>`; orchestrator handles sync. Node2 is the primary
build/bench lane; node3 secondary is host-only for host parity, prereg unit tests, dry-run, and (via the sanctioned
node3 ROCm devkit compile-only path, no GPU) G0 fatbin/assembly resource pre-checks. The runner wraps each phase (`kernel-build`, `parity`, `microbench`) as:

```bash
python3 ~/house/jigs/node2-run.py --mode build|bench --max-jobs 4 --timeout <N> -- \
  python3 ~/house/jigs/gpu_gate.py --gate exl3-w2 --phase <kernel-build|parity|microbench> \
  --out ~/scratch/house/node2-gpu-gates -- <internal phase command>
```

`gpu_gate.py` samples node2 GPU busy/VRAM/GTT/MemAvailable/PSI per phase; the runner requires a parsed receipt with
`exit_code==0`, `samples_n>=1`, non-null MemAvailable/PSI, validates PSI ≤5/mem thresholds, then runs
`gpu_gate.py --report <gate-out>` and writes the markdown table + JSON receipts. A monitor thread aborts a phase
(process group kill) if `/proc/pressure/memory` avg10 > **5.0** or MemAvailable < **2.0 GiB**; preflight aborts on
the same conditions. The `/tmp` work dir is removed at exit unless `--keep-work`; artifacts (`54aa90--fatbin-wave32.json`,
`54aa90--bench.json`, `54aa90--phase-*.json`, `54aa90--prereg-report.json`, table) are copied to `--gate-out` first.

Phases/gates (fail-closed; unparseable resource metadata fails, never silently passes):

1. **G0 kernel-build (gfx1151, hipcc `--offload-arch=gfx1151 -O3`):** compile `src/kernels/exl3_wave32.cu` +
   parity/bench tests; run `tools/amd_audit/fatbin_triage.py <parity-bin> --filter wave32 --require-clean
   "wave32_(gemv|reconstruct)" --json` over the real compiled `.hip_fatbin` (gate: every wave32 kernel
   `wave32=true`, VGPR≤64, VGPR spills=0, **SGPR spills=0**, `dynamic_stack=false`), plus device-assembly/Rpass
   resource parse (`Num VGPRs`/`vgpr_count`, SGPR, spill counts, **ScratchSize/private_segment_fixed_size=0**);
   either source unparsed/incomplete fails the phase.
2. **G1–G4 parity (`tests/hip/exl3_wave32_parity`):** K=1..8 on 256×128 + rectangular 128×256/256×640, cb 0/1/2;
   device vs host model rel ≤1e-3 and vs float64 ref rel ≤5e-3; verify T=4 bitwise equals T=1 per token;
   reconstruct hook exact bits; negctls svh*2 >0.1, trellis corrupt >1e-3, invalid shape/k2/T rejected.
3. **G5 microbench (`tests/hip/exl3_wave32_bench`):** DRAM-sized 16384×8192 K=4 T=1 must achieve ≥ **0.85 ×**
   same-buffer stream-read baseline GB/s; QFN-shaped 2560×640 K=4 L2 row and T=4 large row are recorded
   (descriptive). PREREG JSON written to `<gate-out>/54aa90--prereg-report.json`.

Host-side PREREG tooling evidence (node3, no GPU): `python3 -m unittest tools/test_exl3_wave32_node2_prereg.py`
→ 11 tests PASS (metadata/comment/Rpass assembly samples incl dirty VGPR spill, SGPR spill, ScratchSize, VGPR>64,
dynamic stack, wave32 missing/false; fatbin receipt gates incl missing/None wave32/dynamic_stack fail-closed; unparsed
fail-closed; internal-phase no-bypass; timeout SIGTERM→SIGKILL escalation; wrapper plan). Also
`tools/amd_audit/fatbin_triage.py` and its `test_fatbin_triage.py` are **pre-existing** repo tools/tests (not added
by this commit); running `python3 -m unittest discover -s tools/amd_audit -p test_fatbin_triage.py` gives 9 PASS.
The runner's `--internal-phase` path is restricted to node2 inside the wrapper (`EXL3_W32_WRAPPED=1`) and requires
the propagated `--window-ack`; there is no bypass in the outer runner. `--dry-run` prints the exact
node2-run+gpu_gate plan without compiling.

Window safety: only after orchestrator GO with `:8086` unloaded (`node2-run.py` default require-unloaded and
min-avail-gib checks); PSI/memory abort monitor + `/tmp` teardown as above; do not co-schedule with other heavy work.
Expected footprint: ~67 MB trellis buffers for the large bench (~70 MB GPU + host vectors), tens of seconds compile +
bench — node2 workhorse RAM headroom is ample.

## 4b. `726569` r3 RO/asm gap analysis + bit-preserving margin candidate (node3 prep only)

### RO/asm analysis of `aabe48` (`8efbcc090`) vs main on K=4 cb=2 `TX=1`
Parsed from the frozen/prebuilt gfx1151 device assembly (node3 devkit TheRock 7.14.1, no GPU). Node2 aabe48
numbers from the card handoff: T=1 large 188.5 vs stream 228.4 GB/s, ratio 0.8255 / median per-rep 0.8260,
spreads 0.008/0.006; goal `>=0.85` -> needs ~+3% (~+6 GB/s, ~10 us on the ~356 us GEMV loop).

| K4 cb2 TX1 kernel | main W2c v2 `<4,2>` | aabe48 `<4,2,1>` | r3 `<4,2,1>` |
|---|---|---|---|
| VGPR / LDS | 42 / 12288 B | 37 / 12288 B | **41** / 12288 B |
| static instructions | 1410 | 1029 | **1006** |
| chunk loop body instr | — | 513 | **447 (-12.9%)** |
| `v_add_nc_u32_e32` (loop) | 68 static | 64 (2/pair) | **32 (1/pair)** |
| `v_and_b32_e32` (loop) | 50 static | 48 | **16** |
| `s_delay_alu` (loop) | 147 static | 26 | 27 |
| `s_waitcnt` / barriers static | 53 / 1 | 31 / 2 | 31 / 2 |
| slice trellis `global_load_b32` | 8 upfront/chunk | 8 upfront/chunk | 8 (one per slice, prefetched 1 chunk ahead) |

Findings:
- `aabe48`'s hot loop is dominated by CB=2 decode ALU: per 128-input chunk 64 `v_mul_lo_u32` + 64 `v_dot4_u32_u8`
  (8 states × 8 slices) plus 64 `v_add_nc_u32` + 48 masks from packing `0x6400 + byte_sum` per state. Each byte sum
  is in `[0,1020]` (`<0x400`), so the two 16-bit indices fit low/high halves with no carry: `(lo | hi<<16) +
  0x64006400` is bit-identical to the two 16-bit adds and removes 32 adds + 32 masks per chunk (the compiler emits
  one `v_add_nc_u32 0x64006400` per decoded pair).
- `aabe48` issues all 8 trellis `__ldg`s at the top of each chunk after the barrier and waits `vmcnt(7..0)`
  per slice. r3 prefetches each slice's next-chunk word into the same `wpre[s]` register right after that slice
  consumes it, with a hoisted chunk base pointer (`k4_base += 8*slice_stride`) instead of recomputing a 64-bit
  multiply per chunk; on the final iteration the pointer clamps to the current chunk so the prefetch is
  unconditional (no per-slice branch) and the redundant last-chunk reads are unused. `__syncthreads` (with its
  compiler `vmcnt(0)` fence) completes the prefetched words before the next chunk decodes, so load latency overlaps
  the previous chunk's decode rather than stalling after the barrier. Load timing only; trellis words identical.
- Absolute gap attribution (node3 estimate, no node2 measurement): main/aabe48 remain DRAM-roofline-limited
  (188.5/228.4 = 0.8255), so the ~46 us over the 294 us stream time is split between per-block decode/issue
  overhead and the auxiliary xhat+reduce kernel launches/gaps. r3 removes ~13% of the GEMV loop instructions and
  spreads trellis requests across decode; it is expected to move the ratio upward but **may still miss 0.85** —
  that is why the node2 window and stop/negative rule remain unchanged.
- Bit-exactness: CB=2 packed add is exact integer equivalence (no carry between halves by byte-sum bound 1020);
  trellis prefetch/pointer hoist only changes load timing. Lane states, FP16x2 `__hfma2` accumulation, chunk
  widening, xor reductions, `choose_splits`, deterministic split-order reduce, and T=4==T=1 bitwise contract are
  unchanged. `TX=0` retains the aabe48 runtime path; only its CB2 decode also gets the exact packed add.

### Node3 verification (no GPU)
- Devkit compile-only: **53/53** wave32 `gemv|reconstruct` kernels, `wave32=true`, max VGPR **53** (K7 cb0/1/2),
  **K4CB2 TX1 41 VGPR**, K4CB2 TX0 44 VGPR, **0 VGPR/SGPR spills**, `ScratchSize 0`, no dynamic stack, LDS 12288 B;
  fatbin `spill_bound=[]`, `near_cliff=[]`.
- Host parity full + negctls (`python3 tools/exl3_wave32_parity.py`): rc=0, `HOST PARITY OK` (all rows incl. T4==T1
  bitwise, hooks, golden, negctls). ASAN/UBSAN parity build rc=0, run rc=0, `HOST PARITY OK`.
- Bench JSON writer rework: node2 window returned NO VERDICT (`missing_or_invalid_bench_json`) because the 7-rep
  v2 case JSON exceeded the old fixed `char buf[512]` in `tests/hip/exl3_wave32_bench.cu` and truncated mid-string
  (bench stdout had printed v2 ratio 0.8844, spreads .015/.007, T4 3.245; kernel-build rc0, parity rc0 G1–G4 PASS).
  Fixed with dynamic `std::string` formatting in `tests/hip/exl3_wave32_bench_json.hpp` (serialization only; no
  kernel/measurement change). Host regression test `tests/kernels/exl3_wave32_bench_json_test.cpp` compiles the
  exact writer, asserts `json.loads` on 7-rep output (>512 B, 7 samples) and `evaluate_bench` PASS.
- Receipt integrity rework: removed all tail truncation from runner receipts (full stdout/stderr/log/report
  stored), all JSON receipts written via dynamic `json.dumps(allow_nan=False)` + parse/readback self-check,
  every receipt parsed with fail-closed `invalid-receipt:missing|short|truncated|json|not-object|missing-fields`
  classification; pass record `verdict`/`failure_class` distinguishes `receipt-defect` from `gate-fail` (exit 4
  for receipt-defect); `validate_max_rel_receipt` handles falsy zero (0.0 pass, >threshold fail, None defect);
  host parity tool validates its JSON receipt loudly. `tools/exl3_wave32_prevalidate.py` emits/parses-back a
  full prevalidation receipt with synthetic 7-rep round-trip, falsy-zero checks and truncated/short/invalid/
  missing/missing-field negctls; saved under `~/scratch/unbiased-halo/726569-w2c-g5-margin-r3/prevalidation/`.
- `check_switches.py .`: 852==852 PASS; `check_doc_citations.py`: PASS; prereg unit tests 22 OK (incl. bench-JSON
  regression + receipt-integrity/falsy-zero/verdict tests); `--dry-run` rc=0; prevalidation receipt OK.
- Prebuilt node3 artifacts are hash-frozen in root `PREREG-node2.md` §2 and embedded in
  `tools/exl3_wave32_node2_prereg.py::PREBUILT_EXPECTED`; node2 verifies exact bytes (no node2 compile).

### Earlier aabe48 candidate (now folded into r3)
Pipelined xhat LDS staging (load next chunk's 128-half row into registers during current decode, store opposite
LDS parity before the barrier) + K=4 T=1 `TX=1` specialization + register FP32 chunk accumulators + zero-code
slice fence (VGPR 96→37). Node2 measured it at 0.8255/0.8260, below 0.85. Rejected earlier: direct per-slice
xhat global loads (`292b159a5`, 0.653 regression), register-shuffle xhat (80–96 VGPR > 64 gate), in-kernel xhat
recompute (redundant had128 per block), threshold relaxation (forbidden).

## 5. Open items / handoff

- **Not done (`726569` r3):** node2/gfx1151 protocol-v2 rerun of the r3 candidate with frozen node3 prebuilt
  binaries (`PREREG-node2.md`); no perf claim until measured; if medians miss 0.85 stop/report negative. Earlier
  c48f90 failed at 0.653, W2c v2 PASS4A missed at 0.8304, and aabe48 missed at 0.8255 (med-rep 0.8260). The G0
  resource gate is pre-verified on node3 devkit compile-only (53/53 wave32 kernels, max VGPR 53, 0 spills, LDS
  12288 B) and must still be reproduced by the node2 W2 runner; the G5 T=1 gate stays `median(gbs) >= 0.85 *
  median(stream)` AND `median(per-rep ratio) >= 0.85` with spread <= 0.05. If the batched node2 gate still misses,
  stop and report the data rather than relaxing the gate.
- Interface (b): `PackedExpertHook` now matches pack v1 §5/§8.1 exactly (per-expert gu/d types, transposed down,
  align64 padding, mixed-rate/half-step representable); half-step `k2` native kernel specialization is a follow-up
  if (b) emits 1.5/2.5/3.5 bpw production packs.
- Interface (e): prompt path can consume `launch_wave32_reconstruct_inner` FP16 `W'` rows or pre-rotated `xhat`;
  full prompt GEMM wiring belongs to (e).
- Next step: orchestrator cold review of the W2c v2 bandwidth rework, then schedules the batched node2 W2c v2
  re-run and runs the same PREREG command (no gate relaxation); if G0/G1–G5 pass, report receipts and decide on
  engine integration into `strata_dsv41_kernels` (still without editing vendor files: add the new translation unit
  alongside).
