# EXL3 Wave32 kernel on gfx1151 (card `54aa90`, workstream c)

Status (node3, 2026-12-30): **design + isolated Wave32 kernel source + host CPU parity harness landed and PASS;
node2/gfx1151 device compile, spill gate and microbench are PREREG-ready but NOT RUN** (no node2 GPU work; awaiting
orchestrator-scheduled exclusive window).

Branch: `feat/54aa90-exl3-wave32` off `main` `dedb03b97`. Worktree
`~/work/wt/unbiased-halo/54aa90-exl3-wave32`; scratch `~/scratch/unbiased-halo/54aa90-exl3-wave32`.
Bootstrap branch `~/work/wt/unbiased-halo/exl3-bootstrap` (`tools/exl3_ref.py`, `tools/exl3_parity.py`,
`docs/EXL3_BOOTSTRAP.md`) was used **read-only** for format reference/golden generation; it was not modified.
No `.codegraph/` exists in this repo, so discovery used targeted `rg`/reads (flagged).

## 1. Files added (all isolated; no vendor edit)

| File | Role |
|---|---|
| `include/strata/kernels/exl3_wave32.hpp` | New Wave32 contract: `Wave32Mat`, `PackedBlobHook`+`mat_from_packed_blob` (pack hook b), `Wave32Args`/`Wave32ReconstructArgs` (prompt hook e), `supported_wave32`, portable trellis/lane decode primitives (`lane_states_full`, `lane_frag_full`, `lane_frag_generic`, `decode_pair_bits`), launcher declarations under GPU builds |
| `src/kernels/exl3_wave32.cu` | New gfx1151 Wave32 decode/verify kernel (`wave32_gemv_kernel<K,CB>`) + prompt reconstruct hook kernel (`wave32_reconstruct_inner_kernel<K,CB>`), K=1..8 × cb 0..2 dispatch |
| `tests/kernels/exl3_wave32_ref.hpp` | Host-only independent float64 reference + Wave32 arithmetic model (FP16 rotation/xhat, FP16x2 block accumulation, xor1/xor2 reduction, FP32 output rotation) |
| `tests/kernels/exl3_wave32_parity.cpp` | Host-runnable parity harness (no ROCm/GPU/weights) with exact/tolerance gates, negative controls, K=1..8, rectangular shapes, T=4 verify, external bootstrap golden |
| `tools/exl3_wave32_parity.py` | Compiles and runs the host harness with `g++` on node3; writes optional JSON |
| `tests/hip/exl3_wave32_parity.cu` | Node2/GPU parity test (device vs host model/ref, T=4 vs T=1 bitwise, reconstruct hook, negctls) |
| `tests/hip/exl3_wave32_bench.cu` | Node2/gfx1151 microbench: QFN-shape L2 row + DRAM-sized T=1/T=4 vs stream-read roofline |
| `tools/exl3_wave32_node2_prereg.py` | Window-only build/parity/bench runner with fail-closed VGPR/spill gate and PREREG JSON |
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
- Odd half-step `k2=3/5/7` is valid in the portable reference (`lane_frag_generic`, `PackedBlobHook`) but is
  **not** in the native Wave32 GPU dispatch; `supported_wave32` requires integer K=1..8 (`k2` even 2..16).

### 2.2 Resource budget (target, node2-verified)

- LDS per block: `xhat[4][128]` FP16 = 1,024 B + `out[4][128]` FP32 = 2,048 B + stage
  `8 waves × 64 words` = 2,048 B ≈ **5.1 KB** (matches §8's ~7–8 KB envelope; no occupancy cost).
- Registers: `__launch_bounds__(256, 4)` target. Live state per lane at T=4: 8 FP16×2 accumulators + 8 FP32
  accumulators + 4 decoded fragment words + 4 activation values + addressing/loop state, estimated ≤ 55 VGPR.
  **Gate (fail-closed): all `wave32_*` kernels ≤ 64 VGPR and 0 spills**, measured from gfx1151 device assembly
  metadata (`vgpr_count`, `vgpr_spill_count`) / `-Rpass-analysis=kernel-resource-usage` by the prereg runner.
- `v_pk_fma_f16` is emitted from `__hfma2`; `wave32_xor.hpp` supplies the gfx11 DPP exchanges for `had128`.

### 2.3 Interface hooks

- **Pack format (b):** `PackedBlobHook` carries byte offsets for `trellis/suh/svh` per gate/up/down part
  (`0/1/2`), per-part `k2` and `cb`; `mat_from_packed_blob(h, part)` produces the zero-copy `Wave32Mat` view.
  The actual blob layout remains owned by (b); orchestrator should reconcile offsets/field names when (b) lands.
  Half-step `k2` is representable in the hook and supported by the reference/generic lane decode; native GPU
  dispatch currently covers integer K=1..8 only (a follow-up template if production packs need half steps).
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
| Wave32 model vs float64 reference, K=1..8 × 128×256, 256×128, 256×640, 640×256, 384×512 + cb0/1 K=4 | max relative ≤ **5e-3** | max **1.08e-3** (all 43 rows PASS) |
| Verify T=4 vs independent ref, and T=4 vs T=1 per token | rel ≤ 5e-3; bitwise_bad == 0 | rel worst 7.8e-4; **bitwise_bad=0** |
| Pre-rotated `xhat` prompt hook vs on-the-fly rotation | bitwise equal | PASS (max_abs 0) |
| External bootstrap oracle golden (`exl3_ref.py`, 128×256 K=3) | ref max_abs ≤ 1e-12; model rel ≤5e-3 | ref **2.8e-17**; model rel **5.9e-4** |
| Negctl `svh*2` | rel diff > 0.1 | 1.000 |
| Negctl corrupted trellis word | rel diff > 1e-3 | 1.4e-2 |
| Negctl wrong codebook (cb2 model vs cb2 ref, decode with cb0) | rel > 5e-2 | 1.39 |
| Negctl `supported_wave32` rejects k/n not ×128, k2 0/3/18, cb 3, null ptr, `ld` too small | all rejected | PASS |
| Pack hook (b) zero-copy offset view | pointer/offset math | PASS |

Tolerance rationale: FP16 weight codebook, FP16 xhat, and FP16×2 accumulation per 128-input chunk are the
documented kernel arithmetic; the float64 reference ignores those roundings, so 5e-3 relative is the declared
output gate, while lane state/placement and the T=4/T=1 verify contract are exact-bit gates.

## 4. Node2 build/bench PREREG (ready, NOT RUN)

The node2 runner is `tools/exl3_wave32_node2_prereg.py`; `--dry-run` on node3 prints the plan without compiling.
It refuses non-node2 hosts and requires `--window-ack <GO-id>`; it does not stop/restart any service or model.
Invocation in the approved window (outer timeout + `node2-run.py` wrapper mandatory):

```bash
ssh node2 'timeout --kill-after=5 1200 python3 ~/house/jigs/node2-run.py --mode build --max-jobs 4 --timeout 900 -- \
  python3 <worktree>/tools/exl3_wave32_node2_prereg.py --window-ack <GO-id> --stage all --work /tmp/exl3_w32_node2'
```

(Requires the branch checked out/synced on node2 at `<worktree>`; orchestrator handles sync. Node3 does not
compile ROCm device code.)

Stages and gates (fail-closed; unparseable resource metadata exits 3):

1. **G0 build (gfx1151, hipcc `--offload-arch=gfx1151 -O3`):** compile
   `src/kernels/exl3_wave32.cu` + parity/bench tests; device-only assembly resource extraction requires every
   `wave32_gemv_kernel`/`wave32_reconstruct_inner_kernel` specialization **≤64 VGPR, 0 spills**.
2. **G1–G4 parity (`tests/hip/exl3_wave32_parity`):** K=1..8 on 256×128 + rectangular 128×256/256×640, cb 0/1/2;
   device vs host model rel ≤1e-3 and vs float64 ref rel ≤5e-3; verify T=4 bitwise equals T=1 per token;
   reconstruct hook exact bits; negctls svh*2 >0.1, trellis corrupt >1e-3, invalid shape/k2/T rejected.
3. **G5 perf (`tests/hip/exl3_wave32_bench`):** DRAM-sized 16384×8192 K=4 T=1 must achieve ≥ **0.85 ×**
   same-buffer stream-read baseline GB/s; QFN-shaped 2560×640 K=4 L2 row and T=4 large row are recorded
   (descriptive). PREREG JSON written to `--work/prereg_report.json`.

Window safety: only after orchestrator GO with `:8086` unloaded (`node2-run.py` default require-unloaded and
min-avail-gib checks); abort if `/proc/pressure/memory` avg10 > 5, MemAvailable approaches zero, SSH stalls, or OOM
risk appears; do not co-schedule with other heavy work. Expected footprint: ~67 MB trellis buffers for the large
bench (~70 MB GPU + host vectors), tens of seconds compile + bench — node2 workhorse RAM headroom is ample.

## 5. Open items / handoff

- **Not done by design:** node2/gfx1151 GPU compile, VGPR/spill measurement, device parity, and microbench
  (needs scheduled exclusive window). Host evidence is node3-only and says nothing about GPU spill/bandwidth yet.
- Interface (b): reconcile `PackedBlobHook` offsets/field names with the pack-format worker; half-step `k2`
  native kernel specialization is a follow-up if (b) emits 1.5/2.5/3.5 bpw production packs.
- Interface (e): prompt path can consume `launch_wave32_reconstruct_inner` FP16 `W'` rows or pre-rotated `xhat`;
  full prompt GEMM wiring belongs to (e).
- Next step: orchestrator schedules node2 exclusive window and runs the PREREG command above; if G0/G1–G5 pass,
  report receipts and decide on engine integration into `strata_dsv41_kernels` (still without editing vendor
  files: add the new translation unit alongside).
