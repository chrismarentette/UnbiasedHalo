# Strix Halo (Ryzen AI Max, gfx1151): build from source on Linux

PolyStrata runs on the Ryzen AI Max "Strix Halo" APUs (Radeon 8060S / 8050S, RDNA3.5, `gfx1151`, one pool of LPDDR5X shared by the
CPU and the GPU) through the same HIP backend as the Radeon cards in [AMD_HIP.md](AMD_HIP.md). **Status: this fork's default and primary target.**
Everything here was built and measured on one machine, the maintainers' Strix Halo box (Ryzen AI Max+ 395, 128 GB,
Ubuntu 26.04, kernel 7.0, ROCm 7.14.1). Setup (`setup.sh`, `START-HERE.bat`) recognizes it from 0.1.40, by its PCI id (`1002:1586`, one id for the 8060S, 8050S and 8040S) and by
`gfx1151` exactly: a Strix Point (890M / 880M, gfx1150), Krackan (860M / 840M, gfx1152) or Phoenix / Hawk Point (780M / 760M, gfx1103) Radeon is
named as what it is and not supported. On Linux setup compiles the engine for gfx1151 itself (the steps below are the same, by hand). On
Windows the ready-made `strata-windows-x64-hip.zip` carries gfx1151 code from 0.1.40 (untested on a Windows Strix Halo so far); a zip
without it is refused with a message, never used. Setup counts the GPU's memory as the BIOS carve-out plus the shared memory
(the GTT pool; on Windows half the RAM) and recommends UD-IQ4_XS from about 80 GB of memory; it changes no BIOS or kernel setting.

What the engine does differently on this chip:

- **Unified memory.** The GPU's "VRAM" is the GTT pool of the same RAM. `device_free_bytes()` (the figure `--expert-cache auto` and
  the memory plan use) counts what Linux can give back (`MemAvailable` less 6 GiB for the system, `STRATA_UMA_HEADROOM_GIB`
  changes the 6) instead of only `MemFree`, per device, for any integrated GPU on Linux (this applies to a DGX Spark too).
- **gfx11 matrix cores.** The prompt attention, the block scorer, the prompt GEMMs and the prompt experts have WMMA kernels for
  gfx1100 / 1101 / 1102 / 1103 / 1150 / 1151. A gfx11 part outside that list (gfx1152) is not given them: it takes the portable path.
- **The hipBLASLt table** `tools/hip/gfx1151-hipblaslt-100401.txt` (ROCm 7.14.1's hipBLASLt 1.x `100401`), including the prompt shapes
  at `--prefill 16384` (T 16383 / 16384). Setup's own ROCm for gfx1151 (the 7.14.0a20260608 wheels, hipBLASLt 1.4.0) takes
  `tools/hip/gfx1151-hipblaslt-100400.txt`: the same shapes, calibrated against that library (docs/AMD_HIP.md, Tuning table).
- **The expert cache and the RAM budget share the RAM.** For a model with a RAM budget (UD-IQ4_XS, UD-Q4_K_XL) setup writes a number for `--expert-cache` (the RAM less 24 GB less the budget), not `auto`: `auto` counts all the memory the OS can give back at start, and with a 55 GiB budget and a desktop open it took the room the OS needed (#1715, a global OOM on a 128 GB box). The number is in the config's `args`; `--expert-cache N` there sets it. An engine run by hand should pass one too.

## 1. The toolchain (no root needed)

ROCm 7.14.1 for gfx1151 from AMD's TheRock builds, extracted into a folder of your own:

```sh
mkdir -p ~/rocm && cd ~/rocm
curl -LO https://repo.amd.com/rocm/tarball-multi-arch/therock-dist-linux-gfx1151-7.14.1.tar.gz   # 1.7 GB
sha256sum therock-dist-linux-gfx1151-7.14.1.tar.gz   # c40e8f2bd6630a7d11557c762b99c6fa8afb04c9bd0e51ed1675ee1ca24afb00
mkdir install && tar -xzf therock-dist-linux-gfx1151-7.14.1.tar.gz -C install
export SDK=$HOME/rocm/install
export ROCM_PATH=$SDK HIP_PATH=$SDK HIP_PLATFORM=amd
export PATH=$SDK/bin:$SDK/lib/llvm/bin:$PATH
export LD_LIBRARY_PATH=$SDK/lib:$SDK/lib/rocm_sysdeps/lib:$SDK/lib/llvm/lib:${LD_LIBRARY_PATH:-}
```

You also need CMake 3.24+, Ninja, git and a C++ host toolchain with libstdc++ headers (`sudo apt install build-essential cmake ninja-build git`).
The maintainers' box has no system compiler: they point ROCm's clang at a user-space copy of gcc 15 with
`--gcc-toolchain=<dir>/usr` (added to `CMAKE_HIP_FLAGS` below; leave it out when the system has one).

The kernel's amdgpu driver and `/dev/kfd` access (your user in the `render` and `video` groups) are all the GPU side needs.
To let the GPU use most of a 128 GB machine the maintainers' box boots with `ttm.pages_limit=29360128 ttm.page_pool_size=29360128`
(a 112 GiB GTT; the default is about half of the RAM) and `amd_iommu=off`; both are host settings the engine does not need to run,
only to have the room.

## 2. The engine

llama.cpp's `ggml` sources are pinned by this repository: CMake fetches the revision it needs. For an offline build, point
`STRATA_GGML_DIR` at a checkout of exactly that revision.

```sh
git clone https://github.com/VecSzn/PolyStrata.git && cd PolyStrata
cmake -S . -B build-halo -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_PREFILL_MMQ=ON \
  -DCMAKE_HIP_ARCHITECTURES=gfx1151 \
  -DCMAKE_HIP_COMPILER=$SDK/lib/llvm/bin/clang++ -DCMAKE_HIP_COMPILER_ROCM_ROOT=$SDK \
  "-DCMAKE_PREFIX_PATH=$SDK;$SDK/lib/rocm_sysdeps;$SDK/lib/llvm" \
  "-DCMAKE_HIP_FLAGS=--rocm-path=$SDK --rocm-device-lib-path=$SDK/lib/llvm/amdgcn/bitcode"
cmake --build build-halo --target strata -j 8        # about 25 minutes the first time
```

`gfx1151` is the build's default and configures without a warning (the unvalidated warning is for the other architectures). `STRATA_PREFILL_MMQ=ON` builds ggml's MMQ kernels the prompt
experts need. The tests: `cmake --build build-halo -j 8` builds them all, `ctest --test-dir build-halo` runs them;
`hip_prefill_hcd_exact_parity` and `hip_prefill_hipblaslt_gemm` need the table (next section) and skip without it.

## 3. The prompt table, and running

The engine finds the calibration table for its own card on its own: on gfx1151 `STRATA_HIPBLASLT_AUTO=1` is a default (§4) and
the loader looks for `gfx<arch>-hipblaslt-<hipblaslt-version>.txt` beside the binary (dev builds find `tools/hip/` two
directories up; an install looks in `../tools/hip` and `../share/strata`). Set the variable only to point somewhere else:

```sh
export STRATA_HIPBLASLT_TUNING=/opt/strata/tools/hip/gfx1151-hipblaslt-100401.txt
```

The engine accepts a table only for the architecture and the hipBLASLt version named on its second line
(`STRATA_HIPBLASLT_TUNING_V1 gfx1151 100401`: ROCm 7.14.1) and says so at start-up (`prefill gemm: hipBLASLt tuning enabled (164
rows, gfx1151, version 100401)`); `STRATA_HIPBLASLT_AUTO=0` declines the auto-lookup and plain hipBLAS stays in. Re-tuning your
own card: `bin/tune_hipblaslt --case <dtype,T,N,K,ldy> ... --tuning-out out.txt` plus `tools/hip/merge_tuning_rows.py` into the
shipped file (`tests/prefill/tuning_table_coverage_test.cpp` guards the dense prefill shapes across T = 128..16,384). Then run
`strata` with the same arguments as on any other card (the model packs, `--serve`, the settings of [DETAILS.md](DETAILS.md));
a pack of the Unsloth UD-IQ4_XS or UD-Q4_K_XL GGUFs is what the numbers below used.

## 4. What is on by default on gfx1151

At start the engine looks at GPU 0; on a gfx1151 it sets the switches below unless you set them yourself
(`STRATA_GFX1151_DEFAULTS=0` turns the whole table off, and the start-up line names what was set). **Every one of them gave
byte-identical output on the maintainers' box** (the same token ids, 4K / 32K / 64K and four models, and a bitwise harness per kernel)
- with one deliberate exception since halo-opt-6a: the pair `STRATA_PF_GEMM` + `STRATA_HIPBLASLT_AUTO` below is the maintainers'
fast-prefill profile carried into the defaults (docs/HALO-OPT6-STRIX-AUDIT.md Rank 1). It rounds differently from the bare
path (another GEMM k order, tuned hipBLASLt kernels), rides the same KL/ABBA gate the hand-exported profile always had, and
`hip_prefill_q8_inline_parity` checks its new inline-Q8_0 kernel bit-for-bit against the old dequant + WMMA pair. Nothing here
applies to CUDA or to another AMD architecture.

| Switch | What it does |
|---|---|
| `STRATA_GDN_HEAD`, `STRATA_GDN_PP=2`, `STRATA_GDN_CONVL2`, `STRATA_GDN_NOY` | the prompt's gated-delta-net recurrence: four lanes per column, two columns per lane, the convolution and the norms fused |
| `STRATA_HCD_EXACT` | the hyper-connection down projection (N 320, K 10240) in a WMMA kernel that reproduces hipBLASLt solution 1176 / 1177's summation order (`hip_prefill_hcd_exact_parity` checks it bit for bit); it runs only where the table makes hipBLASLt pick one of those two, and says once if it cannot |
| `STRATA_CVEC_FUSE`, `STRATA_PF_PAD` | a steered layer's write, control vector and next norm in one pass; padded GEMM row strides |
| `STRATA_PF_GEMM=1` (halo-opt-6a) | the prompt's FP16 projections on the 128 x 256 WMMA GEMM from `STRATA_PF_GEMM_MIN_T` tokens (default 64, the kernel floor; `STRATA_PF_SWITCH_MIN_T` no longer gates them), with Q8_0 weights dequantized inline in the kernel - no 50-60 MiB/layer FP16 scratch image (`STRATA_PF_Q8_INLINE=0` opts that out). Rounds differently (§5), KL/ABBA-gated |
| `STRATA_HIPBLASLT_AUTO=1` (halo-opt-6a) | resolve the calibration table beside the binary when `STRATA_HIPBLASLT_TUNING` is not exported (§3); no matching file, no change. Rounds differently (§5), KL/ABBA-gated |
| `STRATA_TOPK_REG_MIN_BLOCKS=4096` | the prompt's QSA top-k uses the register kernel from 16K cells of context instead of 28K (the original kernel is slower there; the selected cells are identical, `qsa_topk_parity` checks it) |
| `STRATA_Q8_PACKED`, `STRATA_Q6_PACKED`, `STRATA_MMVF_ROWS`, `STRATA_ATTN_LANECELL` | decode layouts and kernels (packed Q8_0 / Q6_K weights, 4-row BF16 GEMV, one-cell-per-thread attention scores) |
| `STRATA_QSA_DECODE_WMMA=1`, `STRATA_QSA_DECODE_D4=0` | gfx1151 RDNA3.5 WMMA decode attention (`KV_MODE=1`) defaulting to bitwise `i8` WMMA (`STRATA_QSA_DECODE_D4=1` opts into the 4-wave D-split kernel; `STRATA_GFX1151_DEFAULTS=0` disables the whole arch-defaults table) |
| `STRATA_EXPERT_V2`, `STRATA_TSUM`, `STRATA_LFUSE` | the grouped decode experts (IQ3_S / IQ4_NL), single-butterfly warp sums, fewer launches around the shared expert and the KV append |
| `STRATA_GDN_SPLIT`, `STRATA_QFUSE`, `STRATA_PLE_BATCH` | the GDN step over four blocks per head, activation images written by their producers, the PLE key / value projections of a verify window at once |
| `STRATA_SH_STREAM=1` | the shared expert on a second stream beside the routed experts. It is off by default on other AMD cards (#816), but it pays on gfx1151: decode +1.8% (UD-IQ4_XS) and +6.7% (UD-Q4_K_XL) at 8K |

## 5. What is not on by default (it changes bits)

These are faster on gfx1151 and **round differently** from the default path (a different summation order or a half-precision
intermediate), so they are opt-in and the maintainers gate them with KL against the default (`STRATA_PF_SWITCH_MIN_T=4096` keeps
the short prompts on the default numerics, since these pay on long ones). `STRATA_HC_UPMIX` on gfx11 now follows hipBLASLt
solution 1177's K-order (`include/strata/prefill/hc_upmix_order.hpp`) and `prefill.cpp` only takes it when the tuning table
makes the default bf16 projection pick 1177 (`Gemm::bf16_upmix_exact`), so a different table falls back instead of changing
bits. On HIP it also fails closed when compiled without hipBLASLt or when `STRATA_HIP_PROMPT_F16=1` is active (the fused
kernel expects a BF16 activation image), falling back to the default pair. The maintainers' fast configuration sets all of them:

```sh
export STRATA_PF_FUSED=1        # the prompt experts on the matrix cores (IQ2 / IQ3 / IQ4_XS gate/up, Q2_0 / IQ4_NL / Q8_0 down)
export STRATA_HC_UPMIX=1        # the hyper-connection up projection with its epilogue (on gfx11 this reproduces hipBLASLt solution 1177's K order and is skipped unless the loaded table picks 1177; otherwise it keeps the default pair's bits)
export STRATA_PA_FAST=1         # the prompt attention with single FP16 q and p
export STRATA_HIP_WMMA=1        # the prompt attention on matrix cores
export STRATA_SELECT_WMMA=1     # the block scorer on matrix cores
export STRATA_HC_Q8=1           # the hyper-connection read from the GGUF's own Q8_0 projections
export STRATA_PF_SWITCH_MIN_T=4096   # gates the hyper-connection and padding switches only; the dense WMMA GEMMs run from
                                     # their own floor, STRATA_PF_GEMM_MIN_T (64), and are a gfx1151 default since
                                     # halo-opt-6a - like STRATA_HIPBLASLT_AUTO (§4), so this list no longer needs them
export STRATA_PREFILL_STREAM_MIN=128   # prompt reads of 128-1,023 tokens on the fused experts too (below)
```

`STRATA_PF_FUSED=1` reaches only chunks of `STRATA_PREFILL_STREAM_MIN` tokens or more (1,024 by default, the floor measured on
a discrete card, where a smaller chunk does not pay for streaming every expert); a smaller read runs its experts through MMQ.
With every expert in the unified memory nothing streams, and MMQ is the slow part: an agent's turn - a tool result of ~1,000
tokens on a cached conversation - read in 3.1-6.0 s at 1,024 and 0.9-2.5 s at 128 (C2T8, `--no-prefill-borrow`; 12-turn
replay 3.4 -> 2.1 s per turn). Its output is the fused path's, which reads of 1,024 tokens or more already take; it is not
under `STRATA_PF_SWITCH_MIN_T`, which gates only the hyper-connection and padding switches. A UD-Q4_K_XL or other K-quant
pack takes the fused experts only with `STRATA_PF_FUSED_KQ=1` as well.

`STRATA_PF_F16=1` (gfx11 only; add it to the list above) runs the covered prompt experts on the F16 matrix cores instead of
the int8 ones: K-quant gate/up and Q5_1 down (with `STRATA_PF_FUSED_KQ=1`), IQ2 / IQ3 / IQ4_XS gate/up, Q2_0 / IQ4_NL / Q8_0
down. One layer, 16,384 tokens: Q4_K / Q5_1 85.3 -> 53.5 ms, IQ3_S / IQ4_NL gate/up 11.65 -> 9.87 and down 6.11 -> 4.71 ms.
It rounds differently from the int8 kernels. First-token KL against a run with no switches, 12 natural-text prompts of
1.5K-24K tokens (PolyStrata's own docs and sources), top-1 the same in 12 of 12: UD-Q4_K_XL mean 0.0068 (median 0.0021) against
0.0031 (0.0024) for `STRATA_PF_FUSED=1 STRATA_PF_FUSED_KQ=1` without it; UD-IQ4_XS 0.0085 (0.0036) against 0.0068 (0.0032). One
1.5K prompt carries most of the Q4_K_XL mean (0.049).

`STRATA_REFILL_PARTS=1` (opt-in, exact; HIP and CUDA, a GGUF read in place) refills the expert-cache slots a prompt borrowed straight from the GGUF mapping (an expert's gate, up and down tensors) instead of through an assembled 4 MB copy per expert: the same bytes in the slot (checked against the assembled blob on 162 slots), 0.1 to 0.3 s less at the end of a prompt; gfx1151, UD-Q4_K_XL and UD-IQ4_XS: a 4K-8K prompt +2.3% to +3.5%, 32K +1.1%. It is not in the table above because only gfx1151 has measured it. **Documentation veracity caveat (2026-12-30, card `4926cb`):** this claim was measured on a non-resident/file-backed configuration; under the live Q4_K_XL arms (`--expert-cache 10240 --expert-cache-per-layer --resident-experts`) all 1140/1140 lendable experts are pinned, `blob_parts()` returns 0, and `STRATA_REFILL_PARTS=1` is a no-op (refill trace 29.7 vs 29.8 ms; exactness PASS, no config promotion; report node3 `~/scratch/unbiased-halo/4926cb-refill-parts-prep/results/REPORT.md`).

Two engine flags help on long contexts and are not Strix-specific: `--mtp-window 8192` (the draft layer attends to the last 8,192
cells: 64K output +3.5%, 32K -0.4%) and `--spec`, `--lookup-chain`, `--mtp-q4` (see [DETAILS.md](DETAILS.md)).

## 6. Measured

Ryzen AI Max+ 395 (128 GB, gfx1151), the maintainers' fast configuration of section 5 on top of the defaults of section 4, `--spec 4`,
`--mtp`, `--lookup-chain 3`, `--mtp-q4 all`, `--prefill 16384`, int8 KV, all experts in the unified memory. Prompt tok/s is
(prompt tokens - 1) / prompt time, output tok/s is the tokens / decode time; medians of 3 runs, one fresh process per run, the two
engines interleaved. "Before" is the maintainers' earlier engine branch (the same switches set by hand), "now" is this release.
Every pair printed the same token ids.

| Model | Context | Prompt before -> now | Output before -> now |
|---|---|---|---|
| UD-IQ4_XS | 8K | 1,212 -> 1,293 (+6.7%) | 51.7 -> 53.8 (+4.0%) |
| UD-IQ4_XS | 128K | 1,241 -> 1,320 (+6.4%) | 49.3 -> 51.4 (+4.2%) |
| UD-Q4_K_XL | 8K | 1,136 -> 1,169 (+2.9%) | 50.6 -> 52.6 (+3.9%) |
| UD-Q4_K_XL | 128K | 1,220 -> 1,248 (+2.4%) | 41.6 -> 43.3 (+3.9%) |
| IQ3_S | 8K | 1,202 -> 1,242 (+3.4%) | 56.2 -> 59.7 (+6.3%) |
| IQ3_S | 128K | 1,254 -> 1,312 (+4.6%) | 40.6 -> 42.8 (+5.5%) |
| IQ3_XXS | 8K | 1,237 -> 1,238 (+0.1%) | 48.8 -> 51.5 (+5.6%) |
| IQ3_XXS | 128K | 1,259 -> 1,252 (-0.6%) | 48.4 -> 50.9 (+5.1%) |

UD-IQ4_XS at 4K / 32K / 64K (5-6 interleaved pairs): prompt +9.2% / +6.0% / +5.3%, output +5.0% / +3.9% / +4.6%.
IQ3_XXS at 8K was measured again with 6 interleaved pairs (an earlier 3-run set had read 5% low while other jobs shared the GPU): prompt equal, output +5.6%. With the defaults off the same build's prompt is 8% lower (1,137), so the table helps there too.

### Re-measured on the merged 0.1.40 code

The same box and method, no environment switches at all (the arch defaults only), on the final merged tree. 4 interleaved pairs per cell,
medians; "j" is the build of the table above (the Aurora port before the other 0.1.40 work was merged), "merged" is the release
code. Every run printed the same token ids, and the ids also match `strata-int29` (the v4.2 config) on UD-IQ4_XS and UD-Q4_K_XL at
a8 / 4K / 64K.

| Model | Context | Prompt j -> merged | Output j -> merged |
|---|---|---|---|
| UD-IQ4_XS | 8K | 1,260 -> 1,159 (-8.0%, spread 1,070-1,320) | 53.94 -> 53.14 (-1.5%) |
| UD-IQ4_XS | 128K | 1,317 -> 1,299 (-1.4%) | 51.38 -> 50.72 (-1.3%) |
| UD-Q4_K_XL | 8K | 1,163 -> 1,104 (-5.0%, spread 890-1,240) | 52.66 -> 50.47 (-4.2%) |
| UD-Q4_K_XL | 128K | 1,252 -> 1,211 (-3.3%) | 43.28 -> 42.64 (-1.5%) |
| IQ3_S | 8K | 1,283 -> 1,265 (-1.4%) | 59.81 -> 59.10 (-1.2%) |
| IQ3_S | 128K | 1,311 -> 1,310 (-0.1%) | 42.74 -> 42.09 (-1.5%) |
| IQ3_XXS | 8K | 1,127 -> 1,212 (+7.6%) | 51.64 -> 50.95 (-1.3%) |
| IQ3_XXS | 128K | 1,252 -> 1,250 (-0.1%) | 50.88 -> 50.22 (-1.3%) |

The prompt numbers at 8K swing by more than the differences (other jobs share this box), so read them as unchanged. The output
column moved by a steady -1.2% to -1.5% (-4% on UD-Q4_K_XL at 8K, where the default arm also had slow runs): since 0.1.39 the
shared-expert stream fork is off by default on HIP (#816). It overlaps the shared expert with the routed experts on a second
stream and does help on gfx1151, so 0.1.40 turns it on there by default (section 4). It changes no bits (same ids). 4 interleaved pairs at 8K, merged
code with the fork off -> on: UD-IQ4_XS output 53.1 -> 54.05 (+1.8%), UD-Q4_K_XL 49.5 -> 52.8 (+6.7%, the default arm ranged 46.0-52.1),
prompt unchanged. With the fork on, the merged code's output is at or above the j build's (IQ4_XS 54.05 vs 53.94).

## 7. ROCm 10.2.0 (TheRock), `amd-ttm` shared memory, and Ubuntu 26.04 kernel pin

The `Makefile`, `cmake/hip_backend.cmake`, and `tools/amd_audit/` resolve the ROCm prefix dynamically in order:
`ROCM_PATH` -> `HIP_PATH` -> `~/rocm/install` -> `/opt/rocm/core-10.2` -> `/opt/rocm`.
Keeping `~/rocm/install` ahead of `/opt/rocm/core-10.2` isolates existing ROCm 7.14.1 production builds while letting a canary
opt in with `ROCM_PATH=/opt/rocm/core-10.2`:

```sh
# Zero-GPU preflight: verifies compiler, hipblaslt-version.h, Tensile .dat / .dat.zlib catalogs, and tuning table status
python3 tools/hip/rocm_preflight.py --rocm-path /opt/rocm/core-10.2 --arch gfx1151

# Isolated ROCm 10.2.0 / HIP 7.17 canary build (keep HSA_OVERRIDE_GFX_VERSION unset)
env -u HSA_OVERRIDE_GFX_VERSION \
  ROCM_PATH=/opt/rocm/core-10.2 \
  cmake -S . -B build-hip-102 -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_PREFILL_MMQ=ON \
    -DCMAKE_PREFIX_PATH=/opt/rocm/core-10.2 \
    -DCMAKE_HIP_COMPILER_ROCM_ROOT=/opt/rocm/core-10.2 \
    -DCMAKE_HIP_COMPILER=/opt/rocm/core-10.2/bin/amdclang++ \
    -DCMAKE_HIP_ARCHITECTURES=gfx1151
cmake --build build-hip-102 --target strata strata-device tune_hipblaslt -j 8
```

- **Compiler & target:** Use clean HIP 7.17 `amdclang++` with `--offload-arch=gfx1151` (set via `-DCMAKE_HIP_ARCHITECTURES=gfx1151`) and leave `HSA_OVERRIDE_GFX_VERSION` unset so native `gfx1151` code objects and runtime checks match.
- **hipBLASLt 1.5.0 (`100500`) & Tensile catalogs:** TheRock ships Tensile libraries as zlib-compressed msgpack catalogs (`.dat.zlib`, or zlib-flagged `.dat`) alongside `.co`/`.hsaco` code objects under `$ROCM_PATH/lib/hipblaslt/library/gfx1151/`. `tools/hip/rocm_preflight.py` accepts uncompressed `.dat`, `.dat.zlib`, and zlib-compressed `.dat` files and verifies decompression integrity. `tools/hip/gfx1151-hipblaslt-100500.txt` currently carries only 32 rows; re-calibrate on the target GPU with `tune_hipblaslt --workspace-mib 32` and merge before promoting ROCm 10.2.0.
- **Startup diagnostics:** On HIP builds, `strata`, `strata-device`, and `strata-ik2` log `target=`, `hip_runtime=` (`hipRuntimeGetVersion`), `hip_driver=` (`hipDriverGetVersion`), and `ROCM_PATH=` at startup so benchmark receipts record the exact runtime stack. `tune_hipblaslt` logs `hip_driver_version` alongside `hip_runtime_version` and `hipblaslt_version`.
- **`amd-ttm` / GTT shared memory (128 GB UMA):** On the gfx1151 Strix Halo host, unified GPU memory is backed by the Linux TTM/GTT pool. Check the active cmdline and modprobe limits before large expert-cache runs (the live gfx1151-host reference boot line uses `amd_iommu=off amdgpu.gttsize=112640 ttm.pages_limit=28835840 kho=off` with `/etc/modprobe.d/amdgpu-ai.conf` setting `options amdgpu gttsize=117760` and `lockup_timeout=60000`). Do not mix arbitrary `ttm.pages_limit` changes into an ABBA toolchain comparison.
- **Ubuntu 26.04 kernel pin guardrail (`7.0.0-56-generic`):** Keep Strix Halo hosts pinned to kernel `7.0.0-56-generic` while running ROCm 10.2.0 canary validation. Confirm `uname -r` reports `7.0.0-56-generic` before taking GPU receipts; do not upgrade or switch kernels mid-ABBA.
