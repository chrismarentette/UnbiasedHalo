# 2d5d02 CPU-lane expert layout/prefetch/alignment (RO)

Date: 2026-12-30 (UTC)

## Verdict

**No code change.** The CPU-spilled expert path already consumes GGUF rows in place through
block-decode-once multi-token kernels with software prefetch enabled by default. No exact-equivalent
layout/alignment/prefetch change was found with enough expected upside to justify a new repack/alignment
path without node2 evidence. No arithmetic, dequant order, quantization, or accumulation-order change.

## Inspected

- `src/kernels/cpu/iq_avx2.cpp`, `src/kernels/cpu/iq_avx2_rows.inl` (IQ2_XXS/XS, IQ2_S, IQ3_XXS/S,
  IQ4_XS, IQ1_M): exact ggml-order rows, decode each weight block once per call and apply it to every
  token; activations are already in the Q8_K block layout (no per-token copy/interleave needed).
  Software prefetch is default-on at 2048 bytes (`STRATA_IQ_PREFETCH`, two cache lines per block) and
  the VNNI/gather paths keep the same arithmetic.
- `src/kernels/cpu/iq_avx512.cpp`: same exact rows in 512-bit lanes with default 2048-byte prefetch;
  IQ1_M precomputes the activation pair sums once per call.
- `src/dsv41/ds4_gg_cpu.cpp`: CPU lane dispatches directly to `iq512x_rows` / `iq256x_rows` when exact
  self-check passes, otherwise ggml-cpu's in-place `vec_dot`; gate/up and down streams are contiguous
  row ranges, no hidden copy or padding.
- `src/dsv41/ds4_gguf_cpu.cpp`, `src/dsv41/ds4_mx_kern.inc`: MXFP4 int8 activations are already laid out
  in 4-block quads; rows decode each 8-block group once for all tokens/activations. Prefetch is opt-in
  only via `DS4_MX_PF` (default 0), and each group prefetches one cache line of the 136-byte group.
  This is the only small prefetch gap observed, but MXFP4 is not the dominant IQ CPU-lane case in the
  DSV4.1 CPU lane notes (`docs/DEEPSEEK41.md`) and it is a tuning change needing node2 A/B.
- `src/kernels/cpu/native_expert.cpp`, `src/kernels/cpu/expert.cpp`, `src/kernels/cpu/expert_layout.cpp`:
  native GGUF-form row dispatch already uses bit-exact multi-token IQ/NVFP4/Q2 rows; geometry is
  ggml row bytes and blobs are read in place (no extra alignment copy).
- KV cache layout is independent of expert-weight layout; no CPU expert-lane coupling found.

## Why no layout repack

The expert blobs are mmap/store-backed and read in place. A 64-byte row/interleaved expert copy would
add a full-weight repack and additional memory footprint/bandwidth for no proven gain, while the hot
kernels use unaligned loads and already prefetch at >2 KB ahead. Any such copy would be a new storage
contract, not a minimal exact patch.

## Optional future candidate (not implemented)

If a bounded node2 CPU-lane window is allocated, preregister a tuning-only A/B of prefetching both
cache lines of each MXFP4 8-block group and enabling `DS4_MX_PF` (e.g. 1024/2048 bytes) in
`ds4_mx_kern.inc`. Bitwise output is unaffected by prefetch; parity can be checked with existing host
row tests and expert parity. Expected upside is bounded and unmeasured, hence not implemented here.
