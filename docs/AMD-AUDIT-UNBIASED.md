# AMD/HIP audit, answered on this fork (v0.3.3)

The upstream fork published a static audit of its AMD path (`docs/AMD-AUDIT.md`, 44 rows, verdicts
`OK / RISK / VERIFY / MISSING / N/A`) and explicitly made no changes: *"Every candidate fix I found needs a
ROCm header or a compile to certify."* This document re-derives every RISK, VERIFY and MISSING row against
*this* tree (which permanently diverged at v0.2.0 and carries both HIP targets), certifies each claim against
the headers of the ROCm actually installed here (HIP 7.14, gfx1151 measurements at ROCm 7.14.1), and records
what was fixed, what was proven a no-op, and what stays open until a box exists to certify it.

Header/flag claims below were checked against the installed `hip_runtime_api.h`, `amd_hip_fp16.h`,
`hipblas.h` and `rocblas` headers, and against `rocminfo` on the gfx1151 machine - the thing the audit's own
environment (no `hipcc`) could not do.

## The rows, answered

| Row | Verdict upstream | Verdict here | Basis and action |
|---|---|---|---|
| 5 - NVFP4 MMQ translation units compiled as HIP | RISK | **no-op here** | This tree builds `strata_mmq` (incl. `mmq_nvfp4_w4a8.cu`) only inside `if(STRATA_ENABLE_CUDA)` (CMakeLists.txt:1589/1601), and `moe_mmq.cu` guards the NVFP4 entry points out of HIP (272/339: *"no NVFP4 MMQ on HIP"*). The HIP/RDNA build never sees those units. |
| 7 - two compat header sets drifting | RISK | **confirmed, contained** | `include/strata/hip_compat/` (RDNA, force-included) and `include/strata/platform/hip_compat/strata_hip.h` (gfx906/MI50, include-path only) both exist here too, by design: they target different wave sizes and different ROCm generations. Row 21 below was one real drift; the rest of the surface was diffed name-by-name. |
| 8 - spin-wait host memory coherence | RISK | **OK for the shipped target, documented** | `cudaHostAlloc(Mapped\|Portable)` maps straight onto `hipHostMalloc` with no `hipHostMallocCoherent` (HIP has `hipHostMallocCoherent` 0x40000000 / `hipHostMallocNonCoherent` 0x80000000 and documents that they *override* `HIP_HOST_COHERENT`). Forcing coherent here would be wrong: on the gfx1151 SoC `rocminfo` shows the CPU agent's pools as `FINE GRAINED` by default (cache-coherent APU), the verify windows' mapped words are additionally guarded by `std::atomic_thread_fence` plus the ring's payload checksum (which exists precisely for GPUs whose ring could overtake its payload - the Arc A770 measurement in `elementwise.hpp`), and `hip_handoff`/`hip_mapped_alias` cover the path on real hardware. The gfx906 platform shim *does* force the coherent flag - that fix is MI50-specific and must not be lifted onto RDNA/APU. Recorded as a comment at the mapping site (`hip_compat/cuda_runtime.h`). Related: `hipDeviceScheduleBlockingSync` is documented as a *synonym for Yield* on ROCm, so `poly/engine.cpp`'s `cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync)` means "yield-like", not CUDA blocking-sync; `remote_experts.cpp` already carries a HIP-only spin branch because CUDA's `cudaInitDevice(ScheduleSpin)` has no HIP equivalent. |
| 12 - `CUDART_VERSION` undefined on AMD | VERIFY | **confirmed, by design** | Nothing defines it on either HIP target, so features keyed on it stay off silently. Accepted: this fork's gates use `__HIPCC__`/`HIP_VERSION_MAJOR`/`STRATA_HIP_ARCHS`, not `CUDART_VERSION`. |
| 21 - hipBLAS 0.x branch missing cuBLAS names | MISSING | **fixed** | See below. |
| 23-29 - wave64 butterflies under wave32 | RISK | **gates confirmed, tripwire added** | Every width-64 `__shfl_*` site is compile-time gated: `router_top10.cu` (inside `#if defined(STRATA_HIP_GFX906)`, `__launch_bounds__(64)`, documented bit-identical), `iq_kernels.cu` `row_dot64` (`STRATA_EXP_LAYOUTS = defined(STRATA_HIP_GFX906) \|\| !defined(__HIPCC__)`, with `__trap()` in the impossible branch), `native_mmvq.cu` (gfx906 region). `fused_gr.cu` refuses `prop.warpSize != 32` outright, and `qsa_decode_attn.cu` enables its PRE75 kernel only for `gfx906 && warpSize == 64`. There is no `__AMDGCN_WAVEFRONT_SIZE` macro in HIP 7.14 to misread, and no `_sync` call site passes a width above 32. What was missing was protection against *future* widening: `hip_compat/intrinsics.hpp` now carries `require_wave32_width()` beside the existing `require_full_wave_mask()` - a width above 32 on this wave32 side traps at entry instead of silently double-summing the wave. Call-site widths are compile-time constants, so the check folds away in every real kernel. |
| 29 - PRE75 block nesting | VERIFY | **verified as-is** | `#define STRATA_ATTN_PRE75_BUILT`/`#if` at 466/468 close at 696 at depth 0 - the block is whole, `pre75_attn()` returns `env == 1 \|\| cc[dev] == 2` on HIP versus `cc < 75` on CUDA, and `STRATA_ATTN_PRE75=0` A/B-kills it. No change. |
| 33 - `kFullMask = 0xFFFFFFFFu` at wave64 | VERIFY | **no-op, by the gfx906 shim's warp contract** | `sampler.cu` *is* built at wave64: it sits in the unconditional `strata_kernels` source list (CMakeLists.txt:384) and `STRATA_HIP_GFX906` forces `STRATA_ENABLE_CUDA=ON` (CMakeLists.txt:60), so every CUDA target compiles as it is from the same `.cu` set - the sampler and its full-mask sites included. The no-op is the shim, not the source set. `sampler.cu:27`'s `<cuda_runtime.h>` resolves to `platform/hip_compat/cuda_runtime.h`, which is what the gfx906 block puts first on the include path (CMakeLists.txt:167/170/171), and therefore to `strata_hip.h`: that defines `HIP_DISABLE_WARP_SYNC_BUILTINS` (15-17) *before* `hip/hip_runtime.h` - exactly the gate ROCm uses to withhold its own wave64-wide mask builtins (the installed `hip/amd_detail/amd_warp_sync_functions.h` opens the family at 14 and closes it at 702) - and then maps every `__shfl_*_sync(mask, var, delta/lane, ...)` onto plain `__shfl*` with `STRATA_SHFL_W()` defaulting to width 32 while the 32-bit mask is discarded (197-205). A CUDA warp there is a logical 32-lane half of the wavefront, which is the contract stated in that header's own comment (7-12). Every one of the sampler's 28 shuffle sites is 3-argument (`__shfl_down_sync` 18, `__shfl_sync` 8, `__shfl_xor_sync` 2; raw `0xFFFFFFFFu` at 186-201/264-289/385-398/633-645, `kFullMask` at 488-550/926-955/1073-1074) and none passes a width, so all of them keep NVIDIA's warp-32 semantics and reduction order at wave64. The file never reads `warpSize`, and its lane indices are 32-based by construction - `threadIdx.x >> 5` / `threadIdx.x & 31` (192/265/389/622/726, 508/678/915) or plain `threadIdx.x` in a `__launch_bounds__(32)` single-warp block (808/877/972/1040) - matching the forced width; it uses no ballot or `__activemask`, so the half-mask mapping at 213-214 is outside its surface. The genuinely wave64-native kernels are the compile-time-gated ones in row 23-29, and the new width tripwire in `hip_compat/intrinsics.hpp` is the standing guard on the wave32 side. |
| 41 - `make_half2` / `__ldcs` on HIP | VERIFY | **cleared** | `make_half2` is defined by the installed `amd_hip_fp16.h:404` (used by `q8_1_finite.hpp` and the hy4flash MLA path), and `__ldcs` is sidestepped on HIP by construction: `native_mmvq.cu` loads through `__builtin_nontemporal_load` under `__HIPCC__` (the `__ldcs` overloads for `__half`/`__half2` are plain loads anyway). |
| 42 - `__ldcs` semantics | VERIFY | **cleared** | Same construction as row 41; the persistent-Q8 path's measurement record is in the file's own comment. |
| 43 - sycl-era declarations with no definition | MISSING | **fixed (delete)** | This fork has no SYCL backend (`sycl/` gone, `STRATA_GPU_SYCL` referenced nowhere), so the leftovers were pure drift traps: `doorbell_plain_payload` (its comment documented an Arc A770 measurement, kept in git history) is deleted from `include/strata/kernels/elementwise.hpp`. The rest of the row's inventory (`native_q6_k_is_planar*`, `native_router_top10_multi_ne`, `capture_segments`, `gu_max_mean`) does not exist in this tree at all - except `xmx_moe.hpp`, which is a whole unreferenced header, left in place as inert and flagged for a future slim-down. |

### Row 21 in detail - the legacy hipBLAS branch

The shim's `#if hipblasVersionMajor == 0` branch maps cuBLAS onto rocBLAS directly (Ubuntu 22.04's hipBLAS
0.54 has no workspace API or compute-type enum). It is compiled by *no machine in the fleet* - every node is
hipBLAS 1.x or later - while 0.54-era boxes remain a supported install, so the two branches had drifted
exactly the way the audit predicted. Diffing the branch name-sets against every cuBLAS symbol this tree
actually uses, the legacy branch was missing **six** names:

| Name | User (compiles under HIP) | Mapping now |
|---|---|---|
| `cublasSgemv` | `src/ik2/ik2_draft.cu` ("fold b") | `rocblas_sgemv` - 12 arguments, identical list to cuBLAS (certified against the shipped `rocblas-functions.h`) |
| `CUBLAS_COMPUTE_32F_PEDANTIC` | `src/ik2/ik2_main.cu` extent GEMM | `rocblas_datatype_f32_r` (the era accumulates FP32 only, which is what PEDANTIC asks for) |
| `CUBLAS_GEMM_ALGO2` | `src/prefill/gemm.cu` FP16 retry (CUDA-only today) | `rocblas_gemm_algo_standard` (one algorithm in the era) |
| `cublasGemmAlgo_t` | same | `typedef rocblas_gemm_algo` |
| `CUBLAS_STATUS_INTERNAL_ERROR` | same | `rocblas_status_internal_error` |
| `CUBLAS_TENSOR_OP_MATH` | `src/hy4flash` math-mode call | `CUBLAS_DEFAULT_MATH` (no math modes in the era; the NVIDIA-era caller never selects it on AMD) |

For branch parity, `CUBLAS_COMPUTE_32F_FAST_TF32`, `CUBLAS_PEDANTIC_MATH` and `cublasComputeType_t` (the
three the 1.x branch alone had) also got era-honest legacy mappings; the duplicate `cublasSgemm` /
`cublasSgemmStridedBatched` defines in the 1.x branch were dropped. The era's `rocblas_gemm_ex` /
`rocblas_gemm_strided_batched_ex` take `rocblas_datatype compute_type` (as the shipped header still does), so
the existing inline wrappers pass their compute type correctly and were left alone.

**The fix is gated permanently**: `tests/hip/hipblas_legacy_branch.cpp` (registered as
`hip_hipblas_legacy_branch` in the HIP test set) compiles the shim's legacy branch against a pinned fake of
the 0.x-era rocBLAS (`tests/hip/fake_hipblas0/`, enum values mirrored from the shipped `rocblas-types.h`:
operations 111/112, datatypes 150/151/152/168, statuses 0/1/2/6/11, `algo_standard` 0x0) and asserts every
name above exists with the exact cuBLAS argument list. It is host-only - it runs on CPU-only nodes too.

## Mining results (upstream prefill/drafter work)

- **Prompt chunk learner (`Strata-HotRod` `11209781`) - evaluated, not ported.** The design (opt-in
  `STRATA_PREFILL_CHUNK_LEARN=1`, whole-or-nothing `<pack>/prefill-chunk.txt`, two-chunk probe settle, the
  key extended with context/KV-residency/batch/draft, `b <= 0` meaning "no cap") is sound and lands on
  machinery this fork already has (`prefill_auto_cap`, `host_limits::auto_chunk_cap`, the `#1630` cap
  filters). But the commit states *"Not compiled or run"*, and its own doc lists what blocks default-on even
  there: no Qwen3.8 prompt-time measurement, one cold start per arm, decode within noise. Porting it now
  would add an unmeasured knob to the prompt path that must not move the deterministic-prefill result v0.3.2
  just pinned; it belongs in the operator benchmark window with the rest of the prefill A/B battery.
- **`strix-llama.cpp` #336 (Qwen4exp `shared_head_norm`) - already satisfied.** This tree's loaders consume
  the sidecar head directly: `q36_engine.cu:1095` (`m.mtp_shnorm = f32(L(l, "nextn.shared_head_norm.weight"))`)
  and `poly/engine.cpp:1778-1779` (present-or-absent). There is no `qwen4exp.cpp` and no unconsumed-tensor
  abort to dodge.
- **#337 (DFlash2 Inkling-2-Mini converter backport) - not applicable.** Converter-side (`conversion/qwen.py`,
  new GGUF key `selector_softcap_after_correction`, Inkling loop-visit arithmetic, codebook vocab slicing).
  This fork has no DFlash/`selector_softcap` path; Inkling lives in `src/ik2` + the strata-inkling tree.
  Worth revisiting if a DFlash drafter is ever adopted.
- **#325 (gfx1151 MoE prefill/decode) - open PR, mine its facts not its code.** It is still *open* (20
  commits on ggml-cuda paths this fork does not build). Transferable facts recorded for the prefill backlog:
  `__builtin_amdgcn_wmma_f32_16x16x16_f16_w32` is the gfx1151 WMMA intrinsic; the device check is
  `cc == GGML_CUDA_CC_OFFSET_AMD + 0x1151`; their routed-Q6_K superblock layout is 210 B per (row, 256-K
  superblock) with the 16-bit tile-index guard `n_used > 64 || (T * n_used) >> 16 >= 1024`; "4 lanes per
  thread, 16 waves" measured best at depth 4096. Candidates for `src/prefill/moe_f16_kq.cu`/`moe_fused*.cu`
  under the same "zero KLD/greedy regression" bar as always.
- **#326/#338 (HRX backend + hrx-system pin bump) - not portable here.** #326 is a 36k-line `.loom` kernel
  drop for AMD's HRX/NPU stack (partition barriers, prescaled FP16 activations, 256-query chunking, MoE-gated
  tiles); this fork targets the iGPU, has no HRX backend, and the readable kernel *cards* carry no numeric
  recipe that survives without the `.loom` runtime. Recorded as design reading for gfx1151 prefill chunking;
  nothing to port.

## Additional HIP audits requested (pool / completion spin / zero-copy)

- **Elastic pool (`--pool_backing=fixed` analogue): nothing to fix.** Every weight and KV allocation on the
  strata and ik2 serve paths is a single upfront `cudaMalloc`-family call sized from the model window at
  load; there is no `hipMallocAsync`/managed/`hipMemPool` use in `src/` and no realloc-style growth in the
  engines (grep: no `MallocAsync|MemPool|Managed` hits in the serve paths). The known host-side growth (KV
  host mirror, expert staging) is sized at attach. No 4-8% elastic-pool class penalty is possible on this
  tree; UMA residency is the shipped configuration.
- **Completion wait: spin policy already per-path.** `remote_experts.cpp` holds the HIP-only spin branch
  (row 8 note), the doorbell path never blocks on an event (host spin with `_mm_pause` over mapped memory),
  and `hipDeviceScheduleBlockingSync`-style yields are known-synonym (row 8). A measured per-token dispatch
  sweep (`hipEventCreateWithFlags(DisableTiming)` vs doorbell spin vs `hipStreamSynchronize`) is a
  benchmark-window item, not a code change.
- **Zero-copy accounting.** The strata doorbell serve loop reads its window results straight from mapped
  memory (`((volatile int32_t*) h_out_)[t]`, verify.cpp:3113) - no `cudaMemcpy` sits in the token loop, and
  sampling is native/GPU-side, so per-token host traffic is the mapped words only. All 18 `cudaMemcpy` sites
  in `verify.cpp` are request-level setup (logit bias, slot tables), profiling counters, an `atexit` route-
  resident diagnostic and a `STRATA_DBG_NAN` debug dump; expert streaming is pinned and batched. The ik2
  engine is genuinely copy-heavier per step (expert `probs`, `heat`, and logits-slice readbacks in
  `ik2_main.cu`) - the honest per-token byte count there belongs to the A/B battery, not to a static grep.
  Neither engine uses pageable burst copies.
- **`.loom` prefill patterns**: see #326 above - design reading recorded, port list empty for this backend.

## Certification record

- Legacy-branch test: passes natively (`g++ -std=c++17`, host); negative control (the `cublasSgemv` define
  stripped from a mirrored shim tree) fails the compile on `cublasSgemv` - see the jig receipt in the task
  handoff. Repro: mirror `include/strata/hip_compat` + `tests/hip/fake_hipblas0` + the test into a tree,
  compile the test with `-I <fake> -I <shim>`, rerun after deleting one `#define`.
- Width tripwire: proven at the device-IR level (the width-64 kernel lowers `llvm.trap` into its entry, the
  width-32/width-8 kernels do not), against the *pre-patch* header as negative control, compiled with
  `--cuda-device-only -S -emit-llvm -O2 --offload-arch=gfx1151` - compile-only, no GPU work, so it never
  touches a resident service. The standing guard is vendored at `tools/amd_audit/check_wave32_tripwire.py`
  with its probe at `tools/amd_audit/wave32_probe/probe.cu`; re-run with
  `python3 tools/amd_audit/check_wave32_tripwire.py <repo>` (or ctest's `amd_wave32_tripwire`, which
  skips with exit 3 on a node without a HIP 7.x clang and never reports FAIL). Toolchain note: pass
  `--offload-arch` alone on a ROCm 6.2-era clang (18.0.0git rejects `--offload` together with `--offload-arch`: *"option
  '--offload-arch' cannot be specified with '--offload'"*); a HIP 7.x clang accepts both. Either way a
  toolchain that cannot compile reports SETUP ERROR and exits 3, so an old clang never reads as a FAIL.
- Row-33 basis: every citation in that row is asserted against the tree *at the cited line* by
  `tools/amd_audit/check_row33_basis.py` - the `strata_kernels` source list containing `sampler.cu`, `STRATA_HIP_GFX906`
  forcing `STRATA_ENABLE_CUDA=ON` and putting `platform/hip_compat` first on the include path, the shim's
  `HIP_DISABLE_WARP_SYNC_BUILTINS` guard and its width-32 `__shfl_*_sync` mapping, the sampler's 28
  widthless shuffle sites and 32-based lane indexing, and ROCm's own gate at
  `amd_warp_sync_functions.h:14`/`:702`. Re-run with `python3 tools/amd_audit/check_row33_basis.py <repo>`
  (or ctest's `amd_row33_basis`). Four negative controls, each failing with the invariant named:
  `sampler.cu` dropped out of the source list (the world where the *old* wording would have been right),
  the shim's builtin gate removed, a sampler shuffle site given an explicit width, and
  `STRATA_SHFL_W_DEFAULT(...) 32` flipped to 64. Receipts in the task handoff.
- Full HIP builds (`strata-hip` + `ik2-hip`, tests ON) and `make test` on the gfx1151 machine: results in
  the task handoff (never stopping the resident engine).
