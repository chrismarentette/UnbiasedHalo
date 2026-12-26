# Strix Halo (`gfx1151` + Dual-CCD Zen 5) Prefill HIP Graphs, Zero-Copy UMA & `gufo`/`hrx-loom` Ability Audit (`halo-opt-6`)

Read-only deep-optimization research audit, 2026-12-18 (zero GPU load). Target hardware: AMD Ryzen AI MAX+ 395 (`2x Zen 5 CCD`, `2x32 MiB L3`, `32` logical CPUs, Radeon 8060S `gfx1151`, `40` CUs / `80` SIMDs, `Wave32`, `32 MB` MALL, `256 GB/s` coherent LPDDR5X UMA, `~117.2 GiB` GTT + `2 GiB` VRAM carve-out). Baseline tree: `UnbiasedHalo` `HEAD` (`5554824`).

---

## 1. Executive Summary & Ranked GO / DEFER Matrix

**Headline finding:** The single largest uncaptured performance lever on Strix Halo is **not** monolithic prefill HIP graph capture (which yields `~1%` at `>=2k` tokens while risking ROCm `7.14.1`'s `8192`-node graph hang) — it is **eliminating `T=256..4095` dense FP16 scratch materialization + `hipBLASLt`/`rocBLAS` fallbacks**, **eliminating redundant Host <-> GTT copies on coherent UMA**, and **pinning host/PLE/draft threads to a single Zen 5 CCD without SMT contention on the spin-polling host core**.

| Rank | Decision | Track / Source | Target in `UnbiasedHalo` | Expected Impact (`gfx1151`) | Risk / Parity Gate |
|---:|---|---|---|---|---|
| **1** | **GO** | `gufo` (MIT) + Area 1 (`N=10240, K=2560`) | `src/prefill/gemm.cu`, `src/prefill/wmma_gemm.cu`, `src/prefill/prefill.cpp`, `src/core/arch_defaults.cpp`, `tools/hip/gfx1151-hipblaslt-100401.txt` | Close `T=256..4095` agentic prefill gap (`989 -> ~1,600–1,830 tok/s`, `+60–85%` on `3.2k`) | Medium (new inline `Q8_0->F16` / `W8A8` WMMA kernels + KLD gate; zero `rocBLAS` fallback) |
| **2** | **GO** | Area 2 + `gufo` (MIT) | `src/prefill/prefill.cpp:1338-1343`, `:2601-2603` | Eliminate up to `160 MiB/chunk` H2D `cudaMemcpyAsync` + `160 MiB` duplicate GTT buffer for `ple_emb` | Low (bitwise identical; `hipHostMallocMapped \| hipHostMallocCoherent` read-once input) |
| **3** | **GO** | Area 2 (Dual-CCD Zen 5 Pinning) | `src/kernels/cpu/pool.cpp:288-372`, `include/strata/platform/aux_cpus.hpp:86-115, 377-404`, `src/program/generate.cpp:5825-5855` | Remove cross-CCD Infinity Fabric bounces (`~80–100 ns -> ~12–15 ns`) and SMT core-0 contention with `Verifier::service()` | Low (zero numerical change; sysfs `cache/index3/shared_cpu_list` + skip unused `ExpertPool` workers when 100% GPU-resident) |
| **4** | **GO** | `gufo` (MIT) Wave32 DPP | `src/kernels/cuda/qsa_decode_attn.cu`, `src/kernels/cuda/fused_gr.cu`, `src/kernels/cuda/native_mmvq.cu`, `src/prefill/kernels.cu` | Replace `ds_bpermute` (`__shfl_xor_sync`) LDS crossbar round-trips with `v_mov_b32_dpp` + `v_permlanex16_b32` | Low (bitwise identical reductions; Wave32 tripwire safe) |
| **5** | **GO** | `gufo` (MIT) Linux `O_DIRECT` + `HostAllocations` | `src/core/pinned.cu:662-734` (`load_experts_direct` Linux stub), `src/core/expert_source.cpp` | Cut cold load time toward `gufo` (`43.2s -> ~22s`, ~2x) without dirtying page cache | Low (cold-start I/O only; `POSIX_FADV_DONTNEED` fallback on unsupported FS) |
| **6** | **GO** | `hrx-system` (`libamdf`, Apache-2.0) | `src/core/verify.cpp:838-842`, `src/core/mtp.cpp:386-389`, `src/core/layer.cpp:1237` | Enforce `128`-byte cache-line granule alignment between independently updated coherent host/GPU control/doorbell slots | Low (prevents subtle L2 false-sharing stalls/races on `gfx115x`) |
| **7** | **GO** | Area 2 (UMA Startup Probe Cleanup) | `src/program/generate.cpp:1986, 3401` | Skip `1 GiB` `probe_pcie_h2d_gbps()` warmup burst on `integrated != 0` when all experts fit in UMA | Trivial (saves startup time + `512 MiB` transient alloc) |
| **8** | **SPIKE** | `gufo` (MIT) Deferred Residual + Fused Decode | `src/core/verify.cpp`, `src/prefill/prefill.cpp:2972-3026`, `src/kernels/cuda/fused_gr.cu` | Eliminate `168 MB` FP32 residual round-trips (`T=4096`) and fuse `HcCombine + HcMix + Q8_1` via cooperative counters | Medium (requires strict `0`-spill audit and KLD gate) |
| **9** | **SPIKE** | Area 1 (`T=256..512` Piecewise Prefill Graph) | `src/prefill/prefill.cpp`, `src/core/verify.cpp` | Only if `T=256..512` dispatch gaps exceed `3%` after Rank 1; per-layer piecewise capture avoiding `8192`-node limit | High (requires removing `tok_up`/`steps_up` `PinnedRing`, `ple_land` sync, and dynamic host grid `active`) |
| **10** | **DEFER** | `hrx-loom` `DISPATCH_INDIRECT` / `capture_admission` / `queue_pool` | `src/prefill/prefill.cpp:3177, 3506` | Clean architectural pattern for GPU-driven grid sizing & capture isolation; unneeded while `Rank 1` keeps prefill compute-bound | Low priority |
| **11** | **DEFER** | `gufo` `CopyEngine` (HSA SDMA) & `AllocateManaged` + `CoarseGrain` | `src/core/expert_cache.cpp`, `src/prefill/prefill.cpp` | Only needed when streaming experts beside decode graphs or when `ttm.pages_limit` < model footprint | N/A on `112+ GiB` GTT |
| **12** | **REJECT** | Monolithic `256..16k` Prefill HIP Graph; `hrx-system` native `libamdf` AQL; `DFlash2` / `MtpCostDepth` / `ntload` / side-stream prefetch | — | Monolithic graph saves `<1%` at `>=2k` and risks ROCm `8192`-node hang; other items already falsified (`docs/ENGINEERING_NOTES.md`) | — |

---

## 2. Hardware & Benchmark Baseline (Strix Halo)

Verified on target host (`lscpu`, `/sys/devices/system/cpu/cpu*/cache/index3/shared_cpu_list`, `/sys/class/kfd/kfd/topology`, `/sys/class/drm/card*/device/mem_info_*`):

- **CPU Topology (Dual-CCD Zen 5, 16 cores / 32 threads, 1 NUMA node):**
  - **CCD 0 (L3 instance 0, `32 MiB`):** physical cores `0–7` -> logical CPUs `0–7` (primaries) and `16–23` (SMT siblings).
  - **CCD 1 (L3 instance 1, `32 MiB`):** physical cores `8–15` -> logical CPUs `8–15` (primaries) and `24–31` (SMT siblings).
- **GPU Topology (`gfx1151`, PCI `1002:1586`, Radeon 8060S):**
  - `4` shader arrays x `10` CUs = **`40` CUs (`80` SIMDs)**, `Wave32`, `64 KB` LDS/CU, `32 MB` MALL (shared LLC), `1` SDMA engine (`6` queues).
  - **Memory pools:** `mem_info_vram_total = 2,147,483,648` (`2.0 GiB` BIOS carve-out), `mem_info_gtt_total = 125,853,237,248` (`117.2 GiB` GTT) over unified `256 GB/s` LPDDR5X.
- **Measured Gap vs `gufo` (`docs/benchmarks/v042-strix-halo-shootout.md:33-36`, `QFN UD-Q4_K_XL`):**
  - `UnbiasedHalo v0.4.2` (`T=1`, `256k`, `int8` KV): cold load `43.24 s`; `short_mixed` (`3.2k`) **`989.49 pp / 48.22 tg`**; `verbatim_edit` (`8k`) `1,252.85 pp / 60.86 tg`; `deep_context` (`64k`) `1,256.02 pp / 44.77 tg`.
  - `gufo` (`5daf52f`, `fp16` KV): cold load **`22.03 s`**; `short_mixed` (`3.2k`) **`1,829.18 pp / 57.53 tg`**; `verbatim_edit` (`8k`) **`1,842.93 pp / 65.74 tg`**; `deep_context` (`64k`, `128k` ctx) `1,374.97 pp / 66.12 tg` (OOM at `256k` `fp16` KV).

---

## 3. Area 1 — Prefill HIP Graph Capture & `rocBLAS` Fallback Shapes (`N=10240, K=2560`)

### 3.1 Why `T=256..4095` Cached-Prefix Agentic Prefill Drops to `~989 tok/s`

Inspection of `src/prefill/gemm.cu`, `src/prefill/wmma_gemm.cu`, `src/prefill/prefill.cpp`, `src/core/arch_defaults.cpp`, and `tools/hip/gfx1151-hipblaslt-100401.txt` exposes four compounding causes for the `T=256..4095` prefill cliff:

1. **`STRATA_PF_SWITCH_MIN_T=4096` disables `STRATA_PF_GEMM=1` on all `<4k` agentic turns:**
   - In `src/prefill/gemm.cu:1056-1058`, `strata_pf_gemm_f16` (the `128x256x64` RDNA3.5 WMMA kernel `pfg::kernel_bk64` at `src/prefill/wmma_gemm.cu:398`, which reaches `40.4 TFLOPS` on `N=10240, K=2560`) is gated by `T >= pf_min_t` (`STRATA_PF_SWITCH_MIN_T`), even though `strata_pf_gemm_f16_ld` itself supports down to **`T >= 64`** (`src/prefill/wmma_gemm.cu:683`)!
   - Likewise, `hc_pad()` (`STRATA_PF_HCDOWN` / `STRATA_HCD_EXACT`, `src/prefill/prefill.cpp:452, 2968`), `STRATA_PF_PAD` (`pf_pad()`, `src/prefill/prefill.cpp:460, 3056, 3301`; `src/prefill/gemm.cu:1239-1240`), and `STRATA_HC_UPMIX` (`src/prefill/prefill.cpp:2992`) are gated by `pf_switch_min_t()` (`4096` in `docs/STRIX_HALO.md:116` and `docs/benchmarks/v042-strix-halo-shootout.md:58`).
   - Thus, every `256..4095` token turn (including `short_mixed` `3,249` tokens) **bypasses `strata_pf_gemm_f16`** and falls through to `try_hipblaslt()` (`src/prefill/gemm.cu:1069`) or `cublasGemmEx()` (`:1128`).
2. **Default builds do not auto-enable `STRATA_HIPBLASLT_TUNING`, `STRATA_PF_GEMM`, `STRATA_WMMA_GEMM`, or `STRATA_DENSE_MMQ`:**
   - `apply_arch_defaults` (`src/core/arch_defaults.cpp:36-60`) enables `STRATA_HCD_EXACT` (`N=320, K=10240`) and `STRATA_PF_PAD`, **neither** of which activates `STRATA_PF_GEMM`, `STRATA_WMMA_GEMM`, `STRATA_DENSE_MMQ`, nor loads `tools/hip/gfx1151-hipblaslt-100401.txt`. Without `STRATA_HIPBLASLT_TUNING` exported by the user (`docs/STRIX_HALO.md:75`), `create_hipblaslt_state()` returns `nullptr` (`src/prefill/gemm.cu:242-243`) and **100% of prefill dense GEMMs fall back to `cublasGemmEx` (`hipBLAS` -> `rocBLAS`)**.
3. **Missing `hipBLASLt` calibration rows for `T=256..1024`, `bf16 10240x2560`, `Qwen4`, and non-default `ldy`/`beta`:**
   - `tools/hip/gfx1151-hipblaslt-100401.txt:11, 26, 41, 56, 71, 86` only calibrates `f16 10240 2560 10240` at `t_bucket = 2047, 2048, 8191, 8192, 16383, 16384` (solution `2390`). There are **zero rows** for `T in {256, 512, 1024}` (so `T=256..1024` snaps to `t_bucket=2047`), **zero `bf16 10240 2560` rows**, and **zero `f16 8192 2048` rows** (`Qwen4-35B-A3B` GDN QKV). Any shape/layout mismatch (`ldy != n` or `matmulIsAlgoSupported` rejection in `src/prefill/gemm.cu:319-326` or `workspace_bytes` overflow at `:365`) increments `fallback_shapes` and drops directly to `cublasGemmEx` (`rocBLAS`).
4. **Full FP16 weight dequantization into `scratch_` before every dense GEMM:**
   - `Gemm::native()` (`src/prefill/gemm.cu:1267-1282`) only avoids `dequant_f16` if `STRATA_DENSE_MMQ=1` (`:1142`) or `STRATA_PF_PAD=1 && STRATA_PF_GEMM=1 && T >= pf_min_t` (`:1240`, which still dequantizes to `scratch_` with stride `K+64`). Otherwise, every `Q8_0`/`Q6_K` dense projection (`10240 x 2560` = `50 MiB` FP16, `12288 x 2560` = `60 MiB`, `2560 x 6144` = `30 MiB`) writes and re-reads tens of MiB in `scratch_` per layer!
   - By contrast, `gufo` routes `Q8_0` dense projections (`T >= 96`) through **`DenseF16Gemm`** (inline `Q8_0->F16` dequant in LDS/registers, zero `scratch_` materialization, `kRasterTokens=4096` L2/MALL tile grouping) or **`W8A8Gemm`** (int8 WMMA + Wave64 for `2560x6144`), and fuses GDN `QKV (10240) + Z (6144)` + `conv1d` into `DenseF16SsmGemm` (`gufo/src/families/qwen/qwen4exp_engine/rocm/kernels_gemm.hip.cpp:80-108, 1753-1795, 2748-2860`), while using deterministic custom WMMA kernels (`UnquantizedF16Gemm`, `DenseBf16Gemm`) instead of `hipBLASLt`/`rocBLAS` (`gufo/src/families/qwen/qwen4exp_engine/rocm/blaslt.cpp:25-37, 149-162`).

### 3.2 Prefill HIP Graph Capture vs vLLM MI355X Recipe

- **What vLLM on MI355X (`gfx950`) does and why:**
  - vLLM v1 defaults to `cudagraph_mode = "FULL_AND_PIECEWISE"` (with `PIECEWISE` fallback and discrete `cudagraph_capture_sizes`), keeping dynamic attention (`ROCM_AITER_FA` / `ROCM_AITER_MLA`) eager across graph breaks while capturing surrounding linear/MoE/norm blocks (`VLLM_ROCM_USE_AITER=1`) into bucketed HIP graphs (`--max-num-batched-tokens 32768`).
  - Why MI355X needs it: MI355X has massive compute/HBM3e throughput (`8 TB/s`), so per-kernel Python/PyTorch/ROCm dispatch latency (`~3–10 µs`) dominates small/medium token batches unless wrapped in HIP graphs, and dynamic attention metadata breaks full-step capture.
- **Why `UnbiasedHalo` `Prefill::run()` (`src/prefill/prefill.cpp`) cannot capture today:**
  1. **Host-side MoE grouping & sync for `T < stream_all_min()` (`1024` default):** `src/prefill/prefill.cpp:3499-3511` downloads `m.ids` (`copy_i32` / `d2h_sync`), synchronizes, groups on CPU, and uploads `bounds`/`slot`/`src` (`:3733-3734, 3857`). Even with `STRATA_PREFILL_STREAM_MIN=128` (`docs/STRIX_HALO.md:117`), `fused::group` (`:3449`) removes the host sync only when `fused_l == true` and all experts are resident.
  2. **Dynamic `PinnedRing` uploads per chunk:** `m.tok_up.upload()` (`:2536`) and `m.steps_up.upload()` (`:2627`) allocate ring slots and wait on events.
  3. **In-loop PLE host wait + H2D copy:** `ple_land()` (`:2592-2623`) calls `ple_next.get()`, `cudaMemcpyAsync`, and `cudaEventSynchronize(m.ple_copied[ple_buf ^ 1])` inside layer `1` (`:2885`).
  4. **Host-computed QSA grid bounds:** `active = m.steps_host[...kStepNBid] + 1` (`:3177`) changes the grid dimension dynamically by position `p0 + T`.
  5. **Lazy `cudaMalloc` inside GEMM helpers:** `STRATA_HC_REQ8` scratch (`src/prefill/prefill.cpp:2257-2267`) and `Gemm::native_mmq` (`src/prefill/gemm.cu:1162-1171`).
  6. **ROCm `7.14.1` `8192`-node HIP graph hang hazard:** A full `48`-layer QFN prefill pass issues `~12,781` dispatches (`gufo/docs/internal/hrx-migration.md:209`), exceeding the `8192`-node limit where stock ROCm `7.14.1` `libhsa` can hang (`docs/ENGINEERING_NOTES.md:62-63`; a separate `gfx1201` / ROCm `7.2.4` E-4 `~2,000`-group `8192`-token chunk hang inside `hipGraphLaunch` is also noted at `src/core/mtp.cpp:1533-1535`).
- **ROI Verdict (`gfx1151` 40-CU APU vs MI355X):**
  - Traced stock ROCm HIP launch gaps on `gfx1151` at `pp2048` (`12,781` dispatches) total only **`10.5 ms` out of `1,077 ms`** (`<1.0%`, median launch gap `2.2 µs`; `gufo/docs/internal/hrx-migration.md:203-205`). At `T=4k..16k`, launch gap overhead is **`<0.5%`**. Even at `T=256..512` (`~140–280 ms` once GEMMs are fixed), launch gaps represent at most `~3–7%` — **strictly secondary to the `+60–85%` GEMM/dequant bottleneck**, and `gufo` itself runs prefill **eagerly without HIP graphs** (`executor_passes.cpp:302`) while still reaching `1,829–1,843 tok/s`.
  - **Decision:** **REJECT** monolithic `256..16k` prefill HIP graph capture. **DEFER / SPIKE** per-layer piecewise capture (`48` per-layer graphs staying `<300` nodes/graph, well under `8192`, bucketed at `{256, 512}`) *only after* Rank 1 ships and only if profiling shows `>3%` host launch gaps at `T=256..512`.

### 3.3 Exact Implementation Targets for Area 1 (Rank 1 — **GO**)

1. **Lower/split `STRATA_PF_SWITCH_MIN_T` for dense WMMA (`src/prefill/gemm.cu:1057`, `src/prefill/wmma_gemm.cu:683`):** decouple `strata_pf_gemm_f16` threshold (`T >= 128` or `64`) from rounding-sensitive HC/pad switches, and add an auto-enabled `gfx1151` fast-prefill profile (or explicit `STRATA_HIPBLASLT_TUNING` auto-resolution in `src/core/arch_defaults.cpp:36-60`).
2. **Inline `Q8_0->F16` & `W8A8` WMMA dense prefill kernels (`src/prefill/wmma_gemm.cu`, `src/prefill/gemm.cu:1231-1283`):** eliminate the `50–60 MiB/layer` `dequant_f16` global scratch round-trip in `Gemm::native()` by dequantizing `Q8_0` blocks directly into LDS/WMMA registers (clean-room equivalent of `gufo` `DenseF16Gemm` / `W8A8Gemm` with `4096`-token L2/MALL raster tile grouping and `SsmOutGemm` row-tile-first ordering for `N=2560, K=6144`).
3. **Complete `tools/hip/gfx1151-hipblaslt-100401.txt` & eliminate `N=10240, K=2560` fallback:** run `tools/hip/tune_hipblaslt.cpp` (or replace with custom deterministic WMMA for `UnquantizedF16Gemm`/`DenseBf16Gemm`) covering `T={128, 256, 512, 1024, 2048, 4096, 8192, 16384}` for both QFN (`N=10240, K=2560` `f16`/`bf16`, `12288x2560`, `2560x6144`, `320x10240`) and `Qwen4-35B-A3B` (`8192x2048`, `2048x4096`, `256x8192`), gating `fallbacks == 0` under `STRATA_HIPBLASLT_VERBOSE=1`.

---

## 4. Area 2 — Dual-CCD Zen 5 Affinity Pinning & Zero-Copy UMA

### 4.1 Dual-CCD Zen 5 Affinity Pinning (Rank 3 — **GO**)

**Current defect in `UnbiasedHalo`:**
- `src/program/generate.cpp:514, 5826` defaults `pool_workers = 0` (`"all physical cores minus the host's"`). On a dual-CCD Zen 5 CPU (`16` physical cores across CCD0 `0–7` and CCD1 `8–15`), `detect_cpu_topology_impl()` (`src/kernels/cpu/pool.cpp:299-372`) assigns `host_core = 0` (**CCD0**) and spawns **`15` `ExpertPool` workers pinned across BOTH CCD0 (`1–7`) and CCD1 (`8–15`)** — even when `--expert-cache` fits 100% of experts in GTT and CPU experts never run!
- `src/kernels/cpu/pool.cpp:237-372` reads `physical_package_id`, `core_id`, and `cpu_capacity`, **completely ignoring L3 cache domain (`cache/index3/shared_cpu_list` or `cache/index3/id`)**.
- `--aux-cpus` (`include/strata/platform/aux_cpus.hpp:9-16`, `src/program/generate.cpp:523, 2752`) defaults to `"off"`:
  - When `"off"`, threads spawned by `PleReader` (`src/ngram/ple_reader.cpp:367`), `ple_gather` (`src/prefill/prefill.cpp:2586, 2615`), `Stager` (`src/prefill/prefill.cpp:561-569`), `issuer` (`:2802-2803`), `pl_adapt_thr` (`src/program/generate.cpp:14528`), and unbuffered `ExpertCache` profile-fill read-ahead (`src/program/generate.cpp:6274`) inherit `host_core = 0` (if spawned after `ExpertPool` pins the host thread) or float freely across both CCDs!
  - Even when `--aux-cpus auto` is passed with `15` pool workers active, `derive()` (`include/strata/platform/aux_cpus.hpp:86-115`) skips every worker's core/sibling and forces **every aux thread onto `CPU 16` — the SMT sibling of `host_core` `CPU 0`!** That steals front-end/L1/L2 cycles from `Verifier::service()`'s tight doorbell spin-poll (`src/core/verify.cpp:4317`) and `MtpDrafter`.
  - Meanwhile, the `mtmd` `mmproj` encoder thread count (`frontend/strata_context.cpp:699-700`), the frontend HTTP server (`ctx_http.start()`, `frontend/main.cpp:225`), and the `supervisor` thread (`frontend/main.cpp:250`) have no CCD affinity at all.

**Target Implementation (clean-room, Linux sysfs `cache/index3/shared_cpu_list`):**
1. **CCD topology discovery (`src/kernels/cpu/pool.cpp:237-372`, `include/strata/platform/aux_cpus.hpp:358-372`):** parse `/sys/devices/system/cpu/cpu%d/cache/index3/id` (or `shared_cpu_list`) into `LogicalCpu::l3_id`.
2. **All-GPU-resident UMA profile (`src/program/generate.cpp:5825-5855`):** when `all_resident` (`expert_cache` covers 100% of routed experts and `--pool-workers` was not explicitly forced), cap/park `ExpertPool` to `0` (or `1–2` fallback workers on **CCD1**), keeping **CCD0 (`cores 0–7`)** exclusively for the hot host/control/PLE/draft/frontend domain:
   - `host_core` -> **`CPU 0`** (dedicated physical core 0 on CCD0, with its SMT sibling **`CPU 16` kept idle** — never assigned to `aux_cpus`!).
   - `aux_cpus` (`PleReader::worker`, `ple_gather`, `MtpDrafter` async, `Stager`, profile-fill read-ahead, HIP runtime callback/driver threads via `sweep()`) -> **CCD0 physical cores `1–7`** (same `32 MiB` L3 domain as `host_core`, zero cross-CCD Infinity Fabric bounce on `pl_ple_rows_`, `h_flag_`, `h_seq_`, `tokens`, `ConvCache` state, and zero SMT interference on core 0).
   - `unbiased-strata` HTTP/tokenizer/SSE threads (`frontend/`) -> pinned to **CCD0 (`1–7`)** (or `sched_setaffinity` mask `0xfe` / CCD0 primaries minus core 0) so `pl_ple_rows_` / token buffers stay hot in L3 slice 0.
3. **Hybrid CPU+GPU fallback (when `--expert-cache` < model experts):** keep `host_core` + `aux_cpus` (`PleReader`/draft) on **CCD0** (`0` + `1–3`) or isolate `ExpertPool` workers onto **CCD1 (`8–15`)** + remaining CCD0 cores so `ExpertPool` bandwidth thrashing does not evict `PleTable` / `Verifier` lines from CCD0's L3.

### 4.2 Eliminating Redundant `Host <-> GTT` Copies on Coherent UMA

Audit of `cudaHostAlloc` / `hipHostMalloc` / `cudaMemcpy*` / `PinnedRing` across `src/prefill/prefill.cpp`, `src/core/verify.cpp`, `src/core/mtp.cpp`, `src/core/pinned.cu`, `src/program/generate.cpp`:

| Buffer / Call Site | Current Path on `gfx1151` | Redundant Copy / Penalty | Verdict & Fix |
|---|---|---|---|
| **PLE embeddings** (`src/prefill/prefill.cpp:1338-1343, 1499, 2601-2603`) | `ple_emb_host[b]` (`cudaHostAllocDefault`, up to `160 MiB` at `T=16k`) -> `cudaMemcpyAsync` H2D -> device `m.ple_emb` (`160 MiB`) | **`320 MiB`/chunk DRAM read+write copy + `160 MiB` extra GTT** for read-once data | **GO (Rank 2):** Allocate `ple_emb_host[b]` with `hipHostMallocMapped \| hipHostMallocCoherent` and pass `hipHostGetDevicePointer` directly to `to_bf16`/`native_ple_postops_batch`/`ple_block` (matches `gufo` `executor.cpp:795-805`). |
| **MoE host-grouping IDs/slots/bounds** (`src/prefill/prefill.cpp:3506, 3733-3734, 3857`) | `copy_i32` GPU kernel copies `m.ids <-> m.grp_dev` (`cudaHostAllocMapped`) when `stream_all == false` | Extra GPU kernel launch + copy on mapped memory | **GO (if `<128` tokens):** For `T>=128` on UMA, `STRATA_PREFILL_STREAM_MIN=128` + `STRATA_PF_FUSED=1` (`fused::group` at `:3449`) already eliminates CPU grouping completely. For `T<128`, allow CPU to read/write mapped buffers directly when coherent, or lower `fused::group` min threshold on UMA. |
| **Token & QSA step uploads** (`src/prefill/prefill.cpp:2536, 2627`, `src/core/verify.cpp:3203-3206`) | `tok_up`, `steps_up` (`PinnedRing` -> `cudaMemcpyAsync` H2D); `d_spec_`, `spec_q_` H2D | Small (`<1 MiB`) H2D copies inside prefill/verify hot path | **GO (medium):** Replace with persistent `hipHostMallocMapped \| hipHostMallocCoherent` device-readable buffers (like `gufo` `tokens_host_` / `control_host_` at `executor.cpp:822-855`) so graph nodes point at fixed mapped pointers with zero H2D copy. |
| **Startup PCIe probe** (`src/program/generate.cpp:1986-2042, 3401, 4274, 4496`) | Allocates `256 MiB` host + `256 MiB` device and runs `4 x 256 MiB` `cudaMemcpyAsync` bursts | Wastes `~50–100 ms` + `512 MiB` transient allocation on integrated APU | **GO (Rank 7):** Skip when `cudaDevAttrIntegrated == 1` and all experts fit in `ExpertCache` (or `--pcie-frac 0`). |
| **Pinned expert arena** (`src/core/pinned.cu:549, 605`) & `PinnedRing` (`include/strata/core/pinned_ring.hpp:27`) | On 128 GB UMA with `ExpertCache` holding 100% of experts, `PinnedArena` + `ExpertCache` can duplicate expert bytes if `--mmap-experts` is omitted | Double RAM/GTT residency (`~75 GiB` + `~75 GiB`) if misused | Already mitigated by `--mmap-experts` + `POSIX_FADV_DONTNEED` (`docs/ENGINEERING_NOTES.md:14-16`). |
| **MALL cache-state pitfall on `1–16 MiB` GPU-read buffers** (`hrx-system#2984`, `gufo/docs/internal/hrx-migration.md:244-250`) | Pageable `hipMemcpy` H2D or fine-grain uncached host memory read repeatedly by GPU | Reads at `~86 GB/s` instead of `988 GB/s` MALL/cached rate on `1–16 MiB` reused buffers | **Constraint:** Only use `hipHostMallocCoherent` for **read-once** payloads (`ple_emb`) or **small control/doorbell structs** (with `128`-byte granule padding); keep **repeatedly GPU-read** weights/KV/scratch in `hipMalloc` (or `hipMemAdviseSetCoarseGrain`). |

---

## 5. Area 3 — Clean-Room `gufo` & `hrx-loom` Ability Audit

### 5.1 License Hygiene & Clean-Room Boundary

| Project | Inspected Revision / Source | License | Clean-Room Translation Policy for `UnbiasedHalo` (MIT) |
|---|---|---|---|
| `UnbiasedHalo` | `HEAD` (`5554824`) | `MIT` | Target codebase (`LICENSE`, `NOTICE`). |
| `gufo-org/gufo` | `5daf52f` (`bench-rivals/gufo`) | `MIT` (`LICENSE`; third-party deps in `THIRD_PARTY_NOTICES.md`) | Permissive & compatible. Translate algorithmic designs cleanly into `UnbiasedHalo` idioms (`src/prefill/`, `src/core/`, `src/kernels/cuda/`); do not import unrelated third-party/FFmpeg components (`licenses/ffmpeg-GPL-3.0.txt`). |
| `ROCm/hrx-system` (`hrx-loom`, `libamdf`, `libhrx`) | `main` (`ed766856`) | `Apache-2.0` (`LICENSE`) / `Apache-2.0 WITH LLVM-exception` (`libhrx/`, `loom/`) | Permissive & compatible. Clean-room reimplementation of architectural contracts (cache-line granules, capture admission, `DISPATCH_INDIRECT` patterns) imposes no copyleft or patent conflict; do not copy Apache-2.0 source verbatim without preserving headers/NOTICE. |

### 5.2 Already-Falsified Dead Ends Explicitly Skipped (`docs/ENGINEERING_NOTES.md`)

1. **`DFlash2` `T=8` drafting** (`docs/ENGINEERING_NOTES.md:65-66`): `-28.1%` to `-33.5%` decode regression on `UnbiasedHalo` (`0.206–0.220` acceptance vs MTP `0.661–0.726`). Skipped even though `gufo` (`src/families/qwen/qwen4exp_engine/dflash2.cpp`) uses it with a different drafter/policy.
2. **`MtpCostDepth` / `gufo` `kMtpCosts` adaptive draft truncation** (`docs/ENGINEERING_NOTES.md:69-71` vs `gufo/src/models/qwen38_flash_next/traits.cpp:22-61`): truncating fixed 4-step MTP on bandwidth-bound `gfx1151` increased full-model verify passes by `+38%` (`-5.27%` net on `Qwen4 58.3k`). Skipped.
3. **Retained-PM4 `libhsa` / `LD_LIBRARY_PATH` runtime swap & `libamdf` direct AQL bypass** (`docs/ENGINEERING_NOTES.md:62-64` vs `gufo/docs/internal/hrx-migration.md:169-243`): `+0.31%` median tg (falsified `< +1.5%` gate), while `gufo` measured HRX `2–5%` slower on prefill (`5.0–7.9 µs` vs stock HIP `2.2 µs` dispatch). Skipped.
4. **Side-stream LLC decode weight prefetch** (`docs/ENGINEERING_NOTES.md:55-57`): `-9.8%` `deep_context` decode from MALL/CU contention. Skipped.
5. **`__builtin_nontemporal_load` on MoE weights** (`docs/ENGINEERING_NOTES.md:46-48`): `+25.9%` slower `gemm gate/up`. Skipped.
6. **`HALO_Q4` QSA thread-scorer port** (`docs/ENGINEERING_NOTES.md:67-68`): `-0.35%` pp at `>=4096`. Skipped.
7. **Register-direct MMA experts (`IK2_EXPERT_MMA`)** (`:49-51`), **`iq4_nl` KV vs `i8x8` WMMA** (`:52-53`), **`--spec-draft-adaptive`** (`:53-54`). All skipped.

### 5.3 Deep Ability Audit: `gufo` (`5daf52f`)

| Capability & Code Citation in `gufo` | Mechanism | Clean-Room Fit & Implementation Target in `UnbiasedHalo` | Decision |
|---|---|---|---|
| **Inline `Q8_0->F16` & `W8A8` WMMA Prefill GEMM + `kRasterTokens=4096` + `SsmOutGemm` + `DenseF16SsmGemm`** (`src/families/qwen/qwen4exp_engine/rocm/kernels_gemm.hip.cpp:80-108, 1731-1795, 2681-2860`; `executor_layers.cpp:175-210`; `blaslt.cpp:25-37, 149-162`) | Avoids materializing `50–60 MiB` FP16 weights in `scratch_`; dequantizes `Q8_0` inline into LDS/WMMA or runs `i8` WMMA (`__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32`) from `T >= 96`; groups token tiles in `4096`-row sweeps so activations stay in `32 MB` MALL; fuses GDN `QKV+Z` (`16384x2560`) + `conv1d` epilogue; uses custom deterministic `UnquantizedF16Gemm`/`DenseBf16Gemm` instead of `hipBLASLt`/`rocBLAS`. | **Direct hit on Area 1.** Implement in `src/prefill/wmma_gemm.cu` + `src/prefill/gemm.cu:1231-1283` + `src/prefill/prefill.cpp:3044-3061`. Eliminates `N=10240, K=2560` `rocBLAS` fallback and `scratch_` round-trips. | **GO (Rank 1)** |
| **Zero-copy coherent `ple_emb`** (`src/families/qwen/qwen4exp_engine/rocm/executor.cpp:795-805`; `executor.hpp:1303`) | Allocates `ple_emb` once with `hipHostMallocMapped \| hipHostMallocCoherent` and passes device pointer directly to GPU kernels. | **Direct hit on Area 2.** Replace `ple_emb_host[b]` + `cudaMemcpyAsync` + `m.ple_emb` in `src/prefill/prefill.cpp:1338-1343, 1499, 2601-2603`. | **GO (Rank 2)** |
| **Wave32 DPP `XorLane`** (`src/families/qwen/qwen4exp_engine/rocm/kernels_common.hip.hpp:99-120`) | Replaces `__shfl_xor` (`ds_bpermute_b32` LDS crossbar round-trip) with `__builtin_amdgcn_update_dpp` (`row_xmask` `0x161/2/4/8`) + `__builtin_amdgcn_permlanex16` (`offset=16`). | Drop-in Wave32 helper in `include/strata/kernels/` for reductions in `qsa_decode_attn.cu`, `fused_gr.cu`, `native_mmvq.cu`, `src/prefill/kernels.cu`. Must satisfy `tools/amd_audit/check_wave32_tripwire.py`. | **GO (Rank 4)** |
| **Linux `O_DIRECT` weight loader + `HostAllocations`** (`src/runtime/hip/weight_upload.cpp:127-160`; `src/runtime/hip/host_allocations.cpp:12-57`) | `16`-thread `ReopenUnbuffered` (`O_DIRECT`) aligned reads with `POSIX_FADV_DONTNEED` fallback; `mmap` + `mlock` + `hipHostRegisterMapped` (with `hipHostMalloc` fallback if `RLIMIT_MEMLOCK` fails). | Linux path of `load_experts_direct()` (`src/core/pinned.cu`) is implemented (`O_DIRECT` + `POSIX_FADV_DONTNEED` fallback); v0.5.2 fixes the `30000.0` -> `30.0` µs cache-probe bar, `pread` `errno` capture, and `RLIMIT_MEMLOCK`/`cudaHostGetDevicePointer` diagnostics. | **GO (Rank 5)** |
| **Deferred residual (`res_deferred_`) & cooperative `HcMixQ8Fused` / `IndexerDecodeFused`** (`src/families/qwen/qwen4exp_engine/rocm/executor_layers.cpp:470-621`; `kernels.hip.cpp:1240-1465`) | Defers `res` writeback across alternating halves (`168 MB` FP32 saved at `4096` tokens) and fuses `HcCombine + HcDown + SiLU + HcUp + HcMix + Q8_1` via global atomic counters (`FusedDone`/`FusedWait`). | Spike in `src/prefill/prefill.cpp:2972-3026` and `src/kernels/cuda/fused_gr.cu`; verify `0` new VGPR spills and KLD parity. | **SPIKE (Rank 8)** |
| **Prefix-split decode graph (`ple_layer` boundary) + eager-overlap capture** (`src/families/qwen/qwen4exp_engine/rocm/executor_passes.cpp:33-42, 314-339`) | Queues layers `0..ple_layer-1` before `WaitPle()`, and records decode graph while GPU runs first warmed pass. | Decode already graphed in `Verifier::capture_all()` (`src/core/verify.cpp:4191`); `ple_stage` overlap is optional minor improvement. | **DEFER** |
| **HSA SDMA `CopyEngine` (`copy_engine.hpp`) + `AllocateManaged` (`managed_alloc.hpp`)** | Out-of-stream HSA SDMA copy engine avoiding queue stalls; `hipMallocManaged` + `hipMemAdviseSetCoarseGrain` past `ttm.pages_limit`. | Unneeded when `117 GiB` GTT (`ttm.pages_limit=29360128`) holds 100% of weights/KV (`docs/STRIX_HALO.md:45`). | **DEFER** |
| **`HipblasLtPlanDatabase` (`hipblaslt_plan_database.cpp`)** | Binary persistent per-`(batch, M, K, dtype)` plan cache (`STRIXLT\0`). | Superseded if Rank 1 replaces `hipBLASLt` on `qwen4exp` dense shapes; optional later for `strata-poly`. | **DEFER** |

### 5.4 Deep Ability Audit: `hrx-loom` / `hrx-system` (`ed766856`, Apache-2.0)

| Capability & Code Citation in `hrx-system` | Mechanism | Clean-Room Fit & Implementation Target in `UnbiasedHalo` | Decision |
|---|---|---|---|
| **`128`-byte `gfx115x` cache-line granule isolation for coherent host/GPU inputs** (`libamdf/docs/gpu.md:128-186`; `hrx-system#3035`) | Separately populated host-coherent GPU-readable records share `128`-byte L2 lines on `gfx115x`; packing `4`-byte/`64`-byte slots causes false sharing or stale L2 fetches between host writes and GPU reads. | Audit and pad independently updated coherent slots (`h_seq_`, `h_flag_`, `h_flagA_`, `h_flagB_`, `h_plan_err_` allocated as `64`-byte slots at `src/core/verify.cpp:838-842` via `mapped()` `:362-375`; `h_row_`, `h_force_` `64`-byte slots at `src/core/mtp.cpp:386-389` via `mapped()` `:85-89`; `4`-byte `doorbell_init` slots in `src/core/layer.cpp:1237`) to `128`-byte alignment/stride. | **GO (Rank 6)** |
| **Host-upload MALL cache-state contract** (`libamdf/docs/memory.md:1040-1079`; `hrx-system#2984`; `gufo/docs/internal/hrx-migration.md:244-250`) | Pageable/host-written copies into device-visible allocations (`1–16 MiB`) can leave degraded MALL read caching until GPU-written (`86 GB/s` vs `988 GB/s`). | Formalize in `UnbiasedHalo` allocation policy: `hipHostMallocCoherent` only for **read-once** (`ple_emb`) or **control** buffers; keep reused KV/activations/weights in `hipMalloc` (GPU-written/initialized). | **GO (Policy)** |
| **`CaptureAdmission` lock-free transition gate & `QueuePool` isolation** (`libhrx/src/binding/common/capture_admission.c:45-107`, `queue_pool.c:17-70`) | Atomic reader-count + transition bit blocks background streams from colliding with graph capture; explicit HW queue pool prevents stream serialization (`HRX_STREAM_DEDICATED_QUEUE`). | Hardening pattern for `Verifier::capture_all()` (`src/core/verify.cpp:4191`) and `STRATA_SH_STREAM` (`src/core/arch_defaults.cpp:69`) if multi-stream prefill capture is ever attempted. | **DEFER** |
| **Command-program `REBINDABLE` roots & `DISPATCH_INDIRECT`** (`loom/src/loom/runtime/command/program.h:34-160`, `hal_command_buffer.c:91-138`; `execution/dispatch.c`) | Separates immutable weights (`FIXED`) from per-request buffers (`REBINDABLE`), and uses `DISPATCH_INDIRECT` so GPU kernels write workgroup counts directly without host readback. | Long-term clean-room pattern to remove `m.steps_host[...kStepNBid]` (`src/prefill/prefill.cpp:3177`) and host grouping (`:3506`) if `Rank 9` piecewise prefill graphs are pursued. | **DEFER (with Rank 9)** |
| **Loom IR / JIT (`loomc`) & `libamdf` native KFD user-queue AQL ring** (`loom/README.md`, `libamdf/docs/gpu.md:188-359`) | Megabyte-scale MLIR-like compiler + native `amdgpu`/KFD AQL doorbell submission bypassing ROCr/HIP. | Incompatible with `UnbiasedHalo`'s `STRATA_GEOMETRY` C++/HIP kernel stack (`include/strata/core/geometry.hpp:23`), and `libamdf`/HRX currently trails stock HIP on `gfx1151` dispatch latency (`5.0–7.9 µs` vs `2.2 µs`). | **REJECT** |

---

## 6. Verification Gates for Future Implementation PRs

Any PR implementing **Ranks 1–8** must pass the existing `gfx1151` gate suite (`docs/ENGINEERING_NOTES.md:29-38`):
1. **Bitwise / KLD parity:** `0.0` KL drift where arithmetic-identical (`Ranks 2, 3, 4, 5, 6, 7`), and `quant_quality.py` / `hip_prefill_hipblaslt_gemm` KLD <= baseline on `Rank 1` & `Rank 8`.
2. **Spill & Wave32 tripwires:** `0` new/grown `.hip_fatbin` VGPR/SGPR spills vs `HEAD` baseline (`2545` kernels / `35` nonzero spills), plus `tools/amd_audit/check_wave32_tripwire.py` and `tools/amd_audit/check_row33_basis.py` PASS.
3. **Exclusive ABBA gate:** interleaved `ABCCBA` measurements on `gfx1151` across `T={256, 512, 1024, 3249, 8000, 16384}` cached-prefix turns (`QFN UD-Q4_K_XL` and `Qwen4-35B-A3B UD-IQ3_XXS`) and `64k` `deep_context`.
