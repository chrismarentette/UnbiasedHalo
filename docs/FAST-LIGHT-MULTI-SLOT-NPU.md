# Fast-Light Token-Speed Track — Multi-Slot Concurrency & Multi-Headed XDNA2 NPU Drafting

> **Card:** `id:ce963b` (`[ro]`, P3 Tier-2) · **Date:** 2026-12-24 (EST) · **Reviewer:** overlord
> **Base:** `main` @ `ca014e2b` · **Roadmap pillars:** Pillar 5 (continuous multi-slot batching) & Pillar 6 (adaptive + NPU drafting) in [`docs/ROADMAP-v0.6.0.md`](ROADMAP-v0.6.0.md)
> **Cross-refs:** house `reports/roi-radar/NPU-ZERO-LOSS-ARCHITECTURE.md` (`3b64ae`), `reports/roi-radar/HRX-LOOM-XDNA-AUDIT-2026-12-24.md` (`fc0822`), [`docs/BATCHING.md`](BATCHING.md), [`docs/ENGINEERING_NOTES.md`](ENGINEERING_NOTES.md)
> **Scope:** Read-only pre-flight audit, memory math, feasibility architecture, and falsifiable gate sequence. Zero engine code changes, zero weight downloads, zero reboots, zero live GPU windows.

---

## 0. Executive Summary (Pre-Flight Veracity Verdict)

Lighter higher-quant models (**25.8–33.8 GiB** weights vs ~90+ GiB heavyweight Council models) leave **~75–85 GiB of UMA headroom** on a 128 GB Strix Halo host (`121 GiB` usable Linux RAM) when run exclusively. That premise holds.

However, **neither `--parallel 2..4` shared-KV concurrency nor multi-headed XDNA2 NPU drafting is runnable today as a config flip.** Pre-flight verification against the live tree, binaries, model files, and kernel state identified **five concrete gaps/blockers**:

1. **Frontend multiplexing gap (`unbiased-strata`):** `frontend/strata_context.cpp` serializes every request under `engine_io_mtx` and has **zero** `BGEN`/`BSTOP`/`BYIELD`, `batch_slots`, or `rid=` multiplexing support. It only forwards `--slots N` for sequential conversation-cache reuse (`SLOT` lines in `frontend/engine.hpp`).
2. **Engine-side multi-slot gaps (`strata-q4` vs `strata-ik2`):**
   - `strata-q4` (`src/program/generate.cpp`) already implements `--batch N` and `--batch-mtp` (`STRATA_BATCH_MTP=1`, max `kVerifyMaxT = 8` rows/window -> up to **4 slots × 2 rows** with 1 MTP proposal/slot), but allocates **independent per-slot `SessionState`** (no prefix-shared KV pool across slots) and currently lacks a `trunk40` split GGUF / pack / MTP runtime for **`Qwen4-35B-A3B-UD-Q4_K_XL`** (only `UD-IQ3_XXS` is packed on disk).
   - `strata-ik2` (`src/ik2/ik2_main.cu`) implements `--parallel N` (`kParMax = 8`) via a `rid=`-tagged protocol, **partitions** full-attention KV as `ctx_s = ctx / g_par` (not prefix-shared), **hard-disables both DSpark and prompt lookup** when `g_par > 1`, and on `main` lacks `IK2_KV=q4` / `INKLING_HEAD_Q4` / `IK2_PHOTON` (those live on unmerged branch `feat/ik2-phase2-headq4-kvq4-photon`).
3. **NPU hardware blocker (`/dev/accel/accel0`):** Live kernel cmdline carries `amd_iommu=off` -> `0` IOMMU groups -> in-tree `amdxdna` (`refcnt 0`) SVA bind fails -> `open("/dev/accel/accel0")` returns `-ENODEV` (`errno 19`). All NPU userspace stacks are gated on the reversible 1-reboot `iommu=pt` vs `amd_iommu=off` A/B protocol from `NPU-ZERO-LOSS-ARCHITECTURE.md` §3.
4. **Shared LPDDR5X physics law:** Strix Halo's NPU5 shares the single **256-bit LPDDR5X pipe** (`256 GB/s` theoretical peak) with `gfx1151`. Concurrent weight-streaming NPU drafting collapses GPU MoE decode (`42.9 -> ~14 tok/s` external measurement cited in `NPU-ZERO-LOSS-ARCHITECTURE.md`). **Weight-streaming multi-head NPU drafters are forbidden.**
5. **Viable NPU path is strictly bounded:** Only **Mode A (on-chip AIE2P tile SRAM, zero LPDDR5X traffic during GPU decode)** multi-head linear/MLP drafting — fed compact hidden states (`fp16/bf16`, `4–4.5 KiB/token/lane`, `<= 18 KiB` total @ `B=4`; `8–9 KiB/lane` if `fp32`) — or **Mode B (phase-staggered bursts with DMA-BUF credit return)** can coexist with GPU decode without regression, and it must beat the **already-built GPU-native `--batch-mtp` baseline** before earning complexity.

---

## 1. Staged Light-Model Inventory & Live Host State

Verified against live model files, kernel state, and engine binaries (2026-12-24 EST):

| Item | Verified Value | Gap / Note |
| --- | --- | --- |
| **Host memory** | `121 GiB` total Linux RAM (`15 GiB` swap); `~101 GiB` used / `~19 GiB` available while heavyweight resident lane is active | Light carriers run **exclusively** in swap group; never co-resident beside heavyweight lane |
| **Kernel / IOMMU** | `7.0.0-56-generic`; cmdline has `amd_iommu=off amdgpu.gttsize=120023 ttm.pages_limit=30725888 kho=off`; **`0` IOMMU groups** | `amdxdna` loaded (`Live`, `refcnt 0`); `/dev/accel/accel0` unusable (`-ENODEV`) until IOMMU decision |
| **`Qwen4-35B-A3B-UD-Q4_K_XL`** | `23.02 + 10.73 = 33.75 GiB` (2 shards, `qwen4exp`, `block_count=41`, `nextn_predict_layers=1`) | **Unpacked for `strata-q4`:** no `trunk40` split GGUF, no pack dir, no `q4-mtp-rt` yet; live config serves it via `strix-llama.cpp` Vulkan `--parallel 1` |
| **`Qwen4-35B-A3B-UD-IQ3_XXS`** | `15.58 GiB` (`trunk40`) + `10.73 GiB` (shard 2 PLE) + `0.46 GiB` (`q4-mtp-native.gguf`) + `pack-trunk40` + `q4-mtp-rt` | Ready carrier for `strata-q4` experiments today (already wired in swap config) |
| **`Inkling-2-Mini-Q8_0`** | `25.83 GiB` (`inkling2_loop`, `24` physical / `48` virtual visits) + `0.32 GiB` Q8 mmproj + `0.59 GiB` `mtp.safetensors` + `0.37/0.47 GiB` DSpark Q8_0 | Even lighter than the `~28-36 GB` estimate; live swap config sets `IK2_KV=q4`, `INKLING_HEAD_Q4=1`, `IK2_PHOTON` (branch `feat/ik2-phase2-headq4-kvq4-photon`, **not** `main`) |
| **`Inkling-2-Mini-UD-Q4_K_XL`** | `16.42 GiB` + `0.60 GiB` F16 mmproj | Optional ultra-light comparison arm |

### Why `Qwen4-35B-A3B-UD-Q4_K_XL` is not yet on `strata-q4`

`tools/qwen4_split_gguf.py` splits llama.cpp's published `block_count=41` GGUF into the 40-layer trunk (`q4_lite` geometry in `include/strata/core/geometries/q4_lite.hpp`) while separating merged tensors (`attn_qkv_gate`, `ssm_beta_alpha`, `hc_*_down_inject`), leaving `blk.40` (MTP) and `per_layer_token_embd.weight` (`--ple-gguf`) intact. That step has been run for `UD-IQ3_XXS` only; running it for `UD-Q4_K_XL` requires zero downloads (both shards are local).

---

## 2. Exact Per-Slot Memory Math & UMA Headroom

### 2.1 `Qwen4-35B-A3B` (`q4_lite` geometry)

From `include/strata/core/geometries/q4_lite.hpp` + `include/strata/core/geometry.hpp` + `src/core/session.cpp` (`session_bytes`) + `src/core/layer.cpp` (`qsa_state_bytes`):
- **Trunk layers:** `40` (`qsa_interval = 4` -> **`10` QSA full-attention layers**, **`30` GDN recurrent layers**)
- **QSA:** `n_head_kv = 2`, `head_dim = 256`, `n_rot = 64`, `idx_block = 4`, `idx_key_dim = 128`
- **GDN state per layer:** `(128 * 32 * 128 + 8192 * 3) * 4 B = 2.09 MiB` -> **`62.81 MiB` total across 30 GDN layers** (context-independent)
- **Indexer pooled rows:** `10 * (ctx / 4 + 2) * 128 * 4 B` (`+0.078 GiB` @ 64k, `+0.156 GiB` @ 128k, `+0.313 GiB` @ 262k)
- **RoPE table (1 owning layer):** `ctx * 32 * 4 * 2 B` (`8/16/32/64 MiB` @ 32k/64k/128k/262k)

| `max_context` | KV fmt | QSA K/V payload | Indexer + GDN + RoPE | **Per slot (excl. scales/bufs)** | **4 slots total** |
| ---: | --- | ---: | ---: | ---: | ---: |
| `32,768` | `int8` | `0.312 GiB` | `0.109 GiB` | **`0.421 GiB`** | **`1.68 GiB`** |
| `65,536` | `int8` | `0.625 GiB` | `0.155 GiB` | **`0.780 GiB`** | **`3.12 GiB`** |
| `131,072` | `int8` | `1.250 GiB` | `0.249 GiB` | **`1.499 GiB`** | **`6.00 GiB`** |
| `262,144` | `int8` | `2.500 GiB` | `0.436 GiB` | **`2.936 GiB`** | **`11.74 GiB`** |
| `131,072` | `fp16` | `2.500 GiB` | `0.249 GiB` | `2.749 GiB` | `11.00 GiB` |
| `262,144` | `fp16` | `5.000 GiB` | `0.436 GiB` | `5.436 GiB` | `21.74 GiB` |

*Notes:* `int8` payload figures exclude per-head/block scales (`~10–80 MiB/slot`: `32 B/cell/layer` across 10 QSA layers = `10 / 20 / 40 / 80 MiB/slot` at `32k / 64k / 128k / 262k`, per `include/strata/kernels/kv_q8.hpp:22-26`) and small fixed scratch arenas (`gdn_buffers`, `moe_buffers`, `block_buffers`, `ple_hist`). Even at **4 × 262k `int8`**, total slot state is only **~12 GiB** — fitting beside `33.75 GiB` `UD-Q4_K_XL` weights with **~65+ GiB to spare** (or all experts fully resident + generous KV growth headroom).

### 2.2 `Inkling-2-Mini-Q8_0` (`inkling2_loop` geometry)

From the live `Inkling-2-Mini-Q8_0.gguf` header:
- **Physical / virtual:** `24` physical layers; looped core `[6, 18)` (`12` layers) × `loop.count = 3` -> **`48` virtual visits**
- **Full-attention visits:** physical layers `5, 11, 17, 23` -> visits `1 + 3 + 3 + 1 = 8` full-attention visits (`head_count_kv = 8`, `key_length = value_length = 128`, `KD = 1024`)
- **Sliding-window visits:** `20` physical / **`40` virtual visits**, `sliding_window = 1024` (with `chunk = 2048` -> ring cap `3072` positions)

| KV fmt | `ctx` (total buffer) | Full-attn KV (`8` visits) | 1× Sliding rings (`40` visits) | Notes on `strata-ik2 --parallel 4` |
| --- | ---: | ---: | ---: | --- |
| `f16` (2 B, `main` default) | `131,072` | `4.00 GiB` | `480 MiB` | `ctx_s = 32,768`/slot; `+1.41 GiB` extra rings |
| `f16` (2 B, `main` default) | `262,144` | `8.00 GiB` | `480 MiB` | `ctx_s = 65,536`/slot; `+1.41 GiB` extra rings |
| `fp8` (1 B, `IK2_KV=fp8`) | `262,144` | `4.00 GiB` | `240 MiB` | `ctx_s = 65,536`/slot; `+0.70 GiB` extra rings |
| `q4` (~0.5 B payload, branch) | `262,144` | `2.00 GiB` | `240 MiB` | `ctx_s = 65,536`/slot; `+0.70 GiB` extra rings (`layer_kv_fp8` keeps sliding visits in FP8 under `IK2_KV=q4`); requires merging `feat/ik2-phase2-headq4-kvq4-photon` (`01ec2899`, `src/ik2/ik2_main.cu:499-500`) |

*Important semantics check:* On `strata-ik2`, `--parallel N` **slices** one full-attention buffer into `ctx / N` per slot (`src/ik2/ik2_main.cu:4195`, `:7904`). To give 4 slots **full 128k each**, total `--max-context` must be `524,288` (`8 GiB` FP8 / `16 GiB` F16 full-attn KV) — still easily inside `~85 GiB` headroom beside `25.83 GiB` weights!

---

## 3. Code Audit: Current Multi-Slot & Drafting Capabilities

| Surface | Multi-slot decode | Shared-KV prefix pool | Slot drafting (`--batch-mtp` / equiv.) | Blocking gap for `unbiased-strata` |
| --- | --- | --- | --- | --- |
| **`frontend/` (`unbiased-strata`)** | **NO** | **NO** | **NO** | `engine_io_mtx` (`frontend/strata_context.cpp:251`, `:534`, `:555`) serializes one request at a time; zero `BGEN`/`BSTOP`/`BYIELD`/`rid=` handlers |
| **`strata-q4` (`src/program/generate.cpp`)** | **YES** (`--batch 2..8`, `--slots` alias) | **NO** (per-slot `SessionState`) | **YES** (`--batch-mtp` / `STRATA_BATCH_MTP=1`, 1 proposal/slot, max `kVerifyMaxT = 8` rows -> **up to 4 slots × 2 rows**) | Needs `BGEN`/`BSTOP` frontend + `UD-Q4_K_XL` `trunk40` split/pack/MTP runtime |
| **`strata-ik2` (`src/ik2/ik2_main.cu`)** | **YES** (`--parallel 2..8`, resident 1-GPU only) | **NO** (`ctx_s = ctx / g_par`, per-slot `hist` reuse) | **NO** (explicitly disabled when `g_par > 1` at `src/ik2/ik2_main.cu:6037-6040`) | Needs `rid=` frontend + draft-state-per-slot refactor + `IK2_KV=q4` merge from phase2 branch |
| **`strata-q4` batch fusion envs** | `STRATA_BATCH_ATTN_ROWS=1`, `STRATA_BATCH_GDN_GROUPS=1`, `STRATA_QSA_SLOTS=1`, `STRATA_BATCH_SELF_COMMIT=1` (`src/core/verify.cpp`) | — | — | Already in-tree (default OFF); untested on `gfx1151` `q4_lite`. Note: `STRATA_BATCH_SELF_COMMIT=1` (`src/core/verify.cpp:199-211`) and `STRATA_BATCH_GDN_GROUPS=1` commit fusion (`src/core/verify.cpp:3572`) apply only to one-row-per-slot windows (plain `--batch`), not 2-row `--batch-mtp` windows |

*Key takeaway:* **Before writing any continuous scheduler or NPU code**, wiring `BGEN`/`BSTOP` into `unbiased-strata` unlocks `strata-q4`'s existing `--batch 2..4 --batch-mtp` path (plus its 4 fusion switches) immediately on `Qwen4-35B` with **zero engine kernel risk**.

*Prefix sharing note:* Neither `strata-q4` nor `strata-ik2` currently has an iteration-level prefix-shared KV pool (Pillar 5 target). Both provide **per-slot conversation reuse** (no re-prefill for the same slot's follow-up turn). True cross-slot shared-KV (system prompt / repo context paged once across 4 coding agents) requires a paged block-table allocator with copy-on-write refcounts — scoped cleanly under Pillar 5 of [`ROADMAP-v0.6.0.md`](ROADMAP-v0.6.0.md).

---

## 4. Multi-Headed XDNA2 NPU Drafting Architecture (Zero-Loss Constrained)

Inherits the zero-loss law and IOMMU findings of house `reports/roi-radar/NPU-ZERO-LOSS-ARCHITECTURE.md` (`3b64ae`).

### 4.1 Hard physical constraints on Strix Halo

- **Bus:** 128 GB LPDDR5X-8000, 256-bit -> `256 GB/s` theoretical peak (`~190–200 GB/s` sustained unassisted decode cited externally).
- **No dedicated NPU DRAM:** AIE2P (`48` tiles, `6×8` array, `~50 TOPS`, `amd.xdna.aie2p:amd.xdna.strix_halo.17f0_11`) reads DRAM over the **same pipe** as `gfx1151`.
- **Empirical falsifier:** Synchronous weight-streaming NPU co-decoding collapsed decode `42.9 -> ~14 tok/s` (`NPU-ZERO-LOSS-ARCHITECTURE.md` §1.1).

### 4.2 Decision matrix for "multi-headed NPU drafting"

| Candidate | Zero-loss mode | LPDDR5X traffic during GPU decode | Verdict |
| --- | --- | --- | --- |
| **Multi-head small MLP / linear drafter** (compact projection heads over GPU last-layer hidden state, `d = 2048` or `2304`, weights + activations resident **100% in AIE2P tile SRAM**) | **Mode A** | **Zero** (only `4–4.5 KiB/lane` in `fp16/bf16`, `<= 18 KiB` @ `B=4` — or `8–9 KiB/lane` if `fp32` — plus `~16 B` draft token IDs via shim DMA) | **Candidate — explore only post-IOMMU gate** |
| **Shared-body transformer drafter (`0.5–1B` weights)** running on NPU concurrently with GPU multi-slot decode | None (streams weights) | **High — steals 256-bit pipe** | **FORBIDDEN** |
| **Pre-decode / idle-gap NPU burst** (e.g., draft priming during prompt->decode handoff or tool-call pause) | **Mode B** | Temporally separated; credit-returned before GPU decode resumes | **Viable secondary arm** |
| **GPU-native `--batch-mtp`** (`strata-q4`, 4 slots × 2 rows = 8 rows) | GPU-only (already built) | Single UMA read of MoE experts amortized across all 8 rows | **Primary baseline to beat** |

### 4.3 Why GPU-native `--batch-mtp` is the critical baseline

`docs/ENGINEERING_NOTES.md` §2 entry #10 measured that on bandwidth-bound `gfx1151`, MoE verification cost is **nearly flat across `T = 2..4`**. In a 4-slot concurrent coding window (`B = 4` lanes), `--batch-mtp` packs 4 target tokens + 4 proposals into one `kVerifyMaxT = 8` window, reading shared dense weights and any shared routed experts **once** for all 4 lanes.

Therefore, an **NPU multi-headed Mode-A drafter** only wins if it strictly improves **aggregate verified tok/s over GPU-native `--batch-mtp`** by saving the drafter's GPU execution / memory footprint *without* introducing LPDDR5X contention (verified via NPU `RECORD_TIMER` / host bus counters) and *without* lowering draft acceptance below break-even.

### 4.4 Multi-lane hidden-state contract (clean-room design)

```text
GPU verify window (B = 2..4 active coding slots, single kVerifyMaxT <= 8 pass)
  -> exports compact final hidden states h[0..B-1] (fp16/bf16, 4–4.5 KiB/slot; <= 18 KiB total @ B=4)
  -> DMA-BUF shared reservation object + per-generation credit(g) (hrx interop contract, clean-room)
NPU5 (AIE2P, 1..8 columns, weights pinned in local tile SRAM — NO DRAM weight streaming)
  -> executes K proposal heads in parallel across partitioned columns (e.g., 2 columns × 4 slots)
  -> returns top-1 / top-k candidate token IDs per slot (<= 64 B/slot) before next window commit
  -> credit-return observed before slot buffer reuse
```

- **Runtime path:** Source-first native `amdxdna` access (libamdf / flm-dev-kit class, zero XRT/RyzenAI bloat, zero opaque `.xclbin` blobs).
- **License boundary:** Clean-room contract reference only from `ROCm/hrx-system` (Apache-2.0+LLVM-exc) and `ROCm/hrx-loom-library` (MIT); no literal Loom IR port.

---

## 5. Phased Execution Plan & Falsifiable Gates

Respects house priority order (P3 never preempts P1/P2; exclusive GPU windows `<= 15 min`, drained lane, `killpg` cleanup, negative control planted):

| Phase | Atomic follow-on scope | Depends on | Falsifiable gate (`EXIT_IF`) |
| --- | --- | --- | --- |
| **Phase 0 (Prep, no GPU window)** | Split + pack `Qwen4-35B-A3B-UD-Q4_K_XL` (`tools/qwen4_split_gguf.py` -> `trunk40` + pack + MTP rt); check `feat/ik2-phase2-headq4-kvq4-photon` merge state for `IK2_KV=q4` | None | `strata-q4` loads `UD-Q4_K_XL` cleanly; T=0 parity matches `UD-Q4_K_XL` baseline |
| **Phase 1 (Multi-slot baseline, GPU-only)** | Wire `BGEN`/`BSTOP` (and `rid=` if targeting `ik2`) into `unbiased-strata` (Pillar 5) — or measure directly via `tools/batch_test.py` first to validate ROI before frontend refactor | Phase 0 | `>= 2` and `4` concurrent slots achieve **aggregate tok/s >= `1.5×` single-slot** on light carrier; per-slot TTFT regression `<= 10%` at 4 slots; greedy single-slot vs batch-slot parity passes (`tools/batch_test.py`); **negctl:** divergent row layout fails parity |
| **Phase 2 (`--batch-mtp` + fusion switches)** | Enable `--batch-mtp` (`STRATA_BATCH_MTP=1`) + sweep `STRATA_BATCH_ATTN_ROWS=1`, `STRATA_BATCH_GDN_GROUPS=1`, `STRATA_QSA_SLOTS=1`, `STRATA_BATCH_SELF_COMMIT=1` on `gfx1151` `q4_lite` (`STRATA_BATCH_SELF_COMMIT=1` and `STRATA_BATCH_GDN_GROUPS=1` commit fusion apply only to one-row-per-slot plain `--batch` windows, not 2-row `--batch-mtp` windows — `src/core/verify.cpp:199-211`, `:3572`) | Phase 1 | Stackable **>= +0.5% aggregate tok/s** ABBA over plain `--batch 4` with bit-exact greedy parity and `0` new fatbin spills; **negctl:** disabled/broken fusion control arm |
| **Phase 3 (Prefix-shared KV pool)** | Implement paged block-table shared-KV pool across concurrent slots (Pillar 5, clean-room ORCA-style) so 4 coding agents share identical system/repo prefix once | Phase 1 | Shared-prefix memory drops proportionally to shared length; alternating/concurrent prefix hit `100%` with zero re-prefill; **negctl:** poisoned config fingerprint rejected |
| **Phase 4 (NPU gate + Mode-A prototype)** | Operator-gated 1-reboot `iommu=pt` vs `amd_iommu=off` A/B (`NPU-ZERO-LOSS-ARCHITECTURE.md` §3); then **only if kept**, synthetic Mode-A tile-SRAM multi-head latency + zero-LPDDR5X-traffic proof; then real multi-head head prototype vs Phase 2 `--batch-mtp` | Operator reboot approval (`Card A`) + Phase 2 baseline | `/dev/accel/accel0` opens cleanly; `strata-live-baseline.py` 95% CI shows zero GPU regression; Mode-A head generates **0 DRAM weight reads** and beats Phase 2 `--batch-mtp` by **>= +0.5% aggregate tok/s**; **negctl:** contention arm shows regression and is rejected |

### Recommended immediate next card

Do **NOT** start with the NPU drafter. The highest-ROI, zero-reboot next step is:
1. Run `tools/batch_test.py` against `strata-q4` (`UD-IQ3_XXS` today, then `UD-Q4_K_XL` after local `qwen4_split_gguf.py`) with `--batch 2` / `--batch 4` and `--extra "--batch-mtp"` (or `STRATA_BATCH_MTP=1`; `tools/batch_test.py:75-89` has no top-level `--batch-mtp` flag) in one bounded `<= 15 min` exclusive window — directly measuring the `gfx1151` multi-slot scaling curve before investing in the `unbiased-strata` `BGEN`/`BSTOP` frontend refactor.
2. Separately, track the operator-gated `iommu=pt` A/B window (`NPU-ZERO-LOSS-ARCHITECTURE.md` Card A) as the sole gate on all XDNA2 work.

---

## 6. Recorded Non-Goals & Negative Arms

- No heavyweight-Council model work (`DeepSeek-V4.1`, `Hy4-Flash`, `QFN`) in this track.
- No synchronous weight-streaming NPU drafting or concurrent NPU+iGPU LPDDR5X streaming (measured `42.9 -> ~14 tok/s` collapse).
- No prebuilt `.xclbin` blobs, no XRT/RyzenAI bloat, no weight downloads.
- No `strata-ik2` `--parallel` drafting claims until per-slot drafter state is refactored (currently hard-disabled at `src/ik2/ik2_main.cu:6037-6040`).
- `TriAttention` (`WeianMao/triattention` / `domvox/triattention-ggml`) remains `[PENDING-AUDIT]` — opt-in only after license + recall/accuracy audit.
