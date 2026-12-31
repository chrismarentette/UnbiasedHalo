# Unbiased Halo Engineering Notes (`gfx1151` / Strix Halo)

Technical notes on the six core techniques, binary-level CI tripwires, and empirical negative results measured on AMD Radeon 8060S (`gfx1151`, 128 GB UMA, ROCm/HIP `7.14.1`).

---

## 1. Core Techniques

### 1.1 Zero-Reload Per-Request Cache-Safe `loop_passes=1|2|3` (`v0.4.2`)
- **Pre-folded execution plans:** When a looped adapter is loaded (`--loop-adapter`, `--loop-max-passes 3`), the runtime pre-folds `PassPlan` tables (`WorkspaceEntry`, `CrossPassMixer`, and per-pass LoRA `b_eff` with shared `lora_a` pointers) for `T = 2..max_passes` (`rem_idx = T - 1 - p`), and `loop_adapter_set_passes()` (`src/kernels/cuda/loop_adapter.cu@loop_adapter_set_passes`) switches the active pass count between requests with zero weight reload.
- **HIP Graph and `ConvCache` isolation:** `Verifier::capture_all()` (`src/core/verify.cpp@verify_set_passes`) captures separate graph banks keyed by `pass_slot()`, and `ConversationCache` / `RESUME` / `session_config_fingerprint` isolate state by `loop_passes` so `T=1`, `T=2`, and `T=3` prefixes never cross-hit.
- **HTTP boundary validation:** `unbiased-strata` parses `"loop_passes": 1|2|3` per request (`frontend/strata_context.cpp@loop_passes_parse`), returning `HTTP 400` on out-of-range values and preserving bit-exact `T=1` parity (`sha256: a365a162d9aadd1b` before and after `T=2`/`T=3` runs on the same PID).

### 1.2 Inward Page-Aligned `POSIX_FADV_DONTNEED` Post-`munmap()` (`v0.4.7`)
- **Why `madvise(MADV_DONTNEED)` alone is insufficient on Linux UMA:** On file-backed `mmap()` regions, `madvise(MADV_DONTNEED)` only zaps process PTEs while clean pages remain resident in the Linux page cache (`buff/cache`), doubling memory pressure on 128 GB unified memory alongside GPU allocations.
- **Implementation:** `GgufFile::mark_uploaded()` / `release_uploaded_pages()` (`include/strata/artifact/gguf_reader.hpp@release_uploaded_pages`) records uploaded dense, embedding, and output-head tensor spans, calls `munmap()`, and issues inward page-aligned `posix_fadvise(..., POSIX_FADV_DONTNEED)` (`src/artifact/gguf_reader_test.cpp`) without disturbing adjacent `--mmap-experts` or `--ple-io mmap` tensors sharing the same GGUF shard. GPU-offloaded `--mmproj` files receive the same post-load eviction.

### 1.3 0-Spill Wave32 Hybrid-Attention Kernels (GDN + QSA INT8 WMMA)
- **QSA INT8 decode WMMA (`STRATA_QSA_DECODE_WMMA`):** `attn_chunk_wmma_i8_body` (`src/kernels/cuda/qsa_decode_attn.cu@attn_chunk_wmma_i8_body`, default on `gfx1151` via `decode_wmma_attn()` at `src/kernels/cuda/qsa_decode_attn.cu@decode_wmma_attn` and `src/core/arch_defaults.cpp@arch_qsa_decode_wmma`) runs `i8 x i8` matrix cores with `0` VGPR/SGPR spills. On `66k` `Qwen3.8-Flash-Next` (`--kv int8`), cache-hit decode rose `+12.1%` (`50.86 -> 56.99 tok/s`) while lowering KL divergence vs `--kv fp16` (`0.03480 -> 0.03173`).
- **64-token WY chunked GDN scan (`STRATA_GDN_CHUNKED`):** `STRATA_GDN64_WMMA` (`src/prefill/gdn_chunk_wmma.cuh@gdn64_wmma`) executes FP16 Wave32 WMMA matrix-core recurrences with FP32 state accumulation (`0` spills), pairing with `STRATA_PF_F16`, `STRATA_PF_HCDOWN`, `STRATA_PF_GEMM`, `STRATA_PF_FUSED`, `STRATA_PF_FUSED_KQ`, `STRATA_HC_Q8`, `STRATA_SH_STREAM` (`src/core/arch_defaults.cpp@arch_sh_stream`), and calibrated `STRATA_HIPBLASLT_TUNING` (`128` rows in `tools/hip/gfx1151-hipblaslt-100401.txt`).

### 1.4 Hysteresis-Gated Suffix Drafting on 4-Stream Native MTP (`STRATA_SUFFIX_HYST`)
- **Coupled suffix and neural drafting:** `STRATA_SUFFIX_HYST` (default `8`, `src/program/generate.cpp@suffix_hyst`) triggers suffix shortcutting inside `MtpDrafter::draft()` (`src/core/mtp.cpp@sfx_tok0`) only when `SuffixDrafter::last_match() >= 8`, running `round_exec_` to keep MTP KV state aligned and verify `drafts[0] == sfx_tok0` before skipping `step_exec_[1..max_steps-1]`.
- **4-stream Hyper-Connection `Qwen4` MTP (`v0.4.6`):** `strata-q4` dispatches native `Q4_K` `blk.40` draft experts (`native_expert_grouped` at `src/core/mtp.cpp@native_expert_grouped`) with `STRATA_SPEC_COUPLED`, reaching `73.1` (`3.2k`), `91.4` (`8k`), and `84.7` (`64k`) `tok/s` decode (`76.2%–87.0%` acceptance) on `Qwen4-35B-A3B-UD-IQ3_XXS` (`bench/results/v046-q4-mtp.json`).

### 1.5 Zero-Branch Compile-Time Geometry Specialization (`STRATA_GEOMETRY`)
- `ModelGeometry` (`include/strata/core/geometry.hpp@model_geometry`) binds trunk layer counts, attention/GDN dimensions, MoE expert counts, and `hc` streams at compile time via `-DSTRATA_GEOMETRY=q4_lite` (`Makefile` target `q4-hip` -> `strata-q4`), allowing kernels to `static_assert` shapes with zero runtime branching on the primary `flash_next` (`strata`) path while sharing one frontend and kernel codebase.

### 1.6 Binary-Level `gfx11` CI Tripwires and Unconstrained Agent Guardrails
| Gate | Enforced Invariant | Tool / Target |
|---|---|---|
| Host ISA portability | `0` unlisted wide-ISA instructions in `PORTABLE=1` binaries | `tools/check_isa_guard.py` |
| Kernel register spills | `0` new `.hip_fatbin` VGPR/SGPR spills vs baseline (`llvm-objcopy` + `llvm-readelf --notes`) | Release binary audit (`v0.4.6`/`v0.4.7` `38`; `v0.4.8` `35`) |
| Wave32 safety | Sampler shuffle sites match Wave32 contract; width-64 mask builtins rejected | `tools/amd_audit/check_row33_basis.py`, `tools/amd_audit/check_wave32_tripwire.py` |
| Win32 macro / NUL hygiene | Legacy `far`/`near` shims intact; zero NUL bytes in source files | `tools/check_win_shim_guard.py`, `tools/test_source_nul_bytes.py` |
| Citation and env freshness | Every `path:line` citation and documented `STRATA_*` / `IK2_*` env var exists | `tools/check_doc_citations.py` |
| KLD and greedy parity | `0.0` KL drift (`IK2` async vs sync) and bit-exact `T=1` greedy token SHA | `bench/inkling/parity.py`, `bench/correctness/` |
| Unconstrained tool parsing | Prefix-divergence and `compute_diffs` exception guard in `update_chat_msg()` | `third_party/llama.cpp` `tools/server/server-task.cpp` (`efe5af6c2`) |

---

## 2. Empirical Negative Results on `gfx1151`

Changes implemented, measured on Radeon 8060S (`gfx1151`, 32 MB MALL), and **rejected** because benchmarks regressed or failed parity:

1. **`__builtin_nontemporal_load` (`ntload`) on MoE expert weight slabs (`v0.4.0`):**
   - *Hypothesis:* Bypassing L2/32 MB MALL cache on large MoE expert reads would preserve MALL capacity for activations.
   - *Measurement:* `moe_combine4_kernel` was flat (`-1.5%`), while bypassing MALL on shared expert weight blocks slowed `gemm gate/up` by **`+25.9%`** (`66k` `turn1_cold` regressed from `44.52s` to `47.11s`). Discarded before `v0.4.0`.
2. **Register-direct / MMA expert paths vs `Ws` LDS staging (`strata-ik2`):**
   - *Observation:* LDS `Ws[kRmBN * kRmLd]` staging (`src/ik2/ik2_rdna.inc@ws_stage`) keeps general quant tile pressure bounded (`32x128` tiles), whereas register-direct `experts_rdna_reg32_kernel` (`src/ik2/ik2_rdna.inc@experts_rdna_reg32`) consumes `115` VGPRs per thread. Furthermore, enabling `IK2_EXPERT_MMA` regressed `Inkling-2-Mini` `4k` decode by **`-8.9%`** (`AD-IQ3_XXS`) and **`-44.0%`** (`AD-IQ2_XXS-Q2`) with `~3–4e-3` KL drift vs the default `Ws`/scalar path (`v0.3.2` A/B gate). Kept off by default (`IK2_REPACK_DENSE` remains default `1`).
3. **`iq4_nl` non-linear KV cache vs `i8x8` WMMA (`STRATA_QSA_DECODE_WMMA`):**
   - *Observation:* Non-linear 4-bit centroids (`iq4_nl`) cannot feed RDNA 3.5 `i8 x i8` matrix cores (`attn_chunk_wmma_i8_body`, `src/kernels/cuda/qsa_decode_attn.cu@attn_chunk_wmma_i8_body`) without unpacking back to `FP16`. Meanwhile `--kv int8` already fits `256k` `Qwen3.8-Flash-Next` within `~93.4 GiB` (`~25 GiB` UMA headroom). Rejected for `strata`; deferred only as a future `512k` memory-saving option for `strata-poly`.
4. **`--spec-draft-adaptive` vs fixed-depth speculative drafting (`strix-llama.cpp` baseline check):**
   - *Observation:* Enabling adaptive draft depth (`--spec-draft-adaptive`) regressed against fixed `--draft-max 3` and `--draft-p-min 0` on mixed prompts and `25k–50k` deep context. `UnbiasedHalo` instead stacks deterministic `STRATA_SUFFIX_HYST` (`=8`, `src/program/generate.cpp@suffix_hyst`) on fixed 4-step native MTP.
5. **Side-stream LLC decode weight prefetch (`v0.4.8` ABBA evaluation, `bench/results/v048-qfn-abba.json`):**
   - *Hypothesis:* Launching a read-only prefetch kernel on a side stream between MoE blocks would keep small norm/GDN/QSA/HC weights hot in the 32 MB MALL.
   - *Measurement (`QFN` `256k`, `--kv int8`, `ABCCBA` gate):* Regressed `deep_context` (`~64k`) `T=1` decode by **`-9.8%`** (`55.97 -> 50.25 tok/s`) and `short_mixed` `T=1` (`54.36 -> 42.74 tok/s`) due to MALL and CU/stream contention with `QFN` concurrent streams (`STRATA_SH_STREAM`, `src/core/arch_defaults.cpp@arch_sh_stream`). Rejected; only the `gr_down_v3_kernel` (`src/kernels/cuda/fused_gr.cu@gr_down_v3`, `#pragma unroll 1` at `src/kernels/cuda/fused_gr.cu@unroll1`) `0`-spill fix (`38 -> 35` `.hip_fatbin` spills) shipped in `v0.4.8`.

6. **Zero-weights Hybrid `5,23` PHOTON `mean4` (`feat/ik2-photon-523`, `bench/results/ik2_photon_phase_a_970c4cb.json`):**
   - *Observation:* Untrained `B=4` `mean4` + `k_norm=2.50` over `fp8` KV (`L11`/`L17` compressed `4:1`, `L5`/`L23` exact) delivered `+30.4%` decode (`21.41 -> 27.92 tok/s`) and `+41.8%` prefill at `256k` (`15/15` `5-NIAH`, `0` `E4M3` saturation) yet caused **`4/6` effective `64k` `C -> W` reasoning/abstention spinouts** (`<think>` loops to `512` tokens, `+33%–321%` trace bloat on passing cases) and `0.194–0.198` KL at `128k–250k`; parked off `main` pending Phase B trained diagonal weights + LoRA.

7. **Retained-PM4 `libhsa` runtime injection via `LD_LIBRARY_PATH` (exclusive ABBA window 2026-12-10, `bench/results/w2-u4-negatives-2026-12-10.json`):**
   - *Hypothesis:* Prepending a retained-PM4 `libhsa` build (from the `rocm-systems` `ilintar-experiments` branch) ahead of the stock 7.14.1 runtime would speed decode and carry the branch fix for the 8192-node graph hang.
   - *Measurement (ABBA 4 rounds, medians):* T=0 outputs bitwise identical on every arm pair (24 runs, single SHA per workload across arms). tg deltas `short_mixed` **+4.75%**, `medium_16k` **+0.31%**, `deep_context` **-0.75%**; pp medians **-1.73% / +0.14% / -0.50%** (per-round tg variance reached -33% on single rounds and dominated the `short_mixed` median gain). Gate required tg >= **+1.5%** on BOTH `short_mixed` AND `medium_16k` -> **FALSIFIED**, no merge. The runtime-swap recipe (PM4 lib dir first in `LD_LIBRARY_PATH`, stock engine binaries) stays available as a zero-code operator option; the 10-min soak and `HIP_LAUNCH_BLOCKING=1` vs `0` SHA canary arms were never executed (moot without a merge).
8. **`DFlash2` fixed-depth T=8 drafting (`w2/u3b-dflash2`, exclusive ABBA window 2026-12-10, `bench/results/w2-u4-negatives-2026-12-10.json`):**
   - *Observation:* The ported DFlash2 drafter (block 8, taps 5/15/25/35/45, `--dflash` pack) proposes a full 8-token block almost every round (window histogram `T8:50-52` of 51-53 rounds) but gets accepted on only **0.206-0.220** of drafted tokens versus native MTP `0.661-0.726` (`deep_context`: 75 accepted of 364 drafted vs 75 of 110 under MTP). Decode regressed **-28.1% / -26.4% / -33.5%** (`short_mixed` / `medium_16k` / `deep_context`) against the MTP-on baseline; the U4-B PASS bar was tg >= **+5%**. Greedy text output stayed byte-identical to baseline across all workloads (only the spec-stats lines differ), so the rejection-sampling correctness holds - the arm is pure drafting overhead at this acceptance rate. Rejected; teacher-forced KLD arms were not run (perf gate already failed); branch kept local, dead WMMA helpers in `dflash2.cu` stay unmerged.
9. **HALO_Q4-exact QSA thread-scorer port (`w2/u3c-kernels`, exclusive ABBA window 2026-12-10, `bench/results/w2-u4-negatives-2026-12-10.json`):**
   - *Observation:* The gfx1151 port of the fork halo_q4_active thread scorer (default OFF; engages on gfx1151 + 40 CU + integrated pin from 1024 score blocks = 4096 tokens) is bitwise-correct: `qsa_scores_halo_parity` QUALIFIED 38/38 cases with `bitwise_scores` + `bitwise_ids` + must-engage guard (`expected_thread_cases=29`), and served T=0 output SHAs are bit-identical across `q4-prod` / `cand-off` / `cand-on` on all three workloads; 0 new/grown VGPR/SGPR spills vs `c4cc1ca` (reviewer re-ran the delta check with tamper controls, 3/3 killed). But the U4-C prefill gate required pp >= **+1.5%** on >= 4096-token prefill: measured medians were `deep_context` **-0.35%**, `medium_16k` **-0.22%**, `short_mixed` **+0.00%** (tg within -0.28%) -> **FALSIFIED**, no merge. Branch `w2/u3c-kernels` retained locally for future silicon; the remaining fork gains are lossy fast-mode or engine-scale (q4lite) and need an explicit quality decision, not a silent port.
10. **`MtpCostDepth` cost-aware adaptive MTP draft depth (`bench/results/v0410-wave1-wave2-abba.json`):**
    - *Hypothesis:* Dynamically pruning lower-confidence MTP tail steps when calibrated acceptance probability drops relative to round verify latency would raise accepted/drafted efficiency and net `tok/s`.
    - *Measurement (`QFN` + `Qwen4-35B-A3B`, `gfx1151`, exclusive `ABCCBA` gate):* Raising draft efficiency (`58.0% -> 58.2%` on `QFN 3.2k`, `63.0% -> 64.8%` on `QFN 58.3k`, `55.9% -> 62.8%` on `Qwen4 3.2k`, `63.9% -> 68.7%` on `Qwen4 58.3k`) reduced tokens accepted per verify pass (`2.23 -> 1.61` on `Qwen4 58.3k` r0), forcing **`86 -> 119` (`+38%`) more full-model verify passes** (`2,702.4 -> 2,949.4 ms`) because MoE verification on bandwidth-bound `gfx1151` (`256 GB/s` UMA) has nearly flat step cost across `T=2..4`. Net decode regressed on every workload (`-0.23%`, `-0.07%`, `-0.88%`, and **`-5.27%`** on `Qwen4 58.3k`). Dropped from `v0.4.10`; fixed 4-step MTP + `STRATA_SUFFIX_HYST` remains active.

11. **halo-opt-2 relaxed-drafting + hc_fused Wave32 ABBA gate (`halo-opt2/relaxed-hc` @ 7d3f5a8,
    exclusive window 2026-12-18, receipt `bench/results/e3a7e7-halo-opt-gate-2026-12-18.json`):**
    4-round counterbalanced ABBA (u4 harness, T=0, u4 workloads short_mixed/medium_16k/
    deep_context, production QFN arm config; base = fresh main build, candidate =
    relaxed-drafting + hc_fused Wave32 barrier build). `--relaxed-drafting` is forced off at
    T=0/greedy (exactness guard), so the window measures the fused-kernel delta + strictness.
    *Spill gate:* PASS - zero new/grown spills (per-object continuity diffs vs session
    baselines + full-binary diff; 0 new kernels). *Parity:* PASS - single T=0 SHA per arm x
    workload across all 4 rounds, base<->cand identical on all 3 workloads. *Measurement
    (ABBA medians):* deep_context tg -0.02% (47.15 vs 47.2), medium_16k +4.34% (45.75 vs
    47.7; base bimodal - cold rounds 41.8/43.6 vs 47.9/47.9), short_mixed +1.0% (46.5 vs
    46.95; both arms bimodal 43-49); pp neutral (<=0.2%). *Verdict:* **PASS - no regression on
    any workload, small median wins on medium/short; merge halo-opt2/relaxed-hc recommended.**
    T>0 relaxed-drafting behavior remains the branch's own harness evidence (the branch
    receipt); this gate proves the default path neutral-to-positive and bit-exact.
12. **halo-opt-3 DFlash2 Qwen4 ABBA gate (`halo-opt3/dflash-q4` @ d0694e7, same exclusive
    window, same receipt file):** 4-round counterbalanced ABBA, T=0, production Qwen4 arm
    config; base = MTP drafter (fresh main build-hip-q4), candidate = DFlash2 sole drafter
    (context-row vocab, block-input tap). *Spill gate:* PASS - all 92 new DFlash2 kernels
    zero-spill, no grown kernels (full-binary diff). *Parity:* PASS - single T=0 SHA per arm x
    workload across all 4 rounds, base<->cand identical (the DFlash2 port preserves
    exactness). *Measurement (ABBA medians):* deep_context tg -9.45% (137.55 vs 124.55),
    medium_16k +2.93% (123.3 vs 126.9), short_mixed +3.51% (101.2 vs 104.75; base carries one
    35.7 outlier round); U4-B win bar (tg >= +5% on short_mixed AND medium_16k) not met.
    *Observation:* candidate stable across rounds (deep 124.4-124.8) vs variable base (deep
    118.5-144.0; MTP acceptance 87-98% vs DFlash2 78-90%). *Verdict:* **NEGATIVE - do not
    merge; honest record per the U4-B precedent (entry 8): the port is sound (exact, zero
    spills) but the drafter does not pay off on this asset at T=0; deep_context -9.45% is the
    real cost.** A retry with fixed-depth block tuning may be worthwhile given the stability -
    that is a new card, not a merge.
13. **halo-opt-4 STQ/trellis gate bundle in the same exclusive window (G1 byte census, G2
    rate ladder, G3 Wave32 spike - `docs/STQ-TRELLIS-FEASIBILITY.md` sections 4/9):** *G1:*
    PARTIAL - the T=0 gate-arm census measured tg medians + per-request acceptance (QFN MTP
    69-78%, Qwen4 MTP 87-98%, DFlash2 78-90%) and derived bus utilization vs the 256 GB/s bus
    with `a` bracketed 2.2-3.0 per section 4.1: QFN deep 56.6-67.2%, Qwen4 MTP deep
    63.4-77.8%, DFlash2 57.4-70.4% - both models in the bandwidth-latency regime (section
    8.2). The section-4 claims (QFN 67-80% vs Qwen4 39-48%) were derived from production T=1
    measurements (55.97 / 84.7 tok/s) and are not reproducible inside a T=0 parity window;
    per-window byte accounting is not exposed by the harness. Settling needs a dedicated
    production-conditions census (follow-up card). *G2:* BLOCKED-ON-FILES - no Q8_0 GGUF
    reference exists anywhere in the house for either model (verified across nodes + cold
    pool 2026-12-18) and the QFN IQ4_XS/IQ3_S ladder points are not owned; section 5 forbids
    mixing rulers, so no substitute-REF run was performed. Owned points: QFN UD-Q4_K_XL +
    UD-IQ3_XXS, Qwen4 UD-IQ3_XXS + GSQ-RCO-IQ3_XXS-trunk40; the ladder runs in <1 day once
    the files are staged (follow-up card). *G3:* NOT-RUN - a one-day kernel-dev spike
    (standalone EXL3-3.18 QFN expert-blob decode jig, fp32 oracle, <=64 VGPR, 0 new spills,
    falsifiable negative controls), not a benchmark run; no scaffolding beyond the ISA probes.
    Prereqs: EXL3 blob acquisition + jig dev session on its own card. *GO/NO-GO:* **NO-GO
    (defer)** - section 9 commits the kernel-build wall-clock only on green gates 1-3; none
    are green in this window.
14. **halo-opt-4 Gate G2 Qwen4-35B-A3B unified Q8_0 KLD rate ladder (`bench/results/halo-opt4-g2-qwen4-2026-12-18.json`):**
    Measured 9 quantized models against one shared `Q8_0` KL-divergence base (`12` chunks x `512`
    tokens = `3,060` scored rows on `data/quant_quality/v1`; both `llama-perplexity b13435` and
    `Basalt-Ada v0.8.0-ada.2` verified identical `base PPL = 4.0071`, zero ruler mixing) on an
    NVIDIA L4 (`sm_89`). *GGML ladder (Mean KLD / Same top-1):* `UD-Q4_K_XL` `0.0438 / 92.06%`,
    `UD-IQ4_XS` `0.0579 / 90.69%`, `UD-IQ3_XXS` (`3.521 bpw`) `0.0691 / 90.20%`, `GSQ-RCO-IQ3_XXS`
    `0.1084 / 87.42%`, `UD-IQ2_XXS` `0.1601 / 85.10%`. *STQ-Trellis ladder (Mean KLD / Same top-1):*
    `STQ-4.000bpw` `0.0514 / 91.83%`, `STQ-3.000bpw` `0.0771 / 89.71%`, `STQ-2.750bpw`
    `0.0879 / 89.08%`, `STQ-2.500bpw` `0.0975 / 88.53%`. *Verdict:* **SPLIT BY OPERATING POINT —
    NO-GO on Wave32 STQ kernels for Qwen4 at our `UD-IQ3_XXS` (`3.52 bpw`) operating point**
    (interpolating `STQ-3.0 <-> 4.0`, `UD-IQ3_XXS` Mean KLD `0.0691` maps to `~3.31 bpw` STQ =
    only **`~0.21 bpw`** gap, below the `0.40 bpw` Gate G2 bar and `< 3%` net decode bandwidth).
    However, STQ shows a real **`~0.65 bpw`** advantage both at **`4.0 bpw`** (`STQ-4.0` beats
    `UD-IQ4_XS` `0.0514` vs `0.0579`) and **below `3.0 bpw`** (`STQ-2.500` beats `GSQ-RCO-IQ3_XXS`
    and crushes `UD-IQ2_XXS` `0.0975` vs `0.1601`) — validating `STQ-2.500bpw` for 8 GB cards while
    keeping the `~5.1 bpw` `QFN` high-bitrate question open only if a dedicated QFN rate ladder is
    ever funded.
15. **Qwen3.8-Flash-Next (QFN) true-BF16 KLD quant ladder (`bench/results/qfn-true-bf16-kld-ladder-2026-12-18.json`):**
    Measured all four primary Unsloth UD quants on NVIDIA A100-SXM4 (`llama-perplexity b13435`,
    `20` chunks x `512` tokens = `5,100` scored rows against pre-computed true-BF16 base
    `jesdga/basalt-kld-bases/flashnext-bf16-base.kld`, `base PPL = 2.2883`). *Results (Mean KLD /
    Median KLD / p99 / Same top-1):* `UD-Q4_K_XL` (`111.33 GB`) **`0.0673 / 0.0050 / 0.975 / 93.43%`**,
    `UD-IQ4_XS` (`93.67 GB`) `0.0923 / 0.0095 / 1.206 / 92.57%`, `UD-Q3_K_XL` (`89.46 GB`)
    `0.1132 / 0.0112 / 1.513 / 91.61%`, `UD-IQ3_XXS` (`83.63 GB`) `0.1370 / 0.0149 / 1.944 / 90.59%`.
    *Decision:* **Keep `UD-Q4_K_XL` as the primary 128 GB UMA production quant** (`+37%` tighter KLD
    than `UD-IQ4_XS` and `2.04x` tighter than `UD-IQ3_XXS`); `UD-IQ4_XS` (`-17.7 GB`) is the clean
    runner-up if extra UMA headroom is ever required.
16. **Elastic expert cache on HIP and `POST /v1/vram` in the C++ front end (halo-opt-5b, 2026-12-18):**
    `--vram-elastic`'s segmented cache now rides halo-opt-5a's driver virtual memory on the RDNA HIP backend too
    (entry points through `include/strata/hip_compat/cuda.h`, gated on `src/core/vmm.cpp`'s startup probe; only the
    gfx906 compat build still refuses at open). *Measured on gfx1151 with the resident brain:* `hipMemGetInfo`
    reports the GTT headroom, agrees with `MemAvailable` to within `~2 GiB`, and moves `1:1` with allocations and
    frees, so the engine's reserve arithmetic keeps its raw measurement. HIP caps a process at `~1018` live VMM
    mappings (5a's probe), so `open_segmented` raises a segment plan that would pass `900` segments and says so in
    the log. `unbiased-strata` serves `POST /v1/vram` and `GET /v1/vram` (`docs/VRAM_ELASTIC.md`): the call takes
    the engine's control-line lock once no request owns the engine — `launch()` and every `update_slots()` read
    round hold the same lock, so new requests queue behind a resize the way the Python server's control lock makes
    them (`409 model_busy` after `--vram-wait-s`) — and
    `--vram-state-file` lets the reserve outlive the restart the Python server forgets. The give-back round trip
    (`shrink` -> free-figure rise -> `grow` at unchanged addresses -> refill) is pinned by `vram_segment_test` with
    relative, polled assertions on a loaded box, vmm_test's 5a lesson.
17. **halo-opt-6a Strix fast prefill (T = 256..4,095 cached-prefix turns, `halo-opt6a`):**
    `STRATA_PF_GEMM_MIN_T` (default 64, the WMMA kernel floor) replaces `STRATA_PF_SWITCH_MIN_T`
    as the gate of the dense FP16 WMMA GEMMs - the 4096 switch now gates only the
    rounding-sensitive hyper-connection and padding switches, exactly as `docs/STRIX_HALO.md`
    always said it did. Q8_0 dense projections gained an inline-dequant WMMA kernel
    (`strata_pf_gemm_q8f16`, clean-room on the gufo DenseF16Gemm pattern, MIT): the misaligned
    qs bytes are read as three covering dwords plus two funnel shifts, the dequant lands in the
    same LDS slots as the scratch path, and `hip_prefill_q8_inline_parity` is bitwise against
    dequant_f16 + `strata_pf_gemm_f16_ld` - the Q8_0 product is exact in FP32 (7 x 11 significand
    bits), so the gfx1151 arithmetic-fed F32 -> F16 cvt quirk cannot split the paths; the test
    carries a deliberate tie storm (scale 0x3C01, qs +-3). `STRATA_HIPBLASLT_AUTO=1` resolves
    `gfx<arch>-hipblaslt-<version>.txt` beside the binary; with `STRATA_PF_GEMM=1` both joined
    the gfx1151 default table - the deliberate first bit-changing entries there, carrying the
    KLD/ABBA-gated Aurora profile (their tok/s claim of 989 -> 1,600-1,830 rides window
    the v0.5.0 release-window card, not this card). Re-tuned 48 cases (the audit's QFN + Qwen4 shapes x T 128..16,384,
    `tune_hipblaslt` on the gfx1151 host, zero accuracy-gate rejects) -> 36 new rows, table 130 -> 164;
    measured best-vs-hipBLAS speedups across the 48 cases ran 2.28-7.48x, and the small buckets
    sometimes win with different solutions (f16 2388/2389, bf16 1174/1175/1176) than the big
    buckets' 2390/1177 - which the snapped-to-2047 rows could never express.
    `tuning_table_coverage_test` (host-only) pins the six shapes at all eight buckets.
18. **Qwen4 `moe_combine` + `gr_write_norm_rs` exact fusion (`754b96`) node2 gate — FAIL G3, closed negative (2026-12-30):**
    PREREG `docs/COMBINE_NORM_FUSE_PREREG.md`; compile-time opt-in `STRATA_COMBINE_NORM_FUSE` (default OFF) implemented
    on `feat/754b96-qwen4-combine-norm` (`2b252af53`), not merged. Node2: G0 build PASS, G1 spill PASS
    (`moe_combine_norm_rs` VGPR76, 0/0 spills, LDS128), G2 bitwise parity PASS (output SHA + 3,277,600 B R dump
    identical), but **G3 ABBA FAIL**: long-prompt prefill mean **-2.12%** / median **-1.51%** vs required **>= +1.0%**;
    `combine` phase median base **409.0 ms** vs fused **481.5 ms** = **+17.7% slower** vs required **>= 10% lower**;
    decode/short-prompt passed, output SHA matched every round; GPU timeline 3772 vs 3837 ms (likely one-block/token
    serialization of 4 HC streams / occupancy loss). Closed-negative: no merge/promotion/rework approved; branch and
    evidence archived (`~/archive/dead/20261231-done-cards/754b96-qwen4-combine-norm/`). The batched `99c337` tiny GPU
    unit gate PASSED in the same W4 window and its fix was merged earlier at `22d2c6c57`.
