# ROADMAP v0.6.0 — Focused 3-Pillar GGUF Overhaul & v0.5.2 Floor

> **ACTIVE OVERRIDE (2026-12-26):** Supersedes the 2026-12-24 7-pillar draft below after a cross-model semi-antagonistic review. The original ADR body is preserved underneath for history; **the contract below governs execution.**
>
> - **Release ethic (soak-first):** No continuous public GitHub sync of the local dev tree. Batch fixes/features into a version, build and soak locally for 1–2 days, and publish a formal version/patch/rc release **only** on explicit operator confirmation.
> - **Format focus:** GGUF-compatible primary/default path (`gfx1151` Strix Halo 128 GB UMA), pursue maximum GGUF parity toward Gufo/Crucible baselines. **Update 2026-12-30 (ctmar GO):** EXL3 is an active **additive optional arm** (EXL3 converter/pack format/loader/Wave32 decode kernel/quant harness workstreams, cards 1ab8e6/dd955f/54aa90/270c54/0405f2/16cab6/dc1438/54b412; merges 5155e4bca/bdfcf48c5/98fe968e9/447c6542d/8ba56ebd6/a6e09154e/6d4467321; W1 LFM3 bootstrap running, W2/W3 device gates pending). The earlier 'EXL3 speed ceilings accepted' statement is superseded for the optional EXL3 arm; GGUF remains default until gates/promotion.
> - **Statistical gate (replaces `>= 0.5%`):** Every perf claim uses one frozen canonical harness with **paired-ABBA 95% CI excluding 0**; cells with `IQR / median > 1%` are reported **UNRESOLVED** (no summed stack credit). Every gate plants a failing negative control.
> - **Execution sequence:**
>   1. **`v0.5.2` floor batch (first, zero features, 1–2d local soak):** Fix Linux `O_DIRECT` probe (`src/core/pinned.cu:985`, `30000.0` -> `30.0` µs) + `pread` `errno` + `RLIMIT_MEMLOCK` diagnostic; fix `src/core/vmm.cpp` (`release()` leak, startup sync, chunk clamp) before merging `vmm-teardown-hardening`; ABBA-gate & merge the 3-kernel spill-cleanup branch; split `ik2-phase2` so production runs tagged `main` (quarantine rejected `PHOTON mean4`).
>   2. **Foundations:** Frozen canonical GGUF bench + bisect `Qwen4` (`v0.4.6 -> v0.4.10`) / `QFN` (`v0.4.8 -> v0.5.0`) drops + local `UD-Q4_K_XL` split; closed-world `switches.h` registry + monotonically decreasing CI ratchet (replacing unchecked env sprawl) and symbol-anchored doc citations.
>   3. **Pillar A — `hipGraph` decode capture:** Attack the measured `10–14%` host-dispatch gap on `QFN` and `Qwen4` GGUF (guarded against the `ROCm 7.14.1` `8192`-node hang; `>= +3%` CI lower bound).
>   4. **Pillar B — GPU multi-slot concurrency (GGUF):** Measure `strata-q4 --batch 2/4 --batch-mtp` first (`>= 1.5x` aggregate target, kill frontend work if `< 1.3x`), then wire `BGEN`/`BSTOP` into the frontend (later: paged prefix-shared KV pool).
>   5. **Pillar C — GGUF kernels & bytes:** `rocprofv3`-guided `k_kquant_gemv<Q8_0>` (`43.5%` QFN share), pageable staging / `Q6_K` 2-op SWAR, and NemoChonk `pp4k` gap closure (`0` spills across all TUs).
>   6. **Isolated toolchain canary:** Non-prod Linux `ROCm 10.2` vs `7.14.1` ABBA (adopt only at `>= +3%` with exact parity & VMM cap re-measured).
> - **Killed:** Pillar 6a adaptive draft-depth pruning (falsified twice), DFlash2-as-sole-drafter falsified at T=0 against T=0 MTP on QFN/Qwen4 (`2x` receipts, MTP accept 0.87–0.98 arm-relative vs prod `T=1` 0.58–0.73; branch pin `origin/halo-opt3/dflash-q4` @ `d0694e7`; re-open only per `docs/HALO-OPT6-STRIX-AUDIT.md` §5.2 gate — screened/pruned head or new checkpoint, `n_draft <= 5`, `>= +5%` `ms/accepted-token` across `short`/`16k`/`64k`, frozen-corpus `T=1` comparison, no Pillar B regression; explicitly does **not** cover models with no strong native MTP head such as `Hy4-flash` DFly2 `id:e1515e` or the DSpark-drafted `strata-ik2` path pending DSpark telemetry), `TriAttention` in v0.6.0, `>= 0.5%` / summed-stack gates, standalone `883`-file rename pillar, brittle `file:line` citation pinning.
> - **Deferred (`v0.7.0`):** `strata -> halo` internal rename (only *after* `switches.h` shrinks the surface), XDNA2 NPU + `iommu=pt` kernel gate, `io_uring` (until post-fix `O_DIRECT` probe proves queue-depth bound), clean-room `KVarN`, `PHOTON Phase B`.

> - **EXL3 priority & forged-path override (2026-12-31, ctmar/PA direction):**
>   - **Standing principle (affirmative):** For any performance or quality gap, first look for the forged path — the proven upstream/community implementation on this hardware (e.g. `vcruz305/exllamav3-amd` README.strix-halo.md, `CarouselAether/rocm_exl3` for gfx1151 EXL3) — and port/adapt that design rather than designing from scratch. Cite the source in the card PREREG.
>   - **Recorded finding — 45513a dense-EXL3 baseline:** dense-EXL3 seam at 4.0 bpw measured **334.6 tok/s prefill / 1.54 tok/s decode** vs dense BF16 **1263 / 14.85 tok/s**; `dequant=gemm=18304 = 143 matrices × 128 steps` (per-token dequant, not cached; `exl3_dense_dequant_f16` Wave32 + FP16 GEMM vs cached 3.45 GB BF16 baseline), while comparable gfx1151 4 bpw EXL3 runs **8–34 tok/s decode**. Conclusion: the dense path is **not the leverage point** until it uses a fused dequant+GEMV kernel (or a 3.4 GB cached BF16 weight path).
>   - **Recorded result — f2aff8 dense-EXL3 decode remediation (run-51, 2026-12-31):** cached dense FP16 weights (3.456 GB once, `cache_decode_dequant=0`) decode **15.11 tok/s** (`cached_ratio 1.0187 >= 0.85`, 9.84x baseline); forged fused dequant+GEMV **162.34 tok/s** (105.68x baseline 1.54, ~10.9x BF16 14.83, above comparable gfx1151 4 bpw 8-34 tok/s range; `fused_gemv=18304`, `fused_dequant=0`); cached prefill **1439.7 tok/s** vs dense BF16 1251.9. Upstream refs cited in PREREG (`vcruz305/exllamav3-amd` README @e00ee9e2a MIT, `CarouselAether/rocm_exl3`). Fused parity scope: tokens=1 max_rel 0.002785, repeat bitwise; arm parity max_rel <=0.02. Expert-offload/MoE remains priority 1; `1082f7` revisit condition (dense decode competitive) is now met but stays held/deferred pending PA/orchestrator confirmation until expert-offload queue is satisfied.
  - **Recorded result — ec0f31 expert-offload synthetic baseline (run-57, 2026-12-31):** synthetic QFN fixture `e24be702` only (no real weights, no real-model perf claim): resident vs staged/offload parity all 0, dequant_once/repeat/cross-arm bitwise true, layers2 experts4 rows8 deq16 gemm32 swiglu16 setup_s 0.074 threads32; load_s resident 0.00101s vs staged 0.00112s; prefill 62489 vs 60901 tok/s; decode 4169 vs 3882 tok/s; H2D resident total 148480 B vs staged 171048960 B (staging adds prefill/decode H2D); 8 runtime+5 planted negctls rc1. Establishes res-offload measurement harness and staging overhead; forged upstream expert-offload/cache port follow-on is `833356 [exl3-expert-offload-port]`.
  - **Two-track EXL3 scheduling + scarce-window rule (2026-12-31, PA/ctmar 21:45Z):** Maintain two independent UH tracks, each prep -> cold review -> gate; coordinator pulls next gate from whichever track is review-green; at least one card per track in prep/review at all times, depth >= 2 per track. **Track A = expert-offload/MoE** (current `833356` rework; next `3e4412`; depth 2). **Track B = dense-seam/prefill/quality-neutral** (current `1082f7` unheld prep; next `1c7abc`; depth 2). Scarce node2 window rule: every window minute is a decision gate/benchmark or handed back to serving default; no repeat loops; `PIPELINE_EXHAUSTED` states serving/idle reason + next ETA; >5-10 min gap closes isolation -> serving default with recorded note.
  - **Roadmap adjustment / EXL3 priority order (single source of truth):**
>     1. **Expert-offload / MoE path where bandwidth binds** (top EXL3 priority): `a2b5a8 [exl3-qfn-expert-mixed-attach]` (in progress; aligned, keep first) and expert-offload follow-ons.
>     2. **Dense-seam bounded experiment only:** `f2aff8 [exl3-dense-decode-remediation]` P1 — cheap first step caches materialised BF16/FP16 weights once (3.4 GB) across decode steps to reach the ~14.85 tok/s BF16 reference and separate bandwidth vs kernel; only then port/adapt the proven fused dequant+GEMV design (SAD trellis/`v_sad_u8`, WMMA GEMV, pre-dequant cache/register staging) citing upstream in PREREG. No further dense-path wiring beyond this bounded experiment.
>     3. **Deferred dense-path prefill work:** `1082f7 [exl3-lfm3-prefill-graph-capture]` P2 — dense prefill graph capture is **not aligned with top priority** and is demoted/deferred behind (1) and the (2) cached-weight measurement (keep queued, not canceled; revisit only if dense decode becomes competitive or separately justified).
>     4. GGUF/default v0.6.0 pillars above remain unchanged unless superseded by explicit direction.

---

## Historical 2026-12-24 ADR (superseded by override above)


> **Author:** grunt · **Date:** 2026-12-24 (EST) · **Reviewer:** overlord
> **Base:** `main` @ `43ee5ada` + reconciled `rc-v051-final` (v0.5.1-rc.1 frontmatter)
> **Status:** PROPOSED — operator-approved split (2026-12-24); pillar cards are filed separately as P3 work.

## 0. Decision summary

The operator split UnbiasedHalo release strategy in two on 2026-12-24:

1. **v0.5.1-rc.1** is a *clean ship*: stabilization, regression closure, and already-gated merges only. Its gate chain is three stacked P0 gates (§1). No architectural rewrite enters rc.1.
2. **v0.6.0** carries seven stackable pillars (§3) — architectural rewrites plus micro-gains — each with a **falsifiable per-pillar micro-bench gate** targeting a **stackable >= 0.5% gain**, an explicit **clean-room/license boundary** (§6), and a **dependency map** against the existing P3 card queue (§4).

This ADR is the contract for that split. It records what exists today (with receipts), what each pillar changes, how each gate is falsified, and which queued cards feed which pillar. It does not authorize GPU windows by itself; every gate runs under the house window doctrine (<= 15 min exclusive, drained lane, killpg cleanup, receipts archived, negative control planted).

---

## 1. v0.5.1-rc.1 ship boundary (what is NOT v0.6.0)

The rc.1 chain is three release gates on the current `main` lineage, plus the `rc-v051` staging branch:

| Gate | Card | State at authoring | What must land |
| --- | --- | --- | --- |
| 1 | P0 `nemo-opt-2 deep-halo` | in review — r2 BOUNCE, defects being closed | Integrated NemoChonk lanes (`27c131`=`948da3db`, `0a4bb7`=`90a2f7d1`, `be6427`=`a357621b`, `5543be`=`ae45fffc`) on `feat/nemochonk-native-hip` @ `c7c36a9`. Already-passing receipts: 0 spills (22/22 instantiations, 0/142 kernels), `nc_unit_test` ALL PASS, KLD ~0. Honest fails to close: pp4096 810 vs 1800 target (arms 806-933; pre-integration baseline receipt 1145; reviewer-cited -300 tok/s vs pre-merge baseline) — env kill-switches for the always-on grouped-WMMA MXFP4 dispatch, then re-gate. |
| 2 | P0 `nemo-qfn-3` gate-wire | queued — depends `359f6f` + `25c97e` (both in review; `25c97e` escalated to the operator for tie-break) | QFN RAM+NVMe conversation KV cache (`359f6f`) and Tekken v15 262k head/draft-vocab shortlist (`25c97e`) merged onto the NemoChonk lane and wired into llama-swap. Gates: 0 new spills, alternating 32k chat bit-exact (100% prefix hit, zero re-prefill), swap latency < 20 ms RAM / < 150 ms NVMe, shortlist plain==drafted parity with measured tok/s gain. |
| 3 | `v051-dev-soak` | live dev-build soak against the seeded v0.5.0 production baseline ledger | Stage & deploy the v0.5.1-rc live dev build with `strata.v0.5.0.bak` rollback + in-flight baseline soak (release-ethics Section 5). |

Staging branch `rc-v051` (16 commits diverged from `main` across 9 overlapping files; reconciled into `rc-v051-final` for the rc.1 cutover) carries: the `9d391f` stream-closure fix (`7a62ae0`, merged `498e5b1`), the `b849be`/`1f7784` kvgrow fixes (`605c918`, merged `60c4d62` — bitwise `deep_context_T0_256` parity cold-replayable), the `e64709` default-OFF host dispatch gap profiler (`3e5d850` — measured host dispatch gap 10-14% of the decode step; hipGraph-capture follow-up filed), and the `22731f` opt6a re-admit (`0c0eb54` `STRATA_PF_Q8_INLINE_MAX_T=4096` cap + `21521db`/`44b8be9` k=63 drift root-cause + logit-margin proof). Merge-readiness follow-up (drained-lane ABBA at 1k/8k/16k + 1k/n_q=1 regression characterization) is queued before the tag.

Release mechanics are fixed by `docs/RELEASE_SOP.md` (four steps: sanitized gate artifacts → README/CHANGELOG sync → citation/sanitization/0-spill/`PORTABLE=1`/`make test`/`ctest`/AMD-audit gates → annotated tag + GitHub Release). Tags are immutable; a public tag push requires a matching GitHub Release — never a bare tag.

**Rule:** rc.1 admits stabilization only. Anything that would change runtime architecture, add a new I/O path, or restructure an engine dispatches to v0.6.0 (§3), never to rc.1.

---

## 2. v0.6.0 scope & principles

- **Seven pillars**, each independently stackable and independently gateable (§3).
- **Stackable >= 0.5% target per pillar**: every pillar's gate is measured on the same ABBA harness (`bench/ab/*`, ctx-matched, drained lane), receipts sanitized into `bench/results/` per RELEASE_SOP step 1. Stack credit is the sum of *independently verified* deltas; if two pillars interact, the pair is re-measured before the stack claim (§5).
- **Falsifiable or it did not happen**: every gate is an `EXIT_IF` predicate with a planted negative control that must fail. Receipt-verify headline numbers before they enter any report (lesson banked by : a hot-flag stack measured -61.6% pp / -27.4% tg was caught only by receipt re-derivation, not by the bench table).
- **No zombie gates**: no `LOCKED:`/`GATES:` prose carried forward; live holds exist only in active release tracking.
- **P3 never preempts P1/P2**: all v0.6.0 work schedules behind the rc.1 chain and active P1/P2 reviews.
- **Window doctrine**: compile/unit/ELF 0-spill gates precede any GPU window; exclusive windows <= 15 min with process-group cleanup; the brain lane is paused+drained before and restored after; never a competing >40 GB server beside the resident QFN lane.

---

## 3. The seven pillars

### Pillar 1 — Unified halo-core runtime

**Today (receipts).** Engine subtrees have diverged: `src/program` (strata, Qwen3.8-Flash-Next packs), `src/poly` (strata-poly, GGUF in place), `src/dsv41` (DeepSeek-V4.1), `src/hy4flash` (Hy4-Flash runner, 33 files under `run/`), `src/ik2` (Inkling2), plus the NemoChonk lane on `feat/nemochonk-native-hip`. The shared core (`src/core`, 39 `.cpp` + `device.cu`/`pinned.cu`/`remote_expert_opt.cu`) already unifies conversation cache, expert cache/source, VMM, weights, graph, session, verify, MTP, head subset, and telemetry (`5a96a8e` sub-chunk PP ticks + live `/metrics`). The rebrand plan (`docs/HALO-REBRAND-PLAN.md`) maps `strata`→`halo` naming with compat shims (`halo::platform::getenv_compat`), gated on the v0.5.0 RC release card (landed, VERIFIED COMPLETE) and the opt worktrees merging/closing.

**Target.** One `halo-core` runtime that every engine backend dispatches through: a single load path, one session/KV lifecycle, one spec/draft contract, one metrics surface. Engine subtrees keep their kernels but lose their private plumbing copies.

**Falsifiable gate (EXIT_IF).** All existing engine E2E suites pass unchanged through the unified core with per-engine bit-exact parity receipts (strata, poly, dsv41, hy4flash, ik2, nemochonk); 0 new fatbin spills; TTFT/decode delta within noise (|Δ| < 0.5%) on the ABBA harness; no user-visible flag changes beyond documented compat shims. Negative control: a deliberately divergent engine entry must fail parity.

**License.** Internal refactor; repo MIT. No external code.

**Depends.** `93a586` (rebrand audit, queued), `79896f` (landed), `rc-v051` merge state.

### Pillar 2 — True Strix UMA O_DIRECT/io_uring

**Today (receipts).** The O_DIRECT tier is real and merged, but fragmented: `src/core/conversation_file.cpp` (KV spill — aligned 16 MiB blocks, `fcntl(F_SETFL)` toggle, buffered fallback when the filesystem refuses: tmpfs/EINVAL), `src/core/expert_source.cpp` (`#286` `open_direct`, 4 KiB-aligned windows), and `src/core/pinned.cu` (the arena loader — `886925f`/`d57e7dc`/`51b7a7c`, merged: +203 lines of O_DIRECT transport, `wave32_xor.hpp` DPP butterflies, `tests/hip/expert_direct_load.cpp`, `wave32_xor_parity.cpp`, `tools/amd_audit/check_wave32_dpp_guard.py`). The merged loader's audit note records the cold-load motivation: 43.2 s against the gufo-class 22.0 s reference. O_DIRECT read paths also exist in `src/dsv41/ds4_os.hpp` and `src/hy4flash/run/hy4_cpu_experts.cpp` (five tracked files total). Page-cache hygiene landed (`docs/ENGINEERING_NOTES.md` §1.2: `munmap` + inward `POSIX_FADV_DONTNEED` post-upload). The `vmm-teardown-hardening` branch (+3 over main; commits cite a bounded churn+replay teardown-race test) is unmerged. **Gaps:** zero `io_uring` hits in-tree (verified by grep over `src/` + `include/`); no unified I/O ring across weight/expert/KV-spill/NVMe traffic; the `hipHostRegisterMapped` pinned-arena registration path is unaudited; UMA double-buffering (page cache + GPU arena) is not eliminated on every load path.

**Target.** A unified halo I/O layer: `io_uring` (or at minimum a `preadv2` ring) over O_DIRECT for GGUF shards, expert packs, KV spill, and the NVMe ring; pinned-arena registration via `hipHostRegisterMapped` where coherent; 's `gfx1151_uma_probe` (ext4 NVMe target, munmap-before-fadvise) as the measurement instrument; Lychee-Technology & sixvolts Strix-fork mining per that card's audit.

**Falsifiable gate (EXIT_IF).** Cold-load / first-token wall-clock >= 1.2x faster than the merged O_DIRECT loader baseline — which itself targets the gufo-class 22.0 s reference recorded in the `src/core/pinned.cu` audit note — and holds the pinned-arena ~2x class; zero page-cache residency post-load (mincore jig receipts, `d57e7dc` pattern); 0 new spills; the `ce92db` KV-spill-persist contract unchanged (< 10 ms re-index, SIGTERM flush, poisoned-fingerprint rejection). Negative control: the buffered-fallback path stays bit-exact when O_DIRECT is refused (tmpfs arm).

**License.** Internal implementation; Linux syscall interfaces are not copyable code. Design references from `ad9e21` mining targets are license-audited before any port (§6).

**Depends.** `ad9e21` (queued, ro), `7a67a0` (landed), the `vmm-teardown-hardening` branch (+3, unmerged), `ce92db` (landed `cc10b8e6`).

### Pillar 3 — RDNA3.5-native Wave32 kernel library + microbench

**Today (receipts).** Wave32 wins exist but are scattered per engine: GDN+QSA INT8 WMMA 0-spill hybrid attention (`docs/ENGINEERING_NOTES.md` §1.3); DSA indexer Wave32 WMMA 5.46x @ 32k, 0 mismatch (`9bffb97`, done); MQA-16 Q4_0 KV prefill (`dbfb1d3`, in review); DPP butterflies (`7a67a0`, merged); Arcan RDNA3.5 + Loom 256-row RELB port (`245b3c6`, on main); dsv41 Maya ports merged (`f77112` DS4_INDEX_TC int8 WMMA, `55c3dc` DS4_ATTN_WMMA_DEC FP4 KV, `9ae860` DS4_SKIP_UNPICKED/READAHEAD streamer); ncx Wave32 INT8 WMMA grouped MXFP4 (feat branch); load-time dense repack (`dd4267c`, -37.3% decode BW, tg 62-71 / pp4096 1138). **Gaps:** no single gfx1151-native kernel-library build surface — `src/hy4flash` standalone CMake is CUDA-only and the Makefile `hy4:` target was removed in the `9d427c1e` HIP-first pivot ; IQ/trellis WMMA kernels remain gfx12-gated ; no shared microbench contract across engines.

**Target.** A curated `src/kernels/` gfx1151 (RDNA3.5) Wave32 kernel library — WMMA (int8/bf16/fp4 paths), DPP reductions, dense-repack-aware GEMV/GEMM — under one CMake/Make build surface per engine subtree, with the existing per-kernel parity + microbench harness pattern (`src/kernels/*_parity.cpp`, `fused_gr_bench`, `expdec_bench`, `b6_mmvq_bench`, `tools/h2d_bench.cu`, `tools/piped_read_join_bench.py`) formalized into a library contract: every kernel ships parity + microbench + 0-spill ELF receipt.

**Bare-metal AMDGCN ROI order (gfx1151 Wave32, Clang 23 / HIP 7.14).** Follow a strict escalating ladder for hot kernels rather than blind rewrites:
1. **Profile & disassemble first (`rocprofv3` + `llvm-objdump -d` on `.hip_fatbin`):** Separate compute/stall/spill-bound kernels (`src/prefill/wmma_gemm.cu`, `src/prefill/gdn_chunk_wmma.cuh`, `src/kernels/cuda/qsa_prompt_attn.cu`, `src/kernels/cuda/qsa_decode_attn.cu`, `src/dsv41/ds4_tq.cu`/`ds4_iq.cu`, `src/hy4flash/`) from pure LPDDR5X-8000 bandwidth-bound decode GEMVs before tuning instruction mix.
2. **Clang-guided bare-metal tier (highest ROI):** Stay in HIP C++ + `__builtin_amdgcn_*` (`wmma_*_w32`, `perm`, `permlanex16`, `readfirstlane`, `fdot2`) + `__builtin_amdgcn_sched_group_barrier` to lock-step interleave `VMEM_READ` / `DS_READ` / `WMMA` / `VALU` without blinding LLVM's register allocator.
3. **Occupancy-cliff, spill & Wave32 DPP passes + surgical inline asm:** Clear residual `.hip_fatbin` spills and kernels sitting just above Wave32 VGPR occupancy cliffs (64/96/128 VGPRs) via SGPR promotion (`readfirstlane`), packed dequant ops (`v_pk_fma_f16`, `v_dot2_f32_f16`), and direct Wave32 DPP reductions (`row_shr`/`row_xmask`, guarded by `tools/amd_audit/check_wave32_dpp_guard.py`). Drop to 1–3 line inline `asm volatile` *only* where `llvm-objdump` proves Clang missed a specific `s_waitcnt` overlap, DPP encoding, or ABBA-gated streaming cache hint (`global_load_b128` `dlc`/`nt`).
4. **Respect the bandwidth wall:** Once a decode GEMV is coalesced 128-bit and 0-spill near bus saturation, stop instruction-level tuning and attack bytes-per-token instead (Pillars 4, 6, 7).

**Falsifiable gate (EXIT_IF).** Every library kernel compiles gfx1151-native with 0 fatbin spills (`llvm-objcopy`/`llvm-readelf --notes` receipts per RELEASE_SOP step 3); parity bit-exact against the reference dequant/ggml path; per-kernel microbench JSON archived under `bench/results/` (sanitized); aggregate decode/prefill win >= 0.5% on the target model's ABBA. Negative control: an intentionally broken kernel variant must fail the parity gate by name.

**License.** Project-maya MIT-core ports (`src/hy4/`, `src/ds4/`, `src/prefill/`, `src/ngram/`, `src/spec/`) with attribution per NOTICE (already-merged pattern: `f77112`, `55c3dc`, `9ae860`); **zero** `LicenseRef-Maya-Attribution-1.0` files — `src/qwen4moe/`/`src/nemochonk/` content is clean-room design-reference only (patch-mining verdict, §6). Crucible (Apache-2.0) source-only, pinned tag, `install.sh`/prebuilt paths banned. Gufo-cohort ADOPT-verify applies, including the wave-fence-before-shared-mem-read correctness class (`921c5acd4`) for every DPP/shuffle-reduce kernel shipped.

**Depends.** `435400` (queued), `f92fb5` (queued), `643459` (queued — crucible audit explicitly feeds this roadmap), `a3e2e1`/`7a67a0` (landed patterns).

### Pillar 4 — VALU dequant wins

**Today (receipts).** Dequant is the measured decode bottleneck on dense-heavy models: rocprofv3 proved `k_kquant_gemv<Q8_0>` accounts for 43.5% of decode time on UD-Q4_K_XL (404 dense weights in Q8_0, ~24.3 ms UMA bandwidth floor @ 210 GB/s — grounding recorded on the deep-halo lane). Load-time selective dense repack already banks -37.3% decode BW (`dd4267c`, tg 62-71 / pp4096 1138). `STRATA_QSA_DECODE_WMMA` INT8 WMMA wins +12.1% @ 66k; `iq4_nl` is a banked negative lesson. Q4_0/TQ4 DSA KV dequant (`5543be`, Wave32 MQA-16, in review) and Lloyd-Max bias-correction (`d8a03c`, in review, default-OFF until the KLD gate) extend the low-bit path. Dequant parity harnesses exist (`dequant_bf16_test`, `dequant_s2_parity`, `dequant_wide_parity`, `docs/MMVQ_IL_TABLE.md`, `docs/QUANTS.md`).

**Target.** VALU-efficient dequant across the quant family: repack layouts that let dequant run on vector-ALU-friendly instruction mixes (packed int8→fp16 conversion, lane-shuffle/DPP-friendly row layouts), dense-repack classification extended to every engine's dense tensors (dsv41 head traffic 2.69 GiB/decode is a recorded GAP; Hy4-Flash vocab-shortlist work `2ba142`/`25c97e`), and bias-corrected Lloyd-Max dequant folded into the KV path behind the KLD gate.

**Falsifiable gate (EXIT_IF).** Per-kernel decode-phase profile share of dequant kernels drops >= 20% relative on the target model (rocprofv3 receipt); end-to-end decode >= 0.5% stackable on ABBA; KLD/plain==drafted parity unchanged (the `d8a03c` default-OFF-until-KLD contract); 0 new spills. Negative control: an `iq4_nl`-style regression arm must fail the gate (lesson already banked).

**License.** Internal kernels. Technique references from house reports (`reports/roi-radar/HEAVY3-OPTIMIZATION-PLAYBOOK.md`, patch-mining corpus) — ideas only, no code import beyond the license matrix (§6).

**Depends.** `721583` (queued — wires `5543be` + `d8a03c`), `5543be` (review), `d8a03c` (review), `2ba142` (review), `dd4267c` (landed pattern).

### Pillar 5 — Continuous multi-slot batching

**Today (receipts).** `docs/BATCHING.md` documents `--batch N`/`--slots N` shared-window decode (dense weights, shared expert, and head read once per window for all conversations; #465/PR#559 lineage). Conversation-cache slots exist (`181a2a` wiring: `--conversation-cache-slots 4`, spill dir/mib/slots flags); persistent NVMe KV spill across model swaps landed (`ce92db`, `cc10b8e6`: deterministic fingerprint, SIGTERM flush, sub-ms re-index); streamed-KV/prefill overlap exists (`docs/KV_PREFETCH.md`, `STRATA_KV_PREFETCH=1`). **Gaps:** slots are conversation-granular, not iteration-granular; there is no continuous scheduler and no prefix-shared multi-slot KV pool. Crucible precedent (audit): continuous multi-stream batching at 8-16 streams + unified dynamic GPU KV pool (prefix sharing, LIFO pause/resume, SSD spill).

**Target.** An iteration-level continuous scheduler over N slots with a unified dynamic KV pool: prefix-share admission, per-slot pause/resume with NVMe spill (built on the `ce92db` contract), slot-aware verify windows. First carrier models are the light ones with huge UMA headroom (fast-light track: ~28-36 GB-weight class, e.g. Qwen4-35B Q4_K_XL / Inkling-2-Mini-Q8), never the heavyweight Council-only models.

**Falsifiable gate (EXIT_IF).** >= 2 concurrent slots with aggregate throughput >= 1.5x single-slot on the carrier model; per-slot TTFT regression <= 10% at 4 slots; alternating-conversation prefix hit 100% with zero re-prefill and bit-identical continuation (the `181a2a` contract); spill/restore inside the `ce92db` latency gates (< 20 ms RAM / < 150 ms NVMe). Negative control: a poisoned model-config fingerprint must be rejected on read (`ce92db` r1 lesson).

**License.** Internal. ORCA-style continuous-batching concepts are paper-derived (clean-room implementation). Crucible unified-KV-pool concepts arrive only through the `643459` Apache-2.0 source-only audit boundary.

**Depends.** `ce963b` (queued), `643459` (queued), `ce92db` (landed), `359f6f` (review), `181a2a` (queued P0).

### Pillar 6 — Adaptive + NPU drafting

**Today (receipts).** `src/spec/` ships `controller.cpp`, `draft_policy.cpp` (static measured round-cost shape `kShape`), `draft_source.cpp`, `suffix_drafter.cpp` + tests; `src/core/mtp.cpp` and the `--mtp`/`--mtp-draft-vocab` lanes exist (`25c97e`, in review: Tekken v15 262k draft-vocab shortlist); the ncx partial-MTP M1-M3 ladder is queued scope on `721583` (Niko1221/Strata v0.2.41 precedent); DSpark/lookup spec work is on `2ba142` (review); Hy4.1-flash carries a built-in DFly2.1 0.85B 5-layer drafter). NPU: the amdxdna device (`/dev/accel/accel0`, XDNA2, 50 TOPS, fw 1.1.2.65) is live and idle on the house Strix Halo node (audit receipts). The audit verdict (done — house commit `ff791e6`, report `reports/roi-radar/HRX-LOOM-XDNA-AUDIT-2026-12-24.md`): hrx-system/hrx-loom-library are **design/contract-level references only, no literal code port** (Loom IR ≠ HIP/C++ ABI); transferable value is the dispatch-contract documentation (PM4 `CS_W32_EN`, MQD affinity, KFD queue priorities) and the scalar-byte-oracle parity pattern. Doctrine from `reports/roi-radar/NPU-ZERO-LOSS-ARCHITECTURE.md`: bus-physics separation (AIE tile SRAM, zero LPDDR5X traffic during GPU decode), phase-staggered NPU-burst→iGPU handoff (1.8x TTFT precedent), strictly-idle-gap async sidecars — **never** the synchronous MoE decode critical path.

**Target.** (a) Adaptive draft policy: acceptance-rate- and cost-model-driven draft-length selection per model/context, extending `draft_policy` beyond the static shape; (b) an optional XDNA2 NPU drafter for the light-model lanes (`ce963b` multi-headed drafting), strictly async, with a source-first native runtime path (libamdf / flm-dev-kit class, zero opaque `.xclbin` blobs) and the bounded reversible `iommu=pt` vs `amd_iommu=off` A/B gate protocol from the audit (1-reboot bound, 1-line GRUB rollback, baseline jig + <= 10-min QFN ABBA).

**Falsifiable gate (EXIT_IF).** Drafted decode >= 0.5% stackable on the carrier model with plain==drafted parity bit-exact (existing contract); the NPU path measurably zero-effect on GPU decode ABBA (delta within noise) while draft accept-rate improves or the TTFT handoff win reproduces; iommu A/B receipts archived with rollback proven. Negative control: an NPU-sidecar contention arm must show the regression and be excluded from the stack.

**License.** Design references only from hrx-system (Apache-2.0) / hrx-loom-library (MIT) — no code port (audit verdict). Internal policy code MIT. No opaque binaries (source-first policy).

**Depends.** `ce963b` (queued), `721583` (queued), `fc0822` (landed audit), `25c97e` (review), `2ba142` (review).

### Pillar 7 — KVarN / Lloyd-Max / TriAttention KV

**Today (receipts).** `--kv q8_0` is live on the Qwen lane; Q4_0/TQ4 DSA KV + Wave32 MQA-16 dequant halves the 128k KV footprint (`5543be`, in review); Lloyd-Max bias-correction math (alpha_4/3/2 + Beta(256), cross-pollinated from `b19543`) is a default-OFF arm pending its KLD gate (`d8a03c`, in review); dsv41 latent KV is FP4 inside `strata-dsv41` (engine-fixed — no `--kv` flag; do **not** add FP16/Q8 KV there; focus on the indexer candidate-mask memory cut `445d5f041`, in-place quantized indexer K read `522d6fdd4`, sparse-FA decode `9b2d8001a`); the NemoChonk KV-spill port is covered by `docs/kv-spill-persist-nemochonk-port.md` under `181a2a`; kvgrow fixes landed on `rc-v051`. Project-maya precedent for asymmetric KVarN KV + rolling FP16 tail (`#2149` v1.2.38, `#1938` `1dc84dc52` + `196fed0bb`): up to -56% KV vs FP16 / -17% vs Q8 with bit-identical output across verified configs; 4-bit latent KV row discipline (`hy4_kv_quant.hpp`: nvfp4/rq4 400 B vs q8 672 B vs F16 1152 B, `k_pe=64` untouched F16, -65%/-40% vs F16/Q8). **TriAttention** (`domvox/triattention-ggml`, decode-only KV-eviction prototype with GPU scoring kernel; cross-ref llama.cpp#21619) is `[PENDING-AUDIT]` — license and accuracy/recall trade-offs must be audited before any opt-in port.

**Target.** A unified low-bit KV stack: (a) KVarN-style asymmetric K/V quantization (independent 2-8 bit K/V choice + rolling FP16 tail) — **clean-room design reference only**, implemented natively or via MIT equivalents in `src/spec/` & `src/ds4/` (patch-mining verdict); (b) Lloyd-Max scalar quantization with bias correction folded into every KV path behind per-model KLD gates (`d8a03c` math); (c) TriAttention-style KV eviction, gated on the license/accuracy audit; (d) the 4-bit latent-KV row-size discipline applied where the engine geometry allows.

**Falsifiable gate (EXIT_IF).** KV footprint reduction >= 40% vs FP16 on the carrier model at bit-identical output (or KLD-gated where the format demands it); long-context (>= 32k) decode win >= 0.5% stackable on ABBA; the TriAttention arm ships eviction recall/accuracy receipts or is excluded; every arm default-OFF until its KLD gate passes (`d8a03c` contract). Negative control: a corrupted-scale fixture must fail parity by name.

**License.** The strictest boundary of the seven pillars. KVarN / prefix-share / SSD-I/O-pool / draft-policy concepts from project-maya `src/nemochonk/` & `src/qwen4moe/` are `LicenseRef-Maya-Attribution-1.0` territory: **clean-room design reference only**, no file copy, unless the operator explicitly accepts Cond. 2 attribution (the same four prominent locations). TriAttention is gated on its own license audit. Crucible unified-KV-pool concepts arrive only via the `643459` Apache-2.0 source-only boundary.

**Depends.** `721583` (queued), `5543be` (review), `d8a03c` (review), `643459` (queued), `181a2a` (queued P0, spill-port coverage).

---

## 4. Dependency map against the existing P3 card queue

| Pillar | Queued card(s) | State at authoring | Relation |
| --- | --- | --- | --- |
| 1 unified runtime | `93a586` rebrand audit | queued | Naming/shim inventory the unified core lands on |
| 2 UMA O_DIRECT/io_uring | `ad9e21` uma-gfx1151-audit | queued (ro) | Audit input: VMM + O_DIRECT/hipHostRegisterMapped gap, fork mining, probe staging |
| 3 Wave32 kernel lib | `435400` dsv41-gfx11-wmma-prefill | queued (wt) | Unlocks gfx12-gated IQ/trellis WMMA for gfx1151 + deploys merged MIT speedups |
| 3 Wave32 kernel lib | `f92fb5` hy4-hip-maya-rdna-prefill | queued (wt) | hy4flash native gfx1151 HIP CMake build + Maya RDNA prefill port (license provenance check) |
| 3/4 kernel + dequant | `643459` crucible-deep-patchmine | queued (ro) | Apache-2.0 source-only audit; card text explicitly feeds this roadmap (kernel kit, unified KV pool, multi-stream batching, Prime mode) |
| 4 VALU dequant | `721583` nemo-opt-3 deep-tricks | queued (wt, depends `8075d1`,`181a2a`) | Wires `5543be` Q4_0 DSA KV + `d8a03c` Lloyd-Max bias-corr; partial-MTP ladder; hipGraph decode; cold-expert split |
| 5 multi-slot batching | `ce963b` fast-coder-multi-slot-npu | queued (ro) | Carrier-model track: `--parallel 2..4` shared-KV concurrency on light models |
| 6 adaptive+NPU drafting | `ce963b` | queued (ro) | Multi-headed XDNA2 NPU drafting for GPU multi-lane decode |
| 6 adaptive+NPU drafting | `fc0822` hrx-loom-xdna-audit | done (house `ff791e6`) | Design doctrine + iommu A/B protocol (no code port) |
| 7 KV stack | `5543be`, `d8a03c` | both in review | Q4_0 DSA KV + Lloyd-Max bias-corr arms the stack integrates |
| 7 KV stack | `181a2a` | queued P0 | NemoChonk KV-spill port coverage (`docs/kv-spill-persist-nemochonk-port.md`) |

Serialization constraints: P3 never preempts P1/P2; `721583` chains after `8075d1` + `181a2a`; compile/unit/ELF 0-spill gates precede any GPU window for `435400`/`f92fb5`; `rc-v051` merge-readiness (`d62653`) lands before the rc.1 tag; GPU windows are exclusive on the house Strix Halo node (drain SOP, <= 15 min, killpg, receipts).

---

## 5. Stackable-gain accounting (>= 0.5% per pillar)

- Every pillar gate measures on the same ABBA harness, ctx-matched, drained lane, with the receipt schema of `docs/REPORTING_ETHIC.md` Section 4; artifacts sanitized into `bench/results/` (no hostnames, LAN IPs, usernames, local path prefixes).
- The v0.6.0 stack claim is the sum of independently verified per-pillar deltas. Interacting pairs are re-measured together before a stack number is published.
- Headline numbers are receipt-verified cold before they enter any report (the `91b997` lesson: bench tables misattribute; only re-derived receipts catch regressions such as the -61.6% pp / -27.4% tg hot-flag stack).
- Each gate plants one negative control that must fail; a gate that cannot fail is not a gate.

---

## 6. License & clean-room boundaries (explicit matrix)

| Source | License | Allowed use in v0.6.0 |
| --- | --- | --- |
| This repo | MIT (`LICENSE`, `NOTICE`, provenance in `UPSTREAM.md`: diverged from robertkarl/UnbiasedStrata at v0.2.0; PolyStrata, Niko1221/Strata, chrismarentette/llama.cpp submodule chain) | All internal work |
| mw00/project-maya — MIT core (`src/ds4/`, `src/hy4/`, `src/prefill/`, `src/ngram/`, `src/spec/`, `serve/`, `tools/`) | MIT | Port with attribution per NOTICE (already-merged pattern: `f77112`, `55c3dc`, `9ae860`) |
| mw00/project-maya — `LicenseRef-Maya-Attribution-1.0` files (`src/qwen4moe/`, `src/nemochonk/`) | Conditional attribution | **Clean-room design reference only** — no file copy, no verbatim port; concepts (KVarN asymmetric KV + rolling tail, prefix share, SSD I/O pool, draft policy) reimplemented natively or via MIT equivalents; verbatim use requires explicit operator acceptance of Cond. 2 (attribution in the same four prominent locations) |
| jaedync/crucible-strix-halo | Apache-2.0 | Source-only, pinned tag; `install.sh`/prebuilt releases/`crucible update` banned (source-first policy); zero-download rule unchanged (`643459`) |
| ROCm/hrx-system (Apache-2.0), ROCm/hrx-loom-library (MIT) | Respective | Design/contract-level reference only; no literal code port (Loom IR ≠ HIP ABI — `fc0822` verdict); NPU runtime path stays source-first (zero opaque `.xclbin`) |
| domvox/triattention-ggml | PENDING-AUDIT | No port until license + accuracy/recall audit lands; opt-in only after receipts |
| gufo-org/gufo (+98 cohort) | Respective | ADOPT-verify; the wave-fence-before-shared-mem-read correctness class (`921c5acd4`) applies to every DPP/shuffle-reduce kernel we ship |
| Lychee-Technology / sixvolts Strix forks | Unknown until audited | Mining targets for `ad9e21`; license-audit before any port |
| Papers/techniques (ORCA-style scheduling, KVarN concept, Lloyd-Max math, TriAttention concept) | — | Clean-room implementation from concept; never code copy |

Standing rules: zero weight downloads (offsite mule only); no phone-home/telemetry binaries; the 4-part build-phase security audit (fetches/telemetry, injection/traversal, binds, licenses) runs before staging any new runtime path; hostnames, LAN IPs, user paths, and local prefixes never enter this repo's files (RELEASE_SOP step 3 sanitization gate).

---

## 7. Sequencing (non-binding proposal)

- **Phase A — rc.1 chain:** `8075d1` regression closure → `181a2a` wiring → `b53fc1` soak → `rc-v051` merge + `d62653` merge-readiness note → tag `v0.5.1-rc.1` per RELEASE_SOP.
- **Phase B — v0.6.0 foundations:** Pillar 1 unified-core skeleton + Pillar 2 io_uring layer behind the `ad9e21` audit; Pillar 3 kernel-library surface with the `435400`/`f92fb5` compile+unit+0-spill gates.
- **Phase C — stackable wins:** Pillar 4 + Pillar 7 (merge `5543be`/`d8a03c` arms first), then Pillar 5 multi-slot (`ce963b`), then Pillar 6 adaptive drafting + the async NPU lane.
- **Phase D — stack re-measurement:** pair-interaction re-runs, v0.6.0 release gate.

Each phase transition carries its own falsifiable gate; no phase carries `LOCKED:`/`GATES:` prose forward (holds live only in active release tracking).

---

## 8. Non-goals

- No architectural rewrite inside v0.5.1-rc.1.
- No heavyweight-Council model work inside the pillar tracks (those stay on their own cards; pillars use light-model carriers).
- No brute-force gate sweeps: routine exclusive windows <= 15 min, changed targets + one negative control only.
- No public tag without a matching GitHub Release; manifest versions untouched during dev.
- No weight downloads, no opaque installers, no phone-home binaries.
- No full hand-written `.s` AMDGCN assembly kernel rewrites or broad `asm volatile` blocks that break `STRATA_GEOMETRY` compile-time specialization or blind LLVM's register allocator.
- No Triton production/runtime kernels (RDNA3.5/Wave32 spill and `.hsaco`/Python integration tax; prototype-only) and no host-CPU language rewrites (e.g., pre-alpha LLVM-backed CPU languages) targeting GPU- or DRAM-bandwidth-bound hot paths.

---

## References

In-repo: `docs/RELEASE_SOP.md`, `docs/HALO-REBRAND-PLAN.md`, `docs/ENGINEERING_NOTES.md`, `docs/BATCHING.md`, `docs/KV_PREFETCH.md`, `docs/MEMORY_LAYOUT.md`, `docs/HALO-OPT6-IMPL.md`, `docs/Q8_KV.md`, `docs/DEEPSEEK41.md`, `docs/HY4.md`, `docs/kv-spill-persist-nemochonk-port.md`, `docs/REPORTING_ETHIC.md`, `UPSTREAM.md`, `NOTICE`, `LICENSE`, `PLAN.md`.

House repo (relative paths): `reports/roi-radar/HEAVY3-OPTIMIZATION-PLAYBOOK.md`, `reports/roi-radar/MAYA-DEEP-PATCHMINE-2026-12-24.md`, `reports/roi-radar/GFX1151-PATCHMINE-2026-12-23.md`, `reports/roi-radar/HY4-GFX1151-OPTIMIZATION-AUDIT.md`, `reports/roi-radar/HRX-LOOM-XDNA-AUDIT-2026-12-24.md`, `reports/roi-radar/NPU-ZERO-LOSS-ARCHITECTURE.md`, `reports/roi-radar/patch-mining.md`.

Taskq cards cited: `8075d1`, `181a2a`, `b53fc1`, `ad9e21`, `ce963b`, `435400`, `f92fb5`, `721583`, `643459`, `fc0822`, `93a586`, `79896f`, `22731f`, `d62653`, `81f8b3`, `5543be`, `d8a03c`, `2ba142`, `359f6f`, `25c97e`, `27c131`, `0a4bb7`, `be6427`, `ce92db`, `7a67a0`, `a3e2e1`, `1f7784`, `b849be`, `e64709`, `9d391f`, `91b997`, `9492ff`, `ca533a` (house).

Git commits cited — all 22 verified present in this repository's history at authoring time: `850e5a0`, `c7c36a9`, `948da3db`, `90a2f7d1`, `a357621b`, `ae45fffc`, `dbfb1d3`, `9bffb97`, `dd4267c`, `886925f`, `d57e7dc`, `51b7a7c`, `cc10b8e6`, `245b3c6`, `5a96a8e`, `44b8be9`, `21521db`, `0c0eb54`, `498e5b1`, `7a62ae0`, `605c918`, `3e5d850`.

External/upstream SHAs cited in the body (`445d5f041`, `522d6fdd4`, `9b2d8001a`, `b19543`, `921c5acd4`, `1dc84dc52`, `196fed0bb`) belong to their upstream projects (Niko1221/Strata, mw00/project-maya, gufo-org/gufo) and are design references only — not commits of this repository. Referenced branch notes (`vmm-teardown-hardening`) are historical design context only.

---

## EXL3 expert-offload realpath R4 — negative baseline (`77d788`, 2026-12-31)

- Measured: prefill cache `200.9114` vs staged `200.9903` tok/s (ratio `0.99961`), prefetch `200.9226` (`0.99966`); decode cache `104.6794` vs staged `101.8556` (`1.0277`), prefetch `104.7671` (`1.0286`).
- Frozen PREREG criterion (cache/prefetch not slower than staged prefill) failed by ~0.04%; parity, 10/10 planted negctls, binaries and isolation PASS.
- Outcome: **negative result**, no threshold change, no prefill perf claim; branch `feat/77d788-expert-offload-realpath-bench-r4` @ `03a26c202` preserved default-off/unmerged. Full note: `docs/EXL3_EXPERT_OFFLOAD_REALPATH_R4_REPORT.md`.
