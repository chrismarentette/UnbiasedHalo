# gfx1151 hot-kernel fatbin triage — 2026-12-26 (v0.6.0 Pillar 3 step 1–3, `id:654ec7`)

Static + runtime triage of the shipped `strata` `.hip_fatbin` on `gfx1151` (TheRock HIP
7.14 / Clang 23, Wave32), per the escalating ROI ladder in `docs/ROADMAP-v0.6.0.md`
Pillar 3: profile/disassemble first, separate compute/stall/spill-bound kernels from the
LPDDR5X bandwidth-bound decode GEMVs, then touch only what the receipts prove.

## Tool: `tools/amd_audit/fatbin_triage.py`

Container-agnostic scan of the `.hip_fatbin` section (8-aligned `EM_AMDGPU` ELF bundles),
per-kernel AMDGPU metadata via `llvm-readelf --notes` (VGPR/SGPR counts, spill counts,
`uses_dynamic_stack`, Wave32 mode), classification (spill-bound / near-cliff at the
64/96/128/256 Wave32 classes / hot-list / bandwidth-class), and a gate mode:

    python3 tools/amd_audit/fatbin_triage.py build-hip/strata \
        --require-clean 'block_topk_reg_kernel|6attendE'

exit 0 = every matched kernel has 0 spill slots; exit 1 names the spilled kernels;
exit 2 = the regex matched nothing (a vacuous audit can never pass). Verified with a
negative control through the house falsification jig (`run_jig.py`): the shipped
production engine binary fails the gate by name
(`FAIL: spill-bound ...block_topk_reg_kernelILi33... sgpr_spill=35`), the rebuilt tree
passes; receipt archived out of tree (`receipt-triage.json`, verifier sha256 `4fe9b64e…`).

## Baseline (main @ `92c71a52`, and the shipped production engine)

65–66 bundles, 2542–2545 kernels, `amdgcn-amd-amdhsa--gfx1151` only, every kernel
Wave32 (`workgroup_processor_mode=1`; RDNA native width). **35 spill-bound kernels:**

| class | count | verdict |
|---|---|---|
| vendored `mul_mat_q<...>` (ggml-cuda mmvq, from `third_party/llama.cpp`) | 32 of 832 instantiations, up to 62 VGPR spill slots at the 256 cap | decode GEMV = LPDDR5X bandwidth class (Pillar 4 receipts); **upstream code, out of scope here — hand-off list for the Pillar 4 lane** |
| `block_topk_reg_kernel<66>` (QSA deep-context decode top-k, reach 33,793..67,584 blocks ≈ 135K–270K cells) | 192 VGPR + 182 VGPR + 194 SGPR spill slots/lane | fixed on this card (below) |
| `block_topk_reg_kernel<33>` (decode top-k up to 135K cells) | 158 VGPR + 35 SGPR spill slots | fixed on this card |
| `attend` (`native_flash_attn.cu` short-step decode, contexts ≤ 256 = the first decode tokens of every conversation) | 256 VGPR + 164 VGPR spill slots | fixed on this card |

The Pillar 3 hot list itself (`wmma_gemm`, `gdn_chunk_wmma`, `qsa_prompt/decode_attn`,
`ds4_*`) ships **zero** spill kernels: the 56 hot-tagged kernels are all spill-free. The
bandwidth-class decode GEMVs are correctly left alone (roadmap item 4: stop
instruction-level tuning once 128-bit coalesced and 0-spill near bus saturation — and the
spill-bound vendored `mul_mat_q` instances are byte-traffic-bound dequant, Pillar 4's
lane, not schedulable from this repo).

## The spill pass (this card)

* `block_topk_reg_kernel<PER>`: `uint32_t key[PER]` was held live across four radix
  passes plus three `PER`-way-unrolled consumers; GreedyRA buried 256 VGPRs + SGPR file
  in scratch. Keys are now recomputed per use (`order_key(sc[b0 + j])`: one L1/L2-hot
  load + integer flip, histogram order-free, emit order and per-lane sums unchanged) with
  `#pragma unroll 8` consumers. **192 VGPR + 182/194 spill → 35 VGPR + 0/0** (`<66>`),
  **158 + 35 s-spill → 35 VGPR + 0/0** (`<33>`). Gate: `qsa_topk_parity --selftest`
  (dispatch-vs-reference identical ids across both reach edges, tied/equal scores,
  decode + prompt paths) plus the `STRATA_TOPK_REG_MIN_BLOCKS=0` reg-always variant, all
  PASS, plus standalone cases 135176/150000/262144 PASS.
* `attend`: capped the 8-row K-dot and 8-tile V loops to `#pragma unroll 2`
  (register-schedule only — row selection `lane % 8 == row`, associative max chains and
  the pinned `k0 == 0` first-addition `__fmaf_rn` contraction are index-ordered).
  **256 VGPR + 164 spill → 138 VGPR + 0.** Gate: `native_flash_attn_fingerprint`
  (public-adapter sweep, widths 1..256, valid/invalid steps, ±mask): `TOTAL
  fnv=efc4f37521dda6ea` **byte-identical pre/post edit**, deterministic across runs.
* Adjacent Wave32/QSA contracts re-run on the final build: `qsa_parity` OK,
  `hip_native_qsa_score` OK, `tools/amd_audit/check_wave32_dpp_guard.py` ok,
  `tools/amd_audit/check_wave32_tripwire.py` ok, `tools/check_isa_guard.py` 0 violations
  (PORTABLE build, matching the shipped binary configuration).

Post-edit audit of the rebuilt tree: **0 spill kernels** in the `strata` target fatbin
(48 bundles / 1622 kernels), `--require-clean` gate PASS. The 32 vendored `mul_mat_q`
spills are unchanged (different target family; upstream code — listed above for Pillar 4).

## Follow-ups this triage feeds (not done here — no receipts yet)

1. **128-VGPR Wave32 cliff candidates** (spill-free, 1–8 VGPRs above a cliff): the
   prefill `attn_chunk_kernel/…_slots_kernel<*, true>` quartet sits at **129** VGPRs with
   15,872 B LDS (256-thread blocks): one VGPR above the 128 class. Only worth attacking
   with a drained-lane occupancy measurement proving the block-count-per-CU effect
   (LDS may bound it first); `b6_mmvq_rows_kernel` family spans 131–136.
2. **Tier-2 `__builtin_amdgcn_sched_group_barrier` interleaving** for the WMMA prefill
   class (`gdn_wmma_scan_kernel` 255 VGPR / 31 KB LDS, `prompt_attn_wmma_kernel` 253/21
   KB, `attn_chunk_wmma_d4` 211/25 KB, `attn_chunk_wmma_i8` 144/13 KB): all 0-spill, so
   any stall win must come from a `rocprofv3` SQ-stall breakdown on a drained lane
   **before** barrier insertion; no compiler-gap proof (missing `s_waitcnt` overlap, DPP
   encoding, or `global_load_b128` `dlc`/`nt` miss) has been recorded yet, so no inline
   asm was added — per the card's own non-goals, asm only for proven gaps.
3. **Runtime receipt of this pass** (`bench/results/p3-amdgcn-spill-pass-2026-12-26.json`):
   interleaved shared-lane medians — at the per-step decode shape (`nq=1`) the spill-free
   kernels are identical; at the hot-L2 multi-query shape the recompute variant reads
   +2..3% (an artifact where the spilled-scratch reloads hit L2; zero scratch wins on
   DRAM traffic in-engine: the old `<66>` block wrote+reloaded ~1.5 MB of LPDDR5X scratch
   per dispatch). End-to-end ABBA of the spill pass is deferred to the Phase D
   exclusive-window stack re-measurement (`docs/ROADMAP-v0.6.0.md` §Phase D): a credible
   e2e number needs >= 2 cold loads of the 256k production model, beyond the routine
   <=15 min window budget. Negative controls: perturbing the `attend` V-dequant scale
   diverges the fingerprint digest; a ties-counted-as-greater `block_topk_reg_kernel`
   mutant fails `qsa_topk_parity` by name (0/8 identical ids); both restored trees PASS.
