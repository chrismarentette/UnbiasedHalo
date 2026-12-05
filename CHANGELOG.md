# Changelog

## v0.4.0 — 2026-12-05

`gfx1151` (Strix Halo 128 GB UMA) prefill, decode, reasoning-budget, and chat-template release for `Qwen3.8-Flash-Next` (`UD-Q4_K_XL`, `--kv int8`, `--mmap-experts`, `256k` context).

### Highlights
- **End-to-end `reasoning_budget_tokens` and `--short-read 64` TTFT tuning (PR 1, `4de05b4`):**
  - Added `common_reasoning_budget_init` / forced `</think>` termination across `unbiased-strata` and `strata` (`T=1` decode cutoff with clean MTP draft resumption, verified at `budget=0` and `budget=24` including forced cutoffs immediately before tool calls).
  - Kept `--short-read 64` as the default (avoiding `--short-read 512` cold-TTFT regression).
- **RDNA 3.5 Wave32 QSA INT8 decode WMMA (PR 2, `678ed19`):**
  - Enabled `STRATA_QSA_DECODE_WMMA=1` by default on `gfx1151` (`0` VGPR/SGPR spills via `llvm-readelf --notes`).
  - Kernel microbenchmarks (`hip_qsa_decode_wmma_parity --bench`, `cap=2051`): `-26.9%` to `-38.2%` across `n_q=1..16`; `qsa_rows_bench --ctx 131072`: `attn` `+21.4 -> +11.9 us/row`.
  - End-to-end `66k` `turn2_hit` decode jumped `+12.1%` (`50.86 -> 56.99 tok/s`), aggregate `66k` MTP acceptance rose `80.7% -> 85.1%`, and `4,995`-position teacher-forced KL vs `--kv fp16` improved (`0.03480 -> 0.03173`, PPL `4.058` vs `4.060` FP16 ref).
  - Updated `bench/test_gfx906_qsa_query_swizzle_guard.py` (`31/31` passing).
- **`0`-spill prefill WMMA/GDN optimizations (PR 3, `aab4eb9`):**
  - Eliminated the `256`-VGPR `1`-spill issue in `moe_fused_iq.cu` (`native_w11_kernel` `T_Q5_K`/`T_Q5_1`) via `PREFETCH_B` gating (`51/51` zero-spill kernels).
  - Tuned `qsa_prompt_attn.cu` (`prompt_attn_wmma_kernel<false>`): `pa_lds_barrier()` + single-`j` `P*V` `tmp` (`197 -> 179` VGPRs, `0` spills, `-14.4%` to `12.13 ms` at `32k/2048q`).
  - Added `64`-token FP16 WY chunked WMMA GDN (`src/prefill/gdn_chunk_wmma.cuh`, `0` spills, opt-in `STRATA_GDN_CHUNK64=1`) and verified `wmma16` (`STRATA_GDN_CHUNKED=1`, `0` spills) at `13.02 ms` vs `20.52 ms` scalar `quad2c` (`-36.5%`).
  - With `STRATA_PF_F16=1 STRATA_GDN_CHUNKED=1 STRATA_PF_HCDOWN=1 STRATA_WMMA_GEMM=0`: `66k` `turn1_cold` prefill jumped **`+16.8%` (`1,285.44 -> 1,501.84 tok/s`, TTFT `51.99s -> 44.52s`, `-7.48s`)**, `3.2k` jumped **`+15.2%` (`973.09 -> 1,121.19 tok/s`)**, and batched prefill KL vs `--kv fp16` dropped `2.0x` (`0.03392 -> 0.01680` mean, `100.00%` top-1 across 20 prompts).
- **Recommended serving template and flags (Track D):**
  - Verified `jschmied/Qwen-Fixed-Chat-Templates` + `--reasoning-preserve` (`6/6` `tool_valid: true` across `budget=0`, `budget=24`, error recovery, and `66k` 3-turn prefix-cache hits at `0.985s` / `1.046s` TTFT), avoiding stock's `xhigh` default / JSON-arg `HTTP 500` crash and `froggeric` v22.5's `budget=24` expansion and XML/JSON tool-call regressions.
- **Evaluated and discarded (`feat/qfn-ntload-prefill`):**
  - Tested `__builtin_nontemporal_load` (`ntload`) on `moe_f16_kq.cu` / `moe_fused_iq.cu` weight slabs and `moe_combine4_kernel`: `combine` was flat (`-1.5%`) while bypassing L2/MALL on shared expert weight blocks slowed `gemm gate/up` by `+25.9%` (`66k` `turn1_cold` `44.52s -> 47.11s`). Branch discarded prior to release.
- **Build and test hygiene (`7808737`):**
  - Delegated `unbiased-strata` from `Makefile` `strata-hip` to `$(MAKE) frontend`, and pinned `STRATA_QSA_DECODE_WMMA=0` on `qsa_prompt_attn_parity`'s FP32 scalar oracle.

### Verified Strix Halo (`gfx1151`, 128 GB UMA) Benchmark Summary (`Qwen3.8-Flash-Next-UD-Q4_K_XL`, `--kv int8`)
| Workload | Metric | Baseline (`v0.3.4`) | `v0.4.0` | Delta |
|---|---|---:|---:|---:|
| `3.2k` (`3,182` tok, median) | `pp_tps` / TTFT | `973.09` / `3.28s` | **`1,121.19` / `2.84s`** | **`+15.2%`** |
| `3.2k` (`3,182` tok, median) | `tg_tps` | `48.26` (`WMMA=0`) | **`55.53`** | **`+15.1%`** |
| `66k` `turn1_cold` (`66,670` tok) | `pp_tps` / TTFT | `1,285.44` / `51.99s` | **`1,501.84` / `44.52s`** | **`+16.8%` (`-7.48s`)** |
| `66k` `turn1_cold` (`66,670` tok) | `tg_tps` / MTP | `51.23` / `82.1%` | **`56.19` / `85.6%`** | **`+9.7%`** |
| `66k` `turn2_hit` (`cache_n=66665`) | `tg_tps` / TTFT | `50.86` / `1.31s` | **`57.58` / `1.32s`** | **`+13.2%`** |
| `66k` `turn3_hit` (`cache_n=66939`) | `tg_tps` / TTFT | `60.36` / `1.04s` | **`56.94` / `0.84s`** | `tool_valid: true` |
| `quant_quality` (`4,995` pos vs FP16) | KL / PPL | `0.03480` / `4.033` | **`0.03173` / `4.058`** | closer to `4.060` FP16 |
| `quant_quality pcompare` (`20` prefill) | top-1 / KL mean | `100.00%` / `0.03392` | **`100.00%` / `0.01680`** | **`2.0x` lower KL** |
