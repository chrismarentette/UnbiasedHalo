# UnbiasedHalo Results Notebook

<!-- Auto-generated deterministically by tools/render_results_notebook.py — edit bench/notebook/ ledgers, not this file. -->

> **Latest receipt:** `2026-12-21` · **Entries:** `114` (`76` Class 1, `15` Class 2 KLD, `8` Class 3 lossy, `12` rejected negatives) · **Competitor refs:** `17` · **Validator:** `python3 tools/render_results_notebook.py --validate`

Living, GitHub-friendly performance and parity ledger aligned with [`docs/REPORTING_ETHIC.md`](REPORTING_ETHIC.md) and [`docs/RELEASE_SOP.md`](RELEASE_SOP.md). Every UnbiasedHalo row traces to a committed receipt with verified SHA-256; community/competitor references live separately in [`bench/notebook/competitors.yaml`](../bench/notebook/competitors.yaml) with mandatory source URL/receipt, date, quant/ctx/flags, and comparability tag.

## 1. Summary: Latest vs Prior Release vs Competitor vs Roofline

Grouped by `(model, quant, ctx_bin)` for `Class 1` non-rejected `gfx1151` throughput runs. Competitor column prefers `apples_to_apples` over `directional`; see Section 3 for KV/ctx caveats. Roofline is theoretical `256 GB/s` bus ceiling from [`bench/notebook/roofline.yaml`](../bench/notebook/roofline.yaml).

| Model (`Quant`) | Ctx | Latest `pp / tg` | Prior `pp / tg` | Competitor `pp / tg` | Roofline `tg` |
|---|---|---:|---:|---:|---:|
| **Qwen3.8-Flash-Next** (`UD-Q4_K_XL`) | `~3.2k` | `971.2 / 49.6` (v0.5.0) | `1,010.2 / 43.3` (v0.5.0-rc.1) | `622.2 / 47.7` (talus-public, a2a) | `70–83` |
| **Qwen3.8-Flash-Next** (`UD-Q4_K_XL`) | `~8k` | `1,252.8 / 60.9` (v0.4.2) | — | `1,001.2 / 52.0` (talus-public, a2a) | `70–83` |
| **Qwen3.8-Flash-Next** (`UD-Q4_K_XL`) | `~16k` | `1,345.9 / 47.9` (v0.5.0) | `1,348.8 / 47.9` (v0.5.0-rc.1) | — | `70–83` |
| **Qwen3.8-Flash-Next** (`UD-Q4_K_XL`) | `~64k` | `1,305.6 / 47.7` (v0.5.0) | `1,307.2 / 47.8` (v0.5.0-rc.1) | `1,247.3 / 44.4` (talus-public, a2a) | `70–83` |
| **Qwen4-35B-A3B** (`UD-IQ3_XXS`) | `~3.2k` | `907.3 / 65.7` (v0.4.10) | `1,540.1 / 73.1` (v0.4.6) | `1,184.8 / 48.2` (strix-llama.cpp, dir) | `177–217` |
| **Qwen4-35B-A3B** (`UD-IQ3_XXS`) | `~8k` | `1,821.2 / 91.4` (v0.4.6) | — | `1,095.0 / 48.0` (strix-llama.cpp, dir) | `177–217` |
| **Qwen4-35B-A3B** (`UD-IQ3_XXS`) | `~64k` | `1,811.3 / 65.4` (v0.4.10) | `1,775.8 / 84.7` (v0.4.6) | `1,034.3 / 45.8` (strix-llama.cpp, dir) | `177–217` |

*`a2a` = apples-to-apples (same host/pack/KV/ctx/prompts); `dir` = directional (differs in KV, ctx, backend, or harness). Note: `v0.5.0` ABBA uses greedy `T=0` (`medium_16k`/`62k`) while `v0.4.2` shootout used `~3.2k`/`~8k`/`~64k`; see Section 2 for exact prompt counts and IQR spreads.*

## 2. UnbiasedHalo Provable Ledger (`bench/notebook/entries.jsonl`)

### 2.1 Class 1 Throughput & Deterministic Parity

#### Qwen3.8-Flash-Next (`UD-Q4_K_XL`)

| Release / Arm | Ctx | `pp` med (IQR) | `tg` med (IQR) | MTP% | Parity SHA | Receipt |
|---|---|---:|---:|---:|---|---|
| `v0.4.2` / `T=1` | `~3.2k` | `989.5 (1.2)` | `48.22 (1.38)` | 81.5% | `8c1b4e0995a8` | [`v042-strix-halo-shootout`](../bench/results/v042-strix-halo-shootout.json) |
| `v0.4.2` / `T=2` | `~3.2k` | `639.2` | `36.78 (3.27)` | 79.1% | `13b8a8368ce8` | [`v042-strix-halo-shootout`](../bench/results/v042-strix-halo-shootout.json) |
| `v0.4.2` / `T=1` | `~8k` | `1,252.8 (1.2)` | `60.86 (2.16)` | 88.2% | `45188cb65122` | [`v042-strix-halo-shootout`](../bench/results/v042-strix-halo-shootout.json) |
| `v0.4.2` / `T=2` | `~8k` | `775.8 (1.8)` | `41.91 (1.60)` | 80.8% | `0007b582746f` | [`v042-strix-halo-shootout`](../bench/results/v042-strix-halo-shootout.json) |
| `v0.4.2` / `T=1` | `~64k` | `1,256.0 (0.9)` | `44.77 (1.14)` | 64.2% | `d040dd809cc1` | [`v042-strix-halo-shootout`](../bench/results/v042-strix-halo-shootout.json) |
| `v0.4.2` / `T=2` | `~64k` | `784.1 (0.4)` | `31.91 (0.43)` | 65.1% | `379388b2b2cf` | [`v042-strix-halo-shootout`](../bench/results/v042-strix-halo-shootout.json) |
| `v0.4.8` / `A:baseline_v047 T1` | `~3.2k` | `960.4` | `45.94 (9.76)` | 76.3% | `63b4f698931c` | [`v048-qfn-abba`](../bench/results/v048-qfn-abba.json) |
| `v0.4.8` / `B:v048_ch1_nollc T1` | `~3.2k` | `805.3` | `54.36 (4.04)` | 75.8% | `63b4f698931c` | [`v048-qfn-abba`](../bench/results/v048-qfn-abba.json) |
| `v0.4.8` / `A:baseline_v047 T2` | `~3.2k` | `639.5` | `31.16 (2.73)` | 72.6% | `aa77269a3525` | [`v048-qfn-abba`](../bench/results/v048-qfn-abba.json) |
| `v0.4.8` / `B:v048_ch1_nollc T2` | `~3.2k` | `695.1` | `31.42 (2.30)` | 72.2% | `n_a` | [`v048-qfn-abba`](../bench/results/v048-qfn-abba.json) |
| `v0.4.8` / `A:baseline_v047 T1` | `~64k` | `1,423.4` | `55.69 (0.01)` | 75.6% | `5780b8b0699f` | [`v048-qfn-abba`](../bench/results/v048-qfn-abba.json) |
| `v0.4.8` / `B:v048_ch1_nollc T1` | `~64k` | `1,380.3` | `55.97 (0.02)` | 75.6% | `5780b8b0699f` | [`v048-qfn-abba`](../bench/results/v048-qfn-abba.json) |
| `v0.4.8` / `A:baseline_v047 T2` | `~64k` | `876.3` | `40.95 (1.20)` | 75.0% | `1696ab0ec755` | [`v048-qfn-abba`](../bench/results/v048-qfn-abba.json) |
| `v0.4.8` / `B:v048_ch1_nollc T2` | `~64k` | `877.0` | `40.75 (1.57)` | 76.8% | `1696ab0ec755` | [`v048-qfn-abba`](../bench/results/v048-qfn-abba.json) |
| `v0.4.10` / `0_baseline` | `~3.2k` | `974.6 (112.7)` | `38.70 (0.34)` | 56.1% | `n_a` | [`v0410-wave1-wave2-abba`](../bench/results/v0410-wave1-wave2-abba.json) |
| `v0.4.10` / `1_wave1` | `~3.2k` | `1,085.7 (13.0)` | `39.94 (0.68)` | 56.1% | `n_a` | [`v0410-wave1-wave2-abba`](../bench/results/v0410-wave1-wave2-abba.json) |
| `v0.4.10` / `2_pr1_tiled` | `~3.2k` | `835.2 (93.0)` | `37.69 (2.98)` | 56.1% | `n_a` | [`v0410-wave1-wave2-abba`](../bench/results/v0410-wave1-wave2-abba.json) |
| `v0.4.10` / `3_pr2_d4` | `~3.2k` | `1,041.6 (7.1)` | `35.95 (3.73)` | 58.0% | `n_a` | [`v0410-wave1-wave2-abba`](../bench/results/v0410-wave1-wave2-abba.json) |
| `v0.4.10` / `4_pr3a_def` | `~3.2k` | `1,026.0 (25.9)` | `39.25 (0.02)` | 58.0% | `n_a` | [`v0410-wave1-wave2-abba`](../bench/results/v0410-wave1-wave2-abba.json) |
| `v0.4.10` / `0_baseline` | `~64k` | `1,510.5 (6.6)` | `40.67 (1.37)` | 60.6% | `n_a` | [`v0410-wave1-wave2-abba`](../bench/results/v0410-wave1-wave2-abba.json) |
| `v0.4.10` / `1_wave1` | `~64k` | `1,506.2 (4.2)` | `40.63 (1.43)` | 60.6% | `n_a` | [`v0410-wave1-wave2-abba`](../bench/results/v0410-wave1-wave2-abba.json) |
| `v0.4.10` / `2_pr1_tiled` | `~64k` | `1,508.5 (4.5)` | `40.67 (1.40)` | 60.6% | `n_a` | [`v0410-wave1-wave2-abba`](../bench/results/v0410-wave1-wave2-abba.json) |
| `v0.4.10` / `3_pr2_d4` | `~64k` | `1,500.8 (0.7)` | `41.75 (1.38)` | 63.0% | `n_a` | [`v0410-wave1-wave2-abba`](../bench/results/v0410-wave1-wave2-abba.json) |
| `v0.4.10` / `4_pr3a_def` | `~64k` | `1,503.8 (0.4)` | `41.62 (1.35)` | 63.0% | `n_a` | [`v0410-wave1-wave2-abba`](../bench/results/v0410-wave1-wave2-abba.json) |
| `gate-2026-12-18` / `halo-opt2-base` | `~3.2k` | `—` | `46.49` | — | `bit_exact` | [`e3a7e7-halo-opt-gate-2026-12-18`](../bench/results/e3a7e7-halo-opt-gate-2026-12-18.json) |
| `gate-2026-12-18` / `halo-opt2-cand` | `~3.2k` | `—` | `46.95` | — | `bit_exact` | [`e3a7e7-halo-opt-gate-2026-12-18`](../bench/results/e3a7e7-halo-opt-gate-2026-12-18.json) |
| `gate-2026-12-18` / `halo-opt2-base` | `~16k` | `—` | `45.74` | — | `bit_exact` | [`e3a7e7-halo-opt-gate-2026-12-18`](../bench/results/e3a7e7-halo-opt-gate-2026-12-18.json) |
| `gate-2026-12-18` / `halo-opt2-cand` | `~16k` | `—` | `47.73` | — | `bit_exact` | [`e3a7e7-halo-opt-gate-2026-12-18`](../bench/results/e3a7e7-halo-opt-gate-2026-12-18.json) |
| `gate-2026-12-18` / `halo-opt2-base` | `~64k` | `—` | `47.16` | — | `bit_exact` | [`e3a7e7-halo-opt-gate-2026-12-18`](../bench/results/e3a7e7-halo-opt-gate-2026-12-18.json) |
| `gate-2026-12-18` / `halo-opt2-cand` | `~64k` | `—` | `47.15` | — | `bit_exact` | [`e3a7e7-halo-opt-gate-2026-12-18`](../bench/results/e3a7e7-halo-opt-gate-2026-12-18.json) |
| `v0.5.0-rc.1` / `rc-a` | `~3.2k` | `1,010.7 (1.4)` | `45.91 (1.51)` | 71.8% | `5945fb5ad317` | [`abba_a_u4_rounds4`](../bench/results/abba_a_u4_rounds4.json) |
| `v0.5.0-rc.1` / `rc-a` | `~3.2k` | `1,009.3 (8.5)` | `43.77 (4.60)` | 71.8% | `5945fb5ad317` | [`abba_b_u4_rounds4`](../bench/results/abba_b_u4_rounds4.json) |
| `v0.5.0-rc.1` / `rc-a0` | `~3.2k` | `965.5 (4.4)` | `49.27 (1.57)` | 77.0% | `c859995538e2` | [`abba_a_u4_rounds4`](../bench/results/abba_a_u4_rounds4.json) |
| `v0.5.0-rc.1` / `rc-b` | `~3.2k` | `1,008.9 (2.6)` | `43.31 (5.46)` | 71.8% | `5945fb5ad317` | [`abba_b_u4_rounds4`](../bench/results/abba_b_u4_rounds4.json) |
| `v0.5.0-rc.1` / `rc-b` | `~3.2k` | `997.0 (30.7)` | `39.82 (2.64)` | 71.8% | `5945fb5ad317` | [`abba_c_u4_rounds4`](../bench/results/abba_c_u4_rounds4.json) |
| `v0.5.0-rc.1` / `rc-c` | `~3.2k` | `1,010.7 (6.7)` | `45.80 (1.54)` | 71.8% | `5945fb5ad317` | [`abba_c_u4_rounds4`](../bench/results/abba_c_u4_rounds4.json) |
| `v0.5.0-rc.1` / `rc-a` | `~16k` | `1,295.5 (3.9)` | `47.86 (1.51)` | 70.3% | `0ff9afcb934e` | [`abba_a_u4_rounds4`](../bench/results/abba_a_u4_rounds4.json) |
| `v0.5.0-rc.1` / `rc-a` | `~16k` | `1,300.0 (3.0)` | `47.82 (0.04)` | 70.1% | `0ff9afcb934e` | [`abba_b_u4_rounds4`](../bench/results/abba_b_u4_rounds4.json) |
| `v0.5.0-rc.1` / `rc-a0` | `~16k` | `1,341.3 (8.6)` | `47.79 (0.15)` | 70.9% | `0ff9afcb934e` | [`abba_a_u4_rounds4`](../bench/results/abba_a_u4_rounds4.json) |
| `v0.5.0-rc.1` / `rc-b` | `~16k` | `1,298.0 (2.6)` | `47.91 (1.19)` | 69.8% | `0ff9afcb934e` | [`abba_b_u4_rounds4`](../bench/results/abba_b_u4_rounds4.json) |
| `v0.5.0-rc.1` / `rc-b` | `~16k` | `1,301.6 (2.0)` | `47.89 (0.82)` | 69.6% | `0ff9afcb934e` | [`abba_c_u4_rounds4`](../bench/results/abba_c_u4_rounds4.json) |
| `v0.5.0-rc.1` / `rc-c` | `~16k` | `1,298.2 (8.1)` | `47.93 (0.09)` | 70.3% | `0ff9afcb934e` | [`abba_c_u4_rounds4`](../bench/results/abba_c_u4_rounds4.json) |
| `v0.5.0-rc.1` / `rc-a` | `~64k` | `1,259.5 (3.3)` | `47.68 (0.35)` | 70.0% | `019ebf439d5f` | [`abba_a_u4_rounds4`](../bench/results/abba_a_u4_rounds4.json) |
| `v0.5.0-rc.1` / `rc-a` | `~64k` | `1,258.0 (2.5)` | `47.65 (0.02)` | 70.1% | `019ebf439d5f` | [`abba_b_u4_rounds4`](../bench/results/abba_b_u4_rounds4.json) |
| `v0.5.0-rc.1` / `rc-a0` | `~64k` | `1,296.5 (6.3)` | `47.22 (0.08)` | 69.5% | `019ebf439d5f` | [`abba_a_u4_rounds4`](../bench/results/abba_a_u4_rounds4.json) |
| `v0.5.0-rc.1` / `rc-b` | `~64k` | `1,257.8 (3.7)` | `47.81 (0.05)` | 70.1% | `019ebf439d5f` | [`abba_b_u4_rounds4`](../bench/results/abba_b_u4_rounds4.json) |
| `v0.5.0-rc.1` / `rc-b` | `~64k` | `1,258.2 (2.7)` | `47.79 (0.03)` | 70.2% | `019ebf439d5f` | [`abba_c_u4_rounds4`](../bench/results/abba_c_u4_rounds4.json) |
| `v0.5.0-rc.1` / `rc-c` | `~64k` | `1,258.8 (1.8)` | `47.80 (0.07)` | 70.1% | `019ebf439d5f` | [`abba_c_u4_rounds4`](../bench/results/abba_c_u4_rounds4.json) |
| `v0.5.0-rc.1` / `rc-189c73` | `~3.2k` | `1,010.2 (14.7)` | `43.34 (5.54)` | 71.8% | `5945fb5ad317` | [`confirm_q8_inline_cap_u4_rounds4`](../bench/results/confirm_q8_inline_cap_u4_rounds4.json) |
| `v0.5.0-rc.1` / `rc-a0` | `~3.2k` | `971.2 (2.1)` | `49.53 (0.03)` | 77.2% | `c859995538e2` | [`confirm_q8_inline_cap_u4_rounds4`](../bench/results/confirm_q8_inline_cap_u4_rounds4.json) |
| `v0.5.0-rc.1` / `rc-189c73` | `~16k` | `1,348.8 (3.7)` | `47.92 (0.10)` | 69.8% | `0ff9afcb934e` | [`confirm_q8_inline_cap_u4_rounds4`](../bench/results/confirm_q8_inline_cap_u4_rounds4.json) |
| `v0.5.0-rc.1` / `rc-a0` | `~16k` | `1,356.1 (3.3)` | `47.97 (0.01)` | 70.9% | `0ff9afcb934e` | [`confirm_q8_inline_cap_u4_rounds4`](../bench/results/confirm_q8_inline_cap_u4_rounds4.json) |
| `v0.5.0-rc.1` / `rc-189c73` | `~64k` | `1,307.2 (12.8)` | `47.77 (0.02)` | 70.1% | `019ebf439d5f` | [`confirm_q8_inline_cap_u4_rounds4`](../bench/results/confirm_q8_inline_cap_u4_rounds4.json) |
| `v0.5.0-rc.1` / `rc-a0` | `~64k` | `1,308.3 (3.8)` | `47.27 (0.03)` | 69.4% | `019ebf439d5f` | [`confirm_q8_inline_cap_u4_rounds4`](../bench/results/confirm_q8_inline_cap_u4_rounds4.json) |
| `v0.5.0` / `rc-base` | `~3.2k` | `969.5 (78.8)` | `49.35 (0.94)` | 76.8% | `c859995538e2` | [`v050-final-abba-u4-rounds4`](../bench/results/v050-final-abba-u4-rounds4.json) |
| `v0.5.0` / `rc-final` | `~3.2k` | `971.2 (1.6)` | `49.56 (1.34)` | 77.0% | `c859995538e2` | [`v050-final-abba-u4-rounds4`](../bench/results/v050-final-abba-u4-rounds4.json) |
| `v0.5.0` / `rc-base` | `~16k` | `1,345.5 (8.2)` | `47.88 (0.03)` | 70.9% | `0ff9afcb934e` | [`v050-final-abba-u4-rounds4`](../bench/results/v050-final-abba-u4-rounds4.json) |
| `v0.5.0` / `rc-final` | `~16k` | `1,345.9 (2.4)` | `47.90 (1.52)` | 70.3% | `0ff9afcb934e` | [`v050-final-abba-u4-rounds4`](../bench/results/v050-final-abba-u4-rounds4.json) |
| `v0.5.0` / `rc-base` | `~64k` | `1,304.7 (4.2)` | `47.20 (0.04)` | 69.5% | `019ebf439d5f` | [`v050-final-abba-u4-rounds4`](../bench/results/v050-final-abba-u4-rounds4.json) |
| `v0.5.0` / `rc-final` | `~64k` | `1,305.6 (1.0)` | `47.71 (0.07)` | 70.1% | `019ebf439d5f` | [`v050-final-abba-u4-rounds4`](../bench/results/v050-final-abba-u4-rounds4.json) |

#### Qwen4-35B-A3B (`UD-IQ3_XXS`)

| Release / Arm | Ctx | `pp` med (IQR) | `tg` med (IQR) | MTP% | Parity SHA | Receipt |
|---|---|---:|---:|---:|---|---|
| `v0.4.6` / `q4_no_mtp` | `~3.2k` | `1,552.3` | `55.27` | 61.0% | `ca16fcf37669` | [`v046-q4-mtp`](../bench/results/v046-q4-mtp.json) |
| `v0.4.6` / `q4_with_mtp` | `~3.2k` | `1,540.1` | `73.07` | 76.2% | `ca16fcf37669` | [`v046-q4-mtp`](../bench/results/v046-q4-mtp.json) |
| `v0.4.6` / `q4_no_mtp` | `~8k` | `1,835.5` | `66.53` | 75.0% | `ca16fcf37669` | [`v046-q4-mtp`](../bench/results/v046-q4-mtp.json) |
| `v0.4.6` / `q4_with_mtp` | `~8k` | `1,821.2` | `91.44` | 77.4% | `ca16fcf37669` | [`v046-q4-mtp`](../bench/results/v046-q4-mtp.json) |
| `v0.4.6` / `q4_no_mtp` | `~64k` | `1,792.3` | `71.99` | 81.2% | `ca16fcf37669` | [`v046-q4-mtp`](../bench/results/v046-q4-mtp.json) |
| `v0.4.6` / `q4_with_mtp` | `~64k` | `1,775.8` | `84.71` | 87.0% | `ca16fcf37669` | [`v046-q4-mtp`](../bench/results/v046-q4-mtp.json) |
| `v0.4.10` / `0_baseline` | `~3.2k` | `909.8 (1.8)` | `69.86 (0.82)` | 66.2% | `n_a` | [`v0410-wave1-wave2-abba`](../bench/results/v0410-wave1-wave2-abba.json) |
| `v0.4.10` / `1_wave1` | `~3.2k` | `907.0 (0.1)` | `70.00 (0.89)` | 66.2% | `n_a` | [`v0410-wave1-wave2-abba`](../bench/results/v0410-wave1-wave2-abba.json) |
| `v0.4.10` / `2_pr1_tiled` | `~3.2k` | `908.5 (3.4)` | `70.12 (0.81)` | 66.2% | `n_a` | [`v0410-wave1-wave2-abba`](../bench/results/v0410-wave1-wave2-abba.json) |
| `v0.4.10` / `3_pr2_d4` | `~3.2k` | `904.9 (0.2)` | `65.70 (1.39)` | 55.9% | `n_a` | [`v0410-wave1-wave2-abba`](../bench/results/v0410-wave1-wave2-abba.json) |
| `v0.4.10` / `4_pr3a_def` | `~3.2k` | `907.3 (1.7)` | `65.70 (1.32)` | 55.9% | `n_a` | [`v0410-wave1-wave2-abba`](../bench/results/v0410-wave1-wave2-abba.json) |
| `v0.4.10` / `0_baseline` | `~64k` | `1,802.7 (5.0)` | `65.44 (4.11)` | 65.3% | `n_a` | [`v0410-wave1-wave2-abba`](../bench/results/v0410-wave1-wave2-abba.json) |
| `v0.4.10` / `1_wave1` | `~64k` | `1,800.9 (3.7)` | `65.51 (4.07)` | 65.3% | `n_a` | [`v0410-wave1-wave2-abba`](../bench/results/v0410-wave1-wave2-abba.json) |
| `v0.4.10` / `2_pr1_tiled` | `~64k` | `1,801.9 (3.1)` | `65.29 (3.84)` | 65.3% | `n_a` | [`v0410-wave1-wave2-abba`](../bench/results/v0410-wave1-wave2-abba.json) |
| `v0.4.10` / `3_pr2_d4` | `~64k` | `1,798.3 (2.3)` | `64.97 (5.76)` | 63.9% | `n_a` | [`v0410-wave1-wave2-abba`](../bench/results/v0410-wave1-wave2-abba.json) |
| `v0.4.10` / `4_pr3a_def` | `~64k` | `1,811.3 (2.2)` | `65.44 (5.61)` | 63.9% | `n_a` | [`v0410-wave1-wave2-abba`](../bench/results/v0410-wave1-wave2-abba.json) |

### 2.2 Class 2 (Quantization KLD) & Class 3 (Lossy Opt-In)

| Class | Model (`Quant`) | Arm / Ctx | Metric | Verdict | Receipt |
|---|---|---|---|---|---|
| `Class 2` | **Qwen3.8-Flash-Next** (`ISTA-GSQ-RCO-IQ3_S`) | `ggml-ista` / `n/a` | KLD `0.1683`, top1 `89.0%`, PPL `2.382` | `informational` | [`qfn-true-bf16-kld-ladder-2026-12-18`](../bench/results/qfn-true-bf16-kld-ladder-2026-12-18.json) |
| `Class 2` | **Qwen3.8-Flash-Next** (`ISTA-GSQ-RCO-IQ3_XXS`) | `ggml-ista` / `n/a` | KLD `0.2780`, top1 `86.3%`, PPL `2.535` | `informational` | [`qfn-true-bf16-kld-ladder-2026-12-18`](../bench/results/qfn-true-bf16-kld-ladder-2026-12-18.json) |
| `Class 2` | **Qwen3.8-Flash-Next** (`UD-IQ3_XXS`) | `ggml-unsloth` / `n/a` | KLD `0.1370`, top1 `90.6%`, PPL `2.302` | `informational` | [`qfn-true-bf16-kld-ladder-2026-12-18`](../bench/results/qfn-true-bf16-kld-ladder-2026-12-18.json) |
| `Class 2` | **Qwen3.8-Flash-Next** (`UD-IQ4_XS`) | `ggml-unsloth` / `n/a` | KLD `0.0923`, top1 `92.6%`, PPL `2.249` | `informational` | [`qfn-true-bf16-kld-ladder-2026-12-18`](../bench/results/qfn-true-bf16-kld-ladder-2026-12-18.json) |
| `Class 2` | **Qwen3.8-Flash-Next** (`UD-Q3_K_XL`) | `ggml-unsloth` / `n/a` | KLD `0.1132`, top1 `91.6%`, PPL `2.268` | `informational` | [`qfn-true-bf16-kld-ladder-2026-12-18`](../bench/results/qfn-true-bf16-kld-ladder-2026-12-18.json) |
| `Class 2` | **Qwen3.8-Flash-Next** (`UD-Q4_K_XL`) | `ggml-unsloth` / `n/a` | KLD `0.0673`, top1 `93.4%`, PPL `2.321` | `informational` | [`qfn-true-bf16-kld-ladder-2026-12-18`](../bench/results/qfn-true-bf16-kld-ladder-2026-12-18.json) |
| `Class 2` | **Qwen4-35B-A3B** (`GSQ-RCO-IQ3_XXS`) | `ggml-ista` / `n/a` | KLD `0.1084`, top1 `87.4%`, PPL `4.050` | `informational` | [`halo-opt4-g2-qwen4-2026-12-18`](../bench/results/halo-opt4-g2-qwen4-2026-12-18.json) |
| `Class 2` | **Qwen4-35B-A3B** (`STQ-2.500bpw`) | `stq-trellis` / `n/a` | KLD `0.0975`, top1 `88.5%`, PPL `4.130` | `informational` | [`halo-opt4-g2-qwen4-2026-12-18`](../bench/results/halo-opt4-g2-qwen4-2026-12-18.json) |
| `Class 2` | **Qwen4-35B-A3B** (`STQ-2.750bpw`) | `stq-trellis` / `n/a` | KLD `0.0878`, top1 `89.1%`, PPL `4.035` | `informational` | [`halo-opt4-g2-qwen4-2026-12-18`](../bench/results/halo-opt4-g2-qwen4-2026-12-18.json) |
| `Class 2` | **Qwen4-35B-A3B** (`STQ-3.000bpw`) | `stq-trellis` / `n/a` | KLD `0.0771`, top1 `89.7%`, PPL `4.014` | `informational` | [`halo-opt4-g2-qwen4-2026-12-18`](../bench/results/halo-opt4-g2-qwen4-2026-12-18.json) |
| `Class 2` | **Qwen4-35B-A3B** (`STQ-4.000bpw`) | `stq-trellis` / `n/a` | KLD `0.0514`, top1 `91.8%`, PPL `4.056` | `informational` | [`halo-opt4-g2-qwen4-2026-12-18`](../bench/results/halo-opt4-g2-qwen4-2026-12-18.json) |
| `Class 2` | **Qwen4-35B-A3B** (`UD-IQ2_XXS`) | `ggml-unsloth` / `n/a` | KLD `0.1601`, top1 `85.1%`, PPL `3.904` | `informational` | [`halo-opt4-g2-qwen4-2026-12-18`](../bench/results/halo-opt4-g2-qwen4-2026-12-18.json) |
| `Class 2` | **Qwen4-35B-A3B** (`UD-IQ3_XXS`) | `ggml-unsloth` / `n/a` | KLD `0.0691`, top1 `90.2%`, PPL `3.882` | `informational` | [`halo-opt4-g2-qwen4-2026-12-18`](../bench/results/halo-opt4-g2-qwen4-2026-12-18.json) |
| `Class 2` | **Qwen4-35B-A3B** (`UD-IQ4_XS`) | `ggml-unsloth` / `n/a` | KLD `0.0579`, top1 `90.7%`, PPL `4.025` | `informational` | [`halo-opt4-g2-qwen4-2026-12-18`](../bench/results/halo-opt4-g2-qwen4-2026-12-18.json) |
| `Class 2` | **Qwen4-35B-A3B** (`UD-Q4_K_XL`) | `ggml-unsloth` / `n/a` | KLD `0.0438`, top1 `92.1%`, PPL `3.991` | `informational` | [`halo-opt4-g2-qwen4-2026-12-18`](../bench/results/halo-opt4-g2-qwen4-2026-12-18.json) |
| `Class 3` | **Inkling-2-Mini** (`UD-Q4_K_XL`) | `IK2_PHOTON_523=0` / `~16k` | `1,298.4 / 31.4` tok/s, MTP `25.9%` | `baseline` | [`ik2_photon_phase_a_970c4cb`](../bench/results/ik2_photon_phase_a_970c4cb.json) |
| `Class 3` | **Inkling-2-Mini** (`UD-Q4_K_XL`) | `IK2_PHOTON_523=1` / `~16k` | `1,334.7 / 34.5` tok/s, MTP `43.5%` | `opt_in_only` | [`ik2_photon_phase_a_970c4cb`](../bench/results/ik2_photon_phase_a_970c4cb.json) |
| `Class 3` | **Inkling-2-Mini** (`UD-Q4_K_XL`) | `IK2_PHOTON_523=0` / `~64k` | `1,102.6 / 26.6` tok/s, MTP `41.3%` | `baseline` | [`ik2_photon_phase_a_970c4cb`](../bench/results/ik2_photon_phase_a_970c4cb.json) |
| `Class 3` | **Inkling-2-Mini** (`UD-Q4_K_XL`) | `IK2_PHOTON_523=1` / `~64k` | `1,231.7 / 33.0` tok/s, MTP `65.3%` | `opt_in_only` | [`ik2_photon_phase_a_970c4cb`](../bench/results/ik2_photon_phase_a_970c4cb.json) |
| `Class 3` | **Inkling-2-Mini** (`UD-Q4_K_XL`) | `IK2_PHOTON_523=0` / `~128k` | `896.3 / 23.5` tok/s, MTP `49.2%` | `baseline` | [`ik2_photon_phase_a_970c4cb`](../bench/results/ik2_photon_phase_a_970c4cb.json) |
| `Class 3` | **Inkling-2-Mini** (`UD-Q4_K_XL`) | `IK2_PHOTON_523=1` / `~128k` | `1,109.4 / 29.6` tok/s, MTP `59.2%` | `opt_in_only` | [`ik2_photon_phase_a_970c4cb`](../bench/results/ik2_photon_phase_a_970c4cb.json) |
| `Class 3` | **Inkling-2-Mini** (`UD-Q4_K_XL`) | `IK2_PHOTON_523=0` / `~250k+` | `668.1 / 17.3` tok/s, MTP `33.3%` | `baseline` | [`ik2_photon_phase_a_970c4cb`](../bench/results/ik2_photon_phase_a_970c4cb.json) |
| `Class 3` | **Inkling-2-Mini** (`UD-Q4_K_XL`) | `IK2_PHOTON_523=1` / `~250k+` | `947.3 / 22.9` tok/s, MTP `35.9%` | `opt_in_only` | [`ik2_photon_phase_a_970c4cb`](../bench/results/ik2_photon_phase_a_970c4cb.json) |

### 2.3 Rejected / Negative Results

| Date | Model | Arm / Experiment | Delta / Result | Receipt |
|---|---|---|---|---|
| `2026-12-06` | Qwen3.8-Flash-Next | `C:v048_ch1_ch2_llc T1` (~64k) | `1,403.3 / 50.2` — Arm C rejected (LLC prefetch, deep_context_T1; -9.8% 64k T=1). | [`v048-qfn-abba`](../bench/results/v048-qfn-abba.json) |
| `2026-12-06` | Qwen3.8-Flash-Next | `C:v048_ch1_ch2_llc T2` (~64k) | `861.4 / 39.6` — Arm C rejected (LLC prefetch, deep_context_T2; -9.8% 64k T=1). | [`v048-qfn-abba`](../bench/results/v048-qfn-abba.json) |
| `2026-12-06` | Qwen3.8-Flash-Next | `C:v048_ch1_ch2_llc T1` (~3.2k) | `799.1 / 42.7` — Arm C rejected (LLC prefetch, short_mixed_T1; -9.8% 64k T=1). | [`v048-qfn-abba`](../bench/results/v048-qfn-abba.json) |
| `2026-12-06` | Qwen3.8-Flash-Next | `C:v048_ch1_ch2_llc T2` (~3.2k) | `642.9 / 34.7` — Arm C rejected (LLC prefetch, short_mixed_T2; -9.8% 64k T=1). | [`v048-qfn-abba`](../bench/results/v048-qfn-abba.json) |
| `2026-12-10` | Qwen3.8-Flash-Next | `u_a_retained_pm4_libhsa` (multi) | `+0.31%` tg — FALSIFIED (no merge) | [`w2-u4-negatives-2026-12-10`](../bench/results/w2-u4-negatives-2026-12-10.json) |
| `2026-12-10` | Qwen4-35B-A3B | `u_b_dflash2_fixed_depth` (multi) | `-26.36%` tg — FALSIFIED (no merge) | [`w2-u4-negatives-2026-12-10`](../bench/results/w2-u4-negatives-2026-12-10.json) |
| `2026-12-10` | Qwen4-35B-A3B | `u_c_halo_q4_thread_scorer` (multi) | `-0.14%` tg — FALSIFIED (no merge; branch retained for future silicon) | [`w2-u4-negatives-2026-12-10`](../bench/results/w2-u4-negatives-2026-12-10.json) |
| `2026-12-13` | Qwen3.8-Flash-Next | `5_allon` (~64k) | `1,503.0 / 41.6` — PR3b MtpCostDepth rejected (-5.27% Qwen4 58.3k). | [`v0410-wave1-wave2-abba`](../bench/results/v0410-wave1-wave2-abba.json) |
| `2026-12-13` | Qwen3.8-Flash-Next | `5_allon` (~3.2k) | `1,098.3 / 39.2` — PR3b MtpCostDepth rejected (-5.27% Qwen4 58.3k). | [`v0410-wave1-wave2-abba`](../bench/results/v0410-wave1-wave2-abba.json) |
| `2026-12-13` | Qwen4-35B-A3B | `5_allon` (~64k) | `1,812.2 / 62.0` — PR3b MtpCostDepth rejected (-5.27% Qwen4 58.3k). | [`v0410-wave1-wave2-abba`](../bench/results/v0410-wave1-wave2-abba.json) |
| `2026-12-13` | Qwen4-35B-A3B | `5_allon` (~3.2k) | `906.9 / 65.1` — PR3b MtpCostDepth rejected (-5.27% Qwen4 58.3k). | [`v0410-wave1-wave2-abba`](../bench/results/v0410-wave1-wave2-abba.json) |
| `2026-12-18` | Qwen4-35B-A3B | `halo-opt3-dflash2` (multi) | NEGATIVE - do not merge | [`e3a7e7-halo-opt-gate-2026-12-18`](../bench/results/e3a7e7-halo-opt-gate-2026-12-18.json) |

### 2.4 Infrastructure, Parity & Soak Receipts

| Release | Arm / Gate | Parity SHA | Summary | Receipt |
|---|---|---|---|---|
| `v0.4.7` | `v0.4.7` | `n/a` | buff/cache 15-16 GiB, 0 swap-out, 0 incremental major faults, 52/54 CPU ctest, 0 isa_gu... | [`v047-uma-hygiene`](../bench/results/v047-uma-hygiene.json) |
| `v0.4.8` | `STRATA_VERIFY_COHERENT=1` | `ef3b0e1c90fb` | 22/22 multi-context requests (4k..104k), 0 verify-window stalls; 0 new/grown spills. | [`v048-verify-coherent`](../bench/results/v048-verify-coherent.json) |
| `v0.5.0` | `rc-final-window` | `c859995538e2` | ISA guard PASS (8244 funcs), spill audit 0 new/0 grown, 0 soak engine restarts (2d); vm... | [`v050-final-window-summary`](../bench/results/v050-final-window-summary.json) |

## 3. Community & Competitor Reference Ledger (`bench/notebook/competitors.yaml`)

External and cross-engine Strix Halo (`gfx1151`) baselines kept **separate** from UnbiasedHalo's release ledger. Unverified citations (missing URL/receipt SHA, date, quant, ctx, flags, or comparability tag) fail validation.

| Engine (`Ver`) | Model (`Quant`) | Ctx / KV | `pp / tg` | Match | Source |
|---|---|---|---:|---|---|
| **PolyStrata** (`0.1.40 (docs/STRIX_HALO.md §6)`) | Qwen3.8-Flash-Next (`UD-IQ4_XS`) | `~8k` / `int8` | `1,293.0 / 53.8` | `directional` | [`STRIX_HALO`](../docs/STRIX_HALO.md) (2026-12-05) |
| **PolyStrata** (`0.1.40 (docs/STRIX_HALO.md §6)`) | Qwen3.8-Flash-Next (`UD-IQ4_XS`) | `~128k` / `int8` | `1,320.0 / 51.4` | `directional` | [`STRIX_HALO`](../docs/STRIX_HALO.md) (2026-12-05) |
| **gufo** (`5daf52f`) | Qwen3.8-Flash-Next (`UD-Q4_K_XL`) | `~3.2k` / `fp16` | `1,829.2 / 57.5` | `directional` | [`v042-strix-halo-shootout`](../bench/results/v042-strix-halo-shootout.json) (2026-12-06) |
| **strix-llama.cpp** (`1bbb0aa (Vulkan RADV)`) | Qwen3.8-Flash-Next (`UD-Q4_K_XL`) | `~3.2k` / `q8_0` | `815.6 / 45.5` | `directional` | [`v042-strix-halo-shootout`](../bench/results/v042-strix-halo-shootout.json) (2026-12-06) |
| **talus-public** (`v0.1.9 (e5edb0e)`) | Qwen3.8-Flash-Next (`UD-Q4_K_XL`) | `~3.2k` / `int8` | `622.2 / 47.7` | `apples_to_apples` | [`v042-strix-halo-shootout`](../bench/results/v042-strix-halo-shootout.json) (2026-12-06) |
| **PolyStrata** (`0.1.40 (docs/STRIX_HALO.md §6)`) | Qwen3.8-Flash-Next (`UD-Q4_K_XL`) | `~8k` / `int8` | `1,169.0 / 52.6` | `directional` | [`STRIX_HALO`](../docs/STRIX_HALO.md) (2026-12-05) |
| **gufo** (`5daf52f`) | Qwen3.8-Flash-Next (`UD-Q4_K_XL`) | `~8k` / `fp16` | `1,842.9 / 65.7` | `directional` | [`v042-strix-halo-shootout`](../bench/results/v042-strix-halo-shootout.json) (2026-12-06) |
| **strix-llama.cpp** (`1bbb0aa (Vulkan RADV)`) | Qwen3.8-Flash-Next (`UD-Q4_K_XL`) | `~8k` / `q8_0` | `829.9 / 43.6` | `directional` | [`v042-strix-halo-shootout`](../bench/results/v042-strix-halo-shootout.json) (2026-12-06) |
| **talus-public** (`v0.1.9 (e5edb0e)`) | Qwen3.8-Flash-Next (`UD-Q4_K_XL`) | `~8k` / `int8` | `1,001.2 / 52.0` | `apples_to_apples` | [`v042-strix-halo-shootout`](../bench/results/v042-strix-halo-shootout.json) (2026-12-06) |
| **gufo** (`5daf52f`) | Qwen3.8-Flash-Next (`UD-Q4_K_XL`) | `~64k (128k cap)` / `fp16` | `1,375.0 / 66.1` | `directional` | [`v042-strix-halo-shootout`](../bench/results/v042-strix-halo-shootout.json) (2026-12-06) |
| **gufo** (`5daf52f`) | Qwen3.8-Flash-Next (`UD-Q4_K_XL`) | `~64k (256k cap)` / `fp16` | OOM | `directional` | [`v042-strix-halo-shootout`](../bench/results/v042-strix-halo-shootout.json) (2026-12-06) |
| **strix-llama.cpp** (`1bbb0aa (Vulkan RADV)`) | Qwen3.8-Flash-Next (`UD-Q4_K_XL`) | `~64k` / `q8_0` | `794.6 / 37.5` | `directional` | [`v042-strix-halo-shootout`](../bench/results/v042-strix-halo-shootout.json) (2026-12-06) |
| **talus-public** (`v0.1.9 (e5edb0e)`) | Qwen3.8-Flash-Next (`UD-Q4_K_XL`) | `~64k` / `int8` | `1,247.3 / 44.4` | `apples_to_apples` | [`v042-strix-halo-shootout`](../bench/results/v042-strix-halo-shootout.json) (2026-12-06) |
| **PolyStrata** (`0.1.40 (docs/STRIX_HALO.md §6)`) | Qwen3.8-Flash-Next (`UD-Q4_K_XL`) | `~128k` / `int8` | `1,248.0 / 43.3` | `directional` | [`STRIX_HALO`](../docs/STRIX_HALO.md) (2026-12-05) |
| **strix-llama.cpp** (`HIP (v0.4.6 reference baseline)`) | Qwen4-35B-A3B (`UD-IQ3_XXS`) | `~3.2k` / `q8_0` | `1,184.8 / 48.2` | `directional` | [`v046-q4-mtp`](../bench/results/v046-q4-mtp.json) (2026-12-06) |
| **strix-llama.cpp** (`HIP (v0.4.6 reference baseline)`) | Qwen4-35B-A3B (`UD-IQ3_XXS`) | `~8k` / `q8_0` | `1,095.0 / 48.0` | `directional` | [`v046-q4-mtp`](../bench/results/v046-q4-mtp.json) (2026-12-06) |
| **strix-llama.cpp** (`HIP (v0.4.6 reference baseline)`) | Qwen4-35B-A3B (`UD-IQ3_XXS`) | `~64k` / `q8_0` | `1,034.3 / 45.8` | `directional` | [`v046-q4-mtp`](../bench/results/v046-q4-mtp.json) (2026-12-06) |

## 4. Logging New Runs & Running the Validator

```bash
# Re-ingest all committed bench/results/*.json artifacts
python3 tools/render_results_notebook.py --ingest-results

# Ingest a new ABBA bench receipt or live baseline soak rollup
python3 tools/render_results_notebook.py --ingest-abba bench/results/<receipt>.json --release-tag v0.6.0 --commit <sha>
python3 tools/render_results_notebook.py --ingest-baseline bench/results/<rollup>.jsonl

# Validate schema, receipt SHA-256s, competitor cites, and REPORTING_ETHIC sanitization
python3 tools/render_results_notebook.py --render
python3 tools/render_results_notebook.py --check

# Negative-control selftest (proves every validator check fails closed)
python3 -m unittest tools.test_results_notebook -v
```
