# `id:0e8738` — `ncx` HIP `ident2`/`spec2` Bit-Exact Fix, UE8M0 Scale Delta-Packing Audit and Architecture Decision

## 1. Root Cause and Fix: `ncx` `ident2`/`spec2` Verify Drift on `gfx1151`
- **Symptom:** `ncx ident2` on `Ultra.strata + DMTP5.strata` reported `26/26 rows differ (bit for bit)` starting at Window 0, Row 0 (before any rollback); `spec2` drifted on longer greedy trajectories (`prefix 11/128`).
- **Isolation (`ncx ident` with `gdp_in`/`gdp_onorm` taps):**
  - Layer 4 (`mixer=1, ffn=0`, pure GDP): `normed` = `0/6144` bytes differ, `gdp_in` = `0/37056` bytes differ, **`gdp_onorm` = `1/3072` byte differs** (Row 1); Layer 13 (`mixer=1, ffn=0`): **`gdp_onorm` = `1/3072` byte differs** (Row 0).
  - **Root cause:** On HIP, `T == 1` plain decode ran `hipq::k_hip_gdp_fused` (1 CTA/head, 8 rows/warp, 1 launch) while `T == 2..8` speculative verify (`rec_commit`) ran `gdppp::k_gdp_verify_ro` + `k_gdp_onorm_gated_strided_exact` (8 CTAs/head, 2 rows/warp, 2 launches) and commit ran `gdppp::k_gdp_commit`. Under `-freciprocal-math -ffp-contract=fast`, different kernel structure/FMA scheduling produced 1-ULP differences at BF16 rounding midpoints, amplified across 44 layers.
- **Fix (0 bytes spill across all 3 kernels):**
  - Templated `hipq::k_hip_gdp_fused<bool WRITE_STATE>` in `ncx_hip_trunk.cuh` and routed `launch_gdp_verify_ro` on HIP to `k_hip_gdp_fused<false>` (1 launch instead of 2, identical machine instructions to `T == 1`).
  - Added `hipq::k_hip_gdp_commit` in `ncx_hip_trunk.cuh` matching `k_hip_gdp_fused<true>` instruction-for-instruction, and routed `launch_gdp_commit` on HIP to it.
  - Enabled `k_hip_gdp_fused` during `sub_cb` (`ncx ident`) and clamped `cmd_ident` `--gen <= 7` (`d_logits` holds max 8 rows; fixes GPU memory fault when `--gen >= 8`).
- **Measured Verification on `node2` (`AMD Radeon 8060S`, `gfx1151`):**
  - `strata-nemochonk` fatbin: `k_hip_gdp_fused<true>` **0 B spill**, `k_hip_gdp_fused<false>` **0 B spill**, `k_hip_gdp_commit` **0 B spill**.
  - `ncx ident --gen 7` (`Ultra.strata`): `first layer that differs: -1; final-hidden words 0/24576; logits 0/2,097,152`.
  - `ncx ident2 --gen 64`: **`15 windows, 59 rows checked, 0 rows differ (bit for bit)`** on both `Ultra.strata` and `Compact.strata`.
  - `ncx spec2` (128 tok): **`3/3 identical YES (128/128)`** on `Ultra.strata` (plain `31.5`, pure DMTP-5 `--no-look` `64.0`, DMTP-5+Lookup `57.8–86.4 tok/s`) and **`2/2 identical YES (128/128)`** on `Compact.strata` (plain `34.4`, DMTP-5+Lookup `114.2 tok/s`).

## 2. Empirical UE8M0 Scale Delta-Packing Audit (`UD-Q4_K_XL` GGUF)
Sampled 32 routed experts (`3,145,728` UE8M0 scales each) directly from `NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL` on `node2` using Apache-2.0 Crucible `expert_scales.h` encoding (W1: 12×2-bit deltas + 8-bit base per `uint32_t`; W2: 16×2-bit fixed palette `[119..122]` per `uint32_t`; lossless escape `0xffff0000u`):

| Tensor | Scales in `[119..122]` | Crucible W1 (12×2b + base) | Crucible W2 (16×2b `[119..122]`) |
| :--- | ---: | ---: | ---: |
| `blk.19.ffn_up_exps` (W1 `[768, 4096, 512]`) | 99.86% | **100.00% hit** (`0.333 B/scale`, **3.00×**) | 99.80% hit (`0.252 B/scale`, 3.97×) |
| `blk.19.ffn_down_exps` (W2 `[4096, 768, 512]`) | **100.00%** | **100.00% hit** (`0.333 B/scale`, 3.00×) | **100.00% hit** (`0.250 B/scale`, **4.00×**) |

- **Projected Phase-2 (`id:8075d1`) impact in `strata-nemochonk-pr`:** Separating GGUF's unaligned 17-byte interleaved `block_mxfp4` into planar 16-byte-aligned E2M1 nibbles + delta-packed UE8M0 scales saves **~1.88 GiB VRAM** (`2.625 → ~0.74 GiB` scales, 100% lossless), cuts routed-expert decode DRAM traffic by **~4.2%**, enables native 128-bit planar `raw_buffer_load_b128` nibble loads, and unlocks Crucible's column-major **sparse W2 zero-skipping** on clamped ReLU² activations (skipping ~70–85% of zero W2 columns).

## 3. Architecture Decision: `nc_http_server.hpp` onto `ncx` vs `strata-nemochonk-pr`
| Metric (`node2` `gfx1151`) | `strata-nemochonk` (`ncx`, `Ultra.strata`) | `strata-nemochonk` (`ncx`, `Compact.strata`) | `strata-nemochonk-pr` (`UD-Q4_K_XL` + `--dense-repack balanced`) |
| :--- | ---: | ---: | ---: |
| Trunk VRAM | 4.33 GiB (S8/S4) | 4.33 GiB (S8/S4) | **2.62 GiB** (repacked Q4/Q5/Q6 + 2-tier head) |
| Plain `T=1` decode | 31.5–31.6 tok/s | 34.4 tok/s | **45.35 tok/s** (**+43.5%** vs `Ultra`) |
| Drafted `tg128` | 57.8–86.4 tok/s | 98.2–136.5 tok/s | 59.1–71.4 tok/s (MTP-5 + Lookup) |
| Long-ctx prefill | ~889–1,079 (`pp4096`) | ~917 (`pp4096`) | **1,145.7 (`pp4096`) / 1,111.3 (`pp32768`)** |
| OpenAI HTTP+SSE / Tekken v15 / `lsmtop` / `mmproj` | stdin/stdout `--serve` only | stdin/stdout `--serve` only | **All native and live on `:8086`** |

- **Decision:** Keep `strata-nemochonk` (`ncx`) bit-exact and staged as the `.strata` native CLI engine, and **do NOT** build a separate HTTP bridge onto `ncx`. Concentrate `id:8075d1` Phase-2 work on **`strata-nemochonk-pr`**, which already leads plain decode by **+43.5%** and long-context prefill while owning the full OpenAI HTTP+SSE + Tekken v15 + `lsmtop` + `mmproj` stack. Next Phase-2 targets for `id:8075d1`: (1) planar MXFP4 + UE8M0 delta-packing + column-major sparse W2 zero-skipping decode (`65–85+ tok/s`), (2) 64-tok WY chunked GDP prefill + WMMA dense/expert prefill (`>= 1,800 tok/s pp4096`).
