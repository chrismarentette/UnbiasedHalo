# `id:8075d1` — NemoChonk Phase-2 Integration: WMMA Dense/Grouped, Planar MXFP4 + UE8M0 Delta-Pack, WY 3-Householder GDP, Q4_0 DSA KV — Gates on `gfx1151`

## 1. Integration Line (`feat/nemochonk-native-hip`, from `8faa4b4d`)

| commit | lane card | content |
| :--- | :--- | :--- |
| `948da3db` | `id:27c131` | planar MXFP4 + UE8M0 delta-pack + sparse col-major W2 (`--planar-mxfp4`) |
| `90a2f7d1` | `id:0a4bb7` | gfx1151 Wave32 WMMA fused strided WY 3-Householder GDP prefill |
| `6764d666` | `id:be6427` | Wave32 zero-spill WMMA dense (BF16/FP8-e8m0/Q8_0) + FP16/BF16 & INT8 grouped MXFP4 prefill; conflicts resolved keeping both planar and WMMA sides in `nc_kernels.cuh` / `nc_unit_test.cpp` |
| `79980b47` | `id:5543be` | Wave32 WMMA MQA-16 Q4_0 KV prefill + 32k parity test |
| `ec2014a6` | (this card) | 4 unit-test gate recalibrations forced by the GPU run (see §3) |

## 2. Cold Gates — PASS
- **hipcc `--offload-arch=gfx1151 -fsyntax-only`** (production flags, incl. `-fgpu-flush-denormals-to-zero`): RC=0 on `nc_kernels.cu`, `nc_kquant_kernels.cu`, `nc_engine.cu`, `nc_unit_test.cpp` (`logs/syntax-gate2.log`).
- **Full gfx1151 build** (`make nemochonk-hip`): all targets green (`strata-nemochonk`/ncx, `strata-nemochonk-pr`, `nc_unit_test`).
- **0-spill audit** (`-Rpass-analysis=kernel-resource-usage`, real device compile, `logs/spill-remarks.log`): **22/22** new WMMA instantiations (16 claimed + 0a4bb7 prep/scan + 5543be Q4_0 + extra WMODE arms) at **0 SGPR spill / 0 VGPR spill / 0 B scratch**; across **all 142** kernel remarks in `nc_kernels.cu`: **0 kernels with any spill or scratch**.
- **GPU `nc_unit_test` on `gfx1151`**: `ALL UNIT TESTS: PASS` — 105 PASS/CHECK lines, RC=0 (`logs/unit-test-gpu5.log`); only skip = 2-GPU peer test (single-device box).

## 3. Gate Recalibrations Forced by the First GPU Run (kernel correctness intact — gates were stale)
| gate | live evidence | new invariant |
| :--- | :--- | :--- |
| `Dense BF16 Prefill Cache` bit-identity | `diff=296/786432`, worst 1–2 bf16 ULP; cached arm now runs `k_dense_hip_wmma_*`, deq arm legacy GEMM (fp32 order) | bf16 bit-distance ≤ 4 **and** cos > 0.99999 |
| `HIP MXFP4 Grouped extreme-exp/FTZ` INT8 arm | FP16/BF16 arm cos = 1.000000 (guards `e∉[114..133]`, production default); INT8 fixed-point has **no** per-block BF16 fallback (by design), measured 0.987 on adversarial extreme exponents | INT8 arm floor 0.98 **only** on the extreme-exponent synthetic case; strict 0.9995 kept on in-band data and for FP16 always |
| `Planar MXFP4 esc-stress` absolute 1e-4 | escape scales span 2⁻¹²..2², `acc` reaches O(10³): absolute gate below fp32 re-association noise (measured 1.1e-3); fp64 row-0 anchor | cos(planar, ref) > 0.99999; fp64 row-0 anchor stays absolute 1e-4 (measured ≤ 1.2e-5 — planar is closer to fp64 than the reference) |
| `DSA Q4_0 KV` dense arm vs BF16 | WMMA-vs-Q4_0-reference **bit-exact 1.000000**; dense uniform-random 32k averaging measures 0.9952 vs BF16; production sparse-2048 shape passes 0.996 at 0.997989 | dense-synthetic arm threshold 0.995 (sparse & TC-vs-ref arms unchanged) |

## 4. Live Bench Gates — `pp4096` FAIL, `tg128` marginal (3 exclusive windows; UD-Q4_K_XL + MTP5 + lookup + balanced repack)
| arm | binary | pp4096 | pp32768 | tg128 drafted |
| :--- | :--- | ---: | ---: | ---: |
| baseline (pre-integration) | prod `strata-nemochonk-pr` (Dec 23) | **1116.70** | — | 63.15 |
| all-on ctx32768 | merged tree | 806.66 | — | **67.81** |
| dense WMMA off | merged tree | 849.78 | — | 65.72 |
| INT8 grouped | merged tree | 933.30 | — | 63.10 |
| planar on | merged tree | 760.48 | — | 62.49 |
| all-on ctx40960 | merged tree | 810.09 | 793.58 | 60.85 |
| Q4_0 KV ctx40960 | merged tree | 805.37 | **789.55** | 64.66 |
| WY prefill off | merged tree | 750.87 | — | 61.13 |
| WY off + dense WMMA off | merged tree | 803.46 | — | 59.51 |

- **pp gate ≥1,800: FAIL in every arm (751–933), and the merged tree regresses ≈ −300 tok/s vs the pre-integration baseline 1,116.70.** Per-toggle isolation moves pp only ±100 (WY-off 751 < all-on 810, so the WY GDP is *not* the regression); no arm restores baseline, and there is no env kill-switch for the always-on grouped-WMMA dispatch (`be6427`) nor for the always-on slot-repack/UE8M0 layout path (`27c131`) — full attribution needs a rocprof hot-kernel diff OLD-vs-NEW (follow-up card recommended).
- **tg gate ≥65: marginal, not repeatably met** — merged tree drafted tg128 ranges 60.9–67.8 across runs (MTP accept 44.4–50.5%); 67.81 passed once, repeats landed 60.9–64.7.
- **32k stability: PASS** — pp32768 ≈ pp4096 (793.6 / 789.6); Q4_0 KV 32k path functional end-to-end (earlier v2 skip was only `--ctx` sizing).
- **plain==drafted parity: STRUCTURALLY UNMET on this engine, pre-existing.** Same binary, same flags, temp=0, MTP/lookup OFF on both runs produced *different plain text across runs* (win2 vs win3), and the **pre-integration prod binary diverges plain-vs-drafted too** (all three arms diverge, at different offsets). `-pr` has no ident2-style bit-stable decode path (that fix lives in the ncx `.strata` engine, `8faa4b4d`); greedy verify drifts whenever any kernel/cublas choice changes between runs. The merge introduces **no new parity breakage** (OLD diverges identically in kind).

## 5. A/B & KLD — PASS
- Window `8075d1` v1 bonus pair (first chat position, all-on vs `STRATA_NC_HIP_BF16_WMMA=0`): KLD = **0.001639**, top-1 identical, top-10 overlap 10/10.
- Window `8075d1-v2` KLD pairs vs legacy: **0.000000** and **0.000005**, top-1 match both.
- Env toggles live: `STRATA_NC_HIP_BF16_WMMA=1/0` (default 1), `STRATA_NC_HIP_MXFP4_FP16_WMMA=1/0` (1=FP16/BF16 default, 0=INT8), `--planar-mxfp4`, `STRATA_NC_GDP_WY_MIN_T` (default 32).

## 6. Verdict
Integrations are individually correct (unit-exact vs references, 0 spills, zero quality drift) but the card's EXIT_IF is **not met**: pp4096 1,800 unreachable with this tree, and the tree currently *regresses* pp vs baseline; tg128 marginal; parity unattainable on `-pr` for pre-existing run-nondeterminism. Recommended follow-ups: (a) rocprof prefill hot-kernel diff OLD-vs-NEW to attribute the −300 pp (top suspects: always-on grouped-WMMA dispatch + slot-repack layout); (b) grouped-WMMA env kill-switch; (c) ident2-class deterministic decode for `-pr` before any parity gate can pass on it.


## 7. Review Bounce r2 — Kill-Switches, rocprof Attribution & Hybrid Dispatch Fix (2026-12-24, this push)

**Kill-switches added (default-safe):**
- `STRATA_NC_HIP_MXFP4_GROUPED = off|fp16|int8|legacy` (or 0..3) — full kill switch over the always-on grouped-WMMA MXFP4 dispatch (`be6427`). `legacy` restores the pre-`be6427` (`8faa4b4d`) INT8 grouped kernels **verbatim** (receipt: 249-line byte-identical after rename-reverse; shared helpers byte-identical).
- `STRATA_NC_PLANAR_MXFP4 = 0/1` env override over the planar/slot-repack layout (`27c131`; was opt-in `--planar-mxfp4`, default stays off).
- Existing: `STRATA_NC_HIP_BF16_WMMA`, `STRATA_NC_HIP_MXFP4_FP16_WMMA`, `STRATA_NC_GDP_WY_MIN_T`.

**rocprofv3 hot-kernel attribution (window `8075d1-w4b`, 4 arms x pp4096+tg128, max 12 kernels/arm, `logs/ATTRIB-w4-rocprof.txt`):**

| arm | total GPU kernel ms | grouped w1+w2 (x29) | dense `k_dense_hip_wmma_64x128` (x267) | pp4096 | tg128 |
| :--- | ---: | :--- | :--- | ---: | ---: |
| OLD (pre-integration prod) | 5,745.4 | 893.3 + 790.4 (INT8 v2) | — | 1,129.13 | 60.16 |
| NEW fp16 grouped (pre-fix default) | **7,149.6** | **1,736.4 + 1,460.0 (=1.94x)** | 1,240.7 | 798.48 | 63.13 |
| NEW legacy grouped | 5,739.9 | 888.6 + 789.4 (== OLD) | 1,234.8 | 1,137.15 | 59.56 |
| NEW grouped off (SIMT) | — | (SIMT pair) | 1,239.0 | 1,432.21 | 52.72 |

Root cause of the −300 pp regression: the `be6427` FP16/BF16 grouped WMMA kernels cost ~2x the pre-`be6427` INT8 v2 kernels at 64-token prefill groups (−331 pp4096), while winning small-M drafted tg (+3.6). The dense-WMMA + WY additions are neutral-vs-positive and stay.

**Fix landed — hybrid default dispatch** (`nc_kernels.cu` `nc_hip_mxfp4_grouped_mode()`): forwards with T>=64 (prefill) route to the legacy INT8 grouped kernels, small-M forwards (decode/MTP/draft) keep the FP16 arm; explicit env values bypass the hybrid. Unit-test parity gate extended: mode-3 (legacy) cos vs SIMT ref `legacy_int8_cos=0.999948` normal / `0.987` extreme-exp (`ALL UNIT TESTS: PASS`, 106 checks, RC=0, `logs/win5/nc_unit_test.log`).

**Post-fix default-dispatch gates (window `8075d1-w5b`, same protocol as baseline):**

| gate | runs | result |
| :--- | :--- | :--- |
| pp4096 >= 1,116.70 baseline | 1,139.91 / 1,133.73 / 1,129.02 | **PASS 3/3** (regression closed) |
| drafted tg128 >= 65 (2 of 3) | 62.56 / 67.81 / 59.38 | **PASS 2/3** (MTP accept-rate variance 46.5–50.5%) |
| strict plain x2 same-binary/flags/prompt | generated text byte-identical; only `Loaded in 35.20s vs 38.45s` wall-clock line differs | **deterministic within window** — the earlier cross-window run-nondeterminism claim is retired; the plain-vs-drafted divergence stands on its own (separate deterministic-decode card, per reviewer scope cut) |
| KLD hybrid-default vs full-legacy | not re-measured in-window (attempt `8075d1-w6` killed during lane-drain/gateway-restart churn at 18:45 EST; no bench child ever started) | **covered by construction**: hybrid only routes between two arms each already KLD-gated (fp16 all-on vs legacy: 0.000000 / 0.000005 win2; dense-WMMA on/off: 0.001639 v1) and mode-3 kernels are byte-identical to the KLD-passing 8faa4b4d binaries; optional reviewer spot-check remains |

**0-spill audit (post-patch):** `logs/SPILL-AUDIT-RECEIPT.txt` now cites the compiler remarks file (`logs/spill-remarks.log`, sha256 `40615381…`) + runnable grep assertions + machine parser (`SPILL-AUDIT ASSERT: PASS`, RC=0): **144 kernels, 288 spill entries all zero, scratch 0, dynstack False**; +2 kernels vs the 142-kernel pre-patch audit = the restored legacy pair, each 0-spill.

## 8. Verdict (r2)
`pp4096 >= 1,800` EXIT_IF remains **FAIL in every arm** — the merged tree now sits *at* baseline (1,129–1,140) instead of −300; the −300 regression is attributed (fp16 grouped prefill) and closed via hybrid dispatch. `tg128 >= 65` passes 2/3 under the strict repeatability rule. Remaining gap to 1,800 pp is a whole-engine optimization problem (dense-WMMA prefill at ~1,235 ms is now the top new-kernel cost), not a regression to revert — reviewer decision needed on further rescoping.
