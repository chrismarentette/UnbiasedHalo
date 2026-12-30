# Changelog

Notable changes to this project. The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed
- **Exact `moe_combine` + `gr_write_norm_rs` fusion prep (`id:754b96`, compile-time opt-in, NOT promoted):** added `moe_combine_norm_rs` (`src/prefill/kernels.cu`, guarded by `STRATA_COMBINE_NORM_FUSE=1`) that computes the MoE `bo` row once per token and reuses it across all `HC` streams while keeping the exact expert-sum `k` order, per-stream `fmaf`/`block_sum`/norm arithmetic and activation images of the two-kernel path. `prefill.cpp` only takes it where the existing write path would call `gr_write_norm_rs` on the same `bo` (guards in `include/strata/prefill/combine_norm_fuse.hpp`; peer/cvec/loop/steer/PLE/debug/unfused paths fall back). Host `combine_norm_fuse_test` (53 checks, 3 negctls) verifies the eligibility truth table, bitwise host model for q4_lite/flash_next shapes, and source wiring. Default build unchanged; no new runtime env switch (switches ceiling ratchet). Node2 build/spill/bitwise-parity/ABBA PREREG in `docs/COMBINE_NORM_FUSE_PREREG.md`; no node2 GPU work run.
- **Exact gfx11 hyper-connection up-mix order (`id:81f05f`):** `STRATA_HC_UPMIX`'s fused `gr_upmix` kernel now accumulates K in hipBLASLt solution 1177's staggered 96-row token-tile order (`include/strata/prefill/hc_upmix_order.hpp`; `src/prefill/kernels.cu` stages 96 rows/block) and `prefill.cpp` only takes the fused path when the loaded tuning table makes the default bf16 projection pick solution 1177 (`Gemm::bf16_upmix_exact` in `src/prefill/gemm.cu`) and the activation image is not FP16 (`!m.f16_io`; `STRATA_HIP_PROMPT_F16=1` falls back), otherwise it falls back to the default pair. `bf16_upmix_exact` fails closed on HIP builds compiled without hipBLASLt (false) and preserves the CUDA true contract. New host `hc_upmix_order_test` (negctl `STRATA_NEGCTL_HC_UPMIX_LINEAR_ORDER`) checks the stagger, exact-once K coverage, slab-formula equivalence and source wiring (including both fail-closed guards). Opt-in switch remains default-off; node2 parity/A-B gate is still required before any promotion.
- **Anti-sprawl foundation (`id:beab89`):** (1) closed-world env-switch registry `include/strata/core/switches.h` (846 literal env reads in `include/`, `src/`, `frontend/` at adoption) with `tools/check_switches.py` (ctest `switches_registry`): an unregistered `getenv`/`env_*("X")` read fails, a dead row fails, and `tools/switches_ceiling.txt` is a ceiling that may only go down (checked against the base git ref; long-term target <= 120; `switches_registry_negctl` plants each defect). The ceiling starts at the live count: no knob was pruned in this change, and the header is not included by any engine TU, so binaries are unchanged. (2) `tools/check_doc_citations.py` now takes symbol anchors (`path@anchor`, a regex+occurrence row per symbol) and refuses pinned `path:NNN` lines, so code moving inside a file no longer breaks the docs. (3) `docs/AMD_HIP.md` states the `build_windows.bat` ROCm 10.2.0a vs Linux 7.14.x drift; Linux defaults untouched.
- **`gfx1151`-only default build/docs sweep (`id:493b26`):** `-DAMDGPU_TARGETS` is now also accepted by `cmake/hip_backend.cmake` as a best-effort alias for `-DCMAKE_HIP_ARCHITECTURES` (default stays `gfx1151`, Strix Halo); the unsupported-arch error, the `STRATA_ENABLE_HIP` help text, `tools/hip/build_windows.bat` (packages a `gfx1151` zip unless `STRATA_HIP_ARCHS` names others) and the README/AMD_HIP/STRIX_HALO support claims lead with `gfx1151` and state honestly that `gfx1100` / `gfx1201` are upstream-validated, best-effort overrides this fork has no hardware to re-check. No engine code changed: the `__gfx12*` device guards stay behind the overrides (they already compile to 0 bytes on `gfx1151`).
- **gfx1151 spill-bound kernel pass (`id:654ec7`, Pillar 3):** the shipped `strata`
  fatbin carried three strata-owned spill kernels — the QSA decode top-k
  `block_topk_reg_kernel<66>` (192 VGPRs + 182 VGPR/194 SGPR spill slots per lane on the
  deep 135K..270K-cell band), `<33>` (158 VGPRs + 35 SGPR spill), and the short-step
  `native_flash_attn` `attend` (256 VGPRs + 164 spill). Top-k keys are now recomputed per
  use instead of living across the radix passes, and the attend dot/V loops are
  `unroll 2`: all three now compile to **0 spill slots** (35/35/138 VGPRs), removing
  ~1.5 MB of LPDDR5X scratch traffic per deep-band top-k dispatch. Bit-exactness proven
  by `qsa_topk_parity` (both dispatch variants, incl. `STRATA_TOPK_REG_MIN_BLOCKS=0`) and
  a new byte-exact `native_flash_attn_fingerprint` sweep (TOTAL fnv unchanged across the
  edit, deterministic, mutation-detected negative controls). New
  `tools/amd_audit/fatbin_triage.py` audits any container's `.hip_fatbin` for spills /
  Wave32 occupancy cliffs and ships a `--require-clean REGEX` release gate (negative
  control: it fails the shipped pre-edit engine by name). Full triage in
  `docs/AMDGCN-TRIAGE-2026-12-26.md`; machine-readable receipts in
  `bench/results/p3-amdgcn-spill-pass-2026-12-26.json`. End-to-end ABBA is deferred to
  the Phase D exclusive-window stack re-measurement (needs >= 2 cold 256k-model loads).

## v0.5.1 — 2026-12-26

Promoted from `v0.5.1-rc.1` (`ab7f8c51`) with identical code and zero changes after a day of clean production soak (`v0.5.1-rc.1` remains tagged as a pre-release pointing to the same commit for provenance). `STRATA_VERSION` (`project(strata VERSION 0.1.45)`) is intentionally unchanged to preserve persisted `STRSESS\x01` spill fingerprints across upgrades from `v0.5.1-rc.1`. See the `v0.5.1-rc.1` section below for the full release contents.

## v0.5.1-rc.1 — 2026-12-25

`gfx1151` (Strix Halo 128 GB UMA) release candidate on the reconciled `rc-v051-final` tree (`main` @ `43ee5ada` + the 16-commit `rc-v051` staging branch + the NemoChonk native-HIP lane). Adds persistent conversation KV spill, the expert-cache residency floor, the `strata-dsv41` Wave32 indexer / prefill skip-streamer, and the `halo-opt-6a` fast-prefill path; fixes the `v0.5.0` stream-close defect.

### Added
- **Persistent conversation KV spill (`--conversation-spill-persist`, `strata` only):** persisted `STRSESS\x01` session files under a per-model `fp-<16 hex>` subdirectory of `--conversation-spill-dir`, a metadata-only startup re-index, and async-signal-safe `SIGTERM`/`SIGINT` flush so parked conversations survive an engine restart or model swap. Silently disabled (with a stderr warning) when `--conversation-spill-dir` is unset, the spill budget or slot count is `0`, `--layer-split` / `--peer-device` / `--batch` is active, `--prompt-cache 0`, or session identity cannot be derived. NemoChonk keeps the same spill contract **spec-only** ([`docs/kv-spill-persist-nemochonk-port.md`](docs/kv-spill-persist-nemochonk-port.md)).
- **Expert-cache residency floor (`unbiased-strata`):** `--fail-on-degraded-cache`, `--min-expert-slots N`, `--cache-floor-cooldown-s N` (`60`, `0..3600`). A floor miss exits `75` (`EX_TEMPFAIL`) after the cooldown and fails open when the engine omits the fields; `/props` now reports typed `expert_slots`, `expert_slots_requested`, `cache_degraded`. Deploy the new front end **before** enabling the flags — older `unbiased-strata` exits on unknown flags.
- **`strata-dsv41` head-vocab lane:** `--head-vocab FILE` + `--head-vocab-fallback`, per-request `head_vocab=auto|subset|full` on the `GEN` line, and `INFO head_vocab_full_head_requests=` telemetry. `--head-vocab-fallback` keeps both the compact and full output heads resident (documented memory increase). `--mtp-draft-vocab` is **not** accepted here (DSpark uses its own Markov shortlist).
- **`strata-dsv41` Wave32 indexer + prefill skip-streamer (behavior flips, both default ON):** `DS4_INDEX_TC` int8 Wave32 WMMA indexer defaults ON on `gfx11` (`DS4_INDEX_TC=0` to disable; `MAYA_DS4_INDEX_TC_MIN_N` / `DS4_INDEX_TC_MIN_N` set the minimum `N`, `MAYA_*` wins; `gfx12` opt-in via `DS4_INDEX_TC_GFX12=1`) and `DS4_SKIP_UNPICKED` defaults ON whenever `file_experts` is active (`0` off, `1` on, `alt` alternate path, threshold via `DS4_SKIP_UNPICKED_ROWS`). Opt-in, still default-OFF: `DS4_ATTN_WMMA_DEC` (`1|2`, FP4 KV decode WMMA) and `DS4_READAHEAD_PICKED` (`1`). `DS4_ATTN_WMMA` (ON on `gfx11`/`gfx12`) and `DS4_ATTN_SHARE` (`0|1|4`) control WMMA availability and shared-memory tiling.
- **Native NemoChonk backend on AMD HIP (`strata-nemochonk` / `strata-nemochonk-pr`):** GGUF + HTTP server engine for Mistral-5-Nano with the QFN conversation-cache port (RAM cache slots, NVMe spill-on-eviction, message-boundary checkpoints, parked-conversation rewind guards) and optional head/draft vocab shortlists. Grouped-MXFP4 dispatch runs behind `STRATA_NC_HIP_MXFP4_GROUPED` (`off|fp16|int8|legacy`) with `STRATA_NC_PLANAR_MXFP4` as the planar override; hybrid routing selects the legacy INT8 grouped pair for `T>=64` prefill and the fp16 path for small `M`.
- **`halo-opt-6a` fast prefill (`strata`):** split `STRATA_PF_GEMM_MIN_T` (default `64`) out of `STRATA_PF_SWITCH_MIN_T` (`4096`) with an inline Q8_0 WMMA GEMM for dense projections in the `T = 64..4095` band, bounded by `STRATA_PF_Q8_INLINE_MAX_T` (default `4096`).

### Fixed
- **Stream close contract:** a torn-down stream now always emits a `finish_reason` or an explicit error event instead of a silent clean EOF, which previously killed serving seats.
- **`--kv-grow` accounting:** restored the KV-off banner, prefer fresh VRAM before evicting, and track zeroed chunks.

### Caveats for the candidate
- `vmm_test` remains a known flake (pre-existing `ROCm 7.14.1` async VMM handle-teardown race; see the `v0.5.0` caveats — no engine delta).
- `PROJECT_VERSION` is intentionally **not** bumped at rc: bumping it invalidates persisted `STRSESS\x01` spill fingerprints (a safe, fail-closed cold sweep on the next start). The bump and its one-time cold-cache effect land with the final `v0.5.1`.
- `--kv-grow` stays default-off / experimental.

## v0.5.0 — 2026-12-22

Consolidated `gfx1151` (Strix Halo 128 GB UMA) release cut in one exclusive benchmark window (`rc-v050-final` == `main` @ `0f40a2a`): relaxed speculative drafting, dual-CCD / coherent-UMA host tuning, Wave32 register-DPP kernel reductions, `O_DIRECT` expert loading, and elastic HIP-VMM VRAM control.

### Added
- **Opt-in `--relaxed-drafting` alpha + gfx11/12 Wave32 `hc_fused` barrier (`halo-opt-2`, `7d3f5a8`):** relaxed speculative-acceptance knob with a Wave32 fused-HC barrier; ABBA-approved against the release baseline (`+4.34%` `medium_16k` decode at the `id:e3a7e7` gate).
- **Strix dual-CCD affinity & coherent-UMA host paths (`halo-opt-6`, `d1368de`):** CCD-aware `--aux-cpus auto` placement, zero-copy coherent `ple_emb`, `128 B` doorbell granules, and UMA PCIe-probe skip.
- **Fused planar-`Q4_0` `dhq4_gemv_topk_nc` (`halo-radar-2a`, `65ee8b3`):** fused `T=1` MTP draft-head updates on the `--mtp-q4` head.
- **Wave32 register-DPP butterflies (`halo-radar-3a` `00e02e3`, `halo-opt-6c` `886925f`):** `xor32` register butterflies in `attn_flash_rdna_kernel` softmax (bitwise-exact) plus DPP reductions in QSA decode attention, `fused_gr`, native MMVQ and prefill — all GPU-verified bitwise.
- **Linux `O_DIRECT` arena expert loader (`halo-opt-6c`, `886925f`; kill switch `STRATA_UNBUFFERED_LOAD`):** cold GGUF/expert loads no longer push model pages through the Linux page cache on UMA hosts.
- **Elastic VRAM control (`halo-opt-5b`, `88a1d2c`):** `--vram-elastic` segment shrink/regrow and runtime GTT/VRAM sizing via `POST /v1/vram` in the C++ front end, on top of the HIP virtual-memory port (`halo-opt-5a`, `07c2b19`, with load-independent give-back unit test `b236cfc`). `--kv-grow` elastic K/V rides the same port but stays default-off / experimental (runtime-continuity follow-ups deferred post-`v0.5.0` per operator decision).
- **Serve-side UMA hygiene (`4b5db1e`, `5a37090`):** pre-evict RAM admission guard, NVMe spill-on-eviction for parked conversations, and slot/budget cache evictions routed through `spill_evicted`.

### Fixed
- **`upload_mrope` diagnostics & bounds (`1ffb98f`):** CUDA/HIP errors are named, the position table is bounded, and zero-image generations end cleanly instead of generating.
- **`loop_adapter` input hardening (`e3473b2`):** tightened `safetensors` and sidecar JSON parsing (P2).

### Verified (`gfx1151`, 128 GB UMA, ROCm `7.14.1`, `PORTABLE=1`, `--kv int8`, exclusive window `halo-rc-79896f-final` 2026-12-21; stage-by-stage summary in [`v050-final-window-summary.json`](bench/results/v050-final-window-summary.json))
- **Final 4-round ABBA (`0f40a2a` vs `main` + `halo-opt-2` baseline, `QFN` `UD-Q4_K_XL`, greedy, `T=1` loop passes):** strict bit-exact output SHA on all three workloads across all rounds ([`v050-final-abba-u4-rounds4.json`](bench/results/v050-final-abba-u4-rounds4.json)); engine-median deltas inside noise — `short` pp `969.5 -> 971.2`, `16k` pp `1345.5 -> 1345.9`, `62k` tg `47.20 -> 47.71`; peak GTT `91.7 GiB` stable.
- **RC-stage ABBA receipts (sanitized, first tagged at `v0.5.0-rc.1`):** `ABBA #a`–`#c` plus the 4-round `confirm_q8_inline_cap` confirmation — `+4.01%` `short` pp with the bounded inline-Q8 guard, `16k` / `62k` bit-exact, all stage gates PASS ([`abba_a_u4_rounds4.json`](bench/results/abba_a_u4_rounds4.json) … [`confirm_q8_inline_cap_u4_rounds4.json`](bench/results/confirm_q8_inline_cap_u4_rounds4.json)).
- **`O_DIRECT` page-cache jig:** PASS — cold-load page cache flat, negative buffered control refused.
- **`/v1/vram` elastic parity jig:** PASS — shrink `3920 -> 3430` expert slots (`11.42 -> 10.00 GiB`) in `2 ms`, full regrowth `3430 -> 3920` in `247 ms`, `3x` `T=0` output parity; negative control refused.
- **`64k` salted NIAH retention:** `4/4` PASS, `0` infra errors (rc.1 confirmation window, same candidate lineage).
- **Static gates:** ISA guard PASS (`8244` functions, `0` disallowed wide-ISA), `.hip_fatbin` spill audit `0` new / `0` grown (`2541` kernels, `35` nonzero), doc-citation / win-shim / row-33-basis / Wave32-tripwire / NUL-byte gates rc=`0`.
- **Production soak since cutover (2 days):** `0` engine restarts.

### Known caveats
- **Stream-close defect (fix lands `v0.5.1`):** long sessions may hit the pre-RC Clean-EOF-without-`finish_reason` class on stream close, which kills the serving seat (`38` events since 2026-12-14 — `2` during `v0.5.0` soak; the class pre-dates this release candidate and is not an `v0.5.0` regression). Tracked as `id:9d391f`.
- **`vmm_test` unit-test flake:** the elastic-VMM give-back unit test can fail in post-drain GTT-reclaim states — a `ROCm 7.14.1` asynchronous VMM handle-teardown race (a previously approved binary fails identically at identical conditions; zero engine delta). The elastic paths themselves are validated by the parity jigs above and by soak.
- **`--kv-grow` experimental:** present but default-off; deep-context runtime continuity was deferred post-`v0.5.0` by operator decision (2026-12-20: drop `opt1`/`opt6a` rather than relax the `T=0` parity gate; negative ledger in [`docs/ENGINEERING_NOTES.md`](docs/ENGINEERING_NOTES.md)).

**Retag rationale:** the original annotated `v0.5.0` tag (`0f40a2a`, 2026-12-21) predated the `RELEASE_SOP.md` step-2 CHANGELOG/README sync and step-1 artifact archive; the repo was local-only at cut time and nothing had been published from it, so the tag was re-created on this docs-complete commit carrying the SOP step 1–3 receipts (never force-moved after publication). `v0.5.0-rc.1` is untouched.

## v0.4.10 — 2026-12-13

`gfx1151` (Strix Halo 128 GB UMA) correctness hardening (`Wave 1`), `2.0–2.4×` tiled QSA indexer (`PR 1`), 4-wave D-split Q8_0 WMMA decode attention (`PR 2`), and deferred verify commit graph chaining (`PR 3a`).

### Highlights
- **Wave 1 Correctness & Hygiene (`874068b`):**
  - Fixed `strata-poly` `16 B` expert-slot alignment and VMM `copy_rows_2d`, added `hipStreamQuery` fence in `GraphRegistry` teardown, fixed GGUF endianness and `IQ1_M` (ggml type `29`) metadata handling, added `POSIX_FADV_DONTNEED` madvise hygiene for `PLE` mmap, and auto-selected `--mtp-hnorm pooled` from `tokenizer.ggml.pre == "qwen4"` (`stream` for `QFN`).
- **PR 1 — Bitwise-Exact 32×64 LDS Tiled QSA Indexer (`20b9449`, `STRATA_QSA_TILED=1`):**
  - Ported `PolyStrata #563` (`0e9f8b60`) tiled scorer for `gfx1151`, cutting `qsa_select_bench` latency **`1.99×`** at `32k` (`2.910 -> 1.461 ms`) and **`2.42×`** at `131k` (`11.609 -> 4.802 ms`) with **`512/512` identical selections (`KL = 0.0`)**.
- **PR 2 — 4-Wave D-Split Q8_0 WMMA QSA Decode Attention (`2e883b0`, `STRATA_QSA_DECODE_D4=1`):**
  - Ported `libosmos` `562a0b3` `attn_chunk_wmma_d4` (`STRATA_QSA_DECODE_D4=0` opt-out preserved), cutting `hip_qsa_decode_wmma_parity` (`cap=2051`) latency by **`-21%` to `-42%`** across `flash_next` (`G=12`: `26.65 -> 20.03 µs` @ `n_q=1`, `107.29 -> 68.83 µs` @ `n_q=16`) and `q4_lite` (`G=8`: `25.85 -> 18.60 µs` @ `n_q=1`, `95.59 -> 55.75 µs` @ `n_q=16`), and `-33.9%/row` at `131k` in `qsa_rows_bench`.
- **PR 3a — Deferred Async Verify Commit (`62a1d7d`, `STRATA_DEFER_COMMIT=1`):**
  - Chained async verify `commit()` into the next window launch (`STRATA_DEFER_COMMIT=0` opt-out), trimming GTT footprint by `-6.1` to `-8.5 MiB` and improving `Qwen4` `58.3k` decode (`+0.73%`) and `QFN` `3.2k` latency variance.

### Verified (`gfx1151`, 128 GB UMA, ROCm `7.14.1`, `PORTABLE=1`, `--kv int8`, exclusive GPU window, [`v0410-wave1-wave2-abba.json`](bench/results/v0410-wave1-wave2-abba.json))
- **Parity & Microbenchmarks:**
  - `ctest -j1` (`build-hip-tests`): `135/136` runnable pass (`6` expected skips; `#11 ab_run_test` fails only while `:8086` service is stopped).
  - `QFN` `3.2k` full-vocab logits vs `FP32` oracle (`STRATA_QSA_DECODE_WMMA=0`): `D4=1` **`KL = 4.28e-05`** (closer than `D4=0` `7.75e-05`, `Top-1 = True`); `TILED=1` vs `0`: **`KL = 0.0`**, `max_abs = 0.0`.
  - `--mtp-hnorm` auto-select on `Qwen4-35B-A3B`: `sha16` (`490c0ee1c5d854db`) and MTP acceptance (`88/112` = `78.6%`) match explicit `--mtp-hnorm pooled`.
- **1-Knob Palindromic ABBA (`QFN` + `Qwen4-35B-A3B`, `3.2k` & `58.3k`):**
  - `Wave 1`: bit-identical `sha16` (`8/8`) vs `v0.4.8`; `QFN 3.2k` **`+11.4% pp` (`974.6 -> 1085.7 tok/s`) / `+3.18% tg` (`38.70 -> 39.94 tok/s`)**.
  - `+PR 1`: bit-identical `sha16` (`8/8`), neutral end-to-end `pp`/`tg`.
  - `+PR 2`: `QFN 58.3k` **`+2.66% tg` (`40.67 -> 41.75 tok/s`)**; `Qwen4 3.2k` shifted a `0.032`-logit tie (`66.2% -> 55.9%` draft acc).
  - `+PR 3a`: bit-identical `sha16` (`8/8`) vs `+PR 2`, `-6.1` to `-8.5 MiB` GTT, `Qwen4 58.3k` `+0.73% tg` (`64.97 -> 65.44 tok/s`, `1,811.3 pp`).
- **Rejected Experiment Recorded as Negative Result (`docs/ENGINEERING_NOTES.md`):**
  - `MtpCostDepth` (`PR 3b`) raised acceptance (`+0.2` to `+6.9 pp`) by shrinking draft depth, but increased verify passes (`86 -> 119` on `Qwen4 58.3k`) under bandwidth-bound `gfx1151` verification and regressed decode on all workloads (up to **`-5.27%`**). Dropped prior to merge.

## v0.4.9 — 2026-12-12

`gfx1151` (Strix Halo 128 GB UMA) `strata-poly` MMQ tile-bounds hardening and `strata-q4` `--mtp-hnorm` CLI parity/throughput fix.

### Highlights
- **`strata-poly` `iota_` Tile-Read Padding (`src/poly/engine.cpp`, `8f8c8a2`):**
  - Padded the shared `iota_` index vector by `32` elements (`std::max<size_t>(..., 32)`) so widest MMQ tile loads never overrun tail bounds on narrow projections.
- **`strata-q4` Explicit `--mtp-hnorm pooled|stream` Support (`src/program/generate.cpp`, `a95856f`):**
  - Honored explicit `--mtp-hnorm pooled|stream` on `q4_lite` (`strata-q4`) rather than unconditionally overriding to `stream`, while keeping `stream` as the default when unspecified.
- **Documentation Citation Hygiene (`4494418`):**
  - Refreshed `STRATA_SUFFIX_HYST` source line citations in `README.md`, `docs/ENGINEERING_NOTES.md`, and `tools/check_doc_citations.py`.

### Verified (`gfx1151`, 128 GB UMA, ROCm `7.14.1`, exclusive GPU window)
- **`ctest -j1` (`build-hip-tests`):** `100%` passed (`135/135` run, `0` failed out of `139`; 4 expected hardware/env skips).
- **Static & Spill Gates:** `check_doc_citations.py`, `check_win_shim_guard.py`, `check_row33_basis.py`, `check_wave32_tripwire.py`, `test_source_nul_bytes.py`, and `.hip_fatbin` spill audit (`0` new/grown spills across `strata`, `strata-q4`, and `strata-poly`).
- **`QFN` (`Qwen3.8-Flash-Next-256k`, `T=1`) Parity:** `3/3` bit-exact SHA-256 parity vs `v0.4.8`.
- **`strata-q4` (`Qwen4-35B-A3B` `UD-IQ3_XXS`, `--spec 4`, `--kv int8`) `--mtp-hnorm` ABBA (`stream` vs `pooled`):**
  - Greedy parity: `bit_exact=True` (`stream == pooled`).
  - Warm ABBA legs: `pooled` **`76.03 tok/s`** (`70.06%` MTP accept; code prompt `78.93 tok/s` / `75.00%`) vs `stream` `74.68 tok/s` (`67.10%` MTP accept; code prompt `76.46 tok/s` / `69.71%`) — **`+1.8%` mean warm decode (`+3.2%` code, `+2.96 pp` accept)**.
- **`strata-q4` `64k C -> W` Retention Probe (`bench/retention_64k_probe.py`, `65536` ctx, `--mtp-hnorm pooled`):** `4/4 PASS` (`sys_json_injection_25pct`, `sys_multi_constraint_50pct_contradiction`, `sys_tool_output_injection_75pct`, `sys_boundary_sink_end_pressure`).

## v0.4.8 — 2026-12-06

`gfx1151` (Strix Halo 128 GB UMA) `gr_down_v3` `0`-spill cleanup, sanitized benchmark archive, and documentation/citation freshness gate release.

### Highlights
- **`gr_down_v3_kernel` `0`-Spill Cleanup (`src/kernels/cuda/fused_gr.cu:682`):**
  - Changed `#pragma unroll` to `#pragma unroll 1` on the `q`-dot loop in `gr_down_v3_kernel<S, MAX_T, EXACT_T>`, eliminating all three `78` / `163` / `238` VGPR spills on `<1,{4,5,6},true>` and cutting total `.hip_fatbin` nonzero-spill kernels from **`38` to `35`** across both `strata` and `strata-q4` (`0` `gr_down_v3` spills).
- **Documentation, Sanitized Benchmark Archive, and Freshness Gates (`4dc3374`):**
  - Archived sanitized gate JSONs in `bench/results/` (`v0.4.2`, `v0.4.6`, `v0.4.7`, `v0.4.8`).
  - Enhanced `README.md` with hardware-stamped Measured Benchmarks, 6 Engineering Highlights, Honest Trade-Offs, and explicit ecosystem attributions.
  - Added `docs/ENGINEERING_NOTES.md` (6 core techniques, CI tripwires, and 5 empirical negative results on `gfx1151`) and `docs/RELEASE_SOP.md`, and extended `tools/check_doc_citations.py` to verify `README.md` / `docs/ENGINEERING_NOTES.md` citations and documented `STRATA_*` / `IK2_*` env vars.

### Verified (`gfx1151`, 128 GB UMA, ROCm `7.14.1`, `PORTABLE=1`, `256k` ctx, `--kv int8`, `128`-row `hipBLASLt`)
- **`QFN` (`Qwen3.8-Flash-Next-256k`, `ABCCBA` gate, `bench/results/v048-qfn-abba.json`):**
  - `short_mixed` (`~3.2k`): `T=1` `805.3 pp` / **`54.36 tg`** (`75.8%` MTP, `2/2` bit-exact SHA); `T=2` `695.1 pp` / `31.42 tg` (`72.2%` MTP).
  - `deep_context` (`~64k`): `T=1` `1,380.3 pp` / **`55.97 tg`** (`75.6%` MTP, `2/2` bit-exact SHA); `T=2` `877.0 pp` / `40.75 tg` (`76.8%` MTP, `2/2` bit-exact SHA).
  - Peak GTT: `97,614.1 MiB`; `check_isa_guard.py`: `0 not allowed` on both `strata` (`8131` funcs) and `strata-q4` (`8124` funcs).
- **HIP Verify/MTP Coherent Handshake & System-Scope Spin-Wait Fix (`fix/hip-verify-coherent`, `bench/results/v048-verify-coherent.json`):**
  - Defaulted `STRATA_VERIFY_COHERENT` ON for HIP builds in `src/core/verify.cpp` and `src/core/mtp.cpp` (`hipHostMallocMapped | hipHostMallocCoherent`; `STRATA_VERIFY_COHERENT=0` opts out), added `std::atomic_thread_fence(seq_cst)` + `_mm_sfence()` before raising `*h_flag_ = 1` on non-PLE / pipelined `ar_on()` paths, and added `__atomic_store_n(..., __ATOMIC_RELEASE)` in `release_gpu_waits()`.
  - Added `strata_load_acquire_sys()` (`__hip_atomic_load(..., __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM)`, emitting `global_load_b32 glc + buffer_gl1_inv + buffer_gl0_inv`) across all GPU spin-waits in `src/kernels/cuda/verify_kernels.cu` and `src/kernels/cuda/elementwise.cu`, eliminating 60s `issue #29` verify-window stalls caused by stale GPU GL2 reads on non-coherent mapped pages.
  - Verified on `gfx1151`: `9/9` HIP/verify `ctest` pass, `0` new `.hip_fatbin` spills on `strata` (`35` total) and `strata-q4` (`35` total), `T=1` bit-exact SHA parity on both `QFN` (`3.8k` + `77.9k`) and `Qwen4-35B-A3B` (`128k`), and `22/22` consecutive `QFN` multi-context stress requests (`4k..104k` fresh tokens) with `0` stalls (`52.57 tok/s` mean `tg`).
- **Rejected Experiment Recorded as Negative Result:** Side-stream LLC decode weight prefetch regressed `deep_context T=1` decode by `-9.8%` (`55.97 -> 50.25 tg`) due to 32 MB MALL and stream contention with `QFN`'s concurrent `STRATA_SH_STREAM=1` pipeline; excluded from `v0.4.8` and documented in `docs/ENGINEERING_NOTES.md`.

## v0.4.7 — 2026-12-06

`gfx1151` (Strix Halo 128 GB UMA) page-cache hygiene and streaming tool-call parser hardening release.

### Highlights
- **UMA Page-Cache Hygiene (`include/strata/artifact/gguf_reader.hpp`, `src/core/native_{dense,head}.cpp`, `frontend/strata_context.cpp`):**
  - Added `GgufFile::mark_uploaded()` and `GgufFile::release_uploaded_pages()` to `munmap()` and issue inward page-aligned `posix_fadvise(..., POSIX_FADV_DONTNEED)` strictly for dense, output-head, and embedding tensors after GPU upload, evicting clean uploaded GGUF pages from Linux `buff/cache` without disturbing adjacent `--mmap-experts` or `--ple-io mmap` tensors that share a shard.
  - Added `posix_fadvise(POSIX_FADV_DONTNEED)` for GPU-offloaded `--mmproj` (`--mmproj-gpu`) files post-load while leaving CPU-resident vision weights untouched.
  - Added unit test coverage in `src/artifact/gguf_reader_test.cpp`.
- **Streaming Tool-Call Parser Hardening (`third_party/llama.cpp` submodule `tools/server/server-task.cpp`):**
  - Hardened `task_result_state::update_chat_msg()` against `common_chat_msg_diff::compute_diffs` / `string_diff` `Invalid diff` exceptions when unconstrained fallback or re-parse content diverges from an already-streamed prefix (holding partial deltas, preserving the streamed prefix on final, and guarding `compute_diffs` before mutating `chat_msg`).

## v0.4.6 — 2026-12-06

`gfx1151` (Strix Halo 128 GB UMA) `strata-q4` (`Qwen4-35B-A3B`) `blk.40.nextn.hc_head_*` 4-stream MTP speculative decoding release.

### Highlights
- **4-stream Hyper-Connection MTP (`blk.40`, `q4_lite` / `strata-q4`):**
  - Added `qwen4exp` `blk.<trunk>.*` extraction and runtime conversion in `tools/mtp_pack.py` (`--gguf`), `tools/qwen4_split_gguf.py` (`--mtp-out`), and `tools/mtp_rt.py` (`--experts native|q2_0`): splits `nextn.eh_proj` into `fc_embedding` + `fc_hidden` (`Q8_0`), `hc_{attn,ffn}_down_inject` into `down` + `inject` (`BF16`), maps `nextn.hc_head_{norm,down,up}` to `hyper_connection_mixer.*`, preserves standard `F32` RMSNorm weights, and preserves native `Q4_K` `blk.40` experts (`experts.txt`, `432 MiB`) without re-quantization loss.
  - Added native-expert `MtpDrafter` dispatch (`native_exp_`, `nat_xq_`, `native_expert_grouped`) gated on `if constexpr (kCompiledGeometry.n_mtp_layers > 0)` in `include/strata/core/mtp.hpp` and `src/core/mtp.cpp` (zero runtime branches on `flash_next`).
  - Wired `draft_geometry = strata::core::kCompiledGeometry` and automatic per-stream `hnorm` (`mtp_hnorm_stream = true` when `n_mtp_layers > 0`) in `src/program/generate.cpp`, coexisting cleanly with `STRATA_SUFFIX_HYST=8`, `reasoning_budget_tokens`, and bounded `--expert-cache` (`4096` / `--resident-experts`).

### Verified Strix Halo (`gfx1151`, 128 GB UMA) Summary (`PORTABLE=1`, `131072` ctx, `--kv int8`, `128`-row `hipBLASLt`)
| Workload | `strix-llama.cpp` HIP (`q8_0` KV) | `strata-q4` (`v0.4.5` suffix-only) | `strata-q4` (`v0.4.6` 4-stream MTP + `HYST=8`) | Decode Gain | Draft Accept % |
|---|---:|---:|---:|---|---|
| `short_mixed` (`~3.2k`) | `1,184.8 pp` / `48.2 tg` | `1,552.3 pp` / `55.3 tg` | `1,540.1 pp` / **`73.1 tg`** | **`+32.2%`** vs suffix / **`+51.7%`** vs `strix-llama` | `76.2%` (`269/353`) |
| `verbatim_edit` (`~8k`) | `1,095.0 pp` / `48.0 tg` | `1,835.5 pp` / `66.5 tg` | `1,821.2 pp` / **`91.4 tg`** (`92.9` peak) | **`+37.4%`** vs suffix / **`+90.5%`** vs `strix-llama` | `77.4%` (`339/438`) |
| `deep_context` (`~64k`) | `1,034.3 pp` / `45.8 tg` | `1,792.3 pp` / `72.0 tg` (`53.0` r0) | `1,775.8 pp` / **`84.7 tg`** (`66.5` r0) | **`+17.7%`** vs suffix / **`+85.0%`** vs `strix-llama` | `87.0%` (`160/184`) |

- **Parity, Footprint & Regression Gates:**
  - `3/3` bit-exact greedy (`temp=0`) token parity vs no-MTP (`tool_valid=True`, `reasoning_budget_tokens=32` ok, bounded `--expert-cache 4096` ok).
  - Peak GTT (`131072` ctx): `19,271.7 MiB -> 19,943.9 MiB` (`+672 MiB` for `blk.40` native `Q4_K` MTP + KV/scratch).
  - `QFN` zero-regression (`256k`, `int8`): `T=1` `51.67 tg` (`368347c1d2a7ce9a`), `T=2` `40.45 tg` (`d507e5c4f3822c15`); `0` new `.hip_fatbin` spills (`38` on both `strata` and `strata-q4`), `0` `check_isa_guard.py` violations, `make test`, `ctest`, and all AMD audit tripwires PASS.

## v0.4.5 — 2026-12-06

`gfx1151` (Strix Halo 128 GB UMA) `q4_lite` (`strata-q4`) `hipBLASLt` prefill tuning, `STRATA_SH_STREAM=1` validation, and release polish.

### Highlights
- **`q4_lite` (`strata-q4`) `hipBLASLt` tuning (`tools/hip/gfx1151-hipblaslt-100401.txt`, ROCm `100401`):**
  - Calibrated **38** `q4_lite` prefill GEMM rows (`10` `bf16` dense/attention shapes across `T=2048, 8192, 16384` plus `2` `f16` MoE expert shapes `(1024,2048)` and `(2048,512)` across `T=32, 2048, 8192, 16384`) and appended them to `tools/hip/gfx1151-hipblaslt-100401.txt` (`128` rows total; all `90` `Qwen3.8-Flash-Next` rows untouched), reducing `strata-q4` `no calibration` fallbacks from `12` unique shapes to `0`.
  - `Qwen4-35B-A3B-UD-IQ3_XXS` (`strata-q4`, `STRATA_PF_GEMM=1`, `STRATA_PF_FUSED=1`) prefill jumped **`+35.0%`** at `3.2k` (`1,145.7 -> 1,546.8 tok/s`, `-26.1%` prompt latency) and **`+36.6%`** at `64k` (`1,306.2 -> 1,784.3 tok/s`, `-26.4%` prompt latency), outperforming `strix-llama.cpp` HIP by `+30.5%` (`3.2k`) and `+72.5%` (`64k`).
- **`STRATA_SH_STREAM=1` A/B on `Qwen3.8-Flash-Next` (`--mmap-experts`, `256k`):**
  - Verified `STRATA_SH_STREAM=1` (default) vs `0`: tied at `3.2k` (`976.5 pp / 49.0 tg` vs `975.4 pp / 49.1 tg`) and clearly ahead at `64k` (`1,252.0 pp / 47.3 tg` vs `1,248.9 pp / 37.1–45.8 tg`), confirming `STRATA_SH_STREAM=1` stays enabled in `src/core/arch_defaults.cpp`.
- **`strata-ik2` upstream safety & runtime template polish:**
  - Confirmed `strata-ik2` `fatal_exit` `_Exit(1)` and `--slots` draft conv pointer propagation (`ed5d2fc` / `7ad3358`, included in `v0.4.4+` `PORTABLE=1` builds) alongside updated runtime `jschmied-qwen38.jinja` inline `<think>` / empty-reasoning guard (`bailing_v3.jinja` semantics).

### Verified Strix Halo (`gfx1151`, 128 GB UMA) Summary (`PORTABLE=1`)
| Check / Workload | Before | After (`v0.4.5`) | Delta / Notes |
|---|---:|---:|---|
| `strata-q4` `short_mixed` (`~3.2k`, `UD-IQ3_XXS`) | `1,145.7 tok/s` (`2,790 ms`) | **`1,546.8 tok/s`** (`2,063 ms`) | **`+35.0%`** prefill (`0` `hipBLASLt` fallbacks) |
| `strata-q4` `deep_context` (`~64k`, `UD-IQ3_XXS`) | `1,306.2 tok/s` (`49,088 ms`) | **`1,784.3 tok/s`** (`36,118 ms`) | **`+36.6%`** prefill (`0` `hipBLASLt` fallbacks) |
| `QFN` `STRATA_SH_STREAM=1` vs `0` (`256k`, `int8`) | `1,248.9 pp / 37.1–45.8 tg` (`SH=0`, `64k`) | **`1,252.0 pp / 47.3 tg`** (`SH=1`, `64k`) | Keeps `STRATA_SH_STREAM=1` default |
| Repo & Kernel Gates | `check_doc_citations`, `check_win_shim_guard`, `row33`, `wave32`, `nul_bytes`, `make test` | **PASS** | `13/13` `engine_test`, `literals_test`, `e2e.sh` |

## v0.4.4 — 2026-12-05

`gfx1151` (Strix Halo 128 GB UMA) `Qwen4-35B-A3B` (`-DSTRATA_GEOMETRY=q4_lite`, sibling binary `strata-q4` via `make q4-hip`) release + `v0.4.2` Strix Halo multi-engine shootout report (`docs/benchmarks/v042-strix-halo-shootout.md`).

### Highlights
- **Compile-time model geometry parameterization & `q4_lite` (`strata-q4`):**
  - Added `cmake/strata_geometry.cmake`, `include/strata/core/geometry.hpp`, `include/strata/core/geometry_checks.hpp`, `include/strata/core/family_layout.hpp`, and `geometries/{flash_next,q4_lite,q4_mid,q4_deep,q4_big}.hpp` plus `make q4-hip` (`build-hip-q4/bin/strata-q4`), separating `Qwen4-35B-A3B` (`40` trunk layers, `n_embd=2048`, `n_head=16`, `n_head_kv=2`, `hc=4`, `hc_lr=256`, `n_expert=256`, `n_expert_used=8`, `n_ff=512`, `ssm_v_heads=32`, `per_layer_token_embd` PLE) cleanly from the `Qwen3.8-Flash-Next` hot path.
  - Added `IQ4_XS` (`21`) and `Q4_K` (`12`) down-projection expert dispatch to `STRATA_D_FMTS(X)` in `src/kernels/cuda/iq_kernels.cu`, parameterized `Verifier::init()` top-$k$ bounds (`src/core/verify.cpp`) and prefill `moe_combine*` / `peer_scatter_add` / `split_q` / `gate_attn` dimensions (`src/prefill/kernels.cu`) against `kCompiledGeometry`, and parameterized `tests/core/{model_family_test,gguf_geometry_test}.cpp`.
  - Added `tools/qwen4_split_gguf.py` for 40-layer trunk splitting and verified `tools/iq_pack.py --compat-bf16` + `native_experts.txt` (`v3`, `IQ3_S` gate/up + `IQ4_XS` down).
- **`v0.4.2` Strix Halo Shootout (`docs/benchmarks/v042-strix-halo-shootout.md`):**
  - Published the controlled `Qwen3.8-Flash-Next-UD-Q4_K_XL` (`C=1`, `temp=0.0`, `256` out) comparison across `UnbiasedHalo v0.4.2` (`T=1` & `T=2`), `gufo-org/gufo`, `talus-public`, and `strix-llama.cpp` (Vulkan RADV), plus `StillDeadcode/radiance` applicability notes.
- **`strata-ik2` safety fixes (`7ad3358`, merged on `main`):**
  - Adopted `fatal_exit` `_Exit(1)` and `--slots` draft conv pointer propagation (`fix/ik2-upstream-safety`).

### Verified Strix Halo (`gfx1151`, 128 GB UMA) Summary (`PORTABLE=1`)
| Check / Workload | Result | Notes |
|---|---|---|
| `Qwen4-35B-A3B-UD-IQ3_XXS` (`131072` ctx, `--expert-cache 10240`, `--kv int8`, `--suffix-draft 3`, no MTP) | Cold `5.02s` · `tg`: **`53.36`** (`3.2k`) / **`67.03`** (`8k`) / **`81.59`** (`64k`) tok/s · `pp`: `716.64 / 770.02 / 726.14` | vs `strix-llama.cpp` HIP (`q8_0` KV): `+10.5%` / `+39.7%` / `+77.5%` decode throughput |
| `Qwen4` 10-Prompt Greedy Parity, Tools & Budget (`thinking=off`, `64` tok) | `3/10` exact text (`p04`/`p07`/`p08`), `25–75` char LCP on remaining 7; `tool_valid: True`; `reasoning_budget_tokens=32/64` clean | `compat-bf16` rounding (`max |err| 0.0155`) + `int8` vs `q8_0` KV |
| `QFN` Zero-Regression Gate (`Qwen3.8-Flash-Next-UD-Q4_K_XL`, `256k`, `int8`) | `T=1`: `835.83 pp / 52.42 tg` (`3.2k`, `80.6%` MTP), `1169.53 pp / 57.92 tg` (`8k`, `80.6%` MTP); `T=2`: `635.07 pp / 40.01 tg` | Deterministic greedy parity across runs |
| Static, Test & Kernel Gates | `0` new `.hip_fatbin` spills (`37` pre-existing); `isa_guard` `0/8129` (`strata`) & `0/8122` (`strata-q4`) | `make test`, `build-hip-q4-tests`, `row33`, `wave32`, `win_shim_guard`, `doc_citation_guard`, `nul_bytes` PASS |

## v0.4.2 — 2026-12-05

`gfx1151` (Strix Halo 128 GB UMA) per-request dynamic `loop_passes=1|2|3` release (`Qwen3.8-Flash-Next`, zero model reload switching).

### Highlights
- **Per-request `GEN loop_passes=1|2|3` (`--loop-max-passes`, dual-folded `rem_idx`, HIP Graph + `ConvCache` isolation):**
  - Pre-folds `PassPlan` tables (`WorkspaceEntry`, `CrossPassMixer`, per-pass LoRA `b_eff` with shared `lora_a` pointers) across `T = 2..max_passes` (`rem_idx = T - 1 - p`) and exposes `loop_adapter_set_passes()` so a single resident server (`--loop-passes 1 --loop-max-passes 3`) switches between `T=1` stock parity and `T=2`/`T=3` looped depth per HTTP/GEN request with **zero model reload**.
  - Allocates `SessionState`, `Prefill`, `Verifier`, and `bal_` loop scratch whenever `loop_adapter().capable()`, and keys `Verifier` HIP Graph banks (`exec_`, `exec_nr_`, `commit_exec_`, `bkey`) by `pass_slot()` (all `1..max_passes` banks captured up front in `capture_all()`).
  - Isolates `ConversationCache`, `ConvCheckpoint`, `BSlot`, `RESUME` session files, and `session_config_fingerprint` by `loop_passes` (`T=1`, `T=2`, and `T=3` prefixes never cross-hit or drop each other).
  - Wired `"loop_passes": 1|2|3` request parsing and `400` validation in `unbiased-strata` (`frontend/strata_context.cpp` + `frontend/tests/e2e.sh`).
- **Lightweight `SuffixDrafter` hysteresis (`STRATA_SUFFIX_HYST=8`):**
  - When `SuffixDrafter` hits a strong verbatim match (`last_match() >= 8`), `MtpDrafter::draft()` still runs `round_exec_` to keep MTP KV aligned and verify `drafts[0] == sfx_tok0`, then skips `step_exec_[1..max_steps-1]` (`53.99 tok/s` `tg` and `93.2%` overall draft acceptance at `T=2` on verbatim code edits).
- **Asymmetric looping feasibility note:**
  - Added `docs/T-PREFILL-1-T-DECODE-2-FEASIBILITY.md` documenting why zero-shot `T_prefill=1, T_decode=2` is unsafe without `LoopBridge` training (`[16, 40)` distribution shift + unpopulated pass-1 K/V and GDN slots).

### Verified Strix Halo (`gfx1151`, 128 GB UMA) Verification & Throughput (`256k` ctx, `--kv int8`)
| Check / Workload | Result | Notes |
|---|---|---|
| UMA Headroom (`--loop-max-passes 2` / `3`) | `96,752.1 MiB` (`22,117 MiB` free) / `98,026.1 MiB` (`20,782 MiB` free) | `+1,274 MiB` delta from `max_passes=2` to `3` at `256k` |
| Dynamic Switch (`1 -> 2 -> 3 -> 1`, single PID) | **`sha256: a365a162d9aadd1b`** (`T=1` before == `T=1` after == stock `v0.4.1`) | Zero reload; `T=2` (`4ae7506210b88e7d`) & `T=3` (`367a066c4610fb8f`) distinct; bad `0`/`4` -> `400` |
| `ConvCache` / `RESUME` Isolation (`>5k` tok) | `T=2 after T=1 reused=0`; `T=1 hit reused=5218`; `T=2 hit reused=5218` | Zero cross-pass leakage |
| `3.2k` (`6,026` tok) Single-PID `T=1 / T=2 / T=3` | `pp: 1175.38 / 875.96 / 651.62` · `tg: 53.48 / 40.36 / 31.73` | MTP `76.7% / 77.9% / 77.8%` |
| `STRATA_SUFFIX_HYST=8` + Tools (`T=1`, `T=2`) | `53.99 tok/s` `tg` (`726/779` drafts, `352/386` suffix) · `tool_valid: True` (`T=1` & `T=2`) | Same resident server |
| Static / Unit / Kernel Gates | `0` VGPR/SGPR spills (`12/12` kernels), `22/22` `ctest`, `make test`, AMD audits | `isa_guard` (`529` funcs, `0` violations), `row33`, `wave32`, `doc_citation_guard` |

## v0.4.1 — 2026-12-05

`gfx1151` (Strix Halo 128 GB UMA) Looped `Qwen3.8-Flash-Next` (`--loop-adapter` / `--loop-passes`) release (`UD-Q4_K_XL`, `--kv int8`, `--mmap-experts`, `256k` context, `jschmied-qwen38.jinja` + `--reasoning-preserve`).

### Highlights
- **Looped `Qwen3.8-Flash-Next` adapter support (`--loop-adapter`, `--loop-passes`, `--loop-cd-omega`):**
  - Added `src/kernels/cuda/loop_adapter.cu` (`WorkspaceEntry`, `CrossPassMixer`, per-pass LoRAs, `loop_gdn_ab_epilogue`, `loop_cd_hidden`, `build_loop_schedule`) and wired CLI/runtime support across `strata`, `verify.cpp`, `prefill.cpp`, `session.cpp`, `conversation_state.cpp`, and `shared_expert.cu`.
  - Parses both flat and nested `"loop_config"` + `"T_max"` metadata in `version: 3` adapter JSONs (`ckpt_final.json`), with `--loop-passes 1` executing stock 48-layer parity (`loaded() == false`).
  - Automatically clamps speculative verify windows (`--lookup-max-t <= 8`) when `--loop-adapter` (`T >= 2`) is active (`1..8`-token HIP Graph capture verified).
  - Updated `session.cpp` / `conversation_state.cpp` state carve checks for extra `n_gdn + x_gdn` and `n_qsa + x_qsa` loop slots, and kept `STRATA_PF_HCDOWN=1` isolated across loop boundaries (`stp.materialize_after`).
  - Verified **`0` VGPR/SGPR spills** across all 12 kernels in `loop_adapter.cu.o` (`gfx1151` HSACO via `llvm-readelf --notes`) and live `rocblas_sgemm` + custom kernel execution under HIP Graph capture (`n_tok=1` and `n_tok=16`).
- **Evaluated and discarded (`strata-ik2` hybrid Scalar + INT8 WMMA MoE verify):**
  - Profiled `cnt >= 5` MoE routing frequency under `strata-ik2`'s verify window across `4k` and `64k` prompts on `Inkling-2-Mini`: `cnt >= 5` triggered on only `0.05%–1.15%` of dispatches, so the hybrid verify port was discarded. Parked `SAM` linear-chain drafting (`B=8..16`) for future evaluation.

### Verified Strix Halo (`gfx1151`, 128 GB UMA) Benchmark Summary (`Qwen3.8-Flash-Next-UD-Q4_K_XL`, `--kv int8`)
| Workload / Metric | `v0.4.0` (`main`) | `T=1` Parity (`--loop-passes 1`) | `T=2` Looped (`--loop-passes 2`, `64` eff. layers) |
|---|---:|---:|---:|
| Greedy Parity (`3.2k`, `seed=20261205`) | `sha256: 3eb742df16e6e030` | **`sha256: 3eb742df16e6e030`** (bit-exact) | `sha256: 2594b5412d37afb3` |
| UMA Used (`GTT + VRAM`) | `93,289.9 MiB` | `93,290.0 MiB` (`-0.8 MiB` vs cool ref) | `96,744.1 MiB` (`+3,454.2 MiB` / `22,301 MiB` free) |
| `3.2k` Median `pp_tps` / TTFT | `1,101.33` / `2.89s` | **`1,107.60` / `2.88s`** | `699.82` / `4.55s` |
| `3.2k` Median `tg_tps` / MTP | `54.28` / `77.4%` | **`55.95` / `82.8%`** | `42.17` / **`79.8%`** |
| `66k` (`99,018` tok) `turn1_cold` `pp` / TTFT | `1,454.90` / `68.10s` | — | `876.95` / `112.95s` |
| `66k` `turn1_cold` `tg_tps` / MTP | `57.34` / `80.0%` | — | `44.53` / **`89.7%`** |
| `66k` `turn2_hit` `tg_tps` / MTP | `54.29` / `83.4%` | — | `45.18` / **`85.9%`** |
| `66k` `turn3_hit` `tg_tps` / MTP | `66.23` / `92.6%` | — | `44.57` / `92.3%` |
| `66k` `tool_valid` (`3` turns) | `3/3 True` | — | **`3/3 True`** |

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
