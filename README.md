# Unbiased Halo

## Human generated message

Started based on Unbiased Bob's engine, a fork of PolyStrata, which is a fork of Strata, and serves as a base, stripped of nonsense and is a build yourself solution, so I am not gonna hold yer hand.

We use llama-swap to serve models with the best backend for the model.

We strive to pull in any and all tricks and ideas from any and all engines we can find. Focused on running the best Qwen, Mistral (NemoChonk), Inkling, and DeepSeek models for the hardware.

Standout features:
- Streaming tool-call healing
- Thinking-token caps (stops runaway loops)
- Persistent NVMe KV cache across model swaps
- Runtime language/vocab pruning
- Llama.cpp style /slots and /metrics

Features we have copped:
- Zero-reload per request looping
- Custom zero spill, sparse attention
- Long context indexer kernels
- Persistent KV spill across restarts
- Multiple stage speculative drafting
- Unified memory page cache hygiene
- Live elastic VRAM
- Zero-thrash expert loading
- Native dual CCD tuning
- Multiple chat KV cache protection
- Load-time smart dense weight repack
- Optional Q4_0 / low-bit KV cache (NemoChonk DSA KV)
- DeepSeek-V4 pp/gen streaming optz
- Native NemoChonk backend with MTP-5 and Pixtral vision

Crucible is FAST with EXL3 packs, Llama.cpp supports more models OOB, Gufo can be faster to a point. Also hrx-loom is cool.

Unbiased Halo uses unconstrained tool calls, turn off if you want a safer choice.

##  AI Generated: Read Me First

> **Unbiased Halo** (`chrismarentette/UnbiasedHalo`) — diverged AMD Strix Halo (`gfx1151`, 128 GB UMA) ROCm/HIP inference engine fork: `gfx1151` is the default and the only target this fork validates on hardware; `gfx1100` / `gfx1201` remain best-effort `AMDGPU_TARGETS` overrides validated upstream. Originated from [`robertkarl/UnbiasedStrata`](https://github.com/robertkarl/UnbiasedStrata); diverged permanently at `v0.2.0` to focus exclusively on AMD ROCm/HIP hardware without carrying CUDA, Apple Silicon Metal, or Intel Arc SYCL backends.

Internal CMake/binary names (`unbiased-strata`, `strata`, `strata-q4`, `strata-poly`, `strata-ik2`, `strata-dsv41`, `strata-nemochonk`) are retained for tooling compatibility.

## What runs

All model families are preserved and served through one pure-C++ front end (`unbiased-strata`, built on `llama.cpp` `tools/server`, `common`, and `mtmd`) speaking the engine stdin/stdout line protocol ([docs/BACKENDS.md](docs/BACKENDS.md)):

| Engine | Model families | Format |
| --- | --- | --- |
| `strata` | Qwen3.8-Flash-Next (+ MTP draft + vision + looped adapter), Qwen3.6 (`qwen35moe` via `--native`) | Pack + GGUF / GGUF |
| `strata-q4` | Qwen4-35B-A3B (`-DSTRATA_GEOMETRY=q4_lite` + native `blk.40` 4-stream MTP) | Pack + GGUF |
| `strata-poly` | Qwen3.6-35B-A3B, GLM 5.3 Flash, Gemma 4 26B-A4B, DeepSeek V4 Flash, LFM2.5-24B-A2B, Ornith 1.5, Tiel Coder, MiniCPM-V 4.7 | GGUF in-place |
| `strata-ik2` | Inkling-2-Mini (+ DSpark drafter + `--drafting` + RDNA WMMA + vision) | GGUF in-place |
| `strata-dsv41` | DeepSeek-V4.1-Flash-1017 (built by default: `STRATA_BUILD_DSV41=ON`) | Pack + GGUF |
| `strata-nemochonk` | Mistral-5-Nano (native HIP + MTP-5 + Pixtral vision + conversation cache/NVMe spill) | GGUF |

## Measured Benchmarks

> Full schema-backed results ledger & community/competitor Strix Halo comparisons: [`docs/RESULTS_NOTEBOOK.md`](docs/RESULTS_NOTEBOOK.md).

Hardware stamp: **AMD Ryzen AI Max+ 395 / Radeon 8060S (`gfx1151`)**, **128 GB UMA**, **ROCm/HIP `7.14.1`**, **`C=1`**, **`temp=0.0`**, **`--kv int8`**, and calibrated **`hipBLASLt` tuning** (`90` rows on `v0.4.2`, `128` rows from `v0.4.5+`). Values are `pp / tg` (`tok/s`); each row links to its sanitized artifact in [`bench/results/`](bench/results/) and release tag:

| Model (`Quant`) | Config | `3.2k` (`pp / tg`) | `8k` (`pp / tg`) | `64k` (`pp / tg`) | Release & Data |
|---|---|---:|---:|---:|---|
| **QFN** (`UD-Q4_K_XL`) | `256k`, `T=1` | `989.5 / 48.2` | `1,252.9 / 60.9` | `1,256.0 / 44.8` | [`v0.4.2`](bench/results/v042-strix-halo-shootout.json) |
| **QFN** (`UD-Q4_K_XL`) | `256k`, `T=2` | `639.2 / 36.8` | `775.8 / 41.9` | `784.1 / 31.9` | [`v0.4.2`](bench/results/v042-strix-halo-shootout.json) |
| `strix-llama.cpp` Vulkan | `128k`, `q8_0` KV | `815.6 / 45.6` | `829.9 / 43.6` | `794.6 / 37.5` | [`v0.4.2`](bench/results/v042-strix-halo-shootout.json) |
| **Qwen4-35B** (`UD-IQ3_XXS`) | `131k`, 4-stream MTP | `1,540.1 / 73.1` | `1,821.2 / 91.4` | `1,775.8 / 84.7` | [`v0.4.6`](bench/results/v046-q4-mtp.json) |
| `strix-llama.cpp` HIP | `131k`, `q8_0` KV | `1,184.8 / 48.2` | `1,095.0 / 48.0` | `1,034.3 / 45.8` | [`v0.4.6`](bench/results/v046-q4-mtp.json) |
| **QFN** (`UD-Q4_K_XL`) | `256k`, `T=1`, `0`-spill | `805.3 / 54.36` | — | `1,380.3 / 55.97` | [`v0.4.8`](bench/results/v048-qfn-abba.json) |
| **QFN** (`UD-Q4_K_XL`) | `256k`, `T=2`, `0`-spill | `695.1 / 31.42` | — | `877.0 / 40.75` | [`v0.4.8`](bench/results/v048-qfn-abba.json) |

- **`v0.4.2` (`QFN` `UD-Q4_K_XL`):** `88.2%` MTP acceptance at `8k`; zero-reload `T=1`/`T=2` switching on one PID with bit-identical `T=1` SHA parity.
- **`v0.4.6` (`Qwen4-35B-A3B`, `strata-q4` + `STRATA_SUFFIX_HYST` `=8`):** `+51.7%` to `+90.5%` decode over `strix-llama.cpp` HIP (`76.2%–87.0%` draft acceptance).
- **`v0.4.7` (UMA hygiene, [`v047-uma-hygiene.json`](bench/results/v047-uma-hygiene.json)):** `43.65s` cold service load, `0` incremental major faults, `15–16 GiB` Linux `buff/cache`, `0` swap-out, `52/54` CPU `ctest` (`gguf_reader_test` PASS), `0` `isa_guard` violations.
- **`v0.4.8` (`gr_down_v3` `0`-spill, [`v048-qfn-abba.json`](bench/results/v048-qfn-abba.json)):** `.hip_fatbin` spills **`38 -> 35`** (`0` `gr_down_v3` spills), `2/2` `T=1` bit-exact SHA parity, `75.6%–76.8%` MTP acceptance; side-stream LLC prefetch rejected (`-9.8%` `64k T=1`).

- **`v0.4.10` (`Wave 1 + PR 1/2/3a`, [`v0410-wave1-wave2-abba.json`](bench/results/v0410-wave1-wave2-abba.json)):** `2.0–2.4×` tiled QSA indexer (`KL=0.0`), `4-wave D4` QSA decode (`-21%` to `-42%` microbench, `KL=4.28e-5` vs `FP32` on `QFN`), deferred async commit (`-6.1` to `-8.5 MiB` GTT); adaptive `MtpCostDepth` rejected (`-5.27%` `Qwen4 58.3k`).
- **`v0.5.0` (`rc-v050-final`, [`v050-final-window-summary.json`](bench/results/v050-final-window-summary.json)):** final 4-round ABBA vs `main` + `halo-opt-2` **bit-exact on all workloads** (engine medians `971.2 / 49.6` `short`, `1,345.9 / 47.9` `16k`, `1,305.6 / 47.7` `62k` `pp / tg`, `QFN` `UD-Q4_K_XL`, greedy, [`v050-final-abba-u4-rounds4.json`](bench/results/v050-final-abba-u4-rounds4.json)); `O_DIRECT` cold-load page-cache jig PASS, `/v1/vram` elastic shrink `3920 -> 3430` slots in `2 ms` with `247 ms` regrowth, `64k` salted NIAH `4/4`, spill audit `0` new/`0` grown, `0` soak engine restarts (2 days). Caveat: stream-close defect predates the RC, fix lands `v0.5.1`; `--kv-grow` stays default-off/experimental.

## Engineering Highlights

1. **Zero-reload per-request cache-safe `loop_passes=1|2|3` (`v0.4.2`):** Pre-folds per-pass `PassPlan` tables and `Verifier::capture_all()` HIP Graph banks (`src/kernels/cuda/loop_adapter.cu@loop_adapter_set_passes`, `src/core/verify.cpp@verify_set_passes`), parses `"loop_passes"` in `frontend/strata_context.cpp@loop_passes_parse`, and isolates `ConversationCache` / `RESUME` keys so `T=1`, `T=2`, and `T=3` never collide.
2. **Inward page-aligned `POSIX_FADV_DONTNEED` post-`munmap()` (`v0.4.7`):** `GgufFile::release_uploaded_pages()` (`include/strata/artifact/gguf_reader.hpp@release_uploaded_pages`) evicts uploaded dense/head/embed/GPU-mmproj GGUF pages from Linux `buff/cache` without disturbing adjacent `--mmap-experts` or `--ple-io mmap` shards.
3. **0-spill Wave32 hybrid-attention kernels:** `STRATA_GDN_CHUNKED` 64-token WY chunked WMMA GDN (`src/prefill/gdn_chunk_wmma.cuh@gdn64_wmma`) plus `STRATA_QSA_DECODE_WMMA` INT8 decode WMMA (`src/kernels/cuda/qsa_decode_attn.cu@attn_chunk_wmma_i8_body`, `src/core/arch_defaults.cpp@arch_qsa_decode_wmma`) and `STRATA_SH_STREAM` (`src/core/arch_defaults.cpp@arch_sh_stream`).
4. **Hysteresis-gated suffix drafting on 4-stream native MTP (`STRATA_SUFFIX_HYST`):** `STRATA_SUFFIX_HYST` (`=8` default, `src/program/generate.cpp@suffix_hyst`) skips redundant draft steps in `MtpDrafter::draft()` (`src/core/mtp.cpp@sfx_tok0`) while keeping neural KV aligned; `strata-q4` pairs this with native `Q4_K` `blk.40` draft experts (`src/core/mtp.cpp@native_expert_grouped`).
5. **Zero-branch compile-time geometry specialization (`STRATA_GEOMETRY`):** `ModelGeometry` (`include/strata/core/geometry.hpp@model_geometry`) specializes `q4_lite` (`strata-q4`) at build time with zero runtime branches on the `flash_next` (`strata`) path.
6. **Binary-level `gfx11` CI tripwires and unconstrained agent guardrails:** `tools/check_isa_guard.py`, `.hip_fatbin` `0`-new-spill audits (`llvm-objcopy` + `llvm-readelf --notes`), `tools/amd_audit/check_row33_basis.py`, `tools/amd_audit/check_wave32_tripwire.py`, `0.0` KLD async parity, and `third_party/llama.cpp` `tools/server/server-task.cpp` `string_diff` prefix-divergence guarding.

7. **`strata-dsv41` Wave32 indexer + prefill skip-streamer (default ON on `gfx11`):** `DS4_INDEX_TC` int8 Wave32 WMMA indexer (`src/dsv41/ds4_model.cu`, kill switch `DS4_INDEX_TC=0`) and `DS4_SKIP_UNPICKED` unpicked-expert prefill skip when `file_experts` is active (kill switch `DS4_SKIP_UNPICKED=0`, alt-path mode `=alt`). Both are behavior flips versus `v0.5.0` and are documented in `CHANGELOG.md`.

See [docs/ENGINEERING_NOTES.md](docs/ENGINEERING_NOTES.md) for architecture details and empirical negative results measured on `gfx1151`, and [docs/CHECKPOINT_GATE.md](docs/CHECKPOINT_GATE.md) for the build-boundary checkpoint gate (`tools/checkpoint_gate.py`) and perf-gate ROI policy.

## Honest Trade-Offs (When to Use Something Else)

- **Universal GGUF coverage across arbitrary model families:** Use [`halo-box/strix-llama.cpp`](https://github.com/halo-box/strix-llama.cpp). `UnbiasedHalo` targets specific hybrid/MoE architectures (`Qwen3.8-Flash-Next`, `Qwen4-35B-A3B`, `Inkling-2-Mini`, and `strata-poly` families) rather than every upstream `llama.cpp` GGUF architecture.
- **Peak `Inkling-2-Mini` NVFP4 throughput:** Use [`hrx-loom` `0.3.0`](https://github.com/ROCm/hrx-system) if your primary goal is maximum NVFP4 `Inkling-2-Mini` throughput.
- **Mandatory strict GBNF grammar enforcement:** Use stock `llama-server` lazy GBNF if strict grammar constraints are non-negotiable; `unbiased-strata` prioritizes healing unconstrained XML/JSON tool calls in agent loops without throwing streaming `compute_diffs` HTTP 500s.
- **Platform scope:** Linux / AMD ROCm only — the build defaults to `gfx1151` (the maintainers' Strix Halo, validated daily); `gfx1100` / `gfx1201` are best-effort `AMDGPU_TARGETS` overrides validated upstream, not re-validated on this fork. Windows, macOS, CUDA, and SYCL runtime paths were removed at `v0.2.0`.

## Build on Linux AMD ROCm / TheRock

Requirements: CMake 3.24+, C++20 compiler, ROCm / [TheRock](https://github.com/ROCm/TheRock) (`amdclang++` / `hipBLAS` / `hipBLASLt`), and `ccache` (optional). Offline Python tools require only `numpy` and `regex` (`tools/requirements.txt`).

```bash
git clone https://github.com/chrismarentette/UnbiasedHalo && cd UnbiasedHalo
git submodule update --init --depth 1

# Build both strata/strata-poly and strata-ik2 + unbiased-strata (defaults: AMDGPU_TARGETS=gfx1151)
make build

# Build Qwen4-35B-A3B (q4_lite) binary:
make PORTABLE=1 q4-hip

# Or build targets individually / override architectures:
make strata-hip AMDGPU_TARGETS="gfx1100;gfx1151;gfx1201"
make ik2-hip AMDGPU_TARGETS=gfx1151

# Front end + fake-engine HTTP/adapter test suite (no GPU or model needed):
make test
```

> **ROCm / Ubuntu 26.04 note:** The `Makefile` and CMake resolve `ROCM_PATH` in order `ROCM_PATH` -> `HIP_PATH` -> `~/rocm/install` -> `/opt/rocm/core-10.2` -> `/opt/rocm` so self-contained ROCm / TheRock prefixes and ROCm 10.2.0 (`core-10.2`, HIP 7.17 `amdclang++ --offload-arch=gfx1151`, hipBLASLt 1.5.0 / `100500`) coexist cleanly without conflicting with distro `apt` ROCm packages. Leave `HSA_OVERRIDE_GFX_VERSION` unset on native `gfx1151` builds, verify your prefix and zlib-compressed Tensile `.dat` catalogs with `python3 tools/hip/rocm_preflight.py --arch gfx1151`, and see [docs/STRIX_HALO.md](docs/STRIX_HALO.md) for `amd-ttm` shared-memory boot flags and the Ubuntu 26.04 kernel pin (`7.0.0-56-generic`). When running binaries outside a system-wide ROCm install, keep `LD_LIBRARY_PATH` pointed at `$ROCM_PATH/lib:$ROCM_PATH/lib/rocm_sysdeps/lib:$ROCM_PATH/lib/llvm/lib` if needed.

## Run on Strix Halo (`gfx1151`, 128 GB UMA)

Everything before `--` configures the `unbiased-strata` HTTP front end (`--host`, `--port`, `--alias`, `--mmproj`, `--temp`, `--top-k`, `--top-p`, `--min-p`, `--reasoning-format`, `--sse-ping-interval`, `--drafting`, ...). Everything after `--` passes directly to the child engine.

**Qwen3.8-Flash-Next (`strata`, `UD-Q4_K_XL` pack + MTP runtime + vision):**

```bash
STRATA_HIP_WMMA=1 STRATA_PA_FAST=1 STRATA_PF_FUSED=1 STRATA_PF_FUSED_KQ=1 \ STRATA_PF_F16=1 STRATA_GDN_CHUNKED=1 STRATA_PF_HCDOWN=1 STRATA_WMMA_GEMM=0 \ STRATA_SPEC_COUPLED=1 STRATA_HEAD_Q8_PACKED=1 \ build-frontend/bin/unbiased-strata --engine build-hip/bin/strata \ -m /models/Qwen3.8-Flash-Next-UD-Q4_K_XL.gguf --mmproj /models/mmproj-BF16.gguf \ --host 127.0.0.1 --port 8080 --alias qwen3.8-flash-next \ --reasoning-format deepseek --reasoning-preserve --jinja \ --chat-template-file /path/to/jschmied-qwen38.jinja \ -- --pack /models/qfn-ud-q4kxl --native /models/Qwen3.8-Flash-Next-UD-Q4_K_XL.gguf \ --vision --mmap-experts --expert-cache 24576 --vram-reserve-mib 8192 \ --prefill 16384 --no-prefill-borrow --max-context 131072 --kv int8 \ --mtp-dir /models/qfn-mtp-rt --mtp-hnorm stream --mtp-q4 all --mtp-window 8192 \ --spec 4 --spec-min-p 0.5 --lookup-chain 3
```

> **128 GB UMA prefill tip:** Explicit `--prefill 16384 --no-prefill-borrow` keeps all 24,576 experts pinned in GPU GTT instead of borrowing expert slots per prefill chunk, avoiding repeated expert-refill reads on long cold prefills while leaving ~26+ GiB UMA headroom (`--prefill auto` with `--no-prefill-borrow` drops chunk size to 2048, so pass `--prefill 16384` explicitly).

**Inkling-2-Mini (`strata-ik2`, `UD-Q4_K_XL` + built-in DSpark drafter):**

```bash
build-hip-ik2/bin/unbiased-strata --engine build-hip-ik2/bin/strata-ik2 \ -m /models/Inkling-2-Mini-UD-Q4_K_XL.gguf --mmproj /models/mmproj-F16.gguf \ --host 127.0.0.1 --port 8080 --alias inkling-2-mini --drafting 4 \ -- --model /models/Inkling-2-Mini-UD-Q4_K_XL.gguf --max-context 65536 \ --dspark /models/dspark-Inkling-2-Mini-Q8_0.gguf
```

**Qwen3.6-35B-A3B / Poly models (`strata-poly`, GGUF in-place):**

```bash
build-hip/bin/unbiased-strata --engine build-hip/bin/strata-poly \ -m /models/Qwen3.6-35B-A3B-UD-Q3_K_M.gguf \ --host 127.0.0.1 --port 8080 --alias qwen3.6-35b-a3b-ud-q3_k_m \ -- --model /models/Qwen3.6-35B-A3B-UD-Q3_K_M.gguf --max-context 32768 \ --expert-profile /models/expert-profile-q3km.txt --tail-skip 6
```

### Runtime `lm_head` subsetting (zero GGUF mutation)

Skip unused foreign-script rows of `output.weight` at startup without touching your GGUF files ([docs/HEAD_VOCAB.md](docs/HEAD_VOCAB.md)):

```bash
# 1. Generate a P1G ASCII/Latin/code subset from shard 1 (offline, read-only)
python3 tools/head_vocab.py --gguf /models/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf \ --policy P1G --stats --out /models/head_vocab_qfn_p1g.bin

# 2. Pre-flight check before launch
python3 tools/head_vocab_preflight.py --vocab 248320 /models/head_vocab_qfn_p1g.bin

# 3. Pass to strata (with --mtp-draft-vocab data/draft_vocab_en.bin) or strata-ik2:
#    --head-vocab /models/head_vocab_qfn_p1g.bin                        (compact-only: frees ~220-305 MiB)
#    --head-vocab /models/head_vocab_qfn_p1g.bin --head-vocab-fallback  (auto-promotes non-subset prompts)
#    STRATA_HEAD_Q8_PACKED=1                                            (strata: packed Q8 head + fused mix)
```

### Preparing a Flash-Next pack (offline tools)

`strata-poly` and `strata-ik2` read GGUF files directly. `strata` uses an offline pack and MTP runtime directory:

```bash
python tools/iq_pack.py --gguf <shard1> --out <pack>             # --compat-bf16 for Unsloth files
python tools/mtp_pack.py --src <mtp> --experts q2_0 --out <mtp>/mtp-q2_0.gguf
python tools/mtp_rt.py --gguf <mtp>/mtp-q2_0.gguf --out <mtp>/rt
cp data/draft_vocab.bin <mtp>/rt/draft_vocab.bin
```

## Documentation

- [docs/ENGINEERING_NOTES.md](docs/ENGINEERING_NOTES.md) — 6 architectural differentiators, CI tripwire contract, and `gfx1151` negative results
- [docs/RELEASE_SOP.md](docs/RELEASE_SOP.md) — 4-step release, citation, and sanitization checklist
- [docs/REPORTING_ETHIC.md](docs/REPORTING_ETHIC.md) — evaluation, parity-class, and reproducible-artifact reporting standard
- [bench/results/](bench/results/) — archived sanitized gate artifacts (`v0.4.2`, `v0.4.6`, `v0.4.7`, `v0.4.8`, `v0.4.10`)
- [docs/HEAD_VOCAB.md](docs/HEAD_VOCAB.md) & [docs/HEAD_VOCAB_STAGING.md](docs/HEAD_VOCAB_STAGING.md) — runtime `lm_head` subsetting, fallback protocol, `/metrics`, and staging pre-flight
- [docs/STRIX_HALO.md](docs/STRIX_HALO.md) — Strix Halo (`gfx1151`) architecture, kernel/UMA notes
- [docs/AMD_HIP.md](docs/AMD_HIP.md) & [docs/AMD_HIP_PERFORMANCE.md](docs/AMD_HIP_PERFORMANCE.md) — ROCm/HIP backend details & tuning
- [docs/BACKENDS.md](docs/BACKENDS.md) — engine line protocol & multi-model routing
- [docs/MEMORY_LAYOUT.md](docs/MEMORY_LAYOUT.md) — GPU cache, pinned RAM, and SSD expert placement
- [docs/MODELS.md](docs/MODELS.md) & [docs/MODEL-FILES.md](docs/MODEL-FILES.md) — supported model families & formats
- [UPSTREAM.md](UPSTREAM.md) — provenance & historical divergence notes from `robertkarl/UnbiasedStrata`

## Credits and license

MIT License ([LICENSE](LICENSE)); full upstream attribution in [NOTICE](NOTICE).

- **[robertkarl/UnbiasedStrata](https://github.com/robertkarl/UnbiasedStrata)** & **[robertkarl/llama.cpp](https://github.com/robertkarl/llama.cpp)** — pure-C++ `unbiased-strata` front end, submodule layout, and unconstrained tool-call parser fixes
- **[alesha-pro/maya-inkling-mini](https://github.com/alesha-pro/maya-inkling-mini)** & **[PR #7 (`DeseretSaint/hip-build-amd`, Keaton Brumley)](https://github.com/alesha-pro/maya-inkling-mini/pull/7)** — `maya-ik2` (`src/ik2/`), RDNA 3/3.5/4 WMMA kernels, and AMD HIP bring-up
- **[mw00/project-maya](https://github.com/mw00/project-maya)** — DeepSeek-V4.1 engine (`third_party/project-maya/NOTICE.md`)
- **[Niko1221/Strata](https://github.com/Niko1221/Strata)** & **[VecSzn/PolyStrata](https://github.com/VecSzn/PolyStrata)** — Strata / PolyStrata inference engines, S-quant codecs, HIP compatibility layer, and offline tools
- **[ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp)** — `ggml`, `llama`, `common`, `mtmd`, and `tools/server`

### Ecosystem & Patch-Mining Attributions (Code & Architectural References)
- **[halo-box/strix-llama.cpp](https://github.com/halo-box/strix-llama.cpp)** — side-stream LLC decode weight prefetch (`e59e505`) and `gfx1151` shootout reference
- **[mrsirg97-rgb/libosmos](https://github.com/mrsirg97-rgb/libosmos)** — zero-scratch/zero-spill kernel scalarization pattern (`e669320`) and RDNA 3.5 `q4x` kernel references
- **[gufo-org/gufo](https://github.com/gufo-org/gufo)** — mapped GGUF page eviction post-upload (`8300705`) and `qwen4exp` ROCm/HIP references
- **[Azcar15/Arcan](https://github.com/Azcar15/Arcan)** — `v0.32` hybrid WMMA MoE verify, `DFlash2`, `UBTree`, and `SAM` speculative decoding reference
- **[ROCm/hrx-system](https://github.com/ROCm/hrx-system)** — `hrx-loom` `0.3.0` Strix Halo `NVFP4` inference reference
- **[nsbradley88/talus-public](https://github.com/nsbradley88/talus-public)**, **[tyoung515-svg/InsanelyBiasedStrata](https://github.com/tyoung515-svg/InsanelyBiasedStrata)**, and **[vcruz305/exllamav3-amd](https://github.com/vcruz305/exllamav3-amd)** — Strix Halo / AMD ROCm inference, quantization, and drafting benchmarks/references
