# UnbiasedHalo v0.4.2 vs. Strix Halo Inference Engines (Track A/C Shootout)

- **Date:** 2026-12-05 (UTC)
- **Hardware / Host:** AMD Ryzen AI Max+ 395 / Radeon 8060S (`gfx1151`, 128 GiB unified memory, `powerprofilesctl=performance`, idle edge `39.0–59.0°C`)
- **OS / Runtime:** Linux `7.0.0-44-generic`, ROCm / HIP `7.14.1`, Mesa RADV `26.0.8-1ubuntu0.3` (Vulkan `1.4.335`)
- **Target Model:** `Qwen3.8-Flash-Next-UD-Q4_K_XL` (4 shards) + `mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf`
  - **Packed layout (UnbiasedHalo & talus-public):** `qfn-ud-q4kxl` (`strata_pack`, native `Q5_K` LM head + BF16 dense projections)
  - **Direct GGUF (gufo & strix-llama.cpp):** `Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf`
  - **Looped adapter (`UnbiasedHalo T=2`):** `Looped-Qwen3.8-Flash-Next/ckpt_final.safetensors` (`280,990,760` bytes)
- **Harness:** `bench/shootout/shootout_v042.py` (`C=1`, `temperature=0.0`, `top_p=1.0`, `max_tokens=256`, `cache_prompt=false`, `1` warmup + `2` measured runs per prompt, cooled to `<= 60°C` between engines)
- **Prompts (`prompts_v042.json`, tokenized at `/tokenize`):**
  - `short_mixed` (`3,249` prompt tokens): mixed C++/HIP code review + math
  - `verbatim_edit` (`8,048–8,058` prompt tokens): structured markdown diff/verbatim edit (exercises suffix + MTP drafting)
  - `deep_context` (`64,049–64,080` prompt tokens): large codebase architecture audit

## Contenders Evaluated

| Contender | Commit / Version | Backend | KV Cache | Context Cap | Speculative Decoding |
|---|---|---|---|---|---|
| `UnbiasedHalo v0.4.2` (`T=1`) | `7ad3358` | ROCm HIP (`gfx1151`, `strata`) | `int8` | `262,144` | MTP + Suffix (`--spec 4 --lookup-chain 3`) |
| `UnbiasedHalo v0.4.2` (`T=2`) | `7ad3358` | ROCm HIP (`gfx1151`, `strata`) | `int8` | `262,144` | MTP + Suffix (`--loop-passes 2`) |
| `gufo-org/gufo` | `5daf52f` | ROCm HIP (`gfx1151`, `-DGUFO_EXTENSIONS=""`) | `fp16` | `262,144` (OOM @ 64k) / `131,072` (OK) | MTP (`--speculative mtp`) |
| `talus-public` (`v0.1.9`) | `e5edb0e` | ROCm HIP (`gfx1151`, `libtalus_kernels.so`) | `int8` | `262,144` | MTP |
| `strix-llama.cpp` | `1bbb0aa` | Vulkan RADV (`Mesa 26.0.8`) | `q8_0` | `131,072` | MTP (`--draft-mtp`, `n=3, p=0`) |
| `StillDeadcode/radiance` | `9daa52a` | ROCm HIP (`gfx1151`) | — | — | *Out of scope for QFN GGUF* (`qwen4exp_fp8`, `qwen35_bf16/fp8`, `gemma4`, `inkling2` safetensors only) |

> **Build notes on Strix Halo:** `gufo` required a userspace sysroot (`libicu 78.2`, `libwebp 1.5.0`, `libssl 3.5.5`, `pkgconf 2.5.1`) and `-DGUFO_EXTENSIONS=""` (no XRT NPU headers), plus `--cache-ram-bytes 1073741824` (`--cache-ram-bytes off` hung `/v1/models` after `event=listening`). `talus-public` required removing `-G Ninja` from `build.sh` and patching `.try_update` -> `.fetch_update` in `server.rs` for `rustc 1.93.1`.

## Results Summary (`UD-Q4_K_XL`, `C=1`, `temp=0`, `256` output tokens, median of 2 runs)

| Engine | Cold Load (s) | `short_mixed` (~3.2k) `pp` / `tg` / MTP% | `verbatim_edit` (~8k) `pp` / `tg` / MTP% | `deep_context` (~64k) `pp` / `tg` / MTP% | Peak VRAM / GTT (GiB) | Temp Range (°C) |
|---|---:|---|---|---|---|---|
| **`UnbiasedHalo v0.4.2` (`T=1`, 256k, `int8` KV)** | `43.24` | `989.49` / `48.22` / `81.5%` | `1252.85` / `60.86` / **`88.2%`** | `1256.02` / `44.77` / `64.2%` | `0.41 / 92.96` (`93.37`) | `39.0 -> 67.0` |
| `UnbiasedHalo v0.4.2` (`T=2`, 256k, `int8` KV) | *(shared)* | `639.23` / `36.78` / `79.1%` | `775.84` / `41.91` / `80.8%` | `784.09` / `31.91` / `65.1%` | `0.41 / 92.96` (`93.37`) | `67.0 -> 78.0` |
| `gufo-org/gufo` (256k, `fp16` KV) | **`22.03`** | **`1829.18`** / **`57.53`** / `74.0%` | **`1842.93`** / **`65.74`** / `75.6%` | **FAIL** (`state memory exhausted`) | `0.38 / 91.28` (`91.66`) | `40.0 -> 69.0` |
| `gufo-org/gufo` (128k, `fp16` KV)* | `23.0` | — | — | **`1374.97`** / **`66.12`** / `69.9%` | — | `54.0 -> 87.0` |
| `talus-public` (256k, `int8` KV) | `42.05` | `622.20` / `47.70` / `67.3%` | `1001.25` / `52.05` / `70.5%` | `1247.30` / `44.35` / `63.3%` | `0.41 / 90.64` (`91.05`) | `59.0 -> 86.0` |
| `strix-llama.cpp` Vulkan RADV (128k, `q8_0` KV) | `57.07` | `815.61` / `45.55` / `78.1%` | `829.88` / `43.56` / `75.2%` | `794.62` / `37.52` / `67.3%` | `1.99 / 82.74` (`84.65`) | `59.0 -> 84.0` |

\* *`gufo` failed `deep_context` at `-c 262144` (`[ERROR] [chat] Qwen3.8-Flash-Next prefill failed: state memory exhausted` at `gpu_device_used_mib=88052 / 120023`); a follow-up `-c 131072` run completed `deep_context` (`warmup` `1798.61 pp / 70.34 tg` @ `54°C`, throttling to `1371.49 / 1378.45 pp`, `65.96 / 66.29 tg` @ `84–87°C`).*

## Key Takeaways

1. **Native 256k (`-c 262144`) 64k Long-Context Winner:** `UnbiasedHalo v0.4.2 (T=1)` takes `#1` on `64k` (`1256.02 pp / 44.77 tg`) among engines running native `256k` context (`talus-public` `1247.30 pp / 44.35 tg`, `strix-llama-vk` @ 128k `794.62 pp / 37.52 tg`, `gufo` @ 256k OOM).
2. **Highest Speculative Acceptance & Suffix Synergy:** On `verbatim_edit`, `UnbiasedHalo` reaches **`88.2%` MTP acceptance** (`60.86 tg`, `+16.9%` over `talus-public`, `+39.7%` over `strix-llama-vk`), and leads overall across all 3 prompts (`75.9%` at `T=1`, `74.8%` at `T=2`).
3. **Prefill Gap vs. `gufo` (`1.84k` vs `1.25k` pp):** `gufo` leads short/medium prefill (`1829–1843 pp`) and cold load (`22.03s` vs `43.24s`), driven by its GGUF direct loader + FP16 prefill schedule—making `gufo`'s prefill scheduling & prefix cache (`Track B`) strong targets for `UnbiasedHalo` `v0.4.x`/`v0.5`.
4. **`strix-llama.cpp` Vulkan RADV Comparison:** Even at `128k` `q8_0` KV, Vulkan RADV trails `UnbiasedHalo` HIP on every workload (`815.6 vs 989.5 pp` at `3.2k`, `829.9 vs 1252.9 pp` at `8k`, `794.6 vs 1256.0 pp` at `64k`, and `37.5–45.6 vs 44.8–60.9 tg`), with `~57s` cold load.
5. **Looped `T=2` Overhead:** Enabling `2`-pass looped-adapter execution (`ckpt_final.safetensors`) delivers `639–784 pp` and `31.9–41.9 tg` (`65.1%–80.8%` MTP)—still matching `strix-llama-vk`'s `T=1` prefill at `64k` (`784.1` vs `794.6 pp`).
6. **`radiance` Applicability:** Evaluated at `9daa52a`; targets `qwen4exp_fp8`, `qwen35_bf16/fp8`, `gemma4`, and `inkling2` safetensors checkpoints (upstream `radiance` `docs/QWEN4-35B.md`) rather than `Qwen3.8-Flash-Next` GGUF, so it is a reference point for `Qwen4` FP8 rather than a `QFN` GGUF contender.

## Sanitized Reproducibility Commands

### 1. UnbiasedHalo `v0.4.2` (`7ad3358`, `T=1` & `T=2`)
```bash
STRATA_HIPBLASLT_TUNING=<TUNING_DIR>/gfx1151-hipblaslt-100401.txt \
STRATA_PF_FUSED=1 STRATA_PF_FUSED_KQ=1 STRATA_PF_GEMM=1 STRATA_HC_UPMIX=1 \
STRATA_PA_FAST=1 STRATA_HIP_WMMA=1 STRATA_SELECT_WMMA=1 STRATA_HC_Q8=1 \
STRATA_PF_SWITCH_MIN_T=4096 STRATA_PREFILL_STREAM_MIN=128 STRATA_SPEC_COUPLED=1 \
unbiased-strata \
  --engine <REPO>/build-hip/bin/strata \
  -m <MODELS_DIR>/Qwen3.8-Flash-Next-GGUF/UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf \
  --host 127.0.0.1 --port 8089 --alias Qwen3.8-Flash-Next-256k \
  --temp 0.0 --top-p 1.0 --top-k 1 --min-p 0.0 \
  --reasoning-format deepseek --jinja --threads 16 \
  -- --pack <MODELS_DIR>/strata-packs/qfn-ud-q4kxl \
  --native <MODELS_DIR>/Qwen3.8-Flash-Next-GGUF/UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf \
  --mmap-experts --expert-profile <REPO>/data/expert-profile.bin \
  --expert-cache 24576 --vram-reserve-mib 8192 --prefill 16384 --no-prefill-borrow \
  --spec 4 --spec-min-p 0.5 --lookup-chain 3 \
  --mtp <MODELS_DIR>/strata-packs/qfn-mtp-rt --mtp-hnorm stream --mtp-q4 all --mtp-window 8192 \
  --loop-adapter <MODELS_DIR>/Looped-Qwen3.8-Flash-Next/ckpt_final.safetensors --loop-passes 1 --loop-max-passes 2 \
  --max-context 262144 --kv int8 --adapt-every 0 --pcie-frac 0
# T=2 measurement sets "loop_passes": 2 per request via GEN / chat completions
```

### 2. `gufo-org/gufo` (`5daf52f`, HIP)
```bash
LD_LIBRARY_PATH=<SYSROOT>/usr/lib/x86_64-linux-gnu:<ROCM_SDK>/lib:<ROCM_SDK>/lib/rocm_sysdeps/lib:<ROCM_SDK>/lib/llvm/lib \
gufo serve llm \
  -m <MODELS_DIR>/Qwen3.8-Flash-Next-GGUF/UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf \
  --speculative mtp --mtp-model <MODELS_DIR>/Qwen3.8-Flash-Next-GGUF/MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf \
  --cache-ram-bytes 1073741824 -c 262144 -j 1 -t 0 -i 127.0.0.1 -p 8089
# (64k deep_context also tested at -c 131072)
```

### 3. `talus-public` (`e5edb0e`, HIP)
```bash
LD_LIBRARY_PATH=<TALUS_DIR>/build:<ROCM_SDK>/lib:<ROCM_SDK>/lib/rocm_sysdeps/lib:<ROCM_SDK>/lib/llvm/lib \
talus-server --config <TALUS_CONFIG>.json --host 127.0.0.1 --port 8089
# talus_qfn.json: pack=<MODELS_DIR>/strata-packs/qfn-ud-q4kxl, mtp=<MODELS_DIR>/strata-packs/qfn-mtp-rt, kv=int8, max_context=262144, draft_tokens=4
```

### 4. `strix-llama.cpp` (`1bbb0aa`, Vulkan RADV)
```bash
llama-server \
  -m <MODELS_DIR>/Qwen3.8-Flash-Next-GGUF/UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf \
  -md <MODELS_DIR>/Qwen3.8-Flash-Next-GGUF/MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf \
  --draft-mtp -c 131072 -ngl 99 -fa on -ctk q8_0 -ctv q8_0 \
  --draft-max 3 --draft-min 0 --draft-p-min 0.0 -np 1 --host 127.0.0.1 --port 8089
```
