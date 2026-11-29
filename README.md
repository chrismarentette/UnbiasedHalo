# Unbiased Halo

> **Unbiased Halo** (`chrismarentette/UnbiasedHalo`) — diverged AMD Strix Halo (`gfx1151`, 128 GB UMA) and ROCm/HIP (`gfx1100`, `gfx1151`, `gfx1201`) inference engine fork. Originated from [`robertkarl/UnbiasedStrata`](https://github.com/robertkarl/UnbiasedStrata); diverged permanently at `v0.2.0` to focus exclusively on AMD ROCm/HIP hardware without carrying CUDA, Apple Silicon Metal, or Intel Arc SYCL backends.

Internal CMake/binary names (`unbiased-strata`, `strata`, `strata-poly`, `strata-ik2`) are retained for tooling compatibility.

## What runs

All model families are preserved and served through one pure-C++ front end (`unbiased-strata`, built on `llama.cpp`'s `tools/server`, `common`, and `mtmd`) speaking the engine stdin/stdout line protocol ([docs/BACKENDS.md](docs/BACKENDS.md)):

| Engine | Model families | Format |
| --- | --- | --- |
| `strata` | Qwen3.8-Flash-Next (+ MTP draft + vision), Qwen3.6 (`qwen35moe` via `--native`) | Pack + GGUF / GGUF |
| `strata-poly` | Qwen3.6-35B-A3B, GLM 5.3 Flash, Gemma 4 26B-A4B, DeepSeek V4 Flash, LFM2.5-24B-A2B, Ornith 1.5, Tiel Coder, MiniCPM-V 4.7 | GGUF in-place |
| `strata-ik2` | Inkling-2-Mini (+ DSpark drafter + `--drafting` + RDNA WMMA + vision) | GGUF in-place |
| `strata-dsv41` *(optional)* | DeepSeek-V4.1-Flash-1017 (`-DSTRATA_BUILD_DSV41=ON`) | Pack + GGUF |

### Key fork additions

- **Strix Halo (`gfx1151`) & RDNA 3 / 3.5 / 4 HIP stack:** wave32 WMMA kernels (`include/strata/kernels/rdna_wmma.hpp`, `src/ik2/ik2_rdna.inc`), HIP compatibility shim (`include/strata/hip_compat/`), RPATH-baked binaries, and zero network fetches at configure/build/startup.
- **Telemetry & observability:** `llama.cpp`-compatible `/slots`, `/metrics`, and `/health` (`GET /`) with live non-blocking sub-chunk prefill progress callbacks (`hipLaunchHostFunc` throttled ~350 ms) and `prompt eval time` / `eval time` logs.
- **Tool-call parser hardening:** `third_party/llama.cpp` (`chrismarentette/llama.cpp`) heals unconstrained Qwen3-Coder XML tool calls (Python literals `True`/`False`/`None`, undeclared parameter aliases, malformed non-string values) while keeping strict GBNF grammar generation unchanged.

## Build on Linux AMD ROCm / TheRock

Requirements: CMake 3.24+, C++20 compiler, ROCm / [TheRock](https://github.com/ROCm/TheRock) (`amdclang++` / `hipBLAS` / `hipBLASLt`), and `ccache` (optional). Offline Python tools require only `numpy` and `regex` (`tools/requirements.txt`).

```bash
git clone https://github.com/chrismarentette/UnbiasedHalo && cd UnbiasedHalo
git submodule update --init --depth 1

# Build both strata/strata-poly and strata-ik2 + unbiased-strata (defaults: AMDGPU_TARGETS=gfx1151)
make build

# Or build targets individually / override architectures:
make strata-hip AMDGPU_TARGETS="gfx1100;gfx1151;gfx1201"
make ik2-hip AMDGPU_TARGETS=gfx1151

# Front end + fake-engine HTTP/adapter test suite (no GPU or model needed):
make test
```

> **ROCm / Ubuntu 26.04 note:** The `Makefile` checks `~/rocm/install` before `/opt/rocm` so self-contained ROCm / TheRock prefixes work without conflicting with distro `apt` ROCm packages (override with `ROCM_PATH=/path/to/rocm`). When running binaries outside a system-wide ROCm install, keep `LD_LIBRARY_PATH` pointed at `$ROCM_PATH/lib:$ROCM_PATH/lib/rocm_sysdeps/lib:$ROCM_PATH/lib/llvm/lib` if needed.

## Run on Strix Halo (`gfx1151`, 128 GB UMA)

Everything before `--` configures the `unbiased-strata` HTTP front end (`--host`, `--port`, `--alias`, `--mmproj`, `--temp`, `--top-k`, `--top-p`, `--min-p`, `--reasoning-format`, `--sse-ping-interval`, `--drafting`, ...). Everything after `--` passes directly to the child engine.

**Qwen3.8-Flash-Next (`strata`, `UD-Q4_K_XL` pack + MTP runtime + vision):**

```bash
STRATA_HIP_WMMA=1 STRATA_PF_FUSED=1 STRATA_SPEC_COUPLED=1 \
  build-hip/bin/unbiased-strata --engine build-hip/bin/strata \
  -m /models/Qwen3.8-Flash-Next-UD-Q4_K_XL.gguf --mmproj /models/mmproj-BF16.gguf \
  --host 127.0.0.1 --port 8080 --alias qwen3.8-flash-next \
  -- --pack /models/qfn-ud-q4kxl --native /models/Qwen3.8-Flash-Next-UD-Q4_K_XL.gguf \
     --vision --mmap-experts --expert-cache 24576 --vram-reserve-mib 8192 \
     --prefill 16384 --no-prefill-borrow --max-context 131072 --kv int8 \
     --mtp-dir /models/qfn-mtp-rt --mtp-hnorm stream --mtp-q4 all --mtp-window 8192 \
     --spec 4 --spec-min-p 0.5 --lookup-chain 3
```

> **128 GB UMA prefill tip:** Explicit `--prefill 16384 --no-prefill-borrow` keeps all 24,576 experts pinned in GPU GTT instead of borrowing expert slots per prefill chunk, avoiding repeated expert-refill reads on long cold prefills while leaving ~26+ GiB UMA headroom (`--prefill auto` with `--no-prefill-borrow` drops chunk size to 2048, so pass `--prefill 16384` explicitly).

**Inkling-2-Mini (`strata-ik2`, `UD-Q4_K_XL` + built-in DSpark drafter):**

```bash
build-hip-ik2/bin/unbiased-strata --engine build-hip-ik2/bin/strata-ik2 \
  -m /models/Inkling-2-Mini-UD-Q4_K_XL.gguf --mmproj /models/mmproj-F16.gguf \
  --host 127.0.0.1 --port 8080 --alias inkling-2-mini --drafting 4 \
  -- --model /models/Inkling-2-Mini-UD-Q4_K_XL.gguf --max-context 65536 \
     --dspark /models/dspark-Inkling-2-Mini-Q8_0.gguf
```

**Qwen3.6-35B-A3B / Poly models (`strata-poly`, GGUF in-place):**

```bash
build-hip/bin/unbiased-strata --engine build-hip/bin/strata-poly \
  -m /models/Qwen3.6-35B-A3B-UD-Q3_K_M.gguf \
  --host 127.0.0.1 --port 8080 --alias qwen3.6-35b-a3b-ud-q3_k_m \
  -- --model /models/Qwen3.6-35B-A3B-UD-Q3_K_M.gguf --max-context 32768 \
     --expert-profile /models/expert-profile-q3km.txt --tail-skip 6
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
