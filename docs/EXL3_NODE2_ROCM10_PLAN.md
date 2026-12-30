# ExLlamaV3 on node2: ROCm reality, feasibility, and staged window plan (card `dc1438`)

Read-only assessment, 2026-12-30 (node3 worker `pi-exl3-rocm10`). No node2 GPU job, install,
upgrade, or live mutation was performed. Node2 inventory was read-only via
`~/house/jigs/node2-run.py --mode script --allow-loaded`; upstream source/metadata was read
from GitHub/PyPI/AMD indexes into node3 `/tmp`. Raw node2 inventory receipts:
`~/scratch/unbiased-halo/exl3-node2-rocm10-plan/inventory{2,3,4,5,6,7,8}.txt`.

## 0. Verdict

- **Node2 already has a usable ROCm 10 target, just not installed as the ROCm 10 pip SDK.**
  Live engines run on **TheRock 7.14.1** (`~/rocm/install`), not the system `/opt/rocm`
  (`6.2.0-66`) and not Ubuntu's split `hipcc 7.1.1`. Neither 6.2 nor 7.14 is the supported
  ExLlamaV3/PyTorch target.
- **ExLlamaV3 upstream requires ROCm 10.0+** (RDNA wave32, gfx10+; gfx1151 has explicit tuned
  kernels). Supported path on node2 is an **isolated pip ROCm 10.0.0 venv side-by-side** with
  `~/rocm/install` 7.14.1 and system ROCm 6.2: no system upgrade, no sudo, fully reversible by
  deleting the venv. This does **not** touch live `:8086`, llama-swap config, or prod binaries.
- **Do not upgrade the system ROCm / live stack.** It is unnecessary for EXL3 quantization
  and would put the running UnbiasedHalo stack at risk. Keep the isolated venv for EXL3
  experiments; any production-engine ROCm 10 migration remains separate (cf. `649067`).
- **Ordering:** run the queued **`757cb3`** gate first; then the bounded EXL3
  setup/quantization/score window. Prefetch software wheels/source and finish the LFM3 HF-dir
  prep on node3/CPU while `757cb3` runs so the GPU window stays ~30-45 min. Fall back to a
  node1 exclusive CUDA window only if the node2 ROCm 10 smoke fails.
- **G3 caveat found while reading upstream:** ExLlamaV3 v1.7.6 `Lfm3Config` reads `norm_eps`
  (not `rms_norm_eps`) and per-layer-type `rope_parameters` (not flat `rope_theta`), with
  tensor names `post_operator_norm` / `post_ffn_norm`. The bootstrap `exl3_probe.json`
  proposed config/map must be reconciled to upstream `Lfm3Config`/`Lfm3Model` keys before
  running `convert.py`; this is a node3 prep fix, not a ROCm issue.

## 1. Node2 ROCm reality (read-only inventory)

### 1.1 Hardware / system

- Host: `node2`, AMD Ryzen AI Max+ 395 with Radeon 8060S (`gfx1151`, also enumerates
  `gfx11-generic`); kernel `7.0.0-56-generic`; 32 logical CPUs; **121 GiB UMA**
  (`MemTotal ~127,098,404 kB`), `MemAvailable ~124,223,816 kB` (~118 GiB); `/proc/pressure/memory`
  `some avg10=0.00`.
- Disk: `/` and `/home` share `/dev/nvme0n1p2`, **454 GiB free** (74% used).
- OS: Ubuntu 26.04.1 LTS; Python `3.14.4` (`/usr/bin/python3`), pip 25.1.1, `python3 -m venv`
  works. `uv`/`uvx` exist in `~/.local/bin` (not on default PATH); managed CPython
  3.11.15/3.12.15/3.13.16 are under `~/.local/share/uv/python/`. No torch, transformers,
  safetensors, vllm, or exllamav3 in system/venv packages; pip cache is 17 GiB and contains
  no torch/ROCm wheels.

### 1.2 Three overlapping ROCm trees (critical distinction)

| Layer | Location / version | What it is | Used by |
|---|---|---|---|
| System apt ROCm | `/opt/rocm -> /opt/rocm-6.2.0`, `.info/version` `6.2.0-66`; `rocm-core 6.2.0`, `hip-dev/runtime 6.2`, `rocblas 4.2.0`, `hsa-rocr 1.14.0`; `libamdhip64.so.6`, `librocblas.so.4`, `libamd_comgr.so.2`; LLVM/clang 18 at `/opt/rocm/lib/llvm` | Old distro ROCm 6.2 install | Not used by live engines; not suitable for ExLlamaV3/PyTorch 2.13 |
| Ubuntu ROCm 7.1 packages | `/usr/bin/hipcc`, `/usr/bin/hipconfig` from `hipcc 7.1.1+dfsg-0ubuntu1`; `/usr/lib/llvm-21` clang 21.1.8; `/usr/lib/x86_64-linux-gnu/libamdhip64.so.7.1.52801`, `librocblas.so.5`, `libhipblas.so.3`, `libamd_comgr.so.3` | Split distro packaging of ROCm 7.1; `hipcc --version` reports `HIP version: 7.1.52801-9999`, Ubuntu clang 21.1.8 | Default PATH tools only; mixed ABI with `/opt/rocm` 6.2; not used by live engines |
| **TheRock 7.14.1 tarball** | `/home/ctmar/rocm/install` (8.3 GiB extracted from `/home/ctmar/rocm/therock-dist-linux-gfx1151-7.14.1.tar.gz`); `.info/version` `7.14.60850-0000000`; `bin/hipconfig --version` same; `libamdhip64.so.7.14.60850-0000000`; clang `23.0.0git` at `lib/llvm/bin`; includes hipBLAS/rocBLAS/hipBLASLt/MIOpen and `rocm_sysdeps` libs | Complete user-space ROCm 7.14.1 SDK used by the live stack | Live `:8086` engines via llama-swap env + binary RUNPATH |

`rocminfo` from both `/usr/bin` and `~/rocm/install/bin` sees `gfx1151` + `gfx11-generic`
(`Runtime Version 1.1/1.21`, HIP runtime ext `1.14/1.26`). `rocm-smi` reports driver
`7.0.0-56-generic`.

### 1.3 Live `:8086` / llama-swap / engine linkage

- `unbiased-strata.service` (system unit) is **active (running)** since 07:13 EST, Main PID
  **4881** `/home/ctmar/.local/bin/llama-swap -config /home/ctmar/.config/llama-swap/config.yaml
  -listen 10.42.0.2:8086 -watch-config`; currently ~15.2 GiB RSS, `:8086/running` =
  `{"running":[]}` (no model resident). Separate persistent `llama-server` nomic-embed on
  `:8087` (root, PID 5640) is unrelated and should be left alone.
- `/home/ctmar/.local/bin/unbiased-strata-launch` runs `llama-swap` in `swap` mode.
  `config.yaml` defines `${rocm_sdk}` = `/home/ctmar/rocm/install`, `${rocm_path}` =
  `/home/ctmar/rocm/install/bin:/home/ctmar/rocm/install/lib/llvm/bin:...`, `${rocm_ld}` =
  `/home/ctmar/rocm/install/lib:/home/ctmar/rocm/install/lib/rocm_sysdeps/lib:/home/ctmar/rocm/install/lib/llvm/lib`;
  every strata model entry exports `SDK`, `ROCM_PATH`, `HIP_PATH`, `HIP_PLATFORM=amd`, `PATH`,
  `LD_LIBRARY_PATH` with those values.
- Prod engine binaries (`/home/ctmar/engines/unbiased-halo/bin/strata`,
  `strata-q4*`, `strata-dsv41`, `strata-ik2`, `strata-poly`, `strata-hy4`, etc.) carry
  `RUNPATH = $ORIGIN:/home/ctmar/rocm/install/lib:/home/ctmar/rocm/install/lib/rocm_sysdeps/lib:/home/ctmar/rocm/install/lib/llvm/lib`.
  `readelf -d` NEEDED: `libhipblas.so.3`, `librocblas.so.5`, `libhipblaslt.so.1`,
  `libamdhip64.so.7`; `ldd` resolves **all** ROCm libraries to `/home/ctmar/rocm/install/...`
  (7.14.1), zero `not found`. `unbiased-strata` (frontend) has only libc/libstdc++ NEEDED, same
  RUNPATH.
- Therefore the live stack is hard-pinned to `~/rocm/install` 7.14.1 independently of
  `/opt/rocm` 6.2, `/usr` 7.1, and any future isolated venv.

### 1.4 What ExLlamaV3 / PyTorch need

- Upstream `turboderp-org/exllamav3` README: PyTorch **CUDA 12.4+ or ROCm 10.0+**; AMD
  supported on **RDNA gfx10+ wave32 only**, CDNA rejected (wave64); install via ROCm wheel
  `+rocm10.0` + PyTorch from AMD's pip index with a matching `device-gfx<arch>` package.
- ExLlamaV3 v1.7.6 `exllamav3/util/arch_list.py` enforces `warp_size == 32` and derives
  `PYTORCH_ROCM_ARCH` from visible gfx targets; `.github/workflows/build.yml` builds ROCm
  wheels only on **ROCm 10.0.0 + torch 2.13.0** for Python 3.12/3.13/3.14 with
  `PYTORCH_ROCM_ARCH=gfx10-1-generic;gfx10-3-generic;gfx11-generic;gfx12-generic`. Source
  includes an explicit tuned **gfx1151** WMMA table (532 shapes) and gfx1151-specific RDNA
  kernels.
- This is not the 6.2 or 7.14 line: neither provides a PyTorch 2.13 ROCm build matching local
  RPM/tarball SDKs on the upstream CI matrix.

## 2. ExLlamaV3 pinned-source / wheel feasibility

### 2.1 Pin recommendation

- **Pin: `turboderp-org/exllamav3` tag `v1.7.6`, commit
  `ae654789ee8e6d836c6f9ff9f9fec0200454c850`** (release 2026-12-25, MIT). Latest master after
  the tag is `a7c9ade2940f` (`Build: Fix ROCm dependencies`, 2026-12-25), a GitHub Actions
  workflow-only fix (pip vs uv on Windows) with no runtime code change; pinning the v1.7.6 tag
  commit is cleanest and matches the prebuilt wheels. PyPI latest is generic `1.7.5` with no
  prebuilt extension; use the GitHub v1.7.6 release wheel or source tag, not PyPI 1.7.5.
- Upstream architecture support check: `exllamav3/architecture/lfm3.py` exists
  (`Lfm3Config.arch_string = "Lfm3ForCausalLM"`, `Lfm3Model`); tests
  `tests/parity/test_lfm3_parity.py` exist. Note config keys read by upstream:
  `hidden_size`, `num_attention_heads`, `num_key_value_heads`, `head_dim`,
  `intermediate_size`, `num_hidden_layers`, `norm_eps` (required, no default),
  `conv_L_cache` (default 3, LFM3 needs 7), `conv_bias` (false), `hidden_act` (`silu`),
  `tie_word_embeddings`, `layer_types` (`full_attention|sliding_attention|conv`; conv maps to
  short conv), `sliding_window`, `use_sandwich_norm` (default true), nested
  `rope_parameters` per layer type (full vs sliding), and sandwich-norm tensor keys
  `post_operator_norm` / `post_ffn_norm`. Reconcile the bootstrap probe's proposed
  `config.json` / tensor map against these before conversion.

### 2.2 Available wheels / target versions (live indexes, 2026-12-30)

- **ExLlamaV3 v1.7.6 release wheels** include:
  - `exllamav3-1.7.6+rocm10.0.torch2.13.0-cp312-cp312-linux_x86_64.whl`
  - `exllamav3-1.7.6+rocm10.0.torch2.13.0-cp313-cp313-linux_x86_64.whl`
  - `exllamav3-1.7.6+rocm10.0.torch2.13.0-cp314-cp314-linux_x86_64.whl` (~99.7 MB)
  - cp314 matches node2 system Python 3.14.4 (cp312/cp313 usable with existing uv-managed
    CPython trees). All are on the GitHub release page for tag v1.7.6.
- **PyTorch ROCm 10 wheels** (AMD pip index `https://stable.repo.amd.com/rocm/pytorch/whl-next/`):
  - `torch-2.13.0+rocm10.0.0-cp314-cp314-linux_x86_64.whl` (~203 MB; cp310-cp314 present)
  - matching **gfx1151 device package**:
    `amd_torch_device_gfx1151-2.13.0+rocm10.0.0-cp314-cp314-linux_x86_64.whl` (~50 MB;
    cp310-cp314 present). The device extra is required — without it torch installs but cannot
    run on gfx1151.
  - Newer AMD index has torch 2.13.0+rocm10.1.0 / 10.2.0 and 2.14/2.15, but ExLlamaV3 v1.7.6
    wheel is tagged `torch2.13.0` + `rocm10.0`; do **not** mix.
- **ROCm 10.0.0 pip SDK** (`https://stable.repo.amd.com/rocm/core/whl-next/`):
  `rocm-sdk-core-10.0.0` (~415 MB), `rocm-sdk-devel-10.0.0` (~598 MB),
  `rocm-sdk-libraries-10.0.0` (~143 MB), `rocm-sdk-device-gfx1151-10.0.0` (~174 MB),
  `rocm-bootstrap` 0.3.0. Total core wheel set ~1.3 GB compressed; with torch/device/exl3
  ~1.7 GB compressed, expect ~5-8 GB extracted; add ~5 GB LFM3 scratch/output.
- Official `download.pytorch.org/whl` also has `torch-2.13.0+rocm7.1-cp313/cp314` (and
  2.15.0+rocm10.0, etc.), but there is no `rocm7.14` index. This is the only realistic
  non-ROCm10 path, discussed below.

### 2.3 Can source build work against node2's existing ROCm 6.2 / 7.14.1?

- **Against system ROCm 6.2 (`/opt/rocm-6.2.0`): NO / not worth attempting.**
  - Upstream requires ROCm 10.0+; wheels and CI target ROCm 10.0.0.
  - PyTorch 2.13 has no `rocm6.2` wheels (only rocm7.1 / rocm10.x on the public indexes);
    system 6.2 libs are SONAME-major `.6` / `librocblas.so.4` / `libamd_comgr.so.2`, while
    torch/ExLlamaV3 expect the 7+/10 line (`.7` / `librocblas.so.5` / `libamd_comgr.so.3`).
  - The host's "system HIP" is already split: `/opt/rocm` 6.2 path vs Ubuntu `/usr/bin/hipcc`
    7.1.1 + clang 21 vs TheRock 7.14.1. A source build pinned to 6.2 would fail dependency/link
    resolution or run mixed ABI, and miss gfx1151 tuned kernels/hipBLASLt expected by
    ExLlamaV3.
- **Against TheRock 7.14.1 (`~/rocm/install`) + source build: UNSUPPORTED / not recommended.**
  - 7.14.1 has clang 23 and gfx1151 support, and `ROCM_HOME=~/rocm/install` could in principle
    compile the extension against it with official `torch==2.13.0+rocm7.1` (cp313/cp314
    exist), but torch's ROCm 7.1 wheel bundles its own ROCm 7.1 runtime/headers while the
    explicit SDK is 7.14.1; `use_rocm_sdk_devel()` deliberately defers to explicit
    `ROCM_HOME`/`ROCM_PATH`, creating a torch-runtime (7.1) vs compiler/lib (7.14.1) split.
  - Upstream CI does not test ROCm 7.x at all; the prebuilt wheel cannot be used with
    torch+rocm7.1 because its `torch2.13.0` / `rocm10.0` metadata must match. Debugging a
    one-off 7.14 build risks time and subtle hipBLASLt/kernel mismatches to save a ~1.5 GB
    isolated pip install. The 7.14.1 tree must remain the untouched live-engine runtime.
- **Conclusion: use the supported isolated ROCm 10.0.0 pip venv.** This is side-by-side and
  reversible; it does not replace or modify 7.14.1 or `/opt/rocm`.

### 2.4 ROCm 10 install assessment (risk, reversibility, impact, disk/RAM, rollback)

- **Install shape:** create an isolated venv on node2 (e.g. `/home/ctmar/venvs/exl3-rocm10`,
  or under `~/scratch/unbiased-halo/exl3-...`; keep outside repo/worktree). Use Python 3.14.4
  (or uv-managed 3.13.16/3.12.15). `pip install` with the two AMD indexes:
  `rocm-bootstrap` → detect gfx1151 → `torch[device-gfx1151]==2.13.0+rocm10.0.0`,
  `rocm[libraries,devel]==10.0.0` (or exact core packages), then the ExLlamaV3 v1.7.6
  `+rocm10.0.torch2.13.0-cp314` wheel (or source tag v1.7.6 `--no-build-isolation` if compiling
  against the pip SDK; `python -m rocm_sdk init` as upstream documents). Pin exact package
  versions and wheel sha256 in the window receipt. Use a clean shell (do not export
  `LD_LIBRARY_PATH`/`ROCM_PATH` to `~/rocm/install`), so the venv uses only its own pip ROCm
  SDK.
- **Does ROCm 10 unblock EXL3 GPU quantization on node2?** Yes on paper: matching wheel +
  torch 2.13 + device-gfx1151 + pip ROCm 10.0.0 is the exact upstream-supported matrix.
  Must still pass a pre-quantization smoke: `python -c "import torch; print(torch.__version__,
  torch.version.hip, torch.cuda.is_available(), torch.cuda.get_device_name(0),
  torch.cuda.get_device_properties(0).gcnArchName)"` showing `+rocm10.0.0`, HIP,
  `gfx1151`; `import exllamav3` with prebuilt extension; one tiny GPU tensor/matmul before
  running `convert.py`. If the smoke fails, abort node2 path and fall back to node1.
- **Risk vs system upgrade:** **isolated venv far lower risk**. No sudo, no apt, no
  `/opt/rocm` alternative changes, no `~/rocm/install` changes, no llama-swap config edits.
  Main risk is UMA/GPU contention during execution, controlled by window gating below; plus
  possible pip wheel/driver incompatibility caught by the smoke.
- **Reversibility / rollback:** `rm -rf` the venv and scratch output; nothing system-wide to
  undo. If a smoke fails mid-install, delete the venv; live stack unchanged.
- **Impact on live `:8086` / llama-swap / prod engines:** none at rest. They keep RUNPATH and
  config pointing at `/home/ctmar/rocm/install` 7.14.1. During the quantization window, the
  GPU/UMA is shared, so `:8086` must not co-schedule GPU inference or auto-reload QFN; use
  the exclusive-window gate below (drain/pause/hard-stop then guaranteed restore). The
  persistent nomic-embed `:8087` (small) is separate; record it but do not kill it.
- **Disk / RAM:** 454 GiB free is ample for ~5-8 GiB venv + ~5 GiB LFM3 HF/quant/score
  scratch (~10-15 GiB total). RAM: 121 GiB UMA; LFM3-2B BF16 ref (~3.5 GB weights) + EXL3
  4.0 bpw (~1.2 GB) fit easily; quantization transient memory is a few GiB, and the node2
  exclusive gate requires ≥80-100 GiB MemAvailable before launch.
- **Long-term preference:** keep this as an isolated **EXL3 workbench venv**, not a system
  upgrade. If a future card wants ROCm 10 for production UH engines, do it as a separate
  staged canary (existing card `649067` ROCm 10.2 prefix canary or an equivalent rebuild/ABBA);
  the live stack's 7.14.1 stays the validated runtime until then.

## 3. Staged node2 window / deconfliction plan

### 3.1 Current state and ordering

- `4926cb` bounded gate is **complete/inconclusive** (2026-12-30 17:08 EST): exactness
  bit-identical PASS, refill path inactive under live arm flags, Gate B not run; node2 clean,
  no prod mutation. As of 22:10 UTC `:8086/running` is `{"running":[]}`, service active with
  llama-swap PID 4881 idle, MemAvailable ~118 GiB, PSI 0, no gate/worker processes running.
- `757cb3` (`acab6e010`) is staged in review with PREREG-node2 (`~/scratch/unbiased-halo/
  757cb3-exact-host-ccd-prep/PREREG-node2.md`): isolated base+new HIP builds (~20-40 min,
  CPU-heavy) + bitwise parity/affinity checks (~10 min) + 4-round ABBA (~20-40 min) = ~50-90
  min window.
- **Recommendation: keep `757cb3` ahead of the EXL3 window.** It is already reviewed/staged
  and queued for the node2 slot; inserting EXL3 ahead would invert the queue and leave a
  reviewed exact-equivalent gate idle. Do not interleave or co-schedule the two.
- **Free parallel prep during `757cb3` (no node2 collision):** on node3, pin/download the
  ExLlamaV3 v1.7.6 source/wheel and AMD wheel metadata (software only, G1), reconcile the
  LFM3 HF `config.json`/tensor map/tokenizer against upstream `Lfm3Config`, and build the
  lossless BF16 HF directory + frozen ruler (`data/quant_quality/v1_lfm3/set.ids.json`)
  staging area if not already done. Stage/ship it to node2 scratch only when ready for the
  window; neither step touches node2 GPU/UMA.

### 3.2 EXL3 window (after `757cb3` completes/tears down)

1. **Pre-window checks (node3/orchestrator, read-only):** verify `757cb3` finished, no
   `node2-run`/build/bench processes, `:8086/running` empty, MemAvailable ≥80 GiB, PSI avg10
   ≤2, port free (use e.g. 18092), disk free, record live `config.yaml` and prod binary
   sha256s (`strata-q4*`, `unbiased-strata`), and verify venv/pip/rocm10 wheel availability.
2. **Serialization:** this is a GPU/UMA quantization + scoring workload, so run it in a
   **single exclusive node2 window**:
   - Preferred command shape on node2:
     `python3 ~/house/jigs/node2-exclusive-window.py run --tag exl3-lfm3 --ports 18092
      --min-mem-gib 80 --timeout-s 2700 -- bash <prebaked-driver.sh>`
     The window drains active slots, pauses `lane:node2`, hard-stops
     `unbiased-strata.service` (`:8086`), verifies UMA/ports, then runs the driver, and in
     `finally` reaps and restarts `:8086` + resumes lane. Every node2 command inside the
     driver should be wrapped with
     `python3 ~/house/jigs/node2-run.py --mode bench --allow-loaded --min-avail-gib 80
      --max-jobs 4 --timeout <N> -- ...` (the `--allow-loaded` override is required only
     because the exclusive window intentionally hard-stopped `:8086`; keep the wrapper's
     scope/cgroup/job caps). If the orchestrator instead approves a bounded
     `node2-run.py --mode bench --require-unloaded` slot without stopping `:8086`, that is
     only safe if no client traffic can auto-reload `:8086` during the run; otherwise use the
     exclusive-window hard stop. **Default recommendation: exclusive-window hard stop** so
     `:8086` cannot reload QFN beside the quantizer.
   - Inside the driver: create/verify venv (or pre-create in CPU-only step before GPU
     window), install pinned wheels if not pre-staged, run ROCm10 smoke, build/verify HF ref
     lossless bytes, run `convert.py` K=4 (4.0 bpw primary) then optional K=3 (3.0 bpw
     ladder), run frozen 5x1000-token ruler scoring vs BF16 ref and record G0/P0/P1 metrics.
     Write receipts under `~/scratch/unbiased-halo/exl3-...` and copy back to node3 scratch.
3. **Guards / abort rules:** node2-run `--min-avail-gib 80` (window `--min-mem-gib 80`, or
   100 if the orchestrator prefers); abort immediately on `/proc/pressure/memory` avg10 >5,
   MemAvailable collapsing, SSH/system stall, swap thrash, or OOM risk; abort on ROCm smoke
   failure; no co-schedule with `:8086` inference or any other worker bench/build; keep
   `--max-jobs 4`; do not mutate prod config/binaries; leave `:8087` nomic-embed alone.
4. **Post-window checks:** `:8086` service active and `/running` health/ready verified by
   the window teardown; prod config/binary sha256s unchanged; port free, no stray processes;
   record MemAvailable/PSI before/after; clean node2 scratch leftovers per agent-dir rules.
5. **Timing estimate:** if wheels/HF ref are pre-staged on node2 before the window, GPU+score
   window ~25-40 min (venv verify/smoke ~5 min + HF byte check ~1-2 min + K=4 quant ~2-5 min
   + optional K=3 ~2-5 min + 5k-position reference/EXL3 scoring ~10-20 min), within a ~45
   min cap; allow 45-60 min if pip install happens inside the window (~1.7 GB download).
6. **Ordering rationale / keep gates moving:** `757cb3` runs first; once it tears down and
   its gate verdict is posted, dispatch EXL3 immediately in the same lane without waiting
   for unrelated work. If `757cb3` is blocked by a non-resource issue, do not idle node2 —
   surface that blocker and let the orchestrator explicitly authorize advancing the EXL3
   window.

### 3.3 Fallback: node1 exclusive window only if node2 genuinely cannot do it

- Trigger fallback only if the node2 ROCm 10 pip smoke fails (driver/runtime incompatibility,
  extension import failure, or GPU unavailable) or node2 is unavailable for an extended
  period. Then use node1's RTX 4060 8 GiB / 14 GiB host RAM **only** inside an approved
  `node1-exclusive-window.py` window with Hermes unloaded and RAM capped (current node1 RAM
  and VRAM are mostly consumed by Hermes; do not run beside it). LFM3 4bpw (~1.2 GB) fits
  8 GiB VRAM; BF16 reference scoring (~3.5 GB weights) is tight but feasible if Hermes is
  fully unloaded; keep bounded settings and abort on memory pressure. Node1 has no torch/
  exllamav3 either, so it would need its own isolated CUDA venv and a cp313/cp314 CUDA wheel
  match (`exllamav3` release CUDA wheels; verify cp314 availability before choosing Python).
  Node1 is strictly a fallback, not the primary host.

## 4. Receipts and handoff

- Read-only node2 inventory receipts: `~/scratch/unbiased-halo/exl3-node2-rocm10-plan/
  inventory{2,3,4,5,6,7,8}.txt` (all commands read-only; no node2 installs/mutation).
- Upstream metadata read on node3: ExLlamaV3 GitHub tags/releases/CI/workflow
  (`v1.7.6` @ `ae654789ee8e`, post-tag `a7c9ade2940f` workflow-only), `pyproject.toml`,
  `setup.py`, `util/cuda_flags.py`, `util/arch_list.py`, `architecture/lfm3.py`,
  `doc/convert.md`; PyPI `exllamav3` metadata; AMD `whl-next` index listings; PyTorch ROCm
  index listings.
- No merge, no card-done, no node2 mutation. Card `dc1438` handed to review with OOB to
  `w2:pQS` and taskq note/state.

## 5. W1 pre-stage: node3 wheelhouse + offline isolated-venv bundle (2026-12-30 17:30 EST)

Follow-up to `dc1438`: staged the complete Python 3.14 cp314 / gfx1151 tooling on
node3 scratch while W0 (`757cb3`) runs on node2. **No node2 contact, no model-weight
downloads, no system Python/ROCm installs.** Coordinator reports W0 pre-installed the
isolated venv on node2 from this wheelhouse `requirements.lock` (53 packages) at
`/home/ctmar/venvs/exl3-rocm10` (`VENV_INSTALL_OK`); W1 therefore needs only the
fail-closed verify/smoke recipe below, **not** a reinstall/overwrite of that venv.

### 5.1 Staged artifacts (node3 scratch; sync the same paths to node2 for W1)

| Path (under `~/scratch/unbiased-halo/exl3-node2-rocm10-plan/`) | Size / contents |
|---|---|
| `wheelhouse/` | **2,181,775,118 bytes** = **53 wheels** + `rocm-10.0.0.tar.gz` meta sdist (54 payload files) + `SHA256SUMS` (now covers `requirements.lock`, 55 entries) + `requirements.lock` (sha256 `c764b7e6e853ac6d1b3ec53fd74e3a2c3c4b1a6c79199c39e78cf0c325f5e07b`) |
| `source/exllamav3-v1.7.6.tar.gz` | 10,191,707 B pinned ExLlamaV3 source tag v1.7.6 (`ae654789ee8e...`), sha256 `395e488959e2926fb2d4f3a5be61ed6bcb21c38bdaa7163623475cb080b92d0c`; `source/SHA256SUMS` |
| `MANIFEST.tsv` / `MANIFEST.json` | every payload filename, normalized package/version, byte size, sha256, exact URL (55 entries incl. source); locally built rocm wheel row now uses the real source sdist URL + `note` (sha256 `a50fb0762873fd43d82c81a7555461999d01bcfbc0fa81943b7a979377e3ece8`) |
| `scripts/install_exl3_rocm10_venv.sh` | idempotent offline venv installer + rollback; verifies `SHA256SUMS`, compares wheelhouse lock to committed lock, rejects `PYTHONHOME`/`PYTHONPATH`, guards :8086 (sha256 `d757c311b7fc4a767f3f4ddf553df7211957c79164549bb9f765d129f34b46fa`) |
| `scripts/verify_exl3_env.py` | fail-closed import/device smoke; exact ROCm version match, `PYTHONHOME`/`PYTHONPATH`/foreign-ROCm rejection, `--check-8086`, `--selftest` negctl (sha256 `fdb9af4bad0478a96b3210e79e42130a6ba7ab544ebed4cfd922cfb3980506a3`) |
| `scripts/run_exl3_w1.sh` | **actual W1 node2 exclusive-window driver**, all 9 phases wrapped in `node2-run.py` + `gpu_gate.py --gate exl3-m1`; supports `--dry-run` (sha256 `e4f8eee1047606cf68898461590845c4163fa8e8aa56156a3527b6d0023fcb6e`) |
| `scripts/exl3_rocm10_requirements.lock` | 53 exact pins, identical to `wheelhouse/requirements.lock` |
| `.venv-selftest/` | node3 scratch selftest venv (8.7 GiB extracted; can be deleted after W1) |

Key pinned payloads / SHA256 (full list in `MANIFEST.tsv`):

| Package / file | Bytes | SHA256 |
|---|---:|---|
| `torch-2.13.0+rocm10.0.0-cp314-cp314-linux_x86_64.whl` | 202,641,679 | `e1f00f488314b0df571afa46bdf6d0a7537b21776e8e5b0d71ef750299d9eb65` |
| `amd_torch_device_gfx1151-2.13.0+rocm10.0.0-cp314-cp314-linux_x86_64.whl` | 50,080,892 | `40992103421690e58bf3f0da04fc49b20358a423f2fed77aaff7e459a1cbc68e` |
| `triton-3.8.0+git4cff872c.rocm10.0.0-cp314-cp314-linux_x86_64.whl` | 427,336,698 | `48accc1ac1a4e15f0b6c4af73dc548aaea626f3f9751ab1d727979d7c1e53832` |
| `rocm_sdk_core-10.0.0-py3-none-linux_x86_64.whl` | 414,668,671 | `3bf4a72d11aa2a4ee1e90572c73630f937d38c1b7af4dda45b483b54655138a7` |
| `rocm_sdk_libraries-10.0.0-py3-none-linux_x86_64.whl` | 143,349,785 | `bbe83a550cb8ceeb306abf6d57df6617857a1b19384549526db2ec81a4374e57` |
| `rocm_sdk_devel-10.0.0-py3-none-linux_x86_64.whl` | 597,982,714 | `867f06bfe06fc26cfbcd5c30cc9ba88d8b4de86345c3295a3885bfd963346086` |
| `rocm_sdk_device_gfx1151-10.0.0-py3-none-linux_x86_64.whl` | 173,730,308 | `ec705df531e523777a5cd47b2dfadb2272935927c46c122effb11fcdcedb73d0` |
| `rocm-10.0.0-py3-none-any.whl` (built from AMD sdist `rocm-10.0.0.tar.gz` sha `65b59822...`) | 29,168 | `8aadb828d0c150b798d51babf8ab7452d2c92139dc48be433945ee65663f95f3` |
| `rocm_bootstrap-0.3.0-py3-none-any.whl` | 30,532 | `62d0160ecdd86f7132dbab9aec257cb2c96327df2592b0633aa6bb56399cc095` |
| `exllamav3-1.7.6+rocm10.0.torch2.13.0-cp314-cp314-linux_x86_64.whl` | 99,723,495 | `f90236d7660665f868fab69a5c029cc4aa70ceaffbb608a13253cdaa24380d9f` |
| `transformers-5.27.1-py3-none-any.whl` | 14,024,846 | `fa82934c056b7cbec8f5db14b2a9ed6ea80ca9e61594f35e434ce208ed5f3ca8` |
| `exllamav3-v1.7.6.tar.gz` (source) | 10,191,707 | `395e488959e2926fb2d4f3a5be61ed6bcb21c38bdaa7163623475cb080b92d0c` |

Dependency closure also includes `tokenizers 0.23.3`, `safetensors 0.8.0`, `numpy 2.6.0`,
`llguidance 1.11.0`, `marisa-trie 1.4.2`, `pydantic 2.14.4`, `rich 15.0.0`, `ninja 1.13.2`,
`pillow 13.0.0`, `pyyaml 6.0.5`, `sympy 1.14.0`, `networkx 3.7`, `setuptools 84.2.1`, and
`transformers` transitives. `peft` is not in ExLlamaV3 v1.7.6's `pyproject.toml` or conversion
guide and is intentionally omitted; LFM3 conversion needs only the HF dir (`config.json`,
`tokenizer.json`, `.safetensors`), which the existing bootstrap ruler/GGUF-derived prep supplies.
All 53 wheels are cp314/abi3/Python-3 for Linux x86_64 (no source builds needed for normal
install). Exact URLs are in `MANIFEST.tsv`.

### 5.2 Node3 selftest result (offline install validated)

- Offline install into scratch `~/scratch/unbiased-halo/exl3-node2-rocm10-plan/.venv-selftest`
  using `python3.14 -m venv` + `pip install --no-index --find-links wheelhouse -r requirements.lock`:
  **RC=0, 53 packages installed**, extracted size 8.7 GiB, log `logs/offline-install-selftest.log`.
  This exercises the exact wheelhouse/requirements.lock used for the node2 pre-install.
- `torch 2.13.0+rocm10.0.0`, `torch.version.rocm 10.0.0`, `torch.version.hip 7.15.26333`,
  `torch.version.cuda None`, `torch.cuda.is_available() True` on node3 (node3 exposes an AMD
  Vega 10 iGPU as device 0).
- ExLlamaV3 import on node3 **fails closed** because node3's visible device is
  `gfx902:xnack-` (wave64) and `exllamav3/util/arch_list.py` rejects non-wave32 devices — expected
  and desired on node3. With `HIP_VISIBLE_DEVICES=""`, `exllamav3 1.7.6` imports and
  `exllamav3.ext.is_precompiled_extension_available()` is **True**; `tokenizers 0.23.3`,
  `safetensors 0.8.0`, `transformers 5.27.1`, `numpy 2.6.0` import OK.
- `scripts/verify_exl3_env.py` sanity-checked on node3 with no GPU: emits structured JSON and
  exits 1 on `cuda_available=false` (fail-closed). On node2 gfx1151 wave32 all checks should pass.
- `scripts/install_exl3_rocm10_venv.sh`: `bash -n` clean; checksum validation (lock covered in
  `wheelhouse/SHA256SUMS`), committed-lock comparison, `PYTHONHOME`/`:8086` guards and fail-closed
  non-managed-directory refusal tested on node3. Normal W1 does **not** need to run this script
  because the coordinator already pre-installed `/home/ctmar/venvs/exl3-rocm10`; use it only for
  a fresh rebuild after moving/removing that venv (`--replace` handles only managed by this script).
- `scripts/verify_exl3_env.py --selftest`: PASS; exact ROCm match negctl rejects `10.1.0`, `10.2.0`,
  `10.0`, `10.0.0+local`, `None` while accepting `10.0.0`; rejects `PYTHONHOME`, `PYTHONPATH`, and
  foreign `LD_LIBRARY_PATH`/`ROCM_PATH`/`HIP_PATH` (log `logs/verify-selftest-negctl.txt`).
- `scripts/run_exl3_w1.sh`: `bash -n` PASS; `--dry-run` produces all 9 phases in order:
  `install-smoke, preflight, quant-k4, quant-k3-optional, score-ref, score-exl3-4, score-exl3-3,
  score-reload, gate` (`logs/w1-driver-dryrun.txt`).

### 5.3 Exact W1 command sequence (node2, after W0/757cb3 finishes)

**Canonical W1 driver:** `scripts/run_exl3_w1.sh` (sha256
`e4f8eee1047606cf68898461590845c4163fa8e8aa56156a3527b6d0023fcb6e`), synced on node2 to
`/home/ctmar/scratch/unbiased-halo/exl3-node2-rocm10-plan/scripts/run_exl3_w1.sh`. It is
self-contained (configurable `EXL3_*` env vars) and invokes the staged pipeline tools under
`/home/ctmar/scratch/unbiased-halo/270c54-exl3-quant/code/tools/` with the staged HF/GGUF/ruler
paths. An already-staged equivalent driver also exists at
`/home/ctmar/scratch/unbiased-halo/270c54-exl3-quant/exl3_node2_driver.sh` (sha256
`7b2ba0487278450bc19bcec8da416b2028bea593ffdfd547e0d8e258326fc1be`; same 9 phases/gpu_gate
wiring). Run **only** after `757cb3` tears down and orchestrator/manager GO; **do not run during
W0**. Do not reinstall/overwrite `/home/ctmar/venvs/exl3-rocm10`.

1. **Node3 dry-run check (no node2 contact):**

   ```bash
   cd /home/ctmar/work/wt/unbiased-halo/exl3-node2-rocm10-plan
   bash -n scripts/run_exl3_w1.sh
   bash scripts/run_exl3_w1.sh --dry-run
   ```

   Must print exactly 9 `DRY-RUN phase=...` lines and `DRY-RUN OK`:
   `install-smoke`, `preflight`, `quant-k4`, `quant-k3-optional`, `score-ref`,
   `score-exl3-4`, `score-exl3-3`, `score-reload`, `gate`. Every phase command has the shape:

   ```
   python3 /home/ctmar/house/jigs/node2-run.py --mode bench --allow-loaded \
     --min-avail-gib 80 --max-jobs 4 --timeout 900 -- \
     python3 /home/ctmar/house/jigs/gpu_gate.py --gate exl3-m1 --phase <phase> \
       --out /home/ctmar/scratch/house/node2-gpu-gates -- \
     env -u LD_LIBRARY_PATH -u ROCM_PATH -u ROCM_HOME -u HIP_PATH -u HIP_PLATFORM \
         -u PYTHONPATH -u PYTHONHOME <phase command...>
   ```

2. **Preflight sync check (node3 -> node2 scratch, small scripts only; no live/venv changes):**

   ```bash
   ssh node2 'ls -l /home/ctmar/venvs/exl3-rocm10/bin/python \
     /home/ctmar/scratch/unbiased-halo/270c54-exl3-quant/exl3_node2_driver.sh \
     /home/ctmar/scratch/unbiased-halo/exl3-node2-rocm10-plan/scripts/verify_exl3_env.py \
     /home/ctmar/scratch/unbiased-halo/exl3-node2-rocm10-plan/scripts/run_exl3_w1.sh'
   ```

   Confirm node2 staged driver/verify sha256 match the hashes above (sync committed
   `scripts/run_exl3_w1.sh`, `scripts/verify_exl3_env.py`,
   `scripts/install_exl3_rocm10_venv.sh`, `scripts/exl3_rocm10_requirements.lock` to
   `/home/ctmar/scratch/unbiased-halo/exl3-node2-rocm10-plan/scripts/` before W1).

3. **Fire the exclusive window (outer `timeout` on ssh; window hard-stops :8086, pauses
   `lane:node2`, requires MemAvailable >=80 GiB, reaps and restores :8086 + lane in finally):**

   ```bash
   # from node3:
   ssh node2 'timeout --kill-after=5 3000 python3 /home/ctmar/house/jigs/node2-exclusive-window.py run --tag exl3-lfm3 --ports 18092 --min-mem-gib 80 --timeout-s 2700 -- bash /home/ctmar/scratch/unbiased-halo/exl3-node2-rocm10-plan/scripts/run_exl3_w1.sh'

   # equivalent local-on-node2 form:
   python3 ~/house/jigs/node2-exclusive-window.py run --tag exl3-lfm3 --ports 18092 \
     --min-mem-gib 80 --timeout-s 2700 -- \
     bash /home/ctmar/scratch/unbiased-halo/exl3-node2-rocm10-plan/scripts/run_exl3_w1.sh
   ```

   Driver phases (all wrapped by `node2-run.py --mode bench --allow-loaded --min-avail-gib 80
   --max-jobs 4 --timeout 900 -- gpu_gate.py --gate exl3-m1 --phase <phase> --out
   /home/ctmar/scratch/house/node2-gpu-gates -- ...`):
   - `install-smoke` — fail-closed isolated ROCm10 venv smoke (`verify_exl3_env.py
     --expected-gfx gfx1151 --expected-torch 2.13.0+rocm10.0.0 --expected-rocm 10.0.0
     --check-8086 --json-out .../W1_VERIFY_SMOKE.json`). Standalone equivalent if needed:
     ```bash
     python3 ~/house/jigs/node2-run.py --mode bench --allow-loaded --min-avail-gib 80 \
       --max-jobs 4 --timeout 300 -- \
       python3 ~/house/jigs/gpu_gate.py --gate exl3-m1 --phase install-smoke \
         --out /home/ctmar/scratch/house/node2-gpu-gates -- \
       env -u LD_LIBRARY_PATH -u ROCM_PATH -u ROCM_HOME -u HIP_PATH -u HIP_PLATFORM \
           -u PYTHONPATH -u PYTHONHOME \
       /home/ctmar/venvs/exl3-rocm10/bin/python \
       /home/ctmar/scratch/unbiased-halo/exl3-node2-rocm10-plan/scripts/verify_exl3_env.py \
       --expected-gfx gfx1151 --expected-torch 2.13.0+rocm10.0.0 --expected-rocm 10.0.0 \
       --check-8086 --json-out /home/ctmar/scratch/unbiased-halo/exl3-node2-rocm10-plan/W1_VERIFY_SMOKE.json
     ```
     PASS requires rc=0, `"ok": true`, gfx1151 wave32, precompiled exllamav3 ext, and no
     running `:8086` job.
   - `preflight` — G0/G0b/G0c receipts, pinned venv smoke, host guards (MemAvailable >=80 GiB,
     PSI avg10 <=5, disk >=15 GiB).
   - `quant-k4` — 4.0 bpw primary (K=4, mul1, head_bits=6, embed_bits=16).
   - `quant-k3-optional` — 3.0 bpw ladder (K=3, same flags; `EXL3_WITH_LADDER=0` to skip both
     3bpw phases).
   - `score-ref` — frozen ruler BF16 HF reference + greedy prompts.
   - `score-exl3-4` — frozen ruler `exl3_4` + greedy prompts.
   - `score-exl3-3` — frozen ruler `exl3_3` descriptive (ladder).
   - `score-reload` — `exl3_4` reload probe subset (100 positions/segment).
   - `gate` — G0/G0b/G0c/P0/P1 + descriptive ladder/greedy; writes `receipts/gate.json`;
     exits nonzero on failure.

4. **GPU gate report step (after window teardown/restore):**

   Per-phase JSON/JSONL live in `/home/ctmar/scratch/house/node2-gpu-gates/` on node2
   (`exl3-m1--<phase>.json`/`.jsonl`). After the window, run the read-only report and save the
   table (on node2 via `node2-run.py --mode script --allow-loaded --min-avail-gib 2 --max-jobs 4
   --timeout 60 -- python3 ~/house/jigs/gpu_gate.py --report /home/ctmar/scratch/house/node2-gpu-gates`
   or copy the JSONs to node3 and run the same jig there):

   ```bash
   python3 ~/house/jigs/gpu_gate.py --report /home/ctmar/scratch/house/node2-gpu-gates \
     | tee /home/ctmar/scratch/unbiased-halo/exl3-node2-rocm10-plan/receipts/gpu_gate_report.md
   ```

   Report per phase: wall, GPU busy mean/median/p90/max, active ratio, VRAM/GTT max, MemAvail
   min, PSI max, exit code, LOW_GPU flags. Record the table in the results report with the gate
   JSON and node2 clean/sha receipts. Do not edit deploy/node2-gpu-window-ledger.yaml or taskq;
   manager/coordinator updates ledger.

5. **Post-window:** confirm `:8086` service active/health and `/running` ready, prod config and
   binary sha256s unchanged, lane resumed, no stray procs/port 18092 free; copy `receipts/` and
   `scores/` back to node3 scratch. Any nonzero exit in a phase aborts fail-closed
   (settle/restore by window teardown); do not overwrite the venv unless rebuild is explicitly
   chosen, and fall back to node1 exclusive CUDA window only if node2 smoke genuinely fails.

### 5.4 Coordination note (pi-node3-hipcc)

No conflict: this prep only wrote node3 scratch (`wheelhouse/`, `source/`, `.venv-selftest/`,
`scripts/`, `MANIFEST*`) and repo scripts/docs; it did not modify node3 `/opt/rocm`, `/usr`,
devkit, or system Python, and did not contact node2. `verify_exl3_env.py` explicitly unsets
`LD_LIBRARY_PATH`/`ROCM_PATH`/`ROCM_HOME`/`HIP_PATH`/`HIP_PLATFORM` and fails closed if they
point at node2's TheRock 7.14.1 or system ROCm, so the isolated pip ROCm 10.0.0 venv never
mixes with the live engine stack.

### 5.5 Review rework (9c8679538 -> current branch HEAD)

- **P1 fixed:** committed actual W1 driver `scripts/run_exl3_w1.sh` (all 9 phases, preflight,
  quant-k4/k3-optional, score-ref/exl3-4/exl3-3/reload, gate), with `bash -n` and `--dry-run`
  evidence; docs now point to the exact staged driver paths/sha256 and sync list.
- **P2 fixed:** every driver phase (including `install-smoke`) runs under
  `node2-run.py --mode bench --allow-loaded --min-avail-gib 80 --max-jobs 4 --timeout 900 --
  gpu_gate.py --gate exl3-m1 --phase <phase> --out ~/scratch/house/node2-gpu-gates -- ...`;
  report step documented (`gpu_gate.py --report`).
- **P2 fixed:** `verify_exl3_env.py` now requires exact `torch.version.rocm == --expected-rocm`
  (10.1.0/10.2.0/10.0/10.0.0+local/None fail; `--selftest` negctl passes).
- **P3 fixed:** `wheelhouse/SHA256SUMS` now covers `requirements.lock`; installer compares
  wheelhouse lock against committed `scripts/exl3_rocm10_requirements.lock`; manifest rocm-wheel
  row uses the real AMD sdist URL + `note`; verify/installer check/reject `PYTHONHOME`; verify
  adds optional `--check-8086` collision guard passed by the W1 driver.
