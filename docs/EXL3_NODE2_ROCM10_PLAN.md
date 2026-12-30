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
