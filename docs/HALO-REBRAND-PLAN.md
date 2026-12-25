# UnbiasedHalo Naming Unification Plan (`unbiased-strata` -> `unbiased-halo`)

> **Task:** `[halo-rebrand-audit]` (read-only architecture & fleet inventory)  
> **Date:** 2026-12-18 (EST)  
> **Baseline:** `UnbiasedHalo` `main` (`49c523d`, v0.4.10+ dev tree; next consolidated milestone target **`v0.5.0`**; naming unification is decoupled from `v1.0.0`)  
> **Hard Gate:** **Zero code/service changes execute until `[halo-release-next]` (v0.5.0 RC) lands on `main`** and active optimization worktrees (`halo-opt-5a/5b`, `halo-opt-6a/6b/6c`, `halo-radar-2a/3a`) are merged or closed.

---

## 1. Executive Summary

`UnbiasedHalo` (`chrismarentette/UnbiasedHalo`) permanently diverged from `robertkarl/UnbiasedStrata` at `v0.2.0` to focus exclusively on AMD ROCm/HIP (`gfx1151` Strix Halo primary; `gfx1100`/`gfx1201`), while retaining `strata` / `unbiased-strata` / `STRATA_*` across internal C++, CMake, frontend, house infrastructure, monitoring, benchmarks, and agent skills.

This plan provides:
1. A **complete multi-host fleet inventory** (`engine host (UnbiasedHalo)`, `ops repo (private)` + runtime host files, the bench hosts and the control-plane host's memories/skills/config).
2. A **canonical `unbiased-halo` naming table** covering binaries, CMake targets, headers, namespaces, `HALO_*` environment variables (with transitional `STRATA_*` fallback shims), HTTP/API contracts, systemd/llama-swap units, and on-disk formats.
3. A **compat-shim specification** (`halo::platform::getenv_compat` + CMake/Python/frontend shims) so existing scripts, `llama-swap` configs, and user environments never break mid-cutover.
4. A **blast-radius checklist** and **atomic cutover sequence** strictly gated after `[halo-release-next]`.

### Fleet Scope Summary (Measured Counts)

| Scope | Location | Measured Footprint (git-tracked, verified 2026-12-18) |
| --- | --- | --- |
| **1. Engine Repo** | `UnbiasedHalo` (`49c523d`) | **883** tracked files (of **1,093** `git ls-files`) reference `strata`; **270** tracked paths contain `strata`; **177** headers under `include/strata/` across **14** direct subdirs (**17** nested dirs) + **12** under `third_party/strata-inkling/include/strata/`; **403** files with **1,084** `#include` directives; **60** unique `namespace strata*` names; **21** unique CMake `strata*` libraries (**22** `add_library` calls) + **17** unique `strata*` executables (**13** in root `CMakeLists.txt` + **4** in sub-`CMakeLists.txt`); **774** unique `STRATA_*` env/CMake/macro symbols across tracked files (**534** direct C++ `getenv`/`env_*` call sites). |
| **2. Ops & Host Runtime** | Ops repo (private), `/etc/systemd/system`, `~/.local/bin`, `~/.config` | **14** active files in ops repo (`stack-status.py`, `harness-soak.py`, external ops dashboard, `halo-ops.py`, `strata-ctl.py`, external ops health script, `<ops-scripts>/state/services.json`, `<ops-scripts>/state/watch-state.json`, `<ops-scripts>/state/unit-inventory.json`, `<ops-scripts>/INDEX.md`, `<ops-scripts>/drawer/hip-vmm-elastic-probe/README.md`, `deploy/plugins/wallclock-guard/__init__.py`, `deploy/agents-md/AGENTS.md`, `docs/INFRA_TRUTH.md`; **external ops dashboard UI has 0 matches**); **0** direct `strata` strings in external task/health monitors (already `unbiased-halo` or dynamic); plus **8** runtime host paths (`unbiased-strata.service` + `99-oom-protect.conf`, `50-unbiased-strata.rules`, `~/.local/bin/unbiased-strata-launch`, `~/.local/bin/strata-switch`, `~/.config/llama-swap/config.yaml`, `~/.config/unbiased-strata/mode`, `~/.cache/unbiased-strata/kv-spill`, `<runtime-dir>/bin/*`). |
| **3. Bench & Monitor** | `lsmtop` & `salted-bench` | **`lsmtop`**: **14** tracked files total — **9** source/test/tool files (`src/main.rs`, `src/net/collector.rs`, `src/net/discover.rs`, `src/sampling.rs`, `tests/sampling_loop.rs`, `tools/capture_session.py`, `tools/engine_verify.py`, `tools/record_demo.py`, `tools/test_engine_verify.py`) + **5** doc/trace files (`README.md`, `help.md`, `docs/RELEASE_SOP.md`, `CHANGELOG.md`, `tools/traces/*`), plus deployed `~/.lsmtop/config.json` on engine & control-plane hosts (both primary and secondary entries). **`salted-bench`**: `pareto-dashboard.py` (15 hits incl. unit test), `index.html`, and historical markdown reports. |
| **4. Control Plane** | Control-plane `~/.hermes/` | `config.yaml` (engine-host provider IDs & key env var), `memories/MEMORY.md`, external agent skill configs (`SKILL.md`, `references/strata-engine-surface.md`, `references/fleet-details.md`, `references/policies.md`, `references/worker-routing.md`, `references/hotrod-tricks.md`, `references/engine-lineage-2026-11-28.md`), and `skills/` (`llama-service-ops/SKILL.md` + `references/moe-expert-cache.md` + `references/unified-memory.md`, `unsloth-rocm-finetuning`, `comfyui-generate`, `radio-drama-production`, `unbiased-halo-gates`, `moe-offload-engine`). |

---

## 2. Canonical `unbiased-halo` Naming Table

### 2.1 Repo, Service, Runtime Paths, & Binaries

| Category | Current | Canonical `unbiased-halo` | Transitional Compat Shim |
| --- | --- | --- | --- |
| **GitHub / Project** | `UnbiasedHalo` (`project(strata ...)`) | `UnbiasedHalo` (`project(halo ...)`) | — |
| **Systemd Unit** | `unbiased-strata.service` | `unbiased-halo.service` | Keep `Alias=unbiased-strata.service` in `[Install]` during B3–B4 (or unit symlink) until `lsmtop`/`house` switch completes |
| **Systemd Drop-in** | `/etc/systemd/system/unbiased-strata.service.d/99-oom-protect.conf` | `/etc/systemd/system/unbiased-halo.service.d/99-oom-protect.conf` | Migrate atomically with unit file (`OOMScoreAdjust=-500`, `ManagedOOMPreference=omit`) |
| **Polkit Rule** | `/etc/polkit-1/rules.d/50-unbiased-strata.rules` | `/etc/polkit-1/rules.d/50-unbiased-halo.rules` | Allow both unit names during B3 transition, then prune `unbiased-strata.service` |
| **Launcher Script** | `~/.local/bin/unbiased-strata-launch` | `~/.local/bin/unbiased-halo-launch` | Symlink `unbiased-strata-launch -> unbiased-halo-launch` until B5 |
| **Switch Script** | `~/.local/bin/strata-switch` | `~/.local/bin/halo-switch` | Symlink `strata-switch -> halo-switch` until B5 |
| **Mode State File** | `~/.config/unbiased-strata/mode` (`STRATA_MODE_FILE`) | `~/.config/unbiased-halo/mode` (`HALO_MODE_FILE`) | Launcher reads `HALO_MODE_FILE`, falls back to `STRATA_MODE_FILE`, then `~/.config/unbiased-halo/mode`, then `~/.config/unbiased-strata/mode` |
| **KV Spill Dir** | `~/.cache/unbiased-strata/kv-spill` | `~/.cache/unbiased-halo/kv-spill` | Move/symlink existing cache dir during B3 maintenance window |
| **Frontend Binary** | `unbiased-strata` | `unbiased-halo` | Symlink `unbiased-strata -> unbiased-halo` in the engine install `bin/` until B5 |
| **Primary Engine** | `strata` | `halo` | Symlink `strata -> halo` in `bin/` + `--engine` lookup fallback |
| **Qwen4 Engine** | `strata-q4` (copied from `strata` built with `q4_lite`) | `halo-q4` | Symlink `strata-q4 -> halo-q4` in `bin/` |
| **Inkling-2 Engine** | `strata-ik2` | `halo-ik2` | Symlink `strata-ik2 -> halo-ik2` in `bin/` |
| **Poly Engine** | `strata-poly` | `halo-poly` | Symlink `strata-poly -> halo-poly`; frontend `engine_is_poly` checks both `"halo-poly"` and `"strata-poly"` |
| **Optional Engines** | `strata-dsv41`, `strata-hy4`, `strata-q36`, `strata-q36ref` | `halo-dsv41`, `halo-hy4`, `halo-q36`, `halo-q36ref` | Frontend `--engine` bare-name fallback checks `halo-*` then `strata-*` |
| **Tools / CLI** | `strata-vision`, `strata-pack`, `strata-gguf`, `strata-dequant`, `strata-plan`, `strata-device`, `strata-load`, `strata-concurrent`, `strata-overlap` | `halo-vision`, `halo-pack`, `halo-gguf`, `halo-dequant`, `halo-plan`, `halo-device`, `halo-load`, `halo-concurrent`, `halo-overlap` | Keep `tools/strata_*.py` deprecation wrappers importing `halo_*.py` if called externally |
| **Vendored Inkling** | `third_party/strata-inkling/` (`strata-inkling`) | **Keep directory as historical vendor** (unless detached); optionally expose `halo-inkling` alias if built | Do not churn vendored `third_party/strata-inkling/third_party/zstd-dec` or `stb` |

### 2.2 Headers, Namespaces, & CMake Targets

| Category | Current | Canonical `unbiased-halo` | Notes / Compat |
| --- | --- | --- | --- |
| **Include Root** | `include/strata/` (177 files across 14 direct subdirs (17 nested dirs): `artifact`, `core`, `dsv41`, `hip_compat`, `kernels`, `ngram`, `plan`, `platform`, `poly`, `prefill`, `program`, `quant`, `qwen35`, `spec`) | `include/halo/` (same 14-direct-subdir structure) | Rename all `#include "strata/..."` / `<strata/...>` across **403** files (**1,084** directives). Update `cmake/halo_geometry.cmake` output dir (`${CMAKE_BINARY_DIR}/halo_geometry/halo/core/geometry_selected.hpp`). |
| **Frontend Headers/Files** | `frontend/strata_context.{hpp,cpp}` | `frontend/halo_context.{hpp,cpp}` | Update `CMakeLists.txt` & `tools/check_doc_citations.py`. |
| **Reader Header/Source** | `include/strata/artifact/strata_reader.hpp`, `src/artifact/strata_reader.cpp` | `include/halo/artifact/strata_reader.hpp`, `src/artifact/strata_reader.cpp` | **Keep `strata_reader` symbol/file name OR alias**, because it parses the `.strata` v1.0 container format (`STRATA\x00\x01`). |
| **HIP Compat Header** | `include/strata/platform/hip_compat/strata_hip.h` | `include/halo/platform/hip_compat/halo_hip.h` | Update `tools/amd_audit/check_row33_basis.py` & `tools/amd_audit/check_wave32_tripwire.py`. |
| **CMake Geometry Module** | `cmake/strata_geometry.cmake` | `cmake/halo_geometry.cmake` | Supports `-DHALO_GEOMETRY` + `-DSTRATA_GEOMETRY` shim. |
| **CMake Libraries** | `strata_warnings`, `strata_artifact`, `strata_plan`, `strata_core`, `strata_kernels`, `strata_kernels_cpu`, `strata_engine`, `strata_prefill`, `strata_qwen35`, `strata_spec`, `strata_mmq`, `strata_mmq_w4a4`, `strata_kq`, `strata_poly_mmq`, `strata_poly_mmq_mxfp4`, `strata_dsv41_kernels`, `strata_llama_server`, `strata_hip_runtime`, `strata_zstd_dec` | `halo_warnings`, `halo_artifact`, `halo_plan`, `halo_core`, `halo_kernels`, `halo_kernels_cpu`, `halo_engine`, `halo_prefill`, `halo_qwen35`, `halo_spec`, `halo_mmq`, `halo_mmq_w4a4`, `halo_kq`, `halo_poly_mmq`, `halo_poly_mmq_mxfp4`, `halo_dsv41_kernels`, `halo_llama_server`, `halo_hip_runtime`, `halo_zstd_dec` | Update `tools/check_isa_guard.py` (`libhalo_kernels_cpu.a`) and `tools/amd_audit/check_row33_basis.py` (`halo_kernels`). |
| **C++ Namespaces** | `namespace strata` (+ 57 nested `strata::*`), `namespace strata_frontend` | `namespace halo` (+ 57 nested `halo::*`), `namespace halo_frontend` | Internal refactor only (no external C++ SDK consumers); optional `namespace strata = halo;` umbrella header if needed during staged PRs, removed before `v1.0.0`. |
| **Makefile Vars/Targets** | `HIP_STRATA_DIR`, `strata-hip`, `q4-hip`, `ik2-hip` | `HIP_HALO_DIR`, `halo-hip` (keep `strata-hip` `.PHONY` alias), `q4-hip`, `ik2-hip` | Keep `strata-hip` target alias in `Makefile` during B1–B5 so existing CI/docs invocations keep working. |

### 2.3 Binary Formats, HTTP JSON, & Log Wire Contracts (Compatibility-Sensitive)

| Surface | Current Wire Value | Canonical `unbiased-halo` Value | Compat / Consumer Impact |
| --- | --- | --- | --- |
| **`.strata` Container Format** | Extension `.strata`, magic `STRATA\x00\x01`, `tools/strata_pack.py` `"format": "strata-pack"` | **KEEP `.strata` magic & `"strata-pack"` format identifier** (existing model packs in `<model-dir>/strata-packs/*` & Hy4 `.strata` shards are immutable on-disk artifacts). Rename tool script to `tools/halo_pack.py` (with `strata_pack.py` wrapper). | Zero re-packing of 100+ GB packs required. |
| **HTTP `GET /health`** | `{"status":"ok", "service":"strata", "loaded":true, ...}` (`frontend/strata_context.cpp:1964`) | `{"status":"ok", "service":"halo", "loaded":true, ...}` | Update `frontend/tests/e2e.sh` & `tools/` (`is_strata`/`wait_ready` checks) to accept `"halo"` or `"strata"`. |
| **HTTP `GET /v1/models`** | `"owned_by": "unbiasedstrata"`, `"meta": {"engine": "strata\|strata-poly\|strata-ik2\|strata-hy4"}` (`frontend/strata_context.cpp:320-322, 1345`) | `"owned_by": "unbiasedhalo"`, `"meta": {"engine": "halo\|halo-poly\|halo-ik2\|halo-hy4"}` | External fleet status monitors defaults to `"unbiased-halo"` when missing; `salted-bench/pareto-dashboard.py` must match both `"halo"` and `"strata"`. |
| **HTTP `POST /slots` / `engine_slot`** | `"engine_slot": ...` (`lsmtop/src/sampling.rs:484` detects `"engine_slot"` or `"prefill_done"`) | **KEEP `"engine_slot"`** (already vendor-neutral!). | Zero breakage for `lsmtop`. |
| **Engine stderr / journald prefixes** | `unbiased-strata:`, `strata serve:`, `strata verify:`, `strata-poly:`, `strata:` (`arch_defaults.cpp:76`) | `unbiased-halo:`, `halo serve:`, `halo verify:`, `halo-poly:`, `halo:` | Check `lsmtop` `capture_session.py` (`unbiased-halo-launch[PID]:` + `unbiased-strata-launch[PID]:`), `engine_verify.py` (`"unbiasedstrata"` record kind at L401/L431 — add `"unbiasedhalo"`), and `logs.rs` journald prefix styling. |
| **Prometheus `/metrics`** | `llamacpp:*` + `head_vocab_tokens` | **KEEP `llamacpp:*` + `head_vocab_tokens`** | Required by `lsmtop/src/net/prom.rs` and `docs/monitoring/grafana-*.json`. |
| **Picture Cache Temp Path** | `/tmp/unbiased-strata-pictures-XXXXXX` (`frontend/strata_context.cpp:762`) | `/tmp/unbiased-halo-pictures-XXXXXX` | Update `lsmtop/tools/capture_session.py:27` regex to match both `/tmp/unbiased-(halo|strata)-pictures-\S+`. |
| **Error messages** | `"loop_passes is only supported on the strata engine"` | `"loop_passes is only supported on the halo engine"` | — |

---

## 3. Environment Variable & CMake Option Unification (`HALO_*` + `STRATA_*` Shims)

### 3.1 C++ Runtime Environment Compat Shim Spec (`include/halo/platform/env.hpp`)

Currently, runtime environment checks are raw `std::getenv("STRATA_...")` calls across **534** call sites (`src/program/generate.cpp`, `src/core/verify.cpp`, `src/core/expert_source.cpp`, `src/prefill/prefill.cpp`, `src/prefill/gemm.cu`, `src/kernels/cuda/*.cu`, `src/core/pinned.cu`, etc.). Additionally, `src/core/arch_defaults.cpp` injects `STRATA_*` defaults into the process environment via `setenv()`, and prints `set[i].c_str() + 7` to strip `"STRATA_"`.

**Canonical C++ Helper (`include/halo/platform/env.hpp`):**
```cpp
namespace halo::platform {

// Precedence: HALO_<SUFFIX> > STRATA_<SUFFIX> (transitional).
// Empty-string semantics match std::getenv (non-null returns directly unless caller checks *v).
inline const char* getenv_compat(const char* halo_name, const char* strata_name) noexcept {
    if (const char* v = std::getenv(halo_name)) {
        return v;
    }
    if (strata_name) {
        if (const char* v = std::getenv(strata_name)) {
            // Optional once-per-key deprecation notice when HALO_WARN_DEPRECATED_ENV=1
            return v;
        }
    }
    return nullptr;
}

}  // namespace halo::platform

#define HALO_GETENV(suffix) ::halo::platform::getenv_compat("HALO_" suffix, "STRATA_" suffix)
```

**Critical `arch_defaults.cpp` Edge Case (`src/core/arch_defaults.cpp:63-84`):**
- `arch_default_env(gcn_arch)` must return canonical `"HALO_*"` keys.
- In `apply_arch_defaults()`: before calling `setenv("HALO_FOO", val, 0)`, it **must check BOTH `std::getenv("HALO_FOO")` AND `std::getenv("STRATA_FOO")`**! If the user exported `STRATA_TSUM=0`, `apply_arch_defaults` must NOT write `HALO_TSUM=1` over it (which would shadow the user's `STRATA_TSUM=0` inside `HALO_GETENV("TSUM")`!).
- Fix the stderr prefix strip at `src/core/arch_defaults.cpp:80`: change `set[i].c_str() + 7` (`"STRATA_"`) to `set[i].c_str() + 5` (`"HALO_"`), or strip up to `'_'` safely (`std::strchr(s, '_') + 1`).
- Update `src/core/arch_defaults_test.cpp` to verify both `HALO_*` primary behavior and `STRATA_*` user override preservation.

### 3.2 Complete `STRATA_*` -> `HALO_*` Mapping Categories

1. **CMake Options & Build Definitions (48 symbols):**
   - Pattern: `STRATA_<OPT>` -> `HALO_<OPT>` (e.g., `HALO_ENABLE_HIP`, `HALO_ENABLE_CUDA`, `HALO_BUILD_IK2`, `HALO_BUILD_TESTS`, `HALO_BUILD_CONVERSATION_TESTS`, `HALO_BUILD_DSV41`, `HALO_GEOMETRY`, `HALO_GEOMETRY_FILE`, `HALO_GDN_PAIR_GROUPED`, `HALO_PREFILL_MMQ`, `HALO_MMQ_KQUANTS`, `HALO_Q6K_EXPERTS`, `HALO_NATIVE_EXPERTS`, `HALO_FRONTEND`, `HALO_PORTABLE`, `HALO_WERROR`, `HALO_HIP_GFX906`, `HALO_USE_HIP`, `HALO_HIP_ARCHS`, `HALO_HIPBLASLT_AVAILABLE`, `HALO_ROCBLAS_AVAILABLE`, `HALO_VERSION`, `HALO_HY4_VOCAB`, `HALO_HAVE_QWEN35`, `HALO_ISA_FLOOR`, etc.).
   - **CMake Compat Shim:** In top-level `CMakeLists.txt` (before `option(...)` declarations), add a helper `halo_legacy_cmake_option(halo_var strata_var)` so passing `-DSTRATA_ENABLE_HIP=ON` or `-DSTRATA_GEOMETRY=q4_lite` or `-DSTRATA_BUILD_TESTS=ON` initializes `HALO_<VAR>` with a `DEPRECATION`/`STATUS` message.
2. **Internal C++ Preprocessor Macros (110 `#define`/`#ifdef` symbols):**
   - Pattern: `STRATA_<MACRO>` -> `HALO_<MACRO>` (e.g., `HALO_PF_FUSED`, `HALO_DENSE_MMQ`, `HALO_HIP_WMMA`, `HALO_KQ_ABI_VERSION`, `HALO_KQ_LIB_NAME`, `HALO_SHFL_W`, etc.). No runtime shim needed (compile-time internal), except `HALO_VERSION` / `HALO_USE_HIP` / `HALO_HIP_GFX906` where external test code might check them.
3. **Runtime C++ & Python Environment Variables (774 unique `STRATA_*` symbols across tracked files, incl. 534 direct `getenv`/`env_*` call sites):**
   - **Production / Strix Halo Hot-Path Env Vars** (actively exported in `llama-swap/config.yaml` & `unbiased-strata-launch`):
     - `STRATA_HIPBLASLT_TUNING` -> `HALO_HIPBLASLT_TUNING`
     - `STRATA_PF_FUSED` -> `HALO_PF_FUSED`
     - `STRATA_PF_FUSED_KQ` -> `HALO_PF_FUSED_KQ`
     - `STRATA_PF_F16` -> `HALO_PF_F16`
     - `STRATA_PF_GEMM` -> `HALO_PF_GEMM`
     - `STRATA_WMMA_GEMM` -> `HALO_WMMA_GEMM`
     - `STRATA_HC_UPMIX` -> `HALO_HC_UPMIX`
     - `STRATA_PF_HCDOWN` -> `HALO_PF_HCDOWN`
     - `STRATA_PA_FAST` -> `HALO_PA_FAST`
     - `STRATA_HIP_WMMA` -> `HALO_HIP_WMMA`
     - `STRATA_SELECT_WMMA` -> `HALO_SELECT_WMMA`
     - `STRATA_HC_Q8` -> `HALO_HC_Q8`
     - `STRATA_GDN_CHUNKED` -> `HALO_GDN_CHUNKED`
     - `STRATA_PF_SWITCH_MIN_T` -> `HALO_PF_SWITCH_MIN_T`
     - `STRATA_PREFILL_STREAM_MIN` -> `HALO_PREFILL_STREAM_MIN`
     - `STRATA_SPEC_COUPLED` -> `HALO_SPEC_COUPLED`
     - `STRATA_HEAD_Q8_PACKED` -> `HALO_HEAD_Q8_PACKED`
     - `STRATA_SUFFIX_HYST` -> `HALO_SUFFIX_HYST`
   - **Arch Defaults Opt-Outs & Switches** (`src/core/arch_defaults.cpp`):
     - `STRATA_GFX1151_DEFAULTS` -> `HALO_GFX1151_DEFAULTS`, `STRATA_GFX12_DEFAULTS` -> `HALO_GFX12_DEFAULTS`, and all 20 auto-enabled switches (`GDN_HEAD`, `GDN_PP`, `GDN_CONVL2`, `GDN_NOY`, `CVEC_FUSE`, `HCD_EXACT`, `PF_PAD`, `TOPK_REG_MIN_BLOCKS`, `Q8_PACKED`, `Q6_PACKED`, `MMVF_ROWS`, `ATTN_LANECELL`, `QSA_DECODE_WMMA`, `EXPERT_V2`, `TSUM`, `LFUSE`, `GDN_SPLIT`, `QFUSE`, `PLE_BATCH`, `SH_STREAM`).
   - **Remaining ~548 Runtime & Tooling Env Vars:**
     - `STRATA_ARENA_*`, `STRATA_ADAPT_*`, `STRATA_BATCH_*`, `STRATA_DBG_*`, `STRATA_DEFER_COMMIT`, `STRATA_DENSE_MMQ`, `STRATA_DF_*`, `STRATA_DMA_BATCH`, `STRATA_DS4_*`, `STRATA_FS_*`, `STRATA_GDN_*`, `STRATA_GR_*`, `STRATA_IO_*`, `STRATA_KV_*`, `STRATA_LOGPOS*`, `STRATA_PIPELINE_*`, `STRATA_PLE_*`, `STRATA_PREFILL_*`, `STRATA_Q36_*`, `STRATA_QSA_*`, `STRATA_ROUTE_*`, `STRATA_SPLIT_*`, `STRATA_VERIFY_*`, etc. -> mechanical `HALO_*` rename via `HALO_GETENV(...)`.
     - **Python scripts (`tools/`, `bench/`):** `STRATA_API_KEY`, `STRATA_KEY`, `STRATA_GGUF_PY`, `STRATA_GLM_DRAFT_REVISION`, `STRATA_HIP_ARCHS`, `STRATA_MTP_REVISION`, `STRATA_ROCM_INDEX`, `STRATA_ROCM_VERSION`, `STRATA_SHARD1`, `STRATA_SHFL_W`, `STRATA_SOURCE`, `STRATA_USAGE_DUMP`, `STRATA_VARGS`, `STRATA_PLE_GGUF` -> `os.environ.get("HALO_...") or os.environ.get("STRATA_...")`.
   - **Non-`STRATA_*` Engine-Specific Env Vars (Leave Untouched in v1.0.0):**
     - `IK2_*` (`IK2_DENSE`, `IK2_KV`, `IK2_WARM`, `IK2_PHOTON`, `IK2_EXPERT_MMA`, etc.), `INKLING_HEAD_Q4`, `DS4_*`, `HY4_*`, and `MAYA_COMMIT_GROWTH` (`include/strata/platform/commit.hpp`) are engine-family/upstream specific and do **not** require `HALO_*` renaming (though `MAYA_COMMIT_GROWTH` may optionally alias `HALO_COMMIT_GROWTH`).

---

## 4. Full Fleet Inventory & Blast-Radius Checklist

### 4.1 Scope 1: `engine host (UnbiasedHalo)`

- [ ] **CMake & Build System:**
  - `CMakeLists.txt` (1,228 matches: `project(strata)` -> `project(halo)`, 21 unique libs (22 declarations), 17 unique exes (13 root + 4 sub-CMake), `ENVIRONMENT "STRATA_..."` ctest props)
  - `cmake/strata_geometry.cmake` -> `cmake/halo_geometry.cmake`
  - `cmake/hip_backend.cmake` (64 matches: `strata_hip_runtime`, `STRATA_HIP_*`, `STRATA_USE_HIP`, `STRATA_WMMA_GFX11`, `include/strata/hip_compat`)
  - `Makefile` (52 matches: `HIP_STRATA_DIR`, `strata-hip`, `strata`, `strata-poly`, `strata-q4`, `strata-ik2`, `unbiased-strata`)
  - `src/ik2/CMakeLists.txt` (`strata-ik2`, `STRATA_*` flags)
  - `src/hy4flash/CMakeLists.txt` (`project(strata_hy4)`, `strata-hy4`, `strata_root`)
  - `tools/vision/CMakeLists.txt` (`project(strata_vision)`, `strata-vision`, `STRATA_VISION_CUDA`, `STRATA_PORTABLE`)
  - `.gitignore` (8 matches: `/strata-*.json`, `/strata-*.log`, `/strata-*.warm-start`, `/build-strata*`, `/.strata-mcp/` -> add `/halo-*`, keep legacy patterns)
- [ ] **Headers & Namespaces:**
  - Move `include/strata/` (177 files) -> `include/halo/`
  - Rename `include/halo/platform/hip_compat/strata_hip.h` -> `halo_hip.h`
  - Update **403** files / **1,084** `#include` directives
  - Rename **60** `namespace strata*` declarations/references across `include/`, `src/`, `tests/`, `bench/`
  - Update `frontend/strata_context.{hpp,cpp}` -> `frontend/halo_context.{hpp,cpp}`, `namespace strata_frontend` -> `namespace halo_frontend`, `frontend/main.cpp`, `frontend/engine.hpp`, `frontend/inkling.hpp`, `frontend/literals.hpp`, `frontend/picture_cache.hpp`
- [ ] **Repo Guards & Tools (`tools/` — 103 files):**
  - **CI/Gate-critical path checks:**
    - `tools/check_doc_citations.py` (hardcodes `CMakeLists.txt` line refs, `frontend/strata_context.cpp`, `include/strata/...`)
    - `tools/check_isa_guard.py` (hardcodes `libstrata_kernels_cpu.a`)
    - `tools/check_stpk_parity.py` (uses `strata::poly::Sparse*`)
    - `tools/check_win_shim_guard.py` (hardcodes `include/strata/hip_compat`)
    - `tools/amd_audit/check_row33_basis.py` (hardcodes `strata_kernels`, `include/strata/platform/hip_compat/strata_hip.h`, `STRATA_SHFL_W`)
    - `tools/amd_audit/check_wave32_tripwire.py` (hardcodes `include/strata/hip_compat/intrinsics.hpp`)
  - `tools/strata_inspect.py`, `tools/strata_pack.py`, `tools/strata_tokenizer.py`, `tools/test_strata_inspect.py`, `tools/polystrata_names.py` (frozen upstream-sync script — preserve or archive), `tools/ab_engine.py`, `tools/_paths.py`, `tools/pod/*.sh`
- [ ] **Tests & Benchmarks (`tests/` — 74 files, `bench/` — 39 files):**
  - `frontend/tests/e2e.sh`, `frontend/tests/fake-engine.py`, `frontend/tests/engine_test.cpp`, `frontend/tests/smoke-real-engine.sh`
  - `bench/correctness/strata-run.py`, `bench/bench_vs_llama.py`, `bench/inkling/parity.py`, `bench/ab/ab_run.py`
  - **Historical/Immutable (DO NOT rewrite content):** `bench/results/*.json` (committed benchmark receipts), `bench/hy4-performance/unbiasedstrata-cuda.json`, `CHANGELOG.md`, `UPSTREAM.md` (historical provenance).
- [ ] **Docs (`docs/` — 56 files, root docs):**
  - Live docs to update: `README.md`, `SPEC.md`, `docs/DETAILS.md`, `docs/AMD_HIP.md`, `docs/AMD_HIP_PERFORMANCE.md`, `docs/BACKENDS.md`, `docs/BATCHING.md`, `docs/CORRECTNESS-PLAN.md`, `docs/STRIX_HALO.md`, `docs/RADEON_780M.md`, `docs/TROUBLESHOOTING.md`, `docs/QUANTS.md`, `docs/MULTI_GPU.md`, `docs/REPORTING_ETHIC.md`, `docs/monitoring/{prometheus.yml,servicemonitor.yaml,grafana-strata.json}`
  - Historical/Immutable: `PLAN.md`, `UPSTREAM.md`, `CHANGELOG.md`, `docs/paper/Strata-Paper.pdf`, `docs/strata-visualized.png`, `docs/strata-mem-layout.excalidraw`, `docs/benchmarks/*`

### 4.2 Scope 2: `ops repo (private)` & Host Runtime

- [ ] **`<ops-repo>` Jigs & State:**
  - `<ops-scripts>/stack-status.py`: `STRATA2` (L86), `_chip("engine.strata", ... "UnbiasedStrata" ...)` (L361), `systemctl is-active` loop `unbiased-strata` (L550), fallback engine `"unbiased-strata"` (L605), print labels `"engine-host strata"` / `"ENGINE STRATA"` (L723, L776) -> rename to `engine.halo` / `UnbiasedHalo` / `unbiased-halo` (accept both `unbiased-strata` and `unbiased-halo` during B2–B3).
  - `<ops-scripts>/harness-soak.py`: `systemctl is-active unbiased-strata.service` & `journalctl -u unbiased-strata.service` (L256-259), key `engine_unbiased_strata` (L260, L448, L456, L464, L493) -> update to `unbiased-halo.service` & `engine_unbiased_halo` (note: check frozen schema contract with `_soak_ui` in external ops dashboard; `_soak_ui` iterates `engines.values()` dynamically, so only external ops dashboard selftests L5424/L5439 need lockstep update).
  - `<ops-scripts>/house-dashboard.py`: `CHIP_HELP["engine.strata"]` (L161), `UNIT_DESC["unbiased-strata"]` (L187), selftests `engine_unbiased_strata` (L5424, L5439-5440). (external ops dashboard UI already uses `unbiased-halo`.)
  - `<ops-scripts>/halo-ops.py`: `ENGINE_BIN = ".../bin/strata"` (L14), `SERVICE = "unbiased-strata.service"` (L16), `SPILL_DIR = ".../.cache/unbiased-strata/kv-spill"` (L17), `pgrep -x strata` (L38), backup `strata.pre-*` (L76), hand-off text (L102) -> update to `halo`, `unbiased-halo.service`, `.cache/unbiased-halo/kv-spill`.
  - `<ops-scripts>/strata-ctl.py` -> rename/alias `<ops-scripts>/halo-ctl.py`: `UNIT = "unbiased-strata.service"` (L26), `50-unbiased-strata.rules` (L7), `pgrep` regex (L47) -> match `(unbiased-halo|halo|halo-ik2|halo-q4|halo-poly|unbiased-strata|strata|...)`.
  - `<ops-scripts>/house-round.sh`: service loop `unbiased-strata` (L52), endpoint label `"engine-strata ..."` (L92).
  - `<ops-scripts>/state/watch-state.json` (5 hits) & `<ops-scripts>/state/unit-inventory.json` (1 hit): regenerate/update service keys after cutover.
  - `<ops-scripts>/state/services.json`: `"engine-host"."systemd"."unbiased-strata"` (L12-16) -> `"unbiased-halo"` (note: `duty-report.py` & `svc.py` read this file dynamically, **0** hardcoded strings in either).
  - `<ops-scripts>/INDEX.md`: update `halo-ops.py` & `halo-ctl.py` descriptions.
  - External task tracker: already uses `unbiased-halo` (0 changes needed).
  - `deploy/plugins/wallclock-guard/__init__.py`: server regex `unbiased-strata` (L170) -> add `unbiased-halo` (`unbiased-(?:halo|strata)`).
  - `deploy/agents-md/AGENTS.md`: `unbiased-strata :8086` & `strata-switch` (L15) -> `unbiased-halo :8086` & `halo-switch`, then run `python3 <ops-scripts>/agents-sync.py --apply` on the engine host.
  - `docs/INFRA_TRUTH.md`: regenerated automatically by `<ops-scripts>/infra-truth.py --apply` after service cutover.
- [ ] **Host Systemd, Polkit, Launchers, & `llama-swap` (engine host):**
  - `/etc/systemd/system/unbiased-strata.service` + `unbiased-strata.service.d/99-oom-protect.conf` -> `/etc/systemd/system/unbiased-halo.service` + `99-oom-protect.conf` (**root hand-off to operator**).
  - `/etc/polkit-1/rules.d/50-unbiased-strata.rules` -> `/etc/polkit-1/rules.d/50-unbiased-halo.rules` (**root hand-off to operator**).
  - `~/.local/bin/unbiased-strata-launch` -> `unbiased-halo-launch` (uses `HALO_MODE_FILE` w/ `STRATA_MODE_FILE` fallback, `HALO_*` envs, `unbiased-halo` / `halo` / `halo-ik2` binaries).
  - `~/.local/bin/strata-switch` -> `halo-switch` (with `strata-switch` symlink).
  - `~/.config/llama-swap/config.yaml`: update `env:` (`STRATA_*` -> `HALO_*`), `cmd:` (`unbiased-strata` -> `unbiased-halo`, `strata` -> `halo`, `strata-q4` -> `halo-q4`, `strata-ik2` -> `halo-ik2`), `--conversation-spill-dir ~/.cache/unbiased-halo/kv-spill`, and `name:` display labels (models `Qwen3.8-Flash-Next-256k`, `Inkling-2-Mini`, etc. keep exact model IDs so clients don't break).

### 4.3 Scope 3: `bench-host `lsmtop`` & `bench-host `salted-bench``

- [ ] **`bench-host `lsmtop``:**
  - `src/net/discover.rs` (L4, L24-28, L218, L221): `is_inference_process` matches `"unbiased-strata" | "strata" | "strata-q4" | "strata-ik2" | "strata-poly"`. **Add `"unbiased-halo" | "halo" | "halo-q4" | "halo-ik2" | "halo-poly"` alongside the legacy names** so `lsmtop` discovers both old and new builds seamlessly.
  - `src/sampling.rs` (L357-381, L482-485, L538-658, L823, L1292, L1575): Uses internal `strata_pp`/`strata_slot` fields and detects `sl.get("engine_slot").is_some() || sl.get("prefill_done").is_some()`. **Functional behavior is already wire-compatible** (keep `engine_slot`); rename internal identifiers/comments to `halo_pp`/`halo_slot` cleanly when ready.
  - `src/svc/logs.rs` (L172-174): Currently only highlights `llama-server[-router][PID]:`; add `unbiased-halo-launch[PID]:` / `unbiased-strata-launch[PID]:` (if desired) without disturbing `engine_line_law_full_run_lock` test.
  - `src/net/collector.rs` (L418-425): unit tests for `discovered_lane_label` (`unbiased-strata` -> add `unbiased-halo` cases).
  - `tools/capture_session.py` (L22, L27): `PID_BRACKET_RE` (`unbiased-(?:halo|strata)-launch`) & `TMP_PIC_RE` (`/tmp/unbiased-(?:halo|strata)-pictures-\S+`).
  - `tools/engine_verify.py` (L7, L401, L431) & `tools/test_engine_verify.py`: accept `"unbiasedhalo"` record kind alongside `"unbiasedstrata"`.
  - `tools/record_demo.py`, `README.md`, `help.md` (L3, L121, L125, L185), `docs/RELEASE_SOP.md`, `tests/sampling_loop.rs`: doc/test naming cleanup.
  - **Deployed runtime configs (MUST update before/during B3):**
    - `engine-host `~/.lsmtop/config.json``: `"name": "engine-host strata"`, `"unit": "unbiased-strata.service"` -> `"name": "engine-host halo"`, `"unit": "unbiased-halo.service"`.
    - Control-plane `~/.lsmtop/config.json`: update BOTH primary (`"... strata"` L46) and secondary (`"... strata"` L51) target labels.
- [ ] **`bench-host `salted-bench``:**
  - `pareto-dashboard.py` (L59-61, L809, L826-828, L2057, L2099, L2811): `detect_engine_info` & JS `engineMetaOf` currently check `"strata" in eng` and return `("strata", "UnbiasedStrata", tag)`. **Update to match `"halo" in eng or "unbiasedhalo" in eng or "strata" in eng`**, mapping historical `strata` receipts cleanly while tagging new `v1.0.0` runs as `UnbiasedHalo` (`Halo` / `Halo-IK2` / `Halo-Q4`).
  - `index.html` & historical markdown reports (`dual-engine-showdown-*.md`, `bench-ink-qw38-curve.md`): **Keep historical run records intact** (provenance).

### 4.4 Scope 4: control-plane host Hermes Control Plane (`~/.hermes/`)

- [ ] **`~/.hermes/config.yaml`:**
  - Provider ID `engine-strata` (L164, L2415-2426, L2524, L2531, L2725-2727) and `key_env: HERMES_CUSTOM_ENGINE_STRATA_API_KEY` (L459, L2411, L2416, L2421, L2426, L2798). Note: if renaming `engine-strata` -> `engine-halo`, keep `engine-strata` alias or update all profile `model.provider` bindings atomically via `hermes config set`. (Also note L1889/L2594 stale `<control-lan-ip>:8086` entries if any — audit during B4).
- [ ] **`~/.hermes/memories/MEMORY.md`:** Line 9 (`strata`, `strata-ik2`, `strata-poly`, `unbiased-strata`) -> update via Hermes seat after cutover.
- [ ] **external agent skill configs:**
  - `SKILL.md` (L20, L78)
  - `references/strata-engine-surface.md` -> rename to `references/halo-engine-surface.md`
  - `references/fleet-details.md`, `references/policies.md`, `references/worker-routing.md`, `references/hotrod-tricks.md`, `references/engine-lineage-2026-11-28.md` (keep historical lineage notes)
- [ ] **`~/.hermes/skills/`:**
  - `llama-service-ops/{SKILL.md,references/moe-expert-cache.md,references/unified-memory.md}`, `unsloth-rocm-finetuning/SKILL.md` (L35, L50), `comfyui-generate/SKILL.md` (L16, L18), `radio-drama-production/SKILL.md` (L48), `unbiased-halo-gates/SKILL.md` (L15-32), `moe-offload-engine/references/measurement-and-levers.md` (historical notes).

---

## 5. Atomic Cutover Sequence (Strictly Gated After `[halo-release-next]`)

```
[this audit] ──┐
                           ├──> [halo-release-next] ──> [Phase B1: Repo Unification]
[halo-opt-5/6/radar WTs] ──┘                                              │
                                                                          ▼
[Phase B5: Verify & Retire Shims] <── [Phase B4: control-plane Hermes] <── [Phase B3: engine-host Service Cutover] <── [Phase B2: Downstream Dual-Support]
```

### Phase 0 — Pre-Cutover Gate (Hard Blocker)
1. Complete and merge all active optimization worktrees (`halo-opt-5a` `a1e523`, `halo-opt-5b` `04856a`, `halo-radar-2a` `0f8666`, `halo-radar-3a` `a20bf0`, `halo-opt-6a` `4023d4`, `halo-opt-6b` `89af9c`, `halo-opt-6c` `7a67a0`).
2. Land `[halo-release-next]` (v0.5.0 RC) on `main`.
3. Reconcile/prune ALL **17** non-main worktrees in `git worktree list` (7 `UnbiasedHalo-wt-*` worktrees + 10 scratch worktrees under `halo-hygiene/`, `halo-mining/`, `halo-opt5/`, `halo-opt6/`) and audit the **8** non-worktree `feat/*` branches (`feat/amd-gfx1151-ik2`, `feat/ik2-gsq-rco-quants`, `feat/llama-metrics-parity`, `feat/phase1-ik2-logpos-ctest`, `feat/qfn-prefill-wmma-gdn`, `feat/qfn-qsa-decode-wmma`, `feat/qfn-suffix-and-budget`, `feat/runtime-head-vocab`) so `git worktree list` shows only `main`.

### Phase B1 — `UnbiasedHalo` Repo Internal Unification (`[halo-rebrand-1]`)
1. Run in an isolated worktree off post-`79896f` `main`:
   - Implement `include/halo/platform/env.hpp` (`HALO_GETENV` + `STRATA_*` fallback) and fix `src/core/arch_defaults.cpp` (`HALO_*` + `STRATA_*` precedence + prefix-length fix).
   - `git mv include/strata include/halo` and update all `#include`s and `namespace strata*` -> `namespace halo*`.
   - Rename `frontend/strata_context.*` -> `frontend/halo_context.*`, update `CMakeLists.txt`, `cmake/halo_geometry.cmake`, `Makefile`, `src/*/CMakeLists.txt`, `tools/vision/CMakeLists.txt` (keeping `-DSTRATA_*` CMake compat shims and `strata-hip` Makefile alias).
   - Update HTTP `/health` (`service: "halo"`), `/v1/models` (`owned_by: "unbiasedhalo"`, `meta.engine: "halo*"`), log prefixes (`halo serve:`, `halo verify:`, `unbiased-halo:`), and `/tmp/unbiased-halo-pictures-XXXXXX`.
   - Update all `tools/` guards (`check_doc_citations.py`, `check_isa_guard.py`, `check_stpk_parity.py`, `check_win_shim_guard.py`, `check_row33_basis.py`, `check_wave32_tripwire.py`), `frontend/tests/*`, and live `docs/`.
2. **Verification Gate (must pass before merge to `main`):**
   - `make test` (all frontend + e2e checks pass).
   - Dedicated `build-hip-tests` full `ctest --output-on-failure` (with `-DHALO_ENABLE_HIP=ON -DHALO_GEOMETRY=flash_next -DHALO_BUILD_TESTS=ON`, plus verify legacy `-DSTRATA_ENABLE_HIP=ON` compat configure).
   - `scripts/spill_diff.py` ELF `.hip_fatbin` 0-new-spills audit against the release-window staged baseline.
   - `tools/check_doc_citations.py`, `tools/check_isa_guard.py`, `tools/check_win_shim_guard.py`, `tools/amd_audit/check_wave32_tripwire.py`, `tools/amd_audit/check_row33_basis.py`.
3. Fast-forward merge to `main`, build `build-hip`, `build-hip-q4`, `build-hip-ik2`, `build-frontend`, and stage new `unbiased-halo`, `halo`, `halo-q4`, `halo-ik2`, `halo-poly` binaries into the engine install `bin/` **alongside** `strata*` symlinks (zero service disruption yet).

### Phase B2 — Downstream Dual-Support Readiness (Zero-Downtime Prep)
1. **`bench-host `lsmtop``:** Add `"unbiased-halo"`, `"halo"`, `"halo-q4"`, `"halo-ik2"`, `"halo-poly"` to `src/net/discover.rs`, dual-pattern support to `tools/capture_session.py` & `tools/engine_verify.py`, run `cargo test --offline` + `cargo clippy --all-targets -- -D warnings`, and deploy binary to `control-plane `~/lsmtop`` and `engine-host `~/lsmtop``.
2. **`bench-host `salted-bench``:** Update `pareto-dashboard.py` to recognize both `halo` and `strata` engine strings; run self-tests.
3. **`ops repo (private)`:** Update `stack-status.py`, `harness-soak.py`, external ops dashboard, `halo-ops.py`, `halo-ctl.py` (keep `strata-ctl.py` shim), `wallclock-guard/__init__.py` to support `unbiased-halo` (and `unbiased-strata` during cutover); run `jig.py check` & `--selftest`s.

### Phase B3 — engine host Atomic Service Cutover (Operator-Gated Maintenance Window)
1. Pause active engine-host automation if running; back up `~/.config/llama-swap/config.yaml`, `~/.local/bin/unbiased-strata-launch`, `~/.local/bin/strata-switch`, and `/etc/systemd/system/unbiased-strata.service`.
2. Install `~/.local/bin/unbiased-halo-launch` + `~/.local/bin/halo-switch` (with `unbiased-strata-launch` and `strata-switch` symlinks).
3. Migrate `~/.config/unbiased-strata/mode` -> `~/.config/unbiased-halo/mode` and `~/.cache/unbiased-strata/kv-spill` -> `~/.cache/unbiased-halo/kv-spill`.
4. Update `~/.config/llama-swap/config.yaml` (`unbiased-halo`, `halo`, `halo-q4`, `halo-ik2`, `HALO_*` envs, `kv-spill` path) and `~/.lsmtop/config.json` (`unit: "unbiased-halo.service"`).
5. **Root hand-off to operator on the engine host (ordering is critical — `systemctl enable` rejects `Alias=unbiased-strata.service` while an existing unit file of that name still exists!):**
   - Stop & disable the old service FIRST, then remove the old unit file AND drop-in directory (archive backups first):
     `sudo systemctl disable --now unbiased-strata.service && sudo rm -rf /etc/systemd/system/unbiased-strata.service /etc/systemd/system/unbiased-strata.service.d`
   - Install `/etc/systemd/system/unbiased-halo.service` (with `Alias=unbiased-strata.service` in `[Install]`), `/etc/systemd/system/unbiased-halo.service.d/99-oom-protect.conf`, and `/etc/polkit-1/rules.d/50-unbiased-halo.rules`.
   - Reload and enable cleanly: `sudo systemctl daemon-reload && sudo systemctl enable --now unbiased-halo.service`.
6. Update `<ops-scripts>/state/services.json` (`unbiased-strata` -> `unbiased-halo`), `<ops-repo>/deploy/agents-md/AGENTS.md` + `python3 <ops-scripts>/agents-sync.py --apply`, and `python3 <ops-scripts>/infra-truth.py --apply`.

### Phase B4 — control-plane host Hermes Control-Plane Cutover
1. Update `control-plane `~/.lsmtop/config.json`` target labels (`engine-host strata` -> `engine-host halo`).
2. Update `control-plane `~/.hermes/`config.yaml` (`engine-strata` -> `engine-halo` via `hermes config set`, or retain `engine-strata` alias if profiles still reference it).
3. Hermes seat updates `~/.hermes/memories/MEMORY.md` and `~/.hermes/skills*` (external ops skill docs, `references/halo-engine-surface.md`, `llama-service-ops`, `unbiased-halo-gates`, `comfyui-generate`, `unsloth-rocm-finetuning`).

### Phase B5 — Post-Cutover Verification & Shim Retirement (`v1.0.0`)
1. Run on the engine host:
   - `python3 <ops-scripts>/stack-status.py` (verify `engine.halo` GREEN on `:8086`)
   - `python3 <ops-scripts>/harness-soak.py` (verify `engine_unbiased_halo` active, 0 faults)
   - `python3 <ops-scripts>/duty-report.py --no-post` (must return **GREEN**)
   - Verify `lsmtop` on the engine host & control-plane host attaches journald + `/slots` + `/metrics` cleanly.
2. **Transitional Shim Retirement (post-`v1.0.0` soak):**
   - After 1 full release cycle with zero `STRATA_*` hits in `llama-swap`, `<ops-scripts>/`, and `skills/`, remove `STRATA_*` env fallback shims, `strata*` binary symlinks, `Alias=unbiased-strata.service`, and `strata-switch` / `unbiased-strata-launch` symlinks in a dedicated `v1.1.0` cleanup card.
