# EXL3 dense non-expert projection wiring (card `40a95b`)

Status: **node3 prep: bounded production wiring seam + host tests/negctls + frozen node2 PREREG landed;
device gate NOT RUN on node2**.  Built on the merged host-only dense dispatch seam (`d5f825`,
`docs/EXL3_DENSE_DISPATCH.md`).  No node2 GPU/commands, no downloads/weights, no live/prod change, no merge/done.
No `.codegraph/` index exists in this repo → targeted `rg`/reads were used.

## 1. What this adds

`include/strata/prefill/exl3_dense_wiring.hpp` + `src/prefill/exl3_dense_wiring.cpp` wire the merged
resolve -> dequant-once -> existing FP16 GEMM contract into the engine's dense non-expert projection path
(LFM3 / qwen4exp attention q/k/v/o and MLP gate/up/down) without touching `src/prefill/prefill.cpp` or any
non-EXL3 path:

- **Role binding by exact descriptor name:** `resolve_dense_layer_binding(pack, layer, geometry, out, is_exl3, err)`
  classifies the strict dense projection roles under `model.layers.<L>.` / `layers.<L>.`:
  `self_attn.{q,k,v,o}_proj`, `feed_forward.w{1,2,3}`, `mlp.{gate,up,down}_proj`, or `mlp.shared_expert.{gate,up,down}_proj` (optional `.weight` suffix).
  `is_exl3=false` with an empty binding for layers without recognised EXL3 dense matrices (default-off; raw
  `kind="dense"`-only layers are untouched).
- **Fail-closed validation:** canonical single-file pack schema only; missing/duplicate/ambiguous names, raw
  dense `kind="dense"` roles mixed with EXL3 matrices, partial attention/MLP families, duplicate role aliases,
  overlapping matrix blob spans, matrix bias blobs, half-step bitrates and geometry mismatches are refused with
  explicit errors.  Expected geometry: q `[n_embd][q_dim]`, k/v `[n_embd][kv_dim]`, o `[q_dim][n_embd]`,
  gate/up `[n_embd][n_ff]`, down `[n_ff][n_embd]`.
- **Engine attachment:** `Exl3DensePrefillHost` (`layer_is_exl3_dense` + `resolve_dense` + `dequant_dense_f16`)
  mirrors the merged `Exl3PrefillHost` default-off contract; `validate_dense_prefill_host` and
  `resolve_dense_prefill_layer` fail closed on missing hooks/bindings.
- **Dispatch:** `dispatch_dense_projection(run, host, ops, stats, err)` validates host/layer/role/geometry/scratch,
  honors an explicit scheduled device blob (shorter scheduled blob refused), dequantizes W **once per chunk**
  and calls the existing engine FP16 GEMM callback `Exl3EngineOps::gemm_f16` (same signature as `Gemm::f16`:
  `Y[T,N] = X[T,K] . W[N,K]^T`).  Zero rows validates config and does no resolve/dequant/GEMM.
- **No new environment switch** (`tools/check_switches.py`: 852 registered == 852 reads, ceiling 852).

`src/prefill/exl3_dense_dispatch.cpp` + `src/prefill/exl3_dense_wiring.cpp` are added to `strata_prefill` (host
code, no GPU runtime dependency) and `exl3_dense_wiring_test` is registered under `STRATA_BUILD_TESTS`.

## 2. Host tests and planted negctls (node3 evidence)

`tests/prefill/exl3_dense_wiring_test.cpp` builds a deterministic canonical `UHX3PACK` fixture (no GPU, no
weights/downloads) with a complete layer-0 dense projection set (128/256 axes, K=1/2/3/4/8, cb 0/1/2, rectangular),
a raw-dense-only layer 1, a mixed EXL3+raw-dense layer 2 and a half-step role layer 4; validates layer/role
resolution, geometry/mixed/ambiguous/bias/legacy/duplicate/short-scheduled-blob refusals, zero-row no-op, default-off
non-EXL3 behavior (raw dense bytes bit-identical), and compares each role's dequant + GEMM output against an
independent CPU reference written from `docs/EXL3_PACK_FORMAT.md` §3.3-§3.5.

Observed on node3 before the manager-ordered compile pause (g++ `-std=c++20 -O2 -Wall -Wextra -Werror`):

- `exl3_dense_wiring_test`: **103 checks, 0 failed** — dequant `max_rel` ≤ 3.8e-4 (gate ≤ 1e-3), GEMM `max_rel`
  ≈ ≤ 2.5e-4 (gate ≤ 2e-2), `dequant_calls == 1` + `gemm_calls == 1` per role, hook counts 1/1/1, scheduled-blob
  bypass, repeated dispatch bitwise equal.
- Existing `exl3_dense_dispatch_test`: **141 checks, 0 failed** (unchanged).
- Six planted negctls (each binary **exits rc=1**): `STRATA_NEGCTL_EXL3_DENSE_WIRING_ALLOW_BAD_GEOM` (2 fails),
  `_ALLOW_MIXED` (3), `_ALLOW_AMBIGUOUS` (2), `_SKIP_HOST_HOOKS` (2), `_SKIP_BIAS` (1),
  `_DEQUANT_PER_ROW` (15).
- `tools/check_switches.py .` PASS (852==852); `tools/check_doc_citations.py "$PWD"` PASS.
- `tools/test_exl3_dense_wiring_prereg.py`: 6 unit tests PASS; runner `--dry-run --stage tiny|all` emit complete
  plans; conditional subset phase emits explicit skip receipt when the W1 stage is absent.
- Prevalidation receipt (script-sha-keyed) from existing node3 evidence:
  `~/scratch/unbiased-halo/40a95b-exl3-dense-wiring/prevalidation/9bfbf81159152e3267a8d29a6159c4a44e86ad02cd190f529832f2af971b5619.json`
  (also copied to `~/house/receipts/prevalidation/`).  Full compile-mode prevalidation was paused on node3 by
  manager (single-core crawl) and runs in the node2 BUILD slot via `tools/exl3_dense_wiring_prevalidate.py`
  (parallel ThreadPoolExecutor, `BUILD_JOBS` default 30).

## 3. Node2 gate (frozen in root `PREREG-node2.md`; NOT RUN)

One-command scripted pass: `tools/exl3_dense_wiring_prereg.py` wraps build / tiny-parity / conditional subset /
gate through `node2-run.py` + `gpu_gate.py --gate exl3-dense-wiring`; tiny synthetic phase uses the existing
`tests/hip/exl3_dense_tiny_gate.cu` (device-vs-host ≤ 5e-3, dequant-once, negctls rc1); subset parity is
conditional on the locally present W1 `exl3_4.0bpw` stage (no downloads) and runs convert/oracle + bounded host
wiring probe.  No node2 GPU/perf claim is made by this card.
