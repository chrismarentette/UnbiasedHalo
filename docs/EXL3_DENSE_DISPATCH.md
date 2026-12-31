# EXL3 dense non-expert matrix dispatch seam (card `d5f825`)

Status: **host-only seam + CPU reference + tests landed on `feat/d5f825-exl3-dense-dispatch` (node3, no GPU,
no node2 work, no model/weights, no merge)**.  Existing routed-expert v8 paths, raw `kind="dense"` passthrough
and engine defaults are untouched (additive header/source/test only; no new environment switch).

## 1. What this closes

Canonical `uh-exl3-pack` v1 packs (`docs/EXL3_PACK_FORMAT.md` §3/§6) carry dense non-expert EXL3 matrices
(attention q/k/v/o, MLP gate/up/down, ...) as `kind = "exl3_matrix"` manifest entries, surfaced by the canonical
loader as `strata::exl3load::Exl3Pack::matrices` (`Exl3MatrixDesc`).  The merged seams covered routed experts
(`exl3_integration.*` / `exl3_prefill_wiring.*`) and raw dense tensors (`resolve_dense_from_pack`); this seam adds
the missing dense-EXL3-matrix path: resolve one matrix descriptor by name, validate it fail-closed, dequantize
its weight ONCE into the engine FP16 row layout, and call the existing FP16 GEMM hook contract.

Owned files (additive):

| File | Role |
|---|---|
| `include/strata/prefill/exl3_dense_dispatch.hpp` | public contract: `DenseDequantLayout`, `DenseDequantPlan`, `Exl3DenseHooks`, `DensePromptRun`, `DensePromptRunStats`, `HostDenseCtx`, `Exl3DenseEngineAdapter` |
| `src/prefill/exl3_dense_dispatch.cpp` | fail-closed resolver/validator, CPU reference dequant, resolve -> dequant-once -> GEMM orchestration, host + engine-ops adapters |
| `tests/prefill/exl3_dense_dispatch_test.cpp` | host tests (positive matrices vs independent CPU reference + runtime negctls + planted `-DSTRATA_NEGCTL_EXL3_DENSE_*` controls) |
| `CMakeLists.txt` | registers `exl3_dense_dispatch_test` under `STRATA_BUILD_TESTS` |
| `docs/EXL3_DENSE_DISPATCH.md` | this contract/evidence record |

## 2. Seam contract

### 2.1 Resolve + fail-closed validation

`bool resolve_dense_exl3_matrix_from_pack(const strata::exl3load::Exl3Pack& pack, const std::string& name,
DenseDequantLayout& out, std::string& err)`

- Canonical single-file pack schema only (`Exl3PackSchema::CanonicalSingleFileV1`, non-empty `pack_path`);
  legacy directory packs are refused.
- Exact unique name lookup in `pack.matrices` (`Exl3MatrixDesc`): missing name refused; duplicate name refused
  defensively (even though the loader already rejects duplicate tensor names).
- Geometry/type/storage rules fail-closed:
  - integer `K = 1..8` (`k2 = 2K` even in `{2,4,6,8,10,12,14,16}`); half-step `k2 = 3/5/7` is format-valid but
    **refused** by this integer-K dispatch path with an explicit `half-step` diagnostic;
  - `cb` in `0..2`; `type_id` must equal `0xE300 | (cb << 5) | k2`;
  - `k` and `n` positive multiples of 128;
  - `blob_bytes == 2*k + 2*n + (k/16)*(n/16)*16*k2`;
  - common matrix layout rules via `validate_matrix_layout` (`suh` FP16[k]@0, `svh` FP16[n]@2k, trellis
    uint16/uint32 tile words @2(k+n), trellis 4-byte aligned, non-overlapping ranges);
  - blob range `[blob_offset, blob_offset+blob_bytes)` overflow-checked and contained in the pack file (short /
    truncated blob refused).
- On success `out.matrix.shape = {k, n, K, cb}` and `out.blob_offset/blob_bytes` locate the exact pack bytes;
  `out.matrix` offsets are relative to the matrix blob start (`suh_off == 0`) matching the format layout.

### 2.2 Dequant-once into the engine FP16 row layout

`DenseDequantPlan plan_dense_exl3_dequant(const DenseDequantLayout& lay, uint64_t w_capacity_bytes)`
re-validates the layout and the FP16 scratch fit before dispatch (`w16 = [n][k]` uint16, row-major: row `j` is
output feature `j`, columns `i = 0..k-1` are input features).  One-element-short capacity is ineligible.

`bool dequant_dense_exl3_matrix_cpu(const uint8_t* blob, uint64_t blob_bytes, const DenseDequantLayout& lay,
uint16_t* w16, std::string& err)` is the CPU reference: it reconstructs the original-basis weight
`W = diag(suh) Hk inner Hn diag(svh)` (pack orientation `W[k][n]`, input features x output features) and stores it
transposed as `w16[j*k + i] = fp16(W[i*n + j])` via the tree's `f16_from_f32`.  It refuses null buffers, layout
errors and any blob byte-count mismatch.

`bool run_dense_exl3_matrix(const DensePromptRun& run, const Exl3DenseHooks& hooks, DenseRunStats& stats,
std::string* err)` fixes the order:

1. validate layout/geometry/scratch (`plan_dense_exl3_dequant`), required hooks and buffers;
2. zero rows (`rows == 0`) returns success with no resolve/dequant/GEMM (same contract as the expert path);
3. `resolve_dense(ctx, name, &blob, &bytes)` — null/short blob fails closed;
4. `dequant_dense_f16(ctx, blob, layout, w16, stream)` — **exactly once per matrix per call**, independent of
   `rows` (`stats.dequant_calls == 1`);
5. `gemm_f16(ctx, x, w16, y, rows, n, k, stream)` — the existing engine FP16 GEMM contract
   `Y[T,N] = X[T,K] . W[N,K]^T` (same signature as `Exl3PromptHooks::gemm_f16` and `Exl3EngineOps::gemm_f16`).

`make_host_dense_hooks(HostDenseCtx*)` provides the CPU reference hooks (bounded descriptor lookup + pack range
read, CPU dequant, scalar FP16->F32 reference GEMM) with exact call counters for dequant-once tests.

`make_exl3_dense_engine_hooks(Exl3DenseEngineAdapter*)` adapts the dense resolve/dequant hooks together with the
merged engine `Exl3EngineOps` FP16 GEMM callback (`prefill.cpp` `m.gemm.f16`) into the hook struct; no engine
main path is modified here (default paths unchanged).

## 3. Tests, negctls and node3 evidence

Host-only test fixture (deterministic canonical `UHX3PACK`, no weights/downloads) includes dense EXL3 matrices:

- `model.layers.0.self_attn.q_proj.weight`: 256x256, K=4 cb=2 (mul1)
- `model.layers.0.self_attn.k_proj.weight`: 256x512 rectangular, K=4 cb=2 (mul1)
- `model.layers.0.self_attn.v_proj.weight`: 128x256, K=3 cb=0 (3inst)
- `model.layers.0.self_attn.o_proj.weight`: 256x128, K=2 cb=1 (mcg)
- `model.layers.0.mlp.gate_proj.weight`: 128x128, K=1 cb=2 (mul1)
- `model.layers.0.mlp.up_proj.weight`: 128x128, K=8 cb=1 (mcg)
- `model.layers.0.half_step.proj.weight`: 128x128, k2=3 cb=2 (format-valid half-step; resolver must refuse)
- one raw `kind="dense"` F16 tensor (`model.layers.0.raw_dense_probe.weight`) proving the raw dense path is
  unchanged.

Positive results on node3 (`g++ -std=c++20 -O2 -Wall -Wextra -Werror`, `141 checks, 0 failed`): every matrix's
CPU dequant matches an independent CPU reference written directly from `docs/EXL3_PACK_FORMAT.md` §3.3-§3.5 with
`max_rel <= 3.2e-4` (gate `<= 1e-3`; independent-reference GEMM `max_rel <= 2.4e-4`, gate `<= 2e-2`);
`stats.dequant_calls == 1`, `gemm_calls == 1`, resolve/dequant/GEMM hook calls `1/1/1` per matrix; the
`Exl3EngineOps` adapter output is bitwise equal to the host path.

Runtime negctls (all refused fail-closed inside the same test): missing name, raw dense tensor name not treated
as EXL3, duplicate matrix name, half-step k2=3, non-128/zero/negative axes, wrong blob bytes, `type_id` mismatch,
`cb=3`, invalid `k2=9`, legacy directory schema, blob offset overflow, truncated/short blob at resolve, short
blob from resolve hook, missing hooks, null buffers, short FP16 scratch capacity, run/layout name and geometry
mismatches, hook failures, and CPU dequant short-blob/null-buffer refusals; zero rows does no work.

Planted compile-time negctls (compile `src/prefill/exl3_dense_dispatch.cpp` with each `-D` in
`include/strata/prefill/exl3_dense_dispatch.hpp`; each binary **exits rc=1** with the expected failing checks):

| Macro | Planted defect | Result |
|---|---|---|
| `STRATA_NEGCTL_EXL3_DENSE_ALLOW_HALFSTEP` | accepts half-step k2 | rc=1 (1 fail) |
| `STRATA_NEGCTL_EXL3_DENSE_ALLOW_BAD_GEOM` | accepts non-128/non-positive axes | rc=1 (5 fails) |
| `STRATA_NEGCTL_EXL3_DENSE_SKIP_BYTES` | skips exact byte-count check | rc=1 (1 fail) |
| `STRATA_NEGCTL_EXL3_DENSE_SKIP_TYPEID` | skips type_id consistency | rc=1 (1 fail) |
| `STRATA_NEGCTL_EXL3_DENSE_ALLOW_DUP_NAME` | returns first duplicate name | rc=1 (1 fail) |
| `STRATA_NEGCTL_EXL3_DENSE_SKIP_RANGE` | skips range/short-blob checks | rc=1 (3 fails) |
| `STRATA_NEGCTL_EXL3_DENSE_DEQUANT_PER_ROW` | dequantizes once per row | rc=1 (18 fails) |

Gates: `python3 tools/check_switches.py .` (852 == 852, no new switch) and
`python3 tools/check_doc_citations.py .` pass; existing host suites (W3 integration, prompt graph, loader) re-run
unchanged in the card scratch report.

## 4. Scope / next steps

- Host-only: no GPU/kernel implementation, no node2 commands, no engine loader wiring, no merge/done.  Device
  dequant/GEMM for dense EXL3 matrices can reuse the existing Wave32 dequant + FP16 GEMM hooks in a later card
  through `Exl3DenseHooks`.
- The half-step dense matrix path remains refused here (consistent with the expert prompt integration seam);
  supporting it requires the portable half-step decode kernel plus a `k2`-carrying layout.
- No `.codegraph/` index exists in this repo at card time; targeted `rg`/reads were used.
