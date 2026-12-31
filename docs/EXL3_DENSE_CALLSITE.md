# EXL3 dense-projection call-path integration (card `exl3-dense-callsite`)

Status: **node3 prep: prefill.cpp dense call-site adapter + host tests/negctls + updated frozen PREREG landed;
device/compile gates NOT RUN on node2** (node3 heavy compiles paused by manager).  Built on commit `29ad7b3b0`
(card `40a95b`, `docs/EXL3_DENSE_WIRING.md`).  No node2 GPU/weights/downloads, no live/prod change, no merge/done.

## 1. What this adds

`include/strata/prefill/exl3_dense_callsite.hpp` + `src/prefill/exl3_dense_callsite.cpp`:

- `try_dispatch_dense_callsite(host, layer, role, x, y, rows, ldx, ldy, w16, cap, stream, ops, stats,
  handled, err)`:
  - `host == nullptr` → `handled=false`, success (default-off: existing path untouched);
  - host attached, `resolve_dense_prefill_layer()` says layer is not EXL3 dense → `handled=false`, success
    (non-EXL3 layers keep the existing native/bf16 path bit-identical, EXL3 hooks untouched);
  - host attached, layer is EXL3 dense → validated host hooks + role binding, nonzero padded `ldx`/`ldy`
    refused fail-closed (GEMM contract is contiguous `[T][K]`/`[T][N]`), dispatch resolve → dequantize **once**
    per chunk → existing FP16 GEMM callback (`Exl3EngineOps::gemm_f16`), `handled=true`;
  - missing role/hook/binding/scratch/null buffers on an EXL3 layer fail closed, never fall back to native.

`src/prefill/prefill.cpp` / `include/strata/prefill/prefill.hpp`:

- `Prefill::set_exl3_dense_prefill(const exl3::Exl3DensePrefillHost&)` + `exl3_dense_host_` preserved across
  `reset()`/`init()` (default null = off).
- Per-layer validation/resolution (`validate_dense_prefill_host`, `resolve_dense_prefill_layer`) and a
  `dense_proj` call-site wrapper: QSA attention dense projections `attn_k.weight`/`attn_v.weight`/
  `attn_q.weight`/`attn_output.weight` now try `try_dispatch_dense_callsite` for roles AttnK/AttnV/AttnQ/AttnO,
  falling back to the untouched `native_proj(m.gemm, w, X, Y, TT, nm, e, ldy, ldx)` path when `handled=false`.
  Weight lookups use `need_proj`/`req_proj` so EXL3 dense layers do not require a native GGUF `WeightRef` for
  those four projections; non-EXL3 layers still require all of them exactly as before.
- `Gemm::f16` is passed as `Exl3EngineOps::gemm_f16`; the FP16 weight scratch reuses `m.gemm.scratch()` /
  `scratch_elems()*2` bytes (capacity checked fail-closed by the seam).
- `src/prefill/exl3_dense_callsite.cpp` + `exl3_dense_callsite.hpp` added to `strata_prefill`; CMake registers
  `exl3_dense_callsite_test` (runs the source-wiring check against `src/prefill/prefill.cpp`).

## 2. Host tests and planted negctls

`tests/prefill/exl3_dense_callsite_test.cpp` (no GPU/weights/downloads) builds a deterministic canonical
`UHX3PACK` fixture with layer 0 attention q/k/v/o EXL3 dense matrices (128/256 axes, K=4 mul1 / K=3 3inst /
K=2 mcg / rectangular) and layer 1 raw `kind="dense"`.

- Positive roles: `handled=true`, `dequant_calls==1`, `gemm_calls==1`, hook counts 1/1/1, dequant parity
  `<=1e-3` vs independent reference (docs/EXL3_PACK_FORMAT.md §3.3-§3.5), GEMM parity `<=2e-2`;
  `ldx/ldy` nonzero refused; missing role/hook/binding/short scratch/null buffers refused fail-closed;
  zero rows validates config and does no resolve/dequant/GEMM.
- Non-EXL3: raw-dense layer 1 with host attached → `handled=false`, resolve/dequant/GEMM counters 0, fallback
  output **bit-identical** to baseline; `host==nullptr` default-off `handled=false`; raw dense pack bytes
  unchanged.
- Source-wiring check asserts `prefill.cpp` defines `Prefill::set_exl3_dense_prefill`, calls
  `try_dispatch_dense_callsite`, validates/resolves the dense host, gates dispatch on per-role
  `dense_callsite_role_active` presence (partial-family fallback), routes QSA q/k/v/o and shared-expert MLP
  gate/up/down dense projections through `dense_proj`, preserves the `native_proj` fallback, and stores the host
  across reset/init.  Partial-family tests verify attention-only and MLP-only bindings fall back bit-identically
  for absent roles while active roles still dispatch EXL3.
- Planted negctls (each compiled separately; MUST exit rc=1):
  `STRATA_NEGCTL_EXL3_DENSE_CALLSITE_FALLBACK_ON_EXL3`,
  `STRATA_NEGCTL_EXL3_DENSE_CALLSITE_ALLOW_STRIDES`,
  `STRATA_NEGCTL_EXL3_DENSE_CALLSITE_DEQUANT_PER_ROW`,
  `STRATA_NEGCTL_EXL3_DENSE_CALLSITE_SKIP_HOST_VALIDATE`,
  `STRATA_NEGCTL_EXL3_DENSE_CALLSITE_MLP_FALLBACK`.

## 2b. Scope and fail-closed constraints (d27fd4 review)

- **Call-site scope:** prefill.cpp wires QSA attention dense projections `attn_k/v/q/output.weight` (roles
  AttnK/AttnV/AttnQ/AttnO) and the MLP dense projections `ffn_gate_shexp.weight` / `ffn_up_shexp.weight` /
  `ffn_down_shexp.weight` (roles MlpGate/MlpUp/MlpDown; canonical pack names `mlp.shared_expert.{gate,up,down}_proj[.weight]`
  added to the classifier alongside `feed_forward.w{1,3,2}` / `mlp.{gate,up,down}_proj`).  Other dense weights
  (conv/ssm/indexer/norms/router/attn gate_proj) remain native/bf16 and are not dense EXL3 projection roles.
- **Padded strides:** nonzero `ldx`/`ldy` are refused fail-closed.  With `STRATA_PF_PAD=1` + `STRATA_PF_GEMM=1` at
  `T>=64`, `attn_output` passes `ldx=ld_a=ZV+ZV_PAD`; an EXL3 dense layer aborts with the explicit padded-stride
  error (no native fallback for EXL3 dense weights).  Contiguous-copy handling is a follow-up; these opt-in
  switches are documented unsupported for EXL3 dense layers.
- **Scratch / stream:** prefill.cpp uses `m.gemm.scratch()` with capacity `scratch_elems()*2` (64 MiB at
  `GEMM_SCRATCH=32M` elems).  A matrix whose FP16 image exceeds that fails closed at runtime (no dynamic
  fallback); the dequant hook must write `w16` in stream order on `m.cs` (`Gemm::native` shares that scratch on
  the same stream).
- **Prevalidation admission:** `tools/exl3_dense_wiring_prevalidate.py --from-existing` (node3 compile pause)
  writes `compile_mode=from_existing_node3_binaries`, `admission_ready=false` and `ok=false` whenever a compile
  check was deferred; pipeline admission requires a fresh `full_compile` receipt (`ok=true`,
  `admission_ready=true`) from the node2 BUILD slot.

## 3. Node2 gate (frozen in root `PREREG-node2.md`; NOT RUN)

`tools/exl3_dense_wiring_prereg.py` `build`/`tiny-parity` now compile and run `exl3_dense_callsite_test` plus
the 5 callsite negctls alongside the 40a95b wiring test/6 negctls and tiny synthetic device gate; conditional
real-LFM3 W1 `exl3_4.0bpw` subset remains no-download/skip-if-absent.  Full compile/prevalidation runs in the
node2 BUILD slot; node3 compile pause means the callsite test binary/negctls are built there.  No node2 GPU/perf
claim is made by this card.
