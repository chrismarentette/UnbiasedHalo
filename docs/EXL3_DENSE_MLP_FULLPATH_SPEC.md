# Spec — dense-EXL3 MLP full-path integration beyond `ea35cb` callsite (card `ea35cb-dense-mlp-fullpath`, prep only)

Status: **SPEC + frozen PREREG draft + prevalidation plan only** (node3 light edits/RO; NO implementation, NO heavy
compile, NO node2 GPU/weights/downloads, NO merge/done).  Baseline commit `5185101ab` (`ea35cb` rework:
QSA q/k/v/o + shared-expert MLP `ffn_gate/up/down_shexp.weight` call-path wiring via `dense_proj`).

## 1. Baseline facts (grounded in tree at `5185101ab`)

- Merged host seams: `exl3_dense_dispatch.*` (single matrix resolve/validate/dequant-once/FP16 GEMM), `exl3_dense_wiring.*`
  (layer/role binding classifier: `self_attn.{q,k,v,o}_proj`, `feed_forward.w{1,3,2}`, `mlp.{gate,up,down}_proj`,
  `mlp.shared_expert.{gate,up,down}_proj`; geometry/bias/mixed/partial/ambiguous fail-closed; host hooks
  `resolve_dense`/`dequant_dense_f16`; scheduled-blob path), `exl3_dense_callsite.*` (`try_dispatch_dense_callsite`
  default-off, per-role `dense_callsite_role_active` gate, padded-stride refusal, fail-closed hooks/scratch).
- `prefill.cpp` at `5185101ab`: `Prefill::set_exl3_dense_prefill` + `exl3_dense_host_`; per-layer dense host
  validation/resolution; `dense_proj` wrapper routes present EXL3 roles through `try_dispatch_dense_callsite`
  (`Gemm::f16` callback, `m.gemm.scratch()` / `scratch_elems()*2` = 64 MiB at GEMM_SCRATCH=32M); QSA attention
  q/k/v/o and MoE shared-expert MLP gate/up/down are wired; non-EXL3/absent roles use untouched `native_proj`.
- **Gap beyond `ea35cb` (what "full-path" means here):**
  1. No production host builder attaches a canonical `uh-exl3-pack` v1 (`Exl3Pack`) to `Prefill` for MLP dense
     projections: `Exl3DensePrefillHost` bindings/hooks are supplied by caller/tests only.  No loader/staging path
     feeding `scheduled_blob`/bytes into `dispatch_dense_projection` for dense MLP matrices (seam supports it,
     prefill call-site does not pass it).
  2. No GPU/device `dequant_dense_f16` hook for dense MLP matrices: only CPU reference dequant exists
     (`exl3_dense_dispatch.cpp`), and the Wave32 dense tiny gate kernels live only in
     `tests/hip/exl3_dense_tiny_gate.cu`, not a production kernel/hook.
  3. No end-to-end MLP-sequence host/device parity test (gate → up → swiglu_pair → down, per chunk) through the
     canonical pack loader, staged/scheduled blobs, and prefill call path; current callsite test covers per-role
     inference GEMMs with CPU hooks and synthetic fixture.
  4. Prefill MLP path still forces contiguous `ldx/ldy=0` and uses shared `m.gemm.scratch()` with hard fail above
     64 MiB; full-path must define/freeze staged/scheduled blob + scratch handling without changing non-EXL3
     arithmetic or adding env switches.

## 2. Scope of the follow-up implementation card (quality-neutral / bit-preserving)

In scope (bounded, host + tiny device parity; no full-model perf claim):
- **Loader host (`include/strata/prefill/exl3_dense_loader_host.hpp`, `src/prefill/exl3_dense_loader_host.cpp`):**
  build validated `DenseLayerBinding`s for every layer from an existing canonical `Exl3Pack` (using merged
  `resolve_dense_layer_binding`), construct `Exl3DensePrefillHost` with resolve hook reading from the pack (bounded
  range/pre-staged buffer; no downloads), support engine-scheduled blob pointers via explicit `scheduled_blob`/
  `scheduled_blob_bytes` passed from prefill into `try_dispatch_dense_callsite`/`dispatch_dense_projection`; refuse
  missing/short/corrupt/overlapping/partial–mixed layouts fail-closed.
- **Device dense dequant hook (`src/kernels/exl3_dense_dequant_f16.cu` + header declaration):** one stream-ordered
  capture-safe call per matrix reconstructing EXL3 MLP matrix into FP16 engine row layout `w16[n][k]` (same math as
  CPU reference / tiny gate: Wave32 inner reconstruct + Hadamard-128/suh/svh finish; gate/up/down roles), writing
  directly to caller `w16` scratch on `m.cs` (shared `Gemm::scratch` discipline); no new arithmetic/fusion or
  quantization; hook failure fails closed.
- **Prefill MLP full-path wiring:** pass staged/scheduled dense MLP blobs into `dense_proj` for the three MLP roles
  (`MlpGate`/`MlpUp`/`MlpDown`) alongside QSA O with per-role presence gate and untouched `native_proj` fallback
  for non-EXL3/absent roles; preserve `swiglu_pair` and GEMM accumulation order exactly; keep default-off behavior
  when no host attached (bit-identical non-EXL3 path); document scratch/staging limits and fail-closed behavior.
- **Tests and gates:** host full-path test (`tests/prefill/exl3_dense_mlp_fullpath_test.cpp`) + planted negctls;
  device tiny gate (`tests/hip/exl3_dense_mlp_fullpath_gate.cu`); node2 one-command PREREG driver
  (`tools/exl3_dense_mlp_fullpath_prereg.py`) wrapping `node2-run.py` + `gpu_gate.py`; conditional real-LFM3 subset
  on existing W1 `exl3_4.0bpw` canonical pack when locally present (NO downloads); prevalidation tooling with
  script-sha-keyed full_compile receipt.

Out of scope / unchanged:
- No cross-model quant change, no downloads/requantization, no new env switch (**switches must stay 852==852**; host
  attach is opt-in API, not env), no changes to attention/GDN/conv/router/indexer/norm/attn-gate dense paths, no
  changes to expert v8 paths, no threshold relaxation, no merge/done by prep card, no node2 GPU/perf claims.
- Padded-stride path (`STRATA_PF_PAD=1` + `STRATA_PF_GEMM=1` `attn_output` `ldx=ZV+ZV_PAD`) remains documented
  fail-closed unless explicitly handled in a separate card; MLP projections are contiguous `ldx/ldy=0`.

## 3. Quality-neutral / bit-preserving invariants (frozen)

1. **Non-EXL3 bit-identical:** with no dense host attached or layer/role not EXL3-active, `native_proj(m.gemm, w, X,
   Y, TT, nm, e, ldy, ldx)` executes unchanged; host parity test must assert `memcmp` bit-identical output vs
   pre-change baseline and zero EXL3 hook calls for non-EXL3/partial-family-absent roles.
2. **EXL3 MLP sequence arithmetic unchanged:** gate/up (`MlpGate` k=n_embd,n=n_ff; `MlpUp` same), existing
   `swiglu_pair(sgate, sup, sh_h)` then down (`MlpDown` k=n_ff,n=n_embd) -> `m.shared`; only the weight source
   changes (EXL3 dense matrix -> dequant-once FP16 row layout -> existing FP16 GEMM callback `Gemm::f16`).  No
   fusion/reordering/fast-math/quantization changes.
3. **Parity thresholds (frozen, unrelaxed):** host dequant vs independent reference (`exl3_ref.weight` /
   independent C++ reference) **max_rel <= 1e-3**; host MLP GEMM/out (gate/up/down & combined swiglu MLP output)
   **max_rel <= 2e-2**; device-vs-host **max_rel <= 5e-3**; repeat dispatch **bit-identical** (`w16` + `y`).
4. **Dequant-once:** exactly **1** dequant call per selected matrix per layer per chunk (independent of tokens T),
   `gemm_calls == 1` per projection invocation; counters measured via hook stats and asserted in receipts/tests.
5. **Fail-closed:** missing/short/corrupt descriptor/pack, geometry mismatch, non-128/half-step, mixed EXL3+raw
   dense, partial role/layer layouts, duplicate/ambiguous alias/overlap, matrix bias, unsupported hooks, short FP16
   scratch, short scheduled blob, padded strides, non-EXL3 host malformed hooks -> refusal with non-zero/error;
   compiled planted negctls MUST exit rc=1.
6. **Switches/doc gates:** `python3 tools/check_switches.py .` PASS **852 registered == 852 reads, ceiling 852, zero
   new switches**; `python3 tools/check_doc_citations.py "$PWD"` PASS.

## 4. Planned host/device tests and negctls (implementation card)

- Host (`exl3_dense_mlp_fullpath_test.cpp`): canonical synthetic `UHX3PACK` fixture with MLP `mlp.shared_expert.
  {gate,up,down}_proj` (+ attention roles) built through loader host; full MLP sequence parity vs independent CPU
  reference (dequant <=1e-3, GEMM/out <=2e-2), dequant-once counters across 2 chunks, repeat bit-identical,
  scheduled-blob path honored and short scheduled blob refused, partial-family/non-EXL3 bit-identical fallback,
  fail-closed runtime negctls; planted macros (at least: allow bad geometry, allow mixed/partial, skip range/short
  blob, dequant-per-row, MLP fallback, skip host validation, accept half-step) each rc=1.
- Device (`exl3_dense_mlp_fullpath_gate.cu --stage tiny`, gfx1151): 128x128/128x256/256x128 synthetic MLP
  gate/up/down through loader host -> device dense dequant-once hook -> FP16 GEMM -> swiglu -> down; device-vs-host
  <=5e-3, dequant_calls==matrices (3 per layer per chunk), gemm_calls==matrices, fail-closed negctls; capture-safe
  host-prep separation documented; writes JSON receipt.
- Real LFM3 subset: reuse deterministic `tools/exl3_dense_lfm3_subset.py` selection (<=8 layers/<=8 dense
  projections incl MLP candidates, independent `exl3_ref.weight` parity, repeat bitwise, negctls) on existing W1
  `lfm3_q4.exl3pack` only if locally present; absent -> explicit skip receipt with reason, NO download.

## 5. Prevalidation plan and one-command scripted pass

- Prep tool (this card): `tools/exl3_dense_mlp_fullpath.py --phase dry-run` prints frozen plan/baseline sha256s;
  `--phase prevalidate` runs py_compile + unit tests (`tools/test_exl3_dense_mlp_fullpath.py`, no skips), switches
  852 + doc citations, spec/PREREG presence, baseline hashes, synthetic gate receipt round-trip/falsy-zero
  (`max_rel=0.0`) + truncated/missing-field/threshold/negctl/PSI/admission/non-EXL3-bit-identical negctls, and
  writes a script-sha-keyed **prep** receipt (`compile_mode=lightweight_node3_prep_validation`,
  `implementation_status=spec_only`, `admission_ready=false`) under scratch `prevalidation/` and
  `~/house/receipts/prevalidation/`.  `--phase gate --receipt <json>` validates the future implementation gate
  receipt fail-closed.
- Implementation card prevalidation (node2 CPU BUILD slot): parallel `BUILD_JOBS=30` compile of host fullpath test +
  planted negctls + probe/loader + tiny device gate; run unit tests/switches/docs/dry-run/full synthetic roundtrip;
  emit fresh **`compile_mode=full_compile`, `ok=true`, `admission_ready=true`** script-sha-keyed receipt before any
  gate admission.
- One-command gate (implementation card, not run here): `tools/exl3_dense_mlp_fullpath_prereg.py --window-ack
  <GO-id> --stage all` wrapping phases `build` / `host-parity` / `device-tiny` / `real-lfm3-subset` / `gate` via
  `node2-run.py` + `gpu_gate.py --gate exl3-dense-mlp-fullpath`, PSI memory avg10 <=5.0 / MemAvailable >=2.0 GiB
  preflight+monitor abort, `/tmp/exl3_dense_mlp_fullpath_*` teardown, receipts under `--gate-out`, no downloads.

## 6. Risks / decisions to freeze before implementation

- Staged blob ownership/lifetime across `StreamAll`/ring refills (resolve hook must guarantee blob valid until dequant
  completes on compute stream; scheduled pointer preferred, per-expert/ring event discipline like expert path).
- Scratch concurrency: `m.gemm.scratch()` is shared with `Gemm::native`/`f16`; dense dequant must run stream-ordered
  on `m.cs` before its GEMM and never overlap another user; >64 MiB matrices fail closed (no dynamic fallback) unless
  a bounded scratch owner is added with explicit capacity checks and bit-preserving tests.
- Device hook capture safety (host prepare zone: loader resolution/copies; capture zone only kernels/buffers) if
  prompt graph capture later wraps MLP dense projections.
- Keep compatibility with existing `exl3_dense_callsite` per-role gate and partial-family fallback semantics.
