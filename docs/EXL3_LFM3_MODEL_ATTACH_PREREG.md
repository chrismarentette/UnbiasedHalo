# FROZEN PREREG — UnbiasedHalo `1c3dab` [exl3-lfm3-model-attach]

Status: **FROZEN PREREG + rework landed on node3 (light edits + small host-only g++ test compiles; NO node2/GPU/
weights/downloads); node2 BUILD-slot full_compile prevalidation + gate NOT RUN.**  Branch
`feat/1c3dab-lfm3-model-attach` rebased onto main `cee29146e` (post `0de273` loader-host/dequant P1/P2 fixes and
post `bc7a5a` dense-EXL3 MLP full-path merge).  Worktree
`/home/ctmar/work/wt/unbiased-halo/1c3dab-lfm3-model-attach`; scratch
`/home/ctmar/scratch/unbiased-halo/1c3dab-lfm3-model-attach`.  No `.codegraph/` (targeted `rg`/reads).

Card: bounded attach of the canonical LFM3 pack loader host + scheduled blobs to the real LFM3 model engine path
(load config/model, wire dense+expert hosts) plus a fixed-subset/real-prefill parity harness and frozen one-command
scripted PREREG using the existing W1 `lfm3_q4.exl3pack` path **only if locally present (NO downloads)**.

## 1. Frozen source identity (one row per file; checked non-tautologically by the tool/tests)

| File | sha256 |
|---|---|
| `include/strata/prefill/exl3_lfm3_model_attach.hpp` | `356f7d68f18ee15b29fc2ef436d116119f50bcafeb6cfd5047addaa059e4f06a` |
| `src/prefill/exl3_lfm3_model_attach.cpp` | `4383cdc2316c79b241a98c7c7a3603565fa71733aeecd30f7db534b815526d76` |
| `include/strata/prefill/prefill.hpp` | `07ae92efd67a997176d053c06a099cfd22a038efbbbba07446c9a7e54e6a0741` |
| `src/prefill/prefill.cpp` | `c46f23dc9deae2ebb37f65799a1181c8f0dca9d6ce0526c98c59c48c37757895` |
| `tests/prefill/exl3_lfm3_model_attach_test.cpp` | `63e2e02f81289d930f4aedca8872232a6be6c189cbba11482ce94e1ecec12fd7` |
| `tools/exl3_lfm3_model_attach_probe.cpp` | `04ae0d4f5bf40ba08b23215e64053dffd79bebfde7380e56f0d14f70bd397e8e` |
| `tools/exl3_lfm3_model_attach.py` | `11102d5a114928855be76d0cec50f499e9ff634a23a921fe3893624a424806d3` |
| `tools/exl3_lfm3_model_attach_prereg.py` | `dfaa488abfec9df9ef760a7abbb82ae518eba00a6060d3ab936876c21a198707` |
| `tools/exl3_lfm3_model_attach_prevalidate.py` | `e5949020ad970dc75284596e6e8937b940da4585136df3c43efa9630ea6792d0` |
| `tools/exl3_lfm3_model_attach_phase.py` | `e304bdfe5691198c9b04dac04ddaf05f19d183305ac8d8b25a2585859c64a17e` |
| `tools/test_exl3_lfm3_model_attach.py` | `dc471abc4b7d00472352b0857f9eb0057fb9781d74ba04e40b146b0591b942a2` |
| `CMakeLists.txt` | `b912d3486da7118879d3e7d264b07cb3ec238f675d617c0fdf1e5c7fb8f4ea9b` |

## 2. Bounded attach contract

- **Config/model load:** `parse_lfm3_model_config` parses the canonical pack's embedded `config.json`
  (`model_type == "lfm3"`, required positive geometry integers, `norm_eps > 0` finite, optional
  `num_key_value_heads`/`head_dim`/`tie_word_embeddings`, `layer_types` exact length with
  `conv|full_attention|sliding_attention` values); rejects malformed/duplicate-key JSON fail-closed.  Dense geometry
  is derived from the config: `n_embd=hidden_size`, `q_dim=num_attention_heads*head_dim`,
  `kv_dim=num_key_value_heads*head_dim`, `n_ff=intermediate_size`; all four axes must be positive multiples of 128.
  The canonical loader validates family + embedded tokenizer before attach; attach additionally requires embedded
  config and tokenizer bytes.
- **Dense loader host + scheduled blobs:** `load_lfm3_model_attach()` builds `Exl3DenseLoaderHost` bindings for every
  configured layer from the config-derived geometry via the merged `exl3_dense_loader_host` /
  `exl3_dense_wiring` seam, then deterministically stages up to `max_scheduled_matrices=4` /
  `max_scheduled_bytes=16 MiB` matrix blobs (layer ascending, role ascending) as scheduled blobs.  The staged subset
  is bounded (no full-model host copy) and the resolve hook prefers the staged pointer; unstaged roles read from the
  pack file with exact descriptor bytes.
- **Expert host:** when the pack carries canonical `expert_layouts` (not expected for the LFM3 W1 dense pack), the
  attach builds `Exl3PrefillLayerBinding`s through `build_exl3_prefill_bindings` and wires `Exl3PrefillHost` with the
  host CPU reference resolve/dequant hooks; a dense-only LFM3 pack leaves the expert host zero-initialised /
  default-off.  `wire_lfm3_model_attach()` returns both engine-ready host structs; `bool Prefill::set_exl3_lfm3_attach()`
  is the engine attach API (calls existing `set_exl3_dense_prefill` and, only when present, `set_exl3_prefill`; clears
  a stale dense/expert host when the new attach omits it, and returns false without changing state on malformed
  attach).  Caller keeps the `Lfm3ModelAttach` alive for the Prefill lifetime.
- **Default-off / non-EXL3:** no host attached -> every existing path unchanged; a non-EXL3 layer with a dense host
  attached resolves `is_exl3=false` and `try_dispatch_dense_callsite` returns `handled=false` with zero EXL3 hook
  calls and bit-identical fallback output.
- **Fail-closed:** legacy/non-canonical packs, non-LFM3 config, missing config/tokenizer, malformed JSON, bad
  `layer_types`, non-128 geometry, mixed EXL3+raw-dense layouts, missing/ambiguous descriptors, short scheduled
  blobs, invalid expert layouts and non-EXL3 fallback misuse are refused.  No new environment switch (host attach is
  opt-in API).

## 3. Frozen numeric / invariant gates (NEVER relaxed; fix lands in code)

- Attach host parity (synthetic canonical LFM3 dense+expert fixtures): dequant **max_rel <= 1e-3**; FP16 GEMM /
  MLP sequence output **max_rel <= 2e-2**; dequant-once `dequant_calls == 1` per matrix per chunk and
  `gemm_calls == 1` per projection; repeat dispatch **bit-identical** (`w16` + `y`).
- Real LFM3 fixed subset/real-prefill parity (existing W1 `lfm3_q4.exl3pack` only, NO downloads): deterministic subset
  = first complete EXL3 MLP family (gate/up/down) + first complete attention family (q/k/v/o; same-layer fallback when
  only the MLP layer carries attention), <=8 matrices, <=16 MiB elements per matrix, <=64M total; selection fails
  closed if either family is unavailable.  **dequant <= 1e-3**, **GEMM <= 2e-2**, **MLP sequence <= 2e-2**, repeat
  bitwise, scheduled blob used for selected matrices (`scheduled_rows == matrices`), expert host absent on dense pack
  unless layouts exist.
- **Non-EXL3 bit-identical:** `memcmp`-identical fallback output vs baseline when no host or non-EXL3 layer; zero
  EXL3 hook calls; `try_dispatch_dense_callsite(nullptr, ...)` yields `handled=false`.
- **Fail-closed negctls:** 12 named runtime cases (`missing_pack`, `truncated_pack`, `malformed_config_json`,
  `non_lfm3_config`, `missing_config_key`, `layer_types_invalid`, `invalid_geometry_non128`, `missing_tokenizer`,
  `mixed_layout`, `bad_expert_layout`, `short_scheduled_blob`, `missing_descriptor`) and 4 planted compile macros
  (`STRATA_NEGCTL_EXL3_LFM3_ATTACH_ALLOW_NON_LFM3`, `..._SKIP_LAYER_TYPES`, `..._SKIP_SCHEDULED`,
  `..._SKIP_EXPERT_HOST`) each binary exits **rc=1**.
- **Switches:** `python3 tools/check_switches.py .` PASS **852 registered == 852 reads, ceiling 852, zero new env
  switches**.  **Docs:** `python3 tools/check_doc_citations.py "$PWD"` PASS.
- **Evidence levels:** node3 lightweight prevalidation receipt (`compile_mode="lightweight_node3_prevalidation"`,
  `admission_ready=false`) records py_compile/unit tests/switches/docs/dry-run/synthetic receipt negctls/fail-closed
  pack checks.  Gate admission requires a fresh **`compile_mode="full_compile"`, `ok=true`,
  `admission_ready=true`** receipt from the node2 BUILD slot plus a cold review before any node2 BUILD/GPU admission.

## 4. Frozen gate receipt schema (validator `tools/exl3_lfm3_model_attach.py`)

- `model_config`: `{model_type:"lfm3", n_embd, q_dim, kv_dim, n_ff, num_hidden_layers}` all positive ints.
- `host_parity`: `{ok:true, dequant_max_rel<=1e-3, gemm_max_rel<=2e-2, dequant_once:true, repeat_bitwise:true,
  matrices:M>=3, chunks:C>=1, dequant_calls:M*C, gemm_calls:M*C}`.
- `real_lfm3_subset`: skipped `{ok:true, skipped:true, reason:"..."}` OR present
  `{ok:true, skipped:false, max_dequant_rel<=1e-3, max_gemm_rel<=2e-2, max_mlp_rel<=2e-2, repeat_bitwise:true,
  non_exl3_bit_identical:true, matrices:M in 1..8, chunks:C>=1, dequant_calls:M*C, gemm_calls:M*C,
  sequences:[{layer, ok:true, repeat_bitwise:true, mlp_rel<=2e-2}...] non-empty}`; note MLP sequences carry their
  own chunks/counters (3 matrices x chunks = 6/6 for 2 chunks) while the subset matrix table reports chunks=1.
- `non_exl3_bit_identical:true`; `fail_closed_negctls:{ok:true, all_rc1:true, runtime:[...12...],
  planted:[...4 rc1...]}`; `switches:{pass:true, registered:852, ceiling:852}`; `doc_citations:{pass:true}`;
  `prevalidation:{ok:true, admission_ready:true, compile_mode:"full_compile", script_sha256:<64hex>}`;
  `gpu_gate_receipt:{exit_code:0, samples_n>=1, psi_mem_avg10_max<=5.0, mem_available_min_gib>=2.0}`;
  `outer_gpu_gate_receipt:"exl3-lfm3-model-attach--driver-all.json"`.
- Validator is **falsy-zero safe** (`max_rel == 0.0` accepted) and refuses truncated JSON, missing/None fields
  (including missing/wrong `outer_gpu_gate_receipt`), non-finite (`NaN`/`Inf`) or negative metrics, threshold
  exceedance, wrong matrix*chunks counters, missing/extra named negctls, non-bit-identical/non-scheduled real subset
  (`scheduled_rows != matrices`), non-full_compile admission, and PSI/mem failures.

## 5. One-command scripted pass + prevalidation plan

- Inner phases: `tools/exl3_lfm3_model_attach_phase.py --phase host-parity|subset|gate`.
- One-command driver (node2 only, wrapper receipt `exl3-lfm3-model-attach--driver-all.json`):

```bash
ssh node2 'timeout --kill-after=5 1800 python3 ~/house/jigs/node2-run.py --mode script --max-jobs 4 --timeout 1500 -- python3 ~/house/jigs/gpu_gate.py --gate exl3-lfm3-model-attach --phase driver-all --out ~/scratch/house/node2-gpu-gates -- python3 <NODE2_ROOT>/tools/exl3_lfm3_model_attach_prereg.py --window-ack <GO-id> --stage all --work /tmp/exl3_lfm3_model_attach_node2 --gate-out ~/scratch/house/node2-gpu-gates'
```

- Driver phases: `build` (g++ host attach test + 4 planted negctls + probe, node2 BUILD slot) -> `host-parity` ->
  `real-lfm3-subset` (conditional existing W1 `lfm3_q4.exl3pack` path only; absent => explicit skip receipt with
  reason, never a fake pass) -> `gate` (aggregate + validator + switches 852 + doc citations + gpu_gate PSI/mem).
  `--prevalidate` runs build/host-parity/subset + unit tests/prep validation/switches/docs and writes
  `prevalidation_receipt.json` (`compile_mode="full_compile"`, `ok=true`, `admission_ready=true`, driver sha256).
- Node3 light host-only evidence (small g++ test/probe/planted-negctl compiles, no node2/GPU/weights):
  `python3 -m unittest tools.test_exl3_lfm3_model_attach -v`; host attach test + 4 planted negctls rc1;
  synthetic canonical LFM3 probe parity; `python3 tools/exl3_lfm3_model_attach.py --phase dry-run --pack
  <synthetic lfm3.exl3pack>`; `python3 tools/exl3_lfm3_model_attach_prevalidate.py` writes the lightweight
  script-sha-keyed receipt under `~/scratch/unbiased-halo/1c3dab-lfm3-model-attach/prevalidation/` +
  `~/house/receipts/prevalidation/` (both validator scripts emit `compile_mode="lightweight_node3_prevalidation"`,
  `admission_ready=false`; only the node2 BUILD-slot driver emits `compile_mode="full_compile"`,
  `admission_ready=true`).
- Resource safety: host-only parity; no weights/model downloads, no live/prod changes; node2 prevalidation/gate
  obeys BUILD vs MEASURE isolation per `deploy/prompts/goal-loop.md`; abort on PSI memory avg10 >5.0 or
  MemAvailable <2.0 GiB; teardown `/tmp/exl3_lfm3_model_attach_*`; receipts under `--gate-out`.
