# FROZEN PREREG — UnbiasedHalo `c61cf3` [exl3-qfn-synthetic-fullpath]

Status: **FROZEN PREREG + prep landed on node3 (light edits + host-only small g++ probe smoke compile in scratch;
NO node2 GPU/heavy compile, NO real QFN weights, NO downloads); node2 BUILD-slot full_compile prevalidation + gate
NOT RUN.**  Branch `feat/c61cf3-qfn-synthetic-fullpath` off `main abccf2379` (post `30685a` realprefill parity
merge).  Worktree `/home/ctmar/work/wt/unbiased-halo/c61cf3-qfn-synthetic-fullpath`; scratch
`/home/ctmar/scratch/unbiased-halo/c61cf3-qfn-synthetic-fullpath`.  No `.codegraph/` in this repo (targeted
`rg`/reads only).

Card: **synthetic QFN/qwen4exp canonical pack loader->dense wiring fullpath parity harness** (no real QFN weights,
no downloads, no perf claim).  Builds on the merged `965fc1` QFN structural validator (`tools/exl3_qfn_validate.py`,
`make_qfn_fixture`), the merged canonical loader (`src/core/exl3_loader.cpp`), dense loader host
(`exl3_dense_loader_host.*`), dense wiring seam (`exl3_dense_wiring.*`), independent numpy reference
(`tools/exl3_ref.py`), and the `30685a` PREREG/prevalidation pattern.

## 1. Frozen source identity (one row per file; checked non-tautologically by tool/tests)

| File | sha256 |
|---|---|
| `tools/exl3_qfn_fullpath_probe.cpp` | `da0d6fcf13cf15a24ee0973bdcc9554405c905bfbad03bc0cffdefd7c821cff9` |
| `tools/exl3_qfn_fullpath.py` | `5b835d78534dc590e423557cb665aec0b30ab589e5a629fdc553fdba0a57abbd` |
| `tools/exl3_qfn_fullpath_phase.py` | `fccfbce1d50a4b6a40e2b5a269bbd827edd5db9d78f1b022402d69088906d3b9` |
| `tools/exl3_qfn_fullpath_prereg.py` | `57d3ad59be5f172ced07f43ed28c99f0a5ff7f0bd40b51505b350a0dd719115a` |
| `tools/exl3_qfn_fullpath_prevalidate.py` | `a8008208f7fe08eff4354fbd88113a3588a0893893c8effb34e8436e6cf91e2e` |
| `tools/test_exl3_qfn_fullpath.py` | `84268b776409fd62f2b54f7b431dcee19d499c0ec0ee951db3348d5a783fd295` |

Baseline commit `abccf2379`; upstream seams consumed unchanged (no product code / switch changes in this card):
`include/strata/prefill/exl3_dense_loader_host.hpp`, `src/prefill/exl3_dense_loader_host.cpp`,
`include/strata/prefill/exl3_dense_wiring.hpp`, `src/prefill/exl3_dense_wiring.cpp`,
`src/prefill/exl3_dense_dispatch.cpp`, `src/core/exl3_loader.cpp`, `tools/exl3_pack.py`, `tools/exl3_ref.py`,
`tools/exl3_qfn_validate.py`.

## 2. Frozen deterministic synthetic QFN fixture (`--phase fixture`)

- **No real weights, no downloads.**  `make_qfn_fullpath_fixture` writes a deterministic QFN-shaped canonical
  `UHX3PACK` v1 (`family=qwen4exp`, `architectures=["Qwen4ExpForCausalLM"]`, flat or nested `text_config`) using
  `exl3_qfn_validate.qfn_config()` geometry: `hidden_size=256`, `moe_intermediate_size=128`, `vocab_size=128`,
  `num_attention_heads=4`, `num_key_value_heads=2`, `head_dim=64`, `num_hidden_layers=2`, `num_experts=2`,
  `layer_types=["linear_attention","full_attention"]`, `tie_word_embeddings=false`.
- **Frozen fixture bytes/sha256 (flat config):** `726788` bytes, sha256
  `7c66c1a7ec0723d4a0e7e385949ae9b5b3d741a2fb30ed44cb3c0bf44f2cfbac` (rebuilt twice and required byte-identical;
  embedded tokenizer.json BPE aux, config.json aux, EXL3 token embedding ring table K=2 mul1, PLE n-gram table
  K=2 mul1, 2-expert v8 mixed-rate expert layout per layer, dense norms/router/indexer/linear-attn surfaces).
- **Fixed EXL3 dense subset = 2 layers / 10 matrices, all K=4 mul1 (k2=8, cb=2), finite deterministic FP16
  scale vectors (no NaN/Inf payload bits):**
  - layer 0 (`linear_attention`): `model.layers.0.mlp.shared_expert.{gate,up,down}_proj` (3 matrices; MLP family);
  - layer 1 (`full_attention`): `model.layers.1.self_attn.{q,k,v,o}_proj` (4 matrices; attention family, shapes
    q 256x256, k/v 256x128, o 256x256) + `model.layers.1.mlp.shared_expert.{gate,up,down}_proj` (3 matrices);
  - remaining `lm_head` (K=4 mul1) is present for QFN structural validation but is NOT in the dense wiring subset.
  - Each fixed EXL3 layer has no raw `kind="dense"` tensor matching a dense-projection role suffix, so the merged
    loader-host mixed-layout/partial-family checks are satisfied honestly (asserted by unit test).
- Fixture is structurally validated by `tools/exl3_qfn_validate.py` (family `qwen4exp`, 2 layers, 2 expert
  layers, 11 EXL3 matrices, structural-only; no real weight claim).

## 3. Frozen loader->dense wiring path (`tools/exl3_qfn_fullpath_probe.cpp`)

- **Canonical loader:** `load_exl3_pack(pack_path, pack, err)` must accept the synthetic QFN pack and
  `model_config.model_type == "qwen4exp"` (non-`qwen4exp` refused).
- **Loader host:** `build_exl3_dense_loader_host(pack, {{0,geom},{1,geom}}, host, err)` with geometry from QFN
  config `n_embd=256, q_dim=256, kv_dim=128, n_ff=128` resolves both layers via `resolve_dense_layer_binding`
  (blob range, half-step, mixed, partial, overlap, bias, geometry fail-closed).
- **Hooks + scheduled blob:** `make_exl3_dense_loader_host_hooks(&host)`; the first fixed matrix
  (`model.layers.0.mlp.shared_expert.gate_proj`) is resolved via `exl3_dense_loader_resolve_blob` and staged via
  `exl3_dense_loader_stage_blob`; every dispatch consults `scheduled_dense_blob` and passes the scheduled pointer
  when present (scheduled preferred over host resolver; `scheduled_used == true` for the staged row,
  `scheduled_lookup_calls >= 20` across positive + repeat rows).
- **Dispatch:** each of the 10 matrices is dispatched through `dispatch_dense_projection(run, hooks, ops, &stats)`
  with the merged CPU reference dequant hook (`dequant_dense_exl3_matrix_cpu`) and an independent FP16 GEMM
  callback (float32 accumulation in fixed `(t,n,k)` order, `T = rows = 2`, `Y[T,N] = X[T,K] . W[N,K]^T`),
  writing FP16 engine row-layout `w16[n][k]`, exact FP16 `x[rows][k]` and F32 `y[rows][n]`.
- **Dequant-once + repeat:** per matrix per dispatch `stats.dequant_calls == 1`, `stats.gemm_calls == 1`, host
  dequant delta `== 1`, GEMM callback `calls == 1` with exact `(T,N,K)` geometry; the whole per-matrix dispatch
  is repeated with fresh buffers and requires bit-identical `w16` and `y` (`memcmp`).
- **Independent numpy reference parity (`tools/exl3_ref.py::weight`, fp16 codebook):** `dequant max_rel <= 1e-3`
  and GEMM/out `max_rel <= 2e-2` per matrix (`max|a-b| / max(max|b|, 1e-12)`, falsy-zero safe).

## 4. Frozen numeric / invariant gates (NEVER relaxed; fix lands in code)

- **Host parity thresholds:** per matrix and aggregate `dequant max_rel <= 1e-3`, `gemm max_rel <= 2e-2`;
  receipt must record `max_dequant_rel`, `max_gemm_rel` finite and within threshold, all 10 rows `ok=true`.
- **Dequant-once counters:** `host_parity.dequant_calls == gemm_calls == expected_calls == 10` (one dequant + one
  GEMM per matrix for one chunk; sum of row counters `== 10`; each row `dequant_calls == 1`, `gemm_calls == 1`).
- **Repeat bitwise:** every row `repeat_bitwise == true`, `host_parity.repeat_bitwise == true`.
- **Scheduled path:** `host_parity.scheduled_used == true`, `probe.scheduled_lookup_calls >= 1`.
- **Fail-closed runtime negctls (16 named, each must be refused inside the probe):**
  `missing_pack`, `truncated_pack`, `missing_matrix`, `short_blob`, `corrupt_descriptor`, `geometry_mismatch`,
  `mixed_layout`, `partial_role`, `ambiguous_overlap`, `bias_unsupported`, `short_scratch`, `short_scheduled_blob`,
  `missing_hooks`, `half_step`, `non_qwen4exp`, `malformed_layer_geometry`.
- **Planted negctls (8 binaries compiled with `-D...`, each MUST exit rc=1; each `ok=true, rc=1` in receipt):**
  `STRATA_NEGCTL_EXL3_QFN_FULLPATH_{ALLOW_BAD_GEOM,ALLOW_MIXED,SKIP_RANGE,SKIP_SHORT_BLOB,DEQUANT_PER_ROW,`
  `SKIP_HOST_VALIDATE,ALLOW_HALFSTEP,ALLOW_NON_QFN}`.
- **Switches:** `python3 tools/check_switches.py .` PASS **852 registered == 852 reads, ceiling 852, zero new
  env switches**.  **Docs:** `python3 tools/check_doc_citations.py "$PWD"` PASS.
- **Evidence levels:** node3 lightweight prevalidation receipt
  (`tools/exl3_qfn_fullpath_prevalidate.py`; `compile_mode="lightweight_node3_prevalidation"`,
  `admission_ready=false`, `requires_probe_compile=true`) records py_compile, unit tests (zero skips), switches
  852, doc citations, PREREG baseline hashes, deterministic fixture packing probe + QFN structural validation,
  fixed subset selection, synthetic aggregate receipt round-trip/falsy-zero/mutation negctls, missing/truncated
  pack refusal, and driver dry-run.  Gate admission requires a fresh node2 BUILD-slot **`compile_mode="full_compile"`,
  `ok=true`, `admission_ready=true`** receipt (`tools/exl3_qfn_fullpath_prereg.py --prevalidate`) plus cold review.
  Non-gate node3 scratch smoke (host-only g++ probe + parity + planted binaries) is recorded in scratch only and is
  NOT a node2 gate/perf claim.

## 5. Frozen aggregate gate receipt schema (validator `tools/exl3_qfn_fullpath.py::validate_gate_receipt_obj`)

- `ok:true`, `gate:"exl3-qfn-fullpath"`, `utc`, `script_sha256` == sha256(probe cpp), `pack_sha256` 64-hex;
- `fixture:{sha256 64-hex, bytes>0, deterministic:true, family:"qwen4exp", no_real_weights:true}`;
- `model_config:{model_type:"qwen4exp", n_embd:256, q_dim:256, kv_dim:128, n_ff:128, num_hidden_layers:2,
  selected_layers:[0,1], selected_matrices:10}`;
- `host_parity:{ok:true, dequant_max_rel<=1e-3, gemm_max_rel<=2e-2, rows:10, dequant_calls:10, gemm_calls:10,
  expected_calls:10, repeat_bitwise:true, scheduled_used:true}`;
- `probe:{ok:true, rc:0, checks>0, failed:0, scheduled_lookup_calls>=1, negctls:{ok:true, runtime:[16 named ok],
  planted:[8 named rc=1 ok]}}`;
- `rows:[10 rows]` each `{name in fixed subset, layer in [0,1], role valid, k/n/K/cb positive, rows,
  dequant_rel<=1e-3, gemm_rel<=2e-2, repeat_bitwise:true, dequant_calls:1, gemm_calls:1, ok:true}`;
- `switches:{pass:true, registered:852, ceiling:852}`, `doc_citations:{pass:true}`;
- `prevalidation:{ok:true, admission_ready:true, compile_mode:"full_compile", script_sha256 == script_sha256}`;
- `gpu_gate_receipt:{exit_code:0, samples_n>=1, psi_mem_avg10_max<=5.0, mem_available_min_gib>=2.0}`;
- `outer_gpu_gate_receipt:"exl3-qfn-fullpath--driver-all.json"`.

## 6. Frozen one-command scripted pass (node2 BUILD/script slot; NOT RUN here)

```
python3 tools/exl3_qfn_fullpath_prereg.py --window-ack <GO-id> --stage all --gate-out <gate-out-dir>
```

- Refuses unless run ON node2 with non-HOLD `--window-ack`, g++, PSI avg10 <= 5.0 and MemAvailable >= 2.0 GiB
  preflight/monitor abort; pass class **FUNCTIONAL** (host-only synthetic, records no perf numbers; no GPU kernel
  claim).
- Stages through `node2-run.py` + `gpu_gate.py --gate exl3-qfn-fullpath --phase <phase>`:
  `fixture` (deterministic synthetic pack) -> `build` (probe + 8 planted binaries, `BUILD_JOBS` parallel) ->
  `parity` (fixed 2-layer/10-matrix loader->dense wiring parity + independent numpy reference + probe negctls) ->
  `planted` (8 planted binaries each rc=1) -> `gate` (aggregate receipt assembled + validated fail-closed).
- Full prevalidation mode: `python3 tools/exl3_qfn_fullpath_prereg.py --window-ack <GO-id> --prevalidate` on node2
  produces `prevalidation_receipt.json` with `compile_mode="full_compile"`, `ok=true`, `admission_ready=true`,
  `script_sha256 == sha256(probe cpp)`.  No downloads; synthetic fixture only; no real-QFN parity claim; cold
  review required before gate admission.
