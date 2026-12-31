# FROZEN PREREG — UnbiasedHalo `a2b5a8` [exl3-qfn-expert-mixed-attach]

Status: **FROZEN PREREG + implementation landed on node3 (light edits + small host-only `g++` test/probe compiles +
node3 compile-only hipcc pass on the `.cu` device probe; NO node2/GPU/real weights/downloads); node2 BUILD-slot
full_compile prevalidation + gfx1151 device-tiny gate NOT RUN.**  Branch
`feat/a2b5a8-qfn-expert-mixed-attach` off main `04b0d4bd8`; worktree
`/home/ctmar/work/wt/unbiased-halo/a2b5a8-qfn-expert-mixed-attach`; scratch
`/home/ctmar/scratch/unbiased-halo/a2b5a8-qfn-expert-mixed-attach`.  No `.codegraph/` (targeted `rg`/reads).

Card: synthetic QFN/qwen4exp canonical pack expert+mixed **model attach/guard** — canonical `expert_layouts` v8
(mixed-rate) + dense shared-expert/attention projections through one model-attach seam (`load_qfn_model_attach`),
host tests + host probe independent numpy parity + gfx1151 device tiny parity (NO real weights), fail-closed
mixed-family peer/profile/scheduled-bounds refusals + named runtime/planted negctls, frozen one-command scripted
PREREG + prevalidation.

## 1. Frozen source identity (one row per file; checked non-tautologically by the tool/tests)

| File | sha256 |
|---|---|
| `include/strata/prefill/exl3_qfn_model_attach.hpp` | `76244afc905f9b733ce251cdb45b7632f976e223d89d52301b431b2fb7db305c` |
| `src/prefill/exl3_qfn_model_attach.cpp` | `89504570a325fcb0c00f5ab9fb06982abcdbcc654f17ede802a266782dd21021` |
| `include/strata/prefill/prefill.hpp` | `18e35533432085b93618754dd36476037e0ede114af6f454a7a36610f6a710e7` |
| `src/prefill/prefill.cpp` | `9993e63eb9e28ca28565fd693434a5be0d6e36cfd748fc662c08393dc9706d69` |
| `tests/prefill/exl3_qfn_model_attach_test.cpp` | `899abf50394592c289e46ef0e2a37b2944c66349a6493b04a1d72703148a9107` |
| `tools/exl3_qfn_model_attach_probe.cpp` | `e60d21f7284fb050be26ad2fd4d07e2aa19641c3fbd2f6a1fba098312d3c93cf` |
| `tools/exl3_qfn_model_attach_device_probe.cu` | `db4bed90561a8f8e9d1db59db8f4e43aa3fc958fb27f90d7db2c0f34cc107f47` |
| `tools/exl3_qfn_model_attach.py` | `426cce559bbf927fa3fea6b2d707a3a3146111223f48363b768f6d88f0cee9ac` |
| `tools/exl3_qfn_model_attach_prereg.py` | `556952615b282827e75407a8d4720706501bf63a7798e8355be6ce6eb2a3b287` |
| `tools/exl3_qfn_model_attach_prevalidate.py` | `7e046a37297e2e954905fcd619df007d83ee7f2157b146c69dc8c97c53f4a098` |
| `tools/exl3_qfn_model_attach_phase.py` | `d1340608248f197bc5326aba25280312f441358f50758e24e63b5c5153fbb70e` |
| `tools/test_exl3_qfn_model_attach.py` | `b3eaf8b9481291ec9e90de1d1421f55e449dd9b9f6cd33da2d384e48347b9391` |
| `CMakeLists.txt` | `e829f71bda553b3749f7e9239df94924927bb2966dcaa1169c6beb2b6433d170` |

PREREG sha256 is bound separately (`prevalidation.prereg_sha256` == live `docs/EXL3_QFN_MODEL_ATTACH_PREREG.md`
sha256; PREREG does not hash itself).

## 2. Bounded QFN attach contract

- **Config/model load (`parse_qfn_model_config`):** strict JSON object parse (dup keys/malformed/non-finite
  refused), `model_type == "qwen4exp"`, optional nested `text_config` (fields picked from `text_config` first then
  root), `architectures` allow-list when present, required positive geometry (`hidden_size`,
  `num_hidden_layers`, `num_attention_heads`, `vocab_size`, `moe_intermediate_size`/`expert_intermediate_size`/
  `intermediate_size`, `num_experts`/`num_local_experts`/`n_routed_experts`/`expert_count`, `rms_norm_eps` or
  `norm_eps` positive finite), optional positive QFN hparams (`hc_*`, `indexer_*`, `linear_*`, `ple_*`,
  `*_ngram`), `layer_types` exact length with `linear_attention|full_attention`, optional
  `tie_word_embeddings`.  Dense geometry derived from config: `n_embd=hidden_size`,
  `q_dim=num_attention_heads*head_dim`, `kv_dim=num_key_value_heads*head_dim`, `n_ff=intermediate_size`; all four
  axes positive multiples of 128.  Canonical loader validates family + embedded tokenizer before attach; attach
  additionally requires embedded config + tokenizer bytes.
- **Dense loader host + scheduled bounds:** `load_qfn_model_attach()` builds `Exl3DenseLoaderHost` bindings for
  every configured layer from the config-derived geometry via the merged `exl3_dense_loader_host` /
  `exl3_dense_wiring` seam (QFN role names `mlp.shared_expert.*`, `self_attn.{q,k,v,o}_proj`), then
  deterministically stages up to `max_scheduled_matrices=4` / `max_scheduled_bytes=16 MiB` matrix blobs (layer
  ascending, role ascending).  Staging is bounded (no full-model host copy); the cap stops deterministically at
  the first role that would exceed it (never skips a large role for a later smaller one); a single oversize blob
  is refused (nothing staged).  The resolve hook prefers the staged pointer; unstaged roles read from the pack
  file with exact descriptor bytes; a short scheduled blob fails closed at dispatch.
- **Canonical expert_layouts family:** QFN packs carry canonical v8 `expert_layouts` for every configured layer
  (mixed-rate bitrates supported).  `load_qfn_model_attach()` builds `Exl3PrefillLayerBinding`s through
  `build_exl3_prefill_bindings`, requires **every** configured layer present exactly once with `n_embd`/`n_ff`
  matching config and expert count == `config.num_experts` (missing / partial / extra / bad-half-step / bad-
  geometry expert layouts refused fail-closed); wires the `Exl3PrefillHost` with the host CPU reference
  resolve/dequant hooks; records `mixed_family_layers`, `non_uniform_expert_layers`, `expert_uniform_layout` and
  the v8 expert-profile cost caveat.  A dense-only pack is supported only when the caller explicitly disables the
  require flag (`require_canonical_expert_layouts=false`), leaving the expert host zero/default-off.
- **Mixed-family peer/profile guard (`validate_qfn_model_attach_profile`):** QFN layers carry dense shared-expert
  projections and routed experts together; mixed-rate v8 blob sizes vary per expert.  Peer mode and uniform
  `ExpertCache::open` are refused fail-closed on mixed/non-uniform layers (through the merged
  `peer_refusal_reason()`/`v8_uniform_cache_open_verdict()`/`validate_exl3_prefill_host()` policy and a mixed-
  family explicit check); sized per-expert slots (`sized_cache_allowed`) remain allowed; engine staging/cache
  active on mixed v8 is refused through `validate_exl3_prefill_scheduling`; a uniform-only expert pack allows
  peer mode + uniform cache.  Missing expert host fails closed.
- **Engine attach:** `bool Prefill::set_exl3_qfn_attach(const exl3::QfnModelAttach& attach)` wires the dense
  loader host and expert host into `Prefill` (clears a stale dense/expert host when the new attach omits it;
  malformed attach returns false without changing state); `attach` must outlive the Prefill.
- **Default-off / non-EXL3:** no host attached -> every existing path unchanged; a non-EXL3 layer with a host
  attached resolves `is_exl3=false`, `try_dispatch_dense_callsite` returns `handled=false` with zero EXL3 hook
  calls and bit-identical fallback output; absent expert layers resolve `is_exl3=false`.
- **No new environment switch:** host attach is opt-in API; planted negative controls are compile-time `-D`
  macros only.

## 3. Frozen numeric / invariant gates (NEVER relaxed; fix lands in code)

- **Host dense parity** (synthetic canonical QFN fixture: shared-expert gate/up/down, 3 matrices x 2 chunks):
  dequant **max_rel <= 1e-3**; FP16 GEMM **max_rel <= 2e-2**; dequant-once `dequant_calls == matrix*chunks`,
  `gemm_calls == matrix*chunks`; repeat dispatch **bit-identical** (`w16` + `y`).
- **Host expert parity** (mixed-rate layer0 expert1 + layer1 expert1, 2 experts): dequant **max_rel <= 1e-3**
  (host `gu16`/`down16` vs independent reference decode); GEMM/chain **max_rel <= 2e-2** (gate/up -> swiglu ->
  down); dequant-once `dequant_calls == 1`, `gemm_calls == 2`, `swiglu_calls == 1`; repeat dispatch
  **bit-identical**; scheduled blob path **bitwise exact** vs resolver path.
- **Host probe independent numpy parity** (deterministic synthetic QFN canonical fixture; fixed dense subset 10
  matrices + expert rows `(layer,expert) in {(0,1),(1,1)}`): dense dequant **<= 1e-3**, GEMM **<= 2e-2**;
  expert `gu16`/`down16` dequant **<= 1e-3**, `down_acc` chain GEMM **<= 2e-2**; dequant-once (dense rows 1/1,
  expert rows 1 dequant / 2 GEMM); repeat bitwise; scheduled dense path used for all 10 selected matrices.
- **Device tiny parity** (gfx1151, synthetic QFN pack, dense layer0 gate_proj + expert layer0 expert1):
  device dequant **max_rel <= 1e-3**, device GEMM/chain **max_rel <= 2e-2** vs host reference; dequant-once;
  repeat dispatch **bit-identical** (`w16`/`y`/`down_acc`); device `dequant_calls == 8` and `gemm_calls == 8`
  (two dense dispatches + two expert chains); fail-closed device scheduled-blob negctls.
- **Mixed-family guards:** `peer_mode_refused`, `uniform_cache_refused`, `sized_cache_allowed`,
  `uniform_pack_peer_allowed`, `uniform_pack_uniform_cache_allowed`, `mixed_family_layers == 2`,
  `non_uniform_expert_layers >= 1`; `scheduled_bounds` {`staged_matrices <= max_matrices`,
  `staged_bytes <= max_bytes`, `cap_stop_deterministic`, `oversize_refused`, `short_blob_refused`}.
- **Non-EXL3 bit-identical:** `memcmp`/vector-equal fallback output vs baseline when no host or non-EXL3 layer;
  zero EXL3 hook calls; `try_dispatch_dense_callsite(nullptr, ...)` yields `handled=false`.
- **Fail-closed negctls:**
  - 17 named runtime cases in `tests/prefill/exl3_qfn_model_attach_test.cpp`: `missing_pack`,
    `truncated_pack`, `malformed_config_json`, `non_qwen4exp_config`, `missing_config_key`,
    `layer_types_invalid`, `invalid_geometry_non128`, `missing_tokenizer`, `missing_expert_layout`,
    `partial_expert_layout`, `bad_expert_layout`, `mixed_layout`, `short_scheduled_blob`,
    `missing_descriptor`, `mixed_peer_profile_peer`, `mixed_peer_profile_uniform_cache`,
    `scheduled_bounds_cap` — all `ok:true`.
  - 7 planted compile macros (`STRATA_NEGCTL_EXL3_QFN_ATTACH_ALLOW_NON_QFN`,
    `..._SKIP_LAYER_TYPES`, `..._SKIP_SCHEDULED`, `..._SKIP_EXPERT_HOST`, `..._ALLOW_MIXED_PEER`,
    `..._SKIP_EXPERT_LAYOUT_REQUIRE`, `..._IGNORE_SCHEDULED_CAP`) — each binary MUST exit **rc=1**.
  - 3 named host-probe negctls: `short_scheduled_blob_dense`, `short_scheduled_blob_expert`,
    `missing_expert_target` — all `ok:true`.
  - 4 named device-probe negctls: `short_device_scheduled_blob`, `wrong_role_device_scheduled_blob`,
    `short_scheduled_dispatch`, `missing_dense_binding` — all `ok:true`.
- **Switches:** `python3 tools/check_switches.py .` PASS **852 registered == 852 reads, ceiling 852, zero new env
  switches**.  **Docs:** `python3 tools/check_doc_citations.py "$PWD"` PASS.
- **Parallel setup (`setup_s` / `threads`):** host test, host probe and device probe each record `setup_s > 0` and
  `threads >= 1` (2-thread parallel fixture write / dense+expert blob prefetch); aggregate receipt carries
  `parallel_setup` {`ok`, `setup_s > 0`, `threads >= 1`, host/device setup_s+threads}; node3 prevalidation
  records `parallel_setup` for its parallel host compile/test run.  (Prebuild/parallel compile is required if
  host load is slow; the driver build uses a 4-job parallel g++/hipcc compile.)

### PA directive — node3 compile-only hipcc pass on the `.cu` probe (MANDATORY before node2 BUILD)

Before any node2 BUILD slot, the `.cu` probe MUST pass a node3 compile-only hipcc pass via the auto-local jig
(no `--machine node3`):

```bash
python3 ~/house/jigs/hipcc-prep-check.py --root "$PWD" --probe tools/exl3_qfn_model_attach_device_probe.cu \
  --json --out ~/scratch/unbiased-halo/a2b5a8-qfn-expert-mixed-attach/prevalidation/hipcc_compile_only_<probe_sha>.json
```

The prevalidation receipt records `hipcc_compile_only` `{ok:true, probe_sha256 == live .cu sha256,
kit:"TheRock-7.14.1", offload_arch:"gfx1151", mode:"compile_only_fsyntax_only", hipcc_version, hipcc, cmd,
json_path, json_sha256, result}`; the aggregate gate receipt validates `prevalidation.hipcc_compile_only`
fail-closed (`ok`, probe sha bound to the live `.cu`, kit present, arch `gfx1151`, mode
`compile_only_fsyntax_only`).

## 4. Frozen gate receipt schema (validator `tools/exl3_qfn_model_attach.py`)

- `fixture`: `{sha256, bytes>0, deterministic:true, family:"qwen4exp", no_real_weights:true}`, `pack_sha256` ==
  fixture sha (synthetic canonical QFN pack, deterministic double-build).
- `model_config`: `{model_type:"qwen4exp", n_embd:256, q_dim:256, kv_dim:128, n_ff:128, num_hidden_layers:2,
  num_experts:2, selected_layers:[0,1], selected_matrices:10}`.
- `host_parity`: `{ok:true, dequant_max_rel<=1e-3, gemm_max_rel<=2e-2, dequant_once:true,
  repeat_bitwise:true, matrices:10, chunks>=1, dequant_calls:10*chunks, gemm_calls:10*chunks}`.
- `expert_parity`: `{ok:true, dequant_max_rel<=1e-3, gemm_max_rel<=2e-2, dequant_once:true,
  repeat_bitwise:true, layers:2, experts:2, dequant_calls:2, gemm_calls:4}`.
- `device_tiny`: `{ok:true, dequant_max_rel<=1e-3, gemm_max_rel<=2e-2, dequant_once:true,
  repeat_bitwise:true, matrices>=4, experts:1, dequant_calls:8, gemm_calls:8, rows>=1,
  negctls:{ok:true, cases:[4 named DEVICE_NEGCTLS all ok]}}`.
- `probe`: `{ok:true, rc:0, checks>0, failed:0, scheduled_staged:10, setup_s>0, threads>=1,
  negctls:{ok:true, cases:[3 named PROBE_NEGCTLS all ok]}}`.
- `dense_rows`: 10 rows (fixed subset names exactly) `{layer, role, k, n, K, cb, rows, dequant_rel<=1e-3,
  gemm_rel<=2e-2, repeat_bitwise:true, scheduled_used:true, dequant_calls:1, gemm_calls:1, ok:true}`.
- `expert_rows`: 2 rows (`(layer,expert)` == `{(0,1),(1,1)}`) `{n_embd:256, n_ff:128, rows, dequant_rel<=1e-3,
  gemm_rel<=2e-2, repeat_bitwise:true, scheduled_path_bitwise:true, dequant_calls:1, gemm_calls:2,
  swiglu_calls:1, ok:true}`.
- `mixed_family_guards`: `{ok:true, peer_mode_refused:true, uniform_cache_refused:true, sized_cache_allowed:true,
  uniform_pack_peer_allowed:true, uniform_pack_uniform_cache_allowed:true, mixed_family_layers>=1,
  non_uniform_expert_layers>=1, scheduled_bounds:{ok:true, max_matrices, max_bytes, staged_matrices>0<=max,
  staged_bytes>0<=max, cap_stop_deterministic:true, oversize_refused:true, short_blob_refused:true}}`.
- `non_exl3_bit_identical:true`; `parallel_setup:{ok:true, setup_s>0, threads>=1}`.
- `fail_closed_negctls:{ok:true, all_rc1:true, runtime:[17 named all ok], planted:[7 named rc1 ok]}`.
- `switches:{pass:true, registered:852, ceiling:852}`; `doc_citations:{pass:true}`.
- `prevalidation:{ok:true, admission_ready:true, compile_mode:"full_compile",
  script_sha256:<64hex == current tools/exl3_qfn_model_attach_prereg.py sha256>,
  prereg_sha256:<64hex == current docs/EXL3_QFN_MODEL_ATTACH_PREREG.md sha256>,
  source_identity:{<all 13 §1 file rows>:<current sha256>},
  binaries:{<exact 10 expected compiled binary names: exl3_qfn_model_attach_test, exl3_qfn_model_attach_probe,
  exl3_qfn_model_attach_device_probe + neg_<7 planted macros>, each 64hex>},
  hipcc_compile_only:{ok:true, probe_sha256:<64hex == live .cu sha256>, kit:<non-empty>, offload_arch:"gfx1151",
  mode:"compile_only_fsyntax_only"}}` (stale driver/PREREG/source-identity/binary/hipcc hashes rejected
  fail-closed).
- `gpu_gate_receipt:{exit_code:0, samples_n>=1, psi_mem_avg10_max<=5.0, mem_available_min_gib>=2.0}`;
  `outer_gpu_gate_receipt:"exl3-qfn-model-attach--driver-all.json"`.
- Validator is falsy-zero safe (`max_rel == 0.0` accepted), refuses NaN/Inf/negative metrics, threshold
  exceedance, wrong dequant-once counters, missing/extra names, non-bit-identical, non-full_compile admission,
  stale shas, PSI/mem failures, and missing/partial rows.

## 5. One-command scripted pass + prevalidation plan

- Inner phases: `tools/exl3_qfn_model_attach_phase.py --phase host-parity|parity|device-tiny|gate`.
- One-command driver (node2 only, wrapper receipt `exl3-qfn-model-attach--driver-all.json`):

```bash
ssh node2 'timeout --kill-after=5 1800 python3 ~/house/jigs/node2-run.py --mode script --max-jobs 4 --timeout 1500 -- python3 ~/house/jigs/gpu_gate.py --gate exl3-qfn-model-attach --phase driver-all --out ~/scratch/house/node2-gpu-gates -- python3 <NODE2_ROOT>/tools/exl3_qfn_model_attach_prereg.py --window-ack <GO-id> --stage all --work /tmp/exl3_qfn_model_attach_node2 --gate-out ~/scratch/house/node2-gpu-gates'
```

- Driver phases: `build` (parallel 4-job g++: host attach test + host probe + 7 planted negctls + hipcc gfx1151
  device probe, node2 BUILD slot) -> `host-parity` (host test + 7 planted rc1 + runtime negctls + mixed guards)
  -> `parity` (synthetic QFN fixture + host probe + independent numpy dense/expert parity) -> `device-tiny`
  (gfx1151 tiny dense+expert device parity) -> `gate` (aggregate + validator + switches 852 + doc citations +
  gpu_gate PSI/mem).  `--prevalidate` emits `prevalidation_receipt.json` (`compile_mode:"full_compile"`,
  `ok:true`, `admission_ready:true`) binding PREREG sha, live source identity, 10 compiled binary hashes and the
  node3 `hipcc_compile_only` block from
  `~/scratch/unbiased-halo/a2b5a8-qfn-expert-mixed-attach/prevalidation/`.
- Node3 light prevalidation (NO GPU/real weights, light host-only g++ compile + node3 compile-only hipcc):
  `python3 tools/exl3_qfn_model_attach_prevalidate.py` writes the script-sha-keyed receipt under
  `~/scratch/unbiased-halo/a2b5a8-qfn-expert-mixed-attach/prevalidation/` + `~/house/receipts/prevalidation/`
  (`compile_mode:"lightweight_node3_prevalidation"`, `admission_ready:false`; only the node2 BUILD-slot driver
  emits `compile_mode:"full_compile"`, `admission_ready:true`).  Evidence: py_compile, unittest zero skips,
  switches 852, doc citations, frozen PREREG hashes, fixture determinism + QFN structural validation + selection,
  aggregate receipt round-trip/falsy-zero/22+ mutation negctls, host test + 7 planted negctls rc1 + host probe
  numpy dense/expert parity (parallel setup `setup_s`/`threads` recorded), and `hipcc_compile_only` {ok,
  probe_sha256, kit, offload_arch, mode} via `~/house/jigs/hipcc-prep-check.py` (auto-local).
- Resource safety: host-only parity/host tests; device tiny is a functional tiny gate (no throughput claims); no
  weights/model downloads, no live/prod changes; node2 prevalidation/gate obeys BUILD vs MEASURE isolation per
  `deploy/prompts/goal-loop.md`; abort on PSI memory avg10 >5.0 or MemAvailable <2.0 GiB; teardown
  `/tmp/exl3_qfn_model_attach_*`; receipts under `--gate-out`.
