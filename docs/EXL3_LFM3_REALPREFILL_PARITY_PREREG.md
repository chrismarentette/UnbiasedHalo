# FROZEN PREREG — UnbiasedHalo `30685a` [exl3-lfm3-realprefill-parity]

Status: **FROZEN PREREG + prep landed on node3 (light edits + small host-only g++ probe smoke compile; NO node2/GPU/
weights/downloads); node2 BUILD-slot full_compile prevalidation + real W1 parity gate NOT RUN.**  Branch
`feat/30685a-lfm3-realprefill-parity` off `main 125d7d84f` (post `1c3dab` canonical LFM3 model attach merge).
Worktree `/home/ctmar/work/wt/unbiased-halo/30685a-lfm3-realprefill-parity`; scratch
`/home/ctmar/scratch/unbiased-halo/30685a-lfm3-realprefill-parity`.  No `.codegraph/` in this repo (targeted
`rg`/reads only).

Card: fixed-prompt **real LFM3 prefill parity harness** for the dense-EXL3 path on the existing W1
`lfm3_q4.exl3pack` (expected node2 path
`/home/ctmar/scratch/unbiased-halo/5d640a-path-a-prep/node2-gate/lfm3_q4.exl3pack`; **NO downloads**): deterministic
fixed prompt/context, dense-EXL3 path outputs/logits vs dense/BF16 reference, numeric thresholds, fail-closed
negctls, switches 852, doc citations, frozen one-command scripted PREREG + prevalidation receipt, cold review
before node2 BUILD/GPU.

## 1. Frozen source identity (one row per file; checked non-tautologically by tool/tests)

| File | sha256 |
|---|---|
| `tools/exl3_lfm3_realprefill_probe.cpp` | `9aa13ec179ef971e349bb829b3af7d52ed54f2f98d6eb2543eccfa327cb744a9` |
| `tools/exl3_lfm3_realprefill.py` | `c2f0b75a943d97643cf8ec951ed97191b31871d8435ac21ae1d3cf7ac0756078` |
| `tools/exl3_lfm3_realprefill_phase.py` | `e280faab066f9577e1b80fe8aed1e02f504b238080fff6611799eb8abb5959f0` |
| `tools/exl3_lfm3_realprefill_prereg.py` | `9303b76946c3687920bf591ac15e34cce8cb6c0b8e724ef417f6cf50c33a6d72` |
| `tools/exl3_lfm3_realprefill_prevalidate.py` | `9da9930dffcae20ff133af812fd8d2d094c748e8d5ef6e2d7a5cdd0dffa835df` |
| `tools/test_exl3_lfm3_realprefill.py` | `b33eb6fc70ad1730668d7e058e8c23cb24ace7af6659f00a39ee09bcc1d1d93c` |

Baseline commit `125d7d84f`; unchanged upstream seams consumed (no product code changes in this card):
`include/strata/prefill/exl3_lfm3_model_attach.hpp`, `src/prefill/exl3_lfm3_model_attach.cpp`,
`include/strata/prefill/exl3_dense_loader_host.hpp`, `include/strata/prefill/exl3_dense_wiring.hpp`,
`include/strata/prefill/exl3_dense_dispatch.hpp`, `src/prefill/exl3_integration.cpp`
(`load_pack_range` / `resolve_dense_from_pack`), `tools/exl3_ref.py` (independent numpy EXL3 decoder),
`tools/exl3_pack.py` (canonical pack reader + fixture writer).

## 2. Frozen fixed prompt/context + graph contract

- **Fixed prompt/context (frozen):** text `"The capital of France is"`, token ids `[597, 5205, 302, 3980, 355]`
  (LFM3-Omni-2B GPT-2 byte-level BPE from the embedded `tokenizer.json`; ids frozen in tool and graph manifest;
  sha256 of `json.dumps(ids)` = `7e0951f683c19a0c7c48ad17b6263833b2081a4be1e61e53086ccbb1878ab3e5`).  No BOS/EOS
  added.  Causal prefill over `T=5` positions; sliding window 256 > T so full/sliding causal masks coincide for
  this frozen prompt (sliding mask is still implemented fail-closed for generality).
- **Graph extracted fail-closed from the pack's embedded LFM3 config** (`model_type=="lfm3"`, required geometry
  ints, `layer_types` exact length with values `conv|full_attention|sliding_attention`, positive `norm_eps`;
  frozen `conv_L_cache==7`, `sliding_window==256`, rope settings from `rope_parameters`: full `theta=1e6`,
  `partial_rotary_factor=0.5`; sliding `theta=1e4`, `partial=1.0`; defaults used only when the key is absent;
  any deviation/malformed value refused).  Graph is written to a frozen TSV manifest checked by the probe
  (dims, eps, layer_types must equal attach config; prompt ids in `[0, vocab)`).
- **Frozen LFM3 forward (both arms use the exact same graph; documented here so any drift is a PREREG break):**
  1. Embedding lookup `model.embed_tokens.weight` (BF16/F16/F32) rows for the fixed prompt ids.
  2. Per layer `il` in `layer_types` order:
     - operator mixing norm `model.layers.{il}.operator_norm.weight` (RMSNorm, float32, eps from config);
     - `conv` layer: `conv.in_proj` (`H->3H`, EXL3) -> split `(b, c, xv)` of width `H`; `conv_input = b*xv`;
       causal depthwise conv over `T` with `conv.conv.weight` (`[H,1,7]` F32/BF16/F16, zero past state,
       `out[t] = sum_k w[j,k]*conv_input[t-(6-k)]`); `c * conv_out`; `conv.out_proj` (`H->H`, EXL3);
     - `full_attention` / `sliding_attention` layer: `self_attn.{q,k,v}_proj` (EXL3, `H->NH*HD` / `H->NKV*HD`),
       per-head RMSNorm `q_norm`/`k_norm` over `HD=128`, NEOX-proportional RoPE with pair `(i, i+HD/2)`,
       `inv_freq[i]=theta^(-2i/HD)` for `i < int(partial*HD/2)` else 0; GQA repeat `NH=16`/`NKV=4`, causal
       attention `sm_scale=HD^-0.5`, headwise sigmoid gate `self_attn.gate_proj.weight` (`[NH,H]` raw dense)
       multiplying each head's output; `self_attn.o_proj` (EXL3, `NH*HD->H`);
     - sandwich post-operator norm `post_operator_norm.weight` added to the residual;
     - `ffn_norm.weight`; MLP `feed_forward.w1` (`gate`, `H->F`) and `w3` (`up`, `H->F`) -> `silu(gate)*up`
       -> `feed_forward.w2` (`down`, `F->H`); sandwich post-ffn norm `post_ffn_norm.weight` added to residual.
  3. `model.embedding_norm.weight` RMSNorm; `lm_head` EXL3 (`H->vocab`) -> logits `[T, vocab]` float32.
  - Elementwise ops (norms, rope, attention softmax, silu, residual adds) run in float32 in both arms.  Dense
    non-EXL3 tensors (embedding, norms, conv weight, `gate_proj`) are read raw from the canonical pack.
  - Scope note: the frozen graph requires an EXL3 `lm_head` matrix (present in the W1 pack as ExLlamaV3's `-hb 6`
    quantized head clone); a pack without `lm_head` fails closed (`missing_matrix`), no tied-embedding fallback.
- **Arm A — dense-EXL3 path (under test):** every EXL3 matrix (the `expected_matrices` list computed from
  `layer_types` + `lm_head`; 143 matrices on the real W1 pack, 13 on the synthetic fixture) is dispatched through
  the merged dense-EXL3 seam:
  - attention `q/k/v/o` and MLP `w1/w3/w2` roles via `Lfm3ModelAttach` dense loader host
    (`dispatch_dense_projection`, scheduled dense blobs preferred and counted);
  - `conv.in_proj` / `conv.out_proj` (not in the role table) and `lm_head` via the merged per-matrix dispatch seam
    (`resolve_dense_exl3_matrix_from_pack` + `run_dense_exl3_matrix` with `make_host_dense_hooks`).
  - Contract per matrix: dequantize W **once** per matrix per prompt to FP16 `w16[n][k]` (CPU reference hook
    `dequant_dense_exl3_matrix_cpu`), activations rounded to FP16 before the projection, FP16 weight x FP16
    activation GEMM with float32 accumulation in fixed `(t, n, k)` order.  SwiGLU intermediate rounded to FP16
    (matching engine `interm_dtype=half`).  Counters: `dequant_calls == gemm_calls == matrices` (no dequant-per-row).
- **Arm B — dense/BF16 reference (independent arithmetic path):** same frozen graph, no EXL3 seam/hooks; each
  dense projection recomputed in a plain reference function (`dense_ref_gemm`) over the same dequantized weights
  widened F16->F32 (`w16` read as F32), FP32 activations (including unrounded SwiGLU intermediate), float32
  accumulation in the same `(t, n, k)` order.  This is the quality-neutral dense reference (equivalent to the
  dense BF16-weight model path without the engine's logit-level BF16 tensor-core rounding); the difference to
  Arm A is the EXL3 seam's FP16 activation/intermediate rounding and FP16 w16 rounding only.
- **Repeat:** the whole dual-arm forward runs twice; both arms' logits must be **bit-identical** across repeats
  (`memcmp`).

## 3. Frozen numeric / invariant gates (NEVER relaxed; fix lands in code)

- **Logits finite:** every logit of both arms finite (`finite_exl3`, `finite_bf16` true; NaN/Inf refused).
- **Accept (frozen):** `token_parity == true` (argmax token id at every prompt position bit-identical between
  Arms A and B) **OR** `logits_rel <= 1e-3` where `logits_rel = max|A-B| / max(max|B|, 1e-12)` (falsy-zero safe:
  `0.0` accepted).  `accept_mode` records `token_parity` when token parity holds else `logits_rel`.
- **Repeat bitwise:** repeated dense-EXL3 (and reference) run logits bit-identical; repeat argmax tokens identical.
- **Dequant-once:** `matrices == dequant_calls == gemm_calls == expected_matrices` (143 real W1 pack / 13
  synthetic fixture); `scheduled_rows >= 1` and `<= scheduled_matrices <= 4` (bounded host staging cap 4 matrices
  / 16 MiB; skipped scheduled path fails closed).
- **Independent numpy reference checks (`tools/exl3_ref.py`, fp16 codebook):** deterministic dump subset (first
  MLP gate, first attention q, first MLP down; 3 matrices) `w16` dequant `max_rel <= 1e-3`; final logits computed
  independently from the probe's hidden state (`f16(hidden) @ exl3_ref.weight(lm_head)`) vs probe dense-EXL3
  logits `max_rel <= 1e-2`; probe recomputed argmax tokens match receipt tokens.
- **Fail-closed negctls:** 13 named runtime cases inside the probe on the real/synthetic pack
  (`missing_pack`, `truncated_pack`, `bad_prompt_token`, `missing_graph_file`, `bad_eps`, `layer_types_mismatch`,
  `missing_dense_tensor`, `missing_matrix`, `non_finite_rejected`, `token_parity_mismatch`,
  `short_scheduled_blob`, `missing_hooks`, `null_activation_or_geometry`) all refused; 4 planted compile macros
  (`STRATA_NEGCTL_EXL3_LFM3_REALPREFILL_{ALLOW_NON_LFM3,SKIP_LAYER_TYPES,SKIP_SCHEDULED,SKIP_FINITE}`) each
  binary exits **rc=1**.
- **Switches:** `python3 tools/check_switches.py .` PASS **852 registered == 852 reads, ceiling 852, zero new env
  switches**.  **Docs:** `python3 tools/check_doc_citations.py "$PWD"` PASS.
- **Evidence levels:** node3 lightweight prevalidation receipt (`compile_mode="lightweight_node3_prevalidation"`,
  `admission_ready=false`, `requires_probe_compile=true`) records py_compile/unit tests/switches/docs/PREREG
  baseline/fixture selection+graph/driver dry-run/fail-closed pack checks/synthetic gate receipt round-trip +
  falsy-zero/mutation negctls.  Gate admission requires a fresh **`compile_mode="full_compile"`, `ok=true`,
  `admission_ready=true`** receipt from the node2 BUILD slot plus cold review before any node2 BUILD/GPU admission.

## 4. Frozen gate receipt schema (validator `tools/exl3_lfm3_realprefill.py`)

- `ok:true`, `gate:"exl3-lfm3-realprefill"`, `model_config:{model_type:"lfm3", n_embd, q_dim, kv_dim, n_ff,
  num_hidden_layers}` all positive ints; `fixed_prompt:{text, ids:[597,5205,302,3980,355], length:5, sha256}`;
  `pack_sha256` + `graph_sha256` 64-hex.
- `prefill:{ok:true, executed:true, prompt_len:5, vocab_size:positive int, accept_mode:"token_parity"|"logits_rel",
  token_parity:bool, logits_rel>=0 (num, finite; <=1e-3 unless token_parity true), logits_max_abs>=0,
  logits_rel_tol:1e-3, finite_exl3:true, finite_bf16:true, repeat_bitwise:true, matrices:int>=1,
  expected_matrices==matrices, dequant_calls==matrices, gemm_calls==matrices, scheduled_rows:int>=1,
  independent_weight_max_rel in 0..1e-3, independent_head_logits_rel in 0..1e-2, independent_dump_count:int>=1,
  probe_ok:true, probe_rc:0, probe_checks:int>=1, probe_failed:0, tokens_exl3, tokens_bf16,
  tokens_recomputed_match:true, probe_negctls:{ok:true, runtime:[13 exact names ok:true],
  planted:[4 exact names rc:1 ok:true]}}`.
- `switches:{pass:true, registered:852, ceiling:852}`; `doc_citations:{pass:true}`;
  `prevalidation:{ok:true, admission_ready:true, compile_mode:"full_compile", script_sha256:<64hex>}`;
  `gpu_gate_receipt:{exit_code:0, samples_n>=1, psi_mem_avg10_max<=5.0, mem_available_min_gib>=2.0}`;
  `outer_gpu_gate_receipt:"exl3-lfm3-realprefill--driver-all.json"`.
- Validator is **falsy-zero safe** (`logits_rel == 0.0`, `independent_* == 0.0` accepted) and refuses truncated
  JSON, missing/None fields, non-finite (`NaN`/`Inf`) or negative metrics, threshold exceedance, non-bool status
  fields, wrong counters/counts, missing/extra named negctls, non-finite/repeat-false, missing/wrong outer
  receipt, non-full_compile admission, and PSI/mem failures.

## 5. One-command scripted pass + prevalidation plan

- Inner phases: `tools/exl3_lfm3_realprefill_phase.py --phase build|parity|planted|gate`; probe
  `tools/exl3_lfm3_realprefill_probe.cpp`; parity tool `tools/exl3_lfm3_realprefill.py --phase select|parity|gate|dry-run`.
- One-command driver (node2 only, outer wrapper receipt `exl3-lfm3-realprefill--driver-all.json`):

```bash
ssh node2 'timeout --kill-after=5 2400 python3 ~/house/jigs/node2-run.py --mode script --max-jobs 4 --timeout 2100 -- python3 ~/house/jigs/gpu_gate.py --gate exl3-lfm3-realprefill --phase driver-all --out ~/scratch/house/node2-gpu-gates -- python3 <NODE2_ROOT>/tools/exl3_lfm3_realprefill_prereg.py --window-ack <GO-id> --stage all --work /tmp/exl3_lfm3_realprefill_node2 --gate-out ~/scratch/house/node2-gpu-gates --pack /home/ctmar/scratch/unbiased-halo/5d640a-path-a-prep/node2-gate/lfm3_q4.exl3pack'
```

- Driver phases: `build` (parallel g++ compile of probe + 4 planted negctl binaries, node2 BUILD slot) -> `parity`
  (fixed prompt + real W1 pack, probe + independent numpy checks; NO skip path and NO download) -> `planted`
  (4 planted binaries each must exit rc=1) -> `gate` (parity+planted marker; driver then assembles aggregate
  receipt with gpu_gate gate receipt + prevalidation receipt + switches 852 + doc citations and validates it).
- `--prevalidate` runs build/parity/planted + unit tests/lightweight prep validation/switches/docs and writes
  `prevalidation_receipt.json` (`compile_mode="full_compile"`, `ok=true`, `admission_ready=true`, driver sha256).
- Node3 light evidence (no node2/GPU/weights): `python3 -m unittest tools.test_exl3_lfm3_realprefill -v`;
  `python3 tools/exl3_lfm3_realprefill_prevalidate.py` writes the script-sha-keyed lightweight receipt under
  `~/scratch/unbiased-halo/30685a-lfm3-realprefill-parity/prevalidation/<tool_sha>.json` +
  `~/house/receipts/prevalidation/<tool_sha>.json`; small host-only g++ compile of the probe + one synthetic
  finite LFM3 fixture parity smoke (`tools/exl3_lfm3_realprefill.py --phase parity ...`): `token_parity=true`,
  `logits_rel=6.32e-4 <= 1e-3` (both accept modes hold), `finite_exl3/bf16=true`, `repeat_bitwise=true`,
  `matrices=dequant_calls=gemm_calls=13`, `scheduled_rows=4`, independent weight max_rel `3.65e-4 <= 1e-3`,
  independent head logits rel `2.17e-4 <= 1e-2`, 13 runtime negctls ok; 4 planted binaries compile rc0 and
  exit rc=1 on the synthetic fixture parity (`exl3_lfm3_realprefill_phase.py --phase build|parity|planted|gate`,
  node3 smoke: build 5/5 rc0 in 59.8s, parity rc0, planted 4/4 rc1, gate ok=true).  Real W1 `lfm3_q4.exl3pack`
  parity remains PENDING node2 BUILD-slot full_compile prevalidation + gate (pack not present on node3, no
  download performed).
- Resource safety: host-only prevalidation; no weights/model downloads, no live/prod changes; node2 prevalidation/
  gate obeys BUILD vs MEASURE isolation per `deploy/prompts/goal-loop.md`; abort on PSI memory avg10 >5.0 or
  MemAvailable <2.0 GiB; teardown `/tmp/exl3_lfm3_realprefill_*`; receipts under `--gate-out`.
