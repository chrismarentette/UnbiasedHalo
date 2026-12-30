# EXL3 bootstrap — LFM3-Omni-2B BF16 -> EXL3 (card `1ab8e6`, P1)

Status: **node3 prep/rework complete — lossless GGUF->HF emitter+validator, frozen ruler, internal EXL3 parity,
ready-to-run ExLlamaV3 quantize/score/gate harness, and cold-review fixes landed on branch
`feat/1ab8e6-exl3-bootstrap`**. **No quantizer GPU run / node2 job / model weights download / merge / done** by this
worker. Branch history: initial report `711534c5a`; this follow-up commit is the rework + prep commit.

Scope: prove the **requantize -> load -> decode** pipeline on the one full high-precision LLM source on hand
(`LFM3-Omni-2B-BF16.gguf`, arch `lfm3`), establish a fixed ruler against BF16 ground truth, and prove our EXL3 CPU
decode kernel against the format reference. **No claim of parity with any external/best-available EXL3 pack.**

## 1. GO / policy status (2026-12-30)

- **G1 APPROVED:** pinned ExLlamaV3 source (MIT, code only) + isolated venv on the chosen host allowed. Fetched only
  source code: **ExLlamaV3 `v1.7.6`, commit `ae654789ee8e6d836c6f9ff9f9fec0200454c850`** to node3 scratch
  `~/scratch/unbiased-halo/exl3-bootstrap/exllamav3-src/` (38 MB, not committed). No torch wheel/venv installed yet.
- **G2 APPROVED with schedule:** **node2 is the primary heavy-compute host**; quantizer windows are serialized by
  orchestrator after `4926cb`/`757cb3` deconfliction. This worker ran **no node2 jobs, no GPU work, no installs**;
  node3 GTX 1050 (sm_61, 3 GB) remains unusable for ExLlamaV3 quantize (README needs sm_75+).
- **G3 (metadata):** GGUF-derived config/tokenizer is preferred and is what the emitter writes. Under the refined
  small-metadata rule, a **small metadata/source-code-only fetch** (~18 MB: `config.json`, `configuration_lfm3*.py`,
  `modeling_lfm3.py`, `tokenizer.json`, `tokenizer_config.json`, `generation_config.json`, `chat_template.jinja`)
  from `LiquidAI/LFM3-Omni-2B` was fetched to node3 scratch `hf_meta_ref/` **for verification only, not committed**;
  **no model weights downloaded**. It verified the draft: our GGUF-derived `config.json` equals the original
  `text_config` (+ `architectures: ["Lfm3ForCausalLM"]`) and our `tokenizer.json` equals the original JSON exactly.
- **G4 APPROVED:** 4.0 bpw primary + optional 3.0 bpw ladder, both from the same BF16 HF dir.

## 2. Model / environment RO findings

Source file (identical on node1/node3, 3,466,628,608 bytes; cached HF LFS sha256
`58a6d91f532e4685336ec90699d425f89f61bffa1b0bc685bf7ae9e09f72efff`):

- node3 `/home/ctmar/models/LFM3-Omni-2B/LFM3-Omni-2B-BF16.gguf` (+ mmproj BF16), node1
  `/home/ctmar/models/LFM-GGUF/LFM3-Omni-2B/` same files.
- Probe (`python3 tools/exl3_bootstrap.py probe ...`): **287 tensors, 154 BF16 + 133 F32, zero quantized**;
  `data_start=8,249,600`, tensor extents `3,458,379,008` == `file_size - data_start` (no gaps/overlaps); arch `lfm3`,
  24 layers = 13 shortconv + 11 gated attention (`head_count_kv` array `[0,0,4,0,4,...]`; 4 KV heads x 128, 16 Q x 128);
  hidden 2048, FFN 7680, vocab 128,000, `l_cache=7`, sliding window 256 on layers 4/8/12/16/20, `rope_theta` 1e6,
  `rope_theta_swa` 1e4, `rms_norm_eps` 1e-5; no `output.weight` (tied embedding).
- Tokenizer complete in GGUF: GPT-2 byte-level BPE, 128,000 GGUF tokens (124,893 base normal + 126 control + 14
  user_defined + 2,967 GGUF `[PAD...]` placeholders), 293,320 merges, `pre=lfm2`, bos 124894, eos 124900,
  pad 124893, add_bos/add_eos false, chat template present.
- No `.codegraph/` in this repo (targeted `rg`/reads only).

| Node | CPU/RAM | GPU / driver | Python/ML stack | Verdict |
|---|---|---|---|---|
| node3 | Ryzen 7 3750H, 8 t, 28 GiB (26 GiB avail), 230 GB free | GTX 1050 3 GB, sm_61 | Python 3.14.4, numpy 2.3.5 only, g++ 15.2 | Probes/emitter/parity only; **not quantizer GPU** |
| node1 | 16 t, 14 GiB (4 GiB avail under Hermes) | RTX 4060 8 GB (7.3 GB used by Hermes), driver 595.112.13 | Python 3.14.4, no torch/nvcc | Not used by this worker; Hermes busy |
| node2 | high CPU, ~121 GiB UMA | Radeon 8060S iGPU, ROCm 6.2 gfx1151 | Python 3.14.4, no torch/exllamav3 | **Primary heavy host per orchestrator**, window after 4926cb/757cb3; ROCm compatibility card `dc1438` separate |

## 3. Upstream verification and GGUF -> HF emitter

Against ExLlamaV3 v1.7.6 (`exllamav3/architecture/lfm3.py`, `modules/short_conv.py`, `modules/attn.py`,
`modules/mlp.py`, `modules/linear.py`, `conversion/convert_model.py`, `conversion/compile.py`) and the original
metadata ref:

- **Config keys (exact):** `architectures: ["Lfm3ForCausalLM"]`, `model_type: "lfm3"`, `hidden_size 2048`,
  `intermediate_size 7680`, `num_hidden_layers 24`, `num_attention_heads 16`, `num_key_value_heads 4`, `head_dim 128`,
  `vocab_size 128000`, `max_position_embeddings 128000`, `initializer_range 0.02`, `norm_eps 1e-5`,
  `conv_L_cache 7`, `conv_bias false`, `use_sandwich_norm true`, `use_cache true`, `sliding_window 256`,
  `layer_types` = `["conv","conv","full_attention","conv"] + ["sliding_attention","conv","full_attention","conv"]*5`,
  `rope_parameters`: `full_attention {rope_type default, rope_theta 1e6, partial_rotary_factor 0.5}`,
  `sliding_attention {rope_type default, rope_theta 1e4}` (no partial factor = 1.0), special ids
  bos/eos/pad = 124894/124900/124893, `tie_word_embeddings true`.
  **Observed equality:** emitted `config.json` == original `text_config` + `architectures` (dict equality `True`).
- **Tensor names (all verified via Lfm3Model source, 0 unmapped):**
  - `token_embd.weight` -> `model.embed_tokens.weight`; `output_norm.weight` -> `model.embedding_norm.weight`;
    `rope_freqs.weight` -> `model.rotary_emb.inv_freq` (extra key ignored by exllamav3, kept losslessly — **only
    unverified consumer**).
  - per layer: `attn_norm` -> `operator_norm`, `ffn_norm` -> `ffn_norm`, `post_attention_norm` -> `post_operator_norm`,
    `post_ffw_norm` -> `post_ffn_norm`; `ffn_gate/up/down` -> `feed_forward.w1/w3/w2`;
    `shortconv.{in_proj,out_proj,conv}` -> `conv.{in_proj,out_proj,conv}`;
    `attn_{q,k,v,output}` -> `self_attn.{q_proj,k_proj,v_proj,o_proj}`;
    `attn_{q,k}_norm` -> `self_attn.{q_norm,k_norm}`; `attn_gate` -> `self_attn.gate_proj`.
- **Layout:** 2-D linear weights need no transpose (GGUF flat `[ne1, ne0]` == HF `[out, in]`).
  `shortconv.conv.weight` GGUF `[7, 2048]` -> flat `[2048, 7]` -> HF depthwise `Conv1d` `[2048, 1, 7]`
  (shape metadata only, bytes unchanged; matches `short_conv.py` `squeeze(1)` + `F.conv1d`).
  `attn_gate.weight` `[2048, 16]` (16 per-head gates) has output axis 16 -> **not EXL3-eligible, emitted dense
  BF16** (128-aligned Hadamard/tile rule); 143 matrices are EXL3-eligible.
- **Tokenizer:** emitted `tokenizer.json` is built from GGUF tokens/merges/types: base vocab 124,893 (type 1),
  added tokens 140 (types 3/4; special flag true for control except `<|tool_call_start|>`/`<|tool_call_end|>` and
  false for user_defined, matching original), merges as `[left, right]` pairs 293,320, llama3/lfm2 Split regex +
  ByteLevel pre/post/decoder, `ignore_merges: true`. **Observed equality:** parsed JSON == original `tokenizer.json`
  from metadata ref (`True`). `tokenizer_config.json` is the text-only subset (`backend: tokenizers`,
  `tokenizer_class: TokenizersBackend`, bos/eos/pad, extra_special_tokens, model_max_length); it omits omni
  image/video processor fields from the original multimodal config (not needed for text-only `Lfm3ForCausalLM`).
  `chat_template.jinja` is the GGUF's own template (it differs from the metadata ref's main template by ~334 bytes;
  teacher-forced ruler does not use it; flag if chat parity is later required). `generation_config.json` uses the
  GGUF's eos 124900 (metadata ref additionally lists 125014 `<|text_end|>`; no effect on teacher-forced scoring).
- **Dtype handling:** the HF dir preserves stored GGUF dtypes exactly (154 BF16 weights + 133 F32 norms/conv/rope).
  ExLlamaV3's loader accepts this mix: `Linear` calls `get_tensor(..., float2half=True)` -> converts BF16/F32 linear
  weights to FP16 on load; RMSNorm loads `float2half=True, allow_bf16=True`; ShortConv conv/bias uses
  `allow_bf16=True`; embedding `float2half=True, allow_bf16=True`. This is ExLlamaV3's load-time cast for **both**
  BF16 reference and EXL3 runs (same harness), not a change in our emitted files.
- **Emitter:** `tools/exl3_hf.py` writes `model.safetensors` (pure-Python streaming safetensors writer), config,
  tokenizer/config/generation/chat_template, `conversion_report.json` with the exact mapping and status.
  **Evidence (node3, full emit + byte verify):** scratch `hf_lfm3_draft/` = 3.3 GB `model.safetensors` sha256
  `e7dfaca71cdeaf5496e372be69e94ddaa5b3ffda2933c866210090028d4189c4`; `validate --verify-tensor-hashes` ->
  `ok=true, issues=[], checked_tensors=287, hashes_verified=true` (all 287 raw stored-dtype bytes match GGUF;
  conv shape only). Tokenizer engine check is structural-only on node3; `validate_hf` automatically runs the real
  `tokenizers` round-trip once the G1 venv is present.

### Footprint (probe-computed; corrected)

| Target | Quant bytes | BF16 embed | Other dense | lm_head bytes | Total |
|---|---:|---:|---:|---:|---:|
| **EXL3 K=4 primary, ExLlamaV3 defaults `-hb 6 -eb 16`** | 700.9 MiB | 500.0 MiB | 2.167 MiB | 187.7 MiB (head 6bpw) | **1.358 GiB** |
| EXL3 K=4, `-hb 4 -eb 16` | 700.9 MiB | 500.0 MiB | 2.167 MiB | 125.2 MiB | 1.297 GiB |
| EXL3 K=4, embed EXL3 + head 4 | 826.2 MiB (incl embed) | 0 | 2.167 MiB | 125.2 MiB | 0.931 GiB |
| EXL3 K=3 ladder, defaults `-hb 6 -eb 16` | 526.2 MiB | 500.0 MiB | 2.167 MiB | 187.7 MiB | **1.188 GiB** |
| EXL3 K=3, embed EXL3 + head 3 | 620.2 MiB (incl embed) | 0 | 2.167 MiB | 94.0 MiB | 0.700 GiB |

**Other dense bytes (non-embed, non-EXL3) = 2,272,512 B = 2.167 MiB** for K3/K4 rows (norms, conv1d F32, 11
attn_gate BF16 matrices). The full dense side with embedding at `-eb 16` is 502.167 MiB = 500.0 MiB BF16 embed +
2.167 MiB other dense. ExLlamaV3 `convert.py` always writes a separate quantized `lm_head` clone at `head_bits`
(default 6) beside the unquantized embedding at `embed_bits` (default 16), so primary output is ~1.36 GiB, not
1.17 GiB. Budget ~5 GB scratch for HF dir + quantizer work/out + logs.

## 4. Verification ruler + PREREG (frozen)

**Fixed ids.** `data/quant_quality/v1` tokenized with the LFM3 GGUF tokenizer (`lfm2` pre-tokenizer) ->
committed `data/quant_quality/v1_lfm3/set.ids.json` (source_set repo-relative `data/quant_quality/v1`; 5 segments x
1,000 ids; exact `decode(encode(text))==text`; source text sha256 recorded; sha256 of ids file
`0bad68ad9d77c8edf19d46b4cdc6bd4d57ea12ff875473388cf5c1d3a2df40c8`). **Scored positions = 4,995** (positions 0..998
predict tokens 1..999 per segment; matches QUANTS.md's 4,995-position convention). **No mixed rulers:** same ids,
same ExLlamaV3 loader/forward path (`attn_mode=flash_attn_nc`, full-sequence cache-less forward as in exllamav3's
`exl3_logits`) for BF16 reference and EXL3 runs; no external pack.

**Runs after G1/G2:** `ref` = `hf_lfm3_draft` (BF16 HF); `exl3_4` = `convert.py -b 4.0 -hb 6 -eb 16 -cb mul1`;
optional `exl3_3` = same with `-b 3.0`; `exl3_4_reload` = reload and rescore a probe subset.

**Per-position rows** (`tools/exl3_ruler.py score`): target logp, argmax, top-64 logp list, finite flag. **Metrics**
(`compare`): KL(ref || run) over ref's top-64 renormalized (a token run omits gets run's 64th logp), mean/median/p99;
top-1 agreement; PPL under ref and run; PPL ratio.

**GATES — honest status (split G0 from review P1):**
- **G0a source lossless — OBSERVED PASS (node3):** probe issues==0, 0 quantized tensors, tensor bytes ==
  `file_size - data_start`, metadata/tokenizer consistent, selftest negctl rejects quantized synthetic GGUF.
- **G0b HF conversion stored-dtype raw byte match — OBSERVED PASS (node3, this commit):** emitted
  `hf_lfm3_draft/model.safetensors` checked against GGUF: **287/287 tensors sha256-identical raw stored bytes**
  (154 BF16 + 133 F32), only `shortconv.conv.weight` reshape metadata `[7,2048]->[2048,1,7]`, `rope_freqs.weight`
  extra key; `validate_hf` returned `ok=true, hashes_verified=true, checked_tensors=287` (the code now also reports
  `hashed_tensors`, `hash_mismatch_count`, `hash_mismatches`; any mismatch sets `hashes_verified=false`; the gates
  evaluator requires all four fields consistent — count 0, list empty, hashed_tensors 287, no fallback for omitted
  fields — negctl-tested). ExLlamaV3 load-time dtype
  casts documented in §3 (same for ref and run). `tokenizers` live roundtrip pending G1 env (structural pass now).
- **G0c internal EXL3 decoder parity — OBSERVED PASS (node3, updated):** `tools/exl3_parity.py --json parity.json`
  compiles UH vendored CPU kernel (`src/dsv41/vendor/exl3_cpu.cpp`, AVX2 tier 1) vs numpy reference:
  52 shape/K rows PASS — base rectangular shapes `(128x256,256x128,256x640,640x256,384x512)` at every **K=1..8**,
  LFM3 actual shapes `(2048x7680, 7680x2048)` at K=4, QFN shapes `(2560x640,640x2560)` at K=1,3,4,6,8;
  **max affine structural rel err 1.05e-5 (gate <=1e-4)**, **max vs exact fp16 codebook rel err 3.77e-4
  (gate <=2e-3)**; negctls: `svh*2` rel diff 0.500, corrupted trellis byte 8.79e-3 (gate >1e-3). Parity JSON sha256
  `e774d131c066b52b75119bb0339dd2b04868986a6666655b04ac21e78aff3771`. **Scope disclaimer: this is internal
  UH CPU kernel vs numpy reference, NOT an ExLlamaV3 external kernel comparison.** Odd half-integer k2 paths (1.5/2.5/
  3.5) are tested in the numpy reference/checkpoint geometry only; UH CPU kernel parity covers integer K=1..8 pending.
- **P0 pipeline integrity (pending G1/G2):** all **4,995** positions finite; target mismatch 0; compare pins the
  frozen ruler (`ids_sha256 == 0bad68ad...`, `ids_version == v1_lfm3`, full 5-segment list, frozen
  `source_text_sha256` map) so custom/partial rows cannot pass; **full-ruler completeness is part of P0.ok** (a
  partial 999-position/`--limit-segments` run fails P0 and returns rc=1, verified by unittest negctl); reload
  determinism artifact `reload.json` is **required** (`gates` fails closed when missing; generated by
  `tools/exl3_ruler.py reload --model q4_out --out reload.json`: **two fresh in-process loads** (fresh
  `Model.from_config/load/unload` each; not separate processes) on a 64-position probe, nested
  `metrics` schema `{positions, finite_all, target_mismatch, mean_kl, max_logp_delta, top1_agreement}` with ids_sha
  and mean KL/max target-logp delta <= 1e-5, target_mismatch 0, top1=1.0; actual `cmd_reload` output is consumed
  end-to-end by `evaluate_artifacts` in unittest); checkpoint inspector
  (`tools/exl3_checkpoint.py inspect`) ok (mul1 marker, shapes, finite scales); greedy 3-prompt no NaN/loop
  (descriptive).
- **P1 quality at 4.0 bpw vs BF16 (pending G1/G2):** overall mean KL <= **0.08**, top-1 agreement >= **90%**,
  PPL ratio (`PPL_exl3 / PPL_ref`) <= **1.03** over 4,995 positions; if missed, record and investigate, do not retune.
- **3.0 bpw ladder:** descriptive only (expected mean KL ~0.10-0.15, top1 ~88-92% by analogy to basalt 3.18bpw);
  P0 still enforced. `evaluate_p1` always reports actual threshold checks (`ok` reflects thresholds, `enforced` is
  true only for `mode=primary`); the artifacts gate requires `P1_quality.mode=="primary"`, `enforced==true`, stored
  `ok==true` **and** recomputes thresholds from raw metrics, so a ladder/failing/tampered compare artifact fails
  gates. No external-pack parity claim.

## 5. Node3 work landed (this branch)

| File | Purpose / evidence |
|---|---|
| `tools/exl3_bootstrap.py` | probe (lossless/metadata/tokenizer/footprint/proposed config), `tokenize` (relative `source_set`), selftest negctl; config now exact; footprint incl lm_head; role_of removed; F32 synthetic payload bug fixed |
| `tools/safetensors_io.py` | pure-Python streaming safetensors writer/reader (BF16/F16/F32/I16/I32/etc), header/offset validation, corruption/truncation negctls |
| `tools/exl3_hf.py` | lossless GGUF->HF emitter + validator (`emit --verify`, `validate --verify-tensor-hashes --json`); config/tokenizer exact; selftest; full-dir scratch emit verified 287/287 |
| `tools/exl3_checkpoint.py` | EXL3 output/checkpoint header+metadata inspector (config quant_method/codebook, trellis/suh/svh/mul1 I32 0x83DCD12D, rectangular, K integer + half-integer, finite scales, dense accounting); selftest with 5 negctls |
| `tools/exl3_ref.py` | numpy EXL3 mul1 reference decoder (fp16 codebook + affine form, rectangular, odd-k2 bitwise test) |
| `tools/exl3_parity.py` | UH CPU kernel vs numpy reference; square/rectangular + LFM3/QFN shapes K=1..8; `--json`; negctls svh*2 + corrupted trellis; internal-scope disclaimer |
| `tools/exl3_backends.py` | ExLlamaV3 scorer backend (same path BF16/EXL3, lazy torch import; target gather indices moved to logits device, GPU path mock-tested) + NumpyForwardBackend for tests |
| `tools/exl3_ruler.py` | `score` (frozen ids -> JSONL, dry-run), `compare` (KL/top1/PPL + P0/P1 gates, mixed-ruler refusal, full-4995 required), `reload` (two-load determinism artifact), `gates` (fail-closed artifact evaluator G0a/G0b/G0c/P0/P1 incl required reload) |
| `tools/exl3_quantize.py` | ready-to-run convert.py harness (dry-run plan by default; `--execute` on G1 venv + scheduled GPU window; validates input; post-run checkpoint inspect; logs/report) |
| `data/quant_quality/v1_lfm3/set.ids.json` | frozen ruler ids, portable relative source_set |
| `tools/test_exl3_bootstrap.py`, `tools/test_exl3_ruler.py` | 19/19 unittest PASS (probe/config/tokenizer/dense_rule, odd-k2/rect ref, ruler metrics/top1/mixed-ruler, GPU-device mock scorer, partial-999 P0 fail, ladder/reload/artifact negctls, quantize plan) |

Selftests re-run evidence: `python3 tools/exl3_hf.py selftest` OK; `python3 tools/exl3_checkpoint.py selftest` OK;
`python3 -m unittest tools/test_exl3_bootstrap.py tools/test_exl3_ruler.py` 19/19 OK; `python3 tools/exl3_parity.py`
52 rows + negctls OK (~71 s node3).

## 6. Ready-to-run post-G1/G2 sequence (node2 scheduled window only)

```sh
# node3 (done): HF dir in scratch; stage/copy to node2 when W1 window opens:
#   ~/scratch/unbiased-halo/exl3-bootstrap/hf_lfm3_draft/  (3.3 GB model.safetensors sha e7df...)
# node2 venv (G1): torch + pinned exllamav3 v1.7.6 ae65478, pinned checkout convert.py
python3 tools/exl3_quantize.py --hf-dir hf_lfm3_draft --work-dir q4_work --out-dir q4_out \
    --bits 4.0 --head-bits 6 --embed-bits 16 --convert <pinned>/convert.py \
    --gguf <on-hand or skip gguf check> --execute --hash-output
python3 tools/exl3_quantize.py --hf-dir hf_lfm3_draft --work-dir q3_work --out-dir q3_out \
    --bits 3.0 --head-bits 6 --embed-bits 16 --convert <pinned>/convert.py --execute --hash-output
python3 tools/exl3_ruler.py score --model hf_lfm3_draft --out ref.jsonl
python3 tools/exl3_ruler.py score --model q4_out --out exl3_4.jsonl
python3 tools/exl3_ruler.py compare --ref ref.jsonl --run exl3_4.jsonl --report compare.json --mode primary
python3 tools/exl3_ruler.py score --model q3_out --out exl3_3.jsonl
python3 tools/exl3_ruler.py compare --ref ref.jsonl --run exl3_3.jsonl --report compare_ladder.json --mode ladder
python3 tools/exl3_ruler.py reload --model q4_out --out reload.json   # required P0 determinism artifact
cp compare.json <artifact_dir>/; cp probe.json hf_validate.json parity.json reload.json <artifact_dir>/
python3 tools/exl3_ruler.py gates --dir <artifact_dir>   # probe/hf_validate/parity/compare/reload all required
```

Dry-run already validated on node3: plan 4.0 input validation `ok=true`; command
`python3 <exllamav3-src>/convert.py -i hf_lfm3_draft -o q_out -w q_work -b 4.0 -hb 6.0 -eb 16 -cb mul1 -d 0`.
Node2 heavy execution requires the orchestrator's serialized window; this worker does not start it.

## 7. Remaining gaps / asks

- No runtime execution yet on node3 (no torch/tokenizers/exllamav3_ext): `tokenizer` live roundtrip and ExLlamaV3
  `Model.load/forward` for BF16/EXL3, plus the scorer backend call (`attn_mode="flash_attn_nc"`, `forward` return
  shape) are verified against v1.7.6 source and ready to run in the G1 venv; first run is the confirmation gate.
- Metadata ref differences are non-blocking: `tokenizer_config` omits omni multimodal fields; `chat_template.jinja`
  is the GGUF template; `generation_config.json` has single eos 124900. If chat/greedy stop parity later matters,
  ctmar can supply the original files or authorize aligning them; do not download large weights.
- Node2/ROCm execution compatibility and window are owned by orchestrator + `pi-exl3-rocm10` card `dc1438`; this
  worker does not duplicate node2 mutation.
- After G1/G2 execution: record compare.json + gates.json, update this doc with actual KL/top1/PPL and footprint
  achieved by convert.py, then request cold review.
