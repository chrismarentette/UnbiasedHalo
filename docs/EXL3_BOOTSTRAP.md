# EXL3 bootstrap — LFM3-Omni-2B BF16 -> EXL3 (card `1ab8e6`, P1)

Status: **node3 read-only feasibility + ruler/PREREG + decode-parity tooling landed; quantizer run blocked on GO**
(no GPU window/download/install performed). Branch `feat/1ab8e6-exl3-bootstrap` off `main` `dedb03b97`.

Scope: prove the **requantize -> load -> decode** pipeline end-to-end on the one full high-precision LLM source on
hand (`LFM3-Omni-2B-BF16.gguf`, arch `lfm3`), establish a fixed ruler against BF16 ground truth, and prove our EXL3
decode kernel matches the format reference. **No claim of parity with any external/best-available EXL3 pack.**

## 1. Read-only findings (2026-12-30, node3/node1 SSH + live tool output)

Source model (identical file on node1 and node3, 3,466,628,608 bytes; cached HF LFS sha256
`58a6d91f532e4685336ec90699d425f89f61bffa1b0bc685bf7ae9e09f72efff`):

- node3 `/home/ctmar/models/LFM3-Omni-2B/LFM3-Omni-2B-BF16.gguf` (+ `mmproj-...-BF16.gguf`), node1
  `/home/ctmar/models/LFM-GGUF/LFM3-Omni-2B/` same files.
- Probe result (`python3 tools/exl3_bootstrap.py probe ...`): **287 tensors, 154 BF16 + 133 F32, zero quantized
  tensors**; `data_start=8,249,600`, sum of tensor extents `3,458,379,008` == `file_size - data_start` (packed
  losslessly, no gaps/overlaps); arch `lfm3`, 24 layers = 13 shortconv + 11 gated attention
  (`head_count_kv` array `[0,0,4,0,4,...]`, keys/values 4 heads x 128, queries 16 x 128); hidden 2048, FFN 7680,
  vocab 128,000, `l_cache=7`, sliding window 256 on layers 4/8/12/16/20, `rope_theta` 1e6, `rope_theta_swa` 1e4,
  `rms_norm_eps` 1e-5; no `output.weight` (token embedding tied).
- Tokenizer is complete in GGUF: GPT-2 byte-level BPE, 128,000 tokens, 293,320 merges, token types
  1/3/4/5 = 124,893/126/14/2,967, `pre=lfm2`, bos 124894, eos 124900, pad 124893, add_bos/add_eos false, chat
  template present. `tools/strata_tokenizer.py` already implements the `lfm2` pre-tokenizer (llama3 pattern +
  ignore_merges); tokenization of `data/quant_quality/v1` round-trips byte-exactly (see §4).

Node environments (read-only checks):

| Node | CPU/RAM | GPU / driver | Python / ML stack | Verdict for quantizer |
|---|---|---|---|---|
| node3 | Ryzen 7 3750H, 8 threads, 28 GiB (26 GiB avail), 230 GB free | GTX 1050, 3,072 MiB, driver 580.196.11 (**sm_61**, below ExLlamaV3 CUDA sm_75; 3 GB VRAM too small for 2B BF16) | Python 3.14.4, numpy 2.3.5 only; no torch/transformers/safetensors/exllamav3; g++ 15.2 | **Not quantizer GPU**; usable for CPU probes/parity (done) and CPU reference decode if torch-CPU is installed later |
| node1 | 16 threads, 14 GiB (4 GiB avail while Hermes runs) | RTX 4060, 8,188 MiB (7,335 MiB used by Hermes), driver 595.112.13 | Python 3.14.4, no torch; no `nvcc`/ROCm found in PATH | **Only viable GPU execution host if a CUDA torch + ExLlamaV3 env is installed**, and ONLY in an operator-approved exclusive window with Hermes unloaded (currently 7.3/8 GB VRAM and 10/14 GB RAM used) |
| node2 | high CPU, ~121 GiB UMA, 16+ threads | Radeon 8060S iGPU, ROCm 6.2 (`rocminfo` gfx1151, `hipcc`) | Python 3.14.4, no torch/vllm/exllamav3 | Workhorse RAM/CPU, but ExLlamaV3 README targets ROCm 10 for AMD gfx10+; ROCm 6.2 may be incompatible without an upgrade/venv, and node2 is busy with UH `4926cb`/`757cb3` gates |

Constraints honored: no node2 heavy jobs, no node1/2 GPU work, no installs/downloads, no live/default mutation, no
merge/push/card-done. Targeted `rg`/reads only — **no `.codegraph/` in this repo**.

## 2. Path from on-hand BF16 GGUF to ExLlamaV3 quantizer input

ExLlamaV3 `convert.py -i <input_dir> -o <output_dir> -w <working_dir> -b <bitrate>` requires an **HF-format model
directory**. The on-hand source is GGUF, not HF. Overall feasibility: **lossless weights extraction is straightforward
and carries no precision risk; the blocker is the HF config/tensor-name/tokenizer packaging plus toolchain/GPU GO.**

1. **Weights (lossless, provable).** Every tensor is BF16 or F32, and GGUF stores `ne0` fastest. For all 2-D linear
   weights the flat tensor is already HF's `[out_features, in_features]` layout with **no transpose**:
   - `token_embd.weight` GGUF `[ne0=2048, ne1=128000]` -> flat `[128000, 2048]` = HF `model.embed_tokens.weight`
     (tied; no `output.weight` to synthesize).
   - `blk.N.ffn_{gate,up,down}.weight`, `attn_{q,k,v,output}.weight`, `shortconv.{in,out}_proj.weight` ->
     `[ne1, ne0]` = HF Linear `[out, in]`, raw BF16 bits copied byte-for-byte.
   - `shortconv.conv.weight` GGUF `[7, 2048]` (`ne0=7` taps, `ne1=2048` channels) -> flat `[2048, 7]` -> HF
     `Conv1d` weight `[2048, 1, 7]` (reshape/unsqueeze only; same bytes).
   - Norms, `rope_freqs.weight`, and `attn_gate.weight` stay F32/BF16 as stored.
   - `tools/exl3_bootstrap.py probe` validates all extents and emits the complete proposed GGUF->HF map
     (`proposed_tensor_map` in `--json`); **0 unmapped names**, 82 names whose LFM3-only HF spelling is marked
     *unverified* until checked against upstream `Lfm3ForCausalLM` (see GO G1).
2. **Config (derived from GGUF metadata, proposal).** Probe emits a candidate `config.json`: `architectures:
   ["Lfm3ForCausalLM"]`, `model_type: "lfm3"`, `hidden_size 2048`, `intermediate_size 7680`,
   `num_hidden_layers 24`, `num_attention_heads 16`, `num_key_value_heads 4`, `head_dim 128`, `vocab_size 128000`,
   `max_position_embeddings 128000`, `rms_norm_eps 1e-5`, `rope_theta 1e6`, `rope_theta_swa 1e4`,
   `sliding_window 256`, `layer_types` (`conv` for `head_count_kv==0`, `full_attention` otherwise),
   `conv_L_cache 7`, special ids, `tie_word_embeddings true`. The LFM3-only norms (`post_attention_norm`,
   `post_ffw_norm`) and the gated-attention flag agree with the GGUF presence of `attn_gate` on attention layers,
   but **exact config key names/model_type must be verified against upstream ExLlamaV3's LFM3 config class** before
   writing `config.json`.
3. **Tokenizer.** GGUF contains the entire tokenizer; `tools/strata_tokenizer.py` reproduces it and our ruler ids are
   generated with it. HF `tokenizer.json` / `tokenizer_config.json` / `special_tokens_map.json` can either be
   generated from the GGUF vocab+merges+token_type (deterministic, no network; writer still to add after checking
   ExLlamaV3's save/load expectations) **or** fetched from the original HF repo (small metadata only, ~MB, no weights;
   requires GO). The cached HF repo on node3 is GGUF-only (contains `.gitattributes`, README, LICENSE and GGUF files),
   so original config/tokenizer files are not on disk.
4. **Quantizer execution path (blocked on installs/GO):** no node has torch or ExLlamaV3 installed. ExLlamaV3's
   quantizer needs its compiled CUDA/ROCm extension (`exllamav3_ext`). Node3's GTX 1050 (sm_61, 3 GB) is below the
   README's sm_75 minimum; node1's RTX 4060 (sm_89, 8 GB) is supported but currently 7.3 GB busy with Hermes;
   node2 is ROCm 6.2 vs README ROCm 10 target. **Least disruptive recommended window:** node1 exclusive GPU window
   (Hermes unloaded, bounded `torch` CUDA wheel + pinned ExLlamaV3 source in an isolated venv; no system installs),
   estimated ~15 min setup/download (if wheels not cached) + ~2-5 min quantize + ~5-10 min ruler = ~30-45 min window.
   Alternative: node2 exclusive ROCm window ONLY if we first confirm a torch/ROCm + ExLlamaV3 build works on ROCm 6.2
   gfx1151 (otherwise an upgrade would be a policy/GO item and node2 is currently occupied).

### Quant target and footprint (probe-computed, not the 2-4 GB first guess)

`attn_gate.weight` is `[2048, 16]` (16 per-head gates): its output axis is **not** a multiple of 128, so it must stay
dense BF16 (ExLlamaV3 EXL3 uses 16x16 tiles plus 128-wide Hadamard blocks; UH `exl3::supported()` requires k,n
multiples of 128). 143 matrices are EXL3-eligible (both axes multiples of 128); 144 tensors stay dense.

| Target | Embedding | Quant bytes | Dense bytes | Total |
|---|---:|---:|---:|---:|
| **EXL3 4.0 bpw (K=4), primary** | BF16 tied embed | 701 MiB | 502 MiB | **1.175 GiB** |
| EXL3 4.0 bpw (K=4) | EXL3 embed | 826 MiB | 1.4 MiB | 0.809 GiB |
| EXL3 3.0 bpw (K=3), ladder | BF16 tied embed | 526 MiB | 502 MiB | 1.004 GiB |
| EXL3 3.0 bpw (K=3) | EXL3 embed | 620 MiB | 1.4 MiB | 0.608 GiB |

Recommendation: primary **4.0 bpw (K=4)**, embedding left BF16 first (matches common ExLlamaV3 default retention and
avoids an embedding-format variable in the first bootstrap); optional **3.0 bpw (K=3)** ladder for the curve. Budget
~5 GB scratch for HF dir + quantizer working dir + output + tokenizer/ruler logs.

## 3. Verification ruler (PREREG — frozen before the quantizer runs)

**Fixed inputs.** `data/quant_quality/v1` (`code`, `docs`, `english`, `multilingual`, `agent`) tokenized with the
LFM3 GGUF's own tokenizer (`lfm2` pre-tokenizer), first 1,000 tokens per segment -> committed
`data/quant_quality/v1_lfm3/set.ids.json` (exact `decode(encode(text)) == text` checked; source text sha256 recorded in
the id file). 5,000 positions total. **No mixed rulers:** every compared run uses the same ids and is evaluated against
the same BF16 reference in the same harness/flags; no external pack or second model is mixed in.

**Runs.**
- `ref`: BF16 HF dir converted losslessly from the GGUF (weights byte-checked against GGUF extents).
- `exl3_4`: EXL3 K=4 quantized by ExLlamaV3 `convert.py` from `ref`.
- `exl3_3` (optional ladder): EXL3 K=3 from the same `ref`.
- `exl3_4_reload`: load `exl3_4` a second time and re-score a probe subset (determinism/load-integrity).

**Per-position collection.** Teacher-forced logits on each segment: target log-prob, argmax token, top-64
token/log-prob list (natural log), plus finite-logit check. Compute for each run against `ref`:
- KL(`ref` || run) over `ref`'s top-64 tokens (both renormalized to that set, a missing token gets run's 64th logp —
  same definition as `tools/quant_quality.py compare`), per position and per segment: mean, median, p99;
- top-1 agreement = share of positions where run argmax == ref argmax;
- perplexity from target log-probs per segment and overall.

**GATES (P0 = stops the bootstrap; P1 = primary quality acceptance; descriptive = reported, no pass/fail).**
- **G0 source lossless:** probe issues == 0; 0 quantized tensors; tensor bytes equal `file_size - data_start`;
  proposed map covers all tensors; converted BF16 HF weights match GGUF tensor bytes (per-tensor sha256) exactly.
  *Observed on node3 now: PASS (`tools/exl3_bootstrap.py probe`, `selftest`).*
- **G0b tokenizer/ruler frozen:** 5 segments x 1,000 ids generated from the GGUF tokenizer, byte-exact round-trip,
  `source_text_sha256` recorded. *Observed now: PASS (`data/quant_quality/v1_lfm3/set.ids.json`).*
- **G0c our EXL3 decoder parity:** `tools/exl3_parity.py` compiles the UH CPU kernel
  (`src/dsv41/vendor/exl3_cpu.cpp`, AVX2 tier 1 on node3) against the numpy reference `tools/exl3_ref.py` on
  synthetic 256x256 mul1 trellis matrices, K=1..8: **affine structural max relative error <= 1e-4** (declared
  tolerance; observed <= 2.3e-6), **vs exact fp16 codebook max relative error <= 2e-3** (observed <= 2.7e-4), and
  negctl (`svh*2`) relative difference > 0.1 (observed 0.500). *Observed now: PASS all K=1..8, tier=1.*
- **P0 pipeline integrity:** HF `ref` and EXL3 outputs load through the same ExLlamaV3 LFM3 path; all 5,000 positions
  produce finite logits; `ref` and `exl3_4` greedy generation on 3 short fixed prompts (<=128 tokens) terminates on
  EOS/length with no NaN/repetition loop; `exl3_4_reload` matches `exl3_4` on the probe subset (allow <= 1e-5 logp
  delta only if hardware kernels vary, otherwise exact); `exl3_4` checkpoint config reports K=4/mul1 and all
  `suh`/`svh` are finite.
- **P1 quality at 4.0 bpw vs BF16:** overall mean KL <= **0.08**, top-1 agreement >= **90%**, PPL ratio
  (`PPL_exl3 / PPL_ref`) <= **1.03**. Rationale for the provisional thresholds (no external-pack claim): Basalt's
  EXL3 3.68 bpw vs BF16 on Qwen4 measured mean KLD 0.062, top-1 91.95%, PPL 3.3154 vs 3.2733 (+1.3%); UH's own
  Q8_0-referenced yardstick puts 4-5 bpw K-quants at ~0.03-0.06 mean KL / 93-95% top-1. If 4.0 bpw misses these,
  record the numbers and investigate (ruler/harness/quantizer bug), do not move the gate or mix a new ruler.
- **Descriptive (3.0 bpw ladder):** report the same metrics; expect roughly mean KL ~0.10-0.15, top-1 ~88-92% by
  analogy to 3.18 bpw (mean KLD 0.097, top-1 90.0%); no pass/fail at this stage.
- **Greedy token parity (descriptive):** BF16 vs EXL3 greedy tokens on the 3 fixed prompts: record first divergence
  positions and ref/exl3 top-2 margins at divergence. Quantized near-ties are expected; >95% prefix equality and no
  crash is an integrity signal, not a quality claim.

## 4. Node3 work landed in this worktree

| File | What it does | Evidence |
|---|---|---|
| `tools/exl3_bootstrap.py` | `probe` (GGUF losslessness/metadata/tokenizer/footprint + proposed HF config/map), `tokenize` (fixed ruler ids with exact roundtrip), `selftest` (negctl: quantized tensor rejected; byte-boundary tokenizer roundtrip) | `probe` PASS on LFM3 GGUF; `selftest` PASS; `--json` report in scratch `~/scratch/unbiased-halo/exl3-bootstrap/exl3_probe.json` |
| `data/quant_quality/v1_lfm3/set.ids.json` | frozen LFM3 ruler ids: 5 segments x 1,000 tokens, source text sha256, exact roundtrip | generated by `tokenize`; 28,271 bytes |
| `tools/exl3_ref.py` | pure-numpy EXL3 mul1 reference decoder (bitwise state read, mul1 fp16 codebook + affine form, Hadamard transform, `weight`/`apply`) | used by parity; no torch/ExLlamaV3 dependency |
| `tools/exl3_parity.py` | compiles UH vendored CPU kernel via g++/ctypes on node3, compares K=1..8 against reference, negctl `svh*2` | PASS: affine rel <= 2.3e-6, fp16-codebook rel <= 2.7e-4, negctl 0.500 |

Not done on node3 (by design/block): weights conversion to HF dir (needs verified LFM3 HF naming/config/tokenizer
packaging), ExLlamaV3 quantizer run (no torch/ExLlamaV3, no GPU window/GO), BF16-vs-EXL3 ruler scoring (needs loaded
models on an execution host), native UH Lfm3 architecture runner (UH currently has `lfm2moe` poly and dsv41 EXL3
kernels, not LFM3 hybrid conv/attention; this bootstrap explicitly evaluates pipeline/via ExLlamaV3 reference and
proves our EXL3 decode kernel on synthetic matrices).

## 5. Exact GO asks (orchestrator/ctmar)

1. **G1 — ExLlamaV3 source + isolated ML env:** approve fetching/pinning ExLlamaV3 source (code only, git clone/pip
   source, MIT) and installing a matching `torch` (+ `transformers`/`tokenizers`/`safetensors`/`exllamav3_ext`) in
   an isolated venv on the chosen execution host. No system installs. Expose exact commit + versions in the card.
2. **G2 — execution host/window:** recommended **node1 exclusive GPU window** (RTX 4060 8 GB, CUDA 13.0 driver,
   Hermes must be paused/unloaded; current 7.3/8 GB VRAM + 4/14 GB RAM free) with node1 RAM cap monitored; duration
   ~30-45 min including download/install if not cached. Fallback: node2 exclusive ROCm window only after confirming
   ExLlamaV3/torch builds on ROCm 6.2 gfx1151 (otherwise ROCm upgrade = separate policy GO; node2 busy now).
   No node2 heavy job started by this worker.
3. **G3 — LFM3 HF metadata/tokenizer packaging:** either approve a small metadata-only fetch from the original HF
   LFM3 repo (config/tokenizer files, no weights; ~few MB) **or** authorize generating `tokenizer.json`/config from
   the on-hand GGUF once G1's ExLlamaV3 `Lfm3ForCausalLM` loader/config class confirms exact keys and LFM3-only tensor
   names (82 proposed names flagged in probe `--json`). No model weights download needed (BF16 source on hand).
4. **G4 — quantizer ladder confirmation:** default GO ask covers 4.0 bpw primary + 3.0 bpw optional ladder from the
   same BF16 HF dir; if only one, run 4.0 bpw first and freeze its numbers before any retry.

Next action after GO: G1/G2 install + verify peer environment health, generate/verify HF dir (G0 lossless byte
checks), run ExLlamaV3 `convert.py` at K=4, then run the frozen ruler (§3) and record results against G0/P0/P1.
