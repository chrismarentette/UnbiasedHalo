# EXL3 loader & config surface (cards `16cab6` + `54b412`, workstream f)

Status: **host-side loader/config boundary reconciled with the canonical full EXL3 pack v1 schema
(`feat/dd955f-exl3-packfmt` @ `4469d7e75`, `docs/EXL3_PACK_FORMAT.md`) on `feat/54b412-exl3-loader-v2`
off `main` `e0f4abfa4`. CPU-only synthetic + canonical-fixture tests pass; no engine decode integration,
no GPU/device test, no model/weight download.** Follow-up card `965fc1` adds the QFN-specific
structural validator `tools/exl3_qfn_validate.py` + deterministic synthetic fixture/tests
`tools/test_exl3_qfn_validate.py` (see §7.1) — still structural-only, no real QFN EXL3 weights.

The loader now consumes the canonical single-file `uh-exl3-pack` v1 format **directly and natively**
(magic `UHX3PACK`, 80-byte header, JSON manifest, v8 per-expert layout tables, half-step bitrates,
embeddings, n-gram tables, bias and aux sidecars). The earlier `16cab6` directory schema
(`manifest.json` `"exl3-pack"` v1 + `EXL3PK01` 32-byte container) is retained only as an **explicit
versioned legacy-directory adapter** (`Exl3PackSchema::LegacyDirectoryV1`); it is never selected by
accident and all of its fail-closed hardenings (path containment, depth guard, uint64 checks, metadata
caps) are preserved. Canonical packfmt branch files were read only and are not modified by this card.

Owned files in this workstream:

| File | Role |
|---|---|
| `include/strata/exl3_loader.hpp` | public contract: schema tag, canonical header/type constants, canonical descriptors, legacy descriptors, family hooks, CLI/env selection API |
| `src/core/exl3_loader.cpp` | fail-closed canonical single-file parser/validator + legacy directory adapter + selection implementation (strict small JSON reader, no external deps) |
| `tests/core/exl3_loader_test.cpp` | synthetic legacy-pack positive tests/negctls + canonical packfmt fixture cross-check + canonical builder negctls; `--check PACK` CLI mode |
| `tests/data/exl3/synthetic.exl3pack` | canonical packfmt fixture cross-check copy (identical blob from packfmt @ `4469d7e75`, sha256 `0b64f132a1332f96fd5ee239e8c48749e602c734771e15da6e86b041c37ba5ce`) |
| `CMakeLists.txt` | registers `exl3_loader_test` under `STRATA_BUILD_TESTS` (unchanged by 54b412) |
| `docs/EXL3_LOADER_CONFIG.md` | this contract/design/evidence record |

Read-only references consulted: `docs/EXL3_PACK_FORMAT.md`, `include/strata/exl3_pack.hpp`,
`src/core/exl3_pack.cpp`, `tests/core/exl3_pack_test.cpp` and `tools/exl3_pack.py` on
`feat/dd955f-exl3-packfmt`; `include/strata/artifact/*`, `src/artifact/strata_reader.cpp`,
`tools/strata_pack.py`, `tools/iq_pack.py`, `docs/MODELS.md`, `docs/BACKENDS.md`,
`docs/MODEL-FILES.md`, and the bootstrap branch (`docs/EXL3_BOOTSTRAP.md`, `tools/exl3_bootstrap.py`,
`tools/exl3_ref.py`, ruler ids). **No `.codegraph/` index exists in this repo; targeted `rg`/reads
were used.**

## 1. Canonical single-file schema (preferred, consumed directly)

A canonical pack is one file (normally `.exl3pack`), detected by content magic `UHX3PACK` (or the
`.exl3pack` suffix for malformed-magic fail-closed reporting). The loader reads the header, manifest
and binary layout tables, and `stat`/range-checks payload extents; **weight payload bytes are never
read**.

### 1.1 Canonical header (80 bytes, little-endian)

| Offset | Size | Field | Rule enforced fail-closed |
|---:|---:|---|---|
| 0 | 8 | magic | exact `UHX3PACK` |
| 8 | 4 | version | `1` |
| 12 | 4 | header_bytes | exactly `80` |
| 16 | 4 | flags | exactly `0` |
| 20 | 4 | reserved0 | exactly `0` |
| 24 | 8 | manifest_offset | `>= 80`, 8-byte aligned, range inside file |
| 32 | 8 | manifest_bytes | `<= 64 MiB` loader metadata cap, range inside file |
| 40 | 8 | tables_offset | `>= 80`, 8-byte aligned, range inside file |
| 48 | 8 | tables_bytes | range inside file |
| 56 | 8 | data_offset | `>= 80`, `<= file_bytes`, exact multiple of `alignment` |
| 64 | 8 | file_bytes | must equal actual file size |
| 72 | 4 | alignment | power of two in `[16, 1 MiB]` |
| 76 | 4 | reserved1 | exactly `0` |

Manifest and tables section starts must be 8-byte aligned (`PackWriter` emits 8-byte aligned
tables/manifest; readers enforce it) and must not overlap (when both non-empty). No range arithmetic may wrap
uint64. EOF/size is taken from the same open `ifstream` used for the header, manifest, table records
and embedded sidecar reads (TOCTOU-safe single-handle validation).

### 1.2 Canonical manifest (`"format": "uh-exl3-pack"`, `"version": 1`)

Required top-level: `format`, `version`, `tensors` array. Optional: `model_config` object,
`files` aux array, `expert_layouts` array, `model_name`, plus self-description fields (`exl3`,
`types`, `source`) which are accepted as metadata. `family` is supported as an optional explicit
declaration; otherwise the family is derived from `model_config.model_type` / aux `config.json`
`model_type` (see §4). JSON is parsed by the strict in-tree reader: no duplicate object keys, no
control chars, valid UTF-8 escapes, depth capped at 64 (no stack overflow), trailing data rejected.

Tensor kinds validated (all offsets/sizes are non-negative int64/uint64, checked in-range and at or
after `data_offset`):

- `exl3_matrix`: `name,k,n,k2,cb,type_id,blob_offset,blob_bytes,placement,K` required; optional
  `bias_offset/bias_bytes` default `0/0`. `k,n` positive int32 multiples of 128; `k2` in
  `{2,4,6,8,10,12,14,16}` (integer K=1..8) or `{3,5,7}` (half-steps K=1.5/2.5/3.5); half-steps
  require `cb=2` (mul1); `cb` 0..2; `type_id` must equal `0xE300|(cb<<5)|k2`; `K` (int or half
  double) must equal `k2/2`; `placement` 0..4; `blob_bytes == 2*k + 2*n + (k/16)*(n/16)*(16*k2)`
  (overflow-checked); optional bias is `bias_bytes == 2*n` fp16 bits and requires non-zero offset,
  while zero bias bytes requires `bias_offset == 0`.
- `dense`: `name,kind,dtype,blob_offset,blob_bytes,placement` required; optional `rows/cols`
  (non-negative int32) and `shape` (non-empty positive int32 dims). `dtype` is any non-empty raw
  safetensors dtype string; for `F16`/`BF16`/`F32`, `shape*dtype_size` must equal `blob_bytes`.
- `exl3_token_embedding`: `rows,dim,K,k2,groups,row_words,row_offset,row_bytes,signs_offset,signs_bytes,placement`,
  optional `swappable` default true. `rows,dim` positive int32, integer `K` 1..8, `k2==2*K`,
  `groups==ceil(dim/256)`, `row_words==groups*(1+16*K)`, `row_bytes==2*row_words`,
  `signs_bytes==groups*256*2`; row span `rows*row_bytes` and signs range in bounds.
- `exl3_ngram_table`: `rows,dim,K,k2,row_words,row_offset,row_bytes,num_heads`,
  `head_bias_offset/bytes`, `head_offsets_offset/bytes`, `head_vocab_sizes_offset/bytes`,
  `layer_multipliers_offset/bytes`, `placement`, optional `swappable` default true. Shape/K fields
  are range-checked **before** computing `dim*K`, then `dim*K` is multiplied with checked uint64
  arithmetic (`dim*K % 16 == 0`), matching packfmt r4;
  `row_words==1+dim*K/16`, `row_bytes==2*row_words`, `head_bias_bytes==num_heads*dim*2`,
  `head_offsets/vocab_sizes_bytes==num_heads*8`, `layer_multipliers_bytes % 8 == 0`; all aux and row
  ranges in bounds. Optional `hash` must be an object; if its `codebook` field is present it must be
  `"mul1"` (no silent mcg-as-mul1 decode); raw `hash_json` is preserved.

Duplicate tensor names across matrices/dense/embeddings are refused.

- `files` aux sidecars: each `{name, blob_offset, blob_bytes}`. `name` is a validated safe relative
  segment path (`[A-Za-z0-9._+-]` per `/`-separated segment, no `.`/`..`, no leading `/`, no `\\`, no
  `:`), unique, `<= 64 MiB` (metadata cap), and range-checked at/after `data_offset`.
- `expert_layouts`: each layout is `{name,layer,n_experts,n_embd,n_ff,record_bytes=32,table_offset,table_bytes,placement_default,roles[3]}`.
  `layer` non-negative int32 unique across layouts; `n_experts/n_embd/n_ff` positive int32;
  `n_embd,n_ff` multiples of 128; `table_bytes==n_experts*32` (and `<= 64 MiB` loader cap);
  `placement` 0..4; table range wholly contained inside `[tables_offset,tables_offset+tables_bytes)`.
  Roles must be exactly `gate[k=n_embd,n=n_ff,gu_type]`, `up[same,gu_type]`,
  `down[k=n_ff,n=n_embd,d_type]`. Every 32-byte LE record is read and validated: `offset` 64-byte
  aligned and blob in bounds at/after `data_offset`; `gu_type`/`d_type` valid EXL3 type tags
  (half-step k2 requires cb=2); `gate_up_bytes == align64(gate)+align64(up)`;
  `blob_bytes == gate_up_bytes + down_bytes`; `flags == 0`; `reserved == 0`; placement 0..4.
  Mixed-rate per-expert records (e.g. fixture expert 0 gu K3/down K2, expert 1 gu K4/down K1.5) are
  preserved as-is.

### 1.3 Embedded config/tokenizer sidecars

For canonical packs the loader exposes the manifest's `model_config` object (or aux `config.json`
fallback) as `config_json` and the aux `tokenizer.json` (exact name preferred, else a safe name
ending in `tokenizer.json`) as `tokenizer_json`. Both sidecars are required and must be valid JSON
objects; each read is capped at 64 MiB and comes from the same pack handle. `config_source` and
`tokenizer_source` record where the resolved bytes came from (`manifest:model_config`,
`aux:config.json`, `aux:tokenizer.json`, or `override:<path>`).

## 2. Legacy directory adapter (explicit schema, retained from `16cab6`)

Selected only for a directory containing `manifest.json`, a JSON manifest path, or a non-`.exl3pack`
non-canonical file. A legacy pack is a directory with `manifest.json` format `"exl3-pack"`, version 1,
`family`, `data_file`, `config_path`, `tokenizer_path`, `tensors`; each referenced binary container
has an `EXL3PK01` 32-byte header (`version=1`, `header_bytes>=32`, `flags=0`, `reserved=0`,
`payload_bytes == file_size - header_bytes`) and absolute manifest plane offsets. Legacy supports
only `exl3` (integer K=1..8, cb 0..2, k/n multiples of 128, trellis/suh/svh planes) and `dense`
(`bf16/f16/f32` with explicit `shape`); half-step k2, embeddings, ngram, expert layouts and bias
require the canonical schema. All 16cab6 hardening is preserved: normalized relative paths (no
`..`/`.`/aliases/absolute/backslash), canonical root containment with symlink-escape refusal for
manifest/config/tokenizer/tensor files, shared canonical-file overlap detection across planes,
plane alignment/in-header/past-EOF checks, 64 MiB metadata cap, depth-64 JSON guard, uint64 overflow
checks, and explicit family refusal before payload validation.

## 3. Public API (`include/strata/exl3_loader.hpp`)

- `Exl3PackSchema { LegacyDirectoryV1, CanonicalSingleFileV1 }`; `Exl3Pack::schema` is always set.
- Canonical constants: `kExl3CanonicalMagic`, `kExl3CanonicalHeaderBytes=80`, alignment/type/embed
  constants; inline helpers `exl3_valid_k2`, `exl3_K_of_k2`, `exl3_half_step_k2`, `exl3_type_id`,
  `exl3_parse_type_id`, `exl3_canonical_matrix_bytes`. `exl3_type_id`/`exl3_parse_type_id` enforce
  the half-step rule (`k2` 3/5/7 requires `cb=2` mul1), consistent with the manifest/expert loaders.
- Canonical descriptors on `Exl3Pack`: `matrices` (`Exl3MatrixDesc`), `dense` (`Exl3DenseDesc`),
  `embeddings` (`Exl3EmbeddingDesc` with `Exl3EmbeddingKind`), `expert_layouts`
  (`Exl3ExpertLayoutDesc` with `Exl3ExpertRecord`/`Exl3ExpertRole`), `aux_files`
  (`Exl3AuxFileDesc`), `raw_manifest_json`, `model_config_json`, `config_json`, `tokenizer_json`,
  `config_embedded`, `tokenizer_embedded`, `config_source`, `tokenizer_source`, `pack_path`.
  `exl3_tensors`/`dense_tensors` count matrices/dense respectively; `exl3_bytes` sums canonical
  matrix blob+bias bytes; `dense_bytes` sums dense blob bytes. For legacy packs those vectors are
  empty and `manifest`/`tensors`/paths carry the adapter view as before.
- `load_exl3_pack(path, out, err)` auto-dispatches canonical single-file vs legacy directory.
- `resolve_exl3_assets(pack, config_override, tokenizer_override, ...)`: CLI/env overrides replace
  embedded/pack assets for either schema; without overrides canonical returns empty path outputs
  (content is embedded in `Exl3Pack`/`Exl3Selection` json fields) while legacy returns resolved paths.
  Canonical config/tokenizer overrides are always validated as JSON objects, including on
  family-less packs; selection propagates the single validated read (no duplicate reread/TOCTOU gap).
- `Exl3Selection` adds `pack_schema`, `pack_path`, `config_json`, `tokenizer_json`; `model_path` is
  the canonical pack file for canonical schema and the pack root for legacy.

## 4. Config / tokenizer & family resolution

- Canonical family resolution order: optional manifest `"family"`, else `model_config.model_type`
  (or aux `config.json` `model_type` when `model_config` is absent). If no family is declared the
  canonical pack is still structurally validated (needed for the packfmt synthetic fixture, which has
  no `model_type`) but no family-specific config check runs. If a family is declared it must have a
  hook: unknown families are refused with `unsupported EXL3 model family (architecture '...')`;
  both `lfm3` and `qwen4exp` run full family validation (`implemented=true`).
- LFM3 config validation (grounded in the bootstrap branch's verified ExLlamaV3 v1.7.6 Lfm3 keys):
  JSON object, `model_type == "lfm3"`, positive integers `hidden_size`, `intermediate_size`,
  `num_hidden_layers`, `num_attention_heads`, `vocab_size`, positive finite `norm_eps`, `layer_types`
  array of `conv`/`full_attention`/`sliding_attention` with length `num_hidden_layers`, optional
  boolean `tie_word_embeddings`. Works identically on files and embedded canonical JSON.
- QFN/qwen4exp config validation (grounded in llama.cpp `conversion/qwen4exp.py` + `conversion/qwen.py`
  hparams merged with `text_config`, and the engine geometry in `include/strata/core/geometry.hpp`):
  JSON object with top-level `model_type == "qwen4exp"`; remaining keys are read from `text_config`
  when present, else the top level. Optional `architectures` (when present, non-empty array naming `Qwen4ExpForCausalLM` or
  `Qwen4ExpForConditionalGeneration`); required positive integers `hidden_size`,
  `num_hidden_layers`, `num_attention_heads`, `vocab_size`, one of `moe_intermediate_size` /
  `expert_intermediate_size` / `intermediate_size`, and one of `num_experts` / `num_local_experts` /
  `n_routed_experts` / `expert_count`; optional positive `num_key_value_heads`, `head_dim`; required
  positive finite `rms_norm_eps` (or `norm_eps`); required `layer_types` array of exact length
  `num_hidden_layers` with entries `linear_attention` or `full_attention`; optional boolean
  `tie_word_embeddings`. This is a config/tokenizer/tensor-name surface guard: no real QFN EXL3
  checkpoint is on hand yet, so it does not claim QFN tensor-layout completeness.
- Tokenizer validation (`lfm3` and `qwen4exp`): file, directory with `tokenizer.json`, or embedded
  `tokenizer.json`; non-empty valid JSON object with a `model` object whose `type == "BPE"`. Content/schema
  is validated regardless of extension (garbage non-`.json` paths refused, not trusted by suffix).
- CLI/env overrides (`--exl3-config`/`STRATA_EXL3_CONFIG`, `--exl3-tokenizer`/`STRATA_EXL3_TOKENIZER`)
  are normalized absolute paths and validated; they may point outside the pack directory (e.g. an
  operator's GGUF-derived directory). Precedence is **CLI > env > manifest/embedded**.

## 5. Selection: manifest / config / CLI / env

Flags (exl3-prefixed so they do not collide with `strata`/`strata-poly` flags):

| Flag | Meaning |
|---|---|
| `--exl3-pack DIR\|manifest.json\|PACK.exl3pack` | select an EXL3 pack (legacy dir or canonical file) |
| `--exl3-format exl3\|gguf\|strata` (`native` alias) | force and cross-check format |
| `--exl3-config FILE` | config override |
| `--exl3-tokenizer FILE\|DIR` | tokenizer override |
| `--model PATH` | recorded for selection/auto-detection only (existing engines keep owning it) |

Environment keys (fixed table in `exl3_env_keys()`): `STRATA_EXL3_PACK`, `STRATA_EXL3_FORMAT`,
`STRATA_EXL3_CONFIG`, `STRATA_EXL3_TOKENIZER`. Precedence **CLI > env > auto-detection**;
config/tokenizer additionally fall back to the manifest/embedded paths.

Precedence and rules:

1. Format forced by `--exl3-format` / `STRATA_EXL3_FORMAT`: `exl3` requires a pack path; `gguf`/`strata`
   require `--model` and refuse a pack path; a `--model` whose magic disagrees with the forced format
   is refused.
2. Otherwise a pack path (CLI or env) selects `Exl3Pack`; `--exl3-pack` and `--model` together are a
   conflict error.
3. Otherwise `--model` is auto-detected by content: `GGUF` magic -> `Gguf`; `STRATA\0\x01` magic ->
   `NativeStrata`; `UHX3PACK` canonical magic or a `.exl3pack` file -> `Exl3Pack`; a directory with
   `manifest.json` or a `.json` manifest -> `Exl3Pack` (legacy adapter); anything else is refused.
4. No pack/env/model is a hard error listing the accepted selectors.
5. For `Exl3Pack`, selection loads and validates the pack (schema + family hook when declared) and
   resolves config/tokenizer before returning; `Exl3Selection::exl3_validated` is true only after
   that succeeds. `Gguf` and `NativeStrata` selections are passed through to existing readers.

The environment lookup is table-driven (`process_env_lookup(const char* name)` called with the four
table keys), because `include/strata/core/switches.h`'s closed-world registry/ceiling
(`tools/switches_ceiling.txt` = 852) is frozen and adding literal switches would require pruning
unrelated knobs. `tools/check_switches.py` passes (852 == 852; dynamic-name read sites 24 -> 25,
unchanged by 54b412).

## 6. Model-family hooks

`Exl3FamilyHooks` is a small explicit table in `src/core/exl3_loader.cpp`:

| `arch` | Title | Implemented | Behaviour |
|---|---|---|---|
| `lfm3` | LFM3 (LFM3-Omni-2B bootstrap) | yes | config/tokenizer/name checks above; first bootstrap family |
| `qwen4exp` | Qwen3.8-Flash-Next (QFN) | yes | QFN config (flat or nested `text_config`) + BPE tokenizer + non-empty tensor names |
| anything else | — | — | refused with explicit "unsupported EXL3 model family (architecture '...')" naming known hooks |

Adding a family later means adding a hook (`implemented=true` + validator) and tests; no silent
fallback exists. Refusal order differs by schema: the legacy directory adapter refuses an unknown
family before container payload validation; a canonical single-file pack is structurally validated
first (header, manifest, descriptors, aux config/tokenizer JSON objects), then its derived/declared
family is refused before any family-specific config validation when the family is unknown, while a
declared/derived implemented family (`lfm3`/`qwen4exp`) runs its config/tokenizer hook. Note that
when no manifest `family` is declared, canonical family derivation takes `model_config.model_type`
(or aux `config.json` `model_type`), so an unknown `model_type` is refused as an unknown family; an
explicit manifest `family` is checked by that family's hook against the config's `model_type`.
Canonical packs that declare no family/model_type skip family-specific validation only after full
structural validation and still require valid JSON-object config/tokenizer sidecars.

## 7. Verification evidence (node2 CPU, host-only; 2026-12-30, card `5d640a` slice 2)

Executed in this worktree (no GPU, no downloads, no model weights; card `5d640a` slice 2):

- `g++ -std=c++20 -O2 -Wall -Wextra -Werror -Iinclude tests/core/exl3_loader_test.cpp src/core/exl3_loader.cpp -o /tmp/exl3_loader_test && /tmp/exl3_loader_test`
  -> `ALL PASSED` (142 checks).
- `/tmp/exl3_loader_test --check tests/data/exl3/synthetic.exl3pack`
  -> `EXL3 pack OK: ... schema=canonical family= exl3_tensors=4 dense_tensors=1 embeddings=2 expert_layouts=1 aux_files=3 exl3_bytes=49152 dense_bytes=512`.
- `python3 -m unittest tools.test_exl3_pack -v` -> `Ran 30 tests ... OK`, including the QFN-shaped
  synthetic config/tokenizer fixture -> converter -> canonical pack -> merged C++ loader `--check`
  (`family=qwen4exp`, flat and nested `text_config`) plus missing-`layer_types` and missing-tokenizer
  fail-closed negctls.
- Canonical fixture cross-check (`tests/data/exl3/synthetic.exl3pack`, packfmt @ `4469d7e75`):
  loads via direct single-file path, auto-detection and `--check`; asserts 4 matrices
  (including half-step k2=3 mul1, mcg K3, mul1 K4 with 512-byte bias), 1 dense F16, token embedding
  (K2, 8x256, signs 512), ngram table (K2, 16x160, 4 heads, mul1 hash codec), v8 expert layout
  (2 mixed-rate experts: gu K3/down K2 and gu K4/down K1.5), embedded config/tokenizer/raw manifest.
  Canonical negctls cover bad magic, truncation, version/header_bytes/flags/reserved/alignment/
  file_bytes/data_offset, manifest/tables 8-byte misalignment, manifest/tables overlap, manifest
  below header, malformed JSON, wrong format/version, invalid k2=9, half-step non-mul1 cb, type_id
  mismatch, ngram `dim=INT64_MAX, K=8` overflow (UBSan -O0 adversarial), bias_bytes mismatch,
  dense shape*dtype mismatch, ngram non-mul1 hash codebook, duplicate names, unknown kind, unsafe
  aux traversal, duplicate aux, expert table outside tables section, invalid expert type tag,
  non-zero expert flags/reserved, plus canonical LFM3 config/tokenizer positive, aux config
  fallback, QFN/qwen4exp family positives (flat and nested `text_config`) + fail-closed config/tokenizer
  negctls (missing required key, bad layer_type, bad architecture, mismatched model_type, non-BPE
  tokenizer), unknown declared family refusal, missing config/tokenizer aux,
  family-empty garbage config/tokenizer override refusal (resolve + selection), valid canonical
  override content propagation, and half-step type-helper tests.
- Legacy adapter tests from 16cab6 remain in full (valid pack, asset overrides, CLI/env precedence,
  auto-detection, family hooks + 40+ manifest/container/path/symlink/JSON-depth/64 MiB-cap negctls).
- `python3 tools/check_switches.py .` -> `PASS: 852 registered switches == 852 literal env reads, ceiling 852 ... 25 dynamic-name read sites not gated`.
- UBSan (`-fsanitize=undefined -fno-sanitize-recover=undefined`, `-O1`) passes (`ALL PASSED`);
  the adversarial `dim=INT64_MAX, K=8` manifest is refused fail-closed.
- `python3 tools/check_switches.py .` -> PASS (852 == 852, ceiling 852); `python3
  tools/check_doc_citations.py .` -> PASS (42 anchors / 90 citations).
- No `cmake` full build or GPU/device test was run (card policy: node2 CPU host-only while baseline
  sweep runs).

### 7.1 QFN (qwen4exp) canonical-pack structural validator (card `965fc1`, prep review-ready)

`tools/exl3_qfn_validate.py PACK.exl3pack [--json [FILE]]` validates a canonical `UHX3PACK` v1
pack structurally **without downloading anything, reading weight payload bytes, or claiming real
QFN weight validation** (no QFN EXL3 checkpoint exists on hand). It runs the canonical `PackFile`
reader first and then enforces QFN-specific rules grounded in the merged loader hook above and
llama.cpp's `conversion/qwen4exp.py` / `conversion/qwen.py` + `gguf-py/gguf/tensor_mapping.py`
QWEN4EXP entries (the `third_party/llama.cpp` submodule is unpopulated in this worktree; the
read-only reference copy in the local llama.cpp checkout was used):

- **Config**: `model_type == "qwen4exp"`, flat or nested `text_config`, required geometry keys,
  architecture allow-list, `rms_norm_eps`/`norm_eps`, `layer_types` exact length and values,
  `tie_word_embeddings` boolean — mirrors the C++ `validate_qwen4exp_config_json` hook. If both
  `model_config` and aux `config.json` are embedded, both are validated and must agree on geometry.
- **Tokenizer/aux**: embedded `tokenizer.json` aux is required and must be a JSON object with
  `model.type == "BPE"`; config must be present (manifest `model_config` or aux `config.json`).
  Multiple `*tokenizer.json` aux files are refused as ambiguous (Python/C++ selection could differ).
- **Required per-layer presence** (fail-closed): every layer `0..num_hidden_layers-1` must carry
  core QFN tensors — router `mlp.gate`, `mlp.shared_expert_gate`, shared-expert
  `gate_proj`/`up_proj`/`down_proj`, and the attention surface matching `layer_types[L]`:
  `full_attention` requires `self_attn.{q,k,v,o}_proj`, `self_attn.{q,k}_norm`, indexer
  `q_layernorm`/`k_layernorm` and either `indexer.index_qk_proj` or both `indexer.{q,k}_proj`;
  `linear_attention` requires `linear_attn.{in_proj_qkv|in_proj_qkvz}, in_proj_z,
  in_proj_{a|ba}, in_proj_{b|ba}, conv1d, out_proj, norm, A_log, dt_bias`. Global
  `model.embed_tokens` and `model.norm.weight` are required, and untied packs
  (`tie_word_embeddings=false`) also require `lm_head`.
- **MoE expert layouts**: every layer `0..num_hidden_layers-1` exactly once in increasing order,
  name `layers.L.experts`, `n_embd == hidden_size`, `n_ff == moe_intermediate_size`,
  `n_experts == num_experts`; every 32-byte v8 record has valid EXL3 type tags (half-step
  `k2=3/5/7` requires `cb=2` mul1) and exact `align64(gate)+align64(up)` / down byte geometry.
  Routed experts must live in these layouts, not as standalone EXL3 matrices.
- **Names/shapes**: QFN HF-style tensor-name allow-list (global `embed_tokens`/`lm_head`/
  `model.norm`/`hyper_connection_mixer`, PLE `ple_embedding`, and per-layer QFN
  `model.layers.N.*` patterns); out-of-range layer indices, unknown names, duplicates, and any
  `.trellis`/`.suh`/`.svh`/`.su`/`.sv`/`.signs`/`.mul1`/`.mcg` suffix leaked as `kind=dense`
  are refused. Every dense tensor must carry a shape; shape rules cover all allow-listed names,
  deriving dims from the config (optional HF QFN hparams `hc_count`, `hc_lowrank`,
  `indexer_n_heads`, `indexer_head_dim`, `linear_key_head_dim`, `linear_value_head_dim`,
  `linear_num_key_heads`, `linear_num_value_heads`, `linear_conv_kernel_dim`,
  `ple_conv_kernel_size`, `embedding_length_per_layer_input`, `ngram_size`, `heads_per_ngram`
  are type-checked when present and explicitly required only when a tensor needs them; missing
  required hparam fails closed with an explicit "cannot validate shape" error). Covered surfaces
  include embed_tokens/lm_head/norm, attention q/k/v/o and q/k norms, indexer projections/norms,
  all linear_attn projections/conv1d/dt_proj/A_log/dt_bias/norm/out_proj, PLE projections and
  merged/per-expert dense experts, router/shared-expert shapes, and hyper-connection mixers.
  Token embeddings must match `rows == vocab_size`, `dim == hidden_size`; PLE ngram tables must
  carry mul1 hash metadata and match configured `ngram_size`/`heads_per_ngram`/
  `embedding_length_per_layer_input` when present.
- **Fixture builder**: `python3 tools/exl3_qfn_validate.py --fixture-out FILE [--nested-text-config]`
  (no positional PACK required) writes a small deterministic synthetic QFN-shaped canonical pack
  (2 layers — one linear_attention + one full_attention with indexer — 2 experts/layer
  mixed-rate v8 records, token embedding, ngram table, dense QFN surface tensors, aux
  config/BPE tokenizer; no weights). `make_qfn_fixture()` is importable for tests.

Verification evidence (node3 CPU, host-only; card `965fc1`; no node2/GPU/weights):

- `python3 -m unittest tools.test_exl3_qfn_validate -v` -> `Ran 4 tests ... OK`: positive flat and
  nested `text_config` fixtures pass validator CLI (rc 0) and merged C++ loader
  `exl3_loader_test --check` (`schema=canonical family=qwen4exp`); documented fixture CLI works
  with no positional PACK; **24 planted negative controls** each fail closed validator rc=1
  (`bad_config_family`, `missing_tokenizer_aux`, `missing_all_config`, `bad_tokenizer_schema`,
  `leaked_trellis_dense`, `duplicate_tensor_name`, `unknown_tensor_name`, `wrong_dense_shape`,
  `malformed_expert_layout_layer`, `bad_half_step_record`, `bad_expert_record_geometry`,
  `config_geometry_mismatch`, `bad_embedding_dim`, `missing_all_layer_tensors`,
  `missing_router_all_layers`, `missing_linear_attention_surface`,
  `missing_full_attention_indexer`, `bad_dense_o_proj_shape`,
  `bad_linear_attn_out_proj_shape`, `bad_indexer_q_proj_shape`,
  `bad_linear_attn_in_proj_qkv_rank`, `bad_merged_experts_gate_up_shape`,
  `bad_matrix_o_proj_dims`, `ambiguous_tokenizer_aux`); merged C++ loader refuses the key
  config/tokenizer/half-step/record-geometry negative fixtures. **Loader asymmetry:** the merged
  C++ canonical loader validates container/records plus its config/tokenizer family hook and is
  intentionally less strict than this validator (it accepts skeleton packs, incomplete/reordered
  expert-layout layer coverage, leaked sidecar dense names, wrong dense/matrix dims, aux-vs-
  manifest geometry disagreement and missing untied `lm_head`); the Python validator is the
  stricter structural gate, not a parity claim.
- `python3 -m unittest tools.test_exl3_pack` -> `Ran 30 tests ... OK` (existing suite unchanged).
- `python3 tools/exl3_pack.py selftest` -> `EXL3 PACK PY SELFTEST OK`;
  `python3 tools/check_switches.py .` -> PASS (852 == 852, ceiling 852);
  `python3 tools/check_doc_citations.py .` -> PASS (42 anchors / 90 citations).

Limits: structural validation only; it does not decode or verify weight payload values, does not
replace a real QFN EXL3 checkpoint acceptance gate, and the name allow-list/shape rules are
QFN-surface-focused (an unforeseen legitimate QFN tensor name or shape convention would be refused
fail-closed until extended). `tools/test_exl3_pack.py` remains the low-level codec/container suite.

## 8. Explicitly not done / blockers

- No engine main/CLI wiring (`src/poly/main.cpp`, `src/program/generate.cpp`, `src/dsv41/*`) — this
  card delivers the owned boundary and contract; orchestrator coordinates integration.
- No GPU/device validation, no pack writer, no weight decode in the loader, no actual LFM3 quantizer
  run, no large model downloads. The loader validates descriptors/ranges only and never reads weight
  payload bytes.
- No real QFN EXL3 checkpoint validation (hook validates config/tokenizer/tensor-name surface only;
  no QFN EXL3 weights on hand). Card `965fc1` adds structural-only QFN pack validation (§7.1), but
  real QFN weight/quantization validation remains gated on obtaining a QFN EXL3 checkpoint.
- Dense non-expert `kind="exl3_matrix"` dispatch seam (name resolution + fail-closed validation + dequant-once
  into the engine FP16 row layout + FP16 GEMM hook adapter + CPU reference) is documented separately in
  `docs/EXL3_DENSE_DISPATCH.md` (card `d5f825`); it is additive and does not change the loader/expert paths.
- The legacy `exl3-pack` directory/`EXL3PK01` adapter remains supported explicitly for already
  exported dirs, but canonical `uh-exl3-pack` single-file packs are the preferred/native path.
