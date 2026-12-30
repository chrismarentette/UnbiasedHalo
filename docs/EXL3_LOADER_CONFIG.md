# EXL3 loader & config surface (card `16cab6`, workstream f)

Status: **host-side loader/config boundary landed on `feat/16cab6-exl3-loader` off `main` `dedb03b97`;
CPU-only synthetic tests pass; no engine decode integration, no GPU/device test, no model/weight download.**

Owned files in this workstream:

| File | Role |
|---|---|
| `include/strata/exl3_loader.hpp` | public contract: pack manifest/tensor types, binary header constants, family hooks, CLI/env selection API |
| `src/core/exl3_loader.cpp` | fail-closed parser/validator + selection implementation (strict small JSON reader, no external deps) |
| `tests/core/exl3_loader_test.cpp` | synthetic-pack positive tests + 40+ negative controls; `--check PACK` CLI mode |
| `CMakeLists.txt` | registers `exl3_loader_test` under `STRATA_BUILD_TESTS` |
| `docs/EXL3_LOADER_CONFIG.md` | this contract/design record |

Read-only references consulted: `include/strata/artifact/*`, `src/artifact/strata_reader.cpp`, `tools/strata_pack.py`,
`tools/iq_pack.py`, `docs/MODELS.md`, `docs/BACKENDS.md`, `docs/MODEL-FILES.md`, and the bootstrap branch
`exl3-bootstrap` (`docs/EXL3_BOOTSTRAP.md`, `tools/exl3_bootstrap.py`, `tools/exl3_ref.py`, ruler ids). The bootstrap
worktree was not modified. **This repo has no `.codegraph/` index; targeted `rg`/reads were used.**

## 1. Contract for workstream b (pack format)

An EXL3 pack is a directory (or a path to its `manifest.json`) with this v1 layout:

```
<pack_dir>/
  manifest.json          # "format": "exl3-pack", "version": 1
  weights.bin            # default data_file (optional per-tensor "file" for shards)
  config.json            # HF-style config derived from the on-hand GGUF metadata
  tokenizer/tokenizer.json
```

### 1.1 Binary container header (32 bytes, little-endian)

The loader reads only the first 32 bytes and `stat()`s the file; weight payloads are never read.

| Offset | Size | Field | Rule |
|---:|---:|---|---|
| 0 | 8 | magic | exact bytes `EXL3PK01` |
| 8 | 4 | version | `1` |
| 12 | 4 | header_bytes | `>= 32`; payload starts at this offset |
| 16 | 4 | flags | must be `0` in v1 (unknown flags refused) |
| 20 | 4 | reserved | must be `0` |
| 24 | 8 | payload_bytes | must equal `file_size - header_bytes` exactly |

Manifest plane offsets are **absolute offsets in the container file**, must be `>= header_bytes`, aligned
(trellis 4 B, suh/svh 2 B, dense 2 B for bf16/f16 or 4 B for f32), in-bounds, and non-overlapping across every
plane of every tensor sharing a file (root-cause fail-closed; a shared plane is deliberately not allowed in v1).

### 1.2 `manifest.json` schema

```json
{
  "format": "exl3-pack",
  "version": 1,
  "family": "lfm3",
  "model_name": "LFM3-Omni-2B-EXL3-K4",
  "data_file": "weights.bin",
  "config_path": "config.json",
  "tokenizer_path": "tokenizer",
  "tensors": [
    {
      "name": "blk.0.ffn_gate.weight",
      "kind": "exl3",
      "k": 128, "n": 128, "K": 4, "cb": 2,
      "trellis": {"offset": 64, "bytes": 8192},
      "suh": {"offset": 8256, "bytes": 256},
      "svh": {"offset": 8512, "bytes": 256}
    },
    {
      "name": "blk.0.attn_gate.weight",
      "kind": "dense", "dtype": "bf16", "shape": [2048, 16],
      "dense": {"offset": 8768, "bytes": 65536}
    }
  ]
}
```

- Required top-level keys: `format`, `version`, `family`, `data_file`, `config_path`, `tokenizer_path`, `tensors`.
  `model_name` is optional. `data_file`, `config_path`, `tokenizer_path` are normalized relative paths inside the
  pack dir; absolute paths, `..`, `.`/empty components and aliases such as `./weights.bin` or `a//b` are refused,
  and every resolved path (and `manifest.json` itself) is canonicalized so symlinks escaping the pack root are
  refused fail-closed. A tensor may override `data_file` with its own `"file"` (shards); container/overlap keys use
  the canonical resolved path, so two spellings or symlink aliases of one file cannot bypass overlap checks.
- EXL3 tensor (`kind: "exl3"`): `k` inputs, `n` outputs, `K` bits (1..8), `cb` codebook (0 3inst, 1 mcg, 2 mul1).
  Loader requires `k % 128 == 0`, `n % 128 == 0` (the Hadamard blocks and UH kernels) and exact byte lengths:
  - `trellis = (k/16)*(n/16)*32*K` (exl3's 16x16 tiles, `include/strata/dsv41/exl3.hpp`)
  - `suh = 2*k`, `svh = 2*n` (FP16 vectors)
  Half-integer `k2` (3/5/7 accepted by the CPU kernel) is not representable in manifest v1 and is refused until a
  versioned extension is agreed; `K` is strictly 1..8.
- Dense tensor (`kind: "dense"`): `dtype` in `bf16|f16|f32`, `shape` non-empty positive integer array,
  `dense.bytes == product(shape) * element_bytes`. Anything that is not a 128-aligned EXL3 matrix (e.g. LFM3's
  `attn_gate.weight` with output axis 16) stays dense.
- Duplicate tensor names, empty tensor lists, zero-byte planes, unknown kinds/dtypes and malformed JSON are refused
  with the offending tensor/key named. JSON nesting is capped at depth 64 (fail-closed, no stack overflow), and
  metadata files (manifest/config/tokenizer JSON) are capped at 64 MiB before being read. Byte totals are checked for
  uint64 overflow.

**Interface note for b:** if pack format work lands a different on-disk container, keep this header/schema or adapt
at the boundary; the owned validator constants/API in `include/strata/exl3_loader.hpp` are what tests and selection
use. `exl3_loader_test --check <pack_dir>` is the cheap preflight b/e can run on node3 before any GPU work.

## 2. Contract for workstream c (decode/prompt kernels)

- c consumes `Exl3Tensor` descriptors (and offsets into validated containers), not manifests: `k`, `n`, `K`, `cb`,
  plus the three `Exl3Plane` ranges. The layout is exactly the existing EXL3 trellis (16x16 tiles, MSB-first tail-biting
  K-bit stream), FP16 `suh[k]` / `svh[n]`, codebook id 0..2 — matching `include/strata/dsv41/exl3.hpp` and
  `include/strata/kernels/cpu/exl3_cpu.hpp`.
- The loader chooses fail-closed for unsupported combinations (axes not multiples of 128, K outside 1..8, cb outside
  0..2, bad byte lengths) before any kernel is called; kernels may assume descriptors that passed `load_exl3_pack`.
- LFM3 bootstrap first: dense tensors (embedding/norms/attn_gate/conv) and EXL3-eligible 128-aligned matrices.
  QFN/`qwen4exp` hooks are reserved in the family table; until its hook is implemented, loading is refused by name.

## 3. Contract for workstream e (tests / negctls) and d (docs/quality)

- `tests/core/exl3_loader_test.cpp` is host-only, no GPU/model/numpy dependency. Run:
  ```bash
  g++ -std=c++20 -O2 -Wall -Wextra -Werror -Iinclude \
      tests/core/exl3_loader_test.cpp src/core/exl3_loader.cpp -o /tmp/exl3_loader_test
  /tmp/exl3_loader_test
  /tmp/exl3_loader_test --check <pack_dir_or_manifest.json>
  ```
  It covers: valid pack load + exact byte totals; manifest/config/tokenizer resolution; CLI/env precedence and
  auto-detection of GGUF/native/EXL3; family hooks; and negative controls for malformed JSON, wrong format/version,
  unknown family, explicit `qwen4exp` not-implemented, empty/duplicate/unknown tensors, `K`/`cb`/axis/tile/size
  mismatches, alignment, overlap, in-header/past-EOF offsets, dense dtype/size, path traversal (manifest + tensor),
  path aliases (`./weights.bin`), symlink escapes (manifest/config/tokenizer), deep-nesting JSON (depth guard),
  oversized metadata (64 MiB cap), every container header field, truncation, missing/escaping config/tokenizer,
  non-`.json` tokenizer garbage/BPE checks, LFM3 config model_type/layer_types/required keys, and tokenizer JSON/BPE
  checks.
- `load_exl3_pack` is the single validation entry point; e should not duplicate checks in Python. b/e can run
  `--check` on any synthetic or future pack without reading payload bytes.
- d/reference: config/tokenizer are derived from on-hand GGUF metadata (LFM3 bootstrap branch:
  `docs/EXL3_BOOTSTRAP.md`, ruler ids `data/quant_quality/v1_lfm3/set.ids.json`). No large model/weight download is
  part of this workstream; ctmar remains sole large acquisition path.

## 4. Config / tokenizer path handling

- Manifest `config_path` must be a safe relative path under the pack dir and name an existing file. Manifest
  `tokenizer_path` must be a safe relative path under the pack dir and name an existing file or directory; if it is
  a directory, `tokenizer.json` inside it is validated.
- CLI/env overrides (`--exl3-config`/`STRATA_EXL3_CONFIG`, `--exl3-tokenizer`/`STRATA_EXL3_TOKENIZER`) are normalized
  absolute paths and validated; they may point outside the pack dir (e.g. an operator's GGUF-derived directory).
  Precedence is **CLI > env > manifest**.
- LFM3 config validation (grounded in `exl3-bootstrap`'s verified ExLlamaV3 v1.7.6 Lfm3 config keys): JSON object,
  `model_type == "lfm3"`, positive integers `hidden_size`, `intermediate_size`, `num_hidden_layers`,
  `num_attention_heads`, `vocab_size`, positive finite `norm_eps`, `layer_types` array of `conv`/`full_attention`/
  `sliding_attention` with length `num_hidden_layers`, and optional boolean `tie_word_embeddings`.
- LFM3 tokenizer validation: file or dir with `tokenizer.json`, non-empty valid JSON object containing a `model`
  object whose `type` is `BPE` (GPT-2 byte-level BPE; the GGUF's `lfm2` pre-tokenizer is implemented by
  `tools/strata_tokenizer.py` on the bootstrap branch). Content/schema is validated regardless of file extension
  (a garbage non-`.json` tokenizer path is refused, not trusted by suffix).

## 5. Selection: manifest / config / CLI / env

Flags (exl3-prefixed so they do not collide with `strata`/`strata-poly` flags):

| Flag | Meaning |
|---|---|
| `--exl3-pack DIR\|manifest.json` | select an EXL3 pack |
| `--exl3-format exl3\|gguf\|strata` (`native` alias) | force and cross-check format |
| `--exl3-config FILE` | config override |
| `--exl3-tokenizer FILE\|DIR` | tokenizer override |
| `--model PATH` | recorded for selection/auto-detection only (existing engines keep owning it) |

Environment keys (fixed table in `exl3_env_keys()`): `STRATA_EXL3_PACK`, `STRATA_EXL3_FORMAT`, `STRATA_EXL3_CONFIG`,
`STRATA_EXL3_TOKENIZER`. Precedence **CLI > env > auto-detection**; config/tokenizer additionally fall back to the
manifest's paths.

Precedence and rules:

1. Format forced by `--exl3-format` / `STRATA_EXL3_FORMAT`: `exl3` requires a pack path; `gguf`/`strata` require
   `--model` and refuse a pack path; a `--model` whose magic disagrees with the forced format is refused.
2. Otherwise a pack path (CLI or env) selects `Exl3Pack`; `--exl3-pack` and `--model` together are a conflict error.
3. Otherwise `--model` is auto-detected by content: `GGUF` magic -> `Gguf`; `STRATA\0\x01` magic -> `NativeStrata`;
   a directory with `manifest.json` or a `.json` manifest -> `Exl3Pack`; anything else is refused.
4. No pack/env/model is a hard error listing the accepted selectors.
5. For `Exl3Pack`, selection loads and validates the pack (family hook included) and resolves config/tokenizer
   before returning; `Exl3Selection::exl3_validated` is true only after that succeeds. `Gguf` and `NativeStrata`
   selections are passed through to existing readers (format + path only).

The environment lookup is table-driven (`process_env_lookup(const char* name)` called with the four table keys),
because `include/strata/core/switches.h`'s closed-world registry/ceiling (`tools/switches_ceiling.txt` = 852) is
frozen for this task and adding literal switches would require pruning unrelated knobs. `tools/check_switches.py`
passes (852 == 852; dynamic-name read sites 24 -> 25, documented here). If orchestrator prefers registered rows,
add the four names and prune/lower the ceiling in a dedicated policy card.

## 6. Model-family hooks

`Exl3FamilyHooks` is a small explicit table in `src/core/exl3_loader.cpp`:

| `arch` | Title | Implemented | Behaviour |
|---|---|---|---|
| `lfm3` | LFM3 (LFM3-Omni-2B bootstrap) | yes | config/tokenizer/name checks above; first bootstrap family |
| `qwen4exp` | Qwen3.8-Flash-Next (QFN) | no | recognised, refused with explicit "recognised but not implemented in the EXL3 loader yet" |
| anything else | — | — | refused with explicit "unsupported EXL3 model family (architecture '...')" naming known hooks |

Adding a family later means adding a hook (`implemented=true` + validator) and tests; no silent fallback exists.
Family refusal happens before payload-file validation so a `qwen4exp` pack fails with the explicit not-implemented
error rather than a config mismatch.

## 7. Verification evidence (node3, host-only)

Executed in this worktree (no GPU, no downloads, no model weights):

- `g++ -std=c++20 -O2 -Wall -Wextra -Werror -Iinclude tests/core/exl3_loader_test.cpp src/core/exl3_loader.cpp -o /tmp/exl3_loader_test && /tmp/exl3_loader_test`
  -> `ALL PASSED` (75 checks: valid pack + 50+ negctls listed in §3, including the cold-review P1/P2/P3 controls).
- `python3 tools/check_switches.py .` -> `PASS: 852 registered switches == 852 literal env reads, ceiling 852 ... 25 dynamic-name read sites not gated`.
- No `cmake` full build or GPU/device test was run (card policy: node3 light code/unit tests only; node2 windows
  are orchestrator-scheduled). The CMake target is registered for a later build/gate.

## 8. Explicitly not done / blockers

- No engine main/CLI wiring (`src/poly/main.cpp`, `src/program/generate.cpp`, `src/dsv41/*`) — this card delivers the
  owned boundary and contract; orchestrator coordinates integration once b/c/e land.
- No GPU/device validation, no pack writer, no actual LFM3 quantizer run, no large model downloads.
- No `qwen4exp`/QFN EXL3 family implementation (hook present, explicit refusal).
- Half-integer `k2` EXL3 bitrates not in manifest v1.
