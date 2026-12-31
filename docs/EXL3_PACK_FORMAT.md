# UH EXL3 pack format (v1) — specification, converter bridge and interface contract

Status: implemented and host-tested on node3 (card `dd955f`, parallel EXL3 push workstream b).
Owner files (all new/isolated; existing `src/dsv41/vendor/exl3*` reference files untouched):

| File | Role |
|---|---|
| `include/strata/exl3_pack.hpp` | C++20 public API: geometry/type ids, tile/ring codecs, EXL3 matrix codec, `PackReader`, `PackWriter` |
| `src/core/exl3_pack.cpp` | C++20 implementation (host only; no CUDA/HIP/Python dependency) |
| `tests/core/exl3_pack_test.cpp` | C++ host self-tests, negctls, and CLI (`--write-pack`, `--verify-pack`, `--dump-matrix`, `--dump-weight`, `--dump-expert`) |
| `tools/exl3_pack.py` | Pure-Python/numpy reference codec, pack reader/writer, ExLlamaV3 checkpoint converter, synthetic fixture generator, CLI |
| `tools/test_exl3_pack.py` | Python unittest + cross-language parity/negctls (compiles and runs the C++ test harness) |
| `tools/exl3_qfn_validate.py` | QFN (`qwen4exp`) structural-only canonical-pack validator + synthetic QFN fixture builder (card `965fc1`) |
| `tools/test_exl3_qfn_validate.py` | QFN validator positive/negative-control tests + merged C++ loader `--check` cross-check (card `965fc1`) |
| `tests/data/exl3/synthetic.exl3pack` | Deterministic committed synthetic fixture pack (`tools/exl3_pack.py fixture` + `convert`, seed 1234) |
| `docs/EXL3_PACK_FORMAT.md` | This spec |

## 1. Upstream attribution (MIT notice)

The EXL3 weight format implemented here is ExLlamaV3's format:

- Project: **ExLlamaV3** — <https://github.com/turboderp-org/exllamav3> (author: turboderp and contributors)
- License: **MIT** (upstream `LICENSE`; see the pin below for the exact tree)
- Pin: **v1.7.6**, commit **`ae654789ee8e6d836c6f9ff9f9fec0200454c850`**
- Referenced format material (read-only reference on node3; no code vendored or imported):
  `exllamav3/modules/quant/exl3.py`, `.../exl3_lib/quantize.py`,
  `.../exl3_lib/ngram_codec.py`, `.../modules/embedding.py`, `.../modules/ngram_embedding.py`,
  `.../conversion/ngram.py`, `.../conversion/quant_config.py`,
  `.../exllamav3_ext/quant/pack.cu`, `.../quant/frac.cu`, `.../quant/codebook.cuh`,
  `.../exllamav3_ext/ngram.cu`.

The existing UH vendored decode reference (`src/dsv41/vendor/exl3_cpu.cpp`,
`include/strata/dsv41/exl3.hpp`, project-maya MIT provenance) was read for the UH CPU
parity conventions and is **not** modified by this card.

## 2. Container layout

All integers are **little-endian**. A pack is one file:

```
offset 0        header (80 bytes, below)
offset 80..     padding to data_offset
data_offset     data blobs (each blob/table payload 64-byte aligned)
tables_offset   binary per-expert layout tables (8-byte aligned start)
manifest_offset JSON manifest (UTF-8, 8-byte aligned start)
file_bytes      EOF
```

The writer places sections in the order header → data → tables → manifest; `data_offset` is
always `align_up(80, alignment) = 128` for alignment 64. Readers validate ranges rather than
requiring one order. There are no dependencies on endianness in the reader/writer (explicit
LE loads/stores; tile words are interpreted as LE `uint32`).

### 2.1 Header (`<8sIIIIQQQQQQII`, 80 bytes)

| offset | size | field | meaning |
|---:|---:|---|---|
| 0 | 8 | `magic` | `"UHX3PACK"` (ASCII bytes `55 48 58 33 50 41 43 4b`) |
| 8 | 4 | `version` | `1` |
| 12 | 4 | `header_bytes` | `80` |
| 16 | 4 | `flags` | `0` (unknown bits rejected) |
| 20 | 4 | reserved | must be `0` (reader rejects non-zero) |
| 24 | 8 | `manifest_offset` | absolute byte offset of manifest JSON |
| 32 | 8 | `manifest_bytes` | manifest UTF-8 byte length |
| 40 | 8 | `tables_offset` | absolute byte offset of layout tables (may be 0-length) |
| 48 | 8 | `tables_bytes` | layout-table region length |
| 56 | 8 | `data_offset` | absolute byte offset of data blobs; multiple of `alignment` |
| 64 | 8 | `file_bytes` | must equal the file size |
| 72 | 4 | `alignment` | power of two, 16..1 MiB; writer uses `64` |
| 76 | 4 | reserved | must be `0` (reader rejects non-zero) |

Validation (both implementations, fail-closed): magic, version, header size, flags,
alignment power-of-two, exact `file_bytes`, ranges inside file, manifest/tables must not
overlap, every tensor/table/blob range must lie at or after `data_offset` (except the layout
tables/manifest sections themselves, which are checked against header end), duplicate tensor
names rejected, expert table record validation (below), and type-id/geometry consistency.

## 3. EXL3 matrix format

An EXL3 matrix has `k` inputs and `n` outputs (the weight is `W[k][n]`, matching
`include/strata/dsv41/exl3.hpp`'s `Mat{k,n}` and ExLlamaV3's `LinearEXL3(in_features,
out_features)` orientation). `k` and `n` must be positive multiples of **128** (both the
16×16 tile grid and the 128-point Hadamard transform). Let `K` be bits/weight, and
`k2 = 2*K` an integer.

Valid bitrates: **K = 1, 2, 3, 4, 5, 6, 7, 8** (`k2 = 2,4,6,8,10,12,14,16`) and the half-steps
**K = 1.5, 2.5, 3.5** (`k2 = 3,5,7`). Odd `k2 >= 9` (K=4.5+) and k2 < 2 are invalid. Half
steps require the mul1 codebook (cb=2), as in ExLlamaV3.

### 3.1 Codebook tags and matrix type ids

ExLlamaV3 stores the codebook as the **presence** of a marker tensor
(`<base>.mul1` = `0x83DCD12D`, `<base>.mcg` = `0xCBAC1FED`; neither = 3inst). This pack folds
codebook + bitrate into one `uint16` type tag:

```
type_id = 0xE300 | (cb << 5) | k2          cb = 0 (3inst), 1 (mcg), 2 (mul1)
```

Dense non-EXL3 type tags are reserved: `0x0001` BF16, `0x0002` F16, `0x0003` F32. Type ids
used in the pack also appear in the manifest `"types"` array for self-description.
`parse_exl3_type_id` rejects any other value, invalid cb/k2, or stray high bits.
Pack v1 additionally rejects odd half-step k2 (`3,5,7`) with `cb != 2` in the type-id
helpers, matrix codecs, reader/writer manifest validation, expert records and converter.

### 3.2 Matrix blob byte layout

```
offset 0            suh   fp16[k]                 2*k bytes   input sign-and-scale vector
offset 2*k          svh   fp16[n]                 2*n bytes   output sign-and-scale vector
offset 2*(k+n)      trellis uint16[k/16][n/16][8*k2]        16*k2 bytes per tile
total bytes = 2*k + 2*n + (k/16)*(n/16)*16*k2
```

Trellis memory is tile-major: `tile_index = kt * (n/16) + nt` for `kt in [0,k/16)`,
`nt in [0,n/16)`. Each 16×16 tile stores its 256-step tail-biting ring of `256*K` bits as
`8*k2` little-endian `uint16` words = `4*k2` little-endian `uint32` words (`16*k2` bytes).
The trellis offset `2*(k+n)` is automatically a multiple of 512 for aligned dims.

### 3.3 Tile bitstream and state extraction

Bitstream convention (ExLlamaV3 `pack.cu` / `frac.cu`): ring bit position `p` (0 = oldest)
is stored **MSB-first** in `uint32` word `p >> 5`, bit `31 - (p & 31)`, with `uint32` words
read little-endian from the `uint16` words (`w32[i] = u16[2i] | u16[2i+1] << 16`).
Total ring bits `R = 4*k2 * 32 = 128*k2 = 256*K`.

Steps `p = 0..255` add `D(p)` bits each:

- integer `K` (`k2` even): `D(p) = K = k2/2` for all p.
- half step `K = KA + 0.5` (`k2 = 2*KA + 1`, `KA = k2/2`): `D(p) = KA + ((0xAAAA >> (p & 15)) & 1)`,
  i.e. even steps get `KA`, odd steps get `KA + 1` (alternating period 16; the mask is ExLlamaV3's
  `frac_k` mask `0xAAAA`). `sum_p D(p) = 128*k2 = R` exactly.

Step `p`'s state is the 16-bit ring window ending at `S(p) = sum_{i<=p} D(i)`:

```
state[p] bit m (m=0..15) = ring_bit((S(p) - 1 - m) mod R)
```

so bit 0 is the newest ring bit. The new symbol bits of step p are the low `D(p)` bits of
`state[p]`, written to the ring **MSB-first** (`v = state & ((1<<D)-1)`, bits `D-1..0` in order).

**Tile placement (fragment permutation):** step `p` sits at row-major tile element
`tile_index = r*16 + c` with:

```
t = p >> 3, j = p & 7
r = (t & 3)*2 + (j & 1) + ((j >> 1) & 1)*8
c = (t >> 2) + ((j >> 2) & 1)*8
```

`PERM[p] = r*16+c` is a bijection over 0..255 (same as `tensor_core_perm` in ExLlamaV3/
UH `exl3_ref.py`). Decoding tile element `[r][c]` -> codebook value of state `p`.

### 3.4 Codebooks (exact fp16 results)

`state` is the 16-bit state; all results are fp16 values (pack stores decoded fp16 bits; the
CPU kernel may use the affine mul1 shortcut documented in `exl3_cpu.hpp`):

- **cb=2 (mul1):** `prod = (state * 0x83DCD12D) mod 2^32`;
  `bsum = sum of prod's four LE bytes`; `h_bits = 0x6400 + bsum` (fp16 value `1024 + bsum`);
  `value = fma_fp16(fp16(h_bits), fp16(0x1eee), fp16(0xc931))` — one IEEE fp16 FMA
  (`h_bits * k_inv + k_bias`, rounded once to fp16). In `exl3.hpp`/`exl3_legacy.cu` this is
  `__hfma2(h, 0x1eee, 0xc931)`.
- **cb=1 (mcg):** `x = (state * 0xCBAC1FED) mod 2^32`;
  `x = (x & 0x8fff8fff) ^ 0x3b603b60`; `value = fp16_add(fp16_bits(x & 0xffff), fp16_bits(x >> 16))`.
- **cb=0 (3inst):** `x = (state * 89226354 + 64248484) mod 2^32`; then the same
  mask/xor and fp16 sum of the two halves.

C++ `codebook_value_f16_bits`/`codebook_value_f32` and Python
`codebook_f16_bits`/`codebook_f32` are cross-checked bit-for-bit in
`tools/test_exl3_pack.py` (all three codebooks, integer and half steps).

### 3.5 Reconstruction (rotated inner basis vs full weight)

The decoded 16×16 tiles give the rotated-basis inner matrix `W'[k][n]` (fp16 values). The
128-point orthonormal Sylvester Hadamard transform `H` is applied per 128-value block with
scale `1/sqrt(128) ≈ 0.088388347648`. The original-basis weight is:

```
W = diag(suh) · Hk · W' · Hn · diag(svh)
```

i.e. for `y = x W`: `y = H( (H(x * suh) W') * svh )` as in UH's `exl3.hpp`.
`decode_matrix_inner_*` returns `W'`; `decode_matrix_weight_f32` returns `W` (fp32/fp64).
Order of operations in the reference (and UH CPU): left-H per 128-row block → multiply `suh`
→ right-H per 128-col block → multiply `svh`.

## 4. Embeddings and the swap policy

### 4.1 Token embedding (`kind = "exl3_token_embedding"`, mul1, swappable)

ExLlamaV3's quantized token embedding (`embedding.py` + `ngram_codec.py` `quantize_embedding`):
rows = vocabulary, dim = hidden size, padded to `groups = ceil(dim/256)` groups of 256.
`K` integer 1..8 (k2=2K). Each group of a row is a **ring** stored as `1 + 16*K` uint16 words
(`row_words = groups * (1 + 16*K)` per row):

```
word 0       fp16 scale bits
words 1..    dim*K/16 little-endian uint16 stream words, stream bit b at word 1+(b>>4), bit b&15
```

Reconstruction per group `g` (256 values, ring dimension 256):

```
state_i = OR over m=0..15 of (stream_bit( ((i - m/K) mod dim)*K + (m mod K) ) << m)
value_i = fp16_codebook_mul1(state_i) * scale
group   = signs[g] * H256(value)     (H256 orthonormal Sylvester)
row     = concat(groups)[:dim]
```

`signs` are fp16 ±1 values `[groups][256]` (ExLlamaV3 stores them normalized to ±1). The
pack stores the trellis rows and signs as two data blobs; manifest has `row_offset`,
`row_bytes` (per row = `row_words*2`), `signs_offset`, `signs_bytes`, `swappable`.

**Swappable / streaming:** `swappable = true` declares the table is row-addressable at
`row_offset + row * row_bytes` (fixed stride, no cross-row compression) so loader/f can hold
it in RAM or pread rows from disk (`ROW` commands above), matching ExLlamaV3's
`EXL3_EMBED_DISK`/`--embed_disk` mode. The pack writer keeps rows contiguous in one file;
a loader may mmap or pread rows directly. Swappable does not change the decode math.

### 4.2 Hashed n-gram table (`kind = "exl3_ngram_table"`, mul1, swappable)

ExLlamaV3 `exl3_ngram_trellis` (Qwen3.8-Flash-Next PLE / Hy4 / DeepSeek-V4.1 Engram-style
hashed tables, `conversion/ngram.py` + `ngram_codec.py`). Each table:

```
tensor  trellis        int16 [rows][row_words]   row_words = 1 + dim*K/16
aux     head_bias      fp16  [num_heads][dim]
aux     head_offsets   int64 [num_heads]         global row offset of each head
aux     head_vocab_sizes int64 [num_heads]
aux     layer_multipliers int64 [n_layers]       (present in manifest; preserved raw)
```

Row reconstruction (head = `clamp(searchsorted(head_offsets, row, right=True) - 1, 0, num_heads-1)`):

```
scale = fp16(row_words[0])
state_i (dim positions) from the same ring formula as §4.1 (ring dim = dim, K integer)
row[i] = fp16_codebook_mul1(state_i) * scale + head_bias[head][i]
```

No Hadamard is undone for n-gram rows (the quantizer encodes source rows directly; ExLlamaV3
`ngram_codec.dequant_rows` adds the head bias). `dim * K` must be a multiple of 16.

Pack v1 n-gram tables are **mul1-only**: the converter rejects `exl3_ngram_trellis` files whose
metadata `codebook` is not `"mul1"`, and readers/writers reject a manifest `hash.codebook` that
is present and not `"mul1"` (no silent mcg-as-mul1 decode). Manifest additionally carries
optional `"hash"` metadata copied from the exl3 file metadata
(`format`, `version`, `codebook`, `codebook_scale`, `rows`, `shard_rows`) plus config hints
(`ngram_size`, `heads_per_ngram`, `eos_token_id`) when present in `config.json`. Sharded
source files (`<prefix>.shard_N.trellis`) are concatenated in shard order into one
row-addressable blob (loader may still stream rows; `swappable=true`).

ExLlamaV3's fixed-width FP8 n-gram tables (DeepSeek-V4.1 Engram `F8_E4M3` + E8M0 scale, copied
unquantized by ExLlamaV3) have no trellis codec in v1.7.6 upstream either; the converter keeps
those source tensors as `kind="dense"` raw passthrough (`<prefix>.weight`, optional
`<prefix>.scale`) rather than inventing a codec. This is explicitly documented as a non-trellis
fallback, not a trellis table.

### 4.3 Dense embedding / lm_head / dense tensors

Any source tensor not part of an EXL3 group, token-embedding ring pair, ngram table or expert
group is stored verbatim as `kind="dense"` with its safetensors `dtype` string, optional
`rows`/`cols` (rank 1..2), data offset and byte count. This covers dense embeddings, lm_head,
norms, routers, shared experts, legacy non-EXL3 tensors, etc. The converter never interprets
or converts their bytes.

## 5. Per-expert v8-style layout tables

Routed experts are not listed one manifest entry each. Each MoE layer has one layout table of
fixed 32-byte records (binary, little-endian), referenced from the manifest
`"expert_layouts"` array (same record layout as `ExpertRecord` in the C++ header):

| offset | size | field | meaning |
|---:|---:|---|---|
| 0 | 8 | `offset` | absolute pack file offset of the expert blob (64-byte aligned) |
| 8 | 4 | `blob_bytes` | total expert blob bytes |
| 12 | 4 | `gate_up_bytes` | offset of the `down` matrix inside the expert blob |
| 16 | 2 | `gu_type` | EXL3 type id (§3.1) of `gate` and `up` |
| 18 | 2 | `d_type` | EXL3 type id of `down` |
| 20 | 2 | `placement` | int16 placement enum (below) |
| 22 | 2 | `flags` | must be 0 |
| 24 | 8 | `reserved` | must be 0 |

Each layer's manifest entry fixes the shared geometry:

```
{"layer": L, "name": "layers.L.experts", "n_experts": E,
 "n_embd": H, "n_ff": F,
 "roles": [
   {"role":"gate","k":H,"n":F,"type_source":"gu_type"},
   {"role":"up",  "k":H,"n":F,"type_source":"gu_type"},
   {"role":"down","k":F,"n":H,"type_source":"d_type"}],
 "record_bytes": 32, "table_offset": ..., "table_bytes": E*32,
 "placement_default": 0}
```

Expert blob layout (relative to `record.offset`):

```
0                                  gate matrix blob (§3.2)          size = matrix_blob_bytes(H,F,gk2)
align64(gate_bytes)                up   matrix blob                  size = matrix_blob_bytes(H,F,gk2)
gate_up_bytes = align64(gate)+align64(up)   down matrix blob        size = matrix_blob_bytes(F,H,dk2)
blob_bytes = gate_up_bytes + down_bytes
```

Padding between parts is zero bytes. `gate` and `up` share `gu_type` (same cb/k2) and dims;
`down` has `d_type` (independent K and cb: **v8 mixed-rate per-expert shaping** is expressed
by giving different experts different `gu_type`/`d_type` records, each with its own tightly
sized `blob_bytes` and offset, no padding to the widest expert).

Each layout table must lie wholly inside the header's `[tables_offset, tables_offset+tables_bytes)`
region (both readers enforce containment), and no two layouts may claim the same layer.
Placement enum (`int16`): `0=unplaced`, `1=vram`, `2=ram`, `3=nvme`, `4=cpu_lane`. Placement
is a loader hint and never changes blob parsing; loader/e may rewrite placement metadata in a
side table or rebuild the manifest without touching blob bytes. The converter defaults every
expert to `0=unplaced`; placement integration (workstream e/f) owns assignment.

**Routed-expert bias:** the v8 expert blob record has no bias slot. A source checkpoint that
carries `<expert matrix>.bias` on a routed expert is **rejected fail-closed** by the converter
with an explicit error naming the layer/expert/role (never silently dropped). Non-expert
matrix biases are preserved in the canonical pack as `bias_offset`/`bias_bytes` fp16 `[n]`
blobs; the loader-v1 adapter also refuses them because loader v1 has no bias plane.

Converter expert discovery: EXL3 matrices whose base name matches

```
<layer_prefix>.experts[.]<e>.(w1|w2|w3|gate_proj|up_proj|down_proj|gate|up|down)
<layer_prefix>.expert[.]<e>....
```

covering both direct patterns such as `blk.1.experts.0.w1` and
`model.layers.0.experts.0.gate_proj`, and module-nested forms such as
`model.layers.0.mlp.experts.0.gate_proj`. `<layer_prefix>` contains `layers.<N>`, `layer.<N>`
or `blk.<N>`;
expert indices must be contiguous from 0; each expert must supply gate+up+down; gate/up must
share cb/k2; dims must agree (`gate/up k=n_embd,n=n_ff`, `down k=n_ff,n=n_embd`); anything
else fails closed. Fused stacked expert tensors are not part of ExLlamaV3's checkpoint output
and are rejected as unclassified `.trellis`.

## 6. Manifest JSON schema (v1)

Compact UTF-8 JSON object; writer emits sorted keys (deterministic). Required:

```json
{
  "format": "uh-exl3-pack",
  "version": 1,
  "exl3": {"tile":"16x16","steps":256,"hadamard":128,
           "codebooks":{"0":"3inst","1":"mcg","2":"mul1"},
           "type_id":"0xE300|(cb<<5)|k2","ring":"ngram_codec"},
  "types": [{"id": 58152, "codec": "exl3", "cb": 2, "k2": 8, "K": 4, "name": "exl3_k4_cb2"}],
  "tensors": [ ... ],
  "model_config": { ... },              // optional, verbatim checkpoint config.json
  "source": { "tool": "...",
              "exllamav3": {"repo": "...", "tag": "v1.7.6", "commit": "ae65...", "license": "MIT"} },
  "expert_layouts": [ ... ],            // optional array, omit when no routed layers
  "files": [ {"name": "tokenizer.json", "blob_offset": ..., "blob_bytes": ...} ] // optional aux
}
```

`tensors` entry variants (all `*_offset` are absolute pack file offsets; `placement` enum as
above; `swappable` bool defaults true if omitted):

- `exl3_matrix`: `name, kind, k, n, K, k2, cb, type_id, blob_offset, blob_bytes,
  placement, bias_offset, bias_bytes`. `bias_offset/bytes` are `0,0` when absent; when present
  they hold fp16 `[n]` bias bits (`bias_bytes = 2*n`). `K` is int or half `.5`; must agree with
  `k2`.
- `dense`: `name, kind, dtype, rows, cols, shape (optional), blob_offset, blob_bytes, placement`.
  `rows`/`cols` are 0 for rank>2/unknown; `shape` is the full row-major shape array (positive
  int32 dims). Converter/writer emit `shape` for every dense tensor; readers validate
  `shape*dtype_size == blob_bytes` when the dtype is F16/BF16/F32. Loader-v1 adapter requires
  `shape` (or rank<=2 `rows`/`cols`) and bf16/f16/f32 dtype.
- `exl3_token_embedding`: `name, kind, rows, dim, K, k2=2K, groups, row_words,
  row_offset, row_bytes (=row_words*2), signs_offset, signs_bytes, swappable, placement`.
  Stored row array spans `rows*row_bytes`.
- `exl3_ngram_table`: `name, kind, rows, dim, K, k2=2K, row_words, row_offset,
  row_bytes (=row_words*2), num_heads, head_bias_offset/bytes, head_offsets_offset/bytes,
  head_vocab_sizes_offset/bytes, layer_multipliers_offset/bytes, swappable, placement,
  hash (optional object)`. Stored row array spans `rows*row_bytes`.

Aux `files` are raw sidecar files (config.json, tokenizer.json, tokenizer_config.json,
special_tokens_map.json, generation_config.json, chat_template.jinja, etc., <=64 MiB)
embedded in the pack so loader/f can materialize a model directory without re-reading the
checkpoint. Aux names are strictly validated relative segment paths
(`[A-Za-z0-9._+-]+` per `/`-separated segment, no `.`/`..`, no leading `/`, no `\\`, no `:`),
must be unique, and both readers and writers reject traversal/absolute/duplicate names.

Manifest validation is strict and symmetric between the C++ and Python readers: integer
fields are type-checked and bounded (k,n, rows/cols/experts/shapes int32 positive/non-negative;
`type_id` uint16; offsets/sizes non-negative uint64 and in-bounds), `K` is **required** and must
equal `k2/2`, duplicate tensor names across matrix/dense/embedding kinds are rejected, and
expert layers must be unique and their tables contained inside the header's tables section.

## 7. Converter bridge (ExLlamaV3 checkpoint → UH pack)

`python3 tools/exl3_pack.py convert --checkpoint DIR --out FILE [--hidden-size N] [--config FILE] [--tokenizer FILE|DIR]`

Inputs read (headers only for bulk trellis; no torch/safetensors/network needed):

1. `model.safetensors` / shards via `model.safetensors.index.json` `weight_map` (or
   `model-*.safetensors` fallback). Each safetensors header is validated (truncation, range).
2. `ngram_embedding.safetensors` (or `*ngram*.safetensors`) with metadata
   `format = "exl3_ngram_trellis"`: `K`, `row_dim`, `version`, `codebook`; tensor groups
   `<prefix>.trellis` or `<prefix>.shard_N.trellis` plus `<prefix>.head_bias`,
   `.head_offsets`, `.head_vocab_sizes`, `.layer_multipliers`.
3. `config.json` (stored verbatim in manifest `model_config`; supplies `hidden_size`,
   `ngram_size`, `heads_per_ngram`, `eos_token_id` hints); `--config FILE` overrides it and
   embeds the override as the `config.json` aux file (needed when an ExLlamaV3 quantizer output
   dir carries config only in a sidecar or when reusing the input HF dir config).
4. Small sidecar files (tokenizer/config/chat template) embedded as `files`; `--tokenizer
   FILE|DIR` overrides and embeds `tokenizer.json`. A `tokenizer.json` aux that is invalid JSON
   or not an object fails closed, and a checkpoint whose `config.json` declares a known family
   (`lfm3`/`qwen4exp`) without an embedded `tokenizer.json` fails closed before writing a pack
   (the canonical loader requires that aux; never emit an unloadable pack).

EXL3 matrix mapping (`<base>` is the tensor key without suffix):

| source tensors | mapping |
|---|---|
| `<base>.trellis` int16 `[k/16][n/16][16*K]` | trellis bytes copied verbatim; `k=n0*16`, `n=n1*16`, `k2 = last_dim/8` (must be valid) |
| `<base>.suh` fp16 `[k]`, `<base>.svh` fp16 `[n]` | copied verbatim as blob `suh`, `svh` |
| `<base>.su` / `.sv` int16 bitfield `[k/16]`, `[n/16]` (legacy) | expanded bit-exact to fp16 ±1.0 (`bit=0 → +1.0`, `bit=1 → -1.0`; LSB-first per 16-word, matching ExLlamaV3 `unpack_bf`) |
| `<base>.mul1` scalar `0x83DCD12D` | cb=2; any other value fails closed |
| `<base>.mcg` scalar `0xCBAC1FED` | cb=1; both markers or bad value fails closed; neither → cb=0 |
| `<base>.bias` fp16/fp32 `[n]` | fp16 `[n]` bias blob stored alongside matrix (`bias_offset/bytes`); fp32 cast to fp16 |
| `<key>.trellis` + `<key>.signs` fp16 `[groups,256]` (no `.suh/.su`) | token embedding ring table (§4.1); `K=(row_words/groups-1)/16`; requires `hidden_size` |
| expert key pattern matching `.experts.<e>.<role>` | grouped into per-expert v8 layout table (§5); gate/up share type; down independent |
| `ngram_embedding.safetensors` | ngram tables (§4.2), shards concatenated in shard order |
| everything else | `kind="dense"` raw bytes + dtype/shape |

The converter streams bulk trellis bytes from the source file slices directly into the pack
output (no full weight load into RAM), is deterministic (sorted keys, deterministic blob/
tensor/layout ordering; no path-dependent fields), and fails closed (PackError) on bad marker
values, both markers, missing suh/svh variants, invalid k2 (e.g. K=4.5), misaligned dims,
malformed trellis shapes, expert index gaps / missing roles / dim or type disagreement,
routed-expert bias, token embedding row-width/group mismatch, malformed ngram metadata/aux or
non-mul1 ngram codebook, duplicate tensor names, truncated safetensors, and unsafe/escaping
`model.safetensors.index.json` shard paths (validated as safe relative paths contained under
the checkpoint directory).

## 8. Interface contract

### 8.1 Workstream c — Wave32 gfx1151 EXL3 decode/verify kernel

- Consume `MatrixDesc` / manifest descriptors or `PackReader::expert_matrix_desc(lay,e,role)`;
  the matrix blob is exactly §3.2: `suh` at 0 (`2k` bytes), `svh` at `2k` (`2n` bytes),
  trellis at `2(k+n)` with tile order `[k/16][n/16]` and each tile `8*k2` uint16 LE words.
- **Wave32 seam (kernel 54aa90 rework `06ef75d8b`):** the kernel contract's
  `PackedExpertHook` / `packed_expert_mats` (`include/strata/kernels/exl3_wave32.hpp`,
  `docs/EXL3_WAVE32_KERNEL.md` §2.3) consumes exactly this §3.2/§5 layout: matrix blob =
  `suh` fp16[k] @0, `svh` fp16[n] @2k, trellis `uint32[k/16][n/16][4*k2]` @2(k+n); type tag
  `0xE300|(cb<<5)|k2`; gate/up shared `gu_type` with `n_embd -> n_ff`; align64-padded up;
  transposed down `n_ff -> n_embd` with independent `d_type`; `gate_bytes`/`up`/`down_off`
  and exact `blob_bytes` per §5. `expert_matrix_desc` and `packed_expert_mats` produce the
  same zero-copy views (verified against `tests/data/exl3/synthetic.exl3pack`, whose experts
  are rectangular 256×128 gate/up and 128×256 down: expert 0 gu K3/down K2 -> layout_ok and
  native_ok; expert 1 gu K4/down K1.5 -> layout_ok, native_ok=false because the native Wave32
  dispatch specialises integer K=1..8 (even k2), while odd half-step k2 routes through the
  portable generic reference).
- Type dispatch is `(cb, k2)` from `type_id`; half steps use the alternating `KA/KA+1`
  pattern mask `0xAAAA` (even p = floor(K), odd p = ceil(K)); step bit widths and window
  extraction are §3.3; tile fragment placement is §3.3 `PERM`.
- Kernel outputs must match the CPU oracle (`decode_matrix_inner_f16`) bit-for-bit for the
  decoded fp16 weights; `decode_matrix_weight_f32`/`decode_matrix_inner_f32` are the full
  reference for end-to-end parity. Codebook results are §3.4 (mul1 fp16 FMA; cb0/1 fp16 sum).
- Per-expert v8 records (§5) let the kernel read mixed-rate blobs without uniform strides:
  use `record.offset`, `record.gate_up_bytes`, `record.blob_bytes`, `gu_type`, `d_type`;
  do not assume `offset[e+1]-offset[e]` is a uniform stride (placement may reorder or split
  blobs; peer/uniform-stride kernels must be refused for v8 packs as noted in
  `docs/STQ-TRELLIS-FEASIBILITY.md` §7).
- Parity fixture/commands:
  `python3 tools/test_exl3_pack.py` (C++ vs Python bit-exact on all cb/K including half
  steps); `tests/data/exl3/synthetic.exl3pack` contains 4 non-expert matrices (cb2 K4,
  cb2 K1.5, cb1 K3, cb0 K2), a 2-expert v8 layer (expert 0: gu K3/down K2; expert 1: gu K4/
  down K1.5), token embedding (K2, 8×256), ngram table (K2, 16×160, 4 heads).
  Dump oracle:
  `g++ -std=c++20 -O2 -I include src/core/exl3_pack.cpp tests/core/exl3_pack_test.cpp -o /tmp/exl3_pack_test`
  `/tmp/exl3_pack_test --verify-pack tests/data/exl3/synthetic.exl3pack`
  `/tmp/exl3_pack_test --dump-matrix tests/data/exl3/synthetic.exl3pack model.layers.0.self_attn.q_proj out.f32`
  `/tmp/exl3_pack_test --dump-expert tests/data/exl3/synthetic.exl3pack 0 1 down out.f32`
  `/tmp/exl3_pack_test --dump-weight ...` (full original-basis float32);
  Python equivalent `python3 tools/exl3_pack.py decode --pack ... --name ... --out ...`
  (or `--layer 0 --expert 1 --role down`).

### 8.2 Workstream d — quantization harness

- Quantizer output per matrix must provide: trellis `int16[k/16][n/16][16*K]` (ExLlamaV3
  `pack_trellis`/`pack_trellis_frac` convention §3.3), `suh` fp16 `[k]`, `svh` fp16 `[n]`,
  codebook marker (`mul1`/`mcg` or none) and optional bias fp16 `[n]`. K ∈ 1..8 integer or
  1.5/2.5/3.5 (mul1 only).
- Embeddings/ngram: token embedding requires `trellis` rows + `signs` fp16 `[groups,256]`
  and `hidden_size`; ngram requires `exl3_ngram_trellis` metadata + aux tensors §4.2.
- Validate by converting to a pack and running `tools/exl3_pack.py verify`; the converter is
  the fail-closed contract gate on shapes/markers/K.
- If a future quantizer emits per-expert mixed rates, use the v8 layout (different `gu_type`/
  `d_type` per expert); the format carries it unchanged.

### 8.3 Workstream f — model loader integration

- Open with `PackReader::open(path, err)` (deep structural validation); use
  `matrices()`, `dense_tensors()`, `embeddings()`, `expert_layouts()`, `aux_files()`,
  `model_config_json()`. Never trust unvalidated offsets.
- Loader maps `model_config_json()` + `aux_files` (write/extract sidecars as needed) to the
  model config/tokenizer surface; `source` carries the ExLlamaV3 pin/license.
- Dense tensors: raw dtype (`F16/BF16/F32/raw`) + bytes; `rows/cols` helpful for rank<=2.
- Embeddings: `swappable=true` allows row-at-a-time pread at `row_offset + row*row_bytes`
  or RAM-resident load; token embedding decode is §4.1 (mul1, H256, signs);
  ngram decode is §4.2 (head_bias/offsets/vocab_sizes/layer_multipliers). Token embeddings
  and ngram tables are not part of the linear `matrices()` list.
- Experts: use `expert_layouts()` records + `expert_matrix_desc`; placement enum is a hint
  for placement/cache profiling (v8 per-expert offsets/strides are non-uniform; update any
  loader/profile assumption that experts are uniformly strided).
- Bias: `MatrixDesc::bias_offset/bytes` points to fp16 `[n]` if present.
- **Merged loader v1 boundary (16cab6):** the loader branch merged into `main` validates a
  **different** directory schema (`manifest.json` format `"exl3-pack"` v1 + `EXL3PK01` 32-byte
  binary container, integer K=1..8 only, dense bf16/f16/f32 only, no bias/embeddings/ngram/
  v8 experts; `include/strata/exl3_loader.hpp`, `docs/EXL3_LOADER_CONFIG.md`). The canonical
  pack stays the full single-file `UHX3PACK` format; do not silently feed it to loader v1.
  Bridge with the versioned adapter:

  ```
  python3 tools/exl3_pack.py export-loader-v1 --pack PACK.exl3pack --out-dir DIR \
      [--family lfm3] [--model-name NAME] [--config FILE] [--tokenizer FILE]
  ```

  It writes `manifest.json`, `weights.bin` (EXL3PK01 header + aligned non-overlapping
  `trellis`/`suh`/`svh`/`dense` planes), `config.json` and `tokenizer/tokenizer.json`.
  It **fails closed** on anything loader v1 cannot represent: half-step `k2` (3/5/7),
  matrix bias, `exl3_token_embedding`/`exl3_ngram_table`, `expert_layouts`, dense dtype other
  than F16/BF16/F32, missing/invalid shapes, or missing config/tokenizer. Output was checked
  with the merged loader's `--check` preflight (`exl3_loader_test --check DIR` -> `EXL3 pack
  OK: family=lfm3 exl3_tensors=1 dense_tensors=1`). Loader follow-up aligns loader v1 to the
  canonical full pack (half-steps, embeddings, v8 expert layouts, bias).

## 9. Tests, fixtures and negative controls

Run on node3 (pure host, no GPU/model):

```
python3 tools/exl3_pack.py selftest
python3 -m unittest tools.test_exl3_pack -v
g++ -std=c++20 -O2 -Wall -Wextra -I include src/core/exl3_pack.cpp tests/core/exl3_pack_test.cpp -o /tmp/exl3_pack_test && /tmp/exl3_pack_test
python3 tools/exl3_pack.py verify --pack tests/data/exl3/synthetic.exl3pack
python3 tools/exl3_pack.py verify --pack tests/data/exl3/synthetic.exl3pack --json
python3 tools/exl3_pack.py export-loader-v1 --pack <representable.exl3pack> --out-dir /tmp/loader_v1
python3 tools/exl3_lfm3_pack_gate.py --phase convert-loader --checkpoint <ckpt> --out-pack <pack> --work-dir <dir> --receipt <dir>/pack_convert.json
python3 tools/exl3_lfm3_pack_gate.py --phase oracle-subset --checkpoint <ckpt> --out-pack <pack> --work-dir <dir> --receipt <dir>/pack_oracle.json
python3 -m unittest tools.test_exl3_lfm3_pack_gate -v
```

`tools/exl3_lfm3_pack_gate.py` is the card `5d640a` Path A real-LFM3-checkpoint host gate tool
(`convert-loader`, `oracle-subset`, `gate` phases; dry-run capable; no GPU/downloads); its node2
PREREG is frozen in `docs/EXL3_PATH_A_LFM3_PREREG.md`.

Coverage:

- C++ self-tests: geometry/type-id validation; tile pack/unpack exact roundtrip for every
  valid K (integer + half) and known-answer K=1 bit orientation; codebook cb0/1/2; ring
  codec vs independent state definition; matrix encode/decode + weight decode + sensitivity;
  container write/read roundtrip, deterministic bytes, dense shape/bias/embedding/expert
  decode; negctls (bad magic/version, truncation, bad manifest JSON, invalid k2=9 and cb=3
  mutations, k=2^32+128 overflow, K=4.5/k2=8 mismatch, missing K, non-zero header reserved
  fields, unsafe aux traversal, duplicate aux names, expert table outside tables section, bad
  expert placement/type tag, wrong blob size, out-of-range row/read, int32-max token/ngram
  dimension overflow negctls) plus transactional reopen (same pack, different pack, failed
  reopen leaves prior state intact) and writer duplicate tensor/aux/unsafe-aux/duplicate
  expert-layer/overflow-input rejection; the C++ suite passes under
  `-fsanitize=undefined -fno-sanitize-recover=undefined`.
- Python tests: independent numpy references for codebook/tile/ring/token embedding/ngram
  decode; an LFM3-shaped ExLlamaV3 checkpoint fixture (`make_lfm3_fixture`, exact LFM3 tensor
  names/dims class, no real weights) end-to-end through `convert_checkpoint` -> merged C++
  `exl3_loader_test --check` (`schema=canonical family=lfm3`, 19 EXL3 matrices / 19 dense) ->
  independent `exl3_ref.weight` CPU-oracle parity (rel <= 1e-9, verifies decoder K=4 and
  lm_head K=6 in the synthetic scale) plus negctls for missing/bad tokenizer/config sidecars,
  `--tokenizer`/`--config` override recovery, and unknown-family loader refusal; converter
  fixture conversion determinism and exact payload/matrix-bias preservation;
  sharded ngram; legacy `.su/.sv` sign expansion; direct expert naming styles
  (`blk.1.experts.0.w1` and `model.layers.0.experts.0.gate_proj`); rectangular fixture expert
  hook layout (256×128 gate/up, 128×256 down); loader-v1 adapter positive + fail-closed
  negctls (experts/embeddings/half-step/bias/unsupported dense dtype); C++↔Python cross-read
  and bit-exact inner decode across all three codebooks + half step; negctls for bad markers
  (value/both/missing svh), expert bias, ngram codebook=mcg, index.json shard traversal,
  invalid K=4.5, expert index gap, token embedding row-width mismatch, missing ngram aux,
  truncated safetensors, corrupted pack manifest/duplicate tensor/aux traversal/dup aux/
  k-overflow/K mismatch/missing K/expert table containment/dense shape/header reserved/
  ngram hash codebook, strict Python/C++ manifest parity (bool version, missing/bool
  placement, bool placement_default, float role dims, int32-max dims), writer
  duplicate/unsafe rejections, and `verify --json` CLI.

Synthetic fixture regeneration (deterministic seed 1234):

```
python3 tools/exl3_pack.py fixture --out-dir /tmp/exl3_fixture
python3 tools/exl3_pack.py convert --checkpoint /tmp/exl3_fixture --out tests/data/exl3/synthetic.exl3pack
```

`tools/exl3_pack.py verify|inspect --pack FILE [--json [FILE]]` prints a human summary, or the
JSON summary to stdout with `--json`/`--json -`, or writes it to `FILE` with `--json FILE`.
The C++ `PackReader` and Python `PackFile` implement the same validation rules. The committed
fixture now includes a non-expert matrix bias on q_proj; fixture expert 0 is gu K3/down K2 and
expert 1 is gu K4/down K1.5 (both rectangular 256×128/128×256).

### 9.1 QFN structural validator (card `965fc1`)

`python3 tools/exl3_qfn_validate.py PACK.exl3pack [--json [FILE]]` validates a canonical pack as
a QFN (`qwen4exp`) payload structurally: QFN config (flat/nested `text_config`, matching the
merged loader hook; optional QFN shape hparams type-checked/required when a tensor needs them),
required BPE tokenizer aux/config presence (multiple `*tokenizer.json` aux refused as ambiguous),
required per-layer QFN tensor presence (router/shared-expert/attention surface per `layer_types`),
every-layer MoE v8 expert layouts and record type/geometry consistency, QFN tensor-name allow-list
with duplicate/unknown name refusal, full allow-list dense/matrix/embedding/ngram shape checks,
and refusal of EXL3 sidecar suffixes (`.trellis`/`.suh`/`.svh`/...) leaked as dense tensors. It
is fail-closed (CLI rc=1), never reads weight bytes, and **does not claim real QFN weight
validation** (no real QFN EXL3 checkpoint on hand). `--fixture-out FILE [--nested-text-config]`
(no positional PACK required) writes a deterministic synthetic QFN-shaped fixture (no weights);
`tools/test_exl3_qfn_validate.py` covers flat+nested positives, the fixture CLI, **24 planted
fail-closed negctls**, and merged C++ `exl3_loader_test --check` cross-checks (with the validator
intentionally stricter than the merged C++ canonical loader/config hook).

## 10. Known limits / follow-ups

- One pack is a single file; multi-terabyte models may want split pack files / external blob
  references in a later minor version (v1 manifest offsets are absolute to one file; the
  converter streams bulk bytes so disk footprint is fine, but tools should not load the
  with-open whole file into RAM). `PackReader::read_at` preads ranges.
- FP8 n-gram tables are passed through as dense tensors (no trellis codec upstream either).
- No `.codegraph/` in this repo at card time; targeted `rg`/reads used.
- QFN structural validation (`tools/exl3_qfn_validate.py`) is structural-only and grounded in
  llama.cpp's `conversion/qwen4exp.py`/`qwen.py`/tensor-name map plus the merged loader hook; no
  real QFN EXL3 checkpoint has been validated, and any unforeseen legitimate QFN tensor name or
  shape convention is refused fail-closed until extended. The validator is intentionally stricter
  than the merged C++ canonical loader hook (see `docs/EXL3_LOADER_CONFIG.md` §7.1).
