# Runtime vocabulary subsets (`--head-vocab`)

The LM head is the biggest single GEMM in the engine: one row per vocabulary token.
For the compact head path (`--native`), that row set is restricted to a subset
gathered from a policy file — fewer GEMV rows per token, and less VRAM for the
logits. The catch: a token outside the subset can never be proposed. This page
covers the subset, the flags, and the per-request request mode.

## The subset file

`tools/head_vocab.py` generates the subset over a byte-level BPE tokenizer. It
takes the policy name and writes a headerless file of sorted int32 token ids:

```bash
python tools/head_vocab.py --gguf <first-shard>.gguf --policy P1G --out head.bin
python tools/head_vocab.py --gguf <first-shard>.gguf --stats
python tools/head_vocab.py --gguf <first-shard>.gguf --verify head.bin
python tools/head_vocab.py --gguf <first-shard>.gguf --check-draft-vocab draft.bin
```

The policies are whole-character sets, so every character a policy covers is
kept:

- **P1** — printable ASCII (0x20–0x7F) and whitespace
- **P2** — P1 + Latin-1 / Latin-Extended-A (0x00C0–0x0180)
- **P1M** — P1 + common math and typography (±×÷ ≤≥≠∞∑∏√∂∫→←↔⇒⇔·•—–‘’“”…°µ)
- **P1G** — P1 + the P1M math set + Greek (0x0370–0x0400), box-drawing (0x2500–0x2580),
  CLI status glyphs (✓✗✔✘⚠●○◆◇▶▸) and currency symbols

Every subset keeps, for every policy:

- non-normal tokens (`token_type != 1`: specials, control, unused, byte tokens),
- the 256 single-byte fallback tokens,
- every partial-UTF-8 fragment whose bytes do not decode cleanly (each UTF-8
  fallback byte stays reachable).

## The flags

```bash
strata --native ... --head-vocab head.bin [--head-vocab-fallback] ...
```

- `--head-vocab FILE` — run the LM head over the subset. Requires `--native`
  (the subset is gathered out of the native output.weight matrix).
- `--head-vocab-fallback` — keep the FULL head resident next to the subset.
  Without this flag the full rows are released; a request whose prompt or
  `logit_bias` needs a dropped row then refuses with an error rather than
  running on the full head.

The flag combination, refused before any model file is opened:

```text
--head-vocab requires --native (the subset is gathered out of the native output head)
--head-vocab-fallback needs --head-vocab FILE (without a subset the head is already full)
--head-vocab cannot be combined with --prefill-head-alias (that path unloads and reloads the head matrix)
--dump-logits/--check-logits want every vocabulary column, which --head-vocab releases;
    add --head-vocab-fallback (the full head stays resident) or drop --head-vocab
```

## The per-request mode

The frontend sends `head_vocab=auto`, `head_vocab=subset` or `head_vocab=full` on
the `GEN` line, only when the request sets it. The engine's default matrix (absent
= auto with fallback, subset when compact-only, full when no `--head-vocab`):

- `auto` — subset when the subset covers the whole prompt and logit_bias (the
  default), otherwise the full head if it stays resident, otherwise an error
- `subset` — force the subset; a prompt or logit_bias that covers a dropped token
  is refused
- `full` — force the full head; needs the fallback resident

Per the engine protocol the request is the decision, not the engine: `auto` will
refuse a request whenever a covering token is missing from a compact-only
subset. A request's full-row consumer under a compact-only engine is refused too
(`STRATA_LOGPOS` / `STRATA_DUMP_FIRST_LOGITS` are full-row consumers).

## INFO and /metrics

The engine's `INFO` line carries `head_vocab=<N> head_vocab_fallback=<0|1>`
where N is the number of rows resident. The frontend's `/metrics`
(`text/plain; version=0.0.4`) exposes the same geometry as:

```text
# HELP head_vocab_tokens number of resident head rows
# TYPE head_vocab_tokens gauge
head_vocab_tokens 4

# HELP head_vocab_fallback_total 1 if the full head stays resident
# TYPE head_vocab_fallback_total gauge
head_vocab_fallback_total 1
```

## MTP intersection

For the `strata mtp:` path, the draft vocabulary is intersected with the head
subset — a draft that proposes a token whose row is gone cannot decode on the
subset's graph. The engine logs the intersection at bind time:

```text
strata mtp: intersected draft_vocab <orig> -> <new>
```

An empty intersection is a start-up error. The dvocab stays canonical ids —
the draft's mapping into the subset is a host-side concern, not a protocol one.

## Architecture notes

- `HeadSubset` lives in `core/head_subset.hpp` and is declared before every
  `NativeHead` — a head borrows the device tables of the subset that produced
  it, so the subset must outlive every head it applies. One
  `apply_head_subset` funnel applies it to every head (the last stage's and
  the main one).
- The subset file is validated against the HEAD's row count (`output.weight`'s
  `ne1`), not the tokenizer's — the tokenizer's count would let a file through
  that the head then refuses.
- Sampling and probes are sized to the rows in play (the compact arena is
  carved `T x subset_size`).
- gfx1151 (Strix Halo) notes: the full head matrix lives on the device or
  system-memory pool; a compact-only head keeps fewer rows resident per token.
  On a gfx1151 workload, check `/metrics` for `head_vocab_tokens` and
  `head_vocab_fallback_total` before and after a `head_vocab=full` request.

## strata-ik2 (the Inkling 2 native engine)

`strata-ik2` takes the same flags and the same subset file — there is no
ik2-specific format:

```bash
strata-ik2 --model FIRST-SHARD.gguf --serve --head-vocab head.bin [--head-vocab-fallback] ...
```

- The gather runs over `output.weight` in whichever layout it was uploaded:
  planar Q8_0 (the `IK2_DENSE=q8` decode, value rows and scale rows), FP16, or
  the GGUF's raw blocks. Startup logs both figures: `head subset: N of M rows
  gathered (X MiB resident of Y, ...)`.
- DSpark/MTP stays exact: the drafter's fold of the head runs against the FULL
  head before any release, and the folded tables are gathered to the subset
  afterwards — the fold's values are bit-identical to the unfolded path either
  way. Proposals come back as canonical ids (the drafter's per-step argmax runs
  over compact rows and remaps through `sub_to_id` before the token is embedded
  or emitted).
- The CUDA/HIP graphs are captured per head mode: a full-head and a
  compact-head request on one process never replay each other's capture.
- `--serve` honours `head_vocab=auto|subset|full` on the `GEN` line exactly as
  the strata engine does, and answers the choice on stderr: `maya-ik2: head:
  <full|compact> head (<why>)`. `head_vocab=full` on a compact-only engine is
  refused per request (`ERR` + `DONE`), as is a request that asks the full head
  of an engine that released it.
- Startup refuses the combinations that cannot hold: `--head-vocab-fallback`
  without `--head-vocab`, `--dump` / `IK2_LOGITS_OUT` (full-width logits dumps)
  without `--head-vocab-fallback`, and an `--eos` whose row the subset dropped.

