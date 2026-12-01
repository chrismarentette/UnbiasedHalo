# Runtime vocabulary subsets (`--head-vocab`)

The LM head is the biggest single GEMM in the engine: one row per vocabulary token.
For the compact head path (`--native`), that row set is restricted to a subset
gathered from a policy file — fewer GEMV rows per token, and less VRAM for the
logits. The catch: a token outside the subset can never be proposed. This page
covers the subset, the flags, and the per-request request mode.

## The subset file

`tools/head_vocab.py` generates the subset over a byte-level BPE tokenizer. It
takes the policy name and writes a headerless file of sorted int32 token ids, **little-endian**
(`array("<i")` in the generator): the bytes are the artifact, so the byte order is part of the format and
must not follow the build host's native order. `src/core/head_subset.cpp` copies the file into a
host `int32_t` array, so a loader on a big-endian host would have to byteswap - the format is defined
little-endian, not host-order:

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

The engine's `INFO` line carries `head_vocab=<N> head_vocab_fallback=<0|1>
head_vocab_full_head_requests=<N>` where the first N is the number of rows
resident and the last is the engine's own count of requests it answered from
the full head (0 at start-up). The frontend's `/metrics`
(`text/plain; version=0.0.4`) exposes:

```text
# HELP head_vocab_tokens number of resident head rows
# TYPE head_vocab_tokens gauge
head_vocab_tokens 4

# HELP head_vocab_fallback_resident 1 if the full head stays resident beside the compact subset
# TYPE head_vocab_fallback_resident gauge
head_vocab_fallback_resident 1

# HELP head_vocab_full_head_requests_total requests this engine answered from the full LM head while the compact subset stayed resident (--head-vocab-fallback)
# TYPE head_vocab_full_head_requests_total counter
head_vocab_full_head_requests_total 0
```

Two series, two meanings — which is the whole point of the names:

- `head_vocab_fallback_resident` is a **start-up capability gauge**: 1 when
  `--head-vocab-fallback` kept both copies (the memory cost of the mode; see the
  staging note). It never moves at run time, so a snapshot before and after a
  CJK request reads the same — that is correct, not a missed increment.
- `head_vocab_full_head_requests_total` is a **counter**: +1 per request the
  engine answered from the full head while the subset was resident, whether
  `head_vocab=full` asked for it or `auto` promoted to it (a prompt token the
  policy dropped, a positive `logit_bias` on a dropped row, a full-logits
  consumer). Rate it: `rate(head_vocab_full_head_requests_total[5m])` is the
  promote rate; `head_vocab_fallback_resident` says whether that rate can be
  nonzero at all.

The engine owns the counter (only it makes the `auto` decision) and publishes
one `INFO head_vocab_full_head_requests=<n>` line per promote on stdout; the
adapter keeps the number current for `/metrics`. The start-up line carries the
field whatever the head setup is: `strata` and `strata-poly` print
`head_vocab_full_head_requests=%lld` unconditionally, `strata-ik2` on every
`--serve` start, and `--head-vocab` gates only the *value* of the neighbouring
`head_vocab=` field, never the presence of this one. So
`/metrics` **always** exposes the series — flat `0` on an engine that has
nothing to promote to (started without `--head-vocab`, or a compact-only subset,
where the number can never leave zero). A series that exists and stays at `0` is
what `rate()` needs to be valid from t0.

The series is missing only where the engine never reports the field: a build
predating this counter, or `strata-ik2`'s `--serve-ik2` `@`-line mode, which
prints no `INFO` line at all (the front end does not drive that protocol). The
adapter tracks that as `-1`, and
`-1` keeps the metric out of the exposition instead of inventing a zero.
`engine_test` cases 11/12 pin the seeded `0` and the absent field, and
`frontend/tests/e2e.sh` checks both in the real HTTP exposition.

> **Renamed (breaking, pre-production).** `head_vocab_fallback_total` was a
> gauge wearing a counter name: anything that ran `rate()` over it got
> nonsense, and the Phase 4a report cites that old name. It is
> `head_vocab_fallback_resident` now, with no `_total` alias kept — nothing
> scraped it in production yet, so the clean break is cheaper than a second
> series that lies.

### Reading one promote without the metric

The engine's own per-request census, on stderr:

```text
strata verify: capturing the <T>-token window, full head (… MiB of VRAM free)   # strata / strata-poly
maya-ik2: head: full head (prompt outside the subset)                           # strata-ik2
```

The `strata verify:` line is printed when a window graph of that head is
*captured*, so it names each head once per window width, not once per request;
the `maya-ik2: head:` line is once per request. For per-request counts use
`head_vocab_full_head_requests_total` — that is what it exists for.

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
  `head_vocab_fallback_resident` before a `head_vocab=full` request and for
  `head_vocab_full_head_requests_total` after it: the gauge is the geometry,
  the counter is the behaviour.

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

### Compact-only mode keeps the resident path

Compact-only (`--head-vocab` without `--head-vocab-fallback`) is the mode that
actually saves the memory, and it is also the mode that frees the full head's
rows — so it is the mode a layout question can be asked *too late*. The resident
and offload path gates ask whether every dense matrix is kept as blocks, and the
LM head is one of them. When that question read `M.out_w` after the release, the
answer was "not kept as blocks" by construction: the resident gate never fired,
`INFO path=` printed `cache`, and `dspark=0 lookup=0` — a compact-only engine
had silently lost the resident path and speculative decoding, which moves the
emitted bits (so a full-vs-subset parity run measures nothing) and costs the
decode speed the mode exists to buy.

The rule now, in `src/ik2/ik2_head_vocab.hpp`: **the head term a path gate uses
is the layout the full head had at load, whatever head mode the run chose** — the
gates ask the head the launches take (`g_hv.mat` in compact-only), and both gates
and the release check that answer against the captured load-time layout and die
if a head mode moved it:

```
maya-ik2: --head-vocab moved the resident path's layout term, so path= and dspark= would depend on the head mode (ik2_head_vocab.hpp)
```

(that line is on stderr, exit 1 — the arm runner's own check reports the same
contradiction as exit 4, below).

Three things hold it in place: the unit test evaluates both gates with a released
head (`tests/ik2_head_vocab_test.cu`, "path gate …" lines), the arm runner
refuses an arm whose `INFO path=` contradicts the engine's own plan verdict
(`bench/correctness/ik2_head_vocab_arm.py`, exit 4 = "not a parity result") — and
that refusal is itself checked without a GPU by
`bench/correctness/head-vocab-arm-check/`, whose negative control is a protocol
stub speaking exactly this failure shape — and the analyzer refuses to compare a
single id across arms whose identity
(`path, dspark, lookup, kv, ctx, gpus, parallel`) differs
(`bench/correctness/ik2_head_vocab_parity.py --analyze`). An arm that lost the
resident path can therefore fail loudly at three points instead of printing a
plausible-looking divergence. The prompt set the differential runs on is pinned in
`bench/correctness/head-vocab-prompts/`, including `p3`, the prompt whose reference
stream leaves the policy closure — kept so the policy gap stays visible.

