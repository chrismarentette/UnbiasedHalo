# The `--head-vocab` differential prompt set

One pre-tokenized prompt per file, one canonical token id per line — the format
`bench/correctness/ik2_head_vocab_arm.py --ids <dir>` reads (it also reads plain text and tokenizes
nothing). These are the fixed inputs for the full-head vs `--head-vocab` greedy comparison, so a re-run
months later is the same differential and not a new one:

| file | role |
|---|---|
| `p0`–`p2`, `p4` | greedy ASCII/code prompts: every id the full head emits lies inside the P1G closure, so these are the byte-identical parity cases |
| `p3` | greedy prompt on which the full head emits **id 5151** (`»`, U+00BB) at token 30 — outside the shared P1G policy, so a compact-only head must answer with the next in-subset row: the request that documents the policy gap instead of hiding it |
| `cjk` | the `--head-vocab-fallback` promotion probe: a prompt whose stream is mostly outside the subset, so the engine must select the full head for it (`maya-ik2: head: full head (prompt outside the subset)`) |

The runner adds a seventh request of its own: `p1` again with `temperature=0.9 seed=7`. That one is the
determinism control and is **never judged** — with `temp>0` the head samples a distribution renormalised
over the rows it holds, so ids cannot match across head modes.

Provenance: ids produced by the GGUF's own tokenizer (`tokenizer.ggml.model=gpt2`,
`pre=inkling2`) over the prompts in `bench/correctness/parity-run.sh`'s family; classification of every
id against the policy closure checked with `check_head_vocab_closure.py` and the reviewer's independent
stdlib GGUF parse (200 058 tokens; of the 1 280 ASCII ids the reference head emitted across this set,
exactly one — 5151 — sits outside P1G).
