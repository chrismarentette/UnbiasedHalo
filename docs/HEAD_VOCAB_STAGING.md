# Staging `--head-vocab` into a production launch (default OFF)

Status: **staged, not enabled.** The engine and the front end ship
`--head-vocab` (see `HEAD_VOCAB.md`); this page documents the *installer path*
into an installed llama-swap launch line and the rollback. The installer never
enables anything by itself: with no new flag every rendering is byte-identical
to the live launch line, applying a rendering is a separate manual action, and
the service restart that takes effect is owner-gated.

## The opt-in surface

All of it lives in the engine-directory installer (`install-engines.sh`, the
host-side script that stages `<engine-dir>/`). Nothing reads a subset unless
the operator passes the flag:

| surface | default | effect |
| --- | --- | --- |
| `--head-vocab FILE` | unset | pre-flight the subset, stage it into `<engine-dir>/data/` on install, render the launch line **with** `--head-vocab <engine-dir>/data/<basename>` |
| `--render [--out F]` | — | render the llama-swap config (input read-only) to stdout / `F`; the script **refuses** `--out` resolving to the live config path |
| `--launch-line` | — | print only the rendered `cmd:` block |
| `--no-pins` | off | structure-only pre-flight (see pins below) |

The rendered ON difference versus the live line is exactly **one line**,
inserted in the engine-arg section (after the `--` separator) next to the
`--native` matrix it gathers rows from:

```text
      --head-vocab <engine-dir>/data/head_vocab_qfn_p1g.bin
```

## Pre-flight and provenance pins

`tools/head_vocab_preflight.py` runs the engine's own startup checks
(`src/core/head_subset.cpp`: size a positive multiple of 4, ids in
`[0, n_vocab)`, strictly ascending) **before** anything stages a file or spawns
an engine, plus pins for the named artifact. The QFN P1G subset pins currently
in the installer:

| pin | value | counter it comes from |
| --- | --- | --- |
| vocab | 248320 | `output.weight` `ne1` (the head's row count, per `HEAD_VOCAB.md`) |
| ids | 130868 (52.70%) | `tools/head_vocab.py --policy P1G` output / `head_vocab_tokens` |
| size | 523472 bytes | `stat -c %s` of the artifact (130868 × 4 B int32 ids) |
| sha256 | `f082f775…04257d` | `sha256sum` of the artifact |
| row bytes | 2720 | `NativeHead::row_bytes()` = `bytes_/n_out`; Q8_0 blocks are 34 B per 32 values (32 int8 + one fp16 scale), so 2720 B ⇒ `n_in = 2560` |

The pass line prints the expected compact-head resident size —
`130868 × 2720 B = 339.5 MiB` versus the full head's `248320 × 2720 B =
644.1 MiB`, saving 304.6 MiB — the same arithmetic the engine reports on its
`strata: head subset:` stderr line through `NativeHead::weight_bytes()`
(`sub_bytes_ = row_bytes × rows`, `src/core/native_head.cpp:221`).

Regenerating the subset is deliberate work; when it happens on purpose, refresh
the pins or run with `--no-pins` (structure-only). A file that fails
pre-flight exits non-zero and is never staged; the engine would refuse it at
startup anyway (`head_vocab: id 2147483647 at position 0 is out of range
[0, 248320)`), but refusing here costs seconds instead of a model load.

## Enabling (owner action, after review)

```bash
# 0) subset into the engine data dir (a normal --head-vocab install stages it):
install-engines.sh --head-vocab <path>/head_vocab_qfn_p1g.bin     # pre-flights, stages into <engine-dir>/data/

# 1) render and inspect — the diff must be exactly the one --head-vocab line:
install-engines.sh --render --head-vocab <path>/head_vocab_qfn_p1g.bin --out /tmp/config.on.yaml
diff -u "$HOME/.config/llama-swap/config.yaml" /tmp/config.on.yaml

# 2) back up, apply, restart (restart = production effect; do it deliberately):
cp -a "$HOME/.config/llama-swap/config.yaml" "$HOME/.config/llama-swap/config.yaml.$(date +%Y%m%dT%H%M%S).bak"
install -m 0644 /tmp/config.on.yaml "$HOME/.config/llama-swap/config.yaml"
sudo systemctl restart <the inference service>
```

Watch the engine's stderr for the head line and `/metrics` for
`head_vocab_tokens` afterwards (see `HEAD_VOCAB.md`).

## Rolling back (one command)

Either direction restores the OFF line:

```bash
# from the pre-enable backup:
cp -a "$HOME/.config/llama-swap/config.yaml.<timestamp>.bak" "$HOME/.config/llama-swap/config.yaml" \
  && sudo systemctl restart <the inference service>

# or re-render without the opt-in — the rendering strips any existing
# --head-vocab line, and the OFF rendering is byte-identical to the pre-enable
# line (that identity is what the staging card's golden diff pinned):
install-engines.sh --render > /tmp/config.off.yaml
diff -u "$HOME/.config/llama-swap/config.yaml" /tmp/config.off.yaml   # expect: one '-' line
install -m 0644 /tmp/config.off.yaml "$HOME/.config/llama-swap/config.yaml"
sudo systemctl restart <the inference service>
```

## Cost warnings (measured, Phase 4a)

- **`--head-vocab-fallback` costs memory, it does not save it.** It keeps BOTH
  head copies resident: `983.6 MiB resident of 644.1` (full 644.1 + compact
  339.5) — a **+339.5 MiB regression** versus no `--head-vocab` at all. The
  VRAM win exists only in compact-only mode; treat fallback as bring-up/debug
  only. Counter: the engine's `strata: head subset:` line
  (`NativeHead::weight_bytes()`, `include/strata/core/native_head.hpp:28`).
- **Compact-only refuses the full head per request.** A
  `head_vocab=full` request on a compact-only engine is refused
  (`src/core/verify.cpp`):
  `head_vocab=full: the full rows were released for the subset (start with --head-vocab-fallback to keep them)`.
  `auto` refuses any request whose prompt or `logit_bias` needs a dropped row.
  Size the subset (policy, `--verify`) before staging a different one.
- The P1G subset covers 130868 of 248320 ids (52.70%); a token outside it can
  never be proposed. Full semantics in `HEAD_VOCAB.md`.
