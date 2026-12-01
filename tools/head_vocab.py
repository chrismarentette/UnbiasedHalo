"""The runtime LM head's token subset (tools/head_vocab.py).

The runtime LM head reads one row per token it may propose; a smaller head is faster and takes less VRAM, but any
token outside the subset can never be proposed.  This tool generates a subset over a byte-level BPE tokenizer
from a policy of whole-character sets: P1 (printable ASCII + whitespace), P2 (Latin-1 / Latin-Extended-A), P1M
(common math and typography) and P1G (adds Greek, box-drawing, CLI status glyphs and currency).  Tokens in every
subset are kept for EVERY policy: non-normal tokens (token_type != 1: specials, control, unused, byte tokens),
the 256 single-byte fallback tokens, and every partial-UTF-8 fragment whose bytes do not decode cleanly - UTF-8
fallback stays reachable for any dropped character.

    python tools/head_vocab.py --gguf <first-shard>.gguf --policy P1G --out head.bin
    python tools/head_vocab.py --gguf <first-shard>.gguf --stats
    python tools/head_vocab.py --gguf <first-shard>.gguf --verify head.bin
    python tools/head_vocab.py --gguf <first-shard>.gguf --check-draft-vocab draft.bin
"""
from __future__ import annotations

import argparse
import sys
from array import array
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import strata_tokenizer as ST  # noqa: E402

P1_CHARS = set(chr(c) for c in range(0x20, 0x7F)) | {"\t", "\n", "\r"}
_MATH = set("±×÷≤≥≠≈∞∑∏√∂∫→←↔⇒⇔·•—–‘’“”…°µ")
_GREEK = set(chr(c) for c in range(0x0370, 0x0400))
_BOX = set(chr(c) for c in range(0x2500, 0x2580))
_CLI = set("✓✗✔✘⚠●○◆◇▶▸")
_UNITS = set("€£¥¢")
_LATIN1 = set(chr(c) for c in range(0x00C0, 0x0100)) | set(chr(c) for c in range(0x0100, 0x0180))

POLICIES = {
    "P1": P1_CHARS,
    "P2": P1_CHARS | _LATIN1,
    "P1M": P1_CHARS | _MATH,
    "P1G": P1_CHARS | _MATH | _GREEK | _BOX | _CLI | _UNITS,
}


def refusal_reason(metadata: dict) -> str | None:
    model = metadata.get("tokenizer.ggml.model")
    if model not in ("gpt2", "bpe"):
        return f"refused non-byte-level BPE tokenizer (model {model!r}); expected 'gpt2' or 'bpe'"
    return None


def subset_ids(tok, policy: str, keep_chars: str = "", drop_chars: str = "") -> list[int]:
    """The sorted, unique ids of the policy-closed head subset."""
    if policy not in POLICIES:
        raise ValueError(f"unknown policy {policy!r}")
    final = set(POLICIES[policy]) | set(keep_chars)
    final -= set(drop_chars)
    ids = []
    for i in range(len(tok.tokens)):
        types = tok.token_types
        if types is not None and types[i] != 1:
            ids.append(i)
            continue
        try:
            raw = tok.token_bytes(i)
        except Exception:
            ids.append(i)
            continue
        if len(raw) == 1:
            ids.append(i)
            continue
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            ids.append(i)
            continue
        if all(ch in final for ch in text):
            ids.append(i)
    return sorted(set(ids))


def estimated_mib_saved(gguf_path, n_vocab, kept) -> float | None:
    """MiB saved by a subset of `kept` tokens, estimated from output.weight's quant/shape.

    Per-row ratio fallback: when the tensor's own row count differs from n_vocab (padded vocab
    rows), derive bytes-per-row from the tensor's total bytes and the tensor's row count, then
    estimate over the dropped rows. Returns None only when output.weight or its quant is missing
    (or the tensor's shape/quant cannot be derived).
    """
    import gguf_reader as GR
    fh = GR.GGUFFile(Path(gguf_path))
    for t in fh.tensors:
        if "output.weight" not in t.name:
            continue
        geom = GR.BLOCK_GEOMETRY.get(t.type_name)
        if geom is None:
            return None
        block_elems, block_bytes = geom
        n_elems = 1
        for d in t.shape:
            n_elems *= d
        if n_elems % block_elems:
            return None
        tensor_rows = t.shape[-1] if t.shape else None
        if not tensor_rows:
            return None
        total_bytes = (n_elems // block_elems) * block_bytes
        per_row = total_bytes // tensor_rows
        return ((n_vocab - kept) * per_row) / (1024 * 1024)
    return None


def le_bytes(ids):
    """The shared HeadSubset artifact is little-endian int32 (docs/HEAD_VOCAB.md): the bytes ARE the
    artifact, so they never follow the build host's native order. `array` typecodes carry no byte
    order, hence the explicit swap on a big-endian host."""
    a = array("i", ids)
    assert a.itemsize == 4, f"the int32 artifact needs a 4-byte 'i', this host gives {a.itemsize}"
    if sys.byteorder != "little":
        a.byteswap()
    return a.tobytes()


def le_ids(data):
    a = array("i")
    a.frombytes(data)
    assert a.itemsize == 4, f"the int32 artifact needs a 4-byte 'i', this host gives {a.itemsize}"
    if sys.byteorder != "little":
        a.byteswap()
    return list(a)


def main(argv=None, tokenizer=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", required=True, help="the model's (first) GGUF shard")
    ap.add_argument("--policy", default="P1G", choices=sorted(POLICIES))
    ap.add_argument("--keep-chars", default="")
    ap.add_argument("--drop-chars", default="")
    ap.add_argument("--out")
    ap.add_argument("--stats", action="store_true")
    ap.add_argument("--verify")
    ap.add_argument("--check-draft-vocab")
    a = ap.parse_args(argv)

    for ch in a.drop_chars:
        if ord(ch) < 0x7F:
            print(f"refused: --drop-chars may not drop ASCII char {ch!r}", file=sys.stderr)
            return 1

    tok = tokenizer
    gguf = a.gguf
    if tok is None:
        import gguf_reader as GR
        md = GR.GGUFFile(Path(a.gguf)).metadata
        reason = refusal_reason(md)
        if reason:
            print(reason, file=sys.stderr)
            return 1
        tok = ST.Tokenizer.from_gguf(a.gguf)

    n = len(tok.tokens)
    ids = subset_ids(tok, a.policy, a.keep_chars, a.drop_chars)

    if a.out is not None:
        # ("<i": the shared HeadSubset format is little-endian, so the artifact means the same thing on a
        #  big-endian build host instead of silently changing byte order there (see docs/HEAD_VOCAB.md)
        Path(a.out).write_bytes(le_bytes(ids))
        print(f"wrote {a.out}: {len(ids)} ids")

    if a.stats:
        print(f"{n} tokens total, {len(ids)} kept ({len(ids) / n * 100:.2f}%), {n - len(ids)} dropped")
        try:
            mib = estimated_mib_saved(gguf, n, len(ids))
            if mib is not None:
                print(f"estimated MiB saved: {mib:.2f}")
            else:
                print("estimated MiB saved: unavailable (output.weight shape/quant unknown)")
        except Exception:
            print("estimated MiB saved: unavailable")

    if a.verify is not None:
        path = Path(a.verify)
        if not path.exists():
            print(f"cannot verify: {path} does not exist", file=sys.stderr)
            return 1
        want = ids
        have = le_ids(path.read_bytes())
        err = None
        if any(x < 0 or x >= n for x in have):
            err = "id out of range"
        elif len(set(have)) != len(have):
            err = "duplicate ids"
        elif have != sorted(have):
            err = "ids not strictly ascending"
        elif have != want:
            err = "subset mismatch"
        if err:
            print(f"FAILED verify: {err}", file=sys.stderr)
            return 1
        print(f"verify OK: {len(have)} ids, policy {a.policy}")
        return 0

    if a.check_draft_vocab is not None:
        path = Path(a.check_draft_vocab)
        if not path.exists():
            print(f"cannot read {path}", file=sys.stderr)
            return 1
        have = set(ids)
        draft = le_ids(path.read_bytes())
        inside = sum(1 for i in draft if i in have)
        print(f"draft vocab: {inside}/{len(draft)} draft ids inside the head subset ({len(draft) - inside} outside)")
        return 0

    return 0


if __name__ == "__main__":
    sys.exit(main())
