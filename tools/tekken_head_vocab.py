"""Offline Tekken v15 (262,144 vocab) shortlist table builder (tools/tekken_head_vocab.py).

Generates headerless little-endian int32 token ID blobs compatible with:
  - strata-nemochonk-pr: --head-vocab <file> / --mtp-draft-vocab <file>
  - UnbiasedHalo QFN:    --head-vocab <file> (same HeadSubset format as tools/head_vocab.py)

Priority order (fills up to --size, default 32768):
  0. Always kept: all special/control tokens (0..num_special_tokens-1) and all 256 single-byte tokens.
  1. Code / JSON / tool-syntax priority: pure printable-ASCII/whitespace tokens matching JSON/code/tool
     delimiters, indentation, and high-frequency schema/control keywords (ranked by Tekken merge rank).
  2. Optional --corpus frequency boost (simple greedy token-byte matching / pre-tokenized ids if provided).
  3. Tekken v15 merge-frequency rank order: printable ASCII tokens first, then remaining vocab by rank.

The output file is strictly ascending, unique, little-endian int32 IDs in [0, vocab_size).

Examples:
  python3 tools/tekken_head_vocab.py --tekken tekken.json --size 32768 --out head_vocab_tekken_32k.bin --stats
  python3 tools/tekken_head_vocab.py --tekken tekken.json --size 16384 --out draft_vocab_tekken_16k.bin --stats
  python3 tools/tekken_head_vocab.py --gguf model.gguf --size 32768 --out head_vocab_tekken_32k.bin --verify head_vocab_tekken_32k.bin
"""
from __future__ import annotations

import argparse
import base64
import json
import sys
from array import array
from pathlib import Path
from typing import Sequence

SYNTAX_CHARS = frozenset("{}[]():;,.\"'`\\/@#$%^&*+=<>!?|~-_\t\n\r")
TOOL_CODE_KEYWORDS = frozenset({
    "true", "false", "null", "none", "None", "True", "False",
    "def", "class", "return", "import", "from", "const", "let", "var",
    "function", "if", "else", "elif", "for", "while", "try", "except",
    "catch", "finally", "async", "await", "yield", "break", "continue",
    "struct", "enum", "impl", "pub", "fn", "auto", "void", "int", "float",
    "double", "bool", "string", "str", "list", "dict", "map", "vec",
    "name", "arguments", "parameters", "type", "properties", "required",
    "description", "tool", "tools", "call", "calls", "result", "results",
    "error", "status", "message", "content", "role", "system", "user",
    "assistant", "json", "id", "value", "key", "data", "items", "output",
    "input", "index", "count", "size", "length", "path", "file", "line",
})


def le_bytes(ids: Sequence[int]) -> bytes:
    """Serialize token IDs as headerless little-endian int32 bytes."""
    a = array("i", ids)
    assert a.itemsize == 4, f"expected 4-byte int32, got {a.itemsize}"
    if sys.byteorder != "little":
        a.byteswap()
    return a.tobytes()


def le_ids(data: bytes) -> list[int]:
    """Deserialize headerless little-endian int32 bytes."""
    if len(data) == 0 or (len(data) % 4) != 0:
        raise ValueError(f"invalid shortlist blob size {len(data)} (expected positive multiple of 4)")
    a = array("i")
    a.frombytes(data)
    assert a.itemsize == 4, f"expected 4-byte int32, got {a.itemsize}"
    if sys.byteorder != "little":
        a.byteswap()
    return list(a)


def is_printable_ascii_ws(raw: bytes) -> bool:
    return bool(raw) and all((0x20 <= b <= 0x7E) or b in (0x09, 0x0A, 0x0D) for b in raw)


def is_syntax_priority(raw: bytes) -> bool:
    """True for ASCII tokens that carry JSON/code/tool syntax, indentation, or schema keywords."""
    if not is_printable_ascii_ws(raw):
        return False
    text = raw.decode("ascii")
    stripped = text.strip()
    if not stripped:
        # Whitespace / indentation tokens (spaces, tabs, newlines).
        return True
    if any(ch in SYNTAX_CHARS for ch in text):
        return True
    if stripped in TOOL_CODE_KEYWORDS:
        return True
    return False


def load_tekken_json(path: Path) -> tuple[list[bytes], int, int]:
    """Return (token_bytes_by_id, num_special_tokens, vocab_size) from a Mistral tekken.json file."""
    obj = json.loads(path.read_text(encoding="utf-8"))
    cfg = obj.get("config", {})
    n_special = int(cfg.get("default_num_special_tokens", 1000))
    n_vocab = int(cfg.get("default_vocab_size", 0))
    vocab_entries = obj.get("vocab", [])
    special_entries = obj.get("special_tokens", [])

    if n_vocab <= 0:
        n_vocab = n_special + len(vocab_entries)
    tokens: list[bytes] = [b""] * n_vocab

    for sp in special_entries:
        rank = int(sp.get("rank", -1))
        tok_str = sp.get("token_str", "")
        if 0 <= rank < n_vocab:
            tokens[rank] = tok_str.encode("utf-8")

    for entry in vocab_entries:
        rank = int(entry.get("rank", -1))
        tid = n_special + rank
        if 0 <= tid < n_vocab:
            b64 = entry.get("token_bytes")
            if b64 is not None:
                tokens[tid] = base64.b64decode(b64)
            elif "token_str" in entry:
                tokens[tid] = entry["token_str"].encode("utf-8")
    return tokens, n_special, n_vocab


def _build_unicode_to_byte() -> dict[str, int]:
    """Inverse GPT-2 byte-level BPE unicode map (256 printable chars -> raw bytes 0..255)."""
    bs = list(range(0x21, 0x7F)) + list(range(0xA1, 0xAD)) + list(range(0xAE, 0x100))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


UNICODE_TO_BYTE = _build_unicode_to_byte()


def decode_gguf_token(tok: object, token_type: int | None, is_gpt2_bpe: bool) -> bytes:
    """Decode a GGUF tokenizer.ggml.tokens entry to its raw token bytes."""
    if isinstance(tok, (bytes, bytearray)):
        return bytes(tok)
    s = str(tok)
    # Control / user-defined / unused special tokens keep their literal UTF-8 text.
    if token_type in (3, 4, 5):
        return s.encode("utf-8")
    if is_gpt2_bpe and s and all(ch in UNICODE_TO_BYTE for ch in s):
        return bytes(UNICODE_TO_BYTE[ch] for ch in s)
    if token_type == 6 and len(s) == 6 and s.startswith("<0x") and s.endswith(">"):
        try:
            return bytes([int(s[3:5], 16)])
        except ValueError:
            pass
    return s.encode("utf-8")


def load_gguf_vocab(path: Path) -> tuple[list[bytes], int, int]:
    """Return (token_bytes_by_id, num_special_tokens, vocab_size) from a GGUF file."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import gguf_reader as GR  # type: ignore

    gf = GR.GGUFFile(path)
    md = gf.metadata
    raw_tokens = md.get("tokenizer.ggml.tokens")
    if not raw_tokens:
        raise ValueError(f"{path}: missing tokenizer.ggml.tokens metadata")
    token_types = md.get("tokenizer.ggml.token_type")
    model = md.get("tokenizer.ggml.model")
    is_gpt2_bpe = model in ("gpt2", "bpe")
    n_vocab = len(raw_tokens)
    tokens: list[bytes] = []
    n_special = 0
    for i, t in enumerate(raw_tokens):
        tt = int(token_types[i]) if token_types is not None and i < len(token_types) else None
        tokens.append(decode_gguf_token(t, tt, is_gpt2_bpe))
        if tt in (3, 4):
            n_special = max(n_special, i + 1)
    if n_special == 0:
        n_special = min(1000, n_vocab)
    return tokens, n_special, n_vocab


def build_shortlist(
    tokens: Sequence[bytes],
    num_special: int,
    target_size: int,
    syntax_boost_cutoff: int = 131072,
    corpus_ids: Sequence[int] | None = None,
    include_non_ascii_after_ascii: bool = True,
) -> list[int]:
    """Select up to `target_size` token IDs and return them sorted ascending and unique.

    Priority tiers:
      0. Special/control tokens [0, num_special) + all 256 single-byte fallback tokens.
      1. High-frequency ASCII code/JSON/tool-syntax tokens (rank ID < syntax_boost_cutoff).
      2. Optional corpus token IDs (ordered by descending frequency).
      3. Remaining printable ASCII tokens in Tekken merge-frequency rank order.
      4. Remaining vocab tokens in Tekken merge-frequency rank order (if enabled).
    """
    n_vocab = len(tokens)
    if n_vocab <= 0:
        raise ValueError("vocabulary is empty")
    if target_size <= 0:
        raise ValueError(f"target_size must be positive, got {target_size}")
    target = min(target_size, n_vocab)

    selected: list[int] = []
    seen: set[int] = set()

    def add(tid: int) -> bool:
        if tid in seen or tid < 0 or tid >= n_vocab:
            return False
        seen.add(tid)
        selected.append(tid)
        return True

    # Tier 0a: special/control tokens
    for tid in range(min(num_special, n_vocab)):
        if len(selected) >= target:
            return sorted(selected)
        add(tid)

    # Tier 0b: single-byte fallback tokens (all 256 bytes reachable)
    covered_bytes: set[int] = set()
    for tid in range(n_vocab):
        if len(selected) >= target:
            return sorted(selected)
        raw = tokens[tid]
        if len(raw) == 1 and raw[0] not in covered_bytes:
            covered_bytes.add(raw[0])
            add(tid)

    # Tier 1: code / JSON / tool-syntax ASCII tokens (within top merge-rank cutoff first)
    syntax_hi: list[int] = []
    ascii_rest: list[int] = []
    non_ascii: list[int] = []
    for tid in range(n_vocab):
        if tid in seen:
            continue
        raw = tokens[tid]
        if is_printable_ascii_ws(raw):
            if tid < syntax_boost_cutoff and is_syntax_priority(raw):
                syntax_hi.append(tid)
            else:
                ascii_rest.append(tid)
        else:
            non_ascii.append(tid)

    for tid in syntax_hi:
        if len(selected) >= target:
            return sorted(selected)
        add(tid)

    # Tier 2: optional corpus frequency boost
    if corpus_ids:
        for tid in corpus_ids:
            if len(selected) >= target:
                return sorted(selected)
            add(tid)

    # Tier 3: remaining printable ASCII tokens in Tekken merge-frequency rank order
    for tid in ascii_rest:
        if len(selected) >= target:
            return sorted(selected)
        add(tid)

    # Tier 4: remaining tokens (multilingual/UTF-8 multi-byte) in merge-frequency order
    if include_non_ascii_after_ascii:
        for tid in non_ascii:
            if len(selected) >= target:
                return sorted(selected)
            add(tid)

    return sorted(selected)


def verify_blob(path: Path, n_vocab: int, expected: list[int] | None = None) -> tuple[bool, str]:
    if not path.exists():
        return False, f"{path} does not exist"
    try:
        ids = le_ids(path.read_bytes())
    except ValueError as exc:
        return False, str(exc)
    if not ids:
        return False, "empty shortlist"
    for i, tid in enumerate(ids):
        if tid < 0 or tid >= n_vocab:
            return False, f"id {tid} at index {i} out of range [0, {n_vocab})"
        if i > 0 and tid <= ids[i - 1]:
            kind = "duplicate" if tid == ids[i - 1] else "unsorted"
            return False, f"{kind} id {tid} at index {i} (prev={ids[i - 1]})"
    if expected is not None and ids != expected:
        return False, f"mismatch vs rebuilt shortlist (file={len(ids)}, expected={len(expected)})"
    return True, f"verify OK: {len(ids)} ids (min={ids[0]}, max={ids[-1]})"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--tekken", type=Path, help="Path to Mistral tekken.json")
    src.add_argument("--gguf", type=Path, help="Path to model GGUF shard with tokenizer.ggml.tokens")
    ap.add_argument("--size", type=int, default=32768, help="Target shortlist size (default: 32768)")
    ap.add_argument("--syntax-cutoff", type=int, default=131072,
                    help="Max token ID eligible for syntax/code/JSON priority boost (default: 131072)")
    ap.add_argument("--ascii-only", action="store_true",
                    help="Do not backfill non-ASCII tokens after exhausting printable ASCII")
    ap.add_argument("--corpus-ids", type=Path,
                    help="Optional headerless little-endian int32 frequency-ordered token IDs to boost")
    ap.add_argument("--out", type=Path, help="Output headerless little-endian int32 .bin file")
    ap.add_argument("--stats", action="store_true", help="Print tier and bandwidth-reduction statistics")
    ap.add_argument("--verify", type=Path, help="Verify an existing .bin shortlist against the built table")
    args = ap.parse_args(argv)

    if args.tekken is not None:
        tokens, n_special, n_vocab = load_tekken_json(args.tekken)
    else:
        tokens, n_special, n_vocab = load_gguf_vocab(args.gguf)

    corpus_ids = le_ids(args.corpus_ids.read_bytes()) if args.corpus_ids else None
    ids = build_shortlist(
        tokens,
        n_special,
        args.size,
        syntax_boost_cutoff=args.syntax_cutoff,
        corpus_ids=corpus_ids,
        include_non_ascii_after_ascii=not args.ascii_only,
    )

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_bytes(le_bytes(ids))
        print(f"wrote {args.out}: {len(ids)} ids ({len(ids) * 4} bytes)")

    if args.stats:
        n_ascii = sum(1 for i in ids if is_printable_ascii_ws(tokens[i]))
        n_syntax = sum(1 for i in ids if is_syntax_priority(tokens[i]))
        n_tail = sum(1 for i in ids if i >= 65536)
        n_spec = sum(1 for i in ids if i < n_special)
        ratio = n_vocab / len(ids) if ids else 0.0
        print(
            f"vocab={n_vocab} shortlist={len(ids)} ({100.0 * len(ids) / n_vocab:.2f}%, {ratio:.2f}x BW cut) "
            f"special={n_spec} ascii={n_ascii} syntax={n_syntax} tail_gt_65k={n_tail}"
        )

    if args.verify is not None:
        ok, msg = verify_blob(args.verify, n_vocab, expected=ids if args.out is None else None)
        print(msg, file=sys.stdout if ok else sys.stderr)
        return 0 if ok else 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
