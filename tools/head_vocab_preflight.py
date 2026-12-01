"""Subset pre-flight for --head-vocab launch lines (tools/head_vocab_preflight.py).

Validates a headerless int32 vocabulary-id file the SAME WAY the engine validates
it at startup (src/core/head_subset.cpp), plus the provenance pins an installer
holds for one named artifact: byte size, id count and sha256.  Run this before
anything spawns an engine — the engine does refuse the same content at load, but
a refused start costs a full model load, and a subset that silently widened the
head would be worse than a refusal.  Nothing here needs a GPU, a model or a
tokenizer; only the standard library.

Checks, in engine order:
  1. the file opens, and its size is a positive multiple of 4
     (head_subset.cpp:44 — "is not a positive multiple of 4");
  2. every id lies in [0, vocab)                (head_subset.cpp:70);
  3. ids are strictly ascending, no duplicates   (head_subset.cpp:74-83);
  4. optional pins: --expect-size, --expect-ids, --expect-sha256.

With --row-bytes the pass line also prints the compact head's expected resident
size, computed exactly as NativeHead::apply_subset does (sub_bytes_ = row_bytes *
rows, src/core/native_head.cpp:221) — the same figure the engine's
"strata: head subset:" stderr line reports through weight_bytes().

Exit codes: 0 pass, 1 structural/content failure, 2 pin mismatch, 3 usage.

    python3 tools/head_vocab_preflight.py head.bin --vocab 248320 --row-bytes 2720
    python3 tools/head_vocab_preflight.py head.bin --vocab 248320 \
        --expect-ids 130868 --expect-size 523472 --expect-sha256 <hex>
    python3 tools/head_vocab_preflight.py --self-test
"""
from __future__ import annotations

import argparse
import hashlib
import struct
import sys
import tempfile
from pathlib import Path

MIB = 1024.0 * 1024.0


def check_subset(path: str, vocab: int) -> tuple[list[int] | None, str]:
    """Mirror HeadSubset::load_file/load_ids; return (ids, "") or (None, message).

    The messages are the engine's own strings, so a file rejected here says the
    same thing it would have said inside the engine.
    """
    p = Path(path)
    try:
        data = p.read_bytes()
    except OSError:
        return None, f"head_vocab: cannot open {path}"
    if len(data) <= 0 or (len(data) % 4) != 0:
        return None, (
            f"head_vocab: {path}: file size {len(data)} is not a positive multiple of 4 "
            "(expected a headerless int32 id array)"
        )
    ids = list(struct.unpack("<%di" % (len(data) // 4), data))
    if not ids:
        return None, "head_vocab: the subset is empty (a head must have at least one row)"
    for i, one in enumerate(ids):
        if one < 0 or one >= vocab:
            return None, f"head_vocab: id {one} at position {i} is out of range [0, {vocab})"
        if i == 0:
            continue
        if one == ids[i - 1]:
            return None, f"head_vocab: duplicate id {one} at position {i}"
        if one < ids[i - 1]:
            return None, (
                f"head_vocab: ids are not strictly ascending (position {i}: {ids[i - 1]} >= {one})"
            )
    return ids, ""


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def preflight(args: argparse.Namespace) -> int:
    ids, err = check_subset(args.subset, args.vocab)
    if ids is None:
        print(f"head_vocab_preflight: {args.subset}: {err}", file=sys.stderr)
        return 1
    size = Path(args.subset).stat().st_size
    if args.expect_size is not None and size != args.expect_size:
        print(
            f"head_vocab_preflight: {args.subset}: size {size} != pinned {args.expect_size} bytes",
            file=sys.stderr,
        )
        return 2
    if args.expect_ids is not None and len(ids) != args.expect_ids:
        print(
            f"head_vocab_preflight: {args.subset}: id count {len(ids)} != pinned {args.expect_ids}",
            file=sys.stderr,
        )
        return 2
    if args.expect_sha256 is not None:
        got = sha256_file(args.subset)
        if got != args.expect_sha256:
            print(
                f"head_vocab_preflight: {args.subset}: sha256 {got} != pinned {args.expect_sha256}",
                file=sys.stderr,
            )
            return 2
    print(
        "head_vocab_preflight: OK %s: %d ids of %d vocab (%.2f%%), %d bytes, strictly ascending"
        % (args.subset, len(ids), args.vocab, 100.0 * len(ids) / args.vocab, size)
    )
    if args.row_bytes:
        sub_mib = len(ids) * args.row_bytes / MIB
        full_mib = args.vocab * args.row_bytes / MIB
        print(
            "head_vocab_preflight: expected compact head %.1f MiB resident "
            "(full head %.1f MiB at %d B rows, saving %.1f MiB) — counter: the engine's "
            '"strata: head subset:" line prints NativeHead::weight_bytes()'
            % (sub_mib, full_mib, args.row_bytes, full_mib - sub_mib)
        )
    return 0


def self_test() -> int:
    """Build good and corrupt fixtures in a temp dir; every bad one must be caught."""
    failures = 0
    with tempfile.TemporaryDirectory(prefix="hv-preflight-") as td:
        td_path = Path(td)

        def fixture(name: str, payload: bytes) -> str:
            p = td_path / name
            p.write_bytes(payload)
            return str(p)

        def pack(ids: list[int]) -> bytes:
            return struct.pack("<%di" % len(ids), *ids)

        good = fixture("good.bin", pack([0, 1, 7, 4096]))
        good_shas = sha256_file(good)

        def expect(name: str, want_rc: int, rc: int, err: str, needle: str) -> None:
            nonlocal failures
            ok = rc == want_rc and (not needle or needle in err)
            print(("PASS " if ok else "FAIL ") + name + ("" if ok else f" (rc={rc} err={err!r})"))
            if not ok:
                failures += 1

        ids, err = check_subset(good, 4097)
        expect("valid subset passes", 0 if ids is not None else 1, 0 if ids is not None else 1, err, "")
        ids, err = check_subset(str(td_path / "absent.bin"), 4097)
        expect("missing path", 1, 1 if ids is None else 0, err, "cannot open")
        empty = fixture("empty.bin", b"")
        ids, err = check_subset(empty, 4097)
        expect("empty file", 1, 1 if ids is None else 0, err, "not a positive multiple of 4")
        odd = fixture("odd.bin", b"\x01\x00\x00\x00\x02")
        ids, err = check_subset(odd, 4097)
        expect("size not a multiple of 4", 1, 1 if ids is None else 0, err, "not a positive multiple of 4")
        oor = fixture("oor.bin", pack([0, 1, 2147483647]))
        ids, err = check_subset(oor, 4097)
        expect("out-of-range id", 1, 1 if ids is None else 0, err, "out of range [0, 4097)")
        neg = fixture("neg.bin", pack([0, -1, 2]))
        ids, err = check_subset(neg, 4097)
        expect("negative id", 1, 1 if ids is None else 0, err, "out of range")
        dup = fixture("dup.bin", pack([0, 1, 1, 2]))
        ids, err = check_subset(dup, 4097)
        expect("duplicate id", 1, 1 if ids is None else 0, err, "duplicate id 1 at position 2")
        desc = fixture("desc.bin", pack([5, 3]))
        ids, err = check_subset(desc, 4097)
        expect("not ascending", 1, 1 if ids is None else 0, err, "not strictly ascending")
        ns = argparse.Namespace(
            subset=good, vocab=4097, expect_size=len(good_shas) + 19,
            expect_ids=None, expect_sha256=None, row_bytes=0,
        )
        ns.expect_size = None
        rc = preflight(ns)
        expect("pins-off exit", 0, rc, "", "")
        ns.expect_size, ns.expect_ids, ns.expect_sha256 = 16, 4, good_shas
        rc = preflight(ns)
        expect("good pins pass", 0, rc, "", "")
        ns.expect_sha256 = "0" * 64
        rc = preflight(ns)
        expect("sha pin mismatch", 2, rc, "", "")
        ns.expect_sha256 = good_shas
        ns.expect_ids = 3
        rc = preflight(ns)
        expect("id-count pin mismatch", 2, rc, "", "")
    print("head_vocab_preflight self-test: %d failure(s)" % failures)
    return 1 if failures else 0


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("subset", nargs="?", help="headerless int32 vocabulary-id file")
    ap.add_argument("--vocab", type=int, default=0, help="the model's n_vocab (output.weight ne1)")
    ap.add_argument("--expect-size", type=int, help="pin: exact file size in bytes")
    ap.add_argument("--expect-ids", type=int, help="pin: exact id count")
    ap.add_argument("--expect-sha256", help="pin: exact file sha256 (hex)")
    ap.add_argument("--row-bytes", type=int, default=0, help="head row size; prints the expected resident MiB")
    ap.add_argument("--self-test", action="store_true", help="run the built-in fixture suite")
    args = ap.parse_args(argv)
    if args.self_test:
        return self_test()
    if not args.subset or args.vocab <= 0:
        print("head_vocab_preflight: a subset path and --vocab N are required (see --help)", file=sys.stderr)
        return 3
    return preflight(args)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
