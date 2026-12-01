#!/usr/bin/env python3
"""Mutant driver for the head-vocab arm harness: build the negative controls for check_no_arg_guard.py, or die.

    make_mutant.py file  <variant> <src-file> <dst-file>      mutate one file
    make_mutant.py tree  <variant> <correctness-dir> <dst-dir>  mirrored throwaway tree with one mutant inside
    make_mutant.py battery <correctness-dir> <dst-dir> [jig]   target tree + every mutant tree, prints the jig
    make_mutant.py list                                       variants and what each one deletes

Variants (each names the guard it removes):

    check-guard-stripped  check_head_vocab_arm.py -> the pre-fix shape: no argument guard at all, just
                          `stub = Path(sys.argv[-1]).resolve()` + `os.chmod(stub, 0o755)`, so a refused run
                          chmods the file it was handed and execs a harness.
    check-chmod-in-place  check_head_vocab_arm.py -> argument guard KEPT, but the exec bit is set on the
                          CALLER's stub instead of on the copy made in its temp dir: the partial fix that
                          still leaves a mode diff in a tracked tree on the SUCCESS path.
    runner-engine-guard   ik2_head_vocab_arm.py -> the BEGIN/END ENGINE GUARD block deleted, so the runner
                          will exec its own harness or a path that does not exist.

A mutant is always a whole mirrored tree (bench/correctness/{ik2_head_vocab_arm.py,
ik2_head_vocab_parity.py, head-vocab-arm-check/*} at 0o644): a lone mutated file makes the verifier bail out
for missing siblings, and that exit names nothing - a false kill, not a catch. Every mutation is checked
before it is written: the region must exist in the source, the text must change, and the deleted guard must
actually be gone. A driver that silently wrote a non-mutant would make the jig's negative control vacuous, so
it exits 1 with MUTANT ERROR instead.
"""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

CHECK = "check_head_vocab_arm.py"
RUNNER = "ik2_head_vocab_arm.py"
VERIFIER = "check_no_arg_guard.py"
GUARD_BEGIN = "    # BEGIN ENGINE GUARD"
GUARD_END = "    # END ENGINE GUARD\n"
COPY_BLOCK = ('        stub_exe = root / f"stub-engine{stub.suffix}"\n'
              "        shutil.copyfile(stub, stub_exe)\n"
              "        os.chmod(stub_exe, 0o755)\n")
TREE_MARKER = ".hv-mutant-tree"
REL = {RUNNER: RUNNER, CHECK: f"head-vocab-arm-check/{CHECK}"}
MIRROR = (RUNNER, "ik2_head_vocab_parity.py",
          f"head-vocab-arm-check/{CHECK}", f"head-vocab-arm-check/{VERIFIER}",
          "head-vocab-arm-check/make_mutant.py",
          "head-vocab-arm-check/stub_engine_good.py", "head-vocab-arm-check/stub_engine_b1.py")


class MutantError(Exception):
    """The source does not have the shape this variant deletes. Never write a non-mutant."""


def strip_check_guard(text: str) -> str:
    start_mark, end_mark = "    args = sys.argv[1:]\n", "    fails = []\n"
    if start_mark not in text or end_mark not in text:
        raise MutantError(f"{CHECK}: both argument-guard markers must be present (already a mutant?)")
    start, end = text.index(start_mark), text.index(end_mark)
    if start >= end:
        raise MutantError(f"{CHECK}: the argument-guard markers are out of order")
    return (text[:start] + "    stub = Path(sys.argv[-1]).resolve()\n    os.chmod(stub, 0o755)\n"
            + text[end:])


def chmod_in_place(text: str) -> str:
    if COPY_BLOCK not in text:
        raise MutantError(f"{CHECK}: the copy-then-chmod block is not present (already a mutant?)")
    return text.replace(COPY_BLOCK, "        stub_exe = stub\n        os.chmod(stub, 0o755)\n", 1)


def strip_engine_guard(text: str) -> str:
    if GUARD_BEGIN not in text or GUARD_END not in text:
        raise MutantError(f"{RUNNER}: no ENGINE GUARD block to delete (already a mutant?)")
    start, end = text.index(GUARD_BEGIN), text.index(GUARD_END) + len(GUARD_END)
    if start >= end:
        raise MutantError(f"{RUNNER}: the ENGINE GUARD markers are out of order")
    return text[:start] + text[end:]


# variant -> (file it mutates, mutator, the text that must NOT survive, one-line meaning)
VARIANTS = {
    "check-guard-stripped": (CHECK, strip_check_guard, "if len(args) != 1",
                             "the whole argument guard; chmod of argv[-1] back in place"),
    "check-chmod-in-place": (CHECK, chmod_in_place, "shutil.copyfile(stub, stub_exe)",
                             "argument guard kept; exec bit set on the caller's stub, not on a copy"),
    "runner-engine-guard": (RUNNER, strip_engine_guard, "engine_refusal(a.engine)",
                            "the runner's --engine refusal: it will exec its own harness again"),
}


def mutate(variant: str, text: str) -> str:
    _, change, gone, _ = VARIANTS[variant]
    out = change(text)
    if out == text:
        raise MutantError(f"{variant}: the mutation changed nothing")
    if gone in out:
        raise MutantError(f"{variant}: {gone!r} survived - the mutant is not a mutant")
    return out


def mirror_tree(variant: str | None, corr: Path, dst: Path) -> Path:
    """Copy the mirrored harness tree to <dst>/bench/correctness at 0o644, optionally mutating one file."""
    if not corr.is_dir():
        raise MutantError(f"no such correctness dir: {corr}")
    absent = [rel for rel in MIRROR if not (corr / rel).is_file()]
    if absent:
        raise MutantError(f"{corr} is not a complete mirrored tree; missing " + ", ".join(absent))
    if dst.exists():
        if not (dst / TREE_MARKER).is_file():
            raise MutantError(f"refusing to replace {dst}: it has no {TREE_MARKER} marker (not my output)")
        shutil.rmtree(dst)
    body = dst / "bench" / "correctness"
    for rel in MIRROR:
        (body / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(corr / rel, body / rel)
        os.chmod(body / rel, 0o644)
    if variant is not None:
        target = body / REL[VARIANTS[variant][0]]
        target.write_text(mutate(variant, target.read_text()))
    (dst / TREE_MARKER).write_text(
        "throwaway fixture for head-vocab-arm-check/" + VERIFIER + "; variant="
        + ("none (target tree, nothing mutated)" if variant is None else variant) + "\n"
        "safe to delete; regenerated by make_mutant.py\n")
    return body / "head-vocab-arm-check" / CHECK


def main(argv: list[str]) -> int:
    if len(argv) >= 1 and argv[0] in ("-h", "--help"):
        argv = ["list"]
    cmd = argv[0] if argv else "list"
    if cmd == "list":
        for name in sorted(VARIANTS):
            print(f"{name:24s} mutates {VARIANTS[name][0]:26s} deletes {VARIANTS[name][3]}")
        return 0
    try:
        if cmd == "file":
            variant, src, dst = argv[1], Path(argv[2]), Path(argv[3])
            if variant not in VARIANTS:
                raise MutantError(f"unknown variant {variant!r}; make_mutant.py list")
            if not src.is_file():
                raise MutantError(f"no such source file: {src}")
            out = mutate(variant, src.read_text())
            dst.write_text(out)
            print(f"mutant: {dst}  {VARIANTS[variant][3]}  ({len(src.read_text())} -> {len(out)} B)")
            return 0
        if cmd == "tree":
            variant, corr, dst = argv[1], Path(argv[2]), Path(argv[3])
            if variant not in VARIANTS:
                raise MutantError(f"unknown variant {variant!r}; make_mutant.py list")
            check = mirror_tree(variant, corr, dst)
            print(f"tree:   {dst}  variant={variant}\njig-target: {check}")
            return 0
        if cmd == "battery":
            corr, dst = Path(argv[1]), Path(argv[2])
            jig = argv[3] if len(argv) > 3 else "run_jig.py"
            verifier = Path(__file__).resolve().parent / VERIFIER
            target = mirror_tree(None, corr, dst / "target")
            print(f"target: {target}")
            for name in sorted(VARIANTS):
                neg = mirror_tree(name, corr, dst / name)
                print(f"python3 {jig} --verifier {verifier} --target {target} --neg-control {neg} "
                      f"--timeout 300")
            return 0
    except (MutantError, IndexError) as exc:
        if isinstance(exc, IndexError):
            print(__doc__.rstrip())
            print("MUTANT ERROR: not enough arguments for that subcommand")
            return 1
        print(f"MUTANT ERROR: {exc}")
        return 1
    print(f"MUTANT ERROR: unknown subcommand {cmd!r}")
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
