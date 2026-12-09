#!/usr/bin/env python3
"""Jig verifier: every `path:line` citation this release's docs and A/B tools make must point at what it names.

    check_doc_citations.py <repo-root>

Round one of v0.3.4 shipped a report whose figures did not reproduce, and two of its citations pointed at the wrong
line: `kBeside` was cited at src/poly/engine.cpp:317 when it lives at :297 (:317 is the reserve comment), and the
harness blamed `src/poly/main.cpp:1185` for a 32-token cap that does not exist in the engine. Those are not typing
mistakes, they are claims about code that stopped being true and nobody noticed, and a doc review only catches the
ones somebody happens to look up.

So the citations are a gate. Three things have to hold, and each fails with the citation named:

  1. every `file.ext:NNN` (or `:NNN-NNN`, or a bare ``:NNN`` continuation, which resolves against the last real path
     in that file) found in the tracked files below appears in EXPECT;
  2. every row in EXPECT is still cited by one of those files - a row nobody cites is a row that has rotted;
  3. the cited line (or any line in the cited range) contains what the doc says is there, matched with the row's
     regex.

A citation to a path that exists only upstream - `engine/...` or `terminal/...`, the layout move of 4058aa782 - is
skipped and counted, because this repository does not contain those files; a typo in a path this repository SHOULD
contain is a SETUP ERROR, never a pass.

`FAIL: <invariant>` on a violation; `SETUP ERROR:` (exit 3) when the tree is missing something the check needs;
`PASS:` with the counts.
"""
from __future__ import annotations

import pathlib
import re
import sys

# Files whose citations are checked. These are the v0.3.4 docs plus the A/B tools whose comments cite engine lines;
# the wider corpus is not this release's claim to keep honest.
SOURCES = (
    "README.md",
    "docs/ENGINEERING_NOTES.md",
    "docs/RELEASE_SOP.md",
    "docs/POLY-POLY9-SYNC.md",
    "docs/TEST_REQUESTS.md",
    "UPSTREAM.md",
    "bench/ab/README.md",
    "bench/ab/uma_room.py",
    "bench/ab/check_uma_room.py",
    "bench/ab/ab_run.py",
    "tools/check_win_shim_guard.py",
)

# (file, first line, last line, what must appear in that range).  One row per citation the docs make, and the row IS
# the claim: when code moves, either the doc moves with it or this gate says so on the machine that changed it.
EXPECT: tuple[tuple[str, int, int, str], ...] = (
    # the Windows legacy-macro fix: the identifiers <minwindef.h> would blank out
    ("src/poly/main.cpp", 1245, 1245, r"const bool far"),
    ("src/poly/conversations_test.cpp", 66, 66, r"int64_t far"),
    ("src/ik2/ik2_kernels.cu", 1421, 1421, r"const bool near"),
    ("src/ik2/ik2_kernels.cu", 1973, 1973, r"const bool near"),
    ("src/ik2/ik2_kernels.cu", 5509, 5509, r"const bool near"),
    ("src/ik2/ik2_rdna.inc", 560, 560, r"const bool near"),
    ("src/kernels/sampler_parity.cpp", 870, 870, r"const bool near"),
    ("src/prefill/moe_fused_iq.cu", 1460, 1460, r"#define STRATA_F16_LAUNCH"),
    ("src/kernels/cuda/verify_kernels.cu", 395, 395, r"template<bool OUT>"),
    # what --top-probs actually does (and does not) do
    ("src/poly/main.cpp", 928, 928, r"void print_top\("),
    ("src/poly/main.cpp", 928, 941, r"std::min\(n, n_vocab\)"),
    ("src/poly/main.cpp", 931, 931, r"std::min\(n, n_vocab\)"),
    ("src/poly/main.cpp", 1185, 1185, r'"--top-probs"'),
    ("src/poly/main.cpp", 1205, 1208, r"--help"),
    ("src/poly/main.cpp", 1211, 1213, r"return 2"),
    # the producers the A/B harness reads, and the memory numbers its guard mirrors
    ("src/core/verify.cpp", 3331, 3331, r"Verifier::window_logprobs"),
    ("src/poly/engine.cpp", 297, 297, r"kBeside"),
    ("src/poly/engine.cpp", 304, 304, r"kBeside"),
    ("src/poly/engine.cpp", 322, 325, r"default_reserve_mib"),
    ("src/poly/engine.cpp", 1168, 1168, r"ram_tight_"),
    ("src/ik2/ik2_main.cu", 6375, 6375, r"8 << 30"),
    # the isa_guard registration: the library, not the binary
    ("CMakeLists.txt", 2076, 2077, r"strata_kernels_cpu"),
    # README.md and docs/ENGINEERING_NOTES.md technical citations
    ("src/kernels/cuda/loop_adapter.cu", 1023, 1023, r"bool loop_adapter_set_passes\("),
    ("src/core/verify.cpp", 4210, 4210, r"loop_adapter_set_passes\("),
    ("frontend/strata_context.cpp", 1535, 1535, r"loop_passes"),
    ("include/strata/artifact/gguf_reader.hpp", 406, 406, r"void release_uploaded_pages\(\) const"),
    ("src/kernels/cuda/qsa_decode_attn.cu", 360, 360, r"attn_chunk_wmma_i8_body\("),
    ("src/kernels/cuda/qsa_decode_attn.cu", 657, 657, r"bool decode_wmma_attn\(\)"),
    ("src/core/arch_defaults.cpp", 51, 51, r"STRATA_QSA_DECODE_WMMA"),
    ("src/core/arch_defaults.cpp", 58, 58, r"STRATA_SH_STREAM"),
    ("src/prefill/gdn_chunk_wmma.cuh", 14, 14, r"#define STRATA_GDN64_WMMA 1"),
    ("src/program/generate.cpp", 14808, 14808, r"STRATA_SUFFIX_HYST"),
    ("src/core/mtp.cpp", 1220, 1220, r"native_expert_grouped\("),
    ("src/core/mtp.cpp", 1709, 1709, r"sfx_tok0 < 0"),
    ("include/strata/core/geometry.hpp", 23, 23, r"struct ModelGeometry"),
    ("src/ik2/ik2_rdna.inc", 96, 96, r"Ws\[kRmBN \* kRmLd\]"),
    ("src/ik2/ik2_rdna.inc", 275, 275, r"experts_rdna_reg32_kernel\("),
    ("src/kernels/cuda/fused_gr.cu", 622, 622, r"gr_down_v3_kernel\("),
    ("src/kernels/cuda/fused_gr.cu", 681, 681, r"#pragma unroll 1"),
)

# Paths that only exist upstream (the post-4058aa782 layout, and the submodule): counted, never resolved.
UPSTREAM_ONLY = re.compile(r"^(engine|terminal|app)/|^(third_party|tools/hip/build_windows\.bat)")

# One pass, in document order: a `path:line` sets the file that a following `:line` resolves against - which is how
# the prose cites one file several times ("`src/poly/engine.cpp:297`, applied at `:304`").  The short form has to be
# in backticks, which is what separates a citation from a Python slice (`s[:400]`), a JSON field
# ({"top_k":32}) and a `host:port`.
TOKEN = re.compile(
    r"(?P<file>[A-Za-z0-9_./-]+\.(?:cpp|hpp|cuh|cu|inc|py|txt))(?::(?P<a>\d+)(?:-(?P<b>\d+))?)?"
    r"|`:(?P<c>\d+)(?:-(?P<d>\d+))?`")


def fail(msg: str) -> int:
    print(f"FAIL: {msg}")
    return 1


def setup(msg: str) -> int:
    print(f"SETUP ERROR: {msg}")
    return 3


def citations(root: pathlib.Path) -> tuple[list[tuple[str, str, int, int]], int, list[str]]:
    """Every (source, file, first, last) citation in the tracked files, how many were upstream-only, and what broke."""
    found: list[tuple[str, str, int, int]] = []
    problems: list[str] = []
    upstream = 0
    for rel in SOURCES:
        path = root / rel
        if not path.is_file():
            return [], 0, [f"tracked source missing: {rel}"]
        text = path.read_text(encoding="utf-8")
        last_file = None
        for m in TOKEN.finditer(text):
            if m.group("file"):
                f = m.group("file")
                if m.group("a") is None:
                    last_file = f                  # names a file, cites no line: only sets the resolution target
                    continue
                if UPSTREAM_ONLY.match(f):
                    upstream += 1                  # upstream's layout move, not a path this tree can resolve
                    continue
                if not (root / f).is_file():
                    problems.append(f"{rel} cites {f}:{m.group('a')} but this repository has no such file")
                    continue
                a = int(m.group("a"))
                last_file = f
                found.append((rel, f, a, int(m.group("b")) if m.group("b") else a))
            else:
                if last_file is None:
                    problems.append(f"{rel}: a bare `:NNN` citation with no file before it to resolve against")
                    continue
                a = int(m.group("c"))
                found.append((rel, last_file, a, int(m.group("d")) if m.group("d") else a))
    return found, upstream, problems


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        return setup("usage: check_doc_citations.py <repo-root>")
    root = pathlib.Path(argv[1]).resolve()
    if not (root / "CMakeLists.txt").is_file():
        return setup(f"{root} is not this repository")

    found, upstream_only, problems = citations(root)
    if not found:
        return setup("no citations found - the tracked sources moved out from under the check")
    rc = 0
    for p in problems:
        rc = fail(p) or rc
    if not found:
        return rc or setup("no citations left after resolving paths")
    def covered(f: str, a: int, b: int) -> bool:
        # a citation is guarded when a row covers its whole span, so `:322` is covered by a 322-325 row.
        return any(f == rf and ra <= a and b <= rb for rf, ra, rb, _ in EXPECT)

    # 1. no unguarded citation: a new `path:line` in these files is a new claim about code, so it needs a row.
    for src, f, a, b in found:
        if not covered(f, a, b):
            rc = fail(f"{src} cites {f}:{a}{'' if b == a else '-' + str(b)} with no expectation in "
                      f"tools/check_doc_citations.py - add the row that says what is on that line, or drop the cite") or rc

    # 2. no stale expectation.
    for f, a, b, pat in EXPECT:
        if not any(f == cf and ca >= a and cb <= b for _, cf, ca, cb in found):
            rc = fail(f"EXPECT row {f}:{a}-{b} ({pat}) is cited by none of {', '.join(SOURCES)} - "
                      f"either the doc dropped a claim it should still make or the row is dead") or rc

    # 3. the line says what the doc says it says.
    for f, a, b, pat in EXPECT:
        target = root / f
        if not target.is_file():
            rc = setup(f"{f} named by EXPECT does not exist") or rc
            continue
        lines = target.read_text(encoding="utf-8").splitlines()
        if b > len(lines):
            rc = fail(f"{f}:{a}-{b} ({pat}) is past the end of the file ({len(lines)} lines)") or rc
            continue
        body = lines[a - 1:b]
        if not any(re.search(pat, ln) for ln in body):
            rc = fail(f"the docs point at {f}:{a}{'' if b == a else '-' + str(b)} for {pat!r}; that range reads "
                      f"{body[0].strip()[:88]!r}") or rc

    # 4. Validate documented STRATA_* and IK2_* env vars in README.md and docs/ENGINEERING_NOTES.md.
    env_sources = ("README.md", "docs/ENGINEERING_NOTES.md")
    env_re = re.compile(r"\b((?:STRATA|IK2)_[A-Z0-9_]+)\b")
    doc_envs: dict[str, set[str]] = {}
    for rel in env_sources:
        text = (root / rel).read_text(encoding="utf-8")
        for m in env_re.finditer(text):
            name = m.group(1)
            if name.endswith("_"):
                continue
            doc_envs.setdefault(name, set()).add(rel)

    code_dirs = ("include", "src", "frontend", "tools", "bench")
    code_files = [root / "CMakeLists.txt", root / "Makefile"]
    for d in code_dirs:
        dp = root / d
        if dp.is_dir():
            for fp in dp.rglob("*"):
                if fp.is_file() and fp.suffix in {".c", ".cc", ".cpp", ".cu", ".cuh", ".h", ".hpp", ".inc", ".py", ".cmake", ".sh"}:
                    code_files.append(fp)
    corpus = "\n".join(fp.read_text(encoding="utf-8", errors="ignore") for fp in code_files if fp.is_file())
    env_checked = 0
    for env_name, refs in sorted(doc_envs.items()):
        env_checked += 1
        if env_name not in corpus:
            rc = fail(f"{', '.join(sorted(refs))} references `{env_name}` which was not found in codebase") or rc

    if rc == 0:
        print(f"PASS: {len(EXPECT)} citation expectations hold against their lines, from "
              f"{len(found)} citations in {len(SOURCES)} files ({upstream_only} upstream-only paths not resolved); "
              f"{env_checked} documented env vars verified")
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv))
