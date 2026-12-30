#!/usr/bin/env python3
"""Jig verifier: every `path:line` citation this release's docs and A/B tools make must point at what it names.

    check_doc_citations.py <repo-root>

Round one of v0.3.4 shipped a report whose figures did not reproduce, and two of its citations pointed at the wrong
line: `kBeside` was cited at src/poly/engine.cpp:317 when it lives at :297 (:317 is the reserve comment), and the
harness blamed `src/poly/main.cpp:1185` for a 32-token cap that does not exist in the engine. Those are not typing
mistakes, they are claims about code that stopped being true and nobody noticed, and a doc review only catches the
ones somebody happens to look up.

So the citations are a gate, and since v0.6.0 they are SYMBOL-ANCHORED: a doc cites `path/file.ext@anchor`, never
`path/file.ext:NNN`, because a pinned line number rots on every unrelated edit above it (v0.5.1 spent ~15 commits
re-anchoring them).  The anchor names a row of EXPECT, which holds a regex and an occurrence number.  Four things hold,
and each fails with the citation named:

  1. every `file.ext@anchor` (or a bare `@anchor` continuation in backticks, which resolves against the last real path
     in that file) found in the tracked files below is a row of EXPECT;
  2. every row in EXPECT is still cited by one of those files - a row nobody cites is a row that has rotted;
  3. the row's regex still matches (at least `nth` times) in the file: the symbol the doc names still exists;
  4. no pinned `file.ext:NNN` line citation survives in those files.

A citation to a path that exists only upstream - `engine/...` or `terminal/...`, the layout move of 4058aa782 - is
skipped and counted; a typo in a path this repository SHOULD contain is a SETUP ERROR, never a pass.

`FAIL: <invariant>` on a violation; `SETUP ERROR:` (exit 3) when the tree is missing something the check needs;
`PASS:` with the counts.  Optional second argument: an alternate tree to read the SOURCES from (negative controls).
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

# (file, anchor, regex, nth).  One row per symbol the docs cite, and the row IS the claim.  Docs cite `file@anchor`;
# the anchor resolves to the nth match of the (multi-line) regex in the file, wherever that match now lives, so code
# moving up or down a file costs nothing and only a symbol that vanishes or changes meaning fails the gate.  Pinned
# `file:NNN` line numbers are refused outright (that is what produced the ~15-commit re-anchor churn of v0.5.1).
EXPECT: tuple[tuple[str, str, str, int], ...] = (
    ('src/poly/main.cpp', 'far_main', 'const bool far', 1),
    ('src/poly/conversations_test.cpp', 'far_conv', 'int64_t far', 1),
    ('src/ik2/ik2_kernels.cu', 'near_1', 'const bool near = qpos0 \\+ wi', 1),
    ('src/ik2/ik2_kernels.cu', 'near_2', 'const bool near = qpos - \\(kt \\+ 31\\)', 1),
    ('src/ik2/ik2_kernels.cu', 'near_3', 'const bool near = qlast - \\(kt \\+ 15\\)', 1),
    ('src/ik2/ik2_rdna.inc', 'near_rdna', 'const bool near', 1),
    ('src/kernels/sampler_parity.cpp', 'near_sampler', 'const bool near', 1),
    ('src/prefill/moe_fused_iq.cu', 'f16_launch', '#define STRATA_F16_LAUNCH', 1),
    ('src/kernels/cuda/verify_kernels.cu', 'out_template', 'template<bool OUT>', 1),
    ('src/poly/main.cpp', 'print_top', 'void print_top\\(', 1),
    ('src/poly/main.cpp', 'min_n_vocab', 'std::min\\(n, n_vocab\\)', 1),
    ('src/poly/main.cpp', 'top_probs_flag', '"--top-probs"', 1),
    ('src/poly/main.cpp', 'help_text', '--help', 1),
    ('src/poly/main.cpp', 'usage_exit', 'usage\\(\\);\\s*return 2;', 2),
    ('src/core/verify.cpp', 'window_logprobs', 'Verifier::window_logprobs', 1),
    ('src/poly/engine.cpp', 'kbeside_def', 'constexpr double kBeside =', 1),
    ('src/poly/engine.cpp', 'kbeside_use', 'free_b - kBeside', 1),
    ('src/poly/engine.cpp', 'default_reserve_mib', 'int default_reserve_mib\\(', 1),
    ('src/poly/engine.cpp', 'ram_tight', 'ram_tight_ = ram', 1),
    ('src/ik2/ik2_main.cu', 'floor_8gib', '8 << 30', 1),
    ('CMakeLists.txt', 'isa_guard_reg', 'check_isa_guard\\.py\\s+\\$<TARGET_FILE:strata_kernels_cpu>', 1),
    ('src/kernels/cuda/loop_adapter.cu', 'loop_adapter_set_passes', 'bool loop_adapter_set_passes\\(', 1),
    ('src/core/verify.cpp', 'verify_set_passes', 'strata::kernels::loop_adapter_set_passes\\(', 1),
    ('frontend/strata_context.cpp', 'loop_passes_parse', 'data\\.contains\\("loop_passes"\\)', 1),
    ('include/strata/artifact/gguf_reader.hpp', 'release_uploaded_pages', 'void release_uploaded_pages\\(\\) const', 1),
    ('src/kernels/cuda/qsa_decode_attn.cu', 'attn_chunk_wmma_i8_body', 'void attn_chunk_wmma_i8_body\\(', 1),
    ('src/kernels/cuda/qsa_decode_attn.cu', 'decode_wmma_attn', '^bool decode_wmma_attn\\(\\) \\{$', 1),
    ('src/core/arch_defaults.cpp', 'arch_qsa_decode_wmma', 'STRATA_QSA_DECODE_WMMA', 1),
    ('src/core/arch_defaults.cpp', 'arch_sh_stream', 'STRATA_SH_STREAM', 1),
    ('src/prefill/gdn_chunk_wmma.cuh', 'gdn64_wmma', '#define STRATA_GDN64_WMMA 1', 1),
    ('src/program/generate.cpp', 'suffix_hyst', 'STRATA_SUFFIX_HYST', 1),
    ('src/core/mtp.cpp', 'native_expert_grouped', 'native_expert_grouped\\(', 1),
    ('src/core/mtp.cpp', 'sfx_tok0', 'sfx_tok0 < 0', 1),
    ('include/strata/core/geometry.hpp', 'model_geometry', 'struct ModelGeometry', 1),
    ('src/ik2/ik2_rdna.inc', 'ws_stage', 'Ws\\[kRmBN \\* kRmLd\\]', 1),
    ('src/ik2/ik2_rdna.inc', 'experts_rdna_reg32', 'experts_rdna_reg32_kernel\\(', 1),
    ('src/kernels/cuda/fused_gr.cu', 'gr_down_v3', 'gr_down_v3_kernel\\(', 1),
    ('src/kernels/cuda/fused_gr.cu', 'unroll1', '#pragma unroll 1\\s+// v0\\.4\\.8: no q-interleaving', 1),
    ('src/poly/runtime.hpp', 'ktail', 'constexpr size_t kTail = 256;', 1),
    ('src/poly/mmq.cu', 'mmq_fits', 'bool Mmq::fits\\(', 1),
    ('src/poly/engine.cpp', 'kv_q8_gate', 'only supported for qwen35moe and qwen35 models in v1', 1),
    ('src/poly/expert_layout.hpp', 'find_expert_layouts',
     'find_expert_layouts\\(const std::vector<ExpertTensorRef>& ts\\)', 1),
)

# Paths that only exist upstream (the post-4058aa782 layout, and the submodule): counted, never resolved.
UPSTREAM_ONLY = re.compile(r"^(engine|terminal|app)/|^(third_party|tools/hip/build_windows\.bat)")

# One pass, in document order: a `path@anchor` sets the file that a following backticked `@anchor` resolves against.
# `path:NNN` is matched only to be refused (invariant 4); the short `:NNN` form needs backticks, which separates a
# citation from a Python slice (`s[:400]`), a JSON field ({"top_k":32}) and a `host:port`.
FILE_RE = r"[A-Za-z0-9_./-]+\.(?:cpp|hpp|cuh|cu|inc|py|txt)"
TOKEN = re.compile(
    rf"(?P<file>{FILE_RE})(?:@(?P<anchor>[a-z][a-z0-9_]*)|:(?P<a>\d+)(?:-(?P<b>\d+))?)?"
    r"|`@(?P<c>[a-z][a-z0-9_]*)`|`:(?P<d>\d+)(?:-(?P<e>\d+))?`")


def fail(msg: str) -> int:
    print(f"FAIL: {msg}")
    return 1


def setup(msg: str) -> int:
    print(f"SETUP ERROR: {msg}")
    return 3


def citations(root: pathlib.Path, tree: pathlib.Path) -> tuple[list[tuple[str, str, str]], int, list[str]]:
    """Every (source, file, anchor) citation in the tracked files, how many were upstream-only, and what broke."""
    found: list[tuple[str, str, str]] = []
    problems: list[str] = []
    upstream = 0
    for rel in SOURCES:
        path = tree / rel
        if not path.is_file():
            return [], 0, [f"tracked source missing: {rel}"]
        text = path.read_text(encoding="utf-8")
        last_file = None
        for m in TOKEN.finditer(text):
            if m.group("file"):
                f = m.group("file")
                if m.group("anchor") is None and m.group("a") is None:
                    last_file = f                  # names a file, cites nothing: only sets the resolution target
                    continue
                if UPSTREAM_ONLY.match(f):
                    upstream += 1                  # upstream's layout move, not a path this tree can resolve
                    continue
                if not (root / f).is_file():
                    problems.append(f"{rel} cites {f} but this repository has no such file")
                    continue
                last_file = f
                if m.group("a") is not None:
                    problems.append(f"{rel} pins {f}:{m.group('a')} - cite a symbol anchor (`{f}@anchor`, row in "
                                    f"tools/check_doc_citations.py EXPECT), not a line number")
                    continue
                found.append((rel, f, m.group("anchor")))
            elif m.group("c") or m.group("d"):
                if last_file is None:
                    problems.append(f"{rel}: a bare backticked anchor/line citation with no file before it")
                elif m.group("d"):
                    problems.append(f"{rel} pins {last_file}:{m.group('d')} - cite a symbol anchor, not a line number")
                else:
                    found.append((rel, last_file, m.group("c")))
    return found, upstream, problems


def resolve(root: pathlib.Path, f: str, pat: str, nth: int) -> int | None:
    """1-based line of the nth match of the multi-line regex `pat` in `f`, or None."""
    text = (root / f).read_text(encoding="utf-8", errors="replace")
    ms = list(re.finditer(pat, text, re.M))
    return text.count("\n", 0, ms[nth - 1].start()) + 1 if len(ms) >= nth else None


def main(argv: list[str]) -> int:
    if len(argv) not in (2, 3):
        return setup("usage: check_doc_citations.py <repo-root> [<docs-tree>]")
    root = pathlib.Path(argv[1]).resolve()
    if not (root / "CMakeLists.txt").is_file():
        return setup(f"{root} is not this repository")

    tree = pathlib.Path(argv[2]).resolve() if len(argv) == 3 else root
    found, upstream_only, problems = citations(root, tree)
    rc = 0
    for p in problems:
        rc = fail(p) or rc
    if not found and not problems:
        return setup("no citations found - the tracked sources moved out from under the check")
    rows = {(f, n): (pat, nth) for f, n, pat, nth in EXPECT}

    # 1. no unguarded citation: a new `path@anchor` is a new claim about code, so it needs a row.
    for src, f, n in found:
        if (f, n) not in rows:
            rc = fail(f"{src} cites {f}@{n} with no row in tools/check_doc_citations.py EXPECT - add the row "
                      f"that says what that symbol is, or drop the cite") or rc

    # 2. no stale expectation.
    cited = {(f, n) for _, f, n in found}
    for f, n, pat, _ in EXPECT:
        if (f, n) not in cited:
            rc = fail(f"EXPECT row {f}@{n} ({pat}) is cited by none of {', '.join(SOURCES)} - "
                      f"either the doc dropped a claim it should still make or the row is dead") or rc

    # 3. the symbol is still there.
    for f, n, pat, nth in EXPECT:
        if not (root / f).is_file():
            rc = setup(f"{f} named by EXPECT does not exist") or rc
        elif resolve(root, f, pat, nth) is None:
            rc = fail(f"the docs cite {f}@{n} for {pat!r} (occurrence {nth}); the file no longer has it") or rc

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
        print(f"PASS: {len(EXPECT)} symbol anchors resolve, from "
              f"{len(found)} citations in {len(SOURCES)} files ({upstream_only} upstream-only paths not resolved); "
              f"{env_checked} documented env vars verified")
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv))
