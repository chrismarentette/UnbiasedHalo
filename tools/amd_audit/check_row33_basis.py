#!/usr/bin/env python3
"""Falsifiable check for the row-33 basis of docs/AMD-AUDIT-UNBIASED.md (v0.3.3 review round 1).

The claim under test is the *mechanism*, not just the verdict:

  `sampler.cu` IS compiled for a wave64 target (unconditional strata_kernels source list +
  STRATA_HIP_GFX906 forcing STRATA_ENABLE_CUDA=ON), and its kFullMask / 0xFFFFFFFFu shuffle sites are
  harmless because the gfx906 platform shim's warp contract pins every `__shfl_*_sync` to width 32 and
  discards the mask - which is what the sampler's own 32-based lane indexing already assumes.

Every citation in that sentence is asserted against the tree, at the cited line. Target = a tree
shaped like <root>/repo (a checkout of the commit under review). The negative control is the world in
which the *old, falsified* doc wording was true: the same tree with sampler.cu dropped out of the
strata_kernels source list - there the basis is false and this check must say so by name.

Setup problems print "SETUP ERROR:" and exit 3; invariant violations print "FAIL: <invariant>" and
exit 1. The ROCm-header half of the citation (amd_warp_sync_functions.h:14/702) is checked when
ROCM_PATH (default ~/rocm/install) has it, and reported as skipped otherwise - the repo-side
assertions above always run either way.
"""
import os
import re
import sys

SHUFFLE = re.compile(r"__shfl(?:_down|_up|_xor)?_sync\s*\(")


def setup(msg: str) -> None:
    print("SETUP ERROR: " + msg)
    sys.exit(3)


def read(path):
    try:
        return open(path, errors="replace").read().split("\n")
    except OSError:
        setup("missing file " + path)


def line(lines, n, needle, bad):
    if n > len(lines) or needle not in lines[n - 1]:
        bad.append("FAIL: cited line missing - expected %r at line %d, found %r"
                   % (needle, n, lines[n - 1] if n <= len(lines) else "<eof>"))


def blocks_of(lines, opener, name):
    """Joined text of every CMake *command* whose line starts with `opener`. Two shapes are handled:
    a multi-line command (unbalanced parens run to their close - e.g. add_library's source list) and a
    one-line command whose block ends at its matching endif() - e.g. the gfx906 backend, configured in
    two separate if(STRATA_HIP_GFX906) blocks (the option/force one and the include-path one), so every
    gfx906 claim is checked across both."""
    out_all = []
    for i, ln in enumerate(lines):
        s = ln.strip()
        if not s.startswith(opener):
            continue
        if s.count("(") != s.count(")"):        # multi-line command: run to the balanced paren
            depth = s.count("(") - s.count(")")
            out = [ln]
            j = i
            while depth > 0 and j + 1 < len(lines):
                j += 1
                out.append(lines[j])
                depth += lines[j].count("(") - lines[j].count(")")
        else:                                    # command block: run to its matching endif()
            out = [ln]
            depth = 1
            j = i
            while j + 1 < len(lines) and depth > 0:
                j += 1
                t = lines[j].strip()
                if re.match(r"^(if|foreach|while)\s*\(", t):
                    depth += 1
                elif re.match(r"^endif\s*\(", t):
                    depth -= 1
                out.append(lines[j])
        out_all.append("\n".join(out))
    if not out_all:
        setup("no block opened by %r (%s)" % (opener, name))
    return "\n".join(out_all)


def shuffle_sites(lines):
    sites = []
    for i, ln in enumerate(lines, 1):
        if ln.strip().startswith("//"):
            continue
        for m in SHUFFLE.finditer(ln):
            depth, k = 0, m.end() - 1
            while k < len(ln):
                if ln[k] == "(":
                    depth += 1
                elif ln[k] == ")":
                    depth -= 1
                    if depth == 0:
                        break
                k += 1
            d, args, buf = 0, [], ""
            for ch in ln[m.end():k]:
                if ch == "(":
                    d += 1
                elif ch == ")":
                    d -= 1
                if ch == "," and d == 0:
                    args.append(buf.strip())
                    buf = ""
                else:
                    buf += ch
            args.append(buf.strip())
            sites.append((i, m.group(0)[:-1].strip(), args))
    return sites


def kernel_bounds(lines, lineno):
    for j in range(lineno - 1, -1, -1):
        if "__global__" in lines[j]:
            return " ".join(lines[j:j + 4])
    return ""


def main() -> int:
    root = os.path.abspath(sys.argv[-1])
    # <arg> is either a tree shaped like <root>/repo or the repo itself (the ctest registration passes
    # ${CMAKE_CURRENT_SOURCE_DIR}); accept both.
    repo = os.path.join(root, "repo")
    if not os.path.isdir(repo):
        repo = root
    if not os.path.isfile(os.path.join(repo, "CMakeLists.txt")):
        setup("no CMakeLists.txt inside " + root)
    cmake = read(os.path.join(repo, "CMakeLists.txt"))
    sampler_p = os.path.join(repo, "src/kernels/cuda/sampler.cu")
    shim_p = os.path.join(repo, "include/strata/platform/hip_compat/strata_hip.h")
    shim_wrap = os.path.join(repo, "include/strata/platform/hip_compat/cuda_runtime.h")
    doc_p = os.path.join(repo, "docs/AMD-AUDIT-UNBIASED.md")
    for p in (sampler_p, shim_p, shim_wrap, doc_p):
        if not os.path.isfile(p):
            setup("missing " + p)
    sampler = read(sampler_p)
    shim = read(shim_p)
    wrap = read(shim_wrap)
    doc = read(doc_p)
    bad = []

    # 1. sampler.cu really is in the strata_kernels source list (row 33's premise, review round 1).
    kernels_block = blocks_of(cmake, "add_library(strata_kernels", "strata_kernels")
    if "src/kernels/cuda/sampler.cu" not in kernels_block:
        bad.append("FAIL: row-33 basis is false - src/kernels/cuda/sampler.cu is NOT a strata_kernels "
                   "source, so the wave64 (gfx906) build does not compile the sampler and the doc's "
                   "'it is built at wave64' premise no longer holds")
    line(cmake, 493, "src/kernels/cuda/sampler.cu", bad)

    # 2. gfx906 is a wave64 build OF the same .cu set: it forces STRATA_ENABLE_CUDA on.
    gfx_block = blocks_of(cmake, "if(STRATA_HIP_GFX906)", "gfx906")
    if "set(STRATA_ENABLE_CUDA ON" not in gfx_block:
        bad.append("FAIL: STRATA_HIP_GFX906 no longer forces STRATA_ENABLE_CUDA=ON - the sampler's "
                   "full-mask sites would not reach a wave64 target through this path")
    line(cmake, 60, "set(STRATA_ENABLE_CUDA ON CACHE BOOL", bad)

    # 3. the platform shim is first on that build's include path (so <cuda_runtime.h> is the shim).
    for n in (195, 198, 199):
        line(cmake, n, "include/strata/platform/hip_compat", bad)
    if "platform/hip_compat" not in gfx_block:
        bad.append("FAIL: the gfx906 block no longer puts include/strata/platform/hip_compat first on "
                   "the include path - the warp-contract mapping the row-33 verdict rests on would not "
                   "be what <cuda_runtime.h> resolves to")
    line(sampler, 27, "#include <cuda_runtime.h>", bad)
    if "strata_hip.h" not in "\n".join(wrap):
        bad.append("FAIL: platform/hip_compat/cuda_runtime.h no longer includes strata_hip.h")

    # 4. the shim's warp contract: HIP's wave64-wide mask builtins withheld, width pinned to 32.
    for n in (15, 16):
        line(shim, n, "HIP_DISABLE_WARP_SYNC_BUILTINS", bad)
    line(shim, 17, "#endif", bad)
    for n, tok in ((197, "#define __shfl_sync(mask, var, lane, ...) __shfl("),
                   (198, "#define __shfl_up_sync(mask, var, delta, ...) __shfl_up("),
                   (199, "#define __shfl_down_sync(mask, var, delta, ...) __shfl_down("),
                   (200, "#define __shfl_xor_sync(mask, var, lanemask, ...) __shfl_xor("),
                   (202, "#define STRATA_SHFL_W("), (205, "32")):
        line(shim, n, tok, bad)
    contract = "\n".join(shim[6:12])
    if "LOGICAL 32-lane half" not in contract or "width 32" not in contract:
        bad.append("FAIL: strata_hip.h:7-12 no longer states the logical-32-lane-warp contract that "
                   "row 33's verdict rests on")
    for n, tok in ((213, "#define __ballot_sync"), (214, "#define __activemask")):
        line(shim, n, tok, bad)

    # 5. the sampler's own surface: full masks, 3-argument shuffles, 32-based lanes, no ballot.
    line(sampler, 469, "constexpr unsigned kFullMask = 0xFFFFFFFFu;", bad)
    sites = shuffle_sites(sampler)
    kinds = {}
    for site_line, name, args in sites:
        kinds[name] = kinds.get(name, 0) + 1
        if len(args) != 3:
            bad.append("FAIL: the sampler shuffle site at line %d passes %d arguments (%s) - row 33 "
                       "claims every site is 3-argument with no width, so the shim's forced width 32 "
                       "would no longer match NVIDIA semantics there" % (site_line, len(args), name))
    if kinds != {"__shfl_down_sync": 18, "__shfl_sync": 8, "__shfl_xor_sync": 2}:
        bad.append("FAIL: sampler shuffle-site census changed: %r (row 33's text counts 28 sites - 18 "
                   "__shfl_down_sync, 8 __shfl_sync, 2 __shfl_xor_sync - all widthless)" % (kinds,))
    masks = {tuple(sorted({a[2][0] for a in sites}))}
    if masks != {("0xFFFFFFFFu", "kFullMask")}:
        bad.append("FAIL: row 33's mask census changed: %r" % (masks,))
    stext = "\n".join(sampler)
    if "warpSize" in stext:
        bad.append("FAIL: sampler.cu reads warpSize - the width-32 assumption in row 33 is no longer "
                   "backed by the file's own indexing")
    for n in (192, 265, 389, 622, 726):
        line(sampler, n, "threadIdx.x >> 5", bad)
    for n in (508, 678, 915):
        line(sampler, n, "threadIdx.x & 31", bad)
    for n in (808, 877, 972, 1040):
        line(sampler, n, "lane = (int) threadIdx.x", bad)
        if "__launch_bounds__(32)" not in kernel_bounds(sampler, n):
            bad.append("FAIL: sampler.cu:%d takes lane = threadIdx.x in a kernel without "
                       "__launch_bounds__(32) - lane could exceed 31 and the width-32 shuffle would "
                       "not match NVIDIA" % n)
    if re.search(r"__ballot|__activemask", stext):
        bad.append("FAIL: sampler.cu now uses ballot/__activemask - row 33 claims the half-mask "
                   "mapping at strata_hip.h:213-214 is outside its surface")

    # 6. the doc's row 33 must carry the shim basis, not the falsified source-set claim.
    row = [ln for ln in doc if ln.startswith("| 33 -")]
    if not row:
        setup("no row 33 in docs/AMD-AUDIT-UNBIASED.md")
    r33 = row[0]
    for stale in ("not in its source set", "nothing in this fork compiles", "unreachable here"):
        if stale in r33:
            bad.append("FAIL: row 33 still carries the falsified basis %r (sampler.cu IS built for "
                       "wave64; the no-op is the gfx906 shim's warp contract)" % stale)
    for tok in ("strata_kernels", "HIP_DISABLE_WARP_SYNC_BUILTINS", "STRATA_SHFL_W", "gfx906",
                "no-op"):
        if tok not in r33:
            bad.append("FAIL: row 33 lost the citation token %r that carries its basis" % tok)

    # 7. the one citation outside the tree: ROCm's own gate on the wave64-wide mask builtins.
    rocm = os.environ.get("ROCM_PATH") or os.environ.get("HIP_PATH") or next(
        (c for c in (os.path.expanduser("~/rocm/install"), "/opt/rocm/core-10.2", "/opt/rocm") if os.path.isdir(c)),
        os.path.expanduser("~/rocm/install"),
    )
    warp_h = os.path.join(rocm, "include/hip/amd_detail/amd_warp_sync_functions.h")
    if os.path.isfile(warp_h):
        w = read(warp_h)
        line(w, 14, "#if !defined(HIP_DISABLE_WARP_SYNC_BUILTINS)", bad)
        if "HIP_DISABLE_WARP_SYNC_BUILTINS" not in (w[701] if len(w) > 701 else ""):
            line(w, 702, "HIP_DISABLE_WARP_SYNC_BUILTINS", bad)
        print("ok: ROCm %s gates the mask builtins at 14/702" % rocm)
    else:
        print("note: no ROCm headers at %s - the amd_warp_sync_functions.h:14/702 citation was not "
              "re-checked here (repo-side assertions above all ran)" % rocm)

    if bad:
        print("\n".join(bad))
        return 1
    print("ok: row-33 basis holds - sampler.cu is a strata_kernels source (wave64 build), the gfx906 "
          "shim pins every widthless shuffle to 32 lanes, and the sampler's %d shuffle sites and lane "
          "indexing match that contract" % len(sites))
    return 0


if __name__ == "__main__":
    sys.exit(main())
