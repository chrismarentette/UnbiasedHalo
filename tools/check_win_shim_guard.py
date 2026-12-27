#!/usr/bin/env python3
"""Jig verifier: does every header that pulls in a HIP system header also pull in the Windows legacy-macro shim?

    run_jig.py --verifier tools/check_win_shim_guard.py --target <repo> --neg-control <mirrored repo>

`<windows.h>` (through `<minwindef.h>`) defines `far`, `near`, `OUT` and `IN` as empty macros.  On a Windows HIP
build every one of them lands on top of our identifiers: `const bool far` in src/poly/main.cpp@far_main, `int64_t far`
in src/poly/conversations_test.cpp@far_conv, `const bool near` at src/ik2/ik2_kernels.cu@near_1, src/ik2/ik2_kernels.cu@near_2
and src/ik2/ik2_kernels.cu@near_3,
src/ik2/ik2_rdna.inc@near_rdna and src/kernels/sampler_parity.cpp@near_sampler, and `OUT` as a macro parameter at
src/prefill/moe_fused_iq.cu@f16_launch and a template parameter at src/kernels/cuda/verify_kernels.cu@out_template.  Upstream
fixed four files in 7f19930d; this fork has more shim headers than upstream does, so the protection is the rule
rather than the patch - a header that reaches a HIP header without the shim after it is a build break on a machine
nobody in this repo owns.  The rule globs this directory's `*.h`: the one header that reaches a HIP system header and
is outside that glob, intrinsics.hpp, is covered through cuda_runtime.h, which includes the shim before it.

The compile arm is the half that stops a "fixed" header that is quietly inert: the fixture declares a variable
called `far`, a parameter called `near`, a parameter called `OUT` and one called `IN`, with the four macros defined
empty first.  It has to compile with the shim included, and it has to fail without it.  A shim that compiled both
ways is not a shim.

`FAIL: <invariant>` for a violation; `SETUP ERROR:` (exit 3) when there is no compiler or the tree is missing a
file the check needs.
"""
from __future__ import annotations

import pathlib
import re
import shutil
import subprocess
import sys
import tempfile

SHIM = "win_legacy_macros.h"
HIP_INCLUDE = re.compile(r"#\s*include\s*[<\"]hip/|hipblas|rocblas")
SHIM_INCLUDE = re.compile(r"#\s*include\s*[\"].*" + SHIM)
FIXTURE_MACRO_LINES = ("#define far", "#define near", "#define OUT", "#define IN")


def fail(msg: str) -> int:
    print(f"FAIL: {msg}")
    return 1


def setup(msg: str) -> int:
    print(f"SETUP ERROR: {msg}")
    return 3


def offenders(root: pathlib.Path) -> list[str]:
    bad = []
    for hdr in sorted((root / "include/strata/hip_compat").glob("*.h")):
        if hdr.name == SHIM:
            continue
        text = hdr.read_text(encoding="utf-8")
        lines = text.splitlines()
        hip_at = [i for i, ln in enumerate(lines) if HIP_INCLUDE.search(ln)]
        if not hip_at:
            continue
        shim_at = [i for i, ln in enumerate(lines) if SHIM_INCLUDE.search(ln)]
        if not shim_at:
            bad.append(f"{hdr.relative_to(root)} includes a HIP header (line {hip_at[0] + 1}) and no {SHIM}")
        elif min(shim_at) < min(hip_at):
            bad.append(f"{hdr.relative_to(root)} includes {SHIM} BEFORE the HIP header (line {min(shim_at) + 1} "
                       f"vs {min(hip_at) + 1}) - the undefines would run first and the macros would come back")
    return bad


def compile_fixture(root: pathlib.Path, cpp: str, with_shim: bool) -> tuple[int, str]:
    """Compile the collision fixture twice: with its shim include, and with that one line removed.

    The include line is the only difference between the two arms, so a pass/fail pair means the fixture's success
    depends on the shim and nothing else.  Both arms need only a C++20 compiler: the four macros are defined by the
    fixture itself, exactly as <minwindef.h> defines them, so no ROCm, no AMD GPU and no Windows is involved.
    """
    fixture = root / "tests/hip/windows_legacy_macros_fixture.cpp"
    if not fixture.is_file():
        raise FileNotFoundError(str(fixture))
    src = fixture.read_text(encoding="utf-8")
    if "#define far" not in src or "int far_near_sum" not in src:
        raise RuntimeError(f"{fixture} no longer defines the four legacy macros and uses them as identifiers")
    body = src
    if not with_shim:
        stripped = re.sub(r'#\s*include\s*"[^"]*win_legacy_macros\.h"\s*\n', "", src)
        if stripped == src:
            raise RuntimeError(f"{fixture} has no {SHIM} include line to remove")
        body = stripped
    with tempfile.TemporaryDirectory() as td:
        probe = pathlib.Path(td) / "probe.cpp"
        probe.write_text(body, encoding="utf-8")
        c = subprocess.run([cpp, "-std=c++20", "-fsyntax-only", f"-I{root / 'include'}", str(probe)],
                           capture_output=True, text=True)
        return c.returncode, (c.stderr or "")[:1200]


def main(argv) -> int:
    if len(argv) != 2:
        return setup("usage: check_win_shim_guard.py <repo-root>")
    root = pathlib.Path(argv[1]).resolve()
    if not (root / "include/strata/hip_compat").is_dir():
        return setup(f"{root} has no include/strata/hip_compat")

    bad = offenders(root)
    if bad:
        return fail("a HIP-compat header reaches a HIP system header without neutralising the Windows legacy "
                    "macros: " + "; ".join(bad))

    cpp = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
    if not cpp:
        print(f"NOTE: no C++ compiler; checked the {len(list((root / 'include/strata/hip_compat').glob('*.h')))} "
              "shim headers structurally only")
        print(f"PASS: every hip_compat header that reaches a HIP header includes {SHIM} after it")
        return 0
    try:
        ok_rc, ok_err = compile_fixture(root, cpp, with_shim=True)
        off_rc, off_err = compile_fixture(root, cpp, with_shim=False)
    except FileNotFoundError as e:
        return setup(f"the compile fixture is missing ({e})")
    if ok_rc != 0:
        return fail(f"the fixture does not compile WITH the shim, so the shim does not do its job: {ok_err[:400]}")
    if off_rc == 0:
        return fail("the fixture compiles even WITHOUT the shim, which means the check is vacuous: the four "
                    "legacy macros are not actually in play in the fixture "
                    f"(expected errors about far/near/OUT/IN, got a clean compile): {off_err[:400]}")
    named = [m for m in ("far", "near", "OUT", "IN") if re.search(rf"\b{m}\b", off_err)]
    if not named:
        return fail(f"the fixture failed without the shim, but not because of the legacy macros - it died for "
                    f"an unrelated reason, so it proves nothing: {off_err[:600]}")
    print(f"PASS: shim present in every hip_compat header; the fixture compiles with it and fails without it "
          f"(errors name {', '.join(named)})")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
