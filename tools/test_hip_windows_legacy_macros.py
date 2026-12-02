"""Tests for the Windows-HIP legacy-macro shim (include/strata/hip_compat/win_legacy_macros.h), mined from
PolyStrata v0.2.20-poly.9 (7f19930d).  Two invariants, both compiled with the host C++ compiler: no ROCm, no GPU.

  1. tests/hip/windows_legacy_macros_fixture.cpp compiles: after the shim, `far`, `near`, `IN` and `OUT` are usable
     identifiers again, which is what src/poly/main.cpp and src/poly/conversations_test.cpp need on Windows.
  2. every header in include/strata/hip_compat that reaches a HIP or hipBLAS system header includes the shim after
     that include - the collision is closed for the whole shim directory, not just for the two files that happened
     to break first.

    python -m unittest tools.test_hip_windows_legacy_macros

The fixture compiled with the shim's include line removed MUST fail; that arm is checked here as the fixture's own
negative control, so a shim that stopped doing anything is caught by test 1 rather than passing silently.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SHIM_DIR = ROOT / "include" / "strata" / "hip_compat"
FIXTURE = ROOT / "tests" / "hip" / "windows_legacy_macros_fixture.cpp"
SHIM = SHIM_DIR / "win_legacy_macros.h"


def compiler() -> list[str]:
    for c in (os.environ.get("CXX"), shutil.which("c++"), shutil.which("g++"), shutil.which("clang++")):
        if c and Path(c).exists() or (c and shutil.which(c)):
            return [c]
    raise unittest.SkipTest("no C++ compiler on this machine")


def compile_text(text: str, *, name: str = "tu.cpp") -> subprocess.CompletedProcess:
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / name
        src.write_text(text, encoding="utf-8")
        return subprocess.run(
            compiler() + ["-std=c++20", "-I" + str(ROOT / "include"), "-fsyntax-only", str(src)],
            capture_output=True, text=True, timeout=180,
        )


class LegacyMacroShim(unittest.TestCase):
    def test_fixture_compiles_with_the_shim(self):
        r = compile_text(FIXTURE.read_text(encoding="utf-8"), name="fixture.cpp")
        self.assertEqual(r.returncode, 0, f"the fixture stopped compiling:\n{r.stderr}")

    def test_without_the_shim_the_macros_break_the_source(self):
        """The fixture minus the shim include must fail on the legacy macros (not on anything else)."""
        text = FIXTURE.read_text(encoding="utf-8").replace(
            '#include "strata/hip_compat/win_legacy_macros.h"', "// shim removed by the test")
        r = compile_text(text, name="no_shim.cpp")
        self.assertNotEqual(r.returncode, 0, "the fixture compiled without the shim: the shim guards nothing")
        self.assertRegex(r.stderr, r"\bnear\b|\bfar\b", f"failed for a reason unrelated to the legacy macros:\n{r.stderr}")

    def test_the_shim_only_undefines(self):
        """The shim defines nothing: it may only remove the four names, so it stays inert where they are absent."""
        body = SHIM.read_text(encoding="utf-8").split("\n\n", 1)[1]
        self.assertEqual([], re.findall(r"^\s*#define\s", body, re.M))
        self.assertEqual(["far", "near", "IN", "OUT"], re.findall(r"^#undef (\w+)$", body, re.M))
        self.assertEqual([], re.findall(r"^\s*#if defined\(_WIN32\)", body, re.M),
                         "a _WIN32-only guard makes the shim untestable off Windows; it is #ifdef-guarded instead")

    def test_every_hip_header_of_the_shim_directory_includes_it(self):
        """Each shim header that reaches a HIP/hipBLAS system header clears the legacy macros right after it."""
        offenders = []
        for h in sorted(SHIM_DIR.glob("*.h")):
            if h.name == SHIM.name:
                continue
            lines = h.read_text(encoding="utf-8").splitlines()
            sys_inc = next((i for i, l in enumerate(lines)
                            if re.match(r"\s*#include\s*[<](hip|hipblas)/", l)), None)
            if sys_inc is None:
                continue
            after = "\n".join(lines[sys_inc:])
            if "win_legacy_macros.h" not in after:
                offenders.append(f"{h.relative_to(ROOT)}:{sys_inc + 1} includes a HIP header without the shim after it")
        self.assertEqual([], offenders)


if __name__ == "__main__":
    unittest.main(verbosity=2)
