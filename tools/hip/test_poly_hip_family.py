"""Tests for tools/hip/poly_hip_family.py - the family table mined from PolyStrata v0.2.20-poly.9 (b9eced7b) -
and its agreement with the architecture lists and tuning tables this directory actually carries.

    python -m unittest tools.hip.test_poly_hip_family

The point of the last two tests is that the mined table is not decoration: the architectures the Windows HIP
package builds for, and every hipBLASLt tuning table shipped here, have to sit inside it, or a benchmark run
stamped with a family name would be stamped with a name that does not describe the build.
"""
from __future__ import annotations

import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import poly_hip_family as F  # noqa: E402


class Classification(unittest.TestCase):
    def test_one_family_per_generation(self):
        for fam, archs in F.POLY_HIP_FAMILIES.items():
            for a in archs:
                self.assertEqual(F.poly_hip_family([a]), fam, a)

    def test_a_strix_halo_host_is_rdna3(self):
        """gfx1151 shares rdna3's ISA and build; its memory system is the APU's, which is guarded elsewhere."""
        self.assertEqual(F.poly_hip_family("gfx1151"), "rdna3")
        self.assertEqual(F.poly_hip_family(["GFX1151"]), "rdna3")
        self.assertEqual(F.poly_hip_family("gfx1151:s"), "rdna3")
        self.assertEqual(F.poly_hip_family("gfx1150"), "igpu")

    def test_mixed_and_unknown_are_refused(self):
        self.assertIsNone(F.poly_hip_family(["gfx1201", "gfx1100"]))     # rdna4 + rdna3
        self.assertIsNone(F.poly_hip_family(["gfx1151", "gfx1150"]))     # rdna3 + igpu
        self.assertIsNone(F.poly_hip_family(["gfx906"]))                 # wave64: no prebuilt family for it
        self.assertIsNone(F.poly_hip_family([]))
        self.assertIsNone(F.poly_hip_family(None))
        self.assertEqual(F.families_of(["gfx1201", "gfx1030"]), ["rdna4", "rdna2"], "table order")

    def test_separators_and_duplicates(self):
        self.assertEqual(F.arch_set("gfx1100;gfx1101;gfx1100"), {"gfx1100", "gfx1101"})
        self.assertEqual(F.poly_hip_family("gfx1100,gfx1101"), "rdna3")

    def test_host_probe_reads_a_fixture(self):
        self.assertEqual(F.host_archs([["/definitely/not/here"]]), [])
        # a command that prints a Name: line the way rocminfo does is enough
        self.assertEqual(F.host_archs([["sh", "-c", "echo 'Name:                    gfx1151'"]]), ["gfx1151"])


class AgreesWithThisTree(unittest.TestCase):
    def test_the_windows_package_arch_list_is_fully_classified(self):
        bat = (ROOT / "tools" / "hip" / "build_windows.bat").read_text(encoding="utf-8")
        m = re.search(r'STRATA_HIP_ARCHS=([^\r\n"]+)', bat)
        self.assertIsNotNone(m, "build_windows.bat no longer names its default architectures")
        archs = F.arch_set(m.group(1))  # type: ignore[union-attr]
        self.assertTrue(archs, "the default architecture list is empty")
        unclassified = sorted(a for a in archs if F.poly_hip_family([a]) is None)
        self.assertEqual([], unclassified,
                         f"build_windows.bat packages architectures with no family: {unclassified}")

    def test_every_hipblaslt_table_belongs_to_a_known_arch(self):
        tables = sorted(p.name for p in (ROOT / "tools" / "hip").glob("gfx*-hipblaslt-*.txt"))
        self.assertTrue(tables, "no tuning tables found: this test has lost what it checks")
        unknown = sorted(name for name in tables
                         if F.poly_hip_family([name.split("-", 1)[0]]) is None)
        self.assertEqual([], unknown, f"tuning tables for architectures outside the family table: {unknown}")

    def test_the_primary_target_of_the_makefile_has_a_family(self):
        mk = (ROOT / "Makefile").read_text(encoding="utf-8")
        m = re.search(r"AMDGPU_TARGETS\s*\?=\s*(\S+)", mk)
        self.assertIsNotNone(m, "the Makefile no longer names AMDGPU_TARGETS")
        target = m.group(1)  # type: ignore[union-attr]
        self.assertIsNotNone(F.poly_hip_family(target), f"{target} has no HIP family")


if __name__ == "__main__":
    unittest.main(verbosity=2)
