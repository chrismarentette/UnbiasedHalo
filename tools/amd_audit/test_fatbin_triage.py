"""Host-only tests for tools/amd_audit/fatbin_triage.py.

No GPU, no ROCm, no real llvm tools: ``subprocess.run`` is mocked and the
AMDGCN fatbin is a synthetic payload.  Covers the three surfaces this card
touched:

  * ``find_llvm_bin()`` — explicit ``--llvm-bin``, ``ROCM_PATH``/``HIP_PATH``
    env discovery (the path that regressed when ``import os`` was missing), and
    a clean ``SystemExit`` when ``llvm-readelf`` is absent everywhere.
  * the ``--require-clean`` 0-spill gate — 0-spill passes ``rc=0``; a non-zero
    spill slot OR ``uses_dynamic_stack`` fails ``rc=2``.
  * ``--json`` receipt writing.

    python3 -m unittest discover -s tools/amd_audit -p "test_*.py" -v
"""
from __future__ import annotations

import contextlib
import io
import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fatbin_triage as FT  # noqa: E402

EM_AMDGPU = 224


def amdelf(e_machine: int = EM_AMDGPU, size: int = 64) -> bytes:
    """A synthetic AMDGCN ELF: ``\\x7fELF`` magic + e_machine at offset 18."""
    buf = bytearray(size)
    buf[0:4] = b"\x7fELF"
    buf[18:20] = struct.pack("<H", e_machine)
    return bytes(buf)


def notes_text(kernels: list[dict], target: str = "gfx1151") -> str:
    """llvm-readelf --notes-shaped text the triage parser can consume."""
    lines = ["Displaying notes findings found in section .note.AMDGPU:", ""]
    for k in kernels:
        lines.append("  - .args:")
        lines.append(f"    .name:              {k['name']}")
        lines.append(f"    .vgpr_count:        {k.get('vgpr', 0)}")
        lines.append(f"    .sgpr_count:        {k.get('sgpr', 0)}")
        lines.append(f"    .vgpr_spill_count:  {k.get('vgpr_spill', 0)}")
        lines.append(f"    .sgpr_spill_count:  {k.get('sgpr_spill', 0)}")
        lines.append(f"    .uses_dynamic_stack: {'true' if k.get('dynamic_stack') else 'false'}")
        lines.append(f"    .workgroup_processor_mode: {k.get('wave32', 1)}")
        lines.append(f"    .group_segment_fixed_size: {k.get('lds', 0)}")
    lines.append(f"amdhsa.target: {target}")
    return "\n".join(lines) + "\n"


def fake_run(readelf_text: str):
    """Stand-in for subprocess.run: llvm-readelf -> canned notes, c++filt -> identity."""
    def _run(cmd, input=None, capture_output=False, text=False, timeout=None, **kw):
        prog = str(cmd[0])
        if prog.endswith("llvm-readelf"):
            return subprocess.CompletedProcess(cmd, 0, stdout=readelf_text, stderr="")
        if prog.endswith("c++filt"):
            return subprocess.CompletedProcess(cmd, 0, stdout=(input or ""), stderr="")
        raise AssertionError(f"unexpected subprocess call: {cmd}")
    return _run


def run_main(argv: list[str], readelf_text: str):
    """Run fatbin_triage.main() with mocked subprocess; return (rc, stdout, stderr)."""
    out, err = io.StringIO(), io.StringIO()
    with mock.patch.object(sys, "argv", ["fatbin_triage"] + argv):
        with mock.patch.object(FT.subprocess, "run", new=fake_run(readelf_text)):
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                rc = FT.main()
    return rc, out.getvalue(), err.getvalue()


def write_fatbin(td: Path, bundles: list[bytes]) -> Path:
    """Dumped .hip_fatbin .bin: an 8-byte non-ELF header, then the AMDGCN bundles.

    extract_bundles scans for ``\\x7fELF`` at 8-aligned offsets, and its first
    ``find`` starts at index 3 (``i+4`` with ``i=-1``), so a bundle sitting at
    offset 0 would be skipped.  A real .hip_fatbin always has a fat-binary header
    ahead of the code objects; the header keeps every bundle at an 8-aligned offset.
    """
    payload = b"\x00" * 8  # fat-binary header stand-in (never an ELF magic)
    for b in bundles:
        payload += b
    p = td / "hip_fatbin.bin"
    p.write_bytes(payload)
    return p


def stub_llvm_bin(td: Path) -> Path:
    """A fake llvm bin dir (llvm-readelf present) so find_llvm_bin() succeeds.

    The stub is never executed: subprocess.run is mocked, so it only has to exist.
    """
    (td / "llvm-readelf").write_text("#!/bin/sh\n")
    return td


class FindLlvmBinTests(unittest.TestCase):
    def test_explicit_llvm_bin(self):
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / "llvm-readelf").write_text("#!/bin/sh\n")
            self.assertEqual(FT.find_llvm_bin(td), Path(td))

    def test_rocm_path_env(self):
        with tempfile.TemporaryDirectory() as td:
            bindir = Path(td) / "lib/llvm/bin"
            bindir.mkdir(parents=True)
            (bindir / "llvm-readelf").write_text("#!/bin/sh\n")
            env = {"ROCM_PATH": td, "HIP_PATH": ""}
            with mock.patch.dict("os.environ", env, clear=False):
                self.assertEqual(FT.find_llvm_bin(None), bindir)

    def test_hip_path_env(self):
        with tempfile.TemporaryDirectory() as td:
            bindir = Path(td) / "llvm/bin"
            bindir.mkdir(parents=True)
            (bindir / "llvm-readelf").write_text("#!/bin/sh\n")
            env = {"ROCM_PATH": "", "HIP_PATH": td}
            with mock.patch.dict("os.environ", env, clear=False):
                self.assertEqual(FT.find_llvm_bin(None), bindir)

    def test_missing_llvm_readelf_exits_cleanly(self):
        # No candidate anywhere has llvm-readelf -> SystemExit, not NameError/traceback.
        with mock.patch.dict("os.environ", {"ROCM_PATH": "", "HIP_PATH": ""}, clear=False):
            with mock.patch.object(Path, "exists", return_value=False):
                with self.assertRaises(SystemExit) as ctx:
                    FT.find_llvm_bin(None)
        self.assertIn("llvm-readelf not found", str(ctx.exception))


class RequireCleanGateTests(unittest.TestCase):
    def _run(self, kernels, regex):
        with tempfile.TemporaryDirectory() as td:
            target = write_fatbin(Path(td), [amdelf()])
            stub_llvm_bin(Path(td))
            return run_main([str(target), "--llvm-bin", td, "--require-clean", regex],
                            notes_text(kernels))

    def test_zero_spill_passes_rc0(self):
        kernels = [
            {"name": "kernel_a", "vgpr": 40, "sgpr": 24},
            {"name": "kernel_b", "vgpr": 48, "sgpr": 32},
        ]
        rc, out, err = self._run(kernels, "kernel")
        self.assertEqual(rc, 0, msg=f"stdout={out!r} stderr={err!r}")
        self.assertIn("PASS: 0-spill audit", out)

    def test_nonzero_vgpr_spill_fails_rc2(self):
        kernels = [
            {"name": "kernel_a", "vgpr": 40, "sgpr": 24},
            {"name": "kernel_b", "vgpr": 48, "sgpr": 32, "vgpr_spill": 3},
        ]
        rc, out, err = self._run(kernels, "kernel")
        self.assertEqual(rc, 2, msg=f"stdout={out!r} stderr={err!r}")
        self.assertIn("FAIL: spill-bound", err)

    def test_uses_dynamic_stack_fails_rc2(self):
        kernels = [
            {"name": "kernel_a", "vgpr": 40, "sgpr": 24},
            {"name": "kernel_b", "vgpr": 48, "sgpr": 32, "dynamic_stack": True},
        ]
        rc, out, err = self._run(kernels, "kernel")
        self.assertEqual(rc, 2, msg=f"stdout={out!r} stderr={err!r}")
        self.assertIn("FAIL: spill-bound", err)
        self.assertIn("dynamic_stack=True", err)

    def test_regex_matching_zero_kernels_is_setup_error_rc2(self):
        kernels = [{"name": "kernel_a", "vgpr": 40, "sgpr": 24}]
        rc, out, err = self._run(kernels, "nomatchzzz")
        self.assertEqual(rc, 2, msg=f"stdout={out!r} stderr={err!r}")
        self.assertIn("SETUP ERROR", err)


class JsonReceiptTests(unittest.TestCase):
    def test_json_receipt_written(self):
        kernels = [
            {"name": "kernel_a", "vgpr": 40, "sgpr": 24},
            {"name": "kernel_b", "vgpr": 48, "sgpr": 32, "vgpr_spill": 3},
        ]
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            target = write_fatbin(td, [amdelf()])
            stub_llvm_bin(td)
            jpath = td / "receipt.json"
            rc, out, err = run_main(
                [str(target), "--llvm-bin", str(td), "--json", str(jpath)],
                notes_text(kernels))
            self.assertEqual(rc, 0, msg=f"stdout={out!r} stderr={err!r}")
            self.assertTrue(jpath.is_file(), "json receipt not written")
            data = json.loads(jpath.read_text())
            self.assertEqual(data["tool"], "fatbin_triage")
            self.assertEqual(data["kernels_total"], 2)
            self.assertEqual(data["spill_bound"], ["kernel_b"])
            names = {k["name"] for k in data["kernels"]}
            self.assertEqual(names, {"kernel_a", "kernel_b"})
            self.assertIn("json ->", out)


if __name__ == "__main__":
    unittest.main()