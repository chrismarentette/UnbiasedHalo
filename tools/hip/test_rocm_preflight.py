"""Unit tests for tools/hip/rocm_preflight.py (zero-GPU, synthetic ROCm/TheRock trees)."""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import rocm_preflight as P  # noqa: E402


def make_fake_rocm(
    root: Path,
    arch: str = "gfx1151",
    major: int = 1,
    minor: int = 5,
    patch: int = 0,
    compiler_rel: str = "bin/amdclang++",
    scoped: bool = True,
    catalogs: dict[str, bytes] | None = None,
) -> Path:
    comp = root / compiler_rel
    comp.parent.mkdir(parents=True, exist_ok=True)
    comp.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    os.chmod(comp, 0o755)

    hdr = root / "include" / "hipblaslt" / "hipblaslt-version.h"
    hdr.parent.mkdir(parents=True, exist_ok=True)
    hdr.write_text(
        f"#define HIPBLASLT_VERSION_MAJOR {major}\n"
        f"#define HIPBLASLT_VERSION_MINOR {minor}\n"
        f"#define HIPBLASLT_VERSION_PATCH {patch}\n",
        encoding="utf-8",
    )

    lib = root / "lib" / "hipblaslt" / "library"
    if scoped:
        lib = lib / arch
    lib.mkdir(parents=True, exist_ok=True)
    if catalogs is not None:
        for name, data in catalogs.items():
            (lib / name).write_bytes(data)
    return root


class ResolveOrderTests(unittest.TestCase):
    def test_explicit_beats_env_and_hip_path(self):
        with tempfile.TemporaryDirectory() as td:
            p = P.resolve_rocm_path(
                explicit=str(Path(td) / "explicit"),
                env={"ROCM_PATH": str(Path(td) / "rocm"), "HIP_PATH": str(Path(td) / "hip")},
                home=Path(td),
                candidates=(),
            )
            self.assertEqual(p, Path(td) / "explicit")

    def test_rocm_path_beats_hip_path(self):
        p = P.resolve_rocm_path(env={"ROCM_PATH": "/a", "HIP_PATH": "/b"}, candidates=())
        self.assertEqual(p, Path("/a"))

    def test_hip_path_used_when_rocm_path_unset(self):
        p = P.resolve_rocm_path(env={"HIP_PATH": "/opt/rocm/core-10.2"}, candidates=())
        self.assertEqual(p, Path("/opt/rocm/core-10.2"))

    def test_fallback_prefers_home_then_core102_then_opt_rocm(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            core = base / "core-10.2"
            opt = base / "opt-rocm"
            home_inst = base / "rocm" / "install"
            opt.mkdir(parents=True)
            core.mkdir(parents=True)
            cands = ("~/rocm/install", str(core), str(opt))
            self.assertEqual(P.resolve_rocm_path(env={}, home=base, candidates=cands), core)
            home_inst.mkdir(parents=True)
            self.assertEqual(P.resolve_rocm_path(env={}, home=base, candidates=cands), home_inst)


class PreflightCatalogTests(unittest.TestCase):
    def test_accepts_dat_zlib_100500_and_reports_32row_advisory(self):
        with tempfile.TemporaryDirectory() as td:
            payload = zlib.compress(b"\x82\xa9solutions\xdc\x00\x01")
            rocm = make_fake_rocm(
                Path(td),
                catalogs={
                    "TensileLibrary_gfx1151.dat.zlib": payload,
                    "TensileLibrary_gfx1151.co": b"\x7fELF",
                },
            )
            rc, rep = P.run_preflight(ROOT, arch="gfx1151", explicit_rocm=str(rocm), env={})
            self.assertEqual(rc, 0, rep)
            self.assertEqual(rep["hipblaslt_version"], 100500)
            self.assertEqual(rep["tensile"]["dat_zlib"], 1)
            self.assertEqual(rep["tensile"]["code_objects"], 1)
            self.assertEqual(rep["tensile"]["zlib_verified"], 1)
            self.assertTrue(rep["tuning_table"]["exists"])
            self.assertEqual(rep["tuning_table"]["rows"], 32)
            self.assertTrue(rep["tuning_table"]["missing_buckets"])
            self.assertTrue(any("gfx1151-hipblaslt-100500.txt" in w for w in rep["warnings"]))

    def test_accepts_raw_zlib_encoded_dat_file(self):
        with tempfile.TemporaryDirectory() as td:
            payload = zlib.compress(b"tensile-msgpack-payload")
            rocm = make_fake_rocm(
                Path(td),
                major=1,
                minor=4,
                patch=1,
                compiler_rel="lib/llvm/bin/clang++",
                catalogs={"TensileLibrary_gfx1151.dat": payload},
            )
            rc, rep = P.run_preflight(ROOT, arch="gfx1151", explicit_rocm=str(rocm), env={}, verify_all_zlib=True)
            self.assertEqual(rc, 0, rep)
            self.assertEqual(rep["hipblaslt_version"], 100401)
            self.assertEqual(rep["tensile"]["dat_raw_zlib"], 1)
            self.assertEqual(rep["tensile"]["zlib_verified"], 1)
            self.assertEqual(rep["tuning_table"]["missing_buckets"], [])

    def test_accepts_uncompressed_dat_in_flat_library(self):
        with tempfile.TemporaryDirectory() as td:
            rocm = make_fake_rocm(
                Path(td),
                scoped=False,
                catalogs={"TensileLibrary_gfx1151.dat": b"plain-msgpack-data"},
            )
            rc, rep = P.run_preflight(ROOT, arch="gfx1151", explicit_rocm=str(rocm), env={})
            self.assertEqual(rc, 0, rep)
            self.assertEqual(rep["tensile"]["dat_plain"], 1)

    def test_rejects_corrupt_dat_zlib(self):
        with tempfile.TemporaryDirectory() as td:
            rocm = make_fake_rocm(
                Path(td),
                catalogs={"TensileLibrary_gfx1151.dat.zlib": b"not-valid-zlib-data"},
            )
            rc, rep = P.run_preflight(ROOT, arch="gfx1151", explicit_rocm=str(rocm), env={})
            self.assertEqual(rc, 1)
            self.assertTrue(any("corrupt zlib" in e for e in rep["errors"]))

    def test_rejects_empty_library_dir(self):
        with tempfile.TemporaryDirectory() as td:
            rocm = make_fake_rocm(Path(td), catalogs={})
            rc, rep = P.run_preflight(ROOT, arch="gfx1151", explicit_rocm=str(rocm), env={})
            self.assertEqual(rc, 1)
            self.assertTrue(any("no Tensile" in e for e in rep["errors"]))

    def test_hsa_override_warns_and_strict_fails(self):
        with tempfile.TemporaryDirectory() as td:
            rocm = make_fake_rocm(
                Path(td),
                catalogs={"TensileLibrary_gfx1151.dat.zlib": zlib.compress(b"ok")},
            )
            rc_warn, rep_warn = P.run_preflight(
                ROOT, arch="gfx1151", explicit_rocm=str(rocm),
                env={"HSA_OVERRIDE_GFX_VERSION": "11.5.1"},
            )
            self.assertEqual(rc_warn, 0)
            self.assertTrue(any("HSA_OVERRIDE_GFX_VERSION" in w for w in rep_warn["warnings"]))

            rc_strict, rep_strict = P.run_preflight(
                ROOT, arch="gfx1151", explicit_rocm=str(rocm),
                env={"HSA_OVERRIDE_GFX_VERSION": "11.5.1"},
                strict_env=True,
            )
            self.assertEqual(rc_strict, 1)
            self.assertTrue(any("HSA_OVERRIDE_GFX_VERSION" in e for e in rep_strict["errors"]))

    def test_missing_rocm_returns_setup_error_3(self):
        with tempfile.TemporaryDirectory() as td:
            rc, rep = P.run_preflight(ROOT, arch="gfx1151", explicit_rocm=str(Path(td) / "missing"), env={})
            self.assertEqual(rc, 3)
            self.assertTrue(rep["errors"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
