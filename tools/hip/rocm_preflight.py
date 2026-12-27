#!/usr/bin/env python3
"""Zero-GPU ROCm / TheRock + hipBLASLt Tensile catalog preflight.

Verifies a ROCm prefix (such as ~/rocm/install or /opt/rocm/core-10.2) without touching a GPU:
  1. Dynamic ROCM_PATH resolution: --rocm-path > $ROCM_PATH > $HIP_PATH >
     ~/rocm/install > /opt/rocm/core-10.2 > /opt/rocm
  2. HIP C++ compiler presence (prefers bin/amdclang++, falls back to llvm/bin/clang++ or lib/llvm/bin/clang++)
  3. HSA_OVERRIDE_GFX_VERSION guardrail (warns when set; fails with --strict-env)
  4. hipblaslt-version.h parsing (e.g. 1.4.1 -> 100401, 1.5.0 -> 100500)
  5. Tensile catalog inspection: accepts uncompressed .dat, .dat.zlib, and zlib-compressed .dat
     files under lib/hipblaslt/library/<arch>/ (or flat library/ or lib64/), verifying zlib
     decompression integrity and counting .co / .hsaco code objects
  6. Matching tools/hip/<arch>-hipblaslt-<version>.txt header + row count receipt

Exit codes: 0 = pass, 1 = preflight check failed, 3 = setup error (prefix missing).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import zlib
from pathlib import Path

DEFAULT_CANDIDATES = (
    "~/rocm/install",
    "/opt/rocm/core-10.2",
    "/opt/rocm",
)
COMPILER_RELS = (
    "bin/amdclang++",
    "llvm/bin/clang++",
    "lib/llvm/bin/clang++",
)
DENSE_BUCKETS = (128, 256, 512, 1024, 2048, 4096, 8192, 16384)
VERSION_RE = re.compile(r"^\s*#define\s+HIPBLASLT_VERSION_(MAJOR|MINOR|PATCH)\s+(\d+)\b", re.M)


def resolve_rocm_path(
    explicit: str | None = None,
    env: dict[str, str] | None = None,
    home: Path | None = None,
    candidates: tuple[str, ...] = DEFAULT_CANDIDATES,
) -> Path | None:
    if explicit:
        return Path(explicit).expanduser()
    env = os.environ if env is None else env
    for key in ("ROCM_PATH", "HIP_PATH"):
        val = env.get(key, "").strip()
        if val:
            return Path(val).expanduser()
    base_home = Path.home() if home is None else home
    for raw in candidates:
        cand = base_home / raw[2:] if raw.startswith("~/") else Path(raw)
        if cand.exists():
            return cand
    return None


def find_compiler(rocm: Path) -> Path | None:
    for rel in COMPILER_RELS:
        cand = rocm / rel
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand
    for rel in COMPILER_RELS:
        cand = rocm / rel
        if cand.is_file():
            return cand
    return None


def parse_hipblaslt_version(rocm: Path) -> tuple[str | None, int | None]:
    hdr = rocm / "include" / "hipblaslt" / "hipblaslt-version.h"
    if not hdr.is_file():
        return None, None
    text = hdr.read_text(encoding="utf-8", errors="replace")
    parts = {m.group(1): int(m.group(2)) for m in VERSION_RE.finditer(text)}
    if not all(k in parts for k in ("MAJOR", "MINOR", "PATCH")):
        return None, None
    maj, mn, pat = parts["MAJOR"], parts["MINOR"], parts["PATCH"]
    return f"{maj}.{mn}.{pat}", maj * 100000 + mn * 100 + pat


def is_zlib_stream(data: bytes) -> bool:
    """True when bytes begin with a valid 2-byte RFC 1950 zlib header (CMF=0x78)."""
    if len(data) < 2 or data[0] != 0x78:
        return False
    return ((data[0] << 8) + data[1]) % 31 == 0


def inspect_tensile_library(rocm: Path, arch: str, verify_all_zlib: bool = False) -> dict:
    search_dirs = [
        (rocm / "lib" / "hipblaslt" / "library" / arch, True),
        (rocm / "lib64" / "hipblaslt" / "library" / arch, True),
        (rocm / "lib" / "hipblaslt" / "library", False),
        (rocm / "lib64" / "hipblaslt" / "library", False),
    ]
    lib_dir: Path | None = None
    arch_scoped = False
    for cand, scoped in search_dirs:
        if cand.is_dir():
            lib_dir = cand
            arch_scoped = scoped
            break

    result: dict = {
        "library_dir": str(lib_dir) if lib_dir else None,
        "dat_plain": 0,
        "dat_zlib": 0,
        "dat_raw_zlib": 0,
        "code_objects": 0,
        "zlib_verified": 0,
        "errors": [],
    }
    if lib_dir is None:
        result["errors"].append(f"hipBLASLt Tensile library directory not found for {arch} under {rocm}")
        return result

    verified_once = False
    for entry in sorted(lib_dir.iterdir()):
        if not entry.is_file():
            continue
        name = entry.name
        if not arch_scoped and arch not in name:
            continue
        if name.endswith(".co") or name.endswith(".hsaco") or f"{arch}.hsaco" in name:
            result["code_objects"] += 1
        elif name.endswith(".dat.zlib"):
            result["dat_zlib"] += 1
            if verify_all_zlib or not verified_once:
                try:
                    raw = entry.read_bytes()
                    out = zlib.decompress(raw)
                    if not out:
                        result["errors"].append(f"empty decompressed payload in {name}")
                    else:
                        result["zlib_verified"] += 1
                        verified_once = True
                except (OSError, zlib.error) as exc:
                    result["errors"].append(f"corrupt zlib Tensile catalog {name}: {exc}")
        elif name.endswith(".dat"):
            try:
                head = entry.read_bytes() if verify_all_zlib or not verified_once else entry.open("rb").read(2)
            except OSError as exc:
                result["errors"].append(f"cannot read Tensile catalog {name}: {exc}")
                continue
            if is_zlib_stream(head):
                result["dat_raw_zlib"] += 1
                if verify_all_zlib or not verified_once:
                    try:
                        raw = head if len(head) > 2 else entry.read_bytes()
                        out = zlib.decompress(raw)
                        if not out:
                            result["errors"].append(f"empty decompressed payload in {name}")
                        else:
                            result["zlib_verified"] += 1
                            verified_once = True
                    except (OSError, zlib.error) as exc:
                        result["errors"].append(f"corrupt zlib-encoded .dat catalog {name}: {exc}")
            else:
                result["dat_plain"] += 1

    total_dat = result["dat_plain"] + result["dat_zlib"] + result["dat_raw_zlib"]
    if total_dat == 0:
        result["errors"].append(f"no Tensile .dat or .dat.zlib catalogs found for {arch} in {lib_dir}")
    return result


def inspect_tuning_table(repo_root: Path, arch: str, version: int | None) -> dict:
    info: dict = {"path": None, "exists": False, "rows": 0, "header_ok": False, "missing_buckets": [], "advisory": None}
    if version is None:
        return info
    path = repo_root / "tools" / "hip" / f"{arch}-hipblaslt-{version}.txt"
    info["path"] = str(path)
    if not path.is_file():
        info["advisory"] = f"no tuning table at {path.name}; engine will use hipBLASEx fallback until calibrated"
        return info
    info["exists"] = True
    saw_header = False
    buckets: set[int] = set()
    rows = 0
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        toks = s.split()
        if not saw_header:
            info["header_ok"] = len(toks) == 3 and toks[0] == "STRATA_HIPBLASLT_TUNING_V1" and toks[1] == arch and toks[2] == str(version)
            saw_header = True
            continue
        if len(toks) == 6:
            rows += 1
            try:
                buckets.add(int(toks[4]))
            except ValueError:
                pass
    info["rows"] = rows
    info["missing_buckets"] = [b for b in DENSE_BUCKETS if b not in buckets]
    if info["missing_buckets"]:
        info["advisory"] = (
            f"{path.name} has {rows} rows and lacks token buckets {info['missing_buckets']}; "
            "re-calibrate with tune_hipblaslt --workspace-mib 32 before promoting"
        )
    return info


def run_preflight(
    repo_root: Path,
    arch: str = "gfx1151",
    explicit_rocm: str | None = None,
    env: dict[str, str] | None = None,
    strict_env: bool = False,
    verify_all_zlib: bool = False,
) -> tuple[int, dict]:
    env = os.environ if env is None else env
    rocm = resolve_rocm_path(explicit=explicit_rocm, env=env)
    report: dict = {
        "arch": arch,
        "rocm_path": str(rocm) if rocm else None,
        "compiler": None,
        "hsa_override_gfx_version": env.get("HSA_OVERRIDE_GFX_VERSION") or None,
        "hipblaslt_version_str": None,
        "hipblaslt_version": None,
        "tensile": None,
        "tuning_table": None,
        "warnings": [],
        "errors": [],
    }
    if rocm is None or not rocm.is_dir():
        report["errors"].append(f"ROCm prefix not found (checked --rocm-path, ROCM_PATH, HIP_PATH, {', '.join(DEFAULT_CANDIDATES)})")
        return 3, report

    hsa_override = env.get("HSA_OVERRIDE_GFX_VERSION", "").strip()
    if hsa_override:
        msg = f"HSA_OVERRIDE_GFX_VERSION={hsa_override} is set; leave unset for native {arch} / ROCm 10.2"
        if strict_env:
            report["errors"].append(msg)
        else:
            report["warnings"].append(msg)

    compiler = find_compiler(rocm)
    report["compiler"] = str(compiler) if compiler else None
    if compiler is None:
        report["errors"].append(f"no HIP compiler ({', '.join(COMPILER_RELS)}) found under {rocm}")

    ver_str, ver_int = parse_hipblaslt_version(rocm)
    report["hipblaslt_version_str"] = ver_str
    report["hipblaslt_version"] = ver_int
    if ver_int is None:
        report["warnings"].append(f"hipblaslt-version.h not found or unparseable under {rocm}")

    tensile = inspect_tensile_library(rocm, arch, verify_all_zlib=verify_all_zlib)
    report["tensile"] = tensile
    report["errors"].extend(tensile["errors"])

    tuning = inspect_tuning_table(repo_root, arch, ver_int)
    report["tuning_table"] = tuning
    if tuning.get("advisory"):
        report["warnings"].append(tuning["advisory"])
    if tuning.get("exists") and not tuning.get("header_ok"):
        report["errors"].append(f"tuning table header mismatch in {tuning['path']}")

    return (0 if not report["errors"] else 1), report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Zero-GPU ROCm / hipBLASLt Tensile catalog preflight")
    ap.add_argument("--rocm-path", default=None, help="Explicit ROCm prefix (overrides ROCM_PATH / HIP_PATH)")
    ap.add_argument("--arch", default="gfx1151", help="Target GPU architecture (default: gfx1151)")
    ap.add_argument("--repo-root", default=None, help="Repository root (default: two levels above this script)")
    ap.add_argument("--strict-env", action="store_true", help="Fail if HSA_OVERRIDE_GFX_VERSION is set")
    ap.add_argument("--verify-all-zlib", action="store_true", help="Decompress every zlib Tensile catalog, not just a sample")
    ap.add_argument("--json", action="store_true", help="Emit JSON receipt")
    args = ap.parse_args(argv)

    repo_root = Path(args.repo_root).resolve() if args.repo_root else Path(__file__).resolve().parents[2]
    rc, report = run_preflight(
        repo_root=repo_root,
        arch=args.arch,
        explicit_rocm=args.rocm_path,
        strict_env=args.strict_env,
        verify_all_zlib=args.verify_all_zlib,
    )
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        status = "PASS" if rc == 0 else ("SETUP ERROR" if rc == 3 else "FAIL")
        print(f"{status}: arch={report['arch']} rocm={report['rocm_path']} compiler={report['compiler']}")
        if report["hipblaslt_version"] is not None:
            print(f"  hipblaslt: {report['hipblaslt_version_str']} ({report['hipblaslt_version']})")
        if report["tensile"]:
            t = report["tensile"]
            print(
                f"  tensile: dir={t['library_dir']} dat_plain={t['dat_plain']} "
                f"dat_zlib={t['dat_zlib']} dat_raw_zlib={t['dat_raw_zlib']} "
                f"code_objects={t['code_objects']} zlib_verified={t['zlib_verified']}"
            )
        if report["tuning_table"] and report["tuning_table"]["exists"]:
            tt = report["tuning_table"]
            print(f"  tuning: {Path(tt['path']).name} rows={tt['rows']} header_ok={tt['header_ok']}")
        for w in report["warnings"]:
            print(f"  WARN: {w}")
        for e in report["errors"]:
            print(f"  ERROR: {e}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
