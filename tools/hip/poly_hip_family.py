#!/usr/bin/env python3
"""The AMD HIP GPU families a strata-poly build belongs to.

Mined from VecSzn/PolyStrata `release/poly9-rc` (tag `v0.2.20-poly.9`, head `b9eced7b`, "setup: add family-split
AMD HIP prebuilt strata-poly support and release packager"), which carries the same table as `POLY_HIP_FAMILIES`
and `poly_hip_family()` inside its `terminal/setup.py`.  This fork has no installer (UPSTREAM.md, rule 2), so the
table lands here and its consumers are the ones this tree actually has:

* bench/ab/ab_run.py stamps the host's family into a run's provenance and refuses to compare two hosts whose
  families differ - a hipBLASLt tuning table and an RDNA generation change the numbers, so a cross-family
  comparison of `strata-poly` against `llama.cpp`'s Vulkan arm would be measuring the wrong thing;
* tools/hip/test_poly_hip_family.py checks the table against the architecture list tools/hip/build_windows.bat
  packages and against the hipBLASLt tuning tables this directory holds.

The families exist because a HIP build carries one device code object per architecture and a shipped archive has
to stay well under GitHub's 2 GiB per-asset limit.  `gfx1151` (Strix Halo) sits with `rdna3` exactly as upstream
puts it: the same ISA generation, so the same build and the same tuning shape - which is *not* the same thing as
the same memory system (an APU's GTT pages are host RAM), and bench/ab/ says so where it guards memory.
"""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

POLY_HIP_FAMILIES: dict[str, tuple[str, ...]] = {
    "rdna4": ("gfx1200", "gfx1201"),
    "rdna3": ("gfx1100", "gfx1101", "gfx1102", "gfx1151"),
    "igpu": ("gfx1103", "gfx1150"),
    "rdna2": ("gfx1030", "gfx1031", "gfx1032"),
    "rdna1": ("gfx1010", "gfx1012"),
}

FAMILY_ORDER = tuple(POLY_HIP_FAMILIES)


def arch_set(archs) -> set[str]:
    """The lowercase architecture names in a card list, a BUILD.json, or a CMAKE_HIP_ARCHITECTURES string.

    CMake entries can carry the `:s`/`:g` feature suffixes and both `;` and `,` appear as separators in this
    project's Makefile and .bat files; `gfx1151:s` and `gfx1151` are the same card to a family.
    """
    if archs is None:
        return set()
    raw = [a for a in str(archs).replace(";", ",").split(",")] if isinstance(archs, str) else list(archs)
    out = set()
    for a in raw:
        a = str(a).strip().lower()
        if a:
            out.add(a.split(":")[0])
    return out


def poly_hip_family(archs) -> str | None:
    """The one family covering every selected arch, or None when they are mixed or the arch is unsupported."""
    cards = arch_set(archs)
    if not cards:
        return None
    for fam, fam_archs in POLY_HIP_FAMILIES.items():
        if cards <= set(fam_archs):
            return fam
    return None


def families_of(archs) -> list[str]:
    """Every family the arch set touches, in table order.  More than one is what poly_hip_family() calls mixed."""
    cards = arch_set(archs)
    if not cards:
        return []
    return [f for f, fam_archs in POLY_HIP_FAMILIES.items() if cards & set(fam_archs)]


def build_json_archs(eng) -> list[str]:
    """The architectures a built engine folder records in its BUILD.json, [] when it records none."""
    try:
        meta = json.loads((Path(eng) / "BUILD.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    raw = meta.get("archs") or []
    return sorted(arch_set(raw))


def host_archs(commands: list[list[str]] | None = None, timeout: int = 30) -> list[str]:
    """This machine's AMD architectures, from `rocminfo` or `rocm-smi` - whichever answers first.

    `commands` replaces the probe list so a test can hand it a fixture instead of a GPU.  [] when the host cannot
    say; the caller decides whether an unknown host is a reason to refuse.
    """
    for cmd in (commands if commands is not None else [["rocminfo"], ["rocm-smi", "--showhw"]]):
        try:
            out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout).stdout
        except (OSError, subprocess.SubprocessError):
            continue
        found = re.findall(r"\bgfx[0-9a-z]+\b", out)
        if found:
            return sorted(set(found))
    return []
