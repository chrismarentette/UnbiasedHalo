#!/usr/bin/env python3
"""fatbin_triage.py — gfx1151 hot-kernel triage over a host binary's .hip_fatbin.

Pillar 3 (id:654ec7) step 1: separate compute/stall/spill-bound kernels from
pure LPDDR5X bandwidth-bound decode GEMVs *before* touching instruction mix.

Method (CPU-only, no GPU window needed):
  1. `llvm-objcopy --dump-section .hip_fatbin` from the host ELF (or pass a
     raw .hip_fatbin file directly).
  2. Scan for embedded AMDGCN code objects (8-aligned ``\\x7fELF`` with
     e_machine == EM_AMDGPU) — container-version-agnostic.
  3. `llvm-readelf --notes` per bundle; parse the AMDGPU msgpack metadata
     (name, vgpr/sgpr counts, spill counts, uses_dynamic_stack, workgroup
     processor mode).
  4. Classify each kernel:
       spill-bound   : sgpr/vgpr_spill_count > 0 or uses_dynamic_stack
       near-cliff    : VGPR count just above a Wave32 occupancy cliff
                       (64/96/128 on RDNA3.5) — 1-8 VGPRs of allocator slack
                       drop the kernel a whole occupancy class
       hot           : name matches the Pillar 3 hot list (wmma/gdn/qsa/ds4/hy4)
       bw-class      : everything else (decode GEMV / bandwidth class)
  5. Emit a markdown table (stdout) and --json receipt under the caller's path.

Wave32 semantics: metadata ``.workgroup_processor_mode`` 0 == full wave
(wave64), 1 == wave32 (verified empirically on this repo's build; see
tools/amd_audit/check_wave32_tripwire.py for the shipped-kernel tripwire).

Exit codes: 0 = triage produced a report; 2 = no AMDGCN bundles found.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

EM_AMDGPU = 224
# Pillar 3 hot-kernel list (docs/ROADMAP-v0.6.0.md Pillar 3 step 1).
HOT_SUBSTRINGS = (
    "wmma_gemm", "gdn_chunk", "attn_chunk", "qsa", "ds4_tq", "ds4_iq",
    "ds4_", "hy4", "wmma", "mma_", "index", "trellis",
)
# VGPRs per wave32 on RDNA3.5 (gfx1151): 2048 VGPR-lanes / 32 lanes / W waves
# => occupancy classes at 64/96/128/256.
WAVE32_CLIFFS = (64, 96, 128, 256)


def find_llvm_bin(explicit: str | None) -> Path:
    cands = [Path(explicit)] if explicit else []
    for env in ("ROCM_PATH", "HIP_PATH"):
        val = os.environ.get(env)
        if val:
            cands += [Path(val) / "lib/llvm/bin", Path(val) / "llvm/bin"]
    home = Path.home()
    cands += [
        home / "rocm/install/lib/llvm/bin",
        Path("/opt/rocm/core-10.2/lib/llvm/bin"),
        Path("/opt/rocm/core-10.2/llvm/bin"),
        Path("/opt/rocm/lib/llvm/bin"),
        Path("/usr/lib/llvm/bin"),
    ]
    for c in cands:
        if (c / "llvm-readelf").exists():
            return c
    sys.exit("fatbin_triage: llvm-readelf not found; pass --llvm-bin")


def demangle(names: list[str], llvm_bin: Path) -> dict[str, str]:
    try:
        p = subprocess.run(["c++filt"], input="\n".join(names),
                           capture_output=True, text=True, timeout=30)
        out = p.stdout.splitlines()
        return {n: (out[i] if i < len(out) else n) for i, n in enumerate(names)}
    except (OSError, subprocess.TimeoutExpired):
        return {n: n for n in names}


def extract_bundles(payload: bytes, tmp: Path) -> list[Path]:
    offs: list[int] = []
    i = -1
    while True:
        i = payload.find(b"\x7fELF", i + 4)
        if i < 0:
            break
        if i % 8 == 0 and len(payload) > i + 20 and struct.unpack_from("<H", payload, i + 18)[0] == EM_AMDGPU:
            offs.append(i)
    out: list[Path] = []
    for n, o in enumerate(offs):
        end = offs[n + 1] if n + 1 < len(offs) else len(payload)
        p = tmp / f"bundle{n:03d}.elf"
        p.write_bytes(payload[o:end])
        out.append(p)
    return out


def dump_fatbin(target: Path, llvm_bin: Path, tmp: Path) -> Path:
    raw = tmp / "hip_fatbin.bin"
    if target.suffix == ".bin":  # already-dumped section
        raw.write_bytes(target.read_bytes())
        return raw
    p = subprocess.run([str(llvm_bin / "llvm-objcopy"),
                        str(target), "/dev/null",
                        f"--dump-section=.hip_fatbin={raw}"],
                       capture_output=True, text=True, timeout=120)
    if not raw.exists():
        sys.exit(f"fatbin_triage: no .hip_fatbin section in {target}: {p.stderr}")
    return raw


KERNEL_RE = re.compile(
    r"^  - \.args:.*?(?=^  - |^amdhsa\.target)", re.S | re.M)


def parse_notes(bundle: Path, llvm_bin: Path) -> tuple[str, list[dict]]:
    p = subprocess.run([str(llvm_bin / "llvm-readelf"), "--notes", str(bundle)],
                       capture_output=True, text=True, timeout=120)
    txt = p.stdout
    m = re.search(r"amdhsa\.target:\s*(\S+)", txt)
    target = m.group(1) if m else "?"
    kernels: list[dict] = []
    for blk in KERNEL_RE.findall(txt):
        def g(key: str, cast=int, default=None):
            mm = re.search(rf"\.{key}:\s*(\S+)", blk)
            if not mm:
                return default
            try:
                return cast(mm.group(1))
            except ValueError:
                return mm.group(1)
        name = g("name", str)
        if not name:
            continue
        kernels.append({
            "name": name,
            "vgpr": g("vgpr_count", int, 0),
            "sgpr": g("sgpr_count", int, 0),
            "vgpr_spill": g("vgpr_spill_count", int, 0),
            "sgpr_spill": g("sgpr_spill_count", int, 0),
            "dynamic_stack": g("uses_dynamic_stack", str) == "true",
            "wave32": g("workgroup_processor_mode", int) == 1,
            "lds": g("group_segment_fixed_size", int, 0),
        })
    return target, kernels


def classify(k: dict) -> list[str]:
    tags = []
    if k["vgpr_spill"] or k["sgpr_spill"] or k["dynamic_stack"]:
        tags.append("spill-bound")
    else:
        v = k["vgpr"]
        for lo, hi in zip(WAVE32_CLIFFS, WAVE32_CLIFFS[1:]):
            if lo < v <= lo + 8:
                tags.append(f"near-cliff({lo}->{hi})")
                break
    short = k["name"][:120]
    low = short.lower()
    if any(s in low for s in HOT_SUBSTRINGS):
        tags.append("hot")
    else:
        tags.append("bw-class")
    return tags


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("target", type=Path, help="host binary or dumped .hip_fatbin (.bin)")
    ap.add_argument("--llvm-bin", default=None)
    ap.add_argument("--json", type=Path, default=None, help="JSON receipt path")
    ap.add_argument("--filter", default=None, help="substring filter on kernel name")
    ap.add_argument("--require-clean", default=None, metavar="REGEX",
                    help="gate mode: exit 2 unless every kernel whose mangled name matches REGEX "
                         "has zero spill slots and no dynamic stack (0-spill ELF audit receipt)")
    args = ap.parse_args()

    llvm_bin = find_llvm_bin(args.llvm_bin)
    with tempfile.TemporaryDirectory(prefix="fatbin_triage_") as td:
        tmp = Path(td)
        raw = dump_fatbin(args.target, llvm_bin, tmp)
        bundles = extract_bundles(raw.read_bytes(), tmp)
        if not bundles:
            print("fatbin_triage: no AMDGCN bundles found", file=sys.stderr)
            return 2
        rows: list[dict] = []
        targets: set[str] = set()
        for b in bundles:
            t, ks = parse_notes(b, llvm_bin)
            targets.add(t)
            for k in ks:
                k["bundle"] = b.name
                rows.append(k)
        names = sorted({k["name"] for k in rows})
        dem = demangle(names, llvm_bin)

    if args.filter:
        rows = [k for k in rows if args.filter in k["name"]]
    for k in rows:
        k["tags"] = classify(k)
        k["demangled"] = dem.get(k["name"], k["name"])

    rows.sort(key=lambda k: (-(k["vgpr_spill"] + k["sgpr_spill"]), -k["vgpr"]))
    spills = [k for k in rows if "spill-bound" in k["tags"]]
    cliffs = [k for k in rows if any(t.startswith("near-cliff") for t in k["tags"])]

    print(f"# fatbin triage: {args.target}")
    print(f"bundles={len(bundles)} kernels={len(rows)} targets={','.join(sorted(targets))}")
    print(f"spill-bound={len(spills)} near-cliff={len(cliffs)}")
    print()
    print("| kernel | vgpr | sgpr | v-spill | s-spill | wave32 | lds | tags |")
    print("|---|---|---|---|---|---|---|---|")
    for k in rows:
        if k["vgpr"] < 32 and not k["tags"].count("spill-bound"):
            continue  # occupancy-trivial rows
        print(f"| `{k['demangled'][:90]}` | {k['vgpr']} | {k['sgpr']} | "
              f"{k['vgpr_spill']} | {k['sgpr_spill']} | {int(k['wave32'])} | "
              f"{k['lds']} | {','.join(k['tags'])} |")

    if args.require_clean:
        pat = re.compile(args.require_clean)
        dirty = [k for k in rows if pat.search(k["name"])
                 and (k["vgpr_spill"] or k["sgpr_spill"] or k["dynamic_stack"])]
        if not any(pat.search(k["name"]) for k in rows):
            print(f"SETUP ERROR: --require-clean regex matched 0 kernels in {args.target}",
                  file=sys.stderr)
            return 2
        if dirty:
            for k in dirty:
                print(f"FAIL: spill-bound {k['name'][:110]} vgpr_spill={k['vgpr_spill']} "
                      f"sgpr_spill={k['sgpr_spill']} dynamic_stack={k['dynamic_stack']}", file=sys.stderr)
            return 2
        print(f"PASS: 0-spill audit — every kernel matching /{args.require_clean}/ has 0 spill slots")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps({
            "tool": "fatbin_triage",
            "target": str(args.target),
            "amdhsa_targets": sorted(targets),
            "bundles": len(bundles),
            "kernels_total": len(rows),
            "spill_bound": [k["name"] for k in spills],
            "near_cliff": [k["name"] for k in cliffs],
            "kernels": rows,
        }, indent=1))
        print(f"\njson -> {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
