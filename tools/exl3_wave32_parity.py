#!/usr/bin/env python3
"""Host-runnable CPU reference parity harness for the gfx1151 Wave32 EXL3 kernel (card 54aa90, workstream c).

Compiles tests/kernels/exl3_wave32_parity.cpp with the host g++ (no ROCm, no GPU, no model weights) and runs:
  lane-fragment exact-bit mapping K=1..8 (+ half-step k2=3/5/7 hooks),
  Wave32 arithmetic model vs independent float64 reference on K=1..8 and rectangular shapes (declared tolerance),
  verify T=4 == T=1 bitwise per token, pre-rotated xhat hook, external bootstrap oracle golden,
  negative controls, packed-blob hook (b).

    python3 tools/exl3_wave32_parity.py [--quick] [--json OUT] [--keep DIR]
Exit 0 iff every gate passes. This does NOT compile or run a GPU kernel (node2 PREREG: tools/exl3_wave32_node2_prereg.py).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="skip two of the five shapes (still covers both orientations)")
    ap.add_argument("--json", help="write host parity JSON report here")
    ap.add_argument("--keep", help="compile in this directory and keep the binary")
    ap.add_argument("--cxx", default="g++")
    a = ap.parse_args()
    tmp = pathlib.Path(a.keep) if a.keep else pathlib.Path(tempfile.mkdtemp(prefix="exl3_w32_host-"))
    tmp.mkdir(parents=True, exist_ok=True)
    exe = tmp / "exl3_wave32_parity"
    cmd = [a.cxx, "-O2", "-std=c++17", "-ffp-contract=off", "-Wall", "-Wextra", "-Wno-unknown-pragmas",
           "-I", str(ROOT / "include"), str(ROOT / "tests/kernels/exl3_wave32_parity.cpp"), "-o", str(exe)]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True)
    except FileNotFoundError as e:
        print(f"PARITY SETUP ERROR: {e}", file=sys.stderr)
        return 3
    if r.returncode != 0:
        print("PARITY SETUP ERROR: host g++ build failed", file=sys.stderr)
        print(r.stderr, file=sys.stderr)
        return 3
    if r.stderr.strip():
        print(r.stderr, file=sys.stderr)
    run_cmd = [str(exe)]
    if a.quick:
        run_cmd.append("--quick")
    if a.json:
        jp = pathlib.Path(a.json)
        jp.parent.mkdir(parents=True, exist_ok=True)
        run_cmd += ["--json", str(jp)]
    rr = subprocess.run(run_cmd)
    receipt_rc = 0
    if a.json and rr.returncode == 0:
        jp = pathlib.Path(a.json)
        try:
            raw = jp.read_text()
        except OSError as e:
            print(f"RECEIPT DEFECT: invalid-receipt:missing: host parity JSON missing at {jp}: {e}",
                  file=sys.stderr)
            receipt_rc = 4
            raw = None
        if raw is not None:
            stripped = raw.strip()
            if not stripped or len(raw) < 2:
                print(f"RECEIPT DEFECT: invalid-receipt:short: host parity JSON empty/short at {jp}",
                      file=sys.stderr)
                receipt_rc = 4
            else:
                try:
                    obj = json.loads(raw)
                except json.JSONDecodeError as e:
                    truncated = (not stripped.endswith(("}", "]"))) or e.msg.startswith("Unterminated")
                    code = "invalid-receipt:truncated" if truncated else "invalid-receipt:json"
                    print(f"RECEIPT DEFECT: {code}: host parity JSON at {jp}: {e}", file=sys.stderr)
                    receipt_rc = 4
                    obj = None
                if obj is not None:
                    required = ("ok", "output_rel_tol", "quick", "rows")
                    if not isinstance(obj, dict):
                        print(f"RECEIPT DEFECT: invalid-receipt:not-object: host parity JSON at {jp}",
                              file=sys.stderr)
                        receipt_rc = 4
                    else:
                        missing = [f for f in required if f not in obj or obj.get(f) is None]
                        if missing:
                            print(f"RECEIPT DEFECT: invalid-receipt:missing-fields: host parity JSON "
                                  f"missing {missing}", file=sys.stderr)
                            receipt_rc = 4
                        elif obj.get("ok") is not True:
                            print(f"RECEIPT DEFECT: invalid-receipt:gate-fields: host parity JSON ok!=true",
                                  file=sys.stderr)
                            receipt_rc = 4
    if not a.keep:
        shutil.rmtree(tmp, ignore_errors=True)
    return rr.returncode if rr.returncode != 0 else receipt_rc


if __name__ == "__main__":
    sys.exit(main())
