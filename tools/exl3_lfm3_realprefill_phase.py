#!/usr/bin/env python3
"""Inner phase script for tools/exl3_lfm3_realprefill_prereg.py (card 30685a).

Phases:
  build  : compile the hosted probe + 4 planted-negative-control binaries (direct g++ argv, parallel pool).
  parity : run tools/exl3_lfm3_realprefill.py --phase parity against the built probe (real W1 pack on node2).
  planted: run each planted negative-control binary (must exit rc=1 fail-closed) on the same pack/graph.
  gate   : verify parity + planted phase outputs exist and are ok (aggregate receipt assembled by the driver).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import time

PLANTED = [
    "STRATA_NEGCTL_EXL3_LFM3_REALPREFILL_ALLOW_NON_LFM3",
    "STRATA_NEGCTL_EXL3_LFM3_REALPREFILL_SKIP_LAYER_TYPES",
    "STRATA_NEGCTL_EXL3_LFM3_REALPREFILL_SKIP_SCHEDULED",
    "STRATA_NEGCTL_EXL3_LFM3_REALPREFILL_SKIP_FINITE",
]
CORE_SRCS = [
    "src/prefill/exl3_lfm3_model_attach.cpp",
    "src/prefill/exl3_dense_loader_host.cpp",
    "src/prefill/exl3_dense_wiring.cpp",
    "src/prefill/exl3_dense_dispatch.cpp",
    "src/prefill/exl3_dense_callsite.cpp",
    "src/prefill/exl3_prefill_wiring.cpp",
    "src/prefill/exl3_integration.cpp",
    "src/prefill/exl3_prompt.cpp",
    "src/core/exl3_loader.cpp",
    "src/core/exl3_pack.cpp",
]


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def write_json(p, o):
    pathlib.Path(p).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(p).write_text(json.dumps(o, indent=1, sort_keys=True, allow_nan=False) + "\n")


def sha256_file(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def compile_cmds(root: pathlib.Path, bindir: pathlib.Path, gxx: str):
    base = [gxx, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", "-Wno-unknown-pragmas",
            f"-I{root / 'include'}", str(root / "tools" / "exl3_lfm3_realprefill_probe.cpp")]
    srcs = [str(root / s) for s in CORE_SRCS]
    cmds = [("exl3_lfm3_realprefill_probe", base + srcs + ["-o", str(bindir / "exl3_lfm3_realprefill_probe")])]
    for m in PLANTED:
        cmds.append((f"neg_{m}", [base[0], f"-D{m}"] + base[1:] + srcs + ["-o", str(bindir / f"neg_{m}")]))
    return cmds


def build(a):
    root = pathlib.Path(a.root)
    gate_out = pathlib.Path(a.gate_out)
    gate_out.mkdir(parents=True, exist_ok=True)
    bindir = pathlib.Path(a.build_dir)
    bindir.mkdir(parents=True, exist_ok=True)
    gxx = os.environ.get("CXX") or "g++"
    try:
        jobs = max(1, int(os.environ.get("BUILD_JOBS", "4")))
    except ValueError:
        jobs = 4
    cmds = compile_cmds(root, bindir, gxx)

    def run_one(item):
        name, cmd = item
        try:
            p = subprocess.run(cmd, capture_output=True, text=True)
            return name, p.returncode, (p.stdout or "") + (p.stderr or ""), cmd
        except Exception as e:
            return name, 127, str(e), cmd

    bins = {}
    ok = True
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(jobs, len(cmds))) as ex:
        futs = [ex.submit(run_one, c) for c in cmds]
        for f in concurrent.futures.as_completed(futs):
            name, rc, log, cmd = f.result()
            (gate_out / f"build_{name}.log").write_text(log)
            path = bindir / name
            bins[name] = {"rc": rc, "sha256": sha256_file(path) if path.is_file() else None, "command": cmd}
            if rc != 0:
                ok = False
    write_json(gate_out / "build_phase.json", {"ok": ok, "binaries": bins, "utc": now()})
    print(json.dumps({"phase": "build", "ok": ok, "binaries": len(bins)}))
    return 0 if ok else 1


def parity(a):
    root = pathlib.Path(a.root)
    gate_out = pathlib.Path(a.gate_out)
    bindir = pathlib.Path(a.build_dir)
    probe = bindir / "exl3_lfm3_realprefill_probe"
    work = gate_out / "parity_work"
    work.mkdir(parents=True, exist_ok=True)
    receipt = gate_out / "exl3_lfm3_realprefill_parity.json"
    cmd = [sys.executable, str(root / "tools" / "exl3_lfm3_realprefill.py"), "--phase", "parity",
           "--pack", a.pack, "--probe", str(probe), "--workdir", str(work), "--gate-out", str(gate_out),
           "--receipt", str(receipt), "--timeout", str(a.timeout)]
    p = subprocess.run(cmd, capture_output=True, text=True)
    (gate_out / "parity_phase.log").write_text((p.stdout or "") + (p.stderr or ""))
    print(json.dumps({"phase": "parity", "ok": p.returncode == 0, "rc": p.returncode}))
    return 0 if p.returncode == 0 else 1


def planted(a):
    root = pathlib.Path(a.root)
    gate_out = pathlib.Path(a.gate_out)
    bindir = pathlib.Path(a.build_dir)
    graph = gate_out / "parity_work" / "graph.tsv"
    rows = []
    ok = True
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="exl3_lfm3_realprefill_planted_"))
    try:
        for m in PLANTED:
            exe = bindir / f"neg_{m}"
            if not exe.is_file() or not graph.is_file():
                rows.append({"name": m, "rc": None, "ok": False})
                ok = False
                continue
            wd = tmp / m
            wd.mkdir(parents=True, exist_ok=True)
            cmd = [str(exe), "--pack", a.pack, "--graph", str(graph), "--workdir", str(wd),
                   "--receipt", str(wd / "receipt.json")]
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
            (gate_out / f"planted_{m}.log").write_text((p.stdout or "") + (p.stderr or ""))
            rows.append({"name": m, "rc": p.returncode, "ok": p.returncode == 1})
            ok = ok and p.returncode == 1
    finally:
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)
    write_json(gate_out / "planted_phase.json", {"ok": ok, "planted": rows, "utc": now()})
    print(json.dumps({"phase": "planted", "ok": ok, "planted": len(rows)}))
    return 0 if ok else 1


def gate(a):
    gate_out = pathlib.Path(a.gate_out)
    gate_out.mkdir(parents=True, exist_ok=True)
    try:
        par = json.loads((gate_out / "exl3_lfm3_realprefill_parity.json").read_text())
    except Exception:
        par = {}
    try:
        pl = json.loads((gate_out / "planted_phase.json").read_text())
    except Exception:
        pl = {}
    ok = bool(par.get("ok") is True and pl.get("ok") is True)
    write_json(gate_out / "gate_pre.json", {"ok": ok, "utc": now()})
    print(json.dumps({"phase": "gate", "ok": ok}))
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["build", "parity", "planted", "gate"], required=True)
    ap.add_argument("--root", default=str(pathlib.Path(__file__).resolve().parent.parent))
    ap.add_argument("--build-dir", default="")
    ap.add_argument("--gate-out", default=".")
    ap.add_argument("--pack", default="")
    ap.add_argument("--timeout", default="1500")
    a = ap.parse_args()
    if a.phase == "build":
        return build(a)
    if a.phase == "parity":
        return parity(a)
    if a.phase == "planted":
        return planted(a)
    return gate(a)


if __name__ == "__main__":
    sys.exit(main())
