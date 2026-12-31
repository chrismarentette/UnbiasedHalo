#!/usr/bin/env python3
"""Inner phase script for tools/exl3_qfn_fullpath_prereg.py (card c61cf3).

Phases:
  fixture : write the deterministic synthetic QFN fullpath canonical pack fixture (twice; require identical sha).
  build   : compile the probe + 8 planted-negative-control binaries (direct g++ argv, parallel pool).
  parity  : run tools/exl3_qfn_fullpath.py --phase parity on the synthetic fixture (host-only CPU).
  planted : run each planted negative-control binary (must exit rc=1 fail-closed) on the fixture/subset.
  gate    : verify parity + planted phase outputs exist and are ok (aggregate receipt assembled by the driver).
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
import time

PLANTED = [
    "STRATA_NEGCTL_EXL3_QFN_FULLPATH_ALLOW_BAD_GEOM",
    "STRATA_NEGCTL_EXL3_QFN_FULLPATH_ALLOW_MIXED",
    "STRATA_NEGCTL_EXL3_QFN_FULLPATH_SKIP_RANGE",
    "STRATA_NEGCTL_EXL3_QFN_FULLPATH_SKIP_SHORT_BLOB",
    "STRATA_NEGCTL_EXL3_QFN_FULLPATH_DEQUANT_PER_ROW",
    "STRATA_NEGCTL_EXL3_QFN_FULLPATH_SKIP_HOST_VALIDATE",
    "STRATA_NEGCTL_EXL3_QFN_FULLPATH_ALLOW_HALFSTEP",
    "STRATA_NEGCTL_EXL3_QFN_FULLPATH_ALLOW_NON_QFN",
]
CORE_SRCS = [
    "src/prefill/exl3_dense_loader_host.cpp",
    "src/prefill/exl3_dense_wiring.cpp",
    "src/prefill/exl3_dense_dispatch.cpp",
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
            f"-I{root / 'include'}", str(root / "tools" / "exl3_qfn_fullpath_probe.cpp")]
    srcs = [str(root / s) for s in CORE_SRCS]
    cmds = [("exl3_qfn_fullpath_probe", base + srcs + ["-o", str(bindir / "exl3_qfn_fullpath_probe")])]
    for m in PLANTED:
        cmds.append((f"neg_{m}", [base[0], f"-D{m}"] + base[1:] + srcs + ["-o", str(bindir / f"neg_{m}")]))
    return cmds


def fixture(a) -> int:
    root = pathlib.Path(a.root)
    gate_out = pathlib.Path(a.gate_out)
    gate_out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(root / "tools"))
    import exl3_qfn_fullpath as A
    tmp = gate_out / "fixture_b.exl3pack"
    out = gate_out / "qfn_fullpath_fixture.exl3pack"
    try:
        i1 = A.make_qfn_fullpath_fixture(out)
        i2 = A.make_qfn_fullpath_fixture(tmp)
        qsum = A.Q.validate_qfn_pack(out)
        sub = A.select_subset(out)
        ok = (i1["sha256"] == i2["sha256"] and qsum["family"] == "qwen4exp" and
              sub["selected_n"] == A.EXPECTED_MATRICES and
              i1["sha256"] == sub["pack_sha256"])
        rec = {"ok": bool(ok), "phase": "fixture", "utc": now(), "pack": str(out),
               "sha256": i1["sha256"], "bytes": i1["bytes"],
               "deterministic": i1["sha256"] == i2["sha256"],
               "family": qsum["family"], "selected_n": sub["selected_n"],
               "no_real_weights": True}
    except Exception as e:
        rec = {"ok": False, "phase": "fixture", "utc": now(), "error": str(e)}
    if tmp.is_file():
        tmp.unlink()
    write_json(gate_out / "fixture_phase.json", rec)
    print(json.dumps({"phase": "fixture", "ok": rec["ok"], "sha256": rec.get("sha256")}))
    return 0 if rec["ok"] else 1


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
    probe = bindir / "exl3_qfn_fullpath_probe"
    pack = gate_out / "qfn_fullpath_fixture.exl3pack"
    work = gate_out / "parity_work"
    work.mkdir(parents=True, exist_ok=True)
    receipt = gate_out / "exl3_qfn_fullpath_parity.json"
    cmd = [sys.executable, str(root / "tools" / "exl3_qfn_fullpath.py"), "--phase", "parity",
           "--pack", str(pack), "--probe", str(probe), "--workdir", str(work),
           "--gate-out", str(gate_out), "--receipt", str(receipt), "--rows", "2"]
    p = subprocess.run(cmd, capture_output=True, text=True)
    (gate_out / "parity_phase.log").write_text((p.stdout or "") + (p.stderr or ""))
    print(json.dumps({"phase": "parity", "ok": p.returncode == 0, "rc": p.returncode}))
    return 0 if p.returncode == 0 else 1


def planted(a):
    root = pathlib.Path(a.root)
    gate_out = pathlib.Path(a.gate_out)
    bindir = pathlib.Path(a.build_dir)
    pack = gate_out / "qfn_fullpath_fixture.exl3pack"
    parity_rec = gate_out / "exl3_qfn_fullpath_parity.json"
    rows = []
    ok = True
    if not parity_rec.is_file():
        write_json(gate_out / "planted_phase.json", {"ok": False, "planted": [], "utc": now(),
                                                     "error": "parity receipt missing"})
        return 1
    sub = json.loads(parity_rec.read_text()).get("subset") or {}
    sys.path.insert(0, str(root / "tools"))
    import exl3_qfn_fullpath as A
    import tempfile
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="exl3_qfn_fullpath_planted_"))
    try:
        manifest = tmp / "subset.tsv"
        A.write_manifest(sub, manifest)
        g = sub["model_config"]
        for m in PLANTED:
            exe = bindir / f"neg_{m}"
            if not exe.is_file() or not pack.is_file():
                rows.append({"name": m, "rc": None, "ok": False})
                ok = False
                continue
            wd = tmp / m
            wd.mkdir(parents=True, exist_ok=True)
            cmd = [str(exe), "--pack", str(pack), "--manifest", str(manifest), "--workdir", str(wd),
                   "--receipt", str(wd / "receipt.json"),
                   "--n-embd", str(g["n_embd"]), "--q-dim", str(g["q_dim"]),
                   "--kv-dim", str(g["kv_dim"]), "--n-ff", str(g["n_ff"]), "--rows", "2"]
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
        par = json.loads((gate_out / "exl3_qfn_fullpath_parity.json").read_text())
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
    ap.add_argument("--phase", choices=["fixture", "build", "parity", "planted", "gate"], required=True)
    ap.add_argument("--root", default=str(pathlib.Path(__file__).resolve().parent.parent))
    ap.add_argument("--build-dir", default="")
    ap.add_argument("--gate-out", default=".")
    ap.add_argument("--timeout", default="600")
    a = ap.parse_args()
    if a.phase == "fixture":
        return fixture(a)
    if a.phase == "build":
        return build(a)
    if a.phase == "parity":
        return parity(a)
    if a.phase == "planted":
        return planted(a)
    return gate(a)


if __name__ == "__main__":
    sys.exit(main())
