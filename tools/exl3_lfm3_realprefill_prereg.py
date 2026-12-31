#!/usr/bin/env python3
"""Node2 one-command scripted PREREG driver for card 30685a (exl3-lfm3-realprefill-parity).

Frozen one-command pass: build -> parity -> planted -> gate on the existing W1 lfm3_q4.exl3pack ONLY (NO
downloads).  Each phase is wrapped by node2-run.py + gpu_gate.py --gate exl3-lfm3-realprefill --phase <phase>.
Outer wrapper uses distinct gpu_gate phase `driver-all`; the driver's inner `gate` gpu_gate receipt is embedded
as `gpu_gate_receipt` in the aggregate receipt `exl3-lfm3-realprefill-gate-receipt.json`, validated fail-closed
against the frozen PREREG schema (`tools/exl3_lfm3_realprefill.py::validate_gate_receipt_obj`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
GATE = "exl3-lfm3-realprefill"
PLANTED = [
    "STRATA_NEGCTL_EXL3_LFM3_REALPREFILL_ALLOW_NON_LFM3",
    "STRATA_NEGCTL_EXL3_LFM3_REALPREFILL_SKIP_LAYER_TYPES",
    "STRATA_NEGCTL_EXL3_LFM3_REALPREFILL_SKIP_SCHEDULED",
    "STRATA_NEGCTL_EXL3_LFM3_REALPREFILL_SKIP_FINITE",
]
RUNTIME = [
    "missing_pack", "truncated_pack", "bad_prompt_token", "missing_graph_file", "bad_eps",
    "layer_types_mismatch", "missing_dense_tensor", "missing_matrix", "non_finite_rejected",
    "token_parity_mismatch", "short_scheduled_blob", "missing_hooks", "null_activation_or_geometry",
]
DEFAULT_PACK = "/home/ctmar/scratch/unbiased-halo/5d640a-path-a-prep/node2-gate/lfm3_q4.exl3pack"


def now_z():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def host_is_node2():
    h = socket.gethostname().strip().lower()
    return h == "node2" or h.startswith("node2.")


def read_psi():
    try:
        for line in open("/proc/pressure/memory"):
            if line.startswith("some "):
                for t in line.split():
                    if t.startswith("avg10="):
                        return float(t.split("=")[1])
    except OSError:
        return None
    return None


def read_mem():
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1048576.0
    except OSError:
        return None
    return None


class Aborter:
    def __init__(self, psi, mem):
        self.psi, self.mem, self.proc, self.stop, self.aborted = psi, mem, None, False, None
        self.t = threading.Thread(target=self.run, daemon=True)

    def start(self):
        self.t.start()

    def run(self):
        while not self.stop:
            p, m = read_psi(), read_mem()
            bad = (p is not None and p > self.psi) or (m is not None and m < self.mem)
            if bad and self.proc is not None and self.proc.poll() is None:
                self.aborted = f"PSI={p} Mem={m}"
                try:
                    os.killpg(os.getpgid(self.proc.pid), signal.SIGTERM)
                    time.sleep(1)
                    if self.proc.poll() is None:
                        os.killpg(os.getpgid(self.proc.pid), signal.SIGKILL)
                except OSError:
                    pass
            time.sleep(0.5)

    def finish(self):
        self.stop = True
        self.t.join(timeout=2)


def run_wrapped(phase, mode, timeout, inner, gate_out, aborter, max_jobs=4):
    nr = os.path.expanduser("~/house/jigs/node2-run.py")
    gg = os.path.expanduser("~/house/jigs/gpu_gate.py")
    cmd = [sys.executable, nr, "--mode", mode, "--max-jobs", str(max_jobs), "--timeout", str(timeout), "--",
           sys.executable, gg, "--gate", GATE, "--phase", phase, "--out", gate_out, "--"] + list(inner)
    print(f"[{GATE}] phase={phase} mode={mode}: {' '.join(cmd)}", flush=True)
    p = subprocess.Popen(cmd, start_new_session=True)
    aborter.proc = p
    rc = p.wait()
    aborter.proc = None
    return rc


def load_json(p):
    try:
        return json.loads(pathlib.Path(p).read_text())
    except Exception:
        return None


def validate_gpu_receipt(gate_out, phase, psi=5.0, mem=2.0):
    r = load_json(pathlib.Path(gate_out) / f"{GATE}--{phase}.json")
    if not isinstance(r, dict):
        return False, f"missing/unparseable gpu_gate {phase}"
    if r.get("exit_code") != 0:
        return False, f"gpu_gate exit_code={r.get('exit_code')}"
    if int(r.get("samples_n") or 0) < 1:
        return False, "gpu_gate no samples"
    if not isinstance(r.get("psi_mem_avg10_max"), (int, float)) or r["psi_mem_avg10_max"] > psi:
        return False, "gpu_gate PSI fail"
    if not isinstance(r.get("mem_available_min_gib"), (int, float)) or r["mem_available_min_gib"] < mem:
        return False, "gpu_gate mem fail"
    return True, "ok"


def build_plan(root, work, gate_out, pack):
    py = str(root / "tools" / "exl3_lfm3_realprefill_phase.py")
    bindir = str(pathlib.Path(work) / "bin")
    common = ["--root", str(root), "--build-dir", bindir, "--gate-out", gate_out]
    cmds = {
        "build": [sys.executable, py, "--phase", "build"] + common,
        "parity": [sys.executable, py, "--phase", "parity"] + common + ["--pack", pack],
        "planted": [sys.executable, py, "--phase", "planted"] + common + ["--pack", pack],
        "gate": [sys.executable, py, "--phase", "gate"] + common,
    }
    return {"gate": GATE, "root": str(root), "work": str(work), "gate_out": gate_out, "pack": pack,
            "planted": PLANTED, "runtime": RUNTIME, "commands": cmds, "bindir": bindir,
            "stages": ["build", "parity", "planted", "gate"]}


def _runtime_negctls_ok(runtime_list):
    if not isinstance(runtime_list, list):
        return False
    names = [e.get("name") for e in runtime_list if isinstance(e, dict)]
    return (len(runtime_list) == len(RUNTIME) and set(names) == set(RUNTIME) and
            all(isinstance(e, dict) and e.get("ok") is True for e in runtime_list))


def _planted_ok(planted_list):
    if not isinstance(planted_list, list):
        return False
    names = [e.get("name") for e in planted_list if isinstance(e, dict)]
    return (len(planted_list) == len(PLANTED) and set(names) == set(PLANTED) and
            all(isinstance(e, dict) and e.get("rc") == 1 and e.get("ok") is True for e in planted_list))


def run_prevalidate(root, work, gate_out, pack, aborter):
    plan = build_plan(root, work, gate_out, pack)
    modes = [("build", "build", 1200), ("parity", "script", 1800), ("planted", "script", 600)]
    for ph, mode, to in modes:
        rc = run_wrapped(ph, mode, to, plan["commands"][ph], gate_out, aborter)
        gok, _ = validate_gpu_receipt(gate_out, ph)
        if rc != 0 or not gok or aborter.aborted:
            print(f"prevalidate: phase {ph} failed rc={rc} {aborter.aborted}")
            return None
    par = load_json(pathlib.Path(gate_out) / "exl3_lfm3_realprefill_parity.json") or {}
    pl = load_json(pathlib.Path(gate_out) / "planted_phase.json") or {}
    rt_ok = _runtime_negctls_ok(((par.get("prefill") or {}).get("probe_negctls") or {}).get("runtime"))
    pl_ok = _planted_ok(pl.get("planted"))
    ut = subprocess.run([sys.executable, "-m", "unittest", str(root / "tools/test_exl3_lfm3_realprefill.py")],
                        cwd=str(root), capture_output=True, text=True)
    ut_ok = ut.returncode == 0 and "skipped" not in (ut.stdout + ut.stderr).lower()
    pvprep = subprocess.run([sys.executable, str(root / "tools/exl3_lfm3_realprefill_prevalidate.py")],
                            cwd=str(root), capture_output=True, text=True)
    prep_ok = pvprep.returncode == 0
    sw = subprocess.run([sys.executable, str(root / "tools/check_switches.py"), str(root)],
                        cwd=str(root), capture_output=True, text=True)
    dc = subprocess.run([sys.executable, str(root / "tools/check_doc_citations.py"), str(root)],
                        cwd=str(root), capture_output=True, text=True)
    ok = bool(par.get("ok") is True and pl.get("ok") is True and rt_ok and pl_ok and ut_ok and prep_ok and
              sw.returncode == 0 and "852" in sw.stdout and dc.returncode == 0)
    scripts = {}
    for key, rel in (("driver", "tools/exl3_lfm3_realprefill_prereg.py"),
                     ("phase", "tools/exl3_lfm3_realprefill_phase.py"),
                     ("tool", "tools/exl3_lfm3_realprefill.py"),
                     ("prevalidate", "tools/exl3_lfm3_realprefill_prevalidate.py"),
                     ("probe_cpp", "tools/exl3_lfm3_realprefill_probe.cpp"),
                     ("test", "tools/test_exl3_lfm3_realprefill.py")):
        scripts[key] = {"path": str(root / rel), "sha256": sha256_file(root / rel)}
    rec = {"kind": "exl3-lfm3-realprefill-prevalidation", "ok": ok,
           "compile_mode": "full_compile", "admission_ready": ok,
           "script_sha256": sha256_file(pathlib.Path(__file__)),
           "scripts": scripts,
           "checks": ["build (probe + 4 planted negctls)", "parity (real W1 pack)", "planted negctls rc1",
                      "unittest", "prep-validator", "switches 852", "doc citations"],
           "unit_tests_ok": ut_ok, "prep_validator_ok": prep_ok,
           "switches_ok": bool(sw.returncode == 0 and "852" in sw.stdout),
           "doc_citations_ok": dc.returncode == 0,
           "runtime_negctls_ok": rt_ok, "planted_negctls_ok": pl_ok,
           "utc": now_z()}
    p = pathlib.Path(gate_out) / "prevalidation_receipt.json"
    p.write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n")
    print(f"prevalidate receipt={p} ok={ok}")
    return p if ok else None


def assemble_gate_receipt(gate_out, root, prevalidation_path):
    par = load_json(pathlib.Path(gate_out) / "exl3_lfm3_realprefill_parity.json") or {}
    pl = load_json(pathlib.Path(gate_out) / "planted_phase.json") or {}
    if not prevalidation_path:
        cand = pathlib.Path(gate_out) / "prevalidation_receipt.json"
        prevalidation_path = str(cand) if cand.is_file() else ""
    pv = load_json(prevalidation_path) if prevalidation_path else None
    gg = load_json(pathlib.Path(gate_out) / f"{GATE}--gate.json") or {}
    ps = subprocess.run([sys.executable, str(root / "tools/check_switches.py"), str(root)],
                        cwd=str(root), capture_output=True, text=True)
    pd = subprocess.run([sys.executable, str(root / "tools/check_doc_citations.py"), str(root)],
                        cwd=str(root), capture_output=True, text=True)
    m = re.search(r"(\d+) registered switches == (\d+)", ps.stdout or "")
    reg = int(m.group(1)) if m else 0
    cm = re.search(r"ceiling (\d+)", ps.stdout or "")
    ceil = int(cm.group(1)) if cm else 0
    prefill = json.loads(json.dumps(par.get("prefill") or {}))
    neg = prefill.get("probe_negctls") or {}
    runtime = neg.get("runtime") or []
    planted = pl.get("planted") or []
    rt_ok = _runtime_negctls_ok(runtime)
    pl_ok = _planted_ok(planted)
    prefill["probe_negctls"] = {"ok": bool(rt_ok and pl_ok), "runtime": runtime, "planted": planted}
    rec = {
        "ok": bool(par.get("ok") is True and pl.get("ok") is True and prefill.get("ok") is True),
        "gate": GATE,
        "model_config": par.get("model_config"),
        "fixed_prompt": par.get("fixed_prompt"),
        "pack_sha256": par.get("pack_sha256"),
        "graph_sha256": par.get("graph_sha256"),
        "prefill": prefill,
        "switches": {"pass": bool(ps.returncode == 0 and reg == 852 and ceil == 852), "registered": reg,
                     "ceiling": ceil},
        "doc_citations": {"pass": pd.returncode == 0},
        "prevalidation": {k: (pv or {}).get(k) for k in ("ok", "admission_ready", "compile_mode", "script_sha256")},
        "gpu_gate_receipt": gg,
        "outer_gpu_gate_receipt": f"{GATE}--driver-all.json",
        "utc": now_z(),
    }
    try:
        sys.path.insert(0, str(root / "tools"))
        import exl3_lfm3_realprefill as V
        vok, errs = V.validate_gate_receipt_obj(rec)
        rec["ok"] = bool(rec["ok"] and vok)
        rec["validation_errors"] = errs
    except Exception as e:
        rec["validation_errors"] = [f"validator unavailable: {e}"]
        rec["ok"] = False
    out = pathlib.Path(gate_out) / f"{GATE}-gate-receipt.json"
    out.write_text(json.dumps(rec, indent=1, sort_keys=True, allow_nan=False) + "\n")
    print(f"gate receipt={out} ok={rec['ok']} errors={rec.get('validation_errors')}")
    return out, rec["ok"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window-ack", default="")
    ap.add_argument("--stage", choices=["all", "build"], default="all")
    ap.add_argument("--work", default="")
    ap.add_argument("--gate-out", default=os.path.expanduser("~/scratch/house/node2-gpu-gates"))
    ap.add_argument("--pack", default=DEFAULT_PACK)
    ap.add_argument("--prevalidation-receipt", default="")
    ap.add_argument("--prevalidate", action="store_true")
    ap.add_argument("--psi-abort", type=float, default=5.0)
    ap.add_argument("--mem-abort-gib", type=float, default=2.0)
    ap.add_argument("--keep-work", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    root = ROOT
    work = a.work or f"/tmp/exl3_lfm3_realprefill_{os.getpid()}"
    gate_out = os.path.abspath(os.path.expanduser(a.gate_out))
    phases = ["build", "parity", "planted", "gate"] if a.stage == "all" else ["build"]
    plan = build_plan(root, pathlib.Path(work), gate_out, a.pack)
    plan["stages"] = phases
    plan["host_is_node2"] = host_is_node2()
    if a.dry_run:
        print(json.dumps(plan, indent=1))
        return 0
    if not host_is_node2():
        print("REFUSE: must run ON node2 (use --dry-run from node3)", file=sys.stderr)
        return 2
    if not a.window_ack or a.window_ack.upper() in ("HOLD", "NONE"):
        print("REFUSE: --window-ack <GO-id> required", file=sys.stderr)
        return 2
    if not shutil.which(os.environ.get("CXX") or "g++"):
        print("REFUSE: g++ not found", file=sys.stderr)
        return 2
    psi0, mem0 = read_psi(), read_mem()
    if (psi0 is not None and psi0 > a.psi_abort) or (mem0 is not None and mem0 < a.mem_abort_gib):
        print("ABORT preflight PSI/mem", file=sys.stderr)
        return 3
    os.makedirs(gate_out, exist_ok=True)
    os.makedirs(work, exist_ok=True)
    aborter = Aborter(a.psi_abort, a.mem_abort_gib)
    aborter.start()
    try:
        if a.prevalidate:
            p = run_prevalidate(root, pathlib.Path(work), gate_out, a.pack, aborter)
            return 0 if p else 1
        modes = {"build": ("build", 1200), "parity": ("script", 1800), "planted": ("script", 600),
                 "gate": ("script", 300)}
        for ph in phases:
            mode, to = modes[ph]
            rc = run_wrapped(ph, mode, to, plan["commands"][ph], gate_out, aborter)
            gok, gmsg = validate_gpu_receipt(gate_out, ph)
            if rc != 0 or not gok or aborter.aborted:
                print(f"[{GATE}] phase={ph} FAILED rc={rc} {gmsg} {aborter.aborted}", flush=True)
                return 1
        out, ok = assemble_gate_receipt(gate_out, root, a.prevalidation_receipt)
        return 0 if ok else 1
    finally:
        aborter.finish()
        if not a.keep_work:
            shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
