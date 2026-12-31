#!/usr/bin/env python3
"""Node2 one-command scripted PREREG driver for card c61cf3 (exl3-qfn-synthetic-fullpath).

Frozen one-command pass (NO downloads, NO real weights, host-only synthetic FUNCTIONAL pass):
fixture -> build -> parity -> planted -> gate.  The synthetic QFN/qwen4exp canonical pack fixture is generated
deterministically on the spot (no external assets); the probe drives the fixed 2-layer / 10-matrix dense subset
through the merged canonical loader -> exl3_dense_loader_host -> exl3_dense_wiring seam and checks independent
numpy reference parity (dequant <=1e-3, GEMM <=2e-2), dequant-once, repeat bitwise, 16 named runtime negctls and
8 planted negctl binaries rc=1.

Each phase is wrapped by node2-run.py + gpu_gate.py --gate exl3-qfn-fullpath --phase <phase>; outer wrapper uses
`driver-all`; the inner `gate` gpu_gate receipt is embedded as `gpu_gate_receipt` in the aggregate receipt
`exl3-qfn-fullpath-gate-receipt.json`, validated fail-closed against the frozen PREREG schema
(`tools/exl3_qfn_fullpath.py::validate_gate_receipt_obj`).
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
GATE = "exl3-qfn-fullpath"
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
RUNTIME = [
    "missing_pack", "truncated_pack", "missing_matrix", "short_blob", "corrupt_descriptor",
    "geometry_mismatch", "mixed_layout", "partial_role", "ambiguous_overlap", "bias_unsupported",
    "short_scratch", "short_scheduled_blob", "missing_hooks", "half_step", "non_qwen4exp",
    "malformed_layer_geometry",
]
PROBE_CPP = ROOT / "tools" / "exl3_qfn_fullpath_probe.cpp"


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


def build_plan(root, work, gate_out):
    py = str(root / "tools" / "exl3_qfn_fullpath_phase.py")
    bindir = str(pathlib.Path(work) / "bin")
    common = ["--root", str(root), "--build-dir", bindir, "--gate-out", gate_out]
    cmds = {
        "fixture": [sys.executable, py, "--phase", "fixture"] + common,
        "build": [sys.executable, py, "--phase", "build"] + common,
        "parity": [sys.executable, py, "--phase", "parity"] + common,
        "planted": [sys.executable, py, "--phase", "planted"] + common,
        "gate": [sys.executable, py, "--phase", "gate"] + common,
    }
    return {"gate": GATE, "root": str(root), "work": str(work), "gate_out": gate_out,
            "planted": PLANTED, "runtime": RUNTIME, "commands": cmds, "bindir": bindir,
            "stages": ["fixture", "build", "parity", "planted", "gate"],
            "no_real_weights": True, "no_downloads": True, "pass_class": "FUNCTIONAL"}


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


def run_prevalidate(root, work, gate_out, aborter):
    plan = build_plan(root, work, gate_out)
    modes = [("fixture", "script", 300), ("build", "build", 1200), ("parity", "script", 900),
             ("planted", "script", 600)]
    for ph, mode, to in modes:
        rc = run_wrapped(ph, mode, to, plan["commands"][ph], gate_out, aborter)
        gok, _ = validate_gpu_receipt(gate_out, ph)
        if rc != 0 or not gok or aborter.aborted:
            print(f"prevalidate: phase {ph} failed rc={rc} {aborter.aborted}")
            return None
    par = load_json(pathlib.Path(gate_out) / "exl3_qfn_fullpath_parity.json") or {}
    pl = load_json(pathlib.Path(gate_out) / "planted_phase.json") or {}
    fx = load_json(pathlib.Path(gate_out) / "fixture_phase.json") or {}
    rt_ok = _runtime_negctls_ok(((par.get("probe") or {}).get("negctls") or {}).get("runtime"))
    pl_ok = _planted_ok(pl.get("planted"))
    ut = subprocess.run([sys.executable, "-m", "unittest", str(root / "tools/test_exl3_qfn_fullpath.py")],
                        cwd=str(root), capture_output=True, text=True)
    ut_ok = ut.returncode == 0 and "skipped" not in (ut.stdout + ut.stderr).lower()
    pvprep = subprocess.run([sys.executable, str(root / "tools/exl3_qfn_fullpath_prevalidate.py")],
                            cwd=str(root), capture_output=True, text=True)
    prep_ok = pvprep.returncode == 0
    sw = subprocess.run([sys.executable, str(root / "tools/check_switches.py"), str(root)],
                        cwd=str(root), capture_output=True, text=True)
    dc = subprocess.run([sys.executable, str(root / "tools/check_doc_citations.py"), str(root)],
                        cwd=str(root), capture_output=True, text=True)
    probe_sha = sha256_file(PROBE_CPP)
    ok = bool(par.get("ok") is True and pl.get("ok") is True and fx.get("ok") is True and rt_ok and pl_ok and
              ut_ok and prep_ok and sw.returncode == 0 and "852" in sw.stdout and dc.returncode == 0)
    scripts = {}
    for key, rel in (("driver", "tools/exl3_qfn_fullpath_prereg.py"),
                     ("phase", "tools/exl3_qfn_fullpath_phase.py"),
                     ("tool", "tools/exl3_qfn_fullpath.py"),
                     ("prevalidate", "tools/exl3_qfn_fullpath_prevalidate.py"),
                     ("probe_cpp", "tools/exl3_qfn_fullpath_probe.cpp"),
                     ("test", "tools/test_exl3_qfn_fullpath.py")):
        scripts[key] = {"path": str(root / rel), "sha256": sha256_file(root / rel)}
    rec = {"kind": "exl3-qfn-fullpath-prevalidation", "ok": ok,
           "compile_mode": "full_compile", "admission_ready": ok,
           "script_sha256": probe_sha,
           "scripts": scripts,
           "checks": ["fixture (deterministic synthetic QFN pack, no downloads)",
                      "build (probe + 8 planted negctls)",
                      "parity (fixed 2-layer/10-matrix loader->dense wiring, independent numpy reference)",
                      "planted negctls rc1", "unittest", "prep-validator", "switches 852", "doc citations"],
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
    par = load_json(pathlib.Path(gate_out) / "exl3_qfn_fullpath_parity.json") or {}
    pl = load_json(pathlib.Path(gate_out) / "planted_phase.json") or {}
    fx = load_json(pathlib.Path(gate_out) / "fixture_phase.json") or {}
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
    probe_sha = sha256_file(PROBE_CPP)
    neg = ((par.get("probe") or {}).get("negctls") or {})
    runtime = neg.get("runtime") or []
    planted = pl.get("planted") or []
    rt_ok = _runtime_negctls_ok(runtime)
    pl_ok = _planted_ok(planted)
    pvfields = {k: (pv or {}).get(k) for k in ("ok", "admission_ready", "compile_mode", "script_sha256")}
    mc = (par.get("subset") or {}).get("model_config") or par.get("model_config") or {}
    rec = {
        "ok": bool(par.get("ok") is True and pl.get("ok") is True and fx.get("ok") is True and rt_ok and pl_ok),
        "gate": GATE,
        "utc": now_z(),
        "script_sha256": probe_sha,
        "pack_sha256": par.get("pack_sha256"),
        "fixture": {"sha256": fx.get("sha256"), "bytes": fx.get("bytes"),
                    "deterministic": fx.get("deterministic") is True, "family": fx.get("family"),
                    "no_real_weights": True},
        "model_config": {"model_type": mc.get("model_type"), "n_embd": mc.get("n_embd"),
                         "q_dim": mc.get("q_dim"), "kv_dim": mc.get("kv_dim"), "n_ff": mc.get("n_ff"),
                         "num_hidden_layers": mc.get("num_hidden_layers"),
                         "selected_layers": par.get("subset", {}).get("selected_layers"),
                         "selected_matrices": par.get("selected_n")},
        "host_parity": {"ok": par.get("ok") is True,
                        "dequant_max_rel": par.get("max_dequant_rel"),
                        "gemm_max_rel": par.get("max_gemm_rel"),
                        "rows": par.get("selected_n"),
                        "dequant_calls": par.get("dequant_calls"),
                        "gemm_calls": par.get("gemm_calls"),
                        "expected_calls": par.get("expected_calls"),
                        "repeat_bitwise": par.get("repeat_bitwise") is True,
                        "scheduled_used": par.get("scheduled_used") is True},
        "probe": {"ok": (par.get("probe") or {}).get("ok") is True,
                  "rc": (par.get("probe") or {}).get("rc"),
                  "checks": (par.get("probe") or {}).get("checks"),
                  "failed": (par.get("probe") or {}).get("failed"),
                  "scheduled_lookup_calls": (par.get("probe") or {}).get("scheduled_lookup_calls"),
                  "negctls": {"ok": bool(rt_ok and pl_ok), "runtime": runtime, "planted": planted}},
        "rows": par.get("rows") or [],
        "switches": {"pass": bool(ps.returncode == 0 and reg == 852 and ceil == 852),
                     "registered": reg, "ceiling": ceil},
        "doc_citations": {"pass": pd.returncode == 0},
        "prevalidation": pvfields,
        "gpu_gate_receipt": gg,
        "outer_gpu_gate_receipt": f"{GATE}--driver-all.json",
    }
    try:
        sys.path.insert(0, str(root / "tools"))
        import exl3_qfn_fullpath as V
        vok, errs = V.validate_gate_receipt_obj(rec, check_prereg=True)
        rec["ok"] = bool(rec["ok"] and vok)
        rec["validation_errors"] = errs
    except Exception as e:
        rec["validation_errors"] = f"validator unavailable: {e}"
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
    ap.add_argument("--pack", default="", help="unused (fixture is synthetic/deterministic; accepted for symmetry)")
    ap.add_argument("--prevalidation-receipt", default="")
    ap.add_argument("--prevalidate", action="store_true")
    ap.add_argument("--psi-abort", type=float, default=5.0)
    ap.add_argument("--mem-abort-gib", type=float, default=2.0)
    ap.add_argument("--keep-work", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    root = ROOT
    work = a.work or f"/tmp/exl3_qfn_fullpath_{os.getpid()}"
    gate_out = os.path.abspath(os.path.expanduser(a.gate_out))
    phases = ["fixture", "build", "parity", "planted", "gate"] if a.stage == "all" else ["build"]
    plan = build_plan(root, pathlib.Path(work), gate_out)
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
            p = run_prevalidate(root, pathlib.Path(work), gate_out, aborter)
            return 0 if p else 1
        modes = {"fixture": ("script", 300), "build": ("build", 1200), "parity": ("script", 900),
                 "planted": ("script", 600), "gate": ("script", 300)}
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
