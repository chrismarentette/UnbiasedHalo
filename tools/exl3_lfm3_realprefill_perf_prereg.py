#!/usr/bin/env python3
"""Node2 one-command scripted PREREG driver for card 45513a (exl3-dense-realprefill-perf).

Frozen one-command pass on the existing W1 lfm3_q4.exl3pack ONLY (NO downloads, NO quant change):
  build (node2 BUILD slot) -> parity (unchanged 30685a token/logit parity <=1e-3, repeat bitwise) ->
  measure (clean MEASURE gfx1151 perf: dense-EXL3 vs dense/BF16 load_s/prefill_tok_s/decode_tok_s, GPU floor)
  -> planted (4 perf + 4 parity planted negctls each rc=1) -> gate (aggregate receipt validated fail-closed).

Every phase is wrapped by node2-run.py + gpu_gate.py --gate exl3-lfm3-realprefill-perf --phase <phase>
(--min-gpu-pct 20.0 --low-util-mean 20.0 so the measure phase receipt carries the sustained >=20% GPU floor
check).  Outer wrapper uses distinct gpu_gate phase `driver-all`; the driver's inner `measure` gpu_gate receipt
is embedded as `gpu_gate_receipt` in the aggregate receipt `exl3-lfm3-realprefill-perf-gate-receipt.json`,
validated fail-closed against the frozen PREREG schema (`tools/exl3_lfm3_realprefill_perf.py`).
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
GATE = "exl3-lfm3-realprefill-perf"
BASE_GATE = "exl3-lfm3-realprefill"
DEFAULT_PACK = "/home/ctmar/scratch/unbiased-halo/5d640a-path-a-prep/node2-gate/lfm3_q4.exl3pack"
GPU_FLOOR_PCT = 20.0
GPU_ACTIVE_RATIO_MIN = 0.5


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


def load_json(p):
    try:
        return json.loads(pathlib.Path(p).read_text())
    except Exception:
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
           sys.executable, gg, "--gate", GATE, "--phase", phase, "--out", gate_out,
           "--min-gpu-pct", str(GPU_FLOOR_PCT), "--low-util-mean", str(GPU_FLOOR_PCT), "--"] + list(inner)
    print(f"[{GATE}] phase={phase} mode={mode}: {' '.join(cmd)}", flush=True)
    p = subprocess.Popen(cmd, start_new_session=True)
    aborter.proc = p
    rc = p.wait()
    aborter.proc = None
    return rc


def validate_gpu_receipt(gate_out, phase, psi=5.0, mem=2.0, require_floor=False):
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
    if require_floor:
        gb = r.get("gpu_busy_pct") or {}
        mean = gb.get("mean") if isinstance(gb, dict) else None
        if not isinstance(mean, (int, float)) or mean < GPU_FLOOR_PCT:
            return False, f"gpu_busy mean {mean} < floor {GPU_FLOOR_PCT}"
        ar = r.get("gpu_active_ratio")
        if not isinstance(ar, (int, float)) or ar < GPU_ACTIVE_RATIO_MIN:
            return False, f"gpu_active_ratio {ar} < {GPU_ACTIVE_RATIO_MIN}"
        flags = r.get("flags") or []
        for bad in ("LOW_GPU_UTIL", "NO_GPU_SENSOR", "LOW_GPU_ACTIVE_RATIO"):
            if bad in flags:
                return False, f"gpu_gate flag {bad}"
    return True, "ok"


def build_plan(root, work, gate_out, pack):
    py = str(root / "tools" / "exl3_lfm3_realprefill_perf_phase.py")
    bindir = str(pathlib.Path(work) / "bin")
    common = ["--root", str(root), "--build-dir", bindir, "--gate-out", gate_out]
    cmds = {
        "build": [sys.executable, py, "--phase", "build"] + common,
        "parity": [sys.executable, py, "--phase", "parity"] + common + ["--pack", pack],
        "measure": [sys.executable, py, "--phase", "measure"] + common + ["--pack", pack],
        "planted": [sys.executable, py, "--phase", "planted"] + common + ["--pack", pack],
        "gate": [sys.executable, py, "--phase", "gate"] + common,
    }
    return {"gate": GATE, "root": str(root), "work": str(work), "gate_out": gate_out, "pack": pack,
            "commands": cmds, "bindir": bindir, "stages": ["build", "parity", "measure", "planted", "gate"],
            "gpu_floor_pct": GPU_FLOOR_PCT, "gpu_active_ratio_min": GPU_ACTIVE_RATIO_MIN}


def run_prevalidate(root, work, gate_out, pack, aborter):
    plan = build_plan(root, work, gate_out, pack)
    modes = [("build", "build", 1800), ("parity", "script", 2400), ("measure", "bench", 900),
             ("planted", "script", 900)]
    for ph, mode, to in modes:
        rc = run_wrapped(ph, mode, to, plan["commands"][ph], gate_out, aborter)
        gok, gmsg = validate_gpu_receipt(gate_out, ph, require_floor=(ph == "measure"))
        if rc != 0 or not gok or aborter.aborted:
            print(f"prevalidate: phase {ph} failed rc={rc} {gmsg} {aborter.aborted}")
            return None
    par = load_json(pathlib.Path(gate_out) / "parity_phase.json") or {}
    meas = load_json(pathlib.Path(gate_out) / "exl3_lfm3_realprefill_perf_measure.json") or {}
    pl = load_json(pathlib.Path(gate_out) / "planted_phase.json") or {}
    ut = subprocess.run([sys.executable, "-m", "unittest", str(root / "tools/test_exl3_lfm3_realprefill_perf.py")],
                        cwd=str(root), capture_output=True, text=True)
    ut_ok = ut.returncode == 0 and "skipped" not in (ut.stdout + ut.stderr).lower()
    pvprep = subprocess.run([sys.executable, str(root / "tools/exl3_lfm3_realprefill_perf_prevalidate.py")],
                            cwd=str(root), capture_output=True, text=True)
    prep_ok = pvprep.returncode == 0
    sw = subprocess.run([sys.executable, str(root / "tools/check_switches.py"), str(root)],
                        cwd=str(root), capture_output=True, text=True)
    dc = subprocess.run([sys.executable, str(root / "tools/check_doc_citations.py"), str(root)],
                        cwd=str(root), capture_output=True, text=True)
    ok = bool(par.get("ok") is True and meas.get("ok") is True and pl.get("ok") is True and ut_ok and prep_ok and
              sw.returncode == 0 and "852" in sw.stdout and dc.returncode == 0)
    scripts = {}
    for key, rel in (("driver", "tools/exl3_lfm3_realprefill_perf_prereg.py"),
                     ("phase", "tools/exl3_lfm3_realprefill_perf_phase.py"),
                     ("tool", "tools/exl3_lfm3_realprefill_perf.py"),
                     ("prevalidate", "tools/exl3_lfm3_realprefill_perf_prevalidate.py"),
                     ("probe_cu", "tools/exl3_lfm3_realprefill_perf_probe.cu"),
                     ("test", "tools/test_exl3_lfm3_realprefill_perf.py")):
        scripts[key] = {"path": str(root / rel), "sha256": sha256_file(root / rel)}
    rec = {"kind": "exl3-lfm3-realprefill-perf-prevalidation", "ok": ok,
           "compile_mode": "full_compile", "admission_ready": ok,
           "script_sha256": sha256_file(pathlib.Path(__file__)),
           "scripts": scripts,
           "checks": ["build (parity probe + hipcc perf probe + 4 perf + 4 parity planted negctls)",
                      "parity (real W1 pack, unchanged 30685a gate)", "measure (clean MEASURE gfx1151, >=20% floor)",
                      "planted negctls rc1", "unittest", "prep-validator", "switches 852", "doc citations"],
           "unit_tests_ok": ut_ok, "prep_validator_ok": prep_ok,
           "switches_ok": bool(sw.returncode == 0 and "852" in sw.stdout),
           "doc_citations_ok": dc.returncode == 0,
           "utc": now_z()}
    p = pathlib.Path(gate_out) / "prevalidation_receipt.json"
    p.write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n")
    print(f"prevalidate receipt={p} ok={ok}")
    return p if ok else None


def _runtime_ok(rt, names):
    if not isinstance(rt, list) or len(rt) != len(names):
        return False
    seen = {}
    for e in rt:
        if not isinstance(e, dict) or not isinstance(e.get("name"), str):
            return False
        if e.get("ok") is not True:
            return False
        seen[e["name"]] = True
    return set(seen) == set(names)


def _planted_ok(pl, names):
    if not isinstance(pl, list) or len(pl) != len(names):
        return False
    seen = {}
    for e in pl:
        if not isinstance(e, dict) or not isinstance(e.get("name"), str):
            return False
        if e.get("rc") != 1 or e.get("ok") is not True:
            return False
        seen[e["name"]] = True
    return set(seen) == set(names)


def assemble_gate_receipt(gate_out, root, prevalidation_path):
    sys.path.insert(0, str(root / "tools"))
    import exl3_lfm3_realprefill as B
    import exl3_lfm3_realprefill_perf as V
    par = load_json(pathlib.Path(gate_out) / "parity_phase.json") or {}
    meas = load_json(pathlib.Path(gate_out) / "exl3_lfm3_realprefill_perf_measure.json") or {}
    pl = load_json(pathlib.Path(gate_out) / "planted_phase.json") or {}
    if not prevalidation_path:
        cand = pathlib.Path(gate_out) / "prevalidation_receipt.json"
        prevalidation_path = str(cand) if cand.is_file() else ""
    pv = load_json(prevalidation_path) if prevalidation_path else None
    gg = load_json(pathlib.Path(gate_out) / f"{GATE}--measure.json") or {}
    ps = subprocess.run([sys.executable, str(root / "tools/check_switches.py"), str(root)],
                        cwd=str(root), capture_output=True, text=True)
    pd = subprocess.run([sys.executable, str(root / "tools/check_doc_citations.py"), str(root)],
                        cwd=str(root), capture_output=True, text=True)
    m = re.search(r"(\d+) registered switches == (\d+)", ps.stdout or "")
    reg = int(m.group(1)) if m else 0
    cm = re.search(r"ceiling (\d+)", ps.stdout or "")
    ceil = int(cm.group(1)) if cm else 0

    numeric = dict(par.get("prefill") or {})
    numeric["pack_sha256"] = par.get("pack_sha256")
    rt = ((numeric.get("probe_negctls") or {}).get("runtime")) or []
    rt_ok = _runtime_ok(rt, B.RUNTIME_NEGCTLS)
    parity_pl = pl.get("parity_planted") or []
    pp_ok = _planted_ok(parity_pl, B.PLANTED_NEGCTLS)
    numeric["probe_negctls"] = {"ok": bool(rt_ok and pp_ok), "runtime": rt, "planted": parity_pl}

    probe = meas.get("probe") or {}
    perf_pl = pl.get("planted") or []
    perf_pl_ok = _planted_ok(perf_pl, V.PLANTED_NEGCTLS)
    probe_rt = (probe.get("negctls") or {}).get("cases") or []
    probe_rt_ok = _runtime_ok(probe_rt, V.RUNTIME_NEGCTLS)
    perf_ok = bool(meas.get("ok") is True and probe.get("ok") is True and
                   (meas.get("probe_rc") == 0) and probe_rt_ok and perf_pl_ok)
    perf = {
        "ok": perf_ok, "mode": "MEASURE",
        "matrices": (probe.get("selection") or {}).get("matrices"),
        "load": probe.get("load"), "prefill": probe.get("prefill"), "decode": probe.get("decode"),
        "arm_parity": probe.get("parity"),
        "probe": {"ok": probe.get("ok"), "rc": meas.get("probe_rc"),
                  "checks": probe.get("checks"), "failed": probe.get("failed")},
        "probe_negctls": {"ok": bool(probe_rt_ok and perf_pl_ok), "runtime": probe_rt, "planted": perf_pl},
    }
    rec = {
        "ok": bool(par.get("ok") is True and perf_ok and numeric.get("ok") is True),
        "gate": V.EXPECTED_GATE,
        "model_config": meas.get("model_config") or par.get("model_config"),
        "fixed_prompt": meas.get("fixed_prompt") or par.get("fixed_prompt"),
        "perf_prompt": meas.get("perf_prompt"),
        "pack_sha256": meas.get("pack_sha256") or par.get("pack_sha256"),
        "selection_sha256": meas.get("selection_sha256"),
        "perf": perf,
        "numeric_parity": numeric,
        "switches": {"pass": bool(ps.returncode == 0 and reg == 852 and ceil == 852), "registered": reg,
                     "ceiling": ceil},
        "doc_citations": {"pass": pd.returncode == 0},
        "prevalidation": {k: (pv or {}).get(k) for k in ("ok", "admission_ready", "compile_mode", "script_sha256")},
        "gpu_gate_receipt": gg,
        "outer_gpu_gate_receipt": f"{GATE}--driver-all.json",
        "utc": now_z(),
    }
    vok, errs = V.validate_gate_receipt_obj(rec)
    rec["ok"] = bool(rec["ok"] and vok)
    rec["validation_errors"] = errs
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
    work = a.work or f"/tmp/exl3_lfm3_realprefill_perf_{os.getpid()}"
    gate_out = os.path.abspath(os.path.expanduser(a.gate_out))
    phases = ["build", "parity", "measure", "planted", "gate"] if a.stage == "all" else ["build"]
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
        modes = {"build": ("build", 1800), "parity": ("script", 2400), "measure": ("bench", 900),
                 "planted": ("script", 900), "gate": ("script", 300)}
        for ph in phases:
            mode, to = modes[ph]
            rc = run_wrapped(ph, mode, to, plan["commands"][ph], gate_out, aborter)
            gok, gmsg = validate_gpu_receipt(gate_out, ph, require_floor=(ph == "measure"))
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
