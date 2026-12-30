#!/usr/bin/env python3
"""Node2/gfx1151 PREREG phaserunner for the EXL3 W3 integration gate (card 6f3272).

Runs ON node2 inside an orchestrator-approved exclusive window. Every phase is wrapped by the mandatory
`node2-run.py` + `gpu_gate.py --gate exl3-w3 --phase <build|tiny-parity|subset|gate> --out <gate-out>` harness.
`--dry-run` prints the exact wrapper plan from node3 without compiling or touching the GPU. Phases are cheap-first:
build (host integration test + gfx1151 device binary), tiny-parity (1-expert 128x128 synthetic canonical pack),
subset (2-expert mixed-rate v8 pack + HIP graph capture + placement/peer/refusal checks), gate (host integration
test + receipt validation + gpu_gate report). A monitor aborts a phase if node2 PSI memory avg10 > 5.0 or
MemAvailable < 2.0 GiB; the work dir is removed unless --keep-work. No model/weights/download/install; no full LFM3.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import pathlib
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time

PREREG = {
    "card": "6f3272",
    "project": "unbiased-halo",
    "workstream": "W3 integration gate",
    "gate": "exl3-w3",
    "arch": "gfx1151",
    "scope": "synthetic/small-tensor integration: tiny canonical UHX3PACK (128x128) + mixed-rate v8 2-expert subset; "
             "loader load_exl3_pack -> dense+v8 resolve -> run_exl3_prompt_expert dequant-once FP16 -> "
             "gate/up GEMM -> swiglu -> down GEMM vs host reference; Wave32 gemv T=4/T=1 parity; HIP graph "
             "capture/instantiate/replay; placement/peer/graph-plan policy; fail-closed refusals. NO full LFM3 path.",
    "instrumentation": "node2-run.py + gpu_gate.py --gate exl3-w3 --phase {build,tiny-parity,subset,gate} "
                       "--out ~/scratch/house/node2-gpu-gates; report table emitted",
    "abort": "phase monitor aborts if PSI memory avg10 > 5.0 or MemAvailable < 2.0 GiB; preflight aborts on same",
    "teardown": "/tmp work dir removed at exit unless --keep-work; receipts remain under --gate-out",
    "gates": {
        "build": "host integration test + gfx1151 hipcc device gate binary compile clean",
        "tiny-parity": "device gate --stage tiny exit 0; receipt ok=true failed=0 checks>0; host-vs-device prompt rel "
                       "<= 5e-3; dequant_calls==1 per expert; Wave32 gemv T=4 rel<=1e-3 and T=4==T=1 bitwise; "
                       "graph node guard pass; negctl refusals pass",
        "subset": "device gate --stage subset exit 0; 2 mixed-rate v8 experts end-to-end; mixed-v8 placement/peer "
                  "refusal + graph zone capture-safe; HIP graph replay bitwise equal; negctl refusals pass",
        "gate": "host integration test exit 0; every phase gpu_gate receipt exit_code==0, samples_n>=1, PSI<=5, "
                "MemAvailable_min>=2.0 GiB; device receipts ok=true; report emitted",
    },
}


def now_z() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def read_psi_mem_avg10():
    try:
        with open("/proc/pressure/memory") as f:
            for line in f:
                if line.startswith("some "):
                    for tok in line.split():
                        if tok.startswith("avg10="):
                            return float(tok.split("=")[1])
    except OSError:
        return None
    return None


def read_mem_available_gib():
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 1048576.0
    except OSError:
        return None
    return None


def host_is_node2() -> bool:
    h = socket.gethostname().strip().lower()
    return h == "node2" or h.startswith("node2.")


def resolve_rocm(explicit):
    if explicit:
        return explicit
    env = os.environ.get("ROCM_PATH") or os.environ.get("HIP_PATH")
    if env:
        return env
    for cand in (os.path.expanduser("~/rocm/install"), "/opt/rocm/core-10.2", "/opt/rocm"):
        if os.path.isdir(cand):
            return cand
    return os.path.expanduser("~/rocm/install")


def resolve_tool(rocm, names):
    for rel in names:
        cand = os.path.join(rocm, rel)
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return None


class Aborter:
    """Watches node2 memory pressure and kills the phase process group if thresholds are breached."""
    def __init__(self, psi_abort: float, mem_abort_gib: float):
        self.psi_abort = psi_abort
        self.mem_abort_gib = mem_abort_gib
        self.proc = None
        self.stop = False
        self.aborted = None
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self.thread.start()

    def _run(self):
        while not self.stop:
            psi = read_psi_mem_avg10()
            mem = read_mem_available_gib()
            bad = None
            if psi is not None and psi > self.psi_abort:
                bad = f"PSI memory avg10={psi} > {self.psi_abort}"
            elif mem is not None and mem < self.mem_abort_gib:
                bad = f"MemAvailable={mem:.2f} GiB < {self.mem_abort_gib} GiB"
            if bad and self.proc is not None and self.proc.poll() is None:
                self.aborted = bad
                try:
                    os.killpg(os.getpgid(self.proc.pid), signal.SIGTERM)
                    time.sleep(1.0)
                    if self.proc.poll() is None:
                        os.killpg(os.getpgid(self.proc.pid), signal.SIGKILL)
                except OSError:
                    pass
            time.sleep(0.5)

    def finish(self):
        self.stop = True
        self.thread.join(timeout=2.0)


def run_wrapped(phase: str, mode: str, timeout: int, inner_cmd, gate_out: str, aborter: Aborter):
    node2_run = os.path.expanduser("~/house/jigs/node2-run.py")
    gpu_gate = os.path.expanduser("~/house/jigs/gpu_gate.py")
    cmd = [sys.executable, node2_run, "--mode", mode, "--max-jobs", "4", "--timeout", str(timeout), "--",
           sys.executable, gpu_gate, "--gate", "exl3-w3", "--phase", phase, "--out", gate_out, "--"] + list(inner_cmd)
    print(f"[exl3-w3] phase={phase} mode={mode} timeout={timeout}s: {' '.join(cmd)}", flush=True)
    p = subprocess.Popen(cmd, start_new_session=True)
    aborter.proc = p
    rc = p.wait()
    aborter.proc = None
    return rc


def load_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return None


def validate_gpu_receipt(gate_out: str, phase: str, psi_abort: float, mem_abort_gib: float):
    path = os.path.join(gate_out, f"exl3-w3--{phase}.json")
    rec = load_json(path)
    if rec is None:
        return False, f"missing/unparseable gpu_gate receipt {path}"
    if rec.get("exit_code") != 0:
        return False, f"gpu_gate receipt exit_code={rec.get('exit_code')}"
    if rec.get("samples_n", 0) < 1:
        return False, "gpu_gate receipt had no samples"
    psi = rec.get("psi_mem_avg10_max")
    mem = rec.get("mem_available_min_gib")
    if psi is None or mem is None:
        return False, "gpu_gate receipt missing PSI/MemAvailable samples"
    if psi > psi_abort:
        return False, f"gpu_gate receipt PSI max {psi} > {psi_abort}"
    if mem < mem_abort_gib:
        return False, f"gpu_gate receipt MemAvailable min {mem} < {mem_abort_gib}"
    return True, "ok"


def validate_device_receipt(path: str):
    rec = load_json(path)
    if rec is None:
        return False, f"missing/unparseable device receipt {path}"
    if rec.get("ok") is not True or rec.get("failed") != 0 or rec.get("checks", 0) <= 0:
        return False, f"device receipt failed: {rec}"
    if rec.get("graph_nodes", 0) > 4096:
        return False, f"device receipt graph_nodes={rec.get('graph_nodes')} over 4096 cap"
    if rec.get("graph_bitwise") is not True:
        return False, "device receipt graph_bitwise != true"
    return True, "ok"


def main():
    ap = argparse.ArgumentParser(description="EXL3 W3 integration node2 PREREG phaserunner (card 6f3272)")
    ap.add_argument("--window-ack", default="", help="operator/orchestrator GO id (required for actual run)")
    ap.add_argument("--stage", choices=["all", "tiny", "subset"], default="all")
    ap.add_argument("--work", default="", help="phase work dir under /tmp (default /tmp/exl3_w3_gate_<pid>)")
    ap.add_argument("--gate-out", default=os.path.expanduser("~/scratch/house/node2-gpu-gates"))
    ap.add_argument("--rocm", default=None)
    ap.add_argument("--psi-abort", type=float, default=5.0)
    ap.add_argument("--mem-abort-gib", type=float, default=2.0)
    ap.add_argument("--keep-work", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="print wrapper plan without running/compiling")
    a = ap.parse_args()

    root = pathlib.Path(__file__).resolve().parent.parent
    work = a.work or f"/tmp/exl3_w3_gate_{os.getpid()}"
    gate_out = os.path.abspath(os.path.expanduser(a.gate_out))
    rocm = resolve_rocm(a.rocm)
    hipcc = os.environ.get("HIPCC") or resolve_tool(rocm, ["bin/hipcc"]) or shutil.which("hipcc")
    gxx = os.environ.get("CXX") or shutil.which("g++")
    phases = ["build", "gate"]
    if a.stage == "all":
        phases = ["build", "tiny-parity", "subset", "gate"]
    elif a.stage == "tiny":
        phases = ["build", "tiny-parity", "gate"]
    elif a.stage == "subset":
        phases = ["build", "subset", "gate"]

    inc = f"-I{root}/include -I{root}/include/strata/hip_compat -I{root}/tests/prefill -I{root}/tests/kernels"
    host_srcs = (f"{root}/tests/prefill/exl3_w3_integration_test.cpp {root}/src/prefill/exl3_integration.cpp "
                 f"{root}/src/prefill/exl3_prompt.cpp {root}/src/core/exl3_loader.cpp {root}/src/core/exl3_pack.cpp")
    dev_srcs = (f"{root}/tests/hip/exl3_w3_integration_gate.cu {root}/src/kernels/exl3_wave32.cu "
                f"{root}/src/kernels/exl3_dequant_f16.cu {root}/src/prefill/exl3_integration.cpp "
                f"{root}/src/prefill/exl3_prompt.cpp {root}/src/core/exl3_loader.cpp {root}/src/core/exl3_pack.cpp")
    build_cmd = ["bash", "-c",
                 f"set -euo pipefail; mkdir -p {work}; "
                 f"{gxx or 'g++'} -std=c++17 -O2 -Wall -Wextra -Wno-unknown-pragmas -I{root}/include "
                 f"-I{root}/tests/prefill {host_srcs} -o {work}/exl3_w3_integration_test; "
                 f"{(hipcc or 'hipcc')} --offload-arch=gfx1151 -O3 -std=c++17 -ffp-contract=off -Wno-unknown-pragmas "
                 f"{inc} {dev_srcs} -o {work}/exl3_w3_integration_gate"]
    tiny_cmd = [f"{work}/exl3_w3_integration_gate", "--stage", "tiny", "--work-dir", gate_out,
                "--receipt", f"{gate_out}/w3_device_tiny.json"]
    subset_cmd = [f"{work}/exl3_w3_integration_gate", "--stage", "subset", "--work-dir", gate_out,
                  "--receipt", f"{gate_out}/w3_device_subset.json"]
    gate_cmd = ["bash", "-c",
                f"set -euo pipefail; {work}/exl3_w3_integration_test | tee {gate_out}/w3_host_integration.txt"]

    plan = {
        "prereg": PREREG,
        "root": str(root),
        "work": work,
        "gate_out": gate_out,
        "rocm": rocm,
        "hipcc": hipcc,
        "stages": phases,
        "commands": {
            "build": build_cmd,
            "tiny-parity": tiny_cmd,
            "subset": subset_cmd,
            "gate": gate_cmd,
        },
        "host_is_node2": host_is_node2(),
    }
    if a.dry_run:
        print(json.dumps(plan, indent=1))
        return 0
    if not host_is_node2():
        print("REFUSE: this PREREG runner must run ON node2 (use --dry-run from node3); no node2 job executed",
              file=sys.stderr)
        return 2
    if not a.window_ack or a.window_ack.upper() in ("HOLD", "NONE"):
        print("REFUSE: --window-ack <GO-id> required (no window admitted)", file=sys.stderr)
        return 2
    if not gxx:
        print("REFUSE: g++ not found", file=sys.stderr)
        return 2
    if not hipcc:
        print("REFUSE: hipcc not found (set --rocm/HIPCC); device gate cannot compile", file=sys.stderr)
        return 2
    psi0 = read_psi_mem_avg10()
    mem0 = read_mem_available_gib()
    if psi0 is not None and psi0 > a.psi_abort:
        print(f"ABORT preflight: PSI memory avg10={psi0} > {a.psi_abort}", file=sys.stderr)
        return 3
    if mem0 is not None and mem0 < a.mem_abort_gib:
        print(f"ABORT preflight: MemAvailable={mem0:.2f} GiB < {a.mem_abort_gib}", file=sys.stderr)
        return 3

    os.makedirs(gate_out, exist_ok=True)
    os.makedirs(work, exist_ok=True)
    analysis = {
        "prereg": PREREG,
        "window_ack": a.window_ack,
        "started_utc": now_z(),
        "host": socket.gethostname(),
        "git_head": subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"],
                                   capture_output=True, text=True).stdout.strip(),
        "preflight": {"psi_mem_avg10": psi0, "mem_available_gib": mem0},
        "phases": {},
    }
    aborter = Aborter(a.psi_abort, a.mem_abort_gib)
    aborter.start()
    rc_total = 0
    try:
        phase_specs = {
            "build": ("build", 900, build_cmd),
            "tiny-parity": ("bench", 300, tiny_cmd),
            "subset": ("bench", 300, subset_cmd),
            "gate": ("script", 300, gate_cmd),
        }
        for phase in phases:
            mode, timeout, cmd = phase_specs[phase]
            rc = run_wrapped(phase, mode, timeout, cmd, gate_out, aborter)
            ok_rc = rc == 0
            if phase == "build":
                ok_gpu, msg_gpu = validate_gpu_receipt(gate_out, phase, a.psi_abort, a.mem_abort_gib)
                ok = ok_rc and ok_gpu
                detail = msg_gpu if not ok_gpu else "build ok"
            elif phase in ("tiny-parity", "subset"):
                ok_gpu, msg_gpu = validate_gpu_receipt(gate_out, phase, a.psi_abort, a.mem_abort_gib)
                dev_path = f"{gate_out}/w3_device_{'tiny' if phase == 'tiny-parity' else 'subset'}.json"
                ok_dev, msg_dev = validate_device_receipt(dev_path)
                ok = ok_rc and ok_gpu and ok_dev
                detail = "; ".join(x for x in [msg_gpu if not ok_gpu else "", msg_dev if not ok_dev else ""] if x)
            else:
                ok_gpu, msg_gpu = validate_gpu_receipt(gate_out, phase, a.psi_abort, a.mem_abort_gib)
                # Validate prior phase receipts too (gate phase is the aggregate gate).
                ok = ok_rc and ok_gpu
                details = [] if ok_gpu else [msg_gpu]
                for prior in phases:
                    if prior in ("tiny-parity", "subset"):
                        gp = f"w3_device_{'tiny' if prior == 'tiny-parity' else 'subset'}.json"
                        ok_p, msg_p = validate_device_receipt(f"{gate_out}/{gp}")
                        ok = ok and ok_p
                        if not ok_p:
                            details.append(f"{prior}: {msg_p}")
                detail = "; ".join(details) if details else "aggregate gate ok"
            analysis["phases"][phase] = {"rc": rc, "ok": ok, "gpu_gate": f"exl3-w3--{phase}.json",
                                         "detail": detail, "aborted": aborter.aborted}
            print(f"[exl3-w3] phase={phase} rc={rc} ok={ok} {detail}", flush=True)
            if not ok or aborter.aborted:
                rc_total = 1
                break
        analysis["finished_utc"] = now_z()
        analysis["ok"] = rc_total == 0 and not aborter.aborted
        report_path = os.path.join(gate_out, "exl3_w3--prereg-report.json")
        with open(report_path, "w") as f:
            json.dump(analysis, f, indent=1)
        # gpu_gate report table (local read-only).
        rep = subprocess.run([sys.executable, os.path.expanduser("~/house/jigs/gpu_gate.py"),
                              "--report", gate_out], capture_output=True, text=True)
        with open(os.path.join(gate_out, "exl3_w3--report.md"), "w") as f:
            f.write(rep.stdout)
        print(rep.stdout, flush=True)
        print(f"exl3_w3_prereg: ok={analysis['ok']} report={report_path}")
        return 0 if analysis["ok"] else 1
    finally:
        aborter.finish()
        if not a.keep_work:
            shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
