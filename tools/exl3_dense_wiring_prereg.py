#!/usr/bin/env python3
"""Node2/gfx1151 PREREG phaserunner for card 40a95b (dense non-expert EXL3 prefill wiring).

One-command scripted pass, run ON node2 inside an orchestrator-approved exclusive window with a GO id.  Every
phase is wrapped by the mandatory `node2-run.py` + `gpu_gate.py --gate exl3-dense-wiring --phase <name> --out
~/scratch/house/node2-gpu-gates` harness.  `--dry-run` prints the exact plan from node3 without compiling or
touching node2/GPU.  Phases are cheap-first: build -> tiny-parity -> subset (conditional on the locally present
W1 `exl3_4.0bpw` stage, NO downloads) -> gate.  A monitor aborts a phase process group if node2 PSI memory avg10
> 5.0 or MemAvailable < 2.0 GiB; the /tmp work dir is removed unless --keep-work.  No model/weights download,
no live/prod change, no installs.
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

GATE_ID = "exl3-dense-wiring"
NEGCTLS = [
    "STRATA_NEGCTL_EXL3_DENSE_WIRING_ALLOW_BAD_GEOM",
    "STRATA_NEGCTL_EXL3_DENSE_WIRING_ALLOW_MIXED",
    "STRATA_NEGCTL_EXL3_DENSE_WIRING_ALLOW_AMBIGUOUS",
    "STRATA_NEGCTL_EXL3_DENSE_WIRING_SKIP_HOST_HOOKS",
    "STRATA_NEGCTL_EXL3_DENSE_WIRING_SKIP_BIAS",
    "STRATA_NEGCTL_EXL3_DENSE_WIRING_DEQUANT_PER_ROW",
]
CALLSITE_NEGCTLS = [
    "STRATA_NEGCTL_EXL3_DENSE_CALLSITE_FALLBACK_ON_EXL3",
    "STRATA_NEGCTL_EXL3_DENSE_CALLSITE_ALLOW_STRIDES",
    "STRATA_NEGCTL_EXL3_DENSE_CALLSITE_DEQUANT_PER_ROW",
    "STRATA_NEGCTL_EXL3_DENSE_CALLSITE_SKIP_HOST_VALIDATE",
    "STRATA_NEGCTL_EXL3_DENSE_CALLSITE_MLP_FALLBACK",
]
DEFAULT_CHECKPOINT = "/home/ctmar/scratch/unbiased-halo/270c54-exl3-quant/exl3_4.0bpw"
DEFAULT_PACK = "/home/ctmar/scratch/unbiased-halo/5d640a-path-a-prep/node2-gate/lfm3_q4.exl3pack"

PREREG = {
    "card": "40a95b",
    "project": "unbiased-halo",
    "workstream": "exl3-dense-prefill-wiring",
    "gate": GATE_ID,
    "arch": "gfx1151",
    "scope": "dense non-expert EXL3 matrix production wiring: role/name resolve -> geometry/mixed/ambiguous "
             "fail-closed -> dequant-once FP16 row layout -> existing FP16 GEMM contract; tiny synthetic canonical "
             "UHX3PACK parity + conditional real LFM3 W1 exl3_4.0bpw subset (no downloads).",
    "instrumentation": "node2-run.py + gpu_gate.py --gate exl3-dense-wiring --phase {build,tiny-parity,subset,gate} "
                       "--out ~/scratch/house/node2-gpu-gates; runner emits prereg report + gpu_gate report table",
    "abort": "phase monitor aborts if PSI memory avg10 > 5.0 or MemAvailable < 2.0 GiB; preflight aborts on same",
    "teardown": "/tmp work dir removed at exit unless --keep-work; receipts remain under --gate-out",
    "gates": {
        "build": "host wiring test + callsite test + 11 planted negctl binaries (6 wiring + 5 callsite) + probe + gfx1151 device tiny gate "
                 "compile clean",
        "tiny-parity": "host wiring test + callsite test 0 failed (dequant parity <=1e-3, GEMM parity <=2e-2, "
                       "non-EXL3 bit-identical, MLP + partial-family fallback); all 11 planted negctls exit rc=1 fail-closed; device tiny gate "
                       "receipt ok=true failed=0 checks>0, "
                       "device-vs-host max_rel<=5e-3, dequant_calls==matrices (once per matrix) and "
                       "gemm_calls==matrices, device negctls>=4",
        "subset": "conditional: if W1 exl3_4.0bpw checkpoint and converted pack are absent, explicit skip receipt "
                  "(no download); otherwise convert-loader + oracle-subset (payload bytes byte-identical to source, "
                  "independent oracle max_rel<=1e-9, selected_n>=2) + bounded host wiring probe on a real LFM3 "
                  "dense projection (dequant_calls==1, gemm_calls==1, dispatch-vs-direct max_rel<=2e-2 and "
                  "embed threshold <=1e-3)",
        "gate": "host wiring test exit 0; every gpu_gate receipt exit_code==0, samples_n>=1, PSI<=5, "
                "MemAvailable_min>=2.0 GiB; tiny-parity/subset phase receipts pass (or subset explicit skip); "
                "gpu_gate report table emitted",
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
           sys.executable, gpu_gate, "--gate", GATE_ID, "--phase", phase, "--out", gate_out, "--"] + list(inner_cmd)
    print(f"[{GATE_ID}] phase={phase} mode={mode} timeout={timeout}s: {' '.join(cmd)}", flush=True)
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
    path = os.path.join(gate_out, f"{GATE_ID}--{phase}.json")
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


def _summary_has_checks(summary) -> bool:
    import re as _re
    m = _re.search(r"(\d+) checks, 0 failed", summary or "")
    return bool(m and int(m.group(1)) > 0)


def validate_tiny_phase(path: str):
    rec = load_json(path)
    if not isinstance(rec, dict):
        return False, "missing/unparseable tiny phase receipt"
    if rec.get("ok") is not True:
        return False, f"tiny phase not ok: {rec.get('error') or rec.get('host_test')}"
    h = rec.get("host_test") or {}
    if h.get("ok") is not True or h.get("rc") != 0 or not _summary_has_checks(h.get("summary")):
        return False, f"host wiring test failed: {h}"
    c = rec.get("callsite_test") or {}
    if c.get("ok") is not True or c.get("rc") != 0 or not _summary_has_checks(c.get("summary")):
        return False, f"callsite host test failed: {c}"
    neg = rec.get("negctls") or {}
    for m in NEGCTLS + CALLSITE_NEGCTLS:
        e = neg.get(m) or {}
        if e.get("rc") != 1 or e.get("ok") is not True:
            return False, f"negctl {m} did not exit rc=1: {e}"
    d = rec.get("device_tiny") or {}
    if d.get("ok") is not True or d.get("rc") != 0 or d.get("failed") != 0 or int(d.get("checks") or 0) <= 0:
        return False, f"device tiny gate failed: {d}"
    mx = d.get("max_rel")
    if not isinstance(mx, (int, float)) or mx > 5e-3:
        return False, f"device tiny max_rel {mx} > 5e-3"
    if d.get("dequant_calls") != d.get("matrices") or d.get("gemm_calls") != d.get("matrices"):
        return False, f"device tiny dequant-once/gemm counts wrong: {d}"
    return True, "ok"


def validate_subset_phase(path: str):
    rec = load_json(path)
    if not isinstance(rec, dict):
        return False, "missing/unparseable subset phase receipt"
    if rec.get("skipped") is True:
        if rec.get("ok") is not True or not rec.get("reason"):
            return False, f"invalid subset skip receipt: {rec}"
        return True, f"skipped: {rec.get('reason')}"
    if rec.get("ok") is not True:
        return False, f"subset phase failed: {rec.get('error')}"
    o = rec.get("oracle") or {}
    if o.get("ok") is not True or not isinstance(o.get("max_rel"), (int, float)) or o.get("max_rel") > 1e-9:
        return False, f"subset oracle failed: {o}"
    p = rec.get("probe") or {}
    if p.get("ok") is not True or p.get("dequant_calls") != 1 or p.get("gemm_calls") != 1:
        return False, f"subset wiring probe failed: {p}"
    if not isinstance(p.get("max_rel"), (int, float)) or p.get("max_rel") > 2e-2:
        return False, f"subset probe max_rel {p.get('max_rel')} > 2e-2"
    return True, "ok"


def build_plan(root: pathlib.Path, work: pathlib.Path, gate_out: str, hipcc: str, gxx: str,
               a) -> dict:
    inc = (f"-I{root}/include -I{root}/include/strata/hip_compat -I{root}/tests/prefill "
           f"-I{root}/tests/kernels")
    host_srcs = (f"{root}/tests/prefill/exl3_dense_wiring_test.cpp {root}/src/prefill/exl3_dense_wiring.cpp "
                 f"{root}/src/prefill/exl3_dense_dispatch.cpp {root}/src/core/exl3_loader.cpp "
                 f"{root}/src/core/exl3_pack.cpp")
    callsite_srcs = (f"{root}/tests/prefill/exl3_dense_callsite_test.cpp "
                     f"{root}/src/prefill/exl3_dense_callsite.cpp {root}/src/prefill/exl3_dense_wiring.cpp "
                     f"{root}/src/prefill/exl3_dense_dispatch.cpp {root}/src/core/exl3_loader.cpp "
                     f"{root}/src/core/exl3_pack.cpp")
    probe_srcs = (f"{root}/tools/exl3_dense_wiring_probe.cpp {root}/src/prefill/exl3_dense_wiring.cpp "
                  f"{root}/src/prefill/exl3_dense_dispatch.cpp {root}/src/core/exl3_loader.cpp "
                  f"{root}/src/core/exl3_pack.cpp")
    dev_srcs = (f"{root}/tests/hip/exl3_dense_tiny_gate.cu {root}/src/kernels/exl3_wave32.cu "
                f"{root}/src/prefill/exl3_dense_dispatch.cpp {root}/src/core/exl3_pack.cpp "
                f"{root}/src/core/exl3_loader.cpp")
    gxx = gxx or "g++"
    hipcc = hipcc or "hipcc"
    host_cmd = (f"{gxx} -std=c++20 -O2 -Wall -Wextra -Werror -I{root}/include {host_srcs} "
                f"-o {work}/bin/exl3_dense_wiring_test")
    callsite_cmd = (f"{gxx} -std=c++20 -O2 -Wall -Wextra -Werror -I{root}/include {callsite_srcs} "
                    f"-o {work}/bin/exl3_dense_callsite_test")
    neg_cmds = [f"{gxx} -std=c++20 -O2 -Wall -Wextra -Werror -D{m} -I{root}/include {host_srcs} "
                f"-o {work}/bin/neg_{m}" for m in NEGCTLS]
    neg_cmds += [f"{gxx} -std=c++20 -O2 -Wall -Wextra -Werror -D{m} -I{root}/include {callsite_srcs} "
                 f"-o {work}/bin/neg_{m}" for m in CALLSITE_NEGCTLS]
    probe_cmd = (f"{gxx} -std=c++20 -O2 -Wall -Wextra -Werror -I{root}/include {probe_srcs} "
                 f"-o {work}/bin/exl3_dense_wiring_probe")
    dev_cmd = (f"{hipcc} --offload-arch=gfx1151 -O3 -std=c++20 -ffp-contract=off -Wno-unknown-pragmas "
               f"{inc} {dev_srcs} -o {work}/bin/exl3_dense_tiny_gate")
    build_cmd = ["bash", "-c", f"set -euo pipefail; mkdir -p {work}/bin; " +
                 "; ".join([host_cmd, callsite_cmd, probe_cmd, dev_cmd] + neg_cmds)]
    phase_py = str(root / "tools" / "exl3_dense_wiring_phase.py")
    tiny_cmd = [sys.executable, phase_py, "--phase", "tiny-parity", "--root", str(root), "--build-dir",
                f"{work}/bin", "--work", str(work), "--gate-out", gate_out]
    subset_cmd = [sys.executable, phase_py, "--phase", "subset", "--root", str(root), "--build-dir",
                  f"{work}/bin", "--probe", f"{work}/bin/exl3_dense_wiring_probe", "--checkpoint",
                  a.checkpoint, "--pack", a.pack, "--rows", str(a.rows), "--max-elems", str(a.max_elems),
                  "--work", str(work), "--gate-out", gate_out]
    gate_cmd = [sys.executable, phase_py, "--phase", "gate", "--root", str(root), "--build-dir",
                f"{work}/bin", "--gate-out", gate_out]
    return {
        "prereg": PREREG, "root": str(root), "work": str(work), "gate_out": gate_out, "hipcc": hipcc,
        "gxx": gxx, "checkpoint": a.checkpoint, "pack": a.pack,
        "commands": {"build": build_cmd, "tiny-parity": tiny_cmd, "subset": subset_cmd, "gate": gate_cmd},
    }


def main():
    ap = argparse.ArgumentParser(description="EXL3 dense wiring node2 PREREG phaserunner (card 40a95b)")
    ap.add_argument("--window-ack", default="", help="operator/orchestrator GO id (required for actual run)")
    ap.add_argument("--stage", choices=["all", "tiny", "subset"], default="all")
    ap.add_argument("--work", default="", help="phase work dir under /tmp (default /tmp/exl3_dense_wiring_<pid>)")
    ap.add_argument("--gate-out", default=os.path.expanduser("~/scratch/house/node2-gpu-gates"))
    ap.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    ap.add_argument("--pack", default=DEFAULT_PACK)
    ap.add_argument("--rows", type=int, default=2)
    ap.add_argument("--max-elems", type=int, default=24 * 1024 * 1024)
    ap.add_argument("--rocm", default=None)
    ap.add_argument("--psi-abort", type=float, default=5.0)
    ap.add_argument("--mem-abort-gib", type=float, default=2.0)
    ap.add_argument("--keep-work", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="print wrapper plan without running/compiling")
    a = ap.parse_args()

    root = pathlib.Path(__file__).resolve().parent.parent
    work = a.work or f"/tmp/exl3_dense_wiring_{os.getpid()}"
    gate_out = os.path.abspath(os.path.expanduser(a.gate_out))
    rocm = resolve_rocm(a.rocm)
    hipcc = os.environ.get("HIPCC") or resolve_tool(rocm, ["bin/hipcc"]) or shutil.which("hipcc")
    gxx = os.environ.get("CXX") or shutil.which("g++")
    phases = ["build", "tiny-parity", "gate"]
    if a.stage == "all":
        phases = ["build", "tiny-parity", "subset", "gate"]
    elif a.stage == "subset":
        phases = ["build", "tiny-parity", "subset", "gate"]

    plan = build_plan(root, pathlib.Path(work), gate_out, hipcc, gxx, a)
    plan["stages"] = phases
    plan["host_is_node2"] = host_is_node2()
    plan["subset_stage_present"] = (os.path.isdir(a.checkpoint) or os.path.isfile(a.pack))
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
        "prereg": PREREG, "window_ack": a.window_ack, "started_utc": now_z(), "host": socket.gethostname(),
        "git_head": subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"],
                                   capture_output=True, text=True).stdout.strip(),
        "preflight": {"psi_mem_avg10": psi0, "mem_available_gib": mem0}, "phases": {},
    }
    aborter = Aborter(a.psi_abort, a.mem_abort_gib)
    aborter.start()
    rc_total = 0
    try:
        phase_specs = {
            "build": ("build", 1200, plan["commands"]["build"]),
            "tiny-parity": ("bench", 900, plan["commands"]["tiny-parity"]),
            "subset": ("script", 1500, plan["commands"]["subset"]),
            "gate": ("script", 300, plan["commands"]["gate"]),
        }
        for phase in phases:
            mode, timeout, cmd = phase_specs[phase]
            rc = run_wrapped(phase, mode, timeout, cmd, gate_out, aborter)
            ok_rc = rc == 0
            ok_gpu, msg_gpu = validate_gpu_receipt(gate_out, phase, a.psi_abort, a.mem_abort_gib)
            ok = ok_rc and ok_gpu
            detail = msg_gpu if not ok_gpu else ("ok" if ok_rc else f"phase rc={rc}")
            if phase == "tiny-parity":
                ok_p, msg_p = validate_tiny_phase(os.path.join(gate_out, "dense_tiny_phase.json"))
                ok = ok and ok_p
                if not ok_p:
                    detail += f"; {msg_p}"
            elif phase == "subset":
                ok_p, msg_p = validate_subset_phase(os.path.join(gate_out, "dense_subset.json"))
                ok = ok and ok_p
                if not ok_p:
                    detail += f"; {msg_p}"
                else:
                    detail += f"; {msg_p}"
            elif phase == "gate":
                gr = load_json(os.path.join(gate_out, "dense_gate_phase.json")) or {}
                ok_gp = gr.get("ok") is True
                ok = ok and ok_gp
                if not ok_gp:
                    detail += "; gate phase receipt not ok"
                ok_tp, msg_tp = validate_tiny_phase(os.path.join(gate_out, "dense_tiny_phase.json"))
                ok = ok and ok_tp
                if not ok_tp:
                    detail += f"; tiny-parity: {msg_tp}"
                if "subset" in phases:
                    ok_sp, msg_sp = validate_subset_phase(os.path.join(gate_out, "dense_subset.json"))
                    ok = ok and ok_sp
                    if not ok_sp:
                        detail += f"; subset: {msg_sp}"
            analysis["phases"][phase] = {"rc": rc, "ok": ok, "gpu_gate": f"{GATE_ID}--{phase}.json",
                                         "detail": detail, "aborted": aborter.aborted}
            print(f"[{GATE_ID}] phase={phase} rc={rc} ok={ok} {detail}", flush=True)
            if not ok or aborter.aborted:
                rc_total = 1
                break
        analysis["finished_utc"] = now_z()
        analysis["ok"] = rc_total == 0 and not aborter.aborted
        report_path = os.path.join(gate_out, "exl3_dense_wiring--prereg-report.json")
        with open(report_path, "w") as f:
            json.dump(analysis, f, indent=1, sort_keys=True)
            f.write("\n")
        rep = subprocess.run([sys.executable, os.path.expanduser("~/house/jigs/gpu_gate.py"),
                              "--report", gate_out], capture_output=True, text=True)
        with open(os.path.join(gate_out, "exl3_dense_wiring--report.md"), "w") as f:
            f.write(rep.stdout)
        print(rep.stdout, flush=True)
        print(f"exl3_dense_wiring_prereg: ok={analysis['ok']} report={report_path}")
        return 0 if analysis["ok"] else 1
    finally:
        aborter.finish()
        if not a.keep_work:
            shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
