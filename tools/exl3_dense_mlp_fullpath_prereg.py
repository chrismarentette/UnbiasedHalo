#!/usr/bin/env python3
"""Node2/gfx1151 PREREG driver for card bc7a5a (exl3-dense-mlp-fullpath-impl).

One-command scripted pass: build -> host-parity -> device-tiny -> real-lfm3-subset (conditional no-download) ->
gate.  Each phase is wrapped by node2-run.py + gpu_gate.py --gate exl3-dense-mlp-fullpath --phase <phase>.
Outer wrapper should use distinct gpu_gate phase `driver-all` (receipt exl3-dense-mlp-fullpath--driver-all.json);
the driver's inner `gate` phase gpu_gate receipt is embedded as `gpu_gate_receipt` in the final gate receipt
`exl3-dense-mlp-fullpath-gate-receipt.json`, validated fail-closed against the frozen PREREG schema.
"""
from __future__ import annotations
import argparse, hashlib, json, os, pathlib, shutil, signal, socket, subprocess, sys, threading, time

ROOT = pathlib.Path(__file__).resolve().parent.parent
GATE = "exl3-dense-mlp-fullpath"
PLANTED = [
    "STRATA_NEGCTL_EXL3_DENSE_FULLPATH_ALLOW_BAD_GEOM",
    "STRATA_NEGCTL_EXL3_DENSE_FULLPATH_ALLOW_MIXED",
    "STRATA_NEGCTL_EXL3_DENSE_FULLPATH_SKIP_RANGE",
    "STRATA_NEGCTL_EXL3_DENSE_FULLPATH_SKIP_SHORT_BLOB",
    "STRATA_NEGCTL_EXL3_DENSE_FULLPATH_DEQUANT_PER_ROW",
    "STRATA_NEGCTL_EXL3_DENSE_FULLPATH_MLP_FALLBACK",
    "STRATA_NEGCTL_EXL3_DENSE_FULLPATH_SKIP_HOST_VALIDATE",
    "STRATA_NEGCTL_EXL3_DENSE_FULLPATH_ALLOW_HALFSTEP",
]
RUNTIME = [
    "missing_pack", "truncated_pack", "missing_descriptor", "short_blob", "corrupt_descriptor",
    "geometry_mismatch", "mixed_layout", "partial_role", "ambiguous_alias_or_overlap", "bias_unsupported",
    "short_scratch", "short_scheduled_blob", "padded_stride", "missing_hooks", "non128_or_halfstep",
    "malformed_host",
]

def now_z(): return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""): h.update(c)
    return h.hexdigest()

def host_is_node2():
    h = socket.gethostname().strip().lower()
    return h == "node2" or h.startswith("node2.")

def read_psi():
    try:
        for line in open("/proc/pressure/memory"):
            if line.startswith("some "):
                for t in line.split():
                    if t.startswith("avg10="): return float(t.split("=")[1])
    except OSError: return None
    return None

def read_mem():
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable:"): return int(line.split()[1]) / 1048576.0
    except OSError: return None
    return None

class Aborter:
    def __init__(self, psi, mem):
        self.psi, self.mem, self.proc, self.stop, self.aborted = psi, mem, None, False, None
        self.t = threading.Thread(target=self.run, daemon=True)
    def start(self): self.t.start()
    def run(self):
        while not self.stop:
            p, m = read_psi(), read_mem()
            bad = (p is not None and p > self.psi) or (m is not None and m < self.mem)
            if bad and self.proc is not None and self.proc.poll() is None:
                self.aborted = f"PSI={p} Mem={m}"
                try:
                    os.killpg(os.getpgid(self.proc.pid), signal.SIGTERM); time.sleep(1)
                    if self.proc.poll() is None: os.killpg(os.getpgid(self.proc.pid), signal.SIGKILL)
                except OSError: pass
            time.sleep(0.5)
    def finish(self): self.stop = True; self.t.join(timeout=2)

def run_wrapped(phase, mode, timeout, inner, gate_out, aborter):
    nr = os.path.expanduser("~/house/jigs/node2-run.py")
    gg = os.path.expanduser("~/house/jigs/gpu_gate.py")
    cmd = [sys.executable, nr, "--mode", mode, "--max-jobs", "4", "--timeout", str(timeout), "--",
           sys.executable, gg, "--gate", GATE, "--phase", phase, "--out", gate_out, "--"] + list(inner)
    print(f"[{GATE}] phase={phase} mode={mode}: {' '.join(cmd)}", flush=True)
    p = subprocess.Popen(cmd, start_new_session=True); aborter.proc = p; rc = p.wait(); aborter.proc = None
    return rc

def load_json(p):
    try: return json.loads(pathlib.Path(p).read_text())
    except Exception: return None

def validate_gpu_receipt(gate_out, phase, psi=5.0, mem=2.0):
    r = load_json(pathlib.Path(gate_out) / f"{GATE}--{phase}.json")
    if not isinstance(r, dict): return False, f"missing/unparseable gpu_gate {phase}"
    if r.get("exit_code") != 0: return False, f"gpu_gate exit_code={r.get('exit_code')}"
    if int(r.get("samples_n") or 0) < 1: return False, "gpu_gate no samples"
    if not isinstance(r.get("psi_mem_avg10_max"), (int, float)) or r["psi_mem_avg10_max"] > psi:
        return False, "gpu_gate PSI fail"
    if not isinstance(r.get("mem_available_min_gib"), (int, float)) or r["mem_available_min_gib"] < mem:
        return False, "gpu_gate mem fail"
    return True, "ok"

def build_plan(root, work, gate_out, hipcc, gxx, pack):
    g = gxx or "g++"; h = hipcc or "hipcc"
    host_srcs = (f"{root}/tests/prefill/exl3_dense_mlp_fullpath_test.cpp {root}/src/prefill/exl3_dense_loader_host.cpp "
                 f"{root}/src/prefill/exl3_dense_callsite.cpp {root}/src/prefill/exl3_dense_wiring.cpp "
                 f"{root}/src/prefill/exl3_dense_dispatch.cpp {root}/src/core/exl3_loader.cpp {root}/src/core/exl3_pack.cpp")
    dev_srcs = (f"{root}/tests/hip/exl3_dense_mlp_fullpath_gate.cu {root}/src/kernels/exl3_dense_dequant_f16.cu "
                f"{root}/src/kernels/exl3_wave32.cu {root}/src/prefill/exl3_dense_loader_host.cpp "
                f"{root}/src/prefill/exl3_dense_callsite.cpp {root}/src/prefill/exl3_dense_wiring.cpp "
                f"{root}/src/prefill/exl3_dense_dispatch.cpp {root}/src/core/exl3_loader.cpp {root}/src/core/exl3_pack.cpp")
    host_cmd = f"{g} -std=c++20 -O2 -Wall -Wextra -Werror -I{root}/include {host_srcs} -o {work}/bin/exl3_dense_mlp_fullpath_test"
    neg_cmds = [f"{g} -std=c++20 -O2 -Wall -Wextra -Werror -D{m} -I{root}/include {host_srcs} -o {work}/bin/neg_{m}"
                for m in PLANTED]
    dev_cmd = (f"{h} --offload-arch=gfx1151 -O3 -std=c++20 -ffp-contract=off -Wno-unknown-pragmas "
               f"-I{root}/include -I{root}/include/strata/hip_compat -I{root}/tests/prefill {dev_srcs} "
               f"-o {work}/bin/exl3_dense_mlp_fullpath_gate")
    subset_probe_srcs = (f"{root}/tools/exl3_dense_lfm3_subset_probe.cpp {root}/src/prefill/exl3_dense_wiring.cpp "
                         f"{root}/src/prefill/exl3_dense_dispatch.cpp {root}/src/core/exl3_loader.cpp "
                         f"{root}/src/core/exl3_pack.cpp")
    subset_probe_cmd = (f"{g} -std=c++20 -O2 -Wall -Wextra -Werror -I{root}/include {subset_probe_srcs} "
                        f"-o {work}/bin/exl3_dense_lfm3_subset_probe")
    build_cmd = ["bash", "-c", f"set -euo pipefail; mkdir -p {work}/bin; " + "; ".join([host_cmd, dev_cmd, subset_probe_cmd] + neg_cmds)]
    py = str(root / "tools/exl3_dense_mlp_fullpath_phase.py")
    phase_common = ["--root", str(root), "--build-dir", f"{work}/bin", "--gate-out", gate_out]
    cmds = {
        "build": build_cmd,
        "host-parity": [sys.executable, py, "--phase", "host-parity"] + phase_common,
        "device-tiny": [sys.executable, py, "--phase", "device-tiny"] + phase_common,
        "subset": [sys.executable, py, "--phase", "subset"] + phase_common + ["--pack", pack],
        "gate": [sys.executable, py, "--phase", "gate"] + phase_common,
    }
    return {"gate": GATE, "root": str(root), "work": str(work), "gate_out": gate_out, "hipcc": h, "gxx": g,
            "pack": pack, "planted": PLANTED, "runtime": RUNTIME, "commands": cmds}

def run_prevalidate(root, work, gate_out, hipcc, gxx, pack, aborter):
    plan = build_plan(root, work, gate_out, hipcc, gxx, pack)
    rc = run_wrapped("build", "build", 1200, plan["commands"]["build"], gate_out, aborter)
    g_ok, _ = validate_gpu_receipt(gate_out, "build")
    if rc != 0 or not g_ok:
        print("prevalidate: build failed"); return None
    rc = run_wrapped("host-parity", "bench", 600, plan["commands"]["host-parity"], gate_out, aborter)
    g_ok, _ = validate_gpu_receipt(gate_out, "host-parity")
    hp = load_json(pathlib.Path(gate_out) / "host_phase.json") or {}
    if rc != 0 or not g_ok or hp.get("ok") is not True:
        print("prevalidate: host-parity failed"); return None
    # device tiny compile/run (PREREG §3): tiny device gate required before admission
    rc = run_wrapped("device-tiny", "bench", 600, plan["commands"]["device-tiny"], gate_out, aborter)
    g_ok, _ = validate_gpu_receipt(gate_out, "device-tiny")
    dv = load_json(pathlib.Path(gate_out) / "device_phase.json") or {}
    if rc != 0 or not g_ok or dv.get("ok") is not True:
        print("prevalidate: device-tiny failed"); return None
    # PREREG §3 unit tests (host driver + lfm3 subset tests, zero skips) and prep synthetic validator checks
    ut = subprocess.run([sys.executable, "-m", "unittest", str(root / "tools/test_exl3_dense_mlp_fullpath.py"),
                         str(root / "tools/test_exl3_dense_lfm3_subset.py")], capture_output=True, text=True)
    ut_ok = ut.returncode == 0 and "skipped" not in (ut.stdout + ut.stderr).lower()
    pvprep = subprocess.run([sys.executable, str(root / "tools/exl3_dense_mlp_fullpath.py"), "--phase", "prevalidate"],
                            capture_output=True, text=True)
    prep_ok = pvprep.returncode == 0
    sw = subprocess.run([sys.executable, str(root / "tools/check_switches.py"), str(root)], capture_output=True, text=True)
    dc = subprocess.run([sys.executable, str(root / "tools/check_doc_citations.py"), str(root)], capture_output=True, text=True)
    ok = ut_ok and prep_ok and sw.returncode == 0 and "852" in sw.stdout and dc.returncode == 0
    rec = {"kind": "exl3-dense-mlp-fullpath-prevalidation", "ok": bool(ok),
           "compile_mode": "full_compile", "admission_ready": bool(ok),
           "script_sha256": sha256_file(pathlib.Path(__file__)),
           "checks": ["build", "host-parity", "device-tiny", "unittest-driver+subset", "synthetic-roundtrip",
                      "switches 852", "doc citations"],
           "unit_tests_ok": ut_ok, "synthetic_roundtrip_ok": prep_ok,
           "switches_ok": bool(sw.returncode == 0 and "852" in sw.stdout),
           "doc_citations_ok": dc.returncode == 0, "utc": now_z()}
    p = pathlib.Path(gate_out) / "prevalidation_receipt.json"
    p.write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n")
    print(f"prevalidate receipt={p} ok={ok}")
    return p if ok else None

def assemble_gate_receipt(gate_out, root, prevalidation_path):
    hp = load_json(pathlib.Path(gate_out) / "host_phase.json") or {}
    dv = load_json(pathlib.Path(gate_out) / "device_phase.json") or {}
    sb = load_json(pathlib.Path(gate_out) / "subset_phase.json") or {}
    if not prevalidation_path:
        candidate = pathlib.Path(gate_out) / "prevalidation_receipt.json"
        prevalidation_path = str(candidate) if candidate.is_file() else ""
    pv = load_json(prevalidation_path) if prevalidation_path else None
    gg = load_json(pathlib.Path(gate_out) / f"{GATE}--gate.json") or {}
    # switches/doc citations
    ps = subprocess.run([sys.executable, str(root / "tools/check_switches.py"), str(root)], capture_output=True, text=True)
    pd = subprocess.run([sys.executable, str(root / "tools/check_doc_citations.py"), str(root)], capture_output=True, text=True)
    import re
    m = re.search(r"(\d+) registered switches == (\d+)", ps.stdout or "")
    reg = int(m.group(1)) if m else 0
    ceil_m = re.search(r"ceiling (\d+)", ps.stdout or "")
    ceil = int(ceil_m.group(1)) if ceil_m else 0
    rec = {
        "ok": bool(hp.get("ok") and (dv.get("device") or {}).get("ok") and sb.get("ok")),
        "gate": GATE,
        "host_parity": hp.get("host_parity"),
        "non_exl3_bit_identical": hp.get("non_exl3_bit_identical"),
        "fail_closed_negctls": hp.get("fail_closed_negctls"),
        "device": dv.get("device"),
        "real_lfm3_subset": sb,
        "switches": {"pass": ps.returncode == 0 and reg == 852 and ceil == 852, "registered": reg, "ceiling": ceil},
        "doc_citations": {"pass": pd.returncode == 0},
        "prevalidation": {k: (pv or {}).get(k) for k in ("ok", "admission_ready", "compile_mode", "script_sha256")},
        "gpu_gate_receipt": gg,
        "outer_gpu_gate_receipt": f"{GATE}--driver-all.json",
        "utc": now_z(),
    }
    # validate with prep frozen validator when available
    try:
        sys.path.insert(0, str(root / "tools"))
        import exl3_dense_mlp_fullpath as V
        ok, errs = V.validate_gate_receipt_obj(rec)
        rec["ok"] = bool(rec["ok"] and ok)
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
    ap.add_argument("--stage", choices=["all", "tiny"], default="all")
    ap.add_argument("--work", default="")
    ap.add_argument("--gate-out", default=os.path.expanduser("~/scratch/house/node2-gpu-gates"))
    ap.add_argument("--pack", default="/home/ctmar/scratch/unbiased-halo/5d640a-path-a-prep/node2-gate/lfm3_q4.exl3pack")
    ap.add_argument("--prevalidation-receipt", default="")
    ap.add_argument("--prevalidate", action="store_true")
    ap.add_argument("--rocm", default="")
    ap.add_argument("--psi-abort", type=float, default=5.0)
    ap.add_argument("--mem-abort-gib", type=float, default=2.0)
    ap.add_argument("--keep-work", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    root = ROOT; work = a.work or f"/tmp/exl3_dense_mlp_fullpath_{os.getpid()}"
    gate_out = os.path.abspath(os.path.expanduser(a.gate_out))
    rocm = a.rocm or os.environ.get("ROCM_PATH") or os.path.expanduser("~/rocm/install")
    hipcc = os.environ.get("HIPCC") or next((str(pathlib.Path(rocm) / x) for x in ("bin/hipcc", "hipcc")
                                            if (pathlib.Path(rocm) / x).is_file()), shutil.which("hipcc"))
    gxx = os.environ.get("CXX") or shutil.which("g++")
    phases = ["build", "host-parity", "device-tiny", "gate"] if a.stage == "tiny" else \
             ["build", "host-parity", "device-tiny", "subset", "gate"]
    plan = build_plan(root, pathlib.Path(work), gate_out, hipcc, gxx, a.pack)
    plan["stages"] = phases
    plan["host_is_node2"] = host_is_node2()
    if a.dry_run:
        print(json.dumps(plan, indent=1)); return 0
    if not host_is_node2():
        print("REFUSE: must run ON node2 (use --dry-run from node3)", file=sys.stderr); return 2
    if not a.window_ack or a.window_ack.upper() in ("HOLD", "NONE"):
        print("REFUSE: --window-ack <GO-id> required", file=sys.stderr); return 2
    if not gxx or not hipcc:
        print("REFUSE: g++/hipcc not found", file=sys.stderr); return 2
    psi0, mem0 = read_psi(), read_mem()
    if (psi0 is not None and psi0 > a.psi_abort) or (mem0 is not None and mem0 < a.mem_abort_gib):
        print("ABORT preflight PSI/mem", file=sys.stderr); return 3
    os.makedirs(gate_out, exist_ok=True); os.makedirs(work, exist_ok=True)
    aborter = Aborter(a.psi_abort, a.mem_abort_gib); aborter.start()
    try:
        if a.prevalidate:
            p = run_prevalidate(root, pathlib.Path(work), gate_out, hipcc, gxx, a.pack, aborter)
            return 0 if p else 1
        modes = {"build": ("build", 1200), "host-parity": ("bench", 600), "device-tiny": ("bench", 600),
                 "subset": ("script", 1500), "gate": ("script", 300)}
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
        if not a.keep_work: shutil.rmtree(work, ignore_errors=True)

if __name__ == "__main__":
    sys.exit(main())
