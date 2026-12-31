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

def build_settings():
    """BUILD phase settings: parallel compile pool (BUILD_JOBS) + node2-run flags (max_jobs capped at its hard 12).

    Plan JSON sets BUILD_JOBS=30 (full-width compile pool), BUILD_MAX_JOBS=12 (node2-run flag ceiling),
    BUILD_ALLOW_LOADED=1 and BUILD_MIN_AVAIL_GIB unset for MODE BUILD.  Non-BUILD phases keep serial safety
    (max-jobs 4, loaded refused, min-avail 16 GiB).
    """
    try:
        jobs = int(os.environ.get("BUILD_JOBS", "4"))
    except ValueError:
        jobs = 4
    jobs = max(1, jobs)
    try:
        max_jobs = int(os.environ.get("BUILD_MAX_JOBS", str(min(jobs, 12))))
    except ValueError:
        max_jobs = min(jobs, 12)
    max_jobs = max(1, min(max_jobs, 12))  # node2-run hard cap is 12; fail-safe clamp
    allow_loaded = os.environ.get("BUILD_ALLOW_LOADED", "0").strip().lower() in ("1", "true", "yes")
    min_avail = os.environ.get("BUILD_MIN_AVAIL_GIB", "").strip()
    try:
        # MODE BUILD: no high min-avail clamp (node2-run default is 16 GiB); 0.5 GiB is its lowest valid floor.
        min_avail_gib = float(min_avail) if min_avail else 0.5
    except ValueError:
        min_avail_gib = 0.5
    return {"jobs": jobs, "max_jobs": max_jobs, "allow_loaded": allow_loaded, "min_avail_gib": min_avail_gib}


def run_wrapped(phase, mode, timeout, inner, gate_out, aborter, max_jobs=4, allow_loaded=False, min_avail_gib=16.0):
    nr = os.path.expanduser("~/house/jigs/node2-run.py")
    gg = os.path.expanduser("~/house/jigs/gpu_gate.py")
    cmd = [sys.executable, nr, "--mode", mode, "--max-jobs", str(max_jobs), "--timeout", str(timeout)]
    if allow_loaded:
        cmd += ["--allow-loaded"]
    if min_avail_gib is not None:
        cmd += ["--min-avail-gib", str(min_avail_gib)]
    cmd += ["--", sys.executable, gg, "--gate", GATE, "--phase", phase, "--out", gate_out, "--"] + list(inner)
    print(f"[{GATE}] phase={phase} mode={mode} max_jobs={max_jobs} allow_loaded={allow_loaded} "
          f"min_avail_gib={min_avail_gib}: {' '.join(cmd)}", flush=True)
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

# Parallel compile pool: honors BUILD_JOBS (plan sets 30; default 4). Invoked as a direct python3 command
# (mode BUILD node2-run rejects bash -c shell wrappers). Never serializes compiles on one core.
PARALLEL_BUILD_PY = r"""
import concurrent.futures, os, shlex, subprocess, sys
bindir = sys.argv[1]
cmds = sys.argv[2:]
try:
    jobs = max(1, int(os.environ.get("BUILD_JOBS", "4")))
except ValueError:
    jobs = 4
os.makedirs(bindir, exist_ok=True)
def run_one(cmd):
    try:
        p = subprocess.run(shlex.split(cmd), capture_output=True, text=True)
        return cmd, p.returncode, p.stdout, p.stderr
    except Exception as e:
        return cmd, 127, "", str(e)
rc = 0
with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as ex:
    futs = [ex.submit(run_one, c) for c in cmds]
    for f in concurrent.futures.as_completed(futs):
        cmd, r, out, err = f.result()
        if r != 0:
            rc = 1
            sys.stderr.write("BUILD FAIL rc=%d: %s\n%s%s\n" % (r, cmd, out, err))
print("parallel build: jobs=%d compiles=%d rc=%d" % (jobs, len(cmds), rc), flush=True)
sys.exit(rc)
"""


def build_plan(root, work, gate_out, hipcc, gxx, pack, build_jobs=None):
    g = gxx or "g++"; h = hipcc or "hipcc"
    bj = int(build_jobs) if build_jobs is not None else build_settings()["jobs"]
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
    compile_cmds = [host_cmd, dev_cmd, subset_probe_cmd] + neg_cmds
    build_cmd = [sys.executable, "-c", PARALLEL_BUILD_PY, f"{work}/bin"] + compile_cmds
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
            "pack": pack, "planted": PLANTED, "runtime": RUNTIME, "build_jobs": bj,
            "build_parallel": True, "compile_jobs": len(compile_cmds), "commands": cmds}

def run_prevalidate(root, work, gate_out, hipcc, gxx, pack, aborter):
    bs = build_settings()
    plan = build_plan(root, work, gate_out, hipcc, gxx, pack, build_jobs=bs["jobs"])
    rc = run_wrapped("build", "build", 1200, plan["commands"]["build"], gate_out, aborter,
                     max_jobs=bs["max_jobs"], allow_loaded=bs["allow_loaded"], min_avail_gib=bs["min_avail_gib"])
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
    # Bind frozen PREREG sha + all 22 §1 source rows + compiled binary shas fail-closed.
    sys.path.insert(0, str(root / "tools"))
    import exl3_dense_mlp_fullpath as V
    prereg_sha = sha256_file(root / "PREREG-node2.md")
    source_identity = V.compute_source_identity(pathlib.Path(root))
    prereg_map = V.parse_prereg_frozen_hashes(pathlib.Path(root) / "PREREG-node2.md")
    ident_ok, ident_errs = V.validate_baseline_hashes(prereg_map, source_identity)
    binaries = {}
    for bname in ["exl3_dense_mlp_fullpath_test", "exl3_dense_mlp_fullpath_gate", "exl3_dense_lfm3_subset_probe"] + \
                 [f"neg_{m}" for m in PLANTED]:
        bp = pathlib.Path(work) / "bin" / bname
        binaries[bname] = sha256_file(bp) if bp.is_file() else None
    bin_ok = all(isinstance(v, str) and len(v) == 64 for v in binaries.values())
    ok = ut_ok and prep_ok and sw.returncode == 0 and "852" in sw.stdout and dc.returncode == 0 and \
        ident_ok and bin_ok
    rec = {"kind": "exl3-dense-mlp-fullpath-prevalidation", "ok": bool(ok),
           "compile_mode": "full_compile", "admission_ready": bool(ok),
           "script_sha256": sha256_file(pathlib.Path(__file__)),
           "driver_sha256": sha256_file(pathlib.Path(__file__)),
           "prereg_sha256": prereg_sha, "source_identity": source_identity,
           "source_identity_ok": bool(ident_ok), "source_identity_errors": ident_errs,
           "binaries": binaries, "binaries_ok": bool(bin_ok),
           "build_jobs": bs["jobs"], "build_max_jobs": bs["max_jobs"],
           "build_allow_loaded": bs["allow_loaded"], "build_min_avail_gib": bs["min_avail_gib"],
           "checks": ["build", "host-parity", "device-tiny", "unittest-driver+subset", "synthetic-roundtrip",
                      "switches 852", "doc citations", "prereg+source identity (22 rows)", "compiled binaries sha256"],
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
        "prevalidation": {k: (pv or {}).get(k) for k in (
            "ok", "admission_ready", "compile_mode", "script_sha256", "driver_sha256", "prereg_sha256",
            "source_identity", "binaries", "build_jobs", "build_max_jobs", "build_allow_loaded",
            "build_min_avail_gib", "utc")},
        "gpu_gate_receipt": gg,
        "outer_gpu_gate_receipt": os.environ.get("BC7A5A_OUTER_RECEIPT", f"{GATE}--driver-all.json"),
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
    bs = build_settings()
    plan = build_plan(root, pathlib.Path(work), gate_out, hipcc, gxx, a.pack, build_jobs=bs["jobs"])
    plan["stages"] = phases
    plan["host_is_node2"] = host_is_node2()
    plan["node2_run_build_settings"] = bs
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
        bs = build_settings()
        modes = {"build": ("build", 1200), "host-parity": ("bench", 600), "device-tiny": ("bench", 600),
                 "subset": ("script", 1500), "gate": ("script", 300)}
        for ph in phases:
            mode, to = modes[ph]
            if ph == "build":
                rc = run_wrapped(ph, mode, to, plan["commands"][ph], gate_out, aborter,
                                 max_jobs=bs["max_jobs"], allow_loaded=bs["allow_loaded"],
                                 min_avail_gib=bs["min_avail_gib"])
            else:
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
