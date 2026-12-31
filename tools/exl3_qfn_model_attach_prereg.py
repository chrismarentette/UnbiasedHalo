#!/usr/bin/env python3
"""Node2 one-command scripted PREREG driver for card a2b5a8 (exl3-qfn-expert-mixed-attach).

Frozen one-command pass (NO real weights, NO downloads): fixture -> build -> host-parity -> parity
(dense subset + expert seam independent numpy parity) -> device-tiny -> gate.
Each phase is wrapped by node2-run.py + gpu_gate.py --gate exl3-qfn-model-attach --phase <phase>; outer wrapper
uses `driver-all`; the inner `gate` gpu_gate receipt is validated as `gpu_gate_receipt` in the aggregate receipt
`exl3-qfn-model-attach-gate-receipt.json`.  `--prevalidate` emits the full_compile prevalidation receipt (binding
frozen PREREG to the node3 compile-only hipcc receipt + live source identity + compiled binary hashes).
"""
from __future__ import annotations
import argparse, hashlib, json, os, pathlib, re, shlex, shutil, signal, socket, subprocess, sys, threading, time

ROOT = pathlib.Path(__file__).resolve().parent.parent
GATE = "exl3-qfn-model-attach"
PLANTED = [
    "STRATA_NEGCTL_EXL3_QFN_ATTACH_ALLOW_NON_QFN",
    "STRATA_NEGCTL_EXL3_QFN_ATTACH_SKIP_LAYER_TYPES",
    "STRATA_NEGCTL_EXL3_QFN_ATTACH_SKIP_SCHEDULED",
    "STRATA_NEGCTL_EXL3_QFN_ATTACH_SKIP_EXPERT_HOST",
    "STRATA_NEGCTL_EXL3_QFN_ATTACH_ALLOW_MIXED_PEER",
    "STRATA_NEGCTL_EXL3_QFN_ATTACH_SKIP_EXPERT_LAYOUT_REQUIRE",
    "STRATA_NEGCTL_EXL3_QFN_ATTACH_IGNORE_SCHEDULED_CAP",
]
RUNTIME = [
    "missing_pack", "truncated_pack", "malformed_config_json", "non_qwen4exp_config",
    "missing_config_key", "layer_types_invalid", "invalid_geometry_non128", "missing_tokenizer",
    "missing_expert_layout", "partial_expert_layout", "bad_expert_layout", "mixed_layout",
    "short_scheduled_blob", "missing_descriptor", "mixed_peer_profile_peer",
    "mixed_peer_profile_uniform_cache", "scheduled_bounds_cap",
]
SCRATCH = pathlib.Path(os.path.expanduser("~/scratch/unbiased-halo/a2b5a8-qfn-expert-mixed-attach"))
TOOL_REL = "tools/exl3_qfn_model_attach.py"
HOST_TEST_REL = "tests/prefill/exl3_qfn_model_attach_test.cpp"
PROBE_CPP_REL = "tools/exl3_qfn_model_attach_probe.cpp"
PROBE_CU_REL = "tools/exl3_qfn_model_attach_device_probe.cu"
PREREG_REL = "docs/EXL3_QFN_MODEL_ATTACH_PREREG.md"
BASELINE_FILES = [
    "include/strata/prefill/exl3_qfn_model_attach.hpp",
    "src/prefill/exl3_qfn_model_attach.cpp",
    "include/strata/prefill/prefill.hpp",
    "src/prefill/prefill.cpp",
    "tests/prefill/exl3_qfn_model_attach_test.cpp",
    "tools/exl3_qfn_model_attach_probe.cpp",
    "tools/exl3_qfn_model_attach_device_probe.cu",
    "tools/exl3_qfn_model_attach.py",
    "tools/exl3_qfn_model_attach_prereg.py",
    "tools/exl3_qfn_model_attach_prevalidate.py",
    "tools/exl3_qfn_model_attach_phase.py",
    "tools/test_exl3_qfn_model_attach.py",
    "CMakeLists.txt",
]
EXPECTED_BINARIES = (
    ["exl3_qfn_model_attach_test", "exl3_qfn_model_attach_probe", "exl3_qfn_model_attach_device_probe"]
    + [f"neg_{m}" for m in PLANTED]
)
PARALLEL_BUILD_PY = """
import concurrent.futures, os, shlex, subprocess, sys
bindir = sys.argv[1]; cmds = sys.argv[2:]
os.makedirs(bindir, exist_ok=True)
def run_one(cmd):
    try:
        p = subprocess.run(shlex.split(cmd), capture_output=True, text=True)
        return cmd, p.returncode, p.stdout, p.stderr
    except Exception as e:
        return cmd, 127, "", str(e)
rc = 0
try:
    jobs = max(1, int(os.environ.get("BUILD_JOBS", "4")))
except ValueError:
    jobs = 4
with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as ex:
    futs = [ex.submit(run_one, c) for c in cmds]
    for f in concurrent.futures.as_completed(futs):
        cmd, r, out, err = f.result()
        if r != 0:
            rc = 1
            sys.stderr.write("BUILD FAIL rc=%d: %s\\n%s%s\\n" % (r, cmd, out, err))
print("parallel build: jobs=%d compiles=%d rc=%d" % (jobs, len(cmds), rc), flush=True)
sys.exit(rc)
"""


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


def run_wrapped(phase, mode, timeout, inner, gate_out, aborter):
    nr = os.path.expanduser("~/house/jigs/node2-run.py")
    gg = os.path.expanduser("~/house/jigs/gpu_gate.py")
    cmd = [sys.executable, nr, "--mode", mode, "--max-jobs", "4", "--timeout", str(timeout), "--",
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


def find_hipcc():
    env = os.environ.get("HIPCC")
    if env and os.path.isfile(env):
        return env
    for cand in ("/home/ctmar/rocm/install/bin/hipcc",
                 "/home/ctmar/scratch/house/node3-rocm-devkit/install/bin/hipcc"):
        if os.path.isfile(cand):
            return cand
    return shutil.which("hipcc") or "hipcc"


def build_plan(root, work, gate_out, gxx, hipcc, pack):
    g = gxx or "g++"; h = hipcc or find_hipcc()
    core_srcs = (f"{root}/src/prefill/exl3_qfn_model_attach.cpp "
                 f"{root}/src/prefill/exl3_dense_loader_host.cpp {root}/src/prefill/exl3_dense_wiring.cpp "
                 f"{root}/src/prefill/exl3_dense_dispatch.cpp {root}/src/prefill/exl3_dense_callsite.cpp "
                 f"{root}/src/prefill/exl3_prefill_wiring.cpp {root}/src/prefill/exl3_integration.cpp "
                 f"{root}/src/prefill/exl3_prompt.cpp {root}/src/core/exl3_loader.cpp {root}/src/core/exl3_pack.cpp")
    host_cmd = (f"{g} -std=c++20 -O2 -Wall -Wextra -Werror -Wno-unknown-pragmas -I{root}/include "
                f"-I{root}/tests/prefill {root}/{HOST_TEST_REL} {core_srcs} "
                f"-o {work}/bin/exl3_qfn_model_attach_test")
    neg_cmds = [f"{g} -std=c++20 -O2 -Wall -Wextra -Werror -Wno-unknown-pragmas -D{m} -I{root}/include "
                f"-I{root}/tests/prefill {root}/{HOST_TEST_REL} {core_srcs} -o {work}/bin/neg_{m}"
                for m in PLANTED]
    probe_cmd = (f"{g} -std=c++20 -O2 -Wall -Wextra -Werror -Wno-unknown-pragmas -I{root}/include "
                 f"{root}/{PROBE_CPP_REL} {core_srcs} -o {work}/bin/exl3_qfn_model_attach_probe")
    dev_srcs = (f"{root}/{PROBE_CU_REL} {root}/src/kernels/exl3_dense_dequant_f16.cu "
                f"{root}/src/kernels/exl3_wave32.cu {core_srcs}")
    dev_cmd = (f"{h} --offload-arch=gfx1151 -O3 -std=c++20 -ffp-contract=off -Wno-unknown-pragmas "
               f"-I{root}/include -I{root}/include/strata/hip_compat {dev_srcs} "
               f"-o {work}/bin/exl3_qfn_model_attach_device_probe")
    build_cmd = [sys.executable, "-c", PARALLEL_BUILD_PY, f"{work}/bin"] + [host_cmd, probe_cmd, dev_cmd] + neg_cmds
    py = str(root / "tools/exl3_qfn_model_attach_phase.py")
    phase_common = ["--root", str(root), "--build-dir", f"{work}/bin", "--gate-out", gate_out]
    cmds = {
        "build": build_cmd,
        "host-parity": [sys.executable, py, "--phase", "host-parity"] + phase_common,
        "parity": [sys.executable, py, "--phase", "parity"] + phase_common + ["--pack", pack],
        "device-tiny": [sys.executable, py, "--phase", "device-tiny"] + phase_common + ["--pack", pack],
        "gate": [sys.executable, py, "--phase", "gate"] + phase_common,
    }
    return {"gate": GATE, "root": str(root), "work": str(work), "gate_out": gate_out, "gxx": g, "hipcc": h,
            "pack": pack, "planted": PLANTED, "runtime": RUNTIME, "compile_jobs": len(neg_cmds) + 3,
            "commands": cmds}


def ensure_fixture(root, work):
    sys.path.insert(0, str(root / "tools"))
    import exl3_qfn_model_attach as A
    pack = pathlib.Path(work) / "qfn_attach_fixture.exl3pack"
    info = A.make_qfn_attach_fixture(pack)
    return pack, info


def collect_prevalidation_block(root, gate_out, work, aborter):
    sys.path.insert(0, str(root / "tools"))
    import exl3_qfn_model_attach as V
    host_phase = load_json(pathlib.Path(gate_out) / "host_phase.json") or {}
    parity_phase = load_json(pathlib.Path(gate_out) / "parity_phase.json") or {}
    device_phase = load_json(pathlib.Path(gate_out) / "device_phase.json") or {}
    ut = subprocess.run([sys.executable, "-m", "unittest", str(root / "tools/test_exl3_qfn_model_attach.py")],
                        cwd=str(root), capture_output=True, text=True)
    ut_ok = ut.returncode == 0 and "skipped" not in (ut.stdout + ut.stderr).lower()
    pvprep = subprocess.run([sys.executable, str(root / TOOL_REL), "--phase", "prevalidate"],
                            cwd=str(root), capture_output=True, text=True)
    prep_ok = pvprep.returncode == 0
    sw = subprocess.run([sys.executable, str(root / "tools/check_switches.py"), str(root)],
                        cwd=str(root), capture_output=True, text=True)
    dc = subprocess.run([sys.executable, str(root / "tools/check_doc_citations.py"), str(root)],
                        cwd=str(root), capture_output=True, text=True)
    tool_sha = sha256_file(root / TOOL_REL)
    probe_cu_sha = sha256_file(root / PROBE_CU_REL)
    house_prev = pathlib.Path(os.path.expanduser("~/house/receipts/prevalidation"))
    node3_rec = {}
    for cand in (SCRATCH / "prevalidation" / f"{tool_sha}.json", house_prev / f"{tool_sha}.json"):
        r = load_json(cand)
        if isinstance(r, dict) and isinstance(r.get("hipcc_compile_only"), dict):
            node3_rec = r
            break
    hipcc_block = node3_rec.get("hipcc_compile_only") if isinstance(node3_rec, dict) else None
    if not isinstance(hipcc_block, dict):
        for cand in (SCRATCH / "prevalidation" / f"hipcc_compile_only_{probe_cu_sha}.json",
                     house_prev / f"hipcc_compile_only_{probe_cu_sha}.json"):
            h = load_json(cand)
            if isinstance(h, dict) and isinstance(h.get("probes"), list) and h["probes"]:
                p0 = h["probes"][0] if isinstance(h["probes"][0], dict) else {}
                hipcc_block = {"ok": h.get("ok"), "probe_sha256": p0.get("sha256"),
                               "kit": h.get("kit"), "offload_arch": h.get("offload_arch"),
                               "mode": h.get("mode"), "hipcc_version": h.get("hipcc_version"),
                               "hipcc": h.get("hipcc"), "json_path": str(cand),
                               "json_sha256": sha256_file(cand)}
                break
    hipcc_ok = bool(isinstance(hipcc_block, dict) and hipcc_block.get("ok") is True and
                    hipcc_block.get("probe_sha256") == probe_cu_sha and
                    hipcc_block.get("offload_arch") == "gfx1151" and
                    hipcc_block.get("mode") == "compile_only_fsyntax_only" and
                    bool(hipcc_block.get("kit")))
    setup_ok = bool(
        isinstance(host_phase.get("setup_s"), (int, float)) and host_phase.get("setup_s") > 0 and
        isinstance(host_phase.get("threads"), int) and host_phase.get("threads") >= 1 and
        isinstance(parity_phase.get("probe", {}).get("setup_s"), (int, float)) and
        parity_phase.get("probe", {}).get("setup_s") > 0 and
        isinstance(parity_phase.get("probe", {}).get("threads"), int) and
        parity_phase.get("probe", {}).get("threads") >= 1 and
        isinstance(device_phase.get("setup_s"), (int, float)) and device_phase.get("setup_s") > 0 and
        isinstance(device_phase.get("threads"), int) and device_phase.get("threads") >= 1)
    ok = bool(host_phase.get("ok") is True and parity_phase.get("ok") is True and
              device_phase.get("ok") is True and ut_ok and prep_ok and hipcc_ok and setup_ok and
              sw.returncode == 0 and "852" in sw.stdout and dc.returncode == 0)
    bins = {}
    for b in EXPECTED_BINARIES:
        p = pathlib.Path(work) / "bin" / b
        bins[b] = sha256_file(p) if p.is_file() else None
    source_identity = {rel: sha256_file(root / rel) for rel in BASELINE_FILES}
    rec = {
        "kind": "exl3-qfn-model-attach-prevalidation", "ok": ok,
        "compile_mode": "full_compile", "admission_ready": ok,
        "script_sha256": sha256_file(root / "tools/exl3_qfn_model_attach_prereg.py"),
        "prereg_sha256": sha256_file(root / PREREG_REL),
        "source_identity": source_identity,
        "binaries": bins,
        "hipcc_compile_only": hipcc_block,
        "hipcc_compile_only_ok": hipcc_ok,
        "scripts": {k: {"path": str(root / rel), "sha256": sha256_file(root / rel)}
                    for k, rel in (("driver", "tools/exl3_qfn_model_attach_prereg.py"),
                                   ("phase", "tools/exl3_qfn_model_attach_phase.py"),
                                   ("tool", TOOL_REL),
                                   ("prevalidate", "tools/exl3_qfn_model_attach_prevalidate.py"),
                                   ("probe_cpp", PROBE_CPP_REL), ("probe_cu", PROBE_CU_REL),
                                   ("test", "tools/test_exl3_qfn_model_attach.py"))},
        "host_setup_s": host_phase.get("setup_s"), "host_threads": host_phase.get("threads"),
        "probe_setup_s": parity_phase.get("probe", {}).get("setup_s"),
        "probe_threads": parity_phase.get("probe", {}).get("threads"),
        "device_setup_s": device_phase.get("setup_s"), "device_threads": device_phase.get("threads"),
        "parallel_setup_ok": setup_ok,
        "checks": ["build (host attach test + probe cpp + 7 planted negctls + device .cu hipcc) parallel",
                   "host-parity (dense+expert host parity, mixed peer/profile guards, runtime negctls, planted rc1)",
                   "parity (synthetic QFN fixture dense subset + expert seam independent numpy parity)",
                   "device-tiny (gfx1151 tiny dense+expert device parity, dequant-once, repeat bitwise, negctls)",
                   "node3 compile-only hipcc pass recorded (hipcc_compile_only ok, probe sha bound, kit/arch/mode)",
                   "unittest", "prep-validator", "switches 852", "doc citations"],
        "unit_tests_ok": ut_ok, "prep_validator_ok": prep_ok,
        "switches_ok": bool(sw.returncode == 0 and "852" in sw.stdout),
        "doc_citations_ok": dc.returncode == 0,
        "utc": now_z(),
    }
    p = pathlib.Path(gate_out) / "prevalidation_receipt.json"
    p.write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n")
    print(f"prevalidate receipt={p} ok={ok}")
    return p if ok else None


def run_prevalidate(root, work, gate_out, gxx, hipcc, pack, aborter):
    plan = build_plan(root, work, gate_out, gxx, hipcc, pack)
    rc = run_wrapped("build", "build", 1200, plan["commands"]["build"], gate_out, aborter)
    g_ok, _ = validate_gpu_receipt(gate_out, "build")
    if rc != 0 or not g_ok:
        print("prevalidate: build failed")
        return None
    for ph, to in (("host-parity", 600), ("parity", 900), ("device-tiny", 600)):
        rc = run_wrapped(ph, "script", to, plan["commands"][ph], gate_out, aborter)
        g_ok, _ = validate_gpu_receipt(gate_out, ph)
        if rc != 0 or not g_ok or aborter.aborted:
            print(f"prevalidate: {ph} failed rc={rc} {aborter.aborted}")
            return None
    return collect_prevalidation_block(root, gate_out, work, aborter)


def assemble_gate_receipt(gate_out, root, work, prevalidation_path):
    host_phase = load_json(pathlib.Path(gate_out) / "host_phase.json") or {}
    parity_phase = load_json(pathlib.Path(gate_out) / "parity_phase.json") or {}
    device_phase = load_json(pathlib.Path(gate_out) / "device_phase.json") or {}
    if not prevalidation_path:
        cand = pathlib.Path(gate_out) / "prevalidation_receipt.json"
        prevalidation_path = str(cand) if cand.is_file() else ""
    pv = load_json(prevalidation_path) if prevalidation_path else None
    gg = load_json(pathlib.Path(gate_out) / f"{GATE}--gate.json") or {}
    sys.path.insert(0, str(root / "tools"))
    import exl3_qfn_model_attach as V
    # deterministic fixture re-check (two independent builds of the synthetic pack).
    f1 = pathlib.Path(gate_out) / "verify_fixture_1.exl3pack"
    f2 = pathlib.Path(gate_out) / "verify_fixture_2.exl3pack"
    i1 = V.make_qfn_attach_fixture(f1)
    i2 = V.make_qfn_attach_fixture(f2)
    deterministic = (i1["sha256"] == i2["sha256"] and f1.read_bytes() == f2.read_bytes() and
                     i1["sha256"] == parity_phase.get("pack_sha256"))
    ps = subprocess.run([sys.executable, str(root / "tools/check_switches.py"), str(root)],
                        cwd=str(root), capture_output=True, text=True)
    pd = subprocess.run([sys.executable, str(root / "tools/check_doc_citations.py"), str(root)],
                        cwd=str(root), capture_output=True, text=True)
    m = re.search(r"(\d+) registered switches == (\d+)", ps.stdout or "")
    reg = int(m.group(1)) if m else 0
    ceil_m = re.search(r"ceiling (\d+)", ps.stdout or "")
    ceil = int(ceil_m.group(1)) if ceil_m else 0
    hp_neg = host_phase.get("fail_closed_negctls") or {}
    runtime = hp_neg.get("runtime") or []
    planted = hp_neg.get("planted") or []
    probe = parity_phase.get("probe") or {}
    ps_setup = {
        "ok": bool(isinstance(probe.get("setup_s"), (int, float)) and probe.get("setup_s") > 0 and
                   isinstance(probe.get("threads"), int) and probe.get("threads") >= 1 and
                   isinstance(host_phase.get("setup_s"), (int, float)) and host_phase.get("setup_s") > 0 and
                   isinstance(device_phase.get("setup_s"), (int, float)) and device_phase.get("setup_s") > 0),
        "setup_s": probe.get("setup_s"), "threads": probe.get("threads"),
        "host_setup_s": host_phase.get("setup_s"), "host_threads": host_phase.get("threads"),
        "device_setup_s": device_phase.get("setup_s"), "device_threads": device_phase.get("threads"),
    }
    mc = dict(parity_phase.get("model_config") or {})
    mc.update({"selected_layers": [0, 1], "selected_matrices": 10})
    rec = {
        "ok": bool(host_phase.get("ok") is True and parity_phase.get("ok") is True and
                   device_phase.get("ok") is True and probe.get("ok") is True),
        "gate": GATE,
        "pack_sha256": parity_phase.get("pack_sha256"),
        "fixture": {"sha256": i1["sha256"], "bytes": i1["bytes"], "deterministic": bool(deterministic),
                    "family": "qwen4exp", "no_real_weights": True},
        "model_config": mc,
        "host_parity": parity_phase.get("host_parity") or {},
        "expert_parity": parity_phase.get("expert_parity") or {},
        "device_tiny": device_phase.get("device_tiny") or {},
        "mixed_family_guards": host_phase.get("mixed_family_guards") or {},
        "probe": probe,
        "dense_rows": parity_phase.get("rows") or [],
        "expert_rows": parity_phase.get("expert_rows") or [],
        "non_exl3_bit_identical": bool(host_phase.get("non_exl3_bit_identical") is True),
        "parallel_setup": ps_setup,
        "fail_closed_negctls": {
            "ok": bool(runtime and all(isinstance(x, dict) and x.get("ok") is True for x in runtime) and
                       planted and all(isinstance(x, dict) and x.get("ok") is True and x.get("rc") == 1
                                       for x in planted)),
            "all_rc1": bool(planted and all(isinstance(x, dict) and x.get("rc") == 1 and x.get("ok") is True
                                            for x in planted)),
            "runtime": runtime,
            "planted": planted,
        },
        "switches": {"pass": ps.returncode == 0 and reg == 852 and ceil == 852,
                     "registered": reg, "ceiling": ceil},
        "doc_citations": {"pass": pd.returncode == 0},
        "prevalidation": {k: (pv or {}).get(k) for k in
                          ("ok", "admission_ready", "compile_mode", "script_sha256", "prereg_sha256",
                           "source_identity", "binaries", "hipcc_compile_only")},
        "gpu_gate_receipt": gg,
        "outer_gpu_gate_receipt": f"{GATE}--driver-all.json",
        "utc": now_z(),
    }
    try:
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
    ap.add_argument("--stage", choices=["all", "host"], default="all")
    ap.add_argument("--work", default="")
    ap.add_argument("--gate-out", default=os.path.expanduser("~/scratch/house/node2-gpu-gates"))
    ap.add_argument("--prevalidation-receipt", default="")
    ap.add_argument("--prevalidate", action="store_true")
    ap.add_argument("--psi-abort", type=float, default=5.0)
    ap.add_argument("--mem-abort-gib", type=float, default=2.0)
    ap.add_argument("--keep-work", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    root = ROOT
    work = a.work or f"/tmp/exl3_qfn_model_attach_{os.getpid()}"
    gate_out = os.path.abspath(os.path.expanduser(a.gate_out))
    gxx = os.environ.get("CXX") or shutil.which("g++")
    hipcc = find_hipcc()
    pack = str(pathlib.Path(work) / "qfn_attach_fixture.exl3pack")
    phases = ["build", "host-parity", "parity", "device-tiny", "gate"]
    plan = build_plan(root, pathlib.Path(work), gate_out, gxx, hipcc, pack)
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
    if not gxx:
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
        ensure_fixture(root, work)
        if a.prevalidate:
            p = run_prevalidate(root, pathlib.Path(work), gate_out, gxx, hipcc, pack, aborter)
            return 0 if p else 1
        modes = {"build": ("build", 1200), "host-parity": ("script", 600), "parity": ("script", 900),
                 "device-tiny": ("script", 600), "gate": ("script", 300)}
        for ph in phases:
            mode, to = modes[ph]
            rc = run_wrapped(ph, mode, to, plan["commands"][ph], gate_out, aborter)
            gok, gmsg = validate_gpu_receipt(gate_out, ph)
            if rc != 0 or not gok or aborter.aborted:
                print(f"[{GATE}] phase={ph} FAILED rc={rc} {gmsg} {aborter.aborted}", flush=True)
                return 1
        out, ok = assemble_gate_receipt(gate_out, root, work, a.prevalidation_receipt)
        return 0 if ok else 1
    finally:
        aborter.finish()
        if not a.keep_work:
            shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
