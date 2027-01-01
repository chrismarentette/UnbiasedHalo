#!/usr/bin/env python3
"""Node2 one-command scripted PREREG driver for card 021761 (exl3-expert-offload-decode-cache-prefetch-r87).

Frozen one-command pass (NO downloads): deterministic real-W1-blob QFN/qwen4exp canonical expert_layouts pack
built from the real on-hand W1 lfm3_q4.exl3pack EXL3 matrix blobs (byte-copied, no re-quantization; uniform K=4
mul1 layout) through the merged a2b5a8 canonical model attach/placement/uniform-layout guards; resident vs
staged/offloaded expert blob streaming clean MEASURE on gfx1151 with fixed prompt/decode steps; numeric parity
exact/cross-arm bitwise + rel<=0.02; dequant-once counters; fail-closed named runtime + 12 planted (rc=1) negctls
(+ probe) with S1 literal planted-macro rc1 smoke; switches 852; doc citations; driver-owned clean/exclusive
MEASURE isolation boundary with sustained >=20% GPU floor; load_s/decode/H2D bytes reported separately (decode-only perf).

Phases: fixture (deterministic real-W1-blob QFN pack) -> build (outside isolation: pinned-SDK hipcc gfx1151 probe
+ 12 planted negctls) -> parity (outside isolation: device vs host reference parity/counters/guards/runtime negctls)
-> planted (outside isolation: 12 planted binaries each rc=1) -> measure (driver-owned isolation enter/HUD-stop ->
measure -> exit/HUD-start; clean MEASURE) -> gate (aggregate receipt validated fail-closed).

`--prevalidate` emits a full_compile prevalidation receipt binding frozen PREREG + live source identity +
compiled binary hashes + node3 hipcc_compile_only/sdk_fields + parallel_setup.
"""
from __future__ import annotations
import argparse, hashlib, json, os, pathlib, re, shutil, signal, socket, subprocess, sys, threading, time

ROOT = pathlib.Path(__file__).resolve().parent.parent
HERE = ROOT / "tools"
GATE = "exl3-expert-offload-decode-cache-prefetch-r87"
GPU_FLOOR_PCT = 20.0
GPU_ACTIVE_RATIO_MIN = 0.5
OUTER_ROLE = "non_measured_outer_wrapper_build_plus_measure_not_floor_gated"
TEST_MODE_CONTAINERS = ["open-webui", "searxng", "embed-nomic", "kokoro-tts"]
TEST_MODE_UNITS = ["cookiegate.service", "localsearch-3.service", "gvfs-metadata.service"]
HUD_SERVICE = "house-dashboard.service"
NODE1_HOST = os.environ.get("NODE1_HOST", "node1")
SCRATCH = pathlib.Path(os.path.expanduser("~/scratch/unbiased-halo/021761-expert-offload-decode-cache-prefetch-r87"))
TOOL_REL = "tools/exl3_expert_offload_decode_cache_prefetch_r87.py"
PHASE_REL = "tools/exl3_expert_offload_decode_cache_prefetch_r87_phase.py"
PROBE_REL = "tools/exl3_expert_offload_decode_cache_prefetch_r87_probe.cu"
PREREG_REL = "docs/EXL3_EXPERT_OFFLOAD_DECODE_CACHE_PREFETCH_R87_PREREG.md"
TEST_REL = "tools/test_exl3_expert_offload_decode_cache_prefetch_r87.py"
PLANTED = [
    "STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_ALLOW_SHORT_STAGED_BLOB",
    "STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_SKIP_CROSS_ARM_PARITY",
    "STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_SKIP_REPEAT_BITWISE",
    "STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_SKIP_UNIFORM_GUARDS",
    "STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_SKIP_DEQUANT_ONCE",
    "STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_DECODE_CACHE_PREFETCH_R87_ALLOW_CACHE_OVERFLOW",
    "STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_DECODE_CACHE_PREFETCH_R87_SKIP_PREFETCH_HIT_ACCOUNTING",
    "STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_DECODE_CACHE_PREFETCH_R87_SKIP_ADAPTIVE_LOOKAHEAD",
    "STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_DECODE_CACHE_PREFETCH_R87_SKIP_ADAPTIVE_EPOCH_TUNING",
    "STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_DECODE_CACHE_PREFETCH_R87_SKIP_PHASE_AWARENESS",
    "STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_DECODE_CACHE_PREFETCH_R87_SKIP_DUAL_STREAM",
    "STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_DECODE_CACHE_PREFETCH_R87_SKIP_MULTI_STREAM",
]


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


def run_wrapped(phase, mode, timeout, inner, gate_out, aborter, max_jobs=4, extra_env=None):
    nr = os.path.expanduser("~/house/jigs/node2-run.py")
    gg = os.path.expanduser("~/house/jigs/gpu_gate.py")
    cmd = [sys.executable, nr, "--mode", mode, "--max-jobs", str(max_jobs), "--timeout", str(timeout), "--",
           sys.executable, gg, "--gate", GATE, "--phase", phase, "--out", gate_out,
           "--min-gpu-pct", str(GPU_FLOOR_PCT), "--low-util-mean", str(GPU_FLOOR_PCT), "--"] + list(inner)
    if mode == "build":
        cmd.insert(2, "--allow-loaded")
    print(f"[{GATE}] phase={phase} mode={mode}: {' '.join(cmd)}", flush=True)
    env = None
    if extra_env:
        env = dict(os.environ)
        env.update(extra_env)
    p = subprocess.Popen(cmd, start_new_session=True, env=env)
    aborter.proc = p
    rc = p.wait()
    aborter.proc = None
    return rc


def _run_capture(cmd, timeout=90):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return {"rc": p.returncode, "output": ((p.stdout or "") + (p.stderr or ""))[-4000:],
                "command": " ".join(cmd)}
    except Exception as e:
        return {"rc": 127, "output": f"exception: {e}", "command": " ".join(cmd)}


def _test_mode_script():
    for cand in (os.environ.get("NODE2_TEST_MODE"), os.path.expanduser("~/scripts/node2-test-mode.sh"),
                 "/home/ctmar/scripts/node2-test-mode.sh"):
        if cand and os.path.isfile(cand):
            return cand
    return os.path.expanduser("~/scripts/node2-test-mode.sh")


def _parse_test_mode_status(out):
    docker_line = ""
    unit_states = {}
    for line in (out or "").splitlines():
        if "docker running:" in line:
            docker_line = line.split("docker running:", 1)[1]
        m = re.search(r"\[test-mode\]\s+(\S+)\s+(active|inactive|failed|unknown)", line)
        if m:
            unit_states[m.group(1)] = m.group(2)
    return set(docker_line.split()), unit_states


def _read_test_mode_state():
    p = pathlib.Path(os.path.expanduser("~/.cache/node2-test-mode.state"))
    names = []
    try:
        for line in p.read_text().splitlines():
            line = line.strip()
            if line.startswith("container:") or line.startswith("unit:"):
                names.append(line.split(":", 1)[1])
    except OSError:
        pass
    return names


def _node1_cmd(shell_cmd):
    return ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", NODE1_HOST, shell_cmd]


def isolation_enter(gate_out, window_ack):
    script = _test_mode_script()
    enter = _run_capture(["bash", script, "enter"], timeout=120)
    stopped = _read_test_mode_state()
    status = _run_capture(["bash", script, "status"], timeout=60)
    running_containers, unit_states = _parse_test_mode_status(status.get("output", ""))
    targets_clear = bool(status.get("rc") == 0 and
                         not (running_containers & set(TEST_MODE_CONTAINERS)) and
                         all(unit_states.get(u) != "active" for u in TEST_MODE_UNITS))
    hud_stop = _run_capture(_node1_cmd(f"XDG_RUNTIME_DIR=/run/user/$(id -u) systemctl --user stop {HUD_SERVICE}"),
                            timeout=60)
    hud_paused = hud_stop.get("rc") == 0
    verified = bool(enter.get("rc") == 0 and status.get("rc") == 0 and targets_clear and hud_paused)
    rec = {
        "driver_owned": True, "phase_scope": "measure_only", "window_ack": window_ack,
        "test_mode_script": script, "enter": enter, "status": status, "stopped_services": stopped,
        "targets_clear": targets_clear, "hud_stop": hud_stop, "hud_paused": hud_paused,
        "isolation_verified": verified, "utc": now_z(),
    }
    try:
        pathlib.Path(gate_out).mkdir(parents=True, exist_ok=True)
        (pathlib.Path(gate_out) / "isolation_enter.json").write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n")
    except Exception:
        pass
    return rec


def isolation_exit(gate_out, enter_rec):
    script = enter_rec.get("test_mode_script") or _test_mode_script()
    stopped = enter_rec.get("stopped_services") or []
    exit_r = _run_capture(["bash", script, "exit"], timeout=120)
    status = _run_capture(["bash", script, "status"], timeout=60)
    running_containers, unit_states = _parse_test_mode_status(status.get("output", ""))
    restore_errors = []
    for name in stopped:
        if name.endswith(".service"):
            if unit_states.get(name) != "active":
                restore_errors.append(f"unit not active after cleanup: {name}")
        else:
            if name not in running_containers:
                restore_errors.append(f"container not restored after cleanup: {name}")
    hud_start = _run_capture(_node1_cmd(
        f"XDG_RUNTIME_DIR=/run/user/$(id -u) systemctl --user start {HUD_SERVICE}; sleep 1; "
        f"state=$(XDG_RUNTIME_DIR=/run/user/$(id -u) systemctl --user is-active {HUD_SERVICE}); "
        f"echo \"$state\"; [ \"$state\" = active ]"), timeout=60)
    hud_restored = hud_start.get("rc") == 0
    cleanup_verified = bool(exit_r.get("rc") == 0 and status.get("rc") == 0 and not restore_errors and
                            hud_restored)
    rec = {
        "driver_owned": True, "phase_scope": "measure_only",
        "isolation_verified": bool(enter_rec.get("isolation_verified") is True),
        "cleanup_verified": cleanup_verified,
        "hud_paused": bool(enter_rec.get("hud_paused") is True),
        "hud_restored": hud_restored,
        "enter_rc": enter_rec.get("enter", {}).get("rc"),
        "status_rc": enter_rec.get("status", {}).get("rc"),
        "targets_clear": bool(enter_rec.get("targets_clear") is True),
        "hud_stop_rc": enter_rec.get("hud_stop", {}).get("rc"),
        "exit_rc": exit_r.get("rc"),
        "post_exit_status_rc": status.get("rc"),
        "hud_start_rc": hud_start.get("rc"),
        "restore_errors": restore_errors,
        "stopped_services": stopped,
        "window_ack": enter_rec.get("window_ack", ""),
        "utc": now_z(),
    }
    try:
        (pathlib.Path(gate_out) / "isolation.json").write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n")
    except Exception:
        pass
    return rec


def run_measure_isolated(gate_out, window_ack, inner, timeout, aborter):
    enter_rec = isolation_enter(gate_out, window_ack)
    rc = 97
    try:
        if enter_rec.get("isolation_verified") is True:
            rc = run_wrapped("measure", "bench", timeout, inner, gate_out, aborter,
                             extra_env={"EXL3_OFFLOAD_ISOLATED": "1"})
        else:
            print(f"[{GATE}] isolation enter FAILED -> measure refused fail-closed", flush=True)
    finally:
        iso = isolation_exit(gate_out, enter_rec)
    return rc, iso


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
    py = str(root / PHASE_REL)
    tool = str(root / TOOL_REL)
    bindir = str(pathlib.Path(work) / "bin")
    common = ["--root", str(root), "--build-dir", bindir, "--gate-out", gate_out]
    cmds = {
        "fixture": [sys.executable, tool, "--phase", "fixture", "--out", pack],
        "build": [sys.executable, py, "--phase", "build"] + common,
        "parity": [sys.executable, py, "--phase", "parity"] + common + ["--pack", pack],
        "planted": [sys.executable, py, "--phase", "planted"] + common + ["--pack", pack],
        "measure": [sys.executable, py, "--phase", "measure"] + common + ["--pack", pack],
        "gate": [sys.executable, py, "--phase", "gate"] + common,
    }
    return {"gate": GATE, "root": str(root), "work": str(work), "gate_out": gate_out, "pack": pack,
            "commands": cmds, "bindir": bindir,
            "stages": ["fixture", "build", "parity", "planted", "measure", "gate"],
            "stage_choices": ["all", "build", "parity", "planted", "measure", "gate"],
            "gpu_floor_pct": GPU_FLOOR_PCT, "gpu_active_ratio_min": GPU_ACTIVE_RATIO_MIN,
            "isolation_boundary": {
                "owner": "driver", "scope": "measure_only", "trap": "finally",
                "enter": "bash ~/scripts/node2-test-mode.sh enter + ssh node1 systemctl --user stop house-dashboard.service",
                "exit": "bash ~/scripts/node2-test-mode.sh exit + ssh node1 systemctl --user start house-dashboard.service",
                "env_marker": "EXL3_OFFLOAD_ISOLATED=1", "record": "isolation.json + gate receipt isolation_verified",
            },
            "outer_gpu_gate_receipt_role": OUTER_ROLE}


def collect_prevalidation_block(root, gate_out, work, aborter, iso):
    sys.path.insert(0, str(root / "tools"))
    import exl3_expert_offload_decode_cache_prefetch_r87 as V
    par = load_json(pathlib.Path(gate_out) / "parity_phase.json") or {}
    meas = load_json(pathlib.Path(gate_out) / "exl3_expert_offload_decode_cache_prefetch_r87_measure.json") or {}
    pl = load_json(pathlib.Path(gate_out) / "planted_phase.json") or {}
    ut = subprocess.run([sys.executable, "-m", "unittest", str(root / TEST_REL)],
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
    probe_sha = sha256_file(root / PROBE_REL)
    node3_rec = {}
    for cand in (SCRATCH / "prevalidation" / f"{tool_sha}.json",
                 pathlib.Path(os.path.expanduser("~/house/receipts/prevalidation")) / f"{tool_sha}.json"):
        r = load_json(cand)
        if isinstance(r, dict) and isinstance(r.get("hipcc_compile_only"), dict):
            node3_rec = r
            break
    hipcc_block = node3_rec.get("hipcc_compile_only") if isinstance(node3_rec, dict) else None
    sdk_block = node3_rec.get("sdk_fields") if isinstance(node3_rec, dict) else None
    if not isinstance(hipcc_block, dict):
        for cand in (SCRATCH / "prevalidation" / f"hipcc_compile_only_{probe_sha}.json",
                     pathlib.Path(os.path.expanduser("~/house/receipts/prevalidation")) /
                     f"hipcc_compile_only_{probe_sha}.json"):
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
                    hipcc_block.get("probe_sha256") == probe_sha and
                    hipcc_block.get("offload_arch") == "gfx1151" and
                    hipcc_block.get("mode") == "compile_only_fsyntax_only" and
                    bool(hipcc_block.get("kit")))
    sdk_ok = bool(isinstance(sdk_block, dict) and bool(sdk_block.get("sdk_root")) and
                  bool(sdk_block.get("hipcc")) and bool(sdk_block.get("hipcc_version")) and
                  bool(sdk_block.get("libhipblas_soname")) and
                  sdk_block.get("source_prep_root_consistent") is True and
                  (sdk_block.get("negctl_runtime_resolved_libhipblas") or {}).get("ok") is True and
                  (sdk_block.get("negctl_runtime_resolved_libhipblas") or {}).get("under_sdk_root") is True and
                  (sdk_block.get("negctl_runtime_resolved_libhipblas") or {}).get("not_under_opt_rocm") is True and
                  (sdk_block.get("negctl_runtime_resolved_libhipblas") or {}).get("soname_matches") is True)
    probe_raw = meas if isinstance(meas, dict) else {}
    par_ps = {"setup_s": par.get("setup_s"), "threads": par.get("threads"),
              "ok": bool(isinstance(par.get("setup_s"), (int, float)) and par.get("setup_s") > 0 and
                         isinstance(par.get("threads"), int) and par.get("threads") >= 1)}
    meas_ps = {"setup_s": probe_raw.get("setup_s"), "threads": probe_raw.get("threads"),
               "ok": bool(isinstance(probe_raw.get("setup_s"), (int, float)) and probe_raw.get("setup_s") > 0 and
                          isinstance(probe_raw.get("threads"), int) and probe_raw.get("threads") >= 1)}
    par_setup_ok = bool(par_ps["ok"] and meas_ps["ok"])
    ok = bool(par.get("ok") is True and meas.get("ok") is True and pl.get("ok") is True and ut_ok and
              prep_ok and hipcc_ok and sdk_ok and par_setup_ok and sw.returncode == 0 and
              "852" in sw.stdout and dc.returncode == 0 and iso.get("isolation_verified") is True and
              iso.get("cleanup_verified") is True)
    scripts = {}
    for key, rel in (("driver", "tools/exl3_expert_offload_decode_cache_prefetch_r87_prereg.py"),
                     ("phase", PHASE_REL), ("tool", TOOL_REL),
                     ("prevalidate", "tools/exl3_expert_offload_decode_cache_prefetch_r87_prevalidate.py"),
                     ("probe_cu", PROBE_REL), ("test", TEST_REL)):
        scripts[key] = {"path": str(root / rel), "sha256": sha256_file(root / rel)}
    bins = {}
    for b in V.EXPECTED_BINARIES:
        p = pathlib.Path(work) / "bin" / b
        bins[b] = sha256_file(p) if p.is_file() else None
    source_identity = {rel: sha256_file(root / rel) for rel in V.BASELINE_FILES}
    rec = {
        "kind": "exl3-expert-offload-decode-cache-prefetch-r87-prevalidation", "ok": ok,
        "compile_mode": "full_compile", "admission_ready": ok,
        "script_sha256": sha256_file(root / "tools/exl3_expert_offload_decode_cache_prefetch_r87_prereg.py"),
        "prereg_sha256": sha256_file(root / PREREG_REL),
        "source_identity": source_identity, "binaries": bins,
        "hipcc_compile_only": hipcc_block, "hipcc_compile_only_ok": hipcc_ok,
        "sdk_fields": sdk_block, "sdk_fields_ok": sdk_ok,
        "parallel_setup": {"parity": par_ps, "measure": meas_ps, "ok": par_setup_ok},
        "parallel_setup_ok": par_setup_ok, "scripts": scripts,
        "isolation": iso,
        "checks": ["parallel_setup ok (parity + measure setup_s>0, threads>=1)",
                   "hipcc compile-only node3 pass (hipcc_compile_only ok, probe sha bound; pinned SDK fields + runtime resolved libhipblas negctl ok, root consistent)",
                   "build outside isolation (pinned-SDK hipcc gfx1151 probe + 12 planted negctls)",
                   "parity (real-W1-blob QFN fixture resident/staged/cached/prefetch expert blob device vs host reference, repeat/cross-arm bitwise, dequant-once, cache LRU + R87 multi-stream phase-aware tuned-window/adaptive eviction exercises, uniform-layout guards, 15 runtime negctls)",
                   "planted negctls rc1 (outside isolation)",
                   "measure (driver-owned clean MEASURE isolation enter/HUD-stop -> resident/staged baseline vs forged cached cap-3 LRU arm vs R87 multi-stream phase-aware tuned prefetch arm -> exit/HUD-start; load_s/decode/H2D separate; >=20% GPU floor)",
                   "unittest", "prep-validator", "switches 852", "doc citations"],
        "unit_tests_ok": ut_ok, "prep_validator_ok": prep_ok,
        "switches_ok": bool(sw.returncode == 0 and "852" in sw.stdout),
        "doc_citations_ok": dc.returncode == 0,
        "isolation_verified": bool(iso.get("isolation_verified") is True),
        "cleanup_verified": bool(iso.get("cleanup_verified") is True),
        "utc": now_z(),
    }
    p = pathlib.Path(gate_out) / "prevalidation_receipt.json"
    p.write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n")
    print(f"prevalidate receipt={p} ok={ok}")
    return p if ok else None


def run_prevalidate(root, work, gate_out, pack, aborter, window_ack):
    plan = build_plan(root, work, gate_out, pack)
    fx = subprocess.run(plan["commands"]["fixture"], capture_output=True, text=True)
    if fx.returncode != 0:
        print(f"prevalidate: fixture failed {fx.stdout}{fx.stderr}")
        return None
    for ph, mode, to in (("build", "build", 1800), ("parity", "script", 2400),
                         ("planted", "script", 900)):
        rc = run_wrapped(ph, mode, to, plan["commands"][ph], gate_out, aborter)
        gok, gmsg = validate_gpu_receipt(gate_out, ph)
        if rc != 0 or not gok or aborter.aborted:
            print(f"prevalidate: phase {ph} failed rc={rc} {gmsg} {aborter.aborted}")
            return None
    rc, iso = run_measure_isolated(gate_out, window_ack, plan["commands"]["measure"], 1200, aborter)
    gok, gmsg = validate_gpu_receipt(gate_out, "measure", require_floor=True)
    if rc != 0 or not gok or aborter.aborted:
        print(f"prevalidate: phase measure failed rc={rc} {gmsg} {aborter.aborted}")
        return None
    if not (iso.get("isolation_verified") is True and iso.get("cleanup_verified") is True):
        print(f"prevalidate: isolation invalid {iso}")
        return None
    return collect_prevalidation_block(root, gate_out, work, aborter, iso)


def _runtime_ok(rt, names):
    if not isinstance(rt, list) or len(rt) != len(names):
        return False
    seen = {}
    for e in rt:
        if not isinstance(e, dict) or not isinstance(e.get("name"), str) or e.get("ok") is not True:
            return False
        seen[e["name"]] = True
    return set(seen) == set(names)


def _planted_ok(pl, names):
    if not isinstance(pl, list) or len(pl) != len(names):
        return False
    seen = {}
    for e in pl:
        if not isinstance(e, dict) or not isinstance(e.get("name"), str) or e.get("rc") != 1 or \
                e.get("ok") is not True:
            return False
        seen[e["name"]] = True
    return set(seen) == set(names)


def assemble_gate_receipt(gate_out, root, work, prevalidation_path):
    sys.path.insert(0, str(root / "tools"))
    import exl3_expert_offload_decode_cache_prefetch_r87 as V
    par = load_json(pathlib.Path(gate_out) / "parity_phase.json") or {}
    meas = load_json(pathlib.Path(gate_out) / "exl3_expert_offload_decode_cache_prefetch_r87_measure.json") or {}
    pl = load_json(pathlib.Path(gate_out) / "planted_phase.json") or {}
    iso = load_json(pathlib.Path(gate_out) / "isolation.json") or {}
    if not prevalidation_path:
        cand = pathlib.Path(gate_out) / "prevalidation_receipt.json"
        prevalidation_path = str(cand) if cand.is_file() else ""
    pv = load_json(prevalidation_path) if prevalidation_path else None
    gg = load_json(pathlib.Path(gate_out) / f"{GATE}--measure.json") or {}
    f1 = pathlib.Path(gate_out) / "verify_fixture_1.exl3pack"
    f2 = pathlib.Path(gate_out) / "verify_fixture_2.exl3pack"
    i1 = V.make_fixture(f1)
    i2 = V.make_fixture(f2)
    deterministic = bool(i1["sha256"] == i2["sha256"] and f1.read_bytes() == f2.read_bytes() and
                         i1.get("real_source_verified") is True and i1.get("mock_source") is False and
                         i1.get("source_pack_sha256") == V.EXPECTED_SOURCE_PACK_SHA256 and
                         i1.get("source_selection_sha256") == V.EXPECTED_SOURCE_SELECTION_SHA256)
    ps = subprocess.run([sys.executable, str(root / "tools/check_switches.py"), str(root)],
                        cwd=str(root), capture_output=True, text=True)
    pd = subprocess.run([sys.executable, str(root / "tools/check_doc_citations.py"), str(root)],
                        cwd=str(root), capture_output=True, text=True)
    m = re.search(r"(\d+) registered switches == (\d+)", ps.stdout or "")
    reg = int(m.group(1)) if m else 0
    cm = re.search(r"ceiling (\d+)", ps.stdout or "")
    ceil = int(cm.group(1)) if cm else 0
    rt = ((par.get("parity") or {}).get("negctls") or {}).get("cases") or []
    rt_ok = _runtime_ok(rt, V.RUNTIME_NEGCTLS)
    planted = pl.get("planted") or []
    pl_ok = _planted_ok(planted, V.PLANTED_NEGCTLS)
    par_p = par.get("parity") or {}
    parity_block = dict(par_p.get("parity_block") or {})
    parity_block["ok"] = bool(par_p.get("ok") is True and par.get("ok") is True)
    mg_errors = []
    try:
        mg = V.merge_mixed_family_guards(par.get("mixed_family_guards"), meas.get("mixed_family_guards"))
    except Exception as e:
        mg = None
        mg_errors.append(f"mixed_family_guards merge failed: {e}")
    rec = {
        "ok": bool(par.get("ok") is True and meas.get("ok") is True and pl.get("ok") is True and
                   iso.get("isolation_verified") is True and iso.get("cleanup_verified") is True),
        "gate": V.EXPECTED_GATE, "mode": "MEASURE",
        "pack_sha256": par.get("pack_sha256") or meas.get("pack_sha256"),
        "fixture": {"sha256": i1["sha256"], "bytes": i1["bytes"], "deterministic": deterministic,
                    "family": "qwen4exp", "real_w1_blobs": True,
                    "real_source_verified": i1.get("real_source_verified") is True,
                    "mock_source": i1.get("mock_source") is True,
                    "no_downloads": True,
                    "source_pack_sha256": i1.get("source_pack_sha256"),
                    "source_pack_bytes": (i1.get("source_pack") or {}).get("bytes"),
                    "source_selection_sha256": i1.get("source_selection_sha256")},
        "model_config": meas.get("model_config") or par.get("model_config"),
        "fixed_config": meas.get("fixed_config") or V.FIXED_CONFIG,
        "expert_blobs": meas.get("expert_blobs") or par.get("expert_blobs"),
        "mixed_family_guards": mg,
        "parity": {
            "ok": bool(par.get("ok") is True),
            "setup_s": par.get("setup_s"), "threads": par.get("threads"),
            "negctls": (par.get("parity") or {}).get("negctls"),
            "parity_block": parity_block,
        },
        "measure": {
            "ok": bool(meas.get("ok") is True),
            "setup_s": meas.get("setup_s"), "threads": meas.get("threads"),
            "pass_class": meas.get("pass_class"),
            "load_s": meas.get("load_s"),
            "decode": meas.get("decode"), "h2d_bytes": meas.get("h2d_bytes"),
            "cache": meas.get("cache"), "prefetch_cache": meas.get("prefetch_cache"),
            "comparison": meas.get("comparison"),
        },
        "fail_closed_negctls": {
            "ok": bool(rt_ok and pl_ok), "all_rc1": bool(pl_ok),
            "runtime": rt, "planted": planted,
        },
        "switches": {"pass": bool(ps.returncode == 0 and reg == 852 and ceil == 852),
                     "registered": reg, "ceiling": ceil},
        "doc_citations": {"pass": pd.returncode == 0},
        "prevalidation": {k: (pv or {}).get(k) for k in
                          ("ok", "admission_ready", "compile_mode", "script_sha256", "prereg_sha256",
                           "source_identity", "binaries", "hipcc_compile_only", "sdk_fields")},
        "isolation_verified": bool(iso.get("isolation_verified") is True),
        "isolation": {
            "driver_owned": True, "phase_scope": "measure_only",
            "isolation_verified": bool(iso.get("isolation_verified") is True),
            "cleanup_verified": bool(iso.get("cleanup_verified") is True),
            "hud_paused": bool(iso.get("hud_paused") is True),
            "hud_restored": bool(iso.get("hud_restored") is True),
            "enter_rc": iso.get("enter_rc"), "status_rc": iso.get("status_rc"),
            "targets_clear": bool(iso.get("targets_clear") is True),
            "hud_stop_rc": iso.get("hud_stop_rc"), "exit_rc": iso.get("exit_rc"),
            "hud_start_rc": iso.get("hud_start_rc"),
            "stopped_services": iso.get("stopped_services") or [],
            "psi_max": (gg or {}).get("psi_mem_avg10_max"),
            "window_ack": iso.get("window_ack", ""),
            "utc": iso.get("utc"),
        },
        "gpu_gate_receipt": gg,
        "outer_gpu_gate_receipt": f"{GATE}--driver-all.json",
        "outer_gpu_gate_receipt_role": OUTER_ROLE,
        "utc": now_z(),
    }
    try:
        vok, errs = V.validate_gate_receipt_obj(rec, check_prereg=True)
        all_errs = list(mg_errors) + ([errs] if errs else [])
        rec["ok"] = bool(rec["ok"] and vok and not mg_errors)
        rec["validation_errors"] = "; ".join(all_errs)
    except Exception as e:
        rec["validation_errors"] = "; ".join(mg_errors + [f"validator unavailable: {e}"])
        rec["ok"] = False
    out = pathlib.Path(gate_out) / f"{GATE}-gate-receipt.json"
    out.write_text(json.dumps(rec, indent=1, sort_keys=True, allow_nan=False) + "\n")
    print(f"gate receipt={out} ok={rec['ok']} errors={rec.get('validation_errors')}")
    return out, rec["ok"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window-ack", default="")
    ap.add_argument("--stage", choices=["all", "fixture", "build", "parity", "planted", "measure", "gate"],
                    default="all")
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
    work = a.work or f"/tmp/exl3_expert_offload_decode_cache_prefetch_r87_{os.getpid()}"
    gate_out = os.path.abspath(os.path.expanduser(a.gate_out))
    pack = str(pathlib.Path(work) / "qfn_attach_fixture.exl3pack")
    if a.stage == "all":
        phases = ["fixture", "build", "parity", "planted", "measure", "gate"]
    else:
        phases = [a.stage]
    plan = build_plan(root, pathlib.Path(work), gate_out, pack)
    plan["stages"] = phases
    plan["stage"] = a.stage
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
            p = run_prevalidate(root, pathlib.Path(work), gate_out, pack, aborter, a.window_ack)
            return 0 if p else 1
        for ph in phases:
            if ph == "fixture":
                fx = subprocess.run(plan["commands"]["fixture"], capture_output=True, text=True)
                (pathlib.Path(gate_out) / "fixture_phase.log").write_text((fx.stdout or "") + (fx.stderr or ""))
                if fx.returncode != 0:
                    print(f"[{GATE}] fixture FAILED rc={fx.returncode}", flush=True)
                    return 1
                continue
            if ph == "measure":
                rc, iso = run_measure_isolated(gate_out, a.window_ack, plan["commands"]["measure"], 1200, aborter)
                gok, gmsg = validate_gpu_receipt(gate_out, ph, require_floor=True)
                if iso.get("isolation_verified") is not True or iso.get("cleanup_verified") is not True:
                    print(f"[{GATE}] isolation FAILED verified={iso.get('isolation_verified')} "
                          f"cleanup={iso.get('cleanup_verified')}", flush=True)
                    return 1
            else:
                mode, to = {"build": ("build", 1800), "parity": ("script", 2400),
                            "planted": ("script", 900), "gate": ("script", 300)}[ph]
                rc = run_wrapped(ph, mode, to, plan["commands"][ph], gate_out, aborter)
                gok, gmsg = validate_gpu_receipt(gate_out, ph)
            if rc != 0 or not gok or aborter.aborted:
                print(f"[{GATE}] phase={ph} FAILED rc={rc} {gmsg} {aborter.aborted}", flush=True)
                return 1
        if "gate" in phases:
            out, ok = assemble_gate_receipt(gate_out, root, work, a.prevalidation_receipt)
            return 0 if ok else 1
        return 0
    finally:
        aborter.finish()
        if not a.keep_work:
            shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
