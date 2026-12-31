#!/usr/bin/env python3
"""Node2 one-command scripted PREREG driver for card 340399 (exl3-lfm3-graph-replay-cached-decode-perf-r3).

Frozen one-command clean MEASURE pass on the existing W1 lfm3_q4.exl3pack ONLY (NO downloads, NO quant/quality
change):
  build (node2 BUILD slot, outside isolation) -> parity (30685a token/logit parity <=1e-3, repeat bitwise;
  compiled parity probe = merged 45513a exl3_lfm3_realprefill_perf_parity_probe.cpp; freezes selection) ->
  planted (11 graph + 4 parity planted negctls each rc=1) -> measure (eager-vs-graph-replay AND
  cached-vs-cached-graph-replay dense FP16 decode throughput + bitwise parity + node guard 4096/8192 probe) -> gate (aggregate receipt validated fail-closed).  The driver
  owns ONE clean isolation boundary across the FULL GPU span parity+planted+measure: node2 test-mode enter +
  node1 house-dashboard stop BEFORE, cleanup exit + dashboard start in finally AFTER; records
  isolation_verified/hud_paused/stopped_services/cleanup_verified and phase_scope=parity_planted_measure.
  --prevalidate and the frozen gate pass are a documented two-step flow: --prevalidate writes
  gate_out/prevalidation_receipt.json, then --stage all consumes it via --prevalidation-receipt (or the
  gate_out default path).

Pass class is MEASURE (throughput claims true; sustained >=20% GPU floor enforced on the isolated measure
gpu_gate receipt; speedup = graph/eager >= 0.95 and cached-graph/cached >= 0.95 and cached/eager >= 0.95; exact replay + cached bitwise parity; isolation/PSI/MemAvail/elapsed
recorded).  Every phase is wrapped by node2-run.py + gpu_gate.py --gate exl3-lfm3-graph-replay-cached-decode-perf-r3
--phase <phase> with --min-gpu-pct 20.0 --low-util-mean 20.0; outer gpu_gate phase `driver-all` is marked
outer_gpu_gate_receipt_role (non-measured wrapper).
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
GATE = "exl3-lfm3-graph-replay-cached-decode-perf-r3"
DEFAULT_PACK = "/home/ctmar/scratch/unbiased-halo/5d640a-path-a-prep/node2-gate/lfm3_q4.exl3pack"
OUTER_ROLE = "non_measured_outer_wrapper_build_plus_measure_not_floor_gated"
TEST_MODE_CONTAINERS = ["open-webui", "searxng", "embed-nomic", "kokoro-tts"]
TEST_MODE_UNITS = ["cookiegate.service", "localsearch-3.service", "gvfs-metadata.service"]
HUD_SERVICE = "house-dashboard.service"
NODE1_HOST = os.environ.get("NODE1_HOST", "node1")
ISOLATION_ENV = "EXL3_GRAPH_REPLAY_CACHED_DECODE_PERF_R3_ISOLATED"
SCRATCH = pathlib.Path(os.path.expanduser("~/scratch/unbiased-halo/340399-lfm3-graph-replay-cached-decode-perf-r3"))
PREREG_REL = "docs/EXL3_LFM3_GRAPH_REPLAY_CACHED_DECODE_PERF_R3_PREREG.md"
GPU_PHASES = ["parity", "planted", "measure"]
GPU_MODES = {"parity": "script", "planted": "script", "measure": "bench"}
GPU_TIMEOUTS = {"parity": 2400, "planted": 900, "measure": 2400}
GPU_FLOOR_PCT = 20.0
GPU_ACTIVE_RATIO_MIN = 0.5


def scope_for(phases):
    phases = list(phases)
    if set(phases) == set(GPU_PHASES) and len(phases) == len(GPU_PHASES):
        return "parity_planted_measure"
    return "single_" + "_".join(phases)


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


# ---------------------------------------------------------------- driver-owned isolation boundary (graph only)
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


def isolation_enter(gate_out, window_ack, covered_phases=None):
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
    covered = list(covered_phases or GPU_PHASES)
    rec = {
        "driver_owned": True, "phase_scope": scope_for(covered), "covered_phases": covered,
        "window_ack": window_ack,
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


def isolation_exit(gate_out, enter_rec, covered_phases=None):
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
    covered = list(covered_phases or enter_rec.get("covered_phases") or GPU_PHASES)
    rec = {
        "driver_owned": True, "phase_scope": scope_for(covered), "covered_phases": covered,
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


def run_gpu_isolated(gate_out, window_ack, plan, phases, aborter):
    """One driver-owned isolation boundary across all requested GPU phases (parity+planted+graph)."""
    phases = list(phases)
    enter_rec = isolation_enter(gate_out, window_ack, covered_phases=phases)
    results = {}
    iso = None
    try:
        if enter_rec.get("isolation_verified") is True:
            for ph in phases:
                rc = run_wrapped(ph, GPU_MODES[ph], GPU_TIMEOUTS[ph], plan["commands"][ph], gate_out, aborter,
                                 extra_env={ISOLATION_ENV: "1"})
                gok, gmsg = validate_gpu_receipt(gate_out, ph, require_floor=(ph == "measure"))
                results[ph] = {"rc": rc, "gpu_ok": gok, "gpu_msg": gmsg}
                if rc != 0 or not gok or aborter.aborted:
                    break
        else:
            print(f"[{GATE}] isolation enter FAILED -> GPU phases refused fail-closed", flush=True)
            for ph in phases:
                results[ph] = {"rc": 97, "gpu_ok": False, "gpu_msg": "isolation enter failed"}
    finally:
        iso = isolation_exit(gate_out, enter_rec, covered_phases=phases)
    return results, iso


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
        for bad in ("LOW_GPU_UTIL", "NO_GPU_SENSOR", "LOW_GPU_ACTIVE_RATIO"):
            if bad in (r.get("flags") or []):
                return False, f"gpu_gate flag {bad}"
    return True, "ok"


def build_plan(root, work, gate_out, pack):
    py = str(root / "tools" / "exl3_lfm3_graph_replay_cached_decode_perf_r3_phase.py")
    bindir = str(pathlib.Path(work) / "bin")
    common = ["--root", str(root), "--build-dir", bindir, "--gate-out", gate_out]
    cmds = {
        "build": [sys.executable, py, "--phase", "build"] + common,
        "parity": [sys.executable, py, "--phase", "parity"] + common + ["--pack", pack],
        "planted": [sys.executable, py, "--phase", "planted"] + common + ["--pack", pack],
        "measure": [sys.executable, py, "--phase", "measure"] + common + ["--pack", pack],
        "gate": [sys.executable, py, "--phase", "gate"] + common,
    }
    return {"gate": GATE, "root": str(root), "work": str(work), "gate_out": gate_out, "pack": pack,
            "commands": cmds, "bindir": bindir,
            "stages": ["build", "parity", "planted", "measure", "gate"],
            "stage_choices": ["all", "build", "parity", "planted", "measure", "gate"],
            "pass_class": "MEASURE", "throughput_claims": True, "gpu_floor_enforced": True,
            "gpu_floor_pct": GPU_FLOOR_PCT, "gpu_active_ratio_min": GPU_ACTIVE_RATIO_MIN,
            "isolation_boundary": {
                "owner": "driver", "scope": "parity_planted_measure",
                "covered_phases": list(GPU_PHASES), "trap": "finally",
                "enter": "bash ~/scripts/node2-test-mode.sh enter + ssh node1 systemctl --user stop house-dashboard.service",
                "exit": "bash ~/scripts/node2-test-mode.sh exit + ssh node1 systemctl --user start house-dashboard.service",
                "env_marker": f"{ISOLATION_ENV}=1", "record": "isolation.json + gate receipt isolation_verified",
            },
            "outer_gpu_gate_receipt_role": OUTER_ROLE}


def run_prevalidate(root, work, gate_out, pack, aborter, window_ack, node3_s1_receipt=""):
    plan = build_plan(root, work, gate_out, pack)
    rc = run_wrapped("build", "build", 1800, plan["commands"]["build"], gate_out, aborter)
    gok, gmsg = validate_gpu_receipt(gate_out, "build")
    if rc != 0 or not gok or aborter.aborted:
        print(f"prevalidate: phase build failed rc={rc} {gmsg} {aborter.aborted}")
        return None
    results, iso = run_gpu_isolated(gate_out, window_ack, plan, GPU_PHASES, aborter)
    for ph in GPU_PHASES:
        r = results.get(ph) or {}
        if r.get("rc") != 0 or r.get("gpu_ok") is not True or aborter.aborted:
            print(f"prevalidate: phase {ph} failed rc={r.get('rc')} {r.get('gpu_msg')} {aborter.aborted}")
            return None
    if not (iso.get("isolation_verified") is True and iso.get("cleanup_verified") is True):
        print(f"prevalidate: isolation invalid {iso}")
        return None
    par = load_json(pathlib.Path(gate_out) / "parity_phase.json") or {}
    meas = load_json(pathlib.Path(gate_out) / "exl3_lfm3_graph_replay_cached_decode_perf_r3_measure.json") or {}
    pl = load_json(pathlib.Path(gate_out) / "planted_phase.json") or {}
    probe_raw = meas.get("probe") if isinstance(meas.get("probe"), dict) else {}
    par_ps = par.get("parallel_setup") if isinstance(par.get("parallel_setup"), dict) else {}
    par_setup = {"setup_s": par_ps.get("setup_s"), "threads": par_ps.get("threads"),
                 "ok": bool(par_ps.get("ok") is True and isinstance(par_ps.get("setup_s"), (int, float)) and
                            par_ps.get("setup_s") > 0 and isinstance(par_ps.get("threads"), int) and
                            par_ps.get("threads") >= 1),
                 "probe": "exl3_lfm3_realprefill_perf_parity_probe.cpp"}
    meas_setup = {"setup_s": probe_raw.get("setup_s"), "threads": probe_raw.get("threads"),
                  "ok": bool(isinstance(probe_raw.get("setup_s"), (int, float)) and probe_raw.get("setup_s") > 0 and
                             isinstance(probe_raw.get("threads"), int) and probe_raw.get("threads") >= 1),
                  "setup": probe_raw.get("setup"), "probe": "exl3_lfm3_graph_replay_cached_decode_perf_r3_probe.cu"}
    par_setup_ok = bool(par_setup["ok"] and meas_setup["ok"])
    ut = subprocess.run([sys.executable, "-m", "unittest",
                         str(root / "tools/test_exl3_lfm3_graph_replay_cached_decode_perf_r3.py")],
                        cwd=str(root), capture_output=True, text=True)
    ut_ok = ut.returncode == 0 and "skipped" not in (ut.stdout + ut.stderr).lower()
    pv_cmd = [sys.executable, str(root / "tools/exl3_lfm3_graph_replay_cached_decode_perf_r3_prevalidate.py"),
              "--node2-build-receipt", str(pathlib.Path(gate_out) / "build_phase.json")]
    if node3_s1_receipt:
        pv_cmd += ["--node3-s1-receipt", node3_s1_receipt]
    pvprep = subprocess.run(pv_cmd, cwd=str(root), capture_output=True, text=True)
    pv_tool_sha = sha256_file(root / "tools/exl3_lfm3_graph_replay_cached_decode_perf_r3.py")
    pv_rec = load_json(SCRATCH / "prevalidation" / f"{pv_tool_sha}.json") or {}
    host_role = pv_rec.get("host_role") if isinstance(pv_rec, dict) else None
    node3_s1_rec = pv_rec.get("node3_s1_receipt") if isinstance(pv_rec, dict) else None
    node2_build_rec = pv_rec.get("node2_build") if isinstance(pv_rec, dict) else None
    s1_embedded = pv_rec.get("s1_receipt") if isinstance(pv_rec, dict) else None
    prep_ok = bool(pvprep.returncode == 0 and isinstance(pv_rec, dict) and pv_rec.get("ok") is True and
                   (host_role != "node2" or (isinstance(node3_s1_rec, dict) and node3_s1_rec.get("ok") is True and
                                             isinstance(node2_build_rec, dict) and node2_build_rec.get("ok") is True)) and
                   isinstance(s1_embedded, dict) and s1_embedded.get("ok") is True)
    hipcc_block = pv_rec.get("hipcc_compile_only") if isinstance(pv_rec, dict) else None
    sdk_block = pv_rec.get("sdk_fields") if isinstance(pv_rec, dict) else None
    hipcc_ok = bool(isinstance(hipcc_block, dict) and hipcc_block.get("ok") is True and
                    hipcc_block.get("offload_arch") == "gfx1151" and
                    hipcc_block.get("probe_sha256") == sha256_file(
                        root / "tools/exl3_lfm3_graph_replay_cached_decode_perf_r3_probe.cu"))
    sdk_ok = bool(isinstance(sdk_block, dict) and
                  (sdk_block.get("negctl_runtime_resolved_libhipblas") or {}).get("ok") is True and
                  sdk_block.get("source_prep_root_consistent") is True and
                  bool(sdk_block.get("libhipblas_soname")) and bool(sdk_block.get("hipcc_version")))
    sw = subprocess.run([sys.executable, str(root / "tools/check_switches.py"), str(root)],
                        cwd=str(root), capture_output=True, text=True)
    dc = subprocess.run([sys.executable, str(root / "tools/check_doc_citations.py"), str(root)],
                        cwd=str(root), capture_output=True, text=True)
    ok = bool(par.get("ok") is True and meas.get("ok") is True and pl.get("ok") is True and ut_ok and prep_ok and
              hipcc_ok and sdk_ok and par_setup_ok and sw.returncode == 0 and "852" in sw.stdout and
              dc.returncode == 0 and iso.get("isolation_verified") is True and
              iso.get("cleanup_verified") is True)
    scripts = {}
    for key, rel in (("driver", "tools/exl3_lfm3_graph_replay_cached_decode_perf_r3_prereg.py"),
                     ("phase", "tools/exl3_lfm3_graph_replay_cached_decode_perf_r3_phase.py"),
                     ("tool", "tools/exl3_lfm3_graph_replay_cached_decode_perf_r3.py"),
                     ("prevalidate", "tools/exl3_lfm3_graph_replay_cached_decode_perf_r3_prevalidate.py"),
                     ("probe_cu", "tools/exl3_lfm3_graph_replay_cached_decode_perf_r3_probe.cu"),
                     ("test", "tools/test_exl3_lfm3_graph_replay_cached_decode_perf_r3.py")):
        scripts[key] = {"path": str(root / rel), "sha256": sha256_file(root / rel)}
    prereg_sha = sha256_file(root / PREREG_REL) if (root / PREREG_REL).is_file() else None
    rec = {"kind": "exl3-lfm3-graph-replay-cached-decode-perf-r3-prevalidation",
           "compile_mode": "full_compile", "ok": ok, "admission_ready": ok,
           "prereg_sha256": prereg_sha,
           "host_role": host_role,
           "pass_class": "MEASURE", "throughput_claims": True,
           "node3_s1_receipt": node3_s1_rec,
           "node2_build": node2_build_rec,
           "s1_receipt": s1_embedded,
           "script_sha256": sha256_file(pathlib.Path(__file__)),
           "scripts": scripts, "isolation": iso,
           "hipcc_compile_only": hipcc_block, "hipcc_compile_only_ok": hipcc_ok,
           "sdk_fields": sdk_block, "sdk_fields_ok": sdk_ok,
           "parallel_setup": {"parity": par_setup, "graph": meas_setup, "ok": par_setup_ok},
           "parallel_setup_ok": par_setup_ok,
           "checks": ["parallel_setup ok (parity + graph setup_s>0, threads>=1)",
                      "node3 S1 receipt sha-bound to tool/probe/phase/driver/prevalidate/test + live PREREG (ok=true, 11 planted-macro rc1 smoke, compile jobs)",
                      "node2 build outputs (build_phase.json ok=true, 17 binaries rc0 with sha256 file match, compile_s/prebuild_s/compile_cmd/jobs/sdk fields)",
                      "hipcc compile-only pass on the running node (probe sha bound; SDK fields + runtime resolved libhipblas negctl ok, root consistent)",
                      "build outside isolation (parity probe + gfx1151 graph probe + 11 graph + 4 parity planted)",
                      "parity (real W1 pack, unchanged 30685a parity tool; merged 45513a perf_parity probe; selection frozen)",
                      "planted negctls rc1 (isolated with parity+measure in one driver-owned span)",
                      "measure probe (isolated with parity+planted in one driver-owned span; enter/HUD-stop -> parity+planted+measure -> exit/HUD-start; clean MEASURE GPU floor >=20%; eager/graph + cached/cached-graph arms)",
                      "unittest", "prep-validator", "switches 852", "doc citations"],
           "unit_tests_ok": ut_ok, "prep_validator_ok": prep_ok,
           "switches_ok": bool(sw.returncode == 0 and "852" in sw.stdout),
           "doc_citations_ok": dc.returncode == 0,
           "isolation_verified": bool(iso.get("isolation_verified") is True),
           "cleanup_verified": bool(iso.get("cleanup_verified") is True),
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
        if not isinstance(e, dict) or not isinstance(e.get("name"), str) or e.get("ok") is not True:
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


ASSEMBLY_REC_GROUPS = [
    ("rec_top_level", [
        "ok", "gate", "prereg_sha256", "mode", "pass_class", "throughput_claims",
        "pack_sha256", "selection_sha256", "model_config.model_type", "model_config.n_embd",
        "model_config.q_dim", "model_config.kv_dim", "model_config.n_ff", "model_config.num_hidden_layers",
        "fixed_prompt.ids", "fixed_prompt.length", "fixed_prompt.text", "fixed_prompt.sha256",
        "perf_prompt.ids", "perf_prompt.ids_sha256", "perf_prompt.decode_tokens",
        "perf_prompt.decode_steps", "perf_prompt.graph_steps", "perf_prompt.replay_repeats",
        "perf_prompt.prompt_sha256", "perf_prompt.prompt_len", "isolation_verified",
        "outer_gpu_gate_receipt", "outer_gpu_gate_receipt_role", "driver_self_check.ok",
    ]),
    ("graph", [
        "graph.ok", "graph.mode", "graph.isolation_verified", "graph.setup_s", "graph.threads",
        "graph.matrices", "graph.elapsed_s", "graph.node_cap", "graph.hang_guard_nodes",
        "graph.chunk_target", "graph.graph_steps", "graph.planned_nodes", "graph.planned_chunks",
        "graph.captured_nodes", "graph.capture_safe", "graph.nodes_within_cap", "graph.node_guard_ok",
        "graph.graph_nodes_query_ok", "graph.graph_instantiate_ok", "graph.pointer_stability_verified",
        "graph.scheduled_blobs_ok", "graph.eager_vs_replay_bitwise", "graph.replay_repeat_bitwise",
        "graph.eager_repeat_bitwise", "graph.replay_repeats",
    ]),
    ("graph_setup", [
        "graph.setup.threads", "graph.setup.setup_s", "graph.setup.host_pack_load_s",
        "graph.setup.device_load_s", "graph.setup.scheduled_blobs_resolved",
        "graph.setup.scheduled_blob_bytes", "graph.setup.scheduled_blob_max_bytes",
        "graph.setup.prepare_zone_ok",
    ]),
    ("graph_capture_zone", [
        "graph.capture_zone.host_ops_inside_capture", "graph.capture_zone.capture_ops_refused_all",
        "graph.capture_zone.capture_safe",
    ]),
    ("graph_hooks", [
        "graph.hooks.eager_dequant_calls", "graph.hooks.eager_gemm_calls",
        "graph.hooks.capture_dequant_calls", "graph.hooks.capture_gemm_calls",
        "graph.hooks.replay_dequant_calls", "graph.hooks.replay_gemm_calls",
    ]),
    ("graph_parity", [
        "graph.parity.matrices", "graph.parity.tokens", "graph.parity.steps", "graph.parity.max_rel",
        "graph.parity.tolerance", "graph.parity.finite", "graph.parity.repeat_bitwise",
        "graph.parity.eager_vs_replay_bitwise", "graph.parity.replay_repeat_bitwise",
        "graph.parity.eager_repeat_bitwise", "graph.parity.dequant_once",
        "graph.parity.dequant_calls_per_matrix_per_pass", "graph.parity.gemm_calls_per_matrix_per_pass",
    ]),
    ("graph_probe", [
        "graph.probe.ok", "graph.probe.rc", "graph.probe.checks", "graph.probe.failed",
    ]),
    ("graph_probe_negctls", [
        "graph.probe_negctls.ok", "graph.probe_negctls.runtime", "graph.probe_negctls.planted",
    ]),
    ("cached", [
        "cached.ok", "cached.materialize_dequant_calls", "cached.cache_materialize_ok",
        "cached.cache_bytes_total", "cached.eager_vs_cached_bitwise", "cached.cache_repeat_bitwise",
        "cached.cached_eager_repeat_bitwise", "cached.cached_max_rel", "cached.cached_finite",
        "cached.node_cap", "cached.hang_guard_nodes", "cached.chunk_target", "cached.graph_steps",
        "cached.planned_nodes", "cached.planned_chunks", "cached.captured_nodes",
        "cached.nodes_within_cap", "cached.node_guard_ok", "cached.graph_nodes_query_ok",
        "cached.graph_instantiate_ok", "cached.pointer_stability_verified", "cached.capture_safe",
        "cached.replay_repeats", "cached.cached_graph_vs_cached_bitwise",
        "cached.cached_replay_repeat_bitwise", "cached.cached_replay_finite",
        "cached.cached_replay_max_rel", "cached.elapsed_s",
    ]),
    ("cached_hooks", [
        "cached.hooks.materialize_dequant_calls", "cached.hooks.cached_eager_dequant_calls",
        "cached.hooks.cached_eager_gemm_calls", "cached.hooks.capture_dequant_calls",
        "cached.hooks.capture_gemm_calls", "cached.hooks.replay_dequant_calls",
        "cached.hooks.replay_gemm_calls",
    ]),
    ("cached_measure", [
        "cached.measure.cached_s", "cached.measure.cached_graph_replay_s",
        "cached.measure.cached_tok_s", "cached.measure.cached_graph_replay_tok_s",
        "cached.measure.cached_speedup", "cached.measure.min_speedup",
        "cached.measure.cached_speedup_ok", "cached.measure.cache_vs_eager",
        "cached.measure.cache_not_slower_ok", "cached.measure.cached_throughput_ok",
        "cached.measure.cached_dequant_calls", "cached.measure.cached_gemm_calls",
        "cached.measure.cached_graph_replay_dequant_calls",
        "cached.measure.cached_graph_replay_gemm_calls",
    ]),
    ("measure", [
        "measure.decode_tokens", "measure.decode_steps", "measure.graph_steps", "measure.tokens",
        "measure.eager_s", "measure.graph_replay_s", "measure.eager_tok_s",
        "measure.graph_replay_tok_s", "measure.speedup", "measure.min_speedup",
        "measure.speedup_ok", "measure.throughput_ok", "measure.eager_dequant_calls",
        "measure.eager_gemm_calls", "measure.graph_replay_dequant_calls",
        "measure.graph_replay_gemm_calls",
    ]),
    ("numeric_parity", [
        "numeric_parity.ok", "numeric_parity.executed", "numeric_parity.pack_sha256",
        "numeric_parity.accept_mode", "numeric_parity.token_parity", "numeric_parity.logits_rel",
        "numeric_parity.logits_rel_tol", "numeric_parity.finite_exl3", "numeric_parity.finite_bf16",
        "numeric_parity.repeat_bitwise", "numeric_parity.matrices",
        "numeric_parity.expected_matrices", "numeric_parity.dequant_calls",
        "numeric_parity.gemm_calls", "numeric_parity.scheduled_rows", "numeric_parity.tokens_exl3",
        "numeric_parity.tokens_bf16", "numeric_parity.probe_negctls.ok",
        "numeric_parity.probe_negctls.runtime", "numeric_parity.probe_negctls.planted",
        "numeric_parity.setup_s", "numeric_parity.threads",
    ]),
    ("isolation", [
        "isolation.driver_owned", "isolation.phase_scope", "isolation.covered_phases",
        "isolation.isolation_verified", "isolation.cleanup_verified", "isolation.hud_paused",
        "isolation.hud_restored", "isolation.enter_rc", "isolation.status_rc",
        "isolation.targets_clear", "isolation.hud_stop_rc", "isolation.exit_rc",
        "isolation.hud_start_rc", "isolation.stopped_services", "isolation.psi_max",
        "isolation.window_ack", "isolation.utc",
    ]),
    ("switches", ["switches.pass", "switches.registered", "switches.ceiling"]),
    ("doc_citations", ["doc_citations.pass"]),
    ("prevalidation", [
        "prevalidation.ok", "prevalidation.admission_ready", "prevalidation.compile_mode",
        "prevalidation.script_sha256", "prevalidation.prereg_sha256",
    ]),
    ("gpu_gate_receipt", [
        "gpu_gate_receipt.exit_code", "gpu_gate_receipt.samples_n",
        "gpu_gate_receipt.psi_mem_avg10_max", "gpu_gate_receipt.mem_available_min_gib",
        "gpu_gate_receipt.gpu_busy_pct.mean", "gpu_gate_receipt.gpu_active_ratio",
        "gpu_gate_receipt.flags",
    ]),
]

ASSEMBLY_INPUT_GROUPS = [
    ("parity_phase", [
        "parity_phase.ok", "parity_phase.pack_sha256", "parity_phase.model_config.model_type",
        "parity_phase.fixed_prompt.ids", "parity_phase.fixed_prompt.sha256", "parity_phase.setup_s",
        "parity_phase.threads", "parity_phase.prefill.ok", "parity_phase.prefill.executed",
        "parity_phase.prefill.finite_exl3", "parity_phase.prefill.finite_bf16",
        "parity_phase.prefill.repeat_bitwise", "parity_phase.prefill.token_parity",
        "parity_phase.prefill.logits_rel", "parity_phase.prefill.logits_rel_tol",
        "parity_phase.prefill.accept_mode", "parity_phase.prefill.matrices",
        "parity_phase.prefill.expected_matrices", "parity_phase.prefill.dequant_calls",
        "parity_phase.prefill.gemm_calls", "parity_phase.prefill.scheduled_rows",
        "parity_phase.prefill.tokens_exl3", "parity_phase.prefill.tokens_bf16",
        "parity_phase.prefill.probe_negctls.ok", "parity_phase.prefill.probe_negctls.runtime",
        "parity_phase.prefill.probe_negctls.planted",
    ]),
    ("planted_phase", [
        "planted_phase.ok", "planted_phase.planted", "planted_phase.parity_planted",
    ]),
    ("measure_phase", [
        "measure_phase.ok", "measure_phase.probe_rc", "measure_phase.pack_sha256",
        "measure_phase.selection_sha256", "measure_phase.model_config.model_type",
        "measure_phase.fixed_prompt.ids", "measure_phase.perf_prompt.ids",
        "measure_phase.perf_prompt.graph_steps", "measure_phase.setup_s", "measure_phase.threads",
        "measure_phase.probe.ok", "measure_phase.probe.kind", "measure_phase.probe.graph.graph_steps",
        "measure_phase.probe.cached.graph_steps", "measure_phase.probe.measure.graph_steps",
        "measure_phase.probe.negctls.ok",
    ]),
    ("isolation_phase", [
        "isolation_phase.driver_owned", "isolation_phase.phase_scope",
        "isolation_phase.covered_phases", "isolation_phase.isolation_verified",
        "isolation_phase.cleanup_verified", "isolation_phase.hud_paused", "isolation_phase.hud_restored",
        "isolation_phase.enter_rc", "isolation_phase.status_rc", "isolation_phase.targets_clear",
        "isolation_phase.hud_stop_rc", "isolation_phase.exit_rc", "isolation_phase.hud_start_rc",
        "isolation_phase.stopped_services", "isolation_phase.window_ack", "isolation_phase.utc",
    ]),
    ("prevalidation_phase", [
        "prevalidation_phase.ok", "prevalidation_phase.admission_ready",
        "prevalidation_phase.compile_mode", "prevalidation_phase.script_sha256",
        "prevalidation_phase.prereg_sha256",
    ]),
    ("gpu_gate_phase", [
        "gpu_gate_phase.exit_code", "gpu_gate_phase.samples_n",
        "gpu_gate_phase.psi_mem_avg10_max", "gpu_gate_phase.mem_available_min_gib",
        "gpu_gate_phase.gpu_busy_pct.mean", "gpu_gate_phase.gpu_active_ratio",
        "gpu_gate_phase.flags",
    ]),
]


def assembly_contract_groups():
    return list(ASSEMBLY_REC_GROUPS) + list(ASSEMBLY_INPUT_GROUPS)


def _contract_get(obj, dotted):
    cur = obj
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return False, None
        cur = cur[part]
    return True, cur


def assembly_contract_check(rec, V, inputs):
    """Fail-closed block-presence sweep over every assembled block + raw phase block, then validator call."""
    missing = []
    block_ok = {}
    for name, paths in ASSEMBLY_REC_GROUPS:
        good = True
        for path in paths:
            present, val = _contract_get(rec, path)
            if not present or val is None:
                missing.append(path)
                good = False
        block_ok[name] = good
    for name, paths in ASSEMBLY_INPUT_GROUPS:
        good = True
        for path in paths:
            present, val = _contract_get(inputs, path)
            if not present or val is None:
                missing.append(path)
                good = False
        block_ok[name] = good
    vok, verrs = V.validate_gate_receipt_obj(rec)
    total = len(ASSEMBLY_REC_GROUPS) + len(ASSEMBLY_INPUT_GROUPS)
    validated = sum(1 for v in block_ok.values() if v)
    return {
        "ok": bool(not missing and vok),
        "blocks_validated": validated,
        "blocks_total": total,
        "blocks": block_ok,
        "missing_paths": missing,
        "missing_messages": [f"assemble: {p} missing" for p in missing],
        "validator_ok": bool(vok),
        "validator_errors": list(verrs),
    }


def driver_self_check(rec, V):
    """Fail-closed driver-side self-check of assembled blocks (catches dropped probe fields before validator)."""
    errs = []
    g = rec.get("graph") if isinstance(rec.get("graph"), dict) else {}
    c = rec.get("cached") if isinstance(rec.get("cached"), dict) else {}
    if g.get("graph_steps") != V.GRAPH_STEPS:
        errs.append(f"graph.graph_steps {g.get('graph_steps')!r} != probe frozen {V.GRAPH_STEPS}")
    if c.get("graph_steps") != V.GRAPH_STEPS:
        errs.append(f"cached.graph_steps {c.get('graph_steps')!r} != probe frozen {V.GRAPH_STEPS}")
    return {"ok": not errs, "errors": errs}


def assemble_gate_receipt(gate_out, root, prevalidation_path):
    sys.path.insert(0, str(root / "tools"))
    import exl3_lfm3_realprefill as B
    import exl3_lfm3_graph_replay_cached_decode_perf_r3 as V
    par = load_json(pathlib.Path(gate_out) / "parity_phase.json") or {}
    meas = load_json(pathlib.Path(gate_out) / "exl3_lfm3_graph_replay_cached_decode_perf_r3_measure.json") or {}
    pl = load_json(pathlib.Path(gate_out) / "planted_phase.json") or {}
    iso = load_json(pathlib.Path(gate_out) / "isolation.json") or {}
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
    numeric["setup_s"] = par.get("setup_s")
    numeric["threads"] = par.get("threads")
    rt = ((numeric.get("probe_negctls") or {}).get("runtime")) or []
    rt_ok = _runtime_ok(rt, B.RUNTIME_NEGCTLS)
    parity_pl = pl.get("parity_planted") or []
    pp_ok = _planted_ok(parity_pl, B.PLANTED_NEGCTLS)
    numeric["probe_negctls"] = {"ok": bool(rt_ok and pp_ok), "runtime": rt, "planted": parity_pl}

    probe = meas.get("probe") or {}
    probe_g = probe.get("graph") if isinstance(probe.get("graph"), dict) else {}
    graph_pl = pl.get("planted") or []
    graph_pl_ok = _planted_ok(graph_pl, V.PLANTED_NEGCTLS)
    probe_rt = (probe.get("negctls") or {}).get("cases") or []
    probe_rt_ok = _runtime_ok(probe_rt, V.RUNTIME_NEGCTLS)
    measure_ok = bool(meas.get("ok") is True and probe.get("ok") is True and meas.get("probe_rc") == 0 and
                      probe_rt_ok and graph_pl_ok)
    graph = {
        "ok": measure_ok, "mode": "MEASURE", "isolation_verified": bool(iso.get("isolation_verified") is True),
        "setup_s": probe.get("setup_s"), "threads": probe.get("threads"),
        "setup": probe.get("setup"),
        "matrices": (probe.get("selection") or {}).get("matrices"),
        "elapsed_s": probe_g.get("elapsed_s"),
        "node_cap": probe_g.get("node_cap"), "hang_guard_nodes": probe_g.get("hang_guard_nodes"),
        "chunk_target": probe_g.get("chunk_target"),
        "graph_steps": probe_g.get("graph_steps"),
        "planned_nodes": probe_g.get("planned_nodes"), "planned_chunks": probe_g.get("planned_chunks"),
        "captured_nodes": probe_g.get("captured_nodes"),
        "capture_safe": probe_g.get("capture_safe"),
        "nodes_within_cap": probe_g.get("nodes_within_cap"),
        "node_guard_ok": probe_g.get("node_guard_ok"),
        "graph_nodes_query_ok": probe_g.get("graph_nodes_query_ok"),
        "graph_instantiate_ok": probe_g.get("graph_instantiate_ok"),
        "pointer_stability_verified": probe_g.get("pointer_stability_verified"),
        "scheduled_blobs_ok": probe_g.get("scheduled_blobs_ok"),
        "eager_vs_replay_bitwise": probe_g.get("eager_vs_replay_bitwise"),
        "replay_repeat_bitwise": probe_g.get("replay_repeat_bitwise"),
        "eager_repeat_bitwise": probe_g.get("eager_repeat_bitwise"),
        "replay_repeats": probe_g.get("replay_repeats"),
        "capture_zone": probe_g.get("capture_zone"),
        "hooks": probe_g.get("hooks"),
        "parity": probe.get("parity"),
        "cached": probe.get("cached"),
        "probe": {"ok": probe.get("ok"), "rc": meas.get("probe_rc"),
                  "checks": probe.get("checks"), "failed": probe.get("failed")},
        "probe_negctls": {"ok": bool(probe_rt_ok and graph_pl_ok), "runtime": probe_rt, "planted": graph_pl},
    }
    prereg_sha = sha256_file(root / PREREG_REL) if (root / PREREG_REL).is_file() else None
    rec = {
        "ok": bool(par.get("ok") is True and measure_ok and numeric.get("ok") is True and
                   iso.get("isolation_verified") is True and iso.get("cleanup_verified") is True),
        "gate": V.EXPECTED_GATE,
        "prereg_sha256": prereg_sha,
        "mode": "MEASURE", "pass_class": "MEASURE", "throughput_claims": True,
        "model_config": meas.get("model_config") or par.get("model_config"),
        "fixed_prompt": meas.get("fixed_prompt") or par.get("fixed_prompt"),
        "perf_prompt": meas.get("perf_prompt"),
        "pack_sha256": meas.get("pack_sha256") or par.get("pack_sha256"),
        "selection_sha256": meas.get("selection_sha256"),
        "graph": graph,
        "cached": probe.get("cached"),
        "measure": probe.get("measure"),
        "numeric_parity": numeric,
        "isolation_verified": bool(iso.get("isolation_verified") is True),
        "isolation": {
            "driver_owned": True, "phase_scope": "parity_planted_measure",
            "covered_phases": iso.get("covered_phases") or list(GPU_PHASES),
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
            "window_ack": iso.get("window_ack", ""), "utc": iso.get("utc"),
        },
        "switches": {"pass": bool(ps.returncode == 0 and reg == 852 and ceil == 852), "registered": reg,
                     "ceiling": ceil},
        "doc_citations": {"pass": pd.returncode == 0},
        "prevalidation": {k: (pv or {}).get(k) for k in
                          ("ok", "admission_ready", "compile_mode", "script_sha256", "prereg_sha256")},
        "gpu_gate_receipt": gg,
        "outer_gpu_gate_receipt": f"{GATE}--driver-all.json",
        "outer_gpu_gate_receipt_role": OUTER_ROLE,
        "utc": now_z(),
    }
    selfcheck = driver_self_check(rec, V)
    rec["driver_self_check"] = selfcheck
    input_blocks = {
        "parity_phase": par, "planted_phase": pl, "measure_phase": meas,
        "isolation_phase": iso, "prevalidation_phase": pv or {}, "gpu_gate_phase": gg or {},
    }
    contract = assembly_contract_check(rec, V, input_blocks)
    rec["assembly_contract"] = contract
    errs = list(contract["missing_messages"]) + list(contract["validator_errors"])
    if not selfcheck["ok"]:
        errs = errs + ["driver_self_check: " + e for e in selfcheck["errors"]]
    # de-dup preserving order
    seen = set()
    errs = [e for e in errs if not (e in seen or seen.add(e))]
    rec["ok"] = bool(rec["ok"] and contract["ok"] and selfcheck["ok"])
    rec["validation_errors"] = errs
    if not contract["ok"]:
        print(f"[{GATE}] ASSEMBLY CONTRACT FAIL blocks={contract['blocks_validated']}/{contract['blocks_total']} "
              f"missing={contract['missing_paths']} validator_ok={contract['validator_ok']}", flush=True)
    else:
        print(f"[{GATE}] ASSEMBLY CONTRACT OK blocks_validated={contract['blocks_validated']}/"
              f"{contract['blocks_total']} validator_ok=true", flush=True)
    out = pathlib.Path(gate_out) / f"{GATE}-gate-receipt.json"
    out.write_text(json.dumps(rec, indent=1, sort_keys=True, allow_nan=False) + "\n")
    print(f"gate receipt={out} ok={rec['ok']} errors={rec.get('validation_errors')}")
    return out, rec["ok"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window-ack", default="")
    ap.add_argument("--stage", choices=["all", "build", "parity", "planted", "measure", "gate"], default="all")
    ap.add_argument("--work", default="")
    ap.add_argument("--gate-out", default=os.path.expanduser("~/scratch/house/node2-gpu-gates"))
    ap.add_argument("--pack", default=DEFAULT_PACK)
    ap.add_argument("--prevalidation-receipt", default="")
    ap.add_argument("--node3-s1-receipt", default="")
    ap.add_argument("--prevalidate", action="store_true")
    ap.add_argument("--psi-abort", type=float, default=5.0)
    ap.add_argument("--mem-abort-gib", type=float, default=2.0)
    ap.add_argument("--keep-work", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    root = ROOT
    work = a.work or f"/tmp/exl3_lfm3_graph_replay_cached_decode_perf_r3_{os.getpid()}"
    gate_out = os.path.abspath(os.path.expanduser(a.gate_out))
    phases = ["build", "parity", "planted", "measure", "gate"] if a.stage == "all" else [a.stage]
    plan = build_plan(root, pathlib.Path(work), gate_out, a.pack)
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
            p = run_prevalidate(root, pathlib.Path(work), gate_out, a.pack, aborter, a.window_ack,
                                a.node3_s1_receipt)
            return 0 if p else 1
        if "build" in phases:
            rc = run_wrapped("build", "build", 1800, plan["commands"]["build"], gate_out, aborter)
            gok, gmsg = validate_gpu_receipt(gate_out, "build")
            if rc != 0 or not gok or aborter.aborted:
                print(f"[{GATE}] phase=build FAILED rc={rc} {gmsg} {aborter.aborted}", flush=True)
                return 1
        gpu_phases = [ph for ph in phases if ph in GPU_PHASES]
        if gpu_phases:
            results, iso = run_gpu_isolated(gate_out, a.window_ack, plan, gpu_phases, aborter)
            if iso.get("isolation_verified") is not True or iso.get("cleanup_verified") is not True:
                print(f"[{GATE}] isolation FAILED verified={iso.get('isolation_verified')} "
                      f"cleanup={iso.get('cleanup_verified')}", flush=True)
                return 1
            for ph in gpu_phases:
                r = results.get(ph) or {}
                if r.get("rc") != 0 or r.get("gpu_ok") is not True or aborter.aborted:
                    print(f"[{GATE}] phase={ph} FAILED rc={r.get('rc')} {r.get('gpu_msg')} "
                          f"{aborter.aborted}", flush=True)
                    return 1
        if "gate" in phases:
            rc = run_wrapped("gate", "script", 300, plan["commands"]["gate"], gate_out, aborter)
            gok, gmsg = validate_gpu_receipt(gate_out, "gate")
            if rc != 0 or not gok or aborter.aborted:
                print(f"[{GATE}] phase=gate FAILED rc={rc} {gmsg} {aborter.aborted}", flush=True)
                return 1
            out, ok = assemble_gate_receipt(gate_out, root, a.prevalidation_receipt)
            return 0 if ok else 1
        return 0
    finally:
        aborter.finish()
        if not a.keep_work:
            shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
