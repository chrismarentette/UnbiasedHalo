#!/usr/bin/env python3
"""Node2/gfx1151 build+bench PREREG runner for the Wave32 EXL3 kernel (card 726569 w2c-g5-margin-r3).

Runs ON node2 inside an orchestrator-approved exclusive window; `--dry-run` prints the wrapper plan from any host
without compiling or touching the GPU. Every phase is wrapped by the mandatory `node2-run.py` + `gpu_gate.py`
instrumentation and emits GPU/VRAM/GTT/MemAvailable/PSI receipts under --gate-out; the runner then emits the
gpu_gate report table. A monitor thread aborts a phase if node2 PSI memory avg10 > --psi-abort or MemAvailable
falls below --mem-abort-gib; the /tmp work dir is torn down by default (--keep-work keeps it).

Phases (PHASE names used with gpu_gate.py):
  kernel-build: hipcc gfx1151 compile of src/kernels/exl3_wave32.cu + parity/bench tests; resource gate via
              tools/amd_audit/fatbin_triage.py on the compiled host .hip_fatbin (VGPR/SGPR/0 spills/dynamic stack/
              wave32 mode) plus device assembly parse (ScratchSize, spills, VGPR<=64); fail-closed if unparsed.
  parity      : run tests/hip/exl3_wave32_parity (G1 shape/codebook K=1..8 + rectangular, G2 T=4==T=1 bitwise,
              G3 reconstruct hook, G4 negative controls).
  microbench  : run tests/hip/exl3_wave32_bench (protocol v2 paired-median: 7 alternating-order paired reps of
              30-iter GEMV vs 30-iter same-buffer stream read, 4096-byte aligned fixed buffers/seed); PREREG perf
              gate T=1 large-matrix median GB/s >= 0.85 * median stream GB/s AND median per-rep ratio >= 0.85,
              with per-kernel spread <= 0.05 (fail-closed if unstable); QFN 2560x640 L2 and T=4 rows recorded.

Approved-window invocation (outer SSH timeout mandatory; the runner invokes node2-run+gpu_gate per phase):
  ssh node2 'timeout --kill-after=5 1800 python3 <worktree>/tools/exl3_wave32_node2_prereg.py \
      --window-ack <GO-id> --stage all --work /tmp/exl3_w32_node2'
"""
from __future__ import annotations

import argparse
import datetime as _dt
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

PREREG = {
    "card": "726569",
    "workstream": "w2c-g5-margin-r3",
    "arch": "gfx1151",
    "geom": "wave32 tile16x16 block256(8 waves) outputs128 band",
    "instrumentation": "node2-run.py + gpu_gate.py --gate exl3-w2 --phase {kernel-build,parity,microbench}"
                       " --out ~/scratch/house/node2-gpu-gates; report table emitted",
    "abort": "phase monitor aborts if PSI memory avg10 > 5.0 or MemAvailable < 2.0 GiB",
    "teardown": "/tmp work dir removed at exit unless --keep-work; receipts copied to --gate-out",
    "gates": {
        "G0_build": "gfx1151 hipcc compile clean; fatbin_triage all wave32 kernels wave32=true, VGPR<=64, "
                    "VGPR spills==0, SGPR spills==0, dynamic_stack=false; assembly ScratchSize==0, VGPR<=64",
        "G1_parity": "tests/hip/exl3_wave32_parity exit 0 (K=1..8 + rectangular; dev-vs-model<=1e-3; dev-vs-ref<=5e-3)",
        "G2_verify": "T=4 outputs bitwise equal T=1 per token",
        "G3_prompt_hook": "reconstruct_inner FP16 bits exact",
        "G4_negctls": "svh*2 >0.1, trellis corrupt >1e-3, invalid shape/k2/T rejected",
        "G5_perf": "bench protocol v2 paired-median: 7 reps alternating order, 4096B-aligned fixed buffers/seed, "
                   "30-iter each; T=1 large median GB/s >= 0.85 * same-buffer stream median GB/s AND median "
                   "per-rep ratio >= 0.85, per-kernel spread <= 0.05; threshold never relaxed",
    },
}


# Frozen node3 ROCm-devkit (TheRock 7.14.1) compiled artifacts for the 726569 r3 protocol-v2 + margin kernel
# candidate (branch feat/726569-w2c-g5-margin-r3). The outer runner verifies every byte against these digests
# before any phase; any mismatch fails closed (no node2 compile).
PREBUILT_EXPECTED = {
    "exl3_wave32_parity": "d557e0418e646fe8e2579a8573e6f8713c9522ec2869ce3b970367d011d7d4b0",
    "exl3_wave32_bench": "3f72df3ca41edd101d645ce37316994b969dabc4b2e870aa7c08edbb7fd38ee0",
    "exl3_wave32_device.s": "3b178997c27d0c05f953555150700e81d500dd487e0de3ac644d54da49bcfe35",
    "fatbin_wave32.json": "908f7246cd2aae7549317892842735589f36a41efae26edeb416579ae6492e18",
}
PREBUILT_FILES = ("exl3_wave32_parity", "exl3_wave32_bench", "exl3_wave32_device.s",
                  "fatbin_wave32.json", "BUILD_RECEIPT")


def sha256_file(path: pathlib.Path) -> str | None:
    try:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


def evaluate_prebuilt_dir(path: pathlib.Path, expected: dict | None = None) -> dict:
    """Fail-closed hash + resource receipt check for the frozen node3 prebuilt artifact directory."""
    exp = PREBUILT_EXPECTED if expected is None else expected
    path = pathlib.Path(path)
    sha = {}
    missing, mismatched = [], []
    for name, want in exp.items():
        f = path / name
        if not f.is_file():
            missing.append(name)
            sha[name] = None
            continue
        got = sha256_file(f)
        sha[name] = got
        if got != want:
            mismatched.append({"name": name, "expected": want, "actual": got})
    checks = {"files_present": not missing, "sha256_exact": not mismatched}
    checks["build_receipt_present"] = (path / "BUILD_RECEIPT").is_file()
    fatbin_ev, asm_ev, receipt = {}, {}, ""
    if not missing and not mismatched:
        try:
            receipt = (path / "BUILD_RECEIPT").read_text(errors="replace")
        except OSError:
            receipt = ""
        checks["build_receipt_kit"] = ("kit=TheRock-7.14.1" in receipt and "source_rev=" in receipt)
        try:
            fb = json.loads((path / "fatbin_wave32.json").read_text())
        except (OSError, json.JSONDecodeError):
            fb = None
        fatbin_ev = evaluate_fatbin_receipt(fb)
        try:
            asm_text = (path / "exl3_wave32_device.s").read_text(errors="replace")
        except OSError:
            asm_text = ""
        asm_res = parse_resources(asm_text)
        asm_ev = evaluate_asm_resources(asm_res)
        checks["fatbin_gate"] = bool(fatbin_ev.get("ok"))
        checks["assembly_gate"] = bool(asm_ev.get("ok"))
    ok = all(bool(v) for v in checks.values()) and not missing and not mismatched
    return {"ok": ok, "dir": str(path), "sha256": sha, "expected": exp, "missing": missing,
            "mismatched": mismatched, "checks": checks, "fatbin_eval": fatbin_ev, "asm_eval": asm_ev}


def stage_prebuilt(src_dir: pathlib.Path, work: pathlib.Path) -> list[str]:
    copied = []
    work.mkdir(parents=True, exist_ok=True)
    for name in PREBUILT_FILES:
        src = pathlib.Path(src_dir) / name
        if src.is_file():
            dst = work / name
            shutil.copy2(src, dst)
            copied.append(str(dst))
    return copied


# ---------------------------------------------------------------- host sensors / window checks
def _read_first(paths):
    for p in paths:
        try:
            with open(p) as f:
                return f.read().strip()
        except OSError:
            pass
    return None


def read_psi_mem_avg10() -> float | None:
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


def read_mem_available_gib() -> float | None:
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


def resolve_rocm(explicit: str | None) -> str:
    if explicit:
        return explicit
    env = os.environ.get("ROCM_PATH") or os.environ.get("HIP_PATH")
    if env:
        return env
    for cand in (os.path.expanduser("~/rocm/install"), "/opt/rocm/core-10.2", "/opt/rocm"):
        if os.path.isdir(cand):
            return cand
    return os.path.expanduser("~/rocm/install")


def resolve_tool(rocm: str, names: list[str]) -> str | None:
    for rel in names:
        cand = os.path.join(rocm, rel)
        if os.path.isfile(cand):
            return cand
    return None


# ---------------------------------------------------------------- resource parsing (fail-closed)
def _int_any(patterns: list[str], text: str) -> int | None:
    for pat in patterns:
        m = re.search(pat, text, re.I)
        if m:
            for g in m.groups():
                if g is not None:
                    return int(g)
    return None


def _parse_asm_block(name: str, block: str) -> dict:
    vgpr = _int_any([
        r"\.?vgpr_count\s*[:=]?\s*(\d+)",
        r"(?:Total\s+)?Num\s+VGPRs?\s*[:=]?\s*(\d+)",
        r"uses\s+(\d+)\s+VGPRs?",
    ], block)
    sgpr = _int_any([
        r"\.?sgpr_count\s*[:=]?\s*(\d+)",
        r"(?:Total\s+)?Num\s+SGPRs?\s*[:=]?\s*(\d+)",
        r"uses\s+\d+\s+VGPRs?\s*[,\s]+(\d+)\s+SGPRs?",
    ], block)
    vspill = _int_any([
        r"\.?vgpr_spill_count\s*[:=]?\s*(\d+)",
        r"(\d+)\s+VGPR\s+spills?",
    ], block)
    sspill = _int_any([
        r"\.?sgpr_spill_count\s*[:=]?\s*(\d+)",
        r"(\d+)\s+SGPR\s+spills?",
    ], block)
    scratch = _int_any([
        r"\.?private_segment_fixed_size\s*[:=]?\s*(\d+)",
        r"ScratchSize\s*[:=]?\s*(\d+)",
        r"Scratch\s*[:=]?\s*(\d+)",
    ], block)
    lds = _int_any([
        r"\.?group_segment_fixed_size\s*[:=]?\s*(\d+)",
        r"LDS_Size\s*[:=]?\s*(\d+)",
    ], block)
    dyn_m = re.search(r"\.?uses_dynamic_stack\s*[:=]\s*(true|false)", block, re.I)
    dynamic_stack = (dyn_m.group(1).lower() == "true") if dyn_m else None
    wg_m = re.search(r"\.?workgroup_processor_mode\s*[:=]\s*(\d+)", block, re.I)
    wave32 = (int(wg_m.group(1)) == 1) if wg_m else None
    missing = []
    if vgpr is None:
        missing.append("vgpr")
    if sgpr is None:
        missing.append("sgpr")
    if scratch is None:
        missing.append("scratch")
    if vspill is None and scratch is None:
        missing.append("vgpr_spill")
    if sspill is None and scratch is None:
        missing.append("sgpr_spill")
    if wave32 is None:
        missing.append("wave32")
    if dynamic_stack is None:
        missing.append("dynamic_stack")
    return {
        "name": name,
        "vgpr": vgpr,
        "sgpr": sgpr,
        "vgpr_spills": vspill,
        "sgpr_spills": sspill,
        "scratch_bytes": scratch,
        "dynamic_stack": dynamic_stack,
        "wave32": wave32,
        "lds": lds,
        "missing": missing,
        "complete": not missing,
    }


def parse_resources(asm_text: str, diag_text: str = "") -> dict:
    """Parse AMDGPU device assembly metadata and/or clang resource remarks, fail-closed on missing fields.

    Handles:
      * AMDGPU metadata YAML blocks (.name + .vgpr_count/.sgpr_count/.vgpr_spill_count/.sgpr_spill_count/
        .private_segment_fixed_size/.uses_dynamic_stack/.workgroup_processor_mode);
      * assembly comment lines (`; Num VGPRs: N`, `; Num SGPRs: N`, `; ScratchSize: N`) per function;
      * -Rpass-analysis=kernel-resource-usage remark text.
    Returns measured=False/complete=False if fields cannot be parsed rather than silently defaulting to 0.
    """
    kernels: list[dict] = []
    text = asm_text or ""

    # Pass A: metadata blocks delimited by .name / amdhsa entries, each block containing a wave32 symbol.
    for m in re.finditer(r"(\.name\s*:\s*['\"]?([A-Za-z0-9_.$-]*wave32_[A-Za-z0-9_$.]+)['\"]?)", text):
        start = m.start()
        next_m = re.search(r"\n\s{0,4}- ", text[m.end():])
        end = m.end() + (next_m.start() if next_m else 4000)
        block = text[start:end]
        ent = _parse_asm_block(m.group(2), block)
        kernels.append(ent)

    # Pass B: assembly function symbol blocks with comment-style resource annotations.
    sym_re = re.compile(r"^[^\n]*?([A-Za-z0-9_.$-]*wave32_(?:gemv|reconstruct)[A-Za-z0-9_$.]*)\s*:", re.M)
    syms = list(sym_re.finditer(text))
    for i, m in enumerate(syms):
        start = m.start()
        end = syms[i + 1].start() if i + 1 < len(syms) else min(len(text), m.end() + 6000)
        ent = _parse_asm_block(m.group(1), text[start:end])
        if ent["vgpr"] is not None or ent["scratch_bytes"] is not None:
            kernels.append(ent)

    # Pass C: -Rpass-analysis=kernel-resource-usage diagnostics.
    if not kernels and diag_text:
        # Gather one diagnostic window per wave32 function mention.
        for m in re.finditer(r"([A-Za-z0-9_$.]*wave32_(?:gemv|reconstruct)[A-Za-z0-9_$.]*)", diag_text):
            win = diag_text[max(0, m.start() - 160):m.end() + 500]
            ent = _parse_asm_block(m.group(1), win)
            if ent["vgpr"] is not None:
                kernels.append(ent)

    # De-duplicate by name, merging non-None fields; retain worst-case spills/scratch/vgpr.
    dedup: dict[str, dict] = {}
    for k in kernels:
        prev = dedup.get(k["name"])
        if prev is None:
            dedup[k["name"]] = k
            continue
        for f in ("vgpr", "sgpr", "vgpr_spills", "sgpr_spills", "scratch_bytes", "lds"):
            a, b = prev.get(f), k.get(f)
            prev[f] = b if a is None else a if b is None else max(a, b)
        for f in ("dynamic_stack", "wave32"):
            if prev.get(f) is None:
                prev[f] = k.get(f)
            elif k.get(f) is not None:
                prev[f] = bool(prev[f]) or bool(k[f])
        prev["missing"] = [f for f in prev["missing"] if f in k["missing"]]
        prev["complete"] = not prev["missing"]
    ks = list(dedup.values())
    measured = bool(ks)
    complete = measured and all(k["complete"] for k in ks)
    missing = sorted({m for k in ks for m in k["missing"]})
    return {
        "kernels": ks,
        "max_vgpr": max((k["vgpr"] for k in ks if k["vgpr"] is not None), default=None),
        "max_sgpr": max((k["sgpr"] for k in ks if k["sgpr"] is not None), default=None),
        "max_vgpr_spills": None if not complete else max(
            (k["vgpr_spills"] if k["vgpr_spills"] is not None else 0) for k in ks),
        "max_sgpr_spills": None if not complete else max(
            (k["sgpr_spills"] if k["sgpr_spills"] is not None else 0) for k in ks),
        "max_scratch_bytes": None if not complete else max(
            (k["scratch_bytes"] if k["scratch_bytes"] is not None else 0) for k in ks),
        "any_dynamic_stack": any(k["dynamic_stack"] is True for k in ks),
        "all_wave32": all(k["wave32"] is True for k in ks) if measured and all(
            k["wave32"] is not None for k in ks) else None,
        "n_kernels": len(ks),
        "measured": measured,
        "complete": complete,
        "missing": missing,
    }


def evaluate_asm_resources(res: dict, max_vgpr: int = 64) -> dict:
    if not res.get("measured") or not res.get("complete"):
        return {"ok": False, "reason": "unparsed_or_incomplete", "details": res}
    checks = {
        "measured_complete": True,
        "vgpr_le_64": res["max_vgpr"] is not None and res["max_vgpr"] <= max_vgpr,
        "vgpr_spills_zero": res["max_vgpr_spills"] == 0,
        "sgpr_spills_zero": res["max_sgpr_spills"] == 0,
        "scratch_zero": res["max_scratch_bytes"] == 0,
        "no_dynamic_stack": res["any_dynamic_stack"] is False,
        "wave32": res["all_wave32"] is True,
    }
    return {"ok": all(checks.values()), "checks": checks, "details": res}


def evaluate_fatbin_receipt(obj: dict, max_vgpr: int = 64) -> dict:
    """Fail-closed gate over fatbin_triage.py --json output (real .hip_fatbin AMDGPU notes metadata)."""
    if not isinstance(obj, dict) or obj.get("tool") != "fatbin_triage":
        return {"ok": False, "reason": "not_fatbin_triage_receipt"}
    kernels = [k for k in obj.get("kernels", [])
               if re.search(r"wave32_(gemv|reconstruct)", k.get("name", ""))]
    if not kernels:
        return {"ok": False, "reason": "no_wave32_kernels_in_fatbin_receipt"}
    missing = []
    for k in kernels:
        for f in ("vgpr", "vgpr_spill", "sgpr_spill", "wave32", "dynamic_stack"):
            if f not in k or k.get(f) is None:
                missing.append(f"{k.get('name')}:{f}")
    if missing:
        return {"ok": False, "reason": "missing_fields", "missing": missing}
    vgpr = max(int(k["vgpr"]) for k in kernels)
    vspill = max(int(k["vgpr_spill"]) for k in kernels)
    sspill = max(int(k["sgpr_spill"]) for k in kernels)
    dyn = any(bool(k["dynamic_stack"]) for k in kernels)
    wave32_ok = all(bool(k["wave32"]) for k in kernels)
    lds = max(int(k.get("lds", 0)) for k in kernels)
    checks = {
        "vgpr_le_64": vgpr <= max_vgpr,
        "vgpr_spills_zero": vspill == 0,
        "sgpr_spills_zero": sspill == 0,
        "no_dynamic_stack": not dyn,
        "wave32_mode": wave32_ok,
    }
    return {
        "ok": all(checks.values()),
        "checks": checks,
        "max_vgpr": vgpr,
        "max_vgpr_spill": vspill,
        "max_sgpr_spill": sspill,
        "max_lds": lds,
        "n_kernels": len(kernels),
        "kernels": [{"name": k["name"], "vgpr": k["vgpr"], "sgpr": k.get("sgpr"),
                     "vgpr_spill": k["vgpr_spill"], "sgpr_spill": k["sgpr_spill"],
                     "wave32": k["wave32"], "dynamic_stack": k["dynamic_stack"], "lds": k.get("lds")}
                    for k in kernels],
    }


# ---------------------------------------------------------------- commands
def build_cmds(root: pathlib.Path, work: pathlib.Path, hipcc: str, rocm: str) -> dict:
    inc = ["-I", str(root / "include"), "-I", str(root / "include/strata/hip_compat"),
           "-I", str(root / "tests/kernels")]
    common = [hipcc, "--offload-arch=gfx1151", "-O3", "-std=c++17", "-ffp-contract=off",
              "-Wno-unknown-pragmas"] + inc
    src = [str(root / "src/kernels/exl3_wave32.cu")]
    parity = common + src + [str(root / "tests/hip/exl3_wave32_parity.cu"), "-o", str(work / "exl3_wave32_parity")]
    bench = common + src + [str(root / "tests/hip/exl3_wave32_bench.cu"), "-o", str(work / "exl3_wave32_bench")]
    res_asm = [hipcc, "--offload-arch=gfx1151", "-O3", "-std=c++17", "-ffp-contract=off",
               "--cuda-device-only", "-S", "-x", "hip", str(root / "src/kernels/exl3_wave32.cu"),
               "-o", str(work / "exl3_wave32_device.s"), "-Rpass-analysis=kernel-resource-usage"] + inc
    clangpp = resolve_tool(rocm, ["lib/llvm/bin/clang++", "llvm/bin/clang++", "bin/amdclang++"])
    fallback = None
    if clangpp:
        fallback = [clangpp, "-O3", "-std=c++17", "-ffp-contract=off", f"--rocm-path={rocm}",
                    "--offload=amdgcn-amd-amdhsa", "--offload-arch=gfx1151", "--cuda-device-only", "-x", "hip",
                    "-S", str(root / "src/kernels/exl3_wave32.cu"), "-o", str(work / "exl3_wave32_device.s"),
                    "-Rpass-analysis=kernel-resource-usage", "-include", "cuda_runtime.h"] + inc
    llvm_bin = resolve_tool(rocm, ["lib/llvm/bin/llvm-readelf", "llvm/bin/llvm-readelf"])
    fatbin = [sys.executable, str(root / "tools/amd_audit/fatbin_triage.py"), str(work / "exl3_wave32_parity"),
              "--filter", "wave32", "--require-clean", "wave32_(gemv|reconstruct)",
              "--json", str(work / "fatbin_wave32.json")]
    if llvm_bin:
        fatbin += ["--llvm-bin", str(pathlib.Path(llvm_bin).parent)]
    return {"parity": parity, "bench": bench, "resource_asm": res_asm, "resource_asm_fallback": fallback,
            "fatbin_triage": fatbin}


def wrapper_command(root: pathlib.Path, work: pathlib.Path, rocm: str, hipcc: str, gate: str,
                    gate_out: pathlib.Path, phase: str, timeout: int, window_ack: str,
                    prebuilt_dir: pathlib.Path | None = None) -> list[str]:
    """The mandatory node2-run.py + gpu_gate.py wrapper around one internal phase."""
    jigs = pathlib.Path(os.path.expanduser("~/house/jigs"))
    node2_run = jigs / "node2-run.py"
    gpu_gate = jigs / "gpu_gate.py"
    mode = "build" if phase == "kernel-build" else "bench"
    inner_timeout = max(60, timeout - 30)
    inner = ["env", "EXL3_W32_WRAPPED=1", sys.executable, str(pathlib.Path(__file__).resolve()),
             "--internal-phase", phase, "--root", str(root), "--work", str(work),
             "--rocm", rocm, "--hipcc", hipcc, "--timeout", str(inner_timeout),
             "--window-ack", window_ack,
             "--phase-json", str(work / f"phase_{phase}.json")]
    if prebuilt_dir is not None:
        inner += ["--prebuilt-dir", str(prebuilt_dir)]
    gate_cmd = [sys.executable, str(gpu_gate), "--gate", gate, "--phase", phase,
                "--out", str(gate_out), "--"] + inner
    return [sys.executable, str(node2_run), "--mode", mode, "--max-jobs", "4",
            "--timeout", str(timeout), "--"] + gate_cmd


def run_cmd(cmd: list[str], cwd: pathlib.Path, timeout: int) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True, timeout=timeout)


def write_phase_json(path: pathlib.Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + "\n")


# ---------------------------------------------------------------- internal phase bodies
def internal_kernel_build(a, root: pathlib.Path, work: pathlib.Path) -> int:
    out = {"phase": "kernel-build", "ok": False, "gates": {}}
    if getattr(a, "prebuilt_dir", None):
        src = pathlib.Path(a.prebuilt_dir).resolve()
        ev = evaluate_prebuilt_dir(src)
        staged = stage_prebuilt(src, work)
        out["gates"]["prebuilt_manifest"] = ev
        out["gates"]["staged"] = staged
        out["ok"] = bool(ev.get("ok") and len(staged) == len(PREBUILT_FILES))
        print(f"PREBUILT RESOURCE GATE: ok={out['ok']} checks={ev.get('checks')} "
              f"missing={ev.get('missing')} mismatched={[m['name'] for m in ev.get('mismatched', [])]}")
        write_phase_json(pathlib.Path(a.phase_json), out)
        return 0 if out["ok"] else 1
    cmds = build_cmds(root, work, a.hipcc, a.rocm)
    # 1) compile parity + bench binaries
    for name in ("parity", "bench"):
        r = run_cmd(cmds[name], root, a.timeout)
        out["gates"][f"build_{name}"] = {"cmd": cmds[name], "rc": r.returncode,
                                         "stderr_tail": r.stderr[-2000:]}
        if r.returncode != 0:
            print(f"BUILD FAILED ({name}):\n" + r.stderr[-4000:], file=sys.stderr)
            write_phase_json(pathlib.Path(a.phase_json), out)
            return 1
    # 2) fatbin_triage on the real compiled host .hip_fatbin
    ft = cmds["fatbin_triage"]
    r = run_cmd(ft, root, a.timeout)
    receipt = None
    jp = work / "fatbin_wave32.json"
    if jp.exists():
        try:
            receipt = json.loads(jp.read_text())
        except json.JSONDecodeError as e:
            receipt = {"_parse_error": str(e)}
    fb_eval = evaluate_fatbin_receipt(receipt) if receipt is not None else {"ok": False,
                                                                            "reason": "no_receipt"}
    out["gates"]["fatbin_triage"] = {"cmd": ft, "rc": r.returncode, "stdout_tail": r.stdout[-2000:],
                                     "stderr_tail": r.stderr[-2000:], "evaluation": fb_eval}
    # 3) device assembly / Rpass resource parse (ScratchSize + VGPR cross-check)
    res_cmd = cmds["resource_asm"]
    rr = run_cmd(res_cmd, root, a.timeout)
    asm_file = work / "exl3_wave32_device.s"
    asm_text = asm_file.read_text(errors="replace") if asm_file.exists() else ""
    res = parse_resources(asm_text, rr.stderr + "\n" + rr.stdout)
    if not (res["measured"] and res["complete"]) and cmds.get("resource_asm_fallback"):
        res_cmd = cmds["resource_asm_fallback"]
        rr = run_cmd(res_cmd, root, a.timeout)
        asm_text = asm_file.read_text(errors="replace") if asm_file.exists() else ""
        res = parse_resources(asm_text, rr.stderr + "\n" + rr.stdout)
    asm_eval = evaluate_asm_resources(res)
    out["gates"]["assembly_resources"] = {"cmd": res_cmd, "rc": rr.returncode, "evaluation": asm_eval,
                                          "diag_tail": (rr.stderr + rr.stdout)[-3000:]}
    ok = bool(fb_eval.get("ok") and asm_eval.get("ok") and r.returncode == 0)
    out["ok"] = ok
    print(f"RESOURCE GATE fatbin: ok={fb_eval.get('ok')} {json.dumps({k: v for k, v in fb_eval.items() if k != 'kernels'})}")
    print(f"RESOURCE GATE assembly: ok={asm_eval.get('ok')} {json.dumps({k: v for k, v in asm_eval.items() if k != 'details'})}")
    if not fb_eval.get("ok") or not asm_eval.get("ok"):
        print("RESOURCE GATE FAILED (fail-closed)", file=sys.stderr)
    write_phase_json(pathlib.Path(a.phase_json), out)
    return 0 if ok else 1


def internal_parity(a, root: pathlib.Path, work: pathlib.Path) -> int:
    exe = work / "exl3_wave32_parity"
    r = run_cmd([str(exe)], root, a.timeout)
    print(r.stdout)
    if r.stderr:
        print(r.stderr, file=sys.stderr)
    out = {"phase": "parity", "ok": r.returncode == 0, "cmd": [str(exe)], "rc": r.returncode,
           "stdout_tail": r.stdout[-4000:], "stderr_tail": r.stderr[-2000:]}
    write_phase_json(pathlib.Path(a.phase_json), out)
    return 0 if r.returncode == 0 else 1


def evaluate_bench(bj, threshold: float = 0.85, max_spread: float = 0.05) -> dict:
    """Fail-closed evaluator for the v2 paired-median bench JSON (never relaxes the 0.85 threshold)."""
    if not isinstance(bj, dict):
        return {"ok": False, "reason": "missing_or_invalid_bench_json"}
    missing = []
    for f in ("ok", "bench_protocol", "threshold", "max_spread", "reps", "iters", "stream_iters",
              "alignment_bytes", "gate_ratio", "gate_median_ratio", "gate_gbs", "gate_stream_gbs",
              "gate_gbs_spread", "gate_stream_spread", "cases"):
        if f not in bj or bj.get(f) is None:
            missing.append(f)
    if missing:
        return {"ok": False, "reason": "missing_fields", "missing": missing}
    if bj.get("bench_protocol") != "v2-paired-median":
        return {"ok": False, "reason": "wrong_protocol", "bench_protocol": bj.get("bench_protocol")}
    try:
        th = float(bj["threshold"])
        ms = float(bj["max_spread"])
        gr = float(bj["gate_ratio"])
        grm = float(bj["gate_median_ratio"])
        gg = float(bj["gate_gbs"])
        gs = float(bj["gate_stream_gbs"])
        gsp = float(bj["gate_gbs_spread"])
        ssp = float(bj["gate_stream_spread"])
        reps = int(bj["reps"])
        iters = int(bj["iters"])
        siters = int(bj["stream_iters"])
        align = int(bj["alignment_bytes"])
    except (TypeError, ValueError) as e:
        return {"ok": False, "reason": f"non_numeric_field:{e}"}
    cases = bj.get("cases")
    gate_cases = [c for c in cases if isinstance(c, dict) and c.get("gate") is True] if isinstance(cases, list) else []
    gate_case = gate_cases[0] if len(gate_cases) == 1 else None
    checks = {
        "reported_ok": bj.get("ok") is True,
        "threshold_frozen": abs(th - threshold) < 1e-12,
        "max_spread_frozen": 0.0 < ms <= max_spread,
        "reps_ge_5": reps >= 5,
        "iters_ge_20": iters >= 20 and siters >= 20,
        "alignment_4096": align == 4096,
        "median_gbs_vs_stream": gg > 0.0 and gs > 0.0 and gg >= threshold * gs,
        "median_ratio_gate": grm >= threshold,
        "ratio_of_medians_gate": gr >= threshold,
        "gbs_spread_ok": 0.0 <= gsp <= max_spread,
        "stream_spread_ok": 0.0 <= ssp <= max_spread,
        "gate_case_present_ok": gate_case is not None and gate_case.get("ok") is True and
                                gate_case.get("stable") is True and
                                int(gate_case.get("tr_align_ok", 0)) == 1 and
                                gate_case.get("reps", 0) == reps and
                                len(gate_case.get("samples", [])) == reps,
    }
    return {"ok": all(checks.values()), "checks": checks, "reason": None if all(checks.values()) else "gate_failed",
            "gate_ratio": gr, "gate_median_ratio": grm, "gate_gbs": gg, "gate_stream_gbs": gs,
            "gate_gbs_spread": gsp, "gate_stream_spread": ssp}


def internal_microbench(a, root: pathlib.Path, work: pathlib.Path) -> int:
    exe = work / "exl3_wave32_bench"
    jp = work / "bench.json"
    cmd = [str(exe), "--json", str(jp), "--iters", "30", "--stream-iters", "30", "--reps", "7"]
    r = run_cmd(cmd, root, a.timeout)
    print(r.stdout)
    if r.stderr:
        print(r.stderr, file=sys.stderr)
    bj = None
    if jp.exists():
        try:
            bj = json.loads(jp.read_text())
        except json.JSONDecodeError:
            bj = None
    ev = evaluate_bench(bj)
    ok = bool(r.returncode == 0 and ev.get("ok"))
    out = {"phase": "microbench", "ok": ok, "cmd": cmd, "rc": r.returncode, "bench": bj,
           "bench_eval": ev, "stdout_tail": r.stdout[-3000:]}
    write_phase_json(pathlib.Path(a.phase_json), out)
    if ev:
        print(f"PERF GATE v2: ratio={ev.get('gate_ratio')} med_ratio={ev.get('gate_median_ratio')} "
              f"checks={ev.get('checks')} -> {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


# ---------------------------------------------------------------- outer orchestration
def _terminate_process_group(p: subprocess.Popen, grace_s: float = 2.0) -> None:
    """SIGTERM the phase process group, wait bounded grace, then SIGKILL if still alive (no blocking wait)."""
    try:
        os.killpg(p.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    deadline = time.monotonic() + grace_s
    while p.poll() is None and time.monotonic() < deadline:
        time.sleep(0.1)
    if p.poll() is None:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def _monitor_phase(cmd: list[str], log_path: pathlib.Path, timeout: int, psi_abort: float,
                   mem_abort_gib: float) -> dict:
    """Run one wrapped phase with a PSI/memory monitor; return rc/log/receipt/abort details."""
    psi_peak = read_psi_mem_avg10()
    mem_min = read_mem_available_gib()
    abort_reason = None
    t0 = time.monotonic()
    with open(log_path, "w") as log:
        p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        while p.poll() is None:
            psi = read_psi_mem_avg10()
            mem = read_mem_available_gib()
            if psi is not None:
                psi_peak = psi if psi_peak is None else max(psi_peak, psi)
            if mem is not None:
                mem_min = mem if mem_min is None else min(mem_min, mem)
            if psi is not None and psi > psi_abort:
                abort_reason = f"PSI_MEM_AVG10_{psi}>{psi_abort}"
            elif mem is not None and mem < mem_abort_gib:
                abort_reason = f"MEM_AVAILABLE_{mem:.2f}<{mem_abort_gib}"
            if abort_reason:
                _terminate_process_group(p)
                break
            if time.monotonic() - t0 > timeout:
                abort_reason = f"PHASE_TIMEOUT_{timeout}s"
                _terminate_process_group(p)
                break
            time.sleep(0.5)
        try:
            rc = p.wait(timeout=5)
        except subprocess.TimeoutExpired:
            _terminate_process_group(p, grace_s=0.5)
            try:
                rc = p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                rc = -9
    return {"rc": rc, "wall_s": round(time.monotonic() - t0, 2), "abort_reason": abort_reason,
            "psi_mem_avg10_peak": psi_peak, "mem_available_min_gib": None if mem_min is None else round(mem_min, 2),
            "log_path": str(log_path), "log_tail": log_path.read_text(errors="replace")[-3000:]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(pathlib.Path(__file__).resolve().parent.parent))
    ap.add_argument("--work", default="/tmp/exl3_w32_node2")
    ap.add_argument("--stage", choices=["build", "kernel-build", "compile", "parity", "bench", "microbench", "all"],
                    default="all")
    ap.add_argument("--rocm", default=None)
    ap.add_argument("--hipcc", default=None)
    ap.add_argument("--window-ack", default=None, help="orchestrator exclusive-window GO id (required outside --dry-run)")
    ap.add_argument("--gate", default="exl3-w2")
    ap.add_argument("--gate-out", default=os.path.expanduser("~/scratch/house/node2-gpu-gates"))
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--json", default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--keep-work", action="store_true", help="do not remove /tmp work dir after run")
    ap.add_argument("--prebuilt-dir", default=None,
                    help="use frozen node3-compiled binaries (verified against embedded sha256); no node2 compile")
    ap.add_argument("--psi-abort", type=float, default=5.0)
    ap.add_argument("--mem-abort-gib", type=float, default=2.0)
    # internal phase mode (invoked inside gpu_gate wrapper)
    ap.add_argument("--internal-phase", choices=["kernel-build", "parity", "microbench"], default=None)
    ap.add_argument("--phase-json", default=None)
    a = ap.parse_args()

    root = pathlib.Path(a.root).resolve()
    work = pathlib.Path(a.work).resolve()
    rocm = resolve_rocm(a.rocm)
    hipcc = a.hipcc or resolve_tool(rocm, ["bin/hipcc", "hipcc"]) or "hipcc"
    a.rocm = rocm
    a.hipcc = hipcc

    if a.internal_phase:
        # No silent bypass: the internal phase may run only on node2 inside the gpu_gate wrapper (env marker)
        # with the orchestrator window ack propagated by the outer runner.
        if not host_is_node2():
            print(f"PREREG SETUP ERROR: internal phase requires node2 (hostname={socket.gethostname()})", file=sys.stderr)
            return 3
        if os.environ.get("EXL3_W32_WRAPPED") != "1":
            print("PREREG SETUP ERROR: --internal-phase is reserved for the gpu_gate.py wrapper "
                  "(EXL3_W32_WRAPPED=1 required; use the outer runner)", file=sys.stderr)
            return 3
        if not a.window_ack:
            print("PREREG SETUP ERROR: --internal-phase requires --window-ack from the outer runner", file=sys.stderr)
            return 3
        work.mkdir(parents=True, exist_ok=True)
        if not a.phase_json:
            a.phase_json = str(work / f"phase_{a.internal_phase}.json")
        if a.internal_phase == "kernel-build":
            return internal_kernel_build(a, root, work)
        if a.internal_phase == "parity":
            return internal_parity(a, root, work)
        return internal_microbench(a, root, work)

    gate_out = pathlib.Path(a.gate_out).resolve()
    prebuilt_dir = pathlib.Path(a.prebuilt_dir).resolve() if a.prebuilt_dir else None
    phase_map = {"build": ["kernel-build"], "kernel-build": ["kernel-build"], "compile": ["kernel-build"],
                 "parity": ["parity"], "bench": ["microbench"], "microbench": ["microbench"],
                 "all": ["kernel-build", "parity", "microbench"]}
    phases = phase_map[a.stage]
    report = {"prereg": PREREG, "root": str(root), "work": str(work), "rocm": rocm, "hipcc": hipcc,
              "gate": a.gate, "gate_out": str(gate_out), "host": socket.gethostname(),
              "utc": _dt.datetime.now(_dt.timezone.utc).isoformat(), "argv": sys.argv,
              "stage": a.stage, "phases": phases, "phase_results": {}, "ok": False}

    if a.dry_run:
        print("DRY RUN - no compile, no GPU work; exact node2-run + gpu_gate wrapper plan:")
        print(json.dumps(PREREG, indent=2))
        for ph in phases:
            cmd = wrapper_command(root, work, rocm, hipcc, a.gate, gate_out, ph, a.timeout,
                                  a.window_ack or "<GO-id>", prebuilt_dir)
            print(f"\n# phase {ph}\n{' '.join(cmd)}")
        print(f"\nreport: {gate_out}/{a.gate}--prereg-report.json")
        print(f"teardown: {'keep ' + str(work) if a.keep_work else 'remove ' + str(work) + ' (if under /tmp)'}")
        return 0

    if not host_is_node2():
        print(f"PREREG SETUP ERROR: this runner targets node2 (hostname={socket.gethostname()}); use --dry-run on node3",
              file=sys.stderr)
        return 3
    if not a.window_ack:
        print("PREREG SETUP ERROR: --window-ack <GO-id> is required (approved node2 exclusive window only)",
              file=sys.stderr)
        return 3
    jigs = pathlib.Path(os.path.expanduser("~/house/jigs"))
    for tool in (jigs / "node2-run.py", jigs / "gpu_gate.py"):
        if not tool.is_file():
            print(f"PREREG SETUP ERROR: mandatory instrumentation missing: {tool}", file=sys.stderr)
            return 3
    report["window_ack"] = a.window_ack
    pre_psi = read_psi_mem_avg10()
    pre_mem = read_mem_available_gib()
    report["preflight"] = {"psi_mem_avg10": pre_psi, "mem_available_gib": pre_mem,
                           "psi_abort": a.psi_abort, "mem_abort_gib": a.mem_abort_gib}
    if pre_psi is not None and pre_psi > a.psi_abort:
        print(f"PREREG ABORT: preflight PSI avg10={pre_psi} > {a.psi_abort}", file=sys.stderr)
        return 2
    if pre_mem is not None and pre_mem < a.mem_abort_gib:
        print(f"PREREG ABORT: preflight MemAvailable={pre_mem:.2f} GiB < {a.mem_abort_gib}", file=sys.stderr)
        return 2

    gate_out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    if prebuilt_dir is not None:
        pre_ev = evaluate_prebuilt_dir(prebuilt_dir)
        report["prebuilt_preflight"] = pre_ev
        if not pre_ev.get("ok"):
            print(f"PREREG ABORT: prebuilt manifest check failed checks={pre_ev.get('checks')} "
                  f"missing={pre_ev.get('missing')} mismatched={pre_ev.get('mismatched')}", file=sys.stderr)
            return 2
        stage_prebuilt(prebuilt_dir, work)
        print(f"PREBUILT OK: verified {len(PREBUILT_FILES)} frozen artifacts from {prebuilt_dir}")
    ok = True
    abort = False
    try:
        for ph in phases:
            cmd = wrapper_command(root, work, rocm, hipcc, a.gate, gate_out, ph, a.timeout, a.window_ack, prebuilt_dir)
            log_path = work / f"wrap_{ph}.log"
            print(f"PHASE {ph}: launching node2-run+gpu_gate wrapper")
            m = _monitor_phase(cmd, log_path, a.timeout + 30, a.psi_abort, a.mem_abort_gib)
            rec_path = gate_out / f"{a.gate}--{ph}.json"
            phase_json_path = work / f"phase_{ph}.json"
            rec = None
            phase_obj = None
            if rec_path.exists():
                try:
                    rec = json.loads(rec_path.read_text())
                except json.JSONDecodeError:
                    rec = {"_parse_error": "invalid gpu_gate json"}
            if phase_json_path.exists():
                try:
                    phase_obj = json.loads(phase_json_path.read_text())
                except json.JSONDecodeError:
                    phase_obj = {"_parse_error": "invalid phase json"}
            receipt_ok = bool(
                rec and rec.get("exit_code") == 0 and rec.get("samples_n", 0) >= 1 and
                rec.get("mem_available_min_gib") is not None and rec.get("psi_mem_avg10_max") is not None and
                (rec.get("psi_mem_avg10_max") or 0.0) <= a.psi_abort and
                (rec.get("mem_available_min_gib") or 0.0) >= a.mem_abort_gib and
                not any("ABORT" in f or "NO_GPU" in f for f in rec.get("flags", [])))
            phase_ok = bool(phase_obj and phase_obj.get("ok") and m["rc"] == 0 and m["abort_reason"] is None)
            report["phase_results"][ph] = {
                "wrapper_cmd": cmd, "monitor": m, "gpu_gate_receipt": rec, "phase_json": phase_obj,
                "receipt_ok": receipt_ok, "ok": bool(receipt_ok and phase_ok),
                "receipt_path": str(rec_path),
            }
            print(f"PHASE {ph}: rc={m['rc']} abort={m['abort_reason']} psi_peak={m['psi_mem_avg10_peak']} "
                  f"mem_min={m['mem_available_min_gib']} receipt_ok={receipt_ok} phase_ok={phase_ok}")
            if not (receipt_ok and phase_ok):
                ok = False
                if m["abort_reason"]:
                    abort = True
                break
        # gpu_gate report/table step
        rpt = subprocess.run([sys.executable, str(jigs / "gpu_gate.py"), "--report", str(gate_out)],
                             capture_output=True, text=True, timeout=60)
        table = rpt.stdout
        (gate_out / f"{a.gate}--gpu-gate-table.md").write_text(table)
        report["gpu_gate_report"] = {"cmd": [sys.executable, str(jigs / "gpu_gate.py"), "--report", str(gate_out)],
                                      "rc": rpt.returncode, "table": table, "stderr_tail": rpt.stderr[-1000:]}
        print(table)
        report["aborted"] = abort
    finally:
        # persist artifacts to gate_out before teardown
        persisted = []
        for src_name, dst_name in (("fatbin_wave32.json", f"{a.gate}--fatbin-wave32.json"),
                                   ("bench.json", f"{a.gate}--bench.json")):
            src = work / src_name
            if src.exists():
                dst = gate_out / dst_name
                shutil.copy2(src, dst)
                persisted.append(str(dst))
        for ph in phases:
            src = work / f"phase_{ph}.json"
            if src.exists():
                dst = gate_out / f"{a.gate}--phase-{ph}.json"
                shutil.copy2(src, dst)
                persisted.append(str(dst))
        report["persisted_artifacts"] = persisted
        report["ok"] = bool(ok and not report.get("aborted"))
        report_path = pathlib.Path(a.json).resolve() if a.json else gate_out / f"{a.gate}--prereg-report.json"
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2) + "\n")
        report["report_path"] = str(report_path)
        removed = False
        keep = a.keep_work or not str(work).startswith("/tmp/")
        if not keep:
            shutil.rmtree(work, ignore_errors=True)
            removed = True
        report["work_teardown"] = {"path": str(work), "removed": removed, "kept": not removed}
        report_path.write_text(json.dumps(report, indent=2) + "\n")
        print(f"work teardown: {work} {'removed' if removed else 'kept'}")
    print(f"PREREG {'OK' if report['ok'] else 'FAILED'} report={report['report_path']}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
