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
import math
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
    "exl3_wave32_bench": "9393fbedee9e44177d0088a3604b9b7d584fb337a2201d5793e0e0fa7db396dc",
    "exl3_wave32_device.s": "3b178997c27d0c05f953555150700e81d500dd487e0de3ac644d54da49bcfe35",
    "fatbin_wave32.json": "908f7246cd2aae7549317892842735589f36a41efae26edeb416579ae6492e18",
}
PREBUILT_FILES = ("exl3_wave32_parity", "exl3_wave32_bench", "exl3_wave32_device.s",
                  "fatbin_wave32.json", "BUILD_RECEIPT")

# Receipt-integrity validator version (goal-loop §11). Every receipt is parsed with a fail-closed helper that
# distinguishes a receipt defect (missing/empty/truncated/invalid JSON/missing fields) from a gate FAIL.
VALIDATOR_VERSION = "exl3-w32-receipt-validator/2"
BENCH_REQUIRED_FIELDS = ("ok", "bench_protocol", "threshold", "max_spread", "reps", "iters", "stream_iters",
                         "alignment_bytes", "gate_ratio", "gate_median_ratio", "gate_gbs", "gate_stream_gbs",
                         "gate_gbs_spread", "gate_stream_spread", "cases")
BENCH_CASE_REQUIRED_FIELDS = ("name", "k", "n", "K", "T", "gate", "ok", "stable", "reps_ok", "reps", "ms",
                              "gbs", "stream_ms", "stream_gbs", "ratio", "median_rep_ratio", "gbs_spread",
                              "stream_spread", "tr_align_ok", "samples")
BENCH_SAMPLE_REQUIRED_FIELDS = ("rep", "gemv_first", "ms", "gbs", "stream_ms", "stream_gbs", "ratio")
GPU_GATE_REQUIRED_FIELDS = ("gate", "phase", "command", "started_utc", "ended_utc", "wall_s", "exit_code",
                            "samples_n", "mem_available_min_gib", "psi_mem_avg10_max", "flags")
PHASE_REQUIRED_FIELDS = {
    "kernel-build": ("phase", "ok", "gates"),
    "parity": ("phase", "ok", "cmd", "rc"),
    "microbench": ("phase", "ok", "cmd", "rc", "bench", "bench_eval"),
}
PREVALIDATION_REQUIRED_FIELDS = ("validator_version", "script_sha256", "utc", "ok", "checks",
                                 "synthetic_roundtrip", "falsy_zero", "negctl")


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
        fb_parse = parse_receipt_file(path / "fatbin_wave32.json", "fatbin_triage receipt")
        fb = fb_parse["obj"]
        if fb_parse["defect"]:
            fatbin_ev = {"ok": False, "status": "receipt-defect", "defect": True,
                         "code": fb_parse["code"], "reason": "invalid_receipt",
                         "message": fb_parse["message"]}
        else:
            fatbin_ev = evaluate_fatbin_receipt(fb)
        try:
            asm_text = (path / "exl3_wave32_device.s").read_text(errors="replace")
        except OSError:
            asm_text = ""
        asm_res = parse_resources(asm_text)
        asm_ev = evaluate_asm_resources(asm_res)
        checks["fatbin_receipt_parse"] = not fb_parse["defect"]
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


# ---------------------------------------------------------------- receipt parsing / integrity (fail-closed)
def _receipt_defect(code: str, message: str, **extra) -> dict:
    out = {"status": "receipt-defect", "defect": True, "code": code, "reason": code, "message": message}
    out.update(extra)
    return out


def parse_receipt_text(text, label: str = "receipt", path=None) -> dict:
    """Fail-closed JSON receipt parser: distinguishes missing/short/truncated/invalid/not-object defects."""
    info = {"status": "ok", "defect": False, "code": None, "message": None, "reason": None,
            "label": label, "path": str(path) if path is not None else None, "bytes": None, "obj": None}
    if text is None:
        info.update(_receipt_defect("invalid-receipt:missing",
                                    f"{label}: missing receipt (no content)"))
        return info
    if not isinstance(text, str):
        info.update(_receipt_defect("invalid-receipt:not-text",
                                    f"{label}: receipt content is not text ({type(text).__name__})"))
        return info
    raw = text.encode("utf-8", "replace")
    info["bytes"] = len(raw)
    stripped = text.strip()
    if not stripped or len(raw) < 2:
        info.update(_receipt_defect("invalid-receipt:short",
                                    f"{label}: empty or too-short receipt ({len(raw)} bytes)"))
        return info
    try:
        obj = json.loads(text)
    except json.JSONDecodeError as e:
        truncated = (not stripped.endswith(("}", "]"))) or e.msg.startswith("Unterminated") \
            or e.pos >= len(text)
        code = "invalid-receipt:truncated" if truncated else "invalid-receipt:json"
        msg = (f"{label}: {code} ({e.msg} at char {e.pos}/{len(text)}, {len(raw)} bytes; "
               f"{'receipt looks truncated/incomplete' if truncated else 'invalid JSON syntax'})")
        info.update(_receipt_defect(code, msg, parse_error=e.msg, parse_pos=e.pos,
                                    truncated=bool(truncated)))
        return info
    if not isinstance(obj, dict):
        info.update(_receipt_defect("invalid-receipt:not-object",
                                    f"{label}: receipt JSON is {type(obj).__name__}, expected object"))
        return info
    info["obj"] = obj
    return info


def parse_receipt_file(path, label: str = "receipt") -> dict:
    p = pathlib.Path(path)
    try:
        text = p.read_text()
    except OSError as e:
        info = {"label": label, "path": str(p), "bytes": None, "obj": None}
        info.update(_receipt_defect("invalid-receipt:missing",
                                    f"{label}: missing receipt file {p}: {e}"))
        return info
    return parse_receipt_text(text, label, p)


def validate_required_fields(obj, required, label: str = "receipt") -> dict | None:
    if not isinstance(obj, dict):
        return _receipt_defect("invalid-receipt:not-object",
                               f"{label}: receipt is not a JSON object ({type(obj).__name__})")
    missing = [f for f in required if f not in obj or obj.get(f) is None]
    if missing:
        return _receipt_defect("invalid-receipt:missing-fields",
                               f"{label}: invalid receipt — missing required fields {missing}",
                               missing=missing)
    return None


def write_json_receipt(path, obj) -> int:
    """Serialize full receipt dynamically, fail loudly if non-finite, then parse it back before committing."""
    p = pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    try:
        text = json.dumps(obj, indent=2, allow_nan=False) + "\n"
    except (TypeError, ValueError) as e:
        raise RuntimeError(f"RECEIPT-DEFECT: cannot serialize {p}: {e}") from e
    chk = parse_receipt_text(text, f"pre-write {p.name}", p)
    if chk["defect"]:
        raise RuntimeError(f"RECEIPT-DEFECT: writer emitted invalid receipt for {p}: "
                           f"{chk['code']}: {chk['message']}")
    p.write_text(text)
    back = parse_receipt_file(p, f"readback {p.name}")
    if back["defect"] or back["obj"] != obj:
        raise RuntimeError(f"RECEIPT-DEFECT: readback mismatch for {p}: "
                           f"{back.get('code')}: {back.get('message')}")
    return len(text.encode())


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
    write_json_receipt(path, obj)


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
                                         "stdout": r.stdout, "stderr": r.stderr}
        if r.returncode != 0:
            print(f"BUILD FAILED ({name}):\n" + r.stderr, file=sys.stderr)
            write_phase_json(pathlib.Path(a.phase_json), out)
            return 1
    # 2) fatbin_triage on the real compiled host .hip_fatbin
    ft = cmds["fatbin_triage"]
    r = run_cmd(ft, root, a.timeout)
    jp = work / "fatbin_wave32.json"
    fb_parse = parse_receipt_file(jp, "fatbin_triage receipt")
    receipt = fb_parse["obj"]
    if fb_parse["defect"]:
        print(f"RECEIPT DEFECT: {fb_parse['code']}: {fb_parse['message']}", file=sys.stderr)
        fb_eval = {"ok": False, "status": "receipt-defect", "defect": True,
                   "code": fb_parse["code"], "reason": "invalid_receipt", "message": fb_parse["message"]}
    else:
        fb_eval = evaluate_fatbin_receipt(receipt)
    out["gates"]["fatbin_triage"] = {"cmd": ft, "rc": r.returncode, "stdout": r.stdout,
                                     "stderr": r.stderr, "parse": {k: v for k, v in fb_parse.items()
                                                                    if k != "obj"}, "evaluation": fb_eval}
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
                                          "stdout": rr.stdout, "stderr": rr.stderr,
                                          "diag": rr.stderr + rr.stdout}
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
           "stdout": r.stdout, "stderr": r.stderr}
    write_phase_json(pathlib.Path(a.phase_json), out)
    return 0 if r.returncode == 0 else 1


def validate_max_rel_receipt(rec, threshold: float, field: str = "max_rel", label: str = "max_rel receipt") -> dict:
    """Fail-closed max-rel validator (falsy-zero safe: 0.0 passes, >threshold fails, None/missing is a defect)."""
    if not isinstance(rec, dict):
        return {"ok": False, "status": "receipt-defect", "defect": True, "reason": "invalid-receipt:not-object",
                "code": "invalid-receipt:not-object",
                "message": f"{label}: receipt is not an object ({type(rec).__name__})"}
    if field not in rec or rec.get(field) is None:
        return {"ok": False, "status": "receipt-defect", "defect": True,
                "reason": "invalid-receipt:missing-fields", "code": "invalid-receipt:missing-fields",
                "message": f"{label}: missing required field {field!r} (None is invalid, never defaulted)",
                "missing": [field]}
    val = rec[field]
    if isinstance(val, bool):
        return {"ok": False, "status": "receipt-defect", "defect": True,
                "reason": "invalid-receipt:non-numeric", "code": "invalid-receipt:non-numeric",
                "message": f"{label}: {field} is a bool, not numeric"}
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return {"ok": False, "status": "receipt-defect", "defect": True,
                "reason": "invalid-receipt:non-numeric", "code": "invalid-receipt:non-numeric",
                "message": f"{label}: {field}={val!r} is not numeric"}
    if not math.isfinite(fv) or fv < 0.0:
        return {"ok": False, "status": "receipt-defect", "defect": True,
                "reason": "invalid-receipt:non-numeric", "code": "invalid-receipt:non-numeric",
                "message": f"{label}: {field}={val!r} is non-finite or negative"}
    ok = fv <= float(threshold)
    return {"ok": ok, "status": "pass" if ok else "gate-fail", "defect": False,
            "reason": "ok" if ok else "gate_failed", "code": None,
            "value": fv, "threshold": float(threshold),
            "message": "ok" if ok else f"{label}: {field}={fv} > threshold={threshold}"}


def evaluate_bench(bj, threshold: float = 0.85, max_spread: float = 0.05) -> dict:
    """Fail-closed evaluator for the v2 paired-median bench JSON (never relaxes the 0.85 threshold).

    Receipt defects (missing/None/non-object/missing fields/non-numeric) are surfaced as status
    'receipt-defect' with an explicit invalid-receipt code; threshold failures are status 'gate-fail'.
    """
    if not isinstance(bj, dict):
        return {"ok": False, "status": "receipt-defect", "defect": True,
                "reason": "missing_or_invalid_bench_json", "code": "invalid-receipt:missing",
                "message": "bench receipt missing or not a JSON object"}
    d = validate_required_fields(bj, BENCH_REQUIRED_FIELDS, "bench receipt")
    if d is not None:
        return {"ok": False, **d}
    if bj.get("bench_protocol") != "v2-paired-median":
        return {"ok": False, "status": "receipt-defect", "defect": True, "reason": "wrong_protocol",
                "code": "invalid-receipt:missing-fields",
                "message": f"bench receipt wrong protocol {bj.get('bench_protocol')!r}",
                "bench_protocol": bj.get("bench_protocol")}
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
        return {"ok": False, "status": "receipt-defect", "defect": True,
                "reason": f"non_numeric_field:{e}", "code": "invalid-receipt:non-numeric",
                "message": f"bench receipt non-numeric field: {e}"}
    for name, val in (("threshold", th), ("max_spread", ms), ("gate_ratio", gr),
                      ("gate_median_ratio", grm), ("gate_gbs", gg), ("gate_stream_gbs", gs),
                      ("gate_gbs_spread", gsp), ("gate_stream_spread", ssp)):
        if not math.isfinite(val):
            return {"ok": False, "status": "receipt-defect", "defect": True,
                    "reason": f"non_finite:{name}", "code": "invalid-receipt:non-numeric",
                    "message": f"bench receipt non-finite {name}={val}"}
    cases = bj.get("cases")
    if not isinstance(cases, list):
        return {"ok": False, "status": "receipt-defect", "defect": True, "reason": "missing_fields",
                "code": "invalid-receipt:missing-fields", "message": "bench receipt cases is not a list",
                "missing": ["cases"]}
    gate_cases = [c for c in cases if isinstance(c, dict) and c.get("gate") is True]
    if len(gate_cases) != 1:
        return {"ok": False, "status": "receipt-defect", "defect": True, "reason": "missing_fields",
                "code": "invalid-receipt:missing-fields",
                "message": f"bench receipt expected exactly one gate case, got {len(gate_cases)}"}
    gate_case = gate_cases[0]
    d = validate_required_fields(gate_case, BENCH_CASE_REQUIRED_FIELDS, "bench gate case")
    if d is not None:
        return {"ok": False, **d}
    samples = gate_case.get("samples")
    if not isinstance(samples, list):
        return {"ok": False, "status": "receipt-defect", "defect": True, "reason": "missing_fields",
                "code": "invalid-receipt:missing-fields", "message": "bench gate case samples is not a list",
                "missing": ["samples"]}
    for idx, smp in enumerate(samples):
        d = validate_required_fields(smp, BENCH_SAMPLE_REQUIRED_FIELDS, f"bench sample {idx}")
        if d is not None:
            return {"ok": False, **d}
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
        "gate_case_present_ok": gate_case.get("ok") is True and gate_case.get("stable") is True and
                                int(gate_case.get("tr_align_ok", 0)) == 1 and
                                gate_case.get("reps", 0) == reps and len(samples) == reps,
    }
    ok = all(checks.values())
    return {"ok": ok, "status": "pass" if ok else "gate-fail", "defect": False,
            "reason": None if ok else "gate_failed", "checks": checks, "code": None,
            "message": "ok" if ok else "bench gate criteria failed",
            "gate_ratio": gr, "gate_median_ratio": grm, "gate_gbs": gg, "gate_stream_gbs": gs,
            "gate_gbs_spread": gsp, "gate_stream_spread": ssp}


def validate_gpu_gate_receipt(rec, psi_abort: float = 5.0, mem_abort_gib: float = 2.0,
                              label: str = "gpu_gate receipt") -> dict:
    """Parse/validate a gpu_gate JSON receipt; missing/None/truncated fields are receipt-defects, clear."""
    if rec is None:
        return {"ok": False, "status": "receipt-defect", "defect": True,
                "reason": "invalid-receipt:missing", "code": "invalid-receipt:missing",
                "message": f"{label}: missing or unparseable receipt", "checks": {}}
    d = validate_required_fields(rec, GPU_GATE_REQUIRED_FIELDS, label)
    if d is not None:
        return {"ok": False, **d, "checks": {}}
    try:
        rc = int(rec["exit_code"])
        samples_n = int(rec["samples_n"])
    except (TypeError, ValueError) as e:
        return {"ok": False, "status": "receipt-defect", "defect": True,
                "reason": "invalid-receipt:non-numeric", "code": "invalid-receipt:non-numeric",
                "message": f"{label}: exit_code/samples_n non-numeric: {e}", "checks": {}}
    psi = rec["psi_mem_avg10_max"]
    mem = rec["mem_available_min_gib"]
    if psi is None or mem is None:
        missing = [f for f, v in (("psi_mem_avg10_max", psi), ("mem_available_min_gib", mem)) if v is None]
        return {"ok": False, "status": "receipt-defect", "defect": True,
                "reason": "invalid-receipt:missing-fields", "code": "invalid-receipt:missing-fields",
                "message": f"{label}: missing PSI/MemAvailable sample fields {missing}", "missing": missing,
                "checks": {}}
    try:
        psi_f = float(psi)
        mem_f = float(mem)
    except (TypeError, ValueError) as e:
        return {"ok": False, "status": "receipt-defect", "defect": True,
                "reason": "invalid-receipt:non-numeric", "code": "invalid-receipt:non-numeric",
                "message": f"{label}: PSI/MemAvailable non-numeric: {e}", "checks": {}}
    if not (math.isfinite(psi_f) and math.isfinite(mem_f)):
        return {"ok": False, "status": "receipt-defect", "defect": True,
                "reason": "invalid-receipt:non-numeric", "code": "invalid-receipt:non-numeric",
                "message": f"{label}: PSI/MemAvailable non-finite ({psi_f}, {mem_f})", "checks": {}}
    flags = rec["flags"]
    if not isinstance(flags, list):
        return {"ok": False, "status": "receipt-defect", "defect": True,
                "reason": "invalid-receipt:missing-fields", "code": "invalid-receipt:missing-fields",
                "message": f"{label}: flags is not a list", "checks": {}}
    bad_flags = [f for f in flags if "ABORT" in str(f) or "NO_GPU" in str(f)]
    checks = {
        "exit_code_zero": rc == 0,
        "samples_present": samples_n >= 1,
        "psi_within_abort": psi_f <= psi_abort,
        "mem_within_abort": mem_f >= mem_abort_gib,
        "no_abort_or_no_gpu_flags": not bad_flags,
    }
    ok = all(checks.values())
    return {"ok": ok, "status": "pass" if ok else "gate-fail", "defect": False,
            "reason": "ok" if ok else "gate_failed", "checks": checks, "code": None,
            "message": "ok" if ok else f"{label}: gate criteria failed {checks}",
            "exit_code": rc, "samples_n": samples_n, "psi_mem_avg10_max": psi_f,
            "mem_available_min_gib": mem_f, "bad_flags": bad_flags}


def validate_phase_receipt(phase: str, obj, label: str | None = None) -> dict:
    label = label or f"phase-{phase} receipt"
    if obj is None:
        return {"ok": False, "status": "receipt-defect", "defect": True,
                "reason": "invalid-receipt:missing", "code": "invalid-receipt:missing",
                "message": f"{label}: missing or unparseable receipt"}
    req = PHASE_REQUIRED_FIELDS.get(phase, ("phase", "ok"))
    d = validate_required_fields(obj, req, label)
    if d is not None:
        return {"ok": False, **d}
    if obj.get("phase") != phase:
        return {"ok": False, "status": "receipt-defect", "defect": True,
                "reason": "invalid-receipt:missing-fields", "code": "invalid-receipt:missing-fields",
                "message": f"{label}: phase field {obj.get('phase')!r} != {phase!r}"}
    if phase == "microbench":
        be = obj.get("bench_eval")
        if not isinstance(be, dict):
            return {"ok": False, "status": "receipt-defect", "defect": True,
                    "reason": "invalid-receipt:missing-fields", "code": "invalid-receipt:missing-fields",
                    "message": f"{label}: bench_eval is not an object"}
        if be.get("status") == "receipt-defect" or be.get("defect") is True:
            return {"ok": False, "status": "receipt-defect", "defect": True,
                    "reason": be.get("reason") or be.get("code") or "invalid-receipt",
                    "code": be.get("code") or "invalid-receipt:missing-fields",
                    "message": f"{label}: embedded bench receipt defect: {be.get('message')}"}
        if not isinstance(obj.get("bench"), dict) or be.get("ok") is not True:
            return {"ok": False, "status": "gate-fail", "defect": False, "reason": "gate_failed",
                    "code": None, "message": f"{label}: microbench gate failed"}
    ok = obj.get("ok") is True
    return {"ok": ok, "status": "pass" if ok else "gate-fail", "defect": False,
            "reason": "ok" if ok else "gate_failed", "code": None,
            "message": "ok" if ok else f"{label}: phase ok=false"}


def classify_phase_verdict(gpu_val: dict, phase_val: dict, rc: int, abort_reason) -> tuple[str, str | None]:
    """Return (verdict, failure_class): receipt-defect takes precedence and is distinct from gate-fail."""
    if gpu_val.get("status") == "receipt-defect" or phase_val.get("status") == "receipt-defect":
        return "receipt-defect", "receipt-defect"
    if abort_reason:
        return "abort", "phase-fail"
    if rc != 0 or gpu_val.get("status") == "gate-fail" or phase_val.get("status") == "gate-fail" \
            or not gpu_val.get("ok") or not phase_val.get("ok"):
        return "gate-fail", "gate-fail"
    return "pass", None


def internal_microbench(a, root: pathlib.Path, work: pathlib.Path) -> int:
    exe = work / "exl3_wave32_bench"
    jp = work / "bench.json"
    cmd = [str(exe), "--json", str(jp), "--iters", "30", "--stream-iters", "30", "--reps", "7"]
    r = run_cmd(cmd, root, a.timeout)
    print(r.stdout)
    if r.stderr:
        print(r.stderr, file=sys.stderr)
    bench_parse = parse_receipt_file(jp, "bench receipt")
    if bench_parse["defect"]:
        print(f"RECEIPT DEFECT: {bench_parse['code']}: {bench_parse['message']}", file=sys.stderr)
        ev = {"ok": False, "status": "receipt-defect", "defect": True,
              "reason": bench_parse["code"], "code": bench_parse["code"],
              "message": bench_parse["message"]}
    else:
        ev = evaluate_bench(bench_parse["obj"])
        if ev.get("status") == "receipt-defect":
            print(f"RECEIPT DEFECT: {ev.get('code')}: {ev.get('message')}", file=sys.stderr)
    ok = bool(r.returncode == 0 and ev.get("ok") is True and not bench_parse["defect"])
    out = {"phase": "microbench", "ok": ok, "cmd": cmd, "rc": r.returncode,
           "bench": bench_parse["obj"], "bench_parse": {k: v for k, v in bench_parse.items() if k != "obj"},
           "bench_eval": ev, "stdout": r.stdout, "stderr": r.stderr}
    write_phase_json(pathlib.Path(a.phase_json), out)
    if ev.get("status") == "receipt-defect":
        print(f"PERF GATE RECEIPT-DEFECT: code={ev.get('code')} message={ev.get('message')} -> FAIL-CLOSED",
              file=sys.stderr)
    else:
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
            "log_path": str(log_path), "log": log_path.read_text(errors="replace")}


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
    verdicts = []
    receipt_defects = []
    try:
        for ph in phases:
            cmd = wrapper_command(root, work, rocm, hipcc, a.gate, gate_out, ph, a.timeout, a.window_ack, prebuilt_dir)
            log_path = work / f"wrap_{ph}.log"
            print(f"PHASE {ph}: launching node2-run+gpu_gate wrapper")
            m = _monitor_phase(cmd, log_path, a.timeout + 30, a.psi_abort, a.mem_abort_gib)
            rec_path = gate_out / f"{a.gate}--{ph}.json"
            phase_json_path = work / f"phase_{ph}.json"
            rec_parse = parse_receipt_file(rec_path, f"gpu_gate receipt ({ph})")
            phase_parse = parse_receipt_file(phase_json_path, f"phase {ph} receipt")
            if rec_parse["defect"]:
                print(f"RECEIPT DEFECT: {rec_parse['code']}: {rec_parse['message']}", file=sys.stderr)
                receipt_defects.append({"phase": ph, "receipt": "gpu_gate", **{
                    k: rec_parse[k] for k in ("code", "reason", "message", "bytes", "parse_error",
                                              "parse_pos", "truncated") if k in rec_parse}})
            if phase_parse["defect"]:
                print(f"RECEIPT DEFECT: {phase_parse['code']}: {phase_parse['message']}", file=sys.stderr)
                receipt_defects.append({"phase": ph, "receipt": "phase_json", **{
                    k: phase_parse[k] for k in ("code", "reason", "message", "bytes", "parse_error",
                                                "parse_pos", "truncated") if k in phase_parse}})
            gpu_val = validate_gpu_gate_receipt(rec_parse["obj"], a.psi_abort, a.mem_abort_gib,
                                                f"gpu_gate receipt ({ph})")
            if gpu_val.get("status") == "receipt-defect":
                receipt_defects.append({"phase": ph, "receipt": "gpu_gate", "code": gpu_val.get("code"),
                                        "reason": gpu_val.get("reason"), "message": gpu_val.get("message")})
                print(f"RECEIPT DEFECT: {gpu_val.get('code')}: {gpu_val.get('message')}", file=sys.stderr)
            phase_val = validate_phase_receipt(ph, phase_parse["obj"], f"phase {ph} receipt")
            if phase_val.get("status") == "receipt-defect":
                receipt_defects.append({"phase": ph, "receipt": "phase_json", "code": phase_val.get("code"),
                                        "reason": phase_val.get("reason"), "message": phase_val.get("message")})
                print(f"RECEIPT DEFECT: {phase_val.get('code')}: {phase_val.get('message')}", file=sys.stderr)
            verdict, failure_class = classify_phase_verdict(gpu_val, phase_val, m["rc"], m["abort_reason"])
            verdicts.append(verdict)
            receipt_ok = bool(gpu_val.get("ok") and phase_val.get("ok"))
            phase_ok = bool(m["rc"] == 0 and m["abort_reason"] is None)
            report["phase_results"][ph] = {
                "wrapper_cmd": cmd, "monitor": m,
                "gpu_gate_receipt": rec_parse["obj"],
                "gpu_gate_parse": {k: v for k, v in rec_parse.items() if k != "obj"},
                "gpu_gate_validation": gpu_val,
                "phase_json_parse": {k: v for k, v in phase_parse.items() if k != "obj"},
                "phase_json": phase_parse["obj"],
                "phase_validation": phase_val,
                "receipt_ok": receipt_ok, "receipt_defect": verdict == "receipt-defect",
                "receipt_error": None if verdict != "receipt-defect" else {
                    "code": gpu_val.get("code") if gpu_val.get("status") == "receipt-defect" else phase_val.get("code"),
                    "message": gpu_val.get("message") if gpu_val.get("status") == "receipt-defect"
                    else phase_val.get("message")},
                "verdict": verdict, "failure_class": failure_class,
                "ok": verdict == "pass", "receipt_path": str(rec_path),
            }
            print(f"PHASE {ph}: rc={m['rc']} abort={m['abort_reason']} psi_peak={m['psi_mem_avg10_peak']} "
                  f"mem_min={m['mem_available_min_gib']} verdict={verdict} failure_class={failure_class}")
            if verdict != "pass":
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
                                      "rc": rpt.returncode, "table": table, "stderr": rpt.stderr,
                                      "stdout": rpt.stdout}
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
        report["receipt_defects"] = receipt_defects
        if receipt_defects or "receipt-defect" in verdicts:
            report["verdict"] = "receipt-defect"
            report["failure_class"] = "receipt-defect"
        elif report.get("aborted") or "abort" in verdicts:
            report["verdict"] = "abort"
            report["failure_class"] = "phase-fail"
        elif "gate-fail" in verdicts or not ok:
            report["verdict"] = "gate-fail"
            report["failure_class"] = "gate-fail"
        else:
            report["verdict"] = "pass"
            report["failure_class"] = None
        report["receipt_defect"] = report["verdict"] == "receipt-defect"
        report["ok"] = bool(report["verdict"] == "pass" and not report.get("aborted"))
        report["validator_version"] = VALIDATOR_VERSION
        report_path = pathlib.Path(a.json).resolve() if a.json else gate_out / f"{a.gate}--prereg-report.json"
        removed = False
        keep = a.keep_work or not str(work).startswith("/tmp/")
        if not keep:
            shutil.rmtree(work, ignore_errors=True)
            removed = True
        report["work_teardown"] = {"path": str(work), "removed": removed, "kept": not removed}
        report["report_path"] = str(report_path)
        write_json_receipt(report_path, report)
        print(f"work teardown: {work} {'removed' if removed else 'kept'}")
    if report.get("verdict") == "receipt-defect":
        print(f"PREREG RECEIPT-DEFECT (distinct from gate FAIL): {report.get('receipt_defects')} "
              f"report={report['report_path']}", file=sys.stderr)
        return 4
    print(f"PREREG {'OK' if report['ok'] else 'FAILED'} verdict={report.get('verdict')} "
          f"report={report['report_path']}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
