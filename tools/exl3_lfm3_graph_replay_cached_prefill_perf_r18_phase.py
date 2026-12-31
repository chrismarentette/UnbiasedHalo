#!/usr/bin/env python3
"""Inner phase script for tools/exl3_lfm3_graph_replay_cached_prefill_perf_r18_prereg.py (card 9b5e16).

Phases:
  build  : parallel compile of the merged 45513a perf_parity probe (tools/exl3_lfm3_realprefill_perf_parity_probe.cpp,
           read-only precomputed CPU w16 cache) + 4 parity planted binaries (g++) and the new gfx1151 graph
           long-prompt cached-prefill R18 batch-prompt multi-repeat layout probe + 16 planted binaries (hipcc, links hipBLAS from the pinned single SDK root).
           Records compile_cmd/compile_s/prebuild_s/jobs and staged binary sha256 manifest.
  parity : run the unchanged 30685a fixed-prompt real LFM3 prefill parity tool (numeric token/logit parity
           token_parity OR logits_rel<=1e-3, repeat bitwise) on the real W1 pack; freezes selection.
  measure: run the new MEASURE probe under the driver-owned clean isolation window; eager-vs-graph-replay +
           cached-vs-cached-graph-replay dense FP16 prefill throughput + bitwise parity + node guard
           4096/8192 + batch-prompt multi-repeat family (4 distinct base families, lengths 256/512/1024/2048, 64 repeats, multi-repeat parity); writes
           exl3_lfm3_graph_replay_cached_prefill_perf_r18_measure.json.
  planted: run each planted negative-control binary (16 graph + 4 parity); each MUST exit rc=1 fail-closed.
  gate   : verify parity + measure + planted phase outputs exist and are ok.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import time

PLANTED = [
    "STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R18_ALLOW_CAPTURE_ZONE_HOST_OP",
    "STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R18_SKIP_POINTER_STABILITY",
    "STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R18_ALLOW_SHORT_SCHEDULED_BLOB",
    "STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R18_SKIP_NODE_GUARD",
    "STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R18_SKIP_REPLAY_BITWISE",
    "STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R18_SKIP_GRAPH_PARITY",
    "STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R18_SKIP_SPEEDUP_GATE",
    "STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R18_SKIP_THROUGHPUT_POSITIVE",
    "STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R18_SKIP_CACHED_PARITY",
    "STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R18_SKIP_CACHE_MATERIALIZE_COUNTERS",
    "STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R18_SKIP_CACHED_SPEEDUP_GATE",
    "STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R18_SKIP_MIXED_PROMPT_PARITY",
    "STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R18_SKIP_MIXED_LENGTH_GUARD",
    "STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R18_SKIP_BATCH_PROMPT_GUARD",
    "STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R18_SKIP_BATCH_PROMPT_PARITY",
    "STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R18_SKIP_MULTI_REPEAT_PARITY",
]
PARITY_PLANTED = [
    "STRATA_NEGCTL_EXL3_LFM3_REALPREFILL_ALLOW_NON_LFM3",
    "STRATA_NEGCTL_EXL3_LFM3_REALPREFILL_SKIP_LAYER_TYPES",
    "STRATA_NEGCTL_EXL3_LFM3_REALPREFILL_SKIP_SCHEDULED",
    "STRATA_NEGCTL_EXL3_LFM3_REALPREFILL_SKIP_FINITE",
]
PARITY_CORE_SRCS = [
    "src/prefill/exl3_lfm3_model_attach.cpp",
    "src/prefill/exl3_dense_loader_host.cpp",
    "src/prefill/exl3_dense_wiring.cpp",
    "src/prefill/exl3_dense_dispatch.cpp",
    "src/prefill/exl3_dense_callsite.cpp",
    "src/prefill/exl3_prefill_wiring.cpp",
    "src/prefill/exl3_integration.cpp",
    "src/prefill/exl3_prompt.cpp",
    "src/core/exl3_loader.cpp",
    "src/core/exl3_pack.cpp",
]
GRAPH_CORE_SRCS = [
    "src/prefill/exl3_dense_dispatch.cpp",
    "src/prefill/exl3_integration.cpp",
    "src/prefill/exl3_prompt.cpp",
    "src/core/exl3_loader.cpp",
    "src/core/exl3_pack.cpp",
    "src/kernels/exl3_dense_dequant_f16.cu",
    "src/kernels/exl3_wave32.cu",
]
PINNED_SDK_ROOT = "/home/ctmar/rocm/install"


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def write_json(p, o):
    pathlib.Path(p).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(p).write_text(json.dumps(o, indent=1, sort_keys=True, allow_nan=False) + "\n")


def sha256_file(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def resolve_sdk_root() -> str:
    rp = os.environ.get("ROCM_PATH")
    if rp:
        return rp
    cand = os.environ.get("HIPCC")
    if cand and pathlib.Path(cand).is_file():
        return str(pathlib.Path(cand).resolve().parent.parent)
    return PINNED_SDK_ROOT


def resolve_hipcc() -> str:
    cand = os.environ.get("HIPCC")
    if cand and pathlib.Path(cand).is_file():
        return cand
    root = resolve_sdk_root()
    p = pathlib.Path(root) / "bin" / "hipcc"
    if p.is_file():
        return str(p)
    return ""


def compile_cmds(root: pathlib.Path, bindir: pathlib.Path, gxx: str, hipcc: str, sdk_root: str = ""):
    cmds = []
    if not sdk_root:
        sdk_root = resolve_sdk_root()
    parity_srcs = [str(root / s) for s in PARITY_CORE_SRCS]
    parity_base = [gxx, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", "-Wno-unknown-pragmas",
                   f"-I{root / 'include'}",
                   str(root / "tools" / "exl3_lfm3_realprefill_perf_parity_probe.cpp")]
    cmds.append(("exl3_lfm3_realprefill_probe",
                 parity_base + parity_srcs + ["-o", str(bindir / "exl3_lfm3_realprefill_probe")]))
    for m in PARITY_PLANTED:
        cmds.append((f"negp_{m}", [parity_base[0], f"-D{m}"] + parity_base[1:] + parity_srcs +
                     ["-o", str(bindir / f"negp_{m}")]))
    graph_srcs = [str(root / s) for s in GRAPH_CORE_SRCS]
    graph_base = [hipcc, "--offload-arch=gfx1151", "-O3", "-std=c++20", "-ffp-contract=off",
                  "-Wno-unknown-pragmas", f"-I{root / 'include'}",
                  f"-I{root / 'include' / 'strata' / 'hip_compat'}",
                  str(root / "tools" / "exl3_lfm3_graph_replay_cached_prefill_perf_r18_probe.cu")]
    link = [f"-L{sdk_root}/lib", f"-Wl,-rpath,{sdk_root}/lib", "-lhipblas"]
    cmds.append(("exl3_lfm3_graph_replay_cached_prefill_perf_r18_probe",
                 graph_base + graph_srcs + ["-o", str(bindir / "exl3_lfm3_graph_replay_cached_prefill_perf_r18_probe")] + link))
    for m in PLANTED:
        cmds.append((f"neg_{m}", [graph_base[0], f"-D{m}"] + graph_base[1:] + graph_srcs +
                     ["-o", str(bindir / f"neg_{m}")] + link))
    return cmds


def build(a):
    t_build_start = time.monotonic()
    root = pathlib.Path(a.root)
    gate_out = pathlib.Path(a.gate_out)
    gate_out.mkdir(parents=True, exist_ok=True)
    bindir = pathlib.Path(a.build_dir)
    bindir.mkdir(parents=True, exist_ok=True)
    gxx = os.environ.get("CXX") or "g++"
    sdk_root = resolve_sdk_root()
    hipcc = resolve_hipcc()
    if not hipcc or not pathlib.Path(hipcc).is_file():
        write_json(gate_out / "build_phase.json", {"ok": False, "error": "hipcc not found in resolved SDK",
                                                   "sdk_root": sdk_root, "hipcc": hipcc, "gxx": gxx,
                                                   "utc": now()})
        print(json.dumps({"phase": "build", "ok": False, "error": "hipcc missing"}))
        return 1
    try:
        jobs = max(1, int(os.environ.get("BUILD_JOBS", "4")))
    except ValueError:
        jobs = 4
    cmds = compile_cmds(root, bindir, gxx, hipcc, sdk_root)

    def run_one(item):
        name, cmd = item
        try:
            p = subprocess.run(cmd, capture_output=True, text=True)
            return name, p.returncode, (p.stdout or "") + (p.stderr or ""), cmd
        except Exception as e:
            return name, 127, str(e), cmd

    bins = {}
    ok = True
    compile_t0 = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(jobs, len(cmds))) as ex:
        futs = [ex.submit(run_one, c) for c in cmds]
        for f in concurrent.futures.as_completed(futs):
            name, rc, log, cmd = f.result()
            (gate_out / f"build_{name}.log").write_text(log)
            path = bindir / name
            bins[name] = {"rc": rc, "sha256": sha256_file(path) if path.is_file() else None, "command": cmd,
                          "path": str(path)}
            if rc != 0:
                ok = False
    compile_s = round(time.monotonic() - compile_t0, 3)
    try:
        sums = "".join(f"{bins[k]['sha256']}  {k}\n" for k in sorted(bins) if bins[k].get("sha256"))
        (gate_out / "SHA256SUMS").write_text(sums)
    except Exception:
        pass
    prebuild_s = round(time.monotonic() - t_build_start, 3)
    compile_cmd = (f"ROCM_PATH={sdk_root} BUILD_JOBS={jobs} python3 {root / 'tools' / 'exl3_lfm3_graph_replay_cached_prefill_perf_r18_phase.py'} "
                   f"--phase build --root {root} --build-dir {bindir} --gate-out {gate_out}")
    write_json(gate_out / "build_phase.json", {"ok": ok, "binaries": bins, "gxx": gxx, "hipcc": hipcc,
                                               "sdk_root": sdk_root, "jobs": jobs, "compile_s": compile_s,
                                               "prebuild_s": prebuild_s, "compile_cmd": compile_cmd,
                                               "build_dir": str(bindir), "sha256sums": str(gate_out / "SHA256SUMS"),
                                               "rocm_path_env": os.environ.get("ROCM_PATH", ""),
                                               "hipcc_env": os.environ.get("HIPCC", ""),
                                               "link_flags": [f"-L{sdk_root}/lib", f"-Wl,-rpath,{sdk_root}/lib",
                                                              "-lhipblas"],
                                               "utc": now()})
    print(json.dumps({"phase": "build", "ok": ok, "binaries": len(bins)}))
    return 0 if ok else 1


def parity(a):
    root = pathlib.Path(a.root)
    gate_out = pathlib.Path(a.gate_out)
    bindir = pathlib.Path(a.build_dir)
    probe = bindir / "exl3_lfm3_realprefill_probe"
    work = gate_out / "parity_work"
    work.mkdir(parents=True, exist_ok=True)
    tool = root / "tools" / "exl3_lfm3_realprefill.py"
    graph_tool = root / "tools" / "exl3_lfm3_graph_replay_cached_prefill_perf_r18.py"
    gwork = gate_out / "measure_work"
    gwork.mkdir(parents=True, exist_ok=True)
    ps = subprocess.run([sys.executable, str(graph_tool), "--phase", "select", "--pack", a.pack,
                         "--workdir", str(gwork), "--receipt", str(gwork / "selection.json")],
                        capture_output=True, text=True, timeout=600)
    (gate_out / "measure_select.log").write_text((ps.stdout or "") + (ps.stderr or ""))
    if ps.returncode != 0:
        write_json(gate_out / "parity_phase.json", {"ok": False, "error": "selection select failed",
                                                    "rc": ps.returncode, "utc": now()})
        print(json.dumps({"phase": "parity", "ok": False, "error": "select failed"}))
        return 1
    receipt = gate_out / "exl3_lfm3_realprefill_parity_raw.json"
    cmd = [sys.executable, str(tool), "--phase", "parity", "--pack", a.pack, "--probe", str(probe),
           "--workdir", str(work), "--gate-out", str(gate_out), "--receipt", str(receipt),
           "--timeout", str(a.timeout)]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=int(a.timeout) + 120)
    (gate_out / "parity_phase.log").write_text((p.stdout or "") + (p.stderr or ""))
    rc = p.returncode
    try:
        raw = json.loads(receipt.read_text())
    except Exception:
        raw = {}
    pf = raw.get("prefill") if isinstance(raw.get("prefill"), dict) else {}
    base_ok = bool(raw.get("ok") is True and pf.get("ok") is True and pf.get("executed") is True and
                   pf.get("finite_exl3") is True and pf.get("finite_bf16") is True and
                   pf.get("repeat_bitwise") is True and
                   (pf.get("token_parity") is True or
                    (isinstance(pf.get("logits_rel"), (int, float)) and pf.get("logits_rel") <= 1e-3)))
    try:
        prec = json.loads((work / "probe_receipt.json").read_text())
    except Exception:
        prec = {}
    psetup = prec.get("setup_s")
    pthreads = prec.get("threads")
    psetup_ok = bool(isinstance(psetup, (int, float)) and psetup > 0 and
                     isinstance(pthreads, int) and not isinstance(pthreads, bool) and pthreads >= 1 and
                     prec.get("ok") is True and prec.get("failed") == 0)
    ok = bool(rc == 0 and base_ok and psetup_ok)
    rec = {
        "ok": ok, "rc": rc, "numeric_accept_ok": base_ok,
        "pack_sha256": raw.get("pack_sha256"), "prefill": raw.get("prefill"),
        "graph_sha256": raw.get("graph_sha256"), "model_config": raw.get("model_config"),
        "fixed_prompt": raw.get("fixed_prompt"), "receipt": str(receipt),
        "setup_s": psetup, "threads": pthreads,
        "parallel_setup": {"setup_s": psetup, "threads": pthreads, "ok": psetup_ok,
                           "probe": "exl3_lfm3_realprefill_perf_parity_probe.cpp"},
        "utc": now(),
    }
    write_json(gate_out / "parity_phase.json", rec)
    print(json.dumps({"phase": "parity", "ok": ok, "numeric_accept_ok": base_ok}))
    return 0 if ok else 1


def _ensure_selection(a, tool, work, gate_out):
    sel_json = work / "selection.json"
    if not sel_json.is_file() or not (work / "selection.txt").is_file():
        p1 = subprocess.run([sys.executable, str(tool), "--phase", "select", "--pack", a.pack,
                             "--workdir", str(work), "--receipt", str(sel_json)],
                            capture_output=True, text=True, timeout=600)
        (gate_out / "measure_select.log").write_text((p1.stdout or "") + (p1.stderr or ""))
        if p1.returncode != 0:
            return None
    try:
        sel_obj = json.loads(sel_json.read_text())
        if sha256_file(pathlib.Path(a.pack)) != sel_obj.get("pack_sha256"):
            return None
    except Exception:
        return None
    return sel_json


def measure(a):
    root = pathlib.Path(a.root)
    gate_out = pathlib.Path(a.gate_out)
    bindir = pathlib.Path(a.build_dir)
    tool = root / "tools" / "exl3_lfm3_graph_replay_cached_prefill_perf_r18.py"
    work = gate_out / "measure_work"
    repeat_window = getattr(a, "repeat_window", "") or ""
    aggregate_chunks = getattr(a, "aggregate_chunks", None)
    if repeat_window:
        if os.environ.get("EXL3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R18_ISOLATED") != "1":
            write_json(gate_out / "measure_phase.json", {"ok": False, "error": "chunk measure requires driver isolation",
                                                         "utc": now()})
            print(json.dumps({"phase": "measure", "ok": False, "error": "not isolated"}))
            return 1
        work.mkdir(parents=True, exist_ok=True)
        sel_json = _ensure_selection(a, tool, work, gate_out)
        if sel_json is None:
            write_json(gate_out / "measure_phase.json", {"ok": False, "error": "select/pack hash failed", "utc": now()})
            print(json.dumps({"phase": "measure", "ok": False, "error": "select/pack hash failed"}))
            return 1
        idx = repeat_window.split("/", 1)[0]
        chunks_dir = gate_out / "measure_chunks"
        chunks_dir.mkdir(parents=True, exist_ok=True)
        chunk_rcpt = chunks_dir / f"chunk_{idx}.json"
        chunk_raw = chunks_dir / f"raw_{idx}.json"
        cmd = [sys.executable, str(tool), "--phase", "measure", "--pack", a.pack,
               "--probe", str(bindir / "exl3_lfm3_graph_replay_cached_prefill_perf_r18_probe"),
               "--workdir", str(work), "--selection", str(sel_json),
               "--raw-receipt", str(chunk_raw), "--receipt", str(chunk_rcpt),
               "--repeat-window", repeat_window, "--timeout", str(min(int(a.timeout), 1200))]
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=min(int(a.timeout), 1200) + 120)
        (gate_out / "measure_phase.log").write_text((p.stdout or "") + (p.stderr or ""))
        ok = p.returncode == 0
        write_json(gate_out / "measure_phase.json", {"ok": ok, "rc": p.returncode, "receipt": str(chunk_rcpt),
                                                     "repeat_window": repeat_window, "utc": now()})
        print(json.dumps({"phase": "measure-chunk", "window": repeat_window, "ok": ok, "rc": p.returncode}))
        return 0 if ok else 1
    if aggregate_chunks is not None:
        work.mkdir(parents=True, exist_ok=True)
        sel_json = _ensure_selection(a, tool, work, gate_out)
        if sel_json is None:
            write_json(gate_out / "measure_phase.json", {"ok": False, "error": "select/pack hash failed", "utc": now()})
            print(json.dumps({"phase": "measure", "ok": False, "error": "select/pack hash failed"}))
            return 1
        chunks_dir = gate_out / "measure_chunks"
        chunk_paths = sorted(chunks_dir.glob("chunk_*.json"))
        if len(chunk_paths) != 8:
            write_json(gate_out / "measure_phase.json", {"ok": False,
                                                         "error": f"aggregate requires exactly 8 chunk receipts, got {len(chunk_paths)}",
                                                         "chunks": len(chunk_paths), "utc": now()})
            print(json.dumps({"phase": "measure-chunked-aggregate", "ok": False,
                              "error": f"need 8 chunk receipts, got {len(chunk_paths)}"}))
            return 1
        receipt = gate_out / "exl3_lfm3_graph_replay_cached_prefill_perf_r18_measure.json"
        cmd = [sys.executable, str(tool), "--phase", "measure", "--pack", a.pack,
               "--probe", str(bindir / "exl3_lfm3_graph_replay_cached_prefill_perf_r18_probe"),
               "--workdir", str(work), "--selection", str(sel_json),
               "--raw-receipt", str(work / "probe_raw_aggregate.json"), "--receipt", str(receipt),
               "--aggregate-chunks"] + [str(c) for c in chunk_paths]
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        (gate_out / "measure_phase.log").write_text((p.stdout or "") + (p.stderr or ""))
        ok = p.returncode == 0
        write_json(gate_out / "measure_phase.json", {"ok": ok, "rc": p.returncode, "receipt": str(receipt),
                                                     "aggregate_chunks": len(chunk_paths), "utc": now()})
        print(json.dumps({"phase": "measure-chunked-aggregate", "ok": ok, "rc": p.returncode}))
        return 0 if ok else 1
    if os.environ.get("EXL3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R18_ISOLATED") != "1":
        write_json(gate_out / "measure_phase.json", {"ok": False, "error": "measure phase requires driver isolation",
                                                     "utc": now()})
        print(json.dumps({"phase": "measure", "ok": False, "error": "not isolated"}))
        return 1
    work.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    sel_json = work / "selection.json"
    if not sel_json.is_file() or not (work / "selection.txt").is_file():
        p1 = subprocess.run([sys.executable, str(tool), "--phase", "select", "--pack", a.pack,
                             "--workdir", str(work), "--receipt", str(sel_json)],
                            capture_output=True, text=True, timeout=600)
        (gate_out / "measure_select.log").write_text((p1.stdout or "") + (p1.stderr or ""))
        if p1.returncode != 0:
            write_json(gate_out / "measure_phase.json", {"ok": False, "error": "select failed", "utc": now()})
            print(json.dumps({"phase": "measure", "ok": False, "error": "select failed"}))
            return 1
    try:
        sel_obj = json.loads(sel_json.read_text())
        if sha256_file(pathlib.Path(a.pack)) != sel_obj.get("pack_sha256"):
            write_json(gate_out / "measure_phase.json", {"ok": False, "error": "pack_sha256 mismatch at measure",
                                                         "utc": now()})
            print(json.dumps({"phase": "measure", "ok": False, "error": "pack_sha256 mismatch"}))
            return 1
    except Exception as e:
        write_json(gate_out / "measure_phase.json", {"ok": False, "error": f"pack hash check failed: {e}",
                                                     "utc": now()})
        print(json.dumps({"phase": "measure", "ok": False, "error": "pack hash check failed"}))
        return 1
    receipt = gate_out / "exl3_lfm3_graph_replay_cached_prefill_perf_r18_measure.json"
    cmd = [sys.executable, str(tool), "--phase", "measure", "--pack", a.pack,
           "--probe", str(bindir / "exl3_lfm3_graph_replay_cached_prefill_perf_r18_probe"),
           "--workdir", str(work), "--selection", str(sel_json),
           "--raw-receipt", str(work / "probe_raw.json"), "--receipt", str(receipt),
           "--timeout", str(min(int(a.timeout), 2400))]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=min(int(a.timeout), 2400) + 120)
    (gate_out / "measure_phase.log").write_text((p.stdout or "") + (p.stderr or ""))
    ok = p.returncode == 0
    write_json(gate_out / "measure_phase.json", {"ok": ok, "rc": p.returncode, "receipt": str(receipt),
                                                 "utc": now()})
    print(json.dumps({"phase": "measure", "ok": ok, "rc": p.returncode}))
    return 0 if ok else 1


def planted(a):
    gate_out = pathlib.Path(a.gate_out)
    bindir = pathlib.Path(a.build_dir)
    sel = gate_out / "measure_work" / "selection.txt"
    graph = gate_out / "parity_work" / "graph.tsv"
    rows = []
    prows = []
    ok = True
    pok = True
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="exl3_graph_replay_cached_prefill_perf_r18_planted_"))
    try:
        for m in PLANTED:
            exe = bindir / f"neg_{m}"
            if not exe.is_file() or not sel.is_file():
                rows.append({"name": m, "rc": None, "ok": False})
                ok = False
                continue
            wd = tmp / m
            wd.mkdir(parents=True, exist_ok=True)
            cmd = [str(exe), "--pack", a.pack, "--select", str(sel), "--workdir", str(wd),
                   "--receipt", str(wd / "receipt.json")]
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
            (gate_out / f"planted_{m}.log").write_text((p.stdout or "") + (p.stderr or ""))
            rows.append({"name": m, "rc": p.returncode, "ok": p.returncode == 1})
            ok = ok and p.returncode == 1
        for m in PARITY_PLANTED:
            exe = bindir / f"negp_{m}"
            if not exe.is_file() or not graph.is_file():
                prows.append({"name": m, "rc": None, "ok": False})
                pok = False
                continue
            wd = tmp / f"p_{m}"
            wd.mkdir(parents=True, exist_ok=True)
            cmd = [str(exe), "--pack", a.pack, "--graph", str(graph), "--workdir", str(wd),
                   "--receipt", str(wd / "receipt.json")]
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
            (gate_out / f"planted_parity_{m}.log").write_text((p.stdout or "") + (p.stderr or ""))
            prows.append({"name": m, "rc": p.returncode, "ok": p.returncode == 1})
            pok = pok and p.returncode == 1
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    allok = bool(ok and pok)
    write_json(gate_out / "planted_phase.json", {"ok": allok, "planted": rows, "parity_planted": prows,
                                                  "utc": now()})
    print(json.dumps({"phase": "planted", "ok": allok, "planted": len(rows), "parity_planted": len(prows)}))
    return 0 if allok else 1


def gate(a):
    gate_out = pathlib.Path(a.gate_out)
    gate_out.mkdir(parents=True, exist_ok=True)
    if getattr(a, "aggregate_chunks", None) is not None:
        root = pathlib.Path(a.root)
        tool = root / "tools" / "exl3_lfm3_graph_replay_cached_prefill_perf_r18.py"
        work = gate_out / "measure_work"
        work.mkdir(parents=True, exist_ok=True)
        sel_json = _ensure_selection(a, tool, work, gate_out)
        chunks_dir = gate_out / "measure_chunks"
        chunk_paths = sorted(chunks_dir.glob("chunk_*.json"))
        if sel_json is None or len(chunk_paths) != 8:
            write_json(gate_out / "gate_phase.json", {"ok": False, "error": "aggregate chunks/selection incomplete",
                                                      "chunks": len(chunk_paths), "utc": now()})
            print(json.dumps({"phase": "gate", "ok": False, "error": "aggregate chunks incomplete"}))
            return 1
        receipt = gate_out / "exl3_lfm3_graph_replay_cached_prefill_perf_r18_measure.json"
        cmd = [sys.executable, str(tool), "--phase", "measure", "--pack", a.pack,
               "--probe", str(pathlib.Path(a.build_dir) / "exl3_lfm3_graph_replay_cached_prefill_perf_r18_probe"),
               "--workdir", str(work), "--selection", str(sel_json),
               "--raw-receipt", str(work / "probe_raw_aggregate.json"), "--receipt", str(receipt),
               "--aggregate-chunks"] + [str(c) for c in chunk_paths]
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        (gate_out / "aggregate_phase.log").write_text((p.stdout or "") + (p.stderr or ""))
        if p.returncode != 0:
            write_json(gate_out / "gate_phase.json", {"ok": False, "error": "aggregate failed", "utc": now()})
            print(json.dumps({"phase": "gate", "ok": False, "error": "aggregate failed"}))
            return 1
        write_json(gate_out / "measure_phase.json", {"ok": True, "rc": 0, "receipt": str(receipt),
                                                     "aggregate_chunks": len(chunk_paths), "utc": now()})
    try:
        par = json.loads((gate_out / "parity_phase.json").read_text())
    except Exception:
        par = {}
    try:
        meas = json.loads((gate_out / "exl3_lfm3_graph_replay_cached_prefill_perf_r18_measure.json").read_text())
    except Exception:
        meas = {}
    try:
        pl = json.loads((gate_out / "planted_phase.json").read_text())
    except Exception:
        pl = {}
    ok = bool(par.get("ok") is True and meas.get("ok") is True and pl.get("ok") is True)
    write_json(gate_out / "gate_phase.json", {"ok": ok, "parity_ok": par.get("ok"),
                                              "measure_ok": meas.get("ok"), "planted_ok": pl.get("ok"),
                                              "utc": now()})
    print(json.dumps({"phase": "gate", "ok": ok}))
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["build", "parity", "measure", "planted", "gate"], required=True)
    ap.add_argument("--repeat-window", default="")
    ap.add_argument("--aggregate-chunks", nargs="*", default=None)
    ap.add_argument("--root", default=str(pathlib.Path(__file__).resolve().parent.parent))
    ap.add_argument("--build-dir", required=True)
    ap.add_argument("--gate-out", required=True)
    ap.add_argument("--pack",
                    default="/home/ctmar/scratch/unbiased-halo/5d640a-path-a-prep/node2-gate/lfm3_q4.exl3pack")
    ap.add_argument("--timeout", default="2400")
    a = ap.parse_args()
    if a.phase == "build":
        return build(a)
    if a.phase == "parity":
        return parity(a)
    if a.phase == "measure":
        return measure(a)
    if a.phase == "planted":
        return planted(a)
    return gate(a)


if __name__ == "__main__":
    sys.exit(main())
