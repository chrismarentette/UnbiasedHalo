#!/usr/bin/env python3
"""Inner phase script for tools/exl3_lfm3_prefill_graph_capture_prereg.py (card 1082f7).

Phases:
  build  : parallel compile of the PREREG-frozen merged 45513a parallel perf_parity probe
           (tools/exl3_lfm3_realprefill_perf_parity_probe.cpp; precomputed CPU w16 cache hook) + 4 parity
           planted binaries (g++) and the new gfx1151 graph capture/replay probe + 6 planted binaries (hipcc,
           links hipBLAS from the pinned single SDK root).
  parity : run the unchanged 30685a fixed-prompt real LFM3 prefill parity tool (numeric token/logit parity
           token_parity OR logits_rel<=1e-3, repeat bitwise) on the real W1 pack using that frozen perf_parity
           probe; freezes selection.  (parity/planted/graph are the GPU span isolated together by the driver.)
  graph  : run the new graph capture/replay probe inside the driver-owned clean FUNCTIONAL isolation window;
           writes exl3_lfm3_prefill_graph_capture_graph.json (capture-safe hooks/scheduled blobs, eager->replay
           bitwise, node budget guard 4096/8192, fixed prompt, negctls).
  planted: run each planted negative-control binary (6 graph + 4 parity); each MUST exit rc=1 fail-closed.
  gate   : verify parity + graph + planted phase outputs exist and are ok.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import pathlib
import shlex
import shutil
import subprocess
import sys
import tempfile
import time

PLANTED = [
    "STRATA_NEGCTL_EXL3_LFM3_PREFILL_GRAPH_ALLOW_CAPTURE_ZONE_HOST_OP",
    "STRATA_NEGCTL_EXL3_LFM3_PREFILL_GRAPH_SKIP_POINTER_STABILITY",
    "STRATA_NEGCTL_EXL3_LFM3_PREFILL_GRAPH_ALLOW_SHORT_SCHEDULED_BLOB",
    "STRATA_NEGCTL_EXL3_LFM3_PREFILL_GRAPH_SKIP_NODE_GUARD",
    "STRATA_NEGCTL_EXL3_LFM3_PREFILL_GRAPH_SKIP_REPLAY_BITWISE",
    "STRATA_NEGCTL_EXL3_LFM3_PREFILL_GRAPH_SKIP_GRAPH_PARITY",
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
PARITY_PROBE_SRC = "tools/exl3_lfm3_realprefill_perf_parity_probe.cpp"
PARITY_TOOL_SRC = "tools/exl3_lfm3_realprefill.py"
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
                   str(root / PARITY_PROBE_SRC)]
    cmds.append(("exl3_lfm3_realprefill_probe",
                 parity_base + parity_srcs + ["-o", str(bindir / "exl3_lfm3_realprefill_probe")]))
    for m in PARITY_PLANTED:
        cmds.append((f"negp_{m}", [parity_base[0], f"-D{m}"] + parity_base[1:] + parity_srcs +
                     ["-o", str(bindir / f"negp_{m}")]))
    graph_srcs = [str(root / s) for s in GRAPH_CORE_SRCS]
    graph_base = [hipcc, "--offload-arch=gfx1151", "-O3", "-std=c++20", "-ffp-contract=off",
                  "-Wno-unknown-pragmas", f"-I{root / 'include'}",
                  f"-I{root / 'include' / 'strata' / 'hip_compat'}",
                  str(root / "tools" / "exl3_lfm3_prefill_graph_capture_probe.cu")]
    link = [f"-L{sdk_root}/lib", f"-Wl,-rpath,{sdk_root}/lib", "-lhipblas"]
    cmds.append(("exl3_lfm3_prefill_graph_capture_probe",
                 graph_base + graph_srcs + ["-o", str(bindir / "exl3_lfm3_prefill_graph_capture_probe")] + link))
    for m in PLANTED:
        cmds.append((f"neg_{m}", [graph_base[0], f"-D{m}"] + graph_base[1:] + graph_srcs +
                     ["-o", str(bindir / f"neg_{m}")] + link))
    return cmds


def build(a):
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
    compile_cmd = "ROCM_PATH=%s BUILD_JOBS=%d %s %s" % (
        shlex.quote(sdk_root), jobs, shlex.quote(sys.executable),
        " ".join(shlex.quote(x) for x in sys.argv))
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
    t_compile_start = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(jobs, len(cmds))) as ex:
        futs = [ex.submit(run_one, c) for c in cmds]
        for f in concurrent.futures.as_completed(futs):
            name, rc, log, cmd = f.result()
            (gate_out / f"build_{name}.log").write_text(log)
            path = bindir / name
            bins[name] = {"rc": rc, "sha256": sha256_file(path) if path.is_file() else None, "command": cmd}
            if rc != 0:
                ok = False
    compile_s = time.monotonic() - t_compile_start
    # SHA256SUMS manifest for node3 prebuild staging / node3-build.sh verify.
    sums_path = bindir / "SHA256SUMS"
    sums_lines = []
    for name in sorted(bins):
        if bins[name].get("sha256"):
            sums_lines.append(f"{bins[name]['sha256']}  {name}")
    sums_path.write_text("\n".join(sums_lines) + ("\n" if sums_lines else ""))
    prebuild_s = time.monotonic() - t_compile_start
    write_json(gate_out / "build_phase.json", {"ok": ok, "binaries": bins, "gxx": gxx, "hipcc": hipcc,
                                               "sdk_root": sdk_root,
                                               "jobs": jobs, "compile_s": round(compile_s, 4),
                                               "prebuild_s": round(prebuild_s, 4),
                                               "compile_cmd": compile_cmd,
                                               "objects": [],
                                               "compile_mode": "direct_to_binary_no_objects",
                                               "staged_binaries": [
                                                   {"name": n, "sha256": bins[n].get("sha256")}
                                                   for n in sorted(bins)],
                                               "sha256sums_file": str(sums_path),
                                               "sha256sums_sha256": sha256_file(sums_path),
                                               "rocm_path_env": os.environ.get("ROCM_PATH", ""),
                                               "hipcc_env": os.environ.get("HIPCC", ""),
                                               "parity_probe_source": PARITY_PROBE_SRC,
                                               "parity_probe_sha256": sha256_file(root / PARITY_PROBE_SRC),
                                               "parity_tool_source": PARITY_TOOL_SRC,
                                               "parity_tool_sha256": sha256_file(root / PARITY_TOOL_SRC),
                                               "graph_probe_source": "tools/exl3_lfm3_prefill_graph_capture_probe.cu",
                                               "graph_probe_sha256": sha256_file(
                                                   root / "tools/exl3_lfm3_prefill_graph_capture_probe.cu"),
                                               "link_flags": [f"-L{sdk_root}/lib", f"-Wl,-rpath,{sdk_root}/lib",
                                                              "-lhipblas"],
                                               "utc": now()})
    print(json.dumps({"phase": "build", "ok": ok, "binaries": len(bins), "jobs": jobs,
                      "compile_s": round(compile_s, 3), "prebuild_s": round(prebuild_s, 3)}))
    return 0 if ok else 1


def parity(a):
    root = pathlib.Path(a.root)
    gate_out = pathlib.Path(a.gate_out)
    bindir = pathlib.Path(a.build_dir)
    probe = bindir / "exl3_lfm3_realprefill_probe"
    work = gate_out / "parity_work"
    work.mkdir(parents=True, exist_ok=True)
    tool = root / PARITY_TOOL_SRC
    graph_tool = root / "tools" / "exl3_lfm3_prefill_graph_capture.py"
    gwork = gate_out / "graph_work"
    gwork.mkdir(parents=True, exist_ok=True)
    ps = subprocess.run([sys.executable, str(graph_tool), "--phase", "select", "--pack", a.pack,
                         "--workdir", str(gwork), "--receipt", str(gwork / "selection.json")],
                        capture_output=True, text=True, timeout=600)
    (gate_out / "graph_select.log").write_text((ps.stdout or "") + (ps.stderr or ""))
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
        "parity_probe_source": PARITY_PROBE_SRC,
        "parity_probe_sha256": sha256_file(root / PARITY_PROBE_SRC),
        "parity_tool_source": PARITY_TOOL_SRC,
        "parity_tool_sha256": sha256_file(root / PARITY_TOOL_SRC),
        "setup_s": psetup, "threads": pthreads,
        "parallel_setup": {"setup_s": psetup, "threads": pthreads, "ok": psetup_ok,
                           "probe": "exl3_lfm3_realprefill_perf_parity_probe.cpp"},
        "utc": now(),
    }
    write_json(gate_out / "parity_phase.json", rec)
    print(json.dumps({"phase": "parity", "ok": ok, "numeric_accept_ok": base_ok}))
    return 0 if ok else 1


def graph(a):
    root = pathlib.Path(a.root)
    gate_out = pathlib.Path(a.gate_out)
    bindir = pathlib.Path(a.build_dir)
    tool = root / "tools" / "exl3_lfm3_prefill_graph_capture.py"
    if os.environ.get("EXL3_PREFILL_GRAPH_ISOLATED") != "1":
        write_json(gate_out / "graph_phase.json", {"ok": False, "error": "graph phase requires driver isolation",
                                                   "utc": now()})
        print(json.dumps({"phase": "graph", "ok": False, "error": "not isolated"}))
        return 1
    work = gate_out / "graph_work"
    work.mkdir(parents=True, exist_ok=True)
    sel_json = work / "selection.json"
    if not sel_json.is_file() or not (work / "selection.txt").is_file():
        p1 = subprocess.run([sys.executable, str(tool), "--phase", "select", "--pack", a.pack,
                             "--workdir", str(work), "--receipt", str(sel_json)],
                            capture_output=True, text=True, timeout=600)
        (gate_out / "graph_select.log").write_text((p1.stdout or "") + (p1.stderr or ""))
        if p1.returncode != 0:
            write_json(gate_out / "graph_phase.json", {"ok": False, "error": "select failed", "utc": now()})
            print(json.dumps({"phase": "graph", "ok": False, "error": "select failed"}))
            return 1
    receipt = gate_out / "exl3_lfm3_prefill_graph_capture_graph.json"
    cmd = [sys.executable, str(tool), "--phase", "graph", "--pack", a.pack,
           "--probe", str(bindir / "exl3_lfm3_prefill_graph_capture_probe"),
           "--workdir", str(work), "--selection", str(sel_json),
           "--raw-receipt", str(work / "probe_raw.json"), "--receipt", str(receipt),
           "--timeout", str(min(int(a.timeout), 1200))]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=min(int(a.timeout), 1200) + 120)
    (gate_out / "graph_phase.log").write_text((p.stdout or "") + (p.stderr or ""))
    ok = p.returncode == 0
    write_json(gate_out / "graph_phase.json", {"ok": ok, "rc": p.returncode, "receipt": str(receipt),
                                               "utc": now()})
    print(json.dumps({"phase": "graph", "ok": ok, "rc": p.returncode}))
    return 0 if ok else 1


def planted(a):
    gate_out = pathlib.Path(a.gate_out)
    bindir = pathlib.Path(a.build_dir)
    sel = gate_out / "graph_work" / "selection.txt"
    graph = gate_out / "parity_work" / "graph.tsv"
    rows = []
    prows = []
    ok = True
    pok = True
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="exl3_prefill_graph_planted_"))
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
    try:
        par = json.loads((gate_out / "parity_phase.json").read_text())
    except Exception:
        par = {}
    try:
        meas = json.loads((gate_out / "exl3_lfm3_prefill_graph_capture_graph.json").read_text())
    except Exception:
        meas = {}
    try:
        pl = json.loads((gate_out / "planted_phase.json").read_text())
    except Exception:
        pl = {}
    ok = bool(par.get("ok") is True and meas.get("ok") is True and pl.get("ok") is True)
    write_json(gate_out / "gate_phase.json", {"ok": ok, "parity_ok": par.get("ok"),
                                              "graph_ok": meas.get("ok"), "planted_ok": pl.get("ok"),
                                              "utc": now()})
    print(json.dumps({"phase": "gate", "ok": ok}))
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["build", "parity", "graph", "planted", "gate"], required=True)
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
    if a.phase == "graph":
        return graph(a)
    if a.phase == "planted":
        return planted(a)
    return gate(a)


if __name__ == "__main__":
    sys.exit(main())
