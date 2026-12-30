#!/usr/bin/env python3
"""Node2/gfx1151 build+bench PREREG runner for the Wave32 EXL3 kernel (card 54aa90, workstream c).

READY FOR A SCHEDULED EXCLUSIVE WINDOW - do not run on node3 and do not run on node2 without orchestrator GO.
Refuses to build/run unless `--window-ack <GO-id>` is supplied on node2 (or a node2-run wrapper execution).
Pass `--dry-run` from any host to print the exact plan without compiling or touching the GPU.

Invocation in the approved window (outer timeout + node2-run wrapper are mandatory):
  ssh node2 'timeout --kill-after=5 1200 python3 ~/house/jigs/node2-run.py --mode build --max-jobs 4 --timeout 900 -- \
      python3 <repo>/tools/exl3_wave32_node2_prereg.py --window-ack <GO> --stage all --work /tmp/exl3_w32_node2'

Stages:
  build  : hipcc gfx1151 compile of src/kernels/exl3_wave32.cu + parity/bench tests; device assembly resource
           extraction gate: every wave32 kernel <= 64 VGPR and 0 spills (fail-closed if unmeasurable, exit 3).
  parity : run tests/hip/exl3_wave32_parity (G1 shape/codebook K=1..8 + rectangular, G2 T=4==T=1 bitwise,
           G3 reconstruct hook, G4 negative controls).
  bench  : run tests/hip/exl3_wave32_bench; PREREG perf gate: T=1 large-matrix achieved GB/s >= 0.85 of the
           same-buffer stream-read roofline kernel; QFN 2560x640 L2-resident and T=4 rows recorded.
All artifacts/JSON go under --work; script does not restart or mutate any inference service/model.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import pathlib
import re
import socket
import subprocess
import sys

PREREG = {
    "card": "54aa90",
    "workstream": "c",
    "arch": "gfx1151",
    "geom": "wave32 tile16x16 block256(8 waves) outputs128 band",
    "gates": {
        "G0_build": "gfx1151 hipcc compile clean; all wave32 kernels VGPR<=64 and spills==0",
        "G1_parity": "tests/hip/exl3_wave32_parity exit 0 (K=1..8 + rectangular; dev-vs-model<=1e-3; dev-vs-ref<=5e-3)",
        "G2_verify": "T=4 outputs bitwise equal T=1 per token",
        "G3_prompt_hook": "reconstruct_inner FP16 bits exact",
        "G4_negctls": "svh*2 >0.1, trellis corrupt >1e-3, invalid shape/k2/T rejected",
        "G5_perf": "T=1 large-matrix achieved GB/s >= 0.85 * same-buffer stream-read baseline GB/s",
    },
}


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


def host_is_node2() -> bool:
    h = socket.gethostname().strip().lower()
    return h == "node2" or h.startswith("node2.")


def build_cmds(root: pathlib.Path, work: pathlib.Path, hipcc: str, rocm: str) -> dict:
    inc = ["-I", str(root / "include"), "-I", str(root / "include/strata/hip_compat"),
           "-I", str(root / "tests/kernels")]
    common = [hipcc, "--offload-arch=gfx1151", "-O3", "-std=c++17", "-ffp-contract=off",
              "-Wno-unknown-pragmas"] + inc
    src = [str(root / "src/kernels/exl3_wave32.cu")]
    parity = common + src + [str(root / "tests/hip/exl3_wave32_parity.cu"), "-o", str(work / "exl3_wave32_parity")]
    bench = common + src + [str(root / "tests/hip/exl3_wave32_bench.cu"), "-o", str(work / "exl3_wave32_bench")]
    # Device-only assembly for VGPR / spill metadata extraction (no device execution).
    res_asm = [hipcc, "--offload-arch=gfx1151", "-O3", "-std=c++17", "-ffp-contract=off",
               "--cuda-device-only", "-S", "-x", "hip", str(root / "src/kernels/exl3_wave32.cu"),
               "-o", str(work / "exl3_wave32_device.s"), "-Rpass-analysis=kernel-resource-usage"] + inc
    # Fallback: direct ROCm clang++ device-only assembly (same idiom as tools/amd_audit/check_wave32_dpp_guard.py).
    clangpp = resolve_tool(rocm, ["lib/llvm/bin/clang++", "llvm/bin/clang++", "bin/amdclang++"])
    fallback = None
    if clangpp:
        fallback = [clangpp, "-O3", "-std=c++17", "-ffp-contract=off", f"--rocm-path={rocm}",
                    "--offload=amdgcn-amd-amdhsa", "--offload-arch=gfx1151", "--cuda-device-only", "-x", "hip",
                    "-S", str(root / "src/kernels/exl3_wave32.cu"), "-o", str(work / "exl3_wave32_device.s"),
                    "-Rpass-analysis=kernel-resource-usage", "-include", "cuda_runtime.h"] + inc
    return {"parity": parity, "bench": bench, "resource_asm": res_asm, "resource_asm_fallback": fallback}


def parse_resources(asm_text: str, diag_text: str) -> dict:
    """Extract VGPR and spill counts from AMDGPU assembly metadata and/or clang resource-usage diagnostics."""
    kernels = []
    # Assembly metadata blocks: hunk around each wave32 kernel name, or generic vgpr_count lines.
    for m in re.finditer(r"([A-Za-z0-9_.$-]*wave32_[A-Za-z0-9_$.]+)", asm_text):
        name = m.group(1)
        chunk = asm_text[m.end():m.end() + 1200]
        v = re.search(r"(?:\.?vgpr_count)\s*[:=]\s*(\d+)", chunk)
        s = re.search(r"(?:\.?vgpr_spill_count)\s*[:=]\s*(\d+)", chunk)
        if v:
            kernels.append({"name": name, "vgpr": int(v.group(1)),
                            "spills": int(s.group(1)) if s else None})
    if not kernels:
        # Some clang versions emit the metadata with the name after the counts; fall back to whole-file max.
        vs = [int(x) for x in re.findall(r"(?:\.?vgpr_count)\s*[:=]\s*(\d+)", asm_text)]
        ss = [int(x) for x in re.findall(r"(?:\.?vgpr_spill_count)\s*[:=]\s*(\d+)", asm_text)]
        if vs:
            for i, v in enumerate(vs):
                kernels.append({"name": f"kernel_{i}", "vgpr": v, "spills": ss[i] if i < len(ss) else None})
    # clang -Rpass-analysis=kernel-resource-usage text: "Function foo uses 64 registers, 0 spills" style.
    if not kernels:
        for m in re.finditer(
                r"Function\s+(\S+).*?uses\s+(\d+)\s+(?:VGPRs?|registers).*?(\d+)\s+spill", diag_text, re.I):
            name = m.group(1)
            if "wave32" in name:
                kernels.append({"name": name, "vgpr": int(m.group(2)), "spills": int(m.group(3))})
    # De-duplicate by name keeping max vgpr/spills.
    dedup: dict[str, dict] = {}
    for k in kernels:
        if not re.search(r"wave32_(gemv|reconstruct)", k["name"]):
            continue
        prev = dedup.get(k["name"])
        if prev is None:
            dedup[k["name"]] = k
        else:
            prev["vgpr"] = max(prev["vgpr"], k["vgpr"])
            if k["spills"] is None or prev["spills"] is None:
                prev["spills"] = None
            else:
                prev["spills"] = max(prev["spills"], k["spills"])
    ks = list(dedup.values())
    return {
        "kernels": ks,
        "max_vgpr": max((k["vgpr"] for k in ks), default=None),
        "max_spills": None if not ks or any(k["spills"] is None for k in ks) else max(k["spills"] for k in ks),
        "measured": bool(ks),
    }


def run(cmd: list[str], cwd: pathlib.Path, timeout: int) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True, timeout=timeout)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(pathlib.Path(__file__).resolve().parent.parent))
    ap.add_argument("--work", default="/tmp/exl3_w32_node2")
    ap.add_argument("--stage", choices=["build", "parity", "bench", "all"], default="all")
    ap.add_argument("--rocm", default=None)
    ap.add_argument("--hipcc", default=None)
    ap.add_argument("--window-ack", default=None, help="orchestrator exclusive-window GO id (required outside --dry-run)")
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--json", default=None)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    root = pathlib.Path(a.root).resolve()
    work = pathlib.Path(a.work).resolve()
    rocm = resolve_rocm(a.rocm)
    hipcc = a.hipcc or resolve_tool(rocm, ["bin/hipcc", "hipcc"]) or "hipcc"
    cmds = build_cmds(root, work, hipcc, rocm)
    report = {"prereg": PREREG, "root": str(root), "work": str(work), "rocm": rocm, "hipcc": hipcc,
              "host": socket.gethostname(), "utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
              "argv": sys.argv, "stage": a.stage, "gates": {}}

    if a.dry_run:
        print("DRY RUN - no compile, no GPU work")
        print(json.dumps(PREREG, indent=2))
        for k, v in cmds.items():
            print(f"{k}: {' '.join(v) if v else '(unavailable: no ROCm clang++ found)'}")
        print(f"parity: {work / 'exl3_wave32_parity'}")
        print(f"bench:  {work / 'exl3_wave32_bench'} --json {work / 'bench.json'} --iters 30")
        return 0

    if not host_is_node2():
        print(f"PREREG SETUP ERROR: this runner targets node2 (hostname={socket.gethostname()}); use --dry-run on node3",
              file=sys.stderr)
        return 3
    if not a.window_ack:
        print("PREREG SETUP ERROR: --window-ack <GO-id> is required (approved node2 exclusive window only)",
              file=sys.stderr)
        return 3
    report["window_ack"] = a.window_ack
    work.mkdir(parents=True, exist_ok=True)
    ok = True

    if a.stage in ("build", "all"):
        b = cmds["parity"]
        r = run(b, root, a.timeout)
        report["gates"]["build_parity_bin"] = {"cmd": b, "rc": r.returncode,
                                               "stderr_tail": r.stderr[-2000:]}
        if r.returncode != 0:
            print("BUILD FAILED (parity):\n" + r.stderr[-4000:], file=sys.stderr)
            ok = False
            b2 = None
        else:
            b2 = cmds["bench"]
            r2 = run(b2, root, a.timeout)
            report["gates"]["build_bench_bin"] = {"cmd": b2, "rc": r2.returncode,
                                                  "stderr_tail": r2.stderr[-2000:]}
            if r2.returncode != 0:
                print("BUILD FAILED (bench):\n" + r2.stderr[-4000:], file=sys.stderr)
                ok = False
        res_cmd = cmds["resource_asm"]
        rr = run(res_cmd, root, a.timeout)
        asm_file = work / "exl3_wave32_device.s"
        res = parse_resources(asm_file.read_text(errors="replace") if asm_file.exists() else "",
                              rr.stderr + "\n" + rr.stdout)
        if not res["measured"] and cmds.get("resource_asm_fallback"):
            res_cmd = cmds["resource_asm_fallback"]
            rr = run(res_cmd, root, a.timeout)
            res = parse_resources(asm_file.read_text(errors="replace") if asm_file.exists() else "",
                                  rr.stderr + "\n" + rr.stdout)
        report["gates"]["resources"] = {"cmd": res_cmd, "rc": rr.returncode, **res,
                                        "diag_tail": (rr.stderr + rr.stdout)[-3000:]}
        if rr.returncode != 0 and not res["measured"]:
            print("RESOURCE GATE SETUP ERROR: device compile/resource probe failed:\n" +
                  (rr.stderr + rr.stdout)[-3000:], file=sys.stderr)
            return 3
        if not res["measured"] or res["max_vgpr"] is None or res["max_spills"] is None:
            print("RESOURCE GATE SETUP ERROR: could not parse VGPR/spill metadata; refusing silent pass\n" +
                  (rr.stderr + rr.stdout)[-3000:], file=sys.stderr)
            return 3
        res_ok = res["max_vgpr"] <= 64 and res["max_spills"] == 0
        report["gates"]["G0_build"] = {"ok": bool(ok and res_ok), "max_vgpr": res["max_vgpr"],
                                       "max_spills": res["max_spills"], "n_kernels": len(res["kernels"])}
        print(f"RESOURCE GATE: max_vgpr={res['max_vgpr']} (<=64) max_spills={res['max_spills']} (==0) "
              f"kernels={len(res['kernels'])} -> {'PASS' if res_ok else 'FAIL'}")
        ok &= res_ok
        if not ok and a.stage == "build":
            print("BUILD/PREREG GATE FAILED", file=sys.stderr)

    if a.stage in ("parity", "all") and ok:
        exe = work / "exl3_wave32_parity"
        r = run([str(exe)], root, a.timeout)
        print(r.stdout)
        if r.stderr:
            print(r.stderr, file=sys.stderr)
        report["gates"]["G1_G4_parity"] = {"cmd": [str(exe)], "rc": r.returncode,
                                          "stdout_tail": r.stdout[-4000:]}
        ok &= r.returncode == 0
        if r.returncode != 0:
            print("PARITY GATE FAILED", file=sys.stderr)

    if a.stage in ("bench", "all") and ok:
        exe = work / "exl3_wave32_bench"
        jp = work / "bench.json"
        r = run([str(exe), "--json", str(jp), "--iters", "30"], root, a.timeout)
        print(r.stdout)
        if r.stderr:
            print(r.stderr, file=sys.stderr)
        bj = None
        if jp.exists():
            bj = json.loads(jp.read_text())
        gate_ok = bool(r.returncode == 0 and bj and bj.get("ok") and bj.get("gate_ratio", 0.0) >= 0.85)
        report["gates"]["G5_perf"] = {"cmd": [str(exe), "--json", str(jp), "--iters", "30"],
                                      "rc": r.returncode, "bench": bj}
        ok &= gate_ok
        print(f"PERF GATE: ratio={bj.get('gate_ratio') if bj else None} (>=0.85) -> {'PASS' if gate_ok else 'FAIL'}")

    report["ok"] = bool(ok)
    jp = pathlib.Path(a.json) if a.json else work / "prereg_report.json"
    jp.parent.mkdir(parents=True, exist_ok=True)
    jp.write_text(json.dumps(report, indent=2) + "\n")
    print(f"PREREG {'OK' if ok else 'FAILED'} report={jp}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
