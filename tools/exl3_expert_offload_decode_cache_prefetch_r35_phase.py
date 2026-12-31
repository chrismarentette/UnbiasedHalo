#!/usr/bin/env python3
"""Inner phase script for tools/exl3_expert_offload_decode_cache_prefetch_r35_prereg.py (card 4643eb).

Phases:
  build   : parallel pinned-SDK hipcc gfx1151 compile of the MEASURE probe (object-level compile + link) and the
            12 planted negative-control binaries; records sdk_root/hipcc/link flags and binary sha256.
  parity  : run tools/exl3_expert_offload_decode_cache_prefetch_r35.py --phase parity on the real-W1-blob QFN fixture (device vs
            host reference parity, repeat/cross-arm bitwise, dequant-once counters, guards, runtime negctls).
  planted : run each planted negctl binary (--mode parity); each MUST exit rc=1.
  measure : run tools/exl3_expert_offload_decode_cache_prefetch_r35.py --phase measure (requires EXL3_OFFLOAD_ISOLATED=1 set by the
            driver-owned isolation boundary; clean/exclusive MEASURE).
  gate    : verify parity/measure/planted phase artifacts exist and are ok.
"""
from __future__ import annotations
import argparse, concurrent.futures, hashlib, json, os, pathlib, shutil, subprocess, sys, time

PLANTED = [
    "STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_ALLOW_SHORT_STAGED_BLOB",
    "STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_SKIP_CROSS_ARM_PARITY",
    "STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_SKIP_REPEAT_BITWISE",
    "STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_SKIP_UNIFORM_GUARDS",
    "STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_SKIP_DEQUANT_ONCE",
    "STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_DECODE_CACHE_PREFETCH_R35_ALLOW_CACHE_OVERFLOW",
    "STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_DECODE_CACHE_PREFETCH_R35_SKIP_PREFETCH_HIT_ACCOUNTING",
    "STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_DECODE_CACHE_PREFETCH_R35_SKIP_ADAPTIVE_LOOKAHEAD",
    "STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_DECODE_CACHE_PREFETCH_R35_SKIP_ADAPTIVE_EPOCH_TUNING",
    "STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_DECODE_CACHE_PREFETCH_R35_SKIP_PHASE_AWARENESS",
    "STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_DECODE_CACHE_PREFETCH_R35_SKIP_DUAL_STREAM",
    "STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_DECODE_CACHE_PREFETCH_R35_SKIP_MULTI_STREAM",
]
PINNED_SDK_ROOT = "/home/ctmar/rocm/install"
CORE_SRCS = [
    "src/prefill/exl3_qfn_model_attach.cpp",
    "src/prefill/exl3_dense_loader_host.cpp",
    "src/prefill/exl3_dense_wiring.cpp",
    "src/prefill/exl3_dense_dispatch.cpp",
    "src/prefill/exl3_dense_callsite.cpp",
    "src/prefill/exl3_prefill_wiring.cpp",
    "src/prefill/exl3_integration.cpp",
    "src/prefill/exl3_prompt.cpp",
    "src/core/exl3_loader.cpp",
    "src/core/exl3_pack.cpp",
    "src/kernels/exl3_dequant_f16.cu",
    "src/kernels/exl3_wave32.cu",
]
PROBE_REL = "tools/exl3_expert_offload_decode_cache_prefetch_r35_probe.cu"
TOOL_REL = "tools/exl3_expert_offload_decode_cache_prefetch_r35.py"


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
    """Single pinned SDK root: honor ROCM_PATH, then HIPCC's kit, else /home/ctmar/rocm/install (no /opt)."""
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
    return str(p) if p.is_file() else ""


def _run(cmd, timeout=900, env=None):
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env)
    return p.returncode, (p.stdout or "") + (p.stderr or "")


def build(a):
    root = pathlib.Path(a.root)
    gate_out = pathlib.Path(a.gate_out)
    gate_out.mkdir(parents=True, exist_ok=True)
    bindir = pathlib.Path(a.build_dir)
    bindir.mkdir(parents=True, exist_ok=True)
    objdir = bindir / "obj"
    objdir.mkdir(parents=True, exist_ok=True)
    sdk_root = resolve_sdk_root()
    hipcc = resolve_hipcc()
    if not hipcc or not pathlib.Path(hipcc).is_file():
        write_json(gate_out / "build_phase.json", {"ok": False, "error": "hipcc not found in resolved pinned SDK",
                                                   "sdk_root": sdk_root, "hipcc": hipcc, "utc": now()})
        print(json.dumps({"phase": "build", "ok": False, "error": "hipcc missing"}))
        return 1
    env = dict(os.environ)
    env["ROCM_PATH"] = sdk_root
    env.setdefault("HIP_PLATFORM", "amd")
    env["PATH"] = f"{sdk_root}/bin:{sdk_root}/lib/llvm/bin:" + env.get("PATH", "")
    env["LD_LIBRARY_PATH"] = ":".join([f"{sdk_root}/lib", f"{sdk_root}/lib/rocm_sysdeps/lib",
                                       f"{sdk_root}/lib/llvm/lib", env.get("LD_LIBRARY_PATH", "")])
    try:
        jobs = max(1, int(os.environ.get("BUILD_JOBS", "8")))
    except ValueError:
        jobs = 8
    base = [hipcc, "--offload-arch=gfx1151", "-O3", "-std=c++20", "-ffp-contract=off", "-Wno-unknown-pragmas",
            f"-I{root / 'include'}", f"-I{root / 'include' / 'strata' / 'hip_compat'}"]
    link_flags = [f"-L{sdk_root}/lib", f"-Wl,-rpath,{sdk_root}/lib"]
    jobs_list = []
    # core objects
    for rel in CORE_SRCS:
        obj = objdir / (pathlib.Path(rel).stem + ".o")
        cmd = base + ["-c", str(root / rel), "-o", str(obj)]
        jobs_list.append(("core:" + rel, cmd))
    # probe objects: normal + 12 planted
    probe_obj = objdir / "probe.o"
    jobs_list.append(("probe", base + ["-c", str(root / PROBE_REL), "-o", str(probe_obj)]))
    for m in PLANTED:
        obj = objdir / f"probe_{m}.o"
        jobs_list.append(("probe:" + m, base + [f"-D{m}", "-c", str(root / PROBE_REL), "-o", str(obj)]))

    def run_one(item):
        name, cmd = item
        try:
            rc, log = _run(cmd, 600, env)
        except Exception as e:
            rc, log = 127, str(e)
        return name, rc, log, cmd

    logs = {}
    ok = True
    t0 = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(jobs, len(jobs_list))) as ex:
        futs = [ex.submit(run_one, j) for j in jobs_list]
        for f in concurrent.futures.as_completed(futs):
            name, rc, log, cmd = f.result()
            logs[name] = (rc, cmd)
            if rc != 0:
                ok = False
                safe = name.replace(":", "_").replace("STRATA_NEGCTL_", "neg_")
                (gate_out / f"build_{safe}.log").write_text(log[-8000:])
    core_objs = [str(objdir / (pathlib.Path(rel).stem + ".o")) for rel in CORE_SRCS]
    bins = {}
    if ok:
        link_jobs = [("exl3_expert_offload_decode_cache_prefetch_r35_probe", [str(probe_obj)] + core_objs)]
        for m in PLANTED:
            link_jobs.append((f"neg_{m}", [str(objdir / f'probe_{m}.o')] + core_objs))

        def link_one(item):
            name, objs = item
            out = bindir / name
            cmd = [hipcc, "--offload-arch=gfx1151", "-std=c++20"] + objs + link_flags + ["-o", str(out)]
            try:
                rc, log = _run(cmd, 300, env)
            except Exception as e:
                rc, log = 127, str(e)
            return name, rc, log, cmd

        with concurrent.futures.ThreadPoolExecutor(max_workers=min(jobs, len(link_jobs))) as ex:
            futs = [ex.submit(link_one, j) for j in link_jobs]
            for f in concurrent.futures.as_completed(futs):
                name, rc, log, cmd = f.result()
                path = bindir / name
                bins[name] = {"rc": rc, "sha256": sha256_file(path) if path.is_file() else None,
                              "command": cmd}
                if rc != 0:
                    ok = False
                    (gate_out / f"link_{name}.log").write_text(log[-8000:])
    build_s = max(time.monotonic() - t0, 1e-9)
    try:
        vrc, vout = _run([hipcc, "--version"], 30, env)
        hipcc_ver = vout.strip().splitlines()[0] if vout.strip() else ""
    except Exception:
        hipcc_ver = ""
    write_json(gate_out / "build_phase.json", {
        "ok": ok, "binaries": bins, "hipcc": hipcc, "hipcc_version": hipcc_ver,
        "sdk_root": sdk_root, "rocm_path_env": os.environ.get("ROCM_PATH", ""),
        "hipcc_env": os.environ.get("HIPCC", ""), "offload_arch": "gfx1151",
        "link_flags": link_flags, "compile_jobs": len(jobs_list) + len(PLANTED) + 1,
        "build_s": build_s, "utc": now(),
    })
    print(json.dumps({"phase": "build", "ok": ok, "binaries": len(bins), "build_s": build_s}))
    return 0 if ok else 1


def parity(a):
    root = pathlib.Path(a.root)
    gate_out = pathlib.Path(a.gate_out)
    bindir = pathlib.Path(a.build_dir)
    out = gate_out / "exl3_expert_offload_decode_cache_prefetch_r35_parity.json"
    cmd = [sys.executable, str(root / TOOL_REL), "--phase", "parity", "--pack", a.pack,
           "--probe", str(bindir / "exl3_expert_offload_decode_cache_prefetch_r35_probe"),
           "--workdir", str(gate_out / "parity_work"), "--gate-out", str(gate_out), "--receipt", str(out)]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=700)
    (gate_out / "parity_phase.log").write_text((p.stdout or "") + (p.stderr or ""))
    try:
        rec = json.loads(out.read_text())
    except Exception:
        rec = {}
    ok = bool(p.returncode == 0 and rec.get("ok") is True)
    write_json(gate_out / "parity_phase.json", {"ok": ok, "rc": p.returncode, "receipt": str(out),
                                                "setup_s": rec.get("setup_s"), "threads": rec.get("threads"),
                                                "model_config": rec.get("model_config"),
                                                "pack_sha256": rec.get("pack_sha256"),
                                                "mixed_family_guards": rec.get("mixed_family_guards"),
                                                "parity": rec.get("parity"), "utc": now()})
    print(json.dumps({"phase": "parity", "ok": ok, "rc": p.returncode}))
    return 0 if ok else 1


def planted(a):
    root = pathlib.Path(a.root)
    gate_out = pathlib.Path(a.gate_out)
    bindir = pathlib.Path(a.build_dir)
    rows = []
    ok = True
    tmp = pathlib.Path(gate_out / "planted_work")
    tmp.mkdir(parents=True, exist_ok=True)
    for m in PLANTED:
        exe = bindir / f"neg_{m}"
        if not exe.is_file():
            rows.append({"name": m, "rc": None, "ok": False})
            ok = False
            continue
        wd = tmp / m
        wd.mkdir(parents=True, exist_ok=True)
        cmd = [str(exe), "--mode", "parity", "--pack", a.pack, "--workdir", str(wd),
               "--receipt", str(wd / "receipt.json")]
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        (gate_out / f"planted_{m}.log").write_text((p.stdout or "") + (p.stderr or ""))
        rows.append({"name": m, "rc": p.returncode, "ok": p.returncode == 1})
        ok = ok and p.returncode == 1
    write_json(gate_out / "planted_phase.json", {"ok": ok, "planted": rows, "utc": now()})
    print(json.dumps({"phase": "planted", "ok": ok, "planted": len(rows)}))
    return 0 if ok else 1


def measure(a):
    root = pathlib.Path(a.root)
    gate_out = pathlib.Path(a.gate_out)
    bindir = pathlib.Path(a.build_dir)
    if os.environ.get("EXL3_OFFLOAD_ISOLATED") != "1":
        write_json(gate_out / "measure_phase.json", {"ok": False, "error": "measure requires driver isolation",
                                                    "utc": now()})
        print(json.dumps({"phase": "measure", "ok": False, "error": "not isolated"}))
        return 1
    out = gate_out / "exl3_expert_offload_decode_cache_prefetch_r35_measure.json"
    cmd = [sys.executable, str(root / TOOL_REL), "--phase", "measure", "--pack", a.pack,
           "--probe", str(bindir / "exl3_expert_offload_decode_cache_prefetch_r35_probe"),
           "--workdir", str(gate_out / "measure_work"), "--gate-out", str(gate_out), "--receipt", str(out),
           "--require-isolated"]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    (gate_out / "measure_phase.log").write_text((p.stdout or "") + (p.stderr or ""))
    try:
        rec = json.loads(out.read_text())
    except Exception:
        rec = {}
    ok = bool(p.returncode == 0 and rec.get("ok") is True)
    write_json(gate_out / "measure_phase.json", {"ok": ok, "rc": p.returncode, "receipt": str(out),
                                                 "setup_s": rec.get("setup_s"), "threads": rec.get("threads"),
                                                 "utc": now()})
    print(json.dumps({"phase": "measure", "ok": ok, "rc": p.returncode}))
    return 0 if ok else 1


def gate(a):
    gate_out = pathlib.Path(a.gate_out)
    try:
        par = json.loads((gate_out / "parity_phase.json").read_text())
        meas = json.loads((gate_out / "measure_phase.json").read_text())
        pl = json.loads((gate_out / "planted_phase.json").read_text())
    except Exception as e:
        write_json(gate_out / "gate_phase.json", {"ok": False, "error": str(e), "utc": now()})
        print(json.dumps({"phase": "gate", "ok": False}))
        return 1
    ok = bool(par.get("ok") is True and meas.get("ok") is True and pl.get("ok") is True)
    write_json(gate_out / "gate_phase.json", {"ok": ok, "parity_ok": par.get("ok"), "measure_ok": meas.get("ok"),
                                              "planted_ok": pl.get("ok"), "utc": now()})
    print(json.dumps({"phase": "gate", "ok": ok}))
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["build", "parity", "planted", "measure", "gate"], required=True)
    ap.add_argument("--root", default=str(pathlib.Path(__file__).resolve().parent.parent))
    ap.add_argument("--build-dir", required=True)
    ap.add_argument("--gate-out", required=True)
    ap.add_argument("--pack", default="")
    a = ap.parse_args()
    if a.phase == "build":
        return build(a)
    if a.phase == "parity":
        return parity(a)
    if a.phase == "planted":
        return planted(a)
    if a.phase == "measure":
        return measure(a)
    return gate(a)


if __name__ == "__main__":
    sys.exit(main())
