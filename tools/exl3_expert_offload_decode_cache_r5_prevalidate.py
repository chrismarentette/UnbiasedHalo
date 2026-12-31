#!/usr/bin/env python3
"""Script-sha-keyed lightweight node3 prevalidation receipt for card b9fac8 (exl3-expert-offload-decode-cache-r5).

Lightweight mode (NO GPU, NO downloads, NO heavy node3 compile; real W1 pack absent on node3): py_compile,
unittest (zero skips), switches 852 + doc citations gates, frozen PREREG baseline-hash check, deterministic
mock-source real-W1-shaped QFN fixture (node3 dry-run/prevalidation only) + selection + uniform real-blob expert
manifest, driver dry-run, aggregate receipt round-trip + falsy-zero + mutation negctls, missing/truncated pack
fail-closed checks, PLUS:
  * PA directive node3 compile-only hipcc pass on the .cu MEASURE probe (`~/house/jigs/hipcc-prep-check.py`,
    auto-local `--machine ""`, TheRock-7.14.1 gfx1151 -fsyntax-only), recorded as `hipcc_compile_only`
    {ok, probe_sha256, kit, offload_arch, mode, cmd, json_path, json_sha256, result};
  * pinned single-kit SDK fields + runtime-resolved libhipblas negctl (link/run tiny hipblasCreate probe against
    the SAME SDK root, ldd under SDK root, not /opt/rocm, soname matches);
  * parallel setup probe (thread pool reading the 4 expert blobs from the node3 mock-source fixture, hw capped 32) with
    probe source feature checks (std::thread/hardware_concurrency/setup_s/parallel_threads/hipMemcpyAsync/
    hipHostMalloc/ExpertCache/PrefetchCache/prefetch_issue/prefetch_acquire_prefetched/prefetch arm) recording
    setup_s/threads;
  * host-only literal planted-macro rc1 smoke: extract the exact NEGCTL_SMOKE_BEGIN/END block from the .cu probe
    (literal R5 planted macros) and compile/run it with host g++ (normal rc=0, each planted macro rc=1); NO node3
    heavy hipcc/g++ prebuild is run -- compile jobs are emitted in `compile_jobs` for the node2 pack-queue.

Writes `<scratch>/prevalidation/<tool_sha>.json` + copy under `~/house/receipts/prevalidation/<tool_sha>.json`;
receipt is parsed back before exit.  Honest admission fields: compile_mode="lightweight_node3_prevalidation",
admission_ready=false, requires_full_compile_for_admission=true, requires_gpu_measure=true; a fresh node2
BUILD-slot full_compile prevalidation + clean MEASURE gate + cold review is required before node2 admission.
"""
from __future__ import annotations
import concurrent.futures, copy, hashlib, json, os, pathlib, re, shlex, shutil, subprocess, sys, tempfile, time

ROOT = pathlib.Path(__file__).resolve().parent.parent
SCRATCH = pathlib.Path(os.path.expanduser("~/scratch/unbiased-halo/b9fac8-expert-offload-decode-cache-r5"))
HERE = pathlib.Path(os.path.expanduser("~/house/receipts/prevalidation"))
TOOL = ROOT / "tools" / "exl3_expert_offload_decode_cache_r5.py"
TEST = ROOT / "tools" / "test_exl3_expert_offload_decode_cache_r5.py"
PREREG_DRIVER = ROOT / "tools" / "exl3_expert_offload_decode_cache_r5_prereg.py"
PHASE = ROOT / "tools" / "exl3_expert_offload_decode_cache_r5_phase.py"
PROBE_CU = ROOT / "tools" / "exl3_expert_offload_decode_cache_r5_probe.cu"
PREREG = ROOT / "docs" / "EXL3_EXPERT_OFFLOAD_DECODE_CACHE_R5_PREREG.md"
HIPCC_JIG = pathlib.Path(os.environ.get("HIPCC_PREP_CHECK_JIG") or
                         os.path.expanduser("~/house/jigs/hipcc-prep-check.py"))
PROBE_CU_REL = "tools/exl3_expert_offload_decode_cache_r5_probe.cu"
VALIDATOR_VERSION = "exl3-expert-offload-decode-cache-r5-prevalidate-v1"
NODE3_DEVKIT = pathlib.Path(os.environ.get("NODE3_ROCM_DEVKIT") or
                            os.path.expanduser("~/scratch/house/node3-rocm-devkit"))
NODE3_SDK = NODE3_DEVKIT / "install"
NODE3_BUILD_SH = NODE3_DEVKIT / "node3-build.sh"
NODE3_PREBUILD_JOBS = max(1, min(int(os.environ.get("NODE3_PREBUILD_JOBS", "6") or "6"), 6))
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
PLANTED_MACROS = [
    "STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_ALLOW_SHORT_STAGED_BLOB",
    "STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_SKIP_CROSS_ARM_PARITY",
    "STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_SKIP_REPEAT_BITWISE",
    "STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_SKIP_UNIFORM_GUARDS",
    "STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_SKIP_DEQUANT_ONCE",
    "STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_DECODE_CACHE_R5_ALLOW_CACHE_OVERFLOW",
    "STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_DECODE_CACHE_R5_SKIP_CACHE_HIT_ACCOUNTING",
    "STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_DECODE_CACHE_R5_SKIP_CACHE_EVICTION_LRU",
    "STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_DECODE_CACHE_R5_SKIP_LAYER_PREFETCH_OVERLAP",
    "STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_DECODE_CACHE_R5_SKIP_PREFETCH_H2D_ACCOUNTING",
]


def node3_prebuild(root: pathlib.Path, scratch: pathlib.Path) -> dict:
    """(Legacy R3 helper, NOT invoked in R5 cheap-iterative mode) Prebuild R5 probe + 10 planted negctl
    binaries + core objects on a devkit at -j<=6; R5 emits compile_jobs for the node2 pack-queue instead."""
    sdk = NODE3_SDK
    hipcc = sdk / "bin" / "hipcc"
    staging = scratch / "prebuild"
    objdir = staging / "obj"
    bindir = staging / "bin"
    objdir.mkdir(parents=True, exist_ok=True)
    bindir.mkdir(parents=True, exist_ok=True)
    if not hipcc.is_file():
        return {"ok": False, "error": f"node3 devkit hipcc missing: {hipcc}",
                "sdk_root": str(sdk), "jobs": NODE3_PREBUILD_JOBS}
    env = dict(os.environ)
    env["ROCM_PATH"] = str(sdk)
    env["HIP_PATH"] = str(sdk)
    env["HIP_PLATFORM"] = "amd"
    env["PATH"] = f"{sdk}/bin:{sdk}/lib/llvm/bin:" + env.get("PATH", "")
    env["LD_LIBRARY_PATH"] = ":".join([f"{sdk}/lib", f"{sdk}/lib/rocm_sysdeps/lib",
                                       f"{sdk}/lib/llvm/lib", env.get("LD_LIBRARY_PATH", "")])
    base = ["nice", "-n", "19", str(hipcc), "--offload-arch=gfx1151", "-O3", "-std=c++20",
            "-ffp-contract=off", "-Wno-unknown-pragmas",
            f"-I{root / 'include'}", f"-I{root / 'include' / 'strata' / 'hip_compat'}"]
    link_flags = [f"-L{sdk}/lib", f"-Wl,-rpath,{sdk}/lib"]
    jobs_list = []
    for rel in CORE_SRCS:
        obj = objdir / (pathlib.Path(rel).stem + ".o")
        jobs_list.append(("core:" + rel, base + ["-c", str(root / rel), "-o", str(obj)]))
    probe_obj = objdir / "probe.o"
    jobs_list.append(("probe", base + ["-c", str(root / PROBE_CU_REL), "-o", str(probe_obj)]))
    for m in PLANTED_MACROS:
        obj = objdir / f"probe_{m}.o"
        jobs_list.append(("probe:" + m, base + [f"-D{m}", "-c", str(root / PROBE_CU_REL), "-o", str(obj)]))

    def run_compile(item):
        name, cmd = item
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=600, env=env)
            return name, p.returncode, ((p.stdout or "") + (p.stderr or ""))[-4000:], cmd
        except Exception as e:
            return name, 127, str(e), cmd

    ok = True
    t0 = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(NODE3_PREBUILD_JOBS, len(jobs_list))) as ex:
        for name, rc, log, cmd in ex.map(run_compile, jobs_list):
            if rc != 0:
                ok = False
                safe = name.replace(":", "_").replace("STRATA_NEGCTL_", "neg_")
                (staging / f"compile_{safe}.log").write_text(log)
    compile_s = time.monotonic() - t0
    core_objs = [str(objdir / (pathlib.Path(rel).stem + ".o")) for rel in CORE_SRCS]
    binaries = {}
    t_link = time.monotonic()
    if ok:
        link_jobs = [("exl3_expert_offload_decode_cache_r5_probe", [str(probe_obj)] + core_objs)]
        for m in PLANTED_MACROS:
            link_jobs.append((f"neg_{m}", [str(objdir / f"probe_{m}.o")] + core_objs))

        def link_one(item):
            name, objs = item
            out = bindir / name
            cmd = ["nice", "-n", "19", str(hipcc), "--offload-arch=gfx1151", "-std=c++20"] + objs +                   link_flags + ["-o", str(out)]
            try:
                p = subprocess.run(cmd, capture_output=True, text=True, timeout=300, env=env)
                return name, p.returncode, ((p.stdout or "") + (p.stderr or ""))[-4000:], cmd, str(out)
            except Exception as e:
                return name, 127, str(e), cmd, str(out)

        with concurrent.futures.ThreadPoolExecutor(max_workers=min(NODE3_PREBUILD_JOBS, len(link_jobs))) as ex:
            for name, rc, log, cmd, out in ex.map(link_one, link_jobs):
                pp = pathlib.Path(out)
                binaries[name] = {"rc": rc, "sha256": sha256_file(pp) if pp.is_file() and rc == 0 else None,
                                  "command": " ".join(cmd), "path": out}
                if rc != 0:
                    ok = False
                    (staging / f"link_{name}.log").write_text(log)
    link_s = time.monotonic() - t_link
    manifest = staging / "SHA256SUMS"
    if ok:
        lines = []
        for b in sorted(binaries):
            pp = bindir / b
            if pp.is_file():
                lines.append(f"{sha256_file(pp)}  bin/{b}")
        for rel in sorted(CORE_SRCS):
            pp = objdir / (pathlib.Path(rel).stem + ".o")
            if pp.is_file():
                lines.append(f"{sha256_file(pp)}  obj/{pp.name}")
        if (objdir / "probe.o").is_file():
            lines.append(f"{sha256_file(objdir / 'probe.o')}  obj/probe.o")
        manifest.write_text("\n".join(lines) + "\n")
    try:
        vrc, vout, _ = run([str(hipcc), "--version"], 30)
        hipcc_ver = vout.strip().splitlines()[0] if vout.strip() else ""
    except Exception:
        hipcc_ver = ""
    staged_objects = {f"obj/{pp.name}": sha256_file(pp) for pp in sorted(objdir.glob("*.o"))}
    staged_binaries = {b: sha256_file(bindir / b) for b in sorted(binaries)
                       if (bindir / b).is_file()}
    return {
        "ok": bool(ok and len(staged_binaries) == 1 + len(PLANTED_MACROS)),
        "sdk_root": str(sdk), "hipcc": str(hipcc), "hipcc_version": hipcc_ver,
        "kit": "TheRock-7.14.1", "offload_arch": "gfx1151", "mode": "node3_devkit_full_compile_prebuild",
        "build_script": str(NODE3_BUILD_SH), "jobs": NODE3_PREBUILD_JOBS, "j_width": f"-j{NODE3_PREBUILD_JOBS}",
        "nice": 19, "compile_cmd": " ".join(base) + " -c <src> -o <obj>",
        "compile_cmd_repr": " ".join(jobs_list[0][1]) if jobs_list else "",
        "compile_cmd_ok": ok,
        "compile_s": round(compile_s, 6), "link_s": round(link_s, 6),
        "prebuild_s": round(compile_s + link_s, 6),
        "staging_dir": str(staging), "staged_objects": staged_objects,
        "staged_binaries": staged_binaries,
        "manifest_path": str(manifest) if manifest.is_file() else None,
        "manifest_sha256": sha256_file(manifest) if manifest.is_file() else None,
        "scripts": {rel: {"path": str(root / rel), "sha256": sha256_file(root / rel)}
                    for rel in CORE_SRCS + [PROBE_CU_REL]},
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def host_only_planted_smoke(probe: pathlib.Path, scratch: pathlib.Path) -> dict:
    """S1 host-only literal planted-macro rc1 smoke: extract probe NEGCTL_SMOKE block, wrap in main, compile with
    host g++ for unplanted + every literal planted macro, run each; normal rc=0, each planted rc=1.  Cheap (no
    node3 hipcc/g++ prebuild; ~1s total) and bound to the literal source block in the .cu probe."""
    src = probe.read_text()
    b = src.find("// NEGCTL_SMOKE_BEGIN")
    e = src.find("// NEGCTL_SMOKE_END")
    block = src[b:e] if (b >= 0 and e > b) else ""
    body = "#include <cstdio>\nint main(){ bool ok = true;\n" + block + \
           'std::printf("negctl-smoke ok=%d\\n", ok ? 1 : 0); return ok ? 0 : 1; }\n'
    outdir = scratch / "prevalidation" / "s1_negctl_smoke"
    outdir.mkdir(parents=True, exist_ok=True)
    srcp = outdir / "negctl_smoke.cpp"
    srcp.write_text(body)
    cxx = os.environ.get("CXX") or "g++"
    rows = []
    ok = bool(block and ("STRATA_NEGCTL_" in block))
    compile_cmds = {}
    normal_bin = outdir / "negctl_smoke_normal"
    def build_run(binp: pathlib.Path, macro: str | None):
        cmd = [cxx, "-O0", "-std=c++17", str(srcp), "-o", str(binp)]
        if macro:
            cmd.insert(1, f"-D{macro}")
        pr = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        if pr.returncode != 0:
            return 127, str(binp), " ".join(cmd), (pr.stderr or pr.stdout or "")[-500:]
        rr = subprocess.run([str(binp)], capture_output=True, text=True, timeout=10)
        return rr.returncode, str(binp), " ".join(cmd), (rr.stdout or rr.stderr or "")[-120:]
    nrc, nbin, ncmd, nout = build_run(normal_bin, None)
    compile_cmds["normal"] = ncmd
    ok = ok and nrc == 0
    for m in PLANTED_MACROS:
        rc, binp, cmd, out = build_run(outdir / f"neg_{m}", m)
        compile_cmds[m] = cmd
        rows.append({"name": m, "rc": rc, "ok": rc == 1, "stdout": out.strip()})
        ok = ok and rc == 1
    return {
        "ok": bool(ok and nrc == 0 and len(rows) == len(PLANTED_MACROS)),
        "normal_rc": nrc, "rows": rows, "source_path": str(srcp),
        "source_sha256": sha256_file(srcp), "probe_sha256": sha256_file(probe),
        "extracted_literal_macros": len(PLANTED_MACROS),
        "mode": "host_only_gpp_negctl_smoke_extracted_probe_block",
        "compile_cmds": compile_cmds,
        "note": "unplanted rc=0; each literal planted macro rc=1; full GPU parity planted teeth on node2 planted phase",
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def sha256_file(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run(cmd, timeout, cwd=None):
    p = subprocess.run(cmd, cwd=str(cwd or ROOT), capture_output=True, text=True, timeout=timeout)
    return p.returncode, p.stdout or "", p.stderr or ""


def main() -> int:
    t_start = time.monotonic()
    sys.path.insert(0, str(ROOT / "tools"))
    import exl3_expert_offload_decode_cache_r5 as A  # noqa: E402
    from test_exl3_expert_offload_decode_cache_r5 import good_receipt  # noqa: E402

    checks = []
    ok_all = True
    def add(name, ok, detail=""):
        nonlocal ok_all
        checks.append({"name": name, "ok": bool(ok), "detail": detail})
        if not ok:
            ok_all = False
        print(f"{'PASS' if ok else 'FAIL'} {name} {detail}")

    py_files = [TOOL, TEST, PREREG_DRIVER, PHASE, pathlib.Path(__file__).resolve()]
    rc, out, err = run([sys.executable, "-m", "py_compile"] + [str(p) for p in py_files], 60)
    add("py_compile", rc == 0, (err or out).strip()[-200:] if rc else "")
    rc, out, err = run([sys.executable, "-m", "unittest", str(TEST)], 300)
    combined = (out or "") + (err or "")
    add("unittest_no_skips", rc == 0 and "skipped" not in combined.lower(),
        combined.strip().splitlines()[-1] if combined.strip() else "")
    rc, out, err = run([sys.executable, str(ROOT / "tools/check_switches.py"), "."], 60)
    add("check_switches_852", rc == 0 and "PASS:" in out and "852" in out,
        out.strip().splitlines()[-1] if out.strip() else err[-200:])
    rc, out, err = run([sys.executable, str(ROOT / "tools/check_doc_citations.py"), str(ROOT)], 60)
    add("check_doc_citations", rc == 0, out.strip().splitlines()[-1] if out.strip() else err[-200:])

    pm = A.parse_prereg_frozen_hashes(PREREG)
    actual = {rel: (sha256_file(ROOT / rel) if (ROOT / rel).is_file() else None) for rel in A.BASELINE_FILES}
    base_ok, base_errs = A.validate_baseline_hashes(pm, actual) if pm else (False, ["PREREG missing/unparsed"])
    add("prereg_baseline_matches", base_ok, "; ".join(base_errs))
    plan = A.dry_run_plan()
    add("dry_run_plan", plan["gate"] == A.EXPECTED_GATE and
        plan["thresholds"]["dequant_max_rel"] == 1e-3 and
        plan["thresholds"]["gemm_max_rel"] == 2e-2 and
        plan["thresholds"]["cross_arm_max_rel"] == 2e-2 and
        plan["thresholds"]["gpu_floor_pct"] == 20.0, "")
    drv = subprocess.run([sys.executable, str(PREREG_DRIVER), "--dry-run"], cwd=str(ROOT),
                         capture_output=True, text=True)
    try:
        drv_plan = json.loads(drv.stdout)
        drv_ok = (drv.returncode == 0 and drv_plan.get("gate") == A.EXPECTED_GATE and
                  "measure" in (drv_plan.get("stages") or []))
    except Exception:
        drv_ok = False
    add("driver_dry_run", drv_ok, f"rc={drv.returncode}")

    n3_prebuild = {"ok": False, "error": "not run"}
    tmpdir = pathlib.Path(tempfile.mkdtemp(prefix="exl3_offload_preval_"))
    try:
        p1, p2 = tmpdir / "a.exl3pack", tmpdir / "b.exl3pack"
        i1 = A.make_fixture(p1, mock_source=True)
        i2 = A.make_fixture(p2, mock_source=True)
        qsum = A.Q.validate_qfn_pack(p1)
        sub = A.select_subset(p1)
        add("fixture_deterministic_mock_source", i1["sha256"] == i2["sha256"] == A.EXPECTED_MOCK_FIXTURE_SHA256 and
            p1.read_bytes() == p2.read_bytes() and qsum["family"] == "qwen4exp" and
            qsum["expert_layers"] == 2 and sub["uniform_layout"] is True and
            sub["mixed_rate"] is False and
            len(sub["expert_blobs"]) == 4 and len({b["blob_bytes"] for b in sub["expert_blobs"]}) == 1,
            f"mock_sha={i1['sha256'][:16]} real_source_absent_on_node3")
        g = good_receipt()
        gok, gerr = A.validate_gate_receipt_obj(g, check_prereg=True)
        add("receipt_roundtrip_valid", gok, gerr[:200])
        bz = copy.deepcopy(g)
        bz["parity"]["parity_block"]["dequant_max_rel"] = 1e-3
        bz["parity"]["parity_block"]["gemm_max_rel"] = 2e-2
        bz["parity"]["parity_block"]["cross_arm_max_rel"] = 2e-2
        add("receipt_threshold_boundary_valid", A.validate_gate_receipt_obj(bz)[0])
        z = copy.deepcopy(g)
        z["parity"]["parity_block"]["dequant_max_rel"] = 0.0
        z["parity"]["parity_block"]["gemm_max_rel"] = 0.0
        z["parity"]["parity_block"]["cross_arm_max_rel"] = 0.0
        add("receipt_zero_metrics_valid", A.validate_gate_receipt_obj(z)[0])
        par_mg = copy.deepcopy(g["mixed_family_guards"])
        meas_mg_incomplete = {k: v for k, v in par_mg.items() if not k.startswith("v8_")}
        merged_mg = A.merge_mixed_family_guards(par_mg, meas_mg_incomplete)
        gm = copy.deepcopy(g)
        gm["mixed_family_guards"] = merged_mg
        add("guard_merge_measure_missing_v8_valid",
            all(merged_mg.get(k) is True for k in ("v8_peer_refusal_empty_uniform", "v8_uniform_open_allowed",
                                                   "v8_sized_open_allowed")) and
            A.validate_gate_receipt_obj(gm)[0])
        try:
            A.merge_mixed_family_guards(meas_mg_incomplete, meas_mg_incomplete)
            incomplete_refused = False
        except ValueError:
            incomplete_refused = True
        add("guard_merge_incomplete_fail_closed", incomplete_refused)
        conflict = copy.deepcopy(par_mg)
        conflict["default_profile_allowed"] = False
        try:
            A.merge_mixed_family_guards(par_mg, conflict)
            conflict_refused = False
        except ValueError:
            conflict_refused = True
        add("guard_merge_conflict_fail_closed", conflict_refused)
        mutations = [
            ("dequant_threshold_refused", lambda d: d["parity"]["parity_block"].update(dequant_max_rel=0.0011)),
            ("gemm_threshold_refused", lambda d: d["parity"]["parity_block"].update(gemm_max_rel=0.0201)),
            ("cross_arm_threshold_refused", lambda d: d["parity"]["parity_block"].update(cross_arm_max_rel=0.0201)),
            ("repeat_false_refused", lambda d: d["parity"]["parity_block"].update(repeat_bitwise=False)),
            ("cross_arm_bitwise_false_refused", lambda d: d["parity"]["parity_block"].update(cross_arm_bitwise=False)),
            ("dequant_once_false_refused", lambda d: d["parity"]["parity_block"].update(dequant_once=False)),
            ("parity_counters_refused", lambda d: d["parity"]["parity_block"].update(dequant_calls=23)),
            ("uniform_layout_false_refused", lambda d: d["mixed_family_guards"].update(uniform_layout_verified=False)),
            ("default_profile_false_refused", lambda d: d["mixed_family_guards"].update(default_profile_allowed=False)),
            ("peer_uniform_false_refused", lambda d: d["mixed_family_guards"].update(peer_mode_allowed_uniform=False)),
            ("uniform_cache_false_refused",
             lambda d: d["mixed_family_guards"].update(uniform_cache_allowed_uniform=False)),
            ("engine_mismatch_refused_flag", lambda d: d["mixed_family_guards"].update(engine_staging_mismatch_refused=False)),
            ("engine_zero_refused_flag", lambda d: d["mixed_family_guards"].update(engine_staging_zero_refused=False)),
            ("v8_peer_guard_missing_refused",
             lambda d: d["mixed_family_guards"].pop("v8_peer_refusal_empty_uniform")),
            ("v8_uniform_guard_missing_refused",
             lambda d: d["mixed_family_guards"].pop("v8_uniform_open_allowed")),
            ("v8_sized_guard_missing_refused",
             lambda d: d["mixed_family_guards"].pop("v8_sized_open_allowed")),
            ("scheduled_cap_false_refused",
             lambda d: d["mixed_family_guards"]["scheduled_bounds"].update(staged_matrices=99)),
            ("prefill_h2d_refused", lambda d: d["measure"]["prefill"]["staged"].update(h2d_bytes_prefill=1)),
            ("decode_h2d_refused", lambda d: d["measure"]["decode"]["staged"].update(h2d_bytes_decode=1)),
            ("resident_h2d_load_refused", lambda d: d["measure"]["h2d_bytes"]["resident"].update(load=1)),
            ("resident_prefill_counters_refused",
             lambda d: d["measure"]["prefill"]["resident"].update(prefill_dequant_calls=255)),
            ("staged_resolve_refused", lambda d: d["measure"]["decode"]["staged"].update(decode_resolve_calls=1)),
            ("load_s_zero_refused", lambda d: d["measure"]["load_s"].update(resident=0.0)),
            ("setup_s_zero_refused", lambda d: d["measure"].update(setup_s=0.0)),
            ("threads_zero_refused", lambda d: d["measure"].update(threads=0)),
            ("runtime_negctl_missing_refused", lambda d: d["fail_closed_negctls"].update(runtime=[])),
            ("planted_negctl_rc0_refused", lambda d: d["fail_closed_negctls"]["planted"][0].update(rc=0)),
            ("switches_refused", lambda d: d["switches"].update(registered=853)),
            ("doc_citations_refused", lambda d: d["doc_citations"].update({"pass": False})),
            ("admission_refused", lambda d: d["prevalidation"].update(admission_ready=False)),
            ("compile_mode_refused",
             lambda d: d["prevalidation"].update(compile_mode="lightweight_node3_prevalidation")),
            ("source_identity_stale_refused",
             lambda d: d["prevalidation"]["source_identity"].update(
                 {"tools/exl3_expert_offload_decode_cache_r5.py": "0" * 64})),
            ("binaries_missing_refused", lambda d: d["prevalidation"]["binaries"].popitem()),
            ("hipcc_missing_refused", lambda d: d["prevalidation"].pop("hipcc_compile_only")),
            ("hipcc_probe_sha_refused",
             lambda d: d["prevalidation"]["hipcc_compile_only"].update(probe_sha256="0" * 64)),
            ("hipcc_arch_refused",
             lambda d: d["prevalidation"]["hipcc_compile_only"].update(offload_arch="gfx90a")),
            ("sdk_missing_refused", lambda d: d["prevalidation"].pop("sdk_fields")),
            ("sdk_negctl_refused",
             lambda d: d["prevalidation"]["sdk_fields"]["negctl_runtime_resolved_libhipblas"].update(ok=False)),
            ("cached_rel_threshold_refused", lambda d: d["parity"]["parity_block"].update(cached_max_rel=0.0201)),
            ("cached_ok_false_refused", lambda d: d["parity"]["parity_block"].update(cached_ok=False)),
            ("cache_parity_hits_refused", lambda d: d["parity"]["parity_block"].update(cache_parity_hits=3)),
            ("cache_eviction_lru_false_refused",
             lambda d: d["parity"]["parity_block"].update(cache_lru_eviction_ok=False)),
            ("cache_eviction_boundary_false_refused",
             lambda d: d["parity"]["parity_block"].update(cache_eviction_boundary_ok=False)),
            ("cache_eviction_boundary_counters_refused",
             lambda d: d["parity"]["parity_block"].update(cache_eviction_misses=4)),
            ("cache_exact_boundary_false_refused",
             lambda d: d["parity"]["parity_block"].update(cache_exact_boundary_ok=False)),
            ("cache_exact_boundary_counters_refused",
             lambda d: d["parity"]["parity_block"].update(cache_exact_evictions=1)),
            ("cache_prefill_h2d_refused",
             lambda d: d["measure"]["prefill"]["cached"].update(h2d_bytes_prefill=1)),
            ("cache_decode_h2d_refused",
             lambda d: d["measure"]["decode"]["cached"].update(h2d_bytes_decode=1)),
            ("cache_hit_counter_refused",
             lambda d: d["measure"]["prefill"]["cached"].update(cache_hits=251)),
            ("cache_global_counter_wrong_phase_refused",
             lambda d: d["measure"]["prefill"]["cached"].update(
                 cache_hits=512, cache_misses=0, cache_evictions=0, cache_lookups=512)),
            ("cache_prefill_counter_in_decode_refused",
             lambda d: d["measure"]["decode"]["cached"].update(
                 cache_hits=252, cache_misses=4, cache_evictions=0, cache_lookups=256)),
            ("cache_block_config_refused",
             lambda d: d["measure"]["cache"].update(max_slots=3)),
            ("cache_used_bytes_refused",
             lambda d: d["measure"]["cache"].update(used_bytes_max=A.TOTAL_BLOB_BYTES + 1)),
            ("cache_used_bytes_over_cap_refused",
             lambda d: d["measure"]["cache"].update(used_bytes_max=999999)),
            ("cache_slower_than_staged_refused",
             lambda d: d["measure"]["decode"]["cached"].update(decode_tok_s=1.0)),
            ("comparison_false_refused",
             lambda d: d["measure"]["comparison"].update(ok=False)),
            ("nan_metric_refused", lambda d: d["parity"]["parity_block"].update(dequant_max_rel=float("nan"))),
            ("negative_metric_refused", lambda d: d["parity"]["parity_block"].update(dequant_max_rel=-0.001)),
            ("inf_metric_refused", lambda d: d["parity"]["parity_block"].update(gemm_max_rel=float("inf"))),
            ("psi_refused", lambda d: d["gpu_gate_receipt"].update(psi_mem_avg10_max=6.0)),
            ("gpu_floor_refused", lambda d: d["gpu_gate_receipt"].update(gpu_busy_pct={"mean": 19.9})),
            ("gpu_active_ratio_refused", lambda d: d["gpu_gate_receipt"].update(gpu_active_ratio=0.49)),
            ("gpu_flag_refused", lambda d: d["gpu_gate_receipt"].update(flags=["LOW_GPU_UTIL"])),
            ("isolation_false_refused", lambda d: d["isolation"].update(cleanup_verified=False)),
            ("isolation_hud_refused", lambda d: d["isolation"].update(hud_restored=False)),
            ("isolation_rc_refused", lambda d: d["isolation"].update(exit_rc=1)),
            ("fixture_sha_mismatch_refused", lambda d: d["fixture"].update(sha256="0" * 64)),
            ("fixture_real_source_false_refused", lambda d: d["fixture"].update(real_source_verified=False)),
            ("fixture_mock_true_refused", lambda d: d["fixture"].update(mock_source=True)),
            ("fixture_source_pack_sha_refused",
             lambda d: d["fixture"].update(source_pack_sha256="0" * 64)),
            ("fixture_source_selection_refused",
             lambda d: d["fixture"].update(source_selection_sha256="0" * 64)),
            ("expert_blobs_refused", lambda d: d["expert_blobs"][1].update(blob_bytes=1)),
            ("outer_wrong_refused", lambda d: d.update(outer_gpu_gate_receipt="wrong.json")),
        ]
        for name, mut in mutations:
            bad = copy.deepcopy(g)
            mut(bad)
            add(name, A.validate_gate_receipt_obj(bad)[0] is False)
        rc, out, err = run([sys.executable, str(TOOL), "--phase", "select", "--pack",
                            str(tmpdir / "missing.exl3pack")], 60)
        add("missing_pack_refused", rc != 0)
        trunc = tmpdir / "trunc.exl3pack"
        trunc.write_bytes(p1.read_bytes()[:512])
        rc, out, err = run([sys.executable, str(TOOL), "--phase", "select", "--pack", str(trunc)], 60)
        add("truncated_pack_refused", rc != 0)

        # ---- PA directive: node3 compile-only hipcc pass on the .cu probe (auto-local, --machine "") ----
        probe_sha = sha256_file(PROBE_CU)
        hipcc_dir = SCRATCH / "prevalidation"
        hipcc_dir.mkdir(parents=True, exist_ok=True)
        hipcc_json = hipcc_dir / f"hipcc_compile_only_{probe_sha}.json"
        hipcc_cmd = [sys.executable, str(HIPCC_JIG), "--machine", "", "--root", str(ROOT),
                     "--probe", PROBE_CU_REL, "--json", "--out", str(hipcc_json)]
        hrc, hout, herr = run(hipcc_cmd, 400)
        try:
            hres = json.loads(hipcc_json.read_text())
        except Exception:
            hres = {}
        hprobes = hres.get("probes") if isinstance(hres.get("probes"), list) else []
        hprobe0 = hprobes[0] if hprobes and isinstance(hprobes[0], dict) else {}
        hjson_sha = sha256_file(hipcc_json) if hipcc_json.is_file() else None
        h_ok = bool(hrc == 0 and hres.get("ok") is True and hres.get("offload_arch") == "gfx1151" and
                    hres.get("mode") == "compile_only_fsyntax_only" and bool(hres.get("kit")) and
                    hprobe0.get("ok") is True and hprobe0.get("sha256") == probe_sha)
        add("hipcc_compile_only", h_ok,
            f"rc={hrc} ok={hres.get('ok')} kit={hres.get('kit')} arch={hres.get('offload_arch')} "
            f"mode={hres.get('mode')} probe_sha={hprobe0.get('sha256')}")
        if not h_ok:
            print("hipcc detail:", (hout or herr or (hprobe0.get("output_tail") or ""))[-800:], file=sys.stderr)

        # ---- pinned single-kit SDK fields + runtime-resolved libhipblas negctl ----
        sdk_root = hres.get("sdk") or os.environ.get("ROCM_PATH") or "/home/ctmar/rocm/install"
        hipcc_resolved = hres.get("hipcc") or ""
        hipcc_ver = hres.get("hipcc_version") or ""
        rocm_path_env = os.environ.get("ROCM_PATH", "")
        hipcc_env = os.environ.get("HIPCC", "")
        libso = pathlib.Path(sdk_root) / "lib" / "libhipblas.so"
        lib_realpath = os.path.realpath(libso) if libso.exists() else ""
        soname = ""
        if lib_realpath:
            rre, ore, ere = run(["readelf", "-d", lib_realpath], 30)
            mm = re.search(r"SONAME.*\[([^\]]+)\]", ore)
            soname = mm.group(1) if mm else ""
        probe_src = tmpdir / "libhipblas_negctl.cpp"
        probe_bin = tmpdir / "libhipblas_negctl"
        probe_src.write_text(
            "#include <hipblas/hipblas.h>\n#include <cstdio>\n"
            "int main(){ hipblasHandle_t h=nullptr; hipblasStatus_t st=hipblasCreate(&h); "
            "if(h) hipblasDestroy(h); std::printf(\"st=%d\\n\",(int)st); "
            "return st==HIPBLAS_STATUS_SUCCESS?0:1; }\n")
        cxx = os.environ.get("CXX") or "g++"
        link_cmd = [cxx, "-std=c++17", "-D__HIP_PLATFORM_AMD__", f"-I{sdk_root}/include", str(probe_src),
                    f"-L{sdk_root}/lib", f"-Wl,-rpath,{sdk_root}/lib", f"-Wl,-rpath-link,{sdk_root}/lib",
                    "-lhipblas", "-o", str(probe_bin)]
        lrc, lo, le = run(link_cmd, 120)
        ldd_out = ""
        resolved = ""
        run_rc = None
        if lrc == 0 and probe_bin.is_file():
            env_clean = {k: v for k, v in os.environ.items() if k != "LD_LIBRARY_PATH"}
            try:
                lp = subprocess.run(["ldd", str(probe_bin)], capture_output=True, text=True,
                                    env=env_clean, timeout=60)
                ldd_out = lp.stdout or ""
                for line in ldd_out.splitlines():
                    if "libhipblas.so" in line and "libhipblaslt" not in line:
                        resolved = line.split("=>")[1].strip().split(" ")[0] if "=>" in line else ""
                        break
                rp = subprocess.run([str(probe_bin)], capture_output=True, text=True,
                                    env=env_clean, timeout=60)
                run_rc = rp.returncode
            except Exception:
                run_rc = None
        resolved_real = os.path.realpath(resolved) if resolved.startswith("/") else ""
        sdk_real = os.path.realpath(sdk_root)
        under_sdk = bool(resolved_real and resolved_real.startswith(sdk_real + "/"))
        not_opt = bool(resolved and "/opt/rocm" not in resolved and "/opt/rocm" not in resolved_real)
        soname_match = bool(soname and resolved and os.path.basename(resolved) == soname)
        neg_ok = bool(lrc == 0 and run_rc == 0 and under_sdk and not_opt and soname_match)
        jig_root = hres.get("root") or ""
        source_prep_root_consistent = bool(
            jig_root and os.path.realpath(jig_root) == os.path.realpath(str(ROOT)) and
            hprobe0.get("path") and
            os.path.realpath(hprobe0.get("path")) == os.path.realpath(str(ROOT / PROBE_CU_REL)))
        negctl_rt = {
            "ok": neg_ok, "link_cmd": " ".join(shlex.quote(x) for x in link_cmd), "link_rc": lrc,
            "binary_rc": run_rc, "ldd": [l for l in ldd_out.splitlines() if "libhipblas" in l],
            "ldd_line": next((l for l in ldd_out.splitlines() if "libhipblas.so" in l and
                              "libhipblaslt" not in l), ""),
            "resolved_path": resolved, "resolved_realpath": resolved_real,
            "resolved_soname": os.path.basename(resolved) if resolved else "",
            "under_sdk_root": under_sdk, "not_under_opt_rocm": not_opt, "soname_matches": soname_match,
        }
        sdk_fields = {
            "sdk_root": sdk_root, "sdk_root_realpath": sdk_real,
            "rocm_path": rocm_path_env, "rocm_path_env": rocm_path_env, "hipcc_env": hipcc_env,
            "hipcc": hipcc_resolved, "hipcc_version": hipcc_ver, "kit": hres.get("kit"),
            "offload_arch": hres.get("offload_arch"), "mode": hres.get("mode"),
            "libhipblas_symlink": str(libso), "libhipblas_soname": soname,
            "libhipblas_realpath": lib_realpath,
            "ldd": negctl_rt["ldd"], "runtime_resolved_libhipblas": resolved,
            "negctl_runtime_resolved_libhipblas": negctl_rt,
            "source_root": str(ROOT), "jig_root": jig_root,
            "probe_path": hprobe0.get("path"), "source_prep_root_consistent": source_prep_root_consistent,
            "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        sdk_fields["jig_returned"] = {k: hres.get(k) for k in
                                     ("machine", "sdk", "hipcc", "hipcc_version", "kit", "offload_arch",
                                      "mode", "rocm_path", "libhipblas_soname", "libhipblas_realpath",
                                      "libhipblas_path", "ldd_checks") if k in hres}
        add("sdk_fields", bool(hipcc_ver and soname and lib_realpath and neg_ok and
                               source_prep_root_consistent),
            f"sdk={sdk_root} hipcc={hipcc_resolved} ver={hipcc_ver} soname={soname} "
            f"resolved={resolved} root_consistent={source_prep_root_consistent}")

        # ---- parallel setup probe: 4 expert blobs serial vs thread pool (hw capped 32) + source features ----
        import exl3_pack as X
        pf = X.PackFile(p1, validate=True)
        targets = []
        for lo in pf.expert_layouts:
            for rec in lo["records"]:
                targets.append((rec["offset"], rec["blob_bytes"]))
        t_s0 = time.time()
        for off, nb in targets:
            pf.read_at(off, nb)
        serial_s = time.time() - t_s0
        p_threads = max(1, min(os.cpu_count() or 1, 32))
        t_p0 = time.time()
        with concurrent.futures.ThreadPoolExecutor(max_workers=p_threads) as ex:
            list(ex.map(lambda t: pf.read_at(t[0], t[1]), targets))
        par_s = time.time() - t_p0
        src = PROBE_CU.read_text()
        feat_ok = all(tok in src for tok in (
            "std::thread", "hardware_concurrency", "setup_s", "parallel_threads", "hipMemcpyAsync",
            "hipHostMalloc", "\"resident\"", "\"staged\"", "\"cached\"", "ExpertCache",
            "cache_acquire", "h2d_bytes", "cache_eviction_capacity", "cache_exact_boundary_ok",
            "PrefetchCache", "prefetch_issue", "prefetch_acquire_prefetched", "prefetch_hits",
            "prefetch_sync_waits", "\"prefetch\"",
            "kTotalExperts = 4", "kH = 2048", "kF = 2048",
            "cache_init(e_cache, (int) kTotalExperts - 1", "cache_init(x_cache, (int) kTotalExperts",
            "mode == \"negctl-smoke\"",
            "auto arm_json = [&](const ArmResult& a, const char* name, int arm, bool is_pref)",
            'arm_json(cch, "cached", 2, true)', 'arm_json(cch, "cached", 2, false)',
            'arm_json(pf, "prefetch", 3, true)', 'arm_json(pf, "prefetch", 3, false)'))
        par_ok = bool(feat_ok and p_threads >= 1 and par_s > 0 and serial_s >= 0 and
                      par_s <= max(serial_s * 2.0, serial_s + 0.1))
        parallel_setup = {
            "setup_s": round(par_s, 6), "single_core_est": round(serial_s, 6),
            "threads": p_threads, "threads_cap": 32, "items": len(targets),
            "ok": par_ok, "probe_source_features_ok": bool(feat_ok),
            "mode": "node3_mock_source_fixture_blob_read_threadpool",
            "probe_features": {"threads": "std::thread" in src and "hardware_concurrency" in src,
                               "setup_s_threads_recorded": "setup_s" in src and "parallel_threads" in src,
                               "staged_h2d_memcpy": "hipMemcpyAsync" in src and "hipHostMalloc" in src,
                               "cache_path": "ExpertCache" in src and "cache_acquire" in src and
                                             "\"cached\"" in src,
                               "prefetch_path": "PrefetchCache" in src and "prefetch_issue" in src and
                                                "prefetch_acquire_prefetched" in src and
                                                "\"prefetch\"" in src,
                               "h2d_bytes_recorded": "h2d_bytes" in src},
            "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        add("parallel_setup", par_ok,
            f"setup_s={parallel_setup['setup_s']} single_core_est={parallel_setup['single_core_est']} "
            f"threads={p_threads} items={len(targets)} feat_ok={feat_ok}")
        # ---- node2 compile-job queue metadata (node3 cheap iterative only: NO node3 heavy prebuild) ----
        n_tu = len(CORE_SRCS) + 1 + len(PLANTED_MACROS)
        build_cmd = ("ROCM_PATH=/home/ctmar/rocm/install HIP_PLATFORM=amd BUILD_JOBS=30 python3 "
                     "tools/exl3_expert_offload_decode_cache_r5_phase.py --phase build --root <node2-snapshot> "
                     "--build-dir <gate>/bin --gate-out <gate>")
        n3_prebuild = {
            "ok": True, "compiled": False, "mode": "skipped_node3_heavy_compile_cheap_iterative_only",
            "reason": "worker directive: do NOT run heavy g++/hipcc prebuild compiles on node3; node2 pack-queue",
            "n_tu": n_tu, "jobs": 0,
        }
        add("node2_compile_jobs_queued", n_tu == 23 and len(PLANTED_MACROS) == 10,
            f"n_tu={n_tu} planted={len(PLANTED_MACROS)} mode=node2_pack_queue")
        # ---- S1 manager directive: literal planted-macro rc1 smoke on node3 (host-only, cheap g++ smoke) ----
        s1_smoke = host_only_planted_smoke(PROBE_CU, SCRATCH)
        add("s1_planted_macro_rc1_smoke", s1_smoke.get("ok") is True,
            f"normal_rc={s1_smoke.get('normal_rc')} rows={[(r.get('name'), r.get('rc')) for r in s1_smoke.get('rows', [])]}")
        host_smoke = dict(s1_smoke)
        host_smoke["s1_planted_macro_smoke_ok"] = s1_smoke.get("ok") is True

        if hipcc_json.is_file():
            try:
                HERE.mkdir(parents=True, exist_ok=True)
                shutil.copy2(hipcc_json, HERE / hipcc_json.name)
            except Exception:
                pass
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

    script_sha = sha256_file(TOOL)
    out_path = SCRATCH / "prevalidation" / f"{script_sha}.json"
    compile_jobs = [{
        "id": "r5-node2-fullcompile",
        "n_tu": len(CORE_SRCS) + 1 + len(PLANTED_MACROS),
        "est_wall_s": 35.0,
        "s1_receipt": str(out_path),
        "cmd": "ROCM_PATH=/home/ctmar/rocm/install HIP_PLATFORM=amd BUILD_JOBS=30 python3 "
               "tools/exl3_expert_offload_decode_cache_r5_phase.py --phase build --root <node2-snapshot> "
               "--build-dir <gate>/bin --gate-out <gate>",
        "cwd": str(ROOT),
    }]
    hipcc_block = {
        "ok": bool(h_ok), "probe_sha256": probe_sha,
        "kit": hres.get("kit"), "offload_arch": hres.get("offload_arch"), "mode": hres.get("mode"),
        "hipcc_version": hres.get("hipcc_version"), "hipcc": hres.get("hipcc"),
        "sdk_root": sdk_fields.get("sdk_root"), "rocm_path": sdk_fields.get("rocm_path"),
        "libhipblas_soname": sdk_fields.get("libhipblas_soname"),
        "libhipblas_realpath": sdk_fields.get("libhipblas_realpath"),
        "runtime_resolved_libhipblas": sdk_fields.get("runtime_resolved_libhipblas"),
        "cmd": " ".join(shlex.quote(x) for x in hipcc_cmd),
        "json_path": str(hipcc_json), "json_sha256": hjson_sha,
        "house_copy_path": str(HERE / hipcc_json.name), "rc": hrc,
        "result": {"ok": hres.get("ok"), "failed": hres.get("failed"), "total": hres.get("total"),
                   "probes": [{"probe": p.get("probe"), "sha256": p.get("sha256"), "ok": p.get("ok"),
                               "rc": p.get("rc")} for p in hprobes if isinstance(p, dict)]},
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    total_s = max(time.monotonic() - t_start, 1e-9)
    rec = {
        "kind": "exl3-expert-offload-decode-cache-r5-prevalidation",
        "validator_version": VALIDATOR_VERSION,
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "host": os.uname().nodename, "root": str(ROOT),
        "tool_sha256": script_sha,
        "driver_sha256": sha256_file(PREREG_DRIVER) if PREREG_DRIVER.is_file() else None,
        "hipcc_compile_only": hipcc_block,
        "sdk_fields": sdk_fields,
        "parallel_setup": parallel_setup,
        "node3_prebuild": n3_prebuild,
        "compile_jobs": compile_jobs,
        "host_only_planted_smoke": host_smoke,
        "s1_planted_macro_smoke": s1_smoke,
        "stage2_build_data": {
            "n_tu": len(CORE_SRCS) + 1 + len(PLANTED_MACROS),
            "core_tu": len(CORE_SRCS), "probe_tu": 1 + len(PLANTED_MACROS),
            "est_wall_s": 35.0,
            "build_cmd": compile_jobs[0]["cmd"],
            "s1_receipt": {"kind": "exl3-expert-offload-decode-cache-r5-prevalidation",
                           "ok": bool(ok_all and s1_smoke.get("ok") is True),
                           "hipcc_compile_only_ok": bool(h_ok),
                           "s1_planted_macro_rc1_smoke_ok": bool(s1_smoke.get("ok")),
                           "host_only_planted_smoke_ok": bool(host_smoke.get("ok")),
                           "node3_prebuild_compiled": False,
                           "s1_receipt_path": str(out_path),
                           "jobs": 0, "compile_jobs": compile_jobs},
        },
        "scripts": {
            "tool": {"path": str(TOOL), "sha256": script_sha},
            "test": {"path": str(TEST), "sha256": sha256_file(TEST)},
            "probe_cu": {"path": str(PROBE_CU), "sha256": sha256_file(PROBE_CU)},
            "driver": {"path": str(PREREG_DRIVER), "sha256": sha256_file(PREREG_DRIVER)},
            "phase": {"path": str(PHASE), "sha256": sha256_file(PHASE)},
            "prevalidate": {"path": str(pathlib.Path(__file__).resolve()),
                            "sha256": sha256_file(pathlib.Path(__file__).resolve())},
            "host_only_smoke_source": {"path": host_smoke.get("source_path"),
                                       "sha256": host_smoke.get("source_sha256")},
            "prereg": {"path": str(PREREG), "sha256": sha256_file(PREREG) if PREREG.is_file() else None},
        },
        "checks": checks,
        "ok": bool(ok_all),
        "compile_mode": "lightweight_node3_prevalidation",
        "admission_ready": False,
        "requires_full_compile_for_admission": True,
        "requires_gpu_measure": True,
        "full_gate_requirements": [
            "node2 BUILD-slot full_compile prevalidation receipt (ok=true, admission_ready=true)",
            "node3 compile-only hipcc pass recorded (hipcc_compile_only ok=true, probe sha bound, kit/arch/mode) + pinned SDK fields + runtime resolved libhipblas negctl ok",
            "parallel setup setup_s/threads recorded (fixture blob read threadpool + probe) ",
            "node2 pack-queue full compile job (compile_jobs entry: id/n_tu/est_wall_s/s1_receipt/cmd/cwd) builds probe+planted binaries+core objects",
            "node2 real W1 lfm3_q4.exl3pack source (frozen sha) -> deterministic real-blob QFN fixture (26 real EXL3 blobs byte-copied, no re-quantization, double-build equality + per-blob frozen sha); clean MEASURE isolation (driver-owned enter/HUD-stop -> measure -> exit/HUD-start), >=20% GPU floor, resident/staged baseline vs forged cached MoE expert-cache arm load_s/prefill/decode/H2D separate, numeric parity exact/cross-arm/repeat bitwise rel<=0.02, dequant-once counters, cache hit/miss/eviction/LRU accounting, 12 runtime + 10 planted negctls rc1, switches 852/docs PASS, aggregate gate receipt validation",
        ],
        "falsy_zero_checked": True,
        "no_silent_skips": True,
    }
    out_path = SCRATCH / "prevalidation" / f"{script_sha}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(rec, indent=1, sort_keys=True, allow_nan=False) + "\n")
    back = json.loads(out_path.read_text())
    rt_ok = (back.get("ok") is ok_all and back["scripts"]["tool"]["sha256"] == script_sha and
             back.get("admission_ready") is False and
             (back.get("hipcc_compile_only") or {}).get("ok") is True and
             (back.get("hipcc_compile_only") or {}).get("probe_sha256") == probe_sha and
             (back.get("sdk_fields") or {}).get("negctl_runtime_resolved_libhipblas", {}).get("ok") is True and
             (back.get("parallel_setup") or {}).get("ok") is True and
             (back.get("s1_planted_macro_smoke") or {}).get("ok") is True and
             (back.get("host_only_planted_smoke") or {}).get("ok") is True and
             (back.get("s1_planted_macro_smoke") or {}).get("normal_rc") == 0 and
             len((back.get("s1_planted_macro_smoke") or {}).get("rows", [])) == len(PLANTED_MACROS) and
             all(r.get("rc") == 1 for r in (back.get("s1_planted_macro_smoke") or {}).get("rows", [])) and
             (back.get("node3_prebuild") or {}).get("compiled") is False and
             back.get("compile_jobs") and len(back["compile_jobs"]) == 1 and
             back["compile_jobs"][0].get("n_tu") == len(CORE_SRCS) + 1 + len(PLANTED_MACROS) and
             back["compile_jobs"][0].get("s1_receipt") == str(out_path))
    if not rt_ok:
        print("FAIL prevalidation receipt readback", file=sys.stderr)
        return 1
    HERE.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(out_path, HERE / f"{script_sha}.json")
    print(f"prevalidation ok={ok_all} admission_ready=false receipt={out_path}")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
