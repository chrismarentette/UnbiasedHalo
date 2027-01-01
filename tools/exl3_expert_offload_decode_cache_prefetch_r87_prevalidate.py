#!/usr/bin/env python3
"""Script-sha-keyed lightweight node3 prevalidation receipt for card 021761 (exl3-expert-offload-decode-cache-prefetch-r87).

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
    hipHostMalloc/ExpertCache/cache_acquire/cached arm + PrefetchCache/hit-path direct-index/adaptive epoch
    multi-stream phase-aware tuned adaptive-window [2,3] epochs [8,32] stream-priming arm) recording setup_s/threads.

Writes `<scratch>/prevalidation/<tool_sha>.json` + copy under `~/house/receipts/prevalidation/<tool_sha>.json`;
receipt is parsed back before exit.  Honest admission fields: compile_mode="lightweight_node3_prevalidation",
admission_ready=false, requires_full_compile_for_admission=true, requires_gpu_measure=true; a fresh node2
BUILD-slot full_compile prevalidation + clean MEASURE gate + cold review is required before node2 admission.
"""
from __future__ import annotations
import concurrent.futures, copy, hashlib, json, os, pathlib, re, shlex, shutil, subprocess, sys, tempfile, time

ROOT = pathlib.Path(__file__).resolve().parent.parent
SCRATCH = pathlib.Path(os.path.expanduser("~/scratch/unbiased-halo/021761-expert-offload-decode-cache-prefetch-r87"))
HERE = pathlib.Path(os.path.expanduser("~/house/receipts/prevalidation"))
TOOL = ROOT / "tools" / "exl3_expert_offload_decode_cache_prefetch_r87.py"
TEST = ROOT / "tools" / "test_exl3_expert_offload_decode_cache_prefetch_r87.py"
PREREG_DRIVER = ROOT / "tools" / "exl3_expert_offload_decode_cache_prefetch_r87_prereg.py"
PHASE = ROOT / "tools" / "exl3_expert_offload_decode_cache_prefetch_r87_phase.py"
PROBE_CU = ROOT / "tools" / "exl3_expert_offload_decode_cache_prefetch_r87_probe.cu"
PREREG = ROOT / "docs" / "EXL3_EXPERT_OFFLOAD_DECODE_CACHE_PREFETCH_R87_PREREG.md"
HIPCC_JIG = pathlib.Path(os.environ.get("HIPCC_PREP_CHECK_JIG") or
                         os.path.expanduser("~/house/jigs/hipcc-prep-check.py"))
PROBE_CU_REL = "tools/exl3_expert_offload_decode_cache_prefetch_r87_probe.cu"
VALIDATOR_VERSION = "exl3-expert-offload-decode-cache-prefetch-r87-prevalidate-v1"
BASE_MAIN_SHA = "6158b95292dca73c74587f441327cc7b6dcc2c0f"


def _git_head_sha() -> str:
    try:
        cp = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True,
                            text=True, timeout=15)
        h = (cp.stdout or "").strip()
        if cp.returncode == 0 and len(h) == 40 and all(c in "0123456789abcdef" for c in h):
            return h
    except Exception:
        pass
    return ""


SOURCE_HEAD = _git_head_sha()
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
    "STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_DECODE_CACHE_PREFETCH_R87_ALLOW_CACHE_OVERFLOW",
    "STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_DECODE_CACHE_PREFETCH_R87_SKIP_PREFETCH_HIT_ACCOUNTING",
    "STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_DECODE_CACHE_PREFETCH_R87_SKIP_ADAPTIVE_LOOKAHEAD",
    "STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_DECODE_CACHE_PREFETCH_R87_SKIP_ADAPTIVE_EPOCH_TUNING",
    "STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_DECODE_CACHE_PREFETCH_R87_SKIP_PHASE_AWARENESS",
    "STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_DECODE_CACHE_PREFETCH_R87_SKIP_DUAL_STREAM",
    "STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_DECODE_CACHE_PREFETCH_R87_SKIP_MULTI_STREAM",
]


def node3_prebuild(root: pathlib.Path, scratch: pathlib.Path) -> dict:
    """Prebuild R87 probe + 12 planted negctl binaries + core objects on node3 devkit at -j<=6
    (nice -n 19, leaves a core for nemo-speech), staged under <scratch>/prebuild for node2 link/verify."""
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
        link_jobs = [("exl3_expert_offload_decode_cache_prefetch_r87_probe", [str(probe_obj)] + core_objs)]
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
    import exl3_expert_offload_decode_cache_prefetch_r87 as A  # noqa: E402
    from test_exl3_expert_offload_decode_cache_prefetch_r87 import good_receipt  # noqa: E402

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
            ("decode_h2d_refused", lambda d: d["measure"]["decode"]["staged"].update(h2d_bytes_decode=1)),
            ("resident_h2d_load_refused", lambda d: d["measure"]["h2d_bytes"]["resident"].update(load=1)),
            ("resident_decode_counters_refused",
             lambda d: d["measure"]["decode"]["resident"].update(decode_dequant_calls=255)),
            ("prefill_block_present_refused",
             lambda d: d["measure"].update(prefill={"resident": {}})),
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
                 {"tools/exl3_expert_offload_decode_cache_prefetch_r87.py": "0" * 64})),
            ("binaries_missing_refused", lambda d: d["prevalidation"]["binaries"].popitem()),
            ("hipcc_missing_refused", lambda d: d["prevalidation"].pop("hipcc_compile_only")),
            ("hipcc_probe_sha_refused",
             lambda d: d["prevalidation"]["hipcc_compile_only"].update(probe_sha256="0" * 64)),
            ("hipcc_arch_refused",
             lambda d: d["prevalidation"]["hipcc_compile_only"].update(offload_arch="gfx90a")),
            ("sdk_missing_refused", lambda d: d["prevalidation"].pop("sdk_fields")),
            ("sdk_negctl_refused",
             lambda d: d["prevalidation"]["sdk_fields"]["negctl_runtime_resolved_libhipblas"].update(ok=False)),
            ("prefetch_max_rel_refused", lambda d: d["parity"]["parity_block"].update(prefetch_max_rel=0.0201)),
            ("prefetch_ok_false_refused", lambda d: d["parity"]["parity_block"].update(prefetch_ok=False)),
            ("prefetch_parity_hits_refused", lambda d: d["parity"]["parity_block"].update(prefetch_parity_hits=6)),
            ("prefetch_ev_boundary_false_refused",
             lambda d: d["parity"]["parity_block"].update(prefetch_eviction_boundary_ok=False)),
            ("prefetch_ex_boundary_false_refused",
             lambda d: d["parity"]["parity_block"].update(prefetch_exact_boundary_ok=False)),
            ("prefetch_decode_h2d_refused",
             lambda d: d["measure"]["decode"]["prefetch"].update(h2d_bytes_decode=1)),
            ("prefetch_hit_counter_refused",
             lambda d: d["measure"]["decode"]["prefetch"].update(cache_hits=448)),
            ("prefetch_prefetches_refused",
             lambda d: d["measure"]["decode"]["prefetch"].update(cache_prefetches=62)),
            ("prefetch_cache_config_refused",
             lambda d: d["measure"]["prefetch_cache"].update(max_slots=4)),
            ("prefetch_cache_policy_refused",
             lambda d: d["measure"]["prefetch_cache"].update(policy="lru_deterministic")),
            ("prefetch_cache_old_policy_refused",
             lambda d: d["measure"]["prefetch_cache"].update(
                 policy="hitpath_direct_index_lru_prefetch_lookahead1")),
            ("prefetch_cache_old_r8_policy_refused",
             lambda d: d["measure"]["prefetch_cache"].update(
                 policy="lookahead2_deterministic_prefetch_window_lru")),
            ("prefetch_initial_lookahead_refused",
             lambda d: d["measure"]["prefetch_cache"].update(initial_lookahead=1)),
            ("prefetch_min_lookahead_refused",
             lambda d: d["measure"]["prefetch_cache"].update(min_lookahead=0)),
            ("prefetch_max_lookahead_refused",
             lambda d: d["measure"]["prefetch_cache"].update(max_lookahead=2)),
            ("prefetch_cache_old_r24_epoch_policy_refused",
             lambda d: d["measure"]["prefetch_cache"].update(
                 policy="adaptive_lookahead_stream_priming_lru")),
            ("prefetch_adaptive_epoch_refused",
             lambda d: d["measure"]["prefetch_cache"].update(adaptive_epoch_dispatches=4)),
            ("prefetch_epoch_switches_refused",
             lambda d: d["measure"]["prefetch_cache"].update(epoch_switches=0)),
            ("prefetch_final_epoch_refused",
             lambda d: d["measure"]["prefetch_cache"].update(final_epoch_dispatches=8)),
            ("prefetch_phase_boundary_issues_refused",
             lambda d: d["measure"]["prefetch_cache"].update(decode_phase_boundary_issues=0)),
            ("prefetch_phase_boundary_ok_false_refused",
             lambda d: d["parity"]["parity_block"].update(prefetch_phase_boundary_ok=False)),
            ("prefetch_phase_len_refused",
             lambda d: d["measure"]["prefetch_cache"].update(phase_len=8)),
            ("prefetch_phase_window_refused",
             lambda d: d["measure"]["prefetch_cache"].update(phase_boundary_window=3)),
            ("prefetch_final_lookahead_refused",
             lambda d: d["measure"]["prefetch_cache"].update(final_lookahead=2)),
            ("prefetch_phase_boundary_policy_old_refused",
             lambda d: d["measure"]["prefetch_cache"].update(policy="adaptive_epoch_deeper_window_stream_priming_lru")),
            ("prefetch_decode_epoch_switches_refused",
             lambda d: d["measure"]["decode"]["prefetch"].update(epoch_switches=0)),
            ("prefetch_stream_priming_false_refused",
             lambda d: d["measure"]["prefetch_cache"].update(stream_priming=False)),
            ("prefetch_adaptive_switches_refused",
             lambda d: d["measure"]["prefetch_cache"].update(adaptive_switches=1)),
            ("prefetch_issues_d1_refused",
             lambda d: d["measure"]["prefetch_cache"].update(decode_prefetch_issues_d1=2)),
            ("prefetch_issues_d2_refused",
             lambda d: d["measure"]["prefetch_cache"].update(decode_prefetch_issues_d2=61)),
            ("prefetch_issues_d3_refused",
             lambda d: d["measure"]["prefetch_cache"].update(decode_prefetch_issues_d3=49)),
            ("prefetch_stream_prime_issues_refused",
             lambda d: d["measure"]["prefetch_cache"].update(decode_stream_prime_issues=0)),
            ("prefetch_dual_stream_false_refused",
             lambda d: d["measure"]["prefetch_cache"].update(dual_stream=False)),
            ("prefetch_multi_stream_false_refused",
             lambda d: d["measure"]["prefetch_cache"].update(multi_stream=False)),
            ("prefetch_multi_stream_old_policy_refused",
             lambda d: d["measure"]["prefetch_cache"].update(
                 policy="dual_stream_phase_aware_tuned_adaptive_window_lru")),
            ("prefetch_decode_lane2_refused",
             lambda d: d["measure"]["decode"]["prefetch"].update(stream_phase_lane2_issues=0)),
            ("prefetch_phase_boundary_multi_stream_false_refused",
             lambda d: d["parity"]["parity_block"].update(prefetch_phase_boundary_multi_stream=False)),
            ("prefetch_phase_boundary_lane3_refused",
             lambda d: d["parity"]["parity_block"].update(
                 prefetch_phase_boundary_stream_phase_lane3_issues=0)),
            ("prefetch_phase_boundary_lane4_refused",
             lambda d: d["parity"]["parity_block"].update(
                 prefetch_phase_boundary_stream_phase_lane4_issues=1)),
            ("prefetch_phase_boundary_lane5_refused",
             lambda d: d["parity"]["parity_block"].update(
                 prefetch_phase_boundary_stream_phase_lane5_issues=1)),
            ("prefetch_phase_boundary_lane6_refused",
             lambda d: d["parity"]["parity_block"].update(
                 prefetch_phase_boundary_stream_phase_lane6_issues=1)),
            ("prefetch_phase_boundary_lane7_refused",
             lambda d: d["parity"]["parity_block"].update(
                 prefetch_phase_boundary_stream_phase_lane7_issues=1)),
            ("prefetch_phase_boundary_lane8_refused",
             lambda d: d["parity"]["parity_block"].update(
                 prefetch_phase_boundary_stream_phase_lane8_issues=1)),
            ("prefetch_phase_boundary_lane9_refused",
             lambda d: d["parity"]["parity_block"].update(
                 prefetch_phase_boundary_stream_phase_lane9_issues=1)),
            ("prefetch_phase_boundary_lane10_refused",
             lambda d: d["parity"]["parity_block"].update(
                 prefetch_phase_boundary_stream_phase_lane10_issues=1)),
            ("prefetch_phase_boundary_lane11_refused",
             lambda d: d["parity"]["parity_block"].update(
                 prefetch_phase_boundary_stream_phase_lane11_issues=1)),
            ("prefetch_phase_boundary_lane12_refused",
             lambda d: d["parity"]["parity_block"].update(
                 prefetch_phase_boundary_stream_phase_lane12_issues=1)),
            ("prefetch_phase_boundary_lane13_refused",
             lambda d: d["parity"]["parity_block"].update(
                 prefetch_phase_boundary_stream_phase_lane13_issues=1)),
            ("prefetch_phase_boundary_lane14_refused",
             lambda d: d["parity"]["parity_block"].update(
                 prefetch_phase_boundary_stream_phase_lane14_issues=1)),
            ("prefetch_phase_boundary_lane15_refused",
             lambda d: d["parity"]["parity_block"].update(
                 prefetch_phase_boundary_stream_phase_lane15_issues=1)),
            ("prefetch_phase_boundary_lane16_refused",
             lambda d: d["parity"]["parity_block"].update(
                 prefetch_phase_boundary_stream_phase_lane16_issues=1)),
            ("prefetch_phase_boundary_lane17_refused",
             lambda d: d["parity"]["parity_block"].update(
                 prefetch_phase_boundary_stream_phase_lane17_issues=1)),
            ("prefetch_phase_boundary_lane18_refused",
             lambda d: d["parity"]["parity_block"].update(
                 prefetch_phase_boundary_stream_phase_lane18_issues=1)),
            ("prefetch_phase_boundary_lane19_refused",
             lambda d: d["parity"]["parity_block"].update(
                 prefetch_phase_boundary_stream_phase_lane19_issues=1)),
            ("prefetch_phase_boundary_lane20_refused",
             lambda d: d["parity"]["parity_block"].update(
                 prefetch_phase_boundary_stream_phase_lane20_issues=1)),
            ("prefetch_phase_boundary_lane21_refused",
             lambda d: d["parity"]["parity_block"].update(
                 prefetch_phase_boundary_stream_phase_lane21_issues=1)),
            ("prefetch_phase_boundary_lane22_refused",
             lambda d: d["parity"]["parity_block"].update(
                 prefetch_phase_boundary_stream_phase_lane22_issues=1)),
            ("prefetch_phase_boundary_lane23_refused",
             lambda d: d["parity"]["parity_block"].update(
                 prefetch_phase_boundary_stream_phase_lane23_issues=1)),
            ("prefetch_phase_boundary_lane24_refused",
             lambda d: d["parity"]["parity_block"].update(
                 prefetch_phase_boundary_stream_phase_lane24_issues=1)),
            ("prefetch_phase_boundary_lane25_refused",
             lambda d: d["parity"]["parity_block"].update(
                 prefetch_phase_boundary_stream_phase_lane25_issues=1)),
            ("prefetch_phase_boundary_lane26_refused",
             lambda d: d["parity"]["parity_block"].update(
                 prefetch_phase_boundary_stream_phase_lane26_issues=1)),
            ("prefetch_phase_boundary_lane27_refused",
             lambda d: d["parity"]["parity_block"].update(
                 prefetch_phase_boundary_stream_phase_lane27_issues=1)),
            ("prefetch_phase_boundary_lane28_refused",
             lambda d: d["parity"]["parity_block"].update(
                 prefetch_phase_boundary_stream_phase_lane28_issues=1)),
            ("prefetch_phase_boundary_lane29_refused",
             lambda d: d["parity"]["parity_block"].update(
                 prefetch_phase_boundary_stream_phase_lane29_issues=1)),
            ("prefetch_phase_boundary_lane30_refused",
             lambda d: d["parity"]["parity_block"].update(
                 prefetch_phase_boundary_stream_phase_lane30_issues=1)),
            ("prefetch_phase_boundary_lane31_refused",
             lambda d: d["parity"]["parity_block"].update(
                 prefetch_phase_boundary_stream_phase_lane31_issues=1)),
            ("prefetch_phase_boundary_lane32_refused",
             lambda d: d["parity"]["parity_block"].update(
                 prefetch_phase_boundary_stream_phase_lane32_issues=1)),
            ("prefetch_phase_boundary_lane33_refused",
             lambda d: d["parity"]["parity_block"].update(
                 prefetch_phase_boundary_stream_phase_lane33_issues=1)),
            ("prefetch_phase_boundary_lane34_refused",
             lambda d: d["parity"]["parity_block"].update(
                 prefetch_phase_boundary_stream_phase_lane34_issues=1)),
            ("prefetch_phase_boundary_lane35_refused",
             lambda d: d["parity"]["parity_block"].update(
                 prefetch_phase_boundary_stream_phase_lane35_issues=1)),
            ("prefetch_phase_boundary_lane36_refused",
             lambda d: d["parity"]["parity_block"].update(
                 prefetch_phase_boundary_stream_phase_lane36_issues=1)),
            ("prefetch_phase_boundary_lane37_refused",
             lambda d: d["parity"]["parity_block"].update(
                 prefetch_phase_boundary_stream_phase_lane37_issues=1)),
            ("prefetch_phase_boundary_lane38_refused",
             lambda d: d["parity"]["parity_block"].update(
                 prefetch_phase_boundary_stream_phase_lane38_issues=1)),
            ("prefetch_phase_boundary_lane39_refused",
             lambda d: d["parity"]["parity_block"].update(
                 prefetch_phase_boundary_stream_phase_lane39_issues=1)),
            ("prefetch_phase_boundary_lane40_refused",
             lambda d: d["parity"]["parity_block"].update(
                 prefetch_phase_boundary_stream_phase_lane40_issues=1)),
            ("prefetch_phase_boundary_lane41_refused",
             lambda d: d["parity"]["parity_block"].update(
                 prefetch_phase_boundary_stream_phase_lane41_issues=1)),
            ("prefetch_phase_boundary_lane42_refused",
             lambda d: d["parity"]["parity_block"].update(
                 prefetch_phase_boundary_stream_phase_lane42_issues=1)),
            ("prefetch_phase_boundary_lane43_refused",
             lambda d: d["parity"]["parity_block"].update(
                 prefetch_phase_boundary_stream_phase_lane43_issues=1)),
            ("prefetch_phase_boundary_lane44_refused",
             lambda d: d["parity"]["parity_block"].update(
                 prefetch_phase_boundary_stream_phase_lane44_issues=1)),
            ("prefetch_phase_boundary_lane45_refused",
             lambda d: d["parity"]["parity_block"].update(
                 prefetch_phase_boundary_stream_phase_lane45_issues=1)),
            ("prefetch_phase_boundary_lane46_refused",
             lambda d: d["parity"]["parity_block"].update(
                 prefetch_phase_boundary_stream_phase_lane46_issues=1)),
            ("prefetch_phase_boundary_lane47_refused",
             lambda d: d["parity"]["parity_block"].update(
                 prefetch_phase_boundary_stream_phase_lane47_issues=1)),
            ("prefetch_phase_boundary_lane48_refused",
             lambda d: d["parity"]["parity_block"].update(
                 prefetch_phase_boundary_stream_phase_lane48_issues=1)),
            ("prefetch_phase_boundary_lane49_refused",
             lambda d: d["parity"]["parity_block"].update(
                 prefetch_phase_boundary_stream_phase_lane49_issues=1)),
            ("prefetch_phase_boundary_lane50_refused",
             lambda d: d["parity"]["parity_block"].update(
                 prefetch_phase_boundary_stream_phase_lane50_issues=1)),
            ("prefetch_phase_boundary_lane51_refused",
             lambda d: d["parity"]["parity_block"].update(
                 prefetch_phase_boundary_stream_phase_lane51_issues=1)),
            ("prefetch_phase_boundary_lane52_refused",
             lambda d: d["parity"]["parity_block"].update(
                 prefetch_phase_boundary_stream_phase_lane52_issues=1)),
            ("prefetch_phase_boundary_lane53_refused",
             lambda d: d["parity"]["parity_block"].update(
                 prefetch_phase_boundary_stream_phase_lane53_issues=1)),
            ("prefetch_phase_boundary_lane54_refused",
             lambda d: d["parity"]["parity_block"].update(
                 prefetch_phase_boundary_stream_phase_lane54_issues=1)),
            ("prefetch_phase_boundary_lane55_refused",
             lambda d: d["parity"]["parity_block"].update(
                 prefetch_phase_boundary_stream_phase_lane55_issues=1)),
            ("prefetch_phase_boundary_lane56_refused",
             lambda d: d["parity"]["parity_block"].update(
                 prefetch_phase_boundary_stream_phase_lane56_issues=1)),
            ("prefetch_phase_boundary_lane57_refused",
             lambda d: d["parity"]["parity_block"].update(
                 prefetch_phase_boundary_stream_phase_lane57_issues=1)),
            ("prefetch_phase_boundary_lane58_refused",
             lambda d: d["parity"]["parity_block"].update(
                 prefetch_phase_boundary_stream_phase_lane58_issues=1)),
            ("prefetch_phase_boundary_lane59_refused",
             lambda d: d["parity"]["parity_block"].update(
                 prefetch_phase_boundary_stream_phase_lane59_issues=1)),
            ("prefetch_phase_boundary_lane60_refused",
             lambda d: d["parity"]["parity_block"].update(
                 prefetch_phase_boundary_stream_phase_lane60_issues=1)),
            ("prefetch_phase_boundary_lane61_refused",
             lambda d: d["parity"]["parity_block"].update(
                 prefetch_phase_boundary_stream_phase_lane61_issues=1)),
            ("prefetch_phase_boundary_lane62_refused",
             lambda d: d["parity"]["parity_block"].update(
                 prefetch_phase_boundary_stream_phase_lane62_issues=1)),
            ("prefetch_phase_boundary_lane63_refused",
             lambda d: d["parity"]["parity_block"].update(
                 prefetch_phase_boundary_stream_phase_lane63_issues=1)),
            ("prefetch_phase_boundary_lane64_refused",
             lambda d: d["parity"]["parity_block"].update(
                 prefetch_phase_boundary_stream_phase_lane64_issues=1)),
            ("prefetch_phase_boundary_lane65_refused",
             lambda d: d["parity"]["parity_block"].update(
                 prefetch_phase_boundary_stream_phase_lane65_issues=1)),
            ("prefetch_phase_boundary_lane66_refused",
             lambda d: d["parity"]["parity_block"].update(
                 prefetch_phase_boundary_stream_phase_lane66_issues=1)),
            ("prefetch_phase_boundary_lane67_refused",
             lambda d: d["parity"]["parity_block"].update(
                 prefetch_phase_boundary_stream_phase_lane67_issues=1)),
            ("prefetch_phase_boundary_lane68_refused",
             lambda d: d["parity"]["parity_block"].update(
                 prefetch_phase_boundary_stream_phase_lane68_issues=1)),
            ("prefetch_phase_boundary_lane69_refused",
             lambda d: d["parity"]["parity_block"].update(
                 prefetch_phase_boundary_stream_phase_lane69_issues=1)),
            ("prefetch_phase_boundary_lane70_refused",
             lambda d: d["parity"]["parity_block"].update(
                 prefetch_phase_boundary_stream_phase_lane70_issues=1)),
            ("prefetch_phase_boundary_lane71_refused",
             lambda d: d["parity"]["parity_block"].update(
                 prefetch_phase_boundary_stream_phase_lane71_issues=1)),
            ("prefetch_phase_boundary_lane72_refused",
             lambda d: d["parity"]["parity_block"].update(
                 prefetch_phase_boundary_stream_phase_lane72_issues=1)),
            ("prefetch_phase_boundary_lane73_refused",
             lambda d: d["parity"]["parity_block"].update(
                 prefetch_phase_boundary_stream_phase_lane73_issues=1)),
            ("prefetch_phase_boundary_lane74_refused",
             lambda d: d["parity"]["parity_block"].update(
                 prefetch_phase_boundary_stream_phase_lane74_issues=1)),
            ("prefetch_decode_lane4_refused",
             lambda d: d["measure"]["prefetch_cache"].update(
                 decode_stream_phase_lane4_issues=15)),
            ("prefetch_decode_lane5_refused",
             lambda d: d["measure"]["prefetch_cache"].update(
                 decode_stream_phase_lane5_issues=13)),
            ("prefetch_decode_lane6_refused",
             lambda d: d["measure"]["prefetch_cache"].update(
                 decode_stream_phase_lane6_issues=11)),
            ("prefetch_decode_lane7_refused",
             lambda d: d["measure"]["prefetch_cache"].update(
                 decode_stream_phase_lane7_issues=9)),
            ("prefetch_decode_lane8_refused",
             lambda d: d["measure"]["prefetch_cache"].update(
                 decode_stream_phase_lane8_issues=7)),
            ("prefetch_decode_lane9_refused",
             lambda d: d["measure"]["prefetch_cache"].update(
                 decode_stream_phase_lane9_issues=5)),
            ("prefetch_decode_lane10_refused",
             lambda d: d["measure"]["prefetch_cache"].update(
                 decode_stream_phase_lane10_issues=5)),
            ("prefetch_decode_lane11_refused",
             lambda d: d["measure"]["prefetch_cache"].update(
                 decode_stream_phase_lane11_issues=5)),
            ("prefetch_decode_lane12_refused",
             lambda d: d["measure"]["prefetch_cache"].update(
                 decode_stream_phase_lane12_issues=5)),
            ("prefetch_decode_lane13_refused",
             lambda d: d["measure"]["prefetch_cache"].update(
                 decode_stream_phase_lane13_issues=5)),
            ("prefetch_decode_lane14_refused",
             lambda d: d["measure"]["prefetch_cache"].update(
                 decode_stream_phase_lane14_issues=5)),
            ("prefetch_decode_lane15_refused",
             lambda d: d["measure"]["prefetch_cache"].update(
                 decode_stream_phase_lane15_issues=5)),
            ("prefetch_decode_lane16_refused",
             lambda d: d["measure"]["prefetch_cache"].update(
                 decode_stream_phase_lane16_issues=5)),
            ("prefetch_decode_lane17_refused",
             lambda d: d["measure"]["prefetch_cache"].update(
                 decode_stream_phase_lane17_issues=5)),
            ("prefetch_decode_lane18_refused",
             lambda d: d["measure"]["prefetch_cache"].update(
                 decode_stream_phase_lane18_issues=5)),
            ("prefetch_decode_lane19_refused",
             lambda d: d["measure"]["prefetch_cache"].update(
                 decode_stream_phase_lane19_issues=5)),
            ("prefetch_decode_lane20_refused",
             lambda d: d["measure"]["prefetch_cache"].update(
                 decode_stream_phase_lane20_issues=5)),
            ("prefetch_decode_lane21_refused",
             lambda d: d["measure"]["prefetch_cache"].update(
                 decode_stream_phase_lane21_issues=5)),
            ("prefetch_decode_lane22_refused",
             lambda d: d["measure"]["prefetch_cache"].update(
                 decode_stream_phase_lane22_issues=5)),
            ("prefetch_decode_lane23_refused",
             lambda d: d["measure"]["prefetch_cache"].update(
                 decode_stream_phase_lane23_issues=5)),
            ("prefetch_decode_lane24_refused",
             lambda d: d["measure"]["prefetch_cache"].update(
                 decode_stream_phase_lane24_issues=5)),
            ("prefetch_decode_lane25_refused",
             lambda d: d["measure"]["prefetch_cache"].update(
                 decode_stream_phase_lane25_issues=5)),
            ("prefetch_decode_lane26_refused",
             lambda d: d["measure"]["prefetch_cache"].update(
                 decode_stream_phase_lane26_issues=5)),
            ("prefetch_decode_lane27_refused",
             lambda d: d["measure"]["prefetch_cache"].update(
                 decode_stream_phase_lane27_issues=5)),
            ("prefetch_decode_lane28_refused",
             lambda d: d["measure"]["prefetch_cache"].update(
                 decode_stream_phase_lane28_issues=5)),
            ("prefetch_decode_lane29_refused",
             lambda d: d["measure"]["prefetch_cache"].update(
                 decode_stream_phase_lane29_issues=5)),
            ("prefetch_decode_lane30_refused",
             lambda d: d["measure"]["prefetch_cache"].update(
                 decode_stream_phase_lane30_issues=5)),
            ("prefetch_decode_lane31_refused",
             lambda d: d["measure"]["prefetch_cache"].update(
                 decode_stream_phase_lane31_issues=5)),
            ("prefetch_decode_lane32_refused",
             lambda d: d["measure"]["prefetch_cache"].update(
                 decode_stream_phase_lane32_issues=5)),
            ("prefetch_decode_lane33_refused",
             lambda d: d["measure"]["prefetch_cache"].update(
                 decode_stream_phase_lane33_issues=5)),
            ("prefetch_decode_lane34_refused",
             lambda d: d["measure"]["prefetch_cache"].update(
                 decode_stream_phase_lane34_issues=5)),
            ("prefetch_decode_lane35_refused",
             lambda d: d["measure"]["prefetch_cache"].update(
                 decode_stream_phase_lane35_issues=5)),
            ("prefetch_decode_lane36_refused",
             lambda d: d["measure"]["prefetch_cache"].update(
                 decode_stream_phase_lane36_issues=5)),
            ("prefetch_decode_lane37_refused",
             lambda d: d["measure"]["prefetch_cache"].update(
                 decode_stream_phase_lane37_issues=5)),
            ("prefetch_decode_lane38_refused",
             lambda d: d["measure"]["prefetch_cache"].update(
                 decode_stream_phase_lane38_issues=5)),
            ("prefetch_decode_lane39_refused",
             lambda d: d["measure"]["prefetch_cache"].update(
                 decode_stream_phase_lane39_issues=5)),
            ("prefetch_decode_lane40_refused",
             lambda d: d["measure"]["prefetch_cache"].update(
                 decode_stream_phase_lane40_issues=5)),
            ("prefetch_decode_lane41_refused",
             lambda d: d["measure"]["prefetch_cache"].update(
                 decode_stream_phase_lane41_issues=5)),
            ("prefetch_decode_lane42_refused",
             lambda d: d["measure"]["prefetch_cache"].update(
                 decode_stream_phase_lane42_issues=5)),
            ("prefetch_decode_lane43_refused",
             lambda d: d["measure"]["prefetch_cache"].update(
                 decode_stream_phase_lane43_issues=5)),
            ("prefetch_decode_lane44_refused",
             lambda d: d["measure"]["prefetch_cache"].update(
                 decode_stream_phase_lane44_issues=5)),
            ("prefetch_decode_lane45_refused",
             lambda d: d["measure"]["prefetch_cache"].update(
                 decode_stream_phase_lane45_issues=5)),
            ("prefetch_decode_lane46_refused",
             lambda d: d["measure"]["prefetch_cache"].update(
                 decode_stream_phase_lane46_issues=5)),
            ("prefetch_decode_lane47_refused",
             lambda d: d["measure"]["prefetch_cache"].update(
                 decode_stream_phase_lane47_issues=5)),
            ("prefetch_decode_lane48_refused",
             lambda d: d["measure"]["prefetch_cache"].update(
                 decode_stream_phase_lane48_issues=5)),
            ("prefetch_decode_lane49_refused",
             lambda d: d["measure"]["prefetch_cache"].update(
                 decode_stream_phase_lane49_issues=5)),
            ("prefetch_decode_lane50_refused",
             lambda d: d["measure"]["prefetch_cache"].update(
                 decode_stream_phase_lane50_issues=5)),
            ("prefetch_decode_lane51_refused",
             lambda d: d["measure"]["prefetch_cache"].update(
                 decode_stream_phase_lane51_issues=5)),
            ("prefetch_decode_lane52_refused",
             lambda d: d["measure"]["prefetch_cache"].update(
                 decode_stream_phase_lane52_issues=5)),
            ("prefetch_decode_lane53_refused",
             lambda d: d["measure"]["prefetch_cache"].update(
                 decode_stream_phase_lane53_issues=5)),
            ("prefetch_decode_lane54_refused",
             lambda d: d["measure"]["prefetch_cache"].update(
                 decode_stream_phase_lane54_issues=5)),
            ("prefetch_decode_lane55_refused",
             lambda d: d["measure"]["prefetch_cache"].update(
                 decode_stream_phase_lane55_issues=5)),
            ("prefetch_decode_lane56_refused",
             lambda d: d["measure"]["prefetch_cache"].update(
                 decode_stream_phase_lane56_issues=5)),
            ("prefetch_decode_lane57_refused",
             lambda d: d["measure"]["prefetch_cache"].update(
                 decode_stream_phase_lane57_issues=5)),
            ("prefetch_decode_lane58_refused",
             lambda d: d["measure"]["prefetch_cache"].update(
                 decode_stream_phase_lane58_issues=5)),
            ("prefetch_decode_lane59_refused",
             lambda d: d["measure"]["prefetch_cache"].update(
                 decode_stream_phase_lane59_issues=5)),
            ("prefetch_decode_lane60_refused",
             lambda d: d["measure"]["prefetch_cache"].update(
                 decode_stream_phase_lane60_issues=5)),
            ("prefetch_decode_lane61_refused",
             lambda d: d["measure"]["prefetch_cache"].update(
                 decode_stream_phase_lane61_issues=5)),
            ("prefetch_decode_lane62_refused",
             lambda d: d["measure"]["prefetch_cache"].update(
                 decode_stream_phase_lane62_issues=5)),
            ("prefetch_decode_lane63_refused",
             lambda d: d["measure"]["prefetch_cache"].update(
                 decode_stream_phase_lane63_issues=5)),
            ("prefetch_decode_lane64_refused",
             lambda d: d["measure"]["prefetch_cache"].update(
                 decode_stream_phase_lane64_issues=5)),
            ("prefetch_decode_lane65_refused",
             lambda d: d["measure"]["prefetch_cache"].update(
                 decode_stream_phase_lane65_issues=5)),
            ("prefetch_decode_lane66_refused",
             lambda d: d["measure"]["prefetch_cache"].update(
                 decode_stream_phase_lane66_issues=5)),
            ("prefetch_decode_lane67_refused",
             lambda d: d["measure"]["prefetch_cache"].update(
                 decode_stream_phase_lane67_issues=5)),
            ("prefetch_decode_lane68_refused",
             lambda d: d["measure"]["prefetch_cache"].update(
                 decode_stream_phase_lane68_issues=5)),
            ("prefetch_decode_lane69_refused",
             lambda d: d["measure"]["prefetch_cache"].update(
                 decode_stream_phase_lane69_issues=5)),
            ("prefetch_decode_lane70_refused",
             lambda d: d["measure"]["prefetch_cache"].update(
                 decode_stream_phase_lane70_issues=5)),
            ("prefetch_decode_lane71_refused",
             lambda d: d["measure"]["prefetch_cache"].update(
                 decode_stream_phase_lane71_issues=5)),
            ("prefetch_decode_lane72_refused",
             lambda d: d["measure"]["prefetch_cache"].update(
                 decode_stream_phase_lane72_issues=5)),
            ("prefetch_decode_lane73_refused",
             lambda d: d["measure"]["prefetch_cache"].update(
                 decode_stream_phase_lane73_issues=5)),
            ("prefetch_decode_lane74_refused",
             lambda d: d["measure"]["prefetch_cache"].update(
                 decode_stream_phase_lane74_issues=5)),
            ("prefetch_phase_aware_false_refused",
             lambda d: d["measure"]["prefetch_cache"].update(phase_aware=False)),
            ("prefetch_streams_refused",
             lambda d: d["measure"]["prefetch_cache"].update(prefetch_streams=1)),
            ("prefetch_stream_primary_issues_refused",
             lambda d: d["measure"]["prefetch_cache"].update(decode_stream_primary_issues=0)),
            ("prefetch_stream_phase_issues_refused",
             lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_issues=0)),
            ("prefetch_ev_boundary_hits_refused",
             lambda d: d["parity"]["parity_block"].update(prefetch_eviction_hits=9)),
            ("prefetch_ev_boundary_misses_refused",
             lambda d: d["parity"]["parity_block"].update(prefetch_eviction_misses=0)),
            ("prefetch_ev_boundary_h2d_refused",
             lambda d: d["parity"]["parity_block"].update(prefetch_eviction_h2d_bytes=5 * 6316032)),
            ("prefetch_decode_misses_refused",
             lambda d: d["measure"]["decode"]["prefetch"].update(cache_misses=1)),
            ("prefetch_cache_h2d_exact_false",
             lambda d: d["measure"]["prefetch_cache"].update(h2d_bytes_exact=False)),
            ("prefetch_cache_used_bytes_refused",
             lambda d: d["measure"]["prefetch_cache"].update(used_bytes_max=25264129)),
            ("prefetch_slower_than_staged_refused",
             lambda d: d["measure"]["decode"]["prefetch"].update(decode_tok_s=1.0)),
            ("prefetch_comparison_false_refused",
             lambda d: d["measure"]["comparison"].update(prefetch_decode_not_slower_than_staged=False)),
            ("parity_dequant_calls_r7_refused",
             lambda d: d["parity"]["parity_block"].update(dequant_calls=24)),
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
            ("cache_decode_h2d_refused",
             lambda d: d["measure"]["decode"]["cached"].update(h2d_bytes_decode=1)),
            ("cache_hit_counter_refused",
             lambda d: d["measure"]["decode"]["cached"].update(cache_hits=251)),
            ("cache_global_counter_wrong_phase_refused",
             lambda d: d["measure"]["decode"]["cached"].update(
                 cache_hits=512, cache_misses=0, cache_evictions=0, cache_lookups=512)),
            ("cache_evictions_zero_refused",
             lambda d: d["measure"]["decode"]["cached"].update(
                 cache_hits=448, cache_misses=64, cache_evictions=0, cache_lookups=512)),
            ("cache_block_config_refused",
             lambda d: d["measure"]["cache"].update(max_slots=4)),
            ("cache_used_bytes_refused",
             lambda d: d["measure"]["cache"].update(used_bytes_max=A.CACHE_CONFIG["max_cache_bytes"] + 1)),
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
        p_threads = max(1, min(os.cpu_count() or 1, NODE3_PREBUILD_JOBS))   # node3 second-line cap <= 6
        t_p0 = time.time()
        with concurrent.futures.ThreadPoolExecutor(max_workers=p_threads) as ex:
            list(ex.map(lambda t: pf.read_at(t[0], t[1]), targets))
        par_s = time.time() - t_p0
        src = PROBE_CU.read_text()
        feat_ok = all(tok in src for tok in (
            "std::thread", "hardware_concurrency", "setup_s", "parallel_threads", "hipMemcpyAsync",
            "hipHostMalloc", "\"resident\"", "\"staged\"", "\"cached\"", "\"prefetch\"",
            "ExpertCache", "PrefetchCache", "cache_acquire", "h2d_bytes", "cache_eviction_capacity",
            "cache_exact_boundary_ok", "kTotalExperts = 4", "kH = 2048", "kF = 2048",
            "cache_init(e_cache, (int) kTotalExperts - 1", "cache_init(x_cache, (int) kTotalExperts",
            "mode == \"negctl-smoke\"", "kCacheSlots", "decode_cache_evictions",
            "cache_init(cache, kCacheSlots", "decode_tok_s", "pass_class", "decode_cache_hits",
            "prefetch_cache_init", "prefetch_cache_acquire", "prefetch_cache_prefetch",
            "prefetch_cache_lookup_direct", "prefetch_cache_mark_used",
            "prefetch_cache_note_acquire", "multi_stream_phase_aware_tuned_adaptive_window_lru",
            "kPhaseLen", "kPhaseBoundaryWindow", "phase_boundary_issues", "phase_boundary_window",
            "prefetch_phase_boundary_ok",
            "kPrefetchInitialLookahead = 3", "kPrefetchMinLookahead = 2",
            "kPrefetchMaxLookahead = 3", "kPrefetchAdaptiveEpoch = 16",
            "R87_SKIP_PHASE_AWARENESS", "R87_SKIP_DUAL_STREAM", "R87_SKIP_MULTI_STREAM",
            "prefetch_issues_d3", "h2d_bytes_exact",
            "multi_stream_enabled", "dual_stream_enabled", "phase_aware_enabled",
            "stream_primary_issues", "stream_phase_issues", "prefetch_streams",
            "decode_stream_primary_issues", "decode_stream_phase_issues",
            "kPrefetchStreams = 75", "stream_phase_lane1_issues", "stream_phase_lane2_issues",
            "stream_phase_lane3_issues", "stream_phase_lane4_issues", "stream_phase_lane5_issues",
            "stream_phase_lane6_issues", "stream_phase_lane7_issues", "stream_phase_lane8_issues",
            "stream_phase_lane9_issues", "stream_phase_lane10_issues",
            "stream_phase_lane11_issues", "stream_phase_lane12_issues",
            "stream_phase_lane13_issues", "stream_phase_lane14_issues", "stream_phase_lane15_issues",
            "stream_phase_lane16_issues",
            "stream_phase_lane17_issues",
            "stream_phase_lane18_issues",
            "stream_phase_lane19_issues",
            "stream_phase_lane20_issues",
            "stream_phase_lane21_issues",
            "stream_phase_lane22_issues",
            "stream_phase_lane23_issues",
            "stream_phase_lane24_issues",
            "stream_phase_lane25_issues",
            "stream_phase_lane26_issues",
            "stream_phase_lane27_issues",
            "stream_phase_lane28_issues",
            "stream_phase_lane29_issues", "stream_phase_lane30_issues", "stream_phase_lane31_issues",
            "stream_phase_lane32_issues",
            "stream_phase_lane33_issues",
            "stream_phase_lane34_issues",
            "stream_phase_lane35_issues",
            "stream_phase_lane36_issues",
            "stream_phase_lane37_issues",
            "stream_phase_lane38_issues",
            "stream_phase_lane39_issues",
            "stream_phase_lane40_issues",
            "stream_phase_lane41_issues",
            "stream_phase_lane42_issues",
            "stream_phase_lane43_issues",
            "stream_phase_lane44_issues",
            "stream_phase_lane45_issues",
            "stream_phase_lane46_issues",
            "stream_phase_lane47_issues",
            "stream_phase_lane48_issues",
            "stream_phase_lane49_issues",
            "stream_phase_lane50_issues",
            "stream_phase_lane51_issues",
            "stream_phase_lane52_issues",
            "stream_phase_lane53_issues",
            "stream_phase_lane54_issues",
            "stream_phase_lane55_issues",
            "stream_phase_lane56_issues",
            "stream_phase_lane57_issues",
            "stream_phase_lane58_issues",
            "stream_phase_lane59_issues",
            "stream_phase_lane60_issues",
            "stream_phase_lane61_issues",
            "stream_phase_lane62_issues",
            "stream_phase_lane63_issues",
            "stream_phase_lane64_issues",
            "stream_phase_lane65_issues",
            "stream_phase_lane66_issues",
            "stream_phase_lane67_issues",
            "stream_phase_lane68_issues",
            "stream_phase_lane69_issues",
            "stream_phase_lane70_issues",
            "stream_phase_lane71_issues",
            "stream_phase_lane72_issues",
            "stream_phase_lane73_issues",
            "stream_phase_lane74_issues",
            "decode_stream_phase_lane1_issues", "decode_stream_phase_lane4_issues",
            "decode_stream_phase_lane5_issues", "decode_stream_phase_lane6_issues",
            "decode_stream_phase_lane7_issues", "decode_stream_phase_lane8_issues",
            "decode_stream_phase_lane9_issues", "decode_stream_phase_lane10_issues",
            "decode_stream_phase_lane11_issues", "decode_stream_phase_lane12_issues",
            "decode_stream_phase_lane13_issues", "decode_stream_phase_lane14_issues", "decode_stream_phase_lane15_issues",
            "decode_stream_phase_lane16_issues",
            "decode_stream_phase_lane17_issues",
            "decode_stream_phase_lane18_issues",
            "decode_stream_phase_lane19_issues",
            "decode_stream_phase_lane20_issues",
            "decode_stream_phase_lane21_issues",
            "decode_stream_phase_lane22_issues",
            "decode_stream_phase_lane23_issues",
            "decode_stream_phase_lane24_issues",
            "decode_stream_phase_lane25_issues",
            "decode_stream_phase_lane26_issues",
            "decode_stream_phase_lane27_issues",
            "decode_stream_phase_lane28_issues",
            "decode_stream_phase_lane29_issues", "decode_stream_phase_lane30_issues", "decode_stream_phase_lane31_issues",
            "decode_stream_phase_lane32_issues",
            "decode_stream_phase_lane33_issues",
            "decode_stream_phase_lane34_issues",
            "decode_stream_phase_lane35_issues",
            "decode_stream_phase_lane36_issues",
            "decode_stream_phase_lane37_issues",
            "decode_stream_phase_lane38_issues",
            "decode_stream_phase_lane39_issues",
            "decode_stream_phase_lane40_issues",
            "decode_stream_phase_lane41_issues",
            "decode_stream_phase_lane42_issues",
            "decode_stream_phase_lane43_issues",
            "decode_stream_phase_lane44_issues",
            "decode_stream_phase_lane45_issues",
            "decode_stream_phase_lane46_issues",
            "decode_stream_phase_lane47_issues",
            "decode_stream_phase_lane48_issues",
            "decode_stream_phase_lane49_issues",
            "decode_stream_phase_lane50_issues",
            "decode_stream_phase_lane51_issues",
            "decode_stream_phase_lane52_issues",
            "decode_stream_phase_lane53_issues",
            "decode_stream_phase_lane54_issues",
            "decode_stream_phase_lane55_issues",
            "decode_stream_phase_lane56_issues",
            "decode_stream_phase_lane57_issues",
            "decode_stream_phase_lane58_issues",
            "decode_stream_phase_lane59_issues",
            "decode_stream_phase_lane60_issues",
            "decode_stream_phase_lane61_issues",
            "decode_stream_phase_lane62_issues",
            "decode_stream_phase_lane63_issues",
            "decode_stream_phase_lane64_issues",
            "decode_stream_phase_lane65_issues",
            "decode_stream_phase_lane66_issues",
            "decode_stream_phase_lane67_issues",
            "decode_stream_phase_lane68_issues",
            "decode_stream_phase_lane69_issues",
            "decode_stream_phase_lane70_issues",
            "decode_stream_phase_lane71_issues",
            "decode_stream_phase_lane72_issues",
            "decode_stream_phase_lane73_issues",
            "decode_stream_phase_lane74_issues",
            "decode_stream_phase_lane45_issues",
            "phase_boundary_issues", "decode_phase_boundary_issues", "prefetch_phase_boundary_ok",
            "adaptive_switches", "prefetch_issues_d1", "stream_prime_issues", "stream_priming",
            "kExpPrefetchHits", "prefetch_parity_ok", "prefetch_cache"))
        par_ok = bool(feat_ok and p_threads >= 1 and par_s > 0 and serial_s >= 0 and
                      par_s <= max(serial_s * 2.0, serial_s + 0.1))
        parallel_setup = {
            "setup_s": round(par_s, 6), "single_core_est": round(serial_s, 6),
            "threads": p_threads, "threads_cap": NODE3_PREBUILD_JOBS, "items": len(targets),
            "ok": par_ok, "probe_source_features_ok": bool(feat_ok),
            "mode": "node2_s1_mock_source_fixture_blob_read_threadpool",
            "probe_features": {"threads": "std::thread" in src and "hardware_concurrency" in src,
                               "setup_s_threads_recorded": "setup_s" in src and "parallel_threads" in src,
                               "staged_h2d_memcpy": "hipMemcpyAsync" in src and "hipHostMalloc" in src,
                               "cache_path": "ExpertCache" in src and "cache_acquire" in src and
                                             "\"cached\"" in src,
                               "hitpath_prefetch_path": "PrefetchCache" in src and
                                                        "prefetch_cache_acquire" in src and
                                                        "prefetch_cache_prefetch" in src and
                                                        "prefetch_cache_lookup_direct" in src and
                                                        "adaptive_epoch_dispatches" in src and
                                                        "epoch_switches" in src and
                                                        "\"prefetch\"" in src,
                               "h2d_bytes_recorded": "h2d_bytes" in src},
            "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        add("parallel_setup", par_ok,
            f"setup_s={parallel_setup['setup_s']} single_core_est={parallel_setup['single_core_est']} "
            f"threads={p_threads} items={len(targets)} feat_ok={feat_ok}")
        # ---- Node3 cheap S1: NO heavy prebuild compile.  Planted-macro rc1 smoke uses tiny host-only
        # macro-guard executables (g++ -O0) source-checked against the probe --negctl-smoke guard chain.
        n3_prebuild = {"present": False, "ok": True, "required_on_node3": False,
                       "mode": "node3_cheap_s1_no_heavy_prebuild"}
        smoke_src_ok = ('mode == "negctl-smoke"' in PROBE_CU.read_text() and
                        "negctl-smoke ok=" in PROBE_CU.read_text() and
                        all(m in PROBE_CU.read_text() for m in PLANTED_MACROS))
        smoke_dir = tmpdir / "planted_macro_smoke"
        smoke_dir.mkdir(parents=True, exist_ok=True)
        guard_lines = " || \\\n    ".join(f"defined({m})" for m in PLANTED_MACROS)
        smoke_src = smoke_dir / "macro_smoke.cpp"
        smoke_src.write_text(
            "#include <cstdio>\nint main() {\n#if " + guard_lines + "\n"
            "    std::printf(\"negctl_smoke=1 planted_macro=1 rc=1\\n\"); return 1;\n#else\n"
            "    std::printf(\"negctl_smoke=1 planted_macro=0 rc=0\\n\"); return 0;\n#endif\n}\n")
        cxx_smoke = os.environ.get("CXX") or "g++"
        normal_bin = smoke_dir / "smoke_normal"
        nrc, no, ne = run([cxx_smoke, "-O0", str(smoke_src), "-o", str(normal_bin)], 60)
        normal_rc = None
        if nrc == 0 and normal_bin.is_file():
            q = subprocess.run([str(normal_bin)], capture_output=True, text=True, timeout=30)
            normal_rc = q.returncode
        rows = []
        smoke_ok = bool(smoke_src_ok and nrc == 0 and normal_rc == 0)
        for m in PLANTED_MACROS:
            exe = smoke_dir / f"neg_{m}"
            crc, co, ce = run([cxx_smoke, "-O0", f"-D{m}", str(smoke_src), "-o", str(exe)], 60)
            rc = None
            out = ""
            if crc == 0 and exe.is_file():
                try:
                    q = subprocess.run([str(exe)], capture_output=True, text=True, timeout=30)
                    rc = q.returncode
                    out = ((q.stdout or "") + (q.stderr or "")).strip()[-120:]
                except Exception as ex:
                    rc, out = 127, str(ex)
            else:
                rc, out = 127, (co + ce).strip()[-120:]
            okc = rc == 1 and "planted_macro=1" in out
            rows.append({"name": m, "path": str(exe), "rc": rc, "expected_rc": 1,
                         "ok": bool(okc), "output": out})
            smoke_ok = smoke_ok and okc
        s1_smoke = {"ok": bool(smoke_ok), "rows": rows, "cases": rows, "cases_n": len(rows),
                    "normal_rc": normal_rc, "normal_probe_rc": normal_rc,
                    "source_guards_ok": bool(smoke_src_ok),
                    "mode": "node2_s1_host_only_negctl_smoke_literal_planted_macros",
                    "note": "tiny host-only macro-smoke binaries with literal -D<macro> exit rc=1; "
                            "normal exits rc=0; no heavy node3 prebuild; full GPU teeth on node2 planted phase"}
        add("s1_planted_macro_rc1_smoke", s1_smoke.get("ok") is True,
            f"normal_rc={normal_rc} rows={[(r.get('name'), r.get('rc')) for r in rows]} source_guards_ok={smoke_src_ok}")
        if hipcc_json.is_file():
            try:
                HERE.mkdir(parents=True, exist_ok=True)
                shutil.copy2(hipcc_json, HERE / hipcc_json.name)
            except Exception:
                pass
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

    script_sha = sha256_file(TOOL)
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
        "kind": "exl3-expert-offload-decode-cache-prefetch-r87-prevalidation",
        "validator_version": VALIDATOR_VERSION,
        "base_main_sha": BASE_MAIN_SHA,
        "source_head": SOURCE_HEAD,
        "pass_class": "MEASURE", "throughput_claims": True,
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "host": os.uname().nodename, "root": str(ROOT),
        "tool_sha256": script_sha,
        "driver_sha256": sha256_file(PREREG_DRIVER) if PREREG_DRIVER.is_file() else None,
        "hipcc_compile_only": hipcc_block,
        "sdk_fields": sdk_fields,
        "parallel_setup": parallel_setup,
        "node3_prebuild": n3_prebuild,
        "s1_planted_macro_smoke": s1_smoke,
        "stage2_build_data": {
            "n_tu": len(CORE_SRCS) + 1 + len(PLANTED_MACROS),
            "core_tu": len(CORE_SRCS), "probe_tu": 1 + len(PLANTED_MACROS),
            "n_binaries": 1 + len(PLANTED_MACROS),
            "est_wall_s": 30.0,
            "base_main_sha": BASE_MAIN_SHA,
            "source_head": SOURCE_HEAD,
            "build_cmd": "ROCM_PATH=/home/ctmar/rocm/install HIP_PLATFORM=amd BUILD_JOBS=30 python3 tools/exl3_expert_offload_decode_cache_prefetch_r87_phase.py --phase build --root <node2-snapshot> --build-dir <gate>/bin --gate-out <gate>",
            "s1_receipt": {"kind": "exl3-expert-offload-decode-cache-prefetch-r87-prevalidation",
                           "ok": bool(ok_all and s1_smoke.get("ok") is True),
                           "hipcc_compile_only_ok": bool(h_ok),
                           "planted_macro_rc1_smoke_ok": bool(s1_smoke.get("ok")),
                           "jobs": "node2_build_slot"},
        },
        "scripts": {
            "tool": {"path": str(TOOL), "sha256": script_sha},
            "test": {"path": str(TEST), "sha256": sha256_file(TEST)},
            "probe_cu": {"path": str(PROBE_CU), "sha256": sha256_file(PROBE_CU)},
            "driver": {"path": str(PREREG_DRIVER), "sha256": sha256_file(PREREG_DRIVER)},
            "phase": {"path": str(PHASE), "sha256": sha256_file(PHASE)},
            "prevalidate": {"path": str(pathlib.Path(__file__).resolve()),
                            "sha256": sha256_file(pathlib.Path(__file__).resolve())},
            "prereg": {"path": str(PREREG), "sha256": sha256_file(PREREG) if PREREG.is_file() else None},
        },
        "compile_jobs": [{
            "id": "build_all_node2_full_compile",
            "n_tu": len(CORE_SRCS) + 1 + len(PLANTED_MACROS),
            "n_binaries": 1 + len(PLANTED_MACROS),
            "est_wall_s": 30.0,
            "s1_receipt": str(SCRATCH / "prevalidation" / f"{script_sha}.json"),
            "cmd": "python3 tools/exl3_expert_offload_decode_cache_prefetch_r87_phase.py --phase build --root <NODE2_ROOT> --build-dir <node2-work>/bin --gate-out <NODE2_GATE_OUT>",
            "cwd": str(ROOT),
            "base_main_sha": BASE_MAIN_SHA,
            "source_main_sha": BASE_MAIN_SHA,
            "source_head": SOURCE_HEAD,
        }],
        "s1_receipt": {
            "ok": bool(ok_all and h_ok and s1_smoke.get("ok")),
            "source_head": SOURCE_HEAD,
            "role": "node2_s1",
            "hipcc_compile_only_ok": bool(h_ok),
            "planted_macro_rc1_smoke_ok": bool(s1_smoke.get("ok")),
            "planted_macro_rc1_cases": len(s1_smoke.get("rows") or []),
            "prereg_baseline_ok": bool(base_ok),
            "switches_ok": bool(any(c["name"] == "check_switches_852" and c["ok"] for c in checks)),
            "doc_citations_ok": bool(any(c["name"] == "check_doc_citations" and c["ok"] for c in checks)),
            "prereg_sha256": sha256_file(PREREG) if PREREG.is_file() else None,
            "probe_sha256": sha256_file(PROBE_CU),
            "tool_sha256": script_sha,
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
            "node3 cheap S1 (no heavy prebuild): host-only literal planted-macro rc1 smoke 12/12 + probe source guard check",
            "node2 real W1 lfm3_q4.exl3pack source (frozen sha) -> deterministic real-blob QFN fixture (26 real EXL3 blobs byte-copied, no re-quantization, double-build equality + per-blob frozen sha); clean MEASURE isolation (driver-owned enter/HUD-stop -> measure -> exit/HUD-start), >=20% GPU floor, DECODE-ONLY perf of resident/staged baseline vs forged cached cap-3 LRU arm vs R87 multi-stream phase-aware prefetch arm load_s/decode/H2D separate, numeric parity exact/cross-arm/repeat bitwise rel<=0.02, dequant-once counters, frozen cap-3 LRU hit/miss/eviction accounting (448/64/61/512) + R87 multi-stream phase-aware tuned prefetch accounting (hits=512, misses=0, evictions=61, lookups=512, prefetches=64, prefetch_hits=64, adaptive_switches=0, epoch_switches=1, final_epoch=32, final_lookahead=3, phase_boundary_issues=62, issues d1=0/d2=0/d3=0, prime=2, h2d=64*blob=404226048), 15 runtime + 12 planted negctls rc1, switches 852/docs PASS, aggregate gate receipt validation",
        ],
        "falsy_zero_checked": True,
        "no_silent_skips": True,
    }
    out_path = SCRATCH / "prevalidation" / f"{script_sha}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # make s1_receipt / compile_jobs self-referential path consistent
    rec["compile_jobs"][0]["s1_receipt"] = str(out_path)
    rec["stage2_build_data"]["s1_receipt"] = str(out_path)
    out_path.write_text(json.dumps(rec, indent=1, sort_keys=True, allow_nan=False) + "\n")
    back = json.loads(out_path.read_text())
    rt_ok = (back.get("ok") is ok_all and back["scripts"]["tool"]["sha256"] == script_sha and
             bool(SOURCE_HEAD) and back.get("source_head") == SOURCE_HEAD and
             back.get("admission_ready") is False and
             (back.get("hipcc_compile_only") or {}).get("ok") is True and
             (back.get("hipcc_compile_only") or {}).get("probe_sha256") == probe_sha and
             (back.get("sdk_fields") or {}).get("negctl_runtime_resolved_libhipblas", {}).get("ok") is True and
             (back.get("parallel_setup") or {}).get("ok") is True and
             (back.get("s1_planted_macro_smoke") or {}).get("ok") is True and
             (back.get("s1_receipt") or {}).get("ok") is True and
             isinstance(back.get("compile_jobs"), list) and len(back.get("compile_jobs")) >= 1 and
             isinstance(back.get("stage2_build_data"), dict))
    if not rt_ok:
        print("FAIL prevalidation receipt readback", file=sys.stderr)
        return 1
    HERE.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(out_path, HERE / f"{script_sha}.json")
    print(f"prevalidation ok={ok_all} admission_ready=false receipt={out_path}")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
