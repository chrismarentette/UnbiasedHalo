#!/usr/bin/env python3
"""Script-sha-keyed lightweight node3 prevalidation receipt for card 45513a (exl3-dense-realprefill-perf).

Lightweight mode (no full/GPU compile, no real weights/downloads): py_compile, unit tests (zero skips),
switches 852 + doc citations gates, frozen PREREG baseline-hash check, synthetic LFM3 fixture selection/dry-run,
aggregate gate receipt round-trip + falsy-zero/truncated/missing-field/threshold/gpu-floor/negctl/PSI/admission
structure negctls, and missing/truncated pack fail-closed checks, PLUS the PA-directed node3 compile-only hipcc
pass (`~/house/jigs/hipcc-prep-check.py`, TheRock gfx1151 -fsyntax-only) on the .cu probe; its command + JSON
output path/sha256 + result are recorded in the receipt as `hipcc_compile_only`.  Writes
`<scratch>/prevalidation/<tool_sha>.json` + copy under `~/house/receipts/prevalidation/<tool_sha>.json`; receipt
is parsed back before exit.

Honest admission fields: lightweight receipt has compile_mode="lightweight_node3_prevalidation",
admission_ready=false, requires_probe_compile=true, requires_hipcc_compile=true, requires_node2_measure_window=true;
a fresh node2 BUILD-slot full_compile prevalidation + cold review is required before any node2 MEASURE admission.
"""
from __future__ import annotations

import concurrent.futures
import copy
import hashlib
import json
import os
import pathlib
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
SCRATCH = pathlib.Path(os.path.expanduser("~/scratch/unbiased-halo/45513a-dense-realprefill-perf"))
HERE = pathlib.Path(os.path.expanduser("~/house/receipts/prevalidation"))
TOOL = ROOT / "tools" / "exl3_lfm3_realprefill_perf.py"
TEST = ROOT / "tools" / "test_exl3_lfm3_realprefill_perf.py"
PREREG_DRIVER = ROOT / "tools" / "exl3_lfm3_realprefill_perf_prereg.py"
PHASE = ROOT / "tools" / "exl3_lfm3_realprefill_perf_phase.py"
PROBE = ROOT / "tools" / "exl3_lfm3_realprefill_perf_probe.cu"
PARITY_PROBE = ROOT / "tools" / "exl3_lfm3_realprefill_perf_parity_probe.cpp"
PREREG = ROOT / "docs" / "EXL3_LFM3_REALPREFILL_PERF_PREREG.md"
HIPCC_JIG = pathlib.Path(os.environ.get("HIPCC_PREP_CHECK_JIG") or
                         os.path.expanduser("~/house/jigs/hipcc-prep-check.py"))
PROBE_REL = "tools/exl3_lfm3_realprefill_perf_probe.cu"
VALIDATOR_VERSION = "exl3-lfm3-realprefill-perf-prevalidate-v1"


def sha256_file(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run(cmd, timeout):
    p = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=timeout)
    return p.returncode, p.stdout or "", p.stderr or ""


def main() -> int:
    sys.path.insert(0, str(ROOT / "tools"))
    import exl3_lfm3_realprefill as B
    import exl3_lfm3_realprefill_perf as A
    from test_exl3_lfm3_realprefill_perf import good_receipt

    checks = []
    ok_all = True

    def add(name, ok, detail=""):
        nonlocal ok_all
        checks.append({"name": name, "ok": bool(ok), "detail": detail})
        if not ok:
            ok_all = False

    tmpdir = pathlib.Path(tempfile.mkdtemp(prefix="exl3_lfm3_perf_pv_"))
    try:
        for rel in ("tools/exl3_lfm3_realprefill_perf.py", "tools/exl3_lfm3_realprefill_perf_phase.py",
                    "tools/exl3_lfm3_realprefill_perf_prereg.py",
                    "tools/exl3_lfm3_realprefill_perf_prevalidate.py",
                    "tools/test_exl3_lfm3_realprefill_perf.py"):
            rc, o, e = run([sys.executable, "-m", "py_compile", str(ROOT / rel)], 60)
            add(f"py_compile_{pathlib.Path(rel).name}", rc == 0, (e or o)[-160:])

        rc, o, e = run([sys.executable, "-m", "unittest", str(TEST), "-v"], 300)
        add("unittest_pass_no_skips", rc == 0 and "skipped" not in (o + e).lower(), (o + e)[-200:])

        rc, o, e = run([sys.executable, str(ROOT / "tools/check_switches.py"), str(ROOT)], 120)
        add("switches_852", rc == 0 and "852 registered switches == 852" in o and "ceiling 852" in o, o.strip()[-160:])
        rc, o, e = run([sys.executable, str(ROOT / "tools/check_doc_citations.py"), str(ROOT)], 120)
        add("doc_citations", rc == 0, o.strip()[-160:])

        # frozen PREREG baseline hashes
        plan = A.dry_run_plan()
        add("prereg_frozen_hashes", plan["prereg"]["frozen_hashes_ok"], "; ".join(plan["prereg"]["errors"]))

        # synthetic fixture selection + dry-run
        pack = B.build_fixture_pack(tmpdir, seed=1234)
        sel = A.select_pack(pack)
        add("fixture_selection_13_matrices", sel["matrix_count"] == 13 and sel["pack_sha256"] == A.sha256_file(pack))
        add("perf_prompt_sha_frozen", sel["perf_prompt"]["prompt_sha256"] == A.PERF_PROMPT_SHA256
            and sel["perf_prompt"]["pp_tokens"] == 250 and sel["perf_prompt"]["prefill_repeats"] == 16
            and sel["perf_prompt"]["decode_steps"] == 128 and sel["perf_prompt"]["parity_tokens"] == 8)
        man = tmpdir / "selection.txt"
        man.write_text(sel["selection_manifest"])
        lines = man.read_text().splitlines()
        add("selection_manifest_format",
            lines[0] == "# exl3_lfm3_realprefill_perf_selection v1" and
            f"version 1" in lines and
            sum(1 for l in lines if l.startswith("matrix ")) == 13)
        rc, o, e = run([sys.executable, str(TOOL), "--phase", "dry-run", "--pack", str(pack)], 120)
        try:
            dr = json.loads(o)
            add("tool_dry_run_fixture", rc == 0 and dr["selection_probe"]["ok"] and
                dr["selection_probe"]["matrix_count"] == 13)
        except Exception:
            add("tool_dry_run_fixture", False, (o + e)[-160:])

        # aggregate receipt round-trip + negctls
        g = good_receipt()
        add("receipt_roundtrip_valid", A.validate_gate_receipt_obj(g)[0])
        lr = copy.deepcopy(g)
        lr["numeric_parity"].update(token_parity=False, accept_mode="logits_rel", logits_rel=1e-3)
        add("receipt_logits_rel_boundary_valid", A.validate_gate_receipt_obj(lr)[0])
        lr0 = copy.deepcopy(g)
        lr0["numeric_parity"].update(token_parity=False, accept_mode="logits_rel", logits_rel=0.0)
        add("receipt_falsy_zero_valid", A.validate_gate_receipt_obj(lr0)[0])
        mutations = [
            ("threshold_refused", lambda d: d["numeric_parity"].update(token_parity=False, accept_mode="logits_rel", logits_rel=0.002)),
            ("arm_parity_refused", lambda d: d["perf"]["arm_parity"].update(max_rel=0.03)),
            ("repeat_false_refused", lambda d: d["numeric_parity"].update(repeat_bitwise=False)),
            ("arm_repeat_false_refused", lambda d: d["perf"]["arm_parity"].update(repeat_bitwise=False)),
            ("mode_functional_refused", lambda d: d["perf"].update(mode="FUNCTIONAL")),
            ("load_zero_refused", lambda d: d["perf"]["load"].update(exl3_s=0.0)),
            ("perf_setup_s_zero_refused", lambda d: d["perf"].update(setup_s=0.0)),
            ("perf_threads_zero_refused", lambda d: d["perf"].update(threads=0)),
            ("prefill_zero_tok_s_refused", lambda d: d["perf"]["prefill"].update(exl3_tok_s=0.0)),
            ("decode_zero_tok_s_refused", lambda d: d["perf"]["decode"].update(dense_bf16_tok_s=0.0)),
            ("dequant_counters_refused", lambda d: d["perf"]["prefill"].update(dequant_calls=1)),
            ("decode_counters_refused", lambda d: d["perf"]["decode"].update(gemm_calls_exl3=1)),
            ("probe_rc_refused", lambda d: d["perf"]["probe"].update(rc=1)),
            ("perf_runtime_negctl_missing_refused", lambda d: d["perf"]["probe_negctls"].update(runtime=[])),
            ("perf_planted_rc0_refused", lambda d: d["perf"]["probe_negctls"]["planted"][0].update(rc=0)),
            ("perf_planted_missing_refused", lambda d: d["perf"]["probe_negctls"].update(planted=[])),
            ("numeric_runtime_negctl_missing_refused", lambda d: d["numeric_parity"]["probe_negctls"].update(runtime=[])),
            ("numeric_planted_missing_refused", lambda d: d["numeric_parity"]["probe_negctls"].update(planted=[])),
            ("numeric_accept_mode_asym_refused", lambda d: d["numeric_parity"].update(token_parity=False, accept_mode="token_parity", logits_rel=1e-4)),
            ("numeric_runtime_name_set_refused", lambda d: d["numeric_parity"]["probe_negctls"]["runtime"][0].update(name="bogus_name")),
            ("numeric_planted_name_set_refused", lambda d: d["numeric_parity"]["probe_negctls"]["planted"][0].update(name="bogus_planted")),
            ("isolation_verified_false_refused", lambda d: d.update(isolation_verified=False)),
            ("perf_isolation_verified_false_refused", lambda d: d["perf"].update(isolation_verified=False)),
            ("isolation_block_missing_refused", lambda d: d.pop("isolation")),
            ("isolation_cleanup_false_refused", lambda d: d["isolation"].update(cleanup_verified=False)),
            ("isolation_hud_paused_false_refused", lambda d: d["isolation"].update(hud_paused=False)),
            ("isolation_phase_scope_refused", lambda d: d["isolation"].update(phase_scope="build_plus_measure")),
            ("isolation_driver_owned_refused", lambda d: d["isolation"].update(driver_owned=False)),
            ("isolation_targets_clear_refused", lambda d: d["isolation"].update(targets_clear=False)),
            ("isolation_enter_rc_refused", lambda d: d["isolation"].update(enter_rc=1)),
            ("isolation_exit_rc_refused", lambda d: d["isolation"].update(exit_rc=1)),
            ("isolation_hud_stop_rc_refused", lambda d: d["isolation"].update(hud_stop_rc=1)),
            ("isolation_hud_start_rc_refused", lambda d: d["isolation"].update(hud_start_rc=1)),
            ("isolation_stopped_services_refused", lambda d: d["isolation"].update(stopped_services="none")),
            ("isolation_psi_refused", lambda d: d["isolation"].update(psi_max=6.0)),
            ("isolation_window_ack_refused", lambda d: d["isolation"].update(window_ack="")),
            ("outer_role_refused", lambda d: d.update(outer_gpu_gate_receipt_role="floor_gated")),
            ("outer_role_missing_refused", lambda d: d.pop("outer_gpu_gate_receipt_role")),
            ("numeric_pack_sha_refused", lambda d: d["numeric_parity"].update(pack_sha256="1" * 64)),
            ("numeric_dequant_refused", lambda d: d["numeric_parity"].update(dequant_calls=2)),
            ("nan_metric_refused", lambda d: d["perf"]["prefill"].update(exl3_tok_s=float("nan"))),
            ("inf_metric_refused", lambda d: d["perf"]["arm_parity"].update(max_rel=float("inf"))),
            ("negative_metric_refused", lambda d: d["perf"]["load"].update(dense_bf16_s=-1.0)),
            ("perf_prompt_refused", lambda d: d["perf_prompt"].update(pp_tokens=100)),
            ("gpu_floor_mean_refused", lambda d: d["gpu_gate_receipt"].update(gpu_busy_pct={"mean": 10.0})),
            ("gpu_active_ratio_refused", lambda d: d["gpu_gate_receipt"].update(gpu_active_ratio=0.1)),
            ("gpu_flag_refused", lambda d: d["gpu_gate_receipt"].update(flags=["LOW_GPU_UTIL"])),
            ("psi_refused", lambda d: d["gpu_gate_receipt"].update(psi_mem_avg10_max=6.0)),
            ("mem_refused", lambda d: d["gpu_gate_receipt"].update(mem_available_min_gib=1.0)),
            ("switches_refused", lambda d: d["switches"].update(registered=853)),
            ("doc_citations_refused", lambda d: d["doc_citations"].update({"pass": False})),
            ("prevalidation_admission_refused", lambda d: d["prevalidation"].update(admission_ready=False)),
            ("prevalidation_compile_mode_refused", lambda d: d["prevalidation"].update(compile_mode="lightweight_node3_prevalidation")),
            ("outer_missing_refused", lambda d: d.pop("outer_gpu_gate_receipt")),
            ("outer_wrong_refused", lambda d: d.update(outer_gpu_gate_receipt="wrong.json")),
            ("fixed_prompt_refused", lambda d: d["fixed_prompt"].update(ids=[1, 2, 3])),
            ("pack_sha_refused", lambda d: d.update(pack_sha256="xyz")),
            ("missing_field_refused", lambda d: d["perf"]["decode"].update(exl3_s=None)),
        ]
        for name, mut in mutations:
            rp = tmpdir / f"rec_{name}.json"
            d = copy.deepcopy(g)
            mut(d)
            rp.write_text(json.dumps(d, allow_nan=True))
            rc, _o, _e = run([sys.executable, str(TOOL), "--phase", "gate", "--receipt", str(rp)], 60)
            add(f"receipt_{name}", rc != 0)
        rp = tmpdir / "rec_truncated.json"
        rp.write_text('{"ok": true, "perf": [')
        rc, _o, _e = run([sys.executable, str(TOOL), "--phase", "gate", "--receipt", str(rp)], 60)
        add("receipt_truncated_refused", rc != 0)
        rp = tmpdir / "rec_good.json"
        rp.write_text(json.dumps(g))
        rc, o, e = run([sys.executable, str(TOOL), "--phase", "gate", "--receipt", str(rp)], 60)
        add("gate_phase_valid_rc0", rc == 0, o.strip()[-160:])
        rc, o, e = run([sys.executable, str(TOOL), "--phase", "gate", "--receipt", str(rp),
                        "--pack", str(pack)], 60)
        add("gate_pack_sha_crosscheck_refused", rc != 0)

        # missing/truncated pack fail-closed
        rc, o, e = run([sys.executable, str(TOOL), "--phase", "select", "--pack",
                        str(tmpdir / "missing.exl3pack")], 60)
        add("missing_pack_refused", rc != 0 and "not found" in (o + e))
        trunc = tmpdir / "trunc.exl3pack"
        trunc.write_bytes(pack.read_bytes()[:512])
        rc, o, e = run([sys.executable, str(TOOL), "--phase", "select", "--pack", str(trunc)], 60)
        add("truncated_pack_refused", rc != 0)

        # driver dry-run
        rc, o, e = run([sys.executable, str(PREREG_DRIVER), "--dry-run", "--pack", str(pack)], 60)
        try:
            dp = json.loads(o)
            drv_ok = (rc == 0 and dp.get("gate") == A.EXPECTED_GATE and
                      dp.get("stages") == ["build", "parity", "planted", "measure", "gate"] and
                      dp.get("gpu_floor_pct") == 20.0 and len(dp.get("commands", {})) == 5 and
                      "measure" in dp.get("stage_choices", []) and
                      (dp.get("isolation_boundary") or {}).get("scope") == "measure_only" and
                      (dp.get("isolation_boundary") or {}).get("owner") == "driver" and
                      dp.get("outer_gpu_gate_receipt_role") ==
                      "non_measured_outer_wrapper_build_plus_measure_not_floor_gated")
        except Exception:
            drv_ok = False
        add("driver_dry_run", drv_ok, f"rc={rc}")

        # PA directive: node3 compile-only hipcc pass on the .cu probe before any node2 BUILD slot
        probe_sha = sha256_file(PROBE)
        hipcc_dir = SCRATCH / "prevalidation"
        hipcc_dir.mkdir(parents=True, exist_ok=True)
        hipcc_json = hipcc_dir / f"hipcc_compile_only_{probe_sha}.json"
        # auto-local: empty --machine disables the jig's remote branch on ANY host (never --machine node3)
        hipcc_cmd = [sys.executable, str(HIPCC_JIG), "--machine", "", "--root", str(ROOT),
                     "--probe", PROBE_REL, "--json", "--out", str(hipcc_json)]
        hrc, hout, herr = run(hipcc_cmd, 300)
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

        # SDK fields + consistency + runtime-resolved libhipblas negctl (single kit root, no /opt mixing)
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
            os.path.realpath(hprobe0.get("path")) == os.path.realpath(str(ROOT / PROBE_REL)))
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

        # parallel setup probe: synthetic-fixture blob load serial vs thread pool (hw capped 32) + source features
        import exl3_pack as X
        pf = X.PackFile(pack, validate=True)
        names = list(pf.matrices.keys())
        t_s0 = time.time()
        for nm in names:
            pf.read_matrix_blob(nm)
        serial_s = time.time() - t_s0
        p_threads = min(os.cpu_count() or 1, 32)
        p_threads = max(1, p_threads)
        t_p0 = time.time()
        with concurrent.futures.ThreadPoolExecutor(max_workers=p_threads) as ex:
            list(ex.map(lambda nm: pf.read_matrix_blob(nm), names))
        par_s = time.time() - t_p0
        feat_srcs = [PROBE.read_text(), PARITY_PROBE.read_text()]
        feat_ok = all("std::thread" in s and "hardware_concurrency" in s and "setup_s" in s and
                      "parallel_threads" in s for s in feat_srcs) and "dense_bf16_cache_v1" in feat_srcs[0] and \
                  "parallel_rows" in feat_srcs[1]
        par_ok = bool(feat_ok and p_threads >= 1 and par_s > 0 and serial_s >= 0 and
                      par_s <= max(serial_s * 2.0, serial_s + 0.1))
        parallel_setup = {
            "setup_s": round(par_s, 6), "single_core_est": round(serial_s, 6),
            "threads": p_threads, "threads_cap": 32, "items": len(names),
            "ok": par_ok, "probe_source_features_ok": bool(feat_ok),
            "mode": "synthetic_fixture_blob_load_threadpool",
            "probe_features": {"perf_probe_threads_cache": bool("dense_bf16_cache_v1" in feat_srcs[0]),
                               "parity_probe_parallel_rows_cache": bool("parallel_rows" in feat_srcs[1])},
            "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        add("parallel_setup", par_ok,
            f"setup_s={parallel_setup['setup_s']} single_core_est={parallel_setup['single_core_est']} "
            f"threads={p_threads} items={len(names)} feat_ok={feat_ok}")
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
        "sdk_fields": sdk_fields,
        "cmd": " ".join(shlex.quote(x) for x in hipcc_cmd),
        "json_path": str(hipcc_json), "json_sha256": hjson_sha,
        "house_copy_path": str(HERE / hipcc_json.name),
        "rc": hrc,
        "result": {"ok": hres.get("ok"), "failed": hres.get("failed"), "total": hres.get("total"),
                   "probes": [{"probe": p.get("probe"), "sha256": p.get("sha256"), "ok": p.get("ok"),
                               "rc": p.get("rc")} for p in hprobes if isinstance(p, dict)]},
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    rec = {
        "kind": "exl3-lfm3-realprefill-perf-prevalidation",
        "validator_version": VALIDATOR_VERSION,
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "host": os.uname().nodename, "root": str(ROOT),
        "hipcc_compile_only": hipcc_block,
        "sdk_fields": sdk_fields,
        "parallel_setup": parallel_setup,
        "scripts": {
            "tool": {"path": str(TOOL), "sha256": script_sha},
            "test": {"path": str(TEST), "sha256": sha256_file(TEST)},
            "driver": {"path": str(PREREG_DRIVER), "sha256": sha256_file(PREREG_DRIVER)},
            "phase": {"path": str(PHASE), "sha256": sha256_file(PHASE)},
            "probe_cu": {"path": str(PROBE), "sha256": sha256_file(PROBE)},
            "prereg": {"path": str(PREREG), "sha256": sha256_file(PREREG) if PREREG.is_file() else None},
        },
        "checks": checks,
        "ok": ok_all,
        "compile_mode": "lightweight_node3_prevalidation",
        "admission_ready": False,
        "requires_probe_compile": True,
        "requires_hipcc_compile": True,
        "requires_node2_measure_window": True,
        "requires_driver_owned_measure_isolation": True,
        "requires_full_compile_for_admission": True,
        "full_gate_requirements": [
            "node3 compile-only hipcc pass already recorded (hipcc_compile_only ok=true, probe sha bound, kit/arch/mode)",
            "node2 BUILD slot: hipcc gfx1151 perf probe + 4 perf planted binaries + g++ 30685a parity probe + 4 parity planted binaries compile rc0",
            "real W1 lfm3_q4.exl3pack parity phase executed (unchanged 30685a gate: token_parity OR logits_rel<=1e-3, repeat bitwise; no skip/download)",
            "driver-owned clean/exclusive MEASURE isolation boundary around measure phase only (node2-test-mode.sh enter/exit + HUD pause/restore, isolation_verified/cleanup_verified recorded and enforced fail-closed)",
            "parallel setup (up to 32 threads) in perf probe + parallel 30685a parity probe: setup_s/threads recorded in probe JSON, measure/parity results and receipts; dense BF16 cache in workdir paid once",
            "measure phase gpu_gate gpu_busy mean >=20% and active_ratio>=0.5, load_s/prefill_tok_s/decode_tok_s reported separately per arm",
            "8 planted negctls rc=1; fresh full_compile admission_ready=true prevalidation receipt bound to driver sha256",
            "cold review before node2 MEASURE admission",
        ],
        "note": "lightweight receipt parsed back below; admission_ready=false until node2 BUILD-slot full_compile receipt",
    }
    out_paths = []
    for d in (SCRATCH / "prevalidation", HERE):
        d.mkdir(parents=True, exist_ok=True)
        p = d / f"{script_sha}.json"
        p.write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n")
        out_paths.append(p)
    parsed = json.loads(pathlib.Path(out_paths[0]).read_text())
    rt_ok = (parsed.get("ok") is True and parsed.get("compile_mode") == "lightweight_node3_prevalidation" and
             parsed.get("admission_ready") is False and
             parsed.get("scripts", {}).get("tool", {}).get("sha256") == script_sha and
             (parsed.get("hipcc_compile_only") or {}).get("ok") is True and
             (parsed.get("hipcc_compile_only") or {}).get("probe_sha256") == probe_sha and
             (parsed.get("sdk_fields") or {}).get("negctl_runtime_resolved_libhipblas", {}).get("ok") is True and
             (parsed.get("sdk_fields") or {}).get("source_prep_root_consistent") is True and
             (parsed.get("parallel_setup") or {}).get("ok") is True and
             isinstance((parsed.get("parallel_setup") or {}).get("setup_s"), (int, float)) and
             (parsed.get("parallel_setup") or {}).get("setup_s") > 0 and
             isinstance((parsed.get("parallel_setup") or {}).get("threads"), int) and
             (parsed.get("parallel_setup") or {}).get("threads") >= 1)
    if not rt_ok:
        ok_all = False
    print(f"PREVALIDATE {'OK' if ok_all else 'FAIL'} checks={len(checks)} failed={sum(1 for c in checks if not c['ok'])} "
          f"receipt={out_paths[0]} rt_ok={rt_ok}")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
