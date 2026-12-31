#!/usr/bin/env python3
"""Script-sha-keyed lightweight node3 prevalidation receipt for card a2b5a8 (exl3-qfn-expert-mixed-attach).

Lightweight mode (NO GPU, NO real weights/downloads): py_compile, unit tests (zero skips), switches 852 +
doc citations gates, frozen PREREG baseline-hash check, deterministic synthetic QFN fixture + QFN structural
validator + deterministic selection + dry-run, aggregate gate receipt round-trip + falsy-zero + mutations,
missing/truncated pack fail-closed checks, PLUS:
  * PA directive node3 compile-only hipcc pass on the .cu device probe (`~/house/jigs/hipcc-prep-check.py`,
    auto-local, TheRock gfx1151 -fsyntax-only), recorded as `hipcc_compile_only`
    {ok, probe_sha256, kit, offload_arch, mode, cmd, json_path, json_sha256, result};
  * light host-only g++ compile + run of the QFN model-attach host test + 7 planted negctl binaries (each MUST
    exit rc=1) + host probe parity (independent numpy dense/expert parity) in a parallel setup (setup_s/threads).
Writes `<scratch>/prevalidation/<tool_sha>.json` + copy under `~/house/receipts/prevalidation/<tool_sha>.json`;
receipt is parsed back before exit.

Honest admission fields: lightweight receipt has compile_mode="lightweight_node3_prevalidation",
admission_ready=false, requires_full_compile_for_admission=true, requires_gpu_device_tiny=true; a fresh node2
BUILD-slot full_compile prevalidation + cold review is required before any node2 BUILD/GPU admission.
"""
from __future__ import annotations

import concurrent.futures
import copy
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

ROOT = pathlib.Path(__file__).resolve().parent.parent
SCRATCH = pathlib.Path(os.path.expanduser("~/scratch/unbiased-halo/a2b5a8-qfn-expert-mixed-attach"))
HERE = pathlib.Path(os.path.expanduser("~/house/receipts/prevalidation"))
TOOL = ROOT / "tools" / "exl3_qfn_model_attach.py"
TEST = ROOT / "tools" / "test_exl3_qfn_model_attach.py"
PREREG_DRIVER = ROOT / "tools" / "exl3_qfn_model_attach_prereg.py"
PHASE = ROOT / "tools" / "exl3_qfn_model_attach_phase.py"
HOST_TEST = ROOT / "tests" / "prefill" / "exl3_qfn_model_attach_test.cpp"
PROBE_CPP = ROOT / "tools" / "exl3_qfn_model_attach_probe.cpp"
PROBE_CU = ROOT / "tools" / "exl3_qfn_model_attach_device_probe.cu"
PREREG = ROOT / "docs" / "EXL3_QFN_MODEL_ATTACH_PREREG.md"
HIPCC_JIG = pathlib.Path(os.environ.get("HIPCC_PREP_CHECK_JIG") or
                         os.path.expanduser("~/house/jigs/hipcc-prep-check.py"))
PROBE_CU_REL = "tools/exl3_qfn_model_attach_device_probe.cu"
VALIDATOR_VERSION = "exl3-qfn-model-attach-prevalidate-v1"

PLANTED = [
    "STRATA_NEGCTL_EXL3_QFN_ATTACH_ALLOW_NON_QFN",
    "STRATA_NEGCTL_EXL3_QFN_ATTACH_SKIP_LAYER_TYPES",
    "STRATA_NEGCTL_EXL3_QFN_ATTACH_SKIP_SCHEDULED",
    "STRATA_NEGCTL_EXL3_QFN_ATTACH_SKIP_EXPERT_HOST",
    "STRATA_NEGCTL_EXL3_QFN_ATTACH_ALLOW_MIXED_PEER",
    "STRATA_NEGCTL_EXL3_QFN_ATTACH_SKIP_EXPERT_LAYOUT_REQUIRE",
    "STRATA_NEGCTL_EXL3_QFN_ATTACH_IGNORE_SCHEDULED_CAP",
]
COMMON_CPPS = [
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
QFN_CPP = "src/prefill/exl3_qfn_model_attach.cpp"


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
    import exl3_qfn_model_attach as A  # noqa: E402
    from test_exl3_qfn_model_attach import good_receipt  # noqa: E402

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
    rc, out, err = run([sys.executable, "-m", "unittest", str(TEST)], 240)
    combined = (out or "") + (err or "")
    add("unittest_no_skips", rc == 0 and "skipped" not in combined.lower(),
        combined.strip().splitlines()[-1] if combined.strip() else "")
    rc, out, err = run([sys.executable, str(ROOT / "tools/check_switches.py"), "."], 60)
    add("check_switches_852", rc == 0 and "PASS:" in out and "852" in out,
        out.strip().splitlines()[-1] if out.strip() else err[-200:])
    rc, out, err = run([sys.executable, str(ROOT / "tools/check_doc_citations.py"), str(ROOT)], 60)
    add("check_doc_citations", rc == 0, out.strip().splitlines()[-1] if out.strip() else err[-200:])

    pm = A.parse_prereg_frozen_hashes(PREREG)
    actual = {rel: (sha256_file(ROOT / rel) if (ROOT / rel).is_file() else None)
              for rel in A.BASELINE_FILES}
    base_ok, base_errs = A.validate_baseline_hashes(pm, actual) if pm else (False, ["PREREG missing/unparsed"])
    add("prereg_baseline_matches", base_ok, "; ".join(base_errs))
    plan = A.dry_run_plan()
    add("dry_run_plan", plan["gate"] == A.EXPECTED_GATE and
        plan["thresholds"]["dequant_max_rel"] == 1e-3 and
        plan["thresholds"]["gemm_max_rel"] == 2e-2 and
        plan["thresholds"]["expected_dense_matrices"] == 10 and
        plan["thresholds"]["expected_expert_rows"] == 2, "")
    drv = subprocess.run([sys.executable, str(PREREG_DRIVER), "--dry-run"], cwd=str(ROOT),
                         capture_output=True, text=True)
    try:
        drv_plan = json.loads(drv.stdout)
        drv_ok = (drv.returncode == 0 and drv_plan.get("gate") == A.EXPECTED_GATE and
                  set(PLANTED) == set(drv_plan.get("planted") or []) and
                  drv_plan.get("compile_jobs") == 10)
    except Exception:
        drv_ok = False
    add("driver_dry_run", drv_ok, f"rc={drv.returncode}")

    # fixture determinism + selection + synthetic receipt round-trip/negctls
    tmpdir = pathlib.Path(tempfile.mkdtemp(prefix="qfn_attach_preval_"))
    host_block = {"ok": False}
    parity_block = {}
    try:
        p1, p2 = tmpdir / "a.exl3pack", tmpdir / "b.exl3pack"
        i1 = A.make_qfn_attach_fixture(p1)
        i2 = A.make_qfn_attach_fixture(p2)
        qsum = A.Q.validate_qfn_pack(p1)
        sub = A.select_subset(p1)
        add("fixture_deterministic", i1["sha256"] == i2["sha256"] and p1.read_bytes() == p2.read_bytes() and
            qsum["family"] == "qwen4exp" and qsum["expert_layers"] == 2 and qsum["experts"] == 4 and
            sub["selected_n"] == 10 and len(sub["expert_targets"]) == 2, f"sha={i1['sha256'][:16]}")
        g = good_receipt()
        gok, gerr = A.validate_gate_receipt_obj(g)
        add("receipt_roundtrip_valid", gok, gerr[:160])
        bz = copy.deepcopy(g)
        bz["host_parity"]["dequant_max_rel"] = 1e-3
        bz["expert_parity"]["gemm_max_rel"] = 2e-2
        bz["device_tiny"]["dequant_max_rel"] = 1e-3
        add("receipt_threshold_boundary_valid", A.validate_gate_receipt_obj(bz)[0])
        mutations = [
            ("dequant_threshold_refused", lambda d: d["host_parity"].update(dequant_max_rel=0.0011)),
            ("expert_threshold_refused", lambda d: d["expert_parity"].update(gemm_max_rel=0.0201)),
            ("device_threshold_refused", lambda d: d["device_tiny"].update(dequant_max_rel=0.0011)),
            ("repeat_false_refused", lambda d: d["host_parity"].update(repeat_bitwise=False)),
            ("peer_guard_false_refused", lambda d: d["mixed_family_guards"].update(peer_mode_refused=False)),
            ("scheduled_cap_false_refused",
             lambda d: d["mixed_family_guards"]["scheduled_bounds"].update(staged_matrices=99)),
            ("runtime_negctl_missing_refused", lambda d: d["fail_closed_negctls"].update(runtime=[])),
            ("planted_negctl_rc0_refused", lambda d: d["fail_closed_negctls"]["planted"][0].update(rc=0)),
            ("switches_refused", lambda d: d["switches"].update(registered=853)),
            ("doc_citations_refused", lambda d: d["doc_citations"].update({"pass": False})),
            ("admission_refused", lambda d: d["prevalidation"].update(admission_ready=False)),
            ("compile_mode_refused", lambda d: d["prevalidation"].update(compile_mode="lightweight_node3_prevalidation")),
            ("source_identity_stale_refused", lambda d: d["prevalidation"]["source_identity"].update(
                {"src/prefill/exl3_qfn_model_attach.cpp": "0" * 64})),
            ("binaries_missing_refused", lambda d: d["prevalidation"]["binaries"].popitem()),
            ("hipcc_missing_refused", lambda d: d["prevalidation"].pop("hipcc_compile_only")),
            ("hipcc_probe_sha_refused",
             lambda d: d["prevalidation"]["hipcc_compile_only"].update(probe_sha256="0" * 64)),
            ("hipcc_arch_refused",
             lambda d: d["prevalidation"]["hipcc_compile_only"].update(offload_arch="gfx90a")),
            ("nan_metric_refused", lambda d: d["host_parity"].update(dequant_max_rel=float("nan"))),
            ("negative_metric_refused", lambda d: d["host_parity"].update(dequant_max_rel=-0.001)),
            ("inf_metric_refused", lambda d: d["host_parity"].update(gemm_max_rel=float("inf"))),
            ("psi_refused", lambda d: d["gpu_gate_receipt"].update(psi_mem_avg10_max=6.0)),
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

        # ---- PA directive: node3 compile-only hipcc pass on the .cu device probe (auto-local) ----
        probe_sha = sha256_file(PROBE_CU)
        hipcc_dir = SCRATCH / "prevalidation"
        hipcc_dir.mkdir(parents=True, exist_ok=True)
        hipcc_json = hipcc_dir / f"hipcc_compile_only_{probe_sha}.json"
        hipcc_cmd = [sys.executable, str(HIPCC_JIG), "--root", str(ROOT), "--probe", PROBE_CU_REL,
                     "--json", "--out", str(hipcc_json)]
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
            print("hipcc detail:", (hout or herr or "")[-600:], file=sys.stderr)
        if hipcc_json.is_file():
            try:
                HERE.mkdir(parents=True, exist_ok=True)
                shutil.copy2(hipcc_json, HERE / hipcc_json.name)
            except Exception:
                pass

        # ---- light host-only g++ compile + test + 7 planted negctls + host probe parity (parallel setup) ----
        threads = max(1, min(4, os.cpu_count() or 1))
        bin_dir = tmpdir / "bin"
        obj_dir = tmpdir / "obj"
        bin_dir.mkdir(parents=True, exist_ok=True)
        obj_dir.mkdir(parents=True, exist_ok=True)
        gxx = shutil.which("g++") or "g++"
        base_flags = ["-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", "-Wno-unknown-pragmas",
                      f"-I{ROOT}/include", f"-I{ROOT}/tests/prefill"]
        compile_jobs = []
        for rel in COMMON_CPPS + [QFN_CPP]:
            obj = obj_dir / (pathlib.Path(rel).stem + ".o")
            compile_jobs.append((rel, obj, None))
        compile_jobs.append((str(HOST_TEST.relative_to(ROOT)), obj_dir / "qfn_test.o", None))
        compile_jobs.append((str(PROBE_CPP.relative_to(ROOT)), obj_dir / "qfn_probe.o", None))

        def compile_one(job):
            rel, obj, define = job
            cmd = [gxx] + base_flags + ([f"-D{define}"] if define else []) + ["-c", str(ROOT / rel), "-o", str(obj)]
            p = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=300)
            return rel, define, p.returncode, (p.stdout or "") + (p.stderr or "")

        c_t0 = time.monotonic()
        compile_errs = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=threads) as ex:
            for rel, define, rc, log in ex.map(compile_one, compile_jobs):
                if rc != 0:
                    compile_errs.append(f"{rel}{' -D' + define if define else ''}: {log[-300:]}")
        qfn_obj = str(obj_dir / "exl3_qfn_model_attach.o")
        test_obj = str(obj_dir / "qfn_test.o")
        probe_obj = str(obj_dir / "qfn_probe.o")
        other_objs = [str(obj_dir / (pathlib.Path(rel).stem + ".o")) for rel in COMMON_CPPS]
        link_ok = not compile_errs

        def link_bin(out_name, objs):
            cmd = [gxx] + objs + ["-o", str(bin_dir / out_name)]
            p = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=120)
            return p.returncode, (p.stdout or "") + (p.stderr or "")

        if link_ok:
            rc, log = link_bin("exl3_qfn_model_attach_test", [test_obj, qfn_obj] + other_objs)
            link_ok = rc == 0
            if not link_ok:
                compile_errs.append("link test: " + log[-300:])
        if link_ok:
            rc, log = link_bin("exl3_qfn_model_attach_probe", [probe_obj, qfn_obj] + other_objs)
            link_ok = rc == 0
            if not link_ok:
                compile_errs.append("link probe: " + log[-300:])
        planted_res = []
        if link_ok:
            # Planted negctl binaries: recompile only exl3_qfn_model_attach.cpp with -D<macro> and link.
            def planted_one(macro):
                obj = obj_dir / f"qfn_{macro}.o"
                cmd = [gxx] + base_flags + [f"-D{macro}", "-c", str(ROOT / QFN_CPP), "-o", str(obj)]
                p = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=300)
                if p.returncode != 0:
                    return macro, 127, None, (p.stdout or "") + (p.stderr or "")
                b = bin_dir / f"neg_{macro}"
                p2 = subprocess.run([gxx, test_obj, str(obj)] + other_objs + ["-o", str(b)],
                                    cwd=str(ROOT), capture_output=True, text=True, timeout=120)
                return macro, p2.returncode, b, (p2.stdout or "") + (p2.stderr or "")

            with concurrent.futures.ThreadPoolExecutor(max_workers=threads) as ex:
                for macro, lrc, b, log in ex.map(planted_one, PLANTED):
                    if lrc != 0 or not b.is_file():
                        planted_res.append({"name": macro, "rc": None, "ok": False, "error": log[-200:]})
                        continue
                    r = subprocess.run([str(b), "--prefill", str(ROOT / "src/prefill/prefill.cpp")],
                                       cwd=str(ROOT), capture_output=True, text=True, timeout=180)
                    planted_res.append({"name": macro, "rc": r.returncode, "ok": r.returncode == 1})
        setup_s = max(time.monotonic() - c_t0, 1e-9)
        test_rc = None
        host_raw = {}
        test_path = bin_dir / "exl3_qfn_model_attach_test"
        if link_ok and test_path.is_file():
            rawp = tmpdir / "host_raw.json"
            r = subprocess.run([str(test_path), "--receipt", str(rawp),
                                "--prefill", str(ROOT / "src/prefill/prefill.cpp")],
                               cwd=str(ROOT), capture_output=True, text=True, timeout=240)
            test_rc = r.returncode
            try:
                host_raw = json.loads(rawp.read_text())
            except Exception:
                host_raw = {}
        planted_ok = (len(planted_res) == len(PLANTED) and
                      all(e.get("rc") == 1 and e.get("ok") is True for e in planted_res) and
                      {e.get("name") for e in planted_res} == set(PLANTED))
        host_ok = bool(link_ok and test_rc == 0 and host_raw.get("ok") is True and
                       host_raw.get("failed") == 0 and planted_ok and
                       isinstance(host_raw.get("setup_s"), (int, float)) and host_raw.get("setup_s") > 0 and
                       isinstance(host_raw.get("threads"), int) and host_raw.get("threads") >= 1)
        add("host_test_compile_link", link_ok, "; ".join(compile_errs)[:300])
        add("host_test_run", host_ok,
            f"test_rc={test_rc} checks={host_raw.get('checks')} failed={host_raw.get('failed')} planted_ok={planted_ok}")
        add("planted_negctls_rc1", planted_ok,
            ",".join(f"{e['name'].split('_')[-1]}={e.get('rc')}" for e in planted_res))
        host_block = {
            "ok": host_ok, "compile_ok": link_ok, "test_rc": test_rc,
            "checks": host_raw.get("checks"), "failed": host_raw.get("failed"),
            "host_parity": host_raw.get("host_parity"), "expert_parity": host_raw.get("expert_parity"),
            "mixed_family_guards": host_raw.get("mixed_family_guards"),
            "non_exl3_bit_identical": host_raw.get("non_exl3_bit_identical"),
            "planted": planted_res,
            "runtime_negctls_n": len(((host_raw.get("fail_closed_negctls") or {}).get("runtime") or [])),
            "setup_s": host_raw.get("setup_s"), "threads": host_raw.get("threads"),
        }

        probe_path = bin_dir / "exl3_qfn_model_attach_probe"
        if link_ok and probe_path.is_file():
            work = tmpdir / "parity_work"
            gate_out = tmpdir / "parity_gate"
            work.mkdir(parents=True, exist_ok=True)
            gate_out.mkdir(parents=True, exist_ok=True)
            rc, out, err = run([sys.executable, str(TOOL), "--phase", "parity", "--pack", str(p1),
                                "--probe", str(probe_path), "--workdir", str(work),
                                "--gate-out", str(gate_out), "--receipt", str(tmpdir / "parity.json"),
                                "--rows", "2"], 300)
            try:
                praw = json.loads((tmpdir / "parity.json").read_text())
            except Exception:
                praw = {}
            p_ok = bool(rc == 0 and praw.get("ok") is True and
                        (praw.get("host_parity") or {}).get("ok") is True and
                        (praw.get("expert_parity") or {}).get("ok") is True and
                        (praw.get("probe") or {}).get("ok") is True and
                        (praw.get("probe") or {}).get("scheduled_staged") == 10)
            add("host_probe_numpy_parity", p_ok, praw.get("error", ""))
            parity_block = {
                "ok": p_ok, "host_parity": praw.get("host_parity"),
                "expert_parity": praw.get("expert_parity"),
                "probe": praw.get("probe"), "error": praw.get("error", ""),
            }
        else:
            add("host_probe_numpy_parity", False, "probe not built")
        parity_block["ok"] = bool(parity_block.get("ok") is True)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

    script_sha = sha256_file(TOOL)
    hipcc_block = {
        "ok": bool(h_ok), "probe_sha256": probe_sha,
        "kit": hres.get("kit"), "offload_arch": hres.get("offload_arch"), "mode": hres.get("mode"),
        "hipcc_version": hres.get("hipcc_version"), "hipcc": hres.get("hipcc"),
        "cmd": " ".join(shlex.quote(x) for x in hipcc_cmd),
        "json_path": str(hipcc_json), "json_sha256": hjson_sha,
        "house_copy_path": str(HERE / hipcc_json.name), "rc": hrc,
        "result": {"ok": hres.get("ok"), "failed": hres.get("failed"), "total": hres.get("total"),
                   "probes": [{"probe": p.get("probe"), "sha256": p.get("sha256"), "ok": p.get("ok"),
                               "rc": p.get("rc")} for p in hprobes if isinstance(p, dict)]},
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    total_s = max(time.monotonic() - t_start, 1e-9)
    parallel_setup = {"setup_s": setup_s, "threads": threads,
                      "total_prevalidation_s": total_s,
                      "ok": bool(setup_s > 0 and threads >= 1)}
    rec = {
        "kind": "exl3-qfn-model-attach-prevalidation",
        "validator_version": VALIDATOR_VERSION,
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "host": os.uname().nodename, "root": str(ROOT),
        "hipcc_compile_only": hipcc_block,
        "host_test": host_block,
        "parity_probe": parity_block,
        "parallel_setup": parallel_setup,
        "scripts": {
            "tool": {"path": str(TOOL), "sha256": script_sha},
            "test": {"path": str(TEST), "sha256": sha256_file(TEST)},
            "probe_cpp": {"path": str(PROBE_CPP), "sha256": sha256_file(PROBE_CPP)},
            "probe_cu": {"path": str(PROBE_CU), "sha256": sha256_file(PROBE_CU)},
            "host_test_cpp": {"path": str(HOST_TEST), "sha256": sha256_file(HOST_TEST)},
            "driver": {"path": str(PREREG_DRIVER), "sha256": sha256_file(PREREG_DRIVER)},
            "phase": {"path": str(PHASE), "sha256": sha256_file(PHASE)},
            "prereg": {"path": str(PREREG), "sha256": sha256_file(PREREG) if PREREG.is_file() else None},
        },
        "checks": checks,
        "ok": bool(ok_all),
        "compile_mode": "lightweight_node3_prevalidation",
        "admission_ready": False,
        "requires_full_compile_for_admission": True,
        "requires_gpu_device_tiny": True,
        "full_gate_requirements": [
            "node2 BUILD-slot full_compile prevalidation receipt (ok=true, admission_ready=true)",
            "node3 compile-only hipcc pass already recorded (hipcc_compile_only ok=true, probe sha bound, kit/arch/mode)",
            "host attach test + 7 planted negctls rc1 + host probe numpy dense/expert parity (node3 light evidence recorded)",
            "gfx1151 device tiny parity (dense+expert device dequant/GEMM dequant<=1e-3, GEMM<=2e-2, repeat bitwise, negctls)",
            "aggregate gate receipt validation + switches 852 + doc citations + gpu_gate PSI/mem",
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
             (back.get("parallel_setup") or {}).get("ok") is True)
    if not rt_ok:
        print("FAIL prevalidation receipt readback", file=sys.stderr)
        return 1
    HERE.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(out_path, HERE / f"{script_sha}.json")
    print(f"prevalidation ok={ok_all} admission_ready=false receipt={out_path}")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
