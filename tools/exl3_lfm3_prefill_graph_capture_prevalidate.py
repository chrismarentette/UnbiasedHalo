#!/usr/bin/env python3
"""Script-sha-keyed lightweight node3 prevalidation receipt for card 1082f7
(exl3-lfm3-prefill-graph-capture).

Lightweight mode (NO GPU, NO real weights/downloads, NO heavy node3 compile): py_compile, unit tests (zero
skips), switches 852 + doc citations gates, frozen PREREG baseline-hash check, synthetic LFM3 fixture
selection/dry-run, aggregate gate receipt round-trip + falsy-zero + mutation negctls, missing/truncated pack
fail-closed checks, driver dry-run, PLUS:
  * PA directive node3 compile-only hipcc pass on the .cu graph probe (`~/house/jigs/hipcc-prep-check.py`,
    auto-local `--machine ""`, TheRock-7.14.1 gfx1151 -fsyntax-only), recorded as `hipcc_compile_only`
    {ok, probe_sha256, kit, offload_arch, mode, ...};
  * pinned single-kit SDK fields + runtime-resolved libhipblas negctl (same SDK root, ldd under root, not
    /opt/rocm, soname matches);
  * parallel setup probe (thread pool reading fixture matrix blobs, hw capped 32) + probe source feature checks
    (std::thread/hardware_concurrency/setup_s/parallel_threads/hipStreamBeginCapture/hipStreamEndCapture/
    hipGraphGetNodes/hipGraphInstantiateWithFlags/hipGraphLaunch/scheduled_blob_valid/pointer_stability_ok/
    plan_exl3_graph_zone/validate_exl3_captured_nodes) recording setup_s/threads.

Writes `<scratch>/prevalidation/<tool_sha>.json` + copy under `~/house/receipts/prevalidation/<tool_sha>.json`;
receipt is parsed back before exit.  Honest admission fields: compile_mode="lightweight_node3_prevalidation",
admission_ready=false, requires_full_compile_for_admission=true, requires_node2_functional_window=true.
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
SCRATCH = pathlib.Path(os.path.expanduser("~/scratch/unbiased-halo/1082f7-lfm3-prefill-graph-capture"))
HERE = pathlib.Path(os.path.expanduser("~/house/receipts/prevalidation"))
TOOL = ROOT / "tools" / "exl3_lfm3_prefill_graph_capture.py"
TEST = ROOT / "tools" / "test_exl3_lfm3_prefill_graph_capture.py"
PREREG_DRIVER = ROOT / "tools" / "exl3_lfm3_prefill_graph_capture_prereg.py"
PHASE = ROOT / "tools" / "exl3_lfm3_prefill_graph_capture_phase.py"
PROBE_CU = ROOT / "tools" / "exl3_lfm3_prefill_graph_capture_probe.cu"
PREREG = ROOT / "docs" / "EXL3_LFM3_PREFILL_GRAPH_CAPTURE_PREREG.md"
HIPCC_JIG = pathlib.Path(os.environ.get("HIPCC_PREP_CHECK_JIG") or
                         os.path.expanduser("~/house/jigs/hipcc-prep-check.py"))
PROBE_CU_REL = "tools/exl3_lfm3_prefill_graph_capture_probe.cu"
VALIDATOR_VERSION = "exl3-lfm3-prefill-graph-capture-prevalidate-v1"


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
    import exl3_lfm3_realprefill as B  # noqa: E402
    import exl3_lfm3_prefill_graph_capture as A  # noqa: E402
    import exl3_lfm3_prefill_graph_capture_phase as PHASE_MOD  # noqa: E402
    from test_exl3_lfm3_prefill_graph_capture import good_receipt  # noqa: E402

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
    perf_probe_rel = "tools/exl3_lfm3_realprefill_perf_parity_probe.cpp"
    add("perf_parity_probe_frozen",
        perf_probe_rel in A.BASELINE_FILES and pm.get(perf_probe_rel) == sha256_file(ROOT / perf_probe_rel),
        f"sha={pm.get(perf_probe_rel, '')[:16]}")
    plan = A.dry_run_plan()
    add("dry_run_plan", plan["gate"] == A.EXPECTED_GATE and
        plan["thresholds"]["logits_rel"] == 1e-3 and
        plan["thresholds"]["gemm_rel"] == 2e-2 and
        plan["thresholds"]["node_cap"] == 4096 and
        plan["thresholds"]["hang_guard_nodes"] == 8192 and
        plan["thresholds"]["mode"] == "FUNCTIONAL" and
        plan["thresholds"]["throughput_claims"] is False, "")
    drv = subprocess.run([sys.executable, str(PREREG_DRIVER), "--dry-run"], cwd=str(ROOT),
                         capture_output=True, text=True)
    try:
        drv_plan = json.loads(drv.stdout)
        drv_ok = (drv.returncode == 0 and drv_plan.get("gate") == A.EXPECTED_GATE and
                  drv_plan.get("stages") == ["build", "parity", "planted", "graph", "gate"] and
                  drv_plan.get("pass_class") == "FUNCTIONAL" and
                  drv_plan.get("throughput_claims") is False and
                  drv_plan.get("gpu_phases") == ["parity", "planted", "graph"] and
                  (drv_plan.get("isolation_boundary") or {}).get("scope") == "parity_planted_graph" and
                  (drv_plan.get("isolation_boundary") or {}).get("phases") == ["parity", "planted", "graph"] and
                  (drv_plan.get("isolation_boundary") or {}).get("env_marker") ==
                  "EXL3_PREFILL_GRAPH_ISOLATED=1" and
                  (drv_plan.get("isolation_boundary") or {}).get("owner") == "driver" and
                  (drv_plan.get("prevalidation_receipt_flow") or {}).get("step1", "").startswith("--prevalidate") and
                  (drv_plan.get("prevalidation_receipt_flow") or {}).get("step2", "").startswith("--stage all") and
                  drv_plan.get("outer_gpu_gate_receipt_role") == A.OUTER_ROLE)
    except Exception:
        drv_ok = False
    add("driver_dry_run", drv_ok, f"rc={drv.returncode}")

    tmpdir = pathlib.Path(tempfile.mkdtemp(prefix="exl3_prefill_graph_preval_"))
    try:
        p1, p2 = tmpdir / "a.exl3pack", tmpdir / "b.exl3pack"
        B.build_fixture_pack(tmpdir / "f1", seed=1234)
        d1 = tmpdir / "f1" / "lfm3_realprefill_fixture.exl3pack"
        B.build_fixture_pack(tmpdir / "f2", seed=1234)
        d2 = tmpdir / "f2" / "lfm3_realprefill_fixture.exl3pack"
        shutil.copy2(d1, p1)
        shutil.copy2(d2, p2)
        dsha1, dsha2 = sha256_file(p1), sha256_file(p2)
        add("fixture_deterministic_double_build", dsha1 == dsha2 and p1.read_bytes() == p2.read_bytes(),
            f"sha={dsha1[:16]}")
        sel = A.select_pack(p1)
        add("fixture_selection_13_matrices",
            sel["matrix_count"] == 13 and sel["pack_sha256"] == sha256_file(p1) and
            sel["prompt_tokens"] == A.PROMPT_TOKENS and sel["parity_tokens"] == A.PARITY_TOKENS and
            sel["replay_repeats"] == A.REPLAY_REPEATS and
            sel["prompt_sha256"] == A.sha256_text(json.dumps(A.FIXED_PROMPT_IDS)))
        man = tmpdir / "selection.txt"
        man.write_text(sel["selection_manifest"])
        lines = man.read_text().splitlines()
        add("selection_manifest_format",
            lines[0] == "# exl3_lfm3_prefill_graph_capture_selection v1" and "version 1" in lines and
            "prompt_tokens 5" in lines and "parity_tokens 5" in lines and "replay_repeats 8" in lines and
            "prompt 597 5205 302 3980 355" in lines and
            sum(1 for l in lines if l.startswith("matrix ")) == 13)
        rc, o, e = run([sys.executable, str(TOOL), "--phase", "dry-run", "--pack", str(p1)], 120)
        try:
            dr = json.loads(o)
            add("tool_dry_run_fixture", rc == 0 and dr["selection_probe"]["ok"] and
                dr["selection_probe"]["matrix_count"] == 13)
        except Exception:
            add("tool_dry_run_fixture", False, (o + e)[-160:])

        g = good_receipt()
        gok, gerr = A.validate_gate_receipt_obj(g)
        add("receipt_roundtrip_valid", gok, "; ".join(gerr)[:200])
        lr = copy.deepcopy(g)
        lr["numeric_parity"].update(token_parity=False, accept_mode="logits_rel", logits_rel=1e-3)
        add("receipt_logits_rel_boundary_valid", A.validate_gate_receipt_obj(lr)[0])
        lr0 = copy.deepcopy(g)
        lr0["numeric_parity"].update(token_parity=False, accept_mode="logits_rel", logits_rel=0.0)
        add("receipt_falsy_zero_valid", A.validate_gate_receipt_obj(lr0)[0])
        mutations = [
            ("mode_measure_refused", lambda d: d.update(mode="MEASURE")),
            ("pass_class_refused", lambda d: d.update(pass_class="MEASURE")),
            ("throughput_claims_refused", lambda d: d.update(throughput_claims=True)),
            ("graph_mode_refused", lambda d: d["graph"].update(mode="MEASURE")),
            ("graph_ok_false_refused", lambda d: d["graph"].update(ok=False)),
            ("node_cap_refused", lambda d: d["graph"].update(node_cap=8192)),
            ("hang_guard_refused", lambda d: d["graph"].update(hang_guard_nodes=4096)),
            ("chunk_target_refused", lambda d: d["graph"].update(chunk_target=4096)),
            ("planned_nodes_refused", lambda d: d["graph"].update(planned_nodes=1)),
            ("planned_chunks_refused", lambda d: d["graph"].update(planned_chunks=0)),
            ("captured_nodes_over_cap_refused",
             lambda d: d["graph"].update(captured_nodes=A.NODE_CAP + 1)),
            ("captured_nodes_zero_refused", lambda d: d["graph"].update(captured_nodes=0)),
            ("capture_safe_false_refused", lambda d: d["graph"].update(capture_safe=False)),
            ("nodes_within_cap_false_refused", lambda d: d["graph"].update(nodes_within_cap=False)),
            ("node_guard_false_refused", lambda d: d["graph"].update(node_guard_ok=False)),
            ("pointer_stability_false_refused",
             lambda d: d["graph"].update(pointer_stability_verified=False)),
            ("scheduled_blobs_false_refused", lambda d: d["graph"].update(scheduled_blobs_ok=False)),
            ("eager_vs_replay_bitwise_false_refused",
             lambda d: d["graph"].update(eager_vs_replay_bitwise=False)),
            ("replay_repeat_bitwise_false_refused",
             lambda d: d["graph"].update(replay_repeat_bitwise=False)),
            ("eager_repeat_bitwise_false_refused",
             lambda d: d["graph"].update(eager_repeat_bitwise=False)),
            ("capture_zone_host_op_refused",
             lambda d: d["graph"]["capture_zone"].update(host_ops_inside_capture=1)),
            ("capture_ops_refused_false_refused",
             lambda d: d["graph"]["capture_zone"].update(capture_ops_refused_all=False)),
            ("hooks_capture_dequant_refused",
             lambda d: d["graph"]["hooks"].update(capture_dequant_calls=1)),
            ("hooks_capture_gemm_refused",
             lambda d: d["graph"]["hooks"].update(capture_gemm_calls=1)),
            ("hooks_replay_dequant_refused",
             lambda d: d["graph"]["hooks"].update(replay_dequant_calls=1)),
            ("hooks_replay_gemm_refused",
             lambda d: d["graph"]["hooks"].update(replay_gemm_calls=1)),
            ("hooks_eager_dequant_refused",
             lambda d: d["graph"]["hooks"].update(eager_dequant_calls=1)),
            ("hooks_eager_gemm_refused",
             lambda d: d["graph"]["hooks"].update(eager_gemm_calls=1)),
            ("setup_scheduled_resolved_refused",
             lambda d: d["graph"]["setup"].update(scheduled_blobs_resolved=1)),
            ("setup_blob_bytes_refused",
             lambda d: d["graph"]["setup"].update(scheduled_blob_bytes=0)),
            ("setup_prepare_zone_refused",
             lambda d: d["graph"]["setup"].update(prepare_zone_ok=False)),
            ("graph_parity_rel_refused", lambda d: d["graph"]["parity"].update(max_rel=0.03)),
            ("graph_parity_tol_refused", lambda d: d["graph"]["parity"].update(tolerance=1e-3)),
            ("graph_parity_finite_refused", lambda d: d["graph"]["parity"].update(finite=False)),
            ("graph_parity_repeat_refused", lambda d: d["graph"]["parity"].update(repeat_bitwise=False)),
            ("graph_parity_eager_replay_refused",
             lambda d: d["graph"]["parity"].update(eager_vs_replay_bitwise=False)),
            ("graph_parity_replay_repeat_refused",
             lambda d: d["graph"]["parity"].update(replay_repeat_bitwise=False)),
            ("graph_parity_dequant_once_refused", lambda d: d["graph"]["parity"].update(dequant_once=False)),
            ("graph_probe_rc_refused", lambda d: d["graph"]["probe"].update(rc=1)),
            ("graph_probe_failed_refused", lambda d: d["graph"]["probe"].update(failed=1)),
            ("graph_runtime_negctl_missing_refused",
             lambda d: d["graph"]["probe_negctls"].update(runtime=[])),
            ("graph_planted_negctl_missing_refused",
             lambda d: d["graph"]["probe_negctls"].update(planted=[])),
            ("graph_planted_rc0_refused",
             lambda d: d["graph"]["probe_negctls"]["planted"][0].update(rc=0)),
            ("graph_planted_name_refused",
             lambda d: d["graph"]["probe_negctls"]["planted"][0].update(name="bogus_planted")),
            ("graph_runtime_name_refused",
             lambda d: d["graph"]["probe_negctls"]["runtime"][0].update(name="bogus_name")),
            ("numeric_logits_threshold_refused",
             lambda d: d["numeric_parity"].update(token_parity=False, accept_mode="logits_rel",
                                                  logits_rel=0.002)),
            ("numeric_repeat_false_refused",
             lambda d: d["numeric_parity"].update(repeat_bitwise=False)),
            ("numeric_dequant_refused", lambda d: d["numeric_parity"].update(dequant_calls=2)),
            ("numeric_pack_sha_refused",
             lambda d: d["numeric_parity"].update(pack_sha256="1" * 64)),
            ("numeric_runtime_negctl_missing_refused",
             lambda d: d["numeric_parity"]["probe_negctls"].update(runtime=[])),
            ("numeric_planted_negctl_missing_refused",
             lambda d: d["numeric_parity"]["probe_negctls"].update(planted=[])),
            ("isolation_verified_false_refused", lambda d: d.update(isolation_verified=False)),
            ("isolation_block_missing_refused", lambda d: d.pop("isolation")),
            ("isolation_scope_refused", lambda d: d["isolation"].update(phase_scope="graph_only")),
            ("isolation_cleanup_false_refused",
             lambda d: d["isolation"].update(cleanup_verified=False)),
            ("isolation_psi_refused", lambda d: d["isolation"].update(psi_max=6.0)),
            ("isolation_ack_refused", lambda d: d["isolation"].update(window_ack="")),
            ("outer_role_refused", lambda d: d.update(outer_gpu_gate_receipt_role="floor_gated")),
            ("outer_missing_refused", lambda d: d.pop("outer_gpu_gate_receipt")),
            ("pack_sha_refused", lambda d: d.update(pack_sha256="xyz")),
            ("fixed_prompt_refused", lambda d: d["fixed_prompt"].update(ids=[1, 2, 3])),
            ("fixed_prompt_sha_refused", lambda d: d["fixed_prompt"].update(sha256="0" * 64)),
            ("psi_refused", lambda d: d["gpu_gate_receipt"].update(psi_mem_avg10_max=6.0)),
            ("mem_refused", lambda d: d["gpu_gate_receipt"].update(mem_available_min_gib=1.0)),
            ("gpu_exit_refused", lambda d: d["gpu_gate_receipt"].update(exit_code=1)),
            ("switches_refused", lambda d: d["switches"].update(registered=853)),
            ("doc_citations_refused", lambda d: d["doc_citations"].update({"pass": False})),
            ("prevalidation_admission_refused",
             lambda d: d["prevalidation"].update(admission_ready=False)),
            ("prevalidation_compile_mode_refused",
             lambda d: d["prevalidation"].update(compile_mode="lightweight_node3_prevalidation")),
            ("prevalidation_prereg_sha_missing_refused",
             lambda d: d["prevalidation"].pop("prereg_sha256")),
            ("prevalidation_prereg_sha_wrong_refused",
             lambda d: d["prevalidation"].update(prereg_sha256="0" * 64)),
            ("nan_metric_refused", lambda d: d["graph"]["parity"].update(max_rel=float("nan"))),
            ("missing_field_refused", lambda d: d["graph"]["hooks"].update(eager_gemm_calls=None)),
        ]
        for name, mut in mutations:
            rp = tmpdir / f"rec_{name}.json"
            d = copy.deepcopy(g)
            mut(d)
            rp.write_text(json.dumps(d, allow_nan=True))
            rc, _o, _e = run([sys.executable, str(TOOL), "--phase", "gate", "--receipt", str(rp)], 60)
            add(f"receipt_{name}", rc != 0)
        rp = tmpdir / "rec_truncated.json"
        rp.write_text('{"ok": true, "graph": [')
        rc, _o, _e = run([sys.executable, str(TOOL), "--phase", "gate", "--receipt", str(rp)], 60)
        add("receipt_truncated_refused", rc != 0)
        rp = tmpdir / "rec_good.json"
        rp.write_text(json.dumps(g))
        rc, o, e = run([sys.executable, str(TOOL), "--phase", "gate", "--receipt", str(rp)], 60)
        add("gate_phase_valid_rc0", rc == 0, (o + e).strip()[-160:])

        # probe object validation roundtrip + key mutations
        raw_probe = {
            "kind": "exl3_lfm3_prefill_graph_capture_probe", "ok": True, "checks": 80, "failed": 0, "error": "",
            "selection": {"prompt_tokens": A.PROMPT_TOKENS, "parity_tokens": A.PARITY_TOKENS,
                          "replay_repeats": A.REPLAY_REPEATS, "matrices": 13},
            "prompt": {"ids": list(A.FIXED_PROMPT_IDS)},
            "setup_s": 1.0, "threads": 8,
            "setup": {"threads": 8, "setup_s": 1.0, "host_pack_load_s": 0.4, "device_load_s": 0.4,
                      "scheduled_blobs_resolved": 13, "scheduled_blob_bytes": 1000,
                      "scheduled_blob_max_bytes": 100, "prepare_zone_ok": True},
            "graph": {
                "ok": True, "capture_safe": True, "node_cap": A.NODE_CAP,
                "hang_guard_nodes": A.HANG_GUARD_NODES, "chunk_target": A.CHUNK_TARGET,
                "planned_nodes": (A.DEQUANT_NODES + A.GEMM_NODES) * 13, "planned_chunks": 1,
                "captured_nodes": 39, "nodes_within_cap": True, "node_guard_ok": True,
                "graph_nodes_query_ok": True, "graph_instantiate_ok": True,
                "pointer_stability_verified": True, "scheduled_blobs_ok": True,
                "eager_vs_replay_bitwise": True, "replay_repeat_bitwise": True,
                "eager_repeat_bitwise": True, "replay_repeats": A.REPLAY_REPEATS, "elapsed_s": 0.2,
                "capture_zone": {"host_ops_inside_capture": 0, "capture_ops_refused_all": True,
                                 "capture_safe": True},
                "hooks": {"eager_dequant_calls": 26, "eager_gemm_calls": 26,
                          "capture_dequant_calls": 13, "capture_gemm_calls": 13,
                          "replay_dequant_calls": 0, "replay_gemm_calls": 0},
            },
            "parity": {"matrices": 13, "tokens": A.PROMPT_TOKENS, "max_rel": 0.0, "tolerance": 2e-2,
                       "finite": True, "repeat_bitwise": True, "eager_vs_replay_bitwise": True,
                       "replay_repeat_bitwise": True, "eager_repeat_bitwise": True,
                       "dequant_once": True, "dequant_calls_per_matrix_per_pass": 1,
                       "gemm_calls_per_matrix_per_pass": 1},
            "negctls": {"ok": True, "cases": [{"name": n, "ok": True} for n in A.RUNTIME_NEGCTLS]},
        }
        add("probe_obj_roundtrip_valid", A.validate_probe_obj(raw_probe)[0])
        pmut = [
            ("probe_captured_nodes_over_cap_refused",
             lambda d: d["graph"].update(captured_nodes=A.NODE_CAP + 1)),
            ("probe_eager_replay_false_refused",
             lambda d: d["graph"].update(eager_vs_replay_bitwise=False)),
            ("probe_scheduled_blobs_false_refused",
             lambda d: d["graph"].update(scheduled_blobs_ok=False)),
            ("probe_capture_zone_host_op_refused",
             lambda d: d["graph"]["capture_zone"].update(host_ops_inside_capture=1)),
            ("probe_hooks_capture_dequant_refused",
             lambda d: d["graph"]["hooks"].update(capture_dequant_calls=1)),
            ("probe_hooks_replay_dequant_refused",
             lambda d: d["graph"]["hooks"].update(replay_dequant_calls=1)),
            ("probe_negctl_missing_refused", lambda d: d["negctls"].update(cases=[])),
        ]
        for name, mut in pmut:
            d = copy.deepcopy(raw_probe)
            mut(d)
            add(name, not A.validate_probe_obj(d)[0])

        rc, o, e = run([sys.executable, str(TOOL), "--phase", "select", "--pack",
                        str(tmpdir / "missing.exl3pack")], 60)
        add("missing_pack_refused", rc != 0 and "not found" in (o + e))
        trunc = tmpdir / "trunc.exl3pack"
        trunc.write_bytes(p1.read_bytes()[:512])
        rc, o, e = run([sys.executable, str(TOOL), "--phase", "select", "--pack", str(trunc)], 60)
        add("truncated_pack_refused", rc != 0)

        # PA directive: node3 compile-only hipcc pass on the .cu probe (auto-local: empty --machine)
        probe_sha = sha256_file(PROBE_CU)
        hipcc_dir = SCRATCH / "prevalidation"
        hipcc_dir.mkdir(parents=True, exist_ok=True)
        hipcc_json = hipcc_dir / f"hipcc_compile_only_{probe_sha}.json"
        hipcc_cmd = [sys.executable, str(HIPCC_JIG), "--machine", "", "--root", str(ROOT),
                     "--probe", PROBE_CU_REL, "--json", "--out", str(hipcc_json)]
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

        import exl3_pack as X
        pf = X.PackFile(p1, validate=True)
        names = list(pf.matrices.keys())
        t_s0 = time.time()
        for nm in names:
            pf.read_matrix_blob(nm)
        serial_s = time.time() - t_s0
        p_threads = max(1, min(os.cpu_count() or 1, 32))
        t_p0 = time.time()
        with concurrent.futures.ThreadPoolExecutor(max_workers=p_threads) as ex:
            list(ex.map(lambda nm: pf.read_matrix_blob(nm), names))
        par_s = time.time() - t_p0
        feat_src = PROBE_CU.read_text()
        feat_ok = all(m in feat_src for m in
                      ("std::thread", "hardware_concurrency", "setup_s", "parallel_threads",
                       "hipStreamBeginCapture", "hipStreamEndCapture", "hipGraphGetNodes",
                       "hipGraphInstantiateWithFlags", "hipGraphLaunch", "scheduled_blob_valid",
                       "pointer_stability_ok", "plan_exl3_graph_zone", "validate_exl3_captured_nodes"))
        par_ok = bool(feat_ok and p_threads >= 1 and par_s > 0 and serial_s >= 0 and
                      par_s <= max(serial_s * 2.0, serial_s + 0.1))
        parallel_setup = {
            "setup_s": round(par_s, 6), "single_core_est": round(serial_s, 6),
            "threads": p_threads, "threads_cap": 32, "items": len(names),
            "ok": par_ok, "probe_source_features_ok": bool(feat_ok),
            "mode": "synthetic_fixture_matrix_blob_load_threadpool",
            "probe_features": {"graph_probe_threads": bool("std::thread" in feat_src and
                                                           "hardware_concurrency" in feat_src),
                               "graph_capture_markers": bool("hipStreamBeginCapture" in feat_src and
                                                             "hipGraphLaunch" in feat_src),
                               "scheduled_blob_guard": bool("scheduled_blob_valid" in feat_src),
                               "pointer_stability_guard": bool("pointer_stability_ok" in feat_src),
                               "node_guard_markers": bool("validate_exl3_captured_nodes" in feat_src and
                                                          "8192" in feat_src)},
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

    # ---- node3 prebuild staging (PA directive): record compile_cmd/compile_s/-j/staged binaries ----------
    staging_dir = SCRATCH / "staging"
    staging_bin = staging_dir / "bin"
    staging_gate = staging_dir / "gate_out"
    bp_path = staging_gate / "build_phase.json"
    expected_bins = (["exl3_lfm3_realprefill_probe"] +
                     [f"negp_{m}" for m in PHASE_MOD.PARITY_PLANTED] +
                     ["exl3_lfm3_prefill_graph_capture_probe"] +
                     [f"neg_{m}" for m in PHASE_MOD.PLANTED])
    prebuild = {"present": bool(bp_path.is_file()), "staged_dir": str(staging_dir),
                "build_dir": str(staging_bin), "gate_out": str(staging_gate),
                "compile_mode": "direct_to_binary_no_objects", "objects": []}
    if prebuild["present"]:
        try:
            bp = json.loads(bp_path.read_text())
        except Exception:
            bp = {}
        bins = bp.get("binaries") if isinstance(bp.get("binaries"), dict) else {}
        names_ok = set(bins.keys()) == set(expected_bins)
        bins_rc0 = names_ok and all(isinstance(bins.get(n), dict) and bins[n].get("rc") == 0
                                    for n in expected_bins)
        live_sha = {}
        live_ok = names_ok and bins_rc0
        for n in expected_bins:
            p = staging_bin / n
            s = sha256_file(p) if p.is_file() else None
            live_sha[n] = s
            if s is None or bins.get(n, {}).get("sha256") != s:
                live_ok = False
        sums_path = staging_bin / "SHA256SUMS"
        sums = {}
        if sums_path.is_file():
            for line in sums_path.read_text().splitlines():
                parts = line.split(None, 1)
                if len(parts) == 2:
                    sums[parts[1].strip()] = parts[0].strip()
        sums_match = bool(sums_path.is_file() and set(sums) == set(expected_bins) and
                          all(sums.get(n) == live_sha.get(n) for n in expected_bins) and
                          bp.get("sha256sums_sha256") == sha256_file(sums_path))
        src_sha_ok = bool(
            bp.get("parity_probe_sha256") == sha256_file(ROOT / "tools/exl3_lfm3_realprefill_perf_parity_probe.cpp") and
            bp.get("graph_probe_sha256") == sha256_file(PROBE_CU) and
            bp.get("parity_tool_sha256") == sha256_file(ROOT / "tools/exl3_lfm3_realprefill.py"))
        s_sums_rc, s_sums_o, s_sums_e = run(["sha256sum", "-c", "SHA256SUMS"], 60, cwd=staging_bin)
        verify_script = "/home/ctmar/scratch/house/node3-rocm-devkit/node3-build.sh"
        verify_cmd = ["bash", verify_script, "verify", str(staging_bin)]
        if pathlib.Path(verify_script).is_file():
            vrc, vo, ve = run(verify_cmd, 180)
            verify_ok = (vrc == 0)
            verify_tail = ((vo or "") + (ve or "")).strip()[-400:]
        else:
            vrc, verify_ok, verify_tail = None, False, "node3-build.sh not found"
        jobs_v = bp.get("jobs")
        compile_s_v = bp.get("compile_s")
        prebuild_s_v = bp.get("prebuild_s")
        compile_cmd_v = bp.get("compile_cmd")
        pb_ok = bool(
            bp.get("ok") is True and names_ok and bins_rc0 and live_ok and sums_match and src_sha_ok and
            s_sums_rc == 0 and verify_ok and isinstance(jobs_v, int) and not isinstance(jobs_v, bool) and
            jobs_v == 6 and isinstance(compile_s_v, (int, float)) and compile_s_v > 0 and
            isinstance(prebuild_s_v, (int, float)) and prebuild_s_v > 0 and
            isinstance(compile_cmd_v, str) and bool(compile_cmd_v) and
            bp.get("objects") == [] and bp.get("compile_mode") == "direct_to_binary_no_objects")
        prebuild.update({
            "ok": pb_ok, "compile_cmd": compile_cmd_v, "compile_s": compile_s_v,
            "prebuild_s": prebuild_s_v, "jobs": jobs_v, "jobs_cap": 6,
            "sdk_root": bp.get("sdk_root"), "hipcc": bp.get("hipcc"),
            "hipcc_version": bp.get("hipcc_version"), "gxx": bp.get("gxx"),
            "link_flags": bp.get("link_flags"), "compile_mode": bp.get("compile_mode",
                                                                       "direct_to_binary_no_objects"),
            "objects": bp.get("objects", []),
            "staged_binaries": [{"name": n, "sha256": live_sha.get(n)} for n in expected_bins],
            "binaries_rc0": bool(bins_rc0), "binaries_live_sha_match": bool(live_ok),
            "names_ok": bool(names_ok), "sha256sums_file": str(sums_path),
            "sha256sums_sha256": bp.get("sha256sums_sha256"),
            "sha256sums_match": bool(sums_match), "sha256sum_check_rc": s_sums_rc,
            "source_sha_match": bool(src_sha_ok),
            "verify_cmd": " ".join(shlex.quote(x) for x in verify_cmd),
            "verify_rc": vrc, "verify_ok": bool(verify_ok), "verify_output_tail": verify_tail,
            "node3_build_wrapper": verify_script,
            "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        })
        add("prebuild_staging", pb_ok,
            f"jobs={jobs_v} compile_s={compile_s_v} prebuild_s={prebuild_s_v} "
            f"bins={len(expected_bins)} verify_ok={verify_ok} sdk={bp.get('sdk_root')}")
    else:
        prebuild["ok"] = None
        add("prebuild_staging_absent", True,
            f"no node3 staging manifest at {bp_path} (optional outside node3 prebuild; node2 authoritative full_compile)")

    script_sha = sha256_file(TOOL)
    h_ok_block = {
        "ok": bool(h_ok), "probe_sha256": sha256_file(PROBE_CU),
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
        "kind": "exl3-lfm3-prefill-graph-capture-prevalidation",
        "validator_version": VALIDATOR_VERSION,
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "host": os.uname().nodename, "root": str(ROOT),
        "pass_class": "FUNCTIONAL", "throughput_claims": False,
        "hipcc_compile_only": h_ok_block,
        "sdk_fields": sdk_fields,
        "parallel_setup": parallel_setup,
        "prebuild": prebuild,
        "compile_cmd": prebuild.get("compile_cmd"),
        "compile_s": prebuild.get("compile_s"),
        "prebuild_s": prebuild.get("prebuild_s"),
        "compile_jobs": prebuild.get("jobs"),
        "staged_binaries": prebuild.get("staged_binaries", []),
        "staged_objects": prebuild.get("objects", []),
        "staged_dir": prebuild.get("staged_dir"),
        "scripts": {
            "tool": {"path": str(TOOL), "sha256": script_sha},
            "test": {"path": str(TEST), "sha256": sha256_file(TEST)},
            "driver": {"path": str(PREREG_DRIVER), "sha256": sha256_file(PREREG_DRIVER)},
            "phase": {"path": str(PHASE), "sha256": sha256_file(PHASE)},
            "probe_cu": {"path": str(PROBE_CU), "sha256": sha256_file(PROBE_CU)},
            "parity_probe_cpp": {"path": str(ROOT / perf_probe_rel), "sha256": sha256_file(ROOT / perf_probe_rel)},
            "parity_tool": {"path": str(ROOT / "tools/exl3_lfm3_realprefill.py"),
                            "sha256": sha256_file(ROOT / "tools/exl3_lfm3_realprefill.py")},
            "prereg": {"path": str(PREREG), "sha256": sha256_file(PREREG) if PREREG.is_file() else None},
        },
        "prereg_sha256": sha256_file(PREREG) if PREREG.is_file() else None,
        "checks": checks,
        "ok": ok_all,
        "compile_mode": "lightweight_node3_prevalidation",
        "admission_ready": False,
        "requires_probe_compile": True,
        "requires_hipcc_compile": True,
        "requires_node2_functional_window": True,
        "requires_driver_owned_gpu_isolation": True,
        "requires_full_compile_for_admission": True,
        "full_gate_requirements": [
            "node3 compile-only hipcc pass recorded (hipcc_compile_only ok=true, probe sha bound, kit/arch/mode)",
            "node2 BUILD slot: hipcc gfx1151 graph probe + 6 planted binaries + g++ frozen 45513a perf_parity probe + 4 planted binaries compile rc0",
            "real W1 lfm3_q4.exl3pack parity phase executed (unchanged 30685a tool + frozen 45513a parallel perf_parity probe: token_parity OR logits_rel<=1e-3, repeat bitwise)",
            "driver-owned clean FUNCTIONAL isolation boundary across the full GPU span parity+planted+graph in one enter/exit (phase_scope=parity_planted_graph)",
            "parallel setup (up to 32 threads): setup_s/threads recorded; scheduled device blobs resolved before capture",
            "node3 prebuild staging: g++/hipcc at -j6 on node3 ROCm devkit, compile_cmd/compile_s/prebuild_s/jobs/staged binaries+objects recorded; node3-build.sh verify rc0; node2 full_compile authoritative",
            "graph phase: eager->replay bitwise equal, replay repeat bitwise, captured nodes <=4096 cap / 8192 hang guard, 0 host hooks launched on replay",
            "fresh full_compile admission_ready=true prevalidation receipt bound to driver sha256 + frozen PREREG sha256",
            "cold review before node2 FUNCTIONAL admission",
        ],
        "note": "lightweight receipt parsed back below; admission_ready=false until node2 BUILD-slot full_compile receipt",
        "elapsed_s": round(time.monotonic() - t_start, 4),
    }
    out_paths = []
    for d in (SCRATCH / "prevalidation", HERE):
        d.mkdir(parents=True, exist_ok=True)
        p = d / f"{script_sha}.json"
        p.write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n")
        out_paths.append(p)
    parsed = json.loads(pathlib.Path(out_paths[0]).read_text())
    rt_ok = (parsed.get("ok") is True and
             parsed.get("compile_mode") == "lightweight_node3_prevalidation" and
             parsed.get("admission_ready") is False and
             parsed.get("pass_class") == "FUNCTIONAL" and
             parsed.get("scripts", {}).get("tool", {}).get("sha256") == script_sha and
             parsed.get("prereg_sha256") == (sha256_file(PREREG) if PREREG.is_file() else None) and
             (parsed.get("scripts", {}).get("prereg", {}) or {}).get("sha256") ==
             (sha256_file(PREREG) if PREREG.is_file() else None) and
             (parsed.get("scripts", {}).get("parity_probe_cpp", {}) or {}).get("sha256") ==
             sha256_file(ROOT / perf_probe_rel) and
             (parsed.get("hipcc_compile_only") or {}).get("ok") is True and
             (parsed.get("hipcc_compile_only") or {}).get("probe_sha256") == sha256_file(PROBE_CU) and
             (parsed.get("sdk_fields") or {}).get("negctl_runtime_resolved_libhipblas", {}).get("ok") is True and
             (parsed.get("sdk_fields") or {}).get("source_prep_root_consistent") is True and
             (parsed.get("parallel_setup") or {}).get("ok") is True and
             isinstance((parsed.get("parallel_setup") or {}).get("setup_s"), (int, float)) and
             (parsed.get("parallel_setup") or {}).get("setup_s") > 0 and
             isinstance((parsed.get("parallel_setup") or {}).get("threads"), int) and
             (parsed.get("parallel_setup") or {}).get("threads") >= 1 and
             (not (parsed.get("prebuild") or {}).get("present") or
              ((parsed.get("prebuild") or {}).get("ok") is True and
               isinstance(parsed.get("compile_s"), (int, float)) and parsed.get("compile_s") > 0 and
               isinstance(parsed.get("prebuild_s"), (int, float)) and parsed.get("prebuild_s") > 0 and
               parsed.get("compile_jobs") == 6 and
               isinstance(parsed.get("compile_cmd"), str) and bool(parsed.get("compile_cmd")) and
               bool(parsed.get("staged_binaries")) and
               isinstance(parsed.get("staged_objects"), list))))
    if not rt_ok:
        ok_all = False
    print(f"PREVALIDATE {'OK' if ok_all else 'FAIL'} checks={len(checks)} "
          f"failed={sum(1 for c in checks if not c['ok'])} receipt={out_paths[0]} rt_ok={rt_ok}")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
