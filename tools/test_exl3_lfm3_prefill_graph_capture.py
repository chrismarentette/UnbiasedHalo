#!/usr/bin/env python3
"""Lightweight tests for tools/exl3_lfm3_prefill_graph_capture.py + frozen PREREG (card 1082f7; no compile/GPU)."""
import copy
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOL = os.path.join(ROOT, "tools", "exl3_lfm3_prefill_graph_capture.py")
PROBE = os.path.join(ROOT, "tools", "exl3_lfm3_prefill_graph_capture_probe.cu")
DRIVER = os.path.join(ROOT, "tools", "exl3_lfm3_prefill_graph_capture_prereg.py")
PHASE = os.path.join(ROOT, "tools", "exl3_lfm3_prefill_graph_capture_phase.py")
sys.path.insert(0, os.path.join(ROOT, "tools"))
import exl3_lfm3_realprefill as B  # noqa: E402
import exl3_lfm3_prefill_graph_capture as A  # noqa: E402


def good_receipt():
    M = 13
    return {
        "ok": True, "gate": A.EXPECTED_GATE,
        "mode": "FUNCTIONAL", "pass_class": "FUNCTIONAL", "throughput_claims": False,
        "model_config": {"model_type": "lfm3", "n_embd": 128, "q_dim": 128, "kv_dim": 128, "n_ff": 128,
                         "num_hidden_layers": 2},
        "fixed_prompt": {"text": A.FIXED_PROMPT_TEXT, "ids": list(A.FIXED_PROMPT_IDS),
                         "length": len(A.FIXED_PROMPT_IDS),
                         "sha256": A.sha256_text(json.dumps(A.FIXED_PROMPT_IDS))},
        "pack_sha256": "0" * 64, "selection_sha256": "0" * 64,
        "graph": {
            "ok": True, "mode": "FUNCTIONAL", "isolation_verified": True,
            "setup_s": 1.5, "threads": 8, "matrices": M, "elapsed_s": 0.25,
            "node_cap": A.NODE_CAP, "hang_guard_nodes": A.HANG_GUARD_NODES,
            "chunk_target": A.CHUNK_TARGET,
            "planned_nodes": (A.DEQUANT_NODES + A.GEMM_NODES) * M, "planned_chunks": 1,
            "captured_nodes": 3 * M, "capture_safe": True, "nodes_within_cap": True,
            "node_guard_ok": True, "graph_nodes_query_ok": True, "graph_instantiate_ok": True,
            "pointer_stability_verified": True, "scheduled_blobs_ok": True,
            "eager_vs_replay_bitwise": True, "replay_repeat_bitwise": True, "eager_repeat_bitwise": True,
            "replay_repeats": A.REPLAY_REPEATS,
            "capture_zone": {"host_ops_inside_capture": 0, "capture_ops_refused_all": True,
                             "capture_safe": True},
            "hooks": {"eager_dequant_calls": 2 * M, "eager_gemm_calls": 2 * M,
                      "capture_dequant_calls": M, "capture_gemm_calls": M,
                      "replay_dequant_calls": 0, "replay_gemm_calls": 0},
            "setup": {"threads": 8, "setup_s": 1.5, "host_pack_load_s": 0.5, "device_load_s": 0.5,
                      "scheduled_blobs_resolved": M, "scheduled_blob_bytes": 1000,
                      "scheduled_blob_max_bytes": 100, "prepare_zone_ok": True},
            "parity": {"matrices": M, "tokens": A.PROMPT_TOKENS, "max_rel": 0.0, "tolerance": 2e-2,
                       "finite": True, "repeat_bitwise": True, "eager_vs_replay_bitwise": True,
                       "replay_repeat_bitwise": True, "eager_repeat_bitwise": True,
                       "dequant_once": True, "dequant_calls_per_matrix_per_pass": 1,
                       "gemm_calls_per_matrix_per_pass": 1},
            "probe": {"ok": True, "rc": 0, "checks": 80, "failed": 0},
            "probe_negctls": {
                "ok": True,
                "runtime": [{"name": n, "ok": True} for n in A.RUNTIME_NEGCTLS],
                "planted": [{"name": n, "rc": 1, "ok": True} for n in A.PLANTED_NEGCTLS],
            },
        },
        "numeric_parity": {
            "ok": True, "executed": True, "pack_sha256": "0" * 64, "accept_mode": "token_parity",
            "token_parity": True, "logits_rel": 0.0, "logits_rel_tol": 1e-3,
            "finite_exl3": True, "finite_bf16": True, "repeat_bitwise": True,
            "matrices": M, "expected_matrices": M, "dequant_calls": M, "gemm_calls": M,
            "scheduled_rows": 4, "tokens_exl3": [1, 2, 3, 4, 5], "tokens_bf16": [1, 2, 3, 4, 5],
            "probe_negctls": {
                "ok": True,
                "runtime": [{"name": n, "ok": True} for n in B.RUNTIME_NEGCTLS],
                "planted": [{"name": n, "rc": 1, "ok": True} for n in B.PLANTED_NEGCTLS],
            },
        },
        "isolation_verified": True,
        "isolation": {
            "driver_owned": True, "phase_scope": "parity_planted_graph", "isolation_verified": True,
            "cleanup_verified": True, "hud_paused": True, "hud_restored": True,
            "enter_rc": 0, "status_rc": 0, "targets_clear": True, "hud_stop_rc": 0,
            "exit_rc": 0, "hud_start_rc": 0,
            "stopped_services": ["open-webui", "cookiegate.service"],
            "psi_max": 0.1, "window_ack": "GO-1082f7-test", "utc": "2026-12-31T18:00:00Z",
        },
        "switches": {"pass": True, "registered": 852, "ceiling": 852},
        "doc_citations": {"pass": True},
        "prevalidation": {"ok": True, "admission_ready": True, "compile_mode": "full_compile",
                          "script_sha256": "0" * 64,
                          "prereg_sha256": (A.sha256_file(A.PREREG) if A.PREREG.is_file() else "0" * 64)},
        "gpu_gate_receipt": {"exit_code": 0, "samples_n": 20, "psi_mem_avg10_max": 0.1,
                             "mem_available_min_gib": 50.0, "gpu_busy_pct": {"mean": 55.0},
                             "gpu_active_ratio": 0.9, "flags": []},
        "outer_gpu_gate_receipt": f"{A.EXPECTED_GATE}--driver-all.json",
        "outer_gpu_gate_receipt_role": A.OUTER_ROLE,
    }


class PrefillGraphCaptureTests(unittest.TestCase):
    def test_frozen_constants_and_prereg(self):
        self.assertEqual(A.FIXED_PROMPT_IDS, [597, 5205, 302, 3980, 355])
        self.assertEqual(A.PROMPT_TOKENS, 5)
        self.assertEqual(A.PARITY_TOKENS, 5)
        self.assertEqual(A.REPLAY_REPEATS, 8)
        self.assertEqual(A.NODE_CAP, 4096)
        self.assertEqual(A.HANG_GUARD_NODES, 8192)
        self.assertEqual(A.CHUNK_TARGET, 3072)
        self.assertEqual(A.DEQUANT_NODES, 3)
        self.assertEqual(A.GEMM_NODES, 1)
        self.assertEqual(A.LOGITS_REL_TOL, 1e-3)
        self.assertEqual(A.GEMM_REL_TOL, 2e-2)
        self.assertEqual(len(A.RUNTIME_NEGCTLS), 16)
        self.assertEqual(len(A.PLANTED_NEGCTLS), 6)
        self.assertIn("tools/exl3_lfm3_realprefill_perf_parity_probe.cpp", A.BASELINE_FILES)
        self.assertIn("exl3_lfm3_realprefill_perf_parity_probe.cpp",
                      pathlib.Path(PHASE).read_text())
        plan = A.dry_run_plan()
        self.assertEqual(plan["gate"], A.EXPECTED_GATE)
        self.assertTrue(plan["prereg"]["frozen_hashes_ok"], plan["prereg"]["errors"])
        for rel in A.BASELINE_FILES:
            self.assertEqual(len(plan["baseline_sha256"][rel] or ""), 64, rel)

    def test_probe_contains_named_negctls_and_design_markers(self):
        src = pathlib.Path(PROBE).read_text()
        for n in A.RUNTIME_NEGCTLS:
            self.assertIn(f'"{n}"', src, n)
        for n in A.PLANTED_NEGCTLS:
            self.assertIn(n, src, n)
        for marker in ("hipStreamBeginCapture", "hipStreamEndCapture", "hipGraphGetNodes",
                       "hipGraphInstantiateWithFlags", "hipGraphLaunch", "device_dequant_hook",
                       "hipblasGemmEx", "plan_exl3_graph_zone", "validate_exl3_captured_nodes",
                       "scheduled_blob_valid", "pointer_stability_ok", "std::thread",
                       "hardware_concurrency", "setup_s", "kHipGraphMaxNodes", "8192"):
            self.assertIn(marker, src, marker)

    def test_fixture_selection_deterministic(self):
        with tempfile.TemporaryDirectory() as td:
            pack = B.build_fixture_pack(pathlib.Path(td), seed=1234)
            s1 = A.select_pack(pack)
            s2 = A.select_pack(pack)
            self.assertEqual(s1["pack_sha256"], s2["pack_sha256"])
            self.assertEqual(s1["selection_manifest_sha256"], s2["selection_manifest_sha256"])
            self.assertEqual(s1["matrix_count"], 13)
            self.assertEqual(s1["prompt_tokens"], 5)
            self.assertEqual(s1["replay_repeats"], 8)
            self.assertIn("prompt 597 5205 302 3980 355", s1["selection_manifest"])
            self.assertIn("replay_repeats 8", s1["selection_manifest"])
            out = subprocess.run([sys.executable, TOOL, "--phase", "dry-run", "--pack", str(pack)],
                                 capture_output=True, text=True, check=True)
            dr = json.loads(out.stdout)
            self.assertTrue(dr["selection_probe"]["ok"])
            self.assertEqual(dr["selection_probe"]["matrix_count"], 13)

    def test_driver_dry_run(self):
        out = subprocess.run([sys.executable, DRIVER, "--dry-run"], capture_output=True, text=True, check=True)
        plan = json.loads(out.stdout)
        self.assertEqual(plan["gate"], A.EXPECTED_GATE)
        self.assertEqual(plan["stages"], ["build", "parity", "planted", "graph", "gate"])
        self.assertEqual(plan["pass_class"], "FUNCTIONAL")
        self.assertFalse(plan["throughput_claims"])
        self.assertEqual(plan["gpu_phases"], ["parity", "planted", "graph"])
        self.assertEqual(plan["isolation_boundary"]["scope"], "parity_planted_graph")
        self.assertEqual(plan["isolation_boundary"]["phases"], ["parity", "planted", "graph"])
        self.assertEqual(plan["isolation_boundary"]["env_marker"], "EXL3_PREFILL_GRAPH_ISOLATED=1")
        self.assertTrue(plan["prevalidation_receipt_flow"]["step1"].startswith("--prevalidate"))
        self.assertTrue(plan["prevalidation_receipt_flow"]["step2"].startswith("--stage all"))
        self.assertEqual(plan["outer_gpu_gate_receipt_role"], A.OUTER_ROLE)

    def test_validator_roundtrip_and_negctls(self):
        g = good_receipt()
        ok, errs = A.validate_gate_receipt_obj(g)
        self.assertTrue(ok, errs)
        np = copy.deepcopy(g)
        np["numeric_parity"].update(token_parity=False, accept_mode="logits_rel", logits_rel=1e-3)
        self.assertTrue(A.validate_gate_receipt_obj(np)[0])
        lr0 = copy.deepcopy(g)
        lr0["numeric_parity"].update(token_parity=False, accept_mode="logits_rel", logits_rel=0.0)
        self.assertTrue(A.validate_gate_receipt_obj(lr0)[0])
        muts = [
            lambda d: d.update(ok=False),
            lambda d: d.update(gate="wrong"),
            lambda d: d.update(mode="MEASURE"),
            lambda d: d.update(pass_class="MEASURE"),
            lambda d: d.update(throughput_claims=True),
            lambda d: d["graph"].update(mode="MEASURE"),
            lambda d: d["graph"].update(ok=False),
            lambda d: d["graph"].update(isolation_verified=False),
            lambda d: d["graph"].update(matrices=0),
            lambda d: d["graph"].update(setup_s=0.0),
            lambda d: d["graph"].update(threads=0),
            lambda d: d["graph"].update(elapsed_s=-1.0),
            lambda d: d["graph"].update(node_cap=8192),
            lambda d: d["graph"].update(hang_guard_nodes=4096),
            lambda d: d["graph"].update(chunk_target=4096),
            lambda d: d["graph"].update(planned_nodes=1),
            lambda d: d["graph"].update(planned_chunks=0),
            lambda d: d["graph"].update(captured_nodes=0),
            lambda d: d["graph"].update(captured_nodes=A.NODE_CAP + 1),
            lambda d: d["graph"].update(capture_safe=False),
            lambda d: d["graph"].update(nodes_within_cap=False),
            lambda d: d["graph"].update(node_guard_ok=False),
            lambda d: d["graph"].update(graph_nodes_query_ok=False),
            lambda d: d["graph"].update(graph_instantiate_ok=False),
            lambda d: d["graph"].update(pointer_stability_verified=False),
            lambda d: d["graph"].update(scheduled_blobs_ok=False),
            lambda d: d["graph"].update(eager_vs_replay_bitwise=False),
            lambda d: d["graph"].update(replay_repeat_bitwise=False),
            lambda d: d["graph"].update(eager_repeat_bitwise=False),
            lambda d: d["graph"].update(replay_repeats=7),
            lambda d: d["graph"].update(capture_zone={"host_ops_inside_capture": 1,
                                                       "capture_ops_refused_all": True,
                                                       "capture_safe": True}),
            lambda d: d["graph"].update(capture_zone={"host_ops_inside_capture": 0,
                                                       "capture_ops_refused_all": False,
                                                       "capture_safe": True}),
            lambda d: d["graph"].pop("capture_zone"),
            lambda d: d["graph"]["hooks"].update(eager_dequant_calls=1),
            lambda d: d["graph"]["hooks"].update(eager_gemm_calls=1),
            lambda d: d["graph"]["hooks"].update(capture_dequant_calls=1),
            lambda d: d["graph"]["hooks"].update(capture_gemm_calls=1),
            lambda d: d["graph"]["hooks"].update(replay_dequant_calls=1),
            lambda d: d["graph"]["hooks"].update(replay_gemm_calls=1),
            lambda d: d["graph"].pop("hooks"),
            lambda d: d["graph"]["setup"].update(scheduled_blobs_resolved=1),
            lambda d: d["graph"]["setup"].update(scheduled_blob_bytes=0),
            lambda d: d["graph"]["setup"].update(scheduled_blob_max_bytes=0),
            lambda d: d["graph"]["setup"].update(prepare_zone_ok=False),
            lambda d: d["graph"]["setup"].update(host_pack_load_s=0.0),
            lambda d: d["graph"]["setup"].update(device_load_s=0.0),
            lambda d: d["graph"].pop("setup"),
            lambda d: d["graph"]["parity"].update(max_rel=0.03),
            lambda d: d["graph"]["parity"].update(max_rel=float("inf")),
            lambda d: d["graph"]["parity"].update(tolerance=1e-3),
            lambda d: d["graph"]["parity"].update(finite=False),
            lambda d: d["graph"]["parity"].update(repeat_bitwise=False),
            lambda d: d["graph"]["parity"].update(eager_vs_replay_bitwise=False),
            lambda d: d["graph"]["parity"].update(replay_repeat_bitwise=False),
            lambda d: d["graph"]["parity"].update(eager_repeat_bitwise=False),
            lambda d: d["graph"]["parity"].update(dequant_once=False),
            lambda d: d["graph"]["parity"].update(dequant_calls_per_matrix_per_pass=2),
            lambda d: d["graph"]["parity"].update(gemm_calls_per_matrix_per_pass=2),
            lambda d: d["graph"]["parity"].update(tokens=8),
            lambda d: d["graph"].pop("parity"),
            lambda d: d["graph"]["probe"].update(rc=1),
            lambda d: d["graph"]["probe"].update(failed=1),
            lambda d: d["graph"]["probe_negctls"].update(ok=False),
            lambda d: d["graph"]["probe_negctls"].update(runtime=[]),
            lambda d: d["graph"]["probe_negctls"].update(planted=[]),
            lambda d: d["graph"]["probe_negctls"]["planted"][0].update(rc=0),
            lambda d: d["graph"]["probe_negctls"]["runtime"][0].update(name="bogus_name"),
            lambda d: d["graph"]["probe_negctls"]["planted"][0].update(name="bogus_planted"),
            lambda d: d["numeric_parity"].update(token_parity=False, accept_mode="logits_rel", logits_rel=0.002),
            lambda d: d["numeric_parity"].update(token_parity=False, accept_mode="token_parity", logits_rel=1e-4),
            lambda d: d["numeric_parity"].update(repeat_bitwise=False),
            lambda d: d["numeric_parity"].update(dequant_calls=2),
            lambda d: d["numeric_parity"].update(pack_sha256="1" * 64),
            lambda d: d["numeric_parity"]["probe_negctls"]["runtime"][0].update(name="bogus_name"),
            lambda d: d["numeric_parity"]["probe_negctls"]["planted"][0].update(rc=0),
            lambda d: d.update(isolation_verified=False),
            lambda d: d.pop("isolation"),
            lambda d: d["isolation"].update(phase_scope="graph_only"),
            lambda d: d["isolation"].update(cleanup_verified=False),
            lambda d: d["isolation"].update(psi_max=6.0),
            lambda d: d["isolation"].update(window_ack=""),
            lambda d: d.update(outer_gpu_gate_receipt=f"{A.EXPECTED_GATE}--wrong.json"),
            lambda d: d.update(outer_gpu_gate_receipt_role="floor_gated"),
            lambda d: d.update(pack_sha256="bad"),
            lambda d: d["fixed_prompt"].update(ids=[1, 2, 3]),
            lambda d: d["fixed_prompt"].update(sha256="0" * 64),
            lambda d: d["gpu_gate_receipt"].update(exit_code=1),
            lambda d: d["gpu_gate_receipt"].update(samples_n=0),
            lambda d: d["gpu_gate_receipt"].update(psi_mem_avg10_max=6.0),
            lambda d: d["gpu_gate_receipt"].update(mem_available_min_gib=1.0),
            lambda d: d["switches"].update(registered=853),
            lambda d: d["doc_citations"].update({"pass": False}),
            lambda d: d["prevalidation"].update(admission_ready=False),
            lambda d: d["prevalidation"].update(compile_mode="lightweight_node3_prevalidation"),
            lambda d: d["prevalidation"].pop("prereg_sha256"),
            lambda d: d["prevalidation"].update(prereg_sha256="0" * 64),
            lambda d: d["graph"]["parity"].update(max_rel=float("nan")),
            lambda d: d["graph"]["parity"].update(max_rel=None),
        ]
        for i, mut in enumerate(muts):
            d = copy.deepcopy(g)
            mut(d)
            ok, errs = A.validate_gate_receipt_obj(d)
            self.assertFalse(ok, f"mutation {i} unexpectedly accepted")

    def test_validate_probe_obj_roundtrip(self):
        M = 13
        raw = {
            "kind": "exl3_lfm3_prefill_graph_capture_probe", "ok": True, "checks": 80, "failed": 0, "error": "",
            "selection": {"prompt_tokens": A.PROMPT_TOKENS, "parity_tokens": A.PARITY_TOKENS,
                          "replay_repeats": A.REPLAY_REPEATS, "matrices": M},
            "prompt": {"ids": list(A.FIXED_PROMPT_IDS)},
            "setup_s": 1.0, "threads": 8,
            "setup": {"threads": 8, "setup_s": 1.0, "host_pack_load_s": 0.4, "device_load_s": 0.4,
                      "scheduled_blobs_resolved": M, "scheduled_blob_bytes": 1000,
                      "scheduled_blob_max_bytes": 100, "prepare_zone_ok": True},
            "graph": {
                "ok": True, "capture_safe": True, "node_cap": A.NODE_CAP,
                "hang_guard_nodes": A.HANG_GUARD_NODES, "chunk_target": A.CHUNK_TARGET,
                "planned_nodes": (A.DEQUANT_NODES + A.GEMM_NODES) * M, "planned_chunks": 1,
                "captured_nodes": 3 * M, "nodes_within_cap": True, "node_guard_ok": True,
                "graph_nodes_query_ok": True, "graph_instantiate_ok": True,
                "pointer_stability_verified": True, "scheduled_blobs_ok": True,
                "eager_vs_replay_bitwise": True, "replay_repeat_bitwise": True,
                "eager_repeat_bitwise": True, "replay_repeats": A.REPLAY_REPEATS, "elapsed_s": 0.2,
                "capture_zone": {"host_ops_inside_capture": 0, "capture_ops_refused_all": True,
                                 "capture_safe": True},
                "hooks": {"eager_dequant_calls": 2 * M, "eager_gemm_calls": 2 * M,
                          "capture_dequant_calls": M, "capture_gemm_calls": M,
                          "replay_dequant_calls": 0, "replay_gemm_calls": 0},
            },
            "parity": {"matrices": M, "tokens": A.PROMPT_TOKENS, "max_rel": 0.0, "tolerance": 2e-2,
                       "finite": True, "repeat_bitwise": True, "eager_vs_replay_bitwise": True,
                       "replay_repeat_bitwise": True, "eager_repeat_bitwise": True,
                       "dequant_once": True, "dequant_calls_per_matrix_per_pass": 1,
                       "gemm_calls_per_matrix_per_pass": 1},
            "negctls": {"ok": True, "cases": [{"name": n, "ok": True} for n in A.RUNTIME_NEGCTLS]},
        }
        ok, errs = A.validate_probe_obj(raw)
        self.assertTrue(ok, errs)
        bad_muts = [
            lambda d: d.update(ok=False),
            lambda d: d.update(kind="wrong"),
            lambda d: d["selection"].update(matrices=0),
            lambda d: d["selection"].update(replay_repeats=1),
            lambda d: d["prompt"].update(ids=[1, 2, 3]),
            lambda d: d.update(setup_s=0.0),
            lambda d: d.update(threads=0),
            lambda d: d["setup"].update(host_pack_load_s=0.0),
            lambda d: d["setup"].update(device_load_s=0.0),
            lambda d: d["setup"].update(scheduled_blobs_resolved=1),
            lambda d: d["setup"].update(scheduled_blob_bytes=0),
            lambda d: d["setup"].update(prepare_zone_ok=False),
            lambda d: d["graph"].update(ok=False),
            lambda d: d["graph"].update(capture_safe=False),
            lambda d: d["graph"].update(node_cap=8192),
            lambda d: d["graph"].update(hang_guard_nodes=4096),
            lambda d: d["graph"].update(chunk_target=4096),
            lambda d: d["graph"].update(planned_nodes=1),
            lambda d: d["graph"].update(planned_chunks=0),
            lambda d: d["graph"].update(captured_nodes=A.NODE_CAP + 1),
            lambda d: d["graph"].update(captured_nodes=0),
            lambda d: d["graph"].update(nodes_within_cap=False),
            lambda d: d["graph"].update(node_guard_ok=False),
            lambda d: d["graph"].update(graph_nodes_query_ok=False),
            lambda d: d["graph"].update(graph_instantiate_ok=False),
            lambda d: d["graph"].update(pointer_stability_verified=False),
            lambda d: d["graph"].update(scheduled_blobs_ok=False),
            lambda d: d["graph"].update(eager_vs_replay_bitwise=False),
            lambda d: d["graph"].update(replay_repeat_bitwise=False),
            lambda d: d["graph"].update(eager_repeat_bitwise=False),
            lambda d: d["graph"].update(replay_repeats=7),
            lambda d: d["graph"].update(elapsed_s=-1.0),
            lambda d: d["graph"]["capture_zone"].update(host_ops_inside_capture=1),
            lambda d: d["graph"]["capture_zone"].update(capture_ops_refused_all=False),
            lambda d: d["graph"]["hooks"].update(eager_dequant_calls=1),
            lambda d: d["graph"]["hooks"].update(capture_dequant_calls=1),
            lambda d: d["graph"]["hooks"].update(replay_dequant_calls=1),
            lambda d: d["graph"]["hooks"].update(replay_gemm_calls=1),
            lambda d: d["parity"].update(max_rel=0.03),
            lambda d: d["parity"].update(max_rel=float("inf")),
            lambda d: d["parity"].update(tolerance=1e-3),
            lambda d: d["parity"].update(finite=False),
            lambda d: d["parity"].update(repeat_bitwise=False),
            lambda d: d["parity"].update(eager_vs_replay_bitwise=False),
            lambda d: d["parity"].update(replay_repeat_bitwise=False),
            lambda d: d["parity"].update(eager_repeat_bitwise=False),
            lambda d: d["parity"].update(dequant_once=False),
            lambda d: d["parity"].update(tokens=8),
            lambda d: d["negctls"].update(ok=False),
            lambda d: d["negctls"].update(cases=[]),
            lambda d: d["negctls"]["cases"][0].update(ok=False),
            lambda d: d["negctls"]["cases"][0].update(name="bogus"),
        ]
        for i, mut in enumerate(bad_muts):
            d = copy.deepcopy(raw)
            mut(d)
            self.assertFalse(A.validate_probe_obj(d)[0], f"probe mutation {i} unexpectedly accepted")

    def test_prevalidate_fresh_gate_out_not_circular(self):
        """PREREG §6 Step 1: --prevalidate on a FRESH --gate-out must not hit the gate receipt check."""
        import exl3_lfm3_prefill_graph_capture_prereg as P
        with tempfile.TemporaryDirectory() as td:
            fresh = pathlib.Path(td) / "fresh_gate_out"
            work = pathlib.Path(td) / "work"
            orig = (P.host_is_node2, P.read_psi, P.read_mem, P.run_prevalidate, sys.argv)
            called = {}

            def fake_prevalidate(root, workp, gate_out, pack, aborter, window_ack):
                called["gate_out"] = str(gate_out)
                called["window_ack"] = window_ack
                called["work"] = str(workp)
                p = pathlib.Path(gate_out) / "prevalidation_receipt.json"
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(json.dumps({"ok": True, "compile_mode": "full_compile"}) + "\n")
                return str(p)

            try:
                P.host_is_node2 = lambda: True
                P.read_psi = lambda: 0.0
                P.read_mem = lambda: 50.0
                P.run_prevalidate = fake_prevalidate
                sys.argv = ["prereg.py", "--prevalidate", "--window-ack", "GO-test",
                            "--gate-out", str(fresh), "--work", str(work)]
                rc = P.main()
                self.assertEqual(rc, 0, "fresh-dir --prevalidate must not refuse on missing receipt")
                self.assertEqual(called.get("gate_out"), str(fresh.resolve()))
                self.assertEqual(called.get("window_ack"), "GO-test")
                self.assertTrue((fresh / "prevalidation_receipt.json").is_file())

                # Fail-closed retained for --stage all (non-prevalidate) when receipt is missing.
                called.clear()
                fresh2 = pathlib.Path(td) / "fresh_gate_out_2"
                sys.argv = ["prereg.py", "--stage", "all", "--window-ack", "GO-test",
                            "--gate-out", str(fresh2), "--work", str(work)]
                rc2 = P.main()
                self.assertEqual(rc2, 2)
                self.assertFalse(called)
                self.assertFalse((fresh2 / "prevalidation_receipt.json").exists())
            finally:
                (P.host_is_node2, P.read_psi, P.read_mem, P.run_prevalidate, sys.argv) = orig


if __name__ == "__main__":
    unittest.main()
