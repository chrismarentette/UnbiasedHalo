#!/usr/bin/env python3
"""Lightweight tests for tools/exl3_lfm3_graph_replay_cached_decode_perf_r3.py + frozen PREREG (card 340399; no GPU)."""
import copy
import json
import os
import pathlib
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOL = os.path.join(ROOT, "tools", "exl3_lfm3_graph_replay_cached_decode_perf_r3.py")
PROBE = os.path.join(ROOT, "tools", "exl3_lfm3_graph_replay_cached_decode_perf_r3_probe.cu")
DRIVER = os.path.join(ROOT, "tools", "exl3_lfm3_graph_replay_cached_decode_perf_r3_prereg.py")
PHASE = os.path.join(ROOT, "tools", "exl3_lfm3_graph_replay_cached_decode_perf_r3_phase.py")
PREREG = os.path.join(ROOT, "docs", "EXL3_LFM3_GRAPH_REPLAY_CACHED_DECODE_PERF_R3_PREREG.md")
sys.path.insert(0, os.path.join(ROOT, "tools"))
import exl3_lfm3_realprefill as B  # noqa: E402
import exl3_lfm3_graph_replay_cached_decode_perf_r3 as A  # noqa: E402
import exl3_lfm3_graph_replay_cached_decode_perf_r3_prevalidate as P  # noqa: E402
import exl3_lfm3_graph_replay_cached_decode_perf_r3_phase as PH  # noqa: E402
import exl3_lfm3_graph_replay_cached_decode_perf_r3_prereg as DR  # noqa: E402

ASSEMBLER_NEGCTL_CASES = 24


def cached_block(M, tokens):
    cs, cgs = 0.8, 0.72
    ct, cgt = tokens / cs, tokens / cgs
    return {
        "ok": True, "materialize_dequant_calls": M, "cache_materialize_ok": True,
        "cache_bytes_total": M * 4096, "eager_vs_cached_bitwise": True,
        "cache_repeat_bitwise": True, "cached_eager_repeat_bitwise": True,
        "cached_max_rel": 0.0, "cached_finite": True,
        "node_cap": A.NODE_CAP, "hang_guard_nodes": A.HANG_GUARD_NODES,
        "chunk_target": A.CHUNK_TARGET, "graph_steps": A.GRAPH_STEPS,
        "planned_nodes": A.GRAPH_STEPS * A.GEMM_NODES * M,
        "planned_chunks": 1, "captured_nodes": A.GRAPH_STEPS * M,
        "nodes_within_cap": True, "node_guard_ok": True,
        "graph_nodes_query_ok": True, "graph_instantiate_ok": True,
        "pointer_stability_verified": True, "capture_safe": True,
        "replay_repeats": A.REPLAY_REPEATS,
        "cached_graph_vs_cached_bitwise": True, "cached_replay_repeat_bitwise": True,
        "cached_replay_finite": True, "cached_replay_max_rel": 0.0, "elapsed_s": 0.15,
        "hooks": {"materialize_dequant_calls": M, "cached_eager_dequant_calls": 0,
                  "cached_eager_gemm_calls": 2 * A.GRAPH_STEPS * M, "capture_dequant_calls": 0,
                  "capture_gemm_calls": A.GRAPH_STEPS * M, "replay_dequant_calls": 0,
                  "replay_gemm_calls": 0},
        "measure": {"cached_s": cs, "cached_graph_replay_s": cgs,
                    "cached_tok_s": ct, "cached_graph_replay_tok_s": cgt,
                    "cached_speedup": cgt / ct, "min_speedup": A.MIN_SPEEDUP,
                    "cached_speedup_ok": True, "cache_vs_eager": ct / (tokens / 1.0),
                    "cache_not_slower_ok": True, "cached_throughput_ok": True,
                    "cached_dequant_calls": 0, "cached_gemm_calls": M * A.DECODE_STEPS,
                    "cached_graph_replay_dequant_calls": 0,
                    "cached_graph_replay_gemm_calls": 0},
    }


def good_receipt():
    M = 13
    tokens = A.DECODE_TOKENS * A.DECODE_STEPS
    eager_s, graph_s = 1.0, 0.9
    eager_tok = tokens / eager_s
    graph_tok = tokens / graph_s
    return {
        "ok": True, "gate": A.EXPECTED_GATE,
        "mode": "MEASURE", "pass_class": "MEASURE", "throughput_claims": True,
        "model_config": {"model_type": "lfm3", "n_embd": 128, "q_dim": 128, "kv_dim": 128, "n_ff": 128,
                         "num_hidden_layers": 2},
        "fixed_prompt": {"text": A.FIXED_PROMPT_TEXT, "ids": list(A.FIXED_PROMPT_IDS),
                         "length": len(A.FIXED_PROMPT_IDS),
                         "sha256": A.sha256_text(json.dumps(A.FIXED_PROMPT_IDS))},
        "perf_prompt": {
            "text": A.FIXED_PROMPT_TEXT, "ids": list(A.DECODE_PROMPT_IDS),
            "ids_sha256": A.DECODE_PROMPT_SHA256,
            "decode_tokens": A.DECODE_TOKENS, "decode_steps": A.DECODE_STEPS,
            "graph_steps": A.GRAPH_STEPS, "replay_repeats": A.REPLAY_REPEATS,
            "prompt_sha256": A.DECODE_PROMPT_SHA256, "prompt_len": len(A.DECODE_PROMPT_IDS),
        },
        "pack_sha256": "0" * 64, "selection_sha256": "0" * 64,
        "prereg_sha256": A.sha256_file(A.PREREG) if A.PREREG.is_file() else "0" * 64,
        "graph": {
            "ok": True, "mode": "MEASURE", "isolation_verified": True,
            "setup_s": 1.5, "threads": 8, "matrices": M, "elapsed_s": 0.25,
            "node_cap": A.NODE_CAP, "hang_guard_nodes": A.HANG_GUARD_NODES,
            "chunk_target": A.CHUNK_TARGET, "graph_steps": A.GRAPH_STEPS,
            "planned_nodes": A.GRAPH_STEPS * (A.DEQUANT_NODES + A.GEMM_NODES) * M, "planned_chunks": 1,
            "captured_nodes": 3 * A.GRAPH_STEPS * M, "capture_safe": True, "nodes_within_cap": True,
            "node_guard_ok": True, "graph_nodes_query_ok": True, "graph_instantiate_ok": True,
            "pointer_stability_verified": True, "scheduled_blobs_ok": True,
            "eager_vs_replay_bitwise": True, "replay_repeat_bitwise": True, "eager_repeat_bitwise": True,
            "replay_repeats": A.REPLAY_REPEATS,
            "capture_zone": {"host_ops_inside_capture": 0, "capture_ops_refused_all": True,
                             "capture_safe": True},
            "hooks": {"eager_dequant_calls": 2 * A.GRAPH_STEPS * M,
                      "eager_gemm_calls": 2 * A.GRAPH_STEPS * M,
                      "capture_dequant_calls": A.GRAPH_STEPS * M,
                      "capture_gemm_calls": A.GRAPH_STEPS * M,
                      "replay_dequant_calls": 0, "replay_gemm_calls": 0},
            "setup": {"threads": 8, "setup_s": 1.5, "host_pack_load_s": 0.5, "device_load_s": 0.5,
                      "scheduled_blobs_resolved": M, "scheduled_blob_bytes": 1000,
                      "scheduled_blob_max_bytes": 100, "prepare_zone_ok": True},
            "parity": {"matrices": M, "tokens": A.DECODE_TOKENS, "steps": A.GRAPH_STEPS,
                       "max_rel": 0.0, "tolerance": 2e-2,
                       "finite": True, "repeat_bitwise": True, "eager_vs_replay_bitwise": True,
                       "replay_repeat_bitwise": True, "eager_repeat_bitwise": True,
                       "dequant_once": True, "dequant_calls_per_matrix_per_pass": 1,
                       "gemm_calls_per_matrix_per_pass": 1},
            "probe": {"ok": True, "rc": 0, "checks": 90, "failed": 0},
            "probe_negctls": {
                "ok": True,
                "runtime": [{"name": n, "ok": True} for n in A.RUNTIME_NEGCTLS],
                "planted": [{"name": n, "rc": 1, "ok": True} for n in A.PLANTED_NEGCTLS],
            },
        },
        "cached": cached_block(M, tokens),
        "measure": {
            "decode_tokens": A.DECODE_TOKENS, "decode_steps": A.DECODE_STEPS,
            "graph_steps": A.GRAPH_STEPS, "tokens": tokens,
            "eager_s": eager_s, "graph_replay_s": graph_s,
            "eager_tok_s": eager_tok, "graph_replay_tok_s": graph_tok,
            "speedup": graph_tok / eager_tok, "min_speedup": A.MIN_SPEEDUP,
            "speedup_ok": True, "throughput_ok": True,
            "eager_dequant_calls": M * A.DECODE_STEPS,
            "eager_gemm_calls": M * A.DECODE_STEPS,
            "graph_replay_dequant_calls": 0, "graph_replay_gemm_calls": 0,
        },
        "numeric_parity": {
            "ok": True, "executed": True, "pack_sha256": "0" * 64, "accept_mode": "token_parity",
            "token_parity": True, "logits_rel": 0.0, "logits_rel_tol": 1e-3,
            "finite_exl3": True, "finite_bf16": True, "repeat_bitwise": True,
            "matrices": M, "expected_matrices": M, "dequant_calls": M, "gemm_calls": M,
            "scheduled_rows": 4, "tokens_exl3": [1, 2, 3, 4, 5], "tokens_bf16": [1, 2, 3, 4, 5],
            "setup_s": 1.0, "threads": 8,
            "probe_negctls": {
                "ok": True,
                "runtime": [{"name": n, "ok": True} for n in B.RUNTIME_NEGCTLS],
                "planted": [{"name": n, "rc": 1, "ok": True} for n in B.PLANTED_NEGCTLS],
            },
        },
        "isolation_verified": True,
        "isolation": {
            "driver_owned": True, "phase_scope": "parity_planted_measure",
            "covered_phases": ["parity", "planted", "measure"], "isolation_verified": True,
            "cleanup_verified": True, "hud_paused": True, "hud_restored": True,
            "enter_rc": 0, "status_rc": 0, "targets_clear": True, "hud_stop_rc": 0,
            "exit_rc": 0, "hud_start_rc": 0,
            "stopped_services": ["open-webui", "cookiegate.service"],
            "psi_max": 0.1, "window_ack": "GO-340399-test", "utc": "2026-12-31T18:00:00Z",
        },
        "switches": {"pass": True, "registered": 852, "ceiling": 852},
        "doc_citations": {"pass": True},
        "prevalidation": {"ok": True, "admission_ready": True, "compile_mode": "full_compile",
                          "script_sha256": "0" * 64,
                          "prereg_sha256": A.sha256_file(A.PREREG) if A.PREREG.is_file() else "0" * 64},
        "gpu_gate_receipt": {"exit_code": 0, "samples_n": 20, "psi_mem_avg10_max": 0.1,
                             "mem_available_min_gib": 50.0, "gpu_busy_pct": {"mean": 55.0},
                             "gpu_active_ratio": 0.9, "flags": []},
        "outer_gpu_gate_receipt": f"{A.EXPECTED_GATE}--driver-all.json",
        "outer_gpu_gate_receipt_role": A.OUTER_ROLE,
        "driver_self_check": {"ok": True, "errors": []},
    }


def _probe_raw(M=13):
    tokens = A.DECODE_TOKENS * A.DECODE_STEPS
    return {
        "kind": "exl3_lfm3_graph_replay_cached_decode_perf_r3_probe", "ok": True, "checks": 90,
        "failed": 0, "error": "",
        "selection": {"decode_tokens": A.DECODE_TOKENS, "decode_steps": A.DECODE_STEPS,
                      "graph_steps": A.GRAPH_STEPS, "replay_repeats": A.REPLAY_REPEATS, "matrices": M},
        "prompt": {"ids": list(A.DECODE_PROMPT_IDS)},
        "setup_s": 1.0, "threads": 8,
        "setup": {"threads": 8, "setup_s": 1.0, "host_pack_load_s": 0.4, "device_load_s": 0.4,
                  "scheduled_blobs_resolved": M, "scheduled_blob_bytes": 1000,
                  "scheduled_blob_max_bytes": 100, "prepare_zone_ok": True},
        "graph": {
            "ok": True, "capture_safe": True, "node_cap": A.NODE_CAP,
            "hang_guard_nodes": A.HANG_GUARD_NODES, "chunk_target": A.CHUNK_TARGET,
            "graph_steps": A.GRAPH_STEPS,
            "planned_nodes": A.GRAPH_STEPS * (A.DEQUANT_NODES + A.GEMM_NODES) * M, "planned_chunks": 1,
            "captured_nodes": 3 * A.GRAPH_STEPS * M, "nodes_within_cap": True, "node_guard_ok": True,
            "graph_nodes_query_ok": True, "graph_instantiate_ok": True,
            "pointer_stability_verified": True, "scheduled_blobs_ok": True,
            "eager_vs_replay_bitwise": True, "replay_repeat_bitwise": True,
            "eager_repeat_bitwise": True, "replay_repeats": A.REPLAY_REPEATS, "elapsed_s": 0.2,
            "capture_zone": {"host_ops_inside_capture": 0, "capture_ops_refused_all": True,
                             "capture_safe": True},
            "hooks": {"eager_dequant_calls": 2 * A.GRAPH_STEPS * M,
                      "eager_gemm_calls": 2 * A.GRAPH_STEPS * M,
                      "capture_dequant_calls": A.GRAPH_STEPS * M,
                      "capture_gemm_calls": A.GRAPH_STEPS * M,
                      "replay_dequant_calls": 0, "replay_gemm_calls": 0},
        },
        "parity": {"matrices": M, "tokens": A.DECODE_TOKENS, "steps": A.GRAPH_STEPS,
                   "max_rel": 0.0, "tolerance": 2e-2,
                   "finite": True, "repeat_bitwise": True, "eager_vs_replay_bitwise": True,
                   "replay_repeat_bitwise": True, "eager_repeat_bitwise": True,
                   "dequant_once": True, "dequant_calls_per_matrix_per_pass": 1,
                   "gemm_calls_per_matrix_per_pass": 1},
        "cached": cached_block(M, tokens),
        "measure": {"decode_tokens": A.DECODE_TOKENS, "decode_steps": A.DECODE_STEPS,
                    "graph_steps": A.GRAPH_STEPS, "tokens": tokens,
                    "eager_s": 1.0, "graph_replay_s": 0.9,
                    "eager_tok_s": tokens / 1.0, "graph_replay_tok_s": tokens / 0.9,
                    "speedup": (tokens / 0.9) / (tokens / 1.0),
                    "min_speedup": A.MIN_SPEEDUP, "speedup_ok": True, "throughput_ok": True,
                    "eager_dequant_calls": M * A.DECODE_STEPS,
                    "eager_gemm_calls": M * A.DECODE_STEPS,
                    "graph_replay_dequant_calls": 0, "graph_replay_gemm_calls": 0},
        "negctls": {"ok": True,
                    "cases": [{"name": n, "ok": True} for n in A.RUNTIME_NEGCTLS]},
    }


def _synthetic_inputs():
    """Synthetic gate_out phase JSON objects that assemble into a valid frozen gate receipt."""
    M = 13
    pack_sha, sel_sha = "0" * 64, "1" * 64
    prereg_sha = A.sha256_file(A.PREREG)
    model_config = {"model_type": "lfm3", "n_embd": 128, "q_dim": 128, "kv_dim": 128,
                    "n_ff": 128, "num_hidden_layers": 2}
    fixed_prompt = {"text": A.FIXED_PROMPT_TEXT, "ids": list(A.FIXED_PROMPT_IDS),
                    "length": len(A.FIXED_PROMPT_IDS),
                    "sha256": A.sha256_text(json.dumps(A.FIXED_PROMPT_IDS))}
    perf_prompt = {"text": A.FIXED_PROMPT_TEXT, "ids": list(A.DECODE_PROMPT_IDS),
                   "ids_sha256": A.DECODE_PROMPT_SHA256,
                   "decode_tokens": A.DECODE_TOKENS, "decode_steps": A.DECODE_STEPS,
                   "graph_steps": A.GRAPH_STEPS, "replay_repeats": A.REPLAY_REPEATS,
                   "prompt_sha256": A.DECODE_PROMPT_SHA256, "prompt_len": len(A.DECODE_PROMPT_IDS)}
    prefill = {
        "ok": True, "executed": True, "pack_sha256": pack_sha,
        "accept_mode": "token_parity", "token_parity": True, "logits_rel": 0.0,
        "logits_rel_tol": 1e-3, "finite_exl3": True, "finite_bf16": True,
        "repeat_bitwise": True, "matrices": M, "expected_matrices": M,
        "dequant_calls": M, "gemm_calls": M, "scheduled_rows": 4,
        "tokens_exl3": [1, 2, 3, 4, 5], "tokens_bf16": [1, 2, 3, 4, 5],
        "probe_negctls": {
            "ok": True,
            "runtime": [{"name": n, "ok": True} for n in B.RUNTIME_NEGCTLS],
        },
    }
    par = {
        "ok": True, "pack_sha256": pack_sha, "model_config": model_config,
        "fixed_prompt": fixed_prompt, "setup_s": 1.0, "threads": 8, "prefill": prefill,
        "parallel_setup": {"setup_s": 1.0, "threads": 8, "ok": True},
    }
    meas = {
        "ok": True, "probe_rc": 0, "pack_sha256": pack_sha, "selection_sha256": sel_sha,
        "model_config": model_config, "fixed_prompt": fixed_prompt, "perf_prompt": perf_prompt,
        "selection": {"decode_tokens": A.DECODE_TOKENS, "decode_steps": A.DECODE_STEPS,
                      "graph_steps": A.GRAPH_STEPS, "replay_repeats": A.REPLAY_REPEATS,
                      "matrices": M},
        "setup_s": 1.0, "threads": 8, "probe": _probe_raw(M),
    }
    pl = {
        "ok": True,
        "planted": [{"name": n, "rc": 1, "ok": True} for n in A.PLANTED_NEGCTLS],
        "parity_planted": [{"name": n, "rc": 1, "ok": True} for n in B.PLANTED_NEGCTLS],
    }
    iso = {
        "driver_owned": True, "phase_scope": "parity_planted_measure",
        "covered_phases": ["parity", "planted", "measure"], "isolation_verified": True,
        "cleanup_verified": True, "hud_paused": True, "hud_restored": True,
        "enter_rc": 0, "status_rc": 0, "targets_clear": True, "hud_stop_rc": 0,
        "exit_rc": 0, "hud_start_rc": 0,
        "stopped_services": ["open-webui", "cookiegate.service"],
        "psi_max": 0.1, "window_ack": "GO-340399-test", "utc": "2026-12-31T18:00:00Z",
    }
    pv = {"ok": True, "admission_ready": True, "compile_mode": "full_compile",
          "script_sha256": "0" * 64, "prereg_sha256": prereg_sha}
    gg = {"exit_code": 0, "samples_n": 20, "psi_mem_avg10_max": 0.1,
          "mem_available_min_gib": 50.0, "gpu_busy_pct": {"mean": 55.0},
          "gpu_active_ratio": 0.9, "flags": []}
    return {"par": par, "meas": meas, "pl": pl, "iso": iso, "pv": pv, "gg": gg}


def _write_synthetic_gate_out(td, inputs):
    td = pathlib.Path(td)
    td.mkdir(parents=True, exist_ok=True)
    (td / "parity_phase.json").write_text(json.dumps(inputs["par"], indent=1, sort_keys=True))
    (td / "exl3_lfm3_graph_replay_cached_decode_perf_r3_measure.json").write_text(
        json.dumps(inputs["meas"], indent=1, sort_keys=True))
    (td / "planted_phase.json").write_text(json.dumps(inputs["pl"], indent=1, sort_keys=True))
    (td / "isolation.json").write_text(json.dumps(inputs["iso"], indent=1, sort_keys=True))
    (td / "prevalidation_receipt.json").write_text(json.dumps(inputs["pv"], indent=1, sort_keys=True))
    (td / f"{DR.GATE}--measure.json").write_text(json.dumps(inputs["gg"], indent=1, sort_keys=True))
    return td


class GraphReplayPerfR1Tests(unittest.TestCase):
    def test_frozen_constants_and_prereg(self):
        self.assertEqual(A.FIXED_PROMPT_IDS, [597, 5205, 302, 3980, 355])
        self.assertEqual(A.DECODE_TOKENS, 1)
        self.assertEqual(A.DECODE_STEPS, 256)
        self.assertEqual(A.GRAPH_STEPS, 4)
        self.assertEqual(A.REPLAY_REPEATS, 8)
        self.assertEqual(len(A.DECODE_PROMPT_IDS), 1)
        self.assertEqual(A.DECODE_PROMPT_IDS, [597])
        self.assertEqual(A.sha256_text(json.dumps(A.DECODE_PROMPT_IDS)), A.DECODE_PROMPT_SHA256)
        self.assertEqual(A.NODE_CAP, 4096)
        self.assertEqual(A.HANG_GUARD_NODES, 8192)
        self.assertEqual(A.CHUNK_TARGET, 3072)
        self.assertEqual(A.MIN_SPEEDUP, 0.95)
        self.assertEqual(A.LOGITS_REL_TOL, 1e-3)
        self.assertEqual(A.GEMM_REL_TOL, 2e-2)
        self.assertEqual(len(A.RUNTIME_NEGCTLS), 23)
        self.assertEqual(len(A.PLANTED_NEGCTLS), 11)
        plan = A.dry_run_plan()
        self.assertEqual(plan["gate"], A.EXPECTED_GATE)
        self.assertTrue(plan["prereg"]["frozen_hashes_ok"], plan["prereg"]["errors"])
        for rel in A.BASELINE_FILES:
            self.assertEqual(len(plan["baseline_sha256"][rel] or ""), 64, rel)

    def test_probe_contains_named_negctls_and_design_markers(self):
        src = pathlib.Path(PROBE).read_text()
        for macro in A.PLANTED_NEGCTLS:
            self.assertIn(macro, src)
        for name in A.RUNTIME_NEGCTLS:
            self.assertIn(f'"{name}"', src)
        for marker in ("hipStreamBeginCapture", "hipStreamEndCapture", "hipGraphGetNodes",
                       "hipGraphInstantiateWithFlags", "hipGraphLaunch", "scheduled_blob_valid",
                       "pointer_stability_ok", "plan_exl3_graph_zone", "validate_exl3_captured_nodes",
                       "speedup_gate_ok", "throughput_positive_ok", "negctl-smoke",
                       "eager_tok_s", "graph_replay_tok_s", "decode_steps", "graph_steps",
                       "cached_parity_ok", "cache_materialize_counters_ok", "cached_speedup_gate_ok",
                       "cache_pointer_stability_ok", "cache16", "cached_tok_s", "cached_graph_replay_tok_s",
                       "hipStreamBeginCapture"):
            self.assertIn(marker, src)

    def test_driver_plan_is_clean_measure(self):
        self.assertIn('GATE = "exl3-lfm3-graph-replay-cached-decode-perf-r3"', pathlib.Path(DRIVER).read_text())
        self.assertIn('ISOLATION_ENV = "EXL3_GRAPH_REPLAY_CACHED_DECODE_PERF_R3_ISOLATED"',
                      pathlib.Path(DRIVER).read_text())
        self.assertIn("GPU_FLOOR_PCT = 20.0", pathlib.Path(DRIVER).read_text())
        src = pathlib.Path(DRIVER).read_text()
        self.assertIn("gpu_floor_enforced", src)
        self.assertIn("--node2-build-receipt", src)
        self.assertIn("--node3-s1-receipt", src)
        self.assertIn("node3_s1_receipt", src)
        self.assertIn("host_role", src)
        self.assertIn('"graph_steps": probe_g.get("graph_steps")', src)
        self.assertIn("driver_self_check", src)
        self.assertIn("V.REQUIRED_RECEIPT_PATHS", src)
        self.assertIn("V.REQUIRED_PHASE_PATHS", src)
        self.assertNotIn("ASSEMBLY_REC_GROUPS", src)
        self.assertNotIn("ASSEMBLY_INPUT_GROUPS", src)
        vsrc = pathlib.Path(TOOL).read_text()
        self.assertIn("REQUIRED_RECEIPT_PATHS = {", vsrc)
        self.assertIn("REQUIRED_PHASE_PATHS = {", vsrc)
        self.assertIn("missing_required_paths(rec, REQUIRED_RECEIPT_PATHS)", vsrc)
        self.assertEqual(len(DR.assembly_contract_groups()),
                         len(A.REQUIRED_RECEIPT_PATHS) + len(A.REQUIRED_PHASE_PATHS))
        self.assertIn("node3_s1_receipt_sha_bound", pathlib.Path(
            os.path.join(ROOT, "tools", "exl3_lfm3_graph_replay_cached_decode_perf_r3_prevalidate.py")).read_text())
        self.assertIn("node2_build_outputs_ok", pathlib.Path(
            os.path.join(ROOT, "tools", "exl3_lfm3_graph_replay_cached_decode_perf_r3_prevalidate.py")).read_text())
        self.assertIn("pack_sha256 mismatch at measure", pathlib.Path(PHASE).read_text())

    def test_node2_prevalidate_role_validates_sha_bound_node3_s1_and_node2_build(self):
        import hashlib
        import tempfile
        probe_sha = A.sha256_file(A.ROOT / A.BASELINE_FILES[1])
        prereg_sha = A.sha256_file(A.PREREG)
        tool_sha = A.sha256_file(A.ROOT / "tools/exl3_lfm3_graph_replay_cached_decode_perf_r3.py")
        cases = [{"name": n, "rc": 1, "ok": True} for n in A.PLANTED_NEGCTLS]
        cjobs = [{"id": "build_all_node2_full_compile", "n_tu": 14, "est_wall_s": 318.1,
                  "s1_receipt": "/tmp/s1.json", "cmd": "node2 build", "cwd": "/tmp/root"}]
        s1 = {
            "kind": "exl3-lfm3-graph-replay-cached-decode-perf-r3-prevalidation",
            "host": "node3", "ok": True, "pass_class": "MEASURE", "throughput_claims": True,
            "compile_mode": "lightweight_node3_prevalidation",
            "prereg_sha256": prereg_sha,
            "scripts": {
                "tool": {"sha256": tool_sha}, "probe_cu": {"sha256": probe_sha},
                "phase": {"sha256": A.sha256_file(A.ROOT / "tools/exl3_lfm3_graph_replay_cached_decode_perf_r3_phase.py")},
                "driver": {"sha256": A.sha256_file(A.ROOT / "tools/exl3_lfm3_graph_replay_cached_decode_perf_r3_prereg.py")},
                "prevalidate": {"sha256": A.sha256_file(A.ROOT / "tools/exl3_lfm3_graph_replay_cached_decode_perf_r3_prevalidate.py")},
                "test": {"sha256": A.sha256_file(A.ROOT / "tools/test_exl3_lfm3_graph_replay_cached_decode_perf_r3.py")},
            },
            "hipcc_compile_only": {"ok": True, "probe_sha256": probe_sha, "offload_arch": "gfx1151"},
            "sdk_fields": {"negctl_runtime_resolved_libhipblas": {"ok": True},
                           "source_prep_root_consistent": True},
            "parallel_setup": {"ok": True},
            "node3_prebuild": {"present": False, "ok": True, "required_on_node3": False},
            "compile_jobs": cjobs,
            "planted_macro_rc1_smoke": {"ok": True, "normal_probe_rc": 0, "cases": cases,
                                        "source_guards_ok": True},
            "s1_receipt": {"ok": True, "prereg_sha256": prereg_sha, "probe_sha256": probe_sha},
        }
        ok, errs, _sum = P.validate_node3_s1_receipt_obj(s1, tool_sha, probe_sha, prereg_sha)
        self.assertTrue(ok, errs)
        for mut in (
            lambda d: d.update(host="node2"),
            lambda d: d.update(prereg_sha256="0" * 64),
            lambda d: d["scripts"]["tool"].update(sha256="1" * 64),
            lambda d: d["planted_macro_rc1_smoke"]["cases"][0].update(rc=0),
            lambda d: d["compile_jobs"][0].update(n_tu=0),
            lambda d: d["compile_jobs"][0].pop("cmd"),
            lambda d: d["planted_macro_rc1_smoke"].update(cases=[]),
            lambda d: d["planted_macro_rc1_smoke"].update(normal_probe_rc=1),
        ):
            d = copy.deepcopy(s1)
            mut(d)
            self.assertFalse(P.validate_node3_s1_receipt_obj(d, tool_sha, probe_sha, prereg_sha)[0])
        with tempfile.TemporaryDirectory() as td:
            tdp = pathlib.Path(td)
            bins = {}
            for nm in (["exl3_lfm3_realprefill_probe", "exl3_lfm3_graph_replay_cached_decode_perf_r3_probe"] +
                       [f"negp_{m}" for m in PH.PARITY_PLANTED] + [f"neg_{m}" for m in PH.PLANTED]):
                b = tdp / nm
                b.write_bytes(b"bin-" + nm.encode())
                h = hashlib.sha256(b.read_bytes()).hexdigest()
                bins[nm] = {"rc": 0, "sha256": h, "path": str(b)}
            nb = {"ok": True, "jobs": 30, "compile_s": 80.0, "prebuild_s": 81.0,
                  "compile_cmd": "ROCM_PATH=/x BUILD_JOBS=30 python3 tools/exl3_lfm3_graph_replay_cached_decode_perf_r3_phase.py --phase build",
                  "binaries": bins, "sdk_root": "/x", "hipcc": "/x/bin/hipcc", "gxx": "g++",
                  "sha256sums": str(tdp / "SHA256SUMS")}
            okb, errsb, _sum2 = P.validate_node2_build_obj(nb, probe_sha)
            self.assertTrue(okb, errsb)
            d = copy.deepcopy(nb)
            d["binaries"]["exl3_lfm3_graph_replay_cached_decode_perf_r3_probe"]["rc"] = 1
            self.assertFalse(P.validate_node2_build_obj(d, probe_sha)[0])
            d = copy.deepcopy(nb)
            d["binaries"]["exl3_lfm3_graph_replay_cached_decode_perf_r3_probe"]["sha256"] = "2" * 64
            self.assertFalse(P.validate_node2_build_obj(d, probe_sha)[0])

    def test_phase_has_measure_and_planted(self):
        src = pathlib.Path(PHASE).read_text()
        self.assertIn("exl3_lfm3_graph_replay_cached_decode_perf_r3_probe", src)
        self.assertIn("EXL3_GRAPH_REPLAY_CACHED_DECODE_PERF_R3_ISOLATED", src)
        for macro in A.PLANTED_NEGCTLS:
            self.assertIn(macro, src)

    def test_gate_receipt_roundtrip_and_mutations(self):
        g = good_receipt()
        ok, errs = A.validate_gate_receipt_obj(g)
        self.assertTrue(ok, errs)
        gz = copy.deepcopy(g)
        gz["numeric_parity"].update(token_parity=False, accept_mode="logits_rel", logits_rel=0.0)
        self.assertTrue(A.validate_gate_receipt_obj(gz)[0])
        bad = [
            ("mode", lambda d: d.update(mode="FUNCTIONAL")),
            ("throughput_claims", lambda d: d.update(throughput_claims=False)),
            ("node_cap", lambda d: d["graph"].update(node_cap=8192)),
            ("captured_nodes", lambda d: d["graph"].update(captured_nodes=A.NODE_CAP + 1)),
            ("eager_bitwise", lambda d: d["graph"].update(eager_vs_replay_bitwise=False)),
            ("measure_speedup", lambda d: d["measure"].update(speedup_ok=False)),
            ("measure_hooks", lambda d: d["measure"].update(graph_replay_dequant_calls=1)),
            ("floor_mean", lambda d: d["gpu_gate_receipt"].update(gpu_busy_pct={"mean": 5.0})),
            ("floor_flag", lambda d: d["gpu_gate_receipt"].update(flags=["LOW_GPU_UTIL"])),
            ("isolation_scope", lambda d: d["isolation"].update(phase_scope="measure_only")),
            ("perf_prompt_sha", lambda d: d["perf_prompt"].update(prompt_sha256="0" * 64)),
            ("cached_eager_cached_false", lambda d: d["cached"].update(eager_vs_cached_bitwise=False)),
            ("cached_ok_false", lambda d: d["cached"].update(ok=False)),
            ("cached_materialize_counter", lambda d: d["cached"]["hooks"].update(materialize_dequant_calls=1)),
            ("cached_speedup_gate_false", lambda d: d["cached"]["measure"].update(cached_speedup_ok=False)),
            ("cached_planned_nodes", lambda d: d["cached"].update(planned_nodes=13)),
            ("graph_steps", lambda d: d["graph"].update(graph_steps=1)),
        ]
        for name, mut in bad:
            d = copy.deepcopy(g)
            mut(d)
            self.assertFalse(A.validate_gate_receipt_obj(d)[0], name)

    def test_driver_self_check_catches_missing_graph_steps(self):
        base = {
            "graph": {"graph_steps": 4}, "cached": {"graph_steps": 4},
            "numeric_parity": {"probe_negctls": {
                "runtime": [{"name": n, "ok": True} for n in B.RUNTIME_NEGCTLS],
                "planted": [{"name": n, "rc": 1, "ok": True} for n in B.PLANTED_NEGCTLS],
            }},
        }
        ok = DR.driver_self_check(base, A)
        self.assertTrue(ok["ok"], ok)
        missing = copy.deepcopy(base)
        missing["graph"] = {}
        missing = DR.driver_self_check(missing, A)
        self.assertFalse(missing["ok"])
        self.assertTrue(any("graph.graph_steps" in e for e in missing["errors"]))
        bad_cached = copy.deepcopy(base)
        bad_cached["cached"] = {}
        bad_planted = copy.deepcopy(base)
        bad_planted["numeric_parity"]["probe_negctls"]["planted"] = []
        self.assertFalse(DR.driver_self_check(bad_cached, A)["ok"])
        self.assertFalse(DR.driver_self_check(bad_planted, A)["ok"])

    def test_assembler_contract_fixture_and_negatives(self):
        cases = [
            ("rec_top_level", lambda d: d["meas"]["perf_prompt"].pop("replay_repeats"),
             "perf_prompt.replay_repeats"),
            ("graph", lambda d: d["meas"]["probe"]["graph"].pop("graph_steps"), "graph.graph_steps"),
            ("graph_setup", lambda d: d["meas"]["probe"]["setup"].pop("prepare_zone_ok"),
             "graph.setup.prepare_zone_ok"),
            ("graph_capture_zone",
             lambda d: d["meas"]["probe"]["graph"]["capture_zone"].pop("capture_safe"),
             "graph.capture_zone.capture_safe"),
            ("graph_hooks",
             lambda d: d["meas"]["probe"]["graph"]["hooks"].pop("replay_gemm_calls"),
             "graph.hooks.replay_gemm_calls"),
            ("graph_parity", lambda d: d["meas"]["probe"]["parity"].pop("steps"), "graph.parity.steps"),
            ("graph_probe", lambda d: d["meas"]["probe"].pop("checks"), "graph.probe.checks"),
            ("graph_probe_negctls",
             lambda d: d["meas"]["probe"]["negctls"].pop("ok"), "measure_phase.probe.negctls.ok"),
            ("cached", lambda d: d["meas"]["probe"]["cached"].pop("graph_steps"), "cached.graph_steps"),
            ("cached_hooks",
             lambda d: d["meas"]["probe"]["cached"]["hooks"].pop("capture_gemm_calls"),
             "cached.hooks.capture_gemm_calls"),
            ("cached_measure",
             lambda d: d["meas"]["probe"]["cached"]["measure"].pop("cached_gemm_calls"),
             "cached.measure.cached_gemm_calls"),
            ("measure", lambda d: d["meas"]["probe"]["measure"].pop("graph_steps"), "measure.graph_steps"),
            ("numeric_parity", lambda d: d["par"]["prefill"].pop("scheduled_rows"),
             "numeric_parity.scheduled_rows"),
            ("isolation", lambda d: d["iso"].pop("enter_rc"), "isolation.enter_rc"),
            ("prevalidation", lambda d: d["pv"].pop("compile_mode"), "prevalidation.compile_mode"),
            ("gpu_gate_receipt", lambda d: d["gg"]["gpu_busy_pct"].pop("mean"),
             "gpu_gate_receipt.gpu_busy_pct.mean"),
            ("parity_phase", lambda d: d["par"]["prefill"].pop("finite_exl3"),
             "numeric_parity.finite_exl3"),
            ("planted_phase", lambda d: d["pl"].pop("planted"), "planted_phase.planted"),
            ("planted_phase_parity",
             lambda d: d["pl"].pop("parity_planted"), "planted_phase.parity_planted"),
            ("parity_probe_negctls",
             lambda d: d["par"]["prefill"]["probe_negctls"].pop("runtime"),
             "parity_phase.prefill.probe_negctls.runtime"),
            ("measure_phase", lambda d: d["meas"].pop("probe_rc"), "measure_phase.probe_rc"),
            ("isolation_phase", lambda d: d["iso"].pop("phase_scope"), "isolation_phase.phase_scope"),
            ("prevalidation_phase", lambda d: d["pv"].pop("ok"), "prevalidation_phase.ok"),
            ("gpu_gate_phase", lambda d: d["gg"].pop("exit_code"), "gpu_gate_phase.exit_code"),
        ]
        self.assertEqual(len(cases), ASSEMBLER_NEGCTL_CASES)
        self.assertGreaterEqual(len(cases), len(DR.assembly_contract_groups()) - 2)
        with tempfile.TemporaryDirectory() as td:
            tdp = pathlib.Path(td)
            inputs = _synthetic_inputs()
            _write_synthetic_gate_out(tdp, inputs)
            out, ok = DR.assemble_gate_receipt(str(tdp), A.ROOT,
                                               str(tdp / "prevalidation_receipt.json"))
            self.assertTrue(ok, pathlib.Path(out).read_text()[:2000])
            rec = json.loads(pathlib.Path(out).read_text())
            contract = rec["assembly_contract"]
            self.assertTrue(contract["ok"])
            self.assertTrue(contract["validator_ok"])
            self.assertEqual(contract["blocks_validated"], len(DR.assembly_contract_groups()))
            self.assertEqual(contract["missing_paths"], [])
            self.assertEqual(rec["validation_errors"], [])
            self.assertEqual(
                [x["name"] for x in rec["numeric_parity"]["probe_negctls"]["planted"]],
                list(B.PLANTED_NEGCTLS))
            self.assertEqual(
                [x["name"] for x in rec["graph"]["probe_negctls"]["planted"]],
                list(A.PLANTED_NEGCTLS))
            vok, verrs = A.validate_gate_receipt_obj(rec)
            self.assertTrue(vok, verrs)
            for name, mut, expected in cases:
                neg = _synthetic_inputs()
                mut(neg)
                _write_synthetic_gate_out(tdp, neg)
                nout, nok = DR.assemble_gate_receipt(str(tdp), A.ROOT,
                                                     str(tdp / "prevalidation_receipt.json"))
                self.assertFalse(nok, name)
                nrec = json.loads(pathlib.Path(nout).read_text())
                self.assertFalse(nrec["assembly_contract"]["ok"], name)
                needle = f"assemble: {expected} missing"
                self.assertIn(needle, nrec["validation_errors"], (name, nrec["validation_errors"]))
                self.assertLess(nrec["assembly_contract"]["blocks_validated"],
                                len(DR.assembly_contract_groups()), name)

    def test_probe_receipt_roundtrip(self):
        M = 13
        tokens = A.DECODE_TOKENS * A.DECODE_STEPS
        raw = {
            "kind": "exl3_lfm3_graph_replay_cached_decode_perf_r3_probe", "ok": True, "checks": 90, "failed": 0,
            "error": "",
            "selection": {"decode_tokens": A.DECODE_TOKENS, "decode_steps": A.DECODE_STEPS,
                          "graph_steps": A.GRAPH_STEPS, "replay_repeats": A.REPLAY_REPEATS,
                          "matrices": M},
            "prompt": {"ids": list(A.DECODE_PROMPT_IDS)},
            "setup_s": 1.0, "threads": 8,
            "setup": {"threads": 8, "setup_s": 1.0, "host_pack_load_s": 0.4, "device_load_s": 0.4,
                      "scheduled_blobs_resolved": M, "scheduled_blob_bytes": 1000,
                      "scheduled_blob_max_bytes": 100, "prepare_zone_ok": True},
            "graph": {
                "ok": True, "capture_safe": True, "node_cap": A.NODE_CAP,
                "hang_guard_nodes": A.HANG_GUARD_NODES, "chunk_target": A.CHUNK_TARGET,
                "graph_steps": A.GRAPH_STEPS,
                "planned_nodes": A.GRAPH_STEPS * (A.DEQUANT_NODES + A.GEMM_NODES) * M, "planned_chunks": 1,
                "captured_nodes": 3 * A.GRAPH_STEPS * M, "nodes_within_cap": True, "node_guard_ok": True,
                "graph_nodes_query_ok": True, "graph_instantiate_ok": True,
                "pointer_stability_verified": True, "scheduled_blobs_ok": True,
                "eager_vs_replay_bitwise": True, "replay_repeat_bitwise": True,
                "eager_repeat_bitwise": True, "replay_repeats": A.REPLAY_REPEATS, "elapsed_s": 0.2,
                "capture_zone": {"host_ops_inside_capture": 0, "capture_ops_refused_all": True,
                                 "capture_safe": True},
                "hooks": {"eager_dequant_calls": 2 * A.GRAPH_STEPS * M,
                          "eager_gemm_calls": 2 * A.GRAPH_STEPS * M,
                          "capture_dequant_calls": A.GRAPH_STEPS * M,
                          "capture_gemm_calls": A.GRAPH_STEPS * M,
                          "replay_dequant_calls": 0, "replay_gemm_calls": 0},
            },
            "parity": {"matrices": M, "tokens": A.DECODE_TOKENS, "steps": A.GRAPH_STEPS,
                       "max_rel": 0.0, "tolerance": 2e-2,
                       "finite": True, "repeat_bitwise": True, "eager_vs_replay_bitwise": True,
                       "replay_repeat_bitwise": True, "eager_repeat_bitwise": True,
                       "dequant_once": True, "dequant_calls_per_matrix_per_pass": 1,
                       "gemm_calls_per_matrix_per_pass": 1},
            "cached": cached_block(M, tokens),
            "measure": {"decode_tokens": A.DECODE_TOKENS, "decode_steps": A.DECODE_STEPS,
                        "graph_steps": A.GRAPH_STEPS, "tokens": tokens, "eager_s": 1.0, "graph_replay_s": 0.9,
                        "eager_tok_s": tokens / 1.0, "graph_replay_tok_s": tokens / 0.9,
                        "speedup": (tokens / 0.9) / (tokens / 1.0),
                        "min_speedup": A.MIN_SPEEDUP, "speedup_ok": True, "throughput_ok": True,
                        "eager_dequant_calls": M * A.DECODE_STEPS,
                        "eager_gemm_calls": M * A.DECODE_STEPS,
                        "graph_replay_dequant_calls": 0, "graph_replay_gemm_calls": 0},
            "negctls": {"ok": True,
                        "cases": [{"name": n, "ok": True} for n in A.RUNTIME_NEGCTLS]},
        }
        ok, errs = A.validate_probe_obj(raw)
        self.assertTrue(ok, errs)
        d = copy.deepcopy(raw)
        d["measure"]["eager_s"] = 0.0
        self.assertFalse(A.validate_probe_obj(d)[0])


if __name__ == "__main__":
    unittest.main()
