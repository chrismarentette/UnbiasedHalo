#!/usr/bin/env python3
"""Lightweight tests for tools/exl3_lfm3_graph_replay_cached_prefill_perf_r20.py + frozen PREREG (card d74789; no GPU)."""
import copy
import json
import os
import pathlib
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOL = os.path.join(ROOT, "tools", "exl3_lfm3_graph_replay_cached_prefill_perf_r20.py")
PROBE = os.path.join(ROOT, "tools", "exl3_lfm3_graph_replay_cached_prefill_perf_r20_probe.cu")
DRIVER = os.path.join(ROOT, "tools", "exl3_lfm3_graph_replay_cached_prefill_perf_r20_prereg.py")
PHASE = os.path.join(ROOT, "tools", "exl3_lfm3_graph_replay_cached_prefill_perf_r20_phase.py")
PREREG = os.path.join(ROOT, "docs", "EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_PREREG.md")
sys.path.insert(0, os.path.join(ROOT, "tools"))
import exl3_lfm3_realprefill as B  # noqa: E402
import exl3_lfm3_graph_replay_cached_prefill_perf_r20 as A  # noqa: E402
import exl3_lfm3_graph_replay_cached_prefill_perf_r20_prevalidate as P  # noqa: E402
import exl3_lfm3_graph_replay_cached_prefill_perf_r20_phase as PH  # noqa: E402


def shape_cache_block(M, per_shape_planned):
    return {
        "ok": True, "generations": 2, "generation": 2, "rehash_count": 1,
        "shape_lengths": list(A.PROMPT_LENGTHS), "shape_count": A.PROMPT_COUNT,
        "shape_cycle_order_ok": True, "stale_shape_cache_refused": True,
        "cache_misses_gen1": A.PROMPT_COUNT, "cache_hits_gen1": 60,
        "cache_misses_gen2": A.PROMPT_COUNT, "cache_hits_gen2": 60,
        "rehash_parity_ok": True, "gen1_vs_gen2_bitwise": True,
        "gen1_vs_eager_bitwise": True, "gen2_vs_eager_bitwise": True,
        "rehash_multi_repeat_parity": True,
        "rehash_multi_repeat_rounds": A.PREFILL_REPEATS,
        "planned_nodes_per_shape": [per_shape_planned] * A.PROMPT_COUNT,
        "captured_nodes_per_shape": [per_shape_planned] * A.PROMPT_COUNT,
        "node_guard_ok_per_shape": [True] * A.PROMPT_COUNT,
        "instantiate_ok_per_shape": [True] * A.PROMPT_COUNT,
        "pointer_stability_ok_per_shape": [True] * A.PROMPT_COUNT,
    }


def cached_block(M, tokens):
    cs, cgs = 0.8, 0.72
    ct, cgt = tokens / cs, tokens / cgs
    return {
        "ok": True, "materialize_dequant_calls": M, "cache_materialize_ok": True,
        "cache_bytes_total": M * 4096, "eager_vs_cached_bitwise": True,
        "cache_repeat_bitwise": True, "cached_eager_repeat_bitwise": True,
        "cached_max_rel": 0.0, "cached_finite": True,
        "node_cap": A.NODE_CAP, "hang_guard_nodes": A.HANG_GUARD_NODES,
        "chunk_target": A.CHUNK_TARGET, "planned_nodes": A.GEMM_NODES * M * A.SHAPE_CYCLE,
        "planned_chunks": A.SHAPE_CYCLE, "captured_nodes": M,
        "nodes_within_cap": True, "node_guard_ok": True,
        "graph_nodes_query_ok": True, "graph_instantiate_ok": True,
        "pointer_stability_verified": True, "capture_safe": True,
        "replay_repeats": A.REPLAY_REPEATS,
        "multi_repeat_parity": True, "multi_repeat_rounds": A.PREFILL_REPEATS,
        "cached_graph_vs_cached_bitwise": True, "cached_replay_repeat_bitwise": True,
        "cached_replay_finite": True, "cached_replay_max_rel": 0.0, "elapsed_s": 0.15,
        "shape_cache": shape_cache_block(M, A.GEMM_NODES * M),
        "hooks": {"materialize_dequant_calls": M, "cached_eager_dequant_calls": 0,
                  "cached_eager_gemm_calls": 2 * A.SHAPE_CYCLE * M,
                  "capture_dequant_calls": 0,
                  "capture_gemm_calls": A.SHAPE_CYCLE * M, "replay_dequant_calls": 0,
                  "replay_gemm_calls": 0,
                  "rehash_capture_dequant_calls": 0,
                  "rehash_capture_gemm_calls": A.SHAPE_CYCLE * M,
                  "rehash_replay_dequant_calls": 0,
                  "rehash_replay_gemm_calls": 0},
        "measure": {"cached_s": cs, "cached_graph_replay_s": cgs,
                    "cached_tok_s": ct, "cached_graph_replay_tok_s": cgt,
                    "cached_speedup": cgt / ct, "min_speedup": A.MIN_SPEEDUP,
                    "cached_speedup_ok": True, "cache_vs_eager": ct / (tokens / 1.0),
                    "cache_not_slower_ok": True, "cached_throughput_ok": True,
                    "cached_dequant_calls": 0,
                    "cached_gemm_calls": M * A.TOTAL_FORWARDS,
                    "cached_graph_replay_dequant_calls": 0,
                    "cached_graph_replay_gemm_calls": 0},
    }


def good_receipt():
    M = 13
    P = A.PROMPT_COUNT
    tokens = A.TOTAL_TOKENS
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
            "text": A.FIXED_PROMPT_TEXT, "ids": list(A.FIXED_PROMPT_IDS),
            "ids_sha256": A.sha256_text(json.dumps(A.FIXED_PROMPT_IDS)),
            "prompt_lengths": list(A.PROMPT_LENGTHS), "total_prompt_tokens": A.TOTAL_PROMPT_TOKENS, "prefill_repeats": A.PREFILL_REPEATS,
            "replay_repeats": A.REPLAY_REPEATS, "prompt_count": P,
            "base_ids": A.PROMPT_BASE_IDS, "prompt_sha256s": A.PROMPT_SHA256S,
            "prompts_sha256": A.PROMPTS_SHA256, "total_tokens": A.TOTAL_TOKENS,
            "prompt_sha256": A.PERF_PROMPT_SHA256, "prompt_len": len(A.PERF_PROMPT_IDS),
            "prompt_ids_sha256": A.PERF_PROMPT_SHA256,
            "multi_shape": True, "shape_cycle": A.SHAPE_CYCLE,
            "shape_lengths": list(A.PROMPT_LENGTHS), "shape_cache": True,
            "shape_cache_rehash_parity": True,
            "batch_prompt_family": True,
            "batch_prompt_layout": True,
            "batch_prompt_offsets": list(A.BATCH_PROMPT_OFFSETS),
            "batch_prompt_base_ids": A.BATCH_PROMPT_BASE_IDS,
            "batch_prompt_base_sha256s": A.BATCH_PROMPT_BASE_SHA256S,
            "batch_prompt_distinct": True,
            "no_prefix_sharing": True,
        },
        "pack_sha256": "0" * 64, "selection_sha256": "0" * 64,
        "prereg_sha256": A.sha256_file(A.PREREG) if A.PREREG.is_file() else "0" * 64,
        "graph": {
            "ok": True, "mode": "MEASURE", "isolation_verified": True,
            "setup_s": 1.5, "threads": 8, "matrices": M, "elapsed_s": 0.25,
            "node_cap": A.NODE_CAP, "hang_guard_nodes": A.HANG_GUARD_NODES,
            "chunk_target": A.CHUNK_TARGET,
            "planned_nodes": (A.DEQUANT_NODES + A.GEMM_NODES) * M * A.SHAPE_CYCLE,
            "planned_chunks": A.SHAPE_CYCLE,
            "captured_nodes": 4 * M, "capture_safe": True, "nodes_within_cap": True,
            "node_guard_ok": True, "graph_nodes_query_ok": True, "graph_instantiate_ok": True,
            "pointer_stability_verified": True, "scheduled_blobs_ok": True,
            "eager_vs_replay_bitwise": True, "replay_repeat_bitwise": True, "eager_repeat_bitwise": True,
            "replay_repeats": A.REPLAY_REPEATS,
            "multi_repeat_parity": True, "multi_repeat_rounds": A.PREFILL_REPEATS,
            "capture_zone": {"host_ops_inside_capture": 0, "capture_ops_refused_all": True,
                             "capture_safe": True},
            "hooks": {"eager_dequant_calls": 2 * A.SHAPE_CYCLE * M,
                      "eager_gemm_calls": 2 * A.SHAPE_CYCLE * M,
                      "capture_dequant_calls": A.SHAPE_CYCLE * M,
                      "capture_gemm_calls": A.SHAPE_CYCLE * M,
                      "replay_dequant_calls": 0, "replay_gemm_calls": 0,
                      "rehash_capture_dequant_calls": A.SHAPE_CYCLE * M,
                      "rehash_capture_gemm_calls": A.SHAPE_CYCLE * M,
                      "rehash_replay_dequant_calls": 0, "rehash_replay_gemm_calls": 0},
            "shape_cache": shape_cache_block(M, (A.DEQUANT_NODES + A.GEMM_NODES) * M),
            "setup": {"threads": 8, "setup_s": 1.5, "host_pack_load_s": 0.5, "device_load_s": 0.5,
                      "scheduled_blobs_resolved": M, "scheduled_blob_bytes": 1000,
                      "scheduled_blob_max_bytes": 100, "prepare_zone_ok": True},
            "parity": {"matrices": M, "prompt_count": P, "prompt_lengths": list(A.PROMPT_LENGTHS),
                       "tokens": A.TOTAL_PROMPT_TOKENS, "total_tokens": A.TOTAL_PROMPT_TOKENS, "max_rel": 0.0, "tolerance": 2e-2,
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
            "prompt_lengths": list(A.PROMPT_LENGTHS), "total_prompt_tokens": A.TOTAL_PROMPT_TOKENS, "prompt_count": P,
            "shape_cycle": A.SHAPE_CYCLE, "total_forwards": A.TOTAL_FORWARDS,
            "prefill_repeats": A.PREFILL_REPEATS, "tokens": tokens,
            "eager_s": eager_s, "graph_replay_s": graph_s,
            "eager_tok_s": eager_tok, "graph_replay_tok_s": graph_tok,
            "speedup": graph_tok / eager_tok, "min_speedup": A.MIN_SPEEDUP,
            "speedup_ok": True, "throughput_ok": True,
            "eager_dequant_calls": M * A.TOTAL_FORWARDS,
            "eager_gemm_calls": M * A.TOTAL_FORWARDS,
            "graph_replay_dequant_calls": 0, "graph_replay_gemm_calls": 0,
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
            "driver_owned": True, "phase_scope": "parity_planted_measure",
            "covered_phases": ["parity", "planted", "measure"], "isolation_verified": True,
            "cleanup_verified": True, "hud_paused": True, "hud_restored": True,
            "enter_rc": 0, "status_rc": 0, "targets_clear": True, "hud_stop_rc": 0,
            "exit_rc": 0, "hud_start_rc": 0,
            "stopped_services": ["open-webui", "cookiegate.service"],
            "psi_max": 0.1, "window_ack": "GO-d74789-test", "utc": "2026-12-31T18:00:00Z",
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
    }


def assembled_receipt_for_probe(tmpdir, probe_raw):
    """Build a minimal gate_out tree and run the driver's real gate assembly (card d74789 regression)."""
    import exl3_lfm3_graph_replay_cached_prefill_perf_r20_prereg as PR
    gd = pathlib.Path(tmpdir)
    gd.mkdir(parents=True, exist_ok=True)
    (gd / "parity_phase.json").write_text(json.dumps({"ok": True, "prefill": {}, "pack_sha256": "0" * 64}))
    (gd / "exl3_lfm3_graph_replay_cached_prefill_perf_r20_measure.json").write_text(
        json.dumps({"ok": True, "probe": probe_raw, "probe_rc": 0}))
    (gd / "planted_phase.json").write_text(json.dumps({
        "ok": True,
        "planted": [{"name": n, "rc": 1, "ok": True} for n in A.PLANTED_NEGCTLS],
        "parity_planted": [{"name": n, "rc": 1, "ok": True} for n in B.PLANTED_NEGCTLS],
    }))
    (gd / "isolation.json").write_text(json.dumps({
        "isolation_verified": True, "cleanup_verified": True, "hud_paused": True,
        "hud_restored": True, "targets_clear": True, "enter_rc": 0, "status_rc": 0,
        "hud_stop_rc": 0, "exit_rc": 0, "hud_start_rc": 0, "stopped_services": [],
        "covered_phases": ["parity", "planted", "measure"], "window_ack": "GO-d74789-test",
        "utc": "2026-12-31T18:00:00Z"}))
    (gd / f"{A.EXPECTED_GATE}--measure.json").write_text(json.dumps({
        "exit_code": 0, "samples_n": 1, "psi_mem_avg10_max": 0.0,
        "mem_available_min_gib": 50.0, "gpu_busy_pct": {"mean": 50.0},
        "gpu_active_ratio": 0.9, "flags": []}))
    (gd / "prevalidation_receipt.json").write_text(json.dumps({
        "ok": True, "admission_ready": True, "compile_mode": "full_compile",
        "script_sha256": "0" * 64,
        "prereg_sha256": A.sha256_file(A.PREREG) if A.PREREG.is_file() else "0" * 64}))
    out, _ok = PR.assemble_gate_receipt(gd, pathlib.Path(ROOT), str(gd / "prevalidation_receipt.json"))
    return json.loads(out.read_text())


class GraphReplayCachedPrefillR20Tests(unittest.TestCase):
    def test_frozen_constants_and_prereg(self):
        self.assertEqual(A.FIXED_PROMPT_IDS, [597, 5205, 302, 3980, 355])
        self.assertEqual(A.PROMPT_LENGTHS, [256, 384, 512, 768])
        self.assertEqual(A.SHAPE_CYCLE, 4)
        self.assertEqual(A.TOTAL_FORWARDS, 64)
        self.assertEqual(A.PROMPT_COUNT, 4)
        self.assertEqual(A.TOTAL_PROMPT_TOKENS, 1920)
        self.assertEqual(len(A.PERF_PROMPTS), 4)
        self.assertEqual([len(p) for p in A.PERF_PROMPTS], [256, 384, 512, 768])
        self.assertEqual(len(set(tuple(p) for p in A.PERF_PROMPTS)), 4)
        self.assertEqual(len(A.BATCH_PROMPT_BASE_IDS), 4)
        self.assertEqual(A.BATCH_PROMPT_BASE_IDS[0], [597, 5205, 302, 3980, 355])
        self.assertEqual(A.BATCH_PROMPT_BASE_IDS[1], [355, 3980, 302, 5205, 597])
        self.assertEqual(len(set(tuple(b) for b in A.BATCH_PROMPT_BASE_IDS)), 4)
        self.assertEqual([A.sha256_text(json.dumps(b)) for b in A.BATCH_PROMPT_BASE_IDS],
                         A.BATCH_PROMPT_BASE_SHA256S)
        self.assertEqual(A.PROMPT_BASE_IDS, A.BATCH_PROMPT_BASE_IDS)
        self.assertEqual(A.PERF_PROMPTS, [[b[j % len(b)] for j in range(L)]
                                          for b, L in zip(A.BATCH_PROMPT_BASE_IDS, A.PROMPT_LENGTHS)])
        self.assertEqual(A.PERF_PROMPTS[0][:10], [597, 5205, 302, 3980, 355, 597, 5205, 302, 3980, 355])
        self.assertEqual(A.PERF_PROMPTS[1][:10], [355, 3980, 302, 5205, 597, 355, 3980, 302, 5205, 597])
        self.assertFalse(any(A.PERF_PROMPTS[j][:len(A.PERF_PROMPTS[i])] == A.PERF_PROMPTS[i]
                             for i in range(A.PROMPT_COUNT) for j in range(i + 1, A.PROMPT_COUNT)))
        self.assertIn("batch_prompt_layout_refused", A.RUNTIME_NEGCTLS)
        self.assertEqual(A.BATCH_PROMPT_OFFSETS, [0, 256, 640, 1152, 1920])
        self.assertIn("batch_prompt_parity_mismatch_refused", A.RUNTIME_NEGCTLS)
        self.assertIn("STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_BATCH_PROMPT_GUARD",
                      A.PLANTED_NEGCTLS)
        self.assertIn("STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_BATCH_PROMPT_PARITY",
                      A.PLANTED_NEGCTLS)
        self.assertIn("multi_repeat_parity_mismatch_refused", A.RUNTIME_NEGCTLS)
        self.assertIn("STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_MULTI_REPEAT_PARITY",
                      A.PLANTED_NEGCTLS)
        for nm in ("shape_cycle_guard_refused", "shape_cycle_order_refused",
                   "stale_shape_cache_refused", "shape_cache_rehash_parity_refused"):
            self.assertIn(nm, A.RUNTIME_NEGCTLS)
        for nm in ("SKIP_SHAPE_CYCLE_GUARD", "SKIP_STALE_SHAPE_CACHE_GUARD",
                   "SKIP_SHAPE_CACHE_REHASH_PARITY"):
            self.assertIn("STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_" + nm,
                          A.PLANTED_NEGCTLS)
        self.assertEqual(A.sha256_text(json.dumps(A.PERF_PROMPTS)), A.PROMPTS_SHA256)
        self.assertEqual([A.sha256_text(json.dumps(p)) for p in A.PERF_PROMPTS], A.PROMPT_SHA256S)
        self.assertEqual(A.sha256_text(json.dumps(A.PERF_PROMPTS)), A.PROMPTS_SHA256)
        self.assertEqual(A.TOTAL_TOKENS, 30720)
        self.assertEqual(A.PREFILL_REPEATS, 16)
        self.assertEqual(A.REPLAY_REPEATS, 16)
        self.assertEqual(len(A.PERF_PROMPT_IDS), 256)
        self.assertEqual(A.sha256_text(json.dumps(A.PERF_PROMPT_IDS)), A.PERF_PROMPT_SHA256)
        self.assertEqual(A.NODE_CAP, 4096)
        self.assertEqual(A.HANG_GUARD_NODES, 8192)
        self.assertEqual(A.CHUNK_TARGET, 3072)
        self.assertEqual(A.MIN_SPEEDUP, 0.95)
        self.assertEqual(A.LOGITS_REL_TOL, 1e-3)
        self.assertEqual(A.GEMM_REL_TOL, 2e-2)
        self.assertEqual(len(A.RUNTIME_NEGCTLS), 32)
        self.assertEqual(len(A.PLANTED_NEGCTLS), 19)
        plan = A.dry_run_plan()
        self.assertEqual(plan["gate"], A.EXPECTED_GATE)
        self.assertTrue(plan["prereg"]["frozen_hashes_ok"], plan["prereg"]["errors"])
        for rel in A.BASELINE_FILES:
            self.assertEqual(len(plan["baseline_sha256"][rel] or ""), 64, rel)

    def test_prereg_section3_literals_match_tool(self):
        import re
        txt = pathlib.Path(PREREG).read_text()
        off = re.findall(r"batch_prompt_offsets == \[([0-9, ]+)\]", txt)
        lens = re.findall(r"prompt_lengths == \[([0-9, ]+)\]", txt)
        to_int = lambda s: [int(x.strip()) for x in s.split(",") if x.strip()]
        self.assertTrue(off)
        self.assertTrue(all(to_int(x) == A.BATCH_PROMPT_OFFSETS for x in off), off)
        self.assertTrue(lens)
        self.assertTrue(all(to_int(x) == A.PROMPT_LENGTHS for x in lens), lens)
        self.assertNotIn("[0,128,384,896", txt)

    def test_select_pack_perf_prompt_bridges_validator(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            tdp = pathlib.Path(td)
            B.build_fixture_pack(tdp / "f", seed=1234)
            pack = tdp / "f" / "lfm3_realprefill_fixture.exl3pack"
            sel = A.select_pack(pack)
            pp = sel["perf_prompt"]
            self.assertEqual(pp.get("batch_prompt_layout"), True)
            self.assertEqual(pp.get("batch_prompt_offsets"), A.BATCH_PROMPT_OFFSETS)
            self.assertEqual(pp.get("batch_prompt_base_ids"), A.BATCH_PROMPT_BASE_IDS)
            self.assertEqual(pp.get("batch_prompt_base_sha256s"), A.BATCH_PROMPT_BASE_SHA256S)
            self.assertIs(pp.get("batch_prompt_family"), True)
            self.assertIs(pp.get("batch_prompt_distinct"), True)
            self.assertIs(pp.get("no_prefix_sharing"), True)
            g = good_receipt()
            g["perf_prompt"] = pp
            ok, errs = A.validate_gate_receipt_obj(g)
            self.assertTrue(ok, errs)
            d = copy.deepcopy(g)
            d["perf_prompt"].pop("batch_prompt_offsets")
            self.assertFalse(A.validate_gate_receipt_obj(d)[0])
            d3 = copy.deepcopy(g)
            d3["perf_prompt"].pop("batch_prompt_layout")
            self.assertFalse(A.validate_gate_receipt_obj(d3)[0])
            d = copy.deepcopy(g)
            d["perf_prompt"].pop("batch_prompt_base_ids")
            self.assertFalse(A.validate_gate_receipt_obj(d)[0])
            d2 = copy.deepcopy(g)
            d2["perf_prompt"].pop("batch_prompt_base_sha256s")
            self.assertFalse(A.validate_gate_receipt_obj(d2)[0])

    def test_probe_contains_named_negctls_and_design_markers(self):
        src = pathlib.Path(PROBE).read_text()
        for macro in A.PLANTED_NEGCTLS:
            self.assertIn(macro, src)
        for name in A.RUNTIME_NEGCTLS:
            self.assertIn(f'"{name}"', src)
        self.assertIn(r'\"cached_finite\": " << (cached_finite ? "true" : "false")', src)
        self.assertNotIn(r'\"cached_finite\": " << (cache_replay_finite', src)
        # rework regression: per-shape capture must not wipe prior shape outputs or reset shared hook counters
        self.assertNotIn("shape pre-capture memset", src)
        self.assertNotIn("cached shape pre-capture memset", src)
        self.assertIn("dctx.dequant_calls - deq0", src)
        self.assertIn("gr.calls - gemm0", src)
        for marker in ("hipStreamBeginCapture", "hipStreamEndCapture", "hipGraphGetNodes",
                       "hipGraphInstantiateWithFlags", "hipGraphLaunch", "scheduled_blob_valid",
                       "pointer_stability_ok", "plan_exl3_graph_zone", "validate_exl3_captured_nodes",
                       "speedup_gate_ok", "throughput_positive_ok", "negctl-smoke",
                       "eager_tok_s", "graph_replay_tok_s", "prefill_repeats",
                       "cached_parity_ok", "cache_materialize_counters_ok", "cached_speedup_gate_ok",
                       "cache_pointer_stability_ok", "cache16", "cached_tok_s", "cached_graph_replay_tok_s",
                       "hipStreamBeginCapture", "kPromptCount", "kPromptLengths", "prompt_count", "prompt_table_valid",
                       "prompt_lengths", "multi_prompt_parity_ok",
                       "multi_repeat_round_parity_ok", "multi_repeat_parity_ok",
                       "batch_prompt_family_valid",
                       "batch_prompt_distinct_equal", "kCrossBaseIds", "kCrossBaseSha256",
                       "batch_prompt_family", "batch_prompt_base_shas",
                       "SKIP_BATCH_PROMPT_GUARD", "SKIP_BATCH_PROMPT_PARITY",
                       "SKIP_MULTI_REPEAT_PARITY", "shape_cache_key_ok", "shape_cycle_index_ok",
                       "shape_cache_rehash_parity_ok", "SKIP_SHAPE_CYCLE_GUARD",
                       "SKIP_STALE_SHAPE_CACHE_GUARD", "SKIP_SHAPE_CACHE_REHASH_PARITY"):
            self.assertIn(marker, src)

    def test_driver_plan_is_clean_measure(self):
        self.assertIn('GATE = "exl3-lfm3-graph-replay-cached-prefill-perf-r20"', pathlib.Path(DRIVER).read_text())
        self.assertIn('ISOLATION_ENV = "EXL3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_ISOLATED"',
                      pathlib.Path(DRIVER).read_text())
        self.assertIn("GPU_FLOOR_PCT = 20.0", pathlib.Path(DRIVER).read_text())
        src = pathlib.Path(DRIVER).read_text()
        self.assertIn("gpu_floor_enforced", src)
        self.assertIn("--node2-build-receipt", src)
        self.assertIn("--node3-s1-receipt", src)
        self.assertIn("node3_s1_receipt", src)
        self.assertIn("host_role", src)
        self.assertIn("node3_s1_receipt_sha_bound", pathlib.Path(
            os.path.join(ROOT, "tools", "exl3_lfm3_graph_replay_cached_prefill_perf_r20_prevalidate.py")).read_text())
        self.assertIn("node2_build_outputs_ok", pathlib.Path(
            os.path.join(ROOT, "tools", "exl3_lfm3_graph_replay_cached_prefill_perf_r20_prevalidate.py")).read_text())
        self.assertIn("pack_sha256 mismatch at measure", pathlib.Path(PHASE).read_text())

    def test_node2_prevalidate_role_validates_sha_bound_node3_s1_and_node2_build(self):
        import hashlib
        import tempfile
        probe_sha = A.sha256_file(A.ROOT / A.BASELINE_FILES[1])
        prereg_sha = A.sha256_file(A.PREREG)
        tool_sha = A.sha256_file(A.ROOT / "tools/exl3_lfm3_graph_replay_cached_prefill_perf_r20.py")
        cases = [{"name": n, "rc": 1, "ok": True} for n in A.PLANTED_NEGCTLS]
        cjobs = [{"id": "build_all_node2_full_compile", "n_tu": 14, "est_wall_s": 318.1,
                  "s1_receipt": "/tmp/s1.json", "cmd": "node2 build", "cwd": "/tmp/root"}]
        s1 = {
            "kind": "exl3-lfm3-graph-replay-cached-prefill-perf-r20-prevalidation",
            "host": "node3", "ok": True, "pass_class": "MEASURE", "throughput_claims": True,
            "compile_mode": "lightweight_node3_prevalidation",
            "prereg_sha256": prereg_sha,
            "scripts": {
                "tool": {"sha256": tool_sha}, "probe_cu": {"sha256": probe_sha},
                "phase": {"sha256": A.sha256_file(A.ROOT / "tools/exl3_lfm3_graph_replay_cached_prefill_perf_r20_phase.py")},
                "driver": {"sha256": A.sha256_file(A.ROOT / "tools/exl3_lfm3_graph_replay_cached_prefill_perf_r20_prereg.py")},
                "prevalidate": {"sha256": A.sha256_file(A.ROOT / "tools/exl3_lfm3_graph_replay_cached_prefill_perf_r20_prevalidate.py")},
                "test": {"sha256": A.sha256_file(A.ROOT / "tools/test_exl3_lfm3_graph_replay_cached_prefill_perf_r20.py")},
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
            for nm in (["exl3_lfm3_realprefill_probe", "exl3_lfm3_graph_replay_cached_prefill_perf_r20_probe"] +
                       [f"negp_{m}" for m in PH.PARITY_PLANTED] + [f"neg_{m}" for m in PH.PLANTED]):
                b = tdp / nm
                b.write_bytes(b"bin-" + nm.encode())
                h = hashlib.sha256(b.read_bytes()).hexdigest()
                bins[nm] = {"rc": 0, "sha256": h, "path": str(b)}
            nb = {"ok": True, "jobs": 30, "compile_s": 80.0, "prebuild_s": 81.0,
                  "compile_cmd": "ROCM_PATH=/x BUILD_JOBS=30 python3 tools/exl3_lfm3_graph_replay_cached_prefill_perf_r20_phase.py --phase build",
                  "binaries": bins, "sdk_root": "/x", "hipcc": "/x/bin/hipcc", "gxx": "g++",
                  "sha256sums": str(tdp / "SHA256SUMS")}
            okb, errsb, _sum2 = P.validate_node2_build_obj(nb, probe_sha)
            self.assertTrue(okb, errsb)
            d = copy.deepcopy(nb)
            d["binaries"]["exl3_lfm3_graph_replay_cached_prefill_perf_r20_probe"]["rc"] = 1
            self.assertFalse(P.validate_node2_build_obj(d, probe_sha)[0])
            d = copy.deepcopy(nb)
            d["binaries"]["exl3_lfm3_graph_replay_cached_prefill_perf_r20_probe"]["sha256"] = "2" * 64
            self.assertFalse(P.validate_node2_build_obj(d, probe_sha)[0])

    def test_gate_assembly_includes_graph_shape_cache_block(self):
        import tempfile
        sc = shape_cache_block(13, (A.DEQUANT_NODES + A.GEMM_NODES) * 13)
        aprobe = {"ok": True, "checks": 1, "failed": 0, "error": "",
                  "graph": {"ok": True, "multi_repeat_parity": True,
                            "multi_repeat_rounds": A.PREFILL_REPEATS, "shape_cache": sc},
                  "cached": cached_block(13, A.TOTAL_TOKENS), "parity": {},
                  "selection": {"matrices": 13}, "measure": {}, "negctls": {"cases": []}}
        with tempfile.TemporaryDirectory() as atd:
            arec = assembled_receipt_for_probe(atd, aprobe)
        self.assertIn("shape_cache", arec["graph"])
        self.assertEqual(arec["graph"]["shape_cache"], sc)
        self.assertIs(arec["graph"]["shape_cache"]["ok"], True)
        self.assertEqual(arec["graph"]["shape_cache"]["generations"], 2)
        missing = copy.deepcopy(aprobe)
        missing["graph"].pop("shape_cache")
        with tempfile.TemporaryDirectory() as atd:
            mrec = assembled_receipt_for_probe(atd, missing)
        self.assertIsNone(mrec["graph"].get("shape_cache"))

    def test_schema_single_source_class_negative_controls(self):
        drv = pathlib.Path(DRIVER).read_text()
        self.assertIn("V.GATE_GRAPH_REQUIRED_FIELDS", drv)
        self.assertIn("V.GATE_CACHED_REQUIRED_FIELDS", drv)
        self.assertIn("V.GATE_GRAPH_NESTED_REQUIRED", drv)
        self.assertIn("V.GATE_CACHED_NESTED_REQUIRED", drv)
        self.assertIn("V.schema_block_missing_fields", drv)
        g = good_receipt()
        checked = 0
        for k in A.GATE_GRAPH_REQUIRED_FIELDS:
            d = copy.deepcopy(g)
            d["graph"].pop(k, None)
            ok, errs = A.validate_gate_receipt_obj(d)
            self.assertFalse(ok, f"graph.{k} omission not refused")
            self.assertTrue(any(("missing required field " + k) in e for e in errs),
                            (k, errs))
            checked += 1
        for sub, fields in A.GATE_GRAPH_NESTED_REQUIRED.items():
            for k in fields:
                d = copy.deepcopy(g)
                d["graph"][sub].pop(k, None)
                ok, errs = A.validate_gate_receipt_obj(d)
                self.assertFalse(ok, f"graph.{sub}.{k} omission not refused")
                self.assertTrue(any(("missing required field " + k) in e for e in errs),
                                (sub, k, errs))
                checked += 1
        for k in A.GATE_CACHED_REQUIRED_FIELDS:
            d = copy.deepcopy(g)
            d["cached"].pop(k, None)
            ok, errs = A.validate_gate_receipt_obj(d)
            self.assertFalse(ok, f"cached.{k} omission not refused")
            self.assertTrue(any(("missing required field " + k) in e for e in errs),
                            (k, errs))
            checked += 1
        for sub, fields in A.GATE_CACHED_NESTED_REQUIRED.items():
            for k in fields:
                d = copy.deepcopy(g)
                d["cached"][sub].pop(k, None)
                ok, errs = A.validate_gate_receipt_obj(d)
                self.assertFalse(ok, f"cached.{sub}.{k} omission not refused")
                self.assertTrue(any(("missing required field " + k) in e for e in errs),
                                (sub, k, errs))
                checked += 1
        self.assertGreater(checked, 60)
        self.assertTrue(A.schema_block_missing_fields(
            {}, A.GATE_GRAPH_REQUIRED_FIELDS, A.GATE_GRAPH_NESTED_REQUIRED, "graph"))

    def test_phase_has_measure_and_planted(self):
        src = pathlib.Path(PHASE).read_text()
        self.assertIn("exl3_lfm3_graph_replay_cached_prefill_perf_r20_probe", src)
        self.assertIn("EXL3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_ISOLATED", src)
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
            ("cached_finite_false", lambda d: d["cached"].update(cached_finite=False)),
            ("cached_materialize_counter", lambda d: d["cached"]["hooks"].update(materialize_dequant_calls=1)),
            ("cached_speedup_gate_false", lambda d: d["cached"]["measure"].update(cached_speedup_ok=False)),
            ("cached_planned_nodes", lambda d: d["cached"].update(planned_nodes=14)),
            ("perf_prompt_count", lambda d: d["perf_prompt"].update(prompt_count=3)),
            ("perf_prompt_sha256s", lambda d: d["perf_prompt"].update(prompt_sha256s=["0" * 64] * 4)),
            ("perf_prompt_prompts_sha", lambda d: d["perf_prompt"].update(prompts_sha256="0" * 64)),
            ("perf_prompt_total_tokens", lambda d: d["perf_prompt"].update(total_tokens=4096)),
            ("perf_prompt_lengths", lambda d: d["perf_prompt"].update(prompt_lengths=[256, 512, 1024])),
            ("perf_prompt_cross_family_false", lambda d: d["perf_prompt"].update(batch_prompt_family=False)),
            ("perf_prompt_cross_base_ids", lambda d: d["perf_prompt"].update(batch_prompt_base_ids=[[1, 2, 3, 4, 5]] * 4)),
            ("perf_prompt_cross_base_shas", lambda d: d["perf_prompt"].update(batch_prompt_base_sha256s=["0" * 64] * 4)),
            ("perf_prompt_cross_distinct_false", lambda d: d["perf_prompt"].update(batch_prompt_distinct=False)),
            ("perf_prompt_no_prefix_false", lambda d: d["perf_prompt"].update(no_prefix_sharing=False)),
            ("measure_prompt_lengths", lambda d: d["measure"].update(prompt_lengths=[256])),
            ("measure_prompt_count", lambda d: d["measure"].update(prompt_count=1)),
            ("graph_planned_nodes_batched_prompt",
             lambda d: d["graph"].update(planned_nodes=(A.DEQUANT_NODES + A.GEMM_NODES) * 13 + 1)),
            ("cached_planned_nodes_batched_prompt",
             lambda d: d["cached"].update(planned_nodes=A.GEMM_NODES * 13 + 1)),
            ("graph_multi_repeat_parity_false",
             lambda d: d["graph"].update(multi_repeat_parity=False)),
            ("graph_multi_repeat_rounds_wrong",
             lambda d: d["graph"].update(multi_repeat_rounds=A.PREFILL_REPEATS - 1)),
            ("cached_multi_repeat_parity_false",
             lambda d: d["cached"].update(multi_repeat_parity=False)),
            ("cached_multi_repeat_rounds_wrong",
             lambda d: d["cached"].update(multi_repeat_rounds=A.PREFILL_REPEATS - 1)),
        ]
        for name, mut in bad:
            d = copy.deepcopy(g)
            mut(d)
            self.assertFalse(A.validate_gate_receipt_obj(d)[0], name)

    def test_probe_receipt_roundtrip(self):
        M = 13
        P = A.PROMPT_COUNT
        tokens = A.TOTAL_TOKENS
        raw = {
            "kind": "exl3_lfm3_graph_replay_cached_prefill_perf_r20_probe", "ok": True, "checks": 90, "failed": 0,
            "error": "",
            "selection": {"prompt_lengths": list(A.PROMPT_LENGTHS), "total_prompt_tokens": A.TOTAL_PROMPT_TOKENS, "prompt_count": P,
                          "multi_shape": True, "shape_cycle": A.SHAPE_CYCLE,
                          "shape_lengths": list(A.PROMPT_LENGTHS), "shape_cache": True,
                          "shape_cache_rehash_parity": True,
                          "batch_prompt_family": True,
                          "batch_prompt_layout": True,
                          "batch_prompt_offsets": list(A.BATCH_PROMPT_OFFSETS),
                          "batch_prompt_base_sha256s": list(A.BATCH_PROMPT_BASE_SHA256S),
                          "prefill_repeats": A.PREFILL_REPEATS,
                          "replay_repeats": A.REPLAY_REPEATS, "matrices": M},
            "prompts": [list(p) for p in A.PERF_PROMPTS],
            "batch_prompt": {"ok": True, "prompt_count": P, "base_family_count": P,
                             "base_sha256s": list(A.BATCH_PROMPT_BASE_SHA256S),
                             "batch_prompt_layout": True,
                             "multi_shape": True, "shape_cycle": A.SHAPE_CYCLE,
                             "shape_lengths": list(A.PROMPT_LENGTHS),
                             "shape_cycle_order_ok": True, "shape_cache_rehash_parity": True,
                             "batch_prompt_family": True, "no_prefix_sharing": True,
                             "batch_prompt_distinct": True, "eager_batch_prompt_distinct": True,
                             "graph_batch_prompt_distinct": True, "cached_batch_prompt_distinct": True,
                             "cached_graph_batch_prompt_distinct": True},
            "setup_s": 1.0, "threads": 8,
            "setup": {"threads": 8, "setup_s": 1.0, "host_pack_load_s": 0.4, "device_load_s": 0.4,
                      "scheduled_blobs_resolved": M, "scheduled_blob_bytes": 1000,
                      "scheduled_blob_max_bytes": 100, "prepare_zone_ok": True},
            "graph": {
                "ok": True, "capture_safe": True, "node_cap": A.NODE_CAP,
                "hang_guard_nodes": A.HANG_GUARD_NODES, "chunk_target": A.CHUNK_TARGET,
                "planned_nodes": (A.DEQUANT_NODES + A.GEMM_NODES) * M * A.SHAPE_CYCLE,
            "planned_chunks": A.SHAPE_CYCLE,
                "captured_nodes": 4 * M, "nodes_within_cap": True, "node_guard_ok": True,
                "graph_nodes_query_ok": True, "graph_instantiate_ok": True,
                "pointer_stability_verified": True, "scheduled_blobs_ok": True,
                "eager_vs_replay_bitwise": True, "replay_repeat_bitwise": True,
                "eager_repeat_bitwise": True, "replay_repeats": A.REPLAY_REPEATS, "elapsed_s": 0.2,
                "multi_repeat_parity": True, "multi_repeat_rounds": A.PREFILL_REPEATS,
                "capture_zone": {"host_ops_inside_capture": 0, "capture_ops_refused_all": True,
                                 "capture_safe": True},
                "hooks": {"eager_dequant_calls": 2 * A.SHAPE_CYCLE * M,
                          "eager_gemm_calls": 2 * A.SHAPE_CYCLE * M,
                          "capture_dequant_calls": A.SHAPE_CYCLE * M,
                          "capture_gemm_calls": A.SHAPE_CYCLE * M,
                          "replay_dequant_calls": 0, "replay_gemm_calls": 0,
                          "rehash_capture_dequant_calls": A.SHAPE_CYCLE * M,
                          "rehash_capture_gemm_calls": A.SHAPE_CYCLE * M,
                          "rehash_replay_dequant_calls": 0, "rehash_replay_gemm_calls": 0},
                "shape_cache": shape_cache_block(M, (A.DEQUANT_NODES + A.GEMM_NODES) * M),
            },
            "parity": {"matrices": M, "prompt_count": P, "prompt_lengths": list(A.PROMPT_LENGTHS),
                       "tokens": A.TOTAL_PROMPT_TOKENS, "total_tokens": A.TOTAL_PROMPT_TOKENS, "max_rel": 0.0, "tolerance": 2e-2,
                       "finite": True, "repeat_bitwise": True, "eager_vs_replay_bitwise": True,
                       "replay_repeat_bitwise": True, "eager_repeat_bitwise": True,
                       "dequant_once": True, "dequant_calls_per_matrix_per_pass": 1,
                       "gemm_calls_per_matrix_per_pass": 1},
            "cached": cached_block(M, tokens),
            "measure": {"prompt_lengths": list(A.PROMPT_LENGTHS), "total_prompt_tokens": A.TOTAL_PROMPT_TOKENS, "prompt_count": P,
                        "shape_cycle": A.SHAPE_CYCLE, "total_forwards": A.TOTAL_FORWARDS,
                        "prefill_repeats": A.PREFILL_REPEATS,
                        "tokens": tokens, "eager_s": 1.0, "graph_replay_s": 0.9,
                        "eager_tok_s": tokens / 1.0, "graph_replay_tok_s": tokens / 0.9,
                        "speedup": (tokens / 0.9) / (tokens / 1.0),
                        "min_speedup": A.MIN_SPEEDUP, "speedup_ok": True, "throughput_ok": True,
                        "eager_dequant_calls": M * A.TOTAL_FORWARDS,
                        "eager_gemm_calls": M * A.TOTAL_FORWARDS,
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
