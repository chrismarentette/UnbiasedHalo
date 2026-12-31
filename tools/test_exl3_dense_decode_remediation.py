#!/usr/bin/env python3
"""Lightweight tests for tools/exl3_dense_decode_remediation.py + frozen PREREG (card f2aff8; no compile/GPU)."""
import copy
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOL = os.path.join(ROOT, "tools", "exl3_dense_decode_remediation.py")
PROBE = os.path.join(ROOT, "tools", "exl3_dense_decode_remediation_probe.cu")
DRIVER = os.path.join(ROOT, "tools", "exl3_dense_decode_remediation_prereg.py")
PHASE = os.path.join(ROOT, "tools", "exl3_dense_decode_remediation_phase.py")
sys.path.insert(0, os.path.join(ROOT, "tools"))
import exl3_lfm3_realprefill as B  # noqa: E402
import exl3_dense_decode_remediation as A  # noqa: E402


def good_receipt():
    M = 13
    exp_p = M * A.PREFILL_REPEATS
    exp_d = M * A.DECODE_STEPS
    decode = {
        "baseline_s": 1.0, "dense_bf16_s": 0.5, "cached_fp16_s": 0.52, "fused_s": 0.6,
        "baseline_tok_s": 1.54, "dense_bf16_tok_s": 14.85, "cached_fp16_tok_s": 14.2,
        "fused_tok_s": 9.0, "steps": A.DECODE_STEPS,
        "baseline_dequant_calls": exp_d, "baseline_gemm_calls": exp_d,
        "dense_bf16_gemm_calls": exp_d, "cached_fp16_gemm_calls": exp_d,
        "cache_materialize_dequant_calls": M, "cache_decode_dequant_calls": 0,
        "fused_gemv_calls": exp_d, "fused_dequant_calls": 0,
    }
    return {
        "ok": True, "gate": A.EXPECTED_GATE,
        "model_config": {"model_type": "lfm3", "n_embd": 128, "q_dim": 128, "kv_dim": 128, "n_ff": 128,
                         "num_hidden_layers": 2},
        "fixed_prompt": {"text": A.FIXED_PROMPT_TEXT, "ids": list(A.FIXED_PROMPT_IDS),
                         "length": len(A.FIXED_PROMPT_IDS), "sha256": "0" * 64},
        "perf_prompt": {"text": A.FIXED_PROMPT_TEXT, "ids": list(A.FIXED_PROMPT_IDS),
                        "ids_sha256": "0" * 64, "pp_tokens": A.PP_TOKENS,
                        "prefill_repeats": A.PREFILL_REPEATS, "decode_steps": A.DECODE_STEPS,
                        "parity_tokens": A.PARITY_TOKENS, "fused_parity_tokens": A.FUSED_PARITY_TOKENS,
                        "prompt_sha256": A.PERF_PROMPT_SHA256, "prompt_len": len(A.PERF_PROMPT_IDS)},
        "pack_sha256": "0" * 64, "selection_sha256": "0" * 64,
        "perf": {
            "ok": True, "mode": "MEASURE", "isolation_verified": True,
            "setup_s": 1.5, "threads": 8, "matrices": M,
            "load": {"exl3_s": 1.0, "dense_bf16_s": 2.0, "dense_f16_s": 2.1,
                     "exl3_blob_bytes": 1000, "dense_bf16_bytes": 4000, "dense_f16_bytes": 4000},
            "prefill": {"baseline_s": 1.0, "dense_bf16_s": 0.5, "cached_fp16_s": 0.52,
                        "baseline_tok_s": 100.0, "dense_bf16_tok_s": 200.0, "cached_fp16_tok_s": 190.0,
                        "tokens": A.PP_TOKENS * A.PREFILL_REPEATS, "repeats": A.PREFILL_REPEATS,
                        "baseline_dequant_calls": exp_p, "baseline_gemm_calls": exp_p,
                        "dense_bf16_gemm_calls": exp_p, "cached_fp16_gemm_calls": exp_p,
                        "cached_dequant_calls": 0},
            "decode": decode,
            "decision": {"cached_min_ratio": A.CACHED_MIN_RATIO, "cached_ratio": 14.2 / 14.85,
                         "cached_gate_ok": True, "cached_vs_baseline": 14.2 / 1.54,
                         "fused_min_tok_s": A.FUSED_MIN_TOK_S, "fused_gate_ok": True,
                         "fused_vs_baseline": 9.0 / 1.54},
            "arm_parity": {"matrices": M, "tokens": A.PARITY_TOKENS, "max_rel": 0.0, "tolerance": 2e-2,
                           "finite": True, "repeat_bitwise": True,
                           "cached_max_rel": 0.0, "cached_finite": True, "cached_repeat_bitwise": True,
                           "fused_tokens": A.FUSED_PARITY_TOKENS, "fused_max_rel": 0.0,
                           "fused_tolerance": 2e-2, "fused_finite": True, "fused_repeat_bitwise": True},
            "probe": {"ok": True, "rc": 0, "checks": 50, "failed": 0},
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
            "driver_owned": True, "phase_scope": "measure_only", "isolation_verified": True,
            "cleanup_verified": True, "hud_paused": True, "hud_restored": True,
            "enter_rc": 0, "status_rc": 0, "targets_clear": True, "hud_stop_rc": 0,
            "exit_rc": 0, "hud_start_rc": 0,
            "stopped_services": ["open-webui", "cookiegate.service"],
            "psi_max": 0.1, "window_ack": "GO-f2aff8-test", "utc": "2026-12-31T18:00:00Z",
        },
        "switches": {"pass": True, "registered": 852, "ceiling": 852},
        "doc_citations": {"pass": True},
        "prevalidation": {"ok": True, "admission_ready": True, "compile_mode": "full_compile",
                          "script_sha256": "0" * 64},
        "gpu_gate_receipt": {"exit_code": 0, "samples_n": 20, "psi_mem_avg10_max": 0.1,
                             "mem_available_min_gib": 50.0, "gpu_busy_pct": {"mean": 55.0},
                             "gpu_active_ratio": 0.9, "flags": []},
        "outer_gpu_gate_receipt": f"{A.EXPECTED_GATE}--driver-all.json",
        "outer_gpu_gate_receipt_role": "non_measured_outer_wrapper_build_plus_measure_not_floor_gated",
    }


class DecodeRemediationTests(unittest.TestCase):
    def test_frozen_constants_and_prereg(self):
        self.assertEqual(A.FIXED_PROMPT_IDS, [597, 5205, 302, 3980, 355])
        self.assertEqual(A.PP_TOKENS, 250)
        self.assertEqual(A.PREFILL_REPEATS, 16)
        self.assertEqual(A.DECODE_STEPS, 128)
        self.assertEqual(A.PARITY_TOKENS, 8)
        self.assertEqual(A.FUSED_PARITY_TOKENS, 1)
        self.assertEqual(A.LOGITS_REL_TOL, 1e-3)
        self.assertEqual(A.GEMM_REL_TOL, 2e-2)
        self.assertEqual(A.CACHED_MIN_RATIO, 0.85)
        self.assertEqual(A.FUSED_MIN_TOK_S, 8.0)
        self.assertEqual(A.sha256_text(json.dumps(A.PERF_PROMPT_IDS)), A.PERF_PROMPT_SHA256)
        self.assertEqual(len(A.RUNTIME_NEGCTLS), 14)
        self.assertEqual(len(A.PLANTED_NEGCTLS), 5)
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
        for marker in ("hipblasGemmEx", "device_dequant_hook", "launch_wave32_gemv", "dense_f16_cache_v1",
                       "cache_decode_dequant_calls", "fused_gemv_calls", "std::thread",
                       "hardware_concurrency", "setup_s"):
            self.assertIn(marker, src, marker)

    def test_fixture_selection_deterministic(self):
        with tempfile.TemporaryDirectory() as td:
            pack = B.build_fixture_pack(pathlib.Path(td), seed=1234)
            s1 = A.select_pack(pack)
            s2 = A.select_pack(pack)
            self.assertEqual(s1["pack_sha256"], s2["pack_sha256"])
            self.assertEqual(s1["selection_manifest_sha256"], s2["selection_manifest_sha256"])
            self.assertEqual(s1["matrix_count"], 13)
            self.assertEqual(s1["perf_prompt"]["pp_tokens"], 250)
            self.assertEqual(s1["perf_prompt"]["fused_parity_tokens"], 1)
            self.assertEqual(s1["perf_prompt"]["prompt_sha256"], A.PERF_PROMPT_SHA256)
            self.assertIn("fused_parity_tokens 1", s1["selection_manifest"])
            out = subprocess.run([sys.executable, TOOL, "--phase", "dry-run", "--pack", str(pack)],
                                 capture_output=True, text=True, check=True)
            dr = json.loads(out.stdout)
            self.assertTrue(dr["selection_probe"]["ok"])
            self.assertEqual(dr["selection_probe"]["matrix_count"], 13)

    def test_driver_dry_run(self):
        out = subprocess.run([sys.executable, DRIVER, "--dry-run"], capture_output=True, text=True, check=True)
        plan = json.loads(out.stdout)
        self.assertEqual(plan["gate"], A.EXPECTED_GATE)
        self.assertEqual(plan["stages"], ["build", "parity", "planted", "measure", "gate"])
        self.assertEqual(plan["isolation_boundary"]["scope"], "measure_only")
        self.assertEqual(plan["isolation_boundary"]["env_marker"], "EXL3_DECODE_ISOLATED=1")

    def test_validator_roundtrip_and_negctls(self):
        g = good_receipt()
        self.assertTrue(A.validate_gate_receipt_obj(g)[0], A.validate_gate_receipt_obj(g)[1])
        np = copy.deepcopy(g)
        np["numeric_parity"].update(token_parity=False, accept_mode="logits_rel", logits_rel=1e-3)
        self.assertTrue(A.validate_gate_receipt_obj(np)[0])
        lr0 = copy.deepcopy(g)
        lr0["numeric_parity"].update(token_parity=False, accept_mode="logits_rel", logits_rel=0.0)
        self.assertTrue(A.validate_gate_receipt_obj(lr0)[0])
        muts = [
            lambda d: d.update(ok=False),
            lambda d: d.update(gate="wrong"),
            lambda d: d["perf"].update(mode="FUNCTIONAL"),
            lambda d: d["perf"].update(matrices=0),
            lambda d: d["perf"].update(setup_s=0.0),
            lambda d: d["perf"].update(threads=0),
            lambda d: d["perf"]["load"].update(exl3_s=0.0),
            lambda d: d["perf"]["load"].update(dense_f16_s=-1.0),
            lambda d: d["perf"]["prefill"].update(cached_fp16_tok_s=0.0),
            lambda d: d["perf"]["prefill"].update(cached_dequant_calls=1),
            lambda d: d["perf"]["decode"].update(baseline_dequant_calls=1),
            lambda d: d["perf"]["decode"].update(cached_fp16_gemm_calls=1),
            lambda d: d["perf"]["decode"].update(fused_gemv_calls=1),
            lambda d: d["perf"]["decode"].update(cache_decode_dequant_calls=1),
            lambda d: d["perf"]["decode"].update(fused_dequant_calls=1),
            lambda d: d["perf"]["decode"].update(cache_materialize_dequant_calls=3),
            lambda d: d["perf"]["decode"].update(cached_fp16_tok_s=12.0),  # ratio < 0.85
            lambda d: d["perf"]["decode"].update(fused_tok_s=7.9),
            lambda d: d["perf"]["decision"].update(cached_gate_ok=False),
            lambda d: d["perf"]["decision"].update(fused_gate_ok=False),
            lambda d: d["perf"]["decision"].update(cached_ratio=0.5),
            lambda d: d["perf"]["arm_parity"].update(max_rel=0.03),
            lambda d: d["perf"]["arm_parity"].update(cached_max_rel=0.03),
            lambda d: d["perf"]["arm_parity"].update(fused_max_rel=0.03),
            lambda d: d["perf"]["arm_parity"].update(fused_max_rel=float("inf")),
            lambda d: d["perf"]["arm_parity"].update(repeat_bitwise=False),
            lambda d: d["perf"]["arm_parity"].update(cached_repeat_bitwise=False),
            lambda d: d["perf"]["arm_parity"].update(fused_repeat_bitwise=False),
            lambda d: d["perf"]["arm_parity"].update(fused_tokens=8),
            lambda d: d["perf"]["probe"].update(rc=1),
            lambda d: d["perf"]["probe_negctls"].update(ok=False),
            lambda d: d["perf"]["probe_negctls"].update(runtime=[]),
            lambda d: d["perf"]["probe_negctls"].update(planted=[]),
            lambda d: d["perf"]["probe_negctls"]["planted"][0].update(rc=0),
            lambda d: d["numeric_parity"].update(token_parity=False, accept_mode="logits_rel", logits_rel=0.002),
            lambda d: d["numeric_parity"].update(token_parity=False, accept_mode="token_parity", logits_rel=1e-4),
            lambda d: d["numeric_parity"].update(repeat_bitwise=False),
            lambda d: d["numeric_parity"].update(dequant_calls=2),
            lambda d: d["numeric_parity"]["probe_negctls"]["runtime"][0].update(name="bogus_name"),
            lambda d: d["numeric_parity"]["probe_negctls"]["planted"][0].update(name="bogus_planted"),
            lambda d: d.update(isolation_verified=False),
            lambda d: d["perf"].update(isolation_verified=False),
            lambda d: d.pop("isolation"),
            lambda d: d["isolation"].update(cleanup_verified=False),
            lambda d: d["isolation"].update(phase_scope="build_plus_measure"),
            lambda d: d["isolation"].update(psi_max=6.0),
            lambda d: d["isolation"].update(window_ack=""),
            lambda d: d.update(outer_gpu_gate_receipt_role="floor_gated"),
            lambda d: d["numeric_parity"].update(pack_sha256="1" * 64),
            lambda d: d["numeric_parity"].update(finite_exl3=False),
            lambda d: d["perf_prompt"].update(pp_tokens=100),
            lambda d: d["perf_prompt"].update(fused_parity_tokens=2),
            lambda d: d["fixed_prompt"].update(ids=[1, 2, 3]),
            lambda d: d.update(pack_sha256="bad"),
            lambda d: d["gpu_gate_receipt"].update(gpu_busy_pct={"mean": 10.0}),
            lambda d: d["gpu_gate_receipt"].update(gpu_active_ratio=0.1),
            lambda d: d["gpu_gate_receipt"].update(flags=["LOW_GPU_UTIL"]),
            lambda d: d["gpu_gate_receipt"].update(psi_mem_avg10_max=6.0),
            lambda d: d["switches"].update(registered=853),
            lambda d: d["doc_citations"].update({"pass": False}),
            lambda d: d["prevalidation"].update(admission_ready=False),
            lambda d: d["prevalidation"].update(compile_mode="lightweight_node3_prevalidation"),
            lambda d: d.pop("outer_gpu_gate_receipt"),
            lambda d: d["perf"]["decode"].update(baseline_tok_s=float("nan")),
            lambda d: d["perf"]["decode"].update(fused_tok_s=None),
        ]
        for i, mut in enumerate(muts):
            d = copy.deepcopy(g)
            mut(d)
            ok, errs = A.validate_gate_receipt_obj(d)
            self.assertFalse(ok, f"mutation {i} unexpectedly accepted")

    def test_validate_probe_obj_roundtrip(self):
        raw = {
            "kind": "exl3_dense_decode_remediation_probe", "ok": True, "checks": 50, "failed": 0, "error": "",
            "setup_s": 1.0, "threads": 8,
            "setup": {"dense_cache": {"bf16": {"hit": True, "saved": False, "write_s": 0.0, "key": "0" * 16},
                                      "f16": {"hit": True, "saved": False, "write_s": 0.0, "key": "0" * 16}}},
            "selection": {"pp_tokens": A.PP_TOKENS, "prefill_repeats": A.PREFILL_REPEATS,
                          "decode_steps": A.DECODE_STEPS, "parity_tokens": A.PARITY_TOKENS,
                          "fused_parity_tokens": A.FUSED_PARITY_TOKENS, "matrices": 13},
            "load": {"exl3_s": 1.0, "dense_bf16_s": 1.0, "dense_f16_s": 1.0, "exl3_blob_bytes": 10,
                     "dense_bf16_bytes": 20, "dense_f16_bytes": 20},
            "prefill": {"baseline_s": 1.0, "dense_bf16_s": 1.0, "cached_fp16_s": 1.0,
                        "baseline_tok_s": 1.0, "dense_bf16_tok_s": 1.0, "cached_fp16_tok_s": 1.0,
                        "tokens": A.PP_TOKENS * A.PREFILL_REPEATS, "repeats": A.PREFILL_REPEATS,
                        "baseline_dequant_calls": 13 * A.PREFILL_REPEATS,
                        "baseline_gemm_calls": 13 * A.PREFILL_REPEATS,
                        "dense_bf16_gemm_calls": 13 * A.PREFILL_REPEATS,
                        "cached_fp16_gemm_calls": 13 * A.PREFILL_REPEATS, "cached_dequant_calls": 0},
            "decode": {"baseline_s": 1.0, "dense_bf16_s": 1.0, "cached_fp16_s": 1.0, "fused_s": 1.0,
                       "baseline_tok_s": 1.0, "dense_bf16_tok_s": 10.0, "cached_fp16_tok_s": 9.0,
                       "fused_tok_s": 8.0, "steps": A.DECODE_STEPS,
                       "baseline_dequant_calls": 13 * A.DECODE_STEPS,
                       "baseline_gemm_calls": 13 * A.DECODE_STEPS,
                       "dense_bf16_gemm_calls": 13 * A.DECODE_STEPS,
                       "cached_fp16_gemm_calls": 13 * A.DECODE_STEPS,
                       "cache_materialize_dequant_calls": 0, "cache_decode_dequant_calls": 0,
                       "fused_gemv_calls": 13 * A.DECODE_STEPS, "fused_dequant_calls": 0},
            "decision": {"cached_min_ratio": 0.85, "cached_ratio": 0.9, "cached_gate_ok": True,
                         "cached_vs_baseline": 9.0, "fused_min_tok_s": 8.0, "fused_gate_ok": True,
                         "fused_vs_baseline": 8.0},
            "arm_parity": {"matrices": 13, "tokens": 8, "max_rel": 0.0, "tolerance": 0.02, "finite": True,
                           "repeat_bitwise": True, "cached_max_rel": 0.0, "cached_finite": True,
                           "cached_repeat_bitwise": True, "fused_tokens": 1, "fused_max_rel": 0.0,
                           "fused_tolerance": 0.02, "fused_finite": True, "fused_repeat_bitwise": True},
            "negctls": {"ok": True, "cases": [{"name": n, "ok": True} for n in A.RUNTIME_NEGCTLS]},
        }
        ok, errs = A.validate_probe_obj(raw)
        self.assertTrue(ok, errs)
        bad = copy.deepcopy(raw)
        bad["decode"]["cache_decode_dequant_calls"] = 1
        self.assertFalse(A.validate_probe_obj(bad)[0], "cross-step cache counter negctl not detected")
        bad2 = copy.deepcopy(raw)
        bad2["setup"]["dense_cache"]["f16"]["hit"] = False
        # hit=false requires cache_materialize_dequant_calls == M
        self.assertFalse(A.validate_probe_obj(bad2)[0])
        bad3 = copy.deepcopy(raw)
        bad3["decision"]["cached_gate_ok"] = False
        self.assertFalse(A.validate_probe_obj(bad3)[0])


if __name__ == "__main__":
    unittest.main()
