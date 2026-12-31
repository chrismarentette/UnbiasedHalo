#!/usr/bin/env python3
"""Lightweight tests for tools/exl3_lfm3_realprefill_perf.py + frozen PREREG (card 45513a; no compile/GPU/weights)."""
import copy
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOL = os.path.join(ROOT, "tools", "exl3_lfm3_realprefill_perf.py")
PROBE = os.path.join(ROOT, "tools", "exl3_lfm3_realprefill_perf_probe.cu")
PARITY_PROBE = os.path.join(ROOT, "tools", "exl3_lfm3_realprefill_perf_parity_probe.cpp")
DRIVER = os.path.join(ROOT, "tools", "exl3_lfm3_realprefill_perf_prereg.py")
PHASE = os.path.join(ROOT, "tools", "exl3_lfm3_realprefill_perf_phase.py")
sys.path.insert(0, os.path.join(ROOT, "tools"))
import exl3_lfm3_realprefill as B  # noqa: E402
import exl3_lfm3_realprefill_perf as A  # noqa: E402
import exl3_pack as X  # noqa: E402


def good_receipt():
    M = 13
    return {
        "ok": True, "gate": A.EXPECTED_GATE,
        "model_config": {"model_type": "lfm3", "n_embd": 128, "q_dim": 128, "kv_dim": 128, "n_ff": 128,
                         "num_hidden_layers": 2},
        "fixed_prompt": {"text": A.FIXED_PROMPT_TEXT, "ids": list(A.FIXED_PROMPT_IDS),
                         "length": len(A.FIXED_PROMPT_IDS), "sha256": "0" * 64},
        "perf_prompt": {"text": A.FIXED_PROMPT_TEXT, "ids": list(A.FIXED_PROMPT_IDS),
                        "ids_sha256": "0" * 64, "pp_tokens": A.PP_TOKENS,
                        "prefill_repeats": A.PREFILL_REPEATS, "decode_steps": A.DECODE_STEPS,
                        "parity_tokens": A.PARITY_TOKENS, "prompt_sha256": A.PERF_PROMPT_SHA256,
                        "prompt_len": len(A.PERF_PROMPT_IDS)},
        "pack_sha256": "0" * 64, "selection_sha256": "0" * 64,
        "perf": {
            "ok": True, "mode": "MEASURE", "isolation_verified": True,
            "setup_s": 1.5, "threads": 8, "matrices": M,
            "load": {"exl3_s": 1.0, "dense_bf16_s": 2.0, "exl3_blob_bytes": 1000, "dense_bf16_bytes": 4000},
            "prefill": {"exl3_s": 1.0, "dense_bf16_s": 0.5, "exl3_tok_s": 100.0, "dense_bf16_tok_s": 200.0,
                        "tokens": A.PP_TOKENS * A.PREFILL_REPEATS, "repeats": A.PREFILL_REPEATS,
                        "dequant_calls": M * A.PREFILL_REPEATS, "gemm_calls_exl3": M * A.PREFILL_REPEATS,
                        "gemm_calls_dense_bf16": M * A.PREFILL_REPEATS},
            "decode": {"exl3_s": 1.0, "dense_bf16_s": 0.5, "exl3_tok_s": 10.0, "dense_bf16_tok_s": 20.0,
                       "steps": A.DECODE_STEPS, "dequant_calls": M * A.DECODE_STEPS,
                       "gemm_calls_exl3": M * A.DECODE_STEPS, "gemm_calls_dense_bf16": M * A.DECODE_STEPS},
            "arm_parity": {"matrices": M, "tokens": A.PARITY_TOKENS, "max_rel": 0.0, "tolerance": 2e-2,
                           "finite": True, "repeat_bitwise": True, "dequant_once": True,
                           "dequant_calls_per_forward": M, "gemm_calls_per_forward": M},
            "probe": {"ok": True, "rc": 0, "checks": 30, "failed": 0},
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
            "psi_max": 0.1, "window_ack": "GO-45513a-test", "utc": "2026-12-31T10:00:00Z",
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


class RealPrefillPerfTests(unittest.TestCase):
    def test_frozen_constants_and_prereg(self):
        self.assertEqual(A.FIXED_PROMPT_IDS, [597, 5205, 302, 3980, 355])
        self.assertEqual(A.PP_TOKENS, 250)
        self.assertEqual(A.PREFILL_REPEATS, 16)
        self.assertEqual(A.DECODE_STEPS, 128)
        self.assertEqual(A.PARITY_TOKENS, 8)
        self.assertEqual(A.LOGITS_REL_TOL, 1e-3)
        self.assertEqual(A.GEMM_REL_TOL, 2e-2)
        self.assertEqual(A.GPU_FLOOR_MEAN_PCT, 20.0)
        self.assertEqual(A.sha256_text(json.dumps(A.PERF_PROMPT_IDS)), A.PERF_PROMPT_SHA256)
        self.assertEqual(len(A.RUNTIME_NEGCTLS), 12)
        self.assertEqual(len(A.PLANTED_NEGCTLS), 4)
        plan = A.dry_run_plan()
        self.assertEqual(plan["gate"], A.EXPECTED_GATE)
        self.assertEqual(plan["perf_prompt"]["sha256"], A.PERF_PROMPT_SHA256)
        self.assertTrue(plan["prereg"]["frozen_hashes_ok"], plan["prereg"]["errors"])
        for rel in A.BASELINE_FILES:
            self.assertEqual(len(plan["baseline_sha256"][rel] or ""), 64, rel)

    def test_probe_contains_named_negctls(self):
        src = pathlib.Path(PROBE).read_text()
        for n in A.RUNTIME_NEGCTLS:
            self.assertIn(f'"{n}"', src, n)
        for n in A.PLANTED_NEGCTLS:
            self.assertIn(n, src, n)
        self.assertIn("hipblasGemmEx", src)
        self.assertIn("device_dequant_hook", src)

    def test_fixture_selection_deterministic(self):
        with tempfile.TemporaryDirectory() as td:
            pack = B.build_fixture_pack(pathlib.Path(td), seed=1234)
            s1 = A.select_pack(pack)
            s2 = A.select_pack(pack)
            self.assertEqual(s1["pack_sha256"], s2["pack_sha256"])
            self.assertEqual(s1["selection_manifest_sha256"], s2["selection_manifest_sha256"])
            self.assertEqual(s1["matrix_count"], 13)
            self.assertEqual(s1["perf_prompt"]["pp_tokens"], 250)
            self.assertEqual(s1["perf_prompt"]["prompt_sha256"], A.PERF_PROMPT_SHA256)
            self.assertEqual(len(s1["perf_prompt"]["ids"]), 5)
            out = subprocess.run([sys.executable, TOOL, "--phase", "dry-run", "--pack", str(pack)],
                                 capture_output=True, text=True, check=True)
            dr = json.loads(out.stdout)
            self.assertTrue(dr["selection_probe"]["ok"])
            self.assertEqual(dr["selection_probe"]["matrix_count"], 13)

    def test_validator_roundtrip_and_negctls(self):
        g = good_receipt()
        self.assertTrue(A.validate_gate_receipt_obj(g)[0])
        np = copy.deepcopy(g)
        np["numeric_parity"].update(token_parity=False, accept_mode="logits_rel", logits_rel=1e-3)
        self.assertTrue(A.validate_gate_receipt_obj(np)[0])
        muts = [
            lambda d: d.update(ok=False),
            lambda d: d.update(gate="wrong"),
            lambda d: d["perf"].update(mode="FUNCTIONAL"),
            lambda d: d["perf"].update(matrices=0),
            lambda d: d["perf"]["load"].update(exl3_s=0.0),
            lambda d: d["perf"]["load"].update(dense_bf16_s=-1.0),
            lambda d: d["perf"]["prefill"].update(exl3_tok_s=0.0),
            lambda d: d["perf"]["prefill"].update(dequant_calls=1),
            lambda d: d["perf"]["decode"].update(steps=10),
            lambda d: d["perf"]["decode"].update(gemm_calls_exl3=1),
            lambda d: d["perf"]["arm_parity"].update(max_rel=0.03),
            lambda d: d["perf"]["arm_parity"].update(repeat_bitwise=False),
            lambda d: d["perf"]["arm_parity"].update(dequant_once=False),
            lambda d: d["perf"]["probe"].update(rc=1),
            lambda d: d["perf"]["probe_negctls"].update(ok=False),
            lambda d: d["perf"]["probe_negctls"].update(runtime=[]),
            lambda d: d["perf"]["probe_negctls"].update(planted=[]),
            lambda d: d["perf"]["probe_negctls"]["planted"][0].update(rc=0),
            lambda d: d["numeric_parity"].update(token_parity=False, accept_mode="logits_rel", logits_rel=0.002),
            lambda d: d["numeric_parity"].update(token_parity=False, accept_mode="token_parity", logits_rel=1e-4),
            lambda d: d["numeric_parity"]["probe_negctls"]["runtime"][0].update(name="bogus_name"),
            lambda d: d["numeric_parity"]["probe_negctls"]["planted"][0].update(name="bogus_planted"),
            lambda d: d.update(isolation_verified=False),
            lambda d: d["perf"].update(isolation_verified=False),
            lambda d: d["perf"].update(setup_s=0.0),
            lambda d: d["perf"].update(setup_s=float("nan")),
            lambda d: d["perf"].update(threads=0),
            lambda d: d.pop("isolation"),
            lambda d: d["isolation"].update(isolation_verified=False),
            lambda d: d["isolation"].update(cleanup_verified=False),
            lambda d: d["isolation"].update(hud_paused=False),
            lambda d: d["isolation"].update(hud_restored=False),
            lambda d: d["isolation"].update(phase_scope="build_plus_measure"),
            lambda d: d["isolation"].update(driver_owned=False),
            lambda d: d["isolation"].update(targets_clear=False),
            lambda d: d["isolation"].update(enter_rc=1),
            lambda d: d["isolation"].update(exit_rc=1),
            lambda d: d["isolation"].update(hud_stop_rc=1),
            lambda d: d["isolation"].update(hud_start_rc=1),
            lambda d: d["isolation"].update(stopped_services="none"),
            lambda d: d["isolation"].update(psi_max=6.0),
            lambda d: d["isolation"].update(window_ack=""),
            lambda d: d.update(outer_gpu_gate_receipt_role="floor_gated"),
            lambda d: d.pop("outer_gpu_gate_receipt_role"),
            lambda d: d["numeric_parity"].update(repeat_bitwise=False),
            lambda d: d["numeric_parity"].update(logits_rel=float("nan")),
            lambda d: d["numeric_parity"].update(pack_sha256="1" * 64),
            lambda d: d["numeric_parity"].update(dequant_calls=2),
            lambda d: d["numeric_parity"].update(finite_exl3=False),
            lambda d: d["numeric_parity"]["probe_negctls"].update(ok=False),
            lambda d: d["numeric_parity"]["probe_negctls"].update(planted=[]),
            lambda d: d["perf_prompt"].update(pp_tokens=100),
            lambda d: d["perf_prompt"].update(prompt_sha256="2" * 64),
            lambda d: d["fixed_prompt"].update(ids=[1, 2, 3]),
            lambda d: d.update(pack_sha256="bad"),
            lambda d: d.update(selection_sha256="bad"),
            lambda d: d["switches"].update(registered=853),
            lambda d: d["doc_citations"].update({"pass": False}),
            lambda d: d["prevalidation"].update(admission_ready=False),
            lambda d: d["prevalidation"].update(compile_mode="lightweight_node3_prevalidation"),
            lambda d: d["gpu_gate_receipt"].update(psi_mem_avg10_max=6.0),
            lambda d: d["gpu_gate_receipt"].update(mem_available_min_gib=1.0),
            lambda d: d["gpu_gate_receipt"].update(gpu_busy_pct={"mean": 10.0}),
            lambda d: d["gpu_gate_receipt"].update(gpu_active_ratio=0.1),
            lambda d: d["gpu_gate_receipt"].update(flags=["LOW_GPU_UTIL"]),
            lambda d: d.pop("outer_gpu_gate_receipt"),
            lambda d: d.update(outer_gpu_gate_receipt="wrong.json"),
        ]
        for i, m in enumerate(muts):
            d = copy.deepcopy(g)
            m(d)
            ok, _ = A.validate_gate_receipt_obj(d)
            self.assertFalse(ok, f"mutation {i} accepted")

    def test_probe_validator_and_gate_truncated(self):
        raw = {
            "kind": "exl3_lfm3_realprefill_perf_probe", "ok": True, "checks": 30, "failed": 0, "error": "",
            "setup_s": 1.5, "threads": 8,
            "setup": {"threads": 8, "setup_s": 1.5, "host_pack_load_s": 0.7, "device_load_s": 0.3,
                      "dense_bf16_load_s": 0.4, "dense_cache_write_s": 0.1,
                      "dense_cache": {"hit": False, "saved": True, "key": "k", "dir": "/tmp"}},
            "selection": {"pp_tokens": 250, "prefill_repeats": 16, "decode_steps": 128, "parity_tokens": 8,
                          "matrices": 13},
            "load": {"exl3_s": 1.0, "dense_bf16_s": 2.0, "exl3_blob_bytes": 1000, "dense_bf16_bytes": 4000},
            "prefill": {"exl3_s": 1.0, "dense_bf16_s": 0.5, "exl3_tok_s": 100.0, "dense_bf16_tok_s": 200.0,
                        "tokens": 4000, "repeats": 16, "dequant_calls": 208, "gemm_calls_exl3": 208,
                        "gemm_calls_dense_bf16": 208},
            "decode": {"exl3_s": 1.0, "dense_bf16_s": 0.5, "exl3_tok_s": 10.0, "dense_bf16_tok_s": 20.0,
                       "steps": 128, "dequant_calls": 1664, "gemm_calls_exl3": 1664,
                       "gemm_calls_dense_bf16": 1664},
            "parity": {"matrices": 13, "tokens": 8, "max_rel": 0.0, "tolerance": 0.02, "finite": True,
                       "repeat_bitwise": True, "dequant_once": True, "dequant_calls_per_forward": 13,
                       "gemm_calls_per_forward": 13},
            "negctls": {"ok": True, "cases": [{"name": n, "ok": True} for n in A.RUNTIME_NEGCTLS]},
        }
        self.assertTrue(A.validate_probe_obj(raw)[0])
        bad = copy.deepcopy(raw)
        bad["parity"]["max_rel"] = 0.05
        self.assertFalse(A.validate_probe_obj(bad)[0])
        bad = copy.deepcopy(raw)
        bad["threads"] = 0
        self.assertFalse(A.validate_probe_obj(bad)[0])
        bad = copy.deepcopy(raw)
        bad["setup_s"] = 0.0
        self.assertFalse(A.validate_probe_obj(bad)[0])
        with tempfile.TemporaryDirectory() as td:
            pack = B.build_fixture_pack(pathlib.Path(td), seed=1234)
            g = good_receipt()
            g["pack_sha256"] = A.sha256_file(pack)
            g["numeric_parity"]["pack_sha256"] = g["pack_sha256"]
            rp = pathlib.Path(td) / "r.json"
            rp.write_text(json.dumps(g))
            p = subprocess.run([sys.executable, TOOL, "--phase", "gate", "--receipt", str(rp), "--pack", str(pack)],
                               capture_output=True, text=True)
            self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
            rp.write_text('{"ok": true, "perf": [')
            p = subprocess.run([sys.executable, TOOL, "--phase", "gate", "--receipt", str(rp)],
                               capture_output=True, text=True)
            self.assertNotEqual(p.returncode, 0)

    def test_missing_and_truncated_pack_refused(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(X.PackError):
                A.select_pack(pathlib.Path(td) / "missing.exl3pack")
            pack = B.build_fixture_pack(pathlib.Path(td), seed=1234)
            trunc = pathlib.Path(td) / "trunc.exl3pack"
            trunc.write_bytes(pack.read_bytes()[:512])
            with self.assertRaises(Exception):
                A.select_pack(trunc)

    def test_parallel_setup_probe_features(self):
        perf_src = pathlib.Path(PROBE).read_text()
        par_src = pathlib.Path(PARITY_PROBE).read_text()
        for src in (perf_src, par_src):
            self.assertIn("std::thread", src)
            self.assertIn("hardware_concurrency", src)
            self.assertIn("setup_s", src)
            self.assertIn("parallel_threads", src)
        self.assertIn("dense_bf16_cache_v1", perf_src)
        self.assertIn("parallel_rows", par_src)
        self.assertIn("parity_dequant_hook", par_src)

    def test_phase_sdk_single_root_no_opt(self):
        src = pathlib.Path(PHASE).read_text()
        self.assertIn("/home/ctmar/rocm/install", src)
        self.assertNotIn("/opt/rocm", src)
        self.assertIn("ROCM_PATH", src)
        self.assertIn("HIPCC", src)
        self.assertIn("-L{sdk_root}/lib", src)
        self.assertIn("-Wl,-rpath,{sdk_root}/lib", src)

    def test_driver_dry_run(self):
        p = subprocess.run([sys.executable, DRIVER, "--dry-run"], capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stderr)
        dp = json.loads(p.stdout)
        self.assertEqual(dp["gate"], A.EXPECTED_GATE)
        self.assertEqual(dp["stages"], ["build", "parity", "planted", "measure", "gate"])
        self.assertEqual(dp["gpu_floor_pct"], 20.0)
        self.assertEqual(set(dp["commands"]), {"build", "parity", "planted", "measure", "gate"})
        self.assertIn("measure", dp["stage_choices"])
        self.assertEqual(dp["isolation_boundary"]["scope"], "measure_only")
        self.assertEqual(dp["isolation_boundary"]["owner"], "driver")
        self.assertEqual(dp["outer_gpu_gate_receipt_role"],
                         "non_measured_outer_wrapper_build_plus_measure_not_floor_gated")
        src = pathlib.Path(PHASE).read_text()
        for m in A.PLANTED_NEGCTLS:
            self.assertIn(m, src, m)


if __name__ == "__main__":
    unittest.main()
