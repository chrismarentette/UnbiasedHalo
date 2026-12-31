#!/usr/bin/env python3
"""Lightweight tests for tools/exl3_lfm3_realprefill.py + frozen PREREG (card 30685a; no compile/GPU/weights)."""
import copy
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOL = os.path.join(ROOT, "tools", "exl3_lfm3_realprefill.py")
PROBE = os.path.join(ROOT, "tools", "exl3_lfm3_realprefill_probe.cpp")
DRIVER = os.path.join(ROOT, "tools", "exl3_lfm3_realprefill_prereg.py")
sys.path.insert(0, os.path.join(ROOT, "tools"))
import exl3_lfm3_realprefill as A  # noqa: E402
import exl3_pack as X  # noqa: E402


def good_receipt():
    return {
        "ok": True, "gate": A.EXPECTED_GATE,
        "model_config": {"model_type": "lfm3", "n_embd": 128, "q_dim": 128, "kv_dim": 128, "n_ff": 128,
                         "num_hidden_layers": 2},
        "fixed_prompt": {"text": A.FIXED_PROMPT_TEXT, "ids": list(A.FIXED_PROMPT_IDS),
                         "length": len(A.FIXED_PROMPT_IDS), "sha256": "0" * 64},
        "pack_sha256": "0" * 64, "graph_sha256": "0" * 64,
        "prefill": {
            "ok": True, "executed": True, "prompt_len": len(A.FIXED_PROMPT_IDS), "vocab_size": 128000,
            "accept_mode": "token_parity", "token_parity": True,
            "logits_rel": 0.0, "logits_max_abs": 0.0, "logits_rel_tol": 1e-3,
            "finite_exl3": True, "finite_bf16": True, "repeat_bitwise": True,
            "matrices": 13, "dequant_calls": 13, "gemm_calls": 13, "scheduled_rows": 4, "expected_matrices": 13,
            "independent_weight_max_rel": 0.0, "independent_weight_tol": 1e-3, "independent_dump_count": 3,
            "independent_head_logits_rel": 0.0, "independent_head_tol": 1e-2,
            "probe_ok": True, "probe_rc": 0, "probe_checks": 33, "probe_failed": 0,
            "tokens_exl3": [1, 2, 3, 4, 5], "tokens_bf16": [1, 2, 3, 4, 5], "tokens_recomputed_match": True,
            "dump_names": ["a", "b", "c"],
            "probe_negctls": {
                "ok": True,
                "runtime": [{"name": n, "ok": True} for n in A.RUNTIME_NEGCTLS],
                "planted": [{"name": n, "rc": 1, "ok": True} for n in A.PLANTED_NEGCTLS],
            },
        },
        "switches": {"pass": True, "registered": 852, "ceiling": 852},
        "doc_citations": {"pass": True},
        "prevalidation": {"ok": True, "admission_ready": True, "compile_mode": "full_compile",
                          "script_sha256": "0" * 64},
        "gpu_gate_receipt": {"exit_code": 0, "samples_n": 2, "psi_mem_avg10_max": 0.1,
                             "mem_available_min_gib": 50.0},
        "outer_gpu_gate_receipt": f"{A.EXPECTED_GATE}--driver-all.json",
    }


class RealPrefillTests(unittest.TestCase):
    def test_frozen_constants_and_prereg(self):
        self.assertEqual(A.FIXED_PROMPT_IDS, [597, 5205, 302, 3980, 355])
        self.assertEqual(A.LOGITS_REL_TOL, 1e-3)
        self.assertEqual(A.DEQUANT_REL_TOL, 1e-3)
        self.assertEqual(A.GEMM_REL_TOL, 2e-2)
        self.assertEqual(A.THRESHOLDS["switches_registered"], 852)
        self.assertEqual(len(A.RUNTIME_NEGCTLS), 13)
        self.assertEqual(len(A.PLANTED_NEGCTLS), 4)
        plan = A.dry_run_plan()
        self.assertEqual(plan["gate"], A.EXPECTED_GATE)
        self.assertEqual(plan["thresholds"]["logits_rel"], 1e-3)
        self.assertTrue(plan["prereg"]["frozen_hashes_ok"], plan["prereg"]["errors"])
        for rel in A.BASELINE_FILES:
            self.assertEqual(len(plan["baseline_sha256"][rel] or ""), 64, rel)

    def test_probe_contains_named_negctls(self):
        src = pathlib.Path(PROBE).read_text()
        for n in A.RUNTIME_NEGCTLS:
            self.assertIn(f'"{n}"', src, n)
        for n in A.PLANTED_NEGCTLS:
            self.assertIn(n, src, n)

    def test_graph_extraction_and_fail_closed(self):
        with tempfile.TemporaryDirectory() as td:
            pack = A.build_fixture_pack(pathlib.Path(td), seed=1234)
            pf = X.PackFile(pack, validate=True)
            s1 = A.select_pack(pack)
            s2 = A.select_pack(pack)
            self.assertEqual(s1["pack_sha256"], s2["pack_sha256"])
            self.assertEqual(s1["expected_matrices"], s2["expected_matrices"])
            self.assertEqual(s1["expected_matrix_count"], 13)
            self.assertEqual(s1["dump_names"], s2["dump_names"])
            self.assertEqual(len(s1["dump_names"]), 3)
            self.assertEqual(s1["graph"]["prompt"], A.FIXED_PROMPT_IDS)
            text = A.graph_manifest_text(s1["graph"])
            self.assertIn("prompt 597 5205 302 3980 355", text)
            self.assertIn("layer_types conv full_attention", text)
            self.assertIn("conv_l_cache 7", text)
            self.assertIn("sliding_window 256", text)
            # config fail-closed negctls
            bad = copy.deepcopy(pf.model_config)
            bad["model_type"] = "qwen3"
            with self.assertRaises(X.PackError):
                A.extract_graph(bad)
            bad = copy.deepcopy(pf.model_config)
            bad["layer_types"] = ["conv"]
            with self.assertRaises(X.PackError):
                A.extract_graph(bad)
            bad = copy.deepcopy(pf.model_config)
            bad["conv_L_cache"] = 3
            with self.assertRaises(X.PackError):
                A.extract_graph(bad)
            bad = copy.deepcopy(pf.model_config)
            bad["sliding_window"] = 512
            with self.assertRaises(X.PackError):
                A.extract_graph(bad)
            bad = copy.deepcopy(pf.model_config)
            bad["vocab_size"] = 100  # fixed prompt ids out of vocab
            with self.assertRaises(X.PackError):
                A.extract_graph(bad)
            out = subprocess.run([sys.executable, TOOL, "--phase", "dry-run", "--pack", str(pack)],
                                 capture_output=True, text=True, check=True)
            dr = json.loads(out.stdout)
            self.assertTrue(dr["selection_probe"]["ok"])
            self.assertEqual(dr["selection_probe"]["expected_matrix_count"], 13)

    def test_validator_roundtrip_falsy_zero_and_negctls(self):
        g = good_receipt()
        self.assertTrue(A.validate_gate_receipt_obj(g)[0])
        lr = copy.deepcopy(g)
        lr["prefill"].update(token_parity=False, accept_mode="logits_rel", logits_rel=1e-3)
        self.assertTrue(A.validate_gate_receipt_obj(lr)[0])
        muts = [
            lambda d: d.update(ok=False),
            lambda d: d.update(gate="wrong"),
            lambda d: d["prefill"].update(token_parity=False, accept_mode="logits_rel", logits_rel=0.002),
            lambda d: d["prefill"].update(logits_rel=float("nan")),
            lambda d: d["prefill"].update(logits_rel=None),
            lambda d: d["prefill"].update(finite_exl3=False),
            lambda d: d["prefill"].update(repeat_bitwise=False),
            lambda d: d["prefill"].update(dequant_calls=12),
            lambda d: d["prefill"].update(scheduled_rows=0),
            lambda d: d["prefill"].update(independent_weight_max_rel=0.002),
            lambda d: d["prefill"].update(independent_head_logits_rel=0.02),
            lambda d: d["prefill"].update(probe_rc=1),
            lambda d: d["prefill"].update(tokens_recomputed_match=False),
            lambda d: d["prefill"]["probe_negctls"].update(ok=False),
            lambda d: d["prefill"]["probe_negctls"].update(runtime=[]),
            lambda d: d["prefill"]["probe_negctls"].update(planted=[]),
            lambda d: d["prefill"]["probe_negctls"]["planted"][0].update(rc=0),
            lambda d: d["switches"].update(registered=853),
            lambda d: d["doc_citations"].update({"pass": False}),
            lambda d: d["prevalidation"].update(admission_ready=False),
            lambda d: d["prevalidation"].update(compile_mode="lightweight_node3_prevalidation"),
            lambda d: d["gpu_gate_receipt"].update(psi_mem_avg10_max=6.0),
            lambda d: d["gpu_gate_receipt"].update(mem_available_min_gib=1.0),
            lambda d: d.pop("outer_gpu_gate_receipt"),
            lambda d: d.update(outer_gpu_gate_receipt="wrong.json"),
            lambda d: d["fixed_prompt"].update(ids=[1, 2, 3]),
            lambda d: d.update(pack_sha256="bad"),
        ]
        for i, m in enumerate(muts):
            d = copy.deepcopy(g)
            m(d)
            ok, _ = A.validate_gate_receipt_obj(d)
            self.assertFalse(ok, f"mutation {i} accepted")

    def test_gate_phase_truncated_and_pack_sha(self):
        with tempfile.TemporaryDirectory() as td:
            pack = A.build_fixture_pack(pathlib.Path(td), seed=1234)
            g = good_receipt()
            g["pack_sha256"] = A.sha256_file(pack)
            rp = pathlib.Path(td) / "r.json"
            rp.write_text(json.dumps(g))
            p = subprocess.run([sys.executable, TOOL, "--phase", "gate", "--receipt", str(rp), "--pack", str(pack)],
                               capture_output=True, text=True)
            self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
            rp.write_text('{"ok": true, "prefill": [')
            p = subprocess.run([sys.executable, TOOL, "--phase", "gate", "--receipt", str(rp)],
                               capture_output=True, text=True)
            self.assertNotEqual(p.returncode, 0)

    def test_missing_and_truncated_pack_refused(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(X.PackError):
                A.select_pack(pathlib.Path(td) / "missing.exl3pack")
            pack = A.build_fixture_pack(pathlib.Path(td), seed=1234)
            trunc = pathlib.Path(td) / "trunc.exl3pack"
            trunc.write_bytes(pack.read_bytes()[:512])
            with self.assertRaises(Exception):
                A.select_pack(trunc)

    def test_driver_dry_run(self):
        p = subprocess.run([sys.executable, DRIVER, "--dry-run"], capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stderr)
        dp = json.loads(p.stdout)
        self.assertEqual(dp["gate"], A.EXPECTED_GATE)
        self.assertEqual(dp["stages"], ["build", "parity", "planted", "gate"])
        self.assertEqual(dp["runtime"], A.RUNTIME_NEGCTLS)
        self.assertEqual(dp["planted"], A.PLANTED_NEGCTLS)


if __name__ == "__main__":
    unittest.main()
