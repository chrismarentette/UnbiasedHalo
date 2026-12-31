#!/usr/bin/env python3
"""Lightweight tests for tools/exl3_qfn_model_attach.py + frozen PREREG (card a2b5a8; no compile/GPU/weights)."""
import copy
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOL = os.path.join(ROOT, "tools", "exl3_qfn_model_attach.py")
sys.path.insert(0, os.path.join(ROOT, "tools"))
import exl3_qfn_model_attach as A  # noqa: E402


def good_receipt():
    h = {
        "n_embd": 256, "q_dim": 256, "kv_dim": 128, "n_ff": 128, "num_hidden_layers": 2, "num_experts": 2,
    }
    pv = {
        "ok": True, "admission_ready": True, "compile_mode": "full_compile",
        "script_sha256": A.sha256_file(pathlib.Path(ROOT) / "tools/exl3_qfn_model_attach_prereg.py"),
        "prereg_sha256": A.sha256_file(A.PREREG),
        "source_identity": {rel: A.sha256_file(pathlib.Path(ROOT) / rel) for rel in A.BASELINE_FILES},
        "binaries": {b: "b" * 64 for b in A.EXPECTED_BINARIES},
        "hipcc_compile_only": {
            "ok": True,
            "probe_sha256": A.sha256_file(pathlib.Path(ROOT) / "tools/exl3_qfn_model_attach_device_probe.cu"),
            "kit": "TheRock-7.14.1", "offload_arch": "gfx1151", "mode": "compile_only_fsyntax_only",
        },
    }
    rows = []
    for layer, role, name in A.FIXED_SUBSET:
        rows.append({"name": name, "layer": layer, "role": role, "k": 256, "n": 128, "K": 4, "cb": 2,
                     "rows": 2, "dequant_rel": 0.0, "gemm_rel": 0.0, "repeat_bitwise": True,
                     "dequant_calls": 1, "gemm_calls": 1, "scheduled_used": True, "ok": True})
    erows = []
    for layer, expert in A.EXPERT_TARGETS:
        erows.append({"layer": layer, "expert": expert, "n_embd": 256, "n_ff": 128, "rows": 2,
                      "dequant_rel": 0.0, "gemm_rel": 0.0, "repeat_bitwise": True,
                      "scheduled_path_bitwise": True, "dequant_calls": 1, "gemm_calls": 2,
                      "swiglu_calls": 1, "ok": True})
    return {
        "ok": True, "gate": A.EXPECTED_GATE,
        "pack_sha256": "a" * 64,
        "fixture": {"sha256": "a" * 64, "bytes": 1234, "deterministic": True, "family": "qwen4exp",
                    "no_real_weights": True},
        "model_config": {**h, "model_type": "qwen4exp", "selected_layers": [0, 1],
                         "selected_matrices": 10},
        "host_parity": {"ok": True, "dequant_max_rel": 0.0, "gemm_max_rel": 0.0, "dequant_once": True,
                        "repeat_bitwise": True, "matrices": 10, "chunks": 1, "dequant_calls": 10,
                        "gemm_calls": 10},
        "expert_parity": {"ok": True, "dequant_max_rel": 0.0, "gemm_max_rel": 0.0, "dequant_once": True,
                          "repeat_bitwise": True, "layers": 2, "experts": 2, "dequant_calls": 2,
                          "gemm_calls": 4},
        "device_tiny": {"ok": True, "dequant_max_rel": 0.0, "gemm_max_rel": 0.0, "dequant_once": True,
                        "repeat_bitwise": True, "matrices": 4, "experts": 1, "dequant_calls": 8,
                        "gemm_calls": 8, "rows": 2,
                        "negctls": {"ok": True,
                                    "cases": [{"name": n, "ok": True} for n in A.DEVICE_NEGCTLS]}},
        "mixed_family_guards": {
            "ok": True, "peer_mode_refused": True, "uniform_cache_refused": True,
            "sized_cache_allowed": True, "uniform_pack_peer_allowed": True,
            "uniform_pack_uniform_cache_allowed": True, "mixed_family_layers": 2,
            "non_uniform_expert_layers": 1,
            "scheduled_bounds": {"ok": True, "max_matrices": 4, "max_bytes": 16 << 20,
                                 "staged_matrices": 4, "staged_bytes": 1000,
                                 "cap_stop_deterministic": True, "oversize_refused": True,
                                 "short_blob_refused": True},
        },
        "probe": {"ok": True, "rc": 0, "checks": 10, "failed": 0, "scheduled_staged": 10,
                  "setup_s": 0.01, "threads": 2,
                  "negctls": {"ok": True,
                              "cases": [{"name": n, "ok": True} for n in A.PROBE_NEGCTLS]}},
        "dense_rows": rows,
        "expert_rows": erows,
        "non_exl3_bit_identical": True,
        "parallel_setup": {"ok": True, "setup_s": 0.01, "threads": 2},
        "fail_closed_negctls": {
            "ok": True, "all_rc1": True,
            "runtime": [{"name": n, "ok": True} for n in A.RUNTIME_NEGCTLS],
            "planted": [{"name": n, "rc": 1, "ok": True} for n in A.PLANTED_NEGCTLS],
        },
        "switches": {"pass": True, "registered": 852, "ceiling": 852},
        "doc_citations": {"pass": True},
        "prevalidation": pv,
        "gpu_gate_receipt": {"exit_code": 0, "samples_n": 2, "psi_mem_avg10_max": 0.1,
                             "mem_available_min_gib": 50.0},
        "outer_gpu_gate_receipt": f"{A.EXPECTED_GATE}--driver-all.json",
    }


class QfnModelAttachToolTests(unittest.TestCase):
    def test_dry_run_plan_fields_and_prereg(self):
        out = subprocess.run([sys.executable, TOOL, "--phase", "dry-run"], capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, out.stderr)
        plan = json.loads(out.stdout)
        self.assertEqual(plan["gate"], A.EXPECTED_GATE)
        self.assertEqual(plan["thresholds"]["dequant_max_rel"], 1e-3)
        self.assertEqual(plan["thresholds"]["gemm_max_rel"], 2e-2)
        self.assertEqual(plan["thresholds"]["switches_registered"], 852)
        self.assertTrue(plan["prereg"]["present"])
        self.assertTrue(plan["prereg"]["frozen_hashes_ok"], plan["prereg"].get("frozen_hashes_errs"))
        self.assertEqual(len(plan["expected_binaries"]), 10)
        for rel in A.BASELINE_FILES:
            self.assertTrue((pathlib.Path(ROOT) / rel).is_file(), rel)

    def test_fixture_deterministic_and_selection(self):
        with tempfile.TemporaryDirectory() as td:
            p1 = pathlib.Path(td) / "a.exl3pack"
            p2 = pathlib.Path(td) / "b.exl3pack"
            i1 = A.make_qfn_attach_fixture(p1)
            i2 = A.make_qfn_attach_fixture(p2)
            self.assertEqual(i1["sha256"], i2["sha256"])
            self.assertEqual(p1.read_bytes(), p2.read_bytes())
            qsum = A.Q.validate_qfn_pack(p1)
            self.assertEqual(qsum["family"], "qwen4exp")
            self.assertEqual(qsum["expert_layers"], 2)
            self.assertEqual(qsum["experts"], 4)
            s1 = A.select_subset(p1)
            s2 = A.select_subset(p1)
            self.assertEqual(s1["matrices"], s2["matrices"])
            self.assertEqual(s1["pack_sha256"], s1["pack_sha256"])
            self.assertEqual(s1["selected_n"], 10)
            self.assertEqual(len(s1["expert_targets"]), 2)
            self.assertEqual([m["name"] for m in s1["matrices"]], [n for _, _, n in A.FIXED_SUBSET])
            self.assertEqual(s1["expert_targets"][0]["gu_k2"], 8)
            self.assertEqual(s1["expert_targets"][0]["d_k2"], 6)
            man = pathlib.Path(td) / "subset.tsv"
            A.write_manifest(s1, man)
            lines = [ln for ln in man.read_text().splitlines() if ln and not ln.startswith("#")]
            self.assertEqual(len(lines), 10)
            out = subprocess.run([sys.executable, TOOL, "--phase", "dry-run", "--pack", str(p1)],
                                 capture_output=True, text=True)
            self.assertEqual(out.returncode, 0, out.stderr)
            dr = json.loads(out.stdout)
            self.assertTrue(dr["selection_probe"]["ok"])
            self.assertEqual(dr["selection_probe"]["selected_n"], 10)

    def test_validator_roundtrip_falsy_zero_and_negctls(self):
        g = good_receipt()
        ok, errs = A.validate_gate_receipt_obj(g)
        self.assertTrue(ok, errs)
        ok, errs = A.validate_gate_receipt_obj(g, check_prereg=True)
        self.assertTrue(ok, errs)
        self.assertTrue(A.validate_gate_receipt_obj(g, check_prereg=False)[0])
        # Falsy-zero accepted (threshold boundary).
        bz = copy.deepcopy(g)
        bz["host_parity"].update(dequant_max_rel=1e-3, gemm_max_rel=2e-2)
        bz["expert_parity"].update(dequant_max_rel=0.0, gemm_max_rel=0.0)
        bz["device_tiny"].update(dequant_max_rel=1e-3, gemm_max_rel=2e-2)
        bz["dense_rows"][0].update(dequant_rel=1e-3, gemm_rel=2e-2)
        self.assertTrue(A.validate_gate_receipt_obj(bz)[0])
        mutations = [
            ("dequant_threshold", lambda d: d["host_parity"].update(dequant_max_rel=0.0011)),
            ("gemm_threshold", lambda d: d["expert_parity"].update(gemm_max_rel=0.0201)),
            ("device_threshold", lambda d: d["device_tiny"].update(dequant_max_rel=0.0011)),
            ("missing_field", lambda d: d["host_parity"].update(dequant_max_rel=None)),
            ("nan_metric", lambda d: d["host_parity"].update(dequant_max_rel=float("nan"))),
            ("inf_metric", lambda d: d["host_parity"].update(gemm_max_rel=float("inf"))),
            ("negative_metric", lambda d: d["host_parity"].update(dequant_max_rel=-0.1)),
            ("dequant_calls", lambda d: d["host_parity"].update(dequant_calls=9)),
            ("expert_gemm_calls", lambda d: d["expert_parity"].update(gemm_calls=3)),
            ("device_dequant_calls", lambda d: d["device_tiny"].update(dequant_calls=7)),
            ("device_negctl_missing", lambda d: d["device_tiny"]["negctls"].update(cases=[])),
            ("repeat_false", lambda d: d["host_parity"].update(repeat_bitwise=False)),
            ("expert_repeat_false", lambda d: d["expert_parity"].update(repeat_bitwise=False)),
            ("device_repeat_false", lambda d: d["device_tiny"].update(repeat_bitwise=False)),
            ("peer_guard_false", lambda d: d["mixed_family_guards"].update(peer_mode_refused=False)),
            ("uniform_guard_false", lambda d: d["mixed_family_guards"].update(uniform_cache_refused=False)),
            ("scheduled_bounds_cap_false",
             lambda d: d["mixed_family_guards"]["scheduled_bounds"].update(staged_matrices=99)),
            ("runtime_negctl_missing", lambda d: d["fail_closed_negctls"].update(runtime=[])),
            ("runtime_negctl_false", lambda d: d["fail_closed_negctls"]["runtime"][0].update(ok=False)),
            ("planted_negctl_rc0", lambda d: d["fail_closed_negctls"]["planted"][0].update(rc=0)),
            ("planted_negctl_missing", lambda d: d["fail_closed_negctls"].update(planted=[])),
            ("dense_row_missing", lambda d: d["dense_rows"].pop()),
            ("dense_row_threshold", lambda d: d["dense_rows"][0].update(dequant_rel=0.0011)),
            ("expert_row_threshold", lambda d: d["expert_rows"][0].update(gemm_rel=0.0201)),
            ("expert_row_pairs", lambda d: d["expert_rows"].pop()),
            ("switches_refused", lambda d: d["switches"].update(registered=853)),
            ("doc_citations_refused", lambda d: d["doc_citations"].update({"pass": False})),
            ("prevalidation_admission_refused", lambda d: d["prevalidation"].update(admission_ready=False)),
            ("prevalidation_compile_mode_refused",
             lambda d: d["prevalidation"].update(compile_mode="lightweight_node3_prevalidation")),
            ("prevalidation_script_sha_refused", lambda d: d["prevalidation"].update(script_sha256="a" * 64)),
            ("source_identity_stale", lambda d: d["prevalidation"]["source_identity"].update(
                {"src/prefill/exl3_qfn_model_attach.cpp": "0" * 64})),
            ("binaries_missing", lambda d: d["prevalidation"]["binaries"].popitem()),
            ("hipcc_missing", lambda d: d["prevalidation"].pop("hipcc_compile_only")),
            ("hipcc_ok_false", lambda d: d["prevalidation"]["hipcc_compile_only"].update(ok=False)),
            ("hipcc_probe_sha_refused",
             lambda d: d["prevalidation"]["hipcc_compile_only"].update(probe_sha256="a" * 64)),
            ("hipcc_arch_refused",
             lambda d: d["prevalidation"]["hipcc_compile_only"].update(offload_arch="gfx90a")),
            ("hipcc_mode_refused",
             lambda d: d["prevalidation"]["hipcc_compile_only"].update(mode="full_compile")),
            ("psi_refused", lambda d: d["gpu_gate_receipt"].update(psi_mem_avg10_max=6.0)),
            ("mem_refused", lambda d: d["gpu_gate_receipt"].update(mem_available_min_gib=1.0)),
            ("outer_missing_refused", lambda d: d.pop("outer_gpu_gate_receipt")),
            ("outer_wrong_refused", lambda d: d.update(outer_gpu_gate_receipt="wrong.json")),
            ("parallel_setup_zero_refused", lambda d: d["parallel_setup"].update(setup_s=0.0)),
            ("probe_setup_zero_refused", lambda d: d["probe"].update(setup_s=0.0)),
        ]
        for name, mut in mutations:
            bad = copy.deepcopy(g)
            mut(bad)
            self.assertFalse(A.validate_gate_receipt_obj(bad)[0], f"mutation not refused: {name}")
        self.assertFalse(A.validate_gate_receipt_obj({"ok": True})[0])
        self.assertFalse(A.validate_gate_receipt_obj(None)[0])

    def test_prereg_frozen_hashes(self):
        pm = A.parse_prereg_frozen_hashes(A.PREREG)
        actual = {rel: A.sha256_file(pathlib.Path(ROOT) / rel) for rel in A.BASELINE_FILES}
        ok, errs = A.validate_baseline_hashes(pm, actual)
        self.assertTrue(ok, errs)


if __name__ == "__main__":
    unittest.main()
