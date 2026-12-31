#!/usr/bin/env python3
"""Lightweight tests for tools/exl3_dense_mlp_fullpath.py (card ea35cb-dense-mlp-fullpath; no compile/GPU)."""
import copy
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOL = os.path.join(ROOT, "tools", "exl3_dense_mlp_fullpath.py")
sys.path.insert(0, os.path.join(ROOT, "tools"))
import exl3_dense_mlp_fullpath as F  # noqa: E402


def good_receipt():
    return {
        "ok": True, "gate": F.GATE,
        "host_parity": {"ok": True, "dequant_max_rel": 0.0, "gemm_max_rel": 0.0, "dequant_once": True,
                        "repeat_bitwise": True, "matrices": 3, "chunks": 2, "dequant_calls": 6,
                        "gemm_calls": 6},
        "non_exl3_bit_identical": True,
        "fail_closed_negctls": {
            "ok": True, "all_rc1": True,
            "runtime": [{"name": n, "ok": True} for n in F.RUNTIME_NEGCTLS],
            "planted": [{"name": n, "rc": 1, "ok": True} for n in F.PLANTED_NEGCTLS],
        },
        "device": {"ok": True, "max_rel": 0.0, "repeat_bitwise": True, "matrices": 3, "chunks": 1,
                   "dequant_calls": 3, "gemm_calls": 3, "negctls": 4, "negctls_ok": True},
        "real_lfm3_subset": {"ok": True, "skipped": True, "reason": "stage absent; no download"},
        "switches": {"pass": True, "registered": 852, "ceiling": 852},
        "doc_citations": {"pass": True},
        "prevalidation": {"ok": True, "admission_ready": True, "compile_mode": "full_compile",
                          "script_sha256": F.expected_driver_sha(), "driver_sha256": F.expected_driver_sha(),
                          "prereg_sha256": F.sha256_file(F.PREREG),
                          "source_identity": F.compute_source_identity(),
                          "binaries": {n: "9" * 64 for n in F.EXPECTED_BINARIES}},
        "gpu_gate_receipt": {"exit_code": 0, "samples_n": 2, "psi_mem_avg10_max": 0.1,
                             "mem_available_min_gib": 50.0},
        "outer_gpu_gate_receipt": "exl3-dense-mlp-fullpath--driver-all.json",
    }

class FullpathPlanTests(unittest.TestCase):
    def test_dry_run_plan_fields(self):
        out = subprocess.run([sys.executable, TOOL, "--phase", "dry-run"], capture_output=True, text=True, check=True)
        plan = json.loads(out.stdout)
        self.assertEqual(plan["gate"], F.GATE)
        self.assertEqual(plan["status"], "spec_prep_only_implementation_pending")
        self.assertEqual(plan["thresholds"]["host_dequant_max_rel"], 1e-3)
        self.assertEqual(plan["thresholds"]["host_gemm_max_rel"], 2e-2)
        self.assertEqual(plan["thresholds"]["switches_registered"], 852)
        for rel in F.BASELINE_FILES:
            self.assertTrue(plan["baseline_sha256"][rel], rel)
        self.assertIn("device-tiny", " ".join(plan["phases"]))
        self.assertEqual(len(F.EXPECTED_BINARIES), 11)

    def test_validator_roundtrip_falsy_zero_and_negctls(self):
        g = good_receipt()
        self.assertTrue(F.validate_gate_receipt_obj(g)[0])
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td) / "r.json"
            p.write_text(json.dumps(g))
            self.assertTrue(F.validate_gate_receipt_file(p)[0])
            p.write_text('{"ok": true, "gate": "exl3-dense-mlp-fullpath", "host_parity": {"dequant_max_rel": 0.0')
            self.assertFalse(F.validate_gate_receipt_file(p)[0])
            for mutate in (
                lambda d: d.update(ok=False),
                lambda d: d.update(gate="other"),
                lambda d: d["host_parity"].update(dequant_max_rel=None),
                lambda d: d["host_parity"].update(dequant_max_rel=0.002),
                lambda d: d["host_parity"].update(gemm_max_rel=0.03),
                lambda d: d["host_parity"].update(dequant_once=False),
                lambda d: d["host_parity"].update(repeat_bitwise=False),
                lambda d: d["host_parity"].update(gemm_calls=2),
                lambda d: d["host_parity"].pop("dequant_calls"),
                lambda d: d["host_parity"].pop("repeat_bitwise"),
                lambda d: d["host_parity"].update(chunks=2, dequant_calls=3),
                lambda d: d["host_parity"].update(matrices=2),
                lambda d: d.update(non_exl3_bit_identical=False),
                lambda d: d["fail_closed_negctls"].update(all_rc1=False),
                lambda d: d["fail_closed_negctls"]["runtime"].pop(),
                lambda d: d["fail_closed_negctls"]["planted"].pop(),
                lambda d: d["fail_closed_negctls"]["planted"][0].update(rc=0),
                lambda d: d["fail_closed_negctls"]["runtime"][0].update(ok=False),
                lambda d: d["device"].update(max_rel=0.006),
                lambda d: d["device"].update(dequant_calls=6),
                lambda d: d["device"].update(repeat_bitwise=False),
                lambda d: d["device"].update(chunks=2),
                lambda d: d["device"].update(negctls=3),
                lambda d: d["device"].update(negctls_ok=False),
                lambda d: d["real_lfm3_subset"].update(ok=False),
                lambda d: d["real_lfm3_subset"].update(reason=""),
                lambda d: d.update(real_lfm3_subset={"ok": True, "skipped": False, "max_dequant_rel": 0.0,
                                                     "max_gemm_rel": 0.0, "repeat_bitwise": True,
                                                     "matrices": 2, "chunks": 1, "dequant_calls": 1,
                                                     "gemm_calls": 1}),
                lambda d: d.update(real_lfm3_subset={"ok": True, "skipped": False, "max_dequant_rel": 0.0,
                                                     "max_gemm_rel": 0.0, "repeat_bitwise": True,
                                                     "matrices": 9, "chunks": 1, "dequant_calls": 9,
                                                     "gemm_calls": 9}),
                lambda d: d.update(real_lfm3_subset={"ok": True, "skipped": False, "max_dequant_rel": 0.002,
                                                     "max_gemm_rel": 0.0, "repeat_bitwise": True,
                                                     "matrices": 1, "chunks": 1, "dequant_calls": 1,
                                                     "gemm_calls": 1}),
                lambda d: d["switches"].update(ceiling=853),
                lambda d: d.update(doc_citations={"pass": False}),
                lambda d: d["prevalidation"].update(admission_ready=False),
                lambda d: d["prevalidation"].update(compile_mode="lightweight"),
                lambda d: d["prevalidation"].update(script_sha256=""),
                lambda d: d["prevalidation"].update(script_sha256="a" * 64),
                lambda d: d["prevalidation"].update(prereg_sha256="b" * 64),
                lambda d: d["prevalidation"]["source_identity"].update(
                    {F.PREREG_IDENTITY_FILES[-1]: "c" * 64}),
                lambda d: d["prevalidation"].pop("source_identity"),
                lambda d: d["prevalidation"].pop("prereg_sha256"),
                lambda d: d["prevalidation"].pop("binaries"),
                lambda d: d["prevalidation"].update(binaries=None),
                lambda d: d["prevalidation"].update(binaries={"x": 123}),
                lambda d: d["prevalidation"]["binaries"].update({F.EXPECTED_BINARIES[0]: "0" * 63}),
                lambda d: d["prevalidation"]["binaries"].pop(F.EXPECTED_BINARIES[-1]),
                lambda d: d["prevalidation"]["binaries"].update({"extra_binary": "d" * 64}),
                lambda d: d["prevalidation"].update(driver_sha256="a" * 64),
                lambda d: d["prevalidation"].pop("driver_sha256"),
                lambda d: d.update(outer_gpu_gate_receipt="arbitrary-wrapper.json"),
                lambda d: d.pop("outer_gpu_gate_receipt"),
                lambda d: d["gpu_gate_receipt"].update(psi_mem_avg10_max=6.0),
                lambda d: d["gpu_gate_receipt"].update(mem_available_min_gib=1.0),
                lambda d: d["gpu_gate_receipt"].update(samples_n=0),
            ):
                d = copy.deepcopy(g)
                mutate(d)
                ok, errs = F.validate_gate_receipt_obj(d)
                self.assertFalse(ok, (d, errs))
            # non-skipped multi-matrix real subset zero max_rel valid (falsy zero), M*chunks counts
            for M, C in ((1, 1), (2, 1), (3, 2), (8, 1)):
                d = copy.deepcopy(g)
                d["real_lfm3_subset"] = {"ok": True, "skipped": False, "max_dequant_rel": 0.0,
                                         "max_gemm_rel": 0.0, "repeat_bitwise": True, "matrices": M,
                                         "chunks": C, "dequant_calls": M * C, "gemm_calls": M * C}
                self.assertTrue(F.validate_gate_receipt_obj(d)[0], (M, C))
            # frozen baseline mismatch helper (all 22 PREREG identity rows required)
            for rel in F.PREREG_IDENTITY_FILES:
                self.assertIn(rel, F.parse_prereg_frozen_hashes())
            exp = {rel: "0" * 64 for rel in F.PREREG_IDENTITY_FILES}
            ok, errs = F.validate_baseline_hashes(exp, {rel: "1" * 64 for rel in F.PREREG_IDENTITY_FILES})
            self.assertFalse(ok)
            ok, errs = F.validate_baseline_hashes({F.PREREG_IDENTITY_FILES[0]: "0" * 64},
                                                  {F.PREREG_IDENTITY_FILES[0]: "0" * 64})
            self.assertFalse(ok)  # missing PREREG rows for other baseline files
            bmap = F.parse_prereg_frozen_hashes()
            base = F.compute_source_identity()
            self.assertTrue(F.validate_baseline_hashes(bmap, base)[0])
            for idx in (0, len(F.PREREG_IDENTITY_FILES) - 1):
                rel = F.PREREG_IDENTITY_FILES[idx]
                b = dict(bmap); b[rel] = "f" * 64
                self.assertFalse(F.validate_baseline_hashes(b, base)[0], rel)
            b = dict(bmap); b.pop(F.PREREG_IDENTITY_FILES[-1])
            self.assertFalse(F.validate_baseline_hashes(b, base)[0])


if __name__ == "__main__":
    unittest.main()
