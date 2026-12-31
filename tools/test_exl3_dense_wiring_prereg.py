#!/usr/bin/env python3
"""Host-only tests for tools/exl3_dense_wiring_prereg.py + exl3_dense_wiring_phase.py (card 40a95b)."""
import json
import os
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNNER = os.path.join(ROOT, "tools", "exl3_dense_wiring_prereg.py")
PHASE = os.path.join(ROOT, "tools", "exl3_dense_wiring_phase.py")
sys.path.insert(0, os.path.join(ROOT, "tools"))
import exl3_dense_wiring_prereg as R  # noqa: E402
import exl3_dense_wiring_phase as P  # noqa: E402


class PreregTests(unittest.TestCase):
    def test_dry_run_plan_stages(self):
        out = subprocess.run([sys.executable, RUNNER, "--dry-run", "--stage", "tiny"],
                             capture_output=True, text=True, check=True)
        plan = json.loads(out.stdout)
        self.assertEqual(plan["prereg"]["gate"], "exl3-dense-wiring")
        self.assertEqual(plan["stages"], ["build", "tiny-parity", "gate"])
        self.assertIn("exl3_dense_tiny_gate", plan["commands"]["build"][2])
        self.assertIn("tiny-parity", " ".join(plan["commands"]["tiny-parity"]))
        allp = json.loads(subprocess.run([sys.executable, RUNNER, "--dry-run", "--stage", "all"],
                                         capture_output=True, text=True, check=True).stdout)
        self.assertEqual(allp["stages"], ["build", "tiny-parity", "subset", "gate"])
        self.assertIn("--phase", allp["commands"]["subset"])
        self.assertIn("subset", allp["commands"]["subset"])

    def test_refuses_without_window_ack_or_on_node3(self):
        out = subprocess.run([sys.executable, RUNNER, "--stage", "tiny"], capture_output=True, text=True)
        self.assertNotEqual(out.returncode, 0)
        self.assertIn("REFUSE", out.stderr)

    def test_gpu_receipt_fail_closed(self):
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "exl3-dense-wiring--build.json")
            good = {"exit_code": 0, "samples_n": 2, "psi_mem_avg10_max": 0.2, "mem_available_min_gib": 80.0}
            with open(path, "w") as f:
                json.dump(good, f)
            self.assertTrue(R.validate_gpu_receipt(td, "build", 5.0, 2.0)[0])
            for bad in ({"exit_code": 1, "samples_n": 2, "psi_mem_avg10_max": 0.2, "mem_available_min_gib": 80.0},
                        {"exit_code": 0, "samples_n": 0, "psi_mem_avg10_max": 0.2, "mem_available_min_gib": 80.0},
                        {"exit_code": 0, "samples_n": 2, "psi_mem_avg10_max": 6.0, "mem_available_min_gib": 80.0},
                        {"exit_code": 0, "samples_n": 2, "psi_mem_avg10_max": 0.2, "mem_available_min_gib": 1.0},
                        {"exit_code": 0, "samples_n": 2, "psi_mem_avg10_max": None, "mem_available_min_gib": 80.0}):
                with open(path, "w") as f:
                    json.dump(bad, f)
                self.assertFalse(R.validate_gpu_receipt(td, "build", 5.0, 2.0)[0], bad)

    def test_tiny_phase_receipt_fail_closed_and_falsy_zero(self):
        good = {
            "ok": True,
            "host_test": {"rc": 0, "ok": True, "summary": "exl3_dense_wiring_test: 103 checks, 0 failed"},
            "callsite_test": {"rc": 0, "ok": True, "summary": "exl3_dense_callsite_test: 80 checks, 0 failed"},
            "negctls": {m: {"rc": 1, "ok": True} for m in R.NEGCTLS + R.CALLSITE_NEGCTLS},
            "device_tiny": {"rc": 0, "ok": True, "max_rel": 0.001, "matrices": 3,
                            "dequant_calls": 3, "gemm_calls": 3, "checks": 40, "failed": 0},
        }
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "dense_tiny_phase.json")
            with open(p, "w") as f:
                json.dump(good, f)
            self.assertTrue(R.validate_tiny_phase(p)[0])
            good["device_tiny"]["max_rel"] = 0.0  # falsy-zero must still be valid
            with open(p, "w") as f:
                json.dump(good, f)
            self.assertTrue(R.validate_tiny_phase(p)[0])
            good["device_tiny"]["max_rel"] = 0.001
            for mutate in (
                lambda d: d["host_test"].update(rc=1),
                lambda d: d["negctls"][R.NEGCTLS[0]].update(rc=0),
                lambda d: d["negctls"][R.CALLSITE_NEGCTLS[0]].update(rc=0),
                lambda d: d["callsite_test"].update(ok=False),
                lambda d: d["host_test"].update(summary="0 failed"),
                lambda d: d["device_tiny"].update(failed=1),
                lambda d: d["device_tiny"].update(checks=0),
                lambda d: d["device_tiny"].update(max_rel=0.006),
                lambda d: d["device_tiny"].update(max_rel=None),
                lambda d: d["device_tiny"].update(dequant_calls=6),
                lambda d: d["device_tiny"].update(gemm_calls=1),
                lambda d: d.update(ok=False),
            ):
                import copy
                d = copy.deepcopy(good)
                mutate(d)
                with open(p, "w") as f:
                    json.dump(d, f)
                self.assertFalse(R.validate_tiny_phase(p)[0], d)
            with open(p, "w") as f:
                f.write('{"ok": true, "trunc')
            self.assertFalse(R.validate_tiny_phase(p)[0])
            os.remove(p)
            self.assertFalse(R.validate_tiny_phase(p)[0])

    def test_subset_skip_and_fail_closed(self):
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "dense_subset.json")
            with open(p, "w") as f:
                json.dump({"ok": True, "skipped": True, "reason": "stage absent"}, f)
            self.assertTrue(R.validate_subset_phase(p)[0])
            with open(p, "w") as f:
                json.dump({"ok": True, "skipped": True, "reason": ""}, f)
            self.assertFalse(R.validate_subset_phase(p)[0])
            good = {"ok": True, "skipped": False,
                    "oracle": {"ok": True, "max_rel": 0.0},
                    "probe": {"ok": True, "dequant_calls": 1, "gemm_calls": 1, "max_rel": 0.0}}
            with open(p, "w") as f:
                json.dump(good, f)
            self.assertTrue(R.validate_subset_phase(p)[0])
            for bad in (
                {"ok": True, "skipped": False, "oracle": {"ok": True, "max_rel": 1e-8},
                 "probe": {"ok": True, "dequant_calls": 1, "gemm_calls": 1, "max_rel": 0.0}},
                {"ok": True, "skipped": False, "oracle": {"ok": True, "max_rel": 0.0},
                 "probe": {"ok": True, "dequant_calls": 2, "gemm_calls": 1, "max_rel": 0.0}},
                {"ok": True, "skipped": False, "oracle": {"ok": True, "max_rel": 0.0},
                 "probe": {"ok": True, "dequant_calls": 1, "gemm_calls": 1, "max_rel": 0.03}},
            ):
                with open(p, "w") as f:
                    json.dump(bad, f)
                self.assertFalse(R.validate_subset_phase(p)[0], bad)

    def test_subset_phase_skip_when_stage_absent(self):
        with tempfile.TemporaryDirectory() as td:
            gate_out = os.path.join(td, "gate")
            work = os.path.join(td, "work")
            out = subprocess.run([sys.executable, PHASE, "--phase", "subset", "--root", ROOT,
                                  "--probe", "/bin/true", "--checkpoint", os.path.join(td, "no_ckpt"),
                                  "--pack", os.path.join(td, "no_pack.exl3pack"), "--work", work,
                                  "--gate-out", gate_out], capture_output=True, text=True)
            self.assertEqual(out.returncode, 0, out.stderr)
            with open(os.path.join(gate_out, "dense_subset.json")) as f:
                rec = json.load(f)
            self.assertTrue(rec["ok"] and rec["skipped"])
            self.assertIn("NO download", rec["reason"])
            self.assertTrue(R.validate_subset_phase(os.path.join(gate_out, "dense_subset.json"))[0])


if __name__ == "__main__":
    unittest.main()
