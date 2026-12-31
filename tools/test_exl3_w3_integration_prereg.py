#!/usr/bin/env python3
"""Host-only tests for tools/exl3_w3_integration_prereg.py (dry-run/refusal/receipt gates)."""
import json
import os
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNNER = os.path.join(ROOT, "tools", "exl3_w3_integration_prereg.py")
sys.path.insert(0, os.path.join(ROOT, "tools"))
import exl3_w3_integration_prereg as R  # noqa: E402


class PreregTests(unittest.TestCase):
    def test_dry_run_plan_tiny_stages(self):
        out = subprocess.run([sys.executable, RUNNER, "--dry-run", "--stage", "tiny"],
                             capture_output=True, text=True, check=True)
        plan = json.loads(out.stdout)
        self.assertEqual(plan["prereg"]["gate"], "exl3-w3")
        self.assertEqual(plan["stages"], ["build", "tiny-parity", "gate"])
        self.assertIn("tiny-parity", plan["commands"])
        self.assertIn("exl3_w3_integration_gate", " ".join(plan["commands"]["tiny-parity"]))
        self.assertIn("subset", json.loads(subprocess.run(
            [sys.executable, RUNNER, "--dry-run", "--stage", "all"],
            capture_output=True, text=True, check=True).stdout)["commands"])

    def test_refuses_without_window_ack(self):
        # From node3 the runner refuses non-node2 first; either way rc must be non-zero and no job run.
        out = subprocess.run([sys.executable, RUNNER, "--stage", "tiny"], capture_output=True, text=True)
        self.assertNotEqual(out.returncode, 0)
        self.assertIn("REFUSE", out.stderr)

    def test_device_receipt_fail_closed(self):
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "r.json")
            with open(p, "w") as f:
                json.dump({"ok": True, "failed": 0, "checks": 5, "graph_nodes": 12, "graph_bitwise": True}, f)
            self.assertTrue(R.validate_device_receipt(p)[0])
            for bad in ({"ok": False, "failed": 0, "checks": 5, "graph_nodes": 12, "graph_bitwise": True},
                        {"ok": True, "failed": 1, "checks": 5, "graph_nodes": 12, "graph_bitwise": True},
                        {"ok": True, "failed": 0, "checks": 0, "graph_nodes": 12, "graph_bitwise": True},
                        {"ok": True, "failed": 0, "checks": 5, "graph_nodes": 5000, "graph_bitwise": True},
                        {"ok": True, "failed": 0, "checks": 5, "graph_nodes": 12, "graph_bitwise": False}):
                with open(p, "w") as f:
                    json.dump(bad, f)
                self.assertFalse(R.validate_device_receipt(p)[0], bad)
            os.remove(p)
            self.assertFalse(R.validate_device_receipt(p)[0])

    def test_gpu_receipt_fail_closed(self):
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "exl3-w3--build.json")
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


if __name__ == "__main__":
    unittest.main()
