#!/usr/bin/env python3
"""Host tests for tools/exl3_lfm3_pack_gate.py (dry-run + fail-closed gate aggregation)."""
from __future__ import annotations

import io
import json
import pathlib
import shutil
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stdout

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))
import exl3_lfm3_pack_gate as G  # noqa: E402


class GateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp(prefix="lfm3_gate_test_"))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_dry_run_plan(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            old = sys.argv
            sys.argv = [str(REPO / "tools/exl3_lfm3_pack_gate.py"), "--phase", "gate", "--dry-run"]
            try:
                rc = G.main()
            finally:
                sys.argv = old
        self.assertEqual(rc, 0)
        obj = json.loads(buf.getvalue())
        self.assertEqual(obj["gate"], "exl3-path-a-lfm3")
        self.assertEqual(obj["phases"], ["convert-loader", "oracle-subset", "gate"])

    def _write_gate_inputs(self, tmp: pathlib.Path):
        for ph in ("convert-loader", "oracle-subset"):
            (tmp / f"{G.GATE_ID}--{ph}.json").write_text(json.dumps({
                "exit_code": 0, "samples_n": 2, "psi_mem_avg10_max": 0.1,
                "mem_available_min_gib": 50.0}))
        (tmp / "pack_convert.json").write_text(json.dumps({
            "ok": True, "matrices": 19,
            "loader": {"rc": 0, "stdout": "EXL3 pack OK: x schema=canonical family=lfm3 exl3_tensors=19"}}))
        (tmp / "pack_oracle.json").write_text(json.dumps({
            "ok": True, "selected_n": 3, "max_rel": 0.0, "payload_fidelity": {"ok": True}}))

    def test_gate_fail_closed_when_receipts_missing(self):
        (self.tmp / "pack_convert.json").write_text(json.dumps({"ok": True, "matrices": 19, "loader": {
            "rc": 0, "stdout": "family=lfm3"}}))
        (self.tmp / "pack_oracle.json").write_text(json.dumps({
            "ok": True, "selected_n": 3, "max_rel": 0.0, "payload_fidelity": {"ok": True}}))
        ns = types.SimpleNamespace(gate_out=str(self.tmp), receipt=str(self.tmp / "gate.json"))
        rc = G.phase_gate(ns)
        self.assertEqual(rc, 1)
        rec = json.loads((self.tmp / "gate.json").read_text())
        self.assertFalse(rec["ok"])
        failed = {c["name"] for c in rec["checks"] if not c["ok"]}
        self.assertEqual(failed, {"gpu_gate:convert-loader", "gpu_gate:oracle-subset"})

    def test_gate_passes_with_valid_receipts_and_fails_on_tamper(self):
        self._write_gate_inputs(self.tmp)
        ns = types.SimpleNamespace(gate_out=str(self.tmp), receipt=str(self.tmp / "gate.json"))
        self.assertEqual(G.phase_gate(ns), 0)
        rec = json.loads((self.tmp / "gate.json").read_text())
        self.assertTrue(rec["ok"])
        # tamper oracle max_rel above tol
        (self.tmp / "pack_oracle.json").write_text(json.dumps({
            "ok": True, "selected_n": 3, "max_rel": 1e-6, "payload_fidelity": {"ok": True}}))
        self.assertEqual(G.phase_gate(ns), 1)
        rec = json.loads((self.tmp / "gate.json").read_text())
        self.assertFalse(rec["ok"])
        # tamper PSI receipt above abort
        self._write_gate_inputs(self.tmp)
        (self.tmp / f"{G.GATE_ID}--oracle-subset.json").write_text(json.dumps({
            "exit_code": 0, "samples_n": 1, "psi_mem_avg10_max": 9.0,
            "mem_available_min_gib": 50.0}))
        self.assertEqual(G.phase_gate(ns), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
