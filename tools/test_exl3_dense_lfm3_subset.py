#!/usr/bin/env python3
"""Host-only tests for tools/exl3_dense_lfm3_subset.py (card exl3-dense-lfm3-subset; no compile/GPU/weights)."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOL = os.path.join(ROOT, "tools", "exl3_dense_lfm3_subset.py")
SYNTH_PACK = "/home/ctmar/archive/dead/20261231-reap/scratch/5d640a-path-a-prep/gate-synth/lfm3.exl3pack"
sys.path.insert(0, os.path.join(ROOT, "tools"))
import exl3_dense_lfm3_subset as S  # noqa: E402


class SubsetTests(unittest.TestCase):
    def test_selection_deterministic_on_synthetic_lfm3(self):
        if not os.path.isfile(SYNTH_PACK):
            self.skipTest("archived synthetic LFM3 pack not on node3")
        import pathlib
        sub1 = S.select_subset(pathlib.Path(SYNTH_PACK))
        sub2 = S.select_subset(pathlib.Path(SYNTH_PACK))
        self.assertEqual(sub1["matrices"], sub2["matrices"])
        self.assertTrue(1 <= len(sub1["matrices"]) <= S.MAX_MATRICES)
        self.assertLessEqual(len(sub1["selected_layers"]), S.MAX_LAYERS)
        self.assertLessEqual(sub1["selected_elems"], S.MAX_TOTAL_ELEMS)
        self.assertEqual(sub1["expert_layouts_present"], 0)
        self.assertEqual(sub1["expert_set"], [])
        self.assertIsNotNone(sub1["bf16_dense_probe"])
        self.assertTrue(sub1["bf16_dense_probe"]["bit_identical_reread"])
        # synthetic pack has two LFM3 layers; one deterministic projection per layer (q_proj chosen first)
        self.assertEqual([m["name"] for m in sub1["matrices"]],
                         ["model.layers.0.self_attn.q_proj", "model.layers.1.self_attn.q_proj"])

    def test_dry_run_plan_and_selection_probe(self):
        out = subprocess.run([sys.executable, TOOL, "--phase", "dry-run", "--pack", SYNTH_PACK],
                             capture_output=True, text=True, check=True)
        plan = json.loads(out.stdout)
        self.assertEqual(plan["gate"], "exl3-dense-lfm3-subset")
        self.assertEqual(plan["thresholds"]["dequant_rel"], 1e-3)
        self.assertEqual(plan["thresholds"]["gemm_rel"], 2e-2)
        self.assertIn("parity", " ".join(plan["commands"].values()))
        if "selection_probe" in plan:
            self.assertTrue(plan["selection_probe"]["ok"], plan["selection_probe"])

    def test_missing_and_truncated_pack_fail_closed(self):
        with tempfile.TemporaryDirectory() as td:
            bad = os.path.join(td, "missing.exl3pack")
            out = subprocess.run([sys.executable, TOOL, "--phase", "select", "--pack", bad],
                                 capture_output=True, text=True)
            self.assertNotEqual(out.returncode, 0)
            rec = json.loads(out.stdout)
            self.assertFalse(rec["ok"])
            self.assertIn("not found", rec["error"])
            trunc = os.path.join(td, "trunc.exl3pack")
            if os.path.isfile(SYNTH_PACK):
                with open(SYNTH_PACK, "rb") as f:
                    data = f.read(512)
                with open(trunc, "wb") as f:
                    f.write(data)
                out = subprocess.run([sys.executable, TOOL, "--phase", "select", "--pack", trunc],
                                     capture_output=True, text=True)
                self.assertNotEqual(out.returncode, 0)
                self.assertFalse(json.loads(out.stdout)["ok"])

    def test_parity_missing_probe_fail_closed(self):
        if not os.path.isfile(SYNTH_PACK):
            self.skipTest("archived synthetic LFM3 pack not on node3")
        with tempfile.TemporaryDirectory() as td:
            out = subprocess.run([sys.executable, TOOL, "--phase", "parity", "--pack", SYNTH_PACK,
                                  "--probe", os.path.join(td, "no_probe"), "--workdir", td,
                                  "--gate-out", td], capture_output=True, text=True)
            self.assertNotEqual(out.returncode, 0)
            with open(os.path.join(td, "exl3_dense_lfm3_subset_receipt.json")) as f:
                rec = json.load(f)
            self.assertFalse(rec["ok"])
            self.assertIn("probe binary not found", rec["error"])

    def test_gate_receipt_fail_closed(self):
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "receipt.json")
            good = {"ok": True, "gate": "exl3-dense-lfm3-subset", "selected_n": 1, "max_dequant_rel": 0.0,
                    "max_gemm_rel": 0.0, "probe": {"ok": True, "negctls": {"ok": True}},
                    "rows": [{"ok": True, "repeat_bitwise": True, "dequant_calls": 1, "gemm_calls": 1}]}
            with open(p, "w") as f:
                json.dump(good, f)
            ok = subprocess.run([sys.executable, TOOL, "--phase", "gate", "--receipt", p],
                                capture_output=True, text=True)
            self.assertEqual(ok.returncode, 0, ok.stderr)
            for mutate in (
                lambda d: d.update(ok=False),
                lambda d: d.update(max_dequant_rel=0.002),
                lambda d: d.update(max_gemm_rel=0.03),
                lambda d: d["probe"].update(ok=False),
                lambda d: d["probe"]["negctls"].update(ok=False),
                lambda d: d["rows"][0].update(repeat_bitwise=False),
                lambda d: d["rows"][0].update(dequant_calls=2),
                lambda d: d.update(selected_n=0),
            ):
                import copy
                d = copy.deepcopy(good)
                mutate(d)
                with open(p, "w") as f:
                    json.dump(d, f)
                r = subprocess.run([sys.executable, TOOL, "--phase", "gate", "--receipt", p],
                                   capture_output=True, text=True)
                self.assertNotEqual(r.returncode, 0, d)


if __name__ == "__main__":
    unittest.main()
