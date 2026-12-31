#!/usr/bin/env python3
"""Host-only tests for tools/exl3_dense_lfm3_subset.py (card exl3-dense-lfm3-subset; no compile/GPU/weights).

Builds its own tiny canonical LFM3 pack in a temp dir (never skips on node2/node3), tests deterministic selection,
dry-run, fail-closed missing/truncated pack + missing probe, gate validator (gpu_gate receipt, bf16 probe, pack
sha, rows count, expert consistency), and a fake-probe parity round-trip that exercises the FP16 w16 (<f2)
comparison path (P0 regression coverage).
"""
import json
import os
import pathlib
import stat
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOL = os.path.join(ROOT, "tools", "exl3_dense_lfm3_subset.py")
sys.path.insert(0, os.path.join(ROOT, "tools"))
import exl3_dense_lfm3_subset as S  # noqa: E402
import exl3_pack as X  # noqa: E402


def build_pack(td: pathlib.Path) -> pathlib.Path:
    ckpt = td / "ckpt"
    X.make_lfm3_fixture(ckpt, seed=1234)
    pack = td / "lfm3_fixture.exl3pack"
    X.convert_checkpoint(ckpt, pack, config_file=ckpt / "config.json", tokenizer_file=ckpt / "tokenizer.json")
    return pack


class SubsetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.td = pathlib.Path(tempfile.mkdtemp(prefix="lfm3_subset_test_"))
        cls.pack = build_pack(cls.td)

    @classmethod
    def tearDownClass(cls):
        import shutil
        shutil.rmtree(cls.td, ignore_errors=True)

    def test_selection_deterministic_in_test_fixture(self):
        sub1 = S.select_subset(self.pack)
        sub2 = S.select_subset(self.pack)
        self.assertEqual(sub1["matrices"], sub2["matrices"])
        self.assertTrue(1 <= len(sub1["matrices"]) <= S.MAX_MATRICES)
        self.assertLessEqual(len(sub1["selected_layers"]), S.MAX_LAYERS)
        self.assertLessEqual(sub1["selected_elems"], S.MAX_TOTAL_ELEMS)
        self.assertEqual(sub1["expert_layouts_present"], 0)
        self.assertEqual(sub1["expert_set"], [])
        self.assertIsNotNone(sub1["bf16_dense_probe"])
        self.assertTrue(sub1["bf16_dense_probe"]["bit_identical_reread"])
        self.assertEqual([m["name"] for m in sub1["matrices"]],
                         ["model.layers.0.self_attn.q_proj", "model.layers.1.self_attn.q_proj"])

    def test_dry_run_plan_and_selection_probe(self):
        out = subprocess.run([sys.executable, TOOL, "--phase", "dry-run", "--pack", str(self.pack)],
                             capture_output=True, text=True, check=True)
        plan = json.loads(out.stdout)
        self.assertEqual(plan["gate"], "exl3-dense-lfm3-subset")
        self.assertEqual(plan["thresholds"]["dequant_rel"], 1e-3)
        self.assertEqual(plan["thresholds"]["gemm_rel"], 2e-2)
        self.assertIn("parity", " ".join(plan["commands"].values()))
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
            with open(self.pack, "rb") as f:
                data = f.read(512)
            with open(trunc, "wb") as f:
                f.write(data)
            out = subprocess.run([sys.executable, TOOL, "--phase", "select", "--pack", trunc],
                                 capture_output=True, text=True)
            self.assertNotEqual(out.returncode, 0)
            self.assertFalse(json.loads(out.stdout)["ok"])

    def test_parity_missing_probe_fail_closed(self):
        with tempfile.TemporaryDirectory() as td:
            out = subprocess.run([sys.executable, TOOL, "--phase", "parity", "--pack", str(self.pack),
                                  "--probe", os.path.join(td, "no_probe"), "--workdir", td,
                                  "--gate-out", td], capture_output=True, text=True)
            self.assertNotEqual(out.returncode, 0)
            with open(os.path.join(td, "exl3_dense_lfm3_subset_receipt.json")) as f:
                rec = json.load(f)
            self.assertFalse(rec["ok"])
            self.assertIn("probe binary not found", rec["error"])

    def _good_gate_inputs(self, td: pathlib.Path):
        rec_path = td / "exl3_dense_lfm3_subset_receipt.json"
        good = {"ok": True, "gate": "exl3-dense-lfm3-subset", "selected_n": 1,
                "max_dequant_rel": 0.0, "max_gemm_rel": 0.0,
                "pack_sha256": S.sha256_file(self.pack),
                "bf16_dense_probe": {"name": "model.layers.0.self_attn.gate_proj.weight",
                                     "blob_bytes": 1024, "bit_identical_reread": True,
                                     "sha256": "0" * 64},
                "expert_layouts_present": 0, "expert_set": [],
                "probe": {"ok": True, "failed": 0, "negctls": {"ok": True}},
                "rows": [{"ok": True, "dequant_rel": 0.0, "gemm_rel": 0.0, "repeat_bitwise": True,
                          "dequant_calls": 1, "gemm_calls": 1}]}
        rec_path.write_text(json.dumps(good))
        gg = td / "exl3-dense-lfm3-subset--parity.json"
        gg.write_text(json.dumps({"exit_code": 0, "samples_n": 2, "psi_mem_avg10_max": 0.1,
                                  "mem_available_min_gib": 50.0}))
        return rec_path, good, gg

    def test_gate_receipt_fail_closed(self):
        with tempfile.TemporaryDirectory() as td:
            td = pathlib.Path(td)
            rec_path, good, gg = self._good_gate_inputs(td)
            ok = subprocess.run([sys.executable, TOOL, "--phase", "gate", "--receipt", str(rec_path),
                                 "--pack", str(self.pack)], capture_output=True, text=True)
            self.assertEqual(ok.returncode, 0, ok.stdout + ok.stderr)

            def run_mutated(mutate):
                import copy
                d = copy.deepcopy(good)
                mutate(d)
                rec_path.write_text(json.dumps(d))
                r = subprocess.run([sys.executable, TOOL, "--phase", "gate", "--receipt", str(rec_path),
                                    "--pack", str(self.pack)], capture_output=True, text=True)
                return r.returncode

            for mutate in (
                lambda d: d.update(ok=False),
                lambda d: d.update(max_dequant_rel=0.002),
                lambda d: d.update(max_gemm_rel=0.03),
                lambda d: d["probe"].update(ok=False),
                lambda d: d["probe"]["negctls"].update(ok=False),
                lambda d: d["rows"][0].update(repeat_bitwise=False),
                lambda d: d["rows"][0].update(dequant_calls=2),
                lambda d: d["rows"][0].update(dequant_rel=0.005),
                lambda d: d.update(selected_n=0),
                lambda d: d["rows"].append(d["rows"][0]),   # rows != selected_n
                lambda d: d.update(pack_sha256=""),
                lambda d: d.update(pack_sha256="1" * 64),   # mismatch vs --pack verified separately below
                lambda d: d.update(bf16_dense_probe=None),
                lambda d: d["bf16_dense_probe"].update(bit_identical_reread=False),
                lambda d: d["bf16_dense_probe"].update(sha256=""),
                lambda d: d.update(expert_set=[{"sha256": "0" * 64}]),  # non-empty with layouts 0
                lambda d: d.pop("expert_layouts_present"),  # missing field refused
            ):
                self.assertNotEqual(run_mutated(mutate), 0, mutate)
            # tampered pack sha with --pack mismatch
            rec_path.write_text(json.dumps({**good, "pack_sha256": "1" * 64}))
            r = subprocess.run([sys.executable, TOOL, "--phase", "gate", "--receipt", str(rec_path),
                                "--pack", str(self.pack)], capture_output=True, text=True)
            self.assertNotEqual(r.returncode, 0)
            # gpu_gate fail-closed variants
            rec_path.write_text(json.dumps(good))
            for bad_gg in (
                {"exit_code": 1, "samples_n": 2, "psi_mem_avg10_max": 0.1, "mem_available_min_gib": 50.0},
                {"exit_code": 0, "samples_n": 0, "psi_mem_avg10_max": 0.1, "mem_available_min_gib": 50.0},
                {"exit_code": 0, "samples_n": 2, "psi_mem_avg10_max": 6.0, "mem_available_min_gib": 50.0},
                {"exit_code": 0, "samples_n": 2, "psi_mem_avg10_max": 0.1, "mem_available_min_gib": 1.0},
                {"exit_code": 0, "samples_n": 2, "psi_mem_avg10_max": None, "mem_available_min_gib": 50.0},
            ):
                gg.write_text(json.dumps(bad_gg))
                r = subprocess.run([sys.executable, TOOL, "--phase", "gate", "--receipt", str(rec_path),
                                    "--pack", str(self.pack)], capture_output=True, text=True)
                self.assertNotEqual(r.returncode, 0, bad_gg)
            gg.unlink()
            r = subprocess.run([sys.executable, TOOL, "--phase", "gate", "--receipt", str(rec_path)],
                               capture_output=True, text=True)
            self.assertNotEqual(r.returncode, 0)

    def test_fake_probe_parity_roundtrip_w16_fp16_path(self):
        """Exercise phase_parity end-to-end (incl. w16 `<f2` decoding) with a fake numpy-reference probe."""
        with tempfile.TemporaryDirectory() as td:
            td = pathlib.Path(td)
            fake = td / "fake_probe.py"
            fake.write_text('''#!/usr/bin/env python3
import argparse, json, pathlib, sys
import numpy as np
sys.path.insert(0, %r)
import exl3_pack as X
import exl3_ref as R
ap = argparse.ArgumentParser()
for k in ("--pack","--manifest","--workdir","--receipt","--n-embd","--q-dim","--kv-dim","--n-ff","--rows","--max-elems"):
    ap.add_argument(k, default="")
a = ap.parse_args()
pf = X.PackFile(pathlib.Path(a.pack), validate=True)
rows = []
for line in pathlib.Path(a.manifest).read_text().splitlines():
    if not line.strip() or line.startswith("#"): continue
    layer, role, name, k, n, K, cb, boff, bbytes = line.split()
    k, n, rows_n = int(k), int(n), int(a.rows)
    m = pf.matrices[name]
    blob = pf.read_matrix_blob(name)
    suh = np.frombuffer(blob[:2*k], dtype="<f2")
    svh = np.frombuffer(blob[2*k:2*(k+n)], dtype="<f2")
    tr = np.frombuffer(blob[2*(k+n):], dtype="<u2").reshape(k//16, n//16, 8*m["k2"])
    ref = R.weight(tr, suh, svh)
    # deterministic x bits formula matching probe; fake uses its own x file (parity harness reads x file)
    x = (0.1 * np.sin(np.arange(rows_n * k) * 0.17 + 0.3)).astype("<f2").reshape(rows_n, k)
    w16 = ref.astype("<f2").reshape(k, n).T  # engine row layout [n][k] fp16 bits
    y = (x.astype(np.float64) @ ref).astype("<f4")
    stem = str(len(rows)) + "_" + name
    wf = pathlib.Path(a.workdir) / (stem + ".w16")
    xf = pathlib.Path(a.workdir) / (stem + ".x16")
    yf = pathlib.Path(a.workdir) / (stem + ".y32")
    wf.write_bytes(w16.tobytes()); xf.write_bytes(x.tobytes()); yf.write_bytes(y.tobytes())
    rows.append({"layer": int(layer), "role": role, "name": name, "k": k, "n": n, "K": int(K),
                 "cb": int(cb), "rows": rows_n, "dequant_calls": 1, "gemm_calls": 1,
                 "repeat_dequant_calls": 1, "repeat_bitwise": True,
                 "w16_file": str(wf), "y_file": str(yf), "x_file": str(xf)})
pathlib.Path(a.receipt).write_text(json.dumps({"ok": True, "checks": len(rows)*5, "failed": 0,
    "error": "", "rows": rows, "negctls": {"ok": True, "cases": ["missing","short_blob","corrupt_descriptor"]}}))
''' % os.path.join(ROOT, "tools"))
            fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
            out = subprocess.run([sys.executable, TOOL, "--phase", "parity", "--pack", str(self.pack),
                                  "--probe", str(fake), "--workdir", str(td), "--gate-out", str(td),
                                  "--rows", "2"], capture_output=True, text=True)
            self.assertEqual(out.returncode, 0, out.stdout[-1000:] + out.stderr[-1000:])
            with open(td / "exl3_dense_lfm3_subset_receipt.json") as f:
                rec = json.load(f)
            self.assertTrue(rec["ok"])
            self.assertEqual(rec["selected_n"], len(rec["rows"]))
            self.assertEqual(rec["expert_layouts_present"], 0)
            self.assertEqual(rec["expert_set"], [])
            self.assertLessEqual(rec["max_dequant_rel"], 1e-3)
            self.assertLessEqual(rec["max_gemm_rel"], 2e-2)
            for row in rec["rows"]:
                self.assertTrue(row["ok"])
                self.assertLessEqual(row["dequant_rel"], 1e-3)
                self.assertLessEqual(row["gemm_rel"], 2e-2)


if __name__ == "__main__":
    unittest.main()
