#!/usr/bin/env python3
"""Tests + fail-closed negctls for tools/exl3_qfn_fullpath.py (synthetic QFN fullpath parity harness).

Run:
    python3 -m unittest tools.test_exl3_qfn_fullpath -v

Pure host, node3-safe: deterministic synthetic QFN-shaped canonical fixture only, no weights/downloads/GPU/compile.
"""
from __future__ import annotations

import copy
import json
import pathlib
import shutil
import subprocess
import sys
import tempfile
import unittest

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))
import exl3_pack as X  # noqa: E402
import exl3_qfn_fullpath as A  # noqa: E402
import exl3_qfn_validate as Q  # noqa: E402


def good_receipt():
    rows = []
    for layer, role, name in A.FIXED_SUBSET:
        rows.append({"name": name, "layer": layer, "role": role,
                     "k": 256, "n": 128 if role != "attn_o" else 256, "K": 4, "cb": 2, "rows": 2,
                     "dequant_rel": 0.0, "gemm_rel": 0.0, "repeat_bitwise": True,
                     "dequant_calls": 1, "gemm_calls": 1, "scheduled_used": name.endswith("gate_proj"),
                     "ok": True})
    probe_sha = A.sha256_file(REPO / "tools" / "exl3_qfn_fullpath_probe.cpp")
    return {
        "ok": True, "gate": A.EXPECTED_GATE, "utc": "2026-12-31T00:00:00Z",
        "script_sha256": probe_sha, "pack_sha256": "0" * 64,
        "fixture": {"sha256": "0" * 64, "bytes": 726788, "deterministic": True,
                    "family": "qwen4exp", "no_real_weights": True},
        "model_config": {"model_type": "qwen4exp", "n_embd": 256, "q_dim": 256, "kv_dim": 128,
                         "n_ff": 128, "num_hidden_layers": 2, "selected_layers": [0, 1],
                         "selected_matrices": 10},
        "host_parity": {"ok": True, "dequant_max_rel": 0.0, "gemm_max_rel": 0.0, "rows": 10,
                        "dequant_calls": 10, "gemm_calls": 10, "expected_calls": 10,
                        "repeat_bitwise": True, "scheduled_used": True},
        "probe": {"ok": True, "rc": 0, "checks": 126, "failed": 0, "scheduled_lookup_calls": 20,
                  "negctls": {"ok": True,
                              "runtime": [{"name": n, "ok": True} for n in A.RUNTIME_NEGCTLS],
                              "planted": [{"name": n, "rc": 1, "ok": True} for n in A.PLANTED_NEGCTLS]}},
        "rows": rows,
        "switches": {"pass": True, "registered": 852, "ceiling": 852},
        "doc_citations": {"pass": True},
        "prevalidation": {"ok": True, "admission_ready": True, "compile_mode": "full_compile",
                          "script_sha256": probe_sha},
        "gpu_gate_receipt": {"exit_code": 0, "samples_n": 2, "psi_mem_avg10_max": 0.1,
                             "mem_available_min_gib": 50.0},
        "outer_gpu_gate_receipt": f"{A.EXPECTED_GATE}--driver-all.json",
    }


class QfnFullpathTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = pathlib.Path(tempfile.mkdtemp(prefix="exl3_qfn_fullpath_"))
        cls.pack = cls.tmp / "qfn.exl3pack"
        cls.info = A.make_qfn_fullpath_fixture(cls.pack)
        cls.sub = A.select_subset(cls.pack)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    # ---- deterministic synthetic pack packing probe + QFN structural validation
    def test_fixture_deterministic_and_qfn_valid(self):
        p2 = self.tmp / "qfn2.exl3pack"
        i2 = A.make_qfn_fullpath_fixture(p2)
        self.assertEqual(self.info["sha256"], i2["sha256"])
        self.assertEqual(self.pack.read_bytes(), p2.read_bytes())
        self.assertGreater(self.info["bytes"], 0)
        qsum = Q.validate_qfn_pack(self.pack)
        self.assertEqual(qsum["family"], "qwen4exp")
        self.assertEqual(qsum["num_hidden_layers"], 2)
        self.assertEqual(qsum["expert_layers"], 2)
        self.assertEqual(qsum["matrices"], 11)   # lm_head + 3 layer0 MLP + 4 attn + 3 layer1 MLP

    def test_nested_text_config_fixture_valid(self):
        pn = self.tmp / "qfn_nested.exl3pack"
        A.make_qfn_fullpath_fixture(pn, nested_text_config=True)
        qsum = Q.validate_qfn_pack(pn)
        self.assertEqual(qsum["family"], "qwen4exp")
        sub = A.select_subset(pn)
        self.assertEqual(sub["selected_n"], A.EXPECTED_MATRICES)

    def test_fixed_subset_deterministic_and_complete(self):
        self.assertEqual(self.sub["selected_n"], 10)
        self.assertEqual(self.sub["selected_layers"], [0, 1])
        self.assertEqual([m["name"] for m in self.sub["matrices"]],
                         [n for _, _, n in A.FIXED_SUBSET])
        self.assertEqual([m["role"] for m in self.sub["matrices"]],
                         [r for _, r, _ in A.FIXED_SUBSET])
        for m in self.sub["matrices"]:
            self.assertEqual(m["cb"], 2)
            self.assertEqual(m["k2"], 8)
            self.assertEqual(m["K"], 4)
        self.assertEqual(self.sub["pack_sha256"], self.info["sha256"])

    def test_no_dense_projection_role_collision_with_exl3_subset(self):
        """Loader host mixed-layout invariant: fixed EXL3 layer has no raw dense recognised projection role."""
        pf = X.PackFile(self.pack, validate=True)
        role_bases = {
            "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
            "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
            "mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj", "mlp.shared_expert.down_proj",
        }
        for layer in (0, 1):
            prefix = f"model.layers.{layer}."
            for name in pf.dense:
                if name.startswith(prefix):
                    suf = name[len(prefix):]
                    if suf.endswith(".weight"):
                        suf = suf[:-len(".weight")]
                    self.assertNotIn(suf, role_bases, f"raw dense role {name} collides with EXL3 subset")

    def test_manifest_writer(self):
        mp = self.tmp / "subset.tsv"
        A.write_manifest(self.sub, mp)
        lines = [ln for ln in mp.read_text().splitlines() if ln and not ln.startswith("#")]
        self.assertEqual(len(lines), 10)
        self.assertTrue(lines[0].startswith("0 mlp_gate model.layers.0.mlp.shared_expert.gate_proj "))

    def test_missing_and_truncated_pack_refused(self):
        with self.assertRaises(X.PackError):
            A.select_subset(self.tmp / "missing.exl3pack")
        trunc = self.tmp / "trunc.exl3pack"
        trunc.write_bytes(self.pack.read_bytes()[:512])
        with self.assertRaises(Exception):
            A.select_subset(trunc)
        bad = self.tmp / "badmagic.exl3pack"
        raw = bytearray(self.pack.read_bytes())
        raw[0] ^= 0xFF
        bad.write_bytes(bytes(raw))
        with self.assertRaises(Exception):
            A.select_subset(bad)

    # ---- frozen plan / thresholds
    def test_dry_run_plan(self):
        p1 = self.tmp / "dry1.exl3pack"
        p2 = self.tmp / "dry2.exl3pack"
        A.make_qfn_fullpath_fixture(p1)
        A.make_qfn_fullpath_fixture(p2)
        plan = A.dry_run_plan(p1)
        self.assertEqual(plan["gate"], A.EXPECTED_GATE)
        self.assertEqual(plan["thresholds"]["dequant_max_rel"], 1e-3)
        self.assertEqual(plan["thresholds"]["gemm_max_rel"], 2e-2)
        self.assertEqual(plan["thresholds"]["expected_matrices"], 10)
        self.assertTrue(plan["selection_probe"]["ok"])
        self.assertEqual(p1.read_bytes(), p2.read_bytes())

    # ---- aggregate gate receipt schema (falsy-zero safe + negctls)
    def test_good_receipt_valid_falsy_zero(self):
        g = good_receipt()
        ok, err = A.validate_gate_receipt_obj(g, check_prereg=False)
        self.assertTrue(ok, err)
        self.assertEqual(g["host_parity"]["dequant_max_rel"], 0.0)
        # boundary values accepted
        g2 = copy.deepcopy(g)
        g2["host_parity"]["dequant_max_rel"] = 1e-3
        g2["host_parity"]["gemm_max_rel"] = 2e-2
        g2["rows"][0]["dequant_rel"] = 1e-3
        g2["rows"][0]["gemm_rel"] = 2e-2
        self.assertTrue(A.validate_gate_receipt_obj(g2, check_prereg=False)[0])

    def test_receipt_mutations_refused(self):
        g = good_receipt()
        mutations = [
            ("dequant_threshold", lambda d: d["host_parity"].update(dequant_max_rel=0.0011)),
            ("gemm_threshold", lambda d: d["host_parity"].update(gemm_max_rel=0.0201)),
            ("row_dequant", lambda d: d["rows"][0].update(dequant_rel=0.0011)),
            ("row_gemm", lambda d: d["rows"][0].update(gemm_rel=0.0201)),
            ("missing_field", lambda d: d["host_parity"].update(dequant_max_rel=None)),
            ("nan_metric", lambda d: d["host_parity"].update(dequant_max_rel=float("nan"))),
            ("inf_metric", lambda d: d["host_parity"].update(gemm_max_rel=float("inf"))),
            ("negative_metric", lambda d: d["host_parity"].update(dequant_max_rel=-0.1)),
            ("dequant_calls", lambda d: d["host_parity"].update(dequant_calls=9)),
            ("gemm_calls", lambda d: d["host_parity"].update(gemm_calls=9)),
            ("expected_calls", lambda d: d["host_parity"].update(expected_calls=9)),
            ("rows_count", lambda d: d["host_parity"].update(rows=9)),
            ("repeat_false", lambda d: d["host_parity"].update(repeat_bitwise=False)),
            ("scheduled_false", lambda d: d["host_parity"].update(scheduled_used=False)),
            ("row_repeat_false", lambda d: d["rows"][0].update(repeat_bitwise=False)),
            ("row_dequant_calls", lambda d: d["rows"][0].update(dequant_calls=2)),
            ("row_ok_false", lambda d: d["rows"][0].update(ok=False)),
            ("row_missing", lambda d: d["rows"].pop()),
            ("row_renamed", lambda d: d["rows"][0].update(name="model.layers.0.mlp.shared_expert.wrong")),
            ("runtime_negctl_missing", lambda d: d["probe"]["negctls"].update(runtime=[])),
            ("runtime_negctl_false", lambda d: d["probe"]["negctls"]["runtime"][0].update(ok=False)),
            ("runtime_negctl_partial", lambda d: d["probe"]["negctls"]["runtime"].pop()),
            ("planted_rc0", lambda d: d["probe"]["negctls"]["planted"][0].update(rc=0)),
            ("planted_missing", lambda d: d["probe"]["negctls"].update(planted=[])),
            ("negctl_ok_false", lambda d: d["probe"]["negctls"].update(ok=False)),
            ("probe_failed", lambda d: d["probe"].update(failed=1)),
            ("probe_rc", lambda d: d["probe"].update(rc=1)),
            ("scheduled_lookups", lambda d: d["probe"].update(scheduled_lookup_calls=0)),
            ("fixture_deterministic_false", lambda d: d["fixture"].update(deterministic=False)),
            ("fixture_family", lambda d: d["fixture"].update(family="lfm3")),
            ("fixture_bytes", lambda d: d["fixture"].update(bytes=0)),
            ("model_type", lambda d: d["model_config"].update(model_type="llama")),
            ("model_layers", lambda d: d["model_config"].update(selected_layers=[0])),
            ("switches_reg", lambda d: d["switches"].update(registered=853)),
            ("switches_ceiling", lambda d: d["switches"].update(ceiling=853)),
            ("switches_pass", lambda d: d["switches"].update({"pass": False})),
            ("doc_citations", lambda d: d["doc_citations"].update({"pass": False})),
            ("pv_admission", lambda d: d["prevalidation"].update(admission_ready=False)),
            ("pv_compile_mode", lambda d: d["prevalidation"].update(compile_mode="lightweight_node3_prevalidation")),
            ("pv_sha", lambda d: d["prevalidation"].update(script_sha256="a" * 64)),
            ("script_sha", lambda d: d.update(script_sha256="xyz")),
            ("pack_sha", lambda d: d.update(pack_sha256="xyz")),
            ("psi", lambda d: d["gpu_gate_receipt"].update(psi_mem_avg10_max=6.0)),
            ("mem", lambda d: d["gpu_gate_receipt"].update(mem_available_min_gib=1.0)),
            ("gpu_exit", lambda d: d["gpu_gate_receipt"].update(exit_code=1)),
            ("gpu_samples", lambda d: d["gpu_gate_receipt"].update(samples_n=0)),
            ("outer_missing", lambda d: d.pop("outer_gpu_gate_receipt")),
            ("outer_wrong", lambda d: d.update(outer_gpu_gate_receipt="wrong.json")),
            ("gate_wrong", lambda d: d.update(gate="other")),
            ("ok_false", lambda d: d.update(ok=False)),
        ]
        for name, mut in mutations:
            d = copy.deepcopy(g)
            mut(d)
            ok, _ = A.validate_gate_receipt_obj(d, check_prereg=False)
            self.assertFalse(ok, f"mutation {name} should have been refused")
        # truncated JSON through CLI gate phase
        rp = self.tmp / "trunc_receipt.json"
        rp.write_text('{"ok": true, "rows": [')
        r = subprocess.run([sys.executable, str(REPO / "tools/exl3_qfn_fullpath.py"),
                            "--phase", "gate", "--receipt", str(rp)],
                           capture_output=True, text=True)
        self.assertNotEqual(r.returncode, 0)

    def test_prereg_frozen_hashes_match(self):
        prereg = REPO / "docs" / "EXL3_QFN_FULLPATH_PARITY_PREREG.md"
        self.assertTrue(prereg.is_file(), "PREREG doc missing")
        pm = A.parse_prereg_frozen_hashes(prereg)
        actual = {rel: (A.sha256_file(REPO / rel) if (REPO / rel).is_file() else None)
                  for rel in A.BASELINE_FILES}
        ok, errs = A.validate_baseline_hashes(pm, actual)
        self.assertTrue(ok, "; ".join(errs))


if __name__ == "__main__":
    unittest.main()
