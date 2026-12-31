#!/usr/bin/env python3
"""Lightweight tests for tools/exl3_lfm3_model_attach.py + frozen PREREG (card 1c3dab; no compile/GPU/weights)."""
import copy
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOL = os.path.join(ROOT, "tools", "exl3_lfm3_model_attach.py")
sys.path.insert(0, os.path.join(ROOT, "tools"))
import exl3_lfm3_model_attach as A  # noqa: E402
import exl3_pack as X  # noqa: E402


def good_receipt():
    return {
        "ok": True, "gate": A.EXPECTED_GATE,
        "model_config": {"model_type": "lfm3", "n_embd": 256, "q_dim": 256, "kv_dim": 128, "n_ff": 256,
                         "num_hidden_layers": 2},
        "host_parity": {"ok": True, "dequant_max_rel": 0.0, "gemm_max_rel": 0.0, "dequant_once": True,
                        "repeat_bitwise": True, "matrices": 3, "chunks": 2, "dequant_calls": 6, "gemm_calls": 6},
        "non_exl3_bit_identical": True,
        "fail_closed_negctls": {
            "ok": True, "all_rc1": True,
            "runtime": [{"name": n, "ok": True} for n in A.RUNTIME_NEGCTLS],
            "planted": [{"name": n, "rc": 1, "ok": True} for n in A.PLANTED_NEGCTLS],
        },
        "real_lfm3_subset": {"ok": True, "skipped": True, "reason": "W1 pack absent; no download"},
        "switches": {"pass": True, "registered": 852, "ceiling": 852},
        "doc_citations": {"pass": True},
        "prevalidation": {"ok": True, "admission_ready": True, "compile_mode": "full_compile",
                          "script_sha256": "0" * 64},
        "gpu_gate_receipt": {"exit_code": 0, "samples_n": 2, "psi_mem_avg10_max": 0.1,
                             "mem_available_min_gib": 50.0},
        "outer_gpu_gate_receipt": "exl3-lfm3-model-attach--driver-all.json",
    }


def _write_single_layer_lfm3_pack(path, with_attention=True):
    import numpy as np
    b = X.PackBuilder()
    b.model_config = {
        "model_type": "lfm3", "hidden_size": 256, "intermediate_size": 256, "num_hidden_layers": 1,
        "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 128, "vocab_size": 256,
        "norm_eps": 1e-5, "layer_types": ["full_attention"], "tie_word_embeddings": False,
    }
    b.source = {"tool": "test_exl3_lfm3_model_attach"}
    rng = np.random.default_rng(1234)
    def add_mat(name, k, n):
        k2 = 8
        suh = rng.integers(0x2000, 0x3000, size=k, dtype=np.uint16)
        svh = rng.integers(0x3C00, 0x3FFF, size=n, dtype=np.uint16)
        tr = rng.integers(0, 65536, size=(k // 16, n // 16, 8 * k2), dtype=np.uint16)
        b.add_matrix(name, k, n, k2, X.CB_MUL1, suh, svh, tr)
    p = "model.layers.0."
    add_mat(p + "feed_forward.w1", 256, 256)
    add_mat(p + "feed_forward.w3", 256, 256)
    add_mat(p + "feed_forward.w2", 256, 256)
    if with_attention:
        add_mat(p + "self_attn.q_proj", 256, 256)
        add_mat(p + "self_attn.k_proj", 256, 128)
        add_mat(p + "self_attn.v_proj", 256, 128)
        add_mat(p + "self_attn.o_proj", 256, 256)
    b.add_dense("model.embed_tokens.weight", "BF16", [256, 256], b"\x00" * (256 * 256 * 2))
    b.add_aux_file("tokenizer.json", b'{"model":{"type":"BPE"},"added_tokens":[]}')
    b.write(pathlib.Path(path))


class ModelAttachToolTests(unittest.TestCase):
    def test_dry_run_plan_fields_and_prereg(self):
        out = subprocess.run([sys.executable, TOOL, "--phase", "dry-run"], capture_output=True, text=True, check=True)
        plan = json.loads(out.stdout)
        self.assertEqual(plan["gate"], A.EXPECTED_GATE)
        self.assertEqual(plan["thresholds"]["dequant_max_rel"], 1e-3)
        self.assertEqual(plan["thresholds"]["gemm_max_rel"], 2e-2)
        self.assertEqual(plan["thresholds"]["switches_registered"], 852)
        self.assertTrue(plan["prereg"])
        for rel in A.BASELINE_FILES:
            self.assertEqual(len(plan["baseline_sha256"][rel] or ""), 64, rel)

    def test_selection_deterministic_and_manifest(self):
        with tempfile.TemporaryDirectory() as td:
            ckpt = pathlib.Path(td) / "ckpt"
            X.make_lfm3_fixture(ckpt, seed=1234)
            pack = pathlib.Path(td) / "lfm3.exl3pack"
            X.convert_checkpoint(ckpt, pack, config_file=ckpt / "config.json", tokenizer_file=ckpt / "tokenizer.json")
            s1 = A.select_subset(pack)
            s2 = A.select_subset(pack)
            self.assertEqual(s1["matrices"], s2["matrices"])
            self.assertEqual(s1["pack_sha256"], s2["pack_sha256"])
            self.assertIsNotNone(s1["mlp_layer"])
            self.assertIsNotNone(s1["attn_layer"])
            roles = {m["role"] for m in s1["matrices"]}
            self.assertTrue({"mlp_gate", "mlp_up", "mlp_down", "attn_q", "attn_k", "attn_v", "attn_o"} <= roles)
            self.assertLessEqual(len(s1["matrices"]), A.MAX_MATRICES)
            self.assertLessEqual(s1["selected_elems"], A.MAX_TOTAL_ELEMS)
            man = pathlib.Path(td) / "subset.tsv"
            A.write_manifest(s1, man)
            lines = [ln for ln in man.read_text().splitlines() if ln and not ln.startswith("#")]
            self.assertEqual(len(lines), len(s1["matrices"]))
            # tool dry-run --pack exposes deterministic selection probe
            out = subprocess.run([sys.executable, TOOL, "--phase", "dry-run", "--pack", str(pack)],
                                 capture_output=True, text=True, check=True)
            dr = json.loads(out.stdout)
            self.assertTrue(dr["selection_probe"]["ok"])
            self.assertTrue(dr["selection_probe"]["matrices"])

    def test_validator_roundtrip_falsy_zero_and_negctls(self):
        g = good_receipt()
        self.assertTrue(A.validate_gate_receipt_obj(g)[0])
        real = copy.deepcopy(g)
        real["real_lfm3_subset"] = {
            "ok": True, "skipped": False, "max_dequant_rel": 0.0, "max_gemm_rel": 0.0, "max_mlp_rel": 0.0,
            "repeat_bitwise": True, "non_exl3_bit_identical": True, "matrices": 7, "chunks": 1,
            "dequant_calls": 7, "gemm_calls": 7, "scheduled_rows": 7,
            "sequences": [{"layer": 0, "ok": True, "repeat_bitwise": True, "mlp_rel": 0.0, "chunks": 2,
                               "dequant_calls": 6, "gemm_calls": 6}],
        }
        self.assertTrue(A.validate_gate_receipt_obj(real)[0])
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td) / "r.json"
            p.write_text(json.dumps(real))
            self.assertTrue(A.validate_gate_receipt_file(p)[0])
            p.write_text('{"ok": true, "gate": "exl3-lfm3-model-attach"')
            self.assertFalse(A.validate_gate_receipt_file(p)[0])
        for mutate in (
            lambda d: d.update(ok=False),
            lambda d: d.update(gate="other"),
            lambda d: d["host_parity"].update(dequant_max_rel=None),
            lambda d: d["host_parity"].update(dequant_max_rel=0.002),
            lambda d: d["host_parity"].update(gemm_max_rel=0.03),
            lambda d: d["host_parity"].update(dequant_once=False),
            lambda d: d["host_parity"].update(repeat_bitwise=False),
            lambda d: d["host_parity"].update(dequant_calls=5),
            lambda d: d.update(non_exl3_bit_identical=False),
            lambda d: d["fail_closed_negctls"].update(all_rc1=False),
            lambda d: d["fail_closed_negctls"]["runtime"].pop(),
            lambda d: d["fail_closed_negctls"]["planted"].pop(),
            lambda d: d["fail_closed_negctls"]["planted"][0].update(rc=0),
            lambda d: d["real_lfm3_subset"].update(reason=""),
            lambda d: d["switches"].update(ceiling=853),
            lambda d: d.update(doc_citations={"pass": False}),
            lambda d: d["prevalidation"].update(admission_ready=False),
            lambda d: d["prevalidation"].update(compile_mode="lightweight"),
            lambda d: d["gpu_gate_receipt"].update(psi_mem_avg10_max=6.0),
            lambda d: d["gpu_gate_receipt"].update(samples_n=0),
            lambda d: d.pop("outer_gpu_gate_receipt"),
            lambda d: d.update(outer_gpu_gate_receipt=""),
            lambda d: d.update(outer_gpu_gate_receipt="other--driver-all.json"),
            lambda d: d["host_parity"].update(dequant_max_rel=float("nan")),
            lambda d: d["host_parity"].update(dequant_max_rel=-0.001),
            lambda d: d["host_parity"].update(gemm_max_rel=float("inf")),
            lambda d: d["gpu_gate_receipt"].update(psi_mem_avg10_max=float("nan")),
            lambda d: d["gpu_gate_receipt"].update(psi_mem_avg10_max=-1.0),
            lambda d: d["gpu_gate_receipt"].update(mem_available_min_gib=float("inf")),
        ):
            d = copy.deepcopy(g)
            mutate(d)
            self.assertFalse(A.validate_gate_receipt_obj(d)[0], d)
        for mutate in (
            lambda d: d["real_lfm3_subset"].update(max_dequant_rel=0.002),
            lambda d: d["real_lfm3_subset"].update(max_gemm_rel=0.03),
            lambda d: d["real_lfm3_subset"].update(max_mlp_rel=0.03),
            lambda d: d["real_lfm3_subset"].update(dequant_calls=6),
            lambda d: d["real_lfm3_subset"].update(repeat_bitwise=False),
            lambda d: d["real_lfm3_subset"].update(sequences=[]),
            lambda d: d["real_lfm3_subset"]["sequences"][0].update(mlp_rel=0.03),
            lambda d: d["real_lfm3_subset"].update(matrices=9, dequant_calls=9, gemm_calls=9),
            lambda d: d["real_lfm3_subset"].pop("scheduled_rows"),
            lambda d: d["real_lfm3_subset"].update(scheduled_rows=6),
            lambda d: d["real_lfm3_subset"].update(max_dequant_rel=float("nan")),
            lambda d: d["real_lfm3_subset"].update(max_gemm_rel=-0.001),
            lambda d: d["real_lfm3_subset"].update(max_mlp_rel=float("inf")),
            lambda d: d["real_lfm3_subset"]["sequences"][0].update(mlp_rel=-0.001),
        ):
            d = copy.deepcopy(real)
            mutate(d)
            self.assertFalse(A.validate_gate_receipt_obj(d)[0], d)
        # falsy zero valid on real subset too
        z = copy.deepcopy(real)
        z["real_lfm3_subset"]["max_mlp_rel"] = 0.0
        self.assertTrue(A.validate_gate_receipt_obj(z)[0])

    def test_selection_same_layer_attention_and_fail_closed(self):
        with tempfile.TemporaryDirectory() as td:
            pack = pathlib.Path(td) / "single.exl3pack"
            _write_single_layer_lfm3_pack(pack, with_attention=True)
            s = A.select_subset(pack)
            self.assertEqual(s["mlp_layer"], 0)
            self.assertEqual(s["attn_layer"], 0)
            roles = {m["role"] for m in s["matrices"]}
            self.assertEqual(roles, {"mlp_gate", "mlp_up", "mlp_down",
                                     "attn_q", "attn_k", "attn_v", "attn_o"})
            self.assertEqual(len(s["matrices"]), 7)
            no_attn = pathlib.Path(td) / "single_no_attn.exl3pack"
            _write_single_layer_lfm3_pack(no_attn, with_attention=False)
            with self.assertRaises(X.PackError):
                A.select_subset(no_attn)
            rc = subprocess.run([sys.executable, TOOL, "--phase", "select", "--pack", str(no_attn)],
                                capture_output=True, text=True)
            self.assertNotEqual(rc.returncode, 0)

    def test_prereg_hashes_and_missing_truncated_pack_refused(self):
        with tempfile.TemporaryDirectory() as td:
            rc = subprocess.run([sys.executable, TOOL, "--phase", "select", "--pack",
                                 str(pathlib.Path(td) / "missing.exl3pack")], capture_output=True, text=True)
            self.assertNotEqual(rc.returncode, 0)
            ckpt = pathlib.Path(td) / "ckpt"
            X.make_lfm3_fixture(ckpt, seed=1234)
            pack = pathlib.Path(td) / "lfm3.exl3pack"
            X.convert_checkpoint(ckpt, pack, config_file=ckpt / "config.json", tokenizer_file=ckpt / "tokenizer.json")
            trunc = pathlib.Path(td) / "trunc.exl3pack"
            trunc.write_bytes(pack.read_bytes()[:256])
            rc = subprocess.run([sys.executable, TOOL, "--phase", "select", "--pack", str(trunc)],
                                capture_output=True, text=True)
            self.assertNotEqual(rc.returncode, 0)
            base = {rel: A.sha256_file(pathlib.Path(ROOT) / rel) for rel in A.BASELINE_FILES}
            expected = A.parse_prereg_frozen_hashes(pathlib.Path(ROOT) / "docs/EXL3_LFM3_MODEL_ATTACH_PREREG.md")
            ok, errs = A.validate_baseline_hashes(expected, base)
            self.assertTrue(ok, errs)
            bad = dict(expected)
            bad[A.BASELINE_FILES[0]] = "f" * 64
            self.assertFalse(A.validate_baseline_hashes(bad, base)[0])


if __name__ == "__main__":
    unittest.main()
