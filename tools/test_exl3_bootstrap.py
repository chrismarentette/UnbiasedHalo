"""Tests for the node3 EXL3 bootstrap probe/reference (no GPU, no torch, no downloads)."""
import json
import pathlib
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import exl3_bootstrap as B  # noqa: E402
import exl3_ref as X  # noqa: E402
import numpy as np  # noqa: E402

GGUF = pathlib.Path("/home/ctmar/models/LFM3-Omni-2B/LFM3-Omni-2B-BF16.gguf")


class BootstrapProbeTest(unittest.TestCase):
    def test_quantized_synthetic_gguf_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p = pathlib.Path(d) / "q4.gguf"
            B._write_synthetic_gguf(p, 2)
            r = B.inspect_gguf(p)
            self.assertTrue(any("non-lossless" in x for x in r["issues"]))

    def test_lfm3_gguf_probe_when_present(self):
        if not GGUF.exists():
            self.skipTest("on-hand LFM3 GGUF not on this node")
        r = B.inspect_gguf(GGUF)
        self.assertEqual(r["issues"], [])
        self.assertEqual(r["tensor_types"], {"BF16": 154, "F32": 133})
        self.assertEqual(r["unmapped"], [])
        self.assertEqual(r["arch"], "lfm3")
        self.assertEqual(r["file_bytes"] - r["data_start"], r["total_tensor_bytes"])
        self.assertEqual(len(r["proposed_config"]["layer_types"]), 24)
        self.assertTrue(r["proposed_config"]["tie_word_embeddings"])
        # attn_gate [2048, 16] is not EXL3-eligible; it must be in dense_only
        self.assertIn("blk.2.attn_gate.weight", [d["name"] for d in r["dense_only"]])

    def test_ruler_ids_file(self):
        p = HERE.parent / "data" / "quant_quality" / "v1_lfm3" / "set.ids.json"
        d = json.loads(p.read_text())
        self.assertTrue(d["roundtrip_exact"])
        self.assertEqual([s["name"] for s in d["segments"]], B.SEGMENTS)
        for s in d["segments"]:
            self.assertEqual(len(s["ids"]), 1000)
            self.assertTrue(all(0 <= i < 128000 for i in s["ids"]))

    def test_reference_decoder_round_trips_identity_scales(self):
        rng = np.random.default_rng(0)
        tr = rng.integers(0, 65536, size=(8, 8, 32), dtype=np.uint16)   # 128x128, K=2
        suh = np.ones(128, np.float16)
        svh = np.ones(128, np.float16)
        w = X.weight(tr, suh, svh)
        self.assertEqual(w.shape, (128, 128))
        self.assertTrue(np.isfinite(w).all())
        # apply == x @ weight
        x = rng.standard_normal(128)
        self.assertLess(np.abs(X.apply(tr, suh, svh, x) - x @ w).max(), 1e-12)
        # non-Hadamard-aligned axes are refused
        with self.assertRaises(ValueError):
            X.weight(tr[:2, :2], np.ones(32, np.float16), np.ones(32, np.float16))

    def test_reference_affine_and_fp16_codebook_are_close(self):
        rng = np.random.default_rng(1)
        tr = rng.integers(0, 65536, size=(8, 8, 64), dtype=np.uint16)
        suh = np.ones(128, np.float16)
        svh = np.ones(128, np.float16)
        wa = X.weight(tr, suh, svh, affine=True)
        wf = X.weight(tr, suh, svh, affine=False).astype(np.float64)
        rel = np.abs(wa - wf).max() / max(np.abs(wf).max(), 1e-12)
        self.assertLess(rel, 2e-3)


if __name__ == "__main__":
    unittest.main()
