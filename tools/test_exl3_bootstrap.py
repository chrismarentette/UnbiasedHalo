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
        self.assertEqual(d["source_set"], "data/quant_quality/v1")
        self.assertEqual([s["name"] for s in d["segments"]], B.SEGMENTS)
        for s in d["segments"]:
            self.assertEqual(len(s["ids"]), 1000)
            self.assertTrue(all(0 <= i < 128000 for i in s["ids"]))

    def test_lfm3_config_and_layer_types_from_probe(self):
        if not GGUF.exists():
            self.skipTest("on-hand LFM3 GGUF not on this node")
        r = B.inspect_gguf(GGUF)
        cfg = r["proposed_config"]
        self.assertEqual(cfg["architectures"], ["Lfm3ForCausalLM"])
        self.assertEqual(cfg["layer_types"],
                         ["conv", "conv", "full_attention", "conv"] + ["sliding_attention", "conv", "full_attention", "conv"] * 5)
        self.assertEqual(cfg["layer_types"].count("sliding_attention"), 5)
        self.assertEqual(cfg["norm_eps"], 1e-5)
        self.assertEqual(cfg["rope_parameters"]["full_attention"]["partial_rotary_factor"], 0.5)
        self.assertNotIn("partial_rotary_factor", cfg["rope_parameters"]["sliding_attention"])
        self.assertEqual(cfg["conv_L_cache"], 7)
        self.assertFalse(cfg["conv_bias"])
        self.assertTrue(cfg["tie_word_embeddings"])
        self.assertEqual(r["unverified_names"], ["rope_freqs.weight"])
        # footprint sanity incl ExLlamaV3 default head6/embed16 total
        f4 = [x for x in r["footprint"] if x["K"] == 4][0]
        self.assertEqual(f4["exllamav3_default_head6_embed16"]["total_gib"], 1.358)
        self.assertEqual(f4["embed_exl3"]["dense_bytes"], 2272512)

    def test_hf_emitter_tokenizer_schema_from_gguf(self):
        if not GGUF.exists():
            self.skipTest("on-hand LFM3 GGUF not on this node")
        import exl3_bootstrap as B2
        import exl3_hf as H
        md = B2.G.GGUFFile(GGUF).metadata
        tj = H.build_tokenizer_json(md)
        self.assertEqual(len(tj["model"]["vocab"]), 124893)
        self.assertEqual(len(tj["model"]["added_tokens"]) if "added_tokens" in tj["model"] else len(tj["added_tokens"]), 140)
        self.assertEqual(len(tj["model"]["merges"]), 293320)
        self.assertIsInstance(tj["model"]["merges"][0], list)
        self.assertTrue(tj["model"]["ignore_merges"])
        self.assertEqual(tj["decoder"]["add_prefix_space"], True)
        self.assertEqual(tj["post_processor"]["type"], "ByteLevel")
        sp = {a["id"]: a["special"] for a in tj["added_tokens"]}
        self.assertTrue(sp[124893])
        self.assertFalse(sp[124901])       # <think>
        self.assertFalse(sp[124905])       # <|tool_call_start|>
        cfg = H.build_config_json(B2.inspect_gguf(GGUF))
        self.assertEqual(cfg["norm_eps"], 1e-5)
        self.assertEqual(cfg["rope_parameters"]["sliding_attention"], {"rope_theta": 10000.0, "rope_type": "default"})
        self.assertNotIn("_status", cfg)
        # metadata-only emit report: dense rule lists all 11 self_attn.gate_proj matrices (not empty)
        with tempfile.TemporaryDirectory() as td:
            rep = H.emit_hf(GGUF, pathlib.Path(td), verify=False, emit_weights=False)
            self.assertEqual(len(rep["dense_rule"]), 11)
            self.assertTrue(all(x.endswith("attn_gate.weight") for x in rep["dense_rule"]))
            self.assertEqual(rep["exllamav3_upstream"]["commit"], "ae654789ee8e6d836c6f9ff9f9fec0200454c850")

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

    def test_reference_odd_k2_and_rectangular_shapes(self):
        rng = np.random.default_rng(7)
        for k2 in (3, 5, 7):
            words = 8 * k2
            tiles = rng.integers(0, 65536, size=(2, words), dtype=np.uint16)
            got = X.tile_states(tiles)
            # independent bitwise extraction, MSB-first from little-endian uint32 words
            for ti in range(2):
                w = tiles[ti].view("<u4")
                bits = [(int(x) >> (31 - i)) & 1 for x in w for i in range(32)]
                end = 0
                for t in range(256):
                    end += k2 // 2 + (k2 % 2 and t % 2)
                    st = 0
                    for i in range(end - 16, end):
                        st = (st << 1) | bits[i % len(bits)]
                    self.assertEqual(int(got[ti, t]), st, f"k2 {k2} tile {ti} step {t}")
        # rectangular 128x384, K=4
        tr = rng.integers(0, 65536, size=(8, 24, 64), dtype=np.uint16)
        suh = np.ones(128, np.float16)
        svh = np.ones(384, np.float16)
        w = X.weight(tr, suh, svh)
        self.assertEqual(w.shape, (128, 384))
        self.assertTrue(np.isfinite(w).all())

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
