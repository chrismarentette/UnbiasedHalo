"""Tests for the frozen ruler metrics, gate evaluator, backend interface and quantize dry-run harness."""
import argparse
import json
import math
import pathlib
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import exl3_ruler as R  # noqa: E402
import exl3_backends as B  # noqa: E402
import exl3_quantize as Q  # noqa: E402
from safetensors_io import write_safetensors  # noqa: E402


def make_rows(n=4995, degrade=False):
    """Compact synthetic ruler: ids ref/run same; target=0; ref topk 0..63 (0 highest).
    degrade=False: run identical (KL 0). degrade=True: run top-64 uniform -> KL ~ log(64)-small, PPL ratio e^5."""
    rows = []
    for seg in R.SEGMENTS:
        for i in range(999):
            ref_top = [[0, 0.0]] + [[t, -10.0] for t in range(1, 64)]
            if degrade:
                run_top = [[t, -5.0] for t in range(64)]
                run_tlp = -5.0
            else:
                run_top = ref_top
                run_tlp = 0.0
            rows.append(({"type": "pos", "seg": seg, "i": i, "pos": i, "target": 0, "finite": True,
                          "target_logp": 0.0, "argmax": 0, "argmax_logp": 0.0, "topk": ref_top},
                         {"type": "pos", "seg": seg, "i": i, "pos": i, "target": 0, "finite": True,
                          "target_logp": run_tlp, "argmax": 0, "argmax_logp": run_tlp,
                          "topk": run_top}))
    return rows


class RulerTest(unittest.TestCase):
    def _write(self, path, meta, rows):
        with open(path, "w") as f:
            f.write(json.dumps(meta) + "\n")
            for r in rows:
                f.write(json.dumps(r) + "\n")

    def test_compare_identical_and_degraded_and_mixed_ruler_refusal(self):
        with tempfile.TemporaryDirectory() as td:
            td = pathlib.Path(td)
            ref_rows, run_rows = zip(*make_rows(degrade=False))
            meta = {"type": "meta", "ids_sha256": "abc", "topk": 64}
            self._write(td / "ref.jsonl", meta, ref_rows)
            self._write(td / "run.jsonl", meta, run_rows)
            r = R.compare_runs(td / "ref.jsonl", td / "run.jsonl")
            self.assertFalse(r["issues"])
            self.assertEqual(r["positions_total"], 4995)
            self.assertLess(r["metrics"]["mean_kl"], 1e-12)
            self.assertEqual(r["metrics"]["top1_agreement"], 1.0)
            self.assertAlmostEqual(r["metrics"]["ppl_ratio"], 1.0)
            self.assertTrue(R.evaluate_p1(r["metrics"], "primary")["ok"])
            # degraded run fails P1 and target_logp lowers PPL
            _, bad_rows = zip(*make_rows(degrade=True))
            self._write(td / "bad.jsonl", meta, bad_rows)
            rb = R.compare_runs(td / "ref.jsonl", td / "bad.jsonl")
            self.assertGreater(rb["metrics"]["mean_kl"], 0.1)
            self.assertGreater(rb["metrics"]["ppl_ratio"], 1.03)
            self.assertFalse(R.evaluate_p1(rb["metrics"], "primary")["ok"])
            # mixed ruler ids refused
            self._write(td / "mix.jsonl", {"type": "meta", "ids_sha256": "other", "topk": 64}, bad_rows)
            rm = R.compare_runs(td / "ref.jsonl", td / "mix.jsonl")
            self.assertTrue(any("mixed rulers" in x for x in rm["issues"]))

    def test_top1_mismatch_and_missing_run_token_fallback(self):
        ref = {"type": "pos", "seg": "code", "i": 0, "pos": 0, "target": 1, "finite": True, "target_logp": -0.1,
               "argmax": 0, "argmax_logp": -0.1,
               "topk": [[0, -0.1]] + [[i, -5.0 - i * 0.01] for i in range(1, 64)]}
        # run lists argmax token 9 only; token 0 missing -> gets run 64th logp, argmax differs
        run = {"type": "pos", "seg": "code", "i": 0, "pos": 0, "target": 1, "finite": True, "target_logp": -0.1,
               "argmax": 9, "argmax_logp": -0.2,
               "topk": [[9, -0.2]] + [[i, -2.0 - i * 0.01] for i in range(1, 64)]}
        m = R._metrics_for([("code", 0)], {("code", 0): ref}, {("code", 0): run})
        self.assertEqual(m["positions"], 1)
        self.assertEqual(m["top1_agreement"], 0.0)
        self.assertGreater(m["mean_kl"], 0.0)
        self.assertTrue(math.isfinite(m["mean_kl"]))

    def test_numpy_backend_score_and_compare_self(self):
        with tempfile.TemporaryDirectory() as td:
            td = pathlib.Path(td)
            vocab, seq = 16, 5
            logits = [[(i * 3 + j) % 5 for j in range(vocab)] for i in range(seq)]
            be = B.NumpyForwardBackend(lambda ids: logits)
            payload = {"version": "test", "roundtrip_exact": True,
                       "segments": [{"name": "code", "ids": [1, 2, 3, 4, 5]}]}
            ids_path = td / "ids.json"
            ids_path.write_text(json.dumps(payload))
            meta = R.score_run(be, payload, ids_path, td / "run.jsonl")
            self.assertEqual(meta["positions"], 4)   # len(ids)-1
            self.assertEqual(meta["finite_positions"], 4)
            rows = [json.loads(l) for l in (td / "run.jsonl").read_text().splitlines()]
            pos = [x for x in rows if x["type"] == "pos"]
            self.assertEqual(len(pos), 4)
            self.assertEqual(len(pos[0]["topk"]), 64) if vocab >= 64 else None
            # topk is min(topk, vocab) via argsort[:64] -> 16 here; compare requires topk 64, check score with vocab 64
            logits64 = [[(i * 3 + j) % 5 for j in range(64)] for i in range(seq)]
            be64 = B.NumpyForwardBackend(lambda ids: logits64)
            R.score_run(be64, payload, ids_path, td / "ref.jsonl")
            c = R.compare_runs(td / "ref.jsonl", td / "run.jsonl")
            self.assertTrue(any("topk" in x for x in c["issues"]))
            R.score_run(be64, payload, ids_path, td / "run64.jsonl")
            c2 = R.compare_runs(td / "ref.jsonl", td / "run64.jsonl")
            self.assertFalse(c2["issues"])
            self.assertLess(c2["metrics"]["mean_kl"], 1e-12)

    def test_gates_artifacts_and_negctl(self):
        with tempfile.TemporaryDirectory() as td:
            d = pathlib.Path(td)
            (d / "probe.json").write_text(json.dumps({
                "issues": [], "tensor_types": {"BF16": 154, "F32": 133},
                "file_bytes": 100, "data_start": 10, "total_tensor_bytes": 90}))
            (d / "hf_validate.json").write_text(json.dumps({
                "ok": True, "hashes_verified": True, "checked_tensors": 287, "issues": []}))
            (d / "parity.json").write_text(json.dumps({
                "ok": True, "tier": 1, "scope": "internal", "rows": [{"ok": True}],
                "negctl": {"ok": True}}))
            (d / "compare.json").write_text(json.dumps({
                "issues": [], "positions_total": 4995, "metrics": {"mean_kl": 0.02, "top1_agreement": 0.95,
                                                                   "ppl_ratio": 1.01},
                "gates": {"P0_finite_and_complete": {"ok": True},
                          "P1_quality": {"ok": True}}},
                indent=2))
            r = R.evaluate_artifacts(d)
            self.assertTrue(r["ok"], r)
            # negctl: flip G0b hash flag -> fail
            hv = json.loads((d / "hf_validate.json").read_text())
            hv["hashes_verified"] = False
            (d / "hf_validate.json").write_text(json.dumps(hv))
            r2 = R.evaluate_artifacts(d)
            self.assertFalse(r2["ok"])
            self.assertIn("G0b_hf_byte_match", r2["failed"])

    def test_quantize_plan_and_flags(self):
        with tempfile.TemporaryDirectory() as td:
            td = pathlib.Path(td)
            hf = td / "hf"
            hf.mkdir()
            (hf / "config.json").write_text(json.dumps({
                "architectures": ["Lfm3ForCausalLM"], "hidden_size": 2048, "norm_eps": 1e-5,
                "layer_types": ["conv"], "rope_parameters": {}}))
            (hf / "tokenizer.json").write_text("{}")
            write_safetensors(hf / "model.safetensors", [{"name": "a", "dtype": "BF16", "shape": [2], "data": b"\0" * 4}])
            conv = td / "convert.py"
            conv.write_text("# dummy\n")
            args = argparse.Namespace(hf_dir=str(hf), work_dir=str(td / "w"), out_dir=str(td / "o"),
                                      bits=4.0, head_bits=6, embed_bits=16, convert=str(conv), device="0",
                                      gguf=None, resume=False, execute=False, timeout=10, hash_output=False)
            plan = Q.plan_quantize(args)
            self.assertTrue(plan["input_validation"]["ok"], plan["input_validation"])
            self.assertTrue(plan["dry_run"])
            cmd = plan["command"]
            self.assertEqual(cmd[cmd.index("-b") + 1], "4.0")
            self.assertEqual(cmd[cmd.index("-hb") + 1], "6.0")
            self.assertEqual(cmd[cmd.index("-eb") + 1], "16")
            self.assertEqual(cmd[cmd.index("-cb") + 1], "mul1")
            self.assertEqual(plan["upstream"]["commit"], "ae654789ee8e6d836c6f9ff9f9fec0200454c850")
            # negctl bad architecture rejected
            cfg = json.loads((hf / "config.json").read_text())
            cfg["architectures"] = ["Other"]
            (hf / "config.json").write_text(json.dumps(cfg))
            self.assertFalse(Q.plan_quantize(args)["input_validation"]["ok"])


if __name__ == "__main__":
    unittest.main()
