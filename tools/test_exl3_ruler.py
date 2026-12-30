"""Tests for the frozen ruler metrics, gate evaluator, backend interface and quantize dry-run harness."""
import argparse
import json
import math
import pathlib
import numpy as np
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import exl3_ruler as R  # noqa: E402
import exl3_backends as B  # noqa: E402
import exl3_quantize as Q  # noqa: E402
from safetensors_io import write_safetensors  # noqa: E402

class _FT:
    """Minimal tensor-like object with device checks to exercise the GPU scorer path without torch."""
    def __init__(self, arr, device="cpu"):
        self.arr = np.asarray(arr)
        self.device = device

    @property
    def shape(self):
        return self.arr.shape

    def dim(self):
        return self.arr.ndim

    def __getitem__(self, key):
        if isinstance(key, tuple) and len(key) == 2 and key[1] is None:
            a = self.arr[key[0]] if not isinstance(key[0], tuple) else self.arr[key[0]]
            return _FT(np.expand_dims(a, 1) if np.ndim(a) == 1 else a[..., None].reshape(a.shape[0], 1), self.device)
        if isinstance(key, tuple) and len(key) == 2 and key[1] == 0 and self.arr.ndim == 2:
            return _FT(self.arr[key[0], 0], self.device)
        r = self.arr[key]
        return _FT(r, self.device)

    def float(self):
        return _FT(self.arr.astype(np.float32), self.device)

    def cpu(self):
        return _FT(self.arr, "cpu")

    def tolist(self):
        return self.arr.tolist()

    def item(self):
        return self.arr.item()

    def all(self):
        return _FTAll(bool(np.all(self.arr)))

    def gather(self, dim, index):
        if index.device != self.device:
            raise RuntimeError(f"Expected all tensors to be on the same device, {self.device} vs {index.device}")
        assert dim == 1
        rows = np.arange(self.arr.shape[0])[:, None]
        return _FT(self.arr[rows, index.arr.astype(np.int64)], self.device)


class _FTAll:
    def __init__(self, v):
        self.v = bool(v)

    def item(self):
        return self.v


class _FakeTorch:
    long = "long"

    def inference_mode(self):
        import contextlib
        return contextlib.nullcontext()

    def tensor(self, data, dtype=None, device=None):
        return _FT(np.asarray(data, dtype=np.int64 if dtype == "long" else None), device or "cpu")

    def isfinite(self, t):
        return _FT(np.isfinite(t.arr), t.device)

    def log_softmax(self, t, dim=-1):
        x = t.arr.astype(np.float64)
        x = x - x.max(axis=-1, keepdims=True)
        lp = x - np.log(np.exp(x).sum(axis=-1, keepdims=True))
        return _FT(lp, t.device)

    def topk(self, t, k, dim=-1):
        order = np.argsort(-t.arr, axis=-1)[:, :k]
        vals = np.take_along_axis(t.arr, order, axis=-1)
        return _FT(vals, t.device), _FT(order, t.device)


class _FakeModel:
    def __init__(self, logits, device="cuda:0"):
        self.logits = logits
        self.device = device

    def forward(self, inp, params):
        return [inp if False else self.logits]

    def unload(self):
        pass


class _FakeEntry:
    def __init__(self, logits):
        self.logits = logits

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def make_fake_backend(seq=6, vocab=64, chunk_rows=2):
    rng = np.random.default_rng(3)
    arr = rng.standard_normal((seq, vocab)).astype(np.float32)
    logits = _FT(arr, "cuda:0")
    be = object.__new__(B.ExlamaV3Backend)
    be.model = _FakeModel(logits, "cuda:0")
    be.torch = _FakeTorch()
    be.vocab_size = vocab
    be.chunk_rows = chunk_rows
    be.attn_mode = "flash_attn_nc"
    return be, arr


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


def frozen_meta():
    return {"type": "meta", "ids_sha256": R.FROZEN_IDS_SHA256, "ids_version": R.FROZEN_VERSION,
            "segments": list(R.SEGMENTS), "source_text_sha256": dict(R.FROZEN_SOURCE_TEXT_SHA256), "topk": 64}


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
            meta = frozen_meta()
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
            mix = frozen_meta()
            mix["ids_sha256"] = "other"
            self._write(td / "mix.jsonl", mix, bad_rows)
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
            self.assertEqual(len(pos[0]["topk"]), 16)   # vocab 16 < 64
            logits64 = [[(i * 3 + j) % 5 for j in range(64)] for i in range(seq)]
            be64 = B.NumpyForwardBackend(lambda ids: logits64)
            R.score_run(be64, payload, ids_path, td / "run64.jsonl")
            pos64 = [x for x in (json.loads(l) for l in (td / "run64.jsonl").read_text().splitlines())
                     if x["type"] == "pos"]
            self.assertEqual(len(pos64[0]["topk"]), 64)
            rel = R.compare_reload_rows(pos64, json.loads(json.dumps(pos64)))
            self.assertTrue(rel["ok"])
            self.assertLess(rel["mean_kl"], 1e-12)

    def test_gates_artifacts_and_negctl(self):
        with tempfile.TemporaryDirectory() as td:
            d = pathlib.Path(td)
            (d / "probe.json").write_text(json.dumps({
                "issues": [], "tensor_types": {"BF16": 154, "F32": 133},
                "file_bytes": 100, "data_start": 10, "total_tensor_bytes": 90}))
            (d / "hf_validate.json").write_text(json.dumps({
                "ok": True, "hashes_verified": True, "checked_tensors": 287,
                "hashed_tensors": 287, "hash_mismatch_count": 0, "hash_mismatches": [], "issues": []}))
            (d / "parity.json").write_text(json.dumps({
                "ok": True, "tier": 1, "scope": "internal", "rows": [{"ok": True}],
                "negctl": {"ok": True}}))
            (d / "compare.json").write_text(json.dumps({
                "issues": [], "positions_total": 4995, "finite_all": True, "target_mismatch": 0,
                "metrics": {"mean_kl": 0.02, "top1_agreement": 0.95, "ppl_ratio": 1.01},
                "gates": {"P0_finite_and_complete": {"ok": True},
                          "P1_quality": R.evaluate_p1({"mean_kl": 0.02, "top1_agreement": 0.95,
                                                       "ppl_ratio": 1.01}, "primary")}},
                indent=2))
            (d / "reload.json").write_text(json.dumps({
                "ok": True, "ids_sha256": R.FROZEN_IDS_SHA256,
                "metrics": {"positions": 64, "finite_all": True, "target_mismatch": 0, "mean_kl": 0.0,
                            "top1_agreement": 1.0, "max_logp_delta": 0.0}}))
            r = R.evaluate_artifacts(d)
            self.assertTrue(r["ok"], r)
            # negctl: flip G0b hash flag -> fail
            hv = json.loads((d / "hf_validate.json").read_text())
            hv["hashes_verified"] = False
            (d / "hf_validate.json").write_text(json.dumps(hv))
            r2 = R.evaluate_artifacts(d)
            self.assertFalse(r2["ok"])
            self.assertIn("G0b_hf_byte_match", r2["failed"])
            # negctl: mismatch count > 0 -> fail even if hashes_verified field forged true
            hv["hashes_verified"] = True
            hv["hash_mismatch_count"] = 1
            hv["hash_mismatches"] = []
            (d / "hf_validate.json").write_text(json.dumps(hv))
            self.assertFalse(R.evaluate_artifacts(d)["ok"])   # count != len(list)
            # forged flags with missing hashed_tensors must fail (no fallback)
            hv2 = {"ok": True, "hashes_verified": True, "checked_tensors": 287,
                   "hash_mismatch_count": 0, "hash_mismatches": [], "issues": []}
            (d / "hf_validate.json").write_text(json.dumps(hv2))
            self.assertFalse(R.evaluate_artifacts(d)["ok"])
            # forged empty mismatches + count=1 but flags true must fail
            hv3 = dict(hv2, hashed_tensors=287, hash_mismatch_count=1)
            (d / "hf_validate.json").write_text(json.dumps(hv3))
            self.assertFalse(R.evaluate_artifacts(d)["ok"])


    def test_gpu_scorer_target_indices_move_to_logits_device(self):
        be, arr = make_fake_backend(seq=6, vocab=64, chunk_rows=2)
        ids = [0, 1, 2, 3, 4, 5]
        rows = list(be.score_segment("code", ids, topk=64))
        self.assertEqual(len(rows), 5)   # len(ids)-1
        self.assertTrue(all(r["finite"] for r in rows))
        # independent numpy check of target logp for each position
        for pos, r in enumerate(rows):
            row = arr[pos].astype(np.float64)
            lp = row - (row.max() + math.log(np.exp(row - row.max()).sum()))
            self.assertAlmostEqual(r["target_logp"], float(lp[ids[pos + 1]]), places=5)
            self.assertEqual(len(r["topk"]), 64)
            self.assertEqual(r["argmax"], int(np.argmax(row)))

    def test_p0_partial_ruler_fails_even_if_metrics_pass(self):
        with tempfile.TemporaryDirectory() as td:
            td = pathlib.Path(td)
            subset = make_rows()[:999]
            ref_rows, run_rows = zip(*subset)
            meta = frozen_meta()
            self._write(td / "ref.jsonl", meta, ref_rows)
            self._write(td / "run.jsonl", meta, run_rows)
            args = argparse.Namespace(ref=str(td / "ref.jsonl"), run=str(td / "run.jsonl"),
                                      report=str(td / "cmp.json"), mode="primary")
            rc = R.cmd_compare(args)
            self.assertEqual(rc, 1)
            rep = json.loads((td / "cmp.json").read_text())
            self.assertFalse(rep["gates"]["P0_finite_and_complete"]["ok"])
            self.assertFalse(rep["gates"]["P0_finite_and_complete"]["full_ruler_complete"])
            # full 4995 identical passes primary
            ref_all, run_all = zip(*make_rows())
            self._write(td / "ref_all.jsonl", meta, ref_all)
            self._write(td / "run_all.jsonl", meta, run_all)
            args2 = argparse.Namespace(ref=str(td / "ref_all.jsonl"), run=str(td / "run_all.jsonl"),
                                       report=str(td / "cmp2.json"), mode="primary")
            self.assertEqual(R.cmd_compare(args2), 0)
            self.assertTrue(json.loads((td / "cmp2.json").read_text())["gates"]["P0_finite_and_complete"]["ok"])

    def test_ladder_p1_reports_actual_thresholds_and_artifacts_recheck(self):
        failing = {"mean_kl": 0.5, "top1_agreement": 0.5, "ppl_ratio": 1.5}
        passing = {"mean_kl": 0.02, "top1_agreement": 0.95, "ppl_ratio": 1.01}
        p_prim_fail = R.evaluate_p1(failing, "primary")
        self.assertFalse(p_prim_fail["ok"])
        self.assertTrue(p_prim_fail["enforced"])
        p_lad_fail = R.evaluate_p1(failing, "ladder")
        self.assertFalse(p_lad_fail["ok"])          # not unconditionally true
        self.assertFalse(p_lad_fail["enforced"])
        self.assertTrue(R.evaluate_p1(passing, "ladder")["ok"])
        self.assertFalse(R.evaluate_p1(passing, "ladder")["enforced"])
        with tempfile.TemporaryDirectory() as td:
            d = pathlib.Path(td)
            (d / "probe.json").write_text(json.dumps({
                "issues": [], "tensor_types": {"BF16": 154, "F32": 133},
                "file_bytes": 100, "data_start": 10, "total_tensor_bytes": 90}))
            (d / "hf_validate.json").write_text(json.dumps({
                "ok": True, "hashes_verified": True, "checked_tensors": 287,
                "hashed_tensors": 287, "hash_mismatch_count": 0, "hash_mismatches": [], "issues": []}))
            (d / "parity.json").write_text(json.dumps({
                "ok": True, "tier": 1, "scope": "internal", "rows": [{"ok": True}],
                "negctl": {"ok": True}}))
            (d / "reload.json").write_text(json.dumps({
                "ok": True, "ids_sha256": R.FROZEN_IDS_SHA256,
                "metrics": {"positions": 64, "finite_all": True, "target_mismatch": 0, "mean_kl": 0.0,
                            "top1_agreement": 1.0, "max_logp_delta": 0.0}}))
            base_comp = {
                "issues": [], "positions_total": 4995, "finite_all": True, "target_mismatch": 0,
                "metrics": passing,
                "gates": {"P0_finite_and_complete": {"ok": True},
                          "P1_quality": R.evaluate_p1(passing, "primary")},
            }
            (d / "compare.json").write_text(json.dumps(base_comp))
            self.assertTrue(R.evaluate_artifacts(d)["ok"])
            # ladder/failing P1 artifact with stored ok=true must NOT pass artifacts gate
            bad_comp = json.loads(json.dumps(base_comp))
            bad_comp["metrics"] = failing
            bad_comp["gates"]["P1_quality"] = {"mode": "ladder", "enforced": False, "ok": True,
                                               "checks": {"x": {"ok": True}}}
            (d / "compare.json").write_text(json.dumps(bad_comp))
            r2 = R.evaluate_artifacts(d)
            self.assertFalse(r2["ok"])
            self.assertIn("P1_quality", r2["failed"])
            # 999-position partial artifact fails
            bad_pos = json.loads(json.dumps(base_comp))
            bad_pos["positions_total"] = 999
            (d / "compare.json").write_text(json.dumps(bad_pos))
            r3 = R.evaluate_artifacts(d)
            self.assertFalse(r3["ok"])
            self.assertIn("P0_finite_and_complete", r3["failed"])
            # missing reload.json fails closed
            (d / "compare.json").write_text(json.dumps(base_comp))
            (d / "reload.json").unlink()
            r4 = R.evaluate_artifacts(d)
            self.assertFalse(r4["ok"])
            self.assertIn("P0_reload_determinism", r4["failed"])
            # failing reload fails
            (d / "reload.json").write_text(json.dumps({
                "ok": True, "ids_sha256": R.FROZEN_IDS_SHA256,
                "metrics": {"positions": 64, "finite_all": True, "target_mismatch": 0, "mean_kl": 0.0,
                            "top1_agreement": 0.9, "max_logp_delta": 0.0}}))
            r5 = R.evaluate_artifacts(d)
            self.assertFalse(r5["ok"])
            self.assertIn("P0_reload_determinism", r5["failed"])

    def test_reload_compare_rows(self):
        rows = []
        for seg, i in [("code", 0), ("code", 1)]:
            rows.append({"seg": seg, "i": i, "finite": True, "target": 1, "target_logp": -0.5,
                         "argmax": 2, "argmax_logp": -0.4,
                         "topk": [[2, -0.4]] + [[t, -5.0] for t in range(3, 66)]})
        a = R.compare_reload_rows(rows, json.loads(json.dumps(rows)))
        self.assertTrue(a["ok"])
        b_rows = json.loads(json.dumps(rows))
        b_rows[0]["target_logp"] = -0.6
        b = R.compare_reload_rows(rows, b_rows)
        self.assertFalse(b["ok"])
        self.assertGreater(b["max_logp_delta"], 1e-5)
        c_rows = json.loads(json.dumps(rows))
        c_rows[0]["target"] = 999
        c = R.compare_reload_rows(rows, c_rows)
        self.assertFalse(c["ok"])
        self.assertEqual(c["target_mismatch"], 1)
        self.assertIn("target", c["reason"])


    def test_reload_cmd_output_consumed_by_gates_end_to_end(self):
        import exl3_backends as BB
        rng = np.random.default_rng(5)
        fixed = rng.standard_normal((5, 128000)).astype(np.float32)

        class FakeExlama:
            def __init__(self, model_dir, device="cuda:0", attn_mode="flash_attn_nc", chunk_rows=8):
                self.inner = BB.NumpyForwardBackend(lambda ids: fixed[:len(ids)])

            def info(self):
                return {"backend": "fake-exllamav3"}

            def score_segment(self, seg, ids, topk=64):
                return self.inner.score_segment(seg, ids, topk=topk)

            def unload(self):
                pass

        with tempfile.TemporaryDirectory() as td:
            td = pathlib.Path(td)
            out = td / "reload.json"
            args = argparse.Namespace(backend="exllamav3", model="fake", ids=str(R.DEFAULT_IDS),
                                      segment="code", positions=4, out=str(out), device="cuda:0",
                                      attn_mode="flash_attn_nc", chunk_rows=8, dry_run=False)
            orig = BB.ExlamaV3Backend
            BB.ExlamaV3Backend = FakeExlama
            try:
                rc = R.cmd_reload(args)
            finally:
                BB.ExlamaV3Backend = orig
            self.assertEqual(rc, 0)
            doc = json.loads(out.read_text())
            self.assertTrue(doc["ok"])
            self.assertEqual(doc["ids_sha256"], R.FROZEN_IDS_SHA256)
            self.assertIn("metrics", doc)
            self.assertEqual(doc["metrics"]["positions"], 4)
            # consume the actual cmd_reload file in evaluate_artifacts
            d = td / "art"
            d.mkdir()
            (d / "probe.json").write_text(json.dumps({
                "issues": [], "tensor_types": {"BF16": 154, "F32": 133},
                "file_bytes": 100, "data_start": 10, "total_tensor_bytes": 90}))
            (d / "hf_validate.json").write_text(json.dumps({
                "ok": True, "hashes_verified": True, "checked_tensors": 287, "hashed_tensors": 287,
                "hash_mismatch_count": 0, "hash_mismatches": [], "issues": []}))
            (d / "parity.json").write_text(json.dumps({
                "ok": True, "tier": 1, "scope": "internal", "rows": [{"ok": True}],
                "negctl": {"ok": True}}))
            passing = {"mean_kl": 0.02, "top1_agreement": 0.95, "ppl_ratio": 1.01}
            (d / "compare.json").write_text(json.dumps({
                "issues": [], "positions_total": 4995, "finite_all": True, "target_mismatch": 0,
                "metrics": passing,
                "gates": {"P0_finite_and_complete": {"ok": True},
                          "P1_quality": R.evaluate_p1(passing, "primary")}}))
            (d / "reload.json").write_text(json.dumps(doc))
            r = R.evaluate_artifacts(d)
            self.assertTrue(r["ok"], r)

    def test_reload_dry_run(self):
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td) / "ids.json"
            payload = {"version": "t", "roundtrip_exact": True,
                       "segments": [{"name": "code", "ids": list(range(100))}]}
            p.write_text(json.dumps(payload))
            args = argparse.Namespace(model="x", ids=str(p), segment="code", positions=8,
                                      out=str(pathlib.Path(td) / "reload.json"), backend="exllamav3",
                                      device="cuda:0", attn_mode="flash_attn_nc", chunk_rows=8, dry_run=True)
            self.assertEqual(R.cmd_reload(args), 0)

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
