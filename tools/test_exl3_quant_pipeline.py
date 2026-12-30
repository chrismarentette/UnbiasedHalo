#!/usr/bin/env python3
"""Pure-Python tests/negctls for tools/exl3_quant_pipeline.py (no GPU, no torch, no network)."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import struct
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import exl3_quant_pipeline as P  # noqa: E402


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _write_safetensors(path: pathlib.Path, tensors: dict) -> None:
    header = {}
    off = 0
    for name in sorted(tensors):
        dtype, shape, data = tensors[name]
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [off, off + len(data)]}
        off += len(data)
    raw = json.dumps(header, separators=(",", ":")).encode("utf-8")
    raw += b" " * ((-len(raw)) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(raw)))
        f.write(raw)
        for name in sorted(tensors):
            f.write(tensors[name][2])


def _fp16(vals: list[float]) -> bytes:
    return struct.pack(f"<{len(vals)}e", *vals)


def _make_output_dir(d: pathlib.Path, bits: float = 4.0, codebook: str = "mul1",
                     suh_vals: list[float] | None = None, include_trellis: bool = True) -> pathlib.Path:
    d.mkdir(parents=True, exist_ok=True)
    cfg = {
        "architectures": ["Lfm3ForCausalLM"], "model_type": "lfm3",
        "quantization_config": {
            "quant_method": "exl3", "version": "1.7.6", "bits": bits,
            "head_bits": 6, "codebook": codebook,
        },
    }
    (d / "config.json").write_text(json.dumps(cfg))
    storage = {
        "model.layers.0.feed_forward.w1": {
            "quant_format": "exl3", "bits_per_weight": int(bits) if float(bits).is_integer() else bits,
            "mul1_multiplier": P.MUL1_MULTIPLIER,
        }
    }
    (d / "quantization_config.json").write_text(json.dumps({"tensor_storage": storage}))
    k_tiles = 2
    n_tiles = 2
    K = int(bits)
    tensors = {
        "model.layers.0.feed_forward.w1.suh": ("F16", [k_tiles * 16],
                                               _fp16(suh_vals if suh_vals is not None else [1.0] * (k_tiles * 16))),
        "model.layers.0.feed_forward.w1.svh": ("F16", [n_tiles * 16], _fp16([1.0] * (n_tiles * 16))),
        "model.layers.0.feed_forward.w1.mul1": ("I32", [], struct.pack("<I", P.MUL1_MULTIPLIER)),
    }
    if include_trellis:
        tensors["model.layers.0.feed_forward.w1.trellis"] = (
            "I16", [k_tiles, n_tiles, 16 * K], b"\0" * (k_tiles * n_tiles * 16 * K * 2))
    _write_safetensors(d / "model.safetensors", tensors)
    return d


def _probe() -> dict:
    return {
        "issues": [], "tensor_types": {"BF16": 154, "F32": 133},
        "file_bytes": 1000, "data_start": 200, "total_tensor_bytes": 800,
        "unmapped": [], "tensor_count": 1, "proposed_tensor_map": [{"hf": "model.embed_tokens.weight"}],
        "quantizable": ["a"], "dense_only": ["b"],
        "proposed_config": {
            "architectures": ["Lfm3ForCausalLM"], "model_type": "lfm3",
            "hidden_size": 2048, "intermediate_size": 7680, "num_hidden_layers": 24,
            "num_attention_heads": 16, "num_key_value_heads": 4, "head_dim": 128,
            "vocab_size": 128000, "norm_eps": 1e-5, "rope_parameters": {},
            "sliding_window": 256, "layer_types": ["conv"] * 24, "conv_L_cache": 7,
            "tie_word_embeddings": True,
        },
    }


def _ruler(tmp: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
    sd = tmp / "v1"
    sd.mkdir()
    hashes = {}
    for name in P.SEGMENTS:
        text = f"source text for {name}\n"
        (sd / f"{name}.txt").write_text(text)
        hashes[name] = _sha(text.encode())
    ruler = {
        "version": "v1_lfm3", "seg_tokens": 1000, "roundtrip_exact": True,
        "source_text_sha256": hashes,
        "segments": [{"name": name, "ids": [1 + i for i in range(1000)]} for name in P.SEGMENTS],
    }
    rp = tmp / "set.ids.json"
    rp.write_text(json.dumps(ruler))
    return rp, sd


def _topk(primary: int = 0, primary_lp: float = -0.1, second: int = 1, second_lp: float = -1.0,
          shift: float = 0.0) -> list[tuple[int, float]]:
    vals = [(primary, primary_lp + shift), (second, second_lp + shift)]
    for i in range(2, P.TOPK):
        vals.append((i + 10, -5.0 - 0.01 * i + shift))
    return vals


def _write_run(tmp: pathlib.Path, name: str, *, n_per_seg: int = 10, target_logp: float = -1.0,
               topk_fn=None, argmax: int = 0, target_offset: int = 0,
               ruler_sha: str = "ruler-sha", bos: bool = True, topk: int = P.TOPK,
               metadata_extra: dict | None = None) -> pathlib.Path:
    topk_fn = topk_fn or (lambda seg, pos: _topk())
    rows = []
    segs = []
    line = 0
    for seg in P.SEGMENTS:
        first = line
        for pos in range(n_per_seg):
            tk = topk_fn(seg, pos)
            tgt = 100 + pos + target_offset
            fields = [
                str(pos), str(tgt), f"{target_logp:.9f}", str(argmax), f"{tk[0][1]:.9f}",
                "1" if argmax == tgt else "0", "nan", "nan",
            ]
            fields += [f"{i}:{lp:.6f}" for i, lp in tk[:topk]]
            rows.append("\t".join(fields))
            line += 1
        segs.append({"name": seg, "first_line": first, "end_line": line, "positions": n_per_seg})
    tsv = tmp / f"{name}.tsv"
    tsv.write_text("\n".join(rows) + "\n")
    meta = {"ruler_sha256": ruler_sha, "topk": topk, "bos": bos, "all_finite": True,
            "positions_total": n_per_seg * len(P.SEGMENTS)}
    if metadata_extra:
        meta.update(metadata_extra)
    (tmp / f"{name}.tsv.seg.json").write_text(json.dumps({"segments": segs, "metadata": meta}))
    return tsv


def _greedy_doc(token_ids=None, eos_reason="stop_token") -> dict:
    token_ids = token_ids or [1, 2, 3]
    return {"prompts": [
        {"prompt": f"p{i}", "token_ids": list(token_ids), "eos_reason": eos_reason,
         "logits_finite": True, "margins": [1.0] * len(token_ids)}
        for i in range(3)
    ]}


def _gate_receipts(tmp: pathlib.Path, *, run4_kwargs=None, reload_kwargs=None,
                   greedy_ref=None, greedy4=None, quant4_ok=True, preflight_ok=True) -> dict:
    ref = _write_run(tmp, "ref")
    run4 = _write_run(tmp, "run4", **(run4_kwargs or {}))
    reload = _write_run(tmp, "reload", **(reload_kwargs or {}))
    pre = {"checks": {
        "G0": {"ok": preflight_ok, "issues": [] if preflight_ok else ["g0"]},
        "G0b": {"ok": True, "issues": []},
        "G0c": {"ok": True, "issues": []},
    }}
    quant4 = {"ok": quant4_ok, "output_verify": {"ok": quant4_ok, "issues": [] if quant4_ok else ["bad"],
                                                 "stats": {}}}
    return {
        "preflight": pre, "quant4": quant4,
        "score_ref": {"score_metadata": {"all_finite": True}},
        "score_exl3_4": {"score_metadata": {"all_finite": True}},
        "score_reload": {"score_metadata": {"all_finite": True}},
        "ref_tsv": ref, "run4_tsv": run4, "reload_tsv": reload,
        "greedy_ref": greedy_ref or _greedy_doc(),
        "greedy_exl3_4": greedy4 or _greedy_doc(),
    }


class PipelineTest(unittest.TestCase):
    def test_probe_validation_and_negctls(self):
        p = _probe()
        self.assertTrue(P.validate_probe_json(p)["ok"])
        p2 = _probe()
        p2["tensor_types"]["Q4_0"] = 1
        self.assertFalse(P.validate_probe_json(p2)["ok"])
        p3 = _probe()
        p3["issues"] = ["non-lossless"]
        self.assertFalse(P.validate_probe_json(p3)["ok"])
        p4 = _probe()
        p4["unmapped"] = ["blk.0.x"]
        self.assertFalse(P.validate_probe_json(p4)["ok"])
        p5 = _probe()
        p5["file_bytes"] += 1
        self.assertFalse(P.validate_probe_json(p5)["ok"])

    def test_ruler_validation_and_mixed_ruler_negctl(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = pathlib.Path(d)
            rp, sd = _ruler(tmp)
            r = P.validate_ruler(rp, sd)
            self.assertTrue(r["ok"], r["issues"])
            self.assertEqual(r["stats"]["total_positions_bos"], 5000)
            self.assertEqual(r["stats"]["total_positions_no_bos"], 4995)
            # mixed ruler: extra segment
            doc = json.loads(rp.read_text())
            doc["segments"].append({"name": "extra", "ids": [1] * 1000})
            rp2 = tmp / "mixed.json"
            rp2.write_text(json.dumps(doc))
            self.assertFalse(P.validate_ruler(rp2, sd)["ok"])
            # source hash drift
            (sd / "code.txt").write_text("changed\n")
            self.assertFalse(P.validate_ruler(rp, sd)["ok"])

    def test_output_validation_and_negctls(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = pathlib.Path(d)
            ok = _make_output_dir(tmp / "ok")
            r = P.validate_output_dir(ok, 4.0)
            self.assertTrue(r["ok"], r["issues"])
            self.assertEqual(r["stats"]["exl3_modules"], 1)
            self.assertEqual(r["stats"]["checked_scale_tensors"], 2)
            bad_bits = _make_output_dir(tmp / "bad_bits", bits=3.0)
            self.assertFalse(P.validate_output_dir(bad_bits, 4.0)["ok"])
            bad_cb = _make_output_dir(tmp / "bad_cb", codebook="mcg")
            self.assertFalse(P.validate_output_dir(bad_cb, 4.0)["ok"])
            nan_vals = [float("nan")] + [1.0] * 31
            bad_nan = _make_output_dir(tmp / "bad_nan", suh_vals=nan_vals)
            self.assertFalse(P.validate_output_dir(bad_nan, 4.0)["ok"])
            no_trellis = _make_output_dir(tmp / "no_trellis", include_trellis=False)
            self.assertFalse(P.validate_output_dir(no_trellis, 4.0)["ok"])

    def test_hf_dir_validation_and_hash_receipt_negctl(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = pathlib.Path(d)
            hf = tmp / "hf"
            hf.mkdir()
            cfg = {
                "architectures": ["Lfm3ForCausalLM"], "model_type": "lfm3",
                "norm_eps": 1e-5, "rope_parameters": {}, "layer_types": ["conv"] * 24,
                "num_hidden_layers": 24, "conv_L_cache": 7, "sliding_window": 256,
                "tie_word_embeddings": True,
            }
            (hf / "config.json").write_text(json.dumps(cfg))
            tok = {"model": {"type": "BPE", "ignore_merges": True, "vocab": {"a": 0}},
                   "added_tokens": [{"id": 1, "content": "<x>"}]}
            (hf / "tokenizer.json").write_text(json.dumps(tok))
            _write_safetensors(hf / "model.safetensors", {
                "model.embed_tokens.weight": ("BF16", [2, 2], b"\0" * 8),
            })
            probe = _probe()
            probe["tensor_count"] = 1
            probe["total_tensor_bytes"] = 8
            probe["proposed_tensor_map"] = [{"gguf": "token_embd.weight",
                                             "hf_proposed": "model.embed_tokens.weight"}]
            r = P.validate_hf_dir(hf, probe, {"ok": True, "hashes_verified": True})
            self.assertTrue(r["ok"], r["issues"])
            r2 = P.validate_hf_dir(hf, probe, {"ok": True, "hashes_verified": False})
            self.assertFalse(r2["ok"])
            r3 = P.validate_hf_dir(hf, probe, {"ok": False, "issues": ["hash mismatch"],
                                               "hashes_verified": True})
            self.assertFalse(r3["ok"])

    def test_compare_metrics_and_gate_pass(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = pathlib.Path(d)
            rec = _gate_receipts(tmp)
            rep = P.evaluate_gate(rec, expected_positions=50)
            self.assertTrue(rep["ok"], rep["issues"])
            m = rep["metrics"]["exl3_4"]["all"]
            self.assertEqual(m["positions"], 50)
            self.assertAlmostEqual(m["kl"], 0.0, places=9)
            self.assertAlmostEqual(m["top1"], 1.0)
            self.assertAlmostEqual(m["ppl_ratio"], 1.0, places=9)

    def test_gate_p1_threshold_negctls(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = pathlib.Path(d)
            # KL fail: swap top-1/top-2 mass in run
            rec = _gate_receipts(tmp, run4_kwargs={"topk_fn": lambda s, p: _topk(primary=1, second=0)})
            rep = P.evaluate_gate(rec, expected_positions=50)
            self.assertFalse(rep["ok"])
            self.assertFalse(rep["checks"]["P1_mean_kl_le_0.08"]["ok"])
            # PPL ratio fail: same distribution, lower target logp
            tmp2 = tmp / "ppl"
            tmp2.mkdir()
            rec = _gate_receipts(tmp2, run4_kwargs={"target_logp": -1.05})
            rep = P.evaluate_gate(rec, expected_positions=50)
            self.assertFalse(rep["ok"])
            self.assertFalse(rep["checks"]["P1_ppl_ratio_le_1.03"]["ok"])
            # top-1 fail: different argmax
            tmp3 = tmp / "top1"
            tmp3.mkdir()
            rec = _gate_receipts(tmp3, run4_kwargs={"argmax": 1})
            rep = P.evaluate_gate(rec, expected_positions=50)
            self.assertFalse(rep["ok"])
            self.assertFalse(rep["checks"]["P1_top1_ge_0.90"]["ok"])

    def test_gate_mixed_ruler_and_target_mismatch_negctls(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = pathlib.Path(d)
            rec = _gate_receipts(tmp, run4_kwargs={"ruler_sha": "other-ruler"})
            rep = P.evaluate_gate(rec, expected_positions=50)
            self.assertFalse(rep["ok"])
            self.assertFalse(rep["checks"]["P0_same_ruler_and_targets_exl3_4"]["ok"])
            tmp2 = tmp / "target"
            tmp2.mkdir()
            rec = _gate_receipts(tmp2, run4_kwargs={"target_offset": 1})
            rep = P.evaluate_gate(rec, expected_positions=50)
            self.assertFalse(rep["ok"])
            self.assertFalse(rep["checks"]["P0_same_ruler_and_targets_exl3_4"]["ok"])

    def test_gate_reload_delta_negctl(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = pathlib.Path(d)
            rec = _gate_receipts(tmp, reload_kwargs={"target_logp": -1.00002,
                                                     "topk_fn": lambda s, p: _topk(shift=-0.00002)})
            rep = P.evaluate_gate(rec, expected_positions=50)
            self.assertFalse(rep["ok"])
            self.assertFalse(rep["checks"]["P0_exl3_4_reload_matches"]["ok"])
            tmp2 = tmp / "ok"
            tmp2.mkdir()
            rec = _gate_receipts(tmp2, reload_kwargs={"target_logp": -1.000001,
                                                      "topk_fn": lambda s, p: _topk(shift=-0.000001)})
            rep = P.evaluate_gate(rec, expected_positions=50)
            self.assertTrue(rep["ok"], rep["issues"])

    def test_gate_greedy_loop_negctl(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = pathlib.Path(d)
            rec = _gate_receipts(tmp, greedy4=_greedy_doc(eos_reason="loop_detected"))
            rep = P.evaluate_gate(rec, expected_positions=50)
            self.assertFalse(rep["ok"])
            self.assertFalse(rep["checks"]["P0_greedy_terminates_exl3_4"]["ok"])
            tmp2 = tmp / "rep"
            tmp2.mkdir()
            rec = _gate_receipts(tmp2, greedy4=_greedy_doc(token_ids=[5] * 40))
            rep = P.evaluate_gate(rec, expected_positions=50)
            self.assertFalse(rep["ok"])
            self.assertFalse(rep["checks"]["P0_greedy_terminates_exl3_4"]["ok"])

    def test_gate_quant_failure_negctl(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = pathlib.Path(d)
            rec = _gate_receipts(tmp, quant4_ok=False)
            rep = P.evaluate_gate(rec, expected_positions=50)
            self.assertFalse(rep["ok"])
            self.assertFalse(rep["checks"]["P0_exl3_4_config_K4_mul1_scales_finite"]["ok"])

    def test_quantize_command_flags(self):
        cmd = P.build_quantize_command(
            "/venv/bin/python", pathlib.Path("/src/convert.py"), pathlib.Path("/hf"),
            pathlib.Path("/out"), pathlib.Path("/work"), 4.0)
        s = " ".join(cmd)
        for tok in ("-b 4.0", "-hb 6", "-eb 16", "-cb mul1", "-cr 250", "-cc 2048",
                    "-ss 8192", "-d 0", "--out_scales auto", "--no_swap"):
            self.assertIn(tok, s)
        cmd3 = P.build_quantize_command(
            "/venv/bin/python", pathlib.Path("/src/convert.py"), pathlib.Path("/hf"),
            pathlib.Path("/out"), pathlib.Path("/work"), 3.0, resume=True)
        self.assertIn("-b 3.0", " ".join(cmd3))
        self.assertIn("-r", cmd3)

    def test_window_plan_guards(self):
        a = argparse.Namespace(
            tag="exl3-lfm3", ports="18092", min_mem_gib=80.0, window_timeout_s=2700,
            step_timeout_s=900, code_dir="/code", scratch_dir="/scratch/exl3",
            venv_python="/venvs/exl3/bin/python", exllamav3_dir="/src/exllamav3",
            gguf="/models/LFM3.gguf", hf_dir="/scratch/hf", ruler="/code/data/ruler.json",
            source_set="/code/data/v1", probe_json="/scratch/probe.json",
            hf_validate_json="/scratch/hf_validate.json", g0c_report="/scratch/g0c.json",
            with_ladder=True,
        )
        plan = P.build_window_plan(a)
        self.assertIn("node2-exclusive-window.py run", plan["window_cmd_local"])
        self.assertIn("--min-mem-gib 80", plan["window_cmd_local"])
        self.assertIn("--timeout-s 2700", plan["window_cmd_local"])
        self.assertIn("node2-run.py --mode bench --allow-loaded --min-avail-gib 80 --max-jobs 4",
                      plan["driver"])
        self.assertIn("check_pressure", plan["driver"])
        self.assertIn("preflight", plan["driver"])
        self.assertIn("quantize", plan["driver"])
        self.assertIn("--bits 4.0", plan["driver"])
        self.assertIn("--bits 3.0", plan["driver"])
        self.assertIn("score", plan["driver"])
        self.assertIn("gate", plan["driver"])

    def test_deterministic_json(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = pathlib.Path(d)
            obj = {"b": 1, "a": [3, 2, 1]}
            P.write_json(tmp / "a.json", obj)
            P.write_json(tmp / "b.json", obj)
            self.assertEqual((tmp / "a.json").read_bytes(), (tmp / "b.json").read_bytes())

    def test_g0c_validation_negctl(self):
        rep = {"ok": True, "tier": 1, "structural_rel_tol": 1e-4, "codebook_rel_tol": 2e-3,
               "rows": [{"ok": True}], "negctl": {"ok": True, "svh_x2_rel": 0.5, "trellis_corrupt_rel": 0.1}}
        self.assertTrue(P.validate_g0c(rep)["ok"])
        rep2 = dict(rep, negctl={"ok": True, "svh_x2_rel": 0.0, "trellis_corrupt_rel": 0.1})
        self.assertFalse(P.validate_g0c(rep2)["ok"])
        rep3 = dict(rep, rows=[{"ok": False}])
        self.assertFalse(P.validate_g0c(rep3)["ok"])


if __name__ == "__main__":
    unittest.main()
