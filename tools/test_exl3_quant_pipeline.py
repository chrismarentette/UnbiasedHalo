#!/usr/bin/env python3
"""Pure-Python tests/negctls for tools/exl3_quant_pipeline.py (no GPU, no torch, no network)."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import re
import shlex
import subprocess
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


def _add_exl3_module(tensors: dict, storage: dict, key: str, K: int, *,
                     codebook: str = "mul1", json_marker=None, tensor_marker=None,
                     include_trellis: bool = True, suh_vals: list[float] | None = None) -> None:
    k_tiles = n_tiles = 2
    marker_name = codebook if codebook in ("mul1", "mcg") else None
    default_mult = P.MUL1_MULTIPLIER if codebook == "mul1" else (
        P.MCG_MULTIPLIER if codebook == "mcg" else None)
    jv = default_mult if json_marker is None else json_marker
    tv = default_mult if tensor_marker is None else tensor_marker
    storage[key] = {
        "quant_format": "exl3", "bits_per_weight": K,
    }
    if marker_name is not None:
        storage[key][f"{marker_name}_multiplier"] = jv
    tensors[f"{key}.suh"] = ("F16", [k_tiles * 16],
                             _fp16(suh_vals if suh_vals is not None else [1.0] * (k_tiles * 16)))
    tensors[f"{key}.svh"] = ("F16", [n_tiles * 16], _fp16([1.0] * (n_tiles * 16)))
    if marker_name is not None:
        tensors[f"{key}.{marker_name}"] = ("I32", [], struct.pack("<I", tv))
    if include_trellis:
        tensors[f"{key}.trellis"] = (
            "I16", [k_tiles, n_tiles, 16 * K], b"\0" * (k_tiles * n_tiles * 16 * K * 2))


def _make_output_dir(d: pathlib.Path, bits: float = 4.0, codebook: str = "mul1",
                     suh_vals: list[float] | None = None, include_trellis: bool = True,
                     head_bits: int = 6, include_head: bool = True,
                     json_mul1_value=None, tensor_mul1_value=None,
                     json_mcg_value=None, tensor_mcg_value=None,
                     embed_bits: int = 16) -> pathlib.Path:
    d.mkdir(parents=True, exist_ok=True)
    cfg = {
        "architectures": ["Lfm3ForCausalLM"], "model_type": "lfm3",
        "quantization_config": {
            "quant_method": "exl3", "version": "1.7.6", "bits": bits,
            "head_bits": head_bits, "codebook": codebook,
        },
    }
    (d / "config.json").write_text(json.dumps(cfg))
    storage: dict = {}
    tensors: dict = {}
    jm = json_mul1_value if codebook == "mul1" else json_mcg_value
    tm = tensor_mul1_value if codebook == "mul1" else tensor_mcg_value
    # realistic decoder module at the requested body bitrate
    _add_exl3_module(tensors, storage, "model.layers.0.feed_forward.w1", int(bits),
                     codebook=codebook, json_marker=jm, tensor_marker=tm,
                     include_trellis=include_trellis, suh_vals=suh_vals)
    # embedding: dense entry when embed_bits=16, else an EXL3 qembed module at embed_bits
    if embed_bits == 16:
        storage["model.embed_tokens"] = {"quant_format": "fp16", "bits_per_weight": embed_bits}
    else:
        _add_exl3_module(tensors, storage, "model.embed_tokens", int(embed_bits),
                         codebook=codebook, json_marker=jm, tensor_marker=tm)
    # ExLlamaV3 writes a separate lm_head at head_bits (default 6) next to the dense embedding
    if include_head and head_bits != 16:
        _add_exl3_module(tensors, storage, "lm_head", int(head_bits),
                         codebook=codebook, json_marker=jm, tensor_marker=tm)
    (d / "quantization_config.json").write_text(json.dumps({"tensor_storage": storage}))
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


def _greedy_doc(token_ids=None, eos_reason="max_new_tokens", *, max_new_tokens=128,
                logits_finite=True, repeats=None, repeat_matches=None,
                argmax_matches_tokens=True, error=None,
                sampler="GreedySampler(argmax)", stop_conditions=None,
                stop_on_loop=False, greedy_repeats=None, prompts=None,
                include_repeat_eos=True, prompt_strings=None) -> dict:
    token_ids = list(token_ids if token_ids is not None else [1, 2, 3])
    if prompts is not None:
        prompt_rows = prompts
    else:
        rep_ids = repeats if repeats is not None else [list(token_ids), list(token_ids)]
        rm = repeat_matches if repeat_matches is not None else all(list(r) == token_ids for r in rep_ids)
        canonical = prompt_strings if prompt_strings is not None else P.GREEDY_PROMPTS
        prompt_rows = []
        for i in range(3):
            row = {"prompt": canonical[i] if i < len(canonical) else f"p{i}",
                   "prompt_ids": [i + 1, i + 2], "token_ids": list(token_ids),
                   "eos_reason": eos_reason, "new_tokens": len(token_ids),
                   "logits_finite": logits_finite, "margins": [1.0] * len(token_ids),
                   "argmaxes": list(token_ids) if argmax_matches_tokens else [99] * len(token_ids),
                   "argmax_matches_tokens": argmax_matches_tokens,
                   "repeat_token_ids": [list(r) for r in rep_ids],
                   "repeat_matches": bool(rm), "error": error}
            if include_repeat_eos:
                row["repeat_eos_reasons"] = [eos_reason] * len(rep_ids)
            prompt_rows.append(row)
    return {
        "prompts": prompt_rows,
        "max_new_tokens": max_new_tokens,
        "sampler": sampler,
        "stop_conditions": stop_conditions if stop_conditions is not None else [124900],
        "stop_on_loop": stop_on_loop,
        "decode_special_tokens": False,
        "greedy_repeats": greedy_repeats if greedy_repeats is not None else 2,
    }


def _gate_receipts(tmp: pathlib.Path, *, run4_kwargs=None, reload_kwargs=None,
                   reload_baseline_kwargs=None,
                   greedy_ref=None, greedy4=None, quant4_ok=True, preflight_ok=True,
                   hf_ok=True, pinned_ok=True, host_ok=True, g0_ok=True, g0b_ok=True,
                   g0c_ok=True, preflight_ruler_sha="ruler-sha", include_reload=True,
                   include_reload_baseline=True, score_reload_finite=True,
                   score_reload_baseline_finite=True) -> dict:
    ref = _write_run(tmp, "ref")
    run4 = _write_run(tmp, "run4", **(run4_kwargs or {}))
    reload = _write_run(tmp, "reload", **(reload_kwargs or {})) if include_reload else None
    reload_baseline = (_write_run(tmp, "ref_reload", **(reload_baseline_kwargs or {}))
                       if include_reload_baseline else None)
    def _write_doc(name, doc):
        fp = tmp / f"{name}.json"
        fp.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n")
        return fp

    def _out_receipt(path, finite=True):
        return {"score_metadata": {"all_finite": bool(finite)},
                "outputs": {str(path): {"sha256": _sha(path.read_bytes()),
                                        "size": path.stat().st_size}}}

    g_ref_doc = greedy_ref or _greedy_doc()
    g4_doc = greedy4 or _greedy_doc()
    g_ref_path = _write_doc("greedy_ref", g_ref_doc)
    g4_path = _write_doc("greedy_exl3_4", g4_doc)
    g_ref_rec = _out_receipt(g_ref_path)
    g4_rec = _out_receipt(g4_path)
    reload_rec = _out_receipt(reload, score_reload_finite) if reload is not None else None
    reload_base_rec = (_out_receipt(reload_baseline, score_reload_baseline_finite)
                       if reload_baseline is not None else None)
    pre = {
        "ok": bool(preflight_ok),
        "issues": [] if preflight_ok else ["preflight failed"],
        "checks": {
            "G0": {"ok": g0_ok, "issues": [] if g0_ok else ["g0"]},
            "G0_hf": {"ok": hf_ok, "issues": [] if hf_ok else ["hf hash mismatch"]},
            "G0b": {"ok": g0b_ok, "issues": [] if g0b_ok else ["ruler"],
                    "stats": {"ruler_sha256": preflight_ruler_sha}},
            "G0c": {"ok": g0c_ok, "issues": [] if g0c_ok else ["g0c"]},
            "pinned_env": {"ok": pinned_ok, "issues": [] if pinned_ok else ["venv smoke failed"]},
            "host_guard": {"ok": host_ok, "issues": [] if host_ok else ["mem/psi guard failed"]},
        },
    }
    quant4 = {"ok": quant4_ok, "output_verify": {"ok": quant4_ok, "issues": [] if quant4_ok else ["bad"],
                                                 "stats": {}}}
    return {
        "preflight": pre, "quant4": quant4,
        "score_ref": {"score_metadata": {"all_finite": True}},
        "score_exl3_4": {"score_metadata": {"all_finite": True}},
        "score_reload": reload_rec,
        "score_reload_baseline": reload_base_rec,
        "ref_tsv": ref, "run4_tsv": run4, "reload_tsv": reload,
        "reload_baseline_tsv": reload_baseline,
        "greedy_ref": g_ref_doc,
        "greedy_exl3_4": g4_doc,
        "greedy_ref_path": g_ref_path,
        "greedy_exl3_4_path": g4_path,
        "greedy_ref_receipt": g_ref_rec,
        "greedy_exl3_4_receipt": g4_rec,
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

    def test_output_validation_realistic_head6_and_negctls(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = pathlib.Path(d)
            # realistic ExLlamaV3 4.0 bpw checkpoint: decoder K=4, lm_head K=6, dense embed_bits=16
            ok = _make_output_dir(tmp / "ok")
            r = P.validate_output_dir(ok, 4.0)
            self.assertTrue(r["ok"], r["issues"])
            self.assertEqual(r["stats"]["exl3_modules"], 2)
            self.assertEqual(r["stats"]["checked_scale_tensors"], 4)
            # wrong decoder K
            bad_bits = _make_output_dir(tmp / "bad_bits", bits=3.0)
            self.assertFalse(P.validate_output_dir(bad_bits, 4.0)["ok"])
            # wrong head K (lm_head must be K=6, not K=4)
            bad_head = _make_output_dir(tmp / "bad_head", head_bits=4)
            self.assertFalse(P.validate_output_dir(bad_head, 4.0)["ok"])
            # wrong codebook
            bad_cb = _make_output_dir(tmp / "bad_cb", codebook="mcg")
            self.assertFalse(P.validate_output_dir(bad_cb, 4.0)["ok"])
            # non-finite suh
            nan_vals = [float("nan")] + [1.0] * 31
            bad_nan = _make_output_dir(tmp / "bad_nan", suh_vals=nan_vals)
            self.assertFalse(P.validate_output_dir(bad_nan, 4.0)["ok"])
            # missing trellis
            no_trellis = _make_output_dir(tmp / "no_trellis", include_trellis=False)
            self.assertFalse(P.validate_output_dir(no_trellis, 4.0)["ok"])
            # wrong .mul1 JSON multiplier with correct tensor value
            bad_mul1_json = _make_output_dir(tmp / "bad_mul1_json", json_mul1_value=0x12345678)
            self.assertFalse(P.validate_output_dir(bad_mul1_json, 4.0)["ok"])
            # correct .mul1 JSON multiplier but wrong stored tensor value (isolated)
            bad_mul1_tensor = _make_output_dir(tmp / "bad_mul1_tensor", tensor_mul1_value=0x12345678)
            self.assertFalse(P.validate_output_dir(bad_mul1_tensor, 4.0)["ok"])
            # mcg codebook: correct JSON + tensor passes; either side wrong fails
            mcg_ok = _make_output_dir(tmp / "mcg_ok", codebook="mcg")
            self.assertTrue(P.validate_output_dir(mcg_ok, 4.0, expected_codebook="mcg")["ok"])
            mcg_bad_t = _make_output_dir(tmp / "mcg_bad_t", codebook="mcg",
                                         tensor_mcg_value=0x12345678)
            self.assertFalse(P.validate_output_dir(mcg_bad_t, 4.0, expected_codebook="mcg")["ok"])
            mcg_bad_j = _make_output_dir(tmp / "mcg_bad_j", codebook="mcg",
                                         json_mcg_value=0x12345678)
            self.assertFalse(P.validate_output_dir(mcg_bad_j, 4.0, expected_codebook="mcg")["ok"])
            # head_bits=16 dense head: no lm_head exl3 module; accepted only with expected_head_bits=16
            dense_head = _make_output_dir(tmp / "dense_head", head_bits=16, include_head=False)
            self.assertFalse(P.validate_output_dir(dense_head, 4.0)["ok"])
            self.assertTrue(P.validate_output_dir(dense_head, 4.0, expected_head_bits=16)["ok"])
            # embed_bits != 16: qembed EXL3 module at embed_bits, validated with expected_embed_bits
            qembed = _make_output_dir(tmp / "qembed", embed_bits=4)
            self.assertFalse(P.validate_output_dir(qembed, 4.0)["ok"])
            self.assertTrue(P.validate_output_dir(qembed, 4.0, expected_embed_bits=4)["ok"])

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
            # baseline 0 => calibrated tolerance floor 1e-5; 2e-5 delta fails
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

    def test_gate_reload_noise_calibration_and_tamper_negctls(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = pathlib.Path(d)
            # BF16 baseline has 1e-4 same-policy delta -> tolerance = 4e-4; exl3 3e-4 passes.
            rec = _gate_receipts(
                tmp,
                reload_baseline_kwargs={"target_logp": -1.0001,
                                        "topk_fn": lambda s, p: _topk(shift=-0.0001)},
                reload_kwargs={"target_logp": -1.0003,
                               "topk_fn": lambda s, p: _topk(shift=-0.0003)},
            )
            rep = P.evaluate_gate(rec, expected_positions=50)
            self.assertTrue(rep["ok"], rep["issues"])
            self.assertTrue(rep["checks"]["P0_reload_baseline_noise_ok"]["ok"])
            self.assertTrue(rep["checks"]["P0_exl3_4_reload_matches"]["ok"])
            # tamper beyond 4x baseline (1.2e-3 > 4e-4) must fail (catches real corruption)
            tmp2 = tmp / "tamper"
            tmp2.mkdir()
            rec = _gate_receipts(
                tmp2,
                reload_baseline_kwargs={"target_logp": -1.0001,
                                        "topk_fn": lambda s, p: _topk(shift=-0.0001)},
                reload_kwargs={"target_logp": -1.0013,
                               "topk_fn": lambda s, p: _topk(shift=-0.0013)},
            )
            rep = P.evaluate_gate(rec, expected_positions=50)
            self.assertFalse(rep["ok"])
            self.assertFalse(rep["checks"]["P0_exl3_4_reload_matches"]["ok"])
            # huge topk delta with zero baseline noise fails
            tmp3 = tmp / "topk"
            tmp3.mkdir()
            rec = _gate_receipts(
                tmp3,
                reload_kwargs={"topk_fn": lambda s, p: _topk(shift=-0.5)},
            )
            rep = P.evaluate_gate(rec, expected_positions=50)
            self.assertFalse(rep["checks"]["P0_exl3_4_reload_matches"]["ok"])
            # noisy baseline above hard cap fails baseline check and closes exl3 check
            tmp4 = tmp / "noisy"
            tmp4.mkdir()
            rec = _gate_receipts(
                tmp4,
                reload_baseline_kwargs={"target_logp": -1.2,
                                        "topk_fn": lambda s, p: _topk(shift=-0.2)},
                reload_kwargs={"target_logp": -1.2,
                               "topk_fn": lambda s, p: _topk(shift=-0.2)},
            )
            rep = P.evaluate_gate(rec, expected_positions=50)
            self.assertFalse(rep["ok"])
            self.assertFalse(rep["checks"]["P0_reload_baseline_noise_ok"]["ok"])
            self.assertFalse(rep["checks"]["P0_exl3_4_reload_matches"]["ok"])
            # tampering reload TSV bytes after receipt invalidates sha binding
            tmp6 = tmp / "tsvbind"
            tmp6.mkdir()
            rec = _gate_receipts(tmp6)
            rp = pathlib.Path(rec["reload_tsv"])
            rp.write_text(rp.read_text() + "# tamper\n")
            rep = P.evaluate_gate(rec, expected_positions=50)
            self.assertFalse(rep["checks"]["P0_exl3_4_reload_matches"]["ok"])
            # tampering BF16 baseline reload TSV bytes closes baseline + exl3 checks
            tmp7 = tmp / "basebind"
            tmp7.mkdir()
            rec = _gate_receipts(tmp7)
            bp = pathlib.Path(rec["reload_baseline_tsv"])
            bp.write_text(bp.read_text() + "# tamper\n")
            rep = P.evaluate_gate(rec, expected_positions=50)
            self.assertFalse(rep["checks"]["P0_reload_baseline_noise_ok"]["ok"])
            self.assertFalse(rep["checks"]["P0_exl3_4_reload_matches"]["ok"])
            # missing baseline fails closed
            tmp5 = tmp / "nobase"
            tmp5.mkdir()
            rec = _gate_receipts(tmp5, include_reload_baseline=False)
            rep = P.evaluate_gate(rec, expected_positions=50)
            self.assertFalse(rep["ok"])
            self.assertFalse(rep["checks"]["P0_reload_baseline_noise_ok"]["ok"])
            self.assertFalse(rep["checks"]["P0_exl3_4_reload_matches"]["ok"])

    def test_gate_reload_same_policy_negctl(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = pathlib.Path(d)
            # W1 bug shape: reload scored with --limit-positions 100 (different geometry) must fail closed
            rec = _gate_receipts(
                tmp,
                reload_kwargs={"metadata_extra": {"limit_positions": 100}},
                reload_baseline_kwargs={"metadata_extra": {"limit_positions": 100}},
            )
            # baseline also truncated => baseline policy mismatch; exl3 reload policy mismatch too
            rep = P.evaluate_gate(rec, expected_positions=50)
            self.assertFalse(rep["ok"])
            self.assertFalse(rep["checks"]["P0_reload_baseline_noise_ok"]["ok"])
            self.assertFalse(rep["checks"]["P0_exl3_4_reload_matches"]["ok"])
            tmp2 = tmp / "partial"
            tmp2.mkdir()
            rec = _gate_receipts(
                tmp2,
                reload_kwargs={"metadata_extra": {"positions_total": 20}},
            )
            rep = P.evaluate_gate(rec, expected_positions=50)
            self.assertFalse(rep["ok"])
            self.assertFalse(rep["checks"]["P0_exl3_4_reload_matches"]["ok"])

    def test_gate_greedy_negctls(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = pathlib.Path(d)
            # intrinsic base-model repetition (finite, bounded, deterministic, identical policy/EOS) PASSES
            rec = _gate_receipts(tmp, greedy4=_greedy_doc(token_ids=[5] * 40))
            rep = P.evaluate_gate(rec, expected_positions=50)
            self.assertTrue(rep["ok"], rep["issues"])
            self.assertTrue(rep["checks"]["P0_greedy_terminates_exl3_4"]["ok"])
            # non-finite actual-vocab logits fail
            tmp2 = tmp / "nonfinite"
            tmp2.mkdir()
            rec = _gate_receipts(tmp2, greedy4=_greedy_doc(logits_finite=False))
            rep = P.evaluate_gate(rec, expected_positions=50)
            self.assertFalse(rep["checks"]["P0_greedy_terminates_exl3_4"]["ok"])
            # deterministic repeat mismatch fails
            tmp3 = tmp / "nondet"
            tmp3.mkdir()
            rec = _gate_receipts(tmp3, greedy4=_greedy_doc(repeats=[[1, 2, 3], [1, 2, 4]]))
            rep = P.evaluate_gate(rec, expected_positions=50)
            self.assertFalse(rep["checks"]["P0_greedy_terminates_exl3_4"]["ok"])
            # unbounded generation (> max_new_tokens) fails
            tmp4 = tmp / "unbounded"
            tmp4.mkdir()
            rec = _gate_receipts(tmp4, greedy4=_greedy_doc(token_ids=[5] * 129, max_new_tokens=128))
            rep = P.evaluate_gate(rec, expected_positions=50)
            self.assertFalse(rep["checks"]["P0_greedy_terminates_exl3_4"]["ok"])
            # loop_detected requires stop_on_loop policy; otherwise invalid EOS reason
            tmp5 = tmp / "loopreason"
            tmp5.mkdir()
            rec = _gate_receipts(tmp5, greedy4=_greedy_doc(eos_reason="loop_detected"))
            rep = P.evaluate_gate(rec, expected_positions=50)
            self.assertFalse(rep["checks"]["P0_greedy_terminates_exl3_4"]["ok"])
            # argmax mismatch / error fields fail
            tmp6 = tmp / "argmax"
            tmp6.mkdir()
            rec = _gate_receipts(tmp6, greedy4=_greedy_doc(argmax_matches_tokens=False))
            rep = P.evaluate_gate(rec, expected_positions=50)
            self.assertFalse(rep["checks"]["P0_greedy_terminates_exl3_4"]["ok"])
            # policy/EOS parity mismatch ref vs exl3 fails the parity check
            tmp7 = tmp / "policy"
            tmp7.mkdir()
            rec = _gate_receipts(tmp7, greedy4=_greedy_doc(eos_reason="stop_token"))
            rep = P.evaluate_gate(rec, expected_positions=50)
            self.assertFalse(rep["ok"])
            self.assertFalse(rep["checks"]["P0_greedy_policy_parity_ref_vs_exl3_4"]["ok"])
            # missing repeat_eos_reasons fails closed
            tmp8 = tmp / "noeos"
            tmp8.mkdir()
            rec = _gate_receipts(tmp8, greedy4=_greedy_doc(include_repeat_eos=False))
            rep = P.evaluate_gate(rec, expected_positions=50)
            self.assertFalse(rep["checks"]["P0_greedy_terminates_exl3_4"]["ok"])
            # tampered identical non-canonical prompts fail canonical GREEDY_PROMPTS enforcement
            tmp9 = tmp / "canon"
            tmp9.mkdir()
            bad = _greedy_doc(prompt_strings=["tampered A", "tampered B", "tampered C"])
            rec = _gate_receipts(tmp9, greedy_ref=bad, greedy4=bad)
            rep = P.evaluate_gate(rec, expected_positions=50)
            self.assertFalse(rep["ok"])
            self.assertFalse(rep["checks"]["P0_greedy_policy_parity_ref_vs_exl3_4"]["ok"])
            # tampering greedy doc bytes after receipt invalidates receipt sha binding
            tmp10 = tmp / "greedybind"
            tmp10.mkdir()
            rec = _gate_receipts(tmp10)
            gp = pathlib.Path(rec["greedy_exl3_4_path"])
            gp.write_text(gp.read_text() + " ")
            rep = P.evaluate_gate(rec, expected_positions=50)
            self.assertFalse(rep["checks"]["P0_greedy_terminates_exl3_4"]["ok"])

    def test_gate_quant_failure_negctl(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = pathlib.Path(d)
            rec = _gate_receipts(tmp, quant4_ok=False)
            rep = P.evaluate_gate(rec, expected_positions=50)
            self.assertFalse(rep["ok"])
            self.assertFalse(rep["checks"]["P0_exl3_4_config_K4_mul1_scales_finite"]["ok"])

    def test_gate_missing_reload_fails_closed(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = pathlib.Path(d)
            rec = _gate_receipts(tmp, include_reload=False)
            rep = P.evaluate_gate(rec, expected_positions=50)
            self.assertFalse(rep["ok"])
            self.assertFalse(rep["checks"]["P0_exl3_4_reload_matches"]["ok"])
            # non-finite reload receipt also fails closed
            tmp2 = tmp / "nonfinite"
            tmp2.mkdir()
            rec = _gate_receipts(tmp2, score_reload_finite=False)
            rep = P.evaluate_gate(rec, expected_positions=50)
            self.assertFalse(rep["ok"])
            self.assertFalse(rep["checks"]["P0_exl3_4_reload_matches"]["ok"])
            # non-finite baseline receipt fails baseline + exl3 checks
            tmp3 = tmp / "nonfinitebase"
            tmp3.mkdir()
            rec = _gate_receipts(tmp3, score_reload_baseline_finite=False)
            rep = P.evaluate_gate(rec, expected_positions=50)
            self.assertFalse(rep["ok"])
            self.assertFalse(rep["checks"]["P0_reload_baseline_noise_ok"]["ok"])
            self.assertFalse(rep["checks"]["P0_exl3_4_reload_matches"]["ok"])

    def test_gate_preflight_failures_negctl(self):
        cases = [
            ("preflight_ok", "G0_preflight_ok"),
            ("hf_ok", "G0_hf_lossless_hashes"),
            ("pinned_ok", "G0_pinned_env"),
            ("host_ok", "G0_host_guard"),
            ("g0_ok", "G0_source_lossless"),
            ("g0b_ok", "G0b_ruler_frozen"),
            ("g0c_ok", "G0c_cpu_parity"),
        ]
        for i, (kw, check_name) in enumerate(cases):
            with self.subTest(kw=kw):
                with tempfile.TemporaryDirectory() as d:
                    tmp = pathlib.Path(d)
                    rec = _gate_receipts(tmp, **{kw: False})
                    rep = P.evaluate_gate(rec, expected_positions=50)
                    self.assertFalse(rep["ok"])
                    self.assertFalse(rep["checks"][check_name]["ok"])

    def test_gate_ruler_sha_crosscheck_negctl(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = pathlib.Path(d)
            rec = _gate_receipts(tmp, preflight_ruler_sha="other-ruler")
            rep = P.evaluate_gate(rec, expected_positions=50)
            self.assertFalse(rep["ok"])
            self.assertFalse(rep["checks"]["G0b_ruler_sha_matches_scores"]["ok"])

    def test_validate_exllamav3_dir_non_git(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = pathlib.Path(d)
            ed = tmp / "exl"
            (ed / "exllamav3" / "conversion").mkdir(parents=True)
            (ed / "convert.py").write_text("")
            (ed / "exllamav3" / "version.py").write_text('__version__ = "1.7.6"\n')
            (ed / "exllamav3" / "conversion" / "convert_model.py").write_text("")
            self.assertTrue(P.validate_exllamav3_dir(ed)["ok"])
            # explicit missing path must fail closed (typo/missing staged dir)
            self.assertFalse(P.validate_exllamav3_dir(tmp / "does_not_exist")["ok"])
            f = tmp / "not_a_dir"
            f.write_text("x")
            self.assertFalse(P.validate_exllamav3_dir(f)["ok"])
            (ed / "exllamav3" / "version.py").write_text('__version__ = "1.7.5"\n')
            self.assertFalse(P.validate_exllamav3_dir(ed)["ok"])
            (ed / "exllamav3" / "version.py").write_text('__version__ = "1.7.6"\n')
            (ed / "exllamav3" / "conversion" / "convert_model.py").unlink()
            self.assertFalse(P.validate_exllamav3_dir(ed)["ok"])

    def test_window_plan_ssh_quoting(self):
        a = argparse.Namespace(
            tag="exl3 lfm3'; touch /tmp/pwn; echo '", ports="18092", min_mem_gib=80.0,
            window_timeout_s=2700, step_timeout_s=900, code_dir="/code",
            scratch_dir="/scratch/exl3", venv_python="/venvs/exl3/bin/python",
            exllamav3_dir="/src/exllamav3", gguf="/models/LFM3.gguf", hf_dir="/scratch/hf",
            ruler="/code/data/ruler.json", source_set="/code/data/v1",
            probe_json=None, hf_validate_json=None, g0c_report=None, with_ladder=False,
        )
        plan = P.build_window_plan(a)
        outer = shlex.split(plan["window_cmd_ssh"])
        self.assertEqual(outer[:2], ["ssh", "node2"])
        self.assertEqual(len(outer), 3)
        remote = shlex.split(outer[2])
        self.assertIn(a.tag, remote)
        self.assertIn("/scratch/exl3/exl3_node2_driver.sh", remote)
        self.assertNotIn(";", [x for x in remote if x == ";"])

    def test_w1b_driver_embedded_scripts_parse(self):
        script = HERE.parent / "scripts" / "run_exl3_w1b.sh"
        txt = script.read_text()
        r = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        blocks = dict(re.findall(r"^([A-Z_]+_CMD)='(.*?)'\n", txt, flags=re.M | re.S))
        self.assertEqual(set(blocks), {"LOAD_CMD", "GREEDY_CMD", "RELOAD_CMD", "GATE_CMD"})
        for name, body in blocks.items():
            self.assertNotIn("'", body, f"{name} embeds a single quote (shell quoting bug)")
            rb = subprocess.run(["bash", "-n", "-c", body], capture_output=True, text=True)
            self.assertEqual(rb.returncode, 0, f"{name}: {rb.stderr}")
        m = re.search(r'python3 - <<"PY"\n(.*?)\nPY\n', blocks["LOAD_CMD"], re.S)
        self.assertIsNotNone(m)
        compile(m.group(1), "<w1b_load_cmd_embedded_python>", "exec")
        # dry-run still prints exactly the 4 canonical phases and never performs node2 work
        rd = subprocess.run(["bash", str(script), "--dry-run"], capture_output=True, text=True)
        self.assertEqual(rd.returncode, 0, rd.stderr)
        phases = re.findall(r"^DRY-RUN phase=([a-z]+)", rd.stdout, flags=re.M)
        self.assertEqual(phases, ["load", "greedy", "reload", "gate"])
        self.assertIn("--gate exl3-w1b", rd.stdout)

    def test_greedy_command_and_dry_run_receipt(self):
        cmd = P.build_greedy_command(
            "/venv/bin/python", pathlib.Path("/src/exl3_score.py"), pathlib.Path("/m"),
            pathlib.Path("/out/greedy.json"), ids=pathlib.Path("/ruler.json"),
            max_new_tokens=128, greedy_repeat=2)
        s = " ".join(cmd)
        self.assertIn(" greedy ", s)
        self.assertIn("--max-new-tokens 128", s)
        self.assertIn("--greedy-repeat 2", s)
        self.assertIn("--ids /ruler.json", s)
        with tempfile.TemporaryDirectory() as d:
            rec = pathlib.Path(d) / "greedy_receipt.json"
            a = argparse.Namespace(
                python="/venv/bin/python", scorer="/src/exl3_score.py", model_dir="/m",
                ids="/ruler.json", greedy_out=str(pathlib.Path(d) / "greedy.json"),
                greedy_prompts=None, device="cuda:0", max_new_tokens=128,
                greedy_repeat=2, wrap=None, timeout=60, dry_run=True, receipt=str(rec))
            self.assertEqual(P.cmd_greedy(a), 0)
            r = json.loads(rec.read_text())
            self.assertTrue(r["dry_run"])
            self.assertEqual(r["kind"], "exl3_greedy_receipt")
            self.assertIn("--greedy-repeat", r["command"])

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
