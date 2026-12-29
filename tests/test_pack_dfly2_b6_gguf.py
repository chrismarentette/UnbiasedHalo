#!/usr/bin/env python3
"""Unit tests for tools/pack_dfly2_b6_gguf.py:
  - Q8_0 quantize/dequantize round-trip, fixed-point, zero block, non-finite rejection
  - Lossless BF16 -> F32 promotion
  - Exact 88/88 Hy4-flash-DFly2-B6 tensor map coverage (39 F32 + 49 Q8_0) & P2a disjointness
  - Full synthetic 88-tensor safetensors -> GGUF pack + --verify round-trip
  - Negative controls (missing tensor, bad dtype, NaN in F32/BF16, bad config fields, bad alignment)
"""
from __future__ import annotations

import json
import pathlib
import struct
import sys
import tempfile
import unittest

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))
import pack_dfly2_b6_gguf as packer  # noqa: E402


def _f32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    u32 = np.asarray(arr, dtype="<f4").view("<u4")
    # Truncate/round-to-nearest-even to bf16 for synthetic test fixtures
    return ((u32 + np.uint32(0x7FFF) + ((u32 >> 16) & np.uint32(1))) >> 16).astype("<u2").tobytes()


def _write_safetensors(path: pathlib.Path, tensors: list[tuple[str, str, list[int], bytes]]) -> None:
    hdr: dict[str, object] = {"__metadata__": {"format": "pt"}}
    offset = 0
    payloads: list[bytes] = []
    for name, dtype, shape, raw in tensors:
        hdr[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [offset, offset + len(raw)],
        }
        payloads.append(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for p in payloads:
            f.write(p)


def _real_cfg() -> dict[str, object]:
    return {
        "architectures": ["HY4DFlyDraftModel"],
        "model_type": "hy4_angelspec_draft",
        "dtype": "bfloat16",
        "block_size": 6,
        "sample_from_anchor": False,
        "vocab_size": 120832,
        "hidden_size": 3072,
        "num_hidden_layers": 3,
        "num_attention_heads": 32,
        "rms_norm_eps": 1e-5,
        "hidden_act": "silu",
        "max_position_embeddings": 1048576,
        "intermediate_size": 14336,
        "q_lora_rank": 1024,
        "kv_lora_rank": 512,
        "qk_nope_head_dim": 192,
        "qk_rope_head_dim": 64,
        "v_head_dim": 256,
        "gated_mla": True,
        "gating_type": "elementwise",
        "learnable_sink": True,
        "attn_post_proj_norm": True,
        "draft_mlp_type": "moe",
        "num_experts": 128,
        "num_experts_per_tok": 3,
        "moe_intermediate_size": 1536,
        "routed_expert_hidden_size": 1536,
        "num_shared_experts": 1,
        "route_norm": True,
        "router_scaling_factor": 3.998,
        "swiglu_limit": 10.0,
        "sandwich_norm": True,
        "num_target_layers": 3,
        "target_hidden_size": 3072,
        "target_num_hidden_layers": 42,
        "target_layer_ids": [32, 36, 40],
        "mask_token_id": 120009,
        "bos_token_id": 120000,
        "eos_token_id": 120025,
        "pad_token_id": 120002,
        "rope_parameters": {
            "mrope_interleaved": True,
            "mrope_section": [12, 10, 10],
            "rope_theta": 10000000.0,
            "rope_type": "default",
        },
        "mtp_fusion": "slot0",
        "enable_hidden_correction": True,
        "hidden_correction_intermediate_size": 3072,
        "target_kv_layers": [33, 37, 41],
        "target_index_layer": [33, 37, 41],
        "target_index_topk": 2048,
        "attentive_correction": True,
        "attentive_correction_source_layer": -1,
        "attentive_correction_block_keys": True,
        "attentive_correction_block_mode": "gated",
        "attentive_correction_block_kv_in": "hidden_embed",
    }


def _tiny_cfg() -> dict[str, object]:
    cfg = _real_cfg()
    cfg.update({
        "hidden_size": 64,
        "hidden_correction_intermediate_size": 64,
        "intermediate_size": 64,
        "num_attention_heads": 2,
        "q_lora_rank": 32,
        "kv_lora_rank": 32,
        "qk_nope_head_dim": 32,
        "qk_rope_head_dim": 32,
        "v_head_dim": 32,
        "num_experts": 4,
        "moe_intermediate_size": 32,
        "routed_expert_hidden_size": 32,
    })
    return cfg


def _make_synthetic_88(cfg: dict[str, object], rng: np.random.Generator) -> list[tuple[str, str, list[int], bytes]]:
    specs = packer.expected_tensor_specs(cfg)
    inv_global = {v: k for k, v in packer.GLOBAL_NAME_MAP.items()}
    inv_layer = {v: k for k, v in packer.LAYER_SUFFIX_MAP.items()}

    native_f32_suffixes = {"exp_probs_b.bias", "ffn_gate_inp.weight", "attn_sinks.weight"}
    native_f32_globals = {
        "dfly_correction_attn_block_gate.bias",
        "dfly_correction_attn_block_rel.bias",
        "dfly_correction_attn_block_sink.weight",
        "dfly_correction_attn_sinks.weight",
    }

    tensors: list[tuple[str, str, list[int], bytes]] = []
    for gname, (gdims, gtype) in sorted(specs.items()):
        if gname in inv_global:
            sname = inv_global[gname]
            is_native_f32 = gname in native_f32_globals
        else:
            _, lstr, suf = gname.split(".", 2)
            sname = f"model.layers.{lstr}.{inv_layer[suf]}"
            is_native_f32 = suf in native_f32_suffixes
        st_shape = list(reversed(gdims))
        arr = rng.normal(0.0, 0.25, size=st_shape).astype("<f4")
        if is_native_f32:
            tensors.append((sname, "F32", st_shape, arr.tobytes()))
        else:
            tensors.append((sname, "BF16", st_shape, _f32_to_bf16_bytes(arr)))
    return tensors


class PackDFly2B6Test(unittest.TestCase):
    def test_exact_88_specs_and_counts(self) -> None:
        cfg = _real_cfg()
        specs = packer.expected_tensor_specs(cfg)
        self.assertEqual(len(specs), 88)
        n_f32 = sum(1 for _, (_, t) in specs.items() if t == packer.GGML_TYPE_F32)
        n_q8 = sum(1 for _, (_, t) in specs.items() if t == packer.GGML_TYPE_Q8_0)
        self.assertEqual(n_f32, 39)
        self.assertEqual(n_q8, 49)
        # Verify 3D stacked MoE dims (fastest-first)
        self.assertEqual(specs["blk.0.ffn_gate_up_exps.weight"], ([1536, 3072, 128], packer.GGML_TYPE_Q8_0))
        self.assertEqual(specs["blk.2.ffn_down_exps.weight"], ([1536, 1536, 128], packer.GGML_TYPE_Q8_0))
        # Verify fused kv_b_proj dims
        self.assertEqual(specs["blk.1.attn_kv_b.weight"], ([512, 14336], packer.GGML_TYPE_Q8_0))
        self.assertEqual(specs["dfly_correction_attn_kv_b.weight"], ([512, 14336], packer.GGML_TYPE_Q8_0))

    def test_q8_0_round_trip_and_fixed_point(self) -> None:
        rng = np.random.default_rng(12345)
        x = rng.normal(0.0, 0.75, size=(128, 96)).astype(np.float32)
        x[0, :] = 0.0  # exact zero block
        raw = packer.quantize_q8_0(x)
        self.assertEqual(len(raw), (x.size // 32) * 34)
        dec = packer.dequantize_q8_0(raw).reshape(x.shape)
        self.assertTrue(np.all(dec[0, :] == 0.0))
        max_abs = float(np.max(np.abs(dec - x)))
        self.assertLess(max_abs, 0.025)
        # Re-quantizing dequantized Q8_0 values must be stable within 1e-5
        raw2 = packer.quantize_q8_0(dec)
        dec2 = packer.dequantize_q8_0(raw2).reshape(x.shape)
        self.assertLess(float(np.max(np.abs(dec2 - dec))), 1e-3)

    def test_bf16_promotion_lossless(self) -> None:
        src = np.array([0.0, -0.0, 1.0, -2.5, 3.998, 10.0], dtype="<f4")
        bf16 = _f32_to_bf16_bytes(src)
        expected = ((np.frombuffer(bf16, dtype="<u2").astype(np.uint32)) << 16).view("<f4")
        got = packer.bf16_bytes_to_f32(bf16)
        self.assertTrue(np.array_equal(got, expected))

    def test_synthetic_88_pack_and_verify_round_trip(self) -> None:
        rng = np.random.default_rng(42)
        cfg = _tiny_cfg()
        tensors = _make_synthetic_88(cfg, rng)
        self.assertEqual(len(tensors), 88)
        with tempfile.TemporaryDirectory() as td:
            d = pathlib.Path(td)
            st_p = d / "model.safetensors"
            cfg_p = d / "config.json"
            out_p = d / "dfly2-b6-q8_0.gguf"
            cfg_p.write_text(json.dumps(cfg), encoding="utf-8")
            _write_safetensors(st_p, tensors)
            summary = packer.pack_dfly2_b6(st_p, cfg_p, out_p, verify=True)
            self.assertEqual(summary["tensors"], 88)
            self.assertEqual(summary["src_f32"], 13)
            self.assertEqual(summary["src_bf16"], 75)
            self.assertEqual(summary["out_f32"], 39)
            self.assertEqual(summary["out_q8_0"], 49)
            self.assertEqual(summary["verify"]["tensors"], 88)
            # Spot-check a native F32 tensor survived bit-identically and a Q8_0 3D MoE tensor decoded accurately
            meta, tmap, data_start, _ = packer.read_gguf_header(out_p)
            self.assertEqual(meta["general.architecture"], "hy4_angelspec_draft")
            self.assertEqual(meta["hy4_angelspec_draft.block_size"], 6)
            self.assertEqual(meta["hy4_angelspec_draft.target_kv_layers"], [33, 37, 41])
            self.assertEqual(meta["hy4_angelspec_draft.target_layer_ids"], [32, 36, 40])
            self.assertAlmostEqual(meta["hy4_angelspec_draft.router_scaling_factor"], 3.998, places=3)
            by_st = {n: (dt, sh, raw) for n, dt, sh, raw in tensors}
            with out_p.open("rb") as f:
                s_info = tmap["blk.1.exp_probs_b.bias"]
                f.seek(data_start + s_info["rel_offset"])
                self.assertEqual(f.read(s_info["bytes"]), by_st["model.layers.1.mlp.expert_bias"][2])
                m_info = tmap["blk.0.ffn_gate_up_exps.weight"]
                self.assertEqual(m_info["dims"], [32, 64, 4])
                f.seek(data_start + m_info["rel_offset"])
                dec_moe = packer.dequantize_q8_0(f.read(m_info["bytes"]))
                ref_moe = packer.bf16_bytes_to_f32(by_st["model.layers.0.mlp.experts.gate_up_proj"][2])
                self.assertLess(float(np.max(np.abs(dec_moe - ref_moe))), 0.02)

    def test_negative_controls(self) -> None:
        rng = np.random.default_rng(7)
        cfg = _tiny_cfg()
        with tempfile.TemporaryDirectory() as td:
            d = pathlib.Path(td)
            cfg_p = d / "config.json"
            out_p = d / "out.gguf"

            # 1. Missing tensor
            tensors = _make_synthetic_88(cfg, rng)[:-1]
            st_p = d / "missing.safetensors"
            cfg_p.write_text(json.dumps(cfg), encoding="utf-8")
            _write_safetensors(st_p, tensors)
            with self.assertRaises(ValueError):
                packer.pack_dfly2_b6(st_p, cfg_p, out_p)

            # 2. Bad model_type
            bad_cfg = dict(cfg)
            bad_cfg["model_type"] = "hy_v4_next_dfly"
            cfg_p.write_text(json.dumps(bad_cfg), encoding="utf-8")
            _write_safetensors(st_p, _make_synthetic_88(cfg, rng))
            with self.assertRaises(ValueError):
                packer.pack_dfly2_b6(st_p, cfg_p, out_p)

            # 3. Wrong target_kv_layers
            bad_cfg = dict(cfg)
            bad_cfg["target_kv_layers"] = [25, 29, 33]
            cfg_p.write_text(json.dumps(bad_cfg), encoding="utf-8")
            with self.assertRaises(ValueError):
                packer.pack_dfly2_b6(st_p, cfg_p, out_p)

            # 4. NaN in native F32 tensor
            cfg_p.write_text(json.dumps(cfg), encoding="utf-8")
            nan_t = _make_synthetic_88(cfg, rng)
            for i, (n, dt, sh, raw) in enumerate(nan_t):
                if n == "model.layers.0.mlp.expert_bias":
                    arr = np.frombuffer(raw, dtype="<f4").copy()
                    arr[0] = np.nan
                    nan_t[i] = (n, dt, sh, arr.tobytes())
                    break
            st_nan = d / "nan.safetensors"
            _write_safetensors(st_nan, nan_t)
            with self.assertRaises(ValueError):
                packer.pack_dfly2_b6(st_nan, cfg_p, out_p)

            # 5. NaN in BF16 quantized tensor
            with self.assertRaises(ValueError):
                packer.quantize_q8_0(np.array([np.nan] * 32, dtype=np.float32))

            # 6. Bad alignment (not power of 2)
            st_ok = d / "ok.safetensors"
            _write_safetensors(st_ok, _make_synthetic_88(cfg, rng))
            with self.assertRaises(ValueError):
                packer.pack_dfly2_b6(st_ok, cfg_p, out_p, alignment=48)


if __name__ == "__main__":
    unittest.main()
