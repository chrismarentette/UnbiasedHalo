#!/usr/bin/env python3
"""Local Q8_0 GGUF v3 packer for AngelSlim/Hy4-flash-DFly2-B6 (arch=hy4_angelspec_draft).

Converts safetensors + config.json directly into a single GGUF v3 file (~3.1 GiB) with:
  - general.architecture = "hy4_angelspec_draft"
  - All config.json metadata preserved under hy4_angelspec_draft.* + tokenizer.ggml.*
  - Exact 88/88 tensor 1:1 mapping:
      * 13 native F32 tensors preserved verbatim (routers, expert biases, sinks, rel biases)
      * 26 BF16 1D norm / fusion-gate vectors promoted losslessly to F32 (<< 16)
      * 49 BF16 2D/3D linear & stacked MoE weights quantized to GGML Q8_0 (type 8)
  - GGUF dim ordering: fastest-first (dims reversed from PyTorch row-major shape),
    so stacked 3D MoE experts stay [1536, 3072, 128] and [1536, 1536, 128].
  - Streaming tensor-by-tensor write with optional atomic temp rename and --verify readback.

Zero torch / safetensors / gguf-py dependencies; requires only Python 3 + NumPy.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import struct
import sys
from typing import Any

import numpy as np

GGUF_MAGIC = 0x46554747  # "GGUF" LE
GGUF_VERSION = 3
DEFAULT_ALIGNMENT = 32

GGML_TYPE_F32 = 0
GGML_TYPE_Q8_0 = 8

META_TYPE_IDS = {
    "u8": 0,
    "i8": 1,
    "u16": 2,
    "i16": 3,
    "u32": 4,
    "i32": 5,
    "f32": 6,
    "bool": 7,
    "string": 8,
    "array": 9,
    "u64": 10,
    "i64": 11,
    "f64": 12,
}
META_ID_TO_NAME = {v: k for k, v in META_TYPE_IDS.items()}

EXPECTED_TOTAL_TENSORS = 88
EXPECTED_NATIVE_F32 = 13
EXPECTED_BF16_TENSORS = 75
EXPECTED_Q8_0_TENSORS = 49
EXPECTED_GGUF_F32_TENSORS = 39

# Exact 1:1 safetensors -> GGUF name table (global + hidden_correction + per-layer template).
GLOBAL_NAME_MAP: dict[str, str] = {
    "model.norm.weight": "output_norm.weight",
    "model.mtp_fusion.eh_proj.weight": "dfly_fusion_eh.weight",
    "model.mtp_fusion.enorm.weight": "dfly_fusion_enorm.weight",
    "model.mtp_fusion.hnorm.weight": "dfly_fusion_hnorm.weight",
    "model.mtp_fusion.gate": "dfly_fusion_gate.weight",
    "model.hidden_correction.down_proj.weight": "dfly_correction_down.weight",
    "model.hidden_correction.embed_norm.weight": "dfly_correction_enorm.weight",
    "model.hidden_correction.gate_proj.weight": "dfly_correction_gate.weight",
    "model.hidden_correction.hidden_norm.weight": "dfly_correction_hnorm.weight",
    "model.hidden_correction.up_proj.weight": "dfly_correction_up.weight",
    "model.hidden_correction.attention.block_gate.weight": "dfly_correction_attn_block_gate.weight",
    "model.hidden_correction.attention.block_gate_bias": "dfly_correction_attn_block_gate.bias",
    "model.hidden_correction.attention.block_rel_bias": "dfly_correction_attn_block_rel.bias",
    "model.hidden_correction.attention.block_sink": "dfly_correction_attn_block_sink.weight",
    "model.hidden_correction.attention.kv_a_layernorm.weight": "dfly_correction_attn_kv_a_norm.weight",
    "model.hidden_correction.attention.kv_b_proj.weight": "dfly_correction_attn_kv_b.weight",
    "model.hidden_correction.attention.kv_in.weight": "dfly_correction_attn_kv_in.weight",
    "model.hidden_correction.attention.learnable_sink_param": "dfly_correction_attn_sinks.weight",
    "model.hidden_correction.attention.o_proj.weight": "dfly_correction_attn_output.weight",
    "model.hidden_correction.attention.q_a_layernorm.weight": "dfly_correction_attn_q_a_norm.weight",
    "model.hidden_correction.attention.q_b_proj.weight": "dfly_correction_attn_q_b.weight",
    "model.hidden_correction.attention.q_in.weight": "dfly_correction_attn_q_in.weight",
}

LAYER_SUFFIX_MAP: dict[str, str] = {
    "input_layernorm.weight": "attn_norm.weight",
    "post_attention_layernorm.weight": "ffn_norm.weight",
    "self_attn.post_proj_norm.weight": "post_attention_norm.weight",
    "self_attn.q_a_proj.weight": "attn_q_a.weight",
    "self_attn.q_a_layernorm.weight": "attn_q_a_norm.weight",
    "self_attn.q_b_proj.weight": "attn_q_b.weight",
    "self_attn.kv_a_proj_with_mqa.weight": "attn_kv_a_mqa.weight",
    "self_attn.kv_a_layernorm.weight": "attn_kv_a_norm.weight",
    "self_attn.kv_b_proj.weight": "attn_kv_b.weight",
    "self_attn.linear_gate.weight": "attn_gate.weight",
    "self_attn.o_proj.weight": "attn_output.weight",
    "self_attn.learnable_sink_param": "attn_sinks.weight",
    "mlp.combine_output_norm.weight": "post_ffw_norm.weight",
    "mlp.expert_bias": "exp_probs_b.bias",
    "mlp.gate.weight": "ffn_gate_inp.weight",
    "mlp.experts.gate_up_proj": "ffn_gate_up_exps.weight",
    "mlp.experts.down_proj": "ffn_down_exps.weight",
    "mlp.routed_expert_down_proj.weight": "ffn_routed_down.weight",
    "mlp.routed_expert_up_proj.weight": "ffn_routed_up.weight",
    "mlp.shared_experts.down_proj.weight": "ffn_down_shexp.weight",
    "mlp.shared_experts.gate_proj.weight": "ffn_gate_shexp.weight",
    "mlp.shared_experts.up_proj.weight": "ffn_up_shexp.weight",
}

# Tensors that MUST stay F32 (norms, biases, fusion gate, routers, sinks).
KEEP_F32_GLOBAL: set[str] = {
    "output_norm.weight",
    "dfly_fusion_enorm.weight",
    "dfly_fusion_hnorm.weight",
    "dfly_fusion_gate.weight",
    "dfly_correction_enorm.weight",
    "dfly_correction_hnorm.weight",
    "dfly_correction_attn_block_gate.bias",
    "dfly_correction_attn_block_rel.bias",
    "dfly_correction_attn_block_sink.weight",
    "dfly_correction_attn_kv_a_norm.weight",
    "dfly_correction_attn_q_a_norm.weight",
    "dfly_correction_attn_sinks.weight",
}

KEEP_F32_LAYER_SUFFIX: set[str] = {
    "attn_norm.weight",
    "ffn_norm.weight",
    "post_attention_norm.weight",
    "post_ffw_norm.weight",
    "attn_q_a_norm.weight",
    "attn_kv_a_norm.weight",
    "attn_sinks.weight",
    "exp_probs_b.bias",
    "ffn_gate_inp.weight",
}


def map_safetensors_name(st_name: str) -> str:
    """Map an AngelSlim/Hy4-flash-DFly2-B6 safetensors tensor name to its GGUF name."""
    if st_name in GLOBAL_NAME_MAP:
        return GLOBAL_NAME_MAP[st_name]
    if st_name.startswith("model.layers."):
        rest = st_name[len("model.layers."):]
        dot = rest.find(".")
        if dot > 0 and rest[:dot].isdigit():
            layer_id = rest[:dot]
            suf = rest[dot + 1:]
            if suf in LAYER_SUFFIX_MAP:
                return f"blk.{layer_id}.{LAYER_SUFFIX_MAP[suf]}"
    raise ValueError(f"Unexpected DFly2-B6 safetensors tensor name: {st_name}")


def should_keep_f32(gguf_name: str) -> bool:
    if gguf_name in KEEP_F32_GLOBAL:
        return True
    if gguf_name.startswith("blk."):
        dot2 = gguf_name.find(".", 4)
        if dot2 > 4 and gguf_name[4:dot2].isdigit():
            return gguf_name[dot2 + 1:] in KEEP_F32_LAYER_SUFFIX
    return False


def expected_tensor_specs(cfg: dict[str, Any]) -> dict[str, tuple[list[int], int]]:
    """Return {gguf_name: (gguf_dims_fastest_first, ggml_type)} for all 88 tensors."""
    H = int(cfg["hidden_size"])
    NL = int(cfg["num_hidden_layers"])
    NH = int(cfg["num_attention_heads"])
    QL = int(cfg["q_lora_rank"])
    KL = int(cfg["kv_lora_rank"])
    NOPE = int(cfg["qk_nope_head_dim"])
    ROPE = int(cfg["qk_rope_head_dim"])
    VH = int(cfg["v_head_dim"])
    QKH = NOPE + ROPE
    KVL = KL + ROPE
    E = int(cfg["num_experts"])
    MOE_D = int(cfg["moe_intermediate_size"])
    ROUTED_D = int(cfg["routed_expert_hidden_size"])
    HC_D = int(cfg.get("hidden_correction_intermediate_size", H))
    BLK_W = 16  # block_gate_bias / block_rel_bias width from checkpoint

    specs: dict[str, tuple[list[int], int]] = {
        "output_norm.weight": ([H], GGML_TYPE_F32),
        "dfly_fusion_eh.weight": ([2 * H, H], GGML_TYPE_Q8_0),
        "dfly_fusion_enorm.weight": ([H], GGML_TYPE_F32),
        "dfly_fusion_hnorm.weight": ([H], GGML_TYPE_F32),
        "dfly_fusion_gate.weight": ([H], GGML_TYPE_F32),
        "dfly_correction_down.weight": ([HC_D, H], GGML_TYPE_Q8_0),
        "dfly_correction_enorm.weight": ([H], GGML_TYPE_F32),
        "dfly_correction_gate.weight": ([2 * H, HC_D], GGML_TYPE_Q8_0),
        "dfly_correction_hnorm.weight": ([H], GGML_TYPE_F32),
        "dfly_correction_up.weight": ([2 * H, HC_D], GGML_TYPE_Q8_0),
        "dfly_correction_attn_block_gate.weight": ([2 * H, NH], GGML_TYPE_Q8_0),
        "dfly_correction_attn_block_gate.bias": ([BLK_W, NH], GGML_TYPE_F32),
        "dfly_correction_attn_block_rel.bias": ([BLK_W, NH], GGML_TYPE_F32),
        "dfly_correction_attn_block_sink.weight": ([NH], GGML_TYPE_F32),
        "dfly_correction_attn_kv_a_norm.weight": ([KL], GGML_TYPE_F32),
        "dfly_correction_attn_kv_b.weight": ([KL, NH * (NOPE + VH)], GGML_TYPE_Q8_0),
        "dfly_correction_attn_kv_in.weight": ([2 * H, KVL], GGML_TYPE_Q8_0),
        "dfly_correction_attn_sinks.weight": ([NH], GGML_TYPE_F32),
        "dfly_correction_attn_output.weight": ([NH * VH, H], GGML_TYPE_Q8_0),
        "dfly_correction_attn_q_a_norm.weight": ([QL], GGML_TYPE_F32),
        "dfly_correction_attn_q_b.weight": ([QL, NH * QKH], GGML_TYPE_Q8_0),
        "dfly_correction_attn_q_in.weight": ([2 * H, QL], GGML_TYPE_Q8_0),
    }
    for l in range(NL):
        p = f"blk.{l}."
        specs[p + "attn_norm.weight"] = ([H], GGML_TYPE_F32)
        specs[p + "ffn_norm.weight"] = ([H], GGML_TYPE_F32)
        specs[p + "post_attention_norm.weight"] = ([H], GGML_TYPE_F32)
        specs[p + "post_ffw_norm.weight"] = ([H], GGML_TYPE_F32)
        specs[p + "attn_q_a.weight"] = ([H, QL], GGML_TYPE_Q8_0)
        specs[p + "attn_q_a_norm.weight"] = ([QL], GGML_TYPE_F32)
        specs[p + "attn_q_b.weight"] = ([QL, NH * QKH], GGML_TYPE_Q8_0)
        specs[p + "attn_kv_a_mqa.weight"] = ([H, KVL], GGML_TYPE_Q8_0)
        specs[p + "attn_kv_a_norm.weight"] = ([KL], GGML_TYPE_F32)
        specs[p + "attn_kv_b.weight"] = ([KL, NH * (NOPE + VH)], GGML_TYPE_Q8_0)
        specs[p + "attn_gate.weight"] = ([H, NH * VH], GGML_TYPE_Q8_0)
        specs[p + "attn_output.weight"] = ([NH * VH, H], GGML_TYPE_Q8_0)
        specs[p + "attn_sinks.weight"] = ([NH], GGML_TYPE_F32)
        specs[p + "exp_probs_b.bias"] = ([E], GGML_TYPE_F32)
        specs[p + "ffn_gate_inp.weight"] = ([H, E], GGML_TYPE_F32)
        specs[p + "ffn_gate_up_exps.weight"] = ([ROUTED_D, 2 * MOE_D, E], GGML_TYPE_Q8_0)
        specs[p + "ffn_down_exps.weight"] = ([MOE_D, ROUTED_D, E], GGML_TYPE_Q8_0)
        specs[p + "ffn_routed_down.weight"] = ([H, ROUTED_D], GGML_TYPE_Q8_0)
        specs[p + "ffn_routed_up.weight"] = ([ROUTED_D, H], GGML_TYPE_Q8_0)
        specs[p + "ffn_down_shexp.weight"] = ([MOE_D, H], GGML_TYPE_Q8_0)
        specs[p + "ffn_gate_shexp.weight"] = ([H, MOE_D], GGML_TYPE_Q8_0)
        specs[p + "ffn_up_shexp.weight"] = ([H, MOE_D], GGML_TYPE_Q8_0)
    return specs


def bf16_bytes_to_f32(raw: bytes) -> np.ndarray:
    """Lossless BF16 LE bytes -> little-endian float32 array."""
    u16 = np.frombuffer(raw, dtype="<u2")
    u32 = u16.astype(np.uint32) << 16
    return u32.view("<f4").copy()


def quantize_q8_0(arr_f32: np.ndarray, chunk_blocks: int = 1 << 18) -> bytes:
    """Vectorized GGML Q8_0 (type 8): 32 elements -> 2B IEEE-fp16 scale + 32B int8 quants.

    Matches ggml quantize_row_q8_0_ref and hy4_gguf_quants.h block_q8_0_hy4 exactly.
    """
    a = np.asarray(arr_f32, dtype=np.float32).reshape(-1)
    if a.size % 32 != 0:
        raise ValueError(f"Q8_0 requires element count divisible by 32, got {a.size}")
    n_blocks = a.size // 32
    out = np.empty((n_blocks, 34), dtype=np.uint8)
    for start in range(0, n_blocks, chunk_blocks):
        end = min(n_blocks, start + chunk_blocks)
        blk = a[start * 32 : end * 32].reshape(end - start, 32)
        if not np.all(np.isfinite(blk)):
            raise ValueError("Non-finite float encountered during Q8_0 quantization")
        amax = np.max(np.abs(blk), axis=1)
        d_f16 = (amax / np.float32(127.0)).astype(np.float16)
        d_f32 = d_f16.astype(np.float32)
        inv = np.zeros_like(d_f32)
        nz = d_f32 != 0.0
        inv[nz] = np.float32(1.0) / d_f32[nz]
        q = np.clip(np.rint(blk * inv[:, None]), -127.0, 127.0).astype(np.int8)
        out[start:end, 0:2] = d_f16.view(np.uint8).reshape(end - start, 2)
        out[start:end, 2:34] = q.view(np.uint8)
    return out.tobytes()


def dequantize_q8_0(raw: bytes) -> np.ndarray:
    """Inverse of quantize_q8_0; mirrors hy4_gguf_quants.h gguf_dequant_block32(HY4_FMT_Q8_0)."""
    if len(raw) % 34 != 0:
        raise ValueError(f"Q8_0 payload length {len(raw)} is not a multiple of 34")
    n_blocks = len(raw) // 34
    u8 = np.frombuffer(raw, dtype=np.uint8).reshape(n_blocks, 34)
    d = u8[:, 0:2].copy().view("<f2").reshape(n_blocks).astype(np.float32)
    qs = u8[:, 2:34].view(np.int8).astype(np.float32)
    return (qs * d[:, None]).reshape(-1)


def _validate_config(cfg: dict[str, Any]) -> None:
    if cfg.get("model_type") != "hy4_angelspec_draft":
        raise ValueError(f"Expected model_type='hy4_angelspec_draft', got {cfg.get('model_type')!r}")
    if int(cfg.get("num_hidden_layers", -1)) != 3:
        raise ValueError(f"Expected num_hidden_layers=3, got {cfg.get('num_hidden_layers')!r}")
    if int(cfg.get("block_size", -1)) != 6:
        raise ValueError(f"Expected block_size=6, got {cfg.get('block_size')!r}")
    if cfg.get("draft_mlp_type") != "moe":
        raise ValueError(f"Expected draft_mlp_type='moe', got {cfg.get('draft_mlp_type')!r}")
    if cfg.get("target_kv_layers") != [33, 37, 41]:
        raise ValueError(f"Expected target_kv_layers=[33, 37, 41], got {cfg.get('target_kv_layers')!r}")
    if cfg.get("target_layer_ids") != [32, 36, 40]:
        raise ValueError(f"Expected target_layer_ids=[32, 36, 40], got {cfg.get('target_layer_ids')!r}")
    if cfg.get("target_index_layer") != [33, 37, 41]:
        raise ValueError(f"Expected target_index_layer=[33, 37, 41], got {cfg.get('target_index_layer')!r}")
    if not cfg.get("attentive_correction", False):
        raise ValueError("Expected attentive_correction=true")
    if cfg.get("attentive_correction_block_mode") != "gated":
        raise ValueError(f"Expected attentive_correction_block_mode='gated', got {cfg.get('attentive_correction_block_mode')!r}")
    if cfg.get("attentive_correction_block_kv_in") != "hidden_embed":
        raise ValueError(f"Expected attentive_correction_block_kv_in='hidden_embed', got {cfg.get('attentive_correction_block_kv_in')!r}")


def build_dfly2_b6_metadata(cfg: dict[str, Any], name: str = "Hy4-flash-DFly2-B6") -> list[tuple[str, str, Any]]:
    """Build ordered GGUF v3 metadata KVs for hy4_angelspec_draft from config.json."""
    _validate_config(cfg)
    rope = cfg.get("rope_parameters", {})
    qk_nope = int(cfg["qk_nope_head_dim"])
    qk_rope = int(cfg["qk_rope_head_dim"])
    kv_lora = int(cfg["kv_lora_rank"])
    v_head = int(cfg["v_head_dim"])
    p = "hy4_angelspec_draft."
    return [
        ("general.architecture", "string", "hy4_angelspec_draft"),
        ("general.name", "string", name),
        ("general.file_type", "u32", 7),  # MOSTLY_Q8_0
        (p + "schema_version", "u32", 1),
        (p + "block_size", "u32", int(cfg["block_size"])),
        (p + "block_count", "u32", int(cfg["num_hidden_layers"])),
        (p + "sample_from_anchor", "bool", bool(cfg.get("sample_from_anchor", False))),
        (p + "vocab_size", "u32", int(cfg["vocab_size"])),
        (p + "context_length", "u32", int(cfg["max_position_embeddings"])),
        (p + "embedding_length", "u32", int(cfg["hidden_size"])),
        (p + "feed_forward_length", "u32", int(cfg["intermediate_size"])),
        (p + "attention.head_count", "u32", int(cfg["num_attention_heads"])),
        (p + "attention.head_count_kv", "u32", 1),
        (p + "attention.q_lora_rank", "u32", int(cfg["q_lora_rank"])),
        (p + "attention.kv_lora_rank", "u32", kv_lora),
        (p + "attention.key_length", "u32", kv_lora + qk_rope),
        (p + "attention.value_length", "u32", kv_lora),
        (p + "attention.key_length_mla", "u32", qk_nope + qk_rope),
        (p + "attention.value_length_mla", "u32", v_head),
        (p + "attention.qk_nope_head_dim", "u32", qk_nope),
        (p + "attention.qk_rope_head_dim", "u32", qk_rope),
        (p + "attention.layer_norm_rms_epsilon", "f32", float(cfg["rms_norm_eps"])),
        (p + "attention.gated_mla", "bool", bool(cfg["gated_mla"])),
        (p + "attention.gating_type", "string", str(cfg["gating_type"])),
        (p + "attention.learnable_sink", "bool", bool(cfg["learnable_sink"])),
        (p + "attention.post_proj_norm", "bool", bool(cfg["attn_post_proj_norm"])),
        (p + "attention.causal", "bool", True),
        (p + "draft_mlp_type", "string", str(cfg["draft_mlp_type"])),
        (p + "expert_count", "u32", int(cfg["num_experts"])),
        (p + "expert_used_count", "u32", int(cfg["num_experts_per_tok"])),
        (p + "expert_feed_forward_length", "u32", int(cfg["moe_intermediate_size"])),
        (p + "routed_expert_hidden_size", "u32", int(cfg["routed_expert_hidden_size"])),
        (p + "expert_shared_count", "u32", int(cfg["num_shared_experts"])),
        (p + "route_norm", "bool", bool(cfg["route_norm"])),
        (p + "router_scaling_factor", "f32", float(cfg["router_scaling_factor"])),
        (p + "swiglu_limit", "f32", float(cfg["swiglu_limit"])),
        (p + "sandwich_norm", "bool", bool(cfg["sandwich_norm"])),
        (p + "hidden_act", "string", str(cfg.get("hidden_act", "silu"))),
        (p + "num_target_layers", "u32", int(cfg["num_target_layers"])),
        (p + "target_hidden_size", "u32", int(cfg["target_hidden_size"])),
        (p + "target_num_hidden_layers", "u32", int(cfg["target_num_hidden_layers"])),
        (p + "target_layer_ids", "array:i32", [int(x) for x in cfg["target_layer_ids"]]),
        (p + "target_kv_layers", "array:i32", [int(x) for x in cfg["target_kv_layers"]]),
        (p + "target_index_layers", "array:i32", [int(x) for x in cfg["target_index_layer"]]),
        (p + "target_index_top_k", "u32", int(cfg["target_index_topk"])),
        (p + "rope.dimension_count", "u32", qk_rope),
        (p + "rope.freq_base", "f32", float(rope.get("rope_theta", 10000000.0))),
        (p + "rope.mrope_interleaved", "bool", bool(rope.get("mrope_interleaved", True))),
        (p + "rope.mrope_section", "array:i32", [int(x) for x in rope.get("mrope_section", [12, 10, 10])]),
        (p + "rope.type", "string", str(rope.get("rope_type", "default"))),
        (p + "mtp_fusion", "string", str(cfg["mtp_fusion"])),
        (p + "enable_hidden_correction", "bool", bool(cfg["enable_hidden_correction"])),
        (p + "hidden_correction_length", "u32", int(cfg["hidden_correction_intermediate_size"])),
        (p + "attentive_correction", "bool", bool(cfg["attentive_correction"])),
        (p + "attentive_correction_source_layer", "i32", int(cfg["attentive_correction_source_layer"])),
        (p + "attentive_correction_block_keys", "bool", bool(cfg["attentive_correction_block_keys"])),
        (p + "attentive_correction_block_mode", "string", str(cfg["attentive_correction_block_mode"])),
        (p + "attentive_correction_block_kv_in", "string", str(cfg["attentive_correction_block_kv_in"])),
        (p + "has_confidence_head", "bool", False),
        (p + "rope_layout", "string", "norm_adjacent"),
        ("tokenizer.ggml.mask_token_id", "u32", int(cfg["mask_token_id"])),
        ("tokenizer.ggml.bos_token_id", "u32", int(cfg["bos_token_id"])),
        ("tokenizer.ggml.eos_token_id", "u32", int(cfg["eos_token_id"])),
        ("tokenizer.ggml.pad_token_id", "u32", int(cfg["pad_token_id"])),
    ]


def _encode_scalar(type_name: str, value: Any) -> bytes:
    if type_name == "string":
        b = str(value).encode("utf-8")
        return struct.pack("<Q", len(b)) + b
    fmt = {
        "u8": "<B",
        "i8": "<b",
        "u16": "<H",
        "i16": "<h",
        "u32": "<I",
        "i32": "<i",
        "f32": "<f",
        "bool": "<?",
        "u64": "<Q",
        "i64": "<q",
        "f64": "<d",
    }[type_name]
    return struct.pack(fmt, value)


def _encode_kv(key: str, type_name: str, value: Any) -> bytes:
    kb = key.encode("utf-8")
    out = bytearray(struct.pack("<Q", len(kb)) + kb)
    if type_name.startswith("array:"):
        elem = type_name.split(":", 1)[1]
        out += struct.pack("<IIQ", META_TYPE_IDS["array"], META_TYPE_IDS[elem], len(value))
        for item in value:
            out += _encode_scalar(elem, item)
        return bytes(out)
    out += struct.pack("<I", META_TYPE_IDS[type_name])
    out += _encode_scalar(type_name, value)
    return bytes(out)


def gguf_tensor_byte_size(dims: list[int], ggml_type: int) -> int:
    if not dims or any(d <= 0 for d in dims):
        raise ValueError(f"Invalid GGUF dims: {dims}")
    if ggml_type == GGML_TYPE_F32:
        n = 1
        for d in dims:
            n *= d
        return n * 4
    if ggml_type == GGML_TYPE_Q8_0:
        if dims[0] % 32 != 0:
            raise ValueError(f"Q8_0 dim[0] must be multiple of 32, got {dims}")
        row_b = (dims[0] // 32) * 34
        n = 1
        for d in dims[1:]:
            n *= d
        return row_b * n
    raise ValueError(f"Unsupported ggml_type {ggml_type}")


def read_safetensors_header(path: pathlib.Path) -> tuple[dict[str, dict[str, Any]], int]:
    file_size = path.stat().st_size
    if file_size < 8:
        raise ValueError(f"Truncated safetensors file: {path}")
    with path.open("rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        if hdr_len == 0 or hdr_len > (64 << 20) or 8 + hdr_len > file_size:
            raise ValueError(f"Invalid safetensors header length {hdr_len} in {path}")
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
    hdr.pop("__metadata__", None)
    return hdr, 8 + hdr_len


def read_gguf_header(path: pathlib.Path) -> tuple[dict[str, Any], dict[str, dict[str, Any]], int, int]:
    """Minimal standalone GGUF v3 header reader for --verify and unit tests."""
    file_size = path.stat().st_size
    with path.open("rb") as f:
        magic, version, n_tensors, n_kv = struct.unpack("<IIQQ", f.read(24))
        if magic != GGUF_MAGIC:
            raise ValueError(f"Bad GGUF magic: 0x{magic:08x}")
        if version != GGUF_VERSION:
            raise ValueError(f"Unsupported GGUF version: {version}")

        def read_str() -> str:
            ln = struct.unpack("<Q", f.read(8))[0]
            return f.read(ln).decode("utf-8")

        def read_scalar(vt: int) -> Any:
            if vt == META_TYPE_IDS["string"]:
                return read_str()
            fmt_sz = {
                0: ("<B", 1),
                1: ("<b", 1),
                2: ("<H", 2),
                3: ("<h", 2),
                4: ("<I", 4),
                5: ("<i", 4),
                6: ("<f", 4),
                7: ("<?", 1),
                10: ("<Q", 8),
                11: ("<q", 8),
                12: ("<d", 8),
            }[vt]
            return struct.unpack(fmt_sz[0], f.read(fmt_sz[1]))[0]

        meta: dict[str, Any] = {}
        for _ in range(n_kv):
            k = read_str()
            vt = struct.unpack("<I", f.read(4))[0]
            if vt == META_TYPE_IDS["array"]:
                et, cnt = struct.unpack("<IQ", f.read(12))
                meta[k] = [read_scalar(et) for _ in range(cnt)]
            else:
                meta[k] = read_scalar(vt)

        alignment = int(meta.get("general.alignment", DEFAULT_ALIGNMENT))
        tensors: dict[str, dict[str, Any]] = {}
        for _ in range(n_tensors):
            name = read_str()
            nd = struct.unpack("<I", f.read(4))[0]
            dims = list(struct.unpack(f"<{nd}Q", f.read(8 * nd)))
            ggml_type, rel_off = struct.unpack("<IQ", f.read(12))
            if name in tensors:
                raise ValueError(f"Duplicate GGUF tensor: {name}")
            tensors[name] = {
                "dims": dims,
                "ggml_type": ggml_type,
                "rel_offset": rel_off,
                "bytes": gguf_tensor_byte_size(dims, ggml_type),
            }
        pos = f.tell()
        data_start = (pos + alignment - 1) // alignment * alignment
        for name, info in tensors.items():
            end = data_start + info["rel_offset"] + info["bytes"]
            if end > file_size:
                raise ValueError(f"Tensor {name} exceeds file EOF ({end} > {file_size})")
        return meta, tensors, data_start, alignment


def verify_packed_gguf(gguf_path: pathlib.Path, cfg: dict[str, Any]) -> dict[str, Any]:
    """Validate packed GGUF header, all 88 tensor names/dims/types, alignment, and F32 finiteness."""
    meta, tensors, data_start, alignment = read_gguf_header(gguf_path)
    if meta.get("general.architecture") != "hy4_angelspec_draft":
        raise ValueError(f"Bad architecture: {meta.get('general.architecture')!r}")
    specs = expected_tensor_specs(cfg)
    if set(tensors.keys()) != set(specs.keys()):
        missing = sorted(set(specs.keys()) - set(tensors.keys()))
        extra = sorted(set(tensors.keys()) - set(specs.keys()))
        raise ValueError(f"Tensor set mismatch: missing={missing[:5]} extra={extra[:5]}")
    n_f32 = 0
    n_q8 = 0
    with gguf_path.open("rb") as f:
        for name, (exp_dims, exp_type) in sorted(specs.items()):
            info = tensors[name]
            if info["dims"] != exp_dims:
                raise ValueError(f"Shape mismatch for {name}: got {info['dims']} expected {exp_dims}")
            if info["ggml_type"] != exp_type:
                raise ValueError(f"Type mismatch for {name}: got {info['ggml_type']} expected {exp_type}")
            if info["rel_offset"] % alignment != 0:
                raise ValueError(f"Unaligned tensor offset for {name}: {info['rel_offset']}")
            if exp_type == GGML_TYPE_F32:
                n_f32 += 1
                f.seek(data_start + info["rel_offset"])
                arr = np.frombuffer(f.read(info["bytes"]), dtype="<f4")
                if not np.all(np.isfinite(arr)):
                    raise ValueError(f"Non-finite value in F32 tensor {name}")
            elif exp_type == GGML_TYPE_Q8_0:
                n_q8 += 1
    return {
        "tensors": len(tensors),
        "f32": n_f32,
        "q8_0": n_q8,
        "bytes": gguf_path.stat().st_size,
        "data_start": data_start,
        "alignment": alignment,
        "metadata_keys": len(meta),
    }


def pack_dfly2_b6(
    safetensors_path: pathlib.Path,
    config_path: pathlib.Path,
    output_path: pathlib.Path | None,
    alignment: int = DEFAULT_ALIGNMENT,
    dry_run: bool = False,
    verify: bool = False,
    name: str = "Hy4-flash-DFly2-B6",
) -> dict[str, Any]:
    """Pack Hy4-flash-DFly2-B6 safetensors + config.json into a Q8_0 GGUF v3 file."""
    if alignment <= 0 or (alignment & (alignment - 1)) != 0:
        raise ValueError(f"Alignment must be a positive power of 2, got {alignment}")
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    meta_kvs = build_dfly2_b6_metadata(cfg, name=name)
    specs = expected_tensor_specs(cfg)
    st_hdr, st_data_start = read_safetensors_header(safetensors_path)

    if len(st_hdr) != len(specs):
        raise ValueError(f"Expected {len(specs)} tensors in {safetensors_path}, got {len(st_hdr)}")

    plan: list[dict[str, Any]] = []
    seen_gguf: set[str] = set()
    rel_offset = 0
    n_f32_src = 0
    n_bf16_src = 0
    n_f32_out = 0
    n_q8_out = 0
    st_file_size = safetensors_path.stat().st_size

    # Deterministic sorted GGUF tensor order
    mapped_pairs = sorted((map_safetensors_name(k), k) for k in st_hdr.keys())
    for gname, sname in mapped_pairs:
        if gname in seen_gguf:
            raise ValueError(f"Duplicate mapped GGUF tensor name: {gname}")
        seen_gguf.add(gname)
        if gname not in specs:
            raise ValueError(f"Mapped tensor not in expected spec: {gname} (from {sname})")
        exp_dims, exp_type = specs[gname]
        entry = st_hdr[sname]
        src_dtype = entry["dtype"]
        src_shape = [int(x) for x in entry["shape"]]
        off0, off1 = int(entry["data_offsets"][0]), int(entry["data_offsets"][1])
        src_bytes = off1 - off0
        if off0 < 0 or off1 < off0 or st_data_start + off1 > st_file_size:
            raise ValueError(f"Out-of-bounds safetensors payload for {sname}")
        gguf_dims = list(reversed(src_shape))
        if gguf_dims != exp_dims:
            raise ValueError(f"Shape mismatch for {sname} -> {gname}: got {gguf_dims}, expected {exp_dims}")
        elem_count = 1
        for d in src_shape:
            elem_count *= d
        if src_dtype == "F32":
            n_f32_src += 1
            if src_bytes != elem_count * 4:
                raise ValueError(f"F32 byte size mismatch for {sname}: {src_bytes} != {elem_count * 4}")
            if exp_type != GGML_TYPE_F32:
                raise ValueError(f"Native F32 tensor {sname} must remain F32 in GGUF")
        elif src_dtype == "BF16":
            n_bf16_src += 1
            if src_bytes != elem_count * 2:
                raise ValueError(f"BF16 byte size mismatch for {sname}: {src_bytes} != {elem_count * 2}")
        else:
            raise ValueError(f"Unsupported safetensors dtype {src_dtype!r} for {sname}")

        out_bytes = gguf_tensor_byte_size(gguf_dims, exp_type)
        if exp_type == GGML_TYPE_F32:
            n_f32_out += 1
        else:
            n_q8_out += 1
        plan.append({
            "st_name": sname,
            "gguf_name": gname,
            "src_dtype": src_dtype,
            "src_off": st_data_start + off0,
            "src_bytes": src_bytes,
            "dims": gguf_dims,
            "ggml_type": exp_type,
            "rel_offset": rel_offset,
            "out_bytes": out_bytes,
        })
        rel_offset = (rel_offset + out_bytes + alignment - 1) // alignment * alignment

    missing = sorted(set(specs.keys()) - seen_gguf)
    if missing:
        raise ValueError(f"Missing expected tensors: {missing[:5]}")

    # Build header bytes
    header = bytearray()
    header += struct.pack("<IIQQ", GGUF_MAGIC, GGUF_VERSION, len(plan), len(meta_kvs))
    for k, t, v in meta_kvs:
        header += _encode_kv(k, t, v)
    for item in plan:
        nb = item["gguf_name"].encode("utf-8")
        header += struct.pack("<Q", len(nb)) + nb
        header += struct.pack("<I", len(item["dims"]))
        header += struct.pack(f"<{len(item['dims'])}Q", *item["dims"])
        header += struct.pack("<IQ", item["ggml_type"], item["rel_offset"])
    header_pad = (-len(header)) % alignment
    header += b"\0" * header_pad
    total_est = len(header) + rel_offset

    summary: dict[str, Any] = {
        "tensors": len(plan),
        "src_f32": n_f32_src,
        "src_bf16": n_bf16_src,
        "out_f32": n_f32_out,
        "out_q8_0": n_q8_out,
        "metadata_keys": len(meta_kvs),
        "data_start": len(header),
        "estimated_bytes": total_est,
    }
    if dry_run or output_path is None:
        return summary

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    try:
        with safetensors_path.open("rb") as fin, tmp_path.open("wb") as fout:
            fout.write(header)
            for item in plan:
                fin.seek(item["src_off"])
                if item["ggml_type"] == GGML_TYPE_F32:
                    raw = fin.read(item["src_bytes"])
                    if len(raw) != item["src_bytes"]:
                        raise ValueError(f"Short read for {item['st_name']}")
                    if item["src_dtype"] == "F32":
                        arr = np.frombuffer(raw, dtype="<f4")
                        if not np.all(np.isfinite(arr)):
                            raise ValueError(f"Non-finite value in F32 tensor {item['st_name']}")
                        payload = raw
                    else:
                        arr = bf16_bytes_to_f32(raw)
                        if not np.all(np.isfinite(arr)):
                            raise ValueError(f"Non-finite value in BF16->F32 tensor {item['st_name']}")
                        payload = arr.astype("<f4", copy=False).tobytes()
                    if len(payload) != item["out_bytes"]:
                        raise ValueError(f"Payload size mismatch for {item['gguf_name']}")
                    fout.write(payload)
                    written = len(payload)
                elif item["ggml_type"] == GGML_TYPE_Q8_0:
                    # Stream BF16 -> F32 -> Q8_0 in 8 MiB BF16 chunks (4M elems = 131,072 blocks of 32)
                    chunk_src_bytes = (1 << 22) * 2
                    remaining = item["src_bytes"]
                    written = 0
                    while remaining > 0:
                        take = min(remaining, chunk_src_bytes)
                        if take % 64 != 0:
                            raise ValueError(f"BF16 chunk size {take} not aligned to 32 elements for {item['st_name']}")
                        raw_chunk = fin.read(take)
                        if len(raw_chunk) != take:
                            raise ValueError(f"Short read for {item['st_name']}")
                        arr_chunk = bf16_bytes_to_f32(raw_chunk)
                        q_chunk = quantize_q8_0(arr_chunk)
                        fout.write(q_chunk)
                        written += len(q_chunk)
                        remaining -= take
                    if written != item["out_bytes"]:
                        raise ValueError(f"Payload size mismatch for {item['gguf_name']}: {written} != {item['out_bytes']}")
                else:
                    raise ValueError(f"Unsupported output type {item['ggml_type']}")
                pad = (-written) % alignment
                if pad:
                    fout.write(b"\0" * pad)
        os.replace(tmp_path, output_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise

    summary["bytes"] = output_path.stat().st_size
    if verify:
        summary["verify"] = verify_packed_gguf(output_path, cfg)
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Pack AngelSlim/Hy4-flash-DFly2-B6 safetensors into Q8_0 GGUF v3.")
    ap.add_argument("--input", required=True, help="Model directory or path to model.safetensors")
    ap.add_argument("--config", default=None, help="Path to config.json (defaults to sibling of --input)")
    ap.add_argument("--output", default=None, help="Output .gguf path")
    ap.add_argument("--name", default="Hy4-flash-DFly2-B6", help="general.name value")
    ap.add_argument("--alignment", type=int, default=DEFAULT_ALIGNMENT, help="GGUF data alignment (power of 2)")
    ap.add_argument("--dry-run", action="store_true", help="Validate headers and report sizes without writing output")
    ap.add_argument("--verify", action="store_true", help="Verify written GGUF header, shapes, dtypes, and F32 finiteness")
    args = ap.parse_args(argv)

    inp = pathlib.Path(args.input)
    if inp.is_dir():
        st_path = inp / "model.safetensors"
        cfg_path = pathlib.Path(args.config) if args.config else inp / "config.json"
    else:
        st_path = inp
        cfg_path = pathlib.Path(args.config) if args.config else inp.parent / "config.json"
    if not st_path.is_file():
        print(f"ERROR: safetensors not found: {st_path}", file=sys.stderr)
        return 2
    if not cfg_path.is_file():
        print(f"ERROR: config.json not found: {cfg_path}", file=sys.stderr)
        return 2
    if not args.dry_run and not args.output:
        print("ERROR: --output is required unless --dry-run is set", file=sys.stderr)
        return 2

    out_path = pathlib.Path(args.output) if args.output else None
    summary = pack_dfly2_b6(
        st_path,
        cfg_path,
        out_path,
        alignment=args.alignment,
        dry_run=args.dry_run,
        verify=args.verify,
        name=args.name,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
