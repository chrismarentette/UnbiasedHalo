#!/usr/bin/env python3
"""QFN (qwen4exp) EXL3 pack structural validator + deterministic synthetic fixture builder.

    python3 tools/exl3_qfn_validate.py PACK.exl3pack [--json [FILE]]

This is a **structural-only** validator for canonical UHX3PACK v1 packs that declare the
`qwen4exp` (Qwen3.8-Flash-Next / QFN) family.  It validates the canonical container through
`tools/exl3_pack.py`'s `PackFile`, then enforces QFN-specific rules grounded in the merged
loader hook (`src/core/exl3_loader.cpp`) and llama.cpp's `conversion/qwen4exp.py` +
`conversion/qwen.py` (+ `gguf-py/gguf/tensor_mapping.py` QWEN4EXP entries read from a local
checkout; note the submodule is unpopulated in some worktrees):

  * QFN config: flat or nested `text_config`, `model_type == "qwen4exp"`, required geometry,
    architecture allow-list, `layer_types` of exact length (linear_attention/full_attention);
  * embedded `tokenizer.json` aux: valid JSON object with `model.type == "BPE"`, plus config
    presence (`model_config` or aux `config.json`);
  * MoE expert layouts: every layer `0..num_hidden_layers-1` exactly once in increasing layer
    order, layout dims == config (n_embd=hidden_size, n_ff=moe_intermediate_size,
    n_experts=num_experts), v8 32-byte records with valid EXL3 type tags (half steps require
    mul1 cb=2) and exact gate/up/down align64 byte geometry;
  * tensor naming allow-list for QFN HF names (duplicates refused by PackFile; unknown names
    and out-of-range `model.layers.N` refused here), no EXL3 sidecar suffix (`.trellis`,
    `.suh`, `.svh`, `.signs`, `.mul1`, `.mcg`, ...) leaked as a dense tensor;
  * dense/token-embedding/ngram-table presence and shapes for the geometry derivable from the
    config (embed_tokens, lm_head, model.norm, q/k norm, attention/shared-expert/router dims).

It never reads weight payload bytes, downloads anything, or claims real QFN weight validation:
no real QFN EXL3 checkpoint exists on hand; positive fixtures are synthetic/deterministic.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import re
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import exl3_pack as X  # noqa: E402

__all__ = ["validate_qfn_pack", "make_qfn_fixture", "qfn_config", "main"]

LEAK_SUFFIXES = (".trellis", ".suh", ".svh", ".su", ".sv", ".signs", ".mul1", ".mcg")

_PLE_EMBED_RE = re.compile(
    r"^(?:model\.)?(?:layers\.\d+\.ple\.)?ple_embedding\."
    r"(?:ngram_embedding|layer_multipliers|ngram_heads_offsets|ngram_heads_vocab_sizes)"
    r"(?:\.shard_\d+)?(?:\.weight)?$")

_GLOBAL_NAMES = (
    re.compile(r"^(?:model\.)?embed_tokens(?:\.weight)?$"),
    re.compile(r"^lm_head(?:\.weight)?$"),
    re.compile(r"^model\.norm\.weight$"),
    re.compile(
        r"^model\.hyper_connection_mixer\."
        r"(?:hc_norm|input_mix_weight_down|input_mix_weight_up)\.weight$"),
)

_LAYER_SUFFIX_RE = re.compile(
    r"^(?:"
    r"attn_hyper_connection\.(?:hc_norm|input_mix_weight_down|input_mix_weight_up|block_inject_weight)\.weight"
    r"|mlp_hyper_connection\.(?:hc_norm|input_mix_weight_down|input_mix_weight_up|block_inject_weight)\.weight"
    r"|self_attn\.(?:q_proj|k_proj|v_proj|o_proj|q_norm|k_norm)(?:\.weight)?"
    r"|self_attn\.indexer\.(?:q_proj|k_proj|q_layernorm|k_layernorm|index_qk_proj)(?:\.weight)?"
    r"|linear_attn\.(?:in_proj_qkv|in_proj_qkvz|in_proj_z|in_proj_a|in_proj_b|in_proj_ba"
    r"|conv1d|dt_proj|dt_bias|A_log|norm|out_proj)(?:\.weight)?"
    r"|ple\.(?:key_proj|value_proj|norm_key|norm_query|norm_conv|conv1d)(?:\.weight)?"
    r"|mlp\.gate(?:\.weight)?"
    r"|mlp\.shared_expert_gate(?:\.weight)?"
    r"|mlp\.shared_expert\.(?:gate_proj|up_proj|down_proj)(?:\.weight)?"
    r"|mlp\.experts\.\d+\.(?:gate_proj|up_proj|down_proj)(?:\.weight)?"
    r"|mlp\.experts\.(?:gate_up_proj|down_proj)(?:\.weight)?"
    r")$")

_LAYER_NAME_RE = re.compile(r"^model\.layers\.(\d+)\.(.+)$")
_DENSE_ONLY_RE = re.compile(
    r"(?:^|\.)(?:norm|hc_norm|q_norm|k_norm|q_layernorm|k_layernorm|conv1d|A_log|dt_bias)$")


def _base(name: str) -> str:
    return name[:-len(".weight")] if name.endswith(".weight") else name


def _is_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _pos_int(v, what: str) -> int:
    if not _is_int(v) or v <= 0:
        raise X.PackError(f"{what} must be a positive integer (got {v!r})")
    return int(v)


def _strict_json(raw: bytes, label: str):
    def no_dups(pairs):
        d = {}
        for k, v in pairs:
            if k in d:
                raise X.PackError(f"{label}: duplicate JSON key '{k}'")
            d[k] = v
        return d

    def bad_const(tok):
        raise X.PackError(f"{label}: non-finite JSON constant '{tok}'")

    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as e:
        raise X.PackError(f"{label}: invalid UTF-8: {e}") from e
    try:
        return json.loads(text, object_pairs_hook=no_dups, parse_constant=bad_const)
    except X.PackError:
        raise
    except Exception as e:
        raise X.PackError(f"{label}: invalid JSON: {e}") from e


# ------------------------------------------------------------------------------------------------
# QFN config (mirrors validate_qwen4exp_config_json in src/core/exl3_loader.cpp)
def _pick(root: dict, tc: dict | None, key: str, default=None):
    if tc is not None and key in tc:
        return tc[key]
    return root.get(key, default)


def _require_pos(root: dict, tc: dict | None, key: str, where: str) -> int:
    if key not in root and (tc is None or key not in tc):
        raise X.PackError(f"{where}: missing required key '{key}'")
    return _pos_int(_pick(root, tc, key), f"{where}: '{key}'")


def _first_pos(root: dict, tc: dict | None, keys: tuple[str, ...], where: str) -> int:
    for key in keys:
        if key in root or (tc is not None and key in tc):
            return _pos_int(_pick(root, tc, key), f"{where}: '{key}'")
    listed = ", ".join(f"'{k}'" for k in keys)
    raise X.PackError(f"{where}: missing required key (one of {listed})")


def validate_qfn_config(obj, where: str) -> dict:
    if not isinstance(obj, dict):
        raise X.PackError(f"QFN {where} must be a JSON object")
    model_type = obj.get("model_type")
    if not isinstance(model_type, str):
        raise X.PackError(f"{where}: missing or non-string 'model_type'")
    if model_type != "qwen4exp":
        raise X.PackError(
            f"{where}: model_type is '{model_type}', expected 'qwen4exp' for this family")
    tc = obj.get("text_config")
    if tc is not None and not isinstance(tc, dict):
        raise X.PackError(f"{where}: 'text_config' must be an object")
    tc = tc if isinstance(tc, dict) else None

    arch = _pick(obj, tc, "architectures")
    if arch is not None:
        if not isinstance(arch, list) or not arch:
            raise X.PackError(f"{where}: 'architectures' must be a non-empty array")
        known = False
        for a in arch:
            if not isinstance(a, str) or not a:
                raise X.PackError(f"{where}: 'architectures' entries must be non-empty strings")
            if a in ("Qwen4ExpForCausalLM", "Qwen4ExpForConditionalGeneration"):
                known = True
        if not known:
            raise X.PackError(
                f"{where}: 'architectures' must name Qwen4ExpForCausalLM or Qwen4ExpForConditionalGeneration")

    geom: dict[str, int] = {}
    for key in ("hidden_size", "num_hidden_layers", "num_attention_heads", "vocab_size"):
        geom[key] = _require_pos(obj, tc, key, where)
    for key in ("num_key_value_heads", "head_dim"):
        if key in obj or (tc is not None and key in tc):
            geom[key] = _pos_int(_pick(obj, tc, key), f"{where}: '{key}'")
    geom.setdefault("num_key_value_heads", geom["num_attention_heads"])
    geom.setdefault("head_dim", geom["hidden_size"] // geom["num_attention_heads"])
    geom["moe_intermediate_size"] = _first_pos(
        obj, tc, ("moe_intermediate_size", "expert_intermediate_size", "intermediate_size"), where)
    geom["num_experts"] = _first_pos(
        obj, tc, ("num_experts", "num_local_experts", "n_routed_experts", "expert_count"), where)

    eps = _pick(obj, tc, "rms_norm_eps")
    if eps is None:
        eps = _pick(obj, tc, "norm_eps")
    if eps is None:
        raise X.PackError(f"{where}: missing required key 'rms_norm_eps' (or 'norm_eps')")
    if isinstance(eps, bool) or not isinstance(eps, (int, float)) or not math.isfinite(float(eps)) \
            or float(eps) <= 0.0:
        raise X.PackError(f"{where}: 'rms_norm_eps' must be a positive finite number")

    layers = geom["num_hidden_layers"]
    if "layer_types" not in obj and (tc is None or "layer_types" not in tc):
        raise X.PackError(f"{where}: missing required key 'layer_types'")
    layer_types = _pick(obj, tc, "layer_types")
    if not isinstance(layer_types, list):
        raise X.PackError(f"{where}: 'layer_types' must be an array")
    if len(layer_types) != layers:
        raise X.PackError(
            f"{where}: 'layer_types' has {len(layer_types)} entries, num_hidden_layers is {layers}")
    for i, lt in enumerate(layer_types):
        if lt not in ("linear_attention", "full_attention"):
            raise X.PackError(
                f"{where}: layer_types[{i}] must be linear_attention or full_attention")
    tie = _pick(obj, tc, "tie_word_embeddings")
    if tie is not None and not isinstance(tie, bool):
        raise X.PackError(f"{where}: 'tie_word_embeddings' must be a boolean")
    geom["tie_word_embeddings"] = bool(tie) if tie is not None else False
    geom["layer_types"] = list(layer_types)
    return geom


def validate_qfn_tokenizer(raw: bytes, label: str) -> dict:
    tok = _strict_json(raw, label)
    if not isinstance(tok, dict):
        raise X.PackError(f"QFN {label} must be a JSON object")
    model = tok.get("model")
    if not isinstance(model, dict):
        raise X.PackError(f"QFN {label} has no 'model' object")
    if model.get("type") != "BPE":
        raise X.PackError(
            f"QFN {label} model.type must be 'BPE' (GPT-2 byte-level BPE)")
    return tok


# ------------------------------------------------------------------------------------------------
# tensor naming/shape helpers
def _name_allowed(name: str) -> bool:
    if any(p.match(name) for p in _GLOBAL_NAMES):
        return True
    if _PLE_EMBED_RE.match(name):
        return True
    m = _LAYER_NAME_RE.match(name)
    return bool(m and _LAYER_SUFFIX_RE.match(m.group(2)))


def _check_tensor_name(name: str, kind: str, num_layers: int) -> None:
    if kind == "dense" and name.endswith(LEAK_SUFFIXES):
        raise X.PackError(
            f"dense tensor '{name}' leaks an EXL3 sidecar suffix; "
            f"trellis/suh/svh/signs/codebook planes must not appear as kind=dense")
    if not _name_allowed(name):
        raise X.PackError(f"unknown/non-QFN tensor name '{name}' ({kind})")
    m = _LAYER_NAME_RE.match(name)
    if m:
        layer = int(m.group(1))
        if layer >= num_layers:
            raise X.PackError(
                f"tensor '{name}' layer index {layer} out of range for num_hidden_layers={num_layers}")
    if _PLE_EMBED_RE.match(name) and _base(name).endswith("ngram_embedding") and kind != "exl3_ngram_table":
        raise X.PackError(
            f"QFN PLE ngram table '{name}' must be kind=exl3_ngram_table (got {kind})")


def _require_dense_shape(t: dict) -> list[int]:
    shp = t.get("shape")
    if not isinstance(shp, list) or not shp:
        raise X.PackError(f"dense tensor '{t['name']}' is missing a non-empty shape array")
    return shp


def _check_dense_qfn_shape(t: dict, geom: dict) -> None:
    name = t["name"]
    base = _base(name)
    shp = _require_dense_shape(t)
    H = geom["hidden_size"]
    V = geom["vocab_size"]
    HD = geom["head_dim"]
    NH = geom["num_attention_heads"]
    KVH = geom["num_key_value_heads"]
    FF = geom["moe_intermediate_size"]
    NE = geom["num_experts"]

    def eq(expected, what):
        if list(shp) != list(expected):
            raise X.PackError(
                f"dense tensor '{name}' shape {shp} != expected {list(expected)} ({what})")

    if base == "model.embed_tokens":
        eq([V, H], "QFN token embedding [vocab_size, hidden_size]")
    elif base == "lm_head":
        eq([V, H], "QFN lm_head [vocab_size, hidden_size]")
    elif base == "model.norm":
        eq([H], "QFN final norm [hidden_size]")
    elif base.endswith(("self_attn.q_norm", "self_attn.k_norm")):
        eq([HD], "QFN q/k norm [head_dim]")
    elif base.endswith(("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj")):
        if len(shp) != 2 or shp[1] != H:
            raise X.PackError(
                f"dense tensor '{name}' shape {shp} input dim != hidden_size {H}")
        expected_out = (NH if base.endswith("self_attn.q_proj") else KVH) * HD
        if base.endswith("self_attn.q_proj"):
            # QFN full-attention q_proj may pack [q|gate] per head (2x rows); accept 1x or 2x.
            if shp[0] not in (expected_out, 2 * expected_out):
                raise X.PackError(
                    f"dense tensor '{name}' shape {shp} output dim not {expected_out} or {2 * expected_out}")
        elif shp[0] != expected_out:
            raise X.PackError(
                f"dense tensor '{name}' shape {shp} output dim != {expected_out}")
    elif base.endswith("self_attn.o_proj"):
        if len(shp) != 2 or shp[0] != H:
            raise X.PackError(f"dense tensor '{name}' shape {shp} output dim != hidden_size {H}")
    elif base.endswith("self_attn.indexer.q_proj") or base.endswith("self_attn.indexer.k_proj") \
            or base.endswith("self_attn.indexer.index_qk_proj"):
        if len(shp) != 2 or shp[1] != H:
            raise X.PackError(f"dense tensor '{name}' shape {shp} input dim != hidden_size {H}")
    elif base.endswith("linear_attn.out_proj"):
        if len(shp) != 2 or shp[0] != H:
            raise X.PackError(f"dense tensor '{name}' shape {shp} output dim != hidden_size {H}")
    elif base.endswith("mlp.gate"):
        eq([NE, H], "QFN router [num_experts, hidden_size]")
    elif base.endswith("mlp.shared_expert.gate_proj") or base.endswith("mlp.shared_expert.up_proj"):
        eq([FF, H], "QFN shared expert gate/up [moe_intermediate_size, hidden_size]")
    elif base.endswith("mlp.shared_expert.down_proj"):
        eq([H, FF], "QFN shared expert down [hidden_size, moe_intermediate_size]")
    elif re.search(r"\.mlp\.experts\.\d+\.(?:gate_proj|up_proj)$", base):
        eq([FF, H], "QFN routed expert gate/up [moe_intermediate_size, hidden_size]")
    elif re.search(r"\.mlp\.experts\.\d+\.down_proj$", base):
        eq([H, FF], "QFN routed expert down [hidden_size, moe_intermediate_size]")


def _check_matrix_qfn_shape(t: dict, geom: dict) -> None:
    name = t["name"]
    base = _base(name)
    k, n = t["k"], t["n"]
    H = geom["hidden_size"]
    V = geom["vocab_size"]
    HD = geom["head_dim"]
    NH = geom["num_attention_heads"]
    KVH = geom["num_key_value_heads"]
    FF = geom["moe_intermediate_size"]
    NE = geom["num_experts"]
    if _DENSE_ONLY_RE.search(base):
        raise X.PackError(f"tensor '{name}' must be dense (norm/1D plane), not exl3_matrix")
    if base == "model.embed_tokens":
        raise X.PackError(f"tensor '{name}' must be dense or exl3_token_embedding, not exl3_matrix")
    if base == "lm_head":
        if (k, n) != (H, V):
            raise X.PackError(f"lm_head matrix dims {k}x{n} != hidden_size x vocab_size {H}x{V}")
    elif base.endswith(("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj")):
        if k != H:
            raise X.PackError(f"matrix '{name}' k={k} != hidden_size {H}")
        expected_out = (NH if base.endswith("self_attn.q_proj") else KVH) * HD
        if base.endswith("self_attn.q_proj"):
            if n not in (expected_out, 2 * expected_out):
                raise X.PackError(
                    f"matrix '{name}' n={n} not {expected_out} or {2 * expected_out}")
        elif n != expected_out:
            raise X.PackError(f"matrix '{name}' n={n} != {expected_out}")
    elif base.endswith("self_attn.o_proj"):
        if n != H:
            raise X.PackError(f"matrix '{name}' n={n} != hidden_size {H}")
    elif base.endswith("self_attn.indexer.q_proj") or base.endswith("self_attn.indexer.k_proj") \
            or base.endswith("self_attn.indexer.index_qk_proj"):
        if k != H:
            raise X.PackError(f"matrix '{name}' k={k} != hidden_size {H}")
    elif base.endswith("linear_attn.out_proj"):
        if n != H:
            raise X.PackError(f"matrix '{name}' n={n} != hidden_size {H}")
    elif base.endswith("mlp.gate"):
        if (k, n) != (H, NE):
            raise X.PackError(f"router matrix dims {k}x{n} != hidden_size x num_experts {H}x{NE}")
    elif base.endswith("mlp.shared_expert.gate_proj") or base.endswith("mlp.shared_expert.up_proj"):
        if (k, n) != (H, FF):
            raise X.PackError(
                f"shared expert gate/up matrix dims {k}x{n} != {H}x{FF}")
    elif base.endswith("mlp.shared_expert.down_proj"):
        if (k, n) != (FF, H):
            raise X.PackError(
                f"shared expert down matrix dims {k}x{n} != {FF}x{H}")


# ------------------------------------------------------------------------------------------------
def validate_qfn_pack(pack_path: str | pathlib.Path) -> dict:
    """Fail-closed QFN structural validation of a canonical UHX3PACK file.

    Returns a summary dict on success; raises PackError with an explicit reason otherwise.
    Never reads weight payload bytes and never claims real QFN weight validation.
    """
    pack_path = pathlib.Path(pack_path)
    try:
        pf = X.PackFile(pack_path)
    except X.PackError:
        raise
    except Exception as e:
        raise X.PackError(f"pack: {e}") from e

    aux_by_name = {f["name"]: f for f in pf.aux_files}

    # ---- config source: manifest model_config preferred, else aux config.json
    cfg_obj = None
    cfg_label = None
    aux_geom = None
    if pf.model_config is not None:
        cfg_obj = pf.model_config
        cfg_label = "manifest:model_config"
    if "config.json" in aux_by_name:
        raw = pf.read_aux_file("config.json")
        aux_cfg = _strict_json(raw, "aux:config.json")
        aux_geom = validate_qfn_config(aux_cfg, "aux:config.json")
        if cfg_obj is None:
            cfg_obj = aux_cfg
            cfg_label = "aux:config.json"
    if cfg_obj is None:
        raise X.PackError("QFN pack has no config: missing manifest model_config and aux config.json")
    geom = validate_qfn_config(cfg_obj, cfg_label)
    if aux_geom is not None and aux_geom != geom:
        # Both embedded config surfaces must agree on QFN geometry/layer types.
        raise X.PackError("QFN aux:config.json disagrees with manifest model_config geometry")

    # explicit family declaration (if present) must be qwen4exp; otherwise derived from config
    fam = pf.manifest.get("family")
    if fam is not None and fam != "qwen4exp":
        raise X.PackError(f"manifest declares family '{fam}', expected 'qwen4exp'")

    # ---- tokenizer aux required, GPT-2 byte-level BPE JSON object
    tok_names = [n for n in aux_by_name if n == "tokenizer.json"]
    if not tok_names:
        tok_names = sorted(n for n in aux_by_name if n.endswith("tokenizer.json"))
    if not tok_names:
        raise X.PackError("QFN pack is missing embedded aux tokenizer.json")
    validate_qfn_tokenizer(pf.read_aux_file(tok_names[0]), f"aux:{tok_names[0]}")

    num_layers = geom["num_hidden_layers"]

    # ---- tensor names/kinds/shapes and leaked-sidecar refusal
    present_bases: set[str] = set()
    for name, t in pf.matrices.items():
        _check_tensor_name(name, "exl3_matrix", num_layers)
        _check_matrix_qfn_shape(t, geom)
        present_bases.add(_base(name))
    for name, t in pf.dense.items():
        _check_tensor_name(name, "dense", num_layers)
        _check_dense_qfn_shape(t, geom)
        present_bases.add(_base(name))
    for name, t in pf.embeddings.items():
        kind = t["kind"]
        _check_tensor_name(name, kind, num_layers)
        base = _base(name)
        present_bases.add(base)
        if kind == "exl3_token_embedding":
            if base != "model.embed_tokens":
                raise X.PackError(
                    f"exl3_token_embedding '{name}' is not model.embed_tokens")
            if t["rows"] != geom["vocab_size"]:
                raise X.PackError(
                    f"token embedding '{name}' rows {t['rows']} != vocab_size {geom['vocab_size']}")
            if t["dim"] != geom["hidden_size"]:
                raise X.PackError(
                    f"token embedding '{name}' dim {t['dim']} != hidden_size {geom['hidden_size']}")
            if t["k2"] != 2 * t["K"] or not 1 <= t["K"] <= 8:
                raise X.PackError(f"token embedding '{name}' bad K/k2")
        elif kind == "exl3_ngram_table":
            if not _PLE_EMBED_RE.match(name) or not base.endswith("ngram_embedding"):
                raise X.PackError(f"exl3_ngram_table '{name}' is not a QFN PLE ngram table")
            h = t.get("hash")
            if not isinstance(h, dict) or h.get("codebook") != "mul1":
                raise X.PackError(
                    f"QFN ngram table '{name}' must carry hash.codebook == 'mul1'")
        else:
            raise X.PackError(f"unsupported embedding kind '{kind}' for '{name}'")

    if "model.embed_tokens" not in present_bases:
        raise X.PackError("QFN pack is missing model.embed_tokens tensor")
    if "model.norm" not in present_bases:
        raise X.PackError("QFN pack is missing model.norm.weight tensor")
    if not geom["tie_word_embeddings"] and "lm_head" not in present_bases:
        raise X.PackError(
            "QFN pack with tie_word_embeddings=false is missing lm_head tensor")

    # ---- MoE expert layouts: every QFN layer exactly once, ordered, config geometry, v8 records
    layers = [lo["layer"] for lo in pf.expert_layouts]
    expected_layers = list(range(num_layers))
    if layers != expected_layers:
        raise X.PackError(
            f"QFN expert_layouts layers {layers} != expected every layer {expected_layers} "
            f"(monotonic, unique, 0..num_hidden_layers-1)")
    for lo in pf.expert_layouts:
        layer = lo["layer"]
        if lo["name"] != f"layers.{layer}.experts":
            raise X.PackError(
                f"expert layout layer {layer} name '{lo['name']}' != 'layers.{layer}.experts'")
        if lo["n_embd"] != geom["hidden_size"]:
            raise X.PackError(
                f"expert layout layer {layer} n_embd {lo['n_embd']} != hidden_size {geom['hidden_size']}")
        if lo["n_ff"] != geom["moe_intermediate_size"]:
            raise X.PackError(
                f"expert layout layer {layer} n_ff {lo['n_ff']} != moe_intermediate_size "
                f"{geom['moe_intermediate_size']}")
        if lo["n_experts"] != geom["num_experts"]:
            raise X.PackError(
                f"expert layout layer {layer} n_experts {lo['n_experts']} != num_experts "
                f"{geom['num_experts']}")
        if len(lo["records"]) != lo["n_experts"]:
            raise X.PackError(f"expert layout layer {layer} record count mismatch")
        for ei, rec in enumerate(lo["records"]):
            try:
                gcb, gk2 = X.parse_exl3_type_id(rec["gu_type"])
                dcb, dk2 = X.parse_exl3_type_id(rec["d_type"])
            except X.PackError as e:
                raise X.PackError(f"layer {layer} expert {ei}: bad v8 record type tag: {e}") from e
            if not X.cb_k2_valid(gcb, gk2) or not X.cb_k2_valid(dcb, dk2):
                raise X.PackError(
                    f"layer {layer} expert {ei}: invalid k2/cb (half steps require mul1)")
            gate_bytes = X.matrix_blob_bytes(lo["n_embd"], lo["n_ff"], gk2)
            up_bytes = gate_bytes
            down_bytes = X.matrix_blob_bytes(lo["n_ff"], lo["n_embd"], dk2)
            expect_gu = X.align_up(gate_bytes, 64) + X.align_up(up_bytes, 64)
            if rec["gate_up_bytes"] != expect_gu:
                raise X.PackError(
                    f"layer {layer} expert {ei}: gate_up_bytes {rec['gate_up_bytes']} != {expect_gu} "
                    f"(QFN gate/up {lo['n_embd']}x{lo['n_ff']})")
            if rec["blob_bytes"] != expect_gu + down_bytes:
                raise X.PackError(
                    f"layer {layer} expert {ei}: blob_bytes {rec['blob_bytes']} != "
                    f"{expect_gu + down_bytes} (QFN down {lo['n_ff']}x{lo['n_embd']})")

    summary = {
        "path": str(pack_path),
        "validation": "structural-only",
        "family": "qwen4exp",
        "config_source": cfg_label,
        "tokenizer_aux": tok_names[0],
        "hidden_size": geom["hidden_size"],
        "num_hidden_layers": num_layers,
        "vocab_size": geom["vocab_size"],
        "num_experts": geom["num_experts"],
        "moe_intermediate_size": geom["moe_intermediate_size"],
        "layer_types": geom["layer_types"],
        "matrices": len(pf.matrices),
        "dense": len(pf.dense),
        "token_embeddings": sum(
            1 for e in pf.embeddings.values() if e["kind"] == "exl3_token_embedding"),
        "ngram_tables": sum(
            1 for e in pf.embeddings.values() if e["kind"] == "exl3_ngram_table"),
        "expert_layers": len(pf.expert_layouts),
        "experts": sum(lo["n_experts"] for lo in pf.expert_layouts),
        "aux_files": len(pf.aux_files),
        "note": "QFN structural validation only; does not validate real QFN weight payloads",
    }
    return summary


# ------------------------------------------------------------------------------------------------
# deterministic synthetic QFN-shaped canonical pack fixture (no weights)
def qfn_config(nested_text_config: bool = False) -> dict:
    fields = {
        "hidden_size": 256,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 64,
        "vocab_size": 128,
        "rms_norm_eps": 1e-5,
        "moe_intermediate_size": 128,
        "num_experts": 2,
        "layer_types": ["linear_attention", "full_attention"],
        "tie_word_embeddings": False,
    }
    cfg = {
        "architectures": ["Qwen4ExpForCausalLM"],
        "model_type": "qwen4exp",
        "quantization_config": {"quant_method": "exl3", "version": "1.7.6",
                                "bits": 4, "codebook": "mul1"},
    }
    if nested_text_config:
        cfg["text_config"] = fields
    else:
        cfg.update(fields)
    return cfg


def _det_bytes(n: int, salt: int) -> bytes:
    arr = (np.arange(n, dtype=np.uint64) * 37 + np.uint64(salt * 101 + 11)) & np.uint64(0xFF)
    return arr.astype(np.uint8).tobytes()


def _add_matrix(builder, name: str, k: int, n: int, k2: int, cb: int, salt: int) -> None:
    suh = _det_bytes(2 * k, salt)
    svh = _det_bytes(2 * n, salt + 1)
    total = X.matrix_blob_bytes(k, n, k2)
    trellis = _det_bytes(total - 2 * k - 2 * n, salt + 2)
    builder.add_matrix_blob(name, k, n, k2, cb, suh, svh, [("bytes", trellis)])


def _expert_mat(k: int, n: int, k2: int, salt: int) -> dict:
    total = X.matrix_blob_bytes(k, n, k2)
    return {
        "suh": _det_bytes(2 * k, salt),
        "svh": _det_bytes(2 * n, salt + 1),
        "trellis": _det_bytes(total - 2 * k - 2 * n, salt + 2),
    }


def make_qfn_fixture(out_path: str | pathlib.Path, nested_text_config: bool = False) -> dict:
    """Write a small deterministic QFN-shaped canonical UHX3PACK fixture (no weights)."""
    out_path = pathlib.Path(out_path)
    cfg = qfn_config(nested_text_config=nested_text_config)
    H, FF, V, HD, L, NE = 256, 128, 128, 64, 2, 2

    b = X.PackBuilder()
    b.model_config = cfg

    # token embedding as EXL3 ring table (K=2, mul1), rows=vocab_size, dim=hidden_size
    K = 2
    groups = (H + X.EMBED_GROUP_DIM - 1) // X.EMBED_GROUP_DIM
    row_words = groups * (1 + 16 * K)
    row_bytes = row_words * 2
    signs = _det_bytes(groups * X.EMBED_GROUP_DIM * 2, 3)
    b.add_token_embedding_blob(
        "model.embed_tokens", V, H, K, groups,
        [("bytes", _det_bytes(V * row_bytes, 4))], row_bytes, signs)

    # qwen4exp PLE n-gram table (K=2, mul1), auxiliary metadata intact
    ng_rows, ng_dim, ng_K, ng_heads = 8, 160, 2, 2
    ng_rw = 1 + ng_dim * ng_K // 16
    ng_rb = ng_rw * 2
    b.add_ngram_table_blob(
        "model.ple_embedding.ngram_embedding", ng_rows, ng_dim, ng_K,
        [("bytes", _det_bytes(ng_rows * ng_rb, 5))], ng_rb,
        _det_bytes(ng_heads * ng_dim * 2, 6),
        [0, 4], [4, 4], [1], ng_heads,
        hash_obj={
            "format": "exl3_ngram_trellis", "version": 1, "codebook": "mul1",
            "codebook_scale": "heuristic", "rows": ng_rows, "shard_rows": ng_rows,
        })

    # dense tensors: final norm, lm_head EXL3 matrix, per-layer router + q_norm + shared expert
    b.add_dense("model.norm.weight", "F32", [H], _det_bytes(H * 4, 7))
    _add_matrix(b, "lm_head", H, V, 8, X.CB_MUL1, 8)   # K=4 mul1
    for layer in range(L):
        p = f"model.layers.{layer}"
        b.add_dense(f"{p}.mlp.gate.weight", "F32", [NE, H], _det_bytes(NE * H * 4, 10 + layer))
        b.add_dense(f"{p}.self_attn.q_norm.weight", "F32", [HD], _det_bytes(HD * 4, 20 + layer))
        _add_matrix(b, f"{p}.mlp.shared_expert.gate_proj", H, FF, 8, X.CB_MUL1, 30 + layer)
        _add_matrix(b, f"{p}.mlp.shared_expert.down_proj", FF, H, 8, X.CB_MUL1, 40 + layer)

        # 2-expert v8 mixed-rate layout (gate/up share gu_type; down independent)
        experts = []
        for e in range(NE):
            if e == 0:
                gu_k2, d_k2 = 6, 4          # gu K3 mul1, down K2 mul1
            else:
                gu_k2, d_k2 = 8, 3          # gu K4 mul1, down K1.5 mul1
            g = _expert_mat(H, FF, gu_k2, 50 + layer * 10 + e)
            u = _expert_mat(H, FF, gu_k2, 60 + layer * 10 + e)
            d = _expert_mat(FF, H, d_k2, 70 + layer * 10 + e)
            experts.append({
                "placement": 0,
                "gu_type": (X.CB_MUL1, gu_k2),
                "d_type": (X.CB_MUL1, d_k2),
                "gate_suh": g["suh"], "gate_svh": g["svh"],
                "gate_trellis_segments": [("bytes", g["trellis"])],
                "up_suh": u["suh"], "up_svh": u["svh"],
                "up_trellis_segments": [("bytes", u["trellis"])],
                "down_suh": d["suh"], "down_svh": d["svh"],
                "down_trellis_segments": [("bytes", d["trellis"])],
            })
        b.add_expert_layer_blob(layer, f"layers.{layer}.experts", H, FF, experts)

    b.add_aux_file("config.json", (json.dumps(cfg, indent=2, sort_keys=True) + "\n").encode())
    tok = {
        "version": "1.0",
        "model": {"type": "BPE", "vocab": {}, "merges": [], "ignore_merges": True},
        "added_tokens": [],
    }
    b.add_aux_file("tokenizer.json", json.dumps(tok, separators=(",", ":")).encode() + b"\n")
    b.add_aux_file("tokenizer_config.json",
                   json.dumps({"tokenizer_class": "TokenizersBackend"}).encode() + b"\n")

    b.write(out_path)

    # PackBuilder has no family field; declare it explicitly by rewriting the trailing manifest.
    raw = out_path.read_bytes()
    hdr = list(X.HEADER_STRUCT.unpack(raw[:X.HEADER_BYTES]))
    moff, mbytes = hdr[5], hdr[6]
    assert moff + mbytes == len(raw), "fixture manifest must be the trailing section"
    man = json.loads(raw[moff:moff + mbytes].decode("utf-8"))
    man["family"] = "qwen4exp"
    mb = json.dumps(man, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    out = bytearray(raw[:moff])
    out.extend(mb)
    hdr[6] = len(mb)
    hdr[10] = len(out)
    out[:X.HEADER_BYTES] = X.HEADER_STRUCT.pack(*hdr)
    out_path.write_bytes(bytes(out))
    return {"path": str(out_path), "config": cfg, "bytes": len(out)}


# ------------------------------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pack", help="canonical UHX3PACK file to validate as a QFN pack")
    ap.add_argument("--json", nargs="?", const="-", default=None,
                    help="write the summary JSON to stdout ('-') or a file")
    ap.add_argument("--fixture-out", default="", metavar="FILE",
                    help="write a deterministic synthetic QFN-shaped fixture to FILE and exit")
    ap.add_argument("--nested-text-config", action="store_true",
                    help="with --fixture-out: emit config with nested text_config")
    a = ap.parse_args(argv)
    if a.fixture_out:
        r = make_qfn_fixture(a.fixture_out, nested_text_config=a.nested_text_config)
        print(f"wrote synthetic QFN-shaped EXL3 fixture (no weights): {r['path']} ({r['bytes']} bytes)")
        return 0
    try:
        summary = validate_qfn_pack(a.pack)
    except X.PackError as e:
        print(f"QFN PACK INVALID: {e}", file=sys.stderr)
        return 1
    if a.json is not None:
        text = json.dumps(summary, indent=2, sort_keys=True) + "\n"
        if a.json == "-":
            sys.stdout.write(text)
        else:
            pathlib.Path(a.json).write_text(text)
    else:
        print(
            "QFN pack OK (structural validation only; no real QFN weight validation): "
            f"{summary['path']} family={summary['family']} "
            f"hidden={summary['hidden_size']} layers={summary['num_hidden_layers']} "
            f"experts={summary['num_experts']} moe_ff={summary['moe_intermediate_size']} "
            f"matrices={summary['matrices']} dense={summary['dense']} "
            f"token_embeddings={summary['token_embeddings']} "
            f"ngram_tables={summary['ngram_tables']} "
            f"expert_layers={summary['expert_layers']} aux_files={summary['aux_files']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
