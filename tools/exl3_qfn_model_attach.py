#!/usr/bin/env python3
"""Synthetic QFN/qwen4exp canonical pack expert+mixed model-attach parity harness (card a2b5a8).

NO real QFN weights, NO downloads.  Builds a deterministic synthetic QFN-shaped canonical UHX3PACK v1 fixture
(qwen4exp config geometry: H=256, L=2, nh=4, nkv=2, hd=64, V=128, FF=128, NE=2; layer 0 linear_attention + layer 1
full_attention; EXL3 dense shared-expert gate/up/down on both layers + layer 1 attention q/k/v/o = 10 matrices;
canonical expert_layouts v8 on both layers with mixed-rate all-even bitrates: layer0 expert1 gate/up K=4 / down
K=3 vs expert0 gate/up K=2 / down K=2), drives it through the merged QFN model-attach seam
(`load_qfn_model_attach` -> dense loader host + scheduled blobs + canonical expert_layouts expert host), and
checks independent numpy parity:
  dense : dequant max_rel <= 1e-3, GEMM max_rel <= 2e-2, dequant-once, repeat bitwise, scheduled blob used;
  expert: gu16/down16 dequant max_rel <= 1e-3, down_acc chain GEMM max_rel <= 2e-2, dequant-once, repeat
          bitwise, scheduled path bitwise exact;
  mixed-family peer/profile refusal fail-closed, named negctls rc1, switches 852/docs PASS.

Phases:
  fixture    : write the deterministic synthetic QFN attach fixture pack
  select     : validate QFN structural pack + emit the deterministic dense subset manifest JSON
  parity     : select + run the host probe + independent numpy dense/expert parity; writes parity receipt
  gate       : validate a previously written aggregate gate receipt (frozen schema, fail-closed, falsy-zero safe)
  prevalidate: internal prep checks used by the node2 driver (fixture determinism + receipt round-trip + gates)
  dry-run    : plan/thresholds/PREREG baseline hashes; also builds fixture twice + checks determinism/selection
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import time

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import exl3_pack as X  # noqa: E402
import exl3_qfn_validate as Q  # noqa: E402

EXPECTED_GATE = "exl3-qfn-model-attach"
PREREG = ROOT / "docs" / "EXL3_QFN_MODEL_ATTACH_PREREG.md"
DEQUANT_REL_TOL = 1e-3
GEMM_REL_TOL = 2e-2
EXPECTED_DENSE_MATRICES = 10
EXPECTED_LAYERS = [0, 1]
EXPECTED_EXPERT_ROWS = 2
EXPECTED_STAGED = 10
EXPECTED_DEVICE_DEQUANT_CALLS = 8
EXPECTED_DEVICE_GEMM_CALLS = 8
PSI_ABORT = 5.0
MEM_ABORT_GIB = 2.0
VALIDATOR_VERSION = "exl3-qfn-model-attach-prevalidate-v1"

FIXED_SUBSET = [
    (0, "mlp_gate", "model.layers.0.mlp.shared_expert.gate_proj"),
    (0, "mlp_up", "model.layers.0.mlp.shared_expert.up_proj"),
    (0, "mlp_down", "model.layers.0.mlp.shared_expert.down_proj"),
    (1, "attn_q", "model.layers.1.self_attn.q_proj"),
    (1, "attn_k", "model.layers.1.self_attn.k_proj"),
    (1, "attn_v", "model.layers.1.self_attn.v_proj"),
    (1, "attn_o", "model.layers.1.self_attn.o_proj"),
    (1, "mlp_gate", "model.layers.1.mlp.shared_expert.gate_proj"),
    (1, "mlp_up", "model.layers.1.mlp.shared_expert.up_proj"),
    (1, "mlp_down", "model.layers.1.mlp.shared_expert.down_proj"),
]
EXPERT_TARGETS = [(0, 1), (1, 1)]

RUNTIME_NEGCTLS = [
    "missing_pack", "truncated_pack", "malformed_config_json", "non_qwen4exp_config",
    "missing_config_key", "layer_types_invalid", "invalid_geometry_non128", "missing_tokenizer",
    "missing_expert_layout", "partial_expert_layout", "bad_expert_layout", "mixed_layout",
    "short_scheduled_blob", "missing_descriptor", "mixed_peer_profile_peer",
    "mixed_peer_profile_uniform_cache", "scheduled_bounds_cap",
]
PLANTED_NEGCTLS = [
    "STRATA_NEGCTL_EXL3_QFN_ATTACH_ALLOW_NON_QFN",
    "STRATA_NEGCTL_EXL3_QFN_ATTACH_SKIP_LAYER_TYPES",
    "STRATA_NEGCTL_EXL3_QFN_ATTACH_SKIP_SCHEDULED",
    "STRATA_NEGCTL_EXL3_QFN_ATTACH_SKIP_EXPERT_HOST",
    "STRATA_NEGCTL_EXL3_QFN_ATTACH_ALLOW_MIXED_PEER",
    "STRATA_NEGCTL_EXL3_QFN_ATTACH_SKIP_EXPERT_LAYOUT_REQUIRE",
    "STRATA_NEGCTL_EXL3_QFN_ATTACH_IGNORE_SCHEDULED_CAP",
]
PROBE_NEGCTLS = ["short_scheduled_blob_dense", "short_scheduled_blob_expert", "missing_expert_target"]
DEVICE_NEGCTLS = [
    "short_device_scheduled_blob", "wrong_role_device_scheduled_blob",
    "short_scheduled_dispatch", "missing_dense_binding",
]
EXPECTED_BINARIES = (
    ["exl3_qfn_model_attach_test", "exl3_qfn_model_attach_probe", "exl3_qfn_model_attach_device_probe"]
    + [f"neg_{m}" for m in PLANTED_NEGCTLS]
)
BASELINE_FILES = [
    "include/strata/prefill/exl3_qfn_model_attach.hpp",
    "src/prefill/exl3_qfn_model_attach.cpp",
    "include/strata/prefill/prefill.hpp",
    "src/prefill/prefill.cpp",
    "tests/prefill/exl3_qfn_model_attach_test.cpp",
    "tools/exl3_qfn_model_attach_probe.cpp",
    "tools/exl3_qfn_model_attach_device_probe.cu",
    "tools/exl3_qfn_model_attach.py",
    "tools/exl3_qfn_model_attach_prereg.py",
    "tools/exl3_qfn_model_attach_prevalidate.py",
    "tools/exl3_qfn_model_attach_phase.py",
    "tools/test_exl3_qfn_model_attach.py",
    "CMakeLists.txt",
]
THRESHOLDS = {
    "dequant_max_rel": DEQUANT_REL_TOL,
    "gemm_max_rel": GEMM_REL_TOL,
    "expected_dense_matrices": EXPECTED_DENSE_MATRICES,
    "expected_expert_rows": EXPECTED_EXPERT_ROWS,
    "expected_scheduled_staged": EXPECTED_STAGED,
    "device_dequant_calls": EXPECTED_DEVICE_DEQUANT_CALLS,
    "device_gemm_calls": EXPECTED_DEVICE_GEMM_CALLS,
    "dequant_once": True,
    "repeat_bitwise": True,
    "negctls_all_refused": True,
    "mixed_family_peer_profile_refused": True,
    "switches_registered": 852,
    "switches_ceiling": 852,
    "new_env_switches_allowed": 0,
    "psi_mem_avg10_max": PSI_ABORT,
    "mem_available_min_gib": MEM_ABORT_GIB,
}


def now_z() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _hex64(v) -> bool:
    return isinstance(v, str) and len(v) == 64 and all(c in "0123456789abcdef" for c in v)


def _num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def _int_pos(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and v > 0


def max_rel(a, b) -> float:
    import numpy as np
    if a.size == 0:
        return 0.0
    num = float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64))))
    den = float(np.max(np.abs(b.astype(np.float64))))
    return num / max(den, 1e-12)


def parse_prereg_frozen_hashes(path: pathlib.Path) -> dict:
    if not path.is_file():
        return {}
    out = {}
    for line in path.read_text().splitlines():
        m = re.match(r"^\|\s*`([^`]+)`\s*\|\s*`([0-9a-f]{64})`\s*\|", line)
        if m:
            out[m.group(1)] = m.group(2)
    return out


def validate_baseline_hashes(prereg_map: dict, actual: dict):
    errs = []
    for rel in BASELINE_FILES:
        want = prereg_map.get(rel)
        got = actual.get(rel)
        if want is None:
            errs.append(f"PREREG missing frozen row for {rel}")
        elif got is None:
            errs.append(f"missing file {rel}")
        elif want != got:
            errs.append(f"sha mismatch {rel}: prereg={want} actual={got}")
    return (not errs), errs


# ------------------------------------------------------------------------------------------------
# deterministic synthetic QFN-shaped canonical pack fixture (no real weights, no downloads)
def _det_bytes(n: int, salt: int) -> bytes:
    import numpy as np
    arr = (np.arange(n, dtype=np.uint64) * 37 + np.uint64(salt * 101 + 11)) & np.uint64(0xFF)
    return arr.astype(np.uint8).tobytes()


def _det_fp16(n: int, salt: int) -> bytes:
    """Deterministic finite FP16 scale vectors (avoids NaN/Inf bits from raw byte patterns)."""
    import numpy as np
    vals = (((np.arange(n, dtype=np.int64) * 13 + salt * 7) % 23) + 1).astype(np.float64) * 0.03125
    return vals.astype("<f2").tobytes()


def _add_matrix(builder, name: str, k: int, n: int, k2: int, cb: int, salt: int) -> None:
    suh = _det_fp16(k, salt)
    svh = _det_fp16(n, salt + 1)
    total = X.matrix_blob_bytes(k, n, k2)
    trellis = _det_bytes(total - 2 * k - 2 * n, salt + 2)
    builder.add_matrix_blob(name, k, n, k2, cb, suh, svh, [("bytes", trellis)])


def _expert_mat(k: int, n: int, k2: int, salt: int) -> dict:
    total = X.matrix_blob_bytes(k, n, k2)
    return {
        "suh": _det_fp16(k, salt),
        "svh": _det_fp16(n, salt + 1),
        "trellis": _det_bytes(total - 2 * k - 2 * n, salt + 2),
    }


def _write_family_manifest(out_path: pathlib.Path) -> None:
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


def make_qfn_attach_fixture(out_path, nested_text_config: bool = False) -> dict:
    """Write deterministic synthetic QFN-shaped canonical UHX3PACK fixture with dense subset + canonical
    expert_layouts (mixed-rate all-even bitrates; no half-step; no real weights/downloads)."""
    out_path = pathlib.Path(out_path)
    cfg = Q.qfn_config(nested_text_config=nested_text_config)
    H, FF, V, HD, L, NE = 256, 128, 128, 64, 2, 2
    NH, KVH = 4, 2
    fcfg = cfg.get("text_config", cfg)
    assert fcfg["hidden_size"] == H and fcfg["num_hidden_layers"] == L
    assert fcfg["num_attention_heads"] == NH and fcfg["num_key_value_heads"] == KVH
    assert fcfg["head_dim"] == HD and fcfg["vocab_size"] == V
    assert fcfg["moe_intermediate_size"] == FF and fcfg["num_experts"] == NE

    b = X.PackBuilder()
    b.model_config = cfg

    # token embedding as EXL3 ring table (K=2, mul1)
    K = 2
    groups = (H + X.EMBED_GROUP_DIM - 1) // X.EMBED_GROUP_DIM
    row_words = groups * (1 + 16 * K)
    row_bytes = row_words * 2
    signs = _det_bytes(groups * X.EMBED_GROUP_DIM * 2, 3)
    b.add_token_embedding_blob(
        "model.embed_tokens", V, H, K, groups,
        [("bytes", _det_bytes(V * row_bytes, 4))], row_bytes, signs)

    # qwen4exp PLE n-gram table (K=2 mul1, 4 heads = (ngram_size-1)*heads_per_ngram)
    ng_rows, ng_dim, ng_K, ng_heads = 8, 160, 2, 4
    ng_rw = 1 + ng_dim * ng_K // 16
    ng_rb = ng_rw * 2
    b.add_ngram_table_blob(
        "model.ple_embedding.ngram_embedding", ng_rows, ng_dim, ng_K,
        [("bytes", _det_bytes(ng_rows * ng_rb, 5))], ng_rb,
        _det_bytes(ng_heads * ng_dim * 2, 6),
        [0, 2, 4, 6], [2, 2, 2, 2], [1, 1, 1], ng_heads,
        hash_obj={
            "format": "exl3_ngram_trellis", "version": 1, "codebook": "mul1",
            "codebook_scale": "heuristic", "rows": ng_rows, "shard_rows": ng_rows,
        })

    def add_dense(name: str, dtype: str, shape: list[int], salt: int) -> None:
        elems = 1
        for d in shape:
            elems *= d
        nbytes = elems * {"F16": 2, "BF16": 2, "F32": 4}[dtype]
        b.add_dense(name, dtype, shape, _det_bytes(nbytes, salt))

    add_dense("model.norm.weight", "F32", [H], 7)
    _add_matrix(b, "lm_head", H, V, 8, X.CB_MUL1, 8)   # K=4 mul1

    for layer in range(L):
        p = f"model.layers.{layer}"
        add_dense(f"{p}.mlp.gate.weight", "F32", [NE, H], 10 + layer)
        add_dense(f"{p}.mlp.shared_expert_gate.weight", "F32", [1, H], 12 + layer)
        _add_matrix(b, f"{p}.mlp.shared_expert.gate_proj", H, FF, 8, X.CB_MUL1, 30 + layer)
        _add_matrix(b, f"{p}.mlp.shared_expert.up_proj", H, FF, 8, X.CB_MUL1, 35 + layer)
        _add_matrix(b, f"{p}.mlp.shared_expert.down_proj", FF, H, 8, X.CB_MUL1, 40 + layer)

        if fcfg["layer_types"][layer] == "linear_attention":
            lkey = fcfg["linear_key_head_dim"]; lval = fcfg["linear_value_head_dim"]
            lnk = fcfg["linear_num_key_heads"]; lnv = fcfg["linear_num_value_heads"]
            key_dim = lkey * lnk
            value_dim = lval * lnv
            conv_dim = 2 * key_dim + value_dim
            ker = fcfg["linear_conv_kernel_dim"]
            add_dense(f"{p}.linear_attn.in_proj_qkv.weight", "BF16", [conv_dim, H], 100 + layer)
            add_dense(f"{p}.linear_attn.in_proj_z.weight", "BF16", [value_dim, H], 101 + layer)
            add_dense(f"{p}.linear_attn.in_proj_a.weight", "F32", [lnv, H], 102 + layer)
            add_dense(f"{p}.linear_attn.in_proj_b.weight", "F32", [lnv, H], 103 + layer)
            add_dense(f"{p}.linear_attn.conv1d.weight", "F32", [conv_dim, 1, ker], 104 + layer)
            add_dense(f"{p}.linear_attn.norm.weight", "F32", [lval], 105 + layer)
            add_dense(f"{p}.linear_attn.A_log", "F32", [lnv], 106 + layer)
            add_dense(f"{p}.linear_attn.dt_bias", "F32", [lnv], 107 + layer)
            add_dense(f"{p}.linear_attn.out_proj.weight", "BF16", [H, value_dim], 108 + layer)
        else:
            _add_matrix(b, f"{p}.self_attn.q_proj", H, NH * HD, 8, X.CB_MUL1, 110 + layer)
            _add_matrix(b, f"{p}.self_attn.k_proj", H, KVH * HD, 8, X.CB_MUL1, 111 + layer)
            _add_matrix(b, f"{p}.self_attn.v_proj", H, KVH * HD, 8, X.CB_MUL1, 112 + layer)
            _add_matrix(b, f"{p}.self_attn.o_proj", NH * HD, H, 8, X.CB_MUL1, 113 + layer)
            add_dense(f"{p}.self_attn.q_norm.weight", "F32", [HD], 114 + layer)
            add_dense(f"{p}.self_attn.k_norm.weight", "F32", [HD], 115 + layer)
            idx_n = fcfg["indexer_n_heads"]; idx_d = fcfg["indexer_head_dim"]
            add_dense(f"{p}.self_attn.indexer.index_qk_proj.weight", "BF16",
                      [(idx_n + 1) * idx_d, H], 116 + layer)
            add_dense(f"{p}.self_attn.indexer.q_layernorm.weight", "F32", [idx_d], 117 + layer)
            add_dense(f"{p}.self_attn.indexer.k_layernorm.weight", "F32", [idx_d], 118 + layer)

        experts = []
        for e in range(NE):
            if e == 0:
                gu_k2, d_k2 = 4, 4      # gate/up K2 mul1, down K2 mul1
            else:
                gu_k2, d_k2 = 8, 6      # gate/up K4 mul1, down K3 mul1 (mixed-rate all-even, non-half-step)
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
    _write_family_manifest(out_path)
    raw = out_path.read_bytes()
    return {"path": str(out_path), "config": cfg, "bytes": len(raw), "sha256": sha256_bytes(raw),
            "nested_text_config": bool(nested_text_config)}


# ------------------------------------------------------------------------------------------------
def qfn_geometry(cfg: dict) -> dict:
    fcfg = cfg.get("text_config", cfg)
    if not isinstance(fcfg, dict):
        raise X.PackError("QFN config text_config must be an object")
    H = int(fcfg.get("hidden_size") or 0)
    nh = int(fcfg.get("num_attention_heads") or 0)
    nkv = int(fcfg.get("num_key_value_heads") or nh)
    hd = int(fcfg.get("head_dim") or (H // nh if nh else 0))
    FF = int(fcfg.get("moe_intermediate_size") or fcfg.get("intermediate_size") or 0)
    L = int(fcfg.get("num_hidden_layers") or 0)
    NE = int(fcfg.get("num_experts") or 0)
    if any(v <= 0 for v in (H, nh, nkv, hd, FF, L, NE)):
        raise X.PackError(f"invalid QFN geometry from pack config: H={H} nh={nh} nkv={nkv} hd={hd} f={FF} L={L} NE={NE}")
    return {"model_type": fcfg.get("model_type", cfg.get("model_type")), "n_embd": H,
            "q_dim": nh * hd, "kv_dim": nkv * hd, "n_ff": FF, "num_hidden_layers": L,
            "num_attention_heads": nh, "num_key_value_heads": nkv, "head_dim": hd,
            "num_experts": NE}


def select_subset(pack_path) -> dict:
    pack_path = pathlib.Path(pack_path)
    if not pack_path.is_file():
        raise X.PackError(f"canonical pack not found: {pack_path}")
    qsum = Q.validate_qfn_pack(pack_path)
    pf = X.PackFile(pack_path, validate=True)
    cfg = getattr(pf, "model_config", None)
    if not isinstance(cfg, dict):
        raise X.PackError("QFN pack has no manifest model_config")
    geom = qfn_geometry(cfg)
    if geom["model_type"] != "qwen4exp":
        raise X.PackError(f"pack model_type is not qwen4exp: {geom['model_type']!r}")
    if geom["num_hidden_layers"] != 2 or geom["n_embd"] != 256 or geom["q_dim"] != 256 or \
            geom["kv_dim"] != 128 or geom["n_ff"] != 128 or geom["num_experts"] != 2:
        raise X.PackError(f"unexpected synthetic QFN geometry: {geom}")
    selected = []
    for layer, role, name in FIXED_SUBSET:
        m = pf.matrices.get(name)
        if m is None:
            raise X.PackError(f"fixed subset matrix missing from pack matrices: {name}")
        if m["cb"] != 2 or m["k2"] % 2 != 0 or m["k2"] < 2:
            raise X.PackError(f"fixed subset matrix {name} not integer-K mul1 (cb={m['cb']} k2={m['k2']})")
        exp = {
            "attn_q": (geom["n_embd"], geom["q_dim"]),
            "attn_k": (geom["n_embd"], geom["kv_dim"]),
            "attn_v": (geom["n_embd"], geom["kv_dim"]),
            "attn_o": (geom["q_dim"], geom["n_embd"]),
            "mlp_gate": (geom["n_embd"], geom["n_ff"]),
            "mlp_up": (geom["n_embd"], geom["n_ff"]),
            "mlp_down": (geom["n_ff"], geom["n_embd"]),
        }[role]
        if (m["k"], m["n"]) != exp:
            raise X.PackError(f"fixed subset matrix {name} dims {m['k']}x{m['n']} != {exp[0]}x{exp[1]}")
        selected.append({
            "layer": layer, "role": role, "name": name,
            "k": m["k"], "n": m["n"], "K": m["k2"] // 2, "k2": m["k2"], "cb": m["cb"],
            "blob_offset": m["blob_offset"], "blob_bytes": m["blob_bytes"],
            "elems": m["k"] * m["n"],
        })
    if len(selected) != EXPECTED_DENSE_MATRICES:
        raise X.PackError(f"selected {len(selected)} matrices != frozen {EXPECTED_DENSE_MATRICES}")
    if sorted({m["layer"] for m in selected}) != EXPECTED_LAYERS:
        raise X.PackError("selected layers differ from frozen [0, 1]")
    elayers = sorted((l["layer"], l["n_experts"], l["n_embd"], l["n_ff"]) for l in pf.expert_layouts)
    if elayers != [(0, 2, 256, 128), (1, 2, 256, 128)]:
        raise X.PackError(f"canonical expert_layouts surface mismatch: {elayers}")
    expert_targets = []
    for layer, expert in EXPERT_TARGETS:
        lay = next(l for l in pf.expert_layouts if l["layer"] == layer)
        rec = lay["records"][expert]
        gcb, gk2 = X.parse_exl3_type_id(rec["gu_type"])
        dcb, dk2 = X.parse_exl3_type_id(rec["d_type"])
        if gcb != 2 or dcb != 2 or gk2 % 2 or dk2 % 2:
            raise X.PackError(f"expert target ({layer},{expert}) not integer-K mul1 (gu={gk2} d={dk2})")
        expert_targets.append({"layer": layer, "expert": expert, "blob_offset": rec["offset"],
                               "blob_bytes": rec["blob_bytes"], "gu_k2": gk2, "d_k2": dk2})
    if len(expert_targets) != EXPECTED_EXPERT_ROWS:
        raise X.PackError("expert target count mismatch")
    return {
        "gate": EXPECTED_GATE, "pack": str(pack_path), "pack_bytes": pack_path.stat().st_size,
        "pack_sha256": sha256_file(pack_path), "utc": now_z(),
        "family": qsum["family"], "qfn_validation": "structural-only",
        "model_config": {"model_type": geom["model_type"], "n_embd": geom["n_embd"],
                         "q_dim": geom["q_dim"], "kv_dim": geom["kv_dim"], "n_ff": geom["n_ff"],
                         "num_hidden_layers": geom["num_hidden_layers"],
                         "num_experts": geom["num_experts"]},
        "selected_layers": EXPECTED_LAYERS, "matrices": selected,
        "selected_n": len(selected), "selected_elems": sum(m["elems"] for m in selected),
        "expert_layouts_present": len(pf.expert_layouts),
        "expert_targets": expert_targets,
    }


def write_manifest(subset: dict, path: pathlib.Path) -> None:
    lines = ["# layer role name k n K cb blob_offset blob_bytes"]
    for m in subset["matrices"]:
        lines.append(f"{m['layer']} {m['role']} {m['name']} {m['k']} {m['n']} {m['K']} {m['cb']} "
                     f"{m['blob_offset']} {m['blob_bytes']}")
    path.write_text("\n".join(lines) + "\n")


# ------------------------------------------------------------------------------------------------
# frozen aggregate gate receipt validator (fail-closed, falsy-zero safe)
def validate_gate_receipt_obj(rec, check_prereg: bool = False) -> tuple[bool, str]:
    errs = []

    def req(cond, msg):
        if not cond:
            errs.append(msg)

    def rel_ok(v, tol):
        return _num(v) and 0.0 <= float(v) <= tol

    req(isinstance(rec, dict), "receipt must be a JSON object")
    if not isinstance(rec, dict):
        return False, "receipt must be a JSON object"
    req(rec.get("ok") is True, "ok must be true")
    req(rec.get("gate") == EXPECTED_GATE, f"gate must be {EXPECTED_GATE}")
    req(_hex64(rec.get("pack_sha256")), "pack_sha256 missing/invalid")
    fx = rec.get("fixture")
    if not isinstance(fx, dict):
        errs.append("fixture block missing")
    else:
        req(_hex64(fx.get("sha256")), "fixture.sha256 invalid")
        req(isinstance(fx.get("bytes"), int) and not isinstance(fx.get("bytes"), bool) and fx["bytes"] > 0,
            "fixture.bytes invalid")
        req(fx.get("deterministic") is True, "fixture.deterministic must be true")
        req(fx.get("family") == "qwen4exp", "fixture.family must be qwen4exp")
        req(fx.get("no_real_weights") is True, "fixture.no_real_weights must be true")
    mc = rec.get("model_config")
    if not isinstance(mc, dict):
        errs.append("model_config missing")
    else:
        req(mc.get("model_type") == "qwen4exp", "model_config.model_type must be qwen4exp")
        req(mc.get("n_embd") == 256 and mc.get("q_dim") == 256 and mc.get("kv_dim") == 128 and
            mc.get("n_ff") == 128 and mc.get("num_hidden_layers") == 2 and mc.get("num_experts") == 2,
            "model_config geometry mismatch")
        req(mc.get("selected_layers") == EXPECTED_LAYERS, "model_config.selected_layers mismatch")
        req(mc.get("selected_matrices") == EXPECTED_DENSE_MATRICES, "model_config.selected_matrices mismatch")

    hp = rec.get("host_parity")
    if not isinstance(hp, dict):
        errs.append("host_parity missing")
    else:
        req(hp.get("ok") is True, "host_parity.ok must be true")
        req(rel_ok(hp.get("dequant_max_rel"), DEQUANT_REL_TOL),
            f"host_parity.dequant_max_rel {hp.get('dequant_max_rel')} > {DEQUANT_REL_TOL}")
        req(rel_ok(hp.get("gemm_max_rel"), GEMM_REL_TOL),
            f"host_parity.gemm_max_rel {hp.get('gemm_max_rel')} > {GEMM_REL_TOL}")
        req(hp.get("dequant_once") is True, "host_parity.dequant_once must be true")
        req(hp.get("repeat_bitwise") is True, "host_parity.repeat_bitwise must be true")
        req(hp.get("matrices") == EXPECTED_DENSE_MATRICES, "host_parity.matrices must equal 10")
        req(_int_pos(hp.get("chunks")), "host_parity.chunks must be >= 1")
        req(isinstance(hp.get("chunks"), int) and hp.get("dequant_calls") ==
            EXPECTED_DENSE_MATRICES * hp["chunks"], "host_parity.dequant_calls must be matrices*chunks")
        req(isinstance(hp.get("chunks"), int) and hp.get("gemm_calls") ==
            EXPECTED_DENSE_MATRICES * hp["chunks"], "host_parity.gemm_calls must be matrices*chunks")

    ep = rec.get("expert_parity")
    if not isinstance(ep, dict):
        errs.append("expert_parity missing")
    else:
        req(ep.get("ok") is True, "expert_parity.ok must be true")
        req(rel_ok(ep.get("dequant_max_rel"), DEQUANT_REL_TOL),
            f"expert_parity.dequant_max_rel {ep.get('dequant_max_rel')} > {DEQUANT_REL_TOL}")
        req(rel_ok(ep.get("gemm_max_rel"), GEMM_REL_TOL),
            f"expert_parity.gemm_max_rel {ep.get('gemm_max_rel')} > {GEMM_REL_TOL}")
        req(ep.get("dequant_once") is True, "expert_parity.dequant_once must be true")
        req(ep.get("repeat_bitwise") is True, "expert_parity.repeat_bitwise must be true")
        req(ep.get("layers") == 2, "expert_parity.layers must equal 2")
        req(ep.get("experts") == EXPECTED_EXPERT_ROWS, "expert_parity.experts must equal 2")
        req(ep.get("dequant_calls") == EXPECTED_EXPERT_ROWS, "expert_parity.dequant_calls must equal 2")
        req(ep.get("gemm_calls") == 2 * EXPECTED_EXPERT_ROWS, "expert_parity.gemm_calls must equal 4")

    dt = rec.get("device_tiny")
    if not isinstance(dt, dict):
        errs.append("device_tiny missing")
    else:
        req(dt.get("ok") is True, "device_tiny.ok must be true")
        req(rel_ok(dt.get("dequant_max_rel"), DEQUANT_REL_TOL),
            f"device_tiny.dequant_max_rel {dt.get('dequant_max_rel')} > {DEQUANT_REL_TOL}")
        req(rel_ok(dt.get("gemm_max_rel"), GEMM_REL_TOL),
            f"device_tiny.gemm_max_rel {dt.get('gemm_max_rel')} > {GEMM_REL_TOL}")
        req(dt.get("dequant_once") is True, "device_tiny.dequant_once must be true")
        req(dt.get("repeat_bitwise") is True, "device_tiny.repeat_bitwise must be true")
        req(isinstance(dt.get("matrices"), int) and not isinstance(dt.get("matrices"), bool) and
            dt.get("matrices", 0) >= 4, "device_tiny.matrices must be >= 4")
        req(dt.get("experts") == 1, "device_tiny.experts must equal 1")
        req(dt.get("dequant_calls") == EXPECTED_DEVICE_DEQUANT_CALLS,
            f"device_tiny.dequant_calls must equal {EXPECTED_DEVICE_DEQUANT_CALLS}")
        req(dt.get("gemm_calls") == EXPECTED_DEVICE_GEMM_CALLS,
            f"device_tiny.gemm_calls must equal {EXPECTED_DEVICE_GEMM_CALLS}")
        nc = dt.get("negctls")
        if not isinstance(nc, dict):
            errs.append("device_tiny.negctls missing")
        else:
            req(nc.get("ok") is True, "device_tiny.negctls.ok must be true")
            cases = nc.get("cases")
            req(isinstance(cases, list) and len(cases) == len(DEVICE_NEGCTLS) and
                all(isinstance(x, dict) and x.get("ok") is True and x.get("name") in DEVICE_NEGCTLS
                    for x in cases), "device_tiny.negctls cases invalid")
            req(isinstance(cases, list) and {x.get("name") for x in cases if isinstance(x, dict)} ==
                set(DEVICE_NEGCTLS), "device_tiny.negctls names incomplete")

    mg = rec.get("mixed_family_guards")
    if not isinstance(mg, dict):
        errs.append("mixed_family_guards missing")
    else:
        req(mg.get("ok") is True, "mixed_family_guards.ok must be true")
        req(mg.get("peer_mode_refused") is True, "mixed_family_guards.peer_mode_refused must be true")
        req(mg.get("uniform_cache_refused") is True, "mixed_family_guards.uniform_cache_refused must be true")
        req(mg.get("sized_cache_allowed") is True, "mixed_family_guards.sized_cache_allowed must be true")
        req(mg.get("uniform_pack_peer_allowed") is True,
            "mixed_family_guards.uniform_pack_peer_allowed must be true")
        req(mg.get("uniform_pack_uniform_cache_allowed") is True,
            "mixed_family_guards.uniform_pack_uniform_cache_allowed must be true")
        req(isinstance(mg.get("mixed_family_layers"), int) and not isinstance(mg.get("mixed_family_layers"), bool)
            and mg.get("mixed_family_layers", 0) >= 1, "mixed_family_guards.mixed_family_layers must be >= 1")
        req(isinstance(mg.get("non_uniform_expert_layers"), int) and
            not isinstance(mg.get("non_uniform_expert_layers"), bool) and
            mg.get("non_uniform_expert_layers", 0) >= 1, "mixed_family_guards.non_uniform_expert_layers >= 1")
        sb = mg.get("scheduled_bounds")
        if not isinstance(sb, dict):
            errs.append("mixed_family_guards.scheduled_bounds missing")
        else:
            req(sb.get("ok") is True, "scheduled_bounds.ok must be true")
            req(_int_pos(sb.get("max_matrices")), "scheduled_bounds.max_matrices invalid")
            req(_int_pos(sb.get("max_bytes")), "scheduled_bounds.max_bytes invalid")
            req(isinstance(sb.get("staged_matrices"), int) and not isinstance(sb.get("staged_matrices"), bool) and
                0 < sb.get("staged_matrices", 0) <= sb.get("max_matrices", 0),
                "scheduled_bounds.staged_matrices out of cap")
            req(isinstance(sb.get("staged_bytes"), int) and not isinstance(sb.get("staged_bytes"), bool) and
                0 < sb.get("staged_bytes", 0) <= sb.get("max_bytes", 0),
                "scheduled_bounds.staged_bytes out of cap")
            req(sb.get("cap_stop_deterministic") is True, "scheduled_bounds.cap_stop_deterministic must be true")
            req(sb.get("oversize_refused") is True, "scheduled_bounds.oversize_refused must be true")
            req(sb.get("short_blob_refused") is True, "scheduled_bounds.short_blob_refused must be true")

    probe = rec.get("probe")
    if not isinstance(probe, dict):
        errs.append("probe missing")
    else:
        req(probe.get("ok") is True, "probe.ok must be true")
        req(probe.get("rc") == 0, "probe.rc must be 0")
        req(_int_pos(probe.get("checks")), "probe.checks must be > 0")
        req(probe.get("failed") == 0, "probe.failed must be 0")
        req(probe.get("scheduled_staged") == EXPECTED_STAGED, "probe.scheduled_staged must equal 10")
        req(_num(probe.get("setup_s")) and float(probe.get("setup_s")) > 0.0, "probe.setup_s must be > 0")
        req(isinstance(probe.get("threads"), int) and not isinstance(probe.get("threads"), bool) and
            probe.get("threads", 0) >= 1, "probe.threads must be >= 1")
        nc = probe.get("negctls")
        if not isinstance(nc, dict):
            errs.append("probe.negctls missing")
        else:
            req(nc.get("ok") is True, "probe.negctls.ok must be true")
            cases = nc.get("cases")
            req(isinstance(cases, list) and len(cases) == len(PROBE_NEGCTLS) and
                all(isinstance(x, dict) and x.get("ok") is True and x.get("name") in PROBE_NEGCTLS
                    for x in cases), "probe.negctls cases invalid")
            req(isinstance(cases, list) and {x.get("name") for x in cases if isinstance(x, dict)} ==
                set(PROBE_NEGCTLS), "probe.negctls names incomplete")

    rows = rec.get("dense_rows")
    req(isinstance(rows, list) and len(rows) == EXPECTED_DENSE_MATRICES, "dense_rows must contain 10 rows")
    if isinstance(rows, list):
        names = []
        tot_dq = tot_gm = 0
        for r in rows:
            if not isinstance(r, dict):
                errs.append("dense row must be object")
                continue
            names.append(r.get("name"))
            req(isinstance(r.get("layer"), int) and not isinstance(r.get("layer"), bool) and
                r.get("layer") in EXPECTED_LAYERS, f"dense row layer invalid: {r.get('name')}")
            req(r.get("role") in {x[1] for x in FIXED_SUBSET}, f"dense row role invalid: {r.get('name')}")
            req(_int_pos(r.get("k")) and _int_pos(r.get("n")) and _int_pos(r.get("K")) and
                _int_pos(r.get("cb")), f"dense row geometry invalid: {r.get('name')}")
            req(rel_ok(r.get("dequant_rel"), DEQUANT_REL_TOL), f"dense row dequant_rel refused: {r.get('name')}")
            req(rel_ok(r.get("gemm_rel"), GEMM_REL_TOL), f"dense row gemm_rel refused: {r.get('name')}")
            req(r.get("repeat_bitwise") is True, f"dense row repeat_bitwise false: {r.get('name')}")
            req(r.get("scheduled_used") is True, f"dense row scheduled_used false: {r.get('name')}")
            req(r.get("dequant_calls") == 1 and r.get("gemm_calls") == 1,
                f"dense row dequant-once failed: {r.get('name')}")
            req(r.get("ok") is True, f"dense row ok false: {r.get('name')}")
            if isinstance(r.get("dequant_calls"), int):
                tot_dq += r["dequant_calls"]
            if isinstance(r.get("gemm_calls"), int):
                tot_gm += r["gemm_calls"]
        req({r.get("name") for r in rows if isinstance(r, dict)} == {x[2] for x in FIXED_SUBSET},
            "dense row matrix names incomplete/unexpected")
        req(tot_dq == EXPECTED_DENSE_MATRICES, f"sum dense row dequant_calls {tot_dq} != 10")
        req(tot_gm == EXPECTED_DENSE_MATRICES, f"sum dense row gemm_calls {tot_gm} != 10")

    erows = rec.get("expert_rows")
    req(isinstance(erows, list) and len(erows) == EXPECTED_EXPERT_ROWS,
        "expert_rows must contain 2 rows")
    if isinstance(erows, list):
        tot_dq = tot_gm = 0
        pairs = set()
        for r in erows:
            if not isinstance(r, dict):
                errs.append("expert row must be object")
                continue
            pairs.add((r.get("layer"), r.get("expert")))
            req(rel_ok(r.get("dequant_rel"), DEQUANT_REL_TOL), f"expert row dequant_rel refused: {r.get('layer')}")
            req(rel_ok(r.get("gemm_rel"), GEMM_REL_TOL), f"expert row gemm_rel refused: {r.get('layer')}")
            req(r.get("repeat_bitwise") is True, f"expert row repeat_bitwise false: {r.get('layer')}")
            req(r.get("scheduled_path_bitwise") is True,
                f"expert row scheduled_path_bitwise false: {r.get('layer')}")
            req(r.get("dequant_calls") == 1 and r.get("gemm_calls") == 2,
                f"expert row dequant-once failed: {r.get('layer')}")
            req(r.get("ok") is True, f"expert row ok false: {r.get('layer')}")
            if isinstance(r.get("dequant_calls"), int):
                tot_dq += r["dequant_calls"]
            if isinstance(r.get("gemm_calls"), int):
                tot_gm += r["gemm_calls"]
        req(pairs == {(0, 1), (1, 1)}, "expert row (layer,expert) pairs incomplete/unexpected")
        req(tot_dq == EXPECTED_EXPERT_ROWS, f"sum expert row dequant_calls {tot_dq} != 2")
        req(tot_gm == 2 * EXPECTED_EXPERT_ROWS, f"sum expert row gemm_calls {tot_gm} != 4")

    req(isinstance(rec.get("non_exl3_bit_identical"), bool) and rec.get("non_exl3_bit_identical") is True,
        "non_exl3_bit_identical must be true")
    ps = rec.get("parallel_setup")
    if not isinstance(ps, dict):
        errs.append("parallel_setup missing")
    else:
        req(ps.get("ok") is True, "parallel_setup.ok must be true")
        req(_num(ps.get("setup_s")) and float(ps.get("setup_s")) > 0.0, "parallel_setup.setup_s must be > 0")
        req(isinstance(ps.get("threads"), int) and not isinstance(ps.get("threads"), bool) and
            ps.get("threads", 0) >= 1, "parallel_setup.threads must be >= 1")

    nc = rec.get("fail_closed_negctls")
    if not isinstance(nc, dict):
        errs.append("fail_closed_negctls missing")
    else:
        req(nc.get("ok") is True, "fail_closed_negctls.ok must be true")
        req(nc.get("all_rc1") is True, "fail_closed_negctls.all_rc1 must be true")
        rt = nc.get("runtime")
        pl = nc.get("planted")
        req(isinstance(rt, list) and len(rt) == len(RUNTIME_NEGCTLS), "runtime negctls count mismatch")
        req(isinstance(rt, list) and all(isinstance(x, dict) and x.get("ok") is True and
                                         x.get("name") in RUNTIME_NEGCTLS for x in rt),
            "runtime negctls not all ok/named")
        req(isinstance(rt, list) and {x.get("name") for x in rt if isinstance(x, dict)} ==
            set(RUNTIME_NEGCTLS), "runtime negctl names incomplete")
        req(isinstance(pl, list) and len(pl) == len(PLANTED_NEGCTLS), "planted negctls count mismatch")
        req(isinstance(pl, list) and all(isinstance(x, dict) and x.get("rc") == 1 and
                                         x.get("ok") is True and x.get("name") in PLANTED_NEGCTLS
                                         for x in pl), "planted negctls not all rc=1/named")
        req(isinstance(pl, list) and {x.get("name") for x in pl if isinstance(x, dict)} ==
            set(PLANTED_NEGCTLS), "planted negctl names incomplete")

    sw = rec.get("switches")
    req(isinstance(sw, dict) and sw.get("pass") is True and sw.get("registered") == 852 and
        sw.get("ceiling") == 852, "switches must be pass true/852/852")
    dc = rec.get("doc_citations")
    req(isinstance(dc, dict) and dc.get("pass") is True, "doc_citations.pass must be true")
    pv = rec.get("prevalidation")
    if not isinstance(pv, dict):
        errs.append("prevalidation missing")
    else:
        req(pv.get("ok") is True, "prevalidation.ok must be true")
        req(pv.get("admission_ready") is True, "prevalidation.admission_ready must be true")
        req(pv.get("compile_mode") == "full_compile", "prevalidation.compile_mode must be full_compile")
        req(_hex64(pv.get("script_sha256")), "prevalidation.script_sha256 invalid")
        req(pv.get("script_sha256") == sha256_file(HERE / "exl3_qfn_model_attach_prereg.py"),
            "prevalidation.script_sha256 != live prereg driver sha256")
        req(_hex64(pv.get("prereg_sha256")), "prevalidation.prereg_sha256 invalid")
        req(pv.get("prereg_sha256") == sha256_file(PREREG),
            "prevalidation.prereg_sha256 != live PREREG sha256")
        si = pv.get("source_identity")
        if not isinstance(si, dict):
            errs.append("prevalidation.source_identity missing")
        else:
            req(set(si.keys()) == set(BASELINE_FILES), "prevalidation.source_identity key set mismatch")
            for rel in BASELINE_FILES:
                req(si.get(rel) == (sha256_file(ROOT / rel) if (ROOT / rel).is_file() else None),
                    f"source_identity stale/missing: {rel}")
        bins = pv.get("binaries")
        if not isinstance(bins, dict):
            errs.append("prevalidation.binaries missing")
        else:
            req(set(bins.keys()) == set(EXPECTED_BINARIES), "prevalidation.binaries key set mismatch")
            for b in EXPECTED_BINARIES:
                req(_hex64(bins.get(b)), f"prevalidation.binaries hash invalid: {b}")
        hc = pv.get("hipcc_compile_only")
        if not isinstance(hc, dict):
            errs.append("prevalidation.hipcc_compile_only missing")
        else:
            req(hc.get("ok") is True, "hipcc_compile_only.ok must be true")
            req(hc.get("probe_sha256") == sha256_file(ROOT / "tools/exl3_qfn_model_attach_device_probe.cu"),
                "hipcc_compile_only.probe_sha256 != live .cu probe sha256")
            req(isinstance(hc.get("kit"), str) and bool(hc.get("kit")), "hipcc_compile_only.kit missing")
            req(hc.get("offload_arch") == "gfx1151", "hipcc_compile_only.offload_arch must be gfx1151")
            req(hc.get("mode") == "compile_only_fsyntax_only",
                "hipcc_compile_only.mode must be compile_only_fsyntax_only")
    gg = rec.get("gpu_gate_receipt")
    if not isinstance(gg, dict):
        errs.append("gpu_gate_receipt missing")
    else:
        req(gg.get("exit_code") == 0, "gpu_gate_receipt.exit_code must be 0")
        req(isinstance(gg.get("samples_n"), int) and not isinstance(gg.get("samples_n"), bool) and
            gg.get("samples_n", 0) >= 1, "gpu_gate_receipt.samples_n must be >= 1")
        req(_num(gg.get("psi_mem_avg10_max")) and 0.0 <= float(gg["psi_mem_avg10_max"]) <= PSI_ABORT,
            "gpu_gate_receipt.psi_mem_avg10_max invalid")
        req(_num(gg.get("mem_available_min_gib")) and float(gg["mem_available_min_gib"]) >= MEM_ABORT_GIB,
            "gpu_gate_receipt.mem_available_min_gib invalid")
    req(rec.get("outer_gpu_gate_receipt") == f"{EXPECTED_GATE}--driver-all.json",
        "outer_gpu_gate_receipt name mismatch")
    if check_prereg:
        pm = parse_prereg_frozen_hashes(PREREG)
        actual = {rel: (sha256_file(ROOT / rel) if (ROOT / rel).is_file() else None) for rel in BASELINE_FILES}
        ok, berrs = validate_baseline_hashes(pm, actual)
        req(ok, "; ".join(berrs))
    return (not errs), "; ".join(errs)


# ------------------------------------------------------------------------------------------------
def dry_run_plan(pack: pathlib.Path | None = None) -> dict:
    plan = {
        "gate": EXPECTED_GATE, "phase": "dry-run",
        "prereg": {"path": str(PREREG), "present": PREREG.is_file()},
        "thresholds": dict(THRESHOLDS),
        "expected_fixture": {"model_type": "qwen4exp", "n_embd": 256, "q_dim": 256, "kv_dim": 128,
                             "n_ff": 128, "num_hidden_layers": 2, "num_experts": 2,
                             "layer_types": ["linear_attention", "full_attention"]},
        "fixed_subset": [{"layer": l, "role": r, "name": n} for l, r, n in FIXED_SUBSET],
        "expert_targets": [{"layer": l, "expert": e} for l, e in EXPERT_TARGETS],
        "runtime_negctls": list(RUNTIME_NEGCTLS),
        "planted_negctls": list(PLANTED_NEGCTLS),
        "probe_negctls": list(PROBE_NEGCTLS),
        "device_negctls": list(DEVICE_NEGCTLS),
        "expected_binaries": list(EXPECTED_BINARIES),
        "baseline_files": list(BASELINE_FILES),
        "no_real_weights": True, "no_downloads": True,
        "commands": {
            "fixture": "python3 tools/exl3_qfn_model_attach.py --phase fixture --out <pack.exl3pack>",
            "select": "python3 tools/exl3_qfn_model_attach.py --phase select --pack <pack.exl3pack> --out <subset.json>",
            "parity": "python3 tools/exl3_qfn_model_attach.py --phase parity --pack <pack.exl3pack> "
                      "--probe <probe-bin> --workdir <work> --gate-out <gate-out>",
            "gate": "python3 tools/exl3_qfn_model_attach.py --phase gate --receipt <aggregate.json>",
            "gate_driver": "python3 tools/exl3_qfn_model_attach_prereg.py --window-ack <GO-id> --stage all "
                           "--gate-out <gate-out>",
        },
    }
    pm = parse_prereg_frozen_hashes(PREREG)
    actual = {rel: (sha256_file(ROOT / rel) if (ROOT / rel).is_file() else None) for rel in BASELINE_FILES}
    ok, berrs = validate_baseline_hashes(pm, actual) if pm else (False, ["PREREG missing/unparsed"])
    plan["prereg"]["frozen_hashes_ok"] = ok
    plan["prereg"]["frozen_hashes_errs"] = berrs
    if pack is not None and pack.is_file():
        try:
            sub = select_subset(pack)
            sub2 = select_subset(pack)
            plan["selection_probe"] = {
                "ok": sub["matrices"] == sub2["matrices"] and sub["pack_sha256"] == sub2["pack_sha256"] and
                      sub["selected_n"] == EXPECTED_DENSE_MATRICES and
                      len(sub["expert_targets"]) == EXPECTED_EXPERT_ROWS,
                "pack": str(pack), "pack_sha256": sub["pack_sha256"],
                "family": sub["family"], "selected_layers": sub["selected_layers"],
                "selected_n": sub["selected_n"],
                "matrices": [m["name"] for m in sub["matrices"]],
                "expert_targets": sub["expert_targets"],
            }
        except Exception as e:
            plan["selection_probe"] = {"ok": False, "error": str(e)}
    return plan


def phase_fixture(a) -> int:
    out = pathlib.Path(a.out or (pathlib.Path(a.workdir or ".") / "qfn_attach_fixture.exl3pack"))
    out.parent.mkdir(parents=True, exist_ok=True)
    info = make_qfn_attach_fixture(out, nested_text_config=a.nested_text_config)
    qsum = Q.validate_qfn_pack(out)
    rec = {"ok": True, "phase": "fixture", **{k: v for k, v in info.items() if k != "config"},
           "qfn_validation": qsum["validation"], "family": qsum["family"],
           "expert_layers": qsum["expert_layers"], "experts": qsum["experts"],
           "no_real_weights": True}
    if a.out:
        print(json.dumps(rec, sort_keys=True))
    return 0


def phase_select(a) -> int:
    rec = {"kind": "exl3_qfn_model_attach_select", "gate": EXPECTED_GATE, "ok": False, "utc": now_z()}
    try:
        pack = pathlib.Path(a.pack) if a.pack else None
        if pack is None:
            raise X.PackError("--pack required")
        sub = select_subset(pack)
        rec.update({"ok": True, **sub})
    except Exception as e:
        rec["error"] = str(e)
    if a.out:
        p = pathlib.Path(a.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(rec, indent=1, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps(rec, sort_keys=True))
    return 0 if rec["ok"] else 1


def _ref_matrix_from_blob(blob: bytes, k: int, n: int, k2: int, cb: int):
    import numpy as np
    import exl3_ref as R
    suh = np.frombuffer(blob[:2 * k], dtype="<f2")
    svh = np.frombuffer(blob[2 * k:2 * (k + n)], dtype="<f2")
    tr = np.frombuffer(blob[2 * (k + n):], dtype="<u2").reshape(k // 16, n // 16, 8 * k2)
    return R.weight(tr, suh, svh)   # [k,n] float64 independent numpy reference


def phase_parity(a) -> int:
    import numpy as np
    gate_out = pathlib.Path(a.gate_out or a.workdir or ".")
    gate_out.mkdir(parents=True, exist_ok=True)
    receipt_path = pathlib.Path(a.receipt) if a.receipt else gate_out / "exl3_qfn_model_attach_parity.json"
    rec = {"kind": "exl3_qfn_model_attach_parity", "gate": EXPECTED_GATE, "ok": False, "utc": now_z(),
           "dequant_rel_tol": DEQUANT_REL_TOL, "gemm_rel_tol": GEMM_REL_TOL}
    rc = 1
    try:
        pack = pathlib.Path(a.pack)
        subset = select_subset(pack)
        rec["subset"] = subset
        work = pathlib.Path(a.workdir or ".")
        work.mkdir(parents=True, exist_ok=True)
        manifest = work / "subset.tsv"
        write_manifest(subset, manifest)
        probe = pathlib.Path(a.probe)
        if not probe.is_file():
            raise X.PackError(f"qfn model-attach probe binary not found: {probe}")
        probe_receipt = gate_out / "exl3_qfn_model_attach_probe.json"
        cmd = [str(probe), "--pack", str(pack), "--manifest", str(manifest), "--workdir", str(work),
               "--receipt", str(probe_receipt), "--rows", str(a.rows)]
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        (gate_out / "exl3_qfn_model_attach_probe.log").write_text((p.stdout or "") + (p.stderr or ""))
        prec = json.loads(probe_receipt.read_text()) if probe_receipt.is_file() else {}
        probe_block = {
            "rc": p.returncode, "ok": prec.get("ok") is True, "checks": prec.get("checks"),
            "failed": prec.get("failed"), "error": prec.get("error", ""),
            "scheduled_staged": prec.get("scheduled_staged"),
            "setup_s": prec.get("setup_s"), "threads": prec.get("threads"),
            "negctls": prec.get("negctls"),
        }
        rec["probe"] = probe_block
        if p.returncode != 0 or prec.get("ok") is not True or prec.get("failed") != 0 or \
                prec.get("scheduled_staged") != EXPECTED_STAGED or \
                not (prec.get("negctls") or {}).get("ok") or \
                not isinstance(prec.get("setup_s"), (int, float)) or prec.get("setup_s", 0) <= 0 or \
                not isinstance(prec.get("threads"), int) or prec.get("threads", 0) < 1:
            raise X.PackError(f"qfn model-attach probe failed rc={p.returncode}: "
                              f"{prec.get('error', '') or probe_block}")
        pf = X.PackFile(pack, validate=True)
        # ---- dense rows parity vs independent numpy reference ----
        prow = {r["name"]: r for r in prec.get("dense_rows", [])}
        rows_out = []
        worst_deq = 0.0
        worst_gemm = 0.0
        tot_dq = tot_gm = 0
        for m in subset["matrices"]:
            name = m["name"]
            pr = prow.get(name)
            if not pr:
                raise X.PackError(f"probe receipt missing dense row for {name}")
            if pr.get("dequant_calls") != 1 or pr.get("gemm_calls") != 1 or \
                    pr.get("repeat_bitwise") is not True:
                raise X.PackError(f"probe dense dequant-once/repeat check failed for {name}: {pr}")
            blob = pf.read_matrix_blob(name)
            k, n, k2 = m["k"], m["n"], m["k2"]
            ref = _ref_matrix_from_blob(blob, k, n, k2, m["cb"])   # [k,n]
            w16 = np.frombuffer(pathlib.Path(pr["w16_file"]).read_bytes(),
                                dtype="<f2").astype(np.float64).reshape(n, k).T
            deq = max_rel(w16, ref)
            x16 = np.frombuffer(pathlib.Path(pr["x_file"]).read_bytes(), dtype="<f2").reshape(a.rows, k)
            yref = x16.astype(np.float64) @ ref
            y = np.frombuffer(pathlib.Path(pr["y_file"]).read_bytes(), dtype="<f4").reshape(a.rows, n)
            gemm = max_rel(y, yref)
            worst_deq = max(worst_deq, deq)
            worst_gemm = max(worst_gemm, gemm)
            tot_dq += int(pr["dequant_calls"])
            tot_gm += int(pr["gemm_calls"])
            ok_row = deq <= DEQUANT_REL_TOL and gemm <= GEMM_REL_TOL
            rows_out.append({"name": name, "layer": m["layer"], "role": m["role"], "k": k, "n": n,
                             "K": m["K"], "cb": m["cb"], "rows": a.rows,
                             "dequant_rel": deq, "gemm_rel": gemm,
                             "repeat_bitwise": True, "dequant_calls": 1, "gemm_calls": 1,
                             "scheduled_used": bool(pr.get("scheduled_used")), "ok": bool(ok_row)})
            if not ok_row:
                raise X.PackError(f"dense parity threshold failed for {name}: dequant_rel={deq:.3e} "
                                  f"gemm_rel={gemm:.3e}")
        # ---- expert rows parity vs independent numpy reference ----
        erow = {(r["layer"], r["expert"]): r for r in prec.get("expert_rows", [])}
        erows_out = []
        expert_deq_max = 0.0
        expert_gemm_max = 0.0
        etot_dq = etot_gm = 0
        for tgt in subset["expert_targets"]:
            layer, expert = tgt["layer"], tgt["expert"]
            pr = erow.get((layer, expert))
            if not pr:
                raise X.PackError(f"probe receipt missing expert row ({layer},{expert})")
            if pr.get("dequant_calls") != 1 or pr.get("gemm_calls") != 2 or \
                    pr.get("swiglu_calls") != 1 or pr.get("repeat_bitwise") is not True or \
                    pr.get("scheduled_path_bitwise") is not True:
                raise X.PackError(f"probe expert dequant-once/repeat/scheduled check failed: {pr}")
            lay = next(l for l in pf.expert_layouts if l["layer"] == layer)
            refs = []
            for role_i in (0, 1, 2):
                desc = pf.expert_matrix_desc(lay, expert, role_i)
                blob = pf.read_at(desc["blob_offset"], desc["blob_bytes"])
                refs.append(_ref_matrix_from_blob(blob, desc["k"], desc["n"], desc["k2"], desc["cb"]).T)
            gate_ref, up_ref, down_ref = refs
            H, F = 256, 128
            gu_ref = np.empty((2 * F, H), dtype=np.float64)
            gu_ref[0::2] = gate_ref
            gu_ref[1::2] = up_ref
            gu_dump = np.frombuffer(pathlib.Path(pr["gu16_file"]).read_bytes(),
                                    dtype="<f2").astype(np.float64).reshape(2 * F, H)
            dn_dump = np.frombuffer(pathlib.Path(pr["down16_file"]).read_bytes(),
                                    dtype="<f2").astype(np.float64).reshape(H, F)
            deq = max(max_rel(gu_dump, gu_ref), max_rel(dn_dump, down_ref))
            x16 = np.frombuffer(pathlib.Path(pr["x_file"]).read_bytes(),
                                dtype="<f2").astype(np.float64).reshape(a.rows, H)
            g_y = x16 @ gate_ref.T
            u_y = x16 @ up_ref.T
            silu = g_y / (1.0 + np.exp(-g_y))
            h = (silu * u_y).astype("<f2").astype(np.float64)
            yref = h @ down_ref.T
            y = np.frombuffer(pathlib.Path(pr["y_file"]).read_bytes(),
                              dtype="<f4").astype(np.float64).reshape(a.rows, H)
            gemm = max_rel(y, yref)
            expert_deq_max = max(expert_deq_max, deq)
            expert_gemm_max = max(expert_gemm_max, gemm)
            etot_dq += int(pr["dequant_calls"])
            etot_gm += int(pr["gemm_calls"])
            ok_row = deq <= DEQUANT_REL_TOL and gemm <= GEMM_REL_TOL
            erows_out.append({"layer": layer, "expert": expert, "n_embd": H, "n_ff": F,
                              "rows": a.rows, "dequant_rel": deq, "gemm_rel": gemm,
                              "repeat_bitwise": True, "scheduled_path_bitwise": True,
                              "dequant_calls": 1, "gemm_calls": 2, "swiglu_calls": 1,
                              "ok": bool(ok_row)})
            if not ok_row:
                raise X.PackError(f"expert parity threshold failed ({layer},{expert}): "
                                  f"dequant_rel={deq:.3e} gemm_rel={gemm:.3e}")
        rec.update({
            "ok": True, "rows": rows_out, "selected_n": len(rows_out),
            "max_dequant_rel": worst_deq, "max_gemm_rel": worst_gemm,
            "dequant_calls": tot_dq, "gemm_calls": tot_gm,
            "expected_calls": EXPECTED_DENSE_MATRICES,
            "repeat_bitwise": all(r["repeat_bitwise"] for r in rows_out),
            "scheduled_used": all(r["scheduled_used"] for r in rows_out),
            "host_parity": {
                "ok": True, "dequant_max_rel": worst_deq, "gemm_max_rel": worst_gemm,
                "dequant_once": True,
                "repeat_bitwise": all(r["repeat_bitwise"] for r in rows_out),
                "matrices": EXPECTED_DENSE_MATRICES, "chunks": 1,
                "dequant_calls": tot_dq, "gemm_calls": tot_gm,
            },
            "expert_rows": erows_out,
            "expert_parity": {
                "ok": True, "dequant_max_rel": expert_deq_max, "gemm_max_rel": expert_gemm_max,
                "dequant_once": True,
                "repeat_bitwise": all(r["repeat_bitwise"] for r in erows_out),
                "layers": 2, "experts": len(erows_out),
                "dequant_calls": etot_dq, "gemm_calls": etot_gm,
            },
            "pack_sha256": subset["pack_sha256"],
        })
        rc = 0
    except Exception as e:
        rec["error"] = str(e)
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.write_text(json.dumps(rec, indent=1, sort_keys=True, allow_nan=False) + "\n")
    print(f"PARITY {'OK' if rec['ok'] else 'FAIL'}: {rec.get('error', '')}")
    return rc


def phase_gate(a) -> int:
    path = pathlib.Path(a.receipt) if a.receipt else pathlib.Path(a.gate_out or ".") / \
        "exl3-qfn-model-attach-gate-receipt.json"
    try:
        rec = json.loads(path.read_text())
    except Exception as e:
        print(f"GATE FAIL: cannot read receipt {path}: {e}", file=sys.stderr)
        return 1
    ok, msg = validate_gate_receipt_obj(rec, check_prereg=True)
    print(f"GATE {'PASS' if ok else 'FAIL'} receipt={path} {msg}")
    return 0 if ok else 1


def phase_prevalidate(a) -> int:
    """Internal prep checks (node2 driver prevalidate): fixture determinism + selection + round-trip."""
    import copy
    from test_exl3_qfn_model_attach import good_receipt
    checks = []
    ok_all = True

    def add(name, ok, detail=""):
        nonlocal ok_all
        checks.append({"name": name, "ok": bool(ok), "detail": detail})
        if not ok:
            ok_all = False
    plan = dry_run_plan()
    add("dry_run_plan", plan["gate"] == EXPECTED_GATE and
        plan["thresholds"]["dequant_max_rel"] == 1e-3 and
        plan["thresholds"]["gemm_max_rel"] == 2e-2 and
        plan["thresholds"]["expected_dense_matrices"] == 10, "")
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="qfn_attach_prep_"))
    try:
        p1, p2 = tmp / "a.exl3pack", tmp / "b.exl3pack"
        i1 = make_qfn_attach_fixture(p1)
        i2 = make_qfn_attach_fixture(p2)
        qsum = Q.validate_qfn_pack(p1)
        sub = select_subset(p1)
        add("fixture_deterministic", i1["sha256"] == i2["sha256"] and p1.read_bytes() == p2.read_bytes() and
            qsum["family"] == "qwen4exp" and qsum["expert_layers"] == 2 and
            sub["selected_n"] == 10 and len(sub["expert_targets"]) == 2, f"sha={i1['sha256'][:16]}")
        g = good_receipt()
        add("receipt_roundtrip_valid", validate_gate_receipt_obj(g)[0],
            "; ".join(validate_gate_receipt_obj(g)[1].split("; ")[:3]))
        for name, mut in (
            ("dequant_threshold", lambda d: d["host_parity"].update(dequant_max_rel=0.0011)),
            ("gemm_threshold", lambda d: d["expert_parity"].update(gemm_max_rel=0.0201)),
            ("device_threshold", lambda d: d["device_tiny"].update(dequant_max_rel=0.0011)),
            ("repeat_false", lambda d: d["host_parity"].update(repeat_bitwise=False)),
            ("peer_guard_false", lambda d: d["mixed_family_guards"].update(peer_mode_refused=False)),
            ("scheduled_cap_false", lambda d: d["mixed_family_guards"]["scheduled_bounds"].update(oversize_refused=False)),
            ("runtime_negctl_missing", lambda d: d["fail_closed_negctls"].update(runtime=[])),
            ("planted_negctl_rc0", lambda d: d["fail_closed_negctls"]["planted"][0].update(rc=0)),
            ("switches_refused", lambda d: d["switches"].update(registered=853)),
            ("doc_citations_refused", lambda d: d["doc_citations"].update({"pass": False})),
            ("prevalidation_admission_refused", lambda d: d["prevalidation"].update(admission_ready=False)),
            ("hipcc_probe_sha_refused", lambda d: d["prevalidation"]["hipcc_compile_only"].update(probe_sha256="a" * 64)),
            ("hipcc_arch_refused", lambda d: d["prevalidation"]["hipcc_compile_only"].update(offload_arch="gfx90a")),
            ("psi_refused", lambda d: d["gpu_gate_receipt"].update(psi_mem_avg10_max=6.0)),
            ("outer_missing_refused", lambda d: d.pop("outer_gpu_gate_receipt")),
        ):
            bad = copy.deepcopy(g)
            mut(bad)
            add(name, validate_gate_receipt_obj(bad)[0] is False)
        rc = subprocess.run([sys.executable, str(HERE / "exl3_qfn_model_attach.py"), "--phase", "select",
                             "--pack", str(tmp / "missing.exl3pack")], capture_output=True, text=True, timeout=60)
        add("missing_pack_refused", rc.returncode != 0)
        trunc = tmp / "trunc.exl3pack"
        trunc.write_bytes(p1.read_bytes()[:512])
        rc = subprocess.run([sys.executable, str(HERE / "exl3_qfn_model_attach.py"), "--phase", "select",
                             "--pack", str(trunc)], capture_output=True, text=True, timeout=60)
        add("truncated_pack_refused", rc.returncode != 0)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(json.dumps({"phase": "prevalidate", "ok": ok_all,
                      "failed": [c["name"] for c in checks if not c["ok"]], "checks": len(checks)}, sort_keys=True))
    return 0 if ok_all else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase", choices=["fixture", "select", "parity", "gate", "prevalidate", "dry-run"],
                    default="dry-run")
    ap.add_argument("--pack", default="")
    ap.add_argument("--probe", default=str(ROOT / "tools" / "exl3_qfn_model_attach_probe"))
    ap.add_argument("--workdir", default="")
    ap.add_argument("--gate-out", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--receipt", default="")
    ap.add_argument("--rows", type=int, default=2)
    ap.add_argument("--nested-text-config", action="store_true")
    a = ap.parse_args(argv)
    if a.phase == "dry-run":
        pack = pathlib.Path(a.pack) if a.pack else None
        plan = dry_run_plan(pack)
        if pack is None:
            tmp = pathlib.Path(tempfile.mkdtemp(prefix="qfn_attach_dry_"))
            try:
                p1 = tmp / "a.exl3pack"
                p2 = tmp / "b.exl3pack"
                i1 = make_qfn_attach_fixture(p1)
                i2 = make_qfn_attach_fixture(p2)
                qsum = Q.validate_qfn_pack(p1)
                sub = select_subset(p1)
                plan["fixture_probe"] = {
                    "ok": i1["sha256"] == i2["sha256"] and qsum["family"] == "qwen4exp" and
                          qsum["expert_layers"] == 2 and sub["selected_n"] == EXPECTED_DENSE_MATRICES and
                          len(sub["expert_targets"]) == EXPECTED_EXPERT_ROWS,
                    "sha256": i1["sha256"], "bytes": i1["bytes"],
                    "deterministic": i1["sha256"] == i2["sha256"],
                    "selected_n": sub["selected_n"], "expert_layers": qsum["expert_layers"],
                    "matrices": [m["name"] for m in sub["matrices"]], "family": qsum["family"],
                }
            except Exception as e:
                plan["fixture_probe"] = {"ok": False, "error": str(e)}
            finally:
                shutil.rmtree(tmp, ignore_errors=True)
        print(json.dumps(plan, indent=1, sort_keys=True))
        return 0
    if a.phase == "fixture":
        return phase_fixture(a)
    if a.phase == "select":
        return phase_select(a)
    if a.phase == "parity":
        if not a.pack:
            print("parity requires --pack", file=sys.stderr)
            return 2
        return phase_parity(a)
    if a.phase == "prevalidate":
        return phase_prevalidate(a)
    return phase_gate(a)


if __name__ == "__main__":
    sys.exit(main())
