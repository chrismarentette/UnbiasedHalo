#!/usr/bin/env python3
"""Synthetic QFN/qwen4exp expert_layouts forged-upstream MoE expert-cache path MEASURE harness
(card 3e4412, exl3-expert-offload-port-r2).  NO real weights, NO downloads.

Builds on the ec0f31 synthetic baseline fixture and arm semantics (same canonical QFN/qwen4exp expert_layouts v8
mixed-rate pack, fixture sha e24be702..., through merged a2b5a8 model attach/placement/peer guards).  Adds the
forged upstream expert-offload/MoE cache arm: pinned host expert store + bounded per-expert-sized GPU slots with
deterministic LRU, lazy warmup, hit/miss/eviction accounting and H2D counted only on misses.  Reports resident
(ec0f31 baseline), staged (ec0f31 baseline) and cached (new port) arms separately: load_s / prefill_tok_s /
decode_tok_s / H2D bytes; dequant-once counters unchanged (1 dequant / 2 GEMM / 1 swiglu per dispatch); parity
exact / cross-arm + repeat bitwise / rel<=0.02 (dequant<=1e-3); 12 runtime + 8 planted (rc=1) negctls; switches
852, docs PASS; clean isolation floor>=20%; frozen PREREG + prevalidation receipt.

Upstream design reference (no source copied; attribution header in probe .cu):
vcruz305/exllamav3-amd README.strix-halo.md @e00ee9e2a (MIT, gfx1151 Strix Halo EXL3) and turboderp-org/exllamav3
master @4a6d9e225 (MIT, EXL3 codec/cache anchor); CarouselAether/rocm_exl3 unresolved locally pending PA GO.

Phases: fixture | select | parity | measure | gate | prevalidate | dry-run.
"""
from __future__ import annotations

import argparse
import copy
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
import exl3_qfn_model_attach as A  # noqa: E402
import exl3_qfn_validate as Q  # noqa: E402

EXPECTED_GATE = "exl3-expert-offload-port-r2"
PREREG = ROOT / "docs" / "EXL3_EXPERT_OFFLOAD_PORT_R2_PREREG.md"
CACHE_CONFIG = {
    "max_slots": 8, "slot_bytes": 51456, "max_cache_bytes": 8 * 51456,
    "policy": "lru_deterministic", "store": "pinned_host_full_8_experts",
    "eviction_boundary_capacity": 7, "exact_boundary_capacity": 8,
    "eviction_boundary_sequence": [0, 1, 2, 3, 4, 5, 6, 0, 7, 1, 0, 7, 7],
}
DEQUANT_REL_TOL = 1e-3
GEMM_REL_TOL = 2e-2
CROSS_ARM_REL_TOL = 2e-2
PSI_ABORT = 5.0
MEM_ABORT_GIB = 2.0
GPU_FLOOR_PCT = 20.0
GPU_ACTIVE_RATIO_MIN = 0.5
VALIDATOR_VERSION = "exl3-expert-offload-port-r2-prevalidate-v1"

EXPECTED_FIXTURE_SHA256 = "ad19b9c5a8ff4ed899d4356654495f374637c4cd89a7d7ca169126bf928396ad"
EXPECTED_FIXTURE_BYTES = 1420887
EXPECTED_MODEL_CONFIG = {"model_type": "qwen4exp", "n_embd": 256, "q_dim": 256, "kv_dim": 128,
                         "n_ff": 128, "num_hidden_layers": 4, "num_experts": 2}
FIXED_CONFIG = {
    "prompt_tokens": 128, "prefill_chunk_tokens": 32, "prefill_chunks": 4, "prefill_repeats": 32,
    "decode_steps": 128, "decode_repeats": 16, "parity_rows": 8,
    "layers": 4, "experts_per_layer": 2, "total_experts": 8,
    "prefill_dispatches_per_arm": 1024, "decode_dispatches_per_arm": 8192,
    "parity_dispatches_total": 48,
}
EXPECTED_BLOBS = [
    {"layer": 0, "expert": 0, "blob_offset": 358336, "blob_bytes": 26880, "gu_k2": 4, "d_k2": 4},
    {"layer": 0, "expert": 1, "blob_offset": 385216, "blob_bytes": 47360, "gu_k2": 8, "d_k2": 6},
    {"layer": 1, "expert": 0, "blob_offset": 638912, "blob_bytes": 35072, "gu_k2": 6, "d_k2": 4},
    {"layer": 1, "expert": 1, "blob_offset": 673984, "blob_bytes": 51456, "gu_k2": 8, "d_k2": 8},
    {"layer": 2, "expert": 0, "blob_offset": 1054656, "blob_bytes": 30976, "gu_k2": 4, "d_k2": 6},
    {"layer": 2, "expert": 1, "blob_offset": 1085632, "blob_bytes": 47360, "gu_k2": 8, "d_k2": 6},
    {"layer": 3, "expert": 0, "blob_offset": 1339328, "blob_bytes": 39168, "gu_k2": 6, "d_k2": 6},
    {"layer": 3, "expert": 1, "blob_offset": 1378496, "blob_bytes": 26880, "gu_k2": 4, "d_k2": 4},
]
TOTAL_BLOB_BYTES = sum(b["blob_bytes"] for b in EXPECTED_BLOBS)
MAX_BLOB_BYTES = max(b["blob_bytes"] for b in EXPECTED_BLOBS)

RUNTIME_NEGCTLS = [
    "missing_pack", "truncated_pack", "short_staged_blob", "missing_expert", "unknown_layer",
    "mixed_peer_profile_peer", "mixed_profile_uniform_cache", "engine_staging_mixed_refused",
    "cache_oversized_slot_refused", "cache_unknown_expert_refused", "cache_capacity_zero_refused",
    "cache_short_blob_refused",
]
PLANTED_NEGCTLS = [
    "STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_ALLOW_SHORT_STAGED_BLOB",
    "STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_SKIP_CROSS_ARM_PARITY",
    "STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_SKIP_REPEAT_BITWISE",
    "STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_ALLOW_MIXED_PEER",
    "STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_SKIP_DEQUANT_ONCE",
    "STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_PORT_R2_ALLOW_CACHE_OVERFLOW",
    "STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_PORT_R2_SKIP_CACHE_HIT_ACCOUNTING",
    "STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_PORT_R2_SKIP_CACHE_EVICTION_LRU",
]
EXPECTED_BINARIES = ["exl3_expert_offload_port_r2_probe"] + [f"neg_{m}" for m in PLANTED_NEGCTLS]
BASELINE_FILES = [
    # new card 3e4412 files
    "tools/exl3_expert_offload_port_r2.py",
    "tools/exl3_expert_offload_port_r2_probe.cu",
    "tools/exl3_expert_offload_port_r2_phase.py",
    "tools/exl3_expert_offload_port_r2_prereg.py",
    "tools/exl3_expert_offload_port_r2_prevalidate.py",
    "tools/test_exl3_expert_offload_port_r2.py",
    # 833356 prior card reference (forged cache port baseline, read-only)
    "tools/exl3_expert_offload_port.py",
    "tools/exl3_expert_offload_port_probe.cu",
    "tools/exl3_expert_offload_port_phase.py",
    "tools/exl3_expert_offload_port_prereg.py",
    "tools/exl3_expert_offload_port_prevalidate.py",
    "tools/test_exl3_expert_offload_port.py",
    "docs/EXL3_EXPERT_OFFLOAD_PORT_PREREG.md",
    # ec0f31 baseline reference (fixture/arm semantics, read-only)
    "tools/exl3_expert_offload_bench.py",
    "docs/EXL3_EXPERT_OFFLOAD_BENCH_PREREG.md",
    # consumed a2b5a8 canonical attach/guard/wiring sources (read-only)
    "include/strata/prefill/exl3_qfn_model_attach.hpp",
    "src/prefill/exl3_qfn_model_attach.cpp",
    "include/strata/prefill/exl3_prefill_wiring.hpp",
    "src/prefill/exl3_prefill_wiring.cpp",
    "include/strata/prefill/exl3_prompt.hpp",
    "src/prefill/exl3_prompt.cpp",
    "include/strata/prefill/exl3_integration.hpp",
    "src/prefill/exl3_integration.cpp",
    "src/kernels/exl3_dequant_f16.cu",
    "src/kernels/exl3_wave32.cu",
    "tools/exl3_qfn_model_attach.py",
    "tools/exl3_qfn_validate.py",
    "docs/EXL3_QFN_MODEL_ATTACH_PREREG.md",
]
THRESHOLDS = {
    "dequant_max_rel": DEQUANT_REL_TOL, "gemm_max_rel": GEMM_REL_TOL,
    "cross_arm_max_rel": CROSS_ARM_REL_TOL, "dequant_once": True,
    "repeat_bitwise": True, "cross_arm_bitwise": True,
    "gpu_floor_pct": GPU_FLOOR_PCT, "gpu_active_ratio_min": GPU_ACTIVE_RATIO_MIN,
    "psi_mem_avg10_max": PSI_ABORT, "mem_available_min_gib": MEM_ABORT_GIB,
    "switches_registered": 852, "switches_ceiling": 852,
    "cache_max_slots": 8, "cache_slot_bytes": 51456, "cache_max_bytes": 8 * 51456,
    "cache_prefill_misses": 8, "cache_prefill_hits": 1016,
    "cache_decode_misses": 0, "cache_decode_hits": 8192,
    "cache_prefill_h2d_bytes": 305152, "cache_decode_h2d_bytes": 0,
    "cache_load_h2d_bytes": 0,
    "cache_eviction_boundary_capacity": 7, "cache_exact_boundary_capacity": 8,
    "cache_eviction_hits": 4, "cache_eviction_misses": 9, "cache_eviction_evictions": 2,
    "cache_eviction_h2d_bytes": 352512,
    "cache_exact_hits": 8, "cache_exact_misses": 8, "cache_exact_evictions": 0,
    "cache_exact_h2d_bytes": 305152,
    "cache_vs_staged_not_slower": True,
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


def expected_h2d_bytes(blob_list):
    by = {(int(b["layer"]), int(b["expert"])): int(b["blob_bytes"]) for b in blob_list}
    sum_all = sum(by.values())
    prefill_staged = FIXED_CONFIG["prefill_chunks"] * FIXED_CONFIG["prefill_repeats"] * sum_all
    per_repeat = 0
    for step in range(FIXED_CONFIG["decode_steps"]):
        for layer in range(FIXED_CONFIG["layers"]):
            expert = (step + layer) % FIXED_CONFIG["experts_per_layer"]
            per_repeat += by[(layer, expert)]
    decode_staged = per_repeat * FIXED_CONFIG["decode_repeats"]
    # Cache arm (4-slot LRU over 4 experts): first access to each expert misses and streams blob once
    # (prefill warmup: 4 misses = sum_all H2D bytes), all later prefill + decode dispatches hit.
    cache_prefill_h2d = sum_all
    return {
        "resident": {"load": sum_all, "prefill": 0, "decode": 0, "total": sum_all},
        "staged": {"load": 0, "prefill": prefill_staged, "decode": decode_staged,
                   "total": prefill_staged + decode_staged},
        "cached": {"load": 0, "prefill": cache_prefill_h2d, "decode": 0,
                   "total": cache_prefill_h2d},
        "_per_repeat_decode": per_repeat,
    }


# ------------------------------------------------------------------------------------------------
EXPERT_RATES = [
    # shaped multi-layer (4-layer x 2-expert) mixed-rate v8 expert_layouts schedule: (layer, expert, gu_k2, d_k2)
    (0, 0, 4, 4), (0, 1, 8, 6),
    (1, 0, 6, 4), (1, 1, 8, 8),
    (2, 0, 4, 6), (2, 1, 8, 6),
    (3, 0, 6, 6), (3, 1, 4, 4),
]
R2_LAYERS = 4
R2_EXPERTS = 2


def make_fixture(pack_path) -> dict:
    """Write deterministic multi-layer shaped synthetic QFN/qwen4exp canonical UHX3PACK fixture:
    hidden_size=256, moe_intermediate_size=128, num_hidden_layers=4 (layer_types alternating
    linear/full attention), num_experts=2, canonical expert_layouts v8 with shaped mixed-rate all-even
    non-half-step bitrates per (layer, expert).  NO real weights, NO downloads."""
    pack_path = pathlib.Path(pack_path)
    cfg = Q.qfn_config()
    cfg["num_hidden_layers"] = R2_LAYERS
    cfg["layer_types"] = ["linear_attention", "full_attention",
                          "linear_attention", "full_attention"]
    H, FF, V, HD, L, NE = 256, 128, 128, 64, R2_LAYERS, R2_EXPERTS
    NH, KVH = 4, 2
    fcfg = cfg
    assert fcfg["hidden_size"] == H and fcfg["num_hidden_layers"] == L
    assert fcfg["num_attention_heads"] == NH and fcfg["num_key_value_heads"] == KVH
    assert fcfg["head_dim"] == HD and fcfg["vocab_size"] == V
    assert fcfg["moe_intermediate_size"] == FF and fcfg["num_experts"] == NE

    b = X.PackBuilder()
    b.model_config = cfg

    K = 2
    groups = (H + X.EMBED_GROUP_DIM - 1) // X.EMBED_GROUP_DIM
    row_words = groups * (1 + 16 * K)
    row_bytes = row_words * 2
    signs = A._det_bytes(groups * X.EMBED_GROUP_DIM * 2, 3)
    b.add_token_embedding_blob(
        "model.embed_tokens", V, H, K, groups,
        [("bytes", A._det_bytes(V * row_bytes, 4))], row_bytes, signs)

    ng_rows, ng_dim, ng_K, ng_heads = 8, 160, 2, 4
    ng_rw = 1 + ng_dim * ng_K // 16
    ng_rb = ng_rw * 2
    b.add_ngram_table_blob(
        "model.ple_embedding.ngram_embedding", ng_rows, ng_dim, ng_K,
        [("bytes", A._det_bytes(ng_rows * ng_rb, 5))], ng_rb,
        A._det_bytes(ng_heads * ng_dim * 2, 6),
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
        b.add_dense(name, dtype, shape, A._det_bytes(nbytes, salt))

    add_dense("model.norm.weight", "F32", [H], 7)
    A._add_matrix(b, "lm_head", H, V, 8, X.CB_MUL1, 8)

    rates = {(l, e): (gk, dk) for (l, e, gk, dk) in EXPERT_RATES}
    for layer in range(L):
        p = f"model.layers.{layer}"
        add_dense(f"{p}.mlp.gate.weight", "F32", [NE, H], 10 + layer)
        add_dense(f"{p}.mlp.shared_expert_gate.weight", "F32", [1, H], 12 + layer)
        A._add_matrix(b, f"{p}.mlp.shared_expert.gate_proj", H, FF, 8, X.CB_MUL1, 30 + layer)
        A._add_matrix(b, f"{p}.mlp.shared_expert.up_proj", H, FF, 8, X.CB_MUL1, 35 + layer)
        A._add_matrix(b, f"{p}.mlp.shared_expert.down_proj", FF, H, 8, X.CB_MUL1, 40 + layer)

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
            A._add_matrix(b, f"{p}.self_attn.q_proj", H, NH * HD, 8, X.CB_MUL1, 110 + layer)
            A._add_matrix(b, f"{p}.self_attn.k_proj", H, KVH * HD, 8, X.CB_MUL1, 111 + layer)
            A._add_matrix(b, f"{p}.self_attn.v_proj", H, KVH * HD, 8, X.CB_MUL1, 112 + layer)
            A._add_matrix(b, f"{p}.self_attn.o_proj", NH * HD, H, 8, X.CB_MUL1, 113 + layer)
            add_dense(f"{p}.self_attn.q_norm.weight", "F32", [HD], 114 + layer)
            add_dense(f"{p}.self_attn.k_norm.weight", "F32", [HD], 115 + layer)
            idx_n = fcfg["indexer_n_heads"]; idx_d = fcfg["indexer_head_dim"]
            add_dense(f"{p}.self_attn.indexer.index_qk_proj.weight", "BF16",
                      [(idx_n + 1) * idx_d, H], 116 + layer)
            add_dense(f"{p}.self_attn.indexer.q_layernorm.weight", "F32", [idx_d], 117 + layer)
            add_dense(f"{p}.self_attn.indexer.k_layernorm.weight", "F32", [idx_d], 118 + layer)

        experts = []
        for e in range(NE):
            gu_k2, d_k2 = rates[(layer, e)]
            g = A._expert_mat(H, FF, gu_k2, 50 + layer * 10 + e)
            u = A._expert_mat(H, FF, gu_k2, 60 + layer * 10 + e)
            d = A._expert_mat(FF, H, d_k2, 70 + layer * 10 + e)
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
    b.write(pack_path)
    A._write_family_manifest(pack_path)
    raw = pack_path.read_bytes()
    return {"path": str(pack_path), "config": cfg, "bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(), "nested_text_config": False}


def select_subset(pack_path) -> dict:
    pack_path = pathlib.Path(pack_path)
    if not pack_path.is_file():
        raise X.PackError(f"canonical pack not found: {pack_path}")
    qsum = Q.validate_qfn_pack(pack_path)
    pf = X.PackFile(pack_path, validate=True)
    cfg = getattr(pf, "model_config", None)
    if not isinstance(cfg, dict):
        raise X.PackError("QFN pack has no manifest model_config")
    geom = A.qfn_geometry(cfg)
    expect_cfg = EXPECTED_MODEL_CONFIG
    for k in ("model_type", "n_embd", "q_dim", "kv_dim", "n_ff", "num_hidden_layers", "num_experts"):
        if geom.get(k) != expect_cfg[k]:
            raise X.PackError(f"unexpected QFN geometry {k}={geom.get(k)!r} != {expect_cfg[k]!r}")
    elayers = sorted((l["layer"], l["n_experts"], l["n_embd"], l["n_ff"]) for l in pf.expert_layouts)
    expect_elayers = [(l, 2, 256, 128) for l in range(4)]
    if elayers != expect_elayers:
        raise X.PackError(f"canonical expert_layouts surface mismatch: {elayers}")
    blobs = []
    rates = set()
    for layer in range(4):
        lay = next(l for l in pf.expert_layouts if l["layer"] == layer)
        for e in range(2):
            rec = lay["records"][e]
            gcb, gk2 = X.parse_exl3_type_id(rec["gu_type"])
            dcb, dk2 = X.parse_exl3_type_id(rec["d_type"])
            if gcb != 2 or dcb != 2 or gk2 % 2 or dk2 % 2:
                raise X.PackError(f"expert ({layer},{e}) not integer-K mul1 (gu={gk2} d={dk2})")
            if rec["offset"] + rec["blob_bytes"] > pack_path.stat().st_size:
                raise X.PackError(f"expert ({layer},{e}) blob out of pack bounds")
            blobs.append({"layer": layer, "expert": e, "blob_offset": rec["offset"],
                          "blob_bytes": rec["blob_bytes"], "gu_k2": gk2, "d_k2": dk2})
            rates.add(rec["blob_bytes"])
    if len(rates) < 2:
        raise X.PackError(f"expert_layouts not mixed-rate (uniform blob_bytes {rates})")
    if blobs != EXPECTED_BLOBS:
        raise X.PackError(f"expert blobs differ from frozen manifest: {blobs}")
    h2d = expected_h2d_bytes(blobs)
    return {
        "gate": EXPECTED_GATE, "pack": str(pack_path), "pack_bytes": pack_path.stat().st_size,
        "pack_sha256": sha256_file(pack_path), "utc": now_z(),
        "family": qsum["family"], "qfn_validation": "structural-only",
        "model_config": geom, "expert_blobs": blobs, "mixed_rate": True,
        "fixed_config": dict(FIXED_CONFIG), "expected_h2d_bytes": h2d,
        "total_blob_bytes": TOTAL_BLOB_BYTES, "max_blob_bytes": MAX_BLOB_BYTES,
        "no_real_weights": True, "no_downloads": True,
    }


# ------------------------------------------------------------------------------------------------
# mixed-family guard block validation + fail-closed parity/measure merge
MIXED_FAMILY_GUARD_KEYS = (
    "ok", "peer_mode_refused", "uniform_cache_refused", "sized_cache_allowed", "engine_staging_refused",
    "v8_peer_refusal_nonempty", "v8_uniform_open_refused", "v8_sized_open_allowed",
    "mixed_family_layers", "non_uniform_expert_layers", "scheduled_bounds",
)
_MISSING = object()


def validate_mixed_family_guards_obj(mg, prefix: str = "mixed_family_guards") -> tuple[bool, str]:
    errs = []
    def req(c, m):
        if not c:
            errs.append(m)
    if not isinstance(mg, dict):
        return False, f"{prefix} missing"
    for k in ("ok", "peer_mode_refused", "uniform_cache_refused", "sized_cache_allowed",
              "engine_staging_refused", "v8_peer_refusal_nonempty", "v8_uniform_open_refused",
              "v8_sized_open_allowed"):
        req(mg.get(k) is True, f"{prefix}.{k} must be true")
    req(isinstance(mg.get("mixed_family_layers"), int) and not isinstance(mg.get("mixed_family_layers"), bool)
        and mg.get("mixed_family_layers", 0) >= 1, f"{prefix}.mixed_family_layers must be >= 1")
    req(isinstance(mg.get("non_uniform_expert_layers"), int) and
        not isinstance(mg.get("non_uniform_expert_layers"), bool) and
        mg.get("non_uniform_expert_layers", 0) >= 1, f"{prefix}.non_uniform_expert_layers must be >= 1")
    sb = mg.get("scheduled_bounds")
    if not isinstance(sb, dict):
        errs.append(f"{prefix}.scheduled_bounds missing")
    else:
        req(sb.get("ok") is True, f"{prefix}.scheduled_bounds.ok must be true")
        req(_int_pos(sb.get("max_matrices")) and _int_pos(sb.get("max_bytes")),
            f"{prefix}.scheduled_bounds caps invalid")
        req(isinstance(sb.get("staged_matrices"), int) and not isinstance(sb.get("staged_matrices"), bool) and
            0 < sb.get("staged_matrices", 0) <= sb.get("max_matrices", 0),
            f"{prefix}.scheduled_bounds staged_matrices out of cap")
        req(isinstance(sb.get("staged_bytes"), int) and not isinstance(sb.get("staged_bytes"), bool) and
            0 < sb.get("staged_bytes", 0) <= sb.get("max_bytes", 0),
            f"{prefix}.scheduled_bounds staged_bytes out of cap")
    return (not errs), "; ".join(errs)


def merge_mixed_family_guards(par_mg, meas_mg) -> dict:
    """Fail-closed union of parity + measure mixed_family_guards blocks.

    The measure probe records the runtime placement/scheduling guards but not the attach-time v8 policy summary
    booleans (v8_peer_refusal_nonempty/v8_uniform_open_refused/v8_sized_open_allowed), which are emitted by the
    parity phase on the same attach.  Merge all required keys from both blocks: every key must be present in at
    least one block, overlapping values must agree, and the merged block must pass validate_mixed_family_guards_obj.
    Missing keys in BOTH blocks or any conflicting value raise ValueError (fail closed, never silently drop).
    """
    if not isinstance(par_mg, dict) or not isinstance(meas_mg, dict):
        raise ValueError("mixed_family_guards missing in parity or measure phase receipt")
    merged = {}
    for k in MIXED_FAMILY_GUARD_KEYS:
        pv = par_mg.get(k, _MISSING)
        mv = meas_mg.get(k, _MISSING)
        if pv is _MISSING and mv is _MISSING:
            raise ValueError(f"mixed_family_guards key '{k}' missing from both parity and measure blocks")
        if pv is not _MISSING and mv is not _MISSING and pv != mv:
            raise ValueError(f"mixed_family_guards key '{k}' conflicts parity={pv!r} measure={mv!r}")
        merged[k] = pv if pv is not _MISSING else mv
    ok, err = validate_mixed_family_guards_obj(merged)
    if not ok:
        raise ValueError(f"merged mixed_family_guards invalid: {err}")
    return merged


# ------------------------------------------------------------------------------------------------
# receipt validators
def _num_finite_pos(v):
    return _num(v) and float(v) > 0.0


def validate_parity_receipt_obj(rec: dict) -> tuple[bool, str]:
    errs = []
    def req(c, m):
        if not c:
            errs.append(m)
    req(isinstance(rec, dict), "parity receipt must be object")
    if not isinstance(rec, dict):
        return False, "parity receipt must be object"
    req(rec.get("ok") is True, "parity ok must be true")
    req(rec.get("mode") == "parity", "parity mode mismatch")
    req(_num_finite_pos(rec.get("setup_s")), "parity setup_s must be > 0")
    req(isinstance(rec.get("threads"), int) and not isinstance(rec.get("threads"), bool) and
        rec.get("threads") >= 1, "parity threads must be >= 1")
    mg = rec.get("mixed_family_guards")
    mg_ok, mg_err = validate_mixed_family_guards_obj(mg, "mixed_family_guards")
    if not mg_ok:
        errs.append(mg_err)
    p = rec.get("parity")
    if not isinstance(p, dict):
        errs.append("parity block missing")
    else:
        req(p.get("ok") is True, "parity.ok must be true")
        req(_num(p.get("dequant_max_rel")) and 0.0 <= float(p["dequant_max_rel"]) <= DEQUANT_REL_TOL,
            f"parity dequant_max_rel {p.get('dequant_max_rel')} > {DEQUANT_REL_TOL}")
        req(_num(p.get("gemm_max_rel")) and 0.0 <= float(p["gemm_max_rel"]) <= GEMM_REL_TOL,
            f"parity gemm_max_rel {p.get('gemm_max_rel')} > {GEMM_REL_TOL}")
        req(_num(p.get("cross_arm_max_rel")) and 0.0 <= float(p["cross_arm_max_rel"]) <= CROSS_ARM_REL_TOL,
            f"parity cross_arm_max_rel {p.get('cross_arm_max_rel')} > {CROSS_ARM_REL_TOL}")
        for k in ("dequant_once", "repeat_bitwise", "cross_arm_bitwise", "finite",
                  "cached_ok", "cached_repeat_bitwise", "cached_cross_arm_bitwise",
                  "cache_lru_eviction_ok", "cache_eviction_boundary_ok", "cache_exact_boundary_ok"):
            req(p.get(k) is True, f"parity.{k} must be true")
        req(_num(p.get("cached_max_rel")) and 0.0 <= float(p["cached_max_rel"]) <= CROSS_ARM_REL_TOL,
            f"parity cached_max_rel {p.get('cached_max_rel')} > {CROSS_ARM_REL_TOL}")
        req(p.get("layers") == 4 and p.get("experts") == 8 and p.get("rows") == FIXED_CONFIG["parity_rows"],
            "parity layers/experts/rows mismatch")
        req(p.get("dequant_calls") == 48, "parity dequant_calls must be 48")
        req(p.get("gemm_calls") == 96, "parity gemm_calls must be 96")
        req(p.get("swiglu_calls") == 48, "parity swiglu_calls must be 48")
        req(p.get("cache_parity_hits") == 8 and p.get("cache_parity_misses") == 8 and
            p.get("cache_parity_evictions") == 0 and p.get("cache_parity_h2d_bytes") == 305152,
            "parity cache hit/miss/eviction/h2d mismatch")
        req(p.get("cache_eviction_capacity") == 7 and
            p.get("cache_eviction_hits") == 4 and p.get("cache_eviction_misses") == 9 and
            p.get("cache_eviction_evictions") == 2 and p.get("cache_eviction_h2d_bytes") == 352512,
            "parity cache LRU eviction boundary (cap 7) mismatch")
        req(p.get("cache_exact_capacity") == 8 and
            p.get("cache_exact_hits") == 8 and p.get("cache_exact_misses") == 8 and
            p.get("cache_exact_evictions") == 0 and p.get("cache_exact_h2d_bytes") == 305152,
            "parity cache exact boundary (cap 8) mismatch")
        rows = p.get("rows_detail")
        req(isinstance(rows, list) and len(rows) == 8, "parity rows_detail must have 8 rows")
        if isinstance(rows, list):
            pairs = set()
            for r in rows:
                if not isinstance(r, dict):
                    errs.append("parity row must be object")
                    continue
                pairs.add((r.get("layer"), r.get("expert")))
                req(_num(r.get("dequant_rel")) and 0.0 <= float(r["dequant_rel"]) <= DEQUANT_REL_TOL,
                    f"parity row dequant_rel refused ({r.get('layer')},{r.get('expert')})")
                req(_num(r.get("gemm_rel")) and 0.0 <= float(r["gemm_rel"]) <= GEMM_REL_TOL,
                    f"parity row gemm_rel refused ({r.get('layer')},{r.get('expert')})")
                req(_num(r.get("cross_arm_rel")) and 0.0 <= float(r["cross_arm_rel"]) <= CROSS_ARM_REL_TOL,
                    f"parity row cross_arm_rel refused ({r.get('layer')},{r.get('expert')})")
                req(_num(r.get("cached_rel")) and 0.0 <= float(r["cached_rel"]) <= CROSS_ARM_REL_TOL,
                    f"parity row cached_rel refused ({r.get('layer')},{r.get('expert')})")
                for k in ("repeat_bitwise", "cross_arm_bitwise", "ok"):
                    req(r.get(k) is True, f"parity row {k} false ({r.get('layer')},{r.get('expert')})")
            req(pairs == {(l, e) for l in range(4) for e in range(2)}, "parity row pairs incomplete")
    eb = rec.get("expert_blobs")
    req(eb == EXPECTED_BLOBS, "expert_blobs mismatch vs frozen manifest")
    nc = rec.get("negctls")
    if not isinstance(nc, dict):
        errs.append("parity negctls missing")
    else:
        req(nc.get("ok") is True, "parity negctls.ok must be true")
        cases = nc.get("cases")
        req(isinstance(cases, list) and len(cases) == len(RUNTIME_NEGCTLS) and
            all(isinstance(x, dict) and x.get("ok") is True and x.get("name") in RUNTIME_NEGCTLS
                for x in cases), "parity negctls cases invalid")
        req(isinstance(cases, list) and {x.get("name") for x in cases if isinstance(x, dict)} ==
            set(RUNTIME_NEGCTLS), "parity negctls names incomplete")
    return (not errs), "; ".join(errs)


def validate_measure_receipt_obj(rec: dict) -> tuple[bool, str]:
    errs = []
    def req(c, m):
        if not c:
            errs.append(m)
    req(isinstance(rec, dict), "measure receipt must be object")
    if not isinstance(rec, dict):
        return False, "measure receipt must be object"
    req(rec.get("ok") is True, "measure ok must be true")
    req(rec.get("mode") == "measure", "measure mode mismatch")
    req(_num_finite_pos(rec.get("setup_s")), "measure setup_s must be > 0")
    req(isinstance(rec.get("threads"), int) and not isinstance(rec.get("threads"), bool) and
        rec.get("threads") >= 1, "measure threads must be >= 1")
    req(rec.get("expert_blobs") == EXPECTED_BLOBS, "measure expert_blobs mismatch vs frozen manifest")
    mg = rec.get("mixed_family_guards")
    if not isinstance(mg, dict) or mg.get("ok") is not True:
        errs.append("measure mixed_family_guards missing/not ok")
    else:
        for k in ("peer_mode_refused", "uniform_cache_refused", "sized_cache_allowed",
                  "engine_staging_refused"):
            req(mg.get(k) is True, f"measure guards.{k} must be true")
        req(mg.get("scheduled_bounds", {}).get("ok") is True, "measure scheduled_bounds not ok")
    ls = rec.get("load_s")
    if not isinstance(ls, dict):
        errs.append("load_s missing")
    else:
        req(_num_finite_pos(ls.get("resident")), "load_s.resident must be > 0")
        req(_num_finite_pos(ls.get("staged")), "load_s.staged must be > 0")
        req(_num_finite_pos(ls.get("cached")), "load_s.cached must be > 0")
        req(_num_finite_pos(ls.get("pack_guard_s")), "load_s.pack_guard_s must be > 0")
    exp_h2d = expected_h2d_bytes(EXPECTED_BLOBS)
    cache_phase_expect = {
        "prefill": {"hits": 1016, "misses": 8, "evictions": 0},
        "decode": {"hits": 8192, "misses": 0, "evictions": 0},
    }
    for phase in ("prefill", "decode"):
        ph = rec.get(phase)
        if not isinstance(ph, dict):
            errs.append(f"{phase} block missing")
            continue
        for arm in ("resident", "staged", "cached"):
            a = ph.get(arm)
            if not isinstance(a, dict):
                errs.append(f"{phase}.{arm} missing")
                continue
            req(_num_finite_pos(a.get(f"{phase}_tok_s")), f"{phase}.{arm}.{phase}_tok_s must be finite > 0")
            req(_num_finite_pos(a.get(f"{phase}_s")), f"{phase}.{arm}.{phase}_s must be > 0")
            req(_num_finite_pos(a.get("load_s")), f"{phase}.{arm}.load_s must be > 0")
            ok_c = _num(a.get("load_s")) and abs(float(a["load_s"]) - float(ls.get(arm, -1))) < 1e-9 if isinstance(ls, dict) else False
            req(ok_c, f"{phase}.{arm}.load_s must match load_s.{arm}")
            if phase == "prefill":
                req(a.get("prefill_tokens") == 128 and a.get("prefill_chunks") == 4 and
                    a.get("prefill_chunk_tokens") == 32 and a.get("prefill_repeats") == 32,
                    f"prefill.{arm} fixed prompt config mismatch")
                req(a.get("prefill_dispatches") == 1024, f"prefill.{arm}.prefill_dispatches != 1024")
                req(a.get("prefill_dequant_calls") == 1024 and a.get("prefill_gemm_calls") == 2048 and
                    a.get("prefill_swiglu_calls") == 1024,
                    f"prefill.{arm} dequant-once counters mismatch")
                req(a.get("prefill_resolve_calls") == (1024 if arm == "resident" else 0),
                    f"prefill.{arm} resolve path mismatch")
                req(a.get("h2d_bytes_prefill") == exp_h2d[arm]["prefill"],
                    f"prefill.{arm} h2d_bytes_prefill mismatch")
            else:
                req(a.get("decode_steps") == 128 and a.get("decode_repeats") == 16,
                    f"decode.{arm} fixed prompt config mismatch")
                req(a.get("decode_dispatches") == 8192, f"decode.{arm}.decode_dispatches != 8192")
                req(a.get("decode_dequant_calls") == 8192 and a.get("decode_gemm_calls") == 16384 and
                    a.get("decode_swiglu_calls") == 8192,
                    f"decode.{arm} dequant-once counters mismatch")
                req(a.get("decode_resolve_calls") == (8192 if arm == "resident" else 0),
                    f"decode.{arm} resolve path mismatch")
                req(a.get("h2d_bytes_decode") == exp_h2d[arm]["decode"],
                    f"decode.{arm} h2d_bytes_decode mismatch")
            req(a.get("h2d_bytes_load") == exp_h2d[arm]["load"],
                f"{phase}.{arm}.h2d_bytes_load mismatch")
            req(a.get("h2d_bytes_total") == exp_h2d[arm]["total"],
                f"{phase}.{arm}.h2d_bytes_total mismatch")
            req(a.get("ok") is True, f"{phase}.{arm}.ok must be true")
            if arm == "cached":
                ce = cache_phase_expect[phase]
                req(a.get("cache_hits") == ce["hits"] and a.get("cache_misses") == ce["misses"] and
                    a.get("cache_evictions") == ce["evictions"],
                    f"{phase}.cached cache hit/miss/eviction mismatch")
                req(a.get("cache_lookups") == (1024 if phase == "prefill" else 8192),
                    f"{phase}.cached cache_lookups mismatch")
    hb = rec.get("h2d_bytes")
    if not isinstance(hb, dict):
        errs.append("h2d_bytes block missing")
    else:
        for arm in ("resident", "staged", "cached"):
            got = hb.get(arm)
            if not isinstance(got, dict):
                errs.append(f"h2d_bytes.{arm} missing")
                continue
            req(got == exp_h2d[arm], f"h2d_bytes.{arm} mismatch: {got} != {exp_h2d[arm]}")
    cblk = rec.get("cache")
    if not isinstance(cblk, dict):
        errs.append("cache block missing")
    else:
        req(cblk.get("ok") is True, "cache.ok must be true")
        req(cblk.get("max_slots") == CACHE_CONFIG["max_slots"] and
            cblk.get("slot_bytes") == CACHE_CONFIG["slot_bytes"] and
            cblk.get("max_cache_bytes") == CACHE_CONFIG["max_cache_bytes"] and
            cblk.get("policy") == CACHE_CONFIG["policy"], "cache config mismatch")
        req(cblk.get("prefill_hits") == 1016 and cblk.get("prefill_misses") == 8 and
            cblk.get("prefill_evictions") == 0 and
            cblk.get("decode_hits") == 8192 and cblk.get("decode_misses") == 0 and
            cblk.get("decode_evictions") == 0, "cache aggregate counters mismatch")
        req(cblk.get("used_bytes_max") == 305152 and
            isinstance(cblk.get("used_bytes_max"), int) and
            cblk.get("used_bytes_max") <= cblk.get("max_cache_bytes", -1),
            "cache used_bytes_max mismatch/bound")
    # frozen comparison gate: cache arm must not be slower than staged baseline (load/prefill/decode)
    try:
        pf_c = float(rec["prefill"]["cached"]["prefill_tok_s"])
        pf_s = float(rec["prefill"]["staged"]["prefill_tok_s"])
        dc_c = float(rec["decode"]["cached"]["decode_tok_s"])
        dc_s = float(rec["decode"]["staged"]["decode_tok_s"])
        req(pf_c >= pf_s, f"cache prefill {pf_c} slower than staged baseline {pf_s}")
        req(dc_c >= dc_s, f"cache decode {dc_c} slower than staged baseline {dc_s}")
        cmp_blk = rec.get("comparison")
        if not isinstance(cmp_blk, dict):
            errs.append("comparison block missing")
        else:
            req(cmp_blk.get("cache_prefill_not_slower") is True and
                cmp_blk.get("cache_decode_not_slower") is True and cmp_blk.get("ok") is True,
                "comparison block flags mismatch")
    except (KeyError, TypeError, ValueError) as e:
        errs.append(f"comparison metrics missing: {e}")
    return (not errs), "; ".join(errs)


def validate_gate_receipt_obj(rec, check_prereg: bool = False) -> tuple[bool, str]:
    errs = []
    def req(c, m):
        if not c:
            errs.append(m)
    req(isinstance(rec, dict), "receipt must be JSON object")
    if not isinstance(rec, dict):
        return False, "receipt must be JSON object"
    req(rec.get("ok") is True, "ok must be true")
    req(rec.get("gate") == EXPECTED_GATE, f"gate must be {EXPECTED_GATE}")
    req(rec.get("mode") == "MEASURE", "mode must be MEASURE")
    req(_hex64(rec.get("pack_sha256")), "pack_sha256 missing/invalid")
    req(rec.get("pack_sha256") == EXPECTED_FIXTURE_SHA256,
        "pack_sha256 != frozen deterministic synthetic fixture sha256")
    fx = rec.get("fixture")
    if not isinstance(fx, dict):
        errs.append("fixture block missing")
    else:
        req(fx.get("sha256") == EXPECTED_FIXTURE_SHA256, "fixture.sha256 mismatch")
        req(isinstance(fx.get("bytes"), int) and fx.get("bytes") == EXPECTED_FIXTURE_BYTES,
            "fixture.bytes mismatch")
        req(fx.get("deterministic") is True, "fixture.deterministic must be true")
        req(fx.get("family") == "qwen4exp", "fixture.family must be qwen4exp")
        req(fx.get("no_real_weights") is True, "fixture.no_real_weights must be true")
    mc = rec.get("model_config")
    if not isinstance(mc, dict):
        errs.append("model_config missing")
    else:
        for k, v in EXPECTED_MODEL_CONFIG.items():
            req(mc.get(k) == v, f"model_config.{k} mismatch")
    fc = rec.get("fixed_config")
    if not isinstance(fc, dict):
        errs.append("fixed_config missing")
    else:
        for k, v in FIXED_CONFIG.items():
            req(fc.get(k) == v, f"fixed_config.{k} mismatch")
    eb = rec.get("expert_blobs")
    req(eb == EXPECTED_BLOBS, "expert_blobs mismatch vs frozen manifest")

    # parity block (from isolated-independent parity phase)
    par = rec.get("parity")
    if not isinstance(par, dict):
        errs.append("parity block missing")
    else:
        pok, perr = validate_parity_receipt_obj({
            "ok": par.get("ok"), "mode": "parity",
            "setup_s": par.get("setup_s"), "threads": par.get("threads"),
            "mixed_family_guards": rec.get("mixed_family_guards"),
            "parity": par.get("parity_block") if isinstance(par.get("parity_block"), dict) else par,
            "expert_blobs": eb,
            "negctls": {"ok": (par.get("negctls") or {}).get("ok"),
                        "cases": (par.get("negctls") or {}).get("cases")},
        })
        req(pok, f"parity block invalid: {perr}")

    meas = rec.get("measure")
    if not isinstance(meas, dict):
        errs.append("measure block missing")
    else:
        mok, merr = validate_measure_receipt_obj({
            "ok": meas.get("ok"), "mode": "measure", "setup_s": meas.get("setup_s"),
            "threads": meas.get("threads"), "mixed_family_guards": rec.get("mixed_family_guards"),
            "load_s": meas.get("load_s"), "prefill": meas.get("prefill"), "decode": meas.get("decode"),
            "h2d_bytes": meas.get("h2d_bytes"), "expert_blobs": eb,
            "cache": meas.get("cache"), "comparison": meas.get("comparison"),
        })
        req(mok, f"measure block invalid: {merr}")
    # mixed_family_guards top-level complete (incl. attach-time v8 policy booleans)
    mg = rec.get("mixed_family_guards")
    mg_ok, mg_err = validate_mixed_family_guards_obj(mg, "mixed_family_guards")
    if not mg_ok:
        errs.append(mg_err)

    nc = rec.get("fail_closed_negctls")
    if not isinstance(nc, dict):
        errs.append("fail_closed_negctls missing")
    else:
        req(nc.get("ok") is True, "fail_closed_negctls.ok must be true")
        req(nc.get("all_rc1") is True, "fail_closed_negctls.all_rc1 must be true")
        rt, pl = nc.get("runtime"), nc.get("planted")
        req(isinstance(rt, list) and len(rt) == len(RUNTIME_NEGCTLS) and
            all(isinstance(x, dict) and x.get("ok") is True and x.get("name") in RUNTIME_NEGCTLS for x in rt),
            "runtime negctls invalid")
        req(isinstance(rt, list) and {x.get("name") for x in rt if isinstance(x, dict)} == set(RUNTIME_NEGCTLS),
            "runtime negctl names incomplete")
        req(isinstance(pl, list) and len(pl) == len(PLANTED_NEGCTLS) and
            all(isinstance(x, dict) and x.get("rc") == 1 and x.get("ok") is True and
                x.get("name") in PLANTED_NEGCTLS for x in pl), "planted negctls not all rc=1/named")
        req(isinstance(pl, list) and {x.get("name") for x in pl if isinstance(x, dict)} == set(PLANTED_NEGCTLS),
            "planted negctl names incomplete")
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
        req(pv.get("script_sha256") == (sha256_file(HERE / "exl3_expert_offload_port_r2_prereg.py")
                                        if (HERE / "exl3_expert_offload_port_r2_prereg.py").is_file() else None),
            "prevalidation.script_sha256 != live driver sha256")
        req(pv.get("prereg_sha256") == (sha256_file(PREREG) if PREREG.is_file() else None),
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
            req(hc.get("probe_sha256") == (sha256_file(HERE / "exl3_expert_offload_port_r2_probe.cu")
                                           if (HERE / "exl3_expert_offload_port_r2_probe.cu").is_file() else None),
                "hipcc_compile_only.probe_sha256 != live .cu probe sha256")
            req(isinstance(hc.get("kit"), str) and bool(hc.get("kit")), "hipcc_compile_only.kit missing")
            req(hc.get("offload_arch") == "gfx1151", "hipcc_compile_only.offload_arch must be gfx1151")
            req(hc.get("mode") == "compile_only_fsyntax_only",
                "hipcc_compile_only.mode must be compile_only_fsyntax_only")
        sdk = pv.get("sdk_fields")
        if not isinstance(sdk, dict):
            errs.append("prevalidation.sdk_fields missing")
        else:
            req(bool(sdk.get("sdk_root")) and bool(sdk.get("hipcc")) and bool(sdk.get("hipcc_version")),
                "sdk_fields sdk_root/hipcc/hipcc_version missing")
            req(bool(sdk.get("libhipblas_soname")) and bool(sdk.get("libhipblas_realpath")),
                "sdk_fields libhipblas identity missing")
            req(sdk.get("source_prep_root_consistent") is True,
                "sdk_fields.source_prep_root_consistent must be true")
            nr = sdk.get("negctl_runtime_resolved_libhipblas") or {}
            req(isinstance(nr, dict) and nr.get("ok") is True, "sdk_fields libhipblas negctl not ok")
            req(nr.get("under_sdk_root") is True and nr.get("not_under_opt_rocm") is True and
                nr.get("soname_matches") is True,
                "sdk_fields libhipblas negctl root/opt/soname flags invalid")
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
        gb = gg.get("gpu_busy_pct") or {}
        mean = gb.get("mean") if isinstance(gb, dict) else None
        req(_num(mean) and float(mean) >= GPU_FLOOR_PCT,
            f"gpu_gate_receipt.gpu_busy_pct.mean {mean!r} < floor {GPU_FLOOR_PCT}")
        ar = gg.get("gpu_active_ratio")
        req(_num(ar) and float(ar) >= GPU_ACTIVE_RATIO_MIN,
            f"gpu_gate_receipt.gpu_active_ratio {ar!r} < {GPU_ACTIVE_RATIO_MIN}")
        flags = gg.get("flags") or []
        req(isinstance(flags, list) and "LOW_GPU_UTIL" not in flags and "NO_GPU_SENSOR" not in flags and
            "LOW_GPU_ACTIVE_RATIO" not in flags, "gpu_gate_receipt bad flags")
    req(rec.get("isolation_verified") is True, "isolation_verified must be true")
    iso = rec.get("isolation")
    if not isinstance(iso, dict):
        errs.append("isolation block missing")
    else:
        req(iso.get("driver_owned") is True and iso.get("phase_scope") == "measure_only",
            "isolation driver_owned/phase_scope invalid")
        for k in ("isolation_verified", "cleanup_verified", "hud_paused", "hud_restored", "targets_clear"):
            req(iso.get(k) is True, f"isolation {k} must be true")
        for k in ("enter_rc", "status_rc", "hud_stop_rc", "exit_rc", "hud_start_rc"):
            req(iso.get(k) == 0, f"isolation {k} must be 0: {iso.get(k)!r}")
        req(isinstance(iso.get("stopped_services"), list), "isolation stopped_services invalid")
        psi_iso = iso.get("psi_max")
        req(_num(psi_iso) and 0.0 <= float(psi_iso) <= PSI_ABORT, "isolation psi_max outside 0..5")
        req(bool(iso.get("window_ack")), "isolation window_ack missing")
        req(bool(iso.get("utc")), "isolation utc missing")
    req(rec.get("outer_gpu_gate_receipt") == f"{EXPECTED_GATE}--driver-all.json",
        "outer_gpu_gate_receipt name mismatch")
    req(rec.get("outer_gpu_gate_receipt_role") ==
        "non_measured_outer_wrapper_build_plus_measure_not_floor_gated",
        "outer_gpu_gate_receipt_role mismatch")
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
        "expected_fixture": {"sha256": EXPECTED_FIXTURE_SHA256, "bytes": EXPECTED_FIXTURE_BYTES,
                             "model_config": dict(EXPECTED_MODEL_CONFIG)},
        "fixed_config": dict(FIXED_CONFIG),
        "expected_blobs": EXPECTED_BLOBS,
        "expected_h2d_bytes": expected_h2d_bytes(EXPECTED_BLOBS),
        "cache_config": dict(CACHE_CONFIG),
        "runtime_negctls": list(RUNTIME_NEGCTLS),
        "planted_negctls": list(PLANTED_NEGCTLS),
        "expected_binaries": list(EXPECTED_BINARIES),
        "baseline_files": list(BASELINE_FILES),
        "arms": ["resident", "staged", "cached"],
        "upstream_refs": ["vcruz305/exllamav3-amd README.strix-halo.md @e00ee9e2a (MIT)",
                          "turboderp-org/exllamav3 master @4a6d9e225 (MIT)",
                          "CarouselAether/rocm_exl3 (commit unresolved locally; pending PA GO; no source copied)"],
        "no_real_weights": True, "no_downloads": True,
        "commands": {
            "fixture": "python3 tools/exl3_expert_offload_port_r2.py --phase fixture --out <pack.exl3pack>",
            "select": "python3 tools/exl3_expert_offload_port_r2.py --phase select --pack <pack.exl3pack> --out <subset.json>",
            "parity": "python3 tools/exl3_expert_offload_port_r2.py --phase parity --pack <pack> --probe <probe-bin> --workdir <work> --gate-out <gate-out>",
            "measure": "python3 tools/exl3_expert_offload_port_r2.py --phase measure --pack <pack> --probe <probe-bin> --workdir <work> --receipt <measure.json>",
            "gate": "python3 tools/exl3_expert_offload_port_r2.py --phase gate --receipt <aggregate.json>",
            "driver": "python3 tools/exl3_expert_offload_port_r2_prereg.py --window-ack <GO-id> --stage all --gate-out <gate-out>",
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
                "ok": sub == {**sub2, "utc": sub.get("utc")} and sub["pack_sha256"] == EXPECTED_FIXTURE_SHA256 and
                      len(sub["expert_blobs"]) == 8,
                "pack": str(pack), "pack_sha256": sub["pack_sha256"],
                "family": sub["family"], "mixed_rate": sub["mixed_rate"],
                "expert_blobs": sub["expert_blobs"], "expected_h2d_bytes": sub["expected_h2d_bytes"],
            }
        except Exception as e:
            plan["selection_probe"] = {"ok": False, "error": str(e)}
    return plan


# ------------------------------------------------------------------------------------------------
def phase_fixture(a) -> int:
    out = pathlib.Path(a.out or (pathlib.Path(a.workdir or ".") / "qfn_attach_fixture.exl3pack"))
    out.parent.mkdir(parents=True, exist_ok=True)
    info = make_fixture(out)
    qsum = Q.validate_qfn_pack(out)
    rec = {"ok": info["sha256"] == EXPECTED_FIXTURE_SHA256 and info["bytes"] == EXPECTED_FIXTURE_BYTES,
           "phase": "fixture", **{k: v for k, v in info.items() if k != "config"},
           "qfn_validation": qsum["validation"], "family": qsum["family"],
           "expert_layers": qsum["expert_layers"], "experts": qsum["experts"],
           "no_real_weights": True}
    print(json.dumps(rec, sort_keys=True))
    return 0 if rec["ok"] else 1


def phase_select(a) -> int:
    rec = {"kind": "exl3_expert_offload_port_r2_select", "gate": EXPECTED_GATE, "ok": False, "utc": now_z()}
    try:
        pack = pathlib.Path(a.pack) if a.pack else None
        if pack is None:
            raise X.PackError("--pack required")
        sub = select_subset(pack)
        rec.update({"ok": sub["pack_sha256"] == EXPECTED_FIXTURE_SHA256, **sub})
    except Exception as e:
        rec["error"] = str(e)
    if a.out:
        p = pathlib.Path(a.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(rec, indent=1, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps(rec, sort_keys=True))
    return 0 if rec["ok"] else 1


def _run_probe(probe, mode, pack, workdir, receipt, timeout=900):
    cmd = [str(probe), "--mode", mode, "--pack", str(pack), "--workdir", str(workdir),
           "--receipt", str(receipt)]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    return p.returncode, (p.stdout or "") + (p.stderr or ""), cmd


def phase_parity(a) -> int:
    gate_out = pathlib.Path(a.gate_out or a.workdir or ".")
    gate_out.mkdir(parents=True, exist_ok=True)
    receipt_path = pathlib.Path(a.receipt) if a.receipt else gate_out / "exl3_expert_offload_port_r2_parity.json"
    rec = {"kind": "exl3_expert_offload_port_r2_parity", "gate": EXPECTED_GATE, "ok": False, "utc": now_z()}
    try:
        pack = pathlib.Path(a.pack)
        sub = select_subset(pack)
        work = pathlib.Path(a.workdir or ".")
        work.mkdir(parents=True, exist_ok=True)
        probe = pathlib.Path(a.probe)
        if not probe.is_file():
            raise X.PackError(f"probe binary not found: {probe}")
        raw_path = gate_out / "exl3_expert_offload_port_r2_probe_parity_raw.json"
        rc, log, cmd = _run_probe(probe, "parity", pack, work, raw_path, 600)
        (gate_out / "parity_probe.log").write_text(log)
        raw = {}
        try:
            raw = json.loads(raw_path.read_text())
        except Exception:
            raw = {}
        raw["mode"] = "parity"
        if isinstance(raw.get("parity"), dict):
            raw["ok"] = bool(raw.get("ok") is True and raw.get("failed") == 0 and raw.get("error") in ("", None))
        vok, verr = validate_parity_receipt_obj(raw)
        # map probe raw into phase receipt blocks matching aggregate schema
        par_block = dict(raw.get("parity") or {})
        par_block["ok"] = bool(par_block.get("ok") is True and vok)
        rec.update({
            "ok": bool(rc == 0 and raw.get("ok") is True and vok),
            "rc": rc, "probe_rc": rc, "probe_error": raw.get("error", ""),
            "setup_s": raw.get("setup_s"), "threads": raw.get("threads"),
            "model_config": sub["model_config"], "pack_sha256": sub["pack_sha256"],
            "expert_blobs": raw.get("expert_blobs"),
            "mixed_family_guards": raw.get("mixed_family_guards"),
            "parity": {
                "ok": bool(par_block.get("ok") is True),
                "setup_s": raw.get("setup_s"), "threads": raw.get("threads"),
                "negctls": raw.get("negctls"),
                "parity_block": par_block,
                "dequant_max_rel": par_block.get("dequant_max_rel"),
                "gemm_max_rel": par_block.get("gemm_max_rel"),
                "cross_arm_max_rel": par_block.get("cross_arm_max_rel"),
                "cached_max_rel": par_block.get("cached_max_rel"),
                "cache_parity_hits": par_block.get("cache_parity_hits"),
                "cache_parity_misses": par_block.get("cache_parity_misses"),
                "cache_parity_evictions": par_block.get("cache_parity_evictions"),
                "cache_parity_h2d_bytes": par_block.get("cache_parity_h2d_bytes"),
                "cache_eviction_hits": par_block.get("cache_eviction_hits"),
                "cache_eviction_misses": par_block.get("cache_eviction_misses"),
                "cache_eviction_evictions": par_block.get("cache_eviction_evictions"),
                "cache_eviction_h2d_bytes": par_block.get("cache_eviction_h2d_bytes"),
                "cache_exact_hits": par_block.get("cache_exact_hits"),
                "cache_exact_misses": par_block.get("cache_exact_misses"),
                "cache_exact_evictions": par_block.get("cache_exact_evictions"),
                "cache_exact_h2d_bytes": par_block.get("cache_exact_h2d_bytes"),
            },
            "validation_errors": verr,
        })
    except Exception as e:
        rec["error"] = str(e)
        rec["validation_errors"] = str(e)
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.write_text(json.dumps(rec, indent=1, sort_keys=True, allow_nan=False) + "\n")
    print(f"PARITY {'OK' if rec['ok'] else 'FAIL'}: {rec.get('error', '')} {rec.get('validation_errors', '')}")
    return 0 if rec["ok"] else 1


def phase_measure(a) -> int:
    gate_out = pathlib.Path(a.gate_out or a.workdir or ".")
    gate_out.mkdir(parents=True, exist_ok=True)
    receipt_path = pathlib.Path(a.receipt) if a.receipt else gate_out / "exl3_expert_offload_port_r2_measure.json"
    rec = {"kind": "exl3_expert_offload_port_r2_measure", "gate": EXPECTED_GATE, "mode": "MEASURE",
           "ok": False, "utc": now_z()}
    try:
        if a.require_isolated and __import__("os").environ.get("EXL3_OFFLOAD_ISOLATED") != "1":
            raise X.PackError("measure phase requires driver-owned isolation marker EXL3_OFFLOAD_ISOLATED=1")
        pack = pathlib.Path(a.pack)
        sub = select_subset(pack)
        work = pathlib.Path(a.workdir or ".")
        work.mkdir(parents=True, exist_ok=True)
        probe = pathlib.Path(a.probe)
        if not probe.is_file():
            raise X.PackError(f"probe binary not found: {probe}")
        raw_path = gate_out / "exl3_expert_offload_port_r2_probe_measure_raw.json"
        rc, log, cmd = _run_probe(probe, "measure", pack, work, raw_path, 900)
        (gate_out / "measure_probe.log").write_text(log)
        raw = {}
        try:
            raw = json.loads(raw_path.read_text())
        except Exception:
            raw = {}
        raw["mode"] = "measure"
        vok, verr = validate_measure_receipt_obj(raw)
        rec.update({
            "ok": bool(rc == 0 and raw.get("ok") is True and vok),
            "probe_rc": rc, "probe_error": raw.get("error", ""),
            "setup_s": raw.get("setup_s"), "threads": raw.get("threads"),
            "model_config": sub["model_config"], "pack_sha256": sub["pack_sha256"],
            "fixed_config": sub["fixed_config"], "expert_blobs": raw.get("expert_blobs"),
            "mixed_family_guards": raw.get("mixed_family_guards"),
            "load_s": raw.get("load_s"), "prefill": raw.get("prefill"), "decode": raw.get("decode"),
            "h2d_bytes": raw.get("h2d_bytes"), "cache": raw.get("cache"),
            "comparison": raw.get("comparison"), "validation_errors": verr,
            "raw_receipt": str(raw_path),
        })
    except Exception as e:
        rec["error"] = str(e)
        rec["validation_errors"] = str(e)
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.write_text(json.dumps(rec, indent=1, sort_keys=True, allow_nan=False) + "\n")
    print(f"MEASURE {'OK' if rec['ok'] else 'FAIL'}: {rec.get('error', '')} {rec.get('validation_errors', '')}")
    return 0 if rec["ok"] else 1


def phase_gate(a) -> int:
    path = pathlib.Path(a.receipt) if a.receipt else pathlib.Path(a.gate_out or ".") / \
        f"{EXPECTED_GATE}-gate-receipt.json"
    try:
        rec = json.loads(path.read_text())
    except Exception as e:
        print(f"GATE FAIL: cannot read receipt {path}: {e}", file=sys.stderr)
        return 1
    ok, msg = validate_gate_receipt_obj(rec, check_prereg=True)
    print(f"GATE {'PASS' if ok else 'FAIL'} receipt={path} {msg}")
    return 0 if ok else 1


def phase_prevalidate(a) -> int:
    import copy
    from test_exl3_expert_offload_port_r2 import good_receipt
    checks = []
    ok_all = True
    def add(name, ok, detail=""):
        nonlocal ok_all
        checks.append({"name": name, "ok": bool(ok), "detail": detail})
        if not ok:
            ok_all = False
    plan = dry_run_plan()
    add("dry_run_plan", plan["gate"] == EXPECTED_GATE and
        plan["thresholds"]["dequant_max_rel"] == 1e-3 and plan["thresholds"]["gemm_max_rel"] == 2e-2 and
        plan["thresholds"]["cross_arm_max_rel"] == 2e-2, "")
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="exl3_offload_prev_"))
    try:
        p1, p2 = tmp / "a.exl3pack", tmp / "b.exl3pack"
        i1 = make_fixture(p1)
        i2 = make_fixture(p2)
        qsum = Q.validate_qfn_pack(p1)
        sub = select_subset(p1)
        add("fixture_deterministic", i1["sha256"] == i2["sha256"] == EXPECTED_FIXTURE_SHA256 and
            p1.read_bytes() == p2.read_bytes() and qsum["family"] == "qwen4exp" and
            sub["mixed_rate"] is True and len(sub["expert_blobs"]) == 8, f"sha={i1['sha256'][:16]}")
        g = good_receipt()
        gok, gerr = validate_gate_receipt_obj(g, check_prereg=True)
        add("receipt_roundtrip_valid", gok, gerr[:200])
        # boundary values accepted (falsy-zero safe)
        bz = copy.deepcopy(g)
        bz["parity"]["parity_block"]["dequant_max_rel"] = 1e-3
        bz["parity"]["parity_block"]["gemm_max_rel"] = 2e-2
        bz["parity"]["parity_block"]["cross_arm_max_rel"] = 2e-2
        for r in bz["parity"]["parity_block"]["rows_detail"]:
            r["dequant_rel"] = 1e-3
            r["gemm_rel"] = 2e-2
            r["cross_arm_rel"] = 2e-2
        add("receipt_threshold_boundary_valid", validate_gate_receipt_obj(bz)[0])
        z = copy.deepcopy(g)
        z["parity"]["parity_block"]["dequant_max_rel"] = 0.0
        z["parity"]["parity_block"]["gemm_max_rel"] = 0.0
        z["parity"]["parity_block"]["cross_arm_max_rel"] = 0.0
        for r in z["parity"]["parity_block"]["rows_detail"]:
            r["dequant_rel"] = 0.0; r["gemm_rel"] = 0.0; r["cross_arm_rel"] = 0.0
        add("receipt_zero_metrics_valid", validate_gate_receipt_obj(z)[0])
        # regression: measure probe mg lacks v8_* fields; driver must merge/complete from parity fail-closed
        par_mg = copy.deepcopy(g["mixed_family_guards"])
        meas_mg_incomplete = {k: v for k, v in par_mg.items() if not k.startswith("v8_")}
        merged_mg = merge_mixed_family_guards(par_mg, meas_mg_incomplete)
        gm = copy.deepcopy(g)
        gm["mixed_family_guards"] = merged_mg
        add("guard_merge_measure_missing_v8_valid",
            all(merged_mg.get(k) is True for k in ("v8_peer_refusal_nonempty", "v8_uniform_open_refused",
                                                   "v8_sized_open_allowed")) and
            validate_gate_receipt_obj(gm)[0])
        par_mg_missing = {k: v for k, v in meas_mg_incomplete.items()}
        try:
            merge_mixed_family_guards(par_mg_missing, meas_mg_incomplete)
            incomplete_refused = False
        except ValueError:
            incomplete_refused = True
        add("guard_merge_incomplete_fail_closed", incomplete_refused)
        meas_conflict = copy.deepcopy(par_mg)
        meas_conflict["peer_mode_refused"] = False
        try:
            merge_mixed_family_guards(par_mg, meas_conflict)
            conflict_refused = False
        except ValueError:
            conflict_refused = True
        add("guard_merge_conflict_fail_closed", conflict_refused)
        mutations = [
            ("cache_global_counter_wrong_phase_refused",
             lambda d: d["measure"]["prefill"]["cached"].update(
                 cache_hits=8192, cache_misses=0, cache_evictions=0, cache_lookups=8192)),
            ("cache_prefill_counter_in_decode_refused",
             lambda d: d["measure"]["decode"]["cached"].update(
                 cache_hits=1016, cache_misses=8, cache_evictions=0, cache_lookups=1024)),
            ("dequant_threshold_refused", lambda d: d["parity"]["parity_block"].update(dequant_max_rel=0.0011)),
            ("gemm_threshold_refused", lambda d: d["parity"]["parity_block"].update(gemm_max_rel=0.0201)),
            ("cross_arm_threshold_refused", lambda d: d["parity"]["parity_block"].update(cross_arm_max_rel=0.0201)),
            ("repeat_false_refused", lambda d: d["parity"]["parity_block"].update(repeat_bitwise=False)),
            ("cross_arm_bitwise_false_refused", lambda d: d["parity"]["parity_block"].update(cross_arm_bitwise=False)),
            ("dequant_once_false_refused", lambda d: d["parity"]["parity_block"].update(dequant_once=False)),
            ("parity_counters_refused", lambda d: d["parity"]["parity_block"].update(dequant_calls=47)),
            ("peer_guard_false_refused", lambda d: d["mixed_family_guards"].update(peer_mode_refused=False)),
            ("uniform_guard_false_refused", lambda d: d["mixed_family_guards"].update(uniform_cache_refused=False)),
            ("engine_staging_false_refused", lambda d: d["mixed_family_guards"].update(engine_staging_refused=False)),
            ("v8_peer_guard_missing_refused",
             lambda d: d["mixed_family_guards"].pop("v8_peer_refusal_nonempty")),
            ("v8_uniform_guard_missing_refused",
             lambda d: d["mixed_family_guards"].pop("v8_uniform_open_refused")),
            ("v8_sized_guard_missing_refused",
             lambda d: d["mixed_family_guards"].pop("v8_sized_open_allowed")),
            ("scheduled_cap_false_refused",
             lambda d: d["mixed_family_guards"]["scheduled_bounds"].update(staged_matrices=99)),
            ("prefill_h2d_refused", lambda d: d["measure"]["prefill"]["staged"].update(h2d_bytes_prefill=1)),
            ("decode_h2d_refused", lambda d: d["measure"]["decode"]["staged"].update(h2d_bytes_decode=1)),
            ("resident_h2d_load_refused", lambda d: d["measure"]["h2d_bytes"]["resident"].update(load=1)),
            ("resident_prefill_counters_refused",
             lambda d: d["measure"]["prefill"]["resident"].update(prefill_dequant_calls=1023)),
            ("staged_resolve_refused", lambda d: d["measure"]["decode"]["staged"].update(decode_resolve_calls=1)),
            ("load_s_zero_refused", lambda d: d["measure"]["load_s"].update(resident=0.0)),
            ("setup_s_zero_refused", lambda d: d["measure"].update(setup_s=0.0)),
            ("threads_zero_refused", lambda d: d["measure"].update(threads=0)),
            ("runtime_negctl_missing_refused", lambda d: d["fail_closed_negctls"].update(runtime=[])),
            ("planted_negctl_rc0_refused", lambda d: d["fail_closed_negctls"]["planted"][0].update(rc=0)),
            ("switches_refused", lambda d: d["switches"].update(registered=853)),
            ("doc_citations_refused", lambda d: d["doc_citations"].update({"pass": False})),
            ("admission_refused", lambda d: d["prevalidation"].update(admission_ready=False)),
            ("compile_mode_refused",
             lambda d: d["prevalidation"].update(compile_mode="lightweight_node3_prevalidation")),
            ("source_identity_stale_refused",
             lambda d: d["prevalidation"]["source_identity"].update(
                 {"tools/exl3_expert_offload_port_r2.py": "0" * 64})),
            ("binaries_missing_refused", lambda d: d["prevalidation"]["binaries"].popitem()),
            ("hipcc_missing_refused", lambda d: d["prevalidation"].pop("hipcc_compile_only")),
            ("hipcc_probe_sha_refused",
             lambda d: d["prevalidation"]["hipcc_compile_only"].update(probe_sha256="0" * 64)),
            ("hipcc_arch_refused",
             lambda d: d["prevalidation"]["hipcc_compile_only"].update(offload_arch="gfx90a")),
            ("sdk_missing_refused", lambda d: d["prevalidation"].pop("sdk_fields")),
            ("sdk_negctl_refused",
             lambda d: d["prevalidation"]["sdk_fields"]["negctl_runtime_resolved_libhipblas"].update(ok=False)),
            ("sdk_opt_refused",
             lambda d: d["prevalidation"]["sdk_fields"]["negctl_runtime_resolved_libhipblas"].update(
                 not_under_opt_rocm=False)),
            ("nan_metric_refused", lambda d: d["parity"]["parity_block"].update(dequant_max_rel=float("nan"))),
            ("negative_metric_refused", lambda d: d["parity"]["parity_block"].update(dequant_max_rel=-0.001)),
            ("inf_metric_refused", lambda d: d["parity"]["parity_block"].update(gemm_max_rel=float("inf"))),
            ("psi_refused", lambda d: d["gpu_gate_receipt"].update(psi_mem_avg10_max=6.0)),
            ("gpu_floor_refused", lambda d: d["gpu_gate_receipt"].update(gpu_busy_pct={"mean": 19.9})),
            ("gpu_active_ratio_refused", lambda d: d["gpu_gate_receipt"].update(gpu_active_ratio=0.49)),
            ("gpu_flag_refused", lambda d: d["gpu_gate_receipt"].update(flags=["LOW_GPU_UTIL"])),
            ("isolation_false_refused", lambda d: d["isolation"].update(cleanup_verified=False)),
            ("isolation_hud_refused", lambda d: d["isolation"].update(hud_restored=False)),
            ("isolation_rc_refused", lambda d: d["isolation"].update(exit_rc=1)),
            ("fixture_sha_refused", lambda d: d.update(pack_sha256="0" * 64)),
            ("expert_blobs_refused", lambda d: d["expert_blobs"][1].update(blob_bytes=1)),
            ("outer_wrong_refused", lambda d: d.update(outer_gpu_gate_receipt="wrong.json")),
        ]
        for name, mut in mutations:
            bad = copy.deepcopy(g)
            mut(bad)
            add(name, validate_gate_receipt_obj(bad)[0] is False)
        rc = subprocess.run([sys.executable, str(HERE / "exl3_expert_offload_port_r2.py"), "--phase", "select",
                             "--pack", str(tmp / "missing.exl3pack")], capture_output=True, text=True, timeout=60)
        add("missing_pack_refused", rc.returncode != 0)
        trunc = tmp / "trunc.exl3pack"
        trunc.write_bytes(p1.read_bytes()[:512])
        rc = subprocess.run([sys.executable, str(HERE / "exl3_expert_offload_port_r2.py"), "--phase", "select",
                             "--pack", str(trunc)], capture_output=True, text=True, timeout=60)
        add("truncated_pack_refused", rc.returncode != 0)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(json.dumps({"phase": "prevalidate", "ok": ok_all,
                      "failed": [c["name"] for c in checks if not c["ok"]], "checks": len(checks)},
                     sort_keys=True))
    return 0 if ok_all else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase", choices=["fixture", "select", "parity", "measure", "gate", "prevalidate", "dry-run"],
                    required=True)
    ap.add_argument("--pack", default="")
    ap.add_argument("--probe", default=str(ROOT / "tools" / "exl3_expert_offload_port_r2_probe"))
    ap.add_argument("--workdir", default="")
    ap.add_argument("--gate-out", default="")
    ap.add_argument("--receipt", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--require-isolated", action="store_true", default=True)
    a = ap.parse_args(argv)
    if a.phase == "dry-run":
        pack = pathlib.Path(a.pack) if a.pack else None
        plan = dry_run_plan(pack)
        if pack is None:
            tmp = pathlib.Path(tempfile.mkdtemp(prefix="exl3_offload_dry_"))
            try:
                p1 = tmp / "a.exl3pack"
                p2 = tmp / "b.exl3pack"
                i1 = make_fixture(p1)
                i2 = make_fixture(p2)
                qsum = Q.validate_qfn_pack(p1)
                sub = select_subset(p1)
                plan["fixture_probe"] = {
                    "ok": i1["sha256"] == i2["sha256"] == EXPECTED_FIXTURE_SHA256 and
                          qsum["family"] == "qwen4exp" and sub["mixed_rate"] is True,
                    "sha256": i1["sha256"], "bytes": i1["bytes"],
                    "deterministic": i1["sha256"] == i2["sha256"],
                    "expert_blobs": sub["expert_blobs"], "family": qsum["family"],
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
            print("parity requires --pack", file=sys.stderr); return 2
        return phase_parity(a)
    if a.phase == "measure":
        if not a.pack:
            print("measure requires --pack", file=sys.stderr); return 2
        return phase_measure(a)
    if a.phase == "prevalidate":
        return phase_prevalidate(a)
    return phase_gate(a)


if __name__ == "__main__":
    sys.exit(main())
