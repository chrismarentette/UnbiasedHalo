#!/usr/bin/env python3
"""Fixed-prompt real LFM3 prefill parity harness + frozen gate receipt validator (card 30685a).

Runs a frozen deterministic LFM3 forward (config layer_types: conv short-conv / full+sliding attention,
sandwich RMSNorm, gated MLP, lm_head) over the frozen fixed prompt token ids on an existing canonical W1
`lfm3_q4.exl3pack` (NO downloads) and compares:
  * dense-EXL3 arm: merged dense-EXL3 dispatch seam (loader host + scheduled blobs for attention/MLP roles,
    merged per-matrix dispatch seam for conv in_proj/out_proj and lm_head), dequant-once FP16 w16 + FP16
    activations, float32 accumulation;
  * dense/BF16 reference arm: plain reference forward over the same frozen graph with BF16-rounded weights
    (from the same dequantized matrices) and BF16-rounded activations, float32 accumulation.
Accept (frozen): finite logits on both arms, repeated dense-EXL3 run bitwise identical, and
token parity bit-identical OR logits max_rel <= 1e-3.  Independent numpy reference checks (`tools/exl3_ref.py`):
dumped w16 dequant max_rel <= 1e-3 (fp16 codebook) and final logits from the probe's hidden state via the
independently decoded lm_head max_rel <= 1e-2, plus probe fail-closed runtime negctls (exact frozen names).

Phases:
  select   : write deterministic graph manifest + fixed prompt/selection JSON
  parity   : select + run probe + independent reference checks + write parity receipt JSON
  gate     : build/validate the aggregate frozen gate receipt (falsy-zero safe, fail-closed)
  dry-run  : plan/thresholds/PREREG baseline hashes (with --pack also deterministic selection probe)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pathlib
import struct
import subprocess
import sys
import tempfile
import time

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import exl3_pack as X  # noqa: E402
import exl3_ref as R  # noqa: E402

DEFAULT_PACK_CANDIDATES = [
    "/home/ctmar/scratch/unbiased-halo/5d640a-path-a-prep/node2-gate/lfm3_q4.exl3pack",
    "/home/ctmar/scratch/unbiased-halo/270c54-exl3-quant/lfm3_q4.exl3pack",
]
EXPECTED_GATE = "exl3-lfm3-realprefill"
PREREG = ROOT / "docs" / "EXL3_LFM3_REALPREFILL_PARITY_PREREG.md"
DEQUANT_REL_TOL = 1e-3
GEMM_REL_TOL = 2e-2
LOGITS_REL_TOL = 1e-3
INDEPENDENT_WEIGHT_REL_TOL = 1e-3
INDEPENDENT_HEAD_REL_TOL = 1e-2
PSI_ABORT = 5.0
MEM_ABORT_GIB = 2.0
MAX_PROMPT_LEN = 64

# Frozen fixed prompt/context: LFM3 GPT-2 byte-level BPE ids for "The capital of France is" (LFM3-Omni-2B tokenizer).
FIXED_PROMPT_TEXT = "The capital of France is"
FIXED_PROMPT_IDS = [597, 5205, 302, 3980, 355]

RUNTIME_NEGCTLS = [
    "missing_pack", "truncated_pack", "bad_prompt_token", "missing_graph_file", "bad_eps",
    "layer_types_mismatch", "missing_dense_tensor", "missing_matrix", "non_finite_rejected",
    "token_parity_mismatch", "short_scheduled_blob", "missing_hooks", "null_activation_or_geometry",
]
PLANTED_NEGCTLS = [
    "STRATA_NEGCTL_EXL3_LFM3_REALPREFILL_ALLOW_NON_LFM3",
    "STRATA_NEGCTL_EXL3_LFM3_REALPREFILL_SKIP_LAYER_TYPES",
    "STRATA_NEGCTL_EXL3_LFM3_REALPREFILL_SKIP_SCHEDULED",
    "STRATA_NEGCTL_EXL3_LFM3_REALPREFILL_SKIP_FINITE",
]
BASELINE_FILES = [
    "tools/exl3_lfm3_realprefill_probe.cpp",
    "tools/exl3_lfm3_realprefill.py",
    "tools/exl3_lfm3_realprefill_phase.py",
    "tools/exl3_lfm3_realprefill_prereg.py",
    "tools/exl3_lfm3_realprefill_prevalidate.py",
    "tools/test_exl3_lfm3_realprefill.py",
]
THRESHOLDS = {
    "dequant_max_rel": DEQUANT_REL_TOL,
    "gemm_max_rel": GEMM_REL_TOL,
    "logits_rel": LOGITS_REL_TOL,
    "independent_weight_max_rel": INDEPENDENT_WEIGHT_REL_TOL,
    "independent_head_logits_rel": INDEPENDENT_HEAD_REL_TOL,
    "repeat_bitwise": True,
    "token_parity_or_logits_rel": True,
    "matrices_dequant_once": True,
    "negctls_all_refused": True,
    "switches_registered": 852,
    "switches_ceiling": 852,
    "new_env_switches_allowed": 0,
    "psi_mem_avg10_max": PSI_ABORT,
    "mem_available_min_gib": MEM_ABORT_GIB,
}
VALIDATOR_VERSION = "exl3-lfm3-realprefill-prevalidate-v1"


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


def resolve_default_pack() -> pathlib.Path:
    for p in DEFAULT_PACK_CANDIDATES:
        pp = pathlib.Path(p)
        if pp.is_file():
            return pp
    return pathlib.Path(DEFAULT_PACK_CANDIDATES[0])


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


def get_geometry(cfg: dict) -> dict:
    H = int(cfg.get("hidden_size") or 0)
    F = int(cfg.get("intermediate_size") or 0)
    nh = int(cfg.get("num_attention_heads") or 0)
    nkv = int(cfg.get("num_key_value_heads") or nh)
    hd = int(cfg.get("head_dim") or (H // nh if nh else 0))
    return {"n_embd": H, "q_dim": nh * hd, "kv_dim": nkv * hd, "n_ff": F, "num_hidden_layers":
            int(cfg.get("num_hidden_layers") or 0), "num_attention_heads": nh,
            "num_key_value_heads": nkv, "head_dim": hd, "vocab_size": int(cfg.get("vocab_size") or 0)}


def extract_graph(cfg: dict) -> dict:
    """Strict frozen LFM3 graph extraction from the pack's embedded config (fail-closed)."""
    if not isinstance(cfg, dict) or cfg.get("model_type") != "lfm3":
        raise X.PackError(f"pack model_type is not lfm3: {cfg.get('model_type')!r}")
    geom = get_geometry(cfg)
    for k in ("n_embd", "n_ff", "num_hidden_layers", "num_attention_heads", "num_key_value_heads",
              "head_dim", "vocab_size"):
        if not _int_pos(geom[k]):
            raise X.PackError(f"invalid LFM3 geometry {k}={geom[k]!r}")
    for k in ("n_embd", "q_dim", "kv_dim", "n_ff"):
        if geom[k] % 128 != 0:
            raise X.PackError(f"LFM3 dense axis {k}={geom[k]} is not a multiple of 128")
    layer_types = cfg.get("layer_types")
    if (not isinstance(layer_types, list) or len(layer_types) != geom["num_hidden_layers"] or
            any(t not in ("conv", "full_attention", "sliding_attention") for t in layer_types)):
        raise X.PackError("invalid/missing LFM3 layer_types")
    eps = cfg.get("norm_eps")
    if not _num(eps) or float(eps) <= 0.0:
        raise X.PackError(f"invalid norm_eps {eps!r}")
    if cfg.get("conv_L_cache", 7) != 7:
        raise X.PackError(f"unsupported conv_L_cache {cfg.get('conv_L_cache')!r} (frozen graph requires 7)")
    if cfg.get("sliding_window", 256) != 256:
        raise X.PackError(f"unsupported sliding_window {cfg.get('sliding_window')!r} (frozen graph requires 256)")
    rp = cfg.get("rope_parameters") or {}
    if not isinstance(rp, dict):
        raise X.PackError("rope_parameters must be an object")
    full = rp.get("full_attention") or {}
    sliding = rp.get("sliding_attention") or {}
    if not isinstance(full, dict) or not isinstance(sliding, dict):
        raise X.PackError("rope_parameters entries must be objects")
    theta_full = float(full.get("rope_theta", 1e6))
    partial_full = float(full.get("partial_rotary_factor", 0.5))
    theta_sl = float(sliding.get("rope_theta", 1e4))
    partial_sl = float(sliding.get("partial_rotary_factor", 1.0))
    for v in (theta_full, partial_full, theta_sl, partial_sl):
        if not _num(v) or v <= 0.0:
            raise X.PackError("invalid rope_parameters values")
    if partial_full > 1.0 or partial_sl > 1.0:
        raise X.PackError("partial_rotary_factor must be <= 1.0")
    for pid in FIXED_PROMPT_IDS:
        if not (0 <= pid < geom["vocab_size"]):
            raise X.PackError(f"fixed prompt token {pid} outside vocab {geom['vocab_size']}")
    return {
        "prompt": list(FIXED_PROMPT_IDS), "n_layers": geom["num_hidden_layers"], "hidden_size": geom["n_embd"],
        "vocab_size": geom["vocab_size"], "eps": float(eps), "conv_l_cache": 7, "sliding_window": 256,
        "layer_types": list(layer_types), "rope_full_theta": theta_full, "rope_full_partial": partial_full,
        "rope_sliding_theta": theta_sl, "rope_sliding_partial": partial_sl, "geometry": geom,
    }


def graph_manifest_text(g: dict) -> str:
    return "\n".join([
        "# frozen LFM3 real-prefill graph manifest (card 30685a)",
        "prompt " + " ".join(str(i) for i in g["prompt"]),
        f"n_layers {g['n_layers']}",
        f"hidden_size {g['hidden_size']}",
        f"vocab_size {g['vocab_size']}",
        f"eps {repr(float(g['eps']))}",
        f"conv_l_cache {g['conv_l_cache']}",
        f"sliding_window {g['sliding_window']}",
        "layer_types " + " ".join(g["layer_types"]),
        f"rope_full_theta {repr(float(g['rope_full_theta']))}",
        f"rope_full_partial {repr(float(g['rope_full_partial']))}",
        f"rope_sliding_theta {repr(float(g['rope_sliding_theta']))}",
        f"rope_sliding_partial {repr(float(g['rope_sliding_partial']))}",
    ]) + "\n"


def expected_matrices(g: dict) -> list[str]:
    geom = g["geometry"]
    H, F, V = geom["n_embd"], geom["n_ff"], geom["vocab_size"]
    Q, KV = geom["q_dim"], geom["kv_dim"]
    out: list[str] = []
    for il, lt in enumerate(g["layer_types"]):
        p = f"model.layers.{il}."
        if lt == "conv":
            out += [p + "conv.in_proj", p + "conv.out_proj"]
        else:
            out += [p + "self_attn.q_proj", p + "self_attn.k_proj", p + "self_attn.v_proj", p + "self_attn.o_proj"]
        out += [p + "feed_forward.w1", p + "feed_forward.w3", p + "feed_forward.w2"]
    out.append("lm_head")
    # deterministic bounded dump subset (independent numpy dequant checks): first MLP gate/down + first attn q
    dumps: list[str] = []
    for il, lt in enumerate(g["layer_types"]):
        p = f"model.layers.{il}."
        if p + "feed_forward.w1" in out and len(dumps) < 1:
            dumps.append(p + "feed_forward.w1")
        if lt != "conv" and p + "self_attn.q_proj" in out and len(dumps) < 2:
            dumps.append(p + "self_attn.q_proj")
    for name in out:
        if name.endswith("feed_forward.w2") and name not in dumps and len(dumps) < 3:
            dumps.append(name)
            break
    return out, dumps


def select_pack(pack: pathlib.Path) -> dict:
    if not pack.is_file():
        raise X.PackError(f"canonical pack not found: {pack}")
    pf = X.PackFile(pack, validate=True)
    g = extract_graph(pf.model_config or {})
    expected, dumps = expected_matrices(g)
    missing = [n for n in expected if n not in pf.matrices]
    if missing:
        raise X.PackError(f"pack missing expected LFM3 EXL3 matrices: {missing[:8]}")
    shape_err = []
    geom = g["geometry"]
    for name in expected:
        m = pf.matrices[name]
        if m.get("k2") % 2 != 0:
            shape_err.append(f"{name}: half-step k2")
    if shape_err:
        raise X.PackError("half-step matrices refused: " + "; ".join(shape_err[:4]))
    return {
        "gate": EXPECTED_GATE, "pack": str(pack), "pack_bytes": pack.stat().st_size,
        "pack_sha256": sha256_file(pack), "utc": now_z(), "graph": g,
        "model_config": {"model_type": "lfm3", "n_embd": geom["n_embd"], "q_dim": geom["q_dim"],
                         "kv_dim": geom["kv_dim"], "n_ff": geom["n_ff"],
                         "num_hidden_layers": geom["num_hidden_layers"]},
        "fixed_prompt": {"text": FIXED_PROMPT_TEXT, "ids": list(FIXED_PROMPT_IDS),
                         "length": len(FIXED_PROMPT_IDS),
                         "sha256": sha256_bytes(json.dumps(FIXED_PROMPT_IDS).encode())},
        "expected_matrices": expected, "expected_matrix_count": len(expected),
        "dump_names": dumps, "matrix_count_in_pack": len(pf.matrices),
    }


def _bf16_bytes_from_f32(arr) -> bytes:
    import numpy as np
    u = np.asarray(arr, dtype=np.float32).view(np.uint32).astype(np.uint64)
    lsb = (u >> np.uint64(16)) & np.uint64(1)
    out = ((u + np.uint64(0x7FFF) + lsb) >> np.uint64(16)).astype(np.uint16)
    return out.tobytes()


def make_realprefill_fixture(out_dir: pathlib.Path, seed: int = 1234, vocab: int = 8192) -> dict:
    """Finite synthetic canonical LFM3 fixture (small dims, fixed prompt ids in vocab) for node3 prevalidation."""
    import numpy as np
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    H, F, V, NH, NKV, HD, L = 128, 128, vocab, 1, 1, 128, 2
    tensors: list[tuple[str, str, list[int], bytes]] = []

    def add_dense(name: str, dtype: str, shape: list[int], arr) -> None:
        a = np.asarray(arr)
        if dtype == "F32":
            data = a.astype(np.float32).tobytes()
        elif dtype == "F16":
            data = a.astype(np.float16).tobytes()
        elif dtype == "BF16":
            data = _bf16_bytes_from_f32(a.astype(np.float32))
        else:
            raise ValueError(dtype)
        assert len(data) == int(np.prod(shape)) * (4 if dtype == "F32" else 2)
        tensors.append((name, dtype, shape, data))

    def add_matrix(base: str, k: int, n: int, K: int = 4, cb: int = X.CB_MUL1) -> None:
        k2 = 2 * K
        suh = (rng.uniform(0.004, 0.02, size=k) * np.where(rng.random(k) < 0.5, -1, 1)).astype(np.float16).view("<u2")
        svh = (rng.uniform(0.6, 1.2, size=n) * np.where(rng.random(n) < 0.5, -1, 1)).astype(np.float16).view("<u2")
        tr = rng.integers(0, 65536, size=(k // 16, n // 16, 8 * k2), dtype=np.uint16)
        tensors.append((base + ".suh", "F16", [k], suh.tobytes()))
        tensors.append((base + ".svh", "F16", [n], svh.tobytes()))
        tensors.append((base + ".trellis", "I16", [k // 16, n // 16, 8 * k2], tr.astype("<i2").tobytes()))
        tensors.append((base + ".mul1", "I32", [], struct.pack("<I", X.MUL1_MULT)))

    add_dense("model.embed_tokens.weight", "BF16", [V, H], rng.normal(0.0, 0.02, size=(V, H)))
    add_dense("model.embedding_norm.weight", "F16", [H], np.ones(H))
    add_dense("model.rotary_emb.inv_freq", "F32", [HD // 2], np.ones(HD // 2))
    for i in range(L):
        p = f"model.layers.{i}"
        for norm in ("operator_norm.weight", "ffn_norm.weight", "post_operator_norm.weight", "post_ffn_norm.weight"):
            add_dense(f"{p}.{norm}", "F16", [H], np.ones(H))
        add_matrix(f"{p}.feed_forward.w1", H, F)
        add_matrix(f"{p}.feed_forward.w3", H, F)
        add_matrix(f"{p}.feed_forward.w2", F, H)
        add_dense(f"{p}.self_attn.q_norm.weight", "F16", [HD], np.ones(HD))
        add_dense(f"{p}.self_attn.k_norm.weight", "F16", [HD], np.ones(HD))
        add_dense(f"{p}.self_attn.gate_proj.weight", "BF16", [NH, H], rng.normal(0.0, 0.02, size=(NH, H)))
        if i == 0:
            add_matrix(f"{p}.conv.in_proj", H, 3 * H)
            add_matrix(f"{p}.conv.out_proj", H, H)
            add_dense(f"{p}.conv.conv.weight", "F32", [H, 1, 7], rng.normal(0.0, 0.01, size=(H, 1, 7)))
        else:
            add_matrix(f"{p}.self_attn.q_proj", H, NH * HD)
            add_matrix(f"{p}.self_attn.k_proj", H, NKV * HD)
            add_matrix(f"{p}.self_attn.v_proj", H, NKV * HD)
            add_matrix(f"{p}.self_attn.o_proj", NH * HD, H)
    add_matrix("lm_head", H, V)
    X.write_safetensors(out_dir / "model.safetensors", tensors, metadata={"format": "pt"})
    cfg = {
        "architectures": ["Lfm3ForCausalLM"], "model_type": "lfm3",
        "hidden_size": H, "intermediate_size": F, "num_hidden_layers": L,
        "num_attention_heads": NH, "num_key_value_heads": NKV, "head_dim": HD, "vocab_size": V,
        "max_position_embeddings": 128000, "initializer_range": 0.02, "norm_eps": 1e-5,
        "conv_L_cache": 7, "conv_bias": False, "use_sandwich_norm": True, "use_cache": True,
        "sliding_window": 256, "layer_types": ["conv", "full_attention"],
        "rope_parameters": {"full_attention": {"rope_type": "default", "rope_theta": 1e6,
                                               "partial_rotary_factor": 0.5},
                            "sliding_attention": {"rope_type": "default", "rope_theta": 1e4}},
        "bos_token_id": 124894, "eos_token_id": 124900, "pad_token_id": 124893,
        "tie_word_embeddings": False,
        "quantization_config": {"quant_method": "exl3", "version": "1.7.6", "bits": 4,
                                "head_bits": 6, "embed_bits": 16, "codebook": "mul1"},
    }
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n")
    tok = {"version": "1.0",
           "model": {"type": "BPE", "vocab": {}, "merges": [], "ignore_merges": True},
           "added_tokens": []}
    (out_dir / "tokenizer.json").write_text(json.dumps(tok, separators=(",", ":")) + "\n")
    (out_dir / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "TokenizersBackend"}) + "\n")
    return {"dir": str(out_dir), "config": cfg}


def build_fixture_pack(tmpdir: pathlib.Path, seed: int = 1234, vocab: int = 8192) -> pathlib.Path:
    ckpt = tmpdir / "ckpt"
    make_realprefill_fixture(ckpt, seed=seed, vocab=vocab)
    pack = tmpdir / "lfm3_realprefill_fixture.exl3pack"
    X.convert_checkpoint(ckpt, pack, config_file=ckpt / "config.json", tokenizer_file=ckpt / "tokenizer.json")
    return pack


def _matrix_ref_weight(pf, name: str):
    import numpy as np
    m = pf.matrices[name]
    blob = pf.read_matrix_blob(name)
    k, n, k2 = m["k"], m["n"], m["k2"]
    suh = np.frombuffer(blob[:2 * k], dtype="<f2")
    svh = np.frombuffer(blob[2 * k:2 * (k + n)], dtype="<f2")
    tr = np.frombuffer(blob[2 * (k + n):], dtype="<u2").reshape(k // 16, n // 16, 8 * k2)
    return m, R.weight(tr, suh, svh)


def phase_parity(a) -> int:
    import numpy as np
    gate_out = pathlib.Path(a.gate_out or a.workdir or ".")
    gate_out.mkdir(parents=True, exist_ok=True)
    work = pathlib.Path(a.workdir or gate_out / "work")
    work.mkdir(parents=True, exist_ok=True)
    receipt_path = pathlib.Path(a.receipt) if a.receipt else gate_out / "exl3_lfm3_realprefill_parity.json"
    rec = {"kind": "exl3_lfm3_realprefill_parity", "gate": EXPECTED_GATE, "ok": False, "utc": now_z()}
    rc = 1
    try:
        pack = pathlib.Path(a.pack) if a.pack else resolve_default_pack()
        sel = select_pack(pack)
        rec["pack"] = sel["pack"]
        rec["pack_sha256"] = sel["pack_sha256"]
        rec["model_config"] = sel["model_config"]
        rec["fixed_prompt"] = sel["fixed_prompt"]
        graph_text = graph_manifest_text(sel["graph"])
        graph_path = work / "graph.tsv"
        graph_path.write_text(graph_text)
        rec["graph_sha256"] = sha256_bytes(graph_text.encode())
        probe = pathlib.Path(a.probe)
        if not probe.is_file():
            raise X.PackError(f"probe binary not found: {probe}")
        probe_receipt_path = work / "probe_receipt.json"
        cmd = [str(probe), "--pack", str(pack), "--graph", str(graph_path), "--workdir", str(work),
               "--receipt", str(probe_receipt_path)]
        for name in sel["dump_names"]:
            cmd += ["--dump", name]
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=int(a.timeout))
        (gate_out / "probe.log").write_text((p.stdout or "") + (p.stderr or ""))
        prec = json.loads(probe_receipt_path.read_text()) if probe_receipt_path.is_file() else {}
        if p.returncode != 0 or prec.get("ok") is not True or prec.get("failed") != 0:
            raise X.PackError(f"probe failed rc={p.returncode}: {prec.get('error', '') or (p.stderr or '')[-300:]}")
        geom = sel["graph"]["geometry"]
        T = len(sel["fixed_prompt"]["ids"])
        V = geom["vocab_size"]
        logitsA = np.frombuffer(pathlib.Path(prec["logits_exl3_file"]).read_bytes(), dtype="<f4").reshape(T, V)
        logitsB = np.frombuffer(pathlib.Path(prec["logits_bf16_file"]).read_bytes(), dtype="<f4").reshape(T, V)
        logitsR = np.frombuffer(pathlib.Path(prec["logits_repeat_file"]).read_bytes(), dtype="<f4").reshape(T, V)
        hidden = np.frombuffer(pathlib.Path(prec["hidden_final_file"]).read_bytes(), dtype="<f4").reshape(T, geom["n_embd"])
        finiteA = bool(np.isfinite(logitsA).all())
        finiteB = bool(np.isfinite(logitsB).all())
        repeat_bitwise = (logitsA.tobytes() == logitsR.tobytes())
        tokA = [int(x) for x in np.argmax(logitsA, axis=1)]
        tokB = [int(x) for x in np.argmax(logitsB, axis=1)]
        tokens_parity = tokA == tokB
        tokens_recomputed_match = (tokA == [int(x) for x in prec.get("tokens_exl3", [])] and
                                   tokB == [int(x) for x in prec.get("tokens_bf16", [])])
        lrel = max_rel(logitsA, logitsB) if (finiteA and finiteB) else float("inf")
        lmax = float(np.max(np.abs(logitsA.astype(np.float64) - logitsB.astype(np.float64)))) if (finiteA and finiteB) else float("inf")
        accept = bool(tokens_parity or (math.isfinite(lrel) and lrel <= LOGITS_REL_TOL))
        accept_mode = "token_parity" if tokens_parity else ("logits_rel" if accept else "none")
        # independent numpy reference checks
        pf = X.PackFile(pack, validate=True)
        dumped = {d["name"]: pathlib.Path(d["w16_file"]) for d in prec.get("dump", [])}
        weight_rels = []
        for name, path in sorted(dumped.items()):
            m, ref = _matrix_ref_weight(pf, name)
            w16 = np.frombuffer(path.read_bytes(), dtype="<f2").astype(np.float64).reshape(m["n"], m["k"]).T
            weight_rels.append(max_rel(w16, ref))
        indep_weight_rel = max(weight_rels) if weight_rels else float("inf")
        m_head, ref_head = _matrix_ref_weight(pf, "lm_head")
        h16 = hidden.astype(np.float16).astype(np.float64)
        y_ref = h16 @ ref_head
        indep_head_rel = max_rel(logitsA, y_ref) if finiteA else float("inf")
        negs = (prec.get("negctls") or {})
        nruntime = negs.get("cases") or []
        neg_names = [e.get("name") for e in nruntime if isinstance(e, dict)]
        runtime_ok = (negs.get("ok") is True and len(nruntime) == len(RUNTIME_NEGCTLS) and
                      set(neg_names) == set(RUNTIME_NEGCTLS) and
                      all(isinstance(e, dict) and e.get("ok") is True for e in nruntime))
        expected_n = sel["expected_matrix_count"]
        counters_ok = (prec.get("matrices") == expected_n and prec.get("dequant_calls") == expected_n and
                       prec.get("gemm_calls") == expected_n)
        scheduled_ok = (isinstance(prec.get("scheduled_rows"), int) and prec["scheduled_rows"] > 0 and
                        prec["scheduled_rows"] <= int(prec.get("scheduled_matrices") or 0) <= 4)
        ok = bool(finiteA and finiteB and repeat_bitwise and accept and tokens_recomputed_match and
                  indep_weight_rel <= INDEPENDENT_WEIGHT_REL_TOL and indep_head_rel <= INDEPENDENT_HEAD_REL_TOL and
                  runtime_ok and counters_ok and scheduled_ok)
        prefill = {
            "ok": ok, "executed": True, "prompt_len": T, "vocab_size": V,
            "accept_mode": accept_mode, "token_parity": tokens_parity,
            "logits_rel": lrel if math.isfinite(lrel) else None,
            "logits_max_abs": lmax if math.isfinite(lmax) else None,
            "logits_rel_tol": LOGITS_REL_TOL,
            "finite_exl3": finiteA, "finite_bf16": finiteB, "repeat_bitwise": repeat_bitwise,
            "matrices": prec.get("matrices"), "dequant_calls": prec.get("dequant_calls"),
            "gemm_calls": prec.get("gemm_calls"), "scheduled_rows": prec.get("scheduled_rows"),
            "expected_matrices": expected_n,
            "independent_weight_max_rel": indep_weight_rel if math.isfinite(indep_weight_rel) else None,
            "independent_weight_tol": INDEPENDENT_WEIGHT_REL_TOL,
            "independent_dump_count": len(weight_rels),
            "independent_head_logits_rel": indep_head_rel if math.isfinite(indep_head_rel) else None,
            "independent_head_tol": INDEPENDENT_HEAD_REL_TOL,
            "probe_ok": prec.get("ok") is True, "probe_rc": p.returncode,
            "probe_checks": prec.get("checks"), "probe_failed": prec.get("failed"),
            "tokens_exl3": tokA, "tokens_bf16": tokB, "tokens_recomputed_match": tokens_recomputed_match,
            "dump_names": sorted(dumped),
            "probe_negctls": {"ok": runtime_ok, "runtime": nruntime},
        }
        rec.update({"ok": ok, "prefill": prefill})
        rc = 0 if ok else 1
    except Exception as e:
        rec["error"] = str(e)
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        receipt_path.write_text(json.dumps(rec, indent=1, sort_keys=True, allow_nan=False) + "\n")
    except Exception as e:
        rec["error"] = (rec.get("error", "") + f"; receipt serialize failed: {e}").strip("; ")
        rec["ok"] = False
        rc = 1
        receipt_path.write_text(json.dumps(rec, indent=1, sort_keys=True, default=str) + "\n")
    print(f"PARITY {'OK' if rec.get('ok') else 'FAIL'}: {rec.get('error', '') or rec.get('prefill', {}).get('accept_mode', '')}")
    return rc


def phase_select(a) -> int:
    pack = pathlib.Path(a.pack) if a.pack else resolve_default_pack()
    rec = {"kind": "exl3_lfm3_realprefill_select", "ok": False, "utc": now_z()}
    try:
        sel = select_pack(pack)
        rec.update({"ok": True, **sel})
    except Exception as e:
        rec["error"] = str(e)
    if a.out:
        p = pathlib.Path(a.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(rec, indent=1, sort_keys=True, allow_nan=False) + "\n")
        if a.graph_out:
            pathlib.Path(a.graph_out).parent.mkdir(parents=True, exist_ok=True)
            if rec["ok"]:
                pathlib.Path(a.graph_out).write_text(graph_manifest_text(rec["graph"]))
    print(json.dumps(rec, sort_keys=True))
    return 0 if rec["ok"] else 1


def dry_run_plan() -> dict:
    base = {rel: (sha256_file(ROOT / rel) if (ROOT / rel).is_file() else None) for rel in BASELINE_FILES}
    prereg_map = parse_prereg_frozen_hashes(PREREG)
    ok, errs = validate_baseline_hashes(prereg_map, base) if prereg_map else (False, ["PREREG missing/unparsed"])
    return {"gate": EXPECTED_GATE, "expected_gate": EXPECTED_GATE, "validator_version": VALIDATOR_VERSION,
            "thresholds": THRESHOLDS, "fixed_prompt": {"text": FIXED_PROMPT_TEXT, "ids": FIXED_PROMPT_IDS},
            "runtime_negctls": RUNTIME_NEGCTLS, "planted_negctls": PLANTED_NEGCTLS,
            "baseline_sha256": base, "prereg": {"path": str(PREREG), "sha256": sha256_file(PREREG) if PREREG.is_file() else None,
                                                "frozen_hashes_ok": ok, "errors": errs},
            "distinct_dense_exl3_vs_bf16_reference": True, "admission_ready": False}


def phase_dry_run(a) -> int:
    plan = dry_run_plan()
    if a.pack:
        try:
            sel = select_pack(pathlib.Path(a.pack))
            plan["selection_probe"] = {"ok": True, "pack_sha256": sel["pack_sha256"],
                                       "expected_matrix_count": sel["expected_matrix_count"],
                                       "dump_names": sel["dump_names"],
                                       "graph": sel["graph"]}
        except Exception as e:
            plan["selection_probe"] = {"ok": False, "error": str(e)}
    print(json.dumps(plan, indent=1, sort_keys=True))
    return 0 if plan["prereg"]["frozen_hashes_ok"] else 1


def parse_prereg_frozen_hashes(path: pathlib.Path) -> dict:
    if not path.is_file():
        return {}
    out = {}
    for line in path.read_text().splitlines():
        if not line.startswith("|"):
            continue
        parts = [c.strip().strip("`") for c in line.strip().strip("|").split("|")]
        if len(parts) == 2 and _hex64(parts[1]):
            out[parts[0]] = parts[1]
    return out


def validate_baseline_hashes(prereg_map: dict, base: dict):
    errs = []
    for rel in BASELINE_FILES:
        want = prereg_map.get(rel)
        if not want:
            errs.append(f"missing PREREG row for {rel}")
        elif base.get(rel) != want:
            errs.append(f"{rel} sha mismatch (prereg {want[:12]} actual {(base.get(rel) or 'none')[:12]})")
    extra = sorted(set(prereg_map) - set(BASELINE_FILES))
    if extra:
        errs.append(f"unexpected PREREG rows: {extra}")
    return not errs, errs


def _check_negctls(neg, require_planted=True):
    errs = []
    if not isinstance(neg, dict) or neg.get("ok") is not True:
        return ["negctls ok must be true"]
    rt = neg.get("runtime")
    if not isinstance(rt, list):
        errs.append("negctls.runtime must be a list")
    else:
        seen = {}
        for e in rt:
            if not isinstance(e, dict) or not isinstance(e.get("name"), str):
                errs.append("negctls.runtime entry invalid")
                continue
            if e.get("ok") is not True:
                errs.append(f"runtime negctl {e.get('name')} not ok")
            seen[e["name"]] = e.get("ok") is True
        for name in RUNTIME_NEGCTLS:
            if seen.get(name) is not True:
                errs.append(f"runtime negctl missing/not ok: {name}")
        extra = sorted(set(seen) - set(RUNTIME_NEGCTLS))
        if extra:
            errs.append(f"unknown runtime negctl names: {extra}")
    if require_planted:
        pl = neg.get("planted")
        if not isinstance(pl, list):
            errs.append("negctls.planted must be a list")
        else:
            seenp = {}
            for e in pl:
                if not isinstance(e, dict) or not isinstance(e.get("name"), str):
                    errs.append("negctls.planted entry invalid")
                    continue
                if e.get("rc") != 1 or e.get("ok") is not True:
                    errs.append(f"planted negctl {e.get('name')} rc/ok invalid")
                seenp[e["name"]] = (e.get("rc") == 1 and e.get("ok") is True)
            for name in PLANTED_NEGCTLS:
                if seenp.get(name) is not True:
                    errs.append(f"planted negctl missing/not rc1: {name}")
            extra = sorted(set(seenp) - set(PLANTED_NEGCTLS))
            if extra:
                errs.append(f"unknown planted negctl names: {extra}")
    return errs


def validate_gate_receipt_obj(rec, require_planted=True):
    errs = []
    if not isinstance(rec, dict):
        return False, ["receipt is not a JSON object"]
    if rec.get("ok") is not True or rec.get("gate") != EXPECTED_GATE:
        errs.append("ok/gate mismatch")
    cfg = rec.get("model_config")
    if not isinstance(cfg, dict) or cfg.get("model_type") != "lfm3":
        errs.append("model_config model_type lfm3 missing")
    else:
        for k in ("n_embd", "q_dim", "kv_dim", "n_ff", "num_hidden_layers"):
            if not _int_pos(cfg.get(k)):
                errs.append(f"model_config {k} invalid")
    fp = rec.get("fixed_prompt")
    if not isinstance(fp, dict) or fp.get("ids") != FIXED_PROMPT_IDS or fp.get("length") != len(FIXED_PROMPT_IDS):
        errs.append("fixed_prompt ids/length mismatch")
    if not _hex64(rec.get("pack_sha256")):
        errs.append("pack_sha256 invalid")
    if not _hex64(rec.get("graph_sha256")):
        errs.append("graph_sha256 invalid")
    pf = rec.get("prefill")
    if not isinstance(pf, dict) or pf.get("ok") is not True:
        errs.append("prefill missing/not ok")
    else:
        if pf.get("executed") is not True:
            errs.append("prefill executed must be true")
        if pf.get("prompt_len") != len(FIXED_PROMPT_IDS):
            errs.append("prefill prompt_len mismatch")
        if not _int_pos(pf.get("vocab_size")):
            errs.append("prefill vocab_size invalid")
        for k in ("finite_exl3", "finite_bf16", "repeat_bitwise", "token_parity"):
            if not isinstance(pf.get(k), bool):
                errs.append(f"prefill {k} must be bool")
        if pf.get("finite_exl3") is not True or pf.get("finite_bf16") is not True:
            errs.append("prefill logits finite must be true on both arms")
        if pf.get("repeat_bitwise") is not True:
            errs.append("prefill repeat_bitwise must be true")
        lr = pf.get("logits_rel")
        if not _num(lr) or lr < 0.0:
            errs.append(f"prefill logits_rel invalid: {lr!r}")
        la = pf.get("logits_max_abs")
        if not _num(la) or la < 0.0:
            errs.append(f"prefill logits_max_abs invalid: {la!r}")
        tp = pf.get("token_parity") is True
        lr_ok = _num(lr) and lr <= LOGITS_REL_TOL
        if not (tp or lr_ok):
            errs.append(f"accept failed: token_parity={tp} logits_rel={lr!r} > {LOGITS_REL_TOL}")
        am = pf.get("accept_mode")
        if am not in ("token_parity", "logits_rel"):
            errs.append(f"accept_mode invalid: {am!r}")
        if tp and am != "token_parity":
            errs.append("accept_mode should be token_parity when token_parity true")
        if (not tp) and am == "logits_rel" and not lr_ok:
            errs.append("accept_mode logits_rel without lr_ok")
        if pf.get("logits_rel_tol") != LOGITS_REL_TOL:
            errs.append("logits_rel_tol mismatch")
        m, d, g = pf.get("matrices"), pf.get("dequant_calls"), pf.get("gemm_calls")
        for k, v in (("matrices", m), ("dequant_calls", d), ("gemm_calls", g)):
            if not isinstance(v, int) or isinstance(v, bool) or v < 1:
                errs.append(f"prefill {k} invalid")
        if not (isinstance(m, int) and isinstance(d, int) and isinstance(g, int) and m == d == g):
            errs.append(f"prefill counters not dequant-once: matrices={m} dequant={d} gemm={g}")
        if pf.get("expected_matrices") != m:
            errs.append("prefill expected_matrices != matrices")
        sr = pf.get("scheduled_rows")
        if not isinstance(sr, int) or isinstance(sr, bool) or sr < 1:
            errs.append(f"prefill scheduled_rows invalid: {sr!r}")
        iw = pf.get("independent_weight_max_rel")
        if not _num(iw) or iw < 0.0 or iw > INDEPENDENT_WEIGHT_REL_TOL:
            errs.append(f"independent_weight_max_rel {iw!r} outside 0..{INDEPENDENT_WEIGHT_REL_TOL}")
        ih = pf.get("independent_head_logits_rel")
        if not _num(ih) or ih < 0.0 or ih > INDEPENDENT_HEAD_REL_TOL:
            errs.append(f"independent_head_logits_rel {ih!r} outside 0..{INDEPENDENT_HEAD_REL_TOL}")
        if pf.get("independent_weight_tol") != INDEPENDENT_WEIGHT_REL_TOL:
            errs.append("independent_weight_tol mismatch")
        if pf.get("independent_head_tol") != INDEPENDENT_HEAD_REL_TOL:
            errs.append("independent_head_tol mismatch")
        if not isinstance(pf.get("dump_names"), list) or not pf.get("dump_names"):
            errs.append("dump_names must be a non-empty list")
        pc_ = pf.get("probe_checks")
        if not isinstance(pc_, int) or isinstance(pc_, bool) or pc_ < 1:
            errs.append(f"probe_checks invalid: {pc_!r}")
        if pf.get("probe_ok") is not True or pf.get("probe_rc") != 0 or pf.get("probe_failed") != 0:
            errs.append("probe status invalid")
        if pf.get("tokens_recomputed_match") is not True:
            errs.append("tokens_recomputed_match must be true")
        if not isinstance(pf.get("independent_dump_count"), int) or isinstance(pf.get("independent_dump_count"), bool) or pf.get("independent_dump_count") < 1:
            errs.append("independent_dump_count invalid")
        errs.extend(_check_negctls(pf.get("probe_negctls"), require_planted=require_planted))
    sw = rec.get("switches")
    if (not isinstance(sw, dict) or sw.get("pass") is not True or sw.get("registered") != 852 or
            sw.get("ceiling") != 852):
        errs.append("switches must be pass true 852/852")
    dc = rec.get("doc_citations")
    if not isinstance(dc, dict) or dc.get("pass") is not True:
        errs.append("doc_citations must be pass true")
    pv = rec.get("prevalidation")
    if not isinstance(pv, dict) or pv.get("ok") is not True or pv.get("admission_ready") is not True or \
            pv.get("compile_mode") != "full_compile" or not _hex64(pv.get("script_sha256")):
        errs.append("prevalidation must be ok admission_ready full_compile with script_sha256")
    gg = rec.get("gpu_gate_receipt")
    if not isinstance(gg, dict) or gg.get("exit_code") != 0 or not isinstance(gg.get("samples_n"), int) or \
            isinstance(gg.get("samples_n"), bool) or gg.get("samples_n") < 1:
        errs.append("gpu_gate_receipt invalid")
    else:
        psi, mem = gg.get("psi_mem_avg10_max"), gg.get("mem_available_min_gib")
        if not _num(psi) or psi < 0.0 or psi > PSI_ABORT:
            errs.append(f"gpu_gate_receipt psi {psi!r} outside 0..{PSI_ABORT}")
        if not _num(mem) or mem < MEM_ABORT_GIB:
            errs.append(f"gpu_gate_receipt mem {mem!r} < {MEM_ABORT_GIB}")
    outer = rec.get("outer_gpu_gate_receipt")
    if outer != f"{EXPECTED_GATE}--driver-all.json":
        errs.append(f"outer_gpu_gate_receipt missing/invalid: {outer!r}")
    return not errs, errs


def phase_gate(a) -> int:
    rp = pathlib.Path(a.receipt)
    try:
        rec = json.loads(rp.read_text())
    except Exception as e:
        print(f"GATE FAIL: unparseable/truncated receipt {rp}: {e}")
        return 1
    ok, errs = validate_gate_receipt_obj(rec)
    if a.pack:
        try:
            pf_sha = sha256_file(pathlib.Path(a.pack))
            if pf_sha != rec.get("pack_sha256"):
                ok = False
                errs.append("pack_sha256 does not match --pack")
        except Exception as e:
            ok = False
            errs.append(f"cannot hash --pack: {e}")
    print(json.dumps({"phase": "gate", "ok": ok, "gate": EXPECTED_GATE, "errors": errs}, sort_keys=True))
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["select", "parity", "gate", "dry-run"], required=True)
    ap.add_argument("--pack", default="")
    ap.add_argument("--probe", default="")
    ap.add_argument("--workdir", default="")
    ap.add_argument("--gate-out", default="")
    ap.add_argument("--receipt", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--graph-out", default="")
    ap.add_argument("--timeout", default="1800")
    a = ap.parse_args()
    if a.phase == "select":
        return phase_select(a)
    if a.phase == "parity":
        return phase_parity(a)
    if a.phase == "gate":
        return phase_gate(a)
    return phase_dry_run(a)


if __name__ == "__main__":
    sys.exit(main())
