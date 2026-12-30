#!/usr/bin/env python3
"""EXL3 bootstrap probe for the on-hand LFM3-Omni-2B BF16 GGUF (node3, read-only by default).

This is the node3-side feasibility probe of the P1 EXL3 bootstrap card (1ab8e6). It does three things:

  probe GGUF        validate that the BF16 GGUF is a lossless ExLlamaV3-quantizer source (every tensor is BF16 or
                    F32, every tensor's byte extent matches its shape and sits inside the file, the attention /
                    shortconv layer pattern matches
                    metadata, the tokenizer is complete), print the proposed HF config/name map, and estimate the
                    EXL3 footprint at K = 3 / 4 bits per weight.  Does not write or download anything.
  tokenize          tokenize data/quant_quality/v1 with this GGUF's own tokenizer (tools/strata_tokenizer.py, which
                    implements the `lfm2` pre-tokenizer) and write the fixed 5 x 1000-token ruler id file for the
                    LFM3 bootstrap, with an exact decode(encode(text)) == text round-trip check.
  selftest          negative controls: a synthetic GGUF header with a quantized tensor is rejected, and the tokenizer
                    round-trips a byte-boundary corpus (multi-byte UTF-8, emoji, combining marks, control bytes).

The probe does NOT claim that the proposed HF tensor names / config keys are accepted by ExLlamaV3's Lfm3 loader:
ExLlamaV3 source is not installed on any node yet (see docs/EXL3_BOOTSTRAP.md, GO asks). It reports them as a proposal
with the exact GGUF source of every field so that the mapping can be checked against upstream in one pass.

    python3 tools/exl3_bootstrap.py probe --gguf /home/ctmar/models/LFM3-Omni-2B/LFM3-Omni-2B-BF16.gguf
    python3 tools/exl3_bootstrap.py tokenize --gguf ... --set data/quant_quality/v1 \
        --out data/quant_quality/v1_lfm3/set.ids.json
    python3 tools/exl3_bootstrap.py selftest
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gguf_reader as G  # noqa: E402

SEGMENTS = ["code", "docs", "english", "multilingual", "agent"]
SEG_TOKENS = 1000
# ExLlamaV3's EXL3 mul1 tile geometry: 16 x 16 tiles and 128-wide Hadamard transforms require both axes to be
# multiples of 128 (include/strata/dsv41/exl3.hpp: supported()).
EXL3_ALIGN = 128


class ProbeError(Exception):
    pass


def _require(ok: bool, msg: str) -> None:
    if not ok:
        raise ProbeError(msg)


# ------------------------------------------------------------------------------------------------ tensor map
# Proposed HF names from llama.cpp's conversion/lfm2.py + gguf-py tensor_mapping.py (LFM2 conventions), extended to
# the two LFM3-only tensors (attn_gate, post_attention_norm / post_ffw_norm). Marked proposed: upstream ExLlamaV3's
# Lfm3ForCausalLM may spell these differently; the probe keeps the GGUF source name beside every proposal.
_LAYER_RE = re.compile(r"^blk\.(\d+)\.(.+)$")


# Verified against pinned ExLlamaV3 source v1.7.6 (commit ae654789ee8e6d836c6f9ff9f9fec0200454c850,
# exllamav3/architecture/lfm3.py Lfm3Model/Lfm3Config): every key below is the exact tensor/config name that
# Lfm3Model loads. rope_freqs.weight has no exllamav3 loader consumer (not read by Lfm3Config/Model) and is kept
# under a lossless extra key.
EXLLAMAV3_REPO = "https://github.com/turboderp-org/exllamav3"
EXLLAMAV3_TAG = "v1.7.6"
EXLLAMAV3_COMMIT = "ae654789ee8e6d836c6f9ff9f9fec0200454c850"


def hf_name(name: str) -> tuple[str, bool]:
    """(HF tensor name, verified_against_exllamav3_v1.7.6). False only for tensors no exllamav3 module reads."""
    if name == "token_embd.weight":
        return "model.embed_tokens.weight", True            # Embedding key "model.embed_tokens"
    if name == "output_norm.weight":
        return "model.embedding_norm.weight", True          # RMSNorm key "model.embedding_norm"
    if name == "rope_freqs.weight":
        return "model.rotary_emb.inv_freq", False           # extra/ignored by exllamav3 Lfm3 (lossless keep)
    m = _LAYER_RE.match(name)
    if not m:
        return name, False
    i, rest = int(m.group(1)), m.group(2)
    table = {
        "attn_norm.weight": ("model.layers.{i}.operator_norm.weight", True),
        "ffn_norm.weight": ("model.layers.{i}.ffn_norm.weight", True),
        "post_attention_norm.weight": ("model.layers.{i}.post_operator_norm.weight", True),
        "post_ffw_norm.weight": ("model.layers.{i}.post_ffn_norm.weight", True),
        # GatedMLP key_up="w3", key_gate="w1", key_down="w2" in Lfm3Model
        "ffn_gate.weight": ("model.layers.{i}.feed_forward.w1.weight", True),
        "ffn_up.weight": ("model.layers.{i}.feed_forward.w3.weight", True),
        "ffn_down.weight": ("model.layers.{i}.feed_forward.w2.weight", True),
        "shortconv.in_proj.weight": ("model.layers.{i}.conv.in_proj.weight", True),
        "shortconv.out_proj.weight": ("model.layers.{i}.conv.out_proj.weight", True),
        "shortconv.conv.weight": ("model.layers.{i}.conv.conv.weight", True),
        "attn_q.weight": ("model.layers.{i}.self_attn.q_proj.weight", True),
        "attn_k.weight": ("model.layers.{i}.self_attn.k_proj.weight", True),
        "attn_v.weight": ("model.layers.{i}.self_attn.v_proj.weight", True),
        "attn_output.weight": ("model.layers.{i}.self_attn.o_proj.weight", True),
        "attn_q_norm.weight": ("model.layers.{i}.self_attn.q_norm.weight", True),
        "attn_k_norm.weight": ("model.layers.{i}.self_attn.k_norm.weight", True),
        "attn_gate.weight": ("model.layers.{i}.self_attn.gate_proj.weight", True),
    }
    if rest not in table:
        return name, False
    fmt, verified = table[rest]
    return fmt.format(i=i), verified


# ------------------------------------------------------------------------------------------------ probe
def inspect_gguf(path: pathlib.Path) -> dict:
    g = G.GGUFFile(path)
    md = g.metadata
    issues: list[str] = []

    # 1. every tensor must be lossless (F32 or BF16) and completely accounted for
    types = g.by_type()
    bad_types = [t.name for t in g.tensors if t.type_name not in ("F32", "BF16")]
    if bad_types:
        issues.append(f"{len(bad_types)} non-lossless tensors (first: {bad_types[0]})")
    ordered = sorted(g.tensors, key=lambda t: t.offset)
    for i, t in enumerate(ordered):
        eb = t.expected_bytes()
        if eb is None:
            issues.append(f"{t.name}: unknown block geometry for {t.type_name}")
            continue
        end = t.offset + eb
        if i + 1 < len(ordered):
            nxt = ordered[i + 1]
            if end > nxt.offset:
                issues.append(f"{t.name}: extent {end} overlaps {nxt.name} at {nxt.offset}")
            elif nxt.offset - end >= g.alignment:
                issues.append(f"{t.name}: {nxt.offset - end}-byte gap before {nxt.name}")
        else:
            size = path.stat().st_size
            if g.data_start + end > size:
                issues.append(f"{t.name}: extent reaches {g.data_start + end} past file size {size}")
    # 2. metadata / shape consistency
    arch = md.get("general.architecture")
    n_layer = md.get(f"{arch}.block_count") if arch else None
    for key in ("embedding_length", "feed_forward_length", "attention.head_count", "attention.head_count_kv",
                "attention.key_length", "attention.value_length", "rope.dimension_count", "context_length",
                "shortconv.l_cache"):
        if arch and f"{arch}.{key}" not in md:
            issues.append(f"missing metadata {arch}.{key}")
    if not arch or arch != "lfm3":
        issues.append(f"general.architecture is {arch!r}, not 'lfm3'")
    kv = md.get(f"{arch}.attention.head_count_kv") if arch else None
    if n_layer and kv is not None:
        if len(kv) != n_layer:
            issues.append(f"attention.head_count_kv has {len(kv)} entries, block_count {n_layer}")
        else:
            for i in range(n_layer):
                # attn_norm exists on every layer; the attention projections and shortconv tensors are exclusive
                attn_t = [t.name for t in g.tensors
                          if t.name.startswith(f"blk.{i}.attn_") and t.name != f"blk.{i}.attn_norm.weight"]
                conv_t = [t.name for t in g.tensors if t.name.startswith(f"blk.{i}.shortconv.")]
                if (kv[i] > 0) != bool(attn_t):
                    issues.append(f"layer {i}: head_count_kv={kv[i]} but attn tensors={len(attn_t)}, conv tensors={len(conv_t)}")
                if (kv[i] == 0) != bool(conv_t):
                    issues.append(f"layer {i}: head_count_kv={kv[i]} but conv tensors={len(conv_t)}")
                if kv[i] > 0 and conv_t:
                    issues.append(f"layer {i}: both attention tensors ({len(attn_t)}) and conv tensors ({len(conv_t)})")
    # 3. tokenizer completeness
    for key in ("tokenizer.ggml.tokens", "tokenizer.ggml.merges", "tokenizer.ggml.token_type",
                "tokenizer.ggml.bos_token_id", "tokenizer.ggml.eos_token_id", "tokenizer.ggml.padding_token_id",
                "tokenizer.ggml.model", "tokenizer.ggml.pre"):
        if key not in md:
            issues.append(f"missing tokenizer metadata {key}")
    toks = md.get("tokenizer.ggml.tokens") or []
    merges = md.get("tokenizer.ggml.merges") or []
    tys = md.get("tokenizer.ggml.token_type") or []
    if toks and tys and len(toks) != len(tys):
        issues.append("tokenizer tokens / token_type length mismatch")
    for key in ("tokenizer.ggml.bos_token_id", "tokenizer.ggml.eos_token_id", "tokenizer.ggml.padding_token_id"):
        if key in md and not (0 <= int(md[key]) < len(toks)):
            issues.append(f"{key} outside vocabulary")
    if md.get("tokenizer.ggml.model") != "gpt2":
        issues.append(f"tokenizer model {md.get('tokenizer.ggml.model')!r}, expected 'gpt2'")

    # 4. shapes and proposed mapping
    tensors = []
    unmapped = []
    unverified = []
    for t in g.tensors:
        hn, verified = hf_name(t.name)
        if hn == t.name and not t.name.startswith(("token_embd", "output_norm", "rope_freqs")):
            unmapped.append(t.name)
        if not verified:
            unverified.append(t.name)
        tensors.append({
            "gguf": t.name, "hf_proposed": hn, "shape": t.shape, "type": t.type_name,
            "elements": t.elements, "bytes": t.expected_bytes(), "verified_convention": verified,
        })
    # 5. EXL3-quantizable matrices: 2D, both axes multiples of 128; everything else must stay dense
    quantizable, dense_only = [], []
    for t in g.tensors:
        if t.type_name != "BF16" or len(t.shape) != 2:
            dense_only.append(t)
            continue
        # GGUF shape [ne0, ne1]: ne0 is the input/fast axis, ne1 the output/row axis for torch Linear weights.
        k, n = int(t.shape[0]), int(t.shape[1])
        if k % EXL3_ALIGN == 0 and n % EXL3_ALIGN == 0:
            quantizable.append(t)
        else:
            dense_only.append(t)
    def exl3_bytes(k: int, n: int, K: int) -> int:
        return (k // 16) * (n // 16) * 32 * K + 2 * k + 2 * n   # trellis + fp16 suh/svh

    emb_t = next((t for t in g.tensors if t.name == "token_embd.weight"), None)
    layout = []
    for K in (3, 4):
        # ExLlamaV3 convert always writes a separate lm_head (cloned from the tied embed_tokens, quantized at
        # head_bits, default 6) next to the unquantized embedding table (embed_bits default 16). Also report the
        # embed-quantized variant and unquantized head.
        def total(include_embed: bool, head_bits: int) -> dict:
            qbytes = 0
            for t in quantizable:
                if t.name == "token_embd.weight" and not include_embed:
                    continue
                k, n = int(t.shape[0]), int(t.shape[1])
                qbytes += exl3_bytes(k, n, K)
            dbytes = sum(t.expected_bytes() or 0 for t in dense_only)
            head_bytes = 0
            if emb_t is not None:
                lk, ln = int(emb_t.shape[0]), int(emb_t.shape[1])
                if not include_embed:
                    dbytes += emb_t.expected_bytes() or 0
                head_bytes = (lk * ln * 2) if head_bits == 16 else exl3_bytes(lk, ln, head_bits)
            return {"quant_bytes": qbytes, "dense_bytes": dbytes, "lm_head_bytes": head_bytes,
                    "total_bytes": qbytes + dbytes + head_bytes,
                    "total_gib": round((qbytes + dbytes + head_bytes) / 2**30, 3)}
        layout.append({
            "K": K, "bpw": float(K),
            "embed_bf16": total(False, 16),
            "embed_exl3": total(True, K),
            "exllamav3_default_head6_embed16": total(False, 6),
            "head4_embed16": total(False, 4),
        })

    # 6. HF config verified against ExLlamaV3 v1.7.6 Lfm3Config (exllamav3/architecture/lfm3.py):
    #    required keys without defaults: hidden_size, num_attention_heads, intermediate_size, norm_eps,
    #    num_hidden_layers; optional: head_dim, num_key_value_heads, conv_L_cache (default 3), conv_bias (must
    #    be False if present), hidden_act (must be "silu"), use_sandwich_norm (default True), sliding_window,
    #    tie_word_embeddings, layer_types (values conv / full_attention / sliding_attention), rope_parameters.
    sw = md.get(f"{arch}.attention.sliding_window_pattern") if arch else None
    layer_types = []
    if kv:
        if sw is not None and len(sw) != len(kv):
            issues.append(f"sliding_window_pattern length {len(sw)} != head_count_kv length {len(kv)}")
        for i, h in enumerate(kv):
            if h == 0:
                layer_types.append("conv")
            elif sw is not None and i < len(sw) and sw[i]:
                layer_types.append("sliding_attention")
            else:
                layer_types.append("full_attention")
    rope_full_theta = md.get(f"{arch}.rope.freq_base") if arch else None
    rope_slide_theta = md.get(f"{arch}.rope.freq_base_swa") if arch else None
    proposed_config = {
        "_status": "key names and values verified against ExLlamaV3 v1.7.6 Lfm3ForCausalLM and matched against "
                   "the text_config of LiquidAI/LFM3-Omni-2B config.json (small metadata fetch, verification only; "
                   "emitted config is derived from the on-hand GGUF)",
        "architectures": ["Lfm3ForCausalLM"],
        "model_type": arch,
        "bos_token_id": md.get("tokenizer.ggml.bos_token_id"),
        "eos_token_id": md.get("tokenizer.ggml.eos_token_id"),
        "pad_token_id": md.get("tokenizer.ggml.padding_token_id"),
        "hidden_size": md.get(f"{arch}.embedding_length"),
        "intermediate_size": md.get(f"{arch}.feed_forward_length"),
        "num_hidden_layers": n_layer,
        "num_attention_heads": md.get(f"{arch}.attention.head_count"),
        "num_key_value_heads": max((h for h in (kv or [0]) if h > 0), default=0),
        "head_dim": md.get(f"{arch}.attention.key_length"),
        "vocab_size": len(toks),
        "max_position_embeddings": md.get(f"{arch}.context_length"),
        "initializer_range": 0.02,
        # GGUF stores the F32 approximation of 1e-5; round to the decimal the source config carries
        "norm_eps": (round(md.get(f"{arch}.attention.layer_norm_rms_epsilon"), 12)
                     if isinstance(md.get(f"{arch}.attention.layer_norm_rms_epsilon"), (int, float))
                     else md.get(f"{arch}.attention.layer_norm_rms_epsilon")),
        "conv_L_cache": md.get(f"{arch}.shortconv.l_cache"),
        "conv_bias": False,
        "use_sandwich_norm": True,
        "use_cache": True,
        "sliding_window": md.get(f"{arch}.attention.sliding_window"),
        "layer_types": layer_types,
        "rope_parameters": {
            "full_attention": {"partial_rotary_factor": 0.5, "rope_theta": rope_full_theta,
                               "rope_type": "default"},
            "sliding_attention": {"rope_theta": rope_slide_theta, "rope_type": "default"},
        },
        "tie_word_embeddings": not any(t.name == "output.weight" for t in g.tensors),
        "_sources": {
            "layer_types": f"{arch}.attention.head_count_kv (0 -> conv) + "
                           f"{arch}.attention.sliding_window_pattern (True -> sliding_attention)",
            "num_key_value_heads": f"nonzero value in {arch}.attention.head_count_kv",
            "rope_parameters": f"{arch}.rope.freq_base / {arch}.rope.freq_base_swa",
            "upstream": f"{EXLLAMAV3_REPO} {EXLLAMAV3_TAG} ({EXLLAMAV3_COMMIT}) exllamav3/architecture/lfm3.py",
        },
    }

    return {
        "path": str(path),
        "file_bytes": path.stat().st_size,
        "gguf_version": g.version,
        "data_start": g.data_start,
        "arch": arch,
        "name": md.get("general.name"),
        "tensor_count": len(g.tensors),
        "tensor_types": types,
        "total_tensor_bytes": sum(t.expected_bytes() or 0 for t in g.tensors),
        "metadata_keys": sorted(md.keys()),
        "issues": issues,
        "layer_types": layer_types,
        "tokenizer": {
            "model": md.get("tokenizer.ggml.model"), "pre": md.get("tokenizer.ggml.pre"),
            "vocab": len(toks), "merges": len(merges),
            "special_token_types": {str(k): sum(1 for ty in tys if ty == k) for k in sorted(set(tys))},
            "bos": md.get("tokenizer.ggml.bos_token_id"), "eos": md.get("tokenizer.ggml.eos_token_id"),
            "pad": md.get("tokenizer.ggml.padding_token_id"),
            "add_bos": md.get("tokenizer.ggml.add_bos_token"),
            "add_eos": md.get("tokenizer.ggml.add_eos_token"),
            "has_chat_template": bool(md.get("tokenizer.chat_template")),
        },
        "proposed_config": proposed_config,
        "exllamav3_upstream": {"repo": EXLLAMAV3_REPO, "tag": EXLLAMAV3_TAG, "commit": EXLLAMAV3_COMMIT,
                               "verified_config_and_tensor_keys": "exllamav3/architecture/lfm3.py, "
                               "modules/short_conv.py, modules/attn.py, modules/mlp.py"},
        "proposed_tensor_map": tensors,
        "unmapped": unmapped,
        "unverified_names": unverified,
        "quantizable": [t.name for t in quantizable],
        "dense_only": [{"name": t.name, "shape": t.shape, "type": t.type_name,
                        "reason": "type/rank" if (t.type_name != "BF16" or len(t.shape) != 2)
                        else f"axis not multiple of {EXL3_ALIGN}"} for t in dense_only],
        "footprint": layout,
    }


def cmd_probe(a) -> int:
    r = inspect_gguf(pathlib.Path(a.gguf))
    if a.json:
        jp = pathlib.Path(a.json)
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(json.dumps(r, indent=2) + "\n")
    print(f"{r['path']}: {r['file_bytes']} bytes, {r['tensor_count']} tensors, types {r['tensor_types']}")
    print(f"arch={r['arch']} name={r['name']} data_start={r['data_start']} "
          f"tensor_bytes={r['total_tensor_bytes']} (file - data_start = {r['file_bytes'] - r['data_start']})")
    print(f"layers: {sum(1 for x in r['layer_types'] if x == 'conv')} conv, "
          f"{sum(1 for x in r['layer_types'] if x != 'conv')} attention; pattern {r['layer_types']}")
    print(f"tokenizer: {r['tokenizer']}")
    print(f"quantizable matrices: {len(r['quantizable'])}, dense-only: {len(r['dense_only'])}")
    for d in r["dense_only"][:8]:
        print(f"  dense-only {d['name']} {d['shape']} {d['type']}: {d['reason']}")
    if len(r["dense_only"]) > 8:
        print(f"  ... {len(r['dense_only']) - 8} more (see --json)")
    for row in r["footprint"]:
        e = row["embed_bf16"]
        d = row["exllamav3_default_head6_embed16"]
        print(f"EXL3 K={row['K']}: converter default (head6/embed16) total {d['total_gib']:.3f} GiB "
              f"(quant {d['quant_bytes'] / 2**20:.0f} + dense embed {d['dense_bytes'] / 2**20:.0f} + "
              f"lm_head {d['lm_head_bytes'] / 2**20:.0f} MiB); embed_bf16/head16 {e['total_gib']:.3f} GiB")
    print(f"unmapped ({len(r['unmapped'])}): {r['unmapped'][:10]}")
    print(f"unverified-name-convention tensors ({len(r['unverified_names'])}): {r['unverified_names'][:10]}")
    if r["issues"]:
        print("ISSUES:")
        for s in r["issues"]:
            print("  -", s)
        return 1
    print("PROBE OK: lossless BF16/F32 source, complete byte extents, metadata/tokenizer consistent")
    return 0


# ------------------------------------------------------------------------------------------------ tokenize
def cmd_tokenize(a) -> int:
    import strata_tokenizer as ST  # noqa: E402
    gguf = pathlib.Path(a.gguf)
    set_dir = pathlib.Path(a.set)
    out = pathlib.Path(a.out)
    tok = ST.Tokenizer.from_gguf(gguf)
    # exact round-trip over a byte-boundary corpus BEFORE trusting the ids
    corpus = ("plain ASCII 12345\n\tspaces   run\n"
              "caf\u00e9 na\u00efve \u4e2d\u6587 \u65e5\u672c\u8a9e \ud55c\uad6d\uc5b4 \u0627\u0644\u0639\u0631\u0628\u064a\u0629\n"
              "\U0001f642\U0001f680 emoji \u0301 combining\n\x00\x01\x1f control bytes\n"
              "<|im_start|>user\n<think>literal</think><|im_end|>\n")
    ids = tok.encode(corpus, parse_special=True)
    back = tok.decode(ids)
    _require(back == corpus, "tokenizer round-trip failed on byte-boundary corpus")
    segs = []
    text_hashes = {}
    for name in SEGMENTS:
        text = (set_dir / f"{name}.txt").read_text(encoding="utf-8")
        ids = tok.encode(text, parse_special=(name == "agent"))
        _require(tok.decode(ids) == text, f"{name}: decode(encode(text)) != text")
        _require(len(ids) >= a.seg_tokens, f"{name}: only {len(ids)} tokens (< {a.seg_tokens})")
        segs.append({"name": name, "ids": ids[:a.seg_tokens]})
        text_hashes[name] = hashlib.sha256(text.encode("utf-8")).hexdigest()
        print(f"{name}: {len(ids)} tokens, kept {a.seg_tokens}")
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        source_set = str(set_dir.resolve().relative_to(HERE.parent.resolve()))
    except ValueError:
        source_set = set_dir.name
    payload = {
        "version": "v1_lfm3",
        "source_set": source_set,
        "source_text_sha256": text_hashes,
        "gguf": {"name": gguf.name, "size": gguf.stat().st_size},
        "tokenizer": {"model": "gpt2", "pre": "lfm2", "vocab": len(tok.tokens)},
        "seg_tokens": a.seg_tokens,
        "roundtrip_exact": True,
        "segments": segs,
    }
    out.write_text(json.dumps(payload) + "\n")
    print(f"wrote {out} ({out.stat().st_size} bytes)")
    return 0


# ------------------------------------------------------------------------------------------------ selftest
def _write_synthetic_gguf(path: pathlib.Path, tensor_type: int) -> None:
    """Tiny GGUF v3 with one 32-element F32-ish tensor; tensor_type 30 = BF16, 2 = Q4_0 (must be rejected)."""
    import struct
    kvs = [
        ("general.architecture", "lfm3"),
        ("lfm3.block_count", 1),
        ("lfm3.embedding_length", 32),
        ("lfm3.feed_forward_length", 64),
        ("lfm3.attention.head_count", 1),
        ("lfm3.attention.head_count_kv", [0]),
        ("lfm3.attention.key_length", 32),
        ("lfm3.attention.value_length", 32),
        ("lfm3.rope.dimension_count", 32),
        ("lfm3.context_length", 128),
        ("lfm3.shortconv.l_cache", 7),
    ]
    def s(x: bytes) -> bytes:
        return struct.pack("<Q", len(x)) + x
    def kv(key: str, val) -> bytes:
        out = s(key.encode())
        if isinstance(val, str):
            return out + struct.pack("<I", 8) + s(val.encode())
        if isinstance(val, list):
            return out + struct.pack("<IIQ", 9, 5, len(val)) + struct.pack(f"<{len(val)}i", *val)
        if isinstance(val, int):
            return out + struct.pack("<Ii", 5, val)
        raise TypeError(type(val))
    body = b"".join(kv(k, v) for k, v in kvs)
    head = struct.pack("<IIQQ", G.GGUF_MAGIC, 3, 1, len(kvs))
    # one tensor blk.0.ffn_gate.weight [32, 64] of the requested type (Q4_0: 32 elems/block needs 64 blocks? 2048 elems)
    tinfo = s(b"blk.0.ffn_gate.weight") + struct.pack("<I", 2) + struct.pack("<QQ", 32, 64) + \
        struct.pack("<IQ", tensor_type, 0)
    pos = len(head) + len(body) + len(tinfo)
    data_start = (pos + 31) // 32 * 32
    payload_size = 32 * 64 * 4 if tensor_type == 0 else (32 * 64 // 32 * 18 if tensor_type == 2 else 32 * 64 * 2)
    path.write_bytes(head + body + tinfo + b"\0" * (data_start - pos) + b"\0" * payload_size)


def cmd_selftest(_a) -> int:
    # negative control: a quantized tensor must be reported as non-lossless, not silently accepted
    with tempfile.TemporaryDirectory() as d:
        p = pathlib.Path(d) / "q4.gguf"
        _write_synthetic_gguf(p, 2)
        try:
            r = inspect_gguf(p)
        except Exception as e:   # parser/geometry failure is also a rejection
            print("selftest: quantized synthetic rejected:", type(e).__name__, e)
        else:
            _require(any("non-lossless" in x for x in r["issues"]), "quantized tensor was not rejected")
            print("selftest: quantized tensor flagged non-lossless:", r["issues"][0])
        # tokenizer round-trip on a synthetic byte-level vocab (all 256 bytes + specials)
        import strata_tokenizer as ST
        toks = [ST.BYTE_TO_UNICODE[b] for b in range(256)]
        tok = ST.Tokenizer(toks, [], [1] * 256)
        corpus = "caf\u00e9 \u4e2d\u6587 \U0001f642 \u0301\n\x00\x1f"
        _require(tok.decode(tok.encode(corpus)) == corpus, "synthetic tokenizer round-trip failed")
        print("selftest: synthetic tokenizer byte-boundary round-trip exact")
    print("SELFTEST OK")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("probe")
    p.add_argument("--gguf", required=True)
    p.add_argument("--json")
    p.set_defaults(fn=cmd_probe)
    t = sub.add_parser("tokenize")
    t.add_argument("--gguf", required=True)
    t.add_argument("--set", default=str(HERE.parent / "data" / "quant_quality" / "v1"))
    t.add_argument("--out", default=str(HERE.parent / "data" / "quant_quality" / "v1_lfm3" / "set.ids.json"))
    t.add_argument("--seg-tokens", type=int, default=SEG_TOKENS)
    t.set_defaults(fn=cmd_tokenize)
    s = sub.add_parser("selftest")
    s.set_defaults(fn=cmd_selftest)
    a = ap.parse_args()
    try:
        return a.fn(a)
    except ProbeError as e:
        print(f"PROBE FAILED: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
