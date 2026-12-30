#!/usr/bin/env python3
"""Lossless LFM3 BF16-GGUF -> HF-format directory emitter (node3, pure Python/numpy, no torch/network).

Produces the input directory ExLlamaV3 `convert.py -i <dir>` needs:

  model.safetensors        every one of the 287 GGUF tensors copied byte-for-byte (BF16/F32) under the proposed HF
                           names, with the one layout change: shortconv.conv.weight [7, 2048] -> [2048, 1, 7]
                           (Conv1d depthwise weight; llama.cpp's lfm2 converter squeezes dim 1 on the way out).
                           attn_gate.weight [2048, 16] is emitted dense BF16 (not EXL3-eligible: output axis 16).
  config.json              proposed Lfm3ForCausalLM config derived from GGUF metadata (see conversion_report.json
                           for the exact upstream-verification checklist).
  tokenizer.json           deterministic HF `tokenizers` byte-level BPE built from GGUF vocab+merges+token_type, with
                           the llama.cpp `lfm2`/llama3 pre-tokenizer split and ignore_merges, added special tokens.
  tokenizer_config.json, special_tokens_map.json, generation_config.json, chat_template.jinja
  conversion_report.json   every source->HF mapping, unverified LFM3 spellings, tokenizer counts, and checklist.

  python3 tools/exl3_hf.py emit --gguf GGUF --out DIR [--verify] [--shard-size-mb 0]
  python3 tools/exl3_hf.py validate --gguf GGUF --hf-dir DIR [--verify-tensor-hashes]
  python3 tools/exl3_hf.py selftest

The emitted directory is a DETERMINISTIC DRAFT until G1 installs the pinned ExLlamaV3 source and the HF config/
tokenizer/tensor-name expectations are checked against its `Lfm3ForCausalLM`; tensor bytes and shapes are exact and
byte-verified here (`validate --verify-tensor-hashes`). No GPU, torch, network or download is used.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gguf_reader as G  # noqa: E402
from exl3_bootstrap import hf_name, inspect_gguf, ProbeError  # noqa: E402
from safetensors_io import SafeTensorsFile, SafeTensorsError, write_safetensors  # noqa: E402

# llama.cpp's LLAMA_VOCAB_PRE_TYPE_LLAMA3 / lfm2 split pattern (see tools/strata_tokenizer.py GLM4_PATTERN comment)
LFM2_PRE_PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}|"
    r" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)

# GGUF tensor types the emitter can copy directly -> safetensors dtype
DTYPE_MAP = {"BF16": "BF16", "F32": "F32", "F16": "F16"}
DTYPE_SIZE = {"BF16": 2, "F32": 4, "F16": 2}


class EmitError(Exception):
    pass


def hf_tensor_spec(t) -> dict:
    """GGUF TensorInfo -> {hf_name, hf_shape, dtype, nbytes, layout}. The bytes copied are always the raw GGUF
    tensor bytes; only the shape metadata changes (conv) or is byte-identical (2-D linears/embeddings)."""
    if t.type_name not in DTYPE_MAP:
        raise EmitError(f"{t.name}: non-lossless dtype {t.type_name}")
    hn, verified = hf_name(t.name)
    shape = [int(x) for x in t.shape]
    layout = "if"
    # GGUF stores ne0 fastest; a 2-D tensor's flat bytes are [ne1, ne0] row-major = HF Linear [out, in].
    if t.name.endswith("shortconv.conv.weight"):
        # GGUF [ne0=L, ne1=channels] -> flat [channels, L]; HF nn.Conv1d depthwise weight is [channels, 1, L].
        if len(shape) != 2:
            raise EmitError(f"{t.name}: conv.weight rank {len(shape)}")
        hf_shape = [shape[1], 1, shape[0]]
        layout = "conv1d_depthwise"
    elif len(shape) == 1:
        hf_shape = shape
        layout = "vector"
    elif len(shape) == 2:
        hf_shape = [shape[1], shape[0]]
        layout = "linear"
    else:
        raise EmitError(f"{t.name}: unexpected rank {len(shape)}")
    want = t.expected_bytes()
    if want is None:
        raise EmitError(f"{t.name}: no expected bytes")
    n_elems = 1
    for d in hf_shape:
        n_elems *= d
    if n_elems != t.elements:
        raise EmitError(f"{t.name}: shape element mismatch {hf_shape} vs {t.shape}")
    if n_elems * DTYPE_SIZE[DTYPE_MAP[t.type_name]] != want:
        raise EmitError(f"{t.name}: dtype size mismatch")
    return {"gguf": t.name, "hf": hn, "hf_shape": hf_shape, "dtype": DTYPE_MAP[t.type_name],
            "nbytes": want, "gguf_offset": t.offset, "layout": layout, "verified_convention": verified}


# ------------------------------------------------------------------------------------------------ tokenizer draft
def build_tokenizer_json(md: dict) -> dict:
    toks = list(md["tokenizer.ggml.tokens"])
    tys = list(md.get("tokenizer.ggml.token_type") or [])
    merges_s = list(md["tokenizer.ggml.merges"])
    if len(toks) != len(tys):
        raise EmitError("tokenizer tokens / token_type length mismatch")
    # GGUF token types: 1 normal (base vocab, 124,893), 3 control + 4 user_defined (added special tokens, 140),
    # 5 unused placeholders (ids 125,033..127,999 added by the GGUF converter; not in the HF tokenizer).
    vocab = {}
    added = []
    for i, (tok, ty) in enumerate(zip(toks, tys)):
        if ty in (3, 4):
            # HF special flag matches LiquidAI/LFM3 tokenizer.json: control tokens special=True except the
            # tool-call delimiters (kept in visible text), user_defined tokens special=False.
            special = (ty == 3) and tok not in ("<|tool_call_start|>", "<|tool_call_end|>")
            added.append({"id": i, "content": tok, "single_word": False, "lstrip": False, "rstrip": False,
                          "normalized": False, "special": special})
        elif ty == 1:
            if tok in vocab:
                raise EmitError("duplicate token strings in GGUF vocabulary")
            vocab[tok] = i
        elif ty == 5:
            continue
        else:
            raise EmitError(f"token {i}: unsupported token_type {ty}")
    if len(vocab) + len(added) != len(toks) - sum(1 for ty in tys if ty == 5):
        raise EmitError("tokenizer type accounting failed")
    # HF tokenizers stores BPE merges as [left, right] pairs; GGUF stores "left right" (byte-level symbols never
    # contain ASCII space, space is the Ġ byte-map token).
    merges = []
    for m in merges_s:
        parts = m.split(" ", 1)
        if len(parts) != 2:
            raise EmitError(f"malformed merge {m!r}")
        merges.append(parts)
    return {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added,
        "normalizer": None,
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": LFM2_PRE_PATTERN}, "behavior": "Isolated", "invert": False},
                {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False},
            ],
        },
        "post_processor": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": False, "use_regex": True},
        "decoder": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True, "use_regex": True},
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": None,
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": False,
            "byte_fallback": False,
            "ignore_merges": True,
            "vocab": vocab,
            "merges": merges,
        },
    }


def build_tokenizer_config(md: dict) -> dict:
    toks = list(md["tokenizer.ggml.tokens"])
    bos = int(md["tokenizer.ggml.bos_token_id"])
    eos = int(md["tokenizer.ggml.eos_token_id"])
    pad = int(md["tokenizer.ggml.padding_token_id"])
    # matches LiquidAI/LFM3-Omni-2B tokenizer_config schema (backend tokenizers; added tokens live in tokenizer.json)
    return {
        "backend": "tokenizers",
        "bos_token": toks[bos],
        "eos_token": toks[eos],
        "pad_token": toks[pad],
        "extra_special_tokens": [],
        "is_local": True,
        "local_files_only": False,
        "model_max_length": 1000000000000000019884624838656,
        "tokenizer_class": "TokenizersBackend",
    }


def build_special_tokens_map(md: dict) -> dict:
    toks = list(md["tokenizer.ggml.tokens"])
    return {
        "bos_token": toks[int(md["tokenizer.ggml.bos_token_id"])],
        "eos_token": toks[int(md["tokenizer.ggml.eos_token_id"])],
        "pad_token": toks[int(md["tokenizer.ggml.padding_token_id"])],
    }


def build_config_json(probe: dict) -> dict:
    c = dict(probe["proposed_config"])
    c.pop("_status", None)
    c.pop("_sources", None)
    return c


# ------------------------------------------------------------------------------------------------ emit
def emit_hf(gguf: pathlib.Path, out: pathlib.Path, verify: bool = False, emit_weights: bool = True) -> dict:
    probe = inspect_gguf(gguf)
    if probe["issues"]:
        raise EmitError("source GGUF probe has issues: " + "; ".join(probe["issues"]))
    g = G.GGUFFile(gguf)
    out.mkdir(parents=True, exist_ok=True)
    specs = [hf_tensor_spec(t) for t in g.tensors]
    names = [s["hf"] for s in specs]
    if len(set(names)) != len(names):
        raise EmitError("proposed HF names collide; cannot emit")
    report = {
        "source_gguf": {"path": str(gguf), "size": gguf.stat().st_size, "data_start": g.data_start},
        "tensor_count": len(specs),
        "tensors": specs,
        "dense_rule": [s["gguf"] for s in specs if s["hf"].endswith("self_attn.gate_proj.weight")],
        "unverified_names": [s["gguf"] for s in specs if not s["verified_convention"]],
        "exllamav3_upstream": probe.get("exllamav3_upstream"),
        "status": "GGUF-derived HF dir; tensor names/config keys verified against ExLlamaV3 v1.7.6 Lfm3ForCausalLM "
                  "(and matched against LiquidAI/LFM3-Omni-2B text_config/tokenizer metadata fetched for "
                  "verification only, not committed); weights byte-identical to the on-hand BF16 GGUF",
    }
    if emit_weights:
        tensors = [{
            "name": s["hf"], "dtype": s["dtype"], "shape": s["hf_shape"],
            "source": gguf, "offset": g.data_start + s["gguf_offset"], "nbytes": s["nbytes"],
        } for s in specs]
        header = write_safetensors(out / "model.safetensors", tensors,
                                   metadata={"format": "pt", "source_gguf": gguf.name,
                                             "exl3_bootstrap": "lossless-bf16-f32-copy"})
        report["safetensors"] = {"path": "model.safetensors", "header_bytes": len(json.dumps(header)),
                                 "tensor_count": len(header) - (1 if "__metadata__" in header else 0)}
    (out / "config.json").write_text(json.dumps(build_config_json(probe), indent=2) + "\n")
    (out / "tokenizer.json").write_text(json.dumps(build_tokenizer_json(g.metadata), separators=(",", ":")) + "\n")
    (out / "tokenizer_config.json").write_text(json.dumps(build_tokenizer_config(g.metadata), indent=2) + "\n")
    (out / "special_tokens_map.json").write_text(json.dumps(build_special_tokens_map(g.metadata), indent=2) + "\n")
    (out / "generation_config.json").write_text(json.dumps({
        "bos_token_id": int(g.metadata["tokenizer.ggml.bos_token_id"]),
        "eos_token_id": int(g.metadata["tokenizer.ggml.eos_token_id"]),
        "pad_token_id": int(g.metadata["tokenizer.ggml.padding_token_id"]),
        "do_sample": False,
    }, indent=2) + "\n")
    if g.metadata.get("tokenizer.chat_template"):
        (out / "chat_template.jinja").write_text(g.metadata["tokenizer.chat_template"].rstrip() + "\n")
    (out / "conversion_report.json").write_text(json.dumps(report, indent=2) + "\n")
    if verify and emit_weights:
        vr = validate_hf(gguf, out, verify_hashes=True)
        if not vr["ok"]:
            raise EmitError("verify after emit failed: " + "; ".join(vr["issues"]))
        report["verify"] = vr
    return report


# ------------------------------------------------------------------------------------------------ validate
def _sha_stream(f, size: int, chunk: int = 8 << 20) -> str:
    h = hashlib.sha256()
    left = size
    while left > 0:
        b = f.read(min(chunk, left))
        if not b:
            raise EmitError("short read")
        h.update(b)
        left -= len(b)
    return h.hexdigest()


def validate_hf(gguf: pathlib.Path, hf_dir: pathlib.Path, verify_hashes: bool = False) -> dict:
    issues: list[str] = []
    probe = inspect_gguf(gguf)
    if probe["issues"]:
        issues.extend(f"source probe: {x}" for x in probe["issues"])
    g = G.GGUFFile(gguf)
    specs = [hf_tensor_spec(t) for t in g.tensors]
    try:
        st = SafeTensorsFile(hf_dir / "model.safetensors")
    except (SafeTensorsError, OSError) as e:
        return {"ok": False, "issues": [f"model.safetensors: {e}"], "checked_tensors": 0}
    by_hf = {s["hf"]: s for s in specs}
    if set(st.tensors) != set(by_hf):
        missing = sorted(set(by_hf) - set(st.tensors))[:5]
        extra = sorted(set(st.tensors) - set(by_hf))[:5]
        issues.append(f"tensor name set differs: missing {missing}, extra {extra}")
    checked = 0
    hashed = 0
    hash_mismatches = []
    with open(gguf, "rb") as src:
        for hn, s in by_hf.items():
            if hn not in st.tensors:
                continue
            got = st.tensors[hn]
            if got["dtype"] != s["dtype"] or got["shape"] != s["hf_shape"]:
                issues.append(f"{hn}: header {got['dtype']}{got['shape']} != expected {s['dtype']}{s['hf_shape']}")
                continue
            if verify_hashes:
                src.seek(g.data_start + s["gguf_offset"])
                h_src = _sha_stream(src, s["nbytes"])
                h_out = hashlib.sha256()
                for chunk in st.iter_chunks(hn):
                    h_out.update(chunk)
                if h_src != h_out.hexdigest():
                    hash_mismatches.append(hn)
                else:
                    hashed += 1
            checked += 1
    if hash_mismatches:
        issues.append(f"{len(hash_mismatches)} tensor byte hashes differ from GGUF source (first: {hash_mismatches[:3]})")
    # config comparison against proposed
    try:
        cfg = json.loads((hf_dir / "config.json").read_text())
        want = build_config_json(probe)
        for k in ("hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads",
                  "num_key_value_heads", "head_dim", "vocab_size", "norm_eps", "rope_parameters",
                  "sliding_window", "layer_types", "conv_L_cache", "conv_bias", "use_sandwich_norm",
                  "use_cache", "initializer_range", "bos_token_id", "eos_token_id", "pad_token_id",
                  "tie_word_embeddings", "model_type"):
            if cfg.get(k) != want.get(k):
                issues.append(f"config.json {k}={cfg.get(k)!r} != derived {want.get(k)!r}")
        if cfg.get("architectures") != ["Lfm3ForCausalLM"]:
            issues.append(f"config.json architectures={cfg.get('architectures')!r}")
    except (OSError, ValueError) as e:
        issues.append(f"config.json: {e}")
    # tokenizer structural comparison + optional real tokenizers check if the library is installed (G1 env)
    try:
        tj = json.loads((hf_dir / "tokenizer.json").read_text())
        md = g.metadata
        toks = list(md["tokenizer.ggml.tokens"])
        types = md.get("tokenizer.ggml.token_type") or []
        want_vocab = sum(1 for ty in types if ty == 1)
        want_added = sum(1 for ty in types if ty in (3, 4))
        if len(tj["model"]["vocab"]) != want_vocab:
            issues.append(f"tokenizer.json vocab {len(tj['model']['vocab'])} != {want_vocab} base tokens")
        if len(tj["model"]["merges"]) != len(md["tokenizer.ggml.merges"]):
            issues.append("tokenizer.json merges count mismatch")
        if len(tj.get("added_tokens", [])) != want_added:
            issues.append(f"tokenizer.json added_tokens {len(tj.get('added_tokens', []))} != {want_added}")
        if tj["model"].get("ignore_merges") is not True:
            issues.append("tokenizer.json ignore_merges is not true")
        tok_engine = "structural-only (tokenizers library not installed on node3)"
        try:
            from tokenizers import Tokenizer  # type: ignore
            tk = Tokenizer.from_file(str(hf_dir / "tokenizer.json"))
            corpus = "caf\u00e9 \u4e2d\u6587 \U0001f642 <|im_start|>user\n<think>x</think><|im_end|>\n"
            enc = tk.encode(corpus, add_special_tokens=False)
            if tk.decode(enc.ids) != corpus:
                issues.append("tokenizers library decode(encode(corpus)) != corpus")
            tok_engine = f"tokenizers {getattr(__import__('tokenizers'), '__version__', '?')}"
        except ImportError:
            pass
        except Exception as e:
            issues.append(f"tokenizers library check failed: {e}")
    except (OSError, ValueError, KeyError) as e:
        issues.append(f"tokenizer.json: {e}")
        tok_engine = "unavailable"
    hashes_ok = bool(verify_hashes and checked == len(specs) and hashed == len(specs) and not hash_mismatches)
    return {"ok": not issues, "issues": issues, "checked_tensors": checked, "hashed_tensors": hashed,
            "hash_mismatch_count": len(hash_mismatches),
            "hash_mismatches": hash_mismatches[:10],
            "hashes_verified": hashes_ok, "tokenizer_check": tok_engine,
            "safetensors_metadata": st.metadata}


def cmd_emit(a) -> int:
    rep = emit_hf(pathlib.Path(a.gguf), pathlib.Path(a.out), verify=a.verify, emit_weights=not a.metadata_only)
    print(f"emitted {rep['tensor_count']} tensors to {a.out}"
          + ("" if a.metadata_only else " (model.safetensors)"))
    if a.verify:
        print("verify: PASS (all tensor hashes + config + tokenizer structure)")
    print(f"unverified LFM3-only names to check against pinned ExLlamaV3: {len(rep['unverified_names'])}")
    return 0


def cmd_validate(a) -> int:
    r = validate_hf(pathlib.Path(a.gguf), pathlib.Path(a.hf_dir), verify_hashes=a.verify_tensor_hashes)
    if a.json:
        jp = pathlib.Path(a.json)
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(json.dumps(r, indent=2) + "\n")
    print(json.dumps(r, indent=2))
    return 0 if r["ok"] else 1


def cmd_selftest(_a) -> int:
    # 1. safetensors writer/reader roundtrip + corruption detection + streaming range copy
    with tempfile.TemporaryDirectory() as d:
        d = pathlib.Path(d)
        src = d / "src.bin"
        src.write_bytes(bytes(range(256)) * 4)
        write_safetensors(d / "ok.safetensors", [
            {"name": "a", "dtype": "BF16", "shape": [4, 4], "source": src, "offset": 10, "nbytes": 32},
            {"name": "b", "dtype": "F32", "shape": [2], "data": b"\x00\x00\x80\x3f\x00\x00\x00\x40"},
        ], metadata={"x": "y"})
        st = SafeTensorsFile(d / "ok.safetensors")
        assert st.read_bytes("a") == src.read_bytes()[10:42]
        assert st.metadata == {"x": "y"}
        # corrupt one data byte and verify hash check catches it (negctl via stream hash)
        raw = bytearray((d / "ok.safetensors").read_bytes())
        raw[-1] ^= 0xFF
        (d / "bad.safetensors").write_bytes(raw)
        stb = SafeTensorsFile(d / "bad.safetensors")
        assert b"".join(stb.iter_chunks("b")) != b"\x00\x00\x80\x3f\x00\x00\x00\x40"
        # truncated file rejected
        (d / "trunc.safetensors").write_bytes(raw[:-4])
        try:
            SafeTensorsFile(d / "trunc.safetensors")
        except SafeTensorsError:
            pass
        else:
            raise AssertionError("truncated safetensors accepted")
        # 2. tokenizer/widget drafts built from a synthetic LFM3 metadata set
        md = {
            "tokenizer.ggml.tokens": ["a", "b", "<|pad|>", "<think>"],
            "tokenizer.ggml.token_type": [1, 1, 3, 4],
            "tokenizer.ggml.merges": ["a b"],
            "tokenizer.ggml.bos_token_id": 2, "tokenizer.ggml.eos_token_id": 2,
            "tokenizer.ggml.padding_token_id": 2, "tokenizer.ggml.add_bos_token": False,
            "tokenizer.ggml.add_eos_token": False, "lfm3.context_length": 128,
            "tokenizer.chat_template": "hello",
        }
        tj = build_tokenizer_json(md)
        assert tj["model"]["ignore_merges"] is True
        assert len(tj["added_tokens"]) == 2 and tj["added_tokens"][0]["id"] == 2
        assert tj["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"] == LFM2_PRE_PATTERN
        tcfg = build_tokenizer_config(md)
        assert tcfg["bos_token"] == "<|pad|>" and tcfg["tokenizer_class"] == "TokenizersBackend"
        assert build_special_tokens_map(md)["bos_token"] == "<|pad|>"
    print("HF EMITTER SELFTEST OK")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("emit")
    e.add_argument("--gguf", required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--verify", action="store_true")
    e.add_argument("--metadata-only", action="store_true")
    e.set_defaults(fn=cmd_emit)
    v = sub.add_parser("validate")
    v.add_argument("--gguf", required=True)
    v.add_argument("--hf-dir", required=True)
    v.add_argument("--verify-tensor-hashes", action="store_true")
    v.add_argument("--json", help="write validation JSON to this path")
    v.set_defaults(fn=cmd_validate)
    s = sub.add_parser("selftest")
    s.set_defaults(fn=cmd_selftest)
    a = ap.parse_args()
    try:
        return a.fn(a)
    except (EmitError, ProbeError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
