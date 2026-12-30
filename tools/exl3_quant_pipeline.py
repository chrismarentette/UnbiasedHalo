#!/usr/bin/env python3
"""EXL3 LFM3 quantizer orchestration + frozen-ruler scoring/gate harness (node3-owned tooling).

This is workstream (d) of the EXL3 bootstrap: it does NOT execute anything on node2 by itself.  It provides the
deterministic orchestration, receipts, gate evaluator, negctls and exact window/driver commands for the node2
ROCm10 EXL3 window (see docs/EXL3_QUANT_RUNBOOK.md).

Subcommands
-----------
  preflight     Validate G0 (lossless source/HF dir), G0b (frozen ruler), G0c (UH EXL3 CPU parity), pinned
                ExLlamaV3/venv smoke, and host memory/PSI/disk guards.  Emits a JSON receipt.
  quantize      Build/run the pinned ExLlamaV3 v1.7.6 convert.py command for 4.0 bpw primary or 3.0 bpw ladder,
                verify the output checkpoint (K/mul1/suh/svh finite), and emit a deterministic receipt.
  score         Run tools/exl3_score.py inside the isolated node2 venv to score the frozen ruler (and optional
                greedy prompts) for a model dir; emits TSV + .seg.json + receipt.
  gate          Evaluate G0/G0c/P0/P1 and descriptive 3.0 bpw / greedy-parity metrics from the receipts; emits a
                deterministic gate JSON and exits non-zero on a mandatory failure.
  window-plan   Emit the exact node2-exclusive-window.py + node2-run.py driver script and the exact window
                command (no execution).
  selftest      Run pure-Python unit tests/negctls (no GPU, no torch, no network).

Conventions
-----------
* Pinned ExLlamaV3: tag v1.7.6, commit ae654789ee8e6d836c6f9ff9f9fec0200454c850.
* Primary arm: 4.0 bpw, mul1 codebook, head_bits=6, embed_bits=16 (the ExLlamaV3 v1.7.6 defaults, matching the
  bootstrap probe footprint and tools/exl3_quantize.py).  The optional ladder arm is 3.0 bpw with the same flags.
* Ruler: data/quant_quality/v1_lfm3/set.ids.json (5 segments x 1,000 ids, frozen by the bootstrap workstream).
  Scoring is teacher-forced next-token logits with the same ids for every run; no mixed rulers, no external-pack
  claim.  Default convention is ids[:-1] -> ids[1:] = 999 next-token positions per segment (4,995 total), the same
  convention as tools/quant_quality.py and the bootstrap ruler; --bos prepends bos_token_id so all 1,000 ids per
  segment are targets (5,000 total).
* KL definition matches tools/quant_quality.py compare: KL(ref || run) over ref's top-64 tokens, both renormalized
  to that set, a missing token gets run's 64th log-probability.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pathlib
import re
import shlex
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from typing import Any, Iterable

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent

EXLLAMAV3_REPO = "https://github.com/turboderp-org/exllamav3"
EXLLAMAV3_TAG = "v1.7.6"
EXLLAMAV3_COMMIT = "ae654789ee8e6d836c6f9ff9f9fec0200454c850"
EXLLAMAV3_VERSION = "1.7.6"
MUL1_MULTIPLIER = 0x83DCD12D
MCG_MULTIPLIER = 0xCBAC1FED

SEGMENTS = ["code", "docs", "english", "multilingual", "agent"]
TOPK = 64
DEFAULT_RULER = ROOT / "data" / "quant_quality" / "v1_lfm3" / "set.ids.json"
DEFAULT_SOURCE_SET = ROOT / "data" / "quant_quality" / "v1"
DEFAULT_GGUF = pathlib.Path("/home/ctmar/models/LFM3-Omni-2B/LFM3-Omni-2B-BF16.gguf")
DEFAULT_SCORER = HERE / "exl3_score.py"

# Fixed greedy prompts for P0 termination and descriptive greedy token parity.
GREEDY_PROMPTS = [
    "The capital of France is",
    "def add(a, b):\n    return",
    "Q: What is 2 + 2?\nA:",
]

# Gate thresholds frozen in docs/EXL3_BOOTSTRAP.md (do not move them after seeing numbers).
P1_MAX_MEAN_KL = 0.08
P1_MIN_TOP1 = 0.90
P1_MAX_PPL_RATIO = 1.03
G0C_STRUCT_REL_TOL = 1e-4
G0C_CODEBOOK_REL_TOL = 2e-3
# Reload determinism (W1b):
#   * Compare ONLY same-policy fresh-process rescoring (same ruler/topk/bos/limit_positions/positions_total):
#     W1 compared a full 999-position/segment run against a --limit-positions 100 run, which changes tensor
#     geometry on ROCm and is not a load-determinism test.
#   * Calibrate the tolerance from a BF16-reference same-policy fresh-process reload baseline measured first.
#   * Keep hard caps on the baseline itself so a noisy environment cannot widen the tolerance without bound.
RELOAD_MAX_LOGP_DELTA = 1e-5          # absolute floor (also legacy name)
RELOAD_NOISE_FACTOR = 4.0             # exl3 delta <= max(floor, factor * bf16 baseline delta)
RELOAD_ARGMAX_FACTOR = 2              # exl3 argmax mismatches <= factor * bf16 baseline mismatches
RELOAD_BASELINE_HARD_MAX_LOGP_DELTA = 0.05
RELOAD_BASELINE_HARD_MAX_ARGMAX_FRAC = 0.02

# Quantizer flags pinned for both arms: ExLlamaV3 v1.7.6 defaults (head_bits=6, embed_bits=16) plus the mul1
# codebook and explicit calibration/shard/device settings; --no_swap is the integrated-GPU default made explicit.
PINNED_QUANT_FLAGS = {
    "codebook": "mul1",
    "head_bits": 6,
    "embed_bits": 16,
    "cal_rows": 250,
    "cal_cols": 2048,
    "shard_size": 8192,
    "devices": "0",
    "out_scales": "auto",
    "no_swap": True,
}

HOST_GUARD_DEFAULTS = {
    "min_avail_gib": 80.0,
    "max_psi_avg10": 5.0,
    "min_disk_free_gib": 15.0,
}


# ------------------------------------------------------------------------------------------------ utilities
def sha256_file(path: pathlib.Path, chunk: int = 8 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_json(path: pathlib.Path) -> Any:
    return json.loads(pathlib.Path(path).read_text(encoding="utf-8"))


def write_json(path: pathlib.Path, obj: Any) -> None:
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def read_mem_available_gib() -> float:
    for line in open("/proc/meminfo", encoding="utf-8"):
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / (1024.0 * 1024.0)
    return float("inf")


def read_psi_memory_avg10() -> float:
    try:
        for line in open("/proc/pressure/memory", encoding="utf-8"):
            if line.startswith("some "):
                for tok in line.split():
                    if tok.startswith("avg10="):
                        return float(tok.split("=", 1)[1])
    except OSError:
        pass
    return 0.0


def read_disk_free_gib(path: pathlib.Path) -> float:
    p = pathlib.Path(path)
    while not p.exists() and p != p.parent:
        p = p.parent
    st = shutil.disk_usage(p)
    return st.free / (1024.0 ** 3)


def run_cmd(cmd: list[str], *, timeout: float | None = None, cwd: pathlib.Path | None = None,
            env: dict[str, str] | None = None, log_path: pathlib.Path | None = None) -> dict:
    t0 = time.time()
    stdout = stderr = ""
    rc = None
    timed_out = False
    try:
        p = subprocess.run(cmd, cwd=str(cwd) if cwd else None, env=env, capture_output=True, text=True,
                           timeout=timeout, check=False)
        rc, stdout, stderr = p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired as e:
        timed_out = True
        rc = 124
        stdout = (e.stdout or "") if isinstance(e.stdout, str) else (e.stdout or b"").decode("utf-8", "replace")
        stderr = (e.stderr or "") if isinstance(e.stderr, str) else (e.stderr or b"").decode("utf-8", "replace")
        stderr += f"\nTIMEOUT after {timeout}s"
    except OSError as e:
        rc = 127
        stderr = f"OSError: {e}"
    dur = time.time() - t0
    if log_path is not None:
        log_path = pathlib.Path(log_path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(f"$ {' '.join(shlex.quote(x) for x in cmd)}\n\n--- stdout ---\n{stdout}\n"
                            f"--- stderr ---\n{stderr}\n", encoding="utf-8")
    return {"cmd": cmd, "rc": rc, "stdout": stdout, "stderr": stderr, "duration_s": dur,
            "timed_out": timed_out, "log": str(log_path) if log_path else None}


# ------------------------------------------------------------------------------------------------ safetensors
DTYPE_ITEMSIZE = {
    "BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1,
    "U16": 2, "I16": 2, "F16": 2, "BF16": 2,
    "U32": 4, "I32": 4, "F32": 4,
    "U64": 8, "I64": 8, "F64": 8,
}


def read_safetensors_header(path: pathlib.Path) -> dict:
    path = pathlib.Path(path)
    with open(path, "rb") as f:
        raw = f.read(8)
        if len(raw) != 8:
            raise ValueError(f"{path}: short safetensors length prefix")
        (hlen,) = struct.unpack("<Q", raw)
        if hlen == 0 or hlen > 100 << 20:
            raise ValueError(f"{path}: implausible safetensors header length {hlen}")
        hraw = f.read(hlen)
        if len(hraw) != hlen:
            raise ValueError(f"{path}: short safetensors header")
    header = json.loads(hraw.decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError(f"{path}: safetensors header is not an object")
    return header, 8 + hlen


def iter_safetensors(directory: pathlib.Path) -> Iterable[dict]:
    """Yield tensor entries from all .safetensors files in deterministic filename order."""
    for fp in sorted(pathlib.Path(directory).glob("*.safetensors")):
        header, data_start = read_safetensors_header(fp)
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            start, end = meta["data_offsets"]
            yield {
                "name": name, "dtype": meta["dtype"], "shape": meta["shape"],
                "file": fp, "data_start": data_start, "start": start, "end": end,
                "nbytes": end - start,
            }


def read_tensor_bytes(entry: dict) -> bytes:
    with open(entry["file"], "rb") as f:
        f.seek(entry["data_start"] + entry["start"])
        return f.read(entry["nbytes"])


def fp16_all_finite(data: bytes) -> tuple[bool, int]:
    if len(data) % 2:
        return False, 0
    bad = 0
    n = 0
    for (v,) in struct.iter_unpack("<e", data):
        n += 1
        if not math.isfinite(v):
            bad += 1
    return bad == 0, n


# ------------------------------------------------------------------------------------------------ validators
def validate_probe_json(probe: dict) -> dict:
    """G0 source lossless check from tools/exl3_bootstrap.py probe --json output."""
    issues: list[str] = []
    if probe.get("issues"):
        issues.extend(f"probe issue: {x}" for x in probe["issues"])
    types = probe.get("tensor_types") or {}
    if not isinstance(types, dict) or not types:
        issues.append("probe tensor_types missing")
    else:
        bad = {k: v for k, v in types.items() if k not in ("BF16", "F32", "F16")}
        if bad:
            issues.append(f"non-lossless tensor types present: {bad}")
    if probe.get("file_bytes") is not None and probe.get("data_start") is not None and \
            probe.get("total_tensor_bytes") is not None:
        if probe["file_bytes"] - probe["data_start"] != probe["total_tensor_bytes"]:
            issues.append("tensor bytes != file_bytes - data_start")
    else:
        issues.append("probe byte geometry missing")
    if probe.get("unmapped"):
        issues.append(f"unmapped tensors: {probe['unmapped'][:5]}")
    tmap = probe.get("proposed_tensor_map")
    if not isinstance(tmap, list) or len(tmap) != probe.get("tensor_count"):
        issues.append("proposed_tensor_map does not cover every tensor")
    cfg = probe.get("proposed_config") or {}
    if cfg.get("architectures") != ["Lfm3ForCausalLM"]:
        issues.append(f"proposed architectures={cfg.get('architectures')!r}")
    if cfg.get("model_type") != "lfm3":
        issues.append(f"proposed model_type={cfg.get('model_type')!r}")
    for key in ("hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads",
                "num_key_value_heads", "head_dim", "vocab_size", "norm_eps", "rope_parameters",
                "sliding_window", "layer_types", "conv_L_cache", "tie_word_embeddings"):
        if key not in cfg:
            issues.append(f"proposed config missing {key}")
    if len(cfg.get("layer_types") or []) != cfg.get("num_hidden_layers"):
        issues.append("layer_types length != num_hidden_layers")
    if cfg.get("conv_L_cache") != 7:
        issues.append(f"conv_L_cache={cfg.get('conv_L_cache')!r} != 7")
    if cfg.get("tie_word_embeddings") is not True:
        issues.append("tie_word_embeddings is not true")
    return {
        "ok": not issues, "issues": issues,
        "stats": {
            "tensor_count": probe.get("tensor_count"),
            "tensor_types": types,
            "file_bytes": probe.get("file_bytes"),
            "data_start": probe.get("data_start"),
            "total_tensor_bytes": probe.get("total_tensor_bytes"),
            "quantizable": len(probe.get("quantizable") or []),
            "dense_only": len(probe.get("dense_only") or []),
        },
    }


def validate_hf_dir(hf_dir: pathlib.Path, probe: dict | None = None,
                    bootstrap_validate: dict | None = None) -> dict:
    """G0 HF-dir structural check (+ optional exl3_hf.py validate --verify-tensor-hashes receipt)."""
    hf_dir = pathlib.Path(hf_dir)
    issues: list[str] = []
    if bootstrap_validate is not None:
        if not bootstrap_validate.get("ok"):
            issues.extend(f"exl3_hf validate: {x}" for x in bootstrap_validate.get("issues", []))
        if not bootstrap_validate.get("hashes_verified"):
            issues.append("exl3_hf validate did not verify tensor hashes")
    for name in ("config.json", "tokenizer.json"):
        if not (hf_dir / name).is_file():
            issues.append(f"missing {name}")
    st_files = sorted(hf_dir.glob("*.safetensors"))
    if not st_files:
        issues.append("missing model.safetensors")
    cfg = {}
    if (hf_dir / "config.json").is_file():
        try:
            cfg = read_json(hf_dir / "config.json")
        except Exception as e:
            issues.append(f"config.json: {e}")
        else:
            if cfg.get("architectures") != ["Lfm3ForCausalLM"]:
                issues.append(f"config architectures={cfg.get('architectures')!r}")
            if cfg.get("model_type") != "lfm3":
                issues.append(f"config model_type={cfg.get('model_type')!r}")
            for key in ("norm_eps", "rope_parameters", "layer_types", "conv_L_cache", "sliding_window"):
                if key not in cfg:
                    issues.append(f"config missing {key}")
            if cfg.get("conv_L_cache") != 7:
                issues.append(f"config conv_L_cache={cfg.get('conv_L_cache')!r} != 7")
            if cfg.get("tie_word_embeddings") is not True:
                issues.append("config tie_word_embeddings is not true")
            if len(cfg.get("layer_types") or []) != cfg.get("num_hidden_layers"):
                issues.append("config layer_types length != num_hidden_layers")
    tok = {}
    if (hf_dir / "tokenizer.json").is_file():
        try:
            tok = read_json(hf_dir / "tokenizer.json")
        except Exception as e:
            issues.append(f"tokenizer.json: {e}")
        else:
            model = tok.get("model") or {}
            if model.get("type") != "BPE":
                issues.append(f"tokenizer model type={model.get('type')!r}")
            if model.get("ignore_merges") is not True:
                issues.append("tokenizer ignore_merges is not true")
            if not model.get("vocab"):
                issues.append("tokenizer vocab missing")
            if not tok.get("added_tokens"):
                issues.append("tokenizer added_tokens missing")
    names: set[str] = set()
    total_bytes = 0
    try:
        for e in iter_safetensors(hf_dir):
            if e["name"] in names:
                issues.append(f"duplicate safetensors tensor {e['name']}")
            names.add(e["name"])
            total_bytes += e["nbytes"]
            if e["dtype"] not in ("BF16", "F32", "F16"):
                issues.append(f"{e['name']}: unexpected dtype {e['dtype']}")
    except Exception as e:
        issues.append(f"safetensors: {e}")
    if probe is not None:
        if len(names) != probe.get("tensor_count"):
            issues.append(f"safetensors tensor count {len(names)} != probe {probe.get('tensor_count')}")
        tmap = probe.get("proposed_tensor_map") or []
        want = {row.get("hf") or row.get("hf_name") or row.get("hf_proposed")
                for row in tmap if isinstance(row, dict)}
        want.discard(None)
        if want and names != want:
            missing = sorted(want - names)[:5]
            extra = sorted(names - want)[:5]
            issues.append(f"safetensors names differ from probe map: missing {missing}, extra {extra}")
        if probe.get("total_tensor_bytes") is not None and total_bytes != probe["total_tensor_bytes"]:
            issues.append(f"safetensors total bytes {total_bytes} != probe {probe['total_tensor_bytes']}")
    return {
        "ok": not issues, "issues": issues,
        "stats": {
            "tensor_count": len(names), "total_tensor_bytes": total_bytes,
            "config_architectures": cfg.get("architectures"),
            "tokenizer_vocab": len((tok.get("model") or {}).get("vocab") or {}),
            "tokenizer_added": len(tok.get("added_tokens") or []),
            "hashes_verified": bool(bootstrap_validate and bootstrap_validate.get("hashes_verified")),
        },
    }


def validate_ruler(ruler_path: pathlib.Path, source_set_dir: pathlib.Path | None = None) -> dict:
    """G0b frozen LFM3 ruler check; rejects mixed/extra segments and source-text hash drift."""
    ruler_path = pathlib.Path(ruler_path)
    issues: list[str] = []
    if not ruler_path.is_file():
        return {"ok": False, "issues": [f"missing ruler {ruler_path}"], "stats": {}}
    try:
        d = read_json(ruler_path)
    except Exception as e:
        return {"ok": False, "issues": [f"ruler JSON: {e}"], "stats": {}}
    if d.get("version") != "v1_lfm3":
        issues.append(f"version={d.get('version')!r} != 'v1_lfm3'")
    if d.get("seg_tokens") != 1000:
        issues.append(f"seg_tokens={d.get('seg_tokens')!r} != 1000")
    if d.get("roundtrip_exact") is not True:
        issues.append("roundtrip_exact is not true")
    segs = d.get("segments") or []
    names = [s.get("name") for s in segs]
    if names != SEGMENTS:
        issues.append(f"segments {names!r} != {SEGMENTS!r} (mixed/extra ruler rejected)")
    for s in segs:
        ids = s.get("ids") or []
        if len(ids) != 1000:
            issues.append(f"segment {s.get('name')}: {len(ids)} ids != 1000")
        if any((not isinstance(i, int)) or i < 0 or i >= 128000 for i in ids):
            issues.append(f"segment {s.get('name')}: token id out of range")
    hashes = d.get("source_text_sha256") or {}
    if set(hashes) != set(SEGMENTS):
        issues.append(f"source_text_sha256 keys {sorted(hashes)} != {SEGMENTS}")
    if source_set_dir is not None:
        sd = pathlib.Path(source_set_dir)
        for name in SEGMENTS:
            fp = sd / f"{name}.txt"
            if not fp.is_file():
                issues.append(f"source text missing: {fp}")
                continue
            got = sha256_file(fp)
            if hashes.get(name) != got:
                issues.append(f"source_text_sha256[{name}] mismatch: ruler {hashes.get(name)} != {got}")
    return {
        "ok": not issues, "issues": issues,
        "stats": {
            "ruler_sha256": sha256_file(ruler_path),
            "segments": names, "seg_tokens": d.get("seg_tokens"),
            "total_positions_bos": sum(len(s.get("ids") or []) for s in segs),
            "total_positions_no_bos": sum(max(0, len(s.get("ids") or []) - 1) for s in segs),
            "gguf": d.get("gguf"), "tokenizer": d.get("tokenizer"),
        },
    }


def validate_g0c(report: dict) -> dict:
    """G0c UH EXL3 CPU kernel vs numpy reference parity receipt check."""
    issues: list[str] = []
    if not report.get("ok"):
        issues.append("g0c report ok is not true")
    if report.get("tier", 0) < 1:
        issues.append(f"g0c tier={report.get('tier')} < 1")
    if report.get("structural_rel_tol", 1.0) > G0C_STRUCT_REL_TOL:
        issues.append(f"structural_rel_tol {report.get('structural_rel_tol')} > {G0C_STRUCT_REL_TOL}")
    if report.get("codebook_rel_tol", 1.0) > G0C_CODEBOOK_REL_TOL:
        issues.append(f"codebook_rel_tol {report.get('codebook_rel_tol')} > {G0C_CODEBOOK_REL_TOL}")
    rows = report.get("rows") or []
    if not rows:
        issues.append("g0c rows missing")
    for r in rows:
        if not r.get("ok"):
            issues.append(f"g0c row failed: {r.get('k')}x{r.get('n')} K={r.get('K')}")
            break
    neg = report.get("negctl") or {}
    if not neg.get("ok"):
        issues.append("g0c negctl not ok")
    if neg.get("svh_x2_rel", 0.0) <= 0.1:
        issues.append(f"g0c negctl svh_x2_rel={neg.get('svh_x2_rel')} <= 0.1")
    if neg.get("trellis_corrupt_rel", 0.0) <= 1e-3:
        issues.append(f"g0c negctl trellis_corrupt_rel={neg.get('trellis_corrupt_rel')} <= 1e-3")
    return {"ok": not issues, "issues": issues, "stats": {
        "tier": report.get("tier"), "rows": len(rows),
        "structural_rel_tol": report.get("structural_rel_tol"),
        "codebook_rel_tol": report.get("codebook_rel_tol"),
        "negctl": neg,
    }}


def _module_role(key: str) -> str:
    """Classify an ExLlamaV3 module key for bitrate expectations."""
    k = key.strip(".")
    tail = k.rsplit(".", 1)[-1]
    if k == "lm_head" or tail == "lm_head":
        return "head"
    if k == "model.embed_tokens" or tail == "embed_tokens" or k.endswith("embed_tokens"):
        return "embed"
    return "decoder"


def _expected_module_bits(key: str, decoder_bits: float, head_bits: int, embed_bits: int) -> float:
    role = _module_role(key)
    if role == "head":
        return float(head_bits)
    if role == "embed":
        return float(embed_bits)
    return float(decoder_bits)


def validate_output_dir(out_dir: pathlib.Path, expected_bits: float, expected_head_bits: int = 6,
                        expected_codebook: str = "mul1", expected_version: str = EXLLAMAV3_VERSION,
                        expected_embed_bits: int = 16) -> dict:
    """Verify an ExLlamaV3 EXL3 checkpoint: config K/mul1, per-module K (decoder/head/embed), scales finite.

    ExLlamaV3 quantizes the decoder matrices at `--bits`, the lm_head at `--head_bits` (default 6), and the
    embedding at `--embed_bits` (default 16 = dense).  A valid 4.0 bpw checkpoint therefore has decoder K=4 and
    lm_head K=6; the validator must accept that instead of requiring every exl3 module at K=4.
    """
    out_dir = pathlib.Path(out_dir)
    issues: list[str] = []
    stats: dict[str, Any] = {}
    if not out_dir.is_dir():
        return {"ok": False, "issues": [f"output dir missing: {out_dir}"], "stats": {}}
    cfg_path = out_dir / "config.json"
    qcfg = {}
    if not cfg_path.is_file():
        issues.append("missing config.json")
    else:
        try:
            cfg = read_json(cfg_path)
            qcfg = cfg.get("quantization_config") or {}
        except Exception as e:
            issues.append(f"config.json: {e}")
    if qcfg.get("quant_method") != "exl3":
        issues.append(f"quant_method={qcfg.get('quant_method')!r} != 'exl3'")
    if qcfg.get("version") != expected_version:
        issues.append(f"quantization_config version={qcfg.get('version')!r} != {expected_version!r}")
    try:
        bits = float(qcfg.get("bits"))
    except (TypeError, ValueError):
        bits = None
        issues.append(f"quantization_config bits={qcfg.get('bits')!r} is not numeric")
    if bits is not None and abs(bits - float(expected_bits)) > 1e-6:
        issues.append(f"bits={bits} != {expected_bits}")
    if qcfg.get("head_bits") != expected_head_bits:
        issues.append(f"head_bits={qcfg.get('head_bits')!r} != {expected_head_bits}")
    if qcfg.get("codebook") != expected_codebook:
        issues.append(f"codebook={qcfg.get('codebook')!r} != {expected_codebook!r}")

    qc_path = out_dir / "quantization_config.json"
    storage = {}
    if not qc_path.is_file():
        issues.append("missing quantization_config.json")
    else:
        try:
            storage = (read_json(qc_path).get("tensor_storage") or {})
        except Exception as e:
            issues.append(f"quantization_config.json: {e}")
    exl3_modules = {k: v for k, v in storage.items() if isinstance(v, dict) and v.get("quant_format") == "exl3"}
    if not exl3_modules:
        issues.append("no exl3 modules in quantization_config.json tensor_storage")
    roles = {_module_role(k) for k in exl3_modules}
    if expected_head_bits != 16 and "head" not in roles:
        issues.append(f"no EXL3 lm_head module at head_bits={expected_head_bits}")
    if expected_embed_bits != 16 and "embed" not in roles:
        issues.append(f"no EXL3 embedding module at embed_bits={expected_embed_bits}")
    for key, v in exl3_modules.items():
        role = _module_role(key)
        want_bits = _expected_module_bits(key, expected_bits, expected_head_bits, expected_embed_bits)
        if want_bits == 16.0:
            issues.append(f"{key}: {role} module is EXL3 but expected dense (bits=16)")
            break
        bpw = v.get("bits_per_weight")
        if bpw is None or abs(float(bpw) - want_bits) > 1e-6:
            issues.append(f"{key}: bits_per_weight={bpw!r} != {want_bits} ({role})")
            break
        if expected_codebook == "mul1" and v.get("mul1_multiplier") != MUL1_MULTIPLIER:
            issues.append(f"{key}: mul1_multiplier={v.get('mul1_multiplier')!r} != {MUL1_MULTIPLIER}")
            break
        if expected_codebook == "mcg" and v.get("mcg_multiplier") != MCG_MULTIPLIER:
            issues.append(f"{key}: mcg_multiplier={v.get('mcg_multiplier')!r} != {MCG_MULTIPLIER}")
            break

    entries: dict[str, dict] = {}
    try:
        for e in iter_safetensors(out_dir):
            if e["name"] in entries:
                issues.append(f"duplicate tensor {e['name']}")
            entries[e["name"]] = e
    except Exception as e:
        issues.append(f"safetensors: {e}")
    checked_scales = 0
    checked_trellis = 0
    for key in exl3_modules:
        role = _module_role(key)
        want_bits = _expected_module_bits(key, expected_bits, expected_head_bits, expected_embed_bits)
        te = entries.get(f"{key}.trellis")
        suh = entries.get(f"{key}.suh")
        svh = entries.get(f"{key}.svh")
        if te is None or suh is None or svh is None:
            issues.append(f"{key}: missing trellis/suh/svh")
            break
        if expected_codebook in ("mul1", "mcg"):
            marker = expected_codebook
            want_mult = MUL1_MULTIPLIER if marker == "mul1" else MCG_MULTIPLIER
            mk = entries.get(f"{key}.{marker}")
            if mk is None:
                issues.append(f"{key}: missing {marker} marker")
                break
            if mk["dtype"] != "I32" or mk["nbytes"] != 4:
                issues.append(f"{key}.{marker} dtype/size {mk['dtype']}/{mk['nbytes']} != I32/4")
                break
            got_mult = struct.unpack("<I", read_tensor_bytes(mk))[0]
            if got_mult != want_mult:
                issues.append(f"{key}.{marker} value={got_mult:#x} != {want_mult:#x}")
                break
        if te["dtype"] != "I16":
            issues.append(f"{key}.trellis dtype={te['dtype']} != I16")
            break
        shape = te["shape"]
        want_k = int(round(want_bits))
        if len(shape) != 3 or int(shape[-1]) != 16 * want_k:
            issues.append(f"{key}.trellis shape={shape} does not encode K={want_bits} ({role})")
            break
        if suh["dtype"] != "F16" or svh["dtype"] != "F16":
            issues.append(f"{key}: suh/svh dtype {suh['dtype']}/{svh['dtype']} != F16")
            break
        if len(suh["shape"]) != 1 or int(suh["shape"][0]) != int(shape[0]) * 16:
            issues.append(f"{key}: suh shape {suh['shape']} != [{int(shape[0]) * 16}]")
            break
        if len(svh["shape"]) != 1 or int(svh["shape"][0]) != int(shape[1]) * 16:
            issues.append(f"{key}: svh shape {svh['shape']} != [{int(shape[1]) * 16}]")
            break
        ok_u, n_u = fp16_all_finite(read_tensor_bytes(suh))
        ok_v, n_v = fp16_all_finite(read_tensor_bytes(svh))
        checked_scales += 2
        checked_trellis += 1
        if not ok_u or not ok_v:
            issues.append(f"{key}: non-finite suh/svh")
            break
    stats = {
        "exl3_modules": len(exl3_modules),
        "dense_modules": len(storage) - len(exl3_modules),
        "tensors": len(entries),
        "checked_trellis": checked_trellis,
        "checked_scale_tensors": checked_scales,
        "bits": bits, "head_bits": qcfg.get("head_bits"), "embed_bits": expected_embed_bits,
        "codebook": qcfg.get("codebook"), "version": qcfg.get("version"),
    }
    return {"ok": not issues, "issues": issues, "stats": stats}


# ------------------------------------------------------------------------------------------------ quantize
def build_quantize_command(python: str, convert_py: pathlib.Path, hf_dir: pathlib.Path, out_dir: pathlib.Path,
                           work_dir: pathlib.Path, bits: float, *, head_bits: int = 6, embed_bits: int = 16,
                           codebook: str = "mul1", cal_rows: int = 250, cal_cols: int = 2048,
                           shard_size: int = 8192, devices: str = "0", out_scales: str = "auto",
                           no_swap: bool = True, resume: bool = False) -> list[str]:
    cmd = [
        python, str(convert_py),
        "-i", str(hf_dir),
        "-o", str(out_dir),
        "-w", str(work_dir),
        "-b", str(bits),
        "-hb", str(head_bits),
        "-eb", str(embed_bits),
        "-cb", str(codebook),
        "-cr", str(cal_rows),
        "-cc", str(cal_cols),
        "-ss", str(shard_size),
        "-d", str(devices),
        "--out_scales", str(out_scales),
    ]
    if no_swap:
        cmd.append("--no_swap")
    if resume:
        cmd.append("-r")
    return cmd


def sha256_manifest(directory: pathlib.Path) -> dict:
    directory = pathlib.Path(directory)
    out = {}
    for p in sorted(directory.rglob("*")):
        if p.is_file():
            rel = str(p.relative_to(directory))
            out[rel] = {"size": p.stat().st_size, "sha256": sha256_file(p)}
    return out


def cmd_quantize(a) -> int:
    convert_py = pathlib.Path(a.convert_py)
    hf_dir = pathlib.Path(a.hf_dir)
    out_dir = pathlib.Path(a.out_dir)
    work_dir = pathlib.Path(a.work_dir)
    receipt_path = pathlib.Path(a.receipt)
    cmd = build_quantize_command(
        a.python, convert_py, hf_dir, out_dir, work_dir, a.bits,
        head_bits=a.head_bits, embed_bits=a.embed_bits, codebook=a.codebook,
        cal_rows=a.cal_rows, cal_cols=a.cal_cols, shard_size=a.shard_size,
        devices=a.devices, out_scales=a.out_scales, no_swap=not a.allow_swap, resume=a.resume,
    )
    wrap = shlex.split(a.wrap) if a.wrap else []
    full_cmd = wrap + cmd
    receipt = {
        "kind": "exl3_quantize_receipt",
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "bits": a.bits, "head_bits": a.head_bits, "embed_bits": a.embed_bits,
        "codebook": a.codebook, "hf_dir": str(hf_dir), "out_dir": str(out_dir),
        "work_dir": str(work_dir), "convert_py": str(convert_py),
        "pinned_exllamav3": {"tag": EXLLAMAV3_TAG, "commit": EXLLAMAV3_COMMIT},
        "command": full_cmd, "dry_run": bool(a.dry_run),
    }
    if a.dry_run:
        print(" ".join(shlex.quote(x) for x in full_cmd))
        if a.receipt:
            write_json(receipt_path, receipt)
        return 0
    if not convert_py.is_file():
        print(f"ERROR: convert.py not found: {convert_py}", file=sys.stderr)
        return 2
    if not hf_dir.is_dir():
        print(f"ERROR: HF input dir not found: {hf_dir}", file=sys.stderr)
        return 2
    log_path = receipt_path.with_suffix(receipt_path.suffix + ".log")
    res = run_cmd(full_cmd, timeout=a.timeout, log_path=log_path)
    receipt["result"] = {k: res[k] for k in ("rc", "duration_s", "timed_out", "log")}
    receipt["ok"] = res["rc"] == 0
    if res["rc"] == 0 and not a.skip_verify:
        vr = validate_output_dir(out_dir, a.bits, expected_head_bits=a.head_bits,
                                 expected_codebook=a.codebook, expected_embed_bits=a.embed_bits)
        receipt["output_verify"] = vr
        receipt["ok"] = bool(vr["ok"])
        receipt["output_manifest"] = sha256_manifest(out_dir)
    write_json(receipt_path, receipt)
    if not receipt["ok"]:
        print(f"QUANTIZE FAILED rc={res['rc']} issues={receipt.get('output_verify', {}).get('issues')}",
              file=sys.stderr)
        return 1
    print(f"QUANTIZE OK bits={a.bits} out={out_dir} duration={res['duration_s']:.1f}s")
    return 0


# ------------------------------------------------------------------------------------------------ scoring
def build_score_command(python: str, scorer: pathlib.Path, model_dir: pathlib.Path, ids: pathlib.Path,
                        out_tsv: pathlib.Path, seg_json: pathlib.Path, *, device: str = "cuda:0",
                        topk: int = TOPK, bos: bool = False, limit_positions: int | None = None,
                        greedy_out: pathlib.Path | None = None, max_new_tokens: int = 128) -> list[str]:
    cmd = [
        python, str(scorer), "score",
        "--model-dir", str(model_dir),
        "--ids", str(ids),
        "--out", str(out_tsv),
        "--seg-json", str(seg_json),
        "--device", device,
        "--topk", str(topk),
    ]
    cmd.append("--bos" if bos else "--no-bos")
    if limit_positions:
        cmd += ["--limit-positions", str(limit_positions)]
    if greedy_out is not None:
        cmd += ["--greedy-out", str(greedy_out), "--max-new-tokens", str(max_new_tokens)]
    return cmd


def cmd_score(a) -> int:
    out_tsv = pathlib.Path(a.out)
    seg_json = pathlib.Path(a.seg_json) if a.seg_json else pathlib.Path(str(out_tsv) + ".seg.json")
    receipt_path = pathlib.Path(a.receipt)
    greedy_out = pathlib.Path(a.greedy_out) if a.greedy_out else None
    cmd = build_score_command(
        a.python, pathlib.Path(a.scorer), pathlib.Path(a.model_dir), pathlib.Path(a.ids),
        out_tsv, seg_json, device=a.device, topk=a.topk, bos=a.bos,
        limit_positions=a.limit_positions, greedy_out=greedy_out, max_new_tokens=a.max_new_tokens,
    )
    wrap = shlex.split(a.wrap) if a.wrap else []
    full_cmd = wrap + cmd
    receipt = {
        "kind": "exl3_score_receipt",
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model_dir": str(a.model_dir), "ids": str(a.ids), "out": str(out_tsv),
        "seg_json": str(seg_json), "greedy_out": str(greedy_out) if greedy_out else None,
        "bos": a.bos, "topk": a.topk, "limit_positions": a.limit_positions,
        "command": full_cmd, "dry_run": bool(a.dry_run),
    }
    if a.dry_run:
        print(" ".join(shlex.quote(x) for x in full_cmd))
        if a.receipt:
            write_json(receipt_path, receipt)
        return 0
    log_path = receipt_path.with_suffix(receipt_path.suffix + ".log")
    res = run_cmd(full_cmd, timeout=a.timeout, log_path=log_path)
    receipt["result"] = {k: res[k] for k in ("rc", "duration_s", "timed_out", "log")}
    receipt["ok"] = res["rc"] == 0
    if res["rc"] == 0:
        for p in (out_tsv, seg_json, greedy_out):
            if p is not None and pathlib.Path(p).is_file():
                receipt.setdefault("outputs", {})[str(p)] = {
                    "size": pathlib.Path(p).stat().st_size, "sha256": sha256_file(pathlib.Path(p)),
                }
        if seg_json.is_file():
            receipt["score_metadata"] = read_json(seg_json).get("metadata", {})
    write_json(receipt_path, receipt)
    if not receipt["ok"]:
        print(f"SCORE FAILED rc={res['rc']} see {log_path}", file=sys.stderr)
        return 1
    print(f"SCORE OK model={a.model_dir} out={out_tsv} duration={res['duration_s']:.1f}s")
    return 0


def build_greedy_command(python: str, scorer: pathlib.Path, model_dir: pathlib.Path,
                         greedy_out: pathlib.Path, *, ids: pathlib.Path | None = None,
                         device: str = "cuda:0", max_new_tokens: int = 128, greedy_repeat: int = 2,
                         greedy_prompts: pathlib.Path | None = None) -> list[str]:
    cmd = [
        python, str(scorer), "greedy",
        "--model-dir", str(model_dir),
        "--greedy-out", str(greedy_out),
        "--device", device,
        "--max-new-tokens", str(max_new_tokens),
        "--greedy-repeat", str(greedy_repeat),
    ]
    if ids is not None:
        cmd += ["--ids", str(ids)]
    if greedy_prompts is not None:
        cmd += ["--greedy-prompts", str(greedy_prompts)]
    return cmd


def cmd_greedy(a) -> int:
    greedy_out = pathlib.Path(a.greedy_out)
    receipt_path = pathlib.Path(a.receipt)
    cmd = build_greedy_command(
        a.python, pathlib.Path(a.scorer), pathlib.Path(a.model_dir), greedy_out,
        ids=pathlib.Path(a.ids) if a.ids else None, device=a.device,
        max_new_tokens=a.max_new_tokens, greedy_repeat=a.greedy_repeat,
        greedy_prompts=pathlib.Path(a.greedy_prompts) if a.greedy_prompts else None,
    )
    wrap = shlex.split(a.wrap) if a.wrap else []
    full_cmd = wrap + cmd
    receipt = {
        "kind": "exl3_greedy_receipt",
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model_dir": str(a.model_dir), "ids": str(a.ids) if a.ids else None,
        "greedy_out": str(greedy_out), "max_new_tokens": a.max_new_tokens,
        "greedy_repeat": a.greedy_repeat, "command": full_cmd, "dry_run": bool(a.dry_run),
    }
    if a.dry_run:
        print(" ".join(shlex.quote(x) for x in full_cmd))
        write_json(receipt_path, receipt)
        return 0
    log_path = receipt_path.with_suffix(receipt_path.suffix + ".log")
    res = run_cmd(full_cmd, timeout=a.timeout, log_path=log_path)
    receipt["result"] = {k: res[k] for k in ("rc", "duration_s", "timed_out", "log")}
    receipt["ok"] = res["rc"] == 0
    if res["rc"] == 0 and greedy_out.is_file():
        receipt["outputs"] = {str(greedy_out): {
            "size": greedy_out.stat().st_size, "sha256": sha256_file(greedy_out)}}
    write_json(receipt_path, receipt)
    if not receipt["ok"]:
        print(f"GREEDY FAILED rc={res['rc']} see {log_path}", file=sys.stderr)
        return 1
    print(f"GREEDY OK model={a.model_dir} out={greedy_out} duration={res['duration_s']:.1f}s")
    return 0


# ------------------------------------------------------------------------------------------------ gate
def read_run(tsv_path: pathlib.Path) -> tuple[dict, dict]:
    tsv_path = pathlib.Path(tsv_path)
    rows = tsv_path.read_text(encoding="utf-8").splitlines()
    seg_doc = read_json(pathlib.Path(str(tsv_path) + ".seg.json"))
    segs = seg_doc["segments"]
    out: dict[str, dict] = {}
    for s in segs:
        d: dict[int, tuple] = {}
        for line in rows[s["first_line"]:s["end_line"]]:
            f = line.split("\t")
            if len(f) < 8 + TOPK:
                continue
            topk = [(int(x), float(y)) for x, y in (z.split(":") for z in f[8:8 + TOPK])]
            d[int(f[0])] = (int(f[1]), float(f[2]), int(f[3]), topk)
        out[s["name"]] = d
    return out, seg_doc.get("metadata", {})


def compare_pair(ref: dict, run: dict, ref_meta: dict | None = None, run_meta: dict | None = None,
                 require_same_targets: bool = True) -> dict:
    """KL/top-1/PPL of run vs ref using the same definition as tools/quant_quality.py compare."""
    issues: list[str] = []
    if ref_meta is not None and run_meta is not None:
        if ref_meta.get("ruler_sha256") != run_meta.get("ruler_sha256"):
            issues.append("ruler_sha256 mismatch (mixed rulers rejected)")
        if ref_meta.get("topk") != run_meta.get("topk"):
            issues.append(f"topk mismatch {ref_meta.get('topk')} != {run_meta.get('topk')}")
        if ref_meta.get("bos") != run_meta.get("bos"):
            issues.append(f"bos convention mismatch {ref_meta.get('bos')} != {run_meta.get('bos')}")
    res: dict[str, dict] = {}
    allk: list[float] = []
    tot = {"n": 0, "agree": 0, "nll_r": 0.0, "nll_a": 0.0, "kl": 0.0,
           "max_abs_target_logp_delta": 0.0, "max_abs_topk_logp_delta": 0.0, "argmax_mismatch": 0}
    for name, rr in ref.items():
        ra = run.get(name, {})
        pos = sorted(set(rr) & set(ra))
        n = agree = 0
        kls: list[float] = []
        nll_r = nll_a = 0.0
        max_td = max_kd = 0.0
        argmax_mismatch = 0
        for q in pos:
            tr, lr, topr, kr = rr[q]
            ta, la, topa, ka = ra[q]
            if tr != ta:
                if require_same_targets:
                    issues.append(f"{name} pos {q}: target {tr} != {ta} (not the same text/ruler)")
                    continue
            n += 1
            agree += int(topr == topa)
            if topr != topa:
                argmax_mismatch += 1
            nll_r -= lr
            nll_a -= la
            max_td = max(max_td, abs(lr - la))
            da = dict(ka)
            floor = min(b for _, b in ka)
            for idx, val in kr:
                max_kd = max(max_kd, abs(val - da.get(idx, floor)))
            pr = [math.exp(b) for _, b in kr]
            pa = [math.exp(da.get(i, floor)) for i, _ in kr]
            sr, sa = sum(pr), sum(pa)
            kl = sum((x / sr) * math.log((x / sr) / (y / sa)) for x, y in zip(pr, pa) if x > 0)
            kls.append(kl)
        allk += kls
        if n:
            res[name] = {
                "positions": n, "top1": agree / n, "kl": sum(kls) / n,
                "kl_median": sorted(kls)[len(kls) // 2],
                "ppl_ref": math.exp(nll_r / n), "ppl": math.exp(nll_a / n),
                "ppl_ratio": math.exp(nll_a / n) / math.exp(nll_r / n),
                "max_abs_target_logp_delta": max_td,
                "max_abs_topk_logp_delta": max_kd,
                "argmax_mismatch": argmax_mismatch,
            }
        tot["n"] += n
        tot["agree"] += agree
        tot["nll_r"] += nll_r
        tot["nll_a"] += nll_a
        tot["kl"] += sum(kls)
        tot["max_abs_target_logp_delta"] = max(tot["max_abs_target_logp_delta"], max_td)
        tot["max_abs_topk_logp_delta"] = max(tot["max_abs_topk_logp_delta"], max_kd)
        tot["argmax_mismatch"] += argmax_mismatch
    n = max(tot["n"], 1)
    allk.sort()
    res["all"] = {
        "positions": tot["n"], "top1": tot["agree"] / n, "kl": tot["kl"] / n,
        "kl_median": sorted(allk)[len(allk) // 2] if allk else float("nan"),
        "kl_p99": allk[int(0.99 * (len(allk) - 1))] if allk else float("nan"),
        "ppl_ref": math.exp(tot["nll_r"] / n), "ppl": math.exp(tot["nll_a"] / n),
        "ppl_ratio": math.exp(tot["nll_a"] / n) / math.exp(tot["nll_r"] / n),
        "max_abs_target_logp_delta": tot["max_abs_target_logp_delta"],
        "max_abs_topk_logp_delta": tot["max_abs_topk_logp_delta"],
        "argmax_mismatch": tot["argmax_mismatch"],
    }
    return {"ok": not issues, "issues": issues, "metrics": res}


def _check_repetition_loop(token_ids: list[int]) -> dict:
    max_run = 0
    cur = 0
    prev = None
    for t in token_ids:
        if t == prev:
            cur += 1
        else:
            cur = 1
            prev = t
        max_run = max(max_run, cur)
    max_pattern = 1
    for p in range(2, 9):
        i = 0
        while i + p <= len(token_ids):
            pat = token_ids[i:i + p]
            reps = 1
            j = i + p
            while j + p <= len(token_ids) and token_ids[j:j + p] == pat:
                reps += 1
                j += p
            max_pattern = max(max_pattern, reps)
            i = j if reps > 1 else i + 1
    loop = max_run >= 32 or max_pattern >= 16
    return {"loop_detected": loop, "max_token_run": max_run, "max_pattern_repeat": max_pattern}


def validate_greedy(doc: dict, expected_prompts: int = 3) -> dict:
    """Validate one bounded greedy document (finite/no-error/bounded/deterministic policy).

    W1 root cause: ExLlamaV3's greedy sampler masks the padded vocabulary tail to -inf in-place, so the old
    full-padded-tensor finiteness check failed identically on BF16 ref and exl3_4.  The scorer now checks only
    actual-vocab logits.  The base model also repeats under naked-prompt greedy decoding (ref repeats " is"
    x128); repetition is therefore reported descriptively and judged only through bounded termination length
    plus identical policy/EOS parity with the BF16 reference (no waiver: non-finite/error/unbounded/non-
    deterministic/argmax-mismatch cases still fail closed).
    """
    issues: list[str] = []
    prompts = doc.get("prompts") or []
    if len(prompts) != expected_prompts:
        issues.append(f"greedy prompts {len(prompts)} != {expected_prompts}")
    max_new = doc.get("max_new_tokens")
    if not isinstance(max_new, int) or isinstance(max_new, bool) or max_new <= 0:
        issues.append(f"invalid max_new_tokens={max_new!r}")
        max_new = None
    repeats = doc.get("greedy_repeats")
    if not isinstance(repeats, int) or repeats < 2:
        issues.append(f"deterministic greedy evidence missing: greedy_repeats={repeats!r} < 2")
    sampler = doc.get("sampler")
    if not isinstance(sampler, str) or not any(k in sampler for k in ("Greedy", "Argmax")):
        issues.append(f"unexpected greedy sampler={sampler!r}")
    stop_on_loop = bool(doc.get("stop_on_loop", False))
    allowed_eos = {"stop_token", "max_new_tokens", "end_filter"}
    if stop_on_loop:
        allowed_eos.add("loop_detected")
    for i, p in enumerate(prompts):
        if p.get("error") is not None:
            issues.append(f"prompt {i}: error={p.get('error')!r}")
        reason = p.get("eos_reason")
        if reason not in allowed_eos:
            issues.append(f"prompt {i}: eos_reason={reason!r} not in {sorted(allowed_eos)}")
        if not p.get("logits_finite", False):
            issues.append(f"prompt {i}: non-finite logits (actual-vocab)")
        ids = p.get("token_ids") or []
        if not ids:
            issues.append(f"prompt {i}: no tokens generated")
        if max_new is not None and len(ids) > max_new:
            issues.append(f"prompt {i}: generated {len(ids)} tokens > max_new_tokens={max_new}")
        if p.get("new_tokens") is not None and int(p.get("new_tokens")) != len(ids):
            issues.append(f"prompt {i}: new_tokens={p.get('new_tokens')} != len(token_ids)={len(ids)}")
        if p.get("argmax_matches_tokens") is not True:
            issues.append(f"prompt {i}: argmax_matches_tokens={p.get('argmax_matches_tokens')!r}")
        if p.get("argmaxes") is not None:
            try:
                if [int(x) for x in p.get("argmaxes")] != [int(x) for x in ids]:
                    issues.append(f"prompt {i}: argmaxes != token_ids")
            except Exception:
                issues.append(f"prompt {i}: malformed argmaxes")
        rep_ids = p.get("repeat_token_ids")
        if not isinstance(rep_ids, list) or len(rep_ids) < 2:
            issues.append(f"prompt {i}: deterministic repeat_token_ids missing (<2 runs)")
        else:
            if repeats is not None and len(rep_ids) != repeats:
                issues.append(f"prompt {i}: repeat_token_ids len {len(rep_ids)} != greedy_repeats={repeats}")
            if any(list(r) != list(ids) for r in rep_ids):
                issues.append(f"prompt {i}: greedy repeats are not deterministic")
        rep_eos = p.get("repeat_eos_reasons")
        if not isinstance(rep_eos, list) or len(rep_eos) < 2:
            issues.append(f"prompt {i}: repeat_eos_reasons missing (<2 runs)")
        else:
            if repeats is not None and len(rep_eos) != repeats:
                issues.append(f"prompt {i}: repeat_eos_reasons len {len(rep_eos)} != greedy_repeats={repeats}")
            if any(x != reason for x in rep_eos):
                issues.append(f"prompt {i}: greedy repeat eos_reason drift {rep_eos!r}")
        if p.get("repeat_matches") is not True:
            issues.append(f"prompt {i}: repeat_matches={p.get('repeat_matches')!r}")
    return {"ok": not issues, "issues": issues}


def validate_greedy_pair(ref_doc: dict, run_doc: dict) -> dict:
    """Identical greedy policy/EOS-behavior parity between BF16 ref and EXL3 run (token divergence allowed)."""
    issues: list[str] = []
    policy_keys = ("max_new_tokens", "sampler", "stop_conditions", "stop_on_loop",
                   "decode_special_tokens", "greedy_repeats")
    for k in policy_keys:
        if ref_doc.get(k) != run_doc.get(k):
            issues.append(f"policy mismatch {k}: ref={ref_doc.get(k)!r} run={run_doc.get(k)!r}")
    rp = ref_doc.get("prompts") or []
    ap = run_doc.get("prompts") or []
    if len(rp) != len(ap):
        issues.append(f"prompt count mismatch {len(rp)} != {len(ap)}")
    if len(rp) != len(GREEDY_PROMPTS):
        issues.append(f"prompt count {len(rp)} != canonical {len(GREEDY_PROMPTS)}")
    rows = []
    for i in range(min(len(rp), len(ap))):
        r, a = rp[i], ap[i]
        if r.get("prompt") != a.get("prompt") or r.get("prompt_ids") != a.get("prompt_ids"):
            issues.append(f"prompt {i}: prompt/prompt_ids differ")
        if i >= len(GREEDY_PROMPTS) or r.get("prompt") != GREEDY_PROMPTS[i] or a.get("prompt") != GREEDY_PROMPTS[i]:
            issues.append(f"prompt {i}: not canonical GREEDY_PROMPTS[{i}] "
                          f"(ref={r.get('prompt')!r} run={a.get('prompt')!r})")
        if r.get("eos_reason") != a.get("eos_reason"):
            issues.append(f"prompt {i}: eos_reason mismatch ref={r.get('eos_reason')!r} "
                          f"run={a.get('eos_reason')!r}")
        rows.append({"prompt": r.get("prompt"), "ref_eos_reason": r.get("eos_reason"),
                     "run_eos_reason": a.get("eos_reason"),
                     "ref_tokens": len(r.get("token_ids") or []),
                     "run_tokens": len(a.get("token_ids") or [])})
    return {"ok": not issues, "issues": issues, "prompts": rows}


def greedy_parity(ref_doc: dict, run_doc: dict) -> dict:
    rp = ref_doc.get("prompts") or []
    ap = run_doc.get("prompts") or []
    rows = []
    for i in range(min(len(rp), len(ap))):
        r = rp[i]
        a = ap[i]
        rt = r.get("token_ids") or []
        at = a.get("token_ids") or []
        div = None
        for j in range(min(len(rt), len(at))):
            if rt[j] != at[j]:
                div = j
                break
        if div is None and len(rt) != len(at):
            div = min(len(rt), len(at))
        same_prefix = div if div is not None else min(len(rt), len(at))
        denom = max(min(len(rt), len(at)), 1)
        rm = (r.get("margins") or [])
        am = (a.get("margins") or [])
        rows.append({
            "prompt": r.get("prompt"),
            "ref_tokens": len(rt), "run_tokens": len(at),
            "first_divergence": div,
            "prefix_equality": same_prefix / denom,
            "ref_margin_at_divergence": rm[div] if div is not None and div < len(rm) else None,
            "run_margin_at_divergence": am[div] if div is not None and div < len(am) else None,
        })
    return {"prompts": rows, "all_prefix_equality": sum(x["prefix_equality"] for x in rows) / max(len(rows), 1)}

def _bind_receipt_output(receipt: dict | None, path: Any, label: str) -> tuple[bool, list[str]]:
    """Bind an artifact file to its pipeline receipt output sha256:size (fail-closed)."""
    if receipt is None:
        return False, [f"{label}: missing receipt (fail-closed)"]
    if path is None:
        return False, [f"{label}: missing artifact path (fail-closed)"]
    p = pathlib.Path(path)
    if not p.is_file():
        return False, [f"{label}: artifact missing {p}"]
    outputs = receipt.get("outputs") or {}
    ent = outputs.get(str(p))
    if ent is None:
        return False, [f"{label}: receipt has no output entry for {p}"]
    got_sha = sha256_file(p)
    if ent.get("sha256") != got_sha:
        return False, [f"{label}: receipt output sha256 mismatch for {p}: {got_sha} != {ent.get('sha256')}"]
    if ent.get("size") is not None and int(ent["size"]) != p.stat().st_size:
        return False, [f"{label}: receipt output size mismatch for {p}: {p.stat().st_size} != {ent.get('size')}"]
    return True, []


def evaluate_gate(receipts: dict, *, expected_positions: int | None = None) -> dict:
    """Pure gate evaluator over loaded receipts/TSVs/greedy docs.

    receipts keys: preflight, quant4, quant3 (optional), score_ref, score_exl3_4, score_exl3_3 (optional),
    score_reload (optional), ref_tsv, run4_tsv, run3_tsv (optional), reload_tsv (optional), greedy_ref,
    greedy_exl3_4, greedy_exl3_3 (optional).
    """
    checks: dict[str, dict] = {}
    issues: list[str] = []

    def add(name: str, ok: bool, detail: Any):
        checks[name] = {"ok": bool(ok), "detail": detail}
        if not ok:
            issues.append(f"{name}: {detail}")

    pre = receipts.get("preflight") or {}
    pre_checks = pre.get("checks") or {}
    add("G0_preflight_ok", bool(pre.get("ok")), pre.get("issues", ["missing preflight receipt"]))
    add("G0_source_lossless", bool((pre_checks.get("G0") or {}).get("ok")),
        (pre_checks.get("G0") or {}).get("issues", ["missing preflight G0"]))
    add("G0_hf_lossless_hashes", bool((pre_checks.get("G0_hf") or {}).get("ok")),
        (pre_checks.get("G0_hf") or {}).get("issues", ["missing preflight G0_hf"]))
    add("G0b_ruler_frozen", bool((pre_checks.get("G0b") or {}).get("ok")),
        (pre_checks.get("G0b") or {}).get("issues", ["missing preflight G0b"]))
    add("G0c_cpu_parity", bool((pre_checks.get("G0c") or {}).get("ok")),
        (pre_checks.get("G0c") or {}).get("issues", ["missing preflight G0c"]))
    add("G0_pinned_env", bool((pre_checks.get("pinned_env") or {}).get("ok")),
        (pre_checks.get("pinned_env") or {}).get("issues", ["missing preflight pinned_env"]))
    add("G0_host_guard", bool((pre_checks.get("host_guard") or {}).get("ok")),
        (pre_checks.get("host_guard") or {}).get("issues", ["missing preflight host_guard"]))

    q4 = receipts.get("quant4") or {}
    q4v = q4.get("output_verify") or {}
    add("P0_exl3_4_config_K4_mul1_scales_finite",
        bool(q4.get("ok") and q4v.get("ok")),
        {"quant_ok": q4.get("ok"), "verify_issues": q4v.get("issues"),
         "stats": q4v.get("stats")})

    ref_run, ref_meta = read_run(receipts["ref_tsv"])
    run4, run4_meta = read_run(receipts["run4_tsv"])
    cmp4 = compare_pair(ref_run, run4, ref_meta, run4_meta)
    add("P0_same_ruler_and_targets_exl3_4", cmp4["ok"], cmp4["issues"])
    pre_ruler_sha = ((pre_checks.get("G0b") or {}).get("stats") or {}).get("ruler_sha256")
    ruler_shas = {"preflight_G0b": pre_ruler_sha, "ref": ref_meta.get("ruler_sha256"),
                  "exl3_4": run4_meta.get("ruler_sha256")}
    ruler_ok = bool(pre_ruler_sha) and all(v == pre_ruler_sha for v in ruler_shas.values())
    add("G0b_ruler_sha_matches_scores", ruler_ok, ruler_shas)
    total_positions = cmp4["metrics"]["all"]["positions"]
    exp = expected_positions
    if exp is None:
        if ref_meta.get("bos"):
            exp = 5000
        else:
            exp = 4995
    add("P0_all_positions_scored_exl3_4", total_positions == exp,
        {"positions": total_positions, "expected": exp})
    add("P0_all_logits_finite_exl3_4",
        bool((receipts.get("score_ref") or {}).get("score_metadata", {}).get("all_finite")) and
        bool((receipts.get("score_exl3_4") or {}).get("score_metadata", {}).get("all_finite")),
        {"ref": (receipts.get("score_ref") or {}).get("score_metadata", {}).get("all_finite"),
         "exl3_4": (receipts.get("score_exl3_4") or {}).get("score_metadata", {}).get("all_finite")})

    gr = validate_greedy(receipts.get("greedy_ref") or {})
    g4 = validate_greedy(receipts.get("greedy_exl3_4") or {})
    gr_bind_ok, gr_bind_issues = _bind_receipt_output(
        receipts.get("greedy_ref_receipt"), receipts.get("greedy_ref_path"), "greedy_ref")
    g4_bind_ok, g4_bind_issues = _bind_receipt_output(
        receipts.get("greedy_exl3_4_receipt"), receipts.get("greedy_exl3_4_path"), "greedy_exl3_4")
    gr["issues"] = gr["issues"] + gr_bind_issues
    g4["issues"] = g4["issues"] + g4_bind_issues
    gr["ok"] = bool(gr["ok"] and gr_bind_ok)
    g4["ok"] = bool(g4["ok"] and g4_bind_ok)
    add("P0_greedy_terminates_ref", gr["ok"], gr["issues"])
    add("P0_greedy_terminates_exl3_4", g4["ok"], g4["issues"])
    gpair = validate_greedy_pair(receipts.get("greedy_ref") or {}, receipts.get("greedy_exl3_4") or {})
    add("P0_greedy_policy_parity_ref_vs_exl3_4",
        bool(gr["ok"] and g4["ok"] and gpair["ok"]),
        {"issues": gpair["issues"], "ref_issues": gr["issues"], "run_issues": g4["issues"],
         "prompts": gpair["prompts"]})

    # --- reload determinism: BF16 same-policy fresh-process baseline noise first, then calibrated EXL3 check ---
    def _same_policy(meta_base: dict, meta_reload: dict, pos_base: int, pos_reload: int) -> tuple[bool, dict]:
        checks = {
            "limit_positions": meta_base.get("limit_positions") == meta_reload.get("limit_positions"),
            "positions_total": meta_base.get("positions_total") == meta_reload.get("positions_total"),
            "positions_rows": pos_base == pos_reload,
            "bos": meta_base.get("bos") == meta_reload.get("bos"),
            "topk": meta_base.get("topk") == meta_reload.get("topk"),
            "ruler_sha256": meta_base.get("ruler_sha256") == meta_reload.get("ruler_sha256"),
            "scoring_convention": meta_base.get("scoring_convention") == meta_reload.get("scoring_convention"),
        }
        return all(checks.values()), checks

    baseline_ok = False
    baseline_metrics: dict = {}
    baseline_detail: Any = "missing BF16 baseline reload TSV/receipt (fail-closed)"
    if receipts.get("reload_baseline_tsv") is not None:
        rb, rb_meta = read_run(receipts["reload_baseline_tsv"])
        cmpb = compare_pair(ref_run, rb, ref_meta, rb_meta)
        mb = cmpb["metrics"]["all"]
        srb = receipts.get("score_reload_baseline") or {}
        rb_finite = bool((srb.get("score_metadata") or {}).get("all_finite")) and bool(rb_meta.get("all_finite"))
        rb_bind_ok, rb_bind_issues = _bind_receipt_output(
            srb, receipts.get("reload_baseline_tsv"), "reload_baseline")
        same_b, same_b_checks = _same_policy(ref_meta, rb_meta,
                                             sum(len(v) for v in ref_run.values()),
                                             sum(len(v) for v in rb.values()))
        # positions_total comparison is explicit via meta; use all-position metric count
        base_pos_expected = int(ref_meta.get("positions_total") or 0)
        base_am_frac = mb["argmax_mismatch"] / max(mb["positions"], 1)
        baseline_ok = bool(
            cmpb["ok"] and same_b and rb_bind_ok and mb["positions"] > 0 and
            mb["positions"] == base_pos_expected and rb_finite and
            mb["max_abs_target_logp_delta"] <= RELOAD_BASELINE_HARD_MAX_LOGP_DELTA and
            mb["max_abs_topk_logp_delta"] <= RELOAD_BASELINE_HARD_MAX_LOGP_DELTA and
            base_am_frac <= RELOAD_BASELINE_HARD_MAX_ARGMAX_FRAC
        )
        baseline_metrics = mb
        baseline_detail = {
            "issues": cmpb["issues"], "receipt_binding_issues": rb_bind_issues,
            "same_policy": same_b, "same_policy_checks": same_b_checks,
            "positions": mb["positions"], "positions_expected": base_pos_expected,
            "finite": rb_finite,
            "max_abs_target_logp_delta": mb["max_abs_target_logp_delta"],
            "max_abs_topk_logp_delta": mb["max_abs_topk_logp_delta"],
            "argmax_mismatch": mb["argmax_mismatch"],
            "mean_kl": mb["kl"],
            "hard_max_logp_delta": RELOAD_BASELINE_HARD_MAX_LOGP_DELTA,
            "hard_max_argmax_mismatch_frac": RELOAD_BASELINE_HARD_MAX_ARGMAX_FRAC,
        }
    add("P0_reload_baseline_noise_ok", baseline_ok, baseline_detail)

    reload_ok = False
    reload_detail: Any = "missing reload TSV/receipt or baseline (fail-closed)"
    if receipts.get("reload_tsv") is not None:
        run_r, run_r_meta = read_run(receipts["reload_tsv"])
        cmpr = compare_pair(run4, run_r, run4_meta, run_r_meta)
        m = cmpr["metrics"]["all"]
        sr = receipts.get("score_reload") or {}
        reload_finite = bool((sr.get("score_metadata") or {}).get("all_finite")) and bool(run_r_meta.get("all_finite"))
        r_bind_ok, r_bind_issues = _bind_receipt_output(sr, receipts.get("reload_tsv"), "reload")
        same_r, same_r_checks = _same_policy(run4_meta, run_r_meta,
                                             sum(len(v) for v in run4.values()),
                                             sum(len(v) for v in run_r.values()))
        if baseline_ok:
            tol_td = max(RELOAD_MAX_LOGP_DELTA, RELOAD_NOISE_FACTOR * baseline_metrics["max_abs_target_logp_delta"])
            tol_kd = max(RELOAD_MAX_LOGP_DELTA, RELOAD_NOISE_FACTOR * baseline_metrics["max_abs_topk_logp_delta"])
            allowed_am = int(baseline_metrics["argmax_mismatch"] * RELOAD_ARGMAX_FACTOR)
            reload_ok = bool(
                cmpr["ok"] and same_r and r_bind_ok and m["positions"] > 0 and
                m["positions"] == int(run4_meta.get("positions_total") or 0) and reload_finite and
                m["max_abs_target_logp_delta"] <= tol_td and
                m["max_abs_topk_logp_delta"] <= tol_kd and
                m["argmax_mismatch"] <= allowed_am
            )
            reload_detail = {"issues": cmpr["issues"], "receipt_binding_issues": r_bind_issues,
                             "same_policy": same_r,
                             "same_policy_checks": same_r_checks, "positions": m["positions"],
                             "positions_expected": int(run4_meta.get("positions_total") or 0),
                             "max_abs_target_logp_delta": m["max_abs_target_logp_delta"],
                             "max_abs_topk_logp_delta": m["max_abs_topk_logp_delta"],
                             "argmax_mismatch": m["argmax_mismatch"],
                             "mean_kl": m["kl"], "reload_receipt_finite": reload_finite,
                             "calibrated_tol_target_logp_delta": tol_td,
                             "calibrated_tol_topk_logp_delta": tol_kd,
                             "calibrated_max_argmax_mismatch": allowed_am,
                             "baseline_max_abs_target_logp_delta": baseline_metrics["max_abs_target_logp_delta"],
                             "baseline_max_abs_topk_logp_delta": baseline_metrics["max_abs_topk_logp_delta"],
                             "baseline_argmax_mismatch": baseline_metrics["argmax_mismatch"],
                             "noise_factor": RELOAD_NOISE_FACTOR, "argmax_factor": RELOAD_ARGMAX_FACTOR,
                             "tolerance_floor": RELOAD_MAX_LOGP_DELTA}
        else:
            reload_detail = {"reason": "BF16 baseline reload noise check failed/missing (fail-closed)",
                             "baseline_detail": baseline_detail}
    add("P0_exl3_4_reload_matches", reload_ok, reload_detail)

    m4 = cmp4["metrics"]["all"]
    add("P1_mean_kl_le_0.08", m4["kl"] <= P1_MAX_MEAN_KL,
        {"mean_kl": m4["kl"], "threshold": P1_MAX_MEAN_KL})
    add("P1_top1_ge_0.90", m4["top1"] >= P1_MIN_TOP1,
        {"top1": m4["top1"], "threshold": P1_MIN_TOP1})
    add("P1_ppl_ratio_le_1.03", m4["ppl_ratio"] <= P1_MAX_PPL_RATIO,
        {"ppl_ratio": m4["ppl_ratio"], "threshold": P1_MAX_PPL_RATIO})

    # Optional 3.0 bpw ladder: integrity checked if present, quality descriptive only.
    ladder = None
    if receipts.get("run3_tsv") is not None:
        run3, run3_meta = read_run(receipts["run3_tsv"])
        cmp3 = compare_pair(ref_run, run3, ref_meta, run3_meta)
        q3 = receipts.get("quant3") or {}
        q3v = q3.get("output_verify") or {}
        add("P0_ladder_exl3_3_config_K3_mul1_scales_finite",
            bool(q3.get("ok") and q3v.get("ok")), {"verify_issues": q3v.get("issues")})
        add("P0_same_ruler_and_targets_exl3_3", cmp3["ok"], cmp3["issues"])
        add("G0b_ruler_sha_matches_exl3_3", bool(pre_ruler_sha) and run3_meta.get("ruler_sha256") == pre_ruler_sha,
            {"preflight_G0b": pre_ruler_sha, "exl3_3": run3_meta.get("ruler_sha256")})
        add("P0_all_logits_finite_exl3_3",
            bool((receipts.get("score_exl3_3") or {}).get("score_metadata", {}).get("all_finite")),
            (receipts.get("score_exl3_3") or {}).get("score_metadata", {}).get("all_finite"))
        ladder = {"metrics": cmp3["metrics"], "issues": cmp3["issues"]}

    gp = greedy_parity(receipts.get("greedy_ref") or {}, receipts.get("greedy_exl3_4") or {})
    mandatory = [k for k in checks if k.startswith(("G0", "P0", "P1"))]
    ok = all(checks[k]["ok"] for k in mandatory)
    return {
        "kind": "exl3_quant_gate",
        "ok": ok,
        "mandatory_checks": mandatory,
        "checks": checks,
        "issues": issues,
        "metrics": {"exl3_4": cmp4["metrics"], "exl3_3_descriptive": ladder,
                    "greedy_parity_descriptive": gp},
        "thresholds": {"P1_max_mean_kl": P1_MAX_MEAN_KL, "P1_min_top1": P1_MIN_TOP1,
                       "P1_max_ppl_ratio": P1_MAX_PPL_RATIO,
                       "reload_max_logp_delta": RELOAD_MAX_LOGP_DELTA,
                       "reload_noise_factor": RELOAD_NOISE_FACTOR,
                       "reload_argmax_factor": RELOAD_ARGMAX_FACTOR,
                       "reload_baseline_hard_max_logp_delta": RELOAD_BASELINE_HARD_MAX_LOGP_DELTA,
                       "reload_baseline_hard_max_argmax_frac": RELOAD_BASELINE_HARD_MAX_ARGMAX_FRAC},
    }


def cmd_gate(a) -> int:
    receipts = {
        "preflight": read_json(a.preflight) if a.preflight else None,
        "quant4": read_json(a.quant4) if a.quant4 else None,
        "quant3": read_json(a.quant3) if a.quant3 else None,
        "score_ref": read_json(a.score_ref) if a.score_ref else None,
        "score_exl3_4": read_json(a.score_exl3_4) if a.score_exl3_4 else None,
        "score_exl3_3": read_json(a.score_exl3_3) if a.score_exl3_3 else None,
        "score_reload": read_json(a.score_reload) if a.score_reload else None,
        "score_reload_baseline": read_json(a.score_reload_baseline) if a.score_reload_baseline else None,
        "ref_tsv": pathlib.Path(a.ref_tsv),
        "run4_tsv": pathlib.Path(a.run4_tsv),
        "run3_tsv": pathlib.Path(a.run3_tsv) if a.run3_tsv else None,
        "reload_tsv": pathlib.Path(a.reload_tsv) if a.reload_tsv else None,
        "reload_baseline_tsv": pathlib.Path(a.reload_baseline_tsv) if a.reload_baseline_tsv else None,
        "greedy_ref": read_json(a.greedy_ref) if a.greedy_ref else None,
        "greedy_exl3_4": read_json(a.greedy_exl3_4) if a.greedy_exl3_4 else None,
        "greedy_exl3_3": read_json(a.greedy_exl3_3) if a.greedy_exl3_3 else None,
        "greedy_ref_path": pathlib.Path(a.greedy_ref) if a.greedy_ref else None,
        "greedy_exl3_4_path": pathlib.Path(a.greedy_exl3_4) if a.greedy_exl3_4 else None,
        "greedy_ref_receipt": read_json(a.greedy_ref_receipt) if a.greedy_ref_receipt else None,
        "greedy_exl3_4_receipt": read_json(a.greedy_exl3_4_receipt) if a.greedy_exl3_4_receipt else None,
    }
    report = evaluate_gate(receipts, expected_positions=a.expected_positions)
    if a.out:
        write_json(pathlib.Path(a.out), report)
    print(f"GATE {'PASS' if report['ok'] else 'FAIL'}")
    for name in report["mandatory_checks"]:
        c = report["checks"][name]
        print(f"  {'ok  ' if c['ok'] else 'FAIL'} {name}: {json.dumps(c['detail'], sort_keys=True)[:220]}")
    m4 = report["metrics"]["exl3_4"]["all"]
    print(f"  exl3_4: pos={m4['positions']} meanKL={m4['kl']:.5f} top1={100*m4['top1']:.2f}% "
          f"PPL={m4['ppl']:.4f} ratio={m4['ppl_ratio']:.4f}")
    if report["metrics"]["exl3_3_descriptive"]:
        m3 = report["metrics"]["exl3_3_descriptive"]["metrics"]["all"]
        print(f"  exl3_3 (descriptive): pos={m3['positions']} meanKL={m3['kl']:.5f} "
              f"top1={100*m3['top1']:.2f}% PPL={m3['ppl']:.4f} ratio={m3['ppl_ratio']:.4f}")
    return 0 if report["ok"] else 1


def validate_exllamav3_dir(path: pathlib.Path, expected_commit: str = EXLLAMAV3_COMMIT,
                            expected_version: str = EXLLAMAV3_VERSION) -> dict:
    """Pin check for a source tree: git HEAD when available, else convert.py + exllamav3/version.py."""
    path = pathlib.Path(path)
    issues: list[str] = []
    stats: dict[str, Any] = {"path": str(path)}
    if not path.exists():
        stats["missing"] = True
        issues.append(f"exllamav3 dir missing: {path}")
        return {"ok": False, "issues": issues, "stats": stats}
    if not path.is_dir():
        stats["not_dir"] = True
        issues.append(f"exllamav3 path is not a directory: {path}")
        return {"ok": False, "issues": issues, "stats": stats}
    if (path / ".git").exists():
        res = run_cmd(["git", "-C", str(path), "rev-parse", "HEAD"], timeout=30)
        head = res["stdout"].strip()
        stats["git_head"] = head
        if res["rc"] != 0 or head != expected_commit:
            issues.append(f"ExLlamaV3 HEAD {head!r} != pinned {expected_commit}")
        return {"ok": not issues, "issues": issues, "stats": stats}
    stats["non_git"] = True
    if not (path / "convert.py").is_file():
        issues.append("exllamav3 dir has no convert.py")
    ver_path = path / "exllamav3" / "version.py"
    if not ver_path.is_file():
        issues.append("exllamav3 dir has no exllamav3/version.py")
    else:
        txt = ver_path.read_text(encoding="utf-8", errors="replace")
        m = re.search(r"__version__\s*=\s*['\"]([^'\"]+)['\"]", txt)
        ver = m.group(1) if m else None
        stats["version"] = ver
        if ver != expected_version:
            issues.append(f"ExLlamaV3 version.py __version__={ver!r} != {expected_version!r}")
    if not (path / "exllamav3" / "conversion" / "convert_model.py").is_file():
        issues.append("exllamav3 dir has no exllamav3/conversion/convert_model.py")
    return {"ok": not issues, "issues": issues, "stats": stats}


# ------------------------------------------------------------------------------------------------ preflight cmd
def cmd_preflight(a) -> int:
    checks: dict[str, dict] = {}
    issues: list[str] = []
    tmpdir = pathlib.Path(tempfile.mkdtemp(prefix="exl3-preflight-"))
    try:
        # G0 source probe
        probe = None
        if a.probe_json:
            probe = read_json(a.probe_json)
        elif a.gguf and (ROOT / "tools" / "exl3_bootstrap.py").is_file():
            pj = tmpdir / "probe.json"
            res = run_cmd([sys.executable, str(ROOT / "tools" / "exl3_bootstrap.py"), "probe",
                           "--gguf", str(a.gguf), "--json", str(pj)], timeout=300,
                          log_path=tmpdir / "probe.log")
            if res["rc"] == 0 and pj.is_file():
                probe = read_json(pj)
            else:
                checks["G0"] = {"ok": False, "issues": [f"probe failed rc={res['rc']}"]}
        if probe is not None:
            g0 = validate_probe_json(probe)
            checks["G0"] = g0
        elif "G0" not in checks:
            checks["G0"] = {"ok": False, "issues": ["no probe JSON and tools/exl3_bootstrap.py unavailable"]}

        # G0 HF dir
        hf_val = None
        if a.hf_dir:
            hf_dir = pathlib.Path(a.hf_dir)
            if a.hf_validate_json:
                hf_val = read_json(a.hf_validate_json)
                checks["G0_hf"] = validate_hf_dir(hf_dir, probe, hf_val)
            elif (ROOT / "tools" / "exl3_hf.py").is_file() and a.gguf and not a.skip_hf_validate:
                res = run_cmd([sys.executable, str(ROOT / "tools" / "exl3_hf.py"), "validate",
                               "--gguf", str(a.gguf), "--hf-dir", str(hf_dir),
                               "--verify-tensor-hashes"], timeout=900,
                              log_path=tmpdir / "hf_validate.log")
                if res["rc"] == 0:
                    try:
                        hf_val = json.loads(res["stdout"])
                    except Exception as e:
                        checks["G0_hf"] = {"ok": False, "issues": [f"exl3_hf validate JSON: {e}"]}
                else:
                    checks["G0_hf"] = {"ok": False, "issues": [f"exl3_hf validate rc={res['rc']}"]}
            if "G0_hf" not in checks:
                hf_val = None if not a.allow_structural_g0 else {"ok": True, "hashes_verified": False}
                checks["G0_hf"] = validate_hf_dir(hf_dir, probe, hf_val)
                if hf_val is None and checks["G0_hf"]["ok"]:
                    checks["G0_hf"]["ok"] = False
                    checks["G0_hf"]["issues"].append("hash verification receipt unavailable "
                                                     "(use exl3_hf.py validate or --allow-structural-g0)")
        else:
            checks["G0_hf"] = {"ok": False, "issues": ["--hf-dir not provided"]}

        # G0b ruler
        checks["G0b"] = validate_ruler(pathlib.Path(a.ruler), pathlib.Path(a.source_set)
                                       if a.source_set else None)

        # G0c parity
        if a.g0c_report:
            checks["G0c"] = validate_g0c(read_json(a.g0c_report))
        elif a.run_g0c and (ROOT / "tools" / "exl3_parity.py").is_file():
            gj = tmpdir / "g0c.json"
            res = run_cmd([sys.executable, str(ROOT / "tools" / "exl3_parity.py"), "--json", str(gj)],
                          timeout=600, log_path=tmpdir / "g0c.log")
            if res["rc"] == 0 and gj.is_file():
                checks["G0c"] = validate_g0c(read_json(gj))
            else:
                checks["G0c"] = {"ok": False, "issues": [f"exl3_parity rc={res['rc']}"]}
        else:
            checks["G0c"] = {"ok": False, "issues": ["no --g0c-report and --run-g0c not set"]}

        # Pinned source / venv smoke
        pin = {"ok": True, "issues": [], "stats": {}}
        if a.exllamav3_dir:
            pin = validate_exllamav3_dir(pathlib.Path(a.exllamav3_dir))
        if a.venv_python and not a.skip_venv_smoke:
            res = run_cmd([a.venv_python, str(DEFAULT_SCORER), "smoke"], timeout=300,
                          log_path=tmpdir / "venv_smoke.log")
            pin["stats"]["venv_smoke_rc"] = res["rc"]
            if res["rc"] != 0:
                pin["ok"] = False
                pin["issues"].append(f"venv smoke failed rc={res['rc']}")
            else:
                try:
                    pin["stats"]["venv_smoke"] = json.loads(res["stdout"])
                except Exception:
                    pin["stats"]["venv_smoke_raw"] = res["stdout"][-2000:]
        checks["pinned_env"] = pin

        # Host guards (only on the execution host)
        if a.host_guard:
            hg = {
                "ok": True, "issues": [],
                "stats": {
                    "mem_available_gib": read_mem_available_gib(),
                    "psi_memory_avg10": read_psi_memory_avg10(),
                    "disk_free_gib": read_disk_free_gib(pathlib.Path(a.scratch_dir or ".")),
                },
            }
            if hg["stats"]["mem_available_gib"] < a.min_avail_gib:
                hg["ok"] = False
                hg["issues"].append(f"MemAvailable {hg['stats']['mem_available_gib']:.1f} GiB < {a.min_avail_gib}")
            if hg["stats"]["psi_memory_avg10"] > a.max_psi_avg10:
                hg["ok"] = False
                hg["issues"].append(f"PSI memory avg10 {hg['stats']['psi_memory_avg10']} > {a.max_psi_avg10}")
            if hg["stats"]["disk_free_gib"] < a.min_disk_free_gib:
                hg["ok"] = False
                hg["issues"].append(f"disk free {hg['stats']['disk_free_gib']:.1f} GiB < {a.min_disk_free_gib}")
            checks["host_guard"] = hg
        else:
            checks["host_guard"] = {"ok": True, "issues": [], "stats": {"skipped": True}}

        for name, c in checks.items():
            if not c.get("ok"):
                issues.extend(f"{name}: {x}" for x in c.get("issues", []))
        receipt = {
            "kind": "exl3_preflight_receipt",
            "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "ok": not issues,
            "issues": issues,
            "checks": checks,
            "pinned_exllamav3": {"repo": EXLLAMAV3_REPO, "tag": EXLLAMAV3_TAG, "commit": EXLLAMAV3_COMMIT},
        }
        if a.out:
            write_json(pathlib.Path(a.out), receipt)
        print(f"PREFLIGHT {'PASS' if receipt['ok'] else 'FAIL'}")
        for name, c in checks.items():
            print(f"  {'ok  ' if c.get('ok') else 'FAIL'} {name}: {c.get('issues') or c.get('stats')}")
        return 0 if receipt["ok"] else 1
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


# ------------------------------------------------------------------------------------------------ window plan
def build_window_plan(args: argparse.Namespace) -> dict:
    """Build the exact node2-exclusive-window command and the driver script text (no execution)."""
    code_dir = args.code_dir.rstrip("/")
    scratch = args.scratch_dir.rstrip("/")
    py = args.venv_python
    exl = args.exllamav3_dir
    convert_entry = f"{code_dir}/tools/exl3_convert_entry.py"
    driver_path = f"{scratch}/exl3_node2_driver.sh"
    receipts = f"{scratch}/receipts"
    hf_dir = args.hf_dir
    gguf = args.gguf
    ruler = args.ruler or f"{code_dir}/data/quant_quality/v1_lfm3/set.ids.json"
    source_set = args.source_set or f"{code_dir}/data/quant_quality/v1"
    out4 = f"{scratch}/exl3_4.0bpw"
    work4 = f"{scratch}/work_exl3_4.0bpw"
    out3 = f"{scratch}/exl3_3.0bpw"
    work3 = f"{scratch}/work_exl3_3.0bpw"
    score_dir = f"{scratch}/scores"
    gate_json = f"{receipts}/gate.json"
    min_avail = int(args.min_mem_gib)
    step_timeout = int(args.step_timeout_s)
    ladder = bool(args.with_ladder)
    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        f"# EXL3 node2 window driver (generated by tools/exl3_quant_pipeline.py window-plan)",
        f"# Run ONLY inside an approved node2-exclusive-window.py window.",
        f"export EXL3_SCRATCH={shlex.quote(scratch)}",
        f"export EXL3_CODE={shlex.quote(code_dir)}",
        f"export EXL3_PY={shlex.quote(py)}",
        f"export EXL3_RECEIPTS={shlex.quote(receipts)}",
        "mkdir -p \"$EXL3_RECEIPTS\" \"$EXL3_SCRATCH/scores\"",
        "",
        "check_pressure() {",
        "  local avg10",
        "  avg10=$(awk '/^some /{for(i=1;i<=NF;i++) if($i ~ /^avg10=/){sub(\"avg10=\",\"\",$i); print $i}}' /proc/pressure/memory 2>/dev/null || echo 0)",
        "  if awk -v v=\"$avg10\" 'BEGIN{exit !(v > 5.0)}'; then",
        "    echo \"ABORT: /proc/pressure/memory avg10=$avg10 > 5\" >&2",
        "    exit 97",
        "  fi",
        "}",
        "run_step() {",
        "  check_pressure",
        f"  python3 ~/house/jigs/node2-run.py --mode bench --allow-loaded --min-avail-gib {min_avail} --max-jobs 4 --timeout {step_timeout} -- \"$@\"",
        "}",
        "",
        "# 1) preflight: G0/G0b/G0c + pinned venv smoke + host guards",
        f"run_step \"$EXL3_PY\" \"$EXL3_CODE/tools/exl3_quant_pipeline.py\" preflight \\",
        f"  --gguf {shlex.quote(gguf)} --hf-dir {shlex.quote(hf_dir)} --ruler {shlex.quote(ruler)} \\",
        f"  --source-set {shlex.quote(source_set)} --exllamav3-dir {shlex.quote(exl)} \\",
        f"  --venv-python \"$EXL3_PY\" --host-guard --min-avail-gib {min_avail} \\",
        f"  --scratch-dir \"$EXL3_SCRATCH\" --out \"$EXL3_RECEIPTS/preflight.json\""
        + (f" \\\n  --probe-json {shlex.quote(args.probe_json)}" if args.probe_json else "")
        + (f" \\\n  --hf-validate-json {shlex.quote(args.hf_validate_json)}" if args.hf_validate_json else "")
        + (f" \\\n  --g0c-report {shlex.quote(args.g0c_report)}" if args.g0c_report else " \\\n  --run-g0c"),
        "",
        "# 2) quantize 4.0 bpw primary (K=4, mul1, head_bits=6, embed_bits=16)",
        f"run_step \"$EXL3_PY\" \"$EXL3_CODE/tools/exl3_quant_pipeline.py\" quantize \\",
        f"  --python \"$EXL3_PY\" --convert-py {shlex.quote(convert_entry)} \\",
        f"  --hf-dir {shlex.quote(hf_dir)} --out-dir {shlex.quote(out4)} --work-dir {shlex.quote(work4)} \\",
        f"  --bits 4.0 --head-bits 6 --embed-bits 16 --codebook mul1 \\",
        f"  --receipt \"$EXL3_RECEIPTS/quant4.json\"",
    ]
    if ladder:
        lines += [
            "",
            "# 2b) optional 3.0 bpw ladder (K=3, same flags)",
            f"run_step \"$EXL3_PY\" \"$EXL3_CODE/tools/exl3_quant_pipeline.py\" quantize \\",
            f"  --python \"$EXL3_PY\" --convert-py {shlex.quote(convert_entry)} \\",
            f"  --hf-dir {shlex.quote(hf_dir)} --out-dir {shlex.quote(out3)} --work-dir {shlex.quote(work3)} \\",
            f"  --bits 3.0 --head-bits 6 --embed-bits 16 --codebook mul1 \\",
            f"  --receipt \"$EXL3_RECEIPTS/quant3.json\"",
        ]
    lines += [
        "",
        "# 3) score frozen ruler: ref (BF16 HF), exl3_4, optional exl3_3, exl3_4 reload probe subset",
        f"run_step \"$EXL3_PY\" \"$EXL3_CODE/tools/exl3_quant_pipeline.py\" score \\",
        f"  --python \"$EXL3_PY\" --scorer \"$EXL3_CODE/tools/exl3_score.py\" \\",
        f"  --model-dir {shlex.quote(hf_dir)} --ids {shlex.quote(ruler)} \\",
        f"  --out {shlex.quote(score_dir)}/ref.tsv --greedy-out {shlex.quote(score_dir)}/greedy_ref.json \\",
        f"  --receipt \"$EXL3_RECEIPTS/score_ref.json\"",
        f"run_step \"$EXL3_PY\" \"$EXL3_CODE/tools/exl3_quant_pipeline.py\" score \\",
        f"  --python \"$EXL3_PY\" --scorer \"$EXL3_CODE/tools/exl3_score.py\" \\",
        f"  --model-dir {shlex.quote(out4)} --ids {shlex.quote(ruler)} \\",
        f"  --out {shlex.quote(score_dir)}/exl3_4.tsv --greedy-out {shlex.quote(score_dir)}/greedy_exl3_4.json \\",
        f"  --receipt \"$EXL3_RECEIPTS/score_exl3_4.json\"",
    ]
    if ladder:
        lines += [
            f"run_step \"$EXL3_PY\" \"$EXL3_CODE/tools/exl3_quant_pipeline.py\" score \\",
            f"  --python \"$EXL3_PY\" --scorer \"$EXL3_CODE/tools/exl3_score.py\" \\",
            f"  --model-dir {shlex.quote(out3)} --ids {shlex.quote(ruler)} \\",
            f"  --out {shlex.quote(score_dir)}/exl3_3.tsv --receipt \"$EXL3_RECEIPTS/score_exl3_3.json\"",
        ]
    lines += [
        f"run_step \"$EXL3_PY\" \"$EXL3_CODE/tools/exl3_quant_pipeline.py\" score \\",
        f"  --python \"$EXL3_PY\" --scorer \"$EXL3_CODE/tools/exl3_score.py\" \\",
        f"  --model-dir {shlex.quote(out4)} --ids {shlex.quote(ruler)} --limit-positions 100 \\",
        f"  --out {shlex.quote(score_dir)}/exl3_4_reload.tsv --receipt \"$EXL3_RECEIPTS/score_reload.json\"",
        "",
        "# 4) gate",
        "GATE_ARGS=(",
        f"  --preflight \"$EXL3_RECEIPTS/preflight.json\" --quant4 \"$EXL3_RECEIPTS/quant4.json\"",
        f"  --score-ref \"$EXL3_RECEIPTS/score_ref.json\" --score-exl3-4 \"$EXL3_RECEIPTS/score_exl3_4.json\"",
        f"  --score-reload \"$EXL3_RECEIPTS/score_reload.json\"",
        f"  --ref-tsv {shlex.quote(score_dir)}/ref.tsv --run4-tsv {shlex.quote(score_dir)}/exl3_4.tsv",
        f"  --reload-tsv {shlex.quote(score_dir)}/exl3_4_reload.tsv",
        f"  --greedy-ref {shlex.quote(score_dir)}/greedy_ref.json --greedy-exl3-4 {shlex.quote(score_dir)}/greedy_exl3_4.json",
        f"  --out {shlex.quote(gate_json)}",
        ")",
    ]
    if ladder:
        lines += [
            "GATE_ARGS+=(",
            f"  --quant3 \"$EXL3_RECEIPTS/quant3.json\" --score-exl3-3 \"$EXL3_RECEIPTS/score_exl3_3.json\"",
            f"  --run3-tsv {shlex.quote(score_dir)}/exl3_3.tsv",
            ")",
        ]
    lines += [
        "run_step \"$EXL3_PY\" \"$EXL3_CODE/tools/exl3_quant_pipeline.py\" gate \"${GATE_ARGS[@]}\"",
        "echo \"EXL3 WINDOW DRIVER DONE gate=$EXL3_RECEIPTS/gate.json\"",
    ]
    driver = "\n".join(lines) + "\n"
    window_cmd_local = (
        f"python3 ~/house/jigs/node2-exclusive-window.py run --tag {shlex.quote(args.tag)} "
        f"--ports {shlex.quote(args.ports)} --min-mem-gib {min_avail} --timeout-s {int(args.window_timeout_s)} "
        f"-- bash {shlex.quote(driver_path)}"
    )
    remote_argv = [
        "timeout", "--kill-after=5", str(int(args.window_timeout_s) + 300),
        "python3", "/home/ctmar/house/jigs/node2-exclusive-window.py", "run",
        "--tag", str(args.tag), "--ports", str(args.ports),
        "--min-mem-gib", str(min_avail), "--timeout-s", str(int(args.window_timeout_s)),
        "--", "bash", driver_path,
    ]
    remote_cmd = shlex.join(remote_argv)
    window_cmd_ssh = f"ssh node2 {shlex.quote(remote_cmd)}"
    return {
        "driver_path": driver_path, "driver": driver,
        "window_cmd_local": window_cmd_local, "window_cmd_ssh": window_cmd_ssh,
        "receipts_dir": receipts, "gate_json": gate_json,
    }


def cmd_window_plan(a) -> int:
    plan = build_window_plan(a)
    if a.out_driver:
        p = pathlib.Path(a.out_driver)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(plan["driver"], encoding="utf-8")
        p.chmod(0o755)
    if a.json:
        write_json(pathlib.Path(a.json), plan)
    print(f"# driver: {a.out_driver or plan['driver_path']}")
    print(plan["window_cmd_local"])
    print("# from node3:")
    print(plan["window_cmd_ssh"])
    return 0


# ------------------------------------------------------------------------------------------------ selftest
def cmd_selftest(_a) -> int:
    res = subprocess.run([sys.executable, str(HERE / "test_exl3_quant_pipeline.py")], check=False)
    return res.returncode


# ------------------------------------------------------------------------------------------------ main
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("preflight")
    p.add_argument("--gguf", default=str(DEFAULT_GGUF))
    p.add_argument("--hf-dir")
    p.add_argument("--ruler", default=str(DEFAULT_RULER))
    p.add_argument("--source-set", default=str(DEFAULT_SOURCE_SET))
    p.add_argument("--probe-json")
    p.add_argument("--hf-validate-json")
    p.add_argument("--g0c-report")
    p.add_argument("--run-g0c", action="store_true")
    p.add_argument("--exllamav3-dir")
    p.add_argument("--venv-python")
    p.add_argument("--skip-venv-smoke", action="store_true")
    p.add_argument("--skip-hf-validate", action="store_true")
    p.add_argument("--allow-structural-g0", action="store_true")
    p.add_argument("--host-guard", action="store_true")
    p.add_argument("--min-avail-gib", type=float, default=HOST_GUARD_DEFAULTS["min_avail_gib"])
    p.add_argument("--max-psi-avg10", type=float, default=HOST_GUARD_DEFAULTS["max_psi_avg10"])
    p.add_argument("--min-disk-free-gib", type=float, default=HOST_GUARD_DEFAULTS["min_disk_free_gib"])
    p.add_argument("--scratch-dir")
    p.add_argument("--out")
    p.set_defaults(fn=cmd_preflight)

    q = sub.add_parser("quantize")
    q.add_argument("--python", required=True)
    q.add_argument("--convert-py", required=True)
    q.add_argument("--hf-dir", required=True)
    q.add_argument("--out-dir", required=True)
    q.add_argument("--work-dir", required=True)
    q.add_argument("--bits", type=float, required=True)
    q.add_argument("--head-bits", type=int, default=PINNED_QUANT_FLAGS["head_bits"])
    q.add_argument("--embed-bits", type=int, default=PINNED_QUANT_FLAGS["embed_bits"])
    q.add_argument("--codebook", default=PINNED_QUANT_FLAGS["codebook"])
    q.add_argument("--cal-rows", type=int, default=PINNED_QUANT_FLAGS["cal_rows"])
    q.add_argument("--cal-cols", type=int, default=PINNED_QUANT_FLAGS["cal_cols"])
    q.add_argument("--shard-size", type=int, default=PINNED_QUANT_FLAGS["shard_size"])
    q.add_argument("--devices", default=PINNED_QUANT_FLAGS["devices"])
    q.add_argument("--out-scales", default=PINNED_QUANT_FLAGS["out_scales"])
    q.add_argument("--allow-swap", action="store_true")
    q.add_argument("--resume", action="store_true")
    q.add_argument("--skip-verify", action="store_true")
    q.add_argument("--wrap", help="command prefix, e.g. node2-run.py ... --")
    q.add_argument("--timeout", type=float, default=1200)
    q.add_argument("--dry-run", action="store_true")
    q.add_argument("--receipt", required=True)
    q.set_defaults(fn=cmd_quantize)

    s = sub.add_parser("score")
    s.add_argument("--python", required=True)
    s.add_argument("--scorer", default=str(DEFAULT_SCORER))
    s.add_argument("--model-dir", required=True)
    s.add_argument("--ids", default=str(DEFAULT_RULER))
    s.add_argument("--out", required=True)
    s.add_argument("--seg-json")
    s.add_argument("--device", default="cuda:0")
    s.add_argument("--topk", type=int, default=TOPK)
    sbos = s.add_mutually_exclusive_group()
    sbos.add_argument("--bos", dest="bos", action="store_true")
    sbos.add_argument("--no-bos", dest="bos", action="store_false")
    s.set_defaults(bos=False)
    s.add_argument("--limit-positions", type=int)
    s.add_argument("--greedy-out")
    s.add_argument("--max-new-tokens", type=int, default=128)
    s.add_argument("--wrap")
    s.add_argument("--timeout", type=float, default=1800)
    s.add_argument("--dry-run", action="store_true")
    s.add_argument("--receipt", required=True)
    s.set_defaults(fn=cmd_score)

    gr = sub.add_parser("greedy")
    gr.add_argument("--python", required=True)
    gr.add_argument("--scorer", default=str(DEFAULT_SCORER))
    gr.add_argument("--model-dir", required=True)
    gr.add_argument("--ids")
    gr.add_argument("--greedy-out", required=True)
    gr.add_argument("--greedy-prompts")
    gr.add_argument("--device", default="cuda:0")
    gr.add_argument("--max-new-tokens", type=int, default=128)
    gr.add_argument("--greedy-repeat", type=int, default=2)
    gr.add_argument("--wrap")
    gr.add_argument("--timeout", type=float, default=600)
    gr.add_argument("--dry-run", action="store_true")
    gr.add_argument("--receipt", required=True)
    gr.set_defaults(fn=cmd_greedy)

    g = sub.add_parser("gate")
    g.add_argument("--preflight")
    g.add_argument("--quant4")
    g.add_argument("--quant3")
    g.add_argument("--score-ref")
    g.add_argument("--score-exl3-4")
    g.add_argument("--score-exl3-3")
    g.add_argument("--score-reload")
    g.add_argument("--score-reload-baseline")
    g.add_argument("--ref-tsv", required=True)
    g.add_argument("--run4-tsv", required=True)
    g.add_argument("--run3-tsv")
    g.add_argument("--reload-tsv")
    g.add_argument("--reload-baseline-tsv")
    g.add_argument("--greedy-ref")
    g.add_argument("--greedy-exl3-4")
    g.add_argument("--greedy-exl3-3")
    g.add_argument("--greedy-ref-receipt")
    g.add_argument("--greedy-exl3-4-receipt")
    g.add_argument("--expected-positions", type=int)
    g.add_argument("--out")
    g.set_defaults(fn=cmd_gate)

    w = sub.add_parser("window-plan")
    w.add_argument("--tag", default="exl3-lfm3")
    w.add_argument("--ports", default="18092")
    w.add_argument("--min-mem-gib", type=float, default=80.0)
    w.add_argument("--window-timeout-s", type=int, default=2700)
    w.add_argument("--step-timeout-s", type=int, default=900)
    w.add_argument("--code-dir", required=True)
    w.add_argument("--scratch-dir", required=True)
    w.add_argument("--venv-python", required=True)
    w.add_argument("--exllamav3-dir", required=True)
    w.add_argument("--gguf", default=str(DEFAULT_GGUF))
    w.add_argument("--hf-dir", required=True)
    w.add_argument("--ruler")
    w.add_argument("--source-set")
    w.add_argument("--probe-json")
    w.add_argument("--hf-validate-json")
    w.add_argument("--g0c-report")
    w.add_argument("--with-ladder", action="store_true")
    w.add_argument("--out-driver")
    w.add_argument("--json")
    w.set_defaults(fn=cmd_window_plan)

    st = sub.add_parser("selftest")
    st.set_defaults(fn=cmd_selftest)

    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
