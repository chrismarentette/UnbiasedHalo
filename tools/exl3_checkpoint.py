#!/usr/bin/env python3
"""EXL3 checkpoint header/metadata inspector (pure Python/numpy, no torch/ExLlamaV3).

Reads an ExLlamaV3 EXL3 output directory (`config.json` + `*.safetensors`, sharded or single), validates the header
and EXL3 tensor geometry/metadata for every quantized linear matrix:

  <key>.trellis  I16  3-D [k/16, n/16, 16*K]  (K = 1..8 integer or 1.5/2.5/3.5 half-integer, words = 8*k2)
  <key>.suh      F16  [k]                     finite
  <key>.svh      F16  [n]                     finite
  <key>.mul1     I32  scalar                  value 0x83DCD12D (the mul1 codebook marker)
  optional <key>.bias F16 [n]

It also parses `quantization_config` (quant_method exl3, bits, head_bits, codebook) and records dense/non-EXL3
tensors separately (embedding/lm_head/norms remain dense). This is the validator for the post-G1/G2 quantizer output
and for synthetic fixtures; it does not load weights onto a GPU.

    python3 tools/exl3_checkpoint.py inspect --dir OUT_DIR [--json OUT]
    python3 tools/exl3_checkpoint.py selftest
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import tempfile

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from safetensors_io import SafeTensorsFile, SafeTensorsError, write_safetensors  # noqa: E402

MUL1 = 0x83DCD12D
K2_VALID = tuple(range(2, 17, 2)) + (3, 5, 7)   # integer K 1..8 plus half K 1.5 / 2.5 / 3.5


def k2_of_words(words: int) -> int:
    if words % 8 or words // 8 not in K2_VALID:
        raise ValueError(f"trellis words {words} are not a valid EXL3 bitrate (16*K uint16)")
    return words // 8


def _finite_f16(raw: bytes) -> bool:
    v = np.frombuffer(raw, dtype="<f2")
    return bool(np.isfinite(v).all())


def inspect_checkpoint(directory: pathlib.Path) -> dict:
    d = pathlib.Path(directory)
    issues: list[str] = []
    cfg_path = d / "config.json"
    config = None
    qcfg = None
    try:
        config = json.loads(cfg_path.read_text())
        qcfg = config.get("quantization_config")
        if not isinstance(qcfg, dict) or qcfg.get("quant_method") != "exl3":
            issues.append(f"config.json quantization_config.quant_method is "
                          f"{qcfg.get('quant_method') if isinstance(qcfg, dict) else qcfg!r}, expected 'exl3'")
        elif qcfg.get("codebook", "mul1") != "mul1":
            issues.append(f"quantization_config.codebook is {qcfg.get('codebook')!r}, expected 'mul1'")
    except (OSError, ValueError) as e:
        issues.append(f"config.json: {e}")
    files = sorted(d.glob("*.safetensors"))
    if not files:
        return {"ok": False, "issues": issues + ["no *.safetensors files"], "matrices": []}
    tensors: dict[str, dict] = {}
    file_of: dict[str, str] = {}
    sts = []
    for f in files:
        try:
            st = SafeTensorsFile(f)
        except (SafeTensorsError, OSError) as e:
            issues.append(f"{f.name}: {e}")
            continue
        sts.append((f, st))
        for name, meta in st.tensors.items():
            if name in tensors:
                issues.append(f"duplicate tensor {name} in {file_of[name]} and {f.name}")
                continue
            tensors[name] = {**meta, "file": f, "st": st}
            file_of[name] = f.name
    matrices = []
    trellis_keys = sorted(k for k in tensors if k.endswith(".trellis"))
    for tk in trellis_keys:
        key = tk[:-len(".trellis")]
        tr = tensors[tk]
        if tr["dtype"] != "I16":
            issues.append(f"{tk}: dtype {tr['dtype']}, expected I16")
            continue
        if len(tr["shape"]) != 3:
            issues.append(f"{tk}: shape {tr['shape']}, expected 3-D [k/16, n/16, 16K]")
            continue
        kt, nt, words = (int(x) for x in tr["shape"])
        try:
            k2 = k2_of_words(words)
        except ValueError as e:
            issues.append(f"{tk}: {e}")
            continue
        K = k2 / 2.0
        k, n = kt * 16, nt * 16
        suh = tensors.get(key + ".suh")
        svh = tensors.get(key + ".svh")
        mul1 = tensors.get(key + ".mul1")
        if suh is None or svh is None:
            issues.append(f"{key}: missing {'suh' if suh is None else 'svh'}")
            continue
        if suh["dtype"] != "F16" or suh["shape"] != [k]:
            issues.append(f"{key}.suh: {suh['dtype']} {suh['shape']}, expected F16 [{k}]")
            continue
        if svh["dtype"] != "F16" or svh["shape"] != [n]:
            issues.append(f"{key}.svh: {svh['dtype']} {svh['shape']}, expected F16 [{n}]")
            continue
        if mul1 is None:
            issues.append(f"{key}: missing mul1 marker (multi-codebook/older checkpoint?)")
        elif mul1["dtype"] not in ("I32", "U32") or mul1["nbytes"] != 4 or mul1["shape"] not in ([], [1]):
            issues.append(f"{key}.mul1: {mul1['dtype']} {mul1['shape']}, expected I32 scalar")
        else:
            raw = mul1["st"].read_bytes(key + ".mul1")
            val = int.from_bytes(raw, "little")
            if val != MUL1:
                issues.append(f"{key}.mul1: value {val:#x}, expected {MUL1:#x}")
        bias = tensors.get(key + ".bias")
        if bias is not None and (bias["dtype"] != "F16" or bias["shape"] != [n]):
            issues.append(f"{key}.bias: {bias['dtype']} {bias['shape']}, expected F16 [{n}]")
        try:
            if not _finite_f16(suh["st"].read_bytes(key + ".suh")):
                issues.append(f"{key}.suh: non-finite value")
            if not _finite_f16(svh["st"].read_bytes(key + ".svh")):
                issues.append(f"{key}.svh: non-finite value")
        except SafeTensorsError as e:
            issues.append(f"{key}: {e}")
        matrices.append({
            "key": key, "k": k, "n": n, "K": K if not float(K).is_integer() else int(K), "k2": k2,
            "trellis_shape": [kt, nt, words], "trellis": tk, "bias": bias is not None,
            "file": file_of[tk], "file_shared": (suh["file"] == tr["file"] == svh["file"]),
        })
    # any suh/svh/mul1 without trellis is an orphan
    for name in sorted(tensors):
        base = name
        for suf in (".suh", ".svh", ".mul1", ".su", ".sv", ".mcg"):
            if name.endswith(suf):
                base = name[:-len(suf)]
                break
        if base != name and base + ".trellis" not in tensors:
            issues.append(f"orphan EXL3 tensor {name} (no {base}.trellis)")
    # quantized vs dense accounting
    exl3_keys = set()
    for m in matrices:
        exl3_keys.update({m["key"] + ".trellis", m["key"] + ".suh", m["key"] + ".svh", m["key"] + ".mul1",
                          m["key"] + ".bias"})
    dense = sorted(k for k in tensors if k not in exl3_keys and not k.endswith((".suh", ".svh", ".mul1")))
    qbits = sum(m["k"] * m["n"] * float(m["K"]) for m in matrices)
    return {
        "ok": not issues,
        "issues": issues,
        "directory": str(d),
        "files": [f.name for f in files],
        "tensor_count": len(tensors),
        "quantization_config": qcfg,
        "matrices": matrices,
        "dense_tensors": dense,
        "exl3_matrix_count": len(matrices),
        "exl3_quantized_bits": qbits,
        "exl3_K_values": sorted({str(m["K"]) for m in matrices}),
    }


def _write_synthetic(d: pathlib.Path, *, bad_mul1=False, bad_shape=False, nonfinite=False,
                     missing_svh=False, bad_config=False, half_k=False, add_bias=False) -> None:
    d.mkdir(parents=True, exist_ok=True)
    cfg = {
        "architectures": ["Lfm3ForCausalLM"], "model_type": "lfm3",
        "quantization_config": {"quant_method": "mcg" if bad_config else "exl3", "codebook": "mul1",
                                "bits": 4.0, "head_bits": 6},
    }
    (d / "config.json").write_text(json.dumps(cfg))
    tensors = []
    matrices = [("model.layers.2.self_attn.q_proj", 128, 256, 1.5 if half_k else 4),
                ("model.layers.2.feed_forward.w1", 256, 128, 3),
                ("lm_head", 256, 128, 6)]
    for key, k, n, K in matrices:
        words = int(round(16 * K))
        shape = [k // 16, n // 16, words]
        if bad_shape and key.endswith("q_proj"):
            shape = [k // 16 + 1, n // 16, words]
        tr = np.zeros(shape, dtype="<i2").tobytes()
        suh = np.ones(k, dtype="<f2")
        if nonfinite and key.endswith("q_proj"):
            suh[0] = np.float16("nan")
        svh = np.ones(n, dtype="<f2")
        tensors += [
            {"name": key + ".trellis", "dtype": "I16", "shape": shape, "data": tr},
            {"name": key + ".suh", "dtype": "F16", "shape": [k], "data": suh.tobytes()},
        ]
        if not (missing_svh and key.endswith("q_proj")):
            tensors.append({"name": key + ".svh", "dtype": "F16", "shape": [n], "data": svh.tobytes()})
        val = 0xDEADBEEF if (bad_mul1 and key.endswith("q_proj")) else MUL1
        tensors.append({"name": key + ".mul1", "dtype": "I32", "shape": [],
                        "data": val.to_bytes(4, "little")})
        if add_bias and key.endswith("q_proj"):
            tensors.append({"name": key + ".bias", "dtype": "F16", "shape": [n],
                            "data": np.zeros(n, dtype="<f2").tobytes()})
    tensors.append({"name": "model.embed_tokens.weight", "dtype": "BF16", "shape": [32, 16],
                    "data": b"\0" * (32 * 16 * 2)})
    write_safetensors(d / "model.safetensors", tensors, metadata={"format": "pt"})


def cmd_inspect(a) -> int:
    r = inspect_checkpoint(pathlib.Path(a.dir))
    if a.json:
        jp = pathlib.Path(a.json)
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(json.dumps(r, indent=2) + "\n")
    print(json.dumps(r, indent=2))
    return 0 if r["ok"] else 1


def cmd_selftest(_a) -> int:
    with tempfile.TemporaryDirectory() as td:
        root = pathlib.Path(td)
        okdir = root / "ok"
        _write_synthetic(okdir, half_k=True, add_bias=True)
        r = inspect_checkpoint(okdir)
        assert r["ok"], r["issues"]
        assert r["exl3_matrix_count"] == 3 and r["exl3_K_values"] == ["1.5", "3", "6"], r["exl3_K_values"]
        assert any(m["K"] == 1.5 for m in r["matrices"])
        cases = [("badmul", {"bad_mul1": True}), ("badshape", {"bad_shape": True}),
                 ("nonfinite", {"nonfinite": True}), ("missingsvh", {"missing_svh": True}),
                 ("badcfg", {"bad_config": True})]
        for name, kw in cases:
            cd = root / name
            _write_synthetic(cd, **kw)
            rr = inspect_checkpoint(cd)
            assert not rr["ok"], f"{name}: negative control accepted"
            assert rr["issues"], f"{name}: no issue reported"
        print("CHECKPOINT SELFTEST OK (valid 3 matrices incl K=1.5 rectangular; 5 negctls rejected)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("inspect")
    i.add_argument("--dir", required=True)
    i.add_argument("--json")
    i.set_defaults(fn=cmd_inspect)
    s = sub.add_parser("selftest")
    s.set_defaults(fn=cmd_selftest)
    a = ap.parse_args()
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
