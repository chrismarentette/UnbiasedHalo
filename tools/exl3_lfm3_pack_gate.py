#!/usr/bin/env python3
"""Node2/host PREREG gate tool for Path A LFM3 checkpoint -> UHX3PACK conversion -> loader -> CPU oracle.

Runs the bounded host-only gate phases for card 5d640a on an already-produced ExLlamaV3 LFM3 checkpoint
(e.g. W1 `q4_out`), or on the synthetic LFM3-shaped fixture for dry/host validation. No model downloads,
no GPU work, no installs; reads on-hand checkpoint/pack bytes only.

Phases (each expected to be wrapped by node2-run.py + gpu_gate.py --gate exl3-path-a-lfm3 --phase <name>):
  convert-loader  convert checkpoint -> canonical pack, verify counts/payload vs source, compile+run the
                  merged C++ loader `--check` (canonical schema + lfm3 family hook).
  oracle-subset   verify all matrix payload blobs byte-identical to source, dense headers match, and decode
                  a bounded spread of mul1 integer-K decoder matrices with the pack CPU oracle vs the
                  independent numpy reference (tools/exl3_ref.py; rel <= 1e-9).
  gate            aggregate both phase receipts + gpu_gate receipts (exit 0, PSI<=5, MemAvailable>=2 GiB).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import subprocess
import sys
import tempfile

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import exl3_pack as X  # noqa: E402
import exl3_ref as R  # noqa: E402

GATE_ID = "exl3-path-a-lfm3"
REL_TOL = 1e-9
PSI_ABORT = 5.0
MEM_ABORT_GIB = 2.0


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def list_source_tensors(ckpt: pathlib.Path):
    """Returns (matrix_bases, dense_names, readers) from the checkpoint model safetensors only."""
    all_tensors, readers, _cfg = X._discover_tensors(ckpt)
    matrix_bases = sorted({
        n[: -len(".trellis")] for n in all_tensors
        if n.endswith(".trellis") and
        ((n[: -len(".trellis")] + ".suh") in all_tensors or (n[: -len(".trellis")] + ".su") in all_tensors)
    })
    consumed: set[str] = set()
    for b in matrix_bases:
        for suffix in (".trellis", ".suh", ".svh", ".su", ".sv", ".mul1", ".mcg", ".bias"):
            if (b + suffix) in all_tensors:
                consumed.add(b + suffix)
    dense_names = sorted(n for n in all_tensors if n not in consumed)
    return matrix_bases, dense_names, readers


def resolve_sidecars(a, ckpt: pathlib.Path):
    cfg_file = pathlib.Path(a.config) if a.config else (ckpt / "config.json" if (ckpt / "config.json").is_file() else None)
    tok_file = pathlib.Path(a.tokenizer) if a.tokenizer else None
    if tok_file is None:
        if (ckpt / "tokenizer.json").is_file():
            tok_file = ckpt / "tokenizer.json"
        elif a.hf_dir and (pathlib.Path(a.hf_dir) / "tokenizer.json").is_file():
            tok_file = pathlib.Path(a.hf_dir) / "tokenizer.json"
    if cfg_file is None or not cfg_file.is_file():
        raise X.PackError("checkpoint has no config.json (pass --config FILE)")
    if tok_file is None or not tok_file.is_file():
        raise X.PackError("checkpoint has no tokenizer.json (pass --tokenizer FILE or --hf-dir DIR)")
    return cfg_file, tok_file


def phase_convert_loader(a) -> int:
    ckpt = pathlib.Path(a.checkpoint)
    out_pack = pathlib.Path(a.out_pack)
    work = pathlib.Path(a.work_dir or tempfile.mkdtemp(prefix="exl3_path_a_lfm3_"))
    work.mkdir(parents=True, exist_ok=True)
    receipt_path = pathlib.Path(a.receipt) if a.receipt else work / "pack_convert.json"
    rec: dict = {"kind": "exl3_path_a_lfm3_convert_loader", "ok": False, "phase": "convert-loader",
                 "checkpoint": str(ckpt), "out_pack": str(out_pack), "gate": GATE_ID}
    rc = 1
    try:
        X._require(ckpt.is_dir(), f"checkpoint dir not found: {ckpt}")
        matrix_bases, dense_names, _readers = list_source_tensors(ckpt)
        X._require(matrix_bases, "checkpoint has no EXL3 matrices")
        cfg_file, tok_file = resolve_sidecars(a, ckpt)
        rep = X.convert_checkpoint(ckpt, out_pack, config_file=cfg_file, tokenizer_file=tok_file)
        pf = X.PackFile(out_pack, validate=True)
        X._require(pf.model_config.get("model_type") == "lfm3",
                   f"converted checkpoint model_type is not lfm3: {pf.model_config.get('model_type')!r}")
        X._require(not pf.expert_layouts, "LFM3 bootstrap checkpoint unexpectedly has routed expert layouts")
        X._require(sorted(pf.matrices) == matrix_bases,
                   f"pack matrix set mismatch: expected {len(matrix_bases)} got {len(pf.matrices)}")
        X._require(sorted(pf.dense) == dense_names,
                   f"pack dense set mismatch: expected {len(dense_names)} got {len(pf.dense)}")
        aux = sorted(f["name"] for f in pf.aux_files)
        X._require("tokenizer.json" in aux and "config.json" in aux,
                   f"pack aux missing config/tokenizer: {aux}")
        # compile + run merged C++ loader --check
        loader = pathlib.Path(a.loader_exe) if a.loader_exe else work / "exl3_loader_test"
        if not loader.exists():
            subprocess.run([
                "g++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-I", str(ROOT / "include"),
                str(ROOT / "src/core/exl3_loader.cpp"), str(ROOT / "tests/core/exl3_loader_test.cpp"),
                "-o", str(loader)], check=True, timeout=240, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        lr = subprocess.run([str(loader), "--check", str(out_pack)],
                            capture_output=True, text=True, timeout=120)
        X._require(lr.returncode == 0, f"C++ loader --check failed rc={lr.returncode}: {lr.stderr}{lr.stdout}")
        for needle in ("schema=canonical", "family=lfm3",
                       f"exl3_tensors={len(matrix_bases)}", f"dense_tensors={len(dense_names)}"):
            X._require(needle in lr.stdout, f"C++ loader output missing {needle!r}: {lr.stdout}")
        rec.update({
            "ok": True, "matrices": len(pf.matrices), "dense": len(pf.dense), "aux": aux,
            "pack_bytes": out_pack.stat().st_size, "pack_sha256": sha256_file(out_pack),
            "config_source": str(cfg_file), "tokenizer_source": str(tok_file),
            "convert_report": {k: (len(v) if isinstance(v, list) else v) for k, v in rep.items()
                               if k not in ("bytes", "out")},
            "loader": {"exe": str(loader), "rc": lr.returncode, "stdout": lr.stdout.strip()},
        })
        rc = 0
    except (X.PackError, OSError, subprocess.SubprocessError, ValueError) as e:
        rec["error"] = str(e)
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n")
    print(f"CONVERT-LOADER {'OK' if rec['ok'] else 'FAIL'}: {rec.get('error', '')}")
    return rc


def select_oracle_matrices(pf: X.PackFile, max_matrices: int) -> list[str]:
    cands = []
    for name in sorted(pf.matrices):
        m = pf.matrices[name]
        if name == "lm_head":
            continue   # full [hidden, vocab] weight decode is intentionally bounded out
        if m["cb"] == X.CB_MUL1 and m["k2"] % 2 == 0:
            cands.append(name)
    picks: list[str] = []
    for role in ("feed_forward.w1", "feed_forward.w2", "self_attn.q_proj"):
        for name in cands:
            if name.endswith(role) and name not in picks:
                picks.append(name)
                break
    step = max(1, len(cands) // max(1, max_matrices))
    for i in range(0, len(cands), step):
        if len(picks) >= max_matrices:
            break
        if cands[i] not in picks:
            picks.append(cands[i])
    return picks[:max_matrices]


def phase_oracle_subset(a) -> int:
    out_pack = pathlib.Path(a.out_pack)
    ckpt = pathlib.Path(a.checkpoint) if a.checkpoint else None
    work = pathlib.Path(a.work_dir or tempfile.mkdtemp(prefix="exl3_path_a_lfm3_"))
    work.mkdir(parents=True, exist_ok=True)
    receipt_path = pathlib.Path(a.receipt) if a.receipt else work / "pack_oracle.json"
    rec: dict = {"kind": "exl3_path_a_lfm3_oracle_subset", "ok": False, "phase": "oracle-subset",
                 "out_pack": str(out_pack), "gate": GATE_ID, "rel_tol": REL_TOL}
    rc = 1
    try:
        pf = X.PackFile(out_pack, validate=True)
        X._require(pf.model_config.get("model_type") == "lfm3", "pack is not an lfm3 pack")
        # dense header fidelity vs source (shapes/dtypes/bytes; no bulk payload load)
        if ckpt is not None:
            matrix_bases, dense_names, _ = list_source_tensors(ckpt)
            X._require(sorted(pf.matrices) == matrix_bases, "pack matrix set != source matrix set")
            src = X.SafeTensors(ckpt / "model.safetensors")
            # matrix payload fidelity (all matrices: suh+svh+trellis bytes verbatim)
            for name in matrix_bases:
                exp = src.read_bytes(name + ".suh") + src.read_bytes(name + ".svh") + \
                    src.read_bytes(name + ".trellis")
                got = pf.read_matrix_blob(name)
                X._require(got == exp, f"matrix payload differs from source: {name}")
            dense_checked = 0
            for name in dense_names:
                d = pf.dense.get(name)
                X._require(d is not None, f"pack missing dense tensor {name}")
                info = src.get(name)
                X._require(d["dtype"] == info["dtype"] and list(d.get("shape") or []) == info["shape"] and
                           d["blob_bytes"] == info["bytes"],
                           f"dense header differs from source: {name}")
                dense_checked += 1
            rec["payload_fidelity"] = {"matrices_checked": len(matrix_bases), "dense_headers_checked": dense_checked,
                                       "ok": True}
        picks = select_oracle_matrices(pf, a.max_matrices)
        X._require(picks, "no mul1 integer-K decoder matrices available for oracle subset")
        rows = []
        worst = 0.0
        for name in picks:
            m = pf.matrices[name]
            blob = pf.read_matrix_blob(name)
            suh = np.frombuffer(blob[:2 * m["k"]], dtype="<f2")
            svh = np.frombuffer(blob[2 * m["k"]:2 * (m["k"] + m["n"])], dtype="<f2")
            tr = np.frombuffer(blob[2 * (m["k"] + m["n"]):], dtype="<u2").reshape(
                m["k"] // 16, m["n"] // 16, 8 * m["k2"])
            ref = R.weight(tr, suh, svh)
            got = pf.decode_weight_f32(name)
            max_abs = float(np.max(np.abs(got - ref))) if got.size else 0.0
            scale = max(1.0, float(np.max(np.abs(ref))))
            rel = max_abs / scale
            mrel = rel <= REL_TOL
            rows.append({"name": name, "k": m["k"], "n": m["n"], "k2": m["k2"], "cb": m["cb"],
                         "max_abs": max_abs, "rel": rel, "ok": bool(mrel)})
            worst = max(worst, rel)
            X._require(mrel, f"CPU oracle parity failed for {name}: rel={rel:.3e} > {REL_TOL}")
        rec.update({"ok": True, "selected": rows, "selected_n": len(rows), "max_rel": worst})
        rc = 0
    except (X.PackError, OSError, ValueError) as e:
        rec["error"] = str(e)
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n")
    print(f"ORACLE-SUBSET {'OK' if rec['ok'] else 'FAIL'}: {rec.get('error', '')}")
    return rc


def _load_json(path: pathlib.Path):
    try:
        return json.loads(path.read_text())
    except Exception:
        return None


def phase_gate(a) -> int:
    gate_out = pathlib.Path(a.gate_out)
    receipt_path = pathlib.Path(a.receipt) if a.receipt else gate_out / "gate.json"
    checks = []
    ok = True

    def check(name: str, cond: bool, detail: str = ""):
        nonlocal ok
        checks.append({"name": name, "ok": bool(cond), "detail": detail})
        if not cond:
            ok = False

    for phase in ("convert-loader", "oracle-subset"):
        p = gate_out / f"{GATE_ID}--{phase}.json"
        g = _load_json(p)
        good = (isinstance(g, dict) and g.get("exit_code") == 0 and g.get("samples_n", 0) >= 1 and
                g.get("psi_mem_avg10_max") is not None and g.get("psi_mem_avg10_max") <= PSI_ABORT and
                g.get("mem_available_min_gib") is not None and g.get("mem_available_min_gib") >= MEM_ABORT_GIB)
        check(f"gpu_gate:{phase}", good, str(p))
    conv = _load_json(gate_out / "pack_convert.json")
    conv_ok = isinstance(conv, dict) and conv.get("ok") is True and \
        isinstance(conv.get("loader"), dict) and conv["loader"].get("rc") == 0 and \
        "family=lfm3" in conv["loader"].get("stdout", "") and conv.get("matrices", 0) > 0
    check("convert_loader_receipt", conv_ok, str(gate_out / "pack_convert.json"))
    orc = _load_json(gate_out / "pack_oracle.json")
    orc_ok = isinstance(orc, dict) and orc.get("ok") is True and orc.get("selected_n", 0) >= 2 and \
        orc.get("max_rel", 1.0) <= REL_TOL and (orc.get("payload_fidelity") or {}).get("ok") is True
    check("oracle_subset_receipt", orc_ok, str(gate_out / "pack_oracle.json"))
    rec = {"kind": "exl3_path_a_lfm3_gate", "ok": ok, "gate": GATE_ID, "checks": checks}
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n")
    print(f"GATE {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase", choices=["convert-loader", "oracle-subset", "gate"], required=True)
    ap.add_argument("--checkpoint", default="")
    ap.add_argument("--hf-dir", default="", help="fallback tokenizer.json source when checkpoint output lacks it")
    ap.add_argument("--out-pack", default="")
    ap.add_argument("--work-dir", default="")
    ap.add_argument("--receipt", default="")
    ap.add_argument("--gate-out", default="")
    ap.add_argument("--loader-exe", default="")
    ap.add_argument("--config", default="")
    ap.add_argument("--tokenizer", default="")
    ap.add_argument("--max-matrices", type=int, default=3)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if a.dry_run:
        print(json.dumps({
            "gate": GATE_ID, "phase": a.phase, "rel_tol": REL_TOL,
            "phases": ["convert-loader", "oracle-subset", "gate"],
            "wrap": "python3 ~/house/jigs/node2-run.py --mode script --max-jobs 4 --timeout 900 -- "
                    "python3 ~/house/jigs/gpu_gate.py --gate exl3-path-a-lfm3 --phase <phase> "
                    "--out ~/scratch/house/node2-gpu-gates -- <this tool> --phase <phase> ...",
            "notes": "bounded host/CPU-only; reads on-hand W1 checkpoint; no downloads/GPU/installs",
        }, indent=2, sort_keys=True))
        return 0
    if a.phase == "convert-loader":
        return phase_convert_loader(a)
    if a.phase == "oracle-subset":
        return phase_oracle_subset(a)
    if not a.gate_out:
        ap.error("--gate-out is required for --phase gate")
    return phase_gate(a)


if __name__ == "__main__":
    sys.exit(main())
