#!/usr/bin/env python3
"""Ready-to-run ExLlamaV3 EXL3 quantization harness (dry-run by default; --execute needs the G1 venv + GPU host).

Pinned upstream requirements verified against ExLlamaV3 v1.7.6 (commit ae654789ee8e6d836c6f9ff9f9fec0200454c850,
convert.py / exllamav3/conversion/convert_model.py):

  convert.py -i <HF_DIR> -o <OUT_DIR> -w <WORK_DIR> -b <BITS> -hb <HEAD_BITS> -eb <EMBED_BITS> -cb mul1 -d <DEVICE>

  * convert.py's `-b` sets decoder/matrix bitrate; head and embed defaults are `-hb 6`, `-eb 16`.
  * The converter un-ties a tied source embedding: it writes a separate quantized lm_head at head_bits (6 default)
    beside the unquantized BF16 embedding table (embed_bits 16 default), so our primary 4.0 bpw output is ~1.36 GiB
    (probe footprint) not 1.17 GiB; pass `-hb 4`/`-eb 4` explicitly only if a different footprint is wanted.
  * `-i` must be the lossless GGUF-derived HF directory (tools/exl3_hf.py emit --verify); `--gguf` re-validates it.
  * It needs ExLlamaV3's compiled extension + torch on CUDA/ROCm; node3 cannot run it (GTX 1050 sm_61/3GB). Node2 is
    the primary heavy host per orchestrator; serialize windows after 4926cb/757cb3 and do NOT launch one from here.

  plan/dry-run:  python3 tools/exl3_quantize.py --hf-dir DIR --work-dir W --out-dir O --bits 4.0 \
                     --convert /path/to/exllamav3/convert.py
  execute (G1/G2): add --execute [--gguf GGUF --hash-output]
  ladder 3.0bpw:   run the same with --bits 3.0 and separate work/out dirs

After a successful execute it runs tools/exl3_checkpoint.py inspect on the output and writes
<work-dir>/quantize_report.json (+ logs/quantize-b<b>.log).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import pathlib
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import exl3_checkpoint  # noqa: E402

UPSTREAM = {"repo": "https://github.com/turboderp-org/exllamav3", "tag": "v1.7.6",
            "commit": "ae654789ee8e6d836c6f9ff9f9fec0200454c850"}


class QuantError(Exception):
    pass


def _sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def env_report(convert: pathlib.Path) -> dict:
    spec_torch = importlib.util.find_spec("torch")
    spec_exl = importlib.util.find_spec("exllamav3")
    rep = {
        "python": sys.version.split()[0],
        "convert": str(convert),
        "convert_sha256": _sha256(convert) if convert.is_file() else None,
        "torch_spec": bool(spec_torch),
        "exllamav3_spec": bool(spec_exl),
    }
    if convert.is_file():
        try:
            r = subprocess.run(["git", "-C", str(convert.parent), "rev-parse", "HEAD"],
                               capture_output=True, text=True, timeout=10)
            rep["convert_dir_git_head"] = r.stdout.strip() if r.returncode == 0 else None
        except Exception:
            rep["convert_dir_git_head"] = None
    try:
        import importlib.metadata as md
        rep["versions"] = {p: md.version(p) for p in ("torch", "exllamav3", "transformers", "tokenizers", "safetensors")
                           if any(d.metadata.get("Name", "").lower() == p for d in md.distributions())}
    except Exception:
        rep["versions"] = {}
    return rep


def make_command(py: str, convert: pathlib.Path, hf_dir: pathlib.Path, work_dir: pathlib.Path,
                 out_dir: pathlib.Path, bits: float, head_bits: float, embed_bits: int,
                 device: str, resume: bool = False) -> list[str]:
    cmd = [py, str(convert), "-i", str(hf_dir), "-o", str(out_dir), "-w", str(work_dir),
           "-b", str(bits), "-hb", str(head_bits), "-eb", str(embed_bits), "-cb", "mul1", "-d", str(device)]
    if resume:
        cmd.append("-r")
    return cmd


def validate_inputs(hf_dir: pathlib.Path, gguf: pathlib.Path | None) -> dict:
    issues = []
    if not hf_dir.is_dir():
        issues.append(f"hf dir missing: {hf_dir}")
    else:
        for f in ("config.json", "tokenizer.json"):
            if not (hf_dir / f).is_file():
                issues.append(f"missing {f} in {hf_dir}")
        if not list(hf_dir.glob("*.safetensors")):
            issues.append(f"no *.safetensors in {hf_dir}")
        try:
            cfg = json.loads((hf_dir / "config.json").read_text())
            if cfg.get("architectures") != ["Lfm3ForCausalLM"]:
                issues.append(f"config architectures {cfg.get('architectures')!r}, expected Lfm3ForCausalLM")
            for k in ("hidden_size", "norm_eps", "layer_types", "rope_parameters"):
                if k not in cfg:
                    issues.append(f"config missing {k}")
        except Exception as e:
            issues.append(f"config.json: {e}")
    if gguf is not None:
        import exl3_hf
        try:
            vr = exl3_hf.validate_hf(gguf, hf_dir, verify_hashes=False)
            if not vr["ok"]:
                issues.extend(vr["issues"])
        except Exception as e:
            issues.append(f"hf validate vs gguf failed: {e}")
    return {"ok": not issues, "issues": issues}


def plan_quantize(args) -> dict:
    hf_dir = pathlib.Path(args.hf_dir).resolve()
    work_dir = pathlib.Path(args.work_dir).resolve()
    out_dir = pathlib.Path(args.out_dir).resolve()
    if args.convert:
        convert = pathlib.Path(args.convert).resolve()
    elif args.bits and args.convert is None:
        convert = pathlib.Path(args.convert) if args.convert else pathlib.Path("exllamav3/convert.py")
    else:
        convert = pathlib.Path(args.convert) if args.convert else pathlib.Path("exllamav3/convert.py")
    inp = validate_inputs(hf_dir, pathlib.Path(args.gguf).resolve() if args.gguf else None)
    env = env_report(convert)
    cmd = make_command(sys.executable, convert, hf_dir, work_dir, out_dir,
                       float(args.bits), float(args.head_bits), int(args.embed_bits), str(args.device), args.resume)
    return {
        "dry_run": not args.execute,
        "upstream": UPSTREAM,
        "command": cmd,
        "shell": " ".join(cmd),
        "input_validation": inp,
        "env": env,
        "dirs": {"hf_dir": str(hf_dir), "work_dir": str(work_dir), "out_dir": str(out_dir)},
        "bits": {"decoder": float(args.bits), "head": float(args.head_bits), "embed": int(args.embed_bits)},
        "requires": "G1 venv (torch + exllamav3_ext) and an orchestrator-scheduled GPU window; no node2/GPU use "
                    "from node3 MVP",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


def execute(args, plan: dict) -> int:
    if not plan["input_validation"]["ok"]:
        raise QuantError("input validation failed: " + "; ".join(plan["input_validation"]["issues"]))
    env = plan["env"]
    if not env["torch_spec"] or not env["exllamav3_spec"]:
        raise QuantError("torch/exllamav3 not importable in this Python; activate the G1 venv on the GPU host")
    convert = pathlib.Path(plan["env"]["convert"])
    if not convert.is_file():
        raise QuantError(f"convert.py not found: {convert}")
    work = pathlib.Path(plan["dirs"]["work_dir"])
    out = pathlib.Path(plan["dirs"]["out_dir"])
    work.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    logs = work / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    log_path = logs / f"quantize-b{args.bits}.log"
    t0 = time.time()
    with open(log_path, "w", encoding="utf-8") as log:
        log.write(json.dumps(plan, indent=2) + "\n")
        log.flush()
        proc = subprocess.run(plan["command"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, timeout=args.timeout)
        log.write(proc.stdout or "")
    plan["returncode"] = proc.returncode
    plan["elapsed_s"] = round(time.time() - t0, 2)
    plan["log"] = str(log_path)
    if proc.returncode != 0:
        plan["error"] = f"convert.py exited {proc.returncode}"
        (work / "quantize_report.json").write_text(json.dumps(plan, indent=2) + "\n")
        print(f"QUANTIZE FAILED rc={proc.returncode}; see {log_path}", file=sys.stderr)
        return 1
    insp = exl3_checkpoint.inspect_checkpoint(out)
    plan["checkpoint_inspect"] = insp
    if args.hash_output:
        plan["output_shards"] = [{"file": p.name, "bytes": p.stat().st_size, "sha256": _sha256(p)}
                                 for p in sorted(out.glob("*.safetensors"))]
    (work / "quantize_report.json").write_text(json.dumps(plan, indent=2) + "\n")
    print(f"QUANTIZE OK -> {out} ({insp.get('exl3_matrix_count')} EXL3 matrices, inspect_ok={insp.get('ok')})")
    return 0 if insp.get("ok") else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hf-dir", required=True)
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--bits", type=float, required=True, help="decoder bitrate, e.g. 4.0 primary / 3.0 ladder")
    ap.add_argument("--head-bits", type=float, default=6.0, help="ExLlamaV3 default head_bits=6")
    ap.add_argument("--embed-bits", type=int, default=16, help="ExLlamaV3 default embed_bits=16 (BF16 embed)")
    ap.add_argument("--convert", help="path to pinned ExLlamaV3 convert.py")
    ap.add_argument("--device", default="0", help="convert.py -d devices (e.g. 0)")
    ap.add_argument("--gguf", help="optional on-hand BF16 GGUF to validate hf-dir against")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--execute", action="store_true", help="actually run convert.py (needs G1 venv + GPU window)")
    ap.add_argument("--timeout", type=int, default=3600)
    ap.add_argument("--hash-output", action="store_true")
    ap.add_argument("--plan-out")
    a = ap.parse_args()
    try:
        plan = plan_quantize(a)
        if a.plan_out:
            pathlib.Path(a.plan_out).write_text(json.dumps(plan, indent=2) + "\n")
        if not a.execute:
            print(json.dumps(plan, indent=2))
            return 0 if plan["input_validation"]["ok"] else 1
        return execute(a, plan)
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
