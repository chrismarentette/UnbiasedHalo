#!/usr/bin/env python3
"""Fail-closed smoke test for the isolated ExLlamaV3 ROCm 10 venv (card dc1438).

Run with the venv's own Python, with no inherited ROCm 6.2/7.14 environment::

    env -u LD_LIBRARY_PATH -u ROCM_PATH -u ROCM_HOME -u HIP_PATH -u HIP_PLATFORM \
        /home/ctmar/venvs/exl3-rocm10/bin/python scripts/verify_exl3_env.py \
        --expected-gfx gfx1151 --expected-torch 2.13.0+rocm10.0.0

Exit 0 only when Python is an isolated venv, PyTorch is the pinned ROCm 10.0 build,
a wave32 gfx1151 device is visible, a tiny GPU op succeeds, and the precompiled
ExLlamaV3 extension imports. Never installs or mutates anything.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

FORBIDDEN_ROCM_ENV = ("ROCM_PATH", "ROCM_HOME", "HIP_PATH", "HIP_PLATFORM", "LD_LIBRARY_PATH")
FOREIGN_ROOTS = ("/home/ctmar/rocm/install", "/opt/rocm", "/usr/lib/x86_64-linux-gnu")


def fail(msg: str, failures: list[str]) -> None:
    failures.append(msg)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--expected-gfx", default="gfx1151")
    ap.add_argument("--expected-torch", default="2.13.0+rocm10.0.0")
    ap.add_argument("--expected-rocm", default="10.0.0")
    ap.add_argument("--json-out", default="")
    args = ap.parse_args(argv)

    failures: list[str] = []
    report: dict = {}

    # 1. Isolated venv and clean environment (no mixing with system/TreRock ROCm).
    report["python"] = sys.version.split()[0]
    report["executable"] = sys.executable
    report["prefix"] = sys.prefix
    report["base_prefix"] = sys.base_prefix
    if sys.version_info[:2] != (3, 14):
        fail(f"expected Python 3.14 (cp314 wheelhouse), got {sys.version.split()[0]}", failures)
    if sys.prefix == sys.base_prefix:
        fail("not running inside an isolated venv (sys.prefix == sys.base_prefix)", failures)
    if os.environ.get("PYTHONPATH"):
        fail(f"PYTHONPATH is set ({os.environ['PYTHONPATH']!r}); run with a clean env", failures)
    for k in FORBIDDEN_ROCM_ENV:
        v = os.environ.get(k)
        if v and any(root in v for root in FOREIGN_ROOTS):
            fail(f"{k} points at a foreign ROCm tree: {v!r}", failures)
    for k in ("ROCM_PATH", "ROCM_HOME", "HIP_PATH"):
        if os.environ.get(k):
            fail(f"{k} set ({os.environ[k]!r}); unset it so the pip ROCm 10 SDK is used", failures)

    # 2. Imports and versions.
    try:
        import torch
    except Exception as e:  # noqa: BLE001
        fail(f"import torch failed: {type(e).__name__}: {e}", failures)
        report["failures"] = failures
        print(json.dumps(report, indent=2))
        return 1

    report["torch"] = torch.__version__
    report["torch_hip"] = getattr(torch.version, "hip", None)
    report["torch_rocm"] = getattr(torch.version, "rocm", None)
    report["torch_cuda"] = getattr(torch.version, "cuda", None)
    if torch.__version__ != args.expected_torch:
        fail(f"torch version {torch.__version__!r} != expected {args.expected_torch!r}", failures)
    rocm_ver = getattr(torch.version, "rocm", None)
    if not rocm_ver or not str(rocm_ver).startswith(args.expected_rocm.split(".")[0] + "."):
        fail(f"torch.version.rocm={rocm_ver!r} is not ROCm {args.expected_rocm} line", failures)
    if getattr(torch.version, "cuda", None):
        fail(f"torch.version.cuda={torch.version.cuda!r}; expected ROCm build", failures)
    if not getattr(torch.version, "hip", None):
        fail("torch.version.hip is empty; expected ROCm/HIP build", failures)

    # 3. Device smoke: wave32 gfx1151, GPU available, tiny op.
    try:
        avail = torch.cuda.is_available()
        report["cuda_available"] = bool(avail)
        report["device_count"] = int(torch.cuda.device_count())
        if not avail or torch.cuda.device_count() < 1:
            fail("torch.cuda.is_available() is false or no ROCm device visible", failures)
        else:
            props = torch.cuda.get_device_properties(0)
            gcn = getattr(props, "gcnArchName", "")
            arch = str(gcn).split(":")[0]
            report["device_name"] = getattr(props, "name", None)
            report["gcn_arch_name"] = gcn
            report["warp_size"] = getattr(props, "warp_size", None)
            report["integrated"] = getattr(props, "integrated", None)
            if arch != args.expected_gfx:
                fail(f"device 0 gcnArchName={gcn!r} (arch {arch!r}) != expected {args.expected_gfx!r}", failures)
            if int(getattr(props, "warp_size", 0)) != 32:
                fail(f"device 0 wavefront width {getattr(props, 'warp_size', None)!r} != 32 (wave32 required)", failures)
            a = torch.ones(16, device="cuda", dtype=torch.float32)
            total = float(a.sum().item())
            report["tiny_op_sum"] = total
            if total != 16.0:
                fail(f"tiny GPU sum expected 16.0, got {total!r}", failures)
            m = torch.arange(64, dtype=torch.float32, device="cuda").reshape(8, 8)
            mm = m @ m
            if not bool(torch.isfinite(mm).all().item()):
                fail("tiny GPU matmul produced non-finite values", failures)
    except Exception as e:  # noqa: BLE001
        fail(f"GPU smoke raised {type(e).__name__}: {e}", failures)

    # 4. ExLlamaV3 pinned import + precompiled extension.
    try:
        import exllamav3
        import exllamav3.ext as ex_ext
        import exllamav3.version as ex_version
        from exllamav3 import Config, Model, Cache, Tokenizer, Generator  # noqa: F401
        report["exllamav3_version"] = getattr(ex_version, "__version__", None)
        report["exllamav3_ext_precompiled"] = bool(ex_ext.is_precompiled_extension_available())
        report["exllamav3_ext_file"] = getattr(getattr(ex_ext, "exllamav3_ext", None), "__file__", None)
        if report["exllamav3_version"] != "1.7.6":
            fail(f"exllamav3 version {report['exllamav3_version']!r} != 1.7.6", failures)
        if not report["exllamav3_ext_precompiled"]:
            fail("exllamav3 precompiled extension is not available", failures)
        if not report["exllamav3_ext_file"] or not Path(report["exllamav3_ext_file"]).exists():
            fail(f"exllamav3_ext shared object missing: {report['exllamav3_ext_file']!r}", failures)
    except Exception as e:  # noqa: BLE001
        fail(f"exllamav3 import/extension smoke failed: {type(e).__name__}: {e}", failures)

    # 5. Conversion support imports (informational, all must import).
    for mod in ("tokenizers", "safetensors", "transformers", "numpy"):
        try:
            m = __import__(mod)
            report[mod] = getattr(m, "__version__", "?")
        except Exception as e:  # noqa: BLE001
            fail(f"import {mod} failed: {type(e).__name__}: {e}", failures)

    report["ok"] = not failures
    report["failures"] = failures
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if failures:
        print(f"SMOKE FAILED ({len(failures)} failure(s))", file=sys.stderr)
        return 1
    print("SMOKE PASS: isolated ROCm 10 venv + gfx1151 + exllamav3 precompiled extension")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
