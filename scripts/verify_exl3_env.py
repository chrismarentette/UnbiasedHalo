#!/usr/bin/env python3
"""Fail-closed smoke test for the isolated ExLlamaV3 ROCm 10 venv (card dc1438).

Run with the venv's own Python, with no inherited ROCm 6.2/7.14 environment::

    env -u LD_LIBRARY_PATH -u ROCM_PATH -u ROCM_HOME -u HIP_PATH -u HIP_PLATFORM \
        -u PYTHONPATH -u PYTHONHOME \
        /home/ctmar/venvs/exl3-rocm10/bin/python scripts/verify_exl3_env.py \
        --expected-gfx gfx1151 --expected-torch 2.13.0+rocm10.0.0 \
        --expected-rocm 10.0.0 --check-8086

Exit 0 only when Python is an isolated venv, PyTorch is the pinned ROCm 10.0.0 build
(exact --expected-rocm match), a wave32 gfx1151 device is visible, a tiny GPU op
succeeds, and the precompiled ExLlamaV3 extension imports. `--check-8086` fails if
node2 `:8086/running` reports an active job (collision guard; connection-refused is
expected inside the exclusive window). `--selftest` runs pure-Python negative
controls (ROCm 10.1/10.2 rejected, PYTHONHOME/PYTHONPATH/foreign ROCm rejected).
Never installs or mutates anything.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request
from pathlib import Path

FORBIDDEN_ROCM_ENV = ("ROCM_PATH", "ROCM_HOME", "HIP_PATH", "HIP_PLATFORM", "LD_LIBRARY_PATH")
FOREIGN_ROOTS = ("/home/ctmar/rocm/install", "/opt/rocm", "/usr/lib/x86_64-linux-gnu")
RUNNING_8086_URL = "http://10.42.0.2:8086/running"


def fail(msg: str, failures: list[str]) -> None:
    failures.append(msg)


def rocm_version_matches(actual, expected: str) -> bool:
    """Exact match: 10.0.0 accepts only 10.0.0, not 10.1.0/10.2.0/prefix matches."""
    return actual is not None and str(actual) == str(expected)


def clean_env_issues(env: dict[str, str]) -> list[str]:
    issues: list[str] = []
    if env.get("PYTHONPATH"):
        issues.append(f"PYTHONPATH is set ({env['PYTHONPATH']!r}); run with a clean env")
    if env.get("PYTHONHOME"):
        issues.append(f"PYTHONHOME is set ({env['PYTHONHOME']!r}); run with a clean env")
    for k in FORBIDDEN_ROCM_ENV:
        v = env.get(k)
        if v and any(root in v for root in FOREIGN_ROOTS):
            issues.append(f"{k} points at a foreign ROCm tree: {v!r}")
    for k in ("ROCM_PATH", "ROCM_HOME", "HIP_PATH"):
        if env.get(k):
            issues.append(f"{k} set ({env[k]!r}); unset it so the pip ROCm 10 SDK is used")
    return issues


def check_node2_8086(report: dict) -> list[str]:
    """Collision guard: fail if :8086 reports running jobs; refused is OK in window."""
    try:
        with urllib.request.urlopen(RUNNING_8086_URL, timeout=1.5) as resp:
            data = json.loads(resp.read().decode("utf-8", "replace"))
        if isinstance(data, list):
            running = data
        elif isinstance(data, dict) and isinstance(data.get("running"), list):
            running = data["running"]
        else:
            return [f"unexpected :8086/running payload: {data!r}"]
        report["node2_8086_running"] = len(running)
        if len(running) > 0:
            return [f"node2 :8086 has {len(running)} running job(s); refusing to co-schedule"]
        return []
    except Exception as e:  # noqa: BLE001 — refused expected when exclusive window hard-stopped :8086
        report["node2_8086_running"] = f"not_listening_or_unreachable ({type(e).__name__})"
        return []


def selftest() -> int:
    assert rocm_version_matches("10.0.0", "10.0.0")
    for bad in ("10.1.0", "10.2.0", "10.0", "10.0.0+local", None, ""):
        assert not rocm_version_matches(bad, "10.0.0"), bad
    assert clean_env_issues({}) == []
    assert clean_env_issues({"PYTHONPATH": "/x"})
    assert clean_env_issues({"PYTHONHOME": "/x"})
    assert clean_env_issues({"LD_LIBRARY_PATH": "/home/ctmar/rocm/install/lib"})
    assert clean_env_issues({"ROCM_PATH": "/opt/rocm"})
    assert clean_env_issues({"HIP_PATH": "/x"})
    print("verify_exl3_env selftest PASS: exact ROCm match (10.0.0 accepted; 10.1.0/10.2.0/10.0/10.0.0+local/None rejected); PYTHONHOME/PYTHONPATH/foreign ROCm rejected")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--expected-gfx", default="gfx1151")
    ap.add_argument("--expected-torch", default="2.13.0+rocm10.0.0")
    ap.add_argument("--expected-rocm", default="10.0.0")
    ap.add_argument("--json-out", default="")
    ap.add_argument("--check-8086", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)
    if args.selftest:
        return selftest()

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
    failures.extend(clean_env_issues(dict(os.environ)))
    if args.check_8086:
        failures.extend(check_node2_8086(report))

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
    if not rocm_version_matches(rocm_ver, args.expected_rocm):
        fail(f"torch.version.rocm={rocm_ver!r} != expected ROCm {args.expected_rocm!r} (exact match required)", failures)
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
