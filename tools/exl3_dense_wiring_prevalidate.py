#!/usr/bin/env python3
"""Node3 pre-validation receipt generator for the 40a95b dense EXL3 prefill wiring pass scripts.

Runs outside the node2 GPU pipeline (CPU only, no GPU/node2/network/model weights):
  * compiles + runs the host wiring test and the merged dense dispatch host test;
  * compiles + runs the 6 wiring + 5 callsite planted negctls (each MUST exit rc=1);
  * compiles the bounded real-pack probe;
  * py_compile + unit tests for the PREREG runner/phase scripts;
  * check_switches.py + check_doc_citations.py;
  * runner --dry-run plans (tiny/all);
  * synthetic full-receipt round-trip + falsy-zero + truncated/invalid negctls;
  * writes a script-sha256-keyed prevalidation receipt to <scratch>/prevalidation/<sha>.json and
    ~/house/receipts/prevalidation/<sha>.json (parsed back before exit).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
SCRATCH = pathlib.Path(os.path.expanduser("~/scratch/unbiased-halo/exl3-dense-callsite"))
HERE = pathlib.Path(os.path.expanduser("~/house/receipts/prevalidation"))
RUNNER = ROOT / "tools" / "exl3_dense_wiring_prereg.py"
PHASE = ROOT / "tools" / "exl3_dense_wiring_phase.py"
NEGCTLS = [
    "STRATA_NEGCTL_EXL3_DENSE_WIRING_ALLOW_BAD_GEOM",
    "STRATA_NEGCTL_EXL3_DENSE_WIRING_ALLOW_MIXED",
    "STRATA_NEGCTL_EXL3_DENSE_WIRING_ALLOW_AMBIGUOUS",
    "STRATA_NEGCTL_EXL3_DENSE_WIRING_SKIP_HOST_HOOKS",
    "STRATA_NEGCTL_EXL3_DENSE_WIRING_SKIP_BIAS",
    "STRATA_NEGCTL_EXL3_DENSE_WIRING_DEQUANT_PER_ROW",
]
CALLSITE_NEGCTLS = [
    "STRATA_NEGCTL_EXL3_DENSE_CALLSITE_FALLBACK_ON_EXL3",
    "STRATA_NEGCTL_EXL3_DENSE_CALLSITE_ALLOW_STRIDES",
    "STRATA_NEGCTL_EXL3_DENSE_CALLSITE_DEQUANT_PER_ROW",
    "STRATA_NEGCTL_EXL3_DENSE_CALLSITE_SKIP_HOST_VALIDATE",
    "STRATA_NEGCTL_EXL3_DENSE_CALLSITE_MLP_FALLBACK",
]
VALIDATOR_VERSION = "exl3-dense-wiring-prevalidate-v1"


def sha256_file(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run(cmd, timeout, cwd=ROOT):
    p = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True, timeout=timeout)
    return p.returncode, p.stdout or "", p.stderr or ""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--from-existing", action="store_true",
                    help="reuse already-compiled node3 binaries/logs (no g++ compile; e.g. node3 compile pause)")
    a = ap.parse_args()
    sys.path.insert(0, str(ROOT / "tools"))
    import exl3_dense_wiring_prereg as R  # noqa: E402
    import exl3_dense_wiring_phase as P  # noqa: E402

    build = SCRATCH / "prevalidation_build"
    build.mkdir(parents=True, exist_ok=True)
    checks = []
    ok_all = True

    def add(name, ok, detail=""):
        nonlocal ok_all
        checks.append({"name": name, "ok": bool(ok), "detail": detail})
        if not ok:
            ok_all = False
        print(f"{'PASS' if ok else 'FAIL'} {name} {detail}")

    gxx = os.environ.get("CXX") or shutil.which("g++") or "g++"
    srcs = [str(ROOT / "tests/prefill/exl3_dense_wiring_test.cpp"),
            str(ROOT / "src/prefill/exl3_dense_wiring.cpp"),
            str(ROOT / "src/prefill/exl3_dense_dispatch.cpp"),
            str(ROOT / "src/core/exl3_loader.cpp"),
            str(ROOT / "src/core/exl3_pack.cpp")]
    inc = f"-I{ROOT}/include"
    pre_build = SCRATCH / "build"
    neg_dir = SCRATCH / "negctls"

    if a.from_existing:
        # Reuse already-compiled binaries from the pre-pause node3 build evidence (no compile).
        host_bin = pre_build / "exl3_dense_wiring_test"
        dispatch_bin = pre_build / "exl3_dense_dispatch_test"
        add("host_test_binary_present", host_bin.is_file(), str(host_bin))
        if host_bin.is_file():
            rc, out, err = run([str(host_bin)], 180)
            add("host_test_run", rc == 0 and "0 failed" in out,
                out.strip().splitlines()[-1] if out.strip() else err[-200:])
        add("dispatch_test_binary_present", dispatch_bin.is_file(), str(dispatch_bin))
        if dispatch_bin.is_file():
            rc, out, err = run([str(dispatch_bin)], 180)
            add("dispatch_test_run", rc == 0 and "0 failed" in out,
                out.strip().splitlines()[-1] if out.strip() else err[-200:])
        for m in NEGCTLS:
            binp = neg_dir / m
            add(f"negctl_binary_present_{m}", binp.is_file(), str(binp))
            if binp.is_file():
                rc, out, err = run([str(binp)], 180)
                add(f"negctl_{m}", rc == 1, f"rc={rc}")
        cs_bin = pre_build / "exl3_dense_callsite_test"
        if cs_bin.is_file():
            rc, out, err = run([str(cs_bin), str(ROOT / "src/prefill/prefill.cpp")], 180)
            add("callsite_test_run", rc == 0 and "0 failed" in out,
                out.strip().splitlines()[-1] if out.strip() else err[-200:])
        else:
            add("callsite_test_compile_deferred_to_node2_build", False,
                "node3 g++ compile paused by manager; callsite test + 5 callsite negctls must compile in node2 BUILD slot")
        if not (pre_build / "exl3_dense_wiring_probe").is_file():
            add("probe_compile_deferred_to_node2_build", False,
                "node3 g++ compile paused by manager; full probe link must run in node2 BUILD slot")
        else:
            add("probe_binary_present", True, str(pre_build / "exl3_dense_wiring_probe"))
    else:
        # Full compile validation.  All independent g++ compiles run in parallel so a node2 BUILD-mode slot
        # (32 cores) finishes the 9 compiles in ~30-60s instead of serializing on one core.  BUILD_JOBS defaults 30.
        jobs = max(1, int(os.environ.get("BUILD_JOBS", "30")))
        dsrcs = [str(ROOT / "tests/prefill/exl3_dense_dispatch_test.cpp"),
                 str(ROOT / "src/prefill/exl3_dense_dispatch.cpp"),
                 str(ROOT / "src/core/exl3_loader.cpp"), str(ROOT / "src/core/exl3_pack.cpp")]
        psrcs = [str(ROOT / "tools/exl3_dense_wiring_probe.cpp"),
                 str(ROOT / "src/prefill/exl3_dense_wiring.cpp"),
                 str(ROOT / "src/prefill/exl3_dense_dispatch.cpp"),
                 str(ROOT / "src/core/exl3_loader.cpp"), str(ROOT / "src/core/exl3_pack.cpp")]
        cs_srcs = [str(ROOT / "tests/prefill/exl3_dense_callsite_test.cpp"),
                   str(ROOT / "src/prefill/exl3_dense_callsite.cpp"),
                   str(ROOT / "src/prefill/exl3_dense_wiring.cpp"),
                   str(ROOT / "src/prefill/exl3_dense_dispatch.cpp"),
                   str(ROOT / "src/core/exl3_loader.cpp"), str(ROOT / "src/core/exl3_pack.cpp")]
        compile_jobs = [
            ("host_test_compile", [gxx, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", inc] + srcs +
             ["-o", str(build / "exl3_dense_wiring_test")]),
            ("callsite_test_compile", [gxx, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", inc] + cs_srcs +
             ["-o", str(build / "exl3_dense_callsite_test")]),
            ("dispatch_test_compile", [gxx, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", inc] + dsrcs +
             ["-o", str(build / "exl3_dense_dispatch_test")]),
            ("probe_compile", [gxx, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", inc] + psrcs +
             ["-o", str(build / "exl3_dense_wiring_probe")]),
        ]
        for m in NEGCTLS:
            compile_jobs.append((f"negctl_compile_{m}",
                                 [gxx, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", "-D" + m, inc] +
                                 srcs + ["-o", str(build / f"neg_{m}")]))
        for m in CALLSITE_NEGCTLS:
            compile_jobs.append((f"negctl_compile_{m}",
                                 [gxx, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", "-D" + m, inc] +
                                 cs_srcs + ["-o", str(build / f"neg_{m}")]))
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(jobs, len(compile_jobs))) as ex:
            futs = [(name, ex.submit(run, cmd, 240)) for name, cmd in compile_jobs]
            results = []
            for name, fut in futs:
                rc, out, err = fut.result()
                add(name, rc == 0, (err or out).strip()[-200:] if rc else "")
                results.append((name, rc))
        compiled = dict(results)

        if compiled.get("host_test_compile"):
            rc, out, err = run([str(build / "exl3_dense_wiring_test")], 180)
            add("host_test_run", rc == 0 and "0 failed" in out,
                out.strip().splitlines()[-1] if out.strip() else err[-200:])
        if compiled.get("callsite_test_compile"):
            rc, out, err = run([str(build / "exl3_dense_callsite_test"), str(ROOT / "src/prefill/prefill.cpp")], 180)
            add("callsite_test_run", rc == 0 and "0 failed" in out,
                out.strip().splitlines()[-1] if out.strip() else err[-200:])
        if compiled.get("dispatch_test_compile"):
            rc, out, err = run([str(build / "exl3_dense_dispatch_test")], 180)
            add("dispatch_test_run", rc == 0 and "0 failed" in out,
                out.strip().splitlines()[-1] if out.strip() else err[-200:])
        for m in NEGCTLS + CALLSITE_NEGCTLS:
            if not compiled.get(f"negctl_compile_{m}"):
                continue
            rc, out, err = run([str(build / f"neg_{m}")], 180)
            add(f"negctl_{m}", rc == 1, f"rc={rc}")

    # python compile + unit tests
    rc, out, err = run([sys.executable, "-m", "py_compile", str(RUNNER), str(PHASE),
                        str(ROOT / "tools/test_exl3_dense_wiring_prereg.py")], 60)
    add("py_compile", rc == 0, (err or out).strip()[-200:] if rc else "")
    rc, out, err = run([sys.executable, "-m", "unittest", "tools/test_exl3_dense_wiring_prereg.py"], 120)
    add("prereg_unit_tests", rc == 0, (err or out).strip().splitlines()[-1] if (err or out).strip() else "")

    # gates
    rc, out, err = run([sys.executable, str(ROOT / "tools/check_switches.py"), "."], 60)
    add("check_switches", rc == 0 and "PASS:" in out, out.strip().splitlines()[-1] if out.strip() else err[-200:])
    rc, out, err = run([sys.executable, str(ROOT / "tools/check_doc_citations.py"), str(ROOT)], 60)
    add("check_doc_citations", rc == 0, out.strip().splitlines()[-1] if out.strip() else err[-200:])

    # dry-run plans
    for stage in ("tiny", "all"):
        rc, out, err = run([sys.executable, str(RUNNER), "--dry-run", "--stage", stage], 60)
        try:
            plan = json.loads(out)
            good = (rc == 0 and plan.get("prereg", {}).get("gate") == "exl3-dense-wiring" and
                    "build" in plan.get("stages", []) and "tiny-parity" in plan.get("stages", []))
        except Exception:
            good = False
        add(f"dry_run_{stage}", good, "" if good else (err or out)[-200:])

    # synthetic receipt round-trip + falsy-zero + negctls
    good_tiny = {
        "ok": True, "phase": "tiny-parity",
        "host_test": {"rc": 0, "ok": True, "summary": "exl3_dense_wiring_test: 103 checks, 0 failed"},
        "callsite_test": {"rc": 0, "ok": True, "summary": "exl3_dense_callsite_test: 80 checks, 0 failed"},
        "negctls": {m: {"rc": 1, "ok": True} for m in NEGCTLS + CALLSITE_NEGCTLS},
        "device_tiny": {"rc": 0, "ok": True, "max_rel": 0.0, "matrices": 3, "dequant_calls": 3,
                        "gemm_calls": 3, "checks": 40, "failed": 0},
    }
    rt = SCRATCH / "prevalidation" / "roundtrip_receipts.json"
    rt.parent.mkdir(parents=True, exist_ok=True)
    rt.write_text(json.dumps({"tiny_zero_rel": good_tiny,
                              "subset_skip": {"ok": True, "skipped": True, "reason": "stage absent"}},
                             allow_nan=False))
    parsed = json.loads(rt.read_text())
    tiny_path = rt.parent / "tiny_rt.json"
    tiny_path.write_text(json.dumps(parsed["tiny_zero_rel"]))
    add("receipt_tiny_falsy_zero_valid", R.validate_tiny_phase(str(tiny_path))[0], "max_rel=0.0")
    subset_path = rt.parent / "subset_rt.json"
    subset_path.write_text(json.dumps(parsed["subset_skip"]))
    add("receipt_subset_skip_valid", R.validate_subset_phase(str(subset_path))[0], "")
    trunc = rt.parent / "trunc.json"
    trunc.write_text('{"ok": true, "device_tiny": {"max_rel": 0.0')
    add("receipt_truncated_refused", R.validate_tiny_phase(str(trunc))[0] is False, "truncated json")
    bad = json.loads(json.dumps(parsed["tiny_zero_rel"]))
    bad["device_tiny"]["max_rel"] = None
    bad_path = rt.parent / "bad.json"
    bad_path.write_text(json.dumps(bad))
    add("receipt_missing_max_rel_refused", R.validate_tiny_phase(str(bad_path))[0] is False, "max_rel None")

    script_sha = sha256_file(RUNNER)
    rec = {
        "kind": "exl3-dense-wiring-prevalidation",
        "validator_version": VALIDATOR_VERSION,
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "host": os.uname().nodename,
        "root": str(ROOT),
        "scripts": {
            "prereg_runner": {"path": str(RUNNER), "sha256": script_sha},
            "phase_script": {"path": str(PHASE), "sha256": sha256_file(PHASE)},
        },
        "checks": checks,
        "ok": ok_all,
        "compile_mode": "from_existing_node3_binaries" if a.from_existing else "full_compile",
        "admission_ready": bool((not a.from_existing) and ok_all),
        "requires_full_compile": True,
        "node3_compile_paused_by_manager": bool(a.from_existing),
        "falsy_zero_checked": True,
        "synthetic_roundtrip": True,
    }
    out_path = SCRATCH / "prevalidation" / f"{script_sha}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(rec, indent=1, sort_keys=True, allow_nan=False) + "\n"
    out_path.write_text(text)
    # parse back complete receipt
    back = json.loads(out_path.read_text())
    if (back.get("ok") is not ok_all or back.get("admission_ready") is not bool((not a.from_existing) and ok_all)
            or back["scripts"]["prereg_runner"]["sha256"] != script_sha):
        print("FAIL prevalidation receipt readback", file=sys.stderr)
        return 1
    HERE.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(out_path, HERE / f"{script_sha}.json")
    print(f"prevalidation ok={ok_all} receipt={out_path}")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
