#!/usr/bin/env python3
"""Script-sha-keyed lightweight node3 prevalidation receipt for card c61cf3 (exl3-qfn-synthetic-fullpath).

Lightweight mode (no g++ compile, no GPU, no real weights/downloads): py_compile, unit tests (zero skips),
switches 852 + doc citations gates, frozen PREREG baseline-hash check, deterministic synthetic QFN fixture packing
probe (two builds identical sha + QFN structural validator + deterministic fixed subset selection), dry-run plan,
synthetic aggregate gate receipt round-trip + falsy-zero/truncated/missing-field/threshold/negctl/PSI/admission/
schema negctls, missing/truncated pack fail-closed checks, and driver dry-run.  Writes
`<scratch>/prevalidation/<tool_sha>.json` + copy under `~/house/receipts/prevalidation/<tool_sha>.json`; receipt is
parsed back before exit.

Honest admission fields: lightweight receipt has compile_mode="lightweight_node3_prevalidation",
admission_ready=false, requires_probe_compile=true; node2 BUILD-slot full_compile prevalidation is required before
gate admission (tools/exl3_qfn_fullpath_prereg.py --prevalidate on node2).  No perf claim is made by this card.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
SCRATCH = pathlib.Path(os.path.expanduser("~/scratch/unbiased-halo/c61cf3-qfn-synthetic-fullpath"))
HERE = pathlib.Path(os.path.expanduser("~/house/receipts/prevalidation"))
TOOL = ROOT / "tools" / "exl3_qfn_fullpath.py"
TEST = ROOT / "tools" / "test_exl3_qfn_fullpath.py"
PREREG_DRIVER = ROOT / "tools" / "exl3_qfn_fullpath_prereg.py"
PHASE = ROOT / "tools" / "exl3_qfn_fullpath_phase.py"
PROBE = ROOT / "tools" / "exl3_qfn_fullpath_probe.cpp"
PREREG = ROOT / "docs" / "EXL3_QFN_FULLPATH_PARITY_PREREG.md"
VALIDATOR_VERSION = "exl3-qfn-fullpath-prevalidate-v1"


def sha256_file(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run(cmd, timeout):
    p = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=timeout)
    return p.returncode, p.stdout or "", p.stderr or ""


def main() -> int:
    sys.path.insert(0, str(ROOT / "tools"))
    import exl3_qfn_fullpath as A  # noqa: E402
    import test_exl3_qfn_fullpath as T  # noqa: E402

    checks = []
    ok_all = True

    def add(name, ok, detail=""):
        nonlocal ok_all
        checks.append({"name": name, "ok": bool(ok), "detail": detail})
        if not ok:
            ok_all = False
        print(f"{'PASS' if ok else 'FAIL'} {name} {detail}")

    rc, out, err = run([sys.executable, "-m", "py_compile", str(TOOL), str(TEST), str(PREREG_DRIVER),
                        str(PHASE), str(pathlib.Path(__file__).resolve())], 60)
    add("py_compile", rc == 0, (err or out).strip()[-200:] if rc else "")
    rc, out, err = run([sys.executable, "-m", "unittest", str(TEST)], 180)
    combined = (out or "") + (err or "")
    add("unittest_no_skips", rc == 0 and "skipped" not in combined.lower(),
        combined.strip().splitlines()[-1] if combined.strip() else "")
    rc, out, err = run([sys.executable, str(ROOT / "tools/check_switches.py"), "."], 60)
    add("check_switches_852", rc == 0 and "PASS:" in out and "852" in out,
        out.strip().splitlines()[-1] if out.strip() else err[-200:])
    rc, out, err = run([sys.executable, str(ROOT / "tools/check_doc_citations.py"), str(ROOT)], 60)
    add("check_doc_citations", rc == 0, out.strip().splitlines()[-1] if out.strip() else err[-200:])

    pm = A.parse_prereg_frozen_hashes(PREREG)
    actual = {rel: (sha256_file(ROOT / rel) if (ROOT / rel).is_file() else None)
              for rel in A.BASELINE_FILES}
    base_ok, base_errs = A.validate_baseline_hashes(pm, actual) if pm else (False, ["PREREG missing/unparsed"])
    add("prereg_baseline_matches", base_ok, "; ".join(base_errs))
    plan = A.dry_run_plan()
    add("dry_run_plan", plan["gate"] == A.EXPECTED_GATE and
        plan["thresholds"]["dequant_max_rel"] == 1e-3 and
        plan["thresholds"]["gemm_max_rel"] == 2e-2 and
        plan["thresholds"]["expected_matrices"] == 10 and
        plan["prereg"]["frozen_hashes_ok"] is True)

    tmpdir = pathlib.Path(tempfile.mkdtemp(prefix="qfn_fullpath_preval_"))
    try:
        p1 = tmpdir / "a.exl3pack"
        p2 = tmpdir / "b.exl3pack"
        i1 = A.make_qfn_fullpath_fixture(p1)
        i2 = A.make_qfn_fullpath_fixture(p2)
        qsum = A.Q.validate_qfn_pack(p1)
        sub = A.select_subset(p1)
        sub2 = A.select_subset(p1)
        fixture_ok = (i1["sha256"] == i2["sha256"] and p1.read_bytes() == p2.read_bytes() and
                      qsum["family"] == "qwen4exp" and qsum["num_hidden_layers"] == 2 and
                      sub["matrices"] == sub2["matrices"] and sub["selected_n"] == 10 and
                      sub["selected_layers"] == [0, 1] and
                      [m["name"] for m in sub["matrices"]] == [n for _, _, n in A.FIXED_SUBSET] and
                      i1["sha256"] == sub["pack_sha256"])
        add("fixture_packing_probe_deterministic", fixture_ok, f"sha={i1['sha256'][:16]}")
        add("fixture_qfn_structural_and_subset_fixed", qsum["family"] == "qwen4exp" and sub["selected_n"] == 10)

        rc, out, err = run([sys.executable, str(TOOL), "--phase", "select", "--pack", str(p1),
                            "--out", str(tmpdir / "subset.json")], 60)
        try:
            sr = json.loads(out)
            sel_ok = (rc == 0 and sr.get("ok") is True and sr.get("selected_n") == 10 and
                      len(sr.get("pack_sha256", "")) == 64)
        except Exception:
            sel_ok = False
        add("select_phase_receipt", sel_ok, f"rc={rc}")

        # synthetic aggregate gate receipt round-trip + falsy-zero + mutations
        g = T.good_receipt()
        g["fixture"]["sha256"] = i1["sha256"]
        g["pack_sha256"] = i1["sha256"]
        vok, verr = A.validate_gate_receipt_obj(g, check_prereg=True)
        add("receipt_roundtrip_falsy_zero_valid", vok, verr)
        g2 = copy.deepcopy(g)
        g2["host_parity"]["dequant_max_rel"] = 1e-3
        g2["host_parity"]["gemm_max_rel"] = 2e-2
        g2["rows"][0]["dequant_rel"] = 1e-3
        g2["rows"][0]["gemm_rel"] = 2e-2
        add("receipt_threshold_boundary_valid", A.validate_gate_receipt_obj(g2, check_prereg=True)[0])
        mutations = [
            ("dequant_threshold", lambda d: d["host_parity"].update(dequant_max_rel=0.0011)),
            ("gemm_threshold", lambda d: d["host_parity"].update(gemm_max_rel=0.0201)),
            ("row_dequant", lambda d: d["rows"][0].update(dequant_rel=0.0011)),
            ("row_gemm", lambda d: d["rows"][0].update(gemm_rel=0.0201)),
            ("missing_field", lambda d: d["host_parity"].update(dequant_max_rel=None)),
            ("nan_metric", lambda d: d["host_parity"].update(dequant_max_rel=float("nan"))),
            ("inf_metric", lambda d: d["host_parity"].update(gemm_max_rel=float("inf"))),
            ("negative_metric", lambda d: d["host_parity"].update(dequant_max_rel=-0.1)),
            ("dequant_calls", lambda d: d["host_parity"].update(dequant_calls=9)),
            ("gemm_calls", lambda d: d["host_parity"].update(gemm_calls=9)),
            ("repeat_false", lambda d: d["host_parity"].update(repeat_bitwise=False)),
            ("scheduled_false", lambda d: d["host_parity"].update(scheduled_used=False)),
            ("row_count", lambda d: d["rows"].pop()),
            ("runtime_negctl_missing", lambda d: d["probe"]["negctls"].update(runtime=[])),
            ("runtime_negctl_false", lambda d: d["probe"]["negctls"]["runtime"][0].update(ok=False)),
            ("planted_negctl_rc0", lambda d: d["probe"]["negctls"]["planted"][0].update(rc=0)),
            ("planted_negctl_missing", lambda d: d["probe"]["negctls"].update(planted=[])),
            ("negctl_ok_false", lambda d: d["probe"]["negctls"].update(ok=False)),
            ("switches_refused", lambda d: d["switches"].update(registered=853)),
            ("doc_citations_refused", lambda d: d["doc_citations"].update({"pass": False})),
            ("prevalidation_admission_refused", lambda d: d["prevalidation"].update(admission_ready=False)),
            ("prevalidation_compile_mode_refused",
             lambda d: d["prevalidation"].update(compile_mode="lightweight_node3_prevalidation")),
            ("prevalidation_script_sha_refused", lambda d: d["prevalidation"].update(script_sha256="a" * 64)),
            ("psi_refused", lambda d: d["gpu_gate_receipt"].update(psi_mem_avg10_max=6.0)),
            ("mem_refused", lambda d: d["gpu_gate_receipt"].update(mem_available_min_gib=1.0)),
            ("fixture_deterministic_refused", lambda d: d["fixture"].update(deterministic=False)),
            ("fixture_family_refused", lambda d: d["fixture"].update(family="lfm3")),
            ("model_type_refused", lambda d: d["model_config"].update(model_type="llama")),
            ("outer_missing_refused", lambda d: d.pop("outer_gpu_gate_receipt")),
            ("outer_wrong_refused", lambda d: d.update(outer_gpu_gate_receipt="wrong.json")),
            ("pack_sha_refused", lambda d: d.update(pack_sha256="xyz")),
        ]
        for name, mut in mutations:
            d = copy.deepcopy(g)
            mut(d)
            ok, _ = A.validate_gate_receipt_obj(d, check_prereg=True)
            add(f"receipt_{name}", not ok)
        rp = tmpdir / "rec_good.json"
        rp.write_text(json.dumps(g))
        rc, out, err = run([sys.executable, str(TOOL), "--phase", "gate", "--receipt", str(rp)], 60)
        add("gate_phase_valid_rc0", rc == 0, out.strip()[-160:])
        rp_trunc = tmpdir / "rec_trunc.json"
        rp_trunc.write_text('{"ok": true, "rows": [')
        rc, _o, _e = run([sys.executable, str(TOOL), "--phase", "gate", "--receipt", str(rp_trunc)], 60)
        add("receipt_truncated_refused", rc != 0)

        # missing/truncated pack fail-closed
        rc, out, err = run([sys.executable, str(TOOL), "--phase", "select", "--pack",
                            str(tmpdir / "missing.exl3pack")], 60)
        add("missing_pack_refused", rc != 0 and "not found" in out)
        trunc = tmpdir / "trunc.exl3pack"
        trunc.write_bytes(p1.read_bytes()[:512])
        rc, out, err = run([sys.executable, str(TOOL), "--phase", "select", "--pack", str(trunc)], 60)
        add("truncated_pack_refused", rc != 0)

        # driver dry-run (node3-safe; no compile/GPU)
        rc, out, err = run([sys.executable, str(PREREG_DRIVER), "--dry-run"], 60)
        try:
            dp = json.loads(out)
            drv_ok = (rc == 0 and dp.get("gate") == A.EXPECTED_GATE and
                      dp.get("stages") == ["fixture", "build", "parity", "planted", "gate"] and
                      len(dp.get("commands", {})) == 5 and dp.get("no_real_weights") is True and
                      dp.get("pass_class") == "FUNCTIONAL")
        except Exception:
            drv_ok = False
        add("driver_dry_run", drv_ok, f"rc={rc}")
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

    script_sha = sha256_file(TOOL)
    rec = {
        "kind": "exl3-qfn-fullpath-prevalidation",
        "validator_version": VALIDATOR_VERSION,
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "host": os.uname().nodename, "root": str(ROOT),
        "scripts": {
            "tool": {"path": str(TOOL), "sha256": script_sha},
            "test": {"path": str(TEST), "sha256": sha256_file(TEST)},
            "driver": {"path": str(PREREG_DRIVER), "sha256": sha256_file(PREREG_DRIVER)},
            "phase": {"path": str(PHASE), "sha256": sha256_file(PHASE)},
            "probe_cpp": {"path": str(PROBE), "sha256": sha256_file(PROBE)},
            "prevalidate": {"path": str(pathlib.Path(__file__).resolve()),
                            "sha256": sha256_file(pathlib.Path(__file__).resolve())},
            "prereg": {"path": str(PREREG), "sha256": sha256_file(PREREG) if PREREG.is_file() else None},
        },
        "checks": checks,
        "ok": ok_all,
        "compile_mode": "lightweight_node3_prevalidation",
        "admission_ready": False,
        "requires_probe_compile": True,
        "requires_full_compile_for_admission": True,
        "full_gate_requirements": [
            "node2 BUILD-slot full_compile prevalidation (tools/exl3_qfn_fullpath_prereg.py --prevalidate)",
            "one-command node2 gate run: tools/exl3_qfn_fullpath_prereg.py --window-ack <GO-id> --stage all",
            "probe + 8 planted negctl binaries compile rc0; parity dequant<=1e-3 / GEMM<=2e-2 / "
            "dequant-once / repeat bitwise; planted rc1; aggregate receipt gate PASS",
            "cold review before any node2 gate admission; no perf claim (FUNCTIONAL host-only synthetic pass)",
        ],
        "falsy_zero_checked": True,
        "synthetic_roundtrip": True,
        "no_silent_skips": True,
        "no_real_weights": True,
        "no_downloads": True,
    }
    out_path = SCRATCH / "prevalidation" / f"{script_sha}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(rec, indent=1, sort_keys=True, allow_nan=False) + "\n")
    back = json.loads(out_path.read_text())
    if back.get("ok") is not ok_all or back["scripts"]["tool"]["sha256"] != script_sha or \
            back.get("admission_ready") is not False:
        print("FAIL prevalidation receipt readback", file=sys.stderr)
        return 1
    HERE.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(out_path, HERE / f"{script_sha}.json")
    print(f"prevalidation ok={ok_all} admission_ready=false receipt={out_path}")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
