#!/usr/bin/env python3
"""Node3 prevalidation for card 726569 (exl3-w32 Node2 PREREG runner + bench JSON writer).

Admission evidence before a node2 window: syntax/unittest selftest, host parity/negctls, switches/docs checks,
dry-run wrapper plan, prebuilt manifest, a synthetic full-receipt round-trip (emit -> parse -> assert every
required field + complete JSON), falsy-zero checks (max_rel=0.0 passes, >threshold fails, None fails), and
fail-closed negative controls for truncated/short/invalid/missing-field receipts. Emits one full prevalidation
receipt (no truncation) and parses it back before writing. Run on node3 CPU only (no GPU/node2/weights).
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import importlib.util
import json
import os
import pathlib
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
spec = importlib.util.spec_from_file_location("exl3_w32_prereg", HERE / "exl3_wave32_node2_prereg.py")
P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)


def sha256_file(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_full(cmd: list[str], cwd: pathlib.Path | None = None, timeout: int = 180) -> dict:
    r = subprocess.run(cmd, cwd=str(cwd) if cwd else None, capture_output=True, text=True, timeout=timeout)
    return {"cmd": cmd, "rc": r.returncode, "stdout": r.stdout, "stderr": r.stderr}


def required_ok(obj: dict, required, label: str) -> dict:
    d = P.validate_required_fields(obj, required, label)
    return {"ok": d is None, "defect": d}


def synthetic_bench_receipt(tmp: pathlib.Path) -> dict:
    src = ROOT / "tests/kernels/exl3_wave32_bench_json_test.cpp"
    exe = tmp / "bench_json_test"
    cc = run_full(["g++", "-O1", "-std=c++17", "-I", str(ROOT / "tests/hip"), str(src), "-o", str(exe)], timeout=90)
    if cc["rc"] != 0:
        return {"ok": False, "step": "compile", "compile": cc}
    run = run_full([str(exe)], timeout=30)
    if run["rc"] != 0:
        return {"ok": False, "step": "run", "compile": cc, "run": run}
    raw = run["stdout"]
    parse = P.parse_receipt_text(raw, "synthetic 7-rep bench receipt")
    raw_path = tmp / "synthetic_bench.json"
    raw_path.write_text(raw)
    file_parse = P.parse_receipt_file(raw_path, "synthetic 7-rep bench receipt file")
    ev = P.evaluate_bench(parse["obj"])
    req = P.validate_required_fields(parse["obj"], P.BENCH_REQUIRED_FIELDS, "synthetic bench receipt")
    case_req = None
    sample_count = 0
    if parse["obj"].get("cases"):
        case_req = P.validate_required_fields(parse["obj"]["cases"][0], P.BENCH_CASE_REQUIRED_FIELDS,
                                              "synthetic bench gate case")
        sample_count = len(parse["obj"]["cases"][0].get("samples", []))
    ok = (not parse["defect"] and not file_parse["defect"] and parse["obj"] == file_parse["obj"]
          and req is None and case_req is None and sample_count == 7 and ev.get("ok") is True
          and ev.get("status") == "pass" and len(raw) > 512 and raw.rstrip().endswith("}"))
    return {
        "ok": bool(ok), "raw_bytes": len(raw.encode()), "raw_sha256": hashlib.sha256(raw.encode()).hexdigest(),
        "complete_json": bool(raw.rstrip().endswith("}") and not parse["defect"]),
        "required_fields_ok": req is None, "case_required_fields_ok": case_req is None,
        "sample_count": sample_count, "parse": {k: v for k, v in parse.items() if k != "obj"},
        "file_roundtrip_ok": bool(not file_parse["defect"] and parse["obj"] == file_parse["obj"]),
        "evaluate_bench": ev, "receipt": parse["obj"],
    }


def make_gpu_receipt(phase: str, psi=0.0, mem=10.0, **over) -> dict:
    rec = {
        "gate": "exl3-w2", "phase": phase, "command": ["synthetic"], "started_utc": "2026-12-31T00:00:00Z",
        "ended_utc": "2026-12-31T00:00:01Z", "wall_s": 1.0, "exit_code": 0, "samples_n": 3,
        "gpu_busy_pct": {"mean": 1.0, "median": 1.0, "p90": 1.0, "max": 1.0}, "gpu_active_ratio": 0.0,
        "gpu_busy_seconds_est": 0.0, "vram_used_max_mib": None, "gtt_used_max_gib": None,
        "mem_available_min_gib": mem, "psi_mem_avg10_max": psi, "flags": [],
    }
    rec.update(over)
    return rec


def negctl_checks(tmp: pathlib.Path) -> dict:
    out = {}
    raw = synthetic_bench_receipt(tmp)
    if not raw.get("ok"):
        return {"ok": False, "reason": "synthetic receipt unavailable", "synthetic_ok": raw.get("ok")}
    bj = raw["receipt"]
    raw_text = json.dumps(bj, indent=2) + "\n"
    # truncation / short / invalid syntax / missing file
    trunc = raw_text[: max(1, len(raw_text) // 2)]
    p_trunc = P.parse_receipt_text(trunc, "negctl truncated")
    out["truncated"] = {"ok": p_trunc["defect"] and p_trunc["code"] == "invalid-receipt:truncated",
                        "code": p_trunc["code"], "message": p_trunc["message"]}
    p_short = P.parse_receipt_text("", "negctl short")
    out["short"] = {"ok": p_short["defect"] and p_short["code"] == "invalid-receipt:short",
                    "code": p_short["code"], "message": p_short["message"]}
    p_bad = P.parse_receipt_text('{"a": [1,, 2]}', "negctl invalid")
    out["invalid_json"] = {"ok": p_bad["defect"] and p_bad["code"] == "invalid-receipt:json",
                           "code": p_bad["code"], "message": p_bad["message"]}
    p_missing = P.parse_receipt_file(tmp / "does-not-exist.json", "negctl missing")
    out["missing_file"] = {"ok": p_missing["defect"] and p_missing["code"] == "invalid-receipt:missing",
                           "code": p_missing["code"], "message": p_missing["message"]}
    # missing-field / non-numeric / gate-fail bench
    b_miss = json.loads(json.dumps(bj))
    del b_miss["gate_median_ratio"]
    ev_miss = P.evaluate_bench(b_miss)
    out["bench_missing_field"] = {"ok": ev_miss["ok"] is False and ev_miss.get("status") == "receipt-defect"
                                        and ev_miss.get("code") == "invalid-receipt:missing-fields"
                                        and "gate_median_ratio" in ev_miss.get("missing", []),
                                  "eval": ev_miss}
    b_nonnum = json.loads(json.dumps(bj))
    b_nonnum["gate_gbs"] = "not-a-number"
    ev_nn = P.evaluate_bench(b_nonnum)
    out["bench_non_numeric"] = {"ok": ev_nn["ok"] is False and ev_nn.get("status") == "receipt-defect"
                                      and ev_nn.get("code") == "invalid-receipt:non-numeric", "eval": ev_nn}
    b_fail = json.loads(json.dumps(bj))
    b_fail["gate_gbs"] = 10.0
    ev_fail = P.evaluate_bench(b_fail)
    out["bench_gate_fail"] = {"ok": ev_fail["ok"] is False and ev_fail.get("status") == "gate-fail"
                                    and ev_fail.get("defect") is False, "eval": ev_fail}
    # gpu_gate receipt parser: falsy zero PSI passes, None/missing fails as defect, truncation fails loudly
    g_ok = make_gpu_receipt("microbench", psi=0.0, mem=10.0)
    gv_ok = P.validate_gpu_gate_receipt(g_ok)
    out["gpu_gate_zero_psi_pass"] = {"ok": gv_ok["ok"] is True and gv_ok["status"] == "pass", "validation": gv_ok}
    g_bad = make_gpu_receipt("microbench", psi=None, mem=10.0)
    gv_bad = P.validate_gpu_gate_receipt(g_bad)
    out["gpu_gate_none_psi_defect"] = {"ok": gv_bad["ok"] is False and gv_bad["status"] == "receipt-defect"
                                             and gv_bad["code"] == "invalid-receipt:missing-fields",
                                       "validation": gv_bad}
    g_trunc_text = json.dumps(g_ok, indent=2)[:40]
    p_gtrunc = P.parse_receipt_text(g_trunc_text, "negctl gpu_gate truncated")
    out["gpu_gate_truncated"] = {"ok": p_gtrunc["defect"] and p_gtrunc["code"] == "invalid-receipt:truncated",
                                 "code": p_gtrunc["code"]}
    # phase receipt validation: missing fields defect; valid microbench pass; receipt defect propagation
    pv_miss = P.validate_phase_receipt("microbench", {"phase": "microbench", "ok": True})
    out["phase_missing_fields"] = {"ok": pv_miss["ok"] is False and pv_miss["status"] == "receipt-defect"
                                         and pv_miss["code"] == "invalid-receipt:missing-fields",
                                   "validation": pv_miss}
    be_good = P.evaluate_bench(bj)
    phase_good = {"phase": "microbench", "ok": True, "cmd": ["synthetic"], "rc": 0, "bench": bj,
                  "bench_eval": be_good}
    pv_good = P.validate_phase_receipt("microbench", phase_good)
    out["phase_valid_pass"] = {"ok": pv_good["ok"] is True and pv_good["status"] == "pass",
                               "validation": pv_good}
    phase_defect = dict(phase_good)
    phase_defect["bench_eval"] = {"ok": False, "status": "receipt-defect", "defect": True,
                                  "code": "invalid-receipt:truncated", "message": "synthetic truncation"}
    pv_defect = P.validate_phase_receipt("microbench", phase_defect)
    out["phase_receipt_defect"] = {"ok": pv_defect["ok"] is False and pv_defect["status"] == "receipt-defect",
                                   "validation": pv_defect}
    # verdict classification: receipt-defect distinct from gate-fail
    v_def, c_def = P.classify_phase_verdict(gv_bad, pv_good, rc=0, abort_reason=None)
    v_fail, c_fail = P.classify_phase_verdict(gv_ok, pv_good, rc=1, abort_reason=None)
    v_pass, c_pass = P.classify_phase_verdict(gv_ok, pv_good, rc=0, abort_reason=None)
    out["verdict_distinction"] = {
        "ok": (v_def == "receipt-defect" and c_def == "receipt-defect" and
               v_fail == "gate-fail" and c_fail == "gate-fail" and
               v_pass == "pass" and c_pass is None),
        "receipt_defect": [v_def, c_def], "gate_fail": [v_fail, c_fail], "pass": [v_pass, c_pass],
    }
    # bool/invalid max_rel etc in falsy_zero section; here also full-file round-trip of phase receipt
    fp = tmp / "phase_microbench_synthetic.json"
    P.write_json_receipt(fp, phase_good)
    back = P.parse_receipt_file(fp, "synthetic phase receipt file")
    out["phase_file_roundtrip"] = {"ok": not back["defect"] and back["obj"] == phase_good,
                                   "bytes": back.get("bytes"), "defect": back.get("defect")}
    return {"ok": all(v.get("ok") is True for v in out.values()), "checks": out}


def falsy_zero_checks() -> dict:
    thr = 5e-3
    cases = {
        "zero_passes": ({"max_rel": 0.0}, 0.0, True, "pass"),
        "at_threshold_passes": ({"max_rel": thr}, thr, True, "pass"),
        "above_threshold_fails": ({"max_rel": thr + 1e-6}, thr + 1e-6, False, "gate-fail"),
        "none_fails_defect": ({"max_rel": None}, None, False, "receipt-defect"),
        "missing_fails_defect": ({}, None, False, "receipt-defect"),
        "zero_string_passes": ({"max_rel": "0.0"}, 0.0, True, "pass"),
        "non_numeric_defect": ({"max_rel": "bad"}, None, False, "receipt-defect"),
        "bool_defect": ({"max_rel": False}, None, False, "receipt-defect"),
        "negative_defect": ({"max_rel": -1.0}, None, False, "receipt-defect"),
    }
    results = {}
    for name, (rec, _, want_ok, want_status) in cases.items():
        ev = P.validate_max_rel_receipt(rec, thr)
        results[name] = {"ok": ev.get("ok") is want_ok and ev.get("status") == want_status, "eval": ev}
    # also ensure a falsy-zero metric is not replaced by a truthy default anywhere in our validators
    results["zero_psi_pass"] = {
        "ok": P.validate_gpu_gate_receipt(make_gpu_receipt("microbench", psi=0.0, mem=10.0))["ok"] is True,
        "eval": P.validate_gpu_gate_receipt(make_gpu_receipt("microbench", psi=0.0, mem=10.0)),
    }
    return {"ok": all(v["ok"] for v in results.values()), "threshold": thr, "checks": results}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None, help="prevalidation receipt path (default ~/house/receipts/prevalidation/<sha>.json)")
    ap.add_argument("--prebuilt-dir", default=None)
    a = ap.parse_args()
    runner = HERE / "exl3_wave32_node2_prereg.py"
    files = {
        "tools/exl3_wave32_node2_prereg.py": sha256_file(runner),
        "tools/test_exl3_wave32_node2_prereg.py": sha256_file(HERE / "test_exl3_wave32_node2_prereg.py"),
        "tools/exl3_wave32_parity.py": sha256_file(HERE / "exl3_wave32_parity.py"),
        "tests/hip/exl3_wave32_bench.cu": sha256_file(ROOT / "tests/hip/exl3_wave32_bench.cu"),
        "tests/hip/exl3_wave32_bench_json.hpp": sha256_file(ROOT / "tests/hip/exl3_wave32_bench_json.hpp"),
        "tests/kernels/exl3_wave32_bench_json_test.cpp": sha256_file(ROOT / "tests/kernels/exl3_wave32_bench_json_test.cpp"),
    }
    script_sha = files["tools/exl3_wave32_node2_prereg.py"]
    out_path = pathlib.Path(a.out).expanduser() if a.out else \
        (pathlib.Path.home() / "house/receipts/prevalidation" / f"{script_sha}.json")
    checks = {}
    with tempfile.TemporaryDirectory(prefix="exl3_w32_preval-") as td:
        tmp = pathlib.Path(td)
        # 1) selftest / prereg unit tests (includes bench-JSON 7-rep regression)
        st = run_full([sys.executable, "-m", "unittest", "tools/test_exl3_wave32_node2_prereg.py"], ROOT, 240)
        checks["selftest_unit"] = {"ok": st["rc"] == 0, "rc": st["rc"]}
        # 2) host parity full + negctls + parity JSON receipt parse/required-field check
        pj = tmp / "host_parity.json"
        hp = run_full([sys.executable, "tools/exl3_wave32_parity.py", "--json", str(pj)], ROOT, 240)
        pp = P.parse_receipt_file(pj, "host parity JSON receipt")
        pp_req = P.validate_required_fields(pp["obj"], ("ok", "output_rel_tol", "quick", "rows"),
                                           "host parity JSON receipt") if not pp["defect"] else {"defect": True}
        hp_ok = (hp["rc"] == 0 and not pp["defect"] and pp_req is None and pp["obj"].get("ok") is True
                 and isinstance(pp["obj"].get("rows"), list) and len(pp["obj"]["rows"]) > 0
                 and all(r.get("ok") is True for r in pp["obj"]["rows"]))
        checks["host_parity"] = {"ok": bool(hp_ok), "rc": hp["rc"], "receipt_defect": pp.get("defect"),
                                 "receipt_code": pp.get("code"), "rows": len(pp["obj"].get("rows", []))
                                 if pp["obj"] else 0}
        # 3) switches / doc citations
        sw = run_full([sys.executable, "tools/check_switches.py", "."], ROOT, 120)
        checks["check_switches"] = {"ok": sw["rc"] == 0, "rc": sw["rc"]}
        dc = run_full([sys.executable, "tools/check_doc_citations.py", str(ROOT)], ROOT, 120)
        checks["doc_citations"] = {"ok": dc["rc"] == 0, "rc": dc["rc"]}
        # 4) dry-run wrapper plan (full output captured in receipt)
        dry_cmd = [sys.executable, "tools/exl3_wave32_node2_prereg.py", "--dry-run", "--stage", "all",
                   "--work", "/tmp/exl3_w32_prevalidation_dry"]
        if a.prebuilt_dir:
            dry_cmd += ["--prebuilt-dir", a.prebuilt_dir]
        dr = run_full(dry_cmd, ROOT, 120)
        dr_ok = (dr["rc"] == 0 and "node2-run.py" in dr["stdout"] and "gpu_gate.py" in dr["stdout"]
                 and all(ph in dr["stdout"] for ph in ("kernel-build", "parity", "microbench")))
        checks["dry_run"] = {"ok": bool(dr_ok), "rc": dr["rc"]}
        # 5) prebuilt manifest (if provided)
        if a.prebuilt_dir:
            pe = P.evaluate_prebuilt_dir(pathlib.Path(a.prebuilt_dir).resolve())
            checks["prebuilt_manifest"] = {"ok": bool(pe.get("ok")), "checks": pe.get("checks"),
                                            "sha256": pe.get("sha256")}
        # 6) synthetic full-receipt round-trip
        synth = synthetic_bench_receipt(tmp)
        checks["synthetic_roundtrip"] = {"ok": bool(synth.get("ok")),
                                         "raw_bytes": synth.get("raw_bytes"),
                                         "sample_count": synth.get("sample_count"),
                                         "complete_json": synth.get("complete_json"),
                                         "required_fields_ok": synth.get("required_fields_ok")}
        # 7) falsy-zero max_rel + zero PSI checks
        fz = falsy_zero_checks()
        checks["falsy_zero"] = {"ok": bool(fz.get("ok")), "threshold": fz.get("threshold")}
        # 8) fail-closed negative controls incl. truncated/short/invalid/missing-file/missing-field/verdict
        nc = negctl_checks(tmp)
        checks["negctl"] = {"ok": bool(nc.get("ok"))}
        all_ok = all(v.get("ok") is True for v in checks.values())

    receipt = {
        "validator_version": P.VALIDATOR_VERSION,
        "script_sha256": script_sha,
        "script_path": str(runner),
        "files_sha256": files,
        "utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "git_head": subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                                   capture_output=True, text=True).stdout.strip(),
        "ok": bool(all_ok),
        "checks": checks,
        "selftest": {"cmd": st["cmd"], "rc": st["rc"], "stdout": st["stdout"], "stderr": st["stderr"]},
        "host_parity": {"cmd": hp["cmd"], "rc": hp["rc"], "stdout": hp["stdout"], "stderr": hp["stderr"]},
        "switches": {"cmd": sw["cmd"], "rc": sw["rc"], "stdout": sw["stdout"], "stderr": sw["stderr"]},
        "doc_citations": {"cmd": dc["cmd"], "rc": dc["rc"], "stdout": dc["stdout"], "stderr": dc["stderr"]},
        "dry_run": {"cmd": dr["cmd"], "rc": dr["rc"], "stdout": dr["stdout"], "stderr": dr["stderr"]},
        "synthetic_roundtrip": synth,
        "falsy_zero": fz,
        "negctl": nc,
    }
    # Round-trip the prevalidation receipt itself before committing it.
    pre_text = json.dumps(receipt, indent=2, allow_nan=False) + "\n"
    pre_parse = P.parse_receipt_text(pre_text, "prevalidation receipt self-roundtrip")
    req_err = P.validate_required_fields(pre_parse["obj"], P.PREVALIDATION_REQUIRED_FIELDS,
                                         "prevalidation receipt") if not pre_parse["defect"] else {"msg": "parse"}
    receipt["prevalidation_roundtrip"] = {
        "ok": bool(not pre_parse["defect"] and req_err is None and pre_text.rstrip().endswith("}")
                   and pre_parse["obj"].get("ok") is all_ok),
        "raw_bytes": len(pre_text.encode()),
        "complete_json": bool(not pre_parse["defect"] and pre_text.rstrip().endswith("}")),
        "required_fields_ok": req_err is None,
        "roundtrip_parse_defect": pre_parse.get("defect"),
        "roundtrip_code": pre_parse.get("code"),
    }
    if not receipt["prevalidation_roundtrip"]["ok"]:
        receipt["ok"] = False
    # write final receipt via fail-loud writer, then verify path parse
    n = P.write_json_receipt(out_path, receipt)
    back = P.parse_receipt_file(out_path, "prevalidation receipt readback")
    if back["defect"] or back["obj"] != receipt:
        print(f"PREVALIDATION RECEIPT-DEFECT: readback failed for {out_path}: {back.get('message')}",
              file=sys.stderr)
        return 4
    print(f"PREVALIDATION {'OK' if receipt['ok'] else 'FAILED'} receipt={out_path} bytes={n} "
          f"script_sha256={script_sha} checks={ {k: v.get('ok') for k, v in checks.items()} }")
    return 0 if receipt["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
