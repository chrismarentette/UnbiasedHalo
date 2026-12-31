#!/usr/bin/env python3
"""Script-sha-keyed lightweight node3 prevalidation receipt for card 30685a (exl3-lfm3-realprefill-parity).

Lightweight mode (no g++ compile, no GPU, no real weights/downloads): py_compile, unit tests (zero skips),
switches 852 + doc citations gates, frozen PREREG baseline-hash check, synthetic finite LFM3 fixture pack
selection/graph-manifest/dry-run, aggregate gate receipt round-trip + falsy-zero/truncated/missing-field/
threshold/negctl/PSI/admission/structure negctls, and missing/truncated pack fail-closed checks.  Writes
`<scratch>/prevalidation/<tool_sha>.json` + copy under `~/house/receipts/prevalidation/<tool_sha>.json`;
receipt is parsed back before exit.

Honest admission fields: lightweight receipt has compile_mode="lightweight_node3_prevalidation",
admission_ready=false, requires_probe_compile=true; node2 BUILD-slot full_compile prevalidation is required
before gate admission.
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
SCRATCH = pathlib.Path(os.path.expanduser("~/scratch/unbiased-halo/30685a-lfm3-realprefill-parity"))
HERE = pathlib.Path(os.path.expanduser("~/house/receipts/prevalidation"))
TOOL = ROOT / "tools" / "exl3_lfm3_realprefill.py"
TEST = ROOT / "tools" / "test_exl3_lfm3_realprefill.py"
PREREG_DRIVER = ROOT / "tools" / "exl3_lfm3_realprefill_prereg.py"
PHASE = ROOT / "tools" / "exl3_lfm3_realprefill_phase.py"
PROBE = ROOT / "tools" / "exl3_lfm3_realprefill_probe.cpp"
PREREG = ROOT / "docs" / "EXL3_LFM3_REALPREFILL_PARITY_PREREG.md"
VALIDATOR_VERSION = "exl3-lfm3-realprefill-prevalidate-v1"


def sha256_file(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run(cmd, timeout):
    p = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=timeout)
    return p.returncode, p.stdout or "", p.stderr or ""


def good_receipt(A):
    return {
        "ok": True, "gate": A.EXPECTED_GATE,
        "model_config": {"model_type": "lfm3", "n_embd": 128, "q_dim": 128, "kv_dim": 128, "n_ff": 128,
                         "num_hidden_layers": 2},
        "fixed_prompt": {"text": A.FIXED_PROMPT_TEXT, "ids": list(A.FIXED_PROMPT_IDS),
                         "length": len(A.FIXED_PROMPT_IDS), "sha256": "0" * 64},
        "pack_sha256": "0" * 64, "graph_sha256": "0" * 64,
        "prefill": {
            "ok": True, "executed": True, "prompt_len": len(A.FIXED_PROMPT_IDS), "vocab_size": 128000,
            "accept_mode": "token_parity", "token_parity": True,
            "logits_rel": 0.0, "logits_max_abs": 0.0, "logits_rel_tol": 1e-3,
            "finite_exl3": True, "finite_bf16": True, "repeat_bitwise": True,
            "matrices": 13, "dequant_calls": 13, "gemm_calls": 13, "scheduled_rows": 4, "expected_matrices": 13,
            "independent_weight_max_rel": 0.0, "independent_weight_tol": 1e-3, "independent_dump_count": 3,
            "independent_head_logits_rel": 0.0, "independent_head_tol": 1e-2,
            "probe_ok": True, "probe_rc": 0, "probe_checks": 33, "probe_failed": 0,
            "tokens_exl3": [1, 2, 3, 4, 5], "tokens_bf16": [1, 2, 3, 4, 5], "tokens_recomputed_match": True,
            "dump_names": ["a", "b", "c"],
            "probe_negctls": {
                "ok": True,
                "runtime": [{"name": n, "ok": True} for n in A.RUNTIME_NEGCTLS],
                "planted": [{"name": n, "rc": 1, "ok": True} for n in A.PLANTED_NEGCTLS],
            },
        },
        "switches": {"pass": True, "registered": 852, "ceiling": 852},
        "doc_citations": {"pass": True},
        "prevalidation": {"ok": True, "admission_ready": True, "compile_mode": "full_compile",
                          "script_sha256": "0" * 64},
        "gpu_gate_receipt": {"exit_code": 0, "samples_n": 2, "psi_mem_avg10_max": 0.1,
                             "mem_available_min_gib": 50.0},
        "outer_gpu_gate_receipt": f"{A.EXPECTED_GATE}--driver-all.json",
    }


def main() -> int:
    sys.path.insert(0, str(ROOT / "tools"))
    import exl3_lfm3_realprefill as A
    import exl3_pack as X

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
    rc, out, err = run([sys.executable, "-m", "unittest", str(TEST)], 240)
    combined = (out or "") + (err or "")
    add("unittest", rc == 0 and "skipped" not in combined.lower(),
        combined.strip().splitlines()[-1] if combined.strip() else "")
    rc, out, err = run([sys.executable, str(ROOT / "tools/check_switches.py"), "."], 60)
    add("check_switches_852", rc == 0 and "PASS:" in out and "852" in out,
        out.strip().splitlines()[-1] if out.strip() else err[-200:])
    rc, out, err = run([sys.executable, str(ROOT / "tools/check_doc_citations.py"), str(ROOT)], 60)
    add("check_doc_citations", rc == 0, out.strip().splitlines()[-1] if out.strip() else err[-200:])
    base = {rel: (sha256_file(ROOT / rel) if (ROOT / rel).is_file() else None) for rel in A.BASELINE_FILES}
    prereg_map = A.parse_prereg_frozen_hashes(PREREG)
    base_ok, base_errs = A.validate_baseline_hashes(prereg_map, base) if prereg_map else (False, ["PREREG missing/unparsed"])
    add("prereg_baseline_matches", base_ok, "; ".join(base_errs))
    plan = A.dry_run_plan()
    add("dry_run_plan", plan["gate"] == A.EXPECTED_GATE and plan["thresholds"]["logits_rel"] == 1e-3 and
        plan["fixed_prompt"]["ids"] == A.FIXED_PROMPT_IDS and plan["prereg"]["frozen_hashes_ok"] is True)

    tmpdir = pathlib.Path(tempfile.mkdtemp(prefix="lfm3_realprefill_preval_"))
    try:
        pack = A.build_fixture_pack(tmpdir, seed=1234)
        rc, out, err = run([sys.executable, str(TOOL), "--phase", "select", "--pack", str(pack),
                            "--out", str(tmpdir / "sel.json"), "--graph-out", str(tmpdir / "graph.tsv")], 120)
        sel_ok = False
        try:
            sel = json.loads(out)
            gtext = (tmpdir / "graph.tsv").read_text()
            sel_ok = (rc == 0 and sel.get("ok") is True and len(sel.get("pack_sha256", "")) == 64 and
                      sel.get("expected_matrix_count") == 13 and len(sel.get("dump_names", [])) == 3 and
                      "prompt 597 5205 302 3980 355" in gtext and
                      "layer_types conv full_attention" in gtext and
                      sel["graph"]["vocab_size"] == 8192)
        except Exception:
            pass
        add("select_and_graph_manifest", sel_ok, f"rc={rc}")
        rc, out, err = run([sys.executable, str(TOOL), "--phase", "dry-run", "--pack", str(pack)], 60)
        try:
            dr = json.loads(out)
            dry_ok = (rc == 0 and dr.get("selection_probe", {}).get("ok") is True and
                      dr["selection_probe"]["expected_matrix_count"] == 13 and
                      dr["thresholds"]["independent_weight_max_rel"] == 1e-3)
        except Exception:
            dry_ok = False
        add("dry_run_with_fixture_pack", dry_ok, f"rc={rc}")

        # synthetic aggregate receipt round-trip + negctls
        g = good_receipt(A)
        add("receipt_roundtrip_falsy_zero_valid", A.validate_gate_receipt_obj(g)[0])
        lr = copy.deepcopy(g)
        lr["prefill"].update(token_parity=False, accept_mode="logits_rel", logits_rel=1e-3)
        add("logits_rel_boundary_valid", A.validate_gate_receipt_obj(lr)[0])
        mutations = [
            ("threshold_refused", lambda d: d["prefill"].update(token_parity=False, accept_mode="logits_rel", logits_rel=0.002)),
            ("truncated_refused", None),
            ("missing_field_refused", lambda d: d["prefill"].update(logits_rel=None)),
            ("nan_metric_refused", lambda d: d["prefill"].update(logits_rel=float("nan"))),
            ("inf_metric_refused", lambda d: d["prefill"].update(independent_head_logits_rel=float("inf"))),
            ("negative_metric_refused", lambda d: d["prefill"].update(independent_weight_max_rel=-1.0)),
            ("finite_false_refused", lambda d: d["prefill"].update(finite_exl3=False)),
            ("repeat_false_refused", lambda d: d["prefill"].update(repeat_bitwise=False)),
            ("counters_refused", lambda d: d["prefill"].update(dequant_calls=12)),
            ("expected_matrices_refused", lambda d: d["prefill"].update(expected_matrices=12)),
            ("scheduled_zero_refused", lambda d: d["prefill"].update(scheduled_rows=0)),
            ("independent_weight_refused", lambda d: d["prefill"].update(independent_weight_max_rel=0.002)),
            ("independent_head_refused", lambda d: d["prefill"].update(independent_head_logits_rel=0.02)),
            ("runtime_negctl_missing_refused", lambda d: d["prefill"]["probe_negctls"].update(runtime=[])),
            ("runtime_negctl_false_refused", lambda d: d["prefill"]["probe_negctls"]["runtime"][0].update(ok=False)),
            ("planted_negctl_rc0_refused", lambda d: d["prefill"]["probe_negctls"]["planted"][0].update(rc=0)),
            ("planted_negctl_missing_refused", lambda d: d["prefill"]["probe_negctls"].update(planted=[])),
            ("negctl_ok_false_refused", lambda d: d["prefill"]["probe_negctls"].update(ok=False)),
            ("switches_refused", lambda d: d["switches"].update(registered=853)),
            ("doc_citations_refused", lambda d: d["doc_citations"].update({"pass": False})),
            ("prevalidation_admission_refused", lambda d: d["prevalidation"].update(admission_ready=False)),
            ("prevalidation_compile_mode_refused", lambda d: d["prevalidation"].update(compile_mode="lightweight_node3_prevalidation")),
            ("psi_refused", lambda d: d["gpu_gate_receipt"].update(psi_mem_avg10_max=6.0)),
            ("mem_refused", lambda d: d["gpu_gate_receipt"].update(mem_available_min_gib=1.0)),
            ("outer_missing_refused", lambda d: d.pop("outer_gpu_gate_receipt")),
            ("outer_wrong_refused", lambda d: d.update(outer_gpu_gate_receipt="wrong.json")),
            ("fixed_prompt_refused", lambda d: d["fixed_prompt"].update(ids=[1, 2, 3])),
            ("pack_sha_refused", lambda d: d.update(pack_sha256="xyz")),
            ("accept_mode_refused", lambda d: d["prefill"].update(accept_mode="logits_rel")),
            ("negctl_status_bool_refused", lambda d: d["prefill"].update(token_parity="yes")),
        ]
        for name, mut in mutations:
            rp = tmpdir / f"rec_{name}.json"
            if mut is None:
                rp.write_text('{"ok": true, "prefill": [')
            else:
                d = copy.deepcopy(g)
                mut(d)
                rp.write_text(json.dumps(d, allow_nan=True))
            rc, _o, _e = run([sys.executable, str(TOOL), "--phase", "gate", "--receipt", str(rp)], 60)
            add(f"receipt_{name}", rc != 0)
        rp = tmpdir / "rec_good.json"
        rp.write_text(json.dumps(g))
        rc, out, err = run([sys.executable, str(TOOL), "--phase", "gate", "--receipt", str(rp)], 60)
        add("gate_phase_valid_rc0", rc == 0, out.strip()[-160:])
        # pack sha cross-check
        rc, out, err = run([sys.executable, str(TOOL), "--phase", "gate", "--receipt", str(rp),
                            "--pack", str(pack)], 60)
        add("gate_pack_sha_crosscheck_refused", rc != 0)
        # missing/truncated pack fail-closed
        rc, out, err = run([sys.executable, str(TOOL), "--phase", "select", "--pack",
                            str(tmpdir / "missing.exl3pack")], 60)
        add("missing_pack_refused", rc != 0 and "not found" in out)
        trunc = tmpdir / "trunc.exl3pack"
        trunc.write_bytes(pack.read_bytes()[:512])
        rc, out, err = run([sys.executable, str(TOOL), "--phase", "select", "--pack", str(trunc)], 60)
        add("truncated_pack_refused", rc != 0)
        # driver dry-run
        rc, out, err = run([sys.executable, str(PREREG_DRIVER), "--dry-run", "--pack", str(pack)], 60)
        try:
            dp = json.loads(out)
            drv_ok = (rc == 0 and dp.get("gate") == A.EXPECTED_GATE and
                      dp.get("stages") == ["build", "parity", "planted", "gate"] and
                      len(dp.get("commands", {})) == 4)
        except Exception:
            drv_ok = False
        add("driver_dry_run", drv_ok, f"rc={rc}")
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

    script_sha = sha256_file(TOOL)
    rec = {
        "kind": "exl3-lfm3-realprefill-prevalidation",
        "validator_version": VALIDATOR_VERSION,
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "host": os.uname().nodename, "root": str(ROOT),
        "scripts": {
            "tool": {"path": str(TOOL), "sha256": script_sha},
            "test": {"path": str(TEST), "sha256": sha256_file(TEST)},
            "driver": {"path": str(PREREG_DRIVER), "sha256": sha256_file(PREREG_DRIVER)},
            "phase": {"path": str(PHASE), "sha256": sha256_file(PHASE)},
            "probe_cpp": {"path": str(PROBE), "sha256": sha256_file(PROBE)},
            "prereg": {"path": str(PREREG), "sha256": sha256_file(PREREG) if PREREG.is_file() else None},
        },
        "checks": checks,
        "ok": ok_all,
        "compile_mode": "lightweight_node3_prevalidation",
        "admission_ready": False,
        "requires_probe_compile": True,
        "requires_full_compile_for_admission": True,
        "full_gate_requirements": [
            "probe compile rc0 + 4 planted negctl binaries rc1 (node2 BUILD slot)",
            "real W1 lfm3_q4.exl3pack parity phase executed (no skip, no download)",
            "independent numpy dequant + head logits checks in receipt",
            "fresh full_compile admission_ready=true prevalidation receipt bound to driver sha256",
            "cold review before node2 BUILD/GPU admission",
        ],
        "note": "lightweight receipt parsed back below; admission_ready=false until node2 BUILD-slot full_compile receipt",
    }
    out_paths = []
    for d in (SCRATCH / "prevalidation", HERE):
        d.mkdir(parents=True, exist_ok=True)
        p = d / f"{script_sha}.json"
        p.write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n")
        out_paths.append(p)
    parsed = json.loads(pathlib.Path(out_paths[0]).read_text())
    rt_ok = (parsed.get("ok") is True and parsed.get("compile_mode") == "lightweight_node3_prevalidation" and
             parsed.get("admission_ready") is False and parsed.get("scripts", {}).get("tool", {}).get("sha256") == script_sha)
    if not rt_ok:
        ok_all = False
    print(f"PREVALIDATE {'OK' if ok_all else 'FAIL'} checks={len(checks)} failed={sum(1 for c in checks if not c['ok'])} "
          f"receipt={out_paths[0]} rt_ok={rt_ok}")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
