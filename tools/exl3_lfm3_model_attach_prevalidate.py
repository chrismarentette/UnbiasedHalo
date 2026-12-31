#!/usr/bin/env python3
"""Script-sha-keyed lightweight node3 prevalidation receipt for card 1c3dab (lfm3-model-attach).

Lightweight mode (no g++ compile, no GPU, no weights/downloads): py_compile, unit tests (zero skips), switches/docs
gates, frozen PREREG baseline-hash check, dry-run deterministic selection on a synthetic LFM3 canonical fixture,
aggregate gate receipt round-trip + falsy-zero/truncated/missing-field/threshold/negctl/PSI negctls, and
missing/truncated pack fail-closed checks.  Writes `<scratch>/prevalidation/<tool_sha>.json` + copy under
`~/house/receipts/prevalidation/<tool_sha>.json`; receipt is parsed back before exit.

Honest admission fields: lightweight receipt has compile_mode="lightweight_node3_prevalidation",
admission_ready=false; node2 BUILD-slot full_compile prevalidation is required before gate admission.
"""
from __future__ import annotations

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
SCRATCH = pathlib.Path(os.path.expanduser("~/scratch/unbiased-halo/1c3dab-lfm3-model-attach"))
HERE = pathlib.Path(os.path.expanduser("~/house/receipts/prevalidation"))
TOOL = ROOT / "tools" / "exl3_lfm3_model_attach.py"
TEST = ROOT / "tools" / "test_exl3_lfm3_model_attach.py"
PREREG_DRIVER = ROOT / "tools" / "exl3_lfm3_model_attach_prereg.py"
PROBE = ROOT / "tools" / "exl3_lfm3_model_attach_probe.cpp"
PHASE = ROOT / "tools" / "exl3_lfm3_model_attach_phase.py"
PREREG = ROOT / "docs" / "EXL3_LFM3_MODEL_ATTACH_PREREG.md"
VALIDATOR_VERSION = "exl3-lfm3-model-attach-prevalidate-v1"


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
    import exl3_lfm3_model_attach as A  # noqa: E402
    import exl3_pack as X  # noqa: E402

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
    add("unittest", rc == 0 and "skipped" not in combined.lower(),
        combined.strip().splitlines()[-1] if combined.strip() else "")
    rc, out, err = run([sys.executable, str(ROOT / "tools/check_switches.py"), "."], 60)
    add("check_switches_852", rc == 0 and "PASS:" in out and "852" in out,
        out.strip().splitlines()[-1] if out.strip() else err[-200:])
    rc, out, err = run([sys.executable, str(ROOT / "tools/check_doc_citations.py"), str(ROOT)], 60)
    add("check_doc_citations", rc == 0, out.strip().splitlines()[-1] if out.strip() else err[-200:])
    plan = A.dry_run_plan()
    base = {rel: (sha256_file(ROOT / rel) if (ROOT / rel).is_file() else None) for rel in A.BASELINE_FILES}
    prereg_map = A.parse_prereg_frozen_hashes(PREREG)
    base_ok, base_errs = A.validate_baseline_hashes(prereg_map, base)
    add("prereg_baseline_matches", base_ok and plan["baseline_sha256"] == base, "; ".join(base_errs))

    tmpdir = pathlib.Path(tempfile.mkdtemp(prefix="lfm3_attach_preval_"))
    try:
        ckpt = tmpdir / "ckpt"
        X.make_lfm3_fixture(ckpt, seed=1234)
        pack = tmpdir / "lfm3_fixture.exl3pack"
        X.convert_checkpoint(ckpt, pack, config_file=ckpt / "config.json", tokenizer_file=ckpt / "tokenizer.json")
        rc, out, err = run([sys.executable, str(TOOL), "--phase", "dry-run", "--pack", str(pack)], 60)
        try:
            dr = json.loads(out)
            dry_ok = (rc == 0 and dr.get("selection_probe", {}).get("ok") is True and
                      dr.get("thresholds", {}).get("dequant_max_rel") == 1e-3 and
                      dr.get("thresholds", {}).get("gemm_max_rel") == 2e-2 and
                      len(dr.get("selection_probe", {}).get("matrices", [])) >= 3)
        except Exception:
            dry_ok = False
        add("dry_run_selection_probe", dry_ok, "" if dry_ok else (err or out)[-240:])
        rc, out, err = run([sys.executable, str(TOOL), "--phase", "select", "--pack", str(pack),
                            "--out", str(tmpdir / "subset.json")], 120)
        sel_ok = False
        try:
            rec = json.loads(out)
            sel_ok = (rc == 0 and rec.get("ok") is True and len(rec.get("pack_sha256", "")) == 64 and
                      len(rec.get("matrices", [])) >= 3 and rec.get("mlp_layer") is not None and
                      rec.get("attn_layer") is not None and
                      rec.get("bf16_dense_probe", {}).get("bit_identical_reread") is True)
        except Exception:
            pass
        add("select_receipt", sel_ok, f"rc={rc}")

        good = {
            "ok": True, "gate": A.EXPECTED_GATE,
            "model_config": {"model_type": "lfm3", "n_embd": 256, "q_dim": 256, "kv_dim": 128, "n_ff": 768,
                             "num_hidden_layers": 2},
            "host_parity": {"ok": True, "dequant_max_rel": 0.0, "gemm_max_rel": 0.0, "dequant_once": True,
                            "repeat_bitwise": True, "matrices": 3, "chunks": 2, "dequant_calls": 6,
                            "gemm_calls": 6},
            "non_exl3_bit_identical": True,
            "fail_closed_negctls": {
                "ok": True, "all_rc1": True,
                "runtime": [{"name": n, "ok": True} for n in A.RUNTIME_NEGCTLS],
                "planted": [{"name": n, "rc": 1, "ok": True} for n in A.PLANTED_NEGCTLS],
            },
            "real_lfm3_subset": {"ok": True, "skipped": True, "reason": "W1 pack absent; no download"},
            "switches": {"pass": True, "registered": 852, "ceiling": 852},
            "doc_citations": {"pass": True},
            "prevalidation": {"ok": True, "admission_ready": True, "compile_mode": "full_compile",
                              "script_sha256": "0" * 64},
            "gpu_gate_receipt": {"exit_code": 0, "samples_n": 2, "psi_mem_avg10_max": 0.1,
                                 "mem_available_min_gib": 50.0},
            "outer_gpu_gate_receipt": f"{A.EXPECTED_GATE}--driver-all.json",
        }
        ok_good, errs = A.validate_gate_receipt_obj(good)
        add("receipt_roundtrip_falsy_zero_valid", ok_good, "; ".join(errs))
        real_present = json.loads(json.dumps(good))
        real_present["real_lfm3_subset"] = {
            "ok": True, "skipped": False, "max_dequant_rel": 0.0, "max_gemm_rel": 0.0, "max_mlp_rel": 0.0,
            "repeat_bitwise": True, "non_exl3_bit_identical": True, "matrices": 7, "chunks": 1,
            "dequant_calls": 7, "gemm_calls": 7, "scheduled_rows": 7,
            "sequences": [{"layer": 0, "ok": True, "repeat_bitwise": True, "mlp_rel": 0.0, "chunks": 2,
                           "dequant_calls": 6, "gemm_calls": 6}],
        }
        add("real_subset_present_scheduled_valid", A.validate_gate_receipt_obj(real_present)[0])
        for name, mut in (
            ("truncated_receipt_refused", None),
            ("missing_field_refused", lambda d: d["host_parity"].update(dequant_max_rel=None)),
            ("threshold_refused", lambda d: d["host_parity"].update(dequant_max_rel=0.002)),
            ("negctl_refused", lambda d: d["fail_closed_negctls"].update(all_rc1=False)),
            ("psi_refused", lambda d: d["gpu_gate_receipt"].update(psi_mem_avg10_max=6.0)),
            ("admission_refused", lambda d: d["prevalidation"].update(admission_ready=False)),
            ("non_exl3_refused", lambda d: d.update(non_exl3_bit_identical=False)),
            ("outer_missing_refused", lambda d: d.pop("outer_gpu_gate_receipt")),
            ("outer_wrong_refused", lambda d: d.update(outer_gpu_gate_receipt="wrong.json")),
            ("nan_metric_refused", lambda d: d["host_parity"].update(dequant_max_rel=float("nan"))),
            ("negative_metric_refused", lambda d: d["host_parity"].update(dequant_max_rel=-0.001)),
            ("inf_metric_refused", lambda d: d["host_parity"].update(gemm_max_rel=float("inf"))),
            ("negative_psi_refused", lambda d: d["gpu_gate_receipt"].update(psi_mem_avg10_max=-1.0)),
            ("nan_psi_refused", lambda d: d["gpu_gate_receipt"].update(psi_mem_avg10_max=float("nan"))),
        ):
            bad = json.loads(json.dumps(good))
            if mut is None:
                p = tmpdir / "trunc.json"
                p.write_text('{"ok": true, "host_parity": {"dequant_max_rel": 0.0')
                add(name, A.validate_gate_receipt_file(p)[0] is False)
                continue
            mut(bad)
            add(name, A.validate_gate_receipt_obj(bad)[0] is False)
        for name, mut in (
            ("real_scheduled_missing_refused", lambda d: d.pop("scheduled_rows")),
            ("real_scheduled_short_refused", lambda d: d.update(scheduled_rows=6)),
            ("real_nan_metric_refused", lambda d: d.update(max_dequant_rel=float("nan"))),
        ):
            bad = json.loads(json.dumps(real_present))
            mut(bad["real_lfm3_subset"])
            add(name, A.validate_gate_receipt_obj(bad)[0] is False)
        rc, out, err = run([sys.executable, str(TOOL), "--phase", "select", "--pack",
                            str(tmpdir / "missing.exl3pack")], 60)
        add("missing_pack_refused", rc != 0 and "not found" in out)
        trunc = tmpdir / "trunc.exl3pack"
        trunc.write_bytes(pack.read_bytes()[:512])
        rc, out, err = run([sys.executable, str(TOOL), "--phase", "select", "--pack", str(trunc)], 60)
        add("truncated_pack_refused", rc != 0)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

    script_sha = sha256_file(TOOL)
    rec = {
        "kind": "exl3-lfm3-model-attach-prevalidation",
        "validator_version": VALIDATOR_VERSION,
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "host": os.uname().nodename, "root": str(ROOT),
        "scripts": {
            "tool": {"path": str(TOOL), "sha256": script_sha},
            "test": {"path": str(TEST), "sha256": sha256_file(TEST)},
            "probe_cpp": {"path": str(PROBE), "sha256": sha256_file(PROBE)},
            "driver": {"path": str(PREREG_DRIVER), "sha256": sha256_file(PREREG_DRIVER)},
            "phase": {"path": str(PHASE), "sha256": sha256_file(PHASE)},
            "prereg": {"path": str(PREREG), "sha256": sha256_file(PREREG) if PREREG.is_file() else None},
        },
        "checks": checks,
        "ok": ok_all,
        "compile_mode": "lightweight_node3_prevalidation",
        "admission_ready": False,
        "requires_full_compile_for_admission": True,
        "full_gate_requirements": [
            "node2 BUILD-slot full_compile prevalidation receipt (ok=true, admission_ready=true)",
            "host attach test + 4 planted negctls rc1 + probe compile rc0",
            "conditional real W1 lfm3_q4.exl3pack parity rc0 under gpu_gate receipt (NO downloads)",
            "aggregate gate receipt validation + switches 852 + doc citations + gpu_gate PSI/mem",
        ],
        "falsy_zero_checked": True,
        "no_silent_skips": True,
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
