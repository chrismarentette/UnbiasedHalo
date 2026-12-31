#!/usr/bin/env python3
"""Script-sha-keyed prevalidation receipt generator for card exl3-dense-lfm3-subset.

Lightweight node3 mode (no g++ compile, no GPU, no weights/downloads): py_compile, unit tests (must run with zero
skips; test builds its own canonical LFM3 fixture), switches/docs gates, dry-run deterministic selection, synthetic
full-receipt gate round-trip + falsy-zero/truncated/missing-field/threshold/negctl/gpu_gate negctls and fail-closed
missing/truncated pack checks.  Writes `<scratch>/prevalidation/<subset_script_sha>.json` and copies to
`~/house/receipts/prevalidation/<sha>.json`; receipt is parsed back before exit.

Honest admission fields: this lightweight receipt has `compile_mode="lightweight_node3_prevalidation"`,
`admission_ready=false`, `requires_probe_compile=true`; real node2 gate admission requires a node2 BUILD-slot
receipt that additionally records probe compile rc0 and real W1 pack select/parity.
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
SCRATCH = pathlib.Path(os.path.expanduser("~/scratch/unbiased-halo/exl3-dense-lfm3-subset"))
HERE = pathlib.Path(os.path.expanduser("~/house/receipts/prevalidation"))
SUBSET = ROOT / "tools" / "exl3_dense_lfm3_subset.py"
TEST = ROOT / "tools" / "test_exl3_dense_lfm3_subset.py"
PROBE = ROOT / "tools" / "exl3_dense_lfm3_subset_probe.cpp"
VALIDATOR_VERSION = "exl3-dense-lfm3-subset-prevalidate-v1"
SYNTH_PACK = "/home/ctmar/archive/dead/20261231-reap/scratch/5d640a-path-a-prep/gate-synth/lfm3.exl3pack"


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
    import exl3_dense_lfm3_subset as S  # noqa: E402
    import exl3_pack as X  # noqa: E402

    checks = []
    ok_all = True

    def add(name, ok, detail=""):
        nonlocal ok_all
        checks.append({"name": name, "ok": bool(ok), "detail": detail})
        if not ok:
            ok_all = False
        print(f"{'PASS' if ok else 'FAIL'} {name} {detail}")

    rc, out, err = run([sys.executable, "-m", "py_compile", str(SUBSET), str(TEST)], 60)
    add("py_compile", rc == 0, (err or out).strip()[-200:] if rc else "")
    rc, out, err = run([sys.executable, "-m", "unittest", str(TEST)], 180)
    combined = (out or "") + (err or "")
    skipped = "skipped" in combined.lower()
    add("unittest", rc == 0 and not skipped, combined.strip().splitlines()[-1] if combined.strip() else "")
    rc, out, err = run([sys.executable, str(ROOT / "tools/check_switches.py"), "."], 60)
    add("check_switches", rc == 0 and "PASS:" in out, out.strip().splitlines()[-1] if out.strip() else err[-200:])
    rc, out, err = run([sys.executable, str(ROOT / "tools/check_doc_citations.py"), str(ROOT)], 60)
    add("check_doc_citations", rc == 0, out.strip().splitlines()[-1] if out.strip() else err[-200:])

    # Use archived synthetic pack if present, else build one in temp (never skip).
    tmpdir = pathlib.Path(tempfile.mkdtemp(prefix="lfm3_subset_preval_"))
    try:
        pack = pathlib.Path(SYNTH_PACK)
        if not pack.is_file():
            ckpt = tmpdir / "ckpt"
            X.make_lfm3_fixture(ckpt, seed=1234)
            pack = tmpdir / "lfm3_fixture.exl3pack"
            X.convert_checkpoint(ckpt, pack, config_file=ckpt / "config.json",
                                 tokenizer_file=ckpt / "tokenizer.json")
        rc, out, err = run([sys.executable, str(SUBSET), "--phase", "dry-run", "--pack", str(pack)], 60)
        try:
            plan = json.loads(out)
            dry_ok = (rc == 0 and plan.get("selection_probe", {}).get("ok") is True and
                      plan.get("thresholds", {}).get("dequant_rel") == 1e-3 and
                      plan.get("thresholds", {}).get("gemm_rel") == 2e-2)
        except Exception:
            dry_ok = False
        add("dry_run_selection_probe", dry_ok, "" if dry_ok else (err or out)[-200:])
        rc, out, err = run([sys.executable, str(SUBSET), "--phase", "select", "--pack", str(pack),
                            "--out", str(tmpdir / "subset.json")], 120)
        sel_ok = False
        try:
            rec = json.loads(out)
            sel_ok = (rc == 0 and rec.get("ok") is True and len(rec.get("pack_sha256", "")) == 64 and
                      len(rec.get("matrices", [])) >= 1 and rec.get("bf16_dense_probe", {}).get("bit_identical_reread") is True)
        except Exception:
            pass
        add("select_receipt", sel_ok, f"rc={rc}")

        # Synthetic full-receipt round-trip + gate validation + falsy-zero + negctls.
        gate_dir = tmpdir / "gate"
        gate_dir.mkdir()
        good = {
            "ok": True, "gate": "exl3-dense-lfm3-subset", "selected_n": 1,
            "max_dequant_rel": 0.0, "max_gemm_rel": 0.0,
            "pack_sha256": sha256_file(pack),
            "bf16_dense_probe": {"name": "model.layers.0.self_attn.gate_proj.weight", "blob_bytes": 1024,
                                 "bit_identical_reread": True, "sha256": "0" * 64},
            "expert_layouts_present": 0, "expert_set": [],
            "probe": {"ok": True, "failed": 0, "negctls": {"ok": True}},
            "rows": [{"ok": True, "dequant_rel": 0.0, "gemm_rel": 0.0, "repeat_bitwise": True,
                      "dequant_calls": 1, "gemm_calls": 1}],
        }
        rp = gate_dir / "exl3_dense_lfm3_subset_receipt.json"
        rp.write_text(json.dumps(good, allow_nan=False))
        gg = gate_dir / "exl3-dense-lfm3-subset--parity.json"
        gg.write_text(json.dumps({"exit_code": 0, "samples_n": 2, "psi_mem_avg10_max": 0.1,
                                  "mem_available_min_gib": 50.0}))
        rc, out, err = run([sys.executable, str(SUBSET), "--phase", "gate", "--receipt", str(rp),
                            "--pack", str(pack)], 60)
        add("receipt_roundtrip_falsy_zero_valid", rc == 0, out.strip()[-160:])
        rp.write_text('{"ok": true, "rows": [')
        rc, _o, _e = run([sys.executable, str(SUBSET), "--phase", "gate", "--receipt", str(rp)], 60)
        add("receipt_truncated_refused", rc != 0)
        bad = json.loads(json.dumps(good))
        bad["rows"][0]["dequant_rel"] = None
        rp.write_text(json.dumps(bad))
        rc, _o, _e = run([sys.executable, str(SUBSET), "--phase", "gate", "--receipt", str(rp)], 60)
        add("receipt_missing_field_refused", rc != 0)
        bad = json.loads(json.dumps(good))
        bad["max_dequant_rel"] = 0.002
        rp.write_text(json.dumps(bad))
        rc, _o, _e = run([sys.executable, str(SUBSET), "--phase", "gate", "--receipt", str(rp)], 60)
        add("receipt_threshold_refused", rc != 0)
        bad = json.loads(json.dumps(good))
        bad["probe"]["negctls"]["ok"] = False
        rp.write_text(json.dumps(bad))
        rc, _o, _e = run([sys.executable, str(SUBSET), "--phase", "gate", "--receipt", str(rp)], 60)
        add("receipt_negctl_refused", rc != 0)
        rp.write_text(json.dumps(good))
        gg.write_text(json.dumps({"exit_code": 0, "samples_n": 2, "psi_mem_avg10_max": 6.0,
                                  "mem_available_min_gib": 50.0}))
        rc, _o, _e = run([sys.executable, str(SUBSET), "--phase", "gate", "--receipt", str(rp)], 60)
        add("receipt_gpu_gate_psi_refused", rc != 0)

        # Missing/truncated pack fail-closed.
        rc, out, err = run([sys.executable, str(SUBSET), "--phase", "select", "--pack",
                            str(tmpdir / "missing.exl3pack")], 60)
        add("missing_pack_refused", rc != 0 and "not found" in out)
        trunc = tmpdir / "trunc.exl3pack"
        trunc.write_bytes(pack.read_bytes()[:512])
        rc, out, err = run([sys.executable, str(SUBSET), "--phase", "select", "--pack", str(trunc)], 60)
        add("truncated_pack_refused", rc != 0)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

    script_sha = sha256_file(SUBSET)
    rec = {
        "kind": "exl3-dense-lfm3-subset-prevalidation",
        "validator_version": VALIDATOR_VERSION,
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "host": os.uname().nodename, "root": str(ROOT),
        "scripts": {
            "subset": {"path": str(SUBSET), "sha256": script_sha},
            "test": {"path": str(TEST), "sha256": sha256_file(TEST)},
            "probe_cpp": {"path": str(PROBE), "sha256": sha256_file(PROBE)},
        },
        "checks": checks,
        "ok": ok_all,
        "compile_mode": "lightweight_node3_prevalidation",
        "admission_ready": False,
        "requires_probe_compile": True,
        "requires_full_compile_for_admission": True,
        "full_gate_requirements": [
            "probe compile rc0 (node2 BUILD slot)",
            "real W1 lfm3_q4.exl3pack select/parity rc0 under gpu_gate receipt",
            "gate rc0 with pack sha/bf16 probe/rows/expert checks",
        ],
        "falsy_zero_checked": True,
        "synthetic_roundtrip": True,
        "no_silent_skips": True,
    }
    out_path = SCRATCH / "prevalidation" / f"{script_sha}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(rec, indent=1, sort_keys=True, allow_nan=False) + "\n")
    back = json.loads(out_path.read_text())
    if back.get("ok") is not ok_all or back["scripts"]["subset"]["sha256"] != script_sha or \
            back.get("admission_ready") is not False:
        print("FAIL prevalidation receipt readback", file=sys.stderr)
        return 1
    HERE.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(out_path, HERE / f"{script_sha}.json")
    print(f"prevalidation ok={ok_all} admission_ready=false receipt={out_path}")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
