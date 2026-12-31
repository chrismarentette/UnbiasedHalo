#!/usr/bin/env python3
"""Inner phase script for tools/exl3_dense_mlp_fullpath_prereg.py (card bc7a5a)."""
from __future__ import annotations
import argparse, json, os, pathlib, subprocess, sys, time

PLANTED = [
    "STRATA_NEGCTL_EXL3_DENSE_FULLPATH_ALLOW_BAD_GEOM",
    "STRATA_NEGCTL_EXL3_DENSE_FULLPATH_ALLOW_MIXED",
    "STRATA_NEGCTL_EXL3_DENSE_FULLPATH_SKIP_RANGE",
    "STRATA_NEGCTL_EXL3_DENSE_FULLPATH_SKIP_SHORT_BLOB",
    "STRATA_NEGCTL_EXL3_DENSE_FULLPATH_DEQUANT_PER_ROW",
    "STRATA_NEGCTL_EXL3_DENSE_FULLPATH_MLP_FALLBACK",
    "STRATA_NEGCTL_EXL3_DENSE_FULLPATH_SKIP_HOST_VALIDATE",
    "STRATA_NEGCTL_EXL3_DENSE_FULLPATH_ALLOW_HALFSTEP",
]
RUNTIME = [
    "missing_pack", "truncated_pack", "missing_descriptor", "short_blob", "corrupt_descriptor",
    "geometry_mismatch", "mixed_layout", "partial_role", "ambiguous_alias_or_overlap", "bias_unsupported",
    "short_scratch", "short_scheduled_blob", "padded_stride", "missing_hooks", "non128_or_halfstep",
    "malformed_host",
]

def now(): return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
def write_json(p, o):
    pathlib.Path(p).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(p).write_text(json.dumps(o, indent=1, sort_keys=True, allow_nan=False) + "\n")
def run(cmd, log, timeout=900):
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    pathlib.Path(log).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(log).write_text((p.stdout or "") + (p.stderr or ""))
    return p.returncode

def host_parity(a):
    out = pathlib.Path(a.gate_out); out.mkdir(parents=True, exist_ok=True)
    build = pathlib.Path(a.build_dir)
    rawp = out / "host_parity_raw.json"
    rc = run([str(build / "exl3_dense_mlp_fullpath_test"), "--receipt", str(rawp), "--prefill",
              str(pathlib.Path(a.root) / "src/prefill/prefill.cpp")], out / "host_parity.log")
    try: raw = json.loads(rawp.read_text())
    except Exception: raw = {}
    planted = []
    pok = True
    for m in PLANTED:
        b = build / f"neg_{m}"
        if not b.is_file():
            planted.append({"name": m, "rc": None, "ok": False}); pok = False; continue
        r = run([str(b), "--prefill", str(pathlib.Path(a.root) / "src/prefill/prefill.cpp")],
                out / f"neg_{m}.log")
        planted.append({"name": m, "rc": r, "ok": r == 1}); pok = pok and r == 1
    runtime = (raw.get("fail_closed_negctls") or {}).get("runtime", [])
    names = {e.get("name"): e.get("ok") is True for e in runtime if isinstance(e, dict)}
    rok = all(names.get(n) is True for n in RUNTIME) and len(runtime) == len(RUNTIME)
    hp = raw.get("host_parity") or {}
    rec = {"ok": bool(rc == 0 and raw.get("ok") is True and raw.get("failed") == 0 and hp.get("ok") is True and rok and pok),
           "checks": raw.get("checks", 0), "failed": raw.get("failed", None), "rc": rc,
           "host_parity": hp, "non_exl3_bit_identical": raw.get("non_exl3_bit_identical"),
           "fail_closed_negctls": {"ok": bool(rok and pok), "all_rc1": bool(pok),
                                    "runtime": runtime, "planted": planted},
           "utc": now()}
    write_json(out / "host_phase.json", rec)
    print(json.dumps({"phase": "host-parity", "ok": rec["ok"], "rc": rc}))
    return 0 if rec["ok"] else 1

def device_tiny(a):
    out = pathlib.Path(a.gate_out); out.mkdir(parents=True, exist_ok=True)
    work = out / "device_work"; work.mkdir(parents=True, exist_ok=True)
    rawp = out / "device_raw.json"
    rc = run([str(pathlib.Path(a.build_dir) / "exl3_dense_mlp_fullpath_gate"), "--work-dir", str(work),
              "--receipt", str(rawp)], out / "device.log")
    try: raw = json.loads(rawp.read_text())
    except Exception: raw = {}
    ok = (rc == 0 and raw.get("ok") is True and raw.get("failed") == 0 and int(raw.get("checks", 0)) > 0)
    neg_ct = raw.get("negctls", 0)
    neg_ok = raw.get("negctls_ok") is True and isinstance(neg_ct, int) and neg_ct >= 4
    ok = ok and neg_ok
    rec = {"ok": bool(ok), "rc": rc, "raw": raw, "device": {
        "ok": bool(ok), "max_rel": raw.get("max_rel"), "repeat_bitwise": raw.get("repeat_bitwise"),
        "matrices": raw.get("matrices"), "chunks": raw.get("chunks"),
        "dequant_calls": raw.get("dequant_calls"), "gemm_calls": raw.get("gemm_calls"),
        "negctls": neg_ct, "negctls_ok": neg_ok}, "utc": now()}
    write_json(out / "device_phase.json", rec)
    print(json.dumps({"phase": "device-tiny", "ok": ok, "rc": rc}))
    return 0 if ok else 1

def subset(a):
    out = pathlib.Path(a.gate_out); out.mkdir(parents=True, exist_ok=True)
    pack = pathlib.Path(a.pack)
    tool = pathlib.Path(a.root) / "tools/exl3_dense_lfm3_subset.py"
    probe = pathlib.Path(a.build_dir) / "exl3_dense_lfm3_subset_probe"
    if not pack.is_file():
        rec = {"ok": True, "skipped": True,
               "reason": f"real W1 pack absent ({pack}); conditional real-LFM3 subset skipped, NO download performed",
               "utc": now()}
    elif not tool.is_file() or not probe.is_file():
        rec = {"ok": False, "skipped": False, "utc": now(),
               "error": f"pack present ({pack}) but subset tool/probe missing: tool={tool.is_file()} probe={probe.is_file()} (fail-closed, NO download)"}
    else:
        work = out / "subset_work"; work.mkdir(parents=True, exist_ok=True)
        sub_receipt = out / "subset_raw.json"
        rc = run([sys.executable, str(tool), "--phase", "parity", "--pack", str(pack), "--probe",
                  str(probe), "--workdir", str(work),
                  "--gate-out", str(out), "--receipt", str(sub_receipt)], out / "subset.log", 1500)
        try: raw = json.loads(sub_receipt.read_text())
        except Exception: raw = {}
        rows = raw.get("rows") or []
        rec = {"ok": bool(rc == 0 and raw.get("ok") is True and rows), "skipped": False, "rc": rc,
               "max_dequant_rel": raw.get("max_dequant_rel"), "max_gemm_rel": raw.get("max_gemm_rel"),
               "repeat_bitwise": all(r.get("repeat_bitwise") is True for r in rows),
               "matrices": len(rows), "chunks": 1,
               "dequant_calls": sum(int(r.get("dequant_calls", 0)) for r in rows),
               "gemm_calls": sum(int(r.get("gemm_calls", 0)) for r in rows), "utc": now()}
    write_json(out / "subset_phase.json", rec)
    print(json.dumps({"phase": "real-lfm3-subset", "ok": rec["ok"], "skipped": rec.get("skipped")}))
    return 0 if rec["ok"] else 1

def gate(a):
    out = pathlib.Path(a.gate_out); out.mkdir(parents=True, exist_ok=True)
    if not (out / "subset_phase.json").is_file():
        write_json(out / "subset_phase.json", {"ok": True, "skipped": True,
                  "reason": "stage tiny (subset phase omitted; NO download performed)", "utc": now()})
    ok = all((out / f).is_file() for f in ("host_phase.json", "device_phase.json", "subset_phase.json"))
    write_json(out / "gate_pre.json", {"ok": ok, "utc": now()})
    print(json.dumps({"phase": "gate", "ok": ok}))
    return 0 if ok else 1

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["host-parity", "device-tiny", "subset", "gate"], required=True)
    ap.add_argument("--root", default=str(pathlib.Path(__file__).resolve().parent.parent))
    ap.add_argument("--build-dir", default="")
    ap.add_argument("--gate-out", default=".")
    ap.add_argument("--pack", default="/home/ctmar/scratch/unbiased-halo/5d640a-path-a-prep/node2-gate/lfm3_q4.exl3pack")
    a = ap.parse_args()
    if a.phase == "host-parity": return host_parity(a)
    if a.phase == "device-tiny": return device_tiny(a)
    if a.phase == "subset": return subset(a)
    return gate(a)
if __name__ == "__main__":
    sys.exit(main())
