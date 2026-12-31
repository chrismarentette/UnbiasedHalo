#!/usr/bin/env python3
"""Inner phase script for tools/exl3_lfm3_model_attach_prereg.py (card 1c3dab)."""
from __future__ import annotations
import argparse, json, os, pathlib, subprocess, sys, time

PLANTED = [
    "STRATA_NEGCTL_EXL3_LFM3_ATTACH_ALLOW_NON_LFM3",
    "STRATA_NEGCTL_EXL3_LFM3_ATTACH_SKIP_LAYER_TYPES",
    "STRATA_NEGCTL_EXL3_LFM3_ATTACH_SKIP_SCHEDULED",
    "STRATA_NEGCTL_EXL3_LFM3_ATTACH_SKIP_EXPERT_HOST",
]
RUNTIME = [
    "missing_pack", "truncated_pack", "malformed_config_json", "non_lfm3_config",
    "missing_config_key", "layer_types_invalid", "invalid_geometry_non128", "missing_tokenizer",
    "mixed_layout", "bad_expert_layout", "short_scheduled_blob", "missing_descriptor",
]


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def write_json(p, o):
    pathlib.Path(p).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(p).write_text(json.dumps(o, indent=1, sort_keys=True, allow_nan=False) + "\n")


def run(cmd, log, timeout=900):
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    pathlib.Path(log).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(log).write_text((p.stdout or "") + (p.stderr or ""))
    return p.returncode


def host_parity(a):
    out = pathlib.Path(a.gate_out)
    out.mkdir(parents=True, exist_ok=True)
    build = pathlib.Path(a.build_dir)
    rawp = out / "host_parity_raw.json"
    prefill = str(pathlib.Path(a.root) / "src/prefill/prefill.cpp")
    rc = run([str(build / "exl3_lfm3_model_attach_test"), "--receipt", str(rawp), "--prefill", prefill],
             out / "host_parity.log")
    try:
        raw = json.loads(rawp.read_text())
    except Exception:
        raw = {}
    planted = []
    pok = True
    for m in PLANTED:
        b = build / f"neg_{m}"
        if not b.is_file():
            planted.append({"name": m, "rc": None, "ok": False})
            pok = False
            continue
        r = run([str(b), "--prefill", prefill], out / f"neg_{m}.log")
        planted.append({"name": m, "rc": r, "ok": r == 1})
        pok = pok and r == 1
    runtime = (raw.get("fail_closed_negctls") or {}).get("runtime", [])
    rnames = [e.get("name") for e in runtime if isinstance(e, dict)]
    rok = (len(runtime) == len(RUNTIME) and set(rnames) == set(RUNTIME) and
           all(isinstance(e, dict) and e.get("ok") is True for e in runtime))
    hp = raw.get("host_parity") or {}
    ok = bool(rc == 0 and raw.get("ok") is True and raw.get("failed") == 0 and hp.get("ok") is True and rok and pok)
    rec = {
        "ok": ok, "checks": raw.get("checks", 0), "failed": raw.get("failed"), "rc": rc,
        "host_parity": hp,
        "model_config": raw.get("model_config"),
        "non_exl3_bit_identical": raw.get("non_exl3_bit_identical"),
        "fail_closed_negctls": {
            "ok": bool(rok and pok), "all_rc1": bool(pok),
            "runtime": runtime, "planted": planted,
        },
        "utc": now(),
    }
    write_json(out / "host_phase.json", rec)
    print(json.dumps({"phase": "host-parity", "ok": ok, "rc": rc}))
    return 0 if ok else 1


def subset(a):
    out = pathlib.Path(a.gate_out)
    out.mkdir(parents=True, exist_ok=True)
    pack = pathlib.Path(a.pack)
    tool = pathlib.Path(a.root) / "tools/exl3_lfm3_model_attach.py"
    probe = pathlib.Path(a.build_dir) / "exl3_lfm3_model_attach_probe"
    if not pack.is_file():
        rec = {"ok": True, "skipped": True,
               "reason": f"real W1 pack absent ({pack}); conditional real-LFM3 attach parity skipped, NO download performed",
               "utc": now()}
    elif not tool.is_file() or not probe.is_file():
        rec = {"ok": False, "skipped": False, "utc": now(),
               "error": f"pack present ({pack}) but attach tool/probe missing: tool={tool.is_file()} probe={probe.is_file()} (fail-closed, NO download)"}
    else:
        work = out / "subset_work"
        work.mkdir(parents=True, exist_ok=True)
        sub_receipt = out / "subset_raw.json"
        rc = run([sys.executable, str(tool), "--phase", "parity", "--pack", str(pack), "--probe", str(probe),
                  "--workdir", str(work), "--gate-out", str(out), "--receipt", str(sub_receipt)],
                 out / "subset.log", 1500)
        try:
            raw = json.loads(sub_receipt.read_text())
        except Exception:
            raw = {}
        try:
            prec = json.loads((out / "exl3_lfm3_model_attach_probe.json").read_text())
        except Exception:
            prec = {}
        rows = raw.get("rows") or []
        seqs = raw.get("sequences") or []
        probe_negs = ((prec.get("negctls") or {}).get("cases") or [])
        rec = {
            "ok": bool(rc == 0 and raw.get("ok") is True and rows and seqs and
                       raw.get("non_exl3_bit_identical") is True),
            "skipped": False, "rc": rc,
            "max_dequant_rel": raw.get("max_dequant_rel"), "max_gemm_rel": raw.get("max_gemm_rel"),
            "max_mlp_rel": raw.get("max_mlp_rel"),
            "repeat_bitwise": raw.get("repeat_bitwise") is True,
            "non_exl3_bit_identical": raw.get("non_exl3_bit_identical"),
            "matrices": len(rows), "chunks": 1,
            "dequant_calls": sum(int(r.get("dequant_calls", 0)) for r in rows),
            "gemm_calls": sum(int(r.get("gemm_calls", 0)) for r in rows),
            "sequences": seqs,
            "scheduled_rows": raw.get("scheduled_rows"),
            "probe_negctls": probe_negs,
            "model_config": raw.get("model_config"),
            "pack_sha256": raw.get("pack_sha256"),
            "utc": now(),
        }
    write_json(out / "subset_phase.json", rec)
    print(json.dumps({"phase": "real-lfm3-subset", "ok": rec["ok"], "skipped": rec.get("skipped")}))
    return 0 if rec["ok"] else 1


def gate(a):
    out = pathlib.Path(a.gate_out)
    out.mkdir(parents=True, exist_ok=True)
    if not (out / "subset_phase.json").is_file():
        write_json(out / "subset_phase.json", {"ok": True, "skipped": True,
                  "reason": "stage host (subset phase omitted; NO download performed)", "utc": now()})
    ok = all((out / f).is_file() for f in ("host_phase.json", "subset_phase.json"))
    write_json(out / "gate_pre.json", {"ok": ok, "utc": now()})
    print(json.dumps({"phase": "gate", "ok": ok}))
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["host-parity", "subset", "gate"], required=True)
    ap.add_argument("--root", default=str(pathlib.Path(__file__).resolve().parent.parent))
    ap.add_argument("--build-dir", default="")
    ap.add_argument("--gate-out", default=".")
    ap.add_argument("--pack", default="/home/ctmar/scratch/unbiased-halo/5d640a-path-a-prep/node2-gate/lfm3_q4.exl3pack")
    a = ap.parse_args()
    if a.phase == "host-parity":
        return host_parity(a)
    if a.phase == "subset":
        return subset(a)
    return gate(a)


if __name__ == "__main__":
    sys.exit(main())
