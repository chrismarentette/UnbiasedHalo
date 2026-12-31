#!/usr/bin/env python3
"""Inner phase script for tools/exl3_qfn_model_attach_prereg.py (card a2b5a8, exl3-qfn-expert-mixed-attach)."""
from __future__ import annotations
import argparse, json, os, pathlib, subprocess, sys, time

PLANTED = [
    "STRATA_NEGCTL_EXL3_QFN_ATTACH_ALLOW_NON_QFN",
    "STRATA_NEGCTL_EXL3_QFN_ATTACH_SKIP_LAYER_TYPES",
    "STRATA_NEGCTL_EXL3_QFN_ATTACH_SKIP_SCHEDULED",
    "STRATA_NEGCTL_EXL3_QFN_ATTACH_SKIP_EXPERT_HOST",
    "STRATA_NEGCTL_EXL3_QFN_ATTACH_ALLOW_MIXED_PEER",
    "STRATA_NEGCTL_EXL3_QFN_ATTACH_SKIP_EXPERT_LAYOUT_REQUIRE",
    "STRATA_NEGCTL_EXL3_QFN_ATTACH_IGNORE_SCHEDULED_CAP",
]
RUNTIME = [
    "missing_pack", "truncated_pack", "malformed_config_json", "non_qwen4exp_config",
    "missing_config_key", "layer_types_invalid", "invalid_geometry_non128", "missing_tokenizer",
    "missing_expert_layout", "partial_expert_layout", "bad_expert_layout", "mixed_layout",
    "short_scheduled_blob", "missing_descriptor", "mixed_peer_profile_peer",
    "mixed_peer_profile_uniform_cache", "scheduled_bounds_cap",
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
    rc = run([str(build / "exl3_qfn_model_attach_test"), "--receipt", str(rawp), "--prefill", prefill],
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
    ep = raw.get("expert_parity") or {}
    guards = raw.get("mixed_family_guards") or {}
    setup_ok = (isinstance(raw.get("setup_s"), (int, float)) and raw.get("setup_s") > 0 and
                isinstance(raw.get("threads"), int) and raw.get("threads") >= 1)
    ok = bool(rc == 0 and raw.get("ok") is True and raw.get("failed") == 0 and hp.get("ok") is True and
              ep.get("ok") is True and guards.get("ok") is True and rok and pok and setup_ok)
    rec = {
        "ok": ok, "checks": raw.get("checks", 0), "failed": raw.get("failed"), "rc": rc,
        "setup_s": raw.get("setup_s"), "threads": raw.get("threads"),
        "host_parity": hp, "expert_parity": ep,
        "model_config": raw.get("model_config"),
        "non_exl3_bit_identical": raw.get("non_exl3_bit_identical"),
        "mixed_family_guards": guards,
        "fail_closed_negctls": {
            "ok": bool(rok and pok), "all_rc1": bool(pok),
            "runtime": runtime, "planted": planted,
        },
        "utc": now(),
    }
    write_json(out / "host_phase.json", rec)
    print(json.dumps({"phase": "host-parity", "ok": ok, "rc": rc}))
    return 0 if ok else 1


def parity(a):
    out = pathlib.Path(a.gate_out)
    out.mkdir(parents=True, exist_ok=True)
    pack = pathlib.Path(a.pack)
    tool = pathlib.Path(a.root) / "tools/exl3_qfn_model_attach.py"
    probe = pathlib.Path(a.build_dir) / "exl3_qfn_model_attach_probe"
    if not pack.is_file():
        rec = {"ok": False, "error": f"synthetic QFN attach fixture missing: {pack}", "utc": now()}
        write_json(out / "parity_phase.json", rec)
        print(json.dumps({"phase": "parity", "ok": False, "error": rec["error"]}))
        return 1
    if not tool.is_file() or not probe.is_file():
        rec = {"ok": False, "error": f"tool/probe missing: tool={tool.is_file()} probe={probe.is_file()}",
               "utc": now()}
        write_json(out / "parity_phase.json", rec)
        print(json.dumps({"phase": "parity", "ok": False, "error": rec["error"]}))
        return 1
    work = out / "parity_work"
    work.mkdir(parents=True, exist_ok=True)
    sub_receipt = out / "qfn_attach_parity_raw.json"
    rc = run([sys.executable, str(tool), "--phase", "parity", "--pack", str(pack), "--probe", str(probe),
              "--workdir", str(work), "--gate-out", str(out), "--receipt", str(sub_receipt),
              "--rows", str(a.rows)], out / "parity.log", 900)
    try:
        raw = json.loads(sub_receipt.read_text())
    except Exception:
        raw = {}
    probe = raw.get("probe") or {}
    rec = {
        "ok": bool(rc == 0 and raw.get("ok") is True and probe.get("ok") is True and
                   probe.get("failed") == 0 and probe.get("scheduled_staged") == 10 and
                   isinstance(probe.get("setup_s"), (int, float)) and probe.get("setup_s") > 0 and
                   isinstance(probe.get("threads"), int) and probe.get("threads") >= 1),
        "rc": rc,
        "probe": probe,
        "host_parity": raw.get("host_parity"),
        "expert_parity": raw.get("expert_parity"),
        "rows": raw.get("rows"),
        "expert_rows": raw.get("expert_rows"),
        "pack_sha256": raw.get("pack_sha256"),
        "model_config": (raw.get("subset") or {}).get("model_config"),
        "subset": raw.get("subset"),
        "error": raw.get("error", ""),
        "utc": now(),
    }
    write_json(out / "parity_phase.json", rec)
    print(json.dumps({"phase": "parity", "ok": rec["ok"], "rc": rc}))
    return 0 if rec["ok"] else 1


def device_tiny(a):
    out = pathlib.Path(a.gate_out)
    out.mkdir(parents=True, exist_ok=True)
    pack = pathlib.Path(a.pack)
    probe = pathlib.Path(a.build_dir) / "exl3_qfn_model_attach_device_probe"
    if not pack.is_file() or not probe.is_file():
        rec = {"ok": False, "error": f"pack/probe missing: pack={pack.is_file()} probe={probe.is_file()}",
               "utc": now()}
        write_json(out / "device_phase.json", rec)
        print(json.dumps({"phase": "device-tiny", "ok": False, "error": rec["error"]}))
        return 1
    work = out / "device_work"
    work.mkdir(parents=True, exist_ok=True)
    rawp = out / "device_raw.json"
    rc = run([str(probe), "--pack", str(pack), "--workdir", str(work), "--receipt", str(rawp),
              "--rows", str(a.rows)], out / "device_tiny.log", 600)
    try:
        raw = json.loads(rawp.read_text())
    except Exception:
        raw = {}
    dt = raw.get("device_tiny") or {}
    setup_ok = (isinstance(raw.get("setup_s"), (int, float)) and raw.get("setup_s") > 0 and
                isinstance(raw.get("threads"), int) and raw.get("threads") >= 1)
    ok = bool(rc == 0 and raw.get("ok") is True and dt.get("ok") is True and
              raw.get("failed") == 0 and raw.get("checks", 0) > 0 and setup_ok)
    rec = {
        "ok": ok, "rc": rc, "checks": raw.get("checks"), "failed": raw.get("failed"),
        "setup_s": raw.get("setup_s"), "threads": raw.get("threads"),
        "device_tiny": dt, "error": raw.get("error", ""), "utc": now(),
    }
    write_json(out / "device_phase.json", rec)
    print(json.dumps({"phase": "device-tiny", "ok": ok, "rc": rc}))
    return 0 if ok else 1


def gate(a):
    out = pathlib.Path(a.gate_out)
    out.mkdir(parents=True, exist_ok=True)
    ok = all((out / f).is_file() for f in ("host_phase.json", "parity_phase.json", "device_phase.json"))
    write_json(out / "gate_pre.json", {"ok": ok, "utc": now()})
    print(json.dumps({"phase": "gate", "ok": ok}))
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["host-parity", "parity", "device-tiny", "gate"], required=True)
    ap.add_argument("--root", default=str(pathlib.Path(__file__).resolve().parent.parent))
    ap.add_argument("--build-dir", default="")
    ap.add_argument("--gate-out", default=".")
    ap.add_argument("--pack", default="")
    ap.add_argument("--rows", type=int, default=2)
    a = ap.parse_args()
    if a.phase == "host-parity":
        return host_parity(a)
    if a.phase == "parity":
        return parity(a)
    if a.phase == "device-tiny":
        return device_tiny(a)
    return gate(a)


if __name__ == "__main__":
    sys.exit(main())
