#!/usr/bin/env python3
"""Inner phase script for tools/exl3_dense_wiring_prereg.py (card 40a95b, dense EXL3 prefill wiring).

Runs inside a node2/gpu_gate-wrapped phase (node2-run.py + gpu_gate.py).  No GPU work except the tiny synthetic
device gate; no downloads/installs/live model changes.
  tiny-parity : host wiring test + callsite test + 6 wiring + 5 callsite planted negctls (each MUST fail rc=1) + tiny synthetic device gate
                (host ref <= 2e-2 [host test], device <= 5e-3, dequant-once==1 per matrix, negctls rc1).
  subset      : conditional real LFM3 subset parity on the existing W1 `exl3_4.0bpw` stage ONLY if locally
                present (no download).  If the checkpoint/pack is absent the phase records an explicit skip.
                Otherwise: convert-loader + oracle-subset (existing tools/exl3_lfm3_pack_gate.py; byte-identical
                payloads + independent oracle <=1e-9) then bounded host wiring probe on one real dense projection.
  gate        : re-run host wiring test for the aggregate gate receipt.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import subprocess
import sys
import time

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
DEVICE_REL_TOL = 5e-3
HOST_REL_TOL = 2e-2
EMBED_REL_TOL = 1e-3
ORACLE_REL_TOL = 1e-9


def now_z() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def write_json(path: pathlib.Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, indent=1, sort_keys=True, allow_nan=False)
    path.write_text(text + "\n")


def load_json(path: pathlib.Path):
    try:
        return json.loads(path.read_text())
    except Exception:
        return None


def summary_ok(summary: str) -> bool:
    m = re.search(r"(\d+) checks, 0 failed", summary or "")
    return bool(m and int(m.group(1)) > 0)


def run_capture(cmd, log_path: pathlib.Path, timeout=300):
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text((p.stdout or "") + (p.stderr or ""))
    return p.returncode, p.stdout or "", p.stderr or ""


def phase_tiny_parity(a) -> int:
    build = pathlib.Path(a.build_dir)
    gate_out = pathlib.Path(a.gate_out)
    work = pathlib.Path(a.work)
    gate_out.mkdir(parents=True, exist_ok=True)
    rec = {"kind": "exl3_dense_wiring_tiny_phase", "ok": False, "phase": "tiny-parity", "utc": now_z()}
    host = build / "exl3_dense_wiring_test"
    rc, out, err = run_capture([str(host)], gate_out / "dense_wiring_host_test.txt")
    host_ok = rc == 0 and summary_ok(out.strip().splitlines()[-1] if out.strip() else "")
    rec["host_test"] = {"rc": rc, "ok": host_ok, "summary": out.strip().splitlines()[-1] if out.strip() else ""}

    root = pathlib.Path(a.root).resolve()
    callsite = build / "exl3_dense_callsite_test"
    rc, out, err = run_capture([str(callsite), str(root / "src" / "prefill" / "prefill.cpp")],
                               gate_out / "dense_callsite_host_test.txt")
    callsite_ok = rc == 0 and summary_ok(out.strip().splitlines()[-1] if out.strip() else "")
    rec["callsite_test"] = {"rc": rc, "ok": callsite_ok,
                            "summary": out.strip().splitlines()[-1] if out.strip() else ""}

    neg = {}
    neg_ok = True
    for macro in NEGCTLS + CALLSITE_NEGCTLS:
        binp = build / f"neg_{macro}"
        log = gate_out / f"dense_neg_{macro}.txt"
        if not binp.is_file():
            neg[macro] = {"rc": None, "ok": False, "detail": "binary missing"}
            neg_ok = False
            continue
        rc, out, err = run_capture([str(binp)], log)
        ok = rc == 1
        neg[macro] = {"rc": rc, "ok": ok}
        neg_ok = neg_ok and ok
    rec["negctls"] = neg
    rec["negctls_ok"] = neg_ok

    dev = build / "exl3_dense_tiny_gate"
    tiny_work = work / "tiny"
    tiny_work.mkdir(parents=True, exist_ok=True)
    tiny_receipt_path = gate_out / "dense_tiny.json"
    if tiny_receipt_path.exists():
        tiny_receipt_path.unlink()
    rc, out, err = run_capture(
        [str(dev), "--stage", "tiny", "--work-dir", str(tiny_work), "--receipt", str(tiny_receipt_path)],
        gate_out / "dense_tiny.log", timeout=300)
    dr = load_json(tiny_receipt_path) or {}
    matrices = int(dr.get("matrices") or 0)
    max_rel = dr.get("max_rel")
    dev_ok = (
        rc == 0 and dr.get("ok") is True and dr.get("failed") == 0 and int(dr.get("checks") or 0) > 0
        and isinstance(max_rel, (int, float)) and max_rel <= DEVICE_REL_TOL
        and matrices >= 1 and dr.get("dequant_calls") == matrices and dr.get("gemm_calls") == matrices
        and int(dr.get("negctls") or 0) >= 4
    )
    rec["device_tiny"] = {
        "rc": rc, "ok": dev_ok, "receipt": str(tiny_receipt_path), "max_rel": max_rel,
        "threshold": DEVICE_REL_TOL, "matrices": matrices, "dequant_calls": dr.get("dequant_calls"),
        "gemm_calls": dr.get("gemm_calls"), "checks": dr.get("checks"), "failed": dr.get("failed"),
    }
    rec["ok"] = bool(host_ok and callsite_ok and neg_ok and dev_ok)
    write_json(gate_out / "dense_tiny_phase.json", rec)
    print(json.dumps(rec, sort_keys=True))
    return 0 if rec["ok"] else 1


def run_lfm3_tool(root: pathlib.Path, phase: str, checkpoint: pathlib.Path, pack: pathlib.Path,
                  work: pathlib.Path, receipt: pathlib.Path):
    cmd = [sys.executable, str(root / "tools" / "exl3_lfm3_pack_gate.py"), "--phase", phase,
           "--out-pack", str(pack), "--work-dir", str(work), "--receipt", str(receipt)]
    if checkpoint.is_dir():
        cmd += ["--checkpoint", str(checkpoint)]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    receipt.parent.mkdir(parents=True, exist_ok=True)
    (receipt.parent / f"dense_subset_{phase}.log").write_text((p.stdout or "") + (p.stderr or ""))
    return p.returncode, load_json(receipt) or {}


def phase_subset(a) -> int:
    root = pathlib.Path(a.root).resolve()
    gate_out = pathlib.Path(a.gate_out)
    work = pathlib.Path(a.work)
    gate_out.mkdir(parents=True, exist_ok=True)
    ckpt = pathlib.Path(a.checkpoint)
    pack = pathlib.Path(a.pack)
    rec = {"kind": "exl3_dense_wiring_subset_phase", "ok": False, "phase": "subset", "utc": now_z(),
           "checkpoint": str(ckpt), "pack": str(pack)}
    if not ckpt.is_dir() and not pack.is_file():
        rec.update({"ok": True, "skipped": True,
                    "reason": f"W1 exl3_4.0bpw stage absent ({ckpt}) and converted pack absent ({pack}); "
                              "conditional subset skipped, NO download performed"})
        write_json(gate_out / "dense_subset.json", rec)
        print(json.dumps(rec, sort_keys=True))
        return 0
    rec["skipped"] = False

    if not pack.is_file():
        rc, conv = run_lfm3_tool(root, "convert-loader", ckpt, pack, work / "subset_convert",
                                 gate_out / "dense_subset_convert.json")
        rec["convert"] = {"rc": rc, "ok": conv.get("ok") is True, "error": conv.get("error", "")}
        if rc != 0 or conv.get("ok") is not True:
            rec["error"] = f"convert-loader failed rc={rc}: {conv.get('error', '')}"
            write_json(gate_out / "dense_subset.json", rec)
            print(json.dumps(rec, sort_keys=True))
            return 1
    rc, orc = run_lfm3_tool(root, "oracle-subset", ckpt if ckpt.is_dir() else pathlib.Path(""),
                            pack, work / "subset_oracle", gate_out / "dense_subset_oracle.json")
    orc_max = orc.get("max_rel")
    orc_ok = (rc == 0 and orc.get("ok") is True and isinstance(orc_max, (int, float))
              and orc_max <= ORACLE_REL_TOL and int(orc.get("selected_n") or 0) >= 2)
    rec["oracle"] = {"rc": rc, "ok": orc_ok, "max_rel": orc_max, "threshold": ORACLE_REL_TOL,
                     "selected_n": orc.get("selected_n")}
    if not orc_ok:
        rec["error"] = f"oracle-subset failed rc={rc}: {orc.get('error', '')}"
        write_json(gate_out / "dense_subset.json", rec)
        print(json.dumps(rec, sort_keys=True))
        return 1

    # Bounded real-layer wiring probe: geometry from the converted pack's embedded config.
    sys.path.insert(0, str(root / "tools"))
    try:
        import exl3_pack as X  # noqa: E402
        pf = X.PackFile(pack, validate=True)
        cfg = getattr(pf, "model_config", {}) or {}
        H = int(cfg.get("hidden_size") or 0)
        F = int(cfg.get("intermediate_size") or 0)
        nh = int(cfg.get("num_attention_heads") or 0)
        nkv = int(cfg.get("num_key_value_heads") or nh)
        hd = int(cfg.get("head_dim") or (H // nh if nh else 0))
        q_dim, kv_dim = nh * hd, nkv * hd
        layers = set()
        for name in pf.matrices:
            m = re.match(r"model\.layers\.(\d+)\.", name)
            if m and not re.search(r"\.experts?\.", name):
                layers.add(int(m.group(1)))
        layer = min(layers) if layers else 0
    except Exception as e:  # fail closed on unreadable pack/config
        rec["error"] = f"cannot read pack geometry: {e}"
        write_json(gate_out / "dense_subset.json", rec)
        print(json.dumps(rec, sort_keys=True))
        return 1
    if H <= 0 or F <= 0 or q_dim <= 0 or kv_dim <= 0:
        rec["error"] = f"invalid geometry from pack config H={H} F={F} q_dim={q_dim} kv_dim={kv_dim}"
        write_json(gate_out / "dense_subset.json", rec)
        print(json.dumps(rec, sort_keys=True))
        return 1
    probe_receipt = gate_out / "dense_subset_probe.json"
    cmd = [str(a.probe), "--pack", str(pack), "--receipt", str(probe_receipt), "--layer", str(layer),
           "--n-embd", str(H), "--q-dim", str(q_dim), "--kv-dim", str(kv_dim), "--n-ff", str(F),
           "--rows", str(a.rows), "--max-elems", str(a.max_elems)]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    (gate_out / "dense_subset_probe.log").write_text((p.stdout or "") + (p.stderr or ""))
    pr = load_json(probe_receipt) or {}
    p_max = pr.get("max_rel")
    probe_ok = (
        p.returncode == 0 and pr.get("ok") is True and pr.get("failed") == 0 and int(pr.get("checks") or 0) > 0
        and pr.get("dequant_calls") == 1 and pr.get("gemm_calls") == 1
        and isinstance(p_max, (int, float)) and p_max <= HOST_REL_TOL and p_max <= EMBED_REL_TOL
    )
    rec["probe"] = {"rc": p.returncode, "ok": probe_ok, "receipt": str(probe_receipt),
                    "max_rel": p_max, "threshold": HOST_REL_TOL, "embed_threshold": EMBED_REL_TOL,
                    "layer": layer, "role": pr.get("role"), "matrix": pr.get("matrix"),
                    "dequant_calls": pr.get("dequant_calls"), "gemm_calls": pr.get("gemm_calls")}
    rec["geometry"] = {"n_embd": H, "q_dim": q_dim, "kv_dim": kv_dim, "n_ff": F}
    rec["ok"] = probe_ok
    if not probe_ok:
        rec["error"] = f"wiring probe failed rc={p.returncode}"
    write_json(gate_out / "dense_subset.json", rec)
    print(json.dumps(rec, sort_keys=True))
    return 0 if rec["ok"] else 1


def phase_gate(a) -> int:
    build = pathlib.Path(a.build_dir)
    gate_out = pathlib.Path(a.gate_out)
    root = pathlib.Path(a.root).resolve()
    gate_out.mkdir(parents=True, exist_ok=True)
    rc, out, err = run_capture([str(build / "exl3_dense_wiring_test")], gate_out / "dense_gate_host_test.txt")
    host_ok = rc == 0 and summary_ok(out.strip().splitlines()[-1] if out.strip() else "")
    rc2, out2, err2 = run_capture([str(build / "exl3_dense_callsite_test"),
                                   str(root / "src" / "prefill" / "prefill.cpp")],
                                  gate_out / "dense_gate_callsite_test.txt")
    callsite_ok = rc2 == 0 and summary_ok(out2.strip().splitlines()[-1] if out2.strip() else "")
    neg = {}
    neg_ok = True
    for macro in NEGCTLS + CALLSITE_NEGCTLS:
        binp = build / f"neg_{macro}"
        log = gate_out / f"dense_gate_neg_{macro}.txt"
        if not binp.is_file():
            neg[macro] = {"rc": None, "ok": False}
            neg_ok = False
            continue
        rc3, out3, err3 = run_capture([str(binp)], log)
        okn = rc3 == 1
        neg[macro] = {"rc": rc3, "ok": okn}
        neg_ok = neg_ok and okn
    ok = bool(host_ok and callsite_ok and neg_ok)
    rec = {"kind": "exl3_dense_wiring_gate_phase", "ok": ok, "phase": "gate", "rc": rc,
           "host_test": {"rc": rc, "ok": host_ok}, "callsite_test": {"rc": rc2, "ok": callsite_ok},
           "negctls": neg, "negctls_ok": neg_ok, "utc": now_z()}
    write_json(gate_out / "dense_gate_phase.json", rec)
    print(json.dumps(rec, sort_keys=True))
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase", choices=["tiny-parity", "subset", "gate"], required=True)
    ap.add_argument("--root", default=str(pathlib.Path(__file__).resolve().parent.parent))
    ap.add_argument("--build-dir", default="")
    ap.add_argument("--work", default="")
    ap.add_argument("--gate-out", default="")
    ap.add_argument("--probe", default="")
    ap.add_argument("--checkpoint", default="/home/ctmar/scratch/unbiased-halo/270c54-exl3-quant/exl3_4.0bpw")
    ap.add_argument("--pack", default="/home/ctmar/scratch/unbiased-halo/5d640a-path-a-prep/node2-gate/lfm3_q4.exl3pack")
    ap.add_argument("--rows", type=int, default=2)
    ap.add_argument("--max-elems", type=int, default=24 * 1024 * 1024)
    a = ap.parse_args()
    if not a.gate_out:
        ap.error("--gate-out is required")
    if a.phase == "tiny-parity":
        if not a.build_dir or not a.work:
            ap.error("--build-dir and --work are required for tiny-parity")
        return phase_tiny_parity(a)
    if a.phase == "gate":
        if not a.build_dir:
            ap.error("--build-dir is required for gate")
        return phase_gate(a)
    if not a.probe or not a.work:
        ap.error("--probe and --work are required for subset")
    return phase_subset(a)


if __name__ == "__main__":
    sys.exit(main())
