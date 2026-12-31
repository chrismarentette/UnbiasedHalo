#!/usr/bin/env python3
"""Deterministic real-LFM3 dense-EXL3 subset parity harness (card exl3-dense-lfm3-subset).

Reads an existing canonical `lfm3_q4.exl3pack` (W1 exl3_4.0bpw conversion; NO downloads) and selects a fixed,
deterministic subset (<=8 layers, <=8 dense projections, total <=32M elements; expert set metadata if any; one raw
BF16 dense probe tensor), then runs `tools/exl3_dense_lfm3_subset_probe` (merged exl3_dense_wiring seam) and checks
every selected matrix against the independent numpy reference `tools/exl3_ref.weight`:
  dequant max_rel <= 1e-3, GEMM/out max_rel <= 2e-2, dequant_calls == 1, gemm_calls == 1, repeat bitwise equal,
  probe fail-closed negctls (missing / short blob / corrupt descriptor) pass, BF16 dense probe bytes unchanged.

Phases:
  select  : write deterministic subset JSON (pack metadata + selected matrices/expert set/BF16 dense probe)
  parity  : select + run probe + independent reference parity + fail-closed checks; writes receipt JSON
  gate    : validate a previously written parity receipt (+ pack sha / threshold fields)
  dry-run : plan-only (no probe/compile); with --pack validates selection deterministically (can use a synthetic
            LFM3-shaped canonical pack on node3)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import re
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import exl3_pack as X  # noqa: E402

DEFAULT_PACK_CANDIDATES = [
    "/home/ctmar/scratch/unbiased-halo/5d640a-path-a-prep/node2-gate/lfm3_q4.exl3pack",
    "/home/ctmar/scratch/unbiased-halo/270c54-exl3-quant/lfm3_q4.exl3pack",
]
MAX_LAYERS = 8
MAX_MATRICES = 8
MAX_MATRIX_ELEMS = 24 * 1024 * 1024
MAX_TOTAL_ELEMS = 32 * 1024 * 1024
DEQUANT_REL_TOL = 1e-3
GEMM_REL_TOL = 2e-2
EXPECTED_GATE = "exl3-dense-lfm3-subset"

ROLE_SUFFIXES = [
    ("attn_q", ["self_attn.q_proj", "self_attn.q_proj.weight"]),
    ("attn_o", ["self_attn.o_proj", "self_attn.o_proj.weight"]),
    ("attn_k", ["self_attn.k_proj", "self_attn.k_proj.weight"]),
    ("attn_v", ["self_attn.v_proj", "self_attn.v_proj.weight"]),
    ("mlp_gate", ["feed_forward.w1", "feed_forward.w1.weight", "mlp.gate_proj", "mlp.gate_proj.weight"]),
    ("mlp_up", ["feed_forward.w3", "feed_forward.w3.weight", "mlp.up_proj", "mlp.up_proj.weight"]),
    ("mlp_down", ["feed_forward.w2", "feed_forward.w2.weight", "mlp.down_proj", "mlp.down_proj.weight"]),
]
ROLE_PRIORITY = [r for r, _ in ROLE_SUFFIXES]


def now_z() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def resolve_default_pack() -> pathlib.Path:
    for p in DEFAULT_PACK_CANDIDATES:
        pp = pathlib.Path(p)
        if pp.is_file():
            return pp
    return pathlib.Path(DEFAULT_PACK_CANDIDATES[0])


def get_geometry(cfg: dict):
    H = int(cfg.get("hidden_size") or 0)
    F = int(cfg.get("intermediate_size") or 0)
    nh = int(cfg.get("num_attention_heads") or 0)
    nkv = int(cfg.get("num_key_value_heads") or nh)
    hd = int(cfg.get("head_dim") or (H // nh if nh else 0))
    return {"n_embd": H, "q_dim": nh * hd, "kv_dim": nkv * hd, "n_ff": F}


def expected_kn(role: str, geom: dict):
    H, Q, KV, F = geom["n_embd"], geom["q_dim"], geom["kv_dim"], geom["n_ff"]
    if role == "attn_q":
        return H, Q
    if role in ("attn_k", "attn_v"):
        return H, KV
    if role == "attn_o":
        return Q, H
    if role in ("mlp_gate", "mlp_up"):
        return H, F
    if role == "mlp_down":
        return F, H
    return None


def classify_matrix(name: str, layer: int):
    prefixes = (f"model.layers.{layer}.", f"layers.{layer}.")
    for p in prefixes:
        if name.startswith(p):
            suf = name[len(p):]
            for role, cands in ROLE_SUFFIXES:
                if suf in cands:
                    return role
    return None


def layer_ids_from_pack(pf) -> list[int]:
    lids = set()
    for name in pf.matrices:
        m = re.match(r"^(?:model\.)?layers\.(\d+)\.", name)
        if m and ".experts." not in name and not re.search(r"\.experts?\.", name):
            lids.add(int(m.group(1)))
    return sorted(lids)


def select_subset(pack_path: pathlib.Path) -> dict:
    if not pack_path.is_file():
        raise X.PackError(f"canonical pack not found: {pack_path}")
    pf = X.PackFile(pack_path, validate=True)
    cfg = getattr(pf, "model_config", {}) or {}
    if cfg.get("model_type") != "lfm3":
        raise X.PackError(f"pack model_type is not lfm3: {cfg.get('model_type')!r}")
    geom = get_geometry(cfg)
    if any(v <= 0 for v in geom.values()):
        raise X.PackError(f"invalid LFM3 geometry from pack config: {geom}")
    all_layers = layer_ids_from_pack(pf)
    layers = all_layers[:MAX_LAYERS]
    selected = []
    total_elems = 0
    for layer in layers:
        for role in ROLE_PRIORITY:
            want = expected_kn(role, geom)
            if want is None:
                continue
            found = None
            for name in sorted(pf.matrices):
                if classify_matrix(name, layer) != role:
                    continue
                m = pf.matrices[name]
                if m["k"] != want[0] or m["n"] != want[1]:
                    continue
                if m["cb"] != 2 or m["k2"] % 2 != 0:
                    continue
                elems = m["k"] * m["n"]
                if elems > MAX_MATRIX_ELEMS:
                    continue
                if total_elems + elems > MAX_TOTAL_ELEMS:
                    continue
                found = (name, role, m, elems)
                break
            if found:
                name, role, m, elems = found
                selected.append({
                    "layer": layer, "role": role, "name": name,
                    "k": m["k"], "n": m["n"], "K": m["k2"] // 2, "k2": m["k2"], "cb": m["cb"],
                    "blob_offset": m["blob_offset"], "blob_bytes": m["blob_bytes"], "elems": elems,
                })
                total_elems += elems
                break
        if len(selected) >= MAX_MATRICES:
            break
    if not selected:
        raise X.PackError("no selectable dense EXL3 projections found in pack")

    expert_set = []
    for layout in (getattr(pf, "expert_layouts", None) or [])[:2]:
        recs = layout.get("records") or []
        for e in range(min(2, len(recs))):
            rec = recs[e]
            raw = pf.read_at(rec["offset"], rec["blob_bytes"])
            expert_set.append({"layer": layout.get("layer"), "expert": e, "offset": rec["offset"],
                               "blob_bytes": rec["blob_bytes"], "sha256": sha256_bytes(raw)})

    bf16_probe = None
    dense_names = sorted(pf.dense)
    pref = "model.layers.0.self_attn.gate_proj.weight"
    cand = pref if pref in pf.dense else next(
        (n for n in dense_names if pf.dense[n].get("dtype") in ("BF16", "F16", "F32")), None)
    if cand is not None:
        raw1 = pf.read_dense(cand)
        raw2 = pf.read_dense(cand)
        if raw1 != raw2:
            raise X.PackError(f"BF16 dense probe read not bit-identical: {cand}")
        bf16_probe = {"name": cand, "dtype": pf.dense[cand].get("dtype"),
                      "blob_bytes": pf.dense[cand].get("blob_bytes"),
                      "sha256": sha256_bytes(raw1), "bit_identical_reread": True}

    return {
        "gate": EXPECTED_GATE, "pack": str(pack_path), "pack_bytes": pack_path.stat().st_size,
        "pack_sha256": sha256_file(pack_path), "utc": now_z(),
        "model_config": {"model_type": cfg.get("model_type"), **geom,
                         "num_hidden_layers": cfg.get("num_hidden_layers")},
        "layers_available": len(all_layers), "selected_layers": sorted({s["layer"] for s in selected}),
        "matrices": selected, "selected_elems": total_elems,
        "expert_layouts_present": len(getattr(pf, "expert_layouts", None) or []),
        "expert_set": expert_set, "bf16_dense_probe": bf16_probe,
        "limits": {"max_layers": MAX_LAYERS, "max_matrices": MAX_MATRICES,
                   "max_matrix_elems": MAX_MATRIX_ELEMS, "max_total_elems": MAX_TOTAL_ELEMS},
    }


def write_manifest(subset: dict, path: pathlib.Path):
    lines = ["# layer role name k n K cb blob_offset blob_bytes"]
    for m in subset["matrices"]:
        lines.append(f"{m['layer']} {m['role']} {m['name']} {m['k']} {m['n']} {m['K']} {m['cb']} "
                     f"{m['blob_offset']} {m['blob_bytes']}")
    path.write_text("\n".join(lines) + "\n")


def max_rel(a, b) -> float:
    import numpy as np
    if a.size == 0:
        return 0.0
    num = float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64))))
    den = float(np.max(np.abs(b.astype(np.float64))))
    return num / max(den, 1e-12)


def phase_select(a) -> int:
    pack = pathlib.Path(a.pack) if a.pack else resolve_default_pack()
    rec = {"kind": "exl3_dense_lfm3_subset_select", "ok": False, "utc": now_z()}
    try:
        sub = select_subset(pack)
        rec.update({"ok": True, **sub})
    except Exception as e:
        rec["error"] = str(e)
    if a.out:
        p = pathlib.Path(a.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(rec, indent=1, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps(rec, sort_keys=True))
    return 0 if rec["ok"] else 1


def phase_parity(a) -> int:
    import numpy as np
    sys.path.insert(0, str(HERE))
    import exl3_ref as R
    gate_out = pathlib.Path(a.gate_out or a.workdir or ".")
    gate_out.mkdir(parents=True, exist_ok=True)
    receipt_path = pathlib.Path(a.receipt) if a.receipt else gate_out / "exl3_dense_lfm3_subset_receipt.json"
    rec = {"kind": "exl3_dense_lfm3_subset_parity", "gate": EXPECTED_GATE, "ok": False, "utc": now_z(),
           "dequant_rel_tol": DEQUANT_REL_TOL, "gemm_rel_tol": GEMM_REL_TOL}
    rc = 1
    try:
        pack = pathlib.Path(a.pack) if a.pack else resolve_default_pack()
        subset = select_subset(pack)
        rec["subset"] = subset
        work = pathlib.Path(a.workdir or ".")
        work.mkdir(parents=True, exist_ok=True)
        manifest = work / "subset.tsv"
        write_manifest(subset, manifest)
        probe = pathlib.Path(a.probe)
        if not probe.is_file():
            raise X.PackError(f"subset probe binary not found: {probe}")
        g = subset["model_config"]
        cmd = [str(probe), "--pack", str(pack), "--manifest", str(manifest), "--workdir", str(work),
               "--receipt", str(gate_out / "exl3_dense_lfm3_subset_probe.json"),
               "--n-embd", str(g["n_embd"]), "--q-dim", str(g["q_dim"]), "--kv-dim", str(g["kv_dim"]),
               "--n-ff", str(g["n_ff"]), "--rows", str(a.rows), "--max-elems", str(MAX_MATRIX_ELEMS)]
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=1500)
        (gate_out / "exl3_dense_lfm3_subset_probe.log").write_text((p.stdout or "") + (p.stderr or ""))
        prec = json.loads(pathlib.Path(gate_out / "exl3_dense_lfm3_subset_probe.json").read_text()) \
            if (gate_out / "exl3_dense_lfm3_subset_probe.json").is_file() else {}
        rec["probe"] = {"rc": p.returncode, "ok": prec.get("ok") is True, "checks": prec.get("checks"),
                        "failed": prec.get("failed"), "error": prec.get("error", ""),
                        "negctls": prec.get("negctls")}
        if p.returncode != 0 or prec.get("ok") is not True or prec.get("failed") != 0 or \
                not (prec.get("negctls") or {}).get("ok"):
            raise X.PackError(f"subset probe failed rc={p.returncode}: {prec.get('error', '') or prec}")
        prow = {r["name"]: r for r in prec.get("rows", [])}
        pf = X.PackFile(pack, validate=True)
        rows_out = []
        worst_deq = 0.0
        worst_gemm = 0.0
        for m in subset["matrices"]:
            name = m["name"]
            pr = prow.get(name)
            if not pr:
                raise X.PackError(f"probe receipt missing row for {name}")
            if pr.get("dequant_calls") != 1 or pr.get("gemm_calls") != 1 or pr.get("repeat_bitwise") is not True:
                raise X.PackError(f"probe dequant-once/repeat check failed for {name}: {pr}")
            blob = pf.read_matrix_blob(name)
            k, n, k2 = m["k"], m["n"], m["k2"]
            suh = np.frombuffer(blob[:2 * k], dtype="<f2")
            svh = np.frombuffer(blob[2 * k:2 * (k + n)], dtype="<f2")
            tr = np.frombuffer(blob[2 * (k + n):], dtype="<u2").reshape(k // 16, n // 16, 8 * k2)
            ref = R.weight(tr, suh, svh)   # [k,n] float64 independent numpy reference
            w16 = np.frombuffer(pathlib.Path(pr["w16_file"]).read_bytes(), dtype="<f2").astype(np.float64).reshape(n, k).T
            deq = max_rel(w16, ref)
            x16 = np.frombuffer(pathlib.Path(pr["x_file"]).read_bytes(), dtype="<f2").reshape(a.rows, k)
            yref = x16.astype(np.float64) @ ref
            y = np.frombuffer(pathlib.Path(pr["y_file"]).read_bytes(), dtype="<f4").reshape(a.rows, n)
            gemm = max_rel(y, yref)
            worst_deq = max(worst_deq, deq)
            worst_gemm = max(worst_gemm, gemm)
            ok_row = deq <= DEQUANT_REL_TOL and gemm <= GEMM_REL_TOL
            rows_out.append({"name": name, "layer": m["layer"], "role": m["role"], "k": k, "n": n,
                             "K": m["K"], "cb": m["cb"], "dequant_rel": deq, "gemm_rel": gemm,
                             "repeat_bitwise": True, "dequant_calls": 1, "gemm_calls": 1, "ok": bool(ok_row)})
            if not ok_row:
                raise X.PackError(f"parity threshold failed for {name}: dequant_rel={deq:.3e} "
                                  f"gemm_rel={gemm:.3e}")
        rec.update({"ok": True, "rows": rows_out, "selected_n": len(rows_out),
                    "max_dequant_rel": worst_deq, "max_gemm_rel": worst_gemm,
                    "bf16_dense_probe": subset.get("bf16_dense_probe"),
                    "expert_layouts_present": subset.get("expert_layouts_present", 0),
                    "expert_set": subset.get("expert_set", []),
                    "pack_sha256": subset["pack_sha256"]})
        rc = 0
    except Exception as e:
        rec["error"] = str(e)
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.write_text(json.dumps(rec, indent=1, sort_keys=True, allow_nan=False) + "\n")
    print(f"PARITY {'OK' if rec['ok'] else 'FAIL'}: {rec.get('error', '')}")
    return rc


def validate_gpu_gate_receipt(path: pathlib.Path):
    try:
        g = json.loads(path.read_text())
    except Exception as e:
        return False, f"missing/unparseable gpu_gate receipt {path}: {e}"
    if g.get("exit_code") != 0:
        return False, f"gpu_gate exit_code={g.get('exit_code')}"
    if int(g.get("samples_n") or 0) < 1:
        return False, "gpu_gate no samples"
    psi, mem = g.get("psi_mem_avg10_max"), g.get("mem_available_min_gib")
    if psi is None or mem is None:
        return False, "gpu_gate missing PSI/MemAvailable"
    if psi > 5.0:
        return False, f"gpu_gate PSI {psi} > 5.0"
    if mem < 2.0:
        return False, f"gpu_gate MemAvailable {mem} < 2.0 GiB"
    return True, "ok"


def _hex64(v) -> bool:
    return isinstance(v, str) and len(v) == 64 and all(c in "0123456789abcdef" for c in v)


def phase_gate(a) -> int:
    path = pathlib.Path(a.receipt) if a.receipt else pathlib.Path(a.gate_out or ".") / \
        "exl3_dense_lfm3_subset_receipt.json"
    gate_out = pathlib.Path(a.gate_out) if a.gate_out else path.parent
    try:
        rec = json.loads(path.read_text())
    except Exception as e:
        print(f"GATE FAIL: cannot read receipt {path}: {e}", file=sys.stderr)
        return 1
    errs = []
    gg_ok, gg_msg = validate_gpu_gate_receipt(gate_out / f"{EXPECTED_GATE}--parity.json")
    if not gg_ok:
        errs.append(gg_msg)
    if rec.get("ok") is not True or rec.get("gate") != EXPECTED_GATE:
        errs.append("receipt ok/gate mismatch")
    rows = rec.get("rows") or []
    selected_n = rec.get("selected_n")
    if not isinstance(selected_n, int) or selected_n < 1 or len(rows) != selected_n:
        errs.append(f"rows count {len(rows)} != selected_n {selected_n}")
    if not isinstance(rec.get("max_dequant_rel"), (int, float)) or rec["max_dequant_rel"] > DEQUANT_REL_TOL:
        errs.append(f"max_dequant_rel {rec.get('max_dequant_rel')} > {DEQUANT_REL_TOL}")
    if not isinstance(rec.get("max_gemm_rel"), (int, float)) or rec["max_gemm_rel"] > GEMM_REL_TOL:
        errs.append(f"max_gemm_rel {rec.get('max_gemm_rel')} > {GEMM_REL_TOL}")
    if not all(isinstance(r.get("dequant_rel"), (int, float)) and r["dequant_rel"] <= DEQUANT_REL_TOL and
               isinstance(r.get("gemm_rel"), (int, float)) and r["gemm_rel"] <= GEMM_REL_TOL and
               r.get("ok") and r.get("repeat_bitwise") and r.get("dequant_calls") == 1 and r.get("gemm_calls") == 1
               for r in rows):
        errs.append("row parity/dequant-once/repeat checks failed")
    pr = rec.get("probe") if isinstance(rec.get("probe"), dict) else {}
    if pr.get("ok") is not True or pr.get("failed") not in (0, None) or not (pr.get("negctls") or {}).get("ok"):
        errs.append("probe ok/negctls not valid")
    bf = rec.get("bf16_dense_probe")
    if not (isinstance(bf, dict) and bf.get("bit_identical_reread") is True and _hex64(bf.get("sha256"))
            and bf.get("name") and int(bf.get("blob_bytes") or 0) > 0):
        errs.append("bf16_dense_probe missing/not bit-identical/sha invalid")
    psha = rec.get("pack_sha256")
    if not _hex64(psha):
        errs.append("pack_sha256 missing/invalid")
    elif a.pack and pathlib.Path(a.pack).is_file() and sha256_file(pathlib.Path(a.pack)) != psha:
        errs.append("pack_sha256 does not match --pack")
    elp, es = rec.get("expert_layouts_present"), rec.get("expert_set")
    if not isinstance(elp, int) or elp < 0 or not isinstance(es, list):
        errs.append("expert_layouts_present/expert_set missing")
    elif elp == 0 and es:
        errs.append("expert_set non-empty with expert_layouts_present==0")
    elif elp > 0 and (len(es) > 4 or any(not isinstance(e, dict) or not _hex64(e.get("sha256")) for e in es)):
        errs.append("expert_set inconsistent/invalid")
    ok = not errs
    print(f"GATE {'PASS' if ok else 'FAIL'} receipt={path} {'; '.join(errs)}")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase", choices=["select", "parity", "gate", "dry-run"], default="dry-run")
    ap.add_argument("--pack", default="", help="canonical lfm3_q4.exl3pack (default: node2 W1 stage path list)")
    ap.add_argument("--probe", default=str(ROOT / "exl3_dense_lfm3_subset_probe"))
    ap.add_argument("--workdir", default="")
    ap.add_argument("--gate-out", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--receipt", default="")
    ap.add_argument("--rows", type=int, default=2)
    a = ap.parse_args()
    if a.phase == "dry-run":
        pack = pathlib.Path(a.pack) if a.pack else resolve_default_pack()
        plan = {"gate": EXPECTED_GATE, "phase": "dry-run", "default_pack": str(pack),
                "pack_present": pack.is_file(), "default_pack_candidates": DEFAULT_PACK_CANDIDATES,
                "limits": {"max_layers": MAX_LAYERS, "max_matrices": MAX_MATRICES,
                           "max_matrix_elems": MAX_MATRIX_ELEMS, "max_total_elems": MAX_TOTAL_ELEMS},
                "thresholds": {"dequant_rel": DEQUANT_REL_TOL, "gemm_rel": GEMM_REL_TOL,
                               "dequant_calls": 1, "gemm_calls": 1, "repeat_bitwise": True},
                "commands": {
                    "select": f"python3 tools/exl3_dense_lfm3_subset.py --phase select --pack <PACK> --out <subset.json>",
                    "parity": f"python3 tools/exl3_dense_lfm3_subset.py --phase parity --pack <PACK> "
                              f"--probe <probe-bin> --workdir <work> --gate-out <gate-out>",
                    "gate": f"python3 tools/exl3_dense_lfm3_subset.py --phase gate --receipt <receipt.json>",
                },
                "fail_closed": ["missing_pack", "truncated/corrupt_pack", "missing_name", "short_blob",
                                "corrupt_descriptor", "threshold_exceeded", "probe_repeat_mismatch"]}
        if a.pack and pack.is_file():
            try:
                sub = select_subset(pack)
                sub2 = select_subset(pack)
                deterministic = (sub["matrices"] == sub2["matrices"] and sub["pack_sha256"] == sub2["pack_sha256"])
                plan["selection_probe"] = {"ok": deterministic, "pack": str(pack),
                                           "selected_layers": sub["selected_layers"],
                                           "matrices": [m["name"] for m in sub["matrices"]],
                                           "selected_elems": sub["selected_elems"],
                                           "expert_layouts_present": sub["expert_layouts_present"],
                                           "bf16_dense_probe": sub.get("bf16_dense_probe")}
            except Exception as e:
                plan["selection_probe"] = {"ok": False, "error": str(e)}
        print(json.dumps(plan, indent=1, sort_keys=True))
        return 0
    if a.phase == "select":
        return phase_select(a)
    if a.phase == "parity":
        if not a.workdir and not a.gate_out:
            a.gate_out = "."
        return phase_parity(a)
    return phase_gate(a)


if __name__ == "__main__":
    sys.exit(main())
