#!/usr/bin/env python3
"""Bounded real-LFM3 canonical-pack model-attach parity harness + frozen gate receipt validator (card 1c3dab).

Reads an existing canonical `lfm3_q4.exl3pack` (W1 exl3_4.0bpw conversion; NO downloads) and selects a fixed,
deterministic subset: first layer with a complete EXL3 MLP family (feed_forward.w1/w3/w2 or mlp.*) plus first layer
with a complete attention family (self_attn.q/k/v/o), at most 8 matrices / <=16 MiB elems per matrix / <=64M total.
It runs `tools/exl3_lfm3_model_attach_probe` (which loads config/model via load_lfm3_model_attach(), derives geometry
from the embedded LFM3 config, wires dense+expert hosts, stages scheduled blobs) and checks every selected matrix vs
the independent numpy reference `tools/exl3_ref.weight`:
  dequant max_rel <= 1e-3, GEMM max_rel <= 2e-2, MLP sequence max_rel <= 2e-2,
  dequant_calls == gemm_calls == matrices*chunks, repeat bitwise, scheduled blob path used,
  non-EXL3 default-off bit-identical, fail-closed probe negctls ok.

Phases:
  select  : write deterministic subset manifest JSON
  parity  : select + run probe + independent reference parity + fail-closed checks; writes receipt JSON
  gate    : validate a previously written parity receipt (+ pack sha / threshold fields / gpu_gate receipt)
  dry-run : plan-only; with --pack validates selection deterministically (works on synthetic LFM3 pack on node3)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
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
MAX_MATRICES = 8
MAX_MATRIX_ELEMS = 16 * 1024 * 1024
MAX_TOTAL_ELEMS = 64 * 1024 * 1024
DEQUANT_REL_TOL = 1e-3
GEMM_REL_TOL = 2e-2
MLP_REL_TOL = 2e-2
EXPECTED_GATE = "exl3-lfm3-model-attach"
PSI_ABORT = 5.0
MEM_ABORT_GIB = 2.0

RUNTIME_NEGCTLS = [
    "missing_pack", "truncated_pack", "malformed_config_json", "non_lfm3_config",
    "missing_config_key", "layer_types_invalid", "invalid_geometry_non128", "missing_tokenizer",
    "mixed_layout", "bad_expert_layout", "short_scheduled_blob", "missing_descriptor",
]
PLANTED_NEGCTLS = [
    "STRATA_NEGCTL_EXL3_LFM3_ATTACH_ALLOW_NON_LFM3",
    "STRATA_NEGCTL_EXL3_LFM3_ATTACH_SKIP_LAYER_TYPES",
    "STRATA_NEGCTL_EXL3_LFM3_ATTACH_SKIP_SCHEDULED",
    "STRATA_NEGCTL_EXL3_LFM3_ATTACH_SKIP_EXPERT_HOST",
]
BASELINE_FILES = [
    "include/strata/prefill/exl3_lfm3_model_attach.hpp",
    "src/prefill/exl3_lfm3_model_attach.cpp",
    "include/strata/prefill/prefill.hpp",
    "src/prefill/prefill.cpp",
    "tests/prefill/exl3_lfm3_model_attach_test.cpp",
    "tools/exl3_lfm3_model_attach_probe.cpp",
    "tools/exl3_lfm3_model_attach.py",
    "tools/exl3_lfm3_model_attach_prereg.py",
    "tools/exl3_lfm3_model_attach_prevalidate.py",
    "tools/exl3_lfm3_model_attach_phase.py",
    "tools/test_exl3_lfm3_model_attach.py",
    "CMakeLists.txt",
]
PREREG = ROOT / "docs" / "EXL3_LFM3_MODEL_ATTACH_PREREG.md"
THRESHOLDS = {
    "dequant_max_rel": DEQUANT_REL_TOL,
    "gemm_max_rel": GEMM_REL_TOL,
    "mlp_sequence_max_rel": MLP_REL_TOL,
    "dequant_calls_per_matrix_per_chunk": 1,
    "gemm_calls_per_matrix_per_chunk": 1,
    "repeat_bitwise": True,
    "non_exl3_bit_identical": True,
    "negctls_all_rc1": True,
    "switches_registered": 852,
    "switches_ceiling": 852,
    "new_env_switches_allowed": 0,
    "psi_mem_avg10_max": PSI_ABORT,
    "mem_available_min_gib": MEM_ABORT_GIB,
    "max_matrices": MAX_MATRICES,
    "max_matrix_elems": MAX_MATRIX_ELEMS,
    "max_total_elems": MAX_TOTAL_ELEMS,
}
VALIDATOR_VERSION = "exl3-lfm3-model-attach-prevalidate-v1"

ROLE_SUFFIXES = {
    "attn_q": ["self_attn.q_proj", "self_attn.q_proj.weight"],
    "attn_k": ["self_attn.k_proj", "self_attn.k_proj.weight"],
    "attn_v": ["self_attn.v_proj", "self_attn.v_proj.weight"],
    "attn_o": ["self_attn.o_proj", "self_attn.o_proj.weight"],
    "mlp_gate": ["feed_forward.w1", "feed_forward.w1.weight", "mlp.gate_proj", "mlp.gate_proj.weight"],
    "mlp_up": ["feed_forward.w3", "feed_forward.w3.weight", "mlp.up_proj", "mlp.up_proj.weight"],
    "mlp_down": ["feed_forward.w2", "feed_forward.w2.weight", "mlp.down_proj", "mlp.down_proj.weight"],
}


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
    q_dim = nh * hd
    kv_dim = nkv * hd
    return {"n_embd": H, "q_dim": q_dim, "kv_dim": kv_dim, "n_ff": F,
            "num_hidden_layers": int(cfg.get("num_hidden_layers") or 0),
            "num_attention_heads": nh, "num_key_value_heads": nkv, "head_dim": hd,
            "vocab_size": int(cfg.get("vocab_size") or 0)}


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
            for role, cands in ROLE_SUFFIXES.items():
                if suf in cands:
                    return role
    return None


def layer_ids_from_pack(pf) -> list[int]:
    lids = set()
    for name in pf.matrices:
        m = re.match(r"^(?:model\.)?layers\.(\d+)\.", name)
        if m and not re.search(r"\.experts?\.", name):
            lids.add(int(m.group(1)))
    return sorted(lids)


def matrix_desc(pf, layer: int, role: str, geom: dict):
    want = expected_kn(role, geom)
    for name in sorted(pf.matrices):
        if classify_matrix(name, layer) != role:
            continue
        m = pf.matrices[name]
        if (m["k"], m["n"]) != want:
            continue
        if m["cb"] != X.CB_MUL1 or m["k2"] % 2 != 0 or m["k2"] != 8:
            # W1 lfm3_q4.exl3pack is K=4 mul1; deterministic subset keeps the primary rate.
            continue
        elems = m["k"] * m["n"]
        if elems > MAX_MATRIX_ELEMS:
            continue
        return {
            "layer": layer, "role": role, "name": name,
            "k": m["k"], "n": m["n"], "K": m["k2"] // 2, "k2": m["k2"], "cb": m["cb"],
            "blob_offset": m["blob_offset"], "blob_bytes": m["blob_bytes"], "elems": elems,
        }
    return None


def select_subset(pack_path: pathlib.Path) -> dict:
    if not pack_path.is_file():
        raise X.PackError(f"canonical pack not found: {pack_path}")
    pf = X.PackFile(pack_path, validate=True)
    cfg = getattr(pf, "model_config", {}) or {}
    if cfg.get("model_type") != "lfm3":
        raise X.PackError(f"pack model_type is not lfm3: {cfg.get('model_type')!r}")
    geom = get_geometry(cfg)
    if any(geom[k] <= 0 for k in ("n_embd", "q_dim", "kv_dim", "n_ff", "num_hidden_layers",
                                  "num_attention_heads", "num_key_value_heads", "head_dim", "vocab_size")):
        raise X.PackError(f"invalid LFM3 geometry from pack config: {geom}")
    layer_types = cfg.get("layer_types") or []
    if len(layer_types) != geom["num_hidden_layers"] or any(
            lt not in ("conv", "full_attention", "sliding_attention") for lt in layer_types):
        raise X.PackError("invalid/missing LFM3 layer_types in pack config")
    all_layers = layer_ids_from_pack(pf)
    selected = []
    total_elems = 0

    def add_layer_family(layer: int, roles: list[str]) -> bool:
        nonlocal total_elems
        rows = []
        for role in roles:
            row = matrix_desc(pf, layer, role, geom)
            if row is None:
                return False
            rows.append(row)
        if total_elems + sum(r["elems"] for r in rows) > MAX_TOTAL_ELEMS:
            return False
        if len(selected) + len(rows) > MAX_MATRICES:
            return False
        selected.extend(rows)
        total_elems += sum(r["elems"] for r in rows)
        return True

    mlp_layer = None
    for lid in all_layers:
        if add_layer_family(lid, ["mlp_gate", "mlp_up", "mlp_down"]):
            mlp_layer = lid
            break
    if mlp_layer is None:
        raise X.PackError("no selectable complete EXL3 MLP family found in pack (fail-closed)")
    attn_layer = None
    for lid in all_layers:
        if lid == mlp_layer:
            continue   # prefer a distinct attention layer when one exists
        if add_layer_family(lid, ["attn_q", "attn_k", "attn_v", "attn_o"]):
            attn_layer = lid
            break
    if attn_layer is None and add_layer_family(mlp_layer, ["attn_q", "attn_k", "attn_v", "attn_o"]):
        attn_layer = mlp_layer   # same-layer LFM3 pack: allow the MLP layer's attention family
    if attn_layer is None:
        raise X.PackError("no selectable complete EXL3 attention family found in pack (fail-closed)")
    selected.sort(key=lambda r: (r["layer"], r["role"]))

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
                         "layer_types_len": len(layer_types),
                         "layer_types_sha256": sha256_bytes(json.dumps(layer_types, sort_keys=True).encode())},
        "layers_available": len(all_layers), "mlp_layer": mlp_layer, "attn_layer": attn_layer,
        "selected_layers": sorted({s["layer"] for s in selected}),
        "matrices": selected, "selected_elems": total_elems,
        "expert_layouts_present": len(getattr(pf, "expert_layouts", None) or []),
        "expert_set": expert_set, "bf16_dense_probe": bf16_probe,
        "limits": {"max_layers": None, "max_matrices": MAX_MATRICES,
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
    rec = {"kind": "exl3_lfm3_model_attach_select", "ok": False, "utc": now_z()}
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


def _read_blob_matrix(pf, name: str, k: int, n: int, k2: int):
    import numpy as np
    blob = pf.read_matrix_blob(name)
    suh = np.frombuffer(blob[:2 * k], dtype="<f2")
    svh = np.frombuffer(blob[2 * k:2 * (k + n)], dtype="<f2")
    tr = np.frombuffer(blob[2 * (k + n):], dtype="<u2").reshape(k // 16, n // 16, 8 * k2)
    return blob, np.asarray(suh, dtype=np.float64), np.asarray(svh, dtype=np.float64), tr


def phase_parity(a) -> int:
    import numpy as np
    sys.path.insert(0, str(HERE))
    import exl3_ref as R
    gate_out = pathlib.Path(a.gate_out or a.workdir or ".")
    gate_out.mkdir(parents=True, exist_ok=True)
    receipt_path = pathlib.Path(a.receipt) if a.receipt else gate_out / "exl3_lfm3_model_attach_receipt.json"
    rec = {"kind": "exl3_lfm3_model_attach_parity", "gate": EXPECTED_GATE, "ok": False, "utc": now_z(),
           "dequant_rel_tol": DEQUANT_REL_TOL, "gemm_rel_tol": GEMM_REL_TOL, "mlp_rel_tol": MLP_REL_TOL}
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
            raise X.PackError(f"model attach probe binary not found: {probe}")
        cmd = [str(probe), "--pack", str(pack), "--manifest", str(manifest), "--workdir", str(work),
               "--receipt", str(gate_out / "exl3_lfm3_model_attach_probe.json"),
               "--rows", str(a.rows), "--chunks", str(a.chunks), "--max-elems", str(MAX_MATRIX_ELEMS)]
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=1500)
        (gate_out / "exl3_lfm3_model_attach_probe.log").write_text((p.stdout or "") + (p.stderr or ""))
        prec = json.loads(pathlib.Path(gate_out / "exl3_lfm3_model_attach_probe.json").read_text()) \
            if (gate_out / "exl3_lfm3_model_attach_probe.json").is_file() else {}
        rec["probe"] = {"rc": p.returncode, "ok": prec.get("ok") is True, "checks": prec.get("checks"),
                        "failed": prec.get("failed"), "error": prec.get("error", ""),
                        "negctls": prec.get("negctls"), "scheduled_matrices": prec.get("scheduled_matrices"),
                        "scheduled_rows": prec.get("scheduled_rows"),
                        "expert_host_wired": prec.get("expert_host_wired")}
        if p.returncode != 0 or prec.get("ok") is not True or prec.get("failed") != 0 or \
                not (prec.get("negctls") or {}).get("ok"):
            raise X.PackError(f"attach probe failed rc={p.returncode}: {prec.get('error', '') or prec}")
        prow = {r["name"]: r for r in prec.get("rows", [])}
        pf = X.PackFile(pack, validate=True)
        rows_out = []
        worst_deq = 0.0
        worst_gemm = 0.0
        refs = {}
        for m in subset["matrices"]:
            name = m["name"]
            pr = prow.get(name)
            if not pr:
                raise X.PackError(f"probe receipt missing row for {name}")
            if pr.get("dequant_calls") != 1 or pr.get("gemm_calls") != 1 or pr.get("repeat_bitwise") is not True:
                raise X.PackError(f"probe dequant-once/repeat check failed for {name}: {pr}")
            blob, suh, svh, tr = _read_blob_matrix(pf, name, m["k"], m["n"], m["k2"])
            ref = R.weight(tr, suh, svh)
            refs[name] = ref
            w16 = np.frombuffer(pathlib.Path(pr["w16_file"]).read_bytes(), dtype="<f2").astype(np.float64).reshape(m["n"], m["k"]).T
            deq = max_rel(w16, ref)
            x16 = np.frombuffer(pathlib.Path(pr["x_file"]).read_bytes(), dtype="<f2").reshape(a.rows, m["k"])
            yref = x16.astype(np.float64) @ ref
            y = np.frombuffer(pathlib.Path(pr["y_file"]).read_bytes(), dtype="<f4").reshape(a.rows, m["n"])
            gemm = max_rel(y, yref)
            worst_deq = max(worst_deq, deq)
            worst_gemm = max(worst_gemm, gemm)
            ok_row = deq <= DEQUANT_REL_TOL and gemm <= GEMM_REL_TOL and pr.get("scheduled") is True
            rows_out.append({"name": name, "layer": m["layer"], "role": m["role"], "k": m["k"], "n": m["n"],
                             "K": m["K"], "cb": m["cb"], "dequant_rel": deq, "gemm_rel": gemm,
                             "scheduled": pr.get("scheduled"), "repeat_bitwise": True,
                             "dequant_calls": 1, "gemm_calls": 1, "ok": bool(ok_row)})
            if not ok_row:
                raise X.PackError(f"parity threshold/scheduled failed for {name}: dequant_rel={deq:.3e} "
                                  f"gemm_rel={gemm:.3e} scheduled={pr.get('scheduled')}")
        # MLP sequence parity: reference uses independent decoded weights + float swiglu rounded to fp16.
        seq_out = []
        worst_mlp = 0.0
        pseq = {int(s["layer"]): s for s in prec.get("sequences", [])}
        by_layer_role = {(m["layer"], m["role"]): m for m in subset["matrices"]}
        for lid, ps in sorted(pseq.items()):
            need = [(lid, "mlp_gate"), (lid, "mlp_up"), (lid, "mlp_down")]
            if not all(k in by_layer_role for k in need):
                continue
            if ps.get("dequant_calls") != 3 * int(ps.get("chunks", 1)) or \
                    ps.get("gemm_calls") != 3 * int(ps.get("chunks", 1)) or ps.get("repeat_bitwise") is not True:
                raise X.PackError(f"MLP sequence counters/repeat invalid for layer {lid}: {ps}")
            x16 = np.frombuffer(pathlib.Path(ps["x_file"]).read_bytes(), dtype="<f2").reshape(ps["rows"], ps["k"])
            y = np.frombuffer(pathlib.Path(ps["y_file"]).read_bytes(), dtype="<f4").reshape(ps["rows"], ps["n"])
            ref_g = refs[by_layer_role[(lid, "mlp_gate")]["name"]]
            ref_u = refs[by_layer_role[(lid, "mlp_up")]["name"]]
            ref_d = refs[by_layer_role[(lid, "mlp_down")]["name"]]
            xf = x16.astype(np.float64)
            g = xf @ ref_g
            u = xf @ ref_u
            h = (g / (1.0 + np.exp(-g)) * u).astype(np.float16).astype(np.float64)
            yref = h @ ref_d
            mlp_rel = max_rel(y, yref)
            worst_mlp = max(worst_mlp, mlp_rel)
            ok_seq = mlp_rel <= MLP_REL_TOL
            seq_out.append({"layer": lid, "rows": ps["rows"], "chunks": ps["chunks"],
                            "dequant_calls": ps["dequant_calls"], "gemm_calls": ps["gemm_calls"],
                            "repeat_bitwise": True, "mlp_rel": mlp_rel, "ok": bool(ok_seq)})
            if not ok_seq:
                raise X.PackError(f"MLP sequence parity failed for layer {lid}: mlp_rel={mlp_rel:.3e}")
        if not seq_out:
            raise X.PackError("no MLP sequence rows produced by probe")
        rec.update({"ok": True, "rows": rows_out, "sequences": seq_out, "selected_n": len(rows_out),
                    "max_dequant_rel": worst_deq, "max_gemm_rel": worst_gemm, "max_mlp_rel": worst_mlp,
                    "repeat_bitwise": all(r["repeat_bitwise"] for r in rows_out) and
                    all(s["repeat_bitwise"] for s in seq_out),
                    "non_exl3_bit_identical": prec.get("non_exl3_bit_identical") is True,
                    "scheduled_rows": prec.get("scheduled_rows"),
                    "bf16_dense_probe": subset.get("bf16_dense_probe"),
                    "expert_layouts_present": subset.get("expert_layouts_present", 0),
                    "expert_set": subset.get("expert_set", []),
                    "pack_sha256": subset["pack_sha256"],
                    "model_config": subset["model_config"]})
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
    if not _num(psi) or not _num(mem):
        return False, "gpu_gate missing/non-finite PSI/MemAvailable"
    if psi < 0.0 or psi > PSI_ABORT:
        return False, f"gpu_gate PSI {psi} outside 0..{PSI_ABORT}"
    if mem < MEM_ABORT_GIB:
        return False, f"gpu_gate MemAvailable {mem} < {MEM_ABORT_GIB} GiB"
    return True, "ok"


def _hex64(v) -> bool:
    return isinstance(v, str) and len(v) == 64 and all(c in "0123456789abcdef" for c in v)


def _num(v):
    return (isinstance(v, (int, float)) and not isinstance(v, bool) and
            math.isfinite(float(v)))


def _check_counts(prefix, obj, dkey, gkey):
    errs = []
    m = obj.get("matrices")
    c = obj.get("chunks")
    d = obj.get(dkey)
    g = obj.get(gkey)
    if not isinstance(m, int) or isinstance(m, bool) or m < 1:
        return [f"{prefix} matrices invalid"], None, None
    if not isinstance(c, int) or isinstance(c, bool) or c < 1:
        return [f"{prefix} chunks invalid"], None, None
    want = m * c
    if not isinstance(d, int) or isinstance(d, bool) or d != want:
        errs.append(f"{prefix} {dkey}={d!r} != matrices*chunks={want}")
    if not isinstance(g, int) or isinstance(g, bool) or g != want:
        errs.append(f"{prefix} {gkey}={g!r} != matrices*chunks={want}")
    return errs, m, c


def _check_negctls(neg):
    errs = []
    if not isinstance(neg, dict) or neg.get("ok") is not True or neg.get("all_rc1") is not True:
        return ["fail_closed_negctls ok/all_rc1 must be true"]
    rt = neg.get("runtime")
    pl = neg.get("planted")
    if not isinstance(rt, list):
        errs.append("fail_closed_negctls.runtime must be a list")
    else:
        seen = {}
        for e in rt:
            if not isinstance(e, dict) or not isinstance(e.get("name"), str):
                errs.append("fail_closed_negctls.runtime entry invalid")
                continue
            if e.get("ok") is not True:
                errs.append(f"runtime negctl {e.get('name')} not ok")
            seen[e["name"]] = e.get("ok") is True
        for name in RUNTIME_NEGCTLS:
            if seen.get(name) is not True:
                errs.append(f"runtime negctl missing/not ok: {name}")
        extra = sorted(set(seen) - set(RUNTIME_NEGCTLS))
        if extra:
            errs.append(f"unknown runtime negctl names: {extra}")
    if not isinstance(pl, list):
        errs.append("fail_closed_negctls.planted must be a list")
    else:
        seenp = {}
        for e in pl:
            if not isinstance(e, dict) or not isinstance(e.get("name"), str):
                errs.append("fail_closed_negctls.planted entry invalid")
                continue
            if e.get("rc") != 1 or e.get("ok") is not True:
                errs.append(f"planted negctl {e.get('name')} rc/ok invalid: {e}")
            seenp[e["name"]] = (e.get("rc") == 1 and e.get("ok") is True)
        for name in PLANTED_NEGCTLS:
            if seenp.get(name) is not True:
                errs.append(f"planted negctl missing/not rc1 ok: {name}")
        extra = sorted(set(seenp) - set(PLANTED_NEGCTLS))
        if extra:
            errs.append(f"unknown planted negctl names: {extra}")
    return errs


def validate_gate_receipt_obj(rec, base_dir: pathlib.Path | None = None):
    """Fail-closed validation of the aggregate gate receipt (falsy-zero max_rel=0.0 valid)."""
    errs = []
    if not isinstance(rec, dict):
        return False, ["receipt is not a JSON object"]
    if rec.get("ok") is not True or rec.get("gate") != EXPECTED_GATE:
        errs.append("ok/gate mismatch")
    cfg = rec.get("model_config")
    if not isinstance(cfg, dict) or cfg.get("model_type") != "lfm3":
        errs.append("model_config model_type lfm3 missing")
    else:
        for k in ("n_embd", "q_dim", "kv_dim", "n_ff", "num_hidden_layers"):
            v = cfg.get(k)
            if not isinstance(v, int) or isinstance(v, bool) or v < 1:
                errs.append(f"model_config {k} invalid")
    hp = rec.get("host_parity")
    if not isinstance(hp, dict) or hp.get("ok") is not True:
        errs.append("host_parity missing/not ok")
    else:
        d, g = hp.get("dequant_max_rel"), hp.get("gemm_max_rel")
        if not _num(d) or d < 0.0 or d > DEQUANT_REL_TOL:
            errs.append(f"host dequant_max_rel {d!r} outside 0..{DEQUANT_REL_TOL}")
        if not _num(g) or g < 0.0 or g > GEMM_REL_TOL:
            errs.append(f"host gemm_max_rel {g!r} outside 0..{GEMM_REL_TOL}")
        if hp.get("dequant_once") is not True:
            errs.append("host_parity dequant_once must be true")
        if hp.get("repeat_bitwise") is not True:
            errs.append("host_parity repeat_bitwise must be true")
        out = _check_counts("host_parity", hp, "dequant_calls", "gemm_calls")
        if isinstance(out, tuple) and isinstance(out[0], list):
            errs.extend(out[0])
            if out[1] is not None and out[1] < 3:
                errs.append("host_parity matrices must be >=3 (MLP family)")
    outer = rec.get("outer_gpu_gate_receipt")
    if not isinstance(outer, str) or outer != f"{EXPECTED_GATE}--driver-all.json":
        errs.append(f"outer_gpu_gate_receipt missing/invalid: {outer!r}")
    if rec.get("non_exl3_bit_identical") is not True:
        errs.append("non_exl3_bit_identical must be true")
    errs.extend(_check_negctls(rec.get("fail_closed_negctls")))
    real = rec.get("real_lfm3_subset")
    if not isinstance(real, dict) or real.get("ok") is not True:
        errs.append("real_lfm3_subset missing/not ok")
    elif real.get("skipped") is not True:
        d, g = real.get("max_dequant_rel"), real.get("max_gemm_rel")
        if not _num(d) or d < 0.0 or d > DEQUANT_REL_TOL:
            errs.append(f"real subset dequant {d!r} outside 0..1e-3")
        if not _num(g) or g < 0.0 or g > GEMM_REL_TOL:
            errs.append(f"real subset gemm {g!r} outside 0..2e-2")
        mlp = real.get("max_mlp_rel")
        if not _num(mlp) or mlp < 0.0 or mlp > MLP_REL_TOL:
            errs.append(f"real subset mlp {mlp!r} outside 0..2e-2")
        if real.get("repeat_bitwise") is not True:
            errs.append("real subset repeat_bitwise must be true")
        if real.get("non_exl3_bit_identical") is not True:
            errs.append("real subset non_exl3_bit_identical must be true")
        out = _check_counts("real_lfm3_subset", real, "dequant_calls", "gemm_calls")
        if isinstance(out, tuple) and isinstance(out[0], list):
            errs.extend(out[0])
            if out[1] is not None and (out[1] < 1 or out[1] > MAX_MATRICES):
                errs.append(f"real subset matrices {out[1]} outside 1..{MAX_MATRICES}")
            sr = real.get("scheduled_rows")
            if not isinstance(sr, int) or isinstance(sr, bool) or sr < 0 or sr != out[1]:
                errs.append(f"real subset scheduled_rows={sr!r} != matrices={out[1]} (scheduled usage required)")
        seqs = real.get("sequences")
        if not isinstance(seqs, list) or not seqs:
            errs.append("real subset MLP sequences missing")
        else:
            for s in seqs:
                if not isinstance(s, dict) or s.get("ok") is not True or s.get("repeat_bitwise") is not True:
                    errs.append("real subset sequence row invalid")
                r = s.get("mlp_rel") if isinstance(s, dict) else None
                if not _num(r) or r < 0.0 or r > MLP_REL_TOL:
                    errs.append(f"real subset sequence mlp_rel {r!r} outside 0..2e-2")
                c = s.get("chunks") if isinstance(s, dict) else None
                if not isinstance(c, int) or isinstance(c, bool) or c < 1:
                    errs.append("real subset sequence chunks invalid")
                else:
                    for dk in ("dequant_calls", "gemm_calls"):
                        v = s.get(dk) if isinstance(s, dict) else None
                        if not isinstance(v, int) or isinstance(v, bool) or v != 3 * c:
                            errs.append(f"real subset sequence {dk}={v!r} != 3*chunks={3 * c}")
    elif not real.get("reason"):
        errs.append("real subset skipped without reason")
    sw = rec.get("switches")
    if not (isinstance(sw, dict) and sw.get("pass") is True and sw.get("registered") == 852 and
            sw.get("ceiling") == 852):
        errs.append("switches 852==852 gate failed")
    dc = rec.get("doc_citations")
    if not (isinstance(dc, dict) and dc.get("pass") is True):
        errs.append("doc citations gate failed")
    pv = rec.get("prevalidation")
    if not (isinstance(pv, dict) and pv.get("ok") is True and pv.get("admission_ready") is True and
            pv.get("compile_mode") == "full_compile" and _hex64(pv.get("script_sha256"))):
        errs.append("prevalidation full_compile/admission_ready receipt missing/invalid")
    gg = rec.get("gpu_gate_receipt")
    if not (isinstance(gg, dict) and gg.get("exit_code") == 0 and
            isinstance(gg.get("samples_n"), int) and not isinstance(gg.get("samples_n"), bool) and
            gg["samples_n"] >= 1 and
            _num(gg.get("psi_mem_avg10_max")) and 0.0 <= gg["psi_mem_avg10_max"] <= PSI_ABORT and
            _num(gg.get("mem_available_min_gib")) and gg["mem_available_min_gib"] >= MEM_ABORT_GIB):
        errs.append("gpu_gate receipt missing/failing (exit/samples/PSI/mem)")
    return (not errs), errs


def validate_gate_receipt_file(path: pathlib.Path):
    try:
        rec = json.loads(path.read_text())
    except Exception as e:
        return False, [f"missing/unparseable receipt {path}: {e}"], None
    ok, errs = validate_gate_receipt_obj(rec)
    return ok, errs, rec


def parse_prereg_frozen_hashes(path: pathlib.Path = PREREG) -> dict:
    out = {}
    if not path.is_file():
        return out
    for line in path.read_text().splitlines():
        m = re.match(r"\|\s*`([^`]+)`\s*\|\s*`([0-9a-f]{64})`\s*\|", line)
        if m:
            out[m.group(1)] = m.group(2)
    return out


def validate_baseline_hashes(expected: dict, actual: dict):
    errs = []
    for rel in BASELINE_FILES:
        if rel not in expected:
            errs.append(f"PREREG missing frozen hash for {rel}")
        elif actual.get(rel) != expected[rel]:
            errs.append(f"baseline hash drift for {rel}: actual={actual.get(rel)} expected={expected[rel]}")
    return (not errs), errs


def phase_gate(a) -> int:
    path = pathlib.Path(a.receipt) if a.receipt else pathlib.Path(a.gate_out or ".") / \
        "exl3_lfm3_model_attach_receipt.json"
    gate_out = pathlib.Path(a.gate_out) if a.gate_out else path.parent
    try:
        rec = json.loads(path.read_text())
    except Exception as e:
        print(f"GATE FAIL: cannot read receipt {path}: {e}", file=sys.stderr)
        return 1
    errs = []
    gg_ok, gg_msg = validate_gpu_gate_receipt(gate_out / f"{EXPECTED_GATE}--real-lfm3-subset.json")
    if not gg_ok:
        errs.append(gg_msg)
    if rec.get("ok") is not True or rec.get("gate") != EXPECTED_GATE:
        errs.append("receipt ok/gate mismatch")
    rows = rec.get("rows") or []
    selected_n = rec.get("selected_n")
    if not isinstance(selected_n, int) or selected_n < 1 or len(rows) != selected_n:
        errs.append(f"rows count {len(rows)} != selected_n {selected_n}")
    for key, tol in (("max_dequant_rel", DEQUANT_REL_TOL), ("max_gemm_rel", GEMM_REL_TOL),
                     ("max_mlp_rel", MLP_REL_TOL)):
        v = rec.get(key)
        if not _num(v) or v < 0.0 or v > tol:
            errs.append(f"{key} {v!r} outside 0..{tol}")
    if rec.get("non_exl3_bit_identical") is not True or rec.get("repeat_bitwise") is not True:
        errs.append("non_exl3_bit_identical/repeat_bitwise must be true")
    if not all(_num(r.get("dequant_rel")) and 0.0 <= r["dequant_rel"] <= DEQUANT_REL_TOL and
               _num(r.get("gemm_rel")) and 0.0 <= r["gemm_rel"] <= GEMM_REL_TOL and
               r.get("ok") and r.get("repeat_bitwise") and r.get("scheduled") and
               r.get("dequant_calls") == 1 and r.get("gemm_calls") == 1 for r in rows):
        errs.append("row parity/dequant-once/repeat/scheduled checks failed")
    seqs = rec.get("sequences") or []
    if not seqs or not all(_num(s.get("mlp_rel")) and 0.0 <= s["mlp_rel"] <= MLP_REL_TOL and
                           s.get("ok") and s.get("repeat_bitwise") for s in seqs):
        errs.append("MLP sequence parity rows failed")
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


def dry_run_plan() -> dict:
    baseline = {}
    for rel in BASELINE_FILES:
        p = ROOT / rel
        baseline[rel] = sha256_file(p) if p.is_file() else None
    return {
        "card": "1c3dab-lfm3-model-attach",
        "gate": EXPECTED_GATE,
        "status": "rework_rebased_awaiting_cold_review_and_node2_full_compile",
        "baseline_commit": "cee29146e",
        "prereg": str(PREREG),
        "baseline_sha256": baseline,
        "thresholds": THRESHOLDS,
        "runtime_negctls": RUNTIME_NEGCTLS,
        "planted_negctls": PLANTED_NEGCTLS,
        "phases": [
            "build (g++ host attach test + 4 planted negctls + probe; node2 BUILD slot full_compile)",
            "host-parity (LFM3 config parse, dense+expert host wiring, scheduled blobs, MLP/attention parity "
            "dequant<=1e-3/GEMM<=2e-2, repeat bitwise, non-EXL3 bit-identical, runtime negctls)",
            "real-lfm3-subset (conditional existing W1 lfm3_q4.exl3pack only, NO downloads; fixed subset "
            "MLP family + attention family; dequant<=1e-3/GEMM<=2e-2/MLP<=2e-2; scheduled blobs; repeat bitwise)",
            "gate (aggregate receipts + switches 852==852 + doc citations + gpu_gate PSI/mem + report)",
        ],
        "one_command_template": (
            "ssh node2 'timeout --kill-after=5 1800 python3 ~/house/jigs/node2-run.py --mode script --max-jobs 4 "
            "--timeout 1500 -- python3 ~/house/jigs/gpu_gate.py --gate exl3-lfm3-model-attach --phase driver-all "
            "--out ~/scratch/house/node2-gpu-gates -- python3 <NODE2_ROOT>/tools/exl3_lfm3_model_attach_prereg.py "
            "--window-ack <GO-id> --stage all --work /tmp/exl3_lfm3_model_attach_node2 "
            "--gate-out ~/scratch/house/node2-gpu-gates'"
        ),
        "outer_gpu_gate_receipt": "exl3-lfm3-model-attach--driver-all.json",
        "safety": "no downloads/weights; node3 light only; node2 BUILD full-width / MEASURE clean isolation per "
                  "goal-loop; abort on PSI>5 or MemAvailable<2 GiB; teardown /tmp/exl3_lfm3_model_attach_*",
    }


def phase_prevalidate() -> int:
    checks = []
    ok_all = True

    def add(name, ok, detail=""):
        nonlocal ok_all
        checks.append({"name": name, "ok": bool(ok), "detail": detail})
        if not ok:
            ok_all = False
        print(f"{'PASS' if ok else 'FAIL'} {name} {detail}")

    p = subprocess.run([sys.executable, "-m", "py_compile", str(pathlib.Path(__file__).resolve()),
                        str(ROOT / "tools/test_exl3_lfm3_model_attach.py"),
                        str(ROOT / "tools/exl3_lfm3_model_attach_prereg.py"),
                        str(ROOT / "tools/exl3_lfm3_model_attach_prevalidate.py")],
                       cwd=str(ROOT), capture_output=True, text=True)
    add("py_compile", p.returncode == 0, (p.stderr or p.stdout).strip()[-200:] if p.returncode else "")
    p = subprocess.run([sys.executable, "-m", "unittest", str(ROOT / "tools/test_exl3_lfm3_model_attach.py")],
                       cwd=str(ROOT), capture_output=True, text=True, timeout=180)
    combined = (p.stdout or "") + (p.stderr or "")
    add("unittest", p.returncode == 0 and "skipped" not in combined.lower(),
        combined.strip().splitlines()[-1] if combined.strip() else "")
    p = subprocess.run([sys.executable, str(ROOT / "tools/check_switches.py"), "."], cwd=str(ROOT),
                       capture_output=True, text=True, timeout=60)
    add("check_switches_852", p.returncode == 0 and "PASS:" in p.stdout and "852" in p.stdout,
        p.stdout.strip().splitlines()[-1] if p.stdout.strip() else (p.stderr or "")[-200:])
    p = subprocess.run([sys.executable, str(ROOT / "tools/check_doc_citations.py"), str(ROOT)], cwd=str(ROOT),
                       capture_output=True, text=True, timeout=60)
    add("check_doc_citations", p.returncode == 0,
        p.stdout.strip().splitlines()[-1] if p.stdout.strip() else (p.stderr or "")[-200:])
    add("prereg_present", PREREG.is_file() and "1c3dab-lfm3-model-attach" in PREREG.read_text())
    base = {rel: (sha256_file(ROOT / rel) if (ROOT / rel).is_file() else None) for rel in BASELINE_FILES}
    prereg_map = parse_prereg_frozen_hashes(PREREG)
    base_ok, base_errs = validate_baseline_hashes(prereg_map, base)
    plan = dry_run_plan()
    add("baseline_matches_frozen_prereg", base_ok and plan["baseline_sha256"] == base,
        "; ".join(base_errs) if base_errs else "")
    good = {
        "ok": True, "gate": EXPECTED_GATE,
        "model_config": {"model_type": "lfm3", "n_embd": 256, "q_dim": 256, "kv_dim": 128, "n_ff": 256,
                         "num_hidden_layers": 2},
        "host_parity": {"ok": True, "dequant_max_rel": 0.0, "gemm_max_rel": 0.0, "dequant_once": True,
                        "repeat_bitwise": True, "matrices": 3, "chunks": 2, "dequant_calls": 6, "gemm_calls": 6},
        "non_exl3_bit_identical": True,
        "fail_closed_negctls": {
            "ok": True, "all_rc1": True,
            "runtime": [{"name": n, "ok": True} for n in RUNTIME_NEGCTLS],
            "planted": [{"name": n, "rc": 1, "ok": True} for n in PLANTED_NEGCTLS],
        },
        "real_lfm3_subset": {"ok": True, "skipped": True, "reason": "W1 pack absent; no download"},
        "switches": {"pass": True, "registered": 852, "ceiling": 852},
        "doc_citations": {"pass": True},
        "prevalidation": {"ok": True, "admission_ready": True, "compile_mode": "full_compile",
                          "script_sha256": "0" * 64},
        "gpu_gate_receipt": {"exit_code": 0, "samples_n": 2, "psi_mem_avg10_max": 0.1,
                             "mem_available_min_gib": 50.0},
        "outer_gpu_gate_receipt": "exl3-lfm3-model-attach--driver-all.json",
    }
    ok_good, errs = validate_gate_receipt_obj(good)
    add("synthetic_receipt_roundtrip_falsy_zero_valid", ok_good, "; ".join(errs))
    real_present = dict(good)
    real_present["real_lfm3_subset"] = {
        "ok": True, "skipped": False, "max_dequant_rel": 0.0, "max_gemm_rel": 0.0, "max_mlp_rel": 0.0,
        "repeat_bitwise": True, "non_exl3_bit_identical": True, "matrices": 7, "chunks": 1,
        "dequant_calls": 7, "gemm_calls": 7, "scheduled_rows": 7,
        "sequences": [{"layer": 0, "ok": True, "repeat_bitwise": True, "mlp_rel": 0.0, "chunks": 2,
                               "dequant_calls": 6, "gemm_calls": 6}],
    }
    add("real_subset_present_valid", validate_gate_receipt_obj(real_present)[0])
    for mutate in (
        lambda d: d.update(ok=False),
        lambda d: d.update(gate="other"),
        lambda d: d.update(non_exl3_bit_identical=False),
        lambda d: d["host_parity"].update(dequant_max_rel=0.002),
        lambda d: d["host_parity"].update(gemm_max_rel=0.03),
        lambda d: d["host_parity"].update(repeat_bitwise=False),
        lambda d: d["host_parity"].update(dequant_calls=5),
        lambda d: d["fail_closed_negctls"]["runtime"].pop(),
        lambda d: d["fail_closed_negctls"]["planted"][0].update(rc=0),
        lambda d: d["real_lfm3_subset"].update(reason=""),
        lambda d: d.update(real_lfm3_subset={**real_present["real_lfm3_subset"], "max_dequant_rel": 0.002}),
        lambda d: d.update(real_lfm3_subset={**real_present["real_lfm3_subset"], "dequant_calls": 6}),
        lambda d: d.update(real_lfm3_subset={**real_present["real_lfm3_subset"], "sequences": []}),
        lambda d: d["switches"].update(registered=851),
        lambda d: d["doc_citations"].update({"pass": False}),
        lambda d: d["prevalidation"].update(admission_ready=False),
        lambda d: d["gpu_gate_receipt"].update(psi_mem_avg10_max=6.0),
        lambda d: d.pop("outer_gpu_gate_receipt"),
        lambda d: d.update(outer_gpu_gate_receipt="wrong.json"),
        lambda d: d["host_parity"].update(dequant_max_rel=float("nan")),
        lambda d: d["host_parity"].update(dequant_max_rel=-0.001),
        lambda d: d["host_parity"].update(gemm_max_rel=float("inf")),
        lambda d: d["gpu_gate_receipt"].update(psi_mem_avg10_max=-1.0),
        lambda d: d["gpu_gate_receipt"].update(psi_mem_avg10_max=float("nan")),
        lambda d: d.update(real_lfm3_subset={**real_present["real_lfm3_subset"], "scheduled_rows": None}),
        lambda d: d.update(real_lfm3_subset={**real_present["real_lfm3_subset"], "scheduled_rows": 6}),
    ):
        import copy
        d = copy.deepcopy(good)
        mutate(d)
        add("negctl_" + str(len(checks)), validate_gate_receipt_obj(d)[0] is False)
    script_sha = sha256_file(pathlib.Path(__file__).resolve())
    rec = {
        "kind": "exl3-lfm3-model-attach-prevalidation",
        "validator_version": VALIDATOR_VERSION,
        "utc": now_z(), "host": os.uname().nodename, "root": str(ROOT),
        "script_sha256": script_sha,
        "checks": checks, "ok": ok_all,
        "compile_mode": "lightweight_node3_prevalidation",
        "admission_ready": False,
        "requires_full_compile_for_admission": True,
    }
    out_path = pathlib.Path(os.path.expanduser(
        f"~/scratch/unbiased-halo/1c3dab-lfm3-model-attach/prevalidation/{script_sha}.json"))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(rec, indent=1, sort_keys=True, allow_nan=False) + "\n")
    print(f"prevalidate ok={ok_all} receipt={out_path}")
    return 0 if ok_all else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase", choices=["select", "parity", "gate", "dry-run", "prevalidate"], default="dry-run")
    ap.add_argument("--pack", default="", help="canonical lfm3_q4.exl3pack (default: node2 W1 stage path list)")
    ap.add_argument("--probe", default=str(ROOT / "exl3_lfm3_model_attach_probe"))
    ap.add_argument("--workdir", default="")
    ap.add_argument("--gate-out", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--receipt", default="")
    ap.add_argument("--rows", type=int, default=2)
    ap.add_argument("--chunks", type=int, default=2)
    a = ap.parse_args()
    if a.phase == "dry-run":
        pack = pathlib.Path(a.pack) if a.pack else resolve_default_pack()
        plan = dry_run_plan()
        plan.update({"phase": "dry-run", "default_pack": str(pack), "pack_present": pack.is_file(),
                     "default_pack_candidates": DEFAULT_PACK_CANDIDATES})
        if a.pack and pack.is_file():
            try:
                sub = select_subset(pack)
                sub2 = select_subset(pack)
                plan["selection_probe"] = {
                    "ok": sub["matrices"] == sub2["matrices"] and sub["pack_sha256"] == sub2["pack_sha256"],
                    "pack": str(pack), "selected_layers": sub["selected_layers"],
                    "matrices": [m["name"] for m in sub["matrices"]],
                    "selected_elems": sub["selected_elems"], "mlp_layer": sub["mlp_layer"],
                    "attn_layer": sub["attn_layer"], "model_config": sub["model_config"],
                    "expert_layouts_present": sub["expert_layouts_present"],
                    "bf16_dense_probe": sub.get("bf16_dense_probe"),
                }
            except Exception as e:
                plan["selection_probe"] = {"ok": False, "error": str(e)}
        print(json.dumps(plan, indent=1, sort_keys=True))
        return 0
    if a.phase == "prevalidate":
        return phase_prevalidate()
    if a.phase == "select":
        return phase_select(a)
    if a.phase == "parity":
        if not a.workdir and not a.gate_out:
            a.gate_out = "."
        return phase_parity(a)
    return phase_gate(a)


if __name__ == "__main__":
    sys.exit(main())
