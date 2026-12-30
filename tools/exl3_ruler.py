#!/usr/bin/env python3
"""Frozen LFM3 EXL3 verification ruler: score, compare (mean/p99 KL, top-1, PPL), and gate evaluator.

Frozen ids: data/quant_quality/v1_lfm3/set.ids.json (5 segments x 1,000 LFM3 tokens = 4,995 next-token positions:
positions 0..998 predict tokens 1..999 per segment, the same convention as tools/quant_quality.py / QUANTS.md).

  score   --model DIR --ids IDS.json --out RUN.jsonl [--backend exllamav3] [--device cuda:0]
          Writes a meta line + one JSON row per position (target logp, argmax, top-64 id/logp, finite flag).
          --dry-run validates ids and prints the planned run without importing torch/exllamav3.
  compare --ref REF.jsonl --run RUN.jsonl --report REPORT.json [--mode primary|descriptive|ladder]
          Metrics per segment and overall: top-1 agreement, mean/median/p99 KL(ref || run) over ref's top-64
          (renormalized; a token run does not list gets run's 64th logp), PPL under ref and run, PPL ratio.
          P1 gate (primary mode): mean KL <= 0.08, top-1 >= 90%, PPL ratio <= 1.03. Ladder/descriptive: report only.
          Refuses mixed rulers (ids sha256 / target mismatch).
  reload  --model DIR --out reload.json
          Two fresh in-process model loads on a 64-position frozen probe; writes nested metrics; P0 reload artifact.
  gates   --dir ARTIFACT_DIR
          Evaluates G0a (probe.json), G0b (hf_validate.json), G0c (parity.json), P0/P1 (compare.json) and P0 reload
          determinism (reload.json REQUIRED, fail-closed). Writes gates.json and exits nonzero if any gate fails.

No GPU/network work happens unless score is invoked on a real model in the G1/G2 environment.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import sys
from datetime import datetime, timezone

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

DEFAULT_IDS = ROOT / "data" / "quant_quality" / "v1_lfm3" / "set.ids.json"
SEGMENTS = ["code", "docs", "english", "multilingual", "agent"]
TOPK = 64
EXPECTED_POSITIONS = 4995
FROZEN_IDS_SHA256 = "0bad68ad9d77c8edf19d46b4cdc6bd4d57ea12ff875473388cf5c1d3a2df40c8"
FROZEN_VERSION = "v1_lfm3"
FROZEN_SOURCE_TEXT_SHA256 = {
    "code": "771c273db1143780056f5fe02083114d305380578407095acf9ee08cacf3a10c",
    "docs": "ccc3b5154a1e42d5f7b0722cf115cc517ff00d5694c093795f9f63e9119a47e1",
    "english": "4672c132cf32da85dcfccf366517b56e8b1383884650e35da3a336a2a10419ef",
    "multilingual": "36d84363d86cebed04412309d94b696d6cffb1c56af1b25411e7fb6d7dbb0e69",
    "agent": "6fca56b41ecf5ef3b2ddec29b3d19633e2b9df18f1a21795911a00b8c7fa0206",
}
P1_GATES = {"mean_kl_max": 0.08, "top1_min": 0.90, "ppl_ratio_max": 1.03}
RELOAD_KL_MAX = 1e-5


class RulerError(Exception):
    pass


def _sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------ scoring
def score_run(backend, ids_payload: dict, ids_path: pathlib.Path, out_path: pathlib.Path,
              topk: int = TOPK, segments: list[str] | None = None, limit_segments: int | None = None) -> dict:
    segs = [s for s in ids_payload["segments"] if not segments or s["name"] in segments]
    if limit_segments is not None:
        segs = segs[:limit_segments]
    meta = {
        "type": "meta",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "ids_file": str(ids_path),
        "ids_sha256": _sha256_file(ids_path),
        "ids_version": ids_payload.get("version"),
        "source_set": ids_payload.get("source_set"),
        "source_text_sha256": ids_payload.get("source_text_sha256"),
        "segments": [s["name"] for s in segs],
        "topk": topk,
        "backend": backend.info(),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    finite_count = 0
    with open(out_path, "w", encoding="utf-8") as out:
        out.write(json.dumps(meta) + "\n")
        for s in segs:
            ids = s["ids"]
            if len(ids) > 10000:
                raise RulerError(f"segment {s['name']} has {len(ids)} ids; expected <= 10000")
            for row in backend.score_segment(s["name"], ids, topk=topk):
                row = {"type": "pos", **row}
                if row.get("finite"):
                    finite_count += 1
                out.write(json.dumps(row) + "\n")
                count += 1
    meta["positions"] = count
    meta["finite_positions"] = finite_count
    return meta


def cmd_score(a) -> int:
    ids_path = pathlib.Path(a.ids)
    payload = json.loads(ids_path.read_text())
    if not payload.get("roundtrip_exact"):
        raise RulerError("ids file is not marked roundtrip_exact")
    if a.dry_run:
        segs = [s for s in payload["segments"] if not a.segments or s["name"] in a.segments]
        if a.limit_segments is not None:
            segs = segs[:a.limit_segments]
        print(json.dumps({
            "dry_run": True, "ids": str(ids_path), "ids_sha256": _sha256_file(ids_path),
            "model": a.model, "backend": a.backend, "device": a.device, "attn_mode": a.attn_mode,
            "out": a.out, "segments": [s["name"] for s in segs],
            "positions": sum(len(s["ids"]) - 1 for s in segs), "topk": TOPK,
            "note": "requires G1 venv (torch + pinned exllamav3); no model loaded in dry-run",
        }, indent=2))
        return 0
    if a.backend != "exllamav3":
        raise RulerError(f"score supports backend exllamav3 in CLI, got {a.backend!r} (tests use NumpyForwardBackend)")
    import exl3_backends as B
    try:
        be = B.ExlamaV3Backend(a.model, device=a.device, attn_mode=a.attn_mode, chunk_rows=a.chunk_rows)
    except B.BackendError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    try:
        meta = score_run(be, payload, ids_path, pathlib.Path(a.out), topk=TOPK,
                         segments=a.segments, limit_segments=a.limit_segments)
    finally:
        be.unload()
    (pathlib.Path(a.out).with_suffix(".meta.json")).write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote {a.out}: {meta['positions']} positions ({meta['finite_positions']} finite)")
    return 0


# ------------------------------------------------------------------------------------------------ compare
def read_jsonl(path: pathlib.Path) -> tuple[dict, dict[tuple[str, int], dict]]:
    meta = None
    rows = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if obj.get("type") == "meta":
                meta = obj
            elif obj.get("type") == "pos":
                key = (obj["seg"], int(obj["i"]))
                if key in rows:
                    raise RulerError(f"{path}: duplicate position {key}")
                rows[key] = obj
    if meta is None:
        raise RulerError(f"{path}: no meta line")
    return meta, rows


def _metrics_for(keys, ref_rows, run_rows):
    kls = []
    agree = 0
    ref_lp = 0.0
    run_lp = 0.0
    n = 0
    finite_all = True
    target_mismatch = 0
    for k in keys:
        r, q = ref_rows[k], run_rows[k]
        if int(r["target"]) != int(q["target"]):
            target_mismatch += 1
            continue
        if not (r.get("finite") and q.get("finite")):
            finite_all = False
            continue
        if int(r["argmax"]) == int(q["argmax"]):
            agree += 1
        rl = float(r["target_logp"])
        ql = float(q["target_logp"])
        ref_lp += rl
        run_lp += ql
        # KL(ref || run) over ref's top-64, both renormalized to that set; missing run token gets run's 64th logp
        rtop = r["topk"]
        if len(rtop) < TOPK:
            raise RulerError(f"ref {k}: topk has {len(rtop)} entries < {TOPK}")
        qmap = {int(t): float(v) for t, v in q["topk"]}
        if not qmap:
            finite_all = False
            continue
        # run topk sorted descending; 64th is the last value
        qmin = min(qmap.values())
        ids_r = [int(t) for t, _ in rtop]
        lpr = [float(v) for _, v in rtop]
        lpq = [qmap.get(t, qmin) for t in ids_r]
        m_r = max(lpr)
        lse_r = m_r + math.log(sum(math.exp(v - m_r) for v in lpr))
        m_q = max(lpq)
        lse_q = m_q + math.log(sum(math.exp(v - m_q) for v in lpq))
        kl = 0.0
        for a_, b_ in zip(lpr, lpq):
            pr = math.exp(a_ - lse_r)
            lr = a_ - lse_r
            lq = b_ - lse_q
            kl += pr * (lr - lq)
        kls.append(max(kl, 0.0))
        n += 1
    kls_sorted = sorted(kls)
    def pct(v):
        if not kls_sorted:
            return None
        i = min(len(kls_sorted) - 1, max(0, int(math.ceil(v * len(kls_sorted))) - 1))
        return kls_sorted[i]
    ppl_ref = math.exp(-ref_lp / n) if n else None
    ppl_run = math.exp(-run_lp / n) if n else None
    return {
        "positions": n, "finite_all": finite_all, "target_mismatch": target_mismatch,
        "top1_agreement": (agree / n) if n else None,
        "mean_kl": (sum(kls) / n) if n else None,
        "median_kl": sorted(kls)[len(kls) // 2] if kls else None,
        "p99_kl": pct(0.99), "max_kl": max(kls) if kls else None,
        "ppl_ref": ppl_ref, "ppl_run": ppl_run,
        "ppl_ratio": (ppl_run / ppl_ref) if (ppl_ref and ppl_run is not None) else None,
    }


def compare_runs(ref_path: pathlib.Path, run_path: pathlib.Path) -> dict:
    rm, rr = read_jsonl(ref_path)
    qm, qr = read_jsonl(run_path)
    issues = []
    if rm.get("ids_sha256") != qm.get("ids_sha256"):
        issues.append("ids_sha256 differs between ref and run (mixed rulers refused)")
    for label, meta in (("ref", rm), ("run", qm)):
        if meta.get("ids_sha256") != FROZEN_IDS_SHA256:
            issues.append(f"{label}: ids_sha256 {meta.get('ids_sha256')!r} != frozen {FROZEN_IDS_SHA256}")
        if meta.get("ids_version") != FROZEN_VERSION:
            issues.append(f"{label}: ids_version {meta.get('ids_version')!r} != frozen {FROZEN_VERSION}")
        if meta.get("segments") != SEGMENTS:
            issues.append(f"{label}: segments {meta.get('segments')!r} != frozen {SEGMENTS}")
        if meta.get("source_text_sha256") != FROZEN_SOURCE_TEXT_SHA256:
            issues.append(f"{label}: source_text_sha256 differs from frozen source hashes")
    if rm.get("topk") != qm.get("topk") or int(rm.get("topk", 0)) < TOPK:
        issues.append(f"topk mismatch/too small: ref {rm.get('topk')} run {qm.get('topk')}")
    short_ref = sum(1 for row in rr.values() if len(row.get("topk") or []) < TOPK)
    short_run = sum(1 for row in qr.values() if len(row.get("topk") or []) < TOPK)
    if short_ref:
        issues.append(f"{short_ref} ref positions have topk < {TOPK}")
    if short_run:
        issues.append(f"{short_run} run positions have topk < {TOPK}")
    keys = sorted(set(rr) | set(qr), key=lambda k: (SEGMENTS.index(k[0]) if k[0] in SEGMENTS else 99, k[1]))
    missing_ref = [k for k in keys if k not in rr]
    missing_run = [k for k in keys if k not in qr]
    if missing_ref:
        issues.append(f"{len(missing_ref)} positions missing from ref")
    if missing_run:
        issues.append(f"{len(missing_run)} positions missing from run")
    common = [k for k in keys if k in rr and k in qr]
    segs = sorted({k[0] for k in common}, key=lambda x: SEGMENTS.index(x) if x in SEGMENTS else 99)
    per_seg = {s: _metrics_for([k for k in common if k[0] == s], rr, qr) for s in segs}
    overall = _metrics_for(common, rr, qr)
    # determinism/reload compare (same model twice): exact rows comparison flag
    return {
        "ref": str(ref_path), "run": str(run_path), "ref_meta": rm, "run_meta": qm,
        "issues": issues, "positions_total": len(common),
        "finite_all": overall["finite_all"] and not any(
            not rr[k].get("finite") or not qr[k].get("finite") for k in common),
        "target_mismatch": overall["target_mismatch"],
        "metrics": overall, "segments": per_seg,
        "topk": TOPK,
    }


def evaluate_p1(metrics: dict, mode: str) -> dict:
    """Threshold checks are ALWAYS evaluated; `ok` reports actual threshold outcome for every mode.
    `enforced` is true only in primary mode (the 4.0bpw gate); descriptive/ladder report outcomes without
    failing the compare exit code, but the artifacts gate still requires a primary enforced P1 pass."""
    checks = {
        "mean_kl": {"value": metrics.get("mean_kl"), "max": P1_GATES["mean_kl_max"],
                    "ok": metrics.get("mean_kl") is not None
                    and metrics["mean_kl"] <= P1_GATES["mean_kl_max"]},
        "top1_agreement": {"value": metrics.get("top1_agreement"), "min": P1_GATES["top1_min"],
                           "ok": metrics.get("top1_agreement") is not None
                           and metrics["top1_agreement"] >= P1_GATES["top1_min"]},
        "ppl_ratio": {"value": metrics.get("ppl_ratio"), "max": P1_GATES["ppl_ratio_max"],
                      "ok": metrics.get("ppl_ratio") is not None
                      and metrics["ppl_ratio"] <= P1_GATES["ppl_ratio_max"]},
    }
    enforced = mode == "primary"
    thresholds_ok = all(c["ok"] for c in checks.values())
    return {"mode": mode, "enforced": enforced, "checks": checks, "ok": thresholds_ok}


def cmd_compare(a) -> int:
    rep = compare_runs(pathlib.Path(a.ref), pathlib.Path(a.run))
    rep["mode"] = a.mode
    m = rep["metrics"]
    full_ruler = rep["positions_total"] == EXPECTED_POSITIONS and rep["target_mismatch"] == 0 and not rep["issues"]
    gates = {
        "P0_finite_and_complete": {
            "finite_all": bool(rep["finite_all"]),
            "positions_total": rep["positions_total"],
            "expected_positions": EXPECTED_POSITIONS,
            "full_ruler_complete": rep["positions_total"] == EXPECTED_POSITIONS,
            "target_mismatch_zero": rep["target_mismatch"] == 0,
            "no_issues": not rep["issues"],
            "ok": bool(rep["finite_all"] and full_ruler),
        },
        "P1_quality": evaluate_p1(m, a.mode),
    }
    rep["gates"] = gates
    if a.report:
        jp = pathlib.Path(a.report)
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(json.dumps(rep, indent=2) + "\n")
    print(json.dumps({"mode": a.mode, "positions": rep["positions_total"], "metrics": m,
                      "gates": gates, "issues": rep["issues"]}, indent=2))
    if rep["issues"]:
        return 2
    if not gates["P0_finite_and_complete"]["ok"]:
        return 1
    if a.mode == "primary" and not gates["P1_quality"]["ok"]:
        return 1
    return 0


# ------------------------------------------------------------------------------------------------ gates
def _load_json(path: pathlib.Path):
    return json.loads(path.read_text()) if path.exists() else None


def evaluate_artifacts(d: pathlib.Path) -> dict:
    d = pathlib.Path(d)
    gates: dict = {}
    probe = _load_json(d / "probe.json")
    if probe is None:
        gates["G0a_source_lossless"] = {"ok": False, "reason": "probe.json missing"}
    else:
        types = probe.get("tensor_types", {})
        ok = (not probe.get("issues") and set(types) <= {"BF16", "F32"}
              and probe.get("file_bytes", -1) - probe.get("data_start", 0) == probe.get("total_tensor_bytes"))
        gates["G0a_source_lossless"] = {"ok": bool(ok), "issues": probe.get("issues"),
                                        "tensor_types": types}
    hv = _load_json(d / "hf_validate.json")
    if hv is None:
        gates["G0b_hf_byte_match"] = {"ok": False, "reason": "hf_validate.json missing"}
    else:
        hashed = hv.get("hashed_tensors")   # required: no fallback (forged missing field must fail closed)
        mism_count = hv.get("hash_mismatch_count")
        mism_list = hv.get("hash_mismatches")
        issues_ok = hv.get("issues") == []
        okb = bool(hv.get("ok") is True and hv.get("hashes_verified") is True
                   and hv.get("checked_tensors") == 287 and hashed == 287
                   and isinstance(mism_count, int) and mism_count == 0
                   and isinstance(mism_list, list) and len(mism_list) == 0
                   and issues_ok)
        gates["G0b_hf_byte_match"] = {
            "ok": okb, "ok_field": hv.get("ok"), "hashes_verified": hv.get("hashes_verified"),
            "checked_tensors": hv.get("checked_tensors"), "hashed_tensors": hashed,
            "hash_mismatch_count": mism_count, "hash_mismatches_len": len(mism_list) if isinstance(mism_list, list) else None,
            "issues": hv.get("issues"), "tokenizer_check": hv.get("tokenizer_check"),
        }
    par = _load_json(d / "parity.json")
    if par is None:
        gates["G0c_internal_decoder_parity"] = {"ok": False, "reason": "parity.json missing"}
    else:
        rows_ok = bool(par.get("rows")) and all(r.get("ok") is True for r in par.get("rows", []))
        gates["G0c_internal_decoder_parity"] = {
            "ok": bool(par.get("ok") is True and par.get("negctl", {}).get("ok") is True and rows_ok),
            "tier": par.get("tier"), "scope": par.get("scope"),
            "rows": len(par.get("rows", [])), "negctl": par.get("negctl"),
        }
    comp = _load_json(d / "compare.json")
    if comp is None:
        gates["P0_P1_compare"] = {"ok": False, "reason": "compare.json missing"}
        gates["P0_finite_and_complete"] = {"ok": False, "reason": "compare.json missing"}
        gates["P1_quality"] = {"ok": False, "reason": "compare.json missing"}
    else:
        cg = comp.get("gates", {}) if isinstance(comp.get("gates"), dict) else {}
        p0 = cg.get("P0_finite_and_complete", {}) if isinstance(cg.get("P0_finite_and_complete"), dict) else {}
        p1 = cg.get("P1_quality", {}) if isinstance(cg.get("P1_quality"), dict) else {}
        metrics = comp.get("metrics", {}) if isinstance(comp.get("metrics"), dict) else {}
        # Recompute P0 from raw compare fields, not trusting stored p0.ok alone
        p0_re_ok = bool(comp.get("positions_total") == EXPECTED_POSITIONS
                        and comp.get("positions_total", 0) == EXPECTED_POSITIONS
                        and comp.get("finite_all") is True
                        and comp.get("target_mismatch") == 0
                        and not comp.get("issues"))
        gates["P0_finite_and_complete"] = {
            "ok": bool(p0.get("ok") is True and p0_re_ok),
            "recomputed_ok": p0_re_ok, "stored_ok": p0.get("ok"),
            "positions_total": comp.get("positions_total"),
            "expected_positions": EXPECTED_POSITIONS,
            "finite_all": comp.get("finite_all"), "target_mismatch": comp.get("target_mismatch"),
            "issues": comp.get("issues"),
        }
        # Recompute P1 thresholds from raw metrics; artifacts gate requires primary mode + enforced + pass
        p1_re = evaluate_p1(metrics, "primary")
        p1_ok = bool(p1.get("mode") == "primary" and p1.get("enforced") is True
                     and p1.get("ok") is True and p1_re.get("ok") is True
                     and p1_re.get("enforced") is True)
        gates["P1_quality"] = {
            "ok": p1_ok, "recomputed": p1_re, "stored_mode": p1.get("mode"),
            "stored_enforced": p1.get("enforced"), "stored_ok": p1.get("ok"),
            "metrics": {k: metrics.get(k) for k in ("mean_kl", "top1_agreement", "ppl_ratio")},
        }
    rel = _load_json(d / "reload.json")
    if rel is None:
        gates["P0_reload_determinism"] = {"ok": False, "reason": "reload.json missing (run tools/exl3_ruler.py reload)"}
    else:
        rm = rel.get("metrics", {}) if isinstance(rel.get("metrics"), dict) else {}
        mk = rm.get("mean_kl")
        ml = rm.get("max_logp_delta")
        ok = bool(rel.get("ok") is True and rel.get("ids_sha256") == FROZEN_IDS_SHA256
                  and rm.get("positions", 0) > 0 and rm.get("finite_all") is True
                  and rm.get("target_mismatch") == 0
                  and mk is not None and mk <= RELOAD_KL_MAX
                  and rm.get("top1_agreement") == 1.0
                  and ml is not None and ml <= RELOAD_KL_MAX)
        gates["P0_reload_determinism"] = {"ok": ok, "stored_ok": rel.get("ok"), "metrics": rm,
                                          "ids_sha256": rel.get("ids_sha256")}
    required = ["G0a_source_lossless", "G0b_hf_byte_match", "G0c_internal_decoder_parity",
                "P0_finite_and_complete", "P1_quality", "P0_reload_determinism"]
    failed = [k for k in required if not gates.get(k, {}).get("ok")]
    return {"ok": not failed, "failed": failed, "gates": gates,
            "note": "G0c is internal UH CPU kernel vs numpy reference (not ExLlamaV3 external); "
                    "P1 is provisional 4.0bpw-vs-BF16 gate, no external-pack parity claim; "
                    "P0 includes full 4995-position ruler completeness and reload determinism"}

def m0_finite(ka, kb, keys):
    return bool(keys) and all(ka[k].get("finite") and kb[k].get("finite") for k in keys)


def compare_reload_rows(rows_a: list[dict], rows_b: list[dict]) -> dict:
    """Exact/tolerance determinism check for two fresh loads scored on the same probe positions."""
    ka = {(r["seg"], int(r["i"])): r for r in rows_a}
    kb = {(r["seg"], int(r["i"])): r for r in rows_b}
    keys = sorted(set(ka) | set(kb))
    finite_all = bool(keys) and all(ka.get(k, {}).get("finite") and kb.get(k, {}).get("finite") for k in keys)
    if not finite_all or any(k not in ka or k not in kb for k in keys):
        return {"ok": False, "positions": len(keys), "finite_all": False,
                "top1_agreement": None, "mean_kl": None, "max_logp_delta": None,
                "reason": "missing or non-finite positions"}
    target_mismatch = sum(1 for k in keys if int(ka[k]["target"]) != int(kb[k]["target"]))
    if target_mismatch:
        return {"ok": False, "positions": len(keys), "finite_all": m0_finite(ka, kb, keys),
                "top1_agreement": None, "mean_kl": None, "max_logp_delta": None,
                "target_mismatch": target_mismatch, "reason": "target token mismatch between loads"}
    agree = sum(1 for k in keys if int(ka[k]["argmax"]) == int(kb[k]["argmax"]))
    deltas = [abs(float(ka[k]["target_logp"]) - float(kb[k]["target_logp"])) for k in keys]
    m = _metrics_for(keys, ka, kb)
    return {"ok": bool(m["finite_all"] and m["top1_agreement"] == 1.0
                       and m["mean_kl"] is not None and m["mean_kl"] <= RELOAD_KL_MAX
                       and max(deltas) <= RELOAD_KL_MAX),
            "positions": len(keys), "finite_all": m["finite_all"], "target_mismatch": 0,
            "top1_agreement": agree / len(keys), "mean_kl": m["mean_kl"],
            "max_logp_delta": max(deltas), "ppl_ratio": m["ppl_ratio"]}


def cmd_reload(a) -> int:
    ids_path = pathlib.Path(a.ids)
    payload = json.loads(ids_path.read_text())
    seg = next((s for s in payload["segments"] if not a.segment or s["name"] == a.segment), None)
    if seg is None:
        raise RulerError(f"segment {a.segment!r} not in ids")
    ids = list(seg["ids"][:min(len(seg["ids"]), a.positions + 1)])
    npos = len(ids) - 1
    if a.dry_run:
        print(json.dumps({"dry_run": True, "model": a.model, "segment": seg["name"],
                          "ids": ids, "positions": npos, "out": a.out,
                          "note": "two fresh in-process loads (fresh Model.from_config/load/unload each; not separate "
                                  "processes); requires G1 venv"}, indent=2))
        return 0
    if a.backend != "exllamav3":
        raise RulerError("reload supports backend exllamav3 in CLI")
    import exl3_backends as B

    def _run_once():
        try:
            be = B.ExlamaV3Backend(a.model, device=a.device, attn_mode=a.attn_mode, chunk_rows=a.chunk_rows)
        except B.BackendError as e:
            raise RulerError(str(e)) from None
        try:
            return list(be.score_segment(seg["name"], ids, topk=TOPK))
        finally:
            be.unload()

    rows_a = _run_once()
    rows_b = _run_once()
    metrics = compare_reload_rows(rows_a, rows_b)
    doc = {
        "ok": metrics["ok"],
        "metrics": metrics,
        "ref": "load1", "run": "load2", "model": a.model, "segment": seg["name"],
        "loads": "two fresh in-process loads (fresh Model.from_config/load/unload each; not separate processes)",
        "ids_sha256": _sha256_file(ids_path),
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=2) + "\n")
    print(json.dumps(doc, indent=2))
    return 0 if doc["ok"] else 1

def cmd_gates(a) -> int:
    rep = evaluate_artifacts(pathlib.Path(a.dir))
    out = pathlib.Path(a.dir) / "gates.json"
    out.write_text(json.dumps(rep, indent=2) + "\n")
    print(json.dumps(rep, indent=2))
    return 0 if rep["ok"] else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("--backend", default="exllamav3")
    s.add_argument("--model", required=True)
    s.add_argument("--ids", default=str(DEFAULT_IDS))
    s.add_argument("--out", required=True)
    s.add_argument("--device", default="cuda:0")
    s.add_argument("--attn-mode", default="flash_attn_nc")
    s.add_argument("--chunk-rows", type=int, default=8)
    s.add_argument("--segments", nargs="*")
    s.add_argument("--limit-segments", type=int)
    s.add_argument("--dry-run", action="store_true")
    s.set_defaults(fn=cmd_score)
    c = sub.add_parser("compare")
    c.add_argument("--ref", required=True)
    c.add_argument("--run", required=True)
    c.add_argument("--report")
    c.add_argument("--mode", choices=["primary", "descriptive", "ladder"], default="primary")
    c.set_defaults(fn=cmd_compare)
    g = sub.add_parser("gates")
    g.add_argument("--dir", required=True)
    g.set_defaults(fn=cmd_gates)
    r = sub.add_parser("reload")
    r.add_argument("--backend", default="exllamav3")
    r.add_argument("--model", required=True)
    r.add_argument("--ids", default=str(DEFAULT_IDS))
    r.add_argument("--segment", default="code")
    r.add_argument("--positions", type=int, default=64)
    r.add_argument("--out", required=True)
    r.add_argument("--device", default="cuda:0")
    r.add_argument("--attn-mode", default="flash_attn_nc")
    r.add_argument("--chunk-rows", type=int, default=8)
    r.add_argument("--dry-run", action="store_true")
    r.set_defaults(fn=cmd_reload)
    a = ap.parse_args()
    try:
        return a.fn(a)
    except RulerError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
