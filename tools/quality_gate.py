#!/usr/bin/env python3
"""Host-side output-quality and parity gate for UnbiasedHalo result JSONs.

Policy (operator directive 2026-12-30; see docs/CHECKPOINT_GATE.md):

  * Cross-engine exact greedy token parity is INFORMATIONAL. It is reported with
    the first divergence index and, when the results carry it, the top-2
    logprob margin at the divergence. It never fails the gate.
  * Output quality is gated on KLD / top-1 non-degradation of the candidate
    against the baseline arm. The default is strict: candidate mean KLD may not
    exceed baseline mean KLD and candidate top-1 may not drop below baseline
    top-1, overall or on any matching per-prompt/per-segment entry. There is no
    default relaxation and no KLD-degrading option is permitted as a default.
  * Same-engine determinism is a hard requirement: repeated runs of the same
    engine and identical configuration must produce identical greedy tokens.
    Missing determinism evidence fails closed.

The script accepts the existing card result schemas as well as new ones:
  * 869763 `gate-summary.json` style (`kld` + `greedy_token_parity`)
  * `summary.json` kld-greedy style (`kld_overall` + `greedy_token_parity`)
  * new schema (`quality`/`baseline`, `same_engine_determinism`,
    `cross_engine_greedy_parity` with optional per-token margins)
Unknown fields are ignored, so older result files remain parseable.

Usage:
    python3 tools/quality_gate.py RESULTS.json [--baseline BASELINE.json]
        [--out REPORT.json] [--near-tie-nats 0.5]
    python3 tools/quality_gate.py --selftest

Exit codes: 0 PASS, 1 RED/fail (quality degradation or determinism failure),
2 setup/usage error (bad JSON, missing file).
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
from typing import Any

POLICY_NAME = "ctmar-2026-12-30-output-quality-gate"
DEFAULT_NEAR_TIE_NATS = 0.5


def _finite_num(val: Any) -> float | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def _metrics_from_mapping(obj: Any) -> dict[str, float] | None:
    if not isinstance(obj, dict):
        return None
    kld = _finite_num(obj.get("mean_kld", obj.get("kld_mean", obj.get("kl"))))
    top1 = _finite_num(obj.get("top1_agree_pct", obj.get("top1_pct", obj.get("top1"))))
    if kld is None and top1 is None:
        return None
    out: dict[str, float] = {}
    if kld is not None:
        out["mean_kld"] = kld
    if top1 is not None:
        # Normalize fractional top1 (0..1) to percent when the field name was fractional.
        if "top1" in obj and "top1_agree_pct" not in obj and "top1_pct" not in obj and top1 <= 1.0:
            top1 *= 100.0
        out["top1_agree_pct"] = top1
    return out


def extract_quality(doc: dict[str, Any]) -> dict[str, Any] | None:
    """Return {overall: {mean_kld, top1_agree_pct}, groups: {name: {...}}} or None."""
    candidates = []
    for key in ("quality", "kld", "kld_overall", "candidate_kld", "candidate"):
        if key in doc:
            candidates.append(doc.get(key))
    overall: dict[str, float] | None = None
    groups: dict[str, dict[str, float]] = {}
    for obj in candidates:
        if not isinstance(obj, dict):
            continue
        m = _metrics_from_mapping(obj)
        if m and overall is None:
            overall = m
        for group_key in ("per_prompt", "per_segment", "segments", "buckets", "prompts"):
            sub = obj.get(group_key)
            if isinstance(sub, dict):
                for name, entry in sub.items():
                    gm = _metrics_from_mapping(entry)
                    if gm:
                        groups[str(name)] = gm
    if overall is None and groups:
        # Some schemas (e.g. kld_bench buckets) put the overall row inside the group map.
        if "overall" in groups:
            overall = groups["overall"]
    if overall is None and not groups:
        return None
    return {"overall": overall or {}, "groups": groups}


def _quality_from_any(obj: Any) -> dict[str, Any] | None:
    if not isinstance(obj, dict):
        return None
    q = extract_quality(obj)
    if q:
        return q
    return extract_quality({"kld": obj})


def extract_baseline(doc: dict[str, Any], baseline_doc: dict[str, Any] | None) -> dict[str, Any] | None:
    if baseline_doc is not None:
        q = _quality_from_any(baseline_doc)
        if q:
            return q
    for key in ("baseline", "baseline_kld", "kld_baseline", "reference", "reference_kld"):
        if key in doc:
            q = _quality_from_any(doc.get(key))
            if q:
                return q
    # Embedded baseline under kld / quality.
    for parent_key in ("kld", "quality"):
        parent = doc.get(parent_key)
        if isinstance(parent, dict):
            for key in ("baseline", "baseline_kld", "reference"):
                if key in parent:
                    q = _quality_from_any(parent.get(key))
                    if q:
                        return q
    return None


def _tokens_equal(a: list[Any], b: list[Any]) -> bool:
    return a == b


def _first_divergence(a: list[Any], b: list[Any]) -> int | None:
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    if len(a) != len(b):
        return n
    return None


def _extract_margin(entry: dict[str, Any], div_obj: Any) -> float | None:
    sources = [div_obj, entry] if isinstance(div_obj, dict) else [entry]
    keys = (
        "top2_logprob_margin", "top2_margin", "logprob_margin", "margin_nats",
        "margin", "llama_margin", "strata_margin", "ref_margin", "cand_margin",
    )
    for src in sources:
        if not isinstance(src, dict):
            continue
        for key in keys:
            if key in src:
                m = _finite_num(src.get(key))
                if m is not None:
                    return m
    return None


def extract_cross_engine_greedy(doc: dict[str, Any], near_tie_nats: float) -> dict[str, Any] | None:
    raw = None
    for key in (
        "cross_engine_greedy_parity", "cross_engine_greedy", "greedy_token_parity",
        "greedy_parity", "cross_engine_parity",
    ):
        if key in doc and doc.get(key) is not None:
            raw = doc.get(key)
            break
    if raw is None:
        return None
    entries: list[tuple[str, Any]] = []
    if isinstance(raw, dict):
        # A summary dict may wrap prompt rows under one of these keys.
        for wrapper in ("prompts", "per_prompt", "responses", "rows"):
            if isinstance(raw.get(wrapper), (dict, list)):
                raw = raw[wrapper]
                break
        else:
            if any(k in raw for k in ("exact", "first_divergence", "same_prefix", "tokens", "llama_tokens", "strata_tokens")):
                entries = [("result", raw)]
                raw = None
    if raw is not None:
        if isinstance(raw, dict):
            entries = [(str(k), v) for k, v in raw.items() if isinstance(v, dict)]
        elif isinstance(raw, list):
            entries = [(str(v.get("name", v.get("prompt", v.get("tag", i)))) if isinstance(v, dict) else str(i), v)
                       for i, v in enumerate(raw)]
    report_rows = []
    exact_count = 0
    near_tie_flips = 0
    for name, entry_obj in entries:
        if not isinstance(entry_obj, dict):
            continue
        div_obj = entry_obj.get("first_divergence")
        div_index: int | None = None
        if isinstance(div_obj, dict):
            idx = div_obj.get("index", div_obj.get("token_index"))
            if isinstance(idx, int) and not isinstance(idx, bool):
                div_index = idx
        elif isinstance(div_obj, int) and not isinstance(div_obj, bool):
            div_index = div_obj
        elif isinstance(div_obj, str):
            try:
                div_index = int(div_obj)
            except ValueError:
                div_index = None
        # Optional token lists in old/new schemas: compute the first divergence.
        a_tokens = entry_obj.get("llama_tokens", entry_obj.get("ref_tokens", entry_obj.get("a_tokens")))
        b_tokens = entry_obj.get("strata_tokens", entry_obj.get("cand_tokens", entry_obj.get("b_tokens")))
        if not (isinstance(a_tokens, list) and isinstance(b_tokens, list)):
            inner = entry_obj.get("tokens")
            if isinstance(inner, dict):
                a_tokens = inner.get("a", inner.get("llama", inner.get("ref")))
                b_tokens = inner.get("b", inner.get("strata", inner.get("cand")))
        exact_raw = entry_obj.get("exact")
        if isinstance(exact_raw, bool):
            exact = exact_raw
        elif isinstance(a_tokens, list) and isinstance(b_tokens, list):
            exact = _tokens_equal(a_tokens, b_tokens)
        else:
            exact = div_obj is None
        if div_index is None and isinstance(a_tokens, list) and isinstance(b_tokens, list):
            div_index = _first_divergence(a_tokens, b_tokens)
        if div_index is not None and exact:
            exact = False
        if exact:
            div_index = None
            exact_count += 1
        margin = _extract_margin(entry_obj, div_obj)
        near_tie = margin is not None and margin <= near_tie_nats
        if near_tie and not exact:
            near_tie_flips += 1
        report_rows.append({
            "name": name,
            "exact": exact,
            "first_divergence_index": div_index,
            "top2_logprob_margin": margin,
            "near_tie": near_tie if margin is not None else None,
        })
    total = len(report_rows)
    return {
        "informational": True,
        "pass_fail_gate": False,
        "exact_prompts": exact_count,
        "total_prompts": total,
        "near_tie_flips": near_tie_flips,
        "near_tie_threshold_nats": near_tie_nats,
        "prompts": report_rows,
        "note": "cross-engine exact greedy parity is informational only (never a pass/fail gate)",
    }


def _pair_verdict(pair: Any) -> tuple[bool, str]:
    if isinstance(pair, bool):
        return pair, "bool"
    if not isinstance(pair, dict):
        return False, "unrecognized determinism entry"
    for key in ("identical", "exact", "pass", "passed", "ok", "equal"):
        if key in pair:
            val = pair.get(key)
            if not isinstance(val, bool):
                return False, f"{key} is not a boolean"
            return val, key
    for ka, kb in (("tokens_a", "tokens_b"), ("run_a", "run_b"), ("first", "second")):
        if isinstance(pair.get(ka), list) and isinstance(pair.get(kb), list):
            ok = _tokens_equal(pair[ka], pair[kb])
            return ok, f"{ka}=={kb}"
    if "first_divergence" in pair:
        return pair["first_divergence"] is None, "first_divergence"
    return False, "determinism entry has no verifiable identical/tokens field"


def extract_determinism(doc: dict[str, Any]) -> dict[str, Any]:
    raw = None
    for key in ("same_engine_determinism", "determinism", "same_engine_parity", "repeat_determinism"):
        if key in doc and doc.get(key) is not None:
            raw = doc.get(key)
            break
    if raw is None:
        return {"present": False, "passed": False, "reason": "missing same-engine determinism evidence", "pairs": []}
    if isinstance(raw, bool):
        return {"present": True, "passed": raw, "reason": "" if raw else "same-engine determinism failed", "pairs": []}
    if isinstance(raw, list):
        pairs_raw = raw
        raw_dict: dict[str, Any] = {}
    elif isinstance(raw, dict):
        raw_dict = raw
        # Direct top-level flags first.
        for key in ("passed", "pass", "identical", "exact", "ok"):
            if key in raw:
                val = raw[key]
                if not isinstance(val, bool):
                    return {"present": True, "passed": False, "reason": f"determinism.{key} is not boolean", "pairs": []}
                if val is False:
                    return {"present": True, "passed": False, "reason": "same-engine determinism failed", "pairs": []}
        pairs_raw = None
        for key in ("pairs", "runs", "repeats", "checks", "prompts"):
            if key in raw and isinstance(raw[key], (list, dict)):
                pairs_raw = raw[key]
                break
        if pairs_raw is None:
            # If we saw a direct True flag, accept it; otherwise no verifiable evidence.
            if any(raw.get(k) is True for k in ("passed", "pass", "identical", "exact", "ok")):
                return {"present": True, "passed": True, "reason": "", "pairs": []}
            return {"present": True, "passed": False, "reason": "determinism evidence has no verifiable pairs/flags", "pairs": []}
    else:
        return {"present": True, "passed": False, "reason": "unrecognized determinism schema", "pairs": []}
    if isinstance(pairs_raw, dict):
        pairs = [(str(k), v) for k, v in pairs_raw.items()]
    else:
        pairs = [(str(v.get("name", v.get("id", i))) if isinstance(v, dict) else str(i), v)
                 for i, v in enumerate(pairs_raw or [])]
    if not pairs:
        return {"present": True, "passed": False, "reason": "determinism evidence lists no repeated runs", "pairs": []}
    failures = []
    report_pairs = []
    for name, pair in pairs:
        ok, how = _pair_verdict(pair)
        report_pairs.append({"name": name, "identical": ok, "source": how})
        if not ok:
            failures.append(name)
    return {
        "present": True,
        "passed": not failures,
        "reason": "" if not failures else f"same-engine determinism mismatch: {', '.join(failures)}",
        "pairs": report_pairs,
    }


def _compare_metrics(
    name: str,
    cand: dict[str, float],
    base: dict[str, float],
    max_kld_regression_pct: float,
    min_top1_delta: float,
    reasons: list[str],
) -> dict[str, Any]:
    check: dict[str, Any] = {"name": name, "ok": True}
    ck, bk = cand.get("mean_kld"), base.get("mean_kld")
    ct, bt = cand.get("top1_agree_pct"), base.get("top1_agree_pct")
    if bk is not None:
        if ck is None:
            check["ok"] = False
            reasons.append(f"quality[{name}]: candidate mean_kld missing")
        else:
            limit = bk * (1.0 + max_kld_regression_pct / 100.0)
            check["mean_kld"] = {"candidate": ck, "baseline": bk, "limit": limit}
            # Degradation is strictly above the allowed limit. Baseline 0 demands candidate <= 0.
            if ck > limit:
                check["ok"] = False
                reasons.append(f"quality[{name}]: mean_kld degraded {bk:.6f} -> {ck:.6f} (limit {limit:.6f})")
    elif ck is not None:
        check["mean_kld"] = {"candidate": ck, "baseline": None}
    if bt is not None:
        if ct is None:
            check["ok"] = False
            reasons.append(f"quality[{name}]: candidate top1_agree_pct missing")
        else:
            floor = bt - min_top1_delta
            check["top1_agree_pct"] = {"candidate": ct, "baseline": bt, "floor": floor}
            if ct < floor:
                check["ok"] = False
                reasons.append(f"quality[{name}]: top1 degraded {bt:.3f}% -> {ct:.3f}% (floor {floor:.3f}%)")
    elif ct is not None:
        check["top1_agree_pct"] = {"candidate": ct, "baseline": None}
    return check


def evaluate(
    doc: dict[str, Any],
    baseline_doc: dict[str, Any] | None = None,
    *,
    max_kld_regression_pct: float = 0.0,
    min_top1_delta: float = 0.0,
    near_tie_nats: float = DEFAULT_NEAR_TIE_NATS,
) -> dict[str, Any]:
    reasons: list[str] = []
    cand = extract_quality(doc)
    base = extract_baseline(doc, baseline_doc)
    quality_checks: list[dict[str, Any]] = []
    if cand is None:
        reasons.append("quality: candidate KLD/top-1 metrics missing (fail closed)")
    elif base is None:
        reasons.append("quality: baseline KLD/top-1 metrics missing (fail closed; pass --baseline or embed baseline)")
    else:
        co, bo = cand.get("overall") or {}, base.get("overall") or {}
        if not bool(co) or not bool(bo):
            reasons.append("quality: overall KLD/top-1 metrics missing (fail closed)")
        else:
            quality_checks.append(_compare_metrics(
                "overall", co, bo, max_kld_regression_pct, min_top1_delta, reasons))
        cgroups, bgroups = cand.get("groups") or {}, base.get("groups") or {}
        for name in sorted(set(cgroups) & set(bgroups)):
            quality_checks.append(_compare_metrics(
                name, cgroups[name], bgroups[name], max_kld_regression_pct, min_top1_delta, reasons))

    quality_ok = not any(r.startswith("quality") for r in reasons)
    det = extract_determinism(doc)
    if not det["passed"]:
        reasons.append(f"determinism: {det['reason'] or 'same-engine determinism failed'}")

    greedy = extract_cross_engine_greedy(doc, near_tie_nats)
    return {
        "policy": POLICY_NAME,
        "verdict": "PASS" if not reasons else "FAIL",
        "pass_fail_gate": {
            "quality_non_degradation": quality_ok,
            "same_engine_determinism": bool(det["passed"]),
        },
        "red_reasons": reasons,
        "quality": {
            "candidate": cand,
            "baseline": base,
            "checks": quality_checks,
            "thresholds": {
                "max_kld_regression_pct": max_kld_regression_pct,
                "min_top1_delta_pct": min_top1_delta,
            },
        },
        "same_engine_determinism": det,
        "cross_engine_greedy_parity": greedy,
    }


def selftest() -> int:
    base_doc = {
        "kld": {"mean_kld": 0.019767, "top1_agree_pct": 95.898},
        "same_engine_determinism": {"pairs": [{"name": "repeat", "identical": True}]},
        "greedy_token_parity": {
            "chat0": {"exact": True, "same_prefix": 128, "of": 128, "first_divergence": None},
            "chat1": {"exact": False, "same_prefix": 29, "of": 128,
                      "first_divergence": {"index": 29, "llama": 47853, "strata": 13, "margin": 0.147}},
        },
    }
    base_with_kld = dict(base_doc, candidate_kld=base_doc["kld"], baseline={"kld": base_doc["kld"]})
    # (a) exact-greedy mismatch alone must NOT fail.
    a = evaluate(base_doc, baseline_doc={"kld": base_doc["kld"]})
    if a["verdict"] != "PASS":
        print("SELFTEST FAIL (a): exact greedy mismatch failed gate:", a["red_reasons"])
        return 1
    if a["cross_engine_greedy_parity"]["prompts"][1]["first_divergence_index"] != 29:
        print("SELFTEST FAIL (a): first divergence index not reported")
        return 1
    if a["cross_engine_greedy_parity"]["prompts"][1]["top2_logprob_margin"] != 0.147:
        print("SELFTEST FAIL (a): top-2 margin not reported")
        return 1
    # (b) KLD degradation MUST fail.
    bad_kld = json.loads(json.dumps(base_doc))
    bad_kld["kld"]["mean_kld"] = 0.03
    b = evaluate(bad_kld, baseline_doc={"kld": base_doc["kld"]})
    if b["verdict"] != "FAIL" or b["pass_fail_gate"]["quality_non_degradation"]:
        print("SELFTEST FAIL (b): KLD degradation did not fail gate", b["red_reasons"])
        return 1
    bad_top1 = json.loads(json.dumps(base_doc))
    bad_top1["kld"]["top1_agree_pct"] = 90.0
    b2 = evaluate(bad_top1, baseline_doc={"kld": base_doc["kld"]})
    if b2["verdict"] != "FAIL":
        print("SELFTEST FAIL (b): top-1 degradation did not fail gate", b2["red_reasons"])
        return 1
    # (c) same-engine determinism failure MUST fail.
    bad_det = json.loads(json.dumps(base_doc))
    bad_det["same_engine_determinism"] = {"pairs": [{"name": "repeat", "identical": False}]}
    c = evaluate(bad_det, baseline_doc={"kld": base_doc["kld"]})
    if c["verdict"] != "FAIL" or c["pass_fail_gate"]["same_engine_determinism"]:
        print("SELFTEST FAIL (c): determinism failure did not fail gate", c["red_reasons"])
        return 1
    # Backward compatibility: old embedded-baseline variant parses too.
    old = evaluate(base_with_kld)
    if old["verdict"] != "PASS":
        print("SELFTEST FAIL (schema): embedded baseline schema failed:", old["red_reasons"])
        return 1
    print("SELFTEST PASS (a: greedy mismatch informational; b: KLD/top-1 degradation RED; c: determinism RED)")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", nargs="?", help="candidate result JSON")
    ap.add_argument("--baseline", help="baseline result JSON (overrides embedded baseline)")
    ap.add_argument("--out", help="write the full gate report JSON here")
    ap.add_argument("--near-tie-nats", type=float, default=DEFAULT_NEAR_TIE_NATS,
                    help="report divergences with top-2 logprob margin <= this as near-tie flips")
    ap.add_argument("--max-kld-regression-pct", type=float, default=0.0,
                    help="allowed candidate mean-KLD increase over baseline in percent (default 0 = strict)")
    ap.add_argument("--min-top1-delta", type=float, default=0.0,
                    help="allowed candidate top-1 drop below baseline in percentage points (default 0 = strict)")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    if not a.results:
        print("usage: quality_gate.py RESULTS.json [--baseline BASELINE.json]", file=sys.stderr)
        return 2
    try:
        doc = json.loads(pathlib.Path(a.results).read_text(encoding="utf-8"))
        if not isinstance(doc, dict):
            raise ValueError("results JSON must be an object")
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"SETUP ERROR: cannot read results JSON {a.results}: {exc}", file=sys.stderr)
        return 2
    baseline_doc = None
    if a.baseline:
        try:
            baseline_doc = json.loads(pathlib.Path(a.baseline).read_text(encoding="utf-8"))
            if not isinstance(baseline_doc, dict):
                raise ValueError("baseline JSON must be an object")
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            print(f"SETUP ERROR: cannot read baseline JSON {a.baseline}: {exc}", file=sys.stderr)
            return 2
    for flag, val in (("--near-tie-nats", a.near_tie_nats),
                      ("--max-kld-regression-pct", a.max_kld_regression_pct),
                      ("--min-top1-delta", a.min_top1_delta)):
        if not math.isfinite(val):
            print(f"SETUP ERROR: {flag} must be finite", file=sys.stderr)
            return 2
    report = evaluate(
        doc, baseline_doc,
        max_kld_regression_pct=a.max_kld_regression_pct,
        min_top1_delta=a.min_top1_delta,
        near_tie_nats=a.near_tie_nats,
    )
    if a.out:
        pathlib.Path(a.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    q = report["quality"]
    cand = (q.get("candidate") or {}).get("overall") or {}
    base = (q.get("baseline") or {}).get("overall") or {}
    print(f"QUALITY candidate KLD={cand.get('mean_kld')} top1={cand.get('top1_agree_pct')} "
          f"baseline KLD={base.get('mean_kld')} top1={base.get('top1_agree_pct')}")
    det = report["same_engine_determinism"]
    print(f"SAME_ENGINE_DETERMINISM {'PASS' if det['passed'] else 'FAIL'}"
          + (f" ({det['reason']})" if det.get("reason") else ""))
    greedy = report["cross_engine_greedy_parity"]
    if greedy:
        print(f"INFORMATIONAL cross_engine_greedy_parity exact={greedy['exact_prompts']}/{greedy['total_prompts']} "
              f"near_tie_flips={greedy['near_tie_flips']} (never a pass/fail gate)")
        for row in greedy["prompts"]:
            if not row["exact"]:
                print(f"  {row['name']}: first_divergence={row['first_divergence_index']} "
                      f"top2_logprob_margin={row['top2_logprob_margin']}")
    for reason in report["red_reasons"]:
        print(f"RED: {reason}")
    print("GATE", report["verdict"])
    return 0 if report["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
