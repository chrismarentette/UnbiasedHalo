#!/usr/bin/env python3
"""Deterministic Results Notebook ingester, renderer, and REPORTING_ETHIC validator.

Maintains the structured GitHub Results Notebook inside UnbiasedHalo:
  - bench/notebook/entries.jsonl          (machine-verifiable UnbiasedHalo ledger)
  - bench/notebook/schema.json            (JSON Schema draft 2020-12 for entries.jsonl)
  - bench/notebook/competitors.yaml       (separate community/competitor baselines)
  - bench/notebook/competitors.schema.json
  - bench/notebook/roofline.yaml          (grounded analytical Strix Halo rooflines)
  - docs/RESULTS_NOTEBOOK.md              (deterministically rendered GitHub view)

Usage:
  python3 tools/render_results_notebook.py --ingest-results
  python3 tools/render_results_notebook.py --ingest-abba <receipt.json> [options]
  python3 tools/render_results_notebook.py --ingest-baseline <rollup.json|jsonl>
  python3 tools/render_results_notebook.py --validate
  python3 tools/render_results_notebook.py --render
  python3 tools/render_results_notebook.py --check
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import re
import statistics
import sys
from collections import defaultdict
from typing import Any

try:
    import yaml
except ImportError as exc:  # pragma: no cover
    raise SystemExit(f"SETUP ERROR: PyYAML is required ({exc})")

try:
    import jsonschema
except ImportError:  # pragma: no cover
    jsonschema = None


DEFAULT_ROOT = pathlib.Path(__file__).resolve().parent.parent
NOTEBOOK_DIR = "bench/notebook"
ENTRIES_REL = f"{NOTEBOOK_DIR}/entries.jsonl"
SCHEMA_REL = f"{NOTEBOOK_DIR}/schema.json"
COMPETITORS_REL = f"{NOTEBOOK_DIR}/competitors.yaml"
COMPETITORS_SCHEMA_REL = f"{NOTEBOOK_DIR}/competitors.schema.json"
ROOFLINE_REL = f"{NOTEBOOK_DIR}/roofline.yaml"
OUTPUT_REL = "docs/RESULTS_NOTEBOOK.md"
RESULTS_DIR_REL = "bench/results"

CTX_BIN_ORDER = ["~3.2k", "~8k", "~16k", "~64k", "~128k", "~250k+", "multi", "n/a"]

# --- Fail-closed sanitization / leak patterns (RELEASE_SOP + REPORTING_ETHIC) ---
LEAK_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "private filesystem path",
        re.compile(r"(?:/home/[A-Za-z0-9._-]+|/Users/[A-Za-z0-9._-]+|/root/[A-Za-z0-9._-]*|[A-Za-z]:\\+Users\\+[A-Za-z0-9._-]+)"),
    ),
    (
        "private LAN/tailnet IP",
        re.compile(
            r"(?<![0-9.])("
            r"10\.(?:\d{1,3}\.){2}\d{1,3}"
            r"|192\.168\.\d{1,3}\.\d{1,3}"
            r"|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}"
            r"|100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}"
            r")(?![0-9.])"
        ),
    ),
    (
        "private taskq card id",
        re.compile(r"(?<![A-Za-z0-9])(?:id:[0-9a-f]{6}|t_[0-9a-f]{8})(?![A-Za-z0-9])", re.IGNORECASE),
    ),
    (
        "local/internal hostname",
        re.compile(r"\b[A-Za-z0-9][A-Za-z0-9-]*\.(?:local|lan|ts\.net|internal)\b", re.IGNORECASE),
    ),
    (
        "secret token or private key",
        re.compile(r"(?:ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|sk-[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----)"),
    ),
    (
        "SSH user@host string",
        re.compile(r"\b[a-z][a-z0-9_-]{2,}@(?!github\.com\b)[a-z0-9][a-z0-9.-]{2,}\b"),
    ),
)

PLACEHOLDER_RE = re.compile(r"\b(?:TBD|TODO|FIXME|PLACEHOLDER|CHANGEME|example\.com)\b", re.IGNORECASE)
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
HEX_PARITY_RE = re.compile(r"^[0-9a-f]{8,64}$")
HTTPS_URL_RE = re.compile(r"^https://[A-Za-z0-9.-]+\.[A-Za-z]{2,}(?:/[^\s]*)?$")
SEMVER_TAG_RE = re.compile(
    r"^v?(\d+)\.(\d+)\.(\d+)(?:-([0-9A-Za-z.-]+))?(?:\+[0-9A-Za-z.-]+)?$"
)


# --- Helpers ---

def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def round_opt(val: Any, digits: int = 2) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    if math.isnan(num) or math.isinf(num):
        return None
    return round(num, digits)


def quantile_linear(vals: list[float], q: float) -> float:
    s = sorted(vals)
    if len(s) == 1:
        return s[0]
    pos = (len(s) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return s[lo]
    frac = pos - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def summarize_rounds(vals: list[float]) -> dict[str, Any]:
    clean = [float(v) for v in vals if v is not None and not math.isnan(float(v))]
    if not clean:
        return {"median": None, "iqr": None, "min": None, "max": None, "rounds": []}
    med = statistics.median(clean)
    if len(clean) >= 2:
        iqr = quantile_linear(clean, 0.75) - quantile_linear(clean, 0.25)
    else:
        iqr = 0.0
    return {
        "median": round(med, 2),
        "iqr": round(iqr, 2),
        "min": round(min(clean), 2),
        "max": round(max(clean), 2),
        "rounds": [round(v, 2) for v in clean],
    }


def sanitize_text(text: str, max_len: int = 380) -> str:
    """Strip any taskq card IDs, home paths, private IPs, or SSH tokens on ingest."""
    s = str(text or "")
    s = re.sub(r"(?:/home/[A-Za-z0-9._-]+|/Users/[A-Za-z0-9._-]+|/root/[A-Za-z0-9._-]*)", "<HOME>", s)
    s = re.sub(r"\s*\(?\bid:[0-9a-f]{6}\b\)?", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\s*\(?\bt_[0-9a-f]{8}\b\)?", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\b10\.(?:\d{1,3}\.){2}\d{1,3}\b", "<LAN_IP>", s)
    s = re.sub(r"\b192\.168\.\d{1,3}\.\d{1,3}\b", "<LAN_IP>", s)
    s = re.sub(r"\b100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}\b", "<TAILNET_IP>", s)
    s = re.sub(r"\s+", " ", s).strip()
    if len(s) > max_len:
        s = s[: max_len - 3].rstrip() + "..."
    return s


def classify_ctx_bin(prompt_tokens: int | None, workload: str = "") -> str:
    wl = (workload or "").lower()
    if prompt_tokens is not None and prompt_tokens > 0:
        if prompt_tokens < 5500:
            return "~3.2k"
        if prompt_tokens < 12000:
            return "~8k"
        if prompt_tokens < 32000:
            return "~16k"
        if prompt_tokens < 96000:
            return "~64k"
        if prompt_tokens < 192000:
            return "~128k"
        return "~250k+"
    for key, b in (
        ("short", "~3.2k"),
        ("3.2k", "~3.2k"),
        ("3k", "~3.2k"),
        ("verbatim", "~8k"),
        ("8k", "~8k"),
        ("medium", "~16k"),
        ("16k", "~16k"),
        ("deep", "~64k"),
        ("64k", "~64k"),
        ("58.3k", "~64k"),
        ("128k", "~128k"),
        ("250k", "~250k+"),
        ("256k", "~250k+"),
    ):
        if key in wl:
            return b
    return "n/a"


def normalize_hardware(hw: Any) -> str:
    if isinstance(hw, dict):
        parts = []
        for k in ("apu", "memory", "rocm_version", "power_profile"):
            v = hw.get(k)
            if v:
                parts.append(f"ROCm {v}" if k == "rocm_version" else str(v))
        if parts:
            return sanitize_text(", ".join(parts), 150)
    if isinstance(hw, list):
        parts = []
        for item in hw:
            if isinstance(item, dict):
                s = ", ".join(
                    f"ROCm {item[k]}" if k == "rocm_version" else str(item[k])
                    for k in ("apu", "memory", "rocm_version", "power_profile")
                    if item.get(k)
                )
                if s:
                    parts.append(s)
            elif isinstance(item, str) and item.strip():
                parts.append(item.strip())
        if parts:
            return sanitize_text("; ".join(parts), 150)
    if isinstance(hw, str) and hw.strip():
        return sanitize_text(hw, 150)
    return "AMD Ryzen AI Max+ 395 / Radeon 8060S (gfx1151), 128 GiB UMA, ROCm 7.14.1"


def normalize_commit(val: Any) -> str:
    s = str(val or "").strip()
    m = re.search(r"\b([0-9a-f]{6,40})\b", s)
    return m.group(1) if m else "unknown"


def release_tag_sort_key(tag: str) -> tuple[Any, ...]:
    s = str(tag or "").strip()
    m = SEMVER_TAG_RE.match(s)
    if not m:
        return (0, 0, 0, 0, 0, (), s)
    major, minor, patch = int(m.group(1)), int(m.group(2)), int(m.group(3))
    pre = m.group(4)
    if pre is None:
        return (1, major, minor, patch, 1, (), s)
    pre_parts = tuple(
        (0, int(tok)) if tok.isdigit() else (1, tok)
        for tok in pre.split(".")
    )
    return (1, major, minor, patch, 0, pre_parts, s)


def normalize_parity_sha(val: Any) -> str | None:
    if val is None:
        return None
    s = str(val).strip().lower()
    m = re.search(r"([0-9a-f]{8,64})", s)
    return m.group(1) if m else None


def safe_relpath(root: pathlib.Path, path: pathlib.Path) -> str:
    resolved = path.resolve()
    root_res = root.resolve()
    try:
        return resolved.relative_to(root_res).as_posix()
    except ValueError as exc:
        raise ValueError(f"path {path} is outside repo root {root}") from exc


def extract_date_from_text(text: str, fallback: str = "2026-12-21") -> str:
    m = re.search(r"(\d{4}-\d{2}-\d{2})", str(text or ""))
    return m.group(1) if m else fallback


def make_metrics(
    *,
    pp_rounds: list[float] | None = None,
    tg_rounds: list[float] | None = None,
    pp_med: float | None = None,
    tg_med: float | None = None,
    mtp_accept_pct: float | None = None,
    mtp_accepted: int | None = None,
    mtp_drafts: int | None = None,
    peak_gtt_gib: float | None = None,
    cold_load_s: float | None = None,
    kld_mean: float | None = None,
    kld_median: float | None = None,
    kld_p99: float | None = None,
    ppl: float | None = None,
    top1_pct: float | None = None,
    n_rounds: int = 0,
    infra_errors: int = 0,
    pp_delta_pct: float | None = None,
    tg_delta_pct: float | None = None,
    tg_ci95_low: float | None = None,
    tg_ci95_high: float | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "n_rounds": int(n_rounds),
        "infra_errors": int(infra_errors),
    }
    if pp_rounds:
        s = summarize_rounds(pp_rounds)
        out["pp_tps_median"] = s["median"]
        out["pp_tps_iqr"] = s["iqr"]
        out["pp_tps_min"] = s["min"]
        out["pp_tps_max"] = s["max"]
        out["pp_tps_rounds"] = s["rounds"]
        if n_rounds == 0:
            out["n_rounds"] = len(s["rounds"])
    elif pp_med is not None:
        out["pp_tps_median"] = round_opt(pp_med)

    if tg_rounds:
        s = summarize_rounds(tg_rounds)
        out["tg_tps_median"] = s["median"]
        out["tg_tps_iqr"] = s["iqr"]
        out["tg_tps_min"] = s["min"]
        out["tg_tps_max"] = s["max"]
        out["tg_tps_rounds"] = s["rounds"]
        if out["n_rounds"] == 0:
            out["n_rounds"] = len(s["rounds"])
    elif tg_med is not None:
        out["tg_tps_median"] = round_opt(tg_med)

    for k, v in (
        ("tg_ci95_low", round_opt(tg_ci95_low)),
        ("tg_ci95_high", round_opt(tg_ci95_high)),
        ("mtp_accept_pct", round_opt(mtp_accept_pct, 2)),
        ("mtp_accepted", int(mtp_accepted) if mtp_accepted is not None else None),
        ("mtp_drafts", int(mtp_drafts) if mtp_drafts is not None else None),
        ("peak_gtt_gib", round_opt(peak_gtt_gib, 2)),
        ("cold_load_s", round_opt(cold_load_s, 2)),
        ("kld_mean", round_opt(kld_mean, 6)),
        ("kld_median", round_opt(kld_median, 6)),
        ("kld_p99", round_opt(kld_p99, 6)),
        ("ppl", round_opt(ppl, 4)),
        ("top1_pct", round_opt(top1_pct, 2)),
        ("pp_delta_pct", round_opt(pp_delta_pct, 2)),
        ("tg_delta_pct", round_opt(tg_delta_pct, 2)),
    ):
        if v is not None:
            out[k] = v
    return out


# --- Ingesters ---

def _is_error_row(row: dict[str, Any]) -> bool:
    if row.get("ok") is False:
        return True
    err = row.get("error")
    return err is not None and str(err).strip() != ""


def parse_u4_abba_receipt(
    data: dict[str, Any],
    source_path: str,
    file_sha: str,
    *,
    release_tag: str,
    commit: str,
    date_utc: str | None = None,
    verdict_by_arm: dict[str, str] | None = None,
    source_kind: str = "bench_results_json",
    model: str = "Qwen3.8-Flash-Next",
    quant: str = "UD-Q4_K_XL",
    kv_cache: str = "int8",
    ctx_cap: int = 262144,
) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    ts = date_utc or extract_date_from_text(data.get("timestamp", ""), "2026-12-20")
    stem = pathlib.Path(source_path).stem
    results = data.get("results", [])
    if not isinstance(results, list) or not results:
        return entries

    hw = normalize_hardware(data.get("hardware"))
    engine = sanitize_text(str(data.get("engine") or "strata"), 48) or "strata"
    raw_flags = data.get("flags")
    if isinstance(raw_flags, list) and raw_flags:
        flags = [sanitize_text(str(f), 80) for f in raw_flags[:24]]
    elif isinstance(raw_flags, str) and raw_flags.strip():
        flags = [sanitize_text(raw_flags.strip(), 80)]
    else:
        flags = ["--kv int8", "temp=0.0", "top_k=1"]

    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in results:
        grouped[(str(row["workload"]), str(row["arm"]))].append(row)

    # Check cross-arm parity per workload (excluding errored rows)
    workload_shas: dict[str, set[str]] = defaultdict(set)
    for (wl, _arm), rows in grouped.items():
        for r in rows:
            if _is_error_row(r):
                continue
            ps = normalize_parity_sha(r.get("sha256_out") or r.get("output_sha256") or r.get("sha"))
            if ps:
                workload_shas[wl].add(ps)

    for (wl, arm), rows in sorted(grouped.items()):
        rows = sorted(rows, key=lambda r: int(r.get("round", 0)))
        good_rows = [r for r in rows if not _is_error_row(r)]
        infra_errors = len(rows) - len(good_rows)

        pp_vals = [float(r["eng_pp_tps"]) for r in good_rows if r.get("eng_pp_tps") is not None]
        if not pp_vals:
            pp_vals = [float(r["client_pp_tps"]) for r in good_rows if r.get("client_pp_tps") is not None]
        tg_vals = [float(r["eng_tg_tps"]) for r in good_rows if r.get("eng_tg_tps") is not None]
        if not tg_vals:
            tg_vals = [float(r["client_tg_tps"]) for r in good_rows if r.get("client_tg_tps") is not None]

        prompt_n = (good_rows[0] if good_rows else rows[0]).get("prompt_n")
        draft_tot = sum(int((r.get("engine_timings") or {}).get("draft_n", 0) or 0) for r in good_rows)
        draft_acc = sum(int((r.get("engine_timings") or {}).get("draft_n_accepted", 0) or 0) for r in good_rows)
        mtp_pct = (100.0 * draft_acc / draft_tot) if draft_tot > 0 else None

        arm_shas = sorted({normalize_parity_sha(r.get("sha256_out") or r.get("output_sha256")) for r in good_rows} - {None})
        parity_sha = arm_shas[0][:16] if len(arm_shas) == 1 else None
        all_wl_shas = workload_shas.get(wl, set())
        if len(arm_shas) == 1 and len(all_wl_shas) == 1:
            parity_status = "bit_exact"
            parity_note = "Single SHA-256 across all rounds and arms."
        elif len(arm_shas) == 1:
            parity_status = "within_tolerance"
            parity_note = f"Deterministic within arm ({len(all_wl_shas)} distinct SHAs across arms)."
        else:
            parity_status = "n_a"
            parity_note = f"{len(arm_shas)} distinct SHAs recorded across rounds."

        verdict = (verdict_by_arm or {}).get(arm, "informational")
        if infra_errors > 0:
            note_txt = f"{len(good_rows)}/{len(rows)} ok ABBA ({stem}, infra_errors={infra_errors}); engine-reported pp/tg medians + IQR."
        else:
            note_txt = f"{len(rows)}-round ABBA ({stem}); engine-reported pp/tg medians + IQR."
        entries.append(
            {
                "entry_id": f"{stem}:{arm}:{wl}",
                "source_kind": source_kind,
                "source_path": source_path,
                "receipt_sha256": file_sha,
                "parity_class": "Class 1",
                "parity_sha": parity_sha,
                "parity_note": parity_note,
                "parity_status": parity_status,
                "date_utc": ts,
                "release_tag": release_tag,
                "commit": normalize_commit(commit),
                "engine": engine,
                "arm": arm,
                "model": model,
                "quant": quant,
                "kv_cache": kv_cache,
                "ctx_cap": ctx_cap,
                "ctx_bin": classify_ctx_bin(prompt_n, wl),
                "prompt_tokens": int(prompt_n) if prompt_n is not None else None,
                "workload": wl,
                "hardware": hw,
                "flags": flags,
                "metrics": make_metrics(
                    pp_rounds=pp_vals,
                    tg_rounds=tg_vals,
                    mtp_accept_pct=mtp_pct,
                    mtp_accepted=draft_acc if draft_tot > 0 else None,
                    mtp_drafts=draft_tot if draft_tot > 0 else None,
                    n_rounds=len(good_rows),
                    infra_errors=infra_errors,
                ),
                "verdict": verdict,
                "notes": sanitize_text(note_txt),
            }
        )
    return entries


def ingest_bench_results_file(root: pathlib.Path, path: pathlib.Path) -> list[dict[str, Any]]:
    rel = safe_relpath(root, path)
    file_sha = sha256_file(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    name = path.name

    # 1. u4 4-round ABBA receipts (v0.5.0-rc.1 + v0.5.0 final)
    if name == "v050-final-abba-u4-rounds4.json":
        return parse_u4_abba_receipt(
            data,
            rel,
            file_sha,
            release_tag="v0.5.0",
            commit="0f40a2a",
            verdict_by_arm={"rc-base": "baseline", "rc-final": "released"},
        )
    if name in {
        "abba_a_u4_rounds4.json",
        "abba_b_u4_rounds4.json",
        "abba_c_u4_rounds4.json",
        "confirm_q8_inline_cap_u4_rounds4.json",
    }:
        arm_verdicts = {
            "rc-a0": "baseline",
            "rc-a": "informational",
            "rc-b": "informational",
            "rc-c": "informational",
            "rc-189c73": "pass",
        }
        return parse_u4_abba_receipt(
            data,
            rel,
            file_sha,
            release_tag="v0.5.0-rc.1",
            commit="189c73" if name.startswith("confirm_") else "unknown",
            verdict_by_arm=arm_verdicts,
        )

    # 2. v0.4.2 Strix Halo shootout (UnbiasedHalo arms ONLY; competitors live in competitors.yaml)
    if name == "v042-strix-halo-shootout.json":
        entries: list[dict[str, Any]] = []
        hw = normalize_hardware(data.get("hardware"))
        ts = extract_date_from_text(data.get("timestamp_utc", ""), "2026-12-06")
        uh = data["contenders"]["unbiased-halo-v042"]
        mem = uh.get("mem", {})
        for sub_name, sub in sorted(uh.get("sub_arms", {}).items()):
            arm_label = "T=1" if sub_name.endswith("-t1") else "T=2"
            arm_id_slug = "T1" if arm_label == "T=1" else "T2"
            for wl, wv in sorted(sub.items()):
                if not isinstance(wv, dict) or "median_pp_tps" not in wv:
                    continue
                runs = [
                    r for r in wv.get("runs", [])
                    if isinstance(r, dict) and not r.get("is_warmup", False)
                ]
                pp_r = [float(r["pp_tps"]) for r in runs if r.get("pp_tps") is not None]
                tg_r = [float(r["tg_tps"]) for r in runs if r.get("tg_tps") is not None]
                ptok = wv.get("prompt_tokens")
                entries.append(
                    {
                        "entry_id": f"v042:{arm_id_slug}:{wl}",
                        "source_kind": "bench_results_json",
                        "source_path": rel,
                        "receipt_sha256": file_sha,
                        "parity_class": "Class 1",
                        "parity_sha": normalize_parity_sha(wv.get("output_sha256")),
                        "parity_note": "Shootout output SHA-256 (T=1/T=2 single PID).",
                        "parity_status": "bit_exact" if wv.get("output_sha256") else "n_a",
                        "date_utc": ts,
                        "release_tag": "v0.4.2",
                        "commit": normalize_commit(data.get("commit")),
                        "engine": "strata",
                        "arm": arm_label,
                        "model": "Qwen3.8-Flash-Next",
                        "quant": "UD-Q4_K_XL",
                        "kv_cache": "int8",
                        "ctx_cap": 262144,
                        "ctx_bin": classify_ctx_bin(ptok, wl),
                        "prompt_tokens": int(ptok) if ptok is not None else None,
                        "workload": wl,
                        "hardware": hw,
                        "flags": ["--kv int8", "--spec 4", "--lookup-chain 3", f"--loop-passes {1 if arm_label == 'T=1' else 2}"],
                        "metrics": make_metrics(
                            pp_rounds=pp_r or None,
                            tg_rounds=tg_r or None,
                            pp_med=wv.get("median_pp_tps"),
                            tg_med=wv.get("median_tg_tps"),
                            mtp_accept_pct=wv.get("mtp_accept_pct"),
                            peak_gtt_gib=mem.get("peak_gtt_gib"),
                            cold_load_s=uh.get("cold_load_s"),
                            n_rounds=len(runs) if runs else 2,
                        ),
                        "verdict": "released",
                        "notes": "v0.4.2 Strix Halo shootout arm (1 warmup + 2 measured runs).",
                    }
                )
        return entries

    # 3. v0.4.6 Qwen4-35B-A3B 4-stream MTP
    if name == "v046-q4-mtp.json":
        entries = []
        hw = normalize_hardware(data.get("hardware"))
        commit = normalize_commit(data.get("commit"))
        for arm_key, verdict in (("q4_no_mtp", "baseline"), ("q4_with_mtp", "released")):
            arm_d = data["arms"][arm_key]
            for wl in ("short_mixed", "verbatim_edit", "deep_context"):
                wv = arm_d[wl]
                entries.append(
                    {
                        "entry_id": f"v046:{arm_key}:{wl}",
                        "source_kind": "bench_results_json",
                        "source_path": rel,
                        "receipt_sha256": file_sha,
                        "parity_class": "Class 1",
                        "parity_sha": normalize_parity_sha(arm_d["parity"][0]["sha"]) if arm_d.get("parity") else None,
                        "parity_note": "3/3 exact SHA match q4_no_mtp == q4_with_mtp (idx0 shown).",
                        "parity_status": "bit_exact" if data.get("parity_exact_match") else "n_a",
                        "date_utc": "2026-12-06",
                        "release_tag": "v0.4.6",
                        "commit": commit,
                        "engine": "strata-q4",
                        "arm": arm_key,
                        "model": "Qwen4-35B-A3B",
                        "quant": "UD-IQ3_XXS",
                        "kv_cache": "int8",
                        "ctx_cap": 131072,
                        "ctx_bin": classify_ctx_bin(None, wv.get("target_pp", wl)),
                        "prompt_tokens": None,
                        "workload": wl,
                        "hardware": hw,
                        "flags": ["--kv int8", "--spec 4", "STRATA_SUFFIX_HYST=8"],
                        "metrics": make_metrics(
                            pp_med=wv.get("med_pp"),
                            tg_med=wv.get("med_tg"),
                            mtp_accept_pct=wv.get("draft_acc_pct"),
                            peak_gtt_gib=(arm_d.get("peak_gtt_mib") or 0.0) / 1024.0 if arm_d.get("peak_gtt_mib") else None,
                            cold_load_s=arm_d.get("cold_s"),
                            n_rounds=2,
                        ),
                        "verdict": verdict,
                        "notes": "v0.4.6 blk.40 4-stream native Q4_K MTP gate (co-resident QFN ~19.3-19.9 GiB Qwen4 GTT).",
                    }
                )
        return entries

    # 4. v0.4.7 UMA hygiene (Infrastructure receipt)
    if name == "v047-uma-hygiene.json":
        obs = data.get("live_uma_observation", {})
        return [
            {
                "entry_id": "v047:uma-hygiene:cold-load",
                "source_kind": "bench_results_json",
                "source_path": rel,
                "receipt_sha256": file_sha,
                "parity_class": "Infrastructure",
                "parity_sha": None,
                "parity_note": "Page-cache hygiene + gguf_reader_test; no token-output SHA in artifact.",
                "parity_status": "n_a",
                "date_utc": "2026-12-06",
                "release_tag": "v0.4.7",
                "commit": normalize_commit(data.get("commit")),
                "engine": "strata",
                "arm": "v0.4.7",
                "model": "Qwen3.8-Flash-Next",
                "quant": "UD-Q4_K_XL",
                "kv_cache": obs.get("kv_cache", "int8"),
                "ctx_cap": obs.get("context", 262144),
                "ctx_bin": "n/a",
                "prompt_tokens": None,
                "workload": "uma_hygiene",
                "hardware": normalize_hardware(data.get("hardware")),
                "flags": ["POSIX_FADV_DONTNEED"],
                "metrics": make_metrics(cold_load_s=obs.get("service_cold_load_s"), n_rounds=1),
                "verdict": "released",
                "notes": "buff/cache 15-16 GiB, 0 swap-out, 0 incremental major faults, 52/54 CPU ctest, 0 isa_guard violations.",
            }
        ]

    # 5. v0.4.8 QFN ABCCBA (arms A=baseline, B=released 0-spill, C=rejected LLC prefetch)
    if name == "v048-qfn-abba.json":
        entries = []
        hw = normalize_hardware(data.get("hardware"))
        arm_map = {
            "A": ("baseline", "base_commit"),
            "B": ("released", "ch1_commit"),
            "C": ("rejected", "ch2_rejected_commit"),
        }
        for arm_id, (verdict, commit_key) in arm_map.items():
            arm_d = data["arms"][arm_id]
            peak_gib = (arm_d.get("peak_gtt_mib_max") or 0.0) / 1024.0 if arm_d.get("peak_gtt_mib_max") else None
            for wl, wv in sorted(arm_d.get("workloads", {}).items()):
                shas = [normalize_parity_sha(s) for s in wv.get("sha16_rounds", []) if s]
                uniq_shas = sorted(set(shas))
                entries.append(
                    {
                        "entry_id": f"v048:arm_{arm_id}:{wl}",
                        "source_kind": "bench_results_json",
                        "source_path": rel,
                        "receipt_sha256": file_sha,
                        "parity_class": "Class 1",
                        "parity_sha": uniq_shas[0] if len(uniq_shas) == 1 else None,
                        "parity_note": "2/2 identical SHA within arm." if len(uniq_shas) == 1 else f"{len(uniq_shas)} SHAs across rounds.",
                        "parity_status": "negative_rejected" if verdict == "rejected" else ("bit_exact" if len(uniq_shas) == 1 else "n_a"),
                        "date_utc": "2026-12-06",
                        "release_tag": "v0.4.8",
                        "commit": normalize_commit(data.get(commit_key)),
                        "engine": "strata",
                        "arm": f"{arm_id}:{arm_d.get('label', arm_id)}",
                        "model": "Qwen3.8-Flash-Next",
                        "quant": "UD-Q4_K_XL",
                        "kv_cache": "int8",
                        "ctx_cap": 262144,
                        "ctx_bin": classify_ctx_bin(None, wl),
                        "prompt_tokens": None,
                        "workload": wl,
                        "hardware": hw,
                        "flags": ["--kv int8", "STRATA_LLC_PREFETCH=1" if arm_id == "C" else "STRATA_LLC_PREFETCH=0"],
                        "metrics": make_metrics(
                            pp_med=wv.get("pp_tps_mean"),
                            tg_rounds=wv.get("tg_tps_rounds"),
                            tg_med=wv.get("tg_tps_mean") if not wv.get("tg_tps_rounds") else None,
                            mtp_accept_pct=wv.get("draft_acc_pct_mean"),
                            mtp_accepted=wv.get("draft_acc"),
                            mtp_drafts=wv.get("draft_tot"),
                            peak_gtt_gib=peak_gib,
                            n_rounds=len(wv.get("tg_tps_rounds", [])) or 2,
                        ),
                        "verdict": verdict,
                        "notes": sanitize_text(
                            "Arm B: gr_down_v3 0-spill (38->35)." if arm_id == "B"
                            else f"Arm C rejected (LLC prefetch, {wl}; -9.8% 64k T=1)." if arm_id == "C"
                            else "Baseline v0.4.7 ABCCBA control."
                        ),
                    }
                )
        return entries

    # 6. v0.4.8 verify coherent handshake fix (Infrastructure / parity)
    if name == "v048-verify-coherent.json":
        qfn = data.get("qfn_parity_and_stress", {})
        base = qfn.get("baseline_v048", {})
        return [
            {
                "entry_id": "v048:verify-coherent:stress",
                "source_kind": "bench_results_json",
                "source_path": rel,
                "receipt_sha256": file_sha,
                "parity_class": "Infrastructure",
                "parity_sha": normalize_parity_sha(base.get("deep_64k_sha16")),
                "parity_note": "9/9 HIP verify ctest, 0 new spills, T=1 bit-exact on QFN & Qwen4.",
                "parity_status": "bit_exact",
                "date_utc": "2026-12-06",
                "release_tag": "v0.4.8",
                "commit": normalize_commit(data.get("fix_commit")),
                "engine": "strata",
                "arm": "STRATA_VERIFY_COHERENT=1",
                "model": "Qwen3.8-Flash-Next",
                "quant": "UD-Q4_K_XL",
                "kv_cache": "int8",
                "ctx_cap": 262144,
                "ctx_bin": "multi",
                "prompt_tokens": None,
                "workload": "coherent_stress_22req",
                "hardware": normalize_hardware(data.get("hardware")),
                "flags": ["STRATA_VERIFY_COHERENT=1", "strata_load_acquire_sys"],
                "metrics": make_metrics(n_rounds=22, infra_errors=0),
                "verdict": "released",
                "notes": "22/22 multi-context requests (4k..104k), 0 verify-window stalls; 0 new/grown spills.",
            }
        ]

    # 7. v0.4.10 Wave 1 + PR1/2/3a ABBA (and rejected PR3b)
    if name == "v0410-wave1-wave2-abba.json":
        entries = []
        hw = normalize_hardware(data.get("hardware"))
        arm_verdicts = {
            "0_baseline": ("baseline", "base_commit"),
            "1_wave1": ("informational", "wave1_commit"),
            "2_pr1_tiled": ("informational", "pr1_commit"),
            "3_pr2_d4": ("informational", "pr2_commit"),
            "4_pr3a_def": ("released", "pr3a_commit"),
            "5_allon": ("rejected", "pr3a_commit"),
        }
        for fam, wds in sorted(data.get("results", {}).items()):
            model = "Qwen3.8-Flash-Next" if fam == "qfn" else "Qwen4-35B-A3B"
            quant = "UD-Q4_K_XL" if fam == "qfn" else "UD-IQ3_XXS"
            engine = "strata" if fam == "qfn" else "strata-q4"
            ctx_cap = 262144 if fam == "qfn" else 131072
            for wl, winfo in sorted(wds.items()):
                ptok = winfo.get("prompt_tokens")
                for arm_id, arm_d in sorted(winfo.get("arms", {}).items()):
                    verdict, commit_key = arm_verdicts.get(arm_id, ("informational", "pr3a_commit"))
                    rounds = arm_d.get("rounds", [])
                    pp_r = [float(r["pp_tps"]) for r in rounds if r.get("pp_tps") is not None]
                    tg_r = [float(r["tg_tps"]) for r in rounds if r.get("tg_tps") is not None]
                    shas = sorted({normalize_parity_sha(r.get("sha16")) for r in rounds} - {None})
                    gtt_mib = arm_d.get("gtt_mib_mean")
                    entries.append(
                        {
                            "entry_id": f"v0410:{fam}:{arm_id}:{wl}",
                            "source_kind": "bench_results_json",
                            "source_path": rel,
                            "receipt_sha256": file_sha,
                            "parity_class": "Class 1",
                            "parity_sha": shas[0] if len(shas) == 1 else None,
                            "parity_note": "Single sha16 across rounds." if len(shas) == 1 else f"{len(shas)} sha16 values across rounds.",
                            "parity_status": "negative_rejected" if verdict == "rejected" else ("bit_exact" if len(shas) == 1 else "n_a"),
                            "date_utc": "2026-12-13",
                            "release_tag": "v0.4.10",
                            "commit": normalize_commit(data.get(commit_key)),
                            "engine": engine,
                            "arm": arm_id,
                            "model": model,
                            "quant": quant,
                            "kv_cache": "int8",
                            "ctx_cap": ctx_cap,
                            "ctx_bin": classify_ctx_bin(ptok, wl),
                            "prompt_tokens": int(ptok) if ptok is not None else None,
                            "workload": wl,
                            "hardware": hw,
                            "flags": ["--kv int8", "PORTABLE=1"],
                            "metrics": make_metrics(
                                pp_rounds=pp_r or None,
                                tg_rounds=tg_r or None,
                                pp_med=arm_d.get("pp_tps_mean") if not pp_r else None,
                                tg_med=arm_d.get("tg_tps_mean") if not tg_r else None,
                                mtp_accept_pct=arm_d.get("draft_acc_pct_mean"),
                                peak_gtt_gib=gtt_mib / 1024.0 if gtt_mib else None,
                                n_rounds=len(rounds) or 2,
                            ),
                            "verdict": verdict,
                            "notes": "PR3b MtpCostDepth rejected (-5.27% Qwen4 58.3k)." if arm_id == "5_allon" else f"v0.4.10 1-knob ABBA arm {arm_id}.",
                        }
                    )
        return entries

    # 8. v0.5.0 final window summary (Infrastructure / rollup)
    if name == "v050-final-window-summary.json":
        return [
            {
                "entry_id": "v050:final-window:summary",
                "source_kind": "bench_results_json",
                "source_path": rel,
                "receipt_sha256": file_sha,
                "parity_class": "Infrastructure",
                "parity_sha": "c859995538e2",
                "parity_note": "4-round ABBA bit-exact (short c859995538e2, 16k 0ff9afcb934e, 62k 019ebf439d5f); O_DIRECT + /v1/vram + NIAH 4/4 PASS.",
                "parity_status": "bit_exact",
                "date_utc": extract_date_from_text(data.get("date_utc", ""), "2026-12-21"),
                "release_tag": str(data.get("release", "v0.5.0")),
                "commit": normalize_commit(data.get("candidate")),
                "engine": "strata",
                "arm": "rc-final-window",
                "model": "Qwen3.8-Flash-Next",
                "quant": "UD-Q4_K_XL",
                "kv_cache": "int8",
                "ctx_cap": 262144,
                "ctx_bin": "multi",
                "prompt_tokens": None,
                "workload": "release_window_summary",
                "hardware": normalize_hardware(data.get("hardware")),
                "flags": ["PORTABLE=1", "--kv int8", "O_DIRECT", "--vram-elastic"],
                "metrics": make_metrics(peak_gtt_gib=91.7, n_rounds=4, infra_errors=0),
                "verdict": "released",
                "notes": "ISA guard PASS (8244 funcs), spill audit 0 new/0 grown, 0 soak engine restarts (2d); vmm_test ROCm 7.14.1 race flake noted.",
            }
        ]

    # 9. halo-opt-2 / halo-opt-3 gate (2026-12-18)
    if name == "e3a7e7-halo-opt-gate-2026-12-18.json":
        entries = []
        ta = data.get("track_A_halo_opt_2", {})
        t_res = ta.get("results", {})
        tg_meds = t_res.get("tg_medians_tps", {})
        tg_deltas = t_res.get("tg_median_pct_delta", {})
        pp_deltas = t_res.get("pp_median_pct_delta", {})
        for wl, pair in sorted(tg_meds.items()):
            for arm_key, verdict in (("base", "baseline"), ("cand", "pass")):
                entries.append(
                    {
                        "entry_id": f"gate-2026-12-18:halo-opt2:{arm_key}:{wl}",
                        "source_kind": "bench_results_json",
                        "source_path": rel,
                        "receipt_sha256": file_sha,
                        "parity_class": "Class 1",
                        "parity_sha": None,
                        "parity_note": "24/24 exact T=0 SHA parity reported (SHA string omitted in summary JSON).",
                        "parity_status": "bit_exact",
                        "date_utc": "2026-12-18",
                        "release_tag": "gate-2026-12-18",
                        "commit": "7d3f5a8" if arm_key == "cand" else "e3473b2",
                        "engine": "strata",
                        "arm": f"halo-opt2-{arm_key}",
                        "model": "Qwen3.8-Flash-Next",
                        "quant": "UD-Q4_K_XL",
                        "kv_cache": "int8",
                        "ctx_cap": 262144,
                        "ctx_bin": classify_ctx_bin(None, wl),
                        "prompt_tokens": None,
                        "workload": wl,
                        "hardware": "AMD Ryzen AI Max+ 395 / Radeon 8060S (gfx1151), 128 GiB UMA, ROCm 7.14.1",
                        "flags": ["hc_fused_wave32", "T=0"],
                        "metrics": make_metrics(
                            tg_med=pair.get(arm_key),
                            tg_delta_pct=tg_deltas.get(wl) if arm_key == "cand" else None,
                            pp_delta_pct=pp_deltas.get(wl) if arm_key == "cand" else None,
                            n_rounds=4,
                        ),
                        "verdict": verdict,
                        "notes": "halo-opt-2 hc_fused Wave32 gate (relaxed-drafting off at T=0).",
                    }
                )
        tb = data.get("track_B_halo_opt_3", {})
        if tb:
            tb_res = tb.get("results", {})
            entries.append(
                {
                    "entry_id": "gate-2026-12-18:halo-opt3:dflash2:multi",
                    "source_kind": "bench_results_json",
                    "source_path": rel,
                    "receipt_sha256": file_sha,
                    "parity_class": "Class 1",
                    "parity_sha": None,
                    "parity_note": "Rejected negative gate result (DFlash2 track B).",
                    "parity_status": "negative_rejected",
                    "date_utc": "2026-12-18",
                    "release_tag": "gate-2026-12-18",
                    "commit": normalize_commit(tb.get("branch")),
                    "engine": "strata-q4",
                    "arm": "halo-opt3-dflash2",
                    "model": "Qwen4-35B-A3B",
                    "quant": "UD-IQ3_XXS",
                    "kv_cache": "int8",
                    "ctx_cap": 131072,
                    "ctx_bin": "multi",
                    "prompt_tokens": None,
                    "workload": "track_B_dflash2",
                    "hardware": "AMD Ryzen AI Max+ 395 / Radeon 8060S (gfx1151), 128 GiB UMA, ROCm 7.14.1",
                    "flags": ["dflash2", "T=0"],
                    "metrics": make_metrics(n_rounds=4),
                    "verdict": "rejected",
                    "notes": sanitize_text(str(tb_res.get("verdict") or "NEGATIVE - do not merge")),
                }
            )
        return entries

    # 10. W2 U4 negative results (2026-12-10)
    if name == "w2-u4-negatives-2026-12-10.json":
        entries = []
        ts = extract_date_from_text(data.get("generated", ""), "2026-12-10")
        tracks = data.get("tracks", {})
        for tkey, td in sorted(tracks.items()):
            model = "Qwen4-35B-A3B" if "q4" in tkey or "dflash2" in tkey else "Qwen3.8-Flash-Next"
            quant = "UD-IQ3_XXS" if model == "Qwen4-35B-A3B" else "UD-Q4_K_XL"
            engine = "strata-q4" if model == "Qwen4-35B-A3B" else "strata"
            tg_delta = None
            tg_vals = td.get("tg_median_pct_delta_pm4_vs_prod") or td.get("tg_pct_delta_dfl_vs_off") or td.get("tg_median_pct_delta_on_vs_prod")
            if isinstance(tg_vals, dict) and "medium_16k_T0" in tg_vals:
                tg_delta = tg_vals["medium_16k_T0"]
            elif isinstance(tg_vals, dict) and "medium_16k" in tg_vals:
                tg_delta = tg_vals["medium_16k"]
            entries.append(
                {
                    "entry_id": f"w2-neg:{tkey}",
                    "source_kind": "bench_results_json",
                    "source_path": rel,
                    "receipt_sha256": file_sha,
                    "parity_class": "Class 1",
                    "parity_sha": None,
                    "parity_note": "Negative result archived per REPORTING_ETHIC Section 1.4.",
                    "parity_status": "negative_rejected",
                    "date_utc": ts,
                    "release_tag": "w2-negatives",
                    "commit": "unknown",
                    "engine": engine,
                    "arm": tkey,
                    "model": model,
                    "quant": quant,
                    "kv_cache": "int8",
                    "ctx_cap": 262144 if model == "Qwen3.8-Flash-Next" else 131072,
                    "ctx_bin": "multi",
                    "prompt_tokens": None,
                    "workload": tkey,
                    "hardware": "AMD Ryzen AI Max+ 395 / Radeon 8060S (gfx1151), 128 GiB UMA, ROCm 7.14.1",
                    "flags": ["ABBA-4r", "T=0"],
                    "metrics": make_metrics(tg_delta_pct=tg_delta, n_rounds=4),
                    "verdict": "rejected",
                    "notes": sanitize_text(str(td.get("verdict", "FALSIFIED (no merge)"))),
                }
            )
        return entries

    # 11. Inkling-2-Mini PHOTON 5,23 Phase A (Class 3 intentionally lossy)
    if name == "ik2_photon_phase_a_970c4cb.json":
        entries = []
        hw = normalize_hardware(data.get("system_identity"))
        commit = normalize_commit(data.get("tested_commit"))
        for row in data.get("gate_3_speed_mtp_debug_niah", {}).get("throughput_and_mtp_canary", []):
            depth = str(row["depth"])
            ptok = int(row["prompt_tokens"])
            for arm_key, verdict, p_status in (("ph0", "baseline", "n_a"), ("ph1", "opt_in_only", "lossy_opt_in")):
                ad = row[arm_key]
                entries.append(
                    {
                        "entry_id": f"ik2-photon:{arm_key}:{depth}",
                        "source_kind": "bench_results_json",
                        "source_path": rel,
                        "receipt_sha256": file_sha,
                        "parity_class": "Class 3",
                        "parity_sha": None,
                        "parity_note": "Class 3 lossy KV compression (IK2_PHOTON_523=1); opt-in only (fails KLD at 128k-250k).",
                        "parity_status": p_status,
                        "date_utc": "2026-12-20",
                        "release_tag": "branch:feat/ik2-photon-523",
                        "commit": commit,
                        "engine": "strata-ik2",
                        "arm": f"IK2_PHOTON_523={0 if arm_key == 'ph0' else 1}",
                        "model": "Inkling-2-Mini",
                        "quant": "UD-Q4_K_XL",
                        "kv_cache": "fp8",
                        "ctx_cap": int(row.get("ctx", ptok)),
                        "ctx_bin": classify_ctx_bin(ptok, depth),
                        "prompt_tokens": ptok,
                        "workload": f"ik2_{depth}",
                        "hardware": hw,
                        "flags": ["IK2_KV=fp8", f"IK2_PHOTON_523={0 if arm_key == 'ph0' else 1}"],
                        "metrics": make_metrics(
                            pp_med=ad.get("pp_tps"),
                            tg_med=ad.get("tg_draft_tps") or ad.get("tg_b1_tps"),
                            mtp_accept_pct=ad.get("mtp_accept_pct"),
                            mtp_accepted=ad.get("mtp_accepted"),
                            mtp_drafts=ad.get("mtp_drafts"),
                            n_rounds=1,
                        ),
                        "verdict": verdict,
                        "notes": f"Draft tg shown (b1={ad.get('tg_b1_tps')} tok/s); KV={ad.get('kv_gib')} GiB.",
                    }
                )
        return entries

    # 12. Class 2 KLD quant ladders
    if name == "qfn-true-bf16-kld-ladder-2026-12-18.json":
        entries = []
        ts = extract_date_from_text(data.get("date_utc", ""), "2026-12-18")
        hw = normalize_hardware(data.get("hardware", "A100-SXM4 (CUDA reference KLD ladder)"))
        for r in data.get("rungs", []):
            rung = str(r["rung"])
            entries.append(
                {
                    "entry_id": f"kld-qfn-bf16:{rung}",
                    "source_kind": "bench_results_json",
                    "source_path": rel,
                    "receipt_sha256": file_sha,
                    "parity_class": "Class 2",
                    "parity_sha": None,
                    "parity_note": "True-BF16 KLD reference ladder (20 chunks x 512 tokens, 5100 scored rows).",
                    "parity_status": "within_tolerance",
                    "date_utc": ts,
                    "release_tag": "kld-2026-12-18",
                    "commit": "unknown",
                    "engine": "llama-perplexity",
                    "arm": str(r.get("family", "ggml-unsloth")),
                    "model": "Qwen3.8-Flash-Next",
                    "quant": rung,
                    "kv_cache": "fp16",
                    "ctx_cap": 512,
                    "ctx_bin": "n/a",
                    "prompt_tokens": 5100,
                    "workload": "kld_true_bf16_ladder",
                    "hardware": hw,
                    "flags": ["b13435", "chunks=20", "n_ctx=512"],
                    "metrics": make_metrics(
                        kld_mean=r.get("mean_kld"),
                        kld_median=r.get("median_kld"),
                        kld_p99=r.get("p99_kld"),
                        ppl=r.get("ppl"),
                        top1_pct=r.get("top1_pct"),
                        n_rounds=1,
                    ),
                    "verdict": "informational",
                    "notes": f"Size {r.get('size_gb')} GB vs true-BF16 base PPL {r.get('base_ppl')}.",
                }
            )
        return entries

    if name == "halo-opt4-g2-qwen4-2026-12-18.json":
        entries = []
        ts = extract_date_from_text(data.get("date_utc", ""), "2026-12-18")
        hw = normalize_hardware(data.get("hardware", "NVIDIA L4 (CUDA reference KLD ladder)"))
        engines_meta = data.get("engines") or {}
        for r in data.get("rungs", []):
            rung = str(r["rung"])
            family = str(r.get("family", "ggml-unsloth"))
            is_stq = family == "stq-trellis" or "stq" in family.lower()
            if is_stq:
                engine = "basalt-bench" if "basalt-bench" in str(engines_meta.get("stq_trellis", "")) else "basalt-ada"
            else:
                engine = "llama-perplexity"
            note_parts: list[str] = []
            if r.get("trunk_gb") is not None:
                note_parts.append(f"Trunk {r['trunk_gb']} GB")
            elif r.get("total_gb") is not None:
                note_parts.append(f"Total {r['total_gb']} GB")
            elif r.get("size_gb") is not None:
                note_parts.append(f"Size {r['size_gb']} GB")
            bpw = r.get("routed_bpw") if r.get("routed_bpw") is not None else r.get("est_routed_bpw")
            if bpw is not None:
                prefix = "" if r.get("routed_bpw") is not None else "~"
                note_parts.append(f"{prefix}{bpw} bpw routed")
            notes = (", ".join(note_parts) + ".") if note_parts else "Unified Q8_0 KLD ladder rung."
            entries.append(
                {
                    "entry_id": f"kld-qwen4-q8:{rung}",
                    "source_kind": "bench_results_json",
                    "source_path": rel,
                    "receipt_sha256": file_sha,
                    "parity_class": "Class 2",
                    "parity_sha": None,
                    "parity_note": "Unified Q8_0 KLD reference ladder (12 chunks x 512 tokens, 3060 scored rows).",
                    "parity_status": "within_tolerance",
                    "date_utc": ts,
                    "release_tag": "kld-2026-12-18",
                    "commit": "unknown",
                    "engine": engine,
                    "arm": family,
                    "model": "Qwen4-35B-A3B",
                    "quant": rung,
                    "kv_cache": "fp16",
                    "ctx_cap": 512,
                    "ctx_bin": "n/a",
                    "prompt_tokens": 3060,
                    "workload": "kld_q8_ladder",
                    "hardware": hw,
                    "flags": ["chunks=12", "n_ctx=512"],
                    "metrics": make_metrics(
                        kld_mean=r.get("mean_kld"),
                        kld_median=r.get("median_kld"),
                        kld_p99=r.get("p99_kld"),
                        ppl=r.get("ppl"),
                        top1_pct=r.get("top1_pct"),
                        n_rounds=1,
                    ),
                    "verdict": "informational",
                    "notes": notes,
                }
            )
        return entries

    return []


def ingest_abba_receipt(
    root: pathlib.Path,
    path: pathlib.Path,
    *,
    release_tag: str = "unreleased",
    commit: str = "unknown",
    model: str = "Qwen3.8-Flash-Next",
    quant: str = "UD-Q4_K_XL",
    kv_cache: str = "int8",
    ctx_cap: int = 262144,
) -> list[dict[str, Any]]:
    """Ingest a jigs/abba-bench.py receipt JSON into notebook ledger entries."""
    rel = safe_relpath(root, path)
    file_sha = sha256_file(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data.get("results"), list):
        return parse_u4_abba_receipt(
            data,
            rel,
            file_sha,
            release_tag=release_tag,
            commit=commit or data.get("git_commit", "unknown"),
            date_utc=extract_date_from_text(data.get("timestamp_utc") or data.get("timestamp") or "", "2026-12-25"),
            source_kind="abba_bench_receipt",
            model=data.get("model", model),
            quant=data.get("quant", quant),
            kv_cache=data.get("kv_cache", kv_cache),
            ctx_cap=int(data.get("ctx_cap", ctx_cap)),
        )

    # Alternate compact abba-bench summary layout: {"arms": {arm: {wl: {...}}}}
    entries: list[dict[str, Any]] = []
    ts = extract_date_from_text(data.get("date_utc") or data.get("timestamp") or "", "2026-12-25")
    stem = path.stem
    for arm, wls in sorted((data.get("arms") or {}).items()):
        if not isinstance(wls, dict):
            continue
        for wl, wv in sorted(wls.items()):
            if not isinstance(wv, dict):
                continue
            pp_r = wv.get("pp_tps_rounds")
            tg_r = wv.get("tg_tps_rounds")
            sha = normalize_parity_sha(wv.get("parity_sha") or wv.get("sha256_out") or wv.get("output_sha256"))
            ptok = wv.get("prompt_tokens")
            entries.append(
                {
                    "entry_id": f"abba:{stem}:{arm}:{wl}",
                    "source_kind": "abba_bench_receipt",
                    "source_path": rel,
                    "receipt_sha256": file_sha,
                    "parity_class": wv.get("parity_class", "Class 1"),
                    "parity_sha": sha,
                    "parity_note": sanitize_text(wv.get("parity_note", "Ingested from abba-bench receipt.")),
                    "parity_status": "bit_exact" if wv.get("bit_exact") else ("n_a" if not sha else "within_tolerance"),
                    "date_utc": ts,
                    "release_tag": data.get("release_tag", release_tag),
                    "commit": normalize_commit(data.get("git_commit") or data.get("commit") or commit),
                    "engine": str(data.get("engine", "strata")),
                    "arm": str(arm),
                    "model": str(data.get("model", model)),
                    "quant": str(data.get("quant", quant)),
                    "kv_cache": str(data.get("kv_cache", kv_cache)),
                    "ctx_cap": int(data.get("ctx_cap", ctx_cap)),
                    "ctx_bin": classify_ctx_bin(ptok, wl),
                    "prompt_tokens": int(ptok) if ptok is not None else None,
                    "workload": str(wl),
                    "hardware": normalize_hardware(data.get("hardware")),
                    "flags": list(data.get("flags", []))[:24],
                    "metrics": make_metrics(
                        pp_rounds=pp_r,
                        tg_rounds=tg_r,
                        pp_med=wv.get("pp_tps_median"),
                        tg_med=wv.get("tg_tps_median"),
                        mtp_accept_pct=wv.get("mtp_accept_pct"),
                        n_rounds=int(wv.get("n_rounds", len(tg_r or []) or 1)),
                        infra_errors=int(wv.get("infra_errors", 0)),
                    ),
                    "verdict": str(wv.get("verdict", "informational")),
                    "notes": sanitize_text(wv.get("notes", f"Ingested from {rel}.")),
                }
            )
    return entries


def ingest_baseline_rollup(root: pathlib.Path, path: pathlib.Path) -> list[dict[str, Any]]:
    """Ingest a strata-live-baseline.py JSON or JSONL rollup file."""
    rel = safe_relpath(root, path)
    file_sha = sha256_file(path)
    raw = path.read_text(encoding="utf-8").strip()
    if path.suffix == ".jsonl":
        items = [json.loads(line) for line in raw.splitlines() if line.strip()]
    else:
        parsed = json.loads(raw)
        items = parsed if isinstance(parsed, list) else (parsed.get("rollups") or [parsed])

    entries: list[dict[str, Any]] = []
    for idx, item in enumerate(items):
        tag = str(item.get("tag") or item.get("window") or item.get("release_tag") or f"baseline-{idx}")
        wl = str(item.get("workload") or item.get("ctx_bin") or "live_soak")
        ptok = item.get("prompt_tokens")
        wl_slug = re.sub(r"[^A-Za-z0-9._-]+", "-", wl).strip("-") or "soak"
        tag_slug = re.sub(r"[^A-Za-z0-9._-]+", "-", tag).strip("-") or f"baseline-{idx}"
        entries.append(
            {
                "entry_id": f"baseline:{tag_slug}:{wl_slug}",
                "source_kind": "strata_live_baseline_rollup",
                "source_path": rel,
                "receipt_sha256": file_sha,
                "parity_class": "Infrastructure",
                "parity_sha": normalize_parity_sha(item.get("parity_sha")),
                "parity_note": "Live in-flight baseline soak rollup (strata-live-baseline.py).",
                "parity_status": "n_a",
                "date_utc": extract_date_from_text(item.get("date_utc") or item.get("end_utc") or "", "2026-12-25"),
                "release_tag": tag,
                "commit": normalize_commit(item.get("commit")),
                "engine": str(item.get("engine", "strata")),
                "arm": str(item.get("arm", "live-prod")),
                "model": str(item.get("model", "Qwen3.8-Flash-Next")),
                "quant": str(item.get("quant", "UD-Q4_K_XL")),
                "kv_cache": str(item.get("kv_cache", "int8")),
                "ctx_cap": int(item.get("ctx_cap", 262144)),
                "ctx_bin": item.get("ctx_bin") if item.get("ctx_bin") in CTX_BIN_ORDER else classify_ctx_bin(ptok, wl),
                "prompt_tokens": int(ptok) if ptok is not None else None,
                "workload": wl,
                "hardware": normalize_hardware(item.get("hardware")),
                "flags": ["live-soak"],
                "metrics": make_metrics(
                    pp_med=item.get("pp_tps_median"),
                    tg_med=item.get("tg_tps_median"),
                    tg_ci95_low=item.get("ci95_low") or item.get("tg_ci95_low"),
                    tg_ci95_high=item.get("ci95_high") or item.get("tg_ci95_high"),
                    n_rounds=int(item.get("n_samples", item.get("n_rounds", 0))),
                    infra_errors=int(item.get("infra_errors", 0)),
                ),
                "verdict": str(item.get("verdict", "baseline")),
                "notes": sanitize_text(item.get("notes", f"Rollup from {rel}.")),
            }
        )
    return entries


# --- Ledger I/O ---

def load_entries(path: pathlib.Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    out: list[dict[str, Any]] = []
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        s = line.strip()
        if not s:
            continue
        try:
            out.append(json.loads(s))
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{i}: invalid JSON ({exc})") from exc
    return out


def save_entries(path: pathlib.Path, entries: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(entries, key=lambda e: (e["date_utc"], e["model"], e["quant"], e["entry_id"]))
    lines = [json.dumps(e, sort_keys=True, separators=(",", ":")) for e in ordered]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


# --- Fail-Closed Validator ---

def scan_leaks(text: str, label: str) -> list[str]:
    errs: list[str] = []
    for kind, pat in LEAK_PATTERNS:
        m = pat.search(text)
        if m:
            errs.append(f"SANITIZE FAIL [{label}]: leaked {kind}: {m.group(0)!r}")
    return errs


def validate_notebook(
    root: pathlib.Path,
    *,
    check_rendered_doc: bool = True,
) -> list[str]:
    errors: list[str] = []
    entries_path = root / ENTRIES_REL
    schema_path = root / SCHEMA_REL
    comp_path = root / COMPETITORS_REL
    comp_schema_path = root / COMPETITORS_SCHEMA_REL
    roof_path = root / ROOFLINE_REL
    doc_path = root / OUTPUT_REL

    for req in (entries_path, schema_path, comp_path, comp_schema_path):
        if not req.is_file():
            errors.append(f"MISSING REQUIRED FILE: {req.relative_to(root)}")
    if errors:
        return errors

    if jsonschema is None:
        return [
            "SETUP FAIL: jsonschema is required for fail-closed schema validation "
            "(install jsonschema to run validator)"
        ]

    # 1. Validate entries.jsonl
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    validator = jsonschema.Draft202012Validator(schema)
    try:
        entries = load_entries(entries_path)
    except ValueError as exc:
        return [str(exc)]

    if not entries:
        errors.append(f"EMPTY LEDGER: {ENTRIES_REL} has 0 entries")

    seen_ids: set[str] = set()
    sha_cache: dict[str, str] = {}
    for idx, e in enumerate(entries, 1):
        eid = e.get("entry_id", f"row#{idx}")
        if eid in seen_ids:
            errors.append(f"DUPLICATE entry_id: {eid}")
        seen_ids.add(eid)

        if validator is not None:
            for verr in validator.iter_errors(e):
                loc = ".".join(str(p) for p in verr.path) or "<root>"
                errors.append(f"SCHEMA FAIL [{ENTRIES_REL}:{idx} {eid} {loc}]: {verr.message}")

        # Receipt SHA & file existence
        src = e.get("source_path", "")
        rsha = e.get("receipt_sha256", "")
        if not isinstance(rsha, str) or not HEX64_RE.match(rsha):
            errors.append(f"RECEIPT SHA FAIL [{eid}]: invalid or missing receipt_sha256={rsha!r}")
        if not isinstance(src, str) or not src or src.startswith("/") or ".." in src:
            errors.append(f"SOURCE PATH FAIL [{eid}]: unsafe or missing source_path={src!r}")
        else:
            src_fp = root / src
            if not src_fp.is_file():
                errors.append(f"RECEIPT MISSING [{eid}]: {src} does not exist")
            else:
                if src not in sha_cache:
                    sha_cache[src] = sha256_file(src_fp)
                if sha_cache[src] != rsha:
                    errors.append(
                        f"RECEIPT SHA MISMATCH [{eid}]: {src} expected {rsha[:12]}... actual {sha_cache[src][:12]}..."
                    )

        # REPORTING_ETHIC §1 / §4 rules
        if e.get("parity_class") == "Class 1" and e.get("parity_status") == "bit_exact":
            psha = e.get("parity_sha")
            if psha is not None and not HEX_PARITY_RE.match(str(psha)):
                errors.append(f"PARITY SHA FAIL [{eid}]: malformed parity_sha={psha!r}")
            if psha is None and not e.get("parity_note"):
                errors.append(f"PARITY NOTE FAIL [{eid}]: bit_exact row without parity_sha needs parity_note")

        metrics = e.get("metrics", {})
        if isinstance(metrics, dict) and metrics.get("tg_tps_rounds"):
            for req_m in ("tg_tps_median", "tg_tps_iqr", "tg_tps_min", "tg_tps_max"):
                if metrics.get(req_m) is None:
                    errors.append(f"SPREAD FAIL [{eid}]: raw tg_tps_rounds present without {req_m}")

        if PLACEHOLDER_RE.search(json.dumps(e.get("receipt_sha256", ""))):
            errors.append(f"PLACEHOLDER FAIL [{eid}]: placeholder in receipt_sha256")

    errors.extend(scan_leaks(entries_path.read_text(encoding="utf-8"), ENTRIES_REL))

    # 2. Validate competitors.yaml
    comp_schema = json.loads(comp_schema_path.read_text(encoding="utf-8"))
    comp_validator = jsonschema.Draft202012Validator(comp_schema) if jsonschema else None
    comp_raw = comp_path.read_text(encoding="utf-8")
    try:
        comp_data = yaml.safe_load(comp_raw)
    except yaml.YAMLError as exc:
        return errors + [f"YAML FAIL [{COMPETITORS_REL}]: {exc}"]

    if comp_validator is not None:
        for verr in comp_validator.iter_errors(comp_data):
            loc = ".".join(str(p) for p in verr.path) or "<root>"
            errors.append(f"SCHEMA FAIL [{COMPETITORS_REL} {loc}]: {verr.message}")

    comp_ids: set[str] = set()
    for item in (comp_data or {}).get("entries", []) if isinstance(comp_data, dict) else []:
        cid = item.get("id", "<missing>")
        if cid in comp_ids:
            errors.append(f"DUPLICATE competitor id: {cid}")
        comp_ids.add(cid)

        skind = item.get("source_kind")
        surl = str(item.get("source_url") or "")
        if PLACEHOLDER_RE.search(surl) or PLACEHOLDER_RE.search(str(item.get("repo_url") or "")):
            errors.append(f"UNVERIFIED CITE [{cid}]: placeholder URL detected ({surl!r})")
        if skind == "published_url":
            if not HTTPS_URL_RE.match(surl):
                errors.append(f"UNVERIFIED CITE [{cid}]: published_url must be valid https:// URL (got {surl!r})")
        elif skind in {"local_shootout_receipt", "local_repo_doc"}:
            ssha = item.get("source_receipt_sha256")
            if not ssha or not HEX64_RE.match(str(ssha)):
                errors.append(f"COMPETITOR SHA FAIL [{cid}]: missing/invalid source_receipt_sha256")
            if not surl or surl.startswith("/") or ".." in surl:
                errors.append(f"COMPETITOR PATH FAIL [{cid}]: unsafe source_url={surl!r}")
            else:
                sfp = root / surl
                if not sfp.is_file():
                    errors.append(f"COMPETITOR SOURCE MISSING [{cid}]: {surl}")
                else:
                    if surl not in sha_cache:
                        sha_cache[surl] = sha256_file(sfp)
                    if ssha and sha_cache[surl] != ssha:
                        errors.append(
                            f"COMPETITOR SHA MISMATCH [{cid}]: {surl} expected {ssha[:12]}... actual {sha_cache[surl][:12]}..."
                        )
        else:
            errors.append(f"COMPETITOR SOURCE KIND FAIL [{cid}]: unknown source_kind={skind!r}")

        if item.get("status") == "ok" and item.get("pp_tps") is None and item.get("tg_tps") is None:
            errors.append(f"COMPETITOR METRIC FAIL [{cid}]: status=ok requires pp_tps or tg_tps")

    errors.extend(scan_leaks(comp_raw, COMPETITORS_REL))

    # 3. Validate roofline.yaml if present
    if roof_path.is_file():
        roof_raw = roof_path.read_text(encoding="utf-8")
        errors.extend(scan_leaks(roof_raw, ROOFLINE_REL))
        try:
            roof_data = yaml.safe_load(roof_raw)
        except yaml.YAMLError as exc:
            return errors + [f"YAML FAIL [{ROOFLINE_REL}]: {exc}"]
        if not isinstance(roof_data, dict):
            errors.append(f"ROOFLINE FAIL [{ROOFLINE_REL}]: top-level YAML must be a mapping")
        else:
            refs = roof_data.get("references")
            if not isinstance(refs, list):
                errors.append(f"ROOFLINE FAIL [{ROOFLINE_REL}]: 'references' must be a list")
                refs = []
            for idx, ref in enumerate(refs, 1):
                if not isinstance(ref, dict):
                    errors.append(f"ROOFLINE FAIL [{ROOFLINE_REL}#{idx}]: reference must be a mapping")
                    continue
                rlabel = f"{ref.get('model', '?')}/{ref.get('quant', '?')}#{idx}"
                for pk, sk, required in (
                    ("source_path", "source_receipt_sha256", True),
                    ("cross_check_path", "cross_check_sha256", False),
                ):
                    rp = ref.get(pk)
                    rs = ref.get(sk)
                    if not required and rp is None and rs is None:
                        continue
                    if not isinstance(rp, str) or not rp.strip() or rp.startswith("/") or ".." in rp:
                        errors.append(f"ROOFLINE PATH FAIL [{rlabel}]: missing or unsafe {pk}={rp!r}")
                        continue
                    if not isinstance(rs, str) or not HEX64_RE.match(rs):
                        errors.append(f"ROOFLINE SHA FAIL [{rlabel}]: missing or invalid {sk}={rs!r} for {rp}")
                        continue
                    fp = root / rp
                    if not fp.is_file():
                        errors.append(f"ROOFLINE SOURCE MISSING [{rlabel}]: {rp}")
                    else:
                        if rp not in sha_cache:
                            sha_cache[rp] = sha256_file(fp)
                        if sha_cache[rp] != rs:
                            errors.append(
                                f"ROOFLINE SHA MISMATCH [{rlabel}]: {rp} expected {rs[:12]}... actual {sha_cache[rp][:12]}..."
                            )

    # 4. Validate rendered Markdown doc sanitization if present
    if check_rendered_doc and doc_path.is_file():
        errors.extend(scan_leaks(doc_path.read_text(encoding="utf-8"), OUTPUT_REL))

    return errors


# --- Deterministic Renderer ---

def fmt_num(v: float | None, digits: int = 1) -> str:
    if v is None:
        return "—"
    if digits == 0:
        return f"{v:,.0f}"
    return f"{v:,.{digits}f}"


def fmt_pp_tg(pp: float | None, tg: float | None, tg_digits: int = 1) -> str:
    if pp is None and tg is None:
        return "—"
    return f"{fmt_num(pp, 1)} / {fmt_num(tg, tg_digits)}"


def fmt_med_iqr(med: float | None, iqr: float | None, digits: int = 1) -> str:
    if med is None:
        return "—"
    if iqr is not None and iqr > 0:
        return f"{med:,.{digits}f} ({iqr:.{digits}f})"
    return f"{med:,.{digits}f}"


def md_receipt_link(source_path: str, label: str | None = None) -> str:
    text = label or pathlib.Path(source_path).stem
    # docs/RESULTS_NOTEBOOK.md sits inside docs/, so prefix ../ for repo-root paths
    return f"[`{text}`](../{source_path})"


def render_notebook(root: pathlib.Path) -> str:
    entries = load_entries(root / ENTRIES_REL)
    comp_data = yaml.safe_load((root / COMPETITORS_REL).read_text(encoding="utf-8")) or {}
    competitors = comp_data.get("entries", [])
    roof_path = root / ROOFLINE_REL
    roof_data = yaml.safe_load(roof_path.read_text(encoding="utf-8")) if roof_path.is_file() else {}
    roof_by_mq = {
        (r["model"], r["quant"]): r for r in roof_data.get("references", [])
    }

    latest_date = max((e["date_utc"] for e in entries), default="unknown")
    n_class1 = sum(1 for e in entries if e["parity_class"] == "Class 1" and e["verdict"] != "rejected")
    n_class2 = sum(1 for e in entries if e["parity_class"] == "Class 2")
    n_class3 = sum(1 for e in entries if e["parity_class"] == "Class 3")
    n_neg = sum(1 for e in entries if e["verdict"] == "rejected")

    out: list[str] = []
    out.append("# UnbiasedHalo Results Notebook")
    out.append("")
    out.append(
        "<!-- Auto-generated deterministically by tools/render_results_notebook.py — "
        "edit bench/notebook/ ledgers, not this file. -->"
    )
    out.append("")
    out.append(
        f"> **Latest receipt:** `{latest_date}` · **Entries:** `{len(entries)}` "
        f"(`{n_class1}` Class 1, `{n_class2}` Class 2 KLD, `{n_class3}` Class 3 lossy, `{n_neg}` rejected negatives) · "
        f"**Competitor refs:** `{len(competitors)}` · "
        "**Validator:** `python3 tools/render_results_notebook.py --validate`"
    )
    out.append("")
    out.append(
        "Living, GitHub-friendly performance and parity ledger aligned with "
        "[`docs/REPORTING_ETHIC.md`](REPORTING_ETHIC.md) and [`docs/RELEASE_SOP.md`](RELEASE_SOP.md). "
        "Every UnbiasedHalo row traces to a committed receipt with verified SHA-256; "
        "community/competitor references live separately in "
        "[`bench/notebook/competitors.yaml`](../bench/notebook/competitors.yaml) "
        "with mandatory source URL/receipt, date, quant/ctx/flags, and comparability tag."
    )
    out.append("")

    # --- Section 1: Summary Comparison ---
    out.append("## 1. Summary: Latest vs Prior Release vs Competitor vs Roofline")
    out.append("")
    out.append(
        "Grouped by `(model, quant, ctx_bin)` for `Class 1` non-rejected `gfx1151` throughput runs. "
        "Competitor column prefers `apples_to_apples` over `directional`; see Section 3 for KV/ctx caveats. "
        "Roofline is theoretical `256 GB/s` bus ceiling from [`bench/notebook/roofline.yaml`](../bench/notebook/roofline.yaml)."
    )
    out.append("")
    out.append("| Model (`Quant`) | Ctx | Latest `pp / tg` | Prior `pp / tg` | Competitor `pp / tg` | Roofline `tg` |")
    out.append("|---|---|---:|---:|---:|---:|")

    def bin_key(b: str) -> int:
        return CTX_BIN_ORDER.index(b) if b in CTX_BIN_ORDER else 99

    c1_released = [
        e for e in entries
        if e["parity_class"] == "Class 1"
        and e["verdict"] in {"released", "pass"}
        and e["ctx_bin"] in {"~3.2k", "~8k", "~16k", "~64k", "~128k", "~250k+"}
        and "T2" not in e["workload"]
        and e["arm"] != "T=2"
        and (e["metrics"].get("pp_tps_median") is not None or e["metrics"].get("tg_tps_median") is not None)
    ]
    by_mqc: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for e in c1_released:
        by_mqc[(e["model"], e["quant"], e["ctx_bin"])].append(e)

    comp_by_mqc: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for c in competitors:
        if c.get("status") == "ok" and (c.get("pp_tps") is not None or c.get("tg_tps") is not None):
            comp_by_mqc[(c["model"], c["quant"], c["ctx_bin"])].append(c)

    for (model, quant, cbin) in sorted(by_mqc.keys(), key=lambda k: (k[0], k[1], bin_key(k[2]))):
        rows = sorted(
            by_mqc[(model, quant, cbin)],
            key=lambda r: (r["date_utc"], release_tag_sort_key(r["release_tag"]), r["entry_id"]),
        )
        latest = rows[-1]
        # Find prior release (different release_tag if available)
        priors = [r for r in rows[:-1] if r["release_tag"] != latest["release_tag"]]
        prior = priors[-1] if priors else None

        lm = latest["metrics"]
        latest_cell = f"`{fmt_pp_tg(lm.get('pp_tps_median'), lm.get('tg_tps_median'))}` ({latest['release_tag']})"
        if prior:
            pm = prior["metrics"]
            prior_cell = f"`{fmt_pp_tg(pm.get('pp_tps_median'), pm.get('tg_tps_median'))}` ({prior['release_tag']})"
        else:
            prior_cell = "—"

        comps = comp_by_mqc.get((model, quant, cbin), [])
        if comps:
            # Prefer apples_to_apples, then highest tg_tps
            comps_sorted = sorted(
                comps,
                key=lambda c: (0 if c["comparability"] == "apples_to_apples" else 1, -(c.get("tg_tps") or 0.0)),
            )
            bc = comps_sorted[0]
            ctag = "a2a" if bc["comparability"] == "apples_to_apples" else "dir"
            comp_cell = f"`{fmt_pp_tg(bc.get('pp_tps'), bc.get('tg_tps'))}` ({bc['engine']}, {ctag})"
        else:
            comp_cell = "—"

        roof = roof_by_mq.get((model, quant))
        if roof:
            roof_cell = f"`{roof['ceiling_256gbs_low_tg']:.0f}–{roof['ceiling_256gbs_high_tg']:.0f}`"
        else:
            roof_cell = "—"

        out.append(f"| **{model}** (`{quant}`) | `{cbin}` | {latest_cell} | {prior_cell} | {comp_cell} | {roof_cell} |")

    out.append("")
    out.append(
        "*`a2a` = apples-to-apples (same host/pack/KV/ctx/prompts); `dir` = directional (differs in KV, ctx, backend, or harness). "
        "Note: `v0.5.0` ABBA uses greedy `T=0` (`medium_16k`/`62k`) while `v0.4.2` shootout used `~3.2k`/`~8k`/`~64k`; "
        "see Section 2 for exact prompt counts and IQR spreads.*"
    )
    out.append("")

    # --- Section 2: UnbiasedHalo Ledger ---
    out.append("## 2. UnbiasedHalo Provable Ledger (`bench/notebook/entries.jsonl`)")
    out.append("")
    out.append("### 2.1 Class 1 Throughput & Deterministic Parity")
    out.append("")

    c1_all = [
        e for e in entries
        if e["parity_class"] == "Class 1" and e["verdict"] != "rejected"
    ]
    c1_by_mq: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for e in c1_all:
        c1_by_mq[(e["model"], e["quant"])].append(e)

    for (model, quant) in sorted(c1_by_mq.keys()):
        out.append(f"#### {model} (`{quant}`)")
        out.append("")
        out.append("| Release / Arm | Ctx | `pp` med (IQR) | `tg` med (IQR) | MTP% | Parity SHA | Receipt |")
        out.append("|---|---|---:|---:|---:|---|---|")
        rows = sorted(
            c1_by_mq[(model, quant)],
            key=lambda r: (r["date_utc"], release_tag_sort_key(r["release_tag"]), bin_key(r["ctx_bin"]), r["workload"], r["arm"]),
        )
        for r in rows:
            m = r["metrics"]
            arm_short = r["arm"] if len(r["arm"]) <= 20 else r["arm"][:17] + "..."
            wl_tag = " T2" if "_T2" in r["workload"] else (" T1" if r["release_tag"] == "v0.4.8" and "_T1" in r["workload"] else "")
            rel_arm = f"`{r['release_tag']}` / `{arm_short}{wl_tag}`"
            pp_c = fmt_med_iqr(m.get("pp_tps_median"), m.get("pp_tps_iqr"), 1)
            tg_c = fmt_med_iqr(m.get("tg_tps_median"), m.get("tg_tps_iqr"), 2)
            mtp_c = f"{m['mtp_accept_pct']:.1f}%" if m.get("mtp_accept_pct") is not None else "—"
            psha = f"`{r['parity_sha'][:12]}`" if r.get("parity_sha") else f"`{r['parity_status']}`"
            out.append(
                f"| {rel_arm} | `{r['ctx_bin']}` | `{pp_c}` | `{tg_c}` | {mtp_c} | {psha} | {md_receipt_link(r['source_path'])} |"
            )
        out.append("")

    # 2.2 Class 2 & Class 3 (explicitly separated per REPORTING_ETHIC §1.1)
    c23 = [e for e in entries if e["parity_class"] in {"Class 2", "Class 3"}]
    if c23:
        out.append("### 2.2 Class 2 (Quantization KLD) & Class 3 (Lossy Opt-In)")
        out.append("")
        out.append("| Class | Model (`Quant`) | Arm / Ctx | Metric | Verdict | Receipt |")
        out.append("|---|---|---|---|---|---|")
        for r in sorted(c23, key=lambda x: (x["parity_class"], x["model"], x["quant"], bin_key(x["ctx_bin"]), x["arm"])):
            m = r["metrics"]
            if r["parity_class"] == "Class 2":
                metric = f"KLD `{m.get('kld_mean', 0):.4f}`, top1 `{m.get('top1_pct', 0):.1f}%`, PPL `{m.get('ppl', 0):.3f}`"
            else:
                metric = f"`{fmt_pp_tg(m.get('pp_tps_median'), m.get('tg_tps_median'))}` tok/s"
                if m.get("mtp_accept_pct") is not None:
                    metric += f", MTP `{m['mtp_accept_pct']:.1f}%`"
            out.append(
                f"| `{r['parity_class']}` | **{r['model']}** (`{r['quant']}`) | `{r['arm']}` / `{r['ctx_bin']}` | {metric} | `{r['verdict']}` | {md_receipt_link(r['source_path'])} |"
            )
        out.append("")

    # 2.3 Negative / Rejected Results (REPORTING_ETHIC §1.4)
    negs = [e for e in entries if e["verdict"] == "rejected"]
    if negs:
        out.append("### 2.3 Rejected / Negative Results")
        out.append("")
        out.append("| Date | Model | Arm / Experiment | Delta / Result | Receipt |")
        out.append("|---|---|---|---|---|")
        for r in sorted(negs, key=lambda x: (x["date_utc"], x["model"], x["entry_id"])):
            m = r["metrics"]
            if m.get("tg_delta_pct") is not None:
                res = f"`{m['tg_delta_pct']:+.2f}%` tg — {r.get('notes', '')}"
            elif m.get("tg_tps_median") is not None:
                res = f"`{fmt_pp_tg(m.get('pp_tps_median'), m.get('tg_tps_median'))}` — {r.get('notes', '')}"
            else:
                res = r.get("notes", "rejected")
            if len(res) > 95:
                res = res[:92] + "..."
            wl_tag = " T2" if "_T2" in r["workload"] else (" T1" if "_T1" in r["workload"] else "")
            out.append(f"| `{r['date_utc']}` | {r['model']} | `{r['arm']}{wl_tag}` ({r['ctx_bin']}) | {res} | {md_receipt_link(r['source_path'])} |")
        out.append("")

    # 2.4 Infrastructure & Hygiene Receipts
    infra = [e for e in entries if e["parity_class"] == "Infrastructure"]
    if infra:
        out.append("### 2.4 Infrastructure, Parity & Soak Receipts")
        out.append("")
        out.append("| Release | Arm / Gate | Parity SHA | Summary | Receipt |")
        out.append("|---|---|---|---|---|")
        for r in sorted(infra, key=lambda x: (x["date_utc"], release_tag_sort_key(x["release_tag"]), x["entry_id"])):
            psha = f"`{r['parity_sha'][:12]}`" if r.get("parity_sha") else "`n/a`"
            note = r.get("notes", "")
            if len(note) > 90:
                note = note[:87] + "..."
            out.append(f"| `{r['release_tag']}` | `{r['arm']}` | {psha} | {note} | {md_receipt_link(r['source_path'])} |")
        out.append("")

    # --- Section 3: Competitor Reference Ledger ---
    out.append("## 3. Community & Competitor Reference Ledger (`bench/notebook/competitors.yaml`)")
    out.append("")
    out.append(
        "External and cross-engine Strix Halo (`gfx1151`) baselines kept **separate** from UnbiasedHalo's "
        "release ledger. Unverified citations (missing URL/receipt SHA, date, quant, ctx, flags, or "
        "comparability tag) fail validation."
    )
    out.append("")
    out.append("| Engine (`Ver`) | Model (`Quant`) | Ctx / KV | `pp / tg` | Match | Source |")
    out.append("|---|---|---|---:|---|---|")
    for c in sorted(competitors, key=lambda x: (x["model"], x["quant"], bin_key(x["ctx_bin"]), x["engine"], x["id"])):
        eng = f"**{c['engine']}** (`{c['version_or_commit']}`)"
        cap_k = f" ({c['ctx_cap'] // 1024}k cap)" if c.get("ctx_cap") and c["ctx_bin"] == "~64k" and c["engine"] == "gufo" else ""
        ctx_kv = f"`{c['ctx_bin']}{cap_k}` / `{c['kv_cache']}`"
        if c["status"] == "oom":
            perf = "OOM"
        else:
            perf = f"`{fmt_pp_tg(c.get('pp_tps'), c.get('tg_tps'))}`"
        match = "`apples_to_apples`" if c["comparability"] == "apples_to_apples" else "`directional`"
        surl = c["source_url"]
        if c["source_kind"] == "published_url":
            src_cell = f"[link ({c['source_date']})]({surl})"
        else:
            src_cell = f"{md_receipt_link(surl, pathlib.Path(surl).stem)} ({c['source_date']})"
        out.append(f"| {eng} | {c['model']} (`{c['quant']}`) | {ctx_kv} | {perf} | {match} | {src_cell} |")
    out.append("")

    # --- Section 4: Workflow ---
    out.append("## 4. Logging New Runs & Running the Validator")
    out.append("")
    out.append("```bash")
    out.append("# Re-ingest all committed bench/results/*.json artifacts")
    out.append("python3 tools/render_results_notebook.py --ingest-results")
    out.append("")
    out.append("# Ingest a new ABBA bench receipt or live baseline soak rollup")
    out.append("python3 tools/render_results_notebook.py --ingest-abba bench/results/<receipt>.json --release-tag v0.6.0 --commit <sha>")
    out.append("python3 tools/render_results_notebook.py --ingest-baseline bench/results/<rollup>.jsonl")
    out.append("")
    out.append("# Validate schema, receipt SHA-256s, competitor cites, and REPORTING_ETHIC sanitization")
    out.append("python3 tools/render_results_notebook.py --render")
    out.append("python3 tools/render_results_notebook.py --check")
    out.append("")
    out.append("# Negative-control selftest (proves every validator check fails closed)")
    out.append("python3 -m unittest tools.test_results_notebook -v")
    out.append("```")
    out.append("")

    return "\n".join(out)


# --- Main ---

def cmd_ingest_results(root: pathlib.Path) -> int:
    entries_path = root / ENTRIES_REL
    existing = load_entries(entries_path)
    # Preserve non-bench_results_json entries (abba_bench_receipt, strata_live_baseline_rollup, manual_verified)
    kept = [e for e in existing if e.get("source_kind") != "bench_results_json"]
    fresh: list[dict[str, Any]] = []
    results_dir = root / RESULTS_DIR_REL
    for p in sorted(results_dir.glob("*.json")):
        fresh.extend(ingest_bench_results_file(root, p))
    save_entries(entries_path, kept + fresh)
    print(f"INGESTED: {len(fresh)} entries from {RESULTS_DIR_REL} (kept {len(kept)} non-results entries) -> {ENTRIES_REL}")
    return 0


def cmd_ingest_abba(root: pathlib.Path, args: argparse.Namespace) -> int:
    entries_path = root / ENTRIES_REL
    existing = load_entries(entries_path)
    target = pathlib.Path(args.ingest_abba)
    if not target.is_absolute():
        target = root / target
    added = ingest_abba_receipt(
        root,
        target,
        release_tag=args.release_tag,
        commit=args.commit,
        model=args.model,
        quant=args.quant,
        kv_cache=args.kv_cache,
        ctx_cap=args.ctx_cap,
    )
    if not added:
        print(f"FAIL: no entries parsed from {args.ingest_abba}", file=sys.stderr)
        return 1
    by_id = {e["entry_id"]: e for e in existing}
    for e in added:
        by_id[e["entry_id"]] = e
    save_entries(entries_path, list(by_id.values()))
    print(f"INGESTED: {len(added)} abba-bench entries from {args.ingest_abba} -> {ENTRIES_REL}")
    return 0


def cmd_ingest_baseline(root: pathlib.Path, args: argparse.Namespace) -> int:
    entries_path = root / ENTRIES_REL
    existing = load_entries(entries_path)
    target = pathlib.Path(args.ingest_baseline)
    if not target.is_absolute():
        target = root / target
    added = ingest_baseline_rollup(root, target)
    if not added:
        print(f"FAIL: no entries parsed from {args.ingest_baseline}", file=sys.stderr)
        return 1
    by_id = {e["entry_id"]: e for e in existing}
    for e in added:
        by_id[e["entry_id"]] = e
    save_entries(entries_path, list(by_id.values()))
    print(f"INGESTED: {len(added)} baseline rollup entries from {args.ingest_baseline} -> {ENTRIES_REL}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(DEFAULT_ROOT), help="Repository root directory")
    ap.add_argument("--ingest-results", action="store_true", help="Ingest all bench/results/*.json into entries.jsonl")
    ap.add_argument("--ingest-abba", metavar="PATH", help="Ingest an abba-bench.py receipt JSON into entries.jsonl")
    ap.add_argument("--ingest-baseline", metavar="PATH", help="Ingest a strata-live-baseline.py JSON/JSONL rollup")
    ap.add_argument("--release-tag", default="unreleased", help="Release tag override for --ingest-abba")
    ap.add_argument("--commit", default="unknown", help="Git commit override for --ingest-abba")
    ap.add_argument("--model", default="Qwen3.8-Flash-Next", help="Model name override for --ingest-abba")
    ap.add_argument("--quant", default="UD-Q4_K_XL", help="Quant override for --ingest-abba")
    ap.add_argument("--kv-cache", default="int8", help="KV cache override for --ingest-abba")
    ap.add_argument("--ctx-cap", type=int, default=262144, help="Context cap override for --ingest-abba")
    ap.add_argument("--validate", action="store_true", help="Validate schemas, SHAs, competitor cites, and sanitization")
    ap.add_argument("--render", action="store_true", help="Validate inputs and write docs/RESULTS_NOTEBOOK.md")
    ap.add_argument("--check", action="store_true", help="Validate and fail if docs/RESULTS_NOTEBOOK.md is stale")
    args = ap.parse_args(argv)

    root = pathlib.Path(args.root).resolve()
    did_action = False

    if args.ingest_results:
        did_action = True
        rc = cmd_ingest_results(root)
        if rc != 0:
            return rc

    if args.ingest_abba:
        did_action = True
        rc = cmd_ingest_abba(root, args)
        if rc != 0:
            return rc

    if args.ingest_baseline:
        did_action = True
        rc = cmd_ingest_baseline(root, args)
        if rc != 0:
            return rc

    if args.render:
        did_action = True
        errs = validate_notebook(root, check_rendered_doc=False)
        if errs:
            for e in errs:
                print(e, file=sys.stderr)
            print(f"FAIL: {len(errs)} validation error(s); refusing to render {OUTPUT_REL}", file=sys.stderr)
            return 1
        rendered = render_notebook(root)
        leak_errs = scan_leaks(rendered, OUTPUT_REL)
        if leak_errs:
            for e in leak_errs:
                print(e, file=sys.stderr)
            return 1
        out_path = root / OUTPUT_REL
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered, encoding="utf-8")
        print(f"RENDERED: {OUTPUT_REL} ({len(rendered.splitlines())} lines)")

    if args.validate or args.check or not did_action:
        errs = validate_notebook(root, check_rendered_doc=True)
        if errs:
            for e in errs:
                print(e, file=sys.stderr)
            print(f"FAIL: {len(errs)} validation error(s)", file=sys.stderr)
            return 1
        if args.check:
            out_path = root / OUTPUT_REL
            if not out_path.is_file():
                print(f"FAIL: {OUTPUT_REL} does not exist (run --render)", file=sys.stderr)
                return 1
            expected = render_notebook(root)
            actual = out_path.read_text(encoding="utf-8")
            if actual != expected:
                print(f"FAIL: {OUTPUT_REL} is out of date vs ledger (run --render)", file=sys.stderr)
                return 1
        entries = load_entries(root / ENTRIES_REL)
        comps = (yaml.safe_load((root / COMPETITORS_REL).read_text(encoding="utf-8")) or {}).get("entries", [])
        print(
            f"PASS: {len(entries)} ledger entries, {len(comps)} competitor references, "
            f"schemas/SHAs/citations/sanitization verified"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
