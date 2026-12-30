#!/usr/bin/env python3
"""Summarize DSpark acceptance telemetry from `DS4_ROUND_LOG` (strata-dsv41) and engine stderr.

Engine round-log format (v2, current):
    tag  kept  accepted  pos  ndrafts  conf_0 ... conf_{ndrafts-1}
`kept` = drafts that passed the confidence floor and were verified (0 if the floor cut all of them);
`accepted` = drafts the trunk kept; `pos` = context position the round decodes after; `ndrafts` =
drafts the drafter produced; confidences are the drafter's sigmoid scores for every draft (kept or not).
Lines are classified as v2 iff they have at least 5 columns and columns 3/4 (pos, ndrafts) are integer
tokens; a v2 line must then have exactly `5 + ndrafts` columns (so `ndrafts=0`, 5 columns, is valid).
Any other line is parsed as legacy `tag kept accepted conf_0 ...` (no pos/ndrafts) iff every column from 3
onward parses as a float; legacy accepts any number of confidences (including zero). Malformed lines are
skipped with a warning rather than silently misparsed.

Usage:
    python3 tools/dsv41/dspark_rounds.py --round-log run.rounds.tsv [--engine-stderr run.err] [--json out.json]

The parser is deterministic and host-only; no model or GPU is needed.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path


_INT_TOKEN = re.compile(r"^[+-]?[0-9]+$")


def _is_int_token(token: str) -> bool:
    return bool(_INT_TOKEN.match(token))


def parse_round_log(path: Path | str) -> tuple[list[dict], list[str]]:
    """Parse a DS4_ROUND_LOG file into round dicts and a list of malformed-line warnings."""
    rounds: list[dict] = []
    warnings: list[str] = []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for lineno, raw in enumerate(f, 1):
            line = raw.rstrip("\n")
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            try:
                if len(parts) < 3:
                    raise ValueError("expected at least 3 columns")
                tag = parts[0]
                keep = int(parts[1])
                acc = int(parts[2])
                if keep < 0 or acc < 0 or acc > keep:
                    raise ValueError("invalid accepted/kept counts")
                if len(parts) >= 5 and _is_int_token(parts[3]) and _is_int_token(parts[4]):
                    # v2: tag keep accepted pos ndrafts conf_0 ... conf_{ndrafts-1}
                    pos = int(parts[3])
                    ndrafts = int(parts[4])
                    if ndrafts < 0:
                        raise ValueError("negative ndrafts")
                    if len(parts) != 5 + ndrafts:
                        raise ValueError(
                            f"v2 column count {len(parts)} != 5 + ndrafts ({5 + ndrafts})")
                    conf = [float(x) for x in parts[5:]]
                    if ndrafts < keep:
                        raise ValueError("ndrafts < kept")
                else:
                    # legacy: tag keep accepted conf_0 ... conf_{N-1} (any N, including 0)
                    pos = None
                    try:
                        conf = [float(x) for x in parts[3:]]
                    except ValueError:
                        raise ValueError("columns from 3 onward are neither v2 pos/ndrafts nor float confidences")
                    ndrafts = len(conf)
                rounds.append({"line": lineno, "tag": tag, "keep": keep, "accepted": acc, "pos": pos,
                               "ndrafts": ndrafts, "conf": conf})
            except (ValueError, IndexError) as e:
                warnings.append(f"line {lineno}: {e}: {line!r}")
    return rounds, warnings


def _quantile(sorted_vals: list[float], q: float) -> float | None:
    if not sorted_vals:
        return None
    idx = min(len(sorted_vals) - 1, max(0, int(round(q * (len(sorted_vals) - 1)))))
    return sorted_vals[idx]


def summarize(rounds: list[dict], pos_bucket: int = 4096) -> dict:
    total_verified = 0
    offered = 0
    accepted = 0
    logged_rounds = len(rounds)
    floored_rounds = 0
    per_pos: dict[int, list[int]] = defaultdict(lambda: [0, 0])  # pos -> [kept, reached]
    pos_buckets: dict[int, dict] = defaultdict(lambda: {"rounds": 0, "offered": 0, "accepted": 0,
                                                       "kept": 0, "verified_rounds": 0})
    conf_all: list[float] = []
    per_tag: dict[str, dict] = defaultdict(lambda: {"rounds": 0, "verified_rounds": 0, "offered": 0,
                                                    "accepted": 0, "pos_min": None, "pos_max": None,
                                                    "conf_sum": 0.0, "conf_n": 0})

    for r in rounds:
        keep, acc, nd = r["keep"], r["accepted"], r["ndrafts"]
        pos = r["pos"] if r["pos"] is not None else 0
        t = per_tag[r["tag"]]
        t["rounds"] += 1
        t["pos_min"] = pos if t["pos_min"] is None else min(t["pos_min"], pos)
        t["pos_max"] = pos if t["pos_max"] is None else max(t["pos_max"], pos)
        t["conf_sum"] += sum(r["conf"])
        t["conf_n"] += len(r["conf"])
        conf_all.extend(r["conf"])
        b = pos_buckets[(pos // pos_bucket) * pos_bucket]
        b["rounds"] += 1
        if keep == 0:
            floored_rounds += 1
            continue
        total_verified += 1
        offered += keep
        accepted += acc
        t["verified_rounds"] += 1
        t["offered"] += keep
        t["accepted"] += acc
        b["verified_rounds"] += 1
        b["offered"] += keep
        b["accepted"] += acc
        b["kept"] += acc
        # per-position: positions < acc kept; position acc reached but rejected if acc < keep
        for i in range(min(keep, max(acc + (1 if acc < keep else 0), 0))):
            per_pos[i][1] += 1  # reached
            if i < acc:
                per_pos[i][0] += 1  # kept
    # position-0 confidence calibration: kept iff the first draft was accepted
    cal_bins = [[i / 10.0, (i + 1) / 10.0, 0, 0] for i in range(10)]
    for r in rounds:
        if r["keep"] == 0 or r["ndrafts"] == 0:
            continue
        c0 = r["conf"][0]
        bi = min(9, max(0, int(c0 * 10)))
        cal_bins[bi][3] += 1
        if r["accepted"] >= 1:
            cal_bins[bi][2] += 1

    sorted_conf = sorted(conf_all)
    per_position = {}
    for i in sorted(per_pos):
        kept, reached = per_pos[i]
        per_position[str(i + 1)] = {"kept": kept, "reached": reached,
                                    "acceptance": (kept / reached) if reached else None}

    return {
        "logged_rounds": logged_rounds,
        "verified_rounds": total_verified,
        "floored_rounds": floored_rounds,
        "drafts_offered": offered,
        "drafts_accepted": accepted,
        "acceptance": (accepted / offered) if offered else None,
        "tokens_per_logged_round": ((accepted + logged_rounds) / logged_rounds) if logged_rounds else None,
        "tokens_per_verified_round": ((accepted + total_verified) / total_verified) if total_verified else None,
        "per_position": per_position,
        "confidence": {
            "n": len(sorted_conf),
            "mean": (sum(sorted_conf) / len(sorted_conf)) if sorted_conf else None,
            "p10": _quantile(sorted_conf, 0.10),
            "p50": _quantile(sorted_conf, 0.50),
            "p90": _quantile(sorted_conf, 0.90),
            "histogram_0_1": [{"lo": round(i / 10.0, 1), "hi": round((i + 1) / 10.0, 1),
                               "count": sum(1 for c in conf_all if min(9, max(0, int(c * 10))) == i)}
                              for i in range(10)],
            "position0_calibration": [{"lo": round(b[0], 1), "hi": round(b[1], 1),
                                       "kept": b[2], "reached": b[3],
                                       "acceptance": (b[2] / b[3]) if b[3] else None} for b in cal_bins],
        },
        "by_context_bucket": {
            str(k): {"rounds": v["rounds"], "verified_rounds": v["verified_rounds"],
                     "offered": v["offered"], "accepted": v["accepted"],
                     "acceptance": (v["accepted"] / v["offered"]) if v["offered"] else None}
            for k, v in sorted(pos_buckets.items())
        },
        "by_tag": {
            tag: {"rounds": v["rounds"], "verified_rounds": v["verified_rounds"],
                  "offered": v["offered"], "accepted": v["accepted"],
                  "acceptance": (v["accepted"] / v["offered"]) if v["offered"] else None,
                  "pos_min": v["pos_min"], "pos_max": v["pos_max"],
                  "conf_mean": (v["conf_sum"] / v["conf_n"]) if v["conf_n"] else None}
            for tag, v in per_tag.items()
        },
    }


RE_PROMPT = re.compile(
    r"maya ds4 serve: prompt (\d+) tokens = (\d+) reused \+ (\d+) read in ([0-9.]+) ms \(([0-9.]+) tok/s\), "
    r"(\d+) generated in ([0-9.]+) ms \(([0-9.]+) tok/s\); CPU lane ([0-9.]+)%")
RE_DRAFTS = re.compile(
    r"maya ds4 serve: drafts (\d+) of (\d+) kept(?: in (\d+) verified rounds)?; (per position.*)$")
RE_DECODE_CLI = re.compile(r"decode: (\d+) tokens in (\d+) ms \(([0-9.]+) tok/s\)")
RE_DSPARK_CLI = re.compile(
    r"dspark: (\d+) rounds, (\d+) drafts offered, (\d+) accepted \(([0-9.]+) tokens a round\); "
    r"drafting ([0-9.]+) ms a round, verifying ([0-9.]+) ms")


def parse_engine_stderr(path: Path | str) -> dict:
    """Extract per-request timing/acceptance summary lines from engine stderr."""
    out = {"requests": [], "cli": []}
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        lines = f.read().splitlines()
    cur = None
    for line in lines:
        m = RE_PROMPT.search(line)
        if m:
            cur = {
                "prompt_tokens": int(m.group(1)), "reused": int(m.group(2)),
                "fresh": int(m.group(3)), "prompt_ms": float(m.group(4)),
                "prompt_tok_s": float(m.group(5)), "generated": int(m.group(6)),
                "decode_ms": float(m.group(7)), "decode_tok_s": float(m.group(8)),
                "cpu_lane_pct": float(m.group(9)),
            }
            out["requests"].append(cur)
            continue
        m = RE_DRAFTS.search(line)
        if m and cur is not None:
            cur["drafts_accepted"] = int(m.group(1))
            cur["drafts_offered"] = int(m.group(2))
            if m.group(3) is not None:
                cur["verify_steps"] = int(m.group(3))
            cur["per_position"] = m.group(4)
            continue
        m = RE_DECODE_CLI.search(line)
        if m:
            out["cli"].append({"tokens": int(m.group(1)), "ms": int(m.group(2)), "tok_s": float(m.group(3))})
        m = RE_DSPARK_CLI.search(line)
        if m and out["cli"]:
            out["cli"][-1].update({
                "dspark_rounds": int(m.group(1)), "drafts_offered": int(m.group(2)),
                "drafts_accepted": int(m.group(3)), "tokens_per_round": float(m.group(4)),
                "draft_ms_per_round": float(m.group(5)), "verify_ms_total": float(m.group(6)),
            })
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--round-log", required=True)
    ap.add_argument("--engine-stderr")
    ap.add_argument("--pos-bucket", type=int, default=4096)
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    rounds, warnings = parse_round_log(a.round_log)
    summary = summarize(rounds, a.pos_bucket)
    summary["warnings"] = warnings
    if a.engine_stderr:
        summary["engine_stderr"] = parse_engine_stderr(a.engine_stderr)
    text = json.dumps(summary, indent=2, sort_keys=True)
    if a.json:
        Path(a.json).write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
