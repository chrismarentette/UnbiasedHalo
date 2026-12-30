"""q36_cmp_gate.py A.json B.json [--mode auto|cross-engine|same-engine] [--near-tie-nats 0.5]

Compare two greedy-token result JSONs (q36_solo_gate.py output, or any
{"tokens": [[...], ...]} JSON; optional margins are reported when present).

Policy (2026-12-30, docs/CHECKPOINT_GATE.md):
  * Cross-engine exact greedy token parity is INFORMATIONAL: every prompt is
    reported with its first divergence index and, when the JSON carries top-2
    logprob margins, the margin at the divergence. A mismatch NEVER fails the
    gate (exit 0).
  * Same-engine determinism (identical engine/config repeated) is a HARD
    requirement: a mismatch exits 1. `--mode auto` treats two JSONs as the same
    engine only when both carry identical non-empty "engine" metadata
    (exe + args); old JSONs without identity are treated as cross-engine and
    remain informational. Use `--mode same-engine` to require determinism
    explicitly.
"""
from __future__ import annotations

import argparse
import json
import sys


def first_divergence(a, b):
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n if len(a) != len(b) else None


def load(path):
    doc = json.load(open(path, encoding="utf-8"))
    tokens = doc["tokens"]
    # Support both list-of-token-lists and {"tokens": {"a":..., "b":...}} minimal variants.
    return doc, tokens


def margin_at(doc, prompt_idx, token_idx):
    if token_idx is None:
        return None
    for key in ("top2_margins", "margins", "top2_logprob_margins"):
        m = doc.get(key)
        if isinstance(m, list) and prompt_idx < len(m):
            row = m[prompt_idx]
            if isinstance(row, list) and token_idx < len(row):
                val = row[token_idx]
                if isinstance(val, (int, float)) and not isinstance(val, bool):
                    return float(val)
    return None


def engine_identity(doc):
    eng = doc.get("engine")
    if isinstance(eng, dict):
        exe, args = eng.get("exe"), eng.get("args")
        if exe and isinstance(args, str):
            return (str(exe), args)
    return None


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--mode", choices=("auto", "cross-engine", "same-engine"), default="auto")
    ap.add_argument("--near-tie-nats", type=float, default=0.5)
    a = ap.parse_args(argv)
    doc_a, ta = load(a.a)
    doc_b, tb = load(a.b)
    id_a, id_b = engine_identity(doc_a), engine_identity(doc_b)
    if a.mode == "same-engine":
        same_engine = True
    elif a.mode == "cross-engine":
        same_engine = False
    else:
        same_engine = bool(id_a is not None and id_b is not None and id_a == id_b)
    mode_label = "same-engine determinism (hard gate)" if same_engine else "cross-engine parity (informational)"
    same = 0
    divergences = []
    for i, (x, y) in enumerate(zip(ta, tb)):
        n = first_divergence(x, y)
        if n is None:
            same += 1
            print("p%02d identical (%d tokens)" % (i, len(x)))
        else:
            ma, mb = margin_at(doc_a, i, n), margin_at(doc_b, i, n)
            margins = [m for m in (ma, mb) if m is not None]
            margin = min(margins) if margins else None
            near = margin is not None and margin <= a.near_tie_nats
            divergences.append({"prompt": i, "index": n, "margin": margin, "near_tie": near})
            extra = ""
            if margin is not None:
                extra = " margin=%.6f%s" % (margin, " NEAR_TIE" if near else "")
            print("p%02d DIVERGES at %s (len %d vs %d)%s" % (i, n, len(x), len(y), extra))
    print("identical: %d of %d (%s)" % (same, len(ta), mode_label))
    if not same_engine:
        print("INFORMATIONAL: cross-engine exact greedy parity is never a pass/fail gate "
              f"({len(divergences)} divergent prompt(s)); quality gates are KLD/top-1 + near-tie margins.")
        return 0
    return 0 if same == len(ta) else 1


if __name__ == "__main__":
    sys.exit(main())
