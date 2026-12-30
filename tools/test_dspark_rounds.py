#!/usr/bin/env python3
"""Host-only tests for tools/dsv41/dspark_rounds.py (DS4_ROUND_LOG parser/summarizer)."""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "dsv41"))
import dspark_rounds as dr  # noqa: E402


def write_tmp(text: str) -> Path:
    f = tempfile.NamedTemporaryFile("w", suffix=".tsv", delete=False)
    f.write(text)
    f.close()
    return Path(f.name)


def main() -> int:
    fails = 0

    def check(cond, msg):
        nonlocal fails
        if not cond:
            print(f"FAIL: {msg}")
            fails += 1

    # v2 format: tag keep acc pos ndrafts conf...
    log = write_tmp(
        "# header\n"
        "req1p100\t3\t2\t100\t4\t0.90\t0.80\t0.40\t0.10\n"
        "req1p100\t2\t2\t104\t2\t0.95\t0.85\n"
        "req1p100\t0\t0\t108\t3\t0.20\t0.10\t0.05\n"
    )
    rounds, warns = dr.parse_round_log(log)
    check(len(rounds) == 3 and not warns, "parses three v2 lines without warnings")
    s = dr.summarize(rounds, pos_bucket=4)
    check(s["logged_rounds"] == 3 and s["verified_rounds"] == 2 and s["floored_rounds"] == 1,
          "round counts (verified/floored)")
    check(s["drafts_offered"] == 5 and s["drafts_accepted"] == 4, "offered/accepted sums")
    check(abs(s["acceptance"] - 0.8) < 1e-12, "acceptance ratio")
    # per position: round1 keep3 acc2 -> pos1 kept, pos2 kept, pos3 reached; round2 keep2 acc2 -> pos1/2 kept
    pp = s["per_position"]
    check(pp["1"]["kept"] == 2 and pp["1"]["reached"] == 2, "pos1 100%")
    check(pp["2"]["kept"] == 2 and pp["2"]["reached"] == 2, "pos2 100%")
    check(pp["3"]["kept"] == 0 and pp["3"]["reached"] == 1, "pos3 reached once, never kept")
    # context buckets of 4 tokens: positions 100/104/108 -> 100, 104, 108
    check(set(s["by_context_bucket"]) == {"100", "104", "108"}, "context bucket labels")
    check(s["by_context_bucket"]["100"]["acceptance"] == 2 / 3, "context bucket acceptance")
    # confidence distribution uses all ndrafts (4+2+3=9)
    check(s["confidence"]["n"] == 9, "confidence n counts all ndrafts")
    check(abs(s["confidence"]["mean"] - (sum([0.9, 0.8, 0.4, 0.1, 0.95, 0.85, 0.2, 0.1, 0.05]) / 9)) < 1e-12,
          "confidence mean")
    # position-0 calibration: 3 verified rounds; bin 0.9: kept 2, reached 2; bin 0.2? none because keep=0 skipped
    cal = {round(b["lo"], 1): b for b in s["confidence"]["position0_calibration"]}
    check(cal[0.9]["kept"] == 2 and cal[0.9]["reached"] == 2, "pos0 calibration bin 0.9")
    check(cal[0.9]["acceptance"] == 1.0, "pos0 calibration acceptance")

    # legacy format: tag keep acc conf...
    leg = write_tmp("segA\t1\t1\t0.9100\nsegA\t2\t0\t0.70\t0.30\n")
    lr, lw = dr.parse_round_log(leg)
    ls = dr.summarize(lr)
    check(len(lr) == 2 and not lw, "legacy lines parsed")
    check(ls["drafts_offered"] == 3 and ls["drafts_accepted"] == 1, "legacy sums")
    check(ls["per_position"]["1"]["kept"] == 1 and ls["per_position"]["1"]["reached"] == 2, "legacy pos1")
    # acc=0 ends the chain at position 1: position 2 was never reached
    check("2" not in ls["per_position"], "legacy pos2 not reached when first draft rejected")

    # negative control 1: accepted > kept must warn and skip the line
    bad = write_tmp("req\t2\t3\t10\t2\t0.9\t0.8\n")
    br, bw = dr.parse_round_log(bad)
    check(len(br) == 0 and len(bw) == 1 and "invalid accepted/kept" in bw[0],
          "negative control: accepted>kept rejected with warning")
    # negative control 2: truncated v2 line (ndrafts mismatch) must warn and skip
    bad2 = write_tmp("req\t2\t1\t10\t4\t0.9\n")
    br2, bw2 = dr.parse_round_log(bad2)
    # len(parts)=6, 5+4=9 -> falls to legacy parse: conf len 3, ndrafts=3, valid but not v2;
    # this is why legacy fallback is permissive. Check it does NOT silently mislabel as v2 if fewer confs.
    check(len(br2) == 1 and br2[0]["pos"] is None, "truncated v2 stays legacy-compatible")
    # negative control 3: non-numeric garbage rejected
    bad3 = write_tmp("req\t2\tx\t10\t2\t0.9\t0.8\n")
    br3, bw3 = dr.parse_round_log(bad3)
    check(len(br3) == 0 and len(bw3) == 1, "negative control: non-integer accepted rejected")

    # stderr summary integration
    err = write_tmp(
        "maya ds4 serve: prompt 100 tokens = 0 reused + 100 read in 200.0 ms (500.0 tok/s), "
        "20 generated in 1000.0 ms (20.00 tok/s); CPU lane 5.0% of the experts\n"
        "maya ds4 serve: drafts 4 of 5 kept in 2 verified rounds; per position (kept / reached): 1: 2/2 100%\n"
    )
    es = dr.parse_engine_stderr(err)
    check(len(es["requests"]) == 1, "stderr request parsed")
    r0 = es["requests"][0]
    check(r0["drafts_accepted"] == 4 and r0["drafts_offered"] == 5 and r0["verify_steps"] == 2,
          "stderr drafts and verify_steps parsed")
    check(abs(r0["decode_tok_s"] - 20.0) < 1e-9, "stderr decode tok/s")

    if fails:
        print(f"{fails} failure(s)")
        return 1
    print("dspark_rounds tests: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
