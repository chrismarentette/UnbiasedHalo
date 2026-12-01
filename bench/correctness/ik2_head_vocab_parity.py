#!/usr/bin/env python3
"""The `--head-vocab` differential for strata-ik2, and the receipt that says whether it holds.

    ik2-head-vocab-parity.py --analyze <dir> [--allow-invalid] [--accept-tol 0.05] [--json <out>]
    ik2-head-vocab-parity.py --self-test
    ik2-head-vocab-parity.py --make-fixtures <dir> [--corrupt]

WHY THIS EXISTS (the run it was written against, 2026-12-01). Three arms ran serially on one model:
full head, `--head-vocab`, `--head-vocab --head-vocab-fallback`. The `--head-vocab` arm's INFO line
read `path=cache ... dspark=0` and its stream diverged from the reference on 4 of 5 greedy prompts,
while the fallback arm (same subset, resident experts, drafting on) matched byte for byte. The cause was
an ENGINE DEFECT in the compact-only mode, not memory and not the subset: the full head's release ran
before the startup path gates that ask the head's layout, so the released matrix answered "not kept as
blocks", the resident gate never fired, and a compact-only run silently lost the resident path AND
DSpark (drafting is force-disabled off it). Fixed at the source, with the gates reading the head the
launches take and dying loudly if a head mode moves a gate (src/ik2/ik2_head_vocab.hpp); the arm's own
`guard` field had already shown it had the largest free-memory margin of the three, which is how the
memory theory was falsified.
The lesson the analyzer enforces stands regardless: expert PLACEMENT changes the emitted bits
(bench/correctness/strata-run.py: "two processes with different [slot] counts differ ... with all of
them on the card no decode miss happens and [the arms are] bitwise"), so an arm whose INFO identity
(path, dspark, lookup, kv, ctx, gpus, parallel) differs from the reference arm's is a DIFFERENT ENGINE
and its token stream says nothing about `--head-vocab`. The analyzer refuses to compare ids until the
identities agree - which is exactly what the ad-hoc comparison of that run failed to do. It also refuses
an artifact dir whose subset.bin does not have the row count the engine reported, because a foreign
subset silently turns an ENGINE-DIVERGENCE into a POLICY-GAP.

VERDICT per request - greedy only (a temp>0 request samples a distribution renormalised over the rows
the head holds, so its ids are not comparable across head modes: reported, never judged):
  MATCH              every id equal.
  POLICY-GAP         the first differing id is one the REFERENCE head picked OUTSIDE the subset, so
                     the compact head holds no such row. tools/head_vocab.py closes a CHARACTER policy
                     (P1/P2/P1M/P1G + non-normal + byte-fallback + partial-UTF-8 fragments), not the
                     model's reachable set: that is a subset to regenerate, not an engine bug.
  ENGINE-DIVERGENCE  the first differing id IS inside the subset: the gather, the planar-Q8 rows or
                     the subset->canonical remap is wrong. Blocking.
Exit 0 needs >= 1 valid subset arm, no ENGINE-DIVERGENCE, at least one MATCH, acceptance within
--accept-tol and (unless --allow-invalid) no INVALID arm.

THE COUNTERS, named (src/ik2/ik2_main.cu:8358-8366 and :7470-7479):
  DONE <n_out> <prompt_tokens> <prompt_ms> <decode_ms> <reason> <drafts_kept> <drafts_offered>
       <cached> <picks_in_vram> <picks_all>
      drafts kept/offered = the drafter's window counters (sctl.kept()/sctl.offered() deltas): DSpark
      acceptance. picks_in_vram/picks_all = pick_counts() deltas, so a resident arm reads them equal
      and a cache-path arm shows its expert misses (the tell that arm A was not the resident path).
  INFO ... path=<resident|offload|cache> head_vocab=<rows> head_vocab_fallback=<0|1>
       head_vocab_full_head_requests=<n>  (seeded at start, +1 per promote: 187f9c4)
  stderr  "maya-ik2: head: <compact|full> head (<why>)"   one line per request: which head answered.

ARTIFACTS in <dir>: arm-*.json as the arm runner writes them (tag, args, info, census, requests[] of
prompt/hv/temp/max_new/tokens/done) and subset.bin (the headerless int32 id array HeadSubset loads).
"""
from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

IDENTITY = ("path", "dspark", "lookup", "kv", "ctx", "gpus", "parallel")
DONE_FIELDS = ("n_out", "prompt_tokens", "prompt_ms", "decode_ms", "reason", "drafts_kept",
               "drafts_offered", "cached", "picks_in_vram", "picks_all")


def parse_info(info: str) -> dict:
    out = {}
    for tok in info.split():
        if "=" in tok:
            k, _, v = tok.partition("=")
            out[k] = v
    return out


def num(done: str, field: str) -> int:
    parts = done.split()
    if not parts or parts[0] != "DONE" or field not in DONE_FIELDS:
        return 0
    i = DONE_FIELDS.index(field) + 1
    try:
        return int(parts[i])
    except (IndexError, ValueError):
        return 0


def read_subset(path: Path) -> set:
    """HeadSubset::load_file's own contract (src/core/head_subset.cpp:26-70), so a foreign or
    corrupt subset is refused here exactly as the engine refuses it at start."""
    raw = path.read_bytes()
    if not raw or len(raw) % 4:
        raise SystemExit(f"{path}: not a headerless int32 id array ({len(raw)} bytes)")
    ids = struct.unpack("<%di" % (len(raw) // 4), raw)
    for i in range(1, len(ids)):
        if ids[i] <= ids[i - 1]:
            raise SystemExit(f"{path}: ids not strictly ascending at position {i} - a foreign or "
                             "corrupt subset (regenerate and check with tools/head_vocab.py --verify)")
    return set(ids)


def first_diff(a: list, b: list):
    for i in range(min(len(a), len(b))):
        if a[i] != b[i]:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def classify(ref: list, sub: list, subset: set):
    i = first_diff(ref, sub)
    if i is None:
        return "MATCH", None, None, None, None
    rid, sid = ref[i], sub[i]
    return ("POLICY-GAP" if rid not in subset else "ENGINE-DIVERGENCE"), i, rid, sid, rid in subset


def analyze(d: Path, allow_invalid: bool, tol: float, json_out: Path | None) -> int:
    subset_p = d / "subset.bin"
    if not subset_p.is_file():
        raise SystemExit(f"{d}: subset.bin missing (the subset the arms loaded)")
    subset = read_subset(subset_p)
    arms = []
    for p in sorted(d.glob("arm-*.json")):
        a = json.loads(p.read_text())
        a["_file"] = p.name
        # The runner records the startup banner as a dict (info_final) and every INFO of the session as one
        # string (info). Identity comes from the banner: parsing the joined string instead would let the last
        # per-promote INFO line stand in for engine identity - the mistake that made an identity check compare
        # a counter against itself.
        a["_info"] = dict(a["info_final"]) if isinstance(a.get("info_final"), dict) \
            else parse_info(a.get("info", ""))
        arms.append(a)
    if not arms:
        raise SystemExit(f"{d}: no arm-*.json artifacts")
    ref_list = [a for a in arms if a["_info"].get("head_vocab", "0") == "0"]
    if len(ref_list) != 1:
        raise SystemExit(f"{d}: expected exactly one reference arm (INFO head_vocab=0), got "
                         f"{len(ref_list)} - a foreign subset against this tokenizer?")
    reference, subs = ref_list[0], [a for a in arms if a is not ref_list[0]]
    print(f"reference arm {reference['_file']}: identity "
          f"{dict(zip(IDENTITY, (reference['_info'].get(k, '?') for k in IDENTITY)))}"
          f"; subset {len(subset)} rows")
    fails, report = [], {"reference": reference["_file"], "subset_rows": len(subset),
                          "arms": []}

    for a in subs:
        tag = a["_file"]
        why = [f"{k}: {a['_info'].get(k, '?')} != reference {r}" for k, r in
               zip(IDENTITY, (reference["_info"].get(k, "?") for k in IDENTITY))
               if a["_info"].get(k, "?") != r]
        # The subset in this dir must be the one the engine loaded: judge a foreign subset and every
        # ENGINE-DIVERGENCE quietly becomes a POLICY-GAP (a reference id that IS in the real subset reads as
        # "outside" here). Not an engine-identity question, so --allow-invalid does not wave it through.
        hv_rows = a["_info"].get("head_vocab", "0")
        hard = hv_rows not in ("0", "", None) and hv_rows != str(len(subset))
        if hard:
            why.append(f"INFO head_vocab={hv_rows} != subset.bin's {len(subset)} rows - this artifact dir's "
                       "subset is not the one the engine loaded, so no id here can be judged")
        rec = {"arm": tag, "identity": dict(zip(IDENTITY, (a["_info"].get(k, "?") for k in IDENTITY))),
               "requests": []}
        if why:
            print(f"\n{tag}: INVALID - a different engine, so its stream is not a head-vocab "
                  "differential")
            for w in why:
                print(f"    {w}")
            rec["status"], rec["why"] = "INVALID", why
            report["arms"].append(rec)
            if not allow_invalid or hard:
                fails.append(f"{tag}: invalid arm ({'; '.join(why)})")
            continue
        census = [l for l in a.get("census", []) if "head:" in l]
        n_full = sum(1 for l in census if " full head (" in l)
        print(f"\n{tag}: valid differential (identity matches; head_vocab="
              f"{a['_info'].get('head_vocab')} fallback={a['_info'].get('head_vocab_fallback')}); "
              f"which head answered: {len(census) - n_full} compact, {n_full} full")
        kept = offered = rkept = roffered = 0
        # The gate's acceptance slice is the MATCH requests (a request that left the subset is not a parity
        # measurement). Its complement is printed too, un-hidden: excluding a request moves a ratio, and a
        # reader has to be able to see by how much (B3).
        akept = aoffered = arkept = aroffered = 0
        n_match = n_pol = n_eng = 0
        n_ids = 0   # the ids actually JUDGED: greedy requests only (B3 - a headline must not count the
                    # temperature>0 control the analyzer declines, or the numbers stop naming their counter)
        for r in a.get("requests", []):
            sampling = bool(r.get("temp"))
            b = next((x for x in reference["requests"] if x["prompt"] == r["prompt"]
                      and bool(x.get("temp")) == sampling), None)
            name = r["prompt"] + (f"@temp{r['temp']}" if sampling else "")
            if b is None:
                print(f"    {name}: no reference request - skipped")
                continue
            if sampling:
                i0 = first_diff(b["tokens"], r["tokens"])
                where = f" (differs at token {i0})" if i0 is not None else " (identical)"
                print(f"    {name}: SAMPLING (temp={r['temp']}) - not judged; a head renormalised "
                      f"over fewer rows draws differently{where}")
                rec["requests"].append({"prompt": name, "verdict": "SAMPLING"})
                continue
            v, i, rid, sid, ins = classify(b["tokens"], r["tokens"], subset)
            n_ids += min(len(b["tokens"]), len(r["tokens"]))
            one = {"prompt": name, "verdict": v, "first_diff": i, "ref_id": rid, "arm_id": sid,
                   "ref_id_in_subset": ins,
                   "drafts_kept": num(r.get("done", ""), "drafts_kept"),
                   "drafts_offered": num(r.get("done", ""), "drafts_offered"),
                   "picks_in_vram": num(r.get("done", ""), "picks_in_vram"),
                   "picks_all": num(r.get("done", ""), "picks_all")}
            rec["requests"].append(one)
            akept += one["drafts_kept"]
            aoffered += one["drafts_offered"]
            arkept += num(b.get("done", ""), "drafts_kept")
            aroffered += num(b.get("done", ""), "drafts_offered")
            if v == "MATCH":
                n_match += 1
                kept += one["drafts_kept"]
                offered += one["drafts_offered"]
                rkept += num(b.get("done", ""), "drafts_kept")
                roffered += num(b.get("done", ""), "drafts_offered")
                print(f"    {name}: MATCH ({len(r['tokens'])} ids)")
            else:
                if v == "POLICY-GAP":
                    n_pol += 1
                else:
                    n_eng += 1
                    fails.append(f"{tag}/{name}: ENGINE-DIVERGENCE at token {i}: reference {rid} "
                                 f"(in the subset), arm {sid} - gather/remap is wrong")
                print(f"    {name}: {v} at token {i}: reference {rid} "
                      f"({'outside' if not ins else 'inside'} the subset), arm {sid}")
        rate = kept / offered if offered else None
        rrate = rkept / roffered if roffered else None
        rec["acceptance"] = {"arm": f"{kept}/{offered}", "reference": f"{rkept}/{roffered}",
                            "arm_rate": rate, "ref_rate": rrate, "n_judged": n_match}
        # The acceptance gate needs counters, not a silent zero: a malformed DONE line leaves `offered` at
        # 0, `rate` becomes None and the check below never runs - the arm would PASS with no evidence at all.
        if n_match and (not offered or not roffered):
            fails.append(f"{tag}: no acceptance evidence - the {n_match} MATCH request(s) report "
                         f"drafts_offered {offered} (arm) / {roffered} (reference): the DONE counters are "
                         "missing or malformed, so DSpark acceptance was never compared")
        if rate is not None and rrate is not None:
            delta = abs(rate - rrate)
            rec["acceptance"]["abs_delta"] = delta
            print(f"    DSpark acceptance over the {n_match} MATCH requests: arm {kept}/{offered} = "
                  f"{rate:.4f}, reference {rkept}/{roffered} = {rrate:.4f} (|delta| {delta:.4f}, "
                  f"tol {tol})")
            if delta > tol:
                fails.append(f"{tag}: DSpark acceptance moved {delta:.4f} > --accept-tol {tol}")
        if aoffered and aroffered and aoffered != offered:
            adelta = abs(akept / aoffered - arkept / aroffered)
            rec["acceptance"]["all_judged_requests"] = {"arm": f"{akept}/{aoffered}",
                                                       "reference": f"{arkept}/{aroffered}",
                                                       "abs_delta": adelta}
            print(f"    the same counter over ALL {n_match + n_pol + n_eng} judged greedy requests (the "
                  f"excluded ones included): arm {akept}/{aoffered} = {akept / aoffered:.4f}, reference "
                  f"{arkept}/{aroffered} = {arkept / aroffered:.4f} (|delta| {adelta:.4f}) - the "
                  f"gated figure is the MATCH-only one above")
        print(f"    greedy requests judged: {n_match} MATCH, {n_pol} POLICY-GAP, {n_eng} "
              f"ENGINE-DIVERGENCE ({n_ids} compared ids; the temp>0 control is reported, never judged)")
        rec["judged"] = {"match": n_match, "policy_gap": n_pol, "engine_divergence": n_eng,
                         "compared_ids": n_ids,
                         "note": "greedy requests only; a temperature>0 request samples a head renormalised "
                                 "over fewer rows and is never judged"}
        rec["status"] = "FAIL" if n_eng else "PASS"
        if n_match == 0:
            fails.append(f"{tag}: no MATCH request - the parity gate has no evidence")
        report["arms"].append(rec)

    report["fails"] = fails
    if json_out:
        json_out.write_text(json.dumps(report, indent=1) + "\n")
        print(f"wrote {json_out}")
    if fails:
        print("\nVERDICT: FAIL")
        for f in fails:
            print(f"  - {f}")
        return 1
    print("\nVERDICT: PASS (every valid arm matched on every policy-closed greedy request)")
    return 0


def fixture(dir_path: Path, corrupt: bool) -> None:
    """A reference arm and one identity-matched subset arm over a 4-row subset. --corrupt swaps the
    arm's middle id for one the reference head also holds (an ENGINE-DIVERGENCE to catch)."""
    dir_path.mkdir(parents=True, exist_ok=True)
    info = ("INFO engine=ik2 engine_kind=ik2 model=Inkling-2 kv=f16 ctx=32768 gpus=1 dspark=1 "
            "lookup=1 drafting=on experts=3072 parallel=1 watchdog_s=600 path=resident "
            "head_vocab={hv} head_vocab_fallback=0 head_vocab_full_head_requests=0")
    rows = [7, 9, 11, 4242]
    arm = [7, 4242 if corrupt else 9, 11]
    (dir_path / "subset.bin").write_bytes(struct.pack("<%di" % len(rows), *rows))
    done = "DONE 3 5 1.0 2.0 length 2 4 0 384 384"
    (dir_path / "arm-B_full.json").write_text(json.dumps({
        "tag": "B_full", "args": [], "info": info.format(hv=0), "census": [],
        "requests": [{"prompt": "p0", "hv": None, "temp": None, "max_new": 3,
                      "tokens": [7, 9, 11], "done": done}]}) + "\n")
    (dir_path / "arm-A_subset.json").write_text(json.dumps({
        "tag": "A_subset", "args": ["--head-vocab", "subset.bin"], "info": info.format(hv=4),
        "census": ["maya-ik2: head: compact head (prompt in the subset)"],
        "requests": [{"prompt": "p0", "hv": "auto", "temp": None, "max_new": 3,
                      "tokens": arm, "done": done}]}) + "\n")


def self_test() -> int:
    """Each verdict, with the control that shows the check is not vacuous."""
    import subprocess
    import tempfile
    here = Path(__file__).resolve()
    cases = []
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)

        def run(d, *extra):
            p = subprocess.run([sys.executable, str(here), "--analyze", str(d), *extra],
                               capture_output=True, text=True)
            return p.returncode, p.stdout + p.stderr

        good = root / "good"
        fixture(good, corrupt=False)
        rc, out = run(good)
        cases.append(("identity-matched arms, equal ids -> exit 0", rc == 0 and "MATCH (3 ids)" in out))

        bad = root / "corrupt"
        fixture(bad, corrupt=True)
        rc, out = run(bad)
        cases.append(("swapped id the reference head also holds -> ENGINE-DIVERGENCE, exit 1",
                      rc == 1 and "ENGINE-DIVERGENCE at token 1" in out))

        gap = root / "gap"
        fixture(gap, corrupt=False)
        a = json.loads((gap / "arm-A_subset.json").read_text())
        a["requests"][0]["tokens"] = [7, 4242, 11]        # arm left the subset, reference did not:
        (gap / "arm-A_subset.json").write_text(json.dumps(a))    # still the gather's fault
        rc, out = run(gap)
        cases.append(("arm id outside but reference id inside -> ENGINE-DIVERGENCE",
                      rc == 1 and "ENGINE-DIVERGENCE" in out))
        r = json.loads((gap / "arm-B_full.json").read_text())
        r["requests"][0]["tokens"] = [7, 300, 11]         # reference left the subset: a policy gap
        same = {"prompt": "p1", "temp": None, "max_new": 3, "tokens": [7, 9, 11],
                "done": "DONE 3 5 1.0 2.0 length 2 4 0 384 384"}
        r["requests"].append(dict(same, hv=None))
        (gap / "arm-B_full.json").write_text(json.dumps(r))
        a2 = json.loads((gap / "arm-A_subset.json").read_text())
        a2["requests"].append(dict(same, hv="auto"))      # one MATCH request: the gate needs evidence
        (gap / "arm-A_subset.json").write_text(json.dumps(a2))
        rc, out = run(gap)
        cases.append(("reference id outside the subset -> POLICY-GAP, exit 0",
                      rc == 0 and "POLICY-GAP at token 1" in out))

        # M4's teeth: the "no MATCH request" guard, which is what stops a 106k subset that is useless
        # against the prompt (every reference id outside it => every verdict POLICY-GAP => a PASS with no
        # parity evidence at all). Without that guard this case exits 0, so the guard is what is tested.
        empty = root / "allpolicygap"
        fixture(empty, corrupt=False)
        r = json.loads((empty / "arm-B_full.json").read_text())
        r["requests"][0]["tokens"] = [300, 301, 302]      # (none of these is in the 4-row subset)
        (empty / "arm-B_full.json").write_text(json.dumps(r))
        a = json.loads((empty / "arm-A_subset.json").read_text())
        a["requests"][0]["tokens"] = [7, 9, 11]           # (the compact head's own answer: no engine fault)
        (empty / "arm-A_subset.json").write_text(json.dumps(a))
        rc, out = run(empty)
        cases.append(("every reference id outside the subset -> POLICY-GAP but exit 1 (no MATCH evidence)",
                      rc == 1 and "POLICY-GAP at token 0" in out and "no MATCH request" in out))

        # the subset.bin must be the file the engine loaded, or an ENGINE-DIVERGENCE reclassifies itself
        foreign_rows = root / "foreignrows"
        fixture(foreign_rows, corrupt=False)
        (foreign_rows / "subset.bin").write_bytes(struct.pack("<5i", 7, 9, 11, 4242, 9000))   # INFO says 4
        rc, out = run(foreign_rows)
        cases.append(("subset.bin rows != INFO head_vocab -> refused, exit 1",
                      rc == 1 and "not the one the engine loaded" in out))
        rc, out = run(foreign_rows, "--allow-invalid")
        cases.append(("--allow-invalid cannot wave a mismatched subset through",
                      rc == 1 and "not the one the engine loaded" in out))

        # and the acceptance gate needs counters: offered == 0 would skip the comparison silently
        nodone = root / "nodone"
        fixture(nodone, corrupt=False)
        a = json.loads((nodone / "arm-A_subset.json").read_text())
        a["requests"][0]["done"] = "DONE 3 5 1.0 2.0 length 2 0 0 384 384"   # (drafts_offered: 0)
        (nodone / "arm-A_subset.json").write_text(json.dumps(a))
        rc, out = run(nodone)
        cases.append(("identical ids but no drafts_offered -> 'no acceptance evidence', exit 1",
                      rc == 1 and "no acceptance evidence" in out))

        off = root / "offpath"
        fixture(off, corrupt=False)
        a = json.loads((off / "arm-A_subset.json").read_text())
        a["info"] = a["info"].replace("path=resident", "path=cache").replace("dspark=1", "dspark=0")
        a["requests"][0]["tokens"] = [7, 9, 300]          # a broken stream on an invalid arm must be
        (off / "arm-A_subset.json").write_text(json.dumps(a))    # refused, never judged as head-vocab
        rc, out = run(off)
        cases.append(("path=cache + dspark=0 arm -> INVALID, exit 1", rc == 1 and "INVALID" in out))
        rc, out = run(off, "--allow-invalid")
        cases.append(("--allow-invalid reports INVALID without judging it",
                      "INVALID" in out and "ENGINE-DIVERGENCE" not in out and rc == 0))

        foreign = root / "foreign"
        fixture(foreign, corrupt=False)
        (foreign / "subset.bin").write_bytes(struct.pack("<3i", 5, 5, 5))
        rc, out = run(foreign)
        cases.append(("duplicate-id subset refused, not crashed", rc != 0 and "Traceback" not in out))
        (foreign / "subset.bin").write_bytes(struct.pack("<3i", 9, 7, 11))
        rc, out = run(foreign)
        cases.append(("descending subset refused, not crashed", rc != 0 and "Traceback" not in out))

        nosub = root / "nosub"
        fixture(nosub, corrupt=False)
        (nosub / "subset.bin").unlink()
        rc, out = run(nosub)
        cases.append(("missing subset.bin refused cleanly", rc != 0 and "Traceback" not in out))
        (nosub / "subset.bin").write_bytes(struct.pack("<4i", 7, 9, 11, 4242))
        acc = root / "acceptance"
        fixture(acc, corrupt=False)
        a = json.loads((acc / "arm-A_subset.json").read_text())
        a["requests"][0]["done"] = "DONE 3 5 1.0 2.0 length 1 400 0 384 384"   # 0.0025 vs the
        (acc / "arm-A_subset.json").write_text(json.dumps(a))                  # reference's 2/4
        rc, out = run(acc)
        cases.append(("identical ids but acceptance moved 0.5 -> 0.0025 -> exit 1",
                      rc == 1 and "acceptance moved" in out))

        # The artifact shape the committed arm runner writes: identity comes from the startup banner dict,
        # never from the joined INFO string (whose last line is a per-promote counter).
        newshape = root / "newshape"
        fixture(newshape, corrupt=False)
        for f in ("arm-B_full.json", "arm-A_subset.json"):
            a = json.loads((newshape / f).read_text())
            a["info_final"] = parse_info(a["info"])
            del a["info"]
            (newshape / f).write_text(json.dumps(a))
        rc, out = run(newshape)
        cases.append(("arm-runner artifact (info_final banner dict, no info string) -> exit 0",
                      rc == 0 and "MATCH (3 ids)" in out))

        poison = root / "promote-poison"
        fixture(poison, corrupt=False)
        a = json.loads((poison / "arm-A_subset.json").read_text())
        a["info"] = a["info"] + " INFO head_vocab_full_head_requests=1"     # a promote line, last wins
        a["info_final"] = dict(parse_info(a["info"]), path="cache")         # the banner refused resident
        (poison / "arm-A_subset.json").write_text(json.dumps(a))
        rc, out = run(poison)
        cases.append(("banner path=cache hidden behind a promote INFO line -> identity fails, exit 1",
                      rc == 1 and "path: cache != reference resident" in out))

    broken = [n for n, ok in cases if not ok]
    for n, ok in cases:
        print(f"  {'ok  ' if ok else 'BROKEN'} {n}")
    if broken:
        print(f"SELF-TEST FAILED: {broken}")
        return 1
    print(f"SELF-TEST PASS ({len(cases)} cases, each with its control)")
    return 0


def mutant_test() -> int:
    """MUTANTS: the checks THIS file is supposed to have, with the guard that catches the mutant removed.

    A self-test that passes on a weakened analyzer proves nothing, which is exactly how the "no MATCH
    request" guard shipped untested (a mutant deleting it survived the 14 cases: nothing fed the analyzer an
    arm whose every request is a POLICY-GAP). So each guard gets a case AND this battery: every mutant must
    make --self-test FAIL. A mutant that survives is a check with no test. Anchor text is matched literally:
    if a check moves, the battery reports MISSED rather than passing quietly.
    """
    import subprocess
    import tempfile

    src = Path(__file__).resolve().read_text()
    mutants = {
        "classification labels swapped": (
            'return ("POLICY-GAP" if rid not in subset else "ENGINE-DIVERGENCE")',
            'return ("ENGINE-DIVERGENCE" if rid not in subset else "POLICY-GAP")'),
        "parity comparison made vacuous": (
            "def classify(ref: list, sub: list, subset: set):\n    i = first_diff(ref, sub)",
            'def classify(ref: list, sub: list, subset: set):\n    return "MATCH", None, None, None, None\n'
            "    i = first_diff(ref, sub)"),
        "acceptance tolerance disabled": ("if delta > tol:", "if delta > tol * 1000:"),
        "'no MATCH request' guard deleted": (
            '        if n_match == 0:\n'
            '            fails.append(f"{tag}: no MATCH request - the parity gate has no evidence")\n', ""),
        "'no acceptance evidence' guard deleted": (
            '        if n_match and (not offered or not roffered):\n'
            '            fails.append(f"{tag}: no acceptance evidence - the {n_match} MATCH request(s) report "\n'
            '                         f"drafts_offered {offered} (arm) / {roffered} (reference): the DONE '
            'counters are "\n'
            '                         "missing or malformed, so DSpark acceptance was never compared")\n', ""),
        "subset-rows-vs-INFO check disabled": ("hard = hv_rows not in", "hard = False and hv_rows not in"),
        "mismatched subset waived by --allow-invalid": ("if not allow_invalid or hard:",
                                                        "if not allow_invalid:"),
    }
    bad = []
    with tempfile.TemporaryDirectory() as tmp:
        for name, (old, new) in mutants.items():
            if old not in src:
                print(f"  MISSED  {name}: anchor not found (the check moved or was deleted)")
                bad.append(name)
                continue
            p = Path(tmp) / f"mut_{abs(hash(name))}.py"
            p.write_text(src.replace(old, new, 1))
            r = subprocess.run([sys.executable, str(p), "--self-test"], capture_output=True, text=True)
            print(f"  {'killed  ' if r.returncode == 1 else 'SURVIVED'} {name} (self-test exit "
                  f"{r.returncode})")
            if r.returncode != 1:
                bad.append(name)
    if bad:
        print(f"MUTANT TEST FAILED: untested or missing checks: {bad}")
        return 1
    print(f"MUTANT TEST PASS ({len(mutants)} mutants of this analyzer, every one killed by --self-test)")
    return 0


def main(argv: list) -> int:
    args = argv[1:]
    if not args:
        print(__doc__)
        return 2
    if args[0] == "--self-test":
        return self_test()
    if args[0] == "--mutant-test":
        return mutant_test()
    if args[0] == "--make-fixtures":
        fixture(Path(args[1]), "--corrupt" in args)
        print(f"wrote fixtures to {args[1]}")
        return 0
    if args[0] == "--analyze":
        tol = float(args[args.index("--accept-tol") + 1]) if "--accept-tol" in args else 0.05
        return analyze(Path(args[1]), "--allow-invalid" in args, tol,
                       Path(args[args.index("--json") + 1]) if "--json" in args else None)
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
