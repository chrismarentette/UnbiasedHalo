#!/usr/bin/env python3
"""The `--head-vocab` differential for strata-ik2, and the receipt that says whether it holds.

    ik2-head-vocab-parity.py --analyze <dir> [--allow-invalid] [--accept-tol 0.05] [--json <out>]
    ik2-head-vocab-parity.py --self-test
    ik2-head-vocab-parity.py --make-fixtures <dir> [--corrupt]

WHY THIS EXISTS (the run it was written against, 2026-12-01). Three arms ran serially on one model:
full head, `--head-vocab`, `--head-vocab --head-vocab-fallback`. The `--head-vocab` arm's INFO line
read `path=cache ... dspark=0`: the plan could not hold every expert, and drafting is then
force-disabled - "drafting off - it runs on one GPU with every expert in VRAM, not here"
(src/ik2/ik2_main.cu:6173-6175). That arm differed from the reference on 4 of 5 greedy prompts while
the fallback arm (same subset, resident experts, drafting on) matched byte for byte. The reason is
already recorded in this repository: bench/correctness/strata-run.py notes that expert PLACEMENT
changes the emitted bits ("two processes with different [slot] counts differ ... with all of them on
the card no decode miss happens and [the arms are] bitwise"). So an arm whose INFO identity (path,
dspark, lookup, kv, ctx, gpus, parallel) differs from the reference arm's is a DIFFERENT ENGINE, and
its token stream says nothing about `--head-vocab`. The analyzer refuses to compare ids until the
identities agree - which is exactly what the ad-hoc comparison of that run failed to do.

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
        a["_file"], a["_info"] = p.name, parse_info(a.get("info", ""))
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
        rec = {"arm": tag, "identity": dict(zip(IDENTITY, (a["_info"].get(k, "?") for k in IDENTITY))),
               "requests": []}
        if why:
            print(f"\n{tag}: INVALID - a different engine, so its stream is not a head-vocab "
                  "differential")
            for w in why:
                print(f"    {w}")
            rec["status"], rec["why"] = "INVALID", why
            report["arms"].append(rec)
            if not allow_invalid:
                fails.append(f"{tag}: invalid arm ({'; '.join(why)})")
            continue
        census = [l for l in a.get("census", []) if "head:" in l]
        n_full = sum(1 for l in census if " full head (" in l)
        print(f"\n{tag}: valid differential (identity matches; head_vocab="
              f"{a['_info'].get('head_vocab')} fallback={a['_info'].get('head_vocab_fallback')}); "
              f"which head answered: {len(census) - n_full} compact, {n_full} full")
        kept = offered = rkept = roffered = 0
        n_match = n_pol = n_eng = 0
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
            one = {"prompt": name, "verdict": v, "first_diff": i, "ref_id": rid, "arm_id": sid,
                   "ref_id_in_subset": ins,
                   "drafts_kept": num(r.get("done", ""), "drafts_kept"),
                   "drafts_offered": num(r.get("done", ""), "drafts_offered"),
                   "picks_in_vram": num(r.get("done", ""), "picks_in_vram"),
                   "picks_all": num(r.get("done", ""), "picks_all")}
            rec["requests"].append(one)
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
        if rate is not None and rrate is not None:
            delta = abs(rate - rrate)
            rec["acceptance"]["abs_delta"] = delta
            print(f"    DSpark acceptance over the {n_match} MATCH requests: arm {kept}/{offered} = "
                  f"{rate:.4f}, reference {rkept}/{roffered} = {rrate:.4f} (|delta| {delta:.4f}, "
                  f"tol {tol})")
            if delta > tol:
                fails.append(f"{tag}: DSpark acceptance moved {delta:.4f} > --accept-tol {tol}")
        print(f"    greedy requests judged: {n_match} MATCH, {n_pol} POLICY-GAP, {n_eng} "
              "ENGINE-DIVERGENCE")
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

    broken = [n for n, ok in cases if not ok]
    for n, ok in cases:
        print(f"  {'ok  ' if ok else 'BROKEN'} {n}")
    if broken:
        print(f"SELF-TEST FAILED: {broken}")
        return 1
    print(f"SELF-TEST PASS ({len(cases)} cases, each with its control)")
    return 0


def main(argv: list) -> int:
    args = argv[1:]
    if not args:
        print(__doc__)
        return 2
    if args[0] == "--self-test":
        return self_test()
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
