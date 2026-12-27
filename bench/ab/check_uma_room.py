#!/usr/bin/env python3
"""Jig verifier for bench/ab/uma_room.py: does the room guard bound the ask in BOTH directions?

    # the shipped guard on the REFUSES snapshot; the mirrored control tree drops one line, the GTT clamp
    # in <mirrored bench/ab>/uma_room.py's room_mib()
    run_jig.py --verifier bench/ab/check_uma_room.py \
               --extra-arg=--expect=REFUSES --extra-arg=--model-mib=6144 \
               --target bench/ab/fixtures/refuse-gtt-aperture-clamped.json \
               --neg-control <mirrored bench/ab>/fixtures/refuse-gtt-aperture-clamped.json

    # and the other direction: forcing `fits` False in a mirrored tree must kill a green-looking run
    run_jig.py --verifier bench/ab/check_uma_room.py \
               --extra-arg=--expect=FITS --extra-arg=--model-mib=8192 --extra-arg=--kv-mib=4096 \
               --target bench/ab/fixtures/fits-small-model.json \
               --neg-control <mirrored bench/ab>/fixtures/fits-small-model.json

6144 is not an arbitrary size: the ask it sizes is 7936 MiB, which clears the unclamped room (10240 MiB) and not the
clamped one (4096 MiB), so a clamped-out mutant really does answer FITS.  Keep a REFUSES arm inside the guard's
*normal* reserve band: this verifier hardcodes the 256 MiB reserve below, while `default_reserve_mib` widens to 512
once `model + 4096 MiB` exceeds `MemAvailable` - a RAM-tight `--model-mib` (above 14336 MiB for this snapshot) makes
the arithmetic check disagree and fail closed, which is the guard being told about a regime the snapshot does not
describe, not a fixture bug.

The guard is worthless if it always refuses (nothing ever gets measured) and dangerous if it ever says FITS to a
load that will not fit (the resident engine pays for it).  So the check has to be able to kill both failure modes,
which means the target and the negative control are the same tree shape - a mirrored `bench/ab` with one mutated
line in its `uma_room.py` - and the verifier drives the guard *out of the target's own tree*.

It re-computes the inequality here, in its own words (MemAvailable floor, the min() against the GTT aperture, the
sum of the ask), and requires three agreements: the guard's room/need numbers, the verdict implied by its own
numbers, and the verdict the fixture declares.  A real violation prints `FAIL: <invariant>`; a fixture it cannot
read prints `SETUP ERROR:` and exits 3, which the jig must never accept as a kill.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys

KBESIDE_MIB = 1536          # src/poly/engine.cpp@kbeside_def - restated on purpose: this is the independent recomputation
RESERVE_MIB = 256           # default_reserve_mib()'s floor
FLOOR_MIN_MIB = 8 * 1024    # src/ik2/ik2_main.cu@floor_8gib - max(8 GiB, 10 % MemTotal)
FLOOR_TOTAL_PCT = 0.10


def fail(msg: str) -> int:
    print(f"FAIL: {msg}")
    return 1


def setup(msg: str) -> int:
    print(f"SETUP ERROR: {msg}")
    return 3


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="jig verifier for the bench/ab room guard")
    ap.add_argument("--expect", required=True, choices=["FITS", "REFUSES"])
    ap.add_argument("--model-mib", type=int, required=True)
    ap.add_argument("--kv-mib", type=int, default=0)
    ap.add_argument("snapshot", help="a bench/ab/fixtures/*.json; the guard under test is the one in its tree")
    a = ap.parse_args(argv)

    snap_path = pathlib.Path(a.snapshot)
    guard = snap_path.resolve().parent.parent / "uma_room.py"        # fixtures/ sits inside bench/ab/
    if not guard.is_file():
        return setup(f"no guard to drive at {guard}")
    try:
        snap = json.loads(snap_path.read_text(encoding="utf-8"))
        avail, total, gtt = int(snap["mem_available_mib"]), int(snap["mem_total_mib"]), int(snap["gtt_free_mib"])
    except (OSError, ValueError, KeyError) as e:
        return setup(f"cannot use {snap_path.name} as a memory snapshot ({e!r})")

    floor = max(FLOOR_MIN_MIB, int(total * FLOOR_TOTAL_PCT))
    room = min(gtt, avail - floor)
    ask = a.model_mib + a.kv_mib + KBESIDE_MIB + RESERVE_MIB
    want = "FITS" if ask <= room else "REFUSES"
    detail = (f"room={room} (GTT free {gtt} clamped against MemAvailable {avail} minus a {floor} MiB floor), "
              f"need={ask}")

    if want != a.expect:
        return setup(f"{snap_path.name} declares {a.expect} but its own numbers say {want} ({detail})")

    import tempfile
    with tempfile.TemporaryDirectory() as td:
        out = pathlib.Path(td) / "verdict.json"
        r = subprocess.run([sys.executable, str(guard), "--snapshot", str(snap_path),
                            "--model-mib", str(a.model_mib), "--kv-mib", str(a.kv_mib), "--json", str(out)],
                           capture_output=True, text=True)
        if r.returncode == 2:
            return setup(f"the guard could not size the ask: {(r.stderr or r.stdout).strip()[:200]}")
        try:
            got = json.loads(out.read_text(encoding="utf-8"))     # the file, not stdout: stdout is the human line
        except (OSError, ValueError) as e:
            return setup(f"the guard wrote no verdict JSON ({e!r}); stdout was {r.stdout[:200]!r}")
    verdict = "FITS" if got.get("fits") else "REFUSES"

    if int(got.get("room_mib", -1)) != room or int(got.get("need_mib", -1)) != ask:
        return fail("room/need arithmetic disagrees with an independent recomputation: guard says "
                    f"room={got.get('room_mib')} need={got.get('need_mib')}, recomputed {detail}")
    if bool(got.get("fits")) != (int(got["room_mib"]) >= int(got["need_mib"])):
        return fail(f"the guard's verdict does not follow from its own numbers: room={got['room_mib']} "
                    f"need={got['need_mib']} answered {verdict}")
    if verdict != want:
        if want == "REFUSES":
            return fail("the room clamp does not bound the ask: the guard answered FITS where "
                        f"{detail} refuses it - a GTT figure that is the aperture's total rather than its free "
                        "remainder, or a missing floor, makes the clamp disappear")
        return fail(f"the guard refuses a machine that has room: {detail}, {room - ask} MiB spare - a guard that "
                    "always answers no measures nothing")
    print(f"PASS: {verdict} on {snap_path.name} ({detail})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
