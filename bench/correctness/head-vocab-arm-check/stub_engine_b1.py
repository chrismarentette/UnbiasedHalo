#!/usr/bin/env python3
"""Negative control for check_head_vocab_harness.py: the B1 shape.

The engine PLANNED the resident path ("every expert stays in VRAM"), then its resident gate refused with
"a dense matrix is not kept as blocks" (what release_full_head used to cause in compact-only mode), INFO
says path=cache dspark=0, and no NOTE explains the missing drafter. The arm runner must refuse to call this
a usable arm (exit 4) - which is what makes the verifier's PASS on stub_engine_good.py a real result.
"""
import sys

INFO = ("INFO engine=ik2 engine_kind=ik2 model=Inkling-2 kv=f16 ctx=32768 gpus=1 dspark=0 lookup=0 "
        "drafting=off experts=3072 parallel=1 watchdog_s=600 path=cache head_vocab={hv} "
        "head_vocab_fallback={fb} head_vocab_full_head_requests=0")


def emit(s):
    sys.stdout.write(s + "\n")
    sys.stdout.flush()


def main():
    hv = "4" if "--head-vocab" in sys.argv else "0"
    fb = "1" if "--head-vocab-fallback" in sys.argv else "0"
    emit("experts 14.7 GiB, dense weights 1.6 GiB as blocks, K / V cache 0.5 GiB, 106.0 GiB free: "
         "every expert stays in VRAM")
    emit("drafting: the drafter and the prompt lookup, 0.72 GiB of VRAM beside the model (the plan as "
         "without it)")
    emit("head subset: 4 of 8 rows gathered (0.0 MiB of 0.0, layout Q8 planar), full head to be released")
    emit("resident path off: a dense matrix is not kept as blocks")     # <-- the B1 tell
    emit(INFO.format(hv=hv, fb=fb))
    emit("READY")
    for line in sys.stdin:
        if line.startswith("QUIT"):
            return 0
        if not line.startswith("GEN"):
            continue
        for i, t in enumerate([7, 25, 11][:3]):
            emit(f"T {i} {t}")
        emit("DONE 3 5 1.0 2.0 length 0 0 0 96670 97920")
    return 0


sys.exit(main())
