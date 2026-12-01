#!/usr/bin/env python3
"""A stub that speaks strata-ik2's --serve protocol: the CLEAN case (resident path kept, DSpark on).

Used by check_head_vocab_harness.py (see also stub_engine_b1.py, the negative control). It exists so the
arm runner's transcript capture and path guard can be tested without a model, a GPU, or a node.
"""
import sys

INFO = ("INFO engine=ik2 engine_kind=ik2 model=Inkling-2 kv=f16 ctx=32768 gpus=1 dspark=1 lookup=1 "
        "drafting=on experts=3072 parallel=1 watchdog_s=600 path=resident head_vocab={hv} "
        "head_vocab_fallback={fb} head_vocab_full_head_requests=0")


def emit(s, stream=None):
    (stream or sys.stdout).write(s + "\n")
    (stream or sys.stdout).flush()


def main():
    hv = "4" if "--head-vocab" in sys.argv else "0"
    fb = "1" if "--head-vocab-fallback" in sys.argv else "0"
    emit("experts 14.7 GiB, dense weights 1.6 GiB as blocks, K / V cache 0.5 GiB, 106.0 GiB free: "
         "every expert stays in VRAM")
    emit("drafting: the drafter and the prompt lookup, 0.72 GiB of VRAM beside the model (the plan as "
         "without it)")
    if hv != "0":
        # gather line: stderr (stdout is the protocol); the release line: stdout
        emit("head subset: 4 of 8 rows gathered (0.0 MiB of 0.0, layout Q8 planar), "
             + ("full head kept for fallback" if fb != "0" else "full head to be released"), sys.stderr)
        if fb == "0":
            emit("head subset: full head released (0.0 MiB returned; 0.0 MiB of compact rows resident)")
    emit("resident: every expert in VRAM (3072 copied in 1.0 s), a CUDA graph each")
    emit(INFO.format(hv=hv, fb=fb))
    emit("READY")
    n_full = 0
    for line in sys.stdin:
        if line.startswith("QUIT"):
            return 0
        if not line.startswith("GEN"):
            continue
        full = fb != "0" and n_full == 0
        emit("maya-ik2: head: %s head (%s)" % ("full" if full else "compact",
              "prompt outside the subset" if full else "prompt in the subset"), sys.stderr)
        toks = [7, 9, 11, 4242][:3]
        for i, t in enumerate(toks):
            emit(f"T {i} {t}")
        if full:      # one promote, announced on its own INFO line after READY
            n_full += 1
            emit(f"INFO head_vocab_full_head_requests={n_full}")
        emit("DONE 3 5 1.0 2.0 length 2 4 0 384 384")
    return 0


sys.exit(main())
