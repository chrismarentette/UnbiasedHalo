#!/usr/bin/env python3
"""A stand-in for strata / strata-poly that speaks the line protocol (docs/BACKENDS.md), for tests without a GPU.

  GEN <max_new> [key=value ...] <id,id,...>   -> T <id> per token, then DONE
  STOP                                         -> the current request ends with finish=cancel
  QUIT                                         -> exit 0

Environment variables choose the answers, so one script covers the cases:
  FAKE_TOKENS     comma-separated ids to emit (default: the prompt ids echoed back, capped by max_new)
  FAKE_N_TOKENS   emit this many tokens of id FAKE_TOKEN_ID instead (burst tests)
  FAKE_TOKEN_ID   the id used by FAKE_N_TOKENS (default 100)
  FAKE_DELAY_MS   sleep this long between tokens (default 0)
  FAKE_CONTEXT    the context in the READY line (default 4096)
  FAKE_ERR        if set, answer every GEN with "ERR <text>" instead
  FAKE_DIE_AFTER  if set, exit 3 after emitting this many tokens of the first request
  FAKE_NO_STOP    if set, READY without "stop": STOP is ignored and the request runs to its end
  FAKE_PROMPT_N   if set, lie about the prompt size in DONE (mismatch test)
  FAKE_INFO       extra INFO fields appended to the INFO line (e.g. head_vocab=4 head_vocab_fallback=1)
  FAKE_GEN_LOG    if set, append every valid GEN header line to this file (frontend tests inspect the forwarding)
  FAKE_HEAD_SUBSET  comma-separated ids this fake's COMPACT head holds. With it set the fake answers a request
                    the subset cannot cover (or one that asks head_vocab=full) from the full head, and publishes
                    its promote count on an INFO line: head_vocab_full_head_requests=<n> (docs/HEAD_VOCAB.md).
"""
import os
import select
import sys
import time

out = sys.stdout
env = os.environ.get

# the compact head (--head-vocab), when the test gives the fake one: the ids it holds and how many requests it
# could NOT answer (the promote the engine's --head-vocab-fallback exists for)
hv_subset = None
if env("FAKE_HEAD_SUBSET"):
    hv_subset = {int(x) for x in env("FAKE_HEAD_SUBSET").split(",") if x}
hv_full = 0


def say(s):
    out.write(s + "\n")
    out.flush()


info = "INFO engine=fake batch_slots=0"
if env("FAKE_INFO"):
    info += " " + env("FAKE_INFO")
if hv_subset is not None:   # an engine with a compact head reports the promote counter from the start (0)
    info += " head_vocab_full_head_requests=%d" % hv_full
say(info)
say("READY %s%s" % (env("FAKE_CONTEXT", "4096"), "" if env("FAKE_NO_STOP") else " stop"))

first = True
pending = []  # lines read while checking for STOP that are not STOP/QUIT


def readline():
    if pending:
        return pending.pop(0)
    line = sys.stdin.readline()
    if line == "":
        sys.exit(0)
    return line.rstrip("\n")


def stop_requested():
    """Consume what is readable now; True if a STOP was among it."""
    stop = False
    while select.select([sys.stdin], [], [], 0)[0]:
        line = sys.stdin.readline()
        if line == "":
            sys.exit(0)
        line = line.rstrip("\n")
        if line == "STOP":
            stop = True
        elif line == "QUIT":
            sys.exit(0)
        else:
            pending.append(line)
    return stop


while True:
    line = readline()
    if line == "QUIT":
        sys.exit(0)
    if line == "STOP" or line == "":
        continue
    parts = line.split()
    if parts[0] not in ("GEN", "GENI") or len(parts) < 3:
        say("ERR expected: GEN <max_new> <id,id,...>")
        continue

    if env("FAKE_GEN_LOG"):
        try:
            with open(env("FAKE_GEN_LOG"), "a") as gf:
                gf.write(" ".join(parts) + "\n")
        except Exception:
            pass
    max_new = int(parts[1])
    prompt = [int(x) for x in parts[-1].split(",") if x]
    prompt_n = len(prompt)
    if env("FAKE_ERR"):
        say("ERR " + env("FAKE_ERR"))
        continue
    # WHICH head answers (docs/HEAD_VOCAB.md, the same rule as Verifier::request_head_vocab): the compact rows
    # when they cover the request, the full head when they do not. `full` asks for the full head, `subset` forces
    # the compact one, `auto`/absent reads the prompt. A promote is published on an INFO line the moment it is
    # decided, before any token: the frontend's /metrics counter is the operator's observable for it.
    hv_mode = next((w.split("=", 1)[1] for w in parts[2:] if w.startswith("head_vocab=")), None)
    if hv_subset is not None and (hv_mode == "full" or (hv_mode != "subset" and any(t not in hv_subset for t in prompt))):
        hv_full += 1
        say("INFO head_vocab_full_head_requests=%d" % hv_full)
    say("RESUME 0")
    say("PP %d %d 1 1000" % (prompt_n, prompt_n))
    if env("FAKE_N_TOKENS"):
        tokens = [int(env("FAKE_TOKEN_ID", "100"))] * int(env("FAKE_N_TOKENS"))
    elif env("FAKE_TOKENS"):
        tokens = [int(x) for x in env("FAKE_TOKENS").split(",") if x]
    else:
        tokens = prompt
    delay = float(env("FAKE_DELAY_MS", "0")) / 1000.0
    die_after = int(env("FAKE_DIE_AFTER", "0") or 0)
    produced = 0
    finish = "stop"
    for t in tokens:
        if produced >= max_new:
            finish = "length"
            break
        if stop_requested() and not env("FAKE_NO_STOP"):
            finish = "cancel"
            break
        say("T %d" % t)
        produced += 1
        if die_after and first and produced >= die_after:
            sys.exit(3)
        if delay:
            time.sleep(delay)
    first = False
    # DONE <generated> <prompt> <prompt_ms> <decode_ms> <finish> <drafts_accepted> <drafts_offered> <reused>
    say("DONE %d %s 12.5 %.1f %s 0 0 0" % (produced, env("FAKE_PROMPT_N", str(prompt_n)), produced * 10.0, finish))
