#!/usr/bin/env python3
"""A stand-in for strata / strata-poly that speaks the line protocol (docs/BACKENDS.md), for tests without a GPU.

  GEN <max_new> [key=value ...] <id,id,...>   -> T <id> per token, then DONE
  STOP                                         -> the current request ends with finish=cancel
  QUIT                                         -> exit 0
  VRAM [reserve_mib]                           -> the #533 control answer (docs/VRAM_ELASTIC.md)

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
  FAKE_PROMPT_EXPAND_ROWS  if set, add this many rows to DONE's prompt count for a GEN line with image= (Hy4 vision)
  FAKE_INFO       extra INFO fields appended to the INFO line (e.g. head_vocab=4 head_vocab_fallback=1)
  FAKE_GEN_LOG    if set, append every valid GEN header line to this file (frontend tests inspect the forwarding)
  FAKE_VRAM_ERR     if set, answer VRAM with "ERR <text>" (the /v1/vram refusal test)
  FAKE_VRAM_BUSY_MS sleep this long before answering VRAM (the command-timeout test)
  FAKE_VRAM_START   reserve_mib the fake reports when asked bare (default 1024)
  FAKE_VRAM_LOG     if set, append every VRAM line to this file (state-file replay test)
  FAKE_HEAD_SUBSET  comma-separated ids this fake's COMPACT head holds. With it set the fake answers a request
                    the subset cannot cover (or one that asks head_vocab=full) from the full head, and publishes
                    its promote count on an INFO line: head_vocab_full_head_requests=<n> (docs/HEAD_VOCAB.md).
  FAKE_SLOTS        conversation slots to pretend (--slots N in the real engine): every request says which slot it
                    went on with on a "SLOT <slot> <of> <held> <prompt>" line before its RESUME, picking the slot
                    whose stored prompt shares the longest prefix (the engine's own rule, mirrored small).
  FAKE_SCORECARD    if set, write one scorecard {...} JSON line to stderr per request, as strata-ik2 does: the
                    front end passes the engine's stderr through untouched, so it lands in the server's log.
  FAKE_ARGV_LOG     if set, write this process's argv (JSON) to this file at start: proof of what the front end
                    forwarded before the `--`.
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

# the conversation slots (--slots): what each one holds, and how it picks where a request goes
n_slots = int(env("FAKE_SLOTS", "0") or 0)
slot_prompts = [[] for _ in range(n_slots)]
slot_used = [0] * n_slots
seq_clock = 0
requests_done = 0
if env("FAKE_ARGV_LOG"):
    import json
    with open(env("FAKE_ARGV_LOG"), "a") as af:
        af.write(json.dumps(sys.argv[1:]) + "\n")


def say(s):
    out.write(s + "\n")
    out.flush()


info = "INFO engine=fake batch_slots=%d" % int(env("FAKE_BATCH_SLOTS", "0") or 0)
if n_slots:
    info += " slots=%d" % n_slots
if env("FAKE_INFO"):
    info += " " + env("FAKE_INFO")
if hv_subset is not None:   # an engine with a compact head reports the promote counter from the start (0)
    info += " head_vocab_full_head_requests=%d" % hv_full
say(info)
say("READY %s%s" % (env("FAKE_CONTEXT", "4096"), "" if env("FAKE_NO_STOP") else " stop"))

first = True
pending = []  # lines read while checking for STOP that are not STOP/QUIT
batch_cap = int(env("FAKE_BATCH_SLOTS", "0") or 0)
batch_active = {}  # slot -> {"tokens": [...], "produced": int, "max_new": int, "stop": bool, "t0": float}
eos_id = int(env("FAKE_EOS_ID")) if env("FAKE_EOS_ID") else None
bdone_mtp_suffix = ""
if env("FAKE_BDONE_MTP"):
    _mp = [int(x) for x in env("FAKE_BDONE_MTP").split(",")]
    if len(_mp) == 3:
        bdone_mtp_suffix = " %d %d %d" % (_mp[0], _mp[1], _mp[2])
pp_reused = int(env("FAKE_PP_REUSED")) if env("FAKE_PP_REUSED") else None
pp_mid_delay_ms = float(env("FAKE_PP_MID_DELAY_MS", "0") or 0)
omit_resume = env("FAKE_OMIT_RESUME") == "1"


def log_gen(text):
    if env("FAKE_GEN_LOG"):
        try:
            with open(env("FAKE_GEN_LOG"), "a") as gf:
                gf.write(text + "\n")
                gf.flush()
        except Exception:
            pass


def make_tokens(prompt):
    if env("FAKE_N_TOKENS"):
        return [int(env("FAKE_TOKEN_ID", "100"))] * int(env("FAKE_N_TOKENS"))
    if env("FAKE_TOKENS"):
        return [int(x) for x in env("FAKE_TOKENS").split(",") if x]
    return list(prompt)


def batch_tick():
    """Emit one BT (and BDONE if finished/stopped) for each active batch slot."""
    for s in sorted(list(batch_active.keys())):
        sl = batch_active[s]
        ms = (time.monotonic() - sl["t0"]) * 1000.0
        if sl["stop"]:
            say("BDONE %d %d cancel %.1f%s" % (s, sl["produced"], ms, bdone_mtp_suffix))
            del batch_active[s]
            continue
        if sl["produced"] >= sl["max_new"] or not sl["tokens"]:
            fin = "length" if sl["produced"] >= sl["max_new"] else "stop"
            say("BDONE %d %d %s %.1f%s" % (s, sl["produced"], fin, ms, bdone_mtp_suffix))
            del batch_active[s]
            continue
        tok = sl["tokens"].pop(0)
        say("BT %d %d" % (s, tok))
        sl["produced"] += 1
        if eos_id is not None and tok == eos_id:
            say("BDONE %d %d stop %.1f%s" % (s, sl["produced"], (time.monotonic() - sl["t0"]) * 1000.0, bdone_mtp_suffix))
            del batch_active[s]
        elif sl["produced"] >= sl["max_new"]:
            say("BDONE %d %d length %.1f%s" % (s, sl["produced"], (time.monotonic() - sl["t0"]) * 1000.0, bdone_mtp_suffix))
            del batch_active[s]
        elif not sl["tokens"]:
            say("BDONE %d %d stop %.1f%s" % (s, sl["produced"], (time.monotonic() - sl["t0"]) * 1000.0, bdone_mtp_suffix))
            del batch_active[s]


def readline():
    if pending:
        return pending.pop(0)
    if batch_cap > 0 and batch_active:
        delay = float(env("FAKE_DELAY_MS", "0")) / 1000.0
        wait = delay if delay > 0 else 0.0
        while batch_active:
            ready, _, _ = select.select([sys.stdin], [], [], wait)
            if ready:
                line = sys.stdin.readline()
                if line == "":
                    sys.exit(0)
                return line.rstrip("\n")
            batch_tick()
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
    if parts[0] == "BSTOP" and len(parts) == 2 and parts[1].isdigit():
        log_gen(line)
        s = int(parts[1])
        if s in batch_active:
            batch_active[s]["stop"] = True
        continue
    if parts[0] in ("BGEN", "BGENI") and batch_cap > 0:
        if len(parts) < 4 or not parts[1].isdigit() or not parts[2].isdigit():
            say("ERR BGEN: no such free slot (--batch %d) or a bad max_new" % batch_cap)
            continue
        bslot = int(parts[1])
        max_new = int(parts[2])
        if bslot < 0 or bslot >= batch_cap or bslot in batch_active or max_new < 1:
            say("ERR BGEN: no such free slot (--batch %d) or a bad max_new" % batch_cap)
            continue
        log_gen(" ".join(parts))
        prompt = [int(x) for x in parts[-1].split(",") if x]
        prompt_n = len(prompt)
        if env("FAKE_ERR"):
            say("ERR " + env("FAKE_ERR"))
            continue
        # Interleave active batch ticks before admitting so concurrent traffic is visible on the wire.
        if batch_active:
            batch_tick()
        if not omit_resume:
            say("RESUME %d" % (pp_reused if pp_reused is not None else 0))
        if pp_mid_delay_ms > 0 and prompt_n >= 2:
            mid = max(pp_reused if pp_reused is not None else 0, prompt_n // 2)
            if mid < prompt_n:
                if pp_reused is not None:
                    say("PP %d %d 1 1000 %d" % (mid, prompt_n, pp_reused))
                else:
                    say("PP %d %d 1 1000" % (mid, prompt_n))
                time.sleep(pp_mid_delay_ms / 1000.0)
        if pp_reused is not None:
            say("PP %d %d 1 1000 %d" % (prompt_n, prompt_n, pp_reused))
        else:
            say("PP %d %d 1 1000" % (prompt_n, prompt_n))
        tokens = make_tokens(prompt)
        t0 = time.monotonic()
        first_tok = tokens.pop(0)
        say("T %d" % first_tok)
        produced = 1
        if eos_id is not None and first_tok == eos_id:
            fin = "stop"
            cont = False
        elif not tokens:
            fin = "stop"
            cont = False
        elif max_new <= 1:
            fin = "length"
            cont = False
        else:
            fin = "length"
            cont = True
        say("DONE %d %s 12.5 %.1f %s 0 0 %d" % (produced, env("FAKE_PROMPT_N", str(prompt_n)), (time.monotonic() - t0) * 1000.0, fin, pp_reused if pp_reused is not None else 0))
        if cont:
            batch_active[bslot] = {
                "tokens": tokens,
                "produced": produced,
                "max_new": max_new,
                "stop": False,
                "t0": t0,
            }
        say("BADM %d %d" % (bslot, 1 if cont else 0))
        continue
    if parts[0] == "VRAM" and len(parts) <= 2:
        if batch_active:
            say("ERR VRAM: not while batch slots are writing")
            continue
        # the #533 control command (docs/VRAM_ELASTIC.md, halo-opt-5b). FAKE_VRAM_ERR answers ERR instead;
        # FAKE_VRAM_BUSY_MS sleeps before answering (the engine-side timeout test); FAKE_VRAM_LOG records every
        # VRAM line - the /v1/vram tests and the --vram-state-file replay assert on it.
        if env("FAKE_VRAM_LOG"):
            try:
                with open(env("FAKE_VRAM_LOG"), "a") as vf:
                    vf.write(line + "\n")
            except OSError as exc:   # a missing assert file must not hide: say so where the server log shows it
                sys.stderr.write("fake-engine: FAKE_VRAM_LOG write failed: %s\n" % exc)
                sys.stderr.flush()
        if env("FAKE_VRAM_BUSY_MS"):
            time.sleep(float(env("FAKE_VRAM_BUSY_MS")) / 1000.0)
        if env("FAKE_VRAM_ERR"):
            say("ERR " + env("FAKE_VRAM_ERR"))
            continue
        arg = parts[1] if len(parts) > 1 else None
        if arg is not None and not arg.isdigit():
            say("ERR expected: VRAM [reserve_mib]")
            continue
        reserve = int(arg) if arg is not None else int(env("FAKE_VRAM_START", "1024"))
        slots = max(4, 64 - reserve // 64)   # geometry a real engine would report: fewer slots, bigger reserve
        say("VRAM reserve_mib=%d expert_slots=%d expert_slots_full=%d expert_cache_mib=%d "
            "expert_cache_full_mib=%d vram_free_mib=%d prompt_chunk=512"
            % (reserve, slots, 64, slots * 32, 2048, reserve))
        continue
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
    if env("FAKE_PROMPT_EXPAND_ROWS") and any(w.startswith("image=") for w in parts[2:]):
        prompt_n += int(env("FAKE_PROMPT_EXPAND_ROWS"))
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
    if n_slots:
        # the engine's rule in miniature: the slot that holds the most of this prompt, else an empty one,
        # else the one used longest ago
        pick, pick_n = -1, 0
        for s in range(n_slots):
            held = 0
            while held < len(slot_prompts[s]) and held < prompt_n and slot_prompts[s][held] == prompt[held]:
                held += 1
            if held > pick_n:
                pick, pick_n = s, held
        if pick < 0:
            for s in range(n_slots):
                if not slot_prompts[s] and (pick < 0 or slot_used[s] < slot_used[pick]):
                    pick = s
        if pick < 0:
            for s in range(n_slots):
                if pick < 0 or slot_used[s] < slot_used[pick]:
                    pick = s
        seq_clock += 1
        slot_used[pick] = seq_clock
        say("SLOT %d %d %d %d" % (pick, n_slots, pick_n, prompt_n))
    if env("FAKE_SCORECARD"):
        requests_done += 1
        sys.stderr.write('scorecard {"request":%d,"resident":0,"residency":1.0,"cache_slots":0,"experts":0,'
                         '"cache_mib":0,"cold":0,"prefill":{"tokens":%d,"s":0.001,"tok_s":1000.0,"picks":0,'
                         '"hit_rate":1.0,"waited":0,"cpu":0,"pcie_mib":0.0,"pcie_mib_s":0.0},'
                         '"decode":{"tokens":0,"s":0.0,"tok_s":0.0,"picks":0,"hit_rate":1.0,"waited":0,'
                         '"cpu":0,"cpu_share":0.0,"pcie_mib":0.0,"pcie_mib_s":0.0},"critical":0}\n'
                         % (requests_done, prompt_n))
        sys.stderr.flush()
    if not omit_resume:
        say("RESUME %d" % (pp_reused if pp_reused is not None else 0))
    if pp_reused is not None:
        say("PP %d %d 1 1000 %d" % (prompt_n, prompt_n, pp_reused))
    else:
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
    if n_slots:
        slot_prompts[pick] = prompt   # (what this conversation now is: its prompt plus the answer, held as a prompt)
    say("DONE %d %s 12.5 %.1f %s 0 0 %d" % (produced, env("FAKE_PROMPT_N", str(prompt_n)), produced * 10.0, finish, pp_reused if pp_reused is not None else 0))
