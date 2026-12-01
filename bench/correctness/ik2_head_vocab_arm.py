#!/usr/bin/env python3
"""One arm of the `strata-ik2 --head-vocab` differential, memory-guarded, with the engine's WHOLE output.

    ik2_head_vocab_arm.py <tag> --engine PATH --model PATH --ids DIR --out DIR \
        [--subset FILE] [--draft FILE] [--head-vocab FILE] [--head-vocab-fallback] \
        [--max-context N] [--model-gib G] [--reserve-gib G] [--no-draft] [--force] [--simulate-scenario F]

Why this file exists (both halves are bugs this card actually hit):

 1. THE GUARD. On an integrated AMD GPU strata-ik2 has no offload path (src/ik2/ik2_main.cu, HIP branch),
    so an over-size launch pins every expert - GTT pages on an APU are host RAM, otherwise cudaHostAlloc'd
    RAM - while the engine plans on
        room = min(HIP/GTT free, MemAvailable - max(8 GiB, 10% of MemTotal))
    Launching past `experts + dense + kv + reserve > room` is how the host global OOM of 2026-11-30
    happened. So the inequality is evaluated before exec, re-evaluated never mid-flight, a watchdog kills
    THIS engine's PID (exact PID; never a pattern kill) if MemAvailable falls under the watchdog line, and
    `--force` is required to override. The measured `--model-gib` comes from a tensor offset census of that
    GGUF (tools/head_vocab.py's neighbourhood, not a guess) - pass it, do not guess it.

 2. THE TRANSCRIPT. The first version of this harness kept INFO lines plus a filtered stderr tail and threw
    the rest of the engine's stdout away. That is exactly the line that tells you an arm is not the engine
    you meant: the plan verdict ("... : every expert stays in VRAM"), "resident: every expert in VRAM" and
    "resident path off: ..." / "NOTE maya-ik2: drafting off - ...". An arm whose INFO said path=cache with
    the LARGEST free-memory margin of the run was reported as "memory", and the artifacts could not have
    said otherwise. Now: `stdout_lines` keeps every line the engine wrote, `info_session` keeps the INFO
    lines emitted after READY (the per-promote head_vocab_full_head_requests), and `plan` extracts the
    verdict lines. The promote counter itself is also in docs/HEAD_VOCAB.md.

 3. THE VERDICT. After READY the runner reads its own INFO and refuses to call the arm usable when the
    engine contradicts its own plan (planned resident, reported path != resident; or drafting requested and
    dspark=0 with no NOTE explaining it). That is the harness half of the machine guard; the engine half
    dies at startup (src/ik2/ik2_head_vocab.hpp). Exit 4 means "arm ran on the wrong path" - not a parity
    result, and never feedable to ik2_head_vocab_parity.py as one.

4. THE ENGINE ARGUMENT. This runner execs `--engine`, so handing it one of its own harnesses is a spawn
   chain rather than an arm: the check invokes the runner, the runner execs the check, the check invokes the
   runner again. `--engine` is therefore refused (usage line + named reason, exit 2) when it does not exist,
   is not a regular file, or resolves - after Path.resolve(), so symlinks count - to this runner,
   head-vocab-arm-check/check_head_vocab_arm.py, head-vocab-arm-check/check_no_arg_guard.py or
   ik2_head_vocab_parity.py. The refusal is evaluated before the memory guard and before any fork, so it
   allocates nothing and spawns nothing. A COPY of a harness placed elsewhere cannot be caught by a path
   comparison and is not claimed to be: that class needs the caller's discipline.

Requests: five greedy prompts, then the CJK prompt (the fallback probe), then one temperature>0 control.
Greedy = no `temperature=` key at all (frontend/strata_context.cpp forwards the key only for temp > 0, and
ik2_main's serve parser defaults it to 0). A `temp>0` stream is a control, never a parity measurement.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

GIB = 1024 ** 3
GREEDY = ("p0", "p1", "p2", "p3", "p4")
INFO_KEYS = ("path", "dspark", "lookup", "kv", "ctx", "gpus", "parallel", "head_vocab",
             "head_vocab_fallback", "head_vocab_full_head_requests", "drafting")
HERE = Path(__file__).resolve().parent
# Harnesses of this runner (paths relative to this file). They are refused as --engine: see docstring 4.
HARNESS_NAMES = ("ik2_head_vocab_arm.py",
                 "head-vocab-arm-check/check_head_vocab_arm.py",
                 "head-vocab-arm-check/check_no_arg_guard.py",
                 "ik2_head_vocab_parity.py")


def room_gib(mem_total_kib: int, mem_avail_kib: int, hip_free_gib: float) -> float:
    """The engine's own planner inequality (integrated-AMD branch), in GiB."""
    margin = max(8.0, (mem_total_kib / (1024 * 1024)) * 0.10)
    return max(0.0, min((mem_avail_kib / (1024 * 1024)) - margin, hip_free_gib))


def read_meminfo() -> tuple[int, int]:
    mem = {}
    with open("/proc/meminfo") as f:
        for line in f:
            m = re.match(r"(MemTotal|MemAvailable):\s+(\d+) kB", line)
            if m:
                mem[m.group(1)] = int(m.group(2))
    return mem["MemTotal"], mem["MemAvailable"]


def gtt_free_gib() -> float:
    try:
        out = subprocess.run(["rocm-smi", "--showmeminfo", "gtt"], capture_output=True,
                             text=True, timeout=60).stdout
        vals = [int(x) for x in re.findall(r"GTT Total(?: Used)? Memory \(B\): (\d+)", out)]
        if len(vals) >= 2:
            return (vals[0] - vals[1]) / GIB
    except Exception:
        pass
    return float("inf")


def parse_info(line: str) -> dict:
    return dict(t.partition("=")[::2] for t in line.split() if "=" in t)


def engine_refusal(engine: str) -> str | None:
    """The named reason this --engine must be refused, or None when it is a legitimate engine to exec."""
    p = Path(engine)
    r = p.resolve()
    if not p.is_file():
        return f"{r} is not a regular file" if p.exists() else f"{r} does not exist"
    for name in HARNESS_NAMES:
        if r == (HERE / name).resolve():
            return (f"{r} is a harness of this runner ({name}): the runner execs --engine and that harness "
                    f"invokes the runner, so this is a spawn chain and not an arm")
    return None


def main() -> int:
    ap = argparse.ArgumentParser(add_help=True, description=__doc__.splitlines()[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tag")
    ap.add_argument("--engine", required=True, help="strata-ik2 binary")
    ap.add_argument("--model", required=True)
    ap.add_argument("--ids", required=True, help="directory of <name>.txt prompt-id files")
    ap.add_argument("--out", required=True, help="artifact dir (ik2_head_vocab_parity.py --analyze takes it)")
    ap.add_argument("--subset", help="the HeadSubset .bin passed to --head-vocab (copied into --out)")
    ap.add_argument("--draft", help="MTP drafter weights (omit with --no-draft)")
    ap.add_argument("--head-vocab", dest="hv")
    ap.add_argument("--head-vocab-fallback", dest="hv_fallback", action="store_true")
    ap.add_argument("--no-draft", action="store_true")
    ap.add_argument("--max-context", type=int, default=32768)
    ap.add_argument("--model-gib", type=float, default=float(os.environ.get("IK2HV_MODEL_GIB", "0")),
                    help="experts + dense weights of THIS model, from a GGUF offset census")
    ap.add_argument("--reserve-gib", type=float, default=1.5)
    ap.add_argument("--kv-gib", type=float, default=0.5, help="at --max-context (fp8 KV); scales linearly")
    ap.add_argument("--watchdog-mib", type=int, default=6 * 1024)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--simulate-scenario", help="JSON {mem_total_kib,mem_available_kib,hip_free_gib}; launch nothing")
    ap.add_argument("--request", action="append", default=None,
                    help="name[@temp] (default: the card's five greedy + cjk + one sampling control)")
    a = ap.parse_args()
    # BEGIN ENGINE GUARD (refuse a self-referential / missing --engine before the memory guard and any fork;
    # make_mutant.py runner-engine-guard strips this block to prove the refusal has a verifier behind it)
    bad_engine = engine_refusal(a.engine)
    if bad_engine is not None:
        ap.error(bad_engine)          # usage line + named reason on stderr, exit 2: no fork, no allocation
    # END ENGINE GUARD
    if not a.model_gib:
        print("--model-gib is required (measured experts + dense GiB of this GGUF, or IK2HV_MODEL_GIB): the "
              "guard is only as good as that census", flush=True)
        return 2

    out_dir = os.path.abspath(a.out)
    os.makedirs(out_dir, exist_ok=True)
    kv = a.kv_gib * a.max_context / 32768.0
    tot, av = read_meminfo()
    hip = gtt_free_gib()
    need = a.model_gib + kv + a.reserve_gib
    room = room_gib(tot, av, hip)
    print(f"guard: room={room:.2f} GiB need={need:.2f} GiB (experts+dense={a.model_gib:.2f} kv={kv:.2f} "
          f"reserve={a.reserve_gib:.2f}); MemAvailable={av / (1024 * 1024):.2f} GiB, HIP/GTT free="
          f"{hip:.2f} GiB -> {'PROCEED' if room >= need else 'REFUSE'}", flush=True)
    if room < need and not a.force:
        print("REFUSING to launch: strata-ik2 would pin every expert with less room than its own UMA guard "
              "admits. Free memory (unload the resident engine) or pass --force if you own that risk.",
              flush=True)
        return 3
    if a.simulate_scenario:
        print("simulate-only: nothing launched")
        return 0

    ids = {n: open(os.path.join(a.ids, n + ".txt")).read().split() for n in GREEDY + ("cjk",)}
    ids = {k: ",".join(v) for k, v in ids.items()}
    requests = a.request or [*[f"{n}" for n in GREEDY], "cjk", "p1@0.9"]
    eng_log = os.path.join(out_dir, f"engine-{a.tag}.log")
    cmd = [a.engine, "--model", a.model, "--serve", "--max-context", str(a.max_context)]
    if not a.no_draft and a.draft:
        cmd += ["--draft", a.draft, "--drafting", "on"]
    if a.hv:
        cmd += ["--head-vocab", a.hv]
    if a.hv_fallback:
        cmd += ["--head-vocab-fallback"]

    log = open(eng_log, "w")
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log,
                            text=True, bufsize=1)
    print("engine pid", proc.pid, flush=True)

    def watchdog():
        while proc.poll() is None:
            av = 0
            with open("/proc/meminfo") as f:
                for line in f:
                    if line.startswith("MemAvailable"):
                        av = int(line.split()[1])
            if av < a.watchdog_mib * 1024:
                print(f"WATCHDOG MemAvailable={av // 1024} MiB, killing {proc.pid}", flush=True)
                proc.send_signal(signal.SIGKILL)
                return
            time.sleep(5)
    if a.watchdog_mib > 0:   # (0: off - the stub-driven tests of this runner run on a loaded box)
        threading.Thread(target=watchdog, daemon=True).start()

    art = {"tag": a.tag, "cmd": cmd, "guard": {"room_gib": room, "need_gib": need,
                                              "mem_available_kib": av, "hip_free_gib": hip,
                                              "kv_gib": kv, "model_gib": a.model_gib},
           "info": "", "info_session": [], "stdout_lines": [], "plan": {}, "requests": []}

    # Handshake: everything the engine prints before READY is kept (the plan verdict, the resident gate's
    # verdict, the drafter's NOTE lines), INFO lines are collected, and dying before READY is reported.
    infos, ready, t_load = [], False, time.time()
    while time.time() - t_load < 1800:
        l = proc.stdout.readline()
        if not l:
            print(f"ENGINE_EOF before READY (rc={proc.poll()})", flush=True)
            break
        l = l.rstrip()
        art["stdout_lines"].append(l)
        if l.startswith("INFO"):
            infos.append(l)
            print("INFO:", l[:220], flush=True)
        elif l.startswith(("READY", "@READY")):
            ready = True
            break
        elif l.startswith("ERR"):
            print("PRE-READY ERR:", l[:220], flush=True)
    art["info"] = " | ".join(infos)
    art["ready"] = ready
    for l in art["stdout_lines"]:
        if "free:" in l and l.startswith("experts "):
            art["plan"]["fit"] = l
        elif l.startswith("resident:"):
            art["plan"]["resident"] = l
        elif l.startswith("resident path off:"):
            art["plan"]["resident_off"] = l
        elif l.startswith("drafting:"):
            art["plan"]["drafting"] = l
        elif l.startswith("NOTE maya-ik2:"):
            art["plan"].setdefault("notes", []).append(l)
        elif l.startswith("head subset:"):
            art["plan"].setdefault("head", []).append(l)

    hv = "auto" if a.hv else None

    def request(spec):
        name, _, temp = spec.partition("@")
        keys = (("head_vocab=" + hv) if hv else "") + (f" temperature={temp} seed=7" if temp else "")
        proc.stdin.write(f"GEN {256} {keys} {ids[name]}\n")
        proc.stdin.flush()
        toks, done, t0 = [], None, time.time()
        while True:
            l = proc.stdout.readline()
            if not l:
                done = "ENGINE_EXITED"
                break
            l = l.rstrip()
            art["stdout_lines"].append(l)
            if l.startswith("T "):
                toks.append(int(l[2:].split()[-1]))
            elif l.startswith("INFO"):
                art["info_session"].append(l)      # (the promote counter lives here, not in the head)
                print("INFO(session):", l[:200], flush=True)
            elif l.startswith(("DONE", "ERR")):
                done = l
                break
            if time.time() - t0 > 3600:
                done = "TIMEOUT"
                break
        art["requests"].append({"prompt": name, "hv": hv, "max_new": 256, "temp": temp or None,
                                "tokens": toks, "done": done})
        print(name, hv, len(toks), (done or "")[:140], flush=True)

    if ready:
        for spec in requests:
            request(spec)
    else:
        art["fatal"] = "engine never reached READY; no requests sent"
    try:
        proc.stdin.write("QUIT\n")
        proc.stdin.flush()
        proc.wait(timeout=60)
    except Exception:
        pass
    if proc.poll() is None:
        proc.kill()                        # exact PID, never a pattern kill
    log.close()

    art["census"] = [l.rstrip() for l in open(eng_log)
                     if "head:" in l or "head subset" in l or "head_vocab_full_head_requests" in l]
    # the head's own startup/census lines go to STDERR (stdout is the serve protocol; only the release line
    # is on stdout), so the plan's head record merges both.
    art["plan"]["head"] = art["plan"].get("head", []) + \
        [l.rstrip() for l in open(eng_log) if l.startswith("head subset:")]
    art["plan"]["census"] = [l for l in art["census"] if "head:" in l and "head subset" not in l]
    # The banner is the INFO line with the engine's identity. The per-promote INFO carries ONE key and would
    # answer None for everything else, so picking "the last INFO line" here would invent a path conflict.
    banner = [l for l in art["stdout_lines"] if l.startswith("INFO") and " engine=" in l]
    info = parse_info(banner[-1]) if banner else {}
    art["info_final"] = {k: info.get(k) for k in INFO_KEYS}
    art["info_promotes"] = [l for l in art["info_session"] if "head_vocab_full_head_requests" in l]

    # ---- the harness half of the machine guard: the engine's reported path must agree with its own plan.
    # (The engine half dies at startup - src/ik2/ik2_head_vocab.hpp. These two must fail together: an arm
    #  that lost the resident path is not a --head-vocab differential, it is a different engine.)
    problems = []
    planned_resident = "every expert stays in VRAM" in art["plan"].get("fit", "")
    if ready and planned_resident and info.get("path") != "resident":
        problems.append(f'plan said "every expert stays in VRAM" but INFO path={info.get("path")}')
    if "resident_off" in art["plan"]:
        problems.append("the resident gate refused: " + art["plan"]["resident_off"])
    # drafting: dspark=0 is only legitimate when the engine SAID why (a NOTE line), which is the planner's
    # documented "the drafter's room does not fit beside the model" decision, not a silent loss.
    notes = " ".join(art["plan"].get("notes", []))
    if not a.no_draft and a.draft and ready and info.get("dspark") == "0" and "draft" not in notes.lower():
        problems.append(f'drafting requested, INFO dspark=0 and no NOTE explained it (notes: {notes or "none"})')

    # ---- the subset in the artifact dir must be the file the engine loaded (the analyzer checks it too)
    if a.subset:
        dst = os.path.join(out_dir, "subset.bin")
        if not os.path.exists(dst):
            shutil.copyfile(a.subset, dst)
        rows = len(open(dst, "rb").read()) // 4
        art["subset_rows"] = rows
        # The reference arm copies the subset in for provenance without passing --head-vocab, so head_vocab=0
        # is legitimate ONLY when the flag was not given. With --head-vocab, INFO must report these rows.
        reported = info.get("head_vocab")
        if reported is None:
            if ready:
                problems.append("INFO line missing head_vocab= - the engine's head mode was not recorded")
        elif a.hv:
            if reported != str(rows):
                problems.append(f"INFO head_vocab={reported} != subset.bin's {rows} rows")
        elif reported not in ("0", str(rows)):
            problems.append(f"INFO head_vocab={reported} on an arm that passed no --head-vocab")
        if a.hv and os.path.abspath(a.subset) != os.path.abspath(dst):
            same = open(a.subset, "rb").read() == open(dst, "rb").read()
            art["subset_matches_flag"] = same
            if not same:
                problems.append("--head-vocab points at a different file than subset.bin in --out")
    art["path_conflict"] = problems
    json.dump(art, open(os.path.join(out_dir, f"arm-{a.tag}.json"), "w"), indent=1)
    print(f'WROTE {out_dir}/arm-{a.tag}.json rc={proc.returncode} census={len(art["census"])} '
          f'path={info.get("path")} dspark={info.get("dspark")}')
    if problems:
        print("ARM PATH CONFLICT (not a parity result):", flush=True)
        for p in problems:
            print("  -", p, flush=True)
        return 4
    return 0 if ready else 1


if __name__ == "__main__":
    sys.exit(main())
