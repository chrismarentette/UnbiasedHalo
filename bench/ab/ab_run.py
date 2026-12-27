#!/usr/bin/env python3
"""A/B: strata-poly on HIP/ROCm against llama.cpp's Vulkan build, on the same GGUFs, on this machine.

Speed alone cannot decide this comparison.  Both engines read the same GGUF through their own quantisation kernels,
so the only quality number that is not a language-model opinion is the one taken at the logits: for identical token
ids, compare the two distributions token by token (KL divergence, Top-1 agreement, NLL/PPL against the same target
ids).  Sampling temperature cannot be compared to sampling temperature - one seed change moves every token after
it - so nothing in here scores generated text.  tools/kld_bench.py does the math on an STPK trace from each arm;
this file produces the traces and the tok/s numbers, and refuses to run when the machine cannot hold a second
engine.

    ./ab_run.py room     --config cfg.json                      # just the guard, for a re-check
    ./ab_run.py speed    --config cfg.json [--model M] [--dry-run]
    ./ab_run.py quality  --config cfg.json [--model M] [--top-k 32] [--max-positions 512]
    ./ab_run.py all      --config cfg.json

The config lives outside the repository (bench/ab/config.example.json is the template): absolute paths, model
names and host details belong to the machine, and this tree carries no lab strings.  Every command is a template
with `{model}`, `{cells}`, `{salt}`, `{port}` substituted, so a run is reproducible from its config plus its salt.

Two rules are enforced by code rather than prose:

  * room first - bench/ab/uma_room.py decides, from live MemAvailable and GTT free, whether a second engine fits
    beside what is already resident.  An integrated AMD part has no VRAM of its own, so a GTT allocation is a host
    RAM allocation and the resident engine would be the thing that pays for it.  A refusal is exit 1, before exec.
  * cleanup - the driver records the PIDs it spawned and stops those, and only those (SIGTERM, then SIGKILL after
    a grace), on every exit path including an exception.  There is no pattern-based kill anywhere in this file: on a box
    running a production engine, killing every process whose command line matches a server's name is an
    outage, and it is also how a benchmark becomes an incident report.  The watchdog adds the second half of the
    same protection: if MemAvailable falls under the resident engine's own floor while an arm is running, the
    driver kills its own children and reports, instead of letting the kernel choose the victim.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import pathlib
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "tools"))
sys.path.insert(0, str(HERE.parents[1] / "tools" / "hip"))
import uma_room                                     # noqa: E402
import kld_bench as K                               # noqa: E402  # pyright: ignore[reportMissingImports]
import poly_hip_family                              # noqa: E402  # pyright: ignore[reportMissingImports]

FLOOR_MIN_MIB = uma_room.FLOOR_MIN_MIB
FLOOR_TOTAL_PCT = uma_room.FLOOR_TOTAL_PCT


# ---------------------------------------------------------------- provenance

def host_family(probe: list[list[str]] | None = None) -> str:
    """This machine's POLY_HIP family, or 'unknown'.  A KLD between two families is not a comparison - `gfx1151`
    rides with `rdna3` for ISA and hipBLASLt tuning, but an iGPU of another family has a different memory system -
    so every run says which family produced it.  Deliberately the family and nothing more identifying than that."""
    try:
        archs = poly_hip_family.host_archs(probe) if probe is not None else poly_hip_family.host_archs()
        fam = poly_hip_family.poly_hip_family(archs) if archs else None
    except (ValueError, OSError):
        fam = None
    return fam or "unknown"


def provenance(allow_tight: bool, family: str) -> dict:
    return {"hip_family": family, "room_override": allow_tight, "watchdog": "armed"}


def open_run_dir(out_dir: pathlib.Path, prov: dict) -> str | None:
    """Stamp the output directory with its family, and refuse to add a run of a different family to it.  The refusal
    is the point: two families' numbers pasted into one directory read like one comparison."""
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = out_dir / "provenance.json"
    if stamp.exists():
        try:
            prev = json.loads(stamp.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return "the provenance.json in this output directory cannot be read"
        if prev.get("hip_family") != prov["hip_family"]:
            return (f"this directory holds runs from family {prev.get('hip_family')!r} and this host is "
                    f"{prov['hip_family']!r} - a KLD across HIP families is not a comparison")
        return None
    stamp.write_text(json.dumps(prov, indent=1) + "\n", encoding="utf-8")
    return None


def note_override(out_dir: pathlib.Path, room_said: str, family: str) -> bool:
    """`--allow-tight-room` is an operator statement, not a silent bypass: what the room check said is written next
    to the numbers it produced, so a run taken on a busy box can never be read as a normal one."""
    try:
        with (out_dir / "ROOM-OVERRIDE").open("a", encoding="utf-8") as f:
            f.write(f"at={time.strftime('%Y-%m-%dT%H:%M:%S%z')} family={family} watchdog=armed "
                    f"room_said={room_said}\n")
        return True
    except OSError:
        return False


# ---------------------------------------------------------------- config

class ConfigError(Exception):
    pass


def load_config(path: pathlib.Path) -> dict:
    cfg = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    for key in ("arms", "models"):
        if key not in cfg:
            raise ConfigError(f"{path}: no '{key}' section")
    for name, arm in cfg["arms"].items():
        if "speed" not in arm and "trace" not in arm:
            raise ConfigError(f"{path}: arm '{name}' defines neither a 'speed' nor a 'trace' command")
        for kind in ("speed", "trace"):
            spec = arm.get(kind)
            if spec is None:
                continue
            if not isinstance(spec, list) or not spec:
                raise ConfigError(f"{path}: arm '{name}' {kind} is not a non-empty command list")
            if isinstance(spec[0], str):        # one command, not a list of them
                arm[kind] = [spec]
            elif not all(isinstance(c, list) and c and all(isinstance(x, str) for x in c) for c in spec):
                raise ConfigError(f"{path}: arm '{name}' {kind} must be a command or a list of commands")
    if not cfg["models"]:
        raise ConfigError(f"{path}: 'models' is empty")
    return cfg


def fill(template: list[str], *, model: dict, cell: str, salt: str, port: int, extra: str = "") -> list[str]:
    subs = {"model": model["gguf"], "name": model["name"], "cells": cell, "salt": salt, "port": str(port),
            "extra": extra, "cfgdir": str(pathlib.Path(model.get("dir", ".")).resolve())}
    out = []
    for part in template:
        for k, v in subs.items():
            part = part.replace("{" + k + "}", v)
        out.append(part)
    return out


# ---------------------------------------------------------------- parsing

PROMPT_RE = re.compile(r"prompt\s+(\d+)\s+tokens\s+([0-9.]+)\s+tok/s")
GEN_RE = re.compile(r"generated\s+(\d+)\s+tokens\s+([0-9.]+)\s+tok/s")


def parse_poly_run(text: str) -> dict:
    """strata-poly's own report, from its stderr: 'prompt 4000 tokens 921.4 tok/s', 'generated 256 tokens ...'.

    A run that produced neither line is not a zero - it is a failed run, and the caller must say so rather than
    average a 0 into a table.
    """
    d = {}
    for rx, key in ((PROMPT_RE, "prompt"), (GEN_RE, "gen")):
        hits = rx.findall(text)
        if hits:
            # the last line wins: a --follow run re-reports each step, and a re-use prints its own final count
            d[f"{key}_tokens"], d[f"{key}_tok_s"] = int(hits[-1][0]), float(hits[-1][1])
    return d


def parse_llama_bench(text: str) -> list[dict]:
    """llama-bench -o json: rows of {model_filename, t/prompt|t/generate (ms/token), test_type, test_duration}."""
    rows = json.loads(text[text.index("["):])
    out = []
    for r in rows:
        row = {"model": r.get("model_filename"), "test": r.get("test_type"), "n": r.get("test_num"),
               "seconds": r.get("test_duration")}
        for src, dst in (("t/prompt", "pp_ms_tok"), ("t/generate", "tg_ms_tok")):
            if r.get(src) is not None:
                row[dst] = float(r[src])
                row["tok_s"] = 1000.0 / float(r[src])
        out.append(row)
    return out


# ---------------------------------------------------------------- the teacher-forced trace

def server_json(url: str, payload: dict, timeout: int = 600) -> dict:
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def wait_healthy(url: str, proc: subprocess.Popen, deadline_s: int = 600) -> None:
    """Poll /health until the server answers, or its own process dies.

    The URL is the bound address the caller was given, not loopback by assumption: a server bound to a LAN address
    is unreachable on 127.0.0.1 and a liveness loop that assumes loopback reads that as a hang and (worse) waits
    out the whole deadline before noticing.
    """
    end = time.time() + deadline_s
    while time.time() < end:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited with {proc.returncode} before becoming healthy")
        try:
            with urllib.request.urlopen(url, timeout=5) as r:
                if r.status == 200:
                    return
        except (urllib.error.URLError, OSError):
            time.sleep(0.5)
    raise RuntimeError(f"server did not become healthy within {deadline_s}s")


def trace_from_server(base: str, seq: list[int], n_vocab: int, top_k: int, start_pos: int,
                      max_positions: int, timeout: int = 600) -> list[K.StpkRecord]:
    """Teacher-forced Top-K distributions from a llama.cpp server, one scored position per request.

    `seq` is the prompt ids followed by the reference continuation.  Request i sends the prefix through seq[i]
    (inclusive) and reads the distribution that had to pick seq[i+1]; the server keeps the KV prefix cached, so a
    walk costs one position of prefill per step rather than a full re-prefill.  Feeding the reference ids instead
    of what each engine sampled is what makes position i mean the same token in both arms.
    """
    steps: list[K.StpkRecord] = []
    n = min(len(seq) - 1 - start_pos, max_positions)
    for i in range(start_pos, start_pos + n):
        got = server_json(base.rstrip("/") + "/completion",
                          {"prompt": seq[: i + 1], "n_probs": top_k, "max_tokens": 1, "temperature": 0.0,
                           "cache_prompt": True, "special": True}, timeout=timeout)
        content = (got.get("probs") or {}).get("content") or []
        comp_probs = got.get("completion_probabilities") or []
        tops = []
        if content:
            for cand in content[:1] + list((content[0].get("top_logprobs") or [])):
                tid = cand.get("id")
                p = cand.get("prob")
                if tid is None or p is None:
                    continue
                pair = (int(tid), float(p))
                if pair not in tops:
                    tops.append(pair)
        elif comp_probs:
            step0 = comp_probs[0]
            cands = [step0] + list(step0.get("probs") or step0.get("top_probs") or step0.get("top_logprobs") or [])
            for cand in cands:
                tid = cand.get("id")
                p = cand.get("prob")
                if p is None and cand.get("logprob") is not None:
                    p = math.exp(float(cand["logprob"]))
                if tid is None or p is None:
                    continue
                pair = (int(tid), float(p))
                if pair not in tops:
                    tops.append(pair)
        if not tops:
            raise RuntimeError(f"position {i}: the server answered with no probabilities; it needs to be started "
                               f"with logprobs enabled (raw keys: {sorted(got)})")
        # record_from_probs (not llama_completion_to_records) because teacher forcing needs the *reference* id as
        # this position's target; that helper takes the sampled token as the target, which is a different question.
        steps.append(K.record_from_probs(i + 1, seq[i], seq[i + 1], tops, n_vocab, top_k))
    return steps


def trace_from_poly_top_probs(cmd: list[str], prompt_path: pathlib.Path, answer_path: pathlib.Path,
                              n_vocab: int, top_k: int, start_pos: int, max_positions: int,
                              timeout: int = 3600) -> list[K.StpkRecord]:
    """The same walk from strata-poly in one process: --tokens *** --follow @answer --top-probs K.

    print_top() (src/poly/main.cpp@print_top) writes the K probabilities of the distribution the sampler just picked
    from -- whatever K `--top-probs` was given, clamped only by n_vocab -- one `top id:p` line per step, to stderr.
    Those lines are the same Top-K view the server arm returns, minus the exact tail mass (no logsumexp is printed),
    which tools/kld_bench.py bounds with its coarse tail term.
    """
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError(f"strata-poly exited {r.returncode}: {r.stderr.strip()[-400:]}")
    targets = [int(t) for t in answer_path.read_text(encoding="utf-8").split()]
    recs = K.top_lines_to_records(r.stderr.splitlines(), targets, n_vocab, top_k, pos0=1)
    return recs[start_pos: start_pos + max_positions]


# ---------------------------------------------------------------- process control

class Children:
    """The PIDs this driver started, and the only PIDs it will ever stop."""

    def __init__(self):
        self.procs: list[subprocess.Popen] = []

    def spawn(self, cmd: list[str], **kw) -> subprocess.Popen:
        p = subprocess.Popen(cmd, **kw)
        self.procs.append(p)
        return p

    def alive(self) -> list[subprocess.Popen]:
        return [p for p in self.procs if p.poll() is None]

    def stop_all(self, grace_s: float = 10.0) -> None:
        for p in self.alive():
            try:
                os.killpg(os.getpgid(p.pid), signal.SIGTERM)     # the whole group: a server's workers are ours too
            except (ProcessLookupError, PermissionError):
                try:
                    p.terminate()
                except ProcessLookupError:
                    pass
        end = time.time() + grace_s
        while self.alive() and time.time() < end:
            time.sleep(0.2)
        for p in self.alive():
            try:
                os.killpg(os.getpgid(p.pid), signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                try:
                    p.kill()
                except ProcessLookupError:
                    pass


def floor_mib(mem_total_mib: int) -> int:
    return max(FLOOR_MIN_MIB, int(mem_total_mib * FLOOR_TOTAL_PCT))


def start_watchdog(kids: Children, out_dir: pathlib.Path, log=print, interval: float = 0.5) -> "Watchdog":
    w = Watchdog(kids, out_dir, log, interval)
    w.start()
    return w


class Watchdog(threading.Thread):
    """Stop this run when *this run* is what pushed MemAvailable under the resident engine's floor.

    The floor is the number the resident engine plans against (src/ik2/ik2_main.cu@floor_8gib: max(8 GiB, 10 % MemTotal));
    going under it means the A/B run has taken memory the running engine counted on.  Two conditions, not one:
    availability under the floor, and a drop of at least `slack_mib` from what this run measured when it started.
    A machine that was already under the floor when we began is not our doing (and check_room() should have
    refused to start here), so killing on the absolute number alone would abort a correct run on a busy box and
    teach people to disable the guard - which is how a guard dies.

    It never stops a process it did not start: the point is to lose the benchmark, not the box.
    """

    def __init__(self, kids: Children, out_dir: pathlib.Path, log=print, interval: float = 0.5):
        super().__init__(daemon=True)
        self.kids, self.out_dir, self.log, self.interval = kids, out_dir, log, interval
        self.stop = threading.Event()
        self.breached_at: int | None = None
        try:
            mi = uma_room.meminfo()                       # /proc/meminfo is KiB throughout
            self.floor = floor_mib(mi["MemTotal"] // 1024)
            self.baseline = mi["MemAvailable"] // 1024
        except (OSError, ValueError):
            self.floor = FLOOR_MIN_MIB
            self.baseline = 1 << 60          # unreadable: never blame this run for a number we cannot see
        self.slack_mib = max(256, int(self.baseline * 0.02))

    def run(self):
        while not self.stop.is_set():
            try:
                avail = uma_room.meminfo()["MemAvailable"] // 1024
            except (OSError, ValueError):
                self.stop.wait(self.interval)
                continue
            if avail < self.floor and (self.baseline - avail) >= self.slack_mib:
                self.breached_at = avail
                # the record goes down FIRST: a reader that sees a dead child must always find why, and a
                # stop_all() that hangs on an unresponsive child must never be the reason the note is missing
                try:
                    (self.out_dir / "WATCHDOG-BREACH").write_text(
                        f"mem_available_mib={avail} floor_mib={self.floor} baseline_mib={self.baseline} "
                        f"slack_mib={self.slack_mib} at={time.time()}\n", encoding="utf-8")
                except OSError:
                    pass
                self.log(f"WATCHDOG: MemAvailable {avail} MiB fell under the resident engine's floor "
                         f"{self.floor} MiB (this run started at {self.baseline} MiB); stopping this run's "
                         f"own children")
                self.kids.stop_all()
                return
            self.stop.wait(self.interval)

    def stop_now(self) -> None:
        self.stop.set()


# ---------------------------------------------------------------- runs

def check_room(model: dict, kv_mib: int, quiet=False) -> tuple[bool, str]:
    try:
        state = uma_room.system_state()
    except (OSError, ValueError, RuntimeError) as e:
        return False, f"cannot read this machine's memory ({e})"
    d = uma_room.decide(state, uma_room.model_mib([model["gguf"]]), kv_mib)
    msg = uma_room.line(d)
    if not quiet:
        print(f"  room[{model['name']}]: {msg}")
    return d["fits"], msg


def run_speed(cfg: dict, only: str | None, out_dir: pathlib.Path, dry: bool, allow_tight: bool = False) -> int:
    rc = 0
    prov = provenance(allow_tight, host_family())
    if not dry:
        conflict = open_run_dir(out_dir, prov)
        if conflict:
            print(f"REFUSES: {conflict}", file=sys.stderr)
            return 2
    for model in cfg["models"]:
        if only and model["name"] != only:
            continue
        print(f"\n=== {model['name']} ===")
        fits, msg = check_room(model, int(model.get("kv_mib", 0)))
        if not fits:
            if not allow_tight:
                print("  refused before exec: no room for a second engine (see bench/ab/README.md)")
                rc = 1
                continue
            if not note_override(out_dir, msg, prov["hip_family"]):
                print("  refused: the override marker could not be written (a run nobody can identify is not "
                      "evidence)")
                rc = 1
                continue
            print(f"  OVERRIDE: the room check refused and the operator overrode it; recorded in "
                  f"{(out_dir / 'ROOM-OVERRIDE').name}, watchdog armed")
        for arm_name, arm in cfg["arms"].items():
            spec = arm.get("speed")
            if not spec:
                print(f"  [{arm_name}] no speed command; skipped")
                continue
            for i, template in enumerate(spec):
                cmd = fill(template, model=model, cell=",".join(cfg.get("cells", [])),
                           salt=cfg.get("salt", ""), port=int(cfg.get("port", 8090)) + i,
                           extra=arm.get("extra", ""))
                tag = f"{model['name']}.{arm_name}.{i}"
                if dry:
                    print("  DRY " + " ".join(cmd))
                    continue
                out_dir.mkdir(parents=True, exist_ok=True)
                kids = Children()
                w = start_watchdog(kids, out_dir)
                t0 = time.time()
                p = None
                try:
                    p = kids.spawn(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                   start_new_session=True)
                    so, se = p.communicate(timeout=int(cfg.get("timeout_s", 7200)))
                except (OSError, subprocess.SubprocessError) as e:
                    print(f"  [{tag}] FAILED to run: {e}")
                    rc = 1
                    continue
                finally:
                    w.stop_now()
                    kids.stop_all()
                assert p is not None
                rec = {"tag": tag, "model": model["name"], "arm": arm_name, "exit": p.returncode,
                       "seconds": round(time.time() - t0, 1), "cmd": cmd, **prov}
                rec.update(parse_poly_run(se))
                (out_dir / f"{tag}.log").write_text(so + "\n[--stderr--]\n" + se, encoding="utf-8")
                if "llama-bench" in " ".join(cmd):
                    try:
                        rec["rows"] = parse_llama_bench(so)
                    except (ValueError, json.JSONDecodeError) as e:
                        rec["bench_parse_error"] = str(e)
                with (out_dir / "speed.jsonl").open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
                print(f"  [{tag}] exit={rec['exit']} "
                      + (f"pp={rec.get('prompt_tok_s')} tg={rec.get('gen_tok_s')} tok/s"
                         if "prompt_tok_s" in rec else f"see {tag}.log"))
                if rec["exit"] != 0:
                    rc = 1
    return rc


def run_quality(cfg: dict, only: str | None, out_dir: pathlib.Path, top_k: int, max_positions: int,
                dry: bool, allow_tight: bool = False) -> int:
    """Produce one STPK per arm per model over the same salted id sequence, then score every arm against the
    reference arm - the engine whose distribution this comparison treats as ground truth (llama.cpp's Vulkan arm by
    default, because it is the reference implementation both quant readers are validated against)."""
    rc = 0
    prov = provenance(allow_tight, host_family())
    if not dry:
        conflict = open_run_dir(out_dir, prov)
        if conflict:
            print(f"REFUSES: {conflict}", file=sys.stderr)
            return 2
    ref_arm = cfg.get("reference_arm") or next(iter(cfg["arms"]))
    out_dir.mkdir(parents=True, exist_ok=True)
    for model in cfg["models"]:
        if only and model["name"] != only:
            continue
        print(f"\n=== {model['name']} (reference arm: {ref_arm}) ===")
        try:
            prompt = [int(t) for t in pathlib.Path(model["ids"]).read_text(encoding="utf-8").split()]
            answer = [int(t) for t in pathlib.Path(model["answer"]).read_text(encoding="utf-8").split()]
        except (OSError, ValueError) as e:
            print(f"  refused: corpus ({e})")
            rc = 1
            continue
        seq = prompt + answer
        start = int(model.get("eval_start_pos", 0))
        if len(seq) - 1 - start < 1:
            print("  refused: nothing to score after eval_start_pos")
            rc = 1
            continue
        fits, msg = check_room(model, int(model.get("kv_mib", 0)))
        if not fits:
            if not allow_tight:
                print("  refused before exec: no room for a second engine")
                rc = 1
                continue
            if not note_override(out_dir, msg, prov["hip_family"]):
                print("  refused: the override marker could not be written (a run nobody can identify is not "
                      "evidence)")
                rc = 1
                continue
            print(f"  OVERRIDE: the room check refused and the operator overrode it; recorded in "
                  f"{(out_dir / 'ROOM-OVERRIDE').name}, watchdog armed")
        traces = {}
        for arm_name, arm in cfg["arms"].items():
            template = arm.get("trace")
            if not template:
                print(f"  [{arm_name}] no trace command; skipped")
                continue
            if isinstance(template[0], list):
                template = template[0]
            port = int(cfg.get("port", 8090))
            cmd = fill(template, model=model, cell="", salt=cfg.get("salt", ""), port=port,
                       extra=arm.get("extra", ""))
            tag = f"{model['name']}.{arm_name}"
            stpk = out_dir / f"{tag}.stpk"
            if dry:
                print("  DRY " + " ".join(cmd))
                continue
            # what was actually run, next to what it produced: the config is out of tree, so this is the only place
            # the substitution and the salt survive into the result
            (out_dir / f"{tag}.cmd").write_text(" ".join(cmd) + "\n", encoding="utf-8")
            kids = Children()
            w = start_watchdog(kids, out_dir)
            try:
                if arm.get("kind") == "server":
                    server = kids.spawn(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                        start_new_session=True)
                    base = f"http://{arm.get('host', '127.0.0.1')}:{port}"
                    wait_healthy(base + "/health", server, deadline_s=int(cfg.get("health_timeout_s", 900)))
                    steps = trace_from_server(base, seq, int(model["n_vocab"]), top_k, start, max_positions)
                else:
                    steps = trace_from_poly_top_probs(cmd, pathlib.Path(model["ids"]),
                                                      pathlib.Path(model["answer"]), int(model["n_vocab"]),
                                                      top_k, start, max_positions)
                if not steps:
                    raise RuntimeError("the arm produced no scored positions")
                K.write_stpk(stpk, steps, top_k=top_k, n_vocab=int(model["n_vocab"]), eval_start_pos=start)
                traces[arm_name] = stpk
                print(f"  [{tag}] {len(steps)} positions -> {stpk.name}")
            except (RuntimeError, OSError, ValueError, subprocess.SubprocessError) as e:
                print(f"  [{tag}] FAILED: {e}")
                rc = 1
            finally:
                w.stop_now()
                kids.stop_all()
        if ref_arm in traces and len(traces) > 1:
            for arm_name, stpk in traces.items():
                if arm_name == ref_arm:
                    continue
                try:
                    scored = K.score_pair(traces[ref_arm], stpk,
                                          buckets=[tuple(b) for b in cfg.get("kld_buckets", K.DEFAULT_BUCKETS)])
                except (RuntimeError, ValueError) as e:
                    print(f"  KLD[{arm_name}] FAILED: {e}")
                    rc = 1
                    continue
                scored["provenance"] = prov
                (out_dir / f"kld-{model['name']}-{arm_name}.json").write_text(
                    json.dumps(scored, indent=1) + "\n", encoding="utf-8")
                o = scored["buckets"]["overall"]
                md = out_dir / f"kld-{model['name']}-{arm_name}-vs-{ref_arm}.md"
                md.write_text(K.format_score_markdown([(f"{arm_name} vs {ref_arm}", scored)],
                                                      list(scored["buckets"])), encoding="utf-8")
                print(f"  KLD[{arm_name} vs {ref_arm}] mean {o['mean_kld']:.6f} max {o['max_kld']:.6f} "
                      f"(pos {o['max_kld_pos']}) over {o['count']} positions; Top-1 {o['top1_agree_pct']:.1f}%; "
                      f"PPL {o['ref_ppl']:.3f} -> {o['ppl']:.3f} ({o['rel_ppl_pct']:+.2f}%) -> {md.name}")
        elif len(traces) < 2:
            print("  a KLD needs both arms; only one trace was produced")
            rc = rc or 1
    return rc


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="A/B strata-poly HIP vs llama.cpp Vulkan: speed and logits-level quality")
    ap.add_argument("what", choices=["room", "speed", "quality", "all"])
    ap.add_argument("--config", required=True, type=pathlib.Path)
    ap.add_argument("--model", help="only this model name")
    ap.add_argument("--out", type=pathlib.Path, default=HERE / "runs" / time.strftime("%Y%m%d-%H%M%S"))
    ap.add_argument("--top-k", type=int, default=32,
                    help="Top-K of both traces; this harness caps it at 32 (trace size), the engine does not")
    ap.add_argument("--max-positions", type=int, default=512)
    ap.add_argument("--dry-run", action="store_true", help="print the commands, run nothing")
    ap.add_argument("--allow-tight-room", action="store_true",
                    help="the operator states the box is being emptied: run even when the room check refuses. The "
                         "refusal text is written to ROOM-OVERRIDE next to the numbers, every record carries "
                         "room_override=true, and the watchdog stays armed.")
    a = ap.parse_args(argv)

    if a.top_k > 32:
        print("REFUSES: --top-k above 32 is this harness's own cap, not the engine's: strata-poly prints whatever "
              "--top-probs N it is given (src/poly/main.cpp@print_top). 32 is the trace-size budget here; ask both arms "
              "for the same K, and raise it in one edit here if a comparison needs more.", file=sys.stderr)
        return 2
    try:
        cfg = load_config(a.config)
    except (OSError, ValueError, ConfigError) as e:
        print(f"REFUSES: bad config {a.config}: {e}", file=sys.stderr)
        return 2

    rc = 0
    if a.what == "room":
        rc = 0
        for model in cfg["models"]:
            if a.model and model["name"] != a.model:
                continue
            fits, msg = check_room(model, int(model.get("kv_mib", 0)))
            print(f"{model['name']}: {msg}"
                  + ("" if fits else "  (override with --allow-tight-room if you are emptying this box)"))
            rc = rc or (0 if fits else 1)
        return rc
    if a.what in ("speed", "all"):
        rc = run_speed(cfg, a.model, a.out, a.dry_run, a.allow_tight_room)
    if a.what in ("quality", "all"):
        rc = run_quality(cfg, a.model, a.out, a.top_k, a.max_positions, a.dry_run, a.allow_tight_room) or 0
    return rc


if __name__ == "__main__":
    sys.exit(main())
