#!/usr/bin/env python3
"""Room: whether a second engine can be loaded on this machine without touching the one already running.

An integrated AMD part (gfx1151 and friends) has no separate VRAM: a GTT page IS host RAM, so "the GPU has room"
is not a constraint and a free-RAM round number is not a guard either.  This computes the inequality the engines
themselves use, and refuses when it does not hold.  bench/ab/ab_run.py calls it at exec time, before exec.

The numbers are taken from the code that will actually load the model, not invented here:

  strata-poly        src/poly/engine.cpp@kbeside_def  kBeside   = 1.5 GiB of scratch, staging and reserve beside the
                       experts, summed over the cards, plus the output head on the last one (applied at `@kbeside_use`);
                     src/poly/engine.cpp@ram_tight ram_tight = model file + 4 GiB > MemAvailable, and a tight machine
                       gets the larger device reserve (default_reserve_mib `@default_reserve_mib`: 512..1024 MiB instead of
                       256..768).
  the APU floor      src/ik2/ik2_main.cu@floor_8gib room = min(GTT free, MemAvailable - max(8 GiB, 10 % MemTotal)):
                       what the resident Inkling engine holds back for the system.  The A/B arms are held to the
                       same floor, because the point of the guard is that the resident engine never notices.

`--model` may be repeated: the model file is only part of the ask, so `--kv-mib` and `--extra-mib` carry the KV
cache and whatever else the caller knows it will need.

    ./uma_room.py --live --model /path/to/a.gguf [--model mtp.gguf] [--kv-mib 4096] [--json out.json]
    ./uma_room.py --snapshot snapshot.json --model ...      # a recorded /proc/meminfo + GTT, for tests and CI
    ./uma_room.py --live --model ... --print-only           # the numbers, always exit 0

Exit code 0 means FITS, 1 means REFUSES (with the room/need line on stderr), 2 means the snapshot or the model
could not be read - which is a refusal too, and says so.  A guard whose inputs cannot be parsed is worse than no
guard: `gtt_free_mib` that silently defaults to "infinite" would drop the GTT clamp, so an unparsable ROCm answer
is an error here, never a large number.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import subprocess
import sys

GIB = 1 << 30
MiB = 1 << 20

# src/poly/engine.cpp@kbeside_def - the scratch, staging buffer and reserve a strata-poly run keeps beside the experts.
KBESIDE_MIB = 1536
# src/poly/engine.cpp@ram_tight - the headroom over the file size that makes a machine "RAM tight" for this model.
RAM_TIGHT_MARGIN_MIB = 4096
# src/poly/engine.cpp@default_reserve_mib - default_reserve_mib(): 256..768 MiB normally, 512..1024 when RAM is tight.
RESERVE_NORMAL = (256, 768)
RESERVE_TIGHT = (512, 1024)
# src/ik2/ik2_main.cu@floor_8gib - what the resident engine leaves the system: max(8 GiB, 10 % MemTotal).
FLOOR_MIN_MIB = 8 * 1024
FLOOR_TOTAL_PCT = 0.10


def meminfo() -> dict[str, int]:
    """/proc/meminfo in KiB."""
    out = {}
    for line in pathlib.Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
        m = re.match(r"^(\w+):\s+(\d+)\s+kB", line)
        if m:
            out[m.group(1)] = int(m.group(2))
    if "MemAvailable" not in out or "MemTotal" not in out:
        raise ValueError("/proc/meminfo has no MemAvailable/MemTotal")
    return out


def gtt_free_mib(rocm_smi: str = "rocm-smi") -> int:
    """Free GTT (the aperture an integrated AMD part maps its model weights into) in MiB.

    `rocm-smi --showmeminfo gtt` prints BOTH `GTT Total Memory (B):` and `GTT Total Used Memory (B):`, so the
    regex needs the optional " Used "; a pattern that matches the first line for both would report 0 used and
    infinite free.  Anything unparseable raises: see the module docstring.
    """
    r = subprocess.run([rocm_smi, "--showmeminfo", "gtt"], capture_output=True, text=True, timeout=60)
    if r.returncode != 0:
        raise RuntimeError(f"{rocm_smi} --showmeminfo gtt exited {r.returncode}: {r.stderr.strip()[:200]}")
    total = re.search(r"GTT Total Memory \(B\):\s*(\d+)", r.stdout)
    used = re.search(r"GTT Total Used Memory \(B\):\s*(\d+)", r.stdout)
    if not total or not used:
        raise RuntimeError(f"cannot read GTT total/used out of {rocm_smi} output:\n{r.stdout[:400]}")
    free = int(total.group(1)) - int(used.group(1))
    if free < 0:
        raise RuntimeError(f"{rocm_smi} reports more GTT used than total")
    return free // MiB


def system_state(snapshot: dict | None = None) -> dict:
    """MemAvailable / MemTotal / GTT free in MiB, live or from a recorded snapshot."""
    if snapshot is not None:
        need = ("mem_available_mib", "mem_total_mib", "gtt_free_mib")
        missing = [k for k in need if k not in snapshot]
        if missing:
            raise ValueError(f"snapshot is missing {', '.join(missing)}")
        return {k: int(snapshot[k]) for k in need}
    mi = meminfo()
    return {"mem_available_mib": mi["MemAvailable"] // 1024,
            "mem_total_mib": mi["MemTotal"] // 1024,
            "gtt_free_mib": gtt_free_mib()}


def model_mib(paths) -> int:
    total = 0
    for p in paths:
        f = pathlib.Path(p)
        if not f.is_file():
            raise FileNotFoundError(f"no such model file: {f}")
        total += f.stat().st_size
    return total // MiB


def need_mib(model: int, kv: int, extra: int, reserve: int) -> int:
    """What the arm asks the machine for: file + KV + its own scratch/reserve + anything the caller adds."""
    return model + kv + extra + KBESIDE_MIB + reserve


def room_mib(state: dict) -> tuple[int, int]:
    """(room, floor): the resident engine's own floor, then min(GTT free, MemAvailable - floor)."""
    floor = max(FLOOR_MIN_MIB, int(state["mem_total_mib"] * FLOOR_TOTAL_PCT))
    return min(state["gtt_free_mib"], state["mem_available_mib"] - floor), floor


def decide(state: dict, model: int, kv_mib: int = 0, extra_mib: int = 0) -> dict:
    room, floor = room_mib(state)
    tight = model + RAM_TIGHT_MARGIN_MIB > state["mem_available_mib"]
    lo, hi = RESERVE_TIGHT if tight else RESERVE_NORMAL
    reserve = min(hi, max(lo, 256))          # the engine's own clamp, at its floor when nothing was asked for
    ask = need_mib(model, kv_mib, extra_mib, reserve)
    return {"fits": ask <= room, "room_mib": room, "need_mib": ask, "floor_mib": floor,
            "ram_tight": tight, "reserve_mib": reserve, "kbeside_mib": KBESIDE_MIB,
            "model_mib": model, "kv_mib": kv_mib, "extra_mib": extra_mib,
            "mem_available_mib": state["mem_available_mib"], "mem_total_mib": state["mem_total_mib"],
            "gtt_free_mib": state["gtt_free_mib"]}


def line(d: dict) -> str:
    extra = f" + extra {d['extra_mib']}" if d["extra_mib"] else ""
    return (f"{'FITS' if d['fits'] else 'REFUSES'}: needs {d['need_mib']} MiB "
            f"(model {d['model_mib']} + KV {d['kv_mib']} + beside {d['kbeside_mib']} + reserve {d['reserve_mib']}"
            f"{extra}), "
            f"room {d['room_mib']} MiB (GTT free {d['gtt_free_mib']}, MemAvailable {d['mem_available_mib']} "
            f"minus a {d['floor_mib']} MiB floor){'; RAM-tight' if d['ram_tight'] else ''}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--live", action="store_true", help="read /proc/meminfo and rocm-smi now")
    src.add_argument("--snapshot", help="a JSON {mem_available_mib, mem_total_mib, gtt_free_mib} recorded earlier")
    ap.add_argument("--model", action="append", default=[], help="a GGUF the arm will load (repeatable)")
    ap.add_argument("--model-mib", type=int, default=0, help="the file size instead of stat()-ing it")
    ap.add_argument("--kv-mib", type=int, default=0)
    ap.add_argument("--extra-mib", type=int, default=0)
    ap.add_argument("--json", help="also write the numbers as JSON here")
    ap.add_argument("--print-only", action="store_true", help="always exit 0; print the line anyway")
    a = ap.parse_args(argv)

    try:
        state = system_state(json.loads(pathlib.Path(a.snapshot).read_text(encoding="utf-8")) if a.snapshot else None)
        model = a.model_mib or model_mib(a.model)
        if model <= 0:
            raise ValueError("nothing to size: pass --model (one or more GGUFs) or --model-mib")
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as e:
        print(f"REFUSES: cannot tell whether it fits ({e})", file=sys.stderr)
        return 2

    d = decide(state, model, a.kv_mib, a.extra_mib)
    print(line(d))
    if a.json == "-":
        print(json.dumps(d, indent=1))
    elif a.json:
        pathlib.Path(a.json).write_text(json.dumps(d, indent=1) + "\n", encoding="utf-8")
    if not d["fits"]:
        print(line(d), file=sys.stderr)
    return 0 if (d["fits"] or a.print_only) else 1


if __name__ == "__main__":
    sys.exit(main())
