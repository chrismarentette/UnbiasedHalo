#!/usr/bin/env python3
"""Falsifiable check for the Linux O_DIRECT arena loader's page-cache promise (halo-opt-6 Rank 5, id:7a67a0).

Invariant: a COLD load through `load_experts_direct` must load the pack at real disk speed while leaving the
host page cache essentially flat (a 2 GiB cold load grows `Cached:` by < 64 MiB), because the whole point of
the transport is not evicting the house from RAM (audit: 43.2 s buffered vs gufo's 22.0 s unbuffered on the
same NVMe).

Target  = the halo-opt6c worktree root (last argv): builds nothing, runs `<root>/build-hip-base/
          hip_expert_direct_load --perf <scratch> [MiB]` in its default (direct) mode.
Neg run = STRATA_ODIRECT_NEG=buffered makes the SAME binary take `load_experts_ranges`: the same cold bytes
          through the page cache. If that arm does NOT blow the budget (and print the FAIL naming the
          invariant), the probe measures nothing and this script fails closed.

Run through the falsifiable-verification jig:
  target      = worktree root                      -> exit 0
  neg-control = wrapper setting STRATA_ODIRECT_NEG=buffered -> exit 1 naming the invariant
"""
import os
import re
import subprocess
import sys
import tempfile

BUDGET_KB = 64 * 1024   # 64 MiB of page-cache growth tolerated on a 2 GiB direct cold load

def setup(msg: str) -> None:
    print("SETUP ERROR: " + msg)
    sys.exit(3)

def run_perf(binary: str, scratch: str, mib: str):
    r = subprocess.run([binary, "--perf", scratch, mib], capture_output=True, text=True, timeout=1200)
    if r.returncode != 0:
        setup("perf run exited " + str(r.returncode) + ": " + (r.stderr or r.stdout)[-300:])
    m = re.search(r"PERF mode=(\w+) bytes=(\d+) seconds=([\d.]+) gib_per_second=([\d.]+) pack_cached_kb=(-?\d+)",
                  r.stdout)
    if not m:
        setup("no PERF line in output: " + r.stdout[-300:])
    return m.group(1), int(m.group(2)), float(m.group(3)), float(m.group(4)), int(m.group(5))

def main() -> int:
    root = os.path.abspath(sys.argv[-1])
    binary = os.path.join(root, "build-hip-base", "hip_expert_direct_load")
    if not os.path.isfile(binary):
        setup("missing " + binary + " (build the hip_expert_direct_load target first)")
    mib = os.environ.get("ODPC_MIB", "2048")
    scratch = tempfile.mkdtemp(prefix="odpc.", dir=os.path.expanduser("~/scratch"))
    try:
        mode, total, secs, gib, pack_kb = run_perf(binary, scratch, mib)
        print("direct:   %s B in %.3f s (%.2f GiB/s), pack left in the page cache: %d kB" % (total, secs, gib, pack_kb))
        if mode != "direct":
            print("FAIL: the cold load ran through the %s transport instead of load_experts_direct - a load "
                  "that goes through the page cache is exactly what this guard exists to refuse" % mode)
            return 1
        ok = pack_kb < BUDGET_KB
        if not ok:
            print("FAIL: cold load through load_experts_direct left %d kB of the pack in the page cache "
                  "(budget %d kB) - the O_DIRECT/DONTNEED transport is not keeping bytes out of the cache"
                  % (pack_kb, BUDGET_KB))
        # the same bytes through the buffered transport must leave them cached (probe teeth)
        os.environ["STRATA_ODIRECT_NEG"] = "buffered"
        try:
            mode2, _, secs2, gib2, pack_kb2 = run_perf(binary, scratch, mib)
        finally:
            os.environ.pop("STRATA_ODIRECT_NEG", None)
        print("buffered: %s B in %.3f s (%.2f GiB/s), pack left in the page cache: %d kB" % (total, secs2, gib2, pack_kb2))
        if mode2 != "buffered":
            setup("negative arm reported mode " + mode2)
        if pack_kb2 < total // 2 // 1024:   # the buffered control must leave at least half the pack cached
            print("SETUP ERROR: the buffered control left only %d kB of the pack cached - the probe cannot "
                  "see pollution on this host and would pass vacuously" % pack_kb2)
            return 3
        if not ok:
            return 1
        print("ok: direct cold load leaves the pack out of the page cache (%d kB < %d) where the buffered "
              "transport leaves %d kB of it" % (pack_kb, BUDGET_KB, pack_kb2))
        return 0
    finally:
        subprocess.run(["rm", "-rf", scratch])

if __name__ == "__main__":
    sys.exit(main())
