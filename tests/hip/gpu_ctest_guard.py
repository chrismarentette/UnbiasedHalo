#!/usr/bin/env python3
"""GPU-ctest contention guard (id:0b19bc, UnbiasedHalo).

Refuses to run a GPU-suite ctest while a local engine is resident: the Dec-18 `ctest -j4` beside the
loaded :8086 brain is the proven hipBLASLt 719 / KFD-eviction contention trigger (e7b036 root-cause,
FINDINGS id:9fdf88 sec.7 item 4).  CMakeLists.txt wires every test of the `_strata_hip_tests` list
behind this guard; CPU-only tests are untouched and keep running.

Usage:
  gpu_ctest_guard.py -- <command> [args...]   # wrap: check, then exec the test unchanged
  gpu_ctest_guard.py --check                  # decide without running: 0 clear, 77 contention

A refusal is a loud SKIP-77 (never a silent pass) and the check fails CLOSED: a probe that cannot run
counts as contention.  First refusal wins.  Checks:
  1. a process named strata | strata-q4 | strata-ik2 | strata-poly | unbiased-strata is running;
  2. a /sys/class/kfd/kfd/proc/<pid> entry whose process is such an engine (or cannot be named -
     fail closed); a running GPU ctest is itself a KFD context, so only engine-named entries refuse;
  3. the /v1/models probe answers with a loaded model.  The default is http://127.0.0.1:8086/v1/models
     and STRATA_SERVER_URL overrides it - the guard never hardcodes a host address (card rule).  A
     refused connection means no server; a timeout or an unparsable answer fails closed.  Note: a
     server bound only to a non-loopback interface is invisible to the default URL (refused leg);
     checks 1 and 2 still see that engine, and a deploy may set STRATA_SERVER_URL to the bound
     address to arm this leg there as well.

Escape hatch for a supervised window: STRATA_ALLOW_GPU_CTEST_WITH_SERVER=1.  A wrapped test whose
ctest SKIP_RETURN_CODE is taken by its own skip path re-points the refusal with
STRATA_CTGUARD_SKIP_CODE (default 77).
The check roots are overridable for the card's negative-control receipts:
STRATA_CTGUARD_PROC_ROOT, STRATA_CTGUARD_KFD_ROOT (point them at a fake tree and the same code
paths decide; STRATA_SERVER_URL already redirects the HTTP leg).
"""
import json
import os
import sys
import urllib.error
import urllib.request

ENGINE_NAMES = {"strata", "strata-q4", "strata-ik2", "strata-poly", "unbiased-strata"}
DEFAULT_URL = "http://127.0.0.1:8086/v1/models"


def engine_processes(proc_root):
    """Running engine binaries, by comm name (exact match; a test harness never collides)."""
    found = []
    try:
        pids = os.listdir(proc_root)
    except OSError:
        # cannot read /proc at all: fail closed by reporting an unknown engine (id:0b19bc: no silent pass)
        return ["<cannot read %s>" % proc_root]
    for pid in pids:
        if not pid.isdigit():
            continue
        try:
            with open(os.path.join(proc_root, pid, "comm"), "r") as f:
                name = f.read().strip()
        except OSError:
            continue   # a process that vanished mid-scan
        if name in ENGINE_NAMES:
            found.append("%s(%s)" % (name, pid))
    return found


def kfd_active(kfd_root, proc_root):
    """Engine-named pids with a live KFD (GPU compute) context.  Missing root = no KFD on this host.
    A GPU ctest IS a KFD context while it runs, so the entry only counts when the process behind it
    is an engine (its comm reads strata|...); a comm we cannot read fails closed, and a non-engine
    (the sibling ctest itself, under -jN) does not refuse its own run."""
    found = []
    try:
        pids = [d for d in os.listdir(kfd_root) if d.isdigit()]
    except OSError:
        return []
    for pid in pids:
        try:
            with open(os.path.join(proc_root, pid, "comm"), "r") as f:
                name = f.read().strip()
        except OSError:
            found.append("%s(comm unreadable)" % pid)   # a KFD context we cannot name: fail closed
            continue
        if name in ENGINE_NAMES:
            found.append("%s(%s)" % (name, pid))
    return found


def server_resident(url):
    """(resident, why_not) for the /v1/models probe.  Refused connection: no server.  Timeout,
    HTTP error, or unparsable body: fail closed (a wedged server is exactly the box not to load)."""
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=2.0) as resp:
            body = json.loads(resp.read().decode("utf-8", "replace"))
    except urllib.error.HTTPError as e:
        return True, "the /v1/models probe answered HTTP %d (server up, state unknown)" % e.code
    except urllib.error.URLError as e:
        reason = getattr(e, "reason", e)
        if isinstance(reason, ConnectionRefusedError):
            return False, ""
        return True, "the /v1/models probe could not complete (%s): failing closed" % reason
    except (TimeoutError, OSError) as e:
        return True, "the /v1/models probe timed out or failed (%s): failing closed" % e
    except (ValueError, TypeError):
        return True, "the /v1/models probe answered unparsable JSON: failing closed"
    except Exception as e:   # a broken transport (IncompleteRead, protocol error) is exactly the
        return True, "the /v1/models probe failed (%s: %s): failing closed" % (type(e).__name__, e)
        # server state a GPU-suite run must not trust - fail closed, never crash the ctest
    models = body.get("data") if isinstance(body, dict) else None
    if isinstance(models, list) and models:
        return True, "the server has a resident model: %s" % ", ".join(
            str(m.get("id", m)) if isinstance(m, dict) else str(m) for m in models[:3])
    return False, ""


def decide():
    """The reasons to refuse, empty when the GPU suite may run."""
    if os.environ.get("STRATA_ALLOW_GPU_CTEST_WITH_SERVER") == "1":
        return []
    reasons = []
    engines = engine_processes(os.environ.get("STRATA_CTGUARD_PROC_ROOT", "/proc"))
    if engines:
        reasons.append("engine process(es) running: %s" % ", ".join(engines))
    kfd = kfd_active(os.environ.get("STRATA_CTGUARD_KFD_ROOT", "/sys/class/kfd/kfd/proc"),
                     os.environ.get("STRATA_CTGUARD_PROC_ROOT", "/proc"))
    if kfd:
        reasons.append("KFD context held by an engine: %s" % ", ".join(kfd))
    resident, why = server_resident(os.environ.get("STRATA_SERVER_URL", DEFAULT_URL))
    if resident:
        reasons.append(why)
    return reasons


def main(argv):
    check_only = argv[:1] == ["--check"]
    if check_only:
        argv = argv[1:]
    if argv[:1] == ["--"]:
        argv = argv[1:]
    if not check_only and not argv:
        sys.stderr.write(__doc__)
        return 2
    reasons = decide()
    if reasons:
        for r in reasons:
            sys.stderr.write("GPU-CTEST GUARD: REFUSING - %s\n" % r)
        sys.stderr.write(
            "GPU-CTEST GUARD: a resident engine beside the GPU ctest suite is the proven 719/KFD "
            "contention trigger (e7b036, id:0b19bc): stop the engine (or unload the brain), or run in "
            "a supervised window with STRATA_ALLOW_GPU_CTEST_WITH_SERVER=1\n")
        # ctest SKIP_RETURN_CODE is a single value: a test that already skips with its own code
        # (e.g. iq_parity with 3) points the refusal at that code via STRATA_CTGUARD_SKIP_CODE.
        return int(os.environ.get("STRATA_CTGUARD_SKIP_CODE") or 77)
    if check_only:
        print("GPU-CTEST GUARD: clear - no resident engine, no live KFD context, no loaded model")
        return 0
    os.execvp(argv[0], argv)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
