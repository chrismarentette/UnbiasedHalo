#!/usr/bin/env python3
"""Verifier: what the arm-check's argument guard and the arm runner's --engine guard must cost a tree.

    check_no_arg_guard.py <check_head_vocab_arm.py>

<check_head_vocab_arm.py> is the file under test and must sit in a mirrored tree, because that is where it
finds its runner and its stub engines:

    bench/correctness/ik2_head_vocab_arm.py
    bench/correctness/ik2_head_vocab_parity.py
    bench/correctness/head-vocab-arm-check/*.py

Everything is driven from a throwaway git repo: the mirrored files are installed there at mode 0o644 and
committed, so a mode bit or a dirty path is a git-visible defect - the exact class of bug these guards exist
to stop. (A lone mutated file with no siblings is NOT a negative control, it is a fixture failure: that exit
names nothing, so it is reported as SETUP ERROR and is not a catch.)

Of the check:
  C1 no argument, C2 its own path, C3 the runner, C4 a missing engine, C5 two engines
      -> exit 2 plus the usage line. The refusal must happen before the temp dir, the chmod and the exec.
  G1 stub_engine_good.py -> PASS/0 and G2 stub_engine_b1.py -> VERIFIER FAILED/1 with "runner exit 4"
      -> a guard that refused every argument would satisfy C1-C5 while being useless, so the gates the check
         exists for must still work through the same copies. G2 is the harness's own negative control: it
         keeps its teeth only if it still fails for the path-conflict reason.
Of the runner (bench/correctness/ik2_head_vocab_arm.py, which execs --engine):
  R1 --engine = each of its own four harnesses (absolute and one relative form), R2 a missing path,
     R3 a directory -> exit 2, the runner's own usage line and a reason that names the resolved path.
     The refusal must precede the memory guard and any fork, proven by what the runner must NOT do: print
     "guard: room=", print "engine pid", or create its --out directory. R4 repeats the harness shape without
     --simulate-scenario, so the spawn-chain case is refused on the real launch path too.
AFTER EVERY INVOCATION - all refusals AND both gate runs - `git status --porcelain` must be empty and every
installed file must still be 0o644: `os.chmod(caller's stub, 0o755)` on the success path dirties a tracked
file (a mode diff git records) even when the argument guard is intact, which is why the gate runs are inside
this assertion and not only the refusals.

Negative controls (make_mutant.py): M-a strips the check's argument guard back out, M-b keeps that guard and
restores the in-place chmod, M-c deletes the runner's --engine refusal. Each is a whole mirrored tree.
"""
from __future__ import annotations

import contextlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

CHECK_USAGE = "check_head_vocab_arm.py <stub-engine>"
RUNNER_USAGE = "usage: ik2_head_vocab_arm.py"
GUARD_LINE = "guard: room="
SPAWN_LINE = "engine pid"
TIMEOUT_S = 90
# The runner's documented "--simulate-scenario ... launch nothing" contract: a refusal case can then prove
# the guard was not reached without any chance of a mutant spawning a real engine.
SIMULATE = json.dumps({"mem_total_kib": 33_554_432, "mem_available_kib": 31_457_280, "hip_free_gib": 24.0})
GIT_ENV = {
    "GIT_CONFIG_GLOBAL": os.devnull,
    "GIT_CONFIG_SYSTEM": os.devnull,
    "GIT_AUTHOR_NAME": "hv-guard", "GIT_AUTHOR_EMAIL": "hv@invalid",
    "GIT_COMMITTER_NAME": "hv-guard", "GIT_COMMITTER_EMAIL": "hv@invalid",
    "HOME": os.devnull, "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
}


def sh(cwd: Path, *argv: str) -> subprocess.CompletedProcess:
    env = {**os.environ, **GIT_ENV} if argv[0] == "git" else None
    return subprocess.run(argv, cwd=str(cwd), capture_output=True, text=True, timeout=120, env=env)


def mode(p: Path) -> int:
    return p.stat().st_mode & 0o777


def run(cwd: Path, argv: list[str], timeout: int = TIMEOUT_S) -> tuple[int, str]:
    """Run argv in its own process group: a mutant that spawns instead of refusing must not outlive this."""
    proc = subprocess.Popen(argv, cwd=str(cwd), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, start_new_session=True)
    try:
        out, err = proc.communicate(timeout=timeout)
        return proc.returncode, out + err
    except subprocess.TimeoutExpired:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        out, err = proc.communicate()
        return -9, out + err + f"\nTIMED OUT after {timeout}s (killed with its process group)"


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: check_no_arg_guard.py <check_head_vocab_arm.py>")
        return 2
    src = Path(sys.argv[-1]).resolve()
    if not src.is_file():
        print(f"SETUP ERROR: no such check under test: {src}")
        return 1
    corr, chk_dir = src.parent.parent, src.parent
    inputs = {
        "bench/correctness/ik2_head_vocab_arm.py": corr / "ik2_head_vocab_arm.py",
        "bench/correctness/ik2_head_vocab_parity.py": corr / "ik2_head_vocab_parity.py",
        "head-vocab-arm-check/stub_engine_good.py": chk_dir / "stub_engine_good.py",
        "head-vocab-arm-check/stub_engine_b1.py": chk_dir / "stub_engine_b1.py",
        "head-vocab-arm-check/check_no_arg_guard.py": chk_dir / "check_no_arg_guard.py",
    }
    absent = [f"{rel} (looked in {p})" for rel, p in inputs.items() if not p.is_file()]
    if absent:
        print("SETUP ERROR: the target is not a mirrored bench/correctness tree; missing "
              + ", ".join(absent))
        return 1

    fails: list[str] = []
    with tempfile.TemporaryDirectory(prefix="hv-guard-") as tmp:
        root = Path(tmp)
        repo = root / "repo"
        mirror = repo / "bench" / "correctness"
        (mirror / "head-vocab-arm-check").mkdir(parents=True)
        installed: list[Path] = []

        def install(dst: Path, body: Path) -> None:
            shutil.copyfile(body, dst)
            os.chmod(dst, 0o644)          # the tree this verifier claims to protect is 644, all of it
            installed.append(dst)

        for body in sorted(chk_dir.glob("*.py")):
            install(mirror / "head-vocab-arm-check" / body.name, body)
        install(mirror / "ik2_head_vocab_arm.py", corr / "ik2_head_vocab_arm.py")
        install(mirror / "ik2_head_vocab_parity.py", corr / "ik2_head_vocab_parity.py")
        chk = mirror / "head-vocab-arm-check" / "check_head_vocab_arm.py"
        runc = mirror / "ik2_head_vocab_arm.py"
        parity = mirror / "ik2_head_vocab_parity.py"
        verifier = mirror / "head-vocab-arm-check" / "check_no_arg_guard.py"
        good = mirror / "head-vocab-arm-check" / "stub_engine_good.py"
        b1 = mirror / "head-vocab-arm-check" / "stub_engine_b1.py"

        for git in (["init", "-q", "."], ["add", "-A"],
                    ["commit", "-q", "-m", "mirrored harness tree, every file 644"]):
            c = sh(repo, "git", *git)
            if c.returncode != 0:
                print(f"SETUP ERROR: git {git[0]} failed: {(c.stderr or c.stdout).strip()[:300]}")
                return 1
        if sh(repo, "git", "status", "--porcelain").stdout.strip() != "":
            print("SETUP ERROR: the fixture repo did not commit clean")
            return 1

        ids = root / "ids"
        ids.mkdir()
        for name in ("p0", "p1", "p2", "p3", "p4", "cjk"):
            (ids / f"{name}.txt").write_text("1 2 3 4 5\n")
        subset = root / "sub.bin"
        subset.write_bytes(b"".join(int(i).to_bytes(4, "little") for i in (7, 9, 11, 4242)))
        case_no = [0]

        def untouched(label: str) -> None:
            """The invariant: one invocation of a harness costs the verified tree nothing."""
            dirty = sh(repo, "git", "status", "--porcelain").stdout.strip()
            if dirty != "":
                fails.append(f"{label}: the tree changed ({dirty!r})")
            for f in installed:
                if mode(f) != 0o644:
                    fails.append(f"{label}: {f.relative_to(repo)} is mode {oct(mode(f))}, must stay 0o644")

        def report(label: str, mark: int) -> None:
            if len(fails) == mark:
                print(f"ok   {label}")

        # ---- C1..C5: the check's argument refusals (invoked by relative name, from its own dir).
        for label, argv in (("C1 the check with no argument", []),
                            ("C2 the check handed its own path", [chk]),
                            ("C3 the check handed the runner", [runc]),
                            ("C4 the check handed a missing engine", [root / "no-such-engine"]),
                            ("C5 the check handed two engines", [good, b1])):
            mark = len(fails)
            rc, out = run(repo, [sys.executable, str(chk.relative_to(repo)),
                                 *[str(x) for x in argv]])
            if rc != 2:
                fails.append(f"{label}: exit {rc}, expected 2 (refuse before the temp dir, chmod and exec)")
            if CHECK_USAGE not in out:
                fails.append(f"{label}: the usage line {CHECK_USAGE!r} is not in the output")
            untouched(label)
            report(label, mark)

        # ---- G1/G2: the gates the check exists for, through the same copies. Then the same tree/mode
        # assertion: a gate run may chmod only the COPY it made in its own temp dir.
        for label, stub, want_rc, words in (
                ("G1 stub_engine_good gate", good, 0, ("PASS",)),
                ("G2 stub_engine_b1 gate (this harness's own negative control)", b1, 1,
                 ("VERIFIER FAILED", "runner exit 4"))):
            mark = len(fails)
            rc, out = run(repo, [sys.executable, str(chk.relative_to(repo)), str(stub)])
            if rc != want_rc:
                fails.append(f"{label}: exit {rc}, expected {want_rc}")
            for w in words:
                if w not in out:
                    fails.append(f"{label}: {w!r} not printed")
            untouched(label)
            report(label, mark)

        # ---- R1..R4: the runner's own --engine refusal, before the memory guard and before any fork.
        def arm_case(label: str, engine: Path, reason: str, simulate: bool = True) -> None:
            mark = len(fails)
            case_no[0] += 1
            out_dir = root / f"arm-{case_no[0]}"
            argv = [sys.executable, str(runc), "STUB", "--engine", str(engine),
                    "--model", str(root / "model.gguf"), "--draft", str(root / "mtp.safetensors"),
                    "--ids", str(ids), "--out", str(out_dir), "--subset", str(subset),
                    "--head-vocab", str(subset), "--head-vocab-fallback",
                    "--model-gib", "16.4", "--max-context", "32768",
                    "--watchdog-mib", "0", "--force"]
            if simulate:
                argv += ["--simulate-scenario", SIMULATE]
            rc, out = run(repo, argv)
            if rc != 2:
                fails.append(f"{label}: exit {rc}, expected 2 (refuse before the memory guard and any fork)")
            if RUNNER_USAGE not in out:
                fails.append(f"{label}: the runner's own usage line is not in the output")
            if reason not in out:
                fails.append(f"{label}: the refusal does not name {reason!r}")
            if GUARD_LINE in out:
                fails.append(f"{label}: {GUARD_LINE!r} was printed - the memory guard ran, so the --engine "
                             f"refusal did not precede it")
            if SPAWN_LINE in out:
                fails.append(f"{label}: {SPAWN_LINE!r} was printed - the runner forked instead of refusing")
            if out_dir.exists():
                fails.append(f"{label}: the runner created its --out directory ({out_dir.name}) - a refusal "
                             f"allocates nothing")
            if "TIMED OUT" in out:
                fails.append(f"{label}: the runner was still running after {TIMEOUT_S}s - it spawned a child "
                             f"instead of refusing")
            untouched(label)
            report(label, mark)

        harness = " is a harness of this runner"
        arm_case("R1a the runner handed its own check", chk, f"{chk}{harness}")
        arm_case("R1b the runner handed itself", runc, f"{runc}{harness}")
        arm_case("R1c the runner handed the parity harness", parity, f"{parity}{harness}")
        arm_case("R1d the runner handed this guard verifier", verifier, f"{verifier}{harness}")
        arm_case("R1e the runner handed its check by relative path",
                 Path(str(chk.relative_to(repo))), f"{chk}{harness}")
        missing = root / "no-such-engine"
        arm_case("R2 the runner handed a path that does not exist", missing,
                 f"{missing.resolve()} does not exist")
        arm_case("R3 the runner handed a directory", mirror / "head-vocab-arm-check",
                 f"{(mirror / 'head-vocab-arm-check').resolve()} is not a regular file")
        arm_case("R4 the runner handed its own check on the real launch path", chk,
                 f"{chk}{harness}", simulate=False)

    for f in fails:
        print("FAIL:", f)
    print("PASS" if not fails else "GUARD VERIFIER FAILED")
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
