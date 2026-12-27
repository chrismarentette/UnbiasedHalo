#!/usr/bin/env python3
"""Negative controls for tools/check_switches.py: each planted defect must FAIL the gate, the clean tree must PASS.

    check_switches_negctl.py <repo-root>
"""
import pathlib, shutil, subprocess, sys, tempfile

root = pathlib.Path(sys.argv[1]).resolve()
CHK = root / "tools/check_switches.py"


def run(tree, *extra, env=None):
    r = subprocess.run([sys.executable, str(CHK), str(tree), *extra], capture_output=True, text=True, env=env)
    return r.returncode, r.stdout.strip()


def mk(tmp):
    t = pathlib.Path(tmp)
    (t / "include/strata/core").mkdir(parents=True)
    (t / "src").mkdir()
    (t / "frontend").mkdir()
    (t / "tools").mkdir()
    (t / "CMakeLists.txt").write_text("")
    (t / "src/a.cpp").write_text('const char* a = std::getenv("STRATA_A"); bool b = env_on("STRATA_B");\n')
    (t / "include/strata/core/switches.h").write_text('#define L(X) \\\n    X("STRATA_A") \\\n    X("STRATA_B") \\\n    /* end */\n')
    (t / "tools/switches_ceiling.txt").write_text("ceiling = 2\ntarget = 1\n")
    subprocess.run(["git", "init", "-q", str(t)], check=True)
    subprocess.run(["git", "-C", str(t), "-c", "user.name=n", "-c", "user.email=n@n", "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(t), "-c", "user.name=n", "-c", "user.email=n@n", "commit", "-qm", "base"], check=True)
    return t


bad = 0


def expect(label, got, want_rc):
    global bad
    ok = got[0] == want_rc
    print(f"{'ok  ' if ok else 'BAD '} {label}: exit {got[0]} (want {want_rc}) {got[1].splitlines()[0][:110] if got[1] else ''}")
    bad += not ok


with tempfile.TemporaryDirectory() as tmp:
    t = mk(tmp)
    expect("clean tree passes", run(t), 0)
    with (t / "src/a.cpp").open("a") as f:
        f.write('const char* z = getenv("STRATA_PLANTED_UNREGISTERED");\n')
    expect("planted unregistered getenv fails", run(t), 1)
    (t / "src/a.cpp").write_text('const char* a = std::getenv("STRATA_A");\n')
    expect("registered-but-unread (dead) row fails", run(t), 1)
    (t / "src/a.cpp").write_text('const char* a = std::getenv("STRATA_A"); bool b = env_on("STRATA_B");\n')
    (t / "tools/switches_ceiling.txt").write_text("ceiling = 1\n")
    expect("registry above ceiling fails", run(t), 1)
    (t / "tools/switches_ceiling.txt").write_text("ceiling = 3\n")
    expect("ceiling raised above base ref fails", run(t), 1)
    subprocess.run(["git", "-C", str(t), "-c", "user.name=n", "-c", "user.email=n@n", "commit", "-qam", "raise"], check=True)
    expect("COMMITTED raised ceiling fails (history ratchet)", run(t), 1)
    expect("--base-ref REF parsed and raise vs base fails", run(t, "--base-ref", "HEAD~1"), 1)
    (t / "tools/switches_ceiling.txt").write_text("ceiling = 2\n")
    expect("lowered back to 2 vs --base-ref HEAD~1 passes", run(t, "--base-ref", "HEAD~1"), 0)
print("PASS: all negative controls behave" if not bad else f"FAIL: {bad} negative control(s) misbehaved")
sys.exit(1 if bad else 0)
