#!/usr/bin/env python3
"""Verifier: does bench/correctness/ik2_head_vocab_arm.py keep the engine's WHOLE transcript, and refuse an
arm whose reported path contradicts the engine's own plan (the B1 shape)?

    check_head_vocab_arm.py <stub-engine>

<stub-engine> is required, must be a file, and may not be this check or the runner: a harness that execs
itself is a spawn chain, not a differential. Anything else exits 2 having chmod'ed and exec'ed nothing.
PASS (exit 0) means the runner accepted it as a clean
resident compact-only arm AND the artifact carries every line the engine wrote, the plan verdicts, the
session's promote INFO, and no path conflict. stub_engine_b1.py (planned resident, gate refused,
path=cache/dspark=0, no NOTE) must therefore FAIL: a runner that judged it would be the bug this card hit.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
USAGE = "usage: check_head_vocab_arm.py <stub-engine>"


def runner_path() -> Path:
    """The runner under test: bench/correctness/ik2_head_vocab_arm.py; HV_ARM_RUNNER overrides."""
    if os.environ.get("HV_ARM_RUNNER"):
        return Path(os.environ["HV_ARM_RUNNER"])
    for cand in (HERE.parent / "ik2_head_vocab_arm.py",       # this dir inside bench/correctness
                 HERE.parent / "correctness" / "ik2_head_vocab_arm.py"):
        if cand.is_file():
            return cand
    raise SystemExit("ik2_head_vocab_arm.py not found next to this check (set HV_ARM_RUNNER)")


RUNNER = runner_path()


def usage_error(why: str) -> int:
    """Reject before touching anything: no chmod, no subprocess, no exec of ourselves."""
    print(USAGE)
    print(f"error: {why}")
    return 2


def main() -> int:
    args = sys.argv[1:]
    if len(args) != 1:
        return usage_error(f"expected exactly one <stub-engine> argument, got {len(args)}")
    stub = Path(args[0]).resolve()
    me = Path(__file__).resolve()
    if stub == me:
        return usage_error("the stub engine may not be this check itself (the runner would exec it, "
                           "which invokes the runner again)")
    if stub == RUNNER.resolve():
        return usage_error("the stub engine may not be the runner under test")
    if not stub.is_file():
        return usage_error(f"stub engine not found: {stub}")
    fails = []
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        # The runner execs --engine, so it needs the exec bit. Make an executable COPY in the temp dir
        # instead of chmod'ing the caller's file: this check must never write to the tree it verifies.
        stub_exe = root / f"stub-engine{stub.suffix}"
        shutil.copyfile(stub, stub_exe)
        os.chmod(stub_exe, 0o755)
        ids = root / "ids"
        ids.mkdir()
        for n in ("p0", "p1", "p2", "p3", "p4", "cjk"):
            (ids / f"{n}.txt").write_text("1 2 3 4 5\n")
        subset = root / "sub.bin"
        subset.write_bytes(b"".join(int(i).to_bytes(4, "little") for i in (7, 9, 11, 4242)))
        out = root / "art"
        r = subprocess.run([sys.executable, str(RUNNER), "STUB",
                            "--engine", str(stub_exe), "--model", str(root / "model.gguf"),
                            "--draft", str(root / "mtp.safetensors"), "--ids", str(ids),
                            "--out", str(out), "--subset", str(subset), "--head-vocab", str(subset),
                            "--head-vocab-fallback", "--model-gib", "16.4", "--max-context", "32768",
                            "--watchdog-mib", "0", "--force"], capture_output=True, text=True, timeout=300)
        sys.stdout.write(r.stdout[-1500:])
        sys.stdout.write(r.stderr[-800:])
        art_p = out / "arm-STUB.json"
        if not art_p.is_file():
            print(f"FAIL: no artifact written (rc={r.returncode})")
            return 1
        art = json.loads(art_p.read_text())

        # the transcript: everything the engine printed before READY is in the artifact, not just INFO.
        # (The gather line is stderr-only in fallback mode - plan.head below covers it.)
        for needle in ("every expert stays in VRAM", "resident:", "drafting:", "INFO "):
            if not any(needle in l for l in art.get("stdout_lines", [])):
                fails.append(f'stdout_lines lost the "{needle}" line')
        for key in ("fit", "resident", "drafting", "head"):
            if key not in art.get("plan", {}):
                fails.append(f"plan.{key} not extracted")
        # the promote counter is emitted after READY: a harness that stops reading at READY loses it
        if not any("head_vocab_full_head_requests=1" in l for l in art.get("info_session", [])):
            fails.append("info_session lost the post-READY promote INFO")
        # the machine guard: a resident, DSpark-on arm must be reported clean, with its identity recorded
        if art.get("path_conflict") != []:
            fails.append(f"path_conflict not clean: {art['path_conflict']}")
        if art.get("info_final", {}).get("path") != "resident":
            fails.append(f'info_final.path = {art.get("info_final", {}).get("path")}')
        if art.get("info_final", {}).get("dspark") != "1":
            fails.append(f'info_final.dspark = {art.get("info_final", {}).get("dspark")}')
        # the request set: five greedy, the CJK probe, one sampling control - greedy carries no temp key
        req = art.get("requests", [])
        if [q["prompt"] for q in req] != ["p0", "p1", "p2", "p3", "p4", "cjk", "p1"]:
            fails.append(f"request set is {[(q['prompt'], q['temp']) for q in req]}")
        if sum(1 for q in req if q["temp"]) != 1 or sum(1 for q in req if not q["tokens"]) != 0:
            fails.append("the sampling control or the token streams are wrong")
        # subset provenance: the artifact dir holds the file the flag pointed at, rows and all
        if art.get("subset_rows") != 4 or not (out / "subset.bin").is_file():
            fails.append("subset.bin provenance missing")
        if art.get("subset_matches_flag") is not True:
            fails.append("subset.bin does not match the --head-vocab file and the runner said nothing")
        if not art.get("plan", {}).get("head"):
            fails.append("the head gather/release lines were not harvested")
        cen = " ".join(art.get("plan", {}).get("census", []))
        if "head: compact head" not in cen or "head: full head" not in cen:
            fails.append(f"the per-request head census is incomplete: {cen!r}")
        if r.returncode != 0:
            fails.append(f"runner exit {r.returncode} on a clean resident arm")

    for f in fails:
        print("FAIL:", f)
    print("PASS" if not fails else "VERIFIER FAILED")
    return 0 if not fails else 1


sys.exit(main())
