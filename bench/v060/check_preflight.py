#!/usr/bin/env python3
"""run_jig verifier: drives the staged burst-kit preflight on a target kit dir.
Exit 0 iff PREFLIGHT OK; non-zero with named PREFLIGHT FAIL lines otherwise."""
import subprocess, sys
d = sys.argv[-1]
r = subprocess.run(["python3", f"{d}/run_burst.py", "--preflight"],
                   capture_output=True, text=True, timeout=1500)
print(r.stdout[-1500:], end="")
print("PREFLIGHT_RC", r.returncode)
sys.exit(r.returncode)
