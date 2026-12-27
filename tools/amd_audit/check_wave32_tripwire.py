#!/usr/bin/env python3
"""Falsifiable check for the wave32 shuffle-width tripwire (upstream AMD-AUDIT row 28).

Run this on a machine with the ROCm toolchain (compile-only - no GPU work runs here, so it cannot
disturb a resident inference service). Target/neg-control: mirrored trees shaped like
<root>/probe.cu + <root>/hip_compat/ (the shim). The device-IR contract: at Release -O2 the
width-64 butterfly kernel lowers __builtin_trap into its entry (a wave64 layout on this wave32
side stops instead of silently double-summing the wave), and the legitimate width-32/width-8
kernels stay trap-free. The un-patched header shows the width-64 kernel WITHOUT the trap.
"""
import os
import re
import subprocess
import sys
import tempfile


def setup(msg: str) -> None:
    print("SETUP ERROR: " + msg)
    sys.exit(3)


def main() -> int:
    d = os.path.abspath(sys.argv[-1])
    # <arg> is either a probe tree (<arg>/probe.cu + <arg>/hip_compat/, the mirrored review-scratch
    # shape) or the repo itself - in that case the probe tree is built from the vendored
    # tools/amd_audit/wave32_probe/probe.cu plus include/strata/hip_compat.
    probe = os.path.join(d, "probe.cu")
    shim = os.path.join(d, "hip_compat", "intrinsics.hpp")
    if not os.path.isfile(probe):
        vd_probe = os.path.join(d, "tools", "amd_audit", "wave32_probe", "probe.cu")
        vd_shim = os.path.join(d, "include", "strata", "hip_compat", "intrinsics.hpp")
        if os.path.isfile(vd_probe) and os.path.isfile(vd_shim):
            probe = vd_probe
            shim = vd_shim
        else:
            probe = vd_probe  # keep the originals for the setup message
            shim = vd_shim
    d_shim = os.path.dirname(shim)
    rocm = os.environ.get("ROCM_PATH") or os.environ.get("HIP_PATH") or next(
        (c for c in (os.path.expanduser("~/rocm/install"), "/opt/rocm/core-10.2", "/opt/rocm") if os.path.isdir(c)),
        os.path.expanduser("~/rocm/install"),
    )
    clang = next(
        (os.path.join(rocm, rel) for rel in ("lib/llvm/bin/clang++", "llvm/bin/clang++", "bin/amdclang++")
         if os.path.isfile(os.path.join(rocm, rel))),
        os.path.join(rocm, "lib/llvm/bin/clang++"),
    )
    for path, why in ((probe, "missing probe.cu"),
                      (shim, "missing hip_compat/intrinsics.hpp"),
                      (clang, "no ROCm clang++ at " + clang)):
        if not os.path.isfile(path):
            setup(why)
    outdir = tempfile.mkdtemp(prefix="probe_check.")
    out = os.path.join(outdir, "probe_check.ll")
    # Toolchain note: the explicit --offload is accepted by a HIP 7.x clang but rejected by a ROCm 6.2-era
    # clang (18.0.0git): "option '--offload-arch' cannot be specified with '--offload'". That is a toolchain
    # problem, not a verdict - it exits 3 (SETUP ERROR), never 1 (FAIL). Point ROCM_PATH at a current clang,
    # or drop the --offload argument there.
    r = subprocess.run(
        [clang, "-O2", f"--rocm-path={rocm}", "--offload=amdgcn-amd-amdhsa",
         "--offload-arch=gfx1151", "--cuda-device-only", "-x", "hip", "-S", "-emit-llvm",
         probe, "-include", "cuda_runtime.h",
         "-I", d_shim, "-o", out],
        capture_output=True, text=True)
    if r.returncode != 0:
        setup("device-IR compile failed: " + r.stderr[-500:])
    ir = open(out).read()
    bodies = {}
    for fn in re.split(r"\n(?=define )", ir):
        m = re.match(r"define.*@(\w+)\(", fn)
        if m and m.group(1) in ("_Z3k32PfPKf", "_Z3k64PfPKf"):
            # the body only: a trailing `declare void @llvm.trap()` sits between defines and would
            # otherwise read as a use
            body = fn.split("\n}", 1)[0]
            bodies[m.group(1)] = "call void @llvm.trap" in body
    if len(bodies) != 2:
        setup("probe kernels not found in device IR")
    bad = []
    if bodies["_Z3k32PfPKf"]:
        bad.append("FAIL: the legitimate wave32 shuffle shapes trap - the tripwire fires at width <= 32")
    if not bodies["_Z3k64PfPKf"]:
        bad.append("FAIL: a width-64 butterfly compiles without the wave32 tripwire - on this wave32 "
                   "backend it would wrap inside 32 lanes and double-sum the wave (AMD-AUDIT row 28)")
    if bad:
        print("\n".join(bad))
        return 1
    print("ok: width-64 lowers to trap, width-32/width-8 stay clean")
    return 0


if __name__ == "__main__":
    sys.exit(main())
