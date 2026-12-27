#!/usr/bin/env python3
"""Falsifiable check for the Wave32 DPP lane exchange (halo-opt-6 Rank 4, id:7a67a0; audit
docs/HALO-OPT6-STRIX-AUDIT.md rank 4). Compile-only - no GPU work runs here, so it cannot disturb a resident
inference service.

Device-IR contract (gfx1151, Release -O2, mirrored tools/amd_audit/wave32_dpp_probe/probe.cu + the header):
  * kBfly / kRuntime (the shapes the patched kernels use through strata/kernels/wave32_xor.hpp) must lower
    to DPP row_xmask (`llvm.amdgcn.update.dpp`) and v_permlanex16 (`llvm.amdgcn.permlane`), and must contain
    no `ds.bpermute` - the LDS-crossbar round trip the audit removed.
  * kRef (the raw __shfl_xor_sync butterfly that was replaced) still shows `ds.bpermute`: the proof that the
    guarded shapes differ from the replaced one on this toolchain. If it does NOT, the compiler itself started
    lowering plain shuffles to DPP and this guard has lost its teeth either way - that is a SETUP ERROR (3),
    meaning "update the guard", never a silent pass.
  * Built-in negative control: the same probe compiled against a TAMPERED header (gate forced off) must lose
    the DPP intrinsics in kBfly/kRuntime. If the tampered build still passes, this script exits 1 - a guard
    without teeth is a failure, mirroring check_wave32_tripwire.py's un-patched-header contract.

Source tripwire (cheap, no toolchain): the four patched files may not regrow raw full-mask butterfly
__shfl_xor_sync sites. The allow-list documents every legitimate survivor (gfx906-only shapes, the shim's own
fallback, CUDA-only blocks).
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile

# remaining raw __shfl_xor_sync sites per patched file, each with its documented reason.
ALLOWED_RAW_SHFL = {
    "src/kernels/cuda/qsa_decode_attn.cu": 6,   # 5x reduce12_gfx906 (gfx906 wave64 specialization) + 1x the
                                                # shfl_x<> fallback inside the PRE75 fork (its own DPP path)
    "src/kernels/cuda/fused_gr.cu": 1,          # xor8()'s CUDA branch (the HIP branch is the width-64 shape)
    "src/kernels/cuda/native_mmvq.cu": 2,       # the #if !__HIPCC__ (CUDA-only) q8_1 pack block
    "src/prefill/kernels.cu": 0,                # every full-mask butterfly here is w32::
}

def setup(msg: str) -> None:
    print("SETUP ERROR: " + msg)
    sys.exit(3)

def resolve_rocm() -> str:
    env = os.environ.get("ROCM_PATH") or os.environ.get("HIP_PATH")
    if env:
        return env
    for cand in (os.path.expanduser("~/rocm/install"), "/opt/rocm/core-10.2", "/opt/rocm"):
        if os.path.isdir(cand):
            return cand
    return os.path.expanduser("~/rocm/install")


def resolve_clang(rocm: str) -> str:
    for rel in ("lib/llvm/bin/clang++", "llvm/bin/clang++", "bin/amdclang++"):
        cand = os.path.join(rocm, rel)
        if os.path.isfile(cand):
            return cand
    return os.path.join(rocm, "lib/llvm/bin/clang++")


def compile_probe(probe_path: str, include_dir: str, shim_dir: str, out: str) -> str:
    rocm = resolve_rocm()
    clang = resolve_clang(rocm)
    r = subprocess.run(
        [clang, "-O2", f"--rocm-path={rocm}", "--offload=amdgcn-amd-amdhsa",
         "--offload-arch=gfx1151", "--cuda-device-only", "-x", "hip", "-S", "-emit-llvm",
         probe_path,
         "-include", "cuda_runtime.h", "-I", shim_dir, "-I", include_dir, "-o", out],
        capture_output=True, text=True)
    if r.returncode != 0:
        setup("device-IR compile failed: " + r.stderr[-500:])
    return open(out).read()

def bodies_of(ir: str):
    bodies = {}
    for fn in re.split(r"\n(?=define )", ir):
        m = re.match(r"define.*@(_Z\d+\w+)\(", fn)
        if not m:
            continue
        name = m.group(1)
        for kern in ("kBfly", "kRuntime", "kRef"):
            if kern in name:
                bodies[kern] = fn.split("\n}", 1)[0]
    return bodies

def guarded_shapes_clean(bodies) -> bool:
    for kern in ("kBfly", "kRuntime"):
        b = bodies[kern]
        if "llvm.amdgcn.update.dpp" not in b or "llvm.amdgcn.permlane" not in b or "ds.bpermute" in b:
            return False
    return True

def main() -> int:
    root = os.path.abspath(sys.argv[-1])
    header = os.path.join(root, "include", "strata", "kernels", "wave32_xor.hpp")
    probe = os.path.join(root, "tools", "amd_audit", "wave32_dpp_probe", "probe.cu")
    rocm = resolve_rocm()
    clang = resolve_clang(rocm)
    shim = os.path.join(root, "include", "strata", "hip_compat")
    for path, why in ((header, "missing include/strata/kernels/wave32_xor.hpp"),
                      (probe, "missing tools/amd_audit/wave32_dpp_probe/probe.cu"),
                      (clang, "no ROCm clang++/amdclang++ under " + rocm)):
        if not os.path.isfile(path):
            setup(why)

    # ---- source tripwire ----
    bad = []
    for rel, allowed in ALLOWED_RAW_SHFL.items():
        path = os.path.join(root, rel)
        if not os.path.isfile(path):
            setup("missing " + rel)
        n = sum(1 for line in open(path, errors="replace") if "__shfl_xor_sync" in line)
        if n > allowed:
            bad.append(f"FAIL: {rel} has {n} raw __shfl_xor_sync sites, the allow-list documents {allowed} "
                       "(new full-mask butterflies must go through strata/kernels/wave32_xor.hpp)")
    if bad:
        print("\n".join(bad))
        return 1

    # ---- device-IR contract ----
    d = tempfile.mkdtemp(prefix="dpp_guard.")
    probe_path = os.path.join(root, "tools", "amd_audit", "wave32_dpp_probe", "probe.cu")
    try:
        ir = compile_probe(probe_path, os.path.join(root, "include"), shim, os.path.join(d, "probe.ll"))
        bodies = bodies_of(ir)
        if len(bodies) != 3:
            setup("probe kernels not found in device IR: " + ",".join(sorted(bodies)))
        if "ds.bpermute" not in bodies["kRef"]:
            setup("the raw __shfl_xor_sync butterfly no longer lowers to ds_bpermute on this toolchain - this "
                  "guard can no longer tell the guarded shape from the replaced one; update it")
        if not guarded_shapes_clean(bodies):
            print("FAIL: the guarded butterflies are not pure DPP: kBfly/kRuntime must contain "
                  "llvm.amdgcn.update.dpp + llvm.amdgcn.permlane and no ds.bpermute")
            return 1
        # negative control: tamper the gate, expect the guarded shapes to fall back to ds_bpermute
        t = os.path.join(d, "tampered")
        shutil.copytree(os.path.join(root, "include"), os.path.join(t, "include"))
        th = os.path.join(t, "include", "strata", "kernels", "wave32_xor.hpp")
        src = open(th).read()
        tampered = src.replace("#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)", "#if 0", 1)
        if tampered == src:
            setup("negative control cannot tamper the header - the gate line changed, update this guard")
        open(th, "w").write(tampered)
        tbodies = bodies_of(compile_probe(probe_path, os.path.join(t, "include"),
                                          os.path.join(t, "include", "strata", "hip_compat"),
                                          os.path.join(d, "probe_tampered.ll")))
        # the tampered tree lacks the shim dir copy? copy it too (shim lives under include/, already copied)
        if len(tbodies) != 3:
            setup("tampered probe kernels not found in device IR")
        if guarded_shapes_clean(tbodies):
            print("FAIL: the guard has no teeth - disabling the w32 DPP gate did not change the device IR")
            return 1
        print("ok: guarded butterflies are pure DPP (row_xmask + permlanex16, no ds_bpermute); "
              "the replaced shfl_xor shape still shows ds_bpermute; the tampered gate falls back; "
              "source allow-list holds")
        return 0
    finally:
        shutil.rmtree(d, ignore_errors=True)

if __name__ == "__main__":
    sys.exit(main())
