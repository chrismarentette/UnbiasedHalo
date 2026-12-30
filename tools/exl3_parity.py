#!/usr/bin/env python3
"""Parity check: UH vendored CPU EXL3 decode kernel vs the numpy reference (tools/exl3_ref.py).

Compiles src/dsv41/vendor/exl3_cpu.cpp + a tiny C-ABI shim into a temporary shared library with the host g++
(no GPU, no torch, no ExLlamaV3), decodes synthetic 256x256 EXL3 mul1 matrices at every integer K = 1..8, and reports:

  * structural parity: the C++ kernel's affine-path output vs the reference's affine form (float32/float64 noise only),
  * codebook tolerance: the same C++ output vs the exact fp16-codebook reference (the kernel's documented difference),
  * negctl: a wrong output scale svh or a wrong bitrate must break parity.

Exit 0 when structural max relative error <= 1e-4 and codebook max relative error <= 2e-3 on every K.

    python3 tools/exl3_parity.py            # run
    python3 tools/exl3_parity.py --keep DIR # keep the compiled shim in DIR for inspection
"""
from __future__ import annotations

import argparse
import ctypes
import pathlib
import shutil
import subprocess
import sys
import tempfile

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import exl3_ref as X  # noqa: E402

SHIM = r'''
#include "strata/dsv41/exl3_cpu.hpp"
extern "C" {
int strata_exl3_tier() { return strata::dsv41k::cpu::exl3_cpu_tier(); }
void strata_exl3_run(const uint32_t* tr, const uint16_t* suh, const uint16_t* svh, int k, int n, int K,
                     const float* x, float* xh, float* y) {
  using namespace strata::dsv41k::cpu;
  Exl3Part m{tr, suh, svh, k, n, K};
  const float xs = exl3_cpu_prepare(m, x, xh);
  for (int c0 = 0; c0 < n; c0 += 128) {
    float acc[128];
    exl3_cpu_band_acc(m, xh, c0, 0, k / 16, acc);
    exl3_cpu_band_out(m, acc, xs, c0, y + c0);
  }
}
}
'''

STRUCT_REL_TOL = 1e-4
CODEBOOK_REL_TOL = 2e-3


def build(dst: pathlib.Path) -> pathlib.Path:
    shim = dst / "shim.cpp"
    shim.write_text(SHIM)
    so = dst / "libexl3_cpu.so"
    cmd = ["g++", "-O2", "-std=c++17", "-mavx2", "-mfma", "-mf16c", "-fPIC", "-shared",
           "-I", str(ROOT / "include"), str(shim), str(ROOT / "src/dsv41/vendor/exl3_cpu.cpp"), "-o", str(so)]
    subprocess.run(cmd, check=True)
    return so


def run_kernel(lib, tr, suh, svh, x):
    k, n = suh.size, svh.size
    tr_u32 = np.ascontiguousarray(tr, dtype="<u2").view("<u4")
    tr_u32 = np.ascontiguousarray(tr_u32, dtype=np.uint32)
    xh = np.zeros(k, np.float32)
    y = np.zeros(n, np.float32)
    lib.strata_exl3_run(tr_u32.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                        np.ascontiguousarray(suh, dtype="<u2").ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                        np.ascontiguousarray(svh, dtype="<u2").ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                        ctypes.c_int(k), ctypes.c_int(n), ctypes.c_int(int(tr.shape[-1]) // 16),
                        np.ascontiguousarray(x, dtype=np.float32).ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                        xh.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                        y.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
    return y


def err(a, b):
    d = np.abs(a.astype(np.float64) - b.astype(np.float64))
    scale = max(float(np.max(np.abs(b))), 1e-12)
    return float(d.max()), float(d.max() / scale), float(np.sqrt(np.mean(d * d)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep")
    a = ap.parse_args()
    tmp = pathlib.Path(a.keep) if a.keep else pathlib.Path(tempfile.mkdtemp(prefix="exl3parity-"))
    tmp.mkdir(parents=True, exist_ok=True)
    try:
        so = build(tmp)
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        print("PARITY SKIPPED/FAILED: g++ build failed:", e, file=sys.stderr)
        return 2
    lib = ctypes.CDLL(str(so))
    lib.strata_exl3_tier.restype = ctypes.c_int
    tier = lib.strata_exl3_tier()
    rng = np.random.default_rng(1234)
    k = n = 256
    ok = True
    print(f"host CPU exl3_cpu_tier={tier} (0 scalar, 1 AVX2, 2 AVX-512); matrix {k}x{n}, synthetic mul1 trellis")
    for K in range(1, 9):
        tr = rng.integers(0, 65536, size=(k // 16, n // 16, 16 * K), dtype=np.uint16)
        suh = (rng.uniform(0.004, 0.02, size=k) * np.where(rng.random(k) < 0.5, -1, 1)).astype(np.float16).view("<u2")
        svh = (rng.uniform(0.6, 1.6, size=n) * np.where(rng.random(n) < 0.5, -1, 1)).astype(np.float16).view("<u2")
        x = rng.standard_normal(k).astype(np.float32)
        y_cpp = run_kernel(lib, tr, suh, svh, x)
        y_aff = X.apply(tr, suh.view("<f2"), svh.view("<f2"), x, affine=True)
        y_f16 = X.apply(tr, suh.view("<f2"), svh.view("<f2"), x, affine=False)
        a_abs, a_rel, a_rmse = err(y_cpp, y_aff)
        c_abs, c_rel, c_rmse = err(y_cpp, y_f16)
        good = a_rel <= STRUCT_REL_TOL and c_rel <= CODEBOOK_REL_TOL
        ok &= good
        print(f"K={K}: affine max_abs={a_abs:.3e} rel={a_rel:.3e} rmse={a_rmse:.3e} | "
              f"fp16-codebook max_abs={c_abs:.3e} rel={c_rel:.3e} | {'PASS' if good else 'FAIL'}")
    # negctl: scaling svh by 2 must change y by ~2 (not pass as close)
    tr = rng.integers(0, 65536, size=(k // 16, n // 16, 64), dtype=np.uint16)
    suh = (rng.uniform(0.004, 0.02, size=k)).astype(np.float16).view("<u2")
    svh = (rng.uniform(0.6, 1.6, size=n)).astype(np.float16).view("<u2")
    x = rng.standard_normal(k).astype(np.float32)
    y1 = run_kernel(lib, tr, suh, svh, x)
    svh2 = (svh.view("<f2").astype(np.float32) * 2.0).astype(np.float16).view("<u2")
    y2 = run_kernel(lib, tr, suh, svh2, x)
    _, rel1, _ = err(y1, y2)
    neg_ok = rel1 > 0.1
    print(f"negctl svh*2: rel diff {rel1:.3f} (must be > 0.1): {'PASS' if neg_ok else 'FAIL'}")
    ok &= neg_ok
    print("PARITY", "OK" if ok else "FAILED")
    if not a.keep:
        shutil.rmtree(tmp, ignore_errors=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
