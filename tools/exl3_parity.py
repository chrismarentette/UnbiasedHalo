#!/usr/bin/env python3
"""Parity check: UH vendored CPU EXL3 decode kernel vs the numpy reference (tools/exl3_ref.py).

Compiles src/dsv41/vendor/exl3_cpu.cpp + a tiny C-ABI shim into a temporary shared library with the host g++
(no GPU, no torch, no ExLlamaV3), decodes synthetic EXL3 mul1 matrices at every integer K = 1..8 over square and
rectangular shapes (including LFM3 and QFN-shaped matrices), and reports:

  * structural parity: the C++ kernel's affine-path output vs the reference's affine form (float32/float64 noise only),
  * codebook tolerance: the same C++ output vs the exact fp16-codebook reference (the kernel's documented difference),
  * negctls: scaling svh by 2 or corrupting a trellis byte must break parity.

This is an INTERNAL reference-vs-kernel check of the UH CPU decoder, NOT a comparison against ExLlamaV3's GPU/CPU
kernels. ExLlamaV3-side load/score parity is the ready-to-run harness (tools/exl3_ruler.py + tools/exl3_quantize.py)
after G1/G2.

Exit 0 when structural max relative error <= 1e-4 and codebook max relative error <= 2e-3 on every K/shape.

    python3 tools/exl3_parity.py [--json OUT] [--quick]
    python3 tools/exl3_parity.py --keep DIR
"""
from __future__ import annotations

import argparse
import ctypes
import json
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
# representative rectangular shapes; (k inputs, n outputs). LFM3 matrices are k/n multiples of 128 with
# k in {2048,7680}, n in {2048,7680}; QFN expert matrices are 2560 x 640 and 640 x 2560.
BASE_SHAPES = [(128, 256), (256, 128), (256, 640), (640, 256), (384, 512)]
# actual LFM3/QFN shapes exercised at the primary K=4 (plus K=8 for the widest QFN shape)
LFM3_SHAPES = [(2048, 7680), (7680, 2048)]
QFN_SHAPES = [(2560, 640), (640, 2560)]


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
    tr_u32 = np.ascontiguousarray(np.ascontiguousarray(tr, dtype="<u2").view("<u4"), dtype=np.uint32)
    xh = np.zeros(k, np.float32)
    y = np.zeros(n, np.float32)
    K = int(tr.shape[-1] // 16)
    lib.strata_exl3_run(tr_u32.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                        np.ascontiguousarray(suh, dtype="<u2").ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                        np.ascontiguousarray(svh, dtype="<u2").ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                        ctypes.c_int(k), ctypes.c_int(n), ctypes.c_int(K),
                        np.ascontiguousarray(x, dtype=np.float32).ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                        xh.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                        y.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
    return y


def err(a, b):
    d = np.abs(a.astype(np.float64) - b.astype(np.float64))
    scale = max(float(np.max(np.abs(b))), 1e-12)
    return float(d.max()), float(d.max() / scale), float(np.sqrt(np.mean(d * d)))


def check_shape(lib, k: int, n: int, K: int, rng):
    tr = rng.integers(0, 65536, size=(k // 16, n // 16, 16 * K), dtype=np.uint16)
    suh = (rng.uniform(0.004, 0.02, size=k) * np.where(rng.random(k) < 0.5, -1, 1)).astype(np.float16).view("<u2")
    svh = (rng.uniform(0.6, 1.6, size=n) * np.where(rng.random(n) < 0.5, -1, 1)).astype(np.float16).view("<u2")
    x = rng.standard_normal(k).astype(np.float32)
    y_cpp = run_kernel(lib, tr, suh, svh, x)
    y_aff = X.apply(tr, suh.view("<f2"), svh.view("<f2"), x, affine=True)
    y_f16 = X.apply(tr, suh.view("<f2"), svh.view("<f2"), x, affine=False)
    a_abs, a_rel, a_rmse = err(y_cpp, y_aff)
    c_abs, c_rel, c_rmse = err(y_cpp, y_f16)
    ok = a_rel <= STRUCT_REL_TOL and c_rel <= CODEBOOK_REL_TOL
    return {"k": k, "n": n, "K": K, "ok": bool(ok),
            "affine": {"max_abs": a_abs, "rel": a_rel, "rmse": a_rmse},
            "fp16_codebook": {"max_abs": c_abs, "rel": c_rel, "rmse": c_rmse}}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep")
    ap.add_argument("--json")
    ap.add_argument("--quick", action="store_true", help="skip the actual LFM3/QFN shape rows")
    ap.add_argument("--no-big-shapes", action="store_true", help="alias of --quick")
    a = ap.parse_args()
    tmp = pathlib.Path(a.keep) if a.keep else pathlib.Path(tempfile.mkdtemp(prefix="exl3parity-"))
    tmp.mkdir(parents=True, exist_ok=True)
    try:
        so = build(tmp)
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        print("PARITY FAILED: g++ build failed:", e, file=sys.stderr)
        return 2
    lib = ctypes.CDLL(str(so))
    lib.strata_exl3_tier.restype = ctypes.c_int
    tier = lib.strata_exl3_tier()
    rng = np.random.default_rng(1234)
    ok = True
    rows = []
    print(f"host CPU exl3_cpu_tier={tier} (0 scalar, 1 AVX2, 2 AVX-512); internal UH CPU kernel vs numpy reference")
    for k, n in BASE_SHAPES:
        for K in range(1, 9):
            r = check_shape(lib, k, n, K, rng)
            rows.append(r)
            ok &= r["ok"]
            aerr, cerr = r["affine"], r["fp16_codebook"]
            print(f"shape {k}x{n} K={K}: affine rel={aerr['rel']:.2e} | fp16-codebook rel={cerr['rel']:.2e} | "
                  f"{'PASS' if r['ok'] else 'FAIL'}")
    if not (a.quick or a.no_big_shapes):
        for k, n in LFM3_SHAPES:
            r = check_shape(lib, k, n, 4, rng)
            rows.append(r)
            ok &= r["ok"]
            print(f"LFM3 shape {k}x{n} K=4: affine rel={r['affine']['rel']:.2e} | "
                  f"fp16-codebook rel={r['fp16_codebook']['rel']:.2e} | {'PASS' if r['ok'] else 'FAIL'}")
        for k, n in QFN_SHAPES:
            for K in (1, 3, 4, 6, 8):
                r = check_shape(lib, k, n, K, rng)
                rows.append(r)
                ok &= r["ok"]
                print(f"QFN shape {k}x{n} K={K}: affine rel={r['affine']['rel']:.2e} | "
                      f"fp16-codebook rel={r['fp16_codebook']['rel']:.2e} | {'PASS' if r['ok'] else 'FAIL'}")
    # negctls: svh*2 and a corrupted trellis byte must break parity
    k = n = 256
    tr = rng.integers(0, 65536, size=(k // 16, n // 16, 64), dtype=np.uint16)
    suh = rng.uniform(0.004, 0.02, size=k).astype(np.float16).view("<u2")
    svh = rng.uniform(0.6, 1.6, size=n).astype(np.float16).view("<u2")
    x = rng.standard_normal(k).astype(np.float32)
    y1 = run_kernel(lib, tr, suh, svh, x)
    svh2 = (svh.view("<f2").astype(np.float32) * 2.0).astype(np.float16).view("<u2")
    y2 = run_kernel(lib, tr, suh, svh2, x)
    _, rel_svh, _ = err(y1, y2)
    tr_bad = tr.copy()
    tr_bad.reshape(-1)[0] ^= 0xFFFF
    y3 = run_kernel(lib, tr_bad, suh, svh, x)
    _, rel_tree, _ = err(y1, y3)
    neg_ok = rel_svh > 0.1 and rel_tree > 1e-3
    print(f"negctl svh*2 rel diff {rel_svh:.3f} (>0.1) | trellis corrupt rel diff {rel_tree:.3e} (>1e-3): "
          f"{'PASS' if neg_ok else 'FAIL'}")
    ok &= neg_ok
    report = {
        "tier": tier, "ok": bool(ok), "structural_rel_tol": STRUCT_REL_TOL, "codebook_rel_tol": CODEBOOK_REL_TOL,
        "rows": rows, "negctl": {"svh_x2_rel": rel_svh, "trellis_corrupt_rel": rel_tree, "ok": bool(neg_ok)},
        "scope": "internal UH CPU kernel vs numpy reference; not an ExLlamaV3 external kernel comparison",
    }
    if a.json:
        jp = pathlib.Path(a.json)
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(json.dumps(report, indent=2) + "\n")
    print("PARITY", "OK" if ok else "FAILED")
    if not a.keep:
        shutil.rmtree(tmp, ignore_errors=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
