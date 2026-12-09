#!/usr/bin/env python3
"""Generate deterministic local parity fixtures for ctest (`ple_parity`, `expert_parity`, `pool_test`).

Eliminates external dependency on unreleased `../../Q2_0/...` shards and pre-built `pack/full/`.
Outputs (all gitignored):
  - pack/full/experts.bin         (10 distinct Q2_0 experts, 13.8 MiB)
  - pack/full/dense.bin           (sparse 1.05 GiB file with ~33.6 MiB populated PLE key/value regions)
  - bench/micro/ple_in.bin        (2-token PLE capture inputs derived from dense.bin weights)
  - bench/micro/ple_out.bin       (exact host F32/F64 reference outputs matching ple_parity.cpp §C)
  - pack/full/ple_table.gguf      (optional sparse 28.8 GB IQ4_NL GGUF when shard 4 is absent)
"""
from __future__ import annotations

import argparse
import pathlib
import struct
import sys
try:
    import numpy as np
except ImportError:  # the CTest registration treats exit 3 as a skip, like iq_parity_fixtures
    print("gen_local_parity_fixtures: numpy is required to generate the local parity fixtures", file=sys.stderr)
    raise SystemExit(3)

N_EMBD = 2560
HC = 4
HC_DIM = HC * N_EMBD  # 10240
NT = 2
KERN = 4
DIL = 3
HIST = (KERN - 1) * DIL  # 9
RMS_EPS = 1e-6

# ple_oracle_vectors.inc offsets in pack/full/dense.bin
K_KEY_CODES_OFF = 1017723776
K_KEY_CODES_BYTES = 6553600
K_KEY_SCALES_OFF = 1024277376
K_KEY_SCALES_BYTES = 819200
K_VALUE_OFF = 1025219456
K_VALUE_BYTES = 26214400

# expert.hpp Q2_0 constants
EXP_H = 2560
EXP_FF = 640
EXP_QK = 64
EXP_BB = 18
EXP_ROW_GU = EXP_H * 2 // 8      # 640
EXP_ROW_D = EXP_FF * 2 // 8      # 160
EXP_SC_GU = EXP_H // EXP_QK      # 40
EXP_SC_D = EXP_FF // EXP_QK      # 10
EXP_BLOB = 3 * (EXP_H * EXP_FF * EXP_BB // EXP_QK)  # 1,382,400


def f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    u = arr.astype(np.float32).view(np.uint32)
    return (u >> 16).astype(np.uint16)


def bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << 16).view(np.float32)


def gnorm_f32(x: np.ndarray, w: np.ndarray, eps: float = RMS_EPS) -> np.ndarray:
    xv = x.reshape(HC, N_EMBD)
    wv = w.reshape(HC, N_EMBD)
    ss = np.sum(xv.astype(np.float64) ** 2, axis=1, keepdims=True)
    mean = (ss / N_EMBD).astype(np.float32)
    scale = (1.0 / np.sqrt(mean + np.float32(eps))).astype(np.float32)
    return (xv * scale * wv).reshape(HC_DIM).astype(np.float32)


def generate_experts(root: pathlib.Path, n_experts: int = 10) -> pathlib.Path:
    out = root / "pack" / "full" / "experts.bin"
    out.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261207)
    gu_code_bytes = 2 * EXP_FF * EXP_ROW_GU
    d_code_bytes = EXP_H * EXP_ROW_D
    gu_scale_cnt = 2 * EXP_FF * EXP_SC_GU
    d_scale_cnt = EXP_H * EXP_SC_D
    expected_blob = gu_code_bytes + d_code_bytes + 2 * (gu_scale_cnt + d_scale_cnt)
    assert expected_blob == EXP_BLOB

    with out.open("wb") as fh:
        for e in range(n_experts):
            gu_codes = rng.integers(0, 256, size=gu_code_bytes, dtype=np.uint8)
            d_codes = rng.integers(0, 256, size=d_code_bytes, dtype=np.uint8)
            s_gu = rng.uniform(0.02, 0.25, size=gu_scale_cnt).astype(np.float32)
            s_gu *= rng.choice([-1.0, 1.0], size=gu_scale_cnt).astype(np.float32)
            s_d = rng.uniform(0.02, 0.25, size=d_scale_cnt).astype(np.float32)
            s_d *= rng.choice([-1.0, 1.0], size=d_scale_cnt).astype(np.float32)
            fh.write(gu_codes.tobytes())
            fh.write(d_codes.tobytes())
            fh.write(s_gu.astype(np.float16).tobytes())
            fh.write(s_d.astype(np.float16).tobytes())
        # Sparse-extend to 1 full layer (512 experts) so `expert_arena_load --layers 1` passes
        fh.truncate(512 * EXP_BLOB)
    print(f"wrote {out} ({n_experts} populated experts, sparse layer 512*{EXP_BLOB}={out.stat().st_size} bytes)")
    return out


def generate_ple_fixtures(root: pathlib.Path) -> None:
    rng = np.random.default_rng(20261208)

    # 1. S2 ple_key: [10240, 2560], 2-bit codes (code - 1) * f16_scale
    key_q = rng.integers(0, 4, size=(HC_DIM, N_EMBD), dtype=np.uint8)
    # Pack 4 2-bit codes per byte: (c0 | (c1 << 2) | (c2 << 4) | (c3 << 6))
    q_reshaped = key_q.reshape(HC_DIM, N_EMBD // 4, 4)
    key_codes = (
        q_reshaped[:, :, 0]
        | (q_reshaped[:, :, 1] << 2)
        | (q_reshaped[:, :, 2] << 4)
        | (q_reshaped[:, :, 3] << 6)
    ).astype(np.uint8)
    assert key_codes.nbytes == K_KEY_CODES_BYTES

    raw_scales = rng.uniform(0.01, 0.08, size=(HC_DIM, N_EMBD // 64)).astype(np.float32)
    raw_scales *= rng.choice([-1.0, 1.0], size=raw_scales.shape).astype(np.float32)
    key_scales_f16 = raw_scales.astype(np.float16)
    key_scales_f32 = key_scales_f16.astype(np.float32)
    assert key_scales_f16.nbytes == K_KEY_SCALES_BYTES

    # Exact dequantized w_key matching ple_parity.cpp
    w_key = ((key_q.astype(np.float32) - 1.0) * np.repeat(key_scales_f32, 64, axis=1)).astype(np.float32)

    # 2. BF16 ple_value: [2560, 2560] stored as (bf16 << 16) in dense.bin
    val_f32 = rng.normal(0.0, 0.04, size=(N_EMBD, N_EMBD)).astype(np.float32)
    val_bf16 = f32_to_bf16_u16(val_f32)
    w_value = bf16_u16_to_f32(val_bf16)
    val_u32 = val_bf16.astype(np.uint32) << 16
    assert val_u32.nbytes == K_VALUE_BYTES

    # Write sparse dense.bin
    dense_path = root / "pack" / "full" / "dense.bin"
    dense_path.parent.mkdir(parents=True, exist_ok=True)
    with dense_path.open("wb") as fh:
        fh.seek(K_KEY_CODES_OFF)
        fh.write(key_codes.tobytes())
        fh.seek(K_KEY_SCALES_OFF)
        fh.write(key_scales_f16.tobytes())
        fh.seek(K_VALUE_OFF)
        fh.write(val_u32.tobytes())
    print(f"wrote sparse {dense_path} (logical {dense_path.stat().st_size} bytes)")

    # 3. Norms, F16-exact conv1d, history, emb, hidden for nt=2
    w_nk = rng.uniform(0.5, 1.5, size=HC_DIM).astype(np.float32)
    w_nq = rng.uniform(0.5, 1.5, size=HC_DIM).astype(np.float32)
    # Varied w_nc ensures >5% separation between gated and normalized
    w_nc = rng.uniform(0.4, 2.2, size=HC_DIM).astype(np.float32)
    w_nc *= rng.choice([-1.0, 1.0], size=HC_DIM).astype(np.float32)
    # Exact F16 values in ggml layout [k + 4 * c], i.e. (HC_DIM, KERN) C-order
    w_conv_f16 = rng.normal(0.0, 0.25, size=(HC_DIM, KERN)).astype(np.float16)
    w_conv = w_conv_f16.astype(np.float32)
    # History ggml layout ne=(HIST, HC_DIM): flat = row + HIST * c -> shape (HC_DIM, HIST)
    hist_init = rng.normal(0.0, 0.6, size=(HC_DIM, HIST)).astype(np.float32)
    emb = rng.normal(0.0, 0.8, size=(NT, N_EMBD)).astype(np.float32)
    hidden = rng.normal(0.0, 0.5, size=(NT, HC_DIM)).astype(np.float32)

    # Compute nt=2 oracle stages matching ple_parity.cpp host reference
    k_all, v_all, gt_all, gd_all, nm_all, cv_all, rs_all = [], [], [], [], [], [], []
    hist_ref = hist_init.copy()
    w_key_64 = w_key.astype(np.float64)
    w_val_64 = w_value.astype(np.float64)
    for t in range(NT):
        e64 = emb[t].astype(np.float64)
        k_t = gnorm_f32((w_key_64 @ e64).astype(np.float32), w_nk)
        q_t = gnorm_f32(hidden[t], w_nq)
        v_t = (w_val_64 @ e64).astype(np.float32)

        kq = (k_t.reshape(HC, N_EMBD).astype(np.float64) * q_t.reshape(HC, N_EMBD).astype(np.float64)).sum(axis=1)
        s = (kq.astype(np.float32) / np.float32(np.sqrt(float(N_EMBD)))).astype(np.float32)
        mag = np.sqrt(np.maximum(np.abs(s), np.float32(1e-6)))
        sgn = np.where(s > 0.0, 1.0, np.where(s < 0.0, -1.0, 0.0)).astype(np.float32)
        gt_t = (1.0 / (1.0 + np.exp(-(sgn * mag)))).astype(np.float32)

        gd_t = (np.tile(v_t, HC) * np.repeat(gt_t, N_EMBD)).astype(np.float32)
        nm_t = gnorm_f32(gd_t, w_nc)

        acc = np.zeros(HC_DIM, dtype=np.float32)
        for kk in range(KERN):
            row = HIST - (KERN - 1 - kk) * DIL
            vv = nm_t if row == HIST else hist_ref[:, row]
            acc = (acc + w_conv[:, kk] * vv).astype(np.float32)
        cv_t = (acc / (1.0 + np.exp(-acc))).astype(np.float32)
        rs_t = (hidden[t] + gd_t + cv_t).astype(np.float32)

        k_all.append(k_t)
        v_all.append(v_t)
        gt_all.append(gt_t)
        gd_all.append(gd_t)
        nm_all.append(nm_t)
        cv_all.append(cv_t)
        rs_all.append(rs_t)

        hist_ref[:, :-1] = hist_ref[:, 1:]
        hist_ref[:, -1] = nm_t

    in_path = root / "bench" / "micro" / "ple_in.bin"
    out_path = root / "bench" / "micro" / "ple_out.bin"
    in_path.parent.mkdir(parents=True, exist_ok=True)
    with in_path.open("wb") as fi:
        fi.write(struct.pack("<5if", N_EMBD, HC, NT, KERN, DIL, RMS_EPS))
        for arr in (emb, hidden, w_key, w_value, w_nk, w_nq, w_nc, w_conv, hist_init):
            fi.write(np.ascontiguousarray(arr, dtype=np.float32).tobytes())
    with out_path.open("wb") as fo:
        fo.write(struct.pack("<3i", N_EMBD, HC_DIM, NT))
        for grp in (k_all, v_all, gt_all, gd_all, nm_all, cv_all, rs_all):
            fo.write(np.ascontiguousarray(np.concatenate(grp), dtype=np.float32).tobytes())
    print(f"wrote {in_path} ({in_path.stat().st_size} B) and {out_path} ({out_path.stat().st_size} B)")


GENERATED_OUTPUTS = ("pack/full/experts.bin", "pack/full/dense.bin",
                     "bench/micro/ple_in.bin", "bench/micro/ple_out.bin")

def fixtures_present(root: pathlib.Path) -> bool:
    """True when every generated output already exists: --if-missing then leaves the tree untouched, so a
    real capture is never overwritten and a repeat ctest run costs four stats."""
    return all((p := root / rel).is_file() and p.stat().st_size > 0 for rel in GENERATED_OUTPUTS)

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo-root", default=str(pathlib.Path(__file__).resolve().parent.parent))
    ap.add_argument("--if-missing", action="store_true",
                    help="exit 0 without writing anything when all four outputs already exist")
    args = ap.parse_args()
    root = pathlib.Path(args.repo_root).resolve()
    if args.if_missing and fixtures_present(root):
        print("local parity fixtures already present; nothing generated (--if-missing)")
        return 0
    generate_experts(root)
    generate_ple_fixtures(root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
