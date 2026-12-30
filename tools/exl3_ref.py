#!/usr/bin/env python3
"""Numpy reference decoder for the ExLlamaV3 EXL3 mul1 weight format (include/strata/dsv41/exl3.hpp).

Used by tools/exl3_parity.py to check the vendored CPU decode kernel (src/dsv41/vendor/exl3_cpu.cpp) on a synthetic
trellis without needing torch, ExLlamaV3, or a GPU. The format:

  trellis  uint16 [k/16][n/16][16*K]   one 16x16 tile per entry, tail-biting K-bit stream (256 steps), MSB-first from
                                        little-endian uint32 words (so 8*K uint32 = 16*K uint16 per tile)
  suh      fp16   [k]                  input sign-and-scale
  svh      fp16   [n]                  output sign-and-scale
  mul1     codebook: fp16(1024 + bytesum(state * 0x83DCD12D mod 2^32) mod 2^32, read as 4 LE bytes summed) *
                     fp16(0x1eee) + fp16(0xc931)
  W' = diag(suh) Hk inner Hn diag(svh);  y = Hn(inner^T (Hk(suh * x))) * svh
  step p sits at tile row (p/8 % 4)*2 + (p&1) + 8*((p/2)&1), column p/32 + 8*((p/4)&1).

The UH CPU kernel keeps mul1 in its affine form (no fp16 rounding of the codebook value), so this module exposes both
the fp16 codebook (`mul1_table`) and the affine values (`mul1_affine`) to separate structural parity from the
declared codebook-rounding tolerance.
"""
from __future__ import annotations

import functools

import numpy as np

MUL1_MULT = 0x83DCD12D
K_INV = float(np.array([0x1EEE], dtype="<u2").view("<f2")[0])
K_BIAS = float(np.array([0xC931], dtype="<u2").view("<f2")[0])
HAD = 128
K2_VALID = tuple(range(2, 17, 2)) + (3, 5, 7)


def _perm() -> np.ndarray:
    p = np.empty(256, np.int64)
    for t in range(32):
        r0, c0 = (t % 4) * 2, t // 4
        for j, (r, c) in enumerate(((r0, c0), (r0 + 1, c0), (r0 + 8, c0), (r0 + 9, c0),
                                    (r0, c0 + 8), (r0 + 1, c0 + 8), (r0 + 8, c0 + 8), (r0 + 9, c0 + 8))):
            p[t * 8 + j] = r * 16 + c
    return p


PERM = _perm()
_INV_PERM = np.empty(256, np.intp)
_INV_PERM[PERM] = np.arange(256, dtype=np.intp)


def k2_of_words(words: int) -> int:
    if words % 8 or words // 8 not in K2_VALID:
        raise ValueError(f"a trellis tile of {words} uint16 is not a known EXL3 bitrate")
    return words // 8


def step_ends(k2: int) -> np.ndarray:
    t = np.arange(256, dtype=np.int64)
    if k2 % 2 == 0:
        return (t + 1) * (k2 // 2)
    ka = k2 // 2
    return ((t + 1) // 2) * k2 + np.where(t % 2 == 0, ka, 0)


def mul1_bytesum(states: np.ndarray) -> np.ndarray:
    x = ((states.astype(np.uint64) * MUL1_MULT) & 0xFFFFFFFF).astype("<u4")
    return x.view(np.uint8).reshape(-1, 4).sum(axis=1, dtype=np.int64)


@functools.lru_cache(maxsize=None)
def mul1_table() -> np.ndarray:
    s = mul1_bytesum(np.arange(65536, dtype=np.uint32))
    return ((1024.0 + s) * K_INV + K_BIAS).astype(np.float16)


@functools.lru_cache(maxsize=None)
def mul1_affine() -> np.ndarray:
    s = mul1_bytesum(np.arange(65536, dtype=np.uint32))
    return ((1024.0 + s) * K_INV + K_BIAS).astype(np.float64)


def tile_states(tiles: np.ndarray) -> np.ndarray:
    """uint16 [T, words] -> uint16 [T, 256] states (bit-exact scalar extraction, no bit tricks)."""
    tiles = np.ascontiguousarray(tiles).view("<u2")
    k2 = k2_of_words(tiles.shape[-1])
    w = tiles.reshape(-1, tiles.shape[-1]).view("<u4").astype(np.uint64)
    nw = w.shape[1]
    ends = step_ends(k2)
    out = np.empty((w.shape[0], 256), np.uint16)
    for t, e in enumerate(ends):
        hi = (int(e) - 1) // 32
        lo = (hi - 1) % nw
        out[:, t] = (((w[:, lo] << np.uint64(32)) | w[:, hi]) >> np.uint64((hi + 1) * 32 - int(e))) & np.uint64(0xFFFF)
    return out


def reconstruct(trellis: np.ndarray, affine: bool = False) -> np.ndarray:
    """inner matrix [k, n]: fp16 codebook values (affine=False) or the double affine form (affine=True)."""
    if trellis.ndim != 3:
        raise ValueError(f"a trellis of shape {trellis.shape}")
    kt, nt, words = trellis.shape
    k2_of_words(words)
    st = tile_states(trellis.reshape(-1, words))
    table = mul1_affine() if affine else mul1_table()
    v = table[st]
    tile = np.empty((v.shape[0], 256), dtype=v.dtype)
    tile[:, PERM] = v
    return tile.reshape(kt, nt, 16, 16).transpose(0, 2, 1, 3).reshape(kt * 16, nt * 16)


@functools.lru_cache(maxsize=4)
def hadamard(n: int = HAD) -> np.ndarray:
    h = np.ones((1, 1))
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    if h.shape[0] != n:
        raise ValueError(f"a Hadamard block of {n}")
    h = h / np.sqrt(n)
    h.setflags(write=False)
    return h


def weight(trellis: np.ndarray, suh: np.ndarray, svh: np.ndarray, affine: bool = False) -> np.ndarray:
    """W = diag(suh) Hk inner Hn diag(svh), float64 [k, n]."""
    inner = reconstruct(trellis, affine=affine).astype(np.float64)
    k, n = inner.shape
    if k % HAD or n % HAD or suh.shape != (k,) or svh.shape != (n,):
        raise ValueError(f"EXL3 matrix {k}x{n} with vectors {suh.shape}/{svh.shape}")
    h = hadamard()
    w = (h @ inner.reshape(k // HAD, HAD, n)).reshape(k, n)
    w *= suh.astype(np.float64)[:, None]
    w = (w.reshape(k, n // HAD, HAD) @ h).reshape(k, n)
    w *= svh.astype(np.float64)[None, :]
    return w


def apply(trellis: np.ndarray, suh: np.ndarray, svh: np.ndarray, x: np.ndarray, affine: bool = False) -> np.ndarray:
    """y = x @ W (float64) for a 1-D x of k inputs."""
    w = weight(trellis, suh, svh, affine=affine)
    return x.astype(np.float64) @ w
