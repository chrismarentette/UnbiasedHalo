#!/usr/bin/env python3
"""UH EXL3 pack format: pure-Python/numpy reference codec, pack reader/writer, ExLlamaV3
checkpoint converter, synthetic fixture generator and CLI.

Format specification: docs/EXL3_PACK_FORMAT.md.
Upstream EXL3 format: ExLlamaV3 (https://github.com/turboderp-org/exllamav3), MIT, pinned
v1.7.6 commit ae654789ee8e6d836c6f9ff9f9fec0200454c850.  This file is an independent
implementation of the documented format (no ExLlamaV3 source is vendored or imported).

Commands:
  verify --pack FILE [--json]
  inspect --pack FILE [--json]
  convert --checkpoint DIR --out FILE [--hidden-size N] [--json REPORT]
  decode --pack FILE --name NAME [--weight] --out OUT.f32
  fixture --out-dir DIR [--seed N]
  selftest [--keep DIR]

The C++ library/CLI (include/strata/exl3_pack.hpp, src/core/exl3_pack.cpp,
tests/core/exl3_pack_test.cpp) implements the same format; tools/test_exl3_pack.py
cross-checks both implementations and exercises negative controls.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import re
import struct
import sys
import tempfile

import numpy as np

# ------------------------------------------------------------------------------------------------
# format constants (must match include/strata/exl3_pack.hpp)
MAGIC = b"UHX3PACK"
FORMAT_VERSION = 1
HEADER_BYTES = 80
DEFAULT_ALIGNMENT = 64
DATA_BASE = 128
HADAMARD = 128
EMBED_GROUP_DIM = 256
TILE_DIM = 16
TILE_STEPS = 256

TYPE_BASE = 0xE300
TYPE_MASK = 0xE3FF
TYPE_DENSE_BF16 = 0x0001
TYPE_DENSE_F16 = 0x0002
TYPE_DENSE_F32 = 0x0003

MUL1_MULT = 0x83DCD12D
MCG_MULT = 0xCBAC1FED
THREE_INST_MUL = 89226354
THREE_INST_ADD = 64248484
MUL1_KINV_BITS = 0x1EEE
MUL1_KBIAS_BITS = 0xC931

CB_3INST = 0
CB_MCG = 1
CB_MUL1 = 2

PLACE_UNPLACED = 0
PLACE_VRAM = 1
PLACE_RAM = 2
PLACE_NVME = 3
PLACE_CPU_LANE = 4
PLACE_NAMES = {
    PLACE_UNPLACED: "unplaced",
    PLACE_VRAM: "vram",
    PLACE_RAM: "ram",
    PLACE_NVME: "nvme",
    PLACE_CPU_LANE: "cpu_lane",
}
VALID_K2 = (2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16)   # K=1..8 and half steps 1.5/2.5/3.5
EXPERT_RECORD_BYTES = 32
EXPERT_RECORD_STRUCT = struct.Struct("<QIIHHhHQ")

HEADER_STRUCT = struct.Struct("<8sIIIIQQQQQQII")

EXLLAMAV3_REPO = "https://github.com/turboderp-org/exllamav3"
EXLLAMAV3_TAG = "v1.7.6"
EXLLAMAV3_COMMIT = "ae654789ee8e6d836c6f9ff9f9fec0200454c850"
EXLLAMAV3_LICENSE = "MIT"

EXL3_INFO = {
    "tile": "16x16",
    "steps": 256,
    "hadamard": HADAMARD,
    "codebooks": {"0": "3inst", "1": "mcg", "2": "mul1"},
    "type_id": "0xE300|(cb<<5)|k2",
    "ring": "ngram_codec",
}


class PackError(Exception):
    pass


def _seg_len(s: tuple) -> int:
    if s[0] == "file":
        return int(s[3])
    if s[0] == "bytes":
        return len(s[1])
    if s[0] == "pad":
        return int(s[1])
    raise PackError(f"internal: bad segment {s!r}")


MAX_I32 = 2147483647
_SAFE_CHARS = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._+-")


def safe_aux_name(name: str) -> bool:
    """Strict safe relative sidecar path, identical to the C++ safe_aux_name."""
    if not isinstance(name, str) or not name or len(name) > 1024:
        return False
    if name.startswith("/") or name.endswith("/"):
        return False
    segs = name.split("/")
    if any(not seg or len(seg) > 255 or seg in (".", "..") for seg in segs):
        return False
    return all(all(ch in _SAFE_CHARS for ch in seg) for seg in segs)


def _is_int(v) -> bool:
    return type(v) is int


def _need_int(v, lo: int, hi: int, what: str) -> int:
    if not _is_int(v) or v < lo or v > hi:
        raise PackError(f"{what}: expected integer in [{lo}, {hi}], got {v!r}")
    return v


def _require(ok: bool, msg: str) -> None:
    if not ok:
        raise PackError(msg)


def valid_k2(k2: int) -> bool:
    return k2 in VALID_K2


def cb_k2_valid(cb: int, k2: int) -> bool:
    if not (0 <= cb <= 2 and valid_k2(k2)):
        return False
    if k2 % 2 != 0 and cb != CB_MUL1:
        return False
    return True


def exl3_type_id(cb: int, k2: int) -> int:
    _require(cb_k2_valid(cb, k2), f"bad cb/k2 ({cb}, {k2}); half steps require mul1 (cb=2)")
    return TYPE_BASE | (cb << 5) | k2


def parse_exl3_type_id(tid: int) -> tuple[int, int]:
    _require((tid & 0xFF00) == TYPE_BASE, f"not an EXL3 type id: {tid:#x}")
    cb = (tid >> 5) & 3
    k2 = tid & 31
    _require(cb_k2_valid(cb, k2), f"bad EXL3 type id: {tid:#x} (half steps require mul1)")
    _require((tid & ~(TYPE_BASE | (3 << 5) | 31)) == 0, f"bad EXL3 type id bits: {tid:#x}")
    return cb, k2


def align_up(v: int, a: int) -> int:
    return (v + a - 1) // a * a


def trellis_words16(k2: int) -> int:
    _require(valid_k2(k2), f"invalid k2 {k2}")
    return 8 * k2


def matrix_offsets(k: int, n: int, k2: int) -> tuple[int, int, int, int]:
    _require(k > 0 and n > 0 and k % HADAMARD == 0 and n % HADAMARD == 0,
             f"EXL3 matrix dims {k}x{n} must be multiples of {HADAMARD}")
    _require(valid_k2(k2), f"invalid k2 {k2}")
    suh = 0
    svh = 2 * k
    trellis = 2 * (k + n)
    total = trellis + (k // 16) * (n // 16) * 16 * k2
    return suh, svh, trellis, total


def matrix_blob_bytes(k: int, n: int, k2: int) -> int:
    return matrix_offsets(k, n, k2)[3]


def ring_words_per_row(K: int, dim: int) -> int:
    _require(1 <= K <= 8 and dim > 0 and (dim * K) % 16 == 0,
             f"bad ring K={K} dim={dim} (dim*K must be a multiple of 16)")
    return 1 + dim * K // 16


# ------------------------------------------------------------------------------------------------
# numpy EXL3 reference codec
def _f16_bits_to_f32(bits: np.ndarray) -> np.ndarray:
    return np.asarray(bits, dtype="<u2").view("<f2").astype(np.float64)


@np.errstate(over="ignore")
def codebook_f16_bits(cb: int, states: np.ndarray) -> np.ndarray:
    """Exact fp16 bit patterns (uint16 array) of an EXL3 codebook for uint16 states."""
    st = np.asarray(states, dtype=np.uint32)
    if cb == CB_MUL1:
        prod = (st * np.uint32(MUL1_MULT)).astype(np.uint32)
        bsum = ((prod & 0xFF) + ((prod >> 8) & 0xFF) + ((prod >> 16) & 0xFF) + (prod >> 24)).astype(np.uint32)
        h_bits = (np.uint32(0x6400) + bsum).astype(np.uint16)
        h = _f16_bits_to_f32(h_bits)
        k_inv = float(np.array([MUL1_KINV_BITS], dtype="<u2").view("<f2")[0])
        k_bias = float(np.array([MUL1_KBIAS_BITS], dtype="<u2").view("<f2")[0])
        return (h * k_inv + k_bias).astype(np.float16).view("<u2")
    if cb == CB_MCG:
        x = (st * np.uint32(MCG_MULT)).astype(np.uint32)
    elif cb == CB_3INST:
        x = (st * np.uint32(THREE_INST_MUL) + np.uint32(THREE_INST_ADD)).astype(np.uint32)
    else:
        raise PackError(f"invalid codebook {cb}")
    x = ((x & np.uint32(0x8FFF8FFF)) ^ np.uint32(0x3B603B60)).astype(np.uint32)
    lo = (x & 0xFFFF).astype(np.uint16)
    hi = (x >> 16).astype(np.uint16)
    val = _f16_bits_to_f32(lo) + _f16_bits_to_f32(hi)
    return val.astype(np.float16).view("<u2")


def codebook_f32(cb: int, states: np.ndarray) -> np.ndarray:
    return _f16_bits_to_f32(codebook_f16_bits(cb, states))


def _tile_step_ends(k2: int) -> np.ndarray:
    """1-based bit end positions of the 256 steps in a tile's ring (MSB-first bitstream)."""
    if k2 % 2 == 0:
        K = k2 // 2
        return (np.arange(256, dtype=np.int64) + 1) * K
    ka = k2 // 2
    t = np.arange(256, dtype=np.int64)
    # mask 0xAAAA: even step gets KA bits, odd gets KA+1 bits
    d = ka + ((0xAAAA >> (np.arange(256, dtype=np.int64) & 15)) & 1)
    return np.cumsum(d)


def _tile_perm() -> np.ndarray:
    p = np.empty(256, np.int64)
    for t in range(32):
        r0 = (t % 4) * 2
        c0 = t // 4
        for j, (r, c) in enumerate(((r0, c0), (r0 + 1, c0), (r0 + 8, c0), (r0 + 9, c0),
                                    (r0, c0 + 8), (r0 + 1, c0 + 8), (r0 + 8, c0 + 8), (r0 + 9, c0 + 8))):
            p[t * 8 + j] = r * 16 + c
    return p


PERM = _tile_perm()


def tile_step_new_bits(k2: int, p: int) -> int:
    if k2 % 2 == 0:
        return k2 // 2
    return (k2 // 2) + ((0xAAAA >> (p & 15)) & 1)


def unpack_tile_states(k2: int, words16: np.ndarray) -> np.ndarray:
    """uint16 [..., 8*k2] words -> uint16 [..., 256] states (one row per tile)."""
    _require(valid_k2(k2), f"invalid k2 {k2}")
    w16 = np.ascontiguousarray(np.asarray(words16, dtype="<u2"))
    words = w16.shape[-1]
    _require(words == 8 * k2, f"tile has {words} words, expected {8 * k2}")
    tiles = w16.reshape(-1, words)
    w = np.ascontiguousarray(tiles).view("<u4").astype(np.uint64)
    nw = w.shape[1]
    ends = _tile_step_ends(k2)
    out = np.empty((w.shape[0], 256), dtype=np.uint16)
    for p, e in enumerate(ends.tolist()):
        hi = (e - 1) // 32
        lo = (hi - 1) % nw
        sh = (hi + 1) * 32 - e
        out[:, p] = (((w[:, lo] << np.uint64(32)) | w[:, hi]) >> np.uint64(sh)) & np.uint64(0xFFFF)
    return out.reshape(w16.shape[:-1] + (256,))


def pack_tile_states(k2: int, states: np.ndarray) -> np.ndarray:
    """uint16 [..., 256] states -> uint16 [..., 8*k2] tile words (MSB-first stream)."""
    _require(valid_k2(k2), f"invalid k2 {k2}")
    st = np.asarray(states, dtype=np.uint16)
    _require(st.shape[-1] == 256, f"states last dim {st.shape[-1]} != 256")
    flat = st.reshape(-1, 256)
    nw = 4 * k2
    ring_bits = nw * 32
    bits_out = np.zeros((flat.shape[0], ring_bits), dtype=np.uint8)
    pos = 0
    for p in range(256):
        d = tile_step_new_bits(k2, p)
        v = flat[:, p].astype(np.uint32) & ((1 << d) - 1)
        for b in range(d - 1, -1, -1):
            bits_out[:, pos % ring_bits] = ((v >> b) & 1).astype(np.uint8)
            pos += 1
    _require(pos == ring_bits, "tile bit accounting mismatch")
    # pack MSB-first into little-endian uint32 words
    bits3 = bits_out.reshape(flat.shape[0], nw, 32)
    shifts = np.arange(31, -1, -1, dtype=np.uint32)
    words32 = (bits3.astype(np.uint32) << shifts).sum(axis=2, dtype=np.uint32)
    u16 = np.empty((flat.shape[0], nw * 2), dtype="<u2")
    u16[:, 0::2] = (words32 & 0xFFFF).astype(np.uint16)
    u16[:, 1::2] = (words32 >> 16).astype(np.uint16)
    return u16.reshape(st.shape[:-1] + (8 * k2,))


def unpack_ring_states(K: int, dim: int, row_words: np.ndarray) -> np.ndarray:
    """uint16 [..., 1+dim*K/16] ring rows -> uint16 [..., dim] states (ngram_codec convention)."""
    _require(ring_words_per_row(K, dim) > 0, "bad ring geometry")
    w = np.asarray(row_words, dtype="<u2")
    _require(w.shape[-1] == 1 + dim * K // 16, f"ring row has {w.shape[-1]} words")
    n = int(np.prod(w.shape[:-1], dtype=np.int64)) if w.ndim > 1 else 1
    rows = w.reshape(n, w.shape[-1])
    stream = rows[:, 1:].astype(np.uint32)
    words = stream.shape[1]
    states = np.zeros((n, dim), dtype=np.uint16)
    for m in range(16):
        # state bit m of element i = stream bit at pos*K + m%K, pos = i - m//K mod dim
        j = m // K
        b = m % K
        idx = (np.arange(dim, dtype=np.int64) - j) % dim
        sb = idx * K + b
        wi = sb >> 4
        bit = (stream[:, wi] >> (sb & 15).astype(np.uint32)) & 1
        states |= (bit.astype(np.uint16) << m)
    return states.reshape(w.shape[:-1] + (dim,))


def pack_ring_states(K: int, dim: int, states: np.ndarray, scale_f16_bits: int | np.ndarray) -> np.ndarray:
    """uint16 states [..., dim] -> uint16 ring rows [..., 1+dim*K/16]."""
    _require(1 <= K <= 8 and dim > 0 and (dim * K) % 16 == 0, f"bad ring K={K} dim={dim}")
    st = np.asarray(states, dtype=np.uint16)
    _require(st.shape[-1] == dim, "states width mismatch")
    flat = st.reshape(-1, dim)
    words = dim * K // 16
    out = np.zeros((flat.shape[0], 1 + words), dtype="<u2")
    sc = np.broadcast_to(np.asarray(scale_f16_bits, dtype=np.uint16), (flat.shape[0],))
    out[:, 0] = sc
    for b in range(K):
        bits = ((flat.astype(np.uint32) >> b) & 1).astype(np.uint16)   # symbol bit b of each position
        pos = np.arange(dim, dtype=np.int64) * K + b
        wi = pos >> 4
        bi = (pos & 15).astype(np.uint16)
        # accumulate into words (all positions distinct, no collision)
        flat_target = np.arange(flat.shape[0], dtype=np.int64)[:, None]
        np.add.at(out, (flat_target, 1 + wi[None, :]), (bits << bi[None, :]))
    return out.reshape(st.shape[:-1] + (1 + words,))


def _hadamard_matrix(n: int) -> np.ndarray:
    h = np.ones((1, 1), dtype=np.float64)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    _require(h.shape[0] == n, f"bad Hadamard size {n}")
    return h / math.sqrt(n)


_HAD_CACHE: dict[int, np.ndarray] = {}


def hadamard_matrix(n: int) -> np.ndarray:
    if n not in _HAD_CACHE:
        _HAD_CACHE[n] = _hadamard_matrix(n)
    return _HAD_CACHE[n]


def hadamard_rotate(x: np.ndarray) -> np.ndarray:
    """Orthonormal Walsh-Hadamard over the last dim (float64)."""
    n = x.shape[-1]
    h = hadamard_matrix(n)
    return np.matmul(x.reshape(-1, n).astype(np.float64), h.T).reshape(x.shape)


def decode_matrix_inner_f16(k: int, n: int, k2: int, cb: int, blob: bytes | np.ndarray) -> np.ndarray:
    """Decodes an EXL3 matrix blob to uint16 fp16 bits [k, n] (rotated inner basis)."""
    _require(k > 0 and n > 0 and k % HADAMARD == 0 and n % HADAMARD == 0, "bad matrix dims")
    _require(cb_k2_valid(cb, k2), "bad matrix type (half steps require mul1)")
    b = np.frombuffer(blob, dtype=np.uint8) if not isinstance(blob, np.ndarray) else blob
    _require(b.size == matrix_blob_bytes(k, n, k2), "matrix blob size mismatch")
    tr_off = matrix_offsets(k, n, k2)[2]
    kt, nt = k // 16, n // 16
    words = 8 * k2
    tr = b[tr_off:].view("<u2").reshape(kt, nt, words)
    states = unpack_tile_states(k2, tr)   # [kt, nt, 256] (step order)
    vals = codebook_f16_bits(cb, states).reshape(kt, nt, 256)
    tile = np.empty_like(vals)
    tile[:, :, PERM] = vals   # tile[..., r*16+c] = value of step p with PERM[p]=r*16+c
    return tile.reshape(kt, nt, 16, 16).transpose(0, 2, 1, 3).reshape(k, n)


def decode_matrix_inner_f32(k: int, n: int, k2: int, cb: int, blob: bytes | np.ndarray) -> np.ndarray:
    bits = decode_matrix_inner_f16(k, n, k2, cb, blob)
    return bits.view("<f2").astype(np.float64)


def decode_matrix_weight_f32(k: int, n: int, k2: int, cb: int, blob: bytes | np.ndarray) -> np.ndarray:
    """W = diag(suh) Hk inner Hn diag(svh), float64 [k, n]."""
    b = np.frombuffer(blob, dtype=np.uint8) if not isinstance(blob, np.ndarray) else blob
    suh_off, svh_off, _, _ = matrix_offsets(k, n, k2)
    inner = decode_matrix_inner_f32(k, n, k2, cb, b)
    suh = b[suh_off:suh_off + 2 * k].copy().view("<f2").astype(np.float64)
    svh = b[svh_off:svh_off + 2 * n].copy().view("<f2").astype(np.float64)
    h = hadamard_matrix(HADAMARD)
    w = (h @ inner.reshape(k // HADAMARD, HADAMARD, n)).reshape(k, n)
    w = w * suh[:, None]
    w = (w.reshape(k, n // HADAMARD, HADAMARD) @ h).reshape(k, n)
    w = w * svh[None, :]
    return w


# ------------------------------------------------------------------------------------------------
# minimal safetensors reader
class SafeTensors:
    """Header reader + targeted byte slices of a safetensors file (no torch/safetensors dependency)."""

    def __init__(self, path: pathlib.Path):
        self.path = pathlib.Path(path)
        self.size = self.path.stat().st_size
        with open(self.path, "rb") as f:
            raw = f.read(8)
            if len(raw) != 8:
                raise PackError(f"{path}: truncated safetensors header length")
            hlen = struct.unpack("<Q", raw)[0]
            _require(8 + hlen <= self.size, f"{path}: header length past EOF")
            hj = f.read(hlen)
        try:
            header = json.loads(hj.decode("utf-8"))
        except Exception as e:
            raise PackError(f"{path}: bad safetensors header: {e}") from e
        _require(isinstance(header, dict), f"{path}: safetensors header not an object")
        self.metadata = header.pop("__metadata__", {}) or {}
        self.data_base = 8 + hlen
        self.tensors: dict[str, dict] = {}
        for name, info in header.items():
            _require(isinstance(info, dict), f"{path}: bad tensor entry {name}")
            dtype = info.get("dtype")
            shape = info.get("shape")
            offs = info.get("data_offsets")
            _require(isinstance(dtype, str) and isinstance(shape, list) and
                     isinstance(offs, list) and len(offs) == 2, f"{path}: malformed entry {name}")
            a, b = int(offs[0]), int(offs[1])
            _require(0 <= a <= b and self.data_base + b <= self.size,
                     f"{path}: tensor {name} data offsets out of range")
            self.tensors[name] = {
                "dtype": dtype,
                "shape": [int(x) for x in shape],
                "offset": self.data_base + a,
                "bytes": b - a,
            }

    def get(self, name: str) -> dict:
        _require(name in self.tensors, f"{self.path}: missing tensor {name}")
        return self.tensors[name]

    def read(self, name: str) -> np.ndarray:
        info = self.get(name)
        dt = dtype_np(info["dtype"])
        raw = self.read_bytes(name)
        return np.frombuffer(raw, dtype=dt).reshape(info["shape"])

    def read_bytes(self, name: str) -> bytes:
        info = self.get(name)
        with open(self.path, "rb") as f:
            f.seek(info["offset"])
            raw = f.read(info["bytes"])
        _require(len(raw) == info["bytes"], f"{name}: short read")
        return raw

    def slice_ref(self, name: str) -> tuple:
        info = self.get(name)
        return ("file", str(self.path), info["offset"], info["bytes"])


DTYPE_NP = {"F16": "<f2", "BF16": None, "F32": "<f4", "F64": "<f8", "I16": "<i2", "U16": "<u2",
            "I32": "<i4", "U32": "<u4", "I64": "<i8", "U64": "<u8", "I8": "i1", "U8": "u1"}
DTYPE_SIZE = {"F16": 2, "BF16": 2, "F32": 4, "F64": 8, "I16": 2, "U16": 2, "I32": 4, "U32": 4,
              "I64": 8, "U64": 8, "I8": 1, "U8": 1}


def dtype_np(dt: str):
    _require(dt in DTYPE_NP and DTYPE_NP[dt] is not None, f"unsupported numpy dtype {dt}")
    return DTYPE_NP[dt]


def write_safetensors(path: pathlib.Path, tensors: list[tuple[str, str, list[int], bytes]],
                      metadata: dict[str, str] | None = None) -> None:
    """Deterministic synthetic safetensors writer for tests/fixtures."""
    header: dict[str, object] = {}
    if metadata:
        header["__metadata__"] = dict(metadata)
    off = 0
    payloads = []
    for name, dtype, shape, raw in tensors:
        _require(len(raw) == int(np.prod(shape, dtype=np.int64)) * DTYPE_SIZE[dtype]
                 if shape else len(raw) == DTYPE_SIZE[dtype], f"{name}: raw bytes vs shape mismatch")
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [off, off + len(raw)]}
        off += len(raw)
        payloads.append(raw)
    hb = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for p in payloads:
            f.write(p)


# ------------------------------------------------------------------------------------------------
# pack builder / writer (same container layout as src/core/exl3_pack.cpp)
class PackBuilder:
    def __init__(self):
        self._cursor = 0
        self._chunks: list[tuple] = []   # ('bytes', b) | ('file', path, off, n) | ('pad', n)
        self.model_config: dict | None = None
        self.source: dict | None = None
        self.matrices: list[dict] = []
        self.dense: list[dict] = []
        self.token_embeddings: list[dict] = []
        self.ngram_tables: list[dict] = []
        self.expert_layers: list[dict] = []
        self.aux_files: list[dict] = []
        self._used_types: set[tuple[int, int]] = set()
        self._tensor_names: set[str] = set()
        self._aux_names: set[str] = set()
        self._expert_layers: set[int] = set()

    def _claim_name(self, name: str, what: str) -> None:
        _require(isinstance(name, str) and name, f"writer: empty {what} name")
        _require(name not in self._tensor_names, f"writer: duplicate tensor name '{name}' ({what})")
        self._tensor_names.add(name)

    # -- low-level data placement
    def _add_segments(self, segments: list[tuple], total_bytes: int) -> int:
        n = sum(_seg_len(s) for s in segments)
        _require(n == total_bytes, f"segment bytes {n} != declared {total_bytes}")
        rel = align_up(self._cursor, DEFAULT_ALIGNMENT)
        if rel > self._cursor:
            self._chunks.append(("pad", rel - self._cursor))
        self._chunks.extend(segments)
        self._cursor = rel + total_bytes
        return DATA_BASE + rel

    def _add_bytes(self, data: bytes) -> int:
        return self._add_segments([("bytes", bytes(data))], len(data))

    def _add_span(self, segments: list[tuple]) -> int:
        return self._add_segments(segments, sum(_seg_len(s) for s in segments))

    # -- high-level entries
    def add_matrix_blob(self, name: str, k: int, n: int, k2: int, cb: int, suh_bytes: bytes,
                        svh_bytes: bytes, trellis_segments: list[tuple], placement: int = 0,
                        bias_bytes: bytes | None = None) -> None:
        self._claim_name(name, "matrix")
        _require(k > 0 and n > 0 and k % HADAMARD == 0 and n % HADAMARD == 0, f"{name}: bad dims {k}x{n}")
        _require(cb_k2_valid(cb, k2), f"{name}: bad k2/cb (half steps require mul1)")
        total = matrix_blob_bytes(k, n, k2)
        _require(len(suh_bytes) == 2 * k and len(svh_bytes) == 2 * n, f"{name}: suh/svh size mismatch")
        trellis_bytes = total - 2 * (k + n)
        tlen = sum(_seg_len(s) for s in trellis_segments)
        _require(tlen == trellis_bytes, f"{name}: trellis bytes {tlen} != {trellis_bytes}")
        _require(placement in PLACE_NAMES, f"{name}: bad placement {placement}")
        segments: list[tuple] = [("bytes", suh_bytes), ("bytes", svh_bytes)] + [
            s for s in trellis_segments if not (s[0] == "pad" and s[1] == 0)]
        off = self._add_segments(segments, total)
        entry = {
            "name": name, "kind": "exl3_matrix", "k": k, "n": n,
            "K": (k2 // 2) if k2 % 2 == 0 else k2 / 2.0,
            "k2": k2, "cb": cb, "type_id": exl3_type_id(cb, k2),
            "blob_offset": off, "blob_bytes": total, "placement": placement,
        }
        if bias_bytes is not None:
            _require(len(bias_bytes) == 2 * n, f"{name}: bias size mismatch")
            boff = self._add_bytes(bias_bytes)
            entry["bias_offset"] = boff
            entry["bias_bytes"] = len(bias_bytes)
        else:
            entry["bias_offset"] = 0
            entry["bias_bytes"] = 0
        self.matrices.append(entry)
        self._used_types.add((cb, k2))

    def add_matrix(self, name: str, k: int, n: int, k2: int, cb: int, suh_bits: np.ndarray,
                   svh_bits: np.ndarray, trellis_words: np.ndarray, placement: int = 0,
                   bias_f16: bytes | None = None) -> None:
        suh = np.asarray(suh_bits, dtype="<u2").tobytes()
        svh = np.asarray(svh_bits, dtype="<u2").tobytes()
        tr = np.asarray(trellis_words, dtype="<u2").tobytes()
        self.add_matrix_blob(name, k, n, k2, cb, suh, svh, [("bytes", tr)], placement, bias_f16)

    def add_dense(self, name: str, dtype: str, shape: list[int], data: bytes | None = None,
                  segments: list[tuple] | None = None, placement: int = 0) -> None:
        self._claim_name(name, "dense")
        _require(isinstance(dtype, str) and dtype, f"{name}: missing dtype")
        _require(placement in PLACE_NAMES, f"{name}: bad placement")
        _require(isinstance(shape, list) and all(_is_int(d) and 0 <= d <= MAX_I32 for d in shape),
                 f"{name}: bad shape")
        eb = None
        elems = 1
        if shape:
            _require(all(d > 0 for d in shape), f"{name}: non-positive shape dim")
            for d in shape:
                elems *= d
            eb = {"F16": 2, "BF16": 2, "F32": 4}.get(dtype)
        if segments is None:
            _require(data is not None, f"{name}: dense data missing")
            segments = [("bytes", bytes(data))]
        total = sum(_seg_len(s) for s in segments)
        if shape and eb is not None:
            _require(elems * eb == total, f"{name}: shape*dtype size does not match bytes")
        off = self._add_segments(segments, total)
        rows = shape[0] if len(shape) >= 1 else 0
        cols = shape[1] if len(shape) >= 2 else 0
        entry = {
            "name": name, "kind": "dense", "dtype": dtype, "rows": rows, "cols": cols,
            "blob_offset": off, "blob_bytes": total, "placement": placement,
        }
        if shape:
            entry["shape"] = list(shape)
        self.dense.append(entry)

    def add_token_embedding_blob(self, name: str, rows: int, dim: int, K: int, groups: int,
                                 row_segments: list[tuple], row_bytes: int,
                                 signs_bytes: bytes, swappable: bool = True, placement: int = 0) -> None:
        self._claim_name(name, "token embedding")
        _require(1 <= K <= 8 and rows > 0 and dim > 0, f"{name}: bad token embedding")
        _require(groups == (dim + EMBED_GROUP_DIM - 1) // EMBED_GROUP_DIM, f"{name}: groups mismatch")
        ring_words = 1 + 16 * K
        row_words = groups * ring_words
        _require(row_bytes == row_words * 2, f"{name}: row_bytes mismatch")
        _require(len(signs_bytes) == groups * EMBED_GROUP_DIM * 2, f"{name}: signs size mismatch")
        _require(placement in PLACE_NAMES, f"{name}: bad placement")
        roff = self._add_segments(row_segments, rows * row_bytes)
        soff = self._add_bytes(signs_bytes)
        self.token_embeddings.append({
            "name": name, "kind": "exl3_token_embedding", "rows": rows, "dim": dim, "K": K,
            "k2": 2 * K, "groups": groups, "row_words": row_words,
            "row_offset": roff, "row_bytes": row_bytes,
            "signs_offset": soff, "signs_bytes": len(signs_bytes),
            "swappable": bool(swappable), "placement": placement,
        })
        self._used_types.add((CB_MUL1, 2 * K))

    def add_ngram_table_blob(self, name: str, rows: int, dim: int, K: int, row_segments: list[tuple],
                             row_bytes: int, head_bias_bytes: bytes, head_offsets: list[int],
                             head_vocab_sizes: list[int], layer_multipliers: list[int],
                             num_heads: int, hash_obj: dict | None = None, swappable: bool = True,
                             placement: int = 0) -> None:
        self._claim_name(name, "ngram table")
        if hash_obj is not None:
            _require(isinstance(hash_obj, dict), f"{name}: hash must be object")
            if "codebook" in hash_obj:
                _require(hash_obj["codebook"] == "mul1",
                         f"{name}: ngram hash codebook must be 'mul1' in pack v1")
        _require(1 <= K <= 8 and rows > 0 and dim > 0 and (dim * K) % 16 == 0,
                 f"{name}: bad ngram shape/K")
        row_words = 1 + dim * K // 16
        _require(row_bytes == row_words * 2, f"{name}: row_bytes mismatch")
        _require(num_heads > 0 and len(head_offsets) == num_heads and len(head_vocab_sizes) == num_heads,
                 f"{name}: head aux length mismatch")
        _require(len(head_bias_bytes) == num_heads * dim * 2, f"{name}: head_bias size mismatch")
        _require(len(layer_multipliers) > 0, f"{name}: layer_multipliers empty")
        _require(placement in PLACE_NAMES, f"{name}: bad placement")
        roff = self._add_segments(row_segments, rows * row_bytes)
        hboff = self._add_bytes(head_bias_bytes)
        hoo = self._add_bytes(b"".join(struct.pack("<q", int(v)) for v in head_offsets))
        hvo = self._add_bytes(b"".join(struct.pack("<q", int(v)) for v in head_vocab_sizes))
        lmo = self._add_bytes(b"".join(struct.pack("<q", int(v)) for v in layer_multipliers))
        self.ngram_tables.append({
            "name": name, "kind": "exl3_ngram_table", "rows": rows, "dim": dim, "K": K,
            "k2": 2 * K, "row_words": row_words,
            "row_offset": roff, "row_bytes": row_bytes, "num_heads": num_heads,
            "head_bias_offset": hboff, "head_bias_bytes": len(head_bias_bytes),
            "head_offsets_offset": hoo, "head_offsets_bytes": 8 * num_heads,
            "head_vocab_sizes_offset": hvo, "head_vocab_sizes_bytes": 8 * num_heads,
            "layer_multipliers_offset": lmo, "layer_multipliers_bytes": 8 * len(layer_multipliers),
            "swappable": bool(swappable), "placement": placement,
            **({"hash": hash_obj} if hash_obj is not None else {}),
        })
        self._used_types.add((CB_MUL1, 2 * K))

    def add_expert_layer_blob(self, layer: int, name: str, n_embd: int, n_ff: int,
                              experts: list[dict]) -> None:
        """experts[e] = {"placement": int, "gu_type": (cb,k2), "d_type": (cb,k2),
                         "gate_suh","gate_svh","gate_trellis_segments", ...}"""
        _require(isinstance(layer, int) and 0 <= layer <= MAX_I32 and name and
                 n_embd > 0 and n_ff > 0 and n_embd % HADAMARD == 0 and n_ff % HADAMARD == 0,
                 f"bad expert layer {name}")
        _require(layer not in self._expert_layers, f"duplicate expert layer {layer}")
        self._expert_layers.add(layer)
        _require(len(experts) > 0, f"{name}: no experts")
        records = bytearray()
        for ei, ex in enumerate(experts):
            pfx = f"{name}.{ei}"
            gcb, gk2 = ex["gu_type"]
            dcb, dk2 = ex["d_type"]
            _require(cb_k2_valid(gcb, gk2) and cb_k2_valid(dcb, dk2),
                     f"{pfx}: bad types (half steps require mul1)")
            _require(ex.get("placement", 0) in PLACE_NAMES, f"{pfx}: bad placement")
            gate_bytes = matrix_blob_bytes(n_embd, n_ff, gk2)
            up_bytes = gate_bytes
            down_bytes = matrix_blob_bytes(n_ff, n_embd, dk2)
            suh_sz_g, svh_sz_g = 2 * n_embd, 2 * n_ff
            suh_sz_d, svh_sz_d = 2 * n_ff, 2 * n_embd
            for role, suh_sz, svh_sz in (("gate", suh_sz_g, svh_sz_g), ("up", suh_sz_g, svh_sz_g),
                                         ("down", suh_sz_d, svh_sz_d)):
                _require(len(ex[f"{role}_suh"]) == suh_sz and len(ex[f"{role}_svh"]) == svh_sz,
                         f"{pfx}.{role}: suh/svh size mismatch")
                tbytes = matrix_blob_bytes(n_embd, n_ff, gk2) if role != "down" else down_bytes
                seg = ex[f"{role}_trellis_segments"]
                tlen = sum(_seg_len(s) for s in seg)
                _require(tlen == tbytes - suh_sz - svh_sz, f"{pfx}.{role}: trellis bytes mismatch")
            up_rel = align_up(gate_bytes, 64)
            down_rel = up_rel + align_up(up_bytes, 64)
            blob_total = down_rel + down_bytes
            segments: list[tuple] = [("bytes", ex["gate_suh"]), ("bytes", ex["gate_svh"])] + \
                list(ex["gate_trellis_segments"])
            if up_rel > gate_bytes:
                segments.append(("pad", up_rel - gate_bytes))
            segments += [("bytes", ex["up_suh"]), ("bytes", ex["up_svh"])] + \
                list(ex["up_trellis_segments"])
            pad2 = (up_rel + up_bytes) - (up_rel + up_bytes)  # zero
            if down_rel > up_rel + up_bytes:
                segments.append(("pad", down_rel - (up_rel + up_bytes)))
            segments += [("bytes", ex["down_suh"]), ("bytes", ex["down_svh"])] + \
                list(ex["down_trellis_segments"])
            _ = pad2
            off = self._add_segments(segments, blob_total)
            rec = EXPERT_RECORD_STRUCT.pack(
                off, blob_total, down_rel, exl3_type_id(gcb, gk2), exl3_type_id(dcb, dk2),
                int(ex.get("placement", 0)), 0, 0)
            _require(len(rec) == EXPERT_RECORD_BYTES, "record size")
            records.extend(rec)
            self._used_types.add((gcb, gk2))
            self._used_types.add((dcb, dk2))
        self.expert_layers.append({
            "layer": layer, "name": name, "n_embd": n_embd, "n_ff": n_ff,
            "n_experts": len(experts), "records": bytes(records),
        })

    def add_aux_file(self, name: str, data: bytes) -> None:
        _require(safe_aux_name(name), f"unsafe aux file name '{name}'")
        _require(name not in self._aux_names, f"duplicate aux file name '{name}'")
        self._aux_names.add(name)
        off = self._add_bytes(data)
        self.aux_files.append({"name": name, "blob_offset": off, "blob_bytes": len(data)})

    # -- finalize
    def build_manifest(self, table_offsets: list[int]) -> tuple[dict, bytes]:
        # C++ writer order: matrices, dense, token embeddings, ngram tables (each name-sorted)
        tensors: list[dict] = []
        tensors.extend(sorted(self.matrices, key=lambda x: x["name"]))
        tensors.extend(sorted(self.dense, key=lambda x: x["name"]))
        tensors.extend(sorted(self.token_embeddings, key=lambda x: x["name"]))
        tensors.extend(sorted(self.ngram_tables, key=lambda x: x["name"]))
        manifest: dict = {
            "format": "uh-exl3-pack",
            "version": FORMAT_VERSION,
            "exl3": EXL3_INFO,
            "tensors": tensors,
        }
        if self.model_config is not None:
            manifest["model_config"] = self.model_config
        if self.source is not None:
            manifest["source"] = self.source
        if self.aux_files:
            manifest["files"] = sorted(self.aux_files, key=lambda x: x["name"])
        # expert layout meta
        layouts = []
        table_off = table_offsets[0] if table_offsets else 0
        table_bytes_all = bytearray()
        for i, lay in enumerate(sorted(self.expert_layers, key=lambda x: x["layer"])):
            rec = lay["records"]
            layouts.append({
                "layer": lay["layer"], "name": lay["name"], "n_experts": lay["n_experts"],
                "n_embd": lay["n_embd"], "n_ff": lay["n_ff"],
                "roles": [
                    {"role": "gate", "k": lay["n_embd"], "n": lay["n_ff"], "type_source": "gu_type"},
                    {"role": "up", "k": lay["n_embd"], "n": lay["n_ff"], "type_source": "gu_type"},
                    {"role": "down", "k": lay["n_ff"], "n": lay["n_embd"], "type_source": "d_type"},
                ],
                "record_bytes": EXPERT_RECORD_BYTES,
                "table_offset": table_off,
                "table_bytes": len(rec),
                "placement_default": 0,
            })
            table_off += len(rec)
            table_bytes_all.extend(rec)
        if layouts:
            manifest["expert_layouts"] = layouts
        # types sorted by id
        types = []
        for cb, k2 in sorted(self._used_types, key=lambda t: exl3_type_id(t[0], t[1])):
            types.append({
                "id": exl3_type_id(cb, k2), "codec": "exl3", "cb": cb, "k2": k2,
                "K": (k2 // 2) if k2 % 2 == 0 else k2 / 2.0,
                "name": f"exl3_k{(k2 / 2):g}_cb{cb}",
            })
        manifest["types"] = types
        return manifest, bytes(table_bytes_all)

    def write(self, path: pathlib.Path) -> dict:
        path = pathlib.Path(path)
        tables_offset = align_up(DATA_BASE + self._cursor, 8)
        # table offsets list starts at tables_offset
        manifest, tables_bytes = self.build_manifest([tables_offset])
        # recompute layouts table offsets sequentially (build_manifest assigned them)
        if "expert_layouts" in manifest:
            cur = tables_offset
            for lay in manifest["expert_layouts"]:
                lay["table_offset"] = cur
                cur += lay["table_bytes"]
        manifest_bytes = json.dumps(manifest, sort_keys=True, separators=(",", ":"),
                                    ensure_ascii=False).encode("utf-8")
        manifest_offset = align_up(tables_offset + len(tables_bytes), 8)
        file_bytes = manifest_offset + len(manifest_bytes)
        header = HEADER_STRUCT.pack(
            MAGIC, FORMAT_VERSION, HEADER_BYTES, 0, 0,
            manifest_offset, len(manifest_bytes), tables_offset, len(tables_bytes),
            DATA_BASE, file_bytes, DEFAULT_ALIGNMENT, 0)
        _require(len(header) == HEADER_BYTES, "header size")
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as out:
            out.write(header)
            _pad_to(out, DATA_BASE)
            for ch in self._chunks:
                if ch[0] == "pad":
                    _write_pad(out, ch[1])
                elif ch[0] == "bytes":
                    out.write(ch[1])
                elif ch[0] == "file":
                    _copy_slice(out, ch[1], ch[2], ch[3])
                else:
                    raise PackError("internal: bad chunk")
            _pad_to(out, tables_offset)
            out.write(tables_bytes)
            _pad_to(out, manifest_offset)
            out.write(manifest_bytes)
            pos = out.tell()
        _require(pos == file_bytes, f"pack size {pos} != header {file_bytes}")
        return manifest


def _write_pad(f, n: int) -> None:
    if n <= 0:
        return
    f.write(b"\0" * n)


def _pad_to(f, target: int) -> None:
    cur = f.tell()
    if cur > target:
        raise PackError(f"internal: stream position {cur} past section target {target}")
    _write_pad(f, target - cur)


def _copy_slice(out, src: str, offset: int, length: int, chunk: int = 8 << 20) -> None:
    with open(src, "rb") as f:
        f.seek(offset)
        left = length
        while left > 0:
            b = f.read(min(chunk, left))
            _require(b, f"short read copying {src}")
            out.write(b)
            left -= len(b)


# ------------------------------------------------------------------------------------------------
# pack reader / validator (structural validation mirrors C++ PackReader)
class PackFile:
    def __init__(self, path: pathlib.Path, validate: bool = True):
        self.path = pathlib.Path(path)
        self.size = self.path.stat().st_size
        _require(self.size >= HEADER_BYTES, "pack shorter than header")
        with open(self.path, "rb") as f:
            hdr = f.read(HEADER_BYTES)
            (self.magic, self.version, self.header_bytes, self.flags, self.reserved0,
             self.manifest_offset, self.manifest_bytes, self.tables_offset, self.tables_bytes,
             self.data_offset, self.file_bytes, self.alignment, self.reserved1) = HEADER_STRUCT.unpack(hdr)
            _require(self.magic == MAGIC, "pack: bad magic")
            _require(self.version == FORMAT_VERSION, "pack: unsupported format version")
            _require(self.header_bytes == HEADER_BYTES, "pack: bad header_bytes")
            _require(self.flags == 0, "pack: unsupported header flags")
            _require(self.reserved0 == 0 and self.reserved1 == 0,
                     "pack: header reserved field is non-zero")
            _require(self.alignment >= 16 and self.alignment <= (1 << 20) and
                     (self.alignment & (self.alignment - 1)) == 0, "pack: bad alignment")
            _require(self.file_bytes == self.size, "pack: file size != header file_bytes")
            _require(self.data_offset >= HEADER_BYTES and self.data_offset % self.alignment == 0,
                     "pack: bad data_offset")
            for name, off, n in (("manifest", self.manifest_offset, self.manifest_bytes),
                                 ("tables", self.tables_offset, self.tables_bytes)):
                _require(off >= HEADER_BYTES and off <= self.size and n <= self.size - off,
                         f"pack: {name} range past EOF")
            if self.manifest_bytes and self.tables_bytes:
                _require(not (self.manifest_offset < self.tables_offset + self.tables_bytes and
                              self.tables_offset < self.manifest_offset + self.manifest_bytes),
                         "pack: manifest/tables overlap")
            f.seek(self.manifest_offset)
            self.raw_manifest = f.read(self.manifest_bytes).decode("utf-8")
        try:
            self.manifest = json.loads(self.raw_manifest)
        except Exception as e:
            raise PackError(f"manifest: invalid JSON: {e}") from e
        _require(isinstance(self.manifest, dict), "manifest: root not object")
        _require(self.manifest.get("format") == "uh-exl3-pack" and
                 isinstance(self.manifest.get("format"), str) and
                 _is_int(self.manifest.get("version")) and
                 self.manifest.get("version") == FORMAT_VERSION,
                 "manifest: format/version mismatch")
        mc = self.manifest.get("model_config")
        _require(mc is None or isinstance(mc, dict), "manifest: model_config is not an object")
        self.model_config = mc
        self.tensors: dict[str, dict] = {}
        self.matrices: dict[str, dict] = {}
        self.dense: dict[str, dict] = {}
        self.embeddings: dict[str, dict] = {}
        self.expert_layouts: list[dict] = []
        self.aux_files: list[dict] = []
        self.matrix_list: list[dict] = []
        self.embedding_list: list[dict] = []
        self._parse_tensors()
        self._parse_files()
        self._parse_experts()
        # duplicate names across categories
        names = set()
        for category in ("matrices", "dense", "embeddings"):
            for n in getattr(self, category):
                _require(n not in names, f"duplicate tensor name {n}")
                names.add(n)

    def _range_ok(self, off: int, n: int, what: str, need_data: bool = True) -> None:
        _require(isinstance(off, int) and isinstance(n, int) and n >= 0, f"{what}: bad offset/size")
        if need_data:
            _require(off >= self.data_offset, f"{what}: offset before data section")
        _require(off >= 0 and off <= self.size and n <= self.size - off, f"{what}: range past EOF")

    def _parse_tensors(self) -> None:
        arr = self.manifest.get("tensors")
        _require(isinstance(arr, list), "manifest: missing tensors array")
        seen_all: set[str] = set()
        for t in arr:
            _require(isinstance(t, dict), "manifest: tensor entry not object")
            name, kind = t.get("name"), t.get("kind")
            _require(isinstance(name, str) and name and isinstance(kind, str), "manifest: bad tensor")
            if name in seen_all:
                raise PackError(f"duplicate tensor name '{name}'")
            seen_all.add(name)
            if kind == "exl3_matrix":
                for key in ("k", "n", "k2", "cb", "type_id", "blob_offset", "blob_bytes", "placement"):
                    _require(_is_int(t.get(key)), f"{name}: missing/invalid {key}")
                k = _need_int(t["k"], 1, MAX_I32, f"{name}.k")
                n = _need_int(t["n"], 1, MAX_I32, f"{name}.n")
                k2 = _need_int(t["k2"], 0, 32, f"{name}.k2")
                cb = _need_int(t["cb"], 0, 2, f"{name}.cb")
                tid = _need_int(t["type_id"], 0, 65535, f"{name}.type_id")
                _require(k % HADAMARD == 0 and n % HADAMARD == 0,
                         f"{name}: k/n must be positive multiples of 128")
                _require(cb_k2_valid(cb, k2), f"{name}: bad k2/cb (half steps require mul1)")
                _require(tid == exl3_type_id(cb, k2), f"{name}: type_id mismatch")
                _require(t["placement"] in PLACE_NAMES, f"{name}: bad placement")
                _require(_is_int(t["blob_offset"]) and t["blob_offset"] >= 0 and
                         _is_int(t["blob_bytes"]) and t["blob_bytes"] >= 0,
                         f"{name}: bad blob offset/bytes")
                _require(t["blob_bytes"] == matrix_blob_bytes(k, n, k2), f"{name}: blob_bytes mismatch")
                self._range_ok(t["blob_offset"], t["blob_bytes"], f"{name}")
                bias_off, bias_bytes = t.get("bias_offset", 0), t.get("bias_bytes", 0)
                _require(_is_int(bias_off) and bias_off >= 0 and _is_int(bias_bytes) and bias_bytes >= 0,
                         f"{name}: bad bias offset/bytes")
                if bias_bytes:
                    _require(bias_bytes == 2 * n, f"{name}: bias_bytes != 2*n")
                    self._range_ok(bias_off, bias_bytes, f"{name} bias")
                else:
                    _require(bias_off == 0, f"{name}: bias_offset without bytes")
                    bias_off, bias_bytes = 0, 0
                _require("K" in t and not isinstance(t["K"], bool) and
                         isinstance(t["K"], (int, float)),
                         f"{name}: missing/invalid K field")
                _require(abs(float(t["K"]) - k2 / 2.0) <= 1e-9, f"{name}: K field disagrees with k2")
                d = dict(t)
                d["bias_offset"], d["bias_bytes"] = bias_off, bias_bytes
                self.matrices[name] = d
                self.matrix_list.append(d)
            elif kind == "dense":
                _require(isinstance(t.get("dtype"), str) and t["dtype"], f"{name}: missing dtype")
                rows = t.get("rows", 0)
                cols = t.get("cols", 0)
                _require(_is_int(rows) and 0 <= rows <= MAX_I32 and
                         _is_int(cols) and 0 <= cols <= MAX_I32, f"{name}: bad rows/cols")
                _require(_is_int(t.get("blob_offset")) and t["blob_offset"] >= 0 and
                         _is_int(t.get("blob_bytes")) and t["blob_bytes"] >= 0,
                         f"{name}: bad blob fields")
                _require(_is_int(t.get("placement")) and t["placement"] in PLACE_NAMES,
                         f"{name}: bad placement")
                if "shape" in t:
                    shp = t["shape"]
                    _require(isinstance(shp, list) and shp, f"{name}: dense shape must be non-empty array")
                    elems = 1
                    for dim in shp:
                        _need_int(dim, 1, MAX_I32, f"{name}.shape")
                        elems *= dim
                    eb = {"F16": 2, "BF16": 2, "F32": 4}.get(t["dtype"])
                    if eb is not None:
                        _require(elems * eb == t["blob_bytes"],
                                 f"{name}: dense shape*dtype size does not match blob_bytes")
                self._range_ok(t["blob_offset"], t["blob_bytes"], name)
                self.dense[name] = t
            elif kind == "exl3_token_embedding":
                for key in ("rows", "dim", "K", "k2", "groups", "row_words", "row_offset", "row_bytes",
                            "signs_offset", "signs_bytes", "placement"):
                    _require(_is_int(t.get(key)), f"{name}: missing/invalid {key}")
                rows = _need_int(t["rows"], 1, MAX_I32, f"{name}.rows")
                dim = _need_int(t["dim"], 1, MAX_I32, f"{name}.dim")
                K = _need_int(t["K"], 1, 8, f"{name}.K")
                k2 = _need_int(t["k2"], 2, 16, f"{name}.k2")
                groups = _need_int(t["groups"], 1, MAX_I32, f"{name}.groups")
                _require(k2 == 2 * K, f"{name}: bad k2/K")
                _require(groups == (dim + EMBED_GROUP_DIM - 1) // EMBED_GROUP_DIM,
                         f"{name}: groups mismatch")
                row_words = groups * (1 + 16 * K)
                _require(t["row_words"] == row_words, f"{name}: row_words mismatch")
                _require(t["row_bytes"] == row_words * 2, f"{name}: row_bytes mismatch")
                _require(t["signs_bytes"] == groups * EMBED_GROUP_DIM * 2, f"{name}: signs_bytes mismatch")
                _require(t["placement"] in PLACE_NAMES, f"{name}: bad placement")
                for key in ("row_offset", "signs_offset"):
                    _require(t[key] >= 0, f"{name}: negative {key}")
                self._range_ok(t["row_offset"], rows * t["row_bytes"], f"{name} rows")
                self._range_ok(t["signs_offset"], t["signs_bytes"], f"{name} signs")
                _require(isinstance(t.get("swappable", True), bool), f"{name}: swappable not bool")
                self.embeddings[name] = t
                self.embedding_list.append(t)
            elif kind == "exl3_ngram_table":
                for key in ("rows", "dim", "K", "k2", "row_words", "row_offset", "row_bytes", "num_heads",
                            "head_bias_offset", "head_bias_bytes", "head_offsets_offset",
                            "head_offsets_bytes", "head_vocab_sizes_offset", "head_vocab_sizes_bytes",
                            "layer_multipliers_offset", "layer_multipliers_bytes", "placement"):
                    _require(_is_int(t.get(key)), f"{name}: missing/invalid {key}")
                rows = _need_int(t["rows"], 1, MAX_I32, f"{name}.rows")
                dim = _need_int(t["dim"], 1, MAX_I32, f"{name}.dim")
                K = _need_int(t["K"], 1, 8, f"{name}.K")
                k2 = _need_int(t["k2"], 2, 16, f"{name}.k2")
                nh = _need_int(t["num_heads"], 1, MAX_I32, f"{name}.num_heads")
                _require(k2 == 2 * K and (dim * K) % 16 == 0, f"{name}: bad ngram shape/K")
                row_words = 1 + dim * K // 16
                _require(t["row_words"] == row_words, f"{name}: row_words mismatch")
                _require(t["row_bytes"] == row_words * 2, f"{name}: row_bytes mismatch")
                _require(t["head_bias_bytes"] == nh * dim * 2 and
                         t["head_offsets_bytes"] == nh * 8 and t["head_vocab_sizes_bytes"] == nh * 8 and
                         t["layer_multipliers_bytes"] >= 0 and t["layer_multipliers_bytes"] % 8 == 0,
                         f"{name}: bad ngram aux sizes")
                _require(t["placement"] in PLACE_NAMES, f"{name}: bad placement")
                for key, bkey in (("row_offset", "row_bytes"),
                                  ("head_bias_offset", "head_bias_bytes"),
                                  ("head_offsets_offset", "head_offsets_bytes"),
                                  ("head_vocab_sizes_offset", "head_vocab_sizes_bytes"),
                                  ("layer_multipliers_offset", "layer_multipliers_bytes")):
                    _require(t[key] >= 0, f"{name}: negative {key}")
                self._range_ok(t["row_offset"], rows * t["row_bytes"], f"{name} rows")
                for key, bkey in (("head_bias_offset", "head_bias_bytes"),
                                  ("head_offsets_offset", "head_offsets_bytes"),
                                  ("head_vocab_sizes_offset", "head_vocab_sizes_bytes"),
                                  ("layer_multipliers_offset", "layer_multipliers_bytes")):
                    self._range_ok(t[key], t[bkey], f"{name} {key}")
                _require(isinstance(t.get("swappable", True), bool), f"{name}: swappable not bool")
                if "hash" in t:
                    _require(isinstance(t["hash"], dict), f"{name}: hash not object")
                    if "codebook" in t["hash"]:
                        _require(t["hash"]["codebook"] == "mul1",
                                 f"{name}: ngram hash codebook must be 'mul1' in pack v1")
                self.embeddings[name] = t
                self.embedding_list.append(t)
            else:
                raise PackError(f"{name}: unknown tensor kind {kind}")

    def _parse_files(self) -> None:
        files = self.manifest.get("files", [])
        _require(isinstance(files, list), "manifest: files not array")
        seen: set[str] = set()
        for f in files:
            _require(isinstance(f, dict) and isinstance(f.get("name"), str) and f["name"],
                     "manifest: bad file entry")
            if not safe_aux_name(f["name"]):
                raise PackError(f"manifest: unsafe aux file name '{f['name']}'")
            if f["name"] in seen:
                raise PackError(f"manifest: duplicate aux file name '{f['name']}'")
            seen.add(f["name"])
            _require(_is_int(f.get("blob_offset")) and f["blob_offset"] >= 0 and
                     _is_int(f.get("blob_bytes")) and f["blob_bytes"] >= 0,
                     f"{f['name']}: bad file offsets")
            self._range_ok(f["blob_offset"], f["blob_bytes"], f["name"])
            self.aux_files.append(f)

    def _parse_experts(self) -> None:
        lays = self.manifest.get("expert_layouts", [])
        _require(isinstance(lays, list), "manifest: expert_layouts not array")
        with open(self.path, "rb") as fp:
            for lo in lays:
                _require(isinstance(lo, dict), "expert layout not object")
                for key in ("layer", "n_experts", "n_embd", "n_ff", "record_bytes", "table_offset",
                            "table_bytes"):
                    _require(_is_int(lo.get(key)), f"expert layout: missing/invalid {key}")
                name = lo.get("name")
                _require(isinstance(name, str) and name, "expert layout: missing name")
                ne, nemb, nff = lo["n_experts"], lo["n_embd"], lo["n_ff"]
                layer = _need_int(lo["layer"], 0, MAX_I32, f"{name}.layer")
                ne = _need_int(ne, 1, MAX_I32, f"{name}.n_experts")
                nemb = _need_int(nemb, 1, MAX_I32, f"{name}.n_embd")
                nff = _need_int(nff, 1, MAX_I32, f"{name}.n_ff")
                _require(nemb % HADAMARD == 0 and nff % HADAMARD == 0, f"{name}: bad dims")
                _require(lo["record_bytes"] == EXPERT_RECORD_BYTES, f"{name}: record_bytes != 32")
                _require(lo["table_bytes"] == ne * EXPERT_RECORD_BYTES, f"{name}: table_bytes mismatch")
                if "placement_default" in lo:
                    _require(_is_int(lo["placement_default"]) and
                             lo["placement_default"] in PLACE_NAMES,
                             f"{name}: bad placement_default")
                to, tb = lo["table_offset"], lo["table_bytes"]
                _require(_is_int(to) and _is_int(tb) and to >= 0 and tb >= 0,
                         f"{name}: bad table offset/bytes")
                _require(self.tables_offset <= to and to + tb <= self.tables_offset + self.tables_bytes,
                         f"{name}: expert table not contained in header tables section")
                _require(all(l.get("layer") != layer for l in self.expert_layouts),
                         f"{name}: duplicate expert layout layer")
                self._range_ok(to, tb, f"{name} table", need_data=False)
                roles = lo.get("roles")
                _require(isinstance(roles, list) and len(roles) == 3, f"{name}: roles must have 3 entries")
                want_roles = [("gate", nemb, nff, "gu_type"), ("up", nemb, nff, "gu_type"),
                              ("down", nff, nemb, "d_type")]
                for r, (rn, rk, rnn, rsrc) in zip(roles, want_roles):
                    _require(isinstance(r, dict) and isinstance(r.get("role"), str) and
                             r.get("role") == rn and _is_int(r.get("k")) and r.get("k") == rk and
                             _is_int(r.get("n")) and r.get("n") == rnn and
                             isinstance(r.get("type_source"), str) and
                             r.get("type_source") == rsrc,
                             f"{name}: bad roles array")
                fp.seek(lo["table_offset"])
                raw = fp.read(lo["table_bytes"])
                _require(len(raw) == lo["table_bytes"], f"{name}: short table read")
                records = []
                for ei in range(ne):
                    off, blob_bytes, gate_up_bytes, gu_type, d_type, placement, flags, reserved = \
                        EXPERT_RECORD_STRUCT.unpack_from(raw, ei * EXPERT_RECORD_BYTES)
                    _require(placement in PLACE_NAMES and flags == 0 and reserved == 0,
                             f"{name}[{ei}]: bad placement/flags/reserved")
                    gcb, gk2 = parse_exl3_type_id(gu_type)
                    dcb, dk2 = parse_exl3_type_id(d_type)
                    gate_bytes = matrix_blob_bytes(nemb, nff, gk2)
                    down_bytes = matrix_blob_bytes(nff, nemb, dk2)
                    expect_gu = align_up(gate_bytes, 64) + align_up(gate_bytes, 64)
                    _require(gate_up_bytes == expect_gu, f"{name}[{ei}]: gate_up_bytes mismatch")
                    _require(blob_bytes == expect_gu + down_bytes, f"{name}[{ei}]: blob_bytes mismatch")
                    _require(off % 64 == 0, f"{name}[{ei}]: offset not 64-byte aligned")
                    self._range_ok(off, blob_bytes, f"{name}[{ei}]")
                    records.append({
                        "offset": off, "blob_bytes": blob_bytes, "gate_up_bytes": gate_up_bytes,
                        "gu_type": gu_type, "d_type": d_type, "placement": placement,
                        "flags": flags, "reserved": reserved,
                    })
                d = dict(lo)
                d["records"] = records
                self.expert_layouts.append(d)

    # -- reading and decoding
    def read_at(self, offset: int, n: int) -> bytes:
        self._range_ok(offset, n, "read_at")
        with open(self.path, "rb") as f:
            f.seek(offset)
            raw = f.read(n)
        _require(len(raw) == n, "short read")
        return raw

    def read_matrix_blob(self, name: str | dict) -> bytes:
        m = self.matrices[name] if isinstance(name, str) else name
        return self.read_at(m["blob_offset"], m["blob_bytes"])

    def read_dense(self, name: str | dict) -> bytes:
        d = self.dense[name] if isinstance(name, str) else name
        return self.read_at(d["blob_offset"], d["blob_bytes"])

    def read_aux_file(self, name: str) -> bytes:
        for f in self.aux_files:
            if f["name"] == name:
                return self.read_at(f["blob_offset"], f["blob_bytes"])
        raise PackError(f"no aux file {name}")

    def expert_matrix_desc(self, layout: dict, expert: int, role: int) -> dict:
        _require(0 <= expert < layout["n_experts"] and 0 <= role < 3, "bad expert/role")
        rec = layout["records"][expert]
        roles = [("gate", layout["n_embd"], layout["n_ff"], "gu"),
                 ("up", layout["n_embd"], layout["n_ff"], "gu"),
                 ("down", layout["n_ff"], layout["n_embd"], "d")]
        rn, rk, rnn, which = roles[role]
        tid = rec["gu_type"] if which == "gu" else rec["d_type"]
        cb, k2 = parse_exl3_type_id(tid)
        if role == 0:
            rel = 0
        elif role == 1:
            gcb, gk2 = parse_exl3_type_id(rec["gu_type"])
            rel = align_up(matrix_blob_bytes(layout["n_embd"], layout["n_ff"], gk2), 64)
        else:
            rel = rec["gate_up_bytes"]
        size = matrix_blob_bytes(rk, rnn, k2)
        _require(rel + size <= rec["blob_bytes"], "expert matrix exceeds blob")
        return {"name": f"{layout['name']}.{expert}.{rn}", "kind": "exl3_matrix",
                "k": rk, "n": rnn, "k2": k2, "cb": cb, "placement": rec["placement"],
                "blob_offset": rec["offset"] + rel, "blob_bytes": size}

    def decode_inner_f16(self, name: str) -> np.ndarray:
        m = self.matrices[name]
        return decode_matrix_inner_f16(m["k"], m["n"], m["k2"], m["cb"], self.read_matrix_blob(m))

    def decode_inner_f32(self, name: str) -> np.ndarray:
        m = self.matrices[name]
        return decode_matrix_inner_f32(m["k"], m["n"], m["k2"], m["cb"], self.read_matrix_blob(m))

    def decode_weight_f32(self, name: str) -> np.ndarray:
        m = self.matrices[name]
        return decode_matrix_weight_f32(m["k"], m["n"], m["k2"], m["cb"], self.read_matrix_blob(m))

    def decode_embedding_rows(self, name: str, rows: list[int]) -> np.ndarray:
        e = self.embeddings[name]
        out = np.empty((len(rows), e["dim"]), dtype=np.float64)
        for ri, row in enumerate(rows):
            _require(0 <= row < e["rows"], f"{name}: row {row} out of range")
            if e["kind"] == "exl3_token_embedding":
                row_bytes = self.read_at(e["row_offset"] + row * e["row_bytes"], e["row_bytes"])
                rw = np.frombuffer(row_bytes, dtype="<u2").reshape(e["groups"], 1 + 16 * e["K"])
                signs = np.frombuffer(self.read_at(e["signs_offset"], e["signs_bytes"]),
                                      dtype="<f2").reshape(e["groups"], EMBED_GROUP_DIM)
                col = 0
                for g in range(e["groups"]):
                    scale = float(rw[g, 0:1].view("<f2")[0])
                    states = unpack_ring_states(e["K"], EMBED_GROUP_DIM, rw[g])
                    vec = codebook_f32(CB_MUL1, states) * scale
                    vec = hadamard_rotate(vec)
                    vec = vec * signs[g].astype(np.float64)
                    take = min(EMBED_GROUP_DIM, e["dim"] - col)
                    out[ri, col:col + take] = vec[:take]
                    col += take
            else:
                row_bytes = self.read_at(e["row_offset"] + row * e["row_bytes"], e["row_bytes"])
                rw = np.frombuffer(row_bytes, dtype="<u2")
                scale = float(rw[0:1].view("<f2")[0])
                states = unpack_ring_states(e["K"], e["dim"], rw)
                vals = codebook_f32(CB_MUL1, states) * scale
                head_offs = np.frombuffer(self.read_at(e["head_offsets_offset"], e["head_offsets_bytes"]),
                                          dtype="<i8")
                head = int(np.searchsorted(head_offs, row, side="right") - 1)
                head = min(max(head, 0), e["num_heads"] - 1)
                bias = np.frombuffer(self.read_at(e["head_bias_offset"], e["head_bias_bytes"]),
                                     dtype="<f2").reshape(e["num_heads"], e["dim"])[head].astype(np.float64)
                out[ri] = vals + bias
        return out

    def summary(self) -> dict:
        return {
            "path": str(self.path),
            "file_bytes": self.size,
            "version": self.version,
            "alignment": self.alignment,
            "data_offset": self.data_offset,
            "matrices": len(self.matrices),
            "dense": len(self.dense),
            "token_embeddings": sum(1 for e in self.embeddings.values()
                                    if e["kind"] == "exl3_token_embedding"),
            "ngram_tables": sum(1 for e in self.embeddings.values()
                                if e["kind"] == "exl3_ngram_table"),
            "expert_layers": len(self.expert_layouts),
            "experts": sum(l["n_experts"] for l in self.expert_layouts),
            "aux_files": len(self.aux_files),
            "types": self.manifest.get("types", []),
            "source": self.manifest.get("source"),
            "model_config": bool(self.model_config),
        }


# ------------------------------------------------------------------------------------------------
# ExLlamaV3 checkpoint -> UH pack converter
_EXPERT_RE = re.compile(
    r"^(?P<prefix>.*?(?:layers|blk|layer)[._](?P<layer>\d+)(?:\..*?)?)[._]experts?[._](?P<e>\d+)\."
    r"(?P<role>w1|w2|w3|gate_proj|up_proj|down_proj|gate|up|down)$")
_ROLE_MAP = {
    "w1": "gate", "gate_proj": "gate", "gate": "gate",
    "w3": "up", "up_proj": "up", "up": "up",
    "w2": "down", "down_proj": "down", "down": "down",
}


def _unpack_signs_bits(words: np.ndarray, k: int) -> bytes:
    w = np.asarray(words, dtype="<u2").reshape(-1)
    _require(w.size * 16 >= k, "legacy .su/.sv too short")
    out = np.empty(k, dtype="<u2")
    for i in range(k):
        bit = (int(w[i // 16]) >> (i % 16)) & 1
        out[i] = 0xBC00 if bit else 0x3C00   # -1.0 or +1.0 fp16
    return out.tobytes()


def _read_exl3_matrix(st: SafeTensors, base: str, all_tensors: dict[str, tuple[SafeTensors, str]],
                      used: set[str]) -> dict:
    def has(suffix: str) -> bool:
        return (base + suffix) in all_tensors

    _require(has(".trellis"), f"{base}: missing .trellis")
    src, key = all_tensors[base + ".trellis"]
    info = src.get(key)
    shape = info["shape"]
    _require(len(shape) == 3 and info["dtype"] in ("I16", "U16"),
             f"{base}: trellis must be int16 3-D ([k/16][n/16][16*K])")
    kt, nt, words = shape
    _require(words % 8 == 0, f"{base}: trellis tile width {words} not multiple of 8")
    k2 = words // 8
    _require(valid_k2(k2), f"{base}: unsupported bitrate k2={k2} (K={k2/2}); only K=1..8 and 1.5/2.5/3.5")
    k, n = kt * 16, nt * 16
    _require(k % HADAMARD == 0 and n % HADAMARD == 0,
             f"{base}: dims {k}x{n} not multiples of 128")
    # codebook markers
    have_mcg, have_mul1 = has(".mcg"), has(".mul1")
    _require(not (have_mcg and have_mul1), f"{base}: both .mcg and .mul1 markers present")
    cb = CB_MUL1 if have_mul1 else CB_MCG if have_mcg else CB_3INST
    _require(cb_k2_valid(cb, k2),
             f"{base}: half-step k2={k2} requires mul1 codebook (cb=2), got cb={cb}")
    for marker, want, name in ((".mcg", MCG_MULT, "mcg"), (".mul1", MUL1_MULT, "mul1")):
        if has(marker):
            msrc, mkey = all_tensors[base + marker]
            minfo = msrc.get(mkey)
            _require(minfo["dtype"] in ("I32", "U32", "I64", "U64") and minfo["bytes"] >= 4,
                     f"{base}: {name} marker malformed")
            raw = msrc.read_bytes(mkey)[:4]
            val = struct.unpack("<I", raw)[0]
            _require(val == want, f"{base}: {name} marker value {val:#x} != {want:#x}")
            used.add(mkey)
    # suh/svh (fp16) or legacy su/sv (sign bitfield)
    def read_scale(kind: str, size: int) -> bytes:
        if has(f".s{kind}h"):
            ssrc, skey = all_tensors[base + f".s{kind}h"]
            sinfo = ssrc.get(skey)
            _require(sinfo["dtype"] == "F16" and sinfo["shape"] == [size],
                     f"{base}: .s{kind}h must be F16 [{size}], got {sinfo['dtype']}{sinfo['shape']}")
            used.add(skey)
            return ssrc.read_bytes(skey)
        if has(f".s{kind}"):
            ssrc, skey = all_tensors[base + f".s{kind}"]
            sinfo = ssrc.get(skey)
            _require(sinfo["dtype"] in ("I16", "U16"),
                     f"{base}: .s{kind} must be int16 sign bitfield")
            _require(sinfo["shape"] == [size // 16] or sinfo["shape"] == [size // 16, 1],
                     f"{base}: .s{kind} shape {sinfo['shape']} != [{size // 16}]")
            used.add(skey)
            arr = np.frombuffer(ssrc.read_bytes(skey), dtype="<u2")
            return _unpack_signs_bits(arr, size)
        raise PackError(f"{base}: neither .s{kind}h nor .s{kind} present")

    suh = read_scale("u", k)
    svh = read_scale("v", n)
    used.add(key)
    seg = [src.slice_ref(key)]
    _require(sum(_seg_len(s) for s in seg) == matrix_blob_bytes(k, n, k2) - 2 * (k + n),
             f"{base}: trellis byte size mismatch")
    bias = None
    if has(".bias"):
        bsrc, bkey = all_tensors[base + ".bias"]
        binfo = bsrc.get(bkey)
        _require(binfo["shape"] == [n] or binfo["shape"] == [n, 1], f"{base}: bias shape {binfo['shape']}")
        if binfo["dtype"] == "F16":
            bias = bsrc.read_bytes(bkey)
        elif binfo["dtype"] == "F32":
            arr = np.frombuffer(bsrc.read_bytes(bkey), dtype="<f4").astype(np.float16)
            bias = arr.view("<u2").tobytes()
        else:
            raise PackError(f"{base}: unsupported bias dtype {binfo['dtype']}")
        used.add(bkey)
    return {"base": base, "k": k, "n": n, "k2": k2, "cb": cb, "suh": suh, "svh": svh,
            "trellis_segments": seg, "bias": bias}


def _discover_tensors(ckpt: pathlib.Path) -> tuple[dict[str, tuple[SafeTensors, str]], list[SafeTensors], dict]:
    """Returns (all tensors map, safetensors list, config dict)."""
    cfg = {}
    cfg_path = ckpt / "config.json"
    if cfg_path.exists():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        except Exception as e:
            raise PackError(f"config.json: {e}") from e
        _require(isinstance(cfg, dict), "config.json: not an object")
    files: list[pathlib.Path] = []
    index = ckpt / "model.safetensors.index.json"
    if index.exists():
        try:
            wm = json.loads(index.read_text(encoding="utf-8")).get("weight_map", {})
        except Exception as e:
            raise PackError(f"model.safetensors.index.json: {e}") from e
        _require(isinstance(wm, dict), "model.safetensors.index.json: weight_map not object")
        seen = []
        root_canon = ckpt.resolve()
        for fn in wm.values():
            _require(isinstance(fn, str) and safe_aux_name(fn),
                     f"model.safetensors.index.json: unsafe shard path {fn!r}")
            cand = (ckpt / fn).resolve()
            _require(cand == root_canon or root_canon in cand.parents,
                     f"model.safetensors.index.json: shard path escapes checkpoint dir: {fn!r}")
            if fn not in seen:
                seen.append(fn)
        files = [ckpt / fn for fn in seen]
    else:
        single = ckpt / "model.safetensors"
        if single.exists():
            files = [single]
        else:
            files = sorted(ckpt.glob("model-*.safetensors"))
    _require(files, f"{ckpt}: no model safetensors files found")
    all_map: dict[str, tuple[SafeTensors, str]] = {}
    readers = []
    for fp in files:
        _require(fp.exists(), f"missing safetensors shard {fp}")
        st = SafeTensors(fp)
        readers.append(st)
        for name in st.tensors:
            _require(name not in all_map, f"duplicate tensor {name} across shards")
            all_map[name] = (st, name)
    return all_map, readers, cfg


def convert_checkpoint(ckpt_dir: str | pathlib.Path, out_path: str | pathlib.Path,
                       hidden_size: int | None = None, config_file: str | pathlib.Path | None = None,
                       tokenizer_file: str | pathlib.Path | None = None) -> dict:
    ckpt = pathlib.Path(ckpt_dir)
    out_path = pathlib.Path(out_path)
    _require(ckpt.is_dir(), f"checkpoint dir not found: {ckpt}")
    all_tensors, readers, cfg = _discover_tensors(ckpt)
    cfg_override_bytes = None
    if config_file is not None:
        cf = pathlib.Path(config_file)
        _require(cf.is_file(), f"config file not found: {cf}")
        cfg_override_bytes = cf.read_bytes()
        try:
            cfg = json.loads(cfg_override_bytes.decode("utf-8"))
        except Exception as e:
            raise PackError(f"config file {cf}: {e}") from e
        _require(isinstance(cfg, dict), f"config file {cf}: not a JSON object")
    tok_override_bytes = None
    if tokenizer_file is not None:
        tp = pathlib.Path(tokenizer_file)
        if tp.is_dir():
            tp = tp / "tokenizer.json"
        _require(tp.is_file(), f"tokenizer file not found: {tp}")
        tok_override_bytes = tp.read_bytes()
        try:
            tok_obj = json.loads(tok_override_bytes.decode("utf-8"))
        except Exception as e:
            raise PackError(f"tokenizer file {tp}: {e}") from e
        _require(isinstance(tok_obj, dict), f"tokenizer file {tp}: not a JSON object")
    src_meta = cfg.get("quantization_config", {}) if isinstance(cfg, dict) else {}
    # include ngram_embedding.safetensors if present (not referenced by weight_map)
    ngram_readers = []
    ngram_files = []
    for cand in [ckpt / "ngram_embedding.safetensors"] + sorted(ckpt.glob("*ngram*.safetensors")):
        if cand.exists() and cand not in ngram_files:
            ngram_files.append(cand)
    for fp in ngram_files:
        st = SafeTensors(fp)
        ngram_readers.append(st)
        for name in st.tensors:
            # ngram aux/trellis keys must not collide with model keys
            if name in all_tensors:
                raise PackError(f"duplicate tensor {name} in {fp}")
            all_tensors[name] = (st, name)
    if hidden_size is None:
        hidden_size = cfg.get("hidden_size") if isinstance(cfg, dict) else None
        if hidden_size is None and isinstance(cfg, dict) and isinstance(cfg.get("text_config"), dict):
            hidden_size = cfg["text_config"].get("hidden_size")

    builder = PackBuilder()
    builder.model_config = cfg if cfg else None
    builder.source = {
        "tool": "tools/exl3_pack.py",
        "exllamav3": {"repo": EXLLAMAV3_REPO, "tag": EXLLAMAV3_TAG, "commit": EXLLAMAV3_COMMIT,
                      "license": EXLLAMAV3_LICENSE},
    }
    used: set[str] = set()
    report: dict = {"checkpoint": str(ckpt), "matrices": [], "token_embeddings": [], "ngram_tables": [],
                    "expert_layers": [], "dense": [], "aux_files": []}

    # ---- ngram tables (from exl3_ngram_trellis files)
    ngram_prefixes: dict[str, dict] = {}
    for st in ngram_readers:
        _require(st.metadata.get("format") == "exl3_ngram_trellis",
                 f"{st.path}: not an exl3_ngram_trellis safetensors file")
        K = int(st.metadata.get("K", "0"))
        _require(1 <= K <= 8, f"{st.path}: bad ngram K")
        _require(st.metadata.get("codebook", "mul1") == "mul1",
                 f"{st.path}: unsupported ngram codebook {st.metadata.get('codebook')!r} (pack v1 requires mul1)")
        row_dim = int(st.metadata.get("row_dim", "160"))
        _require(row_dim > 0 and (row_dim * K) % 16 == 0, f"{st.path}: bad ngram row_dim")
        # group .trellis / .shard_N.trellis by prefix
        shard_pat = re.compile(r"^(?P<prefix>.*)\.shard_(?P<n>\d+)\.trellis$")
        single_pat = re.compile(r"^(?P<prefix>.*)\.trellis$")
        shards: dict[str, list[tuple[int, str]]] = {}
        for name in st.tensors:
            m = shard_pat.match(name)
            if m:
                shards.setdefault(m.group("prefix"), []).append((int(m.group("n")), name))
                continue
            m = single_pat.match(name)
            if m:
                shards.setdefault(m.group("prefix"), []).append((0, name))
        for prefix, items in sorted(shards.items()):
            items.sort(key=lambda t: t[0])
            names = [n for _, n in items]
            infos = [st.get(n) for n in names]
            rw = infos[0]["shape"][1] if len(infos[0]["shape"]) == 2 else -1
            _require(rw == 1 + row_dim * K // 16, f"{prefix}: trellis row_words {rw} != {1 + row_dim*K//16}")
            total_rows = sum(i["shape"][0] for i in infos)
            _require("rows" not in st.metadata or int(st.metadata["rows"]) == total_rows,
                     f"{prefix}: metadata rows {st.metadata.get('rows')} != trellis rows {total_rows}")
            _require(all(infos[i]["dtype"] in ("I16", "U16") for i in range(len(infos))),
                     f"{prefix}: ngram trellis dtype must be int16")
            segs = [st.slice_ref(n) for n in names]
            for n in names:
                used.add(n)
            # aux
            def aux_required(suffix: str) -> tuple[dict, bytes]:
                cand = prefix + suffix
                _require(cand in st.tensors, f"{prefix}: missing ngram aux {suffix}")
                info = st.get(cand)
                used.add(cand)
                return info, st.read_bytes(cand)
            hb_info, hb_bytes = aux_required(".head_bias")
            ho_info, ho_bytes = aux_required(".head_offsets")
            hv_info, hv_bytes = aux_required(".head_vocab_sizes")
            lm_info, lm_bytes = aux_required(".layer_multipliers")
            _require(ho_info["dtype"] in ("I64", "U64") and ho_info["bytes"] % 8 == 0,
                     f"{prefix}: head_offsets not I64")
            nh = ho_info["bytes"] // 8
            _require(nh > 0 and hb_info["dtype"] == "F16" and
                     hb_info["shape"] == [nh, row_dim] and
                     hv_info["bytes"] == nh * 8 and lm_info["bytes"] % 8 == 0,
                     f"{prefix}: ngram aux shape/dtype mismatch")
            head_offsets = list(struct.unpack(f"<{nh}q", ho_bytes))
            head_vocab = list(struct.unpack(f"<{nh}q", hv_bytes))
            lm_count = lm_info["bytes"] // 8
            layer_mults = list(struct.unpack(f"<{lm_count}q", lm_bytes))
            hash_obj = {
                "format": "exl3_ngram_trellis",
                "version": int(st.metadata.get("version", "1")),
                "codebook": st.metadata.get("codebook", "mul1"),
                "codebook_scale": st.metadata.get("codebook_scale", ""),
                "rows": total_rows,
                "shard_rows": int(st.metadata.get("shard_rows", total_rows)),
            }
            cfg_hint = {}
            if isinstance(cfg, dict):
                for k_src, k_dst in (("ngram_size", "ngram_size"),
                                     ("heads_per_ngram", "heads_per_ngram"),
                                     ("eos_token_id", "eos_token_id")):
                    if k_src in cfg:
                        cfg_hint[k_dst] = cfg[k_src]
            if cfg_hint:
                hash_obj["hash"] = cfg_hint
            builder.add_ngram_table_blob(
                prefix, total_rows, row_dim, K, segs, rw * 2,
                hb_bytes, head_offsets, head_vocab, layer_mults, nh,
                hash_obj=hash_obj, swappable=True, placement=PLACE_UNPLACED)
            ngram_prefixes[prefix] = {"rows": total_rows, "dim": row_dim, "K": K, "heads": nh}
            report["ngram_tables"].append({"name": prefix, "rows": total_rows, "dim": row_dim, "K": K,
                                           "num_heads": nh})

    # ---- token embeddings: <key>.trellis + <key>.signs (and no .suh/.svh)
    token_emb_bases = set()
    for name in all_tensors:
        if name.endswith(".signs"):
            base = name[: -len(".signs")]
            if (base + ".trellis") in all_tensors and (base + ".suh") not in all_tensors and \
                    (base + ".su") not in all_tensors:
                token_emb_bases.add(base)
    for base in sorted(token_emb_bases):
        st, tkey = all_tensors[base + ".trellis"]
        info = st.get(tkey)
        _require(info["dtype"] in ("I16", "U16") and len(info["shape"]) == 2,
                 f"{base}: embedding .trellis must be int16 [rows, groups*(1+16K)]")
        rows, row_words = info["shape"][0], info["shape"][1]
        sst, skey = all_tensors[base + ".signs"]
        sinfo = sst.get(skey)
        _require(sinfo["dtype"] == "F16" and len(sinfo["shape"]) == 2 and sinfo["shape"][1] == EMBED_GROUP_DIM,
                 f"{base}: .signs must be F16 [groups, 256]")
        groups = sinfo["shape"][0]
        _require(row_words % groups == 0, f"{base}: row_words {row_words} not divisible by groups {groups}")
        ring_w = row_words // groups
        _require(ring_w >= 1 and (ring_w - 1) % 16 == 0, f"{base}: bad token embedding row width {ring_w}")
        K = (ring_w - 1) // 16
        _require(1 <= K <= 8, f"{base}: bad token embedding K={K}")
        _require(row_words == groups * (1 + 16 * K), f"{base}: row_words vs K mismatch")
        if hidden_size is None:
            raise PackError(f"{base}: token embedding needs hidden_size (config.json or --hidden-size)")
        dim = int(hidden_size)
        _require(groups == (dim + EMBED_GROUP_DIM - 1) // EMBED_GROUP_DIM,
                 f"{base}: groups {groups} != ceil(hidden_size {dim}/256)")
        _require(rows > 0, f"{base}: empty embedding")
        used.add(tkey)
        used.add(skey)
        row_bytes = row_words * 2
        builder.add_token_embedding_blob(
            base, rows, dim, K, groups, [st.slice_ref(tkey)], row_bytes,
            sst.read_bytes(skey), swappable=True, placement=PLACE_UNPLACED)
        report["token_embeddings"].append({"name": base, "rows": rows, "dim": dim, "K": K,
                                           "groups": groups})

    # ---- EXL3 matrices (non-embedding)
    bases: list[str] = []
    for name in all_tensors:
        if not name.endswith(".trellis"):
            continue
        base = name[: -len(".trellis")]
        if base in token_emb_bases:
            continue
        if name in used:   # ngram quantized table rows consumed above
            continue
        bases.append(base)
    bases = sorted(set(bases))
    matrices_meta: dict[str, dict] = {}
    for base in bases:
        if (base + ".trellis") in used:
            continue
        if not ((base + ".suh") in all_tensors or (base + ".su") in all_tensors):
            # a stray .trellis without scale vectors: if it's an ngram shard handled already or malformed
            if base in ngram_prefixes:
                continue
            raise PackError(f"{base}: .trellis without .suh/.su (unclassified tensor)")
        matrices_meta[base] = _read_exl3_matrix(all_tensors, base, all_tensors, used)

    # ---- group expert matrices into v8-style per-expert layout tables
    expert_groups: dict[int, dict] = {}
    non_expert: list[str] = []
    for base in sorted(matrices_meta):
        m = _EXPERT_RE.match(base)
        if not m:
            non_expert.append(base)
            continue
        layer = int(m.group("layer"))
        e = int(m.group("e"))
        role = _ROLE_MAP[m.group("role")]
        g = expert_groups.setdefault(layer, {"prefix": m.group("prefix"), "experts": {}})
        _require(g["prefix"] == m.group("prefix"),
                 f"layer {layer}: multiple expert module prefixes ({g['prefix']} vs {m.group('prefix')})")
        ed = g["experts"].setdefault(e, {})
        _require(role not in ed, f"layer {layer} expert {e}: duplicate {role}")
        ed[role] = matrices_meta[base]
    if expert_groups:
        builder_any = True
        _ = builder_any
    for layer in sorted(expert_groups):
        g = expert_groups[layer]
        experts = g["experts"]
        _require(experts, f"layer {layer}: no experts")
        eids = sorted(experts)
        _require(eids == list(range(eids[-1] + 1)),
                 f"layer {layer}: expert indices not contiguous from 0: {eids[:5]}...")
        g0 = experts[0]["gate"]
        n_embd, n_ff = g0["k"], g0["n"]
        inputs = []
        for e in eids:
            ed = experts[e]
            for role in ("gate", "up", "down"):
                _require(role in ed, f"layer {layer} expert {e}: missing {role}")
            gate, up, down = ed["gate"], ed["up"], ed["down"]
            _require(gate["k"] == n_embd and gate["n"] == n_ff and
                     up["k"] == n_embd and up["n"] == n_ff and
                     down["k"] == n_ff and down["n"] == n_embd,
                     f"layer {layer} expert {e}: dims disagree with gate {n_embd}x{n_ff}")
            _require(gate["cb"] == up["cb"] and gate["k2"] == up["k2"],
                     f"layer {layer} expert {e}: gate/up type differ")
            for role in ("gate", "up", "down"):
                _require(ed[role]["bias"] is None,
                         f"layer {layer} expert {e} {role}: routed-expert bias is not representable in pack v1 "
                         f"v8 expert layouts (no bias slot); refusing to drop bias")
            inputs.append({
                "placement": PLACE_UNPLACED,
                "gu_type": (gate["cb"], gate["k2"]),
                "d_type": (down["cb"], down["k2"]),
                "gate_suh": gate["suh"], "gate_svh": gate["svh"],
                "gate_trellis_segments": gate["trellis_segments"],
                "up_suh": up["suh"], "up_svh": up["svh"],
                "up_trellis_segments": up["trellis_segments"],
                "down_suh": down["suh"], "down_svh": down["svh"],
                "down_trellis_segments": down["trellis_segments"],
            })
            for role in ("gate", "up", "down"):
                matrices_meta.pop(ed[role]["base"], None)
        name = f"layers.{layer}.experts"
        builder.add_expert_layer_blob(layer, name, n_embd, n_ff, inputs)
        report["expert_layers"].append({"layer": layer, "name": name, "n_experts": len(eids),
                                        "n_embd": n_embd, "n_ff": n_ff})

    # ---- remaining non-expert EXL3 matrices
    _require(True, "")
    for base in non_expert:
        m = matrices_meta.get(base)
        if m is None:
            continue
        builder.add_matrix_blob(
            base, m["k"], m["n"], m["k2"], m["cb"], m["suh"], m["svh"], m["trellis_segments"],
            placement=PLACE_UNPLACED, bias_bytes=m["bias"])
        report["matrices"].append({"name": base, "k": m["k"], "n": m["n"], "K": m["k2"] / 2,
                                   "cb": m["cb"], "has_bias": m["bias"] is not None})

    # ---- remaining tensors -> dense raw passthrough
    for name in sorted(all_tensors):
        if name in used:
            continue
        st, key = all_tensors[name]
        info = st.get(key)
        builder.add_dense(name, info["dtype"], info["shape"], segments=[st.slice_ref(key)])
        report["dense"].append({"name": name, "dtype": info["dtype"], "shape": info["shape"]})

    # ---- aux files (config/tokenizer/chat template etc, small non-weight files)
    aux_candidates = ["config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
                      "generation_config.json", "chat_template.jinja", "added_tokens.json",
                      "tokenizer.model", "vocab.json", "merges.txt"]
    aux_names: set[str] = set()
    for fn in sorted(p.name for p in ckpt.iterdir() if p.is_file()):
        if fn in aux_candidates or fn.endswith((".json", ".jinja")):
            if fn.startswith("model.safetensors") or fn.endswith((".safetensors", ".bin", ".pt", ".pth")):
                continue
            if cfg_override_bytes is not None and fn == "config.json":
                continue
            if tok_override_bytes is not None and fn == "tokenizer.json":
                continue
            p = ckpt / fn
            if p.stat().st_size > (64 << 20):
                continue
            raw = p.read_bytes()
            if fn == "tokenizer.json":
                try:
                    tok_obj = json.loads(raw.decode("utf-8"))
                except Exception as e:
                    raise PackError(f"tokenizer.json: {e}") from e
                _require(isinstance(tok_obj, dict), "tokenizer.json: not a JSON object")
            builder.add_aux_file(fn, raw)
            aux_names.add(fn)
            report["aux_files"].append(fn)
    if cfg_override_bytes is not None:
        builder.add_aux_file("config.json", cfg_override_bytes)
        aux_names.add("config.json")
        report["aux_files"].append("config.json")
    if tok_override_bytes is not None:
        builder.add_aux_file("tokenizer.json", tok_override_bytes)
        aux_names.add("tokenizer.json")
        report["aux_files"].append("tokenizer.json")
    # canonical UHX3PACK loader requires an embedded tokenizer.json aux for any declared family; known
    # families (lfm3/qwen4exp) fail closed here instead of writing an unloadable pack.
    if isinstance(cfg, dict) and cfg.get("model_type") in ("lfm3", "qwen4exp"):
        _require("tokenizer.json" in aux_names,
                 f"{ckpt}: model_type '{cfg.get('model_type')}' requires an embedded tokenizer.json "
                 f"(canonical UH pack loader requires it; pass --tokenizer FILE|DIR)")

    builder.write(out_path)
    report["out"] = str(out_path)
    report["bytes"] = out_path.stat().st_size
    return report


# ------------------------------------------------------------------------------------------------
# loader v1 adapter (merged loader 16cab6 boundary: directory + EXL3PK01 32 B container)
def export_loader_v1(pack_path: str | pathlib.Path, out_dir: str | pathlib.Path, *,
                     family: str | None = None, model_name: str | None = None,
                     config_file: str | pathlib.Path | None = None,
                     tokenizer_file: str | pathlib.Path | None = None) -> dict:
    """Exports a canonical single-file UHX3PACK pack to the merged loader v1 directory schema.

    The merged loader v1 (include/strata/exl3_loader.hpp, docs/EXL3_LOADER_CONFIG.md) can only
    represent directory packs with `manifest.json` format "exl3-pack" v1, an EXL3PK01 32-byte
    binary container, EXL3 matrices with integer K=1..8 and dense bf16/f16/f32 tensors.  It has
    no half-step K, no bias plane, no token/ngram embedding kinds and no v8 per-expert layout
    table.  This adapter fails closed on any such feature instead of silently dropping it; the
    canonical UHX3PACK pack remains the full format for kernel/quant/loader follow-up.
    """
    pf = PackFile(pathlib.Path(pack_path))
    if pf.expert_layouts:
        layers = ", ".join(str(l["layer"]) for l in pf.expert_layouts)
        raise PackError(f"loader v1 cannot represent v8 per-expert layout tables (layers {layers}); "
                        f"use canonical UHX3PACK and align loader v1 in the loader follow-up")
    if pf.embeddings:
        names = ", ".join(sorted(pf.embeddings))
        raise PackError(f"loader v1 cannot represent EXL3 embedding/ngram tables ({names}); "
                        f"use canonical UHX3PACK")
    entries: list[dict] = []   # {"name","kind",..., "planes":[(off,bytes,src_off)]}
    cursor = 32
    for m in sorted(pf.matrices.values(), key=lambda x: x["name"]):
        name = m["name"]
        if m["k2"] % 2 != 0:
            raise PackError(f"loader v1 cannot represent half-step K={m['k2']/2:g} matrix '{name}' "
                            f"(manifest v1 requires integer K=1..8)")
        if m["bias_bytes"]:
            raise PackError(f"loader v1 has no matrix bias plane for '{name}' (bias_bytes={m['bias_bytes']})")
        k, n, K = m["k"], m["n"], m["k2"] // 2
        tr_bytes = (k // 16) * (n // 16) * 32 * K
        suh_off = m["blob_offset"]
        svh_off = suh_off + 2 * k
        tr_off = svh_off + 2 * n
        planes = []
        cursor = align_up(cursor, 4)
        tr_plane = (cursor, tr_bytes, tr_off)
        cursor += tr_bytes
        cursor = align_up(cursor, 2)
        suh_plane = (cursor, 2 * k, suh_off)
        cursor += 2 * k
        cursor = align_up(cursor, 2)
        svh_plane = (cursor, 2 * n, svh_off)
        cursor += 2 * n
        entries.append({
            "name": name, "kind": "exl3", "k": k, "n": n, "K": K, "cb": m["cb"],
            "trellis": tr_plane, "suh": suh_plane, "svh": svh_plane,
            "planes": [tr_plane, suh_plane, svh_plane],
        })
    dtype_map = {"F16": "f16", "BF16": "bf16", "F32": "f32"}
    eb_map = {"f16": 2, "bf16": 2, "f32": 4}
    for d in sorted(pf.dense.values(), key=lambda x: x["name"]):
        name = d["name"]
        ldtype = dtype_map.get(d["dtype"])
        if ldtype is None:
            raise PackError(f"loader v1 cannot represent dense dtype '{d['dtype']}' for '{name}' "
                            f"(only bf16/f16/f32)")
        shape = list(d.get("shape") or [])
        if not shape:
            rows, cols = int(d.get("rows", 0)), int(d.get("cols", 0))
            if rows > 0 and cols > 0:
                shape = [rows, cols]
            elif rows > 0:
                shape = [rows]
            else:
                raise PackError(f"loader v1 needs a positive shape for dense tensor '{name}'")
        _require(all(_is_int(x) and 0 < x <= MAX_I32 for x in shape),
                 f"{name}: dense shape must be positive int32 dims")
        elems = 1
        for x in shape:
            elems *= x
        eb = eb_map[ldtype]
        _require(elems * eb == d["blob_bytes"],
                 f"{name}: dense bytes {d['blob_bytes']} != shape*dtype {elems * eb}")
        cursor = align_up(cursor, eb)
        plane = (cursor, d["blob_bytes"], d["blob_offset"])
        cursor += d["blob_bytes"]
        entries.append({
            "name": name, "kind": "dense", "dtype": ldtype, "shape": shape,
            "dense": plane, "planes": [plane],
        })
    _require(entries, "loader v1 requires at least one tensor; canonical pack has none")
    payload_end = cursor
    payload_bytes = payload_end - 32

    # config.json (canonical model_config or override)
    cfg_obj = None
    cfg_bytes = None
    if config_file is not None:
        cfg_path = pathlib.Path(config_file)
        _require(cfg_path.is_file(), f"config file not found: {cfg_path}")
        cfg_bytes = cfg_path.read_bytes()
        try:
            cfg_obj = json.loads(cfg_bytes.decode("utf-8"))
        except Exception as e:
            raise PackError(f"config file {cfg_path}: {e}") from e
        _require(isinstance(cfg_obj, dict), f"config file {cfg_path}: not an object")
    elif isinstance(pf.model_config, dict):
        cfg_obj = pf.model_config
        cfg_bytes = (json.dumps(cfg_obj, indent=2, sort_keys=True) + "\n").encode("utf-8")
    else:
        try:
            cfg_bytes = pf.read_aux_file("config.json")
            cfg_obj = json.loads(cfg_bytes.decode("utf-8"))
        except (PackError, ValueError) as e:
            raise PackError(f"loader v1 needs config.json (canonical model_config/aux/config override): {e}") from e
        _require(isinstance(cfg_obj, dict), "canonical aux config.json is not an object")
    fam = family or (cfg_obj.get("model_type") if isinstance(cfg_obj, dict) else None)
    _require(isinstance(fam, str) and fam, "loader v1 needs --family or model_type in config.json")

    # tokenizer/tokenizer.json (canonical aux tokenizer.json or override file/dir)
    if tokenizer_file is not None:
        tp = pathlib.Path(tokenizer_file)
        if tp.is_dir():
            tp = tp / "tokenizer.json"
        _require(tp.is_file(), f"tokenizer file not found: {tp}")
        tok_bytes = tp.read_bytes()
    else:
        tok_names = [f["name"] for f in pf.aux_files if f["name"].endswith("tokenizer.json")]
        _require(tok_names, "canonical pack has no tokenizer.json aux file (pass --tokenizer)")
        tok_bytes = pf.read_aux_file("tokenizer.json" if "tokenizer.json" in tok_names else tok_names[0])
    try:
        tok_obj = json.loads(tok_bytes.decode("utf-8"))
    except Exception as e:
        raise PackError(f"tokenizer.json invalid: {e}") from e
    _require(isinstance(tok_obj, dict), "tokenizer.json must be a JSON object")

    out = pathlib.Path(out_dir)
    if out.exists():
        _require(out.is_dir(), f"output path exists and is not a directory: {out}")
        _require(not any(out.iterdir()), f"output directory not empty: {out}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_bytes(cfg_bytes)
    (out / "tokenizer").mkdir(exist_ok=True)
    (out / "tokenizer" / "tokenizer.json").write_bytes(tok_bytes)
    # weights.bin: EXL3PK01 32 B header + payload streaming
    with open(out / "weights.bin", "wb") as wf:
        wf.write(struct.pack("<8sIIIIQ", b"EXL3PK01", 1, 32, 0, 0, payload_bytes))
        pos = 32
        all_planes = sorted(((e["name"], p) for e in entries for p in e["planes"]),
                            key=lambda x: x[1][0])
        for _, (off, nbytes, src_off) in all_planes:
            _require(off >= pos, "internal: overlapping adapter planes")
            _write_pad(wf, off - pos)
            _copy_slice(wf, str(pf.path), src_off, nbytes)
            pos = off + nbytes
        _write_pad(wf, payload_end - pos)
        _require(wf.tell() == payload_end, "internal: adapter payload size mismatch")

    def put_plane(p: tuple[int, int, int]) -> dict:
        return {"offset": p[0], "bytes": p[1]}

    tensors = []
    for e in entries:
        if e["kind"] == "exl3":
            tensors.append({
                "name": e["name"], "kind": "exl3", "k": e["k"], "n": e["n"], "K": e["K"], "cb": e["cb"],
                "trellis": put_plane(e["trellis"]), "suh": put_plane(e["suh"]),
                "svh": put_plane(e["svh"]),
            })
        else:
            tensors.append({
                "name": e["name"], "kind": "dense", "dtype": e["dtype"], "shape": e["shape"],
                "dense": put_plane(e["dense"]),
            })
    manifest = {
        "format": "exl3-pack", "version": 1, "family": fam,
        "data_file": "weights.bin", "config_path": "config.json",
        "tokenizer_path": "tokenizer", "tensors": tensors,
    }
    if model_name:
        manifest["model_name"] = model_name
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return {"out_dir": str(out), "family": fam, "tensors": len(tensors), "weights_bytes": payload_end,
            "canonical_pack": str(pf.path)}


# ------------------------------------------------------------------------------------------------
# synthetic fixtures
def make_fixture(out_dir: pathlib.Path, seed: int = 1234) -> dict:
    """Writes a deterministic synthetic ExLlamaV3-format checkpoint directory."""
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    def rnd_bits(n: int, lo: int = 0x2000, span: int = 0x0FFF) -> np.ndarray:
        return (lo + rng.integers(0, span, size=n)).astype(np.uint16)

    def trellis(kt: int, nt: int, k2: int) -> np.ndarray:
        words = 8 * k2
        raw = rng.integers(0, 65536, size=(kt, nt, words), dtype=np.uint16)
        return raw.view("<i2")

    def mk_matrix(base: str, k: int, n: int, K, cb: int, tensors: list) -> None:
        k2 = int(round(2 * K))
        _require(cb_k2_valid(cb, k2), f"fixture: bad K/cb ({K}, {cb}); half steps require mul1")
        suh = rnd_bits(k, 0x2000).view("<f2")
        svh = rnd_bits(n, 0x3C00, 0x03FF).view("<f2")
        tr = trellis(k // 16, n // 16, k2)
        tensors.append((base + ".suh", "F16", [k], suh.tobytes()))
        tensors.append((base + ".svh", "F16", [n], svh.tobytes()))
        tensors.append((base + ".trellis", "I16", [k // 16, n // 16, 8 * k2], tr.tobytes()))
        if cb == CB_MUL1:
            tensors.append((base + ".mul1", "I32", [], struct.pack("<I", MUL1_MULT)))
        elif cb == CB_MCG:
            tensors.append((base + ".mcg", "I32", [], struct.pack("<I", MCG_MULT)))

    tensors: list[tuple[str, str, list[int], bytes]] = []
    # dense tensor
    dense = rng.standard_normal(256).astype("<f2")
    tensors.append(("model.norm.weight", "F16", [256], dense.tobytes()))
    # non-expert EXL3 matrices: K=4 mul1, K=1.5 mul1, K=3 mcg, K=2 3inst
    mk_matrix("model.layers.0.self_attn.q_proj", 256, 256, 4, CB_MUL1, tensors)
    q_bias = rnd_bits(256, 0, 0x0FFF).view("<f2")
    tensors.append(("model.layers.0.self_attn.q_proj.bias", "F16", [256], q_bias.tobytes()))
    mk_matrix("model.layers.0.self_attn.k_proj", 128, 128, 1.5, CB_MUL1, tensors)
    mk_matrix("model.layers.0.self_attn.v_proj", 128, 128, 3, CB_MCG, tensors)
    mk_matrix("model.layers.0.self_attn.o_proj", 128, 128, 2, CB_3INST, tensors)
    # expert layer 0: 2 experts, v8 mixed rates/types
    for e in range(2):
        guK = 3 if e == 0 else 4
        dK = 2 if e == 0 else 1.5
        mk_matrix(f"model.layers.0.mlp.experts.{e}.gate_proj", 256, 128, guK, CB_MUL1, tensors)
        mk_matrix(f"model.layers.0.mlp.experts.{e}.up_proj", 256, 128, guK, CB_MUL1, tensors)
        mk_matrix(f"model.layers.0.mlp.experts.{e}.down_proj", 128, 256, dK, CB_MUL1, tensors)
    # token embedding (EXL3 ring format): rows 8, dim 256, K=2
    K = 2
    rows = 8
    row_words = 1 + 16 * K
    emb_tr = rng.integers(0, 65536, size=(rows, row_words), dtype=np.uint16)
    emb_tr[:, 0] = (0x3C00 + rng.integers(0, 0x03FF, size=rows)).astype(np.uint16)
    emb_tr = emb_tr.view("<i2")
    signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float16), size=(1, EMBED_GROUP_DIM))
    tensors.append(("model.embed_tokens.trellis", "I16", [rows, row_words], emb_tr.tobytes()))
    tensors.append(("model.embed_tokens.signs", "F16", [1, EMBED_GROUP_DIM], signs.tobytes()))
    write_safetensors(out_dir / "model.safetensors", tensors, metadata={"format": "pt"})

    # ngram table file: rows 16, dim 160, K=2, 4 heads
    nK, ndim, nrows, nheads = 2, 160, 16, 4
    nrw = 1 + ndim * nK // 16
    ntr = rng.integers(0, 65536, size=(nrows, nrw), dtype=np.uint16)
    ntr[:, 0] = (0x3C00 + rng.integers(0, 0x03FF, size=nrows)).astype(np.uint16)
    ntr = ntr.view("<i2")
    hb = rnd_bits(nheads * ndim, 0, 0x0FFF).view("<f2")
    ho = np.array([0, 4, 8, 12], dtype="<i8")
    hv = np.array([4, 4, 4, 4], dtype="<i8")
    lm = np.array([1], dtype="<i8")
    prefix = "model.layers.1.ple.ple_embedding.ngram_embedding"
    ng_tensors = [
        (prefix + ".trellis", "I16", [nrows, nrw], ntr.tobytes()),
        (prefix + ".head_bias", "F16", [nheads, ndim], hb.tobytes()),
        (prefix + ".head_offsets", "I64", [nheads], ho.tobytes()),
        (prefix + ".head_vocab_sizes", "I64", [nheads], hv.tobytes()),
        (prefix + ".layer_multipliers", "I64", [1], lm.tobytes()),
    ]
    write_safetensors(out_dir / "ngram_embedding.safetensors", ng_tensors, metadata={
        "format": "exl3_ngram_trellis", "version": "1", "K": str(nK), "codebook": "mul1",
        "codebook_scale": "heuristic", "row_dim": str(ndim), "rows": str(nrows),
        "shard_rows": str(nrows), "source": "synthetic-fixture",
    })
    cfg = {
        "architectures": ["SyntheticExl3ForCausalLM"],
        "hidden_size": 256,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "vocab_size": 8,
        "eos_token_id": 2,
        "ngram_size": 3,
        "heads_per_ngram": 2,
        "quantization_config": {"quant_method": "exl3", "version": "1.7.6", "bits": 4,
                                "head_bits": 6, "codebook": "mul1"},
    }
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n")
    (out_dir / "tokenizer.json").write_text(json.dumps({"version": "1.0", "model": {"vocab": {}}}) + "\n")
    (out_dir / "tokenizer_config.json").write_text(json.dumps({"bos_token": "<s>"}) + "\n")
    return {"dir": str(out_dir), "config": cfg, "tensors": [t[0] for t in tensors],
            "ngram_tensors": [t[0] for t in ng_tensors]}


# ------------------------------------------------------------------------------------------------
# synthetic LFM3-shaped ExLlamaV3 quantized checkpoint fixture (exact LFM3 tensor names from
# tools/exl3_bootstrap.py hf_name; small 128-multiple dims, no real weights). Used by the
# converter -> canonical loader -> CPU oracle end-to-end host test.
def make_lfm3_fixture(out_dir: pathlib.Path, seed: int = 1234) -> dict:
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    H, F, V, NH, NKV, HD, L = 256, 768, 128, 4, 2, 64, 2
    tensors: list[tuple[str, str, list[int], bytes]] = []
    matrix_names: list[str] = []
    dense_names: list[str] = []

    def add_dense(name: str, dtype: str, shape: list[int], nbytes: int | None = None) -> None:
        count = int(np.prod(shape, dtype=np.int64))
        raw = rng.bytes(count * DTYPE_SIZE[dtype] if nbytes is None else nbytes)
        tensors.append((name, dtype, shape, raw))
        dense_names.append(name)

    def add_matrix(base: str, k: int, n: int, K: int, cb: int = CB_MUL1) -> None:
        k2 = 2 * K
        _require(cb_k2_valid(cb, k2), f"lfm3 fixture: bad K/cb ({K}, {cb})")
        suh = (0x2000 + rng.integers(0, 0x0FFF, size=k, dtype=np.uint16)).astype("<u2")
        svh = (0x3C00 + rng.integers(0, 0x03FF, size=n, dtype=np.uint16)).astype("<u2")
        tr = rng.integers(0, 65536, size=(k // 16, n // 16, 8 * k2), dtype=np.uint16).astype("<i2")
        tensors.append((base + ".suh", "F16", [k], suh.tobytes()))
        tensors.append((base + ".svh", "F16", [n], svh.tobytes()))
        tensors.append((base + ".trellis", "I16", [k // 16, n // 16, 8 * k2], tr.tobytes()))
        if cb == CB_MUL1:
            tensors.append((base + ".mul1", "I32", [], struct.pack("<I", MUL1_MULT)))
        elif cb == CB_MCG:
            tensors.append((base + ".mcg", "I32", [], struct.pack("<I", MCG_MULT)))
        matrix_names.append(base)

    add_dense("model.embed_tokens.weight", "BF16", [V, H])
    add_dense("model.embedding_norm.weight", "F32", [H])
    add_dense("model.rotary_emb.inv_freq", "F32", [HD // 2])
    for i in range(L):
        p = f"model.layers.{i}"
        for norm, dim in (("operator_norm.weight", H), ("ffn_norm.weight", H),
                          ("post_operator_norm.weight", H), ("post_ffn_norm.weight", H),
                          ("self_attn.q_norm.weight", HD), ("self_attn.k_norm.weight", HD)):
            add_dense(f"{p}.{norm}", "F32", [dim])
        add_matrix(f"{p}.feed_forward.w1", H, F, 4)
        add_matrix(f"{p}.feed_forward.w3", H, F, 4)
        add_matrix(f"{p}.feed_forward.w2", F, H, 4)
        add_matrix(f"{p}.conv.in_proj", H, H, 4)
        add_matrix(f"{p}.conv.out_proj", H, H, 4)
        add_dense(f"{p}.conv.conv.weight", "BF16", [H, 1, 7])
        add_matrix(f"{p}.self_attn.q_proj", H, NH * HD, 4)
        add_matrix(f"{p}.self_attn.k_proj", H, NKV * HD, 4)
        add_matrix(f"{p}.self_attn.v_proj", H, NKV * HD, 4)
        add_matrix(f"{p}.self_attn.o_proj", NH * HD, H, 4)
        # LFM3 attn_gate outputs 16 per-head gates: non-128-aligned, stays dense BF16
        add_dense(f"{p}.self_attn.gate_proj.weight", "BF16", [16, H])
    # ExLlamaV3 default -hb 6 saves a separate quantized lm_head (config untying tie_word_embeddings)
    add_matrix("lm_head", H, V, 6)
    write_safetensors(out_dir / "model.safetensors", tensors, metadata={"format": "pt"})
    cfg = {
        "architectures": ["Lfm3ForCausalLM"], "model_type": "lfm3",
        "hidden_size": H, "intermediate_size": F, "num_hidden_layers": L,
        "num_attention_heads": NH, "num_key_value_heads": NKV, "head_dim": HD, "vocab_size": V,
        "max_position_embeddings": 128000, "initializer_range": 0.02, "norm_eps": 1e-5,
        "conv_L_cache": 7, "conv_bias": False, "use_sandwich_norm": True, "use_cache": True,
        "sliding_window": 256, "layer_types": ["conv", "full_attention"],
        "rope_parameters": {"full_attention": {"rope_type": "default", "rope_theta": 1e6,
                                               "partial_rotary_factor": 0.5},
                            "sliding_attention": {"rope_type": "default", "rope_theta": 1e4}},
        "bos_token_id": 124894, "eos_token_id": 124900, "pad_token_id": 124893,
        "tie_word_embeddings": False,
        "quantization_config": {"quant_method": "exl3", "version": "1.7.6", "bits": 4,
                                "head_bits": 6, "embed_bits": 16, "codebook": "mul1"},
    }
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n")
    tok = {"version": "1.0",
           "model": {"type": "BPE", "vocab": {}, "merges": [], "ignore_merges": True},
           "added_tokens": []}
    (out_dir / "tokenizer.json").write_text(json.dumps(tok, separators=(",", ":")) + "\n")
    (out_dir / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "TokenizersBackend"}) + "\n")
    return {"dir": str(out_dir), "config": cfg, "matrix_names": sorted(matrix_names),
            "dense_names": sorted(dense_names),
            "tensors": sorted(t[0] for t in tensors)}


# ------------------------------------------------------------------------------------------------
# selftest / CLI
def cmd_verify(a) -> int:
    try:
        pf = PackFile(pathlib.Path(a.pack), validate=True)
    except PackError as e:
        print(f"VERIFY FAILED: {e}", file=sys.stderr)
        return 1
    s = pf.summary()
    if a.json is not None:
        js = json.dumps(s, indent=2, sort_keys=True) + "\n"
        if a.json in ("-", ""):
            sys.stdout.write(js)
            return 0
        pathlib.Path(a.json).write_text(js)
    if not getattr(a, "quiet", False):
        print(f"OK {a.pack}: {s['file_bytes']} bytes, matrices={s['matrices']} dense={s['dense']} "
              f"token_emb={s['token_embeddings']} ngram={s['ngram_tables']} "
              f"expert_layers={s['expert_layers']} experts={s['experts']} files={s['aux_files']}")
    return 0


def cmd_convert(a) -> int:
    try:
        rep = convert_checkpoint(a.checkpoint, a.out, hidden_size=a.hidden_size,
                                 config_file=a.config, tokenizer_file=a.tokenizer)
    except PackError as e:
        print(f"CONVERT FAILED: {e}", file=sys.stderr)
        return 1
    if a.json:
        pathlib.Path(a.json).write_text(json.dumps(rep, indent=2, sort_keys=True) + "\n")
    print(f"wrote {a.out}: {rep['bytes']} bytes; matrices={len(rep['matrices'])} "
          f"token_emb={len(rep['token_embeddings'])} ngram={len(rep['ngram_tables'])} "
          f"expert_layers={len(rep['expert_layers'])} dense={len(rep['dense'])} "
          f"aux={len(rep['aux_files'])}")
    return 0


def cmd_decode(a) -> int:
    try:
        pf = PackFile(pathlib.Path(a.pack))
        if a.layer is not None or a.expert is not None or a.role is not None:
            _require(a.layer is not None and a.expert is not None and a.role is not None,
                     "--layer, --expert and --role must be given together")
            _require(a.role in ("gate", "up", "down"), "role must be gate, up or down")
            lay = next((l for l in pf.expert_layouts if l["layer"] == a.layer), None)
            _require(lay is not None, f"no expert layer {a.layer}")
            md = pf.expert_matrix_desc(lay, a.expert, ("gate", "up", "down").index(a.role))
            blob = pf.read_at(md["blob_offset"], md["blob_bytes"])
            if a.weight:
                arr = decode_matrix_weight_f32(md["k"], md["n"], md["k2"], md["cb"], blob)
            else:
                arr = decode_matrix_inner_f32(md["k"], md["n"], md["k2"], md["cb"], blob)
        else:
            _require(a.name is not None and a.name in pf.matrices, f"unknown matrix {a.name}")
            arr = pf.decode_weight_f32(a.name) if a.weight else pf.decode_inner_f32(a.name)
    except PackError as e:
        print(f"DECODE FAILED: {e}", file=sys.stderr)
        return 1
    np.asarray(arr, dtype="<f4").tofile(a.out)
    print(f"wrote {a.out}: {arr.shape} float32")
    return 0


def cmd_export_loader_v1(a) -> int:
    try:
        rep = export_loader_v1(a.pack, a.out_dir, family=a.family, model_name=a.model_name,
                               config_file=a.config, tokenizer_file=a.tokenizer)
    except PackError as e:
        print(f"EXPORT FAILED: {e}", file=sys.stderr)
        return 1
    if a.json:
        pathlib.Path(a.json).write_text(json.dumps(rep, indent=2, sort_keys=True) + "\n")
    print(f"wrote loader-v1 dir {a.out_dir}: family={rep['family']} tensors={rep['tensors']} "
          f"weights_bytes={rep['weights_bytes']}")
    return 0


def cmd_fixture(a) -> int:
    r = make_fixture(pathlib.Path(a.out_dir), seed=a.seed)
    print(f"wrote synthetic ExLlamaV3 checkpoint to {r['dir']} "
          f"({len(r['tensors'])} tensors + {len(r['ngram_tensors'])} ngram tensors)")
    return 0


def selftest(tmp: pathlib.Path) -> None:
    rng = np.random.default_rng(7)
    # codebook matches C++ later via cross test; here deterministic sanity
    for cb in range(3):
        bits = codebook_f16_bits(cb, np.array([0, 1, 1234, 65535], dtype=np.uint16))
        _require(bits.dtype == np.uint16 and bits.shape == (4,), "codebook shape")
    # tile roundtrip all k2
    for k2 in VALID_K2:
        nw = 8 * k2
        words = rng.integers(0, 65536, size=(6, nw), dtype=np.uint16)
        states = unpack_tile_states(k2, words)
        back = pack_tile_states(k2, states)
        _require(np.array_equal(words, back), f"tile roundtrip k2={k2}")
    # ring roundtrip
    for K in (1, 2, 3, 4, 8):
        dim = 16 * K
        states = rng.integers(0, 65536, size=(4, dim), dtype=np.uint16)
        rows = pack_ring_states(K, dim, states, np.array([0x3C00] * 4, dtype=np.uint16))
        got = unpack_ring_states(K, dim, rows)
        mask = (1 << K) - 1
        _require(np.array_equal(states & mask, got & mask), f"ring roundtrip K={K}")
    # matrix blob decode + weight shape
    k, n = 128, 256
    for cb in range(3):
        for K in (1, 2, 3, 4, 8):
            k2 = 2 * K
            suh = rng.integers(0x2000, 0x2FFF, size=k, dtype=np.uint16)
            svh = rng.integers(0x3C00, 0x3FFF, size=n, dtype=np.uint16)
            tr = rng.integers(0, 65536, size=(k // 16, n // 16, 8 * k2), dtype=np.uint16)
            blob = suh.tobytes() + svh.tobytes() + tr.tobytes()
            inner = decode_matrix_inner_f32(k, n, k2, cb, blob).astype(np.float32)
            w = decode_matrix_weight_f32(k, n, k2, cb, blob).astype(np.float32)
            _require(inner.shape == (k, n) and w.shape == (k, n) and np.isfinite(w).all(),
                     f"matrix decode cb={cb} K={K}")
    # negctl: half-step non-mul1 type ids rejected
    for bad_cb in (CB_3INST, CB_MCG):
        try:
            exl3_type_id(bad_cb, 3)
        except PackError:
            pass
        else:
            raise PackError("negctl: half-step non-mul1 type id accepted")
    # pack write/read roundtrip
    b = PackBuilder()
    b.model_config = {"hidden_size": 128, "model_type": "synthetic"}
    b.source = {"tool": "selftest"}
    b.add_matrix("m.q", 128, 128, 8, CB_MUL1,
                 rng.integers(0x2000, 0x2FFF, 128, dtype=np.uint16),
                 rng.integers(0x3C00, 0x3FFF, 128, dtype=np.uint16),
                 rng.integers(0, 65536, size=(8, 8, 64), dtype=np.uint16))
    b.add_matrix("m.k", 128, 128, 3, CB_MUL1,
                 rng.integers(0x2000, 0x2FFF, 128, dtype=np.uint16),
                 rng.integers(0x3C00, 0x3FFF, 128, dtype=np.uint16),
                 rng.integers(0, 65536, size=(8, 8, 24), dtype=np.uint16))
    p = tmp / "selftest.exl3pack"
    b.write(p)
    pf = PackFile(p)
    _require(pf.matrices["m.q"]["k"] == 128 and pf.matrices["m.k"]["k2"] == 3, "pack roundtrip")
    # negctl: mutate manifest k2 -> 9 must fail
    raw = bytearray(p.read_bytes())
    man_off = pf.manifest_offset
    idx = raw.find(b'"k2":8', man_off, man_off + pf.manifest_bytes)
    _require(idx >= 0, "negctl needle")
    raw[idx + 5] = ord("9")
    bad = tmp / "bad.exl3pack"
    bad.write_bytes(bytes(raw))
    try:
        PackFile(bad)
    except PackError:
        pass
    else:
        raise PackError("negctl: invalid k2=9 accepted")
    # converter roundtrip on synthetic fixture
    fx = tmp / "fixture"
    make_fixture(fx)
    p1 = tmp / "conv1.exl3pack"
    p2 = tmp / "conv2.exl3pack"
    convert_checkpoint(fx, p1)
    convert_checkpoint(fx, p2)
    _require(p1.read_bytes() == p2.read_bytes(), "converter not deterministic")
    cp = PackFile(p1)
    _require(len(cp.expert_layouts) == 1 and cp.expert_layouts[0]["n_experts"] == 2, "fixture experts")
    _require(len(cp.matrices) == 4 and cp.embeddings["model.embed_tokens"]["swappable"] is True,
             "fixture tensors")
    # decode embedding rows
    emb = cp.decode_embedding_rows("model.embed_tokens", [0, 7])
    _require(emb.shape == (2, 256) and np.isfinite(emb).all(), "token embedding decode")
    ng = cp.decode_embedding_rows("model.layers.1.ple.ple_embedding.ngram_embedding", [0, 5, 15])
    _require(ng.shape == (3, 160) and np.isfinite(ng).all(), "ngram decode")
    # negctl: malformed checkpoint rejected
    badfx = tmp / "badfx"
    badfx.mkdir()
    write_safetensors(badfx / "model.safetensors", [
        ("m.trellis", "I16", [8, 8, 72], b"\0" * (8 * 8 * 72 * 2)),
        ("m.suh", "F16", [128], b"\0" * 256),
        ("m.svh", "F16", [128], b"\0" * 256),
        ("m.mul1", "I32", [], struct.pack("<I", MUL1_MULT)),
    ])
    try:
        convert_checkpoint(badfx, tmp / "should_not_exist.exl3pack")
    except PackError:
        pass
    else:
        raise PackError("negctl: unsupported K=4.5 (k2=9) accepted")
    print("EXL3 PACK PY SELFTEST OK")


def cmd_selftest(a) -> int:
    if a.keep:
        tmp = pathlib.Path(a.keep)
        tmp.mkdir(parents=True, exist_ok=True)
        selftest(tmp)
    else:
        with tempfile.TemporaryDirectory(prefix="exl3_pack_selftest_") as d:
            selftest(pathlib.Path(d))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("verify")
    v.add_argument("--pack", required=True)
    v.add_argument("--json", nargs="?", const="-")
    v.add_argument("--quiet", action="store_true")
    v.set_defaults(fn=cmd_verify)
    ins = sub.add_parser("inspect")
    ins.add_argument("--pack", required=True)
    ins.add_argument("--json", nargs="?", const="-")
    ins.set_defaults(fn=cmd_verify)
    c = sub.add_parser("convert")
    c.add_argument("--checkpoint", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--hidden-size", type=int, default=None)
    c.add_argument("--config", default=None, help="config.json override (embedded as aux + model_config)")
    c.add_argument("--tokenizer", default=None, help="tokenizer.json override (file or dir; embedded aux)")
    c.add_argument("--json")
    c.set_defaults(fn=cmd_convert)
    d = sub.add_parser("decode")
    d.add_argument("--pack", required=True)
    d.add_argument("--name")
    d.add_argument("--layer", type=int)
    d.add_argument("--expert", type=int)
    d.add_argument("--role")
    d.add_argument("--weight", action="store_true")
    d.add_argument("--out", required=True)
    d.set_defaults(fn=cmd_decode)
    ex = sub.add_parser("export-loader-v1")
    ex.add_argument("--pack", required=True)
    ex.add_argument("--out-dir", required=True)
    ex.add_argument("--family")
    ex.add_argument("--model-name")
    ex.add_argument("--config")
    ex.add_argument("--tokenizer")
    ex.add_argument("--json")
    ex.set_defaults(fn=cmd_export_loader_v1)
    f = sub.add_parser("fixture")
    f.add_argument("--out-dir", required=True)
    f.add_argument("--seed", type=int, default=1234)
    f.set_defaults(fn=cmd_fixture)
    s = sub.add_parser("selftest")
    s.add_argument("--keep")
    s.set_defaults(fn=cmd_selftest)
    a = ap.parse_args()
    try:
        return a.fn(a)
    except PackError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
