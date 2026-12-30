#!/usr/bin/env python3
"""Minimal pure-Python safetensors reader/writer (no torch, no safetensors package).

Supports the dtypes the bootstrap needs (BF16, F16, F32, I16, I32, U16, U32, I64, U64, I8, U8) and streaming writes
from a source file range so a 3.4 GB GGUF can be emitted to a safetensors file with bounded RAM. Follows the
safetensors layout: 8-byte little-endian header length, JSON header (padded with spaces to an 8-byte boundary),
then contiguous raw tensor data; data_offsets are relative to the first data byte.
"""
from __future__ import annotations

import json
import pathlib
import struct
from typing import Iterable

DTYPE_ITEMSIZE = {
    "BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1,
    "U16": 2, "I16": 2, "F16": 2, "BF16": 2,
    "U32": 4, "I32": 4, "F32": 4,
    "U64": 8, "I64": 8, "F64": 8,
}
COPY_CHUNK = 8 << 20


class SafeTensorsError(Exception):
    pass


def _prod(shape) -> int:
    n = 1
    for d in shape:
        n *= int(d)
    return n


def _pad_header(raw: bytes) -> bytes:
    pad = (-len(raw)) % 8
    return raw + b" " * pad


def write_safetensors(path, tensors: Iterable[dict], metadata: dict[str, str] | None = None) -> dict:
    """Write a safetensors file.

    Each tensor dict: {"name", "dtype", "shape", "data"} where data is bytes of the exact tensor size, or
    {"source": path, "offset": byte offset, "nbytes": size} for a streaming copy from an existing file.
    Returns the parsed header (including computed data_offsets).
    """
    path = pathlib.Path(path)
    entries = []
    for t in tensors:
        dt = t["dtype"]
        if dt not in DTYPE_ITEMSIZE:
            raise SafeTensorsError(f"{t['name']}: unsupported dtype {dt}")
        shape = [int(x) for x in t["shape"]]
        want = _prod(shape) * DTYPE_ITEMSIZE[dt]
        if "data" in t:
            data = bytes(t["data"])
            if len(data) != want:
                raise SafeTensorsError(f"{t['name']}: {len(data)} bytes, {dt} {shape} wants {want}")
            entries.append((t["name"], dt, shape, data, None, None, want))
        else:
            nbytes = int(t["nbytes"])
            if nbytes != want:
                raise SafeTensorsError(f"{t['name']}: nbytes {nbytes}, {dt} {shape} wants {want}")
            entries.append((t["name"], dt, shape, None, pathlib.Path(t["source"]), int(t["offset"]), want))
    entries.sort(key=lambda e: e[0])
    names = [e[0] for e in entries]
    if len(set(names)) != len(names):
        raise SafeTensorsError("duplicate tensor names")
    header: dict = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    off = 0
    for name, dt, shape, *_rest, want in entries:
        header[name] = {"dtype": dt, "shape": shape, "data_offsets": [off, off + want]}
        off += want
    raw = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    padded = _pad_header(raw)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as out:
        out.write(struct.pack("<Q", len(padded)))
        out.write(padded)
        for name, dt, shape, data, src, soff, want in entries:
            if data is not None:
                out.write(data)
                continue
            with open(src, "rb") as f:
                f.seek(soff)
                left = want
                while left > 0:
                    chunk = f.read(min(COPY_CHUNK, left))
                    if not chunk:
                        raise SafeTensorsError(f"{name}: short read from {src} at {soff} (need {want})")
                    out.write(chunk)
                    left -= len(chunk)
    return header


class SafeTensorsFile:
    """Read-only view of a safetensors file (header + tensor byte ranges)."""

    def __init__(self, path):
        self.path = pathlib.Path(path)
        self.file_size = self.path.stat().st_size
        with open(self.path, "rb") as f:
            (hlen,) = struct.unpack("<Q", f.read(8))
            if hlen == 0 or hlen > 100 << 20:
                raise SafeTensorsError(f"{self.path.name}: implausible header length {hlen}")
            raw = f.read(hlen)
        if len(raw) != hlen:
            raise SafeTensorsError(f"{self.path.name}: short header read")
        try:
            header = json.loads(raw.decode("utf-8"))
        except Exception as e:
            raise SafeTensorsError(f"{self.path.name}: invalid header JSON: {e}") from None
        if not isinstance(header, dict):
            raise SafeTensorsError(f"{self.path.name}: header is not an object")
        self.header = header
        self.metadata = header.get("__metadata__", {})
        self.data_start = 8 + hlen
        self.tensors: dict[str, dict] = {}
        spans = []
        for name, v in header.items():
            if name == "__metadata__":
                continue
            if not isinstance(v, dict):
                raise SafeTensorsError(f"{name}: entry is not an object")
            dt, shape, offs = v.get("dtype"), v.get("shape"), v.get("data_offsets")
            if dt not in DTYPE_ITEMSIZE or not isinstance(shape, list) or not isinstance(offs, list) or len(offs) != 2:
                raise SafeTensorsError(f"{name}: malformed dtype/shape/data_offsets")
            a, b = int(offs[0]), int(offs[1])
            want = _prod(shape) * DTYPE_ITEMSIZE[dt]
            if b - a != want:
                raise SafeTensorsError(f"{name}: extent {b - a} != {dt} {shape} ({want})")
            if a < 0 or b < a:
                raise SafeTensorsError(f"{name}: invalid offsets {a},{b}")
            spans.append((a, b, name))
            self.tensors[name] = {"dtype": dt, "shape": shape, "data_offsets": [a, b], "nbytes": want}
        spans.sort()
        end = 0
        for a, b, name in spans:
            if a != end:
                raise SafeTensorsError(f"{name}: data offset {a}, expected {end} (gap/overlap in header)")
            end = b
        if self.data_start + end > self.file_size:
            raise SafeTensorsError(f"{self.path.name}: data end {self.data_start + end} past file size {self.file_size}")
        self.data_end = end

    def read_bytes(self, name: str) -> bytes:
        t = self.tensors[name]
        a, b = t["data_offsets"]
        with open(self.path, "rb") as f:
            f.seek(self.data_start + a)
            data = f.read(b - a)
        if len(data) != b - a:
            raise SafeTensorsError(f"{name}: short read")
        return data

    def iter_chunks(self, name: str, chunk: int = COPY_CHUNK):
        t = self.tensors[name]
        a, b = t["data_offsets"]
        with open(self.path, "rb") as f:
            f.seek(self.data_start + a)
            left = b - a
            while left > 0:
                data = f.read(min(chunk, left))
                if not data:
                    raise SafeTensorsError(f"{name}: short read")
                yield data
                left -= len(data)
