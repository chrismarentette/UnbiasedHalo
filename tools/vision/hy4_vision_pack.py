#!/usr/bin/env python3
"""Convert Tencent Hy4-Flash mmproj GGUF into Hy4-Flash-Vision.strata (profile 3, VisionShard).

The engine (src/hy4flash/run/hy4_vision.h + hy4_vision.hip.h) expects one .strata container:
  * header profile 3, 4 KiB page layout (section table at 0x10)
  * Section 0: zstd-compressed JSON manifest (vision_config, image token ids, 441 tensor entries)
  * Section 1: tensor bytes, offsets relative to Section 1, 64-byte aligned
  * every weight the HIP kernels read as __half is stored F16; every scalar/bias/norm is stored F32

Source tensors (GGUF clip projectors made by llama.cpp for hy_v4_flash):
  v.patch_embd.weight        [patch,patch,3,H]  -> vit.embeddings.patch_embedding.weight          F16
  v.patch_embd.bias          [H]                -> vit.embeddings.patch_embedding.bias            F32
  v.position_embd.weight     [H,grid*grid]      -> vit.embeddings.position_embedding.weight      F16 (+ dummy cls row)
  v.blk.N.ln1.* / ln2.*                         -> vit.layers.N.input/post_attention_layernorm.*  F32
  v.blk.N.attn_{q,k,v,out}.weight / .bias       -> vit.layers.N.self_attn.{q,k,v,o}_proj.*        F16 / F32
  v.blk.N.ffn_{up,down}.weight / .bias          -> vit.layers.N.mlp.{dense_h_to_4h,dense_4h_to_h}.* F16 / F32
  mm.pre_norm.weight         [H]                -> vit.perceive.norm.weight                       F32
  mm.0.weight                [m,m,H,H*m*m]      -> vit.perceive.proj.0.weight                      F16
  mm.0.bias                  [H*m*m]            -> vit.perceive.proj.0.bias                        F32
  mm.2.weight                [1,1,H*m*m,O]      -> vit.perceive.proj.2.weight                      F16
  mm.2.bias                  [O]                -> vit.perceive.proj.2.bias                        F32
  v.image_newline            [O]                -> vit.perceive.image_newline                      F32

The position table in the GGUF is the 128x128 patch grid only (16384 rows). The engine's k_posemb skips
row 0 as a class row (t = tab + D) and bilinearly samples the 128x128 grid from rows 1..16384, i.e. it
reads a 16385-row table (128*128 + 1). The converter prepends one zero class row so the kernel never reads
past the tensor; row 0 is never sampled.

Deterministic: sorted tensor names, fixed 64-byte alignment, fixed zstd level. No network, no GPU.
"""
from __future__ import annotations

import argparse
import ctypes
import ctypes.util
import hashlib
import json
import pathlib
import struct
import sys
from typing import Any

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import gguf_reader as G  # noqa: E402

MAGIC = b"STRATA\x00\x01"
PAGE = 4096
HEADER_TABLE = 0x10
TENSOR_ALIGN = 64
DEFAULT_IMAGE_TOKENS = {
    "image_token_id": 120120,
    "image_start_token_id": 120118,
    "image_end_token_id": 120119,
    "image_newline_token_id": 120121,
}


class PackError(RuntimeError):
    pass


def _align(n: int, a: int) -> int:
    return (n + a - 1) // a * a


def _bf16_to_f16(raw: bytes) -> bytes:
    u16 = np.frombuffer(raw, dtype="<u2")
    f32 = (u16.astype(np.uint32) << 16).view("<f4")
    return f32.astype("<f2").tobytes()


def _convert_tensor(raw: bytes, source_type: str, target_dtype: str, *, prepend_cls_row: int = 0) -> bytes:
    """Coerce a contiguous little-endian GGUF tensor to the shard dtype, preserving element order."""
    if source_type == "BF16":
        if target_dtype != "F16":
            raise PackError("BF16 source can only be converted to F16")
        out = _bf16_to_f16(raw)
    elif source_type == "F16":
        out = raw if target_dtype == "F16" else np.frombuffer(raw, dtype="<f2").astype("<f4").tobytes()
    elif source_type == "F32":
        out = np.frombuffer(raw, dtype="<f4").astype("<f2").tobytes() if target_dtype == "F16" else raw
    else:
        raise PackError(f"unsupported source dtype {source_type}")
    if prepend_cls_row:
        row_bytes = prepend_cls_row * (2 if target_dtype == "F16" else 4)
        out = bytes(row_bytes) + out
    return out


def _zstd_compress(data: bytes, level: int = 19) -> bytes:
    lib = ctypes.util.find_library("zstd")
    for name in filter(None, [lib, "libzstd.so.1", "libzstd.so"]):
        try:
            z = ctypes.CDLL(name)
            break
        except OSError:
            continue
    else:
        raise PackError("libzstd not found (needed to compress the Section 0 manifest)")
    z.ZSTD_compressBound.argtypes = [ctypes.c_size_t]
    z.ZSTD_compressBound.restype = ctypes.c_size_t
    z.ZSTD_compress.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    z.ZSTD_compress.restype = ctypes.c_size_t
    z.ZSTD_isError.argtypes = [ctypes.c_size_t]
    z.ZSTD_isError.restype = ctypes.c_uint
    cap = z.ZSTD_compressBound(len(data))
    dst = ctypes.create_string_buffer(cap)
    n = z.ZSTD_compress(dst, cap, data, len(data), level)
    if z.ZSTD_isError(n):
        raise PackError("zstd compression failed")
    return dst.raw[:n]


def _vision_cfg(md: dict[str, Any]) -> dict[str, Any]:
    def need(k: str):
        if k not in md:
            raise PackError(f"mmproj metadata missing {k}")
        return md[k]

    if need("general.architecture") != "clip":
        raise PackError("not a clip mmproj (general.architecture != clip)")
    if not need("clip.has_vision_encoder"):
        raise PackError("mmproj has no vision encoder")
    if need("clip.projector_type") != "hy_v4_flash":
        raise PackError(f"unsupported clip.projector_type {md['clip.projector_type']!r} (expected hy_v4_flash)")
    hidden = int(need("clip.vision.embedding_length"))
    heads = int(need("clip.vision.attention.head_count"))
    ffn = int(need("clip.vision.feed_forward_length"))
    layers = int(need("clip.vision.block_count"))
    patch = int(need("clip.vision.patch_size"))
    merge = int(need("clip.vision.spatial_merge_size"))
    out_hidden = int(need("clip.vision.projection_dim"))
    image_size = int(need("clip.vision.image_size"))
    # engine pos_edge = max_image_size / patch; the learned position grid is the image_size/patch grid
    max_image_size = image_size
    eps = float(need("clip.vision.attention.layer_norm_epsilon"))
    if hidden <= 0 or heads <= 0 or hidden % heads or ffn <= 0 or layers <= 0 or patch <= 0 or merge != 2 or out_hidden <= 0:
        raise PackError("unsupported hy_v4_flash vision geometry")
    if image_size <= 0 or image_size % patch:
        raise PackError("clip.vision.image_size is not a multiple of patch_size")
    grid = image_size // patch
    return {
        "hidden_size": hidden,
        "num_attention_heads": heads,
        "intermediate_size": ffn,
        "num_hidden_layers": layers,
        "patch_size": patch,
        "spatial_merge_size": merge,
        "out_hidden_size": out_hidden,
        "max_image_size": max_image_size,
        "rms_norm_eps": eps,
        "projector_type": "rmsnorm_mlp_adapter",
        "image_size": image_size,
        "min_pixels": int(md.get("clip.vision.image_min_pixels", 4096)),
        "max_pixels": int(md.get("clip.vision.image_max_pixels", 4194304)),
        "_grid": grid,
    }


def _mapping(vc: dict[str, Any]) -> dict[str, tuple[str, str, tuple[int, ...], int]]:
    """GGUF name -> (manifest name, target dtype, torch-layout shape, prepend_cls_rows)."""
    H, F, O, P, M = vc["hidden_size"], vc["intermediate_size"], vc["out_hidden_size"], vc["patch_size"], vc["spatial_merge_size"]
    G = vc["_grid"]
    m: dict[str, tuple[str, str, tuple[int, ...], int]] = {
        "v.patch_embd.weight": ("vit.embeddings.patch_embedding.weight", "F16", (H, 3, P, P), 0),
        "v.patch_embd.bias": ("vit.embeddings.patch_embedding.bias", "F32", (H,), 0),
        "v.position_embd.weight": ("vit.embeddings.position_embedding.weight", "F16", (G * G + 1, H), 1),
        "mm.pre_norm.weight": ("vit.perceive.norm.weight", "F32", (H,), 0),
        "mm.0.weight": ("vit.perceive.proj.0.weight", "F16", (H * M * M, H, M, M), 0),
        "mm.0.bias": ("vit.perceive.proj.0.bias", "F32", (H * M * M,), 0),
        "mm.2.weight": ("vit.perceive.proj.2.weight", "F16", (O, H * M * M, 1, 1), 0),
        "mm.2.bias": ("vit.perceive.proj.2.bias", "F32", (O,), 0),
        "v.image_newline": ("vit.perceive.image_newline", "F32", (O,), 0),
    }
    for i in range(vc["num_hidden_layers"]):
        pre = f"v.blk.{i}."
        dst = f"vit.layers.{i}."
        m.update({
            pre + "ln1.weight": (dst + "input_layernorm.weight", "F32", (H,), 0),
            pre + "ln1.bias": (dst + "input_layernorm.bias", "F32", (H,), 0),
            pre + "attn_q.weight": (dst + "self_attn.q_proj.weight", "F16", (H, H), 0),
            pre + "attn_q.bias": (dst + "self_attn.q_proj.bias", "F32", (H,), 0),
            pre + "attn_k.weight": (dst + "self_attn.k_proj.weight", "F16", (H, H), 0),
            pre + "attn_k.bias": (dst + "self_attn.k_proj.bias", "F32", (H,), 0),
            pre + "attn_v.weight": (dst + "self_attn.v_proj.weight", "F16", (H, H), 0),
            pre + "attn_v.bias": (dst + "self_attn.v_proj.bias", "F32", (H,), 0),
            pre + "attn_out.weight": (dst + "self_attn.o_proj.weight", "F16", (H, H), 0),
            pre + "attn_out.bias": (dst + "self_attn.o_proj.bias", "F32", (H,), 0),
            pre + "ln2.weight": (dst + "post_attention_layernorm.weight", "F32", (H,), 0),
            pre + "ln2.bias": (dst + "post_attention_layernorm.bias", "F32", (H,), 0),
            pre + "ffn_up.weight": (dst + "mlp.dense_h_to_4h.weight", "F16", (F, H), 0),
            pre + "ffn_up.bias": (dst + "mlp.dense_h_to_4h.bias", "F32", (F,), 0),
            pre + "ffn_down.weight": (dst + "mlp.dense_4h_to_h.weight", "F16", (H, F), 0),
            pre + "ffn_down.bias": (dst + "mlp.dense_4h_to_h.bias", "F32", (H,), 0),
        })
    return m


def _expected_gguf_shape(torch_shape: tuple[int, ...], prepend_cls_rows: int) -> tuple[int, ...]:
    shp = list(reversed(torch_shape))
    if prepend_cls_rows:
        shp[1] -= prepend_cls_rows
    return tuple(shp)


def convert(mmproj: pathlib.Path, out: pathlib.Path, *, force: bool = False) -> dict[str, Any]:
    mmproj = pathlib.Path(mmproj)
    out = pathlib.Path(out)
    if out.exists() and not force:
        raise PackError(f"{out} already exists (pass --force to overwrite)")
    g = G.GGUFFile(mmproj)
    vc = _vision_cfg(g.metadata)
    mapping = _mapping(vc)
    actual = {t.name: t for t in g.tensors}
    missing = sorted(set(mapping) - set(actual))
    extra = sorted(set(actual) - set(mapping))
    if missing or extra:
        raise PackError(f"tensor mismatch: missing={missing[:8]} extra={extra[:8]}")

    fd = open(mmproj, "rb")
    try:
        entries = []
        blob = bytearray()
        for gguf_name in sorted(mapping):
            man_name, dtype, torch_shape, cls_rows = mapping[gguf_name]
            t = actual[gguf_name]
            want_shape = _expected_gguf_shape(torch_shape, cls_rows)
            if tuple(t.shape) != want_shape:
                raise PackError(f"{gguf_name}: GGUF shape {t.shape} != expected {list(want_shape)}")
            src_type = t.type_name
            if src_type not in ("BF16", "F16", "F32"):
                raise PackError(f"{gguf_name}: unsupported GGUF type {src_type}")
            nbytes = t.expected_bytes()
            if nbytes is None:
                raise PackError(f"{gguf_name}: cannot size type {src_type}")
            fd.seek(g.data_start + t.offset)
            raw = fd.read(nbytes)
            if len(raw) != nbytes:
                raise PackError(f"{gguf_name}: short read ({len(raw)} != {nbytes})")
            body = _convert_tensor(raw, src_type, dtype, prepend_cls_row=cls_rows * vc["hidden_size"])
            want_bytes = int(np.prod(torch_shape)) * (2 if dtype == "F16" else 4)
            if len(body) != want_bytes:
                raise PackError(f"{gguf_name}: converted {len(body)} B != {want_bytes} B")
            pad = (-len(blob)) % TENSOR_ALIGN
            blob += b"\0" * pad
            off = len(blob)
            blob += body
            entries.append({
                "name": man_name,
                "dtype": dtype,
                "shape": list(torch_shape),
                "offset": off,
                "bytes": len(body),
            })
    finally:
        fd.close()

    sec1_len = _align(len(blob), PAGE)
    blob += b"\0" * (sec1_len - len(blob))
    entries.sort(key=lambda e: e["name"])

    manifest = {
        "arch": "hy4flash_vision",
        "profile": "PROFILE_VISION_SHARD",
        "format_version": "strata_v1.0",
        "vision_config": {k: v for k, v in vc.items() if not k.startswith("_")},
        "image_token_id": DEFAULT_IMAGE_TOKENS["image_token_id"],
        "image_start_token_id": DEFAULT_IMAGE_TOKENS["image_start_token_id"],
        "image_end_token_id": DEFAULT_IMAGE_TOKENS["image_end_token_id"],
        "image_newline_token_id": DEFAULT_IMAGE_TOKENS["image_newline_token_id"],
        "source": {"mmproj_tensors": len(g.tensors)},
        "tensors": entries,
    }
    manifest_bytes = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    sec0 = _zstd_compress(manifest_bytes)
    sec0_off = PAGE + sec1_len
    total = sec0_off + len(sec0)

    header = bytearray(PAGE)
    header[0:8] = MAGIC
    struct.pack_into("<IHH", header, 8, 1, 3, 6)  # flags=1 (minor 1), profile=3 VisionShard, 6 sections
    sec_empty_sha = hashlib.sha256(b"").digest()
    sections = [
        (sec0_off, len(sec0), hashlib.sha256(sec0).digest()),
        (PAGE, sec1_len, hashlib.sha256(blob).digest()),
    ] + [(0, 0, sec_empty_sha)] * 4
    for i, (off, length, digest) in enumerate(sections):
        struct.pack_into("<QQ", header, HEADER_TABLE + 64 * i, off, length)
        header[HEADER_TABLE + 64 * i + 16:HEADER_TABLE + 64 * i + 48] = digest
        struct.pack_into("<IIQ", header, HEADER_TABLE + 64 * i + 48, i, 0, 0)
    # engram_shard_sha256 at 0x190 stays zero for a vision shard

    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(header)
        f.write(blob)
        f.write(sec0)
    tmp.replace(out)
    return {
        "out": str(out),
        "bytes": total,
        "section1_bytes": sec1_len,
        "tensor_count": len(entries),
        "f16_count": sum(1 for e in entries if e["dtype"] == "F16"),
        "f32_count": sum(1 for e in entries if e["dtype"] == "F32"),
        "manifest_bytes": len(manifest_bytes),
        "sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mmproj", required=True, type=pathlib.Path)
    ap.add_argument("--out", required=True, type=pathlib.Path)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    try:
        res = convert(args.mmproj, args.out, force=args.force)
    except (PackError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print("Hy4-Flash-Vision.strata: {bytes} B, {tensor_count} tensors ({f16_count} F16 / {f32_count} F32), "
          "section1 {section1_bytes} B, manifest {manifest_bytes} B, sha256 {sha256}".format(**res))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
