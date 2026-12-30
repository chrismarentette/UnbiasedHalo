"""Host tests for tools/vision/hy4_vision_pack.py (no GPU, no model, synthetic mmproj).

    python3 -m unittest tools.test_hy4_vision_pack
"""
from __future__ import annotations

import ctypes
import ctypes.util
import hashlib
import json
import pathlib
import struct
import sys
import tempfile
import unittest

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tools" / "vision"))
import hy4_vision_pack as P  # noqa: E402

GGUF_MAGIC = 0x46554747
T_ID = {"F32": 0, "F16": 1, "BF16": 30}
META = {"u32": 4, "i32": 5, "f32": 6, "bool": 7, "string": 8, "array:u32": 9, "array:f32": 9}


def _s(x: str) -> bytes:
    b = x.encode()
    return struct.pack("<Q", len(b)) + b


def _kv(key: str, typ: str, val) -> bytes:
    out = _s(key)
    if typ.startswith("array:"):
        et = typ.split(":")[1]
        out += struct.pack("<II", 9, META[et]) + struct.pack("<Q", len(val))
        fmt = {"u32": "<I", "f32": "<f"}[et]
        for v in val:
            out += struct.pack(fmt, v)
        return out
    out += struct.pack("<I", META[typ])
    if typ == "string":
        out += _s(val)
    elif typ == "bool":
        out += struct.pack("<?", val)
    elif typ == "u32":
        out += struct.pack("<I", val)
    elif typ == "i32":
        out += struct.pack("<i", val)
    elif typ == "f32":
        out += struct.pack("<f", val)
    return out


def write_gguf(path: pathlib.Path, md: list[tuple[str, str, object]], tensors: list[tuple[str, list[int], str, bytes]]):
    body = bytearray()
    body += struct.pack("<I", GGUF_MAGIC) + struct.pack("<I", 3)
    body += struct.pack("<QQ", len(tensors), len(md))
    for k, t, v in md:
        body += _kv(k, t, v)
    align = 32
    off = 0
    for name, shape, typ, data in tensors:
        body += _s(name) + struct.pack("<I", len(shape)) + struct.pack(f"<{len(shape)}Q", *shape)
        body += struct.pack("<I", T_ID[typ]) + struct.pack("<Q", off)
        off += (len(data) + align - 1) // align * align
    body += bytes((-len(body)) % align)
    for _, _, _, data in tensors:
        body += data + bytes((-len(data)) % align)
    path.write_bytes(body)


def zstd_decompress(data: bytes) -> bytes:
    lib = ctypes.util.find_library("zstd") or "libzstd.so.1"
    z = ctypes.CDLL(lib)
    z.ZSTD_getFrameContentSize.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    z.ZSTD_getFrameContentSize.restype = ctypes.c_ulonglong
    z.ZSTD_decompress.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t]
    z.ZSTD_decompress.restype = ctypes.c_size_t
    size = z.ZSTD_getFrameContentSize(data, len(data))
    buf = ctypes.create_string_buffer(int(size))
    n = z.ZSTD_decompress(buf, size, data, len(data))
    return buf.raw[:n]


class TinyHy4:
    """A tiny valid hy_v4_flash mmproj: H=8, heads=2, ffn=16, layers=2, patch=2, image_size=4 (2x2 grid)."""
    H, F, O, P, M, L, IMG = 8, 16, 12, 2, 2, 2, 4

    def md(self):
        return [
            ("general.architecture", "string", "clip"),
            ("general.type", "string", "mmproj"),
            ("clip.has_vision_encoder", "bool", True),
            ("clip.projector_type", "string", "hy_v4_flash"),
            ("clip.vision.embedding_length", "u32", self.H),
            ("clip.vision.attention.head_count", "u32", 2),
            ("clip.vision.feed_forward_length", "u32", self.F),
            ("clip.vision.block_count", "u32", self.L),
            ("clip.vision.patch_size", "u32", self.P),
            ("clip.vision.spatial_merge_size", "u32", self.M),
            ("clip.vision.projection_dim", "u32", self.O),
            ("clip.vision.image_size", "u32", self.IMG),
            ("clip.vision.image_min_pixels", "u32", 4096),
            ("clip.vision.image_max_pixels", "u32", 4194304),
            ("clip.vision.attention.layer_norm_epsilon", "f32", 1e-5),
            ("clip.vision.image_mean", "array:f32", [0.5, 0.5, 0.5]),
            ("clip.vision.image_std", "array:f32", [0.5, 0.5, 0.5]),
        ]

    def tensors(self):
        rng = np.random.default_rng(1234)
        H, F, O, P, M, L, IMG = self.H, self.F, self.O, self.P, self.M, self.L, self.IMG
        grid = IMG // P
        out = []

        def f32(name, shape):
            a = rng.standard_normal(int(np.prod(shape)), dtype=np.float32).astype("<f4")
            out.append((name, list(reversed(shape)), "F32", a.tobytes()))

        def bf16(name, shape):
            a = rng.standard_normal(int(np.prod(shape)), dtype=np.float32).astype("<f4")
            u = a.view("<u4") >> 16
            out.append((name, list(reversed(shape)), "BF16", u.astype("<u2").tobytes()))

        f32("v.patch_embd.weight", (H, 3, P, P))
        f32("v.patch_embd.bias", (H,))
        f32("v.position_embd.weight", (grid * grid, H))
        f32("mm.pre_norm.weight", (H,))
        f32("mm.0.weight", (H * M * M, H, M, M))
        f32("mm.0.bias", (H * M * M,))
        f32("mm.2.weight", (O, H * M * M, 1, 1))
        f32("mm.2.bias", (O,))
        f32("v.image_newline", (O,))
        for i in range(L):
            p = f"v.blk.{i}."
            bf16(p + "attn_q.weight", (H, H))
            bf16(p + "attn_k.weight", (H, H))
            bf16(p + "attn_v.weight", (H, H))
            bf16(p + "attn_out.weight", (H, H))
            bf16(p + "ffn_up.weight", (F, H))
            bf16(p + "ffn_down.weight", (H, F))
            f32(p + "attn_q.bias", (H,))
            f32(p + "attn_k.bias", (H,))
            f32(p + "attn_v.bias", (H,))
            f32(p + "attn_out.bias", (H,))
            f32(p + "ln1.weight", (H,))
            f32(p + "ln1.bias", (H,))
            f32(p + "ln2.weight", (H,))
            f32(p + "ln2.bias", (H,))
            f32(p + "ffn_up.bias", (F,))
            f32(p + "ffn_down.bias", (H,))
        return out


class Hy4VisionPackTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = pathlib.Path(self.tmp.name)
        self.mm = self.dir / "mmproj.gguf"
        self.out = self.dir / "Hy4-Flash-Vision.strata"
        t = TinyHy4()
        write_gguf(self.mm, t.md(), t.tensors())

    def tearDown(self):
        self.tmp.cleanup()

    def test_build_and_layout(self):
        res = P.convert(self.mm, self.out)
        raw = self.out.read_bytes()
        self.assertEqual(res["bytes"], len(raw))
        self.assertEqual(raw[:8], b"STRATA\x00\x01")
        flags, profile, nsec = struct.unpack_from("<IHH", raw, 8)
        self.assertEqual((flags, profile, nsec), (1, 3, 6))
        sec = []
        for i in range(6):
            off, ln = struct.unpack_from("<QQ", raw, 0x10 + 64 * i)
            digest = raw[0x10 + 64 * i + 16:0x10 + 64 * i + 48]
            sec.append((off, ln, digest))
            if ln:
                self.assertEqual(off % 4096, 0)
                self.assertEqual(digest, hashlib.sha256(raw[off:off + ln]).digest())
        sec0_off, sec0_len, _ = sec[0]
        sec1_off, sec1_len, _ = sec[1]
        self.assertEqual((sec1_off, sec1_len), (4096, (sec[1][1] + 4095) // 4096 * 4096))
        self.assertTrue(all(s[1] == 0 for s in sec[2:]))
        man = json.loads(zstd_decompress(raw[sec0_off:sec0_off + sec0_len]))
        vc = man["vision_config"]
        self.assertEqual(vc["hidden_size"], 8)
        self.assertEqual(vc["num_attention_heads"], 2)
        self.assertEqual(vc["intermediate_size"], 16)
        self.assertEqual(vc["num_hidden_layers"], 2)
        self.assertEqual(vc["patch_size"], 2)
        self.assertEqual(vc["spatial_merge_size"], 2)
        self.assertEqual(vc["out_hidden_size"], 12)
        self.assertEqual(vc["max_image_size"], 4)
        self.assertAlmostEqual(vc["rms_norm_eps"], 1e-5, places=10)
        self.assertEqual(vc["projector_type"], "rmsnorm_mlp_adapter")
        self.assertEqual(man["image_token_id"], 120120)
        self.assertEqual(man["image_start_token_id"], 120118)
        self.assertEqual(man["image_end_token_id"], 120119)
        self.assertEqual(man["image_newline_token_id"], 120121)

        tensors = {t["name"]: t for t in man["tensors"]}
        self.assertEqual(len(man["tensors"]), 41)
        self.assertEqual([t["name"] for t in man["tensors"]], sorted(tensors))
        f16_expected = {
            "vit.embeddings.patch_embedding.weight", "vit.embeddings.position_embedding.weight",
            "vit.perceive.proj.0.weight", "vit.perceive.proj.2.weight",
        }
        for i in range(2):
            for n in ("q_proj", "k_proj", "v_proj", "o_proj"):
                f16_expected.add(f"vit.layers.{i}.self_attn.{n}.weight")
            for n in ("dense_h_to_4h", "dense_4h_to_h"):
                f16_expected.add(f"vit.layers.{i}.mlp.{n}.weight")
        spans = []
        for name, t in tensors.items():
            self.assertEqual(t["dtype"], "F16" if name in f16_expected else "F32", name)
            self.assertEqual(t["offset"] % 64, 0, name)
            self.assertEqual(t["bytes"], int(np.prod(t["shape"])) * (2 if t["dtype"] == "F16" else 4), name)
            self.assertLessEqual(t["offset"] + t["bytes"], sec1_len, name)
            spans.append((t["offset"], t["offset"] + t["bytes"]))
        spans.sort()
        self.assertTrue(all(a[1] <= b[0] for a, b in zip(spans, spans[1:])))
        self.assertEqual(tensors["vit.embeddings.position_embedding.weight"]["shape"], [5, 8])

        # pos tensor: zero class row + exact F16 cast of the 4x8 source rows
        body = raw[sec1_off:sec1_off + sec1_len]
        pt = tensors["vit.embeddings.position_embedding.weight"]
        arr = np.frombuffer(body[pt["offset"]:pt["offset"] + pt["bytes"]], dtype="<f2").reshape(5, 8)
        self.assertTrue(np.all(arr[0] == 0))
        src = np.frombuffer([t for t in TinyHy4().tensors() if t[0] == "v.position_embd.weight"][0][3], dtype="<f4").reshape(4, 8)
        np.testing.assert_array_equal(arr[1:], src.astype("<f2"))

        # BF16 weight -> F16 (normal values round identically)
        q = tensors["vit.layers.0.self_attn.q_proj.weight"]
        qarr = np.frombuffer(body[q["offset"]:q["offset"] + q["bytes"]], dtype="<f2")
        qsrc_raw = [t for t in TinyHy4().tensors() if t[0] == "v.blk.0.attn_q.weight"][0][3]
        qsrc = (np.frombuffer(qsrc_raw, dtype="<u2").astype(np.uint32) << 16).view("<f4")
        np.testing.assert_array_equal(qarr, qsrc.astype("<f2"))

    def test_deterministic(self):
        a = self.dir / "a.strata"
        b = self.dir / "b.strata"
        P.convert(self.mm, a)
        P.convert(self.mm, b)
        self.assertEqual(a.read_bytes(), b.read_bytes())

    def test_negative_controls(self):
        # wrong projector type
        bad = self.dir / "bad_proj.gguf"
        md = [(k, t, ("qwen3vl_merger" if k == "clip.projector_type" else v)) for k, t, v in TinyHy4().md()]
        write_gguf(bad, md, TinyHy4().tensors())
        with self.assertRaisesRegex(P.PackError, "projector_type"):
            P.convert(bad, self.dir / "bad_proj.strata")
        # missing tensor
        bad = self.dir / "missing.gguf"
        write_gguf(bad, TinyHy4().md(), TinyHy4().tensors()[1:])
        with self.assertRaisesRegex(P.PackError, "tensor mismatch"):
            P.convert(bad, self.dir / "missing.strata")
        # wrong shape
        bad = self.dir / "shape.gguf"
        ts = TinyHy4().tensors()
        name, shape, typ, data = ts[0]
        ts[0] = (name, [shape[0] + 2, *shape[1:]], typ, data)
        write_gguf(bad, TinyHy4().md(), ts)
        with self.assertRaisesRegex(P.PackError, "shape"):
            P.convert(bad, self.dir / "shape.strata")
        # refuse overwrite
        P.convert(self.mm, self.out)
        with self.assertRaisesRegex(P.PackError, "already exists"):
            P.convert(self.mm, self.out)


if __name__ == "__main__":
    unittest.main()
