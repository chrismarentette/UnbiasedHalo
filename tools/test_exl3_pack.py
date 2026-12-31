#!/usr/bin/env python3
"""Tests + negctls for tools/exl3_pack.py and the C++ pack library (pure host, node3-safe).

Run:
    python3 -m unittest tools.test_exl3_pack -v
or  python3 tools/test_exl3_pack.py
"""
from __future__ import annotations

import json
import pathlib
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

import numpy as np

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))
import exl3_pack as X  # noqa: E402
import exl3_ref as R  # noqa: E402


def _ring_states_ref(K: int, dim: int, row_words: np.ndarray) -> np.ndarray:
    """Independent ngram_codec unpack_rows reference (roll-symbol definition)."""
    w = np.asarray(row_words, dtype="<u2")
    rows = w.reshape(-1, w.shape[-1])
    stream = rows[:, 1:].astype(np.int64)
    nw = stream.shape[1]
    bit = np.arange(dim, dtype=np.int64) * K
    window = stream[:, bit >> 4] | (stream[:, ((bit >> 4) + 1) % nw] << 16)
    symbols = (window >> (bit & 15)) & ((1 << K) - 1)
    states = np.zeros_like(symbols)
    for j in range((15 + K) // K):
        states |= np.roll(symbols, j, axis=1) << (j * K)
    return (states & 0xFFFF).astype(np.uint16)


def _codebook_mul1_ref() -> np.ndarray:
    s = np.arange(65536, dtype=np.uint32)
    prod = (s.astype(np.uint64) * X.MUL1_MULT) & 0xFFFFFFFF
    p4 = prod.astype("<u4")
    bsum = p4.view(np.uint8).reshape(-1, 4).sum(axis=1, dtype=np.int64)
    k_inv = float(np.array([X.MUL1_KINV_BITS], dtype="<u2").view("<f2")[0])
    k_bias = float(np.array([X.MUL1_KBIAS_BITS], dtype="<u2").view("<f2")[0])
    return ((1024.0 + bsum) * k_inv + k_bias).astype(np.float16)


def _tok_ref(trellis: np.ndarray, signs: np.ndarray, K: int, dim: int) -> np.ndarray:
    table = _codebook_mul1_ref()
    rows, groups = trellis.shape[0], signs.shape[0]
    ring_words = trellis.shape[1] // groups
    out = np.zeros((rows, dim), dtype=np.float64)
    h = X.hadamard_matrix(256)
    for r in range(rows):
        for g in range(groups):
            rw = np.asarray(trellis[r, g * ring_words:(g + 1) * ring_words], dtype="<u2")
            scale = float(rw[0:1].view("<f2")[0])
            st = _ring_states_ref(K, 256, rw)[0]
            vec = table[st].astype(np.float64) * scale
            vec = vec @ h.T
            vec *= signs[g].astype(np.float64)
            col = g * 256
            take = min(256, dim - col)
            out[r, col:col + take] = vec[:take]
    return out


def _ngram_ref(trellis: np.ndarray, head_bias: np.ndarray, offsets: np.ndarray, K: int, dim: int) -> np.ndarray:
    table = _codebook_mul1_ref()
    out = np.zeros((trellis.shape[0], dim), dtype=np.float64)
    for r in range(trellis.shape[0]):
        rw = np.asarray(trellis[r], dtype="<u2")
        scale = float(rw[0:1].view("<f2")[0])
        st = _ring_states_ref(K, dim, rw)[0]
        head = int(np.searchsorted(offsets, r, side="right") - 1)
        head = min(max(head, 0), head_bias.shape[0] - 1)
        out[r] = table[st].astype(np.float64) * scale + head_bias[head].astype(np.float64)
    return out


def _rewrite_manifest(good: bytes, manifest_path: pathlib.Path, new_man: str) -> bytes:
    hdr = X.HEADER_STRUCT.unpack(good[:X.HEADER_BYTES])
    moff, mbytes = hdr[5], hdr[6]
    assert moff <= len(good)
    out = bytearray(good[:moff])
    out.extend(new_man.encode("utf-8"))
    hdr_list = list(hdr)
    hdr_list[6] = len(new_man.encode("utf-8"))
    hdr_list[10] = len(out)
    out[:X.HEADER_BYTES] = X.HEADER_STRUCT.pack(*hdr_list)
    return bytes(out)


def _manifest_of(good: bytes) -> str:
    hdr = X.HEADER_STRUCT.unpack(good[:X.HEADER_BYTES])
    moff, mbytes = hdr[5], hdr[6]
    return good[moff:moff + mbytes].decode("utf-8")


class CodecTests(unittest.TestCase):
    def test_tile_roundtrip_and_half_steps(self):
        rng = np.random.default_rng(1)
        for k2 in X.VALID_K2:
            words = rng.integers(0, 65536, size=(5, 8 * k2), dtype=np.uint16)
            states = X.unpack_tile_states(k2, words)
            self.assertTrue(np.array_equal(words, X.pack_tile_states(k2, states)), f"k2={k2}")
            nbits = sum(X.tile_step_new_bits(k2, p) for p in range(256))
            self.assertEqual(nbits, k2 * 128)
        # half step alternation
        self.assertEqual([X.tile_step_new_bits(3, p) for p in range(4)], [1, 2, 1, 2])
        self.assertEqual([X.tile_step_new_bits(5, p) for p in range(4)], [2, 3, 2, 3])
        # known-answer K=1 ring bit 0 (msb-first word 0 bit 31 -> uint16 word 1 bit 15)
        w = np.zeros(16, dtype=np.uint16)
        w[1] = 0x8000
        st = X.unpack_tile_states(2, w)
        self.assertEqual([int(x) for x in st[:16]], [1 << i for i in range(16)])
        self.assertTrue(np.array_equal(X.pack_tile_states(2, st[None, :]), w[None, :]))

    def test_ring_codec_vs_independent_reference(self):
        rng = np.random.default_rng(2)
        for K in (1, 2, 3, 4, 5, 8):
            dim = 16 * K
            rows = rng.integers(0, 65536, size=(4, 1 + dim * K // 16), dtype=np.uint16)
            ours = X.unpack_ring_states(K, dim, rows)
            ref = _ring_states_ref(K, dim, rows)
            self.assertTrue(np.array_equal(ours, ref), f"ring states K={K}")
        # n-gram 160-dim at K=2 and token group 256 at K=4
        rng = np.random.default_rng(3)
        for K, dim in ((2, 160), (4, 256), (3, 96)):
            row = rng.integers(0, 65536, size=1 + dim * K // 16, dtype=np.uint16)
            self.assertTrue(np.array_equal(X.unpack_ring_states(K, dim, row),
                                           _ring_states_ref(K, dim, row)[0]))
        # pack_ring_states carries low K bits and roundtrips
        for K in (1, 2, 3, 4):
            dim = 16 * K
            states = rng.integers(0, 65536, size=(2, dim), dtype=np.uint16)
            rows = X.pack_ring_states(K, dim, states, np.array([0x3C00, 0x4000], dtype=np.uint16))
            got = X.unpack_ring_states(K, dim, rows)
            mask = (1 << K) - 1
            self.assertTrue(np.array_equal(states & mask, got & mask))

    def test_codebooks_known_and_distinct(self):
        st = np.array([0, 1, 1234, 65535], dtype=np.uint16)
        ref_mul1 = _codebook_mul1_ref()[st].view("<u2")
        self.assertTrue(np.array_equal(X.codebook_f16_bits(X.CB_MUL1, st), ref_mul1))
        self.assertFalse(np.array_equal(X.codebook_f16_bits(0, st), X.codebook_f16_bits(1, st)))
        self.assertFalse(np.array_equal(X.codebook_f16_bits(1, st), X.codebook_f16_bits(2, st)))

    def test_matrix_decode_shape_and_sensitivity(self):
        rng = np.random.default_rng(4)
        k, n = 128, 128
        # pack v1: odd half-step k2 requires mul1 (cb=2)
        self.assertTrue(X.cb_k2_valid(X.CB_MUL1, 3) and X.cb_k2_valid(X.CB_MCG, 8))
        self.assertFalse(X.cb_k2_valid(X.CB_3INST, 3) or X.cb_k2_valid(X.CB_MCG, 3))
        for bad_cb in (0, 1):
            with self.assertRaises(X.PackError):
                X.exl3_type_id(bad_cb, 3)
            with self.assertRaises(X.PackError):
                X.parse_exl3_type_id(X.TYPE_BASE | (bad_cb << 5) | 3)
        for cb in range(3):
            for k2 in (2, 3, 8):
                suh = rng.integers(0x2000, 0x2FFF, k, dtype=np.uint16)
                svh = rng.integers(0x3C00, 0x3FFF, n, dtype=np.uint16)
                tr = rng.integers(0, 65536, size=(k // 16, n // 16, 8 * k2), dtype=np.uint16)
                blob = suh.tobytes() + svh.tobytes() + tr.tobytes()
                if k2 % 2 != 0 and cb != X.CB_MUL1:
                    with self.assertRaises(X.PackError):
                        X.decode_matrix_inner_f32(k, n, k2, cb, blob)
                    with self.assertRaises(X.PackError):
                        X.decode_matrix_weight_f32(k, n, k2, cb, blob)
                    continue
                inner = X.decode_matrix_inner_f32(k, n, k2, cb, blob)
                w = X.decode_matrix_weight_f32(k, n, k2, cb, blob)
                self.assertEqual(inner.shape, (k, n))
                self.assertEqual(w.shape, (k, n))
                self.assertTrue(np.isfinite(w).all())
                bad = bytearray(blob)
                bad[2 * (k + n) + 3] ^= 0x01
                self.assertFalse(np.array_equal(inner, X.decode_matrix_inner_f32(k, n, k2, cb, bytes(bad))))


@unittest.skipUnless(shutil.which("g++"), "g++ not available for C++ cross-check")
class CppCrossTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = pathlib.Path(tempfile.mkdtemp(prefix="exl3_pack_cpp_"))
        cls.exe = cls.tmp / "exl3_pack_test"
        subprocess.run([
            "g++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-I", str(REPO / "include"),
            str(REPO / "src/core/exl3_pack.cpp"), str(REPO / "tests/core/exl3_pack_test.cpp"),
            "-o", str(cls.exe)], check=True)
        subprocess.run([str(cls.exe)], check=True, stdout=subprocess.PIPE)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_cpp_reads_python_pack_and_decodes_bit_exact(self):
        fx = self.tmp / "fixture"
        X.make_fixture(fx)
        pack = self.tmp / "py.exl3pack"
        X.convert_checkpoint(fx, pack)
        r = subprocess.run([str(self.exe), "--verify-pack", str(pack)], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        pf = X.PackFile(pack)
        for name in ("model.layers.0.self_attn.q_proj", "model.layers.0.self_attn.k_proj",
                     "model.layers.0.self_attn.v_proj", "model.layers.0.self_attn.o_proj"):
            out = self.tmp / f"{name.rsplit('.', 1)[1]}.f32"
            r = subprocess.run([str(self.exe), "--dump-matrix", str(pack), name, str(out)],
                               capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            cpp = np.fromfile(out, dtype="<f4")
            py = pf.decode_inner_f32(name).astype("<f4").ravel()
            self.assertTrue(np.array_equal(cpp, py), f"inner decode differs for {name}")
        # full weight decode close (float32 sum order vs float64 reference)
        out = self.tmp / "weight.f32"
        r = subprocess.run([str(self.exe), "--dump-weight", str(pack),
                            "model.layers.0.self_attn.k_proj", str(out)], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        cpp = np.fromfile(out, dtype="<f4").astype(np.float64)
        py = pf.decode_weight_f32("model.layers.0.self_attn.k_proj").ravel()
        self.assertLess(float(np.abs(cpp - py).max()), 1e-5 * max(1.0, float(np.abs(py).max())))

    def test_cpp_pack_read_by_python(self):
        pack = self.tmp / "cpp.exl3pack"
        subprocess.run([str(self.exe), "--write-pack", str(pack)], check=True, stdout=subprocess.PIPE)
        r = subprocess.run([sys.executable, str(REPO / "tools/exl3_pack.py"), "verify", "--pack", str(pack)],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        pf = X.PackFile(pack)
        self.assertEqual(len(pf.matrices), 2)
        self.assertEqual(len(pf.embeddings), 2)
        lay = pf.expert_layouts[0]
        g = pf.expert_matrix_desc(lay, 0, 0)
        d = pf.expert_matrix_desc(lay, 1, 2)
        self.assertEqual((g["k2"], g["cb"]), (8, 2))
        self.assertEqual((d["k2"], d["cb"]), (3, 2))   # half-step requires mul1
        self.assertEqual(pf.decode_embedding_rows("model.embed_tokens", [0, 1]).shape, (2, 256))
        self.assertEqual(pf.decode_embedding_rows(
            "model.layers.1.ple.ple_embedding.ngram_embedding", [0, 3]).shape, (2, 160))

    def test_negctl_cpp_rejects_mutated_pack(self):
        pack = self.tmp / "cpp2.exl3pack"
        subprocess.run([str(self.exe), "--write-pack", str(pack)], check=True, stdout=subprocess.PIPE)
        raw = bytearray(pack.read_bytes())
        raw[0] ^= 0xFF
        bad = self.tmp / "bad_magic.exl3pack"
        bad.write_bytes(bytes(raw))
        r = subprocess.run([str(self.exe), "--verify-pack", str(bad)], capture_output=True, text=True)
        self.assertNotEqual(r.returncode, 0)


class ConverterTests(unittest.TestCase):
    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp(prefix="exl3_pack_test_"))
        self.fx = self.tmp / "fixture"
        self.fixture_info = X.make_fixture(self.fx)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_fixture_convert_deterministic_and_verify(self):
        p1, p2 = self.tmp / "a.exl3pack", self.tmp / "b.exl3pack"
        rep1 = X.convert_checkpoint(self.fx, p1)
        rep2 = X.convert_checkpoint(self.fx, p2)
        self.assertEqual(p1.read_bytes(), p2.read_bytes())
        self.assertEqual(rep1["bytes"], p1.stat().st_size)
        pf = X.PackFile(p1)
        self.assertEqual(len(pf.matrices), 4)   # q,k,v,o
        self.assertEqual(len(pf.expert_layouts), 1)
        lay = pf.expert_layouts[0]
        self.assertEqual(lay["n_experts"], 2)
        self.assertEqual((lay["n_embd"], lay["n_ff"]), (256, 128))
        # v8 mixed types per expert: expert 0 gu K=3/down K=2; expert 1 gu K=4/down K=1.5
        r0 = lay["records"][0]
        r1 = lay["records"][1]
        g0 = X.parse_exl3_type_id(r0["gu_type"])
        d0 = X.parse_exl3_type_id(r0["d_type"])
        g1 = X.parse_exl3_type_id(r1["gu_type"])
        d1 = X.parse_exl3_type_id(r1["d_type"])
        self.assertEqual((g0, d0, g1, d1), ((2, 6), (2, 4), (2, 8), (2, 3)))
        # token embedding + ngram + aux files + model config preserved
        te = pf.embeddings["model.embed_tokens"]
        self.assertTrue(te["swappable"] and te["K"] == 2 and te["groups"] == 1)
        ng = pf.embeddings["model.layers.1.ple.ple_embedding.ngram_embedding"]
        self.assertEqual((ng["K"], ng["dim"], ng["num_heads"]), (2, 160, 4))
        self.assertTrue(ng["swappable"])
        self.assertEqual(pf.model_config["hidden_size"], 256)
        self.assertIn("tokenizer.json", [f["name"] for f in pf.aux_files])
        self.assertIn("config.json", [f["name"] for f in pf.aux_files])
        # dense passthrough exact bytes and non-expert matrix bias preserved
        src = X.SafeTensors(self.fx / "model.safetensors")
        self.assertEqual(pf.read_dense("model.norm.weight"), src.read_bytes("model.norm.weight"))
        qm = pf.matrices["model.layers.0.self_attn.q_proj"]
        self.assertEqual(qm["bias_bytes"], 2 * 256)
        self.assertEqual(pf.read_at(qm["bias_offset"], qm["bias_bytes"]),
                         src.read_bytes("model.layers.0.self_attn.q_proj.bias"))

    def test_committed_fixture_reproducible(self):
        committed = REPO / "tests/data/exl3/synthetic.exl3pack"
        if not committed.exists():
            self.skipTest("committed fixture missing")
        out = self.tmp / "repro.exl3pack"
        X.convert_checkpoint(self.fx, out)
        self.assertEqual(out.read_bytes(), committed.read_bytes(),
                         "tests/data/exl3/synthetic.exl3pack out of date; regenerate per docs")

    def test_decode_matches_independent_references(self):
        pack = self.tmp / "c.exl3pack"
        X.convert_checkpoint(self.fx, pack)
        pf = X.PackFile(pack)
        # token embedding decode vs independent ngram_codec/roll reference
        src = X.SafeTensors(self.fx / "model.safetensors")
        tr = np.frombuffer(src.read_bytes("model.embed_tokens.trellis"), dtype="<i2").reshape(8, 33)
        sg = np.frombuffer(src.read_bytes("model.embed_tokens.signs"), dtype="<f2").reshape(1, 256)
        ref = _tok_ref(tr, sg, 2, 256)
        got = pf.decode_embedding_rows("model.embed_tokens", [0, 3, 7])
        self.assertTrue(np.allclose(got, ref[[0, 3, 7]], rtol=0, atol=1e-5))
        # ngram decode vs independent reference
        nsrc = X.SafeTensors(self.fx / "ngram_embedding.safetensors")
        pfx = "model.layers.1.ple.ple_embedding.ngram_embedding"
        ntr = np.frombuffer(nsrc.read_bytes(pfx + ".trellis"), dtype="<i2").reshape(16, 21)
        hb = np.frombuffer(nsrc.read_bytes(pfx + ".head_bias"), dtype="<f2").reshape(4, 160)
        ho = np.frombuffer(nsrc.read_bytes(pfx + ".head_offsets"), dtype="<i8")
        nref = _ngram_ref(ntr, hb, ho, 2, 160)
        ngot = pf.decode_embedding_rows(pfx, [0, 5, 13, 15])
        self.assertTrue(np.allclose(ngot, nref[[0, 5, 13, 15]], rtol=0, atol=1e-5))
        # CLI decode subcommand matches
        out = self.tmp / "cli.f32"
        r = subprocess.run([sys.executable, str(REPO / "tools/exl3_pack.py"), "decode", "--pack", str(pack),
                            "--name", "model.layers.0.self_attn.q_proj", "--out", str(out)],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        cli = np.fromfile(out, dtype="<f4")
        self.assertTrue(np.array_equal(cli, pf.decode_inner_f32("model.layers.0.self_attn.q_proj")
                                       .astype("<f4").ravel()))

    def test_expert_blob_payload_matches_source(self):
        pack = self.tmp / "d.exl3pack"
        X.convert_checkpoint(self.fx, pack)
        pf = X.PackFile(pack)
        src = X.SafeTensors(self.fx / "model.safetensors")
        lay = pf.expert_layouts[0]
        for e in range(2):
            for role_idx, role in enumerate(("gate_proj", "up_proj", "down_proj")):
                md = pf.expert_matrix_desc(lay, e, role_idx)
                blob = pf.read_at(md["blob_offset"], md["blob_bytes"])
                base = f"model.layers.0.mlp.experts.{e}.{role}"
                exp = src.read_bytes(base + ".suh") + src.read_bytes(base + ".svh") + \
                    src.read_bytes(base + ".trellis")
                self.assertEqual(blob, exp, f"expert {e} {role} bytes differ")

    def test_legacy_sign_bitfields_converted(self):
        d = self.tmp / "legacy"
        d.mkdir()
        rng = np.random.default_rng(9)

        def trellis(kt, nt, k2):
            return rng.integers(0, 65536, size=(kt, nt, 8 * k2), dtype=np.uint16).view("<i2").tobytes()
        k, n, K = 128, 128, 2
        su_words = rng.integers(0, 65536, size=k // 16, dtype=np.uint16)
        sv_words = rng.integers(0, 65536, size=n // 16, dtype=np.uint16)
        X.write_safetensors(d / "model.safetensors", [
            ("m.trellis", "I16", [k // 16, n // 16, 16 * K], trellis(k // 16, n // 16, 2 * K)),
            ("m.su", "I16", [k // 16], su_words.tobytes()),
            ("m.sv", "I16", [n // 16], sv_words.tobytes()),
            ("m.mul1", "I32", [], struct.pack("<I", X.MUL1_MULT)),
        ])
        pack = self.tmp / "legacy.exl3pack"
        X.convert_checkpoint(d, pack)
        pf = X.PackFile(pack)
        blob = pf.read_matrix_blob("m")
        suh = np.frombuffer(blob[:2 * k], dtype="<f2")
        svh = np.frombuffer(blob[2 * k:2 * (k + n)], dtype="<f2")
        def unpack_ref(words, count):
            out = np.empty(count, dtype=np.float16)
            for i in range(count):
                out[i] = -1.0 if ((int(words[i // 16]) >> (i % 16)) & 1) else 1.0
            return out
        self.assertTrue(np.array_equal(suh, unpack_ref(su_words, k)))
        self.assertTrue(np.array_equal(svh, unpack_ref(sv_words, n)))

    def test_sharded_ngram_table(self):
        d = self.tmp / "sharded"
        d.mkdir()
        rng = np.random.default_rng(11)
        K, dim, nheads = 2, 160, 4
        rw = 1 + dim * K // 16
        rows0, rows1 = 6, 4
        t0 = rng.integers(0, 65536, size=(rows0, rw), dtype=np.uint16).view("<i2")
        t1 = rng.integers(0, 65536, size=(rows1, rw), dtype=np.uint16).view("<i2")
        hb = rng.integers(0, 0x0FFF, size=(nheads, dim), dtype=np.uint16).view("<f2")
        pfx = "layers.0.ngram_embedding"
        X.write_safetensors(d / "ngram_embedding.safetensors", [
            (pfx + ".shard_0.trellis", "I16", [rows0, rw], t0.tobytes()),
            (pfx + ".shard_1.trellis", "I16", [rows1, rw], t1.tobytes()),
            (pfx + ".head_bias", "F16", [nheads, dim], hb.tobytes()),
            (pfx + ".head_offsets", "I64", [nheads], np.array([0, 3, 6, 8], dtype="<i8").tobytes()),
            (pfx + ".head_vocab_sizes", "I64", [nheads], np.array([3, 3, 2, 2], dtype="<i8").tobytes()),
            (pfx + ".layer_multipliers", "I64", [1], np.array([1], dtype="<i8").tobytes()),
        ], metadata={"format": "exl3_ngram_trellis", "version": "1", "K": str(K),
                     "codebook": "mul1", "row_dim": str(dim), "rows": str(rows0 + rows1),
                     "shard_rows": str(rows0)})
        # no model tensors: converter needs at least one safetensors file
        X.write_safetensors(d / "model.safetensors", [("d.weight", "F16", [4], b"\0" * 8)])
        pack = self.tmp / "ng.exl3pack"
        X.convert_checkpoint(d, pack)
        pf = X.PackFile(pack)
        tbl = pf.embeddings[pfx]
        self.assertEqual(tbl["rows"], rows0 + rows1)
        all_tr = np.concatenate([t0, t1], axis=0)
        hb_f = hb
        ho = np.array([0, 3, 6, 8], dtype="<i8")
        ref = _ngram_ref(all_tr, hb_f, ho, K, dim)
        got = pf.decode_embedding_rows(pfx, [0, 4, 6, 9])
        self.assertTrue(np.allclose(got, ref[[0, 4, 6, 9]], rtol=0, atol=1e-5))

    def test_fixture_expert_hook_rectangular_layout(self):
        pack = self.tmp / "hook.exl3pack"
        X.convert_checkpoint(self.fx, pack)
        pf = X.PackFile(pack)
        lay = pf.expert_layouts[0]
        # gate/up 256x128 rectangular, down 128x256 (PackedExpertHook contract dims)
        self.assertEqual((lay["n_embd"], lay["n_ff"]), (256, 128))
        for e in range(2):
            rec = lay["records"][e]
            gcb, gk2 = X.parse_exl3_type_id(rec["gu_type"])
            dcb, dk2 = X.parse_exl3_type_id(rec["d_type"])
            gate_bytes = X.matrix_blob_bytes(256, 128, gk2)
            up_off = X.align_up(gate_bytes, 64)
            down_off = up_off + X.align_up(gate_bytes, 64)
            down_bytes = X.matrix_blob_bytes(128, 256, dk2)
            self.assertEqual(rec["gate_up_bytes"], down_off)
            self.assertEqual(rec["blob_bytes"], down_off + down_bytes)
            g = pf.expert_matrix_desc(lay, e, 0)
            u = pf.expert_matrix_desc(lay, e, 1)
            d = pf.expert_matrix_desc(lay, e, 2)
            self.assertEqual((g["k"], g["n"], g["k2"], g["cb"]), (256, 128, gk2, gcb))
            self.assertEqual((u["k"], u["n"], u["k2"], u["cb"]), (256, 128, gk2, gcb))
            self.assertEqual((d["k"], d["n"], d["k2"], d["cb"]), (128, 256, dk2, dcb))
            self.assertEqual((g["blob_offset"], u["blob_offset"], d["blob_offset"]),
                             (rec["offset"], rec["offset"] + up_off, rec["offset"] + down_off))

    def test_direct_expert_naming_styles(self):
        d = self.tmp / "direct"
        d.mkdir()
        rng = np.random.default_rng(21)

        def mat(prefix: str, k: int, n: int, K: int, cb: int, tl: list):
            k2 = 2 * K
            suh = rng.integers(0x2000, 0x2FFF, size=k, dtype=np.uint16)
            svh = rng.integers(0x3C00, 0x3FFF, size=n, dtype=np.uint16)
            tr = rng.integers(0, 65536, size=(k // 16, n // 16, 8 * k2), dtype=np.uint16)
            tl += [(prefix + ".suh", "F16", [k], suh.tobytes()),
                   (prefix + ".svh", "F16", [n], svh.tobytes()),
                   (prefix + ".trellis", "I16", [k // 16, n // 16, 8 * k2], tr.tobytes())]
            if cb == X.CB_MUL1:
                tl.append((prefix + ".mul1", "I32", [], struct.pack("<I", X.MUL1_MULT)))
        tl: list = []
        # style 1: blk.1.experts.<e>.w1/w2/w3, rectangular 256x128
        mat("blk.1.experts.0.w1", 256, 128, 2, X.CB_MUL1, tl)
        mat("blk.1.experts.0.w3", 256, 128, 2, X.CB_MUL1, tl)
        mat("blk.1.experts.0.w2", 128, 256, 1, X.CB_MUL1, tl)
        # style 2: model.layers.0.experts.<e>.gate_proj/up_proj/down_proj, square
        mat("model.layers.0.experts.0.gate_proj", 128, 128, 3, X.CB_MUL1, tl)
        mat("model.layers.0.experts.0.up_proj", 128, 128, 3, X.CB_MUL1, tl)
        mat("model.layers.0.experts.0.down_proj", 128, 128, 2, X.CB_MUL1, tl)
        X.write_safetensors(d / "model.safetensors", tl)
        pack = self.tmp / "direct.exl3pack"
        X.convert_checkpoint(d, pack)
        pf = X.PackFile(pack)
        self.assertEqual(len(pf.expert_layouts), 2)
        self.assertEqual(len(pf.matrices), 0)
        by_layer = {l["layer"]: l for l in pf.expert_layouts}
        self.assertEqual((by_layer[1]["n_embd"], by_layer[1]["n_ff"], by_layer[1]["n_experts"]),
                         (256, 128, 1))
        self.assertEqual((by_layer[0]["n_embd"], by_layer[0]["n_ff"], by_layer[0]["n_experts"]),
                         (128, 128, 1))
        # down type independent from gu type in each layer
        g1 = X.parse_exl3_type_id(by_layer[1]["records"][0]["gu_type"])
        d1 = X.parse_exl3_type_id(by_layer[1]["records"][0]["d_type"])
        self.assertEqual((g1, d1), ((2, 4), (2, 2)))
        g0 = X.parse_exl3_type_id(by_layer[0]["records"][0]["gu_type"])
        d0 = X.parse_exl3_type_id(by_layer[0]["records"][0]["d_type"])
        self.assertEqual((g0, d0), ((2, 6), (2, 4)))

    def test_expert_bias_fails_closed(self):
        d = self.tmp / "expbias"
        d.mkdir()
        rng = np.random.default_rng(22)
        tl: list = []
        for role, k, n in (("gate_proj", 128, 128), ("up_proj", 128, 128), ("down_proj", 128, 128)):
            p = f"model.layers.0.mlp.experts.0.{role}"
            tr = rng.integers(0, 65536, size=(8, 8, 32), dtype=np.uint16).view("<i2")
            tl += [(p + ".suh", "F16", [k], rng.integers(0x2000, 0x2FFF, k).astype("<u2").tobytes()),
                   (p + ".svh", "F16", [n], rng.integers(0x3C00, 0x3FFF, n).astype("<u2").tobytes()),
                   (p + ".trellis", "I16", [8, 8, 32], tr.tobytes())]
            if role == "gate_proj":
                tl.append((p + ".bias", "F16", [n], rng.integers(0, 0x0FFF, n).astype("<u2").tobytes()))
        X.write_safetensors(d / "model.safetensors", tl)
        with self.assertRaises(X.PackError) as cm:
            X.convert_checkpoint(d, self.tmp / "o.exl3pack")
        self.assertIn("bias", str(cm.exception).lower())

    def test_ngram_codebook_mcg_rejected(self):
        d = self.tmp / "ngmcg"
        d.mkdir()
        X.write_safetensors(d / "model.safetensors", [("d.weight", "F16", [2], b"\0" * 4)])
        pfx = "ng"
        rw = 1 + 160 * 2 // 16
        X.write_safetensors(d / "ngram_embedding.safetensors", [
            (pfx + ".trellis", "I16", [4, rw], b"\0" * (4 * rw * 2)),
            (pfx + ".head_bias", "F16", [1, 160], b"\0" * 320),
            (pfx + ".head_offsets", "I64", [1], struct.pack("<q", 0)),
            (pfx + ".head_vocab_sizes", "I64", [1], struct.pack("<q", 4)),
            (pfx + ".layer_multipliers", "I64", [1], struct.pack("<q", 1)),
        ], metadata={"format": "exl3_ngram_trellis", "version": "1", "K": "2", "codebook": "mcg",
                     "row_dim": "160", "rows": "4", "shard_rows": "4"})
        with self.assertRaises(X.PackError) as cm:
            X.convert_checkpoint(d, self.tmp / "o.exl3pack")
        self.assertIn("codebook", str(cm.exception).lower())

    def test_index_shard_traversal_rejected(self):
        for fn in ("../evil.safetensors", "/tmp/evil.safetensors", "sub/../../evil.safetensors",
                   "..\\evil.safetensors"):
            d = self.tmp / ("idx_" + str(abs(hash(fn))))
            d.mkdir()
            (d / "config.json").write_text(json.dumps({"hidden_size": 128}) + "\n")
            (d / "model.safetensors.index.json").write_text(json.dumps(
                {"weight_map": {"d.weight": fn}}) + "\n")
            with self.assertRaises(X.PackError, msg=fn):
                X.convert_checkpoint(d, self.tmp / "o.exl3pack")

    def test_loader_v1_adapter_positive(self):
        b = X.PackBuilder()
        cfg = {"model_type": "lfm3", "hidden_size": 128, "intermediate_size": 128,
               "num_hidden_layers": 1, "num_attention_heads": 1, "vocab_size": 8,
               "norm_eps": 1e-5, "layer_types": ["conv"], "tie_word_embeddings": False}
        b.model_config = cfg
        rng = np.random.default_rng(31)
        suh = rng.integers(0x2000, 0x2FFF, 128, dtype=np.uint16)
        svh = rng.integers(0x3C00, 0x3FFF, 128, dtype=np.uint16)
        tr = rng.integers(0, 65536, size=(8, 8, 64), dtype=np.uint16)
        b.add_matrix("blk.0.ffn_gate.weight", 128, 128, 8, X.CB_MUL1, suh, svh, tr)
        dense = np.arange(16, dtype="<f4")
        b.add_dense("blk.0.attn_gate.weight", "F32", [4, 4], data=dense.tobytes())
        b.add_aux_file("tokenizer.json", b'{"model":{"type":"BPE"}}')
        pack = self.tmp / "rep.exl3pack"
        b.write(pack)
        out = self.tmp / "loader_v1"
        rep = X.export_loader_v1(pack, out)
        self.assertEqual(rep["family"], "lfm3")
        self.assertEqual(rep["tensors"], 2)
        man = json.loads((out / "manifest.json").read_text())
        self.assertEqual((man["format"], man["version"], man["family"]), ("exl3-pack", 1, "lfm3"))
        self.assertEqual((man["data_file"], man["config_path"], man["tokenizer_path"]),
                         ("weights.bin", "config.json", "tokenizer"))
        by_name = {t["name"]: t for t in man["tensors"]}
        mt = by_name["blk.0.ffn_gate.weight"]
        self.assertEqual((mt["kind"], mt["k"], mt["n"], mt["K"], mt["cb"]), ("exl3", 128, 128, 4, 2))
        self.assertEqual(mt["trellis"]["bytes"], (128 // 16) * (128 // 16) * 32 * 4)
        self.assertEqual((mt["suh"]["bytes"], mt["svh"]["bytes"]), (256, 256))
        dt = by_name["blk.0.attn_gate.weight"]
        self.assertEqual((dt["kind"], dt["dtype"], dt["shape"]), ("dense", "f32", [4, 4]))
        wb = (out / "weights.bin").read_bytes()
        magic, ver, hb, flags, reserved, payload = struct.unpack("<8sIIIIQ", wb[:32])
        self.assertEqual((magic, ver, hb, flags, reserved), (b"EXL3PK01", 1, 32, 0, 0))
        self.assertEqual(payload, len(wb) - 32)
        planes = []
        for t in man["tensors"]:
            if t["kind"] == "exl3":
                for key, align in (("trellis", 4), ("suh", 2), ("svh", 2)):
                    p = t[key]
                    self.assertEqual(p["offset"] % align, 0)
                    self.assertGreaterEqual(p["offset"], 32)
                    self.assertLessEqual(p["offset"] + p["bytes"], len(wb))
                    planes.append((p["offset"], p["offset"] + p["bytes"]))
            else:
                p = t["dense"]
                self.assertEqual(p["offset"] % 4, 0)
                planes.append((p["offset"], p["offset"] + p["bytes"]))
        planes.sort()
        for (a0, a1), (b0, b1) in zip(planes, planes[1:]):
            self.assertLessEqual(a1, b0)
        self.assertEqual((out / "config.json").read_text().strip()[0], "{")
        self.assertEqual(json.loads((out / "tokenizer/tokenizer.json").read_text())["model"]["type"], "BPE")

    def test_loader_v1_adapter_negctls(self):
        # canonical fixture has experts + embeddings + half-step -> fail closed, never drop silently
        pack = self.tmp / "full.exl3pack"
        X.convert_checkpoint(self.fx, pack)
        with self.assertRaises(X.PackError) as cm:
            X.export_loader_v1(pack, self.tmp / "la_full")
        self.assertTrue("expert" in str(cm.exception).lower() or "embedding" in str(cm.exception).lower())
        # half-step integer-only pack
        b = X.PackBuilder()
        b.model_config = {"model_type": "lfm3"}
        rng = np.random.default_rng(32)
        b.add_matrix("m", 128, 128, 3, X.CB_MUL1,
                     rng.integers(0x2000, 0x2FFF, 128, dtype=np.uint16),
                     rng.integers(0x3C00, 0x3FFF, 128, dtype=np.uint16),
                     rng.integers(0, 65536, size=(8, 8, 24), dtype=np.uint16))
        b.add_aux_file("tokenizer.json", b'{"model":{"type":"BPE"}}')
        p_half = self.tmp / "half.exl3pack"
        b.write(p_half)
        with self.assertRaises(X.PackError) as cm:
            X.export_loader_v1(p_half, self.tmp / "la_half")
        self.assertIn("half-step", str(cm.exception).lower())
        # matrix bias
        b2 = X.PackBuilder()
        b2.add_matrix_blob("m", 128, 128, 8, X.CB_MUL1, b"\0" * 256, b"\0" * 256,
                           [("bytes", b"\0" * 8192)], bias_bytes=b"\0" * 256)
        p_bias = self.tmp / "bias.exl3pack"
        b2.write(p_bias)
        with self.assertRaises(X.PackError) as cm:
            X.export_loader_v1(p_bias, self.tmp / "la_bias")
        self.assertIn("bias", str(cm.exception).lower())
        # dense unsupported dtype (I64) and missing tokenizer/config
        b3 = X.PackBuilder()
        b3.model_config = {"model_type": "lfm3"}
        b3.add_dense("i", "I64", [1], data=b"\0" * 8)
        p_i64 = self.tmp / "i64.exl3pack"
        b3.write(p_i64)
        with self.assertRaises(X.PackError) as cm:
            X.export_loader_v1(p_i64, self.tmp / "la_i64")
        self.assertIn("dtype", str(cm.exception).lower())

    def test_reader_negctls_duplicates_aux_bounds(self):
        pack = self.tmp / "goodbase.exl3pack"
        X.convert_checkpoint(self.fx, pack)
        good = pack.read_bytes()
        pf = X.PackFile(pack)
        base_man = json.loads(_manifest_of(good))

        def expect_fail(new_man: dict | str, what: str):
            text = new_man if isinstance(new_man, str) else json.dumps(new_man, sort_keys=True, separators=(",", ":"))
            raw = _rewrite_manifest(good, pack, text)
            p = self.tmp / "mut.exl3pack"
            p.write_bytes(raw)
            with self.assertRaises(X.PackError, msg=what):
                X.PackFile(p)
            p.unlink()

        # duplicate same-kind tensor name
        m = json.loads(json.dumps(base_man))
        m["tensors"].append(json.loads(json.dumps(m["tensors"][0])))
        expect_fail(m, "duplicate same-kind tensor")
        # duplicate cross-kind name
        m = json.loads(json.dumps(base_man))
        dense_idx = next(i for i, t in enumerate(m["tensors"]) if t["kind"] == "dense")
        m["tensors"][dense_idx]["name"] = m["tensors"][0]["name"]
        expect_fail(m, "duplicate cross-kind tensor")
        # aux path traversal / absolute / backslash / duplicate
        for badname in ("../evil.json", "/etc/passwd", "a\\b.json", "a/../b.json", "./x.json", "a//b.json"):
            m = json.loads(json.dumps(base_man))
            m["files"][0]["name"] = badname
            expect_fail(m, f"aux unsafe {badname}")
        m = json.loads(json.dumps(base_man))
        m["files"].append(dict(m["files"][0]))
        expect_fail(m, "duplicate aux")
        # k overflow / K disagreement / missing K
        m = json.loads(json.dumps(base_man))
        mat0 = next(t for t in m["tensors"] if t["kind"] == "exl3_matrix")
        mat0["k"] = 4294967424
        expect_fail(m, "k overflow")
        m = json.loads(json.dumps(base_man))
        mat0 = next(t for t in m["tensors"] if t["kind"] == "exl3_matrix")
        mat0["K"] = 4.5
        expect_fail(m, "K mismatch")
        m = json.loads(json.dumps(base_man))
        mat0 = next(t for t in m["tensors"] if t["kind"] == "exl3_matrix")
        del mat0["K"]
        expect_fail(m, "missing K")
        # expert table outside tables region
        m = json.loads(json.dumps(base_man))
        m["expert_layouts"][0]["table_offset"] = pf.tables_offset - 1
        expect_fail(m, "expert table containment")
        # dense shape mismatch
        m = json.loads(json.dumps(base_man))
        dn = next(t for t in m["tensors"] if t["kind"] == "dense")
        dn["shape"] = [255]
        expect_fail(m, "dense shape size mismatch")
        # ngram hash codebook non-mul1
        m = json.loads(json.dumps(base_man))
        ng = next(t for t in m["tensors"] if t["kind"] == "exl3_ngram_table")
        ng["hash"]["codebook"] = "mcg"
        expect_fail(m, "ngram codebook in manifest")
        # header reserved field nonzero
        raw = bytearray(good)
        raw[20] = 1
        p = self.tmp / "mut.exl3pack"
        p.write_bytes(bytes(raw))
        with self.assertRaises(X.PackError):
            X.PackFile(p)
        p.unlink()

    def test_reader_strict_manifest_parity(self):
        pack = self.tmp / "parity.exl3pack"
        X.convert_checkpoint(self.fx, pack)
        good = pack.read_bytes()
        base_man = json.loads(_manifest_of(good))

        def expect_fail(new_man: dict | str, what: str):
            text = new_man if isinstance(new_man, str) else json.dumps(new_man, separators=(",", ":"))
            raw = _rewrite_manifest(good, pack, text)
            p = self.tmp / "parity_bad.exl3pack"
            p.write_bytes(raw)
            with self.assertRaises(X.PackError, msg=what):
                X.PackFile(p)
            p.unlink()

        def clone():
            return json.loads(json.dumps(base_man))

        # manifest version true (bool) must be rejected (1 == True in Python)
        m = clone()
        m["version"] = True
        expect_fail(m, "version true")
        # dense placement missing must be rejected like C++
        m = clone()
        dn = next(t for t in m["tensors"] if t["kind"] == "dense")
        del dn["placement"]
        expect_fail(m, "dense placement missing")
        # dense placement True must be rejected (True == 1 in Python)
        m = clone()
        dn = next(t for t in m["tensors"] if t["kind"] == "dense")
        dn["placement"] = True
        expect_fail(m, "dense placement true")
        # expert placement_default False must be rejected (False == 0 in Python)
        m = clone()
        m["expert_layouts"][0]["placement_default"] = False
        expect_fail(m, "expert placement_default false")
        # expert roles k/n float 128.0 must be rejected (C++ requires JSON int)
        for key in ("k", "n"):
            m = clone()
            m["expert_layouts"][0]["roles"][0][key] = float(m["expert_layouts"][0]["roles"][0][key])
            expect_fail(m, f"expert role {key} float")
        # int32-max dims rejected fail-closed (no overflow; Python big ints)
        m = clone()
        tok = next(t for t in m["tensors"] if t["kind"] == "exl3_token_embedding")
        tok["dim"] = 2147483647
        tok["groups"] = 8388608
        tok["row_words"] = 276824064
        tok["row_bytes"] = 553648128
        tok["rows"] = 1
        tok["signs_bytes"] = 4294967296
        expect_fail(m, "token int32-max dim")
        m = clone()
        ng = next(t for t in m["tensors"] if t["kind"] == "exl3_ngram_table")
        ng["dim"] = 2147483640
        ng["row_words"] = 268435456
        ng["row_bytes"] = 536870912
        ng["rows"] = 1
        expect_fail(m, "ngram int32-max dim")
        # pack v1: odd half-step k2 requires mul1 (cb=2) in manifest matrices
        for bad_cb in (0, 1):
            m = clone()
            hm = next(t for t in m["tensors"] if t["kind"] == "exl3_matrix" and t["k2"] == 3)
            hm["cb"] = bad_cb
            hm["type_id"] = X.TYPE_BASE | (bad_cb << 5) | 3
            expect_fail(m, f"half-step matrix cb={bad_cb}")
        # P3-1 parity: model_config must be object or null like C++ PackReader
        for bad_cfg in ("not-an-object", [1, 2], 123, True, False):
            m = clone()
            m["model_config"] = bad_cfg
            expect_fail(m, f"model_config non-object {bad_cfg!r}")

    def test_writer_negctls_python(self):
        rng = np.random.default_rng(33)

        def mat_input(name: str, k2: int = 8, cb: int = X.CB_MUL1):
            return (name, 128, 128, k2, cb,
                    rng.integers(0x2000, 0x2FFF, 128, dtype=np.uint16),
                    rng.integers(0x3C00, 0x3FFF, 128, dtype=np.uint16),
                    rng.integers(0, 65536, size=(8, 8, 8 * k2), dtype=np.uint16))
        # half-step matrix requires mul1: cb0/1 rejected by PackBuilder
        for bad_cb in (0, 1):
            b = X.PackBuilder()
            with self.assertRaises(X.PackError):
                b.add_matrix(*mat_input(f"bad_half_{bad_cb}", 3, bad_cb))
        # duplicate matrix names
        b = X.PackBuilder()
        args = mat_input("dup")
        b.add_matrix(*args)
        with self.assertRaises(X.PackError):
            b.add_matrix(*args)
        # duplicate cross-kind name
        b = X.PackBuilder()
        b.add_matrix(*mat_input("same"))
        with self.assertRaises(X.PackError):
            b.add_dense("same", "F32", [1], data=b"\0" * 4)
        # unsafe/duplicate aux
        b = X.PackBuilder()
        with self.assertRaises(X.PackError):
            b.add_aux_file("../evil.json", b"x")
        b.add_aux_file("ok.json", b"{}")
        with self.assertRaises(X.PackError):
            b.add_aux_file("ok.json", b"{}")
        # duplicate expert layer
        b = X.PackBuilder()
        ex = {"placement": 0, "gu_type": (2, 8), "d_type": (2, 8)}
        for role in ("gate", "up"):
            ex[f"{role}_suh"] = b"\0" * 256
            ex[f"{role}_svh"] = b"\0" * 256
            ex[f"{role}_trellis_segments"] = [("bytes", b"\0" * 8192)]
        ex["down_suh"] = b"\0" * 256
        ex["down_svh"] = b"\0" * 256
        ex["down_trellis_segments"] = [("bytes", b"\0" * 8192)]
        b.add_expert_layer_blob(0, "layers.0.experts", 128, 128, [ex])
        with self.assertRaises(X.PackError):
            b.add_expert_layer_blob(0, "layers.0.experts", 128, 128, [ex])
        # half-step expert down with non-mul1 cb rejected by PackBuilder
        b = X.PackBuilder()
        bad_ex = dict(ex)
        bad_ex["d_type"] = (1, 3)
        bad_ex["down_trellis_segments"] = [("bytes", b"\0" * 3072)]
        with self.assertRaises(X.PackError):
            b.add_expert_layer_blob(0, "bad_half_expert", 128, 128, [bad_ex])
        # ngram hash codebook not mul1
        b = X.PackBuilder()
        with self.assertRaises(X.PackError):
            b.add_ngram_table_blob("ng", 1, 160, 2, [("bytes", b"\0" * 42)], 42,
                                   b"\0" * 320, [0], [1], [1], 1, hash_obj={"codebook": "mcg"})
        # dense shape/bytes mismatch
        b = X.PackBuilder()
        with self.assertRaises(X.PackError):
            b.add_dense("d", "F32", [4], data=b"\0" * 8)

    def test_verify_json_cli(self):
        pack = self.tmp / "v.exl3pack"
        X.convert_checkpoint(self.fx, pack)
        r = subprocess.run([sys.executable, str(REPO / "tools/exl3_pack.py"), "verify",
                            "--pack", str(pack), "--json"], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        obj = json.loads(r.stdout)
        self.assertEqual(obj["matrices"], 4)
        jf = self.tmp / "summary.json"
        r = subprocess.run([sys.executable, str(REPO / "tools/exl3_pack.py"), "inspect",
                            "--pack", str(pack), "--json", str(jf)], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(json.loads(jf.read_text())["expert_layers"], 1)

    # ---- negative controls
    def _write_bad_matrix_ckpt(self, d: pathlib.Path, tensors: list) -> None:
        d.mkdir(parents=True, exist_ok=True)
        X.write_safetensors(d / "model.safetensors", tensors)

    def _expect_convert_fail(self, ckpt: pathlib.Path, out: pathlib.Path, what: str) -> None:
        with self.assertRaises(X.PackError, msg=what):
            X.convert_checkpoint(ckpt, out)
        if out.exists():
            out.unlink()

    def test_negctl_bad_checkpoints(self):
        rng = np.random.default_rng(12)
        base = self.tmp / "bad1"
        k, n = 128, 128
        good_tr = rng.integers(0, 65536, size=(8, 8, 32), dtype=np.uint16).view("<i2").tobytes()
        # wrong mul1 marker value
        self._write_bad_matrix_ckpt(base,
            [("m.trellis", "I16", [8, 8, 32], good_tr),
             ("m.suh", "F16", [k], b"\0" * 256), ("m.svh", "F16", [n], b"\0" * 256),
             ("m.mul1", "I32", [], struct.pack("<I", 0xDEADBEEF))])
        self._expect_convert_fail(base, self.tmp / "o.exl3pack", "bad marker value")
        # both markers
        base2 = self.tmp / "bad2"
        self._write_bad_matrix_ckpt(base2,
            [("m.trellis", "I16", [8, 8, 32], good_tr),
             ("m.suh", "F16", [k], b"\0" * 256), ("m.svh", "F16", [n], b"\0" * 256),
             ("m.mul1", "I32", [], struct.pack("<I", X.MUL1_MULT)),
             ("m.mcg", "I32", [], struct.pack("<I", X.MCG_MULT))])
        self._expect_convert_fail(base2, self.tmp / "o.exl3pack", "both markers")
        # missing svh
        base3 = self.tmp / "bad3"
        self._write_bad_matrix_ckpt(base3,
            [("m.trellis", "I16", [8, 8, 32], good_tr), ("m.suh", "F16", [k], b"\0" * 256)])
        self._expect_convert_fail(base3, self.tmp / "o.exl3pack", "missing svh")
        # invalid K=4.5 (k2=9) tile words = 72
        base4 = self.tmp / "bad4"
        self._write_bad_matrix_ckpt(base4,
            [("m.trellis", "I16", [8, 8, 72], b"\0" * (8 * 8 * 72 * 2)),
             ("m.suh", "F16", [k], b"\0" * 256), ("m.svh", "F16", [n], b"\0" * 256)])
        self._expect_convert_fail(base4, self.tmp / "o.exl3pack", "invalid K=4.5")
        # half-step K=1.5 (k2=3) with mcg / 3inst codebook rejected (mul1-only)
        half_tr = rng.integers(0, 65536, size=(8, 8, 24), dtype=np.uint16).view("<i2").tobytes()
        base4m = self.tmp / "bad4m"
        self._write_bad_matrix_ckpt(base4m,
            [("m.trellis", "I16", [8, 8, 24], half_tr),
             ("m.suh", "F16", [k], b"\0" * 256), ("m.svh", "F16", [n], b"\0" * 256),
             ("m.mcg", "I32", [], struct.pack("<I", X.MCG_MULT))])
        self._expect_convert_fail(base4m, self.tmp / "o.exl3pack", "half-step mcg")
        base4i = self.tmp / "bad4i"
        self._write_bad_matrix_ckpt(base4i,
            [("m.trellis", "I16", [8, 8, 24], half_tr),
             ("m.suh", "F16", [k], b"\0" * 256), ("m.svh", "F16", [n], b"\0" * 256)])
        self._expect_convert_fail(base4i, self.tmp / "o.exl3pack", "half-step 3inst")
        # expert gap / missing role
        base5 = self.tmp / "bad5"
        tr = lambda: rng.integers(0, 65536, size=(8, 8, 32), dtype=np.uint16).view("<i2").tobytes()
        tl = []
        for e in (0, 2):
            for role in ("gate_proj", "up_proj", "down_proj"):
                tag = f"model.layers.0.mlp.experts.{e}.{role}"
                tl += [(tag + ".trellis", "I16", [8, 8, 32], tr()),
                       (tag + ".suh", "F16", [128], b"\0" * 256),
                       (tag + ".svh", "F16", [128], b"\0" * 256),
                       (tag + ".mul1", "I32", [], struct.pack("<I", X.MUL1_MULT))]
        self._write_bad_matrix_ckpt(base5, tl)
        self._expect_convert_fail(base5, self.tmp / "o.exl3pack", "expert index gap")
        # token embedding row_words mismatch vs groups/K
        base6 = self.tmp / "bad6"
        self._write_bad_matrix_ckpt(base6,
            [("emb.trellis", "I16", [4, 34], b"\0" * (4 * 34 * 2)),
             ("emb.signs", "F16", [1, 256], b"\0" * 512)])
        self._expect_convert_fail(base6, self.tmp / "o.exl3pack", "token embedding row_words")
        # ngram aux missing head_bias
        base7 = self.tmp / "bad7"
        X.write_safetensors(base7 / "model.safetensors", [("d.weight", "F16", [2], b"\0" * 4)])
        X.write_safetensors(base7 / "ngram_embedding.safetensors", [
            ("ng.trellis", "I16", [4, 21], b"\0" * (4 * 21 * 2)),
            ("ng.head_offsets", "I64", [1], b"\0" * 8),
            ("ng.head_vocab_sizes", "I64", [1], b"\0" * 8),
            ("ng.layer_multipliers", "I64", [1], b"\0" * 8),
        ], metadata={"format": "exl3_ngram_trellis", "version": "1", "K": "2", "row_dim": "160",
                     "rows": "4", "shard_rows": "4"})
        self._expect_convert_fail(base7, self.tmp / "o.exl3pack", "ngram missing head_bias")
        # truncated safetensors
        base8 = self.tmp / "bad8"
        X.write_safetensors(base8 / "model.safetensors", [("d.weight", "F16", [16], b"\0" * 32)])
        raw = (base8 / "model.safetensors").read_bytes()
        (base8 / "model.safetensors").write_bytes(raw[:-8])
        self._expect_convert_fail(base8, self.tmp / "o.exl3pack", "truncated safetensors")

    def test_negctl_corrupted_pack_rejected(self):
        pack = self.tmp / "good.exl3pack"
        X.convert_checkpoint(self.fx, pack)
        pf = X.PackFile(pack)
        good = pack.read_bytes()

        def fail(raw: bytes, what: str):
            p = self.tmp / "mut.exl3pack"
            p.write_bytes(raw)
            with self.assertRaises(X.PackError, msg=what):
                X.PackFile(p)
            p.unlink()

        fail(b"\0" + good[1:], "bad magic")
        fail(good[:8] + struct.pack("<I", 99) + good[12:], "bad version")
        fail(good[:-4], "truncated pack")
        # corrupt manifest JSON
        b = bytearray(good)
        b[pf.manifest_offset] = ord("X")
        fail(bytes(b), "bad manifest json")
        # mutate k2 field 8 -> 9
        idx = good.find(b'"k2":8', pf.manifest_offset, pf.manifest_offset + pf.manifest_bytes)
        self.assertGreaterEqual(idx, 0)
        b = bytearray(good)
        b[idx + 5] = ord("9")
        fail(bytes(b), "invalid k2=9")
        # mutate cb 2 -> 3 (same length)
        idx = good.find(b'"cb":2', pf.manifest_offset, pf.manifest_offset + pf.manifest_bytes)
        self.assertGreaterEqual(idx, 0)
        b = bytearray(good)
        b[idx + 5] = ord("3")
        fail(bytes(b), "invalid cb=3")
        # corrupt expert record placement at offset 20
        lay = pf.expert_layouts[0]
        b = bytearray(good)
        b[lay["table_offset"] + 20] = 99
        fail(bytes(b), "bad expert placement")
        # corrupt expert type tag -> 0 (invalid)
        b = bytearray(good)
        b[lay["table_offset"] + 16] = 0
        b[lay["table_offset"] + 17] = 0
        fail(bytes(b), "bad expert type")
        # expert1 down half-step k2=3 with cb=1 (0xE323) rejected
        b = bytearray(good)
        b[lay["table_offset"] + 32 + 18] = 0x23
        b[lay["table_offset"] + 32 + 19] = 0xE3
        fail(bytes(b), "expert half-step non-mul1")
        # corrupt token embedding row_bytes: replace "row_bytes":66 -> "row_bytes":68 same length
        idx = good.find(b'"row_bytes":66', pf.manifest_offset, pf.manifest_offset + pf.manifest_bytes)
        self.assertGreaterEqual(idx, 0)
        b = bytearray(good)
        b[idx + 13] = ord("6")
        b[idx + 14] = ord("8")
        fail(bytes(b), "token embedding row_bytes mismatch")


class Lfm3EndToEndTests(unittest.TestCase):
    """LFM3-shaped ExLlamaV3 checkpoint -> UHX3PACK -> merged C++ loader -> CPU oracle parity."""
    @classmethod
    def setUpClass(cls):
        cls.tmp = pathlib.Path(tempfile.mkdtemp(prefix="exl3_lfm3_e2e_"))
        cls.loader = cls.tmp / "exl3_loader_test"
        subprocess.run([
            "g++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-I", str(REPO / "include"),
            str(REPO / "src/core/exl3_loader.cpp"), str(REPO / "tests/core/exl3_loader_test.cpp"),
            "-o", str(cls.loader)], check=True)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def _loader_check(self, pack: pathlib.Path):
        return subprocess.run([str(self.loader), "--check", str(pack)], capture_output=True, text=True)

    def test_lfm3_checkpoint_convert_loader_and_oracle(self):
        fx = self.tmp / "lfm3_ckpt"
        info = X.make_lfm3_fixture(fx)
        pack = self.tmp / "lfm3.exl3pack"
        rep = X.convert_checkpoint(fx, pack)
        pf = X.PackFile(pack)
        self.assertEqual(pf.model_config.get("model_type"), "lfm3")
        self.assertEqual(len(pf.matrices), len(info["matrix_names"]))
        self.assertEqual(len(pf.matrices), 19)
        self.assertEqual(len(pf.dense), len(info["dense_names"]))
        self.assertEqual(len(pf.dense), 19)
        self.assertEqual(len(pf.expert_layouts), 0)
        aux = [f["name"] for f in pf.aux_files]
        self.assertIn("tokenizer.json", aux)
        self.assertIn("config.json", aux)
        self.assertEqual(rep["aux_files"], sorted(aux))
        # merged C++ loader accepts the LFM3 pack (canonical schema + family hook)
        r = self._loader_check(pack)
        self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
        self.assertIn("schema=canonical", r.stdout)
        self.assertIn("family=lfm3", r.stdout)
        self.assertIn("exl3_tensors=19", r.stdout)
        self.assertIn("dense_tensors=19", r.stdout)
        self.assertIn("embeddings=0 expert_layouts=0", r.stdout)
        # converter payload fidelity: all matrix blobs and dense tensors verbatim from source
        src = X.SafeTensors(fx / "model.safetensors")
        for name in info["matrix_names"]:
            exp = src.read_bytes(name + ".suh") + src.read_bytes(name + ".svh") + \
                src.read_bytes(name + ".trellis")
            self.assertEqual(pf.read_matrix_blob(name), exp, name)
        for name in info["dense_names"]:
            self.assertEqual(pf.read_dense(name), src.read_bytes(name), name)
        # dense shape metadata preserved (shortconv Conv1d 3-D, attn_gate [16, hidden])
        self.assertEqual(pf.dense["model.layers.0.conv.conv.weight"]["shape"], [256, 1, 7])
        self.assertEqual(pf.dense["model.layers.0.self_attn.gate_proj.weight"]["shape"], [16, 256])
        # CPU oracle parity vs independent numpy reference (mul1 K=4 decoder + K=6 lm_head)
        for name in ("model.layers.0.feed_forward.w1", "model.layers.1.self_attn.q_proj", "lm_head"):
            m = pf.matrices[name]
            blob = pf.read_matrix_blob(name)
            suh = np.frombuffer(blob[:2 * m["k"]], dtype="<f2")
            svh = np.frombuffer(blob[2 * m["k"]:2 * (m["k"] + m["n"])], dtype="<f2")
            tr = np.frombuffer(blob[2 * (m["k"] + m["n"]):], dtype="<u2").reshape(
                m["k"] // 16, m["n"] // 16, 8 * m["k2"])
            ref = R.weight(tr, suh, svh)
            got = pf.decode_weight_f32(name)
            self.assertLess(float(np.max(np.abs(got - ref))),
                            1e-9 * max(1.0, float(np.max(np.abs(ref)))), name)

    def test_lfm3_missing_tokenizer_fails_closed_and_overrides_recover(self):
        fx = self.tmp / "lfm3_notok"
        X.make_lfm3_fixture(fx)
        tok = (fx / "tokenizer.json").read_bytes()
        (fx / "tokenizer.json").unlink()
        bad_out = self.tmp / "notok.exl3pack"
        with self.assertRaises(X.PackError) as cm:
            X.convert_checkpoint(fx, bad_out)
        self.assertIn("tokenizer", str(cm.exception).lower())
        self.assertFalse(bad_out.exists(), "converter must not write a pack that the loader refuses")
        # --tokenizer override recovers and produces a loader-accepted LFM3 pack
        tok_file = self.tmp / "tok_override.json"
        tok_file.write_bytes(tok)
        out = self.tmp / "recovered.exl3pack"
        rep = X.convert_checkpoint(fx, out, tokenizer_file=tok_file)
        self.assertIn("tokenizer.json", rep["aux_files"])
        r = self._loader_check(out)
        self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
        self.assertIn("family=lfm3", r.stdout)
        # CLI --tokenizer path as well
        cli_out = self.tmp / "cli_recovered.exl3pack"
        r = subprocess.run([
            sys.executable, str(REPO / "tools/exl3_pack.py"), "convert",
            "--checkpoint", str(fx), "--out", str(cli_out), "--tokenizer", str(tok_file)],
            capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(self._loader_check(cli_out).returncode, 0)
        # --config override when config.json is absent from the checkpoint
        cfg = (fx / "config.json").read_bytes()
        (fx / "config.json").unlink()
        cfg_file = self.tmp / "cfg_override.json"
        cfg_file.write_bytes(cfg)
        out_cfg = self.tmp / "cfg_recovered.exl3pack"
        X.convert_checkpoint(fx, out_cfg, config_file=cfg_file, tokenizer_file=tok_file)
        pf = X.PackFile(out_cfg)
        self.assertEqual(pf.model_config.get("model_type"), "lfm3")
        self.assertIn("config.json", [f["name"] for f in pf.aux_files])
        r = self._loader_check(out_cfg)
        self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
        self.assertIn("family=lfm3", r.stdout)

    def test_qfn_shaped_synthetic_fixture_convert_loader_hook(self):
        """QFN-shaped config/tokenizer synthetic fixture -> canonical pack -> merged loader qwen4exp hook."""
        fx = self.tmp / "qfn_ckpt"
        info = X.make_lfm3_fixture(fx)
        base = json.loads((fx / "config.json").read_text())
        qfn_cfg = {
            "architectures": ["Qwen4ExpForCausalLM"],
            "model_type": "qwen4exp",
            "hidden_size": 256,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "vocab_size": 128,
            "rms_norm_eps": 1e-5,
            "moe_intermediate_size": 768,
            "num_experts": 8,
            "layer_types": ["linear_attention", "full_attention"],
            "tie_word_embeddings": False,
            "quantization_config": base["quantization_config"],
        }
        (fx / "config.json").write_text(json.dumps(qfn_cfg, indent=2, sort_keys=True) + "\n")
        pack = self.tmp / "qfn.exl3pack"
        rep = X.convert_checkpoint(fx, pack)
        self.assertIn("tokenizer.json", rep["aux_files"])
        pf = X.PackFile(pack)
        self.assertEqual(pf.model_config.get("model_type"), "qwen4exp")
        r = self._loader_check(pack)
        self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
        self.assertIn("schema=canonical", r.stdout)
        self.assertIn("family=qwen4exp", r.stdout)
        # nested text_config shape also accepted by the loader hook
        nested = dict(qfn_cfg)
        for k in ("hidden_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads",
                  "head_dim", "vocab_size", "rms_norm_eps", "moe_intermediate_size", "num_experts",
                  "layer_types", "tie_word_embeddings"):
            nested.pop(k)
        nested["text_config"] = {k: qfn_cfg[k] for k in (
            "hidden_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads",
            "head_dim", "vocab_size", "rms_norm_eps", "moe_intermediate_size", "num_experts",
            "layer_types", "tie_word_embeddings")}
        nested_pack = self.tmp / "qfn_nested.exl3pack"
        X.convert_checkpoint(fx, nested_pack, config_file=self._write_cfg(nested, "qfn_nested_cfg.json"))
        r = self._loader_check(nested_pack)
        self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
        self.assertIn("family=qwen4exp", r.stdout)
        # fail closed: missing layer_types in the QFN config
        bad = dict(qfn_cfg)
        bad.pop("layer_types")
        bad_pack = self.tmp / "qfn_bad.exl3pack"
        X.convert_checkpoint(fx, bad_pack, config_file=self._write_cfg(bad, "qfn_bad_cfg.json"))
        r = self._loader_check(bad_pack)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("missing required key 'layer_types'", r.stderr + r.stdout)
        # fail closed: qwen4exp checkpoint without tokenizer.json is not written
        (fx / "tokenizer.json").unlink()
        notok = self.tmp / "qfn_notok.exl3pack"
        with self.assertRaises(X.PackError) as cm:
            X.convert_checkpoint(fx, notok)
        self.assertIn("tokenizer", str(cm.exception).lower())
        self.assertFalse(notok.exists())

    def _write_cfg(self, obj, name):
        p = self.tmp / name
        p.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")
        return p

    def test_lfm3_negctls_bad_sidecars_and_unknown_family(self):
        fx = self.tmp / "lfm3_neg"
        X.make_lfm3_fixture(fx)
        # invalid tokenizer override fails closed
        bad_tok = self.tmp / "bad_tok.json"
        bad_tok.write_text("not json")
        with self.assertRaises(X.PackError) as cm:
            X.convert_checkpoint(fx, self.tmp / "nope1.exl3pack", tokenizer_file=bad_tok)
        self.assertIn("tokenizer", str(cm.exception).lower())
        # invalid config override fails closed
        bad_cfg = self.tmp / "bad_cfg.json"
        bad_cfg.write_text("[1,2]")
        with self.assertRaises(X.PackError) as cm:
            X.convert_checkpoint(fx, self.tmp / "nope2.exl3pack", config_file=bad_cfg)
        self.assertIn("config", str(cm.exception).lower())
        # declared unknown family converts structurally, but the loader refuses it fail-closed
        cfg = json.loads((fx / "config.json").read_text())
        cfg["model_type"] = "llama"
        (fx / "config.json").write_text(json.dumps(cfg))
        p_unknown = self.tmp / "unknown.exl3pack"
        X.convert_checkpoint(fx, p_unknown)
        r = self._loader_check(p_unknown)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("unsupported EXL3 model family", r.stderr + r.stdout)
        # malformed tokenizer.json already in checkpoint fails closed before writing a pack
        (fx / "config.json").write_text(json.dumps(X.make_lfm3_fixture(self.tmp / "tmp_for_cfg")["config"]))
        (fx / "tokenizer.json").write_text("{bad")
        bad_out = self.tmp / "nope3.exl3pack"
        with self.assertRaises(X.PackError) as cm:
            X.convert_checkpoint(fx, bad_out)
        self.assertIn("tokenizer", str(cm.exception).lower())
        self.assertFalse(bad_out.exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
