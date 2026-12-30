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
        for cb in range(3):
            for k2 in (2, 3, 8):
                suh = rng.integers(0x2000, 0x2FFF, k, dtype=np.uint16)
                svh = rng.integers(0x3C00, 0x3FFF, n, dtype=np.uint16)
                tr = rng.integers(0, 65536, size=(k // 16, n // 16, 8 * k2), dtype=np.uint16)
                blob = suh.tobytes() + svh.tobytes() + tr.tobytes()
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
        self.assertEqual((d["k2"], d["cb"]), (3, 1))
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
        # dense passthrough exact bytes
        src = X.SafeTensors(self.fx / "model.safetensors")
        self.assertEqual(pf.read_dense("model.norm.weight"), src.read_bytes("model.norm.weight"))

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
        # corrupt token embedding row_bytes: replace "row_bytes":66 -> "row_bytes":68 same length
        idx = good.find(b'"row_bytes":66', pf.manifest_offset, pf.manifest_offset + pf.manifest_bytes)
        self.assertGreaterEqual(idx, 0)
        b = bytearray(good)
        b[idx + 13] = ord("6")
        b[idx + 14] = ord("8")
        fail(bytes(b), "token embedding row_bytes mismatch")


if __name__ == "__main__":
    unittest.main(verbosity=2)
