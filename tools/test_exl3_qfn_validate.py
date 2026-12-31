#!/usr/bin/env python3
"""Tests + fail-closed negctls for tools/exl3_qfn_validate.py (QFN structural validator).

Run:
    python3 -m unittest tools.test_exl3_qfn_validate -v

Pure host, node3-safe: synthetic deterministic fixtures only, no weights/downloads/GPU.
Also cross-checks the merged C++ canonical loader (`exl3_loader_test --check`) on the
positive QFN fixtures and key negative fixtures.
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

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))
import exl3_pack as X  # noqa: E402
import exl3_qfn_validate as Q  # noqa: E402


def _read_pack(path: pathlib.Path):
    raw = path.read_bytes()
    hdr = list(X.HEADER_STRUCT.unpack(raw[:X.HEADER_BYTES]))
    moff, mbytes = hdr[5], hdr[6]
    assert moff + mbytes == len(raw), "fixture manifest expected to be trailing"
    man = json.loads(raw[moff:moff + mbytes].decode("utf-8"))
    return raw, hdr, man


def _write_manifest(raw: bytes, hdr: list[int], man: dict, dst: pathlib.Path) -> None:
    moff = hdr[5]
    mb = json.dumps(man, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    out = bytearray(raw[:moff])
    out.extend(mb)
    hdr = list(hdr)
    hdr[6] = len(mb)
    hdr[10] = len(out)
    out[:X.HEADER_BYTES] = X.HEADER_STRUCT.pack(*hdr)
    dst.write_bytes(bytes(out))


def _append_dense(man: dict, name: str, template_name: str = "model.norm.weight",
                  shape: list[int] | None = None) -> None:
    tmpl = next(t for t in man["tensors"] if t["kind"] == "dense" and t["name"] == template_name)
    e = dict(tmpl)
    e["name"] = name
    if shape is not None:
        e["shape"] = list(shape)
        e["rows"] = shape[0] if len(shape) >= 1 else 0
        e["cols"] = shape[1] if len(shape) >= 2 else 0
    man["tensors"].append(e)


class QfnValidatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = pathlib.Path(tempfile.mkdtemp(prefix="exl3_qfn_cases_"))
        cls.loader = cls.tmp / "exl3_loader_test"
        subprocess.run([
            "g++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-I", str(REPO / "include"),
            str(REPO / "src/core/exl3_loader.cpp"),
            str(REPO / "tests/core/exl3_loader_test.cpp"),
            "-o", str(cls.loader)], check=True)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def _cli(self, pack: pathlib.Path):
        return subprocess.run(
            [sys.executable, str(REPO / "tools/exl3_qfn_validate.py"), str(pack)],
            capture_output=True, text=True)

    def _loader_check(self, pack: pathlib.Path):
        return subprocess.run([str(self.loader), "--check", str(pack)],
                              capture_output=True, text=True)

    def _fixture(self, name: str, nested: bool = False) -> pathlib.Path:
        p = self.tmp / name
        Q.make_qfn_fixture(p, nested_text_config=nested)
        return p

    # ---- positive fixtures: flat and nested text_config
    def test_positive_flat_and_nested_validate_and_cpp_loader(self):
        for nested, name in ((False, "qfn_flat.exl3pack"), (True, "qfn_nested.exl3pack")):
            pack = self._fixture(name, nested=nested)
            r = self._cli(pack)
            self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
            self.assertIn("QFN pack OK", r.stdout)
            self.assertIn("structural validation only", r.stdout)
            self.assertIn("no real QFN weight validation", r.stdout)
            self.assertIn("family=qwen4exp", r.stdout)
            # validator JSON summary
            rj = subprocess.run(
                [sys.executable, str(REPO / "tools/exl3_qfn_validate.py"), str(pack), "--json"],
                capture_output=True, text=True)
            self.assertEqual(rj.returncode, 0, rj.stderr)
            s = json.loads(rj.stdout)
            self.assertEqual(s["validation"], "structural-only")
            self.assertEqual(s["family"], "qwen4exp")
            self.assertEqual(s["num_hidden_layers"], 2)
            self.assertEqual(s["num_experts"], 2)
            self.assertEqual(s["expert_layers"], 2)
            # merged C++ loader accepts the canonical QFN-shaped fixture (flat + nested hook)
            lr = self._loader_check(pack)
            self.assertEqual(lr.returncode, 0, lr.stderr + lr.stdout)
            self.assertIn("schema=canonical", lr.stdout)
            self.assertIn("family=qwen4exp", lr.stdout)
            # nested config shape: geometry lives under text_config
            if nested:
                pf = X.PackFile(pack)
                self.assertIn("text_config", pf.model_config)
                self.assertNotIn("hidden_size", pf.model_config)

    def test_fixture_cli_documented_usage_no_positional(self):
        """`--fixture-out FILE [--nested-text-config]` must work without a dummy positional PACK."""
        for nested, flag, name in ((False, [], "cli_flat.exl3pack"),
                                   (True, ["--nested-text-config"], "cli_nested.exl3pack")):
            out = self.tmp / name
            r = subprocess.run(
                [sys.executable, str(REPO / "tools/exl3_qfn_validate.py"),
                 "--fixture-out", str(out)] + flag,
                capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
            self.assertTrue(out.exists())
            vr = self._cli(out)
            self.assertEqual(vr.returncode, 0, vr.stderr + vr.stdout)
            lr = self._loader_check(out)
            self.assertEqual(lr.returncode, 0, lr.stderr + lr.stdout)
            self.assertIn("family=qwen4exp", lr.stdout)
        # missing PACK without --fixture-out remains a usage error (rc=2)
        bad = subprocess.run(
            [sys.executable, str(REPO / "tools/exl3_qfn_validate.py")],
            capture_output=True, text=True)
        self.assertEqual(bad.returncode, 2)

    # ---- fail-closed plantable negative controls (all via CLI, every one must rc=1)
    def _negative_cases(self):
        base = self._fixture("neg_base.exl3pack")
        raw, hdr, man = _read_pack(base)

        cases = []

        def add(name, mutate, expect):
            dst = self.tmp / f"neg_{name}.exl3pack"
            r2, h2, m2 = _read_pack(base)
            res = mutate(r2, h2, m2, dst)
            if res is not None:
                dst = res
            cases.append((name, dst, expect))

        def m_bad_family(r, h, m, dst):
            m["model_config"]["model_type"] = "llama"
            _write_manifest(r, h, m, dst)

        add("bad_config_family", m_bad_family, "model_type")

        def m_missing_tok(r, h, m, dst):
            m["files"] = [f for f in m["files"] if f["name"] != "tokenizer.json"]
            _write_manifest(r, h, m, dst)

        add("missing_tokenizer_aux", m_missing_tok, "tokenizer")

        def m_no_config(r, h, m, dst):
            m.pop("model_config", None)
            m["files"] = [f for f in m["files"] if f["name"] != "config.json"]
            _write_manifest(r, h, m, dst)

        add("missing_all_config", m_no_config, "no config")

        def m_bad_tok_schema(r, h, m, dst):
            b = r.replace(b'"type":"BPE"', b'"type":"XYZ"')
            self.assertNotEqual(b, r)
            dst.write_bytes(b)

        add("bad_tokenizer_schema", m_bad_tok_schema, "BPE")

        def m_leaked_trellis(r, h, m, dst):
            _append_dense(m, "model.layers.0.self_attn.q_proj.trellis")
            _write_manifest(r, h, m, dst)

        add("leaked_trellis_dense", m_leaked_trellis, "leaks")

        def m_dup_name(r, h, m, dst):
            _append_dense(m, "model.norm.weight")
            _write_manifest(r, h, m, dst)

        add("duplicate_tensor_name", m_dup_name, "duplicate")

        def m_unknown_name(r, h, m, dst):
            _append_dense(m, "model.layers.0.mystery_proj.weight")
            _write_manifest(r, h, m, dst)

        add("unknown_tensor_name", m_unknown_name, "unknown/non-QFN")

        def m_bad_dense_shape(r, h, m, dst):
            t = next(t for t in m["tensors"] if t["name"] == "model.norm.weight")
            t["shape"] = [128, 2]
            _write_manifest(r, h, m, dst)

        add("wrong_dense_shape", m_bad_dense_shape, "shape")

        def m_bad_expert_layer(r, h, m, dst):
            m["expert_layouts"][0]["layer"] = 2
            _write_manifest(r, h, m, dst)

        add("malformed_expert_layout_layer", m_bad_expert_layer, "expert_layouts layers")

        def m_bad_half_step(r, h, m, dst):
            pf = X.PackFile(base)
            to = pf.expert_layouts[0]["table_offset"]
            b = bytearray(r)
            # record 0 d_type at +18: half-step k2=3 with cb=1 (0xE323) is invalid
            b[to + 18:to + 20] = struct.pack("<H", 0xE323)
            dst.write_bytes(bytes(b))

        add("bad_half_step_record", m_bad_half_step, "half")

        def m_bad_record_geometry(r, h, m, dst):
            pf = X.PackFile(base)
            to = pf.expert_layouts[0]["table_offset"]
            rec = pf.expert_layouts[0]["records"][0]
            b = bytearray(r)
            b[to + 12:to + 16] = struct.pack("<I", rec["gate_up_bytes"] + 64)
            dst.write_bytes(bytes(b))

        add("bad_expert_record_geometry", m_bad_record_geometry, "gate_up_bytes")

        def m_bad_expert_dims_config(r, h, m, dst):
            # change moe_intermediate_size in both config surfaces 128 -> 256 (same length)
            self.assertIn(b'"moe_intermediate_size": 128', r)
            b = r.replace(b'"moe_intermediate_size": 128',
                          b'"moe_intermediate_size": 256', 1)
            # parse mutated manifest from b (offsets same because length preserved)
            moff, mbytes = h[5], h[6]
            man2 = json.loads(b[moff:moff + mbytes].decode("utf-8"))
            man2["model_config"]["moe_intermediate_size"] = 256
            _write_manifest(bytes(b), h, man2, dst)

        add("config_geometry_mismatch", m_bad_expert_dims_config, "dims")

        def m_bad_embed_dim(r, h, m, dst):
            t = next(t for t in m["tensors"] if t["name"] == "model.embed_tokens")
            self.assertEqual(t["dim"], 256)
            t["dim"] = 128
            _write_manifest(r, h, m, dst)

        add("bad_embedding_dim", m_bad_embed_dim, "dim")

        # ---- P2-2 presence negctls: skeleton pack / missing layer surface must fail closed
        def m_missing_all_layers(r, h, m, dst):
            m["tensors"] = [t for t in m["tensors"]
                            if not t["name"].startswith("model.layers.")]
            _write_manifest(r, h, m, dst)

        add("missing_all_layer_tensors", m_missing_all_layers, "missing required")

        def m_missing_routers(r, h, m, dst):
            m["tensors"] = [t for t in m["tensors"]
                            if t["name"] not in ("model.layers.0.mlp.gate.weight",
                                                 "model.layers.1.mlp.gate.weight")]
            _write_manifest(r, h, m, dst)

        add("missing_router_all_layers", m_missing_routers, "mlp.gate")

        def m_missing_linear_surface(r, h, m, dst):
            m["tensors"] = [t for t in m["tensors"]
                            if not t["name"].startswith("model.layers.0.linear_attn.")]
            _write_manifest(r, h, m, dst)

        add("missing_linear_attention_surface", m_missing_linear_surface, "linear_attn")

        def m_missing_indexer_surface(r, h, m, dst):
            m["tensors"] = [t for t in m["tensors"]
                            if not t["name"].startswith("model.layers.1.self_attn.indexer.")]
            _write_manifest(r, h, m, dst)

        add("missing_full_attention_indexer", m_missing_indexer_surface, "indexer")

        # ---- P2-3 derivable shape negctls (keep blob byte counts so PackFile accepts)
        def _set_shape(m, name, shape):
            t = next(t for t in m["tensors"] if t["name"] == name)
            t["shape"] = list(shape)
            t["rows"] = shape[0]
            t["cols"] = shape[1] if len(shape) >= 2 else 0

        def m_bad_o_proj_dense(r, h, m, dst):
            _set_shape(m, "model.layers.1.self_attn.o_proj.weight", [512, 128])
            _write_manifest(r, h, m, dst)

        add("bad_dense_o_proj_shape", m_bad_o_proj_dense, "o_proj")

        def m_bad_linear_out_proj(r, h, m, dst):
            _set_shape(m, "model.layers.0.linear_attn.out_proj.weight", [128, 256])
            _write_manifest(r, h, m, dst)

        add("bad_linear_attn_out_proj_shape", m_bad_linear_out_proj, "out_proj")

        def m_bad_indexer_q_proj(r, h, m, dst):
            t = next(t for t in m["tensors"]
                     if t["name"] == "model.layers.1.self_attn.indexer.index_qk_proj.weight")
            t["name"] = "model.layers.1.self_attn.indexer.q_proj.weight"
            _write_manifest(r, h, m, dst)

        add("bad_indexer_q_proj_shape", m_bad_indexer_q_proj, "shape")

        def m_bad_in_proj_qkv_rank(r, h, m, dst):
            _set_shape(m, "model.layers.0.linear_attn.in_proj_qkv.weight", [65536])
            _write_manifest(r, h, m, dst)

        add("bad_linear_attn_in_proj_qkv_rank", m_bad_in_proj_qkv_rank, "shape")

        def m_bad_merged_experts_dense(r, h, m, dst):
            _append_dense(m, "model.layers.0.mlp.experts.gate_up_proj")
            _write_manifest(r, h, m, dst)

        add("bad_merged_experts_gate_up_shape", m_bad_merged_experts_dense, "gate_up_proj")

        def m_bad_matrix_o_proj(r, h, m, dst):
            t = next(t for t in m["tensors"]
                     if t["name"] == "model.layers.1.mlp.shared_expert.down_proj")
            t["name"] = "model.layers.1.self_attn.o_proj"
            _write_manifest(r, h, m, dst)

        add("bad_matrix_o_proj_dims", m_bad_matrix_o_proj, "dims")

        def m_ambiguous_tokenizer(r, h, m, dst):
            tok = next(f for f in m["files"] if f["name"] == "tokenizer.json")
            extra = dict(tok)
            extra["name"] = "alt.tokenizer.json"
            m["files"].append(extra)
            _write_manifest(r, h, m, dst)

        add("ambiguous_tokenizer_aux", m_ambiguous_tokenizer, "ambiguous tokenizer")

        return cases

    def test_negctls_fail_closed_rc1(self):
        cases = self._negative_cases()
        self.assertGreaterEqual(len(cases), 8)
        for name, pack, expect in cases:
            with self.subTest(negctl=name):
                r = self._cli(pack)
                self.assertEqual(r.returncode, 1,
                                 f"{name}: expected rc=1, got {r.returncode}; {r.stdout}{r.stderr}")
                self.assertIn("QFN PACK INVALID", r.stderr)
                self.assertIn(expect.lower(), (r.stderr + r.stdout).lower(),
                              f"{name}: expected reason containing {expect!r}")

    def test_cpp_loader_refuses_key_negative_fixtures(self):
        cases = dict((name, pack) for name, pack, _ in self._negative_cases())
        for name in ("bad_config_family", "missing_tokenizer_aux", "bad_tokenizer_schema",
                     "bad_half_step_record", "bad_expert_record_geometry"):
            with self.subTest(negctl=name):
                r = self._loader_check(cases[name])
                self.assertNotEqual(r.returncode, 0,
                                    f"{name}: C++ loader unexpectedly accepted pack: {r.stdout}")
                self.assertTrue((r.stderr + r.stdout).strip(),
                                f"{name}: C++ loader gave no refusal reason")


if __name__ == "__main__":
    unittest.main(verbosity=2)
