"""Tests for tools/head_vocab.py: the runtime LM head subset (Phase 1 canary).

    python -m unittest tools.test_head_vocab
"""
from __future__ import annotations

import struct
import sys
import tempfile
import unittest
from array import array
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import strata_tokenizer as ST  # noqa: E402
try:
    import head_vocab as HV  # noqa: E402
except ImportError:
    HV = None


def build_fixture():
    """A minimal byte-level BPE vocab with every fixture class."""
    tokens = []
    types = []
    ids = {}

    for b in range(256):
        ids.setdefault("byte", []).append(len(tokens))
        tokens.append(ST.BYTE_TO_UNICODE[b])
        types.append(6)
    ids["bytes"] = ids["byte"]
    ids["byte_ids"] = list(ids["byte"])

    for name in ("<|im_start|>", "<|im_end|>", "<think>"):
        ids.setdefault("special", []).append(len(tokens))
        tokens.append(name)
        types.append(4 if name == "<think>" else 3)
    ids["special_ids"] = ids["special"]

    id_frag = len(tokens)
    tokens.append(ST.BYTE_TO_UNICODE[0xE2] + ST.BYTE_TO_UNICODE[0x98])
    types.append(1)
    ids["frag_id"] = id_frag

    id_hello = len(tokens)
    tokens.append("hello")
    types.append(1)
    ids["ascii_word"] = id_hello

    def mono(text):
        raw = text.encode("utf-8")
        return "".join(ST.BYTE_TO_UNICODE[b] for b in raw)

    id_math = len(tokens)
    tokens.append(mono("±"))
    types.append(1)
    ids["math"] = id_math

    id_greek = len(tokens)
    tokens.append(mono("α"))
    types.append(1)
    ids["greek"] = id_greek

    id_box = len(tokens)
    tokens.append(mono("─"))
    types.append(1)
    ids["box"] = id_box

    id_latin1 = len(tokens)
    tokens.append(mono("é"))
    types.append(1)
    ids["latin1"] = id_latin1

    id_cjk = len(tokens)
    tokens.append(mono("漢"))
    types.append(1)
    ids["cjk"] = id_cjk

    id_cyrillic = len(tokens)
    tokens.append(mono("К"))
    types.append(1)
    ids["cyrillic"] = id_cyrillic

    id_emoji = len(tokens)
    tokens.append(mono("😀"))
    types.append(1)
    ids["emoji"] = id_emoji

    tok = ST.Tokenizer(tokens, [], types, pre="gpt2")
    return tok, ids


@unittest.skipIf(HV is None, "head_vocab.py not written yet")
class HeadVocab(unittest.TestCase):
    def setUp(self):
        self.tok, self.ids = build_fixture()

    def subset_for(self, policy="P1G", keep="", drop=""):
        return HV.subset_ids(self.tok, policy, keep, drop)

    def test_bytes_specials_fragments_survive_all_policies(self):
        for policy in ("P1", "P2", "P1M", "P1G"):
            sel = self.subset_for(policy)
            self.assertEqual(sel, sorted(set(sel)))
            for i in self.ids["byte_ids"]:
                self.assertIn(i, sel)
            for i in self.ids["special_ids"]:
                self.assertIn(i, sel)
            self.assertIn(self.ids["frag_id"], sel)

    def test_ascii_and_policy_tokens_kept_cjk_cyrillic_emoji_dropped(self):
        sel = self.subset_for("P1G")
        self.assertIn(self.ids["ascii_word"], sel)
        self.assertIn(self.ids["math"], sel)
        self.assertIn(self.ids["greek"], sel)
        self.assertIn(self.ids["box"], sel)
        self.assertNotIn(self.ids["cjk"], sel)
        self.assertNotIn(self.ids["cyrillic"], sel)
        self.assertNotIn(self.ids["emoji"], sel)
        # Latin-1 'é' is absent under P1, but kept under P2
        self.assertNotIn(self.ids["latin1"], self.subset_for("P1"))
        self.assertIn(self.ids["latin1"], self.subset_for("P2"))
        # math token absent under P1, kept under P1M
        self.assertNotIn(self.ids["math"], self.subset_for("P1"))
        self.assertIn(self.ids["math"], self.subset_for("P1M"))

    def test_keep_chars_adds_cjk_token_back(self):
        self.assertNotIn(self.ids["cjk"], self.subset_for("P1G"))
        sel = self.subset_for("P1G", keep="漢")
        self.assertIn(self.ids["cjk"], sel)

    def test_output_file_format(self):
        import io
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "sub.bin"
            ids = self.subset_for("P1G")
            with open(out, "wb") as fh:
                import array
                fh.write(array.array("i", ids).tobytes())
            read = list(array.array("i", out.read_bytes()))
            self.assertEqual(read, ids)

    def test_verify_valid_bin_returns_zero(self):
        import io
        import contextlib
        import array
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "valid.bin"
            ids = self.subset_for("P1G")
            out.write_bytes(array.array("i", ids).tobytes())
            with contextlib.redirect_stdout(io.StringIO()):
                rc = HV.main(["--gguf", "/unused", "--policy", "P1G", "--verify", str(out)],
                             tokenizer=self.tok)
            self.assertEqual(rc, 0)

    def test_check_draft_vocab_counts(self):
        import io
        import contextlib
        import array
        with tempfile.TemporaryDirectory() as d:
            draft = Path(d) / "draft.bin"
            ids = array.array("i", [0, 5, self.ids["cjk"], self.ids["emoji"]])
            draft.write_bytes(ids.tobytes())
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = HV.main(["--gguf", "/unused", "--policy", "P1G",
                              "--check-draft-vocab", str(draft)], tokenizer=self.tok)
            self.assertEqual(rc, 0)
            self.assertIn("2/4", buf.getvalue())

    def test_drop_chars_ascii_refused(self):
        import io
        import contextlib
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "x.bin"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = HV.main(["--gguf", "/unused", "--drop-chars", "a", "--out", str(out)],
                             tokenizer=self.tok)
            self.assertNotEqual(rc, 0)

    def test_non_byte_bpe_refused(self):
        self.assertIsNotNone(HV.refusal_reason({"tokenizer.ggml.model": "llama"}))
        self.assertIsNotNone(HV.refusal_reason({"tokenizer.ggml.model": "spm"}))
        self.assertIsNone(HV.refusal_reason({"tokenizer.ggml.model": "gpt2"}))
        self.assertIsNone(HV.refusal_reason({"tokenizer.ggml.model": "bpe"}))

    def _write_bin(self, path, ids):
        import array
        path.write_bytes(array.array("i", ids).tobytes())

    def test_verify_fails_when_byte_fallback_deleted(self):
        import io
        import contextlib
        ids = self.subset_for("P1G")
        victim = ids[10]
        ids = ids[:10] + ids[11:]
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "bad.bin"
            self._write_bin(out, ids)
            with contextlib.redirect_stdout(io.StringIO()):
                rc = HV.main(["--gguf", "/unused", "--policy", "P1G", "--verify", str(out)],
                             tokenizer=self.tok)
            self.assertNotEqual(rc, 0)

    def test_verify_fails_when_special_deleted(self):
        import io
        import contextlib
        ids = self.subset_for("P1G")
        victim = self.ids["special_ids"][0]
        ids = ids[:ids.index(victim)] + ids[ids.index(victim) + 1:]
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "bad.bin"
            self._write_bin(out, ids)
            with contextlib.redirect_stdout(io.StringIO()):
                rc = HV.main(["--gguf", "/unused", "--policy", "P1G", "--verify", str(out)],
                             tokenizer=self.tok)
            self.assertNotEqual(rc, 0)

    def test_verify_fails_unsorted_dup_oob(self):
        import io
        import contextlib
        ids = self.subset_for("P1G")
        duped = ids[:10] + [ids[5]] + ids[10:]
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "dup.bin"
            self._write_bin(out, duped)
            with contextlib.redirect_stdout(io.StringIO()):
                rc = HV.main(["--gguf", "/unused", "--policy", "P1G", "--verify", str(out)],
                             tokenizer=self.tok)
            self.assertNotEqual(rc, 0)
            out2 = Path(d) / "unsorted.bin"
            self._write_bin(out2, sorted(ids, reverse=True))
            with contextlib.redirect_stdout(io.StringIO()):
                rc = HV.main(["--gguf", "/unused", "--policy", "P1G", "--verify", str(out2)],
                             tokenizer=self.tok)
            self.assertNotEqual(rc, 0)
            out3 = Path(d) / "oob.bin"
            ids2 = list(ids)
            ids2[0] = 2 ** 20
            self._write_bin(out3, ids2)
            with contextlib.redirect_stdout(io.StringIO()):
                rc = HV.main(["--gguf", "/unused", "--policy", "P1G", "--verify", str(out3)],
                             tokenizer=self.tok)
            self.assertNotEqual(rc, 0)

    def test_verify_fails_across_policies(self):
        import io
        import contextlib
        import array
        ids = self.subset_for("P1")
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "p1.bin"
            out.write_bytes(array.array("i", ids).tobytes())
            with contextlib.redirect_stdout(io.StringIO()):
                rc = HV.main(["--gguf", "/unused", "--policy", "P1G", "--verify", str(out)],
                             tokenizer=self.tok)
            self.assertNotEqual(rc, 0)


if __name__ == "__main__":
    unittest.main()
