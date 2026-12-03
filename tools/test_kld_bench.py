"""Tests for tools/kld_bench.py: the STPK v1 container, the sparse-KLD math, and the two arms' record shapes.

The container is checked against the engine's own reader too - tests compile src/poly/sparse_logits.hpp's
SparseReader against a trace this Python wrote, so a drift between the two implementations fails here rather than
inside a two-night benchmark.  No GPU, no model, no network.

    python -m unittest tools.test_kld_bench
"""
from __future__ import annotations

import math
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import kld_bench as K  # noqa: E402

CPP = next((c for c in (os.environ.get("CXX"), shutil.which("c++"), shutil.which("g++"), shutil.which("clang++"))
            if c), None)


def rec(pos: int, pairs, target: int = -1, top_k: int = 4, n_vocab: int = 1000) -> K.StpkRecord:
    return K.record_from_probs(pos, pos * 7, target, pairs, n_vocab, top_k)


class Container(unittest.TestCase):
    def test_round_trip_is_bit_exact(self):
        recs = [rec(0, [(5, 0.5), (9, 0.3), (2, 0.1)], target=5),
                rec(1, [(7, 0.9), (1, 0.05)], target=7),
                rec(2, [(3, 0.25), (4, 0.25), (5, 0.25)], target=-1)]
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "a.stpk"
            K.write_stpk(p, recs, n_vocab=1000, top_k=4, eval_start_pos=4096)
            hdr, stream = K.iter_stpk(p)
            back = list(stream)
            stream.close()   # type: ignore[attr-defined]
        self.assertEqual((hdr.top_k, hdr.n_vocab, hdr.n_records, hdr.eval_start_pos), (4, 1000, 3, 4096))
        self.assertEqual(hdr.record_bytes, 24 + 8 * 4)
        self.assertEqual([r.pos for r in back], [0, 1, 2])
        self.assertEqual([r.target_token_id for r in back], [5, 7, -1])
        self.assertTrue(np.array_equal(back[0].topk_ids, np.array([5, 9, 2, -1])))
        self.assertTrue(np.isneginf(back[0].topk_logps[3]), "the unused slots stay -inf, as the header writes them")
        self.assertAlmostEqual(back[1].tail_mass, 0.05, places=6)
        self.assertAlmostEqual(back[2].target_logp, -math.inf)

    def test_a_truncated_or_relabelled_file_is_refused(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "a.stpk"
            K.write_stpk(p, [rec(0, [(1, 0.5), (2, 0.4)], target=1)], n_vocab=1000, top_k=4)
            raw = p.read_bytes()
            for name, mutate in (
                ("magic", lambda b: b"XXXX" + b[4:]),
                ("record_bytes", lambda b: b[:28] + (7).to_bytes(4, "little") + b[32:]),
                ("truncated record", lambda b: b[:-3]),
                ("truncated header", lambda b: b[:40]),
            ):
                bad = Path(td) / f"bad-{name}.stpk"
                bad.write_bytes(mutate(raw))
                with self.subTest(name), self.assertRaises(ValueError):
                    h, s = K.iter_stpk(bad)
                    list(s)

    def test_n_records_that_lies_about_the_body_is_refused(self):
        """A writer that counted wrong must not score as a short run: the header and the body have to agree."""
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "a.stpk"
            K.write_stpk(p, [rec(0, [(1, 0.5), (2, 0.4)], target=1)], n_vocab=1000, top_k=4)
            raw = bytearray(p.read_bytes())
            raw[20:24] = (2).to_bytes(4, "little")     # claim one more record than the body holds
            Path(p).write_bytes(bytes(raw))
            with self.assertRaises(ValueError):
                h, s = K.iter_stpk(p)
                list(s)

    @unittest.skipIf(CPP is None, "no C++ compiler")
    def test_the_engines_own_reader_reads_what_this_wrote(self):
        """Cross-language: src/poly/sparse_logits.hpp's SparseReader over a trace written by tools/kld_bench.py."""
        prog = textwrap.dedent("""
            #include "sparse_logits.hpp"
            #include <cstdio>
            int main(int argc, char** argv) {
                strata::poly::SparseReader r;
                r.open(argv[1]);
                if (r.header().top_k != 4 || r.header().n_vocab != 1000 || r.header().n_records != 2) return 1;
                strata::poly::SparseRecord a, b;
                if (!r.read_next(a) || a.pos != 0 || a.target_token_id != 5 || a.topk_ids[0] != 5 || a.topk_ids[3] != -1)
                    return 2;
                if (!r.read_next(b) || b.pos != 1 || b.topk_ids[0] != 7) return 3;
                if (r.read_next(b)) return 4;
                std::printf("%d %.4f\\n", a.topk_ids[1], (double) a.tail_mass);
                return 0;
            }
        """)
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "read.cpp"
            src.write_text(prog, encoding="utf-8")
            exe = Path(td) / "read"
            c = subprocess.run([str(CPP), "-std=c++20", "-I" + str(ROOT / "src" / "poly"), str(src), "-o", str(exe)],
                               capture_output=True, text=True, timeout=300)
            self.assertEqual(c.returncode, 0, c.stderr)
            p = Path(td) / "a.stpk"
            K.write_stpk(p, [rec(0, [(5, 0.5), (9, 0.3), (2, 0.1)], target=5), rec(1, [(7, 0.9)], target=7)],
                         n_vocab=1000, top_k=4)
            got = subprocess.run([str(exe), str(p)], capture_output=True, text=True, timeout=60)
            self.assertEqual(got.returncode, 0, f"stdout={got.stdout} stderr={got.stderr}")
            self.assertEqual(got.stdout.split()[0], "9")
            self.assertAlmostEqual(float(got.stdout.split()[1]), 0.1, places=4)


class Math(unittest.TestCase):
    def test_identical_traces_score_zero(self):
        a = rec(0, [(1, 0.6), (2, 0.3), (3, 0.05)], target=1)
        b = rec(0, [(1, 0.6), (2, 0.3), (3, 0.05)], target=1)
        self.assertEqual(K.sparse_kld_pos(a, b, 1000), 0.0)

    def test_full_support_matches_the_dense_kld(self):
        """With K covering the whole vocabulary there is no tail: the sparse formula must be the dense KLD."""
        rng = np.random.default_rng(7)
        n = 40
        for _ in range(20):
            p = rng.dirichlet(np.ones(n))
            q = rng.dirichlet(np.ones(n) * 0.5)
            r = rec(0, [(i, float(v)) for i, v in enumerate(p)], target=0, top_k=n, n_vocab=n)
            c = rec(0, [(i, float(v)) for i, v in enumerate(q)], target=0, top_k=n, n_vocab=n)
            want = float(np.sum(p * (np.log(p) - np.log(q))))
            got = K.sparse_kld_pos(r, c, n)
            self.assertLess(abs(got - want), 1e-9, f"sparse {got} vs dense {want}")

    def test_kld_is_never_negative_and_a_missing_top_is_not_free(self):
        r = rec(0, [(1, 0.5), (2, 0.4)], target=1)
        c = rec(0, [(3, 0.5), (4, 0.4)], target=1)      # cand has none of ref's tokens and no target either
        self.assertGreater(K.sparse_kld_pos(r, c, 1000), 0.0)
        empty = K.StpkRecord(0, 0, 1, -math.inf, -math.inf, 1.0, np.full(4, -1), np.full(4, -math.inf))
        self.assertEqual(K.sparse_kld_pos(empty, r, 1000), 0.0)          # no reference mass: no divergence
        self.assertEqual(K.sparse_kld_pos(r, empty, 1000), float("inf"))  # the candidate said nothing at all

    def test_probabilities_may_not_sum_over_one(self):
        """An arm that rounds a top probability up must not produce a negative tail mass."""
        r = rec(0, [(1, 0.9999999), (2, 0.9999999)], target=1)
        self.assertEqual(r.tail_mass, 0.0)


class Arms(unittest.TestCase):
    def test_poly_top_lines(self):
        lines = ["strata-poly: loading",
                 "top 41:0.5 7:0.3 9:0.1",
                 "top 3:0.8 41:0.1 2:0.05"]
        recs = K.top_lines_to_records(lines, targets=[41, 3, 8], n_vocab=1000, top_k=3)
        self.assertEqual([r.target_token_id for r in recs], [41, 3])
        self.assertEqual(recs[0].token_id, -1, "the first scored position has no token fed before it")
        self.assertEqual(recs[1].token_id, 41)
        self.assertAlmostEqual(recs[0].target_logp, math.log(0.5), places=9)
        self.assertAlmostEqual(recs[0].tail_mass, 0.1, places=6)
        self.assertEqual(list(recs[0].topk_ids[:3]), [41, 7, 9], "the pairs are kept in probability order")

    def test_a_top_line_with_one_candidate_is_refused(self):
        with self.assertRaises(ValueError):
            K.top_lines_to_records(["top 41:1.0"], targets=[41], n_vocab=1000, top_k=8)

    def test_llama_completion_details(self):
        details = [{"id": 12, "probs": [{"id": 12, "prob": 0.7}, {"id": 5, "prob": 0.2}]},
                   {"id": 5, "probs": [{"id": 5, "prob": 0.4}, {"id": 12, "prob": 0.35}]}]
        recs = K.llama_completion_to_records(details, n_vocab=1000, top_k=2, pos0=4096)
        self.assertEqual([r.pos for r in recs], [4096, 4097])
        self.assertEqual([r.target_token_id for r in recs], [12, 5])
        self.assertAlmostEqual(recs[0].tail_mass, 0.1, places=6)
        with self.assertRaises(ValueError):
            K.llama_completion_to_records([{"id": 1}], n_vocab=1000, top_k=2)


class Score(unittest.TestCase):
    def _write(self, td: Path, name: str, recs, n_vocab=1000, top_k=4):
        p = Path(td) / name
        K.write_stpk(p, recs, n_vocab=n_vocab, top_k=top_k)
        return p

    def test_buckets_top1_and_ppl(self):
        with tempfile.TemporaryDirectory() as td:
            ref = self._write(Path(td), "r.stpk", [
                rec(0, [(1, 0.6), (2, 0.3), (3, 0.05)], target=1),
                rec(5000, [(4, 0.9), (5, 0.05)], target=4)])
            cand = self._write(Path(td), "c.stpk", [
                rec(0, [(1, 0.55), (2, 0.35), (3, 0.05)], target=1),
                rec(5000, [(9, 0.6), (4, 0.2)], target=4)])
            out = K.score_pair(ref, cand, [("0-4K", 0, 4096), ("4-16K", 4096, 16384)])
        self.assertEqual(out["n_records"], 2)
        self.assertGreater(out["buckets"]["overall"]["mean_kld"], 0.0)
        self.assertEqual(out["buckets"]["0-4K"]["count"], 1)
        self.assertEqual(out["buckets"]["4-16K"]["count"], 1)
        self.assertEqual(out["buckets"]["0-4K"]["top1_agree_pct"], 100.0)
        self.assertEqual(out["buckets"]["4-16K"]["top1_agree_pct"], 0.0)
        self.assertGreater(out["buckets"]["overall"]["ppl"], out["buckets"]["overall"]["ref_ppl"])
        md = K.format_score_markdown([("arm", out)], ["0-4K", "4-16K", "overall"])
        self.assertIn("| overall |", md)

    def test_traces_that_do_not_line_up_are_refused(self):
        with tempfile.TemporaryDirectory() as td:
            ref = self._write(Path(td), "r.stpk", [rec(0, [(1, 0.6), (2, 0.3)], target=1)])
            for name, cand in (
                ("different target", [rec(0, [(1, 0.6), (2, 0.3)], target=2)]),
                ("different position", [rec(1, [(1, 0.6), (2, 0.3)], target=1)]),
            ):
                with self.subTest(name):
                    c = self._write(Path(td), f"c-{name}.stpk", cand)
                    with self.assertRaises(ValueError):
                        K.score_pair(ref, c)
            short = self._write(Path(td), "s.stpk", [rec(0, [(1, 0.6), (2, 0.3)], target=1),
                                                     rec(1, [(1, 0.6), (2, 0.3)], target=1)])
            with self.assertRaises(ValueError):
                K.score_pair(ref, short)


class Dense(unittest.TestCase):
    def test_dense_check_sees_what_the_sparse_bound_says_it_should(self):
        rng = np.random.default_rng(11)
        n, rows = 50, 4
        p = rng.dirichlet(np.ones(n), size=rows)
        q = p + rng.normal(0, 0.01, size=(rows, n))
        q = np.abs(q) / np.abs(q).sum(axis=1, keepdims=True)
        with tempfile.TemporaryDirectory() as td:
            rp, cp = Path(td) / "r.full", Path(td) / "c.full"
            np.log(p).astype(np.float32).tofile(rp)
            np.log(q).astype(np.float32).tofile(cp)
            kl = K.dense_kl_rows(rp, cp, n)
        self.assertEqual(len(kl), rows)
        want = np.sum(p * (np.log(p) - np.log(q)), axis=1)
        self.assertLess(abs(kl[0] - float(want[0])), 1e-3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
