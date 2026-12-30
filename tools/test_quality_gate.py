#!/usr/bin/env python3
"""Host-side tests and planted-failure negative controls for the output-quality gate policy.

    python3 -m unittest tools.test_quality_gate -v

Covers:
  (a) cross-engine exact greedy mismatch alone does NOT fail (informational, with
      first divergence index and top-2 logprob margin reported);
  (b) KLD or top-1 degradation vs baseline DOES fail (negctl RED);
  (c) same-engine determinism failure DOES fail (negctl RED);
  plus backward-compatible parsing of the existing 869763 result schema and
  q36_cmp_gate's cross-engine vs same-engine split.
"""
from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import quality_gate as qg  # noqa: E402


def base_results() -> dict:
    return {
        "card": "unbiased-halo:869763",
        "kld": {"mean_kld": 0.019767, "top1_agree_pct": 95.898,
                "per_prompt": {
                    "chat0": {"mean_kld": 0.001731, "top1_agree_pct": 100.0},
                    "long": {"mean_kld": 0.024831, "top1_agree_pct": 92.969},
                }},
        "same_engine_determinism": {"pairs": [
            {"name": "repeat-chat0", "tokens_a": [1, 2, 3], "tokens_b": [1, 2, 3]},
            {"name": "repeat-long", "identical": True},
        ]},
        "greedy_token_parity": {
            "chat0": {"same_prefix": 128, "of": 128, "exact": True, "first_divergence": None},
            "chat1": {"same_prefix": 29, "of": 128, "exact": False,
                      "first_divergence": {"index": 29, "llama": 47853, "strata": 13, "top2_logprob_margin": 0.147}},
            "chat2": {"same_prefix": 21, "of": 128, "exact": False,
                      "first_divergence": {"index": 21, "llama": 2590, "strata": 628}},
            "long": {"same_prefix": 29, "of": 128, "exact": False,
                     "first_divergence": {"index": 29, "llama": 91496, "strata": 19561, "margin": 0.42}},
        },
    }


def baseline_results() -> dict:
    return {"kld": json.loads(json.dumps(base_results()["kld"]))}


class QualityGateCLI(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory(prefix="quality_gate_test_")
        self.tmp = pathlib.Path(self._td.name)

    def tearDown(self):
        self._td.cleanup()

    def write(self, name: str, doc: dict) -> pathlib.Path:
        p = self.tmp / name
        p.write_text(json.dumps(doc), encoding="utf-8")
        return p

    def run_gate(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run([sys.executable, str(TOOLS / "quality_gate.py"), *args],
                              capture_output=True, text=True)

    # (a) exact-greedy mismatch alone must NOT fail; first divergence + margin must be reported.
    def test_a_exact_greedy_mismatch_is_informational_only(self):
        cand = self.write("cand.json", base_results())
        base = self.write("base.json", baseline_results())
        out = self.tmp / "report.json"
        res = self.run_gate(str(cand), "--baseline", str(base), "--out", str(out))
        self.assertEqual(res.returncode, 0, msg=res.stdout + res.stderr)
        self.assertIn("GATE PASS", res.stdout)
        self.assertIn("INFORMATIONAL cross_engine_greedy_parity", res.stdout)
        rep = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(rep["verdict"], "PASS")
        self.assertEqual(rep["red_reasons"], [])
        info = rep["cross_engine_greedy_parity"]
        self.assertTrue(info["informational"])
        self.assertFalse(info["pass_fail_gate"])
        chat1 = next(r for r in info["prompts"] if r["name"] == "chat1")
        self.assertEqual(chat1["first_divergence_index"], 29)
        self.assertAlmostEqual(chat1["top2_logprob_margin"], 0.147)
        self.assertTrue(chat1["near_tie"])
        self.assertEqual(info["near_tie_flips"], 2)

    # (b) KLD and top-1 degradation vs baseline MUST fail (planted negative controls).
    def test_b_kld_degradation_is_red(self):
        doc = base_results()
        doc["kld"]["mean_kld"] = 0.030000
        cand = self.write("cand.json", doc)
        base = self.write("base.json", baseline_results())
        res = self.run_gate(str(cand), "--baseline", str(base))
        self.assertEqual(res.returncode, 1, msg=res.stdout + res.stderr)
        self.assertIn("GATE FAIL", res.stdout)
        self.assertIn("mean_kld degraded", res.stdout)

    def test_b_per_prompt_long_kld_degradation_is_red(self):
        doc = base_results()
        doc["kld"]["per_prompt"]["long"]["mean_kld"] = 0.035000
        cand = self.write("cand.json", doc)
        base = self.write("base.json", baseline_results())
        res = self.run_gate(str(cand), "--baseline", str(base))
        self.assertEqual(res.returncode, 1, msg=res.stdout + res.stderr)
        self.assertIn("quality[long]", res.stdout)

    def test_b_top1_degradation_is_red(self):
        doc = base_results()
        doc["kld"]["top1_agree_pct"] = 90.0
        cand = self.write("cand.json", doc)
        base = self.write("base.json", baseline_results())
        res = self.run_gate(str(cand), "--baseline", str(base))
        self.assertEqual(res.returncode, 1, msg=res.stdout + res.stderr)
        self.assertIn("top1 degraded", res.stdout)

    # (c) same-engine determinism failure MUST fail.
    def test_c_same_engine_determinism_failure_is_red(self):
        doc = base_results()
        doc["same_engine_determinism"]["pairs"][0]["tokens_b"] = [1, 2, 4]
        cand = self.write("cand.json", doc)
        base = self.write("base.json", baseline_results())
        res = self.run_gate(str(cand), "--baseline", str(base))
        self.assertEqual(res.returncode, 1, msg=res.stdout + res.stderr)
        self.assertIn("SAME_ENGINE_DETERMINISM FAIL", res.stdout)
        self.assertIn("determinism:", res.stdout)

    def test_missing_determinism_evidence_fails_closed(self):
        doc = base_results()
        del doc["same_engine_determinism"]
        cand = self.write("cand.json", doc)
        base = self.write("base.json", baseline_results())
        res = self.run_gate(str(cand), "--baseline", str(base))
        self.assertEqual(res.returncode, 1, msg=res.stdout + res.stderr)
        self.assertIn("missing same-engine determinism evidence", res.stdout)

    def test_backward_compatible_869763_schema_parses(self):
        doc = base_results()
        cand = self.write("old.json", doc)
        base = self.write("base.json", baseline_results())
        rep = qg.evaluate(doc, json.loads(base.read_text(encoding="utf-8")))
        self.assertEqual(rep["verdict"], "PASS", msg=rep["red_reasons"])
        self.assertEqual(rep["cross_engine_greedy_parity"]["total_prompts"], 4)
        # CLI also accepts the old schema without baseline embedding.
        res = self.run_gate(str(cand), "--baseline", str(base))
        self.assertEqual(res.returncode, 0, msg=res.stdout + res.stderr)


class Q36CmpGatePolicy(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory(prefix="q36_cmp_test_")
        self.tmp = pathlib.Path(self._td.name)
        self.script = ROOT / "tools" / "qwen35" / "q36_cmp_gate.py"

    def tearDown(self):
        self._td.cleanup()

    def write(self, name: str, doc: dict) -> pathlib.Path:
        p = self.tmp / name
        p.write_text(json.dumps(doc), encoding="utf-8")
        return p

    def run_cmp(self, a: pathlib.Path, b: pathlib.Path, *flags: str):
        return subprocess.run([sys.executable, str(self.script), str(a), str(b), *flags],
                              capture_output=True, text=True)

    def test_cross_engine_mismatch_is_informational(self):
        a = self.write("a.json", {"tokens": [[1, 2, 3]], "top2_margins": [[1.0, 0.147, 2.0]]})
        b = self.write("b.json", {"tokens": [[1, 9, 3]], "engine": {"exe": "llama-server", "args": "--x"}})
        res = self.run_cmp(a, b)
        self.assertEqual(res.returncode, 0, msg=res.stdout + res.stderr)
        self.assertIn("INFORMATIONAL", res.stdout)
        self.assertIn("DIVERGES at 1", res.stdout)
        self.assertIn("margin=0.147000", res.stdout)
        self.assertIn("NEAR_TIE", res.stdout)

    def test_same_engine_auto_identity_mismatch_fails(self):
        eng = {"exe": "/bin/strata-q4", "args": "--pack p --native n"}
        a = self.write("a.json", {"tokens": [[1, 2, 3]], "engine": eng})
        b = self.write("b.json", {"tokens": [[1, 9, 3]], "engine": eng})
        res = self.run_cmp(a, b)
        self.assertEqual(res.returncode, 1, msg=res.stdout + res.stderr)
        self.assertIn("same-engine determinism", res.stdout)

    def test_same_engine_explicit_flag_mismatch_fails(self):
        a = self.write("a.json", {"tokens": [[1, 2, 3]]})
        b = self.write("b.json", {"tokens": [[1, 9, 3]]})
        res = self.run_cmp(a, b, "--mode", "same-engine")
        self.assertEqual(res.returncode, 1, msg=res.stdout + res.stderr)
        res_ok = self.run_cmp(a, a, "--mode", "same-engine")
        self.assertEqual(res_ok.returncode, 0, msg=res_ok.stdout + res_ok.stderr)

    def test_different_engine_identity_is_informational(self):
        a = self.write("a.json", {"tokens": [[1, 2, 3]], "engine": {"exe": "strata-q4", "args": "--a"}})
        b = self.write("b.json", {"tokens": [[1, 9, 3]], "engine": {"exe": "llama-server", "args": "--b"}})
        res = self.run_cmp(a, b)
        self.assertEqual(res.returncode, 0, msg=res.stdout + res.stderr)

    def test_batch_gate_golden_selftest(self):
        res = subprocess.run([sys.executable, str(ROOT / "tools" / "qwen35" / "q36_batch_gate.py"),
                              "--selftest"], capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, msg=res.stdout + res.stderr)
        self.assertIn("SELFTEST PASS", res.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
