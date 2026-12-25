#!/usr/bin/env python3
"""Negative-control selftest suite for tools/render_results_notebook.py.

Verifies that:
  1. The live repository notebook passes --check (schema, SHA-256, cites, sanitization, determinism).
  2. Every fail-closed validator rule catches planted bad inputs (negative controls):
     - missing / malformed / mismatched receipt_sha256
     - missing source_path / path traversal
     - unverified published competitor citation (http://, placeholder, missing URL)
     - missing competitor source_receipt_sha256 / hash mismatch
     - missing comparability tag
     - private filesystem path leak (/home/..., /Users/...)
     - private LAN / tailnet IP leak (192.168.x.x, 10.x.x.x, 100.64.x.x)
     - private taskq ID leak (id:abcdef, t_12345678)
     - local hostname leak (box.local / host.ts.net)
     - secret token leak (ghp_...)
     - leaked path inside rendered docs/RESULTS_NOTEBOOK.md
     - stale docs/RESULTS_NOTEBOOK.md detected by --check
  3. --ingest-abba and --ingest-baseline work cleanly and survive --ingest-results re-runs.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import shutil
import tempfile
import unittest
from unittest import mock

import yaml

from tools import render_results_notebook as rrn

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class ResultsNotebookTest(unittest.TestCase):
    def _make_sandbox(self) -> pathlib.Path:
        tmp = pathlib.Path(tempfile.mkdtemp(prefix="uh_nb_test_"))
        self.addCleanup(shutil.rmtree, tmp, True)
        (tmp / "bench" / "notebook").mkdir(parents=True)
        (tmp / "bench" / "results").mkdir(parents=True)
        (tmp / "docs").mkdir(parents=True)

        # Copy schemas from repo
        shutil.copy2(REPO_ROOT / rrn.SCHEMA_REL, tmp / rrn.SCHEMA_REL)
        shutil.copy2(REPO_ROOT / rrn.COMPETITORS_SCHEMA_REL, tmp / rrn.COMPETITORS_SCHEMA_REL)

        # Create minimal valid receipt
        receipt = tmp / "bench" / "results" / "sample.json"
        payload = json.dumps({"ok": True, "pp": 1000.0, "tg": 50.0}, sort_keys=True)
        receipt.write_text(payload, encoding="utf-8")
        rsha = _sha256_bytes(payload.encode("utf-8"))

        entry = {
            "entry_id": "sample:arm:short",
            "source_kind": "abba_bench_receipt",
            "source_path": "bench/results/sample.json",
            "receipt_sha256": rsha,
            "parity_class": "Class 1",
            "parity_sha": "deadbeef1234",
            "parity_note": "Single SHA across rounds.",
            "parity_status": "bit_exact",
            "date_utc": "2026-12-25",
            "release_tag": "v0.6.0",
            "commit": "abcdef1",
            "engine": "strata",
            "arm": "cand",
            "model": "Qwen3.8-Flash-Next",
            "quant": "UD-Q4_K_XL",
            "kv_cache": "int8",
            "ctx_cap": 262144,
            "ctx_bin": "~3.2k",
            "prompt_tokens": 3200,
            "workload": "short_mixed",
            "hardware": "AMD Ryzen AI Max+ 395 / gfx1151, 128 GiB UMA, ROCm 7.14.1",
            "flags": ["--kv int8"],
            "metrics": {
                "n_rounds": 2,
                "infra_errors": 0,
                "pp_tps_median": 1000.0,
                "pp_tps_iqr": 10.0,
                "pp_tps_min": 995.0,
                "pp_tps_max": 1005.0,
                "pp_tps_rounds": [995.0, 1005.0],
                "tg_tps_median": 50.0,
                "tg_tps_iqr": 1.0,
                "tg_tps_min": 49.5,
                "tg_tps_max": 50.5,
                "tg_tps_rounds": [49.5, 50.5],
            },
            "verdict": "pass",
            "notes": "Clean synthetic control entry.",
        }
        (tmp / rrn.ENTRIES_REL).write_text(json.dumps(entry, sort_keys=True) + "\n", encoding="utf-8")

        comps = {
            "schema_version": 1,
            "updated_utc": "2026-12-25",
            "entries": [
                {
                    "id": "comp-ok",
                    "engine": "talus-public",
                    "version_or_commit": "v0.1.9",
                    "repo_url": "https://github.com/nsbradley88/talus-public",
                    "source_kind": "published_url",
                    "source_url": "https://github.com/nsbradley88/talus-public/releases/tag/v0.1.9",
                    "source_date": "2026-12-06",
                    "hardware": "gfx1151, 128 GiB UMA",
                    "model": "Qwen3.8-Flash-Next",
                    "quant": "UD-Q4_K_XL",
                    "ctx_cap": 262144,
                    "ctx_bin": "~3.2k",
                    "kv_cache": "int8",
                    "flags": "HIP --kv int8",
                    "pp_tps": 900.0,
                    "tg_tps": 48.0,
                    "status": "ok",
                    "comparability": "apples_to_apples",
                    "comparability_note": "Matched hardware and KV precision.",
                }
            ],
        }
        (tmp / rrn.COMPETITORS_REL).write_text(yaml.safe_dump(comps, sort_keys=False), encoding="utf-8")
        return tmp

    def _mutate_entry(self, root: pathlib.Path, fn) -> None:
        p = root / rrn.ENTRIES_REL
        entries = rrn.load_entries(p)
        fn(entries[0])
        p.write_text("\n".join(json.dumps(e, sort_keys=True) for e in entries) + "\n", encoding="utf-8")

    def _mutate_comp(self, root: pathlib.Path, fn) -> None:
        p = root / rrn.COMPETITORS_REL
        data = yaml.safe_load(p.read_text(encoding="utf-8"))
        fn(data["entries"][0])
        p.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")

    def test_live_repo_check_passes_and_is_deterministic(self) -> None:
        errs = rrn.validate_notebook(REPO_ROOT, check_rendered_doc=True)
        self.assertEqual(errs, [], f"Live notebook validation errors: {errs}")
        r1 = rrn.render_notebook(REPO_ROOT)
        r2 = rrn.render_notebook(REPO_ROOT)
        self.assertEqual(r1, r2)
        self.assertEqual((REPO_ROOT / rrn.OUTPUT_REL).read_text(encoding="utf-8"), r1)

    def test_positive_control_sandbox(self) -> None:
        sb = self._make_sandbox()
        self.assertEqual(rrn.validate_notebook(sb), [])
        rc = rrn.main(["--root", str(sb), "--render", "--check"])
        self.assertEqual(rc, 0)

    def test_negctl_bad_receipt_sha(self) -> None:
        sb = self._make_sandbox()
        self._mutate_entry(sb, lambda e: e.__setitem__("receipt_sha256", "0" * 64))
        errs = rrn.validate_notebook(sb)
        self.assertTrue(any("RECEIPT SHA MISMATCH" in x for x in errs), errs)

    def test_negctl_missing_receipt_sha(self) -> None:
        sb = self._make_sandbox()
        self._mutate_entry(sb, lambda e: e.pop("receipt_sha256"))
        errs = rrn.validate_notebook(sb)
        self.assertTrue(any("RECEIPT SHA FAIL" in x or "SCHEMA FAIL" in x for x in errs), errs)

    def test_negctl_missing_source_file(self) -> None:
        sb = self._make_sandbox()
        self._mutate_entry(sb, lambda e: e.__setitem__("source_path", "bench/results/nope.json"))
        errs = rrn.validate_notebook(sb)
        self.assertTrue(any("RECEIPT MISSING" in x for x in errs), errs)

    def test_negctl_path_traversal(self) -> None:
        sb = self._make_sandbox()
        self._mutate_entry(sb, lambda e: e.__setitem__("source_path", "../etc/passwd"))
        errs = rrn.validate_notebook(sb)
        self.assertTrue(any("SOURCE PATH FAIL" in x for x in errs), errs)

    def test_negctl_spread_missing_iqr(self) -> None:
        sb = self._make_sandbox()
        self._mutate_entry(sb, lambda e: e["metrics"].pop("tg_tps_iqr"))
        errs = rrn.validate_notebook(sb)
        self.assertTrue(any("SPREAD FAIL" in x for x in errs), errs)

    def test_negctl_unverified_competitor_http(self) -> None:
        sb = self._make_sandbox()
        self._mutate_comp(sb, lambda c: c.__setitem__("source_url", "http://example.com/bench"))
        errs = rrn.validate_notebook(sb)
        self.assertTrue(any("UNVERIFIED CITE" in x for x in errs), errs)

    def test_negctl_competitor_missing_sha(self) -> None:
        sb = self._make_sandbox()
        self._mutate_comp(
            sb,
            lambda c: c.update(
                {"source_kind": "local_shootout_receipt", "source_url": "bench/results/sample.json"}
            ),
        )
        errs = rrn.validate_notebook(sb)
        self.assertTrue(any("COMPETITOR SHA FAIL" in x for x in errs), errs)

    def test_negctl_competitor_missing_comparability(self) -> None:
        sb = self._make_sandbox()
        self._mutate_comp(sb, lambda c: c.pop("comparability"))
        errs = rrn.validate_notebook(sb)
        self.assertTrue(any("SCHEMA FAIL" in x for x in errs), errs)

    def test_negctl_leaks_caught(self) -> None:
        cases = [
            ("private filesystem path", "ran at /home/alice/models/qfn.gguf"),
            ("private filesystem path", r"C:\Users\bob\models\qfn.gguf"),
            ("private LAN/tailnet IP", "server http://192.168.1.42:8080"),
            ("private LAN/tailnet IP", "node 10.20.30.40"),
            ("private LAN/tailnet IP", "tailnet 100.88.12.34"),
            ("private taskq card id", "see id:aa3353 relitigation"),
            ("private taskq card id", "legacy t_6f9418e8"),
            ("local/internal hostname", "measured on strixbox.local"),
            ("local/internal hostname", "ssh halo.ts.net"),
            ("secret token or private key", "token ghp_" + "a" * 24),
            ("SSH user@host string", "copied from alice@buildbox"),
        ]
        for expected_kind, sample in cases:
            with self.subTest(expected_kind=expected_kind, sample=sample):
                sb = self._make_sandbox()
                self._mutate_entry(sb, lambda e, s=sample: e.__setitem__("notes", s))
                errs = rrn.validate_notebook(sb)
                self.assertTrue(
                    any(f"SANITIZE FAIL" in x and expected_kind in x for x in errs),
                    f"Expected {expected_kind} for {sample!r}, got {errs}",
                )

    def test_negctl_leak_in_rendered_doc(self) -> None:
        sb = self._make_sandbox()
        (sb / rrn.OUTPUT_REL).write_text("leaked /home/alice/work/log.txt\n", encoding="utf-8")
        errs = rrn.validate_notebook(sb, check_rendered_doc=True)
        self.assertTrue(any("SANITIZE FAIL" in x and rrn.OUTPUT_REL in x for x in errs), errs)

    def test_negctl_stale_doc_fails_check(self) -> None:
        sb = self._make_sandbox()
        (sb / rrn.OUTPUT_REL).write_text("# stale doc\n", encoding="utf-8")
        rc = rrn.main(["--root", str(sb), "--check"])
        self.assertEqual(rc, 1)

    def test_ingest_abba_and_baseline_preserved_across_results_reingest(self) -> None:
        sb = self._make_sandbox()
        abba = sb / "bench" / "results" / "abba_new.json"
        abba.write_text(
            json.dumps(
                {
                    "timestamp": "2026-12-26T10:00:00-0500",
                    "results": [
                        {
                            "round": 1,
                            "workload": "short_mixed_T1",
                            "arm": "cand",
                            "prompt_n": 3200,
                            "eng_pp_tps": 1000.0,
                            "eng_tg_tps": 52.0,
                            "sha256_out": "aaaaaaaaaaaaaaaa",
                            "engine_timings": {"draft_n": 100, "draft_n_accepted": 80},
                        },
                        {
                            "round": 2,
                            "workload": "short_mixed_T1",
                            "arm": "cand",
                            "prompt_n": 3200,
                            "eng_pp_tps": 1020.0,
                            "eng_tg_tps": 54.0,
                            "sha256_out": "aaaaaaaaaaaaaaaa",
                            "engine_timings": {"draft_n": 100, "draft_n_accepted": 82},
                        },
                    ],
                }
            ),
            encoding="utf-8",
        )
        rollup = sb / "bench" / "results" / "live_rollup.jsonl"
        rollup.write_text(
            json.dumps(
                {
                    "tag": "v0.6.0-soak",
                    "date_utc": "2026-12-27",
                    "model": "Qwen3.8-Flash-Next",
                    "quant": "UD-Q4_K_XL",
                    "ctx_bin": "~16k",
                    "pp_tps_median": 1350.0,
                    "tg_tps_median": 48.5,
                    "ci95_low": 47.9,
                    "ci95_high": 49.1,
                    "n_samples": 120,
                    "notes": "See id:aa3353 on /home/alice/host",
                }
            )
            + "\n",
            encoding="utf-8",
        )
        self.assertEqual(
            rrn.main(
                [
                    "--root",
                    str(sb),
                    "--ingest-abba",
                    "bench/results/abba_new.json",
                    "--release-tag",
                    "v0.6.0",
                    "--commit",
                    "1234567",
                ]
            ),
            0,
        )
        self.assertEqual(
            rrn.main(["--root", str(sb), "--ingest-baseline", "bench/results/live_rollup.jsonl"]),
            0,
        )
        self.assertEqual(rrn.main(["--root", str(sb), "--ingest-results"]), 0)
        # Re-ingesting bench/results must preserve abba_bench_receipt + strata_live_baseline_rollup
        entries = rrn.load_entries(sb / rrn.ENTRIES_REL)
        kinds = {e["source_kind"] for e in entries}
        self.assertIn("abba_bench_receipt", kinds)
        self.assertIn("strata_live_baseline_rollup", kinds)
        self.assertEqual(rrn.main(["--root", str(sb), "--render", "--check"]), 0)

    def test_normalize_hardware_and_live_a100_kld_entries(self) -> None:
        self.assertEqual(
            rrn.normalize_hardware(["Colab A100-SXM4-40GB (CUDA 12.8)", "Colab A100-SXM4-80GB (CUDA 12.8)"]),
            "Colab A100-SXM4-40GB (CUDA 12.8); Colab A100-SXM4-80GB (CUDA 12.8)",
        )
        self.assertEqual(
            rrn.normalize_hardware([{"apu": "NVIDIA A100", "memory": "80 GiB"}]),
            "NVIDIA A100, 80 GiB",
        )
        entries = rrn.load_entries(REPO_ROOT / rrn.ENTRIES_REL)
        kld_qfn = [e for e in entries if e["source_path"] == "bench/results/qfn-true-bf16-kld-ladder-2026-12-18.json"]
        self.assertEqual(len(kld_qfn), 6)
        for e in kld_qfn:
            self.assertIn("A100", e["hardware"])
            self.assertNotIn("gfx1151", e["hardware"])

    def test_normalize_commit_6char_and_live_confirm_entries(self) -> None:
        self.assertEqual(rrn.normalize_commit("189c73"), "189c73")
        self.assertEqual(rrn.normalize_commit("branch @ 189c73"), "189c73")
        self.assertEqual(rrn.normalize_commit("short 12345"), "unknown")
        entries = rrn.load_entries(REPO_ROOT / rrn.ENTRIES_REL)
        confirm = [e for e in entries if e["source_path"] == "bench/results/confirm_q8_inline_cap_u4_rounds4.json"]
        self.assertEqual(len(confirm), 6)
        for e in confirm:
            self.assertEqual(e["commit"], "189c73")

    def test_live_halo_opt4_g2_qwen4_engines_and_notes(self) -> None:
        entries = rrn.load_entries(REPO_ROOT / rrn.ENTRIES_REL)
        g2 = [e for e in entries if e["source_path"] == "bench/results/halo-opt4-g2-qwen4-2026-12-18.json"]
        self.assertEqual(len(g2), 9)
        stq = [e for e in g2 if e["arm"] == "stq-trellis"]
        ggml = [e for e in g2 if e["arm"] != "stq-trellis"]
        self.assertEqual(len(stq), 4)
        self.assertEqual(len(ggml), 5)
        for e in stq:
            self.assertEqual(e["engine"], "basalt-bench")
            self.assertIn("Total ", e["notes"])
            self.assertNotIn("None", e["notes"])
        for e in ggml:
            self.assertEqual(e["engine"], "llama-perplexity")
            self.assertNotIn("None", e["notes"])

    def test_negctl_missing_jsonschema_fails_closed(self) -> None:
        sb = self._make_sandbox()
        with mock.patch.object(rrn, "jsonschema", None):
            errs = rrn.validate_notebook(sb)
        self.assertTrue(any("SETUP FAIL" in x and "jsonschema" in x for x in errs), errs)

    def test_negctl_roofline_omitted_path_or_sha_fails_closed(self) -> None:
        def _write_roofline(root: pathlib.Path, ref_override: dict) -> None:
            src_fp = root / "bench" / "results" / "sample.json"
            sha = _sha256_bytes(src_fp.read_bytes())
            ref = {
                "model": "Qwen3.8-Flash-Next",
                "quant": "UD-Q4_K_XL",
                "ceiling_256gbs_low_tg": 70.0,
                "ceiling_256gbs_high_tg": 83.0,
                "source_path": "bench/results/sample.json",
                "source_receipt_sha256": sha,
                "cross_check_path": "bench/results/sample.json",
                "cross_check_sha256": sha,
            }
            ref.update(ref_override)
            (root / rrn.ROOFLINE_REL).write_text(
                yaml.safe_dump({"schema_version": 1, "references": [ref]}, sort_keys=False),
                encoding="utf-8",
            )

        cases = [
            ("missing source_receipt_sha256", {"source_receipt_sha256": None}, "ROOFLINE SHA FAIL"),
            ("missing source_path", {"source_path": None}, "ROOFLINE PATH FAIL"),
            ("cross_check_path without sha", {"cross_check_sha256": None}, "ROOFLINE SHA FAIL"),
            ("cross_check_sha without path", {"cross_check_path": None}, "ROOFLINE PATH FAIL"),
            ("mismatched source sha", {"source_receipt_sha256": "0" * 64}, "ROOFLINE SHA MISMATCH"),
            ("traversal source path", {"source_path": "../secret.txt"}, "ROOFLINE PATH FAIL"),
        ]
        for label, override, expected in cases:
            with self.subTest(label=label):
                sb = self._make_sandbox()
                _write_roofline(sb, override)
                errs = rrn.validate_notebook(sb)
                self.assertTrue(any(expected in x for x in errs), f"{label}: got {errs}")

    def test_parse_u4_abba_metadata_and_error_rows(self) -> None:
        receipt = {
            "timestamp": "2026-12-26T12:00:00Z",
            "hardware": "Custom GPU Test Rig",
            "engine": "strata-q4",
            "flags": ["--kv fp8", "--spec 2"],
            "results": [
                {
                    "round": 1,
                    "workload": "short_mixed_T1",
                    "arm": "cand",
                    "prompt_n": 3200,
                    "eng_pp_tps": 1000.0,
                    "eng_tg_tps": 50.0,
                    "sha256_out": "bbbbbbbbbbbbbbbb",
                    "engine_timings": {"draft_n": 100, "draft_n_accepted": 80},
                },
                {
                    "round": 2,
                    "workload": "short_mixed_T1",
                    "arm": "cand",
                    "prompt_n": 3200,
                    "ok": False,
                    "eng_pp_tps": 99999.0,
                    "eng_tg_tps": 99999.0,
                    "sha256_out": "cccccccccccccccc",
                    "engine_timings": {"draft_n": 100, "draft_n_accepted": 0},
                },
                {
                    "round": 3,
                    "workload": "short_mixed_T1",
                    "arm": "cand",
                    "prompt_n": 3200,
                    "error": "OOM timeout",
                    "eng_pp_tps": 0.0,
                    "eng_tg_tps": 0.0,
                },
                {
                    "round": 4,
                    "workload": "short_mixed_T1",
                    "arm": "cand",
                    "prompt_n": 3200,
                    "eng_pp_tps": 1020.0,
                    "eng_tg_tps": 54.0,
                    "sha256_out": "bbbbbbbbbbbbbbbb",
                    "engine_timings": {"draft_n": 100, "draft_n_accepted": 82},
                },
            ],
        }
        parsed = rrn.parse_u4_abba_receipt(
            receipt,
            "bench/results/test.json",
            "a" * 64,
            release_tag="v0.6.0",
            commit="123456",
        )
        self.assertEqual(len(parsed), 1)
        e = parsed[0]
        self.assertEqual(e["hardware"], "Custom GPU Test Rig")
        self.assertEqual(e["engine"], "strata-q4")
        self.assertEqual(e["flags"], ["--kv fp8", "--spec 2"])
        self.assertEqual(e["commit"], "123456")
        self.assertEqual(e["parity_status"], "bit_exact")
        self.assertEqual(e["parity_sha"], "bbbbbbbbbbbbbbbb")
        m = e["metrics"]
        self.assertEqual(m["n_rounds"], 2)
        self.assertEqual(m["infra_errors"], 2)
        self.assertEqual(m["pp_tps_median"], 1010.0)
        self.assertEqual(m["tg_tps_median"], 52.0)
        self.assertEqual(m["mtp_accept_pct"], 81.0)
        self.assertIn("infra_errors=2", e["notes"])

    def test_release_tag_semver_sort_in_sections_1_and_2_1(self) -> None:
        tags = ["v0.5.1", "v0.4.10", "v0.5.1-rc.1", "v0.4.9", "v0.5.1-rc.2", "v0.5.0"]
        self.assertEqual(
            sorted(tags, key=rrn.release_tag_sort_key),
            ["v0.4.9", "v0.4.10", "v0.5.0", "v0.5.1-rc.1", "v0.5.1-rc.2", "v0.5.1"],
        )
        sb = self._make_sandbox()
        src_sha = _sha256_bytes((sb / "bench" / "results" / "sample.json").read_bytes())
        base_entry = rrn.load_entries(sb / rrn.ENTRIES_REL)[0]
        rows = []
        for idx, (tag, tg) in enumerate([("v0.5.1", 55.0), ("v0.5.1-rc.1", 51.0), ("v0.4.10", 45.0), ("v0.4.9", 44.0)]):
            row = json.loads(json.dumps(base_entry))
            row["entry_id"] = f"sample:arm:{tag}:{idx}"
            row["receipt_sha256"] = src_sha
            row["date_utc"] = "2026-12-25"
            row["release_tag"] = tag
            row["metrics"]["tg_tps_median"] = tg
            row["metrics"]["tg_tps_rounds"] = [tg, tg]
            row["metrics"]["tg_tps_min"] = tg
            row["metrics"]["tg_tps_max"] = tg
            row["metrics"]["tg_tps_iqr"] = 0.0
            rows.append(row)
        rrn.save_entries(sb / rrn.ENTRIES_REL, rows)
        md = rrn.render_notebook(sb)
        # Section 1 should pick v0.5.1 as Latest and v0.5.1-rc.1 as Prior
        self.assertIn("`1,000.0 / 55.0` (v0.5.1) | `1,000.0 / 51.0` (v0.5.1-rc.1)", md)
        # Section 2.1 should list v0.4.9 before v0.4.10 and v0.5.1-rc.1 before v0.5.1
        pos_49 = md.index("`v0.4.9` / `cand`")
        pos_410 = md.index("`v0.4.10` / `cand`")
        pos_rc1 = md.index("`v0.5.1-rc.1` / `cand`")
        pos_51 = md.index("`v0.5.1` / `cand`")
        self.assertLess(pos_49, pos_410)
        self.assertLess(pos_410, pos_rc1)
        self.assertLess(pos_rc1, pos_51)


if __name__ == "__main__":
    unittest.main()
