#!/usr/bin/env python3
"""Host-only tests for tools/exl3_wave32_node2_prereg.py resource parsers and wrapper plan (card 54aa90).

Runs on node3 with no ROCm/GPU: uses realistic synthetic AMDGPU assembly/metadata samples, fatbin_triage JSON
receipts and dry-run wrapper checks. Also run `python3 -m unittest discover -s tools/amd_audit -p test_fatbin_triage.py`
to prove the shared fatbin_triage parser itself on its host tests.
"""
from __future__ import annotations

import importlib.util
import json
import pathlib
import subprocess
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
spec = importlib.util.spec_from_file_location("exl3_w32_prereg", HERE / "exl3_wave32_node2_prereg.py")
P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)


METADATA_S = """\
.amdgpu_metadata
  - .args:
      - .size: 16
    .name: _Z21wave32_gemv_kernelILi3ELi4EEvN6strata7kernels8exl3_w32N11Wave32ArgsE
    .vgpr_count: 56
    .sgpr_count: 30
    .vgpr_spill_count: 0
    .sgpr_spill_count: 0
    .private_segment_fixed_size: 0
    .group_segment_fixed_size: 5120
    .uses_dynamic_stack: false
    .workgroup_processor_mode: 1
  - .args:
    .name: _Z27wave32_reconstruct_inner_kernelILi8ELi2EEvN6strata7kernels8exl3_w32N21Wave32ReconstructArgsE
    .vgpr_count: 48
    .sgpr_count: 24
    .vgpr_spill_count: 0
    .sgpr_spill_count: 0
    .private_segment_fixed_size: 0
    .group_segment_fixed_size: 0
    .uses_dynamic_stack: false
    .workgroup_processor_mode: 1
.end_amdgpu_metadata
"""

COMMENT_S = """\
_ZN6strata7kernels8exl3_w3218wave32_gemv_kernelILi4ELi2EEEvNS0_10Wave32ArgsE:
; Num VGPRs: 40
; Num SGPRs: 24
; ScratchSize: 0
; MemoryBound: 1
; workgroup_processor_mode: 1
; uses_dynamic_stack: false
v_mov_b32_e32 v0, 0
.size _ZN6strata7kernels8exl3_w3218wave32_gemv_kernelILi4ELi2EEEvNS0_10Wave32ArgsE, .-_
"""

RPASS_DIAG = """\
foo.cu:12:1: remark: Function _Z21wave32_gemv_kernelILi4ELi2EEvN6strata7kernels8exl3_w32N11Wave32ArgsE uses 64 VGPRs, 32 SGPRs, 0 VGPR spills, 0 SGPR spills, ScratchSize 0, workgroup_processor_mode=1, uses_dynamic_stack=false [-Rpass-analysis=kernel-resource-usage]
"""

DIRTY_S = METADATA_S.replace(".vgpr_spill_count: 0", ".vgpr_spill_count: 2", 1)
DIRTY_SGPR = METADATA_S.replace(".sgpr_spill_count: 0", ".sgpr_spill_count: 1", 1)
DIRTY_SCRATCH = METADATA_S.replace(".private_segment_fixed_size: 0", ".private_segment_fixed_size: 64", 1)
DIRTY_VGPR = METADATA_S.replace(".vgpr_count: 56", ".vgpr_count: 72", 1)
DIRTY_STACK = METADATA_S.replace(".uses_dynamic_stack: false", ".uses_dynamic_stack: true", 1)
DIRTY_WAVE32 = METADATA_S.replace(".workgroup_processor_mode: 1", ".workgroup_processor_mode: 0", 1)
INCOMPLETE_S = """\
.amdgpu_metadata
  - .args:
    .name: _Z21wave32_gemv_kernelILi3ELi4EEvN6strata7kernels8exl3_w32N11Wave32ArgsE
    .vgpr_count: 40
.end_amdgpu_metadata
"""
MISSING_DYN_S = METADATA_S.replace("    .uses_dynamic_stack: false\n", "")
MISSING_WAVE32_S = METADATA_S.replace("    .workgroup_processor_mode: 1\n", "")


def fatbin_receipt(vgpr=56, vspill=0, sspill=0, dyn=False, wave32=True, sgpr=30, lds=5120):
    return {
        "tool": "fatbin_triage",
        "kernels": [{
            "name": "_Z21wave32_gemv_kernelILi4ELi2EEvN6strata7kernels8exl3_w32N11Wave32ArgsE",
            "vgpr": vgpr, "sgpr": sgpr, "vgpr_spill": vspill, "sgpr_spill": sspill,
            "dynamic_stack": dyn, "wave32": wave32, "lds": lds,
        }],
    }


class ResourceParserTests(unittest.TestCase):
    def test_metadata_asm_clean(self):
        r = P.parse_resources(METADATA_S)
        self.assertTrue(r["measured"] and r["complete"], r)
        self.assertEqual(r["max_vgpr"], 56)
        self.assertEqual(r["max_sgpr"], 30)
        self.assertEqual(r["max_vgpr_spills"], 0)
        self.assertEqual(r["max_sgpr_spills"], 0)
        self.assertEqual(r["max_scratch_bytes"], 0)
        self.assertTrue(r["all_wave32"])
        self.assertTrue(P.evaluate_asm_resources(r)["ok"], r)

    def test_asm_dirty_negctls(self):
        for name, sample in [("vgpr_spill", DIRTY_S), ("sgpr_spill", DIRTY_SGPR),
                             ("scratch", DIRTY_SCRATCH), ("vgpr_count", DIRTY_VGPR),
                             ("dynamic_stack", DIRTY_STACK), ("wave32_mode", DIRTY_WAVE32)]:
            r = P.parse_resources(sample)
            ev = P.evaluate_asm_resources(r)
            self.assertFalse(ev["ok"], f"{name} should fail gate: {ev}")

    def test_comment_style_asm(self):
        r = P.parse_resources(COMMENT_S)
        self.assertTrue(r["measured"] and r["complete"], r)
        self.assertEqual(r["max_vgpr"], 40)
        self.assertEqual(r["max_sgpr"], 24)
        self.assertEqual(r["max_scratch_bytes"], 0)
        ev = P.evaluate_asm_resources(r)
        self.assertTrue(ev["ok"], ev)

    def test_rpass_diag_parse(self):
        r = P.parse_resources("", RPASS_DIAG)
        self.assertTrue(r["measured"] and r["complete"], r)
        self.assertEqual(r["max_vgpr"], 64)
        self.assertEqual(r["max_sgpr"], 32)
        self.assertEqual(r["max_scratch_bytes"], 0)
        self.assertTrue(P.evaluate_asm_resources(r)["ok"], r)

    def test_unparsed_fails_closed(self):
        for text in ("", "no kernels here", INCOMPLETE_S, MISSING_DYN_S, MISSING_WAVE32_S):
            r = P.parse_resources(text)
            ev = P.evaluate_asm_resources(r)
            self.assertFalse(ev["ok"], f"expected fail-closed for {text!r}: {ev}")
            self.assertFalse(r["complete"])

    def test_fatbin_receipt_gate(self):
        ev = P.evaluate_fatbin_receipt(fatbin_receipt())
        self.assertTrue(ev["ok"], ev)
        self.assertEqual(ev["max_vgpr"], 56)
        for kw in ({"vgpr": 72}, {"vspill": 2}, {"sspill": 1}, {"dyn": True}, {"wave32": False}):
            ev = P.evaluate_fatbin_receipt(fatbin_receipt(**kw))
            self.assertFalse(ev["ok"], f"{kw} should fail: {ev}")
        self.assertFalse(P.evaluate_fatbin_receipt({"tool": "other", "kernels": []})["ok"])
        self.assertFalse(P.evaluate_fatbin_receipt({"tool": "fatbin_triage", "kernels": []})["ok"])
        missing = fatbin_receipt()
        del missing["kernels"][0]["sgpr_spill"]
        ev = P.evaluate_fatbin_receipt(missing)
        self.assertFalse(ev["ok"])
        self.assertEqual(ev["reason"], "missing_fields")


class WrapperPlanTests(unittest.TestCase):
    def test_wrapper_command_mandatory_jigs(self):
        root = pathlib.Path("/repo")
        work = pathlib.Path("/tmp/w")
        for phase, mode in (("kernel-build", "build"), ("parity", "bench"), ("microbench", "bench")):
            cmd = P.wrapper_command(root, work, "/rocm", "hipcc", "exl3-w2",
                                    pathlib.Path("/scratch/gates"), phase, 900, "GO-test")
            s = " ".join(cmd)
            self.assertIn("node2-run.py", s)
            self.assertIn("gpu_gate.py", s)
            self.assertIn("--gate exl3-w2", s)
            self.assertIn(f"--phase {phase}", s)
            self.assertIn(f"--mode {mode}", s)
            self.assertIn(f"--internal-phase {phase}", s)
            self.assertIn("--out /scratch/gates", s)
            self.assertIn("EXL3_W32_WRAPPED=1", s)
            self.assertIn("--window-ack GO-test", s)

    def test_prereg_mentions_instrumentation_teardown_abort(self):
        txt = str(P.PREREG)
        self.assertIn("gpu_gate.py", txt)
        self.assertIn("kernel-build", txt)
        self.assertIn("parity", txt)
        self.assertIn("microbench", txt)
        self.assertIn("teardown", txt)
        self.assertIn("PSI", txt)
        self.assertIn("ScratchSize", P.PREREG["gates"]["G0_build"])

    def test_internal_phase_no_bypass(self):
        import contextlib
        import io
        out, err = io.StringIO(), io.StringIO()
        old = sys.argv
        try:
            sys.argv = ["exl3_wave32_node2_prereg.py", "--internal-phase", "parity",
                        "--work", "/tmp/exl3_w32_bypass_test"]
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                rc = P.main()
        finally:
            sys.argv = old
        self.assertNotEqual(rc, 0, "internal phase must not run without wrapper + window ack")
        self.assertIn("SETUP ERROR", err.getvalue())

    def test_timeout_escalates_and_does_not_block(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            log = pathlib.Path(td) / "phase.log"
            cmd = [sys.executable, "-c",
                   "import signal,time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
                   "print('ready',flush=True); time.sleep(30)"]
            m = P._monitor_phase(cmd, log, timeout=1, psi_abort=1e9, mem_abort_gib=0.0)
            self.assertTrue(str(m["abort_reason"]).startswith("PHASE_TIMEOUT"), m)
            self.assertLess(m["wall_s"], 8.0, m)
            self.assertNotEqual(m["rc"], 0, m)

    def test_dry_run_wrapper_plan(self):
        import io
        import contextlib
        out = io.StringIO()
        old = sys.argv
        try:
            sys.argv = ["exl3_wave32_node2_prereg.py", "--dry-run", "--stage", "all",
                        "--work", "/tmp/exl3_w32_teardown_test"]
            with contextlib.redirect_stdout(out):
                rc = P.main()
        finally:
            sys.argv = old
        self.assertEqual(rc, 0)
        text = out.getvalue()
        self.assertIn("node2-run.py", text)
        self.assertIn("gpu_gate.py", text)
        for ph in ("kernel-build", "parity", "microbench"):
            self.assertIn(f"--phase {ph}", text)
        self.assertIn("remove /tmp/exl3_w32_teardown_test", text)


def good_bench_json():
    sample = lambda i: {"rep": i, "gemv_first": (i % 2 == 0), "ms": 10.0, "gbs": 192.0,
                        "stream_ms": 10.0, "stream_gbs": 225.0, "ratio": 0.8533}
    case = {"name": "large_16384x8192_K4_T1", "k": 16384, "n": 8192, "K": 4, "T": 1, "gate": True,
            "ok": True, "stable": True, "reps_ok": True, "reps": 7, "ms": 10.0, "gbs": 192.0,
            "stream_ms": 10.0, "stream_gbs": 225.0, "ratio": 0.8533, "median_rep_ratio": 0.8533,
            "gbs_spread": 0.01, "stream_spread": 0.01, "tr_align_ok": 1,
            "samples": [sample(i) for i in range(7)]}
    return {"ok": True, "bench_protocol": "v2-paired-median",
            "gate": "T1_large_median_gbs>=0.85*median_stream_gbs AND median_rep_ratio>=0.85",
            "threshold": 0.85, "max_spread": 0.05, "reps": 7, "iters": 30, "stream_iters": 30,
            "warmup_iters": 5, "alignment_bytes": 4096, "gate_ratio": 0.8533,
            "gate_median_ratio": 0.8533, "gate_gbs": 192.0, "gate_stream_gbs": 225.0,
            "gate_gbs_spread": 0.01, "gate_stream_spread": 0.01, "cases": [case]}


class BenchProtocolTests(unittest.TestCase):
    def test_good_bench_passes(self):
        ev = P.evaluate_bench(good_bench_json())
        self.assertTrue(ev["ok"], ev)

    def test_threshold_never_relaxed_and_fail_closed(self):
        for mutate in (
            lambda b: b.update({"threshold": 0.80}),
            lambda b: b.update({"gate_ratio": 0.8499}),
            lambda b: b.update({"gate_median_ratio": 0.8499}),
            lambda b: b.update({"gate_stream_spread": 0.06}),
            lambda b: b.update({"gate_gbs_spread": 0.06}),
            lambda b: b.update({"bench_protocol": "v1"}),
            lambda b: b.update({"reps": 3}),
            lambda b: b.update({"ok": False}),
            lambda b: b["cases"][0].update({"stable": False}),
            lambda b: b["cases"][0].update({"tr_align_ok": 0}),
            lambda b: b["cases"][0].update({"samples": []}),
            lambda b: b.update({"alignment_bytes": 256}),
        ):
            bj = good_bench_json()
            mutate(bj)
            ev = P.evaluate_bench(bj)
            self.assertFalse(ev["ok"], f"expected fail: {ev}")
        self.assertFalse(P.evaluate_bench(None)["ok"])
        bj = good_bench_json()
        del bj["gate_median_ratio"]
        self.assertFalse(P.evaluate_bench(bj)["ok"])


class BenchJsonWriterTests(unittest.TestCase):
    def test_v2_7rep_writer_emits_parseable_json(self):
        """Regression: the bench's fixed char[512] case buffer truncated the 7-rep v2 JSON mid-string."""
        src = ROOT / "tests/kernels/exl3_wave32_bench_json_test.cpp"
        with tempfile.TemporaryDirectory() as td:
            exe = pathlib.Path(td) / "bench_json_test"
            cc = subprocess.run(["g++", "-O1", "-std=c++17", "-I", str(ROOT / "tests/hip"),
                                 str(src), "-o", str(exe)],
                                capture_output=True, text=True, timeout=60)
            self.assertEqual(cc.returncode, 0, cc.stderr)
            run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=30)
            self.assertEqual(run.returncode, 0, run.stderr)
        raw = run.stdout
        self.assertGreater(len(raw), 512, "7-rep v2 report must exceed the old fixed 512-byte case buffer")
        bj = json.loads(raw)
        self.assertEqual(bj["bench_protocol"], "v2-paired-median")
        self.assertEqual(bj["reps"], 7)
        self.assertEqual(len(bj["cases"]), 1)
        case = bj["cases"][0]
        self.assertEqual(len(case["samples"]), 7)
        self.assertEqual(case["name"], "large_16384x8192_K4_T1")
        for s in case["samples"]:
            for f in ("rep", "gemv_first", "ms", "gbs", "stream_ms", "stream_gbs", "ratio"):
                self.assertIn(f, s)
        ev = P.evaluate_bench(bj)
        self.assertTrue(ev["ok"], ev)


class ReceiptIntegrityTests(unittest.TestCase):
    def _good_gpu(self, **over):
        rec = {"gate": "exl3-w2", "phase": "microbench", "command": ["x"],
               "started_utc": "2026-12-31T00:00:00Z", "ended_utc": "2026-12-31T00:00:01Z",
               "wall_s": 1.0, "exit_code": 0, "samples_n": 3,
               "mem_available_min_gib": 10.0, "psi_mem_avg10_max": 0.0, "flags": []}
        rec.update(over)
        return rec

    def test_parse_receipt_defects_loud_and_classified(self):
        with tempfile.TemporaryDirectory() as td:
            d = pathlib.Path(td)
            p = d / "r.json"
            p.write_text('{"ok": true, "cases": [')
            ev = P.parse_receipt_file(p, "truncated test")
            self.assertTrue(ev["defect"])
            self.assertEqual(ev["code"], "invalid-receipt:truncated")
            self.assertIn("invalid-receipt", ev["message"])
            ev_short = P.parse_receipt_text("", "short test")
            self.assertTrue(ev_short["defect"])
            self.assertEqual(ev_short["code"], "invalid-receipt:short")
            ev_bad = P.parse_receipt_text('{"a": [1,, 2]}', "invalid test")
            self.assertTrue(ev_bad["defect"])
            self.assertEqual(ev_bad["code"], "invalid-receipt:json")
            ev_missing = P.parse_receipt_file(d / "missing.json", "missing test")
            self.assertTrue(ev_missing["defect"])
            self.assertEqual(ev_missing["code"], "invalid-receipt:missing")
            ev_obj = P.parse_receipt_text("[1,2]", "not object")
            self.assertTrue(ev_obj["defect"])
            self.assertEqual(ev_obj["code"], "invalid-receipt:not-object")

    def test_write_json_receipt_roundtrip_full_no_truncation(self):
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td) / "out.json"
            obj = {"ok": True, "long": "x" * 20000, "rows": [{"i": i} for i in range(100)]}
            n = P.write_json_receipt(p, obj)
            self.assertGreater(n, 20000)
            ev = P.parse_receipt_file(p, "roundtrip")
            self.assertFalse(ev["defect"])
            self.assertEqual(ev["obj"], obj)
            with self.assertRaises(RuntimeError):
                P.write_json_receipt(pathlib.Path(td) / "nan.json", {"bad": float("nan")})

    def test_evaluate_bench_receipt_defect_vs_gate_fail(self):
        bj = good_bench_json()
        bj["gate_gbs"] = 10.0
        ev = P.evaluate_bench(bj)
        self.assertEqual(ev["status"], "gate-fail")
        self.assertFalse(ev["defect"])
        bj = good_bench_json()
        del bj["gate_median_ratio"]
        ev = P.evaluate_bench(bj)
        self.assertEqual(ev["status"], "receipt-defect")
        self.assertEqual(ev["code"], "invalid-receipt:missing-fields")
        self.assertIn("gate_median_ratio", ev["missing"])
        bj = good_bench_json()
        bj["cases"][0]["samples"][0] = {"rep": 0}
        ev = P.evaluate_bench(bj)
        self.assertEqual(ev["status"], "receipt-defect")
        self.assertEqual(ev["code"], "invalid-receipt:missing-fields")
        ev_none = P.evaluate_bench(None)
        self.assertEqual(ev_none["status"], "receipt-defect")
        self.assertEqual(ev_none["code"], "invalid-receipt:missing")

    def test_gpu_gate_receipt_zero_is_valid_none_is_defect(self):
        ev = P.validate_gpu_gate_receipt(self._good_gpu(psi_mem_avg10_max=0.0))
        self.assertTrue(ev["ok"])
        self.assertEqual(ev["status"], "pass")
        ev_none = P.validate_gpu_gate_receipt(self._good_gpu(psi_mem_avg10_max=None))
        self.assertFalse(ev_none["ok"])
        self.assertEqual(ev_none["status"], "receipt-defect")
        self.assertEqual(ev_none["code"], "invalid-receipt:missing-fields")
        ev_miss = P.validate_gpu_gate_receipt({k: v for k, v in self._good_gpu().items() if k != "flags"})
        self.assertEqual(ev_miss["status"], "receipt-defect")
        self.assertEqual(ev_miss["code"], "invalid-receipt:missing-fields")
        ev_psi = P.validate_gpu_gate_receipt(self._good_gpu(psi_mem_avg10_max=6.0))
        self.assertEqual(ev_psi["status"], "gate-fail")
        self.assertFalse(ev_psi["defect"])
        ev_flag = P.validate_gpu_gate_receipt(self._good_gpu(flags=["ABORT_USER"]))
        self.assertEqual(ev_flag["status"], "gate-fail")

    def test_phase_receipt_and_verdict_distinction(self):
        bj = good_bench_json()
        good_phase = {"phase": "microbench", "ok": True, "cmd": ["x"], "rc": 0, "bench": bj,
                      "bench_eval": P.evaluate_bench(bj)}
        ev = P.validate_phase_receipt("microbench", good_phase)
        self.assertTrue(ev["ok"])
        ev_miss = P.validate_phase_receipt("microbench", {"phase": "microbench", "ok": True})
        self.assertEqual(ev_miss["status"], "receipt-defect")
        self.assertEqual(ev_miss["code"], "invalid-receipt:missing-fields")
        bad_phase = dict(good_phase)
        bad_phase["bench_eval"] = {"ok": False, "status": "receipt-defect", "defect": True,
                                   "code": "invalid-receipt:truncated", "message": "truncated"}
        ev_bad = P.validate_phase_receipt("microbench", bad_phase)
        self.assertEqual(ev_bad["status"], "receipt-defect")
        gv_ok = P.validate_gpu_gate_receipt(self._good_gpu())
        v, c = P.classify_phase_verdict(ev_bad, ev, 0, None)
        self.assertEqual((v, c), ("receipt-defect", "receipt-defect"))
        v, c = P.classify_phase_verdict(gv_ok, ev, 1, None)
        self.assertEqual((v, c), ("gate-fail", "gate-fail"))
        v, c = P.classify_phase_verdict(gv_ok, ev, 0, None)
        self.assertEqual((v, c), ("pass", None))

    def test_falsy_zero_max_rel_validator(self):
        thr = 5e-3
        self.assertTrue(P.validate_max_rel_receipt({"max_rel": 0.0}, thr)["ok"])
        self.assertEqual(P.validate_max_rel_receipt({"max_rel": 0.0}, thr)["status"], "pass")
        self.assertEqual(P.validate_max_rel_receipt({"max_rel": thr}, thr)["status"], "pass")
        ev_hi = P.validate_max_rel_receipt({"max_rel": thr + 1e-6}, thr)
        self.assertFalse(ev_hi["ok"])
        self.assertEqual(ev_hi["status"], "gate-fail")
        ev_none = P.validate_max_rel_receipt({"max_rel": None}, thr)
        self.assertFalse(ev_none["ok"])
        self.assertEqual(ev_none["status"], "receipt-defect")
        self.assertEqual(ev_none["code"], "invalid-receipt:missing-fields")
        ev_miss = P.validate_max_rel_receipt({}, thr)
        self.assertEqual(ev_miss["status"], "receipt-defect")
        for rec in ({"max_rel": "bad"}, {"max_rel": False}, {"max_rel": -1.0}, {"max_rel": float("nan")}):
            ev = P.validate_max_rel_receipt(rec, thr)
            self.assertEqual(ev["status"], "receipt-defect", rec)


class PrebuiltManifestTests(unittest.TestCase):
    def _tree(self, td):
        d = pathlib.Path(td)
        (d / "exl3_wave32_parity").write_bytes(b"parity")
        (d / "exl3_wave32_bench").write_bytes(b"bench")
        (d / "exl3_wave32_device.s").write_text(METADATA_S)
        import json as _json
        (d / "fatbin_wave32.json").write_text(_json.dumps(fatbin_receipt()))
        (d / "BUILD_RECEIPT").write_text("source_rev=test\nkit=TheRock-7.14.1 sha256=x\n")
        exp = {n: P.sha256_file(d / n) for n in P.PREBUILT_FILES}
        return d, exp

    def test_prebuilt_manifest_good_and_tamper(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            d, exp = self._tree(td)
            ev = P.evaluate_prebuilt_dir(d, exp)
            self.assertTrue(ev["ok"], ev)
            self.assertEqual(len(P.stage_prebuilt(d, pathlib.Path(td) / "work")), len(P.PREBUILT_FILES))
            (d / "exl3_wave32_bench").write_bytes(b"tampered")
            ev2 = P.evaluate_prebuilt_dir(d, exp)
            self.assertFalse(ev2["ok"])
            self.assertEqual([m["name"] for m in ev2["mismatched"]], ["exl3_wave32_bench"])
            (d / "exl3_wave32_bench").unlink()
            ev3 = P.evaluate_prebuilt_dir(d, exp)
            self.assertFalse(ev3["ok"])
            self.assertIn("exl3_wave32_bench", ev3["missing"])

    def test_wrapper_prebuilt_arg(self):
        cmd = P.wrapper_command(pathlib.Path("/repo"), pathlib.Path("/tmp/w"), "/rocm", "hipcc",
                                "exl3-w2", pathlib.Path("/scratch/gates"), "microbench", 900, "GO-1",
                                pathlib.Path("/tmp/pre"))
        self.assertIn("--prebuilt-dir /tmp/pre", " ".join(cmd))


if __name__ == "__main__":
    unittest.main()
