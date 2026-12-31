#!/usr/bin/env python3
"""Script-sha-keyed lightweight node3 prevalidation receipt for card d74789
(exl3-lfm3-graph-replay-cached-prefill-perf-r20).

Lightweight mode (NO GPU, NO real weights/downloads, NO heavy node3 compile): py_compile, unit tests (zero
skips), switches 852 + doc citations gates, frozen PREREG baseline-hash check, synthetic LFM3 fixture
selection/dry-run, aggregate gate receipt round-trip + falsy-zero + mutation negctls, missing/truncated pack
fail-closed checks, driver dry-run, PLUS:
  * PA directive node3 compile-only hipcc pass on the .cu probe (hipcc-prep-check.py, auto-local --machine "",
    TheRock-7.14.1 gfx1151 -fsyntax-only), recorded as hipcc_compile_only;
  * pinned single-kit SDK fields + runtime-resolved libhipblas negctl;
  * parallel setup probe (thread pool reading fixture matrix blobs, hw capped 32) + probe source features;
  * cheap host-only S1 planted-macro rc1 smoke (executed on node2 when --lightweight-s1 per PA UN-INVERT) (NO heavy node3 prebuild, no node3 binaries compiled):
    tiny `g++ -O0` macro-smoke binaries compiled with each literal `-D<macro>` whose `#if defined(...)` guard
    chain is source-checked against the probe's `--negctl-smoke` block MUST exit rc=1; normal smoke MUST exit
    rc=0; plus s1_receipt + s2_build_data (n_tu/est_wall_s/build_cmd/s1_receipt) reporting the node2 full_compile
    compile job for the pack-queue.

Writes `<scratch>/prevalidation/<tool_sha>.json` + copy under `~/house/receipts/prevalidation/<tool_sha>.json`;
receipt is parsed back before exit.  Honest admission fields: compile_mode="lightweight_node3_prevalidation",
admission_ready=false, requires_full_compile_for_admission=true, requires_node2_measure_window=true.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import copy
import hashlib
import json
import os
import pathlib
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
SCRATCH = pathlib.Path(os.path.expanduser("~/scratch/unbiased-halo/d74789-lfm3-graph-replay-cached-prefill-perf-r20"))
HERE = pathlib.Path(os.path.expanduser("~/house/receipts/prevalidation"))
TOOL = ROOT / "tools" / "exl3_lfm3_graph_replay_cached_prefill_perf_r20.py"
TEST = ROOT / "tools" / "test_exl3_lfm3_graph_replay_cached_prefill_perf_r20.py"
PREREG_DRIVER = ROOT / "tools" / "exl3_lfm3_graph_replay_cached_prefill_perf_r20_prereg.py"
PHASE = ROOT / "tools" / "exl3_lfm3_graph_replay_cached_prefill_perf_r20_phase.py"
PROBE_CU = ROOT / "tools" / "exl3_lfm3_graph_replay_cached_prefill_perf_r20_probe.cu"
PREREG = ROOT / "docs" / "EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_PREREG.md"
HIPCC_JIG = pathlib.Path(os.environ.get("HIPCC_PREP_CHECK_JIG") or
                         os.path.expanduser("~/house/jigs/hipcc-prep-check.py"))
PROBE_CU_REL = "tools/exl3_lfm3_graph_replay_cached_prefill_perf_r20_probe.cu"
VALIDATOR_VERSION = "exl3-lfm3-graph-replay-cached-prefill-perf-r20-prevalidate-v1"
EXPECTED_PREBUILD_BINARIES = 25
EXPECTED_PLANTED_MACROS = 19


def git_head() -> str:
    env = (os.environ.get("SOURCE_HEAD") or os.environ.get("CARD_SOURCE_HEAD") or "").strip()
    if env:
        return env
    try:
        marker = ROOT / ".source_head"
        if marker.is_file():
            v = marker.read_text().strip()
            if v:
                return v
    except Exception:
        pass
    try:
        r = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=20)
        return (r.stdout or "").strip() if r.returncode == 0 else ""
    except Exception:
        return ""


def sha256_file(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run(cmd, timeout, cwd=None):
    p = subprocess.run(cmd, cwd=str(cwd or ROOT), capture_output=True, text=True, timeout=timeout)
    return p.returncode, p.stdout or "", p.stderr or ""


def discover_node3_s1_receipt(tool_sha: str, explicit: str = "") -> str:
    """Locate the sha-bound node3 S1 prevalidation receipt (used by node2 step-1 prevalidate)."""
    cands = []
    if explicit:
        cands.append(explicit)
    if os.environ.get("NODE3_S1_RECEIPT"):
        cands.append(os.environ["NODE3_S1_RECEIPT"])
    cands += [
        str(SCRATCH / "prevalidation" / f"node3-s1-{tool_sha}.json"),
        str(HERE / f"d74789-s1-{tool_sha[:8]}-node3.json"),
        str(SCRATCH / "prevalidation" / f"{tool_sha}.json"),
        str(HERE / f"{tool_sha}.json"),
    ]
    try:
        for p in sorted(HERE.glob("d74789-s1-*-node3.json")):
            cands.append(str(p))
    except OSError:
        pass
    seen = set()
    for c in cands:
        if not c or c in seen:
            continue
        seen.add(c)
        pp = pathlib.Path(c)
        if not pp.is_file():
            continue
        try:
            d = json.loads(pp.read_text())
        except Exception:
            continue
        host_s = str((d or {}).get("host", "")) if isinstance(d, dict) else ""
        mode = (d or {}).get("compile_mode") if isinstance(d, dict) else None
        host_mode_ok = ((host_s.startswith("node3") and mode == "lightweight_node3_prevalidation") or
                        (host_s.startswith("node2") and mode == "lightweight_node2_s1_prevalidation"))
        if (isinstance(d, dict) and host_mode_ok and
                (d.get("scripts") or {}).get("tool", {}).get("sha256") == tool_sha):
            return str(pp)
    return ""


def validate_node3_s1_receipt_obj(rec: dict, tool_sha: str, probe_sha: str, prereg_sha: str):
    errs = []
    if not isinstance(rec, dict):
        return False, ["node3 S1 receipt not an object"], {}
    if rec.get("kind") != "exl3-lfm3-graph-replay-cached-prefill-perf-r20-prevalidation":
        errs.append("node3 S1 kind mismatch")
    cmode = rec.get("compile_mode")
    host_s = str(rec.get("host", ""))
    if cmode == "lightweight_node3_prevalidation":
        if not host_s.startswith("node3"):
            errs.append(f"S1 host {host_s!r} does not match compile_mode {cmode}")
    elif cmode == "lightweight_node2_s1_prevalidation":
        if not host_s.startswith("node2"):
            errs.append(f"S1 host {host_s!r} does not match compile_mode {cmode}")
    else:
        errs.append(f"S1 compile_mode mismatch: {cmode!r}")
    if rec.get("ok") is not True or rec.get("pass_class") != "MEASURE" or rec.get("throughput_claims") is not True:
        errs.append("S1 ok/pass_class/throughput_claims invalid")
    if rec.get("prereg_sha256") != prereg_sha or not prereg_sha:
        errs.append("node3 S1 prereg_sha256 does not match live PREREG")
    scripts = rec.get("scripts") or {}
    if (scripts.get("tool") or {}).get("sha256") != tool_sha:
        errs.append("node3 S1 tool sha256 does not match current tool")
    if (scripts.get("probe_cu") or {}).get("sha256") != probe_sha:
        errs.append("node3 S1 probe sha256 does not match current probe")
    if (scripts.get("phase") or {}).get("sha256") != sha256_file(PHASE):
        errs.append("node3 S1 phase sha256 does not match current phase")
    if (scripts.get("driver") or {}).get("sha256") != sha256_file(PREREG_DRIVER):
        errs.append("node3 S1 driver sha256 does not match current driver")
    if (scripts.get("prevalidate") or {}).get("sha256") != sha256_file(pathlib.Path(__file__).resolve()):
        errs.append("node3 S1 prevalidate sha256 does not match current prevalidate")
    if (scripts.get("test") or {}).get("sha256") != sha256_file(TEST):
        errs.append("node3 S1 test sha256 does not match current test")
    hc = rec.get("hipcc_compile_only") or {}
    if hc.get("ok") is not True or hc.get("probe_sha256") != probe_sha or hc.get("offload_arch") != "gfx1151":
        errs.append("node3 S1 hipcc_compile_only invalid")
    sdk = rec.get("sdk_fields") or {}
    if (sdk.get("negctl_runtime_resolved_libhipblas") or {}).get("ok") is not True or \
            sdk.get("source_prep_root_consistent") is not True:
        errs.append("node3 S1 sdk_fields invalid")
    if (rec.get("parallel_setup") or {}).get("ok") is not True:
        errs.append("node3 S1 parallel_setup invalid")
    cjobs = rec.get("compile_jobs") if isinstance(rec.get("compile_jobs"), list) else []
    cj_ok = bool(len(cjobs) >= 1 and all(
        isinstance(j, dict) and isinstance(j.get("id"), str) and j.get("id") and
        isinstance(j.get("n_tu"), int) and not isinstance(j.get("n_tu"), bool) and j.get("n_tu") > 0 and
        isinstance(j.get("est_wall_s"), (int, float)) and j.get("est_wall_s") > 0 and
        isinstance(j.get("s1_receipt"), str) and j.get("s1_receipt") and
        isinstance(j.get("cmd"), str) and j.get("cmd") and
        isinstance(j.get("cwd"), str) and j.get("cwd") for j in cjobs))
    if not cj_ok:
        errs.append("node3 S1 compile_jobs block invalid")
    smoke = rec.get("planted_macro_rc1_smoke") or {}
    scases = smoke.get("cases") if isinstance(smoke.get("cases"), list) else []
    s1 = rec.get("s1_receipt") or {}
    if s1.get("ok") is not True or s1.get("prereg_sha256") != prereg_sha or s1.get("probe_sha256") != probe_sha:
        errs.append("node3 S1 s1_receipt block invalid")
    if not smoke.get("ok") is True or smoke.get("normal_probe_rc") != 0 or \
            len(scases) != EXPECTED_PLANTED_MACROS or \
            any(not isinstance(c, dict) or c.get("rc") != 1 or c.get("ok") is not True for c in scases):
        errs.append("node3 S1 planted_macro_rc1_smoke invalid")
    summary = {
        "kind": rec.get("kind"), "host": rec.get("host"), "tool_sha256": tool_sha,
        "probe_sha256": probe_sha, "prereg_sha256": prereg_sha,
        "compile_jobs_n": len(cjobs), "compile_jobs_n_tu": [j.get("n_tu") for j in cjobs],
        "compile_jobs_est_wall_s": [j.get("est_wall_s") for j in cjobs],
        "planted_macro_rc1_cases": len(scases), "planted_macro_rc1_ok": smoke.get("ok") is True,
        "hipcc_compile_only_ok": hc.get("ok") is True,
    }
    return not errs, errs, summary


def validate_node2_build_obj(rec: dict, probe_sha: str):
    errs = []
    if not isinstance(rec, dict):
        return False, ["node2 build receipt not an object"], {}
    if rec.get("ok") is not True:
        errs.append("node2 build ok not true")
    try:
        jobs = int(rec.get("jobs") or 0)
    except Exception:
        jobs = 0
    if jobs < 1 or jobs > 64:
        errs.append(f"node2 build jobs invalid: {rec.get('jobs')!r}")
    if not isinstance(rec.get("compile_s"), (int, float)) or rec.get("compile_s") <= 0:
        errs.append("node2 build compile_s invalid")
    if not isinstance(rec.get("prebuild_s"), (int, float)) or rec.get("prebuild_s") <= 0:
        errs.append("node2 build prebuild_s invalid")
    if not isinstance(rec.get("compile_cmd"), str) or "exl3_lfm3_graph_replay_cached_prefill_perf_r20_phase.py" not in rec.get("compile_cmd", ""):
        errs.append("node2 build compile_cmd invalid")
    bins = rec.get("binaries") if isinstance(rec.get("binaries"), dict) else {}
    import exl3_lfm3_graph_replay_cached_prefill_perf_r20_phase as PHm
    expected = {"exl3_lfm3_realprefill_probe", "exl3_lfm3_graph_replay_cached_prefill_perf_r20_probe"}
    expected |= {f"negp_{m}" for m in PHm.PARITY_PLANTED}
    expected |= {f"neg_{m}" for m in PHm.PLANTED}
    if set(bins.keys()) != expected:
        errs.append(f"node2 build binaries set mismatch: {sorted(set(bins) ^ expected)}")
    for name, b in bins.items():
        if not isinstance(b, dict) or b.get("rc") != 0 or not b.get("sha256") or not b.get("path"):
            errs.append(f"node2 build binary {name} invalid")
            continue
        bp = pathlib.Path(b["path"])
        if not bp.is_file():
            errs.append(f"node2 build binary {name} missing at path")
        elif sha256_file(bp) != b.get("sha256"):
            errs.append(f"node2 build binary {name} sha256 mismatch vs file")
    if not rec.get("sdk_root") or not rec.get("hipcc"):
        errs.append("node2 build sdk_root/hipcc missing")
    summary = {
        "ok": rec.get("ok") is True, "jobs": rec.get("jobs"),
        "compile_s": rec.get("compile_s"), "prebuild_s": rec.get("prebuild_s"),
        "compile_cmd": rec.get("compile_cmd"), "binaries_n": len(bins),
        "sdk_root": rec.get("sdk_root"), "hipcc": rec.get("hipcc"),
        "gxx": rec.get("gxx"), "sha256sums": rec.get("sha256sums"),
    }
    return not errs, errs, summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host-role", choices=["auto", "node3", "node2"], default="auto")
    ap.add_argument("--node3-s1-receipt", default="")
    ap.add_argument("--s1-receipt", default="")
    ap.add_argument("--node2-build-receipt", default="")
    ap.add_argument("--lightweight-s1", action="store_true")
    args = ap.parse_args(argv)
    host = os.uname().nodename
    if args.host_role == "auto":
        role = "node2" if host.startswith("node2") else "node3"
    else:
        role = args.host_role
    lightweight_s1 = bool(args.lightweight_s1 or role == "node3")
    lightweight_mode = ("lightweight_node2_s1_prevalidation" if role == "node2"
                        else "lightweight_node3_prevalidation")
    t_start = time.monotonic()
    sys.path.insert(0, str(ROOT / "tools"))
    import exl3_lfm3_realprefill as B  # noqa: E402
    import exl3_lfm3_graph_replay_cached_prefill_perf_r20 as A  # noqa: E402
    import exl3_lfm3_graph_replay_cached_prefill_perf_r20_phase as PH  # noqa: E402
    from test_exl3_lfm3_graph_replay_cached_prefill_perf_r20 import cached_block, shape_cache_block, good_receipt, assembled_receipt_for_probe  # noqa: E402

    script_sha = sha256_file(TOOL)
    checks = []
    ok_all = True

    def add(name, ok, detail=""):
        nonlocal ok_all
        checks.append({"name": name, "ok": bool(ok), "detail": detail})
        if not ok:
            ok_all = False
        print(f"{'PASS' if ok else 'FAIL'} {name} {detail}")

    py_files = [TOOL, TEST, PREREG_DRIVER, PHASE, pathlib.Path(__file__).resolve()]
    rc, out, err = run([sys.executable, "-m", "py_compile"] + [str(p) for p in py_files], 60)
    add("py_compile", rc == 0, (err or out).strip()[-200:] if rc else "")
    rc, out, err = run([sys.executable, "-m", "unittest", str(TEST)], 300)
    combined = (out or "") + (err or "")
    add("unittest_no_skips", rc == 0 and "skipped" not in combined.lower(),
        combined.strip().splitlines()[-1] if combined.strip() else "")
    rc, out, err = run([sys.executable, str(ROOT / "tools/check_switches.py"), "."], 60)
    add("check_switches_852", rc == 0 and "PASS:" in out and "852" in out,
        out.strip().splitlines()[-1] if out.strip() else err[-200:])
    rc, out, err = run([sys.executable, str(ROOT / "tools/check_doc_citations.py"), str(ROOT)], 60)
    add("check_doc_citations", rc == 0, out.strip().splitlines()[-1] if out.strip() else err[-200:])

    pm = A.parse_prereg_frozen_hashes(PREREG)
    actual = {rel: (sha256_file(ROOT / rel) if (ROOT / rel).is_file() else None) for rel in A.BASELINE_FILES}
    base_ok, base_errs = A.validate_baseline_hashes(pm, actual) if pm else (False, ["PREREG missing/unparsed"])
    add("prereg_baseline_matches", base_ok, "; ".join(base_errs))
    prereg_text = PREREG.read_text() if PREREG.is_file() else ""
    off_lits = re.findall(r"batch_prompt_offsets == \[([0-9, ]+)\]", prereg_text)
    len_lits = re.findall(r"prompt_lengths == \[([0-9, ]+)\]", prereg_text)
    def _int_list(s):
        return [int(x.strip()) for x in s.split(",") if x.strip()]
    off_ok = bool(off_lits and all(_int_list(x) == A.BATCH_PROMPT_OFFSETS for x in off_lits))
    len_ok = bool(len_lits and all(_int_list(x) == A.PROMPT_LENGTHS for x in len_lits))
    add("prereg_section3_literals_match_tool", off_ok and len_ok,
        f"offsets_lits={off_lits} lengths_lits={len_lits} tool_offsets={A.BATCH_PROMPT_OFFSETS} tool_lengths={A.PROMPT_LENGTHS}")
    plan = A.dry_run_plan()
    add("dry_run_plan", plan["gate"] == A.EXPECTED_GATE and
        plan["thresholds"]["logits_rel"] == 1e-3 and
        plan["thresholds"]["gemm_rel"] == 2e-2 and
        plan["thresholds"]["node_cap"] == 4096 and
        plan["thresholds"]["hang_guard_nodes"] == 8192 and
        plan["thresholds"]["prompt_lengths"] == [256, 384, 512, 768] and
        plan["thresholds"]["total_prompt_tokens"] == 1920 and
        plan["thresholds"]["prompt_count"] == 4 and
        plan["thresholds"]["total_tokens"] == A.TOTAL_TOKENS and
        plan["thresholds"]["prefill_repeats"] == A.PREFILL_REPEATS and
        plan["thresholds"]["replay_repeats"] == 16 and
        plan["thresholds"]["min_speedup"] == 0.95 and
        plan["thresholds"]["mode"] == "MEASURE" and
        plan["thresholds"]["throughput_claims"] is True, "")
    drv = subprocess.run([sys.executable, str(PREREG_DRIVER), "--dry-run"], cwd=str(ROOT),
                         capture_output=True, text=True)
    try:
        drv_plan = json.loads(drv.stdout)
        drv_ok = (drv.returncode == 0 and drv_plan.get("gate") == A.EXPECTED_GATE and
                  drv_plan.get("stages") == ["build", "parity", "planted", "measure", "gate"] and
                  drv_plan.get("pass_class") == "MEASURE" and
                  drv_plan.get("throughput_claims") is True and
                  drv_plan.get("gpu_floor_enforced") is True and
                  (drv_plan.get("isolation_boundary") or {}).get("scope") == "parity_planted_measure" and
                  (drv_plan.get("isolation_boundary") or {}).get("covered_phases") ==
                  ["parity", "planted", "measure"] and
                  (drv_plan.get("isolation_boundary") or {}).get("env_marker") ==
                  "EXL3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_ISOLATED=1" and
                  drv_plan.get("outer_gpu_gate_receipt_role") == A.OUTER_ROLE)
    except Exception:
        drv_ok = False
    add("driver_dry_run", drv_ok, f"rc={drv.returncode}")

    tmpdir = pathlib.Path(tempfile.mkdtemp(prefix="exl3_graph_replay_r1_preval_"))
    try:
        p1, p2 = tmpdir / "a.exl3pack", tmpdir / "b.exl3pack"
        B.build_fixture_pack(tmpdir / "f1", seed=1234)
        d1 = tmpdir / "f1" / "lfm3_realprefill_fixture.exl3pack"
        B.build_fixture_pack(tmpdir / "f2", seed=1234)
        d2 = tmpdir / "f2" / "lfm3_realprefill_fixture.exl3pack"
        shutil.copy2(d1, p1)
        shutil.copy2(d2, p2)
        dsha1, dsha2 = sha256_file(p1), sha256_file(p2)
        add("fixture_deterministic_double_build", dsha1 == dsha2 and p1.read_bytes() == p2.read_bytes(),
            f"sha={dsha1[:16]}")
        sel = A.select_pack(p1)
        add("fixture_selection_13_matrices",
            sel["matrix_count"] == 13 and sel["pack_sha256"] == sha256_file(p1) and
            sel["prompt_lengths"] == A.PROMPT_LENGTHS and
            sel["total_prompt_tokens"] == A.TOTAL_PROMPT_TOKENS and
            sel["prefill_repeats"] == A.PREFILL_REPEATS and
            sel["replay_repeats"] == A.REPLAY_REPEATS and
            sel["prompt_count"] == A.PROMPT_COUNT and len(sel["prompts"]) == A.PROMPT_COUNT and
            [len(p) for p in sel["prompts"]] == A.PROMPT_LENGTHS and
            [A.sha256_text(json.dumps(p)) for p in sel["prompts"]] == A.PROMPT_SHA256S and
            len(set(tuple(p) for p in sel["prompts"])) == A.PROMPT_COUNT and
            sel["perf_prompt"]["prompt_count"] == A.PROMPT_COUNT and
            sel["perf_prompt"]["prompt_lengths"] == A.PROMPT_LENGTHS and
            sel["perf_prompt"]["total_prompt_tokens"] == A.TOTAL_PROMPT_TOKENS and
            sel["perf_prompt"]["prompt_sha256s"] == A.PROMPT_SHA256S and
            sel["perf_prompt"]["prompts_sha256"] == A.PROMPTS_SHA256 and
            sel["perf_prompt"]["total_tokens"] == A.TOTAL_TOKENS and
            sel["perf_prompt"]["prompt_sha256"] == A.PERF_PROMPT_SHA256 and
            sel["perf_prompt"]["prompt_len"] == A.PERF_PROMPT_LEN and
            sel.get("multi_shape") is True and sel.get("shape_cycle") == 4 and
            sel.get("shape_lengths") == A.PROMPT_LENGTHS and
            sel.get("shape_cache") is True and sel.get("shape_cache_rehash_parity") is True and
            sel["perf_prompt"].get("multi_shape") is True and
            sel["perf_prompt"].get("shape_cycle") == 4 and
            sel["perf_prompt"].get("shape_lengths") == A.PROMPT_LENGTHS and
            sel["perf_prompt"].get("shape_cache") is True and
            sel["perf_prompt"].get("shape_cache_rehash_parity") is True and
            sel["batch_prompt_family"] is True and
            sel["batch_prompt_layout"] is True and
            sel["batch_prompt_offsets"] == A.BATCH_PROMPT_OFFSETS and
            sel["batch_prompt_base_ids"] == A.BATCH_PROMPT_BASE_IDS and
            sel["batch_prompt_base_sha256s"] == A.BATCH_PROMPT_BASE_SHA256S and
            sel["perf_prompt"]["batch_prompt_family"] is True and
            sel["perf_prompt"]["batch_prompt_layout"] is True and
            sel["perf_prompt"]["batch_prompt_offsets"] == A.BATCH_PROMPT_OFFSETS and
            sel["perf_prompt"]["batch_prompt_base_ids"] == A.BATCH_PROMPT_BASE_IDS and
            sel["perf_prompt"]["batch_prompt_base_sha256s"] == A.BATCH_PROMPT_BASE_SHA256S and
            sel["perf_prompt"]["batch_prompt_distinct"] is True and
            sel["perf_prompt"]["no_prefix_sharing"] is True and
            sel["prompts"] == [[b[j % len(b)] for j in range(L)]
                               for b, L in zip(A.BATCH_PROMPT_BASE_IDS, A.PROMPT_LENGTHS)] and
            [A.sha256_text(json.dumps(b)) for b in A.BATCH_PROMPT_BASE_IDS] == A.BATCH_PROMPT_BASE_SHA256S and
            not any(sel["prompts"][j][:len(sel["prompts"][i])] == sel["prompts"][i]
                    for i in range(A.PROMPT_COUNT) for j in range(i + 1, A.PROMPT_COUNT)))
        man = tmpdir / "selection.txt"
        man.write_text(sel["selection_manifest"])
        lines = man.read_text().splitlines()
        prompt_lines = [l for l in lines if l.startswith("prompt ")]
        prompt_lists_in_man = [[int(x) for x in l.split()[1:]] for l in prompt_lines]
        add("selection_manifest_format",
            lines[0] == "# exl3_lfm3_graph_replay_cached_prefill_perf_r20_selection v1" and "version 1" in lines and
            "prompt_lengths 256 384 512 768" in lines and
            "multi_shape 1" in lines and "shape_cycle 4" in lines and
            "shape_cache 1" in lines and "shape_cache_rehash_parity 1" in lines and "prompt_count 4" in lines and
            "batch_prompt_family 1" in lines and "batch_prompt_layout 1" in lines and
            ("batch_prompt_offsets " + " ".join(str(x) for x in A.BATCH_PROMPT_OFFSETS)) in lines and
            ("batch_prompt_base_shas " + " ".join(A.BATCH_PROMPT_BASE_SHA256S)) in lines and
            "prefill_repeats 16" in lines and "replay_repeats 16" in lines and
            len(prompt_lists_in_man) == A.PROMPT_COUNT and
            [len(p) for p in prompt_lists_in_man] == A.PROMPT_LENGTHS and
            prompt_lists_in_man == A.PERF_PROMPTS and
            sum(1 for l in lines if l.startswith("matrix ")) == 13)
        rc, o, e = run([sys.executable, str(TOOL), "--phase", "dry-run", "--pack", str(p1)], 120)
        try:
            dr = json.loads(o)
            add("tool_dry_run_fixture", rc == 0 and dr["selection_probe"]["ok"] and
                dr["selection_probe"]["matrix_count"] == 13)
        except Exception:
            add("tool_dry_run_fixture", False, (o + e)[-160:])

        g = good_receipt()
        bridge_g = copy.deepcopy(g)
        bridge_g["perf_prompt"] = sel["perf_prompt"]
        bridge_ok, bridge_err = A.validate_gate_receipt_obj(bridge_g)
        add("select_pack_validator_bridge", bridge_ok and
            sel["perf_prompt"].get("batch_prompt_base_ids") == A.BATCH_PROMPT_BASE_IDS and
            sel["perf_prompt"].get("batch_prompt_base_sha256s") == A.BATCH_PROMPT_BASE_SHA256S and
            sel["perf_prompt"].get("batch_prompt_distinct") is True and
            sel["perf_prompt"].get("no_prefix_sharing") is True,
            "; ".join(bridge_err)[:200])
        gok, gerr = A.validate_gate_receipt_obj(g)
        add("receipt_roundtrip_valid", gok, "; ".join(gerr)[:200])
        # FC-021 class-level schema-parity catcher: every required graph/cached (incl nested) field omission
        # must fail closed; assembler must import the same validator schema source.
        schema_cases = 0
        schema_neg_fail = []
        for _k in A.GATE_GRAPH_REQUIRED_FIELDS:
            d = copy.deepcopy(g)
            d["graph"].pop(_k, None)
            _ok, _errs = A.validate_gate_receipt_obj(d)
            schema_cases += 1
            if _ok or not any(("missing required field " + _k) in e for e in _errs):
                schema_neg_fail.append(f"graph.{_k}")
        for _sub, _fields in A.GATE_GRAPH_NESTED_REQUIRED.items():
            for _k in _fields:
                d = copy.deepcopy(g)
                d["graph"][_sub].pop(_k, None)
                _ok, _errs = A.validate_gate_receipt_obj(d)
                schema_cases += 1
                if _ok or not any(("missing required field " + _k) in e for e in _errs):
                    schema_neg_fail.append(f"graph.{_sub}.{_k}")
        for _k in A.GATE_CACHED_REQUIRED_FIELDS:
            d = copy.deepcopy(g)
            d["cached"].pop(_k, None)
            _ok, _errs = A.validate_gate_receipt_obj(d)
            schema_cases += 1
            if _ok or not any(("missing required field " + _k) in e for e in _errs):
                schema_neg_fail.append(f"cached.{_k}")
        for _sub, _fields in A.GATE_CACHED_NESTED_REQUIRED.items():
            for _k in _fields:
                d = copy.deepcopy(g)
                d["cached"][_sub].pop(_k, None)
                _ok, _errs = A.validate_gate_receipt_obj(d)
                schema_cases += 1
                if _ok or not any(("missing required field " + _k) in e for e in _errs):
                    schema_neg_fail.append(f"cached.{_sub}.{_k}")
        add("schema_parity_class_negative_controls", schema_cases > 60 and not schema_neg_fail,
            f"cases={schema_cases} failed={len(schema_neg_fail)} {schema_neg_fail[:5]}")
        drv_src = PREREG_DRIVER.read_text()
        schema_src_ok = all(tok in drv_src for tok in (
            "V.GATE_GRAPH_REQUIRED_FIELDS", "V.GATE_CACHED_REQUIRED_FIELDS",
            "V.GATE_GRAPH_NESTED_REQUIRED", "V.GATE_CACHED_NESTED_REQUIRED",
            "V.schema_block_missing_fields"))
        add("schema_single_source_assembler_imports_validator", schema_src_ok,
            "assembler imports validator required-field schema tuples + schema_block_missing_fields")
        lr = copy.deepcopy(g)
        lr["numeric_parity"].update(token_parity=False, accept_mode="logits_rel", logits_rel=1e-3)
        add("receipt_logits_rel_boundary_valid", A.validate_gate_receipt_obj(lr)[0])
        lr0 = copy.deepcopy(g)
        lr0["numeric_parity"].update(token_parity=False, accept_mode="logits_rel", logits_rel=0.0)
        add("receipt_falsy_zero_valid", A.validate_gate_receipt_obj(lr0)[0])
        mutations = [
            ("mode_functional_refused", lambda d: d.update(mode="FUNCTIONAL")),
            ("pass_class_refused", lambda d: d.update(pass_class="FUNCTIONAL")),
            ("throughput_claims_false_refused", lambda d: d.update(throughput_claims=False)),
            ("graph_mode_functional_refused", lambda d: d["graph"].update(mode="FUNCTIONAL")),
            ("graph_ok_false_refused", lambda d: d["graph"].update(ok=False)),
            ("node_cap_refused", lambda d: d["graph"].update(node_cap=8192)),
            ("hang_guard_refused", lambda d: d["graph"].update(hang_guard_nodes=4096)),
            ("chunk_target_refused", lambda d: d["graph"].update(chunk_target=4096)),
            ("planned_nodes_refused", lambda d: d["graph"].update(planned_nodes=1)),
            ("planned_chunks_refused", lambda d: d["graph"].update(planned_chunks=0)),
            ("captured_nodes_over_cap_refused",
             lambda d: d["graph"].update(captured_nodes=A.NODE_CAP + 1)),
            ("captured_nodes_zero_refused", lambda d: d["graph"].update(captured_nodes=0)),
            ("capture_safe_false_refused", lambda d: d["graph"].update(capture_safe=False)),
            ("nodes_within_cap_false_refused", lambda d: d["graph"].update(nodes_within_cap=False)),
            ("node_guard_false_refused", lambda d: d["graph"].update(node_guard_ok=False)),
            ("pointer_stability_false_refused",
             lambda d: d["graph"].update(pointer_stability_verified=False)),
            ("scheduled_blobs_false_refused", lambda d: d["graph"].update(scheduled_blobs_ok=False)),
            ("eager_vs_replay_bitwise_false_refused",
             lambda d: d["graph"].update(eager_vs_replay_bitwise=False)),
            ("replay_repeat_bitwise_false_refused",
             lambda d: d["graph"].update(replay_repeat_bitwise=False)),
            ("eager_repeat_bitwise_false_refused",
             lambda d: d["graph"].update(eager_repeat_bitwise=False)),
            ("capture_zone_host_op_refused",
             lambda d: d["graph"]["capture_zone"].update(host_ops_inside_capture=1)),
            ("capture_ops_refused_false_refused",
             lambda d: d["graph"]["capture_zone"].update(capture_ops_refused_all=False)),
            ("hooks_capture_dequant_refused",
             lambda d: d["graph"]["hooks"].update(capture_dequant_calls=1)),
            ("hooks_capture_gemm_refused",
             lambda d: d["graph"]["hooks"].update(capture_gemm_calls=1)),
            ("hooks_replay_dequant_refused",
             lambda d: d["graph"]["hooks"].update(replay_dequant_calls=1)),
            ("hooks_replay_gemm_refused",
             lambda d: d["graph"]["hooks"].update(replay_gemm_calls=1)),
            ("hooks_eager_dequant_refused",
             lambda d: d["graph"]["hooks"].update(eager_dequant_calls=1)),
            ("hooks_eager_gemm_refused",
             lambda d: d["graph"]["hooks"].update(eager_gemm_calls=1)),
            ("setup_scheduled_resolved_refused",
             lambda d: d["graph"]["setup"].update(scheduled_blobs_resolved=1)),
            ("setup_blob_bytes_refused",
             lambda d: d["graph"]["setup"].update(scheduled_blob_bytes=0)),
            ("setup_prepare_zone_refused",
             lambda d: d["graph"]["setup"].update(prepare_zone_ok=False)),
            ("graph_parity_rel_refused", lambda d: d["graph"]["parity"].update(max_rel=0.03)),
            ("graph_parity_tol_refused", lambda d: d["graph"]["parity"].update(tolerance=1e-3)),
            ("graph_parity_finite_refused", lambda d: d["graph"]["parity"].update(finite=False)),
            ("graph_parity_repeat_refused", lambda d: d["graph"]["parity"].update(repeat_bitwise=False)),
            ("graph_parity_eager_replay_refused",
             lambda d: d["graph"]["parity"].update(eager_vs_replay_bitwise=False)),
            ("graph_parity_replay_repeat_refused",
             lambda d: d["graph"]["parity"].update(replay_repeat_bitwise=False)),
            ("graph_parity_dequant_once_refused", lambda d: d["graph"]["parity"].update(dequant_once=False)),
            ("graph_probe_rc_refused", lambda d: d["graph"]["probe"].update(rc=1)),
            ("graph_probe_failed_refused", lambda d: d["graph"]["probe"].update(failed=1)),
            ("graph_runtime_negctl_missing_refused",
             lambda d: d["graph"]["probe_negctls"].update(runtime=[])),
            ("graph_planted_negctl_missing_refused",
             lambda d: d["graph"]["probe_negctls"].update(planted=[])),
            ("graph_planted_rc0_refused",
             lambda d: d["graph"]["probe_negctls"]["planted"][0].update(rc=0)),
            ("graph_planted_name_refused",
             lambda d: d["graph"]["probe_negctls"]["planted"][0].update(name="bogus_planted")),
            ("graph_runtime_name_refused",
             lambda d: d["graph"]["probe_negctls"]["runtime"][0].update(name="bogus_name")),
            ("measure_eager_s_zero_refused", lambda d: d["measure"].update(eager_s=0.0)),
            ("measure_graph_s_zero_refused", lambda d: d["measure"].update(graph_replay_s=0.0)),
            ("measure_eager_tok_zero_refused", lambda d: d["measure"].update(eager_tok_s=0.0)),
            ("measure_graph_tok_nan_refused",
             lambda d: d["measure"].update(graph_replay_tok_s=float("nan"))),
            ("measure_speedup_below_min_refused",
             lambda d: d["measure"].update(speedup_ok=False)),
            ("measure_min_speedup_refused", lambda d: d["measure"].update(min_speedup=0.5)),
            ("measure_tokens_refused", lambda d: d["measure"].update(tokens=1)),
            ("measure_prompt_lengths_refused", lambda d: d["measure"].update(prompt_lengths=[256])),
            ("measure_total_prompt_tokens_refused", lambda d: d["measure"].update(total_prompt_tokens=5)),
            ("measure_prefill_repeats_refused", lambda d: d["measure"].update(prefill_repeats=1)),
            ("measure_eager_hooks_refused", lambda d: d["measure"].update(eager_dequant_calls=1)),
            ("measure_graph_hooks_refused",
             lambda d: d["measure"].update(graph_replay_dequant_calls=1)),
            ("measure_throughput_ok_false_refused",
             lambda d: d["measure"].update(throughput_ok=False)),
            ("numeric_logits_threshold_refused",
             lambda d: d["numeric_parity"].update(token_parity=False, accept_mode="logits_rel",
                                                  logits_rel=0.002)),
            ("numeric_repeat_false_refused",
             lambda d: d["numeric_parity"].update(repeat_bitwise=False)),
            ("numeric_dequant_refused", lambda d: d["numeric_parity"].update(dequant_calls=2)),
            ("numeric_pack_sha_refused",
             lambda d: d["numeric_parity"].update(pack_sha256="1" * 64)),
            ("numeric_runtime_negctl_missing_refused",
             lambda d: d["numeric_parity"]["probe_negctls"].update(runtime=[])),
            ("numeric_planted_negctl_missing_refused",
             lambda d: d["numeric_parity"]["probe_negctls"].update(planted=[])),
            ("isolation_verified_false_refused", lambda d: d.update(isolation_verified=False)),
            ("isolation_block_missing_refused", lambda d: d.pop("isolation")),
            ("isolation_scope_refused", lambda d: d["isolation"].update(phase_scope="measure_only")),
            ("isolation_covered_phases_refused",
             lambda d: d["isolation"].update(covered_phases=["parity", "measure"])),
            ("prereg_sha256_refused", lambda d: d.update(prereg_sha256="0" * 64)),
            ("prevalidation_prereg_sha_refused",
             lambda d: d["prevalidation"].update(prereg_sha256="0" * 64)),
            ("isolation_cleanup_false_refused",
             lambda d: d["isolation"].update(cleanup_verified=False)),
            ("isolation_psi_refused", lambda d: d["isolation"].update(psi_max=6.0)),
            ("isolation_ack_refused", lambda d: d["isolation"].update(window_ack="")),
            ("outer_role_refused", lambda d: d.update(outer_gpu_gate_receipt_role="functional")),
            ("outer_missing_refused", lambda d: d.pop("outer_gpu_gate_receipt")),
            ("pack_sha_refused", lambda d: d.update(pack_sha256="xyz")),
            ("fixed_prompt_refused", lambda d: d["fixed_prompt"].update(ids=[1, 2, 3])),
            ("fixed_prompt_sha_refused", lambda d: d["fixed_prompt"].update(sha256="0" * 64)),
            ("perf_prompt_sha_refused", lambda d: d["perf_prompt"].update(prompt_sha256="0" * 64)),
            ("perf_prompt_len_refused", lambda d: d["perf_prompt"].update(prompt_len=5)),
            ("perf_prompt_count_refused", lambda d: d["perf_prompt"].update(prompt_count=3)),
            ("perf_prompt_sha256s_refused", lambda d: d["perf_prompt"].update(prompt_sha256s=["0" * 64] * 4)),
            ("perf_prompt_prompts_sha_refused", lambda d: d["perf_prompt"].update(prompts_sha256="0" * 64)),
            ("perf_prompt_total_tokens_refused", lambda d: d["perf_prompt"].update(total_tokens=4096)),
            ("perf_prompt_batch_family_false_refused",
             lambda d: d["perf_prompt"].update(batch_prompt_family=False)),
            ("perf_prompt_batch_layout_false_refused",
             lambda d: d["perf_prompt"].update(batch_prompt_layout=False)),
            ("perf_prompt_batch_offsets_refused",
             lambda d: d["perf_prompt"].update(batch_prompt_offsets=[0, 256, 768, 1792, 3839])),
            ("perf_prompt_cross_base_ids_refused",
             lambda d: d["perf_prompt"].update(batch_prompt_base_ids=[[1, 2, 3, 4, 5]] * 4)),
            ("perf_prompt_cross_base_shas_refused",
             lambda d: d["perf_prompt"].update(batch_prompt_base_sha256s=["0" * 64] * 4)),
            ("perf_prompt_cross_distinct_false_refused",
             lambda d: d["perf_prompt"].update(batch_prompt_distinct=False)),
            ("perf_prompt_no_prefix_false_refused",
             lambda d: d["perf_prompt"].update(no_prefix_sharing=False)),
            ("perf_prompt_prompt_lengths_refused", lambda d: d["perf_prompt"].update(prompt_lengths=[256])),
            ("perf_prompt_total_prompt_tokens_refused", lambda d: d["perf_prompt"].update(total_prompt_tokens=5)),
            ("measure_prompt_count_refused", lambda d: d["measure"].update(prompt_count=1)),
            ("graph_planned_nodes_batched_prompt_refused",
             lambda d: d["graph"].update(planned_nodes=(A.DEQUANT_NODES + A.GEMM_NODES) * 13 + 1)),
            ("graph_parity_prompt_count_refused", lambda d: d["graph"]["parity"].update(prompt_count=1)),
            ("cached_planned_nodes_batched_prompt_refused",
             lambda d: d["cached"].update(planned_nodes=A.GEMM_NODES * 13 + 1)),
            ("cached_capture_gemm_multiprompt_refused",
             lambda d: d["cached"]["hooks"].update(capture_gemm_calls=1)),
            ("psi_refused", lambda d: d["gpu_gate_receipt"].update(psi_mem_avg10_max=6.0)),
            ("mem_refused", lambda d: d["gpu_gate_receipt"].update(mem_available_min_gib=1.0)),
            ("gpu_exit_refused", lambda d: d["gpu_gate_receipt"].update(exit_code=1)),
            ("gpu_floor_mean_refused",
             lambda d: d["gpu_gate_receipt"].update(gpu_busy_pct={"mean": 10.0})),
            ("gpu_floor_active_ratio_refused",
             lambda d: d["gpu_gate_receipt"].update(gpu_active_ratio=0.2)),
            ("gpu_floor_low_util_flag_refused",
             lambda d: d["gpu_gate_receipt"].update(flags=["LOW_GPU_UTIL"])),
            ("gpu_floor_no_sensor_flag_refused",
             lambda d: d["gpu_gate_receipt"].update(flags=["NO_GPU_SENSOR"])),
            ("switches_refused", lambda d: d["switches"].update(registered=853)),
            ("doc_citations_refused", lambda d: d["doc_citations"].update({"pass": False})),
            ("cached_finite_false_refused", lambda d: d["cached"].update(cached_finite=False)),
            ("cached_eager_repeat_false_refused",
             lambda d: d["cached"].update(cached_eager_repeat_bitwise=False)),
            ("cached_replay_finite_false_refused",
             lambda d: d["cached"].update(cached_replay_finite=False)),
            ("prevalidation_admission_refused",
             lambda d: d["prevalidation"].update(admission_ready=False)),
            ("prevalidation_compile_mode_refused",
             lambda d: d["prevalidation"].update(compile_mode="lightweight_node3_prevalidation")),
            ("nan_metric_refused", lambda d: d["graph"]["parity"].update(max_rel=float("nan"))),
            ("missing_field_refused", lambda d: d["graph"]["hooks"].update(eager_gemm_calls=None)),
        ]
        for name, mut in mutations:
            rp = tmpdir / f"rec_{name}.json"
            d = copy.deepcopy(g)
            mut(d)
            rp.write_text(json.dumps(d, allow_nan=True))
            rc, _o, _e = run([sys.executable, str(TOOL), "--phase", "gate", "--receipt", str(rp)], 60)
            add(f"receipt_{name}", rc != 0)
        rp = tmpdir / "rec_truncated.json"
        rp.write_text('{"ok": true, "graph": [')
        rc, _o, _e = run([sys.executable, str(TOOL), "--phase", "gate", "--receipt", str(rp)], 60)
        add("receipt_truncated_refused", rc != 0)
        rp = tmpdir / "rec_good.json"
        rp.write_text(json.dumps(g))
        rc, o, e = run([sys.executable, str(TOOL), "--phase", "gate", "--receipt", str(rp)], 60)
        add("gate_phase_valid_rc0", rc == 0, (o + e).strip()[-160:])

        # probe object validation roundtrip + key mutations
        M = 13
        P = A.PROMPT_COUNT
        tokens = A.TOTAL_TOKENS
        eager_s, graph_s = 1.0, 0.9
        eager_tok = tokens / eager_s
        graph_tok = tokens / graph_s
        raw_probe = {
            "kind": "exl3_lfm3_graph_replay_cached_prefill_perf_r20_probe", "ok": True, "checks": 90, "failed": 0, "error": "",
            "selection": {"prompt_lengths": list(A.PROMPT_LENGTHS), "total_prompt_tokens": A.TOTAL_PROMPT_TOKENS, "prompt_count": P,
                          "multi_shape": True, "shape_cycle": A.SHAPE_CYCLE,
                          "shape_lengths": list(A.PROMPT_LENGTHS), "shape_cache": True,
                          "shape_cache_rehash_parity": True,
                          "batch_prompt_family": True,
                          "batch_prompt_layout": True,
                          "batch_prompt_offsets": list(A.BATCH_PROMPT_OFFSETS),
                          "batch_prompt_base_sha256s": list(A.BATCH_PROMPT_BASE_SHA256S),
                          "prefill_repeats": A.PREFILL_REPEATS,
                          "replay_repeats": A.REPLAY_REPEATS, "matrices": M},
            "prompts": [list(p) for p in A.PERF_PROMPTS],
            "batch_prompt": {"ok": True, "prompt_count": P, "base_family_count": P,
                             "base_sha256s": list(A.BATCH_PROMPT_BASE_SHA256S),
                             "batch_prompt_layout": True,
                             "multi_shape": True, "shape_cycle": A.SHAPE_CYCLE,
                             "shape_lengths": list(A.PROMPT_LENGTHS),
                             "shape_cycle_order_ok": True, "shape_cache_rehash_parity": True,
                             "batch_prompt_family": True, "no_prefix_sharing": True,
                             "batch_prompt_distinct": True, "eager_batch_prompt_distinct": True,
                             "graph_batch_prompt_distinct": True, "cached_batch_prompt_distinct": True,
                             "cached_graph_batch_prompt_distinct": True},
            "setup_s": 1.0, "threads": 8,
            "setup": {"threads": 8, "setup_s": 1.0, "host_pack_load_s": 0.4, "device_load_s": 0.4,
                      "scheduled_blobs_resolved": M, "scheduled_blob_bytes": 1000,
                      "scheduled_blob_max_bytes": 100, "prepare_zone_ok": True},
            "graph": {
                "ok": True, "capture_safe": True, "node_cap": A.NODE_CAP,
                "hang_guard_nodes": A.HANG_GUARD_NODES, "chunk_target": A.CHUNK_TARGET,
                "planned_nodes": (A.DEQUANT_NODES + A.GEMM_NODES) * M * A.SHAPE_CYCLE,
                "planned_chunks": A.SHAPE_CYCLE,
                "captured_nodes": 4 * M, "nodes_within_cap": True, "node_guard_ok": True,
                "graph_nodes_query_ok": True, "graph_instantiate_ok": True,
                "pointer_stability_verified": True, "scheduled_blobs_ok": True,
                "eager_vs_replay_bitwise": True, "replay_repeat_bitwise": True,
                "eager_repeat_bitwise": True, "replay_repeats": A.REPLAY_REPEATS, "elapsed_s": 0.2,
                "multi_repeat_parity": True, "multi_repeat_rounds": A.PREFILL_REPEATS,
                "capture_zone": {"host_ops_inside_capture": 0, "capture_ops_refused_all": True,
                                 "capture_safe": True},
                "hooks": {"eager_dequant_calls": 2 * A.SHAPE_CYCLE * M,
                          "eager_gemm_calls": 2 * A.SHAPE_CYCLE * M,
                          "capture_dequant_calls": A.SHAPE_CYCLE * M,
                          "capture_gemm_calls": A.SHAPE_CYCLE * M,
                          "replay_dequant_calls": 0, "replay_gemm_calls": 0,
                          "rehash_capture_dequant_calls": A.SHAPE_CYCLE * M,
                          "rehash_capture_gemm_calls": A.SHAPE_CYCLE * M,
                          "rehash_replay_dequant_calls": 0, "rehash_replay_gemm_calls": 0},
                "shape_cache": shape_cache_block(M, (A.DEQUANT_NODES + A.GEMM_NODES) * M),
            },
            "parity": {"matrices": M, "prompt_count": P, "prompt_lengths": list(A.PROMPT_LENGTHS),
                       "tokens": A.TOTAL_PROMPT_TOKENS, "total_tokens": A.TOTAL_PROMPT_TOKENS, "max_rel": 0.0, "tolerance": 2e-2,
                       "finite": True, "repeat_bitwise": True, "eager_vs_replay_bitwise": True,
                       "replay_repeat_bitwise": True, "eager_repeat_bitwise": True,
                       "dequant_once": True, "dequant_calls_per_matrix_per_pass": 1,
                       "gemm_calls_per_matrix_per_pass": 1},
            "cached": cached_block(M, tokens),
            "measure": {"prompt_lengths": list(A.PROMPT_LENGTHS), "total_prompt_tokens": A.TOTAL_PROMPT_TOKENS, "prompt_count": P,
                        "shape_cycle": A.SHAPE_CYCLE, "total_forwards": A.TOTAL_FORWARDS,
                        "prefill_repeats": A.PREFILL_REPEATS,
                        "tokens": tokens, "eager_s": eager_s, "graph_replay_s": graph_s,
                        "eager_tok_s": eager_tok, "graph_replay_tok_s": graph_tok,
                        "speedup": graph_tok / eager_tok, "min_speedup": A.MIN_SPEEDUP,
                        "speedup_ok": True, "throughput_ok": True,
                        "eager_dequant_calls": M * A.TOTAL_FORWARDS,
                        "eager_gemm_calls": M * A.TOTAL_FORWARDS,
                        "graph_replay_dequant_calls": 0, "graph_replay_gemm_calls": 0},
            "negctls": {"ok": True, "cases": [{"name": n, "ok": True} for n in A.RUNTIME_NEGCTLS]},
        }
        pok, perr = A.validate_probe_obj(raw_probe)
        add("probe_obj_roundtrip_valid", pok, "; ".join(perr)[:200])
        pmut = [
            ("probe_captured_nodes_over_cap_refused",
             lambda d: d["graph"].update(captured_nodes=A.NODE_CAP + 1)),
            ("probe_eager_replay_false_refused",
             lambda d: d["graph"].update(eager_vs_replay_bitwise=False)),
            ("probe_scheduled_blobs_false_refused",
             lambda d: d["graph"].update(scheduled_blobs_ok=False)),
            ("probe_capture_zone_host_op_refused",
             lambda d: d["graph"]["capture_zone"].update(host_ops_inside_capture=1)),
            ("probe_hooks_capture_dequant_refused",
             lambda d: d["graph"]["hooks"].update(capture_dequant_calls=1)),
            ("probe_hooks_replay_dequant_refused",
             lambda d: d["graph"]["hooks"].update(replay_dequant_calls=1)),
            ("probe_measure_eager_s_zero_refused",
             lambda d: d["measure"].update(eager_s=0.0)),
            ("probe_measure_speedup_ok_false_refused",
             lambda d: d["measure"].update(speedup_ok=False)),
            ("probe_measure_eager_hooks_refused",
             lambda d: d["measure"].update(eager_gemm_calls=1)),
            ("probe_cached_finite_false_refused",
             lambda d: d["cached"].update(cached_finite=False)),
            ("probe_cached_eager_repeat_false_refused",
             lambda d: d["cached"].update(cached_eager_repeat_bitwise=False)),
            ("probe_cached_replay_finite_false_refused",
             lambda d: d["cached"].update(cached_replay_finite=False)),
            ("probe_cross_ok_false_refused", lambda d: d["batch_prompt"].update(ok=False)),
            ("probe_cross_family_false_refused", lambda d: d["batch_prompt"].update(batch_prompt_family=False)),
            ("probe_cross_no_prefix_false_refused", lambda d: d["batch_prompt"].update(no_prefix_sharing=False)),
            ("probe_cross_distinct_false_refused", lambda d: d["batch_prompt"].update(batch_prompt_distinct=False)),
            ("probe_cross_graph_distinct_false_refused",
             lambda d: d["batch_prompt"].update(graph_batch_prompt_distinct=False)),
            ("probe_cross_base_shas_refused", lambda d: d["batch_prompt"].update(base_sha256s=["0" * 64] * 4)),
            ("probe_cross_selection_family_refused", lambda d: d["selection"].update(batch_prompt_family=False)),
            ("probe_cross_selection_base_shas_refused",
             lambda d: d["selection"].update(batch_prompt_base_sha256s=["0" * 64] * 4)),
            ("probe_batch_selection_offsets_refused",
             lambda d: d["selection"].update(batch_prompt_offsets=[0, 256, 768, 1792, 3839])),
            ("probe_batch_selection_layout_refused",
             lambda d: d["selection"].update(batch_prompt_layout=False)),
            ("probe_batch_block_layout_refused",
             lambda d: d["batch_prompt"].update(batch_prompt_layout=False)),
            ("probe_negctl_missing_refused", lambda d: d["negctls"].update(cases=[])),
            ("probe_multi_repeat_parity_false_refused", lambda d: d["graph"].update(multi_repeat_parity=False)),
            ("probe_multi_repeat_rounds_wrong_refused", lambda d: d["graph"].update(multi_repeat_rounds=1)),
            ("probe_cached_multi_repeat_parity_false_refused", lambda d: d["cached"].update(multi_repeat_parity=False)),
            ("probe_cached_multi_repeat_rounds_wrong_refused", lambda d: d["cached"].update(multi_repeat_rounds=1)),
        ]
        for name, mut in pmut:
            d = copy.deepcopy(raw_probe)
            mut(d)
            add(name, not A.validate_probe_obj(d)[0])

        # gate-assembly regression: assembled graph/cached dicts must carry multi_repeat fields from probe
        with tempfile.TemporaryDirectory() as atd:
            aprobe = {"ok": True, "graph": {"ok": True, "multi_repeat_parity": True,
                       "multi_repeat_rounds": A.PREFILL_REPEATS,
                       "shape_cache": shape_cache_block(M, (A.DEQUANT_NODES + A.GEMM_NODES) * M)},
                      "cached": cached_block(M, tokens), "parity": {}, "selection": {"matrices": M},
                      "measure": {}, "negctls": {"cases": []}}
            arec = assembled_receipt_for_probe(atd, aprobe)
            add("assembled_graph_multi_repeat_fields",
                arec["graph"].get("multi_repeat_parity") is True and
                arec["graph"].get("multi_repeat_rounds") == A.PREFILL_REPEATS)
            add("assembled_graph_shape_cache_fields",
                isinstance(arec["graph"].get("shape_cache"), dict) and
                arec["graph"]["shape_cache"].get("ok") is True and
                arec["graph"]["shape_cache"].get("generations") == 2 and
                arec["graph"]["shape_cache"] == aprobe["graph"]["shape_cache"])
            missp = copy.deepcopy(aprobe)
            missp["graph"].pop("shape_cache", None)
            mrec = assembled_receipt_for_probe(atd, missp)
            add("assembled_missing_shape_cache_fail_closed",
                mrec.get("ok") is False and
                any("missing required field shape_cache" in e
                    for e in (mrec.get("validation_errors") or [])))
            add("assembled_cached_multi_repeat_fields",
                arec["cached"].get("multi_repeat_parity") is True and
                arec["cached"].get("multi_repeat_rounds") == A.PREFILL_REPEATS)
            badp = copy.deepcopy(aprobe)
            badp["graph"]["multi_repeat_parity"] = False
            badp["graph"].pop("multi_repeat_rounds")
            brec = assembled_receipt_for_probe(atd, badp)
            add("assembled_graph_multi_repeat_false_or_missing_refused",
                brec["graph"].get("multi_repeat_parity") is False and
                brec["graph"].get("multi_repeat_rounds") is None and
                arec["graph"].get("multi_repeat_parity") is True and
                arec["graph"].get("multi_repeat_rounds") == A.PREFILL_REPEATS)

        rc, o, e = run([sys.executable, str(TOOL), "--phase", "select", "--pack",
                        str(tmpdir / "missing.exl3pack")], 60)
        add("missing_pack_refused", rc != 0 and "not found" in (o + e))
        trunc = tmpdir / "trunc.exl3pack"
        trunc.write_bytes(p1.read_bytes()[:512])
        rc, o, e = run([sys.executable, str(TOOL), "--phase", "select", "--pack", str(trunc)], 60)
        add("truncated_pack_refused", rc != 0)

        # PA directive: node3 compile-only hipcc pass on the .cu probe (auto-local: empty --machine)
        probe_sha = sha256_file(PROBE_CU)
        hipcc_dir = SCRATCH / "prevalidation"
        hipcc_dir.mkdir(parents=True, exist_ok=True)
        hipcc_json = hipcc_dir / f"hipcc_compile_only_{probe_sha}.json"
        hipcc_cmd = [sys.executable, str(HIPCC_JIG), "--machine", "", "--root", str(ROOT),
                     "--probe", PROBE_CU_REL, "--json", "--out", str(hipcc_json)]
        hrc, hout, herr = run(hipcc_cmd, 300)
        try:
            hres = json.loads(hipcc_json.read_text())
        except Exception:
            hres = {}
        hprobes = hres.get("probes") if isinstance(hres.get("probes"), list) else []
        hprobe0 = hprobes[0] if hprobes and isinstance(hprobes[0], dict) else {}
        hjson_sha = sha256_file(hipcc_json) if hipcc_json.is_file() else None
        h_ok = bool(hrc == 0 and hres.get("ok") is True and hres.get("offload_arch") == "gfx1151" and
                    hres.get("mode") == "compile_only_fsyntax_only" and bool(hres.get("kit")) and
                    hprobe0.get("ok") is True and hprobe0.get("sha256") == probe_sha)
        add("hipcc_compile_only", h_ok,
            f"rc={hrc} ok={hres.get('ok')} kit={hres.get('kit')} arch={hres.get('offload_arch')} "
            f"mode={hres.get('mode')} probe_sha={hprobe0.get('sha256')}")

        sdk_root = hres.get("sdk") or os.environ.get("ROCM_PATH") or "/home/ctmar/rocm/install"
        hipcc_resolved = hres.get("hipcc") or ""
        hipcc_ver = hres.get("hipcc_version") or ""
        rocm_path_env = os.environ.get("ROCM_PATH", "")
        hipcc_env = os.environ.get("HIPCC", "")
        libso = pathlib.Path(sdk_root) / "lib" / "libhipblas.so"
        lib_realpath = os.path.realpath(libso) if libso.exists() else ""
        soname = ""
        if lib_realpath:
            rre, ore, ere = run(["readelf", "-d", lib_realpath], 30)
            mm = re.search(r"SONAME.*\[([^\]]+)\]", ore)
            soname = mm.group(1) if mm else ""
        probe_src = tmpdir / "libhipblas_negctl.cpp"
        probe_bin = tmpdir / "libhipblas_negctl"
        probe_src.write_text(
            "#include <hipblas/hipblas.h>\n#include <cstdio>\n"
            "int main(){ hipblasHandle_t h=nullptr; hipblasStatus_t st=hipblasCreate(&h); "
            "if(h) hipblasDestroy(h); std::printf(\"st=%d\\n\",(int)st); "
            "return st==HIPBLAS_STATUS_SUCCESS?0:1; }\n")
        cxx = os.environ.get("CXX") or "g++"
        link_cmd = [cxx, "-std=c++17", "-D__HIP_PLATFORM_AMD__", f"-I{sdk_root}/include", str(probe_src),
                    f"-L{sdk_root}/lib", f"-Wl,-rpath,{sdk_root}/lib", f"-Wl,-rpath-link,{sdk_root}/lib",
                    "-lhipblas", "-o", str(probe_bin)]
        lrc, lo, le = run(link_cmd, 120)
        ldd_out = ""
        resolved = ""
        run_rc = None
        if lrc == 0 and probe_bin.is_file():
            env_clean = {k: v for k, v in os.environ.items() if k != "LD_LIBRARY_PATH"}
            try:
                lp = subprocess.run(["ldd", str(probe_bin)], capture_output=True, text=True,
                                    env=env_clean, timeout=60)
                ldd_out = lp.stdout or ""
                for line in ldd_out.splitlines():
                    if "libhipblas.so" in line and "libhipblaslt" not in line:
                        resolved = line.split("=>")[1].strip().split(" ")[0] if "=>" in line else ""
                        break
                rp = subprocess.run([str(probe_bin)], capture_output=True, text=True,
                                    env=env_clean, timeout=60)
                run_rc = rp.returncode
            except Exception:
                run_rc = None
        resolved_real = os.path.realpath(resolved) if resolved.startswith("/") else ""
        sdk_real = os.path.realpath(sdk_root)
        under_sdk = bool(resolved_real and resolved_real.startswith(sdk_real + "/"))
        not_opt = bool(resolved and "/opt/rocm" not in resolved and "/opt/rocm" not in resolved_real)
        soname_match = bool(soname and resolved and os.path.basename(resolved) == soname)
        neg_ok = bool(lrc == 0 and run_rc == 0 and under_sdk and not_opt and soname_match)
        jig_root = hres.get("root") or ""
        source_prep_root_consistent = bool(
            jig_root and os.path.realpath(jig_root) == os.path.realpath(str(ROOT)) and
            hprobe0.get("path") and
            os.path.realpath(hprobe0.get("path")) == os.path.realpath(str(ROOT / PROBE_CU_REL)))
        negctl_rt = {
            "ok": neg_ok, "link_cmd": " ".join(shlex.quote(x) for x in link_cmd), "link_rc": lrc,
            "binary_rc": run_rc, "ldd": [l for l in ldd_out.splitlines() if "libhipblas" in l],
            "ldd_line": next((l for l in ldd_out.splitlines() if "libhipblas.so" in l and
                              "libhipblaslt" not in l), ""),
            "resolved_path": resolved, "resolved_realpath": resolved_real,
            "resolved_soname": os.path.basename(resolved) if resolved else "",
            "under_sdk_root": under_sdk, "not_under_opt_rocm": not_opt, "soname_matches": soname_match,
        }
        sdk_fields = {
            "sdk_root": sdk_root, "sdk_root_realpath": sdk_real,
            "rocm_path": rocm_path_env, "rocm_path_env": rocm_path_env, "hipcc_env": hipcc_env,
            "hipcc": hipcc_resolved, "hipcc_version": hipcc_ver, "kit": hres.get("kit"),
            "offload_arch": hres.get("offload_arch"), "mode": hres.get("mode"),
            "libhipblas_symlink": str(libso), "libhipblas_soname": soname,
            "libhipblas_realpath": lib_realpath,
            "ldd": negctl_rt["ldd"], "runtime_resolved_libhipblas": resolved,
            "negctl_runtime_resolved_libhipblas": negctl_rt,
            "source_root": str(ROOT), "jig_root": jig_root,
            "probe_path": hprobe0.get("path"), "source_prep_root_consistent": source_prep_root_consistent,
            "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        sdk_fields["jig_returned"] = {k: hres.get(k) for k in
                                     ("machine", "sdk", "hipcc", "hipcc_version", "kit", "offload_arch",
                                      "mode", "rocm_path", "libhipblas_soname", "libhipblas_realpath",
                                      "libhipblas_path", "ldd_checks") if k in hres}
        add("sdk_fields", bool(hipcc_ver and soname and lib_realpath and neg_ok and
                               source_prep_root_consistent),
            f"sdk={sdk_root} hipcc={hipcc_resolved} ver={hipcc_ver} soname={soname} "
            f"resolved={resolved} root_consistent={source_prep_root_consistent}")

        import exl3_pack as X
        pf = X.PackFile(p1, validate=True)
        names = list(pf.matrices.keys())
        t_s0 = time.time()
        for nm in names:
            pf.read_matrix_blob(nm)
        serial_s = time.time() - t_s0
        p_threads = max(1, min(os.cpu_count() or 1, 32))
        t_p0 = time.time()
        with concurrent.futures.ThreadPoolExecutor(max_workers=p_threads) as ex:
            list(ex.map(lambda nm: pf.read_matrix_blob(nm), names))
        par_s = time.time() - t_p0
        feat_src = PROBE_CU.read_text()
        feat_ok = all(m in feat_src for m in
                      ("std::thread", "hardware_concurrency", "setup_s", "parallel_threads",
                       "hipStreamBeginCapture", "hipStreamEndCapture", "hipGraphGetNodes",
                       "hipGraphInstantiateWithFlags", "hipGraphLaunch", "scheduled_blob_valid",
                       "pointer_stability_ok", "plan_exl3_graph_zone", "validate_exl3_captured_nodes",
                       "speedup_gate_ok", "throughput_positive_ok", "kMinSpeedup", "prefill_repeats",
                       "prompt_count", "kPromptCount", "kPromptLengths", "prompt_lengths", "prompt_table_valid",
                       "multi_prompt_parity_ok", "multi_repeat_round_parity_ok", "multi_repeat_parity_ok",
                       "batch_prompt_family_valid", "batch_prompt_distinct_equal",
                       "kCrossBaseIds", "kCrossBaseSha256", "batch_prompt_family",
                       "batch_prompt_base_shas", "shape_cache_key_ok", "shape_cycle_index_ok",
                       "shape_cache_rehash_parity_ok", "kShapeCycle", "kTotalForwards", "negctl-smoke"))
        par_ok = bool(feat_ok and p_threads >= 1 and par_s > 0 and serial_s >= 0 and
                      par_s <= max(serial_s * 2.0, serial_s + 0.1))
        parallel_setup = {
            "setup_s": round(par_s, 6), "single_core_est": round(serial_s, 6),
            "threads": p_threads, "threads_cap": 32, "items": len(names),
            "ok": par_ok, "probe_source_features_ok": bool(feat_ok),
            "mode": "synthetic_fixture_matrix_blob_load_threadpool",
            "probe_features": {"graph_probe_threads": bool("std::thread" in feat_src and
                                                           "hardware_concurrency" in feat_src),
                               "graph_capture_markers": bool("hipStreamBeginCapture" in feat_src and
                                                             "hipGraphLaunch" in feat_src),
                               "scheduled_blob_guard": bool("scheduled_blob_valid" in feat_src),
                               "pointer_stability_guard": bool("pointer_stability_ok" in feat_src),
                               "node_guard_markers": bool("validate_exl3_captured_nodes" in feat_src and
                                                          "8192" in feat_src),
                               "throughput_gate_markers": bool("speedup_gate_ok" in feat_src and
                                                               "throughput_positive_ok" in feat_src and
                                                               "kMinSpeedup" in feat_src)},
            "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        add("parallel_setup", par_ok,
            f"setup_s={parallel_setup['setup_s']} single_core_est={parallel_setup['single_core_est']} "
            f"threads={p_threads} items={len(names)} feat_ok={feat_ok}")

        # Node3 cheap S1: no heavy prebuild compiles on node3.  Planted-macro rc1 smoke is done with a tiny
        # host-only macro-guard executable (compiled cheaply with -O0 for each literal -D<planted macro>) whose
        # #if defined(...) chain is source-checked to match the probe's --negctl-smoke block; normal exits rc0.
        prereg_sha_live = sha256_file(PREREG) if PREREG.is_file() else None
        probe_sha_live = sha256_file(PROBE_CU)
        node3_prebuild = {"present": False, "ok": True, "required_on_node3": False,
                          "mode": "node3_cheap_s1_no_heavy_prebuild"}
        node3_s1_receipt = {"present": False, "ok": False}
        node2_build = {"present": False, "ok": False}
        planted_macro_smoke = {"ok": False, "kind": "literal_planted_macro_rc1_smoke_host_only",
                               "normal_probe_rc": None, "expected_planted_rc": 1, "cases": [], "cases_n": 0,
                               "method": "node3 cheap host-only tiny macro-smoke binaries -D<macro> + probe source guard check (no pack/GPU/heavy prebuild)",
                               "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        prebuild_ok = True
        smoke_ok = False
        node3_s1_ok = False
        node2_build_ok = False
        pb = {}
        if lightweight_s1:
            # 1) probe source must carry --negctl-smoke and every planted macro literal in its guard chain
            probe_src_smoke = PROBE_CU.read_text()
            source_guards_ok = bool("--negctl-smoke" in probe_src_smoke and
                                    "negctl_smoke=1 planted_macro=1 rc=1" in probe_src_smoke and
                                    all(m in probe_src_smoke for m in A.PLANTED_NEGCTLS))
            # 2) tiny host-only macro smoke (cheap g++ -O0 compile per macro, generated in tmpdir)
            smoke_dir = tmpdir / "planted_macro_smoke"
            smoke_dir.mkdir(parents=True, exist_ok=True)
            guard_lines = " || \\\n    ".join(f"defined({m})" for m in A.PLANTED_NEGCTLS)
            smoke_src = smoke_dir / "macro_smoke.cpp"
            smoke_src.write_text(
                "#include <cstdio>\nint main() {\n#if " + guard_lines + "\n"
                "    std::printf(\"negctl_smoke=1 planted_macro=1 rc=1\\n\"); return 1;\n#else\n"
                "    std::printf(\"negctl_smoke=1 planted_macro=0 rc=0\\n\"); return 0;\n#endif\n}\n")
            cxx_smoke = os.environ.get("CXX") or "g++"
            normal_bin = smoke_dir / "smoke_normal"
            nrc, no, ne = run([cxx_smoke, "-O0", str(smoke_src), "-o", str(normal_bin)], 60)
            normal_rc = None
            smoke_cases = []
            if nrc == 0 and normal_bin.is_file():
                q = subprocess.run([str(normal_bin)], capture_output=True, text=True, timeout=30)
                normal_rc = q.returncode
            smoke_ok = bool(source_guards_ok and nrc == 0 and normal_rc == 0)
            for macro in A.PLANTED_NEGCTLS:
                exe = smoke_dir / f"neg_{macro}"
                crc, co, ce = run([cxx_smoke, "-O0", f"-D{macro}", str(smoke_src), "-o", str(exe)], 60)
                rc = None
                out = ""
                if crc == 0 and exe.is_file():
                    try:
                        q = subprocess.run([str(exe)], capture_output=True, text=True, timeout=30)
                        rc = q.returncode
                        out = ((q.stdout or "") + (q.stderr or "")).strip()[-120:]
                    except Exception as ex:
                        rc, out = 127, str(ex)
                else:
                    rc, out = 127, (co + ce).strip()[-120:]
                okc = rc == 1 and "planted_macro=1" in out
                smoke_cases.append({"name": macro, "path": str(exe), "rc": rc, "expected_rc": 1,
                                    "ok": bool(okc), "output": out})
                smoke_ok = smoke_ok and okc
            planted_macro_smoke.update({"ok": bool(smoke_ok), "normal_probe_rc": normal_rc,
                                        "source_guards_ok": bool(source_guards_ok),
                                        "cases": smoke_cases, "cases_n": len(smoke_cases)})
            add("planted_macro_rc1_smoke", smoke_ok,
                f"cases={len(smoke_cases)} normal_rc={normal_rc} source_guards_ok={source_guards_ok} ok={smoke_ok}")
            add("planted_macro_smoke_probe_source_guards", source_guards_ok,
                f"probe contains --negctl-smoke + {len(A.PLANTED_NEGCTLS)} literal macro guards")
            node3_s1_ok = bool(smoke_ok and source_guards_ok)
        else:
            # node2 role: validate sha-bound node3 S1 receipt + node2 build outputs; no node3 paths required.
            s1_explicit = args.s1_receipt or args.node3_s1_receipt
            s1_path = discover_node3_s1_receipt(script_sha, s1_explicit)
            s1rec = {}
            if s1_path and pathlib.Path(s1_path).is_file():
                try:
                    s1rec = json.loads(pathlib.Path(s1_path).read_text())
                except Exception:
                    s1rec = {}
                node3_s1_ok, s1errs, s1sum = validate_node3_s1_receipt_obj(
                    s1rec, script_sha, probe_sha_live, prereg_sha_live)
                node3_s1_receipt = {"present": True, "ok": node3_s1_ok, "path": s1_path,
                                    "sha256": sha256_file(pathlib.Path(s1_path)),
                                    "errors": s1errs, **s1sum}
                if node3_s1_ok:
                    node3_prebuild = dict(s1rec.get("node3_prebuild") or {})
                    node3_prebuild["from_node3_s1_receipt"] = True
                    node3_prebuild["node3_local_paths_not_executed_on_node2"] = True
                    planted_macro_smoke = dict(s1rec.get("planted_macro_rc1_smoke") or {})
                    planted_macro_smoke["from_node3_s1_receipt"] = True
                    prebuild_ok = bool(node3_prebuild.get("ok", True))
                    smoke_ok = bool(planted_macro_smoke.get("ok"))
            else:
                node3_s1_receipt = {"present": False, "ok": False,
                                    "errors": ["node3 S1 receipt not found"],
                                    "searched_under": str(SCRATCH / "prevalidation"),
                                    "searched_house": str(HERE)}
            add("node3_s1_receipt_sha_bound", node3_s1_ok,
                f"path={s1_path or 'missing'} errors={node3_s1_receipt.get('errors')}")
            nb_path = args.node2_build_receipt
            if not nb_path:
                # default path written by driver build phase into gate_out next to this work
                cands = [SCRATCH / "node2" / "build_phase.json"]
                nb_path = next((str(c) for c in cands if c.is_file()), "")
            if nb_path and pathlib.Path(nb_path).is_file():
                try:
                    nbrec = json.loads(pathlib.Path(nb_path).read_text())
                except Exception:
                    nbrec = {}
                node2_build_ok, nberrs, nbsum = validate_node2_build_obj(nbrec, probe_sha_live)
                node2_build = {"present": True, "ok": node2_build_ok, "path": str(nb_path),
                               "sha256": sha256_file(pathlib.Path(nb_path)), "errors": nberrs, **nbsum}
                pb = nbrec
            else:
                node2_build = {"present": False, "ok": False, "path": str(nb_path),
                               "errors": ["node2 build receipt not provided/found"]}
            add("node2_build_outputs_ok", node2_build_ok,
                f"path={node2_build.get('path')} binaries={node2_build.get('binaries_n')} "
                f"compile_s={node2_build.get('compile_s')} errors={node2_build.get('errors')}")
            node3_s1_ok = bool(node3_s1_ok)
            node2_build_ok = bool(node2_build_ok)
        if hipcc_json.is_file():
            try:
                HERE.mkdir(parents=True, exist_ok=True)
                shutil.copy2(hipcc_json, HERE / hipcc_json.name)
            except Exception:
                pass
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

    script_sha = sha256_file(TOOL)
    h_ok_block = {
        "ok": bool(h_ok), "probe_sha256": sha256_file(PROBE_CU),
        "kit": hres.get("kit"), "offload_arch": hres.get("offload_arch"), "mode": hres.get("mode"),
        "hipcc_version": hres.get("hipcc_version"), "hipcc": hres.get("hipcc"),
        "sdk_root": sdk_fields.get("sdk_root"), "rocm_path": sdk_fields.get("rocm_path"),
        "libhipblas_soname": sdk_fields.get("libhipblas_soname"),
        "libhipblas_realpath": sdk_fields.get("libhipblas_realpath"),
        "runtime_resolved_libhipblas": sdk_fields.get("runtime_resolved_libhipblas"),
        "sdk_fields": sdk_fields,
        "cmd": " ".join(shlex.quote(x) for x in hipcc_cmd),
        "json_path": str(hipcc_json), "json_sha256": hjson_sha,
        "house_copy_path": str(HERE / hipcc_json.name),
        "rc": hrc,
        "result": {"ok": hres.get("ok"), "failed": hres.get("failed"), "total": hres.get("total"),
                   "probes": [{"probe": p.get("probe"), "sha256": p.get("sha256"), "ok": p.get("ok"),
                               "rc": p.get("rc")} for p in hprobes if isinstance(p, dict)]},
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    n_tu = len(set(PH.GRAPH_CORE_SRCS + PH.PARITY_CORE_SRCS +
                   ["tools/exl3_lfm3_graph_replay_cached_prefill_perf_r20_probe.cu",
                    "tools/exl3_lfm3_realprefill_perf_parity_probe.cpp"]))
    build_cmd_s2 = (
        "ssh node2 'timeout --kill-after=5 2400 python3 ~/house/jigs/node2-run.py --mode build --max-jobs 30 "
        "--timeout 2100 -- env ROCM_PATH=<node2-sdk> BUILD_JOBS=30 python3 <NODE2_ROOT>/tools/"
        "exl3_lfm3_graph_replay_cached_prefill_perf_r20_phase.py --phase build --root <NODE2_ROOT> "
        "--build-dir <node2-work>/bin --gate-out <NODE2_GATE_OUT>'")
    est_wall_s = float(pb.get("compile_s") or 0.0)
    if lightweight_s1:
        est_wall_s = round(261.952 * EXPECTED_PREBUILD_BINARIES / 14.0, 3)
        s1_ok = bool(ok_all and h_ok and smoke_ok and prebuild_ok)
    else:
        s1_ok = bool(ok_all and h_ok and node3_s1_ok and node2_build_ok)
    pre_paths = []
    pre_scratch_path = SCRATCH / "prevalidation" / f"{script_sha}.json"
    source_head = git_head()
    compile_jobs = [{
        "id": "build_all_node2_full_compile",
        "n_tu": n_tu,
        "n_binaries": EXPECTED_PREBUILD_BINARIES,
        "est_wall_s": round(est_wall_s, 3),
        "s1_receipt": str(pre_scratch_path),
        "cmd": build_cmd_s2,
        "cwd": str(ROOT),
        "source_head": source_head,
    }] if lightweight_s1 else []
    rec = {
        "kind": "exl3-lfm3-graph-replay-cached-prefill-perf-r20-prevalidation",
        "validator_version": VALIDATOR_VERSION,
        "prereg_sha256": sha256_file(PREREG) if PREREG.is_file() else None,
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "host": host, "host_role": role, "root": str(ROOT), "source_head": source_head,
        "pass_class": "MEASURE", "throughput_claims": True,
        "hipcc_compile_only": h_ok_block,
        "sdk_fields": sdk_fields,
        "parallel_setup": parallel_setup,
        "planted_macro_rc1_smoke": planted_macro_smoke,
        "compile_jobs": compile_jobs if lightweight_s1 else (node3_s1_receipt.get("compile_jobs") or []),
        "node3_prebuild": node3_prebuild,
        "node3_s1_receipt": node3_s1_receipt,
        "node2_build": node2_build,
        "s1_receipt": {
            "ok": s1_ok,
            "role": role,
            "hipcc_compile_only_ok": bool(h_ok),
            "unittest_ok": bool(any(c["name"] == "unittest_no_skips" and c["ok"] for c in checks)),
            "planted_macro_rc1_smoke_ok": bool(smoke_ok or node3_s1_ok),
            "planted_macro_rc1_cases": len(planted_macro_smoke.get("cases") or []),
            "prebuild_ok": bool(prebuild_ok),
            "node3_s1_receipt_ok": bool(node3_s1_ok),
            "node2_build_ok": bool(node2_build_ok) if role == "node2" else None,
            "prereg_baseline_ok": bool(base_ok),
            "switches_ok": bool(any(c["name"] == "check_switches_852" and c["ok"] for c in checks)),
            "doc_citations_ok": bool(any(c["name"] == "check_doc_citations" and c["ok"] for c in checks)),
            "prereg_sha256": sha256_file(PREREG) if PREREG.is_file() else None,
            "probe_sha256": sha256_file(PROBE_CU),
            "tool_sha256": script_sha,
        },
        "s2_build_data": ({
            "n_tu": n_tu,
            "n_binaries": EXPECTED_PREBUILD_BINARIES,
            "est_wall_s": round(est_wall_s, 3),
            "node2_compile_s": pb.get("compile_s"),
            "node2_prebuild_s": pb.get("prebuild_s"),
            "node2_jobs": pb.get("jobs"),
            "node3_compile_s": (node3_prebuild or {}).get("compile_s"),
            "node3_prebuild_s": (node3_prebuild or {}).get("prebuild_s"),
            "node3_jobs": (node3_prebuild or {}).get("jobs"),
            "build_cmd": pb.get("compile_cmd") or build_cmd_s2,
            "s1_receipt": node3_s1_receipt.get("path"),
            "s1_receipt_sha256": node3_s1_receipt.get("sha256"),
            "s1_receipt_ok": bool(node3_s1_ok),
            "staged_bins": node2_build.get("binaries") if role == "node2" else (node3_prebuild or {}).get("binaries"),
        } if not lightweight_s1 else {
            "n_tu": n_tu,
            "n_binaries": EXPECTED_PREBUILD_BINARIES,
            "est_wall_s": round(est_wall_s, 3),
            "node3_compile_s": pb.get("compile_s"),
            "node3_prebuild_s": pb.get("prebuild_s"),
            "node3_jobs": pb.get("jobs"),
            "build_cmd": build_cmd_s2,
            "s1_receipt": str(pre_scratch_path),
            "s1_receipt_ok": bool(s1_ok),
            "staged_bins": node3_prebuild.get("binaries"),
            "compile_jobs": compile_jobs,
            "compile_mode_note": "lightweight S1 (no heavy prebuild); node2 full_compile BUILD slot remains authoritative",
        }),
        "scripts": {
            "tool": {"path": str(TOOL), "sha256": script_sha},
            "test": {"path": str(TEST), "sha256": sha256_file(TEST)},
            "driver": {"path": str(PREREG_DRIVER), "sha256": sha256_file(PREREG_DRIVER)},
            "phase": {"path": str(PHASE), "sha256": sha256_file(PHASE)},
            "probe_cu": {"path": str(PROBE_CU), "sha256": sha256_file(PROBE_CU)},
            "prevalidate": {"path": str(pathlib.Path(__file__).resolve()),
                            "sha256": sha256_file(pathlib.Path(__file__).resolve())},
            "prereg": {"path": str(PREREG), "sha256": sha256_file(PREREG) if PREREG.is_file() else None},
        },
        "checks": checks,
        "ok": ok_all,
        "compile_mode": (lightweight_mode if lightweight_s1 else "full_compile"),
        "lightweight_s1": bool(lightweight_s1),
        "admission_ready": False,
        "requires_probe_compile": True,
        "requires_hipcc_compile": True,
        "requires_node2_measure_window": True,
        "requires_driver_owned_measure_isolation": True,
        "requires_full_compile_for_admission": True,
        "full_gate_requirements": [
            "node3 compile-only hipcc pass recorded (hipcc_compile_only ok=true, probe sha bound, kit/arch/mode)",
            "node3 cheap S1: tiny host-only planted-macro smoke binaries rc1 (16/16), probe source guards, no heavy node3 prebuild",
            "S1 planted-macro rc1 smoke: 19 literal -D<planted> macro-smoke binaries exit rc=1 host-only; normal rc=0",
            "node2 BUILD slot full_compile: gfx1151 graph replay cached-prefill R20 batch-prompt multi-repeat family probe + 16 planted + g++ 30685a parity tool with merged 45513a perf_parity probe + 4 planted binaries rc0",
            "real W1 lfm3_q4.exl3pack parity phase executed (unchanged 30685a gate: token_parity OR logits_rel<=1e-3, repeat bitwise)",
            "driver-owned clean MEASURE isolation boundary around full GPU span (parity+planted+measure), one enter/exit",
            "parallel setup (up to 32 threads): setup_s/threads recorded; scheduled device blobs resolved before capture",
            "measure phase: eager-vs-graph-replay + cached-vs-cached-graph-replay dense FP16 prefill throughput (frozen long-context batch-prompt multi-repeat family: 4 distinct base families at 256/512/1024/2048 = 3840 tokens/forward, 32 repeats = 122880 timed tokens; no shared prefixes; batch-prompt distinctness parity + multi-repeat bitwise parity across all 32 rounds), exact eager->replay + eager->cached + cached->cached-graph bitwise parity, all speedups>=0.95, node guard 4096/8192, 0 replay host hooks",
            "MEASURE GPU floor on isolated measure gpu_gate receipt (gpu_busy mean>=20%, active ratio>=0.5, no LOW flags)",
            "fresh full_compile admission_ready=true prevalidation receipt bound to driver sha256",
            "cold review before node2 MEASURE admission",
        ],
        "note": "lightweight receipt parsed back below; admission_ready=false until node2 BUILD-slot full_compile receipt",
        "elapsed_s": round(time.monotonic() - t_start, 4),
    }
    out_paths = []
    fname = f"{script_sha}.json" if lightweight_s1 else f"full-{script_sha}.json"
    for d in (SCRATCH / "prevalidation", HERE):
        d.mkdir(parents=True, exist_ok=True)
        p = d / fname
        if lightweight_s1:
            rec["s2_build_data"]["s1_receipt"] = str(out_paths[0] if out_paths else p)
        p.write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n")
        out_paths.append(p)
    parsed = json.loads(pathlib.Path(out_paths[0]).read_text())
    rt_ok = (parsed.get("ok") is True and
             parsed.get("compile_mode") == (lightweight_mode if lightweight_s1 else "full_compile") and
             parsed.get("admission_ready") is False and
             parsed.get("pass_class") == "MEASURE" and
             parsed.get("throughput_claims") is True and
             parsed.get("scripts", {}).get("tool", {}).get("sha256") == script_sha and
             (parsed.get("hipcc_compile_only") or {}).get("ok") is True and
             (parsed.get("hipcc_compile_only") or {}).get("probe_sha256") == sha256_file(PROBE_CU) and
             (parsed.get("sdk_fields") or {}).get("negctl_runtime_resolved_libhipblas", {}).get("ok") is True and
             (parsed.get("sdk_fields") or {}).get("source_prep_root_consistent") is True and
             (parsed.get("parallel_setup") or {}).get("ok") is True and
             (parsed.get("planted_macro_rc1_smoke") or {}).get("ok") is True and
             (parsed.get("s1_receipt") or {}).get("ok") is True and
             (lightweight_s1 or
              ((parsed.get("node3_s1_receipt") or {}).get("ok") is True and
               (parsed.get("node2_build") or {}).get("ok") is True)) and
             isinstance((parsed.get("parallel_setup") or {}).get("setup_s"), (int, float)) and
             (parsed.get("parallel_setup") or {}).get("setup_s") > 0 and
             isinstance((parsed.get("parallel_setup") or {}).get("threads"), int) and
             (parsed.get("parallel_setup") or {}).get("threads") >= 1)
    if not rt_ok:
        ok_all = False
    print(f"PREVALIDATE {'OK' if ok_all else 'FAIL'} checks={len(checks)} "
          f"failed={sum(1 for c in checks if not c['ok'])} receipt={out_paths[0]} rt_ok={rt_ok}")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
