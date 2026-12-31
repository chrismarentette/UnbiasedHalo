#!/usr/bin/env python3
"""Prep/plan + one-command gate driver + prevalidation for card `ea35cb-dense-mlp-fullpath`.

Scope: dense-EXL3 MLP full-path integration beyond the ea35cb callsite (quality-neutral/bit-preserving, no downloads,
non-EXL3 bit-identical fallback; host parity dequant<=1e-3 / GEMM<=2e-2; fail-closed negctls; dequant-once; switches
852==852; doc citations; one-command scripted pass + prevalidation).

This card is SPEC/PREP ONLY: `--phase dry-run` prints the frozen plan, `--phase prevalidate` runs lightweight node3
checks and writes a script-sha-keyed PREP receipt (`admission_ready=false`, `implementation_status="spec_only"`),
and `--phase gate --receipt <future gate receipt>` validates the future implementation card's gate receipt fail-closed
(falsy-zero safe, truncated/missing/threshold/negctl failures refused).  No node3 heavy compile, no node2 GPU/weights.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
SCRATCH = pathlib.Path(os.path.expanduser("~/scratch/unbiased-halo/ea35cb-dense-mlp-fullpath"))
HERE = pathlib.Path(os.path.expanduser("~/house/receipts/prevalidation"))
GATE = "exl3-dense-mlp-fullpath"
SPEC = ROOT / "docs" / "EXL3_DENSE_MLP_FULLPATH_SPEC.md"
PREREG = ROOT / "PREREG-node2.md"
# Every row of frozen PREREG-node2.md §1 source-identity table (all 22 files, fail-closed).
PREREG_IDENTITY_FILES = [
    "include/strata/prefill/exl3_dense_wiring.hpp",
    "src/prefill/exl3_dense_wiring.cpp",
    "include/strata/prefill/exl3_dense_callsite.hpp",
    "src/prefill/exl3_dense_callsite.cpp",
    "src/prefill/prefill.cpp",
    "tests/prefill/exl3_dense_callsite_test.cpp",
    "tools/exl3_dense_wiring_prereg.py",
    "tools/exl3_dense_wiring_prevalidate.py",
    "tools/exl3_dense_mlp_fullpath.py",
    "tools/test_exl3_dense_mlp_fullpath.py",
    "include/strata/prefill/exl3_dense_loader_host.hpp",
    "src/prefill/exl3_dense_loader_host.cpp",
    "include/strata/kernels/exl3_dense_dequant_f16.hpp",
    "src/kernels/exl3_dense_dequant_f16.cu",
    "tests/prefill/exl3_dense_mlp_fullpath_test.cpp",
    "tests/hip/exl3_dense_mlp_fullpath_gate.cu",
    "tools/exl3_dense_mlp_fullpath_phase.py",
    "tools/exl3_dense_mlp_fullpath_prereg.py",
    "tools/exl3_dense_lfm3_subset.py",
    "tools/exl3_dense_lfm3_subset_probe.cpp",
    "tools/test_exl3_dense_lfm3_subset.py",
    "tools/exl3_dense_lfm3_subset_prevalidate.py",
]
BASELINE_FILES = list(PREREG_IDENTITY_FILES)
PLANNED_FILES = list(PREREG_IDENTITY_FILES)
EXPECTED_OUTER_RECEIPTS = (
    "exl3-dense-mlp-fullpath--driver-all.json",
    "exl3-dense-mlp-fullpath--functional-all.json",
)
DRIVER_SCRIPT = ROOT / "tools" / "exl3_dense_mlp_fullpath_prereg.py"
THRESHOLDS = {
    "host_dequant_max_rel": 1e-3,
    "host_gemm_max_rel": 2e-2,
    "device_vs_host_max_rel": 5e-3,
    "dequant_calls_per_matrix_per_chunk": 1,
    "gemm_calls_per_matrix_per_chunk": 1,
    "psi_mem_avg10_max": 5.0,
    "mem_available_min_gib": 2.0,
    "switches_registered": 852,
    "switches_ceiling": 852,
    "new_env_switches_allowed": 0,
}
RUNTIME_NEGCTLS = [
    "missing_pack", "truncated_pack", "missing_descriptor", "short_blob", "corrupt_descriptor",
    "geometry_mismatch", "mixed_layout", "partial_role", "ambiguous_alias_or_overlap",
    "bias_unsupported", "short_scratch", "short_scheduled_blob", "padded_stride", "missing_hooks",
    "non128_or_halfstep", "malformed_host",
]
PLANTED_NEGCTLS = [
    "STRATA_NEGCTL_EXL3_DENSE_FULLPATH_ALLOW_BAD_GEOM",
    "STRATA_NEGCTL_EXL3_DENSE_FULLPATH_ALLOW_MIXED",
    "STRATA_NEGCTL_EXL3_DENSE_FULLPATH_SKIP_RANGE",
    "STRATA_NEGCTL_EXL3_DENSE_FULLPATH_SKIP_SHORT_BLOB",
    "STRATA_NEGCTL_EXL3_DENSE_FULLPATH_DEQUANT_PER_ROW",
    "STRATA_NEGCTL_EXL3_DENSE_FULLPATH_MLP_FALLBACK",
    "STRATA_NEGCTL_EXL3_DENSE_FULLPATH_SKIP_HOST_VALIDATE",
    "STRATA_NEGCTL_EXL3_DENSE_FULLPATH_ALLOW_HALFSTEP",
]
# Exact compiled-binary set produced by the implementation BUILD/prevalidate driver (3 gates/probe + 8 planted).
EXPECTED_BINARIES = [
    "exl3_dense_mlp_fullpath_test",
    "exl3_dense_mlp_fullpath_gate",
    "exl3_dense_lfm3_subset_probe",
] + [f"neg_{m}" for m in PLANTED_NEGCTLS]
VALIDATOR_VERSION = "exl3-dense-mlp-fullpath-prevalidate-v2"


def now_z() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run(cmd, timeout=120):
    p = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=timeout)
    return p.returncode, p.stdout or "", p.stderr or ""


def _num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _hex64(v) -> bool:
    return isinstance(v, str) and len(v) == 64 and all(c in "0123456789abcdef" for c in v)


def _check_counts(prefix, obj, dkey, gkey, allow_zero=False):
    errs = []
    m = obj.get("matrices")
    c = obj.get("chunks")
    d = obj.get(dkey)
    g = obj.get(gkey)
    if not isinstance(m, int) or isinstance(m, bool) or m < (0 if allow_zero else 1):
        errs.append(f"{prefix} matrices invalid")
        return errs
    if not isinstance(c, int) or isinstance(c, bool) or c < 1:
        errs.append(f"{prefix} chunks invalid")
        return errs
    want = m * c
    if not isinstance(d, int) or isinstance(d, bool) or d != want:
        errs.append(f"{prefix} {dkey}={d!r} != matrices*chunks={want}")
    if not isinstance(g, int) or isinstance(g, bool) or g != want:
        errs.append(f"{prefix} {gkey}={g!r} != matrices*chunks={want}")
    return errs, m, c


def _check_negctls(neg):
    errs = []
    if not isinstance(neg, dict) or neg.get("ok") is not True or neg.get("all_rc1") is not True:
        return ["fail_closed_negctls ok/all_rc1 must be true"]
    rt = neg.get("runtime")
    pl = neg.get("planted")
    if not isinstance(rt, list):
        errs.append("fail_closed_negctls.runtime must be a list")
    else:
        seen = {}
        for e in rt:
            if not isinstance(e, dict) or not isinstance(e.get("name"), str):
                errs.append("fail_closed_negctls.runtime entry invalid")
                continue
            if e.get("ok") is not True:
                errs.append(f"runtime negctl {e.get('name')} not ok")
            seen[e["name"]] = e.get("ok") is True
        for name in RUNTIME_NEGCTLS:
            if seen.get(name) is not True:
                errs.append(f"runtime negctl missing/not ok: {name}")
        extra = sorted(set(seen) - set(RUNTIME_NEGCTLS))
        if extra:
            errs.append(f"unknown runtime negctl names: {extra}")
    if not isinstance(pl, list):
        errs.append("fail_closed_negctls.planted must be a list")
    else:
        seenp = {}
        for e in pl:
            if not isinstance(e, dict) or not isinstance(e.get("name"), str):
                errs.append("fail_closed_negctls.planted entry invalid")
                continue
            if e.get("rc") != 1 or e.get("ok") is not True:
                errs.append(f"planted negctl {e.get('name')} rc/ok invalid: {e}")
            seenp[e["name"]] = (e.get("rc") == 1 and e.get("ok") is True)
        for name in PLANTED_NEGCTLS:
            if seenp.get(name) is not True:
                errs.append(f"planted negctl missing/not rc1 ok: {name}")
        extra = sorted(set(seenp) - set(PLANTED_NEGCTLS))
        if extra:
            errs.append(f"unknown planted negctl names: {extra}")
    return errs


def validate_gate_receipt_obj(rec, base_dir: pathlib.Path | None = None, expected_sha: str | None = None,
                              prereg_sha: str | None = None, source_identity: dict | None = None):
    """Fail-closed validation of the future full-path gate receipt (falsy-zero max_rel=0.0 valid).

    Frozen counter schema: for host_parity/device/real_lfm3_subset, `matrices`=M, `chunks`=C>=1,
    `dequant_calls == M*C` (1 per matrix per chunk) and `gemm_calls == M*C`; repeat_bitwise==true and
    max_rel thresholds checked.  real_lfm3_subset accepts M in 1..8 (deterministic multi-matrix subset).
    """
    errs = []
    if not isinstance(rec, dict):
        return False, ["receipt is not a JSON object"]
    if rec.get("ok") is not True or rec.get("gate") != GATE:
        errs.append("ok/gate mismatch")
    hp = rec.get("host_parity")
    if not isinstance(hp, dict) or hp.get("ok") is not True:
        errs.append("host_parity missing/not ok")
    else:
        d, g = hp.get("dequant_max_rel"), hp.get("gemm_max_rel")
        if not _num(d) or d > THRESHOLDS["host_dequant_max_rel"]:
            errs.append(f"host dequant_max_rel {d!r} > {THRESHOLDS['host_dequant_max_rel']}")
        if not _num(g) or g > THRESHOLDS["host_gemm_max_rel"]:
            errs.append(f"host gemm_max_rel {g!r} > {THRESHOLDS['host_gemm_max_rel']}")
        if hp.get("dequant_once") is not True:
            errs.append("host_parity dequant_once must be true")
        if hp.get("repeat_bitwise") is not True:
            errs.append("host_parity repeat_bitwise must be true")
        out = _check_counts("host_parity", hp, "dequant_calls", "gemm_calls")
        if isinstance(out, tuple):
            _, m, _ = out
            if m < 3:
                errs.append("host_parity matrices must be >=3 (gate/up/down)")
            errs.extend(out[0])
        else:
            errs.extend(out)
    if rec.get("non_exl3_bit_identical") is not True:
        errs.append("non_exl3_bit_identical must be true")
    errs.extend(_check_negctls(rec.get("fail_closed_negctls")))
    dev = rec.get("device")
    if not isinstance(dev, dict) or dev.get("ok") is not True:
        errs.append("device phase missing/not ok")
    else:
        r = dev.get("max_rel")
        if not _num(r) or r > THRESHOLDS["device_vs_host_max_rel"]:
            errs.append(f"device max_rel {r!r} > {THRESHOLDS['device_vs_host_max_rel']}")
        if dev.get("repeat_bitwise") is not True:
            errs.append("device repeat_bitwise must be true")
        if not isinstance(dev.get("negctls"), int) or isinstance(dev.get("negctls"), bool) or dev.get("negctls") < 4:
            errs.append("device negctls < 4")
        if dev.get("negctls_ok") is not True:
            errs.append("device negctls_ok must be true")
        out = _check_counts("device", dev, "dequant_calls", "gemm_calls")
        if isinstance(out, tuple):
            errs.extend(out[0])
        else:
            errs.extend(out)
    real = rec.get("real_lfm3_subset")
    if not isinstance(real, dict) or real.get("ok") is not True:
        errs.append("real_lfm3_subset missing/not ok")
    elif real.get("skipped") is not True:
        d, g = real.get("max_dequant_rel"), real.get("max_gemm_rel")
        if not _num(d) or d > THRESHOLDS["host_dequant_max_rel"]:
            errs.append(f"real subset dequant {d!r} > 1e-3")
        if not _num(g) or g > THRESHOLDS["host_gemm_max_rel"]:
            errs.append(f"real subset gemm {g!r} > 2e-2")
        if real.get("repeat_bitwise") is not True:
            errs.append("real subset repeat_bitwise must be true")
        out = _check_counts("real_lfm3_subset", real, "dequant_calls", "gemm_calls")
        if isinstance(out, tuple):
            errs.extend(out[0])
            if out[1] < 1 or out[1] > 8:
                errs.append(f"real subset matrices {out[1]} outside 1..8")
        else:
            errs.extend(out)
    elif not real.get("reason"):
        errs.append("real subset skipped without reason")
    sw = rec.get("switches")
    if not (isinstance(sw, dict) and sw.get("pass") is True and sw.get("registered") == 852 and
            sw.get("ceiling") == 852):
        errs.append("switches 852==852 gate failed")
    dc = rec.get("doc_citations")
    if not (isinstance(dc, dict) and dc.get("pass") is True):
        errs.append("doc citations gate failed")
    pv = rec.get("prevalidation")
    pv_ok, pv_errs = validate_prevalidation_binding(pv, expected_sha, prereg_sha, source_identity)
    if not pv_ok:
        errs.append("prevalidation full_compile/admission_ready receipt missing/invalid: " + "; ".join(pv_errs))
    outer = rec.get("outer_gpu_gate_receipt")
    if outer not in EXPECTED_OUTER_RECEIPTS:
        errs.append(f"outer_gpu_gate_receipt invalid/unexpected: {outer!r} (expected one of {EXPECTED_OUTER_RECEIPTS})")
    gg = rec.get("gpu_gate_receipt")
    if not (isinstance(gg, dict) and gg.get("exit_code") == 0 and int(gg.get("samples_n") or 0) >= 1 and
            _num(gg.get("psi_mem_avg10_max")) and gg["psi_mem_avg10_max"] <= 5.0 and
            _num(gg.get("mem_available_min_gib")) and gg["mem_available_min_gib"] >= 2.0):
        errs.append("gpu_gate receipt missing/failing (exit/samples/PSI/mem)")
    return (not errs), errs


def validate_gate_receipt_file(path: pathlib.Path):
    try:
        text = path.read_text()
        rec = json.loads(text)
    except Exception as e:
        return False, [f"missing/unparseable receipt {path}: {e}"], None
    ok, errs = validate_gate_receipt_obj(rec)
    return ok, errs, rec


def parse_prereg_frozen_hashes(path: pathlib.Path = PREREG) -> dict:
    out = {}
    if not path.is_file():
        return out
    for line in path.read_text().splitlines():
        m = re.match(r"\|\s*`([^`]+)`\s*\|\s*`([0-9a-f]{64})`\s*\|", line)
        if m:
            out[m.group(1)] = m.group(2)
    return out


def validate_baseline_hashes(expected: dict, actual: dict):
    errs = []
    if not isinstance(expected, dict) or not isinstance(actual, dict):
        return False, ["PREREG/actual hash maps must be dicts"]
    for rel in PREREG_IDENTITY_FILES:
        if rel not in expected:
            errs.append(f"PREREG missing frozen hash for {rel}")
        elif rel not in actual or not _hex64(actual.get(rel)):
            errs.append(f"actual hash missing/invalid for {rel}")
        elif actual.get(rel) != expected[rel]:
            errs.append(f"baseline hash drift for {rel}: actual={actual.get(rel)} expected={expected[rel]}")
    extra = sorted(set(expected) - set(PREREG_IDENTITY_FILES))
    if extra:
        errs.append(f"PREREG has unexpected frozen rows: {extra}")
    return (not errs), errs


def compute_source_identity(root: pathlib.Path = ROOT):
    return {rel: sha256_file(root / rel) for rel in PREREG_IDENTITY_FILES}


def expected_driver_sha() -> str:
    return sha256_file(DRIVER_SCRIPT) if DRIVER_SCRIPT.is_file() else ""


def validate_prevalidation_binding(pv, expected_sha: str | None = None, prereg_sha: str | None = None,
                                   source_identity: dict | None = None):
    """Fail-closed prevalidation identity binding: driver script sha, PREREG sha, and all 22 source rows."""
    errs = []
    if not isinstance(pv, dict):
        return False, ["prevalidation missing/not object"]
    if pv.get("ok") is not True:
        errs.append("prevalidation ok must be true")
    if pv.get("admission_ready") is not True:
        errs.append("prevalidation admission_ready must be true")
    if pv.get("compile_mode") != "full_compile":
        errs.append("prevalidation compile_mode must be full_compile")
    want_driver = expected_sha if expected_sha is not None else expected_driver_sha()
    if not _hex64(pv.get("script_sha256")):
        errs.append("prevalidation script_sha256 invalid")
    elif not want_driver or pv["script_sha256"] != want_driver:
        errs.append(f"prevalidation script_sha256 stale/mismatch: got {pv.get('script_sha256')} expected {want_driver}")
    if not _hex64(pv.get("driver_sha256")):
        errs.append("prevalidation driver_sha256 missing/invalid")
    elif not want_driver or pv["driver_sha256"] != want_driver or pv["driver_sha256"] != pv.get("script_sha256"):
        errs.append("prevalidation driver_sha256 stale/mismatch vs live driver/script_sha256")
    want_prereg = prereg_sha if prereg_sha is not None else (sha256_file(PREREG) if PREREG.is_file() else "")
    if pv.get("prereg_sha256") != want_prereg or not _hex64(pv.get("prereg_sha256")):
        errs.append("prevalidation prereg_sha256 stale/mismatch")
    want_src = source_identity if source_identity is not None else compute_source_identity()
    src = pv.get("source_identity")
    if not isinstance(src, dict):
        errs.append("prevalidation source_identity missing/not object")
    else:
        prereg_map = parse_prereg_frozen_hashes()
        for rel in PREREG_IDENTITY_FILES:
            if src.get(rel) != want_src.get(rel):
                errs.append(f"prevalidation source_identity stale/mismatch for {rel}")
            elif prereg_map.get(rel) != want_src.get(rel):
                errs.append(f"prevalidation source_identity != frozen PREREG row for {rel}")
        extra = sorted(set(src) - set(PREREG_IDENTITY_FILES))
        if extra:
            errs.append(f"prevalidation source_identity has unexpected rows: {extra}")
    bins = pv.get("binaries")
    if not isinstance(bins, dict):
        errs.append("prevalidation binaries missing/not object")
    else:
        for name in EXPECTED_BINARIES:
            if not _hex64(bins.get(name)):
                errs.append(f"prevalidation binary sha missing/invalid: {name}")
        extra = sorted(set(bins) - set(EXPECTED_BINARIES))
        if extra:
            errs.append(f"prevalidation binaries has unexpected entries: {extra}")
    return (not errs), errs


def dry_run_plan() -> dict:
    baseline = {}
    for rel in BASELINE_FILES:
        p = ROOT / rel
        baseline[rel] = sha256_file(p) if p.is_file() else None
    return {
        "card": "ea35cb-dense-mlp-fullpath",
        "gate": GATE,
        "status": "spec_prep_only_implementation_pending",
        "baseline_commit": "5185101ab",
        "spec": str(SPEC), "prereg": str(PREREG),
        "prereg_sha256": sha256_file(PREREG) if PREREG.is_file() else None,
        "driver_script_sha256": expected_driver_sha(),
        "baseline_sha256": baseline,
        "planned_files": PLANNED_FILES,
        "thresholds": THRESHOLDS,
        "frozen_gate_receipt_schema": {
            "host_parity": ["ok", "dequant_max_rel", "gemm_max_rel", "dequant_once", "repeat_bitwise",
                            "matrices", "chunks", "dequant_calls", "gemm_calls"],
            "device": ["ok", "max_rel", "repeat_bitwise", "matrices", "chunks", "dequant_calls", "gemm_calls",
                       "negctls", "negctls_ok"],
            "real_lfm3_subset": ["ok", "skipped", "reason?", "max_dequant_rel", "max_gemm_rel",
                                 "repeat_bitwise", "matrices", "chunks", "dequant_calls", "gemm_calls"],
            "fail_closed_negctls": ["ok", "all_rc1", "runtime[{name,ok}]", "planted[{name,rc,ok}]"],
            "counter_units": "dequant_calls == gemm_calls == matrices*chunks (1 per matrix per chunk, independent of T)",
            "runtime_negctls": RUNTIME_NEGCTLS,
            "planted_negctls": PLANTED_NEGCTLS,
        },
        "loader_host_api": {
            "header": "include/strata/prefill/exl3_dense_loader_host.hpp",
            "types": ["Exl3DenseLoaderHost"],
            "functions": [
                "bool build_exl3_dense_loader_host(const strata::exl3load::Exl3Pack& pack, "
                "const std::vector<std::pair<int64_t, DenseProjectionGeometry>>& layer_geometry, "
                "Exl3DenseLoaderHost& out, std::string& err)",
                "Exl3DensePrefillHost make_exl3_dense_loader_host_hooks(Exl3DenseLoaderHost* host)",
                "bool exl3_dense_loader_stage_blob(Exl3DenseLoaderHost* host, int64_t layer, "
                "DenseProjectionRole role, const uint8_t* blob, uint64_t bytes, std::string& err)",
            ],
            "scheduled_blob_contract": "Engine/loader owns staged blob valid through dequant completion on the "
                                       "compute stream; resolve hook prefers scheduled pointer; short scheduled "
                                       "blob fails closed; no extra copy; ring/stager event discipline as expert path.",
        },
        "phases": [
            "prevalidation_full_compile (node2 BUILD slot, BUILD_JOBS=30, admission_ready=true)",
            "build (parallel g++ host fullpath test + planted negctls + probe/loader host; hipcc gfx1151 device gate)",
            "host-parity (MLP gate/up/down sequence parity dequant<=1e-3/GEMM<=2e-2, dequant-once==1 per matrix, "
            "GEMM==1, repeat bitwise, non-EXL3 bit-identical fallback, partial-family fallback, fail-closed negctls)",
            "device-tiny (gfx1151 Wave32 dense dequant-once FP16 row layout + FP16 GEMM, device-vs-host <=5e-3, "
            "dequant_calls==matrices, gemm_calls==matrices)",
            "real-lfm3-subset (conditional W1 exl3_4.0bpw canonical pack present locally; NO downloads; bounded "
            "deterministic subset <=8 layers/<=8 dense projections incl MLP; dequant<=1e-3/GEMM<=2e-2/dequant-once",
            "gate (aggregate receipts + switches 852==852 + doc citations + gpu_gate PSI/mem + report)",
        ],
        "one_command_template": (
            "ssh node2 'timeout --kill-after=5 1800 python3 ~/house/jigs/node2-run.py --mode script --max-jobs 4 "
            "--timeout 1500 -- python3 ~/house/jigs/gpu_gate.py --gate exl3-dense-mlp-fullpath --phase driver-all "
            "--out ~/scratch/house/node2-gpu-gates -- python3 <NODE2_ROOT>/tools/exl3_dense_mlp_fullpath_prereg.py "
            "--window-ack <GO-id> --stage all --work /tmp/exl3_dense_mlp_fullpath_node2 "
            "--gate-out ~/scratch/house/node2-gpu-gates'"
        ),
        "outer_gpu_gate_receipt": "exl3-dense-mlp-fullpath--driver-all.json",
        "prevalidation_plan": {
            "tool": "tools/exl3_dense_mlp_fullpath.py --phase prevalidate",
            "full_compile_required_before_admission": True,
            "summarize": [
                "py_compile + unit tests (zero skips)",
                "frozen baseline sha256 match for 5185101ab callsite/wiring files",
                "switches 852==852 + doc citations PASS",
                "synthetic gate receipt round-trip + falsy-zero max_rel=0.0 + truncated/missing-field/threshold/"
                "negctl/PSI/fail-closed negctls",
                "spec + PREREG draft present",
            ],
        },
        "safety": "no downloads/weights; node2 BUILD/MEASURE isolation per goal-loop; abort on PSI>5 or "
                  "MemAvailable<2 GiB; teardown /tmp/exl3_dense_mlp_fullpath_*; receipts under --gate-out",
    }


def phase_prevalidate() -> int:
    checks = []
    ok_all = True

    def add(name, ok, detail=""):
        nonlocal ok_all
        checks.append({"name": name, "ok": bool(ok), "detail": detail})
        if not ok:
            ok_all = False
        print(f"{'PASS' if ok else 'FAIL'} {name} {detail}")

    rc, out, err = run([sys.executable, "-m", "py_compile", str(pathlib.Path(__file__).resolve()),
                        str(ROOT / "tools/test_exl3_dense_mlp_fullpath.py")], 60)
    add("py_compile", rc == 0, (err or out).strip()[-200:] if rc else "")
    rc, out, err = run([sys.executable, "-m", "unittest", str(ROOT / "tools/test_exl3_dense_mlp_fullpath.py")], 120)
    combined = (out or "") + (err or "")
    add("unittest", rc == 0 and "skipped" not in combined.lower(),
        combined.strip().splitlines()[-1] if combined.strip() else "")
    rc, out, err = run([sys.executable, str(ROOT / "tools/check_switches.py"), "."], 60)
    add("check_switches_852", rc == 0 and "PASS:" in out and "852" in out,
        out.strip().splitlines()[-1] if out.strip() else err[-200:])
    rc, out, err = run([sys.executable, str(ROOT / "tools/check_doc_citations.py"), str(ROOT)], 60)
    add("check_doc_citations", rc == 0, out.strip().splitlines()[-1] if out.strip() else err[-200:])
    add("spec_present", SPEC.is_file() and "MLP full-path" in SPEC.read_text())
    add("prereg_draft_present", PREREG.is_file() and "ea35cb-dense-mlp-fullpath" in PREREG.read_text())

    # Baseline frozen source hashes verified against every PREREG §1 row (all 22 files, non-tautological).
    base = compute_source_identity()
    prereg_map = parse_prereg_frozen_hashes(PREREG)
    base_ok, base_errs = validate_baseline_hashes(prereg_map, base)
    rc, out, err = run([sys.executable, str(pathlib.Path(__file__).resolve()), "--phase", "dry-run"], 60)
    try:
        plan = json.loads(out)
        dry_base_ok = (rc == 0 and plan.get("baseline_sha256") == base and
                       plan.get("prereg_sha256") == sha256_file(PREREG) and
                       plan.get("driver_script_sha256") == expected_driver_sha())
    except Exception:
        dry_base_ok = False
    add("baseline_matches_frozen_prereg_all_22", base_ok and dry_base_ok and len(prereg_map) == 22,
        "; ".join(base_errs) if base_errs else
        (f"PREREG rows={len(prereg_map)} != 22" if len(prereg_map) != 22 else
         ("dry-run mismatch" if not dry_base_ok else "")))

    # Synthetic gate receipt round-trip + falsy-zero + fail-closed negctls.
    good = {
        "ok": True, "gate": GATE,
        "host_parity": {"ok": True, "dequant_max_rel": 0.0, "gemm_max_rel": 0.0, "dequant_once": True,
                        "repeat_bitwise": True, "matrices": 3, "chunks": 2, "dequant_calls": 6, "gemm_calls": 6},
        "non_exl3_bit_identical": True,
        "fail_closed_negctls": {
            "ok": True, "all_rc1": True,
            "runtime": [{"name": n, "ok": True} for n in RUNTIME_NEGCTLS],
            "planted": [{"name": n, "rc": 1, "ok": True} for n in PLANTED_NEGCTLS],
        },
        "device": {"ok": True, "max_rel": 0.0, "repeat_bitwise": True, "matrices": 3, "chunks": 1,
                   "dequant_calls": 3, "gemm_calls": 3, "negctls": 4, "negctls_ok": True},
        "real_lfm3_subset": {"ok": True, "skipped": True, "reason": "W1 pack absent; no download"},
        "switches": {"pass": True, "registered": 852, "ceiling": 852},
        "doc_citations": {"pass": True},
        "prevalidation": {"ok": True, "admission_ready": True, "compile_mode": "full_compile",
                          "script_sha256": expected_driver_sha(), "driver_sha256": expected_driver_sha(),
                          "prereg_sha256": sha256_file(PREREG), "source_identity": base,
                          "binaries": {n: "9" * 64 for n in EXPECTED_BINARIES}},
        "gpu_gate_receipt": {"exit_code": 0, "samples_n": 2, "psi_mem_avg10_max": 0.1,
                             "mem_available_min_gib": 50.0},
        "outer_gpu_gate_receipt": "exl3-dense-mlp-fullpath--driver-all.json",
    }
    ok_good, errs = validate_gate_receipt_obj(good)
    add("synthetic_receipt_roundtrip_falsy_zero_valid", ok_good, "; ".join(errs))
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="mlp_fullpath_preval_"))
    try:
        p = tmp / "receipt.json"
        p.write_text(json.dumps(good, allow_nan=False))
        ok_file, errs_file, _ = validate_gate_receipt_file(p)
        add("receipt_file_readback_valid", ok_file, "; ".join(errs_file))
        p.write_text('{"ok": true, "host_parity": {"dequant_max_rel": 0.0')
        add("truncated_receipt_refused", validate_gate_receipt_file(p)[0] is False)
        bad = json.loads(json.dumps(good))
        bad["host_parity"]["dequant_max_rel"] = None
        add("missing_field_refused", validate_gate_receipt_obj(bad)[0] is False)
        bad = json.loads(json.dumps(good))
        bad["host_parity"]["dequant_max_rel"] = 0.002
        add("threshold_refused", validate_gate_receipt_obj(bad)[0] is False)
        bad = json.loads(json.dumps(good))
        bad["fail_closed_negctls"]["all_rc1"] = False
        add("negctl_refused", validate_gate_receipt_obj(bad)[0] is False)
        bad = json.loads(json.dumps(good))
        bad["gpu_gate_receipt"]["psi_mem_avg10_max"] = 6.0
        add("psi_refused", validate_gate_receipt_obj(bad)[0] is False)
        bad = json.loads(json.dumps(good))
        bad["prevalidation"]["admission_ready"] = False
        add("admission_refused", validate_gate_receipt_obj(bad)[0] is False)
        bad = json.loads(json.dumps(good))
        bad["prevalidation"]["script_sha256"] = "a" * 64
        add("stale_prevalidation_script_sha_refused", validate_gate_receipt_obj(bad)[0] is False)
        bad = json.loads(json.dumps(good))
        bad["prevalidation"]["prereg_sha256"] = "b" * 64
        add("stale_prevalidation_prereg_sha_refused", validate_gate_receipt_obj(bad)[0] is False)
        bad = json.loads(json.dumps(good))
        bad["prevalidation"]["source_identity"][PREREG_IDENTITY_FILES[-1]] = "c" * 64
        add("stale_prevalidation_source_identity_refused", validate_gate_receipt_obj(bad)[0] is False)
        bad = json.loads(json.dumps(good))
        bad["prevalidation"].pop("source_identity")
        add("missing_prevalidation_source_identity_refused", validate_gate_receipt_obj(bad)[0] is False)
        bad = json.loads(json.dumps(good))
        bad["prevalidation"].pop("binaries")
        add("missing_prevalidation_binaries_refused", validate_gate_receipt_obj(bad)[0] is False)
        bad = json.loads(json.dumps(good))
        bad["prevalidation"]["binaries"] = None
        add("null_prevalidation_binaries_refused", validate_gate_receipt_obj(bad)[0] is False)
        bad = json.loads(json.dumps(good))
        bad["prevalidation"]["binaries"] = {"x": 123}
        add("wrong_shape_prevalidation_binaries_refused", validate_gate_receipt_obj(bad)[0] is False)
        bad = json.loads(json.dumps(good))
        bad["prevalidation"]["binaries"][EXPECTED_BINARIES[0]] = "0" * 63
        add("stale_binary_sha_refused", validate_gate_receipt_obj(bad)[0] is False)
        bad = json.loads(json.dumps(good))
        bad["prevalidation"]["binaries"].pop(EXPECTED_BINARIES[-1])
        add("missing_expected_binary_key_refused", validate_gate_receipt_obj(bad)[0] is False)
        bad = json.loads(json.dumps(good))
        bad["prevalidation"]["binaries"]["extra_binary"] = "d" * 64
        add("extra_binary_key_refused", validate_gate_receipt_obj(bad)[0] is False)
        bad = json.loads(json.dumps(good))
        bad["prevalidation"]["driver_sha256"] = "a" * 64
        add("stale_prevalidation_driver_sha_refused", validate_gate_receipt_obj(bad)[0] is False)
        bad = json.loads(json.dumps(good))
        bad["prevalidation"].pop("driver_sha256")
        add("missing_prevalidation_driver_sha_refused", validate_gate_receipt_obj(bad)[0] is False)
        bad = json.loads(json.dumps(good))
        bad["outer_gpu_gate_receipt"] = "arbitrary-wrapper.json"
        add("arbitrary_outer_receipt_refused", validate_gate_receipt_obj(bad)[0] is False)
        bad = json.loads(json.dumps(good))
        bad.pop("outer_gpu_gate_receipt")
        add("missing_outer_receipt_refused", validate_gate_receipt_obj(bad)[0] is False)
        ok_outer, errs_outer = validate_gate_receipt_obj(
            {**good, "outer_gpu_gate_receipt": "exl3-dense-mlp-fullpath--functional-all.json"})
        add("functional_all_outer_receipt_accepted", ok_outer, "; ".join(errs_outer))
        bad = json.loads(json.dumps(good))
        bad["non_exl3_bit_identical"] = False
        add("non_exl3_bit_identical_refused", validate_gate_receipt_obj(bad)[0] is False)
        # multi-matrix real subset (2 matrices x 1 chunk => 2/2 calls) accepted; wrong counts rejected
        multi = json.loads(json.dumps(good))
        multi["real_lfm3_subset"] = {"ok": True, "skipped": False, "max_dequant_rel": 0.0, "max_gemm_rel": 0.0,
                                     "repeat_bitwise": True, "matrices": 2, "chunks": 1,
                                     "dequant_calls": 2, "gemm_calls": 2}
        add("real_subset_multi_matrix_valid", validate_gate_receipt_obj(multi)[0])
        bad = json.loads(json.dumps(multi))
        bad["real_lfm3_subset"]["dequant_calls"] = 1
        add("real_subset_multi_count_refused", validate_gate_receipt_obj(bad)[0] is False)
        bad = json.loads(json.dumps(good))
        del bad["host_parity"]["dequant_calls"]
        del bad["host_parity"]["repeat_bitwise"]
        add("host_parity_missing_calls_repeat_refused", validate_gate_receipt_obj(bad)[0] is False)
        bad = json.loads(json.dumps(good))
        bad["fail_closed_negctls"]["planted"].pop()
        add("negctl_missing_named_planted_refused", validate_gate_receipt_obj(bad)[0] is False)
        bad = json.loads(json.dumps(good))
        bad["fail_closed_negctls"]["runtime"][0]["ok"] = False
        add("negctl_named_runtime_refused", validate_gate_receipt_obj(bad)[0] is False)
        bad = json.loads(json.dumps(good))
        bad["host_parity"]["chunks"] = 2
        bad["host_parity"]["dequant_calls"] = 3
        add("host_chunk_count_unit_refused", validate_gate_receipt_obj(bad)[0] is False)
        # frozen baseline mismatch helper (first and last PREREG identity row + missing row)
        bmap = dict(prereg_map)
        bmap[PREREG_IDENTITY_FILES[0]] = "f" * 64
        add("baseline_hash_mismatch_refused", validate_baseline_hashes(bmap, base)[0] is False)
        bmap = dict(prereg_map)
        bmap[PREREG_IDENTITY_FILES[-1]] = "f" * 64
        add("baseline_last_row_mismatch_refused", validate_baseline_hashes(bmap, base)[0] is False)
        bmap = dict(prereg_map)
        bmap.pop(PREREG_IDENTITY_FILES[-1])
        add("baseline_missing_row_refused", validate_baseline_hashes(bmap, base)[0] is False)
    finally:
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)

    script_sha = sha256_file(pathlib.Path(__file__).resolve())
    rec = {
        "kind": "exl3-dense-mlp-fullpath-prevalidation",
        "validator_version": VALIDATOR_VERSION,
        "utc": now_z(), "host": os.uname().nodename, "root": str(ROOT),
        "script_sha256": script_sha,
        "scripts": {
            "driver": {"path": str(pathlib.Path(__file__).resolve()), "sha256": script_sha},
            "spec": sha256_file(SPEC) if SPEC.is_file() else None,
            "prereg": sha256_file(PREREG) if PREREG.is_file() else None,
        },
        "baseline_sha256": base,
        "source_identity": base,
        "prereg_sha256": sha256_file(PREREG) if PREREG.is_file() else None,
        "driver_script_sha256": expected_driver_sha(),
        "baseline_commit": "5185101ab",
        "compile_mode": "lightweight_node3_prep_validation",
        "implementation_status": "spec_only",
        "admission_ready": False,
        "requires_full_compile_for_admission": True,
        "checks": checks, "ok": ok_all,
        "falsy_zero_checked": True, "synthetic_roundtrip": True,
    }
    out_dir = SCRATCH / "prevalidation"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{script_sha}.json"
    out_path.write_text(json.dumps(rec, indent=1, sort_keys=True, allow_nan=False) + "\n")
    back = json.loads(out_path.read_text())
    if back.get("ok") is not ok_all or back["script_sha256"] != script_sha or back.get("admission_ready") is not False:
        print("FAIL prevalidation receipt readback", file=sys.stderr)
        return 1
    HERE.mkdir(parents=True, exist_ok=True)
    import shutil
    shutil.copyfile(out_path, HERE / f"{script_sha}.json")
    print(f"prevalidate ok={ok_all} admission_ready=false receipt={out_path}")
    return 0 if ok_all else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase", choices=["dry-run", "prevalidate", "gate"], default="dry-run")
    ap.add_argument("--receipt", default="")
    a = ap.parse_args()
    if a.phase == "dry-run":
        print(json.dumps(dry_run_plan(), indent=1, sort_keys=True))
        return 0
    if a.phase == "prevalidate":
        return phase_prevalidate()
    path = pathlib.Path(a.receipt) if a.receipt else SCRATCH / "gate_receipt.json"
    ok, errs, _ = validate_gate_receipt_file(path)
    print(f"GATE {'PASS' if ok else 'FAIL'} receipt={path} {'; '.join(errs)}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
