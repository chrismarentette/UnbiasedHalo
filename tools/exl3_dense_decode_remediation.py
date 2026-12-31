#!/usr/bin/env python3
"""Decode remediation harness + frozen gate receipt validator for card f2aff8
(exl3-dense-decode-remediation; P1 follow-on to 45513a).

Compares four arms on the existing canonical W1 lfm3_q4.exl3pack (read-only, NO downloads, NO quant/quality
change): A baseline per-step device dequant + FP16 GEMM; B cached dense BF16 + BF16 GEMM; C cheap-first cached
dense FP16 materialized once across decode steps (3.456 GB on the real pack) + FP16 GEMM only; D fused Wave32
EXL3 GEMV (trellis decode in registers, pre-rotated xhat staging, split-K reduction; no materialization).

Fresh PREREG: cross-token cache changes dequant counter semantics (see docs/EXL3_DENSE_DECODE_REMEDIATION_PREREG
.md).  Frozen decision gates: cached arm decode >= 0.85 * in-run dense BF16 decode; fused arm decode >= 8.0
tok/s; arm parity max_rel <= 2e-2 finite repeat bitwise; numeric token/logit parity unchanged (30685a gate:
token_parity OR logits_rel <= 1e-3, repeat bitwise, finite).

Phases: select | measure | gate | dry-run.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import exl3_lfm3_realprefill as B  # noqa: E402
import exl3_pack as X  # noqa: E402

EXPECTED_GATE = "exl3-dense-decode-remediation"
PREREG = ROOT / "docs" / "EXL3_DENSE_DECODE_REMEDIATION_PREREG.md"
FIXED_PROMPT_TEXT = B.FIXED_PROMPT_TEXT
FIXED_PROMPT_IDS = list(B.FIXED_PROMPT_IDS)
PP_TOKENS = 250
PREFILL_REPEATS = 16
DECODE_STEPS = 128
PARITY_TOKENS = 8
FUSED_PARITY_TOKENS = 1
PERF_PROMPT_IDS = FIXED_PROMPT_IDS * (PP_TOKENS // len(FIXED_PROMPT_IDS))
PERF_PROMPT_SHA256 = "1fab8eee38d520bb98d9b4c282c2f077afdc5710edb318f67192105efdfb649e"
LOGITS_REL_TOL = 1e-3
GEMM_REL_TOL = 2e-2
CACHED_MIN_RATIO = 0.85
FUSED_MIN_TOK_S = 8.0
GPU_FLOOR_MEAN_PCT = 20.0
GPU_ACTIVE_RATIO_MIN = 0.5
PSI_ABORT = 5.0
MEM_ABORT_GIB = 2.0
RUN49 = {
    "decode_exl3_tok_s": 1.5405,
    "decode_dense_bf16_tok_s": 14.8463,
    "prefill_exl3_tok_s": 334.617,
    "prefill_dense_bf16_tok_s": 1263.248,
    "load_exl3_s": 0.139,
    "load_dense_bf16_s": 1.401,
    "dequant_calls": 18304,
    "matrices": 143,
    "steps": 128,
}
RUNTIME_NEGCTLS = [
    "missing_pack", "truncated_pack", "missing_selection", "empty_selection", "duplicate_selection",
    "bad_count_selection", "missing_matrix", "half_step_refused", "non_finite_output_rejected",
    "short_blob_dequant", "short_scratch_dequant", "bad_geometry_dequant",
    "bad_fused_geometry_refused", "fused_missing_input_refused",
]
PLANTED_NEGCTLS = [
    "STRATA_NEGCTL_EXL3_DECODE_ALLOW_BAD_SELECTION",
    "STRATA_NEGCTL_EXL3_DECODE_SKIP_FINITE",
    "STRATA_NEGCTL_EXL3_DECODE_SKIP_ARM_PARITY",
    "STRATA_NEGCTL_EXL3_DECODE_SKIP_REPEAT_BITWISE",
    "STRATA_NEGCTL_EXL3_DECODE_SKIP_CACHE_COUNTERS",
]
BASELINE_FILES = [
    "tools/exl3_dense_decode_remediation_probe.cu",
    "tools/exl3_dense_decode_remediation.py",
    "tools/exl3_dense_decode_remediation_phase.py",
    "tools/exl3_dense_decode_remediation_prereg.py",
    "tools/exl3_dense_decode_remediation_prevalidate.py",
    "tools/test_exl3_dense_decode_remediation.py",
]
THRESHOLDS = {
    "logits_rel": LOGITS_REL_TOL,
    "gemm_arm_rel": GEMM_REL_TOL,
    "repeat_bitwise": True,
    "cached_min_ratio_vs_dense_bf16": CACHED_MIN_RATIO,
    "fused_min_decode_tok_s": FUSED_MIN_TOK_S,
    "gpu_floor_mean_pct": GPU_FLOOR_MEAN_PCT,
    "gpu_active_ratio_min": GPU_ACTIVE_RATIO_MIN,
    "pp_tokens": PP_TOKENS,
    "prefill_repeats": PREFILL_REPEATS,
    "decode_steps": DECODE_STEPS,
    "parity_tokens": PARITY_TOKENS,
    "fused_parity_tokens": FUSED_PARITY_TOKENS,
    "switches_registered": 852,
    "switches_ceiling": 852,
    "new_env_switches_allowed": 0,
    "psi_mem_avg10_max": PSI_ABORT,
    "mem_available_min_gib": MEM_ABORT_GIB,
    "run49_reference": RUN49,
}
VALIDATOR_VERSION = "exl3-dense-decode-remediation-prevalidate-v1"


def now_z() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def _hex64(v) -> bool:
    return isinstance(v, str) and len(v) == 64 and all(c in "0123456789abcdef" for c in v)


def _num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def _int_pos(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and v > 0


def _int_nonneg(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and v >= 0


def selection_manifest_text(sel: dict) -> str:
    pp = sel["perf_prompt"]
    lines = [
        "# exl3_dense_decode_remediation_selection v1",
        "version 1",
        f"pp_tokens {pp['pp_tokens']}",
        f"prefill_repeats {pp['prefill_repeats']}",
        f"decode_steps {pp['decode_steps']}",
        f"parity_tokens {pp['parity_tokens']}",
        f"fused_parity_tokens {pp['fused_parity_tokens']}",
    ]
    for m in sel["matrices"]:
        name = m["name"] if isinstance(m, dict) else m
        lines.append(f"matrix {name}")
    return "\n".join(lines) + "\n"


def select_pack(pack: pathlib.Path) -> dict:
    base = B.select_pack(pack)
    pf = X.PackFile(pack, validate=True)
    expected = base["expected_matrices"]
    rows = []
    total_params = 0
    for name in expected:
        m = pf.matrices[name]
        if int(m["k2"]) % 2 != 0:
            raise X.PackError(f"half-step selected matrix refused: {name} k2={m['k2']}")
        rows.append({"name": name, "k": int(m["k"]), "n": int(m["n"]), "k2": int(m["k2"]),
                     "cb": int(m["cb"]), "blob_bytes": int(m["blob_bytes"])})
        total_params += int(m["k"]) * int(m["n"])
    sel = {
        "gate": EXPECTED_GATE,
        "pack": str(pack),
        "pack_sha256": base["pack_sha256"],
        "pack_bytes": base["pack_bytes"],
        "utc": now_z(),
        "model_config": base["model_config"],
        "fixed_prompt": base["fixed_prompt"],
        "perf_prompt": {
            "text": FIXED_PROMPT_TEXT, "ids": FIXED_PROMPT_IDS,
            "ids_sha256": sha256_text(json.dumps(FIXED_PROMPT_IDS)),
            "pp_tokens": PP_TOKENS, "prefill_repeats": PREFILL_REPEATS, "decode_steps": DECODE_STEPS,
            "parity_tokens": PARITY_TOKENS, "fused_parity_tokens": FUSED_PARITY_TOKENS,
            "prompt_sha256": sha256_text(json.dumps(PERF_PROMPT_IDS)),
            "prompt_len": len(PERF_PROMPT_IDS),
        },
        "matrices": rows,
        "matrix_count": len(rows),
        "total_matrix_params": total_params,
        "total_dense_bytes": total_params * 2,
        "reference_run49": RUN49,
    }
    if sel["perf_prompt"]["prompt_sha256"] != PERF_PROMPT_SHA256:
        raise X.PackError("perf prompt sha256 mismatch (frozen constant)")
    txt = selection_manifest_text(sel)
    sel["selection_manifest_sha256"] = sha256_text(txt)
    sel["selection_manifest"] = txt
    return sel


def validate_probe_obj(raw: dict) -> tuple[bool, list[str]]:
    errs = []
    if not isinstance(raw, dict):
        return False, ["probe receipt is not an object"]
    if raw.get("ok") is not True or raw.get("kind") != "exl3_dense_decode_remediation_probe":
        errs.append("probe ok/kind invalid")
    if not _int_pos(raw.get("checks")) or raw.get("failed") != 0:
        errs.append("probe checks/failed invalid")
    if not isinstance(raw.get("error"), str):
        errs.append("probe error field invalid")
    s = raw.get("selection")
    if not isinstance(s, dict):
        return False, errs + ["probe selection missing"]
    if (s.get("pp_tokens") != PP_TOKENS or s.get("prefill_repeats") != PREFILL_REPEATS or
            s.get("decode_steps") != DECODE_STEPS or s.get("parity_tokens") != PARITY_TOKENS or
            s.get("fused_parity_tokens") != FUSED_PARITY_TOKENS):
        errs.append("probe selection frozen values mismatch")
    M = s.get("matrices")
    if not _int_pos(M):
        errs.append("probe selection matrices invalid")
        M = 0
    if not _num(raw.get("setup_s")) or raw["setup_s"] <= 0.0:
        errs.append(f"probe setup_s invalid: {raw.get('setup_s')!r}")
    if not _int_pos(raw.get("threads")):
        errs.append(f"probe threads invalid: {raw.get('threads')!r}")
    load = raw.get("load") or {}
    if not isinstance(load, dict):
        errs.append("probe load missing")
    else:
        for k in ("exl3_s",):
            if not _num(load.get(k)) or load[k] <= 0.0:
                errs.append(f"load {k} invalid: {load.get(k)!r}")
        for k in ("dense_bf16_s", "dense_f16_s"):
            if not _num(load.get(k)) or load[k] < 0.0:
                errs.append(f"load {k} invalid: {load.get(k)!r}")
        for k in ("exl3_blob_bytes", "dense_bf16_bytes", "dense_f16_bytes"):
            if not _int_pos(load.get(k)):
                errs.append(f"load {k} invalid")
    setup = raw.get("setup") or {}
    if not isinstance(setup, dict) or not isinstance(setup.get("dense_cache"), dict):
        errs.append("probe setup.dense_cache missing")
    else:
        for key in ("bf16", "f16"):
            c = setup["dense_cache"].get(key)
            if not isinstance(c, dict) or not isinstance(c.get("hit"), bool) or not isinstance(c.get("saved"), bool):
                errs.append(f"probe setup.dense_cache.{key} invalid")
            elif (not _num(c.get("write_s")) or c["write_s"] < 0.0 or
                  not isinstance(c.get("key"), str) or len(c["key"]) != 16 or
                  any(ch not in "0123456789abcdef" for ch in c["key"])):
                errs.append(f"probe setup.dense_cache.{key} fields invalid")
    pf = raw.get("prefill") or {}
    if not isinstance(pf, dict):
        errs.append("probe prefill missing")
    else:
        for k in ("baseline_s", "dense_bf16_s", "cached_fp16_s", "baseline_tok_s", "dense_bf16_tok_s",
                  "cached_fp16_tok_s"):
            if not _num(pf.get(k)) or pf[k] <= 0.0:
                errs.append(f"prefill {k} invalid: {pf.get(k)!r}")
        if pf.get("repeats") != PREFILL_REPEATS or pf.get("tokens") != PP_TOKENS * PREFILL_REPEATS:
            errs.append("prefill repeats/tokens mismatch")
        exp = M * PREFILL_REPEATS
        if not (pf.get("baseline_dequant_calls") == exp and pf.get("baseline_gemm_calls") == exp and
                pf.get("dense_bf16_gemm_calls") == exp and pf.get("cached_fp16_gemm_calls") == exp and
                pf.get("cached_dequant_calls") == 0):
            errs.append(f"prefill counters invalid: expect baseline dequant/gemm=={exp}, cached dequant==0")
    dc = raw.get("decode") or {}
    if not isinstance(dc, dict):
        errs.append("probe decode missing")
    else:
        for k in ("baseline_s", "dense_bf16_s", "cached_fp16_s", "fused_s", "baseline_tok_s",
                  "dense_bf16_tok_s", "cached_fp16_tok_s", "fused_tok_s"):
            if not _num(dc.get(k)) or dc[k] <= 0.0:
                errs.append(f"decode {k} invalid: {dc.get(k)!r}")
        if dc.get("steps") != DECODE_STEPS:
            errs.append("decode steps mismatch")
        expd = M * DECODE_STEPS
        if not (dc.get("baseline_dequant_calls") == expd and dc.get("baseline_gemm_calls") == expd):
            errs.append(f"decode baseline counters invalid: expect {expd}")
        if not (dc.get("dense_bf16_gemm_calls") == expd and dc.get("cached_fp16_gemm_calls") == expd):
            errs.append(f"decode cached/bf16 gemm counters invalid: expect {expd}")
        if not (dc.get("cache_decode_dequant_calls") == 0 and dc.get("fused_dequant_calls") == 0):
            errs.append("decode cross-step cache/fused dequant counters must be zero")
        if not (dc.get("fused_gemv_calls") == expd):
            errs.append(f"decode fused_gemv_calls invalid: expect {expd}")
        f16_hit = (((setup.get("dense_cache") or {}).get("f16") or {}).get("hit")
                   if isinstance(setup, dict) else None)
        want_mat = 0 if f16_hit is True else M
        if dc.get("cache_materialize_dequant_calls") != want_mat:
            errs.append(f"decode cache_materialize_dequant_calls {dc.get('cache_materialize_dequant_calls')!r} "
                        f"!= {want_mat} (hit={f16_hit})")
    dec = raw.get("decision")
    if not isinstance(dec, dict):
        errs.append("probe decision missing")
    else:
        if dec.get("cached_min_ratio") != CACHED_MIN_RATIO or dec.get("fused_min_tok_s") != FUSED_MIN_TOK_S:
            errs.append("probe decision frozen threshold mismatch")
        for k in ("cached_ratio", "cached_vs_baseline", "fused_vs_baseline"):
            if not _num(dec.get(k)) or dec[k] < 0.0:
                errs.append(f"probe decision {k} invalid")
        try:
            want_ratio = float(dc["cached_fp16_tok_s"]) / float(dc["dense_bf16_tok_s"])
            if abs(float(dec["cached_ratio"]) - want_ratio) > 1e-4:
                errs.append("probe decision cached_ratio inconsistent")
            if abs(float(dec["cached_vs_baseline"]) - float(dc["cached_fp16_tok_s"]) /
                   float(dc["baseline_tok_s"])) > 1e-4:
                errs.append("probe decision cached_vs_baseline inconsistent")
            if abs(float(dec["fused_vs_baseline"]) - float(dc["fused_tok_s"]) /
                   float(dc["baseline_tok_s"])) > 1e-4:
                errs.append("probe decision fused_vs_baseline inconsistent")
            if (dec.get("cached_gate_ok") is not (want_ratio >= CACHED_MIN_RATIO)):
                errs.append("probe decision cached_gate_ok inconsistent")
            if (dec.get("fused_gate_ok") is not (float(dc["fused_tok_s"]) >= FUSED_MIN_TOK_S)):
                errs.append("probe decision fused_gate_ok inconsistent")
        except Exception:
            errs.append("probe decision consistency check failed")
    pa = raw.get("arm_parity") or {}
    if not isinstance(pa, dict):
        errs.append("probe arm_parity missing")
    else:
        if pa.get("matrices") != M or pa.get("tokens") != PARITY_TOKENS:
            errs.append("probe arm_parity matrices/tokens mismatch")
        for key in ("max_rel", "cached_max_rel", "fused_max_rel"):
            rel = pa.get(key)
            if not _num(rel) or rel < 0.0 or rel > GEMM_REL_TOL:
                errs.append(f"probe arm_parity {key} {rel!r} outside 0..{GEMM_REL_TOL}")
        if pa.get("tolerance") != GEMM_REL_TOL or pa.get("fused_tolerance") != GEMM_REL_TOL:
            errs.append("probe arm_parity tolerance mismatch")
        if pa.get("fused_tokens") != FUSED_PARITY_TOKENS:
            errs.append("probe arm_parity fused_tokens mismatch")
        for k in ("finite", "repeat_bitwise", "cached_finite", "cached_repeat_bitwise", "fused_finite",
                  "fused_repeat_bitwise"):
            if pa.get(k) is not True:
                errs.append(f"probe arm_parity {k} must be true")
    neg = raw.get("negctls")
    if not isinstance(neg, dict) or neg.get("ok") is not True:
        errs.append("probe negctls ok must be true")
    else:
        cases = neg.get("cases")
        if not isinstance(cases, list):
            errs.append("probe negctls.cases must be a list")
        else:
            seen = {}
            for e in cases:
                if not isinstance(e, dict) or not isinstance(e.get("name"), str):
                    errs.append("probe negctl entry invalid")
                    continue
                if e.get("ok") is not True:
                    errs.append(f"probe runtime negctl {e.get('name')} not ok")
                seen[e["name"]] = e.get("ok") is True
            for name in RUNTIME_NEGCTLS:
                if seen.get(name) is not True:
                    errs.append(f"probe runtime negctl missing/not ok: {name}")
            extra = sorted(set(seen) - set(RUNTIME_NEGCTLS))
            if extra:
                errs.append(f"probe unknown runtime negctl names: {extra}")
    return not errs, errs


def _check_perf_negctls(neg, require_planted=True) -> list[str]:
    errs = []
    if not isinstance(neg, dict) or neg.get("ok") is not True:
        return ["perf negctls ok must be true"]
    rt = neg.get("runtime")
    if not isinstance(rt, list):
        errs.append("perf negctls.runtime must be a list")
    else:
        seen = {}
        for e in rt:
            if not isinstance(e, dict) or not isinstance(e.get("name"), str):
                errs.append("perf negctls.runtime entry invalid")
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
    if require_planted:
        pl = neg.get("planted")
        if not isinstance(pl, list):
            errs.append("perf negctls.planted must be a list")
        else:
            seenp = {}
            for e in pl:
                if not isinstance(e, dict) or not isinstance(e.get("name"), str):
                    errs.append("perf negctls.planted entry invalid")
                    continue
                if e.get("rc") != 1 or e.get("ok") is not True:
                    errs.append(f"planted negctl {e.get('name')} rc/ok invalid")
                seenp[e["name"]] = (e.get("rc") == 1 and e.get("ok") is True)
            for name in PLANTED_NEGCTLS:
                if seenp.get(name) is not True:
                    errs.append(f"planted negctl missing/not rc1: {name}")
            extra = sorted(set(seenp) - set(PLANTED_NEGCTLS))
            if extra:
                errs.append(f"unknown planted negctl names: {extra}")
    return errs


def validate_gate_receipt_obj(rec, require_planted=True) -> tuple[bool, list[str]]:
    errs = []
    if not isinstance(rec, dict):
        return False, ["receipt is not a JSON object"]
    if rec.get("ok") is not True or rec.get("gate") != EXPECTED_GATE:
        errs.append("ok/gate mismatch")
    cfg = rec.get("model_config")
    if not isinstance(cfg, dict) or cfg.get("model_type") != "lfm3":
        errs.append("model_config model_type lfm3 missing")
    else:
        for k in ("n_embd", "q_dim", "kv_dim", "n_ff", "num_hidden_layers"):
            if not _int_pos(cfg.get(k)):
                errs.append(f"model_config {k} invalid")
    fp = rec.get("fixed_prompt")
    if (not isinstance(fp, dict) or fp.get("ids") != FIXED_PROMPT_IDS or
            fp.get("length") != len(FIXED_PROMPT_IDS) or fp.get("text") != FIXED_PROMPT_TEXT):
        errs.append("fixed_prompt ids/length/text mismatch")
    pp = rec.get("perf_prompt")
    if not isinstance(pp, dict):
        errs.append("perf_prompt missing")
    else:
        if (pp.get("pp_tokens") != PP_TOKENS or pp.get("prefill_repeats") != PREFILL_REPEATS or
                pp.get("decode_steps") != DECODE_STEPS or pp.get("parity_tokens") != PARITY_TOKENS or
                pp.get("fused_parity_tokens") != FUSED_PARITY_TOKENS):
            errs.append("perf_prompt frozen selection values mismatch")
        if pp.get("ids") != FIXED_PROMPT_IDS or pp.get("prompt_len") != len(PERF_PROMPT_IDS):
            errs.append("perf_prompt ids/len mismatch")
        if pp.get("prompt_sha256") != PERF_PROMPT_SHA256:
            errs.append("perf_prompt sha256 mismatch")
        if not _hex64(pp.get("ids_sha256")):
            errs.append("perf_prompt ids_sha256 invalid")
    if not _hex64(rec.get("pack_sha256")):
        errs.append("pack_sha256 invalid")
    if not _hex64(rec.get("selection_sha256")):
        errs.append("selection_sha256 invalid")
    perf = rec.get("perf")
    if not isinstance(perf, dict) or perf.get("ok") is not True:
        errs.append("perf missing/not ok")
    else:
        if perf.get("mode") != "MEASURE":
            errs.append("perf mode must be MEASURE")
        if perf.get("isolation_verified") is not True:
            errs.append("perf isolation_verified must be true")
        if not _num(perf.get("setup_s")) or perf["setup_s"] <= 0.0:
            errs.append(f"perf setup_s invalid: {perf.get('setup_s')!r}")
        if not _int_pos(perf.get("threads")):
            errs.append(f"perf threads invalid: {perf.get('threads')!r}")
        M = perf.get("matrices")
        if not _int_pos(M):
            errs.append("perf matrices invalid")
            M = 0
        load = perf.get("load")
        if not isinstance(load, dict):
            errs.append("perf load missing")
        else:
            if not _num(load.get("exl3_s")) or load["exl3_s"] <= 0.0:
                errs.append("perf load exl3_s invalid")
            for k in ("dense_bf16_s", "dense_f16_s"):
                if not _num(load.get(k)) or load[k] < 0.0:
                    errs.append(f"perf load {k} invalid")
            for k in ("exl3_blob_bytes", "dense_bf16_bytes", "dense_f16_bytes"):
                if not _int_pos(load.get(k)):
                    errs.append(f"perf load {k} invalid")
        pf = perf.get("prefill")
        if not isinstance(pf, dict):
            errs.append("perf prefill missing")
        else:
            for k in ("baseline_s", "dense_bf16_s", "cached_fp16_s", "baseline_tok_s", "dense_bf16_tok_s",
                      "cached_fp16_tok_s"):
                if not _num(pf.get(k)) or pf[k] <= 0.0:
                    errs.append(f"perf prefill {k} invalid")
            if pf.get("repeats") != PREFILL_REPEATS or pf.get("tokens") != PP_TOKENS * PREFILL_REPEATS:
                errs.append("perf prefill repeats/tokens mismatch")
            exp = M * PREFILL_REPEATS
            if not (pf.get("baseline_dequant_calls") == exp and pf.get("baseline_gemm_calls") == exp and
                    pf.get("dense_bf16_gemm_calls") == exp and pf.get("cached_fp16_gemm_calls") == exp and
                    pf.get("cached_dequant_calls") == 0):
                errs.append("perf prefill counters mismatch")
        dc = perf.get("decode")
        if not isinstance(dc, dict):
            errs.append("perf decode missing")
        else:
            for k in ("baseline_s", "dense_bf16_s", "cached_fp16_s", "fused_s", "baseline_tok_s",
                      "dense_bf16_tok_s", "cached_fp16_tok_s", "fused_tok_s"):
                if not _num(dc.get(k)) or dc[k] <= 0.0:
                    errs.append(f"perf decode {k} invalid")
            if dc.get("steps") != DECODE_STEPS:
                errs.append("perf decode steps mismatch")
            expd = M * DECODE_STEPS
            if not (dc.get("baseline_dequant_calls") == expd and dc.get("baseline_gemm_calls") == expd and
                    dc.get("dense_bf16_gemm_calls") == expd and dc.get("cached_fp16_gemm_calls") == expd and
                    dc.get("fused_gemv_calls") == expd):
                errs.append("perf decode counters mismatch")
            if not (dc.get("cache_decode_dequant_calls") == 0 and dc.get("fused_dequant_calls") == 0):
                errs.append("perf decode cache/fused dequant counters must be zero")
            if dc.get("cache_materialize_dequant_calls") not in (0, M):
                errs.append("perf decode cache_materialize_dequant_calls invalid")
            try:
                ratio = float(dc["cached_fp16_tok_s"]) / float(dc["dense_bf16_tok_s"])
                if ratio < CACHED_MIN_RATIO:
                    errs.append(f"perf cached decode ratio {ratio:.4f} < frozen gate {CACHED_MIN_RATIO}")
                if float(dc["fused_tok_s"]) < FUSED_MIN_TOK_S:
                    errs.append(f"perf fused decode {dc['fused_tok_s']} < frozen gate {FUSED_MIN_TOK_S} tok/s")
            except Exception:
                errs.append("perf decode gate ratio check failed")
        dec = perf.get("decision")
        if not isinstance(dec, dict):
            errs.append("perf decision missing")
        else:
            if dec.get("cached_min_ratio") != CACHED_MIN_RATIO or dec.get("fused_min_tok_s") != FUSED_MIN_TOK_S:
                errs.append("perf decision threshold mismatch")
            for k in ("cached_ratio", "cached_vs_baseline", "fused_vs_baseline"):
                if not _num(dec.get(k)) or dec[k] < 0.0:
                    errs.append(f"perf decision {k} invalid")
            if dec.get("cached_gate_ok") is not True or dec.get("fused_gate_ok") is not True:
                errs.append("perf decision gate not both true (no threshold relaxation)")
            try:
                ratio = float(dc["cached_fp16_tok_s"]) / float(dc["dense_bf16_tok_s"])
                if (abs(float(dec["cached_ratio"]) - ratio) > 1e-4 or
                        (ratio >= CACHED_MIN_RATIO) != bool(dec.get("cached_gate_ok")) or
                        (float(dc["fused_tok_s"]) >= FUSED_MIN_TOK_S) != bool(dec.get("fused_gate_ok"))):
                    errs.append("perf decision consistency mismatch")
            except Exception:
                errs.append("perf decision consistency check failed")
        ap = perf.get("arm_parity")
        if not isinstance(ap, dict):
            errs.append("perf arm_parity missing")
        else:
            if ap.get("matrices") != M or ap.get("tokens") != PARITY_TOKENS:
                errs.append("perf arm_parity matrices/tokens mismatch")
            for key in ("max_rel", "cached_max_rel", "fused_max_rel"):
                rel = ap.get(key)
                if not _num(rel) or rel < 0.0 or rel > GEMM_REL_TOL:
                    errs.append(f"perf arm_parity {key} outside 0..{GEMM_REL_TOL}")
            if ap.get("tolerance") != GEMM_REL_TOL or ap.get("fused_tolerance") != GEMM_REL_TOL:
                errs.append("perf arm_parity tolerance mismatch")
            if ap.get("fused_tokens") != FUSED_PARITY_TOKENS:
                errs.append("perf arm_parity fused_tokens mismatch")
            for k in ("finite", "repeat_bitwise", "cached_finite", "cached_repeat_bitwise", "fused_finite",
                      "fused_repeat_bitwise"):
                if ap.get(k) is not True:
                    errs.append(f"perf arm_parity {k} must be true")
        pr = perf.get("probe")
        if (not isinstance(pr, dict) or pr.get("ok") is not True or pr.get("rc") != 0 or
                not _int_pos(pr.get("checks")) or pr.get("failed") != 0):
            errs.append("perf probe status invalid")
        errs.extend(_check_perf_negctls(perf.get("probe_negctls"), require_planted=require_planted))
    np = rec.get("numeric_parity")
    if not isinstance(np, dict) or np.get("ok") is not True:
        errs.append("numeric_parity missing/not ok")
    else:
        if np.get("pack_sha256") != rec.get("pack_sha256"):
            errs.append("numeric_parity pack_sha256 does not match receipt")
        if np.get("executed") is not True or np.get("finite_exl3") is not True or np.get("finite_bf16") is not True:
            errs.append("numeric_parity executed/finite invalid")
        if np.get("repeat_bitwise") is not True:
            errs.append("numeric_parity repeat_bitwise must be true")
        tp = np.get("token_parity") is True
        lr = np.get("logits_rel")
        if not isinstance(np.get("token_parity"), bool):
            errs.append("numeric_parity token_parity must be bool")
        if not _num(lr) or lr < 0.0:
            errs.append(f"numeric_parity logits_rel invalid: {lr!r}")
            lr = None
        if not (tp or (lr is not None and lr <= LOGITS_REL_TOL)):
            errs.append(f"numeric_parity accept failed: token_parity={tp} logits_rel={lr!r}")
        if np.get("logits_rel_tol") != LOGITS_REL_TOL:
            errs.append("numeric_parity logits_rel_tol mismatch")
        am = np.get("accept_mode")
        if am not in ("token_parity", "logits_rel"):
            errs.append("numeric_parity accept_mode invalid")
        if tp and am != "token_parity":
            errs.append("numeric_parity accept_mode should be token_parity when token_parity true")
        if (not tp) and am != "logits_rel":
            errs.append("numeric_parity accept_mode must be logits_rel when token_parity false")
        m, d, g = np.get("matrices"), np.get("dequant_calls"), np.get("gemm_calls")
        if not (_int_pos(m) and m == d == g and np.get("expected_matrices") == m):
            errs.append("numeric_parity counters not dequant-once")
        if not _int_pos(np.get("scheduled_rows")):
            errs.append("numeric_parity scheduled_rows invalid")
        if np.get("tokens_exl3") != np.get("tokens_bf16") and not tp:
            errs.append("numeric_parity tokens_bf16 mismatch without token_parity")
        neg = np.get("probe_negctls")
        if not isinstance(neg, dict) or neg.get("ok") is not True:
            errs.append("numeric_parity probe_negctls ok must be true")
        elif require_planted:
            rt = neg.get("runtime")
            pl = neg.get("planted")
            rt_names = set(e.get("name") for e in rt if isinstance(e, dict)) if isinstance(rt, list) else set()
            pl_names = set(e.get("name") for e in pl if isinstance(e, dict)) if isinstance(pl, list) else set()
            rt_ok = bool(isinstance(rt, list) and len(rt) == len(B.RUNTIME_NEGCTLS) and
                         rt_names == set(B.RUNTIME_NEGCTLS) and
                         all(isinstance(e, dict) and e.get("ok") is True for e in rt))
            pl_ok = bool(isinstance(pl, list) and len(pl) == len(B.PLANTED_NEGCTLS) and
                         pl_names == set(B.PLANTED_NEGCTLS) and
                         all(isinstance(e, dict) and e.get("rc") == 1 and e.get("ok") is True for e in pl))
            if not rt_ok:
                errs.append("numeric_parity runtime probe_negctls invalid/names mismatch")
            if not pl_ok:
                errs.append("numeric_parity planted probe_negctls invalid/names mismatch")
    sw = rec.get("switches")
    if (not isinstance(sw, dict) or sw.get("pass") is not True or sw.get("registered") != 852 or
            sw.get("ceiling") != 852):
        errs.append("switches must be pass true 852/852")
    dct = rec.get("doc_citations")
    if not isinstance(dct, dict) or dct.get("pass") is not True:
        errs.append("doc_citations must be pass true")
    pv = rec.get("prevalidation")
    if (not isinstance(pv, dict) or pv.get("ok") is not True or pv.get("admission_ready") is not True or
            pv.get("compile_mode") != "full_compile" or not _hex64(pv.get("script_sha256"))):
        errs.append("prevalidation must be ok admission_ready full_compile with script_sha256")
    gg = rec.get("gpu_gate_receipt")
    if (not isinstance(gg, dict) or gg.get("exit_code") != 0 or not _int_pos(gg.get("samples_n"))):
        errs.append("gpu_gate_receipt invalid")
    else:
        psi, mem = gg.get("psi_mem_avg10_max"), gg.get("mem_available_min_gib")
        if not _num(psi) or psi < 0.0 or psi > PSI_ABORT:
            errs.append(f"gpu_gate_receipt psi {psi!r} outside 0..{PSI_ABORT}")
        if not _num(mem) or mem < MEM_ABORT_GIB:
            errs.append(f"gpu_gate_receipt mem {mem!r} < {MEM_ABORT_GIB}")
        gb = gg.get("gpu_busy_pct") or {}
        mean = gb.get("mean") if isinstance(gb, dict) else None
        if not _num(mean) or mean < GPU_FLOOR_MEAN_PCT:
            errs.append(f"gpu_gate_receipt gpu_busy mean {mean!r} < floor {GPU_FLOOR_MEAN_PCT}")
        ar = gg.get("gpu_active_ratio")
        if not _num(ar) or ar < GPU_ACTIVE_RATIO_MIN:
            errs.append(f"gpu_gate_receipt gpu_active_ratio {ar!r} < {GPU_ACTIVE_RATIO_MIN}")
        flags = gg.get("flags")
        if not isinstance(flags, list) or "LOW_GPU_UTIL" in flags or "NO_GPU_SENSOR" in flags or \
                "LOW_GPU_ACTIVE_RATIO" in flags:
            errs.append(f"gpu_gate_receipt flags invalid: {flags!r}")
    if rec.get("isolation_verified") is not True:
        errs.append("isolation_verified must be true")
    iso = rec.get("isolation")
    if not isinstance(iso, dict):
        errs.append("isolation block missing")
    else:
        if iso.get("driver_owned") is not True or iso.get("phase_scope") != "measure_only":
            errs.append("isolation driver_owned/phase_scope invalid")
        for k in ("isolation_verified", "cleanup_verified", "hud_paused", "hud_restored", "targets_clear"):
            if iso.get(k) is not True:
                errs.append(f"isolation {k} must be true")
        for k in ("enter_rc", "status_rc", "hud_stop_rc", "exit_rc", "hud_start_rc"):
            v = iso.get(k)
            if not isinstance(v, int) or isinstance(v, bool) or v != 0:
                errs.append(f"isolation {k} must be 0: {v!r}")
        ss = iso.get("stopped_services")
        if not isinstance(ss, list) or any(not isinstance(x, str) or not x for x in ss):
            errs.append("isolation stopped_services invalid")
        psi_iso = iso.get("psi_max")
        if not _num(psi_iso) or psi_iso < 0.0 or psi_iso > PSI_ABORT:
            errs.append(f"isolation psi_max {psi_iso!r} outside 0..{PSI_ABORT}")
        if not isinstance(iso.get("window_ack"), str) or not iso.get("window_ack"):
            errs.append("isolation window_ack missing")
        if not isinstance(iso.get("utc"), str) or not iso.get("utc"):
            errs.append("isolation utc missing")
    outer = rec.get("outer_gpu_gate_receipt")
    if outer != f"{EXPECTED_GATE}--driver-all.json":
        errs.append(f"outer_gpu_gate_receipt missing/invalid: {outer!r}")
    if rec.get("outer_gpu_gate_receipt_role") != "non_measured_outer_wrapper_build_plus_measure_not_floor_gated":
        errs.append("outer_gpu_gate_receipt_role missing/invalid")
    return not errs, errs


def phase_select(a) -> int:
    try:
        sel = select_pack(pathlib.Path(a.pack))
    except Exception as e:
        print(f"SELECT FAIL: {e}", file=sys.stderr)
        return 1
    workdir = pathlib.Path(a.workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    manifest = workdir / "selection.txt"
    manifest.write_text(sel["selection_manifest"])
    if a.receipt:
        out = pathlib.Path(a.receipt)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(sel, indent=1, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps({"phase": "select", "ok": True, "matrix_count": sel["matrix_count"],
                      "total_matrix_params": sel["total_matrix_params"], "pack_sha256": sel["pack_sha256"],
                      "selection_manifest": str(manifest),
                      "selection_manifest_sha256": sel["selection_manifest_sha256"],
                      "prompt_sha256": sel["perf_prompt"]["prompt_sha256"]}, sort_keys=True))
    return 0


def phase_measure(a) -> int:
    workdir = pathlib.Path(a.workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    sel_json = pathlib.Path(a.selection) if a.selection else None
    if sel_json and sel_json.is_file():
        sel = json.loads(sel_json.read_text())
    else:
        sel = select_pack(pathlib.Path(a.pack))
        sel_json = workdir / "selection.json"
        sel_json.write_text(json.dumps(sel, indent=1, sort_keys=True) + "\n")
    manifest = workdir / "selection.txt"
    manifest.write_text(sel["selection_manifest"])
    raw_path = pathlib.Path(a.raw_receipt) if a.raw_receipt else workdir / "probe_raw.json"
    cmd = [a.probe, "--pack", a.pack, "--select", str(manifest), "--workdir", str(workdir),
           "--receipt", str(raw_path)]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=int(a.timeout))
    (workdir / "probe.log").write_text((p.stdout or "") + (p.stderr or ""))
    try:
        raw = json.loads(raw_path.read_text())
    except Exception:
        raw = {}
    pok, perrs = validate_probe_obj(raw)
    ok = bool(p.returncode == 0 and pok)
    rec = {
        "ok": ok, "phase": "measure", "probe_rc": p.returncode, "probe_errors": perrs,
        "pack_sha256": sel["pack_sha256"], "selection_sha256": sel["selection_manifest_sha256"],
        "model_config": sel["model_config"], "fixed_prompt": sel["fixed_prompt"],
        "perf_prompt": sel["perf_prompt"],
        "selection": {
            "pp_tokens": sel["perf_prompt"]["pp_tokens"],
            "prefill_repeats": sel["perf_prompt"]["prefill_repeats"],
            "decode_steps": sel["perf_prompt"]["decode_steps"],
            "parity_tokens": sel["perf_prompt"]["parity_tokens"],
            "fused_parity_tokens": sel["perf_prompt"]["fused_parity_tokens"],
            "matrices": sel["matrix_count"],
        },
        "setup_s": raw.get("setup_s"), "threads": raw.get("threads"),
        "probe": raw,
        "utc": now_z(),
    }
    if a.receipt:
        out = pathlib.Path(a.receipt)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(rec, indent=1, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps({"phase": "measure", "ok": ok, "probe_rc": p.returncode}, sort_keys=True))
    return 0 if ok else 1


def phase_gate(a) -> int:
    rp = pathlib.Path(a.receipt)
    try:
        rec = json.loads(rp.read_text())
    except Exception as e:
        print(f"GATE FAIL: unparseable/truncated receipt {rp}: {e}")
        return 1
    ok, errs = validate_gate_receipt_obj(rec)
    if a.pack:
        try:
            if sha256_file(pathlib.Path(a.pack)) != rec.get("pack_sha256"):
                ok = False
                errs.append("pack_sha256 does not match --pack")
        except Exception as e:
            ok = False
            errs.append(f"cannot hash --pack: {e}")
    print(json.dumps({"phase": "gate", "ok": ok, "gate": EXPECTED_GATE, "errors": errs}, sort_keys=True))
    return 0 if ok else 1


def parse_prereg_frozen_hashes(path: pathlib.Path) -> dict:
    if not path.is_file():
        return {}
    out = {}
    for line in path.read_text().splitlines():
        if not line.startswith("|"):
            continue
        parts = [c.strip().strip("`") for c in line.strip().strip("|").split("|")]
        if len(parts) == 2 and _hex64(parts[1]):
            out[parts[0]] = parts[1]
    return out


def validate_baseline_hashes(prereg_map: dict, base: dict):
    errs = []
    for rel in BASELINE_FILES:
        want = prereg_map.get(rel)
        if not want:
            errs.append(f"missing PREREG row for {rel}")
        elif base.get(rel) != want:
            errs.append(f"{rel} sha mismatch (prereg {want[:12]} actual {(base.get(rel) or 'none')[:12]})")
    extra = sorted(set(prereg_map) - set(BASELINE_FILES))
    if extra:
        errs.append(f"unexpected PREREG rows: {extra}")
    return not errs, errs


def dry_run_plan() -> dict:
    base = {rel: (sha256_file(ROOT / rel) if (ROOT / rel).is_file() else None) for rel in BASELINE_FILES}
    prereg_map = parse_prereg_frozen_hashes(PREREG)
    ok, errs = validate_baseline_hashes(prereg_map, base) if prereg_map else (False, ["PREREG missing/unparsed"])
    return {
        "gate": EXPECTED_GATE,
        "thresholds": THRESHOLDS,
        "runtime_negctls": RUNTIME_NEGCTLS,
        "planted_negctls": PLANTED_NEGCTLS,
        "baseline_sha256": base,
        "perf_prompt": {"ids": FIXED_PROMPT_IDS, "pp_tokens": PP_TOKENS,
                        "sha256": sha256_text(json.dumps(PERF_PROMPT_IDS))},
        "prereg": {"path": str(PREREG), "sha256": sha256_file(PREREG) if PREREG.is_file() else None,
                   "frozen_hashes_ok": ok, "errors": errs},
    }


def phase_dry_run(a) -> int:
    plan = dry_run_plan()
    if a.pack:
        try:
            sel = select_pack(pathlib.Path(a.pack))
            plan["selection_probe"] = {"ok": True, "pack_sha256": sel["pack_sha256"],
                                       "matrix_count": sel["matrix_count"],
                                       "total_matrix_params": sel["total_matrix_params"],
                                       "total_dense_bytes": sel["total_dense_bytes"],
                                       "prompt_sha256": sel["perf_prompt"]["prompt_sha256"]}
        except Exception as e:
            plan["selection_probe"] = {"ok": False, "error": str(e)}
    print(json.dumps(plan, indent=1, sort_keys=True))
    return 0 if plan["prereg"]["frozen_hashes_ok"] else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["select", "measure", "gate", "dry-run"], required=True)
    ap.add_argument("--pack", default="")
    ap.add_argument("--probe", default="")
    ap.add_argument("--workdir", default="")
    ap.add_argument("--selection", default="")
    ap.add_argument("--raw-receipt", default="")
    ap.add_argument("--receipt", default="")
    ap.add_argument("--timeout", default="1200")
    a = ap.parse_args()
    if a.phase == "select":
        return phase_select(a)
    if a.phase == "measure":
        return phase_measure(a)
    if a.phase == "gate":
        return phase_gate(a)
    return phase_dry_run(a)


if __name__ == "__main__":
    sys.exit(main())
