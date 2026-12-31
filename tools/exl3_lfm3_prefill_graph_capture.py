#!/usr/bin/env python3
"""LFM3 dense-EXL3 prefill HIP graph capture/replay bitwise parity harness + frozen gate receipt validator
(card 1082f7, exl3-lfm3-prefill-graph-capture).

Quality-neutral FUNCTIONAL correctness harness (no throughput claims) for the LFM3 dense-EXL3 prefill path on
the existing canonical W1 lfm3_q4.exl3pack (read-only, NO downloads, NO quant/quality change):
  * capture-safe hooks + scheduled device blobs resolved in the host prepare zone (parallel host read + H2D);
  * eager path vs HIP graph capture/replay outputs BITWISE equal (memcmp), repeat bitwise;
  * node budget guard: 4096-node safe cap / ROCm 7.14.1 8192-node hang guard (include/strata/core/hip_graph_guard.hpp
    + include/strata/prefill/exl3_prompt_graph.hpp);
  * fixed prompt (unchanged 30685a prompt: "The capital of France is", ids [597,5205,302,3980,355]); numeric
    token/logit parity <= 1e-3 enforced by the unchanged 30685a tool (`tools/exl3_lfm3_realprefill.py`) in the
    same pass, using the merged 45513a parallel perf_parity probe
    (`tools/exl3_lfm3_realprefill_perf_parity_probe.cpp`, which replays a precomputed CPU w16 cache in its
    parity dequant hook) as the probe binary;
  * fail-closed negctls: 16 named runtime cases inside the probe + 6 planted compile macros (each binary rc=1)
    + the 4 30685a parity planted macros compiled into the 45513a perf_parity probe (each rc=1);
  * switches 852/docs PASS; frozen PREREG + node3 prevalidation + full_compile admission receipt;
  * upstream/forged-path refs cited in the PREREG (no source copied/downloaded).

Phases: select | graph | gate | dry-run.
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

EXPECTED_GATE = "exl3-lfm3-prefill-graph-capture"
PREREG = ROOT / "docs" / "EXL3_LFM3_PREFILL_GRAPH_CAPTURE_PREREG.md"
FIXED_PROMPT_TEXT = B.FIXED_PROMPT_TEXT
FIXED_PROMPT_IDS = list(B.FIXED_PROMPT_IDS)
PROMPT_TOKENS = 5
PARITY_TOKENS = 5
REPLAY_REPEATS = 8
NODE_CAP = 4096
HANG_GUARD_NODES = 8192
CHUNK_TARGET = 3072
DEQUANT_NODES = 3
GEMM_NODES = 1
LOGITS_REL_TOL = 1e-3
DEQUANT_REL_TOL = 1e-3
GEMM_REL_TOL = 2e-2
PSI_ABORT = 5.0
MEM_ABORT_GIB = 2.0
OUTER_ROLE = "non_measured_outer_wrapper_build_plus_functional_not_floor_gated"
VALIDATOR_VERSION = "exl3-lfm3-prefill-graph-capture-prevalidate-v1"

RUNTIME_NEGCTLS = [
    "missing_pack", "truncated_pack", "missing_selection", "empty_selection", "duplicate_selection",
    "bad_prompt_token", "missing_matrix", "half_step_refused", "non_finite_output_rejected",
    "short_scheduled_blob", "missing_scheduled_blob", "capture_zone_host_op_refused",
    "pointer_invalidation_refused", "node_budget_exceeded_refused", "replay_parity_mismatch_refused",
    "bad_geometry_dequant",
]
PLANTED_NEGCTLS = [
    "STRATA_NEGCTL_EXL3_LFM3_PREFILL_GRAPH_ALLOW_CAPTURE_ZONE_HOST_OP",
    "STRATA_NEGCTL_EXL3_LFM3_PREFILL_GRAPH_SKIP_POINTER_STABILITY",
    "STRATA_NEGCTL_EXL3_LFM3_PREFILL_GRAPH_ALLOW_SHORT_SCHEDULED_BLOB",
    "STRATA_NEGCTL_EXL3_LFM3_PREFILL_GRAPH_SKIP_NODE_GUARD",
    "STRATA_NEGCTL_EXL3_LFM3_PREFILL_GRAPH_SKIP_REPLAY_BITWISE",
    "STRATA_NEGCTL_EXL3_LFM3_PREFILL_GRAPH_SKIP_GRAPH_PARITY",
]
BASELINE_FILES = [
    "tools/exl3_lfm3_prefill_graph_capture.py",
    "tools/exl3_lfm3_prefill_graph_capture_probe.cu",
    "tools/exl3_lfm3_prefill_graph_capture_phase.py",
    "tools/exl3_lfm3_prefill_graph_capture_prereg.py",
    "tools/exl3_lfm3_prefill_graph_capture_prevalidate.py",
    "tools/test_exl3_lfm3_prefill_graph_capture.py",
    # consumed merged guards/seams (read-only provenance; both compiled sources and headers)
    "include/strata/core/hip_graph_guard.hpp",
    "include/strata/prefill/exl3_prompt_graph.hpp",
    "include/strata/prefill/exl3_dense_dispatch.hpp",
    "include/strata/prefill/exl3_integration.hpp",
    "include/strata/prefill/exl3_lfm3_model_attach.hpp",
    "include/strata/prefill/exl3_dense_loader_host.hpp",
    "include/strata/prefill/exl3_dense_wiring.hpp",
    "include/strata/prefill/exl3_prefill_wiring.hpp",
    "include/strata/prefill/exl3_prompt.hpp",
    "include/strata/kernels/exl3_dense_dequant_f16.hpp",
    "src/prefill/exl3_lfm3_model_attach.cpp",
    "src/prefill/exl3_dense_loader_host.cpp",
    "src/prefill/exl3_dense_wiring.cpp",
    "src/prefill/exl3_dense_dispatch.cpp",
    "src/prefill/exl3_dense_callsite.cpp",
    "src/prefill/exl3_prefill_wiring.cpp",
    "src/prefill/exl3_integration.cpp",
    "src/prefill/exl3_prompt.cpp",
    "src/core/exl3_loader.cpp",
    "src/core/exl3_pack.cpp",
    "src/kernels/exl3_dense_dequant_f16.cu",
    "src/kernels/exl3_wave32.cu",
    # 30685a numeric parity tool (unchanged) + 45513a parallel perf_parity probe (ACTUAL compiled probe:
    # parity_dequant_hook memcpys a precomputed CPU w16 cache); original 30685a probe is reference provenance.
    "tools/exl3_lfm3_realprefill.py",
    "tools/exl3_lfm3_realprefill_perf_parity_probe.cpp",
    "tools/exl3_lfm3_realprefill_probe.cpp",
    "docs/EXL3_LFM3_REALPREFILL_PARITY_PREREG.md",
]
THRESHOLDS = {
    "logits_rel": LOGITS_REL_TOL,
    "dequant_max_rel": DEQUANT_REL_TOL,
    "gemm_rel": GEMM_REL_TOL,
    "repeat_bitwise": True,
    "eager_vs_replay_bitwise": True,
    "replay_repeat_bitwise": True,
    "capture_safe": True,
    "node_cap": NODE_CAP,
    "hang_guard_nodes": HANG_GUARD_NODES,
    "chunk_target": CHUNK_TARGET,
    "planned_nodes_per_matrix": DEQUANT_NODES + GEMM_NODES,
    "prompt_tokens": PROMPT_TOKENS,
    "parity_tokens": PARITY_TOKENS,
    "replay_repeats": REPLAY_REPEATS,
    "mode": "FUNCTIONAL",
    "throughput_claims": False,
    "switches_registered": 852,
    "switches_ceiling": 852,
    "new_env_switches_allowed": 0,
    "psi_mem_avg10_max": PSI_ABORT,
    "mem_available_min_gib": MEM_ABORT_GIB,
}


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
    lines = [
        "# exl3_lfm3_prefill_graph_capture_selection v1",
        "version 1",
        f"prompt_tokens {sel['prompt_tokens']}",
        f"parity_tokens {sel['parity_tokens']}",
        f"replay_repeats {sel['replay_repeats']}",
        "prompt " + " ".join(str(i) for i in FIXED_PROMPT_IDS),
    ]
    for m in sel["matrices"]:
        lines.append(f"matrix {m['name']}")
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
        "prompt_tokens": PROMPT_TOKENS,
        "parity_tokens": PARITY_TOKENS,
        "replay_repeats": REPLAY_REPEATS,
        "prompt_sha256": sha256_text(json.dumps(FIXED_PROMPT_IDS)),
        "matrices": rows,
        "matrix_count": len(rows),
        "total_matrix_params": total_params,
        "total_dense_bytes": total_params * 2,
    }
    if (sel["fixed_prompt"]["ids"] != FIXED_PROMPT_IDS or
            sel["fixed_prompt"]["sha256"] != sel["prompt_sha256"]):
        raise X.PackError("fixed prompt sha256 mismatch (frozen constant)")
    txt = selection_manifest_text(sel)
    sel["selection_manifest_sha256"] = sha256_text(txt)
    sel["selection_manifest"] = txt
    return sel


def validate_probe_obj(raw: dict) -> tuple[bool, list[str]]:
    errs = []
    if not isinstance(raw, dict):
        return False, ["probe receipt is not an object"]
    if raw.get("ok") is not True or raw.get("kind") != "exl3_lfm3_prefill_graph_capture_probe":
        errs.append("probe ok/kind invalid")
    if not _int_pos(raw.get("checks")) or raw.get("failed") != 0:
        errs.append("probe checks/failed invalid")
    if not isinstance(raw.get("error"), str):
        errs.append("probe error field invalid")
    s = raw.get("selection")
    if not isinstance(s, dict):
        return False, errs + ["probe selection missing"]
    if (s.get("prompt_tokens") != PROMPT_TOKENS or s.get("parity_tokens") != PARITY_TOKENS or
            s.get("replay_repeats") != REPLAY_REPEATS):
        errs.append("probe selection frozen values mismatch")
    M = s.get("matrices")
    if not _int_pos(M):
        errs.append("probe selection matrices invalid")
        M = 0
    prompt = raw.get("prompt")
    if not isinstance(prompt, dict) or prompt.get("ids") != FIXED_PROMPT_IDS:
        errs.append("probe prompt ids mismatch")
    if not _num(raw.get("setup_s")) or raw["setup_s"] <= 0.0:
        errs.append(f"probe setup_s invalid: {raw.get('setup_s')!r}")
    if not _int_pos(raw.get("threads")):
        errs.append(f"probe threads invalid: {raw.get('threads')!r}")
    setup = raw.get("setup")
    if not isinstance(setup, dict):
        errs.append("probe setup missing")
    else:
        for k in ("host_pack_load_s", "device_load_s"):
            if not _num(setup.get(k)) or setup[k] <= 0.0:
                errs.append(f"probe setup {k} invalid: {setup.get(k)!r}")
        if setup.get("scheduled_blobs_resolved") != M or not _int_pos(setup.get("scheduled_blob_bytes")) \
                or not _int_pos(setup.get("scheduled_blob_max_bytes")):
            errs.append("probe setup scheduled blob manifest invalid")
        if setup.get("prepare_zone_ok") is not True:
            errs.append("probe setup prepare_zone_ok must be true")
    g = raw.get("graph")
    if not isinstance(g, dict):
        errs.append("probe graph missing")
    else:
        for k in ("ok", "capture_safe", "nodes_within_cap", "node_guard_ok", "graph_nodes_query_ok",
                  "graph_instantiate_ok", "pointer_stability_verified", "scheduled_blobs_ok",
                  "eager_vs_replay_bitwise", "replay_repeat_bitwise", "eager_repeat_bitwise"):
            if g.get(k) is not True:
                errs.append(f"probe graph {k} must be true")
        if g.get("node_cap") != NODE_CAP:
            errs.append(f"probe graph node_cap must be {NODE_CAP}")
        if g.get("hang_guard_nodes") != HANG_GUARD_NODES:
            errs.append(f"probe graph hang_guard_nodes must be {HANG_GUARD_NODES}")
        if g.get("chunk_target") != CHUNK_TARGET:
            errs.append(f"probe graph chunk_target must be {CHUNK_TARGET}")
        want_planned = (DEQUANT_NODES + GEMM_NODES) * M
        if g.get("planned_nodes") != want_planned:
            errs.append(f"probe graph planned_nodes {g.get('planned_nodes')!r} != {want_planned}")
        if not _int_pos(g.get("planned_chunks")):
            errs.append("probe graph planned_chunks invalid")
        cn = g.get("captured_nodes")
        if not _int_pos(cn) or cn > NODE_CAP or cn < M:
            errs.append(f"probe graph captured_nodes invalid: {cn!r}")
        if g.get("replay_repeats") != REPLAY_REPEATS:
            errs.append("probe graph replay_repeats mismatch")
        if not _num(g.get("elapsed_s")) or g["elapsed_s"] < 0.0:
            errs.append("probe graph elapsed_s invalid")
        cz = g.get("capture_zone")
        if not isinstance(cz, dict):
            errs.append("probe graph capture_zone missing")
        else:
            if cz.get("host_ops_inside_capture") != 0:
                errs.append("probe graph capture_zone host_ops_inside_capture must be 0")
            for k in ("capture_ops_refused_all", "capture_safe"):
                if cz.get(k) is not True:
                    errs.append(f"probe graph capture_zone {k} must be true")
        hk = g.get("hooks")
        if not isinstance(hk, dict):
            errs.append("probe graph hooks missing")
        else:
            want = {"eager_dequant_calls": 2 * M, "eager_gemm_calls": 2 * M,
                    "capture_dequant_calls": M, "capture_gemm_calls": M,
                    "replay_dequant_calls": 0, "replay_gemm_calls": 0}
            for k, v in want.items():
                if hk.get(k) != v:
                    errs.append(f"probe graph hooks {k} {hk.get(k)!r} != {v}")
    pa = raw.get("parity")
    if not isinstance(pa, dict):
        errs.append("probe parity missing")
    else:
        if pa.get("matrices") != M or pa.get("tokens") != PROMPT_TOKENS:
            errs.append("probe parity matrices/tokens mismatch")
        rel = pa.get("max_rel")
        if not _num(rel) or rel < 0.0 or rel > GEMM_REL_TOL:
            errs.append(f"probe parity max_rel {rel!r} outside 0..{GEMM_REL_TOL}")
        if pa.get("tolerance") != GEMM_REL_TOL:
            errs.append("probe parity tolerance mismatch")
        for k in ("finite", "repeat_bitwise", "eager_vs_replay_bitwise", "replay_repeat_bitwise",
                  "eager_repeat_bitwise", "dequant_once"):
            if pa.get(k) is not True:
                errs.append(f"probe parity {k} must be true")
        if pa.get("dequant_calls_per_matrix_per_pass") != 1 or pa.get("gemm_calls_per_matrix_per_pass") != 1:
            errs.append("probe parity per-matrix counters invalid")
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


def _runtime_ok(rt, names) -> bool:
    if not isinstance(rt, list) or len(rt) != len(names):
        return False
    seen = {}
    for e in rt:
        if not isinstance(e, dict) or not isinstance(e.get("name"), str) or e.get("ok") is not True:
            return False
        seen[e["name"]] = True
    return set(seen) == set(names)


def _planted_ok(pl, names) -> bool:
    if not isinstance(pl, list) or len(pl) != len(names):
        return False
    seen = {}
    for e in pl:
        if not isinstance(e, dict) or not isinstance(e.get("name"), str):
            return False
        if e.get("rc") != 1 or e.get("ok") is not True:
            return False
        seen[e["name"]] = True
    return set(seen) == set(names)


def _check_graph_negctls(neg, require_planted=True) -> list[str]:
    errs = []
    if not isinstance(neg, dict) or neg.get("ok") is not True:
        return ["graph negctls ok must be true"]
    rt = neg.get("runtime")
    if not isinstance(rt, list):
        errs.append("graph negctls.runtime must be a list")
    else:
        seen = {}
        for e in rt:
            if not isinstance(e, dict) or not isinstance(e.get("name"), str):
                errs.append("graph negctls.runtime entry invalid")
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
            errs.append("graph negctls.planted must be a list")
        else:
            seenp = {}
            for e in pl:
                if not isinstance(e, dict) or not isinstance(e.get("name"), str):
                    errs.append("graph negctls.planted entry invalid")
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
    if rec.get("mode") != "FUNCTIONAL" or rec.get("pass_class") != "FUNCTIONAL":
        errs.append("mode/pass_class must be FUNCTIONAL")
    if rec.get("throughput_claims") is not False:
        errs.append("throughput_claims must be false (FUNCTIONAL pass)")
    cfg = rec.get("model_config")
    if not isinstance(cfg, dict) or cfg.get("model_type") != "lfm3":
        errs.append("model_config model_type lfm3 missing")
    else:
        for k in ("n_embd", "q_dim", "kv_dim", "n_ff", "num_hidden_layers"):
            if not _int_pos(cfg.get(k)):
                errs.append(f"model_config {k} invalid")
    fp = rec.get("fixed_prompt")
    if (not isinstance(fp, dict) or fp.get("ids") != FIXED_PROMPT_IDS or
            fp.get("length") != len(FIXED_PROMPT_IDS) or fp.get("text") != FIXED_PROMPT_TEXT or
            fp.get("sha256") != sha256_text(json.dumps(FIXED_PROMPT_IDS))):
        errs.append("fixed_prompt ids/length/text/sha256 mismatch")
    if not _hex64(rec.get("pack_sha256")):
        errs.append("pack_sha256 invalid")
    if not _hex64(rec.get("selection_sha256")):
        errs.append("selection_sha256 invalid")
    g = rec.get("graph")
    if not isinstance(g, dict) or g.get("ok") is not True:
        errs.append("graph block missing/not ok")
    else:
        if g.get("mode") != "FUNCTIONAL":
            errs.append("graph mode must be FUNCTIONAL")
        if g.get("isolation_verified") is not True:
            errs.append("graph isolation_verified must be true")
        if not _num(g.get("setup_s")) or g["setup_s"] <= 0.0:
            errs.append(f"graph setup_s invalid: {g.get('setup_s')!r}")
        if not _int_pos(g.get("threads")):
            errs.append(f"graph threads invalid: {g.get('threads')!r}")
        if not _num(g.get("elapsed_s")) or g["elapsed_s"] < 0.0:
            errs.append("graph elapsed_s invalid")
        M = g.get("matrices")
        if not _int_pos(M):
            errs.append("graph matrices invalid")
            M = 0
        if g.get("node_cap") != NODE_CAP or g.get("hang_guard_nodes") != HANG_GUARD_NODES:
            errs.append("graph node cap / hang guard mismatch")
        if g.get("chunk_target") != CHUNK_TARGET:
            errs.append("graph chunk target mismatch")
        want_planned = (DEQUANT_NODES + GEMM_NODES) * M
        if g.get("planned_nodes") != want_planned:
            errs.append("graph planned_nodes mismatch")
        if not _int_pos(g.get("planned_chunks")):
            errs.append("graph planned_chunks invalid")
        cn = g.get("captured_nodes")
        if not _int_pos(cn) or cn > NODE_CAP or cn < M:
            errs.append(f"graph captured_nodes invalid: {cn!r}")
        for k in ("capture_safe", "nodes_within_cap", "node_guard_ok", "graph_nodes_query_ok",
                  "graph_instantiate_ok", "pointer_stability_verified", "scheduled_blobs_ok",
                  "eager_vs_replay_bitwise", "replay_repeat_bitwise", "eager_repeat_bitwise"):
            if g.get(k) is not True:
                errs.append(f"graph {k} must be true")
        if g.get("replay_repeats") != REPLAY_REPEATS:
            errs.append("graph replay_repeats mismatch")
        cz = g.get("capture_zone")
        if not isinstance(cz, dict):
            errs.append("graph capture_zone missing")
        else:
            if cz.get("host_ops_inside_capture") != 0:
                errs.append("graph capture_zone host_ops_inside_capture must be 0")
            for k in ("capture_ops_refused_all", "capture_safe"):
                if cz.get(k) is not True:
                    errs.append(f"graph capture_zone {k} must be true")
        hk = g.get("hooks")
        if not isinstance(hk, dict):
            errs.append("graph hooks missing")
        else:
            want = {"eager_dequant_calls": 2 * M, "eager_gemm_calls": 2 * M,
                    "capture_dequant_calls": M, "capture_gemm_calls": M,
                    "replay_dequant_calls": 0, "replay_gemm_calls": 0}
            for k, v in want.items():
                if hk.get(k) != v:
                    errs.append(f"graph hooks {k} {hk.get(k)!r} != {v}")
        setup = g.get("setup")
        if not isinstance(setup, dict):
            errs.append("graph setup missing")
        else:
            if setup.get("scheduled_blobs_resolved") != M or not _int_pos(setup.get("scheduled_blob_bytes")) \
                    or not _int_pos(setup.get("scheduled_blob_max_bytes")) or \
                    setup.get("prepare_zone_ok") is not True:
                errs.append("graph setup scheduled blob block invalid")
            for k in ("host_pack_load_s", "device_load_s"):
                if not _num(setup.get(k)) or setup[k] <= 0.0:
                    errs.append(f"graph setup {k} invalid")
        pa = g.get("parity")
        if not isinstance(pa, dict):
            errs.append("graph parity missing")
        else:
            if pa.get("matrices") != M or pa.get("tokens") != PROMPT_TOKENS:
                errs.append("graph parity matrices/tokens mismatch")
            rel = pa.get("max_rel")
            if not _num(rel) or rel < 0.0 or rel > GEMM_REL_TOL:
                errs.append(f"graph parity max_rel {rel!r} outside 0..{GEMM_REL_TOL}")
            if pa.get("tolerance") != GEMM_REL_TOL:
                errs.append("graph parity tolerance mismatch")
            for k in ("finite", "repeat_bitwise", "eager_vs_replay_bitwise", "replay_repeat_bitwise",
                      "eager_repeat_bitwise", "dequant_once"):
                if pa.get(k) is not True:
                    errs.append(f"graph parity {k} must be true")
            if pa.get("dequant_calls_per_matrix_per_pass") != 1 or pa.get("gemm_calls_per_matrix_per_pass") != 1:
                errs.append("graph parity per-matrix counters invalid")
        pr = g.get("probe")
        if (not isinstance(pr, dict) or pr.get("ok") is not True or pr.get("rc") != 0 or
                not _int_pos(pr.get("checks")) or pr.get("failed") != 0):
            errs.append("graph probe status invalid")
        errs.extend(_check_graph_negctls(g.get("probe_negctls"), require_planted=require_planted))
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
        m, d, gm = np.get("matrices"), np.get("dequant_calls"), np.get("gemm_calls")
        if not (_int_pos(m) and m == d == gm and np.get("expected_matrices") == m):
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
            rt_ok = bool(isinstance(rt, list) and len(rt) == len(B.RUNTIME_NEGCTLS) and
                         all(isinstance(e, dict) and e.get("ok") is True for e in rt) and
                         set(e.get("name") for e in rt) == set(B.RUNTIME_NEGCTLS))
            pl_ok = bool(isinstance(pl, list) and len(pl) == len(B.PLANTED_NEGCTLS) and
                         all(isinstance(e, dict) and e.get("rc") == 1 and e.get("ok") is True for e in pl) and
                         set(e.get("name") for e in pl) == set(B.PLANTED_NEGCTLS))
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
    elif not _hex64(pv.get("prereg_sha256")) or (PREREG.is_file() and
                                                 pv.get("prereg_sha256") != sha256_file(PREREG)):
        errs.append("prevalidation prereg_sha256 missing or does not match frozen PREREG")
    gg = rec.get("gpu_gate_receipt")
    if (not isinstance(gg, dict) or gg.get("exit_code") != 0 or not _int_pos(gg.get("samples_n"))):
        errs.append("gpu_gate_receipt invalid")
    else:
        psi, mem = gg.get("psi_mem_avg10_max"), gg.get("mem_available_min_gib")
        if not _num(psi) or psi < 0.0 or psi > PSI_ABORT:
            errs.append(f"gpu_gate_receipt psi {psi!r} outside 0..{PSI_ABORT}")
        if not _num(mem) or mem < MEM_ABORT_GIB:
            errs.append(f"gpu_gate_receipt mem {mem!r} < {MEM_ABORT_GIB}")
    if rec.get("isolation_verified") is not True:
        errs.append("isolation_verified must be true")
    iso = rec.get("isolation")
    if not isinstance(iso, dict):
        errs.append("isolation block missing")
    else:
        if iso.get("driver_owned") is not True or iso.get("phase_scope") != "parity_planted_graph":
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
    if rec.get("outer_gpu_gate_receipt_role") != OUTER_ROLE:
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
                      "prompt_sha256": sel["prompt_sha256"]}, sort_keys=True))
    return 0


def phase_graph(a) -> int:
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
        "ok": ok, "phase": "graph", "probe_rc": p.returncode, "probe_errors": perrs,
        "pack_sha256": sel["pack_sha256"], "selection_sha256": sel["selection_manifest_sha256"],
        "model_config": sel["model_config"], "fixed_prompt": sel["fixed_prompt"],
        "selection": {
            "prompt_tokens": sel["prompt_tokens"],
            "parity_tokens": sel["parity_tokens"],
            "replay_repeats": sel["replay_repeats"],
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
    print(json.dumps({"phase": "graph", "ok": ok, "probe_rc": p.returncode}, sort_keys=True))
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
        "fixed_prompt": {"ids": FIXED_PROMPT_IDS, "sha256": sha256_text(json.dumps(FIXED_PROMPT_IDS))},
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
                                       "prompt_sha256": sel["prompt_sha256"]}
        except Exception as e:
            plan["selection_probe"] = {"ok": False, "error": str(e)}
    print(json.dumps(plan, indent=1, sort_keys=True))
    return 0 if plan["prereg"]["frozen_hashes_ok"] else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["select", "graph", "gate", "dry-run"], required=True)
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
    if a.phase == "graph":
        return phase_graph(a)
    if a.phase == "gate":
        return phase_gate(a)
    return phase_dry_run(a)


if __name__ == "__main__":
    sys.exit(main())
