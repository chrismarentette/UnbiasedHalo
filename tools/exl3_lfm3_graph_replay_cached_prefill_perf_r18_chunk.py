#!/usr/bin/env python3
"""Measure-only split-capable repeat-window chunk runner + aggregate verifier for card 9b5e16
(exl3-lfm3-graph-replay-cached-prefill-perf-r18).

The frozen R18 probe measures all 64 repeats in one process (~1900s).  This measure-only helper splits
that measure into 8 repeat-window chunks (repeat-window k/8, k=0..7, 8 repeats each, ~237s <= 4min)
without changing any threshold.  Each chunk invokes the same probe binary with ``--repeat-window k/8``
and the frozen canonical selection manifest; the probe returns 8 repeat rounds for the graph and cached
multi-repeat parity checks and 8-repeat timed measurements.  ``aggregate`` verifies all 8 window
receipts (windows 0..7, 8 rounds each = 64 rounds preserved for graph + cached graph, all parity and
node-guard/capture checks true, same pack/selection/probe sha) and emits the standard 64-repeat probe
raw receipt + final measure receipt consumed by the driver/validator (times summed, tokens=245760,
hooks summed to M*64, thresholds unchanged: graph/eager>=0.95, cached-graph/cached>=0.95,
cached/eager>=0.95).

Modes:
  run-chunk : run ONE repeat-window chunk, validate raw receipt, write chunk receipt.
  aggregate : verify 8 chunk receipts and write standard raw probe receipt + measure receipt.
  selftest  : host-only unit/negative-control tests (no GPU/pack weights).

No new env switches; no downloads; no product/quality changes.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import pathlib
import subprocess
import sys
import tempfile
import time
import unittest

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import exl3_lfm3_graph_replay_cached_prefill_perf_r18 as V  # noqa: E402

REPEAT_WINDOWS = 8
REPEATS_PER_WINDOW = V.PREFILL_REPEATS // REPEAT_WINDOWS
CHUNK_TOKENS = V.TOTAL_PROMPT_TOKENS * REPEATS_PER_WINDOW
KIND_CHUNK = "exl3_lfm3_graph_replay_cached_prefill_perf_r18_chunk"
KIND_PROBE = "exl3_lfm3_graph_replay_cached_prefill_perf_r18_probe"
ISOLATION_ENV = "EXL3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R18_ISOLATED"
PREREG_REL = "docs/EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R18_PREREG.md"
TOTAL_ROUNDS = REPEAT_WINDOWS * REPEATS_PER_WINDOW


def now_z() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def _num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def _int_pos(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and v > 0


def parse_repeat_window(text: str) -> tuple[int, int]:
    if not isinstance(text, str) or "/" not in text:
        raise ValueError("repeat-window must be k/n")
    a, b = text.split("/", 1)
    try:
        idx, count = int(a), int(b)
    except ValueError as exc:
        raise ValueError(f"repeat-window must be integers k/n: {text!r}") from exc
    if count != REPEAT_WINDOWS:
        raise ValueError(f"repeat-window count must be {REPEAT_WINDOWS}: {text!r}")
    if idx < 0 or idx >= count:
        raise ValueError(f"repeat-window index out of range 0..{count - 1}: {text!r}")
    return idx, count


def window_meta(idx: int, count: int) -> dict:
    return {
        "index": idx, "count": count, "repeats": REPEATS_PER_WINDOW,
        "total_repeats": V.PREFILL_REPEATS,
        "start_round": idx * REPEATS_PER_WINDOW,
        "end_round": (idx + 1) * REPEATS_PER_WINDOW,
    }


def validate_chunk_probe_obj(raw: dict, idx: int, count: int) -> tuple[bool, list[str]]:
    errs: list[str] = []
    if not isinstance(raw, dict):
        return False, ["chunk probe receipt is not an object"]
    if idx < 0 or idx >= count or count != REPEAT_WINDOWS:
        errs.append("chunk validator repeat-window args invalid")
    if raw.get("ok") is not True or raw.get("kind") != KIND_PROBE:
        errs.append("chunk probe ok/kind invalid")
    if not _int_pos(raw.get("checks")) or raw.get("failed") != 0:
        errs.append("chunk probe checks/failed invalid")
    if not isinstance(raw.get("error"), str):
        errs.append("chunk probe error field invalid")
    s = raw.get("selection")
    if not isinstance(s, dict):
        return False, errs + ["chunk probe selection missing"]
    if (s.get("prompt_lengths") != V.PROMPT_LENGTHS or
            s.get("total_prompt_tokens") != V.TOTAL_PROMPT_TOKENS or
            s.get("prefill_repeats") != V.PREFILL_REPEATS or
            s.get("replay_repeats") != V.REPLAY_REPEATS or
            s.get("prompt_count") != V.PROMPT_COUNT):
        errs.append("chunk probe selection frozen values mismatch")
    if (s.get("repeat_window_index") != idx or s.get("repeat_window_count") != count or
            s.get("repeat_window_repeats") != REPEATS_PER_WINDOW):
        errs.append("chunk probe selection repeat-window metadata mismatch")
    M = s.get("matrices")
    if not _int_pos(M):
        errs.append("chunk probe selection matrices invalid")
        M = 0
    if raw.get("prompts") != V.PERF_PROMPTS:
        errs.append("chunk probe multi-prompt ids mismatch")
    if s.get("batch_prompt_family") is not True or s.get("batch_prompt_layout") is not True or \
            s.get("batch_prompt_offsets") != V.BATCH_PROMPT_OFFSETS or \
            s.get("batch_prompt_base_sha256s") != V.BATCH_PROMPT_BASE_SHA256S:
        errs.append("chunk probe selection batch-prompt family/layout mismatch")
    cp = raw.get("batch_prompt")
    if not isinstance(cp, dict):
        errs.append("chunk probe batch_prompt block missing")
    else:
        if cp.get("ok") is not True or cp.get("prompt_count") != V.PROMPT_COUNT or \
                cp.get("base_family_count") != V.PROMPT_COUNT or \
                cp.get("batch_prompt_layout") is not True or \
                cp.get("base_sha256s") != V.BATCH_PROMPT_BASE_SHA256S:
            errs.append("chunk probe batch_prompt block fields invalid")
        for k in ("batch_prompt_family", "no_prefix_sharing", "batch_prompt_distinct",
                  "eager_batch_prompt_distinct", "graph_batch_prompt_distinct",
                  "cached_batch_prompt_distinct", "cached_graph_batch_prompt_distinct"):
            if cp.get(k) is not True:
                errs.append(f"chunk probe batch_prompt {k} must be true")
    if not _num(raw.get("setup_s")) or raw.get("setup_s") <= 0.0:
        errs.append("chunk probe setup_s invalid")
    if not _int_pos(raw.get("threads")):
        errs.append("chunk probe threads invalid")
    setup = raw.get("setup")
    if not isinstance(setup, dict):
        errs.append("chunk probe setup missing")
    else:
        for k in ("host_pack_load_s", "device_load_s"):
            if not _num(setup.get(k)) or setup[k] <= 0.0:
                errs.append(f"chunk probe setup {k} invalid")
        if setup.get("scheduled_blobs_resolved") != M or not _int_pos(setup.get("scheduled_blob_bytes")) \
                or not _int_pos(setup.get("scheduled_blob_max_bytes")):
            errs.append("chunk probe setup scheduled blob manifest invalid")
        if setup.get("prepare_zone_ok") is not True:
            errs.append("chunk probe setup prepare_zone_ok must be true")
    g = raw.get("graph")
    if not isinstance(g, dict):
        errs.append("chunk probe graph missing")
    else:
        for k in ("ok", "capture_safe", "nodes_within_cap", "node_guard_ok", "graph_nodes_query_ok",
                  "graph_instantiate_ok", "pointer_stability_verified", "scheduled_blobs_ok",
                  "eager_vs_replay_bitwise", "replay_repeat_bitwise", "eager_repeat_bitwise",
                  "multi_repeat_parity"):
            if g.get(k) is not True:
                errs.append(f"chunk probe graph {k} must be true")
        if g.get("node_cap") != V.NODE_CAP or g.get("hang_guard_nodes") != V.HANG_GUARD_NODES or \
                g.get("chunk_target") != V.CHUNK_TARGET:
            errs.append("chunk probe graph node guard constants mismatch")
        want_planned = (V.DEQUANT_NODES + V.GEMM_NODES) * M
        if g.get("planned_nodes") != want_planned or not _int_pos(g.get("planned_chunks")):
            errs.append("chunk probe graph planned nodes/chunks invalid")
        cn = g.get("captured_nodes")
        if not _int_pos(cn) or cn > V.NODE_CAP or cn < M:
            errs.append(f"chunk probe graph captured_nodes invalid: {cn!r}")
        if g.get("replay_repeats") != REPEATS_PER_WINDOW or g.get("multi_repeat_rounds") != REPEATS_PER_WINDOW:
            errs.append("chunk probe graph replay_repeats/multi_repeat_rounds must be repeat-window size")
        if (g.get("repeat_window_index") != idx or g.get("repeat_window_count") != count or
                g.get("repeat_window_repeats") != REPEATS_PER_WINDOW):
            errs.append("chunk probe graph repeat-window metadata mismatch")
        if not _num(g.get("elapsed_s")) or g.get("elapsed_s") < 0.0:
            errs.append("chunk probe graph elapsed_s invalid")
        cz = g.get("capture_zone")
        if not isinstance(cz, dict) or cz.get("host_ops_inside_capture") != 0 or \
                cz.get("capture_ops_refused_all") is not True or cz.get("capture_safe") is not True:
            errs.append("chunk probe graph capture_zone invalid")
        hk = g.get("hooks")
        if not isinstance(hk, dict):
            errs.append("chunk probe graph hooks missing")
        else:
            want = {"eager_dequant_calls": 2 * M, "eager_gemm_calls": 2 * M,
                    "capture_dequant_calls": M, "capture_gemm_calls": M,
                    "replay_dequant_calls": 0, "replay_gemm_calls": 0}
            for k, v in want.items():
                if hk.get(k) != v:
                    errs.append(f"chunk probe graph hooks {k} {hk.get(k)!r} != {v}")
    pa = raw.get("parity")
    if not isinstance(pa, dict):
        errs.append("chunk probe parity missing")
    else:
        if (pa.get("matrices") != M or pa.get("tokens") != V.TOTAL_PROMPT_TOKENS or
                pa.get("prompt_count") != V.PROMPT_COUNT or pa.get("prompt_lengths") != V.PROMPT_LENGTHS or
                pa.get("total_tokens") != V.TOTAL_PROMPT_TOKENS):
            errs.append("chunk probe parity matrices/prompts/tokens mismatch")
        rel = pa.get("max_rel")
        if not _num(rel) or rel < 0.0 or rel > V.GEMM_REL_TOL:
            errs.append(f"chunk probe parity max_rel {rel!r} outside tolerance")
        if pa.get("tolerance") != V.GEMM_REL_TOL:
            errs.append("chunk probe parity tolerance mismatch")
        for k in ("finite", "repeat_bitwise", "eager_vs_replay_bitwise", "replay_repeat_bitwise",
                  "eager_repeat_bitwise", "dequant_once"):
            if pa.get(k) is not True:
                errs.append(f"chunk probe parity {k} must be true")
        if pa.get("dequant_calls_per_matrix_per_pass") != 1 or pa.get("gemm_calls_per_matrix_per_pass") != 1:
            errs.append("chunk probe parity per-matrix counters invalid")
    m = raw.get("measure")
    if not isinstance(m, dict):
        errs.append("chunk probe measure missing")
    else:
        if (m.get("prompt_lengths") != V.PROMPT_LENGTHS or
                m.get("total_prompt_tokens") != V.TOTAL_PROMPT_TOKENS or
                m.get("prefill_repeats") != REPEATS_PER_WINDOW or
                m.get("prompt_count") != V.PROMPT_COUNT or m.get("tokens") != CHUNK_TOKENS or
                m.get("total_prefill_repeats") != V.PREFILL_REPEATS or
                m.get("repeat_window_index") != idx or m.get("repeat_window_count") != count or
                m.get("repeat_window_repeats") != REPEATS_PER_WINDOW):
            errs.append("chunk probe measure frozen window fields mismatch")
        es, gs = m.get("eager_s"), m.get("graph_replay_s")
        if not _num(es) or es <= 0.0 or not _num(gs) or gs <= 0.0:
            errs.append("chunk probe measure eager_s/graph_replay_s invalid")
        else:
            et, gt = m.get("eager_tok_s"), m.get("graph_replay_tok_s")
            if not _num(et) or et <= 0.0 or abs(et - CHUNK_TOKENS / es) > 0.02 * max(CHUNK_TOKENS / es, 1.0):
                errs.append("chunk probe measure eager_tok_s invalid")
            if not _num(gt) or gt <= 0.0 or abs(gt - CHUNK_TOKENS / gs) > 0.02 * max(CHUNK_TOKENS / gs, 1.0):
                errs.append("chunk probe measure graph_replay_tok_s invalid")
            if _num(et) and _num(gt):
                sp = m.get("speedup")
                if not _num(sp) or sp <= 0.0 or abs(sp - gt / et) > 0.02 * max(gt / et, 1.0):
                    errs.append("chunk probe measure speedup invalid")
                if gt < et * V.MIN_SPEEDUP - 1e-9:
                    errs.append("chunk probe measure below min speedup")
        if m.get("min_speedup") != V.MIN_SPEEDUP:
            errs.append("chunk probe measure min_speedup mismatch")
        for k in ("speedup_ok", "throughput_ok"):
            if m.get(k) is not True:
                errs.append(f"chunk probe measure {k} must be true")
        want_hooks = M * REPEATS_PER_WINDOW
        if m.get("eager_dequant_calls") != want_hooks or m.get("eager_gemm_calls") != want_hooks:
            errs.append("chunk probe measure eager hooks != M*repeats_per_window")
        if m.get("graph_replay_dequant_calls") != 0 or m.get("graph_replay_gemm_calls") != 0:
            errs.append("chunk probe measure graph replay hooks must be 0")
    c = raw.get("cached")
    if not isinstance(c, dict):
        errs.append("chunk probe cached missing")
    else:
        if c.get("ok") is not True or c.get("materialize_dequant_calls") != M or \
                c.get("cache_materialize_ok") is not True:
            errs.append("chunk probe cached materialize fields invalid")
        for k in ("eager_vs_cached_bitwise", "cache_repeat_bitwise", "cached_eager_repeat_bitwise",
                  "cached_finite", "nodes_within_cap", "node_guard_ok", "graph_nodes_query_ok",
                  "graph_instantiate_ok", "pointer_stability_verified", "capture_safe",
                  "cached_graph_vs_cached_bitwise", "cached_replay_repeat_bitwise", "cached_replay_finite",
                  "multi_repeat_parity"):
            if c.get(k) is not True:
                errs.append(f"chunk probe cached {k} must be true")
        if not _int_pos(c.get("cache_bytes_total")):
            errs.append("chunk probe cached cache_bytes_total invalid")
        for k in ("cached_max_rel", "cached_replay_max_rel"):
            rel = c.get(k)
            if not _num(rel) or rel < 0.0 or rel > V.GEMM_REL_TOL:
                errs.append(f"chunk probe cached {k} outside tolerance")
        if c.get("node_cap") != V.NODE_CAP or c.get("hang_guard_nodes") != V.HANG_GUARD_NODES or \
                c.get("chunk_target") != V.CHUNK_TARGET:
            errs.append("chunk probe cached node guard constants mismatch")
        if c.get("planned_nodes") != V.GEMM_NODES * M or not _int_pos(c.get("planned_chunks")):
            errs.append("chunk probe cached planned nodes/chunks invalid")
        cn = c.get("captured_nodes")
        if not _int_pos(cn) or cn > V.NODE_CAP or cn < M:
            errs.append(f"chunk probe cached captured_nodes invalid: {cn!r}")
        if c.get("replay_repeats") != REPEATS_PER_WINDOW or c.get("multi_repeat_rounds") != REPEATS_PER_WINDOW:
            errs.append("chunk probe cached replay_repeats/multi_repeat_rounds must be repeat-window size")
        if (c.get("repeat_window_index") != idx or c.get("repeat_window_count") != count or
                c.get("repeat_window_repeats") != REPEATS_PER_WINDOW):
            errs.append("chunk probe cached repeat-window metadata mismatch")
        if not _num(c.get("elapsed_s")) or c.get("elapsed_s") < 0.0:
            errs.append("chunk probe cached elapsed_s invalid")
        hk = c.get("hooks")
        if not isinstance(hk, dict):
            errs.append("chunk probe cached hooks missing")
        else:
            want = {"materialize_dequant_calls": M, "cached_eager_dequant_calls": 0,
                    "cached_eager_gemm_calls": 2 * M, "capture_dequant_calls": 0,
                    "capture_gemm_calls": M, "replay_dequant_calls": 0, "replay_gemm_calls": 0}
            for k, v in want.items():
                if hk.get(k) != v:
                    errs.append(f"chunk probe cached hooks {k} {hk.get(k)!r} != {v}")
        cm = c.get("measure")
        if not isinstance(cm, dict):
            errs.append("chunk probe cached measure missing")
        else:
            cs, cgs = cm.get("cached_s"), cm.get("cached_graph_replay_s")
            ct, cgt = cm.get("cached_tok_s"), cm.get("cached_graph_replay_tok_s")
            for k, v in (("cached_s", cs), ("cached_graph_replay_s", cgs),
                         ("cached_tok_s", ct), ("cached_graph_replay_tok_s", cgt),
                         ("cache_vs_eager", cm.get("cache_vs_eager"))):
                if not _num(v) or v <= 0.0:
                    errs.append(f"chunk probe cached measure {k} invalid")
            if _num(cs) and cs > 0 and _num(ct):
                if abs(ct - CHUNK_TOKENS / cs) > 0.02 * max(CHUNK_TOKENS / cs, 1.0):
                    errs.append("chunk probe cached_tok_s != chunk tokens/cached_s")
            if _num(cgs) and cgs > 0 and _num(cgt):
                if abs(cgt - CHUNK_TOKENS / cgs) > 0.02 * max(CHUNK_TOKENS / cgs, 1.0):
                    errs.append("chunk probe cached_graph_replay_tok_s != chunk tokens/time")
            csp = cm.get("cached_speedup")
            if not _num(csp) or csp <= 0.0 or (_num(ct) and _num(cgt) and
                                                abs(csp - cgt / ct) > 0.02 * max(cgt / ct, 1.0)):
                errs.append("chunk probe cached_speedup invalid")
            if _num(ct) and _num(cgt) and cgt < ct * V.MIN_SPEEDUP - 1e-9:
                errs.append("chunk probe cached speedup below threshold")
            if cm.get("min_speedup") != V.MIN_SPEEDUP:
                errs.append("chunk probe cached min_speedup mismatch")
            for k in ("cached_speedup_ok", "cache_not_slower_ok", "cached_throughput_ok"):
                if cm.get(k) is not True:
                    errs.append(f"chunk probe cached measure {k} must be true")
            if cm.get("cached_dequant_calls") != 0 or cm.get("cached_gemm_calls") != M * REPEATS_PER_WINDOW:
                errs.append("chunk probe cached measure hook counters invalid")
            if cm.get("cached_graph_replay_dequant_calls") != 0 or \
                    cm.get("cached_graph_replay_gemm_calls") != 0:
                errs.append("chunk probe cached graph replay hook counters invalid")
    neg = raw.get("negctls")
    if not isinstance(neg, dict) or neg.get("ok") is not True:
        errs.append("chunk probe negctls not ok")
    else:
        cases = neg.get("cases")
        if not isinstance(cases, list):
            errs.append("chunk probe negctls cases invalid")
        else:
            seen = {e.get("name"): e.get("ok") for e in cases if isinstance(e, dict)}
            for name in V.RUNTIME_NEGCTLS:
                if seen.get(name) is not True:
                    errs.append(f"chunk probe negctl missing/not ok: {name}")
            if set(seen) != set(V.RUNTIME_NEGCTLS):
                errs.append("chunk probe negctl names mismatch")
    return not errs, errs


def run_chunk(pack: pathlib.Path, probe: pathlib.Path, workdir: pathlib.Path, idx: int, count: int,
              raw_receipt: pathlib.Path, receipt: pathlib.Path, selection_json: pathlib.Path | None = None,
              timeout: int = 1200, require_isolated: bool = True) -> int:
    if require_isolated and os.environ.get(ISOLATION_ENV) != "1":
        print(f"REFUSE: chunk measure requires driver isolation ({ISOLATION_ENV}=1)", file=sys.stderr)
        return 2
    workdir.mkdir(parents=True, exist_ok=True)
    if selection_json and pathlib.Path(selection_json).is_file():
        sel = json.loads(pathlib.Path(selection_json).read_text())
    else:
        sel = V.select_pack(pack)
        selection_json = workdir / "selection.json"
        pathlib.Path(selection_json).write_text(json.dumps(sel, indent=1, sort_keys=True) + "\n")
    manifest = workdir / "selection.txt"
    manifest.write_text(sel["selection_manifest"])
    if sha256_file(pack) != sel.get("pack_sha256"):
        print("REFUSE: pack_sha256 mismatch at chunk measure", file=sys.stderr)
        return 1
    chunk_work = workdir / "chunks" / f"window_{idx}"
    chunk_work.mkdir(parents=True, exist_ok=True)
    raw_receipt.parent.mkdir(parents=True, exist_ok=True)
    cmd = [str(probe), "--pack", str(pack), "--select", str(manifest), "--workdir", str(chunk_work),
           "--receipt", str(raw_receipt), "--repeat-window", f"{idx}/{count}"]
    t0 = time.monotonic()
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=int(timeout))
    wall_s = round(time.monotonic() - t0, 3)
    (chunk_work / "probe.log").write_text((p.stdout or "") + (p.stderr or ""))
    try:
        raw = json.loads(pathlib.Path(raw_receipt).read_text())
    except Exception:
        raw = {}
    valid, errs = validate_chunk_probe_obj(raw, idx, count) if raw else (False, ["raw chunk receipt missing/unparseable"])
    ok = bool(p.returncode == 0 and valid)
    rec = {
        "kind": KIND_CHUNK, "ok": ok, "phase": "measure-chunk",
        "repeat_window": window_meta(idx, count),
        "pack_sha256": sel.get("pack_sha256"),
        "selection_sha256": sel.get("selection_manifest_sha256"),
        "probe_rc": p.returncode, "probe_sha256": sha256_file(probe),
        "probe_cmd": cmd, "wall_s": wall_s,
        "raw_receipt": str(raw_receipt),
        "raw_sha256": sha256_file(raw_receipt) if pathlib.Path(raw_receipt).is_file() else None,
        "raw": raw, "errors": errs, "utc": now_z(),
    }
    outp = pathlib.Path(receipt)
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(rec, indent=1, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps({"phase": "measure-chunk", "window": f"{idx}/{count}", "ok": ok,
                      "probe_rc": p.returncode, "wall_s": wall_s, "receipt": str(outp)}, sort_keys=True))
    return 0 if ok else 1


def _req_fields(d: dict) -> dict:
    return copy.deepcopy(d)


def aggregate_chunk_records(records: list[dict], sel: dict, pack_sha: str) -> tuple[dict | None, list[str]]:
    """Pure aggregate verify over 8 loaded chunk receipts; returns (standard aggregate raw probe obj, errs)."""
    errs: list[str] = []
    if not isinstance(records, list) or len(records) != REPEAT_WINDOWS:
        return None, [f"need exactly {REPEAT_WINDOWS} chunk receipts, got {len(records) if isinstance(records, list) else 'invalid'}"]
    by_idx: dict[int, dict] = {}
    raw_by_idx: dict[int, dict] = {}
    for rec in records:
        if not isinstance(rec, dict) or rec.get("kind") != KIND_CHUNK or rec.get("ok") is not True:
            errs.append("chunk receipt kind/ok invalid")
            continue
        rw = rec.get("repeat_window") or {}
        idx, count = rw.get("index"), rw.get("count")
        if count != REPEAT_WINDOWS or not isinstance(idx, int) or isinstance(idx, bool) or idx < 0 or idx >= REPEAT_WINDOWS:
            errs.append(f"chunk receipt repeat_window invalid: {rw!r}")
            continue
        if idx in by_idx:
            errs.append(f"duplicate repeat-window index {idx}")
            continue
        if rw.get("repeats") != REPEATS_PER_WINDOW or rw.get("total_repeats") != V.PREFILL_REPEATS:
            errs.append(f"chunk receipt window repeats invalid for {idx}")
            continue
        iso = rec.get("isolation")
        if rec.get("isolation_verified") is not True or not isinstance(iso, dict) or \
                iso.get("isolation_verified") is not True or iso.get("cleanup_verified") is not True:
            errs.append(f"chunk receipt {idx} missing/failed per-chunk isolation_verified")
            continue
        raw = rec.get("raw")
        vok, verrs = validate_chunk_probe_obj(raw, idx, count)
        if not vok:
            errs.extend([f"chunk {idx}: {e}" for e in verrs])
            continue
        by_idx[idx] = rec
        raw_by_idx[idx] = raw
    if set(by_idx) != set(range(REPEAT_WINDOWS)):
        errs.append(f"repeat-window coverage incomplete: {sorted(by_idx)} != 0..{REPEAT_WINDOWS - 1}")
    if pack_sha and any((r.get("pack_sha256") != pack_sha) or
                        ((r.get("raw") or {}).get("selection") or {}).get("matrices") is None
                        for r in by_idx.values()):
        errs.append("chunk pack_sha256 mismatch")
    if errs:
        return None, errs
    # cross-chunk consistency
    probe_shas = {r.get("probe_sha256") for r in by_idx.values()}
    if len(probe_shas) != 1:
        errs.append("chunk probe_sha256 differs across windows")
    sel_shas = {r.get("selection_sha256") for r in by_idx.values()}
    if len(sel_shas) != 1:
        errs.append("chunk selection_sha256 differs across windows")
    raws = [raw_by_idx[i] for i in range(REPEAT_WINDOWS)]
    first = raws[0]
    for r in raws[1:]:
        if r.get("prompts") != first.get("prompts"):
            errs.append("chunk prompts differ across windows")
        if r.get("batch_prompt") != first.get("batch_prompt"):
            errs.append("chunk batch_prompt block differs across windows")
        if r.get("negctls") != first.get("negctls"):
            errs.append("chunk negctls block differs across windows")
        for fld in ("matrices",):
            if (r.get("selection") or {}).get(fld) != (first.get("selection") or {}).get(fld):
                errs.append("chunk selection matrices differ")
    if errs:
        return None, errs
    s0 = first["selection"]
    M = s0["matrices"]
    rounds_graph = sum(raw_by_idx[i]["graph"]["multi_repeat_rounds"] for i in range(REPEAT_WINDOWS))
    rounds_cached = sum(raw_by_idx[i]["cached"]["multi_repeat_rounds"] for i in range(REPEAT_WINDOWS))
    if rounds_graph != TOTAL_ROUNDS or rounds_cached != TOTAL_ROUNDS:
        errs.append(f"parity round coverage invalid graph={rounds_graph} cached={rounds_cached} != {TOTAL_ROUNDS}")
    if errs:
        return None, errs

    # aggregate timing/hooks
    def _sum(path):
        total = 0.0
        for r in raws:
            cur = r
            for k in path:
                cur = cur[k]
            total += float(cur)
        return total

    def _sum_int(path):
        total = 0
        for r in raws:
            cur = r
            for k in path:
                cur = cur[k]
            total += int(cur)
        return total

    eager_s = _sum(["measure", "eager_s"])
    graph_s = _sum(["measure", "graph_replay_s"])
    cached_s = _sum(["cached", "measure", "cached_s"])
    cached_graph_s = _sum(["cached", "measure", "cached_graph_replay_s"])
    tokens = V.TOTAL_TOKENS
    eager_tok = tokens / eager_s
    graph_tok = tokens / graph_s
    cached_tok = tokens / cached_s
    cached_graph_tok = tokens / cached_graph_s
    speedup = graph_tok / eager_tok
    cached_speedup = cached_graph_tok / cached_tok
    cache_vs_eager = cached_tok / eager_tok
    speedup_ok = bool(graph_tok >= eager_tok * V.MIN_SPEEDUP)
    cached_speedup_ok = bool(cached_graph_tok >= cached_tok * V.MIN_SPEEDUP)
    cache_not_slower_ok = bool(cached_tok >= eager_tok * V.MIN_SPEEDUP)
    max_rel = max(float(r["parity"]["max_rel"]) for r in raws)
    cached_max_rel = max(float(r["cached"]["cached_max_rel"]) for r in raws)
    cached_replay_max_rel = max(float(r["cached"]["cached_replay_max_rel"]) for r in raws)
    setup_s = _sum(["setup_s"])
    threads = max(int(r["threads"]) for r in raws)
    graph_elapsed = _sum(["graph", "elapsed_s"])
    cached_elapsed = _sum(["cached", "elapsed_s"])

    agg_graph = _req_fields(first["graph"])
    agg_graph.update({
        "ok": all(r["graph"]["ok"] is True for r in raws),
        "multi_repeat_parity": all(r["graph"]["multi_repeat_parity"] is True for r in raws),
        "multi_repeat_rounds": rounds_graph,
        "replay_repeats": V.REPLAY_REPEATS,
        "repeat_window_index": 0, "repeat_window_count": 1,
        "repeat_window_repeats": REPEATS_PER_WINDOW,
        "elapsed_s": graph_elapsed,
        "planned_nodes": (V.DEQUANT_NODES + V.GEMM_NODES) * M,
        "captured_nodes": max(int(r["graph"]["captured_nodes"]) for r in raws),
        "planned_chunks": max(int(r["graph"]["planned_chunks"]) for r in raws),
        "node_guard_ok": all(r["graph"]["node_guard_ok"] is True for r in raws),
        "nodes_within_cap": all(r["graph"]["nodes_within_cap"] is True for r in raws),
    })
    agg_parity = _req_fields(first["parity"])
    agg_parity.update({
        "max_rel": max_rel,
        "finite": all(r["parity"]["finite"] is True for r in raws),
        "repeat_bitwise": all(r["parity"]["repeat_bitwise"] is True for r in raws),
        "eager_vs_replay_bitwise": all(r["parity"]["eager_vs_replay_bitwise"] is True for r in raws),
        "replay_repeat_bitwise": all(r["parity"]["replay_repeat_bitwise"] is True for r in raws),
        "eager_repeat_bitwise": all(r["parity"]["eager_repeat_bitwise"] is True for r in raws),
        "dequant_once": all(r["parity"]["dequant_once"] is True for r in raws),
        "window_rounds_verified": TOTAL_ROUNDS,
    })
    agg_measure = _req_fields(first["measure"])
    agg_measure.update({
        "prefill_repeats": V.PREFILL_REPEATS,
        "tokens": tokens,
        "total_prefill_repeats": V.PREFILL_REPEATS,
        "eager_s": eager_s, "graph_replay_s": graph_s,
        "eager_tok_s": eager_tok, "graph_replay_tok_s": graph_tok,
        "speedup": speedup, "min_speedup": V.MIN_SPEEDUP,
        "speedup_ok": speedup_ok,
        "throughput_ok": bool(eager_s > 0 and graph_s > 0 and eager_tok > 0 and graph_tok > 0),
        "eager_dequant_calls": _sum_int(["measure", "eager_dequant_calls"]),
        "eager_gemm_calls": _sum_int(["measure", "eager_gemm_calls"]),
        "graph_replay_dequant_calls": _sum_int(["measure", "graph_replay_dequant_calls"]),
        "graph_replay_gemm_calls": _sum_int(["measure", "graph_replay_gemm_calls"]),
    })
    agg_cached = _req_fields(first["cached"])
    agg_cached.update({
        "ok": all(r["cached"]["ok"] is True for r in raws),
        "multi_repeat_parity": all(r["cached"]["multi_repeat_parity"] is True for r in raws),
        "multi_repeat_rounds": rounds_cached,
        "replay_repeats": V.REPLAY_REPEATS,
        "repeat_window_index": 0, "repeat_window_count": 1,
        "repeat_window_repeats": REPEATS_PER_WINDOW,
        "cached_max_rel": cached_max_rel,
        "cached_replay_max_rel": cached_replay_max_rel,
        "cached_finite": all(r["cached"]["cached_finite"] is True for r in raws),
        "cached_replay_finite": all(r["cached"]["cached_replay_finite"] is True for r in raws),
        "cached_graph_vs_cached_bitwise": all(r["cached"]["cached_graph_vs_cached_bitwise"] is True for r in raws),
        "cached_replay_repeat_bitwise": all(r["cached"]["cached_replay_repeat_bitwise"] is True for r in raws),
        "captured_nodes": max(int(r["cached"]["captured_nodes"]) for r in raws),
        "elapsed_s": cached_elapsed,
    })
    agg_cached["measure"] = _req_fields(first["cached"]["measure"])
    agg_cached["measure"].update({
        "cached_s": cached_s, "cached_graph_replay_s": cached_graph_s,
        "cached_tok_s": cached_tok, "cached_graph_replay_tok_s": cached_graph_tok,
        "cached_speedup": cached_speedup, "min_speedup": V.MIN_SPEEDUP,
        "cached_speedup_ok": cached_speedup_ok,
        "cache_vs_eager": cache_vs_eager,
        "cache_not_slower_ok": cache_not_slower_ok,
        "cached_throughput_ok": bool(cached_s > 0 and cached_graph_s > 0 and cached_tok > 0 and cached_graph_tok > 0),
        "cached_dequant_calls": _sum_int(["cached", "measure", "cached_dequant_calls"]),
        "cached_gemm_calls": _sum_int(["cached", "measure", "cached_gemm_calls"]),
        "cached_graph_replay_dequant_calls": _sum_int(["cached", "measure", "cached_graph_replay_dequant_calls"]),
        "cached_graph_replay_gemm_calls": _sum_int(["cached", "measure", "cached_graph_replay_gemm_calls"]),
    })
    agg_setup = _req_fields(first["setup"])
    agg_setup.update({
        "threads": threads,
        "setup_s": setup_s,
        "host_pack_load_s": _sum(["setup", "host_pack_load_s"]),
        "device_load_s": _sum(["setup", "device_load_s"]),
    })
    chunked = {
        "enabled": True, "aggregate_verify": True,
        "repeat_windows": REPEAT_WINDOWS, "repeats_per_window": REPEATS_PER_WINDOW,
        "total_repeats": V.PREFILL_REPEATS,
        "parity_rounds": TOTAL_ROUNDS, "parity_rounds_graph": rounds_graph,
        "parity_rounds_cached": rounds_cached,
        "windows_covered": list(range(REPEAT_WINDOWS)),
        "probe_sha256": next(iter(probe_shas)),
        "selection_sha256": next(iter(sel_shas)),
        "chunk_hook_totals": {
            "eager_dequant_calls": agg_measure["eager_dequant_calls"],
            "eager_gemm_calls": agg_measure["eager_gemm_calls"],
            "cached_gemm_calls": agg_cached["measure"]["cached_gemm_calls"],
            "graph_replay_hooks": 0, "cached_graph_replay_hooks": 0,
            "materialize_dequant_calls_per_window": M,
            "materialize_dequant_calls_total": M * REPEAT_WINDOWS,
        },
        "chunk_timing_s_sum": {"eager_s": eager_s, "graph_replay_s": graph_s,
                               "cached_s": cached_s, "cached_graph_replay_s": cached_graph_s},
        "chunk_probe_wall_s_sum": sum(float(r.get("wall_s") or 0.0) for r in by_idx.values()),
        "per_chunk_isolation_verified": [True] * REPEAT_WINDOWS,
        "per_chunk_isolation_scopes": [by_idx[i].get("isolation", {}).get("phase_scope") for i in range(REPEAT_WINDOWS)],
        "per_chunk_isolation_covered_phases": [by_idx[i].get("isolation", {}).get("covered_phases") for i in range(REPEAT_WINDOWS)],
        "per_chunk_isolation_cleanup_verified": [by_idx[i].get("isolation", {}).get("cleanup_verified") for i in range(REPEAT_WINDOWS)],
        "chunks": [{"index": i, "receipt_sha256": sha256_file(r["_receipt_path"]) if r.get("_receipt_path") else r.get("_receipt_sha256"),
                    "raw_sha256": r.get("raw_sha256"), "rounds": raw_by_idx[i]["graph"]["multi_repeat_rounds"],
                    "graph_multi_repeat_rounds": raw_by_idx[i]["graph"]["multi_repeat_rounds"],
                    "cached_multi_repeat_rounds": raw_by_idx[i]["cached"]["multi_repeat_rounds"],
                    "isolation_verified": True,
                    "isolation_scope": (r.get("isolation") or {}).get("phase_scope"),
                    "isolation_covered_phases": (r.get("isolation") or {}).get("covered_phases"),
                    "isolation_cleanup_verified": (r.get("isolation") or {}).get("cleanup_verified"),
                    "ok": r["ok"]}
                   for i, r in ((i, by_idx[i]) for i in range(REPEAT_WINDOWS))],
    }
    # tracks actual measured totals per chunk with paths
    agg_selection = _req_fields(s0)
    agg_selection.update({"repeat_window_index": 0, "repeat_window_count": 1,
                          "repeat_window_repeats": REPEATS_PER_WINDOW})
    agg = {
        "kind": KIND_PROBE, "ok": True,
        "checks": sum(int(r["checks"]) for r in raws), "failed": 0, "error": "",
        "selection": agg_selection,
        "prompts": _req_fields(first["prompts"]),
        "batch_prompt": _req_fields(first["batch_prompt"]),
        "setup_s": setup_s, "threads": threads, "setup": agg_setup,
        "graph": agg_graph, "parity": agg_parity, "measure": agg_measure,
        "cached": agg_cached, "negctls": _req_fields(first["negctls"]),
        "chunked_measure": chunked,
    }
    # cross-check sums vs expected hooks
    if agg_measure["eager_dequant_calls"] != M * V.PREFILL_REPEATS or \
            agg_measure["eager_gemm_calls"] != M * V.PREFILL_REPEATS:
        errs.append("aggregate eager hooks != M*64")
    if agg_measure["graph_replay_dequant_calls"] != 0 or agg_measure["graph_replay_gemm_calls"] != 0:
        errs.append("aggregate graph replay hooks != 0")
    if agg_cached["measure"]["cached_gemm_calls"] != M * V.PREFILL_REPEATS:
        errs.append("aggregate cached_gemm_calls != M*64")
    if agg_cached["measure"]["cached_dequant_calls"] != 0 or \
            agg_cached["measure"]["cached_graph_replay_dequant_calls"] != 0 or \
            agg_cached["measure"]["cached_graph_replay_gemm_calls"] != 0:
        errs.append("aggregate cached graph replay hooks != 0")
    if not speedup_ok or not cached_speedup_ok or not cache_not_slower_ok:
        errs.append("aggregate throughput threshold failed")
    vok, verrs = V.validate_probe_obj(agg)
    if not vok:
        errs.extend([f"validator: {e}" for e in verrs])
    return agg if not errs else None, errs


def aggregate_chunks(pack: pathlib.Path, chunk_receipts: list[pathlib.Path], receipt: pathlib.Path,
                     raw_receipt: pathlib.Path, selection_json: pathlib.Path | None = None) -> int:
    if len(chunk_receipts) != REPEAT_WINDOWS:
        print(f"REFUSE: need {REPEAT_WINDOWS} chunk receipts", file=sys.stderr)
        return 2
    if selection_json and pathlib.Path(selection_json).is_file():
        sel = json.loads(pathlib.Path(selection_json).read_text())
    else:
        sel = V.select_pack(pack)
    if sha256_file(pack) != sel.get("pack_sha256"):
        print("REFUSE: pack_sha256 mismatch at aggregate", file=sys.stderr)
        return 1
    records = []
    for cp in chunk_receipts:
        pth = pathlib.Path(cp)
        try:
            rec = json.loads(pth.read_text())
        except Exception as exc:
            print(f"REFUSE: unparseable chunk receipt {pth}: {exc}", file=sys.stderr)
            return 1
        rec = copy.deepcopy(rec)
        rec["_receipt_path"] = str(pth)
        rec["_receipt_sha256"] = sha256_file(pth)
        records.append(rec)
    agg, errs = aggregate_chunk_records(records, sel, sel.get("pack_sha256"))
    if errs or agg is None:
        print("AGGREGATE FAIL: " + "; ".join(errs[:10]), file=sys.stderr)
        return 1
    raw_receipt.parent.mkdir(parents=True, exist_ok=True)
    raw_receipt.write_text(json.dumps(agg, indent=1, sort_keys=True, allow_nan=False) + "\n")
    rec = {
        "ok": True, "phase": "measure-chunked-aggregate", "probe_rc": 0, "probe_errors": [],
        "pack_sha256": sel["pack_sha256"],
        "selection_sha256": sel["selection_manifest_sha256"],
        "model_config": sel["model_config"], "fixed_prompt": sel["fixed_prompt"],
        "perf_prompt": sel["perf_prompt"],
        "selection": {
            "prompt_lengths": list(V.PROMPT_LENGTHS),
            "total_prompt_tokens": V.TOTAL_PROMPT_TOKENS,
            "batch_prompt_layout": True,
            "batch_prompt_offsets": list(V.BATCH_PROMPT_OFFSETS),
            "prefill_repeats": sel["prefill_repeats"],
            "replay_repeats": sel["replay_repeats"],
            "matrices": sel["matrix_count"],
        },
        "setup_s": agg["setup_s"], "threads": agg["threads"],
        "probe": agg, "chunked_measure": agg["chunked_measure"],
        "chunk_receipts": [{"path": str(p), "sha256": sha256_file(p)} for p in chunk_receipts],
        "utc": now_z(),
    }
    receipt.parent.mkdir(parents=True, exist_ok=True)
    receipt.write_text(json.dumps(rec, indent=1, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps({"phase": "measure-chunked-aggregate", "ok": True,
                      "receipt": str(receipt), "raw_receipt": str(raw_receipt)}, sort_keys=True))
    return 0


# ---- host-only synthetic selftest (no GPU) ----------------------------------------------------------------
def _synth_chunk_raw(idx: int, M: int = 13, scale: float = 1.0, variant: str = "") -> dict:
    tokens = CHUNK_TOKENS
    eager_s, graph_s = 1.0 * scale, 0.9 * scale
    cached_s, cgs = 0.8 * scale, 0.72 * scale
    eager_tok, graph_tok = tokens / eager_s, tokens / graph_s
    cached_tok, cgs_tok = tokens / cached_s, tokens / cgs
    neg = [{"name": n, "ok": True} for n in V.RUNTIME_NEGCTLS]
    raw = {
        "kind": KIND_PROBE, "ok": True, "checks": 90, "failed": 0, "error": "",
        "selection": {
            "prompt_lengths": list(V.PROMPT_LENGTHS), "total_prompt_tokens": V.TOTAL_PROMPT_TOKENS,
            "prompt_count": V.PROMPT_COUNT, "batch_prompt_family": True, "batch_prompt_layout": True,
            "batch_prompt_offsets": list(V.BATCH_PROMPT_OFFSETS),
            "batch_prompt_base_sha256s": list(V.BATCH_PROMPT_BASE_SHA256S),
            "prefill_repeats": V.PREFILL_REPEATS, "replay_repeats": V.REPLAY_REPEATS,
            "repeat_window_index": idx, "repeat_window_count": REPEAT_WINDOWS,
            "repeat_window_repeats": REPEATS_PER_WINDOW, "matrices": M,
        },
        "prompts": copy.deepcopy(V.PERF_PROMPTS),
        "batch_prompt": {
            "ok": True, "batch_prompt_layout": True, "prompt_count": V.PROMPT_COUNT,
            "base_family_count": V.PROMPT_COUNT, "base_sha256s": list(V.BATCH_PROMPT_BASE_SHA256S),
            "batch_prompt_family": True, "no_prefix_sharing": True, "batch_prompt_distinct": True,
            "eager_batch_prompt_distinct": True, "graph_batch_prompt_distinct": True,
            "cached_batch_prompt_distinct": True, "cached_graph_batch_prompt_distinct": True,
        },
        "setup_s": 0.1 * scale, "threads": 8,
        "setup": {"threads": 8, "setup_s": 0.1 * scale, "host_pack_load_s": 0.05 * scale,
                  "device_load_s": 0.05 * scale, "scheduled_blobs_resolved": M,
                  "scheduled_blob_bytes": 1000, "scheduled_blob_max_bytes": 100, "prepare_zone_ok": True},
        "graph": {
            "ok": True, "capture_safe": True, "node_cap": V.NODE_CAP,
            "hang_guard_nodes": V.HANG_GUARD_NODES, "chunk_target": V.CHUNK_TARGET,
            "planned_nodes": 4 * M, "planned_chunks": 1, "captured_nodes": 4 * M,
            "nodes_within_cap": True, "node_guard_ok": True, "graph_nodes_query_ok": True,
            "graph_instantiate_ok": True, "pointer_stability_verified": True, "scheduled_blobs_ok": True,
            "eager_vs_replay_bitwise": True, "replay_repeat_bitwise": True,
            "eager_repeat_bitwise": True, "replay_repeats": REPEATS_PER_WINDOW,
            "repeat_window_index": idx, "repeat_window_count": REPEAT_WINDOWS,
            "repeat_window_repeats": REPEATS_PER_WINDOW,
            "multi_repeat_parity": True, "multi_repeat_rounds": REPEATS_PER_WINDOW,
            "elapsed_s": 0.02, "capture_zone": {"host_ops_inside_capture": 0,
                                                "capture_ops_refused_all": True, "capture_safe": True},
            "hooks": {"eager_dequant_calls": 2 * M, "eager_gemm_calls": 2 * M,
                      "capture_dequant_calls": M, "capture_gemm_calls": M,
                      "replay_dequant_calls": 0, "replay_gemm_calls": 0},
        },
        "parity": {
            "matrices": M, "prompt_count": V.PROMPT_COUNT, "prompt_lengths": list(V.PROMPT_LENGTHS),
            "tokens": V.TOTAL_PROMPT_TOKENS, "total_tokens": V.TOTAL_PROMPT_TOKENS,
            "max_rel": 0.0, "tolerance": V.GEMM_REL_TOL, "finite": True, "repeat_bitwise": True,
            "eager_vs_replay_bitwise": True, "replay_repeat_bitwise": True, "eager_repeat_bitwise": True,
            "dequant_once": True, "dequant_calls_per_matrix_per_pass": 1,
            "gemm_calls_per_matrix_per_pass": 1,
        },
        "measure": {
            "prompt_lengths": list(V.PROMPT_LENGTHS), "total_prompt_tokens": V.TOTAL_PROMPT_TOKENS,
            "prompt_count": V.PROMPT_COUNT, "prefill_repeats": REPEATS_PER_WINDOW,
            "tokens": tokens, "total_prefill_repeats": V.PREFILL_REPEATS,
            "repeat_window_index": idx, "repeat_window_count": REPEAT_WINDOWS,
            "repeat_window_repeats": REPEATS_PER_WINDOW,
            "eager_s": eager_s, "graph_replay_s": graph_s,
            "eager_tok_s": eager_tok, "graph_replay_tok_s": graph_tok,
            "speedup": graph_tok / eager_tok, "min_speedup": V.MIN_SPEEDUP,
            "speedup_ok": True, "throughput_ok": True,
            "eager_dequant_calls": M * REPEATS_PER_WINDOW, "eager_gemm_calls": M * REPEATS_PER_WINDOW,
            "graph_replay_dequant_calls": 0, "graph_replay_gemm_calls": 0,
        },
        "cached": {
            "ok": True, "materialize_dequant_calls": M, "cache_materialize_ok": True,
            "cache_bytes_total": M * 4096, "eager_vs_cached_bitwise": True, "cache_repeat_bitwise": True,
            "cached_eager_repeat_bitwise": True, "cached_max_rel": 0.0, "cached_finite": True,
            "node_cap": V.NODE_CAP, "hang_guard_nodes": V.HANG_GUARD_NODES,
            "chunk_target": V.CHUNK_TARGET, "planned_nodes": M, "planned_chunks": 1,
            "captured_nodes": M, "nodes_within_cap": True, "node_guard_ok": True,
            "graph_nodes_query_ok": True, "graph_instantiate_ok": True,
            "pointer_stability_verified": True, "capture_safe": True,
            "replay_repeats": REPEATS_PER_WINDOW, "repeat_window_index": idx,
            "repeat_window_count": REPEAT_WINDOWS, "repeat_window_repeats": REPEATS_PER_WINDOW,
            "multi_repeat_parity": True, "multi_repeat_rounds": REPEATS_PER_WINDOW,
            "cached_graph_vs_cached_bitwise": True, "cached_replay_repeat_bitwise": True,
            "cached_replay_finite": True, "cached_replay_max_rel": 0.0, "elapsed_s": 0.01,
            "hooks": {"materialize_dequant_calls": M, "cached_eager_dequant_calls": 0,
                      "cached_eager_gemm_calls": 2 * M, "capture_dequant_calls": 0,
                      "capture_gemm_calls": M, "replay_dequant_calls": 0, "replay_gemm_calls": 0},
            "measure": {
                "cached_s": cached_s, "cached_graph_replay_s": cgs,
                "cached_tok_s": cached_tok, "cached_graph_replay_tok_s": cgs_tok,
                "cached_speedup": cgs_tok / cached_tok, "min_speedup": V.MIN_SPEEDUP,
                "cached_speedup_ok": True, "cache_vs_eager": cached_tok / eager_tok,
                "cache_not_slower_ok": True, "cached_throughput_ok": True,
                "cached_dequant_calls": 0, "cached_gemm_calls": M * REPEATS_PER_WINDOW,
                "cached_graph_replay_dequant_calls": 0, "cached_graph_replay_gemm_calls": 0,
            },
        },
        "negctls": {"ok": True, "cases": neg},
    }
    if variant == "bad_parity":
        raw["graph"]["multi_repeat_parity"] = False
    elif variant == "bad_rounds":
        raw["graph"]["multi_repeat_rounds"] = REPEATS_PER_WINDOW - 1
    elif variant == "bad_parity_cached":
        raw["cached"]["multi_repeat_parity"] = False
    elif variant == "bad_speedup":
        raw["measure"]["graph_replay_tok_s"] = raw["measure"]["eager_tok_s"] * 0.5
        raw["measure"]["speedup"] = 0.5
        raw["measure"]["speedup_ok"] = False
    elif variant == "bad_window":
        raw["selection"]["repeat_window_index"] = (idx + 1) % REPEAT_WINDOWS
    return raw


def _synth_records(M: int = 13, variant: str = "") -> list[dict]:
    recs = []
    for i in range(REPEAT_WINDOWS):
        raw = _synth_chunk_raw(i, M=M, variant=variant if i == 3 else "")
        iso = {"driver_owned": True, "phase_scope": "parity_planted_measure",
               "covered_phases": ["parity", "planted", "measure"],
               "isolation_verified": True, "cleanup_verified": True,
               "hud_paused": True, "hud_restored": True, "targets_clear": True,
               "enter_rc": 0, "status_rc": 0, "hud_stop_rc": 0, "exit_rc": 0, "hud_start_rc": 0,
               "stopped_services": [], "window_ack": "GO-9b5e16-test",
               "utc": "2026-12-31T18:00:00Z"}
        recs.append({
            "kind": KIND_CHUNK, "ok": True, "repeat_window": window_meta(i, REPEAT_WINDOWS),
            "pack_sha256": "a" * 64, "selection_sha256": "b" * 64,
            "probe_sha256": "c" * 64, "raw_sha256": "d" * 64,
            "isolation_verified": True, "isolation": iso,
            "raw": raw, "wall_s": 1.0,
        })
    return recs


class ChunkSelftest(unittest.TestCase):
    def _sel(self):
        return {"pack_sha256": "a" * 64, "selection_manifest_sha256": "b" * 64,
                "matrix_count": 13, "prefill_repeats": V.PREFILL_REPEATS,
                "replay_repeats": V.REPLAY_REPEATS, "model_config": {"model_type": "lfm3"},
                "fixed_prompt": {"text": V.FIXED_PROMPT_TEXT, "ids": list(V.FIXED_PROMPT_IDS)},
                "perf_prompt": {"prompt_count": V.PROMPT_COUNT},
                "selection_manifest": "version 1\n"}

    def test_parse_repeat_window(self):
        self.assertEqual(parse_repeat_window("0/8"), (0, 8))
        self.assertEqual(parse_repeat_window("7/8"), (7, 8))
        for bad in ("8/8", "-1/8", "0/4", "0", "x/8", "0/7"):
            with self.assertRaises(ValueError):
                parse_repeat_window(bad)

    def test_chunk_validate_and_aggregate_roundtrip(self):
        recs = _synth_records()
        for i, rec in enumerate(recs):
            ok, errs = validate_chunk_probe_obj(rec["raw"], i, REPEAT_WINDOWS)
            self.assertTrue(ok, errs)
        agg, errs = aggregate_chunk_records(recs, self._sel(), "a" * 64)
        self.assertIsNotNone(agg, errs)
        self.assertTrue(V.validate_probe_obj(agg)[0], V.validate_probe_obj(agg)[1])
        self.assertEqual(agg["measure"]["tokens"], V.TOTAL_TOKENS)
        self.assertEqual(agg["measure"]["prefill_repeats"], V.PREFILL_REPEATS)
        self.assertEqual(agg["graph"]["multi_repeat_rounds"], 64)
        self.assertEqual(agg["cached"]["multi_repeat_rounds"], 64)
        self.assertEqual(agg["measure"]["eager_dequant_calls"], 13 * 64)
        self.assertEqual(agg["cached"]["measure"]["cached_gemm_calls"], 13 * 64)
        self.assertTrue(agg["chunked_measure"]["aggregate_verify"])
        self.assertEqual(agg["chunked_measure"]["parity_rounds"], 64)

    def test_aggregate_negctls(self):
        sel = self._sel()
        # missing chunk
        recs = _synth_records()[:-1]
        self.assertIsNone(aggregate_chunk_records(recs, sel, "a" * 64)[0])
        # duplicate window
        recs = _synth_records()
        recs[1]["repeat_window"] = window_meta(0, REPEAT_WINDOWS)
        recs[1]["raw"]["selection"]["repeat_window_index"] = 0
        recs[1]["raw"]["graph"]["repeat_window_index"] = 0
        recs[1]["raw"]["cached"]["repeat_window_index"] = 0
        self.assertIsNone(aggregate_chunk_records(recs, sel, "a" * 64)[0])
        # bad window metadata in raw
        recs = _synth_records()
        recs[2]["raw"] = _synth_chunk_raw(2, variant="bad_window")
        self.assertIsNone(aggregate_chunk_records(recs, sel, "a" * 64)[0])
        # parity failure graph/cached
        for var in ("bad_parity", "bad_parity_cached", "bad_rounds", "bad_speedup"):
            recs = _synth_records()
            recs[3]["raw"] = _synth_chunk_raw(3, variant=var)
            self.assertIsNone(aggregate_chunk_records(recs, sel, "a" * 64)[0], var)
        # pack sha mismatch
        self.assertIsNone(aggregate_chunk_records(_synth_records(), sel, "f" * 64)[0])
        # chunk ok false / not object
        recs = _synth_records()
        recs[0]["ok"] = False
        self.assertIsNone(aggregate_chunk_records(recs, sel, "a" * 64)[0])
        self.assertIsNone(aggregate_chunk_records(["bad"], sel, "a" * 64)[0])
        # per-chunk isolation missing/failed refused (F1 fail-closed)
        for mut in (lambda r: r.pop("isolation_verified"),
                    lambda r: r.update(isolation_verified=False),
                    lambda r: r["isolation"].update(cleanup_verified=False),
                    lambda r: r["isolation"].update(isolation_verified=False)):
            recs = _synth_records()
            mut(recs[2])
            self.assertIsNone(aggregate_chunk_records(recs, sel, "a" * 64)[0])
        # aggregate CLI with 0 chunk paths refuses fail-closed (F2)
        with tempfile.TemporaryDirectory() as td:
            rc = main(["--mode", "aggregate", "--pack", str(pathlib.Path(td) / "nope.exl3pack"),
                       "--receipt", str(pathlib.Path(td) / "r.json"), "--chunks"])
            self.assertEqual(rc, 2)

    def test_probe_source_has_repeat_window_support(self):
        src = (ROOT / "tools" / "exl3_lfm3_graph_replay_cached_prefill_perf_r18_probe.cu").read_text()
        for marker in ("--repeat-window", "repeat_window_index", "repeat_window_count",
                       "repeat_window_repeats", "window_repeats"):
            self.assertIn(marker, src)


def selftest() -> int:
    suite = unittest.TestLoader().loadTestsFromTestCase(ChunkSelftest)
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if res.wasSuccessful() else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["run-chunk", "aggregate", "selftest"], required=True)
    ap.add_argument("--pack", default="")
    ap.add_argument("--probe", default="")
    ap.add_argument("--workdir", default="")
    ap.add_argument("--selection", default="")
    ap.add_argument("--repeat-window", default="")
    ap.add_argument("--raw-receipt", default="")
    ap.add_argument("--receipt", default="")
    ap.add_argument("--chunks", nargs="*", default=[])
    ap.add_argument("--timeout", type=int, default=1200)
    ap.add_argument("--allow-unisolated", action="store_true")
    a = ap.parse_args(argv)
    if a.mode == "selftest":
        return selftest()
    if a.mode == "run-chunk":
        try:
            idx, count = parse_repeat_window(a.repeat_window)
        except ValueError as exc:
            print(f"REFUSE: {exc}", file=sys.stderr)
            return 2
        if not a.pack or not a.probe or not a.workdir or not a.receipt:
            print("REFUSE: run-chunk requires --pack --probe --workdir --receipt", file=sys.stderr)
            return 2
        wd = pathlib.Path(a.workdir)
        raw = pathlib.Path(a.raw_receipt) if a.raw_receipt else wd / f"probe_chunk_{idx}_{count}.json"
        return run_chunk(pathlib.Path(a.pack), pathlib.Path(a.probe), wd, idx, count, raw,
                         pathlib.Path(a.receipt),
                         pathlib.Path(a.selection) if a.selection else None,
                         timeout=a.timeout, require_isolated=not a.allow_unisolated)
    if a.mode == "aggregate":
        if not a.pack or not a.receipt or not a.chunks:
            print("REFUSE: aggregate requires --pack --receipt --chunks c0..c7", file=sys.stderr)
            return 2
        wd = pathlib.Path(a.workdir) if a.workdir else pathlib.Path(a.receipt).parent
        raw = pathlib.Path(a.raw_receipt) if a.raw_receipt else wd / "probe_raw_aggregate.json"
        return aggregate_chunks(pathlib.Path(a.pack), [pathlib.Path(c) for c in a.chunks],
                                pathlib.Path(a.receipt), raw,
                                pathlib.Path(a.selection) if a.selection else None)
    return 2


if __name__ == "__main__":
    sys.exit(main())
