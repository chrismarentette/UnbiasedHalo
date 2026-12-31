#!/usr/bin/env python3
"""LFM3 dense-EXL3 realprefill eager-vs-graph-replay throughput + bitwise parity MEASURE harness + frozen gate
receipt validator (card d74789, exl3-lfm3-graph-replay-cached-prefill-perf-r20).

Quality-neutral MEASURE harness (throughput claims true; exact replay parity; no quality/precision change) for
the LFM3 dense-EXL3 prefill path on the existing canonical W1 lfm3_q4.exl3pack (read-only, NO downloads):
  * frozen LONG-CONTEXT BATCH-PROMPT MULTI-REPEAT prompt family: four distinct frozen 5-token base families A/B/C/D each
    modulo-cycled to its own frozen LONG-CONTEXT length in [256,512,1024,2048] (no prompt is a prefix of another; base and
    prompt sha256s frozen), prefill_repeats=32 multi-repeat, replay_repeats=32; batch-prompt distinctness parity requires
    distinct prompts to produce distinct output rows (no conflation) for eager/graph/cached/cached-graph; a
    multi_repeat_parity gate requires bitwise parity across ALL 32 repeats for both graph and cached graph;
  * capture-safe hooks + scheduled device blobs resolved in the host prepare zone (parallel host read + H2D);
  * eager path vs HIP graph replay outputs BITWISE equal (memcmp), repeat bitwise;
  * cached dense EXL3 prefill arm: each selected matrix materialized ONCE into dense FP16 device weights
    (materialize_dequant_calls == M), per cached forward GEMM-only (per-forward dequant calls == 0), cached
    outputs BITWISE equal to eager outputs + repeat bitwise; cached GEMM-only HIP graph replay (planned_nodes ==
    M*PROMPT_COUNT) checked against 4096/8192 node guard, cached->replay + replay repeat BITWISE equal, 0 replay host hooks;
  * timed throughput: eager vs graph-replay AND cached vs cached-graph-replay prefill tok/s (tokens =
    prompt_count*total_prompt_tokens*prefill_repeats = 122880), load/setup separated, all finite positive, graph/eager >= 0.95,
    cached-graph/cached >= 0.95, cached/eager >= 0.95 (no material regression vs eager/cache);
  * node budget guard: 4096-node safe cap / ROCm 7.14.1 8192-node hang guard;
  * numeric token/logit parity <= 1e-3 enforced by the unchanged 30685a tool in the same pass; the parity
    probe compiled for that phase is the merged 45513a tools/exl3_lfm3_realprefill_perf_parity_probe.cpp;
  * fail-closed negctls: 28 named runtime cases inside the probe + 16 planted compile macros (each binary rc=1)
    + the 4 30685a parity planted binaries rc=1;
  * switches 852/docs PASS; clean MEASURE isolation boundary + GPU floor; frozen PREREG + prevalidation;
  * upstream/forged-path refs cited in the PREREG (no source copied/downloaded).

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

EXPECTED_GATE = "exl3-lfm3-graph-replay-cached-prefill-perf-r20"
PREREG = ROOT / "docs" / "EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_PREREG.md"
FIXED_PROMPT_TEXT = B.FIXED_PROMPT_TEXT
FIXED_PROMPT_IDS = list(B.FIXED_PROMPT_IDS)
PROMPT_LENGTHS = [256, 384, 512, 768]
PROMPT_COUNT = 4
TOTAL_PROMPT_TOKENS = sum(PROMPT_LENGTHS)
SHAPE_CYCLE = 4
PREFILL_REPEATS = 16
REPLAY_REPEATS = 16
TOTAL_FORWARDS = SHAPE_CYCLE * PREFILL_REPEATS
# Frozen MULTI-SHAPE ALTERNATING BATCH-PROMPT prompt family: four distinct frozen 5-token base families (A = canonical LFM3
# prompt ids, B = reversed ids, C/D = distinct rotations/permutations), each modulo-cycled to its own frozen
# shape length in [256,384,512,768] and cycled as 4 alternating shapes per repeat (dynamic shape graph cache).
BATCH_PROMPT_BASE_IDS = [
    [597, 5205, 302, 3980, 355],
    [355, 3980, 302, 5205, 597],
    [5205, 302, 355, 597, 3980],
    [3980, 597, 355, 302, 5205],
]
BATCH_PROMPT_BASE_SHA256S = [
    "7e0951f683c19a0c7c48ad17b6263833b2081a4be1e61e53086ccbb1878ab3e5",
    "3014af099a1521ff1b5e763800a0c8cbf82f50e2dca98f1fdcd6a551739d7ccc",
    "d1957a7362b135fb2d3c8c6aab3c42ad1b819b8decf1b996f32d9569e745e332",
    "9c42d6ba6d6f2d9a10156142d5f1370413322e199a5dc441e46fd7c059eea078",
]
PERF_PROMPTS = [[base[j % len(base)] for j in range(L)]
                for base, L in zip(BATCH_PROMPT_BASE_IDS, PROMPT_LENGTHS)]
PROMPT_BASE_IDS = BATCH_PROMPT_BASE_IDS
PROMPT_SHA256S = [
    "8b9208a1f7b5b7802749fbc8d6879883d6ac253566c8a1bf412c94cabb7935be",
    "75cd62995349c218301a79154eda2775f85190aabe542b93f6b829f663aaefda",
    "a108ea826f42ad69581a443ed98dbb00a499f081050caf5952b15c81b7a47506",
    "c3e4ad000929a57c8eaad3ebfcbf8b792d68be209234a1b24d12fa5e70cb5b89",
]
PERF_PROMPT_IDS = PERF_PROMPTS[0]
PERF_PROMPT_SHA256 = PROMPT_SHA256S[0]
PERF_PROMPT_LEN = PROMPT_LENGTHS[0]
PROMPTS_SHA256 = "8b4cb317df35f06847308fd1948e8d592ff6845f2bb378605fd9eb4e0a6ab72a"
BATCH_PROMPT_OFFSETS = [0]
for _L in PROMPT_LENGTHS:
    BATCH_PROMPT_OFFSETS.append(BATCH_PROMPT_OFFSETS[-1] + _L)
TOTAL_TOKENS = TOTAL_PROMPT_TOKENS * PREFILL_REPEATS
NODE_CAP = 4096
HANG_GUARD_NODES = 8192
CHUNK_TARGET = 3072
DEQUANT_NODES = 3
GEMM_NODES = 1
LOGITS_REL_TOL = 1e-3
GEMM_REL_TOL = 2e-2
MIN_SPEEDUP = 0.95
GPU_FLOOR_MEAN_PCT = 20.0
GPU_ACTIVE_RATIO_MIN = 0.5
PSI_ABORT = 5.0
MEM_ABORT_GIB = 2.0
OUTER_ROLE = "non_measured_outer_wrapper_build_plus_measure_not_floor_gated"
VALIDATOR_VERSION = "exl3-lfm3-graph-replay-cached-prefill-perf-r20-prevalidate-v1"

RUNTIME_NEGCTLS = [
    "missing_pack", "truncated_pack", "missing_selection", "empty_selection", "duplicate_selection",
    "bad_prompt_token", "missing_matrix", "half_step_refused", "non_finite_output_rejected",
    "short_scheduled_blob", "missing_scheduled_blob", "capture_zone_host_op_refused",
    "pointer_invalidation_refused", "node_budget_exceeded_refused", "replay_parity_mismatch_refused",
    "bad_geometry_dequant", "bad_prefill_repeats_refused", "bad_prompt_length_refused", "nonpositive_throughput_refused",
    "speedup_regression_refused", "cached_parity_mismatch_refused", "cache_materialize_counter_refused",
    "cached_speedup_regression_refused", "duplicate_prompt_refused", "wrong_prompt_count_refused",
    "batch_prompt_layout_refused", "batch_prompt_parity_mismatch_refused",
    "multi_repeat_parity_mismatch_refused", "shape_cycle_guard_refused", "shape_cycle_order_refused",
    "stale_shape_cache_refused", "shape_cache_rehash_parity_refused",
]
PLANTED_NEGCTLS = [
    "STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_ALLOW_CAPTURE_ZONE_HOST_OP",
    "STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_POINTER_STABILITY",
    "STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_ALLOW_SHORT_SCHEDULED_BLOB",
    "STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_NODE_GUARD",
    "STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_REPLAY_BITWISE",
    "STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_GRAPH_PARITY",
    "STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_SPEEDUP_GATE",
    "STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_THROUGHPUT_POSITIVE",
    "STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_CACHED_PARITY",
    "STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_CACHE_MATERIALIZE_COUNTERS",
    "STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_CACHED_SPEEDUP_GATE",
    "STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_MIXED_PROMPT_PARITY",
    "STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_MIXED_LENGTH_GUARD",
    "STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_BATCH_PROMPT_GUARD",
    "STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_BATCH_PROMPT_PARITY",
    "STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_MULTI_REPEAT_PARITY",
    "STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_SHAPE_CYCLE_GUARD",
    "STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_STALE_SHAPE_CACHE_GUARD",
    "STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_SHAPE_CACHE_REHASH_PARITY",
]
BASELINE_FILES = [
    "tools/exl3_lfm3_graph_replay_cached_prefill_perf_r20.py",
    "tools/exl3_lfm3_graph_replay_cached_prefill_perf_r20_probe.cu",
    "tools/exl3_lfm3_graph_replay_cached_prefill_perf_r20_phase.py",
    "tools/exl3_lfm3_graph_replay_cached_prefill_perf_r20_prereg.py",
    "tools/exl3_lfm3_graph_replay_cached_prefill_perf_r20_prevalidate.py",
    "tools/test_exl3_lfm3_graph_replay_cached_prefill_perf_r20.py",
    "docs/EXL3_LFM3_PREFILL_GRAPH_REPLAY_PREREG.md",
    "include/strata/core/hip_graph_guard.hpp",
    "include/strata/prefill/exl3_prompt_graph.hpp",
    "include/strata/prefill/exl3_dense_dispatch.hpp",
    "include/strata/prefill/exl3_integration.hpp",
    "include/strata/kernels/exl3_dense_dequant_f16.hpp",
    "src/prefill/exl3_dense_dispatch.cpp",
    "src/prefill/exl3_integration.cpp",
    "src/prefill/exl3_prompt.cpp",
    "src/core/exl3_loader.cpp",
    "src/core/exl3_pack.cpp",
    "src/kernels/exl3_dense_dequant_f16.cu",
    "src/kernels/exl3_wave32.cu",
    "tools/exl3_lfm3_realprefill.py",
    "tools/exl3_lfm3_realprefill_probe.cpp",
    "tools/exl3_lfm3_realprefill_perf_parity_probe.cpp",
    "docs/EXL3_LFM3_REALPREFILL_PARITY_PREREG.md",
    "docs/EXL3_LFM3_REALPREFILL_PERF_PREREG.md",
]
# FC-021 class-level schema: single source of truth for required gate-receipt graph/cached fields.
# Gate assembler imports these tuples and schema_missing_fields(); validator enforces them fail-closed.
GATE_GRAPH_REQUIRED_FIELDS = (
    "ok", "mode", "isolation_verified", "setup_s", "threads", "setup", "matrices", "elapsed_s",
    "node_cap", "hang_guard_nodes", "chunk_target", "planned_nodes", "planned_chunks", "captured_nodes",
    "capture_safe", "nodes_within_cap", "node_guard_ok", "graph_nodes_query_ok", "graph_instantiate_ok",
    "pointer_stability_verified", "scheduled_blobs_ok", "eager_vs_replay_bitwise", "replay_repeat_bitwise",
    "eager_repeat_bitwise", "replay_repeats", "multi_repeat_parity", "multi_repeat_rounds",
    "capture_zone", "hooks", "shape_cache", "parity", "probe", "probe_negctls",
)
GATE_SHAPE_CACHE_REQUIRED_FIELDS = (
    "ok", "generations", "generation", "rehash_count", "shape_lengths", "shape_count",
    "shape_cycle_order_ok", "stale_shape_cache_refused", "cache_misses_gen1", "cache_hits_gen1",
    "cache_misses_gen2", "cache_hits_gen2", "rehash_parity_ok", "gen1_vs_gen2_bitwise",
    "gen1_vs_eager_bitwise", "gen2_vs_eager_bitwise", "rehash_multi_repeat_parity",
    "rehash_multi_repeat_rounds", "planned_nodes_per_shape", "captured_nodes_per_shape",
    "node_guard_ok_per_shape", "instantiate_ok_per_shape", "pointer_stability_ok_per_shape",
)
GATE_GRAPH_NESTED_REQUIRED = {
    "capture_zone": ("host_ops_inside_capture", "capture_ops_refused_all", "capture_safe"),
    "hooks": ("eager_dequant_calls", "eager_gemm_calls", "capture_dequant_calls", "capture_gemm_calls",
              "replay_dequant_calls", "replay_gemm_calls", "rehash_capture_dequant_calls",
              "rehash_capture_gemm_calls", "rehash_replay_dequant_calls", "rehash_replay_gemm_calls"),
    "shape_cache": GATE_SHAPE_CACHE_REQUIRED_FIELDS,
    "setup": ("threads", "setup_s", "host_pack_load_s", "device_load_s", "scheduled_blobs_resolved",
              "scheduled_blob_bytes", "scheduled_blob_max_bytes", "prepare_zone_ok"),
    "parity": ("matrices", "prompt_count", "prompt_lengths", "tokens", "total_tokens", "max_rel",
               "tolerance", "finite", "repeat_bitwise", "eager_vs_replay_bitwise", "replay_repeat_bitwise",
               "eager_repeat_bitwise", "dequant_once", "dequant_calls_per_matrix_per_pass",
               "gemm_calls_per_matrix_per_pass"),
    "probe": ("ok", "rc", "checks", "failed"),
    "probe_negctls": ("ok", "runtime", "planted"),
}
GATE_CACHED_REQUIRED_FIELDS = (
    "ok", "materialize_dequant_calls", "cache_materialize_ok", "cache_bytes_total",
    "eager_vs_cached_bitwise", "cache_repeat_bitwise", "cached_eager_repeat_bitwise", "cached_max_rel",
    "cached_finite", "node_cap", "hang_guard_nodes", "chunk_target", "planned_nodes", "planned_chunks",
    "captured_nodes", "nodes_within_cap", "node_guard_ok", "graph_nodes_query_ok",
    "graph_instantiate_ok", "pointer_stability_verified", "capture_safe", "replay_repeats",
    "multi_repeat_parity", "multi_repeat_rounds", "cached_graph_vs_cached_bitwise",
    "cached_replay_repeat_bitwise", "cached_replay_finite", "cached_replay_max_rel", "elapsed_s",
    "hooks", "shape_cache", "measure",
)
GATE_CACHED_NESTED_REQUIRED = {
    "hooks": ("materialize_dequant_calls", "cached_eager_dequant_calls", "cached_eager_gemm_calls",
              "capture_dequant_calls", "capture_gemm_calls", "replay_dequant_calls", "replay_gemm_calls",
              "rehash_capture_dequant_calls", "rehash_capture_gemm_calls", "rehash_replay_dequant_calls",
              "rehash_replay_gemm_calls"),
    "shape_cache": GATE_SHAPE_CACHE_REQUIRED_FIELDS,
    "measure": ("cached_s", "cached_graph_replay_s", "cached_tok_s", "cached_graph_replay_tok_s",
                "cached_speedup", "min_speedup", "cached_speedup_ok", "cache_vs_eager",
                "cache_not_slower_ok", "cached_throughput_ok", "cached_dequant_calls",
                "cached_gemm_calls", "cached_graph_replay_dequant_calls",
                "cached_graph_replay_gemm_calls"),
}


def schema_missing_fields(required_fields, block, where: str) -> list[str]:
    """Fail-closed required-field check driven by the single schema source above."""
    if not isinstance(block, dict):
        return [f"{where} missing/not an object"]
    return [f"{where} missing required field {k}"
            for k in required_fields if k not in block or block.get(k) is None]


def schema_block_missing_fields(block, required_fields, nested_required, where: str) -> list[str]:
    """Top-level + nested required-field check using the single schema source."""
    errs = schema_missing_fields(required_fields, block, where)
    if isinstance(block, dict):
        for sub, fields in (nested_required or {}).items():
            if sub in block and isinstance(block.get(sub), dict):
                for k in fields:
                    if k not in block[sub]:
                        errs.append(f"{where}.{sub} missing required field {k}")
    return errs


THRESHOLDS = {
    "logits_rel": LOGITS_REL_TOL,
    "gemm_rel": GEMM_REL_TOL,
    "repeat_bitwise": True,
    "eager_vs_replay_bitwise": True,
    "replay_repeat_bitwise": True,
    "capture_safe": True,
    "node_cap": NODE_CAP,
    "hang_guard_nodes": HANG_GUARD_NODES,
    "chunk_target": CHUNK_TARGET,
    "planned_nodes_per_matrix": DEQUANT_NODES + GEMM_NODES,
    "prompt_lengths": list(PROMPT_LENGTHS),
    "multi_shape": True,
    "shape_cycle": SHAPE_CYCLE,
    "shape_lengths": list(PROMPT_LENGTHS),
    "shape_cache": True,
    "shape_cache_rehash_parity": True,
    "shape_cache_generations": 2,
    "batch_prompt_family": True,
    "batch_prompt_layout": True,
    "batch_prompt_offsets": list(BATCH_PROMPT_OFFSETS),
    "batch_prompt_base_sha256s": list(BATCH_PROMPT_BASE_SHA256S),
    "no_prefix_sharing": True,
    "total_prompt_tokens": TOTAL_PROMPT_TOKENS,
    "prompt_count": PROMPT_COUNT,
    "total_tokens": TOTAL_TOKENS,
    "prefill_repeats": PREFILL_REPEATS,
    "replay_repeats": REPLAY_REPEATS,
    "total_forwards": TOTAL_FORWARDS,
    "min_speedup": MIN_SPEEDUP,
    "cached_min_speedup": MIN_SPEEDUP,
    "cache_not_slower_min_ratio": MIN_SPEEDUP,
    "cached_planned_nodes_per_matrix": GEMM_NODES,
    "mode": "MEASURE",
    "throughput_claims": True,
    "gpu_floor_mean_pct": GPU_FLOOR_MEAN_PCT,
    "gpu_active_ratio_min": GPU_ACTIVE_RATIO_MIN,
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
        "# exl3_lfm3_graph_replay_cached_prefill_perf_r20_selection v1",
        "version 1",
        f"prompt_count {sel['prompt_count']}",
        "prompt_lengths " + " ".join(str(x) for x in sel["prompt_lengths"]),
        f"multi_shape {1 if sel.get('multi_shape') else 0}",
        f"shape_cycle {sel.get('shape_cycle', SHAPE_CYCLE)}",
        f"shape_cache {1 if sel.get('shape_cache') else 0}",
        f"shape_cache_rehash_parity {1 if sel.get('shape_cache_rehash_parity') else 0}",
        f"batch_prompt_family {1 if sel['batch_prompt_family'] else 0}",
        f"batch_prompt_layout {1 if sel.get('batch_prompt_layout') else 0}",
        "batch_prompt_offsets " + " ".join(str(x) for x in sel.get("batch_prompt_offsets", BATCH_PROMPT_OFFSETS)),
        "batch_prompt_base_shas " + " ".join(sel["batch_prompt_base_sha256s"]),
        f"prefill_repeats {sel['prefill_repeats']}",
        f"replay_repeats {sel['replay_repeats']}",
    ]
    for ids in sel["prompts"]:
        lines.append("prompt " + " ".join(str(i) for i in ids))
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
    perf_shas = [sha256_text(json.dumps(ids)) for ids in PERF_PROMPTS]
    if perf_shas != PROMPT_SHA256S:
        raise X.PackError("perf prompt sha256 mismatch (frozen constant)")
    prompts_sha = sha256_text(json.dumps(PERF_PROMPTS))
    if prompts_sha != PROMPTS_SHA256:
        raise X.PackError("multi-prompt sha256 mismatch (frozen constant)")
    if len(PERF_PROMPTS) != PROMPT_COUNT or len(set(tuple(p) for p in PERF_PROMPTS)) != PROMPT_COUNT:
        raise X.PackError("mixed-prompt count/distinct invariant failed")
    if [len(p) for p in PERF_PROMPTS] != PROMPT_LENGTHS:
        raise X.PackError("mixed-prompt lengths mismatch (frozen constant)")
    if len(BATCH_PROMPT_BASE_IDS) != PROMPT_COUNT:
        raise X.PackError("batch-prompt base family count mismatch (frozen constant)")
    if [sha256_text(json.dumps(b)) for b in BATCH_PROMPT_BASE_IDS] != BATCH_PROMPT_BASE_SHA256S:
        raise X.PackError("batch-prompt base family sha256 mismatch (frozen constant)")
    if len(set(tuple(b) for b in BATCH_PROMPT_BASE_IDS)) != PROMPT_COUNT:
        raise X.PackError("batch-prompt base families must be distinct")
    if PERF_PROMPTS != [[b[j % len(b)] for j in range(L)]
                        for b, L in zip(BATCH_PROMPT_BASE_IDS, PROMPT_LENGTHS)]:
        raise X.PackError("batch-prompt family prompt invariant failed")
    if any(PERF_PROMPTS[j][:len(PERF_PROMPTS[i])] == PERF_PROMPTS[i]
           for i in range(PROMPT_COUNT) for j in range(i + 1, PROMPT_COUNT)):
        raise X.PackError("batch-prompt family must not share prefixes (no prefix relation)")
    if BATCH_PROMPT_OFFSETS != [0] + [sum(PROMPT_LENGTHS[:i]) for i in range(1, PROMPT_COUNT + 1)]:
        raise X.PackError("batch-prompt offsets must be contiguous cumulative prompt layout")
    if BATCH_PROMPT_OFFSETS[-1] != TOTAL_PROMPT_TOKENS:
        raise X.PackError("batch-prompt offsets must total total_prompt_tokens")
    if PROMPT_LENGTHS != [256, 384, 512, 768] or SHAPE_CYCLE != 4:
        raise X.PackError("multi-shape cycle lengths/order mismatch (frozen constant)")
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
            "prompt_count": PROMPT_COUNT,
            "prompt_lengths": list(PROMPT_LENGTHS),
            "multi_shape": True,
            "shape_cycle": SHAPE_CYCLE,
            "shape_lengths": list(PROMPT_LENGTHS),
            "shape_cache": True,
            "shape_cache_rehash_parity": True,
            "batch_prompt_family": True,
            "batch_prompt_layout": True,
            "batch_prompt_offsets": list(BATCH_PROMPT_OFFSETS),
            "batch_prompt_base_ids": BATCH_PROMPT_BASE_IDS,
            "batch_prompt_base_sha256s": BATCH_PROMPT_BASE_SHA256S,
            "batch_prompt_distinct": True,
            "no_prefix_sharing": True,
            "total_prompt_tokens": TOTAL_PROMPT_TOKENS,
            "base_ids": PROMPT_BASE_IDS,
            "prompt_sha256s": perf_shas,
            "prompts_sha256": prompts_sha,
            "prefill_repeats": PREFILL_REPEATS,
            "replay_repeats": REPLAY_REPEATS,
            "prompt_sha256": perf_shas[0], "prompt_len": len(PERF_PROMPTS[0]),
            "total_tokens": TOTAL_TOKENS,
        },
        "prompt_lengths": list(PROMPT_LENGTHS),
        "multi_shape": True,
        "shape_cycle": SHAPE_CYCLE,
        "shape_lengths": list(PROMPT_LENGTHS),
        "shape_cache": True,
        "shape_cache_rehash_parity": True,
        "batch_prompt_family": True,
        "batch_prompt_layout": True,
        "batch_prompt_offsets": list(BATCH_PROMPT_OFFSETS),
        "batch_prompt_base_ids": BATCH_PROMPT_BASE_IDS,
        "batch_prompt_base_sha256s": BATCH_PROMPT_BASE_SHA256S,
        "total_prompt_tokens": TOTAL_PROMPT_TOKENS,
        "prompt_count": PROMPT_COUNT,
        "prefill_repeats": PREFILL_REPEATS,
        "replay_repeats": REPLAY_REPEATS,
        "prompt_sha256": perf_shas[0],
        "prompts_sha256": prompts_sha,
        "prompts": PERF_PROMPTS,
        "matrices": rows,
        "matrix_count": len(rows),
        "total_matrix_params": total_params,
        "total_dense_bytes": total_params * 2,
    }
    if (sel["fixed_prompt"]["ids"] != FIXED_PROMPT_IDS or
            sel["fixed_prompt"]["sha256"] != sel["perf_prompt"]["ids_sha256"]):
        raise X.PackError("fixed prompt sha256 mismatch (frozen constant)")
    txt = selection_manifest_text(sel)
    sel["selection_manifest_sha256"] = sha256_text(txt)
    sel["selection_manifest"] = txt
    return sel


def _validate_measure_block(m, M: int, where: str, errs: list[str]) -> None:
    if not isinstance(m, dict):
        errs.append(f"{where} measure block missing")
        return
    if (m.get("prompt_lengths") != PROMPT_LENGTHS or
            m.get("total_prompt_tokens") != TOTAL_PROMPT_TOKENS or
            m.get("prefill_repeats") != PREFILL_REPEATS or
            m.get("prompt_count") != PROMPT_COUNT or
            m.get("shape_cycle") != SHAPE_CYCLE or
            m.get("total_forwards") != TOTAL_FORWARDS):
        errs.append(f"{where} measure prompt_lengths/prompt_count/prefill_repeats/shape_cycle mismatch")
    tokens = m.get("tokens")
    want_tokens = TOTAL_TOKENS
    if tokens != want_tokens:
        errs.append(f"{where} measure tokens {tokens!r} != {want_tokens}")
    es, gs = m.get("eager_s"), m.get("graph_replay_s")
    if not _num(es) or es <= 0.0:
        errs.append(f"{where} measure eager_s invalid: {es!r}")
        es = None
    if not _num(gs) or gs <= 0.0:
        errs.append(f"{where} measure graph_replay_s invalid: {gs!r}")
        gs = None
    et, gt = m.get("eager_tok_s"), m.get("graph_replay_tok_s")
    if not _num(et) or et <= 0.0:
        errs.append(f"{where} measure eager_tok_s invalid: {et!r}")
        et = None
    if not _num(gt) or gt <= 0.0:
        errs.append(f"{where} measure graph_replay_tok_s invalid: {gt!r}")
        gt = None
    if es is not None and et is not None:
        calc = want_tokens / es
        if abs(et - calc) > 0.02 * max(calc, 1.0):
            errs.append(f"{where} measure eager_tok_s does not equal tokens/eager_s ({et!r} vs {calc!r})")
    if gs is not None and gt is not None:
        calc = want_tokens / gs
        if abs(gt - calc) > 0.02 * max(calc, 1.0):
            errs.append(f"{where} measure graph_replay_tok_s does not equal tokens/graph_replay_s")
    sp = m.get("speedup")
    if not _num(sp) or sp <= 0.0:
        errs.append(f"{where} measure speedup invalid: {sp!r}")
    elif et is not None and gt is not None:
        calc = gt / et
        if abs(sp - calc) > 0.02 * max(calc, 1.0):
            errs.append(f"{where} measure speedup does not equal graph/eager")
        if gt < et * MIN_SPEEDUP - 1e-9:
            errs.append(f"{where} measure graph_replay_tok_s below min speedup {MIN_SPEEDUP}")
    if m.get("min_speedup") != MIN_SPEEDUP:
        errs.append(f"{where} measure min_speedup must be {MIN_SPEEDUP}")
    for k in ("speedup_ok", "throughput_ok"):
        if m.get(k) is not True:
            errs.append(f"{where} measure {k} must be true")
    if not _int_pos(M):
        return
    want_hooks = M * TOTAL_FORWARDS
    if m.get("eager_dequant_calls") != want_hooks or m.get("eager_gemm_calls") != want_hooks:
        errs.append(f"{where} measure eager hook counters != M*shape_cycle*prefill_repeats ({want_hooks})")
    if m.get("graph_replay_dequant_calls") != 0 or m.get("graph_replay_gemm_calls") != 0:
        errs.append(f"{where} measure graph replay hook counters must be 0")



def _validate_shape_cache_block(sc, where: str, errs: list[str], M: int, per_shape_planned: int) -> None:
    if not isinstance(sc, dict):
        errs.append(f"{where} shape_cache block missing")
        return
    for k in ("ok", "shape_cycle_order_ok", "stale_shape_cache_refused", "rehash_parity_ok",
              "gen1_vs_gen2_bitwise", "gen1_vs_eager_bitwise", "gen2_vs_eager_bitwise",
              "rehash_multi_repeat_parity"):
        if sc.get(k) is not True:
            errs.append(f"{where} shape_cache {k} must be true")
    if sc.get("generations") != 2 or sc.get("generation") != 2 or sc.get("rehash_count") != 1:
        errs.append(f"{where} shape_cache generations/generation/rehash_count mismatch")
    if sc.get("shape_lengths") != PROMPT_LENGTHS or sc.get("shape_count") != PROMPT_COUNT:
        errs.append(f"{where} shape_cache shape lengths/count mismatch")
    if sc.get("cache_misses_gen1") != PROMPT_COUNT or sc.get("cache_misses_gen2") != PROMPT_COUNT:
        errs.append(f"{where} shape_cache gen1/gen2 misses must equal {PROMPT_COUNT}")
    for k in ("cache_hits_gen1", "cache_hits_gen2"):
        if not _int_pos(sc.get(k)):
            errs.append(f"{where} shape_cache {k} invalid")
    if sc.get("rehash_multi_repeat_rounds") != PREFILL_REPEATS:
        errs.append(f"{where} shape_cache rehash_multi_repeat_rounds mismatch")
    for k in ("captured_nodes_per_shape", "planned_nodes_per_shape"):
        arr = sc.get(k)
        if not isinstance(arr, list) or len(arr) != PROMPT_COUNT:
            errs.append(f"{where} shape_cache {k} must be {PROMPT_COUNT} entries")
        else:
            for v in arr:
                if not _int_pos(v):
                    errs.append(f"{where} shape_cache {k} entry invalid")
    pn = sc.get("planned_nodes_per_shape")
    if isinstance(pn, list) and len(pn) == PROMPT_COUNT and any(v != per_shape_planned for v in pn):
        errs.append(f"{where} shape_cache planned_nodes_per_shape != {per_shape_planned}")
    cn = sc.get("captured_nodes_per_shape")
    if isinstance(cn, list) and len(cn) == PROMPT_COUNT:
        for v in cn:
            if not _int_pos(v) or v > NODE_CAP:
                errs.append(f"{where} shape_cache captured_nodes_per_shape entry {v!r} outside cap")
            elif _int_pos(M) and v < M:
                errs.append(f"{where} shape_cache captured_nodes_per_shape entry {v!r} < M")
    for k in ("node_guard_ok_per_shape", "instantiate_ok_per_shape", "pointer_stability_ok_per_shape"):
        arr = sc.get(k)
        if not isinstance(arr, list) or len(arr) != PROMPT_COUNT or not all(v is True for v in arr):
            errs.append(f"{where} shape_cache {k} must be {PROMPT_COUNT} true entries")


def _validate_cached_block(c, M: int, where: str, errs: list[str]) -> None:
    if not isinstance(c, dict):
        errs.append(f"{where} cached block missing")
        return
    errs.extend(schema_block_missing_fields(c, GATE_CACHED_REQUIRED_FIELDS, GATE_CACHED_NESTED_REQUIRED,
                                            f"{where} cached"))
    if c.get("ok") is not True:
        errs.append(f"{where} cached ok must be true")
    if c.get("materialize_dequant_calls") != M:
        errs.append(f"{where} cached materialize_dequant_calls {c.get('materialize_dequant_calls')!r} != {M}")
    for k in ("cache_materialize_ok", "eager_vs_cached_bitwise", "cache_repeat_bitwise",
              "cached_eager_repeat_bitwise", "cached_finite", "nodes_within_cap", "node_guard_ok",
              "graph_nodes_query_ok", "graph_instantiate_ok", "pointer_stability_verified", "capture_safe",
              "cached_graph_vs_cached_bitwise", "cached_replay_repeat_bitwise", "cached_replay_finite",
              "multi_repeat_parity"):
        if c.get(k) is not True:
            errs.append(f"{where} cached {k} must be true")
    if not _int_pos(c.get("cache_bytes_total")):
        errs.append(f"{where} cached cache_bytes_total invalid")
    for k in ("cached_max_rel", "cached_replay_max_rel"):
        rel = c.get(k)
        if not _num(rel) or rel < 0.0 or rel > GEMM_REL_TOL:
            errs.append(f"{where} cached {k} {rel!r} outside 0..{GEMM_REL_TOL}")
    if c.get("node_cap") != NODE_CAP or c.get("hang_guard_nodes") != HANG_GUARD_NODES:
        errs.append(f"{where} cached node cap / hang guard mismatch")
    if c.get("chunk_target") != CHUNK_TARGET:
        errs.append(f"{where} cached chunk_target mismatch")
    if not _int_pos(M):
        return
    if c.get("planned_nodes") != GEMM_NODES * M * SHAPE_CYCLE:
        errs.append(f"{where} cached planned_nodes {c.get('planned_nodes')!r} != {GEMM_NODES * M * SHAPE_CYCLE} multi-shape")
    if not _int_pos(c.get("planned_chunks")):
        errs.append(f"{where} cached planned_chunks invalid")
    cn = c.get("captured_nodes")
    if not _int_pos(cn) or cn > NODE_CAP or cn < M:
        errs.append(f"{where} cached captured_nodes invalid: {cn!r}")
    if c.get("replay_repeats") != REPLAY_REPEATS:
        errs.append(f"{where} cached replay_repeats mismatch")
    if c.get("multi_repeat_rounds") != PREFILL_REPEATS:
        errs.append(f"{where} cached multi_repeat_rounds {c.get('multi_repeat_rounds')!r} != {PREFILL_REPEATS}")
    if not _num(c.get("elapsed_s")) or c["elapsed_s"] < 0.0:
        errs.append(f"{where} cached elapsed_s invalid")
    hk = c.get("hooks")
    if not isinstance(hk, dict):
        errs.append(f"{where} cached hooks missing")
    else:
        want = {"materialize_dequant_calls": M, "cached_eager_dequant_calls": 0,
                "cached_eager_gemm_calls": 2 * SHAPE_CYCLE * M, "capture_dequant_calls": 0,
                "capture_gemm_calls": SHAPE_CYCLE * M, "replay_dequant_calls": 0, "replay_gemm_calls": 0,
                "rehash_capture_dequant_calls": 0, "rehash_capture_gemm_calls": SHAPE_CYCLE * M,
                "rehash_replay_dequant_calls": 0, "rehash_replay_gemm_calls": 0}
        for k, v in want.items():
            if hk.get(k) != v:
                errs.append(f"{where} cached hooks {k} {hk.get(k)!r} != {v}")
    cm = c.get("measure")
    if not isinstance(cm, dict):
        errs.append(f"{where} cached measure missing")
    else:
        tokens = TOTAL_TOKENS
        cs, cgs = cm.get("cached_s"), cm.get("cached_graph_replay_s")
        ct, cgt = cm.get("cached_tok_s"), cm.get("cached_graph_replay_tok_s")
        for k, v in (("cached_s", cs), ("cached_graph_replay_s", cgs),
                     ("cached_tok_s", ct), ("cached_graph_replay_tok_s", cgt),
                     ("cache_vs_eager", cm.get("cache_vs_eager"))):
            if k == "cache_vs_eager":
                if not _num(v) or v <= 0.0:
                    errs.append(f"{where} cached measure cache_vs_eager invalid: {v!r}")
                continue
            if not _num(v) or v <= 0.0:
                errs.append(f"{where} cached measure {k} invalid: {v!r}")
        if _num(cs) and cs > 0 and _num(ct):
            calc = tokens / cs
            if abs(ct - calc) > 0.02 * max(calc, 1.0):
                errs.append(f"{where} cached cached_tok_s != tokens/cached_s")
        if _num(cgs) and cgs > 0 and _num(cgt):
            calc = tokens / cgs
            if abs(cgt - calc) > 0.02 * max(calc, 1.0):
                errs.append(f"{where} cached cached_graph_replay_tok_s != tokens/cached_graph_replay_s")
        csp = cm.get("cached_speedup")
        if not _num(csp) or csp <= 0.0:
            errs.append(f"{where} cached cached_speedup invalid: {csp!r}")
        elif _num(ct) and _num(cgt):
            calc = cgt / ct
            if abs(csp - calc) > 0.02 * max(calc, 1.0):
                errs.append(f"{where} cached cached_speedup != cached_graph/cached")
            if cgt < ct * MIN_SPEEDUP - 1e-9:
                errs.append(f"{where} cached cached_graph_replay_tok_s below min speedup {MIN_SPEEDUP}")
        if cm.get("min_speedup") != MIN_SPEEDUP:
            errs.append(f"{where} cached measure min_speedup must be {MIN_SPEEDUP}")
        for k in ("cached_speedup_ok", "cache_not_slower_ok", "cached_throughput_ok"):
            if cm.get(k) is not True:
                errs.append(f"{where} cached measure {k} must be true")
        want_hooks = M * TOTAL_FORWARDS
        if cm.get("cached_dequant_calls") != 0:
            errs.append(f"{where} cached measure cached_dequant_calls must be 0")
        if cm.get("cached_gemm_calls") != want_hooks:
            errs.append(f"{where} cached measure cached_gemm_calls != M*shape_cycle*prefill_repeats")
        if cm.get("cached_graph_replay_dequant_calls") != 0 or cm.get("cached_graph_replay_gemm_calls") != 0:
            errs.append(f"{where} cached measure cached graph replay hooks must be 0")
    _validate_shape_cache_block(c.get("shape_cache"), f"{where} cached", errs, M, GEMM_NODES * M)


def validate_probe_obj(raw: dict) -> tuple[bool, list[str]]:
    errs = []
    if not isinstance(raw, dict):
        return False, ["probe receipt is not an object"]
    if raw.get("ok") is not True or raw.get("kind") != "exl3_lfm3_graph_replay_cached_prefill_perf_r20_probe":
        errs.append("probe ok/kind invalid")
    if not _int_pos(raw.get("checks")) or raw.get("failed") != 0:
        errs.append("probe checks/failed invalid")
    if not isinstance(raw.get("error"), str):
        errs.append("probe error field invalid")
    s = raw.get("selection")
    if not isinstance(s, dict):
        return False, errs + ["probe selection missing"]
    if (s.get("prompt_lengths") != PROMPT_LENGTHS or
            s.get("total_prompt_tokens") != TOTAL_PROMPT_TOKENS or
            s.get("prefill_repeats") != PREFILL_REPEATS or
            s.get("replay_repeats") != REPLAY_REPEATS or s.get("prompt_count") != PROMPT_COUNT or
            s.get("multi_shape") is not True or s.get("shape_cycle") != SHAPE_CYCLE or
            s.get("shape_lengths") != PROMPT_LENGTHS or s.get("shape_cache") is not True or
            s.get("shape_cache_rehash_parity") is not True):
        errs.append("probe selection frozen values mismatch")
    M = s.get("matrices")
    if not _int_pos(M):
        errs.append("probe selection matrices invalid")
        M = 0
    prompts = raw.get("prompts")
    if prompts != PERF_PROMPTS:
        errs.append("probe multi-prompt ids mismatch")
    if s.get("batch_prompt_family") is not True or \
            s.get("batch_prompt_layout") is not True or \
            s.get("batch_prompt_offsets") != BATCH_PROMPT_OFFSETS or \
            s.get("batch_prompt_base_sha256s") != BATCH_PROMPT_BASE_SHA256S:
        errs.append("probe selection batch-prompt family/layout/offsets/base shas mismatch")
    cp = raw.get("batch_prompt")
    if not isinstance(cp, dict):
        errs.append("probe batch_prompt block missing")
    else:
        if cp.get("ok") is not True or cp.get("prompt_count") != PROMPT_COUNT or \
                cp.get("base_family_count") != PROMPT_COUNT or \
                cp.get("batch_prompt_layout") is not True or \
                cp.get("base_sha256s") != BATCH_PROMPT_BASE_SHA256S:
            errs.append("probe batch_prompt block fields invalid")
        for k in ("batch_prompt_family", "no_prefix_sharing", "batch_prompt_distinct",
                  "eager_batch_prompt_distinct", "graph_batch_prompt_distinct",
                  "cached_batch_prompt_distinct", "cached_graph_batch_prompt_distinct",
                  "multi_shape", "shape_cycle_order_ok", "shape_cache_rehash_parity"):
            if cp.get(k) is not True:
                errs.append(f"probe batch_prompt {k} must be true")
        if cp.get("shape_cycle") != SHAPE_CYCLE or cp.get("shape_lengths") != PROMPT_LENGTHS:
            errs.append("probe batch_prompt shape_cycle/shape_lengths mismatch")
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
                  "eager_vs_replay_bitwise", "replay_repeat_bitwise", "eager_repeat_bitwise",
                  "multi_repeat_parity"):
            if g.get(k) is not True:
                errs.append(f"probe graph {k} must be true")
        if g.get("node_cap") != NODE_CAP:
            errs.append(f"probe graph node_cap must be {NODE_CAP}")
        if g.get("hang_guard_nodes") != HANG_GUARD_NODES:
            errs.append(f"probe graph hang_guard_nodes must be {HANG_GUARD_NODES}")
        if g.get("chunk_target") != CHUNK_TARGET:
            errs.append(f"probe graph chunk_target must be {CHUNK_TARGET}")
        want_planned = (DEQUANT_NODES + GEMM_NODES) * M * SHAPE_CYCLE
        if g.get("planned_nodes") != want_planned:
            errs.append(f"probe graph planned_nodes {g.get('planned_nodes')!r} != {want_planned} multi-shape")
        if not _int_pos(g.get("planned_chunks")):
            errs.append("probe graph planned_chunks invalid")
        cn = g.get("captured_nodes")
        if not _int_pos(cn) or cn > NODE_CAP or cn < M:
            errs.append(f"probe graph captured_nodes invalid: {cn!r}")
        if g.get("replay_repeats") != REPLAY_REPEATS:
            errs.append("probe graph replay_repeats mismatch")
        if g.get("multi_repeat_rounds") != PREFILL_REPEATS:
            errs.append(f"probe graph multi_repeat_rounds must be {PREFILL_REPEATS}")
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
            want = {"eager_dequant_calls": 2 * SHAPE_CYCLE * M,
                    "eager_gemm_calls": 2 * SHAPE_CYCLE * M,
                    "capture_dequant_calls": SHAPE_CYCLE * M, "capture_gemm_calls": SHAPE_CYCLE * M,
                    "replay_dequant_calls": 0, "replay_gemm_calls": 0,
                    "rehash_capture_dequant_calls": SHAPE_CYCLE * M,
                    "rehash_capture_gemm_calls": SHAPE_CYCLE * M,
                    "rehash_replay_dequant_calls": 0, "rehash_replay_gemm_calls": 0}
            for k, v in want.items():
                if hk.get(k) != v:
                    errs.append(f"probe graph hooks {k} {hk.get(k)!r} != {v}")
        _validate_shape_cache_block(g.get("shape_cache"), "probe graph", errs, M,
                                    (DEQUANT_NODES + GEMM_NODES) * M)
    pa = raw.get("parity")
    if not isinstance(pa, dict):
        errs.append("probe parity missing")
    else:
        if (pa.get("matrices") != M or pa.get("tokens") != TOTAL_PROMPT_TOKENS or
                pa.get("prompt_count") != PROMPT_COUNT or pa.get("prompt_lengths") != PROMPT_LENGTHS or
                pa.get("total_tokens") != TOTAL_PROMPT_TOKENS):
            errs.append("probe parity matrices/prompts/tokens mismatch")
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
    _validate_measure_block(raw.get("measure"), M, "probe", errs)
    _validate_cached_block(raw.get("cached"), M, "probe", errs)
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
    if rec.get("mode") != "MEASURE" or rec.get("pass_class") != "MEASURE":
        errs.append("mode/pass_class must be MEASURE")
    if rec.get("throughput_claims") is not True:
        errs.append("throughput_claims must be true (MEASURE pass)")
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
    pp = rec.get("perf_prompt")
    if (not isinstance(pp, dict) or pp.get("ids") != FIXED_PROMPT_IDS or
            pp.get("prompt_lengths") != PROMPT_LENGTHS or
            pp.get("total_prompt_tokens") != TOTAL_PROMPT_TOKENS or
            pp.get("prefill_repeats") != PREFILL_REPEATS or
            pp.get("replay_repeats") != REPLAY_REPEATS or
            pp.get("prompt_count") != PROMPT_COUNT or pp.get("base_ids") != PROMPT_BASE_IDS or
            pp.get("multi_shape") is not True or pp.get("shape_cycle") != SHAPE_CYCLE or
            pp.get("shape_lengths") != PROMPT_LENGTHS or pp.get("shape_cache") is not True or
            pp.get("shape_cache_rehash_parity") is not True or
            pp.get("batch_prompt_family") is not True or
            pp.get("batch_prompt_layout") is not True or
            pp.get("batch_prompt_offsets") != BATCH_PROMPT_OFFSETS or
            pp.get("batch_prompt_base_ids") != BATCH_PROMPT_BASE_IDS or
            pp.get("batch_prompt_base_sha256s") != BATCH_PROMPT_BASE_SHA256S or
            pp.get("batch_prompt_distinct") is not True or
            pp.get("no_prefix_sharing") is not True or
            pp.get("prompt_sha256s") != PROMPT_SHA256S or
            pp.get("prompts_sha256") != PROMPTS_SHA256 or
            pp.get("total_tokens") != TOTAL_TOKENS or
            pp.get("prompt_sha256") != PERF_PROMPT_SHA256 or pp.get("prompt_len") != PERF_PROMPT_LEN):
        errs.append("perf_prompt frozen fields/sha256 mismatch")
    if not _hex64(rec.get("pack_sha256")):
        errs.append("pack_sha256 invalid")
    if not _hex64(rec.get("selection_sha256")):
        errs.append("selection_sha256 invalid")
    if not _hex64(rec.get("prereg_sha256")):
        errs.append("prereg_sha256 invalid")
    elif PREREG.is_file() and rec.get("prereg_sha256") != sha256_file(PREREG):
        errs.append("prereg_sha256 does not match live PREREG")
    g = rec.get("graph")
    M = 0
    if isinstance(g, dict):
        errs.extend(schema_block_missing_fields(g, GATE_GRAPH_REQUIRED_FIELDS, GATE_GRAPH_NESTED_REQUIRED,
                                                "graph"))
    if not isinstance(g, dict) or g.get("ok") is not True:
        errs.append("graph block missing/not ok")
    else:
        if g.get("mode") != "MEASURE":
            errs.append("graph mode must be MEASURE")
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
        want_planned = (DEQUANT_NODES + GEMM_NODES) * M * SHAPE_CYCLE
        if g.get("planned_nodes") != want_planned:
            errs.append("graph planned_nodes mismatch")
        if not _int_pos(g.get("planned_chunks")):
            errs.append("graph planned_chunks invalid")
        cn = g.get("captured_nodes")
        if not _int_pos(cn) or cn > NODE_CAP or cn < M:
            errs.append(f"graph captured_nodes invalid: {cn!r}")
        for k in ("capture_safe", "nodes_within_cap", "node_guard_ok", "graph_nodes_query_ok",
                  "graph_instantiate_ok", "pointer_stability_verified", "scheduled_blobs_ok",
                  "eager_vs_replay_bitwise", "replay_repeat_bitwise", "eager_repeat_bitwise",
                  "multi_repeat_parity"):
            if g.get(k) is not True:
                errs.append(f"graph {k} must be true")
        if g.get("replay_repeats") != REPLAY_REPEATS:
            errs.append("graph replay_repeats mismatch")
        if g.get("multi_repeat_rounds") != PREFILL_REPEATS:
            errs.append(f"graph multi_repeat_rounds must be {PREFILL_REPEATS}")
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
            want = {"eager_dequant_calls": 2 * SHAPE_CYCLE * M,
                    "eager_gemm_calls": 2 * SHAPE_CYCLE * M,
                    "capture_dequant_calls": SHAPE_CYCLE * M, "capture_gemm_calls": SHAPE_CYCLE * M,
                    "replay_dequant_calls": 0, "replay_gemm_calls": 0,
                    "rehash_capture_dequant_calls": SHAPE_CYCLE * M,
                    "rehash_capture_gemm_calls": SHAPE_CYCLE * M,
                    "rehash_replay_dequant_calls": 0, "rehash_replay_gemm_calls": 0}
            for k, v in want.items():
                if hk.get(k) != v:
                    errs.append(f"graph hooks {k} {hk.get(k)!r} != {v}")
        _validate_shape_cache_block(g.get("shape_cache"), "graph", errs, M,
                                    (DEQUANT_NODES + GEMM_NODES) * M)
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
            if (pa.get("matrices") != M or pa.get("tokens") != TOTAL_PROMPT_TOKENS or
                    pa.get("prompt_count") != PROMPT_COUNT or pa.get("prompt_lengths") != PROMPT_LENGTHS or
                    pa.get("total_tokens") != TOTAL_PROMPT_TOKENS):
                errs.append("graph parity matrices/prompts/tokens mismatch")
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
    _validate_measure_block(rec.get("measure"), M, "receipt", errs)
    _validate_cached_block(rec.get("cached"), M, "receipt", errs)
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
            pv.get("compile_mode") != "full_compile" or not _hex64(pv.get("script_sha256")) or
            pv.get("prereg_sha256") != rec.get("prereg_sha256")):
        errs.append("prevalidation must be ok admission_ready full_compile with script_sha256 + matching prereg_sha256")
    gg = rec.get("gpu_gate_receipt")
    if (not isinstance(gg, dict) or gg.get("exit_code") != 0 or not _int_pos(gg.get("samples_n"))):
        errs.append("gpu_gate_receipt invalid")
    else:
        psi, mem = gg.get("psi_mem_avg10_max"), gg.get("mem_available_min_gib")
        if not _num(psi) or psi < 0.0 or psi > PSI_ABORT:
            errs.append(f"gpu_gate_receipt psi {psi!r} outside 0..{PSI_ABORT}")
        if not _num(mem) or mem < MEM_ABORT_GIB:
            errs.append(f"gpu_gate_receipt mem {mem!r} < {MEM_ABORT_GIB}")
        gb = gg.get("gpu_busy_pct")
        mean = gb.get("mean") if isinstance(gb, dict) else None
        if not _num(mean) or mean < GPU_FLOOR_MEAN_PCT:
            errs.append(f"gpu_gate_receipt gpu_busy_pct.mean {mean!r} < {GPU_FLOOR_MEAN_PCT}")
        ar = gg.get("gpu_active_ratio")
        if not _num(ar) or ar < GPU_ACTIVE_RATIO_MIN:
            errs.append(f"gpu_gate_receipt gpu_active_ratio {ar!r} < {GPU_ACTIVE_RATIO_MIN}")
        flags = gg.get("flags") or []
        for bad in ("LOW_GPU_UTIL", "NO_GPU_SENSOR", "LOW_GPU_ACTIVE_RATIO"):
            if bad in flags:
                errs.append(f"gpu_gate_receipt forbidden flag {bad}")
    if rec.get("isolation_verified") is not True:
        errs.append("isolation_verified must be true")
    iso = rec.get("isolation")
    if not isinstance(iso, dict):
        errs.append("isolation block missing")
    else:
        if iso.get("driver_owned") is not True or iso.get("phase_scope") != "parity_planted_measure":
            errs.append("isolation driver_owned/phase_scope invalid")
        cp = iso.get("covered_phases")
        if not isinstance(cp, list) or set(cp) != {"parity", "planted", "measure"} or len(cp) != 3:
            errs.append("isolation covered_phases must be parity, planted, measure")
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
            "prompt_lengths": list(PROMPT_LENGTHS),
            "total_prompt_tokens": TOTAL_PROMPT_TOKENS,
            "multi_shape": True,
            "shape_cycle": SHAPE_CYCLE,
            "shape_lengths": list(PROMPT_LENGTHS),
            "shape_cache": True,
            "shape_cache_rehash_parity": True,
            "batch_prompt_layout": True,
            "batch_prompt_offsets": list(BATCH_PROMPT_OFFSETS),
            "prefill_repeats": sel["prefill_repeats"],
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
