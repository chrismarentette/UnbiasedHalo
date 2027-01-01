#!/usr/bin/env python3
"""Real-W1-blob QFN/qwen4exp expert_layouts forged-upstream MoE expert-cache path MEASURE harness
(card 021761, exl3-expert-offload-decode-cache-prefetch-r87).  NO downloads; real on-hand W1 LFM3 EXL3 weights read-only.

Builds the deterministic canonical QFN/qwen4exp expert_layouts v8 uniform K=4 mul1 fixture from the REAL on-hand
W1 LFM3 dense-EXL3 pack (`lfm3_q4.exl3pack`, frozen sha256/bytes, 26 selected real matrix blobs byte-copied with
no re-quantization) through merged a2b5a8 model attach/placement/uniform-layout guards.  A deterministic
mock-source fixture (sha eadb42b9...) exists ONLY for node3 dry-run/prevalidation where the W1 pack is absent;
the real fixture sha256 is computed/double-build-checked at gate time and the gate validator requires
real_source_verified=true + mock_source=false.  Adds the forged upstream expert-offload/MoE cache arm: pinned host
real-blob store + bounded per-expert-sized GPU slots (cap-3 x 6316032 B) with deterministic LRU, lazy warmup,
hit/miss/eviction accounting and H2D counted only on misses.  R87 adds the exact-equivalent triginta-tres-viginti-lane multi-stream
phase-aware tuned prefetch scheduling arm: O(1) direct-indexed slot table on the hit path + deterministic
adaptive lookahead window (stream-primed depth-3 start, growing/shrinking within [2,3] over tuned epochs
[8,32] starting at 16) with seventy-five prefetch streams (1 primary + 74 dedicated phase lanes assigned round-robin
per phase boundary, `lane = 1 + (boundary_index % 74)`) and a bounded phase-aware pair preload: on the
block-8 x 2-layer routing the dispatch stream forms 16-dispatch phases with a constant routed-expert pair;
within min(lookahead, 2) dispatches of a phase boundary the scheduler issues both incoming-phase experts
(phase_boundary_issues accounting, distance 1..2) on the boundary's dedicated phase lane overlapped with
current dispatch compute, while intra-phase dispatches refill route[i+lookahead] clamped to the current
phase end (never crossing a boundary; distance-d1/d2/d3 issue accounting).  Deterministic
decode H2D = (misses+prefetches)*blob B: 64*6316032 B = 404226048 B.  Reports resident, staged, cached and prefetch arms separately:
load_s / decode_tok_s / H2D bytes (decode-only perf); dequant-once counters unchanged (1 dequant / 2 GEMM /
1 swiglu per dispatch); parity exact / cross-arm + repeat bitwise / rel<=0.02 (dequant<=1e-3); 15 runtime +
12 planted (rc=1) negctls; switches 852, docs PASS; clean isolation floor>=20%; frozen PREREG + prevalidation receipt.

Upstream design reference (no source copied; attribution header in probe .cu):
vcruz305/exllamav3-amd README.strix-halo.md @e00ee9e2a (MIT, gfx1151 Strix Halo EXL3) and turboderp-org/exllamav3
master @4a6d9e225 (MIT, EXL3 codec/cache anchor); CarouselAether/rocm_exl3 unresolved locally pending PA GO.

Phases: fixture | select | parity | measure | gate | prevalidate | dry-run.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import time

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import exl3_pack as X  # noqa: E402
import exl3_qfn_model_attach as A  # noqa: E402
import exl3_qfn_validate as Q  # noqa: E402

EXPECTED_GATE = "exl3-expert-offload-decode-cache-prefetch-r87"
PREREG = ROOT / "docs" / "EXL3_EXPERT_OFFLOAD_DECODE_CACHE_PREFETCH_R87_PREREG.md"
CACHE_CONFIG = {
    "max_slots": 3, "slot_bytes": 6316032, "max_cache_bytes": 3 * 6316032,
    "policy": "lru_deterministic", "store": "pinned_host_full_4_experts_real_w1_blobs",
    "eviction_boundary_capacity": 3, "exact_boundary_capacity": 4,
    "eviction_boundary_sequence": [0, 1, 2, 0, 3, 1, 0, 3, 3],
    "decode_hits": 448, "decode_misses": 64, "decode_evictions": 61, "decode_lookups": 512,
}
PREFETCH_CONFIG = {
    "max_slots": 3, "slot_bytes": 6316032, "max_cache_bytes": 3 * 6316032,
    "policy": "multi_stream_phase_aware_tuned_adaptive_window_lru",
    "initial_lookahead": 3, "min_lookahead": 2, "max_lookahead": 3,
    "initial_epoch_dispatches": 16, "min_epoch_dispatches": 8, "max_epoch_dispatches": 32,
    "adaptive_epoch_dispatches": 16, "stream_priming": True,
    "phase_len": 16, "phase_boundary_window": 2,
    "hitpath": "direct_indexed_slot_of", "prefetch_stream": True,
    "store": "pinned_host_full_4_experts_real_w1_blobs",
    "decode_hits": 512, "decode_misses": 0, "decode_evictions": 61, "decode_lookups": 512,
    "decode_prefetches": 64, "decode_prefetch_hits": 64,
    "decode_h2d_bytes": 64 * 6316032,
    "decode_adaptive_switches": 0, "decode_epoch_switches": 1,
    "decode_final_epoch_dispatches": 32, "decode_final_lookahead": 3,
    "decode_prefetch_issues_d1": 0,
    "decode_prefetch_issues_d2": 0, "decode_prefetch_issues_d3": 0,
    "decode_stream_prime_issues": 2, "decode_phase_boundary_issues": 62,
    "multi_stream": True, "dual_stream": True, "phase_aware": True, "prefetch_streams": 75,
    "decode_stream_primary_issues": 2, "decode_stream_phase_issues": 62,
    "decode_stream_phase_lane1_issues": 2, "decode_stream_phase_lane2_issues": 2,
    "decode_stream_phase_lane3_issues": 2, "decode_stream_phase_lane4_issues": 2,
    "decode_stream_phase_lane5_issues": 2, "decode_stream_phase_lane6_issues": 2,
    "decode_stream_phase_lane7_issues": 2, "decode_stream_phase_lane8_issues": 2,
    "decode_stream_phase_lane9_issues": 2, "decode_stream_phase_lane10_issues": 2,
    "decode_stream_phase_lane11_issues": 2, "decode_stream_phase_lane12_issues": 2,
    "decode_stream_phase_lane13_issues": 2, "decode_stream_phase_lane14_issues": 2,
    "decode_stream_phase_lane15_issues": 2,
    "decode_stream_phase_lane16_issues": 2,
    "decode_stream_phase_lane17_issues": 2,
    "decode_stream_phase_lane20_issues": 2,
    "decode_stream_phase_lane21_issues": 2,
    "decode_stream_phase_lane22_issues": 2,
    "decode_stream_phase_lane23_issues": 2,
    "decode_stream_phase_lane24_issues": 2,
    "decode_stream_phase_lane25_issues": 2,
    "decode_stream_phase_lane26_issues": 2,
    "decode_stream_phase_lane27_issues": 2,
    "decode_stream_phase_lane28_issues": 2,
    "decode_stream_phase_lane29_issues": 2,
    "decode_stream_phase_lane30_issues": 2,
    "decode_stream_phase_lane31_issues": 2,
    "decode_stream_phase_lane32_issues": 0,
    "decode_stream_phase_lane33_issues": 0,
    "decode_stream_phase_lane34_issues": 0,
    "decode_stream_phase_lane35_issues": 0,
    "decode_stream_phase_lane36_issues": 0,
    "decode_stream_phase_lane37_issues": 0,
    "decode_stream_phase_lane38_issues": 0,
    "decode_stream_phase_lane39_issues": 0,
    "decode_stream_phase_lane40_issues": 0,
    "decode_stream_phase_lane41_issues": 0,
    "decode_stream_phase_lane42_issues": 0,
    "decode_stream_phase_lane43_issues": 0,
    "decode_stream_phase_lane44_issues": 0,
    "decode_stream_phase_lane45_issues": 0,
    "decode_stream_phase_lane46_issues": 0,
    "decode_stream_phase_lane47_issues": 0,
    "decode_stream_phase_lane48_issues": 0,
    "decode_stream_phase_lane49_issues": 0,
    "decode_stream_phase_lane50_issues": 0,
    "decode_stream_phase_lane51_issues": 0,
    "decode_stream_phase_lane52_issues": 0,
    "decode_stream_phase_lane53_issues": 0,
    "decode_stream_phase_lane54_issues": 0,
    "decode_stream_phase_lane55_issues": 0,
    "decode_stream_phase_lane56_issues": 0,
    "decode_stream_phase_lane57_issues": 0,
    "decode_stream_phase_lane58_issues": 0,
    "decode_stream_phase_lane59_issues": 0,
    "decode_stream_phase_lane60_issues": 0,
    "decode_stream_phase_lane61_issues": 0,
    "decode_stream_phase_lane62_issues": 0,
    "decode_stream_phase_lane63_issues": 0,
    "decode_stream_phase_lane64_issues": 0,
    "decode_stream_phase_lane65_issues": 0,
    "decode_stream_phase_lane66_issues": 0,
    "decode_stream_phase_lane67_issues": 0,
    "decode_stream_phase_lane68_issues": 0,
    "decode_stream_phase_lane69_issues": 0,
    "decode_stream_phase_lane70_issues": 0,
    "decode_stream_phase_lane71_issues": 0,
    "decode_stream_phase_lane72_issues": 0,
    "decode_stream_phase_lane73_issues": 0,
    "decode_stream_phase_lane74_issues": 0,
    "decode_stream_phase_lane19_issues": 2,
    "decode_stream_phase_lane18_issues": 2,
    "phase_boundary_stream_phase_lane1_issues": 2, "phase_boundary_stream_phase_lane2_issues": 2,
    "phase_boundary_stream_phase_lane3_issues": 2, "phase_boundary_stream_phase_lane4_issues": 0,
    "phase_boundary_stream_phase_lane5_issues": 0, "phase_boundary_stream_phase_lane6_issues": 0,
    "phase_boundary_stream_phase_lane7_issues": 0, "phase_boundary_stream_phase_lane8_issues": 0,
    "phase_boundary_stream_phase_lane9_issues": 0, "phase_boundary_stream_phase_lane10_issues": 0,
    "phase_boundary_stream_phase_lane11_issues": 0, "phase_boundary_stream_phase_lane12_issues": 0,
    "phase_boundary_stream_phase_lane13_issues": 0, "phase_boundary_stream_phase_lane14_issues": 0,
    "phase_boundary_stream_phase_lane15_issues": 0,
    "phase_boundary_stream_phase_lane16_issues": 0,
    "phase_boundary_stream_phase_lane17_issues": 0,
    "phase_boundary_stream_phase_lane20_issues": 0,
    "phase_boundary_stream_phase_lane21_issues": 0,
    "phase_boundary_stream_phase_lane22_issues": 0,
    "phase_boundary_stream_phase_lane23_issues": 0,
    "phase_boundary_stream_phase_lane24_issues": 0,
    "phase_boundary_stream_phase_lane25_issues": 0,
    "phase_boundary_stream_phase_lane26_issues": 0,
    "phase_boundary_stream_phase_lane27_issues": 0,
    "phase_boundary_stream_phase_lane28_issues": 0,
    "phase_boundary_stream_phase_lane29_issues": 0,
    "phase_boundary_stream_phase_lane30_issues": 0,
    "phase_boundary_stream_phase_lane31_issues": 0,
    "phase_boundary_stream_phase_lane32_issues": 0,
    "phase_boundary_stream_phase_lane33_issues": 0,
    "phase_boundary_stream_phase_lane34_issues": 0,
    "phase_boundary_stream_phase_lane35_issues": 0,
    "phase_boundary_stream_phase_lane36_issues": 0,
    "phase_boundary_stream_phase_lane37_issues": 0,
    "phase_boundary_stream_phase_lane38_issues": 0,
    "phase_boundary_stream_phase_lane39_issues": 0,
    "phase_boundary_stream_phase_lane40_issues": 0,
    "phase_boundary_stream_phase_lane41_issues": 0,
    "phase_boundary_stream_phase_lane42_issues": 0,
    "phase_boundary_stream_phase_lane43_issues": 0,
    "phase_boundary_stream_phase_lane44_issues": 0,
    "phase_boundary_stream_phase_lane45_issues": 0,
    "phase_boundary_stream_phase_lane46_issues": 0,
    "phase_boundary_stream_phase_lane47_issues": 0,
    "phase_boundary_stream_phase_lane48_issues": 0,
    "phase_boundary_stream_phase_lane49_issues": 0,
    "phase_boundary_stream_phase_lane50_issues": 0,
    "phase_boundary_stream_phase_lane51_issues": 0,
    "phase_boundary_stream_phase_lane52_issues": 0,
    "phase_boundary_stream_phase_lane53_issues": 0,
    "phase_boundary_stream_phase_lane54_issues": 0,
    "phase_boundary_stream_phase_lane55_issues": 0,
    "phase_boundary_stream_phase_lane56_issues": 0,
    "phase_boundary_stream_phase_lane57_issues": 0,
    "phase_boundary_stream_phase_lane58_issues": 0,
    "phase_boundary_stream_phase_lane59_issues": 0,
    "phase_boundary_stream_phase_lane60_issues": 0,
    "phase_boundary_stream_phase_lane61_issues": 0,
    "phase_boundary_stream_phase_lane62_issues": 0,
    "phase_boundary_stream_phase_lane63_issues": 0,
    "phase_boundary_stream_phase_lane64_issues": 0,
    "phase_boundary_stream_phase_lane65_issues": 0,
    "phase_boundary_stream_phase_lane66_issues": 0,
    "phase_boundary_stream_phase_lane67_issues": 0,
    "phase_boundary_stream_phase_lane68_issues": 0,
    "phase_boundary_stream_phase_lane69_issues": 0,
    "phase_boundary_stream_phase_lane70_issues": 0,
    "phase_boundary_stream_phase_lane71_issues": 0,
    "phase_boundary_stream_phase_lane72_issues": 0,
    "phase_boundary_stream_phase_lane73_issues": 0,
    "phase_boundary_stream_phase_lane74_issues": 0,
    "phase_boundary_stream_phase_lane19_issues": 0,
    "phase_boundary_stream_phase_lane18_issues": 0,
    "parity_pair_hits": 8, "parity_pair_misses": 0, "parity_pair_prefetches": 4,
    "parity_pair_prefetch_hits": 4, "parity_pair_evictions": 0,
    "parity_pair_h2d_bytes": 4 * 6316032,
    "parity_pair_switches": 0, "parity_pair_epoch_switches": 0,
    "parity_pair_final_epoch_dispatches": 16, "parity_pair_final_lookahead": 3,
    "eviction_boundary_capacity": 3, "eviction_boundary_hits": 6,
    "eviction_boundary_misses": 3, "eviction_boundary_evictions": 4,
    "eviction_boundary_prefetches": 4, "eviction_boundary_prefetch_hits": 3,
    "eviction_boundary_h2d_bytes": 7 * 6316032,
    "eviction_boundary_switches": 0, "eviction_boundary_epoch_switches": 0,
    "eviction_boundary_final_epoch_dispatches": 16,
    "exact_boundary_capacity": 4, "exact_boundary_hits": 8, "exact_boundary_misses": 0,
    "exact_boundary_evictions": 0, "exact_boundary_prefetches": 4,
    "exact_boundary_prefetch_hits": 4, "exact_boundary_h2d_bytes": 4 * 6316032,
    "exact_boundary_switches": 0, "exact_boundary_epoch_switches": 0,
    "exact_boundary_final_epoch_dispatches": 16,
    "phase_boundary_capacity": 3, "phase_boundary_seq_len": 64,
    "phase_boundary_hits": 64, "phase_boundary_misses": 0, "phase_boundary_evictions": 5,
    "phase_boundary_prefetches": 8, "phase_boundary_prefetch_hits": 8,
    "phase_boundary_h2d_bytes": 8 * 6316032,
    "phase_boundary_used_bytes_max": 3 * 6316032,
    "phase_boundary_switches": 0, "phase_boundary_epoch_switches": 1,
    "phase_boundary_final_epoch_dispatches": 32, "phase_boundary_final_lookahead": 3,
    "phase_boundary_issues": 6, "phase_boundary_prime_issues": 2,
    "phase_boundary_stream_primary_issues": 2, "phase_boundary_stream_phase_issues": 6,
}
DEQUANT_REL_TOL = 1e-3
GEMM_REL_TOL = 2e-2
CROSS_ARM_REL_TOL = 2e-2
PSI_ABORT = 5.0
MEM_ABORT_GIB = 2.0
GPU_FLOOR_PCT = 20.0
GPU_ACTIVE_RATIO_MIN = 0.5
VALIDATOR_VERSION = "exl3-expert-offload-decode-cache-prefetch-r87-prevalidate-v1"

# Real on-hand source pack (node2 W1 LFM3 dense-EXL3 canonical pack; NO downloads).
REAL_SOURCE_PACK_CANDIDATES = [
    "/home/ctmar/scratch/unbiased-halo/5d640a-path-a-prep/node2-gate/lfm3_q4.exl3pack",
    "/home/ctmar/scratch/unbiased-halo/270c54-exl3-quant/lfm3_q4.exl3pack",
]
EXPECTED_SOURCE_PACK_SHA256 = "70bd0b6c2cab0dd09f732f35b43e7a9b215dac739507df898e187d2b43cb73c0"
EXPECTED_SOURCE_PACK_BYTES = 1470208629
EXPECTED_MODEL_CONFIG = {"model_type": "qwen4exp", "n_embd": 2048, "q_dim": 2048, "kv_dim": 512,
                         "n_ff": 2048, "num_hidden_layers": 2, "num_experts": 2}
FIXED_CONFIG = {
    "decode_steps": 64, "decode_repeats": 4, "decode_route_block": 8, "parity_rows": 8,
    "layers": 2, "experts_per_layer": 2, "total_experts": 4,
    "decode_dispatches_per_arm": 512, "cache_capacity": 3,
    "cache_decode_hits": 448, "cache_decode_misses": 64, "cache_decode_evictions": 61,
    "prefetch_initial_lookahead": 3, "prefetch_min_lookahead": 2, "prefetch_max_lookahead": 3,
    "prefetch_initial_epoch_dispatches": 16, "prefetch_min_epoch_dispatches": 8,
    "prefetch_max_epoch_dispatches": 32,
    "prefetch_adaptive_epoch_dispatches": 16, "prefetch_stream_priming": True,
    "prefetch_phase_len": 16, "prefetch_phase_boundary_window": 2,
    "prefetch_decode_epoch_switches": 1, "prefetch_decode_final_epoch_dispatches": 32,
    "prefetch_decode_final_lookahead": 3,
    "prefetch_decode_hits": 512, "prefetch_decode_misses": 0, "prefetch_decode_evictions": 61,
    "prefetch_decode_lookups": 512, "prefetch_decode_prefetches": 64,
    "prefetch_decode_prefetch_hits": 64, "prefetch_decode_adaptive_switches": 0,
    "prefetch_decode_issues_d1": 0, "prefetch_decode_issues_d2": 0,
    "prefetch_decode_issues_d3": 0,
    "prefetch_decode_stream_prime_issues": 2,
    "prefetch_decode_phase_boundary_issues": 62,
    "prefetch_phase_boundary_seq_len": 64,
    "prefetch_multi_stream": True, "prefetch_dual_stream": True, "prefetch_phase_aware": True,
    "prefetch_streams": 75,
    "prefetch_decode_stream_primary_issues": 2, "prefetch_decode_stream_phase_issues": 62,
    "prefetch_decode_stream_phase_lane1_issues": 2,
    "prefetch_decode_stream_phase_lane2_issues": 2,
    "prefetch_decode_stream_phase_lane3_issues": 2,
    "prefetch_decode_stream_phase_lane4_issues": 2,
    "prefetch_decode_stream_phase_lane5_issues": 2,
    "prefetch_decode_stream_phase_lane6_issues": 2,
    "prefetch_decode_stream_phase_lane7_issues": 2,
    "prefetch_decode_stream_phase_lane8_issues": 2,
    "prefetch_decode_stream_phase_lane9_issues": 2,
    "prefetch_decode_stream_phase_lane10_issues": 2,
    "prefetch_decode_stream_phase_lane11_issues": 2,
    "prefetch_decode_stream_phase_lane12_issues": 2,
    "prefetch_decode_stream_phase_lane13_issues": 2,
    "prefetch_decode_stream_phase_lane14_issues": 2,
    "prefetch_decode_stream_phase_lane15_issues": 2,
    "prefetch_decode_stream_phase_lane16_issues": 2,
    "prefetch_decode_stream_phase_lane17_issues": 2,
    "prefetch_decode_stream_phase_lane20_issues": 2,
    "prefetch_decode_stream_phase_lane21_issues": 2,
    "prefetch_decode_stream_phase_lane22_issues": 2,
    "prefetch_decode_stream_phase_lane23_issues": 2,
    "prefetch_decode_stream_phase_lane24_issues": 2,
    "prefetch_decode_stream_phase_lane25_issues": 2,
    "prefetch_decode_stream_phase_lane26_issues": 2,
    "prefetch_decode_stream_phase_lane27_issues": 2,
    "prefetch_decode_stream_phase_lane28_issues": 2,
    "prefetch_decode_stream_phase_lane29_issues": 2,
    "prefetch_decode_stream_phase_lane30_issues": 2,
    "prefetch_decode_stream_phase_lane31_issues": 2,
    "prefetch_decode_stream_phase_lane32_issues": 0,
    "prefetch_decode_stream_phase_lane33_issues": 0,
    "prefetch_decode_stream_phase_lane34_issues": 0,
    "prefetch_decode_stream_phase_lane35_issues": 0,
    "prefetch_decode_stream_phase_lane36_issues": 0,
    "prefetch_decode_stream_phase_lane37_issues": 0,
    "prefetch_decode_stream_phase_lane38_issues": 0,
    "prefetch_decode_stream_phase_lane39_issues": 0,
    "prefetch_decode_stream_phase_lane40_issues": 0,
    "prefetch_decode_stream_phase_lane41_issues": 0,
    "prefetch_decode_stream_phase_lane42_issues": 0,
    "prefetch_decode_stream_phase_lane43_issues": 0,
    "prefetch_decode_stream_phase_lane44_issues": 0,
    "prefetch_decode_stream_phase_lane45_issues": 0,
    "prefetch_decode_stream_phase_lane46_issues": 0,
    "prefetch_decode_stream_phase_lane47_issues": 0,
    "prefetch_decode_stream_phase_lane48_issues": 0,
    "prefetch_decode_stream_phase_lane49_issues": 0,
    "prefetch_decode_stream_phase_lane50_issues": 0,
    "prefetch_decode_stream_phase_lane51_issues": 0,
    "prefetch_decode_stream_phase_lane52_issues": 0,
    "prefetch_decode_stream_phase_lane53_issues": 0,
    "prefetch_decode_stream_phase_lane54_issues": 0,
    "prefetch_decode_stream_phase_lane55_issues": 0,
    "prefetch_decode_stream_phase_lane56_issues": 0,
    "prefetch_decode_stream_phase_lane57_issues": 0,
    "prefetch_decode_stream_phase_lane58_issues": 0,
    "prefetch_decode_stream_phase_lane59_issues": 0,
    "prefetch_decode_stream_phase_lane60_issues": 0,
    "prefetch_decode_stream_phase_lane61_issues": 0,
    "prefetch_decode_stream_phase_lane62_issues": 0,
    "prefetch_decode_stream_phase_lane63_issues": 0,
    "prefetch_decode_stream_phase_lane64_issues": 0,
    "prefetch_decode_stream_phase_lane65_issues": 0,
    "prefetch_decode_stream_phase_lane66_issues": 0,
    "prefetch_decode_stream_phase_lane67_issues": 0,
    "prefetch_decode_stream_phase_lane68_issues": 0,
    "prefetch_decode_stream_phase_lane69_issues": 0,
    "prefetch_decode_stream_phase_lane70_issues": 0,
    "prefetch_decode_stream_phase_lane71_issues": 0,
    "prefetch_decode_stream_phase_lane72_issues": 0,
    "prefetch_decode_stream_phase_lane73_issues": 0,
    "prefetch_decode_stream_phase_lane74_issues": 0,
    "prefetch_decode_stream_phase_lane19_issues": 2,
    "prefetch_decode_stream_phase_lane18_issues": 2,
    "parity_dispatches_total": 32,
}
# Frozen deterministic selection of 26 real W1 EXL3 matrices (real on-hand pack bytes, no re-quantization):
# 12 expert-role blobs (2 layers x 2 experts x gate/up/down), 6 dense shared-expert blobs, 4 dense q/o blobs,
# 4 dense k/v blobs (2048x512). Every row is verified against the live W1 pack manifest + blob sha256.
REAL_MATRIX_SELECTION = [
    {
        "name": "model.layers.2.self_attn.q_proj",
        "k": 2048,
        "n": 2048,
        "k2": 8,
        "cb": 2,
        "blob_offset": 592210048,
        "blob_bytes": 2105344,
        "sha256": "83b5a335a288f512ee9a24ac5adce735df1d8b963c18d53d6d55856034a7398a"
    },
    {
        "name": "model.layers.2.self_attn.o_proj",
        "k": 2048,
        "n": 2048,
        "k2": 8,
        "cb": 2,
        "blob_offset": 590104704,
        "blob_bytes": 2105344,
        "sha256": "3d44886add9069f2d82f0b0c4c3ea6ce794bee55e3f93e818597db9a6560300f"
    },
    {
        "name": "model.layers.4.self_attn.q_proj",
        "k": 2048,
        "n": 2048,
        "k2": 8,
        "cb": 2,
        "blob_offset": 775166080,
        "blob_bytes": 2105344,
        "sha256": "a09a9d2eeecea8a3430e64a61e8a4e8d6e3da7eacd7c658f2d6f4b1c465e8325"
    },
    {
        "name": "model.layers.4.self_attn.o_proj",
        "k": 2048,
        "n": 2048,
        "k2": 8,
        "cb": 2,
        "blob_offset": 773060736,
        "blob_bytes": 2105344,
        "sha256": "b75590d11f5cc57909822a20d422f5c6d86a3fdf66916ca734f9efdf65ad7687"
    },
    {
        "name": "model.layers.6.self_attn.q_proj",
        "k": 2048,
        "n": 2048,
        "k2": 8,
        "cb": 2,
        "blob_offset": 836151424,
        "blob_bytes": 2105344,
        "sha256": "d90a4831f92cfa072c0920682b9d343e6d1e5ef36b29d5f24010e059a6dbb64d"
    },
    {
        "name": "model.layers.6.self_attn.o_proj",
        "k": 2048,
        "n": 2048,
        "k2": 8,
        "cb": 2,
        "blob_offset": 834046080,
        "blob_bytes": 2105344,
        "sha256": "0068bd66b24e82e862880a17afd954a9a8e4db8555b06626531b10755901f44f"
    },
    {
        "name": "model.layers.8.self_attn.q_proj",
        "k": 2048,
        "n": 2048,
        "k2": 8,
        "cb": 2,
        "blob_offset": 897136768,
        "blob_bytes": 2105344,
        "sha256": "eacc46705a612753f78362b3e27ef1110018ffa7b5ebd56448058d6a3b1ad13a"
    },
    {
        "name": "model.layers.8.self_attn.o_proj",
        "k": 2048,
        "n": 2048,
        "k2": 8,
        "cb": 2,
        "blob_offset": 895031424,
        "blob_bytes": 2105344,
        "sha256": "017440e0f1e6dbb6d18506cb860a3715af06d92ddb0d2e56ea722ae2be6801ca"
    },
    {
        "name": "model.layers.10.self_attn.q_proj",
        "k": 2048,
        "n": 2048,
        "k2": 8,
        "cb": 2,
        "blob_offset": 287283328,
        "blob_bytes": 2105344,
        "sha256": "a5996ebf012813100ce5c3e644f41181771fdb1b2aff531bf26d4d0ee44c0a6f"
    },
    {
        "name": "model.layers.10.self_attn.o_proj",
        "k": 2048,
        "n": 2048,
        "k2": 8,
        "cb": 2,
        "blob_offset": 285177984,
        "blob_bytes": 2105344,
        "sha256": "1f7ea470cb7e577d65ce2d404cd08cafb988876a5303011d346a2379cc421aaa"
    },
    {
        "name": "model.layers.12.self_attn.q_proj",
        "k": 2048,
        "n": 2048,
        "k2": 8,
        "cb": 2,
        "blob_offset": 348268672,
        "blob_bytes": 2105344,
        "sha256": "e3a4bf0baf3d56cee27cd6f1d8dd35209ee4ba113eb5c4dfdca404043a0cb7f1"
    },
    {
        "name": "model.layers.12.self_attn.o_proj",
        "k": 2048,
        "n": 2048,
        "k2": 8,
        "cb": 2,
        "blob_offset": 346163328,
        "blob_bytes": 2105344,
        "sha256": "8adf86943d40fd5487e4f4050feffe0f0db96de3ddee405965f426d0f51b1410"
    },
    {
        "name": "model.layers.14.self_attn.q_proj",
        "k": 2048,
        "n": 2048,
        "k2": 8,
        "cb": 2,
        "blob_offset": 409254016,
        "blob_bytes": 2105344,
        "sha256": "4ac62c110fe0f2b2ea2f36e374bee49fc561c3ab6dab330999ba8c41e45a2b47"
    },
    {
        "name": "model.layers.14.self_attn.o_proj",
        "k": 2048,
        "n": 2048,
        "k2": 8,
        "cb": 2,
        "blob_offset": 407148672,
        "blob_bytes": 2105344,
        "sha256": "d4197fb8b48c3283ac3ea09893945f14f0a3513953787d6424195bf3c8d7ab7d"
    },
    {
        "name": "model.layers.16.self_attn.q_proj",
        "k": 2048,
        "n": 2048,
        "k2": 8,
        "cb": 2,
        "blob_offset": 470239360,
        "blob_bytes": 2105344,
        "sha256": "ff4194a7a26bddbcef81f922c9c77394cb475f6b8a4db29813d493d3a6b0d46e"
    },
    {
        "name": "model.layers.16.self_attn.o_proj",
        "k": 2048,
        "n": 2048,
        "k2": 8,
        "cb": 2,
        "blob_offset": 468134016,
        "blob_bytes": 2105344,
        "sha256": "d9d41e9f6beb4acde4df222bccfba1c366a8adf873aeb6b878756b5642e8fc19"
    },
    {
        "name": "model.layers.18.self_attn.q_proj",
        "k": 2048,
        "n": 2048,
        "k2": 8,
        "cb": 2,
        "blob_offset": 531224704,
        "blob_bytes": 2105344,
        "sha256": "d771dfe9a0d1a11887ad80826ed25bcca6e4b07aa2f7341c8485a290a2639512"
    },
    {
        "name": "model.layers.18.self_attn.o_proj",
        "k": 2048,
        "n": 2048,
        "k2": 8,
        "cb": 2,
        "blob_offset": 529119360,
        "blob_bytes": 2105344,
        "sha256": "e144801d0758c642774f17106dc83b3fbe2613692b839dcf9d239f7e2bcc9c48"
    },
    {
        "name": "model.layers.20.self_attn.q_proj",
        "k": 2048,
        "n": 2048,
        "k2": 8,
        "cb": 2,
        "blob_offset": 621130880,
        "blob_bytes": 2105344,
        "sha256": "d059ff268ed96d7c6864a091a9ab7dc1a90b7f6157eab2c3a469341250cb49a2"
    },
    {
        "name": "model.layers.20.self_attn.o_proj",
        "k": 2048,
        "n": 2048,
        "k2": 8,
        "cb": 2,
        "blob_offset": 619025536,
        "blob_bytes": 2105344,
        "sha256": "f5de7d5c169800188fca83e712e4beedc5460226986ee43729953b9b9cd99d13"
    },
    {
        "name": "model.layers.22.self_attn.q_proj",
        "k": 2048,
        "n": 2048,
        "k2": 8,
        "cb": 2,
        "blob_offset": 682116224,
        "blob_bytes": 2105344,
        "sha256": "365c6dc36aba63516f0426083c36b82a9480db98737e80040df4ce51b24971fd"
    },
    {
        "name": "model.layers.22.self_attn.o_proj",
        "k": 2048,
        "n": 2048,
        "k2": 8,
        "cb": 2,
        "blob_offset": 680010880,
        "blob_bytes": 2105344,
        "sha256": "daa25fb7e9fac3fcb0396d17f425f596f5133005bb84fe7890d5c05c6a24da09"
    },
    {
        "name": "model.layers.2.self_attn.k_proj",
        "k": 2048,
        "n": 512,
        "k2": 8,
        "cb": 2,
        "blob_offset": 589575296,
        "blob_bytes": 529408,
        "sha256": "a402ff78fff2051b0612ac3225ada8e37ae0e1f07f5c93d77d3af6f0af71ef12"
    },
    {
        "name": "model.layers.2.self_attn.v_proj",
        "k": 2048,
        "n": 512,
        "k2": 8,
        "cb": 2,
        "blob_offset": 594315392,
        "blob_bytes": 529408,
        "sha256": "4db70f2fc6d8e01adc907a9336a7be852471b554f9fba0af6187905ac705095b"
    },
    {
        "name": "model.layers.4.self_attn.k_proj",
        "k": 2048,
        "n": 512,
        "k2": 8,
        "cb": 2,
        "blob_offset": 772531328,
        "blob_bytes": 529408,
        "sha256": "700657f4a7661d190c7201ce674eb93f6a7ad67d3a78c7c3edd9177c8e788f3d"
    },
    {
        "name": "model.layers.4.self_attn.v_proj",
        "k": 2048,
        "n": 512,
        "k2": 8,
        "cb": 2,
        "blob_offset": 777271424,
        "blob_bytes": 529408,
        "sha256": "0214f4d6c8e7c0016087892d1118e66ae5bda1fa3b4a6372819b6735f58b2d3f"
    }
]
REAL_MATRIX_BY_NAME = {m["name"]: m for m in REAL_MATRIX_SELECTION}
EXPERT_ROLE_SOURCES = [m["name"] for m in REAL_MATRIX_SELECTION[0:12]]
DENSE_SHARED_SOURCES = {0: [m["name"] for m in REAL_MATRIX_SELECTION[12:15]],
                        1: [m["name"] for m in REAL_MATRIX_SELECTION[15:18]]}
DENSE_QO_SOURCES = {0: [m["name"] for m in REAL_MATRIX_SELECTION[18:20]],
                    1: [m["name"] for m in REAL_MATRIX_SELECTION[20:22]]}
DENSE_KV_SOURCES = {0: [m["name"] for m in REAL_MATRIX_SELECTION[22:24]],
                    1: [m["name"] for m in REAL_MATRIX_SELECTION[24:26]]}
EXPECTED_SOURCE_SELECTION_SHA256 = hashlib.sha256(
    json.dumps([{k: m[k] for k in ("name", "k", "n", "k2", "cb", "blob_bytes", "sha256")}
                for m in REAL_MATRIX_SELECTION], sort_keys=True, separators=(",", ":")).encode()).hexdigest()
# Filled in after deterministic mock-source build on node3; node3-only dry-run/prevalidation identity.
EXPECTED_MOCK_FIXTURE_SHA256 = "eadb42b9ab989d438829cf0b7acc09798064313339d73fbde5a54cfc5bba9c4b"
EXPECTED_MOCK_FIXTURE_BYTES = 49500324
# Real fixture expected expert blob layout (offsets/sizes fixed by deterministic builder layout; payload bytes are
# the frozen real W1 blob bytes above):
EXPECTED_BLOBS = [
    {"layer": 0, "expert": 0, "blob_offset": 12221888, "blob_bytes": 6316032, "gu_k2": 8, "d_k2": 8},
    {"layer": 0, "expert": 1, "blob_offset": 18537920, "blob_bytes": 6316032, "gu_k2": 8, "d_k2": 8},
    {"layer": 1, "expert": 0, "blob_offset": 36858560, "blob_bytes": 6316032, "gu_k2": 8, "d_k2": 8},
    {"layer": 1, "expert": 1, "blob_offset": 43174592, "blob_bytes": 6316032, "gu_k2": 8, "d_k2": 8},
]
TOTAL_BLOB_BYTES = sum(b["blob_bytes"] for b in EXPECTED_BLOBS)
MAX_BLOB_BYTES = max(b["blob_bytes"] for b in EXPECTED_BLOBS)

RUNTIME_NEGCTLS = [
    "missing_pack", "truncated_pack", "short_staged_blob", "missing_expert", "unknown_layer",
    "uniform_engine_blob_mismatch_refused", "uniform_engine_zero_blob_refused",
    "cache_max_bytes_exceeded_refused", "cache_oversized_slot_refused",
    "cache_unknown_expert_refused", "cache_capacity_zero_refused", "cache_short_blob_refused",
    "prefetch_unknown_expert_refused", "prefetch_oversized_blob_refused",
    "prefetch_capacity_zero_refused",
]
PLANTED_NEGCTLS = [
    "STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_ALLOW_SHORT_STAGED_BLOB",
    "STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_SKIP_CROSS_ARM_PARITY",
    "STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_SKIP_REPEAT_BITWISE",
    "STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_SKIP_UNIFORM_GUARDS",
    "STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_SKIP_DEQUANT_ONCE",
    "STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_DECODE_CACHE_PREFETCH_R87_ALLOW_CACHE_OVERFLOW",
    "STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_DECODE_CACHE_PREFETCH_R87_SKIP_PREFETCH_HIT_ACCOUNTING",
    "STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_DECODE_CACHE_PREFETCH_R87_SKIP_ADAPTIVE_LOOKAHEAD",
    "STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_DECODE_CACHE_PREFETCH_R87_SKIP_ADAPTIVE_EPOCH_TUNING",
    "STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_DECODE_CACHE_PREFETCH_R87_SKIP_PHASE_AWARENESS",
    "STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_DECODE_CACHE_PREFETCH_R87_SKIP_DUAL_STREAM",
    "STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_DECODE_CACHE_PREFETCH_R87_SKIP_MULTI_STREAM",
]
EXPECTED_BINARIES = ["exl3_expert_offload_decode_cache_prefetch_r87_probe"] + [f"neg_{m}" for m in PLANTED_NEGCTLS]
BASELINE_FILES = [
    # new card 021761 files
    "tools/exl3_expert_offload_decode_cache_prefetch_r87.py",
    "tools/exl3_expert_offload_decode_cache_prefetch_r87_probe.cu",
    "tools/exl3_expert_offload_decode_cache_prefetch_r87_phase.py",
    "tools/exl3_expert_offload_decode_cache_prefetch_r87_prereg.py",
    "tools/exl3_expert_offload_decode_cache_prefetch_r87_prevalidate.py",
    "tools/test_exl3_expert_offload_decode_cache_prefetch_r87.py",
    # prior R59 card files (read-only; R59 sex-viginti-lane multi-stream phase-aware tuned prefetch arm + frozen R59 PREREG)
    "tools/exl3_expert_offload_decode_cache_prefetch_r59.py",
    "tools/exl3_expert_offload_decode_cache_prefetch_r59_probe.cu",
    "tools/exl3_expert_offload_decode_cache_prefetch_r59_phase.py",
    "tools/exl3_expert_offload_decode_cache_prefetch_r59_prereg.py",
    "tools/exl3_expert_offload_decode_cache_prefetch_r59_prevalidate.py",
    "tools/test_exl3_expert_offload_decode_cache_prefetch_r59.py",
    "docs/EXL3_EXPERT_OFFLOAD_DECODE_CACHE_PREFETCH_R59_PREREG.md",
    # prior R31 card files (read-only; R31 octodeca-lane multi-stream phase-aware tuned prefetch arm + frozen R31 PREREG)
    "tools/exl3_expert_offload_decode_cache_prefetch_r31.py",
    "tools/exl3_expert_offload_decode_cache_prefetch_r31_probe.cu",
    "tools/exl3_expert_offload_decode_cache_prefetch_r31_phase.py",
    "tools/exl3_expert_offload_decode_cache_prefetch_r31_prereg.py",
    "tools/exl3_expert_offload_decode_cache_prefetch_r31_prevalidate.py",
    "tools/test_exl3_expert_offload_decode_cache_prefetch_r31.py",
    "docs/EXL3_EXPERT_OFFLOAD_DECODE_CACHE_PREFETCH_R31_PREREG.md",
    # prior R30 card files (read-only; R30 heptadeca-lane multi-stream phase-aware tuned prefetch arm + frozen R30 PREREG)
    "tools/exl3_expert_offload_decode_cache_prefetch_r30.py",
    "tools/exl3_expert_offload_decode_cache_prefetch_r30_probe.cu",
    "tools/exl3_expert_offload_decode_cache_prefetch_r30_phase.py",
    "tools/exl3_expert_offload_decode_cache_prefetch_r30_prereg.py",
    "tools/exl3_expert_offload_decode_cache_prefetch_r30_prevalidate.py",
    "tools/test_exl3_expert_offload_decode_cache_prefetch_r30.py",
    "docs/EXL3_EXPERT_OFFLOAD_DECODE_CACHE_PREFETCH_R30_PREREG.md",
    # prior R28 card files (read-only; R28 pentadeca-lane multi-stream phase-aware tuned prefetch arm + frozen R28 PREREG)
    "tools/exl3_expert_offload_decode_cache_prefetch_r28.py",
    "tools/exl3_expert_offload_decode_cache_prefetch_r28_probe.cu",
    "tools/exl3_expert_offload_decode_cache_prefetch_r28_phase.py",
    "tools/exl3_expert_offload_decode_cache_prefetch_r28_prereg.py",
    "tools/exl3_expert_offload_decode_cache_prefetch_r28_prevalidate.py",
    "tools/test_exl3_expert_offload_decode_cache_prefetch_r28.py",
    "docs/EXL3_EXPERT_OFFLOAD_DECODE_CACHE_PREFETCH_R28_PREREG.md",
    # prior R27 card files (read-only; R27 tetradeca-lane multi-stream phase-aware tuned prefetch arm + frozen R27 PREREG)
    "tools/exl3_expert_offload_decode_cache_prefetch_r27.py",
    "tools/exl3_expert_offload_decode_cache_prefetch_r27_probe.cu",
    "tools/exl3_expert_offload_decode_cache_prefetch_r27_phase.py",
    "tools/exl3_expert_offload_decode_cache_prefetch_r27_prereg.py",
    "tools/exl3_expert_offload_decode_cache_prefetch_r27_prevalidate.py",
    "tools/test_exl3_expert_offload_decode_cache_prefetch_r27.py",
    "docs/EXL3_EXPERT_OFFLOAD_DECODE_CACHE_PREFETCH_R27_PREREG.md",
    # prior R26 card files (read-only; R26 trideca-lane multi-stream phase-aware tuned prefetch arm + frozen R26 PREREG)
    "tools/exl3_expert_offload_decode_cache_prefetch_r26.py",
    "tools/exl3_expert_offload_decode_cache_prefetch_r26_probe.cu",
    "tools/exl3_expert_offload_decode_cache_prefetch_r26_phase.py",
    "tools/exl3_expert_offload_decode_cache_prefetch_r26_prereg.py",
    "tools/exl3_expert_offload_decode_cache_prefetch_r26_prevalidate.py",
    "tools/test_exl3_expert_offload_decode_cache_prefetch_r26.py",
    "docs/EXL3_EXPERT_OFFLOAD_DECODE_CACHE_PREFETCH_R26_PREREG.md",
    # prior R25 card files (read-only; R25 dodeca-lane multi-stream phase-aware tuned prefetch arm + frozen R25 PREREG)
    "tools/exl3_expert_offload_decode_cache_prefetch_r25.py",
    "tools/exl3_expert_offload_decode_cache_prefetch_r25_probe.cu",
    "tools/exl3_expert_offload_decode_cache_prefetch_r25_phase.py",
    "tools/exl3_expert_offload_decode_cache_prefetch_r25_prereg.py",
    "tools/exl3_expert_offload_decode_cache_prefetch_r25_prevalidate.py",
    "tools/test_exl3_expert_offload_decode_cache_prefetch_r25.py",
    "docs/EXL3_EXPERT_OFFLOAD_DECODE_CACHE_PREFETCH_R25_PREREG.md",
    # prior R24 card files (read-only; R24 deca-lane multi-stream phase-aware tuned prefetch arm + frozen R24 PREREG)
    "tools/exl3_expert_offload_decode_cache_prefetch_r24.py",
    "tools/exl3_expert_offload_decode_cache_prefetch_r24_probe.cu",
    "tools/exl3_expert_offload_decode_cache_prefetch_r24_phase.py",
    "tools/exl3_expert_offload_decode_cache_prefetch_r24_prereg.py",
    "tools/exl3_expert_offload_decode_cache_prefetch_r24_prevalidate.py",
    "tools/test_exl3_expert_offload_decode_cache_prefetch_r24.py",
    "docs/EXL3_EXPERT_OFFLOAD_DECODE_CACHE_PREFETCH_R24_PREREG.md",
    # prior R23 card files (read-only; R23 nona-lane multi-stream phase-aware tuned prefetch arm + frozen R23 PREREG)
    "tools/exl3_expert_offload_decode_cache_prefetch_r23.py",
    "tools/exl3_expert_offload_decode_cache_prefetch_r23_probe.cu",
    "tools/exl3_expert_offload_decode_cache_prefetch_r23_phase.py",
    "tools/exl3_expert_offload_decode_cache_prefetch_r23_prereg.py",
    "tools/exl3_expert_offload_decode_cache_prefetch_r23_prevalidate.py",
    "tools/test_exl3_expert_offload_decode_cache_prefetch_r23.py",
    "docs/EXL3_EXPERT_OFFLOAD_DECODE_CACHE_PREFETCH_R23_PREREG.md",
    # prior R21 card files (read-only; R21 hepta-lane multi-stream phase-aware tuned prefetch arm + frozen R21 PREREG)
    "tools/exl3_expert_offload_decode_cache_prefetch_r21.py",
    "tools/exl3_expert_offload_decode_cache_prefetch_r21_probe.cu",
    "tools/exl3_expert_offload_decode_cache_prefetch_r21_phase.py",
    "tools/exl3_expert_offload_decode_cache_prefetch_r21_prereg.py",
    "tools/exl3_expert_offload_decode_cache_prefetch_r21_prevalidate.py",
    "tools/test_exl3_expert_offload_decode_cache_prefetch_r21.py",
    "docs/EXL3_EXPERT_OFFLOAD_DECODE_CACHE_PREFETCH_R21_PREREG.md",
    # prior R16 card files (read-only; R16 dual-stream phase-aware tuned prefetch arm + frozen R16 PREREG)
    "tools/exl3_expert_offload_decode_cache_prefetch_r16.py",
    "tools/exl3_expert_offload_decode_cache_prefetch_r16_probe.cu",
    "tools/exl3_expert_offload_decode_cache_prefetch_r16_phase.py",
    "tools/exl3_expert_offload_decode_cache_prefetch_r16_prereg.py",
    "tools/exl3_expert_offload_decode_cache_prefetch_r16_prevalidate.py",
    "tools/test_exl3_expert_offload_decode_cache_prefetch_r16.py",
    "docs/EXL3_EXPERT_OFFLOAD_DECODE_CACHE_PREFETCH_R16_PREREG.md",
    # prior R14 card files (read-only; R14 phase-boundary hybrid prefetch arm + frozen R14 PREREG)
    "tools/exl3_expert_offload_decode_cache_prefetch_r14.py",
    "tools/exl3_expert_offload_decode_cache_prefetch_r14_probe.cu",
    "tools/exl3_expert_offload_decode_cache_prefetch_r14_phase.py",
    "tools/exl3_expert_offload_decode_cache_prefetch_r14_prereg.py",
    "tools/exl3_expert_offload_decode_cache_prefetch_r14_prevalidate.py",
    "tools/test_exl3_expert_offload_decode_cache_prefetch_r14.py",
    "docs/EXL3_EXPERT_OFFLOAD_DECODE_CACHE_PREFETCH_R14_PREREG.md",
    # prior R12 card files (read-only; R12 adaptive epoch deeper-window stream-priming arm + frozen R12 PREREG)
    "tools/exl3_expert_offload_decode_cache_prefetch_r12.py",
    "tools/exl3_expert_offload_decode_cache_prefetch_r12_probe.cu",
    "tools/exl3_expert_offload_decode_cache_prefetch_r12_phase.py",
    "tools/exl3_expert_offload_decode_cache_prefetch_r12_prereg.py",
    "tools/exl3_expert_offload_decode_cache_prefetch_r12_prevalidate.py",
    "tools/test_exl3_expert_offload_decode_cache_prefetch_r12.py",
    "docs/EXL3_EXPERT_OFFLOAD_DECODE_CACHE_PREFETCH_R12_PREREG.md",
    # prior R8 card files (read-only; R8 lookahead-2 prefetch window arm + frozen R8 PREREG)
    "tools/exl3_expert_offload_decode_cache_prefetch_r8.py",
    "tools/exl3_expert_offload_decode_cache_prefetch_r8_probe.cu",
    "tools/exl3_expert_offload_decode_cache_prefetch_r8_phase.py",
    "tools/exl3_expert_offload_decode_cache_prefetch_r8_prereg.py",
    "tools/exl3_expert_offload_decode_cache_prefetch_r8_prevalidate.py",
    "tools/test_exl3_expert_offload_decode_cache_prefetch_r8.py",
    "docs/EXL3_EXPERT_OFFLOAD_DECODE_CACHE_PREFETCH_R8_PREREG.md",
    # prior card references (read-only; R7 hit-path/lookahead-1 arm + R6 policy arm + forged upstream port/bench)
    "tools/exl3_expert_offload_decode_cache_hitpath_r7.py",
    "tools/exl3_expert_offload_decode_cache_hitpath_r7_probe.cu",
    "tools/exl3_expert_offload_decode_cache_hitpath_r7_phase.py",
    "tools/exl3_expert_offload_decode_cache_hitpath_r7_prereg.py",
    "tools/exl3_expert_offload_decode_cache_hitpath_r7_prevalidate.py",
    "tools/test_exl3_expert_offload_decode_cache_hitpath_r7.py",
    "docs/EXL3_EXPERT_OFFLOAD_DECODE_CACHE_HITPATH_R7_PREREG.md",
    "tools/exl3_expert_offload_decode_cache_policy_r6.py",
    "tools/exl3_expert_offload_decode_cache_policy_r6_probe.cu",
    "tools/exl3_expert_offload_decode_cache_policy_r6_phase.py",
    "tools/exl3_expert_offload_decode_cache_policy_r6_prereg.py",
    "tools/exl3_expert_offload_decode_cache_policy_r6_prevalidate.py",
    "tools/test_exl3_expert_offload_decode_cache_policy_r6.py",
    "docs/EXL3_EXPERT_OFFLOAD_DECODE_CACHE_POLICY_R6_PREREG.md",
    "tools/exl3_expert_offload_port.py",
    "tools/exl3_expert_offload_port_probe.cu",
    "tools/exl3_expert_offload_port_phase.py",
    "tools/exl3_expert_offload_port_prereg.py",
    "tools/exl3_expert_offload_port_prevalidate.py",
    "tools/test_exl3_expert_offload_port.py",
    "docs/EXL3_EXPERT_OFFLOAD_PORT_PREREG.md",
    "tools/exl3_expert_offload_bench.py",
    "docs/EXL3_EXPERT_OFFLOAD_BENCH_PREREG.md",
    # consumed a2b5a8 canonical attach/guard/wiring sources (read-only)
    "include/strata/prefill/exl3_qfn_model_attach.hpp",
    "src/prefill/exl3_qfn_model_attach.cpp",
    "include/strata/prefill/exl3_prefill_wiring.hpp",
    "src/prefill/exl3_prefill_wiring.cpp",
    "include/strata/prefill/exl3_prompt.hpp",
    "src/prefill/exl3_prompt.cpp",
    "include/strata/prefill/exl3_integration.hpp",
    "src/prefill/exl3_integration.cpp",
    "src/kernels/exl3_dequant_f16.cu",
    "src/kernels/exl3_wave32.cu",
    "tools/exl3_qfn_model_attach.py",
    "tools/exl3_qfn_validate.py",
    "docs/EXL3_QFN_MODEL_ATTACH_PREREG.md",
]
THRESHOLDS = {
    "dequant_max_rel": DEQUANT_REL_TOL, "gemm_max_rel": GEMM_REL_TOL,
    "cross_arm_max_rel": CROSS_ARM_REL_TOL, "dequant_once": True,
    "repeat_bitwise": True, "cross_arm_bitwise": True,
    "gpu_floor_pct": GPU_FLOOR_PCT, "gpu_active_ratio_min": GPU_ACTIVE_RATIO_MIN,
    "psi_mem_avg10_max": PSI_ABORT, "mem_available_min_gib": MEM_ABORT_GIB,
    "switches_registered": 852, "switches_ceiling": 852,
    "cache_max_slots": 3, "cache_slot_bytes": 6316032, "cache_max_bytes": 3 * 6316032,
    "cache_decode_misses": 64, "cache_decode_hits": 448, "cache_decode_evictions": 61,
    "cache_decode_lookups": 512,
    "cache_decode_h2d_bytes": 64 * 6316032,
    "cache_load_h2d_bytes": 0,
    "cache_eviction_boundary_capacity": 3, "cache_exact_boundary_capacity": 4,
    "cache_eviction_hits": 4, "cache_eviction_misses": 5, "cache_eviction_evictions": 2,
    "cache_eviction_h2d_bytes": TOTAL_BLOB_BYTES + 6316032,
    "cache_exact_hits": 4, "cache_exact_misses": 4, "cache_exact_evictions": 0,
    "cache_exact_h2d_bytes": TOTAL_BLOB_BYTES,
    "cache_decode_not_slower_than_staged": True,
    "prefetch_decode_not_slower_than_staged": True,
    "prefetch_max_slots": 3, "prefetch_slot_bytes": 6316032, "prefetch_max_bytes": 3 * 6316032,
    "prefetch_initial_lookahead": 3, "prefetch_min_lookahead": 2, "prefetch_max_lookahead": 3,
    "prefetch_initial_epoch_dispatches": 16, "prefetch_min_epoch_dispatches": 8,
    "prefetch_max_epoch_dispatches": 32,
    "prefetch_adaptive_epoch_dispatches": 16, "prefetch_stream_priming": True,
    "prefetch_phase_len": 16, "prefetch_phase_boundary_window": 2,
    "prefetch_decode_hits": 512, "prefetch_decode_misses": 0, "prefetch_decode_evictions": 61,
    "prefetch_decode_lookups": 512, "prefetch_decode_prefetches": 64,
    "prefetch_decode_prefetch_hits": 64,
    "prefetch_decode_adaptive_switches": 0, "prefetch_decode_epoch_switches": 1,
    "prefetch_decode_final_epoch_dispatches": 32, "prefetch_decode_final_lookahead": 3,
    "prefetch_decode_issues_d1": 0,
    "prefetch_decode_issues_d2": 0, "prefetch_decode_issues_d3": 0,
    "prefetch_decode_stream_prime_issues": 2,
    "prefetch_decode_phase_boundary_issues": 62,
    "prefetch_decode_h2d_bytes": 64 * 6316032,
    "prefetch_parity_hits": 8, "prefetch_parity_misses": 0, "prefetch_parity_evictions": 0,
    "prefetch_parity_prefetches": 4, "prefetch_parity_prefetch_hits": 4,
    "prefetch_parity_h2d_bytes": TOTAL_BLOB_BYTES,
    "prefetch_eviction_boundary_capacity": 3,
    "prefetch_eviction_hits": 6, "prefetch_eviction_misses": 3,
    "prefetch_eviction_evictions": 4, "prefetch_eviction_prefetches": 4,
    "prefetch_eviction_prefetch_hits": 3,
    "prefetch_eviction_h2d_bytes": 7 * 6316032,
    "prefetch_exact_boundary_capacity": 4,
    "prefetch_exact_hits": 8, "prefetch_exact_misses": 0,
    "prefetch_exact_evictions": 0, "prefetch_exact_prefetches": 4,
    "prefetch_exact_prefetch_hits": 4,
    "prefetch_exact_h2d_bytes": TOTAL_BLOB_BYTES,
    "prefetch_phase_boundary_capacity": 3,
    "prefetch_phase_boundary_seq_len": 64,
    "prefetch_phase_boundary_hits": 64, "prefetch_phase_boundary_misses": 0,
    "prefetch_phase_boundary_evictions": 5, "prefetch_phase_boundary_prefetches": 8,
    "prefetch_phase_boundary_prefetch_hits": 8,
    "prefetch_phase_boundary_h2d_bytes": 8 * 6316032,
    "prefetch_phase_boundary_used_bytes_max": 3 * 6316032,
    "prefetch_phase_boundary_switches": 0,
    "prefetch_phase_boundary_epoch_switches": 1,
    "prefetch_phase_boundary_final_epoch_dispatches": 32,
    "prefetch_phase_boundary_final_lookahead": 3,
    "prefetch_phase_boundary_issues": 6,
    "prefetch_phase_boundary_prime_issues": 2,
    "prefetch_multi_stream": True, "prefetch_dual_stream": True, "prefetch_phase_aware": True,
    "prefetch_streams": 75,
    "prefetch_decode_stream_primary_issues": 2, "prefetch_decode_stream_phase_issues": 62,
    "prefetch_decode_stream_phase_lane1_issues": 2,
    "prefetch_decode_stream_phase_lane2_issues": 2,
    "prefetch_decode_stream_phase_lane3_issues": 2,
    "prefetch_decode_stream_phase_lane4_issues": 2,
    "prefetch_decode_stream_phase_lane5_issues": 2,
    "prefetch_decode_stream_phase_lane6_issues": 2,
    "prefetch_decode_stream_phase_lane7_issues": 2,
    "prefetch_decode_stream_phase_lane8_issues": 2,
    "prefetch_decode_stream_phase_lane9_issues": 2,
    "prefetch_decode_stream_phase_lane10_issues": 2,
    "prefetch_decode_stream_phase_lane11_issues": 2,
    "prefetch_decode_stream_phase_lane12_issues": 2,
    "prefetch_decode_stream_phase_lane13_issues": 2,
    "prefetch_decode_stream_phase_lane14_issues": 2,
    "prefetch_decode_stream_phase_lane15_issues": 2,
    "prefetch_decode_stream_phase_lane16_issues": 2,
    "prefetch_decode_stream_phase_lane17_issues": 2,
    "prefetch_decode_stream_phase_lane20_issues": 2,
    "prefetch_decode_stream_phase_lane21_issues": 2,
    "prefetch_decode_stream_phase_lane22_issues": 2,
    "prefetch_decode_stream_phase_lane23_issues": 2,
    "prefetch_decode_stream_phase_lane24_issues": 2,
    "prefetch_decode_stream_phase_lane25_issues": 2,
    "prefetch_decode_stream_phase_lane26_issues": 2,
    "prefetch_decode_stream_phase_lane27_issues": 2,
    "prefetch_decode_stream_phase_lane28_issues": 2,
    "prefetch_decode_stream_phase_lane29_issues": 2,
    "prefetch_decode_stream_phase_lane30_issues": 2,
    "prefetch_decode_stream_phase_lane31_issues": 2,
    "prefetch_decode_stream_phase_lane32_issues": 0,
    "prefetch_decode_stream_phase_lane33_issues": 0,
    "prefetch_decode_stream_phase_lane34_issues": 0,
    "prefetch_decode_stream_phase_lane35_issues": 0,
    "prefetch_decode_stream_phase_lane36_issues": 0,
    "prefetch_decode_stream_phase_lane37_issues": 0,
    "prefetch_decode_stream_phase_lane38_issues": 0,
    "prefetch_decode_stream_phase_lane39_issues": 0,
    "prefetch_decode_stream_phase_lane40_issues": 0,
    "prefetch_decode_stream_phase_lane41_issues": 0,
    "prefetch_decode_stream_phase_lane42_issues": 0,
    "prefetch_decode_stream_phase_lane43_issues": 0,
    "prefetch_decode_stream_phase_lane44_issues": 0,
    "prefetch_decode_stream_phase_lane45_issues": 0,
    "prefetch_decode_stream_phase_lane46_issues": 0,
    "prefetch_decode_stream_phase_lane47_issues": 0,
    "prefetch_decode_stream_phase_lane48_issues": 0,
    "prefetch_decode_stream_phase_lane49_issues": 0,
    "prefetch_decode_stream_phase_lane50_issues": 0,
    "prefetch_decode_stream_phase_lane51_issues": 0,
    "prefetch_decode_stream_phase_lane52_issues": 0,
    "prefetch_decode_stream_phase_lane53_issues": 0,
    "prefetch_decode_stream_phase_lane54_issues": 0,
    "prefetch_decode_stream_phase_lane55_issues": 0,
    "prefetch_decode_stream_phase_lane56_issues": 0,
    "prefetch_decode_stream_phase_lane57_issues": 0,
    "prefetch_decode_stream_phase_lane58_issues": 0,
    "prefetch_decode_stream_phase_lane59_issues": 0,
    "prefetch_decode_stream_phase_lane60_issues": 0,
    "prefetch_decode_stream_phase_lane61_issues": 0,
    "prefetch_decode_stream_phase_lane62_issues": 0,
    "prefetch_decode_stream_phase_lane63_issues": 0,
    "prefetch_decode_stream_phase_lane64_issues": 0,
    "prefetch_decode_stream_phase_lane65_issues": 0,
    "prefetch_decode_stream_phase_lane66_issues": 0,
    "prefetch_decode_stream_phase_lane67_issues": 0,
    "prefetch_decode_stream_phase_lane68_issues": 0,
    "prefetch_decode_stream_phase_lane69_issues": 0,
    "prefetch_decode_stream_phase_lane70_issues": 0,
    "prefetch_decode_stream_phase_lane71_issues": 0,
    "prefetch_decode_stream_phase_lane72_issues": 0,
    "prefetch_decode_stream_phase_lane73_issues": 0,
    "prefetch_decode_stream_phase_lane74_issues": 0,
    "prefetch_decode_stream_phase_lane19_issues": 2,
    "prefetch_decode_stream_phase_lane18_issues": 2,
    "prefetch_phase_boundary_stream_primary_issues": 2,
    "prefetch_phase_boundary_stream_phase_issues": 6,
    "prefetch_phase_boundary_stream_phase_lane1_issues": 2,
    "prefetch_phase_boundary_stream_phase_lane2_issues": 2,
    "prefetch_phase_boundary_stream_phase_lane3_issues": 2,
    "prefetch_phase_boundary_stream_phase_lane4_issues": 0,
    "prefetch_phase_boundary_stream_phase_lane5_issues": 0,
    "prefetch_phase_boundary_stream_phase_lane6_issues": 0,
    "prefetch_phase_boundary_stream_phase_lane7_issues": 0,
    "prefetch_phase_boundary_stream_phase_lane8_issues": 0,
    "prefetch_phase_boundary_stream_phase_lane9_issues": 0,
    "prefetch_phase_boundary_stream_phase_lane10_issues": 0,
    "prefetch_phase_boundary_stream_phase_lane11_issues": 0,
    "prefetch_phase_boundary_stream_phase_lane12_issues": 0,
    "prefetch_phase_boundary_stream_phase_lane13_issues": 0,
    "prefetch_phase_boundary_stream_phase_lane14_issues": 0,
    "prefetch_phase_boundary_stream_phase_lane15_issues": 0,
    "prefetch_phase_boundary_stream_phase_lane16_issues": 0,
    "prefetch_phase_boundary_stream_phase_lane17_issues": 0,
    "prefetch_phase_boundary_stream_phase_lane20_issues": 0,
    "prefetch_phase_boundary_stream_phase_lane21_issues": 0,
    "prefetch_phase_boundary_stream_phase_lane22_issues": 0,
    "prefetch_phase_boundary_stream_phase_lane23_issues": 0,
    "prefetch_phase_boundary_stream_phase_lane24_issues": 0,
    "prefetch_phase_boundary_stream_phase_lane25_issues": 0,
    "prefetch_phase_boundary_stream_phase_lane26_issues": 0,
    "prefetch_phase_boundary_stream_phase_lane27_issues": 0,
    "prefetch_phase_boundary_stream_phase_lane28_issues": 0,
    "prefetch_phase_boundary_stream_phase_lane29_issues": 0,
    "prefetch_phase_boundary_stream_phase_lane30_issues": 0,
    "prefetch_phase_boundary_stream_phase_lane31_issues": 0,
    "prefetch_phase_boundary_stream_phase_lane32_issues": 0,
    "prefetch_phase_boundary_stream_phase_lane33_issues": 0,
    "prefetch_phase_boundary_stream_phase_lane34_issues": 0,
    "prefetch_phase_boundary_stream_phase_lane35_issues": 0,
    "prefetch_phase_boundary_stream_phase_lane36_issues": 0,
    "prefetch_phase_boundary_stream_phase_lane37_issues": 0,
    "prefetch_phase_boundary_stream_phase_lane38_issues": 0,
    "prefetch_phase_boundary_stream_phase_lane39_issues": 0,
    "prefetch_phase_boundary_stream_phase_lane40_issues": 0,
    "prefetch_phase_boundary_stream_phase_lane41_issues": 0,
    "prefetch_phase_boundary_stream_phase_lane42_issues": 0,
    "prefetch_phase_boundary_stream_phase_lane43_issues": 0,
    "prefetch_phase_boundary_stream_phase_lane44_issues": 0,
    "prefetch_phase_boundary_stream_phase_lane45_issues": 0,
    "prefetch_phase_boundary_stream_phase_lane46_issues": 0,
    "prefetch_phase_boundary_stream_phase_lane47_issues": 0,
    "prefetch_phase_boundary_stream_phase_lane48_issues": 0,
    "prefetch_phase_boundary_stream_phase_lane49_issues": 0,
    "prefetch_phase_boundary_stream_phase_lane50_issues": 0,
    "prefetch_phase_boundary_stream_phase_lane51_issues": 0,
    "prefetch_phase_boundary_stream_phase_lane52_issues": 0,
    "prefetch_phase_boundary_stream_phase_lane53_issues": 0,
    "prefetch_phase_boundary_stream_phase_lane54_issues": 0,
    "prefetch_phase_boundary_stream_phase_lane55_issues": 0,
    "prefetch_phase_boundary_stream_phase_lane56_issues": 0,
    "prefetch_phase_boundary_stream_phase_lane57_issues": 0,
    "prefetch_phase_boundary_stream_phase_lane58_issues": 0,
    "prefetch_phase_boundary_stream_phase_lane59_issues": 0,
    "prefetch_phase_boundary_stream_phase_lane60_issues": 0,
    "prefetch_phase_boundary_stream_phase_lane61_issues": 0,
    "prefetch_phase_boundary_stream_phase_lane62_issues": 0,
    "prefetch_phase_boundary_stream_phase_lane63_issues": 0,
    "prefetch_phase_boundary_stream_phase_lane64_issues": 0,
    "prefetch_phase_boundary_stream_phase_lane65_issues": 0,
    "prefetch_phase_boundary_stream_phase_lane66_issues": 0,
    "prefetch_phase_boundary_stream_phase_lane67_issues": 0,
    "prefetch_phase_boundary_stream_phase_lane68_issues": 0,
    "prefetch_phase_boundary_stream_phase_lane69_issues": 0,
    "prefetch_phase_boundary_stream_phase_lane70_issues": 0,
    "prefetch_phase_boundary_stream_phase_lane71_issues": 0,
    "prefetch_phase_boundary_stream_phase_lane72_issues": 0,
    "prefetch_phase_boundary_stream_phase_lane73_issues": 0,
    "prefetch_phase_boundary_stream_phase_lane74_issues": 0,
    "prefetch_phase_boundary_stream_phase_lane19_issues": 0,
    "prefetch_phase_boundary_stream_phase_lane18_issues": 0,
}


def now_z() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _hex64(v) -> bool:
    return isinstance(v, str) and len(v) == 64 and all(c in "0123456789abcdef" for c in v)


def _num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def _int_pos(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and v > 0


def parse_prereg_frozen_hashes(path: pathlib.Path) -> dict:
    if not path.is_file():
        return {}
    out = {}
    for line in path.read_text().splitlines():
        m = re.match(r"^\|\s*`([^`]+)`\s*\|\s*`([0-9a-f]{64})`\s*\|", line)
        if m:
            out[m.group(1)] = m.group(2)
    return out


def validate_baseline_hashes(prereg_map: dict, actual: dict):
    errs = []
    for rel in BASELINE_FILES:
        want = prereg_map.get(rel)
        got = actual.get(rel)
        if want is None:
            errs.append(f"PREREG missing frozen row for {rel}")
        elif got is None:
            errs.append(f"missing file {rel}")
        elif want != got:
            errs.append(f"sha mismatch {rel}: prereg={want} actual={got}")
    return (not errs), errs


def expected_h2d_bytes(blob_list):
    by = {(int(b["layer"]), int(b["expert"])): int(b["blob_bytes"]) for b in blob_list}
    sum_all = sum(by.values())
    per_repeat = 0
    for step in range(FIXED_CONFIG["decode_steps"]):
        for layer in range(FIXED_CONFIG["layers"]):
            expert = ((step // FIXED_CONFIG["decode_route_block"]) + layer) % FIXED_CONFIG["experts_per_layer"]
            per_repeat += by[(layer, expert)]
    decode_staged = per_repeat * FIXED_CONFIG["decode_repeats"]
    cache_miss_h2d = FIXED_CONFIG["cache_decode_misses"] * max(by.values())
    prefetch_h2d = (FIXED_CONFIG["prefetch_decode_misses"] +
                    FIXED_CONFIG["prefetch_decode_prefetches"]) * max(by.values())
    return {
        "resident": {"load": sum_all, "decode": 0, "total": sum_all},
        "staged": {"load": 0, "decode": decode_staged, "total": decode_staged},
        "cached": {"load": 0, "decode": cache_miss_h2d, "total": cache_miss_h2d},
        "prefetch": {"load": 0, "decode": prefetch_h2d, "total": prefetch_h2d},
        "_per_repeat_decode": per_repeat,
    }


# ------------------------------------------------------------------------------------------------
def _det_fp16(n: int, salt: int) -> bytes:
    """Deterministic FP16 bit pattern (finite, non-NaN/Inf) bytes for synthetic non-EXL3 tensors."""
    import numpy as np
    # small finite constants from a deterministic sequence; exponent <= 14 (no NaN/Inf)
    bits = ((np.arange(n, dtype=np.uint64) * 37 + np.uint64(salt * 101 + 11)) % np.uint64(0x0400)) \
        | np.uint64(0x3C00)
    return bits.astype("<u2").tobytes()


def _split_real_blob(blob: bytes, k: int, n: int, name: str) -> dict:
    import hashlib
    suh_len, svh_len = 2 * k, 2 * n
    if len(blob) <= suh_len + svh_len:
        raise X.PackError(f"{name}: real blob too short for suh/svh")
    return {"suh": blob[:suh_len], "svh": blob[suh_len:suh_len + svh_len],
            "trellis": blob[suh_len + svh_len:], "sha256": hashlib.sha256(blob).hexdigest()}


def _add_real_matrix(builder, source_pack: pathlib.Path, name: str, pack_name: str, verify_sha: bool = True) -> dict:
    """Copy one real on-hand W1 EXL3 matrix blob byte-for-byte into the QFN fixture (no re-quantization)."""
    m = REAL_MATRIX_BY_NAME[pack_name]
    src = X.PackFile(source_pack, validate=True)
    if pack_name not in src.matrices:
        raise X.PackError(f"source pack missing real matrix {pack_name}")
    sm = src.matrices[pack_name]
    for key in ("k", "n", "k2", "cb", "blob_bytes"):
        if sm[key] != m[key]:
            raise X.PackError(f"source matrix {pack_name}: {key}={sm[key]} != frozen {m[key]}")
    blob = src.read_matrix_blob(pack_name)
    import hashlib
    got_sha = hashlib.sha256(blob).hexdigest()
    if verify_sha and got_sha != m["sha256"]:
        raise X.PackError(f"source matrix {pack_name}: sha256 {got_sha} != frozen {m['sha256']}")
    parts = _split_real_blob(blob, m["k"], m["n"], pack_name)
    builder.add_matrix_blob(name, m["k"], m["n"], m["k2"], m["cb"], parts["suh"], parts["svh"],
                            [("bytes", parts["trellis"])])
    return {"pack_name": pack_name, "k": m["k"], "n": m["n"], "k2": m["k2"], "cb": m["cb"],
            "blob_bytes": m["blob_bytes"], "sha256": m["sha256"]}


def make_mock_source_pack(path) -> dict:
    """Node3-only deterministic W1-shaped mock source pack (26 matrices, same names/geometry/k2/cb as the
    frozen real W1 selection).  Used ONLY for dry-run/prevalidation on node3 where the real W1 pack is absent;
    never admitted for a gate (gate requires source_mode=real + frozen W1 pack sha256 + real blob sha256s)."""
    path = pathlib.Path(path)
    b = X.PackBuilder()
    b.model_config = {"model_type": "lmf3_mock_source", "hidden_size": 2048}
    for i, m in enumerate(REAL_MATRIX_SELECTION):
        total = X.matrix_blob_bytes(m["k"], m["n"], m["k2"])
        suh = _det_fp16(m["k"], 1000 + i * 7)
        svh = _det_fp16(m["n"], 1001 + i * 7)
        trellis = A._det_bytes(total - 2 * (m["k"] + m["n"]), 1002 + i * 7)
        b.add_matrix_blob(m["name"], m["k"], m["n"], m["k2"], m["cb"], suh, svh, [("bytes", trellis)])
    b.add_aux_file("config.json", (json.dumps({"model_type": "lfm3", "mock_source": True}) + "\n").encode())
    b.write(path)
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256_file(path)}


def make_fixture(pack_path, source_pack=None, mock_source=False) -> dict:
    """Build the deterministic canonical QFN/qwen4exp real-blob fixture: 2 layers x 2 experts canonical
    expert_layouts v8 whose gate/up/down blobs are byte-for-byte copies of 12 real on-hand W1 LFM3 EXL3
    matrices (no re-quantization), plus real W1 dense shared-expert/attention matrix blobs and deterministic
    synthetic non-EXL3 surfaces (norms/router/embedding/aux).  source_mode=real verifies the live W1 pack
    sha256 + every selected blob sha256; mock_source=True is node3-only dry-run/prevalidation mode."""
    import hashlib
    pack_path = pathlib.Path(pack_path)
    source_mode = "mock" if mock_source else "real"
    tmp_src_cleanup = None
    if mock_source:
        if source_pack is None:
            tmp_src = pack_path.with_suffix(".mock_source.exl3pack")
            make_mock_source_pack(tmp_src)
            source_pack = tmp_src
            tmp_src_cleanup = tmp_src
        source_pack = pathlib.Path(source_pack)
        src_info = {"path": str(source_pack), "sha256": sha256_file(source_pack),
                    "bytes": source_pack.stat().st_size, "mock": True}
    else:
        if source_pack is None:
            for cand in REAL_SOURCE_PACK_CANDIDATES:
                if pathlib.Path(cand).is_file():
                    source_pack = pathlib.Path(cand)
                    break
        if source_pack is None or not pathlib.Path(source_pack).is_file():
            raise X.PackError("real W1 lfm3_q4.exl3pack absent (NO downloads; node2 gate path required)")
        source_pack = pathlib.Path(source_pack)
        src_sha = sha256_file(source_pack)
        src_bytes = source_pack.stat().st_size
        if src_sha != EXPECTED_SOURCE_PACK_SHA256 or src_bytes != EXPECTED_SOURCE_PACK_BYTES:
            raise X.PackError(f"real W1 source pack identity mismatch: sha={src_sha} bytes={src_bytes}")
        src_info = {"path": str(source_pack), "sha256": src_sha, "bytes": src_bytes, "mock": False}

    cfg = Q.qfn_config()
    cfg["hidden_size"] = 2048
    cfg["num_hidden_layers"] = 2
    cfg["layer_types"] = ["full_attention", "full_attention"]
    cfg["num_attention_heads"] = 16
    cfg["num_key_value_heads"] = 4
    cfg["head_dim"] = 128
    cfg["vocab_size"] = 128
    cfg["moe_intermediate_size"] = 2048
    cfg["num_experts"] = 2
    H, FF, V, HD, L, NE, NH, KVH = 2048, 2048, 128, 128, 2, 2, 16, 4

    b = X.PackBuilder()
    b.model_config = cfg
    # Synthetic non-EXL3 surfaces (embedding ring table K=2, PLE ngram, norms/router/indexer).
    K = 2
    groups = (H + X.EMBED_GROUP_DIM - 1) // X.EMBED_GROUP_DIM
    row_words = groups * (1 + 16 * K)
    row_bytes = row_words * 2
    signs = A._det_bytes(groups * X.EMBED_GROUP_DIM * 2, 3)
    b.add_token_embedding_blob(
        "model.embed_tokens", V, H, K, groups,
        [("bytes", A._det_bytes(V * row_bytes, 4))], row_bytes, signs)
    ng_rows, ng_dim, ng_K, ng_heads = 8, 160, 2, 4
    ng_rw = 1 + ng_dim * ng_K // 16
    ng_rb = ng_rw * 2
    b.add_ngram_table_blob(
        "model.ple_embedding.ngram_embedding", ng_rows, ng_dim, ng_K,
        [("bytes", A._det_bytes(ng_rows * ng_rb, 5))], ng_rb,
        A._det_bytes(ng_heads * ng_dim * 2, 6),
        [0, 2, 4, 6], [2, 2, 2, 2], [1, 1, 1], ng_heads,
        hash_obj={"format": "exl3_ngram_trellis", "version": 1, "codebook": "mul1",
                  "codebook_scale": "heuristic", "rows": ng_rows, "shard_rows": ng_rows})

    def add_dense(name: str, dtype: str, shape: list[int], salt: int) -> None:
        elems = 1
        for d in shape:
            elems *= d
        nbytes = elems * {"F16": 2, "BF16": 2, "F32": 4}[dtype]
        b.add_dense(name, dtype, shape, A._det_bytes(nbytes, salt))

    add_dense("model.norm.weight", "F32", [H], 7)
    A._add_matrix(b, "lm_head", H, V, 8, X.CB_MUL1, 8)   # synthetic K=4 mul1 head (V=128)
    mapped = []
    for layer in range(L):
        p = f"model.layers.{layer}"
        add_dense(f"{p}.mlp.gate.weight", "F32", [NE, H], 10 + layer)
        add_dense(f"{p}.mlp.shared_expert_gate.weight", "F32", [1, H], 12 + layer)
        # dense shared-expert projections: real W1 2048x2048 blobs copied byte-for-byte.
        sh = DENSE_SHARED_SOURCES[layer]
        for role, pn in zip(("gate_proj", "up_proj", "down_proj"), sh):
            mapped.append({"fixture_name": f"{p}.mlp.shared_expert.{role}",
                           **_add_real_matrix(b, source_pack, f"{p}.mlp.shared_expert.{role}", pn, verify_sha=not mock_source)})
        # full-attention projections: real W1 q/o (2048x2048) + k/v (2048x512) blobs.
        qn, on = DENSE_QO_SOURCES[layer]
        kn, vn = DENSE_KV_SOURCES[layer]
        for role, pn in zip(("q_proj", "o_proj"), (qn, on)):
            mapped.append({"fixture_name": f"{p}.self_attn.{role}",
                           **_add_real_matrix(b, source_pack, f"{p}.self_attn.{role}", pn, verify_sha=not mock_source)})
        for role, pn in zip(("k_proj", "v_proj"), (kn, vn)):
            mapped.append({"fixture_name": f"{p}.self_attn.{role}",
                           **_add_real_matrix(b, source_pack, f"{p}.self_attn.{role}", pn, verify_sha=not mock_source)})
        add_dense(f"{p}.self_attn.q_norm.weight", "F32", [HD], 114 + layer)
        add_dense(f"{p}.self_attn.k_norm.weight", "F32", [HD], 115 + layer)
        idx_n = cfg["indexer_n_heads"]; idx_d = cfg["indexer_head_dim"]
        add_dense(f"{p}.self_attn.indexer.index_qk_proj.weight", "BF16",
                  [(idx_n + 1) * idx_d, H], 116 + layer)
        add_dense(f"{p}.self_attn.indexer.q_layernorm.weight", "F32", [idx_d], 117 + layer)
        add_dense(f"{p}.self_attn.indexer.k_layernorm.weight", "F32", [idx_d], 118 + layer)

        experts = []
        for e in range(NE):
            role_names = [EXPERT_ROLE_SOURCES[layer * NE * 3 + e * 3 + r] for r in range(3)]
            mats = []
            for role, pn in zip(("gate", "up", "down"), role_names):
                sm = REAL_MATRIX_BY_NAME[pn]
                src = X.PackFile(source_pack, validate=True)
                sm_live = src.matrices[pn]
                for key in ("k", "n", "k2", "cb", "blob_bytes"):
                    if sm_live[key] != sm[key]:
                        raise X.PackError(f"source matrix {pn}: {key} mismatch")
                blob = src.read_matrix_blob(pn)
                if (not mock_source) and hashlib.sha256(blob).hexdigest() != sm["sha256"]:
                    raise X.PackError(f"source matrix {pn}: sha256 mismatch vs frozen real selection")
                parts = _split_real_blob(blob, sm["k"], sm["n"], pn)
                if sm["k"] != H or sm["n"] != FF:
                    raise X.PackError(f"expert role source {pn} dims != {H}x{FF}")
                mats.append((role, parts))
                mapped.append({"fixture_name": f"layers.{layer}.experts[{e}].{role}",
                               "pack_name": pn, "k": sm["k"], "n": sm["n"], "k2": sm["k2"],
                               "cb": sm["cb"], "blob_bytes": sm["blob_bytes"], "sha256": sm["sha256"]})
            gate_p = mats[0][1]; up_p = mats[1][1]; dn_p = mats[2][1]
            experts.append({
                "placement": 0, "gu_type": (X.CB_MUL1, 8), "d_type": (X.CB_MUL1, 8),
                "gate_suh": gate_p["suh"], "gate_svh": gate_p["svh"],
                "gate_trellis_segments": [("bytes", gate_p["trellis"])],
                "up_suh": up_p["suh"], "up_svh": up_p["svh"],
                "up_trellis_segments": [("bytes", up_p["trellis"])],
                "down_suh": dn_p["suh"], "down_svh": dn_p["svh"],
                "down_trellis_segments": [("bytes", dn_p["trellis"])],
            })
        b.add_expert_layer_blob(layer, f"layers.{layer}.experts", H, FF, experts)

    b.add_aux_file("config.json", (json.dumps(cfg, indent=2, sort_keys=True) + "\n").encode())
    tok = {"version": "1.0",
           "model": {"type": "BPE", "vocab": {}, "merges": [], "ignore_merges": True},
           "added_tokens": []}
    b.add_aux_file("tokenizer.json", json.dumps(tok, separators=(",", ":")).encode() + b"\n")
    b.add_aux_file("tokenizer_config.json",
                   json.dumps({"tokenizer_class": "TokenizersBackend"}).encode() + b"\n")
    b.write(pack_path)
    A._write_family_manifest(pack_path)
    if tmp_src_cleanup is not None:
        try:
            pathlib.Path(tmp_src_cleanup).unlink()
        except OSError:
            pass
    raw = pack_path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if mock_source and EXPECTED_MOCK_FIXTURE_SHA256 != "PENDING_MOCK_SHA":
        if sha != EXPECTED_MOCK_FIXTURE_SHA256 or len(raw) != EXPECTED_MOCK_FIXTURE_BYTES:
            raise X.PackError(f"mock fixture sha/bytes mismatch: {sha} {len(raw)}")
    return {"path": str(pack_path), "config": cfg, "bytes": len(raw), "sha256": sha,
            "nested_text_config": False, "source_mode": source_mode,
            "real_source_verified": bool(not mock_source),
            "mock_source": bool(mock_source),
            "source_pack": src_info,
            "source_pack_sha256": src_info["sha256"],
            "source_selection_sha256": EXPECTED_SOURCE_SELECTION_SHA256,
            "real_matrices_mapped": mapped}


def select_subset(pack_path) -> dict:
    pack_path = pathlib.Path(pack_path)
    if not pack_path.is_file():
        raise X.PackError(f"canonical pack not found: {pack_path}")
    qsum = Q.validate_qfn_pack(pack_path)
    pf = X.PackFile(pack_path, validate=True)
    cfg = getattr(pf, "model_config", None)
    if not isinstance(cfg, dict):
        raise X.PackError("QFN pack has no manifest model_config")
    geom = A.qfn_geometry(cfg)
    expect_cfg = EXPECTED_MODEL_CONFIG
    for k in ("model_type", "n_embd", "q_dim", "kv_dim", "n_ff", "num_hidden_layers", "num_experts"):
        if geom.get(k) != expect_cfg[k]:
            raise X.PackError(f"unexpected QFN geometry {k}={geom.get(k)!r} != {expect_cfg[k]!r}")
    elayers = sorted((l["layer"], l["n_experts"], l["n_embd"], l["n_ff"]) for l in pf.expert_layouts)
    expect_elayers = [(l, 2, 2048, 2048) for l in range(2)]
    if elayers != expect_elayers:
        raise X.PackError(f"canonical expert_layouts surface mismatch: {elayers}")
    blobs = []
    for layer in range(2):
        lay = next(l for l in pf.expert_layouts if l["layer"] == layer)
        for e in range(2):
            rec = lay["records"][e]
            gcb, gk2 = X.parse_exl3_type_id(rec["gu_type"])
            dcb, dk2 = X.parse_exl3_type_id(rec["d_type"])
            if gcb != 2 or dcb != 2 or gk2 != 8 or dk2 != 8:
                raise X.PackError(f"expert ({layer},{e}) not K=4 mul1 real W1 rate (gu={gk2} d={dk2})")
            if rec["offset"] + rec["blob_bytes"] > pack_path.stat().st_size:
                raise X.PackError(f"expert ({layer},{e}) blob out of pack bounds")
            blobs.append({"layer": layer, "expert": e, "blob_offset": rec["offset"],
                          "blob_bytes": rec["blob_bytes"], "gu_k2": gk2, "d_k2": dk2})
    if len({b["blob_bytes"] for b in blobs}) != 1:
        raise X.PackError("real W1 expert blobs must be uniform K=4 mul1 size")
    if [b["blob_bytes"] for b in blobs] != [EXPECTED_BLOBS[i]["blob_bytes"] for i in range(4)]:
        raise X.PackError("expert blob bytes differ from frozen manifest")
    for i, b in enumerate(blobs):
        if b["blob_offset"] != EXPECTED_BLOBS[i]["blob_offset"]:
            raise X.PackError(f"expert blob offset mismatch for ({b['layer']},{b['expert']}): "
                              f"{b['blob_offset']} != {EXPECTED_BLOBS[i]['blob_offset']}")
    h2d = expected_h2d_bytes(blobs)
    return {
        "gate": EXPECTED_GATE, "pack": str(pack_path), "pack_bytes": pack_path.stat().st_size,
        "pack_sha256": sha256_file(pack_path), "utc": now_z(),
        "family": qsum["family"], "qfn_validation": "structural-only",
        "model_config": geom, "expert_blobs": blobs, "uniform_layout": True, "mixed_rate": False,
        "fixed_config": dict(FIXED_CONFIG), "expected_h2d_bytes": h2d,
        "total_blob_bytes": TOTAL_BLOB_BYTES, "max_blob_bytes": MAX_BLOB_BYTES,
        "real_blob_fixture": True, "no_real_weights": False, "no_downloads": True,
    }


# ------------------------------------------------------------------------------------------------
# mixed-family guard block validation + fail-closed parity/measure merge
MIXED_FAMILY_GUARD_KEYS = (
    "ok", "uniform_layout_verified", "default_profile_allowed", "peer_mode_allowed_uniform",
    "uniform_cache_allowed_uniform", "sized_cache_allowed", "engine_staging_mismatch_refused",
    "engine_staging_zero_refused", "v8_peer_refusal_empty_uniform", "v8_uniform_open_allowed",
    "v8_sized_open_allowed", "mixed_family_layers", "non_uniform_expert_layers", "scheduled_bounds",
)
_MISSING = object()


def validate_mixed_family_guards_obj(mg, prefix: str = "mixed_family_guards") -> tuple[bool, str]:
    errs = []
    def req(c, m):
        if not c:
            errs.append(m)
    if not isinstance(mg, dict):
        return False, f"{prefix} missing"
    for k in ("ok", "uniform_layout_verified", "default_profile_allowed",
              "peer_mode_allowed_uniform", "uniform_cache_allowed_uniform", "sized_cache_allowed",
              "engine_staging_mismatch_refused", "engine_staging_zero_refused",
              "v8_peer_refusal_empty_uniform", "v8_uniform_open_allowed", "v8_sized_open_allowed"):
        req(mg.get(k) is True, f"{prefix}.{k} must be true")
    req(isinstance(mg.get("mixed_family_layers"), int) and not isinstance(mg.get("mixed_family_layers"), bool)
        and mg.get("mixed_family_layers", 0) >= 1, f"{prefix}.mixed_family_layers must be >= 1")
    req(mg.get("non_uniform_expert_layers") == 0 and
        isinstance(mg.get("non_uniform_expert_layers"), int) and
        not isinstance(mg.get("non_uniform_expert_layers"), bool),
        f"{prefix}.non_uniform_expert_layers must be 0 (real W1 uniform layout)")
    sb = mg.get("scheduled_bounds")
    if not isinstance(sb, dict):
        errs.append(f"{prefix}.scheduled_bounds missing")
    else:
        req(sb.get("ok") is True, f"{prefix}.scheduled_bounds.ok must be true")
        req(_int_pos(sb.get("max_matrices")) and _int_pos(sb.get("max_bytes")),
            f"{prefix}.scheduled_bounds caps invalid")
        req(isinstance(sb.get("staged_matrices"), int) and not isinstance(sb.get("staged_matrices"), bool) and
            0 < sb.get("staged_matrices", 0) <= sb.get("max_matrices", 0),
            f"{prefix}.scheduled_bounds staged_matrices out of cap")
        req(isinstance(sb.get("staged_bytes"), int) and not isinstance(sb.get("staged_bytes"), bool) and
            0 < sb.get("staged_bytes", 0) <= sb.get("max_bytes", 0),
            f"{prefix}.scheduled_bounds staged_bytes out of cap")
    return (not errs), "; ".join(errs)


def merge_mixed_family_guards(par_mg, meas_mg) -> dict:
    """Fail-closed union of parity + measure mixed_family_guards blocks.

    Both probe phases normally emit the full uniform-layout guard block; the driver still unions them
    fail-closed so an incomplete block in one phase cannot silently drop guard fields.  Every required key must
    be present in at least one block, overlapping values must agree, and the merged block must pass
    validate_mixed_family_guards_obj.
    Missing keys in BOTH blocks or any conflicting value raise ValueError (fail closed, never silently drop).
    """
    if not isinstance(par_mg, dict) or not isinstance(meas_mg, dict):
        raise ValueError("mixed_family_guards missing in parity or measure phase receipt")
    merged = {}
    for k in MIXED_FAMILY_GUARD_KEYS:
        pv = par_mg.get(k, _MISSING)
        mv = meas_mg.get(k, _MISSING)
        if pv is _MISSING and mv is _MISSING:
            raise ValueError(f"mixed_family_guards key '{k}' missing from both parity and measure blocks")
        if pv is not _MISSING and mv is not _MISSING and pv != mv:
            raise ValueError(f"mixed_family_guards key '{k}' conflicts parity={pv!r} measure={mv!r}")
        merged[k] = pv if pv is not _MISSING else mv
    ok, err = validate_mixed_family_guards_obj(merged)
    if not ok:
        raise ValueError(f"merged mixed_family_guards invalid: {err}")
    return merged


# ------------------------------------------------------------------------------------------------
# receipt validators
def _num_finite_pos(v):
    return _num(v) and float(v) > 0.0


def validate_parity_receipt_obj(rec: dict) -> tuple[bool, str]:
    errs = []
    def req(c, m):
        if not c:
            errs.append(m)
    req(isinstance(rec, dict), "parity receipt must be object")
    if not isinstance(rec, dict):
        return False, "parity receipt must be object"
    req(rec.get("ok") is True, "parity ok must be true")
    req(rec.get("mode") == "parity", "parity mode mismatch")
    req(_num_finite_pos(rec.get("setup_s")), "parity setup_s must be > 0")
    req(isinstance(rec.get("threads"), int) and not isinstance(rec.get("threads"), bool) and
        rec.get("threads") >= 1, "parity threads must be >= 1")
    mg = rec.get("mixed_family_guards")
    mg_ok, mg_err = validate_mixed_family_guards_obj(mg, "mixed_family_guards")
    if not mg_ok:
        errs.append(mg_err)
    p = rec.get("parity")
    if not isinstance(p, dict):
        errs.append("parity block missing")
    else:
        req(p.get("ok") is True, "parity.ok must be true")
        req(_num(p.get("dequant_max_rel")) and 0.0 <= float(p["dequant_max_rel"]) <= DEQUANT_REL_TOL,
            f"parity dequant_max_rel {p.get('dequant_max_rel')} > {DEQUANT_REL_TOL}")
        req(_num(p.get("gemm_max_rel")) and 0.0 <= float(p["gemm_max_rel"]) <= GEMM_REL_TOL,
            f"parity gemm_max_rel {p.get('gemm_max_rel')} > {GEMM_REL_TOL}")
        req(_num(p.get("cross_arm_max_rel")) and 0.0 <= float(p["cross_arm_max_rel"]) <= CROSS_ARM_REL_TOL,
            f"parity cross_arm_max_rel {p.get('cross_arm_max_rel')} > {CROSS_ARM_REL_TOL}")
        for k in ("dequant_once", "repeat_bitwise", "cross_arm_bitwise", "finite",
                  "cached_ok", "cached_repeat_bitwise", "cached_cross_arm_bitwise",
                  "cache_lru_eviction_ok", "cache_eviction_boundary_ok", "cache_exact_boundary_ok",
                  "prefetch_ok", "prefetch_repeat_bitwise", "prefetch_cross_arm_bitwise",
                  "prefetch_parity_ok", "prefetch_eviction_boundary_ok", "prefetch_exact_boundary_ok",
                  "prefetch_phase_boundary_ok",
                  "prefetch_phase_boundary_multi_stream",
                  "prefetch_phase_boundary_dual_stream",
                  "prefetch_phase_boundary_phase_aware"):
            req(p.get(k) is True, f"parity.{k} must be true")
        req(_num(p.get("cached_max_rel")) and 0.0 <= float(p["cached_max_rel"]) <= CROSS_ARM_REL_TOL,
            f"parity cached_max_rel {p.get('cached_max_rel')} > {CROSS_ARM_REL_TOL}")
        req(_num(p.get("prefetch_max_rel")) and 0.0 <= float(p["prefetch_max_rel"]) <= CROSS_ARM_REL_TOL,
            f"parity prefetch_max_rel {p.get('prefetch_max_rel')} > {CROSS_ARM_REL_TOL}")
        req(p.get("layers") == 2 and p.get("experts") == 4 and p.get("rows") == FIXED_CONFIG["parity_rows"],
            "parity layers/experts/rows mismatch")
        req(p.get("dequant_calls") == 32, "parity dequant_calls must be 32")
        req(p.get("gemm_calls") == 64, "parity gemm_calls must be 64")
        req(p.get("swiglu_calls") == 32, "parity swiglu_calls must be 32")
        req(p.get("prefetch_parity_hits") == 8 and p.get("prefetch_parity_misses") == 0 and
            p.get("prefetch_parity_evictions") == 0 and p.get("prefetch_parity_prefetches") == 4 and
            p.get("prefetch_parity_prefetch_hits") == 4 and
            p.get("prefetch_parity_h2d_bytes") == TOTAL_BLOB_BYTES,
            "parity prefetch window pair-sequence accounting mismatch")
        req(p.get("prefetch_eviction_capacity") == 3 and
            p.get("prefetch_eviction_hits") == 6 and p.get("prefetch_eviction_misses") == 3 and
            p.get("prefetch_eviction_evictions") == 4 and p.get("prefetch_eviction_prefetches") == 4 and
            p.get("prefetch_eviction_prefetch_hits") == 3 and
            p.get("prefetch_eviction_h2d_bytes") == 7 * 6316032 and
            p.get("prefetch_eviction_switches") == 0 and
            p.get("prefetch_eviction_epoch_switches") == 0 and
            p.get("prefetch_eviction_final_epoch_dispatches") == 16,
            "parity prefetch adaptive eviction boundary (cap 3) mismatch")
        req(p.get("prefetch_parity_switches") == 0 and
            p.get("prefetch_parity_epoch_switches") == 0 and
            p.get("prefetch_parity_final_epoch_dispatches") == 16 and
            p.get("prefetch_parity_final_lookahead") == 3,
            "parity prefetch pair-sequence adaptive window mismatch")
        req(p.get("prefetch_exact_capacity") == 4 and
            p.get("prefetch_exact_hits") == 8 and p.get("prefetch_exact_misses") == 0 and
            p.get("prefetch_exact_evictions") == 0 and p.get("prefetch_exact_prefetches") == 4 and
            p.get("prefetch_exact_prefetch_hits") == 4 and
            p.get("prefetch_exact_h2d_bytes") == TOTAL_BLOB_BYTES and
            p.get("prefetch_exact_switches") == 0 and
            p.get("prefetch_exact_epoch_switches") == 0 and
            p.get("prefetch_exact_final_epoch_dispatches") == 16,
            "parity prefetch window exact boundary (cap 4) mismatch")
        req(p.get("prefetch_phase_boundary_capacity") == 3 and
            p.get("prefetch_phase_boundary_hits") == 64 and
            p.get("prefetch_phase_boundary_misses") == 0 and
            p.get("prefetch_phase_boundary_evictions") == 5 and
            p.get("prefetch_phase_boundary_prefetches") == 8 and
            p.get("prefetch_phase_boundary_prefetch_hits") == 8 and
            p.get("prefetch_phase_boundary_h2d_bytes") == 8 * 6316032 and
            p.get("prefetch_phase_boundary_used_bytes_max") == 3 * 6316032 and
            p.get("prefetch_phase_boundary_switches") == 0 and
            p.get("prefetch_phase_boundary_epoch_switches") == 1 and
            p.get("prefetch_phase_boundary_final_epoch_dispatches") == 32 and
            p.get("prefetch_phase_boundary_final_lookahead") == 3 and
            p.get("prefetch_phase_boundary_issues") == 6 and
            p.get("prefetch_phase_boundary_prime_issues") == 2 and
            p.get("prefetch_phase_boundary_stream_primary_issues") == 2 and
            p.get("prefetch_phase_boundary_stream_phase_issues") == 6 and
            p.get("prefetch_phase_boundary_stream_phase_lane1_issues") == 2 and
            p.get("prefetch_phase_boundary_stream_phase_lane2_issues") == 2 and
            p.get("prefetch_phase_boundary_stream_phase_lane3_issues") == 2 and
            p.get("prefetch_phase_boundary_stream_phase_lane4_issues") == 0 and
            p.get("prefetch_phase_boundary_stream_phase_lane5_issues") == 0 and
            p.get("prefetch_phase_boundary_stream_phase_lane6_issues") == 0 and
            p.get("prefetch_phase_boundary_stream_phase_lane7_issues") == 0 and
            p.get("prefetch_phase_boundary_stream_phase_lane8_issues") == 0 and
            p.get("prefetch_phase_boundary_stream_phase_lane9_issues") == 0 and
            p.get("prefetch_phase_boundary_stream_phase_lane10_issues") == 0 and
            p.get("prefetch_phase_boundary_stream_phase_lane11_issues") == 0 and
            p.get("prefetch_phase_boundary_stream_phase_lane12_issues") == 0 and
            p.get("prefetch_phase_boundary_stream_phase_lane13_issues") == 0 and
            p.get("prefetch_phase_boundary_stream_phase_lane14_issues") == 0 and
            p.get("prefetch_phase_boundary_stream_phase_lane15_issues") == 0 and
            p.get("prefetch_phase_boundary_stream_phase_lane16_issues") == 0 and
            p.get("prefetch_phase_boundary_stream_phase_lane17_issues") == 0 and
            p.get("prefetch_phase_boundary_stream_phase_lane18_issues") == 0 and
            p.get("prefetch_phase_boundary_stream_phase_lane19_issues") == 0 and
            p.get("prefetch_phase_boundary_stream_phase_lane20_issues") == 0 and
            p.get("prefetch_phase_boundary_stream_phase_lane21_issues") == 0 and
            p.get("prefetch_phase_boundary_stream_phase_lane22_issues") == 0 and
            p.get("prefetch_phase_boundary_stream_phase_lane23_issues") == 0 and
            p.get("prefetch_phase_boundary_stream_phase_lane24_issues") == 0 and
            p.get("prefetch_phase_boundary_stream_phase_lane25_issues") == 0 and
            p.get("prefetch_phase_boundary_stream_phase_lane26_issues") == 0 and
            p.get("prefetch_phase_boundary_stream_phase_lane27_issues") == 0 and
            p.get("prefetch_phase_boundary_stream_phase_lane28_issues") == 0 and
            p.get("prefetch_phase_boundary_stream_phase_lane29_issues") == 0 and
            p.get("prefetch_phase_boundary_stream_phase_lane30_issues") == 0 and
            p.get("prefetch_phase_boundary_stream_phase_lane31_issues") == 0 and
            p.get("prefetch_phase_boundary_stream_phase_lane32_issues") == 0 and
            p.get("prefetch_phase_boundary_stream_phase_lane33_issues") == 0 and
            p.get("prefetch_phase_boundary_stream_phase_lane34_issues") == 0 and
            p.get("prefetch_phase_boundary_stream_phase_lane35_issues") == 0 and
            p.get("prefetch_phase_boundary_stream_phase_lane36_issues") == 0 and
            p.get("prefetch_phase_boundary_stream_phase_lane37_issues") == 0 and
            p.get("prefetch_phase_boundary_stream_phase_lane38_issues") == 0 and
            p.get("prefetch_phase_boundary_stream_phase_lane39_issues") == 0 and
            p.get("prefetch_phase_boundary_stream_phase_lane40_issues") == 0 and
            p.get("prefetch_phase_boundary_stream_phase_lane41_issues") == 0 and
            p.get("prefetch_phase_boundary_stream_phase_lane42_issues") == 0 and
            p.get("prefetch_phase_boundary_stream_phase_lane43_issues") == 0 and
            p.get("prefetch_phase_boundary_stream_phase_lane44_issues") == 0 and
            p.get("prefetch_phase_boundary_stream_phase_lane45_issues") == 0 and
            p.get("prefetch_phase_boundary_stream_phase_lane46_issues") == 0 and
            p.get("prefetch_phase_boundary_stream_phase_lane47_issues") == 0 and
            p.get("prefetch_phase_boundary_stream_phase_lane48_issues") == 0 and
            p.get("prefetch_phase_boundary_stream_phase_lane49_issues") == 0 and
            p.get("prefetch_phase_boundary_stream_phase_lane50_issues") == 0 and
            p.get("prefetch_phase_boundary_stream_phase_lane51_issues") == 0 and
            p.get("prefetch_phase_boundary_stream_phase_lane52_issues") == 0 and
            p.get("prefetch_phase_boundary_stream_phase_lane53_issues") == 0 and
            p.get("prefetch_phase_boundary_stream_phase_lane54_issues") == 0 and
            p.get("prefetch_phase_boundary_stream_phase_lane55_issues") == 0 and
            p.get("prefetch_phase_boundary_stream_phase_lane56_issues") == 0 and
            p.get("prefetch_phase_boundary_stream_phase_lane57_issues") == 0 and
            p.get("prefetch_phase_boundary_stream_phase_lane58_issues") == 0 and
            p.get("prefetch_phase_boundary_stream_phase_lane59_issues") == 0 and
            p.get("prefetch_phase_boundary_stream_phase_lane60_issues") == 0 and
            p.get("prefetch_phase_boundary_stream_phase_lane61_issues") == 0 and
            p.get("prefetch_phase_boundary_stream_phase_lane62_issues") == 0 and
            p.get("prefetch_phase_boundary_stream_phase_lane63_issues") == 0 and
            p.get("prefetch_phase_boundary_stream_phase_lane64_issues") == 0 and
            p.get("prefetch_phase_boundary_stream_phase_lane65_issues") == 0 and
            p.get("prefetch_phase_boundary_stream_phase_lane66_issues") == 0 and
            p.get("prefetch_phase_boundary_stream_phase_lane67_issues") == 0 and
            p.get("prefetch_phase_boundary_stream_phase_lane68_issues") == 0 and
            p.get("prefetch_phase_boundary_stream_phase_lane69_issues") == 0 and
            p.get("prefetch_phase_boundary_stream_phase_lane70_issues") == 0 and
            p.get("prefetch_phase_boundary_stream_phase_lane71_issues") == 0 and
            p.get("prefetch_phase_boundary_stream_phase_lane72_issues") == 0 and
            p.get("prefetch_phase_boundary_stream_phase_lane73_issues") == 0 and
            p.get("prefetch_phase_boundary_stream_phase_lane74_issues") == 0,
            "parity prefetch multi-stream phase-aware exercise (cap 3, 64-dispatch 4-phase 3-boundary) mismatch")
        req(p.get("cache_parity_hits") == 4 and p.get("cache_parity_misses") == 4 and
            p.get("cache_parity_evictions") == 0 and
            p.get("cache_parity_h2d_bytes") == TOTAL_BLOB_BYTES,
            "parity cache hit/miss/eviction/h2d mismatch")
        req(p.get("cache_eviction_capacity") == 3 and
            p.get("cache_eviction_hits") == 4 and p.get("cache_eviction_misses") == 5 and
            p.get("cache_eviction_evictions") == 2 and
            p.get("cache_eviction_h2d_bytes") == TOTAL_BLOB_BYTES + 6316032,
            "parity cache LRU eviction boundary (cap 3) mismatch")
        req(p.get("cache_exact_capacity") == 4 and
            p.get("cache_exact_hits") == 4 and p.get("cache_exact_misses") == 4 and
            p.get("cache_exact_evictions") == 0 and
            p.get("cache_exact_h2d_bytes") == TOTAL_BLOB_BYTES,
            "parity cache exact boundary (cap 4) mismatch")
        rows = p.get("rows_detail")
        req(isinstance(rows, list) and len(rows) == 4, "parity rows_detail must have 4 rows")
        if isinstance(rows, list):
            pairs = set()
            for r in rows:
                if not isinstance(r, dict):
                    errs.append("parity row must be object")
                    continue
                pairs.add((r.get("layer"), r.get("expert")))
                req(_num(r.get("dequant_rel")) and 0.0 <= float(r["dequant_rel"]) <= DEQUANT_REL_TOL,
                    f"parity row dequant_rel refused ({r.get('layer')},{r.get('expert')})")
                req(_num(r.get("gemm_rel")) and 0.0 <= float(r["gemm_rel"]) <= GEMM_REL_TOL,
                    f"parity row gemm_rel refused ({r.get('layer')},{r.get('expert')})")
                req(_num(r.get("cross_arm_rel")) and 0.0 <= float(r["cross_arm_rel"]) <= CROSS_ARM_REL_TOL,
                    f"parity row cross_arm_rel refused ({r.get('layer')},{r.get('expert')})")
                req(_num(r.get("cached_rel")) and 0.0 <= float(r["cached_rel"]) <= CROSS_ARM_REL_TOL,
                    f"parity row cached_rel refused ({r.get('layer')},{r.get('expert')})")
                req(_num(r.get("prefetch_rel")) and 0.0 <= float(r["prefetch_rel"]) <= CROSS_ARM_REL_TOL,
                    f"parity row prefetch_rel refused ({r.get('layer')},{r.get('expert')})")
                for k in ("repeat_bitwise", "cross_arm_bitwise", "ok"):
                    req(r.get(k) is True, f"parity row {k} false ({r.get('layer')},{r.get('expert')})")
            req(pairs == {(l, e) for l in range(2) for e in range(2)}, "parity row pairs incomplete")
    eb = rec.get("expert_blobs")
    req(eb == EXPECTED_BLOBS, "expert_blobs mismatch vs frozen manifest")
    nc = rec.get("negctls")
    if not isinstance(nc, dict):
        errs.append("parity negctls missing")
    else:
        req(nc.get("ok") is True, "parity negctls.ok must be true")
        cases = nc.get("cases")
        req(isinstance(cases, list) and len(cases) == len(RUNTIME_NEGCTLS) and
            all(isinstance(x, dict) and x.get("ok") is True and x.get("name") in RUNTIME_NEGCTLS
                for x in cases), "parity negctls cases invalid")
        req(isinstance(cases, list) and {x.get("name") for x in cases if isinstance(x, dict)} ==
            set(RUNTIME_NEGCTLS), "parity negctls names incomplete")
    return (not errs), "; ".join(errs)


def validate_measure_receipt_obj(rec: dict) -> tuple[bool, str]:
    errs = []
    def req(c, m):
        if not c:
            errs.append(m)
    req(isinstance(rec, dict), "measure receipt must be object")
    if not isinstance(rec, dict):
        return False, "measure receipt must be object"
    req(rec.get("ok") is True, "measure ok must be true")
    req(rec.get("mode") == "measure", "measure mode mismatch")
    req(rec.get("pass_class") == "MEASURE", "measure pass_class must be MEASURE")
    req(_num_finite_pos(rec.get("setup_s")), "measure setup_s must be > 0")
    req(isinstance(rec.get("threads"), int) and not isinstance(rec.get("threads"), bool) and
        rec.get("threads") >= 1, "measure threads must be >= 1")
    req(rec.get("expert_blobs") == EXPECTED_BLOBS, "measure expert_blobs mismatch vs frozen manifest")
    req("prefill" not in rec, "decode-only measure must not carry prefill perf block")
    mg = rec.get("mixed_family_guards")
    if not isinstance(mg, dict) or mg.get("ok") is not True:
        errs.append("measure mixed_family_guards missing/not ok")
    else:
        for k in ("uniform_layout_verified", "default_profile_allowed", "peer_mode_allowed_uniform",
                  "uniform_cache_allowed_uniform", "sized_cache_allowed",
                  "engine_staging_mismatch_refused", "engine_staging_zero_refused"):
            req(mg.get(k) is True, f"measure guards.{k} must be true")
        req(mg.get("scheduled_bounds", {}).get("ok") is True, "measure scheduled_bounds not ok")
    ls = rec.get("load_s")
    if not isinstance(ls, dict):
        errs.append("load_s missing")
    else:
        req(_num_finite_pos(ls.get("resident")), "load_s.resident must be > 0")
        req(_num_finite_pos(ls.get("staged")), "load_s.staged must be > 0")
        req(_num_finite_pos(ls.get("cached")), "load_s.cached must be > 0")
        req(_num_finite_pos(ls.get("prefetch")), "load_s.prefetch must be > 0")
        req(_num_finite_pos(ls.get("pack_guard_s")), "load_s.pack_guard_s must be > 0")
    exp_h2d = expected_h2d_bytes(EXPECTED_BLOBS)
    dec = rec.get("decode")
    if not isinstance(dec, dict):
        errs.append("decode block missing")
    else:
        for arm in ("resident", "staged", "cached", "prefetch"):
            a = dec.get(arm)
            if not isinstance(a, dict):
                errs.append(f"decode.{arm} missing")
                continue
            req(_num_finite_pos(a.get("decode_tok_s")), f"decode.{arm}.decode_tok_s must be finite > 0")
            req(_num_finite_pos(a.get("decode_s")), f"decode.{arm}.decode_s must be > 0")
            req(_num_finite_pos(a.get("load_s")), f"decode.{arm}.load_s must be > 0")
            ok_c = _num(a.get("load_s")) and abs(float(a["load_s"]) - float(ls.get(arm, -1))) < 1e-9 if isinstance(ls, dict) else False
            req(ok_c, f"decode.{arm}.load_s must match load_s.{arm}")
            req(a.get("decode_steps") == 64 and a.get("decode_repeats") == 4,
                f"decode.{arm} fixed decode config mismatch")
            req(a.get("decode_tokens") == 64, f"decode.{arm}.decode_tokens must equal decode_steps")
            req(a.get("decode_dispatches") == 512, f"decode.{arm}.decode_dispatches != 512")
            req(a.get("decode_dequant_calls") == 512 and a.get("decode_gemm_calls") == 1024 and
                a.get("decode_swiglu_calls") == 512,
                f"decode.{arm} dequant-once counters mismatch")
            req(a.get("decode_resolve_calls") == (512 if arm == "resident" else 0),
                f"decode.{arm} resolve path mismatch")
            req(a.get("h2d_bytes_decode") == exp_h2d[arm]["decode"],
                f"decode.{arm} h2d_bytes_decode mismatch")
            req(a.get("h2d_bytes_load") == exp_h2d[arm]["load"],
                f"decode.{arm}.h2d_bytes_load mismatch")
            req(a.get("h2d_bytes_total") == exp_h2d[arm]["total"],
                f"decode.{arm}.h2d_bytes_total mismatch")
            req(a.get("ok") is True, f"decode.{arm}.ok must be true")
            if arm == "cached":
                req(a.get("cache_hits") == 448 and a.get("cache_misses") == 64 and
                    a.get("cache_evictions") == 61 and a.get("cache_lookups") == 512,
                    "decode.cached cap-3 LRU hit/miss/eviction/lookup mismatch")
                req(a.get("decode_cache_hits") == 448 and a.get("decode_cache_misses") == 64 and
                    a.get("decode_cache_evictions") == 61 and a.get("decode_cache_lookups") == 512,
                    "decode.cached decode_cache_* mismatch")
            if arm == "prefetch":
                req(a.get("cache_hits") == 512 and a.get("cache_misses") == 0 and
                    a.get("cache_evictions") == 61 and a.get("cache_lookups") == 512,
                    "decode.prefetch dual-stream phase-aware tuned hit/miss/eviction/lookup mismatch")
                req(a.get("decode_cache_hits") == 512 and a.get("decode_cache_misses") == 0 and
                    a.get("decode_cache_evictions") == 61 and a.get("decode_cache_lookups") == 512,
                    "decode.prefetch decode_cache_* mismatch")
                req(a.get("cache_prefetches") == 64 and a.get("cache_prefetch_hits") == 64 and
                    a.get("decode_cache_prefetches") == 64 and
                    a.get("decode_cache_prefetch_hits") == 64,
                    "decode.prefetch dual-stream phase-aware prefetch counter mismatch")
                req(a.get("adaptive_switches") == 0 and a.get("epoch_switches") == 1 and
                    a.get("final_epoch_dispatches") == 32 and
                    a.get("final_lookahead") == 3 and
                    a.get("phase_boundary_issues") == 62 and
                    a.get("stream_primary_issues") == 2 and
                    a.get("stream_phase_issues") == 62 and
                    a.get("stream_phase_lane1_issues") == 2 and
                    a.get("stream_phase_lane2_issues") == 2 and
                    a.get("stream_phase_lane3_issues") == 2 and
                    a.get("stream_phase_lane4_issues") == 2 and
                    a.get("stream_phase_lane5_issues") == 2 and
                    a.get("stream_phase_lane6_issues") == 2 and
                    a.get("stream_phase_lane7_issues") == 2 and
                    a.get("stream_phase_lane8_issues") == 2 and
                    a.get("stream_phase_lane9_issues") == 2 and
                    a.get("stream_phase_lane10_issues") == 2 and
                    a.get("stream_phase_lane11_issues") == 2 and
                    a.get("stream_phase_lane12_issues") == 2 and
                    a.get("stream_phase_lane13_issues") == 2 and
                    a.get("stream_phase_lane14_issues") == 2 and
                    a.get("stream_phase_lane15_issues") == 2 and
                    a.get("stream_phase_lane16_issues") == 2 and
                    a.get("stream_phase_lane17_issues") == 2 and
                    a.get("stream_phase_lane18_issues") == 2 and
                    a.get("stream_phase_lane19_issues") == 2 and
                    a.get("stream_phase_lane20_issues") == 2 and
                    a.get("stream_phase_lane21_issues") == 2 and
                    a.get("stream_phase_lane22_issues") == 2 and
                    a.get("stream_phase_lane23_issues") == 2 and
                    a.get("stream_phase_lane24_issues") == 2 and
                    a.get("stream_phase_lane25_issues") == 2 and
                    a.get("stream_phase_lane26_issues") == 2 and
                    a.get("stream_phase_lane27_issues") == 2 and
                    a.get("stream_phase_lane28_issues") == 2 and
                    a.get("stream_phase_lane29_issues") == 2 and
                    a.get("stream_phase_lane30_issues") == 2 and
                    a.get("stream_phase_lane31_issues") == 2 and
                    a.get("stream_phase_lane32_issues") == 0 and
                    a.get("stream_phase_lane33_issues") == 0 and
                    a.get("stream_phase_lane34_issues") == 0 and
                    a.get("stream_phase_lane35_issues") == 0 and
                    a.get("stream_phase_lane36_issues") == 0 and
                    a.get("stream_phase_lane37_issues") == 0 and
                    a.get("stream_phase_lane38_issues") == 0 and
                    a.get("stream_phase_lane39_issues") == 0 and
                    a.get("stream_phase_lane40_issues") == 0 and
                    a.get("stream_phase_lane41_issues") == 0 and
                    a.get("stream_phase_lane42_issues") == 0 and
                    a.get("stream_phase_lane43_issues") == 0 and
                    a.get("stream_phase_lane44_issues") == 0 and
                    a.get("stream_phase_lane45_issues") == 0 and
                    a.get("stream_phase_lane46_issues") == 0 and
                    a.get("stream_phase_lane47_issues") == 0 and
                    a.get("stream_phase_lane48_issues") == 0 and
                    a.get("stream_phase_lane49_issues") == 0 and
                    a.get("stream_phase_lane50_issues") == 0 and
                    a.get("stream_phase_lane51_issues") == 0 and
                    a.get("stream_phase_lane52_issues") == 0 and
                    a.get("stream_phase_lane53_issues") == 0 and
                    a.get("stream_phase_lane54_issues") == 0 and
                    a.get("stream_phase_lane55_issues") == 0 and
                    a.get("stream_phase_lane56_issues") == 0 and
                    a.get("stream_phase_lane57_issues") == 0 and
                    a.get("stream_phase_lane58_issues") == 0 and
                    a.get("stream_phase_lane59_issues") == 0 and
                    a.get("stream_phase_lane60_issues") == 0 and
                    a.get("stream_phase_lane61_issues") == 0 and
                    a.get("stream_phase_lane62_issues") == 0 and
                    a.get("stream_phase_lane63_issues") == 0 and
                    a.get("stream_phase_lane64_issues") == 0 and
                    a.get("stream_phase_lane65_issues") == 0 and
                    a.get("stream_phase_lane66_issues") == 0 and
                    a.get("stream_phase_lane67_issues") == 0 and
                    a.get("stream_phase_lane68_issues") == 0 and
                    a.get("stream_phase_lane69_issues") == 0 and
                    a.get("stream_phase_lane70_issues") == 0 and
                    a.get("stream_phase_lane71_issues") == 0 and
                    a.get("stream_phase_lane72_issues") == 0 and
                    a.get("stream_phase_lane73_issues") == 0 and
                    a.get("stream_phase_lane74_issues") == 0 and
                    a.get("multi_stream") is True and
                    a.get("dual_stream") is True and
                    a.get("phase_aware") is True,
                    "decode.prefetch tuned adaptive epoch / dual-stream phase-aware counter mismatch")
    hb = rec.get("h2d_bytes")
    if not isinstance(hb, dict):
        errs.append("h2d_bytes block missing")
    else:
        for arm in ("resident", "staged", "cached", "prefetch"):
            got = hb.get(arm)
            if not isinstance(got, dict):
                errs.append(f"h2d_bytes.{arm} missing")
                continue
            req(got == exp_h2d[arm], f"h2d_bytes.{arm} mismatch: {got} != {exp_h2d[arm]}")
    cblk = rec.get("cache")
    if not isinstance(cblk, dict):
        errs.append("cache block missing")
    else:
        req(cblk.get("ok") is True, "cache.ok must be true")
        req(cblk.get("max_slots") == CACHE_CONFIG["max_slots"] and
            cblk.get("slot_bytes") == CACHE_CONFIG["slot_bytes"] and
            cblk.get("max_cache_bytes") == CACHE_CONFIG["max_cache_bytes"] and
            cblk.get("policy") == CACHE_CONFIG["policy"], "cache config mismatch")
        req(cblk.get("decode_hits") == 448 and cblk.get("decode_misses") == 64 and
            cblk.get("decode_evictions") == 61 and cblk.get("decode_lookups") == 512,
            "cache aggregate decode counters mismatch")
        req(cblk.get("used_bytes_max") == CACHE_CONFIG["max_cache_bytes"] and
            isinstance(cblk.get("used_bytes_max"), int) and
            cblk.get("used_bytes_max") <= cblk.get("max_cache_bytes", -1),
            "cache used_bytes_max mismatch/bound (cap-3)")
    pcblk = rec.get("prefetch_cache")
    if not isinstance(pcblk, dict):
        errs.append("prefetch_cache block missing")
    else:
        req(pcblk.get("ok") is True, "prefetch_cache.ok must be true")
        req(pcblk.get("max_slots") == PREFETCH_CONFIG["max_slots"] and
            pcblk.get("slot_bytes") == PREFETCH_CONFIG["slot_bytes"] and
            pcblk.get("max_cache_bytes") == PREFETCH_CONFIG["max_cache_bytes"] and
            pcblk.get("policy") == PREFETCH_CONFIG["policy"] and
            pcblk.get("initial_lookahead") == PREFETCH_CONFIG["initial_lookahead"] and
            pcblk.get("min_lookahead") == PREFETCH_CONFIG["min_lookahead"] and
            pcblk.get("max_lookahead") == PREFETCH_CONFIG["max_lookahead"] and
            pcblk.get("initial_epoch_dispatches") == PREFETCH_CONFIG["initial_epoch_dispatches"] and
            pcblk.get("min_epoch_dispatches") == PREFETCH_CONFIG["min_epoch_dispatches"] and
            pcblk.get("max_epoch_dispatches") == PREFETCH_CONFIG["max_epoch_dispatches"] and
            pcblk.get("adaptive_epoch_dispatches") == PREFETCH_CONFIG["adaptive_epoch_dispatches"] and
            pcblk.get("final_epoch_dispatches") == PREFETCH_CONFIG["decode_final_epoch_dispatches"] and
            pcblk.get("final_lookahead") == PREFETCH_CONFIG["decode_final_lookahead"] and
            pcblk.get("phase_len") == PREFETCH_CONFIG["phase_len"] and
            pcblk.get("phase_boundary_window") == PREFETCH_CONFIG["phase_boundary_window"] and
            pcblk.get("stream_priming") is True and
            pcblk.get("hitpath") == PREFETCH_CONFIG["hitpath"] and
            pcblk.get("prefetch_stream") is True and
            pcblk.get("multi_stream") is True and
            pcblk.get("dual_stream") is True and
            pcblk.get("phase_aware") is True and
            pcblk.get("prefetch_streams") == 75, "prefetch_cache multi-stream phase-aware tuned config mismatch")
        req(pcblk.get("decode_hits") == 512 and pcblk.get("decode_misses") == 0 and
            pcblk.get("decode_evictions") == 61 and pcblk.get("decode_lookups") == 512 and
            pcblk.get("decode_prefetches") == 64 and pcblk.get("decode_prefetch_hits") == 64,
            "prefetch_cache aggregate decode counters mismatch")
        req(pcblk.get("adaptive_switches") == PREFETCH_CONFIG["decode_adaptive_switches"] and
            pcblk.get("epoch_switches") == PREFETCH_CONFIG["decode_epoch_switches"] and
            pcblk.get("decode_prefetch_issues_d1") == PREFETCH_CONFIG["decode_prefetch_issues_d1"] and
            pcblk.get("decode_prefetch_issues_d2") == PREFETCH_CONFIG["decode_prefetch_issues_d2"] and
            pcblk.get("decode_prefetch_issues_d3") == PREFETCH_CONFIG["decode_prefetch_issues_d3"] and
            pcblk.get("decode_stream_prime_issues") == PREFETCH_CONFIG["decode_stream_prime_issues"] and
            pcblk.get("decode_phase_boundary_issues") == PREFETCH_CONFIG["decode_phase_boundary_issues"] and
            pcblk.get("decode_stream_primary_issues") == PREFETCH_CONFIG["decode_stream_primary_issues"] and
            pcblk.get("decode_stream_phase_issues") == PREFETCH_CONFIG["decode_stream_phase_issues"] and
            pcblk.get("decode_stream_phase_lane1_issues") == PREFETCH_CONFIG["decode_stream_phase_lane1_issues"] and
            pcblk.get("decode_stream_phase_lane2_issues") == PREFETCH_CONFIG["decode_stream_phase_lane2_issues"] and
            pcblk.get("decode_stream_phase_lane3_issues") == PREFETCH_CONFIG["decode_stream_phase_lane3_issues"] and
            pcblk.get("decode_stream_phase_lane4_issues") == PREFETCH_CONFIG["decode_stream_phase_lane4_issues"] and
            pcblk.get("decode_stream_phase_lane5_issues") == PREFETCH_CONFIG["decode_stream_phase_lane5_issues"] and
            pcblk.get("decode_stream_phase_lane6_issues") == PREFETCH_CONFIG["decode_stream_phase_lane6_issues"] and
            pcblk.get("decode_stream_phase_lane7_issues") == PREFETCH_CONFIG["decode_stream_phase_lane7_issues"] and
            pcblk.get("decode_stream_phase_lane8_issues") == PREFETCH_CONFIG["decode_stream_phase_lane8_issues"] and
            pcblk.get("decode_stream_phase_lane9_issues") == PREFETCH_CONFIG["decode_stream_phase_lane9_issues"] and
            pcblk.get("decode_stream_phase_lane10_issues") == PREFETCH_CONFIG["decode_stream_phase_lane10_issues"] and
            pcblk.get("decode_stream_phase_lane11_issues") == PREFETCH_CONFIG["decode_stream_phase_lane11_issues"] and
            pcblk.get("decode_stream_phase_lane12_issues") == PREFETCH_CONFIG["decode_stream_phase_lane12_issues"] and
            pcblk.get("decode_stream_phase_lane13_issues") == PREFETCH_CONFIG["decode_stream_phase_lane13_issues"] and
            pcblk.get("decode_stream_phase_lane14_issues") == PREFETCH_CONFIG["decode_stream_phase_lane14_issues"] and
            pcblk.get("decode_stream_phase_lane15_issues") == PREFETCH_CONFIG["decode_stream_phase_lane15_issues"] and
            pcblk.get("decode_stream_phase_lane16_issues") == PREFETCH_CONFIG["decode_stream_phase_lane16_issues"] and
            pcblk.get("decode_stream_phase_lane17_issues") == PREFETCH_CONFIG["decode_stream_phase_lane17_issues"] and
            pcblk.get("decode_stream_phase_lane18_issues") == PREFETCH_CONFIG["decode_stream_phase_lane18_issues"] and
            pcblk.get("decode_stream_phase_lane19_issues") == PREFETCH_CONFIG["decode_stream_phase_lane19_issues"] and
            pcblk.get("decode_stream_phase_lane20_issues") == PREFETCH_CONFIG["decode_stream_phase_lane20_issues"] and
            pcblk.get("decode_stream_phase_lane21_issues") == PREFETCH_CONFIG["decode_stream_phase_lane21_issues"] and
            pcblk.get("decode_stream_phase_lane22_issues") == PREFETCH_CONFIG["decode_stream_phase_lane22_issues"] and
            pcblk.get("decode_stream_phase_lane23_issues") == PREFETCH_CONFIG["decode_stream_phase_lane23_issues"] and
            pcblk.get("decode_stream_phase_lane24_issues") == PREFETCH_CONFIG["decode_stream_phase_lane24_issues"] and
            pcblk.get("decode_stream_phase_lane25_issues") == PREFETCH_CONFIG["decode_stream_phase_lane25_issues"] and
            pcblk.get("decode_stream_phase_lane26_issues") == PREFETCH_CONFIG["decode_stream_phase_lane26_issues"] and
            pcblk.get("decode_stream_phase_lane27_issues") == PREFETCH_CONFIG["decode_stream_phase_lane27_issues"] and
            pcblk.get("decode_stream_phase_lane28_issues") == PREFETCH_CONFIG["decode_stream_phase_lane28_issues"] and
            pcblk.get("decode_stream_phase_lane29_issues") == PREFETCH_CONFIG["decode_stream_phase_lane29_issues"] and
            pcblk.get("decode_stream_phase_lane30_issues") == PREFETCH_CONFIG["decode_stream_phase_lane30_issues"] and
            pcblk.get("decode_stream_phase_lane31_issues") == PREFETCH_CONFIG["decode_stream_phase_lane31_issues"] and
            pcblk.get("decode_stream_phase_lane32_issues") == PREFETCH_CONFIG["decode_stream_phase_lane32_issues"] and
            pcblk.get("decode_stream_phase_lane33_issues") == PREFETCH_CONFIG["decode_stream_phase_lane33_issues"] and
            pcblk.get("decode_stream_phase_lane34_issues") == PREFETCH_CONFIG["decode_stream_phase_lane34_issues"] and
            pcblk.get("decode_stream_phase_lane35_issues") == PREFETCH_CONFIG["decode_stream_phase_lane35_issues"] and
            pcblk.get("decode_stream_phase_lane36_issues") == PREFETCH_CONFIG["decode_stream_phase_lane36_issues"] and
            pcblk.get("decode_stream_phase_lane37_issues") == PREFETCH_CONFIG["decode_stream_phase_lane37_issues"] and
            pcblk.get("decode_stream_phase_lane38_issues") == PREFETCH_CONFIG["decode_stream_phase_lane38_issues"] and
            pcblk.get("decode_stream_phase_lane39_issues") == PREFETCH_CONFIG["decode_stream_phase_lane39_issues"] and
            pcblk.get("decode_stream_phase_lane40_issues") == PREFETCH_CONFIG["decode_stream_phase_lane40_issues"] and
            pcblk.get("decode_stream_phase_lane41_issues") == PREFETCH_CONFIG["decode_stream_phase_lane41_issues"] and
            pcblk.get("decode_stream_phase_lane42_issues") == PREFETCH_CONFIG["decode_stream_phase_lane42_issues"] and
            pcblk.get("decode_stream_phase_lane43_issues") == PREFETCH_CONFIG["decode_stream_phase_lane43_issues"] and
            pcblk.get("decode_stream_phase_lane44_issues") == PREFETCH_CONFIG["decode_stream_phase_lane44_issues"] and
            pcblk.get("decode_stream_phase_lane45_issues") == PREFETCH_CONFIG["decode_stream_phase_lane45_issues"] and
            pcblk.get("decode_stream_phase_lane46_issues") == PREFETCH_CONFIG["decode_stream_phase_lane46_issues"] and
            pcblk.get("decode_stream_phase_lane47_issues") == PREFETCH_CONFIG["decode_stream_phase_lane47_issues"] and
            pcblk.get("decode_stream_phase_lane48_issues") == PREFETCH_CONFIG["decode_stream_phase_lane48_issues"] and
            pcblk.get("decode_stream_phase_lane49_issues") == PREFETCH_CONFIG["decode_stream_phase_lane49_issues"] and
            pcblk.get("decode_stream_phase_lane50_issues") == PREFETCH_CONFIG["decode_stream_phase_lane50_issues"] and
            pcblk.get("decode_stream_phase_lane51_issues") == PREFETCH_CONFIG["decode_stream_phase_lane51_issues"] and
            pcblk.get("decode_stream_phase_lane52_issues") == PREFETCH_CONFIG["decode_stream_phase_lane52_issues"] and
            pcblk.get("decode_stream_phase_lane53_issues") == PREFETCH_CONFIG["decode_stream_phase_lane53_issues"] and
            pcblk.get("decode_stream_phase_lane54_issues") == PREFETCH_CONFIG["decode_stream_phase_lane54_issues"] and
            pcblk.get("decode_stream_phase_lane55_issues") == PREFETCH_CONFIG["decode_stream_phase_lane55_issues"] and
            pcblk.get("decode_stream_phase_lane56_issues") == PREFETCH_CONFIG["decode_stream_phase_lane56_issues"] and
            pcblk.get("decode_stream_phase_lane57_issues") == PREFETCH_CONFIG["decode_stream_phase_lane57_issues"] and
            pcblk.get("decode_stream_phase_lane58_issues") == PREFETCH_CONFIG["decode_stream_phase_lane58_issues"] and
            pcblk.get("decode_stream_phase_lane59_issues") == PREFETCH_CONFIG["decode_stream_phase_lane59_issues"] and
            pcblk.get("decode_stream_phase_lane60_issues") == PREFETCH_CONFIG["decode_stream_phase_lane60_issues"] and
            pcblk.get("decode_stream_phase_lane61_issues") == PREFETCH_CONFIG["decode_stream_phase_lane61_issues"] and
            pcblk.get("decode_stream_phase_lane62_issues") == PREFETCH_CONFIG["decode_stream_phase_lane62_issues"] and
            pcblk.get("decode_stream_phase_lane63_issues") == PREFETCH_CONFIG["decode_stream_phase_lane63_issues"] and
            pcblk.get("decode_stream_phase_lane64_issues") == PREFETCH_CONFIG["decode_stream_phase_lane64_issues"] and
            pcblk.get("decode_stream_phase_lane65_issues") == PREFETCH_CONFIG["decode_stream_phase_lane65_issues"] and
            pcblk.get("decode_stream_phase_lane66_issues") == PREFETCH_CONFIG["decode_stream_phase_lane66_issues"] and
            pcblk.get("decode_stream_phase_lane67_issues") == PREFETCH_CONFIG["decode_stream_phase_lane67_issues"] and
            pcblk.get("decode_stream_phase_lane68_issues") == PREFETCH_CONFIG["decode_stream_phase_lane68_issues"] and
            pcblk.get("decode_stream_phase_lane69_issues") == PREFETCH_CONFIG["decode_stream_phase_lane69_issues"] and
            pcblk.get("decode_stream_phase_lane70_issues") == PREFETCH_CONFIG["decode_stream_phase_lane70_issues"] and
            pcblk.get("decode_stream_phase_lane71_issues") == PREFETCH_CONFIG["decode_stream_phase_lane71_issues"] and
            pcblk.get("decode_stream_phase_lane72_issues") == PREFETCH_CONFIG["decode_stream_phase_lane72_issues"] and
            pcblk.get("decode_stream_phase_lane73_issues") == PREFETCH_CONFIG["decode_stream_phase_lane73_issues"] and
            pcblk.get("decode_stream_phase_lane74_issues") == PREFETCH_CONFIG["decode_stream_phase_lane74_issues"],
            "prefetch_cache multi-stream phase-aware tuned/adaptive counters mismatch")
        req(pcblk.get("decode_h2d_bytes") == PREFETCH_CONFIG["decode_h2d_bytes"] and
            pcblk.get("h2d_bytes_exact") is True,
            "prefetch_cache h2d bytes mismatch/not exact deterministic total")
        req(pcblk.get("used_bytes_max") == PREFETCH_CONFIG["max_cache_bytes"] and
            isinstance(pcblk.get("used_bytes_max"), int) and
            pcblk.get("used_bytes_max") <= pcblk.get("max_cache_bytes", -1),
            "prefetch_cache used_bytes_max mismatch/bound (cap-3)")
    try:
        dc_c = float(rec["decode"]["cached"]["decode_tok_s"])
        dc_s = float(rec["decode"]["staged"]["decode_tok_s"])
        dc_p = float(rec["decode"]["prefetch"]["decode_tok_s"])
        req(dc_c >= dc_s, f"cache decode {dc_c} slower than staged baseline {dc_s}")
        req(dc_p >= dc_s, f"prefetch decode {dc_p} slower than staged baseline {dc_s}")
        cmp_blk = rec.get("comparison")
        if not isinstance(cmp_blk, dict):
            errs.append("comparison block missing")
        else:
            req(cmp_blk.get("cache_decode_not_slower") is True and
                cmp_blk.get("prefetch_decode_not_slower_than_staged") is True and
                cmp_blk.get("ok") is True, "comparison block flags mismatch")
    except (KeyError, TypeError, ValueError) as e:
        errs.append(f"comparison metrics missing: {e}")
    return (not errs), "; ".join(errs)


def validate_gate_receipt_obj(rec, check_prereg: bool = False) -> tuple[bool, str]:
    errs = []
    def req(c, m):
        if not c:
            errs.append(m)
    req(isinstance(rec, dict), "receipt must be JSON object")
    if not isinstance(rec, dict):
        return False, "receipt must be JSON object"
    req(rec.get("ok") is True, "ok must be true")
    req(rec.get("gate") == EXPECTED_GATE, f"gate must be {EXPECTED_GATE}")
    req(rec.get("mode") == "MEASURE", "mode must be MEASURE")
    req(_hex64(rec.get("pack_sha256")), "pack_sha256 missing/invalid")
    fx = rec.get("fixture")
    if not isinstance(fx, dict):
        errs.append("fixture block missing")
    else:
        req(_hex64(fx.get("sha256")), "fixture.sha256 missing/invalid")
        req(fx.get("sha256") == rec.get("pack_sha256"), "fixture.sha256 != pack_sha256")
        req(_int_pos(fx.get("bytes")), "fixture.bytes must be > 0")
        req(fx.get("deterministic") is True, "fixture.deterministic must be true")
        req(fx.get("family") == "qwen4exp", "fixture.family must be qwen4exp")
        req(fx.get("real_w1_blobs") is True, "fixture.real_w1_blobs must be true")
        req(fx.get("real_source_verified") is True, "fixture.real_source_verified must be true")
        req(fx.get("mock_source") is False, "fixture.mock_source must be false for gate")
        req(fx.get("no_downloads") is True, "fixture.no_downloads must be true")
        req(fx.get("source_pack_sha256") == EXPECTED_SOURCE_PACK_SHA256,
            "fixture.source_pack_sha256 != frozen real W1 lfm3_q4.exl3pack sha256")
        req(fx.get("source_pack_bytes") == EXPECTED_SOURCE_PACK_BYTES,
            "fixture.source_pack_bytes mismatch")
        req(fx.get("source_selection_sha256") == EXPECTED_SOURCE_SELECTION_SHA256,
            "fixture.source_selection_sha256 != frozen real W1 matrix selection identity")
    mc = rec.get("model_config")
    if not isinstance(mc, dict):
        errs.append("model_config missing")
    else:
        for k, v in EXPECTED_MODEL_CONFIG.items():
            req(mc.get(k) == v, f"model_config.{k} mismatch")
    fc = rec.get("fixed_config")
    if not isinstance(fc, dict):
        errs.append("fixed_config missing")
    else:
        for k, v in FIXED_CONFIG.items():
            req(fc.get(k) == v, f"fixed_config.{k} mismatch")
    eb = rec.get("expert_blobs")
    req(eb == EXPECTED_BLOBS, "expert_blobs mismatch vs frozen manifest")

    # parity block (from isolated-independent parity phase)
    par = rec.get("parity")
    if not isinstance(par, dict):
        errs.append("parity block missing")
    else:
        pok, perr = validate_parity_receipt_obj({
            "ok": par.get("ok"), "mode": "parity",
            "setup_s": par.get("setup_s"), "threads": par.get("threads"),
            "mixed_family_guards": rec.get("mixed_family_guards"),
            "parity": par.get("parity_block") if isinstance(par.get("parity_block"), dict) else par,
            "expert_blobs": eb,
            "negctls": {"ok": (par.get("negctls") or {}).get("ok"),
                        "cases": (par.get("negctls") or {}).get("cases")},
        })
        req(pok, f"parity block invalid: {perr}")

    meas = rec.get("measure")
    if not isinstance(meas, dict):
        errs.append("measure block missing")
    else:
        req("prefill" not in meas, "decode-only measure must not carry prefill perf block")
        mok, merr = validate_measure_receipt_obj({
            "ok": meas.get("ok"), "mode": "measure", "setup_s": meas.get("setup_s"),
            "threads": meas.get("threads"), "mixed_family_guards": rec.get("mixed_family_guards"),
            "pass_class": meas.get("pass_class"),
            "load_s": meas.get("load_s"), "decode": meas.get("decode"),
            "h2d_bytes": meas.get("h2d_bytes"), "expert_blobs": eb,
            "cache": meas.get("cache"), "prefetch_cache": meas.get("prefetch_cache"),
            "comparison": meas.get("comparison"),
        })
        req(mok, f"measure block invalid: {merr}")
    # mixed_family_guards top-level complete (incl. attach-time v8 policy booleans)
    mg = rec.get("mixed_family_guards")
    mg_ok, mg_err = validate_mixed_family_guards_obj(mg, "mixed_family_guards")
    if not mg_ok:
        errs.append(mg_err)

    nc = rec.get("fail_closed_negctls")
    if not isinstance(nc, dict):
        errs.append("fail_closed_negctls missing")
    else:
        req(nc.get("ok") is True, "fail_closed_negctls.ok must be true")
        req(nc.get("all_rc1") is True, "fail_closed_negctls.all_rc1 must be true")
        rt, pl = nc.get("runtime"), nc.get("planted")
        req(isinstance(rt, list) and len(rt) == len(RUNTIME_NEGCTLS) and
            all(isinstance(x, dict) and x.get("ok") is True and x.get("name") in RUNTIME_NEGCTLS for x in rt),
            "runtime negctls invalid")
        req(isinstance(rt, list) and {x.get("name") for x in rt if isinstance(x, dict)} == set(RUNTIME_NEGCTLS),
            "runtime negctl names incomplete")
        req(isinstance(pl, list) and len(pl) == len(PLANTED_NEGCTLS) and
            all(isinstance(x, dict) and x.get("rc") == 1 and x.get("ok") is True and
                x.get("name") in PLANTED_NEGCTLS for x in pl), "planted negctls not all rc=1/named")
        req(isinstance(pl, list) and {x.get("name") for x in pl if isinstance(x, dict)} == set(PLANTED_NEGCTLS),
            "planted negctl names incomplete")
    sw = rec.get("switches")
    req(isinstance(sw, dict) and sw.get("pass") is True and sw.get("registered") == 852 and
        sw.get("ceiling") == 852, "switches must be pass true/852/852")
    dc = rec.get("doc_citations")
    req(isinstance(dc, dict) and dc.get("pass") is True, "doc_citations.pass must be true")
    pv = rec.get("prevalidation")
    if not isinstance(pv, dict):
        errs.append("prevalidation missing")
    else:
        req(pv.get("ok") is True, "prevalidation.ok must be true")
        req(pv.get("admission_ready") is True, "prevalidation.admission_ready must be true")
        req(pv.get("compile_mode") == "full_compile", "prevalidation.compile_mode must be full_compile")
        req(pv.get("script_sha256") == (sha256_file(HERE / "exl3_expert_offload_decode_cache_prefetch_r87_prereg.py")
                                        if (HERE / "exl3_expert_offload_decode_cache_prefetch_r87_prereg.py").is_file() else None),
            "prevalidation.script_sha256 != live driver sha256")
        req(pv.get("prereg_sha256") == (sha256_file(PREREG) if PREREG.is_file() else None),
            "prevalidation.prereg_sha256 != live PREREG sha256")
        si = pv.get("source_identity")
        if not isinstance(si, dict):
            errs.append("prevalidation.source_identity missing")
        else:
            req(set(si.keys()) == set(BASELINE_FILES), "prevalidation.source_identity key set mismatch")
            for rel in BASELINE_FILES:
                req(si.get(rel) == (sha256_file(ROOT / rel) if (ROOT / rel).is_file() else None),
                    f"source_identity stale/missing: {rel}")
        bins = pv.get("binaries")
        if not isinstance(bins, dict):
            errs.append("prevalidation.binaries missing")
        else:
            req(set(bins.keys()) == set(EXPECTED_BINARIES), "prevalidation.binaries key set mismatch")
            for b in EXPECTED_BINARIES:
                req(_hex64(bins.get(b)), f"prevalidation.binaries hash invalid: {b}")
        hc = pv.get("hipcc_compile_only")
        if not isinstance(hc, dict):
            errs.append("prevalidation.hipcc_compile_only missing")
        else:
            req(hc.get("ok") is True, "hipcc_compile_only.ok must be true")
            req(hc.get("probe_sha256") == (sha256_file(HERE / "exl3_expert_offload_decode_cache_prefetch_r87_probe.cu")
                                           if (HERE / "exl3_expert_offload_decode_cache_prefetch_r87_probe.cu").is_file() else None),
                "hipcc_compile_only.probe_sha256 != live .cu probe sha256")
            req(isinstance(hc.get("kit"), str) and bool(hc.get("kit")), "hipcc_compile_only.kit missing")
            req(hc.get("offload_arch") == "gfx1151", "hipcc_compile_only.offload_arch must be gfx1151")
            req(hc.get("mode") == "compile_only_fsyntax_only",
                "hipcc_compile_only.mode must be compile_only_fsyntax_only")
        sdk = pv.get("sdk_fields")
        if not isinstance(sdk, dict):
            errs.append("prevalidation.sdk_fields missing")
        else:
            req(bool(sdk.get("sdk_root")) and bool(sdk.get("hipcc")) and bool(sdk.get("hipcc_version")),
                "sdk_fields sdk_root/hipcc/hipcc_version missing")
            req(bool(sdk.get("libhipblas_soname")) and bool(sdk.get("libhipblas_realpath")),
                "sdk_fields libhipblas identity missing")
            req(sdk.get("source_prep_root_consistent") is True,
                "sdk_fields.source_prep_root_consistent must be true")
            nr = sdk.get("negctl_runtime_resolved_libhipblas") or {}
            req(isinstance(nr, dict) and nr.get("ok") is True, "sdk_fields libhipblas negctl not ok")
            req(nr.get("under_sdk_root") is True and nr.get("not_under_opt_rocm") is True and
                nr.get("soname_matches") is True,
                "sdk_fields libhipblas negctl root/opt/soname flags invalid")
    gg = rec.get("gpu_gate_receipt")
    if not isinstance(gg, dict):
        errs.append("gpu_gate_receipt missing")
    else:
        req(gg.get("exit_code") == 0, "gpu_gate_receipt.exit_code must be 0")
        req(isinstance(gg.get("samples_n"), int) and not isinstance(gg.get("samples_n"), bool) and
            gg.get("samples_n", 0) >= 1, "gpu_gate_receipt.samples_n must be >= 1")
        req(_num(gg.get("psi_mem_avg10_max")) and 0.0 <= float(gg["psi_mem_avg10_max"]) <= PSI_ABORT,
            "gpu_gate_receipt.psi_mem_avg10_max invalid")
        req(_num(gg.get("mem_available_min_gib")) and float(gg["mem_available_min_gib"]) >= MEM_ABORT_GIB,
            "gpu_gate_receipt.mem_available_min_gib invalid")
        gb = gg.get("gpu_busy_pct") or {}
        mean = gb.get("mean") if isinstance(gb, dict) else None
        req(_num(mean) and float(mean) >= GPU_FLOOR_PCT,
            f"gpu_gate_receipt.gpu_busy_pct.mean {mean!r} < floor {GPU_FLOOR_PCT}")
        ar = gg.get("gpu_active_ratio")
        req(_num(ar) and float(ar) >= GPU_ACTIVE_RATIO_MIN,
            f"gpu_gate_receipt.gpu_active_ratio {ar!r} < {GPU_ACTIVE_RATIO_MIN}")
        flags = gg.get("flags") or []
        req(isinstance(flags, list) and "LOW_GPU_UTIL" not in flags and "NO_GPU_SENSOR" not in flags and
            "LOW_GPU_ACTIVE_RATIO" not in flags, "gpu_gate_receipt bad flags")
    req(rec.get("isolation_verified") is True, "isolation_verified must be true")
    iso = rec.get("isolation")
    if not isinstance(iso, dict):
        errs.append("isolation block missing")
    else:
        req(iso.get("driver_owned") is True and iso.get("phase_scope") == "measure_only",
            "isolation driver_owned/phase_scope invalid")
        for k in ("isolation_verified", "cleanup_verified", "hud_paused", "hud_restored", "targets_clear"):
            req(iso.get(k) is True, f"isolation {k} must be true")
        for k in ("enter_rc", "status_rc", "hud_stop_rc", "exit_rc", "hud_start_rc"):
            req(iso.get(k) == 0, f"isolation {k} must be 0: {iso.get(k)!r}")
        req(isinstance(iso.get("stopped_services"), list), "isolation stopped_services invalid")
        psi_iso = iso.get("psi_max")
        req(_num(psi_iso) and 0.0 <= float(psi_iso) <= PSI_ABORT, "isolation psi_max outside 0..5")
        req(bool(iso.get("window_ack")), "isolation window_ack missing")
        req(bool(iso.get("utc")), "isolation utc missing")
    req(rec.get("outer_gpu_gate_receipt") == f"{EXPECTED_GATE}--driver-all.json",
        "outer_gpu_gate_receipt name mismatch")
    req(rec.get("outer_gpu_gate_receipt_role") ==
        "non_measured_outer_wrapper_build_plus_measure_not_floor_gated",
        "outer_gpu_gate_receipt_role mismatch")
    if check_prereg:
        pm = parse_prereg_frozen_hashes(PREREG)
        actual = {rel: (sha256_file(ROOT / rel) if (ROOT / rel).is_file() else None) for rel in BASELINE_FILES}
        ok, berrs = validate_baseline_hashes(pm, actual)
        req(ok, "; ".join(berrs))
    return (not errs), "; ".join(errs)


# ------------------------------------------------------------------------------------------------
def dry_run_plan(pack: pathlib.Path | None = None) -> dict:
    plan = {
        "gate": EXPECTED_GATE, "phase": "dry-run",
        "prereg": {"path": str(PREREG), "present": PREREG.is_file()},
        "thresholds": dict(THRESHOLDS),
        "expected_fixture": {"mock_fixture_sha256": EXPECTED_MOCK_FIXTURE_SHA256,
                             "mock_fixture_bytes": EXPECTED_MOCK_FIXTURE_BYTES,
                             "real_source_pack_sha256": EXPECTED_SOURCE_PACK_SHA256,
                             "real_source_pack_bytes": EXPECTED_SOURCE_PACK_BYTES,
                             "source_selection_sha256": EXPECTED_SOURCE_SELECTION_SHA256,
                             "model_config": dict(EXPECTED_MODEL_CONFIG)},
        "fixed_config": dict(FIXED_CONFIG),
        "expected_blobs": EXPECTED_BLOBS,
        "expected_h2d_bytes": expected_h2d_bytes(EXPECTED_BLOBS),
        "cache_config": dict(CACHE_CONFIG),
        "prefetch_config": dict(PREFETCH_CONFIG),
        "runtime_negctls": list(RUNTIME_NEGCTLS),
        "planted_negctls": list(PLANTED_NEGCTLS),
        "expected_binaries": list(EXPECTED_BINARIES),
        "baseline_files": list(BASELINE_FILES),
        "arms": ["resident", "staged", "cached", "prefetch"],
        "upstream_refs": ["vcruz305/exllamav3-amd README.strix-halo.md @e00ee9e2a (MIT)",
                          "turboderp-org/exllamav3 master @4a6d9e225 (MIT)",
                          "CarouselAether/rocm_exl3 (commit unresolved locally; pending PA GO; no source copied)"],
        "real_w1_blobs": True, "no_downloads": True,
        "commands": {
            "fixture": "python3 tools/exl3_expert_offload_decode_cache_prefetch_r87.py --phase fixture --out <pack.exl3pack>",
            "select": "python3 tools/exl3_expert_offload_decode_cache_prefetch_r87.py --phase select --pack <pack.exl3pack> --out <subset.json>",
            "parity": "python3 tools/exl3_expert_offload_decode_cache_prefetch_r87.py --phase parity --pack <pack> --probe <probe-bin> --workdir <work> --gate-out <gate-out>",
            "measure": "python3 tools/exl3_expert_offload_decode_cache_prefetch_r87.py --phase measure --pack <pack> --probe <probe-bin> --workdir <work> --receipt <measure.json>",
            "gate": "python3 tools/exl3_expert_offload_decode_cache_prefetch_r87.py --phase gate --receipt <aggregate.json>",
            "driver": "python3 tools/exl3_expert_offload_decode_cache_prefetch_r87_prereg.py --window-ack <GO-id> --stage all --gate-out <gate-out>",
        },
    }
    pm = parse_prereg_frozen_hashes(PREREG)
    actual = {rel: (sha256_file(ROOT / rel) if (ROOT / rel).is_file() else None) for rel in BASELINE_FILES}
    ok, berrs = validate_baseline_hashes(pm, actual) if pm else (False, ["PREREG missing/unparsed"])
    plan["prereg"]["frozen_hashes_ok"] = ok
    plan["prereg"]["frozen_hashes_errs"] = berrs
    if pack is not None and pack.is_file():
        try:
            sub = select_subset(pack)
            sub2 = select_subset(pack)
            plan["selection_probe"] = {
                "ok": sub == {**sub2, "utc": sub.get("utc")} and
                      sub["pack_sha256"] == EXPECTED_MOCK_FIXTURE_SHA256 and
                      len(sub["expert_blobs"]) == 4 and sub["uniform_layout"] is True,
                "pack": str(pack), "pack_sha256": sub["pack_sha256"],
                "family": sub["family"], "uniform_layout": sub["uniform_layout"],
                "expert_blobs": sub["expert_blobs"], "expected_h2d_bytes": sub["expected_h2d_bytes"],
            }
        except Exception as e:
            plan["selection_probe"] = {"ok": False, "error": str(e)}
    return plan


# ------------------------------------------------------------------------------------------------
def phase_fixture(a) -> int:
    out = pathlib.Path(a.out or (pathlib.Path(a.workdir or ".") / "qfn_attach_fixture.exl3pack"))
    out.parent.mkdir(parents=True, exist_ok=True)
    mock = bool(getattr(a, "mock_source", False))
    info = make_fixture(out, mock_source=mock)
    qsum = Q.validate_qfn_pack(out)
    if mock:
        ok = info["sha256"] == EXPECTED_MOCK_FIXTURE_SHA256 and info["bytes"] == EXPECTED_MOCK_FIXTURE_BYTES
    else:
        ok = bool(info["real_source_verified"] is True and info["mock_source"] is False and
                  info["source_pack_sha256"] == EXPECTED_SOURCE_PACK_SHA256 and
                  info["source_selection_sha256"] == EXPECTED_SOURCE_SELECTION_SHA256)
    rec = {"ok": ok, "phase": "fixture", **{k: v for k, v in info.items() if k not in ("config", "real_matrices_mapped")},
           "qfn_validation": qsum["validation"], "family": qsum["family"],
           "expert_layers": qsum["expert_layers"], "experts": qsum["experts"],
           "real_w1_blobs": not mock, "no_downloads": True,
           "source_matrix_count": len(info["real_matrices_mapped"])}
    print(json.dumps(rec, sort_keys=True))
    return 0 if rec["ok"] else 1


def phase_select(a) -> int:
    rec = {"kind": "exl3_expert_offload_decode_cache_prefetch_r87_select", "gate": EXPECTED_GATE, "ok": False, "utc": now_z()}
    try:
        pack = pathlib.Path(a.pack) if a.pack else None
        if pack is None:
            raise X.PackError("--pack required")
        sub = select_subset(pack)
        rec.update({"ok": bool(sub["uniform_layout"] is True and len(sub["expert_blobs"]) == 4), **sub})
    except Exception as e:
        rec["error"] = str(e)
    if a.out:
        p = pathlib.Path(a.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(rec, indent=1, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps(rec, sort_keys=True))
    return 0 if rec["ok"] else 1


def _run_probe(probe, mode, pack, workdir, receipt, timeout=900):
    cmd = [str(probe), "--mode", mode, "--pack", str(pack), "--workdir", str(workdir),
           "--receipt", str(receipt)]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    return p.returncode, (p.stdout or "") + (p.stderr or ""), cmd


def phase_parity(a) -> int:
    gate_out = pathlib.Path(a.gate_out or a.workdir or ".")
    gate_out.mkdir(parents=True, exist_ok=True)
    receipt_path = pathlib.Path(a.receipt) if a.receipt else gate_out / "exl3_expert_offload_decode_cache_prefetch_r87_parity.json"
    rec = {"kind": "exl3_expert_offload_decode_cache_prefetch_r87_parity", "gate": EXPECTED_GATE, "ok": False, "utc": now_z()}
    try:
        pack = pathlib.Path(a.pack)
        sub = select_subset(pack)
        work = pathlib.Path(a.workdir or ".")
        work.mkdir(parents=True, exist_ok=True)
        probe = pathlib.Path(a.probe)
        if not probe.is_file():
            raise X.PackError(f"probe binary not found: {probe}")
        raw_path = gate_out / "exl3_expert_offload_decode_cache_prefetch_r87_probe_parity_raw.json"
        rc, log, cmd = _run_probe(probe, "parity", pack, work, raw_path, 600)
        (gate_out / "parity_probe.log").write_text(log)
        raw = {}
        try:
            raw = json.loads(raw_path.read_text())
        except Exception:
            raw = {}
        raw["mode"] = "parity"
        if isinstance(raw.get("parity"), dict):
            raw["ok"] = bool(raw.get("ok") is True and raw.get("failed") == 0 and raw.get("error") in ("", None))
        vok, verr = validate_parity_receipt_obj(raw)
        # map probe raw into phase receipt blocks matching aggregate schema
        par_block = dict(raw.get("parity") or {})
        par_block["ok"] = bool(par_block.get("ok") is True and vok)
        rec.update({
            "ok": bool(rc == 0 and raw.get("ok") is True and vok),
            "rc": rc, "probe_rc": rc, "probe_error": raw.get("error", ""),
            "setup_s": raw.get("setup_s"), "threads": raw.get("threads"),
            "model_config": sub["model_config"], "pack_sha256": sub["pack_sha256"],
            "expert_blobs": raw.get("expert_blobs"),
            "mixed_family_guards": raw.get("mixed_family_guards"),
            "parity": {
                "ok": bool(par_block.get("ok") is True),
                "setup_s": raw.get("setup_s"), "threads": raw.get("threads"),
                "negctls": raw.get("negctls"),
                "parity_block": par_block,
                "dequant_max_rel": par_block.get("dequant_max_rel"),
                "gemm_max_rel": par_block.get("gemm_max_rel"),
                "cross_arm_max_rel": par_block.get("cross_arm_max_rel"),
                "cached_max_rel": par_block.get("cached_max_rel"),
                "cache_parity_hits": par_block.get("cache_parity_hits"),
                "cache_parity_misses": par_block.get("cache_parity_misses"),
                "cache_parity_evictions": par_block.get("cache_parity_evictions"),
                "cache_parity_h2d_bytes": par_block.get("cache_parity_h2d_bytes"),
                "cache_eviction_hits": par_block.get("cache_eviction_hits"),
                "cache_eviction_misses": par_block.get("cache_eviction_misses"),
                "cache_eviction_evictions": par_block.get("cache_eviction_evictions"),
                "cache_eviction_h2d_bytes": par_block.get("cache_eviction_h2d_bytes"),
                "cache_exact_hits": par_block.get("cache_exact_hits"),
                "cache_exact_misses": par_block.get("cache_exact_misses"),
                "cache_exact_evictions": par_block.get("cache_exact_evictions"),
                "cache_exact_h2d_bytes": par_block.get("cache_exact_h2d_bytes"),
            },
            "validation_errors": verr,
        })
    except Exception as e:
        rec["error"] = str(e)
        rec["validation_errors"] = str(e)
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.write_text(json.dumps(rec, indent=1, sort_keys=True, allow_nan=False) + "\n")
    print(f"PARITY {'OK' if rec['ok'] else 'FAIL'}: {rec.get('error', '')} {rec.get('validation_errors', '')}")
    return 0 if rec["ok"] else 1


def phase_measure(a) -> int:
    gate_out = pathlib.Path(a.gate_out or a.workdir or ".")
    gate_out.mkdir(parents=True, exist_ok=True)
    receipt_path = pathlib.Path(a.receipt) if a.receipt else gate_out / "exl3_expert_offload_decode_cache_prefetch_r87_measure.json"
    rec = {"kind": "exl3_expert_offload_decode_cache_prefetch_r87_measure", "gate": EXPECTED_GATE, "mode": "MEASURE",
           "ok": False, "utc": now_z()}
    try:
        if a.require_isolated and __import__("os").environ.get("EXL3_OFFLOAD_ISOLATED") != "1":
            raise X.PackError("measure phase requires driver-owned isolation marker EXL3_OFFLOAD_ISOLATED=1")
        pack = pathlib.Path(a.pack)
        sub = select_subset(pack)
        work = pathlib.Path(a.workdir or ".")
        work.mkdir(parents=True, exist_ok=True)
        probe = pathlib.Path(a.probe)
        if not probe.is_file():
            raise X.PackError(f"probe binary not found: {probe}")
        raw_path = gate_out / "exl3_expert_offload_decode_cache_prefetch_r87_probe_measure_raw.json"
        rc, log, cmd = _run_probe(probe, "measure", pack, work, raw_path, 900)
        (gate_out / "measure_probe.log").write_text(log)
        raw = {}
        try:
            raw = json.loads(raw_path.read_text())
        except Exception:
            raw = {}
        raw["mode"] = "measure"
        vok, verr = validate_measure_receipt_obj(raw)
        rec.update({
            "ok": bool(rc == 0 and raw.get("ok") is True and vok),
            "probe_rc": rc, "probe_error": raw.get("error", ""),
            "setup_s": raw.get("setup_s"), "threads": raw.get("threads"),
            "model_config": sub["model_config"], "pack_sha256": sub["pack_sha256"],
            "fixed_config": sub["fixed_config"], "expert_blobs": raw.get("expert_blobs"),
            "mixed_family_guards": raw.get("mixed_family_guards"),
            "pass_class": raw.get("pass_class"),
            "load_s": raw.get("load_s"), "decode": raw.get("decode"),
            "h2d_bytes": raw.get("h2d_bytes"), "cache": raw.get("cache"),
            "prefetch_cache": raw.get("prefetch_cache"),
            "comparison": raw.get("comparison"), "validation_errors": verr,
            "raw_receipt": str(raw_path),
        })
    except Exception as e:
        rec["error"] = str(e)
        rec["validation_errors"] = str(e)
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.write_text(json.dumps(rec, indent=1, sort_keys=True, allow_nan=False) + "\n")
    print(f"MEASURE {'OK' if rec['ok'] else 'FAIL'}: {rec.get('error', '')} {rec.get('validation_errors', '')}")
    return 0 if rec["ok"] else 1


def phase_gate(a) -> int:
    path = pathlib.Path(a.receipt) if a.receipt else pathlib.Path(a.gate_out or ".") / \
        f"{EXPECTED_GATE}-gate-receipt.json"
    try:
        rec = json.loads(path.read_text())
    except Exception as e:
        print(f"GATE FAIL: cannot read receipt {path}: {e}", file=sys.stderr)
        return 1
    ok, msg = validate_gate_receipt_obj(rec, check_prereg=True)
    print(f"GATE {'PASS' if ok else 'FAIL'} receipt={path} {msg}")
    return 0 if ok else 1


def phase_prevalidate(a) -> int:
    import copy
    from test_exl3_expert_offload_decode_cache_prefetch_r87 import good_receipt
    checks = []
    ok_all = True
    def add(name, ok, detail=""):
        nonlocal ok_all
        checks.append({"name": name, "ok": bool(ok), "detail": detail})
        if not ok:
            ok_all = False
    plan = dry_run_plan()
    add("dry_run_plan", plan["gate"] == EXPECTED_GATE and
        plan["thresholds"]["dequant_max_rel"] == 1e-3 and plan["thresholds"]["gemm_max_rel"] == 2e-2 and
        plan["thresholds"]["cross_arm_max_rel"] == 2e-2, "")
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="exl3_offload_prev_"))
    try:
        p1, p2 = tmp / "a.exl3pack", tmp / "b.exl3pack"
        i1 = make_fixture(p1, mock_source=True)
        i2 = make_fixture(p2, mock_source=True)
        qsum = Q.validate_qfn_pack(p1)
        sub = select_subset(p1)
        add("fixture_deterministic", i1["sha256"] == i2["sha256"] == EXPECTED_MOCK_FIXTURE_SHA256 and
            p1.read_bytes() == p2.read_bytes() and qsum["family"] == "qwen4exp" and
            sub["uniform_layout"] is True and len(sub["expert_blobs"]) == 4, f"sha={i1['sha256'][:16]}")
        g = good_receipt()
        gok, gerr = validate_gate_receipt_obj(g, check_prereg=True)
        add("receipt_roundtrip_valid", gok, gerr[:200])
        # boundary values accepted (falsy-zero safe)
        bz = copy.deepcopy(g)
        bz["parity"]["parity_block"]["dequant_max_rel"] = 1e-3
        bz["parity"]["parity_block"]["gemm_max_rel"] = 2e-2
        bz["parity"]["parity_block"]["cross_arm_max_rel"] = 2e-2
        for r in bz["parity"]["parity_block"]["rows_detail"]:
            r["dequant_rel"] = 1e-3
            r["gemm_rel"] = 2e-2
            r["cross_arm_rel"] = 2e-2
        add("receipt_threshold_boundary_valid", validate_gate_receipt_obj(bz)[0])
        z = copy.deepcopy(g)
        z["parity"]["parity_block"]["dequant_max_rel"] = 0.0
        z["parity"]["parity_block"]["gemm_max_rel"] = 0.0
        z["parity"]["parity_block"]["cross_arm_max_rel"] = 0.0
        for r in z["parity"]["parity_block"]["rows_detail"]:
            r["dequant_rel"] = 0.0; r["gemm_rel"] = 0.0; r["cross_arm_rel"] = 0.0
        add("receipt_zero_metrics_valid", validate_gate_receipt_obj(z)[0])
        # regression: measure probe mg lacks v8_* fields; driver must merge/complete from parity fail-closed
        par_mg = copy.deepcopy(g["mixed_family_guards"])
        meas_mg_incomplete = {k: v for k, v in par_mg.items() if not k.startswith("v8_")}
        merged_mg = merge_mixed_family_guards(par_mg, meas_mg_incomplete)
        gm = copy.deepcopy(g)
        gm["mixed_family_guards"] = merged_mg
        add("guard_merge_measure_missing_v8_valid",
            all(merged_mg.get(k) is True for k in ("v8_peer_refusal_empty_uniform", "v8_uniform_open_allowed",
                                                   "v8_sized_open_allowed")) and
            validate_gate_receipt_obj(gm)[0])
        par_mg_missing = {k: v for k, v in meas_mg_incomplete.items()}
        try:
            merge_mixed_family_guards(par_mg_missing, meas_mg_incomplete)
            incomplete_refused = False
        except ValueError:
            incomplete_refused = True
        add("guard_merge_incomplete_fail_closed", incomplete_refused)
        meas_conflict = copy.deepcopy(par_mg)
        meas_conflict["default_profile_allowed"] = False
        try:
            merge_mixed_family_guards(par_mg, meas_conflict)
            conflict_refused = False
        except ValueError:
            conflict_refused = True
        add("guard_merge_conflict_fail_closed", conflict_refused)
        mutations = [
            ("cache_eviction_counter_wrong_refused",
             lambda d: d["measure"]["decode"]["cached"].update(
                 cache_hits=512, cache_misses=0, cache_evictions=0, cache_lookups=512)),
            ("cache_evictions_zero_refused",
             lambda d: d["measure"]["decode"]["cached"].update(
                 cache_hits=448, cache_misses=64, cache_evictions=0, cache_lookups=512)),
            ("prefetch_max_rel_refused", lambda d: d["parity"]["parity_block"].update(prefetch_max_rel=0.0201)),
            ("prefetch_ok_false_refused", lambda d: d["parity"]["parity_block"].update(prefetch_ok=False)),
            ("prefetch_parity_hits_refused", lambda d: d["parity"]["parity_block"].update(prefetch_parity_hits=6)),
            ("prefetch_ev_boundary_false_refused",
             lambda d: d["parity"]["parity_block"].update(prefetch_eviction_boundary_ok=False)),
            ("prefetch_ex_boundary_false_refused",
             lambda d: d["parity"]["parity_block"].update(prefetch_exact_boundary_ok=False)),
            ("prefetch_decode_h2d_refused",
             lambda d: d["measure"]["decode"]["prefetch"].update(h2d_bytes_decode=1)),
            ("prefetch_hit_counter_refused",
             lambda d: d["measure"]["decode"]["prefetch"].update(cache_hits=448)),
            ("prefetch_prefetches_refused",
             lambda d: d["measure"]["decode"]["prefetch"].update(cache_prefetches=62)),
            ("prefetch_cache_config_refused",
             lambda d: d["measure"]["prefetch_cache"].update(max_slots=4)),
            ("prefetch_cache_policy_refused",
             lambda d: d["measure"]["prefetch_cache"].update(policy="adaptive_lookahead_stream_priming_lru")),
            ("prefetch_cache_h2d_exact_false",
             lambda d: d["measure"]["prefetch_cache"].update(h2d_bytes_exact=False)),
            ("prefetch_cache_used_bytes_refused",
             lambda d: d["measure"]["prefetch_cache"].update(used_bytes_max=25264129)),
            ("prefetch_slower_than_staged_refused",
             lambda d: d["measure"]["decode"]["prefetch"].update(decode_tok_s=1.0)),
            ("prefetch_comparison_false_refused",
             lambda d: d["measure"]["comparison"].update(prefetch_decode_not_slower_than_staged=False)),
            ("prefetch_old_r8_policy_refused",
             lambda d: d["measure"]["prefetch_cache"].update(policy="lookahead2_deterministic_prefetch_window_lru")),
            ("prefetch_initial_lookahead_refused",
             lambda d: d["measure"]["prefetch_cache"].update(initial_lookahead=1)),
            ("prefetch_min_lookahead_refused",
             lambda d: d["measure"]["prefetch_cache"].update(min_lookahead=0)),
            ("prefetch_max_lookahead_refused",
             lambda d: d["measure"]["prefetch_cache"].update(max_lookahead=2)),
            ("prefetch_adaptive_epoch_refused",
             lambda d: d["measure"]["prefetch_cache"].update(adaptive_epoch_dispatches=4)),
            ("prefetch_epoch_switches_refused",
             lambda d: d["measure"]["prefetch_cache"].update(epoch_switches=0)),
            ("prefetch_final_epoch_refused",
             lambda d: d["measure"]["prefetch_cache"].update(final_epoch_dispatches=8)),
            ("prefetch_phase_boundary_policy_old_refused",
             lambda d: d["measure"]["prefetch_cache"].update(
                 policy="adaptive_epoch_deeper_window_stream_priming_lru")),
            ("prefetch_multi_stream_policy_old_refused",
             lambda d: d["measure"]["prefetch_cache"].update(
                 policy="dual_stream_phase_aware_tuned_adaptive_window_lru")),
            ("prefetch_multi_stream_false_refused",
             lambda d: d["measure"]["prefetch_cache"].update(multi_stream=False)),
            ("prefetch_decode_multi_stream_false_refused",
             lambda d: d["measure"]["decode"]["prefetch"].update(multi_stream=False)),
            ("prefetch_decode_lane2_issues_refused",
             lambda d: d["measure"]["decode"]["prefetch"].update(stream_phase_lane2_issues=0)),
            ("prefetch_decode_lane1_issues_refused",
             lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane1_issues=62)),
            ("prefetch_decode_lane3_issues_refused",
             lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane3_issues=19)),
            ("prefetch_decode_lane4_issues_refused",
             lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane4_issues=15)),
            ("prefetch_decode_lane5_issues_refused",
             lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane5_issues=13)),
            ("prefetch_decode_lane6_issues_refused",
             lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane6_issues=11)),
            ("prefetch_decode_lane7_issues_refused",
             lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane7_issues=9)),
            ("prefetch_decode_lane8_issues_refused",
             lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane8_issues=7)),
            ("prefetch_decode_lane9_issues_refused",
             lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane9_issues=5)),
            ("prefetch_decode_lane10_issues_refused",
             lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane10_issues=5)),
            ("prefetch_decode_lane11_issues_refused",
             lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane11_issues=5)),
            ("prefetch_decode_lane12_issues_refused",
             lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane12_issues=5)),
            ("prefetch_decode_lane13_issues_refused",
             lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane13_issues=5)),
            ("prefetch_decode_lane14_issues_refused",
             lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane14_issues=5)),
            ("prefetch_decode_lane15_issues_refused",
             lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane15_issues=5)),
            ("prefetch_decode_lane16_issues_refused",
             lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane16_issues=5)),
            ("prefetch_decode_lane17_issues_refused",
             lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane17_issues=5)),
            ("prefetch_decode_lane18_issues_refused",
             lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane18_issues=5)),
            ("prefetch_decode_lane19_issues_refused",
             lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane19_issues=5)),
            ("prefetch_decode_lane20_issues_refused",
             lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane20_issues=5)),
            ("prefetch_decode_lane21_issues_refused",
             lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane21_issues=5)),
            ("prefetch_decode_lane22_issues_refused",
             lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane22_issues=5)),
            ("prefetch_decode_lane23_issues_refused",
             lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane23_issues=5)),
            ("prefetch_decode_lane24_issues_refused",
             lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane24_issues=5)),
            ("prefetch_decode_lane25_issues_refused",
             lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane25_issues=5)),
            ("prefetch_decode_lane26_issues_refused",
             lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane26_issues=5)),
            ("prefetch_decode_lane27_issues_refused",
             lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane27_issues=5)),
            ("prefetch_decode_lane28_issues_refused",
             lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane28_issues=5)),
            ("prefetch_decode_lane29_issues_refused",
             lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane29_issues=5)),
            ("prefetch_decode_lane30_issues_refused",
             lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane30_issues=5)),
            ("prefetch_decode_lane31_issues_refused",
             lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane31_issues=5)),
            ("prefetch_decode_lane32_issues_refused",
             lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane32_issues=5)),
            ("prefetch_decode_lane33_issues_refused",
             lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane33_issues=5)),
            ("prefetch_decode_lane34_issues_refused",
             lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane34_issues=5)),
            ("prefetch_decode_lane35_issues_refused",
             lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane35_issues=5)),
            ("prefetch_decode_lane36_issues_refused",
             lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane36_issues=5)),
            ("prefetch_decode_lane37_issues_refused",
             lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane37_issues=5)),
            ("prefetch_decode_lane38_issues_refused",
             lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane38_issues=5)),
            ("prefetch_decode_lane39_issues_refused",
             lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane39_issues=5)),
            ("prefetch_decode_lane40_issues_refused",
             lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane40_issues=5)),
            ("prefetch_decode_lane41_issues_refused",
             lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane41_issues=5)),
            ("prefetch_decode_lane42_issues_refused",
             lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane42_issues=5)),
            ("prefetch_decode_lane43_issues_refused",
             lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane43_issues=5)),
            ("prefetch_decode_lane44_issues_refused",
             lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane44_issues=5)),
            ("prefetch_decode_lane45_issues_refused",
             lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane45_issues=5)),
            ("prefetch_decode_lane46_issues_refused",
             lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane46_issues=5)),
            ("prefetch_decode_lane47_issues_refused",
             lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane47_issues=5)),
            ("prefetch_decode_lane48_issues_refused",
             lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane48_issues=5)),
            ("prefetch_decode_lane49_issues_refused",
             lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane49_issues=5)),
            ("prefetch_decode_lane50_issues_refused",
             lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane50_issues=5)),
            ("prefetch_decode_lane51_issues_refused",
             lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane51_issues=5)),
            ("prefetch_decode_lane52_issues_refused",
             lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane52_issues=5)),
            ("prefetch_decode_lane53_issues_refused",
             lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane53_issues=5)),
            ("prefetch_decode_lane54_issues_refused",
             lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane54_issues=5)),
            ("prefetch_decode_lane55_issues_refused",
             lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane55_issues=5)),
            ("prefetch_decode_lane56_issues_refused",
             lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane56_issues=5)),
            ("prefetch_decode_lane57_issues_refused",
             lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane57_issues=5)),
            ("prefetch_decode_lane58_issues_refused",
             lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane58_issues=5)),
            ("prefetch_decode_lane59_issues_refused",
             lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane59_issues=5)),
            ("prefetch_decode_lane60_issues_refused",
             lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane60_issues=5)),
            ("prefetch_decode_lane61_issues_refused",
             lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane61_issues=5)),
            ("prefetch_decode_lane62_issues_refused",
             lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane62_issues=5)),
            ("prefetch_decode_lane63_issues_refused",
             lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane63_issues=5)),
            ("prefetch_decode_lane64_issues_refused",
             lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane64_issues=5)),
            ("prefetch_decode_lane65_issues_refused",
             lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane65_issues=5)),
            ("prefetch_decode_lane66_issues_refused",
             lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane66_issues=5)),
            ("prefetch_decode_lane67_issues_refused",
             lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane67_issues=5)),
            ("prefetch_decode_lane68_issues_refused",
             lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane68_issues=5)),
            ("prefetch_decode_lane69_issues_refused",
             lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane69_issues=5)),
            ("prefetch_decode_lane70_issues_refused",
             lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane70_issues=5)),
            ("prefetch_decode_lane71_issues_refused",
             lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane71_issues=5)),
            ("prefetch_decode_lane72_issues_refused",
             lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane72_issues=5)),
            ("prefetch_decode_lane73_issues_refused",
             lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane73_issues=5)),
            ("prefetch_decode_lane74_issues_refused",
             lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane74_issues=5)),
            ("prefetch_phase_boundary_issues_refused",
             lambda d: d["measure"]["prefetch_cache"].update(decode_phase_boundary_issues=0)),
            ("prefetch_phase_boundary_ok_false_refused",
             lambda d: d["parity"]["parity_block"].update(prefetch_phase_boundary_ok=False)),
            ("prefetch_phase_boundary_hits_refused",
             lambda d: d["parity"]["parity_block"].update(prefetch_phase_boundary_hits=63)),
            ("prefetch_phase_boundary_misses_refused",
             lambda d: d["parity"]["parity_block"].update(prefetch_phase_boundary_misses=1)),
            ("prefetch_phase_boundary_issues_p_refused",
             lambda d: d["parity"]["parity_block"].update(prefetch_phase_boundary_issues=0)),
            ("prefetch_phase_boundary_h2d_refused",
             lambda d: d["parity"]["parity_block"].update(prefetch_phase_boundary_h2d_bytes=5 * 6316032)),
            ("prefetch_phase_len_refused",
             lambda d: d["measure"]["prefetch_cache"].update(phase_len=8)),
            ("prefetch_phase_window_refused",
             lambda d: d["measure"]["prefetch_cache"].update(phase_boundary_window=3)),
            ("prefetch_final_lookahead_refused",
             lambda d: d["measure"]["prefetch_cache"].update(final_lookahead=2)),
            ("prefetch_decode_epoch_switches_refused",
             lambda d: d["measure"]["decode"]["prefetch"].update(epoch_switches=0)),
            ("prefetch_stream_priming_false_refused",
             lambda d: d["measure"]["prefetch_cache"].update(stream_priming=False)),
            ("prefetch_adaptive_switches_refused",
             lambda d: d["measure"]["prefetch_cache"].update(adaptive_switches=1)),
            ("prefetch_issues_d1_refused",
             lambda d: d["measure"]["prefetch_cache"].update(decode_prefetch_issues_d1=1)),
            ("prefetch_issues_d2_refused",
             lambda d: d["measure"]["prefetch_cache"].update(decode_prefetch_issues_d2=31)),
            ("prefetch_issues_d3_refused",
             lambda d: d["measure"]["prefetch_cache"].update(decode_prefetch_issues_d3=49)),
            ("prefetch_stream_prime_issues_refused",
             lambda d: d["measure"]["prefetch_cache"].update(decode_stream_prime_issues=0)),
            ("prefetch_dual_stream_false_refused",
             lambda d: d["measure"]["prefetch_cache"].update(dual_stream=False)),
            ("prefetch_phase_aware_false_refused",
             lambda d: d["measure"]["prefetch_cache"].update(phase_aware=False)),
            ("prefetch_streams_refused",
             lambda d: d["measure"]["prefetch_cache"].update(prefetch_streams=1)),
            ("prefetch_stream_primary_issues_refused",
             lambda d: d["measure"]["prefetch_cache"].update(decode_stream_primary_issues=0)),
            ("prefetch_stream_phase_issues_refused",
             lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_issues=0)),
            ("prefetch_decode_dual_stream_false_refused",
             lambda d: d["measure"]["decode"]["prefetch"].update(dual_stream=False)),
            ("prefetch_decode_stream_phase_refused",
             lambda d: d["measure"]["decode"]["prefetch"].update(stream_phase_issues=61)),
            ("prefetch_phase_boundary_dual_stream_false_refused",
             lambda d: d["parity"]["parity_block"].update(prefetch_phase_boundary_dual_stream=False)),
            ("prefetch_phase_boundary_stream_phase_refused",
             lambda d: d["parity"]["parity_block"].update(prefetch_phase_boundary_stream_phase_issues=1)),
            ("prefetch_phase_boundary_multi_stream_false_refused",
             lambda d: d["parity"]["parity_block"].update(prefetch_phase_boundary_multi_stream=False)),
            ("prefetch_phase_boundary_lane2_refused",
             lambda d: d["parity"]["parity_block"].update(prefetch_phase_boundary_stream_phase_lane2_issues=0)),
            ("prefetch_phase_boundary_lane3_refused",
             lambda d: d["parity"]["parity_block"].update(prefetch_phase_boundary_stream_phase_lane3_issues=0)),
            ("prefetch_phase_boundary_lane4_refused",
             lambda d: d["parity"]["parity_block"].update(prefetch_phase_boundary_stream_phase_lane4_issues=1)),
            ("prefetch_phase_boundary_lane5_refused",
             lambda d: d["parity"]["parity_block"].update(prefetch_phase_boundary_stream_phase_lane5_issues=1)),
            ("prefetch_phase_boundary_lane6_refused",
             lambda d: d["parity"]["parity_block"].update(prefetch_phase_boundary_stream_phase_lane6_issues=1)),
            ("prefetch_phase_boundary_lane7_refused",
             lambda d: d["parity"]["parity_block"].update(prefetch_phase_boundary_stream_phase_lane7_issues=1)),
            ("prefetch_phase_boundary_lane8_refused",
             lambda d: d["parity"]["parity_block"].update(prefetch_phase_boundary_stream_phase_lane8_issues=1)),
            ("prefetch_phase_boundary_lane9_refused",
             lambda d: d["parity"]["parity_block"].update(prefetch_phase_boundary_stream_phase_lane9_issues=1)),
            ("prefetch_phase_boundary_lane10_refused",
             lambda d: d["parity"]["parity_block"].update(prefetch_phase_boundary_stream_phase_lane10_issues=1)),
            ("prefetch_phase_boundary_lane11_refused",
             lambda d: d["parity"]["parity_block"].update(prefetch_phase_boundary_stream_phase_lane11_issues=1)),
            ("prefetch_phase_boundary_lane12_refused",
             lambda d: d["parity"]["parity_block"].update(prefetch_phase_boundary_stream_phase_lane12_issues=1)),
            ("prefetch_phase_boundary_lane13_refused",
             lambda d: d["parity"]["parity_block"].update(prefetch_phase_boundary_stream_phase_lane13_issues=1)),
            ("prefetch_phase_boundary_lane14_refused",
             lambda d: d["parity"]["parity_block"].update(prefetch_phase_boundary_stream_phase_lane14_issues=1)),
            ("prefetch_phase_boundary_lane15_refused",
             lambda d: d["parity"]["parity_block"].update(prefetch_phase_boundary_stream_phase_lane15_issues=1)),
            ("prefetch_phase_boundary_lane16_refused",
             lambda d: d["parity"]["parity_block"].update(prefetch_phase_boundary_stream_phase_lane16_issues=1)),
            ("prefetch_phase_boundary_lane17_refused",
             lambda d: d["parity"]["parity_block"].update(prefetch_phase_boundary_stream_phase_lane17_issues=1)),
            ("prefetch_phase_boundary_lane18_refused",
             lambda d: d["parity"]["parity_block"].update(prefetch_phase_boundary_stream_phase_lane18_issues=1)),
            ("prefetch_phase_boundary_lane19_refused",
             lambda d: d["parity"]["parity_block"].update(prefetch_phase_boundary_stream_phase_lane19_issues=1)),
            ("prefetch_phase_boundary_lane20_refused",
             lambda d: d["parity"]["parity_block"].update(prefetch_phase_boundary_stream_phase_lane20_issues=1)),
            ("prefetch_phase_boundary_lane21_refused",
             lambda d: d["parity"]["parity_block"].update(prefetch_phase_boundary_stream_phase_lane21_issues=1)),
            ("prefetch_phase_boundary_lane22_refused",
             lambda d: d["parity"]["parity_block"].update(prefetch_phase_boundary_stream_phase_lane22_issues=1)),
            ("prefetch_phase_boundary_lane23_refused",
             lambda d: d["parity"]["parity_block"].update(prefetch_phase_boundary_stream_phase_lane23_issues=1)),
            ("prefetch_phase_boundary_lane24_refused",
             lambda d: d["parity"]["parity_block"].update(prefetch_phase_boundary_stream_phase_lane24_issues=1)),
            ("prefetch_phase_boundary_lane25_refused",
             lambda d: d["parity"]["parity_block"].update(prefetch_phase_boundary_stream_phase_lane25_issues=1)),
            ("prefetch_phase_boundary_lane26_refused",
             lambda d: d["parity"]["parity_block"].update(prefetch_phase_boundary_stream_phase_lane26_issues=1)),
            ("prefetch_phase_boundary_lane27_refused",
             lambda d: d["parity"]["parity_block"].update(prefetch_phase_boundary_stream_phase_lane27_issues=1)),
            ("prefetch_phase_boundary_lane28_refused",
             lambda d: d["parity"]["parity_block"].update(prefetch_phase_boundary_stream_phase_lane28_issues=1)),
            ("prefetch_phase_boundary_lane29_refused",
             lambda d: d["parity"]["parity_block"].update(prefetch_phase_boundary_stream_phase_lane29_issues=1)),
            ("prefetch_phase_boundary_lane30_refused",
             lambda d: d["parity"]["parity_block"].update(prefetch_phase_boundary_stream_phase_lane30_issues=1)),
            ("prefetch_phase_boundary_lane31_refused",
             lambda d: d["parity"]["parity_block"].update(prefetch_phase_boundary_stream_phase_lane31_issues=1)),
            ("prefetch_phase_boundary_lane32_refused",
             lambda d: d["parity"]["parity_block"].update(prefetch_phase_boundary_stream_phase_lane32_issues=1)),
            ("prefetch_phase_boundary_lane33_refused",
             lambda d: d["parity"]["parity_block"].update(prefetch_phase_boundary_stream_phase_lane33_issues=1)),
            ("prefetch_phase_boundary_lane34_refused",
             lambda d: d["parity"]["parity_block"].update(prefetch_phase_boundary_stream_phase_lane34_issues=1)),
            ("prefetch_phase_boundary_lane35_refused",
             lambda d: d["parity"]["parity_block"].update(prefetch_phase_boundary_stream_phase_lane35_issues=1)),
            ("prefetch_phase_boundary_lane36_refused",
             lambda d: d["parity"]["parity_block"].update(prefetch_phase_boundary_stream_phase_lane36_issues=1)),
            ("prefetch_phase_boundary_lane37_refused",
             lambda d: d["parity"]["parity_block"].update(prefetch_phase_boundary_stream_phase_lane37_issues=1)),
            ("prefetch_phase_boundary_lane38_refused",
             lambda d: d["parity"]["parity_block"].update(prefetch_phase_boundary_stream_phase_lane38_issues=1)),
            ("prefetch_phase_boundary_lane39_refused",
             lambda d: d["parity"]["parity_block"].update(prefetch_phase_boundary_stream_phase_lane39_issues=1)),
            ("prefetch_phase_boundary_lane40_refused",
             lambda d: d["parity"]["parity_block"].update(prefetch_phase_boundary_stream_phase_lane40_issues=1)),
            ("prefetch_phase_boundary_lane41_refused",
             lambda d: d["parity"]["parity_block"].update(prefetch_phase_boundary_stream_phase_lane41_issues=1)),
            ("prefetch_phase_boundary_lane42_refused",
             lambda d: d["parity"]["parity_block"].update(prefetch_phase_boundary_stream_phase_lane42_issues=1)),
            ("prefetch_phase_boundary_lane43_refused",
             lambda d: d["parity"]["parity_block"].update(prefetch_phase_boundary_stream_phase_lane43_issues=1)),
            ("prefetch_phase_boundary_lane44_refused",
             lambda d: d["parity"]["parity_block"].update(prefetch_phase_boundary_stream_phase_lane44_issues=1)),
            ("prefetch_phase_boundary_lane45_refused",
             lambda d: d["parity"]["parity_block"].update(prefetch_phase_boundary_stream_phase_lane45_issues=1)),
            ("prefetch_phase_boundary_lane46_refused",
             lambda d: d["parity"]["parity_block"].update(prefetch_phase_boundary_stream_phase_lane46_issues=1)),
            ("prefetch_phase_boundary_lane47_refused",
             lambda d: d["parity"]["parity_block"].update(prefetch_phase_boundary_stream_phase_lane47_issues=1)),
            ("prefetch_phase_boundary_lane48_refused",
             lambda d: d["parity"]["parity_block"].update(prefetch_phase_boundary_stream_phase_lane48_issues=1)),
            ("prefetch_phase_boundary_lane49_refused",
             lambda d: d["parity"]["parity_block"].update(prefetch_phase_boundary_stream_phase_lane49_issues=1)),
            ("prefetch_phase_boundary_lane50_refused",
             lambda d: d["parity"]["parity_block"].update(prefetch_phase_boundary_stream_phase_lane50_issues=1)),
            ("prefetch_phase_boundary_lane51_refused",
             lambda d: d["parity"]["parity_block"].update(prefetch_phase_boundary_stream_phase_lane51_issues=1)),
            ("prefetch_phase_boundary_lane52_refused",
             lambda d: d["parity"]["parity_block"].update(prefetch_phase_boundary_stream_phase_lane52_issues=1)),
            ("prefetch_phase_boundary_lane53_refused",
             lambda d: d["parity"]["parity_block"].update(prefetch_phase_boundary_stream_phase_lane53_issues=1)),
            ("prefetch_phase_boundary_lane54_refused",
             lambda d: d["parity"]["parity_block"].update(prefetch_phase_boundary_stream_phase_lane54_issues=1)),
            ("prefetch_phase_boundary_lane55_refused",
             lambda d: d["parity"]["parity_block"].update(prefetch_phase_boundary_stream_phase_lane55_issues=1)),
            ("prefetch_phase_boundary_lane56_refused",
             lambda d: d["parity"]["parity_block"].update(prefetch_phase_boundary_stream_phase_lane56_issues=1)),
            ("prefetch_phase_boundary_lane57_refused",
             lambda d: d["parity"]["parity_block"].update(prefetch_phase_boundary_stream_phase_lane57_issues=1)),
            ("prefetch_phase_boundary_lane58_refused",
             lambda d: d["parity"]["parity_block"].update(prefetch_phase_boundary_stream_phase_lane58_issues=1)),
            ("prefetch_phase_boundary_lane59_refused",
             lambda d: d["parity"]["parity_block"].update(prefetch_phase_boundary_stream_phase_lane59_issues=1)),
            ("prefetch_phase_boundary_lane60_refused",
             lambda d: d["parity"]["parity_block"].update(prefetch_phase_boundary_stream_phase_lane60_issues=1)),
            ("prefetch_phase_boundary_lane61_refused",
             lambda d: d["parity"]["parity_block"].update(prefetch_phase_boundary_stream_phase_lane61_issues=1)),
            ("prefetch_phase_boundary_lane62_refused",
             lambda d: d["parity"]["parity_block"].update(prefetch_phase_boundary_stream_phase_lane62_issues=1)),
            ("prefetch_phase_boundary_lane63_refused",
             lambda d: d["parity"]["parity_block"].update(prefetch_phase_boundary_stream_phase_lane63_issues=1)),
            ("prefetch_phase_boundary_lane64_refused",
             lambda d: d["parity"]["parity_block"].update(prefetch_phase_boundary_stream_phase_lane64_issues=1)),
            ("prefetch_phase_boundary_lane65_refused",
             lambda d: d["parity"]["parity_block"].update(prefetch_phase_boundary_stream_phase_lane65_issues=1)),
            ("prefetch_phase_boundary_lane66_refused",
             lambda d: d["parity"]["parity_block"].update(prefetch_phase_boundary_stream_phase_lane66_issues=1)),
            ("prefetch_phase_boundary_lane67_refused",
             lambda d: d["parity"]["parity_block"].update(prefetch_phase_boundary_stream_phase_lane67_issues=1)),
            ("prefetch_phase_boundary_lane68_refused",
             lambda d: d["parity"]["parity_block"].update(prefetch_phase_boundary_stream_phase_lane68_issues=1)),
            ("prefetch_phase_boundary_lane69_refused",
             lambda d: d["parity"]["parity_block"].update(prefetch_phase_boundary_stream_phase_lane69_issues=1)),
            ("prefetch_ev_boundary_hits_refused",
             lambda d: d["parity"]["parity_block"].update(prefetch_eviction_hits=9)),
            ("prefetch_ev_boundary_misses_refused",
             lambda d: d["parity"]["parity_block"].update(prefetch_eviction_misses=0)),
            ("prefetch_ev_boundary_h2d_refused",
             lambda d: d["parity"]["parity_block"].update(prefetch_eviction_h2d_bytes=5 * 6316032)),
            ("parity_dequant_calls_r7_refused",
             lambda d: d["parity"]["parity_block"].update(dequant_calls=24)),
            ("dequant_threshold_refused", lambda d: d["parity"]["parity_block"].update(dequant_max_rel=0.0011)),
            ("gemm_threshold_refused", lambda d: d["parity"]["parity_block"].update(gemm_max_rel=0.0201)),
            ("cross_arm_threshold_refused", lambda d: d["parity"]["parity_block"].update(cross_arm_max_rel=0.0201)),
            ("repeat_false_refused", lambda d: d["parity"]["parity_block"].update(repeat_bitwise=False)),
            ("cross_arm_bitwise_false_refused", lambda d: d["parity"]["parity_block"].update(cross_arm_bitwise=False)),
            ("dequant_once_false_refused", lambda d: d["parity"]["parity_block"].update(dequant_once=False)),
            ("parity_counters_refused", lambda d: d["parity"]["parity_block"].update(dequant_calls=23)),
            ("uniform_layout_false_refused", lambda d: d["mixed_family_guards"].update(uniform_layout_verified=False)),
            ("default_profile_false_refused", lambda d: d["mixed_family_guards"].update(default_profile_allowed=False)),
            ("peer_uniform_false_refused", lambda d: d["mixed_family_guards"].update(peer_mode_allowed_uniform=False)),
            ("uniform_cache_false_refused",
             lambda d: d["mixed_family_guards"].update(uniform_cache_allowed_uniform=False)),
            ("engine_mismatch_refused_flag", lambda d: d["mixed_family_guards"].update(engine_staging_mismatch_refused=False)),
            ("engine_zero_refused_flag", lambda d: d["mixed_family_guards"].update(engine_staging_zero_refused=False)),
            ("v8_peer_guard_missing_refused",
             lambda d: d["mixed_family_guards"].pop("v8_peer_refusal_empty_uniform")),
            ("v8_uniform_guard_missing_refused",
             lambda d: d["mixed_family_guards"].pop("v8_uniform_open_allowed")),
            ("v8_sized_guard_missing_refused",
             lambda d: d["mixed_family_guards"].pop("v8_sized_open_allowed")),
            ("scheduled_cap_false_refused",
             lambda d: d["mixed_family_guards"]["scheduled_bounds"].update(staged_matrices=99)),
            ("decode_h2d_refused", lambda d: d["measure"]["decode"]["staged"].update(h2d_bytes_decode=1)),
            ("resident_h2d_load_refused", lambda d: d["measure"]["h2d_bytes"]["resident"].update(load=1)),
            ("resident_decode_counters_refused",
             lambda d: d["measure"]["decode"]["resident"].update(decode_dequant_calls=1023)),
            ("prefill_block_present_refused",
             lambda d: d["measure"].update(prefill={"resident": {}})),
            ("staged_resolve_refused", lambda d: d["measure"]["decode"]["staged"].update(decode_resolve_calls=1)),
            ("load_s_zero_refused", lambda d: d["measure"]["load_s"].update(resident=0.0)),
            ("setup_s_zero_refused", lambda d: d["measure"].update(setup_s=0.0)),
            ("threads_zero_refused", lambda d: d["measure"].update(threads=0)),
            ("runtime_negctl_missing_refused", lambda d: d["fail_closed_negctls"].update(runtime=[])),
            ("planted_negctl_rc0_refused", lambda d: d["fail_closed_negctls"]["planted"][0].update(rc=0)),
            ("switches_refused", lambda d: d["switches"].update(registered=853)),
            ("doc_citations_refused", lambda d: d["doc_citations"].update({"pass": False})),
            ("admission_refused", lambda d: d["prevalidation"].update(admission_ready=False)),
            ("compile_mode_refused",
             lambda d: d["prevalidation"].update(compile_mode="lightweight_node3_prevalidation")),
            ("source_identity_stale_refused",
             lambda d: d["prevalidation"]["source_identity"].update(
                 {"tools/exl3_expert_offload_decode_cache_prefetch_r87.py": "0" * 64})),
            ("binaries_missing_refused", lambda d: d["prevalidation"]["binaries"].popitem()),
            ("hipcc_missing_refused", lambda d: d["prevalidation"].pop("hipcc_compile_only")),
            ("hipcc_probe_sha_refused",
             lambda d: d["prevalidation"]["hipcc_compile_only"].update(probe_sha256="0" * 64)),
            ("hipcc_arch_refused",
             lambda d: d["prevalidation"]["hipcc_compile_only"].update(offload_arch="gfx90a")),
            ("sdk_missing_refused", lambda d: d["prevalidation"].pop("sdk_fields")),
            ("sdk_negctl_refused",
             lambda d: d["prevalidation"]["sdk_fields"]["negctl_runtime_resolved_libhipblas"].update(ok=False)),
            ("sdk_opt_refused",
             lambda d: d["prevalidation"]["sdk_fields"]["negctl_runtime_resolved_libhipblas"].update(
                 not_under_opt_rocm=False)),
            ("nan_metric_refused", lambda d: d["parity"]["parity_block"].update(dequant_max_rel=float("nan"))),
            ("negative_metric_refused", lambda d: d["parity"]["parity_block"].update(dequant_max_rel=-0.001)),
            ("inf_metric_refused", lambda d: d["parity"]["parity_block"].update(gemm_max_rel=float("inf"))),
            ("psi_refused", lambda d: d["gpu_gate_receipt"].update(psi_mem_avg10_max=6.0)),
            ("gpu_floor_refused", lambda d: d["gpu_gate_receipt"].update(gpu_busy_pct={"mean": 19.9})),
            ("gpu_active_ratio_refused", lambda d: d["gpu_gate_receipt"].update(gpu_active_ratio=0.49)),
            ("gpu_flag_refused", lambda d: d["gpu_gate_receipt"].update(flags=["LOW_GPU_UTIL"])),
            ("isolation_false_refused", lambda d: d["isolation"].update(cleanup_verified=False)),
            ("isolation_hud_refused", lambda d: d["isolation"].update(hud_restored=False)),
            ("isolation_rc_refused", lambda d: d["isolation"].update(exit_rc=1)),
            ("fixture_sha_mismatch_refused", lambda d: d["fixture"].update(sha256="0" * 64)),
            ("fixture_real_source_false_refused", lambda d: d["fixture"].update(real_source_verified=False)),
            ("fixture_mock_true_refused", lambda d: d["fixture"].update(mock_source=True)),
            ("fixture_source_pack_sha_refused",
             lambda d: d["fixture"].update(source_pack_sha256="0" * 64)),
            ("fixture_source_selection_refused",
             lambda d: d["fixture"].update(source_selection_sha256="0" * 64)),
            ("expert_blobs_refused", lambda d: d["expert_blobs"][1].update(blob_bytes=1)),
            ("outer_wrong_refused", lambda d: d.update(outer_gpu_gate_receipt="wrong.json")),
        ]
        for name, mut in mutations:
            bad = copy.deepcopy(g)
            mut(bad)
            add(name, validate_gate_receipt_obj(bad)[0] is False)
        rc = subprocess.run([sys.executable, str(HERE / "exl3_expert_offload_decode_cache_prefetch_r87.py"), "--phase", "select",
                             "--pack", str(tmp / "missing.exl3pack")], capture_output=True, text=True, timeout=60)
        add("missing_pack_refused", rc.returncode != 0)
        trunc = tmp / "trunc.exl3pack"
        trunc.write_bytes(p1.read_bytes()[:512])
        rc = subprocess.run([sys.executable, str(HERE / "exl3_expert_offload_decode_cache_prefetch_r87.py"), "--phase", "select",
                             "--pack", str(trunc)], capture_output=True, text=True, timeout=60)
        add("truncated_pack_refused", rc.returncode != 0)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(json.dumps({"phase": "prevalidate", "ok": ok_all,
                      "failed": [c["name"] for c in checks if not c["ok"]], "checks": len(checks)},
                     sort_keys=True))
    return 0 if ok_all else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase", choices=["fixture", "select", "parity", "measure", "gate", "prevalidate", "dry-run"],
                    required=True)
    ap.add_argument("--pack", default="")
    ap.add_argument("--probe", default=str(ROOT / "tools" / "exl3_expert_offload_decode_cache_prefetch_r87_probe"))
    ap.add_argument("--workdir", default="")
    ap.add_argument("--gate-out", default="")
    ap.add_argument("--receipt", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--require-isolated", action="store_true", default=True)
    ap.add_argument("--mock-source", action="store_true", default=False)
    a = ap.parse_args(argv)
    if a.phase == "dry-run":
        pack = pathlib.Path(a.pack) if a.pack else None
        plan = dry_run_plan(pack)
        if pack is None:
            tmp = pathlib.Path(tempfile.mkdtemp(prefix="exl3_offload_dry_"))
            try:
                p1 = tmp / "a.exl3pack"
                p2 = tmp / "b.exl3pack"
                i1 = make_fixture(p1, mock_source=True)
                i2 = make_fixture(p2, mock_source=True)
                qsum = Q.validate_qfn_pack(p1)
                sub = select_subset(p1)
                plan["fixture_probe"] = {
                    "ok": i1["sha256"] == i2["sha256"] == EXPECTED_MOCK_FIXTURE_SHA256 and
                          qsum["family"] == "qwen4exp" and sub["uniform_layout"] is True and
                          len(sub["expert_blobs"]) == 4,
                    "sha256": i1["sha256"], "bytes": i1["bytes"],
                    "deterministic": i1["sha256"] == i2["sha256"],
                    "expert_blobs": sub["expert_blobs"], "family": qsum["family"],
                }
            except Exception as e:
                plan["fixture_probe"] = {"ok": False, "error": str(e)}
            finally:
                shutil.rmtree(tmp, ignore_errors=True)
        print(json.dumps(plan, indent=1, sort_keys=True))
        return 0
    if a.phase == "fixture":
        return phase_fixture(a)
    if a.phase == "select":
        return phase_select(a)
    if a.phase == "parity":
        if not a.pack:
            print("parity requires --pack", file=sys.stderr); return 2
        return phase_parity(a)
    if a.phase == "measure":
        if not a.pack:
            print("measure requires --pack", file=sys.stderr); return 2
        return phase_measure(a)
    if a.phase == "prevalidate":
        return phase_prevalidate(a)
    return phase_gate(a)


if __name__ == "__main__":
    sys.exit(main())
