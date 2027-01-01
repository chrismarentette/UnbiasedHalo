#!/usr/bin/env python3
"""Unit tests for card 021761 (exl3-expert-offload-decode-cache-prefetch-r87) fixture/selection/validator (no GPU, no downloads)."""
from __future__ import annotations
import copy, pathlib, sys, tempfile, unittest

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import exl3_expert_offload_decode_cache_prefetch_r87 as V  # noqa: E402


def _sha_live(rel):
    p = ROOT / rel
    return V.sha256_file(p) if p.is_file() else None


def good_receipt() -> dict:
    exp_h2d = V.expected_h2d_bytes(V.EXPECTED_BLOBS)

    def arm(name, load_s):
        cache = {"hits": 448, "misses": 64, "evictions": 61, "lookups": 512}
        pf = {"hits": 512, "misses": 0, "evictions": 61, "lookups": 512,
              "prefetches": 64, "prefetch_hits": 64}
        is_cache = name in ("cached", "prefetch")
        c = pf if name == "prefetch" else (cache if name == "cached" else
                                          {"hits": 0, "misses": 0, "evictions": 0, "lookups": 0,
                                           "prefetches": 0, "prefetch_hits": 0})
        return {
            "load_s": load_s,
            "decode_s": 0.25, "decode_tok_s": 256.0,
            "decode_tokens": 64, "decode_steps": 64, "decode_repeats": 4, "decode_dispatches": 512,
            "decode_dequant_calls": 512, "decode_gemm_calls": 1024, "decode_swiglu_calls": 512,
            "decode_resolve_calls": 512 if name == "resident" else 0,
            "decode_cache_hits": c["hits"],
            "decode_cache_misses": c["misses"],
            "decode_cache_evictions": c["evictions"],
            "decode_cache_lookups": c["lookups"],
            "decode_cache_prefetches": c.get("prefetches", 0) if name == "prefetch" else 0,
            "decode_cache_prefetch_hits": c.get("prefetch_hits", 0) if name == "prefetch" else 0,
            "cache_hits": c["hits"] if is_cache else 0,
            "cache_misses": c["misses"] if is_cache else 0,
            "cache_evictions": c["evictions"] if is_cache else 0,
            "cache_lookups": c["lookups"] if is_cache else 0,
            "cache_prefetches": c.get("prefetches", 0) if name == "prefetch" else 0,
            "cache_prefetch_hits": c.get("prefetch_hits", 0) if name == "prefetch" else 0,
            "h2d_bytes_load": exp_h2d[name]["load"],
            "h2d_bytes_decode": exp_h2d[name]["decode"],
            "adaptive_switches": 0 if name == "prefetch" else 0,
            "epoch_switches": 1 if name == "prefetch" else 0,
            "final_epoch_dispatches": 32 if name == "prefetch" else 0,
            "final_lookahead": 3 if name == "prefetch" else 0,
            "phase_boundary_issues": 62 if name == "prefetch" else 0,
            "stream_primary_issues": 2 if name == "prefetch" else 0,
            "stream_phase_issues": 62 if name == "prefetch" else 0,
            "stream_phase_lane1_issues": 2 if name == "prefetch" else 0,
            "stream_phase_lane2_issues": 2 if name == "prefetch" else 0,
            "stream_phase_lane3_issues": 2 if name == "prefetch" else 0,
            "stream_phase_lane4_issues": 2 if name == "prefetch" else 0,
            "stream_phase_lane5_issues": 2 if name == "prefetch" else 0,
            "stream_phase_lane6_issues": 2 if name == "prefetch" else 0,
            "stream_phase_lane7_issues": 2 if name == "prefetch" else 0,
            "stream_phase_lane8_issues": 2 if name == "prefetch" else 0,
            "stream_phase_lane9_issues": 2 if name == "prefetch" else 0,
            "stream_phase_lane10_issues": 2 if name == "prefetch" else 0,
            "stream_phase_lane11_issues": 2 if name == "prefetch" else 0,
            "stream_phase_lane12_issues": 2 if name == "prefetch" else 0,
            "stream_phase_lane13_issues": 2 if name == "prefetch" else 0,
            "stream_phase_lane14_issues": 2 if name == "prefetch" else 0,
            "stream_phase_lane15_issues": 2 if name == "prefetch" else 0,
            "stream_phase_lane16_issues": 2 if name == "prefetch" else 0,
            "stream_phase_lane17_issues": 2 if name == "prefetch" else 0,
            "stream_phase_lane18_issues": 2 if name == "prefetch" else 0,
            "stream_phase_lane19_issues": 2 if name == "prefetch" else 0,
            "stream_phase_lane20_issues": 2 if name == "prefetch" else 0,
            "stream_phase_lane21_issues": 2 if name == "prefetch" else 0,
            "stream_phase_lane22_issues": 2 if name == "prefetch" else 0,
            "stream_phase_lane23_issues": 2 if name == "prefetch" else 0,
            "stream_phase_lane24_issues": 2 if name == "prefetch" else 0,
            "stream_phase_lane25_issues": 2 if name == "prefetch" else 0,
            "stream_phase_lane26_issues": 2 if name == "prefetch" else 0,
            "stream_phase_lane27_issues": 2 if name == "prefetch" else 0,
            "stream_phase_lane28_issues": 2 if name == "prefetch" else 0,
            "stream_phase_lane29_issues": 2 if name == "prefetch" else 0,
            "stream_phase_lane30_issues": 2 if name == "prefetch" else 0,
            "stream_phase_lane31_issues": 2 if name == "prefetch" else 0,
            "stream_phase_lane32_issues": 0,
            "stream_phase_lane33_issues": 0,
            "stream_phase_lane34_issues": 0,
            "stream_phase_lane35_issues": 0,
            "stream_phase_lane36_issues": 0,
            "stream_phase_lane37_issues": 0,
            "stream_phase_lane38_issues": 0,
            "stream_phase_lane39_issues": 0,
            "stream_phase_lane40_issues": 0,
            "stream_phase_lane41_issues": 0,
            "stream_phase_lane42_issues": 0,
            "stream_phase_lane43_issues": 0,
            "stream_phase_lane44_issues": 0,
            "stream_phase_lane45_issues": 0,
            "stream_phase_lane46_issues": 0,
            "stream_phase_lane47_issues": 0,
            "stream_phase_lane48_issues": 0,
            "stream_phase_lane49_issues": 0,
            "stream_phase_lane50_issues": 0,
            "stream_phase_lane51_issues": 0,
            "stream_phase_lane52_issues": 0,
        "stream_phase_lane53_issues": 0,
        "stream_phase_lane54_issues": 0,
        "stream_phase_lane55_issues": 0,
        "stream_phase_lane56_issues": 0,
        "stream_phase_lane57_issues": 0,
        "stream_phase_lane58_issues": 0,
        "stream_phase_lane59_issues": 0,
        "stream_phase_lane60_issues": 0,
        "stream_phase_lane61_issues": 0,
        "stream_phase_lane62_issues": 0,
        "stream_phase_lane63_issues": 0,
        "stream_phase_lane64_issues": 0,
        "stream_phase_lane65_issues": 0,
        "stream_phase_lane66_issues": 0,
        "stream_phase_lane67_issues": 0,
        "stream_phase_lane68_issues": 0,
        "stream_phase_lane69_issues": 0,
        "stream_phase_lane70_issues": 0,
        "stream_phase_lane71_issues": 0,
        "stream_phase_lane72_issues": 0,
        "stream_phase_lane73_issues": 0,
        "stream_phase_lane74_issues": 0,
            "multi_stream": name == "prefetch",
            "dual_stream": name == "prefetch",
            "phase_aware": name == "prefetch",
            "h2d_bytes_total": exp_h2d[name]["total"],
            "staged": name == "staged", "cached": name == "cached",
            "prefetch": name == "prefetch", "ok": True,
        }

    rows_detail = [
        {"layer": l, "expert": e, "dequant_rel": 1e-4, "gemm_rel": 1e-3, "cross_arm_rel": 0.0,
         "cached_rel": 0.0, "prefetch_rel": 0.0, "repeat_bitwise": True, "cross_arm_bitwise": True,
         "ok": True}
        for l in range(2) for e in range(2)
    ]
    parity_block = {
        "ok": True, "dequant_max_rel": 1e-4, "gemm_max_rel": 1e-3, "cross_arm_max_rel": 0.0,
        "cached_max_rel": 0.0, "prefetch_max_rel": 0.0,
        "dequant_once": True, "repeat_bitwise": True, "cross_arm_bitwise": True, "finite": True,
        "cached_ok": True, "cached_repeat_bitwise": True, "cached_cross_arm_bitwise": True,
        "prefetch_ok": True, "prefetch_repeat_bitwise": True, "prefetch_cross_arm_bitwise": True,
        "prefetch_parity_hits": 8, "prefetch_parity_misses": 0, "prefetch_parity_evictions": 0,
        "prefetch_parity_prefetches": 4, "prefetch_parity_prefetch_hits": 4,
        "prefetch_parity_h2d_bytes": V.TOTAL_BLOB_BYTES,
        "prefetch_parity_switches": 0, "prefetch_parity_epoch_switches": 0,
        "prefetch_parity_final_epoch_dispatches": 16, "prefetch_parity_final_lookahead": 3,
        "prefetch_parity_ok": True,
        "prefetch_eviction_capacity": 3, "prefetch_eviction_hits": 6,
        "prefetch_eviction_misses": 3, "prefetch_eviction_evictions": 4,
        "prefetch_eviction_prefetches": 4, "prefetch_eviction_prefetch_hits": 3,
        "prefetch_eviction_h2d_bytes": 7 * 6316032,
        "prefetch_eviction_switches": 0, "prefetch_eviction_epoch_switches": 0,
        "prefetch_eviction_final_epoch_dispatches": 16,
        "prefetch_eviction_boundary_ok": True,
        "prefetch_exact_capacity": 4, "prefetch_exact_hits": 8,
        "prefetch_exact_misses": 0, "prefetch_exact_evictions": 0,
        "prefetch_exact_prefetches": 4, "prefetch_exact_prefetch_hits": 4,
        "prefetch_exact_h2d_bytes": V.TOTAL_BLOB_BYTES,
        "prefetch_exact_switches": 0, "prefetch_exact_epoch_switches": 0,
        "prefetch_exact_final_epoch_dispatches": 16,
        "prefetch_exact_boundary_ok": True,
        "prefetch_phase_boundary_capacity": 3,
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
        "prefetch_phase_boundary_stream_phase_lane18_issues": 0,
        "prefetch_phase_boundary_stream_phase_lane19_issues": 0,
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
        "prefetch_phase_boundary_multi_stream": True,
        "prefetch_phase_boundary_dual_stream": True,
        "prefetch_phase_boundary_phase_aware": True,
        "prefetch_phase_boundary_ok": True,
        "cache_parity_hits": 4, "cache_parity_misses": 4, "cache_parity_evictions": 0,
        "cache_parity_h2d_bytes": V.TOTAL_BLOB_BYTES,
        "cache_eviction_capacity": 3, "cache_eviction_boundary_ok": True,
        "cache_eviction_hits": 4, "cache_eviction_misses": 5, "cache_eviction_evictions": 2,
        "cache_eviction_h2d_bytes": V.TOTAL_BLOB_BYTES + 6316032, "cache_lru_eviction_ok": True,
        "cache_exact_capacity": 4, "cache_exact_hits": 4, "cache_exact_misses": 4,
        "cache_exact_evictions": 0, "cache_exact_h2d_bytes": V.TOTAL_BLOB_BYTES,
        "cache_exact_boundary_ok": True,
        "layers": 2, "experts": 4, "rows": 8,
        "dequant_calls": 32, "gemm_calls": 64, "swiglu_calls": 32,
        "expected_dequant_calls": 32, "expected_gemm_calls": 64, "expected_swiglu_calls": 32,
        "rows_detail": rows_detail,
    }
    prereg_sha = V.sha256_file(V.PREREG) if V.PREREG.is_file() else None
    driver_sha = _sha_live("tools/exl3_expert_offload_decode_cache_prefetch_r87_prereg.py")
    probe_sha = _sha_live("tools/exl3_expert_offload_decode_cache_prefetch_r87_probe.cu")
    return {
        "ok": True, "gate": V.EXPECTED_GATE, "mode": "MEASURE",
        "pack_sha256": V.EXPECTED_MOCK_FIXTURE_SHA256,
        "fixture": {"sha256": V.EXPECTED_MOCK_FIXTURE_SHA256, "bytes": V.EXPECTED_MOCK_FIXTURE_BYTES,
                    "deterministic": True, "family": "qwen4exp",
                    "real_w1_blobs": True, "real_source_verified": True, "mock_source": False,
                    "no_downloads": True,
                    "source_pack_sha256": V.EXPECTED_SOURCE_PACK_SHA256,
                    "source_pack_bytes": V.EXPECTED_SOURCE_PACK_BYTES,
                    "source_selection_sha256": V.EXPECTED_SOURCE_SELECTION_SHA256},
        "model_config": dict(V.EXPECTED_MODEL_CONFIG),
        "fixed_config": dict(V.FIXED_CONFIG),
        "expert_blobs": copy.deepcopy(V.EXPECTED_BLOBS),
        "mixed_family_guards": {
            "ok": True, "uniform_layout_verified": True, "default_profile_allowed": True,
            "peer_mode_allowed_uniform": True, "uniform_cache_allowed_uniform": True,
            "sized_cache_allowed": True, "engine_staging_mismatch_refused": True,
            "engine_staging_zero_refused": True, "v8_peer_refusal_empty_uniform": True,
            "v8_uniform_open_allowed": True, "v8_sized_open_allowed": True,
            "mixed_family_layers": 2, "non_uniform_expert_layers": 0,
            "scheduled_bounds": {"ok": True, "max_matrices": 4, "max_bytes": 16 << 20,
                                 "staged_matrices": 4, "staged_bytes": 1024},
        },
        "parity": {
            "ok": True, "setup_s": 0.02, "threads": 8,
            "negctls": {"ok": True, "cases": [{"name": n, "ok": True} for n in V.RUNTIME_NEGCTLS]},
            "parity_block": parity_block,
        },
        "measure": {
            "ok": True, "pass_class": "MEASURE", "setup_s": 0.03, "threads": 8,
            "load_s": {"resident": 0.10, "staged": 0.11, "cached": 0.12, "prefetch": 0.13,
                       "pack_guard_s": 0.01},
            "decode": {"resident": arm("resident", 0.10),
                       "staged": arm("staged", 0.11),
                       "cached": arm("cached", 0.12),
                       "prefetch": arm("prefetch", 0.13)},
            "h2d_bytes": {"resident": copy.deepcopy(exp_h2d["resident"]),
                          "staged": copy.deepcopy(exp_h2d["staged"]),
                          "cached": copy.deepcopy(exp_h2d["cached"]),
                          "prefetch": copy.deepcopy(exp_h2d["prefetch"])},
            "cache": {
                "ok": True, "max_slots": 3, "slot_bytes": 6316032, "max_cache_bytes": 3 * 6316032,
                "policy": "lru_deterministic", "used_bytes_max": 3 * 6316032,
                "decode_hits": 448, "decode_misses": 64, "decode_evictions": 61, "decode_lookups": 512,
            },
            "prefetch_cache": {
                "ok": True, "max_slots": 3, "slot_bytes": 6316032, "max_cache_bytes": 3 * 6316032,
                "policy": "multi_stream_phase_aware_tuned_adaptive_window_lru",
                "initial_lookahead": 3, "min_lookahead": 2, "max_lookahead": 3,
                "phase_len": 16, "phase_boundary_window": 2,
                "initial_epoch_dispatches": 16, "min_epoch_dispatches": 8, "max_epoch_dispatches": 32,
                "adaptive_epoch_dispatches": 16, "final_epoch_dispatches": 32,
                "final_lookahead": 3,
                "epoch_switches": 1, "stream_priming": True,
                "hitpath": "direct_indexed_slot_of", "prefetch_stream": True,
                "multi_stream": True, "dual_stream": True, "phase_aware": True, "prefetch_streams": 75,
                "decode_stream_primary_issues": 2, "decode_stream_phase_issues": 62,
                "decode_stream_phase_lane1_issues": 2,
                "decode_stream_phase_lane2_issues": 2,
                "decode_stream_phase_lane3_issues": 2,
                "decode_stream_phase_lane4_issues": 2,
                "decode_stream_phase_lane5_issues": 2,
                "decode_stream_phase_lane6_issues": 2,
                "decode_stream_phase_lane7_issues": 2,
                "decode_stream_phase_lane8_issues": 2,
                "decode_stream_phase_lane9_issues": 2,
                "decode_stream_phase_lane10_issues": 2,
                "decode_stream_phase_lane11_issues": 2,
                "decode_stream_phase_lane12_issues": 2,
                "decode_stream_phase_lane13_issues": 2,
                "decode_stream_phase_lane14_issues": 2,
                "decode_stream_phase_lane15_issues": 2,
                "decode_stream_phase_lane16_issues": 2,
                "decode_stream_phase_lane17_issues": 2,
                "decode_stream_phase_lane18_issues": 2,
                "decode_stream_phase_lane19_issues": 2,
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
                "used_bytes_max": 3 * 6316032,
                "decode_hits": 512, "decode_misses": 0, "decode_evictions": 61, "decode_lookups": 512,
                "decode_prefetches": 64, "decode_prefetch_hits": 64,
                "adaptive_switches": 0, "decode_prefetch_issues_d1": 0,
                "decode_prefetch_issues_d2": 0, "decode_prefetch_issues_d3": 0,
                "decode_stream_prime_issues": 2,
                "decode_phase_boundary_issues": 62,
                "decode_h2d_bytes": 64 * 6316032, "h2d_bytes_exact": True,
            },
            "comparison": {
                "cache_decode_not_slower": True,
                "prefetch_decode_not_slower_than_staged": True,
                "decode_cached_vs_staged_ratio": 1.0, "decode_cached_vs_resident_ratio": 1.0,
                "decode_prefetch_vs_staged_ratio": 1.0, "decode_prefetch_vs_cached_ratio": 1.0,
                "decode_prefetch_vs_resident_ratio": 1.0,
                "ok": True,
            },
        },
        "fail_closed_negctls": {
            "ok": True, "all_rc1": True,
            "runtime": [{"name": n, "ok": True} for n in V.RUNTIME_NEGCTLS],
            "planted": [{"name": n, "rc": 1, "ok": True} for n in V.PLANTED_NEGCTLS],
        },
        "switches": {"pass": True, "registered": 852, "ceiling": 852},
        "doc_citations": {"pass": True},
        "prevalidation": {
            "ok": True, "admission_ready": True, "compile_mode": "full_compile",
            "script_sha256": driver_sha, "prereg_sha256": prereg_sha,
            "source_identity": {rel: _sha_live(rel) for rel in V.BASELINE_FILES},
            "binaries": {b: "a" * 64 for b in V.EXPECTED_BINARIES},
            "hipcc_compile_only": {
                "ok": True, "probe_sha256": probe_sha, "kit": "TheRock-7.14.1",
                "offload_arch": "gfx1151", "mode": "compile_only_fsyntax_only",
            },
            "sdk_fields": {
                "sdk_root": "/home/ctmar/rocm/install", "hipcc": "/home/ctmar/rocm/install/bin/hipcc",
                "hipcc_version": "HIP version: 7.14.1", "libhipblas_soname": "libhipblas.so.2",
                "libhipblas_realpath": "/home/ctmar/rocm/install/lib/libhipblas.so.2",
                "source_prep_root_consistent": True,
                "negctl_runtime_resolved_libhipblas": {
                    "ok": True, "under_sdk_root": True, "not_under_opt_rocm": True,
                    "soname_matches": True,
                },
            },
        },
        "isolation_verified": True,
        "isolation": {
            "driver_owned": True, "phase_scope": "measure_only",
            "isolation_verified": True, "cleanup_verified": True,
            "hud_paused": True, "hud_restored": True,
            "enter_rc": 0, "status_rc": 0, "targets_clear": True, "hud_stop_rc": 0,
            "exit_rc": 0, "hud_start_rc": 0,
            "stopped_services": ["open-webui", "searxng", "embed-nomic", "kokoro-tts",
                                 "cookiegate.service", "localsearch-3.service", "gvfs-metadata.service"],
            "psi_max": 0.6, "window_ack": "GO-test", "utc": "2026-12-31T00:00:00Z",
        },
        "gpu_gate_receipt": {
            "exit_code": 0, "samples_n": 12, "psi_mem_avg10_max": 0.6, "mem_available_min_gib": 8.0,
            "gpu_busy_pct": {"mean": 55.0}, "gpu_active_ratio": 0.8, "flags": [],
        },
        "outer_gpu_gate_receipt": f"{V.EXPECTED_GATE}--driver-all.json",
        "outer_gpu_gate_receipt_role":
            "non_measured_outer_wrapper_build_plus_measure_not_floor_gated",
        "utc": "2026-12-31T00:00:00Z",
    }


class TestExpertOffloadBench(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = pathlib.Path(tempfile.mkdtemp(prefix="exl3_offload_ut_"))
        cls.pack = cls.tmp / "fixture.exl3pack"
        cls.info = V.make_fixture(cls.pack, mock_source=True)
        cls.sub = V.select_subset(cls.pack)

    @classmethod
    def tearDownClass(cls):
        import shutil
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_fixture_deterministic_and_frozen(self):
        p2 = self.tmp / "fixture2.exl3pack"
        info2 = V.make_fixture(p2, mock_source=True)
        self.assertEqual(self.info["sha256"], V.EXPECTED_MOCK_FIXTURE_SHA256)
        self.assertEqual(info2["sha256"], V.EXPECTED_MOCK_FIXTURE_SHA256)
        self.assertEqual(self.pack.read_bytes(), p2.read_bytes())
        self.assertEqual(self.info["bytes"], V.EXPECTED_MOCK_FIXTURE_BYTES)

    def test_select_real_uniform_manifest(self):
        self.assertTrue(self.sub["uniform_layout"])
        self.assertFalse(self.sub["mixed_rate"])
        self.assertEqual(self.sub["expert_blobs"], V.EXPECTED_BLOBS)
        self.assertEqual(len({b["blob_bytes"] for b in self.sub["expert_blobs"]}), 1)
        self.assertEqual(len(self.sub["expert_blobs"]), 4)
        self.assertEqual(self.sub["pack_sha256"], V.EXPECTED_MOCK_FIXTURE_SHA256)
        self.assertEqual(self.sub["expected_h2d_bytes"]["resident"]["total"], V.TOTAL_BLOB_BYTES)
        self.assertNotIn("prefill", self.sub["expected_h2d_bytes"]["staged"])
        self.assertGreater(self.sub["expected_h2d_bytes"]["staged"]["decode"], 0)
        self.assertEqual(self.sub["expected_h2d_bytes"]["cached"]["total"], 64 * 6316032)
        self.assertEqual(self.sub["expected_h2d_bytes"]["cached"]["decode"], 64 * 6316032)
        self.assertEqual(self.sub["expected_h2d_bytes"]["prefetch"]["total"], 64 * 6316032)
        self.assertEqual(self.sub["expected_h2d_bytes"]["prefetch"]["decode"], 64 * 6316032)

    def test_good_receipt_valid(self):
        g = good_receipt()
        ok, errs = V.validate_gate_receipt_obj(g)
        self.assertTrue(ok, errs)

    def test_threshold_boundary_and_falsy_zero(self):
        g = good_receipt()
        g["parity"]["parity_block"]["dequant_max_rel"] = 1e-3
        g["parity"]["parity_block"]["gemm_max_rel"] = 2e-2
        g["parity"]["parity_block"]["cross_arm_max_rel"] = 2e-2
        for r in g["parity"]["parity_block"]["rows_detail"]:
            r["dequant_rel"] = 1e-3
            r["gemm_rel"] = 2e-2
            r["cross_arm_rel"] = 2e-2
        self.assertTrue(V.validate_gate_receipt_obj(g)[0])
        z = good_receipt()
        z["parity"]["parity_block"]["dequant_max_rel"] = 0.0
        z["parity"]["parity_block"]["gemm_max_rel"] = 0.0
        z["parity"]["parity_block"]["cross_arm_max_rel"] = 0.0
        z["parity"]["parity_block"]["prefetch_max_rel"] = 0.0
        self.assertTrue(V.validate_gate_receipt_obj(z)[0])

    def test_threshold_and_invariant_mutations_refused(self):
        muts = [
            lambda d: d["parity"]["parity_block"].update(dequant_max_rel=0.0011),
            lambda d: d["parity"]["parity_block"].update(gemm_max_rel=0.0201),
            lambda d: d["parity"]["parity_block"].update(cross_arm_max_rel=0.0201),
            lambda d: d["parity"]["parity_block"].update(repeat_bitwise=False),
            lambda d: d["parity"]["parity_block"].update(cross_arm_bitwise=False),
            lambda d: d["parity"]["parity_block"].update(dequant_once=False),
            lambda d: d["parity"]["parity_block"].update(dequant_calls=23),
            lambda d: d["parity"]["parity_block"].update(cached_max_rel=0.0201),
            lambda d: d["parity"]["parity_block"].update(cached_ok=False),
            lambda d: d["parity"]["parity_block"].update(cache_parity_hits=3),
            lambda d: d["parity"]["parity_block"].update(cache_lru_eviction_ok=False),
            lambda d: d["parity"]["parity_block"].update(cache_eviction_boundary_ok=False),
            lambda d: d["parity"]["parity_block"].update(cache_eviction_misses=4),
            lambda d: d["parity"]["parity_block"].update(cache_exact_boundary_ok=False),
            lambda d: d["parity"]["parity_block"].update(cache_exact_evictions=1),
            lambda d: d["measure"]["decode"]["cached"].update(h2d_bytes_decode=1),
            lambda d: d["measure"]["decode"]["cached"].update(cache_hits=251),
            lambda d: d["measure"]["decode"]["cached"].update(cache_evictions=0),
            lambda d: d["measure"]["cache"].update(max_slots=4),
            lambda d: d["measure"]["cache"].update(used_bytes_max=25264129),
            lambda d: d["measure"]["cache"].update(used_bytes_max=999999),
            lambda d: d["measure"]["decode"]["cached"].update(decode_tok_s=1.0),
            lambda d: d["measure"]["decode"]["prefetch"].update(decode_tok_s=1.0),
            lambda d: d["measure"]["comparison"].update(ok=False),
            lambda d: d["measure"]["comparison"].update(prefetch_decode_not_slower_than_staged=False),
            lambda d: d["parity"]["parity_block"].update(prefetch_max_rel=0.0201),
            lambda d: d["parity"]["parity_block"].update(prefetch_ok=False),
            lambda d: d["parity"]["parity_block"].update(prefetch_repeat_bitwise=False),
            lambda d: d["parity"]["parity_block"].update(prefetch_parity_hits=6),
            lambda d: d["parity"]["parity_block"].update(prefetch_parity_prefetches=2),
            lambda d: d["parity"]["parity_block"].update(prefetch_eviction_boundary_ok=False),
            lambda d: d["parity"]["parity_block"].update(prefetch_eviction_hits=9),
            lambda d: d["parity"]["parity_block"].update(prefetch_eviction_misses=0),
            lambda d: d["parity"]["parity_block"].update(prefetch_eviction_evictions=2),
            lambda d: d["parity"]["parity_block"].update(prefetch_eviction_h2d_bytes=5 * 6316032),
            lambda d: d["parity"]["parity_block"].update(prefetch_parity_switches=1),
            lambda d: d["parity"]["parity_block"].update(prefetch_parity_final_lookahead=2),
            lambda d: d["parity"]["parity_block"].update(prefetch_exact_prefetch_hits=2),
            lambda d: d["parity"]["parity_block"].update(prefetch_exact_misses=1),
            lambda d: d["parity"]["parity_block"].update(prefetch_exact_boundary_ok=False),
            lambda d: d["parity"]["parity_block"].update(prefetch_exact_prefetches=2),
            lambda d: d["measure"]["decode"]["prefetch"].update(h2d_bytes_decode=1),
            lambda d: d["measure"]["decode"]["prefetch"].update(cache_hits=496),
            lambda d: d["measure"]["decode"]["prefetch"].update(cache_misses=16),
            lambda d: d["measure"]["decode"]["prefetch"].update(cache_prefetches=62),
            lambda d: d["measure"]["decode"]["prefetch"].update(cache_prefetch_hits=62),
            lambda d: d["measure"]["decode"]["prefetch"].update(phase_boundary_issues=0),
            lambda d: d["measure"]["decode"]["prefetch"].update(final_lookahead=2),
            lambda d: d["measure"]["decode"]["prefetch"].update(decode_resolve_calls=1),
            lambda d: d["measure"]["load_s"].update(prefetch=0.0),
            lambda d: d["measure"]["prefetch_cache"].update(max_slots=4),
            lambda d: d["measure"]["prefetch_cache"].update(policy="lru_deterministic"),
            lambda d: d["measure"]["prefetch_cache"].update(policy="lookahead2_deterministic_prefetch_window_lru"),
            lambda d: d["measure"]["prefetch_cache"].update(policy="hitpath_direct_index_lru_prefetch_lookahead1"),
            lambda d: d["measure"]["prefetch_cache"].update(initial_lookahead=1),
            lambda d: d["measure"]["prefetch_cache"].update(min_lookahead=0),
            lambda d: d["measure"]["prefetch_cache"].update(max_lookahead=2),
            lambda d: d["measure"]["prefetch_cache"].update(adaptive_epoch_dispatches=4),
            lambda d: d["measure"]["prefetch_cache"].update(epoch_switches=0),
            lambda d: d["measure"]["prefetch_cache"].update(final_epoch_dispatches=8),
            lambda d: d["measure"]["prefetch_cache"].update(final_lookahead=2),
            lambda d: d["measure"]["prefetch_cache"].update(phase_len=8),
            lambda d: d["measure"]["prefetch_cache"].update(phase_boundary_window=3),
            lambda d: d["measure"]["prefetch_cache"].update(decode_phase_boundary_issues=0),
            lambda d: d["measure"]["prefetch_cache"].update(
                policy="adaptive_epoch_deeper_window_stream_priming_lru"),
            lambda d: d["parity"]["parity_block"].update(prefetch_phase_boundary_ok=False),
            lambda d: d["parity"]["parity_block"].update(prefetch_phase_boundary_hits=31),
            lambda d: d["parity"]["parity_block"].update(prefetch_phase_boundary_misses=1),
            lambda d: d["parity"]["parity_block"].update(prefetch_phase_boundary_issues=0),
            lambda d: d["parity"]["parity_block"].update(prefetch_phase_boundary_h2d_bytes=5 * 6316032),
            lambda d: d["parity"]["parity_block"].update(prefetch_phase_boundary_evictions=2),
            lambda d: d["parity"]["parity_block"].update(prefetch_phase_boundary_used_bytes_max=25264128),
            lambda d: d["measure"]["decode"]["prefetch"].update(epoch_switches=0),
            lambda d: d["measure"]["prefetch_cache"].update(policy="adaptive_lookahead_epoch_tuning_stream_priming_lru"),
            lambda d: d["measure"]["prefetch_cache"].update(stream_priming=False),
            lambda d: d["measure"]["prefetch_cache"].update(adaptive_switches=1),
            lambda d: d["measure"]["prefetch_cache"].update(decode_prefetch_issues_d1=2),
            lambda d: d["measure"]["prefetch_cache"].update(decode_prefetch_issues_d2=61),
            lambda d: d["measure"]["prefetch_cache"].update(decode_prefetch_issues_d3=61),
            lambda d: d["measure"]["prefetch_cache"].update(decode_stream_prime_issues=0),
            lambda d: d["measure"]["prefetch_cache"].update(dual_stream=False),
            lambda d: d["measure"]["prefetch_cache"].update(phase_aware=False),
            lambda d: d["measure"]["prefetch_cache"].update(prefetch_streams=1),
            lambda d: d["measure"]["prefetch_cache"].update(decode_stream_primary_issues=0),
            lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_issues=0),
            lambda d: d["measure"]["decode"]["prefetch"].update(dual_stream=False),
            lambda d: d["measure"]["decode"]["prefetch"].update(stream_phase_issues=61),
            lambda d: d["parity"]["parity_block"].update(prefetch_phase_boundary_dual_stream=False),
            lambda d: d["parity"]["parity_block"].update(prefetch_phase_boundary_stream_phase_issues=1),
            lambda d: d["measure"]["prefetch_cache"].update(multi_stream=False),
            lambda d: d["measure"]["prefetch_cache"].update(
                policy="dual_stream_phase_aware_tuned_adaptive_window_lru"),
            lambda d: d["measure"]["decode"]["prefetch"].update(stream_phase_lane2_issues=0),
            lambda d: d["parity"]["parity_block"].update(prefetch_phase_boundary_multi_stream=False),
            lambda d: d["parity"]["parity_block"].update(
                prefetch_phase_boundary_stream_phase_lane3_issues=0),
            lambda d: d["parity"]["parity_block"].update(
                prefetch_phase_boundary_stream_phase_lane4_issues=1),
            lambda d: d["parity"]["parity_block"].update(
                prefetch_phase_boundary_stream_phase_lane5_issues=1),
            lambda d: d["parity"]["parity_block"].update(
                prefetch_phase_boundary_stream_phase_lane6_issues=1),
            lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane4_issues=15),
            lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane5_issues=13),
            lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane6_issues=11),
            lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane7_issues=9),
            lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane8_issues=7),
            lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane9_issues=5),
            lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane10_issues=5),
            lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane11_issues=5),
            lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane12_issues=5),
            lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane13_issues=5),
            lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane14_issues=5),
            lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane15_issues=5),
            lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane16_issues=5),
            lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane17_issues=5),
            lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane18_issues=5),
            lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane19_issues=5),
            lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane20_issues=5),
            lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane21_issues=5),
            lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane22_issues=5),
            lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane23_issues=5),
            lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane24_issues=5),
            lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane25_issues=5),
            lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane26_issues=5),
            lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane27_issues=5),
            lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane28_issues=5),
            lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane29_issues=5),
            lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane30_issues=5),
            lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane31_issues=5),
            lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane32_issues=5),
            lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane33_issues=5),
            lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane34_issues=5),
            lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane35_issues=5),
            lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane36_issues=5),
            lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane37_issues=5),
            lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane38_issues=5),
            lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane39_issues=5),
            lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane40_issues=5),
            lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane41_issues=5),
            lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane42_issues=5),
            lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane43_issues=5),
            lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane44_issues=5),
            lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane45_issues=5),
            lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane46_issues=5),
            lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane47_issues=5),
            lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane48_issues=5),
            lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane49_issues=5),
            lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane50_issues=5),
            lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane51_issues=5),
            lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane52_issues=5),
            lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane53_issues=5),
            lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane54_issues=5),
            lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane55_issues=5),
            lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane56_issues=5),
            lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane57_issues=5),
            lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane58_issues=5),
            lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane59_issues=5),
            lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane60_issues=5),
            lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane61_issues=5),
            lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane62_issues=5),
            lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane63_issues=5),
            lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane64_issues=5),
            lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane65_issues=5),
            lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane66_issues=5),
            lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane67_issues=5),
            lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane68_issues=5),
            lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane69_issues=5),
            lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane70_issues=5),
            lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane71_issues=5),
            lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane72_issues=5),
            lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane73_issues=5),
            lambda d: d["measure"]["prefetch_cache"].update(decode_stream_phase_lane74_issues=5),
            lambda d: d["parity"]["parity_block"].update(
                prefetch_phase_boundary_stream_phase_lane7_issues=1),
            lambda d: d["parity"]["parity_block"].update(
                prefetch_phase_boundary_stream_phase_lane8_issues=1),
            lambda d: d["parity"]["parity_block"].update(
                prefetch_phase_boundary_stream_phase_lane9_issues=1),
            lambda d: d["parity"]["parity_block"].update(
                prefetch_phase_boundary_stream_phase_lane10_issues=1),
            lambda d: d["parity"]["parity_block"].update(
                prefetch_phase_boundary_stream_phase_lane11_issues=1),
            lambda d: d["parity"]["parity_block"].update(
                prefetch_phase_boundary_stream_phase_lane12_issues=1),
            lambda d: d["parity"]["parity_block"].update(
                prefetch_phase_boundary_stream_phase_lane13_issues=1),
            lambda d: d["parity"]["parity_block"].update(
                prefetch_phase_boundary_stream_phase_lane14_issues=1),
            lambda d: d["parity"]["parity_block"].update(
                prefetch_phase_boundary_stream_phase_lane15_issues=1),
            lambda d: d["parity"]["parity_block"].update(
                prefetch_phase_boundary_stream_phase_lane16_issues=1),
            lambda d: d["parity"]["parity_block"].update(
                prefetch_phase_boundary_stream_phase_lane17_issues=1),
            lambda d: d["parity"]["parity_block"].update(
                prefetch_phase_boundary_stream_phase_lane18_issues=1),
            lambda d: d["parity"]["parity_block"].update(
                prefetch_phase_boundary_stream_phase_lane19_issues=1),
            lambda d: d["parity"]["parity_block"].update(
                prefetch_phase_boundary_stream_phase_lane20_issues=1),
            lambda d: d["parity"]["parity_block"].update(
                prefetch_phase_boundary_stream_phase_lane21_issues=1),
            lambda d: d["parity"]["parity_block"].update(
                prefetch_phase_boundary_stream_phase_lane22_issues=1),
            lambda d: d["parity"]["parity_block"].update(
                prefetch_phase_boundary_stream_phase_lane23_issues=1),
            lambda d: d["parity"]["parity_block"].update(
                prefetch_phase_boundary_stream_phase_lane24_issues=1),
            lambda d: d["parity"]["parity_block"].update(
                prefetch_phase_boundary_stream_phase_lane25_issues=1),
            lambda d: d["parity"]["parity_block"].update(
                prefetch_phase_boundary_stream_phase_lane26_issues=1),
            lambda d: d["parity"]["parity_block"].update(
                prefetch_phase_boundary_stream_phase_lane27_issues=1),
            lambda d: d["parity"]["parity_block"].update(
                prefetch_phase_boundary_stream_phase_lane28_issues=1),
            lambda d: d["parity"]["parity_block"].update(
                prefetch_phase_boundary_stream_phase_lane29_issues=1),
            lambda d: d["parity"]["parity_block"].update(
                prefetch_phase_boundary_stream_phase_lane30_issues=1),
            lambda d: d["parity"]["parity_block"].update(
                prefetch_phase_boundary_stream_phase_lane31_issues=1),
            lambda d: d["parity"]["parity_block"].update(
                prefetch_phase_boundary_stream_phase_lane32_issues=1),
            lambda d: d["parity"]["parity_block"].update(
                prefetch_phase_boundary_stream_phase_lane33_issues=1),
            lambda d: d["parity"]["parity_block"].update(
                prefetch_phase_boundary_stream_phase_lane34_issues=1),
            lambda d: d["parity"]["parity_block"].update(
                prefetch_phase_boundary_stream_phase_lane35_issues=1),
            lambda d: d["parity"]["parity_block"].update(
                prefetch_phase_boundary_stream_phase_lane36_issues=1),
            lambda d: d["parity"]["parity_block"].update(
                prefetch_phase_boundary_stream_phase_lane37_issues=1),
            lambda d: d["measure"]["prefetch_cache"].update(decode_misses=1),
            lambda d: d["measure"]["prefetch_cache"].update(hitpath="linear_scan"),
            lambda d: d["measure"]["prefetch_cache"].update(prefetch_stream=False),
            lambda d: d["measure"]["prefetch_cache"].update(h2d_bytes_exact=False),
            lambda d: d["measure"]["prefetch_cache"].update(decode_h2d_bytes=1),
            lambda d: d["measure"]["prefetch_cache"].update(decode_hits=448),
            lambda d: d["measure"]["prefetch_cache"].update(decode_prefetches=0),
            lambda d: d["measure"]["prefetch_cache"].update(used_bytes_max=25264129),
            lambda d: d["measure"]["prefetch_cache"].update(used_bytes_max=999999),
            lambda d: d["parity"]["parity_block"].update(dequant_calls=31),
            lambda d: d["parity"]["parity_block"]["rows_detail"][0].pop("prefetch_rel"),
            lambda d: d["mixed_family_guards"].update(peer_mode_allowed_uniform=False),
            lambda d: d["mixed_family_guards"].update(uniform_cache_allowed_uniform=False),
            lambda d: d["mixed_family_guards"].update(sized_cache_allowed=False),
            lambda d: d["mixed_family_guards"].update(engine_staging_mismatch_refused=False),
            lambda d: d["mixed_family_guards"].pop("v8_peer_refusal_empty_uniform"),
            lambda d: d["mixed_family_guards"].pop("v8_uniform_open_allowed"),
            lambda d: d["mixed_family_guards"].pop("v8_sized_open_allowed"),
            lambda d: d["mixed_family_guards"]["scheduled_bounds"].update(staged_matrices=99),
            lambda d: d["measure"]["decode"]["staged"].update(h2d_bytes_decode=1),
            lambda d: d["measure"]["h2d_bytes"]["resident"].update(load=1),
            lambda d: d["measure"]["decode"]["resident"].update(decode_gemm_calls=1023),
            lambda d: d["measure"]["decode"]["staged"].update(decode_resolve_calls=1),
            lambda d: d["measure"].update(prefill={"resident": {}}),
            lambda d: d["measure"]["decode"]["resident"].update(decode_gemm_calls=1),
            lambda d: d["measure"].update(setup_s=0.0),
            lambda d: d["measure"].update(threads=0),
            lambda d: d["measure"]["load_s"].update(resident=0.0),
            lambda d: d["fail_closed_negctls"].update(runtime=[]),
            lambda d: d["fail_closed_negctls"].update(all_rc1=False),
            lambda d: d["fail_closed_negctls"]["planted"][0].update(rc=0),
            lambda d: d["switches"].update(registered=853),
            lambda d: d["doc_citations"].update({"pass": False}),
            lambda d: d["prevalidation"].update(admission_ready=False),
            lambda d: d["prevalidation"].update(compile_mode="lightweight_node3_prevalidation"),
            lambda d: d["prevalidation"]["source_identity"].update({"tools/exl3_expert_offload_decode_cache_prefetch_r87.py": "0" * 64}),
            lambda d: d["prevalidation"]["binaries"].popitem(),
            lambda d: d["prevalidation"].pop("hipcc_compile_only"),
            lambda d: d["prevalidation"]["hipcc_compile_only"].update(probe_sha256="0" * 64),
            lambda d: d["prevalidation"]["hipcc_compile_only"].update(offload_arch="gfx90a"),
            lambda d: d["prevalidation"].pop("sdk_fields"),
            lambda d: d["prevalidation"]["sdk_fields"]["negctl_runtime_resolved_libhipblas"].update(ok=False),
            lambda d: d["prevalidation"]["sdk_fields"]["negctl_runtime_resolved_libhipblas"].update(
                not_under_opt_rocm=False),
            lambda d: d["parity"]["parity_block"].update(dequant_max_rel=float("nan")),
            lambda d: d["parity"]["parity_block"].update(dequant_max_rel=-0.001),
            lambda d: d["parity"]["parity_block"].update(gemm_max_rel=float("inf")),
            lambda d: d["gpu_gate_receipt"].update(psi_mem_avg10_max=6.0),
            lambda d: d["gpu_gate_receipt"].update(mem_available_min_gib=1.9),
            lambda d: d["gpu_gate_receipt"].update(gpu_busy_pct={"mean": 19.9}),
            lambda d: d["gpu_gate_receipt"].update(gpu_active_ratio=0.49),
            lambda d: d["gpu_gate_receipt"].update(flags=["LOW_GPU_UTIL"]),
            lambda d: d["gpu_gate_receipt"].update(flags=["NO_GPU_SENSOR"]),
            lambda d: d["isolation"].update(cleanup_verified=False),
            lambda d: d["isolation"].update(hud_restored=False),
            lambda d: d["isolation"].update(exit_rc=1),
            lambda d: d["isolation"].update(stopped_services="nope"),
            lambda d: d["isolation"].update(psi_max=6.0),
            lambda d: d["isolation"].update(window_ack=""),
            lambda d: d.update(isolation_verified=False),
            lambda d: d["fixture"].update(sha256="0" * 64),
            lambda d: d["fixture"].update(real_source_verified=False),
            lambda d: d["fixture"].update(mock_source=True),
            lambda d: d["fixture"].update(source_pack_sha256="0" * 64),
            lambda d: d["fixture"].update(deterministic=False),
            lambda d: d["model_config"].update(n_embd=512),
            lambda d: d["expert_blobs"][1].update(blob_bytes=1),
            lambda d: d.update(outer_gpu_gate_receipt="wrong.json"),
            lambda d: d["parity"]["negctls"].update(cases=[]),
            lambda d: d["parity"]["parity_block"]["rows_detail"].pop(),
        ]
        for i, mut in enumerate(muts):
            bad = good_receipt()
            mut(bad)
            ok, _ = V.validate_gate_receipt_obj(bad)
            self.assertFalse(ok, f"mutation {i} was accepted")

    def test_parity_and_measure_receipt_validators(self):
        g = good_receipt()
        par_raw = {
            "ok": True, "mode": "parity", "setup_s": 0.02, "threads": 8,
            "mixed_family_guards": g["mixed_family_guards"],
            "parity": g["parity"]["parity_block"],
            "expert_blobs": V.EXPECTED_BLOBS,
            "negctls": g["parity"]["negctls"],
        }
        self.assertTrue(V.validate_parity_receipt_obj(par_raw)[0])
        raw = {
            "ok": True, "mode": "measure", "pass_class": "MEASURE", "setup_s": 0.03, "threads": 8,
            "mixed_family_guards": g["mixed_family_guards"],
            "load_s": g["measure"]["load_s"],
            "decode": g["measure"]["decode"], "h2d_bytes": g["measure"]["h2d_bytes"],
            "cache": g["measure"]["cache"], "prefetch_cache": g["measure"]["prefetch_cache"],
            "comparison": g["measure"]["comparison"],
            "expert_blobs": V.EXPECTED_BLOBS,
        }
        self.assertTrue(V.validate_measure_receipt_obj(raw)[0])
        bad = copy.deepcopy(raw)
        bad["h2d_bytes"]["staged"]["decode"] = 1
        self.assertFalse(V.validate_measure_receipt_obj(bad)[0])
        bad2 = copy.deepcopy(raw)
        bad2["prefill"] = {"resident": {}}
        self.assertFalse(V.validate_measure_receipt_obj(bad2)[0])

    def test_decode_cap3_eviction_counter_regression(self):
        # Regression: decode cache arm is cap-3 LRU over the 4-expert working set.  Validator must require
        # exact frozen hit/miss/eviction/lookup counters (448/64/61/512), h2d=64*blob, cap-3 config, and
        # refuse global/wrong/no-eviction counters fail-closed.
        g = good_receipt()
        raw = {
            "ok": True, "mode": "measure", "pass_class": "MEASURE", "setup_s": 0.03, "threads": 8,
            "mixed_family_guards": g["mixed_family_guards"],
            "load_s": g["measure"]["load_s"],
            "decode": g["measure"]["decode"], "h2d_bytes": g["measure"]["h2d_bytes"],
            "cache": g["measure"]["cache"], "prefetch_cache": g["measure"]["prefetch_cache"],
            "comparison": g["measure"]["comparison"],
            "expert_blobs": V.EXPECTED_BLOBS,
        }
        self.assertTrue(V.validate_measure_receipt_obj(raw)[0])
        bad = copy.deepcopy(raw)
        bad["decode"]["cached"].update(cache_hits=512, cache_misses=0, cache_evictions=0,
                                       cache_lookups=512)
        ok, err = V.validate_measure_receipt_obj(bad)
        self.assertFalse(ok)
        self.assertIn("hit/miss/eviction", err)
        bad2 = copy.deepcopy(raw)
        bad2["decode"]["cached"].update(h2d_bytes_decode=0)
        self.assertFalse(V.validate_measure_receipt_obj(bad2)[0])
        bad3 = copy.deepcopy(raw)
        bad3["cache"].update(max_slots=4)
        self.assertFalse(V.validate_measure_receipt_obj(bad3)[0])
        bad4 = copy.deepcopy(raw)
        bad4["decode"]["staged"].update(decode_tok_s=999.0)
        self.assertFalse(V.validate_measure_receipt_obj(bad4)[0])

    def test_r24_phase_boundary_hybrid_counters_and_config_refused(self):
        # R87 regression: multi-stream phase-aware adaptive-window arm frozen counters
        # (hits=512, misses=0, evictions=61, lookups=512, prefetches=64, prefetch_hits=64,
        # adaptive_switches=0, epoch_switches=1, final_epoch_dispatches=32, final_lookahead=3,
        # phase_boundary_issues=62, issues d1=0/d2=0/d3=0, prime=2, h2d=64*blob=404226048) and cache config
        # (initial/min/max lookahead 3/2/3, adaptive_epoch_dispatches=16, phase_len=16,
        # phase_boundary_window=2, stream_priming=true, direct-indexed slot table, side prefetch stream).
        g = good_receipt()
        raw = {
            "ok": True, "mode": "measure", "pass_class": "MEASURE", "setup_s": 0.03, "threads": 8,
            "mixed_family_guards": g["mixed_family_guards"],
            "load_s": g["measure"]["load_s"],
            "decode": g["measure"]["decode"], "h2d_bytes": g["measure"]["h2d_bytes"],
            "cache": g["measure"]["cache"], "prefetch_cache": g["measure"]["prefetch_cache"],
            "comparison": g["measure"]["comparison"],
            "expert_blobs": V.EXPECTED_BLOBS,
        }
        self.assertTrue(V.validate_measure_receipt_obj(raw)[0])
        bad = copy.deepcopy(raw)
        bad["decode"]["prefetch"].update(cache_hits=496, cache_misses=16, cache_prefetches=0,
                                         cache_prefetch_hits=0)
        self.assertFalse(V.validate_measure_receipt_obj(bad)[0])
        bad2 = copy.deepcopy(raw)
        bad2["prefetch_cache"].update(hitpath="linear_scan")
        self.assertFalse(V.validate_measure_receipt_obj(bad2)[0])
        bad3 = copy.deepcopy(raw)
        bad3["prefetch_cache"].update(h2d_bytes_exact=False)
        self.assertFalse(V.validate_measure_receipt_obj(bad3)[0])
        bad4 = copy.deepcopy(raw)
        bad4["decode"]["prefetch"].update(decode_tok_s=1.0)
        self.assertFalse(V.validate_measure_receipt_obj(bad4)[0])
        bad5 = copy.deepcopy(raw)
        bad5["h2d_bytes"]["prefetch"]["decode"] = 1
        self.assertFalse(V.validate_measure_receipt_obj(bad5)[0])


if __name__ == "__main__":
    unittest.main()
