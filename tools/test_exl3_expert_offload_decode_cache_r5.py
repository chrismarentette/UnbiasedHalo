#!/usr/bin/env python3
"""Unit tests for card b9fac8 (exl3-expert-offload-decode-cache-r5) fixture/selection/validator (no GPU, no downloads)."""
from __future__ import annotations
import copy, pathlib, sys, tempfile, unittest

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import exl3_expert_offload_decode_cache_r5 as V  # noqa: E402


def _sha_live(rel):
    p = ROOT / rel
    return V.sha256_file(p) if p.is_file() else None


def good_receipt() -> dict:
    exp_h2d = V.expected_h2d_bytes(V.EXPECTED_BLOBS)

    def arm(name, load_s, phase):
        cache = {"prefill": {"hits": 252, "misses": 4, "evictions": 0, "lookups": 256},
                 "decode": {"hits": 512, "misses": 0, "evictions": 0, "lookups": 512}}[phase]
        pf = {"prefill": {"hits": 252, "misses": 4, "evictions": 0, "lookups": 256, "waits": 256},
              "decode": {"hits": 512, "misses": 0, "evictions": 0, "lookups": 512, "waits": 512}}[phase]
        return {
            "load_s": load_s,
            "prefill_s": 0.5, "decode_s": 0.25,
            "prefill_tok_s": 2048.0, "decode_tok_s": 256.0,
            "prefill_tokens": 128, "prefill_chunks": 4, "prefill_chunk_tokens": 32,
            "prefill_repeats": 16, "prefill_dispatches": 256,
            "decode_steps": 64, "decode_repeats": 4, "decode_dispatches": 512,
            "prefill_dequant_calls": 256, "prefill_gemm_calls": 512, "prefill_swiglu_calls": 256,
            "decode_dequant_calls": 512, "decode_gemm_calls": 1024, "decode_swiglu_calls": 512,
            "prefill_resolve_calls": 256 if name == "resident" else 0,
            "decode_resolve_calls": 512 if name == "resident" else 0,
            "prefill_cache_hits": cache["hits"] if name == "cached" else 0,
            "prefill_cache_misses": cache["misses"] if name == "cached" else 0,
            "prefill_cache_evictions": cache["evictions"] if name == "cached" else 0,
            "prefill_cache_lookups": cache["lookups"] if name == "cached" else 0,
            "decode_cache_hits": cache["hits"] if name == "cached" else 0,
            "decode_cache_misses": cache["misses"] if name == "cached" else 0,
            "decode_cache_evictions": cache["evictions"] if name == "cached" else 0,
            "decode_cache_lookups": cache["lookups"] if name == "cached" else 0,
            "cache_hits": cache["hits"] if name == "cached" else 0,
            "cache_misses": cache["misses"] if name == "cached" else 0,
            "cache_evictions": cache["evictions"] if name == "cached" else 0,
            "cache_lookups": cache["lookups"] if name == "cached" else 0,
            "prefetch_hits": pf["hits"] if name == "prefetch" else 0,
            "prefetch_misses": pf["misses"] if name == "prefetch" else 0,
            "prefetch_evictions": pf["evictions"] if name == "prefetch" else 0,
            "prefetch_lookups": pf["lookups"] if name == "prefetch" else 0,
            "prefetch_sync_waits": pf["waits"] if name == "prefetch" else 0,
            "h2d_bytes_load": exp_h2d[name]["load"],
            "h2d_bytes_prefill": exp_h2d[name]["prefill"],
            "h2d_bytes_decode": exp_h2d[name]["decode"],
            "h2d_bytes_total": exp_h2d[name]["total"],
            "staged": name == "staged", "cached": name == "cached",
            "prefetch": name == "prefetch", "ok": True,
        }

    rows_detail = [
        {"layer": l, "expert": e, "dequant_rel": 1e-4, "gemm_rel": 1e-3, "cross_arm_rel": 0.0,
         "cached_rel": 0.0, "repeat_bitwise": True, "cross_arm_bitwise": True, "ok": True}
        for l in range(2) for e in range(2)
    ]
    parity_block = {
        "ok": True, "dequant_max_rel": 1e-4, "gemm_max_rel": 1e-3, "cross_arm_max_rel": 0.0,
        "cached_max_rel": 0.0,
        "dequant_once": True, "repeat_bitwise": True, "cross_arm_bitwise": True, "finite": True,
        "cached_ok": True, "cached_repeat_bitwise": True, "cached_cross_arm_bitwise": True,
        "prefetch_max_rel": 0.0, "prefetch_ok": True, "prefetch_repeat_bitwise": True,
        "prefetch_cross_arm_bitwise": True,
        "prefetch_parity_lookups": 8, "prefetch_parity_hits": 4, "prefetch_parity_misses": 4,
        "prefetch_parity_evictions": 0, "prefetch_parity_sync_waits": 8,
        "prefetch_parity_h2d_bytes": V.TOTAL_BLOB_BYTES,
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
    driver_sha = _sha_live("tools/exl3_expert_offload_decode_cache_r5_prereg.py")
    probe_sha = _sha_live("tools/exl3_expert_offload_decode_cache_r5_probe.cu")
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
            "ok": True, "prefill_perf_claimed": False, "setup_s": 0.03, "threads": 8,
            "load_s": {"resident": 0.10, "staged": 0.11, "cached": 0.12, "prefetch": 0.13,
                       "pack_guard_s": 0.01},
            "prefill": {"resident": arm("resident", 0.10, "prefill"),
                        "staged": arm("staged", 0.11, "prefill"),
                        "cached": arm("cached", 0.12, "prefill"),
                        "prefetch": arm("prefetch", 0.13, "prefill")},
            "decode": {"resident": arm("resident", 0.10, "decode"),
                       "staged": arm("staged", 0.11, "decode"),
                       "cached": arm("cached", 0.12, "decode"),
                       "prefetch": arm("prefetch", 0.13, "decode")},
            "h2d_bytes": {"resident": copy.deepcopy(exp_h2d["resident"]),
                          "staged": copy.deepcopy(exp_h2d["staged"]),
                          "cached": copy.deepcopy(exp_h2d["cached"]),
                          "prefetch": copy.deepcopy(exp_h2d["prefetch"])},
            "cache": {
                "ok": True, "max_slots": 4, "slot_bytes": 6316032, "max_cache_bytes": 4 * 6316032,
                "policy": "lru_deterministic", "used_bytes_max": V.TOTAL_BLOB_BYTES,
                "prefill_hits": 252, "prefill_misses": 4, "prefill_evictions": 0,
                "decode_hits": 512, "decode_misses": 0, "decode_evictions": 0,
            },
            "prefetch": {
                "ok": True, "max_slots": 4, "slot_bytes": 6316032,
                "max_cache_bytes": 4 * 6316032, "policy": "lru_deterministic",
                "used_bytes_max": V.TOTAL_BLOB_BYTES,
                "prefill_hits": 252, "prefill_misses": 4, "prefill_evictions": 0,
                "prefill_lookups": 256, "prefill_sync_waits": 256,
                "decode_hits": 512, "decode_misses": 0, "decode_evictions": 0,
                "decode_lookups": 512, "decode_sync_waits": 512,
                "prefill_h2d_bytes": V.TOTAL_BLOB_BYTES, "decode_h2d_bytes": 0,
            },
            "comparison": {
                "prefill_perf_claimed": False, "decode_only_perf": True,
                "cache_prefill_not_slower": True, "cache_decode_not_slower": True,
                "prefetch_prefill_not_slower": True, "prefetch_decode_not_slower": True,
                "prefill_cached_vs_staged_ratio": 1.0, "decode_cached_vs_staged_ratio": 1.0,
                "prefill_cached_vs_resident_ratio": 1.0, "decode_cached_vs_resident_ratio": 1.0,
                "prefill_prefetch_vs_staged_ratio": 1.0, "decode_prefetch_vs_staged_ratio": 1.0,
                "prefill_prefetch_vs_cached_ratio": 1.0, "decode_prefetch_vs_cached_ratio": 1.0,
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
        self.assertGreater(self.sub["expected_h2d_bytes"]["staged"]["prefill"], 0)
        self.assertGreater(self.sub["expected_h2d_bytes"]["staged"]["decode"], 0)
        self.assertEqual(self.sub["expected_h2d_bytes"]["cached"]["total"], V.TOTAL_BLOB_BYTES)
        self.assertEqual(self.sub["expected_h2d_bytes"]["cached"]["prefill"], V.TOTAL_BLOB_BYTES)
        self.assertEqual(self.sub["expected_h2d_bytes"]["cached"]["decode"], 0)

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
            lambda d: d["measure"]["prefill"]["cached"].update(h2d_bytes_prefill=1),
            lambda d: d["measure"]["decode"]["cached"].update(h2d_bytes_decode=1),
            lambda d: d["measure"]["prefill"]["cached"].update(cache_hits=251),
            lambda d: d["measure"]["cache"].update(max_slots=3),
            lambda d: d["measure"]["cache"].update(used_bytes_max=25264129),
            lambda d: d["measure"]["cache"].update(used_bytes_max=999999),
            lambda d: d["measure"]["decode"]["cached"].update(decode_tok_s=1.0),
            lambda d: d["measure"]["comparison"].update(ok=False),
            lambda d: d["measure"].update(prefill_perf_claimed=True),
            lambda d: d["measure"]["comparison"].update(prefill_perf_claimed=True),
            lambda d: d["measure"]["comparison"].update(decode_only_perf=False),
            lambda d: d["measure"]["prefill"]["prefetch"].update(prefetch_hits=251),
            lambda d: d["measure"]["prefill"]["prefetch"].update(prefetch_sync_waits=255),
            lambda d: d["measure"]["prefetch"].update(prefill_misses=3),
            lambda d: d["measure"]["prefetch"].update(used_bytes_max=25264129),
            lambda d: d["measure"].pop("prefetch"),
            lambda d: d["measure"]["prefetch"].update(ok=False),
            lambda d: d["parity"]["parity_block"].update(prefetch_ok=False),
            lambda d: d["parity"]["parity_block"].update(prefetch_parity_sync_waits=7),
            lambda d: d["mixed_family_guards"].update(peer_mode_allowed_uniform=False),
            lambda d: d["mixed_family_guards"].update(uniform_cache_allowed_uniform=False),
            lambda d: d["mixed_family_guards"].update(sized_cache_allowed=False),
            lambda d: d["mixed_family_guards"].update(engine_staging_mismatch_refused=False),
            lambda d: d["mixed_family_guards"].pop("v8_peer_refusal_empty_uniform"),
            lambda d: d["mixed_family_guards"].pop("v8_uniform_open_allowed"),
            lambda d: d["mixed_family_guards"].pop("v8_sized_open_allowed"),
            lambda d: d["mixed_family_guards"]["scheduled_bounds"].update(staged_matrices=99),
            lambda d: d["measure"]["prefill"]["staged"].update(h2d_bytes_prefill=1),
            lambda d: d["measure"]["decode"]["staged"].update(h2d_bytes_decode=1),
            lambda d: d["measure"]["h2d_bytes"]["resident"].update(load=1),
            lambda d: d["measure"]["prefill"]["resident"].update(prefill_dequant_calls=255),
            lambda d: d["measure"]["decode"]["staged"].update(decode_resolve_calls=1),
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
            lambda d: d["prevalidation"]["source_identity"].update({"tools/exl3_expert_offload_decode_cache_r5.py": "0" * 64}),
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
            "ok": True, "mode": "measure", "prefill_perf_claimed": False, "setup_s": 0.03, "threads": 8,
            "mixed_family_guards": g["mixed_family_guards"],
            "load_s": g["measure"]["load_s"], "prefill": g["measure"]["prefill"],
            "decode": g["measure"]["decode"], "h2d_bytes": g["measure"]["h2d_bytes"],
            "cache": g["measure"]["cache"], "prefetch": g["measure"]["prefetch"],
            "comparison": g["measure"]["comparison"],
            "expert_blobs": V.EXPECTED_BLOBS,
        }
        self.assertTrue(V.validate_measure_receipt_obj(raw)[0])
        bad = copy.deepcopy(raw)
        bad["h2d_bytes"]["staged"]["decode"] = 1
        self.assertFalse(V.validate_measure_receipt_obj(bad)[0])

    def test_per_phase_cache_counter_serialization_regression(self):
        # Regression: raw probe arm_json serialized global cache counters into prefill.cached
        # (hits=4096/misses=0/evictions=0/lookups=4096) while per-phase prefill fields were 508/4/0/512.
        # Validator must require per-phase counters and refuse global/wrong-phase counters fail-closed.
        g = good_receipt()
        raw = {
            "ok": True, "mode": "measure", "prefill_perf_claimed": False, "setup_s": 0.03, "threads": 8,
            "mixed_family_guards": g["mixed_family_guards"],
            "load_s": g["measure"]["load_s"], "prefill": g["measure"]["prefill"],
            "decode": g["measure"]["decode"], "h2d_bytes": g["measure"]["h2d_bytes"],
            "cache": g["measure"]["cache"], "prefetch": g["measure"]["prefetch"],
            "comparison": g["measure"]["comparison"],
            "expert_blobs": V.EXPECTED_BLOBS,
        }
        self.assertTrue(V.validate_measure_receipt_obj(raw)[0])
        bad_pref = copy.deepcopy(raw)
        bad_pref["prefill"]["cached"].update(cache_hits=512, cache_misses=0, cache_evictions=0,
                                             cache_lookups=512)
        ok, err = V.validate_measure_receipt_obj(bad_pref)
        self.assertFalse(ok)
        self.assertIn("prefill.cached cache hit/miss/eviction mismatch", err)
        bad_dec = copy.deepcopy(raw)
        bad_dec["decode"]["cached"].update(cache_hits=252, cache_misses=4, cache_evictions=0,
                                           cache_lookups=256)
        self.assertFalse(V.validate_measure_receipt_obj(bad_dec)[0])
        # Source-mapping regression: probe arm_json must receive explicit phase boolean and pass true for
        # prefill/ false for decode so cached phase counters are emitted per phase (not global).
        src = (ROOT / "tools" / "exl3_expert_offload_decode_cache_r5_probe.cu").read_text()
        self.assertIn("auto arm_json = [&](const ArmResult& a, const char* name, int arm, bool is_pref)",
                      src)
        self.assertIn('arm_json(cch, "cached", 2, true)', src)
        self.assertIn('arm_json(cch, "cached", 2, false)', src)
        self.assertIn('arm_json(pf, "prefetch", 3, true)', src)
        self.assertIn('arm_json(pf, "prefetch", 3, false)', src)
        self.assertNotIn('std::string(name) == "prefill"', src)

    def test_planted_skip_dequant_once_macro_guard_regression(self):
        # Regression from run-62: prior synthetic R2 probe lost the final SKIP_DEQUANT_ONCE planted-fail guard, so the
        # neg_STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_SKIP_DEQUANT_ONCE binary exited rc=0 instead of rc=1
        # when the live seam counters were exactly 1 dequant / 2 GEMM / 1 swiglu per dispatch.
        src = (ROOT / "tools" / "exl3_expert_offload_decode_cache_r5_probe.cu").read_text()
        self.assertIn(
            "#if defined(STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_SKIP_DEQUANT_ONCE)\n"
            "            // Planted negative control: force the dequant-once aggregate verdict false so the binary\n"
            "            // exits rc=1 even when the live seam counters are correct.\n"
            "            dequant_once = false;\n"
            "#endif",
            src,
        )
        self.assertIn("finite_all && dequant_once && counters_ok", src)
        # Every declared planted macro must appear in the probe source and be in the planted negctl list.
        for m in V.PLANTED_NEGCTLS:
            self.assertIn(m, src, f"planted macro missing from probe: {m}")
        self.assertEqual(len(V.PLANTED_NEGCTLS), 10)

    def test_select_rejects_missing_and_truncated(self):
        with self.assertRaises(Exception):
            V.select_subset(self.tmp / "missing.exl3pack")
        trunc = self.tmp / "trunc.exl3pack"
        trunc.write_bytes(self.pack.read_bytes()[:512])
        with self.assertRaises(Exception):
            V.select_subset(trunc)

    def test_guard_merge_measure_missing_v8_and_fail_closed(self):
        g = good_receipt()
        par_mg = g["mixed_family_guards"]
        meas_mg_incomplete = {k: v for k, v in par_mg.items() if not k.startswith("v8_")}
        merged = V.merge_mixed_family_guards(par_mg, meas_mg_incomplete)
        self.assertTrue(merged is not None)
        self.assertTrue(all(merged.get(k) is True for k in
                            ("v8_peer_refusal_empty_uniform", "v8_uniform_open_allowed", "v8_sized_open_allowed")))
        gm = good_receipt()
        gm["mixed_family_guards"] = merged
        ok, errs = V.validate_gate_receipt_obj(gm)
        self.assertTrue(ok, errs)
        # incomplete in BOTH blocks fails closed (raises, never silently drops)
        with self.assertRaises(ValueError):
            V.merge_mixed_family_guards(meas_mg_incomplete, meas_mg_incomplete)
        # missing v8 in the gate receipt itself is refused fail-closed
        bad = good_receipt()
        bad["mixed_family_guards"].pop("v8_peer_refusal_empty_uniform")
        self.assertFalse(V.validate_gate_receipt_obj(bad)[0])
        # conflicting overlapping values fail closed
        conflict = copy.deepcopy(par_mg)
        conflict["default_profile_allowed"] = False
        with self.assertRaises(ValueError):
            V.merge_mixed_family_guards(par_mg, conflict)
        # measure block missing v8 fields is still valid on its own (measure probe shape) and aggregate merge works
        raw_meas = {
            "ok": True, "mode": "measure", "prefill_perf_claimed": False, "setup_s": 0.03, "threads": 8,
            "mixed_family_guards": meas_mg_incomplete,
            "load_s": g["measure"]["load_s"], "prefill": g["measure"]["prefill"],
            "decode": g["measure"]["decode"], "h2d_bytes": g["measure"]["h2d_bytes"],
            "cache": g["measure"]["cache"], "prefetch": g["measure"]["prefetch"],
            "comparison": g["measure"]["comparison"],
            "expert_blobs": V.EXPECTED_BLOBS,
        }
        self.assertTrue(V.validate_measure_receipt_obj(raw_meas)[0])

    def test_driver_gate_assembly_measure_includes_prefetch_regression(self):
        # Regression: gate-runner FAIL b9fac8-20261231T125325Z; driver assemble_gate_receipt omitted the
        # measure.prefetch block, so the fail-closed gate validator refused the aggregate receipt.
        src = (ROOT / "tools" / "exl3_expert_offload_decode_cache_r5_prereg.py").read_text()
        start = src.index("def assemble_gate_receipt")
        idx = src.index('"measure": {', start)
        block = src[idx:idx + 900]
        self.assertIn('"prefetch": meas.get("prefetch")', block)
        self.assertIn('"cache": meas.get("cache")', block)
        self.assertIn('"comparison": meas.get("comparison")', block)
        self.assertIn("assembled measure block missing prefetch", src)

    def test_dry_run_plan(self):
        plan = V.dry_run_plan(self.pack)
        self.assertEqual(plan["gate"], V.EXPECTED_GATE)
        self.assertEqual(plan["thresholds"]["dequant_max_rel"], 1e-3)
        self.assertEqual(plan["thresholds"]["gemm_max_rel"], 2e-2)
        self.assertEqual(plan["thresholds"]["cross_arm_max_rel"], 2e-2)
        self.assertEqual(plan["thresholds"]["gpu_floor_pct"], 20.0)
        self.assertTrue(plan["thresholds"]["decode_only_perf"])
        self.assertFalse(plan["thresholds"]["prefill_perf_claimed"])
        self.assertTrue(plan["selection_probe"]["ok"])


if __name__ == "__main__":
    unittest.main()
