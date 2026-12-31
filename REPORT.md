# REPORT — UnbiasedHalo `ea35cb-dense-mlp-fullpath` [Dense-EXL3 MLP full-path integration — spec/prep only]

Branch: `feat/ea35cb-dense-mlp-fullpath` off `5185101ab` (ea35cb rework)
Worktree: `/home/ctmar/work/wt/unbiased-halo/ea35cb-dense-mlp-fullpath`
Scratch: `/home/ctmar/scratch/unbiased-halo/ea35cb-dense-mlp-fullpath`
Scope: **light node3 prep only** — spec + frozen PREREG draft + prevalidation/plan driver.  NO implementation, NO
node3 heavy compile, NO node2 GPU/weights/downloads, NO live/prod change, NO merge/done.  No `.codegraph/` (targeted
`rg`/reads flagged).

## 1. Deliverables

| File | Role |
|---|---|
| `docs/EXL3_DENSE_MLP_FULLPATH_SPEC.md` | grounded baseline facts + gap beyond ea35cb callsite, scope (loader host from canonical pack + scheduled blobs, device dense dequant-once FP16 hook, prefill MLP gate/up/down full-path wiring preserving swiglu/GEMM arithmetic), out-of-scope, frozen quality-neutral/bit-preserving invariants, planned tests/negctls, prevalidation plan, risks |
| `PREREG-node2.md` | frozen PREREG draft for follow-up implementation card: baseline sha256s, planned files, frozen thresholds (host dequant<=1e-3, GEMM/out<=2e-2, device<=5e-3, dequant-once==1, repeat bitwise, non-EXL3 bit-identical, fail-closed negctls, switches 852==852, doc citations), prevalidation full_compile admission requirement, one-command pass template/wrappers, PSI/mem safety + teardown |
| `tools/exl3_dense_mlp_fullpath.py` | prep driver + one-command gate validator: `--phase dry-run` (plan + baseline hashes/planned files/thresholds/commands/safety), `--phase prevalidate` (lightweight checks + synthetic receipt round-trip/falsy-zero/negctls + script-sha-keyed prep receipt with honest `admission_ready=false`, `implementation_status=spec_only`), `--phase gate --receipt <json>` fail-closed future gate receipt validator |
| `tools/test_exl3_dense_mlp_fullpath.py` | 2 lightweight tests (extended): dry-run plan fields/baseline hashes; validator round-trip/falsy-zero + 22 mutation negctls (thresholds/missing fields/truncated/negctls/PSI/mem/admission/non-EXL3 bit-identical) |

## 1b. Rework 1d3eb8 (validator/schema freeze, non-tautological baseline check, doc fixes)

- **Gate schema + counter units frozen** in spec/PREREG and enforced by validator: `host_parity`/`device`/
  `real_lfm3_subset` require explicit `matrices` M and `chunks` C with `dequant_calls == gemm_calls == M*C`
  (1 dequant + 1 GEMM per matrix per layer per chunk, independent of T), `repeat_bitwise:true`, thresholds
  (host/real dequant<=1e-3, GEMM<=2e-2; device max_rel<=5e-3), host `matrices>=3`; real subset accepts multi-matrix
  M in 1..8 (e.g. 2-matrix 2/2 receipt accepted, wrong counts rejected).
- **Named fail-closed negctls:** receipt now requires `fail_closed_negctls.runtime` entries for all 16 frozen runtime
  names (missing_pack, truncated_pack, missing_descriptor, short_blob, corrupt_descriptor, geometry_mismatch,
  mixed_layout, partial_role, ambiguous_alias_or_overlap, bias_unsupported, short_scratch, short_scheduled_blob,
  padded_stride, missing_hooks, non128_or_halfstep, malformed_host) and `planted` entries for all 8 frozen
  `STRATA_NEGCTL_EXL3_DENSE_FULLPATH_*` macros with rc=1/ok (no self-reported count literal).
- **Non-tautological baseline check:** `--phase prevalidate` parses PREREG §1 frozen sha256 table and compares
  current baseline files against it (mismatch refused); dry-run plan still emits current baseline map.
- **Wrapper collision fixed:** PREREG/spec one-command template uses outer `gpu_gate --phase driver-all`; outer
  receipt `exl3-dense-mlp-fullpath--driver-all.json` is validated as `gpu_gate_receipt`; inner driver phases use
  distinct names (no `--phase gate` filename collision).
- **Loader-host API frozen** in spec/PREREG §2b (build stubs/bindings, make hooks, stage blob, scheduled-blob
  ownership/validity contract). Unit tests extended (multi-matrix/falsy-zero accepted; missing
  dequant_calls/repeat, chunk-count, named-negctl, baseline-drift mutations rejected). New prep receipt
  `84064a037718464f4f39c47d0222762d3d6f2844e47b83ce6d8de185ba28c99b.json` (23 checks PASS,
  `spec_only`, `admission_ready=false`); PREREG §1 hashes re-frozen for driver/test.

## 2. Node3 lightweight evidence (no compile)

- `python3 -m unittest tools/test_exl3_dense_mlp_fullpath.py` -> 2 tests OK.
- `python3 tools/exl3_dense_mlp_fullpath.py --phase dry-run` -> frozen plan JSON (baseline sha256s verified,
  planned files, thresholds, phases, one-command template, safety/teardown).
- `python3 tools/exl3_dense_mlp_fullpath.py --phase prevalidate` -> writes script-sha-keyed prep receipt under
  scratch `prevalidation/84064a037718464f4f39c47d0222762d3d6f2844e47b83ce6d8de185ba28c99b.json` and copies to `~/house/receipts/prevalidation/<driver_sha>.json`
  (`ok=true`, `compile_mode=lightweight_node3_prep_validation`, `implementation_status=spec_only`,
  `admission_ready=false`); checks include py_compile, unit tests zero skips, switches 852==852, doc citations,
  spec/PREREG presence, baseline hashes, synthetic receipt round-trip/falsy-zero and fail-closed negctls.
- `tools/check_switches.py .` PASS 852==852; `tools/check_doc_citations.py "$PWD"` PASS.
- No new env switch; `prefill.cpp` and baseline concurrent code untouched in this prep card (baseline hashes frozen in
  PREREG §1).

## 3. Deferred to follow-up implementation card (NOT RUN)

1. Implement loader host + device dense dequant hook + prefill MLP full-path staged/scheduled blob wiring per spec.
2. Host full-path test + planted negctls + device tiny gate + node2 one-command PREREG driver
   (`tools/exl3_dense_mlp_fullpath_prereg.py`).
3. Node2 CPU BUILD slot full_compile prevalidation receipt (`admission_ready=true`) then frozen gate with conditional
   real LFM3 subset (existing W1 `lfm3_q4.exl3pack`, NO downloads); no GPU/perf claim from this prep card.
