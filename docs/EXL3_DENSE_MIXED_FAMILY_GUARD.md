# Dense-EXL3 + expert-EXL3 mixed-family guard invariants (card `1d5422`)

Status: **RO + host tests landed on node3; NO node2 GPU/heavy compile, NO downloads/weights, NO merge/done.**
Branch `feat/1d5422-dense-mixed-family-guard` off `main 69e8d408e`; worktree
`/home/ctmar/work/wt/unbiased-halo/1d5422-dense-mixed-family-guard`; scratch
`/home/ctmar/scratch/unbiased-halo/1d5422-dense-mixed-family-guard`.  No `.codegraph/` index exists in this repo,
so targeted `rg`/reads were used.

## 1. RO findings (guards present, now locked by host tests)

This card is quality-neutral and host-only.  No product code or environment switch was changed; the existing
default-off/opt-in seams already implement the mixed-family boundaries, so the deliverable is a deterministic
synthetic canonical `UHX3PACK v1` fixture + host test that exercises them together and planted negctls that prove
the guards have teeth.

`tests/prefill/exl3_mixed_family_guard_test.cpp` builds a 5-layer synthetic LFM3-shaped canonical pack:

| Layer | Family placement |
|---|---|
| 0 | dense-EXL3 only (attention q/k/v/o + MLP w1/w3/w2, K=4 mul1) |
| 1 | expert-EXL3 only (2 experts, mixed-rate v8: non-uniform types/blob sizes/strides) |
| 2 | **both** dense-EXL3 (complete 7-role set) and expert-EXL3 (2 uniform experts) |
| 3 | non-EXL3 raw dense only (default-off fallback) |
| 4 | absent (default-off) |

## 2. Invariants covered

1. **Mixed-family placement / default-off fallback**
   - `build_exl3_dense_loader_host` binds layers 0 and 2 only; `build_exl3_prefill_bindings` binds layers 1 and 2
     only; shared layer 2 carries both families without either binding corrupting the other.
   - Non-EXL3 layer 3 and absent layer 4 resolve `is_exl3=false`; `try_dispatch_dense_callsite` returns
     `handled=false` with zero EXL3 resolve/dequant/GEMM hook calls and `memcmp`-identical output to the baseline.
     `nullptr` dense host returns `handled=false` and leaves the output unchanged.
2. **Peer / uniform-profile refusals fail closed**
   - Non-uniform v8 layer 1 (and mixed layer sets containing it) is refused by `peer_refusal_reason`,
     `v8_peer_open_verdict`, `validate_exl3_prefill_host(peer_mode=true)`, and
     `v8_uniform_cache_open_verdict`; sized-cache mode stays allowed.
   - Uniform v8 layer 2 alone is allowed for peer mode and uniform cache open.
   - Per-layer-uniform-but-different blob sizes are refused by uniform cache open and allowed by sized cache open.
   - Non-uniform v8 with active engine staging/cache is refused by `validate_exl3_prefill_scheduling`; uniform v8
     requires exact staged blob byte match and allows uniform cache.
   - `plan_v8_placement` uses authoritative per-expert record bytes, refuses unknown layer / out-of-range expert /
     duplicate layer, emits per-expert VRAM slots with guard alignment and non-overlapping offsets, and records the
     peer refusal + `expert_profile` caveat in `V8UniformityAudit`.
3. **Scheduled / staged blob bounds**
   - Dense: exact-size `stage_blob` and `stage_device_blob` accepted; null, short and long staged blobs refused;
     scheduled lookup returns exact layout bytes (device pointer preferred); unknown layer yields null/0.
   - Dense dispatch honours the scheduled pointer without resolver calls; scheduled vs resolver outputs are
     bit-identical; short (or zero-length) scheduled dispatch refused.
   - Expert: authoritative v8 record bytes drive dispatch; scheduled vs resolver outputs are bitwise identical;
     short (or zero-length) scheduled expert blob refused.
4. **Active parity / dequant-once**
   - Active dense projections match an independent reference decoder + GEMM: dequant `max_rel <= 1e-3`, GEMM
     `max_rel <= 2e-2`; repeat dispatch is bit-identical; `dequant_calls == 1`, `gemm_calls == 1` per dispatch.
   - Shared layer 2 dense role is active and matches the independent reference (`<= 2e-2`).
   - Expert seam (mixed-rate layer 1 expert 1 and shared layer 2 expert 0) is active with
     `dequant_calls == 1`, `gemm_calls == 2`, `swiglu_calls == 1`; repeat and scheduled-vs-resolver outputs are
     bit-identical.
5. **Fail-closed negctls**
   - 22 named runtime negctls refused fail-closed.
   - 10 planted compile-time negctls each exit rc=1:
     `STRATA_NEGCTL_EXL3_PEER_ALLOW_V8`,
     `STRATA_NEGCTL_EXL3_PREFILL_ALLOW_MIXED_PEER`,
     `STRATA_NEGCTL_EXL3_PREFILL_ALLOW_UNIFORM_CACHE`,
     `STRATA_NEGCTL_EXL3_LAYOUT_IGNORE_UNIFORM`,
     `STRATA_NEGCTL_EXL3_DENSE_FULLPATH_SKIP_SHORT_BLOB`,
     `STRATA_NEGCTL_EXL3_DENSE_FULLPATH_ALLOW_MIXED`,
     `STRATA_NEGCTL_EXL3_DENSE_FULLPATH_SKIP_RANGE`,
     `STRATA_NEGCTL_EXL3_DENSE_WIRING_SKIP_HOST_HOOKS`,
     `STRATA_NEGCTL_EXL3_DENSE_WIRING_ALLOW_MIXED`,
     `STRATA_NEGCTL_EXL3_PLACEMENT_SLOT_OVERLAP`.

## 3. Node3 host evidence

Host-only compile (`g++ -std=c++20 -O2 -Wall -Wextra -Werror -Wno-unknown-pragmas`, no GPU toolchain, no weights):

- `exl3_mixed_family_guard_test`: **92 checks, 0 failed**, `runtime_negctls=22 all_ok=1` (rc 0).
- 10 planted negctl binaries (each `-D<macro>`): **all 10 exit rc=1** with failing checks.
- `python3 tools/check_switches.py .`: **PASS 852 registered == 852 reads, ceiling 852** (zero new env switches).
- `python3 tools/check_doc_citations.py "$PWD"`: **PASS 42 anchors / 90 citations**.
- No node2 GPU/tiny device gate is needed for this host-only guard card; frozen PREREG is in
  `docs/EXL3_DENSE_MIXED_FAMILY_GUARD_PREREG.md` (with the amendment rule for any future tiny/device gate).
