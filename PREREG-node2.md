# FROZEN PREREG-node2 — UnbiasedHalo `exl3-dense-lfm3-subset` [Real LFM3 dense-EXL3 subset parity]

Status: **frozen node3 prep; NOT RUN on node2. Requires node2 CPU BUILD slot (probe compile) + orchestrator window
admission for the bounded host parity phase.**  Branch `feat/exl3-dense-lfm3-subset` off `29ad7b3b0`; worktree
`/home/ctmar/work/wt/unbiased-halo/exl3-dense-lfm3-subset`; scratch
`/home/ctmar/scratch/unbiased-halo/exl3-dense-lfm3-subset`.  No `.codegraph/` (targeted `rg`/reads).  NO node3
heavy compile, NO node2 GPU/weights/downloads, NO live/prod change, NO merge/done.

Pack availability (node3 RO scan): real W1 canonical pack **`lfm3_q4.exl3pack` is NOT present on node3** (only an
archived synthetic LFM3-shaped pack `gate-synth/lfm3.exl3pack`, used only for selection/dry-run self-test).  Real
gate reads the existing node2 W1 stage pack (NO downloads): primary
`/home/ctmar/scratch/unbiased-halo/5d640a-path-a-prep/node2-gate/lfm3_q4.exl3pack`, secondary
`/home/ctmar/scratch/unbiased-halo/270c54-exl3-quant/lfm3_q4.exl3pack`; if absent the parity phase fails closed
`canonical pack not found` (no synthetic substitute, no download).

## 1. Frozen source identity (node3 branch)

| File | sha256 |
|---|---|
| `tools/exl3_dense_lfm3_subset_probe.cpp` | `fa6b5a89108f176051def281a4466126a4dd7352dbb47757adcdd2e01b2284c7` |
| `tools/exl3_dense_lfm3_subset.py` | `55aa9fe5f238e240503fd919b57fcbd46e57c11a78cbd3cf5b8907cf5a5b7e97` |
| `tools/test_exl3_dense_lfm3_subset.py` | `70bd7a95a145add88b2096377904ceb3545a36e2458409f5837a2223bab9d159` |
| `tools/exl3_dense_lfm3_subset_prevalidate.py` | `6c322551abfc1ca10180f2b2ee9377cebb0176f239ef5e081f01e7ea26ce01a9` |
| `include/strata/prefill/exl3_dense_wiring.hpp` | `c8f49fcd09b39747856fe0535a2b081f2c21c3824bf48250975d151174029826` |
| `src/prefill/exl3_dense_wiring.cpp` | `441c385e2d808fa40c4c6886b1dbd53036cdc445ab7ab736163c9fc55b81a5c2` |
| `include/strata/prefill/exl3_dense_dispatch.hpp` | `f7b00168bcdb96eee0e91b7697530b2d8c9760866aad1b6b5ea5e11f2d4da70a` |
| `src/prefill/exl3_dense_dispatch.cpp` | `1be563e5d11e746e15f347d63ea236910431ef1d58fde4164ca0215e699d867b` |

## 2. Frozen selection and thresholds

- Deterministic subset from pack bytes (`--phase select`): candidate layers sorted first `<=8`; dense roles
  `attn_q, attn_o, attn_k, attn_v, mlp_gate, mlp_up, mlp_down`; one matching geometry/K=integer/cb=mul1 matrix per
  layer, `k*n <= 24M` elems, total `<=32M` elems, `<=8` matrices; expert set metadata first `<=2` layouts ×
  experts `0..1` (LFM3 dense expected empty); BF16 dense probe `model.layers.0.self_attn.gate_proj.weight` (or first
  BF16/F16/F32 dense tensor) bytes sha256 + bit-identical reread.
- Frozen thresholds: **dequant max_rel vs independent numpy `exl3_ref.weight` <= 1e-3**; **GEMM/out max_rel
  <= 2e-2**; **`dequant_calls == 1`, `gemm_calls == 1`** per selected matrix per chunk; **repeat dispatch
  bit-identical** (`w16` and `y`); probe fail-closed negctls `missing`, `short_blob`, `corrupt_descriptor` all
  refused; BF16 dense probe sha unchanged.  No threshold relaxation; the PREREG number stands and fixes land in code.

## 3. Prevalidation plan (node2 CPU BUILD slot; no node3 compile)

1. Sync branch to node2 `<NODE2_ROOT>` (e.g. `/home/ctmar/scratch/unbiased-halo/exl3-dense-lfm3-subset-build-src`)
   and verify §1 sha256s.
2. Choose the existing W1 pack (`--pack` primary/secondary path; if absent STOP/record blocker; NO downloads).
3. Compile the probe (host-only, parallelizable with other BUILD work):
   `g++ -std=c++20 -O2 -Wall -Wextra -Werror -Iinclude tools/exl3_dense_lfm3_subset_probe.cpp src/prefill/exl3_dense_wiring.cpp src/prefill/exl3_dense_dispatch.cpp src/core/exl3_loader.cpp src/core/exl3_pack.cpp -o <work>/exl3_dense_lfm3_subset_probe`
4. Lightweight checks: `python3 -m py_compile tools/exl3_dense_lfm3_subset.py tools/test_exl3_dense_lfm3_subset.py`;
   `python3 -m unittest tools/test_exl3_dense_lfm3_subset.py`; `tools/check_switches.py .`;
   `tools/check_doc_citations.py "$PWD"`.
5. Synthetic selection/dry-run receipt (node3 or node2): `python3 tools/exl3_dense_lfm3_subset.py --phase dry-run
   --pack /home/ctmar/archive/dead/20261231-reap/scratch/5d640a-path-a-prep/gate-synth/lfm3.exl3pack` -> JSON with
   `selection_probe.ok=true`; archived in card scratch.
6. Real pack selection receipt: `python3 tools/exl3_dense_lfm3_subset.py --phase select --pack <W1_PACK> --out <work>/subset.json`.
7. Prevalidation receipt tooling: `tools/exl3_dense_lfm3_subset_prevalidate.py` (script-sha-keyed to
   `tools/exl3_dense_lfm3_subset.py` sha `55aa9fe5f238e240503fd919b57fcbd46e57c11a78cbd3cf5b8907cf5a5b7e97`; writes `<scratch>/prevalidation/<sha>.json` and
   `~/house/receipts/prevalidation/<sha>.json`, parsed back before exit).  Lightweight node3 run already produced
   `55aa9fe5f238e240503fd919b57fcbd46e57c11a78cbd3cf5b8907cf5a5b7e97.json` (`ok=true`, `compile_mode="lightweight_node3_prevalidation"`, `admission_ready=false`,
   `requires_probe_compile=true`; 15 checks: py_compile, 6 unit tests with zero skips using an in-test canonical
   LFM3 fixture, switches/docs PASS, deterministic dry-run selection, select receipt, synthetic full-receipt gate
   round-trip + falsy-zero `max_dequant_rel=0.0`, truncated/missing-field/threshold/negctl/gpu_gate-PSI negctls,
   missing/truncated pack refusals).  **Gate admission still requires a fresh node2 BUILD-slot receipt that
   additionally records probe compile rc0 + real W1 pack select/parity under the wrapped gpu_gate receipt**; the
   lightweight receipt explicitly sets `admission_ready=false` and cannot admit the gate alone.

## 4. Frozen node2 parity command (host/CPU; wrap with node2-run + gpu_gate where admitted)

```bash
# compile (node2 BUILD slot, full width allowed)
ssh node2 'timeout --kill-after=5 600 g++ -std=c++20 -O2 -Wall -Wextra -Werror -I/home/ctmar/scratch/unbiased-halo/exl3-dense-lfm3-subset-build-src/include /home/ctmar/scratch/unbiased-halo/exl3-dense-lfm3-subset-build-src/tools/exl3_dense_lfm3_subset_probe.cpp /home/ctmar/scratch/unbiased-halo/exl3-dense-lfm3-subset-build-src/src/prefill/exl3_dense_wiring.cpp /home/ctmar/scratch/unbiased-halo/exl3-dense-lfm3-subset-build-src/src/prefill/exl3_dense_dispatch.cpp /home/ctmar/scratch/unbiased-halo/exl3-dense-lfm3-subset-build-src/src/core/exl3_loader.cpp /home/ctmar/scratch/unbiased-halo/exl3-dense-lfm3-subset-build-src/src/core/exl3_pack.cpp -o /tmp/exl3_dense_lfm3_subset_probe'
# parity pass (wrapped; cheap-first; host only, no GPU; uses existing W1 pack, NO downloads)
ssh node2 'timeout --kill-after=5 1800 python3 ~/house/jigs/node2-run.py --mode script --max-jobs 4 --timeout 1500 -- python3 ~/house/jigs/gpu_gate.py --gate exl3-dense-lfm3-subset --phase parity --out ~/scratch/house/node2-gpu-gates -- python3 /home/ctmar/scratch/unbiased-halo/exl3-dense-lfm3-subset-build-src/tools/exl3_dense_lfm3_subset.py --phase parity --pack /home/ctmar/scratch/unbiased-halo/5d640a-path-a-prep/node2-gate/lfm3_q4.exl3pack --probe /tmp/exl3_dense_lfm3_subset_probe --workdir /tmp/exl3_dense_lfm3_subset_work --gate-out /home/ctmar/scratch/house/node2-gpu-gates'
# gate aggregate
ssh node2 'timeout --kill-after=5 60 python3 /home/ctmar/scratch/unbiased-halo/exl3-dense-lfm3-subset-build-src/tools/exl3_dense_lfm3_subset.py --phase gate --receipt /home/ctmar/scratch/house/node2-gpu-gates/exl3_dense_lfm3_subset_receipt.json'
```

Gates: probe compile rc0; parity phase rc0 and `receipt.ok=true`; `selected_n>=1`; every row `ok=true`,
`dequant_rel<=1e-3`, `gemm_rel<=2e-2`, `dequant_calls==1`, `gemm_calls==1`, `repeat_bitwise==true`; probe
`ok=true`, `failed=0`, negctls `missing/short_blob/corrupt_descriptor` all refused (`negctls.ok=true`); grown
gpu_gate receipt `exit_code==0`, `samples_n>=1`, `psi_mem_avg10_max<=5.0`, `mem_available_min_gib>=2.0`;
BF16 dense probe bytes bit-identical; expert set consistent (LFM3 `expert_layouts_present==0`, `expert_set==[]`
expected; any expert layouts recorded, not silently dropped).

## 5. Resource safety and teardown

Host/CPU only; no GPU work, no model/weight downloads, no service stop/start.  Preflight/monitor abort if PSI
memory avg10 >5.0 or MemAvailable <2.0 GiB.  Work dirs `/tmp/exl3_dense_lfm3_subset_*` removed at teardown unless
`--keep-work`; receipts remain under `--gate-out`/card scratch.  No node2 GPU/perf claim by this prep card.
