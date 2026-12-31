# EXL3 W3 integration gate (card `6f3272`)

Status (node3): **minimal integration call-sites wired; host tests + PREREG runner ready; node2 device gate NOT RUN**
(no node2 job/GPU started by this worker; execution waits for orchestrator admission/window in queue after W2/W1b).

Scope is deliberately a **bounded synthetic/small-tensor integration harness**, not a full LFM3 engine path:

- It proves the merged loader (`load_exl3_pack` / canonical `Exl3Pack` v8 expert records + dense descriptors),
  the prompt orchestration (`run_exl3_prompt_expert`), and the kernel hooks (`dequant_expert_f16`,
  `resolve_expert`, FP16 GEMM/swiglu + Wave32 decode) execute end-to-end on a tiny deterministic canonical
  `UHX3PACK` fixture generated in code (128x128 experts, no model/weight download).
- This W3 card itself does **not** patch `src/prefill/prefill.cpp` and does not claim full LFM3 architecture
  support. Follow-up card `e52156` (`feat/e52156-w3-prefill-wiring`, merged) adds the production prefill dispatch
  seam (`include/strata/prefill/exl3_prefill_wiring.hpp`, `src/prefill/exl3_prefill_wiring.cpp`) at the per-expert
  compute seam (default-off; non-EXL3 paths unchanged; mixed-v8 peer/uniform-cache refused fail-closed; active
  uniform engine staging/cache refused for mixed v8). The F16A small-expert branch is **not** claimed as wired:
  EXL3 layers force the fused/F16A path off, so that branch is unreachable for EXL3 until a future EXL3 F16A
  hybrid adds it explicitly. Follow-up card `5d640a` slice 2 implements the loader `qwen4exp`/QFN family hook;
  this W3 fixture is LFM3-shaped (real QFN EXL3 layout validation is not claimed here). Unsupported families
  (unknown, or `qwen4exp` without the hook), half-step `k2=3/5/7` prompt matrices, non-128 axes, codebook
  mismatches, corrupt layouts, short blobs, missing hooks, and non-gfx1151 devices all fail closed.

## 1. Files and call-sites

| File | Role |
|---|---|
| `include/strata/prefill/exl3_integration.hpp`, `src/prefill/exl3_integration.cpp` | Loader->prompt seam: `build_v8_tables_from_pack` (canonical `Exl3Pack.expert_layouts` -> `V8LayerTable`), `resolve_expert_layout_from_pack` (v8 record types+offsets -> `ExpertDequantLayout` + `PackedExpertHook`, fail-closed), `load_pack_range`/`resolve_dense_from_pack` (bounded payload reads via loader descriptors), CPU reference `HostPackPromptCtx` hooks, device resolve lookup |
| `src/kernels/exl3_dequant_f16.cu` | Bounded gfx1151 device hooks: dequantize-once FP16 = `launch_wave32_reconstruct_inner` (inner W') + left/right Hadamard-128/suh/svh finish kernels into the engine `gu16`/`down16` transposed layout; minimal FP16 GEMM + swiglu kernels for prompt orchestration/capture; all buffers caller-provided (capture-safe) |
| `tests/prefill/exl3_w3_fixture.hpp` | Deterministic tiny canonical `UHX3PACK` fixture writer (lfm3 config, dense F16 tensor, v8 expert layer; optional mixed-rate / half-step / codebook-mismatch variants) |
| `tests/prefill/exl3_w3_integration_test.cpp` | Host test (54 checks): loader acceptance, dense+v8 resolve, CPU prompt path vs independent `exl3_pack` reference (rel <= 2e-2), dequant-once/GEMM/swiglu counts, mixed-v8 placement/peer/graph policy, CLI/env selection, half-step/cb-mismatch/unknown/short-blob/hook-failure refusals |
| `tests/hip/exl3_w3_integration_gate.cu` | Node2/gfx1151 device gate (`--stage tiny|subset|all`): tiny 128x128 + mixed-rate 2-expert v8 fixtures through loader->resolve->device dequant-once FP16->GEMM->swiglu->down GEMM vs host reference (rel <= 5e-3); Wave32 gemv T=4 model rel <= 1e-3 and T=4==T=1 bitwise; real HIP graph capture/instantiate/replay node-count guard + bitwise replay match; placement/peer/graph-plan policy; refusal negctls; writes `--receipt` JSON |
| `bench/exl3_prompt_graph_window.sh` | Phase A host suite (existing 157-check test, 8 negctls, plan bench, new W3 host integration test); `--require-device` now compiles/runs the device gate (`--stage tiny` + `--stage subset`) and fails closed if hipcc/device unavailable (no `BLOCK` stub) |
| `tools/exl3_w3_integration_prereg.py` | Node2 PREREG phaserunner wrapping `node2-run.py` + `gpu_gate.py --gate exl3-w3 --phase <build|tiny-parity|subset|gate> --out ~/scratch/house/node2-gpu-gates`; dry-run on node3, refuses non-node2 or missing `--window-ack`, PSI/mem abort monitor, receipt validation, `/tmp` teardown, report table |
| `tools/test_exl3_w3_integration_prereg.py` | Host tests for PREREG dry-run/refusal and fail-closed GPU/device receipt validation |

### Exact supported scope / limitations

- Canonical single-file packs loaded by `load_exl3_pack` only; legacy directory packs are refused by the v8
  resolver (`build_v8_tables_from_pack` / `resolve_expert_layout_from_pack`).
- Expert matrices must be 128-multiple axes, integer `K=1..8` (`k2` even), and gate/up/down must share one
  codebook (the merged prompt path's `validate_expert_dequant_layout` contract). Half-step `k2=3/5/7` is accepted
  by the loader/pack format and `PackedExpertHook::layout_ok`, but refused by the prompt integration resolver
  (native Wave32 dispatch also refuses half-step; `native_ok=false`).
- Device dequant node accounting: 3 launches per matrix (reconstruct_inner + left Hadamard + right Hadamard) x 3
  matrices = 9 dequant launches per expert; `Exl3GraphRequest::dequant_nodes_per_expert` should be set to 9 for
  this synthetic device hook (or 3 per matrix if counted differently) when budgeting a graph capture. The device
  gate measures the actual captured node count with `hipGraphGetNodes` and validates it through
  `validate_exl3_captured_nodes` (4096 cap, 8192 hang guard).
- Resolver hook in the device gate is a pure host lookup over pre-staged device blob pointers (host prepare zone);
  it is not called inside the captured graph. The graph capture contains only kernel launches + caller buffers.
- Production engine wiring landed in follow-up card `e52156` (`exl3_prefill_wiring.*` + `src/prefill/prefill.cpp`):
  EXL3 layers dispatch through `run_exl3_prompt_expert` at the per-expert compute seam, prefer the engine's
  explicitly scheduled device blob when present, and refuse mixed-v8 with active uniform engine staging/cache
  fail-closed. The F16A small-expert branch inside the fused block remains non-EXL3 only (EXL3 forces fused off);
  it is not claimed as an EXL3 seam. Attaching a canonical EXL3 model loader/cache to supply `Exl3PrefillHost`
  for a real LFM3/GPTQ-style model run remains a separate engine integration step; mixed v8 layers keep peer mode
  refused and use per-expert offsets/sized slots.

## 2. PREREG (frozen before any node2 data; node2 NOT RUN)

- Branch `feat/w3-integration-gate` off `UH main 978177b49`; worktree
  `/home/ctmar/work/wt/unbiased-halo/w3-integration-gate`; scratch
  `/home/ctmar/scratch/unbiased-halo/w3-integration-gate`.
- Gate id/phase names fixed: `gpu_gate.py --gate exl3-w3 --phase build|tiny-parity|subset|gate --out
  ~/scratch/house/node2-gpu-gates`.
- Approved-window invocation (outer SSH timeout mandatory; cheap-first tiny parity; **only after orchestrator
  admission**, no full-prod model/weights):

```bash
ssh node2 'timeout --kill-after=5 1800 python3 /home/ctmar/work/wt/unbiased-halo/w3-integration-gate/tools/exl3_w3_integration_prereg.py --window-ack <GO-id> --stage tiny --work /tmp/exl3_w3_int'
# then (same window or next admitted cheap stage):
ssh node2 'timeout --kill-after=5 1800 python3 /home/ctmar/work/wt/unbiased-halo/w3-integration-gate/tools/exl3_w3_integration_prereg.py --window-ack <GO-id> --stage subset --work /tmp/exl3_w3_int'
# aggregate (build + tiny-parity + subset + gate):
ssh node2 'timeout --kill-after=5 1800 python3 /home/ctmar/work/wt/unbiased-halo/w3-integration-gate/tools/exl3_w3_integration_prereg.py --window-ack <GO-id> --stage all --work /tmp/exl3_w3_int'
```

- Each phase is wrapped by the runner as:
  `python3 ~/house/jigs/node2-run.py --mode build|bench|script --max-jobs 4 --timeout <N> -- python3 ~/house/jigs/gpu_gate.py --gate exl3-w3 --phase <phase> --out ~/scratch/house/node2-gpu-gates -- <phase command>`.
- Frozen gates:
  - `build`: host integration test + gfx1151 device binary compile clean (hipcc `--offload-arch=gfx1151 -O3`).
  - `tiny-parity` (cheap-first): device gate `--stage tiny` exit 0; receipt `ok=true`, `failed=0`, `checks>0`;
    host-vs-device prompt rel <= 5e-3; `dequant_calls==1` per expert, 2 GEMM + 1 swiglu; Wave32 gemv T=4 rel
    <= 1e-3 and T=4 bitwise equals T=1 per token; graph node guard passes; negctls fail closed.
  - `subset`: device gate `--stage subset` exit 0: mixed-rate 2-expert v8 pack both experts end-to-end; mixed-v8
    placement/peer refusal and graph-zone policy; HIP graph capture/instantiate/replay bitwise equal; negctls.
  - `gate`: host integration test exit 0; every phase `gpu_gate` receipt `exit_code==0`, `samples_n>=1`,
    `psi_mem_avg10_max<=5.0`, `mem_available_min_gib>=2.0`; device receipts `ok=true`; `gpu_gate.py --report`
    table emitted; `/tmp` work dir removed unless `--keep-work`.
- Resource safety: monitor aborts the phase process group if node2 PSI memory avg10 > 5.0 or MemAvailable < 2.0 GiB;
  preflight aborts on the same; node2 must be primed/unloaded per orchestrator window.

## 3. Pre-window host evidence (node3, no GPU / no node2 job)

- Host W3 integration test (g++ c++17, node3): `exl3_w3_integration_test: 54 checks, 0 failed`
  (host prompt vs independent reference `max_rel=4.430e-04`).
- Existing host prompt/graph test + all 8 negctls + synthetic plan bench re-run by `bench/exl3_prompt_graph_window.sh`
  (see scratch receipts).
- PREREG tooling unit tests: `python3 -m unittest tools/test_exl3_w3_integration_prereg.py` -> 4 tests PASS.
- Node3 ROCm devkit **compile-only** validation of `tests/hip/exl3_w3_integration_gate.cu` against
  `src/kernels/exl3_wave32.cu` + `src/kernels/exl3_dequant_f16.cu` (hipcc `--offload-arch=gfx1151 -O3`): RC=0;
  device assembly resource check (compile-only, not a device claim): new kernels
  `exl3_w3_{left_had,right_had,gemm_f16,swiglu}_kernel` all 0 VGPR/SGPR spills, ScratchSize=0, VGPRs 9/7/13/13,
  DynamicStack=false.
- Switch/doc gates: `python3 tools/check_switches.py .` PASS (852==852); `python3 tools/check_doc_citations.py "$PWD"`
  PASS (no new citations added here); host/device gate says **no node2 GPU result yet**.

## 4. Next step after merge/queue

Orchestrator admits a node2 window (after W2/W1b) and runs the `--stage tiny` phase first; if green, run
`--stage subset` and `--stage gate`; attach `exl3_w3--prereg-report.json` + `gpu_gate` report to card `6f3272`.
Only after the synthetic integration gate passes should engine prefill wiring be dispatched as a separate card
with the same hook contract and mixed-v8 peer/cache refusals. Card `e52156` wires the per-expert compute seam;
the F16A small-expert branch remains a future explicit seam because EXL3 layers force the fused/F16A path off.
