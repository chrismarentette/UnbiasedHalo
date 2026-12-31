# EXL3 prompt / fp16-dequant path, graph capture, and v8 placement policy (card `0405f2`, workstream e)

Status: **host-only design + policy/interface hooks + tests landed on `feat/0405f2-exl3-prompt`** (off `main`
`dedb03b97`). No device build, no node2 GPU work, no model/weight download, no merge. Branch worktree
`~/work/wt/unbiased-halo/0405f2-exl3-prompt`; scratch `~/scratch/unbiased-halo/0405f2-exl3-prompt`.

Read-only references used: `docs/STQ-TRELLIS-FEASIBILITY.md` §7/§8; `src/prefill/prefill.cpp` graph/expert
paths; the bootstrap worktree `~/work/wt/unbiased-halo/exl3-bootstrap` (docs/EXL3_BOOTSTRAP.md, tools, commit
`711534c5a`) and its note that this repository has **no `.codegraph/` index** (targeted `rg`/reads were used).

Owned deliverables:

| File | What it owns |
|---|---|
| `include/strata/prefill/exl3_layout.hpp` | v8 `(gu_type, d_type, offset, blob_bytes)` records, uniform-stride audit, `expert_profile` limitation record, peer/basin refusal, VRAM/RAM/file placement plan + hooks |
| `include/strata/prefill/exl3_prompt.hpp` | EXL3 matrix/expert layout validation, FP16 scratch/layout contract, `Exl3PromptHooks` (loader/kernel interface), `plan_exl3_expert_dequant`, `run_exl3_prompt_expert` declaration |
| `src/prefill/exl3_prompt.cpp` | host orchestration of resolve → dequantize-W-once → gate/up GEMM → swiglu → down GEMM |
| `include/strata/prefill/exl3_prompt_graph.hpp` | HIP graph capture-zone rules, EXL3 node accounting, chunk planner integration, 8192-node hang-guard fail-closed checks |
| `tests/prefill/exl3_prompt_graph_test.cpp` | 157 host checks + 8 planted negative controls |
| `bench/exl3_prompt_plan_bench.cpp` | synthetic QFN-48x512 mixed-v8 / Qwen4-40x256 uniform plan microbench (no GPU/model) |
| `bench/exl3_prompt_graph_window.sh` | node2 window script: host suite + negctls + synthetic plan bench; device phase fails closed until hooks merge |
| `docs/EXL3_PROMPT_GRAPH_PREREG.md` | frozen PREREG for the scheduled node2 window |

## 1. Current code seams (facts from the tree, not assumptions)

- `src/prefill/prefill.cpp` already has the **FP16 expert prompt path**: per expert it dequantizes gate/up into
  `m.dq_gu[q]` (`[GU=2F][N]` FP16, interleaved row `2r` = gate row `r`, row `2r+1` = up row `r`) and down into
  `m.dq_d[q]` (`[N][F]` FP16), then calls `m.gemm.f16(...)` (gate/up), `swiglu_interleaved(...)`, `m.gemm.f16(...)`
  (down). `DQ = 2` is the dequantized-expert scratch ring (`src/prefill/prefill.cpp:362`, carved at line 1554).
- Native GGUF packs use `iq_dequant_gu_f16` / `iq_dequant_f16`; the canonical Strata pack uses
  `blob_dequant_f16`. The F16A small-expert fallback (`src/prefill/prefill.cpp:3741-3770`) uses the same
  layout and `Gemm::f16` pair.
- EXL3 decode kernels exist in this tree only for the DeepSeek-V4.1 engine side
  (`include/strata/dsv41/exl3.hpp`, `src/dsv41/vendor/exl3.{cu,cpu.cpp}`); `exl3::reconstruct_rows` /
  `reconstruct_inner_rows` and CPU parity are the format reference. The prompt path must not duplicate format
  math: it consumes the kernel workstream's dequant-to-FP16 hook.
- `include/strata/core/hip_graph_guard.hpp` already implements ROCm 7.14.1's guardrail:
  `kHipGraphMaxNodes = 4096` (50% margin below the 8192-node/packet hang cliff),
  `kHipGraphChunkTarget = 3072`, `plan_graph_chunks`, and `validate_captured_node_count` (error text names the
  `8192-node hang guard`). `src/core/mtp.cpp::finish_capture` is the existing consumer pattern.
- `ExpertCache` has uniform `open(...)` and sized `open_sized(slot_bytes, ...)`; sized slots are 256-byte aligned
  (`slot_stride(blob, guard)`) and **each slot keeps the first size it was opened with** (a profile-filled tier
  never moves an expert into another size's slot). `expert_profile` (`STRP`) ranks `(layer, expert)` pairs only
  and carries no per-pair byte cost. `PeerExperts` (`include/strata/core/peer_experts.hpp`,
  `src/core/peer_experts.cpp`) calls kernels with a single per-layer `blob_bytes` / `native_fmt`, i.e. a uniform
  per-layer stride.

## 2. Prompt path: dequantize W once to FP16 into the existing FP16 expert path

Contract (`include/strata/prefill/exl3_prompt.hpp`):

- One routed expert has a v8 record `(offset, blob_bytes)` and three matrices (gate, up, down). Each matrix is
  `(k, n, K, cb)` with `k,n` positive multiples of 128 (EXL3 Hadamard block), `K` in 1..8, `cb` in 0..2.
  Storage bytes are `trellis = (k/16)*(n/16)*32*K` plus `suh` (`2*k` bytes) and `svh` (`2*n` bytes).
  Layout validation checks shape, byte count, 4-byte trellis alignment, in-blob bounds, and non-overlap of
  `suh`/`svh`/`trellis` within a matrix and of gate/up/down within the expert blob. Geometry must be
  gate/up `[n_ff][n_embd]` (`k=n_embd, n=n_ff`) and down `[n_embd][n_ff]` (`k=n_ff, n=n_embd`), common codebook.
- Target FP16 scratch matches the existing prompt path exactly:
  - `gu16`: `2*n_ff*n_embd` u16 (`gu=2*n_ff, k=n_embd`), gate/up interleaved (`row 2r=gate r`, `row 2r+1=up r`);
  - `down16`: `n_embd*n_ff` u16 (`n=n_embd, k=n_ff`), row-major.
- `plan_exl3_expert_dequant` rejects any unsupported shape/layout or insufficient scratch **before** dispatch
  (fail closed; no partial write into existing buffers).
- `run_exl3_prompt_expert` order is fixed:
  1. `resolve_expert(layer, expert)` — loader returns a device blob of `>= blob_bytes`;
  2. `dequant_expert_f16(blob, layout, gu16, down16, stream)` — **exactly once per expert per prompt chunk**,
     independent of `routed_rows`;
  3. `gemm_f16(x[routed_rows][n_embd], gu16[2*n_ff][n_embd]) -> [routed_rows][2*n_ff]` (F32);
  4. `swiglu_interleaved(...) -> h16[routed_rows][n_ff]` (FP16);
  5. `gemm_f16(h16[routed_rows][n_ff], down16[n_embd][n_ff]) -> [routed_rows][n_embd]` (F32).
  Zero routed rows do no work (no dequant/GEMM). Any null hook/buffer, short blob, or hook false fails closed.

Interface boundary with the parallel workstreams (orchestrator coordinates):

- **Kernel workstream** implements `dequant_expert_f16` (EXL3 trellis/codebook + `suh`/`svh` + Hadamard to
  the full engine-layout FP16 weight, i.e. the `exl3::reconstruct_rows` semantics into the interleaved gu16 and
  row-major down16 above). It must be a single capture-safe kernel launch per expert (or 2 if split; the graph
  request models `dequant_nodes_per_expert`).
- **Loader/pack workstream** owns parsing v8 records and the `resolve_expert` hook returning a resident slot or
  staged ring pointer; it must guarantee the blob is not overwritten until the prompt chunk's dequant launches
  complete (same event discipline the existing ring uses).
- **Integration seam** in `src/prefill/prefill.cpp` is the per-expert `compute` branch: follow-up card `e52156`
  (`feat/e52156-w3-prefill-wiring`, `include/strata/prefill/exl3_prefill_wiring.hpp` + `src/prefill/exl3_prefill_wiring.cpp`)
  wires an EXL3-format layer there to `run_exl3_prompt_expert` instead of `iq_dequant_gu_f16`/`blob_dequant_f16`
  (default-off; non-EXL3 paths unchanged; scheduled device blob preferred when present; mixed-v8 peer/uniform-cache
  and mixed-v8 active uniform staging/cache fail closed). The F16A small-expert branch inside the fused block is
  NOT wired for EXL3 because EXL3 layers force the fused/F16A path off; a future EXL3 F16A hybrid must add/tests
  that seam explicitly. The original prompt-graph branch itself deliberately did not edit `prefill.cpp`.

## 3. Graph capture / zone constraints

`include/strata/prefill/exl3_prompt_graph.hpp` makes capture discipline explicit and testable:

- **Host prepare zone (outside capture):** loader resolution, ring/slot allocations, H2D copies, host syncs,
  event waits/records used for ring release. `Exl3GraphRequest::host_ops_inside_capture` is a bitmask
  (`HostAlloc`, `HostSync`, `HostLoader`, `HostCopy`); default `Exl3GraphZoneRules::allowed_inside_capture == 0`,
  so any bit set fails closed naming the exact operation. Optional rules may explicitly opt in (e.g. a future
  measured case), and the returned `capture_safe` is true only when nothing was forbidden and the chunk plan is
  valid.
- **Capture zone:** only device work — dequant kernel(s), FP16 GEMMs, swiglu — over pointers resolved before
  capture. All buffers/ring slots must be stable for every replay; per-replay values (ids/rows/positions) must
  live in device buffers, never kernel arguments (same rule as `include/strata/core/graph.hpp` note 2 and
  `docs/semantics.md` capture contract).
- **Node budget:** each step contributes `fixed_nodes_per_step + exl3_experts_per_step * per_expert_nodes`,
  where `per_expert_nodes = dequant + gemm + swiglu + extra`. The planner adds prologue/epilogue nodes,
  compares each step against `exl3_effective_graph_node_cap()` (wrapping the existing 4096 hard cap; compile-time
  negative control can lower it), and uses `strata::core::plan_graph_chunks` (contiguous layer steps, max 8
  chunks, target 3072). It then **recomputes and validates every chunk's node count** against the hard cap; a
  single step that cannot be split below the cap fails closed with the `8192-node hang guard` message.
  `validate_exl3_captured_nodes(nn)` wraps `validate_captured_node_count` for use immediately after
  `cudaStreamEndCapture`/`hipStreamEndCapture` and before `cudaGraphInstantiate`.

QFN-shaped synthetic case (48 steps, 20 fixed nodes/step, 10 experts/step, 1 dequant + 2 GEMM + 1 swiglu per
expert, 10+10 prologue/epilogue) estimates 2900 nodes → one chunk under the 3072 target. A 94-node/step
variant (4532 total) splits into ≥2 contiguous chunks, each ≤4096. A 5000-node/step case is refused with the
8192-node guard diagnostic.

## 4. v8 per-expert strides vs uniform `expert_profile` / placement / peer

`include/strata/prefill/exl3_layout.hpp` encodes the audit required by STQ feasibility §7:

- **v8 record validation:** non-empty matching `n_expert`, non-negative types, positive `blob_bytes`, no offset
  overflow, no overlapping expert spans. `V8LayerSummary` reports per-layer `uniform_types`,
  `uniform_blob_bytes`, `contiguous`, and strict `uniform_stride` (identical sizes/types, contiguous from a base).
- **expert_profile limitation (recorded):** profiles rank `(layer, expert)` by routing only and placement code
  historically assumes a uniform expert cost/stride. Any non-uniform v8 layer sets
  `expert_profile_uniform_cost=false` and fills `expert_profile_limitation` with the exact caveat: rank pairs
  must be weighted by each record's `blob_bytes`; never index blobs as `base + expert * stride`; never reuse an
  `ExpertCache::open_sized` slot across different blob sizes. `v8_blob_offset` always reads the record's own
  offset.
- **Peer / basin refusal (recorded):** peer kernels (`PeerExperts`) take uniform per-layer strides/types. If any
  layer has per-expert type variance, blob-size variance, or non-uniform stride, `peer_refusal_reason` returns a
  non-empty string naming `basin peer mode` and the uniform per-layer stride constraint; `peer_allowed=false`.
  Uniform v8 layers (identical size/type/contiguous stride per layer) remain eligible.
- **Placement / offload plan:** `plan_v8_placement` consumes all layer tables + ranked `(layer, expert)` pairs +
  byte budgets (`vram_bytes`, `ram_bytes`, `guard_bytes`, `max_vram_slots`). It:
  1. validates all layers and rejects duplicate layer ids / out-of-range profile pairs (first rank wins for
     duplicate pairs);
  2. assigns ranked pairs to VRAM slots; `entry.slot_bytes` is the actual arena room
     `align_up(blob_bytes + guard_bytes, 256)` (matching `ExpertCache::slot_stride(raw, guard)`), and
     `vram_slot_offsets` is the cumulative actual-in-arena offset table (nonzero offsets when guard > 0);
     `vram_slot_sizes` stores the **raw `blob_bytes` list in slot order** for direct pass to
     `ExpertCache::open_sized()` (which applies `slot_stride(raw, guard)` internally, so pre-adding the
     guard would double it). Uses overflow-checked add/align (`UINT64_MAX` neighborhood fails closed);
  3. assigns remaining ranked pairs to a 256-aligned RAM residency tier within `ram_bytes`;
  4. classifies the rest as file/offload (`V8Location::File`).
  It carries `V8UniformityAudit` so callers cannot miss the profile limitation or peer refusal.
- **Hooks:** `apply_v8_placement_hooks` calls loader/cache/RAM hooks per planned entry (`on_vram_slot` with the
  exact slot arena offset from `vram_slot_offsets`, `on_ram_resident`, `on_file_offload`); missing hook or
  false return fails closed.
- **Open/peer seam verdicts (policy-only in this branch):** `v8_uniform_cache_open_verdict` refuses mixed v8
  and directs per-layer-differing uniform sizes to `open_sized`; `v8_sized_cache_open_verdict` allows valid
  mixed v8 with per-expert slot sizes; `v8_peer_open_verdict` refuses mixed v8 with the basin peer reason.
  These are the concrete seam functions for `ExpertCache::open` / `open_sized` callers (`src/program/generate.cpp`)
  and `PeerExperts::open` (`src/core/peer_experts.cpp`); those core/loader call sites are not edited on this
  branch (cross-workstream merge owns the v8 table wiring), so the refusal remains policy-only until wired.

Known limitation (deliberate, documented): `ExpertCache::open_sized` still cannot place an expert into a slot
sized for a different expert's blob, so a v8 mixed-rate cache needs one sized slot per admitted expert (the
planner emits exactly that list). Uniform `ExpertCache::open` and peer mode must stay refused for mixed v8
layers until a kernel/loader path accepts per-expert strides.

## 5. Tests, negative controls, and observed host evidence

Host-only test: `tests/prefill/exl3_prompt_graph_test.cpp` (+ `src/prefill/exl3_prompt.cpp`), compiled with
`g++ -std=c++17 -O2 -Wall -Wextra -Iinclude` on node3 (no GPU, no model):

- `exl3_prompt_graph_test: 157 checks, 0 failed` (normal build; includes raw-slot/guard contracts, nonzero
  offset hooks, `UINT64_MAX` overflow cases, zero-row fail-closed checks, and open/peer seam verdicts).
- Negative controls (each compiled separately with `-D...`; **all exited rc=1** with the expected failing check):
  `STRATA_NEGCTL_EXL3_LAYOUT_IGNORE_UNIFORM`, `_PEER_ALLOW_V8`, `_PLACEMENT_SLOT_OVERLAP`,
  `_PLACEMENT_HOOK_SKIP`, `_PROMPT_BAD_LAYOUT`, `_PROMPT_DEQUANT_PER_ROW`, `_GRAPH_ALLOW_HOST_PREP`,
  `_GRAPH_NODE_CAP=1`.
- Synthetic host bench (`bench/exl3_prompt_plan_bench.cpp`, no weights/GPU): QFN 48x512 mixed v8 with 12,288
  ranked pairs splits 7,769 VRAM / 2,603 RAM / 1,916 file under 6 GiB VRAM + 2 GiB RAM budgets, peer refused,
  profile non-uniform recorded, 2,880-node 1-chunk graph plan; Qwen4 40x256 uniform gives peer allowed,
  7,125/2,385/730 split, 2,400-node 1-chunk plan. Host planning cost ~0.5-1.1 ms per plan on node3 (synthetic
  sizes; not a GPU throughput claim). Receipt: scratch `host-preflight-test2/` (unit_normal.txt,
  plan_bench.jsonl, receipt.sha256).
- CMake target added (`exl3_prompt_graph_test`, timeout 60s).

## 6. Node2 window readiness / PREREG

`docs/EXL3_PROMPT_GRAPH_PREREG.md` freezes the scheduled-window procedure and gates, including the exact
Phase A and Phase B wrapper commands (`gpu_gate.py --gate 0405f2 --phase prompt-graph-e` via `node2-run.py`).
`bench/exl3_prompt_graph_window.sh` runs phase A (host suite + 8 negctls + synthetic plan bench, writes
receipts) under the node2 window wrapper; `--require-device` fails closed (rc 3) until the kernel
`dequant_expert_f16` hook, loader v8 `resolve_expert` hook, and the `prefill.cpp` integration seam are merged by
the owning workstreams. No device build/bench was run on node3 and no node2 heavy work was started by this
workstream.

## 7. Open items / handoff

1. Kernel workstream: implement `dequant_expert_f16` hook (one capture-safe launch, full engine-row FP16
   reconstruction) and register its node count in `Exl3GraphRequest`.
2. Loader/pack workstream: parse v8 records into `V8LayerTable`/`ExpertDequantLayout` and implement
   `resolve_expert`; keep per-expert offsets authoritative (never uniform `base + e*stride` on mixed v8).
3. Orchestrator: `prefill.cpp` per-expert compute seam is wired by card `e52156` (`exl3_prefill_wiring.*`),
   refusing peer mode / uniform cache open for mixed v8 (`peer_refusal_reason`) and mixed-v8 active uniform
   staging/cache; the F16A small-expert branch remains unwired/future (EXL3 forces fused off), and attaching a
   canonical EXL3 model loader/cache to supply `Exl3PrefillHost` is the next engine-integration step.
4. Schedule the node2 window via `node2-run.py` / exclusive-window jig with an operator GO before any device
   phase; run `docs/EXL3_PROMPT_GRAPH_PREREG.md`.
