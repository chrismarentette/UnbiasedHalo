# Real LFM3 dense-EXL3 subset parity gate (card `exl3-dense-lfm3-subset`)

Status: **node3 prep (light edits/RO only; NO compile/GPU/weights/downloads); gate NOT RUN on node2.**  Built on
`29ad7b3b0` (card `40a95b`, `docs/EXL3_DENSE_WIRING.md`).  No `.codegraph/` (targeted `rg`/reads).

## 1. Pack availability findings (node3 RO scan, no downloads)

- Looked for `lfm3_q4.exl3pack` / W1 `exl3_4.0bpw` under `/home/ctmar/scratch`, `/home/ctmar/archive`,
  `/home/ctmar/work`, `/tmp` (max depth 7).  **Real W1 `lfm3_q4.exl3pack` / `exl3_4.0bpw` is NOT present on
  node3**; expected on node2 at `/home/ctmar/scratch/unbiased-halo/5d640a-path-a-prep/node2-gate/lfm3_q4.exl3pack`
  (secondary candidate `/home/ctmar/scratch/unbiased-halo/270c54-exl3-quant/lfm3_q4.exl3pack`).
- Only LFM3-shaped **synthetic** canonical pack copies exist locally:
  `/home/ctmar/archive/dead/20261231-reap/scratch/5d640a-path-a-prep/gate-synth/lfm3.exl3pack` (H=256, F=768,
  L=2, nh=4, nkv=2, hd=64, 19 matrices, 19 dense, 0 experts, all dense EXL3 matrices K=4 mul1) and `/tmp/lfm3proto-*`
  copies.  Used only to prove selection determinism/dry-run on node3, NOT as a real-LFM3 parity claim.
- Existing BF16 GGUF `/home/ctmar/models/LFM3-Omni-2B/LFM3-Omni-2B-BF16.gguf` is untouched/unread by this tool.

## 2. Deterministic subset selection (`tools/exl3_dense_lfm3_subset.py select`)

- Geometry parsed from pack embedded `model_config` (`hidden_size`, `num_attention_heads`,
  `num_key_value_heads`, `head_dim`, `intermediate_size`); requires `model_type == "lfm3"`.
- Candidate layers: sorted `model.layers.<L>.` / `layers.<L>.` matrices excluding experts, first `<= 8`.
- Dense projection classifier matches the merged C++ wiring seam: `self_attn.{q,k,v,o}_proj` and
  `feed_forward.w{1,3,2}` / `mlp.{gate,up,down}_proj` (optional `.weight`); role priority
  `attn_q, attn_o, attn_k, attn_v, mlp_gate, mlp_up, mlp_down`; picks ONE projection per selected layer
  (first role with present EXL3 matrix matching exact geometry, `cb==2`, even `k2`, `k*n <= 24M` elements)
  while keeping total selected elements `<= 32M` and matrices `<= 8` — fixed and deterministic from pack bytes.
- Expert set: deterministic metadata selection (first `<=2` expert layouts × experts `0..1`, record offset/
  blob_bytes/sha256); LFM3 dense pack is expected to have `expert_layouts_present == 0` / `expert_set == []`.
- Raw BF16 dense probe: deterministic `model.layers.0.self_attn.gate_proj.weight` (fallback first BF16/F16/F32
  dense tensor), bytes read twice and required bit-identical, sha256 recorded (non-EXL3 dense path unchanged).

## 3. Parity harness (`tools/exl3_dense_lfm3_subset_probe.cpp` + `--phase parity`)

C++ probe loads the canonical pack via `load_exl3_pack`, resolves each selected layer through the merged
`exl3_dense_wiring` seam (`resolve_dense_layer_binding` + `dispatch_dense_projection`), writes raw FP16 engine
layout `w16[n][k]`, exact FP16 `x[rows][k]`, and F32 `y[rows][n]`; repeats dispatch with fresh buffers/hooks and
requires bit-identical `w16`/`y` and `dequant_calls==1`, `gemm_calls==1`, hook counts 1/1/1.  Python computes the
independent numpy reference (`tools/exl3_ref.weight`) and thresholds:
**dequant max_rel <= 1e-3, GEMM/out max_rel <= 2e-2** (frozen; expect ~1e-4).  Probe fail-closed negctls:
missing matrix name, short resolved blob, corrupt descriptor (wrong `blob_bytes`, overflowing offset) must all be
refused; Python also fails closed on missing/truncated/corrupt pack and probe/harness threshold failures.

Lightweight node3 evidence (no compile): `python3 -m unittest tools/test_exl3_dense_lfm3_subset.py` -> 5 tests OK;
`--phase dry-run --pack <archived synthetic lfm3.exl3pack>` -> deterministic selection probe ok, selects
`model.layers.0.self_attn.q_proj`, `model.layers.1.self_attn.q_proj` (2 layers/2 matrices), BF16 dense probe
bit-identical; switches 852==852 PASS; doc citations PASS.  Probe compile + real-pack parity run on node2 BUILD slot.
