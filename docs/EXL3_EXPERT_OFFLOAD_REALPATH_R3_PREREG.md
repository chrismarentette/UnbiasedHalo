# FROZEN PREREG — UnbiasedHalo `b2a816` [exl3-expert-offload-realpath-r3]

Status: **FROZEN PREREG + prep landed on node3 (light edits + host-only mock-source fixture/prevalidate checks +
node3 devkit `-j6` compile/prebuild + S1 planted-macro rc1 smoke + unit tests + prevalidation receipt; NO node2
GPU/heavy compile, NO downloads, NO external clone); node2 BUILD-slot authoritative full_compile + clean MEASURE
gate NOT RUN.**  Branch `feat/b2a816-expert-offload-realpath-r3` off UH main `f121894c4`; worktree
`/home/ctmar/work/wt/unbiased-halo/b2a816-expert-offload-realpath-r3`; scratch
`/home/ctmar/scratch/unbiased-halo/b2a816-expert-offload-realpath-r3`.  No `.codegraph/` (targeted `rg`/reads).

Card: Track A next-depth prep behind `833356`/`3e4412`: integrate the forged expert-offload/cache path with a
**REAL available on-hand LFM3/QFN fixture/path** — the real W1 LFM3 dense-EXL3 canonical pack on node2
(`lfm3_q4.exl3pack`, read-only, NO downloads) is the real EXL3 blob source, copied byte-for-byte (no
re-quantization, no precision cut) into a deterministic canonical QFN/qwen4exp `expert_layouts` v8 fixture
(real W1 EXL3 matrix blobs in QFN expert/dense roles + deterministic synthetic non-EXL3 embedding/norm/router/aux
surfaces) through the merged a2b5a8 canonical attach/uniform-layout guard/wiring seam.  Arms: resident vs
staged/offload vs bounded MoE expert-cache (host store + per-expert-sized GPU slots + deterministic LRU + miss-only
H2D).  Numeric parity `rel<=0.02` cross-arm/repeat bitwise (`dequant<=1e-3`, chain `<=2e-2`), dequant-once
semantics, fail-closed runtime + planted negctls (literal planted macros `rc=1` including node3 S1 host-only
smoke), switches 852/docs PASS, clean MEASURE floor>=20%, `load_s`/`prefill_tok_s`/`decode_tok_s`/H2D bytes
reported separately, forged upstream refs cited, frozen PREREG + node3 prevalidation receipt; cold review before
node2 BUILD/MEASURE.

## 1. Frozen source identity (one row per file; checked non-tautologically by tool/tests)

| File | sha256 |
|---|---|
| `tools/exl3_expert_offload_realpath_r3.py` | `8c366c26d67de690a23952c8a9176e53d12e9e155c1d25a8077decd1aa3d2ddb` |
| `tools/exl3_expert_offload_realpath_r3_probe.cu` | `9883853bffe9b29a178686a606c1e8bcfdc3bd6e38140a17f501b0da0d1f5ed2` |
| `tools/exl3_expert_offload_realpath_r3_phase.py` | `ee7b8c8b76f37f7346ed588c212f77209219b9a59c8df5e3fbd6d01ec22c2535` |
| `tools/exl3_expert_offload_realpath_r3_prereg.py` | `76239b555be791ca46c03a76f8edab01db0f9435464644399c1db1e3ca07abbf` |
| `tools/exl3_expert_offload_realpath_r3_prevalidate.py` | `229bb8984c55b9fb939851a52e7c762d090fcad40a5d19d9020c8cb26961e523` |
| `tools/test_exl3_expert_offload_realpath_r3.py` | `0786dfe21aed3e606c2d3495fc416d532204d76db410d048843e54252e30ea41` |
| `tools/exl3_expert_offload_port.py` | `94d9eabaf1895e904448993be24d8f6fd4bab0af16f354c302830fc8d51b34e7` |
| `tools/exl3_expert_offload_port_probe.cu` | `55a43b9d269c3d0c9a3ccbd2ab644ce1acc9df29507e2ef96b051aa1848cabd5` |
| `tools/exl3_expert_offload_port_phase.py` | `3f2a1dfcabbbd6bc62f3e6970626c0a0c44789eac5917754c3d9b5e3b8921283` |
| `tools/exl3_expert_offload_port_prereg.py` | `2a2a3e318201f896b5acc2cdd8395d23ab401a11edc70e42777ebaaebb4e4f75` |
| `tools/exl3_expert_offload_port_prevalidate.py` | `19bcb97125a1ec502ad0a189dd6ef76ba46d763e09bc3461da896bd727cc768d` |
| `tools/test_exl3_expert_offload_port.py` | `76b7409ed95bc2a9545b1a945d64c32ae85bc18686ee4538ef97be2c781e727f` |
| `docs/EXL3_EXPERT_OFFLOAD_PORT_PREREG.md` | `526a46593ce1ba80ced0748b070fe8dfcc621412d9c5cb8d6b7b84e673e2705e` |
| `tools/exl3_expert_offload_bench.py` | `eeb70010af4114b2539447a3b58822c68dc75ee98b90229dfd614365f1c0ffa7` |
| `docs/EXL3_EXPERT_OFFLOAD_BENCH_PREREG.md` | `742f7f5ab630fbc970c792372a853c64adcef86e4c56d46d927ec8e7331d38b3` |
| `include/strata/prefill/exl3_qfn_model_attach.hpp` | `76244afc905f9b733ce251cdb45b7632f976e223d89d52301b431b2fb7db305c` |
| `src/prefill/exl3_qfn_model_attach.cpp` | `89504570a325fcb0c00f5ab9fb06982abcdbcc654f17ede802a266782dd21021` |
| `include/strata/prefill/exl3_prefill_wiring.hpp` | `ea999eaae80d68dfacbf9a32202a8452de83fbcedb37c0dd081ce399497c79ff` |
| `src/prefill/exl3_prefill_wiring.cpp` | `2545424300dba402eee2a7c1ea936e2a22ad6e6660d7c157fa3bdb6393982bde` |
| `include/strata/prefill/exl3_prompt.hpp` | `2dd478b4baa10324e6650ca81de39a707625e22f19c939c5b09902f56628d3a3` |
| `src/prefill/exl3_prompt.cpp` | `3964b11540780b72dd5b1b36733ba20346e993a295c8acf3623ae9ecba0fbf77` |
| `include/strata/prefill/exl3_integration.hpp` | `46d1365c5ca6af470e49074a9da6bc95fe683dcc478f4da203f7c67b91fdba53` |
| `src/prefill/exl3_integration.cpp` | `137d4c684c3ad55b1b452db627856937ab20d9c67223606e60a23549be2cb2c7` |
| `src/kernels/exl3_dequant_f16.cu` | `18a2f03e834f8b52e31ae3a5a9b933d0734274f6767b1d5ba835a1b51ef669b0` |
| `src/kernels/exl3_wave32.cu` | `2e97f7491f522c6c9f140297ce9772d38df2d7c28acd792cbfd1d09418ac4511` |
| `tools/exl3_qfn_model_attach.py` | `426cce559bbf927fa3fea6b2d707a3a3146111223f48363b768f6d88f0cee9ac` |
| `tools/exl3_qfn_validate.py` | `6360afe2197e324a06b0153d5714b4f7ca9b3a1d47fa62ba84b3510b0662aa5d` |
| `docs/EXL3_QFN_MODEL_ATTACH_PREREG.md` | `e178fa46f0dd00b537a92bc91630e0dc594a157258f1fdcbb25ea7f6bd5c0930` |

PREREG sha256 is bound separately (`prevalidation.prereg_sha256` == live
`docs/EXL3_EXPERT_OFFLOAD_REALPATH_R3_PREREG.md` sha256; PREREG does not hash itself).  No product/quant/precision
code changes: only new R3 benchmark tools/docs; prior `833356`/`3e4412`/`ec0f31` harnesses and a2b5a8 canonical
attach/guard/wiring sources are consumed read-only.  Real W1 source pack identity is frozen in code and verified
by the fixture builder: `lfm3_q4.exl3pack` sha256
`70bd0b6c2cab0dd09f732f35b43e7a9b215dac739507df898e187d2b43cb73c0`, bytes `1470208629`, 26 selected real matrix blobs each
verified against the frozen per-blob sha256 below; selection identity sha256
`bbac0e5a4f656d4d781f148a690aa885712b8eb9419a81988b0b1134f815a2c3`.  Node3 cannot read the W1 pack (not present on node3): node3 uses a
deterministic mock W1-shaped source pack only for dry-run/prevalidation (mock fixture sha256
`eadb42b9ab989d438829cf0b7acc09798064313339d73fbde5a54cfc5bba9c4b`, bytes `49500324`); the real fixture sha256 is computed
and recorded at gate time on node2 with bounds double-build byte equality + the frozen per-blob sha256s + source
pack sha256, and the gate validator fails closed unless `real_source_verified=true` and `mock_source=false`.

## 2. Upstream / forged-path comparison (design source, attribution, license)

Standing principle (roadmap `docs/ROADMAP-v0.6.0.md`): for a proven performance gap, first adapt the proven
upstream/community implementation on this hardware rather than reinventing.  **No external source was copied or
downloaded into this tree; no network fetch / clone was performed** (PA GO required before any external
download).  Attribution/license headers are carried in the R3 probe file header.

| Source (project / file) | Pinned commit | License | Design elements | How adapted here |
|---|---|---|---|---|
| `vcruz305/exllamav3-amd` `README.strix-halo.md` | `e00ee9e2a` | MIT (per `~/house/deploy/upstreams.yaml`) | gfx1151 EXL3 expert/offload staging + cache design: host-resident expert store, bounded device slots, on-demand transfer, reuse of resident slots | R3 adapts the cache/offload path onto REAL W1 LFM3 EXL3 matrix blobs placed in QFN expert roles: pinned host store for 4 experts + bounded per-expert-sized GPU slots (4 slots, slot_bytes 6316032, max_cache_bytes 25264128) + deterministic LRU, lazy fill, hit/miss/eviction accounting, H2D charged only on misses, plus cap 3/4 boundary stress; compressed EXL3 blob cached unchanged; no vendor file edited or copied |
| `turboderp-org/exllamav3` `master` | `4a6d9e225` | MIT (per upstreams.yaml) | EXL3 format/codec + expert cache/materialization anchor | consumed only through existing repo format loader/parity and seam kernels; unchanged |
| `CarouselAether/rocm_exl3` | **unresolved locally** — no local clone; exact commit requires clone/network -> pending PA GO; no source copied | verify before any reuse (no source copied) | ROCm EXL3 reference implementation (fused decode/staging/cache family) | Design-family reference only; no source copied, no threshold/fixture derived from it; any reuse requires PA GO + exact commit pin |

Honest scope note: this card does **not** add a new dequant/GEMM kernel or change precision/quantization.  It
integrates the forged upstream MoE expert-cache **residency/offload path** with REAL on-hand W1 LFM3 EXL3 matrix
blob bytes (2 layers x 2 experts; 12 real W1 matrices in expert gate/up/down roles + 14 real W1 matrices in dense
shared-expert/attention roles, copied byte-for-byte) through the unchanged EXL3 Wave32/Hadamard dequant-once +
fp16 GEMM/swiglu production seam.  Role labels are benchmark roles arranged in a canonical QFN pack; this is not
a real QFN-MoE model quality/perf claim and it does not re-quantize or up-cast any weight.  Mixed-rate synthetic
expert signatures are intentionally NOT claimed for R3: the real W1 pack is uniform K=4 mul1 (k2=8, cb=2) on all
142 dense matrices, so R3 freezes the uniform real-blob QFN layout and verifies the merged a2b5a8 uniform-layout
guard policy (peer/uniform cache allowed on uniform layout; engine staging blob-byte mismatch refused fail-closed).

## 3. Frozen real-blob QFN fixture / selection / fixed prompt-decode / arms (NEVER relaxed; fix lands in code)

- **Real W1 source pack (read-only, NO downloads):** `/home/ctmar/scratch/unbiased-halo/5d640a-path-a-prep/node2-gate/lfm3_q4.exl3pack` (secondary candidate `/home/ctmar/scratch/unbiased-halo/270c54-exl3-quant/lfm3_q4.exl3pack`), sha256 `70bd0b6c2cab0dd09f732f35b43e7a9b215dac739507df898e187d2b43cb73c0`, bytes `1470208629`.  All selected real matrices are K=4 mul1 (`k2=8, cb=2`) EXL3 blobs; per-blob sha256 frozen (26 rows):
- **Frozen 26 real matrix role mapping (byte-for-byte copy; no re-quantization):**

| QFN fixture role | Real W1 matrix | dims (k x n) | blob_bytes | source sha256 |
|---|---|---|---|---|
| `expert(0,0).gate` | `model.layers.2.self_attn.q_proj` | 2048x2048 | 2105344 | `83b5a335a288f512ee9a24ac5adce735df1d8b963c18d53d6d55856034a7398a` |
| `expert(0,0).up` | `model.layers.2.self_attn.o_proj` | 2048x2048 | 2105344 | `3d44886add9069f2d82f0b0c4c3ea6ce794bee55e3f93e818597db9a6560300f` |
| `expert(0,0).down` | `model.layers.4.self_attn.q_proj` | 2048x2048 | 2105344 | `a09a9d2eeecea8a3430e64a61e8a4e8d6e3da7eacd7c658f2d6f4b1c465e8325` |
| `expert(0,1).gate` | `model.layers.4.self_attn.o_proj` | 2048x2048 | 2105344 | `b75590d11f5cc57909822a20d422f5c6d86a3fdf66916ca734f9efdf65ad7687` |
| `expert(0,1).up` | `model.layers.6.self_attn.q_proj` | 2048x2048 | 2105344 | `d90a4831f92cfa072c0920682b9d343e6d1e5ef36b29d5f24010e059a6dbb64d` |
| `expert(0,1).down` | `model.layers.6.self_attn.o_proj` | 2048x2048 | 2105344 | `0068bd66b24e82e862880a17afd954a9a8e4db8555b06626531b10755901f44f` |
| `expert(1,0).gate` | `model.layers.8.self_attn.q_proj` | 2048x2048 | 2105344 | `eacc46705a612753f78362b3e27ef1110018ffa7b5ebd56448058d6a3b1ad13a` |
| `expert(1,0).up` | `model.layers.8.self_attn.o_proj` | 2048x2048 | 2105344 | `017440e0f1e6dbb6d18506cb860a3715af06d92ddb0d2e56ea722ae2be6801ca` |
| `expert(1,0).down` | `model.layers.10.self_attn.q_proj` | 2048x2048 | 2105344 | `a5996ebf012813100ce5c3e644f41181771fdb1b2aff531bf26d4d0ee44c0a6f` |
| `expert(1,1).gate` | `model.layers.10.self_attn.o_proj` | 2048x2048 | 2105344 | `1f7ea470cb7e577d65ce2d404cd08cafb988876a5303011d346a2379cc421aaa` |
| `expert(1,1).up` | `model.layers.12.self_attn.q_proj` | 2048x2048 | 2105344 | `e3a4bf0baf3d56cee27cd6f1d8dd35209ee4ba113eb5c4dfdca404043a0cb7f1` |
| `expert(1,1).down` | `model.layers.12.self_attn.o_proj` | 2048x2048 | 2105344 | `8adf86943d40fd5487e4f4050feffe0f0db96de3ddee405965f426d0f51b1410` |
| `layer0.mlp.shared_expert.gate_proj` | `model.layers.14.self_attn.q_proj` | 2048x2048 | 2105344 | `4ac62c110fe0f2b2ea2f36e374bee49fc561c3ab6dab330999ba8c41e45a2b47` |
| `layer0.mlp.shared_expert.up_proj` | `model.layers.14.self_attn.o_proj` | 2048x2048 | 2105344 | `d4197fb8b48c3283ac3ea09893945f14f0a3513953787d6424195bf3c8d7ab7d` |
| `layer0.mlp.shared_expert.down_proj` | `model.layers.16.self_attn.q_proj` | 2048x2048 | 2105344 | `ff4194a7a26bddbcef81f922c9c77394cb475f6b8a4db29813d493d3a6b0d46e` |
| `layer1.mlp.shared_expert.gate_proj` | `model.layers.16.self_attn.o_proj` | 2048x2048 | 2105344 | `d9d41e9f6beb4acde4df222bccfba1c366a8adf873aeb6b878756b5642e8fc19` |
| `layer1.mlp.shared_expert.up_proj` | `model.layers.18.self_attn.q_proj` | 2048x2048 | 2105344 | `d771dfe9a0d1a11887ad80826ed25bcca6e4b07aa2f7341c8485a290a2639512` |
| `layer1.mlp.shared_expert.down_proj` | `model.layers.18.self_attn.o_proj` | 2048x2048 | 2105344 | `e144801d0758c642774f17106dc83b3fbe2613692b839dcf9d239f7e2bcc9c48` |
| `layer0.self_attn.q_proj` | `model.layers.20.self_attn.q_proj` | 2048x2048 | 2105344 | `d059ff268ed96d7c6864a091a9ab7dc1a90b7f6157eab2c3a469341250cb49a2` |
| `layer0.self_attn.o_proj` | `model.layers.20.self_attn.o_proj` | 2048x2048 | 2105344 | `f5de7d5c169800188fca83e712e4beedc5460226986ee43729953b9b9cd99d13` |
| `layer1.self_attn.q_proj` | `model.layers.22.self_attn.q_proj` | 2048x2048 | 2105344 | `365c6dc36aba63516f0426083c36b82a9480db98737e80040df4ce51b24971fd` |
| `layer1.self_attn.o_proj` | `model.layers.22.self_attn.o_proj` | 2048x2048 | 2105344 | `daa25fb7e9fac3fcb0396d17f425f596f5133005bb84fe7890d5c05c6a24da09` |
| `layer0.self_attn.k_proj` | `model.layers.2.self_attn.k_proj` | 2048x512 | 529408 | `a402ff78fff2051b0612ac3225ada8e37ae0e1f07f5c93d77d3af6f0af71ef12` |
| `layer0.self_attn.v_proj` | `model.layers.2.self_attn.v_proj` | 2048x512 | 529408 | `4db70f2fc6d8e01adc907a9336a7be852471b554f9fba0af6187905ac705095b` |
| `layer1.self_attn.k_proj` | `model.layers.4.self_attn.k_proj` | 2048x512 | 529408 | `700657f4a7661d190c7201ce674eb93f6a7ad67d3a78c7c3edd9177c8e788f3d` |
| `layer1.self_attn.v_proj` | `model.layers.4.self_attn.v_proj` | 2048x512 | 529408 | `0214f4d6c8e7c0016087892d1118e66ae5bda1fa3b4a6372819b6735f58b2d3f` |

- **Fixture geometry (deterministic canonical QFN/qwen4exp `UHX3PACK` v1):** `hidden_size=2048`,
  `num_hidden_layers=2`, `num_attention_heads=16`, `num_key_value_heads=4`, `head_dim=128`, `vocab_size=128`,
  `moe_intermediate_size=2048`, `num_experts=2`, `layer_types=["full_attention","full_attention"]`; canonical
  `expert_layouts` v8 uniform K=4 mul1 with expert blob bytes 6316032 each; frozen expert blob manifest
  (`(layer,expert)`: offset / blob_bytes / gu_k2 / d_k2):
  `(0,0): 12221888 / 6316032 / 8 / 8`, `(0,1): 18537920 / 6316032 / 8 / 8`,
  `(1,0): 36858560 / 6316032 / 8 / 8`, `(1,1): 43174592 / 6316032 / 8 / 8`; total expert blob bytes `25264128`,
  max blob `6316032`.  Non-EXL3 surfaces (embedding ring table K=2, PLE ngram, norms/router/indexer/lm_head) are
  deterministic synthetic (no real-weight claim beyond the 26 real EXL3 matrix blobs); double-build byte equality
  and QFN structural validation required.
- **Canonical attach/placement guards (a2b5a8):** pack loaded through `load_qfn_model_attach` with
  `stage_scheduled_blobs=true`, `max_scheduled_matrices=4`, `max_scheduled_bytes=16 MiB`,
  `require_canonical_expert_layouts=true`; `wire_qfn_model_attach`; `mixed_family_layers==2`,
  `non_uniform_expert_layers==0`, `expert_uniform_layout==true`.  Uniform layout policy: default profile allowed,
  peer mode allowed on uniform layout, uniform cache open allowed on uniform layout, sized slots allowed; engine
  staging with mismatched (or zero) `engine_layer_blob_bytes` refused fail-closed; v8 peer refusal reason empty,
  `v8_uniform_cache_open_verdict().allowed==true`, `v8_sized_cache_open_verdict().allowed==true`; bounded dense
  scheduled staging `0 < staged_matrices <= max_matrices`, `0 < staged_bytes <= max_bytes`.
- **Fixed prompt/decode steps (frozen):** prefill prompt **128 tokens** = **4 chunks x 32 tokens**, 16 repeats;
  per chunk each layer (2) x expert (2) dispatches with **16 routed rows/expert** => **256 prefill dispatches/arm**;
  `prefill_tok_s = (128 * 16) / prefill_s = 2048 / prefill_s`.  Decode **64 steps x 4 repeats**, 1 row/step,
  2 layer dispatches/step with expert routing `expert = (step + layer) % 2` => **512 decode dispatches/arm**;
  `decode_tok_s = (64 * 4) / decode_s = 256 / decode_s`.  Fixed deterministic FP16 activation input
  `0.2*sin(0.31*i + 0.7)` (max 64 rows device buffer).
- **Arm `resident`:** all 4 real expert blobs loaded once to device memory at load (resolver hook path, resolver
  calls == dispatches); H2D `{load:25264128, prefill:0, decode:0, total:25264128}`.
- **Arm `staged`:** pinned host real blobs + one bounded per-expert device staging slot filled by `hipMemcpyAsync`
  per dispatch (scheduled_blob path, zero resolver calls); H2D
  `{load:0, prefill:1616904192, decode:3233808384, total:4850712576}` exact.
- **Arm `cached` (forged upstream MoE expert-cache path):** pinned host store for all 4 real experts + bounded GPU
  slots: `max_slots=4`, `slot_bytes=6316032`, `max_cache_bytes=25264128`, policy `lru_deterministic`; lazy
  first-access fill (miss -> `hipMemcpyAsync`, H2D += blob_bytes), hit reuses cached slot with zero H2D,
  deterministic LRU eviction on miss; scheduled_blob slot path (zero resolver calls); compressed EXL3 blob cached
  unchanged (dequant-once seam untouched).  Frozen access: prefill first chunk warms all 4 experts (4 misses =
  25264128 B H2D), remaining 252 prefill dispatches hit; decode all 512 dispatches hit.  Frozen cache expectations:
  `prefill {hits:252, misses:4, evictions:0, lookups:256, h2d:25264128}`,
  `decode {hits:512, misses:0, evictions:0, lookups:512, h2d:0}`, `used_bytes_max=25264128 <= max_cache_bytes`.
  Parity also runs a dedicated cap-3 LRU eviction exercise over sequence `{0,1,2,0,3,1,0,3,3}`: `hits=4,
  misses=5, evictions=2, h2d=25264128+6316032=31580160`, and exact-capacity cap-4 exercise over `{0,1,2,3,0,1,2,3}`:
  `hits=4, misses=4, evictions=0, h2d=25264128`; parity cache warmup accounting `hits=4, misses=4, evictions=0,
  h2d=25264128`.

## 4. Frozen numeric / MEASURE gates (NEVER relaxed; fix lands in code)

- **Numeric parity (device vs host CPU reference seam, all 4 experts at 8 rows, all 3 arms):** dequant
  **max_rel <= 1e-3**, gate/up->swiglu->down chain **max_rel <= 2e-2**, cached arm max_rel <= 2e-2, all finite;
  repeat dispatch (fresh dequant+chain per arm) **bitwise identical** (`gu16`/`down16`/`down_acc` memcmp) for
  resident, staged and cached; **cross-arm bitwise identical** across all pairs (resident/staged, resident/cached,
  staged/cached; `cross_arm_max_rel <= 2e-2` required, bitwise exact required); parity rows detail (4 rows:
  `(0,0),(0,1),(1,0),(1,1)`) all thresholds/repeat/cross-arm/cached_rel/ok.
- **Dequant-once semantics (recorded per PREREG):** per expert dispatch `dequant_calls == 1`, `gemm_calls == 2`,
  `swiglu_calls == 1` independent of routed rows; aggregate: parity 4 experts x 3 arms x 2 repeats => dequant 24 /
  GEMM 48 / swiglu 24; per arm prefill 256 dispatches => dequant 256 / GEMM 512 / swiglu 256; per arm decode 512
  dispatches => dequant 512 / GEMM 1024 / swiglu 512; resolver calls resident = dispatches, staged/cached = 0.
- **load_s / prefill / decode / H2D bytes reported separately:** `load_s.resident/staged/cached` finite > 0
  (pack load/guards + arm setup; `pack_guard_s`/`prefetch_s` recorded); prefill/decode tok/s finite > 0; H2D bytes
  separately per arm and phase exact per §3; cache arm must not be slower than staged baseline (prefill and decode).
- **Fail-closed negctls (named):**
  - Runtime (12, each refused/ok): `missing_pack`, `truncated_pack`, `short_staged_blob`, `missing_expert`,
    `unknown_layer`, `uniform_engine_blob_mismatch_refused`, `uniform_engine_zero_blob_refused`,
    `cache_max_bytes_exceeded_refused`, `cache_oversized_slot_refused`, `cache_unknown_expert_refused`,
    `cache_capacity_zero_refused`, `cache_short_blob_refused`.
  - Planted compile macros (8 binaries, each MUST exit **rc=1**): `STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_ALLOW_SHORT_STAGED_BLOB`,
    `...SKIP_CROSS_ARM_PARITY`, `...SKIP_REPEAT_BITWISE`, `...SKIP_UNIFORM_GUARDS`, `...SKIP_DEQUANT_ONCE`,
    `STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_REALPATH_R3_ALLOW_CACHE_OVERFLOW`,
    `...REALPATH_R3_SKIP_CACHE_HIT_ACCOUNTING`, `...REALPATH_R3_SKIP_CACHE_EVICTION_LRU`.
  - **S1 planted-macro rc1 smoke (manager directive):** on node3 after devkit prebuild, unplanted probe
    `--mode negctl-smoke` MUST return rc=0 and every literal planted binary MUST return rc=1 in host-only
    `--mode negctl-smoke`; recorded in prevalidation receipt `s1_planted_macro_smoke.ok=true`; full GPU parity
    planted teeth are exercised on node2 planted phase (`--mode parity`, each rc=1).
- **Switches:** `python3 tools/check_switches.py .` PASS **852 registered == 852 literal reads, ceiling 852, zero
  new env switches** (benchmark is opt-in tooling outside include/src/frontend).
- **Docs:** `python3 tools/check_doc_citations.py "$PWD"` PASS.
- **Clean MEASURE isolation + GPU floor (driver-owned boundary around `measure` ONLY):** driver runs
  `bash ~/scripts/node2-test-mode.sh enter` + pauses node1 `house-dashboard.service` BEFORE measure and always runs
  `node2-test-mode.sh exit` + restarts `house-dashboard.service` in `finally`; `measure` refuses fail-closed unless
  `EXL3_OFFLOAD_ISOLATED=1` set by the driver.  `build`/`parity`/`planted` run OUTSIDE isolation.  The `measure`
  gpu_gate receipt MUST have `exit_code==0`, `samples_n>=1`, `psi_mem_avg10_max<=5.0`,
  `mem_available_min_gib>=2.0`, `gpu_busy_pct.mean>=20.0`, `gpu_active_ratio>=0.5`, no `LOW_GPU_UTIL` /
  `NO_GPU_SENSOR` / `LOW_GPU_ACTIVE_RATIO` flags.  Aggregate gate receipt records `isolation_verified:true` +
  isolation block (`driver_owned:true`, `phase_scope:"measure_only"`, `cleanup_verified`, `hud_paused`,
  `hud_restored`, `targets_clear`, `enter_rc==0`, `status_rc==0`, `hud_stop_rc==0`, `exit_rc==0`, `hud_start_rc==0`,
  `stopped_services`, `psi_max<=5.0`, `window_ack`, `utc`).  Outer `driver-all` wrapper is a MIXED non-measured
  wrapper marked `non_measured_outer_wrapper_build_plus_measure_not_floor_gated`; floor is gated on the inner
  `measure` receipt.
- **Gate receipt validator fail-closed:** validates gate/mode, fixture real-source identity (frozen W1 source pack
  sha256/bytes + selection identity sha256 + real_source_verified true + mock_source false + double-build
  deterministic), model_config/fixed_config, frozen expert blob manifest (offsets/bytes/k2), parity thresholds /
  repeat / cross-arm / cached / cache parity+LRU+exact counters / 4 rows, 12 runtime negctls, measure fixed prompt /
  counters / H2D exact / cache counters & config / comparison, planted rc=1 list, switches 852, doc citations,
  prevalidation block (full_compile, admission_ready, source_identity live-hash match, binaries, hipcc_compile_only,
  sdk_fields, scripts, isolation/gpu_gate), and PREREG §1 live hashes (non-tautological); falsy-zero safe.

## 5. Node3 node3-devkit `-j6` prebuild + S1/S2 handoff

- **Node3 iterative compile/prebuild:** `nice -n 19` + `MemoryMax=16G` scope (leaves a core for nemo-speech),
  `-j6`, pinned node3 devkit `~/scratch/house/node3-rocm-devkit/install` hipcc TheRock-7.14.1 `--offload-arch=gfx1151`;
  compiles 12 core `.cpp/.cu` TUs + probe + 8 planted probe TUs (21 TUs) and links 9 staged binaries under
  `<scratch>/prebuild/bin` with `SHA256SUMS`; records `compile_cmd`, `compile_s`, `link_s`, `prebuild_s`, `jobs`,
  `j_width`, staged binaries/objects in the prevalidation receipt (`node3_prebuild`).
- **S1 receipt:** `s1_planted_macro_rc1_smoke` + `node3_prebuild` + `hipcc_compile_only` + `sdk_fields` +
  `parallel_setup` + checks; `stage2_build_data` records `n_tu`, `est_wall_s`, `build_cmd`, S1 summary.
- **S2 (node2 authoritative):** BUILD-slot `full_compile` prevalidation (`--prevalidate --window-ack <GO-id>`) +
  clean MEASURE gate (`--stage all --window-ack <GO-id>`); requires cold review APPROVE first.

## 6. Commands (frozen one-command scripted pass)

```
# node3 S1 prevalidation (mock source; no GPU/real weights; compile-only hipcc + -j6 prebuild + planted smoke)
python3 tools/exl3_expert_offload_realpath_r3_prevalidate.py

# node2 cold-review-gated gate (real W1 source pack read-only; driver-owned isolation)
python3 tools/exl3_expert_offload_realpath_r3_prereg.py --window-ack <GO-id> --stage all --gate-out <gate-out>
```
