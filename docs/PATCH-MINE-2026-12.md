# PATCH-MINE-2026-12 — DeepSeek-V4.1 + NemoChonk mining for the v0.5.1 model-support release

Mined 2026-12-23 (overnight session). Every verdict cites the commit or
document it came from; the raw lane lists and receipts live in the private scratch receipt dir.

## Method and sources (with the honest coverage note)

| Source | State at mining time | Use |
| --- | --- | --- |
| pin `third_party/llama.cpp` `7b97450c3` (fork branch `feat/qwen3-coder-unconstrained-healing`, base ggml-org `3cf03257f`; heal branch carries the DSML parser PR 30817 hunks `44072a19f`, the Inkling mtmd vision backport `f456bd43a..db1f382bb`, security backports `e07415d62` = upstream #31478/#32720/#31336, the server `string_diff` guard `efe5af6c2`, the minja `dict()` heal `7b97450c3`) | local tree | the "have" side of every diff |
| `ggml-org/llama.cpp` master | git **transport** was unreachable during the first-pass session (two clone attempts + `ls-remote` timed out); `api.github.com` REST worked throughout, and git transport recovered 2026-12-23 01:27 EST (review-r1 re-check fetched `master` → `b580dc116`) | REST sweep `§2f` closes the window |
| `eauchs/llama.cpp` branch `mistral5` (= the `third_party/nemochonk` remote; carries the upstream master lineage: its history contains the fork-master snapshot `3bb63cbcb` and all upstream merges through 2026-12-17) | fetched (`--filter=blob:none`) | **proxy for upstream master 2026-10-20 → 2026-12-17** and the nemochonk post-pin lane |
| `chrismarentette/llama.cpp` master | reachable; head still `3bb63cbcb` (stale since 2026-10-20) | confirms fork master adds nothing new |
| `Niko1221/Strata` | reachable, HEAD `715c2c3b` | strata-dsv41 upstream gap (below) |
| `unslothai/llama.cpp` | reachable; branches `pin-nemochonk`, `pin-mtp-draft-head-nemochonk`, `moe-cache-auto-mainline` | the recommended-config + template-heal lane |
| model cards / unsloth docs (HF `unsloth/DeepSeek-V4.1-Flash-1017-GGUF`, HF `mistralai/NemoChonk-Nano-95B-A7B-Preview`, unsloth.ai docs, updated 2026-12-14) | fetched | recommended configs (§6) |

**Coverage, stated plainly:** the first-pass mine could not enumerate upstream master commits in the
**2026-12-17 → 2026-12-22** window: only the **git transport** to ggml-org was unreachable
(`api.github.com` REST worked throughout — the earlier "unreachable all session" wording overstated
it). **Closed on review r1 (2026-12-23):** REST sweep of `master` since
`2026-12-17T23:10Z` (the `mistral5` sync cutoff) = **198 commits**, every one ancestry-checked
against `origin/mistral5` (`git merge-base --is-ancestor` over a full `rev-list`) — all 198 are
absent from the mined lineage; verdicts in **§2f**. Git transport then recovered
(`master` head `b580dc116`, 2026-12-23 01:44 UTC), so the window is now covered by two independent
routes. Rows still marked `WINDOW-1217+` in §2a–§2e predate the `mistral5` sync and stay valid.

Scope window used for "upstream master post-pin": `3bb63cbcb..origin/mistral5` = **1,697 upstream
commits** (Oct 20 → Dec 17), plus `ea376968..origin/mistral5` = **7 commits** in the nemochonk fork
lane, filtered to the card's lanes. Verdicts name their adopt surface because this fork compiles
llama.cpp **only into the front end** (vocab/tokenizer/template/parser/HTTP + mtmd); the engines
(`strata`, `strata-poly`, `strata-dsv41`, the optional `strata-nemochonk` pinned server) do not run
upstream graph code. `ENGINE:` names where a patch actually lands.

## 1. NemoChonk lane — `third_party/nemochonk` post-pin (`ea376968` = tag `nemochonk-2026-12-17`)

All 7 commits on `mistral5` after the pin:

| Commit | Subject | Verdict | Why |
| --- | --- | --- | --- |
| `c6d7b7c1b` | model : support the recurrent replay in the NemoChonk GDP layers | **ADOPT (pin bump)** | Adds `LLM_ARCH_NEMOCHONK` to `llm_arch_supports_rs_rollback` and extends `build_recurrent_attn_replay` + the recurrent pending-state tensors for multi-update (`ssm_householder_count`) delta-product layers. This is exactly the state-restore/prefix-reuse hole `docs/NEMOCHONK.md` forces us to keep closed ("disable prefix reuse for this model until restore is verified"). ENGINE: `strata-nemochonk` pinned server. |
| `80ca635e1` | model : add Mistral NemoChonk Nano and Flash support (#35028) | **ADOPT (same pin bump)** | Upstream landing of the NemoChonk arch; the fork branch diverged from PR 35028 mid-flight, so this adds the **Flash** variant the pin lacks plus the final `mtmd` model registration (the vision graph the pin's "no nemochonk vision map" note complains about). ENGINE: `strata-nemochonk` server + mmproj. |
| `6a56d78b9` | chat : respect string tool arguments in the autoparser analysis (#34927) | **ADOPT** | `common/chat-diff-analyzer.cpp` fix for tool arguments kept as strings — our fork already curates this exact file family (the qwen3-coder heals `fb1f8b692`); NemoChonk tool-calls ride the same analysis. ENGINE: front end submodule. |
| `3c7ab9acc` | ci : fix workspace ownership after HIP quality check (#34975) | **SKIP** | ggml-org CI runner plumbing (`chown /__w` workaround); this fork ships no GitHub workflows. |
| `e1c548b6b` | mtmd : use BF16 accumulation in the pixtral graph (#34436) | **SKIP (reference only)** | Upstream's mtmd Pixtral graph; this fork's NemoChonk lane carries native Pixtral encoder source in-tree (`third_party/strata-nemochonk/src/nemochonk/nc_mmproj.hpp`) with the HTTP `--mmproj` path wired, so no mtmd Pixtral path is needed for wiring (live encode/quality/HIP parity remains unverified). Keep as optional quality reference (BF16 accumulation). See §1 status update. |
| `f6caa9ecb` | model : read EXAONE 4 sliding window from GGUF (#35037) | **SKIP** | Unrelated architecture. |
| `38edfd25b` | codeowners : refresh teams and maintainer PRs link (#35033) | **SKIP** | Meta file. |

**Verdict for the lane:** one action covers rows 1–2 — bump the `third_party/nemochonk` pin
`ea376968 → c6d7b7c1b` (linear descendant, 7 commits), rebuild `make nemochonk`, re-run
`make test-nemochonk` + `test-nemochonk-gdp` parity, then re-verify (a) mmproj-BF16 loads (unsloth
ships `mmproj-BF16.gguf` 3.38 GB / `mmproj-F16` 3.34 GB) and (b) prefix reuse with `--cache-reuse`
against cold replay before removing the NEMOCHONK.md disable. The in-tree fused decode patch
(`src/nemochonk/gdp.cu` wrapping the pinned `gated_delta_net.cu`) must be re-checked against the
replay changes — both touch the same op.

**Status update (2026-12-30, card 4f01d6):** the pin-era "no nemochonk vision map" note is **stale
for this fork as a wiring claim**: `third_party/strata-nemochonk` carries native Pixtral encoder
source in-tree (`src/nemochonk/nc_mmproj.hpp`) and the HTTP `--mmproj` / `image_url` path is wired
(`strata-nemochonk-pr --help`/strings expose `--mmproj`), so no mtmd vision-map registration is
needed for the path to exist. That flag/strings evidence proves wiring only: no live Pixtral
encode, quality, or HIP parity receipt exists yet (97c285 audit; MODEL-FILES.md row says the same),
and the MTP drafter remains unverified (§5). The HTTP server now counts Pixtral image tokens in
`usage.prompt_tokens` (`9a48c0a36`, merge `40dc12894`, 4f01d6), verified by host tests; vision
output itself is still unverified on live hardware. The pin bump remains for the Flash variant,
built-in MTP/replay and upstream mtmd registration, not for the vision path to exist.

**Review-r1 addendum:** two NemoChonk follow-ups landed on upstream `master` *after* the `mistral5`
sync cutoff and are therefore **not** in the pin-bump range (verified: `3ea58b123`, `67c5ad3dd` are
not ancestors of `origin/mistral5`, whose head `c6d7b7c1b` is itself not yet merged to `master`):
`3ea58b123` adds **built-in MTP for NemoChonk** (converter + `src/models/nemochonk.cpp`) and
`67c5ad3dd` **enables the NemoChonk recurrent rollback** — the upstream-side twin/possible supersede
of the `c6d7b7c1b` fork-lane replay work. Verdicts in §2f; the pin bump itself stays `→ c6d7b7c1b`
until the next `mistral5` sync folds them.

## 2. Upstream llama.cpp — DeepSeek-V4.1 / DSpark / MTP lanes (`3bb63cbcb..mistral5`)

### 2a. Native `deepseek41` model in upstream — the big story of the window

Upstream merged the model this fork runs only through the imported `strata-dsv41` child engine:

| Commit | Subject | Verdict | Why |
| --- | --- | --- | --- |
| `74bca3950` | model: DSV4.1 flash (#31086) | **ADOPT — evaluate gate (front-end submodule bump)** | Upstream now knows `deepseek41` natively: Engram gathered in-graph, BF16 (not MXFP8) Engram conversion, compressed-KV read layers computed once. This contradicts the DEEPSEEK41.md premise "the pinned llama.cpp does not know `deepseek41`" (the USTRAT-6 vocab-override path). 0.5.1 gate: bump the front-end submodule to a tree containing it and confirm (a) vocab/template load with the override **off**, (b) the DSML parser hunks still apply. Full engine parity vs `strata-dsv41` is explicitly out of 0.5.1 scope (gfx1151 perf gate). `WINDOW-1217+` |
| `a07421535` | deepseekv4.1: follow-up review fixes (#31137) | **ADOPT (rides the same bump)** | Same lane. `WINDOW-1217+` |
| `efa8709c5` | deepseek41: prompt processing optimization (#33578) | **PORT reference → `strata-dsv41`** | Fixes multi-ubatch SWA masking + rollback margin bugs and adds the DSpark model + stale-KV fix upstream; the masking/rollback findings map onto `ds4_attn_split`/slot meta. Perf numbers are CUDA; re-measure on gfx1151 before porting kernels. |
| `445d5f041` | deepseek41 : cut the indexer candidate mask memory (#33495) | **PORT** | 20/−6 in `deepseek41.cpp`; the mask is O(n·top-k) — same memory wall the 128 GB UMA box cares about. Apply the trick in `src/dsv41` and the front-end graph if/when #74bca3950 lands. |
| `522d6fdd4` | deepseek41 : read quantized indexer K in place when `fused_idx` is set (#32795) | **PORT** | Dequant-in-place in the indexer; our `ds4_iq*` decode path can mirror it. |
| `e412c6f46`, `4783b1145` | llama : remove fused lightning indexer gating; indexer key rotation into model classes | **ADOPT (bump)** | Graph plumbing the model registration depends on. |
| `1f9533150` | convert : recognize DeepSeek-V4 FP8 block scales in the scale check (#33510) | **ADOPT** | Converter correctness for official FP8 checkpoints (our pack flow reads official shards). |
| `8baabd53b` | llama : scale moe down projection per expert token (#30861) | **VERIFY-then-PORT** | Per-expert-token down-proj scaling — check `ds4_model.cu`/`engine.cpp` expert combine for the same bug class before shipping 0.5.1 quality claims. |
| `d454a204e` | llama: create new fused op for QSA mask (#30640) | **PORT (perf)** | Fused QSA-mask op; this fork already ships QSA kernels (`bench/test_gfx906_qsa_query_swizzle_guard.py`) — mirror the fusion on the HIP side. |
| `c94333133` | model : add hy_v4_flash on the DSA iSWA cache (#32960) | **SKIP** | Different model; watch for the iSWA cache idea. |

### 2b. DSpark (the dsv41 drafter)

| Commit | Subject | Verdict | Why |
| --- | --- | --- | --- |
| `f294bd888` | spec : drop the draft sampler for Markov-context DSpark drafts and the draw chain for greedy ones (#34340) | **PORT** | Our pack recipe *is* the Markov path (`--dspark-noise-token 128799 --dspark-markov-rank 256` in `docs/DEEPSEEK41.md`). Dropping the draft sampler + draw chain on the Markov/greedy paths is a decode-cost win for the `--dspark auto` lane. ENGINE: `src/dsv41` sampler (`include/strata/dsv41/sampler.hpp`). |
| `942a5ad1d` | DSpark: avoid `ggml_cont_1d` for anchors input (#34357) | **PORT** | Copy elision in the drafter anchor path; check `ds4_model.cu` for the same contiguous-ify pattern. |
| `42db93ea2` | model: add Dspark Spark2.5 support (#34316) | **SKIP** | New drafter family (Spark 2.5); no weights in scope for 0.5.1. Revisit when a Spark2.5 GGUF ships. |
| `d0ff6317c` | docs : fix DSpark confidence threshold flag name (`--spec-draft-p-min`) (#31178) | **SKIP** | Upstream doc fix; our flag surface differs. |
| `33aeb17f8` | feat: Inkling 2 DSpark support (#32218) | **SKIP for 0.5.1** | ik2 has its own MTP/dspark mining (`2a96fbe` ik2 grouped IQ/Q2_0 block MMA for DSpark landed in-tree); upstream support is CUDA-first. |
| `7874988b4`, `6d54465e9`, `32bdc3a89` | spec warnings / CI floor / DFlash refactor | **SKIP** | Server/spec-decode harness upstream does not share with this fork's engines. |

### 2c. MTP / speculative decoding — general

| Commit | Subject | Verdict | Why |
| --- | --- | --- | --- |
| `d316259b1` | llama : share the compute buffers of a draft context with its target (#34202) | **PORT** | On 128 GB UMA the DSpark drafter (8 GB weights + its own scr buf) competes with resident experts; sharing target/draft compute buffers is the cheapest UMA win in the window. ENGINE: `src/dsv41` allocator (+ front end when #74bca3950 lands). |
| `04b24aa53` | feat(qwen35): support d2t draft-vocabulary trim for MTP speculative decoding (#29143) | **PORT** | Same feature class our `feat/runtime-head-vocab` phase 2b branch built by hand (verifier dual-graph + draft intersection). Mine their d2t trim for the head-vocab lane before that branch freezes. |
| `a8fad21e9` | mtp: read the target hidden states from a device buffer (#31927) | **PORT reference** | Avoids a D2H sync per MTP step; our `halo-radar-2a` fused `--mtp-q4` head has the same latency target. |
| `a14280f11` | server : avoid re-verifying tokens on checkpoint replay at temp 0 (#33373) | **SKIP** | Verified one-line change confined to `tools/server/server-context.cpp` — the one server file this fork *replaces* (`frontend/strata_context.cpp`). Idea (skip re-verify on temp-0 replay) noted for our context impl. |
| `6a56d78b9` | (also §1) chat : string tool arguments in autoparser analysis | **ADOPT** | Front end. |
| `16f090f92` | server tests : small-test — 95 M multimodal fixture covering toolcalls, vision and MTP | **SKIP** | Test fixture needs the server + mtmd surface this fork trims. |

### 2d. gfx1151 / HIP-relevant optimization set ("early optimizations" ask)

| Commit | Subject | Verdict | Why |
| --- | --- | --- | --- |
| `7c51d8cd0` | HIP: staged uploads for mmapped weights (#33482) | **PORT — highest-value** | 1 MiB staged upload chunks with cached stream + pinned host buffer for mmap'd weights. `strata-dsv41` streams experts + Engram rows from NVMe into VRAM on gfx1151; `halo-opt6c` already added an O_DIRECT arena loader — this is the upload-side twin. |
| `58e38bdf6` | llama : apply the iGPU lazy-mode fallback only when mmap is off (#31957) | **ADOPT** | Two-line fix: with `--load-mode mmap` the lazy-mode fallback wrongly disabled row prefetching on devices without mmap support → one-page-at-a-time faults. Directly our class of bug (Strix iGPU + mmap'd Engram). ENGINE: front-end submodule. |
| `15e50990b` | CUDA/HIP: matrix-core (MFMA) lightning indexer for CDNA2 (gfx90a) (#29050) | **SKIP (port pattern only)** | MFMA is CDNA-only; gfx1151 is RDNA3.5 (WMMA). Structure is a reference for our own QSA/indexer kernels, no cherry-pick. |
| `fda623ac3` | HIP: tune Vega20 MMVQ-to-MMQ batch crossover for speculative verify (#33448) | **SKIP (method ref)** | Vega-specific crossover numbers; our MMQ dispatch gates (`STRATA_PREFILL_MMQ`) need their own gfx1151 sweep — filed under the sweep cards, not an adopt. |
| `3c7ab9acc` | (also §1) CI HIP ownership fix | **SKIP** | CI only. |
| `9b2d8001a` | CUDA: sparse flash attention decode for a q8_0 K/V cache (#33682) | **PORT reference** | Sparse-FA decode over the top-k selection — exactly the dsv41 decode shape; CUDA kernels, re-implement for WMMA if pursued. |

### 2e. MoE cache / mmapped experts (the "mmapped experts" lane)

Upstream built a whole `moe-cache` subsystem in this window. This fork's equivalents are
`feat/expert-cache-residency` (elastic VMM cache, halo-opt5b) and the `strata-nemochonk`
`cache` placement preset. Grouped verdicts:

| Commits | Subject | Verdict | Why |
| --- | --- | --- | --- |
| `0c93da0d7` (+ `64aa64d1d` `--ple`/`--shard` in `moe-cache-tune.py`) | common : `--moe-cache-fit` picks cache args from measured memory | **PORT the rules** | The sizing rules (`docs/moe-cache.md`) encode what we hand-tuned in `cmake/nemochonk.mk` presets and `strata-dsv41 --vram-experts`; adopt the *decision rules* into our launcher presets/`tools/dsv41`, not their C++ (our params differ). |
| `2ed8d0971`, `e58e01624`, `9ffa84fc8`, `90a6562cd` | pipelined direct-I/O expert reads; skip fetch when pinned; pin host experts with `-lm auto` | **PORT** | Pipelined O(Direct) upload + pin-then-skip is the same pipeline `halo-opt6c` started; adopt the pipelining + pin-avoidance order. |
| `cb892788b` | load_tensors: disable mmap prefetch on oversized models (#34074) | **ADOPT-verify** | 111 GB IQ1_M packs on a 121 GiB UMA box are "oversized"; prefetch storms evict the page cache the Engram depends on. Check our loader's behavior at >RAM model sizes. |
| `58e38bdf6` | (also §2d) iGPU lazy-mode fallback vs mmap | **ADOPT** | Same fix, cache-relevant half. |
| `16284da37`, `e7ec6361d`, `c4b6890f8`, `864f14b86`, `d8f2a2a26`, `b3f8560b5`, `4c4a0f0a4`, `a2b301831`, `c4fb57969`, `f8b2ea0be` | moe-cache subsystem internals (non-host CPU buffers, cross-backend experts, per-device bind, bank dedup for looped layers, in-graph CPU share, MUL_MAT_ID opt, node reserve, draft exclusion, LRFU hybrid, prefill-scratch reuse) | **SKIP as code / TRACK as design** | They are inseparable from upstream's `llama-moe-cache.cpp` graph integration; our residency work is on VMM + own scheduler. Take three design notes into the residency card: draft models must not inherit the cache (`a2b301831`), prefill scratch doubles as decode cache (`f8b2ea0be`), LRFU beats plain LRU (`c4fb57969`). |

### 2f. Review-r1 REST sweep — upstream `master` after the `mistral5` cutoff (`2026-12-17T23:10Z → b580dc116`, 198 commits, all verified un-mined)

Enumerated via `api.github.com` pagination (`scratch/9492ff/rest/p{1,2}.json`), set-differenced
against a full `git rev-list origin/mistral5` (`rest/mistral5-ancestry.txt`, 5,253 shas): **198/198
absent** from the mined lineage. Per-lane verdicts for every lane-relevant commit; the remainder
buckets stated explicitly at the end.

**NemoChonk / MTP (closes the §1 addendum):**

| Commit | Subject | Verdict | Why |
| --- | --- | --- | --- |
| `3ea58b123` | model : support built-in MTP for NemoChonk (#35052) | **ADOPT — pin-lane watch (engine)** | Built-in MTP draft wiring in `src/models/nemochonk.cpp` + converter (`conversion/nemochonk.py`, 43/−38). This is the upstream answer to the unsloth `38eddb318` indexer-cache SIGSEGV lane (§6b) and the MTP-drafter gap in §5/§6. Lands in the `strata-nemochonk` pinned server — take it with the next `mistral5` sync, re-verify the `mtp-…-Q8_0` drafter matrix (§1). |
| `67c5ad3dd` | models : enable NemoChonk recurrent rollback (#35206) | **PORT reference — supersede-check vs `c6d7b7c1b`** | Same surface as the §1 fork-lane replay work (`llama-memory-recurrent.cpp`, `delta-net-base.cpp`, arch opt-in; carries an `rs_replay` follow-up TODO). Before writing the 0.5.1 NEMOCHONK.md replay story, diff the two implementations and keep one — the fork bump alone may now be redundant if upstream re-lands it into `mistral5`. |
| `77ea610b2` | llama : separate the NextN hidden state width from `n_embd_out` (#34462) | **ADOPT (rides the §7.2 front-end bump eval)** | MTP plumbing (`common/speculative.cpp`, `llama-context`, hparams) the built-in-MTP shape needs; conflicts surface to catalog at bump time. |
| `8f3abefc7` | llama: re-create the KV cache when flash attention resolves to disabled (#26460) | **VERIFY** | Perf/layout bug class: FA resolved-off leaving a wrong-layout KV cache. Our engines build their own caches, but the dsv41 SWA/DSA slot-meta path deserves one grep before release claims. |

**gfx1151 / HIP ("early optimizations"):**

| Commit | Subject | Verdict | Why |
| --- | --- | --- | --- |
| `7106edaff` | HIP: batch small rows into staged upload chunks (#35322) | **PORT — joins `7c51d8cd0` (§2d)** | Same file (`ggml-cuda.cu`, 45/−15): small rows now coalesce into the 1 MiB staged-upload chunks — the second half of the staged-upload story for mmap'd experts/Engram rows. Port both together into the `strata-dsv41` loader. |
| `9eb67f8fe` | CUDA/HIP: optimize the masking kernel for sparse tile fattn, tuned RDNA3/4 + CDNA1 (#32741) | **PORT — measure-gated** | First upstream fattn tuning explicitly for **RDNA3/4** (`fattn.cu` 171/−58, sparse-tile masking + register-pressure fix). Directly our GPU family; adopt the tuning under our own gfx1151 bench, not blind. |
| `5c9cd370b` | CUDA: optimize software UE4M3 and F8_E4M3 to fp32 decode on HIP (#33149) | **PORT** | 29 lines in `common-float.cuh`: software E4M3→fp32 decode fast path for HIP. Our MXFP4/MXFP8 expert decode paths call the same slow conversion. |
| `127699c61` | cuda : BF16 for the gated delta net decode fusions (#34787) | **PORT reference → HIP** | GDN decode-fusion rework (BF16 accum, `ssm-conv` pairing, 95/−42 in `fusion.cu`) — the op family our `gdp.cu` wraps (§4 item 3); mirror when translating `gdp3<>` to HIP. |
| `cbaade73f` | cuda : tile `ssm_conv_state` fusion along tokens for prompt batches (#34386) | **SKIP (method ref)** | CUDA-only launch tiling; note the token-tiling idea for our recurrent-layer prefill kernels. |
| `5079a9723` / `42d85ab2d` | release : disable Ubuntu ROCm, revert HIP compression (#35140) / `GGML_HIP_OFFLOAD_COMPRESS` (#35094) | **VERIFY (build)** | Upstream flipped fatbin compression ON→reverted for 23-target release builds (PC32 relocation reach). Our single-target `gfx1151` builds are unaffected, but the engine's HIP CMake should state the compression choice explicitly rather than inherit a moving default. |

**MoE cache / fit / KV offload (mmapped-experts lane continued):**

| Commit | Subject | Verdict | Why |
| --- | --- | --- | --- |
| `841b0c287` | fit : measure DFlash draft contexts, keep the draft ubatch in `--moe-cache-fit` (#35189) | **PORT the rules → §2e fit lane** | `common/fit.*` (+88/−34): sizing must measure draft contexts and count the draft ubatch — exactly the drafter-fits-UMA problem our `--fit`/preset logic has for DSpark/DFlash (§6b `#729`, `#489`). |
| `d106dbe71` | server : allocate VRAM for mmproj with `--moe-cache-fit` and `--fit` off (#35356) | **PORT the rule** | 2-line sizing fix: mmproj VRAM must be reserved even with `--fit` off. Our launcher presets make the same fit-off choice for nemochonk vision. |
| `cf11ccf42` | Add MoE Cache Warmup (#35301) | **TRACK** | 103-line warmup pass in `llama-moe-cache.cpp`; design note for our expert-cache-residency card (pre-touch pinned experts before first decode). |
| `000778bff` | moe-cache : decide the in-graph lookup after the experts are pinned (#34577) | **PORT the lesson** | Ordering bug: supports-check ran before pinning, so mmap'd-then-pinned experts never took the in-graph lookup. Our residency code checks capability at load start — audit for the same ordering. |
| `3432cc9af` | moe-cache : avoid double-counting speculative pages on Apple (#34961) | **SKIP (design note)** | Apple-specific accounting; note "draft pages must not double-count in residency budgets". |
| `927f2a29a` | moe-cache : start documenting various environment variables (#35385) | **SKIP** | Upstream env-var docs. |
| `20dfac565` | llama : keep the K/V of sparse attention layers in a mapped file (`--kv-offload-dir`) (#34174) | **TRACK** | Sparse-layer KV spilled to a mapped file (`llama-graph.cpp` +163) — same UMA pressure-relief direction as our Engram/NVMe streaming; deep graph integration, no cherry-pick. |

**Template / vocab / chat lane (feeds §6):**

| Commit | Subject | Verdict | Why |
| --- | --- | --- | --- |
| `1e64a02f0` | jinja : do not consume member numerics as float (#35114) | **ADOPT → minja/template lane** | Lexer fix (`common/jinja/lexer.cpp`) with `test-jinja` fixture; same heal family as our `dict()` heal — bundle with the §7.4 template batch. |
| `87a9305f0` | jinja : fix `dictsort` to return list of tuples (#35099) | **ADOPT → minja/template lane** | `common/jinja/value.cpp` semantic fix + fixture; templates that `dictsort` today get wrong shapes. Same bundle. |
| `f9e6c2572` | vocab : split digits individually for DeepSeek LLM (#35304) | **ADOPT — verify vs our override** | 2-line `llama-vocab.cpp` pre-tokenization fix removing DeepSeek from the digit-merge exclusion (drops a `known-mismatches` row). Our USTRAT-6 vocab-override path must re-run the pre-tokenizer suite so the fix and the override agree. |
| `af0cdb0a1` | vocab : replace `std::regex` with a dedicated pre-tokenizer regex engine (#35021) | **SKIP as code / TRACK** | 1.7k-line engine swap (`llama-vocab-regex.*`); merge-conflict surface for the §7.2 front-end bump. Correctness fixes that ride it go via targeted adopts. |
| `38551e82b` | vocab : fix AFMOE/SUPERBPE/TINY_AYA/LAGUNA pre-tokenization (#35303) | **SKIP** | Other token families; re-check only if we add those models. |
| `12e4ac331` | chat : refactor chat parsers into `common_chat_dialect` with reasoning-effort caps (#35332) | **SKIP as code / PORT reference** | 231-line `common/chat.cpp` restructure + per-model parser caps incl. `parsers/deepseek.cpp` — mine the **reasoning-effort cap semantics** for our `reasoning_effort low..max|1-100` surface (DEEPSEEK41.md §6), but the refactor itself fights our curated parser heals. |
| `2bd161d32` | common : implement hint injection for tools (#33394) | **TRACK** | New tool-hint surface in `common/chat.*` + server flag; evaluate against our autoparser lane before 0.5.2. |
| `25dc00738` | vendor : update cpp-httplib 0.72.0 (#35133) | **ADOPT (security-vendor bump)** | Our front end vendors httplib and already curates security backports (§Method row 1) — pull the vendor bump through the same audit flow. |
| `12dc2ba79` | common : honor JSON schema in the Kimi K2 chat parser (#35194) | **SKIP** | Kimi parser family we do not ship. |
| `5e6424ef9`, `b4db4ebf8`, `d01252fb5`, `998b40928`, `e922afc6e`, `7e9975545` | Muse Glimmer parser/vision/video set + mtmd embedding transfer | **SKIP** | mtmd surface is Inkling-scoped in this fork; `7e9975545` (embeddings direct to `llama_batch_ext`) is a design note for our mtmd feed path. |

**Remaining bulk of the 198 (bucketed SKIPs):** other-backend kernels with no HIP/UMA read-across or
not in our scope — OpenCL 34, Vulkan 27, CUDA-agnostic 19, other backends (hexagon/webgpu/CPU-SVE/
SpacemiT/llama-bench) 19, Metal 6, SYCL 7; CI/tests/docs/UI/release 15; unrelated models and misc
convert/gguf fixes (Quark, GPT-NeoX GELU, Falcon, GLM-4, minicpm5moe, nemotron-h/minimax div-by-zero
guards, gguf-py URL/license fixes, inkling/inkling2 `OUT_PROD` + SWA `ggml_cont` copy elides);
server-router/service-mode/`u8path`/ASR-language changes (this fork replaces the server context —
`a537382b2` KV-full pause+recompute and `7de71dc21` shared-prefix across slots are noted as design
references for our context impl, not adopts). Every non-SKIP item above carries a named surface;
nothing else in the window touches mistral/nemochonk/deepseek/dspark/mtp/mmapped-experts/template lanes.

## 3. `strata-dsv41` in-tree vs upstream

In-tree import state (verified live): `bd2dbb9` imported Strata v0.2.4 (`96ca4383`) `src/dsv41`
**unmodified** — `git diff bd2dbb9 HEAD -- src/dsv41 include/strata/dsv41` is **empty** on `main`;
the only touching commit is doc/template `152c5af` (A6000-VM first light + the ISTA `1017` template);
`06fa6c4` (`cc7bb29`) flipped nothing but the build default (`STRATA_BUILD_DSV41=ON`).

**The gap is enormous and fresh.** `Niko1221/Strata` is at tag **v0.2.40** (`715c2c3b`, 2026-12-23
01:53 UTC) — **8,887 commits** ahead of our import (GitHub compare `96ca4383...715c2c3b`), 36 releases.
We track a moving upstream we deliberately froze; these are the changes inside the card's lanes
(all Dec-22/23 unless noted; mined via GitHub API — `scratch/strata-commits.txt`):

| Upstream commit | What | Verdict |
| --- | --- | --- |
| `8c8fad577` + `2798a703d` + `8f555baad` | **DeepSeek-V4.1-Flash-1214 cleanroom engine unified across CUDA, AMD HIP, Metal, SYCL**, product-integrated (control/serve/CLI/Docker/docs) | **ADOPT — strategic.** The 1214 gap (§5) has an upstream answer with a HIP path already. 0.5.1 scope decision for the operator: re-import `src/dsv41` from v0.2.40 (big diff, our fork's HIP fixes may already be upstream) or stay on 1017 and defer. Either way DEEPSEEK41.md must say "1214 supported upstream, not in this fork yet". |
| `3c23c5407`, `0d4f9a5e8`, `a1831f60a` | dsv41 **vision**: `--mmproj` + `DsPictures.build()` + `has_vision()`, official `image_token_id 129264` fix, CPU vision fallback | **ADOPT with 1214 re-import** — closes the dsv41 mmproj gap (§5) from upstream. **Done in this fork (card 9a21a2, merge `1aa8bbae8`):** front end `--mmproj` (`mtmd` `deepseek41v`, backported PR #31086) sends `SVE1` rows into `strata-dsv41`; see DEEPSEEK41.md and §5 row below. |
| `a46032afc` | dsv41 HIP: `cublasGemmAlgo_t` → `hipblasGemmAlgo_t` in `hip_extra.h` | **PORT** — a HIP-compat fix in the exact header we vendored (`include/strata/dsv41/hip_extra.h`); needed for any re-import anyway. |
| `d8443d695`, `849d11331` | Pascal `__grid_constant__` drop; Metal/SYCL p2p stub + CUDART guard | SKIP (platform guards we do not need on HIP; revisit at re-import). |
| `3504e40c0`, `f83057469`, `508f1cfb1`, `5e70083d2` | Strata's **cleanroom NemoChonk engine**: GGUF IQ/K-quant loader + kernels + **DMTP-5 (spec decode) + Vision**, GSQ-RCO multi-arch CUDA + SIMD CPU experts, Xe2/AVX2 lanes | **TRACK → new card.** This is a second path to NemoChonk (native in Strata's engine family) that bypasses the pinned eauchs server entirely; its DMTP-5 parity suite (`5e70083d2` "100 % residency-invariant DMTP-5 parity") is the acceptance model any 0.5.x nemochonk-native port should copy. |
| `22564c358`, `3cc251b85`, `ab73e9fe6` | preserve `--dmtp5` on Linux AMD KFD/iGPU; reserve-double-sub + WDDM/vision OOM guards; Mac working-set step-down | **PORT reference** — the AMD-iGPU residency handling (`22564c358`) is directly our box class. |

`WINDOW-1217+` applies to this whole table (upstream Strata is *still moving*, v0.2.40 shipped
minutes ago; the §2f closure covers only the llama.cpp-side window, not Strata's).

**gfx1151 status of the engine (verified):** `CMakeLists.txt` builds `strata_dsv41_kernels` under
`STRATA_ENABLE_CUDA OR STRATA_ENABLE_HIP` (gfx906 excluded) — the HIP *build* gate is open, but
`docs/DEEPSEEK41.md` documents bring-up **only on the A6000 CUDA VM** and contains no gfx1151/Strix
measurement section. "gfx1151 parity" is therefore an unproven claim today: the 0.5.1 release needs a
dsv41-on-Strix bring-up + measurement card (HIP tests exist — `hip_or_cuda.h` shim, `ds4_iq_hip*.inc`)
before the release can claim it.

## 4. `strata-nemochonk` today → gfx1151 HIP port candidates

Today (branch `halo-window/4157a4`, merge `0ed6e86`, **not yet in rc-v051**): `make nemochonk` builds
the pinned eauchs server with `CHONK_GPU ∈ {3090ti, a6000 (SM86), 4090, ada (SM89), blackwell (SM120),
ampere-ada, metal, cpu, auto}` — **no HIP target**; `check-nemochonk` hard-fails without `nvcc`.
`src/nemochonk/gdp.cu` + `gdp.cuh` add the opt-in fused `gdp3<>` decode kernels (8/16/32 lanes,
`CHONK_GDP=8|16|32`) wrapped around the pinned `ggml-cuda/gated_delta_net.cu`.

HIP port candidate list (what has to move, in build order):

1. **Build lane** — `cmake/nemochonk.mk` + `cmake/nemochonk.cmake`: add `CHONK_GPU=strix` mapping to
 `-DGGML_HIP=ON -DGGML_ROCM_TARGETS=gfx1151` with the house compiler env
 (`$HOME/rocm/install/bin/amdclang{,++}`, `LD_LIBRARY_PATH=$HOME/rocm/install/lib` — the exact
 configure the engine already uses); relax `check-nemochonk`'s nvcc gate to accept hipcc.
2. **The fork's CUDA-only delta** — the NemoChonk model itself is backend-neutral ggml graph code;
 the CUDA surfaces are (a) `gated_delta_net.cu` + the lightning-indexer/sparse-selection ops the
 model registers, (b) MXFP4 expert matmul paths, (c) our `gdp.cu` wrapper. Items (a)/(b) already
 have ggml HIP fallbacks or generic paths in-tree upstream — the gate is *correctness on HIP*, not
 missing kernels; run `tests/test-backend-ops` scoped to the used ops on gfx1151 first.
3. **`gdp3<>` fused kernels → HIP**: straight `hipcc` translation is mechanical (same warp ops), but
 `<<<grid,block>>>` launches assume 32-wide warps both ways (RDNA3.5 wave32 — fine) and the
 `CHONK_COMPARE_GGML` parity jig (`make test-nemochonk-gdp`) must be re-pointed at
 `libggml-base.a` + `libggml-hip.a` from the HIP build dir. Follow the engine's `hip_or_cuda.h`
 shim pattern (`include/strata/dsv41/hip_or_cuda.h`) instead of inventing a new one.
4. **Memory placement**: `CHONK_PLACEMENT=cache` (`-ngl all -ncmoe 13 --moe-cache-mib 2048`) was
 tuned for a dedicated 24 GiB RTX card. Strix UMA has no host/device wall — the preset should
 become `fit` with a Strix preset (`CHONK_ARCH_strix`), and the expert-cache-preset doc gets a
 121 GiB-UMA row. Cross-check against the §2e `--moe-cache-fit` rules.
5. **Vision/MTP**: test `mmproj-BF16.gguf` (3.38 GB) on HIP — the native Pixtral encoder source
 (`nc_mmproj.hpp`) and HTTP `--mmproj` path are in-tree/wired, but live encode/quality/HIP parity
 remains unverified and needs that test (no pin bump needed for the path to exist, §1 status
 update); the `mtp-...-Q8_0` drafter (3.53 GB) is still "unverified" per `docs/NEMOCHONK.md` even on CUDA.

## 5. Gap table: card claim vs verified state

| Card claim | Live state |
| --- | --- |
| "strata-nemochonk = CPU/CUDA-variant TODAY" | True (merge `0ed6e86`, `halo-window/4157a4`); CPU and CUDA SM86/89/120 + Metal targets only. |
| "nemochonk has no vision map (mmproj-BF16 unusable)" | **Stale for this fork as wiring:** true of the pinned `ea376968` mtmd graph, but in-tree native Pixtral encoder source `third_party/strata-nemochonk/src/nemochonk/nc_mmproj.hpp` and the HTTP `--mmproj`/`image_url` path exist (`--mmproj` in live binary only proves wiring). Live Pixtral encode/quality/HIP parity is still unverified (97c285 audit). 4f01d6 (`9a48c0a36`) image-token accounting is host-test verified; vision output is not. Upstream `80ca635e1` registration is not required for the in-tree path. |
| "MTP draft path unverified" | Confirmed (`docs/NEMOCHONK.md` "vision, MTP … remain unverified"); unsloth ships the Q8_0 MTP drafter (§6). |
| dsv41 mmapped experts / Engram streaming | In-tree engine streams Engram from NVMe (`DS4_STORE_ZC*` knobs); the staged-upload (§2d) and oversized-prefetch (§2e) fixes are the upstream twins. |
| dsv41 vision | **Updated 2026-12-30 (card 9a21a2):** the tag was stale — `unsloth/DeepSeek-V4.1-Flash-1214-GGUF` ships `mmproj-BF16.gguf` (972,208,288 B, sha256 `22fac260c90f56b49f7395c53a039670e18c8add620fbc295419919d8aacf346`) and upstream llama.cpp PR #31086 adds `deepseek41v` (mtmd image preprocessor + reading-order block, no `v.token_embd.img_pad`). Backported the mtmd hunks in the llama.cpp fork pin (`d6fa78b`) and wired the front end `--mmproj` + SVE1 rows into `strata-dsv41`. |
| 1214 model revision | **Unsloth doc updated 2026-12-14: DeepSeek-V4.1-Flash-1214 is out** (Terminal-Bench 4.1 39.2 → 61.1). In-tree engine + docs are 1017-only, and unsloth warns **1017 drafters must stay paired with 1017 weights**. 1214 support = new card (drafter + template `encoding.py` reference, no jinja template shipped upstream). |

## 6. Recommended configs from unsloth docs / model cards (adopt into docs + presets)

**DeepSeek-V4.1-Flash (1017 and 1214)** — unsloth card + guide (guide updated 2026-12-14):

| Item | Value | Note |
| --- | --- | --- |
| sampling | `temperature 1.0`, `top_p 1.0`, `top_k 0`, `min_p 0.0` | our DEEPSEEK41.md run block uses `--top-k 64` — **mismatch, fix in 0.5.1 docs** |
| thinking | `--chat-template-kwargs '{"reasoning_effort":75}'` default; `100` = max; `'{"enable_thinking":false}'` off | engine already takes `reasoning_effort low..max|1-100` |
| context | 1M ctx, `max_tokens ≥ 256K` recommended ceiling | engine `--max-context 131072` — raise where UMA allows |
| mmap/lazy | `--load-mode mmap --lazy-mode on --override-tensor "per_layer_token_embd.weight=CPU"` | PLE/Engram read-on-demand; pairs with §2d `58e38bdf6` |
| Engram mix-match | IQ4_NL 110.6 GB / Q5_K 135.2 GB / Q6_K 161.3 GB / Q8_0 208.9 GB / BF16, `--ple <file>` | our pack already pins IQ4_NL (`Engram-IQ4_NL.gguf`); document the swap via `engram/set_split.py` |
| DSpark | ~1.3–1.5× decode on 1017; drafter 8 GB Q8_0 / 8.5 GB BF16; **drafter must match the checkpoint revision** | matches our `--dspark auto` + `dspark-…-1017-Q8_0` pack |
| quant choice | UD-IQ1_S needs ~64 GB RAM+VRAM (Engram on SSD); UD-Q2_K_XL/IQ2_XXS ~92 GB | the Strix Halo 121 GiB UMA box covers IQ1_S→IQ3_S resident-class configs with experts cached |
| quality claims | unsloth could not reproduce GSQ-RCO recovery (IQ1_M claim 98.7 → measured 97.24, p=0.0013; IQ2_XXS claim 100 → 98.38, p=0.0001) | DEEPSEEK41.md cites ISTA's "98.7 % kept" without this caveat — add one line in 0.5.1 docs |

**NemoChonk Nano 95B A7B Preview** — mistralai card + unsloth guide:

| Item | Value | Note |
| --- | --- | --- |
| sampling | `temperature 1.0`, `top_p 1.0`, `top_k 0`, `min_p 0.005` | put in `run-nemochonk` defaults |
| reasoning effort | `low` / `high` (default) / `max`, set per request | template kwarg; server has v15 template pinned already |
| context | 1,048,576 tokens max | our lane pins 8,192 — document the ceiling, keep default |
| quant choice | UD-Q4_K_XL 53.4 GB (KLD 0.0016, keeps MXFP4 experts lossless) is the sweet spot; UD-Q8_K_XL lossless 58 GB | both fit Strix UMA easily |
| vision | `mmproj-BF16.gguf` 3.38 GB / `mmproj-F16` 3.34 GB | native Pixtral encoder source `nc_mmproj.hpp` + HTTP `--mmproj` wired in-tree; live encode/quality/HIP parity unverified. Pin bump not needed for the vision path to exist, only for upstream mtmd/Flash/MTP (§1) |
| MTP spec-decode | `mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf` 3.53 GB (BF16 5.11 GB); Mistral reference uses 3-token MTP | vLLM fork serves `num_speculative_tokens: 3` |
| template parity | ggml template matches `mistral_common` 255/301; unslothai's fork template fixes reach **301/301** | **ADOPT**: port their template-heal set from `unslothai/llama.cpp pin-nemochonk` into our minja/template lane (joins the `dict()` heal family); cross-check `--jinja` path for `reasoning_effort` + tool-call JSON re-serialization |

**Review-r1 addendum (§2f template/vocab lane):** the post-cutoff window adds two jinja semantic fixes
(`1e64a02f0` member-numerics lexing, `87a9305f0` `dictsort` tuple shape — both with `test-jinja`
fixtures) and one DeepSeek pre-tokenization fix (`f9e6c2572` per-digit split) to the same heal family —
bundle all three into the §7.4 batch and re-run our pre-tokenizer + template parity fixtures with the
USTRAT-6 vocab override both on and off. The `12e4ac331` reasoning-effort-cap semantics feed the
`reasoning_effort` row above.

## 6b. unslothai/llama.cpp pin set (mined live: `pin-nemochonk`, `pin-mtp-draft-head-nemochonk`, `master` through pin-round 14.2 `247713b8d`)

Unsloth's fork is pin-managed (`scripts/unsloth/pr-set.json`, `feature-checks.json`); the pins relevant
to this release, with the verified opt-in switches and what they fix:

| Pin | What it is (from their `feature-checks.json`, verbatim semantics) | Verdict for us |
| --- | --- | --- |
| `#738` (folds `#755`) | NemoChonk chat template fixes — the set behind their claimed **301/301** parity vs `mistral_common` | **ADOPT the template changes** into our minja/template lane (joins the `dict()` heal family); re-run our own parity fixture, do not trust the count second-hand |
| `#776` | NemoChonk GDP layers roll back a rejected MTP draft **in place** by replaying the recurrent state (`LLAMA_NEMOCHONK_RS_ROLLBACK=0` restores checkpoint path) | **PORT reference** — same problem class as §1 `c6d7b7c1b`; combine both before enabling spec-decode on the chonk lane |
| `#780` | `LLAMA_MTP_DRAFT_HEAD_NEMOCHONK=1`: draft head read in place | **PORT** for the MTP drafter lane (their `pin-mtp-draft-head-nemochonk` branch is the wiring reference) |
| `#820` | `LLAMA_KV_RESIDENT_DSA=1`: resident KV window for NemoChonk sparse attention | **TRACK** (perf idea for the 1M-context lane; needs our own gate) |
| `#777`, `#793` | NemoChonk MoE prefetch overlap on shortcut layers; layer-major prompt pair-packing of expert copies | **PORT candidates** (both scheduling-only; re-measure on gfx1151) |
| `#489` | **`--fit` caps an iGPU at host memory left after the resident input layer — a BIOS carve-out is not capped by free system memory** (`test-fit-uma` ctest) | **ADOPT-verify** — this is the Strix Halo fit bug: our UMA box runs exactly this BIOS carve-out layout; mine their diff before our fit/preset logic hardcodes anything |
| `#729` | `--fit` load ladder restacked on the DeepSeek-V4 draft hookup (projector + draft spill to CPU, `n_ubatch` step-down, refuse unfitted load on measurement error, iGPU reserve off by default) | **PORT the ladder rules** into `strata-dsv41` sizing (§2e rules lane) |
| `#735`/`#736` | KV preemption: park a sequence's KV in host RAM when the unified cache fills; DeepSeek-V4 unified row pools report shared cells so a request parks instead of failing (`--preempt-ram`) | **TRACK** — big UMA-friendly feature; not a cherry-pick (deep graph integration) |
| `38eddb318` (branch `pin-nemochonk`) | llama-model.cpp: **always keep the NemoChonk MTP draft context's indexer cache** — otherwise `--spec-type draft-mtp` SIGSEGVs in `sched_reserve` | **PORT (must-fix)** — upstream #35028 (and therefore eauchs' `c6d7b7c1b`) ships without this fix; report upstream and carry the 6-line patch on our nemochonk build lane |

Note: unsloth's `master` had **540 commits not in the Dec-17 upstream window** — their pins doubled as
a partial view of the then-git-unreachable `WINDOW-1217+`; that window is now closed by the §2f sweep
(review r1), so re-validate these pin rows against §2f verdicts before the freeze.

## 7. v0.5.1 ADOPT set (defines release scope)

**Must-land (model support):**
1. `third_party/nemochonk` pin bump `ea376968 → c6d7b7c1b` (§1) + gdp patch re-check + mmproj/MTP/prefix-reuse verification matrix on the pinned server (CUDA box or CPU placement on the small local lane — never beside the resident brain). The vision path exists in-tree (native Pixtral source `nc_mmproj.hpp` + wired HTTP `--mmproj`, §1 status update) but live encode/quality/HIP parity is unverified; the matrix covers that and MTP. **Watch (§2f):** built-in MTP `3ea58b123` + recurrent-rollback `67c5ad3dd` land on master *after* the sync cutoff — supersede-check the rollback pair and take MTP with the next `mistral5` sync; carry unsloth `38eddb318` until then.
2. Front-end submodule forward-merge carrying native `deepseek41` (`74bca3950` + `a07421535` + graph deps `e412c6f46`/`4783b1145`) with the DSML-heal + minja-heal branches re-based on top; gate = existing dsv41 smoke (`tools/dsv41/smoke.py` names Paris) + parser test-suite unchanged (§2a). Conflict surfaces to catalog at bump time now include `b8cf501a3` (create_memory refactor) and `af0cdb0a1` (pre-tokenizer regex engine) — §2f.
3. `58e38bdf6` iGPU lazy-mode fix + `6a56d78b9` autoparser string-args fix (both tiny front-end adopts) + `25dc00738` cpp-httplib 0.72.0 vendor bump through the security-vendor audit flow (§2f).
4. Template/minja batch: the jinja-parity fixes listed in `scratch/9492ff/nemo-mine/lanes3.txt` that touch features our shipped templates use, re-based under our `dict()` heal, **plus** the unslothai 301/301 NemoChonk template set (§6), **plus** the review-r1 window trio `1e64a02f0`/`87a9305f0`/`f9e6c2572` with the pre-tokenizer suite re-run (§6 addendum).
5. Docs-only: DEEPSEEK41.md sampling fix (`top_k 0`), GSQ-RCO caveat line, Engram mix-match note, drafter↔revision pairing line; NEMOCHONK.md preset + recommended-sampling table; README "1214 exists, not yet supported" honesty line (§5).

**Should-land (early optimizations, gfx1151):**
6. `7c51d8cd0` + `7106edaff` staged mmap uploads (bulk rows + small-row batching) into the `strata-dsv41` expert/Engram loader (bench with the existing spill/UMA guards; exclusive-window rule does NOT apply — this is not a second engine). Plus `5c9cd370b` UE4M3/E4M3→fp32 HIP decode fast path and the measure-gated `9eb67f8fe` RDNA3/4 sparse-tile fattn tuning (§2f).
7. DSpark Markov-sampler drop (`f294bd888` semantics) + drafter compute-buffer sharing (`d316259b1` semantics) in `src/dsv41`.
8. `cb892788b` oversized-model prefetch behavior check on 111 GB packs; fit-rule adopts `841b0c287` + `d106dbe71` and the `000778bff` pin-ordering audit in our preset/fit logic (§2f).

**Operator scope call required before the release branch cuts (this mine cannot make it):**
9. **v0.2.40 re-import of `strata-dsv41`** (§3): upstream froze-at-v0.2.4 is now 8,887 commits away and
 ships 1214 + dsv41-vision + HIP unification. Re-import = biggest model-support win available for
 0.5.1 but carries a large diff audit (fork HIP deltas vs upstream's own HIP work); staying on 1017
 is legitimate only with the honesty line in the README (§5). Decision + card, not silent drift.

**Explicitly out of 0.5.1:** Spark2.5, EXAONE 4, pixtral mtmd, moe-cache code-level adoption (design
notes only), upstream CUDA/Metal/HIP-kernel perf ports beyond §2d, DSV4.1-Flash-**1214** support
(new card), `strata-nemochonk` native poly port (multi-week plan already in NEMOCHONK.md).

**Pre-tag re-check:** the Dec-17→head window is **closed** (§2f, REST sweep + recovered git
transport, both routes agreeing on 198/198 un-mined). What remains before the freeze is only the
*normal* drift check: one final `mistral5`/`master` delta sweep from `b580dc116` forward at
branch-cut time, re-validating the §2f rows against whatever the sync folded in.

## Appendix — receipts

- Lane enumerations: `<scratch>/nemo-mine/lanes*.txt` (git-log sweeps over `3bb63cbcb..origin/mistral5`).
- Post-pin nemochonk list: `git rev-list --count ea376968..origin/mistral5` = 7; per-commit stats printed in session.
- Fork pin lineage: `git log --oneline -12 7b97450c3` (submodule), fork-master stale snapshot `3bb63cbcb` dated 2026-10-20, `merge-base(origin/mistral5, fork/master) = 3bb63cbcb`.
- Unsloth pins inventory: `<scratch>/uchecks.json` + extract `/tmp/uch.out` (feature-checks entries for `#489/#729/#735/#736/#776/#777/#780/#793/#820`, NemoChonk template `#738`+`#755`, MTP indexer-cache fix `38eddb318`).
- Strata gap: GitHub API `compare/96ca4383...715c2c3b` → `total_commits: 8887`; tags API (`v0.2.5`→`v0.2.40`); Dec-22/23 dsv41+nemochonk commit list `~/.hermes/.../scratch/strata-commits.txt` (page 1 of `commits?since=2026-10-24`).
- Network receipts: `<scratch>/{ggml.log,ggml2.log,niko.log,fork.log,unsloth.log,strata.log}` — ggml-org **git transport** unreachable during the first-pass session (RC=124 twice, one earlier RC=124 `ls-remote`); all other GitHub remotes reachable at least once. **Review-r1 correction:** REST (`api.github.com`) worked throughout, and git transport recovered 2026-12-23 01:27 EST — fetch receipt `<scratch>/ggml3.log` (RC=0, `ggml/master` = `b580dc116`).
- §2f sweep receipts: `<scratch>/rest/` — `p1.json`+`p2.json` (raw REST pages, `since=2026-12-17T23:10Z`, 100+98 commits, head `b580dc116` 2026-12-23T01:44:57Z), `window.json` (compact 198), `mistral5-ancestry.txt` (`git rev-list origin/mistral5`, 5,253 shas), `unmined.json` (198/198 absent), `c<sha>.json` (per-commit file stats for every verdict row). Ancestry spot-checks: `3ea58b123`/`67c5ad3dd` `merge-base --is-ancestor` → NOT in `origin/mistral5`; `c6d7b7c1b` NOT an ancestor of `ggml/master`.
- Model-card captures: HF unsloth/DeepSeek-V4.1-Flash-1017-GGUF; HF mistralai/NemoChonk-Nano-95B-A7B-Preview; unsloth.ai `/docs/models/deepseek-v4.1-flash` (updated 2026-12-14), `/docs/models/mistral-5-nemochonk.md`.
