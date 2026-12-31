# FROZEN PREREG — UnbiasedHalo `1d5422` [exl3-dense-mixed-family-guard]

Status: **FROZEN host-only PREREG + RO/host tests landed on node3; NO node2 GPU/heavy compile, NO downloads/weights,
NO real weights, NO merge/done.**  Branch `feat/1d5422-dense-mixed-family-guard` off `main 69e8d408e`; worktree
`/home/ctmar/work/wt/unbiased-halo/1d5422-dense-mixed-family-guard`; scratch
`/home/ctmar/scratch/unbiased-halo/1d5422-dense-mixed-family-guard`.  No `.codegraph/` index in this repo
(targeted `rg`/reads).  Card is **GPU-NOT-NEEDED** (host-only quality-neutral guard invariants); no node2 window is
requested by this card.

## 1. Frozen source identity (one row per changed file; checked non-tautologically)

| File | sha256 |
|---|---|
| `tests/prefill/exl3_mixed_family_guard_test.cpp` | `50cf5c3299f4e47172d4b2b9e5520612c233296c15b2ebf9c268957b82a8cac5` |
| `CMakeLists.txt` | `81873d11fe67b46a1ac380aaa60fe32b2a33fef8e4b8ca2e6f4b51bb0fa53857` |

Baseline commit `69e8d408e`; upstream seams consumed unchanged (no product code / switch changes in this card):
`include/strata/prefill/exl3_{dense_loader_host,dense_wiring,dense_dispatch,dense_callsite,prefill_wiring,integration,layout,prompt}.hpp`,
`src/prefill/exl3_{dense_loader_host,dense_wiring,dense_dispatch,dense_callsite,prefill_wiring,integration,prompt}.cpp`,
`src/core/exl3_{loader,pack}.cpp`.

## 2. Frozen deterministic mixed-family synthetic fixture (`exl3_mixed_family_guard_test`)

- No real weights, no downloads, no GPU.  Deterministic 5-layer synthetic LFM3 canonical `UHX3PACK v1` built in
  memory/temp dir with RNG seed `0x1d5422d00dfeed42`:
  - layer 0: dense-EXL3 only (7 roles: attn q/k/v/o + MLP w1/w3/w2, 128x128, K=4 mul1);
  - layer 1: expert-EXL3 only, 2 experts mixed-rate (expert 1 differs in k2 types/blob sizes/strides → non-uniform v8);
  - layer 2: **dense + expert** on the same layer (complete dense 7-role set + 2 uniform v8 experts, K=2 mul1);
  - layer 3: non-EXL3 raw dense only (default-off fallback);
  - layer 4: absent (default-off).
- Geometry: `H=q=kv=F=128`, config `model_type=lfm3`, `num_hidden_layers=5`, embedded config/tokenizer aux.

## 3. Frozen invariant / numeric gates (NEVER relaxed; fix lands in code)

- **Active dense parity** vs independent reference decoder + GEMM (per matrix): dequant **max_rel <= 1e-3**,
  GEMM/output **max_rel <= 2e-2**; dequant-once `dequant_calls == 1` and `gemm_calls == 1` per dispatch; repeat
  dispatch **bit-identical** (`w16` + `y`); scheduled vs resolver path **bitwise exact**.
- **Active expert parity**: `dequant_calls == 1`, `gemm_calls == 2`, `swiglu_calls == 1`; repeat dispatch and
  scheduled-vs-resolver outputs **bit-identical**; `blob_bytes` equals the authoritative v8 record.
- **Non-EXL3 fallback bit-identical**: `memcmp`-equal output vs baseline for non-EXL3 layer 3 and null host, zero
  EXL3 resolve/dequant/GEMM hook calls, `handled=false`.
- **Mixed-family placement**: dense host binds layers {0,2}; expert host binds layers {1,2}; shared layer 2 keeps
  both families active independently; V8 placement plan emits per-expert blob_bytes + guard-aligned non-overlapping
  VRAM slots, and refuses unknown layer / out-of-range expert / duplicate layer.
- **Peer/uniform profile fail-closed**: non-uniform/mixed v8 refused by peer mode and uniform cache open (sized cache
  allowed); uniform-only layer allowed; per-layer uniform size mismatch refused by uniform cache open; non-uniform
  active engine staging/cache refused; uniform staging requires exact blob bytes.
- **Scheduled/staged blob bounds fail-closed**: dense host/device staged blob exact bytes only (short/long/null
  refused); scheduled lookup returns exact bounds or null/0; short or zero-byte scheduled dispatch refused for dense
  and expert paths.
- **Negctls**: 22 named runtime negctls refused; 10 planted compile macros each exit **rc=1**:
  `STRATA_NEGCTL_EXL3_PEER_ALLOW_V8`, `..._PREFILL_ALLOW_MIXED_PEER`, `..._PREFILL_ALLOW_UNIFORM_CACHE`,
  `..._LAYOUT_IGNORE_UNIFORM`, `..._DENSE_FULLPATH_SKIP_SHORT_BLOB`, `..._DENSE_FULLPATH_ALLOW_MIXED`,
  `..._DENSE_FULLPATH_SKIP_RANGE`, `..._DENSE_WIRING_SKIP_HOST_HOOKS`, `..._DENSE_WIRING_ALLOW_MIXED`,
  `..._PLACEMENT_SLOT_OVERLAP`.
- **Switches:** `python3 tools/check_switches.py .` PASS **852 registered == 852 reads, ceiling 852, zero new env
  switches**.  **Docs:** `python3 tools/check_doc_citations.py "$PWD"` PASS.

## 4. Frozen host-only pass commands (node3; no GPU/BUILD slot required)

```bash
g++ -std=c++20 -O2 -Wall -Wextra -Werror -Wno-unknown-pragmas -Iinclude -Itests/prefill \
  tests/prefill/exl3_mixed_family_guard_test.cpp \
  src/prefill/exl3_dense_loader_host.cpp src/prefill/exl3_dense_callsite.cpp \
  src/prefill/exl3_dense_wiring.cpp src/prefill/exl3_dense_dispatch.cpp \
  src/prefill/exl3_prefill_wiring.cpp src/prefill/exl3_integration.cpp src/prefill/exl3_prompt.cpp \
  src/core/exl3_loader.cpp src/core/exl3_pack.cpp \
  -o <scratch>/bin/exl3_mixed_family_guard_test
<scratch>/bin/exl3_mixed_family_guard_test    # expected rc=0, checks>0, failed=0, runtime_negctls>=16
python3 tools/check_switches.py .
python3 tools/check_doc_citations.py "$PWD"
```

Each planted macro builds the same command with `-D<macro>` and MUST exit **rc=1**.

## 5. Tiny/device gate policy (if later requested)

This card is host-only and does **not** claim a device/kernel gate; no node2 GPU work is admitted by this PREREG.
If a later review requests a tiny/device gate for the mixed-family fixture, it requires a frozen PREREG amendment
(timestamp + commit + script sha) before any node2 admission, must use the same deterministic synthetic fixture
(NO real weights/downloads), and must preserve the existing device tiny-gate thresholds: device-vs-host dequant
**max_rel <= 5e-3**, repeat **bitwise**, dequant-once `dequant_calls == 1` per matrix per chunk, all named/planted
negctls rc1, PSI `avg10 <= 5.0`, `MemAvailable >= 2.0 GiB`, and explicit `isolation_verified`/stopped-services
reporting.  No thresholds may be relaxed.
