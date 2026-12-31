# PREREG — exact `moe_combine` + `gr_write_norm_rs` fusion (card `754b96`)

Frozen **before** any node2 window data exists. Any change after data exists is a new PREREG and the old run is
labeled exploratory. This prep task has run **no** node2 job and **no** device build/bench; only host-only node3
compilation/tests (receipts below).

## 1. Scope and arms (refuse on mismatch)

- Card/branch: `754b96-qwen4-combine-norm`, worktree
  `~/work/wt/unbiased-halo/754b96-qwen4-combine-norm`, branch `feat/754b96-qwen4-combine-norm` off `main
  be0554199`; receipt records `git rev-parse HEAD`.
- Opt-in is **compile-time** (`-DSTRATA_COMBINE_NORM_FUSE=ON` / `STRATA_COMBINE_NORM_FUSE=1`), default OFF. No new
  runtime env switch was added because `include/strata/core/switches.h` is a closed-world ratchet
  (`tools/switches_ceiling.txt` ceiling 852, may only go down); the default build keeps the two-kernel path and adds
  no device kernel.
- Arms:
  - `base`: same tree built without `STRATA_COMBINE_NORM_FUSE` (default two-kernel `moe_combine` + `gr_write_norm_rs`).
  - `fused`: same tree built with `-DSTRATA_COMBINE_NORM_FUSE=ON` (one `moe_combine_norm_rs` kernel when the
    eligibility guards hold; otherwise falls back to the default path).
- Frozen model/prompts: Qwen4-35B-A3B `UD-Q4_K_XL` trunk40 + `UD-IQ3_XXS` expert profile, same paths/env as the
  `81f05f` profile (`ENV_BASE` in `bench/combine_norm_fuse_gate.py`); frozen v060 prompts (3 chat + 6000-word long,
  `seed=7`), temp 0, max_new 256, one warmup/launch, isolated port 18092, `STRATA_RESIDENT_HEADROOM_GIB=0.5`.
  No full-prod DSV sweep.

## 2. Profile review and traffic split (RO, no node2 run)

Source: `~/scratch/unbiased-halo/idle-stage/81f05f-qwen4-prefill-profile/sample-r0-base.log` and
`~/scratch/unbiased-halo/81f05f-prefill-parity/REPORT.md`.

Long prompt 6351 tokens, `q4_base`, GPU timeline 3774 ms; the `combine` phase is **399 ms (10.6%)** in the sample
log (406 ms / 10.8% in the 81f05f summary). `PfTimer` marks `kPfCombine` immediately before `moe_combine` and the next
mark is `kPfHc` at the next half, so the phase is **`moe_combine` + the following `gr_write_norm_rs`** (plus any
host gap between them). Qwen4 `q4_lite` geometry: `N=2048`, `HC=4`, `D=8192`, `K=8`, 40 trunk layers, `T=6351`.

Per layer (FP32 unless noted; MiB = 2^20):

| kernel | traffic | bytes/layer | MiB/layer |
|---|---|---:|---:|
| `moe_combine` | `Dm` read `T*K*N*4` | 416,219,136 | 396.9 |
| | `shared` read `T*N*4` | 52,027,392 | 49.6 |
| | `bo` write `T*N*4` | 52,027,392 | 49.6 |
| | slot/w/sg (`T*K*4 + T*K*4 + T*4`) | 431,868 | 0.4 |
| | **combine total** | **520,705,788** | **496.6** |
| `gr_write_norm_rs` | `bo` read `T*HC*N*4` (4x redundant: one block per `(t,c)` row reads the full row) | 208,109,568 | 198.5 |
| | `R` read `T*D*4` | 208,109,568 | 198.5 |
| | `R` write `T*D*4` | 208,109,568 | 198.5 |
| | `xn16` write `T*D*2` | 104,054,784 | 99.2 |
| | `xn16_lo` write if `STRATA_PREFILL_BF16X2=1` | 104,054,784 | 99.2 |
| | `inj`/`w_norm`/`rs` (`T*HC*4 + HC*N*4 + T*HC*4`) | 236,000 | 0.2 |
| | **norm total (no lo / with lo)** | **728,619,488 / 832,674,272** | **694.9 / 794.1** |
| **both** | **per layer (no lo / with lo)** | **1,249,325,276 / 1,353,380,060** | **1,191.4 / 1,290.7** |
| **both x 40 layers** | **total (no lo / with lo)** | **49.97 / 54.14 GB** | **46.54 / 50.42 GiB** |

At 399 ms the phase moves ~125.2 GB/s (no lo) to ~135.7 GB/s (with lo), about half of the 256 GB/s theoretical UMA
peak; the expert `Dm` gather is random-row and the phase is two kernels with a `bo` intermediate. It is
bandwidth-bound, not compute-bound (~4.2 GFLOP of expert FMAs over 40 layers, trivial at 399 ms).

**Fusion traffic** (one block per token, `bo` computed once and reused by all `HC` streams):

| traffic | bytes/layer | MiB/layer |
|---|---:|---:|
| `Dm` read | 416,219,136 | 396.9 |
| `shared` read | 52,027,392 | 49.6 |
| `R` read | 208,109,568 | 198.5 |
| `R` write | 208,109,568 | 198.5 |
| `xn16` write | 104,054,784 | 99.2 |
| `xn16_lo` write (if enabled) | 104,054,784 | 99.2 |
| misc (`slot/w/sg` + `inj`/`w_norm`/`rs`) | 667,868 | 0.6 |
| **fused total (no lo / with lo)** | **989,188,316 / 1,093,243,100** | **943.4 / 1,042.6** |

Savings: **260,136,960 B/layer = 248.1 MiB/layer** (20.8% no lo; 19.2% with lo), **10.41 GB over 40 layers**; at
the observed effective bandwidth that is ~76.5–83.2 ms of the 399 ms phase (~2.0–2.2% of the 3774 ms GPU timeline),
plus one fewer kernel launch and no `bo` intermediate write/read. The dominant term is the 4x redundant `bo` read
(208.1 MB/layer) plus its write (52.0 MB/layer), all eliminated by computing `bo` once per token in registers.

## 3. Exactness argument (bit-preserving by construction)

- `moe_combine`: per element `s = 0; for j = 0..KU-1: x = row_sd ? Dm[r*N+d] * row_sd[r] : Dm[r*N+d];
  s = fmaf(w[t*KU+j], x, s); bo = s + shared[t*N+d] * sigm(sg[t])`. The fused kernel uses the same `j` order,
  `row_sd` multiply-before-fmaf, `fmaf`, and `shared * sigm(sg[t])` expression as `moe_combine_kernel` /
  `moe_combine4_kernel`.
- `gr_write_norm_rs`: one block per `(t,c)` row, 256 threads, `d = tid + 256*k`; `sc = 2*sigm(inj[t*HC+c]/HC)`;
  `x = fmaf(bo[t*N+d], sc, R[t*D+c*N+d]); R = x; ss += x*x`; `block_sum` (warp xor butterfly + 8-warp combine);
  `rs = rsqrtf(block_sum/N + eps)`; `x = v[k] * rs * wn[c*N+d]`; `h = act16(x)`;
  `xn16[xo+d] = f16img ? bf_to_hf_conv(h) : h`; `xn16_lo = bf_lo(x,h)`.
  The fused kernel uses one block per token, **the same 256-thread `tid -> d` mapping** (`tid + 256*k`), computes
  `bo` once per `d`, updates all `HC` streams with the same `fmaf`, accumulates each `ss[c]` in the same per-thread
  `k` order, reduces each `ss[c]` with the same `block_sum` tree, and writes `rs`, `R`, `xn16`, `xn16_lo` with the
  same expressions. Per-stream arithmetic is therefore identical to the two-kernel path.
- Eligibility guards (`include/strata/prefill/combine_norm_fuse.hpp`) only allow the fusion where the existing write
  path would call `gr_write_norm_rs` on the same `bo`: MoE half, no peer combine, no cvec write, no loop
  materialization, no steered layer, next half exists, no PLE block at layer 1, no `STRATA_DBG_NAN` read of `bo`, no
  `STRATA_GR_UNFUSED`, and the next norm weight resolved. Everything else falls back to the default path unchanged.
- `bo` is not written in the fused path; its only readers were the debug block (excluded by the guard) and the
  write block (replaced). `m.bo` aliases `m.emb`, which is dead after `gr_broadcast`.

## 4. Host gates actually run (node3, no GPU/ROCm)

All from the worktree, binaries under `~/scratch/unbiased-halo/754b96-qwen4-combine-norm/bin/`:

```sh
g++ -std=c++20 -O2 -Wall -Wextra -Werror -ffp-contract=off -Iinclude \
  tests/prefill/combine_norm_fuse_test.cpp -o .../combine_norm_fuse_test
.../combine_norm_fuse_test src/prefill/kernels.cu src/prefill/prefill.cpp \
  include/strata/prefill/kernels.hpp include/strata/prefill/combine_norm_fuse.hpp
# rc=0  combine_norm_fuse_test: 53 checks, 0 failed
# clang++ same flags: rc=0  53 checks, 0 failed

# negctls (each compiled separately; MUST exit non-zero):
... -DSTRATA_NEGCTL_COMBINE_NORM_ELIGIBILITY ...  # rc=1 (eligibility truth table/guards fail)
... -DSTRATA_NEGCTL_COMBINE_NORM_SUM_ORDER ...    # rc=1 (bo/R/rs/xn16 bitwise fail)
... -DSTRATA_NEGCTL_COMBINE_NORM_NORM_ORDER ...   # rc=1 (rs/xn16/xn16_lo bitwise fail)

python3 tools/check_switches.py .          # rc=0 PASS: 852 registered == 852 literal reads, ceiling 852
python3 tools/check_doc_citations.py .     # rc=0 PASS: 42 symbol anchors resolve
python3 -m py_compile bench/combine_norm_fuse_gate.py   # rc=0
python3 bench/combine_norm_fuse_gate.py --mode parity --base-engine /tmp/base --fused-engine /tmp/fused \
  --outdir /tmp/dry754 --dry-run                        # rc=0, plan only, no node2 contact
# preflight payload selftest: accepts [] / {"running": []}, rejects {"running": [1]}, {"running": true},
# {"foo": 1}, null, invalid JSON (fail-closed)
git diff --check                           # rc=0
```

Host test covers: 2^11 eligibility truth table + named fallback guards; bitwise host model of the two-kernel path
vs the fused path for q4_lite (`N=2048, HC=4, KU=8`) and flash_next (`N=2560, HC=4, KU=10`) across `T=1..3`,
`ldx=D` and `ldx=D+64`, `f16img` on/off, `xn16_lo` on/off, `row_sd` on/off; source wiring for the compile-time
guard, exact arithmetic expressions, `row_sd` tail condition, and the retained default two-kernel path.

**Host model stand-ins (not GPU exactness):** the host model uses `std::exp` (`sigm_host`), `1/sqrt`
(`rsqrt_host`), a non-identity stand-in for the FP16 image conversion (`f16img_host`), and host `std::fmaf`; it
proves the two paths' *order and expression equivalence* in that model, not GPU bit-exactness. **Device G2 parity
(output SHA + `STRATA_PREFILL_DUMP_R` memcmp on the real GPU) is the real exactness gate.**

File sha256 (frozen):
- `include/strata/prefill/combine_norm_fuse.hpp` `d7bd68e52a3b3373fa001da9b9b7189c669e7f2f8566265502b6919ecee8d3e6`
- `tests/prefill/combine_norm_fuse_test.cpp` `59738caf4b7d9cce1bed4500930640deea671e65440c4b609cd17cd7e7c95253`
- `bench/combine_norm_fuse_gate.py` `23ea3d5638df25e07fccc9141b89e620fcf532577d947d0304c453b8913ce273`
- `src/prefill/kernels.cu` `474132fe58f3b7537316fb30d125af96bdfdb8baabf75664a44ab82f2cd352e1`
- `src/prefill/prefill.cpp` `2f9033d7ce957db4e512f1ab0b342a21de5af225b40580c889e374b21d1ebc9b`
- `include/strata/prefill/kernels.hpp` `8a6b8b15772300450b55c1412bb21d1225f0d9e9d540915408783c11a954a3a3`
- `CMakeLists.txt` `4376b740f08aa65ee74c62a00322f73e77ab4fe3d64fd460d9b4038706a59f21`

## 5. Node2 window PREREG (ready, NOT RUN)

All node2 commands go through `node2-run.py` and, for device phases, `gpu_gate.py --gate 754b96 --phase <phase>
--out ~/scratch/house/node2-gpu-gates`. Node2 must be primed/unloaded (`:8086/running` empty) with a fresh operator
GO; no live config/binary mutation; no model/weight downloads; no full-prod DSV. Sync the branch (including
`third_party/llama.cpp`) to `<src>` on node2 and record `git rev-parse HEAD`.

**Phase 1 — build (bounded, CPU-heavy):**

```sh
# base (default two-kernel path)
python3 ~/house/jigs/node2-run.py --mode build --max-jobs 4 --timeout 3600 \
  --cwd <src> -- make q4-hip HIP_Q4_DIR=<build> JOBS=4
cp <build>/bin/strata-q4 <build>/bin/strata-q4-base
sha256sum <build>/bin/strata-q4-base

# fused (incremental reconfigure of the same build dir; recompiles strata_prefill and relinks)
python3 ~/house/jigs/node2-run.py --mode build --max-jobs 4 --timeout 3600 \
  --cwd <src> -- make q4-hip HIP_Q4_DIR=<build> JOBS=4 CMAKE_EXTRA=-DSTRATA_COMBINE_NORM_FUSE=ON
cp <build>/bin/strata-q4 <build>/bin/strata-q4-fused
sha256sum <build>/bin/strata-q4-fused
```

**Phase 2 — spill audit (cheap, before any GPU run):**

```sh
python3 ~/house/jigs/node2-run.py --mode script --max-jobs 4 --timeout 300 -- \
  python3 ~/house/jigs/gpu_gate.py --gate 754b96 --phase spill-audit \
  --out ~/scratch/house/node2-gpu-gates -- \
  python3 <src>/tools/amd_audit/fatbin_triage.py <build>/bin/strata-q4-fused \
    --filter moe_combine_norm_rs --require-clean "moe_combine_norm_rs" \
    --json ~/scratch/unbiased-halo/754b96-qwen4-combine-norm/spill-audit.json
```

**Phase 3 — bitwise parity (cheap-first, before ABBA):**

```sh
python3 ~/house/jigs/node2-run.py --mode bench --max-jobs 4 --timeout 3600 \
  --require-unloaded --min-avail-gib 80 -- \
  python3 ~/house/jigs/gpu_gate.py --gate 754b96 --phase parity \
  --out ~/scratch/house/node2-gpu-gates -- \
  python3 <src>/bench/combine_norm_fuse_gate.py --mode parity \
    --base-engine <build>/bin/strata-q4-base --fused-engine <build>/bin/strata-q4-fused \
    --outdir ~/scratch/unbiased-halo/754b96-qwen4-combine-norm/parity-<utc>
```

**Phase 4 — 4-round ABBA (only after Phase 3 passes):**

```sh
python3 ~/house/jigs/node2-run.py --mode bench --max-jobs 4 --timeout 7200 \
  --require-unloaded --min-avail-gib 80 -- \
  python3 ~/house/jigs/gpu_gate.py --gate 754b96 --phase abba \
  --out ~/scratch/house/node2-gpu-gates -- \
  python3 <src>/bench/combine_norm_fuse_gate.py --mode abba \
    --base-engine <build>/bin/strata-q4-base --fused-engine <build>/bin/strata-q4-fused \
    --outdir ~/scratch/unbiased-halo/754b96-qwen4-combine-norm/abba-<utc> --rounds 4 --max-new 256
```

Then `python3 ~/house/jigs/gpu_gate.py --report ~/scratch/house/node2-gpu-gates`.

## 6. Gates (frozen)

- **G0 build:** both builds rc=0; both binary sha256 recorded; default `base` binary has no
  `moe_combine_norm_rs` kernel (macro off).
- **G1 spill:** `fatbin_triage.py ... --require-clean "moe_combine_norm_rs"` rc=0: every matching kernel has 0
  VGPR/SGPR spill slots and no dynamic stack; record VGPR count. (Fail-closed: unparsed/missing kernel fails.)
- **G2 parity (hard, before ABBA):** `combine_norm_fuse_gate.py --mode parity` rc=0 with
  `output_sha_match=true` and `r_dump_bitwise_match=true` on the frozen long prompt, no guard abort. If any bit
  differs, classify as bit-changing, stop, and do not promote; a bit-changing arm would need the strict
  `docs/CHECKPOINT_GATE.md` KLD/top-1/determinism gate as a separate card.
- **G3 ABBA (only after G2 passes):** 4 rounds, rc=0, no guard abort; `output_sha_match` true for every prompt and
  round; paired long-prompt prefill tok/s median and mean **>= +1.0%** (expected ~+2.0–2.2% from the 20.8% phase
  traffic cut); long-prompt `combine` phase median **>= 10% lower** (expected ~20%); decode median **>= -3.0%** on
  every prompt and short-prompt prefill median **>= -2.0%**; same ring/cache/borrow counts. The harness enforces
  these thresholds and fails closed on missing pairs/timing (no silent `ok`). Promotion/default change is out of
  scope for this card.
- **Abort safety:** `node2-run.py` require-unloaded + `gpu_gate.py` sampling + harness `MemoryGuard` (abort own
  process group on `/proc/pressure/memory` avg10 > 5 or MemAvailable < 12 GiB). No `:8086` or live config/binary
  mutation.

## 7. Blockers / not done

- Node3 has no ROCm/HIP compiler, so `src/prefill/kernels.cu` and `src/prefill/prefill.cpp` were not device-compiled
  here; the HIP build, spill audit, bitwise parity, and ABBA are PREREG-ready but **NOT RUN** (no node2 GPU work in
  this prep task).
- The compile-time opt-in (rather than a runtime env switch) is deliberate: the closed-world `switches.h` ceiling is
  a ratchet at 852 and may not be raised for a new knob.

## 8. Node2 result (2026-12-30 EST) — FAIL G3, closed negative

Node2 device gate (`gate=754b96`, wrapped by `node2-run.py` + `gpu_gate.py`; report `REPORT.md` archived at
`~/archive/dead/20261231-done-cards/754b96-qwen4-combine-norm/results/REPORT.md`):

- **G0 build PASS:** base `sha256 87ee26dc...`, fused `db39cc58...`; fused binary contains `moe_combine_norm_rs`.
- **G1 spill PASS:** `moe_combine_norm_rs` VGPR76 SGPR46, 0/0 spills, LDS128.
- **G2 bitwise parity PASS:** `output_sha_match` and R dump 3,277,600 B identical.
- **G3 ABBA FAIL (no promotion):** 4-round ABBA long-prompt prefill mean **-2.12%** / median **-1.51%** vs required
  **>= +1.0%**; `combine` phase median base **409.0 ms** vs fused **481.5 ms** = **+17.7% slower** vs required
  **>= 10% lower**; decode and short-prompt prefill passed; output SHA matched every prompt/round; GPU timeline
  3772 ms (base) vs 3837 ms (fused). Likely one-block/token serialization of the 4 HC streams / occupancy loss.
- **Disposition:** closed-negative; branch `feat/754b96-qwen4-combine-norm` unmerged and archived (no kernel merge,
  no live/default change). Exact-span rework NOT approved (max ~2.0-2.2% prefill upside, fused arm already slower).
  The separately batched `99c337` tiny GPU unit gate PASSED in the same W4 window.
