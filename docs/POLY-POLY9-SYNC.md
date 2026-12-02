# Syncing `strata-poly` with upstream `poly.9`, and what was deliberately left behind

What `UnbiasedHalo` took from upstream's poly engine between our import and `v0.2.20-poly.9`, what it refused, and
the measurement harness that decides whether `strata-poly` on HIP is the engine to keep on a Strix Halo.

## The two ends of the range

| | |
| --- | --- |
| our import | `VecSzn/PolyStrata` (now `simplexai-labs/PolyStrata`) tag `v0.1.45-poly.1`, commit `d0cd84dc6bd009d1d9e2191e4e28cc76b80f1ee3`, 2026-10-17 — the row in [UPSTREAM.md](UPSTREAM.md), imported unmodified as `0197ae86` |
| upstream head mined here | tag `v0.2.20-poly.9`, commit `b9eced7b`, 2026-12-01 — "setup: add family-split AMD HIP prebuilt strata-poly support and release packager" |

`v0.2.20-poly.9` is the first tag that carries the AMD HIP work as a thing of its own (family-split prebuilts,
`terminal/tools/make_poly_hip_release.py`, the Windows HIP macro fix). There is no `release/poly9-rc` branch among
upstream's 298 refs: `poly9-rc` is this tag, and `b9eced7b` is its head. Between the two ends sit **6304 commits**,
1393 of which mention HIP, ROCm, AMD or RDNA.

## Why this is a mine and not a merge

`src/poly` went from 35 files to 113. Diffed three ways over those 35 carried files — our tree against the two
upstream ends — the counts are:

| | lines |
| --- | --- |
| ours added since the import | 269 |
| upstream added since the import | 17920 |
| conflict hunks a merge would raise | 17 (9 in `engine.cpp`, 3 in `main.cpp`, 2 each in `engine.hpp`/`mmq.cu`, 1 in `cpu_experts.cpp`) |
| of those 17893 added lines, ones carrying a HIP/AMD/ROCm marker | **31** |

The 31 are 13 in `kernels.cu`, 7 in `engine.cpp`, 4 in `qwen35.cpp`, 3 in `kernels_dsv4.cu`, 2 each in
`engine.hpp` and `main.cpp`, 1 in `qwen35.hpp`. Everything else in that 17920 is engine growth this fork does not
compile: the Inkling 2 CUDA path (`inkling2.cu` alone is most of it), vision (`image/` grew by 5903 lines including
`wan_vae.cu`), and the model families removed at `v0.2.0` under the divergence notice in
[UPSTREAM.md](UPSTREAM.md). Carrying the merge would mean 17 hand-resolved conflicts in the two files we most
diverge in, in exchange for 31 lines — and a CUDA backend to keep compiling that this tree deleted on purpose.

So: **the AMD payoff in `poly.9` is in new, self-contained files, not in the merge churn.** Four pieces were
mined; each is listed with the upstream commit it came from and the check that pins it.

## What was taken

**1. The STPK v1 sparse logit container** — `src/poly/sparse_logits.hpp` and `src/poly/sparse_logits_test.cpp`,
verbatim from `b9eced7b`, unmodified. The `SparseHeader`/`SparseRecord`/`SparseWriter`/`SparseReader` types, the
64-byte header, the `24 + 8 * top_k` record, the double-precision logsumexp and tail mass. It has zero engine
dependencies — it compiles standalone (`c++ -std=c++20 -I src src/poly/sparse_logits_test.cpp`), which is the whole
reason a cross-engine measurement format could be lifted out of upstream at all. Registered as
`poly_sparse_logits_test`; **300 checks pass** on a Linux/x86 host and on the `gfx1151` build.

**2. The Windows HIP legacy-macro fix** — upstream `7f19930d4e349ca2a1c86ea34985940177295327` (2026-12-01)
undefines `far`, `near`, `OUT` and `IN` after the Windows headers, in four files. `<minwindef.h>` defines all four
as *empty* macros, and our sources use exactly those identifiers: `const bool far` at `src/poly/main.cpp:1245`,
`int64_t far` at `src/poly/conversations_test.cpp:66` (and four more in that file), `const bool near` at
`src/ik2/ik2_kernels.cu:1421` and `:5509`. Two differences from upstream, both intentional:

* one header, `include/strata/hip_compat/win_legacy_macros.h`, included by **every** shim header that reaches a HIP
  system header — seven of them (`cuda_runtime.h`, `cuda.h`, `cuda_bf16.h`, `cuda_fp16.h`, `cuda_profiler_api.h`,
  `cublas_v2.h`, `math_constants.h`), not upstream's four files — because our compat layer is wider than
  upstream's;
* each `#undef` sits behind its own `#ifdef` and the file is **not** wrapped in `#if defined(_WIN32)`. On Linux that
  is a no-op, and that is the point: it makes the fix testable on the only kind of host this repository has. A
  guard we cannot run here is a guard that rots.

`tools/check_win_shim_guard.py` enforces the rule structurally over the whole directory (a shim header that
includes a HIP header without the shim *after* it is named and fails the build) and compiles
`tests/hip/windows_legacy_macros_fixture.cpp` twice — once with its shim include, once with that line removed — so
a shim that had quietly stopped doing anything fails too.

**3. The KLD measurement side** — `tools/kld_bench.py`. Upstream's `terminal/tools/kld_bench.py` (708 lines) is the
origin of the math, and the math came over unchanged: `sparse_kld_pos()` line for line (float64 throughout,
`eps = 1e-15`, `q_miss = max(eps, min(q_min, r_q / rem_vocab))` for the coarse tail bucket, the identical-id fast
path, `max(0.0, dkl)`), `BucketAcc`'s accounting, and the `50.0` NLL floor for a non-finite target logprob. Keeping
that byte-faithful is what lets a number measured here be compared against a number measured upstream. What is
different is the *producer*: upstream dumps full logits through `Engine::eval_all_logits()`, which exists only
upstream — our engine has no `all_logits` option. Our arms are `strata-poly --top-probs 32` (`src/poly/main.cpp:927`)
for the HIP side, the same teacher-forced walk through `llama-server`'s `/completion` for the Vulkan side, and
`Verifier::window_logprobs()` / `--dump-logits` (`src/core/verify.cpp:3224`) for full-vocabulary work. Both arms
write STPK, so they are scored by one implementation.

**4. The GPU family table** — `tools/hip/poly_hip_family.py` carries `POLY_HIP_FAMILIES` out of the prebuilt
packager work: `gfx1151` rides with the `rdna3` family (`gfx1100`, `gfx1101`, `gfx1102`, `gfx1151`) rather than with
`igpu` (`gfx1103`, `gfx1150`). It is not decoration: the A/B harness stamps the host's family into a run's
provenance and *refuses to compare* two hosts of different families, and `tools/hip/test_poly_hip_family.py` checks
the table against the architecture list `tools/hip/build_windows.bat` packages and against every
`tools/hip/gfx*-hipblaslt-*.txt` tuning table in this tree. A benchmark stamped with a family name that does not
describe the build is worse than one with no stamp. Note that "same ISA generation" is not "same memory system": the
APU's GTT pages *are* host RAM, which is what `bench/ab/uma_room.py` exists for.

## What was left behind, and on what grounds

| upstream | left because |
| --- | --- |
| `terminal/setup.py`, `make_poly_hip_release.py`, the prebuilt-asset packager, `_safe_extract_poly_archive()` | this fork has no installer and no archive download path (removal rule 1: nothing here may reach the network during setup); the *family table* out of that work was kept — see above |
| `engine/src/inkling2.*`, `fattn_mma.cuh`, the CUDA `mmq` variants | CUDA subtree, removed at `v0.2.0` |
| `engine/src/image/` (`wan_vae.cu` and 30 other files) | vision, out of scope for the AMD text engines here |
| the `engine/` + `terminal/` layout move (`4058aa782`, 2026-11-17) | a rename of every path we carry, for no AMD gain; taking it would make every future diff here unreviewable |
| `logits_dump.cpp` | depends on `Engine::eval_all_logits()`, which we do not have |

## The A/B: what "quality" can mean across two engines

`bench/ab/` is the harness; [`bench/ab/README.md`](../bench/ab/README.md) has the operating rules. The reasoning in
one paragraph: sampled text cannot be compared between engines — one rounding difference moves the argmax and every
token after it, and a temperature draw measures the RNG as much as it measures the quantisation. So both arms are
walked **teacher-forced over the same token ids** (`strata-poly --tokens` and `llama-server /completion` with
`n_probs`), which makes position *i* the same token in both traces, and position *i* is scored as "this
distribution had to pick `answer[i]`". Scored output is KL divergence, Top-1 agreement and PPL against the same
target ids. One `ids` file is used for every arm and every model, salted into each `prompt` so the result cannot be
recited. The arms are the HIP `strata-poly` and a `llama.cpp` Vulkan `llama-server` on the *same* GGUF file, and
every arm is scored against `reference_arm` rather than at itself.

## Evidence

Measured on the host used for this change (Linux x86-64, clang, plus the `gfx1151` HIP build — no model involved,
no GPU work requested):

| check | result |
| --- | --- |
| `poly_sparse_logits_test` (upstream's own, verbatim) | `sparse_logits_test: 300 checks passed`, from the HIP build tree |
| `strata-poly` rebuilt for `gfx1151` with the seven edited shim headers | builds clean (0 errors), links `libamdhip64`/`libhipblas`/`librocblas`, `--help` exits 0 |
| `ctest -R '^(hip_windows_macro_shim_guard\|hip_windows_legacy_macros_test\|stpk_byte_parity_guard\|kld_bench_test\|ab_run_test\|poly_hip_family_test\|uma_room_guard_fits\|uma_room_guard_refuses)$'` | 8/8 passed in the HIP build tree |
| `tools/check_stpk_parity.py` | PASS — the C++ writer and `tools/kld_bench.py` emit **the same 232 bytes**; each reads the other's file |
| `tools/check_win_shim_guard.py` | PASS — every shim header that reaches a HIP header includes the shim after it; the fixture compiles with the shim and fails without it, errors naming `far`/`near`/`IN`/`OUT` |
| `bench/ab/check_uma_room.py` | PASS in both directions (a small model fits; a model that fits `MemAvailable` but not the GTT aperture is refused) |
| `python -m unittest tools.test_kld_bench` | pass, including the cross-language arm that compiles `sparse_logits.hpp`'s `SparseReader` against a trace written by Python |
| `python -m unittest bench.ab.test_ab_run` | pass — parsers, config refusal, the GTT clamp, the watchdog's blame rule, that `stop_all()` kills its own children while an unrelated `sleep` it did not start survives, and an end-to-end run of the pipeline itself: two stub arms that print the `top id:p` shape, substituted commands, spawned children, two STPK traces, one scored against the other (`count=5`, `mean_kld` > 0), provenance and `ROOM-OVERRIDE` written, and a second family refused into the same output directory at exit 2 |
| `python -m unittest tools.test_hip_windows_legacy_macros tools.hip.test_poly_hip_family` | pass |

Negative controls, each a one-line mutation in the **mirrored copy** of the file under test, run through
`falsifiable-verification`'s `scripts/run_jig.py` so a mutant can never be confused with the real tree:

| guard | mutation | outcome |
| --- | --- | --- |
| STPK parity | `pos` written 64-bit instead of 32 in the Python container | exit 1 — "byte streams differ … they first differ at offset 68 of 232 vs 244" |
| STPK parity | header `flags`/`record_bytes` swapped in the Python header | exit 1 — "… first differ at offset 24 of 232 vs 232" |
| win shim | `#include "win_legacy_macros.h"` removed from `cuda_bf16.h` | exit 1 — names the file and the line where the HIP header is reached |
| win shim | one `#undef` neutered (shim present but inert) | exit 1, with the compiler's own `expected primary-expression before 'near'` |
| room | GTT clamp dropped from the room inequality | exit 1 — "guard reports room=8192 MiB; re-derived room=2048 MiB" |
| room | `fits` forced false | exit 1 — names both numbers again |

Jig receipts (`run_jig.py`'s own JSON, one per guard; the two mutants per guard both produced `neg_control_exit: 1`):

```
{"status":"PASS","verifier":"bench/ab/check_uma_room.py","verifier_sha256":"7b5e600e9b14555c9a3700e174e1feab269b0eea7e8ae45480a113deec2030dd","neg_control_exit":1,"target_exit":0}
{"status":"PASS","verifier":"tools/check_stpk_parity.py","verifier_sha256":"ef48fabe759dff761f3bdc31bd5c31cfb16c7b8faabcfab092983eb51104880e","neg_control_exit":1,"target_exit":0}
{"status":"PASS","verifier":"tools/check_win_shim_guard.py","verifier_sha256":"2482d28ad2f6838744dc46885971e4535be5fc0aa7cd58308f5f56a1d201b5fe","neg_control_exit":1,"target_exit":0}
```

The three verifiers live in this tree (`tools/check_stpk_parity.py`, `tools/check_win_shim_guard.py`,
`bench/ab/check_uma_room.py`) and are registered in `CMakeLists.txt`, so the receipts above are reproducible from
the commit rather than from somebody's review scratch.

Unconfirmed static analysis, marked as such:

* **the Windows macro fix fixes the Windows build.** Established by reading what `<minwindef.h>` defines and
  finding the matching identifiers in our sources; there is no Windows host and no Windows-targeting `hipcc` here,
  so the Linux fixture proves the *mechanism* (those macros destroy those declarations, the shim restores them) and
  not the real Windows build.
* **`gfx1151` belongs with `rdna3`.** Upstream's table says so and our hipBLASLt tables agree with it; what that
  classification does *not* cover is the APU's memory system, which is why the A/B harness guards memory separately
  instead of trusting the family stamp.
* **the A/B numbers themselves.** Not measured: on the host serving the production engine, `MemAvailable` was about
  a tenth of the 121 GiB while this landed, which is the room check refusing a second engine — working as intended.
  `--allow-tight-room` exists for the operator who is emptying a box on purpose and records itself in
  `ROOM-OVERRIDE`; it was not used here, because the box in question was the one serving traffic. Row added to
  [TEST_REQUESTS.md](TEST_REQUESTS.md).

One pre-existing failure was found while running the wider host subset and is **not** from this change:
`isa_guard_check` reports two AVX-512 CPU kernels (`iq_avx512.cpp.o`, `tq_avx512.cpp.o`) as wide-ISA code outside
the allow-list. It reports exactly the same two on the landed `v0.3.3` tree with the same tool (529 functions, 61
wide, 2 not allowed — the outputs differ only in the path it printed), so it is a toolchain-or-allow-list drift in
this configuration, filed here rather than papered over.
