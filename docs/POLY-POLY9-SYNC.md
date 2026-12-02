# Syncing `strata-poly` with upstream `poly.9`, and what was deliberately left behind

What `UnbiasedHalo` took from upstream's poly engine between our import and `v0.2.20-poly.9`, what it refused, and
the measurement harness that decides whether `strata-poly` on HIP is the engine to keep on a Strix Halo.

**Every number in the first two sections comes from the script in [Instruments](#instruments-the-exact-commands) at
the end of this file, and that script is the only thing they come from.** A figure here with no line in that script
is a figure nobody can re-measure, and the first version of this document had six of those. Where a figure depends on
how the question is asked — the marker pattern, the conflict style — the document shows the alternatives and what each
one yields, rather than quoting whichever number was to hand.

## The two ends of the range

| | |
| --- | --- |
| our import | `VecSzn/PolyStrata` (now `simplexai-labs/PolyStrata`) tag `v0.1.45-poly.1`, commit `d0cd84dc6bd009d1d9e2191e4e28cc76b80f1ee3`, 2026-10-17 — the row in [UPSTREAM.md](UPSTREAM.md), imported unmodified as `0197ae86` (its `src/poly/engine.cpp` blob is `1bdeae732b4987efb7d0e42a8932d7bd04d1b7fd` in both repositories, so the trees really are the same bytes) |
| upstream head mined here | tag `v0.2.20-poly.9`, commit `b9eced7bb2ab101b622b661fc7180bc91f754da5`, 2026-12-01 — "setup: add family-split AMD HIP prebuilt strata-poly support and release packager" |

`v0.2.20-poly.9` is the first tag that carries the AMD HIP work as a thing of its own (family-split prebuilts,
`terminal/tools/make_poly_hip_release.py`, the Windows HIP macro fix). There is no `release/poly9-rc` branch:
`poly9-rc` is this tag and `b9eced7b` is its head — `[5]` of the script reads the refs (`300` on 2026-12-02, the
count `git ls-remote` prints, which includes the `HEAD` line; that number moves with the calendar, so it is dated).
Between the two ends sit **7373 commits** (`git rev-list --count d0cd84dc..b9eced7b`; 6088 of them with
`--no-merges`), **1254** of which mention HIP, ROCm, AMD or RDNA in a subject or a body
(`git rev-list --count -i --grep=hip --grep=rocm --grep=amd --grep=rdna`).

## Why this is a mine and not a merge

`src/poly` went from 35 files to 113. The 35 files this fork carries are the ones present at all three ends —
the import, `poly.9` (under its post-move `engine/` prefix) and our tree at `37d1362` — and the script's `[1]` derives
that set rather than listing it, so the set itself is checkable. Over those 35 files:

| | lines | from |
| --- | --- | --- |
| upstream added since the import | **17978** | `[2a]` — both `git diff --numstat` and counting the `+` lines of `git diff -U0`, which agree |
| ours added since the import | **263** | `[2b]` |
| conflict hunks a merge would raise | **16** in 5 files: 8 `engine.cpp`, 3 `main.cpp`, 2 `engine.hpp`, 2 `mmq.cu`, 1 `cpu_experts.cpp` | `[4]` |
| added lines carrying an AMD marker | **126** | `[3]` |

The conflict count is an instrument choice, not a fact of nature, so both styles are printed: **16** with
`git merge-file`'s default conflict style and **17** with `--diff3`, the extra hunk being one `engine.cpp` region that
the `--diff3` style splits in two (measured: its default-style hunk at merged-line 4657 becomes two, at 4660 and
4674). The per-file split is the same either way.

The marker count depends on the pattern for the same kind of reason, so the pattern is written down
(`MARK` in the script) and the script prints **every token it matched**, which is how it was checked:

```
MARK='HIP|hip[a-zA-Z_(]|hip_|\bhip\b|ROCm|rocm|ROCR|AMD|amdgpu|amdhip|_amd|RDNA|rdna|gfx[0-9]|hsa_'
```

| pattern | added lines | why it is not the headline |
| --- | --- | --- |
| the one above | **126** | — |
| case-insensitive `hip\|rocm\|amd\|rdna\|gfx[0-9]` | 126 here, but only by luck: it differs from the headline set by two lines, one a `cudaStreamDestroy` hit on the letters `amD` in "StreamDestroy", one a `ROCR_VISIBLE_DEVICES` line it cannot see | a pattern whose count happens to agree is not a pattern that agrees |
| `\bhip\|…` word-boundary form, case-insensitive | 87 | `\bhip\b` cannot see `STRATA_USE_HIP`, which is 27 of the 126 lines: the boundary rule eats the commonest marker in the tree |
| `__HIP\|__HIPCC__\|ROCM\|ROCR\|gfx[0-9]\|hip[A-Z]\|HSA_` (spelled tokens only) | 17 | counts compiler-visible tokens, not the prose and the `STRATA_*` knobs that are the AMD work |

The 126 are 55 in `engine.cpp`, 42 in `kernels.cu`, 12 in `qwen35.cpp`, 5 in `engine.hpp`, 4 in `main.cpp`, 3 in
`kernels_dsv4.cu`, 2 each in `qwen35.hpp` and `mmq.cu`, 1 in `mmq.hpp` — 126, the same instrument's per-file numbers
adding to the headline because they are one pass over the same line list. The growth is elsewhere in kind, not just in
size: 789 of the 17978 added lines contain a CUDA-only construct (`<<<`, `__global__`, `__device__`, `cudaFoo`,
`cuBLAS`, `wmma`) against 126 with any AMD marker, and the CUDA work we could not take mostly sits at paths we do not
carry at all — `engine/src/poly/inkling2.cu`, `+6355` lines between the ends and absent from the import entirely, and
`engine/src/image`, `+5903` lines in 31 files, `wan_vae.cu` among them, also absent from the import.

So the arithmetic of the decision is: 17978 lines against 263 of ours and 16 hand-resolved conflicts in the two files
this fork diverges in most, of which 126 lines mention AMD at all and 789 mention CUDA constructs we deleted at
`v0.2.0` — and **the AMD payoff in `poly.9` is in new, self-contained files, not in that churn.** Four pieces were
mined; each is listed with the upstream commit it came from and the check that pins it.

## What was taken

**1. The STPK v1 sparse logit container** — `src/poly/sparse_logits.hpp` and `src/poly/sparse_logits_test.cpp`,
verbatim from `b9eced7b`, unmodified. The `SparseHeader`/`SparseRecord`/`SparseWriter`/`SparseReader` types, the
64-byte header, the `24 + 8 * top_k` record, the double-precision logsumexp and tail mass. It has zero engine
dependencies — it compiles standalone (`c++ -std=c++20 -I src src/poly/sparse_logits_test.cpp`, run from a
`git archive HEAD` of this branch: `sparse_logits_test: 300 checks passed`), which is the whole reason a
cross-engine measurement format could be lifted out of upstream at all. Registered as `poly_sparse_logits_test`; the
same 300 checks pass from the `gfx1151` build tree.

**2. The Windows HIP legacy-macro fix** — upstream `7f19930d4e349ca2a1c86ea34985940177295327` (2026-12-01, four
files) undefines `far`, `near`, `OUT` and `IN` after the Windows headers. `<minwindef.h>` defines all four as *empty*
macros, and our own sources use those identifiers: seven declarations of `far`/`near` — `src/poly/main.cpp:1245`,
`src/poly/conversations_test.cpp:66`, `src/ik2/ik2_kernels.cu:1421`, `:1973` and `:5509`, `src/ik2/ik2_rdna.inc:560`,
`src/kernels/sampler_parity.cpp:870` — and two uses of `OUT` as an identifier, a macro parameter at
`src/prefill/moe_fused_iq.cu:1458` and a template parameter at `src/kernels/cuda/verify_kernels.cu:394` (`116` of the
120 other textual `IN`/`OUT` hits in `src/` and `include/` are comments or licence prose; `[7]` prints all of it).
Two differences from upstream, both intentional:

* one header, `include/strata/hip_compat/win_legacy_macros.h`, included by **every `*.h` shim header that reaches a
  HIP system header** — seven of them (`cuda_runtime.h`, `cuda.h`, `cuda_bf16.h`, `cuda_fp16.h`,
  `cuda_profiler_api.h`, `cublas_v2.h`, `math_constants.h`, and the guard's glob is exactly that directory's `*.h`),
  not upstream's four files — because our compat layer is wider than upstream's. The one header that reaches a HIP
  header and is not in the glob is `intrinsics.hpp`, which is a `.hpp`; it is covered transitively, because
  `#include <hip/hip_version.h>` there is reached only through `cuda_runtime.h`, which includes the shim first (its
  line 4 says so, and it is the only file including it). Widening the guard's glob to `*.hpp`, or asserting that
  one-includer fact, is open work;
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
upstream — our engine has no `all_logits` option. Our arms are `strata-poly --top-probs N` (parsed at
`src/poly/main.cpp:1185`, printed by `print_top()` at `src/poly/main.cpp:928`), the same teacher-forced walk through
`llama-server`'s `/completion` for the Vulkan side, and `Verifier::window_logprobs()` (`src/core/verify.cpp:3224`) /
`--dump-logits` for full-vocabulary work. Both arms write STPK, so they are scored by one implementation.

**4. The GPU family table** — `tools/hip/poly_hip_family.py` carries `POLY_HIP_FAMILIES` out of the prebuilt
packager work (`terminal/setup.py:1434-1440` at `b9eced7b`): `gfx1151` rides with the `rdna3` family (`gfx1100`,
`gfx1101`, `gfx1102`, `gfx1151`) rather than with `igpu` (`gfx1103`, `gfx1150`). It is not decoration: the A/B
harness stamps the host's family into a run's provenance and *refuses to compare* two hosts of different families,
and `tools/hip/test_poly_hip_family.py` checks the table against the architecture list
`tools/hip/build_windows.bat` packages and against every `tools/hip/gfx*-hipblaslt-*.txt` tuning table in this tree.
A benchmark stamped with a family name that does not describe the build is worse than one with no stamp. Note that
"same ISA generation" is not "same memory system": the APU's GTT pages *are* host RAM, which is what
`bench/ab/uma_room.py` exists for.

## What was left behind, and on what grounds

| upstream | left because |
| --- | --- |
| `terminal/setup.py`, `make_poly_hip_release.py`, the prebuilt-asset packager, `_safe_extract_poly_archive()` | this fork has no installer and no archive download path (removal rule 1: nothing here may reach the network during setup); the *family table* out of that work was kept — see above |
| `engine/src/inkling2.*`, `fattn_mma.cuh`, the CUDA `mmq` variants | CUDA subtree, removed at `v0.2.0`. `inkling2.cu` alone is `+6355` lines between the ends and there is no `inkling` path at the import at all, so it is not inside the 17978 above — it is next to it |
| `engine/src/image/` (`wan_vae.cu` and 30 other files) | vision, out of scope for the AMD text engines here; `+5903` lines in those 31 files, none of them in the 17978 either |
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

Measured on the hosts used for this change (Linux x86-64 with clang, plus the `gfx1151` HIP build tree). No model
was loaded and no GPU work was requested: the numbers below come from compiling, from running the tests, and from
reading `/proc/meminfo` and `rocm-smi`.

| check | result |
| --- | --- |
| `poly_sparse_logits_test` (upstream's own, verbatim) | `sparse_logits_test: 300 checks passed`, from the HIP build tree, and the same 300 from `c++ -std=c++20 -I src src/poly/sparse_logits_test.cpp` on a `git archive` of the branch |
| `cmake --build` of the whole tree for `gfx1151` (`HIP=ON CUDA=OFF TESTS=ON FRONTEND=OFF`) with the seven edited shim headers | builds clean (0 errors) and links `libamdhip64`/`libhipblas`/`librocblas`/`libhipblaslt`. **`--help` exits 2, not 0**: it prints its 80-line usage to *stderr* and returns 2, because `--help` falls through the option parser's unknown-argument branch (`src/poly/main.cpp:1205-1208`) and the missing-model/no-mode path returns 2 too (`:1211-1213`). There is no zero-exit help path in this file, and `strata-poly` with no arguments exits 2 the same way |
| `ctest -R '^(poly_sparse_logits_test\|hip_windows_macro_shim_guard\|hip_windows_legacy_macros_test\|stpk_byte_parity_guard\|kld_bench_test\|ab_run_test\|poly_hip_family_test\|doc_citation_guard\|uma_room_guard_fits\|uma_room_guard_refuses)$'` in a tree configured with `-DSTRATA_BUILD_TESTS=ON` | **10/10 passed** in the `gfx1151` HIP build tree (3.1 s, re-run at the head of this branch). `STRATA_BUILD_TESTS=ON` is not optional for this row: the default configure registers no tests at all, and `ctest` over an empty suite exits 0 — a green run that ran nothing |
| `tools/check_doc_citations.py` | PASS — `22 citation expectations hold against their lines, from 51 citations in 8 files`. Every `path:line` this release's docs and A/B tools make is checked against the line it names, in both directions: an uncited row and an unrowed citation both fail. It caught its own introduction — registering it in `CMakeLists.txt` pushed the `isa_guard_check` registration from 2030 to 2037 and the doc's cite to it failed the first run |
| `tools/check_stpk_parity.py` | PASS — the C++ writer and `tools/kld_bench.py` emit **the same 232 bytes**; each reads the other's file |
| `tools/check_win_shim_guard.py` | PASS — every shim header that reaches a HIP header includes the shim after it; the fixture compiles with the shim and fails without it, errors naming `far`/`near`/`IN`/`OUT` |
| `bench/ab/check_uma_room.py` | PASS in both directions (a small model fits; a model that fits `MemAvailable` but not the GTT aperture is refused) |
| `bench/ab/uma_room.py --live` on the box serving the production engine | `REFUSES: needs 1793 MiB (model 1 + KV 0 + beside 1536 + reserve 256), room 265 MiB (GTT free 25006, MemAvailable 12676 minus a 12411 MiB floor)` — 2026-12-02, on a 121 GiB `gfx1151` host with the engine resident. The same command against raw `rocm-smi --showmeminfo gtt` (`GTT Total 123480309760 B`, `GTT Total Used 97259466752 B`) gives the 25006 MiB the guard printed, so the ` Used ` regex is reading the real output and not a stub's |
| `python -m unittest tools.test_kld_bench` | pass, including the cross-language arm that compiles `sparse_logits.hpp`'s `SparseReader` against a trace written by Python |
| `python -m unittest bench.ab.test_ab_run` | pass — parsers, config refusal, the GTT clamp, the watchdog's blame rule, that `stop_all()` kills its own children while an unrelated `sleep` it did not start survives, and an end-to-end run of the pipeline itself: two stub arms that print the `top id:p` shape, substituted commands, spawned children, two STPK traces, one scored against the other (`count=5`, `mean_kld` > 0), provenance and `ROOM-OVERRIDE` written, and a second family refused into the same output directory at exit 2 |
| `python -m unittest tools.test_hip_windows_legacy_macros tools.hip.test_poly_hip_family` | pass |

Negative controls, each a one-line mutation in a **mirrored copy** — of the guard's own file, of the prose,
or of the source a citation points at — run through `falsifiable-verification`'s `run_jig.py` so a mutant can
never be confused with the real tree:

| guard | mutation | outcome |
| --- | --- | --- |
| STPK parity | `pos` written 64-bit instead of 32 in the Python container | exit 1 — "byte streams differ … they first differ at offset 68 of 232 vs 244" |
| STPK parity | header `flags`/`record_bytes` swapped in the Python header | exit 1 — "… first differ at offset 24 of 232 vs 232" |
| win shim | `#include "win_legacy_macros.h"` removed from `cuda_bf16.h` | exit 1 — names the file and the line where the HIP header is reached |
| win shim | one `#undef` neutered (shim present but inert) | exit 1, with the compiler's own `expected primary-expression before 'near'` |
| room | GTT clamp dropped from the room inequality | exit 1 — "guard reports room=8192 MiB; re-derived room=2048 MiB" |
| room | `fits` forced false | exit 1 — names both numbers again |
| citations | the doc's `kBeside` cite moved back to line 317 of the engine — the defect this round fixed | exit 1 — "cites … line 317 with no expectation" |
| citations | one blank line added at the top of `src/poly/engine.cpp`, so the code moved under a correct cite | exit 1 — "the docs point at src/poly/engine.cpp:297 for 'kBeside'; that range reads 'for (int il = 0; …'" |
| citations | a new cite at line 4000 of the engine added to this file with no expectation row | exit 1 — names the citation and says to add the row or drop it |
| citations | the `kBeside` sentence reworded so the cite disappears, leaving its row behind | exit 1 — "EXPECT row … line 304 (kBeside) is cited by none of …" |
| citations | two lines added at the top of `src/poly/conversations_test.cpp`, the rebase-shift case in another file | exit 1 — names the stale line-66 cite and shows what is on the line now |

Jig receipts (`run_jig.py`'s own JSON, one per guard; the two mutants per guard both produced `neg_control_exit: 1`):

```
{"status":"PASS","verifier":"bench/ab/check_uma_room.py","verifier_sha256":"7b5e600e9b14555c9a3700e174e1feab269b0eea7e8ae45480a113deec2030dd","neg_control_exit":1,"target_exit":0}
{"status":"PASS","verifier":"tools/check_stpk_parity.py","verifier_sha256":"ef48fabe759dff761f3bdc31bd5c31cfb16c7b8faabcfab092983eb51104880e","neg_control_exit":1,"target_exit":0}
{"status":"PASS","verifier":"tools/check_win_shim_guard.py","verifier_sha256":"2482d28ad2f6838744dc46885971e4535be5fc0aa7cd58308f5f56a1d201b5fe","neg_control_exit":1,"target_exit":0}
{"status":"PASS","verifier":"tools/check_doc_citations.py","verifier_sha256":"2b90dd873f40afa9ecef80236b2c156c727d0dba80f1b9de81ad3dc584edb145","neg_control_exit":1,"target_exit":0}
```

(The last line is the shape all five citation mutants produced; `run_jig.py` printed one such receipt per mutant,
each with `neg_control_exit: 1` against the same `target_exit: 0`.)

The three verifiers live in this tree (`tools/check_stpk_parity.py`, `tools/check_win_shim_guard.py`,
`bench/ab/check_uma_room.py`) and are registered in `CMakeLists.txt`, so the receipts above are reproducible from
the commit rather than from somebody's review scratch.

Unconfirmed static analysis, marked as such:

* **the Windows macro fix fixes the Windows build.** Established by reading what `<minwindef.h>` defines and
  counting the identifiers it would rewrite in this tree (`[7]` above); there is no Windows host and no
  Windows-targeting `hipcc` here, so the Linux fixture proves the *mechanism* (those macros destroy those
  declarations, the shim restores them) and not the real Windows build.
* **`--top-probs` has no ceiling of its own.** `print_top()` clamps `n` only by `n_vocab`
  (`std::min(n, n_vocab)`, `src/poly/main.cpp:931`) and the flag is a bare `std::atoi` (`:1185`), so a larger `N`
  prints more ids. Reading only: proving it by running needs a model, and no model was loaded for this change. The
  harness keeps its own `--top-k` cap of 32 as a trace-size policy, and says so
  ([`bench/ab/README.md`](../bench/ab/README.md)).
* **`gfx1151` belongs with `rdna3`.** Upstream's table says so and our hipBLASLt tables agree with it; what that
  classification does *not* cover is the APU's memory system, which is why the A/B harness guards memory separately
  instead of trusting the family stamp.
* **the A/B numbers themselves.** Not measured: the room check above refused on the box serving traffic, which is
  the guard working, not a result. `--allow-tight-room` exists for the operator who is emptying a box on purpose and
  records itself in `ROOM-OVERRIDE`; it was not used here, because the box in question was the one serving traffic.
  Row added to [TEST_REQUESTS.md](TEST_REQUESTS.md).

One failure was found running the wider host subset and is **not** from this change.
`isa_guard_check` (`tools/check_isa_guard.py <build>/libstrata_kernels_cpu.a`, the file the test is registered
against in `CMakeLists.txt:2037-2038`, and the test only registers with `-DSTRATA_BUILD_TESTS=ON`) prints
`529 functions, 61 hold wide-ISA instructions, 2 not allowed` on this branch and names `iq512x_rows` in
`iq_avx512.cpp.o` (5376 wide instructions, first `vmovdqa64`) and `tq_detail::tq_rows_avx512` in `tq_avx512.cpp.o`
(243 wide, first `vmovq`). It is a stale allow-list, not new code: both sources are in the tree this branch starts
from (`git ls-tree 37d1362 -- src/kernels/cpu/` lists both), this branch adds no CPU translation unit at all
(`git diff --name-only 37d1362..HEAD -- src/ include/` is the seven shim headers and the two
`src/poly/sparse_logits*` files), and the kernel library this branch produces contains no `poly/` source. It is also
already fixed elsewhere: `e662dec` (2026-12-02, on `feat/runtime-head-vocab`) is a 2-line change to
`tools/check_isa_guard.py` that adds exactly those two names — `iq512x_rows` to `WIDE_PUBLIC`, `tq_avx512.cpp` to
`WIDE_OBJECTS` (`git show e662dec -- tools/check_isa_guard.py`). That commit is not reachable from this branch, so
the two names still print here. Its own gate run, taken by the operator on a detached worktree of a
`-DSTRATA_BUILD_TESTS=ON` host build and not re-run in this change, reports the check exiting 0 at 659 functions /
117 wide / 0 violations, `ctest` `isa_guard_check` passing, its 9 unit tests passing, and two archive mutations each
exiting 1 and naming their invariant — and both entry points gated behind `cpu_avx512_ok()` as strong `T` symbols, so
no COMDAT copy bypasses the allow-list. Nothing here touched CPU kernel codegen, so this branch takes that commit on
rebase without conflict.

## Instruments: the exact commands

The whole measurement in one script, run from anywhere against two checkouts — `REPO` this repository, `UP` a clone
of `https://github.com/simplexai-labs/PolyStrata` containing both ends (the import is a tag, `v0.1.45-poly.1`, and
the mined head is `v0.2.20-poly.9`). It writes nothing outside `mktemp -d`, needs no GPU, no model and no network
except for the one dated `git ls-remote` line.

```sh
set -euo pipefail
export LC_ALL=C                      # so `comm` agrees with git's byte-order path listing

BASE=d0cd84dc6bd009d1d9e2191e4e28cc76b80f1ee3      # v0.1.45-poly.1: what this fork imported
POLY9=b9eced7bb2ab101b622b661fc7180bc91f754da5     # v0.2.20-poly.9: the head mined here
OURS=37d1362                                       # v0.3.3: the tree a merge would target
IMPORT=0197ae86ebc91b8a8735700dde9a6dbd667cea28    # this repository's copy of the import
MARK='HIP|hip[a-zA-Z_(]|hip_|\bhip\b|ROCm|rocm|ROCR|AMD|amdgpu|amdhip|_amd|RDNA|rdna|gfx[0-9]|hsa_'

W=$(mktemp -d); trap 'rm -rf "$W"' EXIT

# [1] the carried set: a file present at the import, at poly.9 (under its post-move path) and in our tree
git -C "$UP"   ls-tree -r --name-only "$BASE"  -- src/poly        | sed 's|^src/poly/||'        | sort > "$W/a"
git -C "$UP"   ls-tree -r --name-only "$POLY9" -- engine/src/poly | sed 's|^engine/src/poly/||' | sort > "$W/b"
git -C "$REPO" ls-tree -r --name-only "$OURS"  -- src/poly        | sed 's|^src/poly/||'        | sort > "$W/c"
comm -12 "$W/a" "$W/b" | comm -12 - "$W/c" > "$W/carried"
echo "[1] carried files                      = $(wc -l < "$W/carried")"

# every added line on the upstream side, once, prefixed with its file (git's diff, rename-blind, no context)
: > "$W/added"
while read -r p; do
  git -C "$UP" diff --no-renames -U0 "$BASE:src/poly/$p" "$POLY9:engine/src/poly/$p" \
    | grep '^+' | grep -v '^+++' | sed "s|^+|$p\t|" >> "$W/added" || true
done < "$W/carried"
echo "[2a] upstream added lines              = $(wc -l < "$W/added")"
echo "[2a] same, git's own numstat, summed   = $(while read -r p; do
  git -C "$UP" diff --numstat --no-renames "$BASE:src/poly/$p" "$POLY9:engine/src/poly/$p"
done < "$W/carried" | awk -F'\t' '{s+=$1} END {print s}')"
echo "[2b] our added lines since the import  = $(while read -r p; do
  git -C "$REPO" diff --numstat --no-renames "$IMPORT:src/poly/$p" "$OURS:src/poly/$p"
done < "$W/carried" | awk -F'\t' '{s+=$1} END {print s}')"

# [3] the marker census, on the same line list, so the per-file numbers add to the headline
grep -E "$MARK" "$W/added" > "$W/mark"
echo "[3] added lines carrying an AMD marker  = $(wc -l < "$W/mark")  (distinct texts: $(sort -u "$W/mark" | wc -l))"
echo "[3]   per file:"; cut -f1 "$W/mark" | sort | uniq -c | sort -rn | sed 's/^/        /'
echo "[3]   every token the pattern matched:"
grep -oE '[A-Za-z0-9_]*(HIP|hip|ROCm|rocm|ROCR|AMD|amdgpu|amdhip|RDNA|rdna)[A-Za-z0-9_]*|gfx[0-9]+|hsa_[A-Za-z0-9_]*' \
  "$W/mark" | sort | uniq -c | sort -rn | awk '{printf "        %5s  %s\n", $1, $2}'
echo "[3]   bands: case-insensitive hip|rocm|amd|rdna|gfx[0-9] =" \
     "$(grep -ciE 'hip|rocm|amd|rdna|gfx[0-9]' "$W/added")" \
     "| strict __HIP|__HIPCC__|ROCM|ROCR|gfx[0-9]|hip[A-Z]|HSA_ =" \
     "$(grep -cE '__HIP|__HIPCC__|ROCM|ROCR|gfx[0-9]|hip[A-Z]|HSA_' "$W/added")"
echo "[3] CUDA-only constructs among the added lines =" \
     "$(grep -cE '<<<|__global__|__device__|__shared__|cuda[A-Z]|cublas|cuBLAS|wmma|nvrtc' "$W/added")"

# [4] conflict hunks a merge of poly.9 into our tree would raise, file by file
mkdir -p "$W/m/base" "$W/m/ours" "$W/m/theirs"
while read -r p; do
  f=${p//\//_}
  git -C "$UP"   show "$BASE:src/poly/$p"         > "$W/m/base/$f"
  git -C "$REPO" show "$OURS:src/poly/$p"         > "$W/m/ours/$f"
  git -C "$UP"   show "$POLY9:engine/src/poly/$p" > "$W/m/theirs/$f"
done < "$W/carried"
hunks() {                                          # $1 = extra git merge-file flags, empty for the default style
  while read -r q; do f=${q//\//_}
    n=$(git merge-file -p $1 "$W/m/ours/$f" "$W/m/base/$f" "$W/m/theirs/$f" | grep -c '^<<<<<<<' || true)
    if [ "${n:-0}" -gt 0 ]; then printf '        %4s  %s\n' "$n" "$q"; fi
  done < "$W/carried" | sort -r -n
}
echo "[4] conflict hunks a merge would raise, default conflict style:"; hunks ""
echo "[4]   total, default style:  $(hunks "" | wc -l) files, $(hunks "" | awk '{s+=$1} END {print s+0}') hunks"
echo "[4]   total, --diff3 style:  $(hunks --diff3 | wc -l) files, $(hunks --diff3 | awk '{s+=$1} END {print s+0}') hunks"

# [5] the commits between the ends, and the refs (dated: this line is the one that moves)
echo "[5] commits base..poly.9                = $(git -C "$UP" rev-list --count "$BASE..$POLY9")"
echo "[5]   --no-merges                       = $(git -C "$UP" rev-list --count --no-merges "$BASE..$POLY9")"
echo "[5]   subject or body mentions hip|rocm|amd|rdna (-i) =" \
     "$(git -C "$UP" rev-list --count -i --grep=hip --grep=rocm --grep=amd --grep=rdna "$BASE..$POLY9")"
echo "[5] upstream refs, read $(date -u +%F) (git ls-remote, HEAD included) = $(git -C "$UP" ls-remote origin | wc -l)"

# [6] what the growth that was not taken is made of, at paths outside the carried set
echo "[6] src/poly files: import $(git -C "$UP" ls-tree -r --name-only "$BASE" -- src/poly | wc -l)" \
     "-> poly.9 engine/src/poly $(git -C "$UP" ls-tree -r --name-only "$POLY9" -- engine/src/poly | wc -l)"
echo "[6] engine/src/poly/inkling2.cu, added between the ends = +$(git -C "$UP" diff --numstat --no-renames "$BASE" "$POLY9" -- engine/src/poly/inkling2.cu | awk -F'\t' '{s+=$1} END {print s}') lines;" \
     "inkling paths at the import: $(git -C "$UP" ls-tree -r --name-only "$BASE" | grep -c inkling || true)"
echo "[6] engine/src/image, added between the ends = +$(git -C "$UP" diff --numstat --no-renames "$BASE" "$POLY9" -- engine/src/image | awk -F'\t' '{s+=$1} END {print s}') lines in" \
     "$(git -C "$UP" ls-tree -r --name-only "$POLY9" -- engine/src/image | wc -l) files; image paths at the import: $(git -C "$UP" ls-tree -r --name-only "$BASE" -- src/image | wc -l)"

# [7] the identifiers the Windows macro fix is about, in this tree
echo "[7] far/near declared as identifiers:"
grep -rnE '\b(int64_t|const bool) (far|near) =' "$REPO/src" | sed "s|$REPO/|        |" | sort
echo "[7] IN/OUT used as identifiers:"
grep -rnE '\btemplate<bool OUT>|#define STRATA_F16_LAUNCH' "$REPO/src" | sed "s|$REPO/|        |"
echo "[7] total \\b(IN|OUT)\\b hits in sources and headers =" \
     "$(grep -rwE '(OUT|IN)' --include='*.cpp' --include='*.hpp' --include='*.cu' --include='*.cuh' --include='*.inc' "$REPO/src" "$REPO/include" | wc -l)" \
     "| on a comment or string line = $(grep -rwE '(OUT|IN)' --include='*.cpp' --include='*.hpp' --include='*.cu' --include='*.cuh' --include='*.inc' "$REPO/src" "$REPO/include" | grep -cE '//|\*|\"')"
```

Run against the trees used for this document it prints, verbatim and in this order:

```
[1] carried files                      = 35
[2a] upstream added lines              = 17978
[2a] same, git's own numstat, summed   = 17978
[2b] our added lines since the import  = 263
[3] added lines carrying an AMD marker  = 126  (distinct texts: 106)
[3]   per file:      55 engine.cpp   42 kernels.cu   12 qwen35.cpp   5 engine.hpp   4 main.cpp
                    3 kernels_dsv4.cu   2 qwen35.hpp   2 mmq.cu   1 mmq.hpp
[3]   every token the pattern matched:  27 STRATA_USE_HIP, 26 HIP, 18 ROCm, 10 hip_split_attend,
                    6 hip_value_split, 6 hip_prefill_gemm, 5 amdgpu, 5 STRATA_HIP_VALUE_SPLIT,
                    5 AMD, 4 __HIPCC__, 4 STRATA_HIP_SPLIT_ATTEND, 3 hip_value_split_logged_,
                    3 STRATA_HIP_PREFILL_FP32, 3 RDNA4, 2 hipStream_t, 2 hipHostMalloc,
                    2 hipHostMallocCoherent, 2 hipBLAS, 2 RDNA3, and 14 more at 1 each
                    (hip_value_split_policy, hip_compat, hipStreamQuery, hipMemUnmap,
                     hipLaunchKernel, hipHostMallocPortable, hipHostMallocMapped, hipBLASLt,
                     gfx1010, amdhip64_7, ROCR_VISIBLE_DEVICES, RDNA, HIP_VISIBLE_DEVICES,
                     HIP_HOST_COHERENT, GGML_USE_HIP)
[3]   bands: case-insensitive hip|rocm|amd|rdna|gfx[0-9] = 126 | strict … = 17
[3] CUDA-only constructs among the added lines = 789
[4] conflict hunks a merge would raise, default conflict style:
                     8 engine.cpp   3 main.cpp   2 mmq.cu   2 engine.hpp   1 cpu_experts.cpp
[4]   total, default style:  5 files, 16 hunks
[4]   total, --diff3 style:  5 files, 17 hunks
[5] commits base..poly.9                = 7373
[5]   --no-merges                       = 6088
[5]   subject or body mentions hip|rocm|amd|rdna (-i) = 1254
[5] upstream refs, read 2026-12-02 (git ls-remote, HEAD included) = 300
[6] src/poly files: import 35 -> poly.9 engine/src/poly 113
[6] engine/src/poly/inkling2.cu, added between the ends = +6355 lines; inkling paths at the import: 0
[6] engine/src/image, added between the ends = +5903 lines in 31 files; image paths at the import: 0
```

The `[7]` block's output is quoted in the section it belongs to rather than repeated here.
