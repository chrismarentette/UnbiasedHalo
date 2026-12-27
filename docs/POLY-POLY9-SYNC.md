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
| `\bhip\|\brocm\|\bamd\|\brdna\|gfx[0-9]`, case-insensitive | 87, printed by the second `bands:` line of `[3]` | the leading boundary in `\bhip` never fires inside `STRATA_USE_HIP` (`_` is a word character), so the commonest AMD marker in the tree — 27 of the 126 lines, top of the printed census — drops out. Fully bounding `amd` instead (`\bhip\|\brocm\|\bamd\b\|\brdna\|gfx[0-9]`) gives 83, also printed by `[3]`: this band moves by 4 on a one-character pattern change, which is exactly why the headline uses the written-down `MARK` |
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
macros, and our own sources use those identifiers: seven declarations of `far`/`near` — `src/poly/main.cpp@far_main`,
`src/poly/conversations_test.cpp@far_conv`, `src/ik2/ik2_kernels.cu@near_1`, `@near_2` and `@near_3`, `src/ik2/ik2_rdna.inc@near_rdna`,
`src/kernels/sampler_parity.cpp@near_sampler` — and two uses of `OUT` as an identifier, a macro parameter at
`src/prefill/moe_fused_iq.cu@f16_launch` and a template parameter at `src/kernels/cuda/verify_kernels.cu@out_template`. `[7]` counts
**120** textual `\bIN\b`/`\bOUT\b` hits across `src/` and `include/` and **116** of them on a comment or licence line;
the four that are not are the two above plus the two lines that *use* them (`OUT` in the macro's kernel launch,
`!OUT` in the template's body).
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
`src/poly/main.cpp@top_probs_flag`, printed by `print_top()` at `src/poly/main.cpp@print_top`), the same teacher-forced walk through
`llama-server`'s `/completion` for the Vulkan side, and `Verifier::window_logprobs()` (`src/core/verify.cpp@window_logprobs`) /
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
| `cmake --build` of the whole tree for `gfx1151` (`HIP=ON CUDA=OFF TESTS=ON FRONTEND=OFF`) with the seven edited shim headers | builds clean (0 errors) and links `libamdhip64`/`libhipblas`/`librocblas`/`libhipblaslt`. **`--help` exits 2, not 0**: it prints its 80-line usage to *stderr* and returns 2, because `--help` falls through the option parser's unknown-argument branch (`src/poly/main.cpp@help_text`) and the missing-model/no-mode path returns 2 too (`@usage_exit`). There is no zero-exit help path in this file, and `strata-poly` with no arguments exits 2 the same way |
| `ctest -R '^(poly_sparse_logits_test\|hip_windows_macro_shim_guard\|hip_windows_legacy_macros_test\|stpk_byte_parity_guard\|kld_bench_test\|ab_run_test\|poly_hip_family_test\|doc_citation_guard\|uma_room_guard_fits\|uma_room_guard_refuses)$'` in a tree configured with `-DSTRATA_BUILD_TESTS=ON` | **10/10 passed** in the `gfx1151` HIP build tree (3.1 s, re-run at the head of this branch). `STRATA_BUILD_TESTS=ON` is not optional for this row: the default configure registers no tests at all, and `ctest` over an empty suite exits 0 — a green run that ran nothing |
| `tools/check_doc_citations.py` | PASS. Its stdout at the head of this branch reads `PASS: 22 citation expectations hold against their lines, from 52 citations in 8 files (1 upstream-only paths not resolved)` — re-measure it with `python3 tools/check_doc_citations.py "$PWD"`, because the citation count in that sentence is printed by the gate and moves with every citation this document adds: the last time this row was written down at 51, the next doc commit added a citation and made the row stale, which is the defect class this gate exists to catch. What the gate holds: every `path:line` this release's docs and A/B tools make is checked against the line it names, in both directions — an uncited row and an unrowed citation both fail. It caught its own introduction: registering it in `CMakeLists.txt` pushed the `isa_guard_check` registration from 2030 to 2037 and the doc's cite to it failed the first run |
| `tools/check_stpk_parity.py` | PASS — the C++ writer and `tools/kld_bench.py` emit **the same 232 bytes**; each reads the other's file |
| `tools/check_win_shim_guard.py` | PASS — every shim header that reaches a HIP header includes the shim after it; the fixture compiles with the shim and fails without it, errors naming `far`/`near`/`IN`/`OUT` |
| `bench/ab/check_uma_room.py` | PASS in both directions (a small model fits; a model that fits `MemAvailable` but not the GTT aperture is refused) |
| `bench/ab/uma_room.py --live --model-mib 1 --kv-mib 0` on the box serving the production engine — the two sizes belong in the command: a bare `--live` passes no model and `--model-mib` defaults to 0, so it sizes nothing and exits 2 with `REFUSES: cannot tell whether it fits (nothing to size: pass --model (one or more GGUFs) or --model-mib)` instead of answering | `REFUSES: needs 1793 MiB (model 1 + KV 0 + beside 1536 + reserve 256), room 265 MiB (GTT free 25006, MemAvailable 12676 minus a 12411 MiB floor)` — 2026-12-02, on a 121 GiB `gfx1151` host with the engine resident. The same command against raw `rocm-smi --showmeminfo gtt` (`GTT Total 123480309760 B`, `GTT Total Used 97259466752 B`) gives the 25006 MiB the guard printed, so the ` Used ` regex is reading the real output and not a stub's |
| `python -m unittest tools.test_kld_bench` | pass, including the cross-language arm that compiles `sparse_logits.hpp`'s `SparseReader` against a trace written by Python |
| `python -m unittest bench.ab.test_ab_run` | pass — parsers, config refusal, the GTT clamp, the watchdog's blame rule, that `stop_all()` kills its own children while an unrelated `sleep` it did not start survives, and an end-to-end run of the pipeline itself: two stub arms that print the `top id:p` shape, substituted commands, spawned children, two STPK traces, one scored against the other (`count=5`, `mean_kld` > 0), provenance and `ROOM-OVERRIDE` written, and a second family refused into the same output directory at exit 2 |
| `python -m unittest tools.test_hip_windows_legacy_macros tools.hip.test_poly_hip_family` | pass |

Negative controls, each a one-line mutation in a **mirrored copy** — of the guard's own file, of the prose, or of
the source a citation points at — run through `falsifiable-verification`'s `run_jig.py`, so a mutant can never be
confused with the real tree. The battery is inlined here for the same reason the instrument above is: the receipts
below are meant to be re-runnable from this commit, and until now the mutants existed only in somebody's review
scratch. `REPO` is a checkout of this branch at a **clean** `git status` (that tree is the target of every run), `W`
is scratch; every mutant asserts its mutation site exists before editing, so a moved site is a loud error instead of
a silently-vacuous control:

```bash
set -uo pipefail
REPO="${REPO:?}"; JIG="${JIG:-$HOME/.hermes/skills-curated/falsifiable-verification/scripts/run_jig.py}"
export W="${W:-$(mktemp -d)}"   # exported, not just set - mask() below reads os.environ["W"], and an un-exported
                                # W once killed every receipt line while the fence still exited 0
: > "$W/pass.log"               # receipts land here, one line per mutant; the fence is judged by what this holds
mirror() { local d="$W/$1"; rm -rf "$d"; mkdir -p "$d"; git -C "$REPO" archive HEAD | tar -x -C "$d"; echo "$d"; }
mutate() { python3 -c '
import pathlib, sys
p = pathlib.Path(sys.argv[1]); old = sys.argv[2]; new = sys.argv[3]
t = p.read_text()
assert old in t, "mutation site moved: " + old[:60]
p.write_text(t.replace(old, new, 1))' "$@" \
  || { echo "SETUP ERROR: mutation site moved - aborting, a control that mutates nothing is worse than none"; exit 3; }; }
prepend() { python3 -c '
import pathlib, sys
p = pathlib.Path(sys.argv[1]); p.write_text(sys.argv[2] + p.read_text())' "$@"; }
mask() {   # four rewrites, so this output can live in a tracked file: no host paths anywhere, and no
  # `file.ext:NNN` either - this document is itself a citation-gate source, and a mutant-only line number
  # pasted into it would be a citation to a line that exists nowhere
  python3 -c '
import os, re, sys
s = sys.stdin.read()
s = s.replace(os.environ["REPO"], "<repo>").replace(os.environ["W"], "<scratch>")
s = re.sub(r"\S*?/scratch/\S*", "<tmp>", s)          # a temporary directory some guard built
s = re.sub(r"/tmp/tmp\S*", "<tmp>", s)               # ... including the bare-/tmp kind, so a host whose
                                                     # TMPDIR is not scratch-based prints the same line
s = re.sub(r"/home/[^/\s]+", "~", s)                 # and any other home-anchored path
sys.stdout.write(re.sub(r"(\.(?:cpp|hpp|cu|cuh|inc|py|txt)):([0-9]+)", r"\1 line \2", s))'
}
receipt() { python3 -c 'import json,sys; t=sys.stdin.read(); print(json.dumps(json.loads(t[t.index("{"):]), separators=(",",":")))' | mask; }
reason() {  # the guard run by hand against its mutant: its first verdict line, masked the same way
  python3 -c 'import sys
t = sys.stdin.read().split("\n")
first = t[0] if t else ""
line = next((x for x in t if x.startswith(("FAIL:", "SETUP ERROR:", "PASS:"))), "")
print("#      killed by: " + (line or "(no verdict line; first line was: " + first + ")"))' | mask
}
run() {  # label, verifier, target, mirrored negative control, then --extra-arg=… passed to the guard
  local label="$1" v="$2" tgt="$3" neg="$4"; shift 4; local direct=() a
  for a in "$@"; do direct+=("${a#--extra-arg=}"); done
  echo "=== $label"
  python3 "$JIG" --verifier "$REPO/$v" --target "$tgt" --neg-control "$neg" "$@" 2>&1 | receipt | tee -a "$W/pass.log"
  python3 "$REPO/$v" "${direct[@]}" "$neg" 2>&1 | reason
  return 0    # the hand run exits 1 by design (that is the kill); the receipt counter is the verdict
}

d=$(mirror stpk-pos64);   mutate "$d/tools/kld_bench.py" \
  'STPK_REC_PREFIX = struct.Struct("<Iiifff")' 'STPK_REC_PREFIX = struct.Struct("<Qiifff")'
run stpk-pos-written-64bit tools/check_stpk_parity.py "$REPO" "$d"

d=$(mirror stpk-hdrswap); mutate "$d/tools/kld_bench.py" \
  'STPK_MAGIC, STPK_VERSION, STPK_HEADER_BYTES, top_k, n_vocab, len(records), flags,
                24 + 8 * top_k, eval_start_pos' \
  'STPK_MAGIC, STPK_VERSION, STPK_HEADER_BYTES, top_k, n_vocab, len(records),
                24 + 8 * top_k, flags, eval_start_pos'
run stpk-header-fields-swapped tools/check_stpk_parity.py "$REPO" "$d"

d=$(mirror shim-noinclude); mutate "$d/include/strata/hip_compat/cuda_bf16.h" \
  '#include "win_legacy_macros.h"   // far/near/OUT/IN that <windows.h> leaves behind' ''
run win-shim-include-removed tools/check_win_shim_guard.py "$REPO" "$d"

d=$(mirror shim-inert);   mutate "$d/include/strata/hip_compat/win_legacy_macros.h" \
  '#undef near' '/* mutant: neutered */'
run win-shim-one-undef-neutered tools/check_win_shim_guard.py "$REPO" "$d"

d=$(mirror room-noclamp); mutate "$d/bench/ab/uma_room.py" \
  'return min(state["gtt_free_mib"], state["mem_available_mib"] - floor), floor' \
  'return state["mem_available_mib"] - floor, floor'
run room-gtt-clamp-dropped bench/ab/check_uma_room.py \
  "$REPO/bench/ab/fixtures/refuse-gtt-aperture-clamped.json" \
  "$d/bench/ab/fixtures/refuse-gtt-aperture-clamped.json" \
  --extra-arg=--expect=REFUSES --extra-arg=--model-mib=6144

d=$(mirror room-alwaysno); mutate "$d/bench/ab/uma_room.py" '"fits": ask <= room' '"fits": False'
run room-fits-forced-false bench/ab/check_uma_room.py "$REPO/bench/ab/fixtures/fits-small-model.json" \
  "$d/bench/ab/fixtures/fits-small-model.json" \
  --extra-arg=--expect=FITS --extra-arg=--model-mib=8192 --extra-arg=--kv-mib=4096

d=$(mirror cite-317)
moved_to=kbeside_moved   # v0.6.0: the mutant cites a symbol anchor that has no EXPECT row (the old mutant moved a line pin to 317)
mutate "$d/bench/ab/uma_room.py" 'src/poly/engine.cpp@kbeside_def' "src/poly/engine.cpp@${moved_to}"
run citations-kbeside-cite-moved-to-317 tools/check_doc_citations.py "$REPO" "$d"

d=$(mirror cite-codeshift); python3 -c '
import pathlib, sys
p = pathlib.Path(sys.argv[1]); p.write_text("\n" + p.read_text())' "$d/src/poly/engine.cpp"
run citations-code-shifted-under-a-correct-cite tools/check_doc_citations.py "$REPO" "$d"

d=$(mirror cite-norow)
phantom=4000        # the engine has no such line claimed anywhere; the row exists only inside this mutant
python3 -c '
import pathlib, sys
p, line = pathlib.Path(sys.argv[1]), sys.argv[2]
p.write_text(p.read_text() + "\nA new claim about `src/poly/engine.cpp:" + line + "` with no expectation row.\n")' \
  "$d/docs/POLY-POLY9-SYNC.md" "$phantom"
run citations-new-cite-no-row tools/check_doc_citations.py "$REPO" "$d"

d=$(mirror cite-orphan)
pair=src/poly/main.cpp; first=1205-1208; last=1211-1213
# assembled from parts, not spelled out. A removal mutant is fragile in a way the others are not: any literal copy
# of those citations anywhere in this document - including inside the mutant's own arguments - is still a citation of
# those lines in the mirrored tree, so the row is not orphaned and the control goes green. That is what happened to
# this control twice before it was written this way; `add`-style mutants (a phantom cite, a moved cite, shifted code)
# do not have the problem, and the jig reported both vacuous runs instead of a kill.
python3 -c '
import pathlib, sys
p, pair, first, last = sys.argv[1:5]
p = pathlib.Path(p); t = p.read_text()
old = "(`" + pair + ":" + first + "`) and the missing-model/no-mode path returns 2 too (`:" + last + "`)"
assert old in t, "mutation site moved: the --help exit-path cites"
p.write_text(t.replace(old, "the option parser in `" + pair + "`, a few lines later, returns 2 too", 1))' \
  "$d/docs/POLY-POLY9-SYNC.md" "$pair" "$first" "$last"
run citations-dropped-cites-orphan-their-row tools/check_doc_citations.py "$REPO" "$d"

d=$(mirror cite-rebase);  prepend "$d/src/poly/conversations_test.cpp" '// rebase simulation
// two lines on top
'
run citations-rebase-shift-in-another-file tools/check_doc_citations.py "$REPO" "$d"

# the fence's own invariant: eleven controls, eleven PASS receipts. run() cannot fail the script - its hand run
# exits 1 by design - so without this count a dead battery (missing receipts, dead JIG, a KeyError in mask)
# would exit green. That is the ctest-over-an-empty-suite failure mode, applied to the battery itself.
pass_receipts=$(grep -c '"status":"PASS"' "$W/pass.log" 2>/dev/null || true)
if [ "${pass_receipts:-0}" -ne 11 ]; then
  echo "SETUP ERROR: only ${pass_receipts:-0} of 11 controls produced a PASS receipt"
  exit 4
fi
```

Extract and run it the way the instrument is run, with the fence tag of *this* block (`bash`, not `sh`, so the two
recipes cannot be confused) — from the repository root, nothing written outside `W`:

~~~
# REPO is a clean checkout of this branch; W is scratch and optional (the fence defaults it and exports it, so
# `REPO=$PWD` alone runs the battery too). Exit 0 means every control came back with a PASS receipt.
REPO=$PWD W=$(mktemp -d) bash <(sed -n '/^```bash$/,/^```$/p' docs/POLY-POLY9-SYNC.md | sed '1d;$d')
~~~

It prints one `run_jig.py` receipt per mutant, plus the first line the guard itself printed when it was handed that
mutant — which is how a kill gets told apart from a fixture falling over. When fewer than eleven controls produce a
PASS receipt it exits 4 with `SETUP ERROR: only N of 11 controls produced a PASS receipt` — a battery that ran
nothing must not exit green, the same rule the `ctest` row of the Evidence table refuses to break. Captured at
`a6dd3e9` and pasted at `eaaa005`; between that capture and this commit the tree gained only the paste below, the
sentences naming it, and the fence's own fixes in the block above — every control is `git archive HEAD`, so none
of the three can move a verdict, and re-running the battery at this commit reproduces every line except
`timestamp_utc`. Four rewrites happen
inside `mask` above, visibly and mechanically, so the paste below can live in a tracked file: the repository path
becomes `<repo>`, the scratch mirror root `<scratch>`, a temporary directory one of the guards built `<tmp>`, and any
other home-anchored path `~`; and a `file.ext:123` in that output prints `file.ext line 123`, because this document is
itself a citation-gate source and a mutant-only line number would be a citation to a line that exists nowhere. Every
other byte of each receipt is `run_jig.py`'s own JSON — `verifier_sha256` included, which is the sha256 of the
verifier file exactly as this commit ships it. One control was vacuous the first time this battery ran, and the story
is worth keeping: the shim-include mutant searched for upstream's include spelling, matched nothing, and left a
negative control byte-identical to its target — which `run_jig.py` reported as `Vacuous verifier` rather than as a
kill. `mutate` now aborts the whole battery when a mutation site does not match, and the fence exits 4 unless all
eleven PASS receipts arrive — that second guard was written after this battery was itself found exiting 0 with zero
receipts, the silent-green shape the `ctest` row rails against. The paste below is the battery's
output after those fixes:

```
=== stpk-pos-written-64bit
{"status":"PASS","verifier":"<repo>/tools/check_stpk_parity.py","verifier_sha256":"ef48fabe759dff761f3bdc31bd5c31cfb16c7b8faabcfab092983eb51104880e","neg_control":"<scratch>/stpk-pos64","neg_control_exit":1,"target":"<repo>","target_exit":0,"timestamp_utc":"2026-12-02T22:44:35+00:00"}
#      killed by: FAIL: the C++ and Python STPK encodings are not the same bytes: they first differ at offset 68 of 232 vs 244 (0700000046000000 vs 0700000000000000); cpp n=3 top_k=4 header_bytes=64 record_bytes=56
=== stpk-header-fields-swapped
{"status":"PASS","verifier":"<repo>/tools/check_stpk_parity.py","verifier_sha256":"ef48fabe759dff761f3bdc31bd5c31cfb16c7b8faabcfab092983eb51104880e","neg_control":"<scratch>/stpk-hdrswap","neg_control_exit":1,"target":"<repo>","target_exit":0,"timestamp_utc":"2026-12-02T22:44:37+00:00"}
#      killed by: FAIL: the C++ and Python STPK encodings are not the same bytes: they first differ at offset 24 of 232 vs 232 (0300000003000000 vs 0300000038000000); cpp n=3 top_k=4 header_bytes=64 record_bytes=56
=== win-shim-include-removed
{"status":"PASS","verifier":"<repo>/tools/check_win_shim_guard.py","verifier_sha256":"44e0e730b5e06ae1b599b74179058d34a85357fcaeaed1e3691b807015f0331c","neg_control":"<scratch>/shim-noinclude","neg_control_exit":1,"target":"<repo>","target_exit":0,"timestamp_utc":"2026-12-02T22:44:38+00:00"}
#      killed by: FAIL: a HIP-compat header reaches a HIP system header without neutralising the Windows legacy macros: include/strata/hip_compat/cuda_bf16.h includes a HIP header (line 5) and no win_legacy_macros.h
=== win-shim-one-undef-neutered
{"status":"PASS","verifier":"<repo>/tools/check_win_shim_guard.py","verifier_sha256":"44e0e730b5e06ae1b599b74179058d34a85357fcaeaed1e3691b807015f0331c","neg_control":"<scratch>/shim-inert","neg_control_exit":1,"target":"<repo>","target_exit":0,"timestamp_utc":"2026-12-02T22:44:38+00:00"}
#      killed by: FAIL: the fixture does not compile WITH the shim, so the shim does not do its job: <tmp> In function ‘int far_near_sum(bool, bool)’:
=== room-gtt-clamp-dropped
{"status":"PASS","verifier":"<repo>/bench/ab/check_uma_room.py","verifier_sha256":"5965746f24b904e0b89be0e5daf6e0d7cd642b05f34191f62710f9844c712dc4","neg_control":"<scratch>/room-noclamp/bench/ab/fixtures/refuse-gtt-aperture-clamped.json","neg_control_exit":1,"target":"<repo>/bench/ab/fixtures/refuse-gtt-aperture-clamped.json","target_exit":0,"timestamp_utc":"2026-12-02T22:44:38+00:00"}
#      killed by: FAIL: room/need arithmetic disagrees with an independent recomputation: guard says room=10240 need=7936, recomputed room=4096 (GTT free 4096 clamped against MemAvailable 18432 minus a 8192 MiB floor), need=7936
=== room-fits-forced-false
{"status":"PASS","verifier":"<repo>/bench/ab/check_uma_room.py","verifier_sha256":"5965746f24b904e0b89be0e5daf6e0d7cd642b05f34191f62710f9844c712dc4","neg_control":"<scratch>/room-alwaysno/bench/ab/fixtures/fits-small-model.json","neg_control_exit":1,"target":"<repo>/bench/ab/fixtures/fits-small-model.json","target_exit":0,"timestamp_utc":"2026-12-02T22:44:39+00:00"}
#      killed by: FAIL: the guard's verdict does not follow from its own numbers: room=49152 need=14080 answered REFUSES
=== citations-kbeside-cite-moved-to-317
{"status":"PASS","verifier":"<repo>/tools/check_doc_citations.py","verifier_sha256":"2b90dd873f40afa9ecef80236b2c156c727d0dba80f1b9de81ad3dc584edb145","neg_control":"<scratch>/cite-317","neg_control_exit":1,"target":"<repo>","target_exit":0,"timestamp_utc":"2026-12-02T22:44:39+00:00"}
#      killed by: FAIL: bench/ab/uma_room.py cites src/poly/engine.cpp line 317 with no expectation in tools/check_doc_citations.py - add the row that says what is on that line, or drop the cite
=== citations-code-shifted-under-a-correct-cite
{"status":"PASS","verifier":"<repo>/tools/check_doc_citations.py","verifier_sha256":"2b90dd873f40afa9ecef80236b2c156c727d0dba80f1b9de81ad3dc584edb145","neg_control":"<scratch>/cite-codeshift","neg_control_exit":1,"target":"<repo>","target_exit":0,"timestamp_utc":"2026-12-02T22:44:39+00:00"}
#      killed by: FAIL: the docs point at src/poly/engine.cpp line 297 for 'kBeside'; that range reads 'for (int il = 0; il < n_layer; ++il) before[(size_t) il + 1] += before[(size_t) il];'
=== citations-new-cite-no-row
{"status":"PASS","verifier":"<repo>/tools/check_doc_citations.py","verifier_sha256":"2b90dd873f40afa9ecef80236b2c156c727d0dba80f1b9de81ad3dc584edb145","neg_control":"<scratch>/cite-norow","neg_control_exit":1,"target":"<repo>","target_exit":0,"timestamp_utc":"2026-12-02T22:44:40+00:00"}
#      killed by: FAIL: docs/POLY-POLY9-SYNC.md cites src/poly/engine.cpp line 4000 with no expectation in tools/check_doc_citations.py - add the row that says what is on that line, or drop the cite
=== citations-dropped-cites-orphan-their-row
{"status":"PASS","verifier":"<repo>/tools/check_doc_citations.py","verifier_sha256":"2b90dd873f40afa9ecef80236b2c156c727d0dba80f1b9de81ad3dc584edb145","neg_control":"<scratch>/cite-orphan","neg_control_exit":1,"target":"<repo>","target_exit":0,"timestamp_utc":"2026-12-02T22:44:40+00:00"}
#      killed by: FAIL: EXPECT row src/poly/main.cpp line 1205-1208 (--help) is cited by none of docs/POLY-POLY9-SYNC.md, docs/TEST_REQUESTS.md, UPSTREAM.md, bench/ab/README.md, bench/ab/uma_room.py, bench/ab/check_uma_room.py, bench/ab/ab_run.py, tools/check_win_shim_guard.py - either the doc dropped a claim it should still make or the row is dead
=== citations-rebase-shift-in-another-file
{"status":"PASS","verifier":"<repo>/tools/check_doc_citations.py","verifier_sha256":"2b90dd873f40afa9ecef80236b2c156c727d0dba80f1b9de81ad3dc584edb145","neg_control":"<scratch>/cite-rebase","neg_control_exit":1,"target":"<repo>","target_exit":0,"timestamp_utc":"2026-12-02T22:44:40+00:00"}
#      killed by: FAIL: the docs point at src/poly/conversations_test.cpp line 66 for 'int64_t far'; that range reads '// Above zero: the prompts are read this many tokens at a time, past the checkpoints ins'
```

> **v0.6.0 note:** the recorded `citations-*` receipts and `killed by:` lines in this section were captured on 2026-12-02
> against the line-pinned `path:NNN` verifier. Since v0.6.0 citations are symbol anchors (`path@anchor`); the
> `kbeside-cite-moved` snippet above is rewritten for that, while `cite-codeshift`, `cite-norow`, `cite-orphan` and
> `cite-rebase` are kept as the historical line-pin record (a code shift now passes by design; they are NOT re-run).

Two of those reasons are worth reading closely, because both are the *other* direction from the obvious one.
`win-shim-one-undef-neutered` leaves the shim included and neuters a single `#undef`, and the guard dies on the
compiler's own `expected primary-expression before 'near'` — a shim that is present and useless, not a missing
include. `citations-code-shifted-under-a-correct-cite` edits no prose at all: it prepends one blank line to
`src/poly/engine.cpp`, so every citation still reads perfectly and points three lines off. That is exactly what the
`kBeside` defect was, and it is why the gate compares the *content of the cited line* instead of the citation's
format.

All four verifiers live in this tree (`tools/check_stpk_parity.py`, `tools/check_win_shim_guard.py`,
`tools/check_doc_citations.py`, `bench/ab/check_uma_room.py`) and are registered in `CMakeLists.txt`, and the battery
above rebuilds each mirrored control out of `git archive HEAD` — so every receipt here is a property of the commit,
not of a reviewer's scratch directory surviving until the next round.

Unconfirmed static analysis, marked as such:

* **the Windows macro fix fixes the Windows build.** Established by reading what `<minwindef.h>` defines and
  counting the identifiers it would rewrite in this tree (`[7]` above); there is no Windows host and no
  Windows-targeting `hipcc` here, so the Linux fixture proves the *mechanism* (those macros destroy those
  declarations, the shim restores them) and not the real Windows build.
* **`--top-probs` has no ceiling of its own.** `print_top()` clamps `n` only by `n_vocab`
  (`std::min(n, n_vocab)`, `src/poly/main.cpp@min_n_vocab`) and the flag is a bare `std::atoi` (`@top_probs_flag`), so a larger `N`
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
against in `CMakeLists.txt@isa_guard_reg`, and the test only registers with `-DSTRATA_BUILD_TESTS=ON`) prints
`529 functions, 61 hold wide-ISA instructions, 2 not allowed` on this branch and names `iq512x_rows` in
`iq_avx512.cpp.o` (5376 wide instructions, first `vmovdqa64`) and `tq_detail::tq_rows_avx512` in `tq_avx512.cpp.o`
(243 wide, first `vmovq`). It is a stale allow-list, not new code: both sources are in the tree this branch starts
from (`git ls-tree 37d1362 -- src/kernels/cpu/` lists both), this branch adds no CPU translation unit at all
(`git diff --name-only 37d1362..HEAD -- src/ include/` prints ten paths: the seven edited shim headers, the new
`include/strata/hip_compat/win_legacy_macros.h`, and the two `src/poly/sparse_logits*` files), and the kernel
library this branch produces contains no `poly/` source. It is also already fixed elsewhere — but in a place this
checkout cannot see: `e662dec833f830a0cdb01a60031a9519732e0c15` (2026-12-02, on `feat/runtime-head-vocab`) is a
2-line change to `tools/check_isa_guard.py` adding exactly those two names, `iq512x_rows` to `WIDE_PUBLIC` and
`tq_avx512.cpp` to `WIDE_OBJECTS`. That object is not reachable from this branch *and is not in this repository at
all*: it lives in the CPU-build host's clone of this fork, unpushed, on that clone's `feat/runtime-head-vocab` (the
branch's published tip is still `172c603`), so `git show e662dec -- tools/check_isa_guard.py` fatals with
`Not a valid object name` here and has to be run there — until that commit lands, the two names keep printing on
this branch. Its own gate run, taken by the operator on a detached worktree of a
`-DSTRATA_BUILD_TESTS=ON` host build and not re-run in this change, reports the check exiting 0 at 659 functions /
117 wide / 0 violations, `ctest` `isa_guard_check` passing, its 9 unit tests passing, and two archive mutations each
exiting 1 and naming their invariant — and both entry points gated behind `cpu_avx512_ok()` as strong `T` symbols, so
no COMDAT copy bypasses the allow-list. Nothing here touched CPU kernel codegen, so this branch takes that commit on
rebase without conflict.

## Instruments: the exact commands

The whole measurement in one script, run from anywhere against two checkouts — `REPO` this repository, `UP` a clone
of `https://github.com/simplexai-labs/PolyStrata` containing both ends (the import is a tag, `v0.1.45-poly.1`, and
the mined head is `v0.2.20-poly.9`). It writes nothing outside `mktemp -d`, needs no GPU, no model and no network
except for the one dated `git ls-remote` line. To run it out of this file (the fence is `sh`, not `bash`):

~~~sh
# from the repository root; nothing is written to disk, the script runs straight out of the pipe
REPO=$PWD UP=../PolyStrata bash <(sed -n '/^```sh$/,/^```$/p' docs/POLY-POLY9-SYNC.md | sed '1d;$d')
~~~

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
echo "[3]   bands: word-boundary \\bhip|\\brocm|\\bamd|\\brdna|gfx[0-9] (-i) =" \
     "$(grep -ciE '\bhip|\brocm|\bamd|\brdna|gfx[0-9]' "$W/added")" \
     "| with the fully bounded \\bamd\\b instead of \\bamd =" \
     "$(grep -ciE '\bhip|\brocm|\bamd\b|\brdna|gfx[0-9]' "$W/added")"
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

Run at this head against the two trees named above. The block below is that command's stdout copied out of a file
without edits — not re-wrapped, not summarised, one line of the block per line of the run. Captured 2026-12-02
with GNU bash 5.2 and git 2.43, `REPO` a checkout of this branch and `UP` a PolyStrata clone holding both ends.
The `[7]` block is the only part not repeated here: its identifier lines are exactly the citations quoted in
[What was taken](#what-was-taken), and each one is checked against the source it names by `doc_citation_guard`. To
compare a fresh run with this block, take every line up to the first one that starts `[7]`:

```
[1] carried files                      = 35
[2a] upstream added lines              = 17978
[2a] same, git's own numstat, summed   = 17978
[2b] our added lines since the import  = 263
[3] added lines carrying an AMD marker  = 126  (distinct texts: 106)
[3]   per file:
             55 engine.cpp
             42 kernels.cu
             12 qwen35.cpp
              5 engine.hpp
              4 main.cpp
              3 kernels_dsv4.cu
              2 qwen35.hpp
              2 mmq.cu
              1 mmq.hpp
[3]   every token the pattern matched:
           27  STRATA_USE_HIP
           26  HIP
           18  ROCm
           10  hip_split_attend
            6  hip_value_split
            6  hip_prefill_gemm
            5  amdgpu
            5  STRATA_HIP_VALUE_SPLIT
            5  AMD
            4  __HIPCC__
            4  STRATA_HIP_SPLIT_ATTEND
            3  hip_value_split_logged_
            3  STRATA_HIP_PREFILL_FP32
            3  RDNA4
            2  hipStream_t
            2  hipHostMallocCoherent
            2  hipHostMalloc
            2  hipBLAS
            2  RDNA3
            1  hip_value_split_policy
            1  hip_compat
            1  hipStreamQuery
            1  hipMemUnmap
            1  hipLaunchKernel
            1  hipHostMallocPortable
            1  hipHostMallocMapped
            1  hipBLASLt
            1  gfx1010
            1  amdhip64_7
            1  ROCR_VISIBLE_DEVICES
            1  RDNA
            1  HIP_VISIBLE_DEVICES
            1  HIP_HOST_COHERENT
            1  GGML_USE_HIP
[3]   bands: case-insensitive hip|rocm|amd|rdna|gfx[0-9] = 126 | strict __HIP|__HIPCC__|ROCM|ROCR|gfx[0-9]|hip[A-Z]|HSA_ = 17
[3]   bands: word-boundary \bhip|\brocm|\bamd|\brdna|gfx[0-9] (-i) = 87 | with the fully bounded \bamd\b instead of \bamd = 83
[3] CUDA-only constructs among the added lines = 789
[4] conflict hunks a merge would raise, default conflict style:
           8  engine.cpp
           3  main.cpp
           2  mmq.cu
           2  engine.hpp
           1  cpu_experts.cpp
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

One line of the paste is dated by design — `[5] upstream refs`, the `git ls-remote` count, which moves with the
calendar. Every other line is a function of the two commits pinned at the top of the script.