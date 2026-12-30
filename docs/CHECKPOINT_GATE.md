# Build-Boundary Checkpoint Gate Protocol

On-demand, daemon-free checkpoint enforcement for every `UnbiasedHalo` build, PR merge, and `node2` deploy/window boundary via [`tools/checkpoint_gate.py`](../tools/checkpoint_gate.py) (stdlib Python 3, fail-closed, deterministic JSON manifests).

This protocol is mandatory for `mgr-halo`, orchestrators, and worker agents.

## Policy: ctmar Perf-Gate & ROI Policy (2026-12-28)

1. **Low improvement floor (NO 5% minimum):** Any measurable improvement (`>= ~0.5%` / clearing measurement noise, default `--min-gain-pct 0.5`) that preserves stability and parity/veracity is classified `IMPROVEMENT`, recorded, and stackable. Do not reject or discard small verified gains behind an artificial 5% floor.
2. **Fresh-eyes re-audit:** Re-examine past optimized versions under the modern strict SOP and checkpoint gates (clean tree/pin, spill audits, T=0 canary parity, verified deltas).
3. **Defer technical avenues only:** Never permanently kill potential ROI. Park deferred items with clear re-open gates and evaluate Areas of Interest (AOIs) by time-vs-payoff.
4. **High ROI first:** Focus effort on the highest expected ROI first. Park failed explorations at the bottom of the barrel unless patch-mining reawakens them or ethics/focus changes.

## Policy: Output-Quality & Parity Gate (operator directive 2026-12-30)

Applies to every model/quant/engine go-live and promotion gate (including the Qwen4 `UD-Q4_K_XL` gate criteria from cards 869763 / cef5c5 and the follow-up a8a787 long prompt-path check):

1. **Cross-engine exact greedy token parity is INFORMATIONAL, never a standalone pass/fail gate.** Report it with the first divergence index and — when the result JSON carries it — the top-2 logprob margin at the divergence (and flag margins at or below the near-tie threshold, default `0.5` nats). A greedy-token divergence between different engines/kernels is expected from FP rounding and near-tie flips; it must not fail or block a gate by itself.
2. **Output quality is gated by KLD / top-1 non-degradation vs the baseline arm.** Candidate mean KLD must not exceed baseline mean KLD and candidate top-1 agreement must not drop below baseline top-1, overall and on every matching per-prompt/per-segment entry (strict defaults; no default relaxation). KLD/top-1 gates are never weakened or waived, and **no KLD-degrading option may be enabled by default** (the a8a787 long prompt-path KLD non-degradation requirement stays strict; `STRATA_*` option arms remain opt-in until their KLD gate passes).
3. **Same-engine determinism remains a hard requirement.** Repeated runs of the same engine with identical config must produce identical greedy tokens; missing determinism evidence fails closed.
4. **Gate evidence alignment (869763 / cef5c5):** the Qwen4 `UD-Q4_K_XL` gate passed prefill/decode perf + KLD `0.01977` / top-1 `95.90%`; its greedy `1/4` exact-token result failed only because of near-tie flips and is recorded as informational, not a quality failure. Perf gates (ABBA significance, no regression beyond policy) remain separate hard gates.

The host-side evaluator is [`tools/quality_gate.py`](../tools/quality_gate.py) (stdlib Python 3). It consumes existing result JSON schemas backward-compatibly (869763 `gate-summary.json` `kld`/`greedy_token_parity`, kld-greedy `kld_overall`, and new `quality`/`baseline`/`same_engine_determinism`/`cross_engine_greedy_parity` schemas):

```bash
python3 tools/quality_gate.py <candidate-results.json> --baseline <baseline-results.json> --out gate-report.json
python3 tools/quality_gate.py --selftest
python3 -m unittest tools.test_quality_gate -v
```

`tools/qwen35/q36_cmp_gate.py` follows the same split: cross-engine mismatches are informational (exit 0, reporting first divergence and margins when present); same-engine determinism (`--mode same-engine`, or `--mode auto` with identical non-empty engine metadata) fails on mismatch. `tools/qwen35/q36_batch_gate.py` keeps same-engine solo-vs-batch/waves/long determinism hard and treats `--golden` cross-engine comparison as informational. `bench/v060/PREREG-W1a.md`'s T=0 canary remains a same-engine prod-binary reproducibility check, not a cross-engine exact-token gate.

## Build-Cap Invariant (`node3`)

All C++ builds run capped on `node3` — never on `node1` (~14 GiB RAM) or live-serving `node2`:

```bash
systemd-run --user --scope -p MemoryMax=16G nice -n 19 <build-cmd> -j4
```

`tools/checkpoint_gate.py --mode cpu` enforces this directly:
- Refuses `--build-cmd` on `node1` or `node2`.
- On `node3`, enforces hard ceilings that cannot be bypassed via CLI flags: `--max-jobs <= 4`, `--memory-max <= 16G`, and `--nice >= 19`.
- Tokenizes `--build-cmd` with `shlex` (inspecting quoted tokens and shell subcommands), rejects unbounded or excessive `-j` / `--jobs` / `--parallel` flags and `CMAKE_BUILD_PARALLEL_LEVEL` / `MAKEFLAGS` above `--max-jobs` (in both process env and command text), and requires an explicit job cap (`<= --max-jobs`) on bare `cmake --build`, `ninja`, `make`, and `gmake` invocations.
- Wraps `--build-cmd` in `systemd-run --user --scope -p MemoryMax=16G nice -n 19` (mandatory on `node3`).

## Mode 1: CPU Build / Merge Boundary (`--mode cpu`)

Mandatory between every build or PR merge on `node3`:

```bash
python3 tools/checkpoint_gate.py --mode cpu \
  --repo-root . \
  --slug <short-slug> \
  --build-cmd "cmake --build build-hip -j4 --target strata" \
  --binary build-hip/bin/strata
```

What it enforces (fail-closed):
1. **Clean git tree & submodule pins:** Refuses to run on dirty worktrees, uninitialized (`-`) or drifted (`+`/`U`) submodules, or uncommitted submodule changes. Only new untracked `bench/checkpoints/<UTC>-<sha8>(-NN)?/manifest.json` outputs are ignored so back-to-back checkpoints work without intermediate commits; any tracked modification anywhere or any other untracked file fails closed. `--allow-dirty` permits dry-run inspection only and **always refuses to tag**.
2. **Capped build command (optional):** Runs `--build-cmd` **first** under the `node3` cap invariant above, then verifies `--binary` exists, hashes the post-build artifact, and runs ELF/post-build gates against the newly built binary (so clean builds and rebuilds always record the post-build SHA-256).
3. **Auto-detected repo gates** (disable with `--skip-auto-gates`):
   - `tools/check_switches.py <repo-root>`
   - `tools/check_doc_citations.py <repo-root>`
   - `fatbin_triage.py <binary> --require-clean <regex>` when `--binary` is supplied (checks `tools/fatbin_triage.py` or `tools/amd_audit/fatbin_triage.py`; default regex `.*`)
   - `final_parse_test` when `--final-parse-bin` is supplied or executable beside `--binary`
   - `frontend/tests/e2e.sh` when `--frontend-bin` is supplied (or `unbiased-strata` beside `--binary`) and the vocab GGUF exists
   - `ctest --test-dir <dir> --output-on-failure` when `--ctest-dir` is supplied
   - Any additional repeatable `--gate-cmd "name=cmd"` checks
4. **Immutable atomic manifest:** Writes `bench/checkpoints/<UTC>-<sha8>/manifest.json` via temp file + `fsync` + `os.replace` + directory `fsync` (mode `0444`, strict RFC 8259 JSON with `allow_nan=False`, self-verifying `manifest_sha256` digest) recording UTC timestamp, repo root, super/submodule SHAs, host, policy metadata, build-cap metadata, binary SHA-256s, gate exit codes/timings/log tails, and verdict. Never overwrites an existing manifest.
5. **Annotated local tag:** Creates `ckpt/<YYYYMMDD>-<slug>-<sha8>` **only** when every gate passes and neither `--dry-run`, `--allow-dirty`, nor `--no-tag` is set. Refuses to overwrite an existing tag.

Re-verify any stored manifest:

```bash
python3 tools/checkpoint_gate.py --verify-manifest bench/checkpoints/<UTC>-<sha8>/manifest.json
```

`--verify-manifest` checks strict RFC 8259 JSON, `manifest_sha256`, recorded binary SHA-256s, and verifies the recorded git tag is specifically an **annotated tag** (`git cat-file -t <tag> == "tag"`). If `--repo-root` is omitted for a custom `--manifest-dir`, it resolves the repo root from manifest metadata or `cwd`, failing closed if no git repository can be located.

## Mode 2: GPU Deploy / Window Boundary (`--mode gpu-boundary`)

Mandatory at every `node2` deploy/service-window boundary:

```bash
python3 tools/checkpoint_gate.py --mode gpu-boundary \
  --repo-root . \
  --slug <short-slug> \
  --binary /path/to/installed/strata \
  --candidate /path/to/new/strata \
  --prior-manifest bench/checkpoints/<prior>/manifest.json \
  --canary-cmd "/path/to/run_canary.sh" \
  --residency-floor-pct 95.0 \
  --min-gain-pct 0.5 \
  --max-regression-pct 1.0 \
  --backup-suffix .ckpt-bak
```

The `--canary-cmd` must emit a single JSON object on stdout:

```json
{
  "canary_sha256": "<hex>",
  "a_eff": 0.78,
  "ms_per_step": 19.8,
  "residency_pct": 98.5,
  "tps": 50.6
}
```

Sequence and fail-closed guarantees:
1. **Pre-swap validation (before touching any file):**
   - Validates `--backup-suffix` (non-empty, non-whitespace, no `/` / `\` / `..`, stays in `--binary`'s directory, and resolves distinctly from `--binary` and `--candidate`).
   - Refuses live swap when `--allow-dirty` is set without `--dry-run`.
   - Validates `--slug` / `--tag-prefix` and checks for git tag collisions **before** swapping `--binary`.
   - Validates `--prior-manifest` strictly: must have `mode == "gpu-boundary"`, `verdict == "PASS"`, valid `manifest_sha256`, non-empty hex `canary_sha256`, and finite positive baseline metrics (`tps > 0`, `ms_per_step > 0`).
   - Rejects empty or whitespace `--expected-canary-sha256` (never silently skips parity).
   - Validates all threshold flags (`--min-gain-pct`, `--max-regression-pct`, `--residency-floor-pct`) are finite numbers.
2. Pre-swap `fatbin_triage.py --require-clean` check on `--candidate` (when present; override with `--fatbin-tool` or skip explicitly with `--skip-fatbin`). Spill failure halts **before** touching `--binary`.
3. Saves an atomic, fsynced, SHA-256-verified rollback backup `<binary>.ckpt-bak` preserving original file mode, then atomically swaps `--candidate` into `--binary` (skipped on `--dry-run`). The entire post-swap window (canary execution, telemetry parsing/classification, manifest write, tag creation) runs inside a strict `try/except/finally` so even unhandled exceptions guarantee automatic rollback.
4. Runs `--canary-cmd` and evaluates hard RED gates:
   - Non-zero canary exit code or invalid/incomplete/non-RFC8259 JSON (rejects `NaN`, `Infinity`, `-Infinity`, and booleans/non-finite numeric fields; manifests are serialized with `allow_nan=False`)
   - Empty candidate `canary_sha256`, or T=0 `canary_sha256` mismatch against `--prior-manifest` (or `--expected-canary-sha256`)
   - `residency_pct` below `--residency-floor-pct` (when configured)
   - Measurable perf regression beyond `--max-regression-pct` (TPS drop `< -max_regression_pct` or `ms_per_step` rise `> +max_regression_pct`)
5. **Automatic rollback on ANY RED gate or unhandled post-swap exception:** Atomically restores `<binary>.ckpt-bak` to `--binary` preserving the original mode, re-hashes to confirm exact match with the pre-swap SHA-256, records `"rolled_back": true` and `"rollback_verified": true` in `manifest.json`, refuses to tag, and exits non-zero (`1`, or `3` if rollback verification itself fails).
6. **Low-improvement-floor classification (ctmar 2026-12-28):**
   - `IMPROVEMENT`: PASS with TPS delta `>= --min-gain-pct` (default `0.5%`, or `ms_per_step` delta `<= -min_gain_pct` when no baseline TPS exists)
   - `NEUTRAL`: PASS within the noise band
   - `BASELINE`: PASS with no prior telemetry baseline
   - `REGRESSION`: RED due to perf regression beyond `--max-regression-pct`
   - `FAIL`: RED due to parity, canary, spill, or residency gate failure

## Exit Codes

| Code | Meaning |
| --- | --- |
| `0` | `PASS` (all gates passed / manifest verified / selftest passed) |
| `1` | `FAIL` / `RED` gate verdict (or manifest integrity mismatch) |
| `2` | Setup / usage / environment error (missing input, invalid JSON, build-cap violation, tag collision) |
| `3` | Catastrophic rollback failure (post-swap restore failed or SHA-256 mismatch — stop and inspect immediately) |

## Verification

```bash
python3 tools/checkpoint_gate.py --selftest
python3 -m unittest tests/test_checkpoint_gate.py -v
python3 tools/quality_gate.py --selftest
python3 -m unittest tools.test_quality_gate -v
```

`tests/test_checkpoint_gate.py` runs strictly inside isolated temporary git repositories and covers happy paths plus planted-failure negative controls for dirty trees, drifted submodule pins, failing switch/doc gates, ELF spill failures (CPU and GPU-boundary), T=0 canary SHA-256 mismatch auto-rollback, `+0.6%` low-improvement-floor classification, `-3.0%` perf regression auto-rollback, residency floors, build-cap enforcement, and manifest tamper detection.
