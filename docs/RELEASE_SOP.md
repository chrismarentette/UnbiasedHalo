# Unbiased Halo Release SOP

Four-step checklist for every tagged release (`vX.Y.Z`): Must satisfy [docs/REPORTING_ETHIC.md](REPORTING_ETHIC.md) (parity classes, controlled baselines, Section 4 artifact schema) and the build-boundary checkpoint protocol in [docs/CHECKPOINT_GATE.md](CHECKPOINT_GATE.md) (`tools/checkpoint_gate.py`, `node3` build cap, ctmar 2026-12-28 low-improvement-floor policy).

1. **Archive sanitized gate artifacts (`bench/results/`):**
   - Export verified benchmark and parity summary JSONs into `bench/results/` (strip all hostnames, LAN IPs, local usernames, and local filesystem prefixes).
   - Record exact hardware, ROCm/HIP version, quant, context length, KV precision, and baseline comparison commands.

2. **Sync `README.md` and `CHANGELOG.md`:**
   - Update `CHANGELOG.md` with release highlights, verified gate metrics, and known caveats.
   - Update `README.md` **Measured Benchmarks** only with numbers traceable to a committed `bench/results/*.json` artifact and release tag.
   - Keep `README.md` Markdown tables compact for GitHub's standard `~900px` column (`<= 6` columns, short numeric cells; move baseline narrative and notes to bullet items below the table so columns do not clip horizontally).

3. **Run freshness, sanitization, and binary gates:**
   - Run `python3 tools/check_doc_citations.py .` (validates `path:line` citations and documented `STRATA_*` / `IK2_*` environment variables).
   - Scan `README.md`, `CHANGELOG.md`, `docs/`, and `bench/results/` to confirm zero local hostnames, LAN IPs, or usernames.
   - Verify `PORTABLE=1` builds with `tools/check_isa_guard.py`, `0` new `.hip_fatbin` spills (`llvm-objcopy` and `llvm-readelf --notes`), `make test`, `ctest`, and AMD audit checks (`tools/amd_audit/check_row33_basis.py`, `tools/amd_audit/check_wave32_tripwire.py`, `tools/check_win_shim_guard.py`, `tools/test_source_nul_bytes.py`).

4. **Tag, stage, and publish:**
   - Fast-forward merge to `main`, create annotated tag `vX.Y.Z`, push `main` and tag, stage `PORTABLE=1` binaries, and publish the GitHub Release.
