# rc-v051 integration plan (id:dd4e18, opened 2026-12-22)

Branch `rc-v051` is cut from `main` (post-v0.5.0, includes the `3f7f31` exclusive-window
outputs: dsv41 flag flip + minja `dict()` heal). This file is the integration order for
the v0.5.1 release window. Taskq refs are live holds — read the board, not this file,
for current card state.

## Integration order

1. **LANDED — stream-close contract (id:9d391f).** `halo-fix-9d391f` @ `bec4ded`
   merged into `rc-v051` (first content). Engine always emits `finish_reason` or an
   explicit SSE error event on stream teardown; teardown suite + `run_jig` receipt
   (verifier sha `67b83d82`) were cold-verified on `bec4ded`; the merge re-runs the
   battery at the `rc-v051` HEAD binary (llama.cpp pin moved in `f6f9165`, so the
   front end is rebuilt and the teardown/e2e battery replayed — receipt in the card
   note for id:dd4e18).
2. **id:b849be — elastic KV grow (`--kv-grow`).** Branch `kvgrow-post-v050-b849be`
   @ `605c918` (banner restore + fresh-VRAM preference + zeroed-chunk tracking on the
   `fix/kvgrow-1f7784` base). Merge into `rc-v051` only after the card closes with the
   exact `deep_context_T0_256` parity + kv-off banner gate. MTP targets from the
   A100 ground truth (id:0751ce) are recorded on the card, not here.
3. **LANDED — id:22731f — opt6a fast prefill re-admit.** Branches `halo-opt6a` @
   `0a1fb9d` plus the max-T cap `9a2ba65` (`STRATA_PF_Q8_INLINE_MAX_T`, default 4096)
   merged as `halo-opt6a-readmit-22731f`. Gate: exclusive-window `run_jig` PASS —
   env-var routing isolation (candidate with `STRATA_PF_GEMM_MIN_T=4096` reproduces the
   baseline hash bit-exact) + teacher-forced `STRATA_LOGPOS` margin probe showing the
   k=63 split lands on a 0.147-nat near-tie after 63 bit-identical tokens; cap parity
   confirmed 4/4 bit-exact outside the band. Finding: `docs/HALO-OPT6A-K63-DRIFT.md`.
4. **operator-scheduled — dsv41 default + dspark drafter.** The flag flip and lane wiring
   already sit on `main` (window id:3f7f31 closed 2026-12-22); the remaining v0.5.1
   decision is whether the default serve lane switches to DeepSeek-V4.1. That is an
   operator call for the release window — parity/swap receipts are archived; nothing
   to merge until the operator says which default ships.
5. **Gain-avenue sweep cards (engine-exploration ethics header).** Filed from the
   fresh audit on id:dd4e18 (launch-gap profiler landing, QSA decode waves beyond D4,
   spill re-sweep at rc-v051, KV bias-correction cross-pollination). Each lands
   independently as it closes with ABBA/bit-exact receipts; falsified arms stay on
   their cards and ship nothing.

## Release cut

`v0.5.1-rc.1` is tagged from the `rc-v051` tip once every wanted card above has closed;
tags are immutable, publishing stays operator-gated per repo policy (local-only repo).
CHANGELOG/README sync happens at release per the v0.5.0 SOP.

## Gate floor for every merge into this branch

`tools/check_doc_citations.py` rc=0 in the merged tree; stream teardown battery green
at the tip after any front-end-affecting change; zero new `.hip_fatbin` spills for
kernel-touching cards (capture/diff jig); sanitization (no hostnames, home paths, or
LAN addresses in repo files).
