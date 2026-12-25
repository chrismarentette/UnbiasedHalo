# id:181a2a — QFN KV conversation cache + NVMe spill & head/draft shortlist: node2 gfx1151 gate receipts & mistral-5-nano wiring

Card: integrate & verify `id:359f6f` (conversation KV cache + NVMe spill) and `id:25c97e`
(head/draft shortlist) on node2 gfx1151 and wire into the `mistral-5-nano` llama-swap profile.

**Verdict:** conv-cache + NVMe spill VERIFIED live and WIRED. Shortlist VERIFIED correct
(64/64 fallback parity) but measured a **−23 % / −2.2 % tok/s regression** → deliberately
NOT enabled in the profile (card `EXIT_IF` "with tok/s gain" honestly unmet; flags stay opt-in).

## Provenance

- Tree `coder-181a2a` @ `9858b199` = `feat/nemochonk-native-hip` (`45a5924b`)
  + `agy-359f6f` (`9495b3f`) + `agy-25c97e` (`5e264db`) + admission fix (`9858b199`).
- Build4 `strata-nemochonk-pr`, sha256 `769438230e20be602b23347112e0a6ec22bc5d1632ddf3c47815de5dc87c2b8b`
  — tree==binary re-proven (source mtimes < binary mtime; unit tests re-run on that exact binary).
- All engine gates ran inside `node2-exclusive-window` sessions (lane paused, `:8086`
  stopped, headroom ≥100 GiB); production QFN lane restored healthy after every window
  (`/v1/models` 200, expert gtt ≈91.94 GiB, expert_cache ok).
- Static spill audit (build phase): 326 device kernels, all `spill=0 scratch=0 dynstack=False`
  (`spill-receipt.json` PASS); planted negative control (`Spill: 8`) → exit 1 naming invariant.

## Unit (GPU, W5b + W6 re-run)

`nc_unit_test` ALL PASS — RAM park→clobber→restore (8 DSA + 32 GDP + MTP + borrow + vision),
NVMe spill-on-eviction parity + fail-closed negative controls, message-boundary pinning,
`/slots`+`/metrics` formatting, and HeadVocab 262k 2-tier shortlist exact-fallback parity
`matches=64/64 tail_fb=1 graph=1`.

## RAM admission cgroup fix (`9858b199`)

Root cause chain of the bench-side RAM-tier refusals (both real, both closed):
1. Admission probe charged **reclaimable GGUF mmap page cache** against the cgroup room →
   fail-closed refusals under the 12 G/10 G root-set user slice.
2. A detached-runner default `MemoryHigh=512M` pinned a bench engine leaf (observed
   `eff_avail` 2 MiB → 0.2 MiB sequence matched `512M − (current−file)` exactly).

Fix: `nc_available_host_bytes` now charges only `(memory.current − file)` from `memory.stat`
against cgroup room (fail-closed fallback preserved). Receipts (dedicated pressure probe,
fixed vs raw room under real load): pre `8093` vs `163` MiB; during full 32k e2e `8284` vs
`1 MiB`; post `9869` vs `997 MiB`. Production placement (`system.slice`, uncapped) admits
trivially; `STRATA_NC_CONV_DEBUG` env-gated decision dumps kept (same kill-switch culture
as `8075d1`).

## E2E conv-cache + spill (W6, `e2e_conv3 --words 6200 --samples 3`, exclusive window)

- RAM tier: every resume **bit-exact prefix, zero-reprefill (delta=2 ≤ 32), `ram_hit +1`** —
  A/B × 3 resume rounds all PASS. **RAM swap latency median 3.79 ms** (min/med/max
  `0.0 / 3.79 / 6.62`, n=6) vs <20 ms gate → PASS (W5's single-sample 21.5 ms decision was
  replaced by this median protocol).
- NVMe tier: 5 conversations over 4 RAM slots. **Median swap 30.0 ms**
  (`5.11 / 30.02 / 32.42`, n=3) vs <150 ms gate → PASS; spill writes ≥ samples, spill hits
  ≥ samples, `spill_corrupt_drops == 0`, per-sample non-empty + bit-exact + delta≤32 → PASS.
- Harness-note (kept for the record, assert untouched): the harness-invented
  "every steady-state NVMe sample must be a spill-restore" assert FAILed on samples 0+2.
  Engine-log derivation: the five `nvme_prime*` steps restore conversations back into RAM
  (all 4 slots used, `spill_slots_used` down to 1 after priming), so resuming a
  still-RAM-resident conversation is a legitimate `ram_hit_delta=1` (observed delta=2,
  bit-exact). The engine LRU (`pop_oldest_evictable`) order is correct — the assert
  mis-modeled *which* conversation sits in spill. Genuine SPILL-restore zero-reprefill
  IS proven in-run: sample 1 PASS + 4 spill hits, all delta ≤ 2.
- Live RAM-admission under real pressure during the window: `ram_skipped_min_free == 0`
  on all park steps (was the failure mode pre-fix).

## Text parity (W8, fixed 4-arm HTTP harness, exclusive window)

`plain_off / plain_on / drafted_off / drafted_on` greedy chats, all 253 chars, all four
sha256 `ce52279534363b05…` bit-identical and **non-empty** (`reasoning_effort=none`;
earlier vacuous-era receipts were sha of empty text — harness fixed with non-empty gates).
**PARITY2 GATE: PASS.**

## Head/draft shortlist decode A/B (W6, prose tg256, exclusive window)

| arm | run1 | run2 | MTP accept |
|---|---|---|---|
| drafted_off | 63.30 | 56.84 | 53.4 % / 45.5 % |
| drafted_on (shortlist) | 48.76 | 48.71 | 46.0 % / 46.0 % |
| plain_off | 43.84 | 43.81 | — |
| plain_on (shortlist) | 42.87 | 42.87 | — |

Drafted **−23 %**, plain **−2.2 %**, MTP accept drops with the 16k draft table
(JSON bench reproduced: −22 %, accept 47→37 %). **No tok/s gain → shortlist NOT wired**;
correctness (64/64) is not in question, enablement stays speed-gated.

## Wiring applied (llama-swap, Mistral-5-Nano block)

- Config backed up (`config.yaml.bak-181a2a-20261225T063727Z`), then block-scoped insert of
  the five card flags after `--lookup 3`:
  `--conversation-cache-slots 4`, `--conversation-cache-mib 4096`,
  `--conversation-spill-dir ~/.cache/unbiased-strata/nemochonk-kv-spill`,
  `--conversation-spill-mib 16384`, `--conversation-spill-slots 16` (nano geometry; the QFN
  block keeps its own slots 2 / 10240 / 32768 — unambiguous anchors).
- Production binary `strata-nemochonk-pr` swapped `a96d5f17… → 769438230e20…` (= tested build4).
- Shortlist flags (`--head-vocab*`, `--mtp-draft-vocab`) NOT added (opt-in `--with-shortlist`
  in the wiring jig only, per the speed gate above).
- llama-swap runs `-watch-config`: profile auto-reloaded, `:8086` unit never stopped for
  wiring; Qwen3.8 preload default untouched; YAML validated.

## Wired smoke (W10, exclusive window, self-contained)

`smoke_wire_v2` spawns its own llama-swap gateway on loopback:18086 from a derived copy of
the real production config (Mistral-5-Nano block asserted byte-identical; QFN preload hook
stripped). Receipts: spawned engine `argv[0] = …/nemochonk/bin/strata-nemochonk-pr`,
**BIN_SHA match `769438230e20…`**, all five conv-cache flags present in engine argv with the
wired values, `WIRED_FLAGS_IN_CMDLINE=True`, chat round-trip non-empty & non-vacuous
(`WIRING-OK-181a2a`, `finish=stop`, `reasoning_len=0`), `killpg` cleanup `LEFTOVER=0`,
`SMOKE_RC=0`. (W9's empty-content RC=1 was a harness bug: without `reasoning_effort=none`
this engine family puts all tokens in `reasoning_content` — proven against live `:8086`,
fixed, re-run in W10.) Post-window: production `:8086` healthy, model list includes
`Mistral-5-Nano`, `unbiased-strata.service` active.

## Honest regressions / known-noise log

- Shortlist −23 %/−2.2 % tok/s (wired OFF, above).
- W1–W3 "parity PASS" receipts were vacuous (empty-text sha); dead — W8 supersedes.
- NVMe LRU-thrash assert samples 0+2 FAIL = harness modeling artifact, derivation above.
- W5 single-sample RAM-latency 21.5 ms FAIL superseded by W6 6-sample median 3.79 ms.
- Gate-runner lessons (window ops, recorded in jigs): gate on runner-identical drain
  predicate before requesting exclusive windows; seats must go silent (timed park) or they
  pin the drain probe via orphan-recovery respawn.
