# ExpertCache residency: `/props` fields, the opt-in degraded-cache floor, and the elastic-regrowth question

Filed from the 2026-12-19 Option A postmortem: under host memory pressure the production cache came up at
4187 slots of the 24576 `--expert-cache auto` had sized — silently. The shrink itself is deliberate (the
open-retry loop in `src/program/generate.cpp` trades cache size for a live engine, Issue #60); the failure was
that nothing on the HTTP surface said so, so every monitor that asked "is the brain healthy?" got a 200 and a
full-looking `/props`. The house probes now have a first-class field to ask about.

## What the engine publishes

The serve-start INFO line (the one the front end's `Engine::info()` collects before `READY`) carries two new
keys beside the existing `expert_slots` / `expert_slots_primary`:

| key | meaning |
|---|---|
| `expert_slots` | slots resident now, summed over every tier (unchanged; `expert_slots_primary` is card 0's) |
| `expert_slots_requested` | the slot count the cache was sized for — what `--expert-cache auto` computed or `--expert-cache N` was given — before any shrink - the native-pack per-layer/profile sizing clamp or the open-retry loop |
| `cache_degraded` | `1` when the primary cache ended up below that ask (the shrinks in the open-retry loop, or a reserve re-fit) |

Engines that predate the fields simply do not send them; nothing in the protocol changed otherwise.

## What `/props` answers

`GET /props` (the front end's, the port `llama-swap` proxies) adds three keys:

```json
{ "expert_slots": 24576, "expert_slots_requested": 24576, "cache_degraded": false }
```

* JSON `int` / `int` / `bool` — the exact shapes `strata-ctl.py`, `node2-uma-probe.py`, `stack-status.py` and
  `node2-exclusive-window.py` read natively and prefer over their journal fallbacks.
* All three are `null` when the engine never reported them, which keeps the probes' journal fallback working
  against an older engine instead of reporting a confident zero.
* `expert_slots` and `cache_degraded` track **live residency after a VRAM sizing**: once a `POST /v1/vram`
  has answered, a cache sitting below `expert_slots_full` reads `cache_degraded: true` and `expert_slots`
  reports the shrunken figure, so an elastic shrink cannot hide as "up full" either.

## The opt-in floor: `--fail-on-degraded-cache` / `--min-expert-slots`

Front-end flags (default OFF — nothing changes until production opts in):

```
--fail-on-degraded-cache       refuse to serve when the engine reports cache_degraded
--min-expert-slots N           refuse to serve with fewer than N expert slots resident (0 = off)
--cache-floor-cooldown-s N     pause before the refusal exits (default 60, max 3600)
```

The check runs once, after the engine's `READY` and before the front end reports itself ready. The verdict
logic is pure (`frontend/cache_floor.hpp`, pinned by `frontend/tests/cache_floor_test.cpp`):

* **Refusal is an orderly exit 75 (`EX_TEMPFAIL`)**, never an abort: the pending load is torn down the same
  way a shutdown does it, the log names the numbers ("the expert cache is degraded: 4187 slots resident of
  24576 requested"), and the exit code says *temporary*.
* **The cooldown is the crash-loop guard.** `llama-swap` restarts a failed managed process on the next
  request, and a unit with `Restart=on-failure` restarts on the exit — in both cases the retry costs a full
  model load, and under *sustained* pressure every retry degrades the same way. Waiting `--cache-floor-
  cooldown-s` seconds after the engine came up before exiting puts a floor under how often a 100 GB+ load can
  be attempted, so transient pressure retries with backoff (and each retry re-measures the free memory — that
  is the point) while a hard one degrades into spaced, logged refusals instead of a hot loop.
* **Unknown fails open.** An engine that reports no `expert_slots` cannot be judged: the front end warns
  ("the engine reported no expert_slots, so the requested cache floor cannot be judged") and serves. The
  floor exists to catch a *silent* degradation, not to lock an older binary out of starting.
* `cache_degraded` from the engine wins over the slot-vs-asked derivation when both exist; the derivation
  covers engines that gained only the two numbers.

Production enablement is an operator action, not part of this change: add the flags to the `unbiased-strata`
args in the `llama-swap` config only after the binary that knows them is deployed (an unknown flag before
that makes the front end usage-out, which is exactly the crash-loop this design avoids). A sensible
production line for `:8086` is `--fail-on-degraded-cache --min-expert-slots 20000` — the floor also catches
an explicit `--expert-cache N` engine where the ask itself was already too big, which never reads "degraded".

## Should the `/v1/vram` elastic path regrow the ExpertCache by itself? — No (for now)

`halo-opt-5b`'s `POST /v1/vram` already *can* regrow: the `VRAM` control command in `src/program/generate.cpp`
maps cached segments again towards `expert_slots_full` whenever the asked reserve leaves more free than it
needs, refilling each slot (or the layer's most-routed missing expert) and re-uploading residency. What it
deliberately never does is move on its own — the design comment says "Never on its own: only this command
moves it". Re-examining that under the residency fields this card adds:

1. **The regrow is not free at request time.** Each grow reads expert blobs from host memory and queues GPU
   copies (`fill_slot_queued`, the #1237 stage-buffer accounting). An automatic regrow policy would inject
   that IO/Copy burst into whatever turn follows the memory freeing — the exact traffic the operator shrank
   the cache to protect when they asked for free VRAM in the first place.
2. **The mapping budget argues against churn.** The HIP VMM port measured a hard cap of roughly 1018 live
   mappings per process on this driver; a shrink/regrow cycle consumes churn headroom (unlimited in cycles,
   but each state change is driver work) for a benefit the operator can request explicitly when they know
   the other program is done.
3. **Residency changes are a behavioral surface.** Expert residency affects which experts decode on GPU vs
   CPU (float-order rounding near ties — the kv-grow fix proved residency shifts move T=0 outputs), so a
   policy that changes residency without an explicit operator action adds a second source of nondeterminism
   beside the one `--vram-elastic` already made explicit.
4. **The observability gap is now closed.** The original argument for auto-regrowth was that nothing could
   see a cache stuck below full. With `/props` carrying `expert_slots` vs `expert_slots_requested` (and the
   live post-VRAM figures), the house probes can *tell* an operator, which is where the decision belongs.

**Recommendation:** keep growth explicit (`POST /v1/vram {"reserve_mib": <the start reserve>` restores the
boot-time sizing; a bare `VRAM` command means the same). If real operation shows operators routinely forget,
the acceptable shape of a future auto-regrow is: between requests only, hysteresis (free above the ask plus a
margin for minutes, not at the instant it crosses), a rate limit of one grow per long window, and only up to
what `expert_slots_requested` was at boot — plus `/props` exposing the policy state so it can never go silent.
That is a card of its own; nothing here blocks it.

## Tests that pin this

* `frontend/tests/cache_floor_test.cpp` — the verdict table (unit, no GPU).
* `frontend/tests/e2e.sh` (ExpertCache residency section) — `/props` carries the typed fields; null when the
  engine never reported them; a degraded load still serves while the floor is off (opt-in); with
  `--fail-on-degraded-cache` it exits 75 naming the numbers after the cooldown; `--min-expert-slots` refuses
  a full-but-small cache; an unreporting engine with the flag on serves with the warning (fail-open).
