# Feasibility Note: Asymmetric Looping (`T_prefill=1, T_decode=2`) on Looped Qwen3.8-Flash-Next

## Context

In `v0.4.1` on Radeon 8060S (Strix Halo, `gfx1151`), `T=2` looped inference delivers `+85.9%..92.3%` MTP draft acceptance and `44.5–45.2 tok/s` decode (`66k` context), while cold prefill incurs an ~`1.65x` latency tax (`112.95s` vs `68.10s` at `99k` tokens) because `T=2` executes 64 effective layers instead of 48.

A natural question is whether `T_prefill=1` (48 layers) paired with `T_decode=2` (64 layers) can eliminate the cold-prefill tax while preserving `T=2` decode quality and speed.

## Architectural & Checkpoint Constraints

1. **KV / Recurrent State Distribution Shift (`core=[16, 32)` + `coda=[32, 40)`):**
   - Under `T=1`, layers `[16, 32)` write single-pass K/V and GDN recurrent states without the WorkspaceEntry, CrossPassMixer, `pass_idx=0/1` LoRAs, or coda LoRAs `[32, 40)`.
   - Under `T=2`, the model consumes K/V and GDN states produced by **two** passes of `[16, 32)` (pass 0 base + pass 1 LoRA/mixer/workspace-entry state) plus coda LoRAs `[32, 40)`.
   - Furthermore, the engine stores separate GDN/QSA state slots for pass 0 (`layer_lo..layer_hi`) and pass 1 (`loop_extra_gdn_slots` / `loop_extra_qsa_slots`). If prefill runs at `T=1`, the pass-1 recurrent state slots `[layer_16..31, pass=1]` remain **zero-initialized** at the boundary to decode!

2. **Without Bridge Fine-Tuning (`LoopBridge`):**
   - Zero-shot `T_prefill=1 -> T_decode=2` leaves pass-1 K/V and GDN states unpopulated for all `N_prompt` prefix tokens and mismatches QSA attention keys/values across all `[16, 32)` core layers during decode.
   - Prefix-cache / `ConversationCache` reuse becomes non-transitive: a `T=1` checkpoint cannot safely seed a `T=2` continuation without either regenerating the pass-1 core K/V+GDN or accepting degraded/corrupted attention over the prompt.

3. **Viable Path If Pursued Later (`LoopBridge` / Selective Core Re-Pass):**
   - **Option A (Checkpoint-aligned `LoopBridge` training):** Train a small projection or LoRA bridge (`T_prefill=1` K/V/GDN -> `T=2` decode slots) on long-context trajectories, plus calibrate coda LoRAs `[32, 40)` for mixed `T=1` prompt + `T=2` decode states.
   - **Option B (Hybrid / Partial-Suffix Re-Loop):** Run `T=1` on the cold prefix except the final `W` tokens (e.g., last 256–512 tokens) or keep `T_prefill=2` for cold prefixes and use per-request `loop_passes=1|2|3` (`v0.4.2`) to route short/triage turns to `T=1` (`68s` cold / `56 tok/s` decode) and high-difficulty reasoning/review turns to `T=2` (`45 tok/s` decode).

## Verdict

**Not viable zero-shot without bridge training.** Because `T=1` leaves pass-1 K/V and GDN states uncomputed and introduces a distribution shift in layers `[16, 40)`, zero-shot `T_prefill=1, T_decode=2` is unsafe for `ConvCache` coherence and logit parity.

For `v0.4.2`, **per-request `GEN loop_passes=1|2|3` with isolated `ConvCache` / `RESUME` keys** is the clean production solution: clients pay `T=1` cost on routine turns and opt into `T=2`/`T=3` on demand without model reload penalties, while `T_prefill=1, T_decode=2` remains parked until an explicit `LoopBridge`-trained adapter checkpoint exists.
