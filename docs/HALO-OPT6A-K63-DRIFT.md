# k=63 greedy drift on `short_mixed_T1`: root cause and verdict (id:22731f)

**Scope.** `halo-opt-6a` (`f40c391`, branch `halo-opt6a` @ `0a1fb9d`, max-T cap `9a2ba65`) diverged from the
ABBA baseline `rc-a0` (`f7f106a`) on `short_mixed_T1` (`T=0`, `top_k=1`, `prompt_n=2903`, 128 tokens) at
generated token index 63: `c859995538e2…` (baseline) vs `5945fb5ad317…` (opt6a), each deterministic across
every round ever run. Deferred from `v0.5.0` by operator decision (id:79896f, 2026-12-20) instead of
relaxing the `T=0` parity gate; this card re-admits it on a verified logit-margin proof.

## Established facts (prior receipts, re-verified 2026-12-24)

| Fact | Evidence |
|---|---|
| Culprit is `f40c391` alone | exclusive-window bisect 2026-12-19 (manager cold-reviewed): `rc-a0 → f40c391 → +radar-2a → +radar-3a`, hash flips exactly at `f40c391`; `v050-final` (radar-2a/3a + opt6/6c/5a/5b, no opt6a) is bit-exact `c859995538e2` |
| Deterministic, not flaky | every arm `sha256_out` identical across 4 ABBA rounds x 2 windows (abba_a/b/c + confirm) plus this card's windows #1/#2 |
| First divergence `k=63` | tokens 0..62 identical; at `k=63` baseline emits tok `681` (`'`, basic statistics…`), opt6a emits tok `8` (` and basic Python/Pandas…`); both continuations 100 % coherent (`rep_ratio` 0.125 each) |
| Band matches the mechanism | drift only where opt6a changes routing: `T = 64..4095`; `medium_16k` (15 797) and `deep_context` (61 756) — above the `STRATA_PF_Q8_INLINE_MAX_T = 4096` cap and outside the WMMA-GEMM gate — are bit-exact vs baseline |
| Cap confirmed | `confirm_q8_inline_cap_u4_rounds4.json` (4 rounds): `medium_16k_T1` `0ff9afcb934e`, `deep_context_T1` `019ebf439d5f` bit-exact vs `rc-a0`; short-prompt win retained (`+4.7 %` pp at `T=2903`) |

## Mechanism

`halo-opt-6a` splits `STRATA_PF_GEMM_MIN_T` (default 64, the WMMA kernel floor) out of
`STRATA_PF_SWITCH_MIN_T` (4096). For every dense projection in the `T = 64..4095` band the engine now uses
the RDNA3.5 WMMA kernels (`strata_pf_gemm_f16`, inline-Q8 `strata_pf_gemm_q8f16`) where the baseline used
`hipBLASLt` (tuned) / rocBLAS. Different FP32 accumulation order in the projections is a **deliberate
bit change** (the commit message says so: "the first deliberate bit-changing entries there"); tiny logit
deltas from token 0 drift the greedy path until the first near-tie flips — `k=63` on this workload. The
`hip_prefill_q8_inline_parity` test only claims inline == scratch (both WMMA), never == hipBLASLt, so
nothing in the pre-existing suite was violated.

## Proof (this card; exclusive window `halo-22731f-opt6a`, run_jig receipt sha256 `222b4c79…`)

1. **Routing isolation (decisive).** Candidate build (`halo-opt6a-readmit-22731f` @ `4b9516a` = rc-v051
   base + opt6a `0a1fb9d` + cap `9a2ba65`) with one env var — `STRATA_PF_GEMM_MIN_T=4096`, closing the
   band and restoring baseline routing — reproduces the baseline hash **bit-exact**
   (`c859995538e231beb10950f67ea1ec333b53f748c740b8d1a0a0855295914c0b`); candidate default reproduces
   `5945fb5ad317…`. Same binary, one switch, hash flips: the drift is the WMMA-vs-hipBLASLt routing
   change at `T = 64..4095` and nothing else deviates at `T=2903`. (Gate-out:
   `~/scratch/22731f/gate-out/cfg_22731f_target/phase1-summary.json`; the planted-flip negative control
   was refused naming the hash invariant, `neg_control_exit=1`.)
2. **Teacher-forced fork reproduction.** `docs/CORRECTNESS-PLAN.md` 3.4 recipe: serve each arm with
   `STRATA_LOGPOS` (+`STRATA_LOGPOS_TOPK=20`), `--short-read 4096` and `--prompt-cache 0`, with the
   hold-still pins (`STRATA_ROUTE_TAIL_SKIP=0`, `STRATA_PREFILL_CPU_SHARE=0`, `STRATA_IQ_MT_MIN=1`).
   `--short-read >=` sequence length forces the whole forced read (prompt + `tok0..t62` + the *other*
   arm's fork token) through the verify windows (`kVerifyMaxT = 8 < 64` WMMA floor), so the measured
   distribution is opt6a-routing-invariant and both arms certify the same clean fork (probe-sanity:
   cross-arm fork-row max `|Δlogp|` = 0.000000000 nats, bar `1e-6`). Results per arm (identical, as the
   invariant requires):
   * chain `k = 0..62`: 63/63 forced tokens reproduced as argmax on both arms, zero near-tie flips;
     median top2 margin along the chain = 3.1813 nats — the shared prefix is a comfortable-margin path;
   * fork row (pos `prompt_n+62`, 2966 logpos rows/arm): `logp(681) = -0.632663`, `logp(8) = -0.779658`;
     margin = **0.146995 nats** (loser/winner probability ratio 0.8633), 21.6x tighter than the chain
     median — an atypical near-tie of exactly the kind deterministic FP routing noise flips at `T=0`;
   * honest scope note: the window path *cannot* reproduce the free-run fork itself (its argmax is `681`
     on both arms by construction); reproducing the flip is invariant 1 of the phase-1 env-var isolation.
     The margin probe's job is to certify the split point is a verified near-tie, not a gross behavioural
     change, and the fork row lists both rivals inside the top-K.

## Verdict

**Re-admit.** The `k=63` drift is fully explained and bounded: a deliberate WMMA-vs-hipBLASLt routing
change confined to `T = 64..4095` (bit-exact outside the band, cap `STRATA_PF_Q8_INLINE_MAX_T = 4096
confirmed 4/4), isolated to one env-var flip on the same binary, and landing on a 0.147-nat near-tie
after 63 bit-identical high-confidence tokens. Both continuations are coherent; no invariant of the
existing suite is violated. `T=0` bitwise parity gates stay intact for routing-invariant code — this is
the documented, measured exception the card asked to either bit-match or margin-prove, and it passes the
margin branch. Merged into `rc-v051` with the cap included (id:22731f).
