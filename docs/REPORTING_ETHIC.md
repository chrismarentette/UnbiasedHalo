# Evaluation & Reporting Ethic (`UnbiasedHalo`)

> **Core Principle:** Every performance or quality claim in this repository is a falsifiable hypothesis, not a marketing headline. If a number cannot be traced to a committed artifact, an exact hardware/software configuration, and a verifier that has been proven to fail on a broken control, it does not belong in `README.md` or release notes.

---

## 1. Non-Negotiable Reporting Rules

1. **Separate Parity Classes Explicitly**
Never conflate internal kernel consistency with reference-weight fidelity or lossy compression. Every evaluation must label which class it is measuring:
* **Class 1 — Deterministic Kernel Parity:** Same weights, same math, different execution path (e.g., HIP Graph vs. Direct, Flash vs. Split-K). Expected: `max_abs ≈ 0` or benign FMA-order noise (`KL < 1e-3`).
* **Class 2 — Quantization / Precision Delta:** Lower-precision weights or KV cache vs. a higher-precision reference (`fp16`/`bf16` or lossless reference).
* **Class 3 — Intentionally Lossy Approximation:** Compression, eviction, or pooling (e.g., Hybrid `5,23` PHOTON `B=4`). Must always be opt-in (`default=0`) until it clears both speed and behavioral-loss gates.


2. **No Spliced Baselines or Uncontrolled Comparisons**
* Never copy upstream/vendor quality scores (e.g., vendor SWE-bench or PPL tables) into local throughput tables measured on modified quants, grafted tables, or different engines.


* Never enable a new cache policy, kernel flag, or prefill setting on the candidate without re-running the baseline under the same control.


* Lock one axis at a time: freeze the harness when comparing models/quants; freeze the model and quant when comparing engine paths or harnesses.




3. **Never Trust a Verifier You Haven't Seen Fail**
* Custom parity scripts, probes, and binary tripwires must be validated against a **negative control** (a known-bad config, corrupted tensor, or inverted invariant) proving they actually exit non-zero when the invariant breaks.


* Report raw counts and denominators (`54/64`, `n=6`, `infra_errors=0`) alongside percentages. Exclude timeouts/OOMs from accuracy denominators and report them explicitly so a crashed run never masquerades as a `0%` error rate.




4. **Publish Negative Results**
* Features tested and rejected (e.g., regressions on `gfx1151`'s 32 MB MALL/SLC, register-spill failures, or lossy paths that fail KLD/reasoning gates) are archived in `docs/ENGINEERING_NOTES.md` with the same rigor as wins.





---

## 2. Honest Assumptions & Caveats

Every published report in `UnbiasedHalo` operates under the following declared constraints—readers should treat any extrapolation outside them as untested:

* **Quantized Baseline Caveat:** Comparing `IK2_PHOTON_523=1` against `0` on `UD-Q4_K_XL` + `E4M3` FP8 KV measures *incremental* compression drift on top of an already quantized model, not total distance from full-precision `BF16`/`FP16` weights.
* **Single-Hardware & UMA Specificity:** Measurements are taken on a single target class (AMD Strix Halo `gfx1151`, 128 GB UMA, Linux ROCm/HIP). Memory-bandwidth ceilings, cache-hierarchy effects (32 MB MALL vs. discrete 80 MB L3), and unified-memory page-cache dynamics do not generalize linearly to discrete VRAM GPUs or Windows WDDM.
* **Thermal, Power & Page-Cache Controls:** Throughput on Strix Halo shifts measurably between `balanced` and `performance` power profiles (7–20% on prefill) and on cold vs. warm OS page caches. All timed benchmarks require an exclusive GPU window, declared power profile, and mandatory warm-up pass (or explicit cold-start labeling).


* **Architecture-Bound Optimizations:** Techniques such as Hybrid `5,23` PHOTON exploit `Inkling-2-Mini`'s specific 3× looped core (`L11`/`L17` vs. exact `L5`/`L23`). Results do not automatically transfer to standard Transformers or hybrid linear-attention MoEs (`Qwen3.8-Flash-Next`) without independent re-validation.
* **Deterministic (`temp=0`) Horizon Limits:** Short greedy matches (`64` tokens) are smoke tests, not equivalence proofs. Tiny logit shifts (`mean KL ~1e-4`–`1e-2`) still produce occasional near-tie token flips over multi-thousand-token generations. Cross-engine exact greedy token parity is therefore informational only (report first divergence index + top-2 logprob margin when available); output-quality gates are KLD/top-1 non-degradation vs the baseline arm plus near-tie margin reporting, and same-engine determinism (identical config repeated) remains a hard requirement (see `docs/CHECKPOINT_GATE.md`).

---

## 3. Strengths & Weaknesses of Our Testing & Reporting

| Dimension | Strengths (What Our Gates Actually Catch) | Weaknesses & Blind Spots (What Can Still Slip Through) |
| --- | --- | --- |
| **Numerical & Kernel Integrity** | Binary `.hip_fatbin` `0`-new-spill checks, ISA/Wave32 tripwires, double-precision host references, and `IK2_PHOTON_DEBUG=1` saturation telemetry catch silent clipping, wraparound bugs, and register spills before GPU runs.

 | Unit tests verify that the kernel computes the intended formula, not whether the approximation itself harms downstream model intelligence. |
| **Distribution Fidelity** | Teacher-forced KLD and top-1 agreement across `16k → 256k` expose long-context probability drift that short-context perplexity (`PPL4.5K`) and `5-NIAH` completely hide. | `strata-ik2` currently uses `bench/inkling/parity.py` rather than `tools/quant_quality.py`'s unified 5-segment TSV pipeline; KLD is measured against `fp8` KV, not `fp16` ground truth. |
| **Behavioral & Reasoning Quality** | Paired `64k` `C → W` probes (Surgical Diff + Missing-Key Abstention) track both logic regressions (`Correct → Wrong` flips) and `<think>` token bloat that can erase raw `tok/s` gains. | Small sample size (`n=6` prompts) lacks statistical power and confidence intervals; synthetic log haystacks are cleaner than messy multi-turn agent trajectories. |
| **Speculative & System Health** | Tracking `--draft` MTP acceptance % across `16k → 256k` acts as a live, zero-cost canary for target distribution drift; exclusive-GPU ABBA runs control thermal and UMA noise. | Short draft windows (`<100` tokens) have high acceptance variance; `B=1` single-stream testing does not capture multi-slot concurrent batching behavior. |
| **KV Compression Pitfalls** | Hybrid `5,23` protects entry/exit lexical anchors (`L5`, `L23`), and `C → W` abstention tests probe whether compressed context induces hallucination. | Recent 2026 KV-compression research (*The Pitfalls of KV Cache Compression*, Chen et al., ACL 2026) shows compression can cause non-uniform "selective amnesia"—disproportionately degrading system prompts and multi-instruction adherence even when retrieval passes. Our current gates do not yet include a multi-instruction / system-prompt retention stress test at `64k+`. |

---

## 4. Minimum Reproducible Artifact Standard

Aligned with 2026 LLM evaluation reporting norms (such as *ReproEvalCard*, ACL 2026, which found randomness controls and intermediate execution traces missing in over 70% of published LLM pipeline evaluations), every benchmark row published in `README.md` or release notes must link to a sanitized JSON artifact in `bench/results/` containing:

1. **System Identity:** Exact git commit hash, engine binary target (`strata` / `strata-ik2`), model filename + SHA-256 + quantization, drafter file (if any), ROCm/HIP version, OS kernel, and hardware power profile.


2. **Execution & Randomness Controls:** Exact CLI flags, environment variables (`IK2_PHOTON_523`, `IK2_KV`, `STRATA_PF_FUSED`, etc.), context length, `temp`, `top_p`, seed, and warm-up procedure.


3. **Full Metric Payload (No Cherry-Picked Means):** Medians with `[min..max]` spread across runs, exact pass/fail fractions (`k/n`), `infra_errors` count, `<think>` vs. visible answer token counts, and MTP acceptance denominators.


4. **Traceability:** Prompt manifest/template hash (or salted seed hash) and raw failure traces for any `C → W` flip so third parties can inspect whether a failure was a **Model**, **Engine/Compression**, or **Grader** fault.


5. **Privacy Hygiene:** Strip hostnames, LAN IPs, local usernames, and personal paths before committing to `bench/results/`.



---

## 5. How to Contest, Audit, or Invalidate Our Claims

This repository welcomes external challenges. Any contributor or user can contest a published metric by opening an issue tagged **`disputed-metric`** with:

* The exact `bench/results/<artifact>.json` and commit hash being challenged.
* A reproduction command + environment dump (hardware, ROCm version, power profile, model SHA-256).
* Either a **replication discrepancy** (`>5%` throughput delta or `>2×` KLD delta under matched controls) or a **counterexample task** demonstrating a `C → W` failure, selective amnesia, or silent numerical saturation missed by our current suite.

**Commitment:** Confirmed discrepancies are never silently edited out. They trigger either (a) a documented erratum and threshold tightening in `docs/ENGINEERING_NOTES.md`, or (b) reverting/gating the feature behind an explicit experimental warning until fixed.

---

## 6. Planned Methodological & Documentation Improvements

To close the weaknesses listed in Section 3, the following upgrades are tracked as first-class engineering work:

1. **Unify KLD Tooling (`IK2_LOGPOS`):** Add `IK2_LOGPOS` support to `src/ik2/ik2_main.cu` so `strata-ik2` runs the exact same `tools/quant_quality.py` 5-segment TSV pipeline as `strata`, eliminating harness divergence between engines.
2. **FP16/Lossless Anchor Runs:** Periodically anchor `UD-Q4_K_XL` and `IK2_PHOTON_523=1` against a full-precision (`f16` KV / high-precision weight) reference on the local 128 GiB Strix Halo UMA so *total* error and *incremental* error are both visible.
3. **Multi-Instruction & System-Prompt Retention Gate:** Add a `64k+` multi-instruction + system-prompt adherence probe (and salted prompt-injection resistance check) to catch KV-compression "selective amnesia".


4. **Statistical Reliability (`Pass@k` & `Pass^k`):** For any stochastic (`T > 0`) or agentic promotion gate, expand `n` and report both capability (`Pass@k`) and consistency (`Pass^k`) alongside a causal failure tag (Model vs. Engine vs. Grader).


5. **Automated Freshness & Citation Guards:** Extend `tools/check_doc_citations.py` and `docs/RELEASE_SOP.md` so every release tag verifies that every metric in `README.md` points to an existing JSON in `bench/results/` and every referenced flag/file exists in the tree.





