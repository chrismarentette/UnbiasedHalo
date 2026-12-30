# EXL3 LFM3 quantizer + frozen-ruler scoring/gate runbook (card `270c54`, workstream d)

Status: **node3 tooling + tests landed; node2 quantization/scoring NOT executed** (waiting for orchestrator GO and the
node2 exclusive window). Branch `feat/270c54-exl3-quant` off `main` `dedb03b97`. No large model/weight download, no
HF large fetch, no node2 GPU/device job, no live/default mutation, no merge/push/card-done. Targeted `rg`/reads only
— **no `.codegraph/` in this repo**.

This workstream owns the orchestration, receipts, gate evaluator and exact window commands. It consumes (does not
reimplement) the bootstrap workstream's lossless GGUF→HF emitter/ruler/parity and the ROCm10 workstream's node2
environment plan:

- `tools/exl3_bootstrap.py` / `tools/exl3_hf.py` / `tools/safetensors_io.py` (bootstrap branch `feat/1ab8e6-exl3-bootstrap`,
  read-only reference): G0 probe + lossless BF16 HF dir emitter.
- `data/quant_quality/v1_lfm3/set.ids.json` (bootstrap branch): frozen LFM3 ruler ids.
- `tools/exl3_parity.py` (bootstrap branch): G0c UH CPU EXL3 kernel vs numpy reference parity.
- `docs/EXL3_NODE2_ROCM10_PLAN.md` / `~/scratch/unbiased-halo/exl3-node2-rocm10-plan/REPORT.md`: node2 isolated
  ROCm10 venv plan, pinned wheels, window ordering (`757cb3` first), guards.
- `docs/EXL3_BOOTSTRAP.md` (bootstrap branch): frozen gates/thresholds and the no-external-pack-claim scope.
  The bootstrap worktree rework also carries `tools/exl3_ruler.py`, `tools/exl3_quantize.py`,
  `tools/exl3_checkpoint.py`, `tools/exl3_backends.py`; this workstream's pipeline is self-contained and aligned on
  the same 4,995-position convention and ExLlamaV3 default `head_bits=6`/`embed_bits=16` flags.

## 1. Owned files in this workstream

| File | Purpose |
|---|---|
| `tools/exl3_quant_pipeline.py` | `preflight` (G0/G0b/G0c + pinned env smoke + host guards), `quantize` (pinned ExLlamaV3 command + output verification + manifest), `score` (invokes `exl3_score.py` in the venv), `gate` (G0/P0/P1 + descriptive 3.0 bpw / greedy parity), `window-plan` (exact node2-exclusive-window + node2-run driver), `selftest`. Pure stdlib; no torch/GPU import. |
| `tools/exl3_score.py` | Runs inside the isolated node2 ROCm10 venv. `smoke` (torch ROCm10/gfx1151/exllamav3_ext), `score` (teacher-forced top-64 logits TSV + `.seg.json` + optional fixed greedy prompts with top-2 margins and repetition check). |
| `tools/exl3_convert_entry.py` | Thin entrypoint calling the installed `exllamav3.conversion.convert_model` (same body as upstream `convert.py`), so the venv's compiled extension is used instead of an unbuilt source tree. |
| `tools/test_exl3_quant_pipeline.py` | 19 pure-Python tests/negctls (probe/ruler/output validation including realistic decoder K=4 + lm_head K=6, mixed-ruler/target-mismatch/missing-reload/preflight-failure/ruler-sha/reload-delta/greedy-loop/threshold failures, deterministic JSON, quantize flags, non-git pin check, window guards/SSH quoting). |

Run the node3 tests/negctls at any time (no GPU/torch/network):

```sh
python3 tools/test_exl3_quant_pipeline.py -v
# or: python3 tools/exl3_quant_pipeline.py selftest
```

## 2. Pinned versions and quantizer decisions

- **ExLlamaV3**: tag `v1.7.6`, commit `ae654789ee8e6d836c6f9ff9f9fec0200454c850` (MIT). Node3 reference source is
  `~/scratch/unbiased-halo/exl3-bootstrap/exllamav3-src` at that commit.
- **Node2 environment** (per ROCm10 plan): isolated venv `/home/ctmar/venvs/exl3-rocm10`, Python 3.14.4,
  `torch==2.13.0+rocm10.0.0` + `amd_torch_device_gfx1151==2.13.0+rocm10.0.0`, pip ROCm 10.0.0 SDK
  (`rocm[libraries,devel]==10.0.0`, `rocm-bootstrap==0.3.0`), ExLlamaV3 v1.7.6 `+rocm10.0.torch2.13.0-cp314` wheel.
  Do **not** touch `/opt/rocm` 6.2, `~/rocm/install` 7.14.1, llama-swap config, or prod binaries.
- **Primary arm**: `4.0 bpw` (K=4), `--head_bits 6`, `--embed_bits 16`, `--codebook mul1`, `--cal_rows 250`,
  `--cal_cols 2048`, `--shard_size 8192`, `--devices 0`, `--out_scales auto`, `--no_swap`.
  `head_bits=6`/`embed_bits=16` are the ExLlamaV3 v1.7.6 defaults, matching the bootstrap probe footprint and the
  bootstrap workstream's `tools/exl3_quantize.py`. ExLlamaV3 writes a separate 6-bit `lm_head` next to the
  unquantized BF16 embedding table and unties `tie_word_embeddings` in the output config.
- **Output validation**: checks per-module K (decoder at `--bits`, `lm_head` at `--head_bits`, embedding at
  `--embed_bits`), both `quantization_config.json` and the stored `.mul1`/`.mcg` marker tensor values
  (`0x83DCD12D`/`0xCBAC1FED`), and finite `suh`/`svh`. `embed_bits != 16` is supported as an EXL3 qembed module at
  that K (validated with `--embed-bits`); the primary run keeps `embed_bits=16`.
- **Optional ladder**: `3.0 bpw` (K=3) with the same flags, from the same BF16 HF dir. Descriptive only (no pass/fail).
- **Determinism**: fixed flags/calibration rows, output manifest (`sha256` of every output file) in the quantize
  receipt, and an `exl3_4_reload` second load/scoring pass on a 100-position/segment probe subset (P0 requires
  `<= 1e-5` log-prob delta and zero argmax mismatch; exact is expected).

## 3. Frozen ruler scoring convention and gates

Ruler: `data/quant_quality/v1_lfm3/set.ids.json` — 5 segments (`code`, `docs`, `english`, `multilingual`, `agent`)
x 1,000 ids, `roundtrip_exact: true`, source-text sha256 recorded. Every run uses the same ids and the same
convention; the gate rejects a different `ruler_sha256`, `topk`, `bos` convention, or target id at any position
(no mixed rulers, no external-pack claim).

- **Default `--no-bos`**: input `ids[:-1]`, targets `ids[1:]` → 999 next-token positions/segment = **4,995 total**,
  the same convention as `tools/quant_quality.py` and the bootstrap ruler (`tools/exl3_ruler.py`).
  `--bos` prepends `bos_token_id` so all 1,000 ids/segment are targets = 5,000 total. The driver uses the default
  (4,995).
- Per position: target log-prob, argmax, top-64 `id:logp` (natural log), finite-logit check.
- KL definition matches `tools/quant_quality.py compare`: `KL(ref || run)` over ref's top-64 tokens, both
  renormalized to that set; a token missing from run's top-64 gets run's 64th log-prob.
- PPL from target log-probs; PPL ratio = `PPL_run / PPL_ref`.

Mandatory gates (frozen in `docs/EXL3_BOOTSTRAP.md`; do not move after seeing numbers):

| Gate | Requirement |
|---|---|
| G0 | source probe issues == 0, only BF16/F32/F16 tensors, tensor bytes == `file_size - data_start`, map covers all tensors; HF dir structural + tensor-hash validation (`exl3_hf.py validate --verify-tensor-hashes`) |
| G0b | ruler frozen: 5 segments x 1,000 ids, exact round-trip, source text sha256 matches |
| G0c | UH EXL3 CPU kernel parity report: `ok`, tier >= 1, structural rel <= 1e-4, codebook rel <= 2e-3, negctl `svh*2` > 0.1 and trellis corrupt > 1e-3 |
| P0 | HF ref + EXL3 load through the same ExLlamaV3 LFM3 path; all 4,995 positions finite; greedy on 3 fixed prompts is finite/bounded/deterministic with identical ref-vs-EXL3 policy+EOS parity (actual-vocab logits; base-model repetition descriptive, see W1b PREREG); same-policy fresh-process reload matches full base run within noise-calibrated BF16-baseline tolerance (`max(1e-5, 4x baseline delta)`, argmax <= `2x baseline`, baseline hard caps); `exl3_4` config reports K=4/mul1 and all `suh`/`svh` finite |
| P1 | overall mean KL <= **0.08**, top-1 agreement >= **90%**, PPL ratio <= **1.03** |
| Descriptive | 3.0 bpw ladder metrics (integrity checked if run; no quality pass/fail); greedy token parity ref vs `exl3_4` (first divergence, prefix equality, top-2 margins at divergence) |

Fixed greedy prompts: `"The capital of France is"`, `"def add(a, b):\n    return"`, `"Q: What is 2 + 2?\nA:"`
(max 128 new tokens, greedy/argmax sampler, EOS stop, 2 repeats for determinism). W1b: real-vocab logits
(ExLlamaV3 masks padded tail to -inf); bounded length + finite/no-error + deterministic repeats + ref/EXL3 policy/EOS
parity are mandatory; repetition metrics are descriptive because the BF16 base model itself repeats under naked
prompts (see `docs/EXL3_W1B_HARNESS_REGATE_PREREG.md`).

## 4. Pre-window staging (node3, no node2 GPU job)

The node2 window needs code + bootstrap outputs + the lossless HF dir staged under node2 scratch
`/home/ctmar/scratch/unbiased-halo/270c54-exl3-quant/`. This is a **local copy of on-hand artifacts** (the 3.4 GB
BF16 HF dir is emitted from the on-hand GGUF; no download). Do this while `757cb3` runs on node2, then run the
window only after `757cb3` tears down and the orchestrator gives GO.

```sh
# 0) On node3: ensure the bootstrap branch outputs exist (read-only reference worktree).
BOOT=/home/ctmar/work/wt/unbiased-halo/exl3-bootstrap
GGUF=/home/ctmar/models/LFM3-Omni-2B/LFM3-Omni-2B-BF16.gguf
STAGE=/home/ctmar/scratch/unbiased-halo/270c54-exl3-quant/stage
mkdir -p "$STAGE/code/tools" "$STAGE/code/data/quant_quality/v1_lfm3" "$STAGE/code/data/quant_quality/v1" \
         "$STAGE/code/include/strata/dsv41" "$STAGE/code/include/strata/kernels" "$STAGE/code/src/dsv41/vendor"

# 1) Stage owned scripts + bootstrap emitter/probe/parity/ruler + frozen source texts.
cp tools/exl3_quant_pipeline.py tools/exl3_score.py tools/exl3_convert_entry.py "$STAGE/code/tools/"
cp "$BOOT/tools/exl3_bootstrap.py" "$BOOT/tools/exl3_hf.py" "$BOOT/tools/safetensors_io.py" \
   "$BOOT/tools/exl3_parity.py" "$BOOT/tools/exl3_ref.py" "$BOOT/tools/gguf_reader.py" \
   "$BOOT/tools/strata_tokenizer.py" "$STAGE/code/tools/"
# exl3_parity.py resolves ROOT=HERE.parent and compiles ROOT/src/dsv41/vendor/exl3_cpu.cpp with ROOT/include.
cp include/strata/dsv41/exl3_cpu.hpp "$STAGE/code/include/strata/dsv41/"
cp include/strata/kernels/f16_bits.hpp "$STAGE/code/include/strata/kernels/"
cp src/dsv41/vendor/exl3_cpu.cpp "$STAGE/code/src/dsv41/vendor/"
cp "$BOOT/data/quant_quality/v1_lfm3/set.ids.json" "$STAGE/code/data/quant_quality/v1_lfm3/"
cp data/quant_quality/v1/*.txt "$STAGE/code/data/quant_quality/v1/"

# 2) Emit the lossless BF16 HF dir on node3 (if not already emitted) and verify tensor hashes.
#    The bootstrap worktree already has a verified draft at
#    /home/ctmar/scratch/unbiased-halo/exl3-bootstrap/hf_lfm3_draft (3,458,411,432 B, 287 tensors,
#    hf_validate.json hashes_verified=true); either copy it to "$STAGE/hf_lfm3_bf16" or re-emit as below.
python3 "$STAGE/code/tools/exl3_hf.py" emit --gguf "$GGUF" --out "$STAGE/hf_lfm3_bf16" --verify
python3 "$STAGE/code/tools/exl3_hf.py" validate --gguf "$GGUF" --hf-dir "$STAGE/hf_lfm3_bf16" \
  --verify-tensor-hashes > "$STAGE/hf_validate.json"

# 3) G0 probe + G0c parity receipts on node3.
python3 "$STAGE/code/tools/exl3_bootstrap.py" probe --gguf "$GGUF" --json "$STAGE/probe.json"
python3 "$STAGE/code/tools/exl3_parity.py" --json "$STAGE/g0c.json"

# 4) Stage the pinned ExLlamaV3 source tree (small, code only) for the pin check.
cp -a /home/ctmar/scratch/unbiased-halo/exl3-bootstrap/exllamav3-src "$STAGE/exllamav3-src"
```

Then copy the stage to node2 scratch (bounded, no node2 GPU use):

```sh
N2=/home/ctmar/scratch/unbiased-halo/270c54-exl3-quant
ssh node2 "mkdir -p '$N2'"
rsync -a --info=progress2 "$STAGE/code/" "node2:$N2/code/"
rsync -a --info=progress2 "$STAGE/exllamav3-src/" "node2:$N2/exllamav3-src/"
rsync -a --info=progress2 "$STAGE/hf_lfm3_bf16/" "node2:$N2/hf_lfm3_bf16/"
scp "$STAGE/probe.json" "$STAGE/hf_validate.json" "$STAGE/g0c.json" "node2:$N2/"
```

## 5. Node2 isolated ROCm10 venv (pre-window CPU/network step if approved)

Per `docs/EXL3_NODE2_ROCM10_PLAN.md` §2.2/§2.4. Verify exact wheel filenames and record wheel `sha256` in the
window receipt before installing; do not export `LD_LIBRARY_PATH`/`ROCM_PATH` to `~/rocm/install` in this shell.
The venv lives outside the repo/worktree and is removable with `rm -rf`.

Staging is compatible with the pre-staged node2 layout
`/home/ctmar/scratch/unbiased-halo/270c54-exl3-quant/{code,exllamav3-src,hf_lfm3_bf16,probe.json,hf_validate.json,g0c.json,wheelhouse}`:
if `wheelhouse/` is populated, replace each `$P install <spec>` below with
`$P install --no-index --find-links /home/ctmar/scratch/unbiased-halo/270c54-exl3-quant/wheelhouse <spec>`
(no network inside the window); otherwise use the AMD/GitHub indexes as shown.

```sh
ssh node2 'bash -lc "
set -euo pipefail
python3 -m venv /home/ctmar/venvs/exl3-rocm10
P=/home/ctmar/venvs/exl3-rocm10/bin/pip
$P install -U pip
$P install --index-url https://stable.repo.amd.com/rocm/core/whl-next/ \
  --extra-index-url https://stable.repo.amd.com/rocm/pytorch/whl-next/ rocm-bootstrap==0.3.0
$P install --index-url https://stable.repo.amd.com/rocm/pytorch/whl-next/ \
  --extra-index-url https://stable.repo.amd.com/rocm/core/whl-next/ \
  \"torch[device-gfx1151]==2.13.0+rocm10.0.0\"
$P install --index-url https://stable.repo.amd.com/rocm/core/whl-next/ \
  \"rocm[libraries,devel]==10.0.0\"
# ExLlamaV3 v1.7.6 release wheel (cp314, +rocm10.0.torch2.13.0); verify URL/filename/sha256 first.
$P install https://github.com/turboderp-org/exllamav3/releases/download/v1.7.6/exllamav3-1.7.6+rocm10.0.torch2.13.0-cp314-cp314-linux_x86_64.whl
"'
# Smoke (must show torch +rocm10.0.0, HIP, gfx1151, exllamav3 1.7.6, exllamav3_ext import, finite matmul):
ssh node2 '/home/ctmar/venvs/exl3-rocm10/bin/python /home/ctmar/scratch/unbiased-halo/270c54-exl3-quant/code/tools/exl3_score.py smoke'
```

If the smoke fails, abort the node2 path and fall back to the node1 exclusive CUDA window per the ROCm10 plan; do
not upgrade system ROCm or touch the live 7.14.1 stack.

## 6. Exact node2 exclusive-window command (orchestrator GO required)

Generate/refresh the driver on node3 (does not execute on node2):

```sh
N2=/home/ctmar/scratch/unbiased-halo/270c54-exl3-quant
python3 tools/exl3_quant_pipeline.py window-plan \
  --tag exl3-lfm3 --ports 18092 --min-mem-gib 80 --window-timeout-s 2700 --step-timeout-s 900 \
  --code-dir "$N2/code" --scratch-dir "$N2" \
  --venv-python /home/ctmar/venvs/exl3-rocm10/bin/python \
  --exllamav3-dir "$N2/exllamav3-src" \
  --hf-dir "$N2/hf_lfm3_bf16" \
  --probe-json "$N2/probe.json" --hf-validate-json "$N2/hf_validate.json" --g0c-report "$N2/g0c.json" \
  --with-ladder \
  --out-driver "$N2/exl3_node2_driver.sh"
scp "$N2/exl3_node2_driver.sh" "node2:$N2/exl3_node2_driver.sh"
```

Run the window from node3 (outer `timeout --kill-after=5` is outermost; `node2-exclusive-window.py` drains/pauses
`lane:node2`, hard-stops `:8086`, checks UMA/ports, runs the driver, and restores `:8086` + lane in `finally`):

```sh
# (window-plan prints this with safe remote quoting; absolute path avoids tilde/quote nesting)
ssh node2 'timeout --kill-after=5 3000 python3 /home/ctmar/house/jigs/node2-exclusive-window.py run --tag exl3-lfm3 --ports 18092 --min-mem-gib 80 --timeout-s 2700 -- bash /home/ctmar/scratch/unbiased-halo/270c54-exl3-quant/exl3_node2_driver.sh'
```

Equivalent local-on-node2 form (if already on node2):

```sh
python3 ~/house/jigs/node2-exclusive-window.py run --tag exl3-lfm3 --ports 18092 \
  --min-mem-gib 80 --timeout-s 2700 \
  -- bash /home/ctmar/scratch/unbiased-halo/270c54-exl3-quant/exl3_node2_driver.sh
```

Driver steps (every step wrapped by `node2-run.py --mode bench --allow-loaded --min-avail-gib 80 --max-jobs 4
--timeout 900 -- ...`; `--allow-loaded` is required only because the exclusive window intentionally hard-stopped
`:8086`):

1. `preflight` — G0/G0b/G0c receipts, pinned ExLlamaV3 source commit check, venv smoke, host guards.
2. `quantize` 4.0 bpw primary (`--bits 4.0 --head-bits 6 --embed-bits 16 --codebook mul1`), output verification
   (decoder K=4, lm_head K=6, mul1 marker value, suh/svh finite) + sha256 manifest.
3. Optional `quantize` 3.0 bpw ladder (`--bits 3.0`, same flags).
4. `score` frozen ruler: `ref` (BF16 HF dir) + `exl3_4` (+ optional `exl3_3`) + `exl3_4_reload` probe subset
   (`--limit-positions 100`), plus greedy prompts for `ref` and `exl3_4`.
5. `gate` — mandatory G0/G0b/G0c/P0/P1; requires preflight `ok` plus G0_hf/pinned_env/host_guard checks, requires
   reload evidence (missing reload fails closed), and cross-checks scorer `ruler_sha256` against preflight G0b; writes
   `receipts/gate.json`; exits non-zero on failure.

### Guards / abort rules

- Window: `--min-mem-gib 80`, `--timeout-s 2700`; driver checks `/proc/pressure/memory` `some avg10 <= 5` before
  every step and aborts with rc 97 if exceeded; `node2-run.py` enforces `--min-avail-gib 80`, `--max-jobs 4`,
  cgroup scope and per-step timeout.
- Preflight host guard: MemAvailable >= 80 GiB, PSI memory avg10 <= 5, scratch disk free >= 15 GiB.
- Abort immediately on OOM risk, SSH/system stall, swap thrash, ROCm smoke failure, or any mandatory gate failure.
  Do not co-schedule with `:8086` inference or another worker bench/build; leave `:8087` nomic-embed alone; do not
  mutate prod config/binaries.
- If quantization is interrupted, resume with the same `--work-dir` and `--resume` (the pipeline `quantize`
  `--resume` flag); do not change flags mid-job.
- Post-window: `node2-exclusive-window.py` verifies `:8086` health and resumes `lane:node2`; copy
  `$N2/receipts/` and `$N2/scores/` back to node3 scratch and record the gate JSON in the card handoff.

## 7. Gate output / interpretation

`gate` prints `GATE PASS` or `GATE FAIL` and writes deterministic JSON with `mandatory_checks`, per-check detail,
`metrics.exl3_4` (overall + per-segment KL mean/median/p99, top-1, PPL, PPL ratio), `metrics.exl3_3_descriptive`,
and `metrics.greedy_parity_descriptive` (first divergence, prefix equality, top-2 margins at divergence).

- Do **not** move P1 thresholds or mix a new ruler if 4.0 bpw misses the gate; record the numbers and investigate
  ruler/harness/quantizer bugs.
- No claim of parity with any external/best-available EXL3 pack; this is an internal BF16→EXL3 bootstrap on the
  on-hand LFM3 BF16 source.
- Negctls already covered by `tools/test_exl3_quant_pipeline.py`: quantized source rejected, mixed/extra ruler
  rejected, source hash drift rejected, wrong K/codebook/NaN scales/missing trellis rejected, KL/top-1/PPL
  threshold failures, target mismatch, reload delta > 1e-5, greedy loop, quantize failure, window guards.

## 8. Handoff / next action

After orchestrator GO and `757cb3` teardown: stage (§4), create/smoke venv (§5), generate driver (§6), run the
exclusive window, copy receipts back, and report the gate JSON (G0/G0b/G0c/P0/P1 + descriptive ladder/greedy
parity) to the orchestrator. If the node2 ROCm10 smoke fails, surface the exact smoke output and fall back to the
node1 exclusive CUDA window per the ROCm10 plan.
