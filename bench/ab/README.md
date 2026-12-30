# A/B: `strata-poly` on HIP against `llama.cpp` on Vulkan

Two engines, the same GGUF files, the same machine. One question each arm answers:

* **speed** - prefill and generation tokens per second;
* **quality** - for the *same* token ids, how far apart are the two distributions.

The second one is the reason this directory exists. Sampling output cannot be compared between engines: at
`temp > 0` one seed change moves every token after it, and at `temp = 0` a single rounding difference in one expert
sum sends the argmax down another path and the two texts diverge for reasons that say nothing about quality. The
logits can be compared. Both arms are run teacher-forced over the same reference ids, and the two distributions at
position *i* are scored against each other - KL divergence, Top-1 agreement, and NLL/PPL against the same target
ids - with `tools/kld_bench.py`. Whoever wins on speed keeps the token throughput; whoever wins on KLD/PPL is the
one whose quantisation kernels answer the question the GGUF asks.

## Files

| file | what it is |
| --- | --- |
| `ab_run.py` | the driver: builds the arm commands from a config, produces the traces and the tok/s numbers, scores them |
| `uma_room.py` | the room check: can a second engine be loaded here without disturbing what is already running |
| `check_uma_room.py` | jig verifier for that check, with its negative controls (see below) |
| `config.example.json` | the template. Copy it *outside* the repository and fill in the paths |
| `fixtures/` | memory snapshots the room check's verifier is run against |

## Rules this directory enforces rather than documents

**Room before exec.** An AMD APU (`gfx1151` and friends) has no VRAM of its own: a GTT page is host RAM, so
"there is 21 GiB of it" is not a constraint you can load into. `uma_room.py` computes what the engines themselves
compute - `MemAvailable` minus the resident engine's own floor of `max(8 GiB, 10 % MemTotal)`
(`src/ik2/ik2_main.cu@floor_8gib`), clamped by the free GTT aperture, against the model file plus `kBeside` (1.5 GiB of
scratch beside the experts, `src/poly/engine.cpp@kbeside_def`, applied at `@kbeside_use`) plus the reserve the engine would pick
(`default_reserve_mib`, larger when RAM is tight, `src/poly/engine.cpp@default_reserve_mib`, chosen from `ram_tight_` at `@ram_tight`). `ab_run.py` calls it before every arm and refuses at exit 1.
An unparseable `rocm-smi` answer is a refusal, never a large number: a guard whose missing input defaults to
"infinite" is a guard that only fails in production.

`--allow-tight-room` is the operator's escape hatch for the one case the check cannot see - you are emptying this
box right now - and it is not silent: the refusal text it overrode is appended to `ROOM-OVERRIDE` in the output
directory, every record carries `room_override: true`, and the watchdog stays armed. Numbers from an overridden run
are still numbers; they are just never mistaken for a run taken with room. The test suite uses the override with
stub arms that allocate nothing; no real engine has ever been started under it on a box that was serving traffic.

**One family per output directory.** Every run writes `provenance.json` with the host's HIP family (the
`POLY_HIP_FAMILIES` table in `tools/hip/poly_hip_family.py`), and a run of a different family into the same
directory is refused at exit 2. `gfx1151` rides with `rdna3` for ISA and hipBLASLt tuning, but two families have
different memory systems, and two families' numbers sitting in one folder read as one comparison.

**Only its own PIDs.** The driver records what it spawned and stops exactly those (`SIGTERM`, grace, `SIGKILL`), on
every exit path. There is no pattern-based kill in this file: on a machine serving a model, killing everything whose
command line matches a server's name is an outage, and the tests check the source for it.

**The watchdog is blame-aware.** If `MemAvailable` falls under that floor *and* this run is what moved it (a drop of
at least 2 % from what the run measured at its own start), the driver stops its own children and writes
`WATCHDOG-BREACH` in the output directory. A machine that was already under the floor when the run started is not
this run's fault - `room` should have refused to start here - and aborting correct runs on a busy box is how guards
get disabled.

**The port is yours.** Nothing here finds a free port and nothing here should share one with the service you are
already running: a collision produces numbers that look fine and mean nothing.

## Running it

```sh
cp config.example.json ~/ab.json         # outside the repo: paths, model names, host belong to the machine
$EDITOR ~/ab.json                        # arms, models, corpus files, salt, port
python3 ab_run.py room    --config ~/ab.json              # does a second engine fit? (exit 1 = no)
python3 ab_run.py speed   --config ~/ab.json --dry-run    # print the commands, run nothing
python3 ab_run.py speed   --config ~/ab.json
python3 ab_run.py quality --config ~/ab.json --top-k 32 --max-positions 512
```

The output directory (`--out`, `runs/<timestamp>/` by default - gitignored, because a run's command lines are this
machine's paths) collects everything a result needs to be re-read later: `provenance.json` (family, override),
`<model>.<arm>.stpk` and `<model>.<arm>.cmd` per arm, `speed.jsonl`, `kld-<model>-<arm>.json` plus its markdown,
`ROOM-OVERRIDE` only if the room check was overridden, and `WATCHDOG-BREACH` only if this run broke the floor.

`quality` writes one `.stpk` trace per arm, then scores every arm against `reference_arm` (the Vulkan arm by
default - llama.cpp is the reference both quant readers are validated against), producing
`kld-<model>-<arm>.json` plus a markdown table per pair. **`--top-k` is capped at 32 by this harness, not by the
engine**: `strata-poly --top-probs N` prints whatever `N` it is given (`print_top()` clamps only by `n_vocab`,
`src/poly/main.cpp@min_n_vocab`), and the cap is about trace size here - 32 ids and 32 log-probabilities per scored
position, for both arms, at every position, on three models - and about both arms having to be asked for the same
`K`, since a KL between top-K lists of different lengths is not a comparison.

The corpus is two whitespace-separated id files per model (`ids` = the prompt, `answer` = the reference
continuation); the scored sequence is the concatenation, so position *i* is the same token in both arms.
Build them from the same text with the GGUF's own tokenizer, and put the build command in the config's
`corpus_build` so the run's provenance carries it. The `salt` string goes into every command line: a run you cannot
reproduce with a different salt is a run that measured a cache.

Two facts about the arms, because they change what the numbers mean:

* the HIP arm is one `strata-poly` process per model (`--tokens *** --follow @answer --top-probs 32`),
  so its trace covers the whole range in one load;
* the Vulkan arm is a `llama-server` walked one position per request (`/completion` with `n_probs`), which costs a
  position of prefill per step thanks to the cached prefix, and whose `--ctx-size` must cover the whole scored
  sequence or the walk silently re-encodes and the positions stop meaning the same thing.

## Gemma-4 reference policy and prompt alignment

`strata-poly` runs Gemma 4 with an fp16 KV cache (the default; `--kv q8_0` is rejected for `gemma4` at load,
`src/poly/engine.cpp@kv_q8_gate`). A llama.cpp Vulkan reference for Gemma 4 must therefore match that cache:
`-ctk f16 -ctv f16 -fa on`. A `q8_0` KV reference is a different numerical configuration, not a parity reference:
on the 0252d2 vision prompt it ends `"...yellow circle in the center."` (27 tokens) while f16 KV + FA and
`strata-poly` both produce `"...yellow circle in the center where they meet."` (30 tokens). If q8_0 KV for Gemma 4
is wanted for VRAM, track and gate it as a separate feature (`docs/Q8_KV.md`).

### Acceptance anchored to llama.cpp's own noise floor

Gemma-4-26B-A4B is a 128-expert top-8 MoE with unscaled attention: small backend rounding differences flip router
top-8 selections and amplify over 30 layers. Measured with the same llama.cpp b1088 build on the same short prompt
token ids, CPU-f16-fa vs Vulkan-f16-fa top-32 KL is 0.22-0.51 across positions 0-2 (0.249 / 0.505 / 0.317) and
greedy continuations differ (`Wait...` vs `The capital...`). An acceptance bar such as "mean KL << 0.01 vs Vulkan
and exact greedy on raw temp-0 text" is stricter than llama.cpp's own cross-backend noise floor on this model.
Acceptance for Gemma 4 must be anchored to that measured same-binary spread (T1/T2 definitions in
`docs/CORRECTNESS-PLAN.md`, with the T2 floor taken from llama.cpp CPU vs Vulkan on the same KV configuration), or
use deterministic non-chaotic tasks: the vision chat prompt (byte-identical expected content) and confident-token
teacher forcing.

### Prompt BOS/template alignment

Raw `/completion` text prompts add Gemma-4 BOS token 100 on llama-server but not in the `strata-poly` frontend:
the same text was compared as `[100, 45518, ...]` against `[45518, ...]`, and that is a prompt mismatch, not an
engine difference. Prefer chat-template prompts on both engines (`/v1/chat/completions` with
`chat_template_kwargs: {"enable_thinking": false}` for Gemma 4, as the vision gate already does), or tokenize once
and pass explicit prompt token ids with identical BOS policy to both sides. Before comparing any output, check the
prompt token sequences with `tools/parity_prompt_policy.py` (`compare_prompt_tokens`), which fails on a BOS prefix
or any content difference.

### Corrected Gemma-4 re-gate plan (deferred to a node2 slot; not run in this card)

1. Build `strata-poly` / `poly_expert_parity` from main with the standard HIP flags, under the node2 resource guard
   (`node2-run.py --mode build --max-jobs 4`, `:8086 /running` empty, prod config/binary shas unchanged).
2. Reference: llama.cpp b1088 Vulkan with the same model and `-ctk f16 -ctv f16 -fa on`; vision prompt through
   `/v1/chat/completions`, `enable_thinking=false`, expected content
   `"A white square contains a red rectangle on the left, a blue rectangle on the right, and a yellow circle in the center where they meet."`
   (30 completion tokens, prompt_tokens 115).
3. Text: chat-template prompts or identical explicit prompt token ids verified equal before scoring; expect
   `strata-poly` greedy to match llama.cpp CPU-f16-fa on the short prompt (`[108, 20470, 236764, 564]`) and lie
   within llama.cpp's own CPU-vs-Vulkan spread, not an absolute KL < 0.01.
4. Component: `poly_expert_parity MODEL.gguf` must recognize combined `ffn_gate_up_exps.weight`
   (`src/poly/expert_layout.hpp@find_expert_layouts`) and pass with the engine's `kTail=256` zero tail
   (`src/poly/runtime.hpp@ktail`, `src/poly/mmq.cu@mmq_fits`), covering the non-256-multiple Q8_0 shapes (704,
   2112) without NaN decode.

## Testing the checks themselves

The room guard is the kind of check that passes forever while being wrong, so it is run through the falsification
jig (`~/.hermes/skills-curated/falsifiable-verification`) with mirrored one-line mutants of `uma_room.py` - a full
copy of `bench/ab` with exactly one line changed, so a negative control fails on the invariant and not on a missing
sibling file:

```sh
JIG=~/.hermes/skills-curated/falsifiable-verification/scripts/run_jig.py
# mutant A: the GTT clamp dropped -> the guard says FITS where the aperture says no
python3 $JIG --verifier check_uma_room.py --extra-arg=--expect=REFUSES --extra-arg=--model-mib=6144 \
    --target fixtures/refuse-gtt-aperture-clamped.json --neg-control <mirror-A>/fixtures/refuse-gtt-aperture-clamped.json
# mutant B: `fits` forced False -> the guard refuses a machine with 45 GiB spare
python3 $JIG --verifier check_uma_room.py --extra-arg=--expect=FITS --extra-arg=--model-mib=2048 \
    --target fixtures/fits-small-model.json --neg-control <mirror-B>/fixtures/fits-small-model.json
```

Both must report `status: PASS` with `neg_control_exit: 1`. The container the score is read out of has its own
guard, `tools/check_stpk_parity.py`, which requires the C++ writer in `src/poly/sparse_logits.hpp` and the Python
writer in `tools/kld_bench.py` to emit the *same bytes* (a width or order drift between them parses happily and
scores the wrong row); its receipts and the room receipts are in `docs/POLY-POLY9-SYNC.md`.

```sh
python3 -m unittest bench.ab.test_ab_run          # no GPU, no server, no model file needed
```
