# Tencent Hy4-Flash text inference

`unbiased-strata` can launch a native `strata-hy4` child on NVIDIA CUDA or Apple Silicon Metal. Both read the same checkpoint. The child executes the graph and the front end loads the embedded BPE vocabulary, special-token IDs, merges and Jinja template into its vocabulary-only llama.cpp model. This path serves text, including streaming chat and parsed tool calls.

## Build and serve

From the repository root, initialize the pinned llama.cpp submodule. Install libzstd development files (`libzstd-dev` on Debian or `zstd` in Homebrew). Linux also needs the CUDA toolkit and a supported host C++ compiler. The Hy4 kernels target compute capability 7.0 or newer. Set `CUDA_ARCHS` to the card you plan to run on. An RTX 3090, 3090 Ti or A6000 uses 86.

```sh
git submodule update --init
make hy4 CUDA_ARCHS=86    # Linux
# make hy4                # Apple Silicon
```

Choose one text pack and put the shared `Hy4-Flash-Engram-Q8.strata` next to it on fast local storage. The SQ-64, SQ-96 and SQ-128 text files occupy 62.03, 89.58 and 113.65 GB respectively. The shared lookup table adds 67.58 GB. Strata lists an 8 GiB GPU paired with 64, 96 or 128 GiB of system RAM for the corresponding tier. The runner reads the required rows as it generates. All three published manifests specify the same tokenizer, chat template, text configuration and Engram hash. [Checkpoint files and checksums](https://huggingface.co/strata-engine/Hy4-Flash-Strata/tree/995bac227ab7e0d221772be641e2b5954a9fac06).

```sh
build-frontend/bin/unbiased-strata --engine build-hy4/bin/strata-hy4 \
    -m /models/hy4/Hy4-Flash-SQ-64.strata --jinja --alias hy4 --port 8080 \
    -- --ctx 4096 --draft auto

curl -sS http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
    -d '{"model":"hy4","messages":[{"role":"user","content":"What is 2 plus 2?"}],"reasoning_effort":"none","temperature":0,"max_tokens":32}'
```

Use `--engram /path/to/Hy4-Flash-Engram-Q8.strata` after the separator if the table is elsewhere. `--draft auto` enables the embedded DFly2 drafter when it can initialize. `--draft off` selects plain decode.

### Vision (pictures)

Hy4-Flash reads pictures through its own Vision shard and the engine-side protocol 1.6b, not through a front-end `--mmproj` (the front end refuses `--mmproj` for Hy4). Build `Hy4-Flash-Vision.strata` from the model's `mmproj-Hy4-flash-bf16.gguf` and pass it to the engine as `--vision /path/to/Hy4-Flash-Vision.strata` after the separator:

```sh
python3 tools/vision/hy4_vision_pack.py \
    --mmproj /models/Hy4-flash-ROCmFPX/mmproj-Hy4-flash-bf16.gguf \
    --out /models/Hy4-flash-ROCmFPX/Hy4-Flash-Vision.strata
```

The converter is deterministic and writes the profile-3 Vision shard the engine probes (441 tensors: 166 F16, 275 F32; 934,088,294 bytes, sha256 `9699a709e93fdfc0fc0ea26146d4dbda5336e0d4012628255a2b2d4bac7e2475`). It casts the clip BF16/F32 weights the kernels read as `__half` to F16, keeps norms/biases/image_newline F32, and prepends the class row the ViT position table expects. Validate with `strata-hy4 --info <shard>` and `strata-hy4 --info <model.gguf> --vision <shard>` (prints `images=1 ... image_pad=120120`).

At startup the engine only probes the shard manifest. The 0.93 GB shard is loaded to the GPU lazily on the first request carrying a picture, and a picture request reclaims tail vcache space; text-only requests never load it and see the unchanged text path. With `--vision`, the front end advertises `image` input, turns each OpenAI `image_url` part into the Hy4 template's `<｜hy_image▁start:opensource｜><｜hy_image▁pad:opensource｜><｜hy_image▁end:opensource｜>` tokens, stages the decoded picture bytes in a per-request temp file and sends `GEN ... image=<path> ... <ids>`. The engine decodes/resizes the file, expands the single pad to the picture's rows (`(H/32)*(W/32+1)`) and encodes them. Supported image sources are `data:image/...;base64,...`, `file://` paths under `--media-path`, and bare base64; other URL schemes (including `http://`/`https://`) and malformed base64 are rejected with a 400 error. The vision scan runs for every Hy4 start, both a `.strata` pack (`-m model.strata -- --vision shard`) and a GGUF/native checkpoint.

### Serving SQ-64 on a 4090 and A6000

Build both CUDA architectures with `make hy4 'CUDA_ARCHS=86;89'`. Use the UUIDs printed by `nvidia-smi -L` to put the 4090 first and A6000 second. This launch uses the stock benchmark's sampler and gives the upstream planner control of the prefill chunk.

```sh
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU_4090_UUID,$GPU_A6000_UUID" \
  build-frontend/bin/unbiased-strata --engine build-hy4/bin/strata-hy4 \
  -m /models/hy4/Hy4-Flash-SQ-64.strata --alias hy4 --jinja --port 8080 \
  --temp 0.9 --top-k 64 --top-p 1 --min-p 0 \
  -- --gpus 0,1 --ctx 4096 --draft dfly2 --session-reuse 0
```

The loader should report all 20,992 experts in VRAM and zero on the CPU for this pair. The SQ-128 pack leaves 43.56 GB of experts on the CPU. For the measured long-context configuration, use `--ctx 131072 --chunk 1024`. The [CUDA experiment log](../bench/hy4-performance/UNBIASEDSTRATA.md) records the throughput and numerical comparisons.

Across all three text packs, the 4090 was faster as the primary GPU. With SQ-64 it sustained 88.9 output tokens/s, compared with 72.1 with the A6000 primary. The full measurements include both single GPUs, both GPU orders, three Metal cache settings, and the quality tradeoff between packs. [Pack measurements](../bench/hy4-performance/PACKS.md)

### Matching the CUDA oracle on an A6000

Strata engine 0.1.64 ships cuBLAS and cuBLASLt 12.9.2. On an RTX A6000, the same SQ-64 ledger prompt produced mean KL 0.002865 when the source build loaded system cuBLAS 12.4.5. Each executable reproduced its own logits in a fresh process. Launching the source build with the publisher’s libraries made all 163 scored logit vectors bit-identical to stock. With the A6000 primary and the 4090 secondary, this also gave identical SQ-128 logits at all 317 targets in the two conversations. [Repeat controls and logit hashes](../bench/hy4-performance/ampere-cublas.json)

For an oracle comparison, set the library search path for the server process to the directory containing the published `libcublas.so.12` and `libcublasLt.so.12`. The child runner inherits it. Check the resolution on the runner binary before launching the server.

```sh
STRATA_LIB_DIR=/path/to/published-strata-engine
export LD_LIBRARY_PATH="${STRATA_LIB_DIR}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
ldd build-hy4/bin/strata-hy4 | grep libcublas
```

## Integration choice

| Approach | What the source comparison showed |
| --- | --- |
| Merge PolyStrata | The fork imported the tree of `d0cd84dc` in `0197ae86`, so Git cannot infer their common base. A three-way merge with that explicit base against PolyStrata `3e164216` reported 67 conflicted paths. PolyStrata had advanced 354 commits and changed 867 files since the import. Its main branch contained no Hy4 runner. [PolyStrata source](https://github.com/simplexai-labs/PolyStrata/tree/3e1642161) |
| Merge or cherry-pick Niko’s commits | The first GPU runner commit applies as nine added files, but it targets HIP. Later commits supply the line protocol, CUDA, expert tiering, Metal, and DFly2. 134 non-merge commits touch the family directory. An explicit-base merge from the last common Strata/PolyStrata ancestor (`477ac13c`, rename limit 1,000) reported 2,358 conflicted paths. A full tree diff since the fork’s previous Strata import (`96ca4383`) spans 8,540 files, including Strata’s relocation into `engine/`. [First runner commit](https://github.com/Niko1221/Strata/commit/423a0960f) |
| Port individual operations | A quantized matrix multiply covers one part of the graph. The model also needs four Engram injections, sparse index selection and sliding-window MLA, hyper-connections, routed expert placement, and the matching cache state during decode. llama.cpp PR 32517 implements a GGUF graph with converter and KV-memory changes. Its patch at `fc0b8338` touched 32 files and failed a clean apply on 23 paths at this fork’s llama.cpp pin. Its GGUF loader would also need a separate solution for Strata’s native packs. [llama.cpp implementation](https://github.com/ggml-org/llama.cpp/pull/32517) |
| Import the finished runner | The upstream runner already accepts token IDs and emits `READY`, `PP`, `T` and `DONE` over the fork’s existing child protocol. The import is 59 files and 32,242 lines, including the license. It preserves the checkpoint reader, graph, quantization arithmetic and scheduling. The fork supplies its build targets, vocabulary adapter and C++ HTTP server. [Pinned Strata runner](https://github.com/Niko1221/Strata/tree/6e38f588a646c0ee6948a74afbe670eb75896106/engine/src/hy4flash) |

The imported files keep their paths relative to Niko’s `engine/` except for `metal/src/{mtl_rt.h,mtl_rt.mm,resource_path.h}`, which live beside the Hy4 Metal runner here. The CMake build links system libzstd and includes the identical `stb_image.h` from the fork’s llama.cpp submodule. The C++ front end and standalone build are fork-specific. The upstream license accompanies the runner in `src/hy4flash/LICENSE`.

## Reproduce the comparison

On Apple Silicon, build the oracle from Niko’s checkout at the exact commit. Its build script expects the checkout at `$HY4_DIR/wt`.

```sh
oracle_dir=$(mktemp -d)
git clone https://github.com/Niko1221/Strata "$oracle_dir/wt"
git -C "$oracle_dir/wt" checkout --detach 6e38f588a646c0ee6948a74afbe670eb75896106
HY4_DIR="$oracle_dir" bash "$oracle_dir/wt/engine/src/hy4flash/metal/build_mac.sh" run
```

The comparison script requires Python, NumPy and Hugging Face Tokenizers. Supply a fresh output directory for each run. Raw logits, engine logs, greedy token IDs and timings are saved there.

```sh
STRATA_METAL_EXP_CACHE_GB=12 python3 bench/correctness/hy4_oracle.py \
    --oracle "$oracle_dir/bin/strata-hy4-metal" --candidate build-hy4/bin/strata-hy4 \
    --frontend build-frontend/bin/unbiased-strata \
    --model /models/hy4/Hy4-Flash-SQ-64.strata --engram /models/hy4/Hy4-Flash-Engram-Q8.strata \
    --draft both --long --out /tmp/hy4-results -- --cold-experts
```

The short inputs use opposite ends of the repository’s multilingual prompt corpus. The optional long input crosses the 2,048-entry sparse-index threshold. Both engines export every logit in the final 128-token chunk. Its first 127 positions have an observed next token for perplexity and accuracy. The timing test runs the same 128-token prefill and 32-token greedy decode with prompt reuse disabled, discards one warm-up and reports the median of three trials. `--frontend` also compares the streamed HTTP token IDs and measures time to first token and throughput between the first and last token.

## SQ-64 results on Apple Silicon

The independently built Strata oracle and UnbiasedStrata ran on the same 60-core M3 Ultra with 96 GB of unified memory. Both used the SHA-256-verified SQ-64 and Engram-Q8 files, a 4,096-token context, 128-token chunks and a 12 GB expert cache with on-demand reads. All three 128 × 120,832 float32 logit dumps were byte-identical. The long input issued 139,264 Engram lookups.

| Full-vocabulary metric | Strata | UnbiasedStrata |
| --- | ---: | ---: |
| Perplexity on 381 next tokens | 8.40109 | 8.40109 |
| Observed next-token accuracy | 230/381 (60.37%) | 230/381 (60.37%) |
| Top-1 agreement with oracle | — | 381/381 |
| Mean KL from oracle, nats | — | 0 |

The rates below are median tokens per second. Native rows use engine timings. HTTP rows compare elapsed time observed by the HTTP client with elapsed time observed by a client of Strata’s native protocol.

| Mode and measurement | Strata prompt | UnbiasedStrata prompt | Strata decode | UnbiasedStrata decode |
| --- | ---: | ---: | ---: | ---: |
| Plain, native runner | 38.42 | 39.39 | 11.35 | 11.02 |
| Plain, streamed HTTP | 38.41 | 40.12 | 11.00 | 10.96 |
| DFly2, native runner | 42.35 | 41.72 | 15.08 | 15.00 |
| DFly2, streamed HTTP | 42.34 | 36.98 | 14.61 | 15.07 |

All measured runs returned the same 32 greedy token IDs across engines, HTTP and draft settings. Both HTTP chat requests answered `4` and both servers exited cleanly after the streamed requests. The largest throughput difference was 12.7% on DFly2 HTTP prompt processing. These oracle comparisons cover SQ-64 on Metal. SQ-96 was checked at the manifest level. The CUDA checks and serving measurements follow.

### Backend checks

CUDA 12.4 with GCC 13 built the runner for `sm_75`, `sm_86` and `sm_89`. On an RTX 3090 Ti, upstream’s `sk_test --random-only` passed 74 matrix and embedding checks against CPU dequantization. Upstream’s `mla_test` passed 31 attention checks, including the real SQ-64 layer 5 sparse and layer 2 sliding-window projection, norm and sink tensors. Both tests linked this fork’s imported sources. Only the required tensors were transferred to the CUDA host.

The M3 Ultra passed the upstream attention and routing test and all 24 matrix checks on eight real SQ-64 trunk tensors. `make test` passed the existing adapter, literal handling, picture cache and HTTP regression tests. A controlled Hy4 tool-call reply also produced separate reasoning and a parsed OpenAI function call with the expected argument.

## Regina CUDA runs

The Qwen3.8-Flash-Next GSQ-RCO IQ3_XXS comparison used the same front end and the branch’s QFN engine on an RTX 4090, with a 131,072-token context, Q4 KV and MTP. Two 5,573-token inventory requests ran at 956 and 1,013 prompt tokens/s and 50.9 and 55.1 generated tokens/s. Both answers included the requested inventory count and over 1,100 visible answer tokens. A tool-call round trip returned the expected lookup result. The four Regina pilot tasks all earned full credit. The first two scored BBW tasks earned 3/3 and 6/6 on file-ring and file-ring-traverse.

Hy4 supports full-vocabulary sampling with `top_k=0` on both backends. Direct native requests that omit top-k keep Strata’s default of 64. The same sampling distribution applies to plain generation and DFly2 target verification.

## Serving GGUF checkpoints (default P2a, optional P2b, ROCmFPX fallback)

When serving Hy4-Flash from a GGUF checkpoint (instead of a `.strata` pack), `unbiased-strata` loads the vocabulary and chat template from the GGUF KV metadata only, skipping the tensor info table completely. This allows out-of-the-box vocab-only loading even when the GGUF uses custom `ggml_type` IDs (such as ROCmFPX `101`/`103`) that upstream `llama.cpp` does not recognize, and registers `<｜hy_EOT｜>` (id `120008`) as EOT when `tokenizer.ggml.eot_token_id` is absent.

The 3-shard main model (`Hy4-flash-Q4_0_STRIXFAST-00001-of-00003.gguf`, `split.count=3`) is always passed via `-m`; the drafter overlay is selected after `--` with `--dfly-override` (there is no `--dfly` flag in `strata-hy4`):

| Variant | Main model (`-m`) | Drafter (`--dfly-override`) / Draft flag | Notes |
| --- | --- | --- | --- |
| Default (`P2a`) | `Hy4-flash-Q4_0_STRIXFAST-00001-of-00003.gguf` | `--draft dfly2 --dfly-override hy4-flash_dfly_Q8_0.gguf` | Fastest verified default GGUF serving configuration |
| Optional (`P2b`) | `Hy4-flash-Q4_0_STRIXFAST-00001-of-00003.gguf` | `--draft dfly2 --dfly-override hy4-flash_dfly2_b6_Q8_0.gguf` | Optional DFly2 b6 drafter overlay |
| Fallback (`ROCmFPX`) | `Hy4-flash-Q4_0_STRIXFAST-00001-of-00003.gguf` | `--draft off` (no `--dfly-override`) | Standalone custom-quant `101`/`103` GGUF; vocab loads via 0-tensor KV-only path |

Example command (every flag matches `frontend/main.cpp` and `src/hy4flash/run/hy4_main.hip.cpp`; `--model` is forwarded automatically from `-m` when omitted after `--`, and inline GGUF Engram does not take `--engram`):

```sh
build-frontend/bin/unbiased-strata --engine build-hy4/bin/strata-hy4 \
    -m /models/hy4/Hy4-flash-Q4_0_STRIXFAST-00001-of-00003.gguf \
    --jinja --alias hy4 --port 8080 \
    -- --ctx 4096 --draft dfly2 --dfly-override /models/hy4/hy4-flash_dfly_Q8_0.gguf
```

No extra `llama-swap` aliases are required.

### Prefix reuse and partial-prefix rollback (`--session-reuse 1`)

With `--session-reuse 1`, `strata-hy4` keeps the resident KV prefix between requests. An exact prompt extension emits `RESUME <held>` and prefills only the new suffix. The engine also handles a prompt whose longest common prefix (LCP) with the resident sequence is shorter than the held token count. This happens in multi-turn chat when the template or client strips a trailing reasoning block from the previous assistant turn: the next prompt is shorter and diverges at the assistant-turn boundary instead of extending the held tokens.

The engine keeps bounded, host-only snapshots (zero persistent VRAM bytes) at the end of prefill (the turn boundary just before decode starts) and every 4096 tokens during prefill and decode (both plain and DFly2 speculative paths). Each snapshot stores only the state that is not append-only by position:

- the last `window` sliding-window MLA ring rows of every sliding-window layer, and
- the partial IndexPool `ivg` tail (`pos % kpool` rows, 0 to 3, of every sparse layer).

Sparse-layer MLA KV is append-only by physical position, and completed IndexPool groups are append-only by group, so rolling back to `pos` needs no bulk KV copy; the group that straddles `pos` is re-pooled from the restored tail when the new prefill completes it. DFly2 and DFly2-B6 have no persistent draft KV, and their short capture state is rebuilt by the delta prefill. For the Hy4 layout (30 sliding-window layers, 12 sparse layers, window 512, pool ratio 4) a snapshot is at most 17,713,152 bytes (~16.9 MiB); eight snapshots cap host memory at 141,705,216 bytes (~135.1 MiB), released on exit, with no change to the GPU context or expert-cache reserve.

On a shorter or shifted prompt the engine computes the token LCP, selects the highest valid snapshot at or before that LCP (and strictly before the new prompt length), restores the SWA and IndexPool bytes, invalidates snapshots past the restore point, emits `RESUME <snapshot_pos>`, and prefills only the remaining delta. Restored state is bit-exact with a cold prefill of the same prompt. If the LCP precedes every valid snapshot, if session reuse is off, for image requests, or if snapshot validation fails, the request falls back to a cold reset (`start = 0`) rather than reusing stale state.

`--reasoning-preserve` works with both paths: keeping historical reasoning makes prompts append cleanly and hits exact-append `RESUME`, while stripping the trailing reasoning block is recovered by the prompt-end snapshot at the assistant-turn boundary, saving the full prior history and prefilling only the retained delta.
