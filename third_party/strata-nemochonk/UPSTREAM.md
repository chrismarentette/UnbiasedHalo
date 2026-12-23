# Vendored Native HIP NemoChonk Engine (`strata-nemochonk` / `ncx`)

- Upstream repository: https://github.com/Niko1221/Strata
- License: MIT (see `LICENSE`)
- Pinned commit: `b931c306` (release `v0.2.41`, 2026-12-23)
- Scope: Native AMD HIP (`gfx1151` Wave32) NemoChonk-Nano-95B-A7B runtime:
  - `strata-nemochonk` (`ncx`): `.strata` v3.1 pack engine (`Ultra`/`Compact` + `DMTP5` + `Vision`, Wave32 INT8 WMMA GEMM + bucketed grouped prefill)
  - `strata-nemochonk-pr` (`nc_main`): native GGUF/safetensors HIP engine with OpenAI HTTP+SSE server, Tekken v15 tokenizer, MTP speculative decoding, Pixtral `--mmproj`, and HIP Graph capture (`--cuda-graph 1`)
