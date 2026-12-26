# Project Maya (maya-ds4), DeepSeek-V4.1 engine

The files under `src/dsv41/`, `include/strata/dsv41/`, `tests/dsv41/` and `tools/dsv41/` come from
https://github.com/mw00/project-maya (release v1.1.17, commit 8d9a9b5d), its DeepSeek engine `src/ds4`, `tests/ds4_*`,
`tools/ds4` and the kernel sources it builds on (`exl3`, `sampler`). Project Maya is itself built on Strata.

Copyright (c) 2026 Peasant Smith (mw00) and the Project Maya contributors, including needmorevram.
MIT License, the full text is in `LICENSE` beside this file. The notice stays with every copy.

Changes made while porting into Strata are listed in the git history of the `src/dsv41` directory
(the first commit of each file is the unmodified upstream copy).

Later changes taken from Project Maya releases v1.1.18 to v1.1.26 (the same approach re-written onto Strata's engine,
for example the long-prompt layer skip, the thinking budget, conversation slots) and v1.2.39 (commit cc01646f2,
MIT: HIP Wave32 launch-fusion kernels and defaults in `src/dsv41/` — `DS4_HC_FUSE`, `DS4_HC_MSN`, `DS4_FIN_FOLD`,
`DS4_KV_ONE`, `DS4_DECODE_TRIM`, `DS4_HC_STREAM`, with `PreQ8` int8-input forwarding and load-time parity self-checks)
are covered by the same copyright and permission notice, in `LICENSE` beside this file.

Additional MIT files ported from Project Maya v1.2.39 (`cc01646f2`):
- `src/dsv41/ds4_index_tc_policy.hpp` (from `src/ds4/ds4_index_tc_policy.hpp`, #2108)
- `src/dsv41/ds4_kernels.cu` `index_score_tc_kernel` / `DS4_INDEX_TC` dispatch (from `src/ds4/ds4_kernels.cu`)
- `tests/dsv41/ds4_index_tc_policy_test.cpp` (from `tests/ds4_index_tc_policy_test.cpp`)

The `DS4_SKIP_UNPICKED` and `DS4_READAHEAD_PICKED` prefill streamer helpers in `src/dsv41/ds4_skip_unpicked.hpp`,
`src/dsv41/ds4_model.cu`, and `tests/dsv41/skip_unpicked_test.cpp` are ported from Project Maya v1.2.39
(`cc01646f2`, `src/ds4/ds4_model.cu:9454-9795` and `docs/ds4-skip-unpicked.md`) under the same MIT license.

## Inkling 2

The engine in `src/ik2/` and the kernel parity test in `tests/ik2_kernels_test.cu` are adapted from
[alesha-pro/maya-inkling-mini at e819852f](https://github.com/alesha-pro/maya-inkling-mini/tree/e819852f822479af783638a467bfdfe2ed6882ec).
The same Project Maya MIT license applies. Strata supplies the CMake target, GGUF shard resolution, and server integration.
