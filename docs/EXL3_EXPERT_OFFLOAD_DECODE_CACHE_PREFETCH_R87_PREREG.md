# FROZEN PREREG — UnbiasedHalo `021761` [exl3-expert-offload-decode-cache-prefetch-r87]

Status: **FROZEN PREREG + prep landed on node3 (light edits only) + S1 prevalidation run on node2 via `node2-run.py --mode script` (PA un-invert; python/unit/prevalidate checks +
node2 compile-only `hipcc -fsyntax-only` on the `.cu` probe + cheap host-only S1 planted-macro rc1 smoke;
NO heavy g++/hipcc prebuild compile, NO GPU/MEASURE, NO real weights/downloads, NO
external clone, NO merge/done); node2 BUILD-slot full_compile prevalidation + clean MEASURE gate NOT RUN.**
Branch `feat/021761-auto` cloned from R85 prep commit
`4d23afedd4576699e7e7944bef5da7962d14ee0e` (R85 triginta-unus-viginti-lane prep on top of R82 prep `6158b95292dca73c74587f441327cc7b6dcc2c0f` / R79 prep `feea76b3fc6e327d5dceff530d1183a5b462e6b2` / R73 prep `52079e9f6056643698d70804ebf52559f4487266` / R72 prep `cdc1ee540abe9a6e740bfe39aa20a3582ee71111` / R71 prep
`ff7108bdee8ce2c032c718f77e321d480aec8b9a` / R70 prep `6308c8ecfdf2fc379e54f15552de71bf66ef094c` / R69 prep `7426a4789045b3b8554eb5fe17f9946baf3252d8` / R68 prep `c2b217216a8f6d4cf12b72e3606d7524b690d9b5` / R67 prep `0e96ec6c2f49fd6405cee95e3c12339480b11c66` / UH main `48dd79696d6875bdf8ad650ec67b614ef551efb2`; includes merged R61 `251cb36c2` octo-viginti-lane multi-stream phase-aware tuned prefetch arm, merged R59 `4330287c5` sex-viginti-lane multi-stream phase-aware tuned prefetch arm, merged R57 `54dc8b` phase-aware tuned prefetch arm, and earlier merged R58/R56/R54/R52/R49/R48/R47/R46/R45/R44/R43/R42/R41/R40/R39/R38/R37/R36/R35/R31/R30/R29/R28/R27/R26/R25/R24/R23/R21/R20/R19/R18/R17/R16/R15/R14/R12/R10/R8 arms); worktree
`/home/ctmar/work/wt/unbiased-halo/021761-auto`; scratch
`/home/ctmar/scratch/unbiased-halo/021761-auto`.  No `.codegraph/` in this
repo (targeted `rg`/reads only; flagged in handoff).

Card: **Track A depth — R87 multi-stream phase-aware prefetch arm on the REAL on-hand W1 LFM3 fixture**
(quality-neutral, exact-equivalent, bit-preserving; NO downloads, NO re-quantization/precision change).  Extends
the R16 forged upstream MoE expert-cache decode-only clean MEASURE harness on the real W1 `lfm3_q4.exl3pack`
fixture (`26` real matrix blobs byte-copied into the canonical QFN/qwen4exp `expert_layouts` v8 uniform layout)
with the R87 **multi-stream phase-aware tuned prefetch** arm: the cached arm's bounded cap-3 LRU slot set and the
O(1) direct-indexed slot table (`slot_of[blob_idx]`) are kept; the scheduler runs seventy-five prefetch streams
(`prefetch_streams=75`): primary stream (lane 0) for stream-priming and intra-phase adaptive refills of
`route[i+lookahead]` clamped to the current phase end, plus seventy-four dedicated phase lanes (lanes 1..74) assigned round-robin per phase boundary
(`lane = 1 + (boundary_index % 74)`) for bounded incoming-phase pair prefetches at `min(lookahead, 2)`
dispatches of each 16-dispatch block-8 phase boundary.  On top of the R85 triginta-unus-viginti-lane phase-aware tuned
scheduler, R87 **extends** to seventy-four dedicated phase lanes (triginta-tres-viginti-lane multi-stream) while keeping the tuned adaptive window/epoch policy: deeper
stream-primed start `initial_lookahead=3` (priming the window `[route[0], route[1], route[2]]`), tighter floor
`min_lookahead=2` / `max_lookahead=3`, and longer epochs `initial_epoch_dispatches=16` over tuned bounds
`[min_epoch_dispatches=8, max_epoch_dispatches=32]` (sync miss shrinks lookahead by 1 and halves epoch; prefetched
hit grows lookahead up to 3 and doubles epoch).  Each acquire waits on the prefetch-ready event before reading,
and victim-slot reuse waits on the victim's last-reader event (race-free).  Identical bytes are copied and the
seam arithmetic is untouched -> bitwise-exact parity vs resident/staged/cached arms.  Compared against resident,
staged, cached (R6 cap-3 LRU) and prefetch arms.  Exact numeric parity `rel<=0.02` (dequant `<=1e-3`),
cross-arm/repeat bitwise exact, dequant-once counters, fail-closed runtime + planted negctls (literal planted
macros `rc=1` including node2 S1 host-only smoke), switches 852/docs PASS, clean MEASURE floor>=20%,
`load_s`/`decode_tok_s`/H2D bytes reported separately, forged upstream refs cited, frozen PREREG + node2 S1
prevalidation receipt with `compile_jobs` for node2 pack-queue; cold review before node2 BUILD/MEASURE.

## 1. Frozen source identity (one row per file; checked non-tautologically by tool/tests)

| File | sha256 |
|---|---|
| `tools/exl3_expert_offload_decode_cache_prefetch_r87.py` | `0ea096c4ce21c227ff9131ffe9fd7b4831215a5cd3e897dbc45f159d1a0067d4` |
| `tools/exl3_expert_offload_decode_cache_prefetch_r87_probe.cu` | `34a678dc047157cfeb6ae5cb5aec04322b98d0bc0386c71092d968751b3f5ec0` |
| `tools/exl3_expert_offload_decode_cache_prefetch_r87_phase.py` | `2b8833a6dc2c44df1d26d7cc3fbf846d1fb1958a644f4ca6836c0378692715c3` |
| `tools/exl3_expert_offload_decode_cache_prefetch_r87_prereg.py` | `18cacab0ec93dfc1388f1db419997491432a0f0eb3f74187bf61aaeb283a5bf7` |
| `tools/exl3_expert_offload_decode_cache_prefetch_r87_prevalidate.py` | `2ee442d0700ffd68ff1be8bfab35bc0d177497e38e7c01ba4a5247de9fcd914b` |
| `tools/test_exl3_expert_offload_decode_cache_prefetch_r87.py` | `b886a9a41230da1500e28be3a0d9bf633c61c7a8c21d0ae3948f9b4906e01a53` |
| `tools/exl3_expert_offload_decode_cache_prefetch_r59.py` | `0d07b2f50d0b2568cbe793ec8c12140848c1d05de722d41d87f64cf78e9c8708` |
| `tools/exl3_expert_offload_decode_cache_prefetch_r59_probe.cu` | `7137cdf7aecfeb267ee4621cd2d7adae2d1c019a3a32cb0e3f47c1771e99d5a6` |
| `tools/exl3_expert_offload_decode_cache_prefetch_r59_phase.py` | `add710e9b8ea12110b0bb4c1be5fd235317fa453d335e6225abe8a4ef68cb236` |
| `tools/exl3_expert_offload_decode_cache_prefetch_r59_prereg.py` | `84f7dd63ded06c3ee11cebcaaf1780a087b77ed7e538c02b6f0b9319ccbabb93` |
| `tools/exl3_expert_offload_decode_cache_prefetch_r59_prevalidate.py` | `01070b52f717dfb578f1eb7b00c4a1bda119ff014c75c7df054afef66c088bfa` |
| `tools/test_exl3_expert_offload_decode_cache_prefetch_r59.py` | `45915f3d447ca545d2e6f3f2b0f8b8141883d4fab86c8c79914a83b2f783caf5` |
| `docs/EXL3_EXPERT_OFFLOAD_DECODE_CACHE_PREFETCH_R59_PREREG.md` | `d068fde26b96a665c977e6796f3449a93df4a036c7ae0b940ea4a3930702b162` |
| `tools/exl3_expert_offload_decode_cache_prefetch_r31.py` | `bcb8f5418210dc4a25eef496d266c716abeaf82de4350dc4fd176ea173ea3097` |
| `tools/exl3_expert_offload_decode_cache_prefetch_r31_probe.cu` | `f788005e0d210c32fd96267624918696ed7ca497907b51867e382dd677deffa0` |
| `tools/exl3_expert_offload_decode_cache_prefetch_r31_phase.py` | `d94f9e3baee442ae8687946343319f68da9dbc2b32a1033cc0425b616ae9b2df` |
| `tools/exl3_expert_offload_decode_cache_prefetch_r31_prereg.py` | `7a16e85c479c954167ace6322c52da9712ceae742ed192c003d6c59ff5db5653` |
| `tools/exl3_expert_offload_decode_cache_prefetch_r31_prevalidate.py` | `a592ae81c39914107594b202488ce2283e7594d786065388fd7453fb7281b6a5` |
| `tools/test_exl3_expert_offload_decode_cache_prefetch_r31.py` | `62ccff2eb6013df32ecb5fe800bb37bd56f6e066f3e508367eb4213a3e5a0897` |
| `docs/EXL3_EXPERT_OFFLOAD_DECODE_CACHE_PREFETCH_R31_PREREG.md` | `c9ad9178fb952aa244764314c9da8efdb3dd7528d207c5139caf08a9f2d337df` |
| `tools/exl3_expert_offload_decode_cache_prefetch_r30.py` | `8326dbc801bdc60a3c443f824501dfb1cd833abc370747bac15434413f6212ba` |
| `tools/exl3_expert_offload_decode_cache_prefetch_r30_probe.cu` | `73d478f142f5403b38f4318b000a9d522652db05e6ddc5b79f7a75393e0c6d81` |
| `tools/exl3_expert_offload_decode_cache_prefetch_r30_phase.py` | `d4ad32446c7fffec5bc4e0845a5e7bc833753af0ebcc7c7b5a0876f8576dcf67` |
| `tools/exl3_expert_offload_decode_cache_prefetch_r30_prereg.py` | `72161cea2b797c78239f0ce773a4173a04e42da4f1b444389bb719da04a3c8a8` |
| `tools/exl3_expert_offload_decode_cache_prefetch_r30_prevalidate.py` | `e009bfd45bb64d96fd48513c50afa55162afd88654bd968c520428507ec19e07` |
| `tools/test_exl3_expert_offload_decode_cache_prefetch_r30.py` | `c35bf17289cd7fb42984c76e9638a66bf689d50d0a916c5b5906db9a88a5f662` |
| `docs/EXL3_EXPERT_OFFLOAD_DECODE_CACHE_PREFETCH_R30_PREREG.md` | `f5daa89d0a89ea3896fd0c04fcdb46192d215e07bfcccf416bd897bc74617740` |
| `tools/exl3_expert_offload_decode_cache_prefetch_r28.py` | `70973789dbddb1a3c2377403fb876bc3d8dadb36031b5ff1d88b839d842f34ad` |
| `tools/exl3_expert_offload_decode_cache_prefetch_r28_probe.cu` | `5a267a6ba1ecfbf96f22e3125e2bf36d01ceac2bb49ebdb3750f7156beb3becf` |
| `tools/exl3_expert_offload_decode_cache_prefetch_r28_phase.py` | `13990a4b6061fe103698acf231e37529ab2d460508706d3d86b0bc7ea444810a` |
| `tools/exl3_expert_offload_decode_cache_prefetch_r28_prereg.py` | `ea6f7eecc637944e471d0318089eb9863aaa5206e8e94ae7a209c806ae2795fb` |
| `tools/exl3_expert_offload_decode_cache_prefetch_r28_prevalidate.py` | `c4fa5694ad9d5889d20312d10c67428302804ddb3da4a2b56466fe5794affb20` |
| `tools/test_exl3_expert_offload_decode_cache_prefetch_r28.py` | `77f7588665849589701d8aa5ff8d0f55a17fca60140e8e3428ca022e51a3ef35` |
| `docs/EXL3_EXPERT_OFFLOAD_DECODE_CACHE_PREFETCH_R28_PREREG.md` | `7644bcfbc02b31a1d5bfbfc826de54a6b2f57952cdede61e27a762b967550863` |
| `tools/exl3_expert_offload_decode_cache_prefetch_r27.py` | `f6105efc6ca47bc52645d3631fced5305c1415be5b8d52352a1cf405951314b2` |
| `tools/exl3_expert_offload_decode_cache_prefetch_r27_probe.cu` | `f2b742656f5d04ac86a456c68f6d4de7a232df579e30e0f4390260c8dd8ebce0` |
| `tools/exl3_expert_offload_decode_cache_prefetch_r27_phase.py` | `e9b82341527aa11e7c4dda5fee66ce89c0ca5bea5b699923f9c73caf5cabf622` |
| `tools/exl3_expert_offload_decode_cache_prefetch_r27_prereg.py` | `f7d89ef283f9937aafe8beb97bdd9cd1cab97c4b1a328a028e3de8485a29d1da` |
| `tools/exl3_expert_offload_decode_cache_prefetch_r27_prevalidate.py` | `3a09b2faebaec912b0b68fe3be73f6caf09c06cc82fe0037ab3bdf92507d7372` |
| `tools/test_exl3_expert_offload_decode_cache_prefetch_r27.py` | `d2f38b0587c314f66697d4215ae9cd7364e3082366283824d302a209b98e7e17` |
| `docs/EXL3_EXPERT_OFFLOAD_DECODE_CACHE_PREFETCH_R27_PREREG.md` | `46a6f6f8e19da10cf9559e5ef0a92ffef0aa5852d15ea72646c13dcbde091c5e` |
| `tools/exl3_expert_offload_decode_cache_prefetch_r26.py` | `e35eff616701971d6cac76b504617dd39e3a388473d3de8fab530ee55e2593e1` |
| `tools/exl3_expert_offload_decode_cache_prefetch_r26_probe.cu` | `36b66c92da84c71b4f3efddf42e08d8bae5a1bf7f07c3d32227ceb0cfeed573c` |
| `tools/exl3_expert_offload_decode_cache_prefetch_r26_phase.py` | `64c6126bb458a42f8dfb46fd96ac96e3b4341fd1371b0eb7d500784b09163111` |
| `tools/exl3_expert_offload_decode_cache_prefetch_r26_prereg.py` | `b3db8dc98c534d714715030e41a433264f7c73b8e80a3d0356a9d90bf096937c` |
| `tools/exl3_expert_offload_decode_cache_prefetch_r26_prevalidate.py` | `1c85c127751e7937c8a6466d310275f592ab9de8fdb94978c56639dc1f7f2526` |
| `tools/test_exl3_expert_offload_decode_cache_prefetch_r26.py` | `dcb1b0d0b5a3e33b507cf4197a38ca7bf893477aabf8bac8992b948a3cc549d5` |
| `docs/EXL3_EXPERT_OFFLOAD_DECODE_CACHE_PREFETCH_R26_PREREG.md` | `273028274f5d83c8b40667e3aa9e9c787bc9659a157d8b9f82a50a1d5760df53` |
| `tools/exl3_expert_offload_decode_cache_prefetch_r25.py` | `430a65dff7321c685b9548b4c036e7a14d4415f39b1af4722efb9f81c1483342` |
| `tools/exl3_expert_offload_decode_cache_prefetch_r25_probe.cu` | `804c9413afc3039f15099af5a16993dba3cb5f4c4f18a07ca12b22fccd65ed84` |
| `tools/exl3_expert_offload_decode_cache_prefetch_r25_phase.py` | `01ac9af9e6fe8065d7e9499d324a296954dd578b6edb1a8457240f542c8e9967` |
| `tools/exl3_expert_offload_decode_cache_prefetch_r25_prereg.py` | `555379eee2b2311a013ef7a723928c32f1c9611235c048b9c0797ceb31279105` |
| `tools/exl3_expert_offload_decode_cache_prefetch_r25_prevalidate.py` | `5b1ff479cb8977325ccafeaa240246641dc3fb6afc8b8eabd6616fbbd48ac746` |
| `tools/test_exl3_expert_offload_decode_cache_prefetch_r25.py` | `2488356f6f0cf9521dc65e6a2f9f888cbc625b17fc2c383ea25a8688dba814f2` |
| `docs/EXL3_EXPERT_OFFLOAD_DECODE_CACHE_PREFETCH_R25_PREREG.md` | `f57ef3c395f916d33284edb4ec249b7c3bff7007bbec3d56e32b3f3936594187` |
| `tools/exl3_expert_offload_decode_cache_prefetch_r24.py` | `3fae387b5f73a0f4793ab3737dd8db29c00f0dae9716de3ba18501c876b71c00` |
| `tools/exl3_expert_offload_decode_cache_prefetch_r24_probe.cu` | `b54701abad38ff40252f8f0b9118b4e7ddf7b0ba9faeaf5b798fb3c31798d5b9` |
| `tools/exl3_expert_offload_decode_cache_prefetch_r24_phase.py` | `3c30b83363a349c506e9c9af2b4d5eef1e1c09cbd9e7a31dc8f87ef3d0fd382e` |
| `tools/exl3_expert_offload_decode_cache_prefetch_r24_prereg.py` | `cc5934682fbc6afa253ebbfe9768a92a4de0324e7337425284ce73f5456e5da7` |
| `tools/exl3_expert_offload_decode_cache_prefetch_r24_prevalidate.py` | `0683f3ee0fbd07817ef7104dc7f728dbd8666d5a691a06087cbfc4db3e55c34a` |
| `tools/test_exl3_expert_offload_decode_cache_prefetch_r24.py` | `4a5fa0803fab2b503e30d0df81f6d331ed22698955bfcd3017d10bdb40aacfaa` |
| `docs/EXL3_EXPERT_OFFLOAD_DECODE_CACHE_PREFETCH_R24_PREREG.md` | `78833319e588477aaa290e3d39d8311022c3b606236e16d5327e64b72f5d7bb2` |
| `tools/exl3_expert_offload_decode_cache_prefetch_r23.py` | `36456f0b3a4cf831fffc1612b87b6223e753ccf17080d8a45b7122164e4965d3` |
| `tools/exl3_expert_offload_decode_cache_prefetch_r23_probe.cu` | `501af8d29c71cef1879e54be3450ef378c88f69c9b19e90bd59fbeda18116bdc` |
| `tools/exl3_expert_offload_decode_cache_prefetch_r23_phase.py` | `a3278e250238285a17d1d4b760ddfdb089c585a52754037cacc320793e955a1f` |
| `tools/exl3_expert_offload_decode_cache_prefetch_r23_prereg.py` | `549e39c1858f666286c2f3f7b967f0203a319bef9baa0d3ae1dbe166dc277ced` |
| `tools/exl3_expert_offload_decode_cache_prefetch_r23_prevalidate.py` | `f47c0ac042c52bd9f799c6bed6e28cab0dfb5e62780c8641980b4f9258f68b5e` |
| `tools/test_exl3_expert_offload_decode_cache_prefetch_r23.py` | `3a3ee2f8534d62f0cdd4600654d2665832154644742737109a87968c6ab9e84a` |
| `docs/EXL3_EXPERT_OFFLOAD_DECODE_CACHE_PREFETCH_R23_PREREG.md` | `cc096226b57427b534c047fba9f2dbd5bcfc4ae0c2816119ff3dafe3e5af20a3` |
| `tools/exl3_expert_offload_decode_cache_prefetch_r21.py` | `4e864fbc32548f79518a220116b0d58fb094246616e45bfdac40ab86dac1da60` |
| `tools/exl3_expert_offload_decode_cache_prefetch_r21_probe.cu` | `d29fcea1c8287fd034e9a603a88b1665ffde7278afa655c00425275cfd71ef32` |
| `tools/exl3_expert_offload_decode_cache_prefetch_r21_phase.py` | `fedaf1708033ca9a9ed7bd84754bd2d09f62ecc30c1b71198229cdac5e154fef` |
| `tools/exl3_expert_offload_decode_cache_prefetch_r21_prereg.py` | `e7e37e35faee1f447dc803a23ef534325b475b9aa472d0110c96136aaa9eb7c4` |
| `tools/exl3_expert_offload_decode_cache_prefetch_r21_prevalidate.py` | `86a84951dec10ba0cbabdc3e268cee8cf293ac786a9c2efbd5315da70f65b145` |
| `tools/test_exl3_expert_offload_decode_cache_prefetch_r21.py` | `0d2f375c4fe032ba7042d14a0689443ab47723c4205c93cdebaf0545715da6b1` |
| `docs/EXL3_EXPERT_OFFLOAD_DECODE_CACHE_PREFETCH_R21_PREREG.md` | `838a6944ac3d7733c835b0001dcb546a8f862eb4f700f31665be563d8e0164e0` |
| `tools/exl3_expert_offload_decode_cache_prefetch_r16.py` | `77aaf6a4ed5ee6aed446d29ab09e7b1c19249cdfba7bb28467001d32eca1a697` |
| `tools/exl3_expert_offload_decode_cache_prefetch_r16_probe.cu` | `3921b72aeda1d3916db5d5aafd5d201b66afe5ba67e33690d8c64cc3044f6bd1` |
| `tools/exl3_expert_offload_decode_cache_prefetch_r16_phase.py` | `a6595f84c0710fdc19afd6236598e5780dc70564edb4c1df1f46233dc5d40dc9` |
| `tools/exl3_expert_offload_decode_cache_prefetch_r16_prereg.py` | `4d8a18a4c28711d60a701f6036b3ddeab0c343042c070298d639db0f842b5996` |
| `tools/exl3_expert_offload_decode_cache_prefetch_r16_prevalidate.py` | `78289c85489cff8d535bf2dc30a6bdd8f5eb925c273a15990730fff1bfc6baec` |
| `tools/test_exl3_expert_offload_decode_cache_prefetch_r16.py` | `dd5736410bdc7abb016f525446d80fe80d2142c66008e6883a674350063b2787` |
| `docs/EXL3_EXPERT_OFFLOAD_DECODE_CACHE_PREFETCH_R16_PREREG.md` | `b6c0831917ee11bf4fba6ad60c2ad2f1f76f1eef2b49f635c2d731f425aeee9f` |
| `tools/exl3_expert_offload_decode_cache_prefetch_r14.py` | `bb4caaa7c4861717f104a2b8db0767dde6d41fe8084328478d05c628570743da` |
| `tools/exl3_expert_offload_decode_cache_prefetch_r14_probe.cu` | `c5fa69753c8601729b372f1b8b8a77669100c77ed946e7b7feda2d84eefc1f1c` |
| `tools/exl3_expert_offload_decode_cache_prefetch_r14_phase.py` | `8ffc408267716f999206a9624b8540757361b39d9b0e06eaf31af907a4739dec` |
| `tools/exl3_expert_offload_decode_cache_prefetch_r14_prereg.py` | `0958b2500e2c1270bb95ba0e88d74c9cbb14be7311084c0161e7af0d591e4bf3` |
| `tools/exl3_expert_offload_decode_cache_prefetch_r14_prevalidate.py` | `220ec72ac99ec5ffdcbd4d5ae282197ee94e206929fb509ae4fc05d5608080e9` |
| `tools/test_exl3_expert_offload_decode_cache_prefetch_r14.py` | `d47aabca6ab2e7ebe990e04322254039715661d9784ab95b699fb662bf46d5d9` |
| `docs/EXL3_EXPERT_OFFLOAD_DECODE_CACHE_PREFETCH_R14_PREREG.md` | `07d66470a5970053779e023695d39ff234cd2d6111df69eb8a90a59b660fc87e` |
| `tools/exl3_expert_offload_decode_cache_prefetch_r12.py` | `21b96f6495ac315c1d81c23a12c23366a55ad587377ae387d2de43224d701399` |
| `tools/exl3_expert_offload_decode_cache_prefetch_r12_probe.cu` | `2ac8811232c5098d0232cfc50112bb68f3645cfc9ff0fd1b6230d74a0c591eae` |
| `tools/exl3_expert_offload_decode_cache_prefetch_r12_phase.py` | `142730b917521b3573ff2758386a3528e19c737af30cafecb4047d7f5e7469be` |
| `tools/exl3_expert_offload_decode_cache_prefetch_r12_prereg.py` | `02eac9749b3f5a173dd65940e5d7dbbfac343290ae3141059e3ad4e4eb07562f` |
| `tools/exl3_expert_offload_decode_cache_prefetch_r12_prevalidate.py` | `5bde2297ea3d8fb82fb8cf974137a7e725274abce62b03aa2c96662ca5ff90dd` |
| `tools/test_exl3_expert_offload_decode_cache_prefetch_r12.py` | `a733c79ca8a0519bb71905bc56b60988abc201ebfb96aaa2242d87fc065ca989` |
| `docs/EXL3_EXPERT_OFFLOAD_DECODE_CACHE_PREFETCH_R12_PREREG.md` | `659ec2a9b3a01e3c82c26e12c72cccb5f521e64305b0f57add5ccaeff4f77726` |
| `tools/exl3_expert_offload_decode_cache_prefetch_r8.py` | `a10bd2dc8ace2e099058fc4a22a18151d63d5dc9c6467febdfec26d830248546` |
| `tools/exl3_expert_offload_decode_cache_prefetch_r8_probe.cu` | `becb6c88ab3588fbb1e3d298bafa7732fc4ece10ab8cda07b07ba467ecb4453b` |
| `tools/exl3_expert_offload_decode_cache_prefetch_r8_phase.py` | `c01fe8b917a761b4afb4fcde60c4ad34c836c99bf84f349d51eb506957454a6c` |
| `tools/exl3_expert_offload_decode_cache_prefetch_r8_prereg.py` | `b4d31a74511ea9f144fb3dc071a9fdee6b513b4b7dce72ce703590c425d8d40a` |
| `tools/exl3_expert_offload_decode_cache_prefetch_r8_prevalidate.py` | `14754caa03de4bdeb029cc3e674fa623a484270e3e0f1ae2c6f45222d09acb47` |
| `tools/test_exl3_expert_offload_decode_cache_prefetch_r8.py` | `fe025d193e1acdecf501aac4b31855abb233f86db843b30d59877e1587dc4cd6` |
| `docs/EXL3_EXPERT_OFFLOAD_DECODE_CACHE_PREFETCH_R8_PREREG.md` | `165160dcb9bab550dac1559e7d62a2461140e12beedb5274b0c0b180a2cb3cf9` |
| `tools/exl3_expert_offload_decode_cache_hitpath_r7.py` | `f83b0bf1ab9b7d3bc3f8e6ef4497abc9cc1355109a28fb650566f9433bb5c038` |
| `tools/exl3_expert_offload_decode_cache_hitpath_r7_probe.cu` | `f95501f755b5cec6c737f26e5b4e712401539cf345de27f9fc621cdd80f593c1` |
| `tools/exl3_expert_offload_decode_cache_hitpath_r7_phase.py` | `32bb959978c1ecf277a2170835497a2020d37a31a2779e8737953f5a972083aa` |
| `tools/exl3_expert_offload_decode_cache_hitpath_r7_prereg.py` | `5349660970fd89d1b992e908ba146db8e36baa5238fadbce5019947df2ad2ca7` |
| `tools/exl3_expert_offload_decode_cache_hitpath_r7_prevalidate.py` | `cb537a3d53507667ffe89d2828ed00484f7d790043a2f3d58f25a664c5e01747` |
| `tools/test_exl3_expert_offload_decode_cache_hitpath_r7.py` | `33b4ed2462d2847f2c0b37ce53871acca4b460f367e78fbac7a03a17a457cb19` |
| `docs/EXL3_EXPERT_OFFLOAD_DECODE_CACHE_HITPATH_R7_PREREG.md` | `0091be604f1eb95eb6ed9516811ed2302a4a56cf0958c2bb7c41fa82cb2e042d` |
| `tools/exl3_expert_offload_decode_cache_policy_r6.py` | `cb8b207931edd7355f7e46357de842a3a86572b6b6fd2f1663d1d4e8228c11e0` |
| `tools/exl3_expert_offload_decode_cache_policy_r6_probe.cu` | `78924eaafec8656e969979b085b7345d90226918520fd4c7890df92138abb97f` |
| `tools/exl3_expert_offload_decode_cache_policy_r6_phase.py` | `50ff323f5df6ae9e26349b5c514aedbc4e8a316cbc64d21c1e6e198ef766d30f` |
| `tools/exl3_expert_offload_decode_cache_policy_r6_prereg.py` | `90384633eb72024a82e2abbac2a33d74222a06e0f40d8c0e419d1125db5b9feb` |
| `tools/exl3_expert_offload_decode_cache_policy_r6_prevalidate.py` | `b672ea14313b4b765733a9b703cc4ec747749e0365c5385ae0147efb6dd49fde` |
| `tools/test_exl3_expert_offload_decode_cache_policy_r6.py` | `c5142699511d27a3938e35db1eca738626a112e672a3435524baaa07191d5139` |
| `docs/EXL3_EXPERT_OFFLOAD_DECODE_CACHE_POLICY_R6_PREREG.md` | `faa9175bdf250948a695c802c8771233f5fc39641f05e68a3639a2d16f3e02ce` |
| `tools/exl3_expert_offload_port.py` | `94d9eabaf1895e904448993be24d8f6fd4bab0af16f354c302830fc8d51b34e7` |
| `tools/exl3_expert_offload_port_probe.cu` | `55a43b9d269c3d0c9a3ccbd2ab644ce1acc9df29507e2ef96b051aa1848cabd5` |
| `tools/exl3_expert_offload_port_phase.py` | `3f2a1dfcabbbd6bc62f3e6970626c0a0c44789eac5917754c3d9b5e3b8921283` |
| `tools/exl3_expert_offload_port_prereg.py` | `2a2a3e318201f896b5acc2cdd8395d23ab401a11edc70e42777ebaaebb4e4f75` |
| `tools/exl3_expert_offload_port_prevalidate.py` | `19bcb97125a1ec502ad0a189dd6ef76ba46d763e09bc3461da896bd727cc768d` |
| `tools/test_exl3_expert_offload_port.py` | `76b7409ed95bc2a9545b1a945d64c32ae85bc18686ee4538ef97be2c781e727f` |
| `docs/EXL3_EXPERT_OFFLOAD_PORT_PREREG.md` | `526a46593ce1ba80ced0748b070fe8dfcc621412d9c5cb8d6b7b84e673e2705e` |
| `tools/exl3_expert_offload_bench.py` | `eeb70010af4114b2539447a3b58822c68dc75ee98b90229dfd614365f1c0ffa7` |
| `docs/EXL3_EXPERT_OFFLOAD_BENCH_PREREG.md` | `742f7f5ab630fbc970c792372a853c64adcef86e4c56d46d927ec8e7331d38b3` |
| `include/strata/prefill/exl3_qfn_model_attach.hpp` | `76244afc905f9b733ce251cdb45b7632f976e223d89d52301b431b2fb7db305c` |
| `src/prefill/exl3_qfn_model_attach.cpp` | `89504570a325fcb0c00f5ab9fb06982abcdbcc654f17ede802a266782dd21021` |
| `include/strata/prefill/exl3_prefill_wiring.hpp` | `ea999eaae80d68dfacbf9a32202a8452de83fbcedb37c0dd081ce399497c79ff` |
| `src/prefill/exl3_prefill_wiring.cpp` | `2545424300dba402eee2a7c1ea936e2a22ad6e6660d7c157fa3bdb6393982bde` |
| `include/strata/prefill/exl3_prompt.hpp` | `2dd478b4baa10324e6650ca81de39a707625e22f19c939c5b09902f56628d3a3` |
| `src/prefill/exl3_prompt.cpp` | `3964b11540780b72dd5b1b36733ba20346e993a295c8acf3623ae9ecba0fbf77` |
| `include/strata/prefill/exl3_integration.hpp` | `46d1365c5ca6af470e49074a9da6bc95fe683dcc478f4da203f7c67b91fdba53` |
| `src/prefill/exl3_integration.cpp` | `137d4c684c3ad55b1b452db627856937ab20d9c67223606e60a23549be2cb2c7` |
| `src/kernels/exl3_dequant_f16.cu` | `18a2f03e834f8b52e31ae3a5a9b933d0734274f6767b1d5ba835a1b51ef669b0` |
| `src/kernels/exl3_wave32.cu` | `2e97f7491f522c6c9f140297ce9772d38df2d7c28acd792cbfd1d09418ac4511` |
| `tools/exl3_qfn_model_attach.py` | `426cce559bbf927fa3fea6b2d707a3a3146111223f48363b768f6d88f0cee9ac` |
| `tools/exl3_qfn_validate.py` | `6360afe2197e324a06b0153d5714b4f7ca9b3a1d47fa62ba84b3510b0662aa5d` |
| `docs/EXL3_QFN_MODEL_ATTACH_PREREG.md` | `e178fa46f0dd00b537a92bc91630e0dc594a157258f1fdcbb25ea7f6bd5c0930` |

PREREG sha256 is bound separately (`prevalidation.prereg_sha256` == live
`docs/EXL3_EXPERT_OFFLOAD_DECODE_CACHE_PREFETCH_R87_PREREG.md` sha256; PREREG does not hash itself).  No
product/quant/precision code or switch changes: only new R87 benchmark tools/probe + this doc; prior R31/R30/R29/R28/R27/R26/R25/R24/R23/R21/R16/R14/R12/R8
`exl3_expert_offload_decode_cache_prefetch_r31*`, `..._r30*`, `..._r29*`, `..._r28*`, `..._r27*`, `..._r26*`, `..._r25*`, `..._r24*`, `..._r23*`, `..._r21*`, `..._r16*`, `..._r14*` / `..._r12*` / `..._r8*`, R7
`exl3_expert_offload_decode_cache_hitpath_r7*`, R6 `exl3_expert_offload_decode_cache_policy_r6*` harnesses and
`exl3_expert_offload_port*`, `exl3_qfn_model_attach*` canonical attach/guard/wiring and Wave32/loader sources
are consumed read-only.  Real W1 source pack identity is frozen in code and verified by the fixture builder:
`lfm3_q4.exl3pack` sha256 `70bd0b6c2cab0dd09f732f35b43e7a9b215dac739507df898e187d2b43cb73c0`, bytes
`1470208629`, 26 selected real matrix blobs each verified against the frozen per-blob sha256; selection identity
sha256 `bbac0e5a4f656d4d781f148a690aa885712b8eb9419a81988b0b1134f815a2c3`.  S1 prevalidation runs on node2 via `node2-run.py --mode script` (PA un-invert) and uses the deterministic mock W1-shaped source pack only for dry-run/prevalidation (mock
fixture sha256 `eadb42b9ab989d438829cf0b7acc09798064313339d73fbde5a54cfc5bba9c4b`, bytes `49500324`); the real
fixture sha256 is computed and recorded at gate time on node2 with bounds double-build byte equality + the frozen
per-blob sha256s + source pack sha256, and the gate validator fails closed unless `real_source_verified=true`
and `mock_source=false`.

## 2. Upstream / forged-path comparison (design source, attribution, license)

Standing principle (roadmap `docs/ROADMAP-v0.6.0.md`): for a proven performance gap, first adapt the proven
upstream/community implementation on this hardware rather than reinventing.  **No external source was copied or
downloaded into this tree; no network fetch / clone was performed** (PA GO required before any external
download).  Attribution/license headers are carried in the R87 probe file header.

| Source (project / file) | Pinned commit | License | Design elements | How adapted here |
|---|---|---|---|---|
| `vcruz305/exllamav3-amd` `README.strix-halo.md` | `e00ee9e2a` | MIT (per `~/house/deploy/upstreams.yaml`) | gfx1151 EXL3 expert/offload staging + cache design: host-resident expert store, bounded device slots, on-demand transfer, reuse of resident slots, prefetch/overlap of staged transfers | R87 keeps the cap-3 LRU slot set and O(1) direct-index hit path, and extends the R82 viginti-novem-viginti-lane phase-aware prefetch scheduler to seventy streams: primary side stream for depth-3 priming + intra-phase clamped adaptive `route[i+lookahead]` refills within lookahead [2,3], plus seventy-four dedicated phase lanes round-robined per boundary (`1 + (boundary_index % 74)`) for bounded incoming-phase pair preloads at 16-dispatch block-8 phase boundaries within `min(lookahead,2)`; tuned adaptive epoch [8,32] start 16; compressed EXL3 blob cached unchanged; no vendor file edited or copied |
| `turboderp-org/exllamav3` `master` | `4a6d9e225` | MIT (per upstreams.yaml) | EXL3 format/codec + expert cache/materialization anchor | consumed only through existing repo format loader/parity and seam kernels; unchanged |
| `CarouselAether/rocm_exl3` | **unresolved locally** — no local clone; exact commit requires clone/network -> pending PA GO; no source copied | verify before any reuse (no source copied) | ROCm EXL3 reference implementation (fused decode/staging/cache family) | Design-family reference only; no source copied, no threshold/fixture derived from it; any reuse requires PA GO + exact commit pin |

Honest scope note: this card does **not** add a new kernel or change precision/quantization; it is a
decode-only throughput+parity MEASURE harness exercising a bounded cap-3 deterministic LRU expert-cache hit-path
+ R87 multi-stream phase-aware tuned prefetch arm on real W1 LFM3 EXL3 matrix blobs (byte-copied, no
re-quantization).  No real weights or downloads in prep/S1; no real-model quality claim beyond the embedded parity
seam gates.  R87 adds a tuned multi-stream phase-aware scheduler (1 primary + 74 round-robin dedicated phase
lanes) on the 16-dispatch block-8 routing phases: the
deterministic decode exercise over cap-3 slots gives frozen `decode {hits:512, misses:0, evictions:61,
lookups:512, prefetches:64, prefetch_hits:64, adaptive_switches:0, epoch_switches:1,
final_epoch_dispatches:32, final_lookahead:3, phase_boundary_issues:62, stream_primary_issues:2,
stream_phase_issues:62, stream_phase_lane1_issues:2, stream_phase_lane2_issues:2,
stream_phase_lane3_issues:2, stream_phase_lane4_issues:2, stream_phase_lane5_issues:2,
stream_phase_lane6_issues:2, stream_phase_lane7_issues:2, stream_phase_lane8_issues:2,
stream_phase_lane9_issues:2, stream_phase_lane10_issues:2, stream_phase_lane11_issues:2,
stream_phase_lane12_issues:2, stream_phase_lane13_issues:2, stream_phase_lane14_issues:2, stream_phase_lane15_issues:2, stream_phase_lane16_issues:2, stream_phase_lane17_issues:2, stream_phase_lane18_issues:2, stream_phase_lane19_issues:2, stream_phase_lane20_issues:2, stream_phase_lane21_issues:2, stream_phase_lane22_issues:2, stream_phase_lane23_issues:2, stream_phase_lane24_issues:2, stream_phase_lane25_issues:2, stream_phase_lane26_issues:2, stream_phase_lane27_issues:2, stream_phase_lane28_issues:2, stream_phase_lane29_issues:2, stream_phase_lane30_issues:2, stream_phase_lane31_issues:2, stream_phase_lane32_issues:0, stream_phase_lane33_issues:0, stream_phase_lane34_issues:0, stream_phase_lane35_issues:0, stream_phase_lane36_issues:0, stream_phase_lane37_issues:0, stream_phase_lane38_issues:0, stream_phase_lane39_issues:0, stream_phase_lane40_issues:0, stream_phase_lane41_issues:0, stream_phase_lane42_issues:0, stream_phase_lane43_issues:0, stream_phase_lane44_issues:0, stream_phase_lane45_issues:0, stream_phase_lane46_issues:0, stream_phase_lane47_issues:0, stream_phase_lane48_issues:0, stream_phase_lane49_issues:0, stream_phase_lane50_issues:0, stream_phase_lane51_issues:0, stream_phase_lane52_issues:0, stream_phase_lane53_issues:0, stream_phase_lane54_issues:0, stream_phase_lane55_issues:0, stream_phase_lane56_issues:0, stream_phase_lane57_issues:0, stream_phase_lane58_issues:0, stream_phase_lane59_issues:0, stream_phase_lane60_issues:0, stream_phase_lane61_issues:0, stream_phase_lane62_issues:0, stream_phase_lane63_issues:0, stream_phase_lane64_issues:0, stream_phase_lane65_issues:0, stream_phase_lane66_issues:0, stream_phase_lane67_issues:0, stream_phase_lane68_issues:0, stream_phase_lane69_issues:0, stream_phase_lane70_issues:0, stream_phase_lane71_issues:0, stream_phase_lane72_issues:0, stream_phase_lane73_issues:0, stream_phase_lane74_issues:0, multi_stream:true, dual_stream:true, phase_aware:true, issues d1=0/d2=0/d3=0,
stream_prime_issues:2,
h2d:64*6316032 = 404226048}`; the cached arm's H2D remains `64*6316032 = 404226048` bytes.  H2D is counted
exactly (misses + prefetches) and reported separately from `load_s`/`decode_tok_s`.

## 3. Frozen real-blob QFN fixture / selection / fixed decode / arms (NEVER relaxed; fix lands in code)

- **Real W1 source pack (read-only, NO downloads):** `/home/ctmar/scratch/unbiased-halo/5d640a-path-a-prep/node2-gate/lfm3_q4.exl3pack`
  (secondary candidate `/home/ctmar/scratch/unbiased-halo/270c54-exl3-quant/lfm3_q4.exl3pack`), sha256
  `70bd0b6c2cab0dd09f732f35b43e7a9b215dac739507df898e187d2b43cb73c0`, bytes `1470208629`.  All selected real
  matrices are K=4 mul1 (`k2=8, cb=2`) EXL3 blobs; per-blob sha256 frozen in
  `tools/exl3_expert_offload_decode_cache_prefetch_r87.py` `REAL_MATRIX_SELECTION` (26 rows: 12 expert-role
  gate/up/down + 6 dense shared-expert + 4 dense q/o + 4 dense k/v 2048x512; frozen source selection sha256
  `bbac0e5a4f656d4d781f148a690aa885712b8eb9419a81988b0b1134f815a2c3`; no re-quantization, byte-for-byte copy).
- **Fixture geometry (deterministic canonical QFN/qwen4exp `UHX3PACK` v1):** `hidden_size=2048`,
  `num_hidden_layers=2`, `num_attention_heads=16`, `num_key_value_heads=4`, `head_dim=128`, `vocab_size=128`,
  `moe_intermediate_size=2048`, `num_experts=2`, `layer_types=["full_attention","full_attention"]`; canonical
  `expert_layouts` v8 uniform K=4 mul1 with expert blob bytes 6316032 each; frozen expert blob manifest
  `(0,0): 12221888/6316032/8/8`, `(0,1): 18537920/6316032/8/8`, `(1,0): 36858560/6316032/8/8`,
  `(1,1): 43174592/6316032/8/8`; total expert blob bytes `25264128`, max blob `6316032`.  Non-EXL3 surfaces
  are deterministic synthetic; double-build byte equality and QFN structural validation required.
- **Canonical attach/placement guards (a2b5a8, unchanged read-only):** unpack via `load_qfn_model_attach` with
  `stage_scheduled_blobs=true`, `max_scheduled_matrices=4`, `max_scheduled_bytes=16 MiB`,
  `require_canonical_expert_layouts=true`; `wire_qfn_model_attach`; uniform layout policy guards
  (`uniform_layout_verified`, `default_profile_allowed`, `peer_mode_allowed_uniform`,
  `uniform_cache_allowed_uniform`, `sized_cache_allowed`, `engine_staging_mismatch_refused`,
  `engine_staging_zero_refused`, `v8_peer_refusal_empty_uniform`, `v8_uniform_open_allowed`,
  `v8_sized_open_allowed`).
- **Fixed decode steps (frozen, decode-only):** decode `64 steps x 4 repeats`, 1 row/step, 2 layer dispatches/
  step with block-8 locality routing `expert = ((step // 8) + layer) % 2` over all 4 experts => **512 decode
  dispatches/arm**; `decode_tokens = decode_steps = 64`, `decode_tok_s = (64 * 4) / decode_s = 256 / decode_s`.
  Fixed deterministic FP16 activation input `0.2*sin(0.31*i + 0.7)` (max 64 rows device buffer).
- **Arm `resident`:** all 4 real expert blobs loaded once to device memory (resolver hook path, resolver
  calls == dispatches); H2D `{load:25264128, decode:0, total:25264128}`.
- **Arm `staged`:** pinned host real blobs + one bounded per-expert device staging slot filled by
  `hipMemcpyAsync` per dispatch (scheduled_blob path, zero resolver calls); H2D decode `512 * 6316032 =
  3233808384` bytes exact.
- **Arm `cached` (R6 forged upstream MoE expert-cache eviction/LRU policy baseline):** pinned host store for
  all 4 real experts + bounded GPU slots `max_slots=3`, `slot_bytes=6316032`, `max_cache_bytes=18948096`,
  policy `lru_deterministic`; lazy fill on first access, deterministic LRU eviction on miss, hits reuse cached
  slot with zero H2D, scheduled_blob slot path (zero resolver calls); frozen decode access
  `decode {hits:448, misses:64, evictions:61, lookups:512, h2d:404226048 (=64*6316032)}`,
  `used_bytes_max=18948096 == max_cache_bytes`.  Parity phase also runs the unchanged cap-3 LRU eviction
  exercise over sequence `{0,1,2,0,3,1,0,3,3}` (`hits=4, misses=5, evictions=2, h2d=31580160`) and
  exact-capacity cap-4 exercise over `{0,1,2,3,0,1,2,3}` (`hits=4, misses=4, evictions=0, h2d=25264128`),
  plus pair-sequence accounting over `[0,0,1,1,2,2,3,3]` (`hits=4, misses=4, evictions=0, h2d=25264128`).
  `used_bytes_max=18948096`.
- **Arm `prefetch` (R87 multi-stream phase-aware tuned, exact-equivalent):** same pinned host store + cap-3 LRU
  slot set/slot_bytes/max_cache_bytes + O(1) direct-indexed table `slot_of[blob_idx]`; deterministic tuned
  adaptive lookahead: `initial_lookahead=3`, `min_lookahead=2`, `max_lookahead=3`,
  `initial_epoch_dispatches=16`, `min_epoch_dispatches=8`, `max_epoch_dispatches=32`,
  `adaptive_epoch_dispatches=16`, `stream_priming=true`, `multi_stream=true`, `dual_stream=true`,
  `phase_aware=true`, `prefetch_streams=75`, `phase_len=16`, `phase_boundary_window=2`,
  `policy=multi_stream_phase_aware_tuned_adaptive_window_lru`; at decode start (inside timed region) prime
  `[route[0], route[1], route[2]]` (depth 3 initially) on the primary side stream via async H2D + per-slot
  prefetch-ready events; each dispatch `i` records its slot's last-reader event after compute launch, refills
  `route[i+lookahead]` (clamped to current phase end) on the primary stream if not resident (pick free slot else
  deterministic LRU victim; victim reuse waits on victim last-reader event), or near a phase boundary within
  `min(lookahead, phase_boundary_window)` issues both incoming-phase experts on that boundary's dedicated
  phase lane (`lane = 1 + (boundary_index % 74)`, round-robin over the 74 phase lanes);
  then updates adaptive epoch counters (synchronous miss => shrink lookahead toward min 2 and halve epoch down
  to 8; prefetched hit => grow lookahead up to 3 and double epoch up to 32; each change increments
  `lookahead_switches` / `epoch_switches`); next acquire waits on the prefetch-ready event before reading.
  Identical bytes/arithmetic; deterministic H2D.  Frozen decode access under block-8 routing: `decode
  {hits:512, misses:0, evictions:61, lookups:512, prefetches:64, prefetch_hits:64, adaptive_switches:0,
  epoch_switches:1, final_epoch_dispatches:32, final_lookahead:3, phase_boundary_issues:62,
  stream_primary_issues:2, stream_phase_issues:62, stream_phase_lane1_issues:2,
  stream_phase_lane2_issues:2, stream_phase_lane3_issues:2, stream_phase_lane4_issues:2,
  stream_phase_lane5_issues:2, stream_phase_lane6_issues:2, stream_phase_lane7_issues:2,
  stream_phase_lane8_issues:2, stream_phase_lane9_issues:2, stream_phase_lane10_issues:2,
  stream_phase_lane11_issues:2, stream_phase_lane12_issues:2, stream_phase_lane13_issues:2, stream_phase_lane14_issues:2, stream_phase_lane15_issues:2, stream_phase_lane16_issues:2, stream_phase_lane17_issues:2, stream_phase_lane18_issues:2, stream_phase_lane19_issues:2, stream_phase_lane20_issues:2, stream_phase_lane21_issues:2, stream_phase_lane22_issues:2, stream_phase_lane23_issues:2, stream_phase_lane24_issues:2, stream_phase_lane25_issues:2, stream_phase_lane26_issues:2, stream_phase_lane27_issues:2, stream_phase_lane28_issues:2, stream_phase_lane29_issues:2, stream_phase_lane30_issues:2, stream_phase_lane31_issues:2, stream_phase_lane32_issues:0, stream_phase_lane33_issues:0, stream_phase_lane34_issues:0, stream_phase_lane35_issues:0, stream_phase_lane36_issues:0, stream_phase_lane37_issues:0, stream_phase_lane38_issues:0, stream_phase_lane39_issues:0, stream_phase_lane40_issues:0, stream_phase_lane41_issues:0, stream_phase_lane42_issues:0, stream_phase_lane43_issues:0, stream_phase_lane44_issues:0, stream_phase_lane45_issues:0, stream_phase_lane46_issues:0, stream_phase_lane47_issues:0, stream_phase_lane48_issues:0, stream_phase_lane49_issues:0, stream_phase_lane50_issues:0, stream_phase_lane51_issues:0, stream_phase_lane52_issues:0, stream_phase_lane53_issues:0, stream_phase_lane54_issues:0, stream_phase_lane55_issues:0, stream_phase_lane56_issues:0, stream_phase_lane57_issues:0, stream_phase_lane58_issues:0, stream_phase_lane59_issues:0, stream_phase_lane60_issues:0, stream_phase_lane61_issues:0, stream_phase_lane62_issues:0, stream_phase_lane63_issues:0, stream_phase_lane64_issues:0, stream_phase_lane65_issues:0, stream_phase_lane66_issues:0, stream_phase_lane67_issues:0, stream_phase_lane68_issues:0, stream_phase_lane69_issues:0, stream_phase_lane70_issues:0, stream_phase_lane71_issues:0, stream_phase_lane72_issues:0, stream_phase_lane73_issues:0, stream_phase_lane74_issues:0,
  multi_stream:true, dual_stream:true,
  phase_aware:true, prefetch_issues_d1:0, prefetch_issues_d2:0, prefetch_issues_d3:0,
  stream_prime_issues:2, h2d:404226048 (=64*6316032)}`,
  `used_bytes_max=18948096`.  Parity pair-sequence `[0,0,1,1,2,2,3,3]` cap 4: `hits=8, misses=0, evictions=0,
  prefetches=4, prefetch_hits=4, switches=0, epoch_switches=0, final_epoch_dispatches=16, final_lookahead=3,
  issues d1=0/d2=0/d3=2, prime=2, h2d=25264128`.  Adaptive eviction boundary cap 3 over
  `{0,1,2,0,3,1,0,3,3}`: `hits=6, misses=3, evictions=4, prefetches=4, prefetch_hits=3, switches=0,
  epoch_switches=0, final_epoch_dispatches=16, final_lookahead=3, issues d1=0/d2=0/d3=1, prime=3,
  h2d=44212224 (=7*6316032)` (tuned initial lookahead 3 / epoch 16 fits within the 9-dispatch sequence).
  Exact-capacity boundary cap 4 over `{0,1,2,3,0,1,2,3}`: `hits=8, misses=0, evictions=0, prefetches=4,
  prefetch_hits=4, switches=0, epoch_switches=0, final_epoch_dispatches=16, final_lookahead=3,
  issues d1=0/d2=0/d3=1, prime=3, h2d=25264128`.  **Multi-stream phase-aware tuned parity exercise (cap 3,
  64-dispatch 4-phase 3-boundary sequence `[0,3]x8 + [1,2]x8 + [0,3]x8 + [1,2]x8`)**: `hits=64, misses=0,
  evictions=5, prefetches=8, prefetch_hits=8, h2d=50528256, used_bytes_max=18948096, switches=0,
  epoch_switches=1, final_epoch_dispatches=32, final_lookahead=3, phase_boundary_issues=6,
  stream_primary_issues=2, stream_phase_issues=6, stream_phase_lane1_issues=2, stream_phase_lane2_issues=2,
  stream_phase_lane3_issues=2, stream_phase_lane4_issues=0, stream_phase_lane5_issues=0,
  stream_phase_lane6_issues=0, stream_phase_lane7_issues=0, stream_phase_lane8_issues=0, stream_phase_lane9_issues=0, stream_phase_lane10_issues=0, stream_phase_lane11_issues=0, stream_phase_lane12_issues=0, stream_phase_lane13_issues=0, stream_phase_lane14_issues=0, stream_phase_lane15_issues=0, stream_phase_lane16_issues=0, stream_phase_lane17_issues=0, stream_phase_lane18_issues=0, stream_phase_lane19_issues=0, stream_phase_lane20_issues=0, stream_phase_lane21_issues=0, stream_phase_lane22_issues=0, stream_phase_lane23_issues=0, stream_phase_lane24_issues=0, stream_phase_lane25_issues=0, stream_phase_lane26_issues=0, stream_phase_lane27_issues=0, stream_phase_lane28_issues=0, stream_phase_lane29_issues=0, stream_phase_lane30_issues=0, stream_phase_lane31_issues=0, stream_phase_lane32_issues=0, stream_phase_lane33_issues=0, stream_phase_lane34_issues=0, stream_phase_lane35_issues=0, stream_phase_lane36_issues=0, stream_phase_lane37_issues=0, stream_phase_lane38_issues=0, stream_phase_lane39_issues=0, stream_phase_lane40_issues=0, stream_phase_lane41_issues=0, stream_phase_lane42_issues=0, stream_phase_lane43_issues=0, stream_phase_lane44_issues=0, stream_phase_lane45_issues=0, stream_phase_lane46_issues=0, stream_phase_lane47_issues=0, stream_phase_lane48_issues=0, stream_phase_lane49_issues=0, stream_phase_lane50_issues=0, stream_phase_lane51_issues=0, stream_phase_lane52_issues=0, stream_phase_lane53_issues=0, stream_phase_lane54_issues=0, stream_phase_lane55_issues=0, stream_phase_lane56_issues=0, stream_phase_lane57_issues=0, stream_phase_lane58_issues=0, stream_phase_lane59_issues=0, stream_phase_lane60_issues=0, stream_phase_lane61_issues=0, stream_phase_lane62_issues=0, stream_phase_lane63_issues=0, stream_phase_lane64_issues=0, stream_phase_lane65_issues=0, stream_phase_lane66_issues=0, stream_phase_lane67_issues=0, stream_phase_lane68_issues=0, stream_phase_lane69_issues=0, multi_stream=true, dual_stream=true, phase_aware=true, prime=2,
  issues d1=d2=d3=0`.  With `SKIP_PHASE_AWARENESS` the same exercise degrades to plain adaptive refill
  (`hits=62, misses=2, evictions=9, prefetches=10, phase_boundary_issues=0, h2d=10*6316032`) so the parity
  check fails rc=1; with `SKIP_MULTI_STREAM` all phase issues collapse onto lane 1 (`lane1=6, lane2=0,
  lane3=0, lane4=0, lane5=0, lane6=0, lane7=0, lane8=0, lane9=0, lane10=0, lane11=0, lane12=0, lane13=0, lane14=0, lane15=0, lane16=0, lane17=0, lane18=0, lane19=0, lane20=0, lane21=0, lane22=0, lane23=0, lane24=0, lane25=0, lane26=0, lane27=0, lane28=0, lane29=0, lane30=0, lane31=0, lane32=0, lane33=0, lane34=0, lane35=0, lane36=0, lane37=0, lane38=0, lane39=0, lane40=0, lane41=0, lane42=0, lane43=0, lane44=0, lane45=0, lane46=0, lane47=0, lane48=0, lane49=0, lane50=0, lane51=0, lane52=0, lane53=0, lane54=0, lane55=0, lane56=0, lane57=0, lane58=0, lane59=0, lane60=0, lane61=0, lane62=0, lane63=0, lane64=0, lane65=0, lane66=0, lane67=0, lane68=0, lane69=0, lane70=0, lane71=0, lane72=0, lane73=0, lane74=0`) so the parity multi-stream lane check fails rc=1; with `SKIP_DUAL_STREAM` all issues land on the
  primary lane (`stream_primary_issues=8, stream_phase_issues=0`) so the parity dual-stream check fails rc=1
  (parity-visible planted teeth).

## 4. Frozen numeric / MEASURE gates (NEVER relaxed; fix lands in code)

- **Numeric parity (device vs host CPU reference seam, all 4 experts at 8 rows, all 4 arms):** dequant
  `max_rel <= 1e-3`, gate/up->swiglu->down chain `max_rel <= 2e-2`, cached arm `max_rel <= 2e-2`, prefetch arm
  `max_rel <= 2e-2`, all finite; repeat dispatch bitwise identical (`gu16`/`down16`/`down_acc` memcmp) for
  resident, staged, cached and prefetch; cross-arm bitwise identical across all pairs; parity rows detail (4
  rows) all thresholds/repeat/cross-arm/cached_rel/prefetch_rel/ok; dequant-once per dispatch `dequant_calls
  == 1, gemm_calls == 2, swiglu_calls == 1`; aggregate parity dequant 32 / GEMM 64 / swiglu 32 (4 experts x 4
  arms x 2 repeats); per arm decode 512 dispatches => dequant 512 / GEMM 1024 / swiglu 512; resolver calls
  resident == 512, staged/cached/prefetch == 0.
- **Decode-only throughput MEASURE:** `measure.pass_class == "MEASURE"`, `decode_steps == 64`,
  `decode_repeats == 4`, `decode_dispatches == 512`, `decode_tokens == 64`; each arm `decode_s > 0`,
  `decode_tok_s > 0` finite (equals 256/decode_s within validator tolerance), `load_s > 0` per arm
  (`load_s.{resident,staged,cached,prefetch}` match arm `load_s`, `pack_guard_s > 0`); **no `prefill` block**
  in the decode-only measure (validator refuses one).  Frozen comparison gate: `cache_decode_not_slower ==
  true` (`cached.decode_tok_s >= staged.decode_tok_s`), `prefetch_decode_not_slower_than_staged == true`
  (`prefetch.decode_tok_s >= staged.decode_tok_s`), `comparison.ok == true`.  H2D bytes exact per PREREG §3
  (`resident {load:25264128,decode:0,total:25264128}`, `staged {load:0,decode:3233808384,total:3233808384}`,
  `cached {load:0,decode:404226048,total:404226048}`, `prefetch {load:0,decode:404226048,total:404226048}`);
  cache block config exact (cap-3, `lru_deterministic`) and aggregate counters exact (`decode_hits=448,
  decode_misses=64, decode_evictions=61, decode_lookups=512`, `used_bytes_max=18948096`); prefetch_cache block
  config exact (cap-3, `multi_stream_phase_aware_tuned_adaptive_window_lru`, `initial_lookahead=3`,
  `min_lookahead=2`, `max_lookahead=3`, `initial_epoch_dispatches=16`, `min_epoch_dispatches=8`,
  `max_epoch_dispatches=32`, `adaptive_epoch_dispatches=16`, `final_epoch_dispatches=32`,
  `final_lookahead=3`, `epoch_switches=1`, `phase_len=16`, `phase_boundary_window=2`,
  `stream_priming=true`, `multi_stream=true`, `dual_stream=true`, `phase_aware=true`,
  `prefetch_streams=75`,
  `hitpath=direct_indexed_slot_of`, `prefetch_stream=true`) and aggregate counters exact (`decode_hits=512,
  decode_misses=0, decode_evictions=61, decode_lookups=512, decode_prefetches=64, decode_prefetch_hits=64,
  adaptive_switches=0, decode_prefetch_issues_d1=0, decode_prefetch_issues_d2=0, decode_prefetch_issues_d3=0,
  decode_stream_prime_issues=2, decode_phase_boundary_issues=62, decode_stream_primary_issues=2,
  decode_stream_phase_issues=62, decode_stream_phase_lane1_issues=2,
  decode_stream_phase_lane2_issues=2, decode_stream_phase_lane3_issues=2,
  decode_stream_phase_lane4_issues=2, decode_stream_phase_lane5_issues=2,
  decode_stream_phase_lane6_issues=2, decode_stream_phase_lane7_issues=2,
  decode_stream_phase_lane8_issues=2, decode_stream_phase_lane9_issues=2,
  decode_stream_phase_lane10_issues=2, decode_stream_phase_lane11_issues=2,
  decode_stream_phase_lane12_issues=2, decode_stream_phase_lane13_issues=2, decode_stream_phase_lane14_issues=2, decode_stream_phase_lane15_issues=2, decode_stream_phase_lane16_issues=2, decode_stream_phase_lane17_issues=2, decode_stream_phase_lane18_issues=2, decode_stream_phase_lane19_issues=2, decode_stream_phase_lane20_issues=2, decode_stream_phase_lane21_issues=2, decode_stream_phase_lane22_issues=2, decode_stream_phase_lane23_issues=2, decode_stream_phase_lane24_issues=2, decode_stream_phase_lane25_issues=2, decode_stream_phase_lane26_issues=2, decode_stream_phase_lane27_issues=2, decode_stream_phase_lane28_issues=2, decode_stream_phase_lane29_issues=2, decode_stream_phase_lane30_issues=2, decode_stream_phase_lane31_issues=2, decode_stream_phase_lane32_issues=0, decode_stream_phase_lane33_issues=0, decode_stream_phase_lane34_issues=0, decode_stream_phase_lane35_issues=0, decode_stream_phase_lane36_issues=0, decode_stream_phase_lane37_issues=0, decode_stream_phase_lane38_issues=0, decode_stream_phase_lane39_issues=0, decode_stream_phase_lane40_issues=0, decode_stream_phase_lane41_issues=0, decode_stream_phase_lane42_issues=0, decode_stream_phase_lane43_issues=0, decode_stream_phase_lane44_issues=0, decode_stream_phase_lane45_issues=0, decode_stream_phase_lane46_issues=0, decode_stream_phase_lane47_issues=0, decode_stream_phase_lane48_issues=0, decode_stream_phase_lane49_issues=0, decode_stream_phase_lane50_issues=0, decode_stream_phase_lane51_issues=0, decode_stream_phase_lane52_issues=0, decode_stream_phase_lane53_issues=0, decode_stream_phase_lane54_issues=0, decode_stream_phase_lane55_issues=0, decode_stream_phase_lane56_issues=0, decode_stream_phase_lane57_issues=0, decode_stream_phase_lane58_issues=0, decode_stream_phase_lane59_issues=0, stream_phase_lane60_issues=0, stream_phase_lane61_issues=0, stream_phase_lane62_issues=0, stream_phase_lane63_issues=0, stream_phase_lane64_issues=0, stream_phase_lane65_issues=0, stream_phase_lane66_issues=0, stream_phase_lane67_issues=0, stream_phase_lane68_issues=0, stream_phase_lane69_issues=0, stream_phase_lane55_issues=0, stream_phase_lane56_issues=0, stream_phase_lane57_issues=0, stream_phase_lane58_issues=0, stream_phase_lane59_issues=0,
  decode_h2d_bytes=404226048, h2d_bytes_exact=true`,
  `used_bytes_max=18948096`).
- **Fail-closed negctls (named):**
  - Runtime (15, each refused/ok): `missing_pack`, `truncated_pack`, `short_staged_blob`, `missing_expert`,
    `unknown_layer`, `uniform_engine_blob_mismatch_refused`, `uniform_engine_zero_blob_refused`,
    `cache_max_bytes_exceeded_refused`, `cache_oversized_slot_refused`, `cache_unknown_expert_refused`,
    `cache_capacity_zero_refused`, `cache_short_blob_refused`, `prefetch_unknown_expert_refused`,
    `prefetch_oversized_blob_refused`, `prefetch_capacity_zero_refused`.
  - Planted compile macros (12 binaries, each MUST exit **rc=1**):
    `STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_ALLOW_SHORT_STAGED_BLOB`,
    `...SKIP_CROSS_ARM_PARITY`, `...SKIP_REPEAT_BITWISE`, `...SKIP_UNIFORM_GUARDS`, `...SKIP_DEQUANT_ONCE`,
    `STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_DECODE_CACHE_PREFETCH_R87_ALLOW_CACHE_OVERFLOW`,
    `...SKIP_PREFETCH_HIT_ACCOUNTING`, `...SKIP_ADAPTIVE_LOOKAHEAD`, `...SKIP_ADAPTIVE_EPOCH_TUNING`,
    `...SKIP_PHASE_AWARENESS`, `...SKIP_DUAL_STREAM`, `...SKIP_MULTI_STREAM`.
  - **Parity-visible teeth:** each planted binary is run in `--mode parity` on node2 planted phase.
    `SKIP_PHASE_AWARENESS` disables the phase-boundary pair preload and intra-phase clamp, which changes the
    R87 multi-stream phase-aware parity exercise (`hits 64->62, misses 0->2, evictions 5->9, prefetches 8->10,
    phase_boundary_issues 6->0, h2d 8->10 blob`) and fails `prefetch_phase_boundary_ok` (`parity rc=1`);
    `SKIP_MULTI_STREAM` collapses the seventy-four dedicated phase lanes onto lane 1 (`lane1 2->6, lane2 2->0,
    lane3 2->0, lane4 2->0, lane5 2->0, lane6 2->0, lane7 2->0, lane8 2->0, lane9 2->0, lane10 2->0, lane11 2->0, lane12 2->0, lane13 2->0, lane14 2->0, lane15 2->0, lane16 2->0, lane17 2->0, lane18 2->0, lane19 2->0, lane20 2->0, lane21 2->0, lane22 2->0, lane23 2->0, lane24 2->0, lane25 2->0, lane26 2->0, lane27 2->0, lane28 2->0, lane29 2->0, lane30 2->0, lane31 2->0, lane32 0->0, lane33 0->0, lane34 0->0, lane35 0->0, lane36 0->0, lane37 0->0, lane38 0->0, lane39 0->0, lane40 0->0, lane41 0->0, lane42 0->0, lane43 0->0, lane44 0->0, lane45 0->0, lane46 0->0, lane47 0->0, lane48 0->0, lane49 0->0, lane50 0->0, lane51 0->0, lane52 0->0, lane53 0->0, lane54 0->0, lane55 0->0, lane56 0->0, lane57 0->0, lane58 0->0, lane59 0->0, lane60 0->0, lane61 0->0, lane62 0->0, lane63 0->0, lane64 0->0, lane65 0->0, lane66 0->0, lane67 0->0, lane68 0->0, lane69 0->0`) and fails `prefetch_phase_boundary_ok` (`parity rc=1`); `SKIP_DUAL_STREAM` collapses all
    streams to the primary lane (`stream_primary_issues 2->8, stream_phase_issues 6->0`) and fails
    `prefetch_phase_boundary_ok` (`parity rc=1`);
    `SKIP_ADAPTIVE_LOOKAHEAD` disables prefetch issuing (frozen counters fail);
    `SKIP_ADAPTIVE_EPOCH_TUNING` pins epoch length 16 (decode/pb64 final epoch 32->16 fails);
    `SKIP_PREFETCH_HIT_ACCOUNTING` forces hit accounting false; `ALLOW_CACHE_OVERFLOW` clears runtime refusal
    negctls.  All 12 planted macros are additionally wired in `--mode negctl-smoke` (host-only literal macro
    guard).
  - **S1 planted-macro rc1 smoke:** on node2 a cheap host-only tiny macro-guard executable compiled with
    `g++ -O0` is source-checked to match the probe `--negctl-smoke` guard chain; normal exits rc=0 and each
    literal `-D<planted macro>` binary exits rc=1 (12/12); recorded `s1_planted_macro_rc1_smoke.ok=true` in the
    prevalidation receipt; full GPU parity planted teeth are exercised on node2 planted phase (each rc=1).
- **Switches / docs:** `python3 tools/check_switches.py .` PASS **852 registered == 852 literal reads,
  ceiling 852, zero new env switches** (benchmark opt-in tooling outside include/src/frontend); doc citations
  PASS.
- **Clean MEASURE isolation + GPU floor (driver-owned boundary around `measure` ONLY):** driver runs
  `bash ~/scripts/node2-test-mode.sh enter` + pauses node1 `house-dashboard.service` BEFORE measure and always
  runs `node2-test-mode.sh exit` + restarts `house-dashboard.service` in `finally`; `measure` refuses
  fail-closed unless `EXL3_OFFLOAD_ISOLATED=1` set by the driver.  `build`/`parity`/`planted` run OUTSIDE
  isolation.  The `measure` gpu_gate receipt MUST have `exit_code==0`, `samples_n>=1`,
  `psi_mem_avg10_max<=5.0`, `mem_available_min_gib>=2.0`, `gpu_busy_pct.mean>=20.0`, `gpu_active_ratio>=0.5`,
  no `LOW_GPU_UTIL`/`NO_GPU_SENSOR`/`LOW_GPU_ACTIVE_RATIO` flags.  Aggregate gate receipt records
  `isolation_verified:true` + isolation block (`driver_owned:true`, `phase_scope:"measure_only"`,
  `cleanup_verified`, `hud_paused`, `hud_restored`, `targets_clear`, `enter_rc==0`, `status_rc==0`,
  `hud_stop_rc==0`, `exit_rc==0`, `hud_start_rc==0`, `stopped_services`, `psi_max<=5.0`, `window_ack`, `utc`).
  Outer `driver-all` wrapper is a MIXED non-measured wrapper marked
  `non_measured_outer_wrapper_build_plus_measure_not_floor_gated`; floor is gated on the inner `measure`
  receipt.
- **Gate receipt validator fail-closed:** validates gate/mode/pass_class, fixture real-source identity (frozen
  W1 source pack sha256/bytes + selection identity sha256 + real_source_verified true + mock_source false +
  double-build deterministic), model_config/fixed_config, frozen expert blob manifest, parity thresholds/
  repeat/cross-arm/cached/prefetch/cache parity+LRU+adaptive-prefetch counters/4 rows + R87 multi-stream
  phase-aware tuned parity exercises, 15 runtime negctls, DECODE-ONLY measure fixed decode config/counters/H2D
  exact/cache cap-3 config & frozen counters/prefetch cache cap-3 multi-stream phase-aware tuned config & frozen
  counters/comparison, planted rc=1 list, switches 852, doc citations, prevalidation block (full_compile,
  admission_ready, source_identity live-hash match, binaries, hipcc_compile_only, sdk_fields, scripts,
  isolation/gpu_gate), and PREREG §1 live hashes (non-tautological); falsy-zero safe; refuses any prefill perf
  block.

## 5. Node2 S1 prevalidation (PA un-invert) + pack-queue compile jobs

- **Node2 S1 (via `node2-run.py --mode script`; NO heavy prebuild compile):** py_compile, unit tests (zero skips), switches 852,
  doc citations, frozen PREREG baseline-hash check, deterministic mock-source W1-shaped QFN fixture + selection
  + uniform real-blob expert manifest, driver dry-run, aggregate receipt round-trip + falsy-zero + mutation
  negctls, missing/truncated pack refusals, node2 compile-only `hipcc -fsyntax-only` on the `.cu` probe
  (`hipcc-prep-check.py --machine ""`, TheRock-7.14.1 gfx1151), pinned single-kit SDK fields + runtime-resolved
  libhipblas negctl, parallel setup (`setup_s`/`threads`, jobs capped <= 6), host-only literal
  planted-macro rc1 smoke (12/12), and `compile_jobs` (`id`, `n_tu`, `est_wall_s`, `s1_receipt`, `cmd`, `cwd`)
  reported for the node2 pack-queue full_compile BUILD job (25 TUs: 12 core + probe + 12 planted; 13 binaries),
  with base source sha `3ed2515c69cab4c527b03a4ce1d743ca0edd557d` and actual current HEAD
  commit `source_head` (`git rev-parse HEAD` recorded at receipt time) recorded in the receipt and
  compile_jobs.  S1 receipt is `ok:true`, `compile_mode:"lightweight_node3_prevalidation"`,
  `admission_ready:false`; it is sha-bound and copied to
  `~/scratch/unbiased-halo/021761-expert-offload-decode-cache-prefetch-r87/prevalidation/<tool_sha>.json`
  + `~/house/receipts/prevalidation/<tool_sha>.json`.
- **S2 (node2 authoritative):** BUILD-slot `full_compile` prevalidation (`--prevalidate --window-ack <GO-id>`)
  + clean MEASURE gate (`--stage all --window-ack <GO-id>`); requires cold review APPROVE first.

## 6. Commands (frozen one-command scripted pass)

```
# node2 S1 prevalidation via node2-run.py --mode script (mock source; no GPU/real weights; compile-only hipcc + host-only planted smoke)
python3 tools/exl3_expert_offload_decode_cache_prefetch_r87_prevalidate.py

# node2 cold-review-gated gate (real W1 source pack read-only; driver-owned isolation)
python3 tools/exl3_expert_offload_decode_cache_prefetch_r87_prereg.py --window-ack <GO-id> --stage all --gate-out <gate-out>
```
