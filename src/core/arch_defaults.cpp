// src/core/arch_defaults.cpp - see include/strata/core/arch_defaults.hpp.
#include "strata/core/arch_defaults.hpp"

#include "strata/kernels/gfx_arch.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::core {

std::vector<std::pair<std::string, std::string>> arch_default_env(const char* gcn_arch) {
    std::vector<std::pair<std::string, std::string>> t;
    if (strata::kernels::gfx_arch_is_gfx12(gcn_arch)) {
        // gfx1200 / gfx1201 (RDNA4): only the PROMPT half of the gfx1151 table.  Reported exact (identical answers) on an R9700
        // in #1478 and re-checked bitwise here (notes-142-amd.md); the decode half measured slower on that card, so it stays out.
        // STRATA_HCD_EXACT is left out: it needs the gfx1151 hipBLASLt tuning table, finds none on gfx12, says so on every start
        // and does nothing (measured: with and without it identical, 0.0 to +0.1%).
        // STRATA_GDN_CONVL2 is AMD-only on purpose: it is not bitwise on CUDA 13.3 sm_120 (#1522), and this table is never
        // consulted by a CUDA build.
        const char* off12 = std::getenv("STRATA_GFX12_DEFAULTS");
        if (off12 != nullptr && off12[0] == '0') return t;
        t = {
            {"STRATA_GDN_HEAD", "1"},
            {"STRATA_GDN_PP", "2"},
            {"STRATA_GDN_CONVL2", "1"},
            {"STRATA_GDN_NOY", "1"},
            {"STRATA_CVEC_FUSE", "1"},
        };
        return t;
    }
    if (!strata::kernels::gfx_arch_is_gfx1151(gcn_arch)) return t;
    const char* off = std::getenv("STRATA_GFX1151_DEFAULTS");
    if (off != nullptr && off[0] == '0') return t;
    // Exact (bitwise) on Aurora, each with its measured gain in aurora_s23.md:
    t = {
        // prompt
        {"STRATA_GDN_HEAD", "1"},        // the GDN recurrence, four lanes a column + the grid-stride norm (S23)
        {"STRATA_GDN_PP", "2"},          //   two columns per lane: 64K prompt +2.9% (stream A, round 2)
        {"STRATA_GDN_CONVL2", "1"},      // conv + q/k L2 norm in one kernel: 64K -0.3 s (stream A)
        {"STRATA_GDN_NOY", "1"},         // no dead FP32 store of the norm (stream A)
        {"STRATA_CVEC_FUSE", "1"},       // a steered layer's write, control vector and next norm in one pass (S23)
        {"STRATA_HCD_EXACT", "1"},       // the HC down GEMM in hipBLASLt solution 1176's k order: 64K +1.8% (stream S)
        {"STRATA_PF_PAD", "1"},          // padded GEMM row strides (acts with STRATA_PF_GEMM; inert without it) (S23)
        // halo-opt-6a (docs/HALO-OPT6-STRIX-AUDIT.md Rank 1): the dense prompt GEMMs on the RDNA3.5 WMMA kernels
        // from 64 tokens, with the Q8_0 weights dequantized inline (no 50-60 MiB/layer FP16 scratch image), and the
        // hipBLASLt calibration table resolved automatically beside the binary.  These two are the gfx1151
        // fast-prefill profile the launch script used to export by hand (docs/STRIX_HALO.md); they are NOT bitwise
        // against the bare defaults (another k order, tuned hipBLASLt kernels), ride the same KLD/ABBA gate the
        // hand-tuned launch passed, and both go away with STRATA_GFX1151_DEFAULTS=0 or their own =0.
        {"STRATA_PF_GEMM", "1"},         // the prompt's FP16 dense GEMMs on the 128 x 256 WMMA kernels (S23) from
                                         //   STRATA_PF_GEMM_MIN_T (default 64; halo-opt-6a decoupled them from
                                         //   STRATA_PF_SWITCH_MIN_T, which now gates only the HC/pad switches)
        {"STRATA_HIPBLASLT_AUTO", "1"},  // find tools/hip/gfx<arch>-hipblaslt-<version>.txt beside the binary when
                                         //   STRATA_HIPBLASLT_TUNING is not exported; no matching file, no change
        {"STRATA_TOPK_REG_MIN_BLOCKS", "4096"},   // the register top-k from 16K cells, not 28K: same ids; per 2,048 queries the ref takes 1.0 / 2.4 / 3.9 ms at 16K / 20K / 24K cells, the scan 0.87 / 0.93 / 1.00
        // decode
        {"STRATA_Q8_PACKED", "1"},       // the packed Q8_0 decode layout: +2.3% (S26)
        {"STRATA_Q6_PACKED", "1"},       // the packed Q6_K heads (S26)
        {"STRATA_MMVF_ROWS", "1"},       // bf16 multi-row GEMV, 4 rows per block (S25)
        {"STRATA_ATTN_LANECELL", "1"},   // decode attention scores, one cell per thread (S25)
        {"STRATA_QSA_DECODE_WMMA", "1"}, // gfx1151 RDNA3.5 WMMA decode attention (KV_MODE=1)
        // unbiased-halo:418925 (gfx1151 ABBA + no-MTP kernel-only receipt): d4 is flat on pure kernel
        // (-0.015% to -0.15% tok/s across canary_math..92.6k), breaks v0.4.8 exact numerics on 4/5 prompts,
        // and regresses MTP acceptance; default to bitwise i8 WMMA while keeping STRATA_QSA_DECODE_D4=1 opt-in.
        {"STRATA_QSA_DECODE_D4", "0"},
        {"STRATA_EXPERT_V2", "1"},       // the grouped decode experts, IQ3_S gate/up + IQ4_NL down (S26)
        {"STRATA_TSUM", "1"},            // several warp sums as one transposed butterfly (S26)
        {"STRATA_LFUSE", "1"},           // fewer launches around the shared expert and the KV append (S26)
        {"STRATA_GDN_SPLIT", "1"},       // the GDN step over 4 blocks per head (S25/S26)
        {"STRATA_QFUSE", "1"},           // activation q8_1 images written by their producers (S26)
        {"STRATA_PLE_BATCH", "1"},       // the verify window's PLE key / value projections at once (S25)
        {"STRATA_SH_STREAM", "1"},       // the shared expert on its own stream: decode +1.8% / +6.7% (UD-Q4_K_XL) (140-m)
        // unbiased-halo:b3303e (ABBA-proven bitwise gfx1151 batch defaults)
        {"STRATA_BATCH_ATTN_ROWS", "1"},
        {"STRATA_BATCH_GDN_GROUPS", "1"},
        {"STRATA_QSA_SLOTS", "1"},
    };
    return t;
}

std::vector<std::string> apply_arch_defaults(const char* gcn_arch) {
    std::vector<std::string> set;
    std::vector<std::pair<std::string, std::string>> applied;
    for (const auto& kv : arch_default_env(gcn_arch)) {
        if (std::getenv(kv.first.c_str()) != nullptr) continue;   // the user's setting wins, whatever it is
#if defined(_WIN32)
        _putenv_s(kv.first.c_str(), kv.second.c_str());
#else
        setenv(kv.first.c_str(), kv.second.c_str(), 0);
#endif
        set.push_back(kv.first);
        applied.push_back(kv);
    }
    if (!applied.empty()) {
        const bool g12 = strata::kernels::gfx_arch_is_gfx12(gcn_arch);
        std::fprintf(stderr, "strata: %s: %zu exact speed switches on by default (%s=0 turns "
                             "them off; a switch you set is kept): ",
                     g12 ? "gfx12 (RDNA4)" : "gfx1151 (Strix Halo)", applied.size(),
                     g12 ? "STRATA_GFX12_DEFAULTS" : "STRATA_GFX1151_DEFAULTS");
        for (size_t i = 0; i < applied.size(); ++i) {
            const auto& kv = applied[i];
            if (kv.second == "1")
                std::fprintf(stderr, "%s%s", i ? " " : "", kv.first.c_str() + 7);
            else
                std::fprintf(stderr, "%s%s=%s", i ? " " : "", kv.first.c_str() + 7, kv.second.c_str());
        }
        std::fprintf(stderr, "\n");
    }
    return set;
}

}  // namespace strata::core
