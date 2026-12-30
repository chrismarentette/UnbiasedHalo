// src/prefill/exl3_prompt.cpp - host-side orchestration of the EXL3 prompt path hooks.
//
// No device calls live here: the kernel/loader workstreams plug their launches into Exl3PromptHooks, and
// this file enforces the validate -> resolve -> dequantize-once -> GEMM(gate/up) -> swiglu -> GEMM(down)
// order and the existing FP16 expert-path layout contract.
#include "strata/prefill/exl3_prompt.hpp"

namespace strata::prefill::exl3 {

bool run_exl3_prompt_expert(const PromptRun& run, const Exl3PromptHooks& hooks, PromptRunStats& stats,
                            std::string* err) {
    stats = PromptRunStats{};
    auto fail = [&](const std::string& why) {
        if (err) *err = why;
        return false;
    };
    if (run.layout == nullptr) return fail("exl3 prompt: null expert dequant layout");
    if (run.layer < 0 || run.expert < 0) return fail("exl3 prompt: negative layer/expert");
    if (run.routed_rows < 0) return fail("exl3 prompt: negative routed_rows");

    const DequantPlan plan = plan_exl3_expert_dequant(*run.layout, run.n_embd, run.n_ff,
                                                      run.gu_capacity_bytes, run.down_capacity_bytes);
    if (!plan.eligible) return fail("exl3 prompt: " + plan.reason);
    if (!hooks.resolve_expert || !hooks.dequant_expert_f16 || !hooks.gemm_f16 || !hooks.swiglu_interleaved) {
        return fail("exl3 prompt: missing loader/kernel hook");
    }
    if (!run.x || !run.gu16 || !run.down16 || !run.gu_acc || !run.h16 || !run.down_acc) {
        return fail("exl3 prompt: null activation/scratch/output buffer");
    }
    if (run.routed_rows == 0) return true;   // nothing routed: validated config, no resolve/dequant/GEMM

    const uint8_t* blob = nullptr;
    uint64_t blob_bytes = 0;
    if (!hooks.resolve_expert(hooks.ctx, run.layer, run.expert, &blob, &blob_bytes)) {
        return fail("exl3 prompt: loader could not resolve (" + std::to_string(run.layer) + "," +
                    std::to_string(run.expert) + ")");
    }
    if (blob == nullptr || blob_bytes < run.layout->blob_bytes) {
        return fail("exl3 prompt: loader blob is null or shorter than the v8 record");
    }
    stats.blob_bytes = (int64_t) blob_bytes;

#if defined(STRATA_NEGCTL_EXL3_PROMPT_DEQUANT_PER_ROW)
    // Planted negative control: dequantize the weights once per routed row instead of once per expert.
    const int64_t deq_iters = run.routed_rows;
#else
    const int64_t deq_iters = 1;
#endif
    for (int64_t i = 0; i < deq_iters; ++i) {
        if (!hooks.dequant_expert_f16(hooks.ctx, blob, *run.layout, run.gu16, run.down16, run.stream)) {
            return fail("exl3 prompt: dequant_expert_f16 failed");
        }
        ++stats.dequant_calls;
    }

    // Gate/up GEMM over ALL routed rows, using the single dequantized FP16 weight.
    if (!hooks.gemm_f16(hooks.ctx, run.x, run.gu16, run.gu_acc, run.routed_rows, 2 * run.n_ff, run.n_embd,
                        run.stream)) {
        return fail("exl3 prompt: gate/up gemm_f16 failed");
    }
    ++stats.gemm_calls;
    if (!hooks.swiglu_interleaved(hooks.ctx, run.gu_acc, run.h16, run.routed_rows, run.n_ff, run.stream)) {
        return fail("exl3 prompt: swiglu_interleaved failed");
    }
    ++stats.swiglu_calls;
    if (!hooks.gemm_f16(hooks.ctx, run.h16, run.down16, run.down_acc, run.routed_rows, run.n_embd, run.n_ff,
                        run.stream)) {
        return fail("exl3 prompt: down gemm_f16 failed");
    }
    ++stats.gemm_calls;
    stats.routed_rows = run.routed_rows;
    return true;
}

}  // namespace strata::prefill::exl3
