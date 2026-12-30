// src/poly/expert_layout_test.cpp - host-side checks for routed-expert layout discovery (no model, no GPU).
#include "expert_layout.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using strata::poly::ExpertLayout;
using strata::poly::ExpertTensorRef;
using strata::poly::find_expert_layouts;

namespace {

int checks = 0;

void check(bool ok, const char* what) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        std::exit(1);
    }
}

ExpertTensorRef tensor(const char* name, uint32_t type, std::vector<uint64_t> shape) {
    return ExpertTensorRef{name, type, std::move(shape)};
}

}  // namespace

int main() {
    // Separate gate/up tensors (Qwen3.6-like): shape [n_embd, n_ff, n_expert].
    {
        std::vector<ExpertTensorRef> ts = {
            tensor("blk.0.ffn_gate_exps.weight", 12, {16, 32, 4}),
            tensor("blk.0.ffn_up_exps.weight", 12, {16, 32, 4}),
            tensor("blk.0.ffn_down_exps.weight", 8, {32, 16, 4}),
        };
        const auto ls = find_expert_layouts(ts);
        check(ls.size() == 1, "separate: one layout");
        check(!ls[0].combined && ls[0].block == "blk.0" && ls[0].il == 0, "separate: combined=false blk.0");
        check(ls[0].n_embd == 16 && ls[0].n_ff == 32 && ls[0].n_expert == 4, "separate: dims");
        check(ls[0].gu_type == 12 && ls[0].d_type == 8, "separate: types");
    }
    // Combined gate_up (Gemma-4-like): [n_embd, 2*n_ff, n_expert], gate rows first; down [n_ff, n_embd, n_expert].
    {
        std::vector<ExpertTensorRef> ts = {
            tensor("blk.3.ffn_gate_up_exps.weight", 14, {2816, 1408, 128}),
            tensor("blk.3.ffn_down_exps.weight", 8, {704, 2816, 128}),
        };
        const auto ls = find_expert_layouts(ts);
        check(ls.size() == 1, "combined: one layout");
        check(ls[0].combined && ls[0].block == "blk.3" && ls[0].il == 3, "combined: combined=true blk.3");
        check(ls[0].n_embd == 2816 && ls[0].n_ff == 704 && ls[0].n_expert == 128, "combined: dims");
        check(ls[0].gu_type == 14 && ls[0].d_type == 8, "combined: types");
    }
    // One layout per (gu_type, down_type) pair, first layer wins; another pair adds a row.
    {
        std::vector<ExpertTensorRef> ts = {
            tensor("blk.0.ffn_gate_up_exps.weight", 14, {16, 64, 8}),
            tensor("blk.0.ffn_down_exps.weight", 8, {32, 16, 8}),
            tensor("blk.2.ffn_gate_up_exps.weight", 14, {16, 64, 8}),
            tensor("blk.2.ffn_down_exps.weight", 8, {32, 16, 8}),
            tensor("blk.5.ffn_gate_exps.weight", 12, {16, 32, 4}),
            tensor("blk.5.ffn_up_exps.weight", 12, {16, 32, 4}),
            tensor("blk.5.ffn_down_exps.weight", 8, {32, 16, 4}),
        };
        const auto ls = find_expert_layouts(ts);
        check(ls.size() == 2, "mixed: two layouts");
        // map order: (gu_type, d_type) = (12, 8) then (14, 8)
        check(ls[0].block == "blk.5" && !ls[0].combined, "mixed: separate pair kept");
        check(ls[1].block == "blk.0" && ls[1].combined, "mixed: first combined pair layer wins");
    }
    // Incomplete layouts are ignored, not misclassified.
    {
        std::vector<ExpertTensorRef> ts = {
            tensor("blk.0.ffn_gate_exps.weight", 12, {16, 32, 4}),
            tensor("blk.0.ffn_down_exps.weight", 8, {32, 16, 4}),
        };
        check(find_expert_layouts(ts).empty(), "missing up: no layout");
    }
    // Malformed shapes Engine::load_moe would reject throw instead of testing the wrong layout.
    {
        bool threw = false;
        try {
            std::vector<ExpertTensorRef> ts = {
                tensor("blk.0.ffn_gate_up_exps.weight", 14, {16, 33, 4}),
                tensor("blk.0.ffn_down_exps.weight", 8, {16, 16, 4}),
            };
            (void) find_expert_layouts(ts);
        } catch (const std::exception&) {
            threw = true;
        }
        check(threw, "odd combined gate_up rows rejected");
    }
    {
        bool threw = false;
        try {
            std::vector<ExpertTensorRef> ts = {
                tensor("blk.0.ffn_gate_up_exps.weight", 14, {16, 64, 4}),
                tensor("blk.0.ffn_down_exps.weight", 8, {48, 16, 4}),
            };
            (void) find_expert_layouts(ts);
        } catch (const std::exception&) {
            threw = true;
        }
        check(threw, "down shape mismatch rejected");
    }
    std::printf("poly_expert_layout_test: %d checks passed\n", checks);
    return 0;
}
