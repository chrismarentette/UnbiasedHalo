// src/poly/expert_layout.hpp - routed-expert tensor layouts shared by poly_expert_parity and its host test.
//
// A GGUF may keep a routed expert's gate and up in two tensors (ffn_gate_exps / ffn_up_exps) or in one combined
// tensor (ffn_gate_up_exps, gate rows first), as Gemma-4 does.  Engine::load_moe accepts both; the harness must
// discover and validate the same shapes without a GPU so its host test can pin the parser.
#pragma once

#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace strata::poly {

// One tensor as layout discovery sees it: GGUF name, ggml element type, shape in GGUF order (dim 0 fastest).
struct ExpertTensorRef {
    std::string name;
    uint32_t type = 0;
    std::vector<uint64_t> shape;
};

// One routed-expert layer: either separate gate/up or one combined gate_up tensor (gate rows then up rows).
struct ExpertLayout {
    std::string block;  // "blk.N"
    int il = 0;
    bool combined = false;
    int n_embd = 0, n_ff = 0, n_expert = 0;
    uint32_t gu_type = 0, d_type = 0;
};

inline const ExpertTensorRef* find_expert_tensor(const std::vector<ExpertTensorRef>& ts, const std::string& name) {
    for (const ExpertTensorRef& t : ts)
        if (t.name == name) return &t;
    return nullptr;
}

// First layer for each (gate/up type, down type) pair, in pair order: poly_expert_parity checks one layer of each
// pair and the experts' shape carries the rest.  Throws when a present expert tensor has a shape Engine::load_moe
// would reject, so the harness cannot silently test a different weight layout than the engine runs.
inline std::vector<ExpertLayout> find_expert_layouts(const std::vector<ExpertTensorRef>& ts) {
    std::map<std::pair<uint32_t, uint32_t>, ExpertLayout> first;
    const std::string kSeparate = ".ffn_gate_exps.weight";
    const std::string kCombined = ".ffn_gate_up_exps.weight";
    for (const ExpertTensorRef& t : ts) {
        bool combined = false;
        size_t at = t.name.find(kCombined);
        if (at != std::string::npos) {
            combined = true;
        } else {
            at = t.name.find(kSeparate);
            if (at == std::string::npos) continue;
        }
        if (t.shape.size() != 3) continue;
        const std::string b = t.name.substr(0, at);   // routed experts live in blk.N
        if (b.compare(0, 4, "blk.") != 0 || b.size() <= 4) continue;
        const ExpertTensorRef* td = find_expert_tensor(ts, b + ".ffn_down_exps.weight");
        if (!td || td->shape.size() != 3) continue;

        ExpertLayout L;
        L.block = b;
        L.il = std::stoi(b.substr(4));
        L.combined = combined;
        L.n_embd = (int) t.shape[0];
        L.n_expert = (int) t.shape[2];
        if (L.n_embd <= 0 || L.n_expert <= 0) throw std::runtime_error(t.name + " has an empty expert shape");
        if (combined) {
            if (t.shape[1] % 2 != 0)
                throw std::runtime_error(t.name + " has " + std::to_string(t.shape[1]) +
                                         " rows; a combined gate_up tensor must hold two equal halves");
            L.n_ff = (int) (t.shape[1] / 2);
            L.gu_type = t.type;
            L.d_type = td->type;
        } else {
            const ExpertTensorRef* tu = find_expert_tensor(ts, b + ".ffn_up_exps.weight");
            if (!tu || tu->shape.size() != 3 || tu->type != t.type) continue;
            if (tu->shape[0] != t.shape[0] || tu->shape[1] != t.shape[1] || tu->shape[2] != t.shape[2])
                throw std::runtime_error(tu->name + " shape differs from " + t.name);
            L.n_ff = (int) t.shape[1];
            L.gu_type = t.type;
            L.d_type = td->type;
        }
        if (L.n_ff <= 0) throw std::runtime_error(t.name + " has zero hidden rows");
        if (td->shape[0] != (uint64_t) L.n_ff || td->shape[1] != (uint64_t) L.n_embd ||
            td->shape[2] != (uint64_t) L.n_expert)
            throw std::runtime_error(td->name + " is not [" + std::to_string(L.n_ff) + ", " +
                                     std::to_string(L.n_embd) + ", " + std::to_string(L.n_expert) + "]");
        first.emplace(std::make_pair(L.gu_type, L.d_type), L);
    }
    std::vector<ExpertLayout> out;
    out.reserve(first.size());
    for (const auto& kv : first) out.push_back(kv.second);
    return out;
}

}  // namespace strata::poly
