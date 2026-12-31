// tests/prefill/exl3_w3_fixture.hpp - deterministic tiny canonical UHX3PACK fixture for the EXL3 W3 integration
// gate (no weights/model download).  Shared by the host integration test and the node2 device gate harness.
#pragma once

#include "strata/exl3_pack.hpp"
#include "strata/kernels/f16_bits.hpp"

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace exl3_w3_fixture {

struct Spec {
    int n_embd = 128;
    int n_ff = 128;
    int n_experts = 1;
    bool mixed = false;          ///< second expert mixes rates (gate/up K=2, down K=4) -> variable v8 blob sizes
    bool halfstep_down = false;  ///< format-valid half-step k2=3 mul1 down (integration prompt path must refuse)
    bool cb_mismatch = false;    ///< down cb=1 vs gate/up cb=2 (prompt path common-codebook check must refuse)
};

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed ? seed : 0x9e3779b97f4a7c15ull) {}
    uint64_t next64() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return s;
    }
    uint32_t next32() { return (uint32_t) (next64() >> 16); }
    float uniform(float lo, float hi) {
        return lo + (hi - lo) * (float) (next32() & 0xffffffu) / 16777216.0f;
    }
};

inline strata::exl3pack::ExpertMatrixInput make_expert_matrix(Rng& rng, int k, int n, int k2, int cb) {
    strata::exl3pack::ExpertMatrixInput m;
    m.k = k;
    m.n = n;
    m.k2 = k2;
    m.cb = cb;
    const size_t tw = (size_t) (k / 16) * (size_t) (n / 16) *
                      (size_t) strata::exl3pack::trellis_words16(k2);
    m.trellis_words.resize(tw);
    for (size_t i = 0; i < tw; ++i) m.trellis_words[i] = (uint16_t) rng.next32();
    m.suh_bits.resize((size_t) k);
    m.svh_bits.resize((size_t) n);
    for (int i = 0; i < k; ++i) {
        const float v = rng.uniform(0.25f, 0.75f) * ((rng.next32() & 1u) ? -1.0f : 1.0f);
        m.suh_bits[(size_t) i] = strata::kernels::f16_from_f32(v);
    }
    for (int j = 0; j < n; ++j) {
        const float v = rng.uniform(0.5f, 1.25f) * ((rng.next32() & 1u) ? -1.0f : 1.0f);
        m.svh_bits[(size_t) j] = strata::kernels::f16_from_f32(v);
    }
    return m;
}

/// Writes a deterministic canonical pack at `path` (family lfm3, dense tensor + v8 expert layer).
inline bool write_pack(const std::string& path, const Spec& spec, std::string& err) {
    using namespace strata::exl3pack;
    try {
        const std::filesystem::path p(path);
        if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path());
    } catch (const std::exception& e) {
        err = std::string("fixture mkdir: ") + e.what();
        return false;
    }
    const std::string cfg =
        "{\"model_type\":\"lfm3\",\"hidden_size\":" + std::to_string(spec.n_embd) +
        ",\"intermediate_size\":" + std::to_string(spec.n_ff) +
        ",\"num_hidden_layers\":1,\"num_attention_heads\":2,\"vocab_size\":256,"
        "\"norm_eps\":1e-05,\"layer_types\":[\"conv\"],\"tie_word_embeddings\":false}";
    PackWriter w;
    w.set_model_config_json(cfg);
    w.set_source_json("{\"tool\":\"exl3_w3_fixture\",\"synthetic\":true}");

    Rng rng(0x1234abcd5678ef90ull + (uint64_t) spec.n_experts * 97u + (spec.mixed ? 13u : 0u));
    ExpertLayerInput lay;
    lay.layer = 0;
    lay.name = "blk.0.ffn_exps";
    lay.n_embd = spec.n_embd;
    lay.n_ff = spec.n_ff;
    for (int e = 0; e < spec.n_experts; ++e) {
        ExpertInput ex;
        const bool mixed_e = spec.mixed && (e == 1);
        const int gate_k2 = mixed_e ? 8 : 4;   // mixed second expert: K=4 vs K=2 gate/up
        const int down_k2 = spec.halfstep_down ? 3 : (mixed_e ? 8 : 6);   // K=1.5 / K=4 / K=3
        const int down_cb = spec.cb_mismatch ? 1 : 2;
        ex.gate = make_expert_matrix(rng, spec.n_embd, spec.n_ff, gate_k2, 2);
        ex.up = make_expert_matrix(rng, spec.n_embd, spec.n_ff, gate_k2, 2);
        ex.down = make_expert_matrix(rng, spec.n_ff, spec.n_embd, down_k2, down_cb);
        lay.experts.push_back(std::move(ex));
    }
    w.add_expert_layer(lay);

    DenseInput d;
    d.name = "blk.0.attn_gate.weight";
    d.dtype = "F16";
    d.rows = 8;
    d.cols = 16;
    d.shape = {8, 16};
    d.bytes.resize(8 * 16 * 2);
    for (size_t i = 0; i < d.bytes.size(); ++i) d.bytes[i] = (uint8_t) ((i * 37u + 11u) & 0xffu);
    w.add_dense(d);

    AuxFileInput tok;
    tok.name = "tokenizer.json";
    const std::string tok_json = "{\"model\":{\"type\":\"BPE\"},\"added_tokens\":[]}";
    tok.bytes.assign(tok_json.begin(), tok_json.end());
    w.add_aux_file(tok);
    return w.write(path, err);
}

}  // namespace exl3_w3_fixture
