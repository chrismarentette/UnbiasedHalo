// tests/prefill/exl3_mixed_family_guard_test.cpp - RO + host-only guard invariants for dense-EXL3 +
// expert-EXL3 mixed-family placement/peer/profile/scheduled-blob boundaries (card 1d5422).
// No GPU, no downloads, no real weights: deterministic synthetic canonical UHX3PACK v1 fixture.
//
// Planted negative controls (compile with -D... -> binary MUST exit rc=1):
//   -DSTRATA_NEGCTL_EXL3_PEER_ALLOW_V8
//   -DSTRATA_NEGCTL_EXL3_PREFILL_ALLOW_MIXED_PEER
//   -DSTRATA_NEGCTL_EXL3_PREFILL_ALLOW_UNIFORM_CACHE
//   -DSTRATA_NEGCTL_EXL3_LAYOUT_IGNORE_UNIFORM
//   -DSTRATA_NEGCTL_EXL3_DENSE_FULLPATH_SKIP_SHORT_BLOB
//   -DSTRATA_NEGCTL_EXL3_DENSE_FULLPATH_ALLOW_MIXED
//   -DSTRATA_NEGCTL_EXL3_DENSE_FULLPATH_SKIP_RANGE
//   -DSTRATA_NEGCTL_EXL3_DENSE_WIRING_SKIP_HOST_HOOKS
//   -DSTRATA_NEGCTL_EXL3_DENSE_WIRING_ALLOW_MIXED
//   -DSTRATA_NEGCTL_EXL3_PLACEMENT_SLOT_OVERLAP
#include "strata/exl3_loader.hpp"
#include "strata/exl3_pack.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/prefill/exl3_dense_callsite.hpp"
#include "strata/prefill/exl3_dense_loader_host.hpp"
#include "strata/prefill/exl3_dense_wiring.hpp"
#include "strata/prefill/exl3_integration.hpp"
#include "strata/prefill/exl3_prefill_wiring.hpp"
#include "exl3_w3_fixture.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <unistd.h>
#include <utility>
#include <vector>

using namespace strata::prefill::exl3;

namespace {

int g_checks = 0;
int g_fails = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_fails;
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}

std::vector<std::string> g_tmp_paths;
std::string tmp_path(const std::string& name) {
    const auto p = std::filesystem::temp_directory_path() /
                   ("exl3-mixed-family-guard-test-" + std::to_string((long long) getpid()) + "-" + name);
    std::error_code ec;
    std::filesystem::remove_all(p, ec);
    g_tmp_paths.push_back(p.string());
    return p.string();
}
void cleanup_tmp_paths() {
    for (const auto& p : g_tmp_paths) {
        std::error_code ec;
        std::filesystem::remove_all(p, ec);
    }
    g_tmp_paths.clear();
}

strata::exl3pack::MatrixInput make_matrix(exl3_w3_fixture::Rng& rng, const std::string& name, int k, int n,
                                          int k2, int cb) {
    using namespace strata::exl3pack;
    MatrixInput m;
    m.name = name; m.k = k; m.n = n; m.k2 = k2; m.cb = cb;
    const size_t tw = (size_t) (k / 16) * (size_t) (n / 16) * (size_t) trellis_words16(k2);
    m.trellis_words.resize(tw);
    for (size_t i = 0; i < tw; ++i) m.trellis_words[i] = (uint16_t) rng.next32();
    m.suh_bits.resize((size_t) k);
    m.svh_bits.resize((size_t) n);
    for (int i = 0; i < k; ++i)
        m.suh_bits[(size_t) i] = strata::kernels::f16_from_f32(
            rng.uniform(0.25f, 0.75f) * ((rng.next32() & 1u) ? -1.0f : 1.0f));
    for (int j = 0; j < n; ++j)
        m.svh_bits[(size_t) j] = strata::kernels::f16_from_f32(
            rng.uniform(0.5f, 1.25f) * ((rng.next32() & 1u) ? -1.0f : 1.0f));
    return m;
}

const char* const kRawDenseLayer3Name = "model.layers.3.self_attn.q_proj.weight";

// 5-layer synthetic LFM3 canonical pack:
//   layer 0: dense EXL3 only (attention q/k/v/o + MLP w1/w3/w2)
//   layer 1: expert EXL3 only, 2 experts mixed-rate (non-uniform v8)
//   layer 2: dense + expert EXL3 on the same layer (mixed-family placement; 2 uniform experts)
//   layer 3: non-EXL3 raw dense only (default-off fallback)
//   layer 4: absent (default-off)
bool write_mixed_pack(const std::string& path, std::string& err) {
    using namespace strata::exl3pack;
    try {
        const std::filesystem::path p(path);
        if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path());
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    const std::string cfg =
        "{\"model_type\":\"lfm3\",\"hidden_size\":128,\"intermediate_size\":128,\"num_hidden_layers\":5,"
        "\"num_attention_heads\":2,\"num_key_value_heads\":2,\"head_dim\":64,\"vocab_size\":256,"
        "\"norm_eps\":1e-05,"
        "\"layer_types\":[\"full_attention\",\"conv\",\"full_attention\",\"conv\",\"conv\"],"
        "\"tie_word_embeddings\":false}";
    PackWriter w;
    w.set_model_config_json(cfg);
    w.set_source_json("{\"tool\":\"exl3_mixed_family_guard_test\",\"synthetic\":true}");
    exl3_w3_fixture::Rng rng(0x1d5422d00dfeed42ull);
    auto add_dense_layer = [&](int layer) {
        const std::string pfx = "model.layers." + std::to_string(layer) + ".";
        w.add_matrix(make_matrix(rng, pfx + "self_attn.q_proj", 128, 128, 8, 2));
        w.add_matrix(make_matrix(rng, pfx + "self_attn.k_proj", 128, 128, 8, 2));
        w.add_matrix(make_matrix(rng, pfx + "self_attn.v_proj", 128, 128, 8, 2));
        w.add_matrix(make_matrix(rng, pfx + "self_attn.o_proj", 128, 128, 8, 2));
        w.add_matrix(make_matrix(rng, pfx + "feed_forward.w1", 128, 128, 8, 2));
        w.add_matrix(make_matrix(rng, pfx + "feed_forward.w3", 128, 128, 8, 2));
        w.add_matrix(make_matrix(rng, pfx + "feed_forward.w2", 128, 128, 8, 2));
    };
    add_dense_layer(0);
    add_dense_layer(2);

    {
        ExpertLayerInput lay;
        lay.layer = 1;
        lay.name = "blk.1.ffn_exps";
        lay.n_embd = 128;
        lay.n_ff = 128;
        for (int e = 0; e < 2; ++e) {
            ExpertInput ex;
            const bool mixed_e = (e == 1);
            const int gate_k2 = mixed_e ? 8 : 4;
            const int down_k2 = mixed_e ? 8 : 6;
            ex.gate = exl3_w3_fixture::make_expert_matrix(rng, 128, 128, gate_k2, 2);
            ex.up = exl3_w3_fixture::make_expert_matrix(rng, 128, 128, gate_k2, 2);
            ex.down = exl3_w3_fixture::make_expert_matrix(rng, 128, 128, down_k2, 2);
            lay.experts.push_back(std::move(ex));
        }
        w.add_expert_layer(lay);
    }
    {
        ExpertLayerInput lay;
        lay.layer = 2;
        lay.name = "blk.2.ffn_exps";
        lay.n_embd = 128;
        lay.n_ff = 128;
        for (int e = 0; e < 2; ++e) {
            ExpertInput ex;
            ex.gate = exl3_w3_fixture::make_expert_matrix(rng, 128, 128, 4, 2);
            ex.up = exl3_w3_fixture::make_expert_matrix(rng, 128, 128, 4, 2);
            ex.down = exl3_w3_fixture::make_expert_matrix(rng, 128, 128, 4, 2);
            lay.experts.push_back(std::move(ex));
        }
        w.add_expert_layer(lay);
    }
    {
        DenseInput d;
        d.name = kRawDenseLayer3Name;
        d.dtype = "F16";
        d.rows = 128;
        d.cols = 128;
        d.shape = {128, 128};
        d.bytes.assign(128 * 128 * 2, 0x5a);
        w.add_dense(d);
    }
    AuxFileInput tok;
    tok.name = "tokenizer.json";
    const std::string tok_json = "{\"model\":{\"type\":\"BPE\"},\"added_tokens\":[]}";
    tok.bytes.assign(tok_json.begin(), tok_json.end());
    w.add_aux_file(tok);
    return w.write(path, err);
}

bool read_range(const std::string& path, uint64_t off, uint64_t bytes, std::vector<uint8_t>& out) {
    out.clear();
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    f.seekg(0, std::ios::end);
    const std::streamoff end = f.tellg();
    if (end < 0 || off > (uint64_t) end || bytes > (uint64_t) end - off) return false;
    out.resize((size_t) bytes);
    f.seekg((std::streamoff) off, std::ios::beg);
    f.read(reinterpret_cast<char*>(out.data()), (std::streamsize) bytes);
    return f && (uint64_t) f.gcount() == bytes;
}

// Independent reference decoder (docs/EXL3_PACK_FORMAT.md §3.3-§3.5).
float ref_codebook(int cb, uint16_t state) {
    if (cb == 2) {
        const uint32_t prod = (uint32_t) state * 0x83DCD12Du;
        const uint32_t bsum = (prod & 0xffu) + ((prod >> 8) & 0xffu) + ((prod >> 16) & 0xffu) +
                              ((prod >> 24) & 0xffu);
        const double h = strata::kernels::f32_from_f16((uint16_t) (0x6400u + bsum));
        const double inv = strata::kernels::f32_from_f16(0x1eeeu);
        const double bias = strata::kernels::f32_from_f16(0xc931u);
        return strata::kernels::f32_from_f16(strata::kernels::f16_from_f32((float) (h * inv + bias)));
    }
    uint32_t x = cb == 1 ? (uint32_t) state * 0xCBAC1FEDu : (uint32_t) state * 89226354u + 64248484u;
    x = (x & 0x8fff8fffu) ^ 0x3b603b60u;
    const float lo = strata::kernels::f32_from_f16((uint16_t) (x & 0xffffu));
    const float hi = strata::kernels::f32_from_f16((uint16_t) (x >> 16));
    return strata::kernels::f32_from_f16(strata::kernels::f16_from_f32(lo + hi));
}

void ref_hadamard(std::vector<double>& v, int n) {
    for (int h = 1; h < n; h <<= 1)
        for (int i = 0; i < n; i += 2 * h)
            for (int j = i; j < i + h; ++j) {
                const double a = v[(size_t) j], b = v[(size_t) (j + h)];
                v[(size_t) j] = a + b;
                v[(size_t) (j + h)] = a - b;
            }
    const double scale = 1.0 / std::sqrt((double) n);
    for (double& x : v) x *= scale;
}

std::vector<float> ref_decode_weight(const std::vector<uint8_t>& blob, int k, int n, int k2, int cb) {
    auto rd16 = [&](size_t off) -> uint16_t {
        return (uint16_t) ((uint16_t) blob[off] | ((uint16_t) blob[off + 1] << 8));
    };
    std::vector<double> suh((size_t) k), svh((size_t) n);
    for (int i = 0; i < k; ++i) suh[(size_t) i] = strata::kernels::f32_from_f16(rd16(2u * (size_t) i));
    for (int j = 0; j < n; ++j)
        svh[(size_t) j] = strata::kernels::f32_from_f16(rd16(2u * (size_t) k + 2u * (size_t) j));
    const int K = k2 / 2, kt = k / 16, nt = n / 16, words16 = 8 * k2, words32 = 4 * k2;
    std::vector<double> inner((size_t) k * (size_t) n, 0.0);
    std::vector<uint32_t> w32((size_t) words32);
    for (int ti = 0; ti < kt; ++ti)
        for (int tj = 0; tj < nt; ++tj) {
            const size_t tile = (size_t) ti * (size_t) nt + (size_t) tj;
            const size_t base = 2u * (size_t) (k + n) + tile * (size_t) words16 * 2u;
            for (int i = 0; i < words32; ++i) {
                const uint16_t lo = rd16(base + (size_t) (2 * i) * 2u);
                const uint16_t hi = rd16(base + (size_t) (2 * i + 1) * 2u);
                w32[(size_t) i] = (uint32_t) lo | ((uint32_t) hi << 16);
            }
            for (int p = 0; p < 256; ++p) {
                const int end = (p + 1) * K, hi = (end - 1) / 32, lo = (hi - 1 + words32) % words32;
                const uint64_t combined = ((uint64_t) w32[(size_t) lo] << 32) | w32[(size_t) hi];
                const int shift = (hi + 1) * 32 - end;
                const uint16_t state = (uint16_t) ((combined >> shift) & 0xFFFFu);
                const double val = (double) ref_codebook(cb, state);
                const int t = p >> 3, j = p & 7;
                const int r = (t & 3) * 2 + (j & 1) + ((j >> 1) & 1) * 8;
                const int c = (t >> 2) + ((j >> 2) & 1) * 8;
                inner[(size_t) (ti * 16 + r) * (size_t) n + (size_t) (tj * 16 + c)] = val;
            }
        }
    std::vector<double> w = inner;
    for (int rb = 0; rb < k; rb += 128) {
        std::vector<double> vec(128);
        for (int col = 0; col < n; ++col) {
            for (int i = 0; i < 128; ++i) vec[(size_t) i] = w[(size_t) (rb + i) * (size_t) n + (size_t) col];
            ref_hadamard(vec, 128);
            for (int i = 0; i < 128; ++i)
                w[(size_t) (rb + i) * (size_t) n + (size_t) col] = vec[(size_t) i] * suh[(size_t) (rb + i)];
        }
    }
    for (int row = 0; row < k; ++row)
        for (int j0 = 0; j0 < n; j0 += 128) {
            std::vector<double> vec(128);
            for (int j = 0; j < 128; ++j) vec[(size_t) j] = w[(size_t) row * (size_t) n + (size_t) (j0 + j)];
            ref_hadamard(vec, 128);
            for (int j = 0; j < 128; ++j)
                w[(size_t) row * (size_t) n + (size_t) (j0 + j)] = vec[(size_t) j] * svh[(size_t) (j0 + j)];
        }
    std::vector<float> out(w.size());
    for (size_t i = 0; i < w.size(); ++i) out[i] = (float) w[i];
    return out;
}

std::vector<float> transpose_ref_weight(const std::vector<float>& w_kn, int64_t k, int64_t n) {
    std::vector<float> out((size_t) (n * k));
    for (int64_t i = 0; i < k; ++i)
        for (int64_t j = 0; j < n; ++j)
            out[(size_t) (j * k + i)] = w_kn[(size_t) (i * n + j)];
    return out;
}

double max_rel_vals(const std::vector<float>& a, const std::vector<float>& b) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
        num = std::max(num, std::fabs((double) a[i] - (double) b[i]));
        den = std::max(den, std::fabs((double) b[i]));
    }
    return num / std::max(den, 1e-12);
}

struct CpuGemmCtx { int64_t calls = 0; };
bool cpu_gemm(void* raw, const uint16_t* x, const uint16_t* w, float* y, int64_t T, int64_t N, int64_t K, void*) {
    auto* c = static_cast<CpuGemmCtx*>(raw);
    if (!c || !x || !w || !y || T <= 0 || N <= 0 || K <= 0) return false;
    ++c->calls;
    for (int64_t t = 0; t < T; ++t)
        for (int64_t n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (int64_t k = 0; k < K; ++k)
                acc += strata::kernels::f32_from_f16(x[t * K + k]) * strata::kernels::f32_from_f16(w[n * K + k]);
            y[t * N + n] = acc;
        }
    return true;
}

std::vector<float> ref_gemm(const std::vector<uint16_t>& x, const std::vector<float>& w_ref, int64_t T, int64_t N,
                            int64_t K) {
    std::vector<float> y((size_t) (T * N), 0.0f);
    for (int64_t t = 0; t < T; ++t)
        for (int64_t n = 0; n < N; ++n) {
            double acc = 0.0;
            for (int64_t k = 0; k < K; ++k)
                acc += (double) strata::kernels::f32_from_f16(x[(size_t) (t * K + k)]) *
                       (double) w_ref[(size_t) (n * K + k)];
            y[(size_t) (t * N + n)] = (float) acc;
        }
    return y;
}

struct MixedExpertCtx {
    HostPackPromptCtx pc;
    std::vector<Exl3PrefillLayerBinding>* layers = nullptr;
};

bool mixed_layer_is_expert(void* raw, int64_t layer) {
    auto* c = static_cast<MixedExpertCtx*>(raw);
    if (!c || !c->layers) return false;
    for (const auto& b : *c->layers) if (b.layer == layer) return true;
    return false;
}

bool mixed_resolve(void* raw, int64_t layer, int64_t expert, const uint8_t** blob, uint64_t* bytes) {
    auto* c = static_cast<MixedExpertCtx*>(raw);
    if (!c) return false;
    const Exl3PromptHooks h = make_host_prompt_hooks(&c->pc);
    return h.resolve_expert && h.resolve_expert(&c->pc, layer, expert, blob, bytes);
}

bool mixed_dequant(void* raw, const uint8_t* blob, const ExpertDequantLayout& lay, uint16_t* gu16,
                   uint16_t* down16, void* stream) {
    auto* c = static_cast<MixedExpertCtx*>(raw);
    if (!c) return false;
    const Exl3PromptHooks h = make_host_prompt_hooks(&c->pc);
    return h.dequant_expert_f16 && h.dequant_expert_f16(&c->pc, blob, lay, gu16, down16, stream);
}

struct SeamBuffers {
    std::vector<uint16_t> x, gu16, down16, h16;
    std::vector<float> gu_acc, down_acc;
};

void init_seam_buffers(SeamBuffers& b, int64_t rows, int64_t N, int64_t F) {
    b.x.resize((size_t) rows * N);
    for (size_t i = 0; i < b.x.size(); ++i)
        b.x[i] = strata::kernels::f16_from_f32(0.2f * std::sin((float) i * 0.31f + 0.7f));
    b.gu16.assign((size_t) 2 * F * N, 0);
    b.down16.assign((size_t) N * F, 0);
    b.gu_acc.assign((size_t) rows * 2 * F, 0.0f);
    b.h16.assign((size_t) rows * F, 0);
    b.down_acc.assign((size_t) rows * N, 0.0f);
}

Exl3SeamRun make_seam_run(int64_t layer, const Exl3PrefillLayerBinding* binding, int64_t expert, int64_t rows,
                          SeamBuffers& b, int64_t N, int64_t F) {
    Exl3SeamRun r;
    r.layer = layer;
    r.binding = binding;
    r.expert = expert;
    r.n_embd = N;
    r.n_ff = F;
    r.routed_rows = rows;
    r.x = b.x.data();
    r.gu16 = b.gu16.data();
    r.down16 = b.down16.data();
    r.gu_acc = b.gu_acc.data();
    r.h16 = b.h16.data();
    r.down_acc = b.down_acc.data();
    r.gu_capacity_bytes = b.gu16.size() * 2;
    r.down_capacity_bytes = b.down16.size() * 2;
    r.stream = nullptr;
    return r;
}

bool run_dense(Exl3DensePrefillHost& host, Exl3EngineOps& ops, int64_t layer, DenseProjectionRole role,
               const std::vector<uint16_t>& x, std::vector<uint16_t>& w16, std::vector<float>& y, int64_t rows,
               const std::vector<uint8_t>* scheduled, uint64_t scheduled_bytes, DenseRunStats& st,
               std::string& err) {
    const uint8_t* sb = scheduled ? scheduled->data() : nullptr;
    DenseProjectionRun run;
    run.layer = layer; run.role = role; run.rows = rows;
    run.x = x.data(); run.w16 = w16.data(); run.w_capacity_bytes = w16.size() * 2u; run.y = y.data();
    run.scheduled_blob = sb; run.scheduled_blob_bytes = sb ? scheduled_bytes : 0;
    err.clear();
    return dispatch_dense_projection(run, host, ops, &st, err);
}

}  // namespace

int main() {
    std::string err;
    std::vector<std::pair<std::string, bool>> runtime_negctls;
    auto neg = [&](const std::string& name, bool refused) {
        runtime_negctls.emplace_back(name, refused);
        check(refused, "negctl " + name + " refused fail-closed [" + err + "]");
        err.clear();
    };

    const std::string pack_path = tmp_path("mixed_family.exl3pack");
    check(write_mixed_pack(pack_path, err), "write mixed-family fixture [" + err + "]");

    strata::exl3load::Exl3Pack pack;
    check(strata::exl3load::load_exl3_pack(pack_path, pack, err),
          "canonical loader accepts mixed-family synthetic pack [" + err + "]");
    check(pack.matrices.size() == 14 && pack.expert_layouts.size() == 2 && pack.dense.size() == 1,
          "pack surface: 14 dense matrices, 2 expert v8 layers, 1 raw dense tensor");

    const DenseProjectionGeometry geom{128, 128, 128, 128};
    std::vector<std::pair<int64_t, DenseProjectionGeometry>> layer_geom;
    for (int64_t l = 0; l < 5; ++l) layer_geom.emplace_back(l, geom);

    Exl3DenseLoaderHost dense_loader;
    check(build_exl3_dense_loader_host(pack, layer_geom, dense_loader, err),
          "build dense loader host across mixed layers [" + err + "]");
    check(dense_loader.layers.size() == 2 && dense_loader.layers[0].layer == 0 &&
              dense_loader.layers[1].layer == 2,
          "dense host binds only dense layers 0 and 2 (layer 2 shared with expert family)");
    check(dense_loader.layers.size() == 2 &&
              std::all_of(std::begin(dense_loader.layers[1].present), std::end(dense_loader.layers[1].present),
                          [](bool p) { return p; }),
          "shared dense+expert layer 2 has complete dense role family");

    std::vector<Exl3PrefillLayerBinding> expert_bindings;
    check(build_exl3_prefill_bindings(pack, expert_bindings, err),
          "build expert bindings across mixed layers [" + err + "]");
    check(expert_bindings.size() == 2 && expert_bindings[0].layer == 1 && expert_bindings[1].layer == 2,
          "expert host binds only expert layers 1 and 2");
    const Exl3PrefillLayerBinding* l1_binding = expert_bindings.size() > 0 ? &expert_bindings[0] : nullptr;
    const Exl3PrefillLayerBinding* l2_binding = expert_bindings.size() > 1 ? &expert_bindings[1] : nullptr;
    check(l1_binding && l1_binding->experts.size() == 2 && l1_binding->v8_summary.valid &&
              !l1_binding->v8_summary.uniform_stride && l1_binding->v8_summary.has_variable_rate,
          "layer 1 mixed-rate v8 summary is non-uniform");
    check(l2_binding && l2_binding->experts.size() == 2 && l2_binding->v8_summary.valid &&
              l2_binding->v8_summary.uniform_stride,
          "layer 2 uniform v8 summary is uniform");
    if (!l1_binding || !l2_binding || dense_loader.layers.size() != 2) {
        std::fprintf(stderr, "FATAL: mixed-family fixture failed to build host bindings\n");
        cleanup_tmp_paths();
        return 1;
    }

    Exl3DensePrefillHost dense_host = make_exl3_dense_loader_host_hooks(&dense_loader);
    MixedExpertCtx expert_ctx;
    expert_ctx.pc.pack = &pack;
    expert_ctx.layers = &expert_bindings;
    Exl3PrefillHost expert_host;
    expert_host.ctx = &expert_ctx;
    expert_host.layers = expert_bindings.data();
    expert_host.n_layers = expert_bindings.size();
    expert_host.layer_is_exl3 = &mixed_layer_is_expert;
    expert_host.resolve_expert = &mixed_resolve;
    expert_host.dequant_expert_f16 = &mixed_dequant;
    check(validate_exl3_prefill_host(expert_host, false, false, err),
          "mixed-family expert host validates in sized-cache mode [" + err + "]");

    // ---- default-off / non-EXL3 bit-identical fallback (layers 0/3/4 and null host) ----
    {
        bool is_ex = true;
        check(resolve_dense_prefill_layer(dense_host, 3, nullptr, &is_ex, err) && !is_ex,
              "non-EXL3 raw dense layer 3 resolves is_exl3=false default-off [" + err + "]");
        is_ex = true;
        check(resolve_exl3_prefill_layer(expert_host, 0, nullptr, &is_ex, err) && !is_ex,
              "dense-only layer 0 is default-off for expert host [" + err + "]");
        is_ex = true;
        check(resolve_exl3_prefill_layer(expert_host, 4, nullptr, &is_ex, err) && !is_ex,
              "absent layer 4 is default-off for expert host [" + err + "]");
        const int64_t T = 2, K = 128, N = 128;
        std::vector<uint16_t> x((size_t) (T * K));
        for (size_t i = 0; i < x.size(); ++i)
            x[i] = strata::kernels::f16_from_f32(0.17f * std::sin((float) i));
        std::vector<float> ybase((size_t) (T * N), 0.0f);
        for (size_t i = 0; i < ybase.size(); ++i) ybase[i] = 0.25f + (float) (i % 7);
        std::vector<float> yoff = ybase;
        CpuGemmCtx gctx;
        Exl3EngineOps ops;
        ops.ctx = &gctx;
        ops.gemm_f16 = &cpu_gemm;
        const auto r0 = dense_loader.resolve_calls;
        const auto d0 = dense_loader.dequant_calls;
        bool handled_callsite = true;
        check(try_dispatch_dense_callsite(&dense_host, 3, DenseProjectionRole::AttnQ, x.data(), yoff.data(), T, 0,
                                          0, nullptr, 0, nullptr, ops, nullptr, &handled_callsite, err) &&
                  !handled_callsite && yoff == ybase && gctx.calls == 0 &&
                  dense_loader.resolve_calls == r0 && dense_loader.dequant_calls == d0,
              "non-EXL3 layer 3 fallback bit-identical, zero EXL3 hook/GEMM calls [" + err + "]");
        yoff = ybase;
        handled_callsite = true;
        check(try_dispatch_dense_callsite(nullptr, 0, DenseProjectionRole::AttnQ, x.data(), yoff.data(), T, 0, 0,
                                          nullptr, 0, nullptr, ops, nullptr, &handled_callsite, err) &&
                  !handled_callsite && yoff == ybase && gctx.calls == 0,
              "null dense host default-off bit-identical fallback [" + err + "]");
    }

    // ---- peer / uniform profile guards across the mixed family ----
    {
        const V8LayerSummary s1 = l1_binding->v8_summary;
        const V8LayerSummary s2 = l2_binding->v8_summary;
        check(!peer_refusal_reason({s1}).empty(), "non-uniform v8 peer mode refused (basin peer refusal)");
        check(!peer_refusal_reason({s1, s2}).empty(), "mixed v8 layer set peer mode refused");
        check(peer_refusal_reason({s2}).empty(), "uniform v8 layer peer mode allowed");
        check(!v8_peer_open_verdict({s1}).allowed, "v8_peer_open_verdict refuses non-uniform layer");
        check(v8_peer_open_verdict({s2}).allowed, "v8_peer_open_verdict allows uniform layer");
        check(!v8_uniform_cache_open_verdict({s1}).allowed, "uniform cache open refuses mixed v8 layer");
        check(!v8_uniform_cache_open_verdict({s1, s2}).allowed, "uniform cache open refuses mixed layer set");
        check(v8_uniform_cache_open_verdict({s2}).allowed, "uniform cache open allows uniform layer");
        check(v8_sized_cache_open_verdict({s1, s2}).allowed, "sized cache open allows mixed v8 layers");
        err.clear();
        check(!validate_exl3_prefill_host(expert_host, true, false, err) &&
                  err.find("peer") != std::string::npos,
              "expert host peer mode refused on mixed-family layers [" + err + "]");
        err.clear();
        check(!validate_exl3_prefill_host(expert_host, false, true, err) &&
                  err.find("uniform cache open") != std::string::npos,
              "expert host uniform cache open refused on mixed-family layers [" + err + "]");
        err.clear();
        check(validate_exl3_prefill_host(expert_host, false, false, err),
              "expert host sized-cache mode allowed [" + err + "]");

        Exl3PrefillHost uniform_host = expert_host;
        uniform_host.layers = l2_binding;
        uniform_host.n_layers = 1;
        check(validate_exl3_prefill_host(uniform_host, true, true, err),
              "uniform-only expert host peer + uniform cache allowed [" + err + "]");
        Exl3PrefillHost mixed_only_host = expert_host;
        mixed_only_host.layers = l1_binding;
        mixed_only_host.n_layers = 1;
        check(!validate_exl3_prefill_host(mixed_only_host, true, false, err),
              "mixed-only expert host peer mode refused [" + err + "]");
        err.clear();
        check(!validate_exl3_prefill_host(mixed_only_host, false, true, err),
              "mixed-only expert host uniform cache refused [" + err + "]");
        err.clear();

        // Per-layer-uniform-but-different-size uniform cache refusal (direct policy summaries).
        V8LayerSummary sa = s2;
        V8LayerSummary sb = s2;
        sb.blob_bytes_per_expert += 256;
        sb.min_blob_bytes = sb.blob_bytes_per_expert;
        sb.max_blob_bytes = sb.blob_bytes_per_expert;
        sb.stride_bytes = sb.blob_bytes_per_expert;
        check(v8_uniform_cache_open_verdict({sa, sb}).allowed == false,
              "uniform cache open refuses per-layer blob-size mismatch");
        check(v8_sized_cache_open_verdict({sa, sb}).allowed,
              "sized cache open allows per-layer blob-size mismatch");

        // Scheduling/cache preconditions.
        check(!validate_exl3_prefill_scheduling(*l1_binding, true, 0, false, err) &&
                  err.find("mixed/non-uniform") != std::string::npos,
              "mixed v8 active engine staging/cache refused [" + err + "]");
        err.clear();
        check(validate_exl3_prefill_scheduling(*l1_binding, false, 0, false, err),
              "mixed v8 with no engine staging/cache passes scheduling [" + err + "]");
        err.clear();
        check(!validate_exl3_prefill_scheduling(*l2_binding, true, 1, false, err),
              "uniform v8 engine staged byte-count mismatch refused [" + err + "]");
        err.clear();
        check(validate_exl3_prefill_scheduling(*l2_binding, true, l2_binding->v8_summary.blob_bytes_per_expert,
                                               false, err),
              "uniform v8 engine staged exact byte-count passes [" + err + "]");
        err.clear();
        check(validate_exl3_prefill_scheduling(*l2_binding, false, 0, true, err),
              "uniform v8 scheduling + uniform cache allowed [" + err + "]");
        err.clear();
        check(!validate_exl3_prefill_scheduling(*l1_binding, false, 0, true, err),
              "mixed v8 scheduling + uniform cache refused [" + err + "]");
        err.clear();

        // Placement audit + plan across mixed-family expert layers (dense layer 2 shares expert layer 2).
        std::vector<V8LayerTable> tables{l1_binding->v8_table, l2_binding->v8_table};
        std::vector<std::pair<int32_t, int32_t>> ranked{{1, 0}, {1, 1}, {2, 0}, {2, 1}};
        V8PlacementBudgets budgets;
        budgets.vram_bytes = 1ull << 30;
        budgets.ram_bytes = 0;
        budgets.guard_bytes = 256;
        V8PlacementPlan plan = plan_v8_placement(tables, ranked, budgets);
        check(plan.ok, "placement plan succeeds for mixed-family expert layers [" + plan.error + "]");
        check(!plan.audit.uniform_layout && !plan.audit.peer_allowed && !plan.audit.peer_refusal.empty() &&
                  !plan.audit.expert_profile_limitation.empty(),
              "placement audit records non-uniform v8 peer refusal + profile caveat");
        check(plan.entries.size() == 4 && plan.vram_slot_sizes.size() == 4 && plan.vram_slot_offsets.size() == 5,
              "placement plan emits per-expert VRAM slots for all 4 pairs");
        bool plan_slot_bounds_ok = plan.entries.size() == 4 && plan.vram_slot_sizes.size() == 4 &&
                                   plan.vram_slot_offsets.size() == 5;
        if (plan_slot_bounds_ok) {
            uint64_t cursor = 0;
            for (size_t i = 0; i < plan.entries.size(); ++i) {
                const V8PlacementEntry& e = plan.entries[i];
                const V8LayerTable& t = (e.layer == 1) ? tables[0] : tables[1];
                const V8Record& rec = t.experts[(size_t) e.expert];
                const uint64_t room = align_up_u64(rec.blob_bytes + budgets.guard_bytes, kExl3SlotAlign);
                plan_slot_bounds_ok = plan_slot_bounds_ok && e.location == V8Location::Vram &&
                                      e.blob_bytes == rec.blob_bytes && e.slot_bytes == room &&
                                      (int64_t) i == e.vram_slot && plan.vram_slot_sizes[i] == rec.blob_bytes &&
                                      plan.vram_slot_offsets[i] == cursor;
                cursor += room;
            }
            plan_slot_bounds_ok = plan_slot_bounds_ok && plan.vram_slot_offsets[4] == cursor &&
                                  plan.vram_total_bytes == cursor;
        }
        check(plan_slot_bounds_ok, "placement VRAM slots are per-expert blob_bytes + guard, no overlap");
        check(plan.vram_slot_sizes.size() == 4 && plan.vram_slot_sizes[0] != plan.vram_slot_sizes[1],
              "non-uniform v8 layer 1 yields distinct per-expert slot sizes");
        budgets.vram_bytes = 0;
        budgets.ram_bytes = 1ull << 30;
        budgets.guard_bytes = 0;
        V8PlacementPlan ram_plan = plan_v8_placement(tables, ranked, budgets);
        check(ram_plan.ok && ram_plan.entries.size() == 4 &&
                  std::all_of(ram_plan.entries.begin(), ram_plan.entries.end(),
                              [](const V8PlacementEntry& e) { return e.location == V8Location::Ram; }),
              "placement plan tiers mixed-family experts to RAM when VRAM budget 0");
        V8PlacementPlan bad_layer = plan_v8_placement(tables, {{99, 0}}, budgets);
        neg("placement_unknown_layer", !bad_layer.ok);
        V8PlacementPlan bad_expert = plan_v8_placement(tables, {{1, 5}}, budgets);
        neg("placement_expert_out_of_range", !bad_expert.ok);
        std::vector<V8LayerTable> dup_tables{l1_binding->v8_table, l1_binding->v8_table};
        V8PlacementPlan dup_plan = plan_v8_placement(dup_tables, {{1, 0}}, budgets);
        neg("placement_duplicate_layer", !dup_plan.ok);
    }

    // ---- dense staged/scheduled blob bounds + active parity ----
    {
        const DenseLayerBinding& b0 = dense_loader.layers[0];
        const DenseLayerBinding& b2 = dense_loader.layers[1];
        const DenseProjectionRole role = DenseProjectionRole::MlpGate;
        const DenseDequantLayout& lay0 = b0.layouts[(size_t) role];
        std::vector<uint8_t> blob0;
        check(read_range(pack_path, lay0.blob_offset, lay0.blob_bytes, blob0),
              "read layer0 MlpGate blob");
        std::vector<uint8_t> short_blob(blob0.size() > 1 ? blob0.size() - 1 : 0, 0x11);
        std::vector<uint8_t> long_blob(blob0.size() + 1, 0x22);
        err.clear();
        neg("dense_stage_null_blob",
            !exl3_dense_loader_stage_blob(&dense_loader, 0, role, nullptr, lay0.blob_bytes, err));
        neg("dense_stage_short_blob",
            !exl3_dense_loader_stage_blob(&dense_loader, 0, role, short_blob.data(), short_blob.size(), err));
        neg("dense_stage_long_blob",
            !exl3_dense_loader_stage_blob(&dense_loader, 0, role, long_blob.data(), long_blob.size(), err));
        check(exl3_dense_loader_stage_blob(&dense_loader, 0, role, blob0.data(), blob0.size(), err),
              "dense exact-size host staged blob accepted [" + err + "]");
        const uint8_t* sb = nullptr;
        uint64_t sbn = 0;
        check(exl3_dense_loader_scheduled_blob(&dense_loader, 0, role, &sb, &sbn, err) && sb != nullptr &&
                  sbn == lay0.blob_bytes && sb == dense_loader.staged[0].bytes.data(),
              "dense scheduled lookup returns exact staged blob bounds");
        const uint8_t* missing_sb = nullptr;
        uint64_t missing_sbn = 99;
        check(exl3_dense_loader_scheduled_blob(&dense_loader, 4, role, &missing_sb, &missing_sbn, err) &&
                  missing_sb == nullptr && missing_sbn == 0,
              "dense scheduled lookup unknown layer returns null/0 (no bogus blob)");

        // Device staging bounds (host pointer stands in for a device pointer).
        std::vector<uint8_t> dev_blob(blob0.size(), 0x33);
        neg("dense_stage_device_null",
            !exl3_dense_loader_stage_device_blob(&dense_loader, 0, DenseProjectionRole::AttnQ, nullptr,
                                                 lay0.blob_bytes, err));
        neg("dense_stage_device_short",
            !exl3_dense_loader_stage_device_blob(&dense_loader, 0, DenseProjectionRole::AttnQ, dev_blob.data(),
                                                 dev_blob.size() - 1, err));
        neg("dense_stage_device_long",
            !exl3_dense_loader_stage_device_blob(&dense_loader, 0, DenseProjectionRole::AttnQ, dev_blob.data(),
                                                 dev_blob.size() + 1, err));
        check(exl3_dense_loader_stage_device_blob(&dense_loader, 0, DenseProjectionRole::AttnQ, dev_blob.data(),
                                                  dev_blob.size(), err),
              "dense exact-size device staged blob accepted [" + err + "]");
        const uint8_t* dsb = nullptr;
        uint64_t dsbn = 0;
        check(exl3_dense_loader_scheduled_blob(&dense_loader, 0, DenseProjectionRole::AttnQ, &dsb, &dsbn, err) &&
                  dsb == dev_blob.data() && dsbn == dev_blob.size(),
              "dense scheduled lookup returns device staged pointer/bounds");

        // Dense active dispatch: independent reference parity, dequant-once, repeat + scheduled bitwise.
        CpuGemmCtx gctx;
        Exl3EngineOps ops;
        ops.ctx = &gctx;
        ops.gemm_f16 = &cpu_gemm;
        const int64_t T = 3, K = 128, N = 128;
        std::vector<uint16_t> x((size_t) (T * K));
        for (size_t i = 0; i < x.size(); ++i) x[i] = strata::kernels::f16_from_f32(0.13f * std::sin((float) i * 0.7f));
        std::vector<uint16_t> w16((size_t) (N * K), 0);
        std::vector<float> y((size_t) (T * N), 0.0f);
        DenseRunStats st;
        check(run_dense(dense_host, ops, 0, role, x, w16, y, T, &blob0, blob0.size(), st, err),
              "layer0 MlpGate scheduled dispatch parity run [" + err + "]");
        check(st.dequant_calls == 1 && st.gemm_calls == 1 && gctx.calls == 1,
              "layer0 MlpGate dequant-once + 1 GEMM");
        auto ref_w0 = transpose_ref_weight(ref_decode_weight(blob0, 128, 128, 8, 2), 128, 128);
        double deq_num = 0.0, deq_den = 0.0;
        for (size_t i = 0; i < w16.size(); ++i) {
            const double got = strata::kernels::f32_from_f16(w16[i]);
            const double ref = (double) ref_w0[i];
            deq_num = std::max(deq_num, std::fabs(got - ref));
            deq_den = std::max(deq_den, std::fabs(ref));
        }
        const double deq_rel = deq_num / std::max(deq_den, 1e-12);
        check(deq_rel <= 1e-3, "dense active dequant max_rel <= 1e-3");
        const auto y_ref = ref_gemm(x, ref_w0, T, N, K);
        const double gemm_rel = max_rel_vals(y, y_ref);
        check(gemm_rel <= 2e-2, "dense active GEMM parity max_rel <= 2e-2");
        // Repeat dispatch with fresh buffers must be bit-identical.
        std::vector<uint16_t> w16_r((size_t) (N * K), 0);
        std::vector<float> y_r((size_t) (T * N), 0.0f);
        DenseRunStats st_r;
        check(run_dense(dense_host, ops, 0, role, x, w16_r, y_r, T, &blob0, blob0.size(), st_r, err) &&
                  st_r.dequant_calls == 1 && st_r.gemm_calls == 1 &&
                  std::memcmp(w16.data(), w16_r.data(), w16.size() * 2u) == 0 &&
                  std::memcmp(y.data(), y_r.data(), y.size() * sizeof(float)) == 0,
              "dense active repeat dispatch bit-identical (w16 + y)");
        // Resolver path (no scheduled) must be bitwise identical to scheduled path.
        std::vector<uint16_t> w16_ns((size_t) (N * K), 0);
        std::vector<float> y_ns((size_t) (T * N), 0.0f);
        DenseRunStats st_ns;
        check(run_dense(dense_host, ops, 0, role, x, w16_ns, y_ns, T, nullptr, 0, st_ns, err) &&
                  st_ns.dequant_calls == 1 && st_ns.gemm_calls == 1 &&
                  std::memcmp(w16.data(), w16_ns.data(), w16.size() * 2u) == 0 &&
                  std::memcmp(y.data(), y_ns.data(), y.size() * sizeof(float)) == 0,
              "dense active scheduled vs resolver path bitwise exact");
        // Short scheduled blob (and 0 byte count) fails closed at dispatch.
        std::vector<uint8_t> short_sched(blob0.size() - 1, 0x44);
        std::vector<uint16_t> w16_bad((size_t) (N * K), 0);
        std::vector<float> y_bad((size_t) (T * N), 0.0f);
        DenseRunStats st_bad;
        neg("dense_dispatch_short_scheduled_blob",
            !run_dense(dense_host, ops, 0, role, x, w16_bad, y_bad, T, &short_sched, short_sched.size(), st_bad, err));
        DenseRunStats st_zero;
        neg("dense_dispatch_zero_scheduled_bytes",
            !run_dense(dense_host, ops, 0, role, x, w16_bad, y_bad, T, &blob0, 0, st_zero, err));
        // Shared layer 2 dense dispatch also active and dequant-once.
        const DenseDequantLayout& lay2 = b2.layouts[(size_t) DenseProjectionRole::MlpUp];
        std::vector<uint8_t> blob2;
        check(read_range(pack_path, lay2.blob_offset, lay2.blob_bytes, blob2),
              "read layer2 MlpUp blob");
        std::vector<uint16_t> w16_2((size_t) (N * K), 0);
        std::vector<float> y_2((size_t) (T * N), 0.0f);
        DenseRunStats st2;
        check(run_dense(dense_host, ops, 2, DenseProjectionRole::MlpUp, x, w16_2, y_2, T, &blob2, blob2.size(),
                        st2, err) &&
                  st2.dequant_calls == 1 && st2.gemm_calls == 1,
              "shared dense+expert layer 2 dense dispatch active [" + err + "]");
        const auto ref_w2 = transpose_ref_weight(ref_decode_weight(blob2, 128, 128, 8, 2), 128, 128);
        const auto y_ref2 = ref_gemm(x, ref_w2, T, N, K);
        check(max_rel_vals(y_2, y_ref2) <= 2e-2, "shared layer 2 dense GEMM parity <= 2e-2");
        // Range check / mixed-layout guards via direct helpers.
        DenseDequantLayout bad_lay = lay0;
        bad_lay.blob_offset = (uint64_t) std::filesystem::file_size(pack_path) + 8;
        bad_lay.blob_bytes = 4;
        neg("dense_blob_range_outside_pack",
            !exl3_dense_fullpath_check_blob_range(pack, bad_lay, err));
        strata::exl3load::Exl3Pack mixed_pack = pack;
        strata::exl3load::Exl3DenseDesc mixed_desc;
        mixed_desc.name = "model.layers.2.self_attn.q_proj.weight";
        mixed_desc.dtype = "F16";
        mixed_desc.rows = 128;
        mixed_desc.cols = 128;
        mixed_desc.shape = {128, 128};
        mixed_desc.blob_bytes = 128 * 128 * 2;
        mixed_pack.dense.push_back(mixed_desc);
        neg("dense_mixed_exl3_raw_dense_layer",
            !exl3_dense_fullpath_check_mixed(mixed_pack, 2, err));
        DenseLayerBinding mixed_binding;
        bool is_mixed_exl3 = false;
        neg("dense_resolve_mixed_layer_refused",
            !resolve_dense_layer_binding(mixed_pack, 2, geom, mixed_binding, &is_mixed_exl3, err));
        Exl3DensePrefillHost bad_host;
        neg("dense_missing_host_hooks", !validate_dense_prefill_host(bad_host, err));
        neg("dense_resolve_missing_name",
            !exl3_dense_loader_resolve_blob(&dense_loader, "__missing_dense_matrix__", &sb, &sbn, err));
        neg("dense_stage_unknown_role",
            !exl3_dense_loader_stage_blob(&dense_loader, 3, role, blob0.data(), blob0.size(), err));
    }

    // ---- expert scheduled blob bounds + mixed-family active parity ----
    {
        const int64_t rows = 4, N = 128, F = 128;
        SeamBuffers b;
        init_seam_buffers(b, rows, N, F);
        CpuGemmCtx dummy_gemm;
        (void) dummy_gemm;
        // Use production host prompt hooks for dequant/gemm/swiglu reference callbacks.
        const Exl3PromptHooks cpu_hooks = make_host_prompt_hooks(&expert_ctx.pc);
        Exl3EngineOps ops;
        ops.ctx = &expert_ctx.pc;
        ops.gemm_f16 = cpu_hooks.gemm_f16;
        ops.swiglu_interleaved = cpu_hooks.swiglu_interleaved;
        check(ops.gemm_f16 != nullptr && ops.swiglu_interleaved != nullptr,
              "expert host CPU gemm/swiglu hooks present");

        // Layer 1 mixed-rate expert 1 (non-uniform authoritative record) resolver path.
        SeamBuffers b1;
        init_seam_buffers(b1, rows, N, F);
        Exl3SeamRun r1 = make_seam_run(1, l1_binding, 1, rows, b1, N, F);
        PromptRunStats st1;
        check(dispatch_exl3_prefill_seam(Exl3PrefillSeam::PerExpertCompute, expert_host, ops, r1, &st1, err),
              "layer1 mixed-rate expert1 resolver dispatch [" + err + "]");
        check(st1.dequant_calls == 1 && st1.gemm_calls == 2 && st1.swiglu_calls == 1 &&
                  st1.blob_bytes == (int64_t) l1_binding->experts[1].blob_bytes,
              "expert seam dequant-once + 2 GEMM + swiglu + authoritative record bytes");
        // Repeat dispatch bit-identical.
        std::vector<float> down_ref1 = b1.down_acc;
        std::fill(b1.down_acc.begin(), b1.down_acc.end(), 0.0f);
        PromptRunStats st1r;
        check(dispatch_exl3_prefill_seam(Exl3PrefillSeam::PerExpertCompute, expert_host, ops, r1, &st1r, err) &&
                  std::memcmp(b1.down_acc.data(), down_ref1.data(), down_ref1.size() * sizeof(float)) == 0,
              "expert seam layer1 repeat dispatch bit-identical");
        // Scheduled blob path must be bitwise identical to resolver path (exact parity where active).
        std::vector<uint8_t> blob1;
        const auto& rec1 = l1_binding->v8_table.experts[(size_t) 1];
        check(read_range(pack_path, rec1.offset, rec1.blob_bytes, blob1),
              "read layer1 expert1 authoritative blob");
        SeamBuffers b1s;
        init_seam_buffers(b1s, rows, N, F);
        Exl3SeamRun r1s = make_seam_run(1, l1_binding, 1, rows, b1s, N, F);
        r1s.scheduled_blob = blob1.data();
        r1s.scheduled_blob_bytes = blob1.size();
        PromptRunStats st1s;
        check(dispatch_exl3_prefill_seam(Exl3PrefillSeam::PerExpertCompute, expert_host, ops, r1s, &st1s, err) &&
                  st1s.dequant_calls == 1 && st1s.gemm_calls == 2 &&
                  std::memcmp(b1s.down_acc.data(), down_ref1.data(), down_ref1.size() * sizeof(float)) == 0,
              "expert seam scheduled blob path bitwise exact vs resolver");
        // Short scheduled blob fails closed.
        Exl3SeamRun r_short = make_seam_run(1, l1_binding, 1, rows, b1s, N, F);
        r_short.scheduled_blob = blob1.data();
        r_short.scheduled_blob_bytes = blob1.size() - 1;
        PromptRunStats st_short;
        neg("expert_dispatch_short_scheduled_blob",
            !dispatch_exl3_prefill_seam(Exl3PrefillSeam::PerExpertCompute, expert_host, ops, r_short, &st_short, err));
        Exl3SeamRun r_zero = make_seam_run(1, l1_binding, 1, rows, b1s, N, F);
        r_zero.scheduled_blob = blob1.data();
        r_zero.scheduled_blob_bytes = 0;
        PromptRunStats st_zero;
        neg("expert_dispatch_zero_scheduled_bytes",
            !dispatch_exl3_prefill_seam(Exl3PrefillSeam::PerExpertCompute, expert_host, ops, r_zero, &st_zero, err));

        // Shared layer 2 uniform expert 0 dispatch active with dense family on same layer.
        SeamBuffers b2;
        init_seam_buffers(b2, rows, N, F);
        Exl3SeamRun r2 = make_seam_run(2, l2_binding, 0, rows, b2, N, F);
        PromptRunStats st2;
        check(dispatch_exl3_prefill_seam(Exl3PrefillSeam::PerExpertCompute, expert_host, ops, r2, &st2, err) &&
                  st2.dequant_calls == 1 && st2.gemm_calls == 2 && st2.swiglu_calls == 1,
              "shared dense+expert layer 2 expert dispatch active [" + err + "]");
    }

    // ---- dense host missing hooks callsite default-off/fail-closed ----
    {
        Exl3DensePrefillHost bad;
        bool handled = true;
        CpuGemmCtx g;
        Exl3EngineOps ops;
        ops.ctx = &g;
        ops.gemm_f16 = &cpu_gemm;
        std::vector<uint16_t> x(256, 0x3c00);
        std::vector<float> y(256, 0.0f);
        neg("dense_callsite_missing_host_hooks",
            !try_dispatch_dense_callsite(&bad, 0, DenseProjectionRole::AttnQ, x.data(), y.data(), 2, 0, 0,
                                         nullptr, 0, nullptr, ops, nullptr, &handled, err));
        check(handled == false && g.calls == 0, "missing dense host fails closed without calling GEMM");
    }

    // ---- expert host mixed binding re-validation / forged checks ----
    {
        Exl3PrefillHost bad = expert_host;
        bad.dequant_expert_f16 = nullptr;
        neg("expert_missing_dequant_hook", !validate_exl3_prefill_host(bad, false, false, err));
        Exl3PrefillHost thin = expert_host;
        thin.layers = nullptr;
        thin.n_layers = 0;
        neg("expert_thin_host_no_bindings", !validate_exl3_prefill_host(thin, false, false, err));
    }

    // ---- runtime negctl summary + cleanup ----
    bool runtime_all_ok = true;
    for (const auto& kv : runtime_negctls) runtime_all_ok = runtime_all_ok && kv.second;
    check(runtime_all_ok, "all named runtime negctls refused fail-closed");
    check(runtime_negctls.size() >= 16, "named runtime negctl count >= 16");

    std::printf("exl3_mixed_family_guard_test: checks=%d failed=%d runtime_negctls=%zu all_ok=%d\n",
                g_checks, g_fails, runtime_negctls.size(), g_fails == 0 ? 1 : 0);
    cleanup_tmp_paths();
    return g_fails == 0 ? 0 : 1;
}
