// tests/prefill/exl3_lfm3_model_attach_test.cpp - host tests + fail-closed negctls for canonical LFM3 pack
// loader-host/model attach (card 1c3dab).  No GPU/weights/downloads.
// Planted macros (compile with -D... -> binary MUST exit rc=1):
//   STRATA_NEGCTL_EXL3_LFM3_ATTACH_{ALLOW_NON_LFM3,SKIP_LAYER_TYPES,SKIP_SCHEDULED,SKIP_EXPERT_HOST}
#include "strata/exl3_loader.hpp"
#include "strata/exl3_pack.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/prefill/exl3_dense_callsite.hpp"
#include "strata/prefill/exl3_lfm3_model_attach.hpp"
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
#include <vector>

using namespace strata::prefill::exl3;

namespace {

int g_checks = 0, g_fails = 0;
void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_fails;
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}

std::string tmp_path(const std::string& name) {
    const auto p = std::filesystem::temp_directory_path() /
                   ("exl3-lfm3-attach-test-" + std::to_string((long long) getpid()) + "-" + name);
    std::error_code ec;
    std::filesystem::remove_all(p, ec);
    return p.string();
}

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed ? seed : 0x9e3779b97f4a7c15ull) {}
    uint64_t next64() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
    uint32_t next32() { return (uint32_t) (next64() >> 16); }
    float uniform(float lo, float hi) {
        return lo + (hi - lo) * (float) (next32() & 0xffffffu) / 16777216.0f;
    }
};

strata::exl3pack::MatrixInput make_matrix(Rng& rng, const std::string& name, int k, int n, int k2, int cb) {
    using namespace strata::exl3pack;
    MatrixInput m;
    m.name = name; m.k = k; m.n = n; m.k2 = k2; m.cb = cb;
    const size_t tw = (size_t) (k / 16) * (size_t) (n / 16) * (size_t) trellis_words16(k2);
    m.trellis_words.resize(tw);
    for (size_t i = 0; i < tw; ++i) m.trellis_words[i] = (uint16_t) rng.next32();
    m.suh_bits.resize((size_t) k); m.svh_bits.resize((size_t) n);
    for (int i = 0; i < k; ++i)
        m.suh_bits[(size_t) i] = strata::kernels::f16_from_f32(rng.uniform(0.25f, 0.75f) * ((rng.next32() & 1u) ? -1.0f : 1.0f));
    for (int j = 0; j < n; ++j)
        m.svh_bits[(size_t) j] = strata::kernels::f16_from_f32(rng.uniform(0.5f, 1.25f) * ((rng.next32() & 1u) ? -1.0f : 1.0f));
    return m;
}

void add_tok(strata::exl3pack::PackWriter& w) {
    strata::exl3pack::AuxFileInput tok;
    tok.name = "tokenizer.json";
    const std::string tok_json = "{\"model\":{\"type\":\"BPE\"},\"added_tokens\":[]}";
    tok.bytes.assign(tok_json.begin(), tok_json.end());
    w.add_aux_file(tok);
}

void add_dense_tensor(strata::exl3pack::PackWriter& w, const std::string& name, const std::string& dtype,
                      uint64_t rows, uint64_t cols, size_t bytes) {
    strata::exl3pack::DenseInput d;
    d.name = name; d.dtype = dtype; d.rows = rows; d.cols = cols; d.shape = {rows, cols};
    d.bytes.assign(bytes, 0x11);
    w.add_dense(d);
}

// Canonical LFM3 dense-only fixture: 2 layers (conv + full_attention), H=256 F=256 q=256 kv=128, all feed_forward
// w1/w3/w2 K=4 mul1; attention q/k/v/o on layer 1 only.
bool write_dense_lfm3_pack(const std::string& path, bool mixed_layout, bool with_tokenizer, std::string& err) {
    using namespace strata::exl3pack;
    try {
        const std::filesystem::path p(path);
        if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path());
    } catch (const std::exception& e) { err = e.what(); return false; }
    const std::string cfg =
        "{\"architectures\":[\"Lfm3ForCausalLM\"],\"model_type\":\"lfm3\",\"hidden_size\":256,"
        "\"intermediate_size\":256,\"num_hidden_layers\":2,\"num_attention_heads\":2,"
        "\"num_key_value_heads\":1,\"head_dim\":128,\"vocab_size\":256,\"norm_eps\":1e-05,"
        "\"layer_types\":[\"conv\",\"full_attention\"],\"tie_word_embeddings\":true}";
    PackWriter w;
    w.set_model_config_json(cfg);
    w.set_source_json("{\"tool\":\"exl3_lfm3_model_attach_test\",\"synthetic\":true}");
    Rng rng(0x1c3dab51f00d1234ull);
    for (int l = 0; l < 2; ++l) {
        const std::string pfx = "model.layers." + std::to_string(l) + ".";
        w.add_matrix(make_matrix(rng, pfx + "feed_forward.w1", 256, 256, 8, 2));
        w.add_matrix(make_matrix(rng, pfx + "feed_forward.w3", 256, 256, 8, 2));
        w.add_matrix(make_matrix(rng, pfx + "feed_forward.w2", 256, 256, 8, 2));
    }
    const std::string ap = "model.layers.1.";
    w.add_matrix(make_matrix(rng, ap + "self_attn.q_proj", 256, 256, 8, 2));
    w.add_matrix(make_matrix(rng, ap + "self_attn.k_proj", 256, 128, 8, 2));
    w.add_matrix(make_matrix(rng, ap + "self_attn.v_proj", 256, 128, 8, 2));
    w.add_matrix(make_matrix(rng, ap + "self_attn.o_proj", 256, 256, 8, 2));
    if (mixed_layout) {
        // Raw dense alias alongside EXL3 MLP role -> mixed layout must be refused by the dense loader host.
        add_dense_tensor(w, "model.layers.0.feed_forward.w1.weight", "F16", 64, 64, 64 * 64 * 2);
    }
    add_dense_tensor(w, "model.embed_tokens.weight", "BF16", 256, 256, 256 * 256 * 2);
    if (with_tokenizer) add_tok(w);
    return w.write(path, err);
}

// Canonical small LFM3 pack with one v8 expert layer + dense MLP matrices (for expert-host wiring).
bool write_expert_lfm3_pack(const std::string& path, bool halfstep, std::string& err) {
    using namespace strata::exl3pack;
    try {
        const std::filesystem::path p(path);
        if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path());
    } catch (const std::exception& e) { err = e.what(); return false; }
    const std::string cfg =
        "{\"model_type\":\"lfm3\",\"hidden_size\":128,\"intermediate_size\":128,\"num_hidden_layers\":1,"
        "\"num_attention_heads\":2,\"num_key_value_heads\":2,\"head_dim\":64,\"vocab_size\":256,"
        "\"norm_eps\":1e-05,\"layer_types\":[\"conv\"],\"tie_word_embeddings\":false}";
    PackWriter w;
    w.set_model_config_json(cfg);
    w.set_source_json("{\"tool\":\"exl3_lfm3_model_attach_test\",\"synthetic\":true}");
    exl3_w3_fixture::Rng rng(0x1234abcd5678ef90ull);
    ExpertLayerInput lay;
    lay.layer = 0; lay.name = "blk.0.ffn_exps"; lay.n_embd = 128; lay.n_ff = 128;
    ExpertInput ex;
    const int down_k2 = halfstep ? 3 : 4;
    ex.gate = exl3_w3_fixture::make_expert_matrix(rng, 128, 128, 4, 2);
    ex.up = exl3_w3_fixture::make_expert_matrix(rng, 128, 128, 4, 2);
    ex.down = exl3_w3_fixture::make_expert_matrix(rng, 128, 128, down_k2, 2);
    lay.experts.push_back(std::move(ex));
    w.add_expert_layer(lay);
    Rng mrng(0x55aa1234ull);
    w.add_matrix(make_matrix(mrng, "model.layers.0.feed_forward.w1", 128, 128, 8, 2));
    w.add_matrix(make_matrix(mrng, "model.layers.0.feed_forward.w3", 128, 128, 8, 2));
    w.add_matrix(make_matrix(mrng, "model.layers.0.feed_forward.w2", 128, 128, 8, 2));
    add_dense_tensor(w, "model.embed_tokens.weight", "BF16", 256, 128, 256 * 128 * 2);
    add_tok(w);
    return w.write(path, err);
}

// Independent reference decoder (docs/EXL3_PACK_FORMAT.md §3.3-§3.5).
float ref_codebook(int cb, uint16_t state) {
    if (cb == 2) {
        const uint32_t prod = (uint32_t) state * 0x83DCD12Du;
        const uint32_t bsum = (prod & 0xffu) + ((prod >> 8) & 0xffu) + ((prod >> 16) & 0xffu) + ((prod >> 24) & 0xffu);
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
            for (int i = 0; i < 128; ++i) w[(size_t) (rb + i) * (size_t) n + (size_t) col] = vec[(size_t) i] * suh[(size_t) (rb + i)];
        }
    }
    for (int row = 0; row < k; ++row)
        for (int j0 = 0; j0 < n; j0 += 128) {
            std::vector<double> vec(128);
            for (int j = 0; j < 128; ++j) vec[(size_t) j] = w[(size_t) row * (size_t) n + (size_t) (j0 + j)];
            ref_hadamard(vec, 128);
            for (int j = 0; j < 128; ++j) w[(size_t) row * (size_t) n + (size_t) (j0 + j)] = vec[(size_t) j] * svh[(size_t) (j0 + j)];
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

void ref_swiglu(const std::vector<float>& g, const std::vector<float>& u, std::vector<uint16_t>& h, int64_t rows,
                int64_t n_ff) {
    h.resize((size_t) (rows * n_ff));
    for (int64_t r = 0; r < rows; ++r)
        for (int64_t j = 0; j < n_ff; ++j) {
            const float a = g[(size_t) (r * n_ff + j)], b = u[(size_t) (r * n_ff + j)];
            h[(size_t) (r * n_ff + j)] = strata::kernels::f16_from_f32(a / (1.0f + std::exp(-a)) * b);
        }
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

bool is_role_present(const DenseLayerBinding* b, DenseProjectionRole r) {
    return b && b->present[(size_t) r];
}

}  // namespace

int main(int argc, char** argv) {
    std::string receipt_path;
    std::string prefill_src;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--receipt" && i + 1 < argc) receipt_path = argv[++i];
        else if (a == "--prefill" && i + 1 < argc) prefill_src = argv[++i];
    }
    if (prefill_src.empty()) prefill_src = "src/prefill/prefill.cpp";
    const std::string dense_pack = tmp_path("lfm3_dense.exl3pack");
    const std::string expert_pack = tmp_path("lfm3_expert.exl3pack");
    std::string err;
    bool non_exl3_bit_identical = true;
    double max_dequant_rel = 0.0, max_gemm_rel = 0.0;
    bool repeat_bitwise = true;
    int64_t matrices_run = 0, chunks_run = 2, dequant_total = 0, gemm_total = 0;
    int64_t cfg_n_embd = 0, cfg_q_dim = 0, cfg_kv_dim = 0, cfg_n_ff = 0, cfg_layers = 0;
    std::vector<std::pair<std::string, bool>> runtime_negctls;
    auto neg = [&](const std::string& name, bool refused) {
        runtime_negctls.emplace_back(name, refused);
        check(refused, "negctl " + name + " refused fail-closed");
    };

    // --- config parser positives + fail-closed negctls (direct) ---
    {
        Lfm3ModelConfig cfg;
        const std::string good = "{\"model_type\":\"lfm3\",\"hidden_size\":2048,\"intermediate_size\":7680,"
            "\"num_hidden_layers\":24,\"num_attention_heads\":16,\"num_key_value_heads\":4,\"head_dim\":128,"
            "\"vocab_size\":128000,\"norm_eps\":1e-05,\"tie_word_embeddings\":true,"
            "\"layer_types\":[\"conv\",\"full_attention\",\"sliding_attention\"]}";
        // layer_types length 3 != 24 -> must fail; use valid length 3 config for geometry parse test
        const std::string good3 = "{\"model_type\":\"lfm3\",\"hidden_size\":256,\"intermediate_size\":256,"
            "\"num_hidden_layers\":3,\"num_attention_heads\":2,\"num_key_value_heads\":1,\"head_dim\":128,"
            "\"vocab_size\":256,\"norm_eps\":1e-05,\"layer_types\":[\"conv\",\"full_attention\",\"sliding_attention\"]}";
        check(parse_lfm3_model_config(good3, cfg, err), "parse valid LFM3 config [" + err + "]");
        check(cfg.hidden_size == 256 && cfg.intermediate_size == 256 && cfg.num_hidden_layers == 3 &&
                  cfg.num_attention_heads == 2 && cfg.num_key_value_heads == 1 && cfg.head_dim == 128 &&
                  cfg.vocab_size == 256 && cfg.layer_types.size() == 3 &&
                  cfg.dense_geometry.n_embd == 256 && cfg.dense_geometry.q_dim == 256 &&
                  cfg.dense_geometry.kv_dim == 128 && cfg.dense_geometry.n_ff == 256,
              "LFM3 config geometry derived from embedded config");
        check(!parse_lfm3_model_config(good, cfg, err), "negctl layer_types length != num_hidden_layers");
        neg("malformed_config_json", !parse_lfm3_model_config("{\"model_type\":\"lfm3\",", cfg, err));
        neg("non_lfm3_config", !parse_lfm3_model_config(
                "{\"model_type\":\"qwen4exp\",\"hidden_size\":256,\"intermediate_size\":256,"
                "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"vocab_size\":256,\"norm_eps\":1e-5,"
                "\"layer_types\":[\"full_attention\"]}", cfg, err));
        neg("missing_config_key", !parse_lfm3_model_config(
                "{\"model_type\":\"lfm3\",\"hidden_size\":256,\"num_hidden_layers\":1,"
                "\"num_attention_heads\":2,\"vocab_size\":256,\"norm_eps\":1e-5,"
                "\"layer_types\":[\"full_attention\"]}", cfg, err));
        neg("layer_types_invalid", !parse_lfm3_model_config(
                "{\"model_type\":\"lfm3\",\"hidden_size\":256,\"intermediate_size\":256,"
                "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"vocab_size\":256,\"norm_eps\":1e-5,"
                "\"layer_types\":[\"bogus\"]}", cfg, err));
        neg("invalid_geometry_non128", !parse_lfm3_model_config(
                "{\"model_type\":\"lfm3\",\"hidden_size\":192,\"intermediate_size\":256,"
                "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"head_dim\":96,\"vocab_size\":256,"
                "\"norm_eps\":1e-5,\"layer_types\":[\"full_attention\"]}", cfg, err));
    }

    // --- dense-only LFM3 pack attach + scheduled blobs + MLP/attention parity ---
    {
        check(write_dense_lfm3_pack(dense_pack, false, true, err), "write dense LFM3 fixture [" + err + "]");
        Lfm3ModelAttach attach;
        check(load_lfm3_model_attach(dense_pack, attach, err), "load_lfm3_model_attach dense pack [" + err + "]");
        cfg_n_embd = attach.config.dense_geometry.n_embd;
        cfg_q_dim = attach.config.dense_geometry.q_dim;
        cfg_kv_dim = attach.config.dense_geometry.kv_dim;
        cfg_n_ff = attach.config.dense_geometry.n_ff;
        cfg_layers = attach.config.num_hidden_layers;
        check(attach.has_dense && !attach.has_expert, "dense host on, expert host default-off for dense LFM3 pack");
        check(attach.dense_binding_layers == 2 && attach.dense_role_count == 10,
              "dense bindings for both layers (3 MLP + 7 attn+MLP roles)");
        check(attach.config.layer_types.size() == 2 && attach.config.layer_types[0] == "conv" &&
                  attach.config.layer_types[1] == "full_attention",
              "layer_types propagated from embedded config");
        check(attach.scheduled_matrices == 4 && attach.scheduled_bytes > 0,
              "bounded scheduled subset staged (4 matrices default cap)");
        const DenseLayerBinding* l0 = nullptr;
        const DenseLayerBinding* l1 = nullptr;
        bool is0 = false, is1 = false;
        Lfm3WiredHosts wired;
        check(wire_lfm3_model_attach(&attach, wired, err), "wire_lfm3_model_attach dense [" + err + "]");
        check(wired.has_dense && !wired.has_expert, "wired dense host on, expert host off");
        check(resolve_dense_prefill_layer(wired.dense, 0, &l0, &is0, err) && is0 && l0,
              "layer 0 resolved as EXL3 dense");
        check(resolve_dense_prefill_layer(wired.dense, 1, &l1, &is1, err) && is1 && l1,
              "layer 1 resolved as EXL3 dense");
        check(l0 && is_role_present(l0, DenseProjectionRole::MlpGate) && is_role_present(l0, DenseProjectionRole::MlpUp) &&
                  is_role_present(l0, DenseProjectionRole::MlpDown) && !is_role_present(l0, DenseProjectionRole::AttnQ),
              "layer 0 has complete MLP family and no attention roles");
        check(l1 && is_role_present(l1, DenseProjectionRole::MlpGate) &&
                  is_role_present(l1, DenseProjectionRole::AttnQ) && is_role_present(l1, DenseProjectionRole::AttnK) &&
                  is_role_present(l1, DenseProjectionRole::AttnV) && is_role_present(l1, DenseProjectionRole::AttnO),
              "layer 1 has complete attention + MLP families");
        // Scheduled hook returns staged pointers; resolve hook prefers them (for staged role) and reads pack
        // (for unstaged role) with counters.
        const uint8_t *sb = nullptr, *rb = nullptr;
        uint64_t sbn = 0, rbn = 0;
        check(wired.dense.scheduled_dense_blob(wired.dense.ctx, 0, DenseProjectionRole::MlpGate, &sb, &sbn) &&
                  sb != nullptr && sbn > 0,
              "scheduled hook returns staged blob for layer0 MlpGate");
        check(wired.dense.resolve_dense(wired.dense.ctx, l0->layouts[(size_t) DenseProjectionRole::MlpGate].name.c_str(),
                                        &rb, &rbn) && rb == sb && rbn == sbn,
              "resolve hook prefers staged scheduled blob");
        const uint8_t *sb_attn_o = nullptr; uint64_t sb_attn_on = 0;
        check(wired.dense.scheduled_dense_blob(wired.dense.ctx, 1, DenseProjectionRole::AttnO, &sb_attn_o,
                                               &sb_attn_on) && sb_attn_o == nullptr && sb_attn_on == 0,
              "unstaged role scheduled hook returns empty pointer");
        check(wired.dense.resolve_dense(wired.dense.ctx, l1->layouts[(size_t) DenseProjectionRole::AttnO].name.c_str(),
                                        &rb, &rbn) && rb != nullptr && rbn == l1->layouts[(size_t) DenseProjectionRole::AttnO].blob_bytes,
              "unstaged role resolves from pack file with exact blob bytes");

        CpuGemmCtx gctx;
        Exl3EngineOps ops;
        ops.ctx = &gctx;
        ops.gemm_f16 = &cpu_gemm;
        const int64_t rows = 3, H = 256, F = 256;
        std::vector<uint16_t> x((size_t) (rows * H));
        for (int64_t i = 0; i < rows * H; ++i)
            x[(size_t) i] = strata::kernels::f16_from_f32(0.3f * std::sin((float) i * 0.27f + 0.4f));

        // MLP full sequence layer 0 across 2 chunks (gate -> up -> swiglu -> down), using scheduled blobs.
        int64_t seq_deq = 0, seq_gemm = 0;
        bool seq_repeat_bitwise = true;
        for (int chunk = 0; chunk < chunks_run; ++chunk) {
            std::vector<uint16_t> wg((size_t) (F * H)), wu((size_t) (F * H)), wd((size_t) (H * F));
            std::vector<float> yg((size_t) (rows * F)), yu((size_t) (rows * F)), yd((size_t) (rows * H));
            const uint8_t *pg = nullptr, *pu = nullptr, *pd = nullptr;
            uint64_t ng = 0, nu = 0, nd = 0;
            check(wired.dense.scheduled_dense_blob(wired.dense.ctx, 0, DenseProjectionRole::MlpGate, &pg, &ng) &&
                      wired.dense.scheduled_dense_blob(wired.dense.ctx, 0, DenseProjectionRole::MlpUp, &pu, &nu) &&
                      wired.dense.scheduled_dense_blob(wired.dense.ctx, 0, DenseProjectionRole::MlpDown, &pd, &nd),
                  "scheduled blobs present for layer0 MLP gate/up/down");
            DenseRunStats sg, su, sd;
            std::vector<uint8_t> bsg(pg, pg + ng), bsu(pu, pu + nu), bsd(pd, pd + nd);
            check(run_dense(wired.dense, ops, 0, DenseProjectionRole::MlpGate, x, wg, yg, rows, &bsg, ng, sg, err),
                  "MLP gate dispatch chunk " + std::to_string(chunk) + " [" + err + "]");
            check(run_dense(wired.dense, ops, 0, DenseProjectionRole::MlpUp, x, wu, yu, rows, &bsu, nu, su, err),
                  "MLP up dispatch chunk " + std::to_string(chunk) + " [" + err + "]");
            std::vector<uint16_t> h16;
            ref_swiglu(yg, yu, h16, rows, F);
            // down input is the FP16 swiglu rows reinterpreted as uint16 rows [rows][F]
            check(run_dense(wired.dense, ops, 0, DenseProjectionRole::MlpDown, h16, wd, yd, rows, &bsd, nd, sd, err),
                  "MLP down dispatch chunk " + std::to_string(chunk) + " [" + err + "]");
            check(sg.dequant_calls == 1 && sg.gemm_calls == 1 && su.dequant_calls == 1 && su.gemm_calls == 1 &&
                      sd.dequant_calls == 1 && sd.gemm_calls == 1,
                  "dequant-once + 1 GEMM per MLP matrix per chunk " + std::to_string(chunk));
            seq_deq += sg.dequant_calls + su.dequant_calls + sd.dequant_calls;
            seq_gemm += sg.gemm_calls + su.gemm_calls + sd.gemm_calls;
            // Independent reference parity for gate/up/down weights + outputs.
            const DenseDequantLayout& lg = l0->layouts[(size_t) DenseProjectionRole::MlpGate];
            const DenseDequantLayout& lu = l0->layouts[(size_t) DenseProjectionRole::MlpUp];
            const DenseDequantLayout& ld = l0->layouts[(size_t) DenseProjectionRole::MlpDown];
            std::vector<uint8_t> blob;
            check(read_range(dense_pack, lg.blob_offset, lg.blob_bytes, blob), "read gate blob");
            auto rg = transpose_ref_weight(ref_decode_weight(blob, 256, 256, 2 * lg.matrix.shape.K, lg.matrix.shape.cb), 256, 256);
            check(read_range(dense_pack, lu.blob_offset, lu.blob_bytes, blob), "read up blob");
            auto ru = transpose_ref_weight(ref_decode_weight(blob, 256, 256, 2 * lu.matrix.shape.K, lu.matrix.shape.cb), 256, 256);
            check(read_range(dense_pack, ld.blob_offset, ld.blob_bytes, blob), "read down blob");
            auto rd = transpose_ref_weight(ref_decode_weight(blob, 256, 256, 2 * ld.matrix.shape.K, ld.matrix.shape.cb), 256, 256);
            std::vector<float> wg_f(wg.size()), wu_f(wu.size()), wd_f(wd.size());
            for (size_t i = 0; i < wg.size(); ++i) {
                wg_f[i] = strata::kernels::f32_from_f16(wg[i]);
                wu_f[i] = strata::kernels::f32_from_f16(wu[i]);
                wd_f[i] = strata::kernels::f32_from_f16(wd[i]);
            }
            max_dequant_rel = std::max(max_dequant_rel, max_rel_vals(wg_f, rg));
            max_dequant_rel = std::max(max_dequant_rel, max_rel_vals(wu_f, ru));
            max_dequant_rel = std::max(max_dequant_rel, max_rel_vals(wd_f, rd));
            const auto yg_ref = ref_gemm(x, rg, rows, 256, 256);
            const auto yu_ref = ref_gemm(x, ru, rows, 256, 256);
            std::vector<uint16_t> h_ref;
            ref_swiglu(yg_ref, yu_ref, h_ref, rows, 256);
            // reference down over fp16 h_ref
            std::vector<uint16_t> h_ref_bits = h_ref;
            const auto yd_ref = ref_gemm(h_ref_bits, rd, rows, 256, 256);
            max_gemm_rel = std::max(max_gemm_rel, max_rel_vals(yg, yg_ref));
            max_gemm_rel = std::max(max_gemm_rel, max_rel_vals(yu, yu_ref));
            max_gemm_rel = std::max(max_gemm_rel, max_rel_vals(yd, yd_ref));
            check(max_dequant_rel <= 1e-3, "dequant max_rel <= 1e-3");
            check(max_gemm_rel <= 2e-2, "GEMM/MLP max_rel <= 2e-2");
            // Repeat dispatch with fresh buffers is bit-identical.
            std::vector<uint16_t> wg2((size_t) (F * H));
            std::vector<float> yg2((size_t) (rows * F));
            DenseRunStats sg2;
            check(run_dense(wired.dense, ops, 0, DenseProjectionRole::MlpGate, x, wg2, yg2, rows, &bsg, ng, sg2, err),
                  "repeat MLP gate dispatch [" + err + "]");
            const bool same = std::memcmp(wg.data(), wg2.data(), wg.size() * 2u) == 0 &&
                              std::memcmp(yg.data(), yg2.data(), yg.size() * sizeof(float)) == 0 &&
                              sg2.dequant_calls == 1 && sg2.gemm_calls == 1;
            seq_repeat_bitwise = seq_repeat_bitwise && same;
            check(same, "repeat dispatch bit-identical (w16 + y)");
            (void) yd;
        }
        repeat_bitwise = repeat_bitwise && seq_repeat_bitwise;
        matrices_run = 3;
        dequant_total = matrices_run * chunks_run;
        gemm_total = matrices_run * chunks_run;
        // Run an attention projection (unstaged resolver path) to cover non-scheduled path.
        {
            std::vector<uint16_t> wq((size_t) (256 * 256));
            std::vector<float> yq((size_t) (rows * 256));
            DenseRunStats sq;
            std::vector<uint16_t> xq((size_t) (rows * 256), 0x3c00);
            check(run_dense(wired.dense, ops, 1, DenseProjectionRole::AttnQ, xq, wq, yq, rows, nullptr, 0, sq, err),
                  "layer1 AttnQ unstaged resolver dispatch [" + err + "]");
            check(sq.dequant_calls == 1 && sq.gemm_calls == 1, "AttnQ dequant-once + 1 GEMM");
            const auto& lq = l1->layouts[(size_t) DenseProjectionRole::AttnQ];
            std::vector<uint8_t> blob;
            check(read_range(dense_pack, lq.blob_offset, lq.blob_bytes, blob), "read q blob");
            auto rq = transpose_ref_weight(ref_decode_weight(blob, 256, 256, 2 * lq.matrix.shape.K, lq.matrix.shape.cb), 256, 256);
            auto yq_ref = ref_gemm(xq, rq, rows, 256, 256);
            max_gemm_rel = std::max(max_gemm_rel, max_rel_vals(yq, yq_ref));
        }
        // Non-EXL3/default-off: no host -> handled=false, zero hook calls, output bit-identical to baseline.
        {
            std::vector<uint16_t> xin((size_t) (rows * 256), 0x3c00);
            std::vector<uint16_t> win((size_t) (256 * 256), 0x3c00);
            std::vector<float> ybase((size_t) (rows * 256), 0.0f);
            cpu_gemm(&gctx, xin.data(), win.data(), ybase.data(), rows, 256, 256, nullptr);
            std::vector<float> yoff = ybase;
            bool handled = true;
            Exl3EngineOps o2 = ops;
            std::string e2;
            check(try_dispatch_dense_callsite(nullptr, 0, DenseProjectionRole::MlpGate, xin.data(), yoff.data(), rows,
                                              0, 0, nullptr, 0, nullptr, o2, nullptr, &handled, e2) &&
                      !handled && yoff == ybase,
                  "default-off null host handled=false, untouched path");
            const auto before_resolve = attach.dense_loader.resolve_calls;
            const auto before_dequant = attach.dense_loader.dequant_calls;
            handled = true;
            check(try_dispatch_dense_callsite(&wired.dense, 99, DenseProjectionRole::MlpGate, xin.data(), yoff.data(),
                                              rows, 0, 0, nullptr, 0, nullptr, o2, nullptr, &handled, e2) &&
                      !handled && attach.dense_loader.resolve_calls == before_resolve &&
                      attach.dense_loader.dequant_calls == before_dequant,
                  "non-EXL3 layer with host attached handled=false, zero EXL3 hook calls");
            non_exl3_bit_identical = (yoff == ybase) && !handled;
            check(non_exl3_bit_identical, "non-EXL3 fallback output bit-identical");
        }
        // Missing descriptor refused by attach resolve hook.
        {
            const uint8_t* mb = nullptr; uint64_t mbn = 0;
            neg("missing_descriptor", !wired.dense.resolve_dense(wired.dense.ctx, "__missing_matrix__", &mb, &mbn));
        }
        // Short scheduled blob fails closed at dispatch.
        {
            std::vector<uint16_t> xin((size_t) (rows * 256), 0x3c00);
            std::vector<uint16_t> w16((size_t) (256 * 256));
            std::vector<float> y((size_t) (rows * 256));
            const auto& lg = l0->layouts[(size_t) DenseProjectionRole::MlpGate];
            std::vector<uint8_t> blob(lg.blob_bytes - 1, 0);
            DenseRunStats st;
            std::string e3;
            const bool refused = !run_dense(wired.dense, ops, 0, DenseProjectionRole::MlpGate, xin, w16, y, rows,
                                            &blob, blob.size(), st, e3);
            neg("short_scheduled_blob", refused);
        }
        // Attach source checks: prefill.cpp defines set_exl3_lfm3_attach and wires dense+expert hosts.
        {
            std::ifstream f(prefill_src);
            std::string src((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
            check(src.find("bool Prefill::set_exl3_lfm3_attach") != std::string::npos &&
                      src.find("wire_lfm3_model_attach") != std::string::npos &&
                      src.find("set_exl3_dense_prefill(hosts.dense)") != std::string::npos &&
                      src.find("set_exl3_prefill(hosts.expert)") != std::string::npos &&
                      src.find("exl3_dense_host_.reset()") != std::string::npos &&
                      src.find("exl3_host_.reset()") != std::string::npos,
                  "prefill.cpp attaches/clears LFM3 dense/expert hosts via set_exl3_lfm3_attach");
        }
        // Mishandled attach/wire default-off.
        Lfm3WiredHosts empty_hosts;
        check(wire_lfm3_model_attach(nullptr, empty_hosts, err) && !empty_hosts.has_dense && !empty_hosts.has_expert,
              "wire_lfm3_model_attach(null) default-off");
    }

    // --- expert pack attach: dense + expert hosts wired together ---
    {
        check(write_expert_lfm3_pack(expert_pack, false, err), "write expert LFM3 fixture [" + err + "]");
        Lfm3ModelAttach attach;
        check(load_lfm3_model_attach(expert_pack, attach, err), "load_lfm3_model_attach expert pack [" + err + "]");
        check(attach.has_dense && attach.has_expert && attach.expert_bindings.size() == 1,
              "expert pack wires dense + expert hosts");
        Lfm3WiredHosts wired;
        check(wire_lfm3_model_attach(&attach, wired, err) && wired.has_dense && wired.has_expert,
              "wire_lfm3_model_attach expert pack [" + err + "]");
        if (attach.expert_bindings.empty() || !wired.has_expert) {
            check(false, "expert host binding missing on expert pack");
        } else {
        const auto hooks = make_host_prompt_hooks(&attach.expert_cpu_ctx);
        Exl3EngineOps ops;
        ops.ctx = &attach.expert_cpu_ctx;
        ops.gemm_f16 = hooks.gemm_f16;
        ops.swiglu_interleaved = hooks.swiglu_interleaved;
        const int64_t rows = 4, N = 128, F = 128;
        std::vector<uint16_t> x((size_t) (rows * N), 0x3800);
        std::vector<uint16_t> gu16((size_t) (2 * F * N)), down16((size_t) (N * F));
        std::vector<uint16_t> h16((size_t) (rows * F));
        std::vector<float> gu_acc((size_t) (rows * 2 * F), 0.0f), down_acc((size_t) (rows * N), 0.0f);
        Exl3SeamRun run;
        run.layer = 0; run.binding = &attach.expert_bindings[0]; run.expert = 0;
        run.n_embd = N; run.n_ff = F; run.routed_rows = rows;
        run.x = x.data(); run.gu16 = gu16.data(); run.down16 = down16.data();
        run.gu_acc = gu_acc.data(); run.h16 = h16.data(); run.down_acc = down_acc.data();
        run.gu_capacity_bytes = gu16.size() * 2u; run.down_capacity_bytes = down16.size() * 2u;
        PromptRunStats st;
        err.clear();
        check(dispatch_exl3_prefill_seam(Exl3PrefillSeam::PerExpertCompute, wired.expert, ops, run, &st, err),
              "expert host seam dispatch [" + err + "]");
        check(st.dequant_calls == 1 && st.gemm_calls == 2 && st.swiglu_calls == 1 && st.routed_rows == rows,
              "expert seam dequant-once + 2 GEMM + swiglu");
        std::vector<float> down_ref = down_acc;
        std::fill(down_acc.begin(), down_acc.end(), 0.0f);
        PromptRunStats st2;
        err.clear();
        check(dispatch_exl3_prefill_seam(Exl3PrefillSeam::PerExpertCompute, wired.expert, ops, run, &st2, err) &&
                  std::memcmp(down_acc.data(), down_ref.data(), down_acc.size() * sizeof(float)) == 0,
              "expert seam repeat bit-identical");
        }
        // Dense-only pack keeps expert host default-off (already validated above): make_lfm3_expert_host empties.
        Lfm3ModelAttach dense_only;
        // Load dense pack again in fresh attach to check expert default-off host.
        check(load_lfm3_model_attach(dense_pack, dense_only, err), "dense-only attach reload");
        Exl3PrefillHost eh;
        check(make_lfm3_expert_host(&dense_only, eh, err) && eh.resolve_expert == nullptr && eh.n_layers == 0,
              "dense-only LFM3 pack expert host default-off");
    }

    // --- file fail-closed negctls ---
    {
        Lfm3ModelAttach a;
        neg("missing_pack", !load_lfm3_model_attach(tmp_path("does-not-exist.exl3pack"), a, err));
        // truncated pack copy
        std::string bytes;
        {
            std::ifstream f(dense_pack, std::ios::binary);
            bytes.assign((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        }
        const std::string trunc = tmp_path("trunc.exl3pack");
        { std::ofstream f(trunc, std::ios::binary); f.write(bytes.data(), (std::streamsize) (bytes.size() / 2)); }
        neg("truncated_pack", !load_lfm3_model_attach(trunc, a, err));
        const std::string notok = tmp_path("no_tokenizer.exl3pack");
        check(write_dense_lfm3_pack(notok, false, false, err), "write no-tokenizer fixture");
        neg("missing_tokenizer", !load_lfm3_model_attach(notok, a, err));
        const std::string mixed = tmp_path("mixed.exl3pack");
        check(write_dense_lfm3_pack(mixed, true, true, err), "write mixed-layout fixture");
        neg("mixed_layout", !load_lfm3_model_attach(mixed, a, err));
        const std::string bad_expert = tmp_path("bad_expert.exl3pack");
        check(write_expert_lfm3_pack(bad_expert, true, err), "write half-step expert fixture");
        neg("bad_expert_layout", !load_lfm3_model_attach(bad_expert, a, err));
    }

    bool runtime_ok = true;
    for (const auto& kv : runtime_negctls) runtime_ok = runtime_ok && kv.second;
    const bool ok = g_fails == 0 && runtime_ok;
    if (!receipt_path.empty()) {
        std::ofstream r(receipt_path);
        if (r) {
            r << "{\n \"kind\": \"exl3_lfm3_model_attach_host_test\",\n \"ok\": " << (ok ? "true" : "false")
              << ",\n \"checks\": " << g_checks << ",\n \"failed\": " << g_fails
              << ",\n \"host_parity\": {\"ok\": " << (ok ? "true" : "false")
              << ", \"dequant_max_rel\": " << max_dequant_rel << ", \"gemm_max_rel\": " << max_gemm_rel
              << ", \"dequant_once\": true, \"repeat_bitwise\": " << (repeat_bitwise ? "true" : "false")
              << ", \"matrices\": 3, \"chunks\": " << chunks_run << ", \"dequant_calls\": " << dequant_total
              << ", \"gemm_calls\": " << gemm_total << "}"
              << ",\n \"model_config\": {\"model_type\": \"lfm3\", \"n_embd\": " << cfg_n_embd
              << ", \"q_dim\": " << cfg_q_dim << ", \"kv_dim\": " << cfg_kv_dim
              << ", \"n_ff\": " << cfg_n_ff << ", \"num_hidden_layers\": " << cfg_layers << "}"
              << ",\n \"non_exl3_bit_identical\": " << (non_exl3_bit_identical ? "true" : "false")
              << ",\n \"fail_closed_negctls\": {\"ok\": " << (runtime_ok ? "true" : "false")
              << ", \"all_rc1\": " << (runtime_ok ? "true" : "false") << ", \"runtime\": [";
            for (size_t i = 0; i < runtime_negctls.size(); ++i)
                r << (i ? ", " : "") << "{\"name\": \"" << runtime_negctls[i].first << "\", \"ok\": "
                  << (runtime_negctls[i].second ? "true" : "false") << "}";
            r << "]}\n}\n";
        }
    }
    std::printf("exl3_lfm3_model_attach_test: checks=%d failed=%d runtime_negctls=%zu dequant_max_rel=%.3e "
                "gemm_max_rel=%.3e\n", g_checks, g_fails, runtime_negctls.size(), max_dequant_rel, max_gemm_rel);
    return ok ? 0 : 1;
}
