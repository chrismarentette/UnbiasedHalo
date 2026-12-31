// tests/prefill/exl3_qfn_model_attach_test.cpp - host tests + fail-closed negctls for the canonical QFN/qwen4exp
// pack loader-host/model attach seam (card a2b5a8, exl3-qfn-expert-mixed-attach).  Host-only: NO GPU/weights/
// downloads; deterministic synthetic canonical QFN-shaped packs (dense shared-expert projections + attention +
// canonical expert_layouts v8 mixed-rate routed experts).
//
// Planted macros (compile with -D... -> binary MUST exit rc=1):
//   STRATA_NEGCTL_EXL3_QFN_ATTACH_{ALLOW_NON_QFN,SKIP_LAYER_TYPES,SKIP_SCHEDULED,SKIP_EXPERT_HOST,
//                                  ALLOW_MIXED_PEER,SKIP_EXPERT_LAYOUT_REQUIRE,IGNORE_SCHEDULED_CAP}
#include "strata/exl3_loader.hpp"
#include "strata/exl3_pack.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/prefill/exl3_dense_callsite.hpp"
#include "strata/prefill/exl3_qfn_model_attach.hpp"
#include "exl3_w3_fixture.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <unistd.h>
#include <utility>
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

std::vector<std::string> g_tmp_paths;
std::string tmp_path(const std::string& name) {
    const auto p = std::filesystem::temp_directory_path() /
                   ("exl3-qfn-attach-test-" + std::to_string((long long) getpid()) + "-" + name);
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

struct PackOpts {
    bool nested_text_config = false;
    bool with_tokenizer = true;
    bool uniform_experts = false;
    bool with_experts = true;
    bool partial_experts = false;      // only layer 0 expert layout
    bool bad_expert_halfstep = false;  // layer 0 expert 0 down k2=3 (refused by expert seam)
    bool mixed_raw_dense = false;      // raw dense alias alongside an EXL3 dense role on layer 0
    std::string config_override;       // non-empty: use this exact config JSON instead of the valid config
};

std::string qfn_config_json(bool nested) {
    const std::string fields =
        "\"hidden_size\":256,\"num_hidden_layers\":2,\"num_attention_heads\":4,"
        "\"num_key_value_heads\":2,\"head_dim\":64,\"vocab_size\":128,"
        "\"rms_norm_eps\":1e-05,\"moe_intermediate_size\":128,\"num_experts\":2,"
        "\"layer_types\":[\"linear_attention\",\"full_attention\"],\"tie_word_embeddings\":false,"
        "\"hc_count\":2,\"hc_lowrank\":64,\"indexer_n_heads\":2,\"indexer_head_dim\":32,"
        "\"linear_key_head_dim\":32,\"linear_value_head_dim\":32,\"linear_num_key_heads\":2,"
        "\"linear_num_value_heads\":4,\"linear_conv_kernel_dim\":4,\"ple_conv_kernel_size\":4,"
        "\"embedding_length_per_layer_input\":160,\"ngram_size\":3,\"heads_per_ngram\":2";
    if (nested) {
        return "{\"architectures\":[\"Qwen4ExpForCausalLM\"],\"model_type\":\"qwen4exp\","
               "\"quantization_config\":{\"quant_method\":\"exl3\",\"version\":\"1.7.6\",\"bits\":4,"
               "\"codebook\":\"mul1\"},\"text_config\":{" + fields + "}}";
    }
    return "{\"architectures\":[\"Qwen4ExpForCausalLM\"],\"model_type\":\"qwen4exp\","
           "\"quantization_config\":{\"quant_method\":\"exl3\",\"version\":\"1.7.6\",\"bits\":4,"
           "\"codebook\":\"mul1\"}," + fields + "}";
}

void add_tok(strata::exl3pack::PackWriter& w, const char* name = "tokenizer.json") {
    strata::exl3pack::AuxFileInput tok;
    tok.name = name;
    const std::string tok_json = "{\"version\":\"1.0\",\"model\":{\"type\":\"BPE\"},\"added_tokens\":[]}";
    tok.bytes.assign(tok_json.begin(), tok_json.end());
    w.add_aux_file(tok);
}

// Deterministic synthetic canonical QFN-shaped pack: H=256 L=2 nh=4 nkv=2 hd=64 V=128 FF=128 NE=2.
//   dense EXL3: layer 0 shared-expert gate/up/down; layer 1 attention q/k/v/o + shared-expert gate/up/down
//   expert v8:  layers 0/1, 2 experts; mixed pack has layer0 e1 (gu K4, down K3) vs e0 (gu K2, down K2)
bool write_qfn_pack(const std::string& path, const PackOpts& o, std::string& err) {
    using namespace strata::exl3pack;
    try {
        const std::filesystem::path p(path);
        if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path());
    } catch (const std::exception& e) { err = e.what(); return false; }
    const std::string cfg = o.config_override.empty() ? qfn_config_json(o.nested_text_config) : o.config_override;
    PackWriter w;
    w.set_model_config_json(cfg);
    w.set_source_json("{\"tool\":\"exl3_qfn_model_attach_test\",\"synthetic\":true}");
    exl3_w3_fixture::Rng rng(0xa2b5a8c0ffee1234ull + (o.uniform_experts ? 7u : 0u));
    const std::string p0 = "model.layers.0.";
    w.add_matrix(make_matrix(rng, p0 + "mlp.shared_expert.gate_proj", 256, 128, 8, 2));
    w.add_matrix(make_matrix(rng, p0 + "mlp.shared_expert.up_proj", 256, 128, 8, 2));
    w.add_matrix(make_matrix(rng, p0 + "mlp.shared_expert.down_proj", 128, 256, 8, 2));
    const std::string p1 = "model.layers.1.";
    w.add_matrix(make_matrix(rng, p1 + "self_attn.q_proj", 256, 256, 8, 2));
    w.add_matrix(make_matrix(rng, p1 + "self_attn.k_proj", 256, 128, 8, 2));
    w.add_matrix(make_matrix(rng, p1 + "self_attn.v_proj", 256, 128, 8, 2));
    w.add_matrix(make_matrix(rng, p1 + "self_attn.o_proj", 256, 256, 8, 2));
    w.add_matrix(make_matrix(rng, p1 + "mlp.shared_expert.gate_proj", 256, 128, 8, 2));
    w.add_matrix(make_matrix(rng, p1 + "mlp.shared_expert.up_proj", 256, 128, 8, 2));
    w.add_matrix(make_matrix(rng, p1 + "mlp.shared_expert.down_proj", 128, 256, 8, 2));
    if (o.mixed_raw_dense) {
        DenseInput d;
        d.name = p0 + "mlp.shared_expert.gate_proj.weight";
        d.dtype = "F16";
        d.rows = 64;
        d.cols = 64;
        d.shape = {64, 64};
        d.bytes.assign(64 * 64 * 2, 0x5a);
        w.add_dense(d);
    }
    if (o.with_experts) {
        const int layer_end = o.partial_experts ? 1 : 2;
        for (int l = 0; l < layer_end; ++l) {
            ExpertLayerInput lay;
            lay.layer = l;
            lay.name = "layers." + std::to_string(l) + ".experts";
            lay.n_embd = 256;
            lay.n_ff = 128;
            for (int e = 0; e < 2; ++e) {
                ExpertInput ex;
                // Mixed pack: layer 0 e1 has gu K4/down K3 (all-even non-half-step) vs e0 gu K2/down K2.
                const bool mixed_e = (!o.uniform_experts) && (l == 0) && (e == 1);
                const int gu_k2 = mixed_e ? 8 : 4;
                const int d_k2 = mixed_e ? 6 : 4;
                ex.gate = exl3_w3_fixture::make_expert_matrix(rng, 256, 128, gu_k2, 2);
                ex.up = exl3_w3_fixture::make_expert_matrix(rng, 256, 128, gu_k2, 2);
                const int down_k2 = (o.bad_expert_halfstep && l == 0 && e == 0) ? 3 : d_k2;
                ex.down = exl3_w3_fixture::make_expert_matrix(rng, 128, 256, down_k2, 2);
                lay.experts.push_back(std::move(ex));
            }
            w.add_expert_layer(lay);
        }
    }
    {
        DenseInput d;
        d.name = "model.embed_tokens.weight";
        d.dtype = "BF16";
        d.rows = 128;
        d.cols = 256;
        d.shape = {128, 256};
        d.bytes.assign(128 * 256 * 2, 0x11);
        w.add_dense(d);
    }
    if (o.with_tokenizer) add_tok(w);
    return w.write(path, err);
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

std::vector<uint16_t> fixed_x(int64_t rows, int64_t k) {
    std::vector<uint16_t> x((size_t) (rows * k));
    for (int64_t i = 0; i < rows * k; ++i)
        x[(size_t) i] = strata::kernels::f16_from_f32(0.2f * std::sin((float) i * 0.31f + 0.7f));
    return x;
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

int main(int argc, char** argv) {
    std::string receipt_path, prefill_src;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--receipt" && i + 1 < argc) receipt_path = argv[++i];
        else if (a == "--prefill" && i + 1 < argc) prefill_src = argv[++i];
    }
    const auto t0 = std::chrono::steady_clock::now();
    std::string err;
    std::vector<std::pair<std::string, bool>> runtime_negctls;
    auto neg = [&](const std::string& name, bool refused) {
        runtime_negctls.emplace_back(name, refused);
        check(refused, "negctl " + name + " refused fail-closed [" + err + "]");
        err.clear();
    };

    const std::string pack_path = tmp_path("qfn_main.exl3pack");
    const std::string nested_path = tmp_path("qfn_nested.exl3pack");
    bool write_ok[2] = {false, false};
    std::string werr[2];
    // Parallel setup (2 threads): build the two deterministic QFN fixtures concurrently.
    {
        std::thread t1([&] {
            PackOpts o;
            write_ok[0] = write_qfn_pack(pack_path, o, werr[0]);
        });
        std::thread t2([&] {
            PackOpts o;
            o.nested_text_config = true;
            write_ok[1] = write_qfn_pack(nested_path, o, werr[1]);
        });
        t1.join();
        t2.join();
    }
    const int setup_threads = 2;
    double setup_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (!(setup_s > 0.0)) setup_s = 1e-9;
    check(write_ok[0] && write_ok[1], "write QFN flat+nested fixtures [" + werr[0] + werr[1] + "]");

    // ---- main attach load (flat canonical QFN pack with canonical expert_layouts) --------------------------
    QfnModelAttach attach;
    QfnAttachOptions opts;
    opts.stage_scheduled_blobs = true;
    opts.max_scheduled_matrices = 4;
    opts.max_scheduled_bytes = 16ull << 20;
    const bool main_loaded = load_qfn_model_attach(pack_path, attach, err, opts);
    check(main_loaded, "load_qfn_model_attach main QFN pack [" + err + "]");
    if (!main_loaded) {
        std::printf("exl3_qfn_model_attach_test: main attach failed: %s\n", err.c_str());
        cleanup_tmp_paths();
        return 1;
    }
    check(attach.config.model_type == "qwen4exp" && attach.config.nested_text_config == false,
          "config parse: qwen4exp flat");
    check(attach.config.hidden_size == 256 && attach.config.num_hidden_layers == 2 &&
              attach.config.num_attention_heads == 4 && attach.config.num_key_value_heads == 2 &&
              attach.config.head_dim == 64 && attach.config.vocab_size == 128 &&
              attach.config.num_experts == 2 && attach.config.intermediate_size == 128,
          "config parse: QFN geometry surface");
    check(attach.has_dense && attach.has_expert && attach.dense_binding_layers == 2 &&
              attach.expert_layer_count == 2 && attach.expert_bindings.size() == 2,
          "attach binds dense layers 0,1 and canonical expert_layouts layers 0,1");
    check(attach.mixed_family_layers == 2 && attach.non_uniform_expert_layers >= 1 &&
              !attach.expert_uniform_layout && !attach.expert_profile_limitation.empty(),
          "mixed-family placement counted; mixed-rate v8 non-uniform + profile caveat");
    check(attach.scheduled_matrices > 0 && attach.scheduled_matrices <= opts.max_scheduled_matrices &&
              attach.scheduled_bytes > 0 && attach.scheduled_bytes <= opts.max_scheduled_bytes,
          "bounded scheduled dense subset staged");
    check(attach.expert_bindings.size() == 2 && !attach.expert_bindings[0].v8_summary.uniform_stride &&
              attach.expert_bindings[0].v8_summary.has_variable_rate &&
              attach.expert_bindings[1].v8_summary.uniform_stride,
          "expert v8 summary: layer0 mixed-rate non-uniform, layer1 uniform");
    check(attach.expert_bindings.size() == 2 && attach.expert_bindings[0].v8_table.experts.size() == 2 &&
              attach.expert_bindings[0].experts.size() == 2,
          "canonical expert layouts resolved per expert (not uniform base+stride)");

    QfnWiredHosts wired;
    check(wire_qfn_model_attach(&attach, wired, err) && wired.has_dense && wired.has_expert,
          "wire_qfn_model_attach main pack [" + err + "]");
    QfnWiredHosts empty_hosts;
    check(wire_qfn_model_attach(nullptr, empty_hosts, err) && !empty_hosts.has_dense &&
              !empty_hosts.has_expert,
          "wire_qfn_model_attach(null) default-off");

    // ---- nested text_config fixture parses equivalently ---------------------------------------------------
    {
        QfnModelAttach nested;
        check(load_qfn_model_attach(nested_path, nested, err, opts),
              "load_qfn_model_attach nested text_config pack [" + err + "]");
        check(nested.config.nested_text_config && nested.config.model_type == "qwen4exp" &&
                  nested.has_dense && nested.has_expert && nested.mixed_family_layers == 2,
              "nested text_config parsed: qwen4exp + dense/expert wired");
    }

    // ---- dense host parity (independent reference): dequant<=1e-3, GEMM<=2e-2, dequant-once, repeat bitwise -
    double dense_deq_max = 0.0, dense_gemm_max = 0.0;
    int64_t dense_dq = 0, dense_gm = 0;
    bool dense_repeat = true;
    const int64_t dense_chunks = 2;
    {
        CpuGemmCtx gctx;
        Exl3EngineOps ops;
        ops.ctx = &gctx;
        ops.gemm_f16 = &cpu_gemm;
        const int64_t rows = 3, H = 256;
        std::vector<uint16_t> x = fixed_x(rows, H);
        const DenseProjectionRole roles[3] = {DenseProjectionRole::MlpGate, DenseProjectionRole::MlpUp,
                                              DenseProjectionRole::MlpDown};
        for (DenseProjectionRole role : roles) {
            const DenseLayerBinding* b = nullptr;
            bool is_ex = false;
            check(resolve_dense_prefill_layer(wired.dense, 0, &b, &is_ex, err) && is_ex && b,
                  "dense layer 0 binding resolves");
            if (!b) continue;
            const size_t ridx = (size_t) role;
            if (!b->present[ridx]) { check(false, "dense layer 0 role present"); continue; }
            const DenseDequantLayout& lay = b->layouts[ridx];
            std::vector<uint8_t> blob;
            check(read_range(pack_path, lay.blob_offset, lay.blob_bytes, blob), "read dense blob " + lay.name);
            const int64_t k = lay.matrix.shape.k, n = lay.matrix.shape.n;
            const int k2 = 2 * lay.matrix.shape.K;
            auto ref_eng = transpose_ref_weight(ref_decode_weight(blob, (int) k, (int) n, k2,
                                                                  lay.matrix.shape.cb), k, n);
            const auto y_ref = ref_gemm(x, ref_eng, rows, n, k);
            for (int64_t ch = 0; ch < dense_chunks; ++ch) {
                std::vector<uint16_t> w16((size_t) (n * k), 0);
                std::vector<float> y((size_t) (rows * n), 0.0f);
                DenseRunStats st;
                const bool ok = run_dense(wired.dense, ops, 0, role, x, w16, y, rows, nullptr, 0, st, err);
                check(ok && st.dequant_calls == 1 && st.gemm_calls == 1, "dense dispatch " + lay.name + " [" + err + "]");
                dense_dq += st.dequant_calls;
                dense_gm += st.gemm_calls;
                // dequant parity of w16[n][k] vs reference transpose
                std::vector<float> wf(w16.size());
                for (size_t i = 0; i < w16.size(); ++i) wf[i] = strata::kernels::f32_from_f16(w16[i]);
                dense_deq_max = std::max(dense_deq_max, max_rel_vals(wf, ref_eng));
                dense_gemm_max = std::max(dense_gemm_max, max_rel_vals(y, y_ref));
                std::vector<uint16_t> w16b((size_t) (n * k), 0);
                std::vector<float> yb((size_t) (rows * n), 0.0f);
                DenseRunStats st2;
                const bool rep = run_dense(wired.dense, ops, 0, role, x, w16b, yb, rows, nullptr, 0, st2, err);
                dense_repeat = dense_repeat && rep && st2.dequant_calls == 1 && st2.gemm_calls == 1 &&
                               std::memcmp(w16.data(), w16b.data(), w16.size() * 2u) == 0 &&
                               std::memcmp(y.data(), yb.data(), y.size() * sizeof(float)) == 0;
            }
        }
        check(dense_deq_max <= 1e-3, "dense host dequant max_rel <= 1e-3");
        check(dense_gemm_max <= 2e-2, "dense host GEMM max_rel <= 2e-2");
        check(dense_repeat, "dense host repeat dispatch bit-identical");
        check(dense_dq == 3 * dense_chunks && dense_gm == 3 * dense_chunks,
              "dense dequant-once + 1 GEMM per matrix/chunk");
    }

    // ---- expert host parity (layer0 mixed-rate expert1 + layer1 uniform expert1): dequant<=1e-3, GEMM<=2e-2 -
    double expert_deq_max = 0.0, expert_gemm_max = 0.0;
    int64_t expert_dq = 0, expert_gm = 0;
    bool expert_repeat = true;
    int64_t expert_rows_run = 0;
    {
        const Exl3PromptHooks cpu_hooks = make_host_prompt_hooks(&attach.expert_cpu_ctx);
        Exl3EngineOps ops;
        ops.ctx = &attach.expert_cpu_ctx;
        ops.gemm_f16 = cpu_hooks.gemm_f16;
        ops.swiglu_interleaved = cpu_hooks.swiglu_interleaved;
        check(ops.gemm_f16 != nullptr && ops.swiglu_interleaved != nullptr, "host expert gemm/swiglu hooks present");
        const int64_t rows = 4, N = 256, F = 128;
        std::vector<uint16_t> x = fixed_x(rows, N);
        const int64_t targets[2][2] = {{0, 1}, {1, 1}};
        for (const auto& tgt : targets) {
            const int64_t layer = tgt[0], expert = tgt[1];
            const Exl3PrefillLayerBinding* binding = nullptr;
            for (const auto& b : attach.expert_bindings) if (b.layer == layer) binding = &b;
            check(binding != nullptr, "expert binding found layer " + std::to_string(layer));
            if (!binding) continue;
            std::vector<uint16_t> gu16((size_t) (2 * F * N), 0), down16((size_t) (N * F), 0);
            std::vector<uint16_t> gu16b((size_t) (2 * F * N), 0), down16b((size_t) (N * F), 0);
            std::vector<uint16_t> h16((size_t) (rows * F), 0);
            std::vector<float> gu_acc((size_t) (rows * 2 * F), 0.0f), down_acc((size_t) (rows * N), 0.0f);
            std::vector<float> gu_accb((size_t) (rows * 2 * F), 0.0f), down_accb((size_t) (rows * N), 0.0f);
            auto make_run = [&](std::vector<uint16_t>& g16, std::vector<uint16_t>& d16,
                                std::vector<float>& ga, std::vector<uint16_t>& hh, std::vector<float>& da) {
                Exl3SeamRun r;
                r.layer = layer; r.binding = binding; r.expert = expert;
                r.n_embd = N; r.n_ff = F; r.routed_rows = rows;
                r.x = x.data(); r.gu16 = g16.data(); r.down16 = d16.data();
                r.gu_acc = ga.data(); r.h16 = hh.data(); r.down_acc = da.data();
                r.gu_capacity_bytes = g16.size() * 2u; r.down_capacity_bytes = d16.size() * 2u;
                return r;
            };
            Exl3SeamRun run = make_run(gu16, down16, gu_acc, h16, down_acc);
            PromptRunStats st;
            check(dispatch_exl3_prefill_seam(Exl3PrefillSeam::PerExpertCompute, wired.expert, ops, run, &st, err),
                  "expert seam dispatch layer " + std::to_string(layer) + " expert " + std::to_string(expert) +
                      " [" + err + "]");
            check(st.dequant_calls == 1 && st.gemm_calls == 2 && st.swiglu_calls == 1 &&
                      st.blob_bytes == (int64_t) binding->experts[(size_t) expert].blob_bytes,
                  "expert seam dequant-once + 2 GEMM + swiglu + authoritative record bytes");
            expert_dq += st.dequant_calls;
            expert_gm += st.gemm_calls;
            ++expert_rows_run;
            // Independent reference: decode gate/up/down blobs and compare engine weights + full chain output.
            const auto& rec = binding->v8_table.experts[(size_t) expert];
            std::vector<uint8_t> blob;
            check(read_range(pack_path, rec.offset, rec.blob_bytes, blob), "read expert blob");
            const ExpertDequantLayout& elay = binding->experts[(size_t) expert];
            auto decode_sub = [&](const MatrixLayout& ml) {
                std::vector<uint8_t> sub(blob.begin() + (ptrdiff_t) ml.suh_off,
                                         blob.begin() + (ptrdiff_t) (ml.suh_off + ml.bytes));
                auto wkn = ref_decode_weight(sub, (int) ml.shape.k, (int) ml.shape.n, 2 * ml.shape.K,
                                             ml.shape.cb);
                return transpose_ref_weight(wkn, ml.shape.k, ml.shape.n);
            };
            auto gate_eng = decode_sub(elay.gate);
            auto up_eng = decode_sub(elay.up);
            auto down_eng = decode_sub(elay.down);
            std::vector<float> gu_ref((size_t) (2 * F * N));
            for (size_t i = 0; i < (size_t) (F * N); ++i) {
                gu_ref[(size_t) ((i / (size_t) N) * 2) * (size_t) N + (i % (size_t) N)] = gate_eng[i];
                gu_ref[(size_t) ((i / (size_t) N) * 2 + 1) * (size_t) N + (i % (size_t) N)] = up_eng[i];
            }
            for (size_t i = 0; i < gu16.size(); ++i) {
                gu_ref[i] = strata::kernels::f32_from_f16(strata::kernels::f16_from_f32(gu_ref[i]));
            }
            // Compare host dequantized gu16/down16 weights against reference (gu16 is [2F][N], down16 [N][F]).
            std::vector<float> gu_got(gu16.size()), down_got(down16.size());
            for (size_t i = 0; i < gu16.size(); ++i) gu_got[i] = strata::kernels::f32_from_f16(gu16[i]);
            for (size_t i = 0; i < down16.size(); ++i) down_got[i] = strata::kernels::f32_from_f16(down16[i]);
            expert_deq_max = std::max(expert_deq_max, max_rel_vals(gu_got, gu_ref));
            expert_deq_max = std::max(expert_deq_max, max_rel_vals(down_got, down_eng));
            // Reference chain: gate/up GEMM -> swiglu -> down GEMM over FP16-rounded h.
            std::vector<float> gate_y = ref_gemm(x, gate_eng, rows, F, N);
            std::vector<float> up_y = ref_gemm(x, up_eng, rows, F, N);
            std::vector<uint16_t> h_ref((size_t) (rows * F));
            for (int64_t r = 0; r < rows; ++r)
                for (int64_t j = 0; j < F; ++j) {
                    const float g = gate_y[(size_t) (r * F + j)];
                    const float u = up_y[(size_t) (r * F + j)];
                    const float silu = g / (1.0f + std::exp(-g));
                    h_ref[(size_t) (r * F + j)] = strata::kernels::f16_from_f32(silu * u);
                }
            std::vector<float> down_ref = ref_gemm(h_ref, down_eng, rows, N, F);
            expert_gemm_max = std::max(expert_gemm_max, max_rel_vals(down_acc, down_ref));
            // Repeat dispatch bit-identical.
            Exl3SeamRun runb = make_run(gu16b, down16b, gu_accb, h16, down_accb);
            PromptRunStats stb;
            const bool rep = dispatch_exl3_prefill_seam(Exl3PrefillSeam::PerExpertCompute, wired.expert, ops, runb,
                                                        &stb, err);
            expert_repeat = expert_repeat && rep && stb.dequant_calls == 1 && stb.gemm_calls == 2 &&
                            std::memcmp(gu16.data(), gu16b.data(), gu16.size() * 2u) == 0 &&
                            std::memcmp(down16.data(), down16b.data(), down16.size() * 2u) == 0 &&
                            std::memcmp(down_acc.data(), down_accb.data(), down_acc.size() * sizeof(float)) == 0;
        }
        check(expert_deq_max <= 1e-3, "expert host dequant max_rel <= 1e-3");
        check(expert_gemm_max <= 2e-2, "expert host GEMM max_rel <= 2e-2");
        check(expert_repeat, "expert host repeat dispatch bit-identical");
    }

    // ---- mixed-family peer/profile guard + scheduled-bounds negctls --------------------------------------
    bool peer_refused = false, uniform_cache_refused = false, sized_allowed = false;
    bool uniform_peer_allowed = false, uniform_cache_allowed = false;
    bool cap_stop_ok = false, oversize_refused = false, short_blob_refused = false;
    {
        QfnAttachProfile p;
        p.peer_mode = true;
        err.clear();
        peer_refused = !validate_qfn_model_attach_profile(attach, p, err) &&
                       (err.find("peer") != std::string::npos);
        neg("mixed_peer_profile_peer", peer_refused);
        QfnAttachProfile u;
        u.uniform_cache_open = true;
        err.clear();
        uniform_cache_refused = !validate_qfn_model_attach_profile(attach, u, err) &&
                                (err.find("uniform cache open") != std::string::npos || err.find("uniform") != std::string::npos);
        neg("mixed_peer_profile_uniform_cache", uniform_cache_refused);
        QfnAttachProfile s;
        err.clear();
        sized_allowed = validate_qfn_model_attach_profile(attach, s, err);
        check(sized_allowed, "sized-cache profile allowed on mixed/non-uniform QFN pack [" + err + "]");
        QfnAttachProfile stg;
        stg.engine_staging_or_cache_active = true;
        err.clear();
        check(!validate_qfn_model_attach_profile(attach, stg, err),
              "engine staging/cache active refused on mixed v8 layer");
        // Placement policy summaries mirror the merged v8 policy.
        std::vector<V8LayerSummary> sums;
        for (const auto& b : attach.expert_bindings) sums.push_back(b.v8_summary);
        check(!peer_refusal_reason(sums).empty(), "peer_refusal_reason non-empty for mixed-rate QFN layers");
        check(!v8_uniform_cache_open_verdict(sums).allowed, "uniform cache open verdict refuses mixed v8");
        check(v8_sized_cache_open_verdict(sums).allowed, "sized cache open verdict allows mixed v8");
        // Uniform expert pack variant: peer + uniform cache allowed.
        const std::string uniform_pack = tmp_path("qfn_uniform.exl3pack");
        PackOpts uo;
        uo.uniform_experts = true;
        check(write_qfn_pack(uniform_pack, uo, err), "write uniform-expert QFN fixture [" + err + "]");
        QfnModelAttach ua;
        check(load_qfn_model_attach(uniform_pack, ua, err, opts), "load uniform-expert QFN pack [" + err + "]");
        check(ua.has_expert && ua.expert_uniform_layout && ua.non_uniform_expert_layers == 0,
              "uniform expert pack summary is uniform");
        QfnAttachProfile up;
        up.peer_mode = true;
        err.clear();
        uniform_peer_allowed = validate_qfn_model_attach_profile(ua, up, err);
        check(uniform_peer_allowed, "uniform expert pack peer mode allowed [" + err + "]");
        QfnAttachProfile uc;
        uc.uniform_cache_open = true;
        err.clear();
        uniform_cache_allowed = validate_qfn_model_attach_profile(ua, uc, err);
        check(uniform_cache_allowed, "uniform expert pack uniform cache open allowed [" + err + "]");
        // Scheduled bounds: cap stop deterministic and never exceeded.
        QfnModelAttach cap;
        check(load_qfn_model_attach(pack_path, cap, err, opts), "reload for scheduled cap negctl");
        cap.dense_loader.staged.clear();
        cap.scheduled_matrices = 0;
        cap.scheduled_bytes = 0;
        check(exl3_qfn_stage_dense_subset(&cap, 1, 16ull << 20, err), "stage with max_matrices=1 [" + err + "]");
        cap_stop_ok = (cap.scheduled_matrices == 1 && cap.dense_loader.staged.size() == 1);
        check(cap_stop_ok, "scheduled cap stop deterministic at max_matrices=1");
        QfnModelAttach over;
        check(load_qfn_model_attach(pack_path, over, err, opts), "reload for oversize negctl");
        over.dense_loader.staged.clear();
        over.scheduled_matrices = 0;
        over.scheduled_bytes = 0;
        check(exl3_qfn_stage_dense_subset(&over, 4, 8, err), "stage with tiny max_bytes cap [" + err + "]");
        oversize_refused = (over.scheduled_matrices == 0 && over.scheduled_bytes == 0);
        check(oversize_refused, "scheduled cap refuses/first oversize blob not copied");
        err.clear();
        neg("scheduled_bounds_cap", cap_stop_ok && oversize_refused);
        // Short scheduled blob refused at dispatch.
        {
            const DenseLayerBinding* b0 = nullptr;
            bool is_ex = false;
            check(resolve_dense_prefill_layer(wired.dense, 0, &b0, &is_ex, err) && is_ex && b0,
                  "layer 0 binding for short-blob negctl");
            std::vector<uint8_t> short_sched;
            if (b0 && b0->present[(size_t) DenseProjectionRole::MlpGate]) {
                const auto& lay = b0->layouts[(size_t) DenseProjectionRole::MlpGate];
                short_sched.assign((size_t) (lay.blob_bytes > 1 ? lay.blob_bytes - 1 : 0), 0x44);
            }
            CpuGemmCtx g;
            Exl3EngineOps ops;
            ops.ctx = &g;
            ops.gemm_f16 = &cpu_gemm;
            std::vector<uint16_t> x = fixed_x(2, 256);
            std::vector<uint16_t> w16((size_t) (128 * 256), 0);
            std::vector<float> y((size_t) (2 * 128), 0.0f);
            DenseRunStats st;
            std::string e2;
            short_blob_refused = !run_dense(wired.dense, ops, 0, DenseProjectionRole::MlpGate, x, w16, y, 2,
                                            &short_sched, short_sched.size(), st, e2);
            neg("short_scheduled_blob", short_blob_refused);
        }
    }

    // ---- default-off / non-EXL3 bit-identical fallback ----------------------------------------------------
    bool non_exl3_bit_identical = false;
    {
        const int64_t T = 2, K = 256, N = 128;
        std::vector<uint16_t> xin((size_t) (T * K), 0x3c00);
        std::vector<uint16_t> win((size_t) (N * K), 0x3c00);
        std::vector<float> ybase((size_t) (T * N), 0.0f);
        CpuGemmCtx gctx;
        cpu_gemm(&gctx, xin.data(), win.data(), ybase.data(), T, N, K, nullptr);
        std::vector<float> yoff = ybase;
        bool handled = true;
        CpuGemmCtx g2;
        Exl3EngineOps ops;
        ops.ctx = &g2;
        ops.gemm_f16 = &cpu_gemm;
        check(try_dispatch_dense_callsite(nullptr, 0, DenseProjectionRole::MlpGate, xin.data(), yoff.data(), T, 0,
                                          0, nullptr, 0, nullptr, ops, nullptr, &handled, err) &&
                  !handled && yoff == ybase && g2.calls == 0,
              "default-off null dense host handled=false, untouched path");
        const auto before_resolve = attach.dense_loader.resolve_calls;
        const auto before_dequant = attach.dense_loader.dequant_calls;
        handled = true;
        check(try_dispatch_dense_callsite(&wired.dense, 9, DenseProjectionRole::MlpGate, xin.data(), yoff.data(), T,
                                          0, 0, nullptr, 0, nullptr, ops, nullptr, &handled, err) &&
                  !handled && attach.dense_loader.resolve_calls == before_resolve &&
                  attach.dense_loader.dequant_calls == before_dequant,
              "non-EXL3 layer with host attached handled=false, zero EXL3 hook calls");
        bool is_ex = true;
        check(resolve_exl3_prefill_layer(wired.expert, 0, nullptr, &is_ex, err) && is_ex,
              "expert host layer 0 resolves is_exl3=true");
        is_ex = true;
        check(resolve_exl3_prefill_layer(wired.expert, 9, nullptr, &is_ex, err) && !is_ex,
              "absent expert layer 9 default-off (is_exl3=false)");
        non_exl3_bit_identical = (yoff == ybase) && !handled;
        check(non_exl3_bit_identical, "non-EXL3 fallback output bit-identical");
        // Dense-only attach (no expert layouts, require_canonical_expert_layouts=false) leaves expert default-off.
        const std::string dense_only_pack = tmp_path("qfn_dense_only.exl3pack");
        PackOpts do_o;
        do_o.with_experts = false;
        check(write_qfn_pack(dense_only_pack, do_o, err), "write dense-only QFN fixture [" + err + "]");
        QfnModelAttach dense_only;
        QfnAttachOptions dopt;
        dopt.require_canonical_expert_layouts = false;
        check(load_qfn_model_attach(dense_only_pack, dense_only, err, dopt),
              "dense-only QFN attach (require_canonical_expert_layouts=false) [" + err + "]");
        Exl3PrefillHost eh;
        check(make_qfn_expert_host(&dense_only, eh, err) && eh.resolve_expert == nullptr && eh.n_layers == 0,
              "dense-only QFN pack expert host default-off");
    }

    // ---- runtime fail-closed negctls (file/config/layout) --------------------------------------------------
    {
        QfnModelAttach a;
        neg("missing_pack", !load_qfn_model_attach(tmp_path("does-not-exist.exl3pack"), a, err));
        // truncated pack
        std::string bytes;
        {
            std::ifstream f(pack_path, std::ios::binary);
            bytes.assign((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        }
        const std::string trunc = tmp_path("trunc.exl3pack");
        { std::ofstream f(trunc, std::ios::binary); f.write(bytes.data(), (std::streamsize) (bytes.size() / 2)); }
        neg("truncated_pack", !load_qfn_model_attach(trunc, a, err));
        {
            QfnModelConfig badcfg;
            std::string cfg_err;
            const bool refused = !parse_qfn_model_config(
                "{\"model_type\":\"qwen4exp\",\"hidden_size\":256", badcfg, cfg_err);
            neg("malformed_config_json", refused);
        }
        {
            std::string nonqfn_cfg = qfn_config_json(false);
            const std::string from = "\"model_type\":\"qwen4exp\"";
            const std::string to = "\"model_type\":\"lfm3\"";
            const size_t pos = nonqfn_cfg.find(from);
            if (pos != std::string::npos) nonqfn_cfg.replace(pos, from.size(), to);
            QfnModelConfig badcfg;
            std::string cfg_err;
            neg("non_qwen4exp_config", !parse_qfn_model_config(nonqfn_cfg, badcfg, cfg_err));
        }
        const std::string missing_key = tmp_path("missing_key.exl3pack");
        {
            PackOpts o;
            o.config_override =
                "{\"model_type\":\"qwen4exp\",\"num_hidden_layers\":2,\"num_attention_heads\":4,"
                "\"vocab_size\":128,\"rms_norm_eps\":1e-05,\"moe_intermediate_size\":128,\"num_experts\":2,"
                "\"head_dim\":64,\"num_key_value_heads\":2,\"layer_types\":[\"linear_attention\",\"full_attention\"]}";
            check(write_qfn_pack(missing_key, o, err), "write missing-key fixture");
        }
        neg("missing_config_key", !load_qfn_model_attach(missing_key, a, err));
        {
            std::string bad_lt_cfg = qfn_config_json(false);
            const std::string from = "[\"linear_attention\",\"full_attention\"]";
            const size_t pos = bad_lt_cfg.find(from);
            if (pos != std::string::npos) bad_lt_cfg.replace(pos, from.size(), "[\"conv\",\"conv\"]");
            QfnModelConfig badcfg;
            std::string cfg_err;
            neg("layer_types_invalid", !parse_qfn_model_config(bad_lt_cfg, badcfg, cfg_err));
        }
        const std::string bad_geom = tmp_path("bad_geom.exl3pack");
        {
            PackOpts o;
            o.config_override = qfn_config_json(false);
            const std::string from = "\"hidden_size\":256";
            const size_t pos = o.config_override.find(from);
            if (pos != std::string::npos) o.config_override.replace(pos, from.size(), "\"hidden_size\":192");
            check(write_qfn_pack(bad_geom, o, err), "write bad geometry fixture");
        }
        neg("invalid_geometry_non128", !load_qfn_model_attach(bad_geom, a, err));
        const std::string no_tok = tmp_path("no_tok.exl3pack");
        {
            PackOpts o;
            o.with_tokenizer = false;
            check(write_qfn_pack(no_tok, o, err), "write no-tokenizer fixture");
        }
        neg("missing_tokenizer", !load_qfn_model_attach(no_tok, a, err));
        const std::string no_exp = tmp_path("no_experts.exl3pack");
        {
            PackOpts o;
            o.with_experts = false;
            check(write_qfn_pack(no_exp, o, err), "write no-expert-layout fixture");
        }
        neg("missing_expert_layout", !load_qfn_model_attach(no_exp, a, err));
        const std::string partial = tmp_path("partial_experts.exl3pack");
        {
            PackOpts o;
            o.partial_experts = true;
            check(write_qfn_pack(partial, o, err), "write partial-expert-layout fixture");
        }
        neg("partial_expert_layout", !load_qfn_model_attach(partial, a, err));
        const std::string bad_exp = tmp_path("bad_expert.exl3pack");
        {
            PackOpts o;
            o.bad_expert_halfstep = true;
            check(write_qfn_pack(bad_exp, o, err), "write half-step expert fixture");
        }
        neg("bad_expert_layout", !load_qfn_model_attach(bad_exp, a, err));
        const std::string mixed_lay = tmp_path("mixed_layout.exl3pack");
        {
            PackOpts o;
            o.mixed_raw_dense = true;
            check(write_qfn_pack(mixed_lay, o, err), "write mixed raw-dense fixture");
        }
        neg("mixed_layout", !load_qfn_model_attach(mixed_lay, a, err));
        // Missing descriptor refused by attach dense resolve hook.
        {
            const uint8_t* mb = nullptr;
            uint64_t mbn = 0;
            neg("missing_descriptor", !wired.dense.resolve_dense(wired.dense.ctx, "__missing_matrix__", &mb, &mbn));
        }
    }

    // ---- prefill.cpp attaches/clears QFN dense/expert hosts ------------------------------------------------
    if (!prefill_src.empty()) {
        std::ifstream f(prefill_src);
        std::string src((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        check(src.find("bool Prefill::set_exl3_qfn_attach") != std::string::npos &&
                  src.find("wire_qfn_model_attach") != std::string::npos &&
                  src.find("set_exl3_dense_prefill(hosts.dense)") != std::string::npos &&
                  src.find("set_exl3_prefill(hosts.expert)") != std::string::npos &&
                  src.find("exl3_dense_host_.reset()") != std::string::npos &&
                  src.find("exl3_host_.reset()") != std::string::npos,
              "prefill.cpp attaches/clears QFN dense/expert hosts via set_exl3_qfn_attach");
    }

    bool runtime_ok = true;
    for (const auto& kv : runtime_negctls) runtime_ok = runtime_ok && kv.second;
    const bool guards_ok = peer_refused && uniform_cache_refused && sized_allowed && uniform_peer_allowed &&
                           uniform_cache_allowed && cap_stop_ok && oversize_refused && short_blob_refused;
    const bool host_ok = dense_deq_max <= 1e-3 && dense_gemm_max <= 2e-2 && dense_repeat &&
                         dense_dq == 3 * dense_chunks && dense_gm == 3 * dense_chunks;
    const bool expert_ok = expert_deq_max <= 1e-3 && expert_gemm_max <= 2e-2 && expert_repeat &&
                           expert_dq == 2 && expert_gm == 4;
    const bool ok = g_fails == 0 && runtime_ok && guards_ok && host_ok && expert_ok && non_exl3_bit_identical;

    if (!receipt_path.empty()) {
        std::ofstream r(receipt_path);
        if (r) {
            r << "{\n \"kind\": \"exl3_qfn_model_attach_host_test\",\n \"ok\": " << (ok ? "true" : "false")
              << ",\n \"checks\": " << g_checks << ",\n \"failed\": " << g_fails
              << ",\n \"setup_s\": " << setup_s << ",\n \"threads\": " << setup_threads
              << ",\n \"model_config\": {\"model_type\": \"qwen4exp\", \"n_embd\": "
              << attach.config.hidden_size << ", \"q_dim\": " << attach.config.num_attention_heads * attach.config.head_dim
              << ", \"kv_dim\": " << attach.config.num_key_value_heads * attach.config.head_dim
              << ", \"n_ff\": " << attach.config.intermediate_size
              << ", \"num_hidden_layers\": " << attach.config.num_hidden_layers
              << ", \"num_experts\": " << attach.config.num_experts << "}"
              << ",\n \"host_parity\": {\"ok\": " << (host_ok ? "true" : "false")
              << ", \"dequant_max_rel\": " << dense_deq_max << ", \"gemm_max_rel\": " << dense_gemm_max
              << ", \"dequant_once\": true, \"repeat_bitwise\": " << (dense_repeat ? "true" : "false")
              << ", \"matrices\": 3, \"chunks\": " << dense_chunks << ", \"dequant_calls\": " << dense_dq
              << ", \"gemm_calls\": " << dense_gm << "}"
              << ",\n \"expert_parity\": {\"ok\": " << (expert_ok ? "true" : "false")
              << ", \"dequant_max_rel\": " << expert_deq_max << ", \"gemm_max_rel\": " << expert_gemm_max
              << ", \"dequant_once\": true, \"repeat_bitwise\": " << (expert_repeat ? "true" : "false")
              << ", \"layers\": 2, \"experts\": " << expert_rows_run << ", \"dequant_calls\": " << expert_dq
              << ", \"gemm_calls\": " << expert_gm << "}"
              << ",\n \"non_exl3_bit_identical\": " << (non_exl3_bit_identical ? "true" : "false")
              << ",\n \"mixed_family_guards\": {\"ok\": " << (guards_ok ? "true" : "false")
              << ", \"peer_mode_refused\": " << (peer_refused ? "true" : "false")
              << ", \"uniform_cache_refused\": " << (uniform_cache_refused ? "true" : "false")
              << ", \"sized_cache_allowed\": " << (sized_allowed ? "true" : "false")
              << ", \"uniform_pack_peer_allowed\": " << (uniform_peer_allowed ? "true" : "false")
              << ", \"uniform_pack_uniform_cache_allowed\": " << (uniform_cache_allowed ? "true" : "false")
              << ", \"mixed_family_layers\": " << attach.mixed_family_layers
              << ", \"non_uniform_expert_layers\": " << attach.non_uniform_expert_layers
              << ", \"scheduled_bounds\": {\"ok\": " << ((cap_stop_ok && oversize_refused && short_blob_refused) ? "true" : "false")
              << ", \"max_matrices\": 4, \"max_bytes\": " << (16ull << 20)
              << ", \"staged_matrices\": " << attach.scheduled_matrices
              << ", \"staged_bytes\": " << attach.scheduled_bytes
              << ", \"cap_stop_deterministic\": " << (cap_stop_ok ? "true" : "false")
              << ", \"oversize_refused\": " << (oversize_refused ? "true" : "false")
              << ", \"short_blob_refused\": " << (short_blob_refused ? "true" : "false") << "}}"
              << ",\n \"fail_closed_negctls\": {\"ok\": " << (runtime_ok ? "true" : "false")
              << ", \"all_rc1\": " << (runtime_ok ? "true" : "false") << ", \"runtime\": [";
            for (size_t i = 0; i < runtime_negctls.size(); ++i)
                r << (i ? ", " : "") << "{\"name\": \"" << runtime_negctls[i].first << "\", \"ok\": "
                  << (runtime_negctls[i].second ? "true" : "false") << "}";
            r << "]}\n}\n";
        }
    }
    std::printf("exl3_qfn_model_attach_test: checks=%d failed=%d runtime_negctls=%zu dense_deq=%.3e "
                "dense_gemm=%.3e expert_deq=%.3e expert_gemm=%.3e setup_s=%.4f threads=%d\n",
                g_checks, g_fails, runtime_negctls.size(), dense_deq_max, dense_gemm_max, expert_deq_max,
                expert_gemm_max, setup_s, setup_threads);
    cleanup_tmp_paths();
    return ok ? 0 : 1;
}
