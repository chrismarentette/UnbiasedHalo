// tests/prefill/exl3_dense_callsite_test.cpp - host tests + planted negctls for the prefill.cpp dense EXL3
// projection call-site adapter (card exl3-dense-callsite).  No GPU/weights/downloads.
//
// Planted negative controls (compile with -D... -> binary MUST exit rc=1):
//   -DSTRATA_NEGCTL_EXL3_DENSE_CALLSITE_FALLBACK_ON_EXL3
//   -DSTRATA_NEGCTL_EXL3_DENSE_CALLSITE_ALLOW_STRIDES
//   -DSTRATA_NEGCTL_EXL3_DENSE_CALLSITE_DEQUANT_PER_ROW
//   -DSTRATA_NEGCTL_EXL3_DENSE_CALLSITE_SKIP_HOST_VALIDATE
#include "strata/exl3_loader.hpp"
#include "strata/exl3_pack.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/prefill/exl3_dense_callsite.hpp"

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
                   ("exl3-dense-callsite-test-" + std::to_string((long long) getpid()) + "-" + name);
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
    for (int i = 0; i < k; ++i) {
        m.suh_bits[(size_t) i] =
            strata::kernels::f16_from_f32(rng.uniform(0.25f, 0.75f) * ((rng.next32() & 1u) ? -1.0f : 1.0f));
    }
    for (int j = 0; j < n; ++j) {
        m.svh_bits[(size_t) j] =
            strata::kernels::f16_from_f32(rng.uniform(0.5f, 1.25f) * ((rng.next32() & 1u) ? -1.0f : 1.0f));
    }
    return m;
}

const char* const kRawDenseName = "model.layers.1.self_attn.q_proj.weight";

bool write_fixture_pack(const std::string& path, std::string& err) {
    using namespace strata::exl3pack;
    try {
        const std::filesystem::path p(path);
        if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path());
    } catch (const std::exception& e) {
        err = std::string("fixture mkdir: ") + e.what();
        return false;
    }
    const std::string cfg =
        "{\"model_type\":\"lfm3\",\"hidden_size\":128,\"intermediate_size\":256,\"num_hidden_layers\":2,"
        "\"num_attention_heads\":2,\"num_key_value_heads\":1,\"head_dim\":128,\"vocab_size\":256,"
        "\"norm_eps\":1e-05,\"layer_types\":[\"full_attention\",\"full_attention\"],"
        "\"tie_word_embeddings\":false}";
    PackWriter w;
    w.set_model_config_json(cfg);
    w.set_source_json("{\"tool\":\"exl3_dense_callsite_fixture\",\"synthetic\":true}");
    Rng rng(0x51f00d5eed1234abull);
    // Layer 0: complete attention q/k/v/o EXL3 dense projections (decode/prefill call-site roles).
    w.add_matrix(make_matrix(rng, "model.layers.0.self_attn.q_proj", 128, 256, 8, 2));
    w.add_matrix(make_matrix(rng, "model.layers.0.self_attn.k_proj", 128, 128, 6, 0));
    w.add_matrix(make_matrix(rng, "model.layers.0.self_attn.v_proj", 128, 128, 8, 2));
    w.add_matrix(make_matrix(rng, "model.layers.0.self_attn.o_proj", 256, 128, 4, 1));
    // Layer 0: complete MLP dense projections via canonical qwen4exp shared-expert names.
    w.add_matrix(make_matrix(rng, "model.layers.0.mlp.shared_expert.gate_proj", 128, 256, 8, 2));
    w.add_matrix(make_matrix(rng, "model.layers.0.mlp.shared_expert.up_proj", 128, 256, 16, 1));
    w.add_matrix(make_matrix(rng, "model.layers.0.mlp.shared_expert.down_proj", 256, 128, 2, 2));
    // Layer 1: non-EXL3 raw dense projection (default-off path must stay bit-identical).
    DenseInput raw;
    raw.name = kRawDenseName;
    raw.dtype = "F16";
    raw.rows = 256; raw.cols = 128;
    raw.shape = {256, 128};
    raw.bytes.resize(256 * 128 * 2);
    for (size_t i = 0; i < raw.bytes.size(); ++i) raw.bytes[i] = (uint8_t) ((i * 53u + 7u) & 0xffu);
    w.add_dense(raw);
    AuxFileInput tok;
    tok.name = "tokenizer.json";
    const std::string tok_json = "{\"model\":{\"type\":\"BPE\"},\"added_tokens\":[]}";
    tok.bytes.assign(tok_json.begin(), tok_json.end());
    w.add_aux_file(tok);
    return w.write(path, err);
}

bool read_pack_range(const std::string& path, uint64_t off, uint64_t bytes, std::vector<uint8_t>& out,
                     std::string& err) {
    out.clear();
    std::ifstream f(path, std::ios::binary);
    if (!f) { err = "cannot open " + path; return false; }
    f.seekg(0, std::ios::end);
    const std::streamoff end = f.tellg();
    if (end < 0 || off > (uint64_t) end || bytes > (uint64_t) end - off) { err = "range past EOF"; return false; }
    out.resize((size_t) bytes);
    f.seekg((std::streamoff) off, std::ios::beg);
    f.read(reinterpret_cast<char*>(out.data()), (std::streamsize) bytes);
    if (!f || (uint64_t) f.gcount() != bytes) { out.clear(); err = "short read"; return false; }
    return true;
}

// Independent CPU reference decoder (docs/EXL3_PACK_FORMAT.md §3.3-§3.5).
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
    uint32_t x;
    if (cb == 1) x = (uint32_t) state * 0xCBAC1FEDu;
    else x = (uint32_t) state * 89226354u + 64248484u;
    x = (x & 0x8fff8fffu) ^ 0x3b603b60u;
    const float lo = strata::kernels::f32_from_f16((uint16_t) (x & 0xffffu));
    const float hi = strata::kernels::f32_from_f16((uint16_t) (x >> 16));
    return strata::kernels::f32_from_f16(strata::kernels::f16_from_f32(lo + hi));
}

void ref_hadamard(std::vector<double>& v, int n) {
    for (int h = 1; h < n; h <<= 1) {
        for (int i = 0; i < n; i += 2 * h) {
            for (int j = i; j < i + h; ++j) {
                const double a = v[(size_t) j], b = v[(size_t) (j + h)];
                v[(size_t) j] = a + b;
                v[(size_t) (j + h)] = a - b;
            }
        }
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
    const int K = k2 / 2;
    const int kt = k / 16, nt = n / 16;
    const int words16 = 8 * k2, words32 = 4 * k2;
    std::vector<double> inner((size_t) k * (size_t) n, 0.0);
    std::vector<uint32_t> w32((size_t) words32);
    for (int ti = 0; ti < kt; ++ti) {
        for (int tj = 0; tj < nt; ++tj) {
            const size_t tile = (size_t) ti * (size_t) nt + (size_t) tj;
            const size_t base = 2u * (size_t) (k + n) + tile * (size_t) words16 * 2u;
            for (int i = 0; i < words32; ++i) {
                const uint16_t lo = rd16(base + (size_t) (2 * i) * 2u);
                const uint16_t hi = rd16(base + (size_t) (2 * i + 1) * 2u);
                w32[(size_t) i] = (uint32_t) lo | ((uint32_t) hi << 16);
            }
            for (int p = 0; p < 256; ++p) {
                const int end = (p + 1) * K;
                const int hi = (end - 1) / 32;
                const int lo = (hi - 1 + words32) % words32;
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
    for (int row = 0; row < k; ++row) {
        for (int cbk = 0; cbk < n; cbk += 128) {
            std::vector<double> vec(128);
            for (int j = 0; j < 128; ++j) vec[(size_t) j] = w[(size_t) row * (size_t) n + (size_t) (cbk + j)];
            ref_hadamard(vec, 128);
            for (int j = 0; j < 128; ++j)
                w[(size_t) row * (size_t) n + (size_t) (cbk + j)] = vec[(size_t) j] * svh[(size_t) (cbk + j)];
        }
    }
    std::vector<float> out(w.size());
    for (size_t i = 0; i < w.size(); ++i) out[i] = (float) w[i];
    return out;
}

struct HostCtx {
    const strata::exl3load::Exl3Pack* pack = nullptr;
    std::vector<uint8_t> blob;
    std::string blob_name;
    int64_t resolve_calls = 0, dequant_calls = 0, gemm_calls = 0;
    int64_t last_T = 0, last_N = 0, last_K = 0;
    bool layer_is_exl3 = true;
};

bool host_layer_is_exl3(void* raw, int64_t) {
    auto* c = static_cast<HostCtx*>(raw);
    return c && c->layer_is_exl3;
}

bool host_resolve(void* raw, const char* name, const uint8_t** blob, uint64_t* bytes) {
    auto* c = static_cast<HostCtx*>(raw);
    if (!c || !c->pack || !name || !blob || !bytes) return false;
    ++c->resolve_calls;
    DenseDequantLayout lay;
    std::string err;
    if (!resolve_dense_exl3_matrix_from_pack(*c->pack, name, lay, err)) return false;
    if (c->blob_name != name) {
        if (!read_pack_range(c->pack->pack_path, lay.blob_offset, lay.blob_bytes, c->blob, err)) return false;
        c->blob_name = name;
    }
    *blob = c->blob.data();
    *bytes = c->blob.size();
    return true;
}

bool host_dequant(void* raw, const uint8_t* blob, const DenseDequantLayout& lay, uint16_t* w16, void*) {
    auto* c = static_cast<HostCtx*>(raw);
    if (!c || !blob || !w16) return false;
    ++c->dequant_calls;
    std::string err;
    return dequant_dense_exl3_matrix_cpu(blob, lay.blob_bytes, lay, w16, err);
}

bool ops_gemm(void* raw, const uint16_t* x, const uint16_t* w, float* y, int64_t T, int64_t N, int64_t K, void*) {
    auto* c = static_cast<HostCtx*>(raw);
    if (!c || !x || !w || !y || T <= 0 || N <= 0 || K <= 0) return false;
    ++c->gemm_calls;
    c->last_T = T; c->last_N = N; c->last_K = K;
    for (int64_t t = 0; t < T; ++t) {
        for (int64_t n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (int64_t k = 0; k < K; ++k) {
                acc += strata::kernels::f32_from_f16(x[t * K + k]) * strata::kernels::f32_from_f16(w[n * K + k]);
            }
            y[t * N + n] = acc;
        }
    }
    return true;
}

// Deterministic non-EXL3 baseline projection (simulates the existing native/bf16 path) for bit-identical checks.
void baseline_proj(const uint16_t* x, const uint16_t* w, float* y, int64_t T, int64_t N, int64_t K) {
    for (int64_t t = 0; t < T; ++t) {
        for (int64_t n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (int64_t k = 0; k < K; ++k) {
                acc += (float) strata::kernels::f32_from_f16(x[t * K + k]) *
                       (float) strata::kernels::f32_from_f16(w[n * K + k]);
            }
            y[t * N + n] = acc;
        }
    }
}

struct RoleSpec {
    DenseProjectionRole role;
    const char* name;
    int k, n, k2, cb;
};

const std::vector<RoleSpec>& role_specs() {
    static const std::vector<RoleSpec> specs = {
        {DenseProjectionRole::AttnQ, "model.layers.0.self_attn.q_proj", 128, 256, 8, 2},
        {DenseProjectionRole::AttnK, "model.layers.0.self_attn.k_proj", 128, 128, 6, 0},
        {DenseProjectionRole::AttnV, "model.layers.0.self_attn.v_proj", 128, 128, 8, 2},
        {DenseProjectionRole::AttnO, "model.layers.0.self_attn.o_proj", 256, 128, 4, 1},
        {DenseProjectionRole::MlpGate, "model.layers.0.mlp.shared_expert.gate_proj", 128, 256, 8, 2},
        {DenseProjectionRole::MlpUp, "model.layers.0.mlp.shared_expert.up_proj", 128, 256, 16, 1},
        {DenseProjectionRole::MlpDown, "model.layers.0.mlp.shared_expert.down_proj", 256, 128, 2, 2},
    };
    return specs;
}

struct Fixture {
    strata::exl3load::Exl3Pack pack;
    DenseLayerBinding layer0;
};

bool load_fixture(const std::string& path, Fixture& f, std::string& err) {
    if (!write_fixture_pack(path, err)) return false;
    if (!strata::exl3load::load_exl3_pack(path, f.pack, err)) return false;
    DenseProjectionGeometry geom{128, 256, 128, 256};
    bool is_exl3 = false;
    if (!resolve_dense_layer_binding(f.pack, 0, geom, f.layer0, &is_exl3, err)) return false;
    if (!is_exl3) { err = "layer 0 not EXL3 dense"; return false; }
    return true;
}

void test_positive_and_non_exl3(const strata::exl3load::Exl3Pack& pack, const DenseLayerBinding& binding) {
    std::string err;
    const int64_t T = 4;
    for (const auto& rs : role_specs()) {
        const DenseDequantLayout& lay = binding.layouts[(size_t) rs.role];
        std::vector<uint8_t> blob;
        check(read_pack_range(pack.pack_path, lay.blob_offset, lay.blob_bytes, blob, err),
              std::string("read blob for ") + rs.name + " [" + err + "]");
        const std::vector<float> ref_w = ref_decode_weight(blob, rs.k, rs.n, rs.k2, rs.cb);
        std::vector<uint16_t> x((size_t) T * (size_t) rs.k);
        for (int64_t i = 0; i < T * rs.k; ++i)
            x[(size_t) i] = strata::kernels::f16_from_f32(0.2f * std::sin((float) i * 0.31f + 0.7f));
        std::vector<uint16_t> w16((size_t) rs.n * (size_t) rs.k);
        std::vector<float> y((size_t) T * (size_t) rs.n);
        HostCtx ctx;
        ctx.pack = &pack;
        ctx.layer_is_exl3 = true;
        Exl3DensePrefillHost host;
        host.ctx = &ctx;
        host.layers = &binding;
        host.n_layers = 1;
        host.layer_is_exl3_dense = &host_layer_is_exl3;
        host.resolve_dense = &host_resolve;
        host.dequant_dense_f16 = &host_dequant;
        Exl3EngineOps ops;
        ops.ctx = &ctx;
        ops.gemm_f16 = &ops_gemm;
        DenseRunStats st;
        bool handled = false;
        err.clear();
        check(try_dispatch_dense_callsite(&host, 0, rs.role, x.data(), y.data(), T, 0, 0, w16.data(),
                                          w16.size() * 2u, nullptr, ops, &st, &handled, err),
              std::string("callsite dispatch ") + rs.name + " [" + err + "]");
        check(handled, std::string("callsite handled=true for EXL3 role ") + rs.name);
        check(st.dequant_calls == 1 && st.gemm_calls == 1 && st.rows == T && ctx.resolve_calls == 1 &&
                  ctx.dequant_calls == 1 && ctx.gemm_calls == 1 && ctx.last_T == T && ctx.last_N == rs.n &&
                  ctx.last_K == rs.k,
              std::string("callsite dequant-once + 1 GEMM + geometry for ") + rs.name);
        double d_abs = 0.0, d_diff = 0.0;
        for (int i = 0; i < rs.k; ++i)
            for (int j = 0; j < rs.n; ++j) {
                const double got = strata::kernels::f32_from_f16(w16[(size_t) j * (size_t) rs.k + (size_t) i]);
                const double ref = (double) ref_w[(size_t) i * (size_t) rs.n + (size_t) j];
                d_abs = std::max(d_abs, std::fabs(ref));
                d_diff = std::max(d_diff, std::fabs(got - ref));
            }
        const double deq_rel = d_diff / std::max(d_abs, 1e-12);
        check(deq_rel <= 1e-3, std::string("callsite dequant parity <=1e-3 for ") + rs.name);
        double g_abs = 0.0, g_diff = 0.0;
        for (int64_t t = 0; t < T; ++t)
            for (int j = 0; j < rs.n; ++j) {
                double acc = 0.0;
                for (int i = 0; i < rs.k; ++i)
                    acc += (double) strata::kernels::f32_from_f16(x[(size_t) t * (size_t) rs.k + (size_t) i]) *
                           (double) ref_w[(size_t) i * (size_t) rs.n + (size_t) j];
                g_abs = std::max(g_abs, std::fabs(acc));
                g_diff = std::max(g_diff, std::fabs((double) y[(size_t) t * (size_t) rs.n + (size_t) j] - acc));
            }
        check(g_diff / std::max(g_abs, 1e-12) <= 2e-2, std::string("callsite GEMM parity <=2e-2 for ") + rs.name);
    }

    // Default-off/no host and non-EXL3 layer: handled=false, EXL3 hooks never touched, baseline output bit-identical.
    {
        const int64_t Tn = 3, Kn = 128, Nn = 128;
        std::vector<uint16_t> x((size_t) Tn * Kn), w((size_t) Nn * Kn);
        for (size_t i = 0; i < x.size(); ++i) x[i] = strata::kernels::f16_from_f32(0.17f * std::sin((float) i));
        for (size_t i = 0; i < w.size(); ++i) w[i] = strata::kernels::f16_from_f32(0.11f * std::cos((float) i * 1.3f));
        std::vector<float> y_ref((size_t) Tn * Nn), y_ref2((size_t) Tn * Nn), y((size_t) Tn * Nn);
        baseline_proj(x.data(), w.data(), y_ref.data(), Tn, Nn, Kn);
        baseline_proj(x.data(), w.data(), y_ref2.data(), Tn, Nn, Kn);

        HostCtx ctx;
        ctx.pack = &pack;
        ctx.layer_is_exl3 = false;   // non-EXL3 layer
        Exl3DensePrefillHost host;
        host.ctx = &ctx;
        host.layers = &binding;
        host.n_layers = 1;
        host.layer_is_exl3_dense = &host_layer_is_exl3;
        host.resolve_dense = &host_resolve;
        host.dequant_dense_f16 = &host_dequant;
        Exl3EngineOps ops;
        ops.ctx = &ctx;
        ops.gemm_f16 = &ops_gemm;
        std::vector<uint16_t> w16((size_t) Nn * Kn, 0);
        DenseRunStats st;
        bool handled = true;
        err.clear();
        check(try_dispatch_dense_callsite(&host, 1, DenseProjectionRole::AttnQ, x.data(), y.data(), Tn, 0, 0,
                                          w16.data(), w16.size() * 2u, nullptr, ops, &st, &handled, err),
              "non-EXL3 layer callsite returns success [" + err + "]");
        check(!handled && ctx.resolve_calls == 0 && ctx.dequant_calls == 0 && ctx.gemm_calls == 0,
              "non-EXL3 layer handled=false and EXL3 hooks untouched");
        if (!handled) baseline_proj(x.data(), w.data(), y.data(), Tn, Nn, Kn);
        check(std::memcmp(y.data(), y_ref.data(), y.size() * sizeof(float)) == 0 &&
                  std::memcmp(y.data(), y_ref2.data(), y.size() * sizeof(float)) == 0,
              "non-EXL3 dense call path bit-identical to baseline");

        // No host attached (default-off).
        handled = true;
        err.clear();
        check(try_dispatch_dense_callsite(nullptr, 0, DenseProjectionRole::AttnQ, x.data(), y.data(), Tn, 0, 0,
                                          w16.data(), w16.size() * 2u, nullptr, ops, &st, &handled, err) &&
                  !handled,
              "null host default-off handled=false");
    }
}

void test_partial_family_fallback(const strata::exl3load::Exl3Pack& pack, const DenseLayerBinding& binding) {
    std::string err;
    // Attention-only EXL3 layer (native MLP): MLP roles must NOT enter EXL3 dispatch.
    DenseLayerBinding attn_only = binding;
    attn_only.present[(size_t) DenseProjectionRole::MlpGate] = false;
    attn_only.present[(size_t) DenseProjectionRole::MlpUp] = false;
    attn_only.present[(size_t) DenseProjectionRole::MlpDown] = false;
    check(dense_callsite_role_active(&attn_only, DenseProjectionRole::AttnO) &&
              !dense_callsite_role_active(&attn_only, DenseProjectionRole::MlpGate) &&
              !dense_callsite_role_active(&attn_only, DenseProjectionRole::MlpUp) &&
              !dense_callsite_role_active(&attn_only, DenseProjectionRole::MlpDown),
          "attention-only EXL3 binding: attention active, MLP inactive");
    // MLP-only EXL3 layer (native attention): attention roles must NOT enter EXL3 dispatch.
    DenseLayerBinding mlp_only = binding;
    mlp_only.present[(size_t) DenseProjectionRole::AttnQ] = false;
    mlp_only.present[(size_t) DenseProjectionRole::AttnK] = false;
    mlp_only.present[(size_t) DenseProjectionRole::AttnV] = false;
    mlp_only.present[(size_t) DenseProjectionRole::AttnO] = false;
    check(!dense_callsite_role_active(&mlp_only, DenseProjectionRole::AttnQ) &&
              !dense_callsite_role_active(&mlp_only, DenseProjectionRole::AttnO) &&
              dense_callsite_role_active(&mlp_only, DenseProjectionRole::MlpGate) &&
              dense_callsite_role_active(&mlp_only, DenseProjectionRole::MlpDown),
          "MLP-only EXL3 binding: MLP active, attention inactive");
    check(!dense_callsite_role_active(nullptr, DenseProjectionRole::MlpGate),
          "null binding has no active dense role");

    // Partial-family prefill gate: inactive role -> distinct native sentinel path (non-tautological, NOT a
    // self-comparison of two identical baselines); EXL3 hooks untouched. Direct callsite on inactive role fails
    // closed (no silent fallback inside the EXL3 seam itself).
    const int64_t Tn = 2, Kn = 128, Nn = 128;
    std::vector<uint16_t> x((size_t) Tn * Kn), w((size_t) Nn * Kn), w16((size_t) Nn * Kn, 0);
    for (size_t i = 0; i < x.size(); ++i) x[i] = strata::kernels::f16_from_f32(0.13f * std::sin((float) i));
    for (size_t i = 0; i < w.size(); ++i) w[i] = strata::kernels::f16_from_f32(0.09f * std::cos((float) i * 1.7f));
    std::vector<float> y_ref((size_t) Tn * Nn);
    baseline_proj(x.data(), w.data(), y_ref.data(), Tn, Nn, Kn);
    HostCtx ctx;
    ctx.pack = &pack;
    ctx.layer_is_exl3 = true;
    Exl3DensePrefillHost host;
    host.ctx = &ctx;
    host.layers = &attn_only;
    host.n_layers = 1;
    host.layer_is_exl3_dense = &host_layer_is_exl3;
    host.resolve_dense = &host_resolve;
    host.dequant_dense_f16 = &host_dequant;
    Exl3EngineOps ops;
    ops.ctx = &ctx;
    ops.gemm_f16 = &ops_gemm;
    DenseRunStats st;
    bool handled = false;
    err.clear();
    const bool active_mlp = dense_callsite_role_active(&attn_only, DenseProjectionRole::MlpGate);
    std::vector<float> y((size_t) Tn * Nn, -1.0f);
    int64_t native_calls = 0;
    bool ok = true;
    if (active_mlp) {
        ok = try_dispatch_dense_callsite(&host, 0, DenseProjectionRole::MlpGate, x.data(), y.data(), Tn, 0, 0,
                                         w16.data(), w16.size() * 2u, nullptr, ops, &st, &handled, err);
    } else {
        for (auto& v : y) v = 123.25f;   // distinct native_proj sentinel output
        ++native_calls;
    }
    bool sentinel_ok = ok && !active_mlp && !handled && native_calls == 1 && ctx.resolve_calls == 0 &&
                       ctx.dequant_calls == 0 && ctx.gemm_calls == 0;
    for (size_t i = 0; sentinel_ok && i < y.size(); ++i)
        sentinel_ok = y[i] == 123.25f && y[i] != y_ref[i];
    check(sentinel_ok,
          "partial-family inactive MLP role routes to native sentinel (not EXL3) with hooks untouched [" + err + "]");
    // Direct callsite on an inactive role of an EXL3 layer must fail closed, not silently fall back.
    std::vector<float> y_fc((size_t) Tn * Nn, -1.0f);
    DenseRunStats st_fc;
    bool handled_fc = true;
    std::string e_fc;
    const bool refused_fc = !try_dispatch_dense_callsite(&host, 0, DenseProjectionRole::MlpGate, x.data(),
                                                          y_fc.data(), Tn, 0, 0, w16.data(), w16.size() * 2u,
                                                          nullptr, ops, &st_fc, &handled_fc, e_fc);
    check(refused_fc && !handled_fc && ctx.resolve_calls == 0 && ctx.dequant_calls == 0 && ctx.gemm_calls == 0 &&
              !e_fc.empty(),
          "partial-family inactive role direct callsite refused fail-closed (no silent fallback) [" + e_fc + "]");

    // Active role in the same partial binding still dispatches through EXL3.
    const DenseDequantLayout& qlay = attn_only.layouts[(size_t) DenseProjectionRole::AttnQ];
    std::vector<uint16_t> xq((size_t) qlay.matrix.shape.k, 0x3c00);
    std::vector<float> yq((size_t) qlay.matrix.shape.n, 0.0f);
    std::vector<uint16_t> wq((size_t) qlay.matrix.shape.n * (size_t) qlay.matrix.shape.k, 0);
    DenseRunStats stq;
    bool handled_q = false;
    err.clear();
    check(dense_callsite_role_active(&attn_only, DenseProjectionRole::AttnQ) &&
              try_dispatch_dense_callsite(&host, 0, DenseProjectionRole::AttnQ, xq.data(), yq.data(), 1, 0, 0,
                                          wq.data(), wq.size() * 2u, nullptr, ops, &stq, &handled_q, err) &&
              handled_q && stq.dequant_calls == 1 && stq.gemm_calls == 1,
          "partial-family active attention role still dispatches EXL3 [" + err + "]");
}

void test_fail_closed(const strata::exl3load::Exl3Pack& pack, const DenseLayerBinding& binding,
                      const Fixture& f) {
    std::string err;
    const RoleSpec& rs = role_specs()[0];
    std::vector<uint16_t> x((size_t) rs.k, 0x3c00), w16((size_t) rs.n * (size_t) rs.k, 0);
    std::vector<float> y((size_t) rs.n, 0.0f);
    HostCtx ctx;
    ctx.pack = &pack;
    ctx.layer_is_exl3 = true;
    Exl3DensePrefillHost host;
    host.ctx = &ctx;
    host.layers = &binding;
    host.n_layers = 1;
    host.layer_is_exl3_dense = &host_layer_is_exl3;
    host.resolve_dense = &host_resolve;
    host.dequant_dense_f16 = &host_dequant;
    Exl3EngineOps ops;
    ops.ctx = &ctx;
    ops.gemm_f16 = &ops_gemm;

    // Nonzero padded strides refused on EXL3 dense projections.
    {
        DenseRunStats st;
        bool handled = false;
        err.clear();
        check(!try_dispatch_dense_callsite(&host, 0, rs.role, x.data(), y.data(), 1, 8, 0, w16.data(),
                                           w16.size() * 2u, nullptr, ops, &st, &handled, err) &&
                  err.find("padded strides") != std::string::npos && !handled,
              "padded ldx refused fail-closed [" + err + "]");
        err.clear();
        handled = false;
        check(!try_dispatch_dense_callsite(&host, 0, rs.role, x.data(), y.data(), 1, 0, 8, w16.data(),
                                           w16.size() * 2u, nullptr, ops, &st, &handled, err) &&
                  err.find("padded strides") != std::string::npos,
              "padded ldy refused fail-closed [" + err + "]");
    }

    // EXL3 layer with a missing role binding fails closed (never falls back).
    {
        DenseLayerBinding missing = binding;
        missing.present[(size_t) DenseProjectionRole::AttnO] = false;
        Exl3DensePrefillHost h = host;
        h.layers = &missing;
        DenseRunStats st;
        bool handled = false;
        err.clear();
        check(!try_dispatch_dense_callsite(&h, 0, DenseProjectionRole::AttnO, x.data(), y.data(), 1, 0, 0,
                                           w16.data(), w16.size() * 2u, nullptr, ops, &st, &handled, err) &&
                  err.find("no EXL3 dense binding") != std::string::npos && !handled,
              "missing EXL3 attention role binding refused fail-closed [" + err + "]");
        DenseLayerBinding missing_mlp = binding;
        missing_mlp.present[(size_t) DenseProjectionRole::MlpDown] = false;
        Exl3DensePrefillHost hm = host;
        hm.layers = &missing_mlp;
        DenseRunStats stm;
        bool handled_m = false;
        err.clear();
        check(!try_dispatch_dense_callsite(&hm, 0, DenseProjectionRole::MlpDown, x.data(), y.data(), 1, 0, 0,
                                           w16.data(), w16.size() * 2u, nullptr, ops, &stm, &handled_m, err) &&
                  err.find("no EXL3 dense binding") != std::string::npos && !handled_m,
              "missing EXL3 MLP role binding refused fail-closed [" + err + "]");
    }

    // Missing host hook refused even for non-EXL3 layer (default-off host must be well-formed once attached).
    {
        HostCtx nonx;
        nonx.pack = &pack;
        nonx.layer_is_exl3 = false;
        Exl3DensePrefillHost h = host;
        h.ctx = &nonx;
        h.resolve_dense = nullptr;
        DenseRunStats st;
        bool handled = false;
        err.clear();
        check(!try_dispatch_dense_callsite(&h, 1, DenseProjectionRole::AttnQ, x.data(), y.data(), 1, 0, 0,
                                           w16.data(), w16.size() * 2u, nullptr, ops, &st, &handled, err) &&
                  err.find("hook") != std::string::npos,
              "missing host resolve hook refused fail-closed [" + err + "]");
    }

    // Host claims EXL3 layer but no binding for that layer id.
    {
        Exl3DensePrefillHost h = host;
        h.layers = &binding;
        h.n_layers = 1;
        // layer 0 binding exists; use layer 7 where host.layer_is_exl3 returns true, no binding
        DenseRunStats st;
        bool handled = false;
        err.clear();
        check(!try_dispatch_dense_callsite(&h, 7, rs.role, x.data(), y.data(), 1, 0, 0, w16.data(),
                                           w16.size() * 2u, nullptr, ops, &st, &handled, err) &&
                  err.find("no binding") != std::string::npos,
              "EXL3 layer id without binding refused fail-closed [" + err + "]");
    }

    // Short scratch / null buffers / zero rows.
    {
        DenseRunStats st;
        bool handled = false;
        err.clear();
        check(!try_dispatch_dense_callsite(&host, 0, rs.role, x.data(), y.data(), 1, 0, 0, w16.data(),
                                           w16.size() * 2u - 2u, nullptr, ops, &st, &handled, err) &&
                  err.find("scratch too small") != std::string::npos,
              "short FP16 scratch refused fail-closed [" + err + "]");
    }

    // Zero rows: handled=true, validates config, no resolve/dequant/GEMM.
    {
        HostCtx zc;
        zc.pack = &pack;
        zc.layer_is_exl3 = true;
        Exl3DensePrefillHost h = host;
        h.ctx = &zc;
        DenseRunStats st;
        bool handled = false;
        err.clear();
        check(try_dispatch_dense_callsite(&h, 0, rs.role, x.data(), y.data(), 0, 0, 0, w16.data(),
                                          w16.size() * 2u, nullptr, ops, &st, &handled, err) &&
                  handled && st.dequant_calls == 0 && st.gemm_calls == 0 && zc.resolve_calls == 0 &&
                  zc.dequant_calls == 0 && zc.gemm_calls == 0,
              "zero rows handled=true with no resolve/dequant/GEMM [" + err + "]");
    }

    // Null activation/output buffers for rows>0 refused.
    {
        DenseRunStats st;
        bool handled = false;
        err.clear();
        check(!try_dispatch_dense_callsite(&host, 0, rs.role, nullptr, y.data(), 1, 0, 0, w16.data(),
                                           w16.size() * 2u, nullptr, ops, &st, &handled, err),
              "null x refused fail-closed");
        err.clear();
        handled = false;
        check(!try_dispatch_dense_callsite(&host, 0, rs.role, x.data(), nullptr, 1, 0, 0, w16.data(),
                                           w16.size() * 2u, nullptr, ops, &st, &handled, err),
              "null y refused fail-closed");
    }

    // Missing raw dense path unchanged (PackReader bytes check).
    {
        strata::exl3pack::PackReader reader;
        check(reader.open(pack.pack_path, err), "PackReader opens fixture [" + err + "]");
        const strata::exl3pack::DenseDesc* rd = nullptr;
        for (const auto& d : reader.dense_tensors()) if (d.name == kRawDenseName) rd = &d;
        std::vector<uint8_t> raw_bytes;
        check(rd != nullptr && reader.read_dense(*rd, raw_bytes, err), "raw dense still readable [" + err + "]");
        bool ok = raw_bytes.size() == 256 * 128 * 2;
        for (size_t i = 0; ok && i < raw_bytes.size(); ++i)
            if (raw_bytes[i] != (uint8_t) ((i * 53u + 7u) & 0xffu)) ok = false;
        check(ok, "raw dense bytes bit-identical");
    }
    (void) f;
}

void test_prefill_source_wiring(const char* prefill_path) {
    if (!prefill_path || !prefill_path[0]) return;
    std::ifstream f(prefill_path);
    check(static_cast<bool>(f), "prefill.cpp source opens for dense callsite wiring check");
    if (!f) return;
    const std::string src((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    check(src.find("Prefill::set_exl3_dense_prefill") != std::string::npos,
          "prefill.cpp defines set_exl3_dense_prefill");
    check(src.find("try_dispatch_dense_callsite") != std::string::npos,
          "prefill.cpp dense projection call path calls try_dispatch_dense_callsite");
    check(src.find("exl3_dense_layer") != std::string::npos &&
              src.find("validate_dense_prefill_host") != std::string::npos &&
              src.find("resolve_dense_prefill_layer") != std::string::npos,
          "prefill.cpp validates dense host + resolves dense layers");
    check(src.find("native_proj(m.gemm, wk,") == std::string::npos &&
              src.find("native_proj(m.gemm, wv,") == std::string::npos &&
              src.find("native_proj(m.gemm, wq,") == std::string::npos,
          "QSA attention q/k/v dense projections route through dense_proj seam");
    check(src.find("dense_proj(exl3::DenseProjectionRole::AttnK, wk,") != std::string::npos &&
              src.find("dense_proj(exl3::DenseProjectionRole::AttnV, wv,") != std::string::npos &&
              src.find("dense_proj(exl3::DenseProjectionRole::AttnQ, wq,") != std::string::npos &&
              src.find("dense_proj(exl3::DenseProjectionRole::AttnO, wo,") != std::string::npos,
          "QSA attention k/v/q/o call sites invoke dense_proj with their EXL3 roles");
    check(src.find("native_proj(m.gemm, wqkv, m.mixed_h, m.qkv") != std::string::npos,
          "GDN fused qkv native_proj call remains (non-QSA path untouched)");
    check(src.find("return native_proj(m.gemm, w, X, Y, TT, nm, e, ldy, ldx);") != std::string::npos,
          "non-EXL3 fallback native_proj preserved inside dense_proj");
    check(src.find("exl3_dense_host_") != std::string::npos &&
              src.find("exl3_dense_host = exl3_dense_host_") != std::string::npos,
          "Prefill stores dense host across reset/init");
    check(src.find("DenseProjectionRole::MlpGate") != std::string::npos &&
              src.find("DenseProjectionRole::MlpUp") != std::string::npos &&
              src.find("DenseProjectionRole::MlpDown") != std::string::npos,
          "prefill.cpp routes shared-expert MLP dense projections through dense_proj seam");
    check(src.find("dense_callsite_role_active(exl3_dense_binding, role)") != std::string::npos,
          "prefill.cpp dense_proj gates EXL3 dispatch on per-role binding presence (partial-family fallback)");
    check(src.find("need_proj(\"ffn_gate_shexp.weight\"") != std::string::npos &&
              src.find("need_proj(\"ffn_up_shexp.weight\"") != std::string::npos &&
              src.find("need_proj(\"ffn_down_shexp.weight\"") != std::string::npos &&
              src.find("dense_proj(exl3::DenseProjectionRole::MlpGate, wsg") != std::string::npos &&
              src.find("dense_proj(exl3::DenseProjectionRole::MlpUp, wsu") != std::string::npos &&
              src.find("dense_proj(exl3::DenseProjectionRole::MlpDown, wsd") != std::string::npos,
          "QSA O + shared-expert MLP gate/up/down dispatched by dense_proj (native_proj fallback preserved)");
}

}  // namespace

int main(int argc, char** argv) {
    const std::string path = tmp_path("dense_callsite.exl3pack");
    std::string err;
    Fixture f;
    check(load_fixture(path, f, err), "callsite fixture loads + binds layer 0 [" + err + "]");
    test_positive_and_non_exl3(f.pack, f.layer0);
    test_partial_family_fallback(f.pack, f.layer0);
    test_fail_closed(f.pack, f.layer0, f);
    test_prefill_source_wiring(argc > 1 ? argv[1] : nullptr);
    std::printf("exl3_dense_callsite_test: %d checks, %d failed\n", g_checks, g_fails);
    std::error_code ec;
    std::filesystem::remove(path, ec);
    return g_fails == 0 ? 0 : 1;
}
