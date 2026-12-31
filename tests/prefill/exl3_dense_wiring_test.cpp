// tests/prefill/exl3_dense_wiring_test.cpp - host-only tests + planted negctls for the production dense
// non-expert EXL3 projection wiring seam (card 40a95b).  No GPU, no model/weights/downloads: builds a
// deterministic canonical UHX3PACK fixture, resolves dense EXL3 projection roles by layer/name, validates
// geometry fail-closed, dequantizes each projection ONCE per chunk, dispatches the existing FP16 GEMM contract,
// and compares against an independent CPU reference written directly from docs/EXL3_PACK_FORMAT.md §3.3-§3.5.
//
// Planted negative controls (compile with -D... -> binary MUST exit rc=1):
//   -DSTRATA_NEGCTL_EXL3_DENSE_WIRING_ALLOW_BAD_GEOM
//   -DSTRATA_NEGCTL_EXL3_DENSE_WIRING_ALLOW_MIXED
//   -DSTRATA_NEGCTL_EXL3_DENSE_WIRING_ALLOW_AMBIGUOUS
//   -DSTRATA_NEGCTL_EXL3_DENSE_WIRING_SKIP_HOST_HOOKS
//   -DSTRATA_NEGCTL_EXL3_DENSE_WIRING_SKIP_BIAS
//   -DSTRATA_NEGCTL_EXL3_DENSE_WIRING_DEQUANT_PER_ROW
#include "strata/exl3_loader.hpp"
#include "strata/exl3_pack.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/prefill/exl3_dense_wiring.hpp"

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

int g_checks = 0;
int g_fails = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_fails;
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}

std::string tmp_path(const std::string& name) {
    const auto p = std::filesystem::temp_directory_path() /
                   ("exl3-dense-wiring-test-" + std::to_string((long long) getpid()) + "-" + name);
    std::error_code ec;
    std::filesystem::remove_all(p, ec);
    return p.string();
}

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

strata::exl3pack::MatrixInput make_matrix(Rng& rng, const std::string& name, int k, int n, int k2, int cb) {
    using namespace strata::exl3pack;
    MatrixInput m;
    m.name = name;
    m.k = k;
    m.n = n;
    m.k2 = k2;
    m.cb = cb;
    const size_t tw = (size_t) (k / 16) * (size_t) (n / 16) * (size_t) trellis_words16(k2);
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
        "{\"model_type\":\"lfm3\",\"hidden_size\":128,\"intermediate_size\":256,\"num_hidden_layers\":3,"
        "\"num_attention_heads\":2,\"num_key_value_heads\":1,\"head_dim\":128,\"vocab_size\":256,"
        "\"norm_eps\":1e-05,\"layer_types\":[\"full_attention\",\"full_attention\",\"full_attention\"],"
        "\"tie_word_embeddings\":false}";
    PackWriter w;
    w.set_model_config_json(cfg);
    w.set_source_json("{\"tool\":\"exl3_dense_wiring_fixture\",\"synthetic\":true}");
    Rng rng(0x51f00d5eed1234abull);

    // Layer 0: complete EXL3 dense projections (attention q/k/v/o + MLP gate/up/down), mixed K/cb and rectangular.
    w.add_matrix(make_matrix(rng, "model.layers.0.self_attn.q_proj", 128, 256, 8, 2));    // K=4 mul1 rect
    w.add_matrix(make_matrix(rng, "model.layers.0.self_attn.k_proj", 128, 128, 6, 0));    // K=3 3inst
    w.add_matrix(make_matrix(rng, "model.layers.0.self_attn.v_proj", 128, 128, 8, 2));    // K=4 mul1
    w.add_matrix(make_matrix(rng, "model.layers.0.self_attn.o_proj", 256, 128, 4, 1));    // K=2 mcg
    w.add_matrix(make_matrix(rng, "model.layers.0.feed_forward.w1", 128, 256, 8, 2));     // K=4 mul1
    w.add_matrix(make_matrix(rng, "model.layers.0.feed_forward.w3", 128, 256, 16, 1));    // K=8 mcg
    w.add_matrix(make_matrix(rng, "model.layers.0.feed_forward.w2", 256, 128, 2, 2));     // K=1 mul1

    // Layer 1: non-EXL3 raw dense projections (must stay default-off / untouched).
    DenseInput raw;
    raw.name = kRawDenseName;
    raw.dtype = "F16";
    raw.rows = 256;
    raw.cols = 128;
    raw.shape = {256, 128};
    raw.bytes.resize(256 * 128 * 2);
    for (size_t i = 0; i < raw.bytes.size(); ++i) raw.bytes[i] = (uint8_t) ((i * 53u + 7u) & 0xffu);
    w.add_dense(raw);

    // Layer 2: mixed layout (complete attention EXL3 matrices + one raw dense k_proj.weight).
    w.add_matrix(make_matrix(rng, "model.layers.2.self_attn.q_proj", 128, 128, 8, 2));
    w.add_matrix(make_matrix(rng, "model.layers.2.self_attn.k_proj", 128, 128, 8, 2));
    w.add_matrix(make_matrix(rng, "model.layers.2.self_attn.v_proj", 128, 128, 8, 2));
    w.add_matrix(make_matrix(rng, "model.layers.2.self_attn.o_proj", 128, 128, 8, 2));
    DenseInput mixed;
    mixed.name = "model.layers.2.self_attn.k_proj.weight";
    mixed.dtype = "F16";
    mixed.rows = 128;
    mixed.cols = 128;
    mixed.shape = {128, 128};
    mixed.bytes.assign(128 * 128 * 2, 0x11);
    w.add_dense(mixed);

    // Layer 4: format-valid half-step role that the integer-K wiring must refuse.
    w.add_matrix(make_matrix(rng, "model.layers.4.self_attn.q_proj", 128, 128, 3, 2));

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
    if (!f) {
        err = "cannot open " + path;
        return false;
    }
    f.seekg(0, std::ios::end);
    const std::streamoff end = f.tellg();
    if (end < 0 || off > (uint64_t) end || bytes > (uint64_t) end - off) {
        err = "range past EOF";
        return false;
    }
    out.resize((size_t) bytes);
    f.seekg((std::streamoff) off, std::ios::beg);
    f.read(reinterpret_cast<char*>(out.data()), (std::streamsize) bytes);
    if (!f || (uint64_t) f.gcount() != bytes) {
        out.clear();
        err = "short read";
        return false;
    }
    return true;
}

// ------------------------------------------------------------------------------------------------
// Independent CPU reference decoder (docs/EXL3_PACK_FORMAT.md §3.3-§3.5); does not call pack decode helpers.

float ref_codebook(int cb, uint16_t state) {
    if (cb == 2) {
        const uint32_t prod = (uint32_t) state * 0x83DCD12Du;
        const uint32_t bsum = (prod & 0xffu) + ((prod >> 8) & 0xffu) + ((prod >> 16) & 0xffu) +
                              ((prod >> 24) & 0xffu);
        const uint16_t h_bits = (uint16_t) (0x6400u + bsum);
        const double h = strata::kernels::f32_from_f16(h_bits);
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

// ------------------------------------------------------------------------------------------------
// Fake engine callbacks: host reference dequant (counted) + scalar FP16 GEMM with captured geometry.

struct EngineCtx {
    const strata::exl3load::Exl3Pack* pack = nullptr;
    const DenseLayerBinding* binding = nullptr;
    std::vector<uint8_t> blob_cache;
    std::string blob_name;
    int64_t resolve_calls = 0;
    int64_t dequant_calls = 0;
    int64_t gemm_calls = 0;
    int64_t last_T = 0, last_N = 0, last_K = 0;
    bool fail_resolve = false;
    bool fail_dequant = false;
};

bool engine_resolve(void* raw, const char* name, const uint8_t** blob, uint64_t* bytes) {
    auto* c = static_cast<EngineCtx*>(raw);
    if (!c || !name || !blob || !bytes) return false;
    ++c->resolve_calls;
    if (c->fail_resolve || !c->pack) return false;
    DenseDequantLayout lay;
    std::string err;
    if (!resolve_dense_exl3_matrix_from_pack(*c->pack, name, lay, err)) return false;
    if (c->blob_name != name) {
        if (!read_pack_range(c->pack->pack_path, lay.blob_offset, lay.blob_bytes, c->blob_cache, err)) return false;
        c->blob_name = name;
    }
    *blob = c->blob_cache.data();
    *bytes = c->blob_cache.size();
    return true;
}

bool engine_dequant(void* raw, const uint8_t* blob, const DenseDequantLayout& lay, uint16_t* w16, void*) {
    auto* c = static_cast<EngineCtx*>(raw);
    if (!c || c->fail_dequant || !blob || !w16) return false;
    ++c->dequant_calls;
    std::string err;
    return dequant_dense_exl3_matrix_cpu(blob, lay.blob_bytes, lay, w16, err);
}

bool engine_gemm(void* raw, const uint16_t* x, const uint16_t* w, float* y, int64_t T, int64_t N, int64_t K,
                 void*) {
    auto* c = static_cast<EngineCtx*>(raw);
    if (!c || !x || !w || !y || T <= 0 || N <= 0 || K <= 0) return false;
    ++c->gemm_calls;
    c->last_T = T;
    c->last_N = N;
    c->last_K = K;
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

bool engine_layer_is_exl3(void* raw, int64_t layer) {
    auto* c = static_cast<EngineCtx*>(raw);
    return c && c->binding && c->binding->layer == layer;
}

struct HostFixture {
    strata::exl3load::Exl3Pack pack;
    DenseLayerBinding layer0;
    EngineCtx ctx;
    Exl3DensePrefillHost host;
    Exl3EngineOps ops;
};

bool load_fixture(const std::string& path, HostFixture& hf, std::string& err) {
    if (!write_fixture_pack(path, err)) return false;
    if (!strata::exl3load::load_exl3_pack(path, hf.pack, err)) return false;
    DenseProjectionGeometry geom{128, 256, 128, 256};
    bool is_exl3 = false;
    if (!resolve_dense_layer_binding(hf.pack, 0, geom, hf.layer0, &is_exl3, err)) return false;
    if (!is_exl3) {
        err = "layer 0 was not classified as EXL3 dense";
        return false;
    }
    hf.ctx.pack = &hf.pack;
    hf.ctx.binding = &hf.layer0;
    hf.host.ctx = &hf.ctx;
    hf.host.layers = &hf.layer0;
    hf.host.n_layers = 1;
    hf.host.layer_is_exl3_dense = &engine_layer_is_exl3;
    hf.host.resolve_dense = &engine_resolve;
    hf.host.dequant_dense_f16 = &engine_dequant;
    hf.ops.ctx = &hf.ctx;
    hf.ops.gemm_f16 = &engine_gemm;
    return true;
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
        {DenseProjectionRole::MlpGate, "model.layers.0.feed_forward.w1", 128, 256, 8, 2},
        {DenseProjectionRole::MlpUp, "model.layers.0.feed_forward.w3", 128, 256, 16, 1},
        {DenseProjectionRole::MlpDown, "model.layers.0.feed_forward.w2", 256, 128, 2, 2},
    };
    return specs;
}

void test_layer_binding_and_positive_dispatch(const strata::exl3load::Exl3Pack& pack,
                                              HostFixture& hf) {
    std::string err;
    check(hf.layer0.present[(size_t) DenseProjectionRole::AttnQ] &&
              hf.layer0.present[(size_t) DenseProjectionRole::AttnK] &&
              hf.layer0.present[(size_t) DenseProjectionRole::AttnV] &&
              hf.layer0.present[(size_t) DenseProjectionRole::AttnO] &&
              hf.layer0.present[(size_t) DenseProjectionRole::MlpGate] &&
              hf.layer0.present[(size_t) DenseProjectionRole::MlpUp] &&
              hf.layer0.present[(size_t) DenseProjectionRole::MlpDown],
          "layer 0 binding resolves all 7 dense projection roles");
    check(hf.layer0.geometry.n_embd == 128 && hf.layer0.geometry.q_dim == 256 &&
              hf.layer0.geometry.kv_dim == 128 && hf.layer0.geometry.n_ff == 256,
          "layer 0 binding preserves caller geometry");

    const int64_t T = 4;
    for (const auto& rs : role_specs()) {
        const size_t ridx = (size_t) rs.role;
        const DenseDequantLayout& lay = hf.layer0.layouts[ridx];
        check(hf.layer0.present[ridx] && lay.name == rs.name && lay.matrix.shape.k == rs.k &&
                  lay.matrix.shape.n == rs.n && lay.matrix.shape.K == rs.k2 / 2 && lay.matrix.shape.cb == rs.cb,
              std::string("role ") + dense_projection_role_name(rs.role) + " layout geometry/name match");

        std::vector<uint8_t> blob;
        check(read_pack_range(pack.pack_path, lay.blob_offset, lay.blob_bytes, blob, err),
              std::string("read blob for ") + rs.name + " [" + err + "]");
        const std::vector<float> ref_w = ref_decode_weight(blob, rs.k, rs.n, rs.k2, rs.cb);

        std::vector<uint16_t> x((size_t) T * (size_t) rs.k);
        for (int64_t i = 0; i < T * rs.k; ++i) {
            x[(size_t) i] = strata::kernels::f16_from_f32(0.2f * std::sin((float) i * 0.31f + 0.7f));
        }
        std::vector<uint16_t> w16((size_t) rs.n * (size_t) rs.k);
        std::vector<float> y((size_t) T * (size_t) rs.n);
        EngineCtx ctx;
        ctx.pack = &pack;
        ctx.binding = &hf.layer0;
        Exl3DensePrefillHost host = hf.host;
        host.ctx = &ctx;
        Exl3EngineOps ops;
        ops.ctx = &ctx;
        ops.gemm_f16 = &engine_gemm;

        DenseProjectionRun run;
        run.layer = 0;
        run.role = rs.role;
        run.binding = &hf.layer0;
        run.rows = T;
        run.x = x.data();
        run.w16 = w16.data();
        run.w_capacity_bytes = w16.size() * 2u;
        run.y = y.data();
        DenseRunStats st;
        err.clear();
        check(dispatch_dense_projection(run, host, ops, &st, err),
              std::string("dispatch ") + rs.name + " [" + err + "]");
        check(st.dequant_calls == 1 && st.gemm_calls == 1 && st.rows == T &&
                  st.blob_bytes == (int64_t) lay.blob_bytes,
              std::string("dispatch dequant-once + 1 GEMM + T rows for ") + rs.name);
        check(ctx.resolve_calls == 1 && ctx.dequant_calls == 1 && ctx.gemm_calls == 1 && ctx.last_T == T &&
                  ctx.last_N == rs.n && ctx.last_K == rs.k,
              std::string("hook counts 1/1/1 + GEMM geometry T,N,K for ") + rs.name);
        check(!strata::prefill::exl3::plan_dense_exl3_dequant(lay, w16.size() * 2u - 2u).eligible,
              std::string("one-element-short scratch refused for ") + rs.name);

        // Dequant parity vs independent reference (FP16 engine row layout [n][k]).
        double max_abs = 0.0, max_diff = 0.0;
        for (int i = 0; i < rs.k; ++i) {
            for (int j = 0; j < rs.n; ++j) {
                const double got = strata::kernels::f32_from_f16(w16[(size_t) j * (size_t) rs.k + (size_t) i]);
                const double ref = (double) ref_w[(size_t) i * (size_t) rs.n + (size_t) j];
                max_abs = std::max(max_abs, std::fabs(ref));
                max_diff = std::max(max_diff, std::fabs(got - ref));
            }
        }
        const double deq_rel = max_diff / std::max(max_abs, 1e-12);
        std::printf("  dense %s (%dx%d K=%d cb=%d) dequant max_rel=%.3e\n", rs.name, rs.k, rs.n, rs.k2 / 2,
                    rs.cb, deq_rel);
        check(deq_rel <= 1e-3, std::string("dequant parity <=1e-3 for ") + rs.name);

        // GEMM parity vs independent reference.
        double g_abs = 0.0, g_diff = 0.0;
        for (int64_t t = 0; t < T; ++t) {
            for (int j = 0; j < rs.n; ++j) {
                double acc = 0.0;
                for (int i = 0; i < rs.k; ++i) {
                    acc += (double) strata::kernels::f32_from_f16(x[(size_t) t * (size_t) rs.k + (size_t) i]) *
                           (double) ref_w[(size_t) i * (size_t) rs.n + (size_t) j];
                }
                g_abs = std::max(g_abs, std::fabs(acc));
                g_diff = std::max(g_diff, std::fabs((double) y[(size_t) t * (size_t) rs.n + (size_t) j] - acc));
            }
        }
        const double gemm_rel = g_diff / std::max(g_abs, 1e-12);
        std::printf("  dense %s gemm max_rel=%.3e\n", rs.name, gemm_rel);
        check(gemm_rel <= 2e-2, std::string("GEMM parity <=2e-2 for ") + rs.name);

        // Direct dispatch path output bitwise equal (same host hooks, independent scratch/output).
        std::vector<uint16_t> w16b((size_t) rs.n * (size_t) rs.k);
        std::vector<float> yb((size_t) T * (size_t) rs.n);
        EngineCtx ctx2;
        ctx2.pack = &pack;
        ctx2.binding = &hf.layer0;
        Exl3DensePrefillHost host2 = host;
        host2.ctx = &ctx2;
        Exl3EngineOps ops2 = ops;
        ops2.ctx = &ctx2;
        DenseProjectionRun run2 = run;
        run2.w16 = w16b.data();
        run2.y = yb.data();
        DenseRunStats st2;
        check(dispatch_dense_projection(run2, host2, ops2, &st2, err),
              std::string("second dispatch ") + rs.name + " [" + err + "]");
        check(std::memcmp(w16b.data(), w16.data(), w16.size() * 2u) == 0 &&
                  std::memcmp(yb.data(), y.data(), y.size() * sizeof(float)) == 0,
              std::string("repeat dispatch bitwise equal for ") + rs.name);
    }
}

void test_dispatch_negctls_runtime(const strata::exl3load::Exl3Pack& pack, HostFixture& hf,
                                   const std::string& fixture_path) {
    std::string err;
    const DenseProjectionGeometry geom{128, 256, 128, 256};

    // Non-EXL3 raw dense layer 1: default-off + raw dense bytes bit-identical unchanged.
    {
        DenseLayerBinding b1;
        bool is_exl3 = true;
        check(resolve_dense_layer_binding(pack, 1, geom, b1, &is_exl3, err) && !is_exl3 && b1.layer == 1,
              "raw-dense-only layer 1 is default-off (is_exl3=false) [" + err + "]");
        bool any_present = false;
        for (bool p : b1.present) any_present = any_present || p;
        check(!any_present, "non-EXL3 layer binding is empty");

        strata::exl3pack::PackReader reader;
        check(reader.open(pack.pack_path, err), "PackReader opens fixture [" + err + "]");
        const strata::exl3pack::DenseDesc* rd = nullptr;
        for (const auto& d : reader.dense_tensors()) {
            if (d.name == kRawDenseName) rd = &d;
        }
        std::vector<uint8_t> raw_bytes;
        check(rd != nullptr && reader.read_dense(*rd, raw_bytes, err),
              "raw dense tensor still reads through existing path [" + err + "]");
        bool raw_ok = raw_bytes.size() == 256 * 128 * 2;
        for (size_t i = 0; raw_ok && i < raw_bytes.size(); ++i) {
            if (raw_bytes[i] != (uint8_t) ((i * 53u + 7u) & 0xffu)) raw_ok = false;
        }
        check(raw_ok, "raw dense tensor bytes bit-identical/unchanged");
        DenseDequantLayout lay;
        check(!resolve_dense_projection_binding(pack, kRawDenseName, DenseProjectionRole::AttnQ, geom, lay, err) &&
                  err.find("raw") != std::string::npos,
              "raw dense name refused by EXL3 dense projection binding [" + err + "]");
    }

    // Mixed layer 2 (EXL3 matrices + raw dense k_proj.weight) refused.
    {
        DenseLayerBinding b2;
        bool is_exl3 = false;
        err.clear();
        check(!resolve_dense_layer_binding(pack, 2, geom, b2, &is_exl3, err) &&
                  err.find("mixed") != std::string::npos,
              "mixed EXL3+raw-dense layer refused fail-closed [" + err + "]");
    }

    // Wrong geometry refused.
    {
        DenseDequantLayout lay;
        err.clear();
        check(!resolve_dense_projection_binding(pack, "model.layers.0.self_attn.q_proj",
                                                DenseProjectionRole::AttnQ, DenseProjectionGeometry{128, 128, 128, 256},
                                                lay, err) &&
                  err.find("geometry") != std::string::npos,
              "projection geometry mismatch refused fail-closed [" + err + "]");
        DenseDequantLayout lay2;
        err.clear();
        check(!resolve_dense_projection_binding(pack, "model.layers.0.self_attn.k_proj",
                                                DenseProjectionRole::AttnK, DenseProjectionGeometry{128, 256, 256, 256},
                                                lay2, err) &&
                  err.find("geometry") != std::string::npos,
              "role/descriptor geometry mismatch refused fail-closed [" + err + "]");
    }

    // Half-step matrix role refused.
    {
        DenseLayerBinding b4;
        bool is_exl3 = false;
        err.clear();
        check(!resolve_dense_layer_binding(pack, 4, DenseProjectionGeometry{128, 128, 128, 128}, b4, &is_exl3,
                                           err) &&
                  (err.find("half-step") != std::string::npos || err.find("missing") != std::string::npos),
              "half-step dense EXL3 role refused fail-closed [" + err + "]");
        DenseDequantLayout lay;
        err.clear();
        check(!resolve_dense_projection_binding(pack, "model.layers.4.self_attn.q_proj",
                                                DenseProjectionRole::AttnQ, DenseProjectionGeometry{128, 128, 128, 128},
                                                lay, err) &&
                  err.find("half-step") != std::string::npos,
              "half-step dense projection refused by binding [" + err + "]");
    }

    // Partial family (remove o_proj) refused.
    {
        strata::exl3load::Exl3Pack p = pack;
        p.matrices.erase(std::remove_if(p.matrices.begin(), p.matrices.end(), [](const auto& m) {
                             return m.name == "model.layers.0.self_attn.o_proj";
                         }),
                         p.matrices.end());
        DenseLayerBinding b;
        bool is_exl3 = false;
        err.clear();
        check(!resolve_dense_layer_binding(p, 0, geom, b, &is_exl3, err) &&
                  err.find("missing") != std::string::npos && err.find("attn_o") != std::string::npos,
              "partial dense EXL3 family refused fail-closed [" + err + "]");
    }

    // Duplicate role alias refused ambiguous.
    {
        strata::exl3load::Exl3Pack p = pack;
        strata::exl3load::Exl3MatrixDesc alias;
        for (const auto& m : pack.matrices) {
            if (m.name == "model.layers.0.feed_forward.w1") {
                alias = m;
                break;
            }
        }
        alias.name = "model.layers.0.mlp.gate_proj";
        p.matrices.push_back(alias);
        DenseLayerBinding b;
        bool is_exl3 = false;
        err.clear();
        check(!resolve_dense_layer_binding(p, 0, geom, b, &is_exl3, err) &&
                  err.find("multiple") != std::string::npos,
              "duplicate role aliases refused ambiguous [" + err + "]");
    }

    // Overlapping matrix blob spans across two roles refused ambiguous.
    {
        strata::exl3load::Exl3Pack p = pack;
        uint64_t qoff = 0;
        for (const auto& m : p.matrices) {
            if (m.name == "model.layers.0.self_attn.q_proj") qoff = m.blob_offset;
        }
        for (auto& m : p.matrices) {
            if (m.name == "model.layers.0.self_attn.k_proj") m.blob_offset = qoff;
        }
        DenseLayerBinding b;
        bool is_exl3 = false;
        err.clear();
        check(!resolve_dense_layer_binding(p, 0, geom, b, &is_exl3, err) &&
                  err.find("overlapping") != std::string::npos,
              "overlapping matrix blob spans refused ambiguous [" + err + "]");
    }

    // Matrix bias refused fail-closed.
    {
        strata::exl3load::Exl3Pack p = pack;
        for (auto& m : p.matrices) {
            if (m.name == "model.layers.0.self_attn.q_proj") {
                m.bias_offset = 128;
                m.bias_bytes = 512;
            }
        }
        DenseLayerBinding b;
        bool is_exl3 = false;
        err.clear();
        check(!resolve_dense_layer_binding(p, 0, geom, b, &is_exl3, err) &&
                  err.find("bias") != std::string::npos,
              "biased dense EXL3 projection refused fail-closed [" + err + "]");
    }

    // Duplicate exact matrix name refused.
    {
        strata::exl3load::Exl3Pack p = pack;
        strata::exl3load::Exl3MatrixDesc dup;
        for (const auto& m : pack.matrices) {
            if (m.name == "model.layers.0.self_attn.q_proj") dup = m;
        }
        p.matrices.push_back(dup);
        DenseLayerBinding b;
        bool is_exl3 = false;
        err.clear();
        check(!resolve_dense_layer_binding(p, 0, geom, b, &is_exl3, err),
              "duplicate exact matrix name refused fail-closed [" + err + "]");
    }

    // Legacy directory schema refused.
    {
        strata::exl3load::Exl3Pack p = pack;
        p.schema = strata::exl3load::Exl3PackSchema::LegacyDirectoryV1;
        DenseLayerBinding b;
        bool is_exl3 = false;
        err.clear();
        check(!resolve_dense_layer_binding(p, 0, geom, b, &is_exl3, err) &&
                  err.find("legacy") != std::string::npos,
              "legacy directory schema refused for dense wiring [" + err + "]");
    }

    // Host hook validation and dispatch fail-closed checks.
    {
        Exl3DensePrefillHost h = hf.host;
        h.resolve_dense = nullptr;
        err.clear();
        check(!validate_dense_prefill_host(h, err) && err.find("hook") != std::string::npos,
              "missing resolve hook refused [" + err + "]");
        h = hf.host;
        h.n_layers = 1;
        h.layers = nullptr;
        err.clear();
        check(!validate_dense_prefill_host(h, err), "null layers with n_layers>0 refused");
    }

    // Scheduled blob path: bypass host resolve, dequant-once; short scheduled blob refused.
    {
        const RoleSpec& rs = role_specs()[0];
        const DenseDequantLayout& lay = hf.layer0.layouts[(size_t) rs.role];
        std::vector<uint8_t> blob;
        check(read_pack_range(pack.pack_path, lay.blob_offset, lay.blob_bytes, blob, err),
              "read blob for scheduled path [" + err + "]");
        const int64_t T = 2;
        std::vector<uint16_t> x((size_t) T * (size_t) rs.k, 0x3c00);
        std::vector<uint16_t> w16((size_t) rs.n * (size_t) rs.k);
        std::vector<float> y((size_t) T * (size_t) rs.n);
        EngineCtx ctx;
        ctx.pack = &pack;
        ctx.binding = &hf.layer0;
        ctx.fail_resolve = true;   // scheduled blob must bypass the host resolver entirely
        Exl3DensePrefillHost host = hf.host;
        host.ctx = &ctx;
        Exl3EngineOps ops;
        ops.ctx = &ctx;
        ops.gemm_f16 = &engine_gemm;
        DenseProjectionRun run;
        run.layer = 0;
        run.role = rs.role;
        run.binding = &hf.layer0;
        run.rows = T;
        run.x = x.data();
        run.w16 = w16.data();
        run.w_capacity_bytes = w16.size() * 2u;
        run.y = y.data();
        run.scheduled_blob = blob.data();
        run.scheduled_blob_bytes = blob.size();
        DenseRunStats st;
        err.clear();
        check(dispatch_dense_projection(run, host, ops, &st, err) && st.dequant_calls == 1 &&
                  st.gemm_calls == 1 && ctx.resolve_calls == 0 && ctx.dequant_calls == 1 && ctx.gemm_calls == 1,
              "scheduled blob bypasses host resolve and dequantizes once [" + err + "]");

        ctx.resolve_calls = 0;
        ctx.dequant_calls = 0;
        ctx.gemm_calls = 0;
        run.scheduled_blob_bytes = lay.blob_bytes - 1;
        err.clear();
        check(!dispatch_dense_projection(run, host, ops, &st, err) &&
                  err.find("scheduled blob") != std::string::npos,
              "short scheduled blob refused fail-closed [" + err + "]");
    }

    // Zero rows: validates config and does no resolve/dequant/GEMM.
    {
        const RoleSpec& rs = role_specs()[1];
        EngineCtx ctx;
        ctx.pack = &pack;
        ctx.binding = &hf.layer0;
        Exl3DensePrefillHost host = hf.host;
        host.ctx = &ctx;
        Exl3EngineOps ops;
        ops.ctx = &ctx;
        ops.gemm_f16 = &engine_gemm;
        std::vector<uint16_t> w16(1), x(1);
        std::vector<float> y(1);
        DenseProjectionRun run;
        run.layer = 0;
        run.role = rs.role;
        run.binding = &hf.layer0;
        run.rows = 0;
        run.x = x.data();
        run.w16 = w16.data();
        run.w_capacity_bytes = hf.layer0.layouts[(size_t) rs.role].matrix.shape.k *
                               hf.layer0.layouts[(size_t) rs.role].matrix.shape.n * 2u;
        run.y = y.data();
        DenseRunStats st;
        err.clear();
        check(dispatch_dense_projection(run, host, ops, &st, err) && st.dequant_calls == 0 && st.gemm_calls == 0 &&
                  ctx.resolve_calls == 0 && ctx.dequant_calls == 0 && ctx.gemm_calls == 0,
              "zero rows does no resolve/dequant/GEMM [" + err + "]");
    }

    // Missing role / missing GEMM callback / null buffers / short scratch / mismatched binding.
    {
        EngineCtx ctx;
        ctx.pack = &pack;
        ctx.binding = &hf.layer0;
        Exl3DensePrefillHost host = hf.host;
        host.ctx = &ctx;
        Exl3EngineOps ops;
        ops.ctx = &ctx;
        ops.gemm_f16 = &engine_gemm;
        const RoleSpec& rs = role_specs()[0];
        std::vector<uint16_t> x((size_t) rs.k), w16((size_t) rs.n * (size_t) rs.k);
        std::vector<float> y((size_t) rs.n);
        DenseProjectionRun run;
        run.layer = 0;
        run.role = rs.role;
        run.binding = &hf.layer0;
        run.rows = 1;
        run.x = x.data();
        run.w16 = w16.data();
        run.w_capacity_bytes = w16.size() * 2u;
        run.y = y.data();
        DenseRunStats st;
        Exl3EngineOps no_gemm = ops;
        no_gemm.gemm_f16 = nullptr;
        err.clear();
        check(!dispatch_dense_projection(run, host, no_gemm, &st, err), "missing GEMM callback refused");
        DenseLayerBinding no_moe = hf.layer0;
        no_moe.present[(size_t) DenseProjectionRole::MlpDown] = false;
        Exl3DensePrefillHost host_bad = host;
        host_bad.layers = &no_moe;
        DenseProjectionRun missing = run;
        missing.role = DenseProjectionRole::MlpDown;
        missing.binding = &no_moe;
        err.clear();
        check(!dispatch_dense_projection(missing, host_bad, ops, &st, err) &&
                  err.find("no binding") != std::string::npos,
              "missing role binding refused [" + err + "]");
        DenseLayerBinding other = hf.layer0;
        other.layer = 99;
        DenseProjectionRun mismatch = run;
        mismatch.binding = &other;
        err.clear();
        check(!dispatch_dense_projection(mismatch, host, ops, &st, err) &&
                  err.find("does not match") != std::string::npos,
              "mismatched run binding refused [" + err + "]");
        DenseProjectionRun short_scratch = run;
        short_scratch.w_capacity_bytes = w16.size() * 2u - 2u;
        err.clear();
        check(!dispatch_dense_projection(short_scratch, host, ops, &st, err) &&
                  err.find("scratch too small") != std::string::npos,
              "short FP16 scratch refused [" + err + "]");
        DenseProjectionRun null_x = run;
        null_x.x = nullptr;
        err.clear();
        check(!dispatch_dense_projection(null_x, host, ops, &st, err), "null x refused");
        DenseProjectionRun non_exl3 = run;
        non_exl3.layer = 1;
        err.clear();
        check(!dispatch_dense_projection(non_exl3, host, ops, &st, err),
              "non-EXL3 layer refused by dense dispatch seam");

        // Resolve layer default-off when host says false.
        const DenseLayerBinding* found = &hf.layer0;
        bool is_exl3 = true;
        Exl3DensePrefillHost off = host;
        off.layer_is_exl3_dense = [](void*, int64_t) { return false; };
        err.clear();
        check(resolve_dense_prefill_layer(off, 1, &found, &is_exl3, err) && !is_exl3 && found == nullptr,
              "resolve_dense_prefill_layer returns default-off for non-EXL3 layer [" + err + "]");
    }

    (void) fixture_path;
}

}  // namespace

int main() {
    const std::string path = tmp_path("dense_wiring.exl3pack");
    std::string err;
    HostFixture hf;
    check(load_fixture(path, hf, err), "dense wiring fixture loads + resolves layer 0 [" + err + "]");
    test_layer_binding_and_positive_dispatch(hf.pack, hf);
    test_dispatch_negctls_runtime(hf.pack, hf, path);
    std::printf("exl3_dense_wiring_test: %d checks, %d failed\n", g_checks, g_fails);
    std::error_code ec;
    std::filesystem::remove(path, ec);
    return g_fails == 0 ? 0 : 1;
}
