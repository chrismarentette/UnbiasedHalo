// tests/prefill/exl3_dense_dispatch_test.cpp - host-only tests + planted negctls for the dense EXL3 matrix
// dispatch seam (card d5f825).  No GPU, no model/weights: builds a deterministic canonical UHX3PACK fixture,
// loads it through the merged loader, resolves dense non-expert EXL3 matrices by name, checks fail-closed
// validation, dequantizes each matrix to the FP16 engine row layout, and compares against an independent CPU
// reference implementation written directly from docs/EXL3_PACK_FORMAT.md §3.5.
#include "strata/exl3_loader.hpp"
#include "strata/exl3_pack.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/prefill/exl3_dense_dispatch.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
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
                   ("exl3-dense-dispatch-test-" + std::to_string((long long) getpid()) + "-" + name);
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

struct PositiveSpec {
    const char* name;
    int k, n, k2, cb;
};

const std::vector<PositiveSpec>& positive_specs() {
    static const std::vector<PositiveSpec> specs = {
        {"model.layers.0.self_attn.q_proj.weight", 256, 256, 8, 2},   // K=4 mul1 256x256
        {"model.layers.0.self_attn.k_proj.weight", 256, 512, 8, 2},   // K=4 mul1 rectangular 256x512
        {"model.layers.0.self_attn.v_proj.weight", 128, 256, 6, 0},   // K=3 3inst
        {"model.layers.0.self_attn.o_proj.weight", 256, 128, 4, 1},   // K=2 mcg
        {"model.layers.0.mlp.gate_proj.weight", 128, 128, 2, 2},      // K=1 mul1
        {"model.layers.0.mlp.up_proj.weight", 128, 128, 16, 1},       // K=8 mcg
    };
    return specs;
}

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

bool write_dense_pack(const std::string& path, std::string& err) {
    using namespace strata::exl3pack;
    try {
        const std::filesystem::path p(path);
        if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path());
    } catch (const std::exception& e) {
        err = std::string("fixture mkdir: ") + e.what();
        return false;
    }
    const std::string cfg =
        "{\"model_type\":\"lfm3\",\"hidden_size\":128,\"intermediate_size\":128,\"num_hidden_layers\":1,"
        "\"num_attention_heads\":2,\"vocab_size\":256,\"norm_eps\":1e-05,\"layer_types\":[\"conv\"],"
        "\"tie_word_embeddings\":false}";
    PackWriter w;
    w.set_model_config_json(cfg);
    w.set_source_json("{\"tool\":\"exl3_dense_dispatch_fixture\",\"synthetic\":true}");

    Rng rng(0x51f00d5eed1234abull);
    for (const auto& s : positive_specs()) {
        w.add_matrix(make_matrix(rng, s.name, s.k, s.n, s.k2, s.cb));
    }
    // Format-valid half-step matrix (k2=3, mul1 only) that the dense dispatch seam must refuse fail-closed.
    w.add_matrix(make_matrix(rng, "model.layers.0.half_step.proj.weight", 128, 128, 3, 2));

    DenseInput d;
    d.name = "model.layers.0.raw_dense_probe.weight";
    d.dtype = "F16";
    d.rows = 8;
    d.cols = 16;
    d.shape = {8, 16};
    d.bytes.resize(8 * 16 * 2);
    for (size_t i = 0; i < d.bytes.size(); ++i) d.bytes[i] = (uint8_t) ((i * 53u + 7u) & 0xffu);
    w.add_dense(d);

    AuxFileInput tok;
    tok.name = "tokenizer.json";
    const std::string tok_json = "{\"model\":{\"type\":\"BPE\"},\"added_tokens\":[]}";
    tok.bytes.assign(tok_json.begin(), tok_json.end());
    w.add_aux_file(tok);
    return w.write(path, err);
}

// ------------------------------------------------------------------------------------------------
// Independent CPU reference decoder (written directly from docs/EXL3_PACK_FORMAT.md §3.3-§3.5).
// Intentionally does not call strata::exl3pack decode helpers; only the shared fp16 bit conversion is used.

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

    const int K = k2 / 2;   // reference only decodes integer K matrices here
    const int kt = k / 16, nt = n / 16;
    const int words16 = 8 * k2;
    const int words32 = 4 * k2;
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
    // W = diag(suh) Hk inner Hn diag(svh): left H per 128-row block -> *suh -> right H -> *svh.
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

void test_positive_dense_path(const strata::exl3load::Exl3Pack& pack) {
    strata::exl3pack::PackReader reader;
    std::string err;
    check(reader.open(pack.pack_path, err), "exl3_pack reader opens fixture [" + err + "]");

    for (const auto& spec : positive_specs()) {
        const std::string name = spec.name;
        DenseDequantLayout lay;
        check(resolve_dense_exl3_matrix_from_pack(pack, name, lay, err),
              "resolve dense EXL3 matrix '" + name + "' [" + err + "]");
        check(lay.name == name && lay.matrix.shape.k == spec.k && lay.matrix.shape.n == spec.n &&
                  lay.matrix.shape.K == spec.k2 / 2 && lay.matrix.shape.cb == spec.cb,
              "layout geometry/cb/K match descriptor for '" + name + "'");
        const uint64_t want_bytes = strata::exl3load::exl3_canonical_matrix_bytes(
            (uint64_t) spec.k, (uint64_t) spec.n, (uint64_t) spec.k2);
        check(lay.blob_bytes == want_bytes && lay.matrix.bytes == want_bytes,
              "layout blob_bytes match canonical matrix size for '" + name + "'");

        const uint64_t fp16_bytes = 2u * (uint64_t) spec.k * (uint64_t) spec.n;
        const DenseDequantPlan plan = plan_dense_exl3_dequant(lay, fp16_bytes);
        check(plan.eligible && plan.w_bytes == fp16_bytes && plan.w_elems == fp16_bytes / 2,
              "dequant plan eligible with exact FP16 row-layout capacity for '" + name + "'");
        const DenseDequantPlan plan_short = plan_dense_exl3_dequant(lay, fp16_bytes - 2);
        check(!plan_short.eligible && plan_short.reason.find("scratch too small") != std::string::npos,
              "dequant plan refuses one-element-short scratch for '" + name + "'");

        const auto* md = reader.find_matrix(name);
        std::vector<uint8_t> blob;
        check(md != nullptr && reader.read_matrix_blob(*md, blob, err),
              "independent PackReader reads matrix blob for '" + name + "' [" + err + "]");
        check(blob.size() == want_bytes, "blob byte count matches canonical size for '" + name + "'");

        const std::vector<float> ref_w = ref_decode_weight(blob, spec.k, spec.n, spec.k2, spec.cb);
        std::vector<uint16_t> w16_ref((size_t) spec.n * (size_t) spec.k);
        err.clear();
        check(dequant_dense_exl3_matrix_cpu(blob.data(), blob.size(), lay, w16_ref.data(), err),
              "CPU reference dequant succeeds for '" + name + "' [" + err + "]");
        double max_abs = 0.0, max_diff = 0.0;
        for (int i = 0; i < spec.k; ++i) {
            for (int j = 0; j < spec.n; ++j) {
                const double got = strata::kernels::f32_from_f16(w16_ref[(size_t) j * (size_t) spec.k + (size_t) i]);
                const double ref = (double) ref_w[(size_t) i * (size_t) spec.n + (size_t) j];
                max_abs = std::max(max_abs, std::fabs(ref));
                max_diff = std::max(max_diff, std::fabs(got - ref));
            }
        }
        const double max_rel = max_diff / std::max(max_abs, 1e-12);
        std::printf("  dense %s (%dx%d K=%d cb=%d) dequant max_rel=%.3e\n", name.c_str(), spec.k, spec.n,
                    spec.k2 / 2, spec.cb, max_rel);
        check(max_rel <= 1e-3, "dequant matches independent reference within max_rel<=1e-3 for '" + name + "'");

        // Host hook path: resolve -> dequantize W ONCE -> existing FP16 GEMM hook, T=4 rows.
        HostDenseCtx ctx;
        ctx.pack = &pack;
        Exl3DenseHooks hooks = make_host_dense_hooks(&ctx);
        const int64_t T = 4;
        std::vector<uint16_t> x((size_t) T * (size_t) spec.k);
        for (int64_t i = 0; i < T * spec.k; ++i) {
            const float v = 0.2f * std::sin((float) i * 0.31f + 0.7f);
            x[(size_t) i] = strata::kernels::f16_from_f32(v);
        }
        std::vector<uint16_t> w16((size_t) spec.n * (size_t) spec.k);
        std::vector<float> y((size_t) T * (size_t) spec.n);
        DensePromptRun run;
        run.name = name.c_str();
        run.layout = &lay;
        run.k = spec.k;
        run.n = spec.n;
        run.x = x.data();
        run.rows = T;
        run.w16 = w16.data();
        run.w_capacity_bytes = w16.size() * 2u;
        run.y = y.data();
        DenseRunStats st;
        err.clear();
        check(run_dense_exl3_matrix(run, hooks, st, &err),
              "dense run succeeds with host hooks for '" + name + "' [" + err + "]");
        check(st.dequant_calls == 1 && st.gemm_calls == 1 && st.rows == T &&
                  st.blob_bytes == (int64_t) lay.blob_bytes,
              "dense run stats: dequantize-once + 1 GEMM + T rows for '" + name + "'");
        check(ctx.resolve_calls == 1 && ctx.dequant_calls == 1 && ctx.gemm_calls == 1,
              "dense hook call counts 1/1/1 for '" + name + "'");
        check(std::memcmp(w16.data(), w16_ref.data(), w16_ref.size() * sizeof(uint16_t)) == 0,
              "run scratch matches CPU reference FP16 row layout for '" + name + "'");

        double gemm_abs = 0.0, gemm_diff = 0.0;
        for (int64_t t = 0; t < T; ++t) {
            for (int j = 0; j < spec.n; ++j) {
                double acc = 0.0;
                for (int i = 0; i < spec.k; ++i) {
                    acc += (double) strata::kernels::f32_from_f16(x[(size_t) t * (size_t) spec.k + (size_t) i]) *
                           (double) ref_w[(size_t) i * (size_t) spec.n + (size_t) j];
                }
                gemm_abs = std::max(gemm_abs, std::fabs(acc));
                gemm_diff = std::max(gemm_diff, std::fabs((double) y[(size_t) t * (size_t) spec.n + (size_t) j] - acc));
            }
        }
        const double gemm_rel = gemm_diff / std::max(gemm_abs, 1e-12);
        std::printf("  dense %s gemm max_rel=%.3e\n", name.c_str(), gemm_rel);
        check(gemm_rel <= 2e-2, "dense FP16 GEMM output matches independent reference for '" + name + "'");

        // Engine FP16 GEMM hook adapter (Exl3EngineOps) produces the same result.
        HostDenseCtx actx;
        actx.pack = &pack;
        Exl3DenseEngineAdapter adapter;
        adapter.dense_ctx = &actx;
        adapter.dense_hooks = make_host_dense_hooks(&actx);
        adapter.gemm_ops.ctx = &actx;
        adapter.gemm_ops.gemm_f16 = adapter.dense_hooks.gemm_f16;
        Exl3DenseHooks ahooks = make_exl3_dense_engine_hooks(&adapter);
        std::vector<uint16_t> w16b((size_t) spec.n * (size_t) spec.k);
        std::vector<float> yb((size_t) T * (size_t) spec.n);
        DensePromptRun arun = run;
        arun.w16 = w16b.data();
        arun.y = yb.data();
        DenseRunStats ast;
        check(run_dense_exl3_matrix(arun, ahooks, ast, &err) && ast.dequant_calls == 1 &&
                  ast.gemm_calls == 1 && actx.dequant_calls == 1 && actx.gemm_calls == 1,
              "engine ops adapter runs dequant-once + 1 GEMM for '" + name + "' [" + err + "]");
        check(std::memcmp(yb.data(), y.data(), y.size() * sizeof(float)) == 0,
              "engine ops adapter output bitwise matches host dense path for '" + name + "'");
    }
}

void test_negctls_runtime(const strata::exl3load::Exl3Pack& pack) {
    std::string err;
    const std::string name = positive_specs()[0].name;
    auto mat_index = [](const strata::exl3load::Exl3Pack& p, const std::string& n) -> size_t {
        for (size_t i = 0; i < p.matrices.size(); ++i) {
            if (p.matrices[i].name == n) return i;
        }
        return p.matrices.size();
    };
    const size_t qi = mat_index(pack, name);
    check(qi < pack.matrices.size(), "fixture contains target dense matrix descriptor");
    auto expect_refusal = [&](const strata::exl3load::Exl3Pack& p, const std::string& n,
                              const std::string& substr, const std::string& what) {
        std::string e;
        DenseDequantLayout l;
        const bool resolved = resolve_dense_exl3_matrix_from_pack(p, n, l, e);
        if (resolved || e.find(substr) == std::string::npos) {
            std::fprintf(stderr, "DEBUG refusal %s: resolved=%d err='%s' want='%s'\n", what.c_str(),
                         resolved ? 1 : 0, e.c_str(), substr.c_str());
        }
        check(!resolved && e.find(substr) != std::string::npos, what + " [" + e + "]");
    };

    // Missing name refused.
    DenseDequantLayout lay;
    expect_refusal(pack, "model.no.such.matrix", "not found", "missing dense EXL3 matrix name refused");

    // Raw dense (non-EXL3) tensor is not in matrices and must not be decoded as an EXL3 matrix.
    expect_refusal(pack, "model.layers.0.raw_dense_probe.weight", "not found",
                   "raw dense tensor name refused by EXL3 matrix resolver");
    // Existing raw dense path still exposes exact bytes unchanged (loader descriptor + PackReader read_dense).
    const strata::exl3load::Exl3DenseDesc* raw_desc = nullptr;
    for (const auto& d : pack.dense) {
        if (d.name == "model.layers.0.raw_dense_probe.weight") raw_desc = &d;
    }
    check(raw_desc != nullptr && raw_desc->dtype == "F16" && raw_desc->rows == 8 && raw_desc->cols == 16,
          "raw dense tensor descriptor unchanged in loader");
    strata::exl3pack::PackReader raw_reader;
    check(raw_reader.open(pack.pack_path, err), "PackReader opens for raw dense check [" + err + "]");
    const strata::exl3pack::DenseDesc* rmd = nullptr;
    for (const auto& d : raw_reader.dense_tensors()) {
        if (d.name == "model.layers.0.raw_dense_probe.weight") rmd = &d;
    }
    std::vector<uint8_t> raw_bytes;
    check(rmd != nullptr && raw_reader.read_dense(*rmd, raw_bytes, err),
          "raw dense tensor still reads through existing path [" + err + "]");
    bool raw_ok = raw_bytes.size() == 8 * 16 * 2;
    for (size_t i = 0; raw_ok && i < raw_bytes.size(); ++i) {
        if (raw_bytes[i] != (uint8_t) ((i * 53u + 7u) & 0xffu)) raw_ok = false;
    }
    check(raw_ok, "raw dense tensor bytes unchanged");

    // Duplicate matrix name refused defensively.
    strata::exl3load::Exl3Pack dup = pack;
    {
        const strata::exl3load::Exl3MatrixDesc copy = dup.matrices[qi];
        dup.matrices.push_back(copy);
    }
    expect_refusal(dup, name, "duplicate", "duplicate matrix name refused fail-closed");

    // Format-valid half-step k2=3 mul1 matrix is refused by the integer-K dense dispatch seam.
    expect_refusal(pack, "model.layers.0.half_step.proj.weight", "half-step",
                   "half-step k2=3 dense matrix refused fail-closed");

    // Non-128 axis, zero/negative axis refused.
    for (int bad_k : {192, 64, 0, -128}) {
        strata::exl3load::Exl3Pack p = pack;
        p.matrices[qi].k = bad_k;
        expect_refusal(p, name, "multiples of 128", "non-128/non-positive k=" + std::to_string(bad_k) + " refused");
    }
    {
        strata::exl3load::Exl3Pack p = pack;
        p.matrices[qi].n = 400;
        expect_refusal(p, name, "multiples of 128", "non-128 n=400 refused");
    }

    // Wrong blob bytes refused.
    {
        strata::exl3load::Exl3Pack p = pack;
        p.matrices[qi].blob_bytes -= 16;
        expect_refusal(p, name, "blob_bytes", "wrong blob_bytes refused");
    }

    // type_id mismatch refused.
    {
        strata::exl3load::Exl3Pack p = pack;
        p.matrices[qi].type_id ^= 0x0020u;
        expect_refusal(p, name, "type_id", "type_id mismatch refused");
    }

    // Invalid cb / invalid k2 refused.
    {
        strata::exl3load::Exl3Pack p = pack;
        p.matrices[qi].cb = 3;
        expect_refusal(p, name, "cb=", "cb=3 refused");
    }
    {
        strata::exl3load::Exl3Pack p = pack;
        p.matrices[qi].k2 = 9;
        expect_refusal(p, name, "invalid k2", "invalid k2=9 refused");
    }

    // Legacy directory pack schema refused.
    {
        strata::exl3load::Exl3Pack p = pack;
        p.schema = strata::exl3load::Exl3PackSchema::LegacyDirectoryV1;
        expect_refusal(p, name, "legacy", "legacy directory schema refused");
    }

    // Offset overflow / range past EOF refused.
    {
        strata::exl3load::Exl3Pack p = pack;
        p.matrices[qi].blob_offset = UINT64_MAX - 8u;
        {
            std::string e;
            DenseDequantLayout l;
            const bool resolved = resolve_dense_exl3_matrix_from_pack(p, name, l, e);
            check(!resolved && (e.find("overflows") != std::string::npos || e.find("outside pack file") != std::string::npos),
                  "blob offset overflow refused [" + e + "]");
        }
    }
    {
        const std::string short_path = tmp_path("truncated.exl3pack");
        std::error_code ec;
        std::filesystem::copy_file(pack.pack_path, short_path, std::filesystem::copy_options::overwrite_existing,
                                   ec);
        check(!ec, "copy pack for truncated-blob negctl");
        std::filesystem::resize_file(short_path, 128, ec);
        check(!ec, "truncate pack for short-blob negctl");
        strata::exl3load::Exl3Pack p = pack;
        p.pack_path = short_path;
        expect_refusal(p, name, "outside pack file", "short/truncated blob refused at resolve");
        std::filesystem::remove(short_path, ec);
    }

    // Resolve the good layout for hook/run fail-closed tests.
    check(resolve_dense_exl3_matrix_from_pack(pack, name, lay, err), "good layout resolves for hook tests");

    std::vector<uint16_t> x(256), w16((size_t) lay.matrix.shape.n * (size_t) lay.matrix.shape.k);
    std::vector<float> y((size_t) lay.matrix.shape.n);
    DensePromptRun run;
    run.name = name.c_str();
    run.layout = &lay;
    run.k = lay.matrix.shape.k;
    run.n = lay.matrix.shape.n;
    run.x = x.data();
    run.rows = 1;
    run.w16 = w16.data();
    run.w_capacity_bytes = w16.size() * 2u;
    run.y = y.data();

    // Zero rows validates config and does no resolve/dequant/GEMM.
    {
        HostDenseCtx ctx;
        ctx.pack = &pack;
        Exl3DenseHooks hooks = make_host_dense_hooks(&ctx);
        DensePromptRun zr = run;
        zr.rows = 0;
        DenseRunStats st;
        err.clear();
        check(run_dense_exl3_matrix(zr, hooks, st, &err) && ctx.resolve_calls == 0 && ctx.dequant_calls == 0 &&
                  ctx.gemm_calls == 0 && st.dequant_calls == 0 && st.gemm_calls == 0,
              "zero rows does no resolve/dequant/GEMM");
    }

    // Short blob returned by resolve hook refused fail-closed.
    {
        struct ShortCtx {
            const uint8_t* data = nullptr;
            uint64_t bytes = 0;
        };
        static std::vector<uint8_t> dummy(16, 0);
        auto short_resolve = [](void* raw, const char*, const uint8_t** blob, uint64_t* bytes) -> bool {
            auto* c = static_cast<ShortCtx*>(raw);
            *blob = dummy.data();
            *bytes = c ? c->bytes : 0;
            return true;
        };
        auto never_dequant = [](void*, const uint8_t*, const DenseDequantLayout&, uint16_t*, void*) -> bool {
            return false;
        };
        auto dummy_gemm = [](void*, const uint16_t*, const uint16_t*, float*, int64_t, int64_t, int64_t,
                             void*) -> bool { return true; };
        ShortCtx sc;
        sc.bytes = lay.blob_bytes - 1;
        Exl3DenseHooks hooks;
        hooks.ctx = &sc;
        hooks.resolve_dense = short_resolve;
        hooks.dequant_dense_f16 = never_dequant;
        hooks.gemm_f16 = dummy_gemm;
        DenseRunStats st;
        err.clear();
        const bool ran = run_dense_exl3_matrix(run, hooks, st, &err);
        check(!ran, "short blob from resolve hook refused [" + err + "]");
        check(err.find("shorter") != std::string::npos, "short blob error names short blob [" + err + "]");
    }

    // Missing hooks refused.
    {
        HostDenseCtx ctx;
        ctx.pack = &pack;
        Exl3DenseHooks good = make_host_dense_hooks(&ctx);
        DenseRunStats st;
        Exl3DenseHooks h = good;
        h.resolve_dense = nullptr;
        check(!run_dense_exl3_matrix(run, h, st, &err), "missing resolve hook refused");
        h = good;
        h.dequant_dense_f16 = nullptr;
        check(!run_dense_exl3_matrix(run, h, st, &err), "missing dequant hook refused");
        h = good;
        h.gemm_f16 = nullptr;
        check(!run_dense_exl3_matrix(run, h, st, &err), "missing gemm hook refused");
    }

    // Null buffers and capacity/name/geometry mismatches refused.
    {
        HostDenseCtx ctx;
        ctx.pack = &pack;
        Exl3DenseHooks hooks = make_host_dense_hooks(&ctx);
        DenseRunStats st;
        DensePromptRun bad = run;
        bad.x = nullptr;
        check(!run_dense_exl3_matrix(bad, hooks, st, &err), "null x refused");
        bad = run;
        bad.w16 = nullptr;
        check(!run_dense_exl3_matrix(bad, hooks, st, &err), "null w16 refused");
        bad = run;
        bad.y = nullptr;
        check(!run_dense_exl3_matrix(bad, hooks, st, &err), "null y refused");
        bad = run;
        bad.w_capacity_bytes = w16.size() * 2u - 2u;
        err.clear();
        check(!run_dense_exl3_matrix(bad, hooks, st, &err) &&
                  err.find("scratch too small") != std::string::npos,
              "short w16 capacity refused [" + err + "]");
        bad = run;
        bad.name = "other.name";
        check(!run_dense_exl3_matrix(bad, hooks, st, &err), "run/layout name mismatch refused");
        bad = run;
        bad.k += 128;
        check(!run_dense_exl3_matrix(bad, hooks, st, &err), "run/layout geometry mismatch refused");
    }

    // Hook failures fail closed.
    {
        HostDenseCtx ctx;
        ctx.pack = &pack;
        Exl3DenseHooks hooks = make_host_dense_hooks(&ctx);
        DenseRunStats st;
        ctx.fail_resolve = true;
        err.clear();
        check(!run_dense_exl3_matrix(run, hooks, st, &err) && err.find("could not resolve") != std::string::npos,
              "resolve hook failure fails closed [" + err + "]");
        ctx.fail_resolve = false;
        ctx.fail_dequant = true;
        err.clear();
        check(!run_dense_exl3_matrix(run, hooks, st, &err) &&
                  err.find("dequant_dense_f16 failed") != std::string::npos,
              "dequant hook failure fails closed [" + err + "]");
    }

    // CPU dequant refuses blob size mismatch and null output.
    {
        std::vector<uint16_t> out((size_t) lay.matrix.shape.n * (size_t) lay.matrix.shape.k);
        std::vector<uint8_t> short_blob(lay.blob_bytes - 1, 0);
        err.clear();
        check(!dequant_dense_exl3_matrix_cpu(short_blob.data(), short_blob.size(), lay, out.data(), err) &&
                  err.find("size mismatch") != std::string::npos,
              "CPU dequant refuses short blob [" + err + "]");
        err.clear();
        check(!dequant_dense_exl3_matrix_cpu(nullptr, lay.blob_bytes, lay, out.data(), err),
              "CPU dequant refuses null blob");
        err.clear();
        check(!dequant_dense_exl3_matrix_cpu(short_blob.data(), short_blob.size(), lay, nullptr, err),
              "CPU dequant refuses null output");
    }
}

}  // namespace

int main() {
    const std::string path = tmp_path("dense.exl3pack");
    std::string err;
    check(write_dense_pack(path, err), "dense canonical fixture writes [" + err + "]");
    strata::exl3load::Exl3Pack pack;
    check(strata::exl3load::load_exl3_pack(path, pack, err), "loader accepts dense fixture pack [" + err + "]");
    check(pack.schema == strata::exl3load::Exl3PackSchema::CanonicalSingleFileV1 &&
              pack.matrices.size() == positive_specs().size() + 1 && pack.dense.size() == 1,
          "loader exposes canonical matrices (including half-step) + raw dense descriptor");
    test_positive_dense_path(pack);
    test_negctls_runtime(pack);
    std::printf("exl3_dense_dispatch_test: %d checks, %d failed\n", g_checks, g_fails);
    std::error_code ec;
    std::filesystem::remove(path, ec);
    return g_fails == 0 ? 0 : 1;
}
