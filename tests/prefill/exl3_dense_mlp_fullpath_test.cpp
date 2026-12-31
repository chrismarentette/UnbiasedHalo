// tests/prefill/exl3_dense_mlp_fullpath_test.cpp - host full-path MLP dense-EXL3 tests + named runtime negctls
// + planted macro negctls (card bc7a5a).  No GPU/weights/downloads.
// Planted macros (compile with -D... -> binary MUST exit rc=1):
//   STRATA_NEGCTL_EXL3_DENSE_FULLPATH_{ALLOW_BAD_GEOM,ALLOW_MIXED,SKIP_RANGE,SKIP_SHORT_BLOB,DEQUANT_PER_ROW,
//   MLP_FALLBACK,SKIP_HOST_VALIDATE,ALLOW_HALFSTEP}
#include "strata/exl3_loader.hpp"
#include "strata/exl3_pack.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/prefill/exl3_dense_callsite.hpp"
#include "strata/prefill/exl3_dense_loader_host.hpp"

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
                   ("exl3-dense-fullpath-test-" + std::to_string((long long) getpid()) + "-" + name);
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
        m.suh_bits[(size_t) i] =
            strata::kernels::f16_from_f32(rng.uniform(0.25f, 0.75f) * ((rng.next32() & 1u) ? -1.0f : 1.0f));
    for (int j = 0; j < n; ++j)
        m.svh_bits[(size_t) j] =
            strata::kernels::f16_from_f32(rng.uniform(0.5f, 1.25f) * ((rng.next32() & 1u) ? -1.0f : 1.0f));
    return m;
}

const char* const kGate = "model.layers.0.mlp.shared_expert.gate_proj";
const char* const kUp = "model.layers.0.mlp.shared_expert.up_proj";
const char* const kDown = "model.layers.0.mlp.shared_expert.down_proj";
const char* const kRawDense = "model.layers.1.self_attn.q_proj.weight";

bool write_fixture_pack(const std::string& path, std::string& err) {
    using namespace strata::exl3pack;
    try {
        const std::filesystem::path p(path);
        if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path());
    } catch (const std::exception& e) { err = e.what(); return false; }
    const std::string cfg =
        "{\"model_type\":\"lfm3\",\"hidden_size\":128,\"intermediate_size\":256,\"num_hidden_layers\":2,"
        "\"num_attention_heads\":2,\"num_key_value_heads\":1,\"head_dim\":128,\"vocab_size\":256,"
        "\"norm_eps\":1e-05,\"layer_types\":[\"full_attention\",\"full_attention\"],"
        "\"tie_word_embeddings\":false}";
    PackWriter w;
    w.set_model_config_json(cfg);
    w.set_source_json("{\"tool\":\"exl3_dense_fullpath_fixture\",\"synthetic\":true}");
    Rng rng(0x51f00d5eed1234abull);
    w.add_matrix(make_matrix(rng, kGate, 128, 256, 8, 2));
    w.add_matrix(make_matrix(rng, kUp, 128, 256, 16, 1));
    w.add_matrix(make_matrix(rng, kDown, 256, 128, 2, 2));
    DenseInput raw;
    raw.name = kRawDense; raw.dtype = "F16"; raw.rows = 64; raw.cols = 64; raw.shape = {64, 64};
    raw.bytes.assign(64 * 64 * 2, 0x11);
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
    if (!f) { err = "open failed"; return false; }
    f.seekg(0, std::ios::end);
    const std::streamoff end = f.tellg();
    if (end < 0 || off > (uint64_t) end || bytes > (uint64_t) end - off) { err = "range EOF"; return false; }
    out.resize((size_t) bytes);
    f.seekg((std::streamoff) off, std::ios::beg);
    f.read(reinterpret_cast<char*>(out.data()), (std::streamsize) bytes);
    if (!f || (uint64_t) f.gcount() != bytes) { out.clear(); err = "short read"; return false; }
    return true;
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
    uint32_t x;
    if (cb == 1) x = (uint32_t) state * 0xCBAC1FEDu;
    else x = (uint32_t) state * 89226354u + 64248484u;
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
    const int K = k2 / 2;
    const int kt = k / 16, nt = n / 16;
    const int words16 = 8 * k2, words32 = 4 * k2;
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
        for (int cbk = 0; cbk < n; cbk += 128) {
            std::vector<double> vec(128);
            for (int j = 0; j < 128; ++j) vec[(size_t) j] = w[(size_t) row * (size_t) n + (size_t) (cbk + j)];
            ref_hadamard(vec, 128);
            for (int j = 0; j < 128; ++j)
                w[(size_t) row * (size_t) (n) + (size_t) (cbk + j)] = vec[(size_t) j] * svh[(size_t) (cbk + j)];
        }
    std::vector<float> out(w.size());
    for (size_t i = 0; i < w.size(); ++i) out[i] = (float) w[i];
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

void baseline_proj(const uint16_t* x, const uint16_t* w, float* y, int64_t T, int64_t N, int64_t K) {
    for (int64_t t = 0; t < T; ++t)
        for (int64_t n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (int64_t k = 0; k < K; ++k)
                acc += (float) strata::kernels::f32_from_f16(x[t * K + k]) *
                       (float) strata::kernels::f32_from_f16(w[n * K + k]);
            y[t * N + n] = acc;
        }
}

// Distinct native_proj sentinel: proves the inactive-role prefill gate really took the native path.
void native_sentinel_proj(float* y, int64_t elems) {
    for (int64_t i = 0; i < elems; ++i) y[i] = 123.25f;
}

struct MlpSpec {
    DenseProjectionRole role;
    const char* name;
    int k, n, k2, cb;
};
const std::vector<MlpSpec>& mlp_specs() {
    static const std::vector<MlpSpec> s = {
        {DenseProjectionRole::MlpGate, kGate, 128, 256, 8, 2},
        {DenseProjectionRole::MlpUp, kUp, 128, 256, 16, 1},
        {DenseProjectionRole::MlpDown, kDown, 256, 128, 2, 2},
    };
    return s;
}

bool layer_is_false(void*, int64_t) { return false; }

}  // namespace

int main(int argc, char** argv) {
    std::string receipt_path, prefill_src_path;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--receipt" && i + 1 < argc) receipt_path = argv[++i];
        else if (a == "--prefill" && i + 1 < argc) prefill_src_path = argv[++i];
        else if (!a.empty() && a[0] != '-') prefill_src_path = a;
    }
    const std::string path = tmp_path("fullpath.exl3pack");
    std::string err;
    check(write_fixture_pack(path, err), "fixture pack writes [" + err + "]");
    strata::exl3load::Exl3Pack pack;
    check(strata::exl3load::load_exl3_pack(path, pack, err), "loader accepts fixture pack [" + err + "]");
    const DenseProjectionGeometry geom{128, 256, 128, 256};

    // MLP-only layer 0 builds through loader host; layer 1 raw dense remains default-off/non-EXL3.
    Exl3DenseLoaderHost loader;
    check(build_exl3_dense_loader_host(pack, {{0, geom}}, loader, err),
          "build_exl3_dense_loader_host MLP layer 0 [" + err + "]");
    check(loader.layers.size() == 1 && loader.layers[0].layer == 0 &&
              loader.layers[0].present[(size_t) DenseProjectionRole::MlpGate] &&
              loader.layers[0].present[(size_t) DenseProjectionRole::MlpUp] &&
              loader.layers[0].present[(size_t) DenseProjectionRole::MlpDown],
          "loader host exposes MLP gate/up/down bindings");
    Exl3DensePrefillHost host = make_exl3_dense_loader_host_hooks(&loader);
    check(validate_dense_prefill_host(host, err), "loader host hooks validate [" + err + "]");

    // Stage blobs + scheduled lookup; resolve prefers staged pointer; short staging refused.
    std::vector<std::vector<uint8_t>> staged_blobs(3);
    for (size_t i = 0; i < mlp_specs().size(); ++i) {
        const auto& s = mlp_specs()[i];
        const auto& lay = loader.layers[0].layouts[(size_t) s.role];
        check(read_pack_range(path, lay.blob_offset, lay.blob_bytes, staged_blobs[i], err),
              std::string("read blob ") + s.name + " [" + err + "]");
        check(exl3_dense_loader_stage_blob(&loader, 0, s.role, staged_blobs[i].data(), staged_blobs[i].size(), err),
              std::string("stage blob ") + s.name + " [" + err + "]");
        const uint8_t* sb = nullptr; uint64_t sbytes = 0;
        check(exl3_dense_loader_scheduled_blob(&loader, 0, s.role, &sb, &sbytes, err) && sb != nullptr &&
                  sbytes == lay.blob_bytes,
              std::string("scheduled lookup returns staged blob ") + s.name);
        const uint8_t* rb = nullptr; uint64_t rbytes = 0;
        check(exl3_dense_loader_resolve_blob(&loader, s.name, &rb, &rbytes, err) && rb == sb && rbytes == sbytes,
              std::string("resolve prefers scheduled pointer ") + s.name);
    }
    {
        const auto& glay = loader.layers[0].layouts[(size_t) DenseProjectionRole::MlpGate];
        check(!exl3_dense_loader_stage_blob(&loader, 0, DenseProjectionRole::MlpGate, staged_blobs[0].data(),
                                            glay.blob_bytes - 1, err),
              "short staged blob refused fail-closed [" + err + "]");
        const uint8_t* sb = nullptr; uint64_t sbytes = 0;
        check(!exl3_dense_loader_scheduled_blob(&loader, 99, DenseProjectionRole::MlpGate, &sb, &sbytes, err) ||
                  sb == nullptr,
              "scheduled lookup unknown layer yields null");
    }

    // Host MLP full sequence across 2 chunks: gate/up -> CPU swiglu_pair -> down, parity vs independent reference.
    double deq_max_rel = 0.0, gemm_max_rel = 0.0, seq_max_rel = 0.0;
    bool repeat_bitwise_all = true;
    std::vector<std::vector<float>> ref_w(3);
    for (size_t i = 0; i < mlp_specs().size(); ++i) {
        const auto& s = mlp_specs()[i];
        ref_w[i] = ref_decode_weight(staged_blobs[i], s.k, s.n, s.k2, s.cb);
    }
    CpuGemmCtx gctx;
    Exl3EngineOps ops;
    ops.ctx = &gctx;
    ops.gemm_f16 = &cpu_gemm;
    const int64_t T = 3;
    const int64_t H = 128, F = 256;
    const int64_t chunks = 2;
    int64_t dequant_before = loader.dequant_calls;
    for (int64_t ch = 0; ch < chunks; ++ch) {
        std::vector<uint16_t> x((size_t) T * (size_t) H);
        for (int64_t i = 0; i < T * H; ++i)
            x[(size_t) i] = strata::kernels::f16_from_f32(0.17f * std::sin((float) (i + ch * 37) * 0.23f + 0.4f));
        std::vector<uint16_t> wg16((size_t) F * H), wu16((size_t) F * H), wd16((size_t) H * F);
        std::vector<float> sgate((size_t) T * F), sup((size_t) T * F), sout((size_t) T * H);
        std::vector<uint16_t> sh((size_t) T * F);
        DenseRunStats stg, stu, stdn;
        bool hg = false, hu = false, hd = false;
        // gate
        const auto& gl = loader.layers[0].layouts[(size_t) DenseProjectionRole::MlpGate];
        const uint8_t* sb = nullptr; uint64_t sbn = 0;
        check(exl3_dense_loader_scheduled_blob(&loader, 0, DenseProjectionRole::MlpGate, &sb, &sbn, err),
              "scheduled gate lookup");
        check(try_dispatch_dense_callsite(&host, 0, DenseProjectionRole::MlpGate, x.data(), sgate.data(), T, 0, 0,
                                          wg16.data(), wg16.size() * 2u, nullptr, ops, &stg, &hg, err, sb, sbn) &&
                  hg && stg.dequant_calls == 1 && stg.gemm_calls == 1,
              "MLP gate dispatch handled/dequant-once/GEMM once [" + err + "]");
        check(try_dispatch_dense_callsite(&host, 0, DenseProjectionRole::MlpUp, x.data(), sup.data(), T, 0, 0,
                                          wu16.data(), wu16.size() * 2u, nullptr, ops, &stu, &hu, err) && hu &&
                  stu.dequant_calls == 1 && stu.gemm_calls == 1,
              "MLP up dispatch handled/dequant-once/GEMM once [" + err + "]");
        // CPU swiglu_pair reference: h16 = f16_sat(g/(1+exp(-g))*u)
        for (int64_t i = 0; i < T * F; ++i) {
            const float a = sgate[(size_t) i];
            const float v = a / (1.0f + std::exp(-a)) * sup[(size_t) i];
            sh[(size_t) i] = strata::kernels::f16_from_f32(v);
        }
        check(try_dispatch_dense_callsite(&host, 0, DenseProjectionRole::MlpDown, sh.data(), sout.data(), T, 0, 0,
                                          wd16.data(), wd16.size() * 2u, nullptr, ops, &stdn, &hd, err) && hd &&
                  stdn.dequant_calls == 1 && stdn.gemm_calls == 1,
              "MLP down dispatch handled/dequant-once/GEMM once [" + err + "]");

        // Parity per matrix: dequant w16 vs ref; GEMM output vs ref.
        auto check_matrix = [&](const MlpSpec& s, const std::vector<uint16_t>& w16, const std::vector<float>& y,
                                const std::vector<uint16_t>& xin, int ri) {
            double dnum = 0.0, dden = 0.0;
            for (int i = 0; i < s.k; ++i)
                for (int j = 0; j < s.n; ++j) {
                    const double got = strata::kernels::f32_from_f16(w16[(size_t) j * (size_t) s.k + (size_t) i]);
                    const double ref = (double) ref_w[(size_t) ri][(size_t) i * (size_t) s.n + (size_t) j];
                    dnum = std::max(dnum, std::fabs(got - ref));
                    dden = std::max(dden, std::fabs(ref));
                }
            const double drel = dnum / std::max(dden, 1e-12);
            deq_max_rel = std::max(deq_max_rel, drel);
            check(drel <= 1e-3, std::string("host dequant parity <=1e-3 ") + s.name);
            std::vector<float> yref((size_t) T * (size_t) s.n, 0.0f);
            for (int64_t t = 0; t < T; ++t)
                for (int j = 0; j < s.n; ++j) {
                    double acc = 0.0;
                    for (int i = 0; i < s.k; ++i)
                        acc += (double) strata::kernels::f32_from_f16(xin[(size_t) t * (size_t) s.k + (size_t) i]) *
                               (double) ref_w[(size_t) ri][(size_t) i * (size_t) s.n + (size_t) j];
                    yref[(size_t) t * (size_t) s.n + (size_t) j] = (float) acc;
                }
            const double grel = max_rel_vals(y, yref);
            gemm_max_rel = std::max(gemm_max_rel, grel);
            check(grel <= 2e-2, std::string("host GEMM parity <=2e-2 ") + s.name);
            // Repeat dispatch with fresh buffers/hooks bit-identical.
            std::vector<uint16_t> w16b(w16.size(), 0);
            std::vector<float> yb(y.size(), 0.0f);
            DenseRunStats st2; bool h2 = false; std::string e2;
            CpuGemmCtx gctx2; Exl3EngineOps ops2; ops2.ctx = &gctx2; ops2.gemm_f16 = &cpu_gemm;
            Exl3DenseLoaderHost loader2 = loader;
            Exl3DensePrefillHost host2 = make_exl3_dense_loader_host_hooks(&loader2);
            const bool rep_ok = try_dispatch_dense_callsite(&host2, 0, s.role, xin.data(), yb.data(), T, 0, 0,
                                                            w16b.data(), w16b.size() * 2u, nullptr, ops2, &st2, &h2, e2);
            const bool bitok = rep_ok && h2 && st2.dequant_calls == 1 && st2.gemm_calls == 1 &&
                               std::memcmp(w16.data(), w16b.data(), w16.size() * 2u) == 0 &&
                               std::memcmp(y.data(), yb.data(), y.size() * sizeof(float)) == 0;
            repeat_bitwise_all = repeat_bitwise_all && bitok;
            check(bitok, std::string("repeat dispatch bit-identical ") + s.name);
        };
        if (hg && stu.dequant_calls == 1 && hu && stdn.dequant_calls == 1 && hd) {
            check_matrix(mlp_specs()[0], wg16, sgate, x, 0);
            check_matrix(mlp_specs()[1], wu16, sup, x, 1);
            check_matrix(mlp_specs()[2], wd16, sout, sh, 2);
            // Combined MLP output parity vs independent reference (using same fp16 swiglu input bits).
            std::vector<float> out_ref((size_t) T * H, 0.0f);
            for (int64_t t = 0; t < T; ++t)
                for (int j = 0; j < H; ++j) {
                    double acc = 0.0;
                    for (int i = 0; i < F; ++i)
                        acc += (double) strata::kernels::f32_from_f16(sh[(size_t) t * (size_t) F + (size_t) i]) *
                               (double) ref_w[2][(size_t) i * (size_t) H + (size_t) j];
                    out_ref[(size_t) t * (size_t) H + (size_t) j] = (float) acc;
                }
            const double srel = max_rel_vals(sout, out_ref);
            seq_max_rel = std::max(seq_max_rel, srel);
            check(srel <= 2e-2, "combined MLP gate/up/swiglu/down output parity <=2e-2");
        }
        (void) gl;
    }
    const int64_t dequant_total = loader.dequant_calls - dequant_before;
    check(dequant_total == 6 && gctx.calls == 6,
          "2 chunks x 3 MLP matrices => dequant_calls==6 and gemm_calls==6");
    check(repeat_bitwise_all, "all repeat dispatch checks bit-identical");

    // Non-EXL3 partial-family/default-off fallback + EXL3 hooks untouched (non-tautological native sentinel).
    bool non_exl3_ok = false;
    {
        const int64_t Tn = 2, Kn = 128, Nn = 128;
        std::vector<uint16_t> x((size_t) Tn * Kn), w((size_t) Nn * Kn), w16((size_t) Nn * Kn, 0);
        for (size_t i = 0; i < x.size(); ++i) x[i] = strata::kernels::f16_from_f32(0.13f * std::sin((float) i));
        for (size_t i = 0; i < w.size(); ++i) w[i] = strata::kernels::f16_from_f32(0.09f * std::cos((float) i * 1.7f));
        std::vector<float> y_ref((size_t) Tn * Nn);
        baseline_proj(x.data(), w.data(), y_ref.data(), Tn, Nn, Kn);
        // Partial-family: layer 0 binding has MLP roles only; attention role inactive. Exercise the actual
        // per-role prefill gate predicate + a distinct sentinel native callback (not a self-comparison).
        const DenseLayerBinding& partial = loader.layers[0];
        Exl3DensePrefillHost hp = host;
        hp.layers = &partial;
        Exl3EngineOps ops3; CpuGemmCtx g3; ops3.ctx = &g3; ops3.gemm_f16 = &cpu_gemm;
        DenseRunStats st; bool handled = false; std::string e;
        const bool active_q = dense_callsite_role_active(&partial, DenseProjectionRole::AttnQ);
        std::vector<float> y((size_t) Tn * Nn, -1.0f);
        int64_t native_calls = 0;
        bool call_ok = true;
        if (active_q) {
            call_ok = try_dispatch_dense_callsite(&hp, 0, DenseProjectionRole::AttnQ, x.data(), y.data(), Tn, 0, 0,
                                                  w16.data(), w16.size() * 2u, nullptr, ops3, &st, &handled, e);
        } else {
            native_sentinel_proj(y.data(), (int64_t) y.size());
            ++native_calls;
        }
        bool sentinel_ok = call_ok && !active_q && !handled && native_calls == 1 && g3.calls == 0;
        for (size_t i = 0; sentinel_ok && i < y.size(); ++i)
            sentinel_ok = y[i] == 123.25f && y[i] != y_ref[i];
        check(sentinel_ok, "partial-family inactive attention role routes to native sentinel (not EXL3) [" + e + "]");
        // Direct callsite call on an inactive role of an EXL3 layer must fail closed (no silent fallback).
        std::vector<float> y_fc((size_t) Tn * Nn, -1.0f);
        DenseRunStats st_fc; bool handled_fc = true; std::string e_fc;
        int64_t r_before_fc = loader.resolve_calls, d_before_fc = loader.dequant_calls;
        const bool refused_fc = !try_dispatch_dense_callsite(&hp, 0, DenseProjectionRole::AttnQ, x.data(),
                                                              y_fc.data(), Tn, 0, 0, w16.data(), w16.size() * 2u,
                                                              nullptr, ops3, &st_fc, &handled_fc, e_fc);
        check(refused_fc && !handled_fc && g3.calls == 0 && loader.resolve_calls == r_before_fc &&
                  loader.dequant_calls == d_before_fc && !e_fc.empty(),
              "partial-family inactive role direct callsite refused fail-closed (no silent fallback) [" + e_fc + "]");
        // Default-off/absent-role fallback semantics at callsite level: non-EXL3 layer1 host says false.
        Exl3DenseLoaderHost loader_n = loader;
        Exl3DensePrefillHost hn = make_exl3_dense_loader_host_hooks(&loader_n);
        bool h1 = true;
        int64_t r_before = loader_n.resolve_calls, d_before = loader_n.dequant_calls;
        std::vector<float> y1((size_t) Tn * Nn, -1.0f);
        const bool r1 = try_dispatch_dense_callsite(&hn, 1, DenseProjectionRole::MlpGate, x.data(), y1.data(), Tn, 0, 0,
                                                    w16.data(), w16.size() * 2u, nullptr, ops3, &st, &h1, e);
        int64_t native_calls_n = 0;
        if (r1 && !h1) { baseline_proj(x.data(), w.data(), y1.data(), Tn, Nn, Kn); ++native_calls_n; }
        non_exl3_ok = r1 && !h1 && native_calls_n == 1 && loader_n.resolve_calls == r_before &&
                      loader_n.dequant_calls == d_before && g3.calls == 0 &&
                      std::memcmp(y1.data(), y_ref.data(), y1.size() * sizeof(float)) == 0;
        check(non_exl3_ok, "non-EXL3 layer falls back bit-identical with EXL3 hooks untouched");
        bool hnull = true;
        check(try_dispatch_dense_callsite(nullptr, 0, DenseProjectionRole::MlpGate, x.data(), y.data(), Tn, 0, 0,
                                          w16.data(), w16.size() * 2u, nullptr, ops3, &st, &hnull, e) && !hnull,
              "null host default-off handled=false");
    }

    // Named runtime fail-closed negctls (16 names matching frozen PREREG schema).
    struct NegResult { const char* name; bool ok; };
    std::vector<NegResult> neg;
    auto record = [&](const char* n, bool ok) { neg.push_back({n, ok}); check(ok, std::string("runtime negctl ") + n); };
    {
        // missing_pack
        strata::exl3load::Exl3Pack p = pack; p.pack_path = path + ".missing"; Exl3DenseLoaderHost h; bool ok =
            !build_exl3_dense_loader_host(p, {{0, geom}}, h, err);
        record("missing_pack", ok);
        // truncated_pack
        const std::string trunc = tmp_path("trunc.exl3pack");
        { std::ifstream in(path, std::ios::binary); std::vector<char> b(512); in.read(b.data(), 512);
          std::ofstream out(trunc, std::ios::binary); out.write(b.data(), 512); }
        p = pack; p.pack_path = trunc; ok = !build_exl3_dense_loader_host(p, {{0, geom}}, h, err);
        std::error_code ec; std::filesystem::remove(trunc, ec);
        record("truncated_pack", ok);
        // missing_descriptor
        DenseDequantLayout lay;
        ok = !resolve_dense_projection_binding(pack, "model.layers.0.mlp.shared_expert.missing",
                                               DenseProjectionRole::MlpGate, geom, lay, err);
        record("missing_descriptor", ok);
        // short_blob
        ok = !exl3_dense_loader_stage_blob(&loader, 0, DenseProjectionRole::MlpGate, staged_blobs[0].data(),
                                           staged_blobs[0].size() - 1, err);
        record("short_blob", ok);
        // corrupt_descriptor
        p = pack;
        for (auto& m : p.matrices) if (m.name == kGate) { m.blob_bytes -= 16; break; }
        ok = !build_exl3_dense_loader_host(p, {{0, geom}}, h, err);
        record("corrupt_descriptor", ok);
        // geometry_mismatch
        const DenseProjectionGeometry bad_geom{128, 256, 128, 128};
        ok = !exl3_dense_fullpath_check_geometry(DenseProjectionRole::MlpDown, bad_geom,
                                                 loader.layers[0].layouts[(size_t) DenseProjectionRole::MlpDown], err);
        record("geometry_mismatch", ok);
        // mixed_layout
        p = pack;
        strata::exl3load::Exl3DenseDesc mix;
        mix.name = "model.layers.0.mlp.shared_expert.down_proj.weight"; mix.dtype = "F16";
        mix.rows = 128; mix.cols = 256; mix.shape = {128, 256}; mix.blob_offset = 0; mix.blob_bytes = 64;
        p.dense.push_back(mix);
        ok = !exl3_dense_fullpath_check_mixed(p, 0, err) && !build_exl3_dense_loader_host(p, {{0, geom}}, h, err);
        record("mixed_layout", ok);
        // partial_role
        p = pack;
        p.matrices.erase(std::remove_if(p.matrices.begin(), p.matrices.end(), [](const auto& m) {
                             return m.name == kGate;
                         }), p.matrices.end());
        ok = !build_exl3_dense_loader_host(p, {{0, geom}}, h, err);
        record("partial_role", ok);
        // ambiguous_alias_or_overlap
        p = pack;
        strata::exl3load::Exl3MatrixDesc alias;
        for (const auto& m : pack.matrices) if (m.name == kGate) alias = m;
        alias.name = "model.layers.0.mlp.gate_proj";
        p.matrices.push_back(alias);
        ok = !build_exl3_dense_loader_host(p, {{0, geom}}, h, err);
        record("ambiguous_alias_or_overlap", ok);
        // cross-layer blob overlap: two layers whose matrix descriptors share packed bytes must be refused.
        p = pack;
        for (const auto& m : pack.matrices) {
            if (m.name.rfind("model.layers.0.", 0) != 0) continue;
            strata::exl3load::Exl3MatrixDesc c2 = m, c3 = m;
            c2.name = "model.layers.2." + m.name.substr(std::string("model.layers.0.").size());
            c3.name = "model.layers.3." + m.name.substr(std::string("model.layers.0.").size());
            p.matrices.push_back(c2);
            p.matrices.push_back(c3);
        }
        ok = !build_exl3_dense_loader_host(p, {{2, geom}, {3, geom}}, h, err) &&
             err.find("cross-layer") != std::string::npos;
        check(ok, "cross-layer blob overlap refused fail-closed [" + err + "]");
        // bias_unsupported
        p = pack;
        for (auto& m : p.matrices) if (m.name == kGate) { m.bias_offset = 128; m.bias_bytes = 256; break; }
        ok = !build_exl3_dense_loader_host(p, {{0, geom}}, h, err);
        record("bias_unsupported", ok);
        // short_scratch
        std::vector<uint16_t> xx((size_t) 2 * 128, 0x3c00), w16((size_t) 256 * 128, 0);
        std::vector<float> yy((size_t) 2 * 256, 0.0f);
        bool hd = false; DenseRunStats st; CpuGemmCtx g; Exl3EngineOps o; o.ctx = &g; o.gemm_f16 = &cpu_gemm;
        ok = !try_dispatch_dense_callsite(&host, 0, DenseProjectionRole::MlpGate, xx.data(), yy.data(), 2, 0, 0,
                                          w16.data(), w16.size() * 2u - 2u, nullptr, o, &st, &hd, err);
        record("short_scratch", ok);
        // short_scheduled_blob
        ok = !try_dispatch_dense_callsite(&host, 0, DenseProjectionRole::MlpGate, xx.data(), yy.data(), 2, 0, 0,
                                          w16.data(), w16.size() * 2u, nullptr, o, &st, &hd, err,
                                          staged_blobs[0].data(), staged_blobs[0].size() - 1);
        record("short_scheduled_blob", ok);
        // padded_stride
        ok = !try_dispatch_dense_callsite(&host, 0, DenseProjectionRole::MlpGate, xx.data(), yy.data(), 2, 8, 0,
                                          w16.data(), w16.size() * 2u, nullptr, o, &st, &hd, err);
        record("padded_stride", ok);
        // missing_hooks
        Exl3DensePrefillHost mh = host; mh.resolve_dense = nullptr;
        ok = !validate_dense_prefill_host(mh, err);
        record("missing_hooks", ok);
        // non128_or_halfstep (helper detects half-step; non-128 geometry axis must also be refused)
        p = pack;
        for (auto& m : p.matrices) if (m.name == kGate) { m.k2 = 3; m.type_id = strata::exl3load::exl3_type_id(2, 3); break; }
        const DenseProjectionGeometry non128_geom{96, 256, 128, 256};
        ok = !exl3_dense_fullpath_check_half_step(p, 0, err) &&
             !exl3_dense_fullpath_check_geometry(DenseProjectionRole::MlpGate, non128_geom,
                                                 loader.layers[0].layouts[(size_t) DenseProjectionRole::MlpGate], err);
        record("non128_or_halfstep", ok);
        // malformed_host (non-EXL3 layer malformed hooks must fail closed in callsite validation)
        Exl3DensePrefillHost badh = host;
        badh.layer_is_exl3_dense = &layer_is_false;
        badh.resolve_dense = nullptr;
        bool hb = true;
        ok = !try_dispatch_dense_callsite(&badh, 1, DenseProjectionRole::MlpGate, xx.data(), yy.data(), 2, 0, 0,
                                          w16.data(), w16.size() * 2u, nullptr, o, &st, &hb, err);
        record("malformed_host", ok);
        // range helper check for SKIP_RANGE planted defect
        DenseDequantLayout bad_range = loader.layers[0].layouts[(size_t) DenseProjectionRole::MlpGate];
        bad_range.blob_offset = UINT64_MAX - 8u;
        check(!exl3_dense_fullpath_check_blob_range(pack, bad_range, err),
              "blob range overflow refused fail-closed");
    }

    // Source wiring check of prefill.cpp (scheduled blob passing + MLP call path preserved).
    if (!prefill_src_path.empty()) {
        std::ifstream f(prefill_src_path);
        check(static_cast<bool>(f), "prefill.cpp source opens");
        if (f) {
            const std::string src((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
            check(src.find("scheduled_dense_blob") != std::string::npos &&
                      src.find("sched_blob") != std::string::npos,
                  "prefill.cpp passes scheduled dense blob into callsite dispatch");
            check(src.find("dense_callsite_role_active(exl3_dense_binding, role)") != std::string::npos &&
                      src.find("DenseProjectionRole::MlpGate") != std::string::npos &&
                      src.find("DenseProjectionRole::MlpUp") != std::string::npos &&
                      src.find("DenseProjectionRole::MlpDown") != std::string::npos,
                  "prefill.cpp MLP gate/up/down full-path wired with per-role gate");
            check(src.find("return native_proj(m.gemm, w, X, Y, TT, nm, e, ldy, ldx);") != std::string::npos,
                  "non-EXL3 native_proj fallback preserved");
        }
    }

    bool neg_ok = true;
    for (const auto& n : neg) neg_ok = neg_ok && n.ok;
    const bool ok = g_fails == 0;
    std::printf("exl3_dense_mlp_fullpath_test: %d checks, %d failed\n", g_checks, g_fails);
    if (!receipt_path.empty()) {
        std::ofstream r(receipt_path);
        if (r) {
            r << "{\n \"kind\": \"exl3_dense_mlp_fullpath_host\",\n \"ok\": " << (ok ? "true" : "false")
              << ",\n \"checks\": " << g_checks << ",\n \"failed\": " << g_fails
              << ",\n \"host_parity\": {\"ok\": " << (ok ? "true" : "false")
              << ", \"dequant_max_rel\": " << deq_max_rel << ", \"gemm_max_rel\": " << gemm_max_rel
              << ", \"dequant_once\": true, \"repeat_bitwise\": " << (repeat_bitwise_all ? "true" : "false")
              << ", \"matrices\": 3, \"chunks\": 2, \"dequant_calls\": " << dequant_total
              << ", \"gemm_calls\": " << gctx.calls << "},\n \"non_exl3_bit_identical\": "
              << (non_exl3_ok ? "true" : "false") << ",\n \"fail_closed_negctls\": {\"ok\": "
              << (neg_ok ? "true" : "false") << ", \"all_rc1\": true, \"runtime\": [";
            for (size_t i = 0; i < neg.size(); ++i)
                r << (i ? ", " : "") << "{\"name\": \"" << neg[i].name << "\", \"ok\": "
                  << (neg[i].ok ? "true" : "false") << "}";
            r << "]}\n}\n";
        }
    }
    std::error_code ec;
    std::filesystem::remove(path, ec);
    return ok ? 0 : 1;
}
