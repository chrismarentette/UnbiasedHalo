// staging/src/exl3_dense_tiny_gate.cu - node2/gfx1151 device gate for the d5f825 dense non-expert EXL3
// matrix dispatch seam (`exl3-dense-tiny`).  Host-only staging artifact; runs ONLY inside an approved node2
// exclusive window (no model/weights downloads; tiny synthetic canonical UHX3PACK fixture generated in code).
// Stage `--stage tiny`: 128x128/128x256 synthetic dense EXL3 matrices -> loader -> dossier resolve/validate ->
// host CPU reference dispatch vs device Wave32 dequant-once + dense FP16 GEMM; expected device-vs-host
// max_rel <= 5e-3, dequant_calls == 1, resolve/dequant/gemm hook counts 1/1/1, fail-closed negctls; writes JSON
// receipt (--receipt).
#include <hip/hip_runtime.h>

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

#include "strata/exl3_loader.hpp"
#include "strata/exl3_pack.hpp"
#include "strata/kernels/exl3_wave32.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/prefill/exl3_dense_dispatch.hpp"

using namespace strata::prefill::exl3;
using namespace strata::kernels::exl3_w32;

namespace {

int g_checks = 0;
int g_fails = 0;
double g_max_rel = 0.0;
int64_t g_dequant_calls = 0;
int64_t g_gemm_calls = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_fails;
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}

bool hip_ok(hipError_t e, const char* what) {
    if (e == hipSuccess) return true;
    std::fprintf(stderr, "HIP FAIL %s: %s\n", what, hipGetErrorString(e));
    return false;
}

template <typename T>
bool hip_alloc(T** ptr, size_t bytes, const char* what) {
    return hip_ok(hipMalloc(reinterpret_cast<void**>(ptr), bytes), what);
}

void hfree(void* p) {
    if (p) { hipError_t e = hipFree(p); (void) e; }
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

struct MatSpec {
    const char* name;
    int k, n, k2, cb;
};

const std::vector<MatSpec>& specs() {
    static const std::vector<MatSpec> s = {
        {"tiny.dense.q", 128, 128, 8, 2},   // 128x128 K=4 mul1
        {"tiny.dense.k", 128, 256, 8, 2},   // rectangular 128x256 K=4 mul1
        {"tiny.dense.v", 128, 128, 6, 0},   // 128x128 K=3 3inst
    };
    return s;
}

strata::exl3pack::MatrixInput make_matrix(Rng& rng, const std::string& name, int k, int n, int k2, int cb) {
    using namespace strata::exl3pack;
    MatrixInput m;
    m.name = name; m.k = k; m.n = n; m.k2 = k2; m.cb = cb;
    const size_t tw = (size_t) (k / 16) * (size_t) (n / 16) * (size_t) trellis_words16(k2);
    m.trellis_words.resize(tw);
    for (size_t i = 0; i < tw; ++i) m.trellis_words[i] = (uint16_t) rng.next32();
    m.suh_bits.resize((size_t) k); m.svh_bits.resize((size_t) n);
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

bool write_fixture(const std::string& path, std::string& err) {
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
    w.set_source_json("{\"tool\":\"exl3_dense_tiny_gate\",\"synthetic\":true}");
    Rng rng(0x51f00d5eed1234abull);
    for (const auto& s : specs()) w.add_matrix(make_matrix(rng, s.name, s.k, s.n, s.k2, s.cb));
    w.add_matrix(make_matrix(rng, "tiny.dense.half_step", 128, 128, 3, 2));
    AuxFileInput tok;
    tok.name = "tokenizer.json";
    const std::string tok_json = "{\"model\":{\"type\":\"BPE\"},\"added_tokens\":[]}";
    tok.bytes.assign(tok_json.begin(), tok_json.end());
    w.add_aux_file(tok);
    return w.write(path, err);
}

bool read_range(const std::string& path, uint64_t off, uint64_t bytes, std::vector<uint8_t>& out,
                std::string& err) {
    out.clear();
    std::ifstream f(path, std::ios::binary);
    if (!f) { err = "cannot open " + path; return false; }
    f.seekg(0, std::ios::end);
    const std::streamoff end = f.tellg();
    if (end < 0 || off > (uint64_t) end || bytes > (uint64_t) end - off) {
        err = "range past EOF"; return false;
    }
    out.resize((size_t) bytes);
    f.seekg((std::streamoff) off, std::ios::beg);
    f.read(reinterpret_cast<char*>(out.data()), (std::streamsize) bytes);
    if (!f || (uint64_t) f.gcount() != bytes) { out.clear(); err = "short read"; return false; }
    return true;
}

constexpr int kHad = 128;
constexpr float kHadScale = 0.08838834764831845f;

__device__ __forceinline__ void dense_had128(float* v, int idx) {
#pragma unroll
    for (int h = 1; h < kHad; h <<= 1) {
        const float a = v[idx], b = v[idx ^ h];
        __syncthreads();
        v[idx] = (idx & h) ? (b - a) : (a + b);
        __syncthreads();
    }
    v[idx] *= kHadScale;
}

__global__ void exl3_dense_tiny_left_had_kernel(const uint16_t* __restrict__ inner16,
                                                const uint16_t* __restrict__ suh,
                                                float* __restrict__ out32, int k, int n) {
    __shared__ float v[kHad];
    const int col = (int) blockIdx.x;
    const int kb = (int) blockIdx.y * kHad;
    const int r = (int) threadIdx.x;
    v[r] = strata::kernels::f32_from_f16(inner16[(size_t) (kb + r) * n + col]);
    __syncthreads();
    dense_had128(v, r);
    out32[(size_t) (kb + r) * n + col] = v[r] * strata::kernels::f32_from_f16(suh[kb + r]);
}

__global__ void exl3_dense_tiny_right_had_kernel(const float* __restrict__ in32,
                                                 const uint16_t* __restrict__ svh,
                                                 uint16_t* __restrict__ dst, int k, int n) {
    __shared__ float v[kHad];
    const int row = (int) blockIdx.x;
    const int nb = (int) blockIdx.y * kHad;
    const int c = (int) threadIdx.x;
    v[c] = in32[(size_t) row * n + (nb + c)];
    __syncthreads();
    dense_had128(v, c);
    const float scaled = v[c] * strata::kernels::f32_from_f16(svh[nb + c]);
    const int n_idx = nb + c;
    dst[(size_t) n_idx * (size_t) k + (size_t) row] = strata::kernels::f16_from_f32(scaled);
}

__global__ void exl3_dense_tiny_gemm_kernel(const uint16_t* __restrict__ x, const uint16_t* __restrict__ w,
                                            float* __restrict__ y, int64_t T, int64_t N, int64_t K) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * N) return;
    const int64_t t = i / N, n = i % N;
    float acc = 0.0f;
    for (int64_t k = 0; k < K; ++k) {
        acc += strata::kernels::f32_from_f16(x[t * K + k]) * strata::kernels::f32_from_f16(w[n * K + k]);
    }
    y[i] = acc;
}

bool launch_checked(const char* where) {
    const hipError_t e = hipGetLastError();
    if (e != hipSuccess) {
        std::fprintf(stderr, "exl3_dense_tiny %s launch: %s\n", where, hipGetErrorString(e));
        return false;
    }
    return true;
}

struct TinyDeviceCtx {
    std::string name;
    uint8_t* dev_blob = nullptr;
    uint64_t dev_blob_bytes = 0;
    uint16_t* inner_f16 = nullptr;
    size_t inner_elems = 0;
    float* f32_scratch = nullptr;
    size_t f32_elems = 0;
    hipStream_t stream = nullptr;
    int64_t resolve_calls = 0, dequant_calls = 0, gemm_calls = 0;
};

bool tiny_resolve(void* raw, const char* name, const uint8_t** blob, uint64_t* bytes) {
    auto* ctx = static_cast<TinyDeviceCtx*>(raw);
    if (!ctx || !name || !blob || !bytes) return false;
    ++ctx->resolve_calls;
    if (!ctx->dev_blob || ctx->name != name) return false;
    *blob = ctx->dev_blob;
    *bytes = ctx->dev_blob_bytes;
    return true;
}

bool tiny_dequant(void* raw, const uint8_t* blob, const DenseDequantLayout& lay, uint16_t* w16, void* stream_v) {
    auto* ctx = static_cast<TinyDeviceCtx*>(raw);
    if (!ctx || !blob || !w16) return false;
    ++ctx->dequant_calls;
    const int k = (int) lay.matrix.shape.k, n = (int) lay.matrix.shape.n;
    const int K = lay.matrix.shape.K, k2 = 2 * K, cb = lay.matrix.shape.cb;
    if (k <= 0 || n <= 0 || k % kHad || n % kHad || K < 1 || K > 8 || cb < 0 || cb > 2) {
        std::fprintf(stderr, "exl3_dense_tiny dequant: unsupported k=%d n=%d K=%d cb=%d\n", k, n, K, cb);
        return false;
    }
    const size_t elems = (size_t) k * (size_t) n;
    if (!ctx->inner_f16 || !ctx->f32_scratch || ctx->inner_elems < elems || ctx->f32_elems < elems) {
        std::fprintf(stderr, "exl3_dense_tiny dequant: scratch too small k=%d n=%d\n", k, n);
        return false;
    }
    const uint8_t* base = blob;
    Wave32ReconstructArgs ra;
    ra.m = make_wave32_mat(reinterpret_cast<const uint32_t*>(base + lay.matrix.trellis_off),
                           reinterpret_cast<const uint16_t*>(base + lay.matrix.suh_off),
                           reinterpret_cast<const uint16_t*>(base + lay.matrix.svh_off), k, n, k2, cb);
    ra.dst = ctx->inner_f16;
    ra.dst_stride = n;
    if (!supported_wave32(ra.m)) {
        std::fprintf(stderr, "exl3_dense_tiny dequant: Wave32 refuses k=%d n=%d k2=%d cb=%d\n", k, n, k2, cb);
        return false;
    }
    const hipStream_t hs = stream_v ? reinterpret_cast<hipStream_t>(stream_v) : ctx->stream;
    if (!launch_wave32_reconstruct_inner(ra, reinterpret_cast<cudaStream_t>(hs))) return false;
    const dim3 left_grid((unsigned) n, (unsigned) (k / kHad));
    exl3_dense_tiny_left_had_kernel<<<left_grid, kHad, 0, hs>>>(
        ctx->inner_f16, reinterpret_cast<const uint16_t*>(base + lay.matrix.suh_off), ctx->f32_scratch, k, n);
    if (!launch_checked("left_had")) return false;
    const dim3 right_grid((unsigned) k, (unsigned) (n / kHad));
    exl3_dense_tiny_right_had_kernel<<<right_grid, kHad, 0, hs>>>(
        ctx->f32_scratch, reinterpret_cast<const uint16_t*>(base + lay.matrix.svh_off), w16, k, n);
    return launch_checked("right_had");
}

bool tiny_gemm(void* raw, const uint16_t* x, const uint16_t* w, float* y, int64_t T, int64_t N, int64_t K,
               void* stream_v) {
    auto* ctx = static_cast<TinyDeviceCtx*>(raw);
    if (!ctx || !x || !w || !y || T <= 0 || N <= 0 || K <= 0) return false;
    ++ctx->gemm_calls;
    const hipStream_t hs = stream_v ? reinterpret_cast<hipStream_t>(stream_v) : ctx->stream;
    const int64_t total = T * N;
    const int threads = 256;
    const unsigned blocks = (unsigned) ((total + threads - 1) / threads);
    exl3_dense_tiny_gemm_kernel<<<blocks, threads, 0, hs>>>(x, w, y, T, N, K);
    return launch_checked("gemm");
}

Exl3DenseHooks tiny_hooks() {
    Exl3DenseHooks h;
    h.ctx = nullptr;
    h.resolve_dense = &tiny_resolve;
    h.dequant_dense_f16 = &tiny_dequant;
    h.gemm_f16 = &tiny_gemm;
    return h;
}

double max_rel_f32(const std::vector<float>& a, const std::vector<float>& b) {
    double mx = 0.0, num = 0.0;
    for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
        mx = std::max(mx, std::fabs((double) b[i]));
        num = std::max(num, std::fabs((double) a[i] - (double) b[i]));
    }
    return num / std::max(mx, 1e-12);
}

}  // namespace

int main(int argc, char** argv) {
    std::string stage = "tiny";
    std::string work_dir = "/tmp/exl3_dense_tiny_" + std::to_string((long long) getpid());
    std::string receipt_path;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--stage" && i + 1 < argc) stage = argv[++i];
        else if (a == "--work-dir" && i + 1 < argc) work_dir = argv[++i];
        else if (a == "--receipt" && i + 1 < argc) receipt_path = argv[++i];
    }
    std::string err;
    if (stage != "tiny") {
        std::fprintf(stderr, "exl3_dense_tiny_gate: only --stage tiny is supported\n");
        return 2;
    }
    const std::string pack_path = work_dir + "/dense_tiny.exl3pack";
    bool setup_ok = write_fixture(pack_path, err);
    if (!setup_ok) {
        std::fprintf(stderr, "exl3_dense_tiny_gate: fixture write failed: %s\n", err.c_str());
        return 2;
    }
    strata::exl3load::Exl3Pack pack;
    if (!strata::exl3load::load_exl3_pack(pack_path, pack, err)) {
        std::fprintf(stderr, "exl3_dense_tiny_gate: loader failed: %s\n", err.c_str());
        return 2;
    }
    check(pack.schema == strata::exl3load::Exl3PackSchema::CanonicalSingleFileV1 &&
              pack.matrices.size() == specs().size() + 1,
          "loader exposes tiny dense EXL3 matrices + half-step fixture");

    for (const auto& s : specs()) {
        const std::string name = s.name;
        DenseDequantLayout lay;
        check(resolve_dense_exl3_matrix_from_pack(pack, name, lay, err),
              "resolve dense matrix '" + name + "' [" + err + "]");
        std::vector<uint8_t> blob;
        check(read_range(pack_path, lay.blob_offset, lay.blob_bytes, blob, err),
              "read dense matrix blob '" + name + "' [" + err + "]");
        if (blob.size() != lay.blob_bytes) { check(false, "blob size mismatch '" + name + "'"); continue; }

        const int64_t k = lay.matrix.shape.k, n = lay.matrix.shape.n, T = 3;
        std::vector<uint16_t> x((size_t) T * (size_t) k);
        for (int64_t i = 0; i < T * k; ++i) {
            x[(size_t) i] = strata::kernels::f16_from_f32(0.2f * std::sin((float) i * 0.31f + 0.7f));
        }
        std::vector<uint16_t> w16_host((size_t) n * (size_t) k);
        std::vector<float> y_host((size_t) T * (size_t) n);
        HostDenseCtx hctx;
        hctx.pack = &pack;
        const Exl3DenseHooks hhooks = make_host_dense_hooks(&hctx);
        DensePromptRun hr;
        hr.name = name.c_str();
        hr.layout = &lay;
        hr.k = k; hr.n = n;
        hr.x = x.data();
        hr.rows = T;
        hr.w16 = w16_host.data();
        hr.w_capacity_bytes = w16_host.size() * 2u;
        hr.y = y_host.data();
        DenseRunStats hst;
        check(run_dense_exl3_matrix(hr, hhooks, hst, &err), "host ref dispatch '" + name + "' [" + err + "]");
        check(hst.dequant_calls == 1 && hst.gemm_calls == 1 && hctx.dequant_calls == 1 && hctx.gemm_calls == 1,
              "host ref dequant-once counts '" + name + "'");

        uint8_t* d_blob = nullptr;
        uint16_t *d_x = nullptr, *d_w16 = nullptr, *d_inner = nullptr;
        float *d_y = nullptr, *d_f32 = nullptr;
        bool ok = true;
        ok = ok && hip_alloc(&d_blob, blob.size(), "alloc blob");
        ok = ok && hip_alloc(&d_x, x.size() * 2, "alloc x");
        ok = ok && hip_alloc(&d_w16, w16_host.size() * 2, "alloc w16");
        ok = ok && hip_alloc(&d_inner, w16_host.size() * 2, "alloc inner");
        ok = ok && hip_alloc(&d_y, y_host.size() * 4, "alloc y");
        ok = ok && hip_alloc(&d_f32, w16_host.size() * 4, "alloc f32");
        if (ok) ok = hip_ok(hipMemcpy(d_blob, blob.data(), blob.size(), hipMemcpyHostToDevice), "copy blob");
        if (ok) ok = hip_ok(hipMemcpy(d_x, x.data(), x.size() * 2, hipMemcpyHostToDevice), "copy x");
        hipStream_t stream = nullptr;
        if (ok) ok = hip_ok(hipStreamCreate(&stream), "stream create");
        TinyDeviceCtx dctx;
        dctx.name = name;
        dctx.dev_blob = d_blob;
        dctx.dev_blob_bytes = blob.size();
        dctx.inner_f16 = d_inner;
        dctx.inner_elems = w16_host.size();
        dctx.f32_scratch = d_f32;
        dctx.f32_elems = w16_host.size();
        dctx.stream = stream;
        Exl3DenseHooks dhooks = tiny_hooks();
        dhooks.ctx = &dctx;
        DensePromptRun dr = hr;
        dr.x = d_x; dr.w16 = d_w16; dr.y = d_y; dr.stream = nullptr;
        DenseRunStats dst;
        if (ok) ok = run_dense_exl3_matrix(dr, dhooks, dst, &err);
        if (ok) ok = hip_ok(hipStreamSynchronize(stream), "stream sync");
        std::vector<float> y_dev((size_t) T * (size_t) n, 0.0f);
        if (ok) ok = hip_ok(hipMemcpy(y_dev.data(), d_y, y_dev.size() * 4, hipMemcpyDeviceToHost), "copy y");
        const double rel = ok ? max_rel_f32(y_dev, y_host) : 1.0;
        g_max_rel = std::max(g_max_rel, rel);
        g_dequant_calls += dst.dequant_calls;
        g_gemm_calls += dst.gemm_calls;
        std::printf("  dense %s (%dx%d K=%d cb=%d): host_vs_dev_rel=%.3e dequant=%lld gemm=%lld\n",
                    name.c_str(), (int) k, (int) n, s.k2 / 2, s.cb, rel, (long long) dst.dequant_calls,
                    (long long) dst.gemm_calls);
        check(ok, "device dispatch executes '" + name + "' [" + err + "]");
        check(dst.dequant_calls == 1 && dst.gemm_calls == 1 && dctx.resolve_calls == 1 &&
                  dctx.dequant_calls == 1 && dctx.gemm_calls == 1,
              "device dequant-once + resolve/dequant/gemm counts '" + name + "'");
        check(ok && rel <= 5e-3, "device output matches host ref rel<=5e-3 '" + name + "'");
        if (stream) { hipError_t e = hipStreamDestroy(stream); (void) e; }
        if (d_blob) hfree(d_blob);
        if (d_x) hfree(d_x); if (d_w16) hfree(d_w16); if (d_inner) hfree(d_inner);
        if (d_y) hfree(d_y); if (d_f32) hfree(d_f32);
    }

    // Fail-closed negctls (same resolver/run contract).
    {
        DenseDequantLayout lay;
        std::string e;
        check(!resolve_dense_exl3_matrix_from_pack(pack, "tiny.dense.half_step", lay, e) &&
                  e.find("half-step") != std::string::npos, "negctl: half-step dense matrix refused");
        check(!resolve_dense_exl3_matrix_from_pack(pack, "missing.matrix", lay, e) &&
                  e.find("not found") != std::string::npos, "negctl: missing dense matrix name refused");
        strata::exl3load::Exl3Pack p = pack;
        for (auto& m : p.matrices) {
            if (m.name == "tiny.dense.q") { m.blob_bytes -= 16; break; }
        }
        check(!resolve_dense_exl3_matrix_from_pack(p, "tiny.dense.q", lay, e) &&
                  e.find("blob_bytes") != std::string::npos, "negctl: wrong dense blob_bytes refused");
        strata::exl3load::Exl3Pack d = pack;
        const auto first = d.matrices[0];
        d.matrices.push_back(first);
        check(!resolve_dense_exl3_matrix_from_pack(d, first.name, lay, e) &&
                  e.find("duplicate") != std::string::npos, "negctl: duplicate dense matrix name refused");
    }

    std::error_code ec;
    std::filesystem::remove(pack_path, ec);
    const bool ok = g_fails == 0;
    std::printf("exl3_dense_tiny_gate: %d checks, %d failed, max_rel=%.3e dequant_calls=%lld gemm_calls=%lld\n",
                g_checks, g_fails, g_max_rel, (long long) g_dequant_calls, (long long) g_gemm_calls);
    if (!receipt_path.empty()) {
        std::ofstream r(receipt_path);
        if (r) {
            r << "{\n"
              << " \"gate\": \"exl3-dense-tiny\",\n"
              << " \"stage\": \"tiny\",\n"
              << " \"checks\": " << g_checks << ",\n"
              << " \"failed\": " << g_fails << ",\n"
              << " \"ok\": " << (ok ? "true" : "false") << ",\n"
              << " \"max_rel\": " << g_max_rel << ",\n"
              << " \"dequant_calls\": " << g_dequant_calls << ",\n"
              << " \"gemm_calls\": " << g_gemm_calls << ",\n"
              << " \"device_threshold\": 0.005,\n"
              << " \"matrices\": 3,\n"
              << " \"negctls\": 4\n"
              << "}\n";
        }
    }
    return ok ? 0 : 1;
}
