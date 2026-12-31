// tests/hip/exl3_dense_mlp_fullpath_gate.cu - node2/gfx1151 device tiny gate for dense-EXL3 MLP full-path
// (card bc7a5a).  Synthetic canonical UHX3PACK (128x256 gate/up, 256x128 down MLP shared-expert roles, no model/
// weights/downloads): loader host -> device dense dequant-once FP16 row-layout hook (Wave32 + Hadamard finish) ->
// FP16 GEMM -> swiglu_pair -> down GEMM, 2 chunks, repeated run bit-identical, host reference max_rel <= 5e-3,
// dequant_calls == gemm_calls == matrices*chunks (6), fail-closed negctls; writes JSON receipt (--receipt).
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
#include "strata/kernels/exl3_dense_dequant_f16.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/prefill/exl3_dense_callsite.hpp"
#include "strata/prefill/exl3_dense_loader_host.hpp"

using namespace strata::prefill::exl3;
using strata::kernels::exl3_dense::DeviceDequantCtx;
using strata::kernels::exl3_dense::device_dequant_hook;

namespace {

int g_checks = 0, g_fails = 0;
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
bool hip_alloc(T** p, size_t bytes, const char* what) {
    return hip_ok(hipMalloc(reinterpret_cast<void**>(p), bytes), what);
}
void hfree(void* p) { if (p) { hipError_t e = hipFree(p); (void) e; } }

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed ? seed : 0x9e3779b97f4a7c15ull) {}
    uint64_t next64() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
    uint32_t next32() { return (uint32_t) (next64() >> 16); }
    float uniform(float lo, float hi) { return lo + (hi - lo) * (float) (next32() & 0xffffffu) / 16777216.0f; }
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

bool write_fixture(const std::string& path, std::string& err) {
    using namespace strata::exl3pack;
    try {
        const std::filesystem::path p(path);
        if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path());
    } catch (const std::exception& e) { err = e.what(); return false; }
    const std::string cfg =
        "{\"model_type\":\"lfm3\",\"hidden_size\":128,\"intermediate_size\":256,\"num_hidden_layers\":1,"
        "\"num_attention_heads\":2,\"num_key_value_heads\":1,\"head_dim\":128,\"vocab_size\":256,"
        "\"norm_eps\":1e-05,\"layer_types\":[\"full_attention\"],\"tie_word_embeddings\":false}";
    PackWriter w;
    w.set_model_config_json(cfg);
    w.set_source_json("{\"tool\":\"exl3_dense_mlp_fullpath_gate\",\"synthetic\":true}");
    Rng rng(0x51f00d5eed1234abull);
    w.add_matrix(make_matrix(rng, kGate, 128, 256, 8, 2));
    w.add_matrix(make_matrix(rng, kUp, 128, 256, 16, 1));
    w.add_matrix(make_matrix(rng, kDown, 256, 128, 2, 2));
    w.add_matrix(make_matrix(rng, "tiny.dense.half_step", 128, 128, 3, 2));
    AuxFileInput tok;
    tok.name = "tokenizer.json";
    const std::string tok_json = "{\"model\":{\"type\":\"BPE\"},\"added_tokens\":[]}";
    tok.bytes.assign(tok_json.begin(), tok_json.end());
    w.add_aux_file(tok);
    return w.write(path, err);
}

bool read_range(const std::string& path, uint64_t off, uint64_t bytes, std::vector<uint8_t>& out, std::string& err) {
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

__global__ void fullpath_gemm_kernel(const uint16_t* x, const uint16_t* w, float* y, int64_t T, int64_t N, int64_t K) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * N) return;
    const int64_t t = i / N, n = i % N;
    float acc = 0.0f;
    for (int64_t k = 0; k < K; ++k)
        acc += strata::kernels::f32_from_f16(x[t * K + k]) * strata::kernels::f32_from_f16(w[n * K + k]);
    y[i] = acc;
}

__global__ void fullpath_swiglu_kernel(const float* g, const float* u, uint16_t* h16, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float a = g[i];
    h16[i] = strata::kernels::f16_from_f32(a / (1.0f + __expf(-a)) * u[i]);
}

bool launch_ok(const char* where) {
    const hipError_t e = hipGetLastError();
    if (e != hipSuccess) {
        std::fprintf(stderr, "mlp_fullpath %s: %s\n", where, hipGetErrorString(e));
        return false;
    }
    return true;
}

struct DevGemmCtx {
    int64_t calls = 0;
    hipStream_t stream = nullptr;
};
bool dev_gemm(void* raw, const uint16_t* x, const uint16_t* w, float* y, int64_t T, int64_t N, int64_t K, void*) {
    auto* c = static_cast<DevGemmCtx*>(raw);
    if (!c || !x || !w || !y || T <= 0 || N <= 0 || K <= 0) return false;
    ++c->calls;
    const int64_t total = T * N;
    const int threads = 256;
    const unsigned blocks = (unsigned) ((total + threads - 1) / threads);
    fullpath_gemm_kernel<<<blocks, threads, 0, c->stream>>>(x, w, y, T, N, K);
    return launch_ok("gemm");
}

struct HostGemmCtx { int64_t calls = 0; };
bool host_gemm(void* raw, const uint16_t* x, const uint16_t* w, float* y, int64_t T, int64_t N, int64_t K, void*) {
    auto* c = static_cast<HostGemmCtx*>(raw);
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

double max_rel_vals(const std::vector<float>& a, const std::vector<float>& b) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
        num = std::max(num, std::fabs((double) a[i] - (double) b[i]));
        den = std::max(den, std::fabs((double) b[i]));
    }
    return num / std::max(den, 1e-12);
}

struct RoleSpec { DenseProjectionRole role; const char* name; int k, n; };
const std::vector<RoleSpec>& roles() {
    static const std::vector<RoleSpec> r = {
        {DenseProjectionRole::MlpGate, kGate, 128, 256},
        {DenseProjectionRole::MlpUp, kUp, 128, 256},
        {DenseProjectionRole::MlpDown, kDown, 256, 128},
    };
    return r;
}

}  // namespace

int main(int argc, char** argv) {
    std::string work_dir = "/tmp/exl3_dense_mlp_fullpath_" + std::to_string((long long) getpid());
    std::string receipt_path;
    int64_t rows = 3, chunks = 2;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--work-dir" && i + 1 < argc) work_dir = argv[++i];
        else if (a == "--receipt" && i + 1 < argc) receipt_path = argv[++i];
        else if (a == "--rows" && i + 1 < argc) rows = std::atoll(argv[++i]);
        else if (a == "--chunks" && i + 1 < argc) chunks = std::atoll(argv[++i]);
    }
    const std::string pack_path = work_dir + "/mlp_fullpath.exl3pack";
    double device_max_rel = 0.0;
    std::string err;
    check(write_fixture(pack_path, err), "fixture pack writes [" + err + "]");
    strata::exl3load::Exl3Pack pack;
    check(strata::exl3load::load_exl3_pack(pack_path, pack, err), "loader accepts fixture pack [" + err + "]");
    const DenseProjectionGeometry geom{128, 256, 128, 256};
    Exl3DenseLoaderHost loader;
    check(build_exl3_dense_loader_host(pack, {{0, geom}}, loader, err),
          "loader host builds MLP layer [" + err + "]");
    check(loader.layers.size() == 1 && loader.layers[0].present[(size_t) DenseProjectionRole::MlpGate] &&
              loader.layers[0].present[(size_t) DenseProjectionRole::MlpUp] &&
              loader.layers[0].present[(size_t) DenseProjectionRole::MlpDown],
          "loader host exposes gate/up/down MLP bindings");
    if (g_fails) return 1;

    // Host reference sequence via loader host CPU hooks + CPU GEMM/swiglu.
    Exl3DenseLoaderHost hloader = loader;
    Exl3DensePrefillHost hh = make_exl3_dense_loader_host_hooks(&hloader);
    HostGemmCtx hgctx;
    Exl3EngineOps hops;
    hops.ctx = &hgctx;
    hops.gemm_f16 = &host_gemm;
    const int64_t T = rows, H = 128, F = 256;
    std::vector<float> host_out((size_t) T * (size_t) H, 0.0f);
    for (int64_t ch = 0; ch < chunks; ++ch) {
        std::vector<uint16_t> x((size_t) T * H);
        for (int64_t i = 0; i < T * H; ++i)
            x[(size_t) i] = strata::kernels::f16_from_f32(0.17f * std::sin((float) (i + ch * 37) * 0.23f + 0.4f));
        std::vector<float> sg((size_t) T * F), su((size_t) T * F), so((size_t) T * H);
        std::vector<uint16_t> sh((size_t) T * F), wg((size_t) F * H), wu((size_t) F * H), wd((size_t) H * F);
        DenseRunStats st; bool hd = false;
        check(try_dispatch_dense_callsite(&hh, 0, DenseProjectionRole::MlpGate, x.data(), sg.data(), T, 0, 0,
                                          wg.data(), wg.size() * 2u, nullptr, hops, &st, &hd, err) && hd &&
                  st.dequant_calls == 1 && st.gemm_calls == 1, "host ref gate [" + err + "]");
        check(try_dispatch_dense_callsite(&hh, 0, DenseProjectionRole::MlpUp, x.data(), su.data(), T, 0, 0,
                                          wu.data(), wu.size() * 2u, nullptr, hops, &st, &hd, err) && hd &&
                  st.dequant_calls == 1 && st.gemm_calls == 1, "host ref up [" + err + "]");
        for (int64_t i = 0; i < T * F; ++i) {
            const float a = sg[(size_t) i];
            sh[(size_t) i] = strata::kernels::f16_from_f32(a / (1.0f + std::exp(-a)) * su[(size_t) i]);
        }
        check(try_dispatch_dense_callsite(&hh, 0, DenseProjectionRole::MlpDown, sh.data(), so.data(), T, 0, 0,
                                          wd.data(), wd.size() * 2u, nullptr, hops, &st, &hd, err) && hd &&
                  st.dequant_calls == 1 && st.gemm_calls == 1, "host ref down [" + err + "]");
        for (size_t i = 0; i < host_out.size(); ++i) host_out[i] = so[i];   // last chunk compared (same x bits)
    }

    // Device sequence: 2 chunks x 3 MLP matrices => dequant_calls == gemm_calls == 6, repeat bit-identical.
    DeviceDequantCtx dctx;
    DeviceDequantCtx* pre = nullptr; (void) pre;
    Exl3DenseLoaderHost dloader = loader;
    Exl3DensePrefillHost dh = make_exl3_dense_loader_host_hooks(&dloader);
    dloader.dequant_hook = &device_dequant_hook;
    dloader.dequant_ctx = &dctx;
    dh = make_exl3_dense_loader_host_hooks(&dloader);
    check(validate_dense_prefill_host(dh, err), "device loader host hooks validate [" + err + "]");

    std::vector<std::vector<uint8_t>> blobs(3);
    std::vector<uint8_t*> d_blobs(3, nullptr);
    bool alloc_ok = true;
    for (size_t i = 0; i < roles().size(); ++i) {
        const auto& lay = loader.layers[0].layouts[(size_t) roles()[i].role];
        check(read_range(pack_path, lay.blob_offset, lay.blob_bytes, blobs[i], err),
              std::string("read blob ") + roles()[i].name);
        alloc_ok = alloc_ok && hip_alloc(&d_blobs[i], blobs[i].size(), "alloc blob");
        if (alloc_ok)
            alloc_ok = hip_ok(hipMemcpy(d_blobs[i], blobs[i].data(), blobs[i].size(), hipMemcpyHostToDevice),
                              "copy blob");
    }
    bool stage_ok = true;
    for (size_t i = 0; i < roles().size(); ++i) {
        std::string serr;
        stage_ok = stage_ok && exl3_dense_loader_stage_device_blob(&dloader, 0, roles()[i].role, d_blobs[i],
                                                                   blobs[i].size(), serr);
    }
    check(stage_ok, "loader host stages device blobs (scheduled device path)");
    const size_t scratch_elems = (size_t) 256 * 128;
    uint16_t* d_inner = nullptr;
    float* d_f32 = nullptr;
    alloc_ok = alloc_ok && hip_alloc(&d_inner, scratch_elems * 2, "alloc inner");
    alloc_ok = alloc_ok && hip_alloc(&d_f32, scratch_elems * 4, "alloc f32");
    dctx.inner_f16 = d_inner; dctx.inner_elems = scratch_elems;
    dctx.f32_scratch = d_f32; dctx.f32_elems = scratch_elems;
    hipStream_t stream = nullptr;
    alloc_ok = alloc_ok && hip_ok(hipStreamCreate(&stream), "stream");
    dctx.default_stream = stream;
    DevGemmCtx dgctx; dgctx.stream = stream;
    Exl3EngineOps dops; dops.ctx = &dgctx; dops.gemm_f16 = &dev_gemm;

    auto sync_stream = [](hipStream_t s) { return hipStreamSynchronize(s) == hipSuccess; };
    auto run_device_sequence = [&](int64_t ch_sel, std::vector<float>& out_host) -> bool {
        uint16_t* d_x = nullptr; uint16_t* d_sh = nullptr;
        float *d_sg = nullptr, *d_su = nullptr, *d_sout = nullptr;
        uint16_t *d_wg = nullptr, *d_wu = nullptr, *d_wd = nullptr;
        bool ok = true;
        ok = ok && hip_alloc(&d_x, (size_t) T * H * 2, "d_x");
        ok = ok && hip_alloc(&d_sh, (size_t) T * F * 2, "d_sh");
        ok = ok && hip_alloc(&d_sg, (size_t) T * F * 4, "d_sg");
        ok = ok && hip_alloc(&d_su, (size_t) T * F * 4, "d_su");
        ok = ok && hip_alloc(&d_sout, (size_t) T * H * 4, "d_sout");
        ok = ok && hip_alloc(&d_wg, (size_t) F * H * 2, "d_wg");
        ok = ok && hip_alloc(&d_wu, (size_t) F * H * 2, "d_wu");
        ok = ok && hip_alloc(&d_wd, (size_t) H * F * 2, "d_wd");
        std::vector<uint16_t> x((size_t) T * H);
        for (int64_t i = 0; i < T * H; ++i)
            x[(size_t) i] = strata::kernels::f16_from_f32(0.17f * std::sin((float) (i + ch_sel * 37) * 0.23f + 0.4f));
        if (ok) ok = hip_ok(hipMemcpy(d_x, x.data(), x.size() * 2, hipMemcpyHostToDevice), "copy x");
        DenseRunStats st; bool hd = false;
        const uint8_t *sb_g = nullptr, *sb_u = nullptr, *sb_d = nullptr;
        uint64_t sbn_g = 0, sbn_u = 0, sbn_d = 0;
        bool sch_ok = dh.scheduled_dense_blob != nullptr &&
                      dh.scheduled_dense_blob(dh.ctx, 0, DenseProjectionRole::MlpGate, &sb_g, &sbn_g) &&
                      dh.scheduled_dense_blob(dh.ctx, 0, DenseProjectionRole::MlpUp, &sb_u, &sbn_u) &&
                      dh.scheduled_dense_blob(dh.ctx, 0, DenseProjectionRole::MlpDown, &sb_d, &sbn_d);
        check(sch_ok && sb_g == d_blobs[0] && sb_u == d_blobs[1] && sb_d == d_blobs[2],
              "loader host scheduled hook returns staged device pointers");
        if (ok) ok = try_dispatch_dense_callsite(&dh, 0, DenseProjectionRole::MlpGate, d_x, d_sg, T, 0, 0, d_wg,
                                                 (size_t) F * H * 2, stream, dops, &st, &hd, err, sb_g, sbn_g);
        bool ok_g = ok && hd && st.dequant_calls == 1 && st.gemm_calls == 1;
        check(ok_g, "device gate dispatch dequant-once/GEMM-once [" + err + "]");
        if (ok_g) ok = try_dispatch_dense_callsite(&dh, 0, DenseProjectionRole::MlpUp, d_x, d_su, T, 0, 0, d_wu,
                                                   (size_t) F * H * 2, stream, dops, &st, &hd, err, sb_u, sbn_u);
        bool ok_u = ok && hd && st.dequant_calls == 1 && st.gemm_calls == 1;
        check(ok_u, "device up dispatch dequant-once/GEMM-once [" + err + "]");
        if (ok_u) {
            const int64_t total = T * F;
            const int threads = 256;
            const unsigned blocks = (unsigned) ((total + threads - 1) / threads);
            fullpath_swiglu_kernel<<<blocks, threads, 0, stream>>>(d_sg, d_su, d_sh, total);
            ok = launch_ok("swiglu");
        }
        bool ok_d = false;
        if (ok) {
            ok = try_dispatch_dense_callsite(&dh, 0, DenseProjectionRole::MlpDown, d_sh, d_sout, T, 0, 0, d_wd,
                                             (size_t) H * F * 2, stream, dops, &st, &hd, err, sb_d, sbn_d);
            ok_d = ok && hd && st.dequant_calls == 1 && st.gemm_calls == 1;
            check(ok_d, "device down dispatch dequant-once/GEMM-once [" + err + "]");
        }
        if (ok_d && sync_stream(stream)) {
            out_host.assign((size_t) T * H, 0.0f);
            ok = hip_ok(hipMemcpy(out_host.data(), d_sout, out_host.size() * 4, hipMemcpyDeviceToHost), "copy y");
        } else {
            ok = false;
        }
        if (d_x) hfree(d_x); if (d_sh) hfree(d_sh);
        if (d_sg) hfree(d_sg); if (d_su) hfree(d_su); if (d_sout) hfree(d_sout);
        if (d_wg) hfree(d_wg); if (d_wu) hfree(d_wu); if (d_wd) hfree(d_wd);
        return ok;
    };

    std::vector<float> dev_out1, dev_out2;
    bool dev1 = false, dev2 = false;
    int64_t measured_deq = 0, measured_gemm = 0;
    bool measured_repeat = false;
    int measured_negctls = 0;
    if (alloc_ok) {
        // run chunks times by resetting counters per chunk; sequences already computed for last chunk x bits
        dctx.dequant_calls = 0; dgctx.calls = 0;
        for (int64_t ch = 0; ch < chunks; ++ch) {
            std::vector<float> tmp;
            dev1 = run_device_sequence(ch, tmp);
            if (ch == chunks - 1) dev_out1 = tmp;
        }
        const int64_t dq1 = dctx.dequant_calls, gm1 = dgctx.calls;
        measured_deq = dq1; measured_gemm = gm1;
        dctx.dequant_calls = 0; dgctx.calls = 0;
        dev2 = run_device_sequence(chunks - 1, dev_out2);
        check(dev1 && dev2, "device MLP sequence executes (2 chunks + repeat)");
        check(dq1 == 3 * chunks && gm1 == 3 * chunks,
              "device dequant-once/gemm counts == matrices*chunks (6)");
        check(dctx.dequant_calls == 3 && dgctx.calls == 3, "repeat sequence dequant-once/gemm once per matrix");
        measured_repeat = dev_out1.size() == dev_out2.size() &&
                          std::memcmp(dev_out1.data(), dev_out2.data(), dev_out1.size() * sizeof(float)) == 0;
        check(measured_repeat, "device repeated sequence bit-identical");
        const double rel = max_rel_vals(dev_out1, host_out);
        device_max_rel = rel;
        check(rel <= 5e-3, "device full MLP output matches host reference max_rel <= 5e-3");
        // fail-closed device hook negctls: short scratch / null blob / null output / unsupported geometry.
        DeviceDequantCtx bad;
        bad.inner_f16 = d_inner; bad.inner_elems = 16;
        bad.f32_scratch = d_f32; bad.f32_elems = 16;
        const auto& glay = loader.layers[0].layouts[(size_t) DenseProjectionRole::MlpGate];
        bool n1 = !device_dequant_hook(&bad, d_blobs[0], glay, d_inner, stream);
        check(n1, "device dequant short scratch refused fail-closed");
        DeviceDequantCtx good = dctx; good.dequant_calls = 0;
        bool n2 = !device_dequant_hook(&good, nullptr, glay, d_inner, stream);
        check(n2, "device dequant null blob refused fail-closed");
        bool n3 = !device_dequant_hook(&good, d_blobs[0], glay, nullptr, stream);
        check(n3, "device dequant null output refused fail-closed");
        DenseDequantLayout badlay = glay;
        badlay.matrix.shape.k = 64;
        bool n4 = !device_dequant_hook(&good, d_blobs[0], badlay, d_inner, stream);
        check(n4, "device dequant non-128 geometry refused fail-closed");
        // scheduled device blob negctls: short/null staging refused, short scheduled dispatch refused.
        std::string nerr;
        bool n5 = !exl3_dense_loader_stage_device_blob(&dloader, 0, DenseProjectionRole::MlpGate, d_blobs[0],
                                                       blobs[0].size() - 1, nerr);
        check(n5, "device gate short scheduled device blob staging refused fail-closed [" + nerr + "]");
        nerr.clear();
        bool n6 = !exl3_dense_loader_stage_device_blob(&dloader, 0, DenseProjectionRole::MlpGate, nullptr,
                                                       blobs[0].size(), nerr);
        check(n6, "device gate null scheduled device blob staging refused fail-closed [" + nerr + "]");
        const uint8_t* sb_cur = nullptr;
        uint64_t sb_cur_n = 0;
        bool sb_lookup = dh.scheduled_dense_blob != nullptr &&
                         dh.scheduled_dense_blob(dh.ctx, 0, DenseProjectionRole::MlpGate, &sb_cur, &sb_cur_n) &&
                         sb_cur == d_blobs[0] && sb_cur_n == blobs[0].size();
        DenseRunStats st_short;
        bool hd_short = true;
        std::string e_short;
        const bool n7 = sb_lookup &&
            !try_dispatch_dense_callsite(&dh, 0, DenseProjectionRole::MlpGate,
                                         reinterpret_cast<const uint16_t*>(d_inner),
                                         reinterpret_cast<float*>(d_f32), 1, 0, 0, d_inner,
                                         (size_t) 256 * 128 * 2, stream, dops, &st_short, &hd_short, e_short,
                                         sb_cur, sb_cur_n - 1);
        check(n7 && !hd_short, "device gate short scheduled device blob dispatch refused fail-closed [" + e_short + "]");
        // Direct device API blob-layout/bounds negctls (no OOB dereference).
        DenseDequantLayout shortlay = glay;
        shortlay.blob_bytes = glay.blob_bytes - 1;
        bool n8 = !device_dequant_hook(&good, d_blobs[0], shortlay, d_inner, stream);
        check(n8, "device dequant layout blob_bytes mismatch refused fail-closed");
        DenseDequantLayout ooblay = glay;
        ooblay.matrix.trellis_off = glay.blob_bytes;
        bool n9 = !device_dequant_hook(&good, d_blobs[0], ooblay, d_inner, stream);
        check(n9, "device dequant layout offset past blob_bytes refused fail-closed");
        check(good.dequant_calls == 0, "device dequant failed calls leave dequant_calls untouched");
        measured_negctls = (n1 ? 1 : 0) + (n2 ? 1 : 0) + (n3 ? 1 : 0) + (n4 ? 1 : 0) + (n5 ? 1 : 0) +
                           (n6 ? 1 : 0) + (n7 ? 1 : 0) + (n8 ? 1 : 0) + (n9 ? 1 : 0);
    }
    const bool ok = g_fails == 0;
    std::printf("exl3_dense_mlp_fullpath_gate: %d checks, %d failed, dequant_calls=%lld gemm_calls=%lld\n",
                g_checks, g_fails, (long long) (ok ? dctx.dequant_calls : 0), (long long) dgctx.calls);
    if (!receipt_path.empty()) {
        std::ofstream r(receipt_path);
        if (r) {
            r << "{\n \"gate\": \"exl3-dense-mlp-fullpath\",\n \"kind\": \"exl3_dense_mlp_fullpath_device\",\n"
              << " \"ok\": " << (ok ? "true" : "false") << ",\n \"checks\": " << g_checks
              << ",\n \"failed\": " << g_fails << ",\n \"max_rel\": " << device_max_rel
              << ",\n \"matrices\": 3,\n \"chunks\": " << chunks << ",\n \"dequant_calls\": "
              << measured_deq << ",\n \"gemm_calls\": " << measured_gemm
              << ",\n \"repeat_bitwise\": " << (measured_repeat ? "true" : "false")
              << ",\n \"device_threshold\": 0.005,\n \"negctls\": " << measured_negctls
              << ",\n \"negctls_ok\": " << (measured_negctls == 9 ? "true" : "false") << "\n}\n";
        }
    }
    if (stream) { hipError_t e = hipStreamDestroy(stream); (void) e; }
    for (auto* p : d_blobs) hfree(p);
    hfree(d_inner); hfree(d_f32);
    std::error_code ec; std::filesystem::remove(pack_path, ec);
    return ok ? 0 : 1;
}
