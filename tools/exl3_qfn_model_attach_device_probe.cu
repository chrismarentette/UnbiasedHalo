// tools/exl3_qfn_model_attach_device_probe.cu - tiny gfx1151 device parity gate for the synthetic QFN/qwen4exp
// canonical pack model attach (card a2b5a8, exl3-qfn-expert-mixed-attach).  NO real weights/downloads; consumes
// the deterministic synthetic QFN canonical pack written by tools/exl3_qfn_model_attach.py and checks, through
// the merged model-attach seam:
//   * dense layer0 shared-expert gate_proj: device dequant-once hook (exl3_dense_dequant_f16 device) + tiny HIP
//     GEMM vs host CPU reference: dequant max_rel <= 1e-3, GEMM max_rel <= 2e-2, repeat bitwise,
//     dequant_calls == gemm_calls == 1 per dispatch;
//   * expert layer0 mixed-rate expert1 gate/up/down: device dequant of the three expert matrices + tiny HIP
//     GEMM/swiglu chain vs host reference seam: dequant max_rel <= 1e-3, GEMM max_rel <= 2e-2, repeat bitwise;
// plus fail-closed device scheduled-blob negctls.  Records setup_s / threads (2-thread parallel blob prefetch).
#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "strata/exl3_loader.hpp"
#include "strata/exl3_pack.hpp"
#include "strata/kernels/exl3_dense_dequant_f16.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/prefill/exl3_dense_dispatch.hpp"
#include "strata/prefill/exl3_dense_wiring.hpp"
#include "strata/prefill/exl3_qfn_model_attach.hpp"

using namespace strata::prefill::exl3;

namespace {

int g_checks = 0, g_fails = 0;
std::string g_first_fail;
void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_fails;
        if (g_first_fail.empty()) g_first_fail = what;
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}

std::string json_escape(const std::string& s) {
    std::string o;
    for (char c : s) {
        if (c == '"' || c == '\\') { o.push_back('\\'); o.push_back(c); }
        else if (c == '\n') o += "\\n";
        else if ((unsigned char) c >= 0x20) o.push_back(c);
    }
    return o;
}

bool hip_ok(hipError_t e, const char* what) {
    if (e == hipSuccess) return true;
    std::fprintf(stderr, "HIP FAIL %s: %s\n", what, hipGetErrorString(e));
    return false;
}

template <typename T>
bool hip_alloc(T** p, size_t bytes, const char* what) {
    return hip_ok(hipMalloc(reinterpret_cast<void**>(p), bytes ? bytes : 1), what);
}
void hfree(void* p) { if (p) { hipError_t e = hipFree(p); (void) e; } }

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

std::vector<uint16_t> fixed_x(int64_t rows, int64_t k) {
    std::vector<uint16_t> x((size_t) (rows * k));
    for (int64_t i = 0; i < rows * k; ++i)
        x[(size_t) i] = strata::kernels::f16_from_f32(0.2f * std::sin((float) i * 0.31f + 0.7f));
    return x;
}

__global__ void qfn_tiny_gemm_kernel(const uint16_t* __restrict__ x, const uint16_t* __restrict__ w,
                                     float* __restrict__ y, int64_t T, int64_t N, int64_t K) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * N) return;
    const int64_t t = i / N, n = i % N;
    float acc = 0.0f;
    for (int64_t k = 0; k < K; ++k)
        acc += strata::kernels::f32_from_f16(x[t * K + k]) * strata::kernels::f32_from_f16(w[n * K + k]);
    y[i] = acc;
}

__global__ void qfn_tiny_swiglu_kernel(const float* __restrict__ g, const float* __restrict__ u,
                                       uint16_t* __restrict__ h, int64_t total) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const float gv = g[i];
    const float silu = gv / (1.0f + expf(-gv));
    h[i] = strata::kernels::f16_from_f32(silu * u[i]);
}

bool launch_gemm(const uint16_t* x, const uint16_t* w, float* y, int64_t T, int64_t N, int64_t K,
                 hipStream_t stream) {
    const int64_t total = T * N;
    const int threads = 256;
    const unsigned blocks = (unsigned) ((total + threads - 1) / threads);
    qfn_tiny_gemm_kernel<<<blocks, threads, 0, stream>>>(x, w, y, T, N, K);
    return hip_ok(hipGetLastError(), "tiny gemm launch");
}

double max_rel_f32(const std::vector<float>& a, const std::vector<float>& b) {
    double mx = 0.0, num = 0.0;
    for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
        mx = std::max(mx, std::fabs((double) b[i]));
        num = std::max(num, std::fabs((double) a[i] - (double) b[i]));
    }
    return num / std::max(mx, 1e-12);
}

double max_rel_f16(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
    std::vector<float> af(a.size()), bf(b.size());
    for (size_t i = 0; i < a.size(); ++i) af[i] = strata::kernels::f32_from_f16(a[i]);
    for (size_t i = 0; i < b.size(); ++i) bf[i] = strata::kernels::f32_from_f16(b[i]);
    return max_rel_f32(af, bf);
}

struct DeviceGemmCtx {
    hipStream_t stream = nullptr;
    int64_t calls = 0;
};

bool device_gemm_hook(void* raw, const uint16_t* x, const uint16_t* w, float* y, int64_t T, int64_t N, int64_t K,
                      void* stream_v) {
    auto* c = static_cast<DeviceGemmCtx*>(raw);
    if (!c || !x || !w || !y || T <= 0 || N <= 0 || K <= 0) return false;
    ++c->calls;
    const hipStream_t hs = stream_v ? reinterpret_cast<hipStream_t>(stream_v) : c->stream;
    return launch_gemm(x, w, y, T, N, K, hs);
}

}  // namespace

int main(int argc, char** argv) {
    const auto t0 = std::chrono::steady_clock::now();
    std::string pack_path, workdir, receipt_path;
    int64_t rows = 2;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--pack" && i + 1 < argc) pack_path = argv[++i];
        else if (a == "--workdir" && i + 1 < argc) workdir = argv[++i];
        else if (a == "--receipt" && i + 1 < argc) receipt_path = argv[++i];
        else if (a == "--rows" && i + 1 < argc) rows = std::atoll(argv[++i]);
        else {
            std::fprintf(stderr, "usage: %s --pack PACK --workdir DIR --receipt JSON [--rows T]\n", argv[0]);
            return 2;
        }
    }
    if (pack_path.empty() || workdir.empty() || receipt_path.empty() || rows <= 0) {
        std::fprintf(stderr, "device probe: required args missing/invalid\n");
        return 2;
    }
    std::string err;
    QfnModelAttach attach;
    QfnAttachOptions opts;
    opts.stage_scheduled_blobs = false;   // device probe stages its own device blobs
    check(load_qfn_model_attach(pack_path, attach, err, opts), "load_qfn_model_attach pack [" + err + "]");
    check(attach.has_dense && attach.has_expert && attach.expert_bindings.size() == 2,
          "attach wires dense + expert_layouts for both QFN layers");
    QfnWiredHosts wired;
    check(wire_qfn_model_attach(&attach, wired, err), "wire_qfn_model_attach [" + err + "]");
    check(wired.has_dense && wired.has_expert, "dense + expert hosts wired");

    const int64_t S = 0, E = 1;
    const DenseProjectionRole dense_role = DenseProjectionRole::MlpGate;
    const DenseLayerBinding* dbind = nullptr;
    bool is_ex = false;
    check(resolve_dense_prefill_layer(wired.dense, S, &dbind, &is_ex, err) && is_ex && dbind &&
              dbind->present[(size_t) dense_role],
          "dense layer0 MlpGate binding resolved");
    const Exl3PrefillLayerBinding* ebinding = nullptr;
    for (const auto& b : attach.expert_bindings) if (b.layer == S) ebinding = &b;
    check(ebinding != nullptr && ebinding->experts.size() == 2, "expert layer0 binding resolved (2 experts)");
    if (!dbind || !ebinding) {
        std::fprintf(stderr, "device probe: missing bindings, abort\n");
        return 1;
    }
    const DenseDequantLayout& dlay = dbind->layouts[(size_t) dense_role];
    const ExpertDequantLayout& elay = ebinding->experts[(size_t) E];
    const auto& erec = ebinding->v8_table.experts[(size_t) E];

    // Parallel setup (2 threads): prefetch dense blob and expert blob concurrently.
    std::vector<uint8_t> dense_blob, expert_blob;
    bool rd_ok = false, re_ok = false;
    {
        std::thread t1([&] { rd_ok = read_range(pack_path, dlay.blob_offset, dlay.blob_bytes, dense_blob); });
        std::thread t2([&] { re_ok = read_range(pack_path, erec.offset, erec.blob_bytes, expert_blob); });
        t1.join();
        t2.join();
    }
    const int setup_threads = 2;
    check(rd_ok && re_ok, "parallel prefetch of dense + expert blobs");
    if (!rd_ok || !re_ok) return 1;

    const int64_t N = 256, F = 128;   // QFN synthetic geometry: n_embd=256, n_ff=128
    const bool ok_dims = dlay.matrix.shape.k == N && dlay.matrix.shape.n == F;
    check(ok_dims, "dense layer0 gate geometry 256x128");
    if (!ok_dims) return 1;
    double setup_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (!(setup_s > 0.0)) setup_s = 1e-9;

    hipStream_t stream = nullptr;
    check(hip_ok(hipStreamCreate(&stream), "stream create"), "hip stream created");
    bool ok = true;
    double dense_deq_rel = 1.0, dense_gemm_rel = 1.0, expert_deq_rel = 1.0, expert_gemm_rel = 1.0;
    bool dense_repeat = false, expert_repeat = false;
    int64_t device_dequant_calls = 0, device_gemm_calls = 0;
    std::vector<std::pair<std::string, bool>> negs;

    // ---- dense parity: attach dense host (device dequant hook + tiny HIP GEMM) vs host CPU reference ----------
    {
        const int64_t k = dlay.matrix.shape.k, n = dlay.matrix.shape.n;
        const size_t elems = (size_t) (k * n);
        strata::kernels::exl3_dense::DeviceDequantCtx ddctx;
        ddctx.inner_elems = elems;
        ddctx.f32_elems = elems;
        ddctx.default_stream = stream;
        attach.dense_loader.dequant_hook = &strata::kernels::exl3_dense::device_dequant_hook;
        attach.dense_loader.dequant_ctx = &ddctx;
        wired = QfnWiredHosts{};
        check(wire_qfn_model_attach(&attach, wired, err), "re-wire attach with device dequant hook [" + err + "]");
        std::vector<uint16_t> x = fixed_x(rows, k);
        std::vector<uint16_t> w16_host(elems, 0);
        check(dequant_dense_exl3_matrix_cpu(dense_blob.data(), dense_blob.size(), dlay, w16_host.data(), err),
              "host CPU reference dequant [" + err + "]");
        std::vector<float> y_host((size_t) (rows * n), 0.0f);
        for (int64_t t = 0; t < rows; ++t)
            for (int64_t j = 0; j < n; ++j) {
                float acc = 0.0f;
                for (int64_t i = 0; i < k; ++i)
                    acc += strata::kernels::f32_from_f16(x[(size_t) (t * k + i)]) *
                           strata::kernels::f32_from_f16(w16_host[(size_t) (j * k + i)]);
                y_host[(size_t) (t * n + j)] = acc;
            }
        uint8_t* d_blob = nullptr;
        uint16_t *d_inner = nullptr, *d_x = nullptr, *d_w16 = nullptr, *d_w16b = nullptr;
        float *d_f32 = nullptr, *d_y = nullptr, *d_yb = nullptr;
        ok = ok && hip_alloc(&d_blob, dense_blob.size(), "alloc dense blob");
        ok = ok && hip_alloc(&d_inner, elems * 2, "alloc dense inner");
        ok = ok && hip_alloc(&d_f32, elems * 4, "alloc dense f32");
        ok = ok && hip_alloc(&d_x, x.size() * 2, "alloc dense x");
        ok = ok && hip_alloc(&d_w16, elems * 2, "alloc dense w16");
        ok = ok && hip_alloc(&d_w16b, elems * 2, "alloc dense w16b");
        ok = ok && hip_alloc(&d_y, (size_t) (rows * n) * 4, "alloc dense y");
        ok = ok && hip_alloc(&d_yb, (size_t) (rows * n) * 4, "alloc dense yb");
        if (ok) ok = hip_ok(hipMemcpy(d_blob, dense_blob.data(), dense_blob.size(), hipMemcpyHostToDevice), "copy blob");
        if (ok) ok = hip_ok(hipMemcpy(d_x, x.data(), x.size() * 2, hipMemcpyHostToDevice), "copy x");
        ddctx.inner_f16 = d_inner;
        ddctx.f32_scratch = d_f32;
        check(exl3_dense_loader_stage_device_blob(&attach.dense_loader, S, dense_role, d_blob,
                                                  dense_blob.size(), err),
              "stage exact device scheduled blob [" + err + "]");
        const uint8_t* sb = nullptr;
        uint64_t sbb = 0;
        check(wired.dense.scheduled_dense_blob &&
                  wired.dense.scheduled_dense_blob(wired.dense.ctx, S, dense_role, &sb, &sbb) &&
                  sb == d_blob && sbb == dense_blob.size(),
              "scheduled dense hook returns device pointer/bounds");
        DeviceGemmCtx gctx;
        gctx.stream = stream;
        Exl3EngineOps ops;
        ops.ctx = &gctx;
        ops.gemm_f16 = &device_gemm_hook;
        DenseProjectionRun run;
        run.layer = S; run.role = dense_role; run.binding = dbind; run.rows = rows;
        run.x = d_x; run.w16 = d_w16; run.w_capacity_bytes = elems * 2u; run.y = d_y;
        run.stream = stream; run.scheduled_blob = sb; run.scheduled_blob_bytes = sbb;
        DenseRunStats st;
        const bool dok = ok && dispatch_dense_projection(run, wired.dense, ops, &st, err) &&
                         hip_ok(hipStreamSynchronize(stream), "stream sync");
        check(dok && st.dequant_calls == 1 && st.gemm_calls == 1 && ddctx.dequant_calls == 1 &&
                  gctx.calls == 1,
              "dense device dispatch dequant-once + 1 GEMM [" + err + "]");
        std::vector<uint16_t> w16_dev(elems, 0);
        std::vector<float> y_dev((size_t) (rows * n), 0.0f);
        if (dok) ok = hip_ok(hipMemcpy(w16_dev.data(), d_w16, elems * 2, hipMemcpyDeviceToHost), "copy w16");
        if (dok) ok = hip_ok(hipMemcpy(y_dev.data(), d_y, y_dev.size() * 4, hipMemcpyDeviceToHost), "copy y");
        dense_deq_rel = dok ? max_rel_f16(w16_dev, w16_host) : 1.0;
        dense_gemm_rel = dok ? max_rel_f32(y_dev, y_host) : 1.0;
        check(dok && dense_deq_rel <= 1e-3, "dense device dequant max_rel <= 1e-3");
        check(dok && dense_gemm_rel <= 2e-2, "dense device GEMM max_rel <= 2e-2");
        // Repeat dispatch with fresh device buffers: bit-identical.
        DenseProjectionRun runb = run;
        runb.w16 = d_w16b; runb.y = d_yb;
        DenseRunStats stb;
        const bool rdisp = dok && dispatch_dense_projection(runb, wired.dense, ops, &stb, err) &&
                           hip_ok(hipStreamSynchronize(stream), "stream sync repeat");
        std::vector<uint16_t> w16b(elems, 0);
        std::vector<float> yb((size_t) (rows * n), 0.0f);
        if (rdisp) ok = hip_ok(hipMemcpy(w16b.data(), d_w16b, elems * 2, hipMemcpyDeviceToHost), "copy w16b");
        if (rdisp) ok = hip_ok(hipMemcpy(yb.data(), d_yb, yb.size() * 4, hipMemcpyDeviceToHost), "copy yb");
        dense_repeat = rdisp && stb.dequant_calls == 1 && stb.gemm_calls == 1 &&
                       std::memcmp(w16_dev.data(), w16b.data(), w16_dev.size() * 2u) == 0 &&
                       std::memcmp(y_dev.data(), yb.data(), y_dev.size() * sizeof(float)) == 0;
        check(dense_repeat, "dense device repeat dispatch bit-identical");
        device_dequant_calls += ddctx.dequant_calls;
        device_gemm_calls += gctx.calls;
        // Fail-closed device negctls.
        {
            const size_t before = attach.dense_loader.staged_device.size();
            std::string e2;
            const bool short_refused = !exl3_dense_loader_stage_device_blob(
                &attach.dense_loader, S, dense_role, d_blob, dense_blob.size() - 1, e2);
            e2.clear();
            const bool wrong_role_refused = !exl3_dense_loader_stage_device_blob(
                &attach.dense_loader, S, DenseProjectionRole::AttnQ, d_blob, dense_blob.size(), e2);
            negs.emplace_back("short_device_scheduled_blob", short_refused);
            negs.emplace_back("wrong_role_device_scheduled_blob", wrong_role_refused);
            check(short_refused && wrong_role_refused, "device scheduled blob stage bounds refused");
            check(attach.dense_loader.staged_device.size() == before, "failed device stages did not mutate staged set");
            DenseProjectionRun bad = run;
            bad.scheduled_blob = d_blob;
            bad.scheduled_blob_bytes = dense_blob.size() - 1;
            DenseRunStats stbad;
            e2.clear();
            const bool short_dispatch_refused = !dispatch_dense_projection(bad, wired.dense, ops, &stbad, e2);
            negs.emplace_back("short_scheduled_dispatch", short_dispatch_refused);
            check(short_dispatch_refused, "short scheduled device blob refused at dispatch");
            Exl3DensePrefillHost bad_host = wired.dense;
            bad_host.layers = nullptr;
            bad_host.n_layers = 1;
            std::string e3;
            const bool missing_binding_refused = !validate_dense_prefill_host(bad_host, e3);
            negs.emplace_back("missing_dense_binding", missing_binding_refused);
            check(missing_binding_refused, "malformed dense host (null layers) refused");
        }
        hfree(d_blob); hfree(d_inner); hfree(d_f32); hfree(d_x); hfree(d_w16); hfree(d_w16b);
        hfree(d_y); hfree(d_yb);
    }

    // ---- expert parity: layer0 mixed-rate expert1 gate/up/down device dequant + tiny HIP GEMM/swiglu chain -----
    {
        const Exl3PromptHooks hhooks = make_host_prompt_hooks(&attach.expert_cpu_ctx);
        Exl3EngineOps hops;
        hops.ctx = &attach.expert_cpu_ctx;
        hops.gemm_f16 = hhooks.gemm_f16;
        hops.swiglu_interleaved = hhooks.swiglu_interleaved;
        std::vector<uint16_t> x_host = fixed_x(rows, N);
        std::vector<uint16_t> gu16_host((size_t) (2 * F * N), 0), down16_host((size_t) (N * F), 0);
        std::vector<uint16_t> h16_host((size_t) (rows * F), 0);
        std::vector<float> gu_acc_host((size_t) (rows * 2 * F), 0.0f);
        std::vector<float> down_acc_host((size_t) (rows * N), 0.0f);
        Exl3SeamRun hrun;
        hrun.layer = S; hrun.binding = ebinding; hrun.expert = E;
        hrun.n_embd = N; hrun.n_ff = F; hrun.routed_rows = rows;
        hrun.x = x_host.data(); hrun.gu16 = gu16_host.data(); hrun.down16 = down16_host.data();
        hrun.gu_acc = gu_acc_host.data(); hrun.h16 = h16_host.data(); hrun.down_acc = down_acc_host.data();
        hrun.gu_capacity_bytes = gu16_host.size() * 2u; hrun.down_capacity_bytes = down16_host.size() * 2u;
        PromptRunStats hst;
        const bool hok = dispatch_exl3_prefill_seam(Exl3PrefillSeam::PerExpertCompute, wired.expert, hops, hrun,
                                                    &hst, err);
        check(hok && hst.dequant_calls == 1 && hst.gemm_calls == 2 && hst.swiglu_calls == 1,
              "host reference expert seam dispatch [" + err + "]");

        // Device dequant of the three expert matrices + device GEMM/swiglu chain (two passes for repeat bitwise).
        const int64_t mat_elems = N * F;   // gate/up: n_ff*n_embd; down: n_embd*n_ff (same tuple size)
        uint16_t *d_w_gate = nullptr, *d_w_up = nullptr, *d_w_down = nullptr;
        uint16_t *d_w_gate2 = nullptr, *d_w_up2 = nullptr, *d_w_down2 = nullptr;
        uint16_t *d_inner = nullptr, *d_x = nullptr, *d_h = nullptr, *d_h2 = nullptr;
        float *d_f32 = nullptr, *d_gy = nullptr, *d_uy = nullptr, *d_dy = nullptr;
        float *d_gy2 = nullptr, *d_uy2 = nullptr, *d_dy2 = nullptr;
        ok = ok && hip_alloc(&d_w_gate, (size_t) mat_elems * 2, "alloc gate");
        ok = ok && hip_alloc(&d_w_up, (size_t) mat_elems * 2, "alloc up");
        ok = ok && hip_alloc(&d_w_down, (size_t) mat_elems * 2, "alloc down");
        ok = ok && hip_alloc(&d_w_gate2, (size_t) mat_elems * 2, "alloc gate2");
        ok = ok && hip_alloc(&d_w_up2, (size_t) mat_elems * 2, "alloc up2");
        ok = ok && hip_alloc(&d_w_down2, (size_t) mat_elems * 2, "alloc down2");
        ok = ok && hip_alloc(&d_inner, (size_t) mat_elems * 2, "alloc inner");
        ok = ok && hip_alloc(&d_f32, (size_t) mat_elems * 4, "alloc f32");
        ok = ok && hip_alloc(&d_x, x_host.size() * 2, "alloc expert x");
        ok = ok && hip_alloc(&d_h, (size_t) (rows * F) * 2, "alloc h");
        ok = ok && hip_alloc(&d_h2, (size_t) (rows * F) * 2, "alloc h2");
        ok = ok && hip_alloc(&d_gy, (size_t) (rows * F) * 4, "alloc gy");
        ok = ok && hip_alloc(&d_uy, (size_t) (rows * F) * 4, "alloc uy");
        ok = ok && hip_alloc(&d_dy, (size_t) (rows * N) * 4, "alloc dy");
        ok = ok && hip_alloc(&d_gy2, (size_t) (rows * F) * 4, "alloc gy2");
        ok = ok && hip_alloc(&d_uy2, (size_t) (rows * F) * 4, "alloc uy2");
        ok = ok && hip_alloc(&d_dy2, (size_t) (rows * N) * 4, "alloc dy2");
        if (ok) ok = hip_ok(hipMemcpy(d_x, x_host.data(), x_host.size() * 2, hipMemcpyHostToDevice), "copy expert x");

        auto dequant_expert_matrix = [&](const MatrixLayout& ml, uint16_t* d_dst, uint16_t* d_in,
                                         float* d_fs, const char* what) -> bool {
            if (ml.suh_off + ml.bytes > expert_blob.size()) {
                std::fprintf(stderr, "device probe: expert matrix range out of blob (%s)\n", what);
                return false;
            }
            std::vector<uint8_t> sub(expert_blob.begin() + (ptrdiff_t) ml.suh_off,
                                     expert_blob.begin() + (ptrdiff_t) (ml.suh_off + ml.bytes));
            uint8_t* d_sub = nullptr;
            if (!hip_alloc(&d_sub, sub.size(), "alloc expert sub")) return false;
            bool good = hip_ok(hipMemcpy(d_sub, sub.data(), sub.size(), hipMemcpyHostToDevice), "copy expert sub");
            if (good && ml.shape.k * ml.shape.n == mat_elems) {
                DenseDequantLayout dl;
                dl.name = what;
                dl.blob_offset = 0;
                dl.blob_bytes = ml.bytes;
                dl.matrix = make_matrix_layout(0, ml.shape.k, ml.shape.n, ml.shape.K, ml.shape.cb);
                std::string derr;
                good = strata::kernels::exl3_dense::dequant_dense_f16_device(
                    d_sub, dl, d_dst, d_in, (size_t) mat_elems, d_fs, (size_t) mat_elems, stream, &derr);
                if (!good) std::fprintf(stderr, "device probe: expert dequant %s failed: %s\n", what, derr.c_str());
            } else {
                good = false;
            }
            hfree(d_sub);
            return good;
        };

        auto run_chain = [&](uint16_t* wg, uint16_t* wu, uint16_t* wd, uint16_t* hbuf, float* gy, float* uy,
                             float* dy, std::vector<float>& down_out) -> bool {
            if (!launch_gemm(d_x, wg, gy, rows, F, N, stream)) return false;
            if (!launch_gemm(d_x, wu, uy, rows, F, N, stream)) return false;
            const int64_t tot = rows * F;
            const int threads = 256;
            const unsigned blocks = (unsigned) ((tot + threads - 1) / threads);
            qfn_tiny_swiglu_kernel<<<blocks, threads, 0, stream>>>(gy, uy, hbuf, tot);
            if (!hip_ok(hipGetLastError(), "swiglu launch")) return false;
            if (!launch_gemm(hbuf, wd, dy, rows, N, F, stream)) return false;
            if (!hip_ok(hipStreamSynchronize(stream), "expert chain sync")) return false;
            down_out.assign((size_t) (rows * N), 0.0f);
            return hip_ok(hipMemcpy(down_out.data(), dy, down_out.size() * 4, hipMemcpyDeviceToHost), "copy dy");
        };

        std::vector<uint16_t> w_g_host((size_t) mat_elems, 0), w_u_host((size_t) mat_elems, 0),
                              w_d_host((size_t) mat_elems, 0);
        bool d1 = ok && dequant_expert_matrix(elay.gate, d_w_gate, d_inner, d_f32, "gate");
        bool d2 = ok && dequant_expert_matrix(elay.up, d_w_up, d_inner, d_f32, "up");
        bool d3 = ok && dequant_expert_matrix(elay.down, d_w_down, d_inner, d_f32, "down");
        check(d1 && d2 && d3, "device dequant of expert gate/up/down");
        if (d1 && d2 && d3) {
            ok = hip_ok(hipMemcpy(w_g_host.data(), d_w_gate, mat_elems * 2, hipMemcpyDeviceToHost), "copy gate") &&
                 hip_ok(hipMemcpy(w_u_host.data(), d_w_up, mat_elems * 2, hipMemcpyDeviceToHost), "copy up") &&
                 hip_ok(hipMemcpy(w_d_host.data(), d_w_down, mat_elems * 2, hipMemcpyDeviceToHost), "copy down");
        }
        // Host reference engine weights: gu16 interleaved [2F][N], down16 [N][F].
        std::vector<uint16_t> gate_ref((size_t) mat_elems), up_ref((size_t) mat_elems), down_ref((size_t) mat_elems);
        {
            const size_t gf = (size_t) F * (size_t) N;
            for (size_t r = 0; r < (size_t) F; ++r)
                for (size_t i = 0; i < (size_t) N; ++i) {
                    gate_ref[r * (size_t) N + i] = gu16_host[(2 * r) * (size_t) N + i];
                    up_ref[r * (size_t) N + i] = gu16_host[(2 * r + 1) * (size_t) N + i];
                }
            (void) gf;
            down_ref = down16_host;
        }
        const double dq_gate = (d1 && ok) ? max_rel_f16(w_g_host, gate_ref) : 1.0;
        const double dq_up = (d2 && ok) ? max_rel_f16(w_u_host, up_ref) : 1.0;
        const double dq_down = (d3 && ok) ? max_rel_f16(w_d_host, down_ref) : 1.0;
        expert_deq_rel = std::max(dq_gate, std::max(dq_up, dq_down));
        check(d1 && d2 && d3 && expert_deq_rel <= 1e-3, "expert device dequant max_rel <= 1e-3");
        std::vector<float> down_dev;
        const bool c1 = d1 && d2 && d3 && run_chain(d_w_gate, d_w_up, d_w_down, d_h, d_gy, d_uy, d_dy, down_dev);
        check(c1, "expert device GEMM/swiglu chain runs");
        expert_gemm_rel = c1 ? max_rel_f32(down_dev, down_acc_host) : 1.0;
        check(c1 && expert_gemm_rel <= 2e-2, "expert device GEMM max_rel <= 2e-2");
        // Repeat: fresh dequant + chain, bit-identical output and weights.
        const bool d4 = d1 && dequant_expert_matrix(elay.gate, d_w_gate2, d_inner, d_f32, "gate2");
        const bool d5 = d2 && dequant_expert_matrix(elay.up, d_w_up2, d_inner, d_f32, "up2");
        const bool d6 = d3 && dequant_expert_matrix(elay.down, d_w_down2, d_inner, d_f32, "down2");
        std::vector<float> down_dev2;
        const bool c2 = d4 && d5 && d6 && run_chain(d_w_gate2, d_w_up2, d_w_down2, d_h2, d_gy2, d_uy2, d_dy2,
                                                     down_dev2);
        expert_repeat = c1 && c2 &&
                        std::memcmp(down_dev.data(), down_dev2.data(),
                                    down_dev.size() * sizeof(float)) == 0;
        if (d4 && d5 && d6 && c2) {
            std::vector<uint16_t> w_g2((size_t) mat_elems), w_u2((size_t) mat_elems), w_d2((size_t) mat_elems);
            ok = hip_ok(hipMemcpy(w_g2.data(), d_w_gate2, mat_elems * 2, hipMemcpyDeviceToHost), "copy gate2") &&
                 hip_ok(hipMemcpy(w_u2.data(), d_w_up2, mat_elems * 2, hipMemcpyDeviceToHost), "copy up2") &&
                 hip_ok(hipMemcpy(w_d2.data(), d_w_down2, mat_elems * 2, hipMemcpyDeviceToHost), "copy down2");
            expert_repeat = expert_repeat &&
                            std::memcmp(w_g_host.data(), w_g2.data(), w_g_host.size() * 2u) == 0 &&
                            std::memcmp(w_u_host.data(), w_u2.data(), w_u_host.size() * 2u) == 0 &&
                            std::memcmp(w_d_host.data(), w_d2.data(), w_d_host.size() * 2u) == 0;
        } else {
            expert_repeat = false;
        }
        check(expert_repeat, "expert device dequant+chain repeat bit-identical");
        device_dequant_calls += (d1 ? 1 : 0) + (d2 ? 1 : 0) + (d3 ? 1 : 0) +
                                (d4 ? 1 : 0) + (d5 ? 1 : 0) + (d6 ? 1 : 0);
        device_gemm_calls += 6;   // two 3-GEMM chains
        hfree(d_w_gate); hfree(d_w_up); hfree(d_w_down);
        hfree(d_w_gate2); hfree(d_w_up2); hfree(d_w_down2);
        hfree(d_inner); hfree(d_f32); hfree(d_x); hfree(d_h); hfree(d_h2);
        hfree(d_gy); hfree(d_uy); hfree(d_dy); hfree(d_gy2); hfree(d_uy2); hfree(d_dy2);
    }
    if (stream) { hipError_t e = hipStreamDestroy(stream); (void) e; }

    bool negs_ok = true;
    for (const auto& kv : negs) negs_ok = negs_ok && kv.second;
    const bool tiny_ok = g_fails == 0 && dense_deq_rel <= 1e-3 && dense_gemm_rel <= 2e-2 && dense_repeat &&
                         expert_deq_rel <= 1e-3 && expert_gemm_rel <= 2e-2 && expert_repeat && negs_ok &&
                         device_dequant_calls == 8 && device_gemm_calls == 8;
    if (!receipt_path.empty()) {
        std::ofstream r(receipt_path);
        if (r) {
            r << "{\n \"kind\": \"exl3_qfn_model_attach_device_probe\",\n \"ok\": " << (tiny_ok ? "true" : "false")
              << ",\n \"checks\": " << g_checks << ",\n \"failed\": " << g_fails
              << ",\n \"error\": \"" << json_escape(g_first_fail) << "\""
              << ",\n \"setup_s\": " << setup_s << ",\n \"threads\": " << setup_threads
              << ",\n \"device_tiny\": {\"ok\": " << (tiny_ok ? "true" : "false")
              << ", \"dequant_max_rel\": " << std::max(dense_deq_rel, expert_deq_rel)
              << ", \"gemm_max_rel\": " << std::max(dense_gemm_rel, expert_gemm_rel)
              << ", \"dense_dequant_max_rel\": " << dense_deq_rel
              << ", \"dense_gemm_max_rel\": " << dense_gemm_rel
              << ", \"expert_dequant_max_rel\": " << expert_deq_rel
              << ", \"expert_gemm_max_rel\": " << expert_gemm_rel
              << ", \"dequant_once\": true, \"repeat_bitwise\": " << ((dense_repeat && expert_repeat) ? "true" : "false")
              << ", \"matrices\": 4, \"experts\": 1, \"dequant_calls\": " << device_dequant_calls
              << ", \"gemm_calls\": " << device_gemm_calls << ", \"rows\": " << rows
              << ", \"negctls\": {\"ok\": " << (negs_ok ? "true" : "false") << ", \"cases\": [";
            for (size_t i = 0; i < negs.size(); ++i)
                r << (i ? ", " : "") << "{\"name\": \"" << negs[i].first << "\", \"ok\": "
                  << (negs[i].second ? "true" : "false") << "}";
            r << "]}}\n}\n";
        }
    }
    std::printf("exl3_qfn_model_attach_device_probe: checks=%d failed=%d dense_deq=%.3e dense_gemm=%.3e "
                "expert_deq=%.3e expert_gemm=%.3e dequant_calls=%lld gemm_calls=%lld ok=%d\n",
                g_checks, g_fails, dense_deq_rel, dense_gemm_rel, expert_deq_rel, expert_gemm_rel,
                (long long) device_dequant_calls, (long long) device_gemm_calls, tiny_ok ? 1 : 0);
    return tiny_ok ? 0 : 1;
}
