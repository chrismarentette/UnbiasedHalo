// tests/hip/exl3_w3_integration_gate.cu - node2/gfx1151 device gate for the EXL3 W3 integration seam (card 6f3272).
// Runs ONLY inside an orchestrator-approved node2 window; the bounded tiny synthetic fixture is generated in code
// (no full model/weights).  Stages:
//   --stage tiny   : 1-expert 128x128 canonical pack -> loader -> v8 resolve -> prompt dequant-once FP16 ->
//                    gate/up GEMM -> swiglu -> down GEMM vs host reference; Wave32 gemv T=1/T=4 parity.
//   --stage subset : 2-expert mixed-rate v8 pack -> both experts end-to-end, placement/peer/graph-plan policy,
//                    real HIP graph capture/instantiate/replay of the device hook sequence, refusals/negctls.
//   --stage all    : runs both stages.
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

#include "exl3_w3_fixture.hpp"
#include "exl3_wave32_ref.hpp"
#include "strata/prefill/exl3_integration.hpp"
#include "strata/prefill/exl3_prompt_graph.hpp"

using namespace strata::prefill::exl3;
using namespace strata::kernels::exl3_w32;

namespace {

int g_checks = 0;
int g_fails = 0;
int64_t g_last_graph_nodes = 0;
bool g_last_graph_bitwise = false;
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
    if (!p) return;
    hipError_t e = hipFree(p);
    (void) e;
}

double max_rel_f32(const std::vector<float>& a, const std::vector<float>& b) {
    double mx = 0.0, num = 0.0;
    for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
        mx = std::max(mx, std::fabs((double) b[i]));
        num = std::max(num, std::fabs((double) a[i] - (double) b[i]));
    }
    return num / std::max(mx, 1e-12);
}

double max_rel_ref(const std::vector<float>& a, const std::vector<double>& b) {
    double mx = 0.0, num = 0.0;
    for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
        mx = std::max(mx, std::fabs(b[i]));
        num = std::max(num, std::fabs((double) a[i] - b[i]));
    }
    return num / std::max(mx, 1e-12);
}

struct DeviceFixture {
    std::string pack_path;
    strata::exl3load::Exl3Pack pack;
    std::vector<V8LayerTable> layers;
    std::vector<V8LayerSummary> sums;
    struct Staged {
        int64_t layer, expert;
        std::vector<uint8_t> host_blob;
        uint8_t* dev_blob = nullptr;
    };
    std::vector<Staged> staged;
    std::vector<uint8_t> dense_host;
    ~DeviceFixture() {
        for (auto& s : staged) if (s.dev_blob) hfree(s.dev_blob);
    }
    bool stage_expert(int64_t layer, int64_t expert, std::string& err) {
        for (auto& s : staged)
            if (s.layer == layer && s.expert == expert) return true;
        const auto* lay = pack.expert_layouts.empty() ? nullptr : &pack.expert_layouts[0];
        for (const auto& l : pack.expert_layouts) if ((int64_t) l.layer == layer) { lay = &l; break; }
        if (!lay || expert < 0 || expert >= (int64_t) lay->records.size()) {
            err = "stage_expert: unknown (layer,expert)";
            return false;
        }
        const auto& r = lay->records[(size_t) expert];
        Staged s;
        s.layer = layer;
        s.expert = expert;
        if (!load_pack_range(pack, r.offset, r.blob_bytes, s.host_blob, err)) return false;
        if (!hip_alloc(&s.dev_blob, s.host_blob.size(), "hipMalloc blob")) return false;
        if (!hip_ok(hipMemcpy(s.dev_blob, s.host_blob.data(), s.host_blob.size(), hipMemcpyHostToDevice),
                    "hipMemcpy blob")) {
            hfree(s.dev_blob);
            s.dev_blob = nullptr;
            return false;
        }
        staged.push_back(std::move(s));
        return true;
    }
};

bool run_device_prompt(DeviceFixture& fx, int64_t layer, int64_t expert, int64_t T, std::vector<float>& out,
                       int64_t& graph_nodes_out, bool& graph_bitwise_out, std::string& err) {
    const strata::exl3load::Exl3ExpertLayoutDesc* desc = nullptr;
    for (const auto& l : fx.pack.expert_layouts)
        if ((int64_t) l.layer == layer) desc = &l;
    if (!desc) { err = "missing expert layer"; return false; }
    const int64_t N = desc->n_embd, F = desc->n_ff;
    ExpertDequantLayout lay;
    PackedExpertHook ph;
    if (!resolve_expert_layout_from_pack(fx.pack, layer, expert, lay, &ph, err)) return false;
    if (!fx.stage_expert(layer, expert, err)) return false;
    DeviceFixture::Staged* staged_ptr = nullptr;
    for (auto& s : fx.staged) if (s.layer == layer && s.expert == expert) staged_ptr = &s;
    if (!staged_ptr) { err = "staged blob missing"; return false; }
    DeviceFixture::Staged& staged = *staged_ptr;

    // Deterministic input x [T][N] FP16 bits.
    std::vector<uint16_t> x_host((size_t) T * N);
    for (int64_t i = 0; i < T * N; ++i) {
        const float v = 0.25f * std::sin((float) i * 0.37f + 0.5f);
        x_host[(size_t) i] = strata::kernels::f16_from_f32(v);
    }
    // Host reference via the CPU hooks.
    HostPackPromptCtx hctx;
    hctx.pack = &fx.pack;
    const Exl3PromptHooks hhooks = make_host_prompt_hooks(&hctx);
    std::vector<uint16_t> r_gu16((size_t) 2 * F * N), r_down16((size_t) N * F), r_h16((size_t) T * F);
    std::vector<float> r_gu_acc((size_t) T * 2 * F), r_down_acc((size_t) T * N);
    PromptRun hr;
    hr.layer = layer; hr.expert = expert; hr.layout = &lay; hr.n_embd = N; hr.n_ff = F;
    hr.gu_capacity_bytes = r_gu16.size() * 2; hr.down_capacity_bytes = r_down16.size() * 2;
    hr.x = x_host.data(); hr.routed_rows = T;
    hr.gu16 = r_gu16.data(); hr.down16 = r_down16.data();
    hr.gu_acc = r_gu_acc.data(); hr.h16 = r_h16.data(); hr.down_acc = r_down_acc.data();
    PromptRunStats hst;
    if (!run_exl3_prompt_expert(hr, hhooks, hst, &err)) { err = "host ref: " + err; return false; }

    // Device allocations (host prepare zone, outside any capture).
    uint16_t *d_x = nullptr, *d_gu16 = nullptr, *d_down16 = nullptr, *d_h16 = nullptr;
    uint16_t* d_inner = nullptr;
    float *d_gu_acc = nullptr, *d_down_acc = nullptr, *d_f32 = nullptr;
    bool ok = true;
    const size_t elems = (size_t) N * F;
    ok = ok && hip_alloc(&d_x, x_host.size() * 2, "alloc x");
    ok = ok && hip_alloc(&d_gu16, (size_t) 2 * F * N * 2, "alloc gu16");
    ok = ok && hip_alloc(&d_down16, (size_t) N * F * 2, "alloc down16");
    ok = ok && hip_alloc(&d_h16, (size_t) T * F * 2, "alloc h16");
    ok = ok && hip_alloc(&d_inner, elems * 2, "alloc inner");
    ok = ok && hip_alloc(&d_gu_acc, (size_t) T * 2 * F * 4, "alloc gu_acc");
    ok = ok && hip_alloc(&d_down_acc, (size_t) T * N * 4, "alloc down_acc");
    ok = ok && hip_alloc(&d_f32, elems * 4, "alloc f32 scratch");
    if (ok) ok = hip_ok(hipMemcpy(d_x, x_host.data(), x_host.size() * 2, hipMemcpyHostToDevice), "copy x");
    hipStream_t stream = nullptr;
    if (ok) ok = hip_ok(hipStreamCreate(&stream), "stream create");

    Exl3DeviceExpertEntry entry{layer, expert, staged.dev_blob, staged.host_blob.size()};
    Exl3DevicePromptCtx dctx;
    dctx.experts = &entry;
    dctx.n_experts = 1;
    dctx.inner_f16 = d_inner;
    dctx.inner_elems = elems;
    dctx.f32_scratch = d_f32;
    dctx.f32_elems = elems;
    dctx.stream = stream;
    const Exl3PromptHooks dhooks = make_exl3_device_prompt_hooks(&dctx);
    PromptRun dr = hr;
    dr.x = d_x;
    dr.gu16 = d_gu16;
    dr.down16 = d_down16;
    dr.gu_acc = d_gu_acc;
    dr.h16 = d_h16;
    dr.down_acc = d_down_acc;
    dr.stream = stream;
    PromptRunStats dst;
    if (ok) {
        ok = run_exl3_prompt_expert(dr, dhooks, dst, &err);
        if (!ok) err = "device prompt: " + err;
    }
    if (ok) ok = hip_ok(hipStreamSynchronize(stream), "stream sync");
    std::vector<float> dev_out((size_t) T * N, 0.0f);
    if (ok) ok = hip_ok(hipMemcpy(dev_out.data(), d_down_acc, dev_out.size() * 4, hipMemcpyDeviceToHost),
                        "copy down_acc");

    const double rel = ok ? max_rel_f32(dev_out, r_down_acc) : 1.0;
    std::printf("  device prompt (layer=%lld expert=%lld T=%lld): dequant_calls=%lld gemm=%lld swiglu=%lld "
                "host_vs_dev_rel=%.3e\n",
                (long long) layer, (long long) expert, (long long) T, (long long) dst.dequant_calls,
                (long long) dst.gemm_calls, (long long) dst.swiglu_calls, rel);
    check(ok, "device prompt path executes [" + err + "]");
    check(dst.dequant_calls == 1 && dst.gemm_calls == 2 && dst.swiglu_calls == 1 &&
              dctx.dequant_calls == 1 && dctx.resolve_calls == 1 && dctx.gemm_calls == 2 &&
              dctx.swiglu_calls == 1,
          "device path dequantizes W once per expert, 2 GEMMs + 1 swiglu");
    check(ok && rel <= 5e-3, "device prompt output matches host reference (rel <= 5e-3)");

    // Capture the downstream device hook sequence (post-resolve host prepare zone) in a real HIP graph.
    graph_nodes_out = 0;
    graph_bitwise_out = false;
    if (ok) {
        // Re-run dequant into the same gu16/down16 scratch inside a capture (pre-resolved blob pointer).
        std::vector<float> cap_out((size_t) T * N, 0.0f);
        hipGraph_t graph = nullptr;
        hipGraphExec_t gexec = nullptr;
        hipError_t ce = hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal);
        bool cap_ok = hip_ok(ce, "begin capture");
        if (cap_ok) {
            cap_ok = dhooks.dequant_expert_f16(dhooks.ctx, staged.dev_blob, lay, d_gu16, d_down16, stream);
            if (cap_ok) cap_ok = dhooks.gemm_f16(dhooks.ctx, d_x, d_gu16, d_gu_acc, T, 2 * F, N, stream);
            if (cap_ok) cap_ok = dhooks.swiglu_interleaved(dhooks.ctx, d_gu_acc, d_h16, T, F, stream);
            if (cap_ok) cap_ok = dhooks.gemm_f16(dhooks.ctx, d_h16, d_down16, d_down_acc, T, N, F, stream);
        }
        hipError_t ee = cap_ok ? hipStreamEndCapture(stream, &graph) : hipErrorCapturedEvent;
        if (cap_ok) cap_ok = hip_ok(ee, "end capture");
        size_t nn = 0;
        if (cap_ok) cap_ok = hip_ok(hipGraphGetNodes(graph, nullptr, &nn), "graph node count");
        graph_nodes_out = (int64_t) nn;
        g_last_graph_nodes = graph_nodes_out;
        const auto gv = validate_exl3_captured_nodes(nn);
        check(cap_ok && gv.ok, "captured HIP graph node count passes 8192-node guard [" + gv.error + "]");
        if (cap_ok) cap_ok = hip_ok(hipGraphInstantiate(&gexec, graph, nullptr, nullptr, 0), "instantiate");
        if (cap_ok) cap_ok = hip_ok(hipGraphLaunch(gexec, stream), "graph launch");
        if (cap_ok) cap_ok = hip_ok(hipStreamSynchronize(stream), "graph sync");
        if (cap_ok) cap_ok = hip_ok(hipMemcpy(cap_out.data(), d_down_acc, cap_out.size() * 4, hipMemcpyDeviceToHost),
                                    "copy cap_out");
        check(cap_ok, "HIP graph capture/instantiate/replay succeeds");
        graph_bitwise_out = cap_ok && std::memcmp(cap_out.data(), dev_out.data(), cap_out.size() * 4) == 0;
        g_last_graph_bitwise = graph_bitwise_out;
        check(graph_bitwise_out, "captured graph replay is bitwise identical to non-captured prompt output");
        if (gexec) { hipError_t e = hipGraphExecDestroy(gexec); (void) e; }
        if (graph) { hipError_t e = hipGraphDestroy(graph); (void) e; }
    }

    // Wave32 gemv decode/verify parity (T=1 and T=4) on this expert's gate matrix.
    if (ok) {
        const MatrixLayout& gm = lay.gate;
        const int gk = (int) gm.shape.k, gn = (int) gm.shape.n, gk2 = 2 * gm.shape.K, gcb = gm.shape.cb;
        // Host copies for the independent/arithmetic reference.
        const size_t tr_bytes = (size_t) gm.bytes - 2 * (size_t) gk - 2 * (size_t) gn;
        std::vector<uint32_t> tr(tr_bytes / 4);
        std::memcpy(tr.data(), staged.host_blob.data() + gm.trellis_off, tr.size() * 4);
        std::vector<uint16_t> suh((size_t) gk), svh((size_t) gn);
        std::memcpy(suh.data(), staged.host_blob.data() + gm.suh_off, suh.size() * 2);
        std::memcpy(svh.data(), staged.host_blob.data() + gm.svh_off, svh.size() * 2);
        std::vector<float> xv((size_t) gk), yv((size_t) 4 * gn);
        for (int i = 0; i < gk; ++i) xv[(size_t) i] = 0.2f * std::cos((float) i * 0.21f + 0.3f);
        // Reuse d_x/d_down_acc? allocate separated device buffers for T=4.
        float *dx = nullptr, *dy = nullptr;
        bool wok = hip_alloc(&dx, (size_t) 4 * gk * 4, "alloc wave x") &&
                   hip_alloc(&dy, (size_t) 4 * gn * 4, "alloc wave y");
        if (wok) {
            std::vector<float> x4((size_t) 4 * gk);
            for (int t = 0; t < 4; ++t)
                for (int i = 0; i < gk; ++i)
                    x4[(size_t) t * gk + i] = 0.2f * std::cos((float) (i + 17 * t) * 0.21f + 0.3f);
            wok = hip_ok(hipMemcpy(dx, x4.data(), x4.size() * 4, hipMemcpyHostToDevice), "copy wave x");
            Wave32Args wa;
            wa.m = make_wave32_mat(reinterpret_cast<const uint32_t*>(staged.dev_blob + gm.trellis_off),
                                   reinterpret_cast<const uint16_t*>(staged.dev_blob + gm.suh_off),
                                   reinterpret_cast<const uint16_t*>(staged.dev_blob + gm.svh_off),
                                   gk, gn, gk2, gcb);
            wa.x = dx;
            wa.x_stride = gk;
            wa.y = dy;
            wa.y_stride = gn;
            wa.T = 4;
            wok = wok && launch_wave32_gemv(wa, stream);
            wok = wok && hip_ok(hipStreamSynchronize(stream), "wave sync");
            std::vector<float> ydev((size_t) 4 * gn);
            wok = wok && hip_ok(hipMemcpy(ydev.data(), dy, ydev.size() * 4, hipMemcpyDeviceToHost), "copy wave y");
            if (wok) {
                const auto ymodel = exl3_w32_test::wave32_model_gemv(tr, suh, svh, gk, gn, gk2, gcb, x4, 4);
                const double wrel = max_rel_f32(ydev, ymodel);
                std::printf("  Wave32 gemv T=4 gate %dx%d K=%d cb=%d rel=%.3e\n", gk, gn, gk2 / 2, gcb, wrel);
                check(wrel <= 1e-3, "Wave32 gemv T=4 matches host arithmetic model (rel <= 1e-3)");
                // T=1 per token bitwise equals T=4 row.
                bool t1_bitwise = true;
                for (int t = 0; t < 4; ++t) {
                    Wave32Args w1 = wa;
                    w1.x = dx + (size_t) t * gk;
                    w1.T = 1;
                    wok = wok && launch_wave32_gemv(w1, stream);
                    if (!wok) { t1_bitwise = false; break; }
                    if (!hip_ok(hipStreamSynchronize(stream), "wave T1 sync")) { t1_bitwise = false; break; }
                    std::vector<float> y1((size_t) gn);
                    if (!hip_ok(hipMemcpy(y1.data(), dy, y1.size() * 4, hipMemcpyDeviceToHost), "copy y1")) {
                        t1_bitwise = false; break;
                    }
                    if (std::memcmp(y1.data(), ydev.data() + (size_t) t * gn, y1.size() * 4) != 0) t1_bitwise = false;
                }
                check(t1_bitwise, "Wave32 gemv T=4 bitwise equals T=1 per token");
            } else {
                check(false, "Wave32 gemv launch/copy");
            }
        } else {
            check(false, "Wave32 gemv alloc");
        }
        if (dx) hfree(dx);
        if (dy) hfree(dy);
    }

    // Negative controls: resolver unknown expert, corrupt layout, too-small scratch.
    {
        const uint8_t* b = nullptr; uint64_t nb = 0;
        check(!exl3_device_resolve_expert(&dctx, layer, expert + 7, &b, &nb), "negctl: unknown expert resolver refused");
        ExpertDequantLayout bad = lay;
        bad.gate.bytes -= 4;
        uint16_t* tmp = nullptr; (void) tmp;
        const int64_t before = dctx.dequant_calls;
        check(!dhooks.dequant_expert_f16(dhooks.ctx, staged.dev_blob, bad, d_gu16, d_down16, stream) &&
                  dctx.dequant_calls == before + 1,
              "negctl: corrupt expert layout refused by dequant hook");
        dctx.inner_elems = 1;
        check(!dhooks.dequant_expert_f16(dhooks.ctx, staged.dev_blob, lay, d_gu16, d_down16, stream),
              "negctl: too-small dequant scratch refused");
        dctx.inner_elems = elems;
    }

    if (d_inner) hfree(d_inner);
    if (d_f32) hfree(d_f32);
    if (d_x) hfree(d_x);
    if (d_gu16) hfree(d_gu16);
    if (d_down16) hfree(d_down16);
    if (d_h16) hfree(d_h16);
    if (d_gu_acc) hfree(d_gu_acc);
    if (d_down_acc) hfree(d_down_acc);
    if (stream) { hipError_t e = hipStreamDestroy(stream); (void) e; }
    out = dev_out;
    return g_fails == 0;
}

bool run_stage(const std::string& stage, const std::string& work_dir) {
    const bool tiny = stage == "tiny" || stage == "all";
    const bool subset = stage == "subset" || stage == "all";
    if (!tiny && !subset) {
        std::fprintf(stderr, "unknown stage '%s' (use tiny|subset|all)\n", stage.c_str());
        return false;
    }
    hipDeviceProp_t prop{};
    if (!hip_ok(hipGetDeviceProperties(&prop, 0), "get device props")) return false;
    std::printf("device=%s arch=%s\n", prop.name, prop.gcnArchName);
    if (std::strstr(prop.gcnArchName, "gfx1151") == nullptr) {
        std::fprintf(stderr, "FAIL: this gate is gfx1151-only, found %s\n", prop.gcnArchName);
        return false;
    }
    std::string err;
    int64_t graph_nodes = 0;
    bool graph_bitwise = false;
    double rel = 0.0;
    int experts_run = 0;
    int64_t blob_bytes = 0;

    for (const bool is_subset : {false, true}) {
        if (is_subset && !subset) continue;
        if (!is_subset && !tiny) continue;
        exl3_w3_fixture::Spec spec;
        spec.n_embd = 128;
        spec.n_ff = 128;
        spec.n_experts = is_subset ? 2 : 1;
        spec.mixed = is_subset;
        DeviceFixture fx;
        fx.pack_path = work_dir + "/exl3_w3_" + (is_subset ? "subset" : "tiny") + "_" +
                       std::to_string((long long) getpid()) + ".exl3pack";
        check(exl3_w3_fixture::write_pack(fx.pack_path, spec, err), "fixture writes [" + err + "]");
        check(strata::exl3load::load_exl3_pack(fx.pack_path, fx.pack, err), "loader accepts fixture [" + err + "]");
        check(build_v8_tables_from_pack(fx.pack, fx.layers, fx.sums, err), "v8 tables build [" + err + "]");
        if (!is_subset) {
            std::vector<uint8_t> dbytes;
            const strata::exl3load::Exl3DenseDesc* dd = nullptr;
            check(resolve_dense_from_pack(fx.pack, "blk.0.attn_gate.weight", dbytes, &dd, err) &&
                      dd && dbytes.size() == 256,
                  "dense descriptor/bytes resolve through loader");
            check(fx.sums.size() == 1 && fx.sums[0].valid && fx.sums[0].uniform_stride,
                  "tiny v8 layer uniform");
        } else {
            check(fx.sums.size() == 1 && fx.sums[0].valid && !fx.sums[0].uniform_stride &&
                      fx.sums[0].has_variable_rate,
                  "subset v8 layer detects mixed per-expert rates/sizes");
            const V8UniformityAudit audit = audit_v8_uniformity(fx.sums);
            check(!audit.peer_allowed && audit.peer_refusal.find("basin peer") != std::string::npos,
                  "subset peer refusal recorded");
            V8PlacementBudgets b;
            b.vram_bytes = 1ull << 30;
            b.ram_bytes = 1ull << 20;
            b.guard_bytes = 64;
            const V8PlacementPlan plan = plan_v8_placement(fx.layers, {{0, 0}, {0, 1}}, b);
            check(plan.ok && plan.entries.size() == 2 &&
                      plan.entries[0].blob_bytes != plan.entries[1].blob_bytes,
                  "subset placement uses per-expert v8 blob sizes");
            Exl3GraphRequest gr;
            gr.n_steps = 1;
            gr.fixed_nodes_per_step = 4;
            gr.exl3_experts_per_step = 2;
            gr.dequant_nodes_per_expert = 3;
            const Exl3GraphZonePlan gp = plan_exl3_graph_zone(gr);
            check(gp.ok && gp.capture_safe, "subset EXL3 graph zone plan capture-safe");
            // Family hooks: qwen4exp implemented; unknown families fail closed.
            check(strata::exl3load::exl3_family_refusal("qwen4exp").empty() &&
                      !strata::exl3load::exl3_family_refusal("not-a-family").empty(),
                  "qwen4exp family hook implemented; unknown family refused explicitly");
        }
        for (int e = 0; e < spec.n_experts; ++e) {
            ExpertDequantLayout lay;
            PackedExpertHook ph;
            if (resolve_expert_layout_from_pack(fx.pack, 0, e, lay, &ph, err)) blob_bytes += (int64_t) lay.blob_bytes;
            std::vector<float> out;
            if (!run_device_prompt(fx, 0, e, 3, out, graph_nodes, graph_bitwise, err)) {
                std::fprintf(stderr, "device prompt failed for expert %d: %s\n", e, err.c_str());
            }
            ++experts_run;
        }
        (void)rel;
        std::error_code ec;
        std::filesystem::remove(fx.pack_path, ec);
        if (g_fails == 0) {
            std::printf("{\"stage\":\"%s\",\"gate\":\"%s\",\"ok\":true,\"experts\":%d,"
                        "\"blob_bytes_checked\":%lld,\"graph_nodes\":%lld,\"graph_bitwise\":%s}\n",
                        is_subset ? "subset" : "tiny", is_subset ? "exl3-w3-subset" : "exl3-w3-tiny",
                        experts_run, (long long) blob_bytes, (long long) graph_nodes,
                        graph_bitwise ? "true" : "false");
        }
        if (g_fails != 0) break;
    }
    std::printf("exl3_w3_integration_gate: %d checks, %d failed\n", g_checks, g_fails);
    return g_fails == 0;
}

}  // namespace

int main(int argc, char** argv) {
    std::string stage = "tiny";
    std::string work_dir = "/tmp";
    std::string receipt_path;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--stage") == 0 && i + 1 < argc) stage = argv[++i];
        else if (std::strcmp(argv[i], "--work-dir") == 0 && i + 1 < argc) work_dir = argv[++i];
        else if (std::strcmp(argv[i], "--receipt") == 0 && i + 1 < argc) receipt_path = argv[++i];
        else {
            std::fprintf(stderr, "unknown arg: %s\n", argv[i]);
            return 2;
        }
    }
    const bool ok = run_stage(stage, work_dir);
    if (!receipt_path.empty()) {
        std::ofstream f(receipt_path, std::ios::trunc);
        f << "{\"stage\":\"" << stage << "\",\"gate\":\"exl3-w3\",\"ok\":"
          << (ok ? "true" : "false") << ",\"checks\":" << g_checks << ",\"failed\":" << g_fails
          << ",\"graph_nodes\":" << (long long) g_last_graph_nodes << ",\"graph_bitwise\":"
          << (g_last_graph_bitwise ? "true" : "false") << "}\n";
    }
    return ok ? 0 : 1;
}
