// tools/exl3_expert_offload_bench_probe.cu - synthetic QFN/qwen4exp expert_layouts resident vs
// staged/offloaded expert blob streaming MEASURE probe on gfx1151 (card ec0f31, exl3-expert-offload-bench).
//
// NO real weights, NO downloads. Consumes the deterministic synthetic QFN canonical pack written by
// tools/exl3_qfn_model_attach.py (via tools/exl3_expert_offload_bench.py) through the merged a2b5a8 canonical
// model attach seam: load_qfn_model_attach() -> dense loader host + bounded scheduled blobs + canonical
// expert_layouts v8 mixed-rate bindings + mixed-family peer/profile/scheduled-bounds guards.
//
// Modes:
//   --mode parity  : numeric parity vs host CPU reference seam (dequant max_rel <= 1e-3, gate/up->swiglu->down
//                    chain max_rel <= 2e-2, repeat dispatch bitwise, cross-arm bitwise exact), dequant-once
//                    counters (1 dequant / 2 GEMM / 1 swiglu per expert dispatch), mixed-family peer/profile
//                    guards + runtime fail-closed negctls; writes parity receipt JSON.
//   --mode measure : clean MEASURE of two arms with fixed prompt/decode steps; load_s / prefill_tok_s /
//                    decode_tok_s / H2D bytes reported separately; records dequant-once counters; writes
//                    measure receipt JSON.  Must run inside driver-owned clean isolation (MEASURE window).
//
// Arms:
//   resident : all 4 expert blobs (2 layers x 2 experts, mixed-rate v8) loaded once to device memory; every
//              dispatch reads the resident device blob (resolver hook path), no per-step H2D.
//   staged   : expert blobs held in pinned host buffers; one bounded per-expert device staging slot is filled
//              by hipMemcpyAsync per dispatch (H2D bytes counted exactly per expert blob) and the scheduled
//              blob path is used (scheduled_blob override, zero resolver calls).
//
// Planted negative controls (compile with -D<macro>, binary MUST exit rc=1):
//   -DSTRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_ALLOW_SHORT_STAGED_BLOB
//   -DSTRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_SKIP_CROSS_ARM_PARITY
//   -DSTRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_SKIP_REPEAT_BITWISE
//   -DSTRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_ALLOW_MIXED_PEER
//   -DSTRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_SKIP_DEQUANT_ONCE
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
#include "strata/kernels/f16_bits.hpp"
#include "strata/prefill/exl3_integration.hpp"
#include "strata/prefill/exl3_prefill_wiring.hpp"
#include "strata/prefill/exl3_qfn_model_attach.hpp"

using namespace strata::prefill::exl3;

namespace {

constexpr int64_t kPromptTokens = 128;
constexpr int64_t kPrefillChunkTokens = 32;
constexpr int64_t kPrefillChunks = 4;
constexpr int64_t kPrefillRepeats = 32;
constexpr int64_t kDecodeSteps = 128;
constexpr int64_t kDecodeRepeats = 16;
constexpr int64_t kParityRows = 8;
constexpr int64_t kLayers = 2;
constexpr int64_t kExpertsPerLayer = 2;
constexpr int64_t kTotalExperts = 4;
constexpr int64_t kH = 256;
constexpr int64_t kF = 128;
constexpr int kPrefillDispatches = (int) (kPrefillChunks * kTotalExperts * kPrefillRepeats);  // 512
constexpr int kDecodeDispatches = (int) (kDecodeSteps * kDecodeRepeats * kLayers);          // 4096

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

bool json_finite(double v) { return std::isfinite(v); }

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

double max_rel_f32(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.empty() || a.size() != b.size()) return 1.0;
    double mx = 0.0, num = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return 1.0;
        mx = std::max(mx, std::fabs((double) b[i]));
        num = std::max(num, std::fabs((double) a[i] - (double) b[i]));
    }
    return num / std::max(mx, 1e-12);
}

double max_rel_f16(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
    if (a.size() != b.size() || a.empty()) return 1.0;
    std::vector<float> af(a.size()), bf(b.size());
    for (size_t i = 0; i < a.size(); ++i) {
        af[i] = strata::kernels::f32_from_f16(a[i]);
        bf[i] = strata::kernels::f32_from_f16(b[i]);
    }
    return max_rel_f32(af, bf);
}

bool all_finite_f(const std::vector<float>& v) {
    for (float f : v) if (!std::isfinite(f)) return false;
    return true;
}

bool bench_layer_is_exl3(void* raw, int64_t layer) {
    auto* ctx = static_cast<Exl3DevicePromptCtx*>(raw);
    if (!ctx || !ctx->experts) return false;
    for (size_t i = 0; i < ctx->n_experts; ++i)
        if (ctx->experts[i].layer == layer) return true;
    return false;
}

bool staged_blob_ok(uint64_t have, uint64_t need) {
#if defined(STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_ALLOW_SHORT_STAGED_BLOB)
    (void) have; (void) need;
    return true;   // planted negctl: accept short staged blob
#else
    return have >= need && need > 0;
#endif
}

struct BlobInfo {
    int64_t layer = -1;
    int64_t expert = -1;
    uint64_t offset = 0;
    uint64_t bytes = 0;
    int gu_k2 = 0, d_k2 = 0;
    std::vector<uint8_t> host;
    uint8_t* device = nullptr;
};

struct BenchHosts {
    Exl3DevicePromptCtx dctx;
    Exl3PrefillHost host;
    Exl3EngineOps ops;
    Exl3PromptHooks dhooks;
};

BenchHosts make_bench_hosts(const QfnModelAttach& attach, Exl3DeviceExpertEntry* entries, size_t n_entries,
                            uint16_t* inner, size_t inner_elems, float* f32, size_t f32_elems, void* stream) {
    BenchHosts bh;
    bh.dctx = Exl3DevicePromptCtx{};
    bh.dctx.experts = entries;
    bh.dctx.n_experts = n_entries;
    bh.dctx.inner_f16 = inner;
    bh.dctx.inner_elems = inner_elems;
    bh.dctx.f32_scratch = f32;
    bh.dctx.f32_elems = f32_elems;
    bh.dctx.stream = stream;
    bh.dhooks = make_exl3_device_prompt_hooks(&bh.dctx);
    bh.host = Exl3PrefillHost{};
    bh.host.ctx = &bh.dctx;
    bh.host.layers = attach.expert_bindings.data();
    bh.host.n_layers = attach.expert_bindings.size();
    bh.host.layer_is_exl3 = &bench_layer_is_exl3;
    bh.host.resolve_expert = bh.dhooks.resolve_expert;
    bh.host.dequant_expert_f16 = bh.dhooks.dequant_expert_f16;
    bh.ops = Exl3EngineOps{};
    bh.ops.ctx = &bh.dctx;
    bh.ops.gemm_f16 = bh.dhooks.gemm_f16;
    bh.ops.swiglu_interleaved = bh.dhooks.swiglu_interleaved;
    return bh;
}

const Exl3PrefillLayerBinding* binding_for(const QfnModelAttach& attach, int64_t layer) {
    for (const auto& b : attach.expert_bindings) if (b.layer == layer) return &b;
    return nullptr;
}

int blob_index(const std::vector<BlobInfo>& blobs, int64_t layer, int64_t expert) {
    for (size_t i = 0; i < blobs.size(); ++i)
        if (blobs[i].layer == layer && blobs[i].expert == expert) return (int) i;
    return -1;
}

// One expert dispatch through the merged seam.  Resident arm: scheduled_blob=nullptr -> resolver hook returns
// resident device blob.  Staged arm: scheduled_blob=staged device slot -> scheduled path (no resolver call).
bool dispatch_expert(BenchHosts& bh, const QfnModelAttach& attach, const std::vector<BlobInfo>& blobs,
                     int64_t layer, int64_t expert, int64_t rows, uint16_t* d_x, uint16_t* d_gu16,
                     uint16_t* d_down16, float* d_gu_acc, uint16_t* d_h16, float* d_down_acc,
                     const uint8_t* scheduled_blob, uint64_t scheduled_blob_bytes, void* stream,
                     PromptRunStats* out_stats, std::string& err) {
    const Exl3PrefillLayerBinding* b = binding_for(attach, layer);
    if (!b) { err = "missing binding for layer " + std::to_string(layer); return false; }
    Exl3SeamRun run;
    run.layer = layer;
    run.binding = b;
    run.expert = expert;
    run.n_embd = kH;
    run.n_ff = kF;
    run.routed_rows = rows;
    run.x = d_x;
    run.gu16 = d_gu16;
    run.down16 = d_down16;
    run.gu_acc = d_gu_acc;
    run.h16 = d_h16;
    run.down_acc = d_down_acc;
    run.gu_capacity_bytes = (uint64_t) (2 * kF * kH) * 2u;
    run.down_capacity_bytes = (uint64_t) (kH * kF) * 2u;
    run.stream = stream;
    run.scheduled_blob = scheduled_blob;
    run.scheduled_blob_bytes = scheduled_blob_bytes;
    PromptRunStats st;
    const bool ok = dispatch_exl3_prefill_seam(Exl3PrefillSeam::PerExpertCompute, bh.host, bh.ops, run, &st, err);
    if (out_stats) *out_stats = st;
    (void) blobs;
    return ok;
}

bool same_bits_f32(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}
bool same_bits_f16(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * 2u) == 0;
}

}  // namespace

int main(int argc, char** argv) {
    const auto t_start = std::chrono::steady_clock::now();
    std::string mode, pack_path, workdir, receipt_path;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--pack" && i + 1 < argc) pack_path = argv[++i];
        else if (a == "--workdir" && i + 1 < argc) workdir = argv[++i];
        else if (a == "--receipt" && i + 1 < argc) receipt_path = argv[++i];
        else {
            std::fprintf(stderr, "usage: %s --mode parity|measure --pack PACK --workdir DIR --receipt JSON\n",
                         argv[0]);
            return 2;
        }
    }
    if (pack_path.empty() || workdir.empty() || receipt_path.empty() ||
        (mode != "parity" && mode != "measure")) {
        std::fprintf(stderr, "probe: required args missing/invalid (mode=parity|measure)\n");
        return 2;
    }
    const unsigned hw = std::thread::hardware_concurrency();
    const int parallel_threads = (int) std::max(1u, std::min(hw ? hw : 1u, 32u));

    std::string err;
    QfnModelAttach attach;
    QfnAttachOptions opts;
    opts.stage_scheduled_blobs = true;
    opts.max_scheduled_matrices = 4;
    opts.max_scheduled_bytes = 16ull << 20;
    opts.require_canonical_expert_layouts = true;
    const auto t_pack0 = std::chrono::steady_clock::now();
    check(load_qfn_model_attach(pack_path, attach, err, opts), "load_qfn_model_attach [" + err + "]");
    check(attach.has_dense && attach.has_expert && attach.expert_bindings.size() == 2,
          "attach wires dense + expert_layouts for both QFN layers");
    check(attach.mixed_family_layers == 2 && attach.non_uniform_expert_layers >= 1 &&
              attach.expert_uniform_layout == false,
          "attach records mixed-family + non-uniform v8 layout");
    QfnWiredHosts wired;
    check(wire_qfn_model_attach(&attach, wired, err), "wire_qfn_model_attach [" + err + "]");
    check(wired.has_dense && wired.has_expert, "dense + expert hosts wired");

    // Mixed-family peer/profile/placement guards through the merged a2b5a8 policy.
    bool peer_refused = false, uniform_refused = false, sized_allowed = false, engine_staging_refused = false;
    bool v8_peer_nonempty = false, v8_uniform_refused = false, v8_sized_allowed = false;
    {
        QfnAttachProfile p;
        p.peer_mode = true;
        std::string e1;
        peer_refused = !validate_qfn_model_attach_profile(attach, p, e1);
        QfnAttachProfile u;
        u.uniform_cache_open = true;
        std::string e2;
        uniform_refused = !validate_qfn_model_attach_profile(attach, u, e2);
        QfnAttachProfile s;
        std::string e3;
        sized_allowed = validate_qfn_model_attach_profile(attach, s, e3);
        QfnAttachProfile stg;
        stg.engine_staging_or_cache_active = true;
        std::string e4;
        engine_staging_refused = !validate_qfn_model_attach_profile(attach, stg, e4);
        std::vector<V8LayerSummary> sums;
        for (const auto& b : attach.expert_bindings) sums.push_back(b.v8_summary);
        v8_peer_nonempty = !peer_refusal_reason(sums).empty();
        v8_uniform_refused = !v8_uniform_cache_open_verdict(sums).allowed;
        v8_sized_allowed = v8_sized_cache_open_verdict(sums).allowed;
    }
#if defined(STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_ALLOW_MIXED_PEER)
    peer_refused = false;
    uniform_refused = false;
    v8_peer_nonempty = false;
    v8_uniform_refused = false;
#endif
    const bool guards_ok = peer_refused && uniform_refused && sized_allowed && engine_staging_refused &&
                           v8_peer_nonempty && v8_uniform_refused && v8_sized_allowed;
    check(guards_ok, "mixed-family peer/profile/scheduling guards");
    const bool sched_bounds_ok = attach.scheduled_matrices > 0 &&
                                 attach.scheduled_matrices <= opts.max_scheduled_matrices &&
                                 attach.scheduled_bytes > 0 && attach.scheduled_bytes <= opts.max_scheduled_bytes;
    check(sched_bounds_ok, "bounded scheduled dense staging within caps");
    const double pack_guard_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pack0).count();

    // Enumerate expert blobs (2 layers x 2 experts) from the validated attach bindings.
    std::vector<BlobInfo> blobs;
    for (const auto& b : attach.expert_bindings) {
        for (size_t e = 0; e < b.experts.size(); ++e) {
            BlobInfo bi;
            bi.layer = b.layer;
            bi.expert = (int64_t) e;
            const auto& rec = b.v8_table.experts[e];
            const auto& lay = b.experts[e];
            bi.offset = rec.offset;
            bi.bytes = lay.blob_bytes;
            bi.gu_k2 = 2 * lay.gate.shape.K;
            bi.d_k2 = 2 * lay.down.shape.K;
            blobs.push_back(std::move(bi));
        }
    }
    check(blobs.size() == (size_t) kTotalExperts, "4 canonical expert blobs present");

    // Parallel setup: prefetch all expert blobs from the pack concurrently (std::thread, hw capped 32).
    auto t_prefetch0 = std::chrono::steady_clock::now();
    bool prefetch_ok = true;
    {
        std::vector<std::thread> workers;
        std::vector<bool> okv(blobs.size(), false);
        const int nthreads = std::max(1, std::min(parallel_threads, (int) blobs.size()));
        workers.reserve((size_t) nthreads);
        for (int w = 0; w < nthreads; ++w) {
            workers.emplace_back([&, w]() {
                for (size_t i = (size_t) w; i < blobs.size(); i += (size_t) nthreads) {
                    okv[i] = read_range(pack_path, blobs[i].offset, blobs[i].bytes, blobs[i].host);
                }
            });
        }
        for (auto& t : workers) t.join();
        for (bool v : okv) prefetch_ok = prefetch_ok && v;
    }
    check(prefetch_ok, "parallel expert blob prefetch from pack");
    const double prefetch_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_prefetch0).count();
    uint64_t total_blob_bytes = 0, max_blob_bytes = 0;
    for (const auto& bi : blobs) {
        total_blob_bytes += bi.bytes;
        max_blob_bytes = std::max(max_blob_bytes, bi.bytes);
    }

    // Device scratch buffers (fixed shared across arms).
    hipStream_t stream = nullptr;
    bool hip_good = hip_ok(hipStreamCreate(&stream), "stream create");
    const size_t mat_elems = (size_t) (kH * kF);
    const size_t max_rows = 64;   // prefill chunk 32 rows split over 2 experts => max 16; parity 8; headroom
    uint16_t *d_x = nullptr, *d_gu16 = nullptr, *d_down16 = nullptr, *d_h16 = nullptr, *d_inner = nullptr;
    float *d_gu_acc = nullptr, *d_down_acc = nullptr, *d_f32 = nullptr;
    hip_good = hip_good && hip_alloc(&d_x, max_rows * (size_t) kH * 2u, "alloc x");
    hip_good = hip_good && hip_alloc(&d_gu16, 2u * mat_elems * 2u, "alloc gu16");
    hip_good = hip_good && hip_alloc(&d_down16, mat_elems * 2u, "alloc down16");
    hip_good = hip_good && hip_alloc(&d_h16, max_rows * (size_t) kF * 2u, "alloc h16");
    hip_good = hip_good && hip_alloc(&d_inner, mat_elems * 2u, "alloc inner");
    hip_good = hip_good && hip_alloc(&d_gu_acc, max_rows * 2u * (size_t) kF * 4u, "alloc gu_acc");
    hip_good = hip_good && hip_alloc(&d_down_acc, max_rows * (size_t) kH * 4u, "alloc down_acc");
    hip_good = hip_good && hip_alloc(&d_f32, mat_elems * 4u, "alloc f32");
    const std::vector<uint16_t> x_fixed = fixed_x((int64_t) max_rows, kH);
    if (hip_good) hip_good = hip_ok(hipMemcpy(d_x, x_fixed.data(), x_fixed.size() * 2u, hipMemcpyHostToDevice),
                                    "copy fixed x");
    check(hip_good, "device scratch + fixed x allocation/copy");

    if (hip_good) {
        // ---------------------------------------------------------------- PARITY mode ----------------------------
        if (mode == "parity") {
            // Host reference buffers + seam hooks (host CPU reference path).
            const Exl3PromptHooks hhooks = make_host_prompt_hooks(&attach.expert_cpu_ctx);
            Exl3EngineOps hops;
            hops.ctx = &attach.expert_cpu_ctx;
            hops.gemm_f16 = hhooks.gemm_f16;
            hops.swiglu_interleaved = hhooks.swiglu_interleaved;
            const std::vector<uint16_t> x_par = fixed_x(kParityRows, kH);

            // Device residency setup for parity (resident device blobs + one staged slot + pinned host).
            bool dev_ok = true;
            for (auto& bi : blobs) {
                dev_ok = dev_ok && hip_alloc(&bi.device, (size_t) bi.bytes, "alloc resident blob");
                if (dev_ok) dev_ok = hip_ok(hipMemcpy(bi.device, bi.host.data(), bi.bytes, hipMemcpyHostToDevice),
                                            "copy resident blob");
            }
            uint8_t* d_stage = nullptr;
            dev_ok = dev_ok && hip_alloc(&d_stage, (size_t) max_blob_bytes, "alloc staged slot");
            std::vector<void*> pinned(blobs.size(), nullptr);
            for (size_t i = 0; i < blobs.size() && dev_ok; ++i) {
                dev_ok = dev_ok && hip_ok(hipHostMalloc(&pinned[i], (size_t) blobs[i].bytes, hipHostMallocDefault),
                                          "pinned host blob");
                if (dev_ok) std::memcpy(pinned[i], blobs[i].host.data(), (size_t) blobs[i].bytes);
            }
            if (dev_ok) dev_ok = hip_ok(hipStreamSynchronize(stream), "sync parity setup");
            check(dev_ok, "parity device resident/staged setup");

            // Entries used by layer_is_exl3/resolve hook.  Resident arm uses resolver path; staged uses scheduled.
            std::vector<Exl3DeviceExpertEntry> entries(blobs.size());
            for (size_t i = 0; i < blobs.size(); ++i) {
                entries[i].layer = blobs[i].layer;
                entries[i].expert = blobs[i].expert;
                entries[i].blob = blobs[i].device;
                entries[i].bytes = blobs[i].bytes;
            }
            BenchHosts bh = make_bench_hosts(attach, entries.data(), entries.size(), d_inner, mat_elems,
                                             d_f32, mat_elems, stream);
            const int64_t rows = kParityRows;
            double deq_max = 0.0, gemm_max = 0.0, cross_max = 0.0;
            bool repeat_all = true, cross_bitwise = true, finite_all = true, dequant_once = true;
            bool counters_ok = true;
            int64_t tot_dq = 0, tot_gm = 0, tot_sw = 0;
            int arms_done = 0;
            struct RowOut {
                int64_t layer, expert; double deq, gemm, cross; bool repeat, cross_bw, ok;
            };
            std::vector<RowOut> rows_out;

            // Device output copies.
            const size_t gu_n = (size_t) (2 * kF * kH), dn_n = (size_t) (kH * kF);
            auto dev_dispatch_sync = [&](const BlobInfo& bi, bool staged) -> bool {
                const int idx = blob_index(blobs, bi.layer, bi.expert);
                const bool is_staged = staged;
                const uint8_t* sched = nullptr;
                uint64_t sched_b = 0;
                if (is_staged) {
                    if (!staged_blob_ok((uint64_t) bi.bytes, (uint64_t) bi.bytes)) return false;
                    if (!hip_ok(hipMemcpyAsync(d_stage, pinned[(size_t) idx], (size_t) bi.bytes,
                                               hipMemcpyHostToDevice, stream), "staged parity copy"))
                        return false;
                    sched = d_stage;
                    sched_b = bi.bytes;
                }
                PromptRunStats st;
                std::string derr;
                const bool ok = dispatch_expert(bh, attach, blobs, bi.layer, bi.expert, rows, d_x, d_gu16,
                                                d_down16, d_gu_acc, d_h16, d_down_acc, sched, sched_b,
                                                stream, &st, derr);
                if (!ok) {
                    std::fprintf(stderr, "parity dispatch failed: %s\n", derr.c_str());
                    return false;
                }
                if (!(st.dequant_calls == 1 && st.gemm_calls == 2 && st.swiglu_calls == 1)) {
#if !defined(STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_SKIP_DEQUANT_ONCE)
                    counters_ok = false;
#endif
                    dequant_once = false;
                }
                tot_dq += st.dequant_calls;
                tot_gm += st.gemm_calls;
                tot_sw += st.swiglu_calls;
                return hip_ok(hipStreamSynchronize(stream), "parity dispatch sync");
            };

            for (const auto& bi : blobs) {
                const int idx = blob_index(blobs, bi.layer, bi.expert);
                // Host reference (CPU hooks) for this expert at parity rows.
                std::vector<uint16_t> h_gu16(gu_n, 0), h_down16(dn_n, 0), h_h16((size_t) (rows * kF), 0);
                std::vector<float> h_gu_acc((size_t) (rows * 2 * kF), 0), h_down_acc((size_t) (rows * kH), 0);
                const Exl3PrefillLayerBinding* hb = binding_for(attach, bi.layer);
                Exl3SeamRun hrun;
                hrun.layer = bi.layer; hrun.binding = hb; hrun.expert = bi.expert;
                hrun.n_embd = kH; hrun.n_ff = kF; hrun.routed_rows = rows;
                hrun.x = x_par.data(); hrun.gu16 = h_gu16.data(); hrun.down16 = h_down16.data();
                hrun.gu_acc = h_gu_acc.data(); hrun.h16 = h_h16.data(); hrun.down_acc = h_down_acc.data();
                hrun.gu_capacity_bytes = h_gu16.size() * 2u; hrun.down_capacity_bytes = h_down16.size() * 2u;
                PromptRunStats hst;
                std::string herr;
                const bool hok = dispatch_exl3_prefill_seam(Exl3PrefillSeam::PerExpertCompute, wired.expert,
                                                            hops, hrun, &hst, herr);
                check(hok && hst.dequant_calls == 1 && hst.gemm_calls == 2 && hst.swiglu_calls == 1,
                      "host reference expert dispatch [" + herr + "]");
                if (!hok) { rows_out.push_back({bi.layer, bi.expert, 1.0, 1.0, 1.0, false, false, false}); continue; }

                auto run_arm = [&](bool staged, std::vector<uint16_t>& gu_out, std::vector<uint16_t>& dn_out,
                                   std::vector<float>& y_out) -> bool {
                    for (size_t i = 0; i < blobs.size(); ++i) entries[i].blob = blobs[i].device;
                    bh.dctx.resolve_calls = 0;
                    if (!dev_dispatch_sync(bi, staged)) return false;
                    gu_out.assign(gu_n, 0); dn_out.assign(dn_n, 0); y_out.assign((size_t) (rows * kH), 0.0f);
                    bool ok = hip_ok(hipMemcpy(gu_out.data(), d_gu16, gu_n * 2u, hipMemcpyDeviceToHost), "copy gu16") &&
                              hip_ok(hipMemcpy(dn_out.data(), d_down16, dn_n * 2u, hipMemcpyDeviceToHost), "copy down16") &&
                              hip_ok(hipMemcpy(y_out.data(), d_down_acc, y_out.size() * 4u, hipMemcpyDeviceToHost), "copy y");
                    if (staged && bh.dctx.resolve_calls != 0) {
                        std::fprintf(stderr, "staged parity arm used resolver (%lld calls)\n",
                                     (long long) bh.dctx.resolve_calls);
                        ok = false;
                    }
                    return ok;
                };
                std::vector<uint16_t> r_gu, r_dn, r_gu2, r_dn2, s_gu, s_dn, s_gu2, s_dn2;
                std::vector<float> r_y, r_y2, s_y, s_y2;
                const bool r1 = run_arm(false, r_gu, r_dn, r_y);
                const bool r2 = r1 && run_arm(false, r_gu2, r_dn2, r_y2);
                const bool s1 = run_arm(true, s_gu, s_dn, s_y);
                const bool s2 = s1 && run_arm(true, s_gu2, s_dn2, s_y2);
                const double deq_r = r1 ? std::max(max_rel_f16(r_gu, h_gu16), max_rel_f16(r_dn, h_down16)) : 1.0;
                const double deq_s = s1 ? std::max(max_rel_f16(s_gu, h_gu16), max_rel_f16(s_dn, h_down16)) : 1.0;
                const double gm_r = r1 ? max_rel_f32(r_y, h_down_acc) : 1.0;
                const double gm_s = s1 ? max_rel_f32(s_y, h_down_acc) : 1.0;
                const double cr = (r1 && s1)
                    ? std::max(std::max(max_rel_f16(r_gu, s_gu), max_rel_f16(r_dn, s_dn)),
                               max_rel_f32(r_y, s_y)) : 1.0;
                bool rep = r1 && r2 && s1 && s2 &&
                           same_bits_f16(r_gu, r_gu2) && same_bits_f16(r_dn, r_dn2) &&
                           same_bits_f32(r_y, r_y2) &&
                           same_bits_f16(s_gu, s_gu2) && same_bits_f16(s_dn, s_dn2) &&
                           same_bits_f32(s_y, s_y2);
                bool cbw = r1 && s1 && same_bits_f16(r_gu, s_gu) && same_bits_f16(r_dn, s_dn) &&
                           same_bits_f32(r_y, s_y);
#if defined(STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_SKIP_REPEAT_BITWISE)
                rep = false;
#endif
#if defined(STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_SKIP_CROSS_ARM_PARITY)
                cbw = false;
#endif
                (void) cr;
                const bool fin = r1 && s1 && all_finite_f(r_y) && all_finite_f(s_y) && all_finite_f(h_down_acc);
                const bool row_ok = r1 && r2 && s1 && s2 && deq_r <= 1e-3 && deq_s <= 1e-3 &&
                                    gm_r <= 2e-2 && gm_s <= 2e-2 && cr <= 2e-2 && rep && cbw && fin;
                deq_max = std::max(deq_max, std::max(deq_r, deq_s));
                gemm_max = std::max(gemm_max, std::max(gm_r, gm_s));
                cross_max = std::max(cross_max, cr);
                repeat_all = repeat_all && rep;
                cross_bitwise = cross_bitwise && cbw;
                finite_all = finite_all && fin;
                rows_out.push_back({bi.layer, bi.expert, std::max(deq_r, deq_s), std::max(gm_r, gm_s),
                                    cr, rep, cbw, row_ok});
                check(row_ok, "expert parity (" + std::to_string(bi.layer) + "," +
                                  std::to_string(bi.expert) + ")");
                (void) idx;
            }
#if defined(STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_SKIP_CROSS_ARM_PARITY)
            cross_bitwise = false;
            cross_max = 1.0;
#endif
#if defined(STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_SKIP_REPEAT_BITWISE)
            repeat_all = false;
#endif
#if defined(STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_SKIP_DEQUANT_ONCE)
            dequant_once = false;
#endif
            const int64_t expected_parity_dq = kTotalExperts * 2 * 2;   // 4 experts x 2 arms x 2 repeats
            const bool parity_ok = rows_out.size() == (size_t) kTotalExperts && deq_max <= 1e-3 &&
                                   gemm_max <= 2e-2 && cross_max <= 2e-2 && repeat_all && cross_bitwise &&
                                   finite_all && dequant_once && counters_ok && tot_dq == expected_parity_dq &&
                                   tot_gm == 2 * expected_parity_dq && tot_sw == expected_parity_dq;
            check(parity_ok, "aggregate parity/dequant-once verdict");

            // Runtime fail-closed negctls (all must be refused).
            std::vector<std::pair<std::string, bool>> negs;
            auto add_neg = [&](const std::string& name, bool refused) {
                negs.emplace_back(name, refused);
                check(refused, "negctl " + name);
            };
            {
                QfnModelAttach tmp;
                std::string e;
                add_neg("missing_pack", !load_qfn_model_attach(workdir + "/missing_pack.exl3pack", tmp, e, opts));
                std::string trunc_path = workdir + "/truncated_pack.exl3pack";
                {
                    std::ifstream fin(pack_path, std::ios::binary);
                    std::vector<char> buf(512, 0);
                    fin.read(buf.data(), 512);
                    std::ofstream fout(trunc_path, std::ios::binary);
                    fout.write(buf.data(), 512);
                }
                QfnModelAttach tmp2;
                e.clear();
                add_neg("truncated_pack", !load_qfn_model_attach(trunc_path, tmp2, e, opts));
                // short staged blob refused at dispatch (scheduled_blob_bytes < v8 record blob_bytes)
                const BlobInfo& bi0 = blobs[0];
                for (size_t i = 0; i < blobs.size(); ++i) entries[i].blob = blobs[i].device;
                std::string e5;
                PromptRunStats st5;
                const bool short_refused = !dispatch_expert(
                    bh, attach, blobs, bi0.layer, bi0.expert, rows, d_x, d_gu16, d_down16, d_gu_acc,
                    d_h16, d_down_acc, d_stage, bi0.bytes - 1, stream, &st5, e5);
                bool short_refused_eff = short_refused && staged_blob_ok(bi0.bytes - 1, bi0.bytes) == false;
#if defined(STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_ALLOW_SHORT_STAGED_BLOB)
                short_refused_eff = false;
#endif
                add_neg("short_staged_blob", short_refused_eff);
                // missing expert (out of range)
                std::string e6;
                PromptRunStats st6;
                const bool missing_expert = !dispatch_expert(
                    bh, attach, blobs, 0, 99, rows, d_x, d_gu16, d_down16, d_gu_acc, d_h16, d_down_acc,
                    nullptr, 0, stream, &st6, e6);
                add_neg("missing_expert", missing_expert);
                // unknown layer (layer_is_exl3 false -> seam refuses)
                std::string e7;
                PromptRunStats st7;
                const bool unknown_layer = !dispatch_expert(
                    bh, attach, blobs, 7, 0, rows, d_x, d_gu16, d_down16, d_gu_acc, d_h16, d_down_acc,
                    nullptr, 0, stream, &st7, e7);
                add_neg("unknown_layer", unknown_layer);
                QfnAttachProfile p; p.peer_mode = true; std::string ep;
                add_neg("mixed_peer_profile_peer", !validate_qfn_model_attach_profile(attach, p, ep));
                QfnAttachProfile u; u.uniform_cache_open = true; std::string eu;
                add_neg("mixed_profile_uniform_cache", !validate_qfn_model_attach_profile(attach, u, eu));
                QfnAttachProfile sg; sg.engine_staging_or_cache_active = true; std::string es;
                add_neg("engine_staging_mixed_refused", !validate_qfn_model_attach_profile(attach, sg, es));
            }
            bool negs_ok = true;
            for (const auto& kv : negs) negs_ok = negs_ok && kv.second;
            const double setup_s = std::max(1e-9, std::chrono::duration<double>(
                std::chrono::steady_clock::now() - t_start).count());
            const bool ok = g_fails == 0 && guards_ok && sched_bounds_ok && parity_ok && negs_ok &&
                            setup_s > 0.0;
            double cross_final = cross_max;
            if (!json_finite(cross_final)) cross_final = 1.0;
            if (receipt_path.size()) {
                std::ofstream r(receipt_path);
                if (r) {
                    r.precision(12);
                    r << "{\n \"kind\": \"exl3_expert_offload_bench_probe\",\n \"mode\": \"parity\""
                      << ",\n \"ok\": " << (ok ? "true" : "false")
                      << ",\n \"checks\": " << g_checks << ",\n \"failed\": " << g_fails
                      << ",\n \"error\": \"" << json_escape(g_first_fail) << "\""
                      << ",\n \"pack_sha256\": \"" << json_escape("") << "\""
                      << ",\n \"setup_s\": " << setup_s << ",\n \"threads\": " << parallel_threads
                      << ",\n \"parallel_threads\": " << parallel_threads
                      << ",\n \"prefetch_s\": " << prefetch_s
                      << ",\n \"pack_guard_s\": " << pack_guard_s
                      << ",\n \"mixed_family_guards\": {\"ok\": " << (guards_ok ? "true" : "false")
                      << ", \"peer_mode_refused\": " << (peer_refused ? "true" : "false")
                      << ", \"uniform_cache_refused\": " << (uniform_refused ? "true" : "false")
                      << ", \"sized_cache_allowed\": " << (sized_allowed ? "true" : "false")
                      << ", \"engine_staging_refused\": " << (engine_staging_refused ? "true" : "false")
                      << ", \"v8_peer_refusal_nonempty\": " << (v8_peer_nonempty ? "true" : "false")
                      << ", \"v8_uniform_open_refused\": " << (v8_uniform_refused ? "true" : "false")
                      << ", \"v8_sized_open_allowed\": " << (v8_sized_allowed ? "true" : "false")
                      << ", \"mixed_family_layers\": " << attach.mixed_family_layers
                      << ", \"non_uniform_expert_layers\": " << attach.non_uniform_expert_layers
                      << ", \"scheduled_bounds\": {\"ok\": " << (sched_bounds_ok ? "true" : "false")
                      << ", \"max_matrices\": " << opts.max_scheduled_matrices
                      << ", \"max_bytes\": " << opts.max_scheduled_bytes
                      << ", \"staged_matrices\": " << attach.scheduled_matrices
                      << ", \"staged_bytes\": " << attach.scheduled_bytes << "}}"
                      << ",\n \"parity\": {\"ok\": " << (parity_ok ? "true" : "false")
                      << ", \"dequant_max_rel\": " << (json_finite(deq_max) ? deq_max : 1.0)
                      << ", \"gemm_max_rel\": " << (json_finite(gemm_max) ? gemm_max : 1.0)
                      << ", \"cross_arm_max_rel\": " << cross_final
                      << ", \"dequant_once\": " << (dequant_once ? "true" : "false")
                      << ", \"repeat_bitwise\": " << (repeat_all ? "true" : "false")
                      << ", \"cross_arm_bitwise\": " << (cross_bitwise ? "true" : "false")
                      << ", \"finite\": " << (finite_all ? "true" : "false")
                      << ", \"layers\": 2, \"experts\": 4, \"rows\": " << rows
                      << ", \"dequant_calls\": " << tot_dq << ", \"gemm_calls\": " << tot_gm
                      << ", \"swiglu_calls\": " << tot_sw
                      << ", \"expected_dequant_calls\": " << expected_parity_dq
                      << ", \"expected_gemm_calls\": " << (2 * expected_parity_dq)
                      << ", \"expected_swiglu_calls\": " << expected_parity_dq
                      << ", \"rows_detail\": [";
                    for (size_t i = 0; i < rows_out.size(); ++i) {
                        const auto& ro = rows_out[i];
                        r << (i ? ", " : "") << "{\"layer\": " << ro.layer << ", \"expert\": " << ro.expert
                          << ", \"dequant_rel\": " << (json_finite(ro.deq) ? ro.deq : 1.0)
                          << ", \"gemm_rel\": " << (json_finite(ro.gemm) ? ro.gemm : 1.0)
                          << ", \"cross_arm_rel\": " << (json_finite(ro.cross) ? ro.cross : 1.0)
                          << ", \"repeat_bitwise\": " << (ro.repeat ? "true" : "false")
                          << ", \"cross_arm_bitwise\": " << (ro.cross_bw ? "true" : "false")
                          << ", \"ok\": " << (ro.ok ? "true" : "false") << "}";
                    }
                    r << "]}";
                    r << ",\n \"expert_blobs\": [";
                    for (size_t i = 0; i < blobs.size(); ++i) {
                        const auto& bi = blobs[i];
                        r << (i ? ", " : "") << "{\"layer\": " << bi.layer << ", \"expert\": " << bi.expert
                          << ", \"blob_offset\": " << bi.offset << ", \"blob_bytes\": " << bi.bytes
                          << ", \"gu_k2\": " << bi.gu_k2 << ", \"d_k2\": " << bi.d_k2 << "}";
                    }
                    r << "]";
                    r << ",\n \"negctls\": {\"ok\": " << (negs_ok ? "true" : "false") << ", \"cases\": [";
                    for (size_t i = 0; i < negs.size(); ++i)
                        r << (i ? ", " : "") << "{\"name\": \"" << json_escape(negs[i].first)
                          << "\", \"ok\": " << (negs[i].second ? "true" : "false") << "}";
                    r << "]}\n}\n";
                }
            }
            std::printf("exl3_expert_offload_bench_probe parity: checks=%d failed=%d deq=%.3e gemm=%.3e "
                        "cross=%.3e repeat=%d cross_bw=%d dq=%lld gm=%lld ok=%d\n",
                        g_checks, g_fails, deq_max, gemm_max, cross_max, repeat_all ? 1 : 0,
                        cross_bitwise ? 1 : 0, (long long) tot_dq, (long long) tot_gm, ok ? 1 : 0);
            if (d_stage) hfree(d_stage);
            for (auto& bi : blobs) if (bi.device) hfree(bi.device);
            for (void* p : pinned) if (p) { hipError_t he = hipHostFree(p); (void) he; }
            hfree(d_x); hfree(d_gu16); hfree(d_down16); hfree(d_h16); hfree(d_inner);
            hfree(d_gu_acc); hfree(d_down_acc); hfree(d_f32);
            if (stream) { hipError_t he = hipStreamDestroy(stream); (void) he; }
            return ok ? 0 : 1;
        }

        // -------------------------------------------------------------------- MEASURE mode ------------------------
        if (mode == "measure") {
            const int64_t prefill_rows = kPrefillChunkTokens / kExpertsPerLayer;   // 16
            // Shared entries/context for both arms.
            std::vector<Exl3DeviceExpertEntry> entries(blobs.size());
            for (size_t i = 0; i < blobs.size(); ++i) {
                entries[i].layer = blobs[i].layer;
                entries[i].expert = blobs[i].expert;
                entries[i].blob = nullptr;
                entries[i].bytes = blobs[i].bytes;
            }
            BenchHosts bh = make_bench_hosts(attach, entries.data(), entries.size(), d_inner, mat_elems,
                                             d_f32, mat_elems, stream);
            struct ArmResult {
                double load_s = 0.0;
                double prefill_s = 0.0, decode_s = 0.0;
                double prefill_tok_s = 0.0, decode_tok_s = 0.0;
                int prefill_dispatches = 0, decode_dispatches = 0;
                int64_t prefill_dq = 0, prefill_gm = 0, prefill_sw = 0;
                int64_t decode_dq = 0, decode_gm = 0, decode_sw = 0;
                int64_t prefill_resolve = 0, decode_resolve = 0;
                uint64_t h2d_load = 0, h2d_prefill = 0, h2d_decode = 0;
                bool ok = true;
            };
            auto run_perf = [&](bool staged, ArmResult& ar, uint8_t* d_stage, void** pinned,
                                bool& counters_ok) -> bool {
                // reset counters
                bh.dctx.dequant_calls = bh.dctx.gemm_calls = bh.dctx.swiglu_calls = bh.dctx.resolve_calls = 0;
                if (!hip_ok(hipStreamSynchronize(stream), "pre-phase sync")) return false;
                // ---- prefill ----
                const auto tp0 = std::chrono::steady_clock::now();
                int pdisp = 0;
                for (int64_t rep = 0; rep < kPrefillRepeats; ++rep) {
                    for (int64_t chunk = 0; chunk < kPrefillChunks; ++chunk) {
                        for (int64_t layer = 0; layer < kLayers; ++layer) {
                            for (int64_t expert = 0; expert < kExpertsPerLayer; ++expert) {
                                const int idx = blob_index(blobs, layer, expert);
                                if (idx < 0) return false;
                                const BlobInfo& bi = blobs[(size_t) idx];
                                const uint8_t* sched = nullptr;
                                uint64_t sched_b = 0;
                                if (staged) {
                                    if (!staged_blob_ok((uint64_t) bi.bytes, (uint64_t) bi.bytes)) return false;
                                    if (!hip_ok(hipMemcpyAsync(d_stage, pinned[idx], (size_t) bi.bytes,
                                                               hipMemcpyHostToDevice, stream),
                                                "staged prefill H2D"))
                                        return false;
                                    ar.h2d_prefill += bi.bytes;
                                    sched = d_stage;
                                    sched_b = bi.bytes;
                                }
                                PromptRunStats st;
                                std::string derr;
                                if (!dispatch_expert(bh, attach, blobs, layer, expert, prefill_rows, d_x,
                                                     d_gu16, d_down16, d_gu_acc, d_h16, d_down_acc,
                                                     sched, sched_b, stream, &st, derr)) {
                                    std::fprintf(stderr, "prefill dispatch failed: %s\n", derr.c_str());
                                    return false;
                                }
                                if (!(st.dequant_calls == 1 && st.gemm_calls == 2 && st.swiglu_calls == 1)) {
#if !defined(STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_SKIP_DEQUANT_ONCE)
                                    counters_ok = false;
#endif
                                }
                                ar.prefill_dq += st.dequant_calls;
                                ar.prefill_gm += st.gemm_calls;
                                ar.prefill_sw += st.swiglu_calls;
                                ++pdisp;
                            }
                        }
                    }
                    if (!hip_ok(hipStreamSynchronize(stream), "prefill repeat sync")) return false;
                }
                if (!hip_ok(hipStreamSynchronize(stream), "prefill end sync")) return false;
                ar.prefill_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tp0).count();
                ar.prefill_dispatches = pdisp;
                ar.prefill_resolve = bh.dctx.resolve_calls;

                // ---- decode ----
                bh.dctx.dequant_calls = bh.dctx.gemm_calls = bh.dctx.swiglu_calls = bh.dctx.resolve_calls = 0;
                const auto td0 = std::chrono::steady_clock::now();
                int ddisp = 0;
                for (int64_t rep = 0; rep < kDecodeRepeats; ++rep) {
                    for (int64_t step = 0; step < kDecodeSteps; ++step) {
                        for (int64_t layer = 0; layer < kLayers; ++layer) {
                            const int64_t expert = (step + layer) % kExpertsPerLayer;
                            const int idx = blob_index(blobs, layer, expert);
                            if (idx < 0) return false;
                            const BlobInfo& bi = blobs[(size_t) idx];
                            const uint8_t* sched = nullptr;
                            uint64_t sched_b = 0;
                            if (staged) {
                                if (!staged_blob_ok((uint64_t) bi.bytes, (uint64_t) bi.bytes)) return false;
                                if (!hip_ok(hipMemcpyAsync(d_stage, pinned[idx], (size_t) bi.bytes,
                                                           hipMemcpyHostToDevice, stream),
                                            "staged decode H2D"))
                                    return false;
                                ar.h2d_decode += bi.bytes;
                                sched = d_stage;
                                sched_b = bi.bytes;
                            }
                            PromptRunStats st;
                            std::string derr;
                            if (!dispatch_expert(bh, attach, blobs, layer, expert, 1, d_x, d_gu16,
                                                 d_down16, d_gu_acc, d_h16, d_down_acc, sched, sched_b,
                                                 stream, &st, derr)) {
                                std::fprintf(stderr, "decode dispatch failed: %s\n", derr.c_str());
                                return false;
                            }
                            if (!(st.dequant_calls == 1 && st.gemm_calls == 2 && st.swiglu_calls == 1)) {
#if !defined(STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_SKIP_DEQUANT_ONCE)
                                counters_ok = false;
#endif
                            }
                            ar.decode_dq += st.dequant_calls;
                            ar.decode_gm += st.gemm_calls;
                            ar.decode_sw += st.swiglu_calls;
                            ++ddisp;
                        }
                    }
                    if (!hip_ok(hipStreamSynchronize(stream), "decode repeat sync")) return false;
                }
                if (!hip_ok(hipStreamSynchronize(stream), "decode end sync")) return false;
                ar.decode_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - td0).count();
                ar.decode_dispatches = ddisp;
                ar.decode_resolve = bh.dctx.resolve_calls;
                ar.prefill_tok_s = (double) (kPromptTokens * kPrefillRepeats) / std::max(ar.prefill_s, 1e-9);
                ar.decode_tok_s = (double) (kDecodeSteps * kDecodeRepeats) / std::max(ar.decode_s, 1e-9);
                return true;
            };

            bool counters_ok = true;
            // ---- resident arm ----
            ArmResult res, stg;
            {
                const auto t0 = std::chrono::steady_clock::now();
                bool ok = true;
                for (auto& bi : blobs) {
                    ok = ok && hip_alloc(&bi.device, (size_t) bi.bytes, "alloc resident blob");
                    if (ok) ok = hip_ok(hipMemcpy(bi.device, bi.host.data(), bi.bytes, hipMemcpyHostToDevice),
                                        "copy resident blob");
                }
                if (ok) ok = hip_ok(hipStreamSynchronize(stream), "resident load sync");
                for (size_t i = 0; i < blobs.size(); ++i) {
                    entries[i].blob = blobs[i].device;
                    entries[i].bytes = blobs[i].bytes;
                }
                res.h2d_load = total_blob_bytes;
                res.load_s = pack_guard_s + prefetch_s +
                             std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                if (ok) ok = run_perf(false, res, nullptr, nullptr, counters_ok);
                res.ok = ok;
                check(ok, "resident arm measure run");
            }
            // ---- staged arm ----
            {
                const auto t0 = std::chrono::steady_clock::now();
                bool ok = true;
                uint8_t* d_stage = nullptr;
                ok = ok && hip_alloc(&d_stage, (size_t) max_blob_bytes, "alloc staged slot");
                std::vector<void*> pinned(blobs.size(), nullptr);
                for (size_t i = 0; i < blobs.size() && ok; ++i) {
                    ok = ok && hip_ok(hipHostMalloc(&pinned[i], (size_t) blobs[i].bytes, hipHostMallocDefault),
                                      "pinned host blob");
                    if (ok) std::memcpy(pinned[i], blobs[i].host.data(), (size_t) blobs[i].bytes);
                }
                if (ok) ok = hip_ok(hipStreamSynchronize(stream), "staged load sync");
                for (size_t i = 0; i < blobs.size(); ++i) {
                    entries[i].blob = d_stage;   // metadata only; staged path uses scheduled_blob
                    entries[i].bytes = blobs[i].bytes;
                }
                stg.h2d_load = 0;
                stg.load_s = pack_guard_s + prefetch_s +
                             std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                if (ok) ok = run_perf(true, stg, d_stage, pinned.data(), counters_ok);
                stg.ok = ok;
                check(ok, "staged arm measure run");
                if (d_stage) hfree(d_stage);
                for (void* p : pinned) if (p) { hipError_t he = hipHostFree(p); (void) he; }
            }
            const bool res_counts_ok = res.ok && res.prefill_dispatches == kPrefillDispatches &&
                                       res.decode_dispatches == kDecodeDispatches &&
                                       res.prefill_dq == kPrefillDispatches && res.prefill_gm == 2 * kPrefillDispatches &&
                                       res.prefill_sw == kPrefillDispatches &&
                                       res.decode_dq == kDecodeDispatches && res.decode_gm == 2 * kDecodeDispatches &&
                                       res.decode_sw == kDecodeDispatches &&
                                       res.prefill_resolve == kPrefillDispatches &&
                                       res.decode_resolve == kDecodeDispatches;
            const bool stg_counts_ok = stg.ok && stg.prefill_dispatches == kPrefillDispatches &&
                                       stg.decode_dispatches == kDecodeDispatches &&
                                       stg.prefill_dq == kPrefillDispatches && stg.prefill_gm == 2 * kPrefillDispatches &&
                                       stg.prefill_sw == kPrefillDispatches &&
                                       stg.decode_dq == kDecodeDispatches && stg.decode_gm == 2 * kDecodeDispatches &&
                                       stg.decode_sw == kDecodeDispatches &&
                                       stg.prefill_resolve == 0 && stg.decode_resolve == 0;
            check(res_counts_ok, "resident dequant-once counters + resolver path");
            check(stg_counts_ok, "staged dequant-once counters + scheduled path (zero resolver)");
            const bool timing_ok = res.prefill_s > 0 && res.decode_s > 0 && stg.prefill_s > 0 &&
                                   stg.decode_s > 0 && res.load_s > 0 && stg.load_s > 0 &&
                                   json_finite(res.prefill_tok_s) && json_finite(res.decode_tok_s) &&
                                   json_finite(stg.prefill_tok_s) && json_finite(stg.decode_tok_s) &&
                                   res.prefill_tok_s > 0 && res.decode_tok_s > 0 &&
                                   stg.prefill_tok_s > 0 && stg.decode_tok_s > 0;
            check(timing_ok, "measure timings finite positive");
            const bool h2d_ok = res.h2d_load == total_blob_bytes && res.h2d_prefill == 0 &&
                                res.h2d_decode == 0 && stg.h2d_load == 0 && stg.h2d_prefill > 0 &&
                                stg.h2d_decode > 0;
            check(h2d_ok, "H2D bytes accounting (resident load-once, staged streamed per dispatch)");
            const bool guards_again = guards_ok && sched_bounds_ok;
            const bool measure_ok = g_fails == 0 && guards_again && counters_ok && res_counts_ok &&
                                    stg_counts_ok && timing_ok && h2d_ok;
            const double setup_s = std::max(1e-9, std::chrono::duration<double>(
                std::chrono::steady_clock::now() - t_start).count());
            if (receipt_path.size()) {
                std::ofstream r(receipt_path);
                if (r) {
                    r.precision(12);
                    auto arm_json = [&](const ArmResult& a, const char* name, bool staged) {
                        r << "\"" << name << "\": {\"load_s\": " << a.load_s
                          << ", \"prefill_s\": " << a.prefill_s << ", \"decode_s\": " << a.decode_s
                          << ", \"prefill_tok_s\": " << a.prefill_tok_s
                          << ", \"decode_tok_s\": " << a.decode_tok_s
                          << ", \"prefill_tokens\": " << kPromptTokens
                          << ", \"prefill_chunks\": " << kPrefillChunks
                          << ", \"prefill_chunk_tokens\": " << kPrefillChunkTokens
                          << ", \"prefill_repeats\": " << kPrefillRepeats
                          << ", \"prefill_dispatches\": " << a.prefill_dispatches
                          << ", \"decode_steps\": " << kDecodeSteps
                          << ", \"decode_repeats\": " << kDecodeRepeats
                          << ", \"decode_dispatches\": " << a.decode_dispatches
                          << ", \"prefill_dequant_calls\": " << a.prefill_dq
                          << ", \"prefill_gemm_calls\": " << a.prefill_gm
                          << ", \"prefill_swiglu_calls\": " << a.prefill_sw
                          << ", \"decode_dequant_calls\": " << a.decode_dq
                          << ", \"decode_gemm_calls\": " << a.decode_gm
                          << ", \"decode_swiglu_calls\": " << a.decode_sw
                          << ", \"prefill_resolve_calls\": " << a.prefill_resolve
                          << ", \"decode_resolve_calls\": " << a.decode_resolve
                          << ", \"h2d_bytes_load\": " << a.h2d_load
                          << ", \"h2d_bytes_prefill\": " << a.h2d_prefill
                          << ", \"h2d_bytes_decode\": " << a.h2d_decode
                          << ", \"h2d_bytes_total\": " << (a.h2d_load + a.h2d_prefill + a.h2d_decode)
                          << ", \"staged\": " << (staged ? "true" : "false")
                          << ", \"ok\": " << (a.ok ? "true" : "false") << "}";
                    };
                    r << "{\n \"kind\": \"exl3_expert_offload_bench_probe\",\n \"mode\": \"measure\""
                      << ",\n \"ok\": " << (measure_ok ? "true" : "false")
                      << ",\n \"checks\": " << g_checks << ",\n \"failed\": " << g_fails
                      << ",\n \"error\": \"" << json_escape(g_first_fail) << "\""
                      << ",\n \"setup_s\": " << setup_s << ",\n \"threads\": " << parallel_threads
                      << ",\n \"parallel_threads\": " << parallel_threads
                      << ",\n \"prefetch_s\": " << prefetch_s
                      << ",\n \"pack_guard_s\": " << pack_guard_s
                      << ",\n \"max_blob_bytes\": " << max_blob_bytes
                      << ",\n \"total_blob_bytes\": " << total_blob_bytes
                      << ",\n \"mixed_family_guards\": {\"ok\": " << (guards_ok ? "true" : "false")
                      << ", \"peer_mode_refused\": " << (peer_refused ? "true" : "false")
                      << ", \"uniform_cache_refused\": " << (uniform_refused ? "true" : "false")
                      << ", \"sized_cache_allowed\": " << (sized_allowed ? "true" : "false")
                      << ", \"engine_staging_refused\": " << (engine_staging_refused ? "true" : "false")
                      << ", \"mixed_family_layers\": " << attach.mixed_family_layers
                      << ", \"non_uniform_expert_layers\": " << attach.non_uniform_expert_layers
                      << ", \"scheduled_bounds\": {\"ok\": " << (sched_bounds_ok ? "true" : "false")
                      << ", \"max_matrices\": " << opts.max_scheduled_matrices
                      << ", \"max_bytes\": " << opts.max_scheduled_bytes
                      << ", \"staged_matrices\": " << attach.scheduled_matrices
                      << ", \"staged_bytes\": " << attach.scheduled_bytes << "}}"
                      << ",\n \"load_s\": {\"resident\": " << res.load_s
                      << ", \"staged\": " << stg.load_s
                      << ", \"pack_guard_s\": " << pack_guard_s
                      << ", \"prefetch_s\": " << prefetch_s << "}"
                      << ",\n \"prefill\": {";
                    arm_json(res, "resident", false);
                    r << ", ";
                    arm_json(stg, "staged", true);
                    r << "},\n \"decode\": {";
                    arm_json(res, "resident", false);
                    r << ", ";
                    arm_json(stg, "staged", true);
                    r << "},\n \"h2d_bytes\": {"
                      << "\"resident\": {\"load\": " << res.h2d_load << ", \"prefill\": " << res.h2d_prefill
                      << ", \"decode\": " << res.h2d_decode
                      << ", \"total\": " << (res.h2d_load + res.h2d_prefill + res.h2d_decode) << "}, "
                      << "\"staged\": {\"load\": " << stg.h2d_load << ", \"prefill\": " << stg.h2d_prefill
                      << ", \"decode\": " << stg.h2d_decode
                      << ", \"total\": " << (stg.h2d_load + stg.h2d_prefill + stg.h2d_decode) << "}"
                      << "},\n \"expert_blobs\": [";
                    for (size_t i = 0; i < blobs.size(); ++i) {
                        const auto& bi = blobs[i];
                        r << (i ? ", " : "") << "{\"layer\": " << bi.layer << ", \"expert\": " << bi.expert
                          << ", \"blob_offset\": " << bi.offset << ", \"blob_bytes\": " << bi.bytes
                          << ", \"gu_k2\": " << bi.gu_k2 << ", \"d_k2\": " << bi.d_k2 << "}";
                    }
                    r << "]\n}\n";
                }
            }
            std::printf("exl3_expert_offload_bench_probe measure: checks=%d failed=%d "
                        "res(prefill=%.3f tok/s decode=%.3f tok/s load=%.4fs h2d=%llu) "
                        "stg(prefill=%.3f tok/s decode=%.3f tok/s load=%.4fs h2d=%llu) ok=%d\n",
                        g_checks, g_fails, res.prefill_tok_s, res.decode_tok_s, res.load_s,
                        (unsigned long long) (res.h2d_load + res.h2d_prefill + res.h2d_decode),
                        stg.prefill_tok_s, stg.decode_tok_s, stg.load_s,
                        (unsigned long long) (stg.h2d_load + stg.h2d_prefill + stg.h2d_decode),
                        measure_ok ? 1 : 0);
            for (auto& bi : blobs) if (bi.device) hfree(bi.device);
            hfree(d_x); hfree(d_gu16); hfree(d_down16); hfree(d_h16); hfree(d_inner);
            hfree(d_gu_acc); hfree(d_down_acc); hfree(d_f32);
            if (stream) { hipError_t he = hipStreamDestroy(stream); (void) he; }
            return measure_ok ? 0 : 1;
        }
    }
    // Early failure cleanup.
    for (auto& bi : blobs) if (bi.device) hfree(bi.device);
    hfree(d_x); hfree(d_gu16); hfree(d_down16); hfree(d_h16); hfree(d_inner);
    hfree(d_gu_acc); hfree(d_down_acc); hfree(d_f32);
    if (stream) { hipError_t he = hipStreamDestroy(stream); (void) he; }
    std::fprintf(stderr, "probe: early failure: %s\n", g_first_fail.c_str());
    return 1;
}
