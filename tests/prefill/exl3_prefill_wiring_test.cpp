// tests/prefill/exl3_prefill_wiring_test.cpp - host-only tests for the production EXL3 prefill wiring seam
// (card e52156, w3-prefill-wiring).  No GPU, no model/weights: builds tiny deterministic canonical UHX3PACK
// fixtures, resolves v8 layer bindings through the merged W3 loader/integration seam, and exercises both
// prefill.cpp call-site seams through dispatch_exl3_prefill_seam() with CPU reference hooks.
//
// Planted negative controls (compile with -D... -> MUST exit rc=1 with a failing check):
//   -DSTRATA_NEGCTL_EXL3_PREFILL_UNIFORM_OFFSET       (mixed v8 treated as base + expert * stride)
//   -DSTRATA_NEGCTL_EXL3_PREFILL_SKIP_AUTHORITATIVE   (layout-vs-v8-record consistency check skipped)
//   -DSTRATA_NEGCTL_EXL3_PREFILL_ALLOW_MIXED_PEER     (peer mode allowed on mixed v8)
//   -DSTRATA_NEGCTL_EXL3_PREFILL_ALLOW_UNIFORM_CACHE  (uniform cache open allowed on mixed v8)
//   -DSTRATA_NEGCTL_EXL3_PREFILL_SKIP_HOOK_CHECK      (missing hooks accepted)
//   -DSTRATA_NEGCTL_EXL3_PREFILL_SKIP_F16A_SEAM       (F16A small-expert seam left unwired/no-op)
#include "strata/exl3_loader.hpp"
#include "strata/prefill/exl3_integration.hpp"
#include "strata/prefill/exl3_prefill_wiring.hpp"
#include "exl3_w3_fixture.hpp"

#include <cmath>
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

std::vector<std::string> g_tmp_paths;

std::string tmp_path(const std::string& name) {
    const auto p = std::filesystem::temp_directory_path() /
                   ("exl3-prefill-wiring-test-" + std::to_string((long long) getpid()) + "-" + name);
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

struct TestCtx {
    const strata::exl3load::Exl3Pack* pack = nullptr;
    const Exl3PromptHooks* cpu = nullptr;   // CPU host hooks for dequant/gemm/swiglu
    std::vector<std::vector<uint8_t>> blobs;  // per-expert staged blobs (loaded from record offsets)
    int64_t exl3_layer = 0;                    // layer id reported as EXL3; negative = none
    bool thin_blob = false;
    bool fail_resolve = false;
    int64_t resolve_calls = 0;
    int64_t last_layer = -1;
    int64_t last_expert = -1;
    uint64_t last_blob_bytes = 0;
    std::vector<int64_t> resolved_experts;
};

bool test_layer_is_exl3(void* raw, int64_t layer) {
    auto* t = static_cast<TestCtx*>(raw);
    return t && t->exl3_layer >= 0 && layer == t->exl3_layer;
}

bool test_resolve(void* raw, int64_t layer, int64_t expert, const uint8_t** blob, uint64_t* bytes) {
    auto* t = static_cast<TestCtx*>(raw);
    if (!t) return false;
    ++t->resolve_calls;
    t->last_layer = layer;
    t->last_expert = expert;
    t->resolved_experts.push_back(expert);
    if (t->fail_resolve || !blob || !bytes || layer != t->exl3_layer) return false;
    if (expert < 0 || (size_t) expert >= t->blobs.size()) return false;
    const auto& b = t->blobs[(size_t) expert];
    if (b.empty()) return false;
    if (t->thin_blob) {
        *blob = b.data();
        *bytes = 1;   // deliberately shorter than the v8 record/blob layout
        t->last_blob_bytes = 1;
        return true;
    }
    *blob = b.data();
    *bytes = b.size();
    t->last_blob_bytes = b.size();
    return true;
}

bool test_dequant(void* raw, const uint8_t* blob, const ExpertDequantLayout& lay, uint16_t* gu16,
                  uint16_t* down16, void* stream) {
    auto* t = static_cast<TestCtx*>(raw);
    if (!t || !t->cpu) return false;
    return t->cpu->dequant_expert_f16(t->cpu->ctx, blob, lay, gu16, down16, stream);
}

struct Fixture {
    strata::exl3load::Exl3Pack pack;
    std::vector<Exl3PrefillLayerBinding> bindings;
    std::vector<std::vector<uint8_t>> blobs;
};

bool load_fixture(const std::string& path, const exl3_w3_fixture::Spec& spec, Fixture& f, std::string& err) {
    if (!exl3_w3_fixture::write_pack(path, spec, err)) return false;
    if (!strata::exl3load::load_exl3_pack(path, f.pack, err)) return false;
    if (!build_exl3_prefill_bindings(f.pack, f.bindings, err)) return false;
    if (f.pack.expert_layouts.size() != 1 || f.bindings.size() != 1) {
        err = "fixture exposes one v8 layer";
        return false;
    }
    const auto& recs = f.pack.expert_layouts[0].records;
    f.blobs.resize(recs.size());
    for (size_t e = 0; e < recs.size(); ++e) {
        if (!load_pack_range(f.pack, recs[e].offset, recs[e].blob_bytes, f.blobs[e], err)) return false;
    }
    return true;
}

struct SeamBuffers {
    std::vector<uint16_t> x, gu16, down16, h16;
    std::vector<float> gu_acc, down_acc;
};

void init_seam_buffers(SeamBuffers& b, int64_t rows, int64_t N, int64_t F) {
    b.x.resize((size_t) rows * N);
    for (size_t i = 0; i < b.x.size(); ++i) {
        const float v = 0.2f * std::sin((float) i * 0.31f + 0.7f);
        b.x[i] = strata::kernels::f16_from_f32(v);
    }
    b.gu16.assign((size_t) 2 * F * N, 0);
    b.down16.assign((size_t) N * F, 0);
    b.gu_acc.assign((size_t) rows * 2 * F, 0.0f);
    b.h16.assign((size_t) rows * F, 0);
    b.down_acc.assign((size_t) rows * N, 0.0f);
}

Exl3SeamRun make_run(const Fixture& f, int64_t expert, int64_t rows, SeamBuffers& b, int64_t N, int64_t F) {
    Exl3SeamRun r;
    r.layer = 0;
    r.binding = &f.bindings[0];
    r.expert = expert;
    r.n_embd = N;
    r.n_ff = F;
    r.routed_rows = rows;
    r.x = b.x.data();
    r.gu16 = b.gu16.data();
    r.down16 = b.down16.data();
    r.gu_acc = b.gu_acc.data();
    r.h16 = b.h16.data();
    r.down_acc = b.down_acc.data();
    r.gu_capacity_bytes = b.gu16.size() * 2;
    r.down_capacity_bytes = b.down16.size() * 2;
    r.stream = nullptr;
    return r;
}

void test_bindings_and_mixed_offsets() {
    std::string err;
    Fixture tiny;
    check(load_fixture(tmp_path("tiny.exl3pack"), exl3_w3_fixture::Spec{}, tiny, err),
          "tiny fixture loads + builds bindings [" + err + "]");
    check(tiny.bindings.size() == 1 && tiny.bindings[0].layer == 0 && tiny.bindings[0].n_embd == 128 &&
              tiny.bindings[0].n_ff == 128 && tiny.bindings[0].experts.size() == 1 &&
              tiny.bindings[0].v8_summary.valid && tiny.bindings[0].v8_summary.uniform_stride,
          "tiny binding geometry + uniform v8 summary");
    {
        const auto& rec = tiny.pack.expert_layouts[0].records[0];
        const auto& lay = tiny.bindings[0].experts[0];
        check(lay.blob_offset == rec.offset && lay.blob_bytes == rec.blob_bytes &&
                  lay.gate.shape.k == 128 && lay.up.shape.k == 128 && lay.down.shape.k == 128 &&
                  lay.gate.shape.n == 128 && lay.down.shape.n == 128,
              "tiny expert layout matches v8 record offset/blob_bytes");
    }

    // Mixed-rate 3-expert v8 layer: expert 1 has different gate/up/down rates/sizes, so a uniform
    // base + expert * stride assumption must disagree with the per-expert record offsets.
    Fixture mixed;
    check(load_fixture(tmp_path("mixed3.exl3pack"), exl3_w3_fixture::Spec{128, 128, 3, true, false, false}, mixed, err),
          "mixed v8 fixture (3 experts) loads + builds bindings [" + err + "]");
    const bool mixed_ok = mixed.bindings.size() == 1 && mixed.bindings[0].experts.size() == 3;
    check(mixed_ok && mixed.bindings[0].v8_summary.valid && !mixed.bindings[0].v8_summary.uniform_stride &&
              mixed.bindings[0].v8_summary.has_variable_rate,
          "mixed v8 binding summary exposes non-uniform stride");
    if (mixed_ok) {
        const auto& recs = mixed.pack.expert_layouts[0].records;
        bool all_match = true;
        for (size_t e = 0; e < mixed.bindings[0].experts.size(); ++e) {
            all_match = all_match && mixed.bindings[0].experts[e].blob_offset == recs[e].offset &&
                        mixed.bindings[0].experts[e].blob_bytes == recs[e].blob_bytes &&
                        mixed.blobs[e].size() == recs[e].blob_bytes;
        }
        check(all_match, "mixed v8 every expert layout uses its own record offset/blob_bytes");
        check(recs[1].blob_bytes != recs[0].blob_bytes &&
                  recs[2].offset != recs[0].offset + 2 * recs[0].blob_bytes,
              "mixed v8 fixture defeats uniform base+expert*stride indexing");
    }
}

void test_seams_dispatch_hooks() {
    std::string err;
    Fixture mixed;
    check(load_fixture(tmp_path("seams.exl3pack"), exl3_w3_fixture::Spec{128, 128, 3, true, false, false}, mixed, err),
          "seams fixture loads [" + err + "]");
    if (mixed.bindings.size() != 1) return;
    const int64_t N = 128, F = 128;

    strata::prefill::exl3::HostPackPromptCtx cpu_ctx;
    cpu_ctx.pack = &mixed.pack;
    const Exl3PromptHooks cpu_hooks = strata::prefill::exl3::make_host_prompt_hooks(&cpu_ctx);

    TestCtx t;
    t.pack = &mixed.pack;
    t.cpu = &cpu_hooks;
    t.blobs = mixed.blobs;
    Exl3PrefillHost host;
    host.ctx = &t;
    host.layers = mixed.bindings.data();
    host.n_layers = mixed.bindings.size();
    host.layer_is_exl3 = &test_layer_is_exl3;
    host.resolve_expert = &test_resolve;
    host.dequant_expert_f16 = &test_dequant;
    Exl3EngineOps ops;
    ops.ctx = &cpu_ctx;
    ops.gemm_f16 = cpu_hooks.gemm_f16;
    ops.swiglu_interleaved = cpu_hooks.swiglu_interleaved;

    // Per-expert compute seam: every mixed expert dispatches once (dequant once + 2 GEMM + 1 swiglu).
    for (int64_t e = 0; e < 3; ++e) {
        cpu_ctx.resolve_calls = cpu_ctx.dequant_calls = cpu_ctx.gemm_calls = cpu_ctx.swiglu_calls = 0;
        t.resolve_calls = 0;
        t.resolved_experts.clear();
        SeamBuffers b;
        init_seam_buffers(b, 5, N, F);
        Exl3SeamRun run = make_run(mixed, e, 5, b, N, F);
        PromptRunStats st;
        err.clear();
        check(dispatch_exl3_prefill_seam(Exl3PrefillSeam::PerExpertCompute, host, ops, run, &st, err),
              "per-expert seam dispatches expert " + std::to_string(e) + " [" + err + "]");
        check(t.resolve_calls == 1 && t.last_layer == 0 && t.last_expert == e &&
                  t.last_blob_bytes == mixed.bindings[0].experts[(size_t) e].blob_bytes &&
                  st.dequant_calls == 1 && st.gemm_calls == 2 && st.swiglu_calls == 1 && st.routed_rows == 5 &&
                  cpu_ctx.dequant_calls == 1 && cpu_ctx.gemm_calls == 2 && cpu_ctx.swiglu_calls == 1,
              "per-expert seam hook counts + authoritative expert blob for expert " + std::to_string(e));
        bool nonzero = false;
        for (float v : b.down_acc) nonzero = nonzero || (std::fabs(v) > 0.0f);
        check(nonzero, "per-expert seam wrote FP32 down_acc output for expert " + std::to_string(e));
    }

    // F16A small-expert fallback seam (33..63 rows): same hook contract, same output bits as per-expert seam.
    {
        cpu_ctx.resolve_calls = cpu_ctx.dequant_calls = cpu_ctx.gemm_calls = cpu_ctx.swiglu_calls = 0;
        t.resolve_calls = 0;
        t.resolved_experts.clear();
        SeamBuffers b_f16, b_ref;
        init_seam_buffers(b_f16, 40, N, F);
        init_seam_buffers(b_ref, 40, N, F);
        Exl3SeamRun r_f16 = make_run(mixed, 1, 40, b_f16, N, F);
        PromptRunStats st_f16;
        err.clear();
        check(dispatch_exl3_prefill_seam(Exl3PrefillSeam::F16ASmallExpert, host, ops, r_f16, &st_f16, err),
              "F16A small seam dispatches expert 1 [" + err + "]");
        check(t.resolve_calls == 1 && t.last_expert == 1 && st_f16.dequant_calls == 1 && st_f16.gemm_calls == 2 &&
                  st_f16.swiglu_calls == 1 && st_f16.routed_rows == 40 && cpu_ctx.dequant_calls == 1 &&
                  cpu_ctx.gemm_calls == 2 && cpu_ctx.swiglu_calls == 1,
              "F16A small seam hook counts + authoritative expert blob");
        cpu_ctx.dequant_calls = cpu_ctx.gemm_calls = cpu_ctx.swiglu_calls = 0;
        Exl3SeamRun r_ref = make_run(mixed, 1, 40, b_ref, N, F);
        PromptRunStats st_ref;
        check(dispatch_exl3_prefill_seam(Exl3PrefillSeam::PerExpertCompute, host, ops, r_ref, &st_ref, err),
              "per-expert seam reference run for F16A compare [" + err + "]");
        check(b_f16.down_acc.size() == b_ref.down_acc.size() &&
                  std::memcmp(b_f16.down_acc.data(), b_ref.down_acc.data(), b_f16.down_acc.size() * sizeof(float)) == 0,
              "F16A small seam output is bitwise identical to per-expert seam");

        // F16A seam matches the prefill branch's 33..63 small-expert window (32 and 64 refused fail-closed).
        SeamBuffers b_bad;
        init_seam_buffers(b_bad, 64, N, F);
        Exl3SeamRun r_bad = make_run(mixed, 1, 64, b_bad, N, F);
        err.clear();
        check(!dispatch_exl3_prefill_seam(Exl3PrefillSeam::F16ASmallExpert, host, ops, r_bad, nullptr, err) &&
                  err.find("33..63") != std::string::npos,
              "F16A small seam rejects 64 routed rows fail-closed [" + err + "]");
        SeamBuffers b_low;
        init_seam_buffers(b_low, 32, N, F);
        Exl3SeamRun r_low = make_run(mixed, 1, 32, b_low, N, F);
        err.clear();
        check(!dispatch_exl3_prefill_seam(Exl3PrefillSeam::F16ASmallExpert, host, ops, r_low, nullptr, err) &&
                  err.find("33..63") != std::string::npos,
              "F16A small seam rejects 32 routed rows fail-closed [" + err + "]");
        SeamBuffers b_zero;
        init_seam_buffers(b_zero, 1, N, F);
        Exl3SeamRun r_zero = make_run(mixed, 1, 0, b_zero, N, F);
        err.clear();
        check(!dispatch_exl3_prefill_seam(Exl3PrefillSeam::F16ASmallExpert, host, ops, r_zero, nullptr, err),
              "F16A small seam rejects zero routed rows fail-closed");

        // Scheduled device blob is honored explicitly (bridge resolver not called) and must cover the v8 record.
        cpu_ctx.resolve_calls = cpu_ctx.dequant_calls = cpu_ctx.gemm_calls = cpu_ctx.swiglu_calls = 0;
        t.resolve_calls = 0;
        t.fail_resolve = true;
        SeamBuffers b_sched, b_ref3;
        init_seam_buffers(b_sched, 3, N, F);
        init_seam_buffers(b_ref3, 3, N, F);
        Exl3SeamRun r_sched = make_run(mixed, 1, 3, b_sched, N, F);
        r_sched.scheduled_blob = mixed.blobs[1].data();
        r_sched.scheduled_blob_bytes = mixed.blobs[1].size();
        PromptRunStats st_sched;
        err.clear();
        check(dispatch_exl3_prefill_seam(Exl3PrefillSeam::PerExpertCompute, host, ops, r_sched, &st_sched, err),
              "scheduled device blob dispatches without loader resolver [" + err + "]");
        check(t.resolve_calls == 0 && st_sched.blob_bytes == (int64_t) mixed.blobs[1].size() &&
                  st_sched.dequant_calls == 1 && st_sched.gemm_calls == 2 && st_sched.swiglu_calls == 1,
              "scheduled blob path honors engine pointer (no resolve hook call, record-size bytes)");
        t.fail_resolve = false;
        Exl3SeamRun r_res3 = make_run(mixed, 1, 3, b_ref3, N, F);
        PromptRunStats st_res3;
        err.clear();
        check(dispatch_exl3_prefill_seam(Exl3PrefillSeam::PerExpertCompute, host, ops, r_res3, &st_res3, err),
              "resolver path reference for scheduled-blob compare [" + err + "]");
        check(std::memcmp(b_sched.down_acc.data(), b_ref3.down_acc.data(),
                          b_sched.down_acc.size() * sizeof(float)) == 0,
              "scheduled blob output bitwise equals resolver path");
        SeamBuffers b_thin_sched;
        init_seam_buffers(b_thin_sched, 3, N, F);
        Exl3SeamRun r_thin_sched = make_run(mixed, 1, 3, b_thin_sched, N, F);
        r_thin_sched.scheduled_blob = mixed.blobs[1].data();
        r_thin_sched.scheduled_blob_bytes = mixed.bindings[0].experts[1].blob_bytes - 1;
        err.clear();
        check(!dispatch_exl3_prefill_seam(Exl3PrefillSeam::PerExpertCompute, host, ops, r_thin_sched, nullptr, err) &&
                  err.find("scheduled device blob") != std::string::npos,
              "thin scheduled device blob fails closed [" + err + "]");
    }
}

void test_guards_and_fail_closed() {
    std::string err;
    Fixture mixed, tiny;
    check(load_fixture(tmp_path("guard-mixed.exl3pack"), exl3_w3_fixture::Spec{128, 128, 3, true, false, false},
                       mixed, err),
          "guard mixed fixture loads [" + err + "]");
    check(load_fixture(tmp_path("guard-tiny.exl3pack"), exl3_w3_fixture::Spec{}, tiny, err),
          "guard tiny fixture loads [" + err + "]");
    if (mixed.bindings.size() != 1 || tiny.bindings.size() != 1) return;
    const int64_t N = 128, F = 128;
    strata::prefill::exl3::HostPackPromptCtx cpu_ctx;
    cpu_ctx.pack = &mixed.pack;
    const Exl3PromptHooks cpu_hooks = strata::prefill::exl3::make_host_prompt_hooks(&cpu_ctx);
    TestCtx t;
    t.cpu = &cpu_hooks;
    t.blobs = mixed.blobs;
    Exl3PrefillHost host;
    host.ctx = &t;
    host.layers = mixed.bindings.data();
    host.n_layers = mixed.bindings.size();
    host.layer_is_exl3 = &test_layer_is_exl3;
    host.resolve_expert = &test_resolve;
    host.dequant_expert_f16 = &test_dequant;
    Exl3EngineOps ops;
    ops.ctx = &cpu_ctx;
    ops.gemm_f16 = cpu_hooks.gemm_f16;
    ops.swiglu_interleaved = cpu_hooks.swiglu_interleaved;

    // Mixed-v8 peer mode and uniform cache open refused; sized-cache path allowed.
    err.clear();
    check(!validate_exl3_prefill_host(host, true, false, err) &&
              (err.find("basin peer") != std::string::npos || err.find("peer refusal") != std::string::npos),
          "mixed-v8 peer mode refused with peer_refusal_reason [" + err + "]");
    err.clear();
    check(!validate_exl3_prefill_host(host, false, true, err) &&
              err.find("uniform cache open") != std::string::npos,
          "mixed-v8 uniform cache open refused [" + err + "]");
    err.clear();
    check(validate_exl3_prefill_host(host, false, false, err), "mixed-v8 sized-cache mode allowed [" + err + "]");

    // Uniform single-expert v8 remains eligible for peer and uniform cache open.
    TestCtx ut;
    ut.cpu = &cpu_hooks;
    ut.blobs = tiny.blobs;
    Exl3PrefillHost uhost = host;
    uhost.ctx = &ut;
    uhost.layers = tiny.bindings.data();
    uhost.n_layers = tiny.bindings.size();
    err.clear();
    check(validate_exl3_prefill_host(uhost, true, true, err), "uniform v8 peer + uniform cache allowed [" + err + "]");

    // Non-EXL3 layer resolution: attaches nothing, leaves existing engine fallback path unchanged.
    TestCtx nt;
    nt.cpu = &cpu_hooks;
    nt.blobs = mixed.blobs;
    nt.exl3_layer = -1;
    Exl3PrefillHost nhost = host;
    nhost.ctx = &nt;
    const Exl3PrefillLayerBinding* found = reinterpret_cast<const Exl3PrefillLayerBinding*>(0x1);
    bool is_exl3 = true;
    err.clear();
    check(resolve_exl3_prefill_layer(nhost, 0, &found, &is_exl3, err) && !is_exl3 && found == nullptr &&
              nt.resolve_calls == 0,
          "non-EXL3 layer resolves as fallback with no hook calls [" + err + "]");

    // Scheduling/cache preconditions: mixed-v8 refuses active engine staging/cache + uniform cache open;
    // uniform v8 requires exact engine blob byte match; uniform peer/cache allowed.
    {
        err.clear();
        check(!validate_exl3_prefill_scheduling(mixed.bindings[0], true, 0, false, err) &&
                  err.find("mixed/non-uniform") != std::string::npos,
              "mixed-v8 active engine staging/cache refused fail-closed [" + err + "]");
        err.clear();
        check(validate_exl3_prefill_scheduling(mixed.bindings[0], false, 0, false, err),
              "mixed-v8 with no engine staging/cache passes scheduling check [" + err + "]");
        err.clear();
        check(!validate_exl3_prefill_scheduling(mixed.bindings[0], false, 0, true, err) &&
                  err.find("uniform cache open") != std::string::npos,
              "mixed-v8 scheduling + uniform cache open refused [" + err + "]");
        const uint64_t ubytes = tiny.bindings[0].v8_summary.blob_bytes_per_expert;
        err.clear();
        check(validate_exl3_prefill_scheduling(tiny.bindings[0], true, ubytes, false, err),
              "uniform v8 engine-staged blob-byte match passes [" + err + "]");
        err.clear();
        check(!validate_exl3_prefill_scheduling(tiny.bindings[0], true, ubytes - 1, false, err) &&
                  err.find("refuse mis-schedule") != std::string::npos,
              "uniform v8 engine staged byte-count mismatch refused [" + err + "]");
        err.clear();
        check(validate_exl3_prefill_scheduling(tiny.bindings[0], true, ubytes, true, err),
              "uniform v8 scheduling + uniform cache allowed [" + err + "]");
    }

    // Missing/ineligible hooks fail closed.
    Exl3PrefillHost missing = host;
    missing.layer_is_exl3 = nullptr;
    err.clear();
    check(!validate_exl3_prefill_host(missing, false, false, err) && !err.empty(),
          "missing layer_is_exl3 hook fails closed [" + err + "]");
    err.clear();
    check(!resolve_exl3_prefill_layer(missing, 0, &found, &is_exl3, err),
          "resolve missing layer_is_exl3 hook fails closed [" + err + "]");
    missing = host;
    missing.resolve_expert = nullptr;
    err.clear();
    check(!validate_exl3_prefill_host(missing, false, false, err), "missing resolve_expert hook fails closed");
    missing = host;
    missing.dequant_expert_f16 = nullptr;
    SeamBuffers b;
    init_seam_buffers(b, 3, N, F);
    Exl3SeamRun run = make_run(mixed, 0, 3, b, N, F);
    err.clear();
    check(!dispatch_exl3_prefill_seam(Exl3PrefillSeam::PerExpertCompute, missing, ops, run, nullptr, err),
          "dispatch missing dequant_expert_f16 hook fails closed");

    // Missing engine hooks fail closed.
    Exl3EngineOps no_gemm = ops;
    no_gemm.gemm_f16 = nullptr;
    err.clear();
    check(!dispatch_exl3_prefill_seam(Exl3PrefillSeam::PerExpertCompute, host, no_gemm, run, nullptr, err),
          "dispatch missing engine gemm hook fails closed");
    Exl3EngineOps no_sw = ops;
    no_sw.swiglu_interleaved = nullptr;
    err.clear();
    check(!dispatch_exl3_prefill_seam(Exl3PrefillSeam::F16ASmallExpert, host, no_sw, run, nullptr, err),
          "dispatch missing engine swiglu hook fails closed");

    // Thin host / missing binding / not-EXL3 layer fail closed.
    Exl3PrefillHost thin = host;
    thin.layers = nullptr;
    thin.n_layers = 0;
    err.clear();
    check(!validate_exl3_prefill_host(thin, false, false, err) && err.find("thin") != std::string::npos,
          "thin host with no v8 bindings fails closed [" + err + "]");
    err.clear();
    check(!resolve_exl3_prefill_layer(thin, 0, &found, &is_exl3, err),
          "EXL3 layer without v8 binding fails closed [" + err + "]");
    Exl3PrefillHost layer0 = host;
    t.exl3_layer = 1;   // layer_is_exl3 true for layer 1, but bindings only carry layer 0
    err.clear();
    check(!resolve_exl3_prefill_layer(layer0, 1, &found, &is_exl3, err) &&
              err.find("no v8 layer binding") != std::string::npos,
          "EXL3 layer id with no binding fails closed [" + err + "]");
    t.exl3_layer = 0;

    // Wrong geometry, out-of-range expert, null binding, layer not EXL3.
    Exl3SeamRun bad = run;
    bad.n_embd = 64;
    err.clear();
    check(!dispatch_exl3_prefill_seam(Exl3PrefillSeam::PerExpertCompute, host, ops, bad, nullptr, err) &&
              err.find("geometry") != std::string::npos,
          "dispatch geometry mismatch fails closed [" + err + "]");
    bad = run;
    bad.expert = 9;
    err.clear();
    check(!dispatch_exl3_prefill_seam(Exl3PrefillSeam::PerExpertCompute, host, ops, bad, nullptr, err),
          "dispatch out-of-range expert fails closed");
    bad = run;
    bad.binding = nullptr;
    err.clear();
    check(!dispatch_exl3_prefill_seam(Exl3PrefillSeam::PerExpertCompute, host, ops, bad, nullptr, err),
          "dispatch null binding fails closed");
    Exl3PrefillHost notx = host;
    notx.ctx = &nt;
    err.clear();
    check(!dispatch_exl3_prefill_seam(Exl3PrefillSeam::PerExpertCompute, notx, ops, run, nullptr, err),
          "dispatch on non-EXL3 layer fails closed");

    // Authoritative v8 record vs layout mismatch in a tampered binding fails closed.
    {
        std::vector<Exl3PrefillLayerBinding> tampered = mixed.bindings;
        tampered[0].experts[1].blob_offset += 1;
        Exl3PrefillHost thost = host;
        thost.layers = tampered.data();
        SeamBuffers tb;
        init_seam_buffers(tb, 3, N, F);
        Exl3SeamRun tr = make_run(mixed, 1, 3, tb, N, F);
        tr.binding = &tampered[0];
        err.clear();
        check(!dispatch_exl3_prefill_seam(Exl3PrefillSeam::PerExpertCompute, thost, ops, tr, nullptr, err) &&
                  (err.find("v8 record") != std::string::npos || err.find("authoritative") != std::string::npos),
              "tampered layout vs v8 record offset fails closed [" + err + "]");
    }

    // Thin blob / resolver / dequant failures fail closed.
    t.thin_blob = true;
    err.clear();
    check(!dispatch_exl3_prefill_seam(Exl3PrefillSeam::PerExpertCompute, host, ops, run, nullptr, err) &&
              err.find("shorter") != std::string::npos,
          "thin resolver blob fails closed [" + err + "]");
    t.thin_blob = false;
    t.fail_resolve = true;
    err.clear();
    check(!dispatch_exl3_prefill_seam(Exl3PrefillSeam::PerExpertCompute, host, ops, run, nullptr, err) &&
              err.find("could not resolve") != std::string::npos,
          "resolver failure fails closed [" + err + "]");
    t.fail_resolve = false;
    cpu_ctx.fail_dequant = true;
    err.clear();
    check(!dispatch_exl3_prefill_seam(Exl3PrefillSeam::PerExpertCompute, host, ops, run, nullptr, err),
          "dequant hook failure fails closed");
    cpu_ctx.fail_dequant = false;

    // Half-step / codebook mismatch / unsupported family fixtures refused at binding build.
    Fixture badfix;
    err.clear();
    check(!load_fixture(tmp_path("guard-halfstep.exl3pack"),
                        exl3_w3_fixture::Spec{128, 128, 1, false, true, false}, badfix, err) &&
              err.find("half-step") != std::string::npos,
          "half-step fixture refused by binding build [" + err + "]");
    err.clear();
    check(!load_fixture(tmp_path("guard-cbmiss.exl3pack"),
                        exl3_w3_fixture::Spec{128, 128, 1, false, false, true}, badfix, err) &&
              err.find("common codebook") != std::string::npos,
          "codebook-mismatch fixture refused by binding build [" + err + "]");
}

void test_prefill_source_wiring(const char* prefill_path) {
    if (!prefill_path || !prefill_path[0]) return;
    std::ifstream f(prefill_path);
    check(static_cast<bool>(f), "prefill.cpp source opens for seam wiring check");
    if (!f) return;
    const std::string src((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    check(src.find("Exl3PrefillSeam::PerExpertCompute") != std::string::npos,
          "prefill.cpp per-expert compute seam calls dispatch with PerExpertCompute");
    check(src.find("Exl3PrefillSeam::F16ASmallExpert") != std::string::npos,
          "prefill.cpp F16A small-expert branch calls dispatch with F16ASmallExpert");
    check(src.find("validate_exl3_prefill_host") != std::string::npos &&
              src.find("resolve_exl3_prefill_layer") != std::string::npos,
          "prefill.cpp validates host + resolves EXL3 layers");
    check(src.find("blob_dequant_f16(blob_dev, m.dq_gu[q], m.dq_d[q], m.cs);") != std::string::npos &&
              src.find("blob_dequant_f16(blob, m.dq_gu[0], m.dq_d[0], m.cs);") != std::string::npos,
          "non-EXL3 fallback dequant calls preserved in both branches");
    check(src.find("if (exl3_layer)") != std::string::npos,
          "EXL3 dispatch is guarded by exl3_layer (default-off host absent)");
}

}  // namespace

int main(int argc, char** argv) {
    test_bindings_and_mixed_offsets();
    test_seams_dispatch_hooks();
    test_guards_and_fail_closed();
    test_prefill_source_wiring(argc > 1 ? argv[1] : nullptr);
    cleanup_tmp_paths();
    std::printf("exl3_prefill_wiring_test: %d checks, %d failed\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
