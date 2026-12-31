// tests/prefill/exl3_w3_integration_test.cpp - host-only tests for the EXL3 W3 integration seam (card 6f3272).
// No GPU, no model/weights: builds a tiny deterministic canonical UHX3PACK fixture, loads it through the merged
// loader, resolves dense + v8 expert matrices, runs the prompt orchestration with CPU hooks end-to-end against an
// independent reference, and checks placement/peer/graph policy and fail-closed refusals.
#include "strata/exl3_loader.hpp"
#include "strata/exl3_pack.hpp"
#include "strata/prefill/exl3_integration.hpp"
#include "strata/prefill/exl3_prompt_graph.hpp"
#include "exl3_w3_fixture.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <unistd.h>
#include <string>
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
                   ("exl3-w3-integration-test-" + std::to_string((long long) getpid()) + "-" + name);
    std::error_code ec;
    std::filesystem::remove_all(p, ec);
    return p.string();
}

void test_fixture_host_path() {
    const std::string path = tmp_path("tiny.exl3pack");
    std::string err;
    check(exl3_w3_fixture::write_pack(path, exl3_w3_fixture::Spec{}, err),
          "tiny canonical fixture writes [" + err + "]");
    strata::exl3load::Exl3Pack pack;
    check(strata::exl3load::load_exl3_pack(path, pack, err), "loader accepts tiny canonical pack [" + err + "]");
    check(pack.schema == strata::exl3load::Exl3PackSchema::CanonicalSingleFileV1 &&
              pack.manifest.family == "lfm3" && pack.expert_layouts.size() == 1 && pack.dense.size() == 1,
          "loader exposes lfm3 family + v8 expert layout + dense descriptor");

    std::vector<V8LayerTable> layers;
    std::vector<V8LayerSummary> sums;
    check(build_v8_tables_from_pack(pack, layers, sums, err), "v8 tables build from loader [" + err + "]");
    check(layers.size() == 1 && sums.size() == 1 && sums[0].valid && sums[0].uniform_stride,
          "single-expert v8 table is valid/uniform");

    ExpertDequantLayout lay;
    strata::kernels::exl3_w32::PackedExpertHook ph;
    check(resolve_expert_layout_from_pack(pack, 0, 0, lay, &ph, err),
          "expert layout resolves from pack [" + err + "]");
    check(lay.blob_bytes > 0 && lay.gate.shape.k == 128 && lay.up.shape.k == 128 &&
              lay.gate.shape.n == 128 && lay.down.shape.k == 128 && lay.down.shape.n == 128,
          "resolved expert geometry is 128x128 gate/up/down");
    check(ph.n_embd == 128 && ph.n_ff == 128 && ph.gu_type != 0 && ph.d_type != 0,
          "pack-v1 expert hook carries record type tags");

    std::vector<uint8_t> blob;
    const auto& rec = pack.expert_layouts[0].records[0];
    check(load_pack_range(pack, rec.offset, rec.blob_bytes, blob, err),
          "expert blob range reads through loader descriptor [" + err + "]");
    check(blob.size() == lay.blob_bytes, "blob extent matches resolved v8 record");

    ph.blob = blob.data();
    ph.blob_bytes = blob.size();
    const auto mats = strata::kernels::exl3_w32::packed_expert_mats(ph);
    check(mats.layout_ok && mats.native_ok, "packed_expert_mats layout+native ok on tiny expert");
    check(mats.gate_off == lay.gate.suh_off && mats.up_off == lay.up.suh_off &&
              mats.down_off == lay.down.suh_off,
          "packed_expert_mats offsets match prompt ExpertDequantLayout");
    check(mats.gate.trellis == reinterpret_cast<const uint32_t*>(blob.data() + lay.gate.trellis_off),
          "packed_expert_mats trellis view matches prompt layout");

    std::vector<uint8_t> dense_bytes;
    const strata::exl3load::Exl3DenseDesc* dense_desc = nullptr;
    check(resolve_dense_from_pack(pack, "blk.0.attn_gate.weight", dense_bytes, &dense_desc, err),
          "dense tensor resolves through loader [" + err + "]");
    check(dense_desc && dense_desc->dtype == "F16" && dense_bytes.size() == 8 * 16 * 2 &&
              dense_bytes[0] == 11 && dense_bytes[1] == 48,
          "dense bytes match fixture descriptor");

    // End-to-end prompt path with CPU hooks vs an independent exl3_pack reference.
    HostPackPromptCtx ctx;
    ctx.pack = &pack;
    Exl3PromptHooks hooks = make_host_prompt_hooks(&ctx);
    const int64_t T = 3, N = 128, F = 128;
    std::vector<uint16_t> x((size_t) T * N);
    for (int64_t i = 0; i < T * N; ++i) {
        const float v = 0.25f * std::sin((float) i * 0.37f + 0.5f);
        x[(size_t) i] = strata::kernels::f16_from_f32(v);
    }
    std::vector<uint16_t> gu16((size_t) 2 * F * N), down16((size_t) N * F);
    std::vector<float> gu_acc((size_t) T * 2 * F), down_acc((size_t) T * N);
    std::vector<uint16_t> h16((size_t) T * F);
    PromptRun run;
    run.layer = 0;
    run.expert = 0;
    run.layout = &lay;
    run.n_embd = N;
    run.n_ff = F;
    run.gu_capacity_bytes = gu16.size() * 2;
    run.down_capacity_bytes = down16.size() * 2;
    run.x = x.data();
    run.routed_rows = T;
    run.gu16 = gu16.data();
    run.down16 = down16.data();
    run.gu_acc = gu_acc.data();
    run.h16 = h16.data();
    run.down_acc = down_acc.data();
    PromptRunStats st;
    check(run_exl3_prompt_expert(run, hooks, st, &err), "prompt run succeeds with host hooks [" + err + "]");
    check(st.dequant_calls == 1 && st.gemm_calls == 2 && st.swiglu_calls == 1 &&
              st.routed_rows == T && st.blob_bytes == (int64_t) lay.blob_bytes,
          "dequantize-once + 2 GEMM + 1 swiglu stats");
    check(ctx.resolve_calls == 1 && ctx.dequant_calls == 1 && ctx.gemm_calls == 2 && ctx.swiglu_calls == 1,
          "hook invocation counts match prompt contract");

    // Independent reference: use PackReader::decode_weight_f32 on each role matrix, transpose, GEMM/swiglu.
    strata::exl3pack::PackReader reader;
    check(reader.open(path, err), "exl3_pack reader opens fixture [" + err + "]");
    const auto* player = reader.find_expert_layout(0);
    check(player != nullptr, "exl3_pack reader finds expert layout");
    auto ref_weight = [&](int role, int k, int n) {
        strata::exl3pack::MatrixDesc md;
        std::string rerr;
        if (!reader.expert_matrix_desc(*player, 0, role, md, rerr)) return std::vector<float>();
        std::vector<float> w;
        if (!reader.decode_weight_f32(md, w, rerr)) return std::vector<float>();
        std::vector<float> t((size_t) k * n);
        for (int i = 0; i < k; ++i)
            for (int j = 0; j < n; ++j) t[(size_t) j * k + i] = w[(size_t) i * n + j];
        return t;
    };
    const auto ref_g = ref_weight(0, 128, 128);
    const auto ref_u = ref_weight(1, 128, 128);
    const auto ref_d = ref_weight(2, 128, 128);
    check(!ref_g.empty() && !ref_u.empty() && !ref_d.empty(), "reference weights decode");
    std::vector<float> ref_down((size_t) T * N, 0.0f);
    for (int64_t t = 0; t < T; ++t) {
        std::vector<uint16_t> ref_h((size_t) F, 0);
        for (int64_t j = 0; j < F; ++j) {
            float ag = 0.0f, au = 0.0f;
            for (int64_t i = 0; i < N; ++i) {
                const float xv = strata::kernels::f32_from_f16(x[(size_t) t * N + i]);
                ag += xv * ref_g[(size_t) j * N + i];
                au += xv * ref_u[(size_t) j * N + i];
            }
            const float gv = strata::kernels::f32_from_f16(
                strata::kernels::f16_from_f32(ag));
            const float uv = strata::kernels::f32_from_f16(
                strata::kernels::f16_from_f32(au));
            const float silu = gv / (1.0f + std::exp(-gv));
            ref_h[(size_t) j] = strata::kernels::f16_from_f32(silu * uv);
        }
        for (int64_t i = 0; i < N; ++i) {
            float acc = 0.0f;
            for (int64_t j = 0; j < F; ++j) {
                acc += strata::kernels::f32_from_f16(ref_h[(size_t) j]) * ref_d[(size_t) i * F + j];
            }
            ref_down[(size_t) t * N + i] = acc;
        }
    }
    double max_rel = 0.0, max_ref = 0.0;
    for (size_t i = 0; i < down_acc.size(); ++i) {
        max_ref = std::max(max_ref, std::fabs((double) ref_down[i]));
        max_rel = std::max(max_rel, std::fabs((double) down_acc[i] - (double) ref_down[i]));
    }
    max_rel /= std::max(max_ref, 1e-12);
    // Host hooks use decode_weight_f32 f32 -> FP16 weights and F32 gemm; reference uses F32 weights directly, so
    // the only difference is the FP16 gu16/down16 weights the prompt path contract requires.
    std::printf("  host prompt reference max_rel=%.3e\n", max_rel);
    check(max_rel <= 2e-2, "host prompt output matches independent reference within FP16-weight tolerance");

    // Zero routed rows does no resolve/dequant/GEMM.
    HostPackPromptCtx zctx;
    zctx.pack = &pack;
    Exl3PromptHooks zh = make_host_prompt_hooks(&zctx);
    PromptRun zr = run;
    zr.routed_rows = 0;
    check(run_exl3_prompt_expert(zr, zh, st, &err) && zctx.resolve_calls == 0 && zctx.dequant_calls == 0 &&
              zctx.gemm_calls == 0,
          "zero routed rows do no work");
}

void test_mixed_v8_and_refusals() {
    std::string err;
    const std::string mpath = tmp_path("mixed.exl3pack");
    check(exl3_w3_fixture::write_pack(mpath, exl3_w3_fixture::Spec{128, 128, 2, true, false, false}, err),
          "mixed-v8 fixture writes");
    strata::exl3load::Exl3Pack pack;
    check(strata::exl3load::load_exl3_pack(mpath, pack, err), "mixed-v8 loader accepts [" + err + "]");
    std::vector<V8LayerTable> layers;
    std::vector<V8LayerSummary> sums;
    check(build_v8_tables_from_pack(pack, layers, sums, err) && sums.size() == 1 && sums[0].valid &&
              !sums[0].uniform_stride && sums[0].has_variable_rate && sums[0].min_blob_bytes != sums[0].max_blob_bytes,
          "mixed-v8 per-expert blob sizes/types detected");
    const V8UniformityAudit audit = audit_v8_uniformity(sums);
    check(!audit.peer_allowed && !audit.peer_refusal.empty() &&
              audit.peer_refusal.find("basin peer") != std::string::npos,
          "mixed-v8 peer refusal recorded");
    V8PlacementBudgets budgets;
    budgets.vram_bytes = 1ull << 30;
    budgets.ram_bytes = 1ull << 20;
    budgets.guard_bytes = 64;
    const V8PlacementPlan plan = plan_v8_placement(layers, {{0, 0}, {0, 1}}, budgets);
    check(plan.ok && plan.entries.size() == 2 && plan.entries[1].offset !=
              plan.entries[0].offset + plan.entries[0].blob_bytes + plan.entries[1].blob_bytes,
          "placement uses per-expert v8 offsets");
    Exl3GraphRequest gr;
    gr.n_steps = 1;
    gr.fixed_nodes_per_step = 4;
    gr.exl3_experts_per_step = 2;
    gr.dequant_nodes_per_expert = 6;  // reconstruct + left + right per matrix x 3 matrices
    const Exl3GraphZonePlan gp = plan_exl3_graph_zone(gr);
    check(gp.ok && gp.capture_safe && gp.est_nodes <= strata::core::kHipGraphMaxNodes,
          "integration graph node plan under hard cap");

    ExpertDequantLayout lay;
    strata::kernels::exl3_w32::PackedExpertHook ph;
    check(resolve_expert_layout_from_pack(pack, 0, 0, lay, &ph, err) &&
              resolve_expert_layout_from_pack(pack, 0, 1, lay, &ph, err),
          "both mixed-rate experts resolve");

    // Half-step down k2=3 (mul1) is format-valid but the prompt integration must fail closed.
    const std::string hpath = tmp_path("halfstep.exl3pack");
    check(exl3_w3_fixture::write_pack(hpath, exl3_w3_fixture::Spec{128, 128, 1, false, true, false}, err),
          "half-step fixture writes");
    strata::exl3load::Exl3Pack hpack;
    check(strata::exl3load::load_exl3_pack(hpath, hpack, err), "half-step loader accepts format [" + err + "]");
    err.clear();
    check(!resolve_expert_layout_from_pack(hpack, 0, 0, lay, &ph, err) &&
              err.find("half-step") != std::string::npos,
          "half-step k2 refused fail-closed by integration resolver [" + err + "]");
    std::vector<uint8_t> hblob;
    const auto& hrec = hpack.expert_layouts[0].records[0];
    check(load_pack_range(hpack, hrec.offset, hrec.blob_bytes, hblob, err), "half-step blob reads");
    strata::kernels::exl3_w32::PackedExpertHook hph;
    hph.blob = hblob.data();
    hph.blob_bytes = hblob.size();
    hph.n_embd = 128;
    hph.n_ff = 128;
    hph.gu_type = hrec.gu_type;
    hph.d_type = hrec.d_type;
    const auto hmats = strata::kernels::exl3_w32::packed_expert_mats(hph);
    check(hmats.layout_ok && !hmats.native_ok,
          "half-step pack layout_ok=true but native Wave32 dispatch native_ok=false");

    // Codebook mismatch (down cb=1 vs gate/up cb=2) is refused by the prompt common-codebook contract.
    const std::string cpath = tmp_path("cbmiss.exl3pack");
    check(exl3_w3_fixture::write_pack(cpath, exl3_w3_fixture::Spec{128, 128, 1, false, false, true}, err),
          "cb-mismatch fixture writes");
    strata::exl3load::Exl3Pack cpack;
    check(strata::exl3load::load_exl3_pack(cpath, cpack, err), "cb-mismatch loader accepts format [" + err + "]");
    err.clear();
    check(!resolve_expert_layout_from_pack(cpack, 0, 0, lay, &ph, err) &&
              err.find("common codebook") != std::string::npos,
          "gate/up/down codebook mismatch refused [" + err + "]");
    err.clear();
    check(!resolve_expert_layout_from_pack(cpack, 3, 0, lay, &ph, err) &&
              err.find("unknown layer") != std::string::npos,
          "unknown layer refused");
    check(!resolve_expert_layout_from_pack(cpack, 0, 9, lay, &ph, err) &&
              err.find("out of range") != std::string::npos,
          "out-of-range expert refused");

    // Short blob and hook failure fail closed in run_exl3_prompt_expert.
    strata::exl3load::Exl3Pack pack2;
    const std::string tpath = tmp_path("short.exl3pack");
    check(exl3_w3_fixture::write_pack(tpath, exl3_w3_fixture::Spec{}, err), "tiny fixture2 writes");
    check(strata::exl3load::load_exl3_pack(tpath, pack2, err), "tiny fixture2 loads");
    ExpertDequantLayout lay2;
    check(resolve_expert_layout_from_pack(pack2, 0, 0, lay2, &ph, err), "tiny layout2 resolves");
    HostPackPromptCtx ctx;
    ctx.pack = &pack2;
    Exl3PromptHooks hooks = make_host_prompt_hooks(&ctx);
    std::vector<uint16_t> x(128, 0), gu16(2 * 128 * 128), down16(128 * 128), h16(128);
    std::vector<float> gu_acc(2 * 128), down_acc(128);
    PromptRun run;
    run.layer = 0;
    run.expert = 0;
    run.layout = &lay2;
    run.n_embd = 128;
    run.n_ff = 128;
    run.gu_capacity_bytes = gu16.size() * 2;
    run.down_capacity_bytes = down16.size() * 2;
    run.x = x.data();
    run.routed_rows = 1;
    run.gu16 = gu16.data();
    run.down16 = down16.data();
    run.gu_acc = gu_acc.data();
    run.h16 = h16.data();
    run.down_acc = down_acc.data();
    PromptRunStats st;
    ctx.fail_dequant = true;
    err.clear();
    check(!run_exl3_prompt_expert(run, hooks, st, &err) && err.find("dequant_expert_f16 failed") != std::string::npos,
          "dequant hook failure fails closed");
    ctx.fail_dequant = false;
    ctx.fail_resolve = true;
    err.clear();
    check(!run_exl3_prompt_expert(run, hooks, st, &err) && err.find("could not resolve") != std::string::npos,
          "resolve hook failure fails closed");
    Exl3PromptHooks missing = hooks;
    missing.dequant_expert_f16 = nullptr;
    check(!run_exl3_prompt_expert(run, missing, st, &err), "missing dequant hook fails closed");
}

void test_selection_and_family_refusals() {
    std::string err;
    const std::string path = tmp_path("select.exl3pack");
    check(exl3_w3_fixture::write_pack(path, exl3_w3_fixture::Spec{}, err), "selection fixture writes");
    const char* argv[] = {"--exl3-pack", path.c_str()};
    strata::exl3load::Exl3CliOptions cli;
    check(strata::exl3load::parse_exl3_cli(3, argv, cli, err), "CLI parses --exl3-pack [" + err + "]");
    strata::exl3load::Exl3SelectRequest req;
    req.cli = cli;
    auto no_env = [](const char*) -> const char* { return nullptr; };
    req.env_lookup = no_env;
    strata::exl3load::Exl3Selection sel;
    check(strata::exl3load::select_model_source(req, sel, err),
          "select_model_source resolves CLI pack [" + err + "]");
    check(sel.format == strata::exl3load::ModelSourceFormat::Exl3Pack && sel.exl3_validated &&
              sel.family == "lfm3" && sel.pack_schema == strata::exl3load::Exl3PackSchema::CanonicalSingleFileV1,
          "selection returns validated canonical lfm3 pack");
    static const char* s_env_pack_path = nullptr;
    s_env_pack_path = path.c_str();
    auto env_pack = [](const char* name) -> const char* {
        if (std::strcmp(name, "STRATA_EXL3_PACK") == 0) return s_env_pack_path;
        return nullptr;
    };
    strata::exl3load::Exl3SelectRequest ereq;
    ereq.env_lookup = env_pack;
    strata::exl3load::Exl3Selection esel;
    check(strata::exl3load::select_model_source(ereq, esel, err),
          "select_model_source resolves env STRATA_EXL3_PACK [" + err + "]");
    check(esel.format == strata::exl3load::ModelSourceFormat::Exl3Pack && esel.exl3_validated,
          "env selection validates canonical pack");
    check(strata::exl3load::exl3_family_refusal("qwen4exp").empty() &&
              !strata::exl3load::exl3_family_refusal("not-a-family").empty(),
          "qwen4exp simulated family accepted; unknown family refused explicitly");
    check(strata::exl3load::exl3_family_refusal("lfm3").empty(), "lfm3 family is implemented");
}

}  // namespace

int main() {
    test_fixture_host_path();
    test_mixed_v8_and_refusals();
    test_selection_and_family_refusals();
    std::printf("exl3_w3_integration_test: %d checks, %d failed\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
