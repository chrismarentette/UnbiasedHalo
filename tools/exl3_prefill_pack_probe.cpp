// tools/exl3_prefill_pack_probe.cpp - bounded host probe for a staged canonical EXL3 pack (card e52156).
// Validates loader -> v8 layer bindings -> per-expert record/layout authority -> mixed-v8 peer/uniform-cache
// refusals, and runs a bounded CPU-reference prompt dispatch through dispatch_exl3_prefill_seam() when the
// selected layer's matrix fits --max-matrix-elems.  No GPU, no weight downloads, no full-model load; writes a
// JSON receipt and exits non-zero on any failed check (fail-closed).
#include "strata/exl3_loader.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/prefill/exl3_integration.hpp"
#include "strata/prefill/exl3_prefill_wiring.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

using namespace strata::prefill::exl3;

namespace {

int g_checks = 0;
int g_fails = 0;
std::vector<std::string> g_failed;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_fails;
        g_failed.push_back(what);
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}

struct ProbeCtx {
    const Exl3PromptHooks* cpu = nullptr;
    int64_t layer = 0;
    int64_t resolve_calls = 0;
};

bool probe_layer(void* raw, int64_t layer) {
    auto* c = static_cast<ProbeCtx*>(raw);
    return c && layer == c->layer;
}

bool probe_resolve(void* raw, int64_t layer, int64_t expert, const uint8_t** blob, uint64_t* bytes) {
    auto* c = static_cast<ProbeCtx*>(raw);
    if (!c || !c->cpu) return false;
    ++c->resolve_calls;
    return c->cpu->resolve_expert(c->cpu->ctx, layer, expert, blob, bytes);
}

bool probe_dequant(void* raw, const uint8_t* blob, const ExpertDequantLayout& lay, uint16_t* gu16,
                   uint16_t* down16, void* stream) {
    auto* c = static_cast<ProbeCtx*>(raw);
    return c && c->cpu && c->cpu->dequant_expert_f16(c->cpu->ctx, blob, lay, gu16, down16, stream);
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

}  // namespace

int main(int argc, char** argv) {
    std::string pack_path, receipt_path;
    int64_t max_experts = 2, rows = 2;
    uint64_t max_matrix_elems = 2ull * 1024ull * 1024ull;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--pack" && i + 1 < argc) pack_path = argv[++i];
        else if (a == "--receipt" && i + 1 < argc) receipt_path = argv[++i];
        else if (a == "--max-experts" && i + 1 < argc) max_experts = std::atoll(argv[++i]);
        else if (a == "--rows" && i + 1 < argc) rows = std::atoll(argv[++i]);
        else if (a == "--max-matrix-elems" && i + 1 < argc) max_matrix_elems = (uint64_t) std::atoll(argv[++i]);
        else {
            std::fprintf(stderr, "usage: %s --pack PACK --receipt JSON [--max-experts N] [--rows N] [--max-matrix-elems N]\n",
                         argv[0]);
            return 2;
        }
    }
    if (pack_path.empty() || receipt_path.empty()) {
        std::fprintf(stderr, "probe: --pack and --receipt are required\n");
        return 2;
    }

    std::string err;
    strata::exl3load::Exl3Pack pack;
    const bool loaded = strata::exl3load::load_exl3_pack(pack_path, pack, err);
    check(loaded, "loader accepts canonical EXL3 pack [" + err + "]");

    std::vector<Exl3PrefillLayerBinding> bindings;
    if (loaded) {
        err.clear();
        const bool built = build_exl3_prefill_bindings(pack, bindings, err);
        check(built, "build_exl3_prefill_bindings succeeds [" + err + "]");
    }
    check(!bindings.empty(), "pack exposes at least one bindable v8 expert layer");

    int64_t cpu_experts = 0;
    bool cpu_skipped = false;
    bool mixed_refusals_ok = true;
    std::string family = pack.manifest.family;
    if (!bindings.empty()) {
        ProbeCtx pctx;
        strata::prefill::exl3::HostPackPromptCtx cpu_ctx;
        cpu_ctx.pack = &pack;
        const Exl3PromptHooks cpu_hooks = strata::prefill::exl3::make_host_prompt_hooks(&cpu_ctx);
        pctx.cpu = &cpu_hooks;
        pctx.layer = bindings[0].layer;

        Exl3PrefillHost host;
        host.ctx = &pctx;
        host.layers = bindings.data();
        host.n_layers = bindings.size();
        host.layer_is_exl3 = &probe_layer;
        host.resolve_expert = &probe_resolve;
        host.dequant_expert_f16 = &probe_dequant;

        err.clear();
        const bool validated = validate_exl3_prefill_host(host, false, false, err);
        check(validated, "mixed/sized-cache host validation passes [" + err + "]");
        const bool any_nonuniform = [&] {
            for (const auto& b : bindings) if (!b.v8_summary.uniform_stride) return true;
            return false;
        }();
        if (any_nonuniform) {
            err.clear();
            const bool peer_allowed = validate_exl3_prefill_host(host, true, false, err);
            const bool peer_refused = !peer_allowed && (err.find("basin peer") != std::string::npos ||
                                                        err.find("peer refusal") != std::string::npos);
            mixed_refusals_ok = mixed_refusals_ok && peer_refused;
            check(peer_refused, "mixed-v8 peer mode refused with peer refusal reason");
            err.clear();
            const bool cache_allowed = validate_exl3_prefill_host(host, false, true, err);
            const bool cache_refused = !cache_allowed && err.find("uniform cache open") != std::string::npos;
            mixed_refusals_ok = mixed_refusals_ok && cache_refused;
            check(cache_refused, "mixed-v8 uniform cache open refused");
        } else {
            err.clear();
            const bool uvalid = validate_exl3_prefill_host(host, true, true, err);
            check(uvalid, "uniform v8 peer + uniform cache validation passes [" + err + "]");
        }

        // Per-expert record/layout authority over every binding (never base + expert * stride).
        bool all_match = true;
        for (const auto& b : bindings) {
            const auto* desc = [&]() -> const strata::exl3load::Exl3ExpertLayoutDesc* {
                for (const auto& l : pack.expert_layouts) if ((int64_t) l.layer == b.layer) return &l;
                return nullptr;
            }();
            if (!desc || desc->records.size() != b.experts.size()) { all_match = false; continue; }
            for (size_t e = 0; e < b.experts.size(); ++e) {
                all_match = all_match && b.experts[e].blob_offset == desc->records[e].offset &&
                            b.experts[e].blob_bytes == desc->records[e].blob_bytes;
            }
        }
        check(all_match, "all expert layouts match authoritative v8 record offsets/blob_bytes");

        const Exl3PrefillLayerBinding& b = bindings[0];
        const uint64_t elems = (uint64_t) b.n_embd * (uint64_t) b.n_ff;
        if (elems > max_matrix_elems) {
            cpu_skipped = true;
        } else {
            Exl3EngineOps ops;
            ops.ctx = &cpu_ctx;
            ops.gemm_f16 = cpu_hooks.gemm_f16;
            ops.swiglu_interleaved = cpu_hooks.swiglu_interleaved;
            const int64_t n_take = std::min<int64_t>(max_experts, (int64_t) b.experts.size());
            for (int64_t e = 0; e < n_take; ++e) {
                if (rows <= 0 || rows > 64) { check(false, "probe --rows must be 1..64"); break; }
                std::vector<uint16_t> x((size_t) rows * (size_t) b.n_embd);
                for (size_t i = 0; i < x.size(); ++i) {
                    const float v = 0.25f * std::sin((float) i * 0.37f + 0.5f + (float) e);
                    x[i] = strata::kernels::f16_from_f32(v);
                }
                std::vector<uint16_t> gu16((size_t) 2 * (size_t) b.n_ff * (size_t) b.n_embd);
                std::vector<uint16_t> down16((size_t) b.n_embd * (size_t) b.n_ff);
                std::vector<float> gu_acc((size_t) rows * 2 * (size_t) b.n_ff);
                std::vector<uint16_t> h16((size_t) rows * (size_t) b.n_ff);
                std::vector<float> down_acc((size_t) rows * (size_t) b.n_embd);
                Exl3SeamRun run;
                run.layer = b.layer;
                run.binding = &b;
                run.expert = e;
                run.n_embd = b.n_embd;
                run.n_ff = b.n_ff;
                run.routed_rows = rows;
                run.x = x.data();
                run.gu16 = gu16.data();
                run.down16 = down16.data();
                run.gu_acc = gu_acc.data();
                run.h16 = h16.data();
                run.down_acc = down_acc.data();
                run.gu_capacity_bytes = gu16.size() * 2;
                run.down_capacity_bytes = down16.size() * 2;
                pctx.resolve_calls = 0;
                cpu_ctx.resolve_calls = cpu_ctx.dequant_calls = cpu_ctx.gemm_calls = cpu_ctx.swiglu_calls = 0;
                PromptRunStats st;
                err.clear();
                const bool ok = dispatch_exl3_prefill_seam(Exl3PrefillSeam::PerExpertCompute, host, ops, run, &st, err);
                check(ok, "CPU dispatch expert " + std::to_string(e) + " [" + err + "]");
                bool finite = true;
                for (float v : down_acc) finite = finite && std::isfinite(v);
                check(ok && st.dequant_calls == 1 && st.gemm_calls == 2 && st.swiglu_calls == 1 &&
                          pctx.resolve_calls == 1 && cpu_ctx.dequant_calls == 1 && finite,
                      "dispatch hook counts + finite output for expert " + std::to_string(e));
                if (ok) ++cpu_experts;
            }
        }
    }

    std::string json = "{\n";
    json += "  \"ok\": " + std::string(g_fails == 0 ? "true" : "false") + ",\n";
    json += "  \"pack\": \"" + json_escape(pack_path) + "\",\n";
    json += "  \"family\": \"" + json_escape(family) + "\",\n";
    json += "  \"layers\": " + std::to_string(bindings.size()) + ",\n";
    json += "  \"experts_layer0\": " + std::to_string(bindings.empty() ? 0 : (long long) bindings[0].experts.size()) + ",\n";
    json += "  \"uniform_stride_layer0\": " +
            std::string(!bindings.empty() && bindings[0].v8_summary.uniform_stride ? "true" : "false") + ",\n";
    json += "  \"mixed_refusals_ok\": " + std::string(mixed_refusals_ok ? "true" : "false") + ",\n";
    json += "  \"cpu_dispatch_experts\": " + std::to_string(cpu_experts) + ",\n";
    json += "  \"cpu_dispatch_skipped_too_large\": " + std::string(cpu_skipped ? "true" : "false") + ",\n";
    json += "  \"checks\": " + std::to_string(g_checks) + ",\n";
    json += "  \"failed\": " + std::to_string(g_fails) + ",\n";
    json += "  \"failed_checks\": [";
    for (size_t i = 0; i < g_failed.size(); ++i) {
        if (i) json += ", ";
        json += "\"" + json_escape(g_failed[i]) + "\"";
    }
    json += "]\n}\n";
    std::ofstream out(receipt_path, std::ios::binary);
    out << json;
    out.close();
    std::printf("exl3_prefill_pack_probe: %d checks, %d failed (layers=%zu cpu_experts=%lld)\n", g_checks, g_fails,
                bindings.size(), (long long) cpu_experts);
    return g_fails == 0 ? 0 : 1;
}
