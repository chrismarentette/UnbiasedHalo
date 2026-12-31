// src/prefill/exl3_prefill_wiring.cpp - see include/strata/prefill/exl3_prefill_wiring.hpp.
#include "strata/prefill/exl3_prefill_wiring.hpp"

#include "strata/prefill/exl3_integration.hpp"

#include <string>
#include <vector>

namespace strata::prefill::exl3 {
namespace {

using strata::exl3load::Exl3ExpertLayoutDesc;
using strata::exl3load::Exl3Pack;

const Exl3ExpertLayoutDesc* find_expert_layout(const Exl3Pack& pack, int64_t layer) {
    for (const auto& l : pack.expert_layouts) {
        if ((int64_t) l.layer == layer) return &l;
    }
    return nullptr;
}

bool layout_matches_v8_record(const V8LayerTable& table, int64_t expert, const ExpertDequantLayout& lay) {
#if defined(STRATA_NEGCTL_EXL3_PREFILL_SKIP_AUTHORITATIVE)
    (void) table; (void) expert; (void) lay;
    return true;
#else
    if (expert < 0 || expert >= table.n_expert || (size_t) expert >= table.experts.size()) return false;
    const V8Record& r = table.experts[(size_t) expert];
    return lay.blob_offset == r.offset && lay.blob_bytes == r.blob_bytes;
#endif
}

bool valid_binding(const Exl3PrefillLayerBinding& b, std::string& err) {
    if (b.layer < 0 || b.n_embd <= 0 || b.n_ff <= 0) {
        err = "exl3 prefill: invalid layer binding geometry";
        return false;
    }
    std::string serr;
    const V8LayerSummary s = summarize_v8_layer(b.v8_table, &serr);
    if (!s.valid || !b.v8_summary.valid) {
        err = "exl3 prefill: invalid v8 summary for layer " + std::to_string(b.layer) +
              (serr.empty() ? std::string() : (": " + serr));
        return false;
    }
    if (b.v8_table.layer != b.layer || (size_t) b.v8_table.n_expert != b.v8_table.experts.size() ||
        b.experts.size() != b.v8_table.experts.size()) {
        err = "exl3 prefill: layer " + std::to_string(b.layer) + " v8 table/binding size mismatch";
        return false;
    }
    for (size_t e = 0; e < b.experts.size(); ++e) {
        if (!layout_matches_v8_record(b.v8_table, (int64_t) e, b.experts[e])) {
            err = "exl3 prefill: layer " + std::to_string(b.layer) + " expert " + std::to_string(e) +
                  " layout does not match its authoritative v8 record offset/blob_bytes";
            return false;
        }
    }
    return true;
}

struct HookBridge {
    const Exl3PrefillHost* host = nullptr;
    const Exl3EngineOps* ops = nullptr;
};

bool bridge_resolve(void* raw, int64_t layer, int64_t expert, const uint8_t** blob, uint64_t* bytes) {
    auto* b = static_cast<HookBridge*>(raw);
    if (!b || !b->host || !b->host->resolve_expert) return false;
    return b->host->resolve_expert(b->host->ctx, layer, expert, blob, bytes);
}

bool bridge_dequant(void* raw, const uint8_t* blob, const ExpertDequantLayout& lay, uint16_t* gu16,
                    uint16_t* down16, void* stream) {
    auto* b = static_cast<HookBridge*>(raw);
    if (!b || !b->host || !b->host->dequant_expert_f16) return false;
    return b->host->dequant_expert_f16(b->host->ctx, blob, lay, gu16, down16, stream);
}

bool bridge_gemm(void* raw, const uint16_t* x, const uint16_t* w, float* y, int64_t T, int64_t N, int64_t K,
                 void* stream) {
    auto* b = static_cast<HookBridge*>(raw);
    if (!b || !b->ops || !b->ops->gemm_f16) return false;
    return b->ops->gemm_f16(b->ops->ctx, x, w, y, T, N, K, stream);
}

bool bridge_swiglu(void* raw, const float* gu, uint16_t* h16, int64_t rows, int64_t n_ff, void* stream) {
    auto* b = static_cast<HookBridge*>(raw);
    if (!b || !b->ops || !b->ops->swiglu_interleaved) return false;
    return b->ops->swiglu_interleaved(b->ops->ctx, gu, h16, rows, n_ff, stream);
}

bool host_hooks_present(const Exl3PrefillHost& host) {
#if defined(STRATA_NEGCTL_EXL3_PREFILL_SKIP_HOOK_CHECK)
    (void) host;
    return true;
#else
    return host.layer_is_exl3 != nullptr && host.resolve_expert != nullptr && host.dequant_expert_f16 != nullptr;
#endif
}

}  // namespace

bool build_exl3_prefill_bindings(const Exl3Pack& pack, std::vector<Exl3PrefillLayerBinding>& layers,
                                 std::string& err) {
    layers.clear();
    std::vector<V8LayerTable> tables;
    std::vector<V8LayerSummary> summaries;
    if (!build_v8_tables_from_pack(pack, tables, summaries, err)) return false;
    layers.reserve(tables.size());
    for (size_t i = 0; i < tables.size(); ++i) {
        const Exl3ExpertLayoutDesc* desc = find_expert_layout(pack, tables[i].layer);
        if (!desc) {
            err = "exl3 prefill: no loader expert_layouts descriptor for layer " + std::to_string(tables[i].layer);
            layers.clear();
            return false;
        }
        Exl3PrefillLayerBinding b;
        b.layer = tables[i].layer;
        b.n_embd = desc->n_embd;
        b.n_ff = desc->n_ff;
        b.v8_table = tables[i];
        b.v8_summary = summaries[i];
        b.experts.resize((size_t) desc->n_experts);
        for (int64_t e = 0; e < (int64_t) desc->n_experts; ++e) {
            ExpertDequantLayout lay;
            strata::kernels::exl3_w32::PackedExpertHook ph;
            if (!resolve_expert_layout_from_pack(pack, b.layer, e, lay, &ph, err)) {
                err = "exl3 prefill: layer " + std::to_string(b.layer) + " expert " + std::to_string(e) +
                      ": " + err;
                layers.clear();
                return false;
            }
#if defined(STRATA_NEGCTL_EXL3_PREFILL_UNIFORM_OFFSET)
            // Planted negative control: apply a uniform base + expert * stride instead of the v8 record offset.
            if (!b.v8_table.experts.empty()) {
                const uint64_t base = b.v8_table.experts[0].offset;
                const uint64_t stride = b.v8_table.experts[0].blob_bytes;
                lay.blob_offset = base + (uint64_t) e * stride;
            }
#endif
            if (!layout_matches_v8_record(b.v8_table, e, lay)) {
                err = "exl3 prefill: layer " + std::to_string(b.layer) + " expert " + std::to_string(e) +
                      " resolved layout does not match the v8 record offset/blob_bytes";
                layers.clear();
                return false;
            }
            b.experts[(size_t) e] = lay;
        }
        if (!valid_binding(b, err)) {
            layers.clear();
            return false;
        }
        layers.push_back(std::move(b));
    }
    return true;
}

bool resolve_exl3_prefill_layer(const Exl3PrefillHost& host, int64_t layer,
                                const Exl3PrefillLayerBinding** out, bool* is_exl3, std::string& err) {
    if (out) *out = nullptr;
    if (is_exl3) *is_exl3 = false;
    if (!host_hooks_present(host)) {
        err = "exl3 prefill: missing layer/resolve/dequant hook in attached EXL3 host";
        return false;
    }
#if defined(STRATA_NEGCTL_EXL3_PREFILL_SKIP_HOOK_CHECK)
    if (!host.layer_is_exl3) return true;
#endif
    const bool ex = host.layer_is_exl3(host.ctx, layer);
    if (is_exl3) *is_exl3 = ex;
    if (!ex) return true;
    if (!host.layers || host.n_layers == 0) {
        err = "exl3 prefill: thin fixture: EXL3 layer " + std::to_string(layer) + " has no v8 layer bindings";
        return false;
    }
    const Exl3PrefillLayerBinding* found = nullptr;
    for (size_t i = 0; i < host.n_layers; ++i) {
        if (host.layers[i].layer == layer) { found = &host.layers[i]; break; }
    }
    if (!found) {
        err = "exl3 prefill: EXL3 layer " + std::to_string(layer) + " has no v8 layer binding";
        return false;
    }
    if (!valid_binding(*found, err)) return false;
    if (out) *out = found;
    return true;
}

bool validate_exl3_prefill_host(const Exl3PrefillHost& host, bool peer_mode, bool uniform_cache_open,
                                std::string& err) {
    if (!host_hooks_present(host)) {
        err = "exl3 prefill: missing layer/resolve/dequant hook in attached EXL3 host";
        return false;
    }
    if (!host.layers || host.n_layers == 0) {
        err = "exl3 prefill: thin fixture: attached EXL3 host has no v8 layer bindings";
        return false;
    }
    std::vector<V8LayerSummary> summaries;
    summaries.reserve(host.n_layers);
    for (size_t i = 0; i < host.n_layers; ++i) {
        if (!valid_binding(host.layers[i], err)) return false;
        for (size_t j = 0; j < i; ++j) {
            if (host.layers[j].layer == host.layers[i].layer) {
                err = "exl3 prefill: duplicate EXL3 layer binding " + std::to_string(host.layers[i].layer);
                return false;
            }
        }
        summaries.push_back(host.layers[i].v8_summary);
    }
    if (peer_mode) {
        const std::string refusal = peer_refusal_reason(summaries);
        if (!refusal.empty()) {
#if defined(STRATA_NEGCTL_EXL3_PREFILL_ALLOW_MIXED_PEER)
            (void) refusal;
#else
            err = refusal;
            return false;
#endif
        }
        const V8OpenVerdict pv = v8_peer_open_verdict(summaries);
        if (!pv.allowed) {
#if defined(STRATA_NEGCTL_EXL3_PREFILL_ALLOW_MIXED_PEER)
            (void) pv;
#else
            err = pv.refusal;
            return false;
#endif
        }
    }
    if (uniform_cache_open) {
        const V8OpenVerdict uv = v8_uniform_cache_open_verdict(summaries);
        if (!uv.allowed) {
#if defined(STRATA_NEGCTL_EXL3_PREFILL_ALLOW_UNIFORM_CACHE)
            (void) uv;
#else
            err = uv.refusal;
            return false;
#endif
        }
    }
    const V8OpenVerdict sv = v8_sized_cache_open_verdict(summaries);
    if (!sv.allowed) {
        err = sv.refusal;
        return false;
    }
    return true;
}

bool dispatch_exl3_prefill_seam(Exl3PrefillSeam seam, const Exl3PrefillHost& host, const Exl3EngineOps& ops,
                                const Exl3SeamRun& run, PromptRunStats* stats, std::string& err) {
    if (stats) *stats = PromptRunStats{};
    auto fail = [&](const std::string& why) {
        err = why;
        return false;
    };
#if defined(STRATA_NEGCTL_EXL3_PREFILL_SKIP_F16A_SEAM)
    if (seam == Exl3PrefillSeam::F16ASmallExpert) return true;
#endif
    if (!host_hooks_present(host)) return fail("exl3 prefill: missing layer/resolve/dequant hook");
    if (!ops.gemm_f16 || !ops.swiglu_interleaved) return fail("exl3 prefill: missing engine gemm/swiglu hook");
#if defined(STRATA_NEGCTL_EXL3_PREFILL_SKIP_HOOK_CHECK)
    if (!host.layer_is_exl3) return fail("exl3 prefill: missing layer_is_exl3 hook");
#else
    if (!host.layer_is_exl3(host.ctx, run.layer)) return fail("exl3 prefill: layer is not an EXL3 layer");
#endif
    if (!run.binding) return fail("exl3 prefill: null layer binding");
    const Exl3PrefillLayerBinding& b = *run.binding;
    if (b.layer != run.layer) return fail("exl3 prefill: layer binding does not match run layer");
    if (run.expert < 0 || (size_t) run.expert >= b.experts.size()) {
        return fail("exl3 prefill: expert " + std::to_string(run.expert) + " out of range for layer " +
                    std::to_string(run.layer));
    }
    if (!valid_binding(b, err)) return false;
    const ExpertDequantLayout& lay = b.experts[(size_t) run.expert];
    if (run.n_embd != b.n_embd || run.n_ff != b.n_ff) {
        return fail("exl3 prefill: run geometry (" + std::to_string(run.n_embd) + "x" +
                    std::to_string(run.n_ff) + ") does not match binding (" + std::to_string(b.n_embd) + "x" +
                    std::to_string(b.n_ff) + ")");
    }
    if (seam == Exl3PrefillSeam::F16ASmallExpert) {
        if (run.routed_rows <= 0 || run.routed_rows >= 64) {
            return fail("exl3 prefill: F16A small-expert seam requires 1..63 routed rows (got " +
                        std::to_string(run.routed_rows) + ")");
        }
    }
    HookBridge bridge;
    bridge.host = &host;
    bridge.ops = &ops;
    Exl3PromptHooks hooks;
    hooks.ctx = &bridge;
    hooks.resolve_expert = &bridge_resolve;
    hooks.dequant_expert_f16 = &bridge_dequant;
    hooks.gemm_f16 = &bridge_gemm;
    hooks.swiglu_interleaved = &bridge_swiglu;

    PromptRun pr;
    pr.layer = run.layer;
    pr.expert = run.expert;
    pr.layout = &lay;
    pr.n_embd = run.n_embd;
    pr.n_ff = run.n_ff;
    pr.gu_capacity_bytes = run.gu_capacity_bytes;
    pr.down_capacity_bytes = run.down_capacity_bytes;
    pr.x = run.x;
    pr.routed_rows = run.routed_rows;
    pr.gu16 = run.gu16;
    pr.down16 = run.down16;
    pr.gu_acc = run.gu_acc;
    pr.h16 = run.h16;
    pr.down_acc = run.down_acc;
    pr.stream = run.stream;
    PromptRunStats local;
    const bool ok = run_exl3_prompt_expert(pr, hooks, local, &err);
    if (ok && stats) *stats = local;
    return ok;
}

}  // namespace strata::prefill::exl3
