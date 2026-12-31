// src/prefill/exl3_dense_wiring.cpp - see include/strata/prefill/exl3_dense_wiring.hpp.
#include "strata/prefill/exl3_dense_wiring.hpp"

#include <algorithm>
#include <cstring>

namespace strata::prefill::exl3 {
namespace {

using strata::exl3load::Exl3DenseDesc;
using strata::exl3load::Exl3MatrixDesc;
using strata::exl3load::Exl3Pack;

const char* const kRoleNames[kDenseProjectionRoles] = {
    "attn_q", "attn_k", "attn_v", "attn_o", "mlp_gate", "mlp_up", "mlp_down",
};

// Strict dense-projection suffix classification.  Names are the substring after `<layer_prefix>`, e.g.
// `model.layers.7.self_attn.q_proj` or `model.layers.7.mlp.gate_proj.weight`.  Routed-expert roles
// (`...experts.E...`), attention gate_proj (`self_attn.gate_proj`, non-128 LFM3 gate), norms, conv and
// embedding tensors are intentionally NOT classified here.
bool classify_dense_suffix(const std::string& suffix, DenseProjectionRole& role) {
    struct Entry {
        const char* base;
        DenseProjectionRole role;
    };
    static const Entry table[] = {
        {"self_attn.q_proj", DenseProjectionRole::AttnQ},
        {"self_attn.k_proj", DenseProjectionRole::AttnK},
        {"self_attn.v_proj", DenseProjectionRole::AttnV},
        {"self_attn.o_proj", DenseProjectionRole::AttnO},
        {"feed_forward.w1", DenseProjectionRole::MlpGate},
        {"feed_forward.w3", DenseProjectionRole::MlpUp},
        {"feed_forward.w2", DenseProjectionRole::MlpDown},
        {"mlp.gate_proj", DenseProjectionRole::MlpGate},
        {"mlp.up_proj", DenseProjectionRole::MlpUp},
        {"mlp.down_proj", DenseProjectionRole::MlpDown},
        {"mlp.shared_expert.gate_proj", DenseProjectionRole::MlpGate},
        {"mlp.shared_expert.up_proj", DenseProjectionRole::MlpUp},
        {"mlp.shared_expert.down_proj", DenseProjectionRole::MlpDown},
    };
    for (const auto& e : table) {
        const std::string base(e.base);
        if (suffix == base || suffix == base + ".weight") {
            role = e.role;
            return true;
        }
    }
    return false;
}

bool layer_prefixes(int64_t layer, std::string out[2]) {
    if (layer < 0) return false;
    const std::string l = std::to_string(layer);
    out[0] = "model.layers." + l + ".";
    out[1] = "layers." + l + ".";
    return true;
}

bool classify_layer_name(const std::string& name, int64_t layer, DenseProjectionRole& role) {
    std::string prefixes[2];
    if (!layer_prefixes(layer, prefixes)) return false;
    for (const auto& p : prefixes) {
        if (name.size() > p.size() && name.compare(0, p.size(), p) == 0) {
            return classify_dense_suffix(name.substr(p.size()), role);
        }
    }
    return false;
}

bool role_family_attention(DenseProjectionRole r) {
    return r == DenseProjectionRole::AttnQ || r == DenseProjectionRole::AttnK ||
           r == DenseProjectionRole::AttnV || r == DenseProjectionRole::AttnO;
}

const Exl3MatrixDesc* find_unique_matrix_desc(const Exl3Pack& pack, const std::string& name) {
    const Exl3MatrixDesc* found = nullptr;
    size_t matches = 0;
    for (const auto& m : pack.matrices) {
        if (m.name == name) {
            if (!found) found = &m;
            ++matches;
        }
    }
    return matches == 1 ? found : nullptr;
}

[[maybe_unused]] bool name_is_raw_dense(const Exl3Pack& pack, const std::string& name) {
    for (const auto& d : pack.dense) {
        if (d.name == name) return true;
    }
    return false;
}

[[maybe_unused]] bool spans_overlap(uint64_t a_off, uint64_t a_bytes, uint64_t b_off, uint64_t b_bytes) {
    if (a_bytes == 0 || b_bytes == 0) return false;
    if (a_off > UINT64_MAX - a_bytes || b_off > UINT64_MAX - b_bytes) return true;
    const uint64_t a_end = a_off + a_bytes, b_end = b_off + b_bytes;
    return a_off < b_end && b_off < a_end;
}

}  // namespace

const char* dense_projection_role_name(DenseProjectionRole role) {
    const int idx = (int) role;
    if (idx < 0 || (size_t) idx >= kDenseProjectionRoles) return "unknown";
    return kRoleNames[(size_t) idx];
}

bool dense_projection_expected_geometry(DenseProjectionRole role, const DenseProjectionGeometry& geom, int64_t& k,
                                        int64_t& n, std::string& err) {
    if (geom.n_embd <= 0 || (geom.n_embd % kExl3RotBlock) != 0) {
        err = "exl3 dense wiring: layer geometry n_embd must be a positive multiple of 128";
        return false;
    }
    switch (role) {
        case DenseProjectionRole::AttnQ:
            if (geom.q_dim <= 0 || (geom.q_dim % kExl3RotBlock) != 0) {
                err = "exl3 dense wiring: layer geometry q_dim must be a positive multiple of 128";
                return false;
            }
            k = geom.n_embd;
            n = geom.q_dim;
            return true;
        case DenseProjectionRole::AttnK:
        case DenseProjectionRole::AttnV:
            if (geom.kv_dim <= 0 || (geom.kv_dim % kExl3RotBlock) != 0) {
                err = "exl3 dense wiring: layer geometry kv_dim must be a positive multiple of 128";
                return false;
            }
            k = geom.n_embd;
            n = geom.kv_dim;
            return true;
        case DenseProjectionRole::AttnO:
            if (geom.q_dim <= 0 || (geom.q_dim % kExl3RotBlock) != 0) {
                err = "exl3 dense wiring: layer geometry q_dim must be a positive multiple of 128";
                return false;
            }
            k = geom.q_dim;
            n = geom.n_embd;
            return true;
        case DenseProjectionRole::MlpGate:
        case DenseProjectionRole::MlpUp:
            if (geom.n_ff <= 0 || (geom.n_ff % kExl3RotBlock) != 0) {
                err = "exl3 dense wiring: layer geometry n_ff must be a positive multiple of 128";
                return false;
            }
            k = geom.n_embd;
            n = geom.n_ff;
            return true;
        case DenseProjectionRole::MlpDown:
            if (geom.n_ff <= 0 || (geom.n_ff % kExl3RotBlock) != 0) {
                err = "exl3 dense wiring: layer geometry n_ff must be a positive multiple of 128";
                return false;
            }
            k = geom.n_ff;
            n = geom.n_embd;
            return true;
    }
    err = "exl3 dense wiring: unknown dense projection role";
    return false;
}

bool resolve_dense_projection_binding(const Exl3Pack& pack, const std::string& name, DenseProjectionRole role,
                                      const DenseProjectionGeometry& geom, DenseDequantLayout& out,
                                      std::string& err) {
    out = DenseDequantLayout{};
    err.clear();
    if (name.empty()) {
        err = "exl3 dense wiring: empty projection name";
        return false;
    }
#if !defined(STRATA_NEGCTL_EXL3_DENSE_WIRING_ALLOW_MIXED)
    if (name_is_raw_dense(pack, name)) {
        err = "exl3 dense wiring: projection '" + name +
              "' is a raw kind=\"dense\" tensor, not an exl3_matrix (mixed/unsupported layout refused)";
        return false;
    }
#endif
    [[maybe_unused]] const Exl3MatrixDesc* desc = find_unique_matrix_desc(pack, name);
    if (desc == nullptr) {
        err = "exl3 dense wiring: projection '" + name + "' is missing or ambiguous in canonical pack matrices";
        return false;
    }
#if !defined(STRATA_NEGCTL_EXL3_DENSE_WIRING_SKIP_BIAS)
    if (desc->bias_bytes != 0 || desc->bias_offset != 0) {
        err = "exl3 dense wiring: projection '" + name +
              "' carries a bias blob; biased dense EXL3 projections are unsupported fail-closed";
        return false;
    }
#endif
    DenseDequantLayout lay;
    if (!resolve_dense_exl3_matrix_from_pack(pack, name, lay, err)) return false;
    int64_t want_k = 0, want_n = 0;
    std::string gerr;
    if (!dense_projection_expected_geometry(role, geom, want_k, want_n, gerr)) {
        err = "exl3 dense wiring: " + gerr;
        return false;
    }
#if !defined(STRATA_NEGCTL_EXL3_DENSE_WIRING_ALLOW_BAD_GEOM)
    if (lay.matrix.shape.k != want_k || lay.matrix.shape.n != want_n) {
        err = "exl3 dense wiring: projection '" + name + "' (" + dense_projection_role_name(role) + ") geometry " +
              std::to_string(lay.matrix.shape.k) + "x" + std::to_string(lay.matrix.shape.n) + " != expected " +
              std::to_string(want_k) + "x" + std::to_string(want_n);
        return false;
    }
#endif
    out = lay;
    return true;
}

bool resolve_dense_layer_binding(const Exl3Pack& pack, int64_t layer, const DenseProjectionGeometry& geom,
                                 DenseLayerBinding& out, bool* is_exl3, std::string& err) {
    out = DenseLayerBinding{};
    out.layer = layer;
    out.geometry = geom;
    err.clear();
    if (is_exl3) *is_exl3 = false;
    if (layer < 0) {
        err = "exl3 dense wiring: negative layer id";
        return false;
    }
#if !defined(STRATA_NEGCTL_EXL3_DENSE_WIRING_ALLOW_MIXED)
    if (pack.schema != strata::exl3load::Exl3PackSchema::CanonicalSingleFileV1) {
        err = "exl3 dense wiring: legacy directory packs are refused (canonical single-file pack required)";
        return false;
    }
#endif

    // Discover recognised dense projection roles in this layer across both EXL3 matrices and raw dense tensors.
    std::array<std::string, kDenseProjectionRoles> mat_name;
    std::array<std::string, kDenseProjectionRoles> dense_name;
    std::array<int, kDenseProjectionRoles> mat_count{};
    for (const auto& m : pack.matrices) {
        DenseProjectionRole r;
        if (!classify_layer_name(m.name, layer, r)) continue;
        const size_t i = (size_t) r;
        mat_count[i]++;
        if (mat_name[i].empty()) mat_name[i] = m.name;
        else if (mat_name[i] != m.name) {
#if !defined(STRATA_NEGCTL_EXL3_DENSE_WIRING_ALLOW_AMBIGUOUS)
            err = "exl3 dense wiring: layer " + std::to_string(layer) + " role " + dense_projection_role_name(r) +
                  " has multiple EXL3 matrix aliases ('" + mat_name[i] + "', '" + m.name + "') refused ambiguous";
            return false;
#endif
        }
#if !defined(STRATA_NEGCTL_EXL3_DENSE_WIRING_ALLOW_AMBIGUOUS)
        if (mat_count[i] > 1) {
            err = "exl3 dense wiring: layer " + std::to_string(layer) + " role " + dense_projection_role_name(r) +
                  " has duplicate EXL3 matrix descriptors (" + std::to_string(mat_count[i]) + ")";
            return false;
        }
#endif
    }
    for (const auto& d : pack.dense) {
        DenseProjectionRole r;
        if (!classify_layer_name(d.name, layer, r)) continue;
        const size_t i = (size_t) r;
        if (dense_name[i].empty()) dense_name[i] = d.name;
    }

    bool any_mat = false;
    [[maybe_unused]] bool any_dense = false;
    for (size_t i = 0; i < kDenseProjectionRoles; ++i) {
        if (!mat_name[i].empty()) any_mat = true;
        if (!dense_name[i].empty()) any_dense = true;
    }
    if (!any_mat) {
        // Non-EXL3 layer (raw dense or no recognised dense projection roles): default-off, existing path untouched.
        out = DenseLayerBinding{};
        out.layer = layer;
        out.geometry = geom;
        if (is_exl3) *is_exl3 = false;
        return true;
    }

#if !defined(STRATA_NEGCTL_EXL3_DENSE_WIRING_ALLOW_MIXED)
    if (any_dense) {
        for (size_t i = 0; i < kDenseProjectionRoles; ++i) {
            if (!dense_name[i].empty()) {
                err = "exl3 dense wiring: layer " + std::to_string(layer) + " mixes EXL3 dense matrices with raw "
                      "kind=\"dense\" projection '" + dense_name[i] + "' (" +
                      dense_projection_role_name((DenseProjectionRole) i) + ") refused mixed layout";
                return false;
            }
        }
    }
#endif

    bool need_attn = false, need_mlp = false;
    for (size_t i = 0; i < kDenseProjectionRoles; ++i) {
        const DenseProjectionRole r = (DenseProjectionRole) i;
        const bool has = !mat_name[i].empty() || !dense_name[i].empty();
        if (has && role_family_attention(r)) need_attn = true;
        if (has && !role_family_attention(r)) need_mlp = true;
    }

    // Required families: every role in a present family must resolve as a unique EXL3 matrix of exact geometry.
    for (size_t i = 0; i < kDenseProjectionRoles; ++i) {
        const DenseProjectionRole r = (DenseProjectionRole) i;
        const bool required = role_family_attention(r) ? need_attn : need_mlp;
        if (!required) continue;
        if (mat_name[i].empty()) {
            err = "exl3 dense wiring: layer " + std::to_string(layer) + " missing EXL3 dense matrix for role " +
                  dense_projection_role_name(r) + " (partial dense EXL3 family refused)";
            return false;
        }
        DenseDequantLayout lay;
        std::string perr;
        if (!resolve_dense_projection_binding(pack, mat_name[i], r, geom, lay, perr)) {
            err = "exl3 dense wiring: layer " + std::to_string(layer) + ": " + perr;
            return false;
        }
        out.layouts[i] = lay;
        out.present[i] = true;
    }

#if !defined(STRATA_NEGCTL_EXL3_DENSE_WIRING_ALLOW_AMBIGUOUS)
    // Ambiguous: two roles in the same layer must never share/overlap packed matrix bytes.
    for (size_t i = 0; i < kDenseProjectionRoles; ++i) {
        if (!out.present[i]) continue;
        for (size_t j = i + 1; j < kDenseProjectionRoles; ++j) {
            if (!out.present[j]) continue;
            if (spans_overlap(out.layouts[i].blob_offset, out.layouts[i].blob_bytes, out.layouts[j].blob_offset,
                              out.layouts[j].blob_bytes)) {
                err = "exl3 dense wiring: layer " + std::to_string(layer) + " roles " +
                      dense_projection_role_name((DenseProjectionRole) i) + " and " +
                      dense_projection_role_name((DenseProjectionRole) j) +
                      " have overlapping matrix blob ranges (ambiguous layout refused)";
                return false;
            }
        }
    }
#endif
    if (is_exl3) *is_exl3 = true;
    return true;
}

bool validate_dense_prefill_host(const Exl3DensePrefillHost& host, std::string& err) {
    err.clear();
#if defined(STRATA_NEGCTL_EXL3_DENSE_WIRING_SKIP_HOST_HOOKS)
    (void) host;
    return true;
#else
    if (host.layer_is_exl3_dense == nullptr || host.resolve_dense == nullptr || host.dequant_dense_f16 == nullptr) {
        err = "exl3 dense wiring: host missing required layer_is_exl3_dense/resolve_dense/dequant_dense_f16 hook";
        return false;
    }
    if (host.n_layers > 0 && host.layers == nullptr) {
        err = "exl3 dense wiring: host declares layers with a null layers pointer";
        return false;
    }
    return true;
#endif
}

bool resolve_dense_prefill_layer(const Exl3DensePrefillHost& host, int64_t layer, const DenseLayerBinding** out,
                                 bool* is_exl3, std::string& err) {
    if (out) *out = nullptr;
    if (is_exl3) *is_exl3 = false;
    err.clear();
    if (!host.layer_is_exl3_dense) {
        err = "exl3 dense wiring: host missing layer_is_exl3_dense hook";
        return false;
    }
    if (!host.layer_is_exl3_dense(host.ctx, layer)) return true;
    for (size_t i = 0; i < host.n_layers; ++i) {
        if (host.layers[i].layer == layer) {
            if (out) *out = &host.layers[i];
            if (is_exl3) *is_exl3 = true;
            return true;
        }
    }
    err = "exl3 dense wiring: host reports layer " + std::to_string(layer) + " as EXL3 but has no binding";
    return false;
}

namespace {

struct DispatchBridge {
    const Exl3DensePrefillHost* host = nullptr;
    const DenseDequantLayout* layout = nullptr;
    const uint8_t* scheduled_blob = nullptr;
    uint64_t scheduled_blob_bytes = 0;
    bool scheduled_active = false;
};

bool bridge_resolve(void* raw, const char* name, const uint8_t** blob, uint64_t* bytes) {
    auto* b = static_cast<DispatchBridge*>(raw);
    if (!b || !b->host || !name || !blob || !bytes) return false;
    if (b->scheduled_active) {
        if (!b->layout || b->layout->name != name) return false;
        if (b->scheduled_blob == nullptr || b->scheduled_blob_bytes < b->layout->blob_bytes) return false;
        *blob = b->scheduled_blob;
        *bytes = b->scheduled_blob_bytes;
        return true;
    }
    return b->host->resolve_dense(b->host->ctx, name, blob, bytes);
}

bool bridge_dequant(void* raw, const uint8_t* blob, const DenseDequantLayout& lay, uint16_t* w16, void* stream) {
    auto* b = static_cast<DispatchBridge*>(raw);
    if (!b || !b->host || !b->host->dequant_dense_f16) return false;
    return b->host->dequant_dense_f16(b->host->ctx, blob, lay, w16, stream);
}

}  // namespace

bool dispatch_dense_projection(const DenseProjectionRun& run, const Exl3DensePrefillHost& host,
                               const Exl3EngineOps& ops, DenseRunStats* stats, std::string& err) {
    if (stats) *stats = DenseRunStats{};
    err.clear();
    if (!validate_dense_prefill_host(host, err)) return false;
    const DenseLayerBinding* binding = nullptr;
    bool is_exl3 = false;
    if (!resolve_dense_prefill_layer(host, run.layer, &binding, &is_exl3, err)) return false;
    if (!is_exl3 || binding == nullptr) {
        err = "exl3 dense wiring: layer " + std::to_string(run.layer) + " is not an EXL3 dense-projection layer";
        return false;
    }
    if (run.binding != nullptr && run.binding != binding) {
        err = "exl3 dense wiring: run binding does not match the host-attached layer binding";
        return false;
    }
    const int ridx = (int) run.role;
    if (ridx < 0 || (size_t) ridx >= kDenseProjectionRoles || !binding->present[(size_t) ridx]) {
        err = "exl3 dense wiring: layer " + std::to_string(run.layer) + " has no binding for role " +
              dense_projection_role_name(run.role);
        return false;
    }
    [[maybe_unused]] const DenseDequantLayout& lay = binding->layouts[(size_t) ridx];
    int64_t want_k = 0, want_n = 0;
    std::string gerr;
    if (!dense_projection_expected_geometry(run.role, binding->geometry, want_k, want_n, gerr)) {
        err = "exl3 dense wiring: " + gerr;
        return false;
    }
#if !defined(STRATA_NEGCTL_EXL3_DENSE_WIRING_ALLOW_BAD_GEOM)
    if (lay.matrix.shape.k != want_k || lay.matrix.shape.n != want_n) {
        err = "exl3 dense wiring: layer " + std::to_string(run.layer) + " role " +
              dense_projection_role_name(run.role) + " layout geometry does not match binding geometry";
        return false;
    }
#endif
    if (!ops.gemm_f16) {
        err = "exl3 dense wiring: engine FP16 GEMM callback is missing";
        return false;
    }
    if (lay.name.empty()) {
        err = "exl3 dense wiring: binding layout has an empty matrix name";
        return false;
    }
    const DenseDequantPlan plan = plan_dense_exl3_dequant(lay, run.w_capacity_bytes);
    if (!plan.eligible) {
        err = "exl3 dense wiring: " + plan.reason;
        return false;
    }
    if (run.rows < 0) {
        err = "exl3 dense wiring: negative rows";
        return false;
    }
    if (run.rows == 0) return true;   // validated config, no resolve/dequant/GEMM
    if (run.x == nullptr || run.y == nullptr || run.w16 == nullptr) {
        err = "exl3 dense wiring: null activation/scratch/output buffer";
        return false;
    }
    if (run.scheduled_blob != nullptr) {
#if !defined(STRATA_NEGCTL_EXL3_DENSE_WIRING_ALLOW_MIXED)
        if (run.scheduled_blob_bytes < lay.blob_bytes) {
            err = "exl3 dense wiring: scheduled blob for '" + lay.name + "' is shorter than the matrix descriptor";
            return false;
        }
#endif
    }

    DispatchBridge bridge;
    bridge.host = &host;
    bridge.layout = &lay;
    bridge.scheduled_blob = run.scheduled_blob;
    bridge.scheduled_blob_bytes = run.scheduled_blob_bytes;
    bridge.scheduled_active = run.scheduled_blob != nullptr;

    Exl3DenseEngineAdapter adapter;
    adapter.dense_ctx = &bridge;
    adapter.dense_hooks.ctx = &bridge;
    adapter.dense_hooks.resolve_dense = &bridge_resolve;
    adapter.dense_hooks.dequant_dense_f16 = &bridge_dequant;
    adapter.gemm_ops = ops;
    const Exl3DenseHooks hooks = make_exl3_dense_engine_hooks(&adapter);

    DensePromptRun dr;
    dr.name = lay.name.c_str();
    dr.layout = &lay;
    dr.k = want_k;
    dr.n = want_n;
    dr.x = run.x;
    dr.rows = run.rows;
    dr.w16 = run.w16;
    dr.w_capacity_bytes = run.w_capacity_bytes;
    dr.y = run.y;
    dr.stream = run.stream;

    DenseRunStats total;
    std::string rerr;
#if defined(STRATA_NEGCTL_EXL3_DENSE_WIRING_DEQUANT_PER_ROW)
    // Planted negative control: dispatch each activation row separately (dequantizes once per row).
    for (int64_t r = 0; r < run.rows; ++r) {
        DensePromptRun rr = dr;
        rr.rows = 1;
        rr.x = run.x + (size_t) r * (size_t) want_k;
        rr.y = run.y + (size_t) r * (size_t) want_n;
        DenseRunStats st;
        if (!run_dense_exl3_matrix(rr, hooks, st, &rerr)) {
            err = "exl3 dense wiring: " + rerr;
            return false;
        }
        total.dequant_calls += st.dequant_calls;
        total.gemm_calls += st.gemm_calls;
        total.rows += st.rows;
        total.blob_bytes = st.blob_bytes;
    }
#else
    DenseRunStats st;
    if (!run_dense_exl3_matrix(dr, hooks, st, &rerr)) {
        err = "exl3 dense wiring: " + rerr;
        return false;
    }
    total = st;
#endif
    if (stats) *stats = total;
    return true;
}

}  // namespace strata::prefill::exl3
