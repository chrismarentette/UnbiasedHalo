// src/prefill/exl3_dense_loader_host.cpp - see include/strata/prefill/exl3_dense_loader_host.hpp.
#include "strata/prefill/exl3_dense_loader_host.hpp"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>

namespace strata::prefill::exl3 {
namespace {

using strata::exl3load::Exl3MatrixDesc;
using strata::exl3load::Exl3Pack;

bool is_role_suffix(const std::string& suffix) {
    static const char* const bases[] = {
        "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
        "feed_forward.w1", "feed_forward.w3", "feed_forward.w2",
        "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
        "mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj", "mlp.shared_expert.down_proj",
    };
    for (const char* b : bases) {
        const std::string base(b);
        if (suffix == base || suffix == base + ".weight") return true;
    }
    return false;
}

bool name_matches_layer_suffix(const std::string& name, int64_t layer, bool& matched) {
    matched = false;
    if (layer < 0) return false;
    const std::string l = std::to_string(layer);
    const std::string prefixes[2] = {"model.layers." + l + ".", "layers." + l + "."};
    for (const auto& p : prefixes) {
        if (name.size() > p.size() && name.compare(0, p.size(), p) == 0) {
            if (is_role_suffix(name.substr(p.size()))) {
                matched = true;
                return true;
            }
        }
    }
    return true;
}

bool read_pack_range(const std::string& path, uint64_t off, uint64_t bytes, std::vector<uint8_t>& out,
                     std::string& err) {
    out.clear();
    if (bytes > (uint64_t) std::numeric_limits<size_t>::max()) {
        err = "exl3 dense loader: blob range too large";
        return false;
    }
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        err = "exl3 dense loader: cannot open pack file " + path;
        return false;
    }
    f.seekg(0, std::ios::end);
    const std::streamoff end = f.tellg();
    if (end < 0 || off > (uint64_t) end || bytes > (uint64_t) end - off) {
        err = "exl3 dense loader: blob range past end of pack file";
        return false;
    }
    out.resize((size_t) bytes);
    if (bytes == 0) return true;
    f.seekg((std::streamoff) off, std::ios::beg);
    f.read(reinterpret_cast<char*>(out.data()), (std::streamsize) bytes);
    if (!f || (uint64_t) f.gcount() != bytes) {
        out.clear();
        err = "exl3 dense loader: short pack read";
        return false;
    }
    return true;
}

const DenseLayerBinding* find_layer_binding(const Exl3DenseLoaderHost* host, int64_t layer) {
    if (!host) return nullptr;
    for (const auto& b : host->layers) {
        if (b.layer == layer) return &b;
    }
    return nullptr;
}

bool spans_overlap(uint64_t a_off, uint64_t a_bytes, uint64_t b_off, uint64_t b_bytes) {
    if (a_bytes == 0 || b_bytes == 0) return false;
    if (a_off > UINT64_MAX - a_bytes || b_off > UINT64_MAX - b_bytes) return true;
    const uint64_t a_end = a_off + a_bytes, b_end = b_off + b_bytes;
    return a_off < b_end && b_off < a_end;
}

const DenseDequantLayout* find_layout_by_name(const Exl3DenseLoaderHost* host, const char* name,
                                              const DenseLayerBinding** out_binding, size_t* out_ridx) {
    if (!host || !name || !name[0]) return nullptr;
    const DenseDequantLayout* found = nullptr;
    size_t count = 0;
    for (const auto& b : host->layers) {
        for (size_t i = 0; i < kDenseProjectionRoles; ++i) {
            if (b.present[i] && b.layouts[i].name == name) {
                if (!found) {
                    found = &b.layouts[i];
                    if (out_binding) *out_binding = &b;
                    if (out_ridx) *out_ridx = i;
                }
                ++count;
            }
        }
    }
    return count == 1 ? found : nullptr;
}

bool loader_layer_is_exl3(void* raw, int64_t layer) {
    auto* host = static_cast<Exl3DenseLoaderHost*>(raw);
    return find_layer_binding(host, layer) != nullptr;
}

bool loader_scheduled_hook(void* raw, int64_t layer, DenseProjectionRole role, const uint8_t** blob,
                           uint64_t* bytes) {
    auto* host = static_cast<Exl3DenseLoaderHost*>(raw);
    std::string err;
    return exl3_dense_loader_scheduled_blob(host, layer, role, blob, bytes, err);
}

bool loader_resolve_hook(void* raw, const char* name, const uint8_t** blob, uint64_t* bytes) {
    auto* host = static_cast<Exl3DenseLoaderHost*>(raw);
    std::string err;
    return exl3_dense_loader_resolve_blob(host, name, blob, bytes, err);
}

bool loader_dequant_hook(void* raw, const uint8_t* blob, const DenseDequantLayout& lay, uint16_t* w16,
                         void* stream) {
    auto* host = static_cast<Exl3DenseLoaderHost*>(raw);
    if (!host || !blob || !w16 || host->fail_dequant) return false;
    bool ok = false;
    if (host->dequant_hook != nullptr) {
        ok = host->dequant_hook(host->dequant_ctx, blob, lay, w16, stream);
    } else {
        std::string err;
        ok = dequant_dense_exl3_matrix_cpu(blob, lay.blob_bytes, lay, w16, err);
    }
    if (ok) ++host->dequant_calls;
    return ok;
}

}  // namespace

bool exl3_dense_fullpath_check_geometry(DenseProjectionRole role, const DenseProjectionGeometry& geom,
                                        const DenseDequantLayout& lay, std::string& err) {
    err.clear();
#if defined(STRATA_NEGCTL_EXL3_DENSE_FULLPATH_ALLOW_BAD_GEOM)
    (void) role; (void) geom; (void) lay;
    return true;
#else
    int64_t k = 0, n = 0;
    if (!dense_projection_expected_geometry(role, geom, k, n, err)) return false;
    if (lay.matrix.shape.k != k || lay.matrix.shape.n != n) {
        err = "exl3 dense loader: projection geometry mismatch for role " +
              std::string(dense_projection_role_name(role));
        return false;
    }
    return true;
#endif
}

bool exl3_dense_fullpath_check_mixed(const Exl3Pack& pack, int64_t layer, std::string& err) {
    err.clear();
#if defined(STRATA_NEGCTL_EXL3_DENSE_FULLPATH_ALLOW_MIXED)
    (void) pack; (void) layer;
    return true;
#else
    bool mat_role = false, dense_role = false;
    std::string dense_name;
    for (const auto& m : pack.matrices) {
        bool matched = false;
        name_matches_layer_suffix(m.name, layer, matched);
        if (matched) mat_role = true;
    }
    for (const auto& d : pack.dense) {
        bool matched = false;
        name_matches_layer_suffix(d.name, layer, matched);
        if (matched) {
            dense_role = true;
            dense_name = d.name;
        }
    }
    if (mat_role && dense_role) {
        err = "exl3 dense loader: layer " + std::to_string(layer) +
              " mixes EXL3 matrices with raw dense projection '" + dense_name + "'";
        return false;
    }
    return true;
#endif
}

bool exl3_dense_fullpath_check_blob_range(const Exl3Pack& pack, const DenseDequantLayout& lay, std::string& err) {
    err.clear();
#if defined(STRATA_NEGCTL_EXL3_DENSE_FULLPATH_SKIP_RANGE)
    (void) pack; (void) lay;
    return true;
#else
    if (lay.blob_offset > UINT64_MAX - lay.blob_bytes) {
        err = "exl3 dense loader: blob range overflows uint64";
        return false;
    }
    if (pack.pack_path.empty()) {
        err = "exl3 dense loader: canonical pack has no pack_path";
        return false;
    }
    std::error_code ec;
    const uint64_t file_bytes = (uint64_t) std::filesystem::file_size(pack.pack_path, ec);
    if (ec) {
        err = "exl3 dense loader: cannot stat pack file " + pack.pack_path;
        return false;
    }
    if (lay.blob_offset > file_bytes || lay.blob_bytes > file_bytes - lay.blob_offset) {
        err = "exl3 dense loader: blob range outside pack file for '" + lay.name + "'";
        return false;
    }
    return true;
#endif
}

bool exl3_dense_fullpath_check_half_step(const Exl3Pack& pack, int64_t layer, std::string& err) {
    err.clear();
#if defined(STRATA_NEGCTL_EXL3_DENSE_FULLPATH_ALLOW_HALFSTEP)
    (void) pack; (void) layer;
    return true;
#else
    for (const auto& m : pack.matrices) {
        bool matched = false;
        name_matches_layer_suffix(m.name, layer, matched);
        if (matched && strata::exl3load::exl3_half_step_k2(m.k2)) {
            err = "exl3 dense loader: layer " + std::to_string(layer) + " matrix '" + m.name +
                  "' uses half-step k2=" + std::to_string(m.k2) + " (refused fail-closed)";
            return false;
        }
    }
    return true;
#endif
}

bool build_exl3_dense_loader_host(const Exl3Pack& pack,
                                  const std::vector<std::pair<int64_t, DenseProjectionGeometry>>& layer_geometry,
                                  Exl3DenseLoaderHost& out, std::string& err) {
    out = Exl3DenseLoaderHost{};
    err.clear();
    if (pack.schema != strata::exl3load::Exl3PackSchema::CanonicalSingleFileV1) {
        err = "exl3 dense loader: canonical single-file pack schema required";
        return false;
    }
    if (pack.pack_path.empty()) {
        err = "exl3 dense loader: canonical pack has no pack_path";
        return false;
    }
    {
        std::error_code ec;
        if (!std::filesystem::is_regular_file(pack.pack_path, ec) || ec) {
            err = "exl3 dense loader: pack file not found " + pack.pack_path;
            return false;
        }
    }
    if (layer_geometry.empty()) {
        err = "exl3 dense loader: no layer geometry supplied";
        return false;
    }
    std::vector<int64_t> seen;
    std::vector<DenseLayerBinding> layers;
    for (const auto& entry : layer_geometry) {
        const int64_t layer = entry.first;
        const DenseProjectionGeometry& geom = entry.second;
        if (layer < 0) {
            err = "exl3 dense loader: negative layer id";
            return false;
        }
        if (std::find(seen.begin(), seen.end(), layer) != seen.end()) {
            err = "exl3 dense loader: duplicate geometry for layer " + std::to_string(layer);
            return false;
        }
        seen.push_back(layer);
        std::string cerr;
        if (!exl3_dense_fullpath_check_mixed(pack, layer, cerr)) {
            err = cerr;
            return false;
        }
        if (!exl3_dense_fullpath_check_half_step(pack, layer, cerr)) {
            err = cerr;
            return false;
        }
        DenseLayerBinding binding;
        bool is_exl3 = false;
        if (!resolve_dense_layer_binding(pack, layer, geom, binding, &is_exl3, cerr)) {
            err = "exl3 dense loader: layer " + std::to_string(layer) + ": " + cerr;
            return false;
        }
        if (!is_exl3) continue;
        for (size_t i = 0; i < kDenseProjectionRoles; ++i) {
            if (!binding.present[i]) continue;
            const DenseProjectionRole role = (DenseProjectionRole) i;
            if (!exl3_dense_fullpath_check_geometry(role, geom, binding.layouts[i], cerr)) {
                err = cerr;
                return false;
            }
            if (!exl3_dense_fullpath_check_blob_range(pack, binding.layouts[i], cerr)) {
                err = cerr;
                return false;
            }
        }
        layers.push_back(binding);
    }
    if (layers.empty()) {
        err = "exl3 dense loader: no EXL3 dense-projection layers in pack for supplied geometry";
        return false;
    }
#if !defined(STRATA_NEGCTL_EXL3_DENSE_WIRING_ALLOW_AMBIGUOUS)
    // Cross-layer overlap: every EXL3 dense matrix blob span across ALL built layers must be disjoint.
    for (size_t li = 0; li < layers.size(); ++li) {
        for (size_t ri = 0; ri < kDenseProjectionRoles; ++ri) {
            if (!layers[li].present[ri]) continue;
            const DenseDequantLayout& a = layers[li].layouts[ri];
            for (size_t lj = 0; lj < layers.size(); ++lj) {
                for (size_t rj = 0; rj < kDenseProjectionRoles; ++rj) {
                    if (!layers[lj].present[rj]) continue;
                    if (li == lj && rj <= ri) continue;   // same-layer pairs already checked by wiring
                    if (li == lj) continue;
                    const DenseDequantLayout& b = layers[lj].layouts[rj];
                    if (spans_overlap(a.blob_offset, a.blob_bytes, b.blob_offset, b.blob_bytes)) {
                        err = "exl3 dense loader: cross-layer matrix blob overlap between layer " +
                              std::to_string(layers[li].layer) + " " + dense_projection_role_name(
                                  (DenseProjectionRole) ri) + " ('" + a.name + "') and layer " +
                              std::to_string(layers[lj].layer) + " " + dense_projection_role_name(
                                  (DenseProjectionRole) rj) + " ('" + b.name + "') refused ambiguous";
                        return false;
                    }
                }
            }
        }
    }
#endif
    std::sort(layers.begin(), layers.end(),
              [](const DenseLayerBinding& a, const DenseLayerBinding& b) { return a.layer < b.layer; });
    out.pack = pack;
    out.layers = std::move(layers);
    return true;
}

Exl3DensePrefillHost make_exl3_dense_loader_host_hooks(Exl3DenseLoaderHost* host) {
    Exl3DensePrefillHost h;
    h.ctx = host;
    h.layers = host ? host->layers.data() : nullptr;
    h.n_layers = host ? host->layers.size() : 0;
    h.layer_is_exl3_dense = &loader_layer_is_exl3;
    h.resolve_dense = &loader_resolve_hook;
    h.dequant_dense_f16 = &loader_dequant_hook;
    h.scheduled_dense_blob = &loader_scheduled_hook;
    return h;
}

bool exl3_dense_loader_stage_blob(Exl3DenseLoaderHost* host, int64_t layer, DenseProjectionRole role,
                                  const uint8_t* blob, uint64_t bytes, std::string& err) {
    err.clear();
    if (!host || !blob) {
        err = "exl3 dense loader stage: null host/blob";
        return false;
    }
    const DenseLayerBinding* b = find_layer_binding(host, layer);
    const int ridx = (int) role;
    if (!b || ridx < 0 || (size_t) ridx >= kDenseProjectionRoles || !b->present[(size_t) ridx]) {
        err = "exl3 dense loader stage: no EXL3 dense layout for layer " + std::to_string(layer) + " role " +
              dense_projection_role_name(role);
        return false;
    }
    const DenseDequantLayout& lay = b->layouts[(size_t) ridx];
#if defined(STRATA_NEGCTL_EXL3_DENSE_FULLPATH_SKIP_SHORT_BLOB)
    if (bytes > lay.blob_bytes) {
        err = "exl3 dense loader stage: staged blob longer than layout";
        return false;
    }
#else
    if (bytes != lay.blob_bytes) {
        err = "exl3 dense loader stage: staged blob bytes " + std::to_string(bytes) + " != layout " +
              std::to_string(lay.blob_bytes);
        return false;
    }
#endif
    StagedDenseBlob staged;
    staged.layer = layer;
    staged.role = role;
    staged.name = lay.name;
    staged.bytes.assign(blob, blob + (size_t) bytes);
    for (auto& s : host->staged) {
        if (s.layer == layer && s.role == role) {
            s = std::move(staged);
            return true;
        }
    }
    host->staged.push_back(std::move(staged));
    return true;
}

bool exl3_dense_loader_stage_device_blob(Exl3DenseLoaderHost* host, int64_t layer, DenseProjectionRole role,
                                         const uint8_t* device_blob, uint64_t bytes, std::string& err) {
    err.clear();
    if (!host || !device_blob) {
        err = "exl3 dense loader stage_device: null host/device blob";
        return false;
    }
    const DenseLayerBinding* b = find_layer_binding(host, layer);
    const int ridx = (int) role;
    if (!b || ridx < 0 || (size_t) ridx >= kDenseProjectionRoles || !b->present[(size_t) ridx]) {
        err = "exl3 dense loader stage_device: no EXL3 dense layout for layer " + std::to_string(layer) + " role " +
              dense_projection_role_name(role);
        return false;
    }
    const DenseDequantLayout& lay = b->layouts[(size_t) ridx];
#if defined(STRATA_NEGCTL_EXL3_DENSE_FULLPATH_SKIP_SHORT_BLOB)
    if (bytes > lay.blob_bytes) {
        err = "exl3 dense loader stage_device: staged blob longer than layout";
        return false;
    }
#else
    if (bytes != lay.blob_bytes) {
        err = "exl3 dense loader stage_device: staged device bytes " + std::to_string(bytes) + " != layout " +
              std::to_string(lay.blob_bytes);
        return false;
    }
#endif
    for (auto& s : host->staged_device) {
        if (s.layer == layer && s.role == role) {
            s.name = lay.name; s.ptr = device_blob; s.bytes = bytes;
            return true;
        }
    }
    host->staged_device.push_back(StagedDeviceDenseBlob{layer, role, lay.name, device_blob, bytes});
    return true;
}

bool exl3_dense_loader_scheduled_blob(const Exl3DenseLoaderHost* host, int64_t layer, DenseProjectionRole role,
                                      const uint8_t** blob, uint64_t* bytes, std::string& err) {
    err.clear();
    if (blob) *blob = nullptr;
    if (bytes) *bytes = 0;
    if (!host || !blob || !bytes) {
        err = "exl3 dense loader scheduled: null host/out";
        return false;
    }
    const_cast<Exl3DenseLoaderHost*>(host)->scheduled_lookup_calls++;
    for (const auto& d : host->staged_device) {
        if (d.layer == layer && d.role == role) {
            *blob = d.ptr;
            *bytes = d.bytes;
            return true;
        }
    }
    for (const auto& s : host->staged) {
        if (s.layer == layer && s.role == role) {
            *blob = s.bytes.data();
            *bytes = s.bytes.size();
            return true;
        }
    }
    return true;
}

bool exl3_dense_loader_resolve_blob(Exl3DenseLoaderHost* host, const char* name, const uint8_t** blob,
                                    uint64_t* bytes, std::string& err) {
    err.clear();
    if (blob) *blob = nullptr;
    if (bytes) *bytes = 0;
    if (!host || !name || !name[0] || !blob || !bytes) {
        err = "exl3 dense loader resolve: null host/name/out";
        return false;
    }
    ++host->resolve_calls;
    if (host->fail_resolve) {
        err = "exl3 dense loader resolve: forced failure";
        return false;
    }
    const DenseLayerBinding* b = nullptr;
    size_t ridx = 0;
    const DenseDequantLayout* lay = find_layout_by_name(host, name, &b, &ridx);
    if (!lay || !b) {
        err = "exl3 dense loader resolve: matrix '" + std::string(name) + "' missing/ambiguous";
        return false;
    }
    // Scheduled blob preferred (device engine-staged pointer, then host staged copy).
    for (const auto& d : host->staged_device) {
        if (d.layer == b->layer && d.role == (DenseProjectionRole) ridx) {
            *blob = d.ptr;
            *bytes = d.bytes;
            return true;
        }
    }
    for (const auto& s : host->staged) {
        if (s.layer == b->layer && s.role == (DenseProjectionRole) ridx) {
            *blob = s.bytes.data();
            *bytes = s.bytes.size();
            return true;
        }
    }
    for (auto& c : host->cache) {
        if (c.name == name) {
            *blob = c.bytes.data();
            *bytes = c.bytes.size();
            return true;
        }
    }
    std::string cerr;
    if (!exl3_dense_fullpath_check_blob_range(host->pack, *lay, cerr)) {
        err = cerr;
        return false;
    }
    CachedDenseBlob cb;
    cb.name = name;
    if (!read_pack_range(host->pack.pack_path, lay->blob_offset, lay->blob_bytes, cb.bytes, cerr)) {
        err = cerr;
        return false;
    }
    host->cache.push_back(std::move(cb));
    const auto& stored = host->cache.back();
    *blob = stored.bytes.data();
    *bytes = stored.bytes.size();
    return true;
}

}  // namespace strata::prefill::exl3
