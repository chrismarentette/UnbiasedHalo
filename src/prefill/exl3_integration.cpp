// src/prefill/exl3_integration.cpp - host side of the EXL3 W3 integration seam (see header).
#include "strata/prefill/exl3_integration.hpp"

#include "strata/exl3_pack.hpp"
#include "strata/kernels/f16_bits.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>

namespace strata::prefill::exl3 {
namespace {

using strata::exl3load::Exl3ExpertLayoutDesc;
using strata::exl3load::Exl3ExpertRecord;
using strata::exl3load::Exl3Pack;

uint64_t align64_u64(uint64_t v) { return (v + 63u) & ~uint64_t(63u); }

const Exl3ExpertLayoutDesc* find_layout(const Exl3Pack& pack, int64_t layer) {
    for (const auto& l : pack.expert_layouts) {
        if ((int64_t) l.layer == layer) return &l;
    }
    return nullptr;
}

bool matrix_layout_from_matrix_desc(const Exl3Pack& pack, int64_t base, int64_t k, int64_t n, int k2, int cb,
                                    MatrixLayout& out, std::string& err) {
    const char* where = "expert layout";
    if (!strata::exl3load::exl3_valid_k2(k2)) {
        err = std::string(where) + ": invalid k2 " + std::to_string(k2);
        return false;
    }
    if (k2 & 1) {
        err = std::string(where) + ": half-step k2=" + std::to_string(k2) +
              " is format-valid but not supported by the integer-K prompt path (fail-closed)";
        return false;
    }
    const int K = k2 / 2;
    if (base < 0) {
        err = std::string(where) + ": internal layout base overflow";
        return false;
    }
    out = make_matrix_layout((uint64_t) base, k, n, K, cb);
    if (out.bytes == 0) {
        err = std::string(where) + ": unsupported matrix shape/k for prompt path";
        return false;
    }
    (void) pack;
    return true;
}

bool decode_matrix_f16_transposed(const uint8_t* blob, const MatrixLayout& m, bool interleaved_gu, int role,
                                  uint16_t* dst, int64_t dst_stride, std::string& err) {
    const int64_t k = m.shape.k, n = m.shape.n;
    const uint64_t want = strata::exl3pack::matrix_blob_bytes((int) k, (int) n, 2 * m.shape.K);
    if (want == 0 || m.bytes != want) {
        err = "exl3 host dequant: matrix byte count mismatch";
        return false;
    }
    const uint8_t* base = blob + m.suh_off;
    std::vector<float> w((size_t) k * (size_t) n);
    if (!strata::exl3pack::decode_matrix_weight_f32((int) k, (int) n, 2 * m.shape.K, m.shape.cb, base,
                                                    (size_t) m.bytes, w.data(), err)) {
        return false;
    }
    // Pack weight W is [k][n] (input features x output features); the prompt FP16 layout is transposed to
    // row-major [output][input] (interleaved gate/up rows 2r/2r+1 for gate/up, plain rows for down).
    for (int64_t j = 0; j < n; ++j) {
        for (int64_t i = 0; i < k; ++i) {
            const float v = w[(size_t) (i * n + j)];
            const int64_t row = interleaved_gu ? (2 * j + role) : j;
            dst[row * dst_stride + i] = strata::kernels::f16_from_f32(v);
        }
    }
    return true;
}

bool host_resolve(void* raw, int64_t layer, int64_t expert, const uint8_t** blob, uint64_t* bytes) {
    auto* ctx = static_cast<HostPackPromptCtx*>(raw);
    if (!ctx) return false;
    ++ctx->resolve_calls;
    if (ctx->fail_resolve || ctx->pack == nullptr) return false;
    for (auto& c : ctx->cache) {
        if (c.layer == layer && c.expert == expert) {
            *blob = c.bytes.data();
            *bytes = c.bytes.size();
            return true;
        }
    }
    const Exl3ExpertLayoutDesc* lay = find_layout(*ctx->pack, layer);
    if (!lay || expert < 0 || expert >= (int64_t) lay->records.size()) return false;
    const Exl3ExpertRecord& r = lay->records[(size_t) expert];
    HostPackPromptCtx::CachedBlob cb;
    cb.layer = layer;
    cb.expert = expert;
    std::string err;
    if (!load_pack_range(*ctx->pack, r.offset, r.blob_bytes, cb.bytes, err)) {
        if (!err.empty()) std::fprintf(stderr, "exl3 host resolve: %s\n", err.c_str());
        return false;
    }
    ctx->cache.push_back(std::move(cb));
    const auto& stored = ctx->cache.back();
    *blob = stored.bytes.data();
    *bytes = stored.bytes.size();
    return true;
}

bool host_dequant(void* raw, const uint8_t* blob, const ExpertDequantLayout& lay, uint16_t* gu16,
                  uint16_t* down16, void* stream) {
    (void) stream;
    auto* ctx = static_cast<HostPackPromptCtx*>(raw);
    if (!ctx || ctx->fail_dequant || blob == nullptr || gu16 == nullptr || down16 == nullptr) return false;
    ++ctx->dequant_calls;
    std::string err;
    if (!decode_matrix_f16_transposed(blob, lay.gate, true, 0, gu16, lay.gate.shape.k, err)) return false;
    if (!decode_matrix_f16_transposed(blob, lay.up, true, 1, gu16, lay.up.shape.k, err)) return false;
    if (!decode_matrix_f16_transposed(blob, lay.down, false, 2, down16, lay.down.shape.k, err)) return false;
    return true;
}

bool host_gemm(void* raw, const uint16_t* x, const uint16_t* w, float* y, int64_t T, int64_t N, int64_t K,
               void* stream) {
    (void) stream;
    auto* ctx = static_cast<HostPackPromptCtx*>(raw);
    if (!ctx || !x || !w || !y || T <= 0 || N <= 0 || K <= 0) return false;
    ++ctx->gemm_calls;
    for (int64_t t = 0; t < T; ++t) {
        for (int64_t n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (int64_t k = 0; k < K; ++k) {
                acc += strata::kernels::f32_from_f16(x[t * K + k]) *
                       strata::kernels::f32_from_f16(w[n * K + k]);
            }
            y[t * N + n] = acc;
        }
    }
    return true;
}

bool host_swiglu(void* raw, const float* gu, uint16_t* h16, int64_t rows, int64_t n_ff, void* stream) {
    (void) stream;
    auto* ctx = static_cast<HostPackPromptCtx*>(raw);
    if (!ctx || !gu || !h16 || rows <= 0 || n_ff <= 0) return false;
    ++ctx->swiglu_calls;
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t j = 0; j < n_ff; ++j) {
            const float g = gu[r * (2 * n_ff) + 2 * j];
            const float u = gu[r * (2 * n_ff) + 2 * j + 1];
            const float silu = g / (1.0f + std::exp(-g));
            h16[r * n_ff + j] = strata::kernels::f16_from_f32(silu * u);
        }
    }
    return true;
}

}  // namespace

bool build_v8_tables_from_pack(const Exl3Pack& pack, std::vector<V8LayerTable>& layers,
                               std::vector<V8LayerSummary>& summaries, std::string& err) {
    layers.clear();
    summaries.clear();
    if (pack.schema != strata::exl3load::Exl3PackSchema::CanonicalSingleFileV1) {
        err = "exl3 integration: legacy directory packs have no canonical expert_layouts v8 tables";
        return false;
    }
    if (pack.expert_layouts.empty()) {
        err = "exl3 integration: canonical pack has no expert_layouts";
        return false;
    }
    for (const auto& l : pack.expert_layouts) {
        V8LayerTable t;
        t.layer = l.layer;
        t.n_expert = l.n_experts;
        for (const auto& r : l.records) {
            V8Record v;
            v.gu_type = r.gu_type;
            v.d_type = r.d_type;
            v.offset = r.offset;
            v.blob_bytes = r.blob_bytes;
            t.experts.push_back(v);
        }
        std::string serr;
        const V8LayerSummary s = summarize_v8_layer(t, &serr);
        if (!s.valid) {
            err = "exl3 integration: layer " + std::to_string(l.layer) + " v8 table invalid: " + serr;
            return false;
        }
        layers.push_back(std::move(t));
        summaries.push_back(s);
    }
    return true;
}

bool resolve_expert_layout_from_pack(const Exl3Pack& pack, int64_t layer, int64_t expert,
                                     ExpertDequantLayout& layout,
                                     strata::kernels::exl3_w32::PackedExpertHook* hook, std::string& err) {
    layout = ExpertDequantLayout{};
    if (hook) *hook = strata::kernels::exl3_w32::PackedExpertHook{};
    if (pack.schema != strata::exl3load::Exl3PackSchema::CanonicalSingleFileV1) {
        err = "exl3 integration: legacy directory packs are refused by the v8 expert resolver";
        return false;
    }
    const Exl3ExpertLayoutDesc* lay = find_layout(pack, layer);
    if (!lay) {
        err = "exl3 integration: unknown layer " + std::to_string(layer);
        return false;
    }
    if (expert < 0 || expert >= (int64_t) lay->records.size()) {
        err = "exl3 integration: expert " + std::to_string(expert) + " out of range for layer " +
              std::to_string(layer);
        return false;
    }
    const Exl3ExpertRecord& r = lay->records[(size_t) expert];
    int gcb = 0, gk2 = 0, dcb = 0, dk2 = 0;
    if (!strata::exl3load::exl3_parse_type_id(r.gu_type, gcb, gk2) ||
        !strata::exl3load::exl3_parse_type_id(r.d_type, dcb, dk2)) {
        err = "exl3 integration: invalid expert type tag";
        return false;
    }
    if ((gk2 & 1) || (dk2 & 1)) {
        err = "exl3 integration: half-step k2 (gu=" + std::to_string(gk2) + ", d=" + std::to_string(dk2) +
              ") is format-valid but refused by the integer-K prompt path";
        return false;
    }
    if (gcb != dcb) {
        err = "exl3 integration: gate/up cb=" + std::to_string(gcb) + " != down cb=" + std::to_string(dcb) +
              " (prompt path requires a common codebook)";
        return false;
    }
    const int64_t n_embd = lay->n_embd, n_ff = lay->n_ff;
    if (n_embd <= 0 || n_ff <= 0 || n_embd % kExl3RotBlock || n_ff % kExl3RotBlock) {
        err = "exl3 integration: n_embd/n_ff must be positive multiples of 128";
        return false;
    }
    const uint64_t gate_bytes = strata::exl3load::exl3_canonical_matrix_bytes((uint64_t) n_embd,
                                                                              (uint64_t) n_ff, (uint64_t) gk2);
    const uint64_t up_off = align64_u64(gate_bytes);
    const uint64_t down_off = up_off + align64_u64(gate_bytes);
    if (r.gate_up_bytes != down_off) {
        err = "exl3 integration: record gate_up_bytes mismatch";
        return false;
    }
    layout.blob_offset = r.offset;
    layout.blob_bytes = r.blob_bytes;
    if (!matrix_layout_from_matrix_desc(pack, 0, n_embd, n_ff, gk2, gcb, layout.gate, err)) return false;
    if (!matrix_layout_from_matrix_desc(pack, (int64_t) up_off, n_embd, n_ff, gk2, gcb, layout.up, err))
        return false;
    if (!matrix_layout_from_matrix_desc(pack, (int64_t) down_off, n_ff, n_embd, dk2, dcb, layout.down, err))
        return false;
    std::string lerr;
    if (!validate_expert_dequant_layout(layout, n_embd, n_ff, &lerr)) {
        err = "exl3 integration: " + lerr;
        return false;
    }
    if (layout.down.suh_off + layout.down.bytes != layout.blob_bytes) {
        err = "exl3 integration: expert blob extent does not match record blob_bytes";
        return false;
    }
    if (hook) {
        hook->blob = nullptr;
        hook->blob_bytes = 0;
        hook->n_embd = (int) n_embd;
        hook->n_ff = (int) n_ff;
        hook->gu_type = r.gu_type;
        hook->d_type = r.d_type;
    }
    return true;
}

bool load_pack_range(const Exl3Pack& pack, uint64_t offset, uint64_t bytes, std::vector<uint8_t>& out,
                     std::string& err) {
    out.clear();
    if (pack.schema != strata::exl3load::Exl3PackSchema::CanonicalSingleFileV1 || pack.pack_path.empty()) {
        err = "exl3 integration: load_pack_range requires a canonical single-file pack";
        return false;
    }
    if (bytes > (uint64_t) std::numeric_limits<size_t>::max()) {
        err = "exl3 integration: range too large";
        return false;
    }
    std::ifstream f(pack.pack_path, std::ios::binary);
    if (!f) {
        err = "exl3 integration: cannot open " + pack.pack_path;
        return false;
    }
    f.seekg(0, std::ios::end);
    const std::streamoff end = f.tellg();
    if (end < 0 || offset > (uint64_t) end || bytes > (uint64_t) end - offset) {
        err = "exl3 integration: range past end of pack file";
        return false;
    }
    out.resize((size_t) bytes);
    if (bytes == 0) return true;
    f.seekg((std::streamoff) offset, std::ios::beg);
    f.read(reinterpret_cast<char*>(out.data()), (std::streamsize) bytes);
    if (!f || (uint64_t) f.gcount() != bytes) {
        out.clear();
        err = "exl3 integration: short pack read";
        return false;
    }
    return true;
}

bool resolve_dense_from_pack(const Exl3Pack& pack, const std::string& name, std::vector<uint8_t>& out,
                             const strata::exl3load::Exl3DenseDesc** desc, std::string& err) {
    out.clear();
    if (desc) *desc = nullptr;
    const strata::exl3load::Exl3DenseDesc* found = nullptr;
    for (const auto& d : pack.dense) {
        if (d.name == name) {
            found = &d;
            break;
        }
    }
    if (!found) {
        err = "exl3 integration: dense tensor '" + name + "' not found in loader descriptors";
        return false;
    }
    if (found->blob_bytes != 0) {
        if (!load_pack_range(pack, found->blob_offset, found->blob_bytes, out, err)) return false;
    }
    if (desc) *desc = found;
    return true;
}

Exl3PromptHooks make_host_prompt_hooks(HostPackPromptCtx* ctx) {
    Exl3PromptHooks h;
    h.ctx = ctx;
    h.resolve_expert = &host_resolve;
    h.dequant_expert_f16 = &host_dequant;
    h.gemm_f16 = &host_gemm;
    h.swiglu_interleaved = &host_swiglu;
    return h;
}

bool exl3_device_resolve_expert(void* raw, int64_t layer, int64_t expert, const uint8_t** blob,
                                uint64_t* bytes) {
    auto* ctx = static_cast<Exl3DevicePromptCtx*>(raw);
    if (!ctx || !ctx->experts || !blob || !bytes) return false;
    ++ctx->resolve_calls;
    for (size_t i = 0; i < ctx->n_experts; ++i) {
        const auto& e = ctx->experts[i];
        if (e.layer == layer && e.expert == expert) {
            if (!e.blob || e.bytes == 0) return false;
            *blob = e.blob;
            *bytes = e.bytes;
            return true;
        }
    }
    return false;
}

}  // namespace strata::prefill::exl3
