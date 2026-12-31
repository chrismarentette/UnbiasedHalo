// src/prefill/exl3_dense_dispatch.cpp - host-only dense non-expert EXL3 matrix dispatch seam (card d5f825).
#include "strata/prefill/exl3_dense_dispatch.hpp"

#include "strata/exl3_pack.hpp"
#include "strata/kernels/f16_bits.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>

namespace strata::prefill::exl3 {
namespace {

using strata::exl3load::Exl3MatrixDesc;
using strata::exl3load::Exl3Pack;

const Exl3MatrixDesc* find_unique_matrix(const Exl3Pack& pack, const std::string& name, std::string& err) {
    const Exl3MatrixDesc* found = nullptr;
    size_t matches = 0;
    for (const auto& m : pack.matrices) {
        if (m.name == name) {
            if (found == nullptr) found = &m;
            ++matches;
        }
    }
    if (matches == 0) {
        err = "exl3 dense: matrix '" + name + "' not found in canonical pack matrices";
        return nullptr;
    }
#if defined(STRATA_NEGCTL_EXL3_DENSE_ALLOW_DUP_NAME)
    return found;   // planted negative control: silently picks the first duplicate
#else
    if (matches > 1) {
        err = "exl3 dense: duplicate matrix name '" + name + "' (" + std::to_string(matches) +
              " descriptors) refused fail-closed";
        return nullptr;
    }
    return found;
#endif
}

bool validate_dense_layout(const DenseDequantLayout& lay, std::string& err) {
    const MatrixShape s = lay.matrix.shape;
    if (s.k <= 0 || s.n <= 0 || (s.k % kExl3RotBlock) != 0 || (s.n % kExl3RotBlock) != 0) {
        err = "exl3 dense: k and n must be positive multiples of 128";
        return false;
    }
    if (s.K < kExl3KMin || s.K > kExl3KMax) {
        err = "exl3 dense: K must be integer 1..8";
        return false;
    }
    if (s.cb < kExl3CbMin || s.cb > kExl3CbMax) {
        err = "exl3 dense: cb must be 0..2";
        return false;
    }
    const int k2 = 2 * s.K;
    const uint64_t want = strata::exl3load::exl3_canonical_matrix_bytes((uint64_t) s.k, (uint64_t) s.n,
                                                                        (uint64_t) k2);
    if (want == 0 || lay.matrix.bytes != want || lay.blob_bytes != want) {
        err = "exl3 dense: blob bytes mismatch (got " + std::to_string(lay.blob_bytes) + ", expected " +
              std::to_string(want) + ")";
        return false;
    }
    if (lay.matrix.suh_off != 0 || lay.matrix.svh_off != 2u * (uint64_t) s.k ||
        lay.matrix.trellis_off != 2u * (uint64_t) s.k + 2u * (uint64_t) s.n) {
        err = "exl3 dense: matrix layout offsets do not match canonical [suh|svh|trellis] layout";
        return false;
    }
    return validate_matrix_layout(lay.matrix, lay.blob_bytes, &err);
}

// --- host reference hooks -------------------------------------------------------------------------------------

bool read_pack_range(const Exl3Pack& pack, uint64_t offset, uint64_t bytes, std::vector<uint8_t>& out,
                     std::string& err) {
    out.clear();
    if (bytes > (uint64_t) std::numeric_limits<size_t>::max()) {
        err = "exl3 dense: range too large";
        return false;
    }
    std::ifstream f(pack.pack_path, std::ios::binary);
    if (!f) {
        err = "exl3 dense: cannot open " + pack.pack_path;
        return false;
    }
    f.seekg(0, std::ios::end);
    const std::streamoff end = f.tellg();
    if (end < 0 || offset > (uint64_t) end || bytes > (uint64_t) end - offset) {
        err = "exl3 dense: range past end of pack file";
        return false;
    }
    out.resize((size_t) bytes);
    if (bytes == 0) return true;
    f.seekg((std::streamoff) offset, std::ios::beg);
    f.read(reinterpret_cast<char*>(out.data()), (std::streamsize) bytes);
    if (!f || (uint64_t) f.gcount() != bytes) {
        out.clear();
        err = "exl3 dense: short pack read";
        return false;
    }
    return true;
}

bool host_dense_resolve(void* raw, const char* name, const uint8_t** blob, uint64_t* bytes) {
    auto* ctx = static_cast<HostDenseCtx*>(raw);
    if (!ctx || !name || !blob || !bytes) return false;
    ++ctx->resolve_calls;
    if (ctx->fail_resolve || ctx->pack == nullptr) return false;
    const std::string key(name);
    for (auto& c : ctx->cache) {
        if (c.name == key) {
            *blob = c.bytes.data();
            *bytes = c.bytes.size();
            return true;
        }
    }
    DenseDequantLayout lay;
    std::string err;
    if (!resolve_dense_exl3_matrix_from_pack(*ctx->pack, key, lay, err)) {
        if (!err.empty()) std::fprintf(stderr, "exl3 dense host resolve: %s\n", err.c_str());
        return false;
    }
    HostDenseCtx::CachedBlob cb;
    cb.name = key;
    if (!read_pack_range(*ctx->pack, lay.blob_offset, lay.blob_bytes, cb.bytes, err)) {
        if (!err.empty()) std::fprintf(stderr, "exl3 dense host resolve: %s\n", err.c_str());
        return false;
    }
    ctx->cache.push_back(std::move(cb));
    const auto& stored = ctx->cache.back();
    *blob = stored.bytes.data();
    *bytes = stored.bytes.size();
    return true;
}

bool host_dense_dequant(void* raw, const uint8_t* blob, const DenseDequantLayout& lay, uint16_t* w16,
                        void* stream) {
    (void) stream;
    auto* ctx = static_cast<HostDenseCtx*>(raw);
    if (!ctx || ctx->fail_dequant || blob == nullptr || w16 == nullptr) return false;
    ++ctx->dequant_calls;
    std::string err;
    return dequant_dense_exl3_matrix_cpu(blob, lay.blob_bytes, lay, w16, err);
}

bool host_dense_gemm(void* raw, const uint16_t* x, const uint16_t* w, float* y, int64_t T, int64_t N, int64_t K,
                     void* stream) {
    (void) stream;
    auto* ctx = static_cast<HostDenseCtx*>(raw);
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

// --- engine FP16 GEMM hook adapter ----------------------------------------------------------------------------

bool adapter_resolve(void* raw, const char* name, const uint8_t** blob, uint64_t* bytes) {
    auto* a = static_cast<Exl3DenseEngineAdapter*>(raw);
    if (!a || !a->dense_hooks.resolve_dense) return false;
    return a->dense_hooks.resolve_dense(a->dense_ctx, name, blob, bytes);
}

bool adapter_dequant(void* raw, const uint8_t* blob, const DenseDequantLayout& lay, uint16_t* w16,
                     void* stream) {
    auto* a = static_cast<Exl3DenseEngineAdapter*>(raw);
    if (!a || !a->dense_hooks.dequant_dense_f16) return false;
    return a->dense_hooks.dequant_dense_f16(a->dense_ctx, blob, lay, w16, stream);
}

bool adapter_gemm(void* raw, const uint16_t* x, const uint16_t* w, float* y, int64_t T, int64_t N, int64_t K,
                  void* stream) {
    auto* a = static_cast<Exl3DenseEngineAdapter*>(raw);
    if (!a || !a->gemm_ops.gemm_f16) return false;
    return a->gemm_ops.gemm_f16(a->gemm_ops.ctx, x, w, y, T, N, K, stream);
}

}  // namespace

bool resolve_dense_exl3_matrix_from_pack(const Exl3Pack& pack, const std::string& name,
                                         DenseDequantLayout& out, std::string& err) {
    out = DenseDequantLayout{};
    err.clear();
    if (pack.schema != strata::exl3load::Exl3PackSchema::CanonicalSingleFileV1) {
        err = "exl3 dense: legacy directory packs are refused (canonical single-file pack required)";
        return false;
    }
    if (pack.pack_path.empty()) {
        err = "exl3 dense: canonical pack has no pack_path";
        return false;
    }
    const Exl3MatrixDesc* desc = find_unique_matrix(pack, name, err);
    if (!desc) return false;

    const int k = desc->k, n = desc->n;
#if !defined(STRATA_NEGCTL_EXL3_DENSE_ALLOW_BAD_GEOM)
    if (k <= 0 || n <= 0 || (k % kExl3RotBlock) != 0 || (n % kExl3RotBlock) != 0) {
        err = "exl3 dense: matrix '" + name + "' k/n must be positive multiples of 128 (got k=" +
              std::to_string(k) + ", n=" + std::to_string(n) + ")";
        return false;
    }
#endif
    if (!strata::exl3load::exl3_valid_k2(desc->k2)) {
        err = "exl3 dense: matrix '" + name + "' invalid k2=" + std::to_string(desc->k2);
        return false;
    }
    if (desc->cb < kExl3CbMin || desc->cb > kExl3CbMax) {
        err = "exl3 dense: matrix '" + name + "' cb=" + std::to_string(desc->cb) + " outside 0..2";
        return false;
    }
#if !defined(STRATA_NEGCTL_EXL3_DENSE_ALLOW_HALFSTEP)
    if (strata::exl3load::exl3_half_step_k2(desc->k2)) {
        err = "exl3 dense: matrix '" + name + "' half-step k2=" + std::to_string(desc->k2) +
              " is format-valid but refused by the integer-K dense dispatch path";
        return false;
    }
#endif
#if !defined(STRATA_NEGCTL_EXL3_DENSE_SKIP_TYPEID)
    const uint16_t want_type = strata::exl3load::exl3_type_id(desc->cb, desc->k2);
    if (want_type == 0 || desc->type_id != want_type) {
        err = "exl3 dense: matrix '" + name + "' type_id=" + std::to_string(desc->type_id) +
              " does not match cb/k2 type_id=" + std::to_string(want_type);
        return false;
    }
#endif
    const int K = (desc->k2 + 1) / 2;   // integer K for accepted (even k2) matrices
    const uint64_t expected = strata::exl3load::exl3_canonical_matrix_bytes((uint64_t) (k > 0 ? k : 0),
                                                                            (uint64_t) (n > 0 ? n : 0),
                                                                            (uint64_t) desc->k2);
#if !defined(STRATA_NEGCTL_EXL3_DENSE_SKIP_BYTES)
    if (expected == 0 || desc->blob_bytes != expected) {
        err = "exl3 dense: matrix '" + name + "' blob_bytes=" + std::to_string(desc->blob_bytes) +
              " != expected " + std::to_string(expected);
        return false;
    }
#endif
    DenseDequantLayout lay;
    lay.name = name;
    lay.blob_offset = desc->blob_offset;
    lay.blob_bytes = expected != 0 ? expected : desc->blob_bytes;
    lay.matrix.shape = MatrixShape{(int64_t) k, (int64_t) n, K, desc->cb};
    lay.matrix.suh_off = 0;
    lay.matrix.svh_off = 2u * (uint64_t) (k > 0 ? k : 0);
    lay.matrix.trellis_off = lay.matrix.svh_off + 2u * (uint64_t) (n > 0 ? n : 0);
    lay.matrix.bytes = lay.blob_bytes;

#if !defined(STRATA_NEGCTL_EXL3_DENSE_SKIP_BYTES) && !defined(STRATA_NEGCTL_EXL3_DENSE_ALLOW_BAD_GEOM) && \
    !defined(STRATA_NEGCTL_EXL3_DENSE_ALLOW_HALFSTEP)
    {
        std::string lerr;
        if (!validate_dense_layout(lay, lerr)) {
            err = "exl3 dense: matrix '" + name + "': " + lerr;
            return false;
        }
    }
#endif

#if !defined(STRATA_NEGCTL_EXL3_DENSE_SKIP_RANGE)
    if (desc->blob_offset > UINT64_MAX - desc->blob_bytes) {
        err = "exl3 dense: matrix '" + name + "' blob range overflows uint64";
        return false;
    }
    {
        std::error_code ec;
        const uint64_t file_bytes = (uint64_t) std::filesystem::file_size(pack.pack_path, ec);
        if (ec) {
            err = "exl3 dense: cannot stat pack file '" + pack.pack_path + "'";
            return false;
        }
        if (desc->blob_offset < strata::exl3load::kExl3CanonicalHeaderBytes ||
            desc->blob_offset > file_bytes || desc->blob_bytes > file_bytes - desc->blob_offset) {
            err = "exl3 dense: matrix '" + name + "' blob range [" + std::to_string(desc->blob_offset) +
                  ", +" + std::to_string(desc->blob_bytes) + ") outside pack file (" +
                  std::to_string(file_bytes) + " bytes)";
            return false;
        }
    }
#endif
    out = lay;
    return true;
}

DenseDequantPlan plan_dense_exl3_dequant(const DenseDequantLayout& lay, uint64_t w_capacity_bytes) {
    DenseDequantPlan p;
    std::string err;
    if (!validate_dense_layout(lay, err)) {
        p.reason = err;
        return p;
    }
    const int64_t k = lay.matrix.shape.k, n = lay.matrix.shape.n;
    p.k = k;
    p.n = n;
    const uint64_t ku = (uint64_t) k, nu = (uint64_t) n;
    if (ku > UINT64_MAX / nu) {
        p.reason = "exl3 dense plan: FP16 element count overflow";
        return p;
    }
    p.w_elems = ku * nu;
    if (p.w_elems > UINT64_MAX / 2u) {
        p.reason = "exl3 dense plan: FP16 byte count overflow";
        return p;
    }
    p.w_bytes = p.w_elems * 2u;
    if (w_capacity_bytes < p.w_bytes) {
        p.reason = "exl3 dense plan: FP16 weight scratch too small (" + std::to_string(w_capacity_bytes) +
                   " < " + std::to_string(p.w_bytes) + ")";
        return p;
    }
    p.eligible = true;
    return p;
}

bool dequant_dense_exl3_matrix_cpu(const uint8_t* blob, uint64_t blob_bytes, const DenseDequantLayout& lay,
                                   uint16_t* w16, std::string& err) {
    err.clear();
    if (blob == nullptr || w16 == nullptr) {
        err = "exl3 dense dequant: null blob or output";
        return false;
    }
    std::string lerr;
    if (!validate_dense_layout(lay, lerr)) {
        err = "exl3 dense dequant: " + lerr;
        return false;
    }
    if (blob_bytes != lay.blob_bytes) {
        err = "exl3 dense dequant: blob size mismatch (got " + std::to_string(blob_bytes) + ", expected " +
              std::to_string(lay.blob_bytes) + ")";
        return false;
    }
    const int64_t k = lay.matrix.shape.k, n = lay.matrix.shape.n;
    const int K = lay.matrix.shape.K;
    const int cb = lay.matrix.shape.cb;
    if (k > (int64_t) std::numeric_limits<int>::max() || n > (int64_t) std::numeric_limits<int>::max()) {
        err = "exl3 dense dequant: matrix dimension exceeds int range";
        return false;
    }
    std::vector<float> w((size_t) k * (size_t) n);
    const uint8_t* base = blob + lay.matrix.suh_off;
    if (!strata::exl3pack::decode_matrix_weight_f32((int) k, (int) n, 2 * K, cb, base, (size_t) lay.matrix.bytes,
                                                    w.data(), err)) {
        return false;
    }
    // Pack weight W is [k][n] (input features x output features); engine FP16 GEMM wants row-major [n][k].
    for (int64_t j = 0; j < n; ++j) {
        for (int64_t i = 0; i < k; ++i) {
            w16[(size_t) (j * k + i)] = strata::kernels::f16_from_f32(w[(size_t) (i * n + j)]);
        }
    }
    return true;
}

bool run_dense_exl3_matrix(const DensePromptRun& run, const Exl3DenseHooks& hooks, DenseRunStats& stats,
                           std::string* err) {
    stats = DenseRunStats{};
    auto fail = [&](const std::string& why) {
        if (err) *err = why;
        return false;
    };
    if (run.name == nullptr || run.name[0] == '\0') return fail("exl3 dense: null/empty matrix name");
    if (run.layout == nullptr) return fail("exl3 dense: null dequant layout");
    if (run.rows < 0) return fail("exl3 dense: negative rows");
    if (run.layout->name != run.name) {
        return fail("exl3 dense: run name '" + std::string(run.name) + "' != resolved layout name '" +
                    run.layout->name + "'");
    }
    if (run.k != run.layout->matrix.shape.k || run.n != run.layout->matrix.shape.n) {
        return fail("exl3 dense: run geometry k/n does not match resolved layout");
    }
    const DenseDequantPlan plan = plan_dense_exl3_dequant(*run.layout, run.w_capacity_bytes);
    if (!plan.eligible) return fail("exl3 dense: " + plan.reason);
    if (!hooks.resolve_dense || !hooks.dequant_dense_f16 || !hooks.gemm_f16) {
        return fail("exl3 dense: missing loader/dequant/GEMM hook");
    }
    if (run.x == nullptr || run.w16 == nullptr || run.y == nullptr) {
        return fail("exl3 dense: null activation/scratch/output buffer");
    }
    if (run.rows == 0) return true;   // validated config, no resolve/dequant/GEMM

    const uint8_t* blob = nullptr;
    uint64_t blob_bytes = 0;
    if (!hooks.resolve_dense(hooks.ctx, run.name, &blob, &blob_bytes)) {
        return fail("exl3 dense: loader could not resolve matrix '" + std::string(run.name) + "'");
    }
#if !defined(STRATA_NEGCTL_EXL3_DENSE_SKIP_RANGE)
    if (blob == nullptr || blob_bytes < run.layout->blob_bytes) {
        return fail("exl3 dense: resolved blob is null or shorter than the matrix descriptor");
    }
#endif
    stats.blob_bytes = (int64_t) blob_bytes;

#if defined(STRATA_NEGCTL_EXL3_DENSE_DEQUANT_PER_ROW)
    // Planted negative control: dequantize once per activation row instead of once per matrix.
    const int64_t deq_iters = run.rows;
#else
    const int64_t deq_iters = 1;
#endif
    for (int64_t i = 0; i < deq_iters; ++i) {
        if (!hooks.dequant_dense_f16(hooks.ctx, blob, *run.layout, run.w16, run.stream)) {
            return fail("exl3 dense: dequant_dense_f16 failed");
        }
        ++stats.dequant_calls;
    }
    if (!hooks.gemm_f16(hooks.ctx, run.x, run.w16, run.y, run.rows, run.n, run.k, run.stream)) {
        return fail("exl3 dense: gemm_f16 failed");
    }
    ++stats.gemm_calls;
    stats.rows = run.rows;
    return true;
}

Exl3DenseHooks make_host_dense_hooks(HostDenseCtx* ctx) {
    Exl3DenseHooks h;
    h.ctx = ctx;
    h.resolve_dense = &host_dense_resolve;
    h.dequant_dense_f16 = &host_dense_dequant;
    h.gemm_f16 = &host_dense_gemm;
    return h;
}

Exl3DenseHooks make_exl3_dense_engine_hooks(Exl3DenseEngineAdapter* adapter) {
    Exl3DenseHooks h;
    h.ctx = adapter;
    h.resolve_dense = &adapter_resolve;
    h.dequant_dense_f16 = &adapter_dequant;
    h.gemm_f16 = &adapter_gemm;
    return h;
}

}  // namespace strata::prefill::exl3
