// include/strata/prefill/exl3_prompt.hpp - EXL3 prompt path: dequantize one expert's weights to FP16 ONCE,
// then reuse the existing FP16 expert path (Gemm::f16 + swiglu_interleaved) for every routed row.
//
// Pure host-only header (no CUDA/HIP runtime dependency).  The GPU kernel/loader workstreams supply the
// callbacks in Exl3PromptHooks; this header owns the policy, validation, one-dequant-per-expert contract, and
// exact target-layout contract so the prompt path never silently falls back to per-token dequantization.
//
// Target layout (the layout the existing FP16 prompt path in src/prefill/prefill.cpp already consumes):
//   gu16   = [2 * n_ff][n_embd] FP16 bits, interleaved: row 2r = gate row r, row 2r+1 = up row r
//   down16 = [n_embd][n_ff]     FP16 bits, row-major
//   gemm_f16(x[routed_rows][n_embd], gu16[2*n_ff][n_embd]) -> gu_acc[routed_rows][2*n_ff] (F32)
//   swiglu_interleaved(gu_acc, h16[routed_rows][n_ff]) -> h16 (FP16 bits)
//   gemm_f16(h16[routed_rows][n_ff], down16[n_embd][n_ff]) -> down_acc[routed_rows][n_embd] (F32)
// Dequantization (including EXL3's Hadamard/suh/svh reconstruction into the engine row layout) runs ONCE per
// distinct expert per prompt chunk, no matter how many routed rows (tokens) that expert serves.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace strata::prefill::exl3 {

inline constexpr int64_t kExl3RotBlock = 128;   // EXL3 Hadamard block width / minimum matrix axis
inline constexpr int kExl3KMin = 1;
inline constexpr int kExl3KMax = 8;
inline constexpr int kExl3CbMin = 0;
inline constexpr int kExl3CbMax = 2;
inline constexpr int kExl3DqSlots = 2;          // mirrors prefill.cpp's DQ ring (FP16 gate/up + down)

struct MatrixShape {
    int64_t k = 0;    ///< input features (columns of W, rows of X)
    int64_t n = 0;    ///< output features (rows of W, length of y)
    int K = 0;        ///< EXL3 trellis bits per weight, 1..8
    int cb = 2;       ///< codebook: 0 3inst, 1 mcg, 2 mul1
};

/// Bytes of one EXL3 matrix: trellis (k/16)*(n/16)*32*K + suh[2*k] + svh[2*n].  0 on unsupported shape.
inline uint64_t exl3_matrix_storage_bytes(int64_t k, int64_t n, int K) {
    if (k <= 0 || n <= 0 || (k % kExl3RotBlock) != 0 || (n % kExl3RotBlock) != 0 ||
        K < kExl3KMin || K > kExl3KMax) {
        return 0;
    }
    const uint64_t tiles_k = (uint64_t) (k / 16);
    const uint64_t tiles_n = (uint64_t) (n / 16);
    if (tiles_k > UINT64_MAX / tiles_n) return 0;
    const uint64_t tiles = tiles_k * tiles_n;
    if (tiles > UINT64_MAX / 32u) return 0;
    const uint64_t words = tiles * 32u;
    if (words > UINT64_MAX / (uint64_t) K) return 0;
    const uint64_t trellis = words * (uint64_t) K;
    const uint64_t scales = 2u * (uint64_t) k + 2u * (uint64_t) n;
    if (trellis > UINT64_MAX - scales) return 0;
    return trellis + scales;
}

/// One matrix's byte ranges inside its expert blob (all offsets from the blob base).
struct MatrixLayout {
    uint64_t suh_off = 0;       ///< FP16[k]
    uint64_t svh_off = 0;       ///< FP16[n]
    uint64_t trellis_off = 0;   ///< uint32 trellis words, 4-byte aligned
    uint64_t bytes = 0;         ///< bytes of the whole matrix (storage bytes; may include internal layout)
    MatrixShape shape;
};

/// Canonical helper: [suh | svh | trellis] starting at `blob_base` (all fields from the blob base).
inline MatrixLayout make_matrix_layout(uint64_t blob_base, int64_t k, int64_t n, int K, int cb) {
    MatrixLayout m;
    m.shape = MatrixShape{k, n, K, cb};
    m.suh_off = blob_base;
    m.svh_off = blob_base + 2u * (uint64_t) k;
    m.trellis_off = blob_base + 2u * (uint64_t) k + 2u * (uint64_t) n;
    m.bytes = exl3_matrix_storage_bytes(k, n, K);
    return m;
}

inline bool validate_matrix_shape(const MatrixShape& s, std::string* err = nullptr) {
    if (s.k <= 0 || s.n <= 0 || (s.k % kExl3RotBlock) != 0 || (s.n % kExl3RotBlock) != 0) {
        if (err) *err = "exl3 matrix shape: k and n must be positive multiples of 128";
        return false;
    }
    if (s.K < kExl3KMin || s.K > kExl3KMax) {
        if (err) *err = "exl3 matrix shape: K must be 1..8";
        return false;
    }
    if (s.cb < kExl3CbMin || s.cb > kExl3CbMax) {
        if (err) *err = "exl3 matrix shape: cb must be 0..2";
        return false;
    }
    return true;
}

/// Validate one matrix's shape and its three ranges inside an expert blob of `blob_bytes`.
inline bool validate_matrix_layout(const MatrixLayout& m, uint64_t blob_bytes, std::string* err = nullptr) {
#if defined(STRATA_NEGCTL_EXL3_PROMPT_BAD_LAYOUT)
    (void) m; (void) blob_bytes; (void) err;
    return true;
#else
    std::string e;
    if (!validate_matrix_shape(m.shape, &e)) {
        if (err) *err = e;
        return false;
    }
    const uint64_t want = exl3_matrix_storage_bytes(m.shape.k, m.shape.n, m.shape.K);
    if (want == 0 || m.bytes != want) {
        if (err) *err = "exl3 matrix layout: bytes " + std::to_string(m.bytes) + " != expected " +
                        std::to_string(want);
        return false;
    }
    const uint64_t suh_n = 2u * (uint64_t) m.shape.k;
    const uint64_t svh_n = 2u * (uint64_t) m.shape.n;
    const uint64_t tre_n = want - suh_n - svh_n;
    struct Span { uint64_t a, b; const char* name; };
    if (m.suh_off > blob_bytes || suh_n > blob_bytes - m.suh_off ||
        m.svh_off > blob_bytes || svh_n > blob_bytes - m.svh_off ||
        m.trellis_off > blob_bytes || tre_n > blob_bytes - m.trellis_off) {
        if (err) *err = "exl3 matrix layout: a range extends outside the blob";
        return false;
    }
    const Span spans[3] = {
        {m.suh_off, m.suh_off + suh_n, "suh"},
        {m.svh_off, m.svh_off + svh_n, "svh"},
        {m.trellis_off, m.trellis_off + tre_n, "trellis"},
    };
    if (m.trellis_off % 4u != 0) {
        if (err) *err = "exl3 matrix layout: trellis offset must be 4-byte aligned";
        return false;
    }
    // The three ranges must not overlap.
    for (int i = 0; i < 3; ++i) {
        for (int j = i + 1; j < 3; ++j) {
            if (spans[i].a < spans[j].b && spans[j].a < spans[i].b) {
                if (err) *err = std::string("exl3 matrix layout: ") + spans[i].name + " overlaps " +
                                spans[j].name;
                return false;
            }
        }
    }
    return true;
#endif
}

/// One routed expert's three matrices (gate, up, down), as offsets inside the expert's v8 blob.
struct ExpertDequantLayout {
    uint64_t blob_offset = 0;   ///< v8 record's pack-stream offset (informational)
    uint64_t blob_bytes = 0;    ///< v8 record's blob_bytes
    MatrixLayout gate;
    MatrixLayout up;
    MatrixLayout down;
};

/// Validate a 3-matrix expert blob against the model's MoE geometry.
inline bool validate_expert_dequant_layout(const ExpertDequantLayout& lay, int64_t n_embd, int64_t n_ff,
                                           std::string* err = nullptr) {
#if defined(STRATA_NEGCTL_EXL3_PROMPT_BAD_LAYOUT)
    (void) lay; (void) n_embd; (void) n_ff; (void) err;
    return true;
#else
    if (n_embd <= 0 || n_ff <= 0) {
        if (err) *err = "exl3 expert layout: n_embd/n_ff must be positive";
        return false;
    }
    std::string e;
    if (!validate_matrix_layout(lay.gate, lay.blob_bytes, &e)) {
        if (err) *err = "gate: " + e;
        return false;
    }
    if (!validate_matrix_layout(lay.up, lay.blob_bytes, &e)) {
        if (err) *err = "up: " + e;
        return false;
    }
    if (!validate_matrix_layout(lay.down, lay.blob_bytes, &e)) {
        if (err) *err = "down: " + e;
        return false;
    }
    if (lay.gate.shape.k != n_embd || lay.gate.shape.n != n_ff ||
        lay.up.shape.k != n_embd || lay.up.shape.n != n_ff) {
        if (err) *err = "exl3 expert layout: gate/up must be [n_ff][n_embd] (k=n_embd, n=n_ff)";
        return false;
    }
    if (lay.down.shape.k != n_ff || lay.down.shape.n != n_embd) {
        if (err) *err = "exl3 expert layout: down must be [n_embd][n_ff] (k=n_ff, n=n_embd)";
        return false;
    }
    if (lay.gate.shape.cb != lay.up.shape.cb || lay.gate.shape.cb != lay.down.shape.cb) {
        if (err) *err = "exl3 expert layout: gate/up/down codebooks must match";
        return false;
    }
    struct RoleSpan { uint64_t a, b; const char* name; };
    auto role_span = [](const MatrixLayout& m) {
        RoleSpan r{m.suh_off, m.suh_off, ""};
        r.a = m.suh_off;
        r.b = m.suh_off;
        const uint64_t ends[3] = {m.suh_off + 2u * (uint64_t) m.shape.k,
                                  m.svh_off + 2u * (uint64_t) m.shape.n,
                                  m.trellis_off + (m.bytes - 2u * (uint64_t) m.shape.k -
                                                   2u * (uint64_t) m.shape.n)};
        for (uint64_t v : ends) if (v > r.b) r.b = v;
        const uint64_t starts[3] = {m.suh_off, m.svh_off, m.trellis_off};
        for (uint64_t v : starts) if (v < r.a) r.a = v;
        return r;
    };
    RoleSpan roles[3] = {role_span(lay.gate), role_span(lay.up), role_span(lay.down)};
    roles[0].name = "gate";
    roles[1].name = "up";
    roles[2].name = "down";
    for (int i = 0; i < 3; ++i) {
        for (int j = i + 1; j < 3; ++j) {
            if (roles[i].a < roles[j].b && roles[j].a < roles[i].b) {
                if (err) *err = std::string("exl3 expert layout: ") + roles[i].name + " overlaps " +
                                roles[j].name;
                return false;
            }
        }
    }
    return true;
#endif
}

/// Prompt-path dequant plan for one expert: validates the layout and the existing FP16-path scratch fit.
struct DequantPlan {
    bool eligible = false;
    std::string reason;
    int64_t n_embd = 0, n_ff = 0;
    uint64_t gu_elems = 0, down_elems = 0;     ///< FP16 element counts
    uint64_t gu_bytes = 0, down_bytes = 0;     ///< FP16 byte counts
};

inline DequantPlan plan_exl3_expert_dequant(const ExpertDequantLayout& lay, int64_t n_embd, int64_t n_ff,
                                            uint64_t gu_capacity_bytes, uint64_t down_capacity_bytes) {
    DequantPlan p;
    p.n_embd = n_embd;
    p.n_ff = n_ff;
    std::string err;
    if (!validate_expert_dequant_layout(lay, n_embd, n_ff, &err)) {
        p.reason = err;
        return p;
    }
    if (n_ff > INT64_MAX / 2) {
        p.reason = "exl3 prompt plan: n_ff overflow";
        return p;
    }
    const uint64_t rows_gu = (uint64_t) (2 * n_ff);
    const uint64_t cols_gu = (uint64_t) n_embd;
    if (rows_gu > UINT64_MAX / cols_gu) {
        p.reason = "exl3 prompt plan: gate/up element overflow";
        return p;
    }
    p.gu_elems = rows_gu * cols_gu;
    p.down_elems = (uint64_t) n_embd * (uint64_t) n_ff;
    if (p.gu_elems > UINT64_MAX / 2 || p.down_elems > UINT64_MAX / 2) {
        p.reason = "exl3 prompt plan: FP16 byte overflow";
        return p;
    }
    p.gu_bytes = p.gu_elems * 2u;
    p.down_bytes = p.down_elems * 2u;
    if (gu_capacity_bytes < p.gu_bytes) {
        p.reason = "exl3 prompt plan: FP16 gate/up scratch too small (" + std::to_string(gu_capacity_bytes) +
                   " < " + std::to_string(p.gu_bytes) + ")";
        return p;
    }
    if (down_capacity_bytes < p.down_bytes) {
        p.reason = "exl3 prompt plan: FP16 down scratch too small (" + std::to_string(down_capacity_bytes) +
                   " < " + std::to_string(p.down_bytes) + ")";
        return p;
    }
    p.eligible = true;
    return p;
}

/// One expert's prompt execution on the existing FP16 expert path.
struct PromptRun {
    int64_t layer = -1;
    int64_t expert = -1;
    const ExpertDequantLayout* layout = nullptr;
    int64_t n_embd = 0, n_ff = 0;
    uint64_t gu_capacity_bytes = 0, down_capacity_bytes = 0;
    const uint16_t* x = nullptr;       ///< [routed_rows][n_embd] FP16 bits (existing m.Xs + o0*N)
    int64_t routed_rows = 0;           ///< rows/tokens routed to this expert (ne)
    uint16_t* gu16 = nullptr;          ///< FP16 scratch [2*n_ff][n_embd], gate/up interleaved
    uint16_t* down16 = nullptr;        ///< FP16 scratch [n_embd][n_ff]
    float* gu_acc = nullptr;           ///< [routed_rows][2*n_ff] F32 output of the gate/up GEMM
    uint16_t* h16 = nullptr;           ///< [routed_rows][n_ff] FP16 swiglu output (existing m.Hh)
    float* down_acc = nullptr;         ///< [routed_rows][n_embd] F32 output (existing m.Dm)
    void* stream = nullptr;
};

/// Host-side interface hooks to the loader and kernel workstreams (no GPU runtime types here).
struct Exl3PromptHooks {
    void* ctx = nullptr;
    /// Resolve the expert's v8 blob on the device (resident slot or staged ring).  Must return blob_bytes >=
    /// layout.blob_bytes; nullptr/0 is a fail-closed error.
    bool (*resolve_expert)(void* ctx, int64_t layer, int64_t expert, const uint8_t** blob, uint64_t* bytes) = nullptr;
    /// Dequantize one expert's EXL3 gate/up/down into the existing FP16 path layout:
    /// gu16 interleaved [gate row r @ 2r, up row r @ 2r+1] and down16 [n_embd][n_ff].  Called ONCE per expert.
    bool (*dequant_expert_f16)(void* ctx, const uint8_t* blob, const ExpertDequantLayout& lay,
                               uint16_t* gu16, uint16_t* down16, void* stream) = nullptr;
    /// Existing FP16 GEMM: Y[T,N] = X[T,K] . W[N,K]^T (all FP16 bits for X/W, F32 Y).
    bool (*gemm_f16)(void* ctx, const uint16_t* x, const uint16_t* w, float* y, int64_t T, int64_t N, int64_t K,
                     void* stream) = nullptr;
    /// Existing swiglu_interleaved: gu [rows][2*n_ff] F32 -> h16 [rows][n_ff] FP16 bits.
    bool (*swiglu_interleaved)(void* ctx, const float* gu, uint16_t* h16, int64_t rows, int64_t n_ff,
                               void* stream) = nullptr;
};

struct PromptRunStats {
    int64_t dequant_calls = 0;
    int64_t gemm_calls = 0;
    int64_t swiglu_calls = 0;
    int64_t routed_rows = 0;
    int64_t blob_bytes = 0;
};

/// Execute one expert's prompt path: resolve -> dequantize W once -> gate/up GEMM -> swiglu -> down GEMM.
/// Returns false and fills `err` on any validation or hook failure (fail-closed).
bool run_exl3_prompt_expert(const PromptRun& run, const Exl3PromptHooks& hooks, PromptRunStats& stats,
                            std::string* err = nullptr);

}  // namespace strata::prefill::exl3
