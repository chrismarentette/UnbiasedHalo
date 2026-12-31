// tools/exl3_lfm3_realprefill_probe.cpp - fixed-prompt real LFM3 prefill parity probe (card 30685a).
// Host-only, no GPU/downloads.  Loads a canonical LFM3 pack through load_lfm3_model_attach(), runs a frozen
// deterministic LFM3 forward (config layer_types: conv short-conv / full+sliding attention, sandwich RMSNorm,
// gated MLP, lm_head) over a fixed prompt token-id list twice:
//   * dense-EXL3 arm: every EXL3 dense matrix is resolved/dispatched through the merged dense-EXL3 seam
//     (loader host + scheduled blobs for attention/MLP roles; merged per-matrix dispatch seam for conv
//     in_proj/out_proj and lm_head), dequantized ONCE to FP16 w16 and GEMM'd with FP16-rounded activations;
//   * dense/BF16 reference arm: plain dense (non-EXL3) reference forward over the same dequantized weights
//     widened to FP32 with FP32 activations and float32 accumulation (independent arithmetic path; no seam/hooks).
// Writes logits (both arms), repeat-run logits, final hidden state (after embedding_norm), optional w16 dumps
// for independent numpy reference checks, and fail-closed runtime negctls.
//
// Planted negative controls (compile with -D... -> binary MUST exit rc=1):
//   STRATA_NEGCTL_EXL3_LFM3_REALPREFILL_ALLOW_NON_LFM3
//   STRATA_NEGCTL_EXL3_LFM3_REALPREFILL_SKIP_LAYER_TYPES
//   STRATA_NEGCTL_EXL3_LFM3_REALPREFILL_SKIP_SCHEDULED
//   STRATA_NEGCTL_EXL3_LFM3_REALPREFILL_SKIP_FINITE
#include "strata/exl3_loader.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/prefill/exl3_dense_dispatch.hpp"
#include "strata/prefill/exl3_dense_loader_host.hpp"
#include "strata/prefill/exl3_dense_wiring.hpp"
#include "strata/prefill/exl3_integration.hpp"
#include "strata/prefill/exl3_lfm3_model_attach.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

using namespace strata::prefill::exl3;
using strata::kernels::f16_from_f32;
using strata::kernels::f32_from_f16;

namespace {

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

bool write_file(const std::string& path, const void* data, size_t bytes) {
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    if (bytes) f.write(reinterpret_cast<const char*>(data), (std::streamsize) bytes);
    return static_cast<bool>(f);
}

float f32_from_bf16(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4u);
    return f;
}

bool safe_name(const std::string& s) {
    if (s.empty()) return false;
    for (char c : s)
        if (!(std::isalnum((unsigned char) c) || c == '.' || c == '_' || c == '-')) return false;
    return true;
}

// ---- frozen graph manifest -------------------------------------------------------------------------------------
struct Graph {
    std::vector<int64_t> prompt;
    int64_t n_layers = 0, hidden = 0, vocab = 0;
    double eps = 0.0;
    int64_t conv_l_cache = 0, sliding_window = 0;
    std::vector<std::string> layer_types;
    double rope_full_theta = 0.0, rope_full_partial = 0.0;
    double rope_sliding_theta = 0.0, rope_sliding_partial = 0.0;
};

bool layer_type_valid(const std::string& s) {
#ifdef STRATA_NEGCTL_EXL3_LFM3_REALPREFILL_SKIP_LAYER_TYPES
    (void) s;
    return true;
#else
    return s == "conv" || s == "full_attention" || s == "sliding_attention";
#endif
}
bool model_type_ok(const std::string& s) {
#ifdef STRATA_NEGCTL_EXL3_LFM3_REALPREFILL_ALLOW_NON_LFM3
    (void) s;
    return true;
#else
    return s == "lfm3";
#endif
}
bool logits_finite_ok(const std::vector<float>& v) {
    (void) v;
#ifdef STRATA_NEGCTL_EXL3_LFM3_REALPREFILL_SKIP_FINITE
    return true;
#else
    for (float x : v)
        if (!std::isfinite(x)) return false;
    return true;
#endif
}

bool parse_graph(const std::string& path, Graph& g, std::string& err) {
    g = Graph{};
    err.clear();
    std::ifstream f(path);
    if (!f) { err = "graph manifest not found: " + path; return false; }
    bool have[12] = {false};
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ss(line);
        std::string key;
        if (!(ss >> key)) continue;
        if (key == "prompt") {
            int64_t id = 0;
            g.prompt.clear();
            while (ss >> id) g.prompt.push_back(id);
            have[0] = true;
        } else if (key == "n_layers") { ss >> g.n_layers; have[1] = true; }
        else if (key == "hidden_size") { ss >> g.hidden; have[2] = true; }
        else if (key == "vocab_size") { ss >> g.vocab; have[3] = true; }
        else if (key == "eps") { ss >> g.eps; have[4] = true; }
        else if (key == "conv_l_cache") { ss >> g.conv_l_cache; have[5] = true; }
        else if (key == "sliding_window") { ss >> g.sliding_window; have[6] = true; }
        else if (key == "layer_types") {
            std::string t;
            g.layer_types.clear();
            while (ss >> t) g.layer_types.push_back(t);
            have[7] = true;
        } else if (key == "rope_full_theta") { ss >> g.rope_full_theta; have[8] = true; }
        else if (key == "rope_full_partial") { ss >> g.rope_full_partial; have[9] = true; }
        else if (key == "rope_sliding_theta") { ss >> g.rope_sliding_theta; have[10] = true; }
        else if (key == "rope_sliding_partial") { ss >> g.rope_sliding_partial; have[11] = true; }
        else { err = "graph manifest unknown key: " + key; return false; }
    }
    for (int i = 0; i < 12; ++i)
        if (!have[i]) { err = "graph manifest missing key index " + std::to_string(i); return false; }
    if (g.prompt.empty() || g.prompt.size() > 64) { err = "graph manifest prompt length invalid"; return false; }
    if (g.n_layers <= 0 || g.hidden <= 0 || g.vocab <= 0) { err = "graph manifest dims invalid"; return false; }
    for (int64_t id : g.prompt)
        if (id < 0 || id >= g.vocab) { err = "graph manifest prompt token out of vocab"; return false; }
    if (!(g.eps > 0.0) || !std::isfinite(g.eps)) { err = "graph manifest eps invalid"; return false; }
    if (g.conv_l_cache != 7) { err = "graph manifest conv_l_cache must be 7"; return false; }
    if (g.sliding_window <= 0) { err = "graph manifest sliding_window invalid"; return false; }
    if ((int64_t) g.layer_types.size() != g.n_layers) { err = "graph manifest layer_types length mismatch"; return false; }
    for (const auto& t : g.layer_types)
        if (!layer_type_valid(t)) { err = "graph manifest invalid layer_type " + t; return false; }
    if (!(g.rope_full_theta > 0.0) || !(g.rope_full_partial > 0.0) || g.rope_full_partial > 1.0 ||
        !(g.rope_sliding_theta > 0.0) || !(g.rope_sliding_partial > 0.0) || g.rope_sliding_partial > 1.0) {
        err = "graph manifest rope params invalid";
        return false;
    }
    return true;
}

// ---- dense tensors from the canonical pack ---------------------------------------------------------------------
const strata::exl3load::Exl3DenseDesc* find_dense(const strata::exl3load::Exl3Pack& pack, const std::string& name) {
    for (const auto& d : pack.dense)
        if (d.name == name) return &d;
    return nullptr;
}
int dtype_bytes(const std::string& dt) {
    if (dt == "F16" || dt == "BF16" || dt == "f16" || dt == "bf16") return 2;
    if (dt == "F32" || dt == "f32") return 4;
    return 0;
}
bool read_dense_float(const strata::exl3load::Exl3Pack& pack, const std::string& name, std::vector<float>& out,
                      std::string& err) {
    out.clear();
    const auto* d = find_dense(pack, name);
    if (!d) { err = "missing dense tensor: " + name; return false; }
    const int eb = dtype_bytes(d->dtype);
    if (eb == 0) { err = "unsupported dense dtype for " + name + ": " + d->dtype; return false; }
    std::vector<uint8_t> raw;
    if (!load_pack_range(pack, d->blob_offset, d->blob_bytes, raw, err)) return false;
    const size_t n = raw.size() / (size_t) eb;
    if (raw.size() != n * (size_t) eb) { err = "dense bytes not aligned for " + name; return false; }
    out.resize(n);
    if (d->dtype == "F32" || d->dtype == "f32") {
        for (size_t i = 0; i < n; ++i) {
            float f = 0.0f;
            std::memcpy(&f, raw.data() + i * 4, 4u);
            out[i] = f;
        }
    } else if (d->dtype == "F16" || d->dtype == "f16") {
        for (size_t i = 0; i < n; ++i) {
            uint16_t b = 0;
            std::memcpy(&b, raw.data() + i * 2, 2u);
            out[i] = f32_from_f16(b);
        }
    } else {
        for (size_t i = 0; i < n; ++i) {
            uint16_t b = 0;
            std::memcpy(&b, raw.data() + i * 2, 2u);
            out[i] = f32_from_bf16(b);
        }
    }
    return true;
}
bool read_dense_row(const strata::exl3load::Exl3Pack& pack, const strata::exl3load::Exl3DenseDesc* d,
                    int64_t row, int64_t cols, std::vector<float>& out, std::string& err) {
    out.clear();
    if (!d || cols <= 0) { err = "invalid dense row descriptor"; return false; }
    const int eb = dtype_bytes(d->dtype);
    if (eb == 0) { err = "unsupported dense row dtype " + d->dtype; return false; }
    if (row < 0 || (uint64_t) row >= d->rows) { err = "dense row out of range"; return false; }
    const uint64_t row_bytes = (uint64_t) cols * (uint64_t) eb;
    if (d->cols > 0 && (uint64_t) cols != d->cols) { err = "dense row cols mismatch"; return false; }
    if (row_bytes > d->blob_bytes || (uint64_t) row * row_bytes > d->blob_bytes - row_bytes) {
        err = "dense row range overflow";
        return false;
    }
    std::vector<uint8_t> raw;
    if (!load_pack_range(pack, d->blob_offset + (uint64_t) row * row_bytes, row_bytes, raw, err)) return false;
    out.resize((size_t) cols);
    if (d->dtype == "F32" || d->dtype == "f32") {
        for (int64_t i = 0; i < cols; ++i) {
            float f = 0.0f;
            std::memcpy(&f, raw.data() + i * 4, 4u);
            out[(size_t) i] = f;
        }
    } else if (d->dtype == "F16" || d->dtype == "f16") {
        for (int64_t i = 0; i < cols; ++i) {
            uint16_t b = 0;
            std::memcpy(&b, raw.data() + i * 2, 2u);
            out[(size_t) i] = f32_from_f16(b);
        }
    } else {
        for (int64_t i = 0; i < cols; ++i) {
            uint16_t b = 0;
            std::memcpy(&b, raw.data() + i * 2, 2u);
            out[(size_t) i] = f32_from_bf16(b);
        }
    }
    return true;
}

// ---- elementwise ops (float32 in both arms) --------------------------------------------------------------------
void rmsnorm(const float* x, const std::vector<float>& w, int64_t T, int64_t H, double eps, std::vector<float>& y) {
    y.assign((size_t) (T * H), 0.0f);
    for (int64_t t = 0; t < T; ++t) {
        const float* xr = x + t * H;
        double ss = 0.0;
        for (int64_t i = 0; i < H; ++i) ss += (double) xr[i] * (double) xr[i];
        const float inv = (float) (1.0 / std::sqrt(ss / (double) H + eps));
        for (int64_t i = 0; i < H; ++i) y[(size_t) (t * H + i)] = xr[i] * inv * w[(size_t) i];
    }
}
void rmsnorm_heads(std::vector<float>& x, const std::vector<float>& w, int64_t T, int64_t heads, int64_t hd,
                   double eps) {
    for (int64_t t = 0; t < T; ++t) {
        for (int64_t h = 0; h < heads; ++h) {
            float* xr = x.data() + (t * heads + h) * hd;
            double ss = 0.0;
            for (int64_t i = 0; i < hd; ++i) ss += (double) xr[i] * (double) xr[i];
            const float inv = (float) (1.0 / std::sqrt(ss / (double) hd + eps));
            for (int64_t i = 0; i < hd; ++i) xr[i] = xr[i] * inv * w[(size_t) i];
        }
    }
}
void apply_rope(std::vector<float>& x, int64_t T, int64_t heads, int64_t hd, double theta, double partial) {
    const int64_t rope_angles = (int64_t) (partial * (double) hd / 2.0);
    const int64_t half = hd / 2;
    std::vector<double> inv_freq((size_t) half, 0.0);
    for (int64_t i = 0; i < rope_angles; ++i)
        inv_freq[(size_t) i] = std::pow(theta, -2.0 * (double) i / (double) hd);
    for (int64_t t = 0; t < T; ++t)
        for (int64_t h = 0; h < heads; ++h) {
            float* v = x.data() + (t * heads + h) * hd;
            for (int64_t i = 0; i < half; ++i) {
                const double ang = (double) t * inv_freq[(size_t) i];
                const double c = std::cos(ang), s = std::sin(ang);
                const double a = v[i], b = v[i + half];
                v[i] = (float) (a * c - b * s);
                v[i + half] = (float) (b * c + a * s);
            }
        }
}
void rope_full_arm(std::vector<float>& x, const Graph& g, int64_t T, int64_t heads, int64_t hd,
                   const std::string& lt) {
    if (lt == "full_attention")
        apply_rope(x, T, heads, hd, g.rope_full_theta, g.rope_full_partial);
    else if (lt == "sliding_attention")
        apply_rope(x, T, heads, hd, g.rope_sliding_theta, g.rope_sliding_partial);
}
float sigmoidf_(float x) { return 1.0f / (1.0f + std::exp(-x)); }
float siluf_(float x) { return x * sigmoidf_(x); }

unsigned parallel_threads() {
    unsigned hc = std::thread::hardware_concurrency();
    if (hc == 0) hc = 4;
    if (hc > 32) hc = 32;
    return hc;
}

template <typename Fn>
void parallel_rows(int64_t n, Fn&& fn) {
    const unsigned nt = (unsigned) std::min<int64_t>((int64_t) parallel_threads(), std::max<int64_t>(1, n));
    if (nt <= 1) {
        for (int64_t j = 0; j < n; ++j) fn(j);
        return;
    }
    std::atomic<int64_t> next{0};
    std::vector<std::thread> th;
    th.reserve(nt);
    for (unsigned t = 0; t < nt; ++t) {
        th.emplace_back([&]() {
            for (;;) {
                const int64_t j = next.fetch_add(1);
                if (j >= n) break;
                fn(j);
            }
        });
    }
    for (auto& x : th) x.join();
}

double now_s() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

// ---- projection dispatch ---------------------------------------------------------------------------------------
struct ProjCtx {
    Lfm3ModelAttach* attach = nullptr;
    Lfm3WiredHosts* wired = nullptr;
    Exl3EngineOps ops;
    HostDenseCtx hctx;
    Exl3DenseHooks hhooks;
    std::string workdir;
    std::vector<std::string> dump_names;
    std::vector<std::string> dumped;
    int64_t matrices = 0, dequant_calls = 0, gemm_calls = 0, scheduled_rows = 0;
    bool count_dumps = true;

    // parallel pre-materialized w16 cache (dequantized ONCE in parallel across pack matrices; replayed
    // bit-identically for every arm/repeat and counted via the normal hooks)
    struct ParityCache {
        std::unordered_map<std::string, std::vector<uint16_t>> w16;
        std::mutex mu;
        int64_t hits = 0;
    };
    ParityCache cache;
    Exl3DenseHooks base_hooks;
    struct HookCtx {
        ParityCache* cache = nullptr;
        Exl3DenseHooks base;
    } hook_ctx;

    bool was_dumped(const std::string& name) const {
        return std::find(dumped.begin(), dumped.end(), name) != dumped.end();
    }
    bool want_dump(const std::string& name) const {
        return count_dumps && std::find(dump_names.begin(), dump_names.end(), name) != dump_names.end() &&
               !was_dumped(name);
    }
};

bool parity_dequant_hook(void* raw, const uint8_t* blob, const DenseDequantLayout& lay, uint16_t* w16,
                         void* stream);

void cpu_gemm_ref(const uint16_t* x, const uint16_t* w, float* y, int64_t T, int64_t N, int64_t K, int64_t* calls) {
    if (calls) ++(*calls);
    parallel_rows(N, [&](int64_t n) {
        for (int64_t t = 0; t < T; ++t) {
            float acc = 0.0f;
            for (int64_t k = 0; k < K; ++k)
                acc += f32_from_f16(x[t * K + k]) * f32_from_f16(w[n * K + k]);
            y[t * N + n] = acc;
        }
    });
}

bool dense_ref_gemm(const float* x, const uint16_t* w16, float* y, int64_t T, int64_t N, int64_t K) {
    parallel_rows(N, [&](int64_t n) {
        for (int64_t t = 0; t < T; ++t) {
            float acc = 0.0f;
            const uint16_t* wr = w16 + n * K;
            for (int64_t k = 0; k < K; ++k)
                acc += x[t * K + k] * f32_from_f16(wr[k]);
            y[t * N + n] = acc;
        }
    });
    return true;
}

bool parity_resolve_hook(void* raw, const char* name, const uint8_t** blob, uint64_t* bytes) {
    auto* hc = static_cast<ProjCtx::HookCtx*>(raw);
    return hc && hc->base.resolve_dense && hc->base.resolve_dense(hc->base.ctx, name, blob, bytes);
}

bool parity_gemm_hook(void* raw, const uint16_t* x, const uint16_t* w, float* y, int64_t T, int64_t N, int64_t K,
                      void* stream) {
    auto* hc = static_cast<ProjCtx::HookCtx*>(raw);
    return hc && hc->base.gemm_f16 && hc->base.gemm_f16(hc->base.ctx, x, w, y, T, N, K, stream);
}

bool parity_dequant_hook(void* raw, const uint8_t* blob, const DenseDequantLayout& lay, uint16_t* w16,
                         void* stream) {
    (void) blob;
    (void) stream;
    auto* hc = static_cast<ProjCtx::HookCtx*>(raw);
    if (!hc || !hc->cache || !w16) return false;
    auto it = hc->cache->w16.find(lay.name);
    if (it == hc->cache->w16.end()) return false;
    const size_t bytes = it->second.size() * sizeof(uint16_t);
    if (bytes != (size_t) lay.matrix.shape.k * (size_t) lay.matrix.shape.n * 2u) return false;
    std::memcpy(w16, it->second.data(), bytes);
    ++hc->cache->hits;
    return true;
}

bool gemm_cb(void* raw, const uint16_t* x, const uint16_t* w, float* y, int64_t T, int64_t N, int64_t K,
             void* stream) {
    (void) stream;
    auto* pc = static_cast<ProjCtx*>(raw);
    if (!pc || !x || !w || !y || T <= 0 || N <= 0 || K <= 0) return false;
    cpu_gemm_ref(x, w, y, T, N, K, nullptr);
    return true;
}

// Runs one EXL3 matrix through the dense-EXL3 seam (arm A, fills w16) and the BF16 reference GEMM (arm B).
bool project_matrix(ProjCtx& pc, int64_t layer, DenseProjectionRole role, const std::string& name, bool use_role_seam,
                    const DenseLayerBinding* binding, const std::vector<float>& xA, const std::vector<float>& xB,
                    int64_t T, int64_t k, int64_t n, std::vector<float>& yA, std::vector<float>& yB,
                    std::string& err) {
    err.clear();
    yA.assign((size_t) (T * n), 0.0f);
    yB.assign((size_t) (T * n), 0.0f);
    std::vector<uint16_t> x16((size_t) (T * k));
    for (int64_t i = 0; i < T * k; ++i) x16[(size_t) i] = f16_from_f32(xA[(size_t) i]);
    std::vector<uint16_t> w16((size_t) (n * k), 0);
    DenseRunStats st;
    const uint8_t* sb = nullptr;
    uint64_t sbn = 0;
    bool sched = false;
    if (use_role_seam) {
        if (!binding) { err = "missing layer binding for " + name; return false; }
        if ((size_t) role >= kDenseProjectionRoles || !binding->present[(size_t) role]) {
            err = "role not present in binding for " + name;
            return false;
        }
        if (pc.wired->dense.scheduled_dense_blob) {
            if (!pc.wired->dense.scheduled_dense_blob(pc.wired->dense.ctx, layer, role, &sb, &sbn)) {
                err = "scheduled blob lookup failed for " + name;
                return false;
            }
        }
        sched = sb != nullptr;
        DenseProjectionRun run;
        run.layer = layer; run.role = role; run.binding = binding; run.rows = T;
        run.x = x16.data(); run.w16 = w16.data(); run.w_capacity_bytes = w16.size() * 2u; run.y = yA.data();
        run.scheduled_blob = sb; run.scheduled_blob_bytes = sb ? sbn : 0;
        if (!dispatch_dense_projection(run, pc.wired->dense, pc.ops, &st, err)) return false;
    } else {
        DenseDequantLayout lay;
        if (!resolve_dense_exl3_matrix_from_pack(pc.attach->pack, name, lay, err)) return false;
        if (lay.matrix.shape.k != k || lay.matrix.shape.n != n) {
            err = "matrix geometry mismatch for " + name;
            return false;
        }
        if (lay.matrix.shape.k > (int64_t) std::numeric_limits<int>::max() ||
            lay.matrix.shape.n > (int64_t) std::numeric_limits<int>::max()) {
            err = "matrix dims overflow int for " + name;
            return false;
        }
        DensePromptRun run;
        run.name = lay.name.c_str();
        run.layout = &lay; run.k = k; run.n = n;
        run.x = x16.data(); run.rows = T;
        run.w16 = w16.data(); run.w_capacity_bytes = w16.size() * 2u;
        run.y = yA.data();
        if (!run_dense_exl3_matrix(run, pc.hhooks, st, &err)) return false;
    }
    if (st.dequant_calls != 1 || st.gemm_calls != 1) {
        err = "dequant-once/GEMM-once counters invalid for " + name +
              " (dequant=" + std::to_string(st.dequant_calls) + ", gemm=" + std::to_string(st.gemm_calls) + ")";
        return false;
    }
    ++pc.matrices;
    pc.dequant_calls += st.dequant_calls;
    pc.gemm_calls += st.gemm_calls;
    if (sched) ++pc.scheduled_rows;
    // arm B: dense reference over the same dequantized w16 (F16->F32 exact) with F32 activations/accumulation.
    dense_ref_gemm(xB.data(), w16.data(), yB.data(), T, n, k);
    if (pc.want_dump(name)) {
        if (!safe_name(name)) { err = "unsafe dump name " + name; return false; }
        const std::string p = pc.workdir + "/" + name + ".w16";
        if (!write_file(p, w16.data(), w16.size() * 2u)) { err = "cannot write w16 dump " + p; return false; }
        pc.dumped.push_back(name);
    }
    return true;
}

// ---- dual arm forward ------------------------------------------------------------------------------------------
struct ForwardOut {
    std::vector<float> logitsA, logitsB, hiddenA;
    int64_t matrices = 0, dequant_calls = 0, gemm_calls = 0, scheduled_rows = 0;
};

bool forward_dual(ProjCtx& pc, const Graph& g, ForwardOut& out, std::string& err) {
    err.clear();
    out = ForwardOut{};
    pc.matrices = pc.dequant_calls = pc.gemm_calls = pc.scheduled_rows = 0;
    pc.hctx.cache.clear();
    const auto& pack = pc.attach->pack;
    const auto& cfg = pc.attach->config;
    const int64_t T = (int64_t) g.prompt.size();
    const int64_t H = cfg.hidden_size, F = cfg.intermediate_size, V = cfg.vocab_size;
    const int64_t NH = cfg.num_attention_heads, NKV = cfg.num_key_value_heads, HD = cfg.head_dim;
    if (g.hidden != H || g.vocab != V || g.n_layers != cfg.num_hidden_layers) {
        err = "graph manifest dims do not match pack config";
        return false;
    }
    if (std::fabs(g.eps - cfg.norm_eps) > 1e-15) { err = "graph eps does not match pack config norm_eps"; return false; }
    if (g.layer_types != cfg.layer_types) { err = "graph layer_types do not match pack config"; return false; }
    const auto* emb = find_dense(pack, "model.embed_tokens.weight");
    if (!emb) { err = "missing dense model.embed_tokens.weight"; return false; }
    std::vector<float> hA((size_t) (T * H)), hB((size_t) (T * H));
    for (int64_t t = 0; t < T; ++t) {
        std::vector<float> row;
        if (!read_dense_row(pack, emb, g.prompt[(size_t) t], H, row, err)) return false;
        if ((int64_t) row.size() != H) { err = "embedding row width mismatch"; return false; }
        std::memcpy(hA.data() + t * H, row.data(), (size_t) H * sizeof(float));
        std::memcpy(hB.data() + t * H, row.data(), (size_t) H * sizeof(float));
    }
    std::vector<float> post_normA, post_normB;
    const auto& weight_cache = pc;
    (void) weight_cache;
    for (int64_t il = 0; il < g.n_layers; ++il) {
        const std::string lt = g.layer_types[(size_t) il];
        const std::string pfx = "model.layers." + std::to_string(il) + ".";
        std::vector<float> wop, wpost_op, wffn, wpost_ffn;
        if (!read_dense_float(pack, pfx + "operator_norm.weight", wop, err) ||
            !read_dense_float(pack, pfx + "post_operator_norm.weight", wpost_op, err) ||
            !read_dense_float(pack, pfx + "ffn_norm.weight", wffn, err) ||
            !read_dense_float(pack, pfx + "post_ffn_norm.weight", wpost_ffn, err)) return false;
        if ((int64_t) wop.size() != H || (int64_t) wpost_op.size() != H || (int64_t) wffn.size() != H ||
            (int64_t) wpost_ffn.size() != H) { err = "norm weight size mismatch layer " + std::to_string(il); return false; }
        const DenseLayerBinding* b = nullptr;
        bool is_exl3 = false;
        std::string e2;
        if (!resolve_dense_prefill_layer(pc.wired->dense, il, &b, &is_exl3, e2) || !is_exl3 || !b) {
            err = "layer " + std::to_string(il) + " dense host binding missing: " + e2;
            return false;
        }
        // --- operator mixing sublayer (conv or attention) ---
        std::vector<float> nA, nB;
        rmsnorm(hA.data(), wop, T, H, g.eps, nA);
        rmsnorm(hB.data(), wop, T, H, g.eps, nB);
        std::vector<float> opA, opB;
        if (lt == "conv") {
            std::vector<float> inA, inB;
            if (!project_matrix(pc, il, DenseProjectionRole::MlpGate, pfx + "conv.in_proj", false, b, nA, nB, T, H,
                                3 * H, inA, inB, err)) return false;
            std::vector<float> cw;
            if (!read_dense_float(pack, pfx + "conv.conv.weight", cw, err)) return false;
            const int64_t taps = g.conv_l_cache;
            if ((int64_t) cw.size() != H * taps) { err = "conv weight size mismatch layer " + std::to_string(il); return false; }
            std::vector<float> convInA((size_t) (T * H)), convInB((size_t) (T * H));
            for (int64_t t = 0; t < T; ++t)
                for (int64_t i = 0; i < H; ++i) {
                    const size_t bi = (size_t) (t * 3 * H + i);
                    const size_t xi = (size_t) (t * 3 * H + 2 * H + i);
                    convInA[(size_t) (t * H + i)] = inA[bi] * inA[xi];
                    convInB[(size_t) (t * H + i)] = inB[bi] * inB[xi];
                }
            std::vector<float> tA((size_t) (T * H), 0.0f), tB((size_t) (T * H), 0.0f);
            for (int64_t t = 0; t < T; ++t)
                for (int64_t j = 0; j < H; ++j) {
                    double accA = 0.0, accB = 0.0;
                    for (int64_t tap = 0; tap < taps; ++tap) {
                        const int64_t src = t - (taps - 1 - tap);
                        if (src < 0) continue;
                        const float wv = cw[(size_t) (j * taps + tap)];
                        accA += (double) wv * convInA[(size_t) (src * H + j)];
                        accB += (double) wv * convInB[(size_t) (src * H + j)];
                    }
                    const size_t bi = (size_t) (t * 3 * H + H + j);
                    tA[(size_t) (t * H + j)] = inA[bi] * (float) accA;
                    tB[(size_t) (t * H + j)] = inB[bi] * (float) accB;
                }
            if (!project_matrix(pc, il, DenseProjectionRole::MlpGate, pfx + "conv.out_proj", false, b, tA, tB, T, H,
                                H, opA, opB, err)) return false;
        } else {
            const int64_t Q = NH * HD, KV = NKV * HD;
            std::vector<float> qA, qB, kA, kB, vA, vB, gA, gB;
            if (!project_matrix(pc, il, DenseProjectionRole::AttnQ, pfx + "self_attn.q_proj", true, b, nA, nB, T, H,
                                Q, qA, qB, err)) return false;
            if (!project_matrix(pc, il, DenseProjectionRole::AttnK, pfx + "self_attn.k_proj", true, b, nA, nB, T, H,
                                KV, kA, kB, err)) return false;
            if (!project_matrix(pc, il, DenseProjectionRole::AttnV, pfx + "self_attn.v_proj", true, b, nA, nB, T, H,
                                KV, vA, vB, err)) return false;
            std::vector<float> wg;
            if (!read_dense_float(pack, pfx + "self_attn.gate_proj.weight", wg, err)) return false;
            if ((int64_t) wg.size() != NH * H) { err = "attn gate_proj weight size mismatch"; return false; }
            gA.assign((size_t) (T * NH), 0.0f); gB.assign((size_t) (T * NH), 0.0f);
            for (int64_t t = 0; t < T; ++t)
                for (int64_t h = 0; h < NH; ++h) {
                    float acc = 0.0f;
                    for (int64_t i = 0; i < H; ++i) acc += nA[(size_t) (t * H + i)] * wg[(size_t) (h * H + i)];
                    gA[(size_t) (t * NH + h)] = acc;
                    float accB = 0.0f;
                    for (int64_t i = 0; i < H; ++i) accB += nB[(size_t) (t * H + i)] * wg[(size_t) (h * H + i)];
                    gB[(size_t) (t * NH + h)] = accB;
                }
            std::vector<float> wqn, wkn;
            if (!read_dense_float(pack, pfx + "self_attn.q_norm.weight", wqn, err) ||
                !read_dense_float(pack, pfx + "self_attn.k_norm.weight", wkn, err)) return false;
            if ((int64_t) wqn.size() != HD || (int64_t) wkn.size() != HD) { err = "q/k norm weight size mismatch"; return false; }
            rmsnorm_heads(qA, wqn, T, NH, HD, g.eps); rmsnorm_heads(qB, wqn, T, NH, HD, g.eps);
            rmsnorm_heads(kA, wkn, T, NKV, HD, g.eps); rmsnorm_heads(kB, wkn, T, NKV, HD, g.eps);
            rope_full_arm(qA, g, T, NH, HD, lt); rope_full_arm(qB, g, T, NH, HD, lt);
            rope_full_arm(kA, g, T, NKV, HD, lt); rope_full_arm(kB, g, T, NKV, HD, lt);
            const float sm_scale = 1.0f / std::sqrt((float) HD);
            const int64_t window = g.sliding_window - 1;   // window includes the query (HF semantics)
            const int64_t group = NH / NKV;
            std::vector<float> attA((size_t) (T * Q), 0.0f), attB((size_t) (T * Q), 0.0f);
            for (int64_t t = 0; t < T; ++t) {
                for (int64_t hq = 0; hq < NH; ++hq) {
                    const int64_t hkv = hq / group;
                    std::vector<double> sA((size_t) (t + 1)), sB((size_t) (t + 1));
                    double mxA = -std::numeric_limits<double>::infinity();
                    double mxB = -std::numeric_limits<double>::infinity();
                    for (int64_t j = 0; j <= t; ++j) {
                        if (lt == "sliding_attention" && t - j > window) { sA[(size_t) j] = sB[(size_t) j] = -std::numeric_limits<double>::infinity(); continue; }
                        double dA = 0.0, dB = 0.0;
                        for (int64_t d = 0; d < HD; ++d) {
                            const float qa = qA[(size_t) ((t * NH + hq) * HD + d)];
                            const float qb = qB[(size_t) ((t * NH + hq) * HD + d)];
                            const float ka = kA[(size_t) ((j * NKV + hkv) * HD + d)];
                            const float kb = kB[(size_t) ((j * NKV + hkv) * HD + d)];
                            dA += (double) qa * ka;
                            dB += (double) qb * kb;
                        }
                        sA[(size_t) j] = dA * (double) sm_scale;
                        sB[(size_t) j] = dB * (double) sm_scale;
                        if (sA[(size_t) j] > mxA) mxA = sA[(size_t) j];
                        if (sB[(size_t) j] > mxB) mxB = sB[(size_t) j];
                    }
                    double sumA = 0.0, sumB = 0.0;
                    for (int64_t j = 0; j <= t; ++j) {
                        sA[(size_t) j] = std::isfinite(sA[(size_t) j]) ? std::exp(sA[(size_t) j] - mxA) : 0.0;
                        sB[(size_t) j] = std::isfinite(sB[(size_t) j]) ? std::exp(sB[(size_t) j] - mxB) : 0.0;
                        sumA += sA[(size_t) j]; sumB += sB[(size_t) j];
                    }
                    for (int64_t d = 0; d < HD; ++d) {
                        double oa = 0.0, ob = 0.0;
                        for (int64_t j = 0; j <= t; ++j) {
                            const double pa = sA[(size_t) j] / sumA, pb = sB[(size_t) j] / sumB;
                            oa += pa * (double) vA[(size_t) ((j * NKV + hkv) * HD + d)];
                            ob += pb * (double) vB[(size_t) ((j * NKV + hkv) * HD + d)];
                        }
                        const float ga = sigmoidf_(gA[(size_t) (t * NH + hq)]);
                        const float gb = sigmoidf_(gB[(size_t) (t * NH + hq)]);
                        attA[(size_t) ((t * NH + hq) * HD + d)] = (float) oa * ga;
                        attB[(size_t) ((t * NH + hq) * HD + d)] = (float) ob * gb;
                    }
                }
            }
            if (!project_matrix(pc, il, DenseProjectionRole::AttnO, pfx + "self_attn.o_proj", true, b, attA, attB, T,
                                Q, H, opA, opB, err)) return false;
        }
        // sandwich post-operator norm added to residual
        std::vector<float> pA, pB;
        rmsnorm(opA.data(), wpost_op, T, H, g.eps, pA);
        rmsnorm(opB.data(), wpost_op, T, H, g.eps, pB);
        for (int64_t i = 0; i < T * H; ++i) { hA[(size_t) i] += pA[(size_t) i]; hB[(size_t) i] += pB[(size_t) i]; }
        // --- MLP sublayer ---
        std::vector<float> fA, fB;
        rmsnorm(hA.data(), wffn, T, H, g.eps, fA);
        rmsnorm(hB.data(), wffn, T, H, g.eps, fB);
        std::vector<float> gaA, gaB, upA, upB;
        if (!project_matrix(pc, il, DenseProjectionRole::MlpGate, pfx + "feed_forward.w1", true, b, fA, fB, T, H, F,
                            gaA, gaB, err)) return false;
        if (!project_matrix(pc, il, DenseProjectionRole::MlpUp, pfx + "feed_forward.w3", true, b, fA, fB, T, H, F,
                            upA, upB, err)) return false;
        std::vector<float> actA((size_t) (T * F)), actB((size_t) (T * F));
        for (int64_t i = 0; i < T * F; ++i) {
            actA[(size_t) i] = f32_from_f16(f16_from_f32(siluf_(gaA[(size_t) i]) * upA[(size_t) i]));
            actB[(size_t) i] = siluf_(gaB[(size_t) i]) * upB[(size_t) i];
        }
        std::vector<float> dnA, dnB;
        if (!project_matrix(pc, il, DenseProjectionRole::MlpDown, pfx + "feed_forward.w2", true, b, actA, actB, T, F,
                            H, dnA, dnB, err)) return false;
        std::vector<float> qA2, qB2;
        rmsnorm(dnA.data(), wpost_ffn, T, H, g.eps, qA2);
        rmsnorm(dnB.data(), wpost_ffn, T, H, g.eps, qB2);
        for (int64_t i = 0; i < T * H; ++i) { hA[(size_t) i] += qA2[(size_t) i]; hB[(size_t) i] += qB2[(size_t) i]; }
    }
    std::vector<float> wen;
    if (!read_dense_float(pack, "model.embedding_norm.weight", wen, err)) return false;
    if ((int64_t) wen.size() != H) { err = "embedding_norm weight size mismatch"; return false; }
    std::vector<float> hnA, hnB;
    rmsnorm(hA.data(), wen, T, H, g.eps, hnA);
    rmsnorm(hB.data(), wen, T, H, g.eps, hnB);
    out.hiddenA = hnA;
    if (!project_matrix(pc, -1, DenseProjectionRole::MlpGate, "lm_head", false, nullptr, hnA, hnB, T, H, V,
                        out.logitsA, out.logitsB, err)) return false;
    out.matrices = pc.matrices;
    out.dequant_calls = pc.dequant_calls;
    out.gemm_calls = pc.gemm_calls;
    out.scheduled_rows = pc.scheduled_rows;
    return true;
}

std::vector<int64_t> argmax_rows(const std::vector<float>& logits, int64_t T, int64_t V) {
    std::vector<int64_t> ids((size_t) T, -1);
    for (int64_t t = 0; t < T; ++t) {
        int64_t best = 0;
        float bv = logits[(size_t) (t * V)];
        for (int64_t v = 1; v < V; ++v) {
            const float x = logits[(size_t) (t * V + v)];
            if (x > bv) { bv = x; best = v; }
        }
        ids[(size_t) t] = best;
    }
    return ids;
}
bool tokens_equal(const std::vector<int64_t>& a, const std::vector<int64_t>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i)
        if (a[i] != b[i]) return false;
    return true;
}

}   // namespace

int main(int argc, char** argv) {
    std::string pack_path, graph_path, workdir, receipt_path;
    std::vector<std::string> dump_names;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--pack" && i + 1 < argc) pack_path = argv[++i];
        else if (a == "--graph" && i + 1 < argc) graph_path = argv[++i];
        else if (a == "--workdir" && i + 1 < argc) workdir = argv[++i];
        else if (a == "--receipt" && i + 1 < argc) receipt_path = argv[++i];
        else if (a == "--dump" && i + 1 < argc) dump_names.push_back(argv[++i]);
        else {
            std::fprintf(stderr, "usage: %s --pack PACK --graph GRAPH --workdir DIR --receipt JSON [--dump NAME]...\n",
                         argv[0]);
            return 2;
        }
    }
    if (pack_path.empty() || graph_path.empty() || workdir.empty() || receipt_path.empty()) {
        std::fprintf(stderr, "probe: required args missing\n");
        return 2;
    }

    Graph graph;
    std::string err;
    check(parse_graph(graph_path, graph, err), "parse graph manifest [" + err + "]");

    Lfm3ModelAttach attach;
    Lfm3AttachOptions opts;
#ifdef STRATA_NEGCTL_EXL3_LFM3_REALPREFILL_SKIP_SCHEDULED
    opts.stage_scheduled_blobs = false;
#else
    opts.stage_scheduled_blobs = true;
#endif
    opts.max_scheduled_matrices = 4;
    opts.max_scheduled_bytes = 16ull << 20;
    const bool loaded = load_lfm3_model_attach(pack_path, attach, err, opts);
    check(loaded, "load_lfm3_model_attach pack [" + err + "]");
    check(loaded && model_type_ok(attach.config.model_type), "pack config model_type is lfm3");
    check(loaded && layer_type_valid("conv") && layer_type_valid("full_attention") &&
              layer_type_valid("sliding_attention"), "layer types conv/full/sliding accepted");
    check(!layer_type_valid("bogus_layer_type"), "invalid layer_type refused");
    check(!logits_finite_ok({1.0f, std::numeric_limits<float>::quiet_NaN()}), "NaN logits refused by finite check");
    Lfm3WiredHosts wired;
    check(loaded && wire_lfm3_model_attach(&attach, wired, err), "wire_lfm3_model_attach [" + err + "]");
    check(loaded && wired.has_dense, "dense host wired");
    check(!wired.has_expert, "dense LFM3 W1 pack has no expert host");
    check(attach.scheduled_matrices > 0 && attach.scheduled_bytes > 0, "bounded scheduled blobs staged");
    check(!model_type_ok("qwen3"), "non-lfm3 model_type refused");
    if (g_fails > 0) {
        std::printf("exl3_lfm3_realprefill_probe: early fail checks=%d failed=%d first=%s\n", g_checks, g_fails,
                    g_first_fail.c_str());
        return 1;
    }

    ProjCtx pc;
    pc.attach = &attach;
    pc.wired = &wired;
    pc.hctx.pack = &attach.pack;
    pc.hhooks = make_host_dense_hooks(&pc.hctx);
    pc.base_hooks = pc.hhooks;
    pc.hook_ctx.cache = &pc.cache;
    pc.hook_ctx.base = pc.hhooks;
    pc.hhooks.ctx = &pc.hook_ctx;
    pc.hhooks.resolve_dense = &parity_resolve_hook;
    pc.hhooks.dequant_dense_f16 = &parity_dequant_hook;
    pc.hhooks.gemm_f16 = &parity_gemm_hook;
    attach.dense_loader.dequant_hook = &parity_dequant_hook;
    attach.dense_loader.dequant_ctx = &pc.hook_ctx;
    pc.ops.ctx = &pc;
    pc.ops.gemm_f16 = &gemm_cb;
    pc.workdir = workdir;
    pc.dump_names = dump_names;

    // parallel host-side setup: pre-dequantize every pack matrix w16 ONCE across up to 32 threads;
    // forward arms/repeats replay the cached bits (bit-identical, paid once).
    const unsigned pth = parallel_threads();
    const double t_setup_start = now_s();
    double setup_s = 0.0;
    if (loaded && wired.has_dense) {
        std::vector<std::pair<std::string, DenseDequantLayout>> jobs;
        for (const auto& desc : attach.pack.matrices) {
            DenseDequantLayout lay;
            std::string e;
            if (!resolve_dense_exl3_matrix_from_pack(attach.pack, desc.name, lay, e)) {
                check(false, "cache resolve " + desc.name + " [" + e + "]");
                continue;
            }
            jobs.emplace_back(desc.name, lay);
        }
        std::atomic<size_t> next{0};
        std::mutex emu;
        std::string first_err;
        std::atomic<int> okflag{1};
        auto worker = [&]() {
            for (;;) {
                const size_t i = next.fetch_add(1);
                if (i >= jobs.size()) break;
                const auto& lay = jobs[i].second;
                const size_t elems = (size_t) lay.matrix.shape.k * (size_t) lay.matrix.shape.n;
                std::vector<uint8_t> blob;
                std::string e;
                if (!load_pack_range(attach.pack, lay.blob_offset, lay.blob_bytes, blob, e)) {
                    std::lock_guard<std::mutex> lk(emu);
                    if (okflag.load() == 1) first_err = "read " + jobs[i].first + " [" + e + "]";
                    okflag = 0;
                    continue;
                }
                std::vector<uint16_t> w16(elems);
                if (!dequant_dense_exl3_matrix_cpu(blob.data(), blob.size(), lay, w16.data(), e)) {
                    std::lock_guard<std::mutex> lk(emu);
                    if (okflag.load() == 1) first_err = "dequant " + jobs[i].first + " [" + e + "]";
                    okflag = 0;
                    continue;
                }
                std::lock_guard<std::mutex> lk(pc.cache.mu);
                pc.cache.w16.emplace(jobs[i].first, std::move(w16));
            }
        };
        const unsigned nt =
            (unsigned) std::min<size_t>((size_t) pth, std::max<size_t>(1, jobs.size()));
        std::vector<std::thread> th;
        for (unsigned t = 1; t < nt; ++t) th.emplace_back(worker);
        worker();
        for (auto& x : th) x.join();
        check(okflag.load() == 1, "parallel w16 pre-materialize [" + first_err + "]");
    }
    setup_s = now_s() - t_setup_start;
    check(setup_s > 0.0 && std::isfinite(setup_s), "parallel setup_s finite positive");

    ForwardOut run0, run1;
    bool ok0 = false, ok1 = false;
    if (loaded && wired.has_dense) {
        ok0 = forward_dual(pc, graph, run0, err);
        check(ok0, "dual-arm fixed-prompt LFM3 prefill run0 [" + err + "]");
        pc.count_dumps = false;
        ok1 = forward_dual(pc, graph, run1, err);
        check(ok1, "dual-arm fixed-prompt LFM3 prefill run1 (repeat) [" + err + "]");
    }
    const int64_t T = (int64_t) graph.prompt.size();
    const int64_t V = attach.config.vocab_size;
    bool repeat_bitwise = false, finiteA = false, finiteB = false, token_parity = false;
    std::vector<int64_t> tokA, tokB, tokA1;
    if (ok0 && ok1) {
        repeat_bitwise = run0.logitsA.size() == run1.logitsA.size() &&
                         std::memcmp(run0.logitsA.data(), run1.logitsA.data(), run0.logitsA.size() * sizeof(float)) == 0 &&
                         std::memcmp(run0.logitsB.data(), run1.logitsB.data(), run0.logitsB.size() * sizeof(float)) == 0;
        check(repeat_bitwise, "repeat run logits bit-identical (both arms)");
        finiteA = logits_finite_ok(run0.logitsA);
        finiteB = logits_finite_ok(run0.logitsB);
        check(finiteA, "dense-EXL3 logits finite");
        check(finiteB, "dense/BF16 reference logits finite");
        tokA = argmax_rows(run0.logitsA, T, V);
        tokB = argmax_rows(run0.logitsB, T, V);
        tokA1 = argmax_rows(run1.logitsA, T, V);
        token_parity = tokens_equal(tokA, tokB);
        check(tokens_equal(tokA, tokA1), "repeat argmax tokens identical");
        check(run0.matrices > 0 && run0.dequant_calls == run0.matrices && run0.gemm_calls == run0.matrices,
              "dequant-once + one GEMM per matrix");
#ifdef STRATA_NEGCTL_EXL3_LFM3_REALPREFILL_SKIP_SCHEDULED
        check(false, "scheduled rows required (negctl skips scheduled)");
#else
        check(run0.scheduled_rows > 0 && run0.scheduled_rows <= (int64_t) attach.scheduled_matrices,
              "scheduled dense blobs used for staged matrices");
#endif
        const std::string fA = workdir + "/logits_exl3.f32", fB = workdir + "/logits_bf16.f32";
        const std::string fR = workdir + "/logits_exl3_repeat.f32", fH = workdir + "/hidden_final_exl3.f32";
        check(write_file(fA, run0.logitsA.data(), run0.logitsA.size() * sizeof(float)) &&
                  write_file(fB, run0.logitsB.data(), run0.logitsB.size() * sizeof(float)) &&
                  write_file(fR, run1.logitsA.data(), run1.logitsA.size() * sizeof(float)) &&
                  write_file(fH, run0.hiddenA.data(), run0.hiddenA.size() * sizeof(float)),
              "write logits/hidden evidence files");
    }

    // ---- runtime fail-closed negctls ---------------------------------------------------------------------------
    std::vector<std::pair<std::string, bool>> negs;
    auto neg = [&](const std::string& name, bool refused) {
        negs.emplace_back(name, refused);
        check(refused, "negctl " + name + " refused fail-closed");
    };
    {
        Lfm3ModelAttach bad;
        std::string e;
        neg("missing_pack", !load_lfm3_model_attach(workdir + "/missing.exl3pack", bad, e));
        {
            std::ifstream f(pack_path, std::ios::binary | std::ios::ate);
            const std::streamoff sz = f.tellg();
            std::string raw;
            if (sz > 0) { raw.resize((size_t) (sz / 2)); f.seekg(0); f.read(&raw[0], (std::streamsize) raw.size()); }
            const std::string trunc = workdir + "/trunc_probe.exl3pack";
            write_file(trunc, raw.data(), raw.size());
            neg("truncated_pack", !load_lfm3_model_attach(trunc, bad, e));
        }
        Graph g2 = graph;
        if (!g2.prompt.empty()) g2.prompt[0] = g2.vocab;
        {
            const std::string gp = workdir + "/graph_bad_prompt.tsv";
            std::ofstream gf(gp);
            gf << "prompt";
            for (int64_t id : g2.prompt) gf << " " << id;
            gf << "\nn_layers " << g2.n_layers << "\nhidden_size " << g2.hidden << "\nvocab_size " << g2.vocab
               << "\neps " << g2.eps << "\nconv_l_cache " << g2.conv_l_cache << "\nsliding_window " << g2.sliding_window
               << "\nlayer_types";
            for (const auto& t : g2.layer_types) gf << " " << t;
            gf << "\nrope_full_theta " << g2.rope_full_theta << "\nrope_full_partial " << g2.rope_full_partial
               << "\nrope_sliding_theta " << g2.rope_sliding_theta << "\nrope_sliding_partial " << g2.rope_sliding_partial
               << "\n";
            Graph g3;
            neg("bad_prompt_token", !parse_graph(gp, g3, e));
        }
        {
            Graph g3;
            neg("missing_graph_file", !parse_graph(workdir + "/no_such_graph.tsv", g3, e));
            const std::string gp = workdir + "/graph_bad_eps.tsv";
            std::ofstream gf(gp);
            gf << "prompt 0\nn_layers 1\nhidden_size 128\nvocab_size 128\neps -1\nconv_l_cache 7\n"
                  "sliding_window 256\nlayer_types conv\nrope_full_theta 1e6\nrope_full_partial 0.5\n"
                  "rope_sliding_theta 1e4\nrope_sliding_partial 1.0\n";
            neg("bad_eps", !parse_graph(gp, g3, e));
            const std::string gl = workdir + "/graph_bad_layers.tsv";
            std::ofstream glf(gl);
            glf << "prompt 0\nn_layers 2\nhidden_size 128\nvocab_size 128\neps 1e-5\nconv_l_cache 7\n"
                   "sliding_window 256\nlayer_types conv\nrope_full_theta 1e6\nrope_full_partial 0.5\n"
                   "rope_sliding_theta 1e4\nrope_sliding_partial 1.0\n";
            neg("layer_types_mismatch", !parse_graph(gl, g3, e));
        }
        neg("missing_dense_tensor", !find_dense(attach.pack, "__missing_dense__"));
        DenseDequantLayout lay;
        neg("missing_matrix", !resolve_dense_exl3_matrix_from_pack(attach.pack, "__missing_matrix__", lay, e));
        neg("non_finite_rejected", !logits_finite_ok({0.0f, std::numeric_limits<float>::infinity()}));
        neg("token_parity_mismatch", !tokens_equal({0, 1, 2}, {0, 1, 3}));
        // short scheduled blob refused at dispatch
        bool short_refused = false;
        if (!attach.dense_loader.staged.empty()) {
            const auto& staged = attach.dense_loader.staged[0];
            const DenseLayerBinding* b = nullptr;
            bool isx = false;
            std::string e2;
            if (resolve_dense_prefill_layer(wired.dense, staged.layer, &b, &isx, e2) && b) {
                const DenseDequantLayout& l2 = b->layouts[(size_t) staged.role];
                if (l2.blob_bytes > 1) {
                    std::vector<uint8_t> sb((size_t) (l2.blob_bytes - 1), 0);
                    std::vector<uint16_t> xx((size_t) l2.matrix.shape.k, 0x3C00u);
                    std::vector<uint16_t> ww((size_t) (l2.matrix.shape.k * l2.matrix.shape.n), 0);
                    std::vector<float> yy((size_t) l2.matrix.shape.n, 0.0f);
                    DenseProjectionRun run;
                    run.layer = staged.layer; run.role = staged.role; run.binding = b; run.rows = 1;
                    run.x = xx.data(); run.w16 = ww.data(); run.w_capacity_bytes = ww.size() * 2u; run.y = yy.data();
                    run.scheduled_blob = sb.data(); run.scheduled_blob_bytes = sb.size();
                    DenseRunStats st;
                    std::string e3;
                    short_refused = !dispatch_dense_projection(run, wired.dense, pc.ops, &st, e3);
                }
            }
        }
        neg("short_scheduled_blob", short_refused);
        // missing hooks refused
        {
            Exl3DensePrefillHost badhost = wired.dense;
            badhost.resolve_dense = nullptr;
            neg("missing_hooks", !validate_dense_prefill_host(badhost, e));
        }
        // geometry / null activation refusal at dispatch
        {
            const DenseLayerBinding* b = nullptr;
            bool isx = false;
            std::string e2;
            bool refused = false;
            if (resolve_dense_prefill_layer(wired.dense, 0, &b, &isx, e2) && b) {
                DenseProjectionRun run;
                run.layer = 0; run.role = DenseProjectionRole::AttnQ; run.binding = b; run.rows = 1;
                run.x = nullptr; run.w16 = nullptr; run.w_capacity_bytes = 0; run.y = nullptr;
                DenseRunStats st; std::string e3;
                refused = !dispatch_dense_projection(run, wired.dense, pc.ops, &st, e3);
            }
            neg("null_activation_or_geometry", refused);
        }
    }
    bool neg_ok = true;
    for (const auto& kv : negs) neg_ok = neg_ok && kv.second;

    const bool ok = g_fails == 0 && ok0 && ok1 && repeat_bitwise && finiteA && finiteB && neg_ok;
    if (!receipt_path.empty()) {
        std::ofstream r(receipt_path);
        if (r) {
            auto jarr = [&](const std::vector<int64_t>& v) {
                std::ostringstream ss;
                ss << "[";
                for (size_t i = 0; i < v.size(); ++i) ss << (i ? ", " : "") << v[i];
                ss << "]";
                return ss.str();
            };
            r << "{\n \"kind\": \"exl3_lfm3_realprefill_probe\",\n \"ok\": " << (ok ? "true" : "false")
              << ",\n \"setup_s\": " << setup_s << ",\n \"threads\": " << pth
              << ",\n \"checks\": " << g_checks << ",\n \"failed\": " << g_fails
              << ",\n \"error\": \"" << json_escape(g_first_fail) << "\""
              << ",\n \"prompt_ids\": " << jarr(graph.prompt)
              << ",\n \"n_layers\": " << graph.n_layers
              << ",\n \"hidden_size\": " << graph.hidden
              << ",\n \"vocab_size\": " << graph.vocab
              << ",\n \"matrices\": " << run0.matrices
              << ",\n \"dequant_calls\": " << run0.dequant_calls
              << ",\n \"gemm_calls\": " << run0.gemm_calls
              << ",\n \"scheduled_rows\": " << run0.scheduled_rows
              << ",\n \"scheduled_matrices\": " << attach.scheduled_matrices
              << ",\n \"scheduled_bytes\": " << attach.scheduled_bytes
              << ",\n \"tokens_exl3\": " << jarr(tokA)
              << ",\n \"tokens_bf16\": " << jarr(tokB)
              << ",\n \"token_parity\": " << (token_parity ? "true" : "false")
              << ",\n \"repeat_bitwise\": " << (repeat_bitwise ? "true" : "false")
              << ",\n \"finite_exl3\": " << (finiteA ? "true" : "false")
              << ",\n \"finite_bf16\": " << (finiteB ? "true" : "false")
              << ",\n \"logits_exl3_file\": \"" << json_escape(workdir + "/logits_exl3.f32") << "\""
              << ",\n \"logits_bf16_file\": \"" << json_escape(workdir + "/logits_bf16.f32") << "\""
              << ",\n \"logits_repeat_file\": \"" << json_escape(workdir + "/logits_exl3_repeat.f32") << "\""
              << ",\n \"hidden_final_file\": \"" << json_escape(workdir + "/hidden_final_exl3.f32") << "\""
              << ",\n \"dump\": [";
            for (size_t i = 0; i < pc.dumped.size(); ++i)
                r << (i ? ", " : "") << "{\"name\": \"" << json_escape(pc.dumped[i]) << "\", \"w16_file\": \""
                  << json_escape(workdir + "/" + pc.dumped[i] + ".w16") << "\"}";
            r << "],\n \"negctls\": {\"ok\": " << (neg_ok ? "true" : "false") << ", \"cases\": [";
            for (size_t i = 0; i < negs.size(); ++i)
                r << (i ? ", " : "") << "{\"name\": \"" << json_escape(negs[i].first) << "\", \"ok\": "
                  << (negs[i].second ? "true" : "false") << "}";
            r << "]}\n}\n";
        }
    }
    std::printf("exl3_lfm3_realprefill_probe: ok=%d checks=%d failed=%d matrices=%lld deq=%lld gemm=%lld "
                "sched=%lld token_parity=%d repeat=%d setup_s=%.4f threads=%u\n", ok ? 1 : 0, g_checks, g_fails,
                (long long) run0.matrices, (long long) run0.dequant_calls, (long long) run0.gemm_calls,
                (long long) run0.scheduled_rows, token_parity ? 1 : 0, repeat_bitwise ? 1 : 0, setup_s, pth);
    return ok ? 0 : 1;
}
