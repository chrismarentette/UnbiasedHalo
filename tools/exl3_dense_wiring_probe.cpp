// tools/exl3_dense_wiring_probe.cpp - bounded host probe for the dense non-expert EXL3 projection wiring seam
// (card 40a95b).  Loads a canonical UHX3PACK, resolves one layer's dense projection bindings (attention q/k/v/o
// and/or MLP gate/up/down) via the production wiring seam, dispatches the smallest present matrix through
// resolve -> dequantize-once -> host FP16 GEMM contract, and compares bit-for-bit against a direct reference
// dequant+GEMM.  No GPU, no downloads; writes a JSON receipt and exits non-zero on any failed check.
#include "strata/exl3_loader.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/prefill/exl3_dense_wiring.hpp"

#include <algorithm>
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

int g_checks = 0, g_fails = 0;
std::string g_fail_first;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_fails;
        if (g_fail_first.empty()) g_fail_first = what;
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}

bool read_range(const std::string& path, uint64_t off, uint64_t bytes, std::vector<uint8_t>& out, std::string& err) {
    out.clear();
    std::ifstream f(path, std::ios::binary);
    if (!f) { err = "cannot open " + path; return false; }
    f.seekg(0, std::ios::end);
    const std::streamoff end = f.tellg();
    if (end < 0 || off > (uint64_t) end || bytes > (uint64_t) end - off) { err = "range past EOF"; return false; }
    out.resize((size_t) bytes);
    if (bytes == 0) return true;
    f.seekg((std::streamoff) off, std::ios::beg);
    f.read(reinterpret_cast<char*>(out.data()), (std::streamsize) bytes);
    if (!f || (uint64_t) f.gcount() != bytes) { out.clear(); err = "short read"; return false; }
    return true;
}

struct ProbeCtx {
    const strata::exl3load::Exl3Pack* pack = nullptr;
    int64_t layer = -1;
    std::vector<uint8_t> blob;
    std::string blob_name;
    int64_t resolve_calls = 0, dequant_calls = 0, gemm_calls = 0;
    int64_t last_T = 0, last_N = 0, last_K = 0;
};

bool probe_resolve(void* raw, const char* name, const uint8_t** blob, uint64_t* bytes) {
    auto* c = static_cast<ProbeCtx*>(raw);
    if (!c || !c->pack || !name || !blob || !bytes) return false;
    ++c->resolve_calls;
    DenseDequantLayout lay;
    std::string err;
    if (!resolve_dense_exl3_matrix_from_pack(*c->pack, name, lay, err)) return false;
    if (c->blob_name != name) {
        if (!read_range(c->pack->pack_path, lay.blob_offset, lay.blob_bytes, c->blob, err)) return false;
        c->blob_name = name;
    }
    *blob = c->blob.data();
    *bytes = c->blob.size();
    return true;
}

bool probe_dequant(void* raw, const uint8_t* blob, const DenseDequantLayout& lay, uint16_t* w16, void*) {
    auto* c = static_cast<ProbeCtx*>(raw);
    if (!c || !blob || !w16) return false;
    ++c->dequant_calls;
    std::string err;
    return dequant_dense_exl3_matrix_cpu(blob, lay.blob_bytes, lay, w16, err);
}

bool probe_gemm(void* raw, const uint16_t* x, const uint16_t* w, float* y, int64_t T, int64_t N, int64_t K, void*) {
    auto* c = static_cast<ProbeCtx*>(raw);
    if (!c || !x || !w || !y || T <= 0 || N <= 0 || K <= 0) return false;
    ++c->gemm_calls;
    c->last_T = T;
    c->last_N = N;
    c->last_K = K;
    for (int64_t t = 0; t < T; ++t) {
        for (int64_t n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (int64_t k = 0; k < K; ++k) {
                acc += strata::kernels::f32_from_f16(x[t * K + k]) * strata::kernels::f32_from_f16(w[n * K + k]);
            }
            y[t * N + n] = acc;
        }
    }
    return true;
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
    int64_t layer = 0, rows = 2;
    uint64_t n_embd = 0, q_dim = 0, kv_dim = 0, n_ff = 0, max_elems = 24ull * 1024ull * 1024ull;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--pack" && i + 1 < argc) pack_path = argv[++i];
        else if (a == "--receipt" && i + 1 < argc) receipt_path = argv[++i];
        else if (a == "--layer" && i + 1 < argc) layer = std::atoll(argv[++i]);
        else if (a == "--rows" && i + 1 < argc) rows = std::atoll(argv[++i]);
        else if (a == "--n-embd" && i + 1 < argc) n_embd = (uint64_t) std::atoll(argv[++i]);
        else if (a == "--q-dim" && i + 1 < argc) q_dim = (uint64_t) std::atoll(argv[++i]);
        else if (a == "--kv-dim" && i + 1 < argc) kv_dim = (uint64_t) std::atoll(argv[++i]);
        else if (a == "--n-ff" && i + 1 < argc) n_ff = (uint64_t) std::atoll(argv[++i]);
        else if (a == "--max-elems" && i + 1 < argc) max_elems = (uint64_t) std::atoll(argv[++i]);
        else {
            std::fprintf(stderr, "usage: %s --pack PACK --receipt JSON --layer L --n-embd H --q-dim Q --kv-dim KV "
                                 "--n-ff F [--rows T] [--max-elems N]\n", argv[0]);
            return 2;
        }
    }
    if (pack_path.empty() || receipt_path.empty() || !n_embd || !n_ff) {
        std::fprintf(stderr, "probe: --pack/--receipt/--n-embd/--n-ff are required\n");
        return 2;
    }
    std::string err;
    strata::exl3load::Exl3Pack pack;
    check(strata::exl3load::load_exl3_pack(pack_path, pack, err), "loader accepts canonical pack [" + err + "]");

    DenseLayerBinding binding;
    bool is_exl3 = false;
    DenseProjectionGeometry geom{(int64_t) n_embd, (int64_t) q_dim, (int64_t) kv_dim, (int64_t) n_ff};
    std::string best_role;
    DenseProjectionRole best = DenseProjectionRole::AttnQ;
    int64_t best_elems = INT64_MAX;
    int roles_present = 0;
    if (!g_fails) {
        err.clear();
        check(resolve_dense_layer_binding(pack, layer, geom, binding, &is_exl3, err),
              "resolve_dense_layer_binding succeeds [" + err + "]");
        check(is_exl3, "layer is an EXL3 dense-projection layer");
        for (size_t i = 0; i < kDenseProjectionRoles; ++i) {
            if (!binding.present[i]) continue;
            ++roles_present;
            const DenseProjectionRole r = (DenseProjectionRole) i;
            const auto& lay = binding.layouts[i];
            const int64_t elems = lay.matrix.shape.k * lay.matrix.shape.n;
            if (elems <= (int64_t) max_elems && elems < best_elems) {
                best = r;
                best_role = dense_projection_role_name(r);
                best_elems = elems;
            }
        }
        check(roles_present > 0, "layer exposes at least one dense EXL3 projection role");
        check(!best_role.empty(), "a dense projection role fits --max-elems for bounded probe");
    }

    double max_rel = 0.0;
    int64_t dequant_calls = 0, gemm_calls = 0, probe_k = 0, probe_n = 0;
    int probe_K = 0, probe_cb = 0;
    std::string probe_name;
    if (!g_fails) {
        const auto& lay = binding.layouts[(size_t) best];
        probe_name = lay.name;
        probe_k = lay.matrix.shape.k;
        probe_n = lay.matrix.shape.n;
        probe_K = lay.matrix.shape.K;
        probe_cb = lay.matrix.shape.cb;
        std::vector<uint8_t> blob;
        check(read_range(pack.pack_path, lay.blob_offset, lay.blob_bytes, blob, err),
              "read matrix blob '" + lay.name + "' [" + err + "]");
        std::vector<uint16_t> x((size_t) rows * (size_t) probe_k);
        for (int64_t i = 0; i < rows * probe_k; ++i) {
            x[(size_t) i] = strata::kernels::f16_from_f32(0.2f * std::sin((float) i * 0.31f + 0.7f));
        }
        std::vector<uint16_t> w16((size_t) probe_n * (size_t) probe_k);
        std::vector<float> y((size_t) rows * (size_t) probe_n, 0.0f);
        ProbeCtx ctx;
        ctx.pack = &pack;
        ctx.layer = layer;
        Exl3DensePrefillHost host;
        host.ctx = &ctx;
        host.layers = &binding;
        host.n_layers = 1;
        host.layer_is_exl3_dense = [](void* raw, int64_t l) {
            auto* c = static_cast<ProbeCtx*>(raw);
            return c && c->layer == l;
        };
        host.resolve_dense = &probe_resolve;
        host.dequant_dense_f16 = &probe_dequant;
        Exl3EngineOps ops;
        ops.ctx = &ctx;
        ops.gemm_f16 = &probe_gemm;
        DenseProjectionRun run;
        run.layer = layer;
        run.role = best;
        run.binding = &binding;
        run.rows = rows;
        run.x = x.data();
        run.w16 = w16.data();
        run.w_capacity_bytes = w16.size() * 2u;
        run.y = y.data();
        DenseRunStats st;
        err.clear();
        check(dispatch_dense_projection(run, host, ops, &st, err),
              "dispatch_dense_projection succeeds [" + err + "]");
        dequant_calls = ctx.dequant_calls;
        gemm_calls = ctx.gemm_calls;
        check(st.dequant_calls == 1 && st.gemm_calls == 1 && st.rows == rows,
              "dispatch stats dequant-once + 1 GEMM + rows");
        check(ctx.resolve_calls == 1 && ctx.dequant_calls == 1 && ctx.gemm_calls == 1 &&
                  ctx.last_T == rows && ctx.last_N == probe_n && ctx.last_K == probe_k,
              "host hook counts 1/1/1 and GEMM geometry T,N,K");

        // Direct reference path: CPU dequant once + scalar FP16 GEMM, compared bit-for-bit.
        std::vector<uint16_t> w16_ref((size_t) probe_n * (size_t) probe_k);
        std::string derr;
        check(dequant_dense_exl3_matrix_cpu(blob.data(), blob.size(), lay, w16_ref.data(), derr),
              "direct CPU dequant succeeds [" + derr + "]");
        std::vector<float> y_ref((size_t) rows * (size_t) probe_n, 0.0f);
        double g_abs = 0.0, g_diff = 0.0;
        for (int64_t t = 0; t < rows; ++t) {
            for (int64_t j = 0; j < probe_n; ++j) {
                double acc = 0.0;
                for (int64_t i = 0; i < probe_k; ++i) {
                    acc += (double) strata::kernels::f32_from_f16(x[(size_t) t * (size_t) probe_k + (size_t) i]) *
                           (double) strata::kernels::f32_from_f16(w16_ref[(size_t) j * (size_t) probe_k + (size_t) i]);
                }
                y_ref[(size_t) t * (size_t) probe_n + (size_t) j] = (float) acc;
                g_abs = std::max(g_abs, std::fabs(acc));
                g_diff = std::max(g_diff, std::fabs((double) y[(size_t) t * (size_t) probe_n + (size_t) j] - (double) (float) acc));
            }
        }
        max_rel = g_diff / std::max(g_abs, 1e-12);
        check(std::memcmp(w16_ref.data(), w16.data(), w16.size() * 2u) == 0,
              "dispatch scratch bitwise equals direct CPU dequant");
        check(max_rel <= 2e-2, "dispatch GEMM parity <=2e-2 vs direct reference");
        check(max_rel <= 1e-3, "host embed parity <=1e-3 (expected bitwise/roundoff-only)");
    }

    const bool ok = g_fails == 0;
    std::printf("exl3_dense_wiring_probe: layer=%lld role=%s matrix=%s k=%lld n=%lld K=%d cb=%d checks=%d failed=%d "
                "max_rel=%.3e dequant_calls=%lld gemm_calls=%lld\n",
                (long long) layer, best_role.c_str(), probe_name.c_str(), (long long) probe_k, (long long) probe_n,
                probe_K, probe_cb, g_checks, g_fails, max_rel, (long long) dequant_calls, (long long) gemm_calls);
    if (!receipt_path.empty()) {
        std::ofstream r(receipt_path);
        if (r) {
            r << "{\n"
              << " \"gate\": \"exl3-dense-wiring\",\n"
              << " \"kind\": \"subset_wiring_probe\",\n"
              << " \"ok\": " << (ok ? "true" : "false") << ",\n"
              << " \"checks\": " << g_checks << ",\n"
              << " \"failed\": " << g_fails << ",\n"
              << " \"error\": \"" << json_escape(g_fail_first) << "\",\n"
              << " \"layer\": " << layer << ",\n"
              << " \"roles_present\": " << roles_present << ",\n"
              << " \"role\": \"" << best_role << "\",\n"
              << " \"matrix\": \"" << json_escape(probe_name) << "\",\n"
              << " \"k\": " << probe_k << ",\n"
              << " \"n\": " << probe_n << ",\n"
              << " \"K\": " << probe_K << ",\n"
              << " \"cb\": " << probe_cb << ",\n"
              << " \"rows\": " << rows << ",\n"
              << " \"dequant_calls\": " << dequant_calls << ",\n"
              << " \"gemm_calls\": " << gemm_calls << ",\n"
              << " \"max_rel\": " << max_rel << ",\n"
              << " \"host_rel_threshold\": 0.02,\n"
              << " \"embed_rel_threshold\": 0.001\n"
              << "}\n";
        }
    }
    return ok ? 0 : 1;
}
