// tools/exl3_dense_lfm3_subset_probe.cpp - deterministic real-LFM3 dense EXL3 subset parity probe (card
// exl3-dense-lfm3-subset).  Host-only, no GPU/model download.  Consumes a subset manifest produced by
// tools/exl3_dense_lfm3_subset.py and, for each selected dense projection:
//   resolve descriptor via merged exl3_dense_wiring seam -> dequantize ONCE -> FP16 GEMM
//   (dispatch_dense_projection with CPU reference host hooks), writes raw FP16 engine-layout W ([n][k]) and
//   F32 Y ([rows][n]) plus the exact FP16 X rows for Python independent-reference parity; repeats the dispatch
//   with fresh buffers and checks bit-identical scratch/output.
// Also runs fail-closed negctls (missing name, short resolved blob, corrupt descriptor/blob range) and writes a
// JSON receipt.  Python (exl3_ref.weight numpy reference) computes the actual dequant/GEMM parity thresholds.
#include "strata/exl3_loader.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/prefill/exl3_dense_wiring.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace strata::prefill::exl3;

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

bool write_file(const std::string& path, const void* data, size_t bytes) {
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    if (bytes) f.write(reinterpret_cast<const char*>(data), (std::streamsize) bytes);
    return static_cast<bool>(f);
}

struct HostCtx {
    const strata::exl3load::Exl3Pack* pack = nullptr;
    std::vector<uint8_t> blob;
    std::string blob_name;
    int64_t resolve_calls = 0, dequant_calls = 0, gemm_calls = 0;
    int64_t last_T = 0, last_N = 0, last_K = 0;
    bool fail_resolve = false;
    bool short_blob = false;
};

bool probe_resolve(void* raw, const char* name, const uint8_t** blob, uint64_t* bytes) {
    auto* c = static_cast<HostCtx*>(raw);
    if (!c || !c->pack || !name || !blob || !bytes) return false;
    ++c->resolve_calls;
    if (c->fail_resolve) return false;
    DenseDequantLayout lay;
    std::string err;
    if (!resolve_dense_exl3_matrix_from_pack(*c->pack, name, lay, err)) return false;
    if (c->blob_name != name) {
        if (!read_range(c->pack->pack_path, lay.blob_offset, lay.blob_bytes, c->blob, err)) return false;
        c->blob_name = name;
    }
    *blob = c->blob.data();
    *bytes = c->short_blob ? (c->blob.size() ? c->blob.size() - 1 : 0) : c->blob.size();
    return true;
}

bool probe_dequant(void* raw, const uint8_t* blob, const DenseDequantLayout& lay, uint16_t* w16, void*) {
    auto* c = static_cast<HostCtx*>(raw);
    if (!c || !blob || !w16) return false;
    ++c->dequant_calls;
    std::string err;
    return dequant_dense_exl3_matrix_cpu(blob, lay.blob_bytes, lay, w16, err);
}

bool probe_gemm(void* raw, const uint16_t* x, const uint16_t* w, float* y, int64_t T, int64_t N, int64_t K, void*) {
    auto* c = static_cast<HostCtx*>(raw);
    if (!c || !x || !w || !y || T <= 0 || N <= 0 || K <= 0) return false;
    ++c->gemm_calls;
    c->last_T = T; c->last_N = N; c->last_K = K;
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

bool layer_is_exl3(void* raw, int64_t l) {
    auto* c = static_cast<HostCtx*>(raw);
    (void) l;
    return c != nullptr;   // probe only invokes selected layers known to be EXL3 dense
}

std::string role_to_wire(DenseProjectionRole r) { return dense_projection_role_name(r); }

bool parse_role(const std::string& s, DenseProjectionRole& r) {
    for (size_t i = 0; i < kDenseProjectionRoles; ++i) {
        const DenseProjectionRole rr = (DenseProjectionRole) i;
        if (s == dense_projection_role_name(rr)) { r = rr; return true; }
    }
    return false;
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

struct ManifestRow {
    int64_t layer = -1;
    DenseProjectionRole role = DenseProjectionRole::AttnQ;
    std::string name;
    int64_t k = 0, n = 0;
    int K = 0, cb = 0;
    uint64_t blob_offset = 0, blob_bytes = 0;
};

bool safe_name(const std::string& s) {
    for (char c : s) {
        if (!(std::isalnum((unsigned char) c) || c == '.' || c == '_' || c == '-')) return false;
    }
    return !s.empty();
}

}  // namespace

int main(int argc, char** argv) {
    std::string pack_path, manifest_path, workdir, receipt_path;
    int64_t rows = 2;
    uint64_t n_embd = 0, q_dim = 0, kv_dim = 0, n_ff = 0;
    uint64_t max_elems = 24ull * 1024ull * 1024ull;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--pack" && i + 1 < argc) pack_path = argv[++i];
        else if (a == "--manifest" && i + 1 < argc) manifest_path = argv[++i];
        else if (a == "--workdir" && i + 1 < argc) workdir = argv[++i];
        else if (a == "--receipt" && i + 1 < argc) receipt_path = argv[++i];
        else if (a == "--rows" && i + 1 < argc) rows = std::atoll(argv[++i]);
        else if (a == "--n-embd" && i + 1 < argc) n_embd = (uint64_t) std::atoll(argv[++i]);
        else if (a == "--q-dim" && i + 1 < argc) q_dim = (uint64_t) std::atoll(argv[++i]);
        else if (a == "--kv-dim" && i + 1 < argc) kv_dim = (uint64_t) std::atoll(argv[++i]);
        else if (a == "--n-ff" && i + 1 < argc) n_ff = (uint64_t) std::atoll(argv[++i]);
        else if (a == "--max-elems" && i + 1 < argc) max_elems = (uint64_t) std::atoll(argv[++i]);
        else {
            std::fprintf(stderr, "usage: %s --pack PACK --manifest TSV --workdir DIR --receipt JSON "
                                 "--n-embd H --q-dim Q --kv-dim KV --n-ff F [--rows T] [--max-elems N]\n", argv[0]);
            return 2;
        }
    }
    if (pack_path.empty() || manifest_path.empty() || workdir.empty() || receipt_path.empty() || !n_embd || !n_ff) {
        std::fprintf(stderr, "probe: required args missing\n");
        return 2;
    }
    std::vector<ManifestRow> rows_spec;
    {
        std::ifstream mf(manifest_path);
        if (!mf) {
            std::fprintf(stderr, "probe: cannot open manifest %s\n", manifest_path.c_str());
            return 2;
        }
        std::string line;
        while (std::getline(mf, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream ss(line);
            std::string tok, role_s;
            ManifestRow r;
            if (!(ss >> r.layer >> role_s >> r.name >> r.k >> r.n >> r.K >> r.cb >> r.blob_offset >> r.blob_bytes)) {
                std::fprintf(stderr, "probe: malformed manifest line: %s\n", line.c_str());
                return 2;
            }
            if (!parse_role(role_s, r.role)) {
                std::fprintf(stderr, "probe: unknown role %s\n", role_s.c_str());
                return 2;
            }
            rows_spec.push_back(r);
        }
    }
    check(!rows_spec.empty(), "subset manifest contains at least one matrix row");

    std::string err;
    strata::exl3load::Exl3Pack pack;
    check(strata::exl3load::load_exl3_pack(pack_path, pack, err), "loader accepts canonical pack [" + err + "]");
    const DenseProjectionGeometry geom{(int64_t) n_embd, (int64_t) q_dim, (int64_t) kv_dim, (int64_t) n_ff};

    // Resolve each needed layer once and validate the selected descriptor matches the loader/wiring binding.
    std::vector<int64_t> layer_ids;
    std::vector<DenseLayerBinding> bindings;
    for (const auto& r : rows_spec) {
        if (std::find(layer_ids.begin(), layer_ids.end(), r.layer) == layer_ids.end()) layer_ids.push_back(r.layer);
    }
    for (int64_t lid : layer_ids) {
        DenseLayerBinding b;
        bool is_exl3 = false;
        std::string e;
        check(resolve_dense_layer_binding(pack, lid, geom, b, &is_exl3, e) && is_exl3,
              "resolve_dense_layer_binding layer " + std::to_string(lid) + " [" + e + "]");
        bindings.push_back(b);
    }
    auto binding_of = [&](int64_t lid) -> const DenseLayerBinding* {
        for (size_t i = 0; i < layer_ids.size(); ++i) if (layer_ids[i] == lid) return &bindings[i];
        return nullptr;
    };

    std::string json_rows;
    bool first_row = true;
    for (size_t idx = 0; idx < rows_spec.size(); ++idx) {
        const ManifestRow& mr = rows_spec[idx];
        const DenseLayerBinding* b = binding_of(mr.layer);
        if (!b) { check(false, "missing binding for layer " + std::to_string(mr.layer)); continue; }
        const size_t ridx = (size_t) mr.role;
        if (ridx >= kDenseProjectionRoles || !b->present[ridx]) {
            check(false, "selected role not present in binding: " + role_to_wire(mr.role));
            continue;
        }
        const DenseDequantLayout& lay = b->layouts[ridx];
        check(lay.name == mr.name, "manifest name matches resolved descriptor for " + mr.name);
        check(lay.matrix.shape.k == mr.k && lay.matrix.shape.n == mr.n && lay.matrix.shape.K == mr.K &&
                  lay.matrix.shape.cb == mr.cb,
              "manifest geometry matches resolved descriptor for " + mr.name);
        check(lay.blob_offset == mr.blob_offset && lay.blob_bytes == mr.blob_bytes,
              "manifest blob offset/bytes match resolved descriptor for " + mr.name);
        const uint64_t elems = (uint64_t) mr.k * (uint64_t) mr.n;
        check(elems <= max_elems, "selected matrix within --max-elems for " + mr.name);
        if (elems > max_elems) continue;
        if (!safe_name(mr.name)) {
            check(false, "unsafe matrix name for work file " + mr.name);
            continue;
        }

        std::vector<uint16_t> x((size_t) rows * (size_t) mr.k);
        for (int64_t i = 0; i < rows * mr.k; ++i) {
            x[(size_t) i] = strata::kernels::f16_from_f32(0.2f * std::sin((float) i * 0.31f + 0.7f));
        }
        std::vector<uint16_t> w16((size_t) mr.n * (size_t) mr.k, 0);
        std::vector<float> y((size_t) rows * (size_t) mr.n, 0.0f);
        HostCtx ctx;
        ctx.pack = &pack;
        Exl3DensePrefillHost host;
        host.ctx = &ctx;
        host.layers = b;
        host.n_layers = 1;
        host.layer_is_exl3_dense = [](void* raw, int64_t l) {
            auto* c = static_cast<HostCtx*>(raw);
            return c && l >= 0;   // single binding layer; resolve checks matching layer below via host layers
        };
        host.resolve_dense = &probe_resolve;
        host.dequant_dense_f16 = &probe_dequant;
        Exl3EngineOps ops;
        ops.ctx = &ctx;
        ops.gemm_f16 = &probe_gemm;
        DenseProjectionRun run;
        run.layer = mr.layer;
        run.role = mr.role;
        run.binding = b;
        run.rows = rows;
        run.x = x.data();
        run.w16 = w16.data();
        run.w_capacity_bytes = w16.size() * 2u;
        run.y = y.data();
        DenseRunStats st;
        err.clear();
        check(dispatch_dense_projection(run, host, ops, &st, err),
              "dispatch dense projection " + mr.name + " [" + err + "]");
        // The probe host's layer predicate must only accept the selected layer; above returns true for all, so
        // enforce the binding identity check in dispatch via host.layers: layer mismatch fails closed.
        check(st.dequant_calls == 1 && st.gemm_calls == 1 && st.rows == rows &&
                  ctx.resolve_calls == 1 && ctx.dequant_calls == 1 && ctx.gemm_calls == 1 &&
                  ctx.last_T == rows && ctx.last_N == mr.n && ctx.last_K == mr.k,
              "dequant-once + 1 GEMM + geometry for " + mr.name);

        // Bit-identical repeat with fresh buffers/hooks.
        std::vector<uint16_t> w16b((size_t) mr.n * (size_t) mr.k, 0);
        std::vector<float> yb((size_t) rows * (size_t) mr.n, 0.0f);
        HostCtx ctx2;
        ctx2.pack = &pack;
        Exl3DensePrefillHost host2 = host;
        host2.ctx = &ctx2;
        Exl3EngineOps ops2 = ops;
        ops2.ctx = &ctx2;
        DenseProjectionRun run2 = run;
        run2.w16 = w16b.data();
        run2.y = yb.data();
        DenseRunStats st2;
        err.clear();
        const bool rep_ok = dispatch_dense_projection(run2, host2, ops2, &st2, err);
        check(rep_ok, "repeat dispatch " + mr.name + " [" + err + "]");
        const bool repeat_bitwise = rep_ok && st2.dequant_calls == 1 && st2.gemm_calls == 1 &&
                                    std::memcmp(w16.data(), w16b.data(), w16.size() * 2u) == 0 &&
                                    std::memcmp(y.data(), yb.data(), y.size() * sizeof(float)) == 0;
        check(repeat_bitwise, "repeat dispatch bit-identical for " + mr.name);

        const std::string stem = std::to_string(idx) + "_" + mr.name;
        const std::string w_path = workdir + "/" + stem + ".w16";
        const std::string y_path = workdir + "/" + stem + ".y32";
        const std::string x_path = workdir + "/" + stem + ".x16";
        check(write_file(w_path, w16.data(), w16.size() * 2u) && write_file(y_path, y.data(), y.size() * 4u) &&
                  write_file(x_path, x.data(), x.size() * 2u),
              "write parity buffers for " + mr.name);

        std::ostringstream js;
        if (!first_row) json_rows += ",\n";
        first_row = false;
        js << "  {\"layer\": " << mr.layer << ", \"role\": \"" << role_to_wire(mr.role) << "\", "
           << "\"name\": \"" << json_escape(mr.name) << "\", \"k\": " << mr.k << ", \"n\": " << mr.n
           << ", \"K\": " << mr.K << ", \"cb\": " << mr.cb << ", \"rows\": " << rows
           << ", \"dequant_calls\": " << st.dequant_calls << ", \"gemm_calls\": " << st.gemm_calls
           << ", \"repeat_dequant_calls\": " << st2.dequant_calls
           << ", \"repeat_bitwise\": " << (repeat_bitwise ? "true" : "false")
           << ", \"w16_file\": \"" << json_escape(w_path) << "\", \"y_file\": \"" << json_escape(y_path)
           << "\", \"x_file\": \"" << json_escape(x_path) << "\"}";
        json_rows += js.str();
    }

    // Fail-closed negctls: missing name, short resolved blob, corrupt descriptor (wrong bytes / bad offset).
    std::vector<std::string> neg_names;
    bool neg_ok = true;
    if (!rows_spec.empty()) {
        const ManifestRow& mr = rows_spec[0];
        DenseDequantLayout lay;
        std::string e;
        const bool missing_refused = !resolve_dense_exl3_matrix_from_pack(pack, mr.name + ".missing", lay, e);
        neg_names.push_back("missing");
        neg_ok = neg_ok && missing_refused;
        check(missing_refused, "negctl missing matrix name refused fail-closed");

        // short resolved blob -> dispatch refuses
        const DenseLayerBinding* b = binding_of(mr.layer);
        bool short_refused = false;
        if (b) {
            std::vector<uint16_t> xx((size_t) mr.k, 0x3c00), ww((size_t) mr.n * (size_t) mr.k, 0), yy((size_t) mr.n, 0.0f);
            HostCtx sctx;
            sctx.pack = &pack;
            sctx.short_blob = true;
            Exl3DensePrefillHost shost;
            shost.ctx = &sctx;
            shost.layers = b;
            shost.n_layers = 1;
            shost.layer_is_exl3_dense = &layer_is_exl3;
            shost.resolve_dense = &probe_resolve;
            shost.dequant_dense_f16 = &probe_dequant;
            Exl3EngineOps sops;
            sops.ctx = &sctx;
            sops.gemm_f16 = &probe_gemm;
            DenseProjectionRun sr;
            sr.layer = mr.layer; sr.role = mr.role; sr.binding = b; sr.rows = 1;
            sr.x = xx.data(); sr.w16 = ww.data(); sr.w_capacity_bytes = ww.size() * 2u; sr.y = yy.data();
            DenseRunStats sst;
            std::string serr;
            short_refused = !dispatch_dense_projection(sr, shost, sops, &sst, serr) &&
                            serr.find("shorter") != std::string::npos;
        }
        neg_names.push_back("short_blob");
        neg_ok = neg_ok && short_refused;
        check(short_refused, "negctl short resolved blob refused fail-closed");

        // corrupt descriptor: wrong blob_bytes and out-of-range offset both refused by resolver.
        bool corrupt_refused = true;
        {
            strata::exl3load::Exl3Pack pc = pack;
            bool found = false;
            for (auto& m : pc.matrices) {
                if (m.name == mr.name) { m.blob_bytes -= 16; found = true; break; }
            }
            std::string ce;
            DenseDequantLayout cl;
            corrupt_refused = corrupt_refused && found && !resolve_dense_exl3_matrix_from_pack(pc, mr.name, cl, ce);
            strata::exl3load::Exl3Pack po = pack;
            found = false;
            for (auto& m : po.matrices) {
                if (m.name == mr.name) { m.blob_offset = UINT64_MAX - 8u; found = true; break; }
            }
            std::string oe;
            corrupt_refused = corrupt_refused && found && !resolve_dense_exl3_matrix_from_pack(po, mr.name, cl, oe);
        }
        neg_names.push_back("corrupt_descriptor");
        neg_ok = neg_ok && corrupt_refused;
        check(corrupt_refused, "negctl corrupt descriptor (bytes/offset) refused fail-closed");
    }

    const bool ok = g_fails == 0;
    std::printf("exl3_dense_lfm3_subset_probe: rows=%zu checks=%d failed=%d negctls=%zu\n", rows_spec.size(),
                g_checks, g_fails, neg_names.size());
    if (!receipt_path.empty()) {
        std::ofstream r(receipt_path);
        if (r) {
            r << "{\n \"kind\": \"exl3_dense_lfm3_subset_probe\",\n \"ok\": " << (ok ? "true" : "false")
              << ",\n \"checks\": " << g_checks << ",\n \"failed\": " << g_fails
              << ",\n \"error\": \"" << json_escape(g_first_fail) << "\",\n \"rows\": [\n"
              << json_rows << "\n ],\n \"negctls\": {\"ok\": " << (neg_ok ? "true" : "false")
              << ", \"cases\": [";
            for (size_t i = 0; i < neg_names.size(); ++i) r << (i ? ", " : "") << "\"" << neg_names[i] << "\"";
            r << "]}\n}\n";
        }
    }
    return ok ? 0 : 1;
}
