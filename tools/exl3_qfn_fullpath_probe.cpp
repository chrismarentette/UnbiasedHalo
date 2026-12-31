// tools/exl3_qfn_fullpath_probe.cpp - synthetic QFN/qwen4exp canonical pack loader->dense wiring fullpath
// parity probe (card c61cf3).  Host-only, NO real weights/downloads/GPU.  Consumes a fixed deterministic subset
// manifest produced by tools/exl3_qfn_fullpath.py and drives each selected dense projection through the merged
// canonical loader -> exl3_dense_loader_host -> exl3_dense_wiring dispatch_dense_projection seam:
//   load_exl3_pack -> build_exl3_dense_loader_host(pack, geometry) -> make_exl3_dense_loader_host_hooks
//   -> scheduled_dense_blob hook (staged blob preferred; first matrix staged via exl3_dense_loader_stage_blob)
//   -> dispatch_dense_projection (CPU reference dequant-once + FP16 GEMM)
// writes raw FP16 engine-layout W ([n][k]), F32 Y ([rows][n]) and exact FP16 X rows for independent numpy
// reference parity (dequant max_rel <= 1e-3, GEMM max_rel <= 2e-2), repeats with fresh buffers and requires
// bit-identical w16/y and dequant_calls==gemm_calls==1 per matrix, and runs fail-closed named runtime negctls.
//
// Planted negative controls (compile with -D... -> binary MUST exit rc=1):
//   STRATA_NEGCTL_EXL3_QFN_FULLPATH_ALLOW_BAD_GEOM
//   STRATA_NEGCTL_EXL3_QFN_FULLPATH_ALLOW_MIXED
//   STRATA_NEGCTL_EXL3_QFN_FULLPATH_SKIP_RANGE
//   STRATA_NEGCTL_EXL3_QFN_FULLPATH_SKIP_SHORT_BLOB
//   STRATA_NEGCTL_EXL3_QFN_FULLPATH_DEQUANT_PER_ROW
//   STRATA_NEGCTL_EXL3_QFN_FULLPATH_SKIP_HOST_VALIDATE
//   STRATA_NEGCTL_EXL3_QFN_FULLPATH_ALLOW_HALFSTEP
//   STRATA_NEGCTL_EXL3_QFN_FULLPATH_ALLOW_NON_QFN
#include "strata/exl3_loader.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/prefill/exl3_dense_dispatch.hpp"
#include "strata/prefill/exl3_dense_loader_host.hpp"
#include "strata/prefill/exl3_dense_wiring.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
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

bool write_file(const std::string& path, const void* data, size_t bytes) {
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    if (bytes) f.write(reinterpret_cast<const char*>(data), (std::streamsize) bytes);
    return static_cast<bool>(f);
}

bool qfn_model_type_ok(const std::string& cfg) {
#ifdef STRATA_NEGCTL_EXL3_QFN_FULLPATH_ALLOW_NON_QFN
    (void) cfg;
    return true;
#else
    const size_t p = cfg.find("\"model_type\"");
    if (p == std::string::npos) return false;
    size_t c = cfg.find(':', p);
    if (c == std::string::npos) return false;
    size_t q = cfg.find('"', c);
    if (q == std::string::npos) return false;
    const size_t e = cfg.find('"', q + 1);
    if (e == std::string::npos) return false;
    return cfg.substr(q + 1, e - q - 1) == "qwen4exp";
#endif
}

bool probe_validate_host(const Exl3DensePrefillHost& h, std::string& err) {
#ifdef STRATA_NEGCTL_EXL3_QFN_FULLPATH_SKIP_HOST_VALIDATE
    (void) h; (void) err;
    return true;
#else
    return validate_dense_prefill_host(h, err);
#endif
}

struct GemmCtx {
    int64_t calls = 0;
    int64_t last_T = 0, last_N = 0, last_K = 0;
};

bool probe_gemm(void* raw, const uint16_t* x, const uint16_t* w, float* y, int64_t T, int64_t N, int64_t K,
                void*) {
    auto* c = static_cast<GemmCtx*>(raw);
    if (!c || !x || !w || !y || T <= 0 || N <= 0 || K <= 0) return false;
    ++c->calls;
    c->last_T = T; c->last_N = N; c->last_K = K;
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

const DenseLayerBinding* find_binding(const Exl3DenseLoaderHost& host, int64_t layer) {
    for (const auto& b : host.layers) if (b.layer == layer) return &b;
    return nullptr;
}

}  // namespace

int main(int argc, char** argv) {
    std::string pack_path, manifest_path, workdir, receipt_path;
    int64_t rows = 2;
    int64_t n_embd = 0, q_dim = 0, kv_dim = 0, n_ff = 0;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--pack" && i + 1 < argc) pack_path = argv[++i];
        else if (a == "--manifest" && i + 1 < argc) manifest_path = argv[++i];
        else if (a == "--workdir" && i + 1 < argc) workdir = argv[++i];
        else if (a == "--receipt" && i + 1 < argc) receipt_path = argv[++i];
        else if (a == "--rows" && i + 1 < argc) rows = std::atoll(argv[++i]);
        else if (a == "--n-embd" && i + 1 < argc) n_embd = std::atoll(argv[++i]);
        else if (a == "--q-dim" && i + 1 < argc) q_dim = std::atoll(argv[++i]);
        else if (a == "--kv-dim" && i + 1 < argc) kv_dim = std::atoll(argv[++i]);
        else if (a == "--n-ff" && i + 1 < argc) n_ff = std::atoll(argv[++i]);
        else {
            std::fprintf(stderr, "usage: %s --pack PACK --manifest TSV --workdir DIR --receipt JSON "
                                 "--n-embd H --q-dim Q --kv-dim KV --n-ff F [--rows T]\n", argv[0]);
            return 2;
        }
    }
    if (pack_path.empty() || manifest_path.empty() || workdir.empty() || receipt_path.empty() ||
        n_embd <= 0 || q_dim <= 0 || kv_dim <= 0 || n_ff <= 0 || rows <= 0) {
        std::fprintf(stderr, "probe: required args missing/invalid\n");
        return 2;
    }

    std::vector<ManifestRow> spec;
    {
        std::ifstream mf(manifest_path);
        if (!mf) { std::fprintf(stderr, "probe: cannot open manifest %s\n", manifest_path.c_str()); return 2; }
        std::string line;
        while (std::getline(mf, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream ss(line);
            std::string tok, role_s;
            ManifestRow r;
            if (!(ss >> r.layer >> role_s >> r.name >> r.k >> r.n >> r.K >> r.cb >>
                  r.blob_offset >> r.blob_bytes)) {
                std::fprintf(stderr, "probe: malformed manifest line: %s\n", line.c_str());
                return 2;
            }
            if (!parse_role(role_s, r.role)) {
                std::fprintf(stderr, "probe: unknown role %s\n", role_s.c_str());
                return 2;
            }
            spec.push_back(r);
        }
    }
    check(!spec.empty(), "fixed subset manifest contains at least one matrix row");
    check((int64_t) spec.size() == 10, "fixed QFN subset manifest has 10 matrices");

    std::string err;
    strata::exl3load::Exl3Pack pack;
    const bool loaded = strata::exl3load::load_exl3_pack(pack_path, pack, err);
    check(loaded, "canonical loader accepts synthetic QFN pack [" + err + "]");
    check(loaded && qfn_model_type_ok(pack.model_config_json), "pack model_type is qwen4exp");
    check(loaded && !qfn_model_type_ok("{\"model_type\":\"llama\"}"), "non-qwen4exp model_type refused");

    const DenseProjectionGeometry geom{n_embd, q_dim, kv_dim, n_ff};
    std::vector<std::pair<int64_t, DenseProjectionGeometry>> layer_geom;
    for (const auto& r : spec) {
        bool seen = false;
        for (const auto& lg : layer_geom) seen = seen || lg.first == r.layer;
        if (!seen) layer_geom.emplace_back(r.layer, geom);
    }
    std::sort(layer_geom.begin(), layer_geom.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });

    Exl3DenseLoaderHost host;
    err.clear();
    const bool built = build_exl3_dense_loader_host(pack, layer_geom, host, err);
    check(built, "build_exl3_dense_loader_host synthetic QFN subset [" + err + "]");
    check(built && host.layers.size() == layer_geom.size() && host.layers.size() == 2,
          "loader host resolved both QFN layers");
    Exl3DensePrefillHost hooks = make_exl3_dense_loader_host_hooks(&host);

    // Stage the first matrix blob through the loader host scheduled-blob contract (scheduled preferred).
    if (!spec.empty()) {
        const ManifestRow& mr = spec[0];
        const uint8_t* blob = nullptr;
        uint64_t bytes = 0;
        std::string e;
        const bool resolved = exl3_dense_loader_resolve_blob(&host, mr.name.c_str(), &blob, &bytes, e);
        check(resolved && blob && bytes >= mr.blob_bytes,
              "loader host resolves staged matrix blob [" + e + "]");
        const bool staged = resolved && exl3_dense_loader_stage_blob(&host, mr.layer, mr.role, blob, bytes, e);
        check(staged && host.staged.size() == 1, "loader host stages scheduled blob for first matrix [" + e + "]");
        // Refresh hooks after staging (staged vector may have reallocated; hooks ctx is host pointer).
        hooks = make_exl3_dense_loader_host_hooks(&host);
    }

    std::string json_rows;
    bool first_row = true;
    for (size_t idx = 0; idx < spec.size(); ++idx) {
        const ManifestRow& mr = spec[idx];
        const DenseLayerBinding* b = find_binding(host, mr.layer);
        check(b != nullptr, "host binding found for layer " + std::to_string(mr.layer));
        if (!b) continue;
        const size_t ridx = (size_t) mr.role;
        check(ridx < kDenseProjectionRoles && b->present[ridx],
              "role present in host binding: " + mr.name);
        if (ridx >= kDenseProjectionRoles || !b->present[ridx]) continue;
        const DenseDequantLayout& lay = b->layouts[ridx];
        check(lay.name == mr.name, "manifest name matches host binding for " + mr.name);
        check(lay.matrix.shape.k == mr.k && lay.matrix.shape.n == mr.n &&
                  lay.matrix.shape.K == mr.K && lay.matrix.shape.cb == mr.cb,
              "manifest geometry matches host binding for " + mr.name);
        check(lay.blob_offset == mr.blob_offset && lay.blob_bytes == mr.blob_bytes,
              "manifest blob offset/bytes match host binding for " + mr.name);
        if (!safe_name(mr.name)) { check(false, "unsafe matrix name for work file " + mr.name); continue; }

        std::vector<uint16_t> x((size_t) rows * (size_t) mr.k);
        for (int64_t i = 0; i < rows * mr.k; ++i) {
            x[(size_t) i] = strata::kernels::f16_from_f32(0.2f * std::sin((float) i * 0.31f + 0.7f));
        }

        auto dispatch_one = [&](std::vector<uint16_t>& w16, std::vector<float>& y, GemmCtx& gc,
                                DenseRunStats& st, bool& sched_used, std::string& derr) -> bool {
            const uint8_t* sb = nullptr;
            uint64_t sbb = 0;
            derr.clear();
            if (!hooks.scheduled_dense_blob ||
                !hooks.scheduled_dense_blob(hooks.ctx, mr.layer, mr.role, &sb, &sbb)) {
                derr = "scheduled_dense_blob hook failed";
                return false;
            }
            Exl3EngineOps ops;
            ops.ctx = &gc;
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
            run.scheduled_blob = (sb && sbb) ? sb : nullptr;
            run.scheduled_blob_bytes = (sb && sbb) ? sbb : 0;
            sched_used = (run.scheduled_blob != nullptr);
            st = DenseRunStats{};
            bool ok = false;
#ifdef STRATA_NEGCTL_EXL3_QFN_FULLPATH_DEQUANT_PER_ROW
            // Planted negative control: dequantize per activation row (must be caught by dequant-once check).
            ok = true;
            for (int64_t t = 0; t < rows; ++t) {
                DenseProjectionRun rr = run;
                rr.rows = 1;
                rr.x = x.data() + (size_t) t * (size_t) mr.k;
                rr.y = y.data() + (size_t) t * (size_t) mr.n;
                DenseRunStats s;
                if (!dispatch_dense_projection(rr, hooks, ops, &s, derr)) { ok = false; break; }
                st.dequant_calls += s.dequant_calls;
                st.gemm_calls += s.gemm_calls;
                st.rows += s.rows;
            }
#else
            ok = dispatch_dense_projection(run, hooks, ops, &st, derr);
#endif
            return ok;
        };

        const int64_t host_dq_before = host.dequant_calls;
        std::vector<uint16_t> w16((size_t) mr.n * (size_t) mr.k, 0);
        std::vector<float> y((size_t) rows * (size_t) mr.n, 0.0f);
        GemmCtx gc;
        DenseRunStats st;
        bool sched_used = false;
        std::string derr;
        const bool dok = dispatch_one(w16, y, gc, st, sched_used, derr);
        check(dok, "dispatch dense projection " + mr.name + " [" + derr + "]");
        check(st.dequant_calls == 1 && st.gemm_calls == 1 && st.rows == rows &&
                  gc.calls == 1 && gc.last_T == rows && gc.last_N == mr.n && gc.last_K == mr.k &&
                  host.dequant_calls - host_dq_before == 1,
              "dequant-once + 1 GEMM + geometry for " + mr.name);

        // Bit-identical repeat with fresh buffers/hooks.
        std::vector<uint16_t> w16b((size_t) mr.n * (size_t) mr.k, 0);
        std::vector<float> yb((size_t) rows * (size_t) mr.n, 0.0f);
        GemmCtx gc2;
        DenseRunStats st2;
        bool sched_used2 = false;
        std::string derr2;
        const bool rep_ok = dispatch_one(w16b, yb, gc2, st2, sched_used2, derr2);
        check(rep_ok, "repeat dispatch " + mr.name + " [" + derr2 + "]");
        const bool repeat_bitwise = rep_ok && st2.dequant_calls == 1 && st2.gemm_calls == 1 &&
                                    gc2.calls == 1 &&
                                    std::memcmp(w16.data(), w16b.data(), w16.size() * 2u) == 0 &&
                                    std::memcmp(y.data(), yb.data(), y.size() * sizeof(float)) == 0;
        check(repeat_bitwise, "repeat dispatch bit-identical for " + mr.name);

        const std::string stem = std::to_string(idx) + "_" + mr.name;
        const std::string w_path = workdir + "/" + stem + ".w16";
        const std::string y_path = workdir + "/" + stem + ".y32";
        const std::string x_path = workdir + "/" + stem + ".x16";
        check(write_file(w_path, w16.data(), w16.size() * 2u) &&
                  write_file(y_path, y.data(), y.size() * 4u) &&
                  write_file(x_path, x.data(), x.size() * 2u),
              "write parity buffers for " + mr.name);

        std::ostringstream js;
        if (!first_row) json_rows += ",\n";
        first_row = false;
        js << "  {\"layer\": " << mr.layer << ", \"role\": \"" << dense_projection_role_name(mr.role)
           << "\", \"name\": \"" << json_escape(mr.name) << "\", \"k\": " << mr.k
           << ", \"n\": " << mr.n << ", \"K\": " << mr.K << ", \"cb\": " << mr.cb
           << ", \"rows\": " << rows << ", \"dequant_calls\": " << st.dequant_calls
           << ", \"gemm_calls\": " << st.gemm_calls << ", \"repeat_bitwise\": "
           << (repeat_bitwise ? "true" : "false") << ", \"scheduled_used\": "
           << (sched_used ? "true" : "false") << ", \"w16_file\": \"" << json_escape(w_path)
           << "\", \"y_file\": \"" << json_escape(y_path) << "\", \"x_file\": \""
           << json_escape(x_path) << "\"}";
        json_rows += js.str();
    }
    check(host.scheduled_lookup_calls >= (int64_t) spec.size(),
          "scheduled blob hook consulted for every matrix dispatch");

    // ---- fail-closed named runtime negctls ---------------------------------------------------------------
    std::vector<std::pair<std::string, bool>> negs;
    auto neg = [&](const std::string& name, bool refused) {
        negs.emplace_back(name, refused);
        check(refused, "negctl " + name + " refused fail-closed");
    };
    const ManifestRow& first = spec[0];
    const DenseLayerBinding* fb = find_binding(host, first.layer);
    const DenseDequantLayout* flay = (fb && fb->present[(size_t) first.role])
                                         ? &fb->layouts[(size_t) first.role] : nullptr;

    {
        strata::exl3load::Exl3Pack bad;
        std::string e;
        neg("missing_pack", !strata::exl3load::load_exl3_pack(workdir + "/missing.exl3pack", bad, e));
    }
    {
        std::ifstream f(pack_path, std::ios::binary | std::ios::ate);
        const std::streamoff sz = f.tellg();
        std::string raw;
        if (sz > 0) {
            raw.resize((size_t) (sz / 2));
            f.seekg(0);
            f.read(&raw[0], (std::streamsize) raw.size());
        }
        const std::string trunc = workdir + "/trunc_probe.exl3pack";
        write_file(trunc, raw.data(), raw.size());
        strata::exl3load::Exl3Pack bad;
        std::string e;
        neg("truncated_pack", !strata::exl3load::load_exl3_pack(trunc, bad, e));
    }
    {
        DenseDequantLayout lay;
        std::string e;
        neg("missing_matrix",
            !resolve_dense_exl3_matrix_from_pack(pack, "__missing_matrix__", lay, e));
    }
    {
        bool refused = false;
#ifdef STRATA_NEGCTL_EXL3_QFN_FULLPATH_SKIP_SHORT_BLOB
        refused = false;
#else
        if (flay && flay->blob_bytes > 1) {
            Exl3DenseLoaderHost h2 = host;
            std::vector<uint8_t> dummy((size_t) flay->blob_bytes, 0);
            std::string e;
            refused = !exl3_dense_loader_stage_blob(&h2, first.layer, first.role, dummy.data(),
                                                    flay->blob_bytes - 1, e);
        }
#endif
        neg("short_blob", refused);
    }
    {
        bool refused = false;
#ifdef STRATA_NEGCTL_EXL3_QFN_FULLPATH_SKIP_RANGE
        refused = false;
#else
        strata::exl3load::Exl3Pack pc = pack;
        bool found = false;
        for (auto& m : pc.matrices) {
            if (m.name == first.name) { m.blob_offset = std::numeric_limits<uint64_t>::max() - 8u; found = true; break; }
        }
        Exl3DenseLoaderHost h2;
        std::string e;
        refused = found && !build_exl3_dense_loader_host(pc, layer_geom, h2, e);
#endif
        neg("corrupt_descriptor", refused);
    }
    {
        bool refused = false;
#ifdef STRATA_NEGCTL_EXL3_QFN_FULLPATH_ALLOW_BAD_GEOM
        refused = false;
#else
        DenseProjectionGeometry gbad = geom;
        gbad.n_ff += 128;
        DenseDequantLayout lay;
        std::string e;
        refused = !resolve_dense_projection_binding(pack, first.name, first.role, gbad, lay, e);
#endif
        neg("geometry_mismatch", refused);
    }
    {
        bool refused = false;
#ifdef STRATA_NEGCTL_EXL3_QFN_FULLPATH_ALLOW_MIXED
        refused = false;
#else
        strata::exl3load::Exl3Pack pm = pack;
        strata::exl3load::Exl3DenseDesc d;
        d.name = "model.layers.0.mlp.gate_proj.weight";
        d.dtype = "F32";
        d.shape = {128, 256};
        d.rows = 128; d.cols = 256;
        pm.dense.push_back(d);
        std::string e;
        DenseLayerBinding b2;
        bool isx = false;
        refused = !exl3_dense_fullpath_check_mixed(pm, 0, e) &&
                  !resolve_dense_layer_binding(pm, 0, geom, b2, &isx, e);
#endif
        neg("mixed_layout", refused);
    }
    {
        strata::exl3load::Exl3Pack pp = pack;
        pp.matrices.erase(std::remove_if(pp.matrices.begin(), pp.matrices.end(),
                                         [](const strata::exl3load::Exl3MatrixDesc& m) {
                                             return m.name == "model.layers.0.mlp.shared_expert.up_proj";
                                         }),
                          pp.matrices.end());
        DenseLayerBinding b2;
        bool isx = false;
        std::string e;
        neg("partial_role", !resolve_dense_layer_binding(pp, 0, geom, b2, &isx, e));
    }
    {
        strata::exl3load::Exl3Pack pa = pack;
        uint64_t gate_off = 0, up_off = 0;
        for (const auto& m : pa.matrices) {
            if (m.name == "model.layers.0.mlp.shared_expert.gate_proj") gate_off = m.blob_offset;
            if (m.name == "model.layers.0.mlp.shared_expert.up_proj") up_off = m.blob_offset;
        }
        for (auto& m : pa.matrices) {
            if (m.name == "model.layers.0.mlp.shared_expert.gate_proj") m.blob_offset = up_off;
        }
        DenseLayerBinding b2;
        bool isx = false;
        std::string e;
        neg("ambiguous_overlap", gate_off != up_off && !resolve_dense_layer_binding(pa, 0, geom, b2, &isx, e));
    }
    {
        strata::exl3load::Exl3Pack pb = pack;
        for (auto& m : pb.matrices) {
            if (m.name == first.name) { m.bias_offset = 0; m.bias_bytes = 16; break; }
        }
        DenseDequantLayout lay;
        std::string e;
        neg("bias_unsupported",
            !resolve_dense_projection_binding(pb, first.name, first.role, geom, lay, e));
    }
    {
        bool refused = false;
        if (fb && flay) {
            std::vector<uint16_t> xx((size_t) rows * (size_t) first.k, 0x3C00u);
            std::vector<uint16_t> ww((size_t) first.n * (size_t) first.k, 0);
            std::vector<float> yy((size_t) rows * (size_t) first.n, 0.0f);
            GemmCtx gc;
            Exl3EngineOps ops;
            ops.ctx = &gc;
            ops.gemm_f16 = &probe_gemm;
            DenseProjectionRun run;
            run.layer = first.layer; run.role = first.role; run.binding = fb; run.rows = rows;
            run.x = xx.data(); run.w16 = ww.data(); run.w_capacity_bytes = ww.size() * 2u - 2u;
            run.y = yy.data();
            DenseRunStats st; std::string e;
            refused = !dispatch_dense_projection(run, hooks, ops, &st, e);
        }
        neg("short_scratch", refused);
    }
    {
        bool refused = false;
        if (fb && flay && flay->blob_bytes > 1) {
            std::vector<uint8_t> sb((size_t) (flay->blob_bytes - 1), 0);
            std::vector<uint16_t> xx((size_t) rows * (size_t) first.k, 0x3C00u);
            std::vector<uint16_t> ww((size_t) first.n * (size_t) first.k, 0);
            std::vector<float> yy((size_t) rows * (size_t) first.n, 0.0f);
            GemmCtx gc;
            Exl3EngineOps ops;
            ops.ctx = &gc;
            ops.gemm_f16 = &probe_gemm;
            DenseProjectionRun run;
            run.layer = first.layer; run.role = first.role; run.binding = fb; run.rows = rows;
            run.x = xx.data(); run.w16 = ww.data(); run.w_capacity_bytes = ww.size() * 2u;
            run.y = yy.data();
            run.scheduled_blob = sb.data(); run.scheduled_blob_bytes = sb.size();
            DenseRunStats st; std::string e;
            refused = !dispatch_dense_projection(run, hooks, ops, &st, e) &&
                      e.find("shorter") != std::string::npos;
        }
        neg("short_scheduled_blob", refused);
    }
    {
        Exl3DensePrefillHost badh = hooks;
        badh.resolve_dense = nullptr;
        std::string e;
        neg("missing_hooks", !probe_validate_host(badh, e));
    }
    {
        bool refused = false;
#ifdef STRATA_NEGCTL_EXL3_QFN_FULLPATH_ALLOW_HALFSTEP
        refused = false;
#else
        strata::exl3load::Exl3Pack ph = pack;
        bool found = false;
        for (auto& m : ph.matrices) {
            if (m.name == first.name) { m.k2 = 3; found = true; break; }
        }
        std::string e;
        refused = found && !exl3_dense_fullpath_check_half_step(ph, first.layer, e);
#endif
        neg("half_step", refused);
    }
    {
        std::string e;
        neg("non_qwen4exp", !qfn_model_type_ok("{\"model_type\":\"llama\"}"));
    }
    {
        DenseProjectionGeometry gm = geom;
        gm.n_embd = 96;
        Exl3DenseLoaderHost h2;
        std::string e;
        neg("malformed_layer_geometry", !build_exl3_dense_loader_host(pack, {{0, gm}}, h2, e));
    }

    bool neg_ok = true;
    for (const auto& kv : negs) neg_ok = neg_ok && kv.second;

    const bool ok = g_fails == 0 && neg_ok;
    std::printf("exl3_qfn_fullpath_probe: rows=%zu checks=%d failed=%d negctls=%zu scheduled_lookups=%lld\n",
                spec.size(), g_checks, g_fails, negs.size(),
                (long long) host.scheduled_lookup_calls);
    if (!receipt_path.empty()) {
        std::ofstream r(receipt_path);
        if (r) {
            r << "{\n \"kind\": \"exl3_qfn_fullpath_probe\",\n \"ok\": " << (ok ? "true" : "false")
              << ",\n \"checks\": " << g_checks << ",\n \"failed\": " << g_fails
              << ",\n \"scheduled_lookup_calls\": " << host.scheduled_lookup_calls
              << ",\n \"error\": \"" << json_escape(g_first_fail) << "\",\n \"rows\": [\n"
              << json_rows << "\n ],\n \"negctls\": {\"ok\": " << (neg_ok ? "true" : "false")
              << ", \"runtime\": [";
            for (size_t i = 0; i < negs.size(); ++i) {
                r << (i ? ", " : "") << "{\"name\": \"" << json_escape(negs[i].first)
                  << "\", \"ok\": " << (negs[i].second ? "true" : "false") << "}";
            }
            r << "]}\n}\n";
        }
    }
    return ok ? 0 : 1;
}
