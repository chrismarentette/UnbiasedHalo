// tools/exl3_lfm3_model_attach_probe.cpp - bounded real-LFM3 model-attach parity probe (card 1c3dab).
// Host-only, no GPU/downloads.  Loads a canonical LFM3 pack through load_lfm3_model_attach() (config-derived
// geometry, dense loader host, bounded scheduled blobs, expert host when present), resolves the deterministic
// subset manifest, runs each selected dense projection through the engine dense host (scheduled pointer preferred),
// checks dequant-once / one GEMM / repeat bitwise, runs the full MLP sequence gate->up->swiglu->down per selected
// layer across fixed chunks, checks default-off non-EXL3 fallback bit-identical, and runs fail-closed negctls.
// Independent numpy reference parity (dequant<=1e-3, GEMM/MLP<=2e-2) is computed by tools/exl3_lfm3_model_attach.py.
#include "strata/exl3_loader.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/prefill/exl3_dense_callsite.hpp"
#include "strata/prefill/exl3_lfm3_model_attach.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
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

bool read_range(const std::string& path, uint64_t off, uint64_t bytes, std::vector<uint8_t>& out) {
    out.clear();
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    f.seekg(0, std::ios::end);
    const std::streamoff end = f.tellg();
    if (end < 0 || off > (uint64_t) end || bytes > (uint64_t) end - off) return false;
    out.resize((size_t) bytes);
    f.seekg((std::streamoff) off, std::ios::beg);
    f.read(reinterpret_cast<char*>(out.data()), (std::streamsize) bytes);
    return f && (uint64_t) f.gcount() == bytes;
}

bool parse_role(const std::string& s, DenseProjectionRole& r) {
    for (size_t i = 0; i < kDenseProjectionRoles; ++i) {
        const DenseProjectionRole rr = (DenseProjectionRole) i;
        if (s == dense_projection_role_name(rr)) { r = rr; return true; }
    }
    return false;
}

bool safe_name(const std::string& s) {
    if (s.empty()) return false;
    for (char c : s) {
        if (!(std::isalnum((unsigned char) c) || c == '.' || c == '_' || c == '-')) return false;
    }
    return true;
}

struct CpuGemmCtx { int64_t calls = 0; };
bool cpu_gemm(void* raw, const uint16_t* x, const uint16_t* w, float* y, int64_t T, int64_t N, int64_t K, void*) {
    auto* c = static_cast<CpuGemmCtx*>(raw);
    if (!c || !x || !w || !y || T <= 0 || N <= 0 || K <= 0) return false;
    ++c->calls;
    for (int64_t t = 0; t < T; ++t)
        for (int64_t n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (int64_t k = 0; k < K; ++k)
                acc += strata::kernels::f32_from_f16(x[t * K + k]) * strata::kernels::f32_from_f16(w[n * K + k]);
            y[t * N + n] = acc;
        }
    return true;
}

struct ManifestRow {
    int64_t layer = -1;
    DenseProjectionRole role = DenseProjectionRole::AttnQ;
    std::string name;
    int64_t k = 0, n = 0;
    int K = 0, cb = 0;
    uint64_t blob_offset = 0, blob_bytes = 0;
};

std::vector<uint16_t> fixed_x(int64_t rows, int64_t k) {
    std::vector<uint16_t> x((size_t) (rows * k));
    for (int64_t i = 0; i < rows * k; ++i)
        x[(size_t) i] = strata::kernels::f16_from_f32(0.2f * std::sin((float) i * 0.31f + 0.7f));
    return x;
}

bool dispatch_one(const Lfm3WiredHosts& wired, Exl3EngineOps& ops, const DenseLayerBinding* b, int64_t layer,
                  DenseProjectionRole role, const std::vector<uint16_t>& x, int64_t rows, std::vector<uint16_t>& w16,
                  std::vector<float>& y, DenseRunStats& st, bool* scheduled_used, std::string& err) {
    const uint8_t* sb = nullptr;
    uint64_t sbn = 0;
    if (wired.dense.scheduled_dense_blob) {
        if (!wired.dense.scheduled_dense_blob(wired.dense.ctx, layer, role, &sb, &sbn)) {
            err = "scheduled dense blob lookup failed";
            return false;
        }
    }
    if (scheduled_used) *scheduled_used = (sb != nullptr);
    DenseProjectionRun run;
    run.layer = layer; run.role = role; run.binding = b; run.rows = rows;
    run.x = x.data(); run.w16 = w16.data(); run.w_capacity_bytes = w16.size() * 2u; run.y = y.data();
    run.scheduled_blob = sb; run.scheduled_blob_bytes = sb ? sbn : 0;
    err.clear();
    return dispatch_dense_projection(run, wired.dense, ops, &st, err);
}

}  // namespace

int main(int argc, char** argv) {
    std::string pack_path, manifest_path, workdir, receipt_path;
    int64_t rows = 2, chunks = 2;
    uint64_t max_elems = 16ull * 1024ull * 1024ull;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--pack" && i + 1 < argc) pack_path = argv[++i];
        else if (a == "--manifest" && i + 1 < argc) manifest_path = argv[++i];
        else if (a == "--workdir" && i + 1 < argc) workdir = argv[++i];
        else if (a == "--receipt" && i + 1 < argc) receipt_path = argv[++i];
        else if (a == "--rows" && i + 1 < argc) rows = std::atoll(argv[++i]);
        else if (a == "--chunks" && i + 1 < argc) chunks = std::atoll(argv[++i]);
        else if (a == "--max-elems" && i + 1 < argc) max_elems = (uint64_t) std::atoll(argv[++i]);
        else {
            std::fprintf(stderr, "usage: %s --pack PACK --manifest TSV --workdir DIR --receipt JSON "
                                 "[--rows T] [--chunks C] [--max-elems N]\n", argv[0]);
            return 2;
        }
    }
    if (pack_path.empty() || manifest_path.empty() || workdir.empty() || receipt_path.empty()) {
        std::fprintf(stderr, "probe: required args missing\n");
        return 2;
    }
    std::vector<ManifestRow> specs;
    {
        std::ifstream mf(manifest_path);
        if (!mf) { std::fprintf(stderr, "probe: cannot open manifest %s\n", manifest_path.c_str()); return 2; }
        std::string line;
        while (std::getline(mf, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream ss(line);
            std::string role_s;
            ManifestRow r;
            if (!(ss >> r.layer >> role_s >> r.name >> r.k >> r.n >> r.K >> r.cb >> r.blob_offset >> r.blob_bytes)) {
                std::fprintf(stderr, "probe: malformed manifest line: %s\n", line.c_str());
                return 2;
            }
            if (!parse_role(role_s, r.role)) { std::fprintf(stderr, "probe: unknown role %s\n", role_s.c_str()); return 2; }
            specs.push_back(std::move(r));
        }
    }
    check(!specs.empty(), "subset manifest contains at least one matrix row");

    std::string err;
    Lfm3ModelAttach attach;
    Lfm3AttachOptions opts;
    opts.stage_scheduled_blobs = true;
    opts.max_scheduled_matrices = 8;
    opts.max_scheduled_bytes = 64ull << 20;
    check(load_lfm3_model_attach(pack_path, attach, err, opts), "load_lfm3_model_attach pack [" + err + "]");
    check(attach.has_dense, "dense host attached from canonical LFM3 pack config");
    check(attach.scheduled_matrices > 0, "bounded scheduled dense subset staged");
    const uint32_t default_scheduled = attach.scheduled_matrices;
    Lfm3WiredHosts wired;
    check(wire_lfm3_model_attach(&attach, wired, err), "wire_lfm3_model_attach [" + err + "]");
    check(wired.has_dense, "dense host wired");

    // Stage exactly the deterministic manifest subset as scheduled blobs (bounded by selected elems <= 64M).
    attach.dense_loader.staged.clear();
    attach.scheduled_matrices = 0;
    attach.scheduled_bytes = 0;
    uint64_t staged_bytes = 0;
    for (const auto& mr : specs) {
        if (mr.blob_bytes > (64ull << 20) - std::min<uint64_t>(staged_bytes, 64ull << 20)) {
            check(false, "selected scheduled subset exceeds 64 MiB bound");
            break;
        }
        std::vector<uint8_t> sb;
        check(read_range(pack_path, mr.blob_offset, mr.blob_bytes, sb),
              "read selected blob for scheduled staging " + mr.name);
        check(exl3_dense_loader_stage_blob(&attach.dense_loader, mr.layer, mr.role, sb.data(), sb.size(), err),
              "stage selected scheduled blob " + mr.name + " [" + err + "]");
        staged_bytes += mr.blob_bytes;
        ++attach.scheduled_matrices;
    }
    attach.scheduled_bytes = staged_bytes;
    check(attach.scheduled_matrices == specs.size(), "all selected subset matrices staged as scheduled blobs");

    CpuGemmCtx gctx;
    Exl3EngineOps ops;
    ops.ctx = &gctx;
    ops.gemm_f16 = &cpu_gemm;

    // Map layer->binding via resolve_dense_prefill_layer.
    auto binding_of = [&](int64_t layer, const DenseLayerBinding** out, std::string& e) -> bool {
        bool is_exl3 = false;
        return resolve_dense_prefill_layer(wired.dense, layer, out, &is_exl3, e) && is_exl3;
    };

    std::string json_rows;
    bool first_row = true;
    int64_t matrices_total = 0, dequant_total = 0, gemm_total = 0, scheduled_rows = 0;
    bool repeat_all = true;
    for (size_t idx = 0; idx < specs.size(); ++idx) {
        const ManifestRow& mr = specs[idx];
        const DenseLayerBinding* b = nullptr;
        check(binding_of(mr.layer, &b, err), "layer binding exists for " + std::to_string(mr.layer) + " [" + err + "]");
        if (!b) continue;
        const size_t ridx = (size_t) mr.role;
        check(ridx < kDenseProjectionRoles && b->present[ridx],
              "manifest role present in config-derived binding: " + std::string(dense_projection_role_name(mr.role)));
        if (ridx >= kDenseProjectionRoles || !b->present[ridx]) continue;
        const DenseDequantLayout& lay = b->layouts[ridx];
        check(lay.name == mr.name && lay.matrix.shape.k == mr.k && lay.matrix.shape.n == mr.n &&
                  lay.matrix.shape.K == mr.K && lay.matrix.shape.cb == mr.cb &&
                  lay.blob_offset == mr.blob_offset && lay.blob_bytes == mr.blob_bytes,
              "manifest descriptor matches loader/config-derived binding for " + mr.name);
        const uint64_t elems = (uint64_t) mr.k * (uint64_t) mr.n;
        check(elems <= max_elems, "selected matrix within --max-elems for " + mr.name);
        if (elems > max_elems) continue;
        if (!safe_name(mr.name)) { check(false, "unsafe matrix name for work file " + mr.name); continue; }
        std::vector<uint16_t> x = fixed_x(rows, mr.k);
        std::vector<uint16_t> w16((size_t) mr.n * (size_t) mr.k, 0);
        std::vector<float> y((size_t) (rows * mr.n), 0.0f);
        DenseRunStats st;
        bool sched = false;
        check(dispatch_one(wired, ops, b, mr.layer, mr.role, x, rows, w16, y, st, &sched, err),
              "dispatch " + mr.name + " [" + err + "]");
        check(st.dequant_calls == 1 && st.gemm_calls == 1 && st.rows == rows,
              "dequant-once + 1 GEMM for " + mr.name);
        if (sched) ++scheduled_rows;
        // Repeat with fresh buffers/hooks.
        std::vector<uint16_t> w16b((size_t) mr.n * (size_t) mr.k, 0);
        std::vector<float> yb((size_t) (rows * mr.n), 0.0f);
        DenseRunStats st2;
        bool sched2 = false;
        const bool rep_ok = dispatch_one(wired, ops, b, mr.layer, mr.role, x, rows, w16b, yb, st2, &sched2, err);
        const bool rep = rep_ok && st2.dequant_calls == 1 && st2.gemm_calls == 1 &&
                         std::memcmp(w16.data(), w16b.data(), w16.size() * 2u) == 0 &&
                         std::memcmp(y.data(), yb.data(), y.size() * sizeof(float)) == 0;
        check(rep, "repeat dispatch bit-identical for " + mr.name);
        repeat_all = repeat_all && rep;
        const std::string stem = std::to_string(idx) + "_" + mr.name;
        const std::string w_path = workdir + "/" + stem + ".w16";
        const std::string y_path = workdir + "/" + stem + ".y32";
        const std::string x_path = workdir + "/" + stem + ".x16";
        check(write_file(w_path, w16.data(), w16.size() * 2u) && write_file(y_path, y.data(), y.size() * 4u) &&
                  write_file(x_path, x.data(), x.size() * 2u),
              "write parity buffers for " + mr.name);
        ++matrices_total;
        dequant_total += st.dequant_calls;
        gemm_total += st.gemm_calls;
        if (!first_row) json_rows += ",\n";
        first_row = false;
        std::ostringstream js;
        js << "{\"layer\":" << mr.layer << ",\"role\":\"" << dense_projection_role_name(mr.role)
           << "\",\"name\":\"" << json_escape(mr.name) << "\",\"k\":" << mr.k << ",\"n\":" << mr.n
           << ",\"K\":" << mr.K << ",\"cb\":" << mr.cb << ",\"rows\":" << rows
           << ",\"dequant_calls\":" << st.dequant_calls << ",\"gemm_calls\":" << st.gemm_calls
           << ",\"scheduled\":" << (sched ? "true" : "false")
           << ",\"repeat_bitwise\":" << (rep ? "true" : "false")
           << ",\"w16_file\":\"" << json_escape(w_path) << "\",\"y_file\":\"" << json_escape(y_path)
           << "\",\"x_file\":\"" << json_escape(x_path) << "\"}";
        json_rows += js.str();
    }

    // Full MLP sequences per selected layer with complete gate/up/down family.
    std::string json_seqs;
    bool first_seq = true;
    std::vector<int64_t> seq_layers;
    for (const auto& s : specs) {
        if (std::find(seq_layers.begin(), seq_layers.end(), s.layer) == seq_layers.end()) seq_layers.push_back(s.layer);
    }
    auto has_selected_role = [&](int64_t lid, DenseProjectionRole role) {
        for (const auto& s : specs) if (s.layer == lid && s.role == role) return true;
        return false;
    };
    for (int64_t lid : seq_layers) {
        const DenseLayerBinding* b = nullptr;
        if (!binding_of(lid, &b, err) || !b) continue;
        if (!has_selected_role(lid, DenseProjectionRole::MlpGate) ||
            !has_selected_role(lid, DenseProjectionRole::MlpUp) ||
            !has_selected_role(lid, DenseProjectionRole::MlpDown)) continue;
        const auto& lg = b->layouts[(size_t) DenseProjectionRole::MlpGate];
        const auto& lu = b->layouts[(size_t) DenseProjectionRole::MlpUp];
        const auto& ld = b->layouts[(size_t) DenseProjectionRole::MlpDown];
        if (!b->present[(size_t) DenseProjectionRole::MlpGate] || !b->present[(size_t) DenseProjectionRole::MlpUp] ||
            !b->present[(size_t) DenseProjectionRole::MlpDown]) continue;
        const int64_t H = lg.matrix.shape.k, F = lg.matrix.shape.n;
        if (lg.matrix.shape.n != F || lu.matrix.shape.k != H || lu.matrix.shape.n != F ||
            ld.matrix.shape.k != F || ld.matrix.shape.n != H) {
            check(false, "MLP family geometry consistent for layer " + std::to_string(lid));
            continue;
        }
        std::vector<uint16_t> x = fixed_x(rows, H);
        std::vector<uint16_t> wg((size_t) F * H), wu((size_t) F * H), wd((size_t) H * F);
        // Run chunks sequentially (same fixed x rows each chunk; parity product only depends on weights/input).
        std::vector<float> yg((size_t) (rows * F)), yu((size_t) (rows * F)), yd((size_t) (rows * H));
        int64_t sdeq = 0, sgemm = 0;
        bool seq_rep = true;
        for (int64_t c = 0; c < chunks; ++c) {
            DenseRunStats sg, su, sd;
            bool s1 = false, s2 = false, s3 = false;
            check(dispatch_one(wired, ops, b, lid, DenseProjectionRole::MlpGate, x, rows, wg, yg, sg, &s1, err),
                  "MLP gate sequence dispatch layer " + std::to_string(lid) + " [" + err + "]");
            check(dispatch_one(wired, ops, b, lid, DenseProjectionRole::MlpUp, x, rows, wu, yu, su, &s2, err),
                  "MLP up sequence dispatch layer " + std::to_string(lid) + " [" + err + "]");
            std::vector<uint16_t> h16((size_t) (rows * F));
            for (int64_t r = 0; r < rows; ++r)
                for (int64_t j = 0; j < F; ++j) {
                    const float g = yg[(size_t) (r * F + j)], u = yu[(size_t) (r * F + j)];
                    h16[(size_t) (r * F + j)] = strata::kernels::f16_from_f32(g / (1.0f + std::exp(-g)) * u);
                }
            check(dispatch_one(wired, ops, b, lid, DenseProjectionRole::MlpDown, h16, rows, wd, yd, sd, &s3, err),
                  "MLP down sequence dispatch layer " + std::to_string(lid) + " [" + err + "]");
            check(sg.dequant_calls == 1 && sg.gemm_calls == 1 && su.dequant_calls == 1 && su.gemm_calls == 1 &&
                      sd.dequant_calls == 1 && sd.gemm_calls == 1,
                  "MLP sequence dequant-once + 1 GEMM per matrix/chunk layer " + std::to_string(lid));
            sdeq += sg.dequant_calls + su.dequant_calls + sd.dequant_calls;
            sgemm += sg.gemm_calls + su.gemm_calls + sd.gemm_calls;
            // repeat down dispatch bitwise on first chunk
            if (c == 0) {
                std::vector<uint16_t> wd2((size_t) H * F);
                std::vector<float> yd2((size_t) (rows * H));
                DenseRunStats sd2;
                bool s4 = false;
                const bool ok2 = dispatch_one(wired, ops, b, lid, DenseProjectionRole::MlpDown, h16, rows, wd2, yd2, sd2, &s4, err);
                seq_rep = ok2 && std::memcmp(wd.data(), wd2.data(), wd.size() * 2u) == 0 &&
                          std::memcmp(yd.data(), yd2.data(), yd.size() * sizeof(float)) == 0;
                check(seq_rep, "MLP sequence down repeat bit-identical layer " + std::to_string(lid));
            }
        }
        const std::string y_path = workdir + "/seq_" + std::to_string(lid) + ".y32";
        const std::string x_path = workdir + "/seq_" + std::to_string(lid) + ".x16";
        check(write_file(y_path, yd.data(), yd.size() * 4u) && write_file(x_path, x.data(), x.size() * 2u),
              "write MLP sequence buffers layer " + std::to_string(lid));
        if (!first_seq) json_seqs += ",\n";
        first_seq = false;
        std::ostringstream js;
        js << "{\"layer\":" << lid << ",\"k\":" << H << ",\"n\":" << H << ",\"ff\":" << F << ",\"rows\":" << rows
           << ",\"chunks\":" << chunks << ",\"dequant_calls\":" << sdeq << ",\"gemm_calls\":" << sgemm
           << ",\"repeat_bitwise\":" << (seq_rep ? "true" : "false")
           << ",\"y_file\":\"" << json_escape(y_path) << "\",\"x_file\":\"" << json_escape(x_path) << "\"}";
        json_seqs += js.str();
    }

    // Default-off / non-EXL3 fallback bit-identical check.
    bool non_exl3_bit_identical = false;
    {
        std::vector<uint16_t> xin = fixed_x(rows, 128);
        std::vector<uint16_t> win((size_t) 128 * 128, 0x3c00);
        std::vector<float> ybase((size_t) (rows * 128), 0.0f);
        cpu_gemm(&gctx, xin.data(), win.data(), ybase.data(), rows, 128, 128, nullptr);
        std::vector<float> yoff = ybase;
        bool handled = true;
        Exl3EngineOps o2 = ops;
        std::string e2;
        const bool ok = try_dispatch_dense_callsite(nullptr, 0, DenseProjectionRole::MlpGate, xin.data(), yoff.data(),
                                                    rows, 0, 0, nullptr, 0, nullptr, o2, nullptr, &handled, e2) &&
                        !handled && yoff == ybase;
        non_exl3_bit_identical = ok;
        check(ok, "default-off non-EXL3 fallback bit-identical");
    }

    // Probe fail-closed negctls.
    std::vector<std::pair<std::string, bool>> negs;
    auto neg = [&](const std::string& name, bool refused) {
        negs.emplace_back(name, refused);
        check(refused, "negctl " + name + " refused fail-closed");
    };
    {
        Lfm3ModelAttach bad;
        std::string e;
        neg("missing_pack", !load_lfm3_model_attach(workdir + "/missing.exl3pack", bad, e));
        // truncated copy
        std::string raw;
        { std::ifstream f(pack_path, std::ios::binary);
          raw.assign((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>()); }
        const std::string trunc = workdir + "/trunc_probe.exl3pack";
        { std::ofstream f(trunc, std::ios::binary); f.write(raw.data(), (std::streamsize) (raw.size() / 2)); }
        neg("truncated_pack", !load_lfm3_model_attach(trunc, bad, e));
        // missing matrix name in resolve hook
        const uint8_t* rb = nullptr; uint64_t rbn = 0;
        neg("missing_descriptor", !wired.dense.resolve_dense(wired.dense.ctx, "__missing_matrix__", &rb, &rbn));
        // short scheduled blob refused at dispatch (on first selected row)
        if (!specs.empty() && specs[0].blob_bytes > 1) {
            const DenseLayerBinding* b = nullptr;
            std::string e2;
            bool okb = binding_of(specs[0].layer, &b, e2);
            bool refused = false;
            if (okb && b && b->present[(size_t) specs[0].role]) {
                const DenseDequantLayout& lay = b->layouts[(size_t) specs[0].role];
                std::vector<uint8_t> shortb(lay.blob_bytes - 1, 0);
                std::vector<uint16_t> xx = fixed_x(rows, specs[0].k);
                std::vector<uint16_t> ww((size_t) (specs[0].n * specs[0].k), 0);
                std::vector<float> yy((size_t) (rows * specs[0].n), 0.0f);
                DenseProjectionRun run;
                run.layer = specs[0].layer; run.role = specs[0].role; run.binding = b; run.rows = rows;
                run.x = xx.data(); run.w16 = ww.data(); run.w_capacity_bytes = ww.size() * 2u; run.y = yy.data();
                run.scheduled_blob = shortb.data(); run.scheduled_blob_bytes = shortb.size();
                DenseRunStats st;
                std::string e3;
                refused = !dispatch_dense_projection(run, wired.dense, ops, &st, e3) &&
                          e3.find("shorter") != std::string::npos;
            }
            neg("short_scheduled_blob", refused);
        }
    }

    bool neg_ok = true;
    for (const auto& kv : negs) neg_ok = neg_ok && kv.second;
    const bool ok = g_fails == 0 && non_exl3_bit_identical && repeat_all && neg_ok;
    if (!receipt_path.empty()) {
        std::ofstream r(receipt_path);
        if (r) {
            r << "{\n \"kind\": \"exl3_lfm3_model_attach_probe\",\n \"ok\": " << (ok ? "true" : "false")
              << ",\n \"checks\": " << g_checks << ",\n \"failed\": " << g_fails
              << ",\n \"error\": \"" << json_escape(g_first_fail) << "\",\n \"rows\": [\n" << json_rows
              << "\n ],\n \"sequences\": [\n" << json_seqs
              << "\n ],\n \"default_scheduled_matrices\": " << default_scheduled
              << ",\n \"scheduled_matrices\": " << attach.scheduled_matrices
              << ",\n \"scheduled_bytes\": " << attach.scheduled_bytes
              << ",\n \"scheduled_rows\": " << scheduled_rows
              << ",\n \"matrices\": " << matrices_total << ",\n \"chunks\": " << chunks
              << ",\n \"dequant_calls\": " << dequant_total << ",\n \"gemm_calls\": " << gemm_total
              << ",\n \"repeat_bitwise\": " << (repeat_all ? "true" : "false")
              << ",\n \"non_exl3_bit_identical\": " << (non_exl3_bit_identical ? "true" : "false")
              << ",\n \"expert_host_wired\": " << (wired.has_expert ? "true" : "false")
              << ",\n \"negctls\": {\"ok\": " << (neg_ok ? "true" : "false") << ", \"cases\": [";
            for (size_t i = 0; i < negs.size(); ++i)
                r << (i ? ", " : "") << "{\"name\": \"" << negs[i].first << "\", \"ok\": "
                  << (negs[i].second ? "true" : "false") << "}";
            r << "]}\n}\n";
        }
    }
    std::printf("exl3_lfm3_model_attach_probe: rows=%zu seqs=%zu checks=%d failed=%d scheduled_staged=%u "
                "scheduled_rows=%lld matrices=%lld dequant=%lld gemm=%lld\n", specs.size(), seq_layers.size(),
                g_checks, g_fails, attach.scheduled_matrices, (long long) scheduled_rows, (long long) matrices_total,
                (long long) dequant_total, (long long) gemm_total);
    return ok ? 0 : 1;
}
