// tools/exl3_qfn_model_attach_probe.cpp - synthetic QFN/qwen4exp canonical pack model-attach parity probe
// (card a2b5a8, exl3-qfn-expert-mixed-attach).  Host-only, NO real weights/downloads/GPU.
//
// Loads a deterministic synthetic QFN canonical pack through load_qfn_model_attach() (config-derived geometry,
// dense loader host + bounded scheduled blobs, canonical expert_layouts v8 mixed-rate expert host), drives:
//   * the fixed dense subset manifest (shared-expert gate/up/down + attention q/k/v/o) through the merged
//     dispatch_dense_projection seam (scheduled blob preferred; CPU reference dequant-once + FP16 GEMM),
//   * the expert seam (layer0 mixed-rate expert1 + layer1 expert1) through dispatch_exl3_prefill_seam (host CPU
//     reference hooks), dumping engine-layout weights (gu16/down16) and outputs for independent numpy reference
//     parity computed by tools/exl3_qfn_model_attach.py (dequant <= 1e-3, GEMM <= 2e-2, dequant-once, repeat
//     bitwise, scheduled path bitwise exact, short scheduled blob refused fail-closed),
// and records setup_s / threads (parallel dense+expert blob prefetch with 2 std::thread workers).
#include "strata/exl3_loader.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/prefill/exl3_dense_dispatch.hpp"
#include "strata/prefill/exl3_dense_wiring.hpp"
#include "strata/prefill/exl3_qfn_model_attach.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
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

}  // namespace

int main(int argc, char** argv) {
    const auto t0 = std::chrono::steady_clock::now();
    std::string pack_path, manifest_path, workdir, receipt_path;
    int64_t rows = 2;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--pack" && i + 1 < argc) pack_path = argv[++i];
        else if (a == "--manifest" && i + 1 < argc) manifest_path = argv[++i];
        else if (a == "--workdir" && i + 1 < argc) workdir = argv[++i];
        else if (a == "--receipt" && i + 1 < argc) receipt_path = argv[++i];
        else if (a == "--rows" && i + 1 < argc) rows = std::atoll(argv[++i]);
        else {
            std::fprintf(stderr, "usage: %s --pack PACK --manifest TSV --workdir DIR --receipt JSON [--rows T]\n",
                         argv[0]);
            return 2;
        }
    }
    if (pack_path.empty() || manifest_path.empty() || workdir.empty() || receipt_path.empty() || rows <= 0) {
        std::fprintf(stderr, "probe: required args missing/invalid\n");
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
    check(!specs.empty(), "fixed dense subset manifest contains at least one matrix row");

    std::string err;
    QfnModelAttach attach;
    QfnAttachOptions opts;
    opts.stage_scheduled_blobs = true;
    opts.max_scheduled_matrices = 8;
    opts.max_scheduled_bytes = 64ull << 20;
    check(load_qfn_model_attach(pack_path, attach, err, opts), "load_qfn_model_attach pack [" + err + "]");
    check(attach.has_dense && attach.has_expert && attach.expert_bindings.size() == 2,
          "attach wires dense + expert_layouts for both configured QFN layers");
    check(attach.mixed_family_layers == 2 && attach.non_uniform_expert_layers >= 1,
          "mixed-family + non-uniform v8 layout recorded");
    QfnWiredHosts wired;
    check(wire_qfn_model_attach(&attach, wired, err), "wire_qfn_model_attach [" + err + "]");
    check(wired.has_dense && wired.has_expert, "dense + expert hosts wired");

    // Parallel setup (2 threads): prefetch the dense subset blobs and the expert target blobs concurrently.
    std::vector<std::vector<uint8_t>> dense_blobs(specs.size());
    bool dense_read_ok = true;
    const int64_t targets[2][2] = {{0, 1}, {1, 1}};
    std::vector<std::vector<uint8_t>> expert_blobs(2);
    bool expert_read_ok = true;
    {
        std::thread td([&] {
            for (size_t i = 0; i < specs.size(); ++i) {
                if (!read_range(pack_path, specs[i].blob_offset, specs[i].blob_bytes, dense_blobs[i])) {
                    dense_read_ok = false;
                    return;
                }
            }
        });
        std::thread te([&] {
            for (int t = 0; t < 2; ++t) {
                const Exl3PrefillLayerBinding* b = nullptr;
                for (const auto& cand : attach.expert_bindings)
                    if (cand.layer == targets[t][0]) b = &cand;
                if (!b) { expert_read_ok = false; return; }
                const auto& rec = b->v8_table.experts[(size_t) targets[t][1]];
                if (!read_range(pack_path, rec.offset, rec.blob_bytes, expert_blobs[t])) {
                    expert_read_ok = false;
                    return;
                }
            }
        });
        td.join();
        te.join();
    }
    const int setup_threads = 2;
    check(dense_read_ok && expert_read_ok, "parallel prefetch of dense + expert blobs");
    // Stage exactly the deterministic manifest subset as scheduled blobs.
    attach.dense_loader.staged.clear();
    attach.scheduled_matrices = 0;
    attach.scheduled_bytes = 0;
    uint64_t staged_bytes = 0;
    for (size_t i = 0; i < specs.size(); ++i) {
        check(exl3_dense_loader_stage_blob(&attach.dense_loader, specs[i].layer, specs[i].role,
                                           dense_blobs[i].data(), dense_blobs[i].size(), err),
              "stage selected scheduled dense blob " + specs[i].name + " [" + err + "]");
        staged_bytes += dense_blobs[i].size();
    }
    attach.scheduled_bytes = staged_bytes;
    attach.scheduled_matrices = specs.size();
    check(attach.scheduled_matrices == specs.size(), "all selected dense subset matrices staged as scheduled blobs");
    double setup_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (!(setup_s > 0.0)) setup_s = 1e-9;

    CpuGemmCtx gctx;
    Exl3EngineOps ops;
    ops.ctx = &gctx;
    ops.gemm_f16 = &cpu_gemm;

    // ---- dense subset parity rows --------------------------------------------------------------------------
    std::string dense_rows_json;
    bool first_row = true;
    bool dense_repeat = true;
    int64_t dense_dq = 0, dense_gm = 0, scheduled_rows = 0;
    for (size_t idx = 0; idx < specs.size(); ++idx) {
        const ManifestRow& mr = specs[idx];
        const DenseLayerBinding* b = nullptr;
        bool is_ex = false;
        check(resolve_dense_prefill_layer(wired.dense, mr.layer, &b, &is_ex, err) && is_ex && b,
              "layer binding exists for " + std::to_string(mr.layer) + " [" + err + "]");
        if (!b) continue;
        const size_t ridx = (size_t) mr.role;
        check(ridx < kDenseProjectionRoles && b->present[ridx], "manifest role present: " + mr.name);
        if (ridx >= kDenseProjectionRoles || !b->present[ridx]) continue;
        const DenseDequantLayout& lay = b->layouts[ridx];
        check(lay.name == mr.name && lay.matrix.shape.k == mr.k && lay.matrix.shape.n == mr.n &&
                  lay.matrix.shape.K == mr.K && lay.matrix.shape.cb == mr.cb &&
                  lay.blob_offset == mr.blob_offset && lay.blob_bytes == mr.blob_bytes,
              "manifest descriptor matches attach binding for " + mr.name);
        if (!safe_name(mr.name)) { check(false, "unsafe matrix name for work file " + mr.name); continue; }
        std::vector<uint16_t> x = fixed_x(rows, mr.k);
        auto dispatch_one = [&](std::vector<uint16_t>& w16, std::vector<float>& y, DenseRunStats& st,
                                bool& sched, std::string& derr) -> bool {
            const uint8_t* sb = nullptr;
            uint64_t sbb = 0;
            derr.clear();
            if (!wired.dense.scheduled_dense_blob ||
                !wired.dense.scheduled_dense_blob(wired.dense.ctx, mr.layer, mr.role, &sb, &sbb)) {
                derr = "scheduled_dense_blob hook failed";
                return false;
            }
            DenseProjectionRun run;
            run.layer = mr.layer; run.role = mr.role; run.binding = b; run.rows = rows;
            run.x = x.data(); run.w16 = w16.data(); run.w_capacity_bytes = w16.size() * 2u; run.y = y.data();
            run.scheduled_blob = (sb && sbb) ? sb : nullptr;
            run.scheduled_blob_bytes = (sb && sbb) ? sbb : 0;
            sched = (run.scheduled_blob != nullptr);
            return dispatch_dense_projection(run, wired.dense, ops, &st, derr);
        };
        std::vector<uint16_t> w16((size_t) (mr.n * mr.k), 0);
        std::vector<float> y((size_t) (rows * mr.n), 0.0f);
        DenseRunStats st;
        bool sched = false;
        std::string derr;
        const bool dok = dispatch_one(w16, y, st, sched, derr);
        check(dok && st.dequant_calls == 1 && st.gemm_calls == 1 && st.rows == rows && gctx.calls >= 1,
              "dense dispatch dequant-once + 1 GEMM for " + mr.name + " [" + derr + "]");
        if (sched) ++scheduled_rows;
        dense_dq += st.dequant_calls;
        dense_gm += st.gemm_calls;
        std::vector<uint16_t> w16b((size_t) (mr.n * mr.k), 0);
        std::vector<float> yb((size_t) (rows * mr.n), 0.0f);
        DenseRunStats st2;
        bool sched2 = false;
        std::string derr2;
        const bool rep = dispatch_one(w16b, yb, st2, sched2, derr2);
        const bool row_rep = rep && st2.dequant_calls == 1 && st2.gemm_calls == 1 &&
                             std::memcmp(w16.data(), w16b.data(), w16.size() * 2u) == 0 &&
                             std::memcmp(y.data(), yb.data(), y.size() * sizeof(float)) == 0;
        dense_repeat = dense_repeat && row_rep;
        const std::string stem = std::to_string(idx) + "_" + mr.name;
        const std::string w_path = workdir + "/" + stem + ".w16";
        const std::string y_path = workdir + "/" + stem + ".y32";
        const std::string x_path = workdir + "/" + stem + ".x16";
        check(write_file(w_path, w16.data(), w16.size() * 2u) && write_file(y_path, y.data(), y.size() * 4u) &&
                  write_file(x_path, x.data(), x.size() * 2u),
              "write dense parity buffers for " + mr.name);
        std::ostringstream js;
        if (!first_row) dense_rows_json += ",\n";
        first_row = false;
        js << "  {\"layer\": " << mr.layer << ", \"role\": \"" << dense_projection_role_name(mr.role)
           << "\", \"name\": \"" << json_escape(mr.name) << "\", \"k\": " << mr.k << ", \"n\": " << mr.n
           << ", \"K\": " << mr.K << ", \"cb\": " << mr.cb << ", \"rows\": " << rows
           << ", \"dequant_calls\": " << st.dequant_calls << ", \"gemm_calls\": " << st.gemm_calls
           << ", \"repeat_bitwise\": " << (row_rep ? "true" : "false") << ", \"scheduled_used\": "
           << (sched ? "true" : "false") << ", \"w16_file\": \"" << json_escape(w_path)
           << "\", \"y_file\": \"" << json_escape(y_path) << "\", \"x_file\": \"" << json_escape(x_path)
           << "\", \"ok\": " << ((dok && row_rep) ? "true" : "false") << "}";
        dense_rows_json += js.str();
    }
    check(scheduled_rows == (int64_t) specs.size(), "scheduled blob path preferred for every dense subset matrix");

    // ---- expert seam parity rows (mixed-rate layer0 expert1 + layer1 expert1) --------------------------------
    std::string expert_rows_json;
    bool first_erow = true;
    bool expert_repeat = true;
    int64_t expert_dq = 0, expert_gm = 0, expert_sw = 0;
    {
        const int64_t N = 256, F = 128;
        const Exl3PromptHooks cpu_hooks = make_host_prompt_hooks(&attach.expert_cpu_ctx);
        Exl3EngineOps eops;
        eops.ctx = &attach.expert_cpu_ctx;
        eops.gemm_f16 = cpu_hooks.gemm_f16;
        eops.swiglu_interleaved = cpu_hooks.swiglu_interleaved;
        check(eops.gemm_f16 != nullptr && eops.swiglu_interleaved != nullptr, "expert host CPU hooks present");
        for (int t = 0; t < 2; ++t) {
            const int64_t layer = targets[t][0], expert = targets[t][1];
            const Exl3PrefillLayerBinding* binding = nullptr;
            for (const auto& b : attach.expert_bindings) if (b.layer == layer) binding = &b;
            check(binding != nullptr, "expert binding found layer " + std::to_string(layer));
            if (!binding) continue;
            std::vector<uint16_t> x = fixed_x(rows, N);
            auto make_run = [&](std::vector<uint16_t>& gu16, std::vector<uint16_t>& down16,
                                std::vector<float>& gu_acc, std::vector<uint16_t>& h16,
                                std::vector<float>& down_acc, const uint8_t* sched, uint64_t sched_bytes) {
                Exl3SeamRun r;
                r.layer = layer; r.binding = binding; r.expert = expert;
                r.n_embd = N; r.n_ff = F; r.routed_rows = rows;
                r.x = x.data(); r.gu16 = gu16.data(); r.down16 = down16.data();
                r.gu_acc = gu_acc.data(); r.h16 = h16.data(); r.down_acc = down_acc.data();
                r.gu_capacity_bytes = gu16.size() * 2u; r.down_capacity_bytes = down16.size() * 2u;
                r.scheduled_blob = sched; r.scheduled_blob_bytes = sched ? sched_bytes : 0;
                return r;
            };
            std::vector<uint16_t> gu16((size_t) (2 * F * N), 0), down16((size_t) (N * F), 0);
            std::vector<uint16_t> h16((size_t) (rows * F), 0);
            std::vector<float> gu_acc((size_t) (rows * 2 * F), 0.0f), down_acc((size_t) (rows * N), 0.0f);
            Exl3SeamRun run = make_run(gu16, down16, gu_acc, h16, down_acc, nullptr, 0);
            PromptRunStats st;
            const bool dok = dispatch_exl3_prefill_seam(Exl3PrefillSeam::PerExpertCompute, wired.expert, eops,
                                                        run, &st, err);
            check(dok && st.dequant_calls == 1 && st.gemm_calls == 2 && st.swiglu_calls == 1 &&
                      st.blob_bytes == (int64_t) binding->experts[(size_t) expert].blob_bytes,
                  "expert seam resolver dispatch layer " + std::to_string(layer) + " expert " +
                      std::to_string(expert) + " [" + err + "]");
            expert_dq += st.dequant_calls;
            expert_gm += st.gemm_calls;
            expert_sw += st.swiglu_calls;
            // Repeat bit-identical.
            std::vector<uint16_t> gu16b((size_t) (2 * F * N), 0), down16b((size_t) (N * F), 0);
            std::vector<uint16_t> h16b((size_t) (rows * F), 0);
            std::vector<float> gu_accb((size_t) (rows * 2 * F), 0.0f), down_accb((size_t) (rows * N), 0.0f);
            Exl3SeamRun runb = make_run(gu16b, down16b, gu_accb, h16b, down_accb, nullptr, 0);
            PromptRunStats stb;
            const bool rep = dispatch_exl3_prefill_seam(Exl3PrefillSeam::PerExpertCompute, wired.expert, eops,
                                                        runb, &stb, err);
            const bool row_rep = rep && stb.dequant_calls == 1 && stb.gemm_calls == 2 &&
                                 std::memcmp(gu16.data(), gu16b.data(), gu16.size() * 2u) == 0 &&
                                 std::memcmp(down16.data(), down16b.data(), down16.size() * 2u) == 0 &&
                                 std::memcmp(down_acc.data(), down_accb.data(), down_acc.size() * sizeof(float)) == 0;
            expert_repeat = expert_repeat && row_rep;
            // Scheduled blob path must be bitwise identical to the resolver path.
            std::vector<uint16_t> gu16s((size_t) (2 * F * N), 0), down16s((size_t) (N * F), 0);
            std::vector<uint16_t> h16s((size_t) (rows * F), 0);
            std::vector<float> gu_accs((size_t) (rows * 2 * F), 0.0f), down_accs((size_t) (rows * N), 0.0f);
            Exl3SeamRun runs = make_run(gu16s, down16s, gu_accs, h16s, down_accs, expert_blobs[(size_t) t].data(),
                                        expert_blobs[(size_t) t].size());
            PromptRunStats sts;
            const bool sres = dispatch_exl3_prefill_seam(Exl3PrefillSeam::PerExpertCompute, wired.expert, eops,
                                                         runs, &sts, err);
            const bool scheduled_bitwise = sres && sts.dequant_calls == 1 && sts.gemm_calls == 2 &&
                                           std::memcmp(down_acc.data(), down_accs.data(),
                                                       down_acc.size() * sizeof(float)) == 0;
            check(scheduled_bitwise, "expert seam scheduled blob path bitwise exact vs resolver");
            const std::string stem = "expert_" + std::to_string(layer) + "_" + std::to_string(expert);
            const std::string gu_p = workdir + "/" + stem + ".gu16";
            const std::string dn_p = workdir + "/" + stem + ".down16";
            const std::string x_p = workdir + "/" + stem + ".x16";
            const std::string y_p = workdir + "/" + stem + ".y32";
            check(write_file(gu_p, gu16.data(), gu16.size() * 2u) &&
                      write_file(dn_p, down16.data(), down16.size() * 2u) &&
                      write_file(x_p, x.data(), x.size() * 2u) &&
                      write_file(y_p, down_acc.data(), down_acc.size() * 4u),
                  "write expert parity buffers for " + stem);
            std::ostringstream js;
            if (!first_erow) expert_rows_json += ",\n";
            first_erow = false;
            js << "  {\"layer\": " << layer << ", \"expert\": " << expert << ", \"n_embd\": " << N
               << ", \"n_ff\": " << F << ", \"blob_bytes\": " << binding->experts[(size_t) expert].blob_bytes
               << ", \"rows\": " << rows << ", \"dequant_calls\": " << st.dequant_calls
               << ", \"gemm_calls\": " << st.gemm_calls << ", \"swiglu_calls\": " << st.swiglu_calls
               << ", \"repeat_bitwise\": " << (row_rep ? "true" : "false")
               << ", \"scheduled_path_bitwise\": " << (scheduled_bitwise ? "true" : "false")
               << ", \"x_file\": \"" << json_escape(x_p) << "\", \"gu16_file\": \"" << json_escape(gu_p)
               << "\", \"down16_file\": \"" << json_escape(dn_p) << "\", \"y_file\": \"" << json_escape(y_p)
               << "\", \"ok\": " << ((dok && row_rep && scheduled_bitwise) ? "true" : "false") << "}";
            expert_rows_json += js.str();
        }
    }

    // ---- probe-level fail-closed negctls ------------------------------------------------------------------
    std::vector<std::pair<std::string, bool>> negs;
    auto neg = [&](const std::string& name, bool refused) {
        negs.emplace_back(name, refused);
        check(refused, "probe negctl " + name + " refused fail-closed");
    };
    {
        // Short scheduled dense blob refused at dispatch.
        const ManifestRow& mr = specs[0];
        const DenseLayerBinding* b = nullptr;
        bool is_ex = false;
        check(resolve_dense_prefill_layer(wired.dense, mr.layer, &b, &is_ex, err) && is_ex && b,
              "dense binding for short-blob negctl");
        std::vector<uint8_t> short_blob = dense_blobs[0];
        if (!short_blob.empty()) short_blob.pop_back();
        std::vector<uint16_t> x = fixed_x(rows, mr.k);
        std::vector<uint16_t> w16((size_t) (mr.n * mr.k), 0);
        std::vector<float> y((size_t) (rows * mr.n), 0.0f);
        DenseRunStats st;
        std::string e2;
        bool refused = true;
        if (b) {
            DenseProjectionRun run;
            run.layer = mr.layer; run.role = mr.role; run.binding = b; run.rows = rows;
            run.x = x.data(); run.w16 = w16.data(); run.w_capacity_bytes = w16.size() * 2u; run.y = y.data();
            run.scheduled_blob = short_blob.data(); run.scheduled_blob_bytes = short_blob.size();
            refused = !dispatch_dense_projection(run, wired.dense, ops, &st, e2);
        }
        neg("short_scheduled_blob_dense", refused);
    }
    {
        // Short scheduled expert blob refused at dispatch.
        const int64_t layer = targets[0][0], expert = targets[0][1];
        const Exl3PrefillLayerBinding* binding = nullptr;
        for (const auto& b : attach.expert_bindings) if (b.layer == layer) binding = &b;
        const int64_t N = 256, F = 128;
        std::vector<uint16_t> x = fixed_x(rows, N);
        std::vector<uint16_t> gu16((size_t) (2 * F * N), 0), down16((size_t) (N * F), 0);
        std::vector<uint16_t> h16((size_t) (rows * F), 0);
        std::vector<float> gu_acc((size_t) (rows * 2 * F), 0.0f), down_acc((size_t) (rows * N), 0.0f);
        std::vector<uint8_t> short_blob = expert_blobs[0];
        if (!short_blob.empty()) short_blob.pop_back();
        bool refused = true;
        if (binding) {
            const Exl3PromptHooks cpu_hooks = make_host_prompt_hooks(&attach.expert_cpu_ctx);
            Exl3EngineOps eops;
            eops.ctx = &attach.expert_cpu_ctx;
            eops.gemm_f16 = cpu_hooks.gemm_f16;
            eops.swiglu_interleaved = cpu_hooks.swiglu_interleaved;
            Exl3SeamRun r;
            r.layer = layer; r.binding = binding; r.expert = expert;
            r.n_embd = N; r.n_ff = F; r.routed_rows = rows;
            r.x = x.data(); r.gu16 = gu16.data(); r.down16 = down16.data();
            r.gu_acc = gu_acc.data(); r.h16 = h16.data(); r.down_acc = down_acc.data();
            r.gu_capacity_bytes = gu16.size() * 2u; r.down_capacity_bytes = down16.size() * 2u;
            r.scheduled_blob = short_blob.data(); r.scheduled_blob_bytes = short_blob.size();
            PromptRunStats st;
            std::string e2;
            refused = !dispatch_exl3_prefill_seam(Exl3PrefillSeam::PerExpertCompute, wired.expert, eops, r, &st, e2);
        }
        neg("short_scheduled_blob_expert", refused);
    }
    {
        const uint8_t* b = nullptr;
        uint64_t n = 0;
        neg("missing_expert_target",
            !wired.expert.resolve_expert(wired.expert.ctx, 99, 0, &b, &n));
    }
    bool probe_negs_ok = true;
    for (const auto& kv : negs) probe_negs_ok = probe_negs_ok && kv.second;

    const bool ok = g_fails == 0 && dense_repeat && expert_repeat && probe_negs_ok;
    if (!receipt_path.empty()) {
        std::ofstream r(receipt_path);
        if (r) {
            const QfnModelConfig& c = attach.config;
            r << "{\n \"kind\": \"exl3_qfn_model_attach_probe\",\n \"ok\": " << (ok ? "true" : "false")
              << ",\n \"checks\": " << g_checks << ",\n \"failed\": " << g_fails
              << ",\n \"error\": \"" << json_escape(g_first_fail) << "\""
              << ",\n \"setup_s\": " << setup_s << ",\n \"threads\": " << setup_threads
              << ",\n \"model_config\": {\"model_type\": \"qwen4exp\", \"n_embd\": " << c.hidden_size
              << ", \"q_dim\": " << c.num_attention_heads * c.head_dim
              << ", \"kv_dim\": " << c.num_key_value_heads * c.head_dim
              << ", \"n_ff\": " << c.intermediate_size << ", \"num_hidden_layers\": " << c.num_hidden_layers
              << ", \"num_experts\": " << c.num_experts << "}"
              << ",\n \"scheduled_staged\": " << attach.scheduled_matrices
              << ",\n \"dense_repeat_bitwise\": " << (dense_repeat ? "true" : "false")
              << ",\n \"expert_repeat_bitwise\": " << (expert_repeat ? "true" : "false")
              << ",\n \"dense_dequant_calls\": " << dense_dq << ",\n \"dense_gemm_calls\": " << dense_gm
              << ",\n \"expert_dequant_calls\": " << expert_dq << ",\n \"expert_gemm_calls\": " << expert_gm
              << ",\n \"expert_swiglu_calls\": " << expert_sw
              << ",\n \"dense_rows\": [\n" << dense_rows_json << "\n ],"
              << "\n \"expert_rows\": [\n" << expert_rows_json << "\n ],"
              << "\n \"negctls\": {\"ok\": " << (probe_negs_ok ? "true" : "false") << ", \"cases\": [";
            for (size_t i = 0; i < negs.size(); ++i)
                r << (i ? ", " : "") << "{\"name\": \"" << negs[i].first << "\", \"ok\": "
                  << (negs[i].second ? "true" : "false") << "}";
            r << "]}\n}\n";
        }
    }
    std::printf("exl3_qfn_model_attach_probe: checks=%d failed=%d dense_rows=%zu expert_rows=2 setup_s=%.4f "
                "threads=%d ok=%d\n", g_checks, g_fails, specs.size(), setup_s, setup_threads, ok ? 1 : 0);
    return ok ? 0 : 1;
}
