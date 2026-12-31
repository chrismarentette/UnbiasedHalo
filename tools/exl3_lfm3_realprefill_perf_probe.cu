// tools/exl3_lfm3_realprefill_perf_probe.cu - clean-MEASURE perf probe for card 45513a
// (exl3-dense-realprefill-perf).  GPU-only (gfx1151/hipBLAS); NEVER run outside a node2 MEASURE isolation
// window.  Compares the dense-EXL3 projection path against the dense/BF16 reference on the existing canonical
// W1 lfm3_q4.exl3pack (NO downloads, NO quant change, read-only pack access):
//   * Arm A (dense-EXL3): per selected matrix per forward, device dequant-once (exl3_dense_dequant_f16 Wave32
//     hook, EXL3 blob stays resident on device) -> FP16 weight w16[n][k] -> hipblasGemmEx FP16 GEMM (FP32 acc);
//   * Arm B (dense/BF16 reference): the same matrix blobs materialized ONCE at load into dense BF16 weight
//     tensors on device (device dequant + f16->bf16 kernel) -> hipblasGemmEx BF16 GEMM (FP32 acc, no dequant per
//     forward).
// Report separately: load_s (arm A EXL3 blob device load; arm B extra dense BF16 materialization), prefill_tok_s
// (T=pp_tokens fixed prompt family, prefill_repeats frozen repeats) and decode_tok_s (T=1, decode_steps frozen
// steps), plus per-matrix arm parity (max_rel <= 2e-2, finite) and repeat bitwise on the parity subset/all matrices
// at parity_tokens and dequant-once/gemm counters (M per forward).  Numeric token/logit parity (token_parity OR
// logits_rel <= 1e-3, repeat bitwise, SUVA/quality unchanged) is enforced by the unchanged card 30685a parity tool
// in the same pass; this probe does NOT change quantization, arithmetic order, or pack bytes.
//
// Planted negative controls (compile with -D... -> binary MUST exit rc=1):
//   STRATA_NEGCTL_EXL3_LFM3_PERF_ALLOW_BAD_SELECTION
//   STRATA_NEGCTL_EXL3_LFM3_PERF_SKIP_FINITE
//   STRATA_NEGCTL_EXL3_LFM3_PERF_SKIP_ARM_PARITY
//   STRATA_NEGCTL_EXL3_LFM3_PERF_SKIP_REPEAT_BITWISE
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#include "strata/exl3_loader.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/exl3_dense_dequant_f16.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/prefill/exl3_dense_dispatch.hpp"
#include "strata/prefill/exl3_integration.hpp"

using namespace strata::prefill::exl3;
using strata::kernels::bf16_from_f32;
using strata::kernels::f16_from_f32;
using strata::kernels::f32_from_bf16;
using strata::kernels::f32_from_f16;
using strata::kernels::exl3_dense::DeviceDequantCtx;
using strata::kernels::exl3_dense::device_dequant_hook;
using strata::kernels::exl3_dense::dequant_dense_f16_device;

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

double now_s() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

bool hip_ok(hipError_t e, const char* what) {
    if (e == hipSuccess) return true;
    std::fprintf(stderr, "HIP FAIL %s: %s\n", what, hipGetErrorString(e));
    return false;
}

// ---- selection manifest (simple frozen text format written by tools/exl3_lfm3_realprefill_perf.py) -----------
struct Selection {
    int64_t pp_tokens = 0, prefill_repeats = 0, decode_steps = 0, parity_tokens = 0;
    std::vector<std::string> matrices;
};

bool selection_valid(const Selection& s, std::string& err) {
    err.clear();
#ifdef STRATA_NEGCTL_EXL3_LFM3_PERF_ALLOW_BAD_SELECTION
    (void) s;
    return true;
#else
    if (s.pp_tokens < 1 || s.pp_tokens > 1024) { err = "selection pp_tokens out of range"; return false; }
    if (s.prefill_repeats < 1 || s.prefill_repeats > 256) { err = "selection prefill_repeats out of range"; return false; }
    if (s.decode_steps < 1 || s.decode_steps > 1024) { err = "selection decode_steps out of range"; return false; }
    if (s.parity_tokens < 1 || s.parity_tokens > 64) { err = "selection parity_tokens out of range"; return false; }
    if (s.matrices.empty()) { err = "selection has no matrices"; return false; }
    std::vector<std::string> sorted = s.matrices;
    std::sort(sorted.begin(), sorted.end());
    if (std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end()) {
        err = "selection has duplicate matrix names";
        return false;
    }
    for (const auto& n : s.matrices)
        if (n.empty() || n.find('\n') != std::string::npos) { err = "selection bad matrix name"; return false; }
    return true;
#endif
}

bool parse_selection(const std::string& path, Selection& s, std::string& err) {
    err.clear();
    s = Selection{};
    std::ifstream f(path);
    if (!f) { err = "selection file not found: " + path; return false; }
    bool have_version = false;
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ss(line);
        std::string key;
        if (!(ss >> key)) continue;
        if (key == "version") {
            int v = 0;
            if (!(ss >> v) || v != 1) { err = "selection bad version"; return false; }
            have_version = true;
        } else if (key == "pp_tokens") ss >> s.pp_tokens;
        else if (key == "prefill_repeats") ss >> s.prefill_repeats;
        else if (key == "decode_steps") ss >> s.decode_steps;
        else if (key == "parity_tokens") ss >> s.parity_tokens;
        else if (key == "matrix") {
            std::string n;
            if (!(ss >> n)) { err = "selection bad matrix line"; return false; }
            s.matrices.push_back(n);
        } else {
            err = "selection unknown key: " + key;
            return false;
        }
    }
    if (!have_version) { err = "selection missing version"; return false; }
    if (!selection_valid(s, err)) return false;
    return true;
}

bool k2_accepted(int k2) {
    // Dense-EXL3 dispatch caps half steps: integer K only (even k2, valid 2..16).
    return k2 >= 2 && k2 <= 16 && (k2 % 2) == 0;
}

bool finite_ok(const std::vector<float>& v) {
    (void) v;
#ifdef STRATA_NEGCTL_EXL3_LFM3_PERF_SKIP_FINITE
    return true;
#else
    for (float x : v)
        if (!std::isfinite(x)) return false;
    return true;
#endif
}

double max_rel_vec(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size() || a.empty()) return std::numeric_limits<double>::infinity();
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        num = std::max(num, std::fabs((double) a[i] - (double) b[i]));
        den = std::max(den, std::fabs((double) b[i]));
    }
    return num / std::max(den, 1e-12);
}

bool write_bytes_file(const std::string& path, const void* data, size_t n) {
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    if (n) f.write(reinterpret_cast<const char*>(data), (std::streamsize) n);
    return static_cast<bool>(f);
}

__global__ void f16_to_bf16_kernel(const uint16_t* __restrict__ src, uint16_t* __restrict__ dst,
                                   unsigned long long n) {
    const unsigned long long stride = (unsigned long long) gridDim.x * blockDim.x;
    for (unsigned long long i = (unsigned long long) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
        dst[i] = bf16_from_f32(f32_from_f16(src[i]));
}

struct PerfMat {
    std::string name;
    DenseDequantLayout lay;
    int64_t k = 0, n = 0;
    uint8_t* d_blob = nullptr;
    uint16_t* d_wbf16 = nullptr;
};

struct GemmRunner {
    hipblasHandle_t handle = nullptr;
    hipStream_t stream = nullptr;
    int64_t calls = 0;
    std::string err;
};

bool gemm_run(GemmRunner& g, bool bf16, const uint16_t* x, const uint16_t* w, float* y, int64_t T, int64_t N,
              int64_t K) {
    ++g.calls;
    if (!x || !w || !y || T <= 0 || N <= 0 || K <= 0) { g.err = "gemm bad args"; return false; }
    if (T > INT32_MAX || N > INT32_MAX || K > INT32_MAX) { g.err = "gemm dim overflow"; return false; }
    const float alpha = 1.0f, beta = 0.0f;
    const hipDataType dt = bf16 ? HIP_R_16BF : HIP_R_16F;
    const hipDataType ctype = HIP_R_32F;
    const hipblasComputeType_t ctype_compute = HIPBLAS_COMPUTE_32F;
    const hipblasStatus_t st = hipblasGemmEx(
        g.handle, HIPBLAS_OP_T, HIPBLAS_OP_N, (int) N, (int) T, (int) K, &alpha, (const void*) w, dt, (int) K,
        (const void*) x, dt, (int) K, &beta, (void*) y, ctype, (int) N, ctype_compute,
        HIPBLAS_GEMM_DEFAULT);
    if (st != HIPBLAS_STATUS_SUCCESS) {
        g.err = "hipblasGemmEx failed status=" + std::to_string((int) st);
        return false;
    }
    return true;
}

std::string arg_value(int argc, char** argv, const std::string& flag) {
    for (int i = 1; i + 1 < argc; ++i)
        if (argv[i] == flag) return argv[i + 1];
    return "";
}

}  // namespace

int main(int argc, char** argv) {
    const std::string pack_path = arg_value(argc, argv, "--pack");
    const std::string select_path = arg_value(argc, argv, "--select");
    const std::string workdir = arg_value(argc, argv, "--workdir");
    const std::string receipt_path = arg_value(argc, argv, "--receipt");
    if (pack_path.empty() || select_path.empty() || workdir.empty()) {
        std::fprintf(stderr, "usage: %s --pack P --select S --workdir W [--receipt R]\n", argv[0]);
        return 2;
    }

    // ---- pack + selection ----------------------------------------------------------------------------------------
    strata::exl3load::Exl3Pack pack;
    std::string err;
    std::string missing_pack_path = workdir + "/missing_perf.exl3pack";
    const double t_start = now_s();
    const bool pack_ok = strata::exl3load::load_exl3_pack(pack_path, pack, err);
    check(pack_ok, "load canonical pack [" + err + "]");
    if (!pack_ok) return 1;

    Selection sel;
    const bool sel_ok = parse_selection(select_path, sel, err);
    check(sel_ok, "parse selection manifest [" + err + "]");
    if (!sel_ok) return 1;

    std::vector<PerfMat> mats;
    mats.reserve(sel.matrices.size());
    int64_t max_k = 0, max_n = 0, max_elems = 0;
    bool geom_ok = true;
    for (const auto& name : sel.matrices) {
        PerfMat m;
        m.name = name;
        std::string e;
        if (!resolve_dense_exl3_matrix_from_pack(pack, name, m.lay, e)) {
            check(false, "resolve selected matrix " + name + " [" + e + "]");
            geom_ok = false;
            break;
        }
        const auto& sh = m.lay.matrix.shape;
        m.k = sh.k;
        m.n = sh.n;
        if (m.k <= 0 || m.n <= 0 || (m.k % 128) != 0 || (m.n % 128) != 0 || sh.K < 1 || sh.K > 8) {
            check(false, "selected matrix geometry invalid: " + name);
            geom_ok = false;
            break;
        }
        if (m.k > (1 << 20) || m.n > (1 << 20) || m.k * m.n > (int64_t) 300000000) {
            check(false, "selected matrix too large for bounded probe: " + name);
            geom_ok = false;
            break;
        }
        max_k = std::max(max_k, m.k);
        max_n = std::max(max_n, m.n);
        max_elems = std::max(max_elems, m.k * m.n);
        mats.push_back(std::move(m));
    }
    if (!geom_ok || mats.empty()) return 1;

    // ---- runtime fail-closed negctls (before any large device allocation) --------------------------------------
    std::vector<std::pair<std::string, bool>> negs;
    auto neg = [&](const std::string& name, bool refused) {
        negs.emplace_back(name, refused);
        check(refused, "negctl " + name + " refused fail-closed");
    };
    {
        strata::exl3load::Exl3Pack bad;
        std::string e;
        neg("missing_pack", !strata::exl3load::load_exl3_pack(missing_pack_path, bad, e));
        {
            std::ifstream f(pack_path, std::ios::binary);
            std::vector<char> head(512);
            f.read(head.data(), 512);
            const std::string trunc = workdir + "/trunc_perf.exl3pack";
            write_bytes_file(trunc, head.data(), 512);
            neg("truncated_pack", !strata::exl3load::load_exl3_pack(trunc, bad, e));
        }
        {
            Selection s2;
            neg("missing_selection", !parse_selection(workdir + "/no_such_sel.txt", s2, e));
            const std::string ef = workdir + "/sel_empty.txt";
            {
                std::ofstream o(ef);
                o << "version 1\npp_tokens 250\nprefill_repeats 16\ndecode_steps 128\nparity_tokens 8\n";
            }
            neg("empty_selection", !parse_selection(ef, s2, e));
            const std::string df = workdir + "/sel_dup.txt";
            {
                std::ofstream o(df);
                o << "version 1\npp_tokens 250\nprefill_repeats 16\ndecode_steps 128\nparity_tokens 8\n"
                  << "matrix " << mats[0].name << "\nmatrix " << mats[0].name << "\n";
            }
            neg("duplicate_selection", !parse_selection(df, s2, e));
            const std::string bf = workdir + "/sel_bad_count.txt";
            {
                std::ofstream o(bf);
                o << "version 1\npp_tokens 0\nprefill_repeats 16\ndecode_steps 128\nparity_tokens 8\n"
                  << "matrix " << mats[0].name << "\n";
            }
            neg("bad_count_selection", !parse_selection(bf, s2, e));
        }
        {
            DenseDequantLayout l2;
            neg("missing_matrix", !resolve_dense_exl3_matrix_from_pack(pack, "__missing_perf_matrix__", l2, e));
            neg("half_step_refused", !k2_accepted(3));
            neg("non_finite_output_rejected", !finite_ok({0.0f, std::numeric_limits<float>::infinity()}));
        }
        // device dequant fail-closed negctls on the smallest selected matrix (tampered layout/scratch)
        {
            const PerfMat* smallest = &mats[0];
            for (const auto& m : mats)
                if (m.k * m.n < smallest->k * smallest->n) smallest = &m;
            const uint64_t elems = (uint64_t) (smallest->k * smallest->n);
            const uint64_t blob_bytes = smallest->lay.blob_bytes;
            std::vector<uint8_t> blob((size_t) blob_bytes);
            std::string le;
            bool read_ok = load_pack_range(pack, smallest->lay.blob_offset, blob_bytes, blob, le);
            check(read_ok, "negctl read smallest blob [" + le + "]");
            if (read_ok) {
                hipStream_t st = nullptr;
                check(hip_ok(hipStreamCreate(&st), "negctl stream"), "negctl stream create");
                uint8_t* d_blob = nullptr;
                uint16_t* d_w16 = nullptr;
                uint16_t* d_inner = nullptr;
                float* d_f32 = nullptr;
                check(hip_ok(hipMalloc((void**) &d_blob, blob_bytes), "negctl blob alloc"), "negctl blob alloc");
                check(hip_ok(hipMalloc((void**) &d_w16, elems * 2u), "negctl w16 alloc"), "negctl w16 alloc");
                check(hip_ok(hipMalloc((void**) &d_inner, elems * 2u), "negctl inner alloc"), "negctl inner alloc");
                check(hip_ok(hipMalloc((void**) &d_f32, elems * 4u), "negctl f32 alloc"), "negctl f32 alloc");
                if (d_blob && d_w16 && d_inner && d_f32) {
                    check(hip_ok(hipMemcpy(d_blob, blob.data(), blob_bytes, hipMemcpyHostToDevice), "negctl blob copy"),
                          "negctl blob copy");
                    DenseDequantLayout short_blob = smallest->lay;
                    short_blob.blob_bytes -= 1;
                    short_blob.matrix.bytes -= 1;
                    std::string de;
                    const bool short_refused = !dequant_dense_f16_device(
                        d_blob, short_blob, d_w16, d_inner, elems, d_f32, elems, st, &de);
                    neg("short_blob_dequant", short_refused);
                    std::string de2;
                    const bool scratch_refused = !dequant_dense_f16_device(
                        d_blob, smallest->lay, d_w16, d_inner, elems - 1, d_f32, elems, st, &de2);
                    neg("short_scratch_dequant", scratch_refused);
                    DenseDequantLayout bad_geom = smallest->lay;
                    bad_geom.matrix.shape.k = smallest->k + 1;
                    std::string de3;
                    const bool geom_refused = !dequant_dense_f16_device(
                        d_blob, bad_geom, d_w16, d_inner, elems, d_f32, elems, st, &de3);
                    neg("bad_geometry_dequant", geom_refused);
                }
                if (d_f32) (void) hipFree(d_f32);
                if (d_inner) (void) hipFree(d_inner);
                if (d_w16) (void) hipFree(d_w16);
                if (d_blob) (void) hipFree(d_blob);
                (void) hipStreamDestroy(st);
            }
        }
    }
    bool neg_ok = true;
    for (const auto& kv : negs) neg_ok = neg_ok && kv.second;

    // ---- load stage (load_s reported separately per arm) -------------------------------------------------------
    const int64_t max_T = std::max(sel.pp_tokens, sel.parity_tokens);
    hipStream_t stream = nullptr;
    hipblasHandle_t handle = nullptr;
    check(hip_ok(hipStreamCreate(&stream), "stream create"), "stream create");
    const hipblasStatus_t hcreate = hipblasCreate(&handle);
    check(hcreate == HIPBLAS_STATUS_SUCCESS, "hipblas create");
    if (handle) check(hipblasSetStream(handle, stream) == HIPBLAS_STATUS_SUCCESS, "hipblas set stream");

    uint16_t* d_w16 = nullptr;
    uint16_t* d_inner = nullptr;
    float* d_f32 = nullptr;
    uint16_t* d_xa = nullptr;
    uint16_t* d_xb = nullptr;
    float* d_ya = nullptr;
    float* d_yb = nullptr;
    check(hip_ok(hipMalloc((void**) &d_w16, (size_t) max_elems * 2u), "w16 alloc"), "w16 scratch alloc");
    check(hip_ok(hipMalloc((void**) &d_inner, (size_t) max_elems * 2u), "inner alloc"), "inner scratch alloc");
    check(hip_ok(hipMalloc((void**) &d_f32, (size_t) max_elems * 4u), "f32 alloc"), "f32 scratch alloc");
    const size_t x_elems = (size_t) (max_T * max_k);
    const size_t y_elems = (size_t) (max_T * max_n);
    check(hip_ok(hipMalloc((void**) &d_xa, x_elems * 2u), "xa alloc"), "xa alloc");
    check(hip_ok(hipMalloc((void**) &d_xb, x_elems * 2u), "xb alloc"), "xb alloc");
    check(hip_ok(hipMalloc((void**) &d_ya, y_elems * 4u), "ya alloc"), "ya alloc");
    check(hip_ok(hipMalloc((void**) &d_yb, y_elems * 4u), "yb alloc"), "yb alloc");

    // deterministic activation values (same floats -> FP16 image for arm A, BF16 image for arm B)
    {
        std::vector<uint16_t> xa(x_elems), xb(x_elems);
        for (size_t i = 0; i < x_elems; ++i) {
            const float v = 0.17f * std::sin(0.001f * (float) i + 0.4f);
            xa[i] = f16_from_f32(v);
            xb[i] = bf16_from_f32(v);
        }
        check(hip_ok(hipMemcpyAsync(d_xa, xa.data(), x_elems * 2u, hipMemcpyHostToDevice, stream), "xa copy"),
              "xa copy");
        check(hip_ok(hipMemcpyAsync(d_xb, xb.data(), x_elems * 2u, hipMemcpyHostToDevice, stream), "xb copy"),
              "xb copy");
        check(hip_ok(hipStreamSynchronize(stream), "x sync"), "x sync");
    }

    DeviceDequantCtx dctx;
    dctx.inner_f16 = d_inner;
    dctx.inner_elems = (size_t) max_elems;
    dctx.f32_scratch = d_f32;
    dctx.f32_elems = (size_t) max_elems;
    dctx.default_stream = stream;
    dctx.dequant_calls = 0;
    dctx.fail = false;

    const double t_load_a_start = now_s();
    uint64_t blob_bytes_total = 0;
    for (auto& m : mats) {
        const uint64_t nb = m.lay.blob_bytes;
        check(hip_ok(hipMalloc((void**) &m.d_blob, (size_t) nb), "blob alloc"), "blob alloc " + m.name);
        std::vector<uint8_t> host_blob;
        std::string le;
        if (!load_pack_range(pack, m.lay.blob_offset, nb, host_blob, le)) {
            check(false, "read blob " + m.name + " [" + le + "]");
            continue;
        }
        check(hip_ok(hipMemcpyAsync(m.d_blob, host_blob.data(), (size_t) nb, hipMemcpyHostToDevice, stream), "blob copy"),
              "blob copy " + m.name);
        blob_bytes_total += nb;
    }
    check(hip_ok(hipStreamSynchronize(stream), "blob load sync"), "blob load sync");
    const double t_load_a_end = now_s();
    const double load_s_exl3 = t_load_a_end - t_load_a_start;

    // Arm B dense/BF16 materialization: device dequant-once + f16->bf16 conversion per matrix (load stage).
    uint64_t dense_bf16_bytes_total = 0;
    for (auto& m : mats) {
        const size_t elems = (size_t) (m.k * m.n);
        check(hip_ok(hipMalloc((void**) &m.d_wbf16, elems * 2u), "wbf16 alloc"), "wbf16 alloc " + m.name);
        std::string de;
        const bool dok = device_dequant_hook(&dctx, m.d_blob, m.lay, d_w16, stream);
        if (!dok) { check(false, "load dequant " + m.name); continue; }
        const unsigned long long n = (unsigned long long) elems;
        const unsigned int threads = 256;
        const unsigned int blocks = (unsigned int) std::min<unsigned long long>((n + threads - 1) / threads, 65535ull);
        f16_to_bf16_kernel<<<blocks, threads, 0, stream>>>(d_w16, m.d_wbf16, n);
        check(hip_ok(hipGetLastError(), "f16_to_bf16 launch"), "f16_to_bf16 launch " + m.name);
        dense_bf16_bytes_total += elems * 2u;
    }
    check(hip_ok(hipStreamSynchronize(stream), "dense materialize sync"), "dense materialize sync");
    const double t_load_b_end = now_s();
    const double load_s_dense = t_load_b_end - t_load_a_end;
    dctx.dequant_calls = 0;

    // ---- arm parity + repeat bitwise (all selected matrices, parity_tokens, outside timing) --------------------
    GemmRunner gr_a;
    gr_a.handle = handle;
    gr_a.stream = stream;
    GemmRunner gr_b;
    gr_b.handle = handle;
    gr_b.stream = stream;
    bool parity_ok = true, finite_ok_all = true, repeat_ok = true;
    double parity_max_rel = 0.0;
    const int64_t PT = sel.parity_tokens;
    std::vector<float> ya1, yb1, ya2, yb2;
    for (const auto& m : mats) {
        const size_t out_n = (size_t) (PT * m.n);
        ya1.assign(out_n, 0.0f);
        yb1.assign(out_n, 0.0f);
        ya2.assign(out_n, 0.0f);
        yb2.assign(out_n, 0.0f);
        // arm A pass 1
        if (!device_dequant_hook(&dctx, m.d_blob, m.lay, d_w16, stream) ||
            !gemm_run(gr_a, false, d_xa, d_w16, d_ya, PT, m.n, m.k)) {
            check(false, "parity arm A pass1 " + m.name);
            parity_ok = false;
            break;
        }
        check(hip_ok(hipStreamSynchronize(stream), "parity sync A1"), "parity sync A1");
        check(hip_ok(hipMemcpy(ya1.data(), d_ya, out_n * 4u, hipMemcpyDeviceToHost), "copy ya1"), "copy ya1");
        // arm B pass 1
        if (!gemm_run(gr_b, true, d_xb, m.d_wbf16, d_yb, PT, m.n, m.k)) {
            check(false, "parity arm B pass1 " + m.name);
            parity_ok = false;
            break;
        }
        check(hip_ok(hipStreamSynchronize(stream), "parity sync B1"), "parity sync B1");
        check(hip_ok(hipMemcpy(yb1.data(), d_yb, out_n * 4u, hipMemcpyDeviceToHost), "copy yb1"), "copy yb1");
        // repeat passes
        if (!device_dequant_hook(&dctx, m.d_blob, m.lay, d_w16, stream) ||
            !gemm_run(gr_a, false, d_xa, d_w16, d_ya, PT, m.n, m.k)) {
            check(false, "parity arm A pass2 " + m.name);
            parity_ok = false;
            break;
        }
        check(hip_ok(hipStreamSynchronize(stream), "parity sync A2"), "parity sync A2");
        check(hip_ok(hipMemcpy(ya2.data(), d_ya, out_n * 4u, hipMemcpyDeviceToHost), "copy ya2"), "copy ya2");
        if (!gemm_run(gr_b, true, d_xb, m.d_wbf16, d_yb, PT, m.n, m.k)) {
            check(false, "parity arm B pass2 " + m.name);
            parity_ok = false;
            break;
        }
        check(hip_ok(hipStreamSynchronize(stream), "parity sync B2"), "parity sync B2");
        check(hip_ok(hipMemcpy(yb2.data(), d_yb, out_n * 4u, hipMemcpyDeviceToHost), "copy yb2"), "copy yb2");
        const double rel = max_rel_vec(ya1, yb1);
        parity_max_rel = std::max(parity_max_rel, rel);
        finite_ok_all = finite_ok_all && finite_ok(ya1) && finite_ok(yb1);
        repeat_ok = repeat_ok && (std::memcmp(ya1.data(), ya2.data(), out_n * 4u) == 0) &&
                    (std::memcmp(yb1.data(), yb2.data(), out_n * 4u) == 0);
        if (!(rel <= 0.02)) {
            std::fprintf(stderr, "parity rel %.6g > 2e-2 for %s\n", rel, m.name.c_str());
            parity_ok = false;
        }
        if (!finite_ok_all) parity_ok = false;
        if (!repeat_ok) parity_ok = false;
    }
    check(finite_ok_all, "parity outputs finite on both arms");
#ifdef STRATA_NEGCTL_EXL3_LFM3_PERF_SKIP_ARM_PARITY
    check(false, "arm parity required (planted negctl skips arm parity)");
#else
    check(parity_ok, "dense-EXL3 vs dense/BF16 arm parity max_rel <= 2e-2");
#endif
#ifdef STRATA_NEGCTL_EXL3_LFM3_PERF_SKIP_REPEAT_BITWISE
    check(false, "repeat bitwise required (planted negctl skips repeat bitwise)");
#else
    check(repeat_ok, "repeat arm outputs bitwise identical");
#endif

    // ---- prefill MEASURE (T = pp_tokens, frozen repeats) -------------------------------------------------------
    const int64_t M = (int64_t) mats.size();
    auto forward_all = [&](GemmRunner& gr, bool arm_exl3, int64_t T) -> bool {
        for (const auto& m : mats) {
            if (arm_exl3) {
                if (!device_dequant_hook(&dctx, m.d_blob, m.lay, d_w16, stream)) return false;
                if (!gemm_run(gr, false, d_xa, d_w16, d_ya, T, m.n, m.k)) return false;
            } else {
                if (!gemm_run(gr, true, d_xb, m.d_wbf16, d_yb, T, m.n, m.k)) return false;
            }
        }
        return true;
    };
    const int64_t PP = sel.pp_tokens;
    // warm-up (not timed)
    gr_a.calls = 0;
    gr_b.calls = 0;
    dctx.dequant_calls = 0;
    check(forward_all(gr_a, true, PP) && hip_ok(hipStreamSynchronize(stream), "warm A sync"),
          "prefill warmup arm A");
    check(forward_all(gr_b, false, PP) && hip_ok(hipStreamSynchronize(stream), "warm B sync"),
          "prefill warmup arm B");
    // arm A timed
    gr_a.calls = 0;
    dctx.dequant_calls = 0;
    double t0 = now_s();
    bool pf_ok = true;
    for (int64_t r = 0; r < sel.prefill_repeats; ++r)
        pf_ok = pf_ok && forward_all(gr_a, true, PP);
    check(pf_ok && hip_ok(hipStreamSynchronize(stream), "prefill A sync"), "prefill arm A launches");
    const double prefill_s_exl3 = now_s() - t0;
    const int64_t prefill_deq_a = dctx.dequant_calls;
    const int64_t prefill_gemm_a = gr_a.calls;
    // arm B timed
    gr_b.calls = 0;
    t0 = now_s();
    pf_ok = true;
    for (int64_t r = 0; r < sel.prefill_repeats; ++r)
        pf_ok = pf_ok && forward_all(gr_b, false, PP);
    check(pf_ok && hip_ok(hipStreamSynchronize(stream), "prefill B sync"), "prefill arm B launches");
    const double prefill_s_dense = now_s() - t0;
    const int64_t prefill_gemm_b = gr_b.calls;
    const int64_t prefill_expect = M * sel.prefill_repeats;
    check(prefill_deq_a == prefill_expect && prefill_gemm_a == prefill_expect,
          "prefill arm A dequant-once + one GEMM per matrix per forward");
    check(prefill_gemm_b == prefill_expect, "prefill arm B one GEMM per matrix per forward");

    // ---- decode MEASURE (T = 1, frozen steps) ------------------------------------------------------------------
    // warm-up (not timed)
    gr_a.calls = 0;
    gr_b.calls = 0;
    dctx.dequant_calls = 0;
    check(forward_all(gr_a, true, 1) && hip_ok(hipStreamSynchronize(stream), "warm A decode"),
          "decode warmup arm A");
    check(forward_all(gr_b, false, 1) && hip_ok(hipStreamSynchronize(stream), "warm B decode"),
          "decode warmup arm B");
    gr_a.calls = 0;
    dctx.dequant_calls = 0;
    t0 = now_s();
    bool dc_ok = true;
    for (int64_t s = 0; s < sel.decode_steps; ++s)
        dc_ok = dc_ok && forward_all(gr_a, true, 1);
    check(dc_ok && hip_ok(hipStreamSynchronize(stream), "decode A sync"), "decode arm A launches");
    const double decode_s_exl3 = now_s() - t0;
    const int64_t decode_deq_a = dctx.dequant_calls;
    const int64_t decode_gemm_a = gr_a.calls;
    gr_b.calls = 0;
    t0 = now_s();
    dc_ok = true;
    for (int64_t s = 0; s < sel.decode_steps; ++s)
        dc_ok = dc_ok && forward_all(gr_b, false, 1);
    check(dc_ok && hip_ok(hipStreamSynchronize(stream), "decode B sync"), "decode arm B launches");
    const double decode_s_dense = now_s() - t0;
    const int64_t decode_gemm_b = gr_b.calls;
    const int64_t decode_expect = M * sel.decode_steps;
    check(decode_deq_a == decode_expect && decode_gemm_a == decode_expect,
          "decode arm A dequant-once + one GEMM per matrix per step");
    check(decode_gemm_b == decode_expect, "decode arm B one GEMM per matrix per step");

    const double prefill_tok_s_exl3 = (double) (PP * sel.prefill_repeats) / std::max(prefill_s_exl3, 1e-9);
    const double prefill_tok_s_dense = (double) (PP * sel.prefill_repeats) / std::max(prefill_s_dense, 1e-9);
    const double decode_tok_s_exl3 = (double) sel.decode_steps / std::max(decode_s_exl3, 1e-9);
    const double decode_tok_s_dense = (double) sel.decode_steps / std::max(decode_s_dense, 1e-9);
    check(std::isfinite(load_s_exl3) && load_s_exl3 > 0.0, "load_s exl3 finite positive");
    check(std::isfinite(load_s_dense) && load_s_dense >= 0.0, "load_s dense finite non-negative");
    check(std::isfinite(prefill_tok_s_exl3) && prefill_tok_s_exl3 > 0.0, "prefill_tok_s exl3 positive");
    check(std::isfinite(prefill_tok_s_dense) && prefill_tok_s_dense > 0.0, "prefill_tok_s dense positive");
    check(std::isfinite(decode_tok_s_exl3) && decode_tok_s_exl3 > 0.0, "decode_tok_s exl3 positive");
    check(std::isfinite(decode_tok_s_dense) && decode_tok_s_dense > 0.0, "decode_tok_s dense positive");

    const bool ok = g_fails == 0 && parity_ok && finite_ok_all && repeat_ok && neg_ok;
    if (!receipt_path.empty()) {
        std::ofstream r(receipt_path);
        if (r) {
            r << std::setprecision(10);
            r << "{\n"
              << " \"kind\": \"exl3_lfm3_realprefill_perf_probe\",\n"
              << " \"ok\": " << (ok ? "true" : "false") << ",\n"
              << " \"checks\": " << g_checks << ",\n"
              << " \"failed\": " << g_fails << ",\n"
              << " \"error\": \"" << json_escape(g_first_fail) << "\",\n"
              << " \"selection\": {\"pp_tokens\": " << PP << ", \"prefill_repeats\": " << sel.prefill_repeats
              << ", \"decode_steps\": " << sel.decode_steps << ", \"parity_tokens\": " << PT
              << ", \"matrices\": " << M << "},\n"
              << " \"load\": {\"exl3_s\": " << load_s_exl3 << ", \"dense_bf16_s\": " << load_s_dense
              << ", \"exl3_blob_bytes\": " << blob_bytes_total
              << ", \"dense_bf16_bytes\": " << dense_bf16_bytes_total << "},\n"
              << " \"prefill\": {\"exl3_s\": " << prefill_s_exl3 << ", \"dense_bf16_s\": " << prefill_s_dense
              << ", \"exl3_tok_s\": " << prefill_tok_s_exl3 << ", \"dense_bf16_tok_s\": " << prefill_tok_s_dense
              << ", \"tokens\": " << (PP * sel.prefill_repeats) << ", \"repeats\": " << sel.prefill_repeats
              << ", \"dequant_calls\": " << prefill_deq_a << ", \"gemm_calls_exl3\": " << prefill_gemm_a
              << ", \"gemm_calls_dense_bf16\": " << prefill_gemm_b << "},\n"
              << " \"decode\": {\"exl3_s\": " << decode_s_exl3 << ", \"dense_bf16_s\": " << decode_s_dense
              << ", \"exl3_tok_s\": " << decode_tok_s_exl3 << ", \"dense_bf16_tok_s\": " << decode_tok_s_dense
              << ", \"steps\": " << sel.decode_steps << ", \"dequant_calls\": " << decode_deq_a
              << ", \"gemm_calls_exl3\": " << decode_gemm_a << ", \"gemm_calls_dense_bf16\": " << decode_gemm_b
              << "},\n"
              << " \"parity\": {\"matrices\": " << M << ", \"tokens\": " << PT
              << ", \"max_rel\": " << parity_max_rel << ", \"tolerance\": 0.02, \"finite\": "
              << (finite_ok_all ? "true" : "false") << ", \"repeat_bitwise\": "
              << (repeat_ok ? "true" : "false") << ", \"dequant_once\": "
              << ((prefill_deq_a == prefill_expect && decode_deq_a == decode_expect) ? "true" : "false")
              << ", \"dequant_calls_per_forward\": " << M << ", \"gemm_calls_per_forward\": " << M << "},\n"
              << " \"negctls\": {\"ok\": " << (neg_ok ? "true" : "false") << ", \"cases\": [";
            for (size_t i = 0; i < negs.size(); ++i)
                r << (i ? ", " : "") << "{\"name\": \"" << json_escape(negs[i].first) << "\", \"ok\": "
                  << (negs[i].second ? "true" : "false") << "}";
            r << "]}\n}\n";
        }
    }
    std::printf("exl3_lfm3_realprefill_perf_probe: ok=%d checks=%d failed=%d matrices=%lld "
                "load_s_exl3=%.4f load_s_dense=%.4f prefill_tok_s_exl3=%.3f prefill_tok_s_dense=%.3f "
                "decode_tok_s_exl3=%.3f decode_tok_s_dense=%.3f parity_max_rel=%.3g\n",
                ok ? 1 : 0, g_checks, g_fails, (long long) M, load_s_exl3, load_s_dense, prefill_tok_s_exl3,
                prefill_tok_s_dense, decode_tok_s_exl3, decode_tok_s_dense, parity_max_rel);

    // teardown device memory (best effort, fail-closed already decided)
    for (auto& m : mats) {
        if (m.d_blob) (void) hipFree(m.d_blob);
        if (m.d_wbf16) (void) hipFree(m.d_wbf16);
    }
    if (d_yb) (void) hipFree(d_yb);
    if (d_ya) (void) hipFree(d_ya);
    if (d_xb) (void) hipFree(d_xb);
    if (d_xa) (void) hipFree(d_xa);
    if (d_f32) (void) hipFree(d_f32);
    if (d_inner) (void) hipFree(d_inner);
    if (d_w16) (void) hipFree(d_w16);
    if (handle) (void) hipblasDestroy(handle);
    if (stream) (void) hipStreamDestroy(stream);
    (void) t_start;
    return ok ? 0 : 1;
}
