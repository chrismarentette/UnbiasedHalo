// tools/exl3_dense_decode_remediation_probe.cu - clean-MEASURE decode remediation probe for card f2aff8
// (exl3-dense-decode-remediation).  GPU-only (gfx1151/hipBLAS); NEVER run outside a node2 MEASURE isolation
// window.  Four arms on the existing canonical W1 lfm3_q4.exl3pack (read-only, NO downloads, NO quant/quality
// change):
//   * Arm A (baseline 45513a dense-EXL3): per forward per matrix device dequant-once (Wave32 reconstruct +
//     Hadamard finish, EXL3 blob resident) -> FP16 w16 -> hipblasGemmEx FP16 GEMM (FP32 acc).  Decode
//     dequant_calls == M*128 (dequant every token step).
//   * Arm B (dense/BF16 reference, 45513a): the same blobs materialized ONCE at load into dense BF16 weights
//     (device dequant + f16->bf16) -> hipblasGemmEx BF16 GEMM (no dequant per forward).
//   * Arm C (cheap-first remediation): the same blobs materialized ONCE into dense FP16 weights across ALL
//     decode steps (device + workdir disk cache `dense_f16_cache_v1`, ~3.456 GB on the real pack) -> per
//     forward ONLY hipblasGemmEx FP16 GEMM (no dequant per forward).  Separates weight bandwidth from the
//     dequant/ALU kernel gap: C vs B isolates FP16 vs BF16 GEMM; C vs A isolates per-step dequant.
//   * Arm D (fused dequant+GEMV, adapted proven Wave32 EXL3 GEMV design): resident EXL3 blob -> fused
//     T=1 GEMV that decodes the tail-biting trellis in registers per lane and accumulates xhat*W with FP16x2
//     chunk accumulation + deterministic split-K reduction (src/kernels/exl3_wave32.cu, card 54aa90/w2c), no
//     full-matrix materialization and no hipBLAS call.  Decode fused_gemv_calls == M*128, dequant_calls == 0.
//     Upstream design comparison (exllamav3-amd / rocm_exl3) is cited in
//     docs/EXL3_DENSE_DECODE_REMEDIATION_PREREG.md with attribution/license (MIT/Apache-2.0) notes; no
//     upstream source was downloaded or copied into this tree.
//
// Cross-token cache counter semantics (fresh PREREG): baseline per-forward dequant counters are kept for arm A
// only; arm C reports cache_materialize_dequant_calls (M on a cold cache, 0 on a disk-cache hit) and
// cache_decode_dequant_calls == 0, and arm D reports fused_dequant_calls == 0 + fused_gemv_calls == M*steps.
// A negctl (STRATA_NEGCTL_EXL3_DECODE_SKIP_CACHE_COUNTERS) skips these tightened counter assertions.
//
// Planted negative controls (compile with -D... -> binary MUST exit rc=1):
//   STRATA_NEGCTL_EXL3_DECODE_ALLOW_BAD_SELECTION
//   STRATA_NEGCTL_EXL3_DECODE_SKIP_FINITE
//   STRATA_NEGCTL_EXL3_DECODE_SKIP_ARM_PARITY
//   STRATA_NEGCTL_EXL3_DECODE_SKIP_REPEAT_BITWISE
//   STRATA_NEGCTL_EXL3_DECODE_SKIP_CACHE_COUNTERS
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>

#include <algorithm>
#include <atomic>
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
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

#include "strata/exl3_loader.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/exl3_dense_dequant_f16.hpp"
#include "strata/kernels/exl3_wave32.hpp"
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
using strata::kernels::exl3_w32::Wave32Args;
using strata::kernels::exl3_w32::Wave32Mat;
using strata::kernels::exl3_w32::launch_wave32_gemv;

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

unsigned parallel_threads() {
    unsigned hc = std::thread::hardware_concurrency();
    if (hc == 0) hc = 4;
    if (hc > 32) hc = 32;
    return hc;
}

uint64_t fnv1a(uint64_t h, const std::string& s) {
    for (unsigned char c : s) {
        h ^= (uint64_t) c;
        h *= 1099511628211ull;
    }
    return h;
}

std::string hex64(uint64_t v) {
    static const char* d = "0123456789abcdef";
    std::string o(16, '0');
    for (int i = 15; i >= 0; --i) {
        o[(size_t) i] = d[v & 0xfull];
        v >>= 4;
    }
    return o;
}

bool hip_ok(hipError_t e, const char* what) {
    if (e == hipSuccess) return true;
    std::fprintf(stderr, "HIP FAIL %s: %s\n", what, hipGetErrorString(e));
    return false;
}

// ---- selection manifest (simple frozen text format written by tools/exl3_dense_decode_remediation.py) --------
struct Selection {
    int64_t pp_tokens = 0, prefill_repeats = 0, decode_steps = 0, parity_tokens = 0, fused_parity_tokens = 0;
    std::vector<std::string> matrices;
};

bool selection_valid(const Selection& s, std::string& err) {
    err.clear();
#ifdef STRATA_NEGCTL_EXL3_DECODE_ALLOW_BAD_SELECTION
    (void) s;
    return true;
#else
    if (s.pp_tokens < 1 || s.pp_tokens > 1024) { err = "selection pp_tokens out of range"; return false; }
    if (s.prefill_repeats < 1 || s.prefill_repeats > 256) { err = "selection prefill_repeats out of range"; return false; }
    if (s.decode_steps < 1 || s.decode_steps > 1024) { err = "selection decode_steps out of range"; return false; }
    if (s.parity_tokens < 1 || s.parity_tokens > 64) { err = "selection parity_tokens out of range"; return false; }
    if (s.fused_parity_tokens != 1) { err = "selection fused_parity_tokens must be 1"; return false; }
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
        else if (key == "fused_parity_tokens") ss >> s.fused_parity_tokens;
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
    return k2 >= 2 && k2 <= 16 && (k2 % 2) == 0;
}

bool finite_ok(const std::vector<float>& v) {
    (void) v;
#ifdef STRATA_NEGCTL_EXL3_DECODE_SKIP_FINITE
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

struct ProbeMat {
    std::string name;
    DenseDequantLayout lay;
    int64_t k = 0, n = 0;
    uint8_t* d_blob = nullptr;
    uint16_t* d_wbf16 = nullptr;
    uint16_t* d_wcache16 = nullptr;
    Wave32Mat fused;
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

// Generic per-matrix dense cache in <workdir>/<dir_name>/ (manifest.txt written LAST, key checks pack size,
// path and each selected matrix's name/k/n/blob_offset/blob_bytes).  `fmt` is the frozen manifest format tag.
struct DenseCache {
    std::string dir;
    std::string format;
    uint64_t key = 0;
    std::string key_s;
    bool hit = false;
    bool saved = false;
    double write_s = 0.0;
};

void cache_key_append(DenseCache& c, const std::string& pack_path, const std::vector<ProbeMat>& mats) {
    uint64_t k = 1469598103934665603ull;
    struct stat st;
    if (::stat(pack_path.c_str(), &st) == 0) k = fnv1a(k, std::to_string((long long) st.st_size));
    k = fnv1a(k, pack_path);
    for (const auto& m : mats) {
        k = fnv1a(k, m.name);
        k = fnv1a(k, std::to_string((long long) m.k) + "x" + std::to_string((long long) m.n) + ":" +
                        std::to_string((unsigned long long) m.lay.blob_offset) + ":" +
                        std::to_string((unsigned long long) m.lay.blob_bytes));
    }
    c.key = k;
    c.key_s = hex64(k);
}

bool dense_cache_check(DenseCache& c, const std::vector<ProbeMat>& mats, uint64_t total_bytes) {
    ::mkdir(c.dir.c_str(), 0755);
    const std::string manifest_path = c.dir + "/manifest.txt";
    std::ifstream mf(manifest_path);
    if (!mf) return false;
    std::string line, key_s, cnt_s, tot_s;
    bool ok = std::getline(mf, line) && line == ("format " + c.format);
    ok = ok && std::getline(mf, line) && line.compare(0, 4, "key ") == 0 && (key_s = line.substr(4)) == c.key_s;
    ok = ok && std::getline(mf, line) && line.compare(0, 6, "count ") == 0 &&
         (cnt_s = line.substr(6)) == std::to_string(mats.size());
    ok = ok && std::getline(mf, line) && line.compare(0, 12, "total_bytes ") == 0 &&
         (tot_s = line.substr(12)) == std::to_string((unsigned long long) total_bytes);
    std::vector<bool> seen(mats.size(), false);
    while (ok && std::getline(mf, line)) {
        if (line.empty()) continue;
        std::istringstream ss(line);
        std::string tag, fn;
        size_t idx = 0;
        unsigned long long bytes = 0;
        if (!(ss >> tag >> idx >> bytes >> fn) || tag != "matrix" || idx >= mats.size()) { ok = false; break; }
        if (bytes != (unsigned long long) mats[idx].k * (unsigned long long) mats[idx].n * 2ull) {
            ok = false;
            break;
        }
        std::ifstream cf(c.dir + "/" + fn, std::ios::binary | std::ios::ate);
        if (!cf || (unsigned long long) cf.tellg() != bytes) { ok = false; break; }
        seen[idx] = true;
    }
    for (bool s : seen) ok = ok && s;
    c.hit = ok;
    return ok;
}

bool dense_cache_write(DenseCache& c, const std::vector<ProbeMat>& mats,
                       const std::vector<std::vector<uint8_t>>& host, uint64_t total_bytes, unsigned pth,
                       std::string& first_err) {
    const double t0 = now_s();
    const std::string manifest_path = c.dir + "/manifest.txt";
    std::atomic<size_t> next{0};
    std::mutex emu;
    bool wok = true;
    auto worker = [&]() {
        for (;;) {
            const size_t i = next.fetch_add(1);
            if (i >= mats.size()) break;
            const std::string fn = "m" + std::to_string(i) + ".w16";
            const std::string tmp = c.dir + "/" + fn + ".tmp" + std::to_string((long long) getpid());
            std::ofstream cf(tmp, std::ios::binary);
            if (!cf || !cf.write(reinterpret_cast<const char*>(host[i].data()), (std::streamsize) host[i].size()) ||
                !cf) {
                std::lock_guard<std::mutex> lk(emu);
                if (wok) first_err = "cache write " + mats[i].name;
                wok = false;
                continue;
            }
            cf.close();
            if (std::rename(tmp.c_str(), (c.dir + "/" + fn).c_str()) != 0) {
                std::lock_guard<std::mutex> lk(emu);
                if (wok) first_err = "cache rename " + mats[i].name;
                wok = false;
            }
        }
    };
    const unsigned nt = (unsigned) std::min<size_t>((size_t) pth, std::max<size_t>(1, mats.size()));
    std::vector<std::thread> th;
    for (unsigned t = 1; t < nt; ++t) th.emplace_back(worker);
    worker();
    for (auto& x : th) x.join();
    if (wok) {
        const std::string mtmp = manifest_path + ".tmp" + std::to_string((long long) getpid());
        std::ofstream mf(mtmp, std::ios::binary);
        mf << "format " << c.format << "\nkey " << c.key_s << "\ncount " << mats.size() << "\ntotal_bytes "
           << (unsigned long long) total_bytes << "\n";
        for (size_t i = 0; i < mats.size(); ++i)
            mf << "matrix " << i << " " << (unsigned long long) (mats[i].k * mats[i].n) * 2ull << " m" << i
               << ".w16\n";
        mf.close();
        if (!mf || std::rename(mtmp.c_str(), manifest_path.c_str()) != 0) wok = false;
    }
    c.saved = wok;
    c.write_s = now_s() - t0;
    return wok;
}

bool dense_cache_read_parallel(const DenseCache& c, const std::vector<ProbeMat>& mats,
                               std::vector<std::vector<uint8_t>>& host, unsigned pth, std::string& first_err) {
    host.assign(mats.size(), {});
    std::atomic<size_t> next{0};
    std::mutex emu;
    bool rok = true;
    auto worker = [&]() {
        for (;;) {
            const size_t i = next.fetch_add(1);
            if (i >= mats.size()) break;
            const size_t bytes = (size_t) (mats[i].k * mats[i].n) * 2u;
            host[i].resize(bytes);
            std::ifstream cf(c.dir + "/m" + std::to_string(i) + ".w16", std::ios::binary);
            if (!cf || !cf.read(reinterpret_cast<char*>(host[i].data()), (std::streamsize) bytes) || !cf) {
                std::lock_guard<std::mutex> lk(emu);
                if (rok) first_err = mats[i].name;
                rok = false;
            }
        }
    };
    const unsigned nt = (unsigned) std::min<size_t>((size_t) pth, std::max<size_t>(1, mats.size()));
    std::vector<std::thread> th;
    for (unsigned t = 1; t < nt; ++t) th.emplace_back(worker);
    worker();
    for (auto& x : th) x.join();
    return rok;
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
    const bool pack_ok = strata::exl3load::load_exl3_pack(pack_path, pack, err);
    check(pack_ok, "load canonical pack [" + err + "]");
    if (!pack_ok) return 1;

    Selection sel;
    const bool sel_ok = parse_selection(select_path, sel, err);
    check(sel_ok, "parse selection manifest [" + err + "]");
    if (!sel_ok) return 1;

    std::vector<ProbeMat> mats;
    mats.reserve(sel.matrices.size());
    int64_t max_k = 0, max_n = 0, max_elems = 0;
    bool geom_ok = true;
    for (const auto& name : sel.matrices) {
        ProbeMat m;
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
                o << "version 1\npp_tokens 250\nprefill_repeats 16\ndecode_steps 128\nparity_tokens 8\n"
                  << "fused_parity_tokens 1\n";
            }
            neg("empty_selection", !parse_selection(ef, s2, e));
            const std::string df = workdir + "/sel_dup.txt";
            {
                std::ofstream o(df);
                o << "version 1\npp_tokens 250\nprefill_repeats 16\ndecode_steps 128\nparity_tokens 8\n"
                  << "fused_parity_tokens 1\nmatrix " << mats[0].name << "\nmatrix " << mats[0].name << "\n";
            }
            neg("duplicate_selection", !parse_selection(df, s2, e));
            const std::string bf = workdir + "/sel_bad_count.txt";
            {
                std::ofstream o(bf);
                o << "version 1\npp_tokens 0\nprefill_repeats 16\ndecode_steps 128\nparity_tokens 8\n"
                  << "fused_parity_tokens 1\nmatrix " << mats[0].name << "\n";
            }
            neg("bad_count_selection", !parse_selection(bf, s2, e));
        }
        {
            DenseDequantLayout l2;
            neg("missing_matrix", !resolve_dense_exl3_matrix_from_pack(pack, "__missing_perf_matrix__", l2, e));
            neg("half_step_refused", !k2_accepted(3));
            neg("non_finite_output_rejected", !finite_ok({0.0f, std::numeric_limits<float>::infinity()}));
        }
        // fused-path fail-closed negctls (rejected before touching device memory/workspace)
        {
            Wave32Mat wm;
            wm.k = 128;
            wm.n = 128;
            wm.k2 = 4;
            wm.cb = 2;
            wm.ld = 8;
            uint16_t dummy = 0;
            wm.suh = &dummy;
            wm.svh = &dummy;
            wm.trellis = reinterpret_cast<const uint32_t*>(&dummy);
            std::vector<float> x(128, 0.0f), y(128, 0.0f);
            Wave32Args a;
            a.m = wm;
            a.x = x.data();
            a.y = y.data();
            a.T = 5;   // T outside 1..4
            neg("bad_fused_geometry_refused", !launch_wave32_gemv(a, nullptr));
            a.T = 1;
            a.x = nullptr;   // neither x nor xhat
            neg("fused_missing_input_refused", !launch_wave32_gemv(a, nullptr));
        }
        // device dequant fail-closed negctls on the smallest selected matrix (tampered layout/scratch)
        {
            const ProbeMat* smallest = &mats[0];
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
#ifdef STRATA_NEGCTL_EXL3_DECODE_SKIP_ARM_PARITY
    check(false, "arm parity required (planted negctl skips arm parity)");
#endif
#ifdef STRATA_NEGCTL_EXL3_DECODE_SKIP_REPEAT_BITWISE
    check(false, "repeat bitwise required (planted negctl skips repeat bitwise)");
#endif
    if (!g_fails && !neg_ok) g_fails = 1;
    if (g_fails > 0) {
        std::printf("exl3_dense_decode_remediation_probe: ok=0 checks=%d failed=%d error=%s\n", g_checks, g_fails,
                    g_first_fail.c_str());
        return 1;
    }

    // ---- load stage (parallel host reads, dense BF16 + dense FP16 caches in workdir) --------------------------
    const double t_setup_start = now_s();
    const unsigned pth = parallel_threads();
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
    float* d_xf = nullptr;
    float* d_ya = nullptr;
    float* d_yb = nullptr;
    float* d_yc = nullptr;
    float* d_yf = nullptr;
    check(hip_ok(hipMalloc((void**) &d_w16, (size_t) max_elems * 2u), "w16 alloc"), "w16 scratch alloc");
    check(hip_ok(hipMalloc((void**) &d_inner, (size_t) max_elems * 2u), "inner alloc"), "inner scratch alloc");
    check(hip_ok(hipMalloc((void**) &d_f32, (size_t) max_elems * 4u), "f32 alloc"), "f32 scratch alloc");
    const size_t x_elems = (size_t) (max_T * max_k);
    const size_t y_elems = (size_t) (max_T * max_n);
    check(hip_ok(hipMalloc((void**) &d_xa, x_elems * 2u), "xa alloc"), "xa alloc");
    check(hip_ok(hipMalloc((void**) &d_xb, x_elems * 2u), "xb alloc"), "xb alloc");
    check(hip_ok(hipMalloc((void**) &d_xf, (size_t) max_k * 4u), "xf alloc"), "xf alloc");
    check(hip_ok(hipMalloc((void**) &d_ya, y_elems * 4u), "ya alloc"), "ya alloc");
    check(hip_ok(hipMalloc((void**) &d_yb, y_elems * 4u), "yb alloc"), "yb alloc");
    check(hip_ok(hipMalloc((void**) &d_yc, y_elems * 4u), "yc alloc"), "yc alloc");
    check(hip_ok(hipMalloc((void**) &d_yf, (size_t) max_n * 4u), "yf alloc"), "yf alloc");

    // deterministic activation values (same floats -> FP16 image for arms A/C, BF16 image for arm B, F32
    // exact-FP16-image for fused arm D)
    {
        std::vector<uint16_t> xa(x_elems), xb(x_elems);
        std::vector<float> xf((size_t) max_k);
        for (size_t i = 0; i < x_elems; ++i) {
            const float v = 0.17f * std::sin(0.001f * (float) i + 0.4f);
            xa[i] = f16_from_f32(v);
            xb[i] = bf16_from_f32(v);
        }
        for (size_t i = 0; i < (size_t) max_k; ++i) xf[i] = f32_from_f16(xa[i]);
        check(hip_ok(hipMemcpyAsync(d_xa, xa.data(), x_elems * 2u, hipMemcpyHostToDevice, stream), "xa copy"),
              "xa copy");
        check(hip_ok(hipMemcpyAsync(d_xb, xb.data(), x_elems * 2u, hipMemcpyHostToDevice, stream), "xb copy"),
              "xb copy");
        check(hip_ok(hipMemcpyAsync(d_xf, xf.data(), (size_t) max_k * 4u, hipMemcpyHostToDevice, stream), "xf copy"),
              "xf copy");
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
    DeviceDequantCtx cache_ctx = dctx;
    cache_ctx.dequant_calls = 0;

    const double t_load_a_start = now_s();
    uint64_t blob_bytes_total = 0;
    std::vector<std::vector<uint8_t>> host_blobs(mats.size());
    {
        std::atomic<size_t> next{0};
        std::mutex emu;
        std::string first_err;
        bool read_ok = true;
        auto worker = [&]() {
            for (;;) {
                const size_t i = next.fetch_add(1);
                if (i >= mats.size()) break;
                std::string le;
                std::vector<uint8_t> hb;
                if (!load_pack_range(pack, mats[i].lay.blob_offset, mats[i].lay.blob_bytes, hb, le)) {
                    std::lock_guard<std::mutex> lk(emu);
                    if (read_ok) first_err = mats[i].name + " [" + le + "]";
                    read_ok = false;
                    continue;
                }
                host_blobs[i] = std::move(hb);
            }
        };
        const unsigned nt = (unsigned) std::min<size_t>((size_t) pth, std::max<size_t>(1, mats.size()));
        std::vector<std::thread> th;
        for (unsigned t = 1; t < nt; ++t) th.emplace_back(worker);
        worker();
        for (auto& x : th) x.join();
        check(read_ok, "parallel host pack blob read [" + first_err + "]");
    }
    const double t_host_read_end = now_s();
    const double host_pack_load_s = t_host_read_end - t_load_a_start;
    for (size_t i = 0; i < mats.size(); ++i) {
        auto& m = mats[i];
        const uint64_t nb = m.lay.blob_bytes;
        check(hip_ok(hipMalloc((void**) &m.d_blob, (size_t) nb), "blob alloc"), "blob alloc " + m.name);
        if (host_blobs[i].size() == (size_t) nb)
            check(hip_ok(hipMemcpyAsync(m.d_blob, host_blobs[i].data(), (size_t) nb, hipMemcpyHostToDevice, stream),
                         "blob copy"), "blob copy " + m.name);
        else
            check(false, "missing/short host blob " + m.name);
        blob_bytes_total += nb;
    }
    check(hip_ok(hipStreamSynchronize(stream), "blob load sync"), "blob load sync");
    const double t_load_a_end = now_s();
    const double device_load_s = t_load_a_end - t_host_read_end;
    const double load_s_exl3 = t_load_a_end - t_load_a_start;
    std::vector<std::vector<uint8_t>>().swap(host_blobs);

    // Arm B dense/BF16 cache (`dense_bf16_cache_v1`) and Arm C dense/FP16 cache (`dense_f16_cache_v1`).
    uint64_t dense_bytes_total = 0;
    for (const auto& m : mats) dense_bytes_total += (uint64_t) (m.k * m.n) * 2u;

    DenseCache c_bf16{workdir + "/dense_bf16_cache_v1", "exl3_lfm3_dense_bf16_cache_v1"};
    DenseCache c_f16{workdir + "/dense_f16_cache_v1", "exl3_dense_decode_remediation_f16_cache_v1"};
    cache_key_append(c_bf16, pack_path, mats);
    cache_key_append(c_f16, pack_path, mats);
    bool bf16_hit = dense_cache_check(c_bf16, mats, dense_bytes_total);
    bool f16_hit = dense_cache_check(c_f16, mats, dense_bytes_total);

    double load_s_bf16 = 0.0, load_s_f16 = 0.0;
    int64_t cache_materialize_dequant_calls = 0;   // device dequant count during C cache build
    // ---- BF16 reference cache ----
    {
        const double t0 = now_s();
        std::vector<std::vector<uint8_t>> dense_host;
        for (auto& m : mats)
            check(hip_ok(hipMalloc((void**) &m.d_wbf16, (size_t) m.k * m.n * 2u), "wbf16 alloc"),
                  "wbf16 alloc " + m.name);
        if (bf16_hit) {
            std::string fe;
            check(dense_cache_read_parallel(c_bf16, mats, dense_host, pth, fe),
                  "parallel dense BF16 cache read [" + fe + "]");
            for (size_t i = 0; i < mats.size(); ++i) {
                const size_t bytes = (size_t) (mats[i].k * mats[i].n) * 2u;
                if (dense_host[i].size() == bytes)
                    check(hip_ok(hipMemcpyAsync(mats[i].d_wbf16, dense_host[i].data(), bytes,
                                                hipMemcpyHostToDevice, stream), "wbf16 cache copy"),
                          "wbf16 cache copy " + mats[i].name);
                else
                    check(false, "dense bf16 cache short " + mats[i].name);
            }
            check(hip_ok(hipStreamSynchronize(stream), "bf16 cache upload sync"), "bf16 cache upload sync");
            load_s_bf16 = now_s() - t0;
        } else {
            dense_host.assign(mats.size(), {});
            for (size_t i = 0; i < mats.size(); ++i) {
                auto& m = mats[i];
                const size_t elems = (size_t) (m.k * m.n);
                dense_host[i].resize(elems * 2u);
                if (!device_dequant_hook(&dctx, m.d_blob, m.lay, d_w16, stream)) {
                    check(false, "load dequant " + m.name);
                    continue;
                }
                const unsigned long long n = (unsigned long long) elems;
                const unsigned int fthreads = 256;
                const unsigned int fblocks =
                    (unsigned int) std::min<unsigned long long>((n + fthreads - 1) / fthreads, 65535ull);
                f16_to_bf16_kernel<<<fblocks, fthreads, 0, stream>>>(d_w16, m.d_wbf16, n);
                check(hip_ok(hipGetLastError(), "f16_to_bf16 launch"), "f16_to_bf16 launch " + m.name);
                check(hip_ok(hipMemcpyAsync(dense_host[i].data(), m.d_wbf16, elems * 2u, hipMemcpyDeviceToHost,
                                            stream), "wbf16 d2h"), "wbf16 d2h " + m.name);
            }
            check(hip_ok(hipStreamSynchronize(stream), "dense bf16 materialize sync"), "bf16 materialize sync");
            load_s_bf16 = now_s() - t0;
            std::string fe;
            check(dense_cache_write(c_bf16, mats, dense_host, dense_bytes_total, pth, fe),
                  "dense BF16 cache save [" + fe + "]");
        }
        std::vector<std::vector<uint8_t>>().swap(dense_host);
    }
    // ---- cached FP16 (3.456 GB on the real pack): materialize ONCE across all decode steps ----
    {
        const double t0 = now_s();
        std::vector<std::vector<uint8_t>> dense_host;
        for (auto& m : mats)
            check(hip_ok(hipMalloc((void**) &m.d_wcache16, (size_t) m.k * m.n * 2u), "wcache16 alloc"),
                  "wcache16 alloc " + m.name);
        if (f16_hit) {
            std::string fe;
            check(dense_cache_read_parallel(c_f16, mats, dense_host, pth, fe),
                  "parallel dense FP16 cache read [" + fe + "]");
            for (size_t i = 0; i < mats.size(); ++i) {
                const size_t bytes = (size_t) (mats[i].k * mats[i].n) * 2u;
                if (dense_host[i].size() == bytes)
                    check(hip_ok(hipMemcpyAsync(mats[i].d_wcache16, dense_host[i].data(), bytes,
                                                hipMemcpyHostToDevice, stream), "wcache16 cache copy"),
                          "wcache16 cache copy " + mats[i].name);
                else
                    check(false, "dense f16 cache short " + mats[i].name);
            }
            check(hip_ok(hipStreamSynchronize(stream), "f16 cache upload sync"), "f16 cache upload sync");
            load_s_f16 = now_s() - t0;
        } else {
            dense_host.assign(mats.size(), {});
            for (size_t i = 0; i < mats.size(); ++i) {
                auto& m = mats[i];
                const size_t elems = (size_t) (m.k * m.n);
                dense_host[i].resize(elems * 2u);
                if (!device_dequant_hook(&cache_ctx, m.d_blob, m.lay, m.d_wcache16, stream)) {
                    check(false, "load f16 cache dequant " + m.name);
                    continue;
                }
                check(hip_ok(hipMemcpyAsync(dense_host[i].data(), m.d_wcache16, elems * 2u,
                                            hipMemcpyDeviceToHost, stream), "wcache16 d2h"),
                      "wcache16 d2h " + m.name);
            }
            check(hip_ok(hipStreamSynchronize(stream), "dense f16 materialize sync"), "f16 materialize sync");
            load_s_f16 = now_s() - t0;
            cache_materialize_dequant_calls = cache_ctx.dequant_calls;
            std::string fe;
            check(dense_cache_write(c_f16, mats, dense_host, dense_bytes_total, pth, fe),
                  "dense FP16 cache save [" + fe + "]");
        }
        std::vector<std::vector<uint8_t>>().swap(dense_host);
    }
    // Build fused Wave32 views for every matrix (uses the canonical blob layout).
    for (auto& m : mats) {
        const auto& sh = m.lay.matrix.shape;
        m.fused = strata::kernels::exl3_w32::make_wave32_mat(
            reinterpret_cast<const uint32_t*>(m.d_blob + m.lay.matrix.trellis_off),
            reinterpret_cast<const uint16_t*>(m.d_blob + m.lay.matrix.suh_off),
            reinterpret_cast<const uint16_t*>(m.d_blob + m.lay.matrix.svh_off),
            (int) m.k, (int) m.n, 2 * (int) sh.K, (int) sh.cb);
        check(strata::kernels::exl3_w32::supported_wave32(m.fused),
              "fused Wave32 matrix supported " + m.name);
    }
    const double setup_s = now_s() - t_setup_start;
    check(std::isfinite(setup_s) && setup_s > 0.0, "setup_s finite positive");
    check(pth >= 1, "parallel threads >= 1");
    dctx.dequant_calls = 0;

    // ---- arm parity + repeat bitwise (all selected matrices, outside timing) -----------------------------------
    GemmRunner gr_a, gr_b, gr_c;
    gr_a.handle = handle;
    gr_a.stream = stream;
    gr_b.handle = handle;
    gr_b.stream = stream;
    gr_c.handle = handle;
    gr_c.stream = stream;
    bool parity_ok = true, finite_ok_all = true, repeat_ok = true;
    bool cached_ok = true, cached_finite = true, cached_repeat = true;
    bool fused_ok = true, fused_finite = true, fused_repeat = true;
    double parity_max_rel = 0.0, cached_max_rel = 0.0, fused_max_rel = 0.0;
    const int64_t PT = sel.parity_tokens;
    std::vector<float> ya1, yb1, yc1, ya2, yb2, yc2, yf1, yf2, yfa1, yfa2;
    auto fused_launch = [&](const ProbeMat& m, float* y) -> bool {
        Wave32Args wa;
        wa.m = m.fused;
        wa.x = d_xf;
        wa.x_stride = (int) m.k;
        wa.y = y;
        wa.y_stride = (int) m.n;
        wa.T = 1;
        return launch_wave32_gemv(wa, stream);
    };
    for (const auto& m : mats) {
        const size_t out_n = (size_t) (PT * m.n);
        ya1.assign(out_n, 0.0f);
        yb1.assign(out_n, 0.0f);
        yc1.assign(out_n, 0.0f);
        ya2.assign(out_n, 0.0f);
        yb2.assign(out_n, 0.0f);
        yc2.assign(out_n, 0.0f);
        // passes 1 and 2 for A/B/C
        for (int pass = 0; pass < 2; ++pass) {
            if (!device_dequant_hook(&dctx, m.d_blob, m.lay, d_w16, stream) ||
                !gemm_run(gr_a, false, d_xa, d_w16, d_ya, PT, m.n, m.k)) {
                check(false, "parity arm A " + m.name);
                parity_ok = false;
                break;
            }
            check(hip_ok(hipStreamSynchronize(stream), "parity sync A"), "parity sync A");
            check(hip_ok(hipMemcpy((pass ? ya2 : ya1).data(), d_ya, out_n * 4u, hipMemcpyDeviceToHost), "copy ya"),
                  "copy ya");
            if (!gemm_run(gr_b, true, d_xb, m.d_wbf16, d_yb, PT, m.n, m.k)) {
                check(false, "parity arm B " + m.name);
                parity_ok = false;
                break;
            }
            check(hip_ok(hipStreamSynchronize(stream), "parity sync B"), "parity sync B");
            check(hip_ok(hipMemcpy((pass ? yb2 : yb1).data(), d_yb, out_n * 4u, hipMemcpyDeviceToHost), "copy yb"),
                  "copy yb");
            if (!gemm_run(gr_c, false, d_xa, m.d_wcache16, d_yc, PT, m.n, m.k)) {
                check(false, "parity arm C " + m.name);
                cached_ok = false;
                break;
            }
            check(hip_ok(hipStreamSynchronize(stream), "parity sync C"), "parity sync C");
            check(hip_ok(hipMemcpy((pass ? yc2 : yc1).data(), d_yc, out_n * 4u, hipMemcpyDeviceToHost), "copy yc"),
                  "copy yc");
        }
        const double rel = max_rel_vec(ya1, yb1);
        const double rel_c = max_rel_vec(ya1, yc1);
        parity_max_rel = std::max(parity_max_rel, rel);
        cached_max_rel = std::max(cached_max_rel, rel_c);
        finite_ok_all = finite_ok_all && finite_ok(ya1) && finite_ok(yb1);
        cached_finite = cached_finite && finite_ok(yc1);
        repeat_ok = repeat_ok && (std::memcmp(ya1.data(), ya2.data(), out_n * 4u) == 0) &&
                    (std::memcmp(yb1.data(), yb2.data(), out_n * 4u) == 0);
        cached_repeat = cached_repeat && (std::memcmp(yc1.data(), yc2.data(), out_n * 4u) == 0);
        if (!(rel <= 0.02)) {
            std::fprintf(stderr, "parity baseline rel %.6g > 2e-2 for %s\n", rel, m.name.c_str());
            parity_ok = false;
        }
        if (!(rel_c <= 0.02)) {
            std::fprintf(stderr, "parity cached rel %.6g > 2e-2 for %s\n", rel_c, m.name.c_str());
            cached_ok = false;
        }
        if (!finite_ok_all) parity_ok = false;
        if (!repeat_ok) parity_ok = false;
        if (!cached_finite || !cached_repeat) cached_ok = false;

        // ---- fused arm parity at T=1 (D vs A) + repeat bitwise ----
        const size_t out1 = (size_t) m.n;
        yfa1.assign(out1, 0.0f);
        yf1.assign(out1, 0.0f);
        yfa2.assign(out1, 0.0f);
        yf2.assign(out1, 0.0f);
        for (int pass = 0; pass < 2; ++pass) {
            if (!device_dequant_hook(&dctx, m.d_blob, m.lay, d_w16, stream) ||
                !gemm_run(gr_a, false, d_xa, d_w16, d_ya, 1, m.n, m.k)) {
                check(false, "fused parity arm A " + m.name);
                fused_ok = false;
                break;
            }
            check(hip_ok(hipStreamSynchronize(stream), "fused parity sync A"), "fused parity sync A");
            check(hip_ok(hipMemcpy((pass ? yfa2 : yfa1).data(), d_ya, out1 * 4u, hipMemcpyDeviceToHost), "copy yfa"),
                  "copy yfa");
            if (!fused_launch(m, d_yf)) {
                check(false, "fused parity arm D " + m.name);
                fused_ok = false;
                break;
            }
            check(hip_ok(hipStreamSynchronize(stream), "fused parity sync D"), "fused parity sync D");
            check(hip_ok(hipMemcpy((pass ? yf2 : yf1).data(), d_yf, out1 * 4u, hipMemcpyDeviceToHost), "copy yf"),
                  "copy yf");
        }
        const double rel_f = max_rel_vec(yfa1, yf1);
        fused_max_rel = std::max(fused_max_rel, rel_f);
        fused_finite = fused_finite && finite_ok(yf1) && finite_ok(yfa1);
        fused_repeat = fused_repeat && (std::memcmp(yf1.data(), yf2.data(), out1 * 4u) == 0) &&
                       (std::memcmp(yfa1.data(), yfa2.data(), out1 * 4u) == 0);
        if (!(rel_f <= 0.02)) {
            std::fprintf(stderr, "parity fused rel %.6g > 2e-2 for %s\n", rel_f, m.name.c_str());
            fused_ok = false;
        }
    }
    check(finite_ok_all, "parity outputs finite on baseline/dense arms");
    check(parity_ok, "dense-EXL3 vs dense/BF16 arm parity max_rel <= 2e-2");
    check(repeat_ok, "repeat baseline/dense arm outputs bitwise identical");
    check(cached_finite && cached_repeat && cached_ok, "cached FP16 arm parity/finite/repeat ok");
    check(fused_finite && fused_repeat && fused_ok, "fused Wave32 GEMV arm parity/finite/repeat ok");

    // ---- prefill MEASURE (T = pp_tokens, frozen repeats; arms A/B/C only, fused is T=1 decode) ----------------
    const int64_t M = (int64_t) mats.size();
    auto forward_prefill = [&](GemmRunner& gr, int arm, int64_t T) -> bool {
        for (const auto& m : mats) {
            if (arm == 0) {
                if (!device_dequant_hook(&dctx, m.d_blob, m.lay, d_w16, stream)) return false;
                if (!gemm_run(gr, false, d_xa, d_w16, d_ya, T, m.n, m.k)) return false;
            } else if (arm == 1) {
                if (!gemm_run(gr, true, d_xb, m.d_wbf16, d_yb, T, m.n, m.k)) return false;
            } else {
                if (!gemm_run(gr, false, d_xa, m.d_wcache16, d_yc, T, m.n, m.k)) return false;
            }
        }
        return true;
    };
    const int64_t PP = sel.pp_tokens;
    // warm-up (not timed)
    gr_a.calls = gr_b.calls = gr_c.calls = 0;
    dctx.dequant_calls = 0;
    check(forward_prefill(gr_a, 0, PP) && hip_ok(hipStreamSynchronize(stream), "warm A sync"), "prefill warm A");
    check(forward_prefill(gr_b, 1, PP) && hip_ok(hipStreamSynchronize(stream), "warm B sync"), "prefill warm B");
    check(forward_prefill(gr_c, 2, PP) && hip_ok(hipStreamSynchronize(stream), "warm C sync"), "prefill warm C");
    // arm A
    gr_a.calls = 0;
    dctx.dequant_calls = 0;
    double t0 = now_s();
    bool pf_ok = true;
    for (int64_t r = 0; r < sel.prefill_repeats; ++r) pf_ok = pf_ok && forward_prefill(gr_a, 0, PP);
    check(pf_ok && hip_ok(hipStreamSynchronize(stream), "prefill A sync"), "prefill arm A launches");
    const double prefill_s_base = now_s() - t0;
    const int64_t prefill_base_deq = dctx.dequant_calls, prefill_base_gemm = gr_a.calls;
    // arm B
    gr_b.calls = 0;
    t0 = now_s();
    pf_ok = true;
    for (int64_t r = 0; r < sel.prefill_repeats; ++r) pf_ok = pf_ok && forward_prefill(gr_b, 1, PP);
    check(pf_ok && hip_ok(hipStreamSynchronize(stream), "prefill B sync"), "prefill arm B launches");
    const double prefill_s_bf16 = now_s() - t0;
    const int64_t prefill_bf16_gemm = gr_b.calls;
    // arm C
    gr_c.calls = 0;
    t0 = now_s();
    pf_ok = true;
    for (int64_t r = 0; r < sel.prefill_repeats; ++r) pf_ok = pf_ok && forward_prefill(gr_c, 2, PP);
    check(pf_ok && hip_ok(hipStreamSynchronize(stream), "prefill C sync"), "prefill arm C launches");
    const double prefill_s_cached = now_s() - t0;
    const int64_t prefill_cached_gemm = gr_c.calls;

    // ---- decode MEASURE (T = 1, frozen steps; arms A/B/C/D) ---------------------------------------------------
    auto forward_decode_abc = [&](GemmRunner& gr, int arm) -> bool { return forward_prefill(gr, arm, 1); };
    auto forward_decode_fused = [&]() -> bool {
        for (const auto& m : mats)
            if (!fused_launch(m, d_yf)) return false;
        return true;
    };
    // warm-up (not timed)
    gr_a.calls = gr_b.calls = gr_c.calls = 0;
    dctx.dequant_calls = 0;
    check(forward_decode_abc(gr_a, 0) && hip_ok(hipStreamSynchronize(stream), "warm A dec"), "decode warm A");
    check(forward_decode_abc(gr_b, 1) && hip_ok(hipStreamSynchronize(stream), "warm B dec"), "decode warm B");
    check(forward_decode_abc(gr_c, 2) && hip_ok(hipStreamSynchronize(stream), "warm C dec"), "decode warm C");
    check(forward_decode_fused() && hip_ok(hipStreamSynchronize(stream), "warm D dec"), "decode warm D");
    // arm A
    gr_a.calls = 0;
    dctx.dequant_calls = 0;
    t0 = now_s();
    bool dc_ok = true;
    for (int64_t s = 0; s < sel.decode_steps; ++s) dc_ok = dc_ok && forward_decode_abc(gr_a, 0);
    check(dc_ok && hip_ok(hipStreamSynchronize(stream), "decode A sync"), "decode arm A launches");
    const double decode_s_base = now_s() - t0;
    const int64_t decode_base_deq = dctx.dequant_calls, decode_base_gemm = gr_a.calls;
    // arm B
    gr_b.calls = 0;
    t0 = now_s();
    dc_ok = true;
    for (int64_t s = 0; s < sel.decode_steps; ++s) dc_ok = dc_ok && forward_decode_abc(gr_b, 1);
    check(dc_ok && hip_ok(hipStreamSynchronize(stream), "decode B sync"), "decode arm B launches");
    const double decode_s_bf16 = now_s() - t0;
    const int64_t decode_bf16_gemm = gr_b.calls;
    // arm C (cached FP16 weights, no per-step dequant)
    gr_c.calls = 0;
    const int64_t cache_deq_before_decode = cache_ctx.dequant_calls;
    t0 = now_s();
    dc_ok = true;
    for (int64_t s = 0; s < sel.decode_steps; ++s) dc_ok = dc_ok && forward_decode_abc(gr_c, 2);
    check(dc_ok && hip_ok(hipStreamSynchronize(stream), "decode C sync"), "decode arm C launches");
    const double decode_s_cached = now_s() - t0;
    const int64_t decode_cached_gemm = gr_c.calls;
    const int64_t cache_decode_dequant_calls = cache_ctx.dequant_calls - cache_deq_before_decode;
    // arm D (fused Wave32 GEMV)
    int64_t fused_calls = 0;
    t0 = now_s();
    dc_ok = true;
    for (int64_t s = 0; s < sel.decode_steps; ++s) {
        dc_ok = dc_ok && forward_decode_fused();
        fused_calls += M;
    }
    check(dc_ok && hip_ok(hipStreamSynchronize(stream), "decode D sync"), "decode fused arm launches");
    const double decode_s_fused = now_s() - t0;

    const int64_t prefill_expect = M * sel.prefill_repeats;
    const int64_t decode_expect = M * sel.decode_steps;
    check(prefill_base_deq == prefill_expect && prefill_base_gemm == prefill_expect,
          "prefill arm A dequant-once + one GEMM per matrix per forward");
    check(prefill_bf16_gemm == prefill_expect && prefill_cached_gemm == prefill_expect,
          "prefill arm B/C one GEMM per matrix per forward");
    check(decode_base_deq == decode_expect && decode_base_gemm == decode_expect,
          "decode arm A per-step dequant + one GEMM per matrix per step");
    check(decode_bf16_gemm == decode_expect && decode_cached_gemm == decode_expect,
          "decode arm B/C one GEMM per matrix per step");
    check(fused_calls == decode_expect, "decode fused one GEMV per matrix per step");
#ifndef STRATA_NEGCTL_EXL3_DECODE_SKIP_CACHE_COUNTERS
    check(cache_decode_dequant_calls == 0, "decode cached arm zero per-step dequant calls");
    check(cache_materialize_dequant_calls == (f16_hit ? 0 : M),
          "cache materialize dequant count is once on cold cache or zero on disk-cache hit");
#else
    check(false, "cache/fused counter semantics required (planted negctl skips counters)");
#endif

    const double prefill_tok_s_base = (double) (PP * sel.prefill_repeats) / std::max(prefill_s_base, 1e-9);
    const double prefill_tok_s_bf16 = (double) (PP * sel.prefill_repeats) / std::max(prefill_s_bf16, 1e-9);
    const double prefill_tok_s_cached = (double) (PP * sel.prefill_repeats) / std::max(prefill_s_cached, 1e-9);
    const double decode_tok_s_base = (double) sel.decode_steps / std::max(decode_s_base, 1e-9);
    const double decode_tok_s_bf16 = (double) sel.decode_steps / std::max(decode_s_bf16, 1e-9);
    const double decode_tok_s_cached = (double) sel.decode_steps / std::max(decode_s_cached, 1e-9);
    const double decode_tok_s_fused = (double) sel.decode_steps / std::max(decode_s_fused, 1e-9);
    check(std::isfinite(load_s_exl3) && load_s_exl3 > 0.0, "load_s exl3 finite positive");
    check(std::isfinite(load_s_bf16) && load_s_bf16 >= 0.0, "load_s bf16 finite non-negative");
    check(std::isfinite(load_s_f16) && load_s_f16 >= 0.0, "load_s f16 finite non-negative");
    for (double v : {prefill_tok_s_base, prefill_tok_s_bf16, prefill_tok_s_cached, decode_tok_s_base,
                     decode_tok_s_bf16, decode_tok_s_cached, decode_tok_s_fused})
        check(std::isfinite(v) && v > 0.0, "tok_s finite positive");
    const double cached_vs_bf16 = decode_tok_s_cached / std::max(decode_tok_s_bf16, 1e-12);
    const double cached_vs_base = decode_tok_s_cached / std::max(decode_tok_s_base, 1e-12);
    const double fused_vs_base = decode_tok_s_fused / std::max(decode_tok_s_base, 1e-12);
    const bool cached_gate_ok = cached_vs_bf16 >= 0.85;
    const bool fused_gate_ok = decode_tok_s_fused >= 8.0;

    const bool ok = g_fails == 0 && parity_ok && finite_ok_all && repeat_ok && cached_ok && fused_ok && neg_ok;
    if (!receipt_path.empty()) {
        std::ofstream r(receipt_path);
        if (r) {
            r << std::setprecision(10);
            r << "{\n"
              << " \"kind\": \"exl3_dense_decode_remediation_probe\",\n"
              << " \"ok\": " << (ok ? "true" : "false") << ",\n"
              << " \"checks\": " << g_checks << ",\n"
              << " \"failed\": " << g_fails << ",\n"
              << " \"error\": \"" << json_escape(g_first_fail) << "\",\n"
              << " \"selection\": {\"pp_tokens\": " << PP << ", \"prefill_repeats\": " << sel.prefill_repeats
              << ", \"decode_steps\": " << sel.decode_steps << ", \"parity_tokens\": " << PT
              << ", \"fused_parity_tokens\": " << sel.fused_parity_tokens
              << ", \"matrices\": " << M << "},\n"
              << " \"setup_s\": " << setup_s << ",\n"
              << " \"threads\": " << pth << ",\n"
              << " \"setup\": {\"threads\": " << pth << ", \"setup_s\": " << setup_s
              << ", \"host_pack_load_s\": " << host_pack_load_s
              << ", \"device_load_s\": " << device_load_s
              << ", \"dense_bf16_load_s\": " << load_s_bf16
              << ", \"dense_f16_load_s\": " << load_s_f16
              << ", \"dense_cache\": {\"bf16\": {\"hit\": " << (bf16_hit ? "true" : "false")
              << ", \"saved\": " << (c_bf16.saved ? "true" : "false")
              << ", \"write_s\": " << c_bf16.write_s
              << ", \"key\": \"" << c_bf16.key_s << "\", \"dir\": \"" << json_escape(c_bf16.dir)
              << "\"}, \"f16\": {\"hit\": " << (f16_hit ? "true" : "false")
              << ", \"saved\": " << (c_f16.saved ? "true" : "false")
              << ", \"write_s\": " << c_f16.write_s
              << ", \"key\": \"" << c_f16.key_s << "\", \"dir\": \"" << json_escape(c_f16.dir) << "\"}}},\n"
              << " \"load\": {\"exl3_s\": " << load_s_exl3 << ", \"dense_bf16_s\": " << load_s_bf16
              << ", \"dense_f16_s\": " << load_s_f16
              << ", \"exl3_blob_bytes\": " << blob_bytes_total
              << ", \"dense_bf16_bytes\": " << dense_bytes_total
              << ", \"dense_f16_bytes\": " << dense_bytes_total << "},\n"
              << " \"prefill\": {\"baseline_s\": " << prefill_s_base << ", \"dense_bf16_s\": " << prefill_s_bf16
              << ", \"cached_fp16_s\": " << prefill_s_cached
              << ", \"baseline_tok_s\": " << prefill_tok_s_base
              << ", \"dense_bf16_tok_s\": " << prefill_tok_s_bf16
              << ", \"cached_fp16_tok_s\": " << prefill_tok_s_cached
              << ", \"tokens\": " << (PP * sel.prefill_repeats) << ", \"repeats\": " << sel.prefill_repeats
              << ", \"baseline_dequant_calls\": " << prefill_base_deq
              << ", \"baseline_gemm_calls\": " << prefill_base_gemm
              << ", \"dense_bf16_gemm_calls\": " << prefill_bf16_gemm
              << ", \"cached_fp16_gemm_calls\": " << prefill_cached_gemm
              << ", \"cached_dequant_calls\": 0},\n"
              << " \"decode\": {\"baseline_s\": " << decode_s_base << ", \"dense_bf16_s\": " << decode_s_bf16
              << ", \"cached_fp16_s\": " << decode_s_cached << ", \"fused_s\": " << decode_s_fused
              << ", \"baseline_tok_s\": " << decode_tok_s_base
              << ", \"dense_bf16_tok_s\": " << decode_tok_s_bf16
              << ", \"cached_fp16_tok_s\": " << decode_tok_s_cached
              << ", \"fused_tok_s\": " << decode_tok_s_fused
              << ", \"steps\": " << sel.decode_steps
              << ", \"baseline_dequant_calls\": " << decode_base_deq
              << ", \"baseline_gemm_calls\": " << decode_base_gemm
              << ", \"dense_bf16_gemm_calls\": " << decode_bf16_gemm
              << ", \"cached_fp16_gemm_calls\": " << decode_cached_gemm
              << ", \"cache_materialize_dequant_calls\": " << cache_materialize_dequant_calls
              << ", \"cache_decode_dequant_calls\": " << cache_decode_dequant_calls
              << ", \"fused_gemv_calls\": " << fused_calls
              << ", \"fused_dequant_calls\": 0},\n"
              << " \"decision\": {\"cached_min_ratio\": 0.85, \"cached_ratio\": " << cached_vs_bf16
              << ", \"cached_gate_ok\": " << (cached_gate_ok ? "true" : "false")
              << ", \"cached_vs_baseline\": " << cached_vs_base
              << ", \"fused_min_tok_s\": 8.0, \"fused_gate_ok\": "
              << (fused_gate_ok ? "true" : "false")
              << ", \"fused_vs_baseline\": " << fused_vs_base << "},\n"
              << " \"arm_parity\": {\"matrices\": " << M << ", \"tokens\": " << PT
              << ", \"max_rel\": " << parity_max_rel << ", \"tolerance\": 0.02"
              << ", \"finite\": " << (finite_ok_all ? "true" : "false")
              << ", \"repeat_bitwise\": " << (repeat_ok ? "true" : "false")
              << ", \"cached_max_rel\": " << cached_max_rel
              << ", \"cached_finite\": " << (cached_finite ? "true" : "false")
              << ", \"cached_repeat_bitwise\": " << (cached_repeat ? "true" : "false")
              << ", \"fused_tokens\": " << sel.fused_parity_tokens
              << ", \"fused_max_rel\": " << fused_max_rel
              << ", \"fused_tolerance\": 0.02"
              << ", \"fused_finite\": " << (fused_finite ? "true" : "false")
              << ", \"fused_repeat_bitwise\": " << (fused_repeat ? "true" : "false") << "},\n"
              << " \"negctls\": {\"ok\": " << (neg_ok ? "true" : "false") << ", \"cases\": [";
            for (size_t i = 0; i < negs.size(); ++i)
                r << (i ? ", " : "") << "{\"name\": \"" << json_escape(negs[i].first) << "\", \"ok\": "
                  << (negs[i].second ? "true" : "false") << "}";
            r << "]}\n}\n";
        }
    }
    std::printf("exl3_dense_decode_remediation_probe: ok=%d checks=%d failed=%d matrices=%lld threads=%u "
                "setup_s=%.4f decode_tok_s_base=%.3f decode_tok_s_bf16=%.3f decode_tok_s_cached=%.3f "
                "decode_tok_s_fused=%.3f prefill_tok_s_base=%.3f prefill_tok_s_bf16=%.3f "
                "prefill_tok_s_cached=%.3f parity_max_rel=%.3g cached_rel=%.3g fused_rel=%.3g\n",
                ok ? 1 : 0, g_checks, g_fails, (long long) M, pth, setup_s, decode_tok_s_base,
                decode_tok_s_bf16, decode_tok_s_cached, decode_tok_s_fused, prefill_tok_s_base,
                prefill_tok_s_bf16, prefill_tok_s_cached, parity_max_rel, cached_max_rel, fused_max_rel);

    for (auto& m : mats) {
        if (m.d_blob) (void) hipFree(m.d_blob);
        if (m.d_wbf16) (void) hipFree(m.d_wbf16);
        if (m.d_wcache16) (void) hipFree(m.d_wcache16);
    }
    if (d_yf) (void) hipFree(d_yf);
    if (d_yc) (void) hipFree(d_yc);
    if (d_yb) (void) hipFree(d_yb);
    if (d_ya) (void) hipFree(d_ya);
    if (d_xf) (void) hipFree(d_xf);
    if (d_xb) (void) hipFree(d_xb);
    if (d_xa) (void) hipFree(d_xa);
    if (d_f32) (void) hipFree(d_f32);
    if (d_inner) (void) hipFree(d_inner);
    if (d_w16) (void) hipFree(d_w16);
    if (handle) (void) hipblasDestroy(handle);
    if (stream) (void) hipStreamDestroy(stream);
    return ok ? 0 : 1;
}
