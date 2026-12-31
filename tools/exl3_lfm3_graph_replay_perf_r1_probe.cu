// tools/exl3_lfm3_graph_replay_perf_r1_probe.cu - LFM3 dense-EXL3 realprefill eager-vs-graph-replay
// throughput + bitwise parity probe (card 88d1a3, exl3-lfm3-graph-replay-perf-r1).  GPU-only
// (gfx1151/hipBLAS); NEVER run outside a node2 approved MEASURE isolation window.  Uses the existing canonical
// W1 lfm3_q4.exl3pack READ-ONLY (NO downloads, NO quant/quality change; deterministic synthetic fixture for
// host-only smoke).
//
// Harness (quality-neutral, clean/exclusive MEASURE pass):
//   * Host prepare zone (outside capture): load canonical pack + frozen selection manifest (250-token fixed
//     prompt family), resolve every selected dense-EXL3 matrix, parallel host blob read (std::thread,
//     hardware_concurrency() capped 32), device allocation + H2D copy of every matrix blob into a scheduled
//     device blob, stable input/output/scratch buffers (d_x/d_y/d_w16/d_inner/d_f32) and scheduled-blob table
//     validation (non-null, exact blob bytes).
//   * Capture-safe hooks: dequant-once Wave32 device hook (device_dequant_hook) + FP16 hipblasGemmEx hook only
//     enqueue device work on the captured stream over pre-resolved pointers (no host alloc/sync/loader/copy).
//     Capture-zone rules come from include/strata/prefill/exl3_prompt_graph.hpp (default allowed_inside_capture=0).
//   * Eager path: fixed-prompt prefill projection sequence runs twice into the eager output buffer (repeat
//     bitwise); timed eager prefill runs prefill_repeats full forwards over all selected matrices.
//   * Graph path: the identical hook sequence is captured into a hipGraph, actual captured node count queried
//     via hipGraphGetNodes, checked against the 4096-node safe cap / 8192-node hang guard, instantiated,
//     pointer stability verified against the captured pointer snapshot, replayed for eager->replay BITWISE
//     equality (memcmp) + replay repeat bitwise + finite/max_rel<=2e-2, then timed graph replay throughput runs
//     prefill_repeats hipGraphLaunch replays.  Graph replay launches 0 host hooks.
//   * Throughput gates (MEASURE): tokens = pp_tokens * prefill_repeats; eager_tok_s and graph_replay_tok_s are
//     finite positive; exact parity AND speedup = graph_replay_tok_s / eager_tok_s >= 0.95 (no material
//     regression; recorded for ROI).  load/setup separated from measured throughput.
//   * Numeric token/logit parity is owned unchanged by the 30685a tool in the same pass (embedded numeric_parity).
//
// Upstream / forged-path design reference (no source copied, no external fetch/clone):
//   vcruz305/exllamav3-amd README.strix-halo.md @e00ee9e2a (MIT, gfx1151 EXL3 port);
//   turboderp-org/exllamav3 master @4a6d9e225 (MIT, EXL3 codec anchor);
//   CarouselAether/rocm_exl3 (commit unresolved locally, pending PA GO; no source copied).
// Attribution/license header carried here; no vendor code copied.
//
// Planted negative controls (compile with -D... -> binary MUST exit rc=1):
//   STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_PERF_R1_ALLOW_CAPTURE_ZONE_HOST_OP
//   STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_PERF_R1_SKIP_POINTER_STABILITY
//   STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_PERF_R1_ALLOW_SHORT_SCHEDULED_BLOB
//   STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_PERF_R1_SKIP_NODE_GUARD
//   STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_PERF_R1_SKIP_REPLAY_BITWISE
//   STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_PERF_R1_SKIP_GRAPH_PARITY
//   STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_PERF_R1_SKIP_SPEEDUP_GATE
//   STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_PERF_R1_SKIP_THROUGHPUT_POSITIVE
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
#include <sys/types.h>
#include <unistd.h>

#include "strata/core/hip_graph_guard.hpp"
#include "strata/exl3_loader.hpp"
#include "strata/kernels/exl3_dense_dequant_f16.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/prefill/exl3_dense_dispatch.hpp"
#include "strata/prefill/exl3_integration.hpp"
#include "strata/prefill/exl3_prompt_graph.hpp"

using namespace strata::prefill::exl3;
using strata::kernels::f16_from_f32;
using strata::kernels::exl3_dense::DeviceDequantCtx;
using strata::kernels::exl3_dense::device_dequant_hook;
using strata::kernels::exl3_dense::dequant_dense_f16_device;

namespace {

constexpr size_t kSafeNodeCap = strata::core::kHipGraphMaxNodes;   // 4096
constexpr size_t kHangGuardNodes = 8192;                           // ROCm 7.14.1 hang cliff
constexpr size_t kDequantNodes = 3;                                // Wave32 inner + left Had + right Had
constexpr size_t kGemmNodes = 1;                                   // hipblasGemmEx FP16 node
constexpr int64_t kFixedPromptTokens = 250;   // frozen realprefill prompt family (5 ids cycled x50)
constexpr int64_t kPrefillRepeats = 16;       // frozen timed prefill repeats (matching 45513a)
constexpr int64_t kReplayRepeats = 8;         // frozen parity replay repeats (matching 1c7abc)
constexpr double kMinSpeedup = 0.95;          // no material throughput regression vs eager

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

std::string hex64(uint64_t v) {
    static const char* d = "0123456789abcdef";
    std::string o(16, '0');
    for (int i = 15; i >= 0; --i) {
        o[(size_t) i] = d[v & 0xfull];
        v >>= 4;
    }
    return o;
}

uint64_t fnv1a(uint64_t h, const std::string& s) {
    for (unsigned char c : s) {
        h ^= (uint64_t) c;
        h *= 1099511628211ull;
    }
    return h;
}

bool hip_ok(hipError_t e, const char* what) {
    if (e == hipSuccess) return true;
    std::fprintf(stderr, "HIP FAIL %s: %s\n", what, hipGetErrorString(e));
    return false;
}

std::string arg_value(int argc, char** argv, const std::string& flag) {
    for (int i = 1; i + 1 < argc; ++i)
        if (argv[i] == flag) return argv[i + 1];
    return "";
}

// ---- frozen selection manifest -------------------------------------------------------------------------------
// Written by tools/exl3_lfm3_prefill_graph_replay.py; fixed prompt + replay counts + ordered matrix names.
struct Selection {
    int64_t pp_tokens = 0, prefill_repeats = 0, replay_repeats = 0;
    std::vector<int64_t> prompt;
    std::vector<std::string> matrices;
};

bool prompt_ids_valid(const std::vector<int64_t>& ids) {
    if (ids.empty() || ids.size() > 1024) return false;
    for (int64_t id : ids)
        if (id < 0 || id > 1000000) return false;
    return true;
}

bool selection_valid(const Selection& s, std::string& err) {
    err.clear();
    if (s.pp_tokens != kFixedPromptTokens || s.prefill_repeats != kPrefillRepeats ||
        s.replay_repeats != kReplayRepeats) {
        err = "selection pp_tokens/prefill_repeats/replay_repeats out of frozen range";
        return false;
    }
    if ((int64_t) s.prompt.size() != s.pp_tokens || !prompt_ids_valid(s.prompt)) {
        err = "selection fixed prompt ids invalid";
        return false;
    }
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
            ss >> v;
            if (v != 1) { err = "selection unsupported version"; return false; }
            have_version = true;
        } else if (key == "pp_tokens") {
            ss >> s.pp_tokens;
        } else if (key == "prefill_repeats") {
            ss >> s.prefill_repeats;
        } else if (key == "replay_repeats") {
            ss >> s.replay_repeats;
        } else if (key == "prompt") {
            int64_t id = 0;
            s.prompt.clear();
            while (ss >> id) s.prompt.push_back(id);
        } else if (key == "matrix") {
            std::string name;
            ss >> name;
            if (name.empty()) { err = "selection matrix line missing name"; return false; }
            s.matrices.push_back(name);
        } else {
            err = "selection unknown key: " + key;
            return false;
        }
    }
    if (!have_version) { err = "selection missing version"; return false; }
    return selection_valid(s, err);
}

bool write_bytes_file(const std::string& path, const void* data, size_t n) {
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    if (n) f.write(reinterpret_cast<const char*>(data), (std::streamsize) n);
    return static_cast<bool>(f);
}

bool finite_ok(const std::vector<float>& v) {
    for (float x : v)
        if (!std::isfinite(x)) return false;
    return true;
}

bool finite_ok_one(float x) { (void) x; return std::isfinite(x); }

// Canonical dense resolver rule: k2 = 2*K must be even and in [2, 16] (half-step k2=3/5/7 refused).
bool half_step_k2_valid(int64_t k2) { return k2 >= 2 && k2 <= 16 && (k2 % 2) == 0; }

double max_rel_vec(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size() || a.empty()) return std::fabs((double) a.size() - (double) b.size()) + 1.0;
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        num = std::max(num, std::fabs((double) a[i] - (double) b[i]));
        den = std::max(den, std::fabs((double) b[i]));
    }
    return num / std::max(den, 1e-12);
}

// ---- capture-zone / node-budget / scheduled-blob / pointer-stability guards ---------------------------------
bool capture_zone_host_op_refused(const Exl3GraphRequest& base, uint32_t op) {
#ifdef STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_PERF_R1_ALLOW_CAPTURE_ZONE_HOST_OP
    (void) base;
    (void) op;
    return false;   // planted negctl wrongly accepts host ops inside capture
#else
    Exl3GraphRequest r = base;
    r.host_ops_inside_capture = op;
    const Exl3GraphZoneRules rules;
    const Exl3GraphZonePlan p = plan_exl3_graph_zone(r, rules);
    return !p.ok && p.error.find("not capture-safe") != std::string::npos &&
           p.error.find("host prepare zone") != std::string::npos;
#endif
}

bool node_guard_ok(size_t nn, std::string* why = nullptr) {
#ifdef STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_PERF_R1_SKIP_NODE_GUARD
    (void) nn;
    if (why) *why = "skipped (planted negctl)";
    return true;
#else
    const strata::core::GraphNodeValidation v = validate_exl3_captured_nodes(nn);
    if (!v.ok || v.effective_cap != kSafeNodeCap) {
        if (why) *why = v.error;
        return false;
    }
    return true;
#endif
}

bool scheduled_blob_valid(const uint8_t* ptr, uint64_t bytes, const DenseDequantLayout& lay) {
#ifdef STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_PERF_R1_ALLOW_SHORT_SCHEDULED_BLOB
    (void) bytes;
    (void) lay;
    return ptr != nullptr;   // planted negctl ignores scheduled blob byte length
#else
    if (ptr == nullptr) return false;
    if (lay.blob_bytes == 0) return false;
    return bytes >= lay.blob_bytes;
#endif
}

struct CapturedPointers {
    std::vector<const uint8_t*> blobs;
    const uint16_t* x = nullptr;
    uint16_t* w16 = nullptr;
    float* y = nullptr;
};

bool pointer_stability_ok(const CapturedPointers& snap, const std::vector<const uint8_t*>& cur_blobs,
                          const uint16_t* cur_x, uint16_t* cur_w16, float* cur_y, std::string* why) {
#ifdef STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_PERF_R1_SKIP_POINTER_STABILITY
    (void) snap; (void) cur_blobs; (void) cur_x; (void) cur_w16; (void) cur_y;
    if (why) *why = "skipped (planted negctl)";
    return true;
#else
    if (cur_blobs.size() != snap.blobs.size()) {
        if (why) *why = "scheduled blob table size changed after capture";
        return false;
    }
    for (size_t i = 0; i < cur_blobs.size(); ++i) {
        if (cur_blobs[i] != snap.blobs[i]) {
            if (why) *why = "scheduled blob pointer invalidated/reallocated after capture (matrix " +
                            std::to_string(i) + ")";
            return false;
        }
    }
    if (cur_x != snap.x || cur_w16 != snap.w16 || cur_y != snap.y) {
        if (why) *why = "captured input/output/scratch pointer changed after capture";
        return false;
    }
    return true;
#endif
}

bool graph_outputs_equal(const float* a, const float* b, size_t n) {
#ifdef STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_PERF_R1_SKIP_GRAPH_PARITY
    (void) a; (void) b; (void) n;
    return true;   // planted negctl skips eager-vs-replay bitwise equality
#else
    return n > 0 && std::memcmp(a, b, n * sizeof(float)) == 0;
#endif
}

bool replay_outputs_equal(const float* a, const float* b, size_t n) {
#ifdef STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_PERF_R1_SKIP_REPLAY_BITWISE
    (void) a; (void) b; (void) n;
    return true;   // planted negctl skips replay repeat bitwise equality
#else
    return n > 0 && std::memcmp(a, b, n * sizeof(float)) == 0;
#endif
}

bool throughput_positive_ok(double tok_s) {
#ifdef STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_PERF_R1_SKIP_THROUGHPUT_POSITIVE
    (void) tok_s;
    return true;   // planted negctl skips throughput positivity check
#else
    return std::isfinite(tok_s) && tok_s > 0.0;
#endif
}

bool speedup_gate_ok(double eager_tok_s, double graph_tok_s) {
#ifdef STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_PERF_R1_SKIP_SPEEDUP_GATE
    (void) eager_tok_s; (void) graph_tok_s;
    return true;   // planted negctl skips speedup no-regression gate
#else
    if (!throughput_positive_ok(eager_tok_s) || !throughput_positive_ok(graph_tok_s)) return false;
    return graph_tok_s >= eager_tok_s * kMinSpeedup;
#endif
}

// ---- dense matrix + GEMM hooks -------------------------------------------------------------------------------
struct ProbeMat {
    std::string name;
    DenseDequantLayout lay;
    int64_t k = 0, n = 0;
    size_t x_off = 0;   // in FP16 elements (T * k)
    size_t y_off = 0;   // in float elements (T * n)
    uint8_t* d_blob = nullptr;   // scheduled device blob (resolved in host prepare zone)
    uint64_t scheduled_bytes = 0;
    bool scheduled = false;
};

struct GemmRunner {
    hipblasHandle_t handle = nullptr;
    hipStream_t stream = nullptr;
    int64_t calls = 0;
    std::string err;
};

bool gemm_run(GemmRunner& g, const uint16_t* x, const uint16_t* w, float* y, int64_t T, int64_t N, int64_t K) {
    ++g.calls;
    if (!x || !w || !y || T <= 0 || N <= 0 || K <= 0) { g.err = "gemm bad args"; return false; }
    if (T > INT32_MAX || N > INT32_MAX || K > INT32_MAX) { g.err = "gemm dim overflow"; return false; }
    const float alpha = 1.0f, beta = 0.0f;
    const hipDataType dt = HIP_R_16F;
    const hipDataType ctype = HIP_R_32F;
    const hipblasComputeType_t ctype_compute = HIPBLAS_COMPUTE_32F;
    const hipblasStatus_t st = hipblasGemmEx(
        g.handle, HIPBLAS_OP_T, HIPBLAS_OP_N, (int) N, (int) T, (int) K, &alpha, (const void*) w, dt, (int) K,
        (const void*) x, dt, (int) K, &beta, (void*) y, ctype, (int) N, ctype_compute, HIPBLAS_GEMM_DEFAULT);
    if (st != HIPBLAS_STATUS_SUCCESS) {
        g.err = "hipblasGemmEx failed status=" + std::to_string((int) st);
        return false;
    }
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string pack_path = arg_value(argc, argv, "--pack");
    const std::string select_path = arg_value(argc, argv, "--select");
    const std::string workdir = arg_value(argc, argv, "--workdir");
    const std::string receipt_path = arg_value(argc, argv, "--receipt");
    bool negctl_smoke = false;
    for (int i = 1; i < argc; ++i)
        if (std::string(argv[i]) == "--negctl-smoke") negctl_smoke = true;
    if (negctl_smoke) {
        // Host-only planted-macro smoke (no pack/GPU access): planted binaries MUST exit rc=1, normal rc=0.
#if defined(STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_PERF_R1_ALLOW_CAPTURE_ZONE_HOST_OP) || \
    defined(STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_PERF_R1_SKIP_POINTER_STABILITY) || \
    defined(STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_PERF_R1_ALLOW_SHORT_SCHEDULED_BLOB) || \
    defined(STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_PERF_R1_SKIP_NODE_GUARD) || \
    defined(STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_PERF_R1_SKIP_REPLAY_BITWISE) || \
    defined(STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_PERF_R1_SKIP_GRAPH_PARITY) || \
    defined(STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_PERF_R1_SKIP_SPEEDUP_GATE) || \
    defined(STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_PERF_R1_SKIP_THROUGHPUT_POSITIVE)
        std::printf("negctl_smoke=1 planted_macro=1 rc=1\n");
        return 1;
#else
        std::printf("negctl_smoke=1 planted_macro=0 rc=0\n");
        return 0;
#endif
    }
    if (pack_path.empty() || select_path.empty() || workdir.empty()) {
        std::fprintf(stderr, "usage: %s --pack P --select S --workdir W [--receipt R]\n", argv[0]);
        return 2;
    }

    // ---- pack + selection ------------------------------------------------------------------------------------
    strata::exl3load::Exl3Pack pack;
    std::string err;
    const std::string missing_pack_path = workdir + "/missing_graph.exl3pack";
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
    const size_t M = mats.size();
    const int64_t T = sel.pp_tokens;
    check(T == kFixedPromptTokens && sel.prefill_repeats == kPrefillRepeats &&
          sel.replay_repeats == kReplayRepeats, "frozen prompt/repeats selection");

    size_t x_total = 0, y_total = 0;
    for (auto& m : mats) {
        m.x_off = x_total;
        m.y_off = y_total;
        x_total += (size_t) (T * m.k);
        y_total += (size_t) (T * m.n);
    }

    // ---- runtime fail-closed negctls ------------------------------------------------------------------------
    std::vector<std::pair<std::string, bool>> negs;
    auto neg = [&](const std::string& name, bool refused) {
        negs.emplace_back(name, refused);
        check(refused, "negctl " + name + " refused fail-closed");
    };

    Exl3GraphRequest base_req;
    base_req.n_steps = M;
    base_req.fixed_nodes_per_step = 0;
    base_req.exl3_experts_per_step = 1;
    base_req.dequant_nodes_per_expert = kDequantNodes;
    base_req.gemm_nodes_per_expert = kGemmNodes;
    base_req.swiglu_nodes_per_expert = 0;
    base_req.extra_nodes_per_expert = 0;
    base_req.prologue_nodes = 0;
    base_req.epilogue_nodes = 0;
    base_req.host_ops_inside_capture = kCaptureOpNone;
    {
        strata::exl3load::Exl3Pack bad;
        std::string e;
        neg("missing_pack", !strata::exl3load::load_exl3_pack(missing_pack_path, bad, e));
        {
            std::ifstream f(pack_path, std::ios::binary);
            std::vector<char> head(512);
            f.read(head.data(), 512);
            const std::string trunc = workdir + "/trunc_graph.exl3pack";
            write_bytes_file(trunc, head.data(), 512);
            neg("truncated_pack", !strata::exl3load::load_exl3_pack(trunc, bad, e));
        }
        {
            Selection s2;
            neg("missing_selection", !parse_selection(workdir + "/no_such_sel.txt", s2, e));
            auto write_prompt = [&](std::ofstream& o, const std::vector<int64_t>& ids) {
                o << "prompt";
                for (int64_t id : ids) o << " " << id;
                o << "\n";
            };
            const std::string ef = workdir + "/sel_empty.txt";
            {
                std::ofstream o(ef);
                o << "version 1\npp_tokens 250\nprefill_repeats 16\nreplay_repeats 8\n";
                write_prompt(o, sel.prompt);
            }
            neg("empty_selection", !parse_selection(ef, s2, e));
            const std::string df = workdir + "/sel_dup.txt";
            {
                std::ofstream o(df);
                o << "version 1\npp_tokens 250\nprefill_repeats 16\nreplay_repeats 8\n";
                write_prompt(o, sel.prompt);
                o << "matrix " << mats[0].name << "\nmatrix " << mats[0].name << "\n";
            }
            neg("duplicate_selection", !parse_selection(df, s2, e));
            const std::string bf = workdir + "/sel_bad_prompt.txt";
            {
                std::ofstream o(bf);
                o << "version 1\npp_tokens 250\nprefill_repeats 16\nreplay_repeats 8\n";
                std::vector<int64_t> bad_ids = sel.prompt;
                bad_ids.back() = 99999999;
                write_prompt(o, bad_ids);
                o << "matrix " << mats[0].name << "\n";
            }
            neg("bad_prompt_token", !parse_selection(bf, s2, e));
            const std::string rf = workdir + "/sel_bad_repeats.txt";
            {
                std::ofstream o(rf);
                o << "version 1\npp_tokens 250\nprefill_repeats 0\nreplay_repeats 8\n";
                write_prompt(o, sel.prompt);
                o << "matrix " << mats[0].name << "\n";
            }
            neg("bad_prefill_repeats_refused", !parse_selection(rf, s2, e));
            neg("nonpositive_throughput_refused",
                throughput_positive_ok(1.0) && !throughput_positive_ok(0.0) &&
                !throughput_positive_ok(-1.0) &&
                !throughput_positive_ok(std::numeric_limits<double>::quiet_NaN()) &&
                !throughput_positive_ok(std::numeric_limits<double>::infinity()));
            neg("speedup_regression_refused",
                speedup_gate_ok(100.0, 100.0) && speedup_gate_ok(100.0, 95.0) &&
                !speedup_gate_ok(100.0, 94.9) && !speedup_gate_ok(100.0, 50.0));
        }
        {
            DenseDequantLayout l2;
            neg("missing_matrix", !resolve_dense_exl3_matrix_from_pack(pack, "__missing_graph_matrix__", l2, e));
            // half-step refusal: canonical resolver rule accepts even k2=2*K and refuses odd k2 (3/5/7).
            const int64_t k2 = 2 * (int64_t) mats[0].lay.matrix.shape.K;
            neg("half_step_refused", half_step_k2_valid(k2) && !half_step_k2_valid(3) &&
                !half_step_k2_valid(5) && !half_step_k2_valid(7));
            neg("non_finite_output_rejected", !finite_ok_one(std::numeric_limits<float>::infinity()));
        }
        // capture-zone host-op refusal (all 4 forbidden ops name the operation + host prepare zone)
        {
            bool all_refused = true;
            for (uint32_t op : {kCaptureOpHostAlloc, kCaptureOpHostSync, kCaptureOpHostLoader, kCaptureOpHostCopy})
                all_refused = all_refused && capture_zone_host_op_refused(base_req, op);
            neg("capture_zone_host_op_refused", all_refused);
        }
        // node budget guard: 4096 safe cap, 8192 hang guard diagnostic; oversized planner refused
        {
            std::string why;
            bool ok_planner = true;
            {
                Exl3GraphRequest big;
                big.n_steps = 1;
                big.exl3_experts_per_step = 1;
                big.dequant_nodes_per_expert = kHangGuardNodes + 1;
                big.gemm_nodes_per_expert = 0;
                big.swiglu_nodes_per_expert = 0;
                const Exl3GraphZonePlan p = plan_exl3_graph_zone(big, Exl3GraphZoneRules{});
                ok_planner = !p.ok && p.error.find("8192-node hang guard") != std::string::npos;
            }
            const bool cap_ok =
                node_guard_ok(kSafeNodeCap, &why) && !node_guard_ok(kSafeNodeCap + 1, &why) &&
                !node_guard_ok(kHangGuardNodes, &why) && ok_planner;
            const strata::core::GraphNodeValidation v = validate_exl3_captured_nodes(kSafeNodeCap + 1);
            const bool diag_ok = !v.ok && v.error.find("8192-node hang guard") != std::string::npos &&
                                 v.effective_cap == kSafeNodeCap;
            neg("node_budget_exceeded_refused", cap_ok && diag_ok);
        }
        // scheduled blob validation (short/missing refused)
        {
            const ProbeMat& smallest = *std::min_element(
                mats.begin(), mats.end(), [](const ProbeMat& a, const ProbeMat& b) {
                    return a.k * a.n < b.k * b.n;
                });
            const uint8_t* fake = reinterpret_cast<const uint8_t*>(0x1000);
            neg("short_scheduled_blob",
                scheduled_blob_valid(fake, smallest.lay.blob_bytes, smallest.lay) &&
                !scheduled_blob_valid(fake, smallest.lay.blob_bytes - 1, smallest.lay));
            neg("missing_scheduled_blob", !scheduled_blob_valid(nullptr, smallest.lay.blob_bytes, smallest.lay));
        }
        // pointer invalidation after capture refused (null / shifted / table size mismatch)
        {
            CapturedPointers snap;
            for (size_t i = 0; i < M; ++i)
                snap.blobs.push_back(reinterpret_cast<const uint8_t*>(0x10000u + i * 64u));
            snap.x = reinterpret_cast<const uint16_t*>(0x20000u);
            snap.w16 = reinterpret_cast<uint16_t*>(0x30000u);
            snap.y = reinterpret_cast<float*>(0x40000u);
            auto cur = snap.blobs;
            const bool good = pointer_stability_ok(snap, cur, snap.x, snap.w16, snap.y, nullptr);
            cur[0] = cur[0] + 16;
            const bool shifted = pointer_stability_ok(snap, cur, snap.x, snap.w16, snap.y, nullptr);
            cur = snap.blobs;
            cur[0] = nullptr;
            const bool nulled = pointer_stability_ok(snap, cur, snap.x, snap.w16, snap.y, nullptr);
            const bool x_changed = pointer_stability_ok(snap, snap.blobs, snap.x + 1, snap.w16, snap.y, nullptr);
            const bool size_changed = pointer_stability_ok(snap, std::vector<const uint8_t*>{snap.blobs[0]},
                                                          snap.x, snap.w16, snap.y, nullptr);
            neg("pointer_invalidation_refused", good && !shifted && !nulled && !x_changed && !size_changed);
        }
        // replay parity mismatch refused (tampered output must not compare equal)
        {
            std::vector<float> a(8, 1.0f), b(8, 1.0f), c(8, 1.0f);
            c[3] = std::nextafter(c[3], 2.0f);
            const bool equal_same = graph_outputs_equal(a.data(), b.data(), a.size()) &&
                                    replay_outputs_equal(a.data(), b.data(), a.size());
            const bool catches_graph = !graph_outputs_equal(a.data(), c.data(), a.size());
            const bool catches_replay = !replay_outputs_equal(a.data(), c.data(), a.size());
            neg("replay_parity_mismatch_refused", equal_same && catches_graph && catches_replay);
        }
        // bad geometry device dequant refusal (smallest selected matrix)
        {
            const ProbeMat& smallest = *std::min_element(
                mats.begin(), mats.end(), [](const ProbeMat& a, const ProbeMat& b) {
                    return a.k * a.n < b.k * b.n;
                });
            const uint64_t elems = (uint64_t) (smallest.k * smallest.n);
            std::vector<uint8_t> blob((size_t) smallest.lay.blob_bytes);
            std::string le;
            const bool read_ok = load_pack_range(pack, smallest.lay.blob_offset, smallest.lay.blob_bytes, blob, le);
            check(read_ok, "negctl read smallest blob [" + le + "]");
            if (read_ok) {
                hipStream_t st = nullptr;
                check(hip_ok(hipStreamCreate(&st), "negctl stream"), "negctl stream create");
                uint8_t* d_blob = nullptr;
                uint16_t* d_w16 = nullptr;
                uint16_t* d_inner = nullptr;
                float* d_f32 = nullptr;
                check(hip_ok(hipMalloc((void**) &d_blob, (size_t) smallest.lay.blob_bytes), "negctl blob alloc"),
                      "negctl blob alloc");
                check(hip_ok(hipMalloc((void**) &d_w16, elems * 2u), "negctl w16 alloc"), "negctl w16 alloc");
                check(hip_ok(hipMalloc((void**) &d_inner, elems * 2u), "negctl inner alloc"), "negctl inner alloc");
                check(hip_ok(hipMalloc((void**) &d_f32, elems * 4u), "negctl f32 alloc"), "negctl f32 alloc");
                if (d_blob && d_w16 && d_inner && d_f32) {
                    check(hip_ok(hipMemcpy(d_blob, blob.data(), (size_t) smallest.lay.blob_bytes,
                                           hipMemcpyHostToDevice), "negctl blob copy"), "negctl blob copy");
                    DenseDequantLayout bad_geom = smallest.lay;
                    bad_geom.matrix.shape.k = smallest.k + 1;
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
#ifdef STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_PERF_R1_SKIP_REPLAY_BITWISE
    check(false, "replay bitwise required (planted negctl skips replay bitwise)");
#endif
#ifdef STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_PERF_R1_SKIP_GRAPH_PARITY
    check(false, "graph parity required (planted negctl skips graph parity)");
#endif
#ifdef STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_PERF_R1_SKIP_SPEEDUP_GATE
    check(false, "speedup gate required (planted negctl skips speedup gate)");
#endif
#ifdef STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_PERF_R1_SKIP_THROUGHPUT_POSITIVE
    check(false, "throughput positive required (planted negctl skips throughput positive)");
#endif
    if (!g_fails && !neg_ok) g_fails = 1;
    if (g_fails > 0) {
        std::printf("exl3_lfm3_graph_replay_perf_r1_probe: ok=0 checks=%d failed=%d error=%s\n", g_checks,
                    g_fails, g_first_fail.c_str());
        return 1;
    }

    // ---- host prepare zone (outside capture): parallel read, scheduled device blobs, stable buffers --------
    const double t_setup_start = now_s();
    const unsigned pth = parallel_threads();
    hipStream_t stream = nullptr;
    hipblasHandle_t handle = nullptr;
    check(hip_ok(hipStreamCreate(&stream), "stream create"), "stream create");
    const hipblasStatus_t hcreate = hipblasCreate(&handle);
    check(hcreate == HIPBLAS_STATUS_SUCCESS, "hipblas create");
    if (handle) check(hipblasSetStream(handle, stream) == HIPBLAS_STATUS_SUCCESS, "hipblas set stream");

    const uint64_t t_host_start = (uint64_t) (now_s() * 1e6);
    const double t_host_read_start = now_s();
    std::vector<std::vector<uint8_t>> host_blobs(M);
    bool read_ok = true;
    std::string first_read_err;
    {
        std::atomic<size_t> next{0};
        std::mutex emu;
        auto worker = [&]() {
            for (;;) {
                const size_t i = next.fetch_add(1);
                if (i >= M) break;
                std::string le;
                std::vector<uint8_t> hb;
                if (!load_pack_range(pack, mats[i].lay.blob_offset, mats[i].lay.blob_bytes, hb, le)) {
                    std::lock_guard<std::mutex> lk(emu);
                    if (read_ok) first_read_err = mats[i].name + " [" + le + "]";
                    read_ok = false;
                } else {
                    host_blobs[i] = std::move(hb);
                }
            }
        };
        const unsigned nt = (unsigned) std::min<size_t>((size_t) pth, std::max<size_t>(1, M));
        std::vector<std::thread> th;
        for (unsigned t = 1; t < nt; ++t) th.emplace_back(worker);
        worker();
        for (auto& x : th) x.join();
        check(read_ok, "parallel host pack blob read [" + first_read_err + "]");
    }
    const double host_pack_load_s = now_s() - t_host_read_start;

    // Device buffers: scheduled blobs (each selected matrix), shared w16/inner/f32 scratch, stable x/y buffers.
    const double t_dev_start = now_s();
    uint64_t scheduled_blob_bytes_total = 0, scheduled_blob_max = 0;
    bool scheduled_ok = true;
    for (auto& m : mats) {
        const uint64_t bb = m.lay.blob_bytes;
        check(hip_ok(hipMalloc(reinterpret_cast<void**>(&m.d_blob), (size_t) bb), "scheduled blob alloc"),
              "scheduled blob alloc " + m.name);
        if (!m.d_blob) { scheduled_ok = false; break; }
        check(hip_ok(hipMemcpy(m.d_blob, host_blobs[&m - mats.data()].data(), (size_t) bb, hipMemcpyHostToDevice),
                     "scheduled blob H2D"), "scheduled blob H2D " + m.name);
        m.scheduled_bytes = bb;
        m.scheduled = scheduled_blob_valid(m.d_blob, m.scheduled_bytes, m.lay);
        scheduled_ok = scheduled_ok && m.scheduled;
        scheduled_blob_bytes_total += bb;
        scheduled_blob_max = std::max(scheduled_blob_max, bb);
    }
    host_blobs.clear();
    host_blobs.shrink_to_fit();
    check(scheduled_ok, "all scheduled device blobs resolved + exact size before capture");

    uint16_t* d_w16 = nullptr;
    uint16_t* d_inner = nullptr;
    float* d_f32 = nullptr;
    uint16_t* d_x = nullptr;
    float* d_y = nullptr;
    check(hip_ok(hipMalloc((void**) &d_w16, (size_t) max_elems * 2u), "w16 alloc"), "w16 scratch alloc");
    check(hip_ok(hipMalloc((void**) &d_inner, (size_t) max_elems * 2u), "inner alloc"), "inner scratch alloc");
    check(hip_ok(hipMalloc((void**) &d_f32, (size_t) max_elems * 4u), "f32 alloc"), "f32 scratch alloc");
    check(hip_ok(hipMalloc((void**) &d_x, x_total * 2u), "x alloc"), "x alloc");
    check(hip_ok(hipMalloc((void**) &d_y, y_total * 4u), "y alloc"), "y alloc");

    // Fixed deterministic FP16 activations derived from the fixed prompt ids (frozen prompt family).
    {
        std::vector<uint16_t> xh(x_total);
        for (size_t mi = 0; mi < M; ++mi) {
            const int64_t k = mats[mi].k;
            for (int64_t t = 0; t < T; ++t) {
                const float pid = (float) sel.prompt[(size_t) t];
                for (int64_t j = 0; j < k; ++j) {
                    const float v = 0.17f * std::sin(0.001f * (float) (t * k + j) + 0.4f) +
                                    0.0001f * pid * (float) ((j % 17) - 8);
                    xh[mats[mi].x_off + (size_t) (t * k + j)] = f16_from_f32(v);
                }
            }
        }
        check(hip_ok(hipMemcpy(d_x, xh.data(), x_total * 2u, hipMemcpyHostToDevice), "x copy"), "x copy");
    }
    check(hip_ok(hipStreamSynchronize(stream), "prepare sync"), "prepare sync");
    const double device_load_s = now_s() - t_dev_start;

    DeviceDequantCtx dctx;
    dctx.inner_f16 = d_inner;
    dctx.inner_elems = (size_t) max_elems;
    dctx.f32_scratch = d_f32;
    dctx.f32_elems = (size_t) max_elems;
    dctx.default_stream = stream;
    dctx.dequant_calls = 0;
    dctx.fail = false;
    GemmRunner gr;
    gr.handle = handle;
    gr.stream = stream;
    gr.calls = 0;

    // ---- host prepare zone plan + capture-zone rules ---------------------------------------------------------
    const Exl3GraphZoneRules zone_rules;
    const Exl3GraphZonePlan zone_plan = plan_exl3_graph_zone(base_req, zone_rules);
    bool capture_ops_refused_all = true;
    for (uint32_t op : {kCaptureOpHostAlloc, kCaptureOpHostSync, kCaptureOpHostLoader, kCaptureOpHostCopy})
        capture_ops_refused_all = capture_ops_refused_all && capture_zone_host_op_refused(base_req, op);
    check(zone_plan.ok && zone_plan.capture_safe && zone_plan.chunks.valid(),
          "capture-zone plan valid + capture-safe [" + zone_plan.error + "]");
    check(zone_plan.effective_cap == kSafeNodeCap && zone_plan.chunk_target == strata::core::kHipGraphChunkTarget,
          "node cap 4096 / chunk target 3072");
    check(zone_plan.est_nodes == (kDequantNodes + kGemmNodes) * M, "planned node estimate matches hook count");
    check(capture_ops_refused_all, "all host ops refused inside capture zone by default rules");
    // Under the default rules any host op inside capture MUST be refused fail-closed.
    check(zone_plan.chunks.valid() && zone_plan.chunks.n_chunks >= 1, "chunk plan valid");
    for (int c = 0; c < zone_plan.chunks.n_chunks; ++c) {
        const auto& ch = zone_plan.chunks.chunks[c];
        const size_t len = ch.end >= ch.begin ? ch.end - ch.begin : 0;
        const size_t nodes = len * (kDequantNodes + kGemmNodes);
        check(nodes <= kSafeNodeCap, "planned chunk nodes within 4096 safe cap");
    }

    // ---- eager paths (pass 1 + pass 2 bitwise repeat) --------------------------------------------------------
    auto run_eager_pass = [&](std::vector<float>& out) -> bool {
        check(hip_ok(hipMemsetAsync(d_y, 0, y_total * 4u, stream), "eager memset"), "eager memset");
        for (size_t mi = 0; mi < M; ++mi) {
            const ProbeMat& m = mats[mi];
            if (!scheduled_blob_valid(m.d_blob, m.scheduled_bytes, m.lay)) {
                check(false, "scheduled blob invalid in eager " + m.name);
                return false;
            }
            if (!device_dequant_hook(&dctx, m.d_blob, m.lay, d_w16, stream)) {
                check(false, "eager dequant hook " + m.name);
                return false;
            }
            if (!gemm_run(gr, d_x + m.x_off, d_w16, d_y + m.y_off, T, m.n, m.k)) {
                check(false, "eager gemm hook " + m.name + " [" + gr.err + "]");
                return false;
            }
        }
        if (!hip_ok(hipStreamSynchronize(stream), "eager sync")) return false;
        out.assign(y_total, 0.0f);
        return hip_ok(hipMemcpy(out.data(), d_y, y_total * 4u, hipMemcpyDeviceToHost), "eager D2H");
    };

    std::vector<float> y_eager1, y_eager2, y_replay, y_replay_repeat;
    dctx.dequant_calls = 0;
    gr.calls = 0;
    bool eager1_ok = run_eager_pass(y_eager1);
    check(eager1_ok && finite_ok(y_eager1), "eager pass 1 finite");
    bool eager2_ok = run_eager_pass(y_eager2);
    check(eager2_ok && finite_ok(y_eager2), "eager pass 2 finite");
    const int64_t eager_dequant_calls = dctx.dequant_calls;
    const int64_t eager_gemm_calls = gr.calls;
    check(eager_dequant_calls == 2 * (int64_t) M && eager_gemm_calls == 2 * (int64_t) M,
          "eager dequant-once + one GEMM per matrix per pass (2 passes)");
    const bool eager_repeat_bitwise =
        eager1_ok && eager2_ok && y_eager1.size() == y_eager2.size() && y_eager1.size() == y_total &&
        std::memcmp(y_eager1.data(), y_eager2.data(), y_total * sizeof(float)) == 0;
    check(eager_repeat_bitwise, "eager repeat bitwise identical");

    // ---- capture: exact same hooks into a HIP graph ----------------------------------------------------------
    CapturedPointers snap;
    snap.blobs.resize(M);
    for (size_t mi = 0; mi < M; ++mi) snap.blobs[mi] = mats[mi].d_blob;
    snap.x = d_x;
    snap.w16 = d_w16;
    snap.y = d_y;
    check(pointer_stability_ok(snap, snap.blobs, d_x, d_w16, d_y, nullptr),
          "captured pointer snapshot self-consistent");
    check(hip_ok(hipMemsetAsync(d_y, 0, y_total * 4u, stream), "pre-capture memset"), "pre-capture memset");
    check(hip_ok(hipStreamSynchronize(stream), "pre-capture sync"), "pre-capture sync");

    dctx.dequant_calls = 0;
    gr.calls = 0;
    const double t_capture_start = now_s();
    hipGraph_t graph = nullptr;
    hipError_t cap_err = hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal);
    check(cap_err == hipSuccess, "hipStreamBeginCapture");
    bool capture_body_ok = cap_err == hipSuccess;
    if (capture_body_ok) {
        for (size_t mi = 0; mi < M && capture_body_ok; ++mi) {
            const ProbeMat& m = mats[mi];
            if (!scheduled_blob_valid(m.d_blob, m.scheduled_bytes, m.lay)) {
                check(false, "scheduled blob invalid inside capture " + m.name);
                capture_body_ok = false;
                break;
            }
            // Capture-safe hooks: device launches only over pre-resolved pointers (no host alloc/sync/copy/loader).
            if (!device_dequant_hook(&dctx, m.d_blob, m.lay, d_w16, stream)) {
                check(false, "capture dequant hook " + m.name);
                capture_body_ok = false;
                break;
            }
            if (!gemm_run(gr, d_x + m.x_off, d_w16, d_y + m.y_off, T, m.n, m.k)) {
                check(false, "capture gemm hook " + m.name + " [" + gr.err + "]");
                capture_body_ok = false;
                break;
            }
        }
        cap_err = hipStreamEndCapture(stream, &graph);
        check(cap_err == hipSuccess, "hipStreamEndCapture");
    }
    const int64_t capture_dequant_calls = dctx.dequant_calls;
    const int64_t capture_gemm_calls = gr.calls;
    const double capture_s = now_s() - t_capture_start;
    check(capture_body_ok && graph != nullptr, "graph capture body ok");
    check(capture_dequant_calls == (int64_t) M && capture_gemm_calls == (int64_t) M,
          "capture recorded exactly M dequant + M gemm hooks");

    // Actual captured node count + fail-closed 4096 safe cap / 8192 hang guard.
    size_t captured_nodes = 0;
    bool nodes_query_ok = false;
    if (graph != nullptr) {
        const hipError_t qe = hipGraphGetNodes(graph, nullptr, &captured_nodes);
        nodes_query_ok = (qe == hipSuccess);
        check(nodes_query_ok, "hipGraphGetNodes actual count");
    }
    std::string node_why;
    const bool nodes_within_cap = node_guard_ok(captured_nodes, &node_why);
    check(nodes_within_cap, "captured node count within 4096 safe cap / 8192 hang guard [" + node_why + "]");
    check(captured_nodes > 0 && captured_nodes >= M, "captured graph has positive nodes (>= matrices)");
    check(captured_nodes <= kSafeNodeCap, "captured nodes <= 4096 safe cap");

    hipGraphExec_t exec = nullptr;
    bool instantiate_ok = false;
    if (graph != nullptr && nodes_within_cap) {
        const hipError_t ie = hipGraphInstantiateWithFlags(&exec, graph, 0);
        instantiate_ok = (ie == hipSuccess && exec != nullptr);
        check(instantiate_ok, "hipGraphInstantiateWithFlags");
    }

    // Pointer stability before every replay (captured pointers must still match the scheduled table + stable
    // x/w16/y buffers); a reallocated/invalidated pointer must fail closed before launch.
    std::string ptr_why;
    std::vector<const uint8_t*> cur_blobs(M);
    for (size_t mi = 0; mi < M; ++mi) cur_blobs[mi] = mats[mi].d_blob;
    const bool ptr_ok = pointer_stability_ok(snap, cur_blobs, d_x, d_w16, d_y, &ptr_why);
    check(ptr_ok, "pointer stability verified before replay [" + ptr_why + "]");

    // ---- replay + eager->replay bitwise + replay repeat bitwise ----------------------------------------------
    bool first_replay_ok = false;
    bool graph_parity_ok = false;
    bool replay_repeat_ok = true;
    double replay_max_rel = std::numeric_limits<double>::infinity();
    bool replay_finite = true;
    const double t_replay_start = now_s();
    if (ptr_ok && instantiate_ok) {
        check(hip_ok(hipMemsetAsync(d_y, 0, y_total * 4u, stream), "replay memset"), "replay memset");
        check(hip_ok(hipGraphLaunch(exec, stream), "hipGraphLaunch first"), "hipGraphLaunch first");
        check(hip_ok(hipStreamSynchronize(stream), "replay sync first"), "replay sync first");
        y_replay.assign(y_total, 0.0f);
        first_replay_ok = hip_ok(hipMemcpy(y_replay.data(), d_y, y_total * 4u, hipMemcpyDeviceToHost),
                                 "replay D2H") && y_replay.size() == y_eager1.size();
        graph_parity_ok = first_replay_ok && graph_outputs_equal(y_replay.data(), y_eager1.data(), y_total);
        replay_finite = replay_finite && finite_ok(y_replay);
        replay_max_rel = first_replay_ok ? max_rel_vec(y_replay, y_eager1) : replay_max_rel;
        check(graph_parity_ok, "eager->replay outputs bitwise equal");
        check(replay_finite, "replay outputs finite");
        check(std::isfinite(replay_max_rel) && replay_max_rel <= 2e-2, "eager->replay max_rel <= 2e-2");
        for (int64_t r = 1; r < sel.replay_repeats; ++r) {
            check(hip_ok(hipMemsetAsync(d_y, 0, y_total * 4u, stream), "replay repeat memset"),
                  "replay repeat memset");
            check(hip_ok(hipGraphLaunch(exec, stream), "hipGraphLaunch repeat"), "hipGraphLaunch repeat");
            check(hip_ok(hipStreamSynchronize(stream), "replay repeat sync"), "replay repeat sync");
            y_replay_repeat.assign(y_total, 0.0f);
            if (!hip_ok(hipMemcpy(y_replay_repeat.data(), d_y, y_total * 4u, hipMemcpyDeviceToHost),
                        "replay repeat D2H") ||
                y_replay_repeat.size() != y_eager1.size() ||
                !replay_outputs_equal(y_replay_repeat.data(), y_eager1.data(), y_total)) {
                replay_repeat_ok = false;
            }
        }
        check(replay_repeat_ok, "graph replay repeat bitwise identical");
    } else {
        check(false, "replay skipped (capture/instantiate/pointer guard failed)");
    }
    const double replay_s = now_s() - t_replay_start;
    const int64_t replay_dequant_calls = dctx.dequant_calls - capture_dequant_calls;
    const int64_t replay_gemm_calls = gr.calls - capture_gemm_calls;
    check(replay_dequant_calls == 0 && replay_gemm_calls == 0,
          "graph replay launches zero host hooks (dequant/gemm counters unchanged)");

    const bool parity_ok = bool(eager_repeat_bitwise && graph_parity_ok && replay_repeat_ok && replay_finite &&
                                std::isfinite(replay_max_rel) && replay_max_rel <= 2e-2);
    check(parity_ok, "graph capture/replay parity block ok");

    // ---- MEASURE: eager vs graph-replay prefill throughput (load/setup separated) ----------------------------
    double eager_s = 0.0, graph_replay_s = 0.0, eager_tok_s = 0.0, graph_replay_tok_s = 0.0, speedup = 0.0;
    int64_t measure_eager_dequant_calls = 0, measure_eager_gemm_calls = 0;
    int64_t measure_graph_dequant_calls = 0, measure_graph_gemm_calls = 0;
    bool throughput_ok = false, speedup_ok = false;
    auto enqueue_eager_forward = [&]() -> bool {
        for (size_t mi = 0; mi < M; ++mi) {
            const ProbeMat& m = mats[mi];
            if (!scheduled_blob_valid(m.d_blob, m.scheduled_bytes, m.lay)) return false;
            if (!device_dequant_hook(&dctx, m.d_blob, m.lay, d_w16, stream)) return false;
            if (!gemm_run(gr, d_x + m.x_off, d_w16, d_y + m.y_off, T, m.n, m.k)) return false;
        }
        return true;
    };
    if (ptr_ok && instantiate_ok && exec != nullptr) {
        // warm-up (untimed) for both arms
        bool warm_eager = enqueue_eager_forward() &&
                          hip_ok(hipStreamSynchronize(stream), "measure eager warmup sync");
        bool warm_graph = hip_ok(hipGraphLaunch(exec, stream), "measure graph warmup launch") &&
                          hip_ok(hipStreamSynchronize(stream), "measure graph warmup sync");
        check(warm_eager, "measure eager warmup");
        check(warm_graph, "measure graph replay warmup");
        // timed eager prefill (prefill_repeats full forwards over all selected matrices)
        dctx.dequant_calls = 0;
        gr.calls = 0;
        const double t_eager0 = now_s();
        bool eager_ok = true;
        for (int64_t r = 0; r < sel.prefill_repeats; ++r) eager_ok = eager_ok && enqueue_eager_forward();
        eager_ok = eager_ok && hip_ok(hipStreamSynchronize(stream), "measure eager sync");
        eager_s = now_s() - t_eager0;
        measure_eager_dequant_calls = dctx.dequant_calls;
        measure_eager_gemm_calls = gr.calls;
        check(eager_ok, "measure eager launches complete");
        // timed graph replay prefill (prefill_repeats hipGraphLaunch replays, 0 host hooks)
        dctx.dequant_calls = 0;
        gr.calls = 0;
        const double t_graph0 = now_s();
        bool graph_ok = true;
        for (int64_t r = 0; r < sel.prefill_repeats; ++r)
            graph_ok = graph_ok && hip_ok(hipGraphLaunch(exec, stream), "measure graph launch");
        graph_ok = graph_ok && hip_ok(hipStreamSynchronize(stream), "measure graph sync");
        graph_replay_s = now_s() - t_graph0;
        measure_graph_dequant_calls = dctx.dequant_calls;
        measure_graph_gemm_calls = gr.calls;
        check(graph_ok, "measure graph replay launches complete");
        const int64_t expect_hooks = (int64_t) M * sel.prefill_repeats;
        check(measure_eager_dequant_calls == expect_hooks && measure_eager_gemm_calls == expect_hooks,
              "measure eager dequant-once + one GEMM per matrix per forward");
        check(measure_graph_dequant_calls == 0 && measure_graph_gemm_calls == 0,
              "measure graph replay launches zero host hooks");
        const double tokens = (double) (T * sel.prefill_repeats);
        eager_tok_s = tokens / std::max(eager_s, 1e-9);
        graph_replay_tok_s = tokens / std::max(graph_replay_s, 1e-9);
        speedup = graph_replay_tok_s / std::max(eager_tok_s, 1e-9);
        throughput_ok = throughput_positive_ok(eager_tok_s) && throughput_positive_ok(graph_replay_tok_s) &&
                        std::isfinite(eager_s) && eager_s > 0.0 &&
                        std::isfinite(graph_replay_s) && graph_replay_s > 0.0;
        speedup_ok = speedup_gate_ok(eager_tok_s, graph_replay_tok_s);
    }
    check(throughput_ok, "measure eager/graph-replay throughput finite positive");
    check(speedup_ok, "measure graph-replay throughput >= 0.95 * eager (no material regression)");

    const double setup_s = now_s() - t_setup_start;
    check(std::isfinite(setup_s) && setup_s > 0.0, "setup_s finite positive");
    check(pth >= 1, "parallel setup threads >= 1");
    (void) t_host_start;

    const bool ok = g_fails == 0 && neg_ok && parity_ok && scheduled_ok && nodes_within_cap && instantiate_ok &&
                    ptr_ok && capture_ops_refused_all && zone_plan.ok && throughput_ok && speedup_ok;
    if (!receipt_path.empty()) {
        std::ofstream r(receipt_path);
        if (r) {
            r << std::setprecision(10);
            r << "{\n"
              << " \"kind\": \"exl3_lfm3_graph_replay_perf_r1_probe\",\n"
              << " \"ok\": " << (ok ? "true" : "false") << ",\n"
              << " \"checks\": " << g_checks << ",\n"
              << " \"failed\": " << g_fails << ",\n"
              << " \"error\": \"" << json_escape(g_first_fail) << "\",\n"
              << " \"selection\": {\"pp_tokens\": " << T << ", \"prefill_repeats\": " << sel.prefill_repeats
              << ", \"replay_repeats\": " << sel.replay_repeats << ", \"matrices\": " << M << "},\n"
              << " \"prompt\": {\"ids\": [";
            for (size_t i = 0; i < sel.prompt.size(); ++i)
                r << (i ? ", " : "") << sel.prompt[i];
            r << "]},\n"
              << " \"setup_s\": " << setup_s << ",\n"
              << " \"threads\": " << pth << ",\n"
              << " \"setup\": {\"threads\": " << pth << ", \"setup_s\": " << setup_s
              << ", \"host_pack_load_s\": " << host_pack_load_s
              << ", \"device_load_s\": " << device_load_s
              << ", \"scheduled_blobs_resolved\": " << M
              << ", \"scheduled_blob_bytes\": " << scheduled_blob_bytes_total
              << ", \"scheduled_blob_max_bytes\": " << scheduled_blob_max
              << ", \"prepare_zone_ok\": " << (scheduled_ok ? "true" : "false") << "},\n"
              << " \"graph\": {\"ok\": " << (parity_ok && nodes_within_cap && instantiate_ok && ptr_ok ? "true" : "false")
              << ", \"capture_safe\": " << (zone_plan.capture_safe ? "true" : "false")
              << ", \"node_cap\": " << kSafeNodeCap
              << ", \"hang_guard_nodes\": " << kHangGuardNodes
              << ", \"chunk_target\": " << zone_plan.chunk_target
              << ", \"planned_nodes\": " << zone_plan.est_nodes
              << ", \"planned_chunks\": " << zone_plan.chunks.n_chunks
              << ", \"captured_nodes\": " << captured_nodes
              << ", \"nodes_within_cap\": " << (nodes_within_cap ? "true" : "false")
              << ", \"node_guard_ok\": " << (nodes_within_cap ? "true" : "false")
              << ", \"graph_nodes_query_ok\": " << (nodes_query_ok ? "true" : "false")
              << ", \"graph_instantiate_ok\": " << (instantiate_ok ? "true" : "false")
              << ", \"pointer_stability_verified\": " << (ptr_ok ? "true" : "false")
              << ", \"scheduled_blobs_ok\": " << (scheduled_ok ? "true" : "false")
              << ", \"eager_vs_replay_bitwise\": " << (graph_parity_ok ? "true" : "false")
              << ", \"replay_repeat_bitwise\": " << (replay_repeat_ok ? "true" : "false")
              << ", \"eager_repeat_bitwise\": " << (eager_repeat_bitwise ? "true" : "false")
              << ", \"replay_repeats\": " << sel.replay_repeats
              << ", \"elapsed_s\": " << (capture_s + replay_s)
              << ", \"capture_zone\": {\"host_ops_inside_capture\": " << base_req.host_ops_inside_capture
              << ", \"capture_ops_refused_all\": " << (capture_ops_refused_all ? "true" : "false")
              << ", \"capture_safe\": " << (zone_plan.capture_safe ? "true" : "false") << "}"
              << ", \"hooks\": {\"eager_dequant_calls\": " << eager_dequant_calls
              << ", \"eager_gemm_calls\": " << eager_gemm_calls
              << ", \"capture_dequant_calls\": " << capture_dequant_calls
              << ", \"capture_gemm_calls\": " << capture_gemm_calls
              << ", \"replay_dequant_calls\": " << replay_dequant_calls
              << ", \"replay_gemm_calls\": " << replay_gemm_calls << "}},\n"
              << " \"parity\": {\"matrices\": " << M << ", \"tokens\": " << T
              << ", \"max_rel\": " << replay_max_rel << ", \"tolerance\": 0.02"
              << ", \"finite\": " << (replay_finite ? "true" : "false")
              << ", \"repeat_bitwise\": " << (parity_ok ? "true" : "false")
              << ", \"eager_vs_replay_bitwise\": " << (graph_parity_ok ? "true" : "false")
              << ", \"replay_repeat_bitwise\": " << (replay_repeat_ok ? "true" : "false")
              << ", \"eager_repeat_bitwise\": " << (eager_repeat_bitwise ? "true" : "false")
              << ", \"dequant_once\": " << (capture_dequant_calls == (int64_t) M &&
                                            capture_gemm_calls == (int64_t) M ? "true" : "false")
              << ", \"dequant_calls_per_matrix_per_pass\": 1, \"gemm_calls_per_matrix_per_pass\": 1},\n"
              << " \"measure\": {\"pp_tokens\": " << T << ", \"prefill_repeats\": " << sel.prefill_repeats
              << ", \"tokens\": " << (T * sel.prefill_repeats)
              << ", \"eager_s\": " << eager_s << ", \"graph_replay_s\": " << graph_replay_s
              << ", \"eager_tok_s\": " << eager_tok_s << ", \"graph_replay_tok_s\": " << graph_replay_tok_s
              << ", \"speedup\": " << speedup << ", \"min_speedup\": " << kMinSpeedup
              << ", \"speedup_ok\": " << (speedup_ok ? "true" : "false")
              << ", \"throughput_ok\": " << (throughput_ok ? "true" : "false")
              << ", \"eager_dequant_calls\": " << measure_eager_dequant_calls
              << ", \"eager_gemm_calls\": " << measure_eager_gemm_calls
              << ", \"graph_replay_dequant_calls\": " << measure_graph_dequant_calls
              << ", \"graph_replay_gemm_calls\": " << measure_graph_gemm_calls << "},\n"
              << " \"negctls\": {\"ok\": " << (neg_ok ? "true" : "false") << ", \"cases\": [";
            for (size_t i = 0; i < negs.size(); ++i)
                r << (i ? ", " : "") << "{\"name\": \"" << json_escape(negs[i].first) << "\", \"ok\": "
                  << (negs[i].second ? "true" : "false") << "}";
            r << "]}\n}\n";
        }
    }
    std::printf("exl3_lfm3_graph_replay_perf_r1_probe: ok=%d checks=%d failed=%d matrices=%zu threads=%u "
                "setup_s=%.4f captured_nodes=%zu eager_replay_bitwise=%d replay_repeat_bitwise=%d par_rel=%.3g "
                "eager_tok_s=%.3f graph_replay_tok_s=%.3f speedup=%.3f\n",
                ok ? 1 : 0, g_checks, g_fails, M, pth, setup_s, captured_nodes,
                graph_parity_ok ? 1 : 0, replay_repeat_ok ? 1 : 0, replay_max_rel,
                eager_tok_s, graph_replay_tok_s, speedup);

    if (exec) (void) hipGraphExecDestroy(exec);
    if (graph) (void) hipGraphDestroy(graph);
    for (auto& m : mats)
        if (m.d_blob) (void) hipFree(m.d_blob);
    if (d_y) (void) hipFree(d_y);
    if (d_x) (void) hipFree(d_x);
    if (d_f32) (void) hipFree(d_f32);
    if (d_inner) (void) hipFree(d_inner);
    if (d_w16) (void) hipFree(d_w16);
    if (handle) (void) hipblasDestroy(handle);
    if (stream) (void) hipStreamDestroy(stream);
    return ok ? 0 : 1;
}
