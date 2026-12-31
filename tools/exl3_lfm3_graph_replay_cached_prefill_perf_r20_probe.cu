// tools/exl3_lfm3_graph_replay_cached_prefill_perf_r20_probe.cu - LFM3 dense-EXL3 prefill combined
// eager/graph-replay + cached dense FP16 prefill graph-replay throughput + bitwise parity probe
// (card d74789, exl3-lfm3-graph-replay-cached-prefill-perf-r20).  GPU-only
// (gfx1151/hipBLAS); NEVER run outside a node2 approved MEASURE isolation window.  Uses the existing canonical
// W1 lfm3_q4.exl3pack READ-ONLY (NO downloads, NO quant/quality change; deterministic synthetic fixture for
// host-only smoke).
//
// Harness (quality-neutral, clean/exclusive MEASURE pass):
//   * Host prepare zone (outside capture): load canonical pack + frozen selection manifest (LONG-CONTEXT
//     BATCH-PROMPT MULTI-REPEAT FAMILY: 4 distinct frozen 5-token base families A/B/C/D each modulo-cycled to
//     its own shape length 256/384/512/768 cycled alternating 4 shapes per repeat, prefill_repeats=16, dynamic shape graph cache + rehash parity),
//     resolve every selected dense-EXL3 matrix, parallel host blob read (std::thread,
//     hardware_concurrency() capped 32), device allocation + H2D copy of every matrix blob into a scheduled
//     device blob, stable input/output/scratch buffers (d_x/d_y/d_w16/d_inner/d_f32) and scheduled-blob table
//     validation (non-null, exact blob bytes).
//   * Capture-safe hooks: dequant-once Wave32 device hook (device_dequant_hook) + FP16 hipblasGemmEx hook only
//     enqueue device work on the captured stream over pre-resolved pointers (no host alloc/sync/loader/copy).
//     Capture-zone rules come from include/strata/prefill/exl3_prompt_graph.hpp (default allowed_inside_capture=0).
//   * Eager path: 4-shape alternating cycle prefill projection sequence runs twice into the eager output buffer (repeat
//     bitwise); timed eager prefill runs prefill_repeats full forwards over all selected matrices.
//   * Cached dense EXL3 prefill path (f2aff8 cheap-first cache): every selected dense matrix is materialized
//     ONCE into its own dense FP16 device weight buffer (device dequant-once, materialize_dequant_calls == M)
//     in the host prepare zone; per cached forward runs ONLY hipblasGemmEx over the cached FP16 weights
//     (per-forward dequant calls == 0). Cached outputs must be BITWISE equal to eager outputs (memcmp, same
//     FP16 weight bits + same GEMM), repeat bitwise. A second HIP graph captures the cached GEMM-only hook
//     sequence (1 node per matrix per prompt, planned_nodes == M*P), checked against the 4096/8192 node guard, and its
//     replays must be BITWISE equal to cached eager + repeat bitwise, launching 0 host hooks.
//   * Cross-prompt distinctness parity: distinct prompt families must produce distinct output rows (no
//     conflation); enforced for eager, graph replay, cached and cached graph replay via batch_prompt_distinct_equal.
//   * Graph path: per-shape hipGraph captures cached in a dynamic shape graph cache keyed by shape length (4 shapes), actual captured node count queried
//     via hipGraphGetNodes, checked against the 4096-node safe cap / 8192-node hang guard, instantiated,
//     pointer stability verified against the captured pointer snapshot, replayed for eager->replay BITWISE
//     equality (memcmp) + replay repeat bitwise + finite/max_rel<=2e-2, then timed graph replay throughput runs
//     prefill_repeats hipGraphLaunch replays.  Graph replay launches 0 host hooks.
//   * Throughput gates (MEASURE): tokens = total_prompt_tokens * prefill_repeats = 1920*16 = 30720 (64 shape forwards); eager_tok_s, graph_replay_tok_s,
//     cached_tok_s and cached_graph_replay_tok_s finite positive; speedup = graph_replay_tok_s / eager_tok_s >=
//     0.95, cached_speedup = cached_graph_replay_tok_s / cached_tok_s >= 0.95, and cache_vs_eager =
//     cached_tok_s / eager_tok_s >= 0.95 (no material regression vs eager/cache; recorded for ROI).  load/setup
//     separated from measured throughput.
//   * Numeric token/logit parity is owned unchanged by the 30685a tool in the same pass (embedded numeric_parity).
//
// Upstream / forged-path design reference (no source copied, no external fetch/clone):
//   vcruz305/exllamav3-amd README.strix-halo.md @e00ee9e2a (MIT, gfx1151 EXL3 port);
//   turboderp-org/exllamav3 master @4a6d9e225 (MIT, EXL3 codec anchor);
//   CarouselAether/rocm_exl3 (commit unresolved locally, pending PA GO; no source copied).
// Attribution/license header carried here; no vendor code copied.
//
// Planted negative controls (compile with -D... -> binary MUST exit rc=1):
//   STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_ALLOW_CAPTURE_ZONE_HOST_OP
//   STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_POINTER_STABILITY
//   STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_ALLOW_SHORT_SCHEDULED_BLOB
//   STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_NODE_GUARD
//   STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_REPLAY_BITWISE
//   STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_GRAPH_PARITY
//   STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_SPEEDUP_GATE
//   STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_THROUGHPUT_POSITIVE
//   STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_CACHED_PARITY
//   STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_CACHE_MATERIALIZE_COUNTERS
//   STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_CACHED_SPEEDUP_GATE
//   STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_MIXED_PROMPT_PARITY
//   STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_MIXED_LENGTH_GUARD
//   STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_BATCH_PROMPT_GUARD
//   STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_BATCH_PROMPT_PARITY
//   STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_MULTI_REPEAT_PARITY
//   STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_SHAPE_CYCLE_GUARD
//   STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_STALE_SHAPE_CACHE_GUARD
//   STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_SHAPE_CACHE_REHASH_PARITY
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
#include <unordered_map>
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
constexpr int64_t kPromptCount = 4;           // frozen BATCH-PROMPT FAMILY (4 distinct base families)
// Frozen batch-prompt family: four distinct 5-token base families, each modulo-cycled to its own prompt length.
constexpr int64_t kCrossBaseIds[kPromptCount][5] = {
    {597, 5205, 302, 3980, 355},   // family A: canonical LFM3 prompt ids
    {355, 3980, 302, 5205, 597},   // family B: reversed ids
    {5205, 302, 355, 597, 3980},   // family C: distinct rotation/permutation
    {3980, 597, 355, 302, 5205},   // family D: distinct rotation/permutation
};
constexpr const char* kCrossBaseSha256[kPromptCount] = {
    "7e0951f683c19a0c7c48ad17b6263833b2081a4be1e61e53086ccbb1878ab3e5",
    "3014af099a1521ff1b5e763800a0c8cbf82f50e2dca98f1fdcd6a551739d7ccc",
    "d1957a7362b135fb2d3c8c6aab3c42ad1b819b8decf1b996f32d9569e745e332",
    "9c42d6ba6d6f2d9a10156142d5f1370413322e199a5dc441e46fd7c059eea078",
};
constexpr int64_t kPromptLengths[kPromptCount] = {256, 384, 512, 768};  // frozen per-shape token lengths
constexpr int64_t kTotalPromptTokens = 1920;  // 256 + 384 + 512 + 768 (one 4-shape cycle)
constexpr int64_t kShapeCycle = 4;             // frozen multi-shape alternating cycle length
constexpr int64_t kPrefillRepeats = 16;        // frozen timed multi-repeat 4-shape cycles
constexpr int64_t kReplayRepeats = 16;         // frozen parity replay cycles
constexpr int64_t kTotalForwards = kShapeCycle * kPrefillRepeats;  // 64 timed shape forwards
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
// Written by tools/exl3_lfm3_graph_replay_cached_prefill_perf_r20.py; frozen batch-prompt family prompts + replay counts + ordered matrix names.
struct Selection {
    int64_t prefill_repeats = 0, replay_repeats = 0, prompt_count = 0;
    int64_t multi_shape = 0, shape_cycle = 0, shape_cache = 0, shape_cache_rehash_parity = 0;
    int64_t batch_prompt_family = 0;
    int64_t batch_prompt_layout = 0;
    std::vector<int64_t> prompt_lengths;
    std::vector<int64_t> batch_prompt_offsets;
    std::vector<std::string> batch_prompt_base_shas;
    std::vector<std::vector<int64_t>> prompts;
    std::vector<std::string> matrices;
};

int64_t total_prompt_tokens(const Selection& s) {
    int64_t o = 0;
    for (const auto& p : s.prompts) o += (int64_t) p.size();
    return o;
}

bool prompt_ids_valid(const std::vector<int64_t>& ids) {
    if (ids.empty() || ids.size() > 2048) return false;
    for (int64_t id : ids)
        if (id < 0 || id > 1000000) return false;
    return true;
}

bool prompt_table_guard_ok(bool raw) {
#ifdef STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_MIXED_LENGTH_GUARD
    (void) raw;
    return true;   // planted negctl skips mixed prompt length/count/distinct guard
#else
    return raw;
#endif
}

bool batch_prompt_family_guard_ok(bool raw) {
#ifdef STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_BATCH_PROMPT_GUARD
    (void) raw;
    return true;   // planted negctl skips batch-prompt family guard
#else
    return raw;
#endif
}

bool shape_cycle_guard_ok(bool raw) {
#ifdef STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_SHAPE_CYCLE_GUARD
    (void) raw;
    return true;   // planted negctl skips multi-shape cycle manifest guard
#else
    return raw;
#endif
}

bool shape_cycle_index_ok(int64_t step, int64_t shape_idx) {
#ifdef STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_SHAPE_CYCLE_GUARD
    (void) step; (void) shape_idx;
    return true;   // planted negctl skips alternating shape-cycle order guard
#else
    return step >= 0 && shape_idx >= 0 && shape_idx < kPromptCount &&
           (step % kShapeCycle) == shape_idx;
#endif
}

bool shape_cache_key_ok(int64_t requested_len, int64_t entry_len) {
#ifdef STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_STALE_SHAPE_CACHE_GUARD
    (void) requested_len; (void) entry_len;
    return true;   // planted negctl accepts stale/wrong-key shape graph cache entry
#else
    return requested_len > 0 && entry_len > 0 && requested_len == entry_len;
#endif
}

bool shape_cache_rehash_parity_ok(const float* gen1, const float* gen2, const float* eager, size_t n) {
#ifdef STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_SHAPE_CACHE_REHASH_PARITY
    (void) gen1; (void) gen2; (void) eager; (void) n;
    return true;   // planted negctl skips gen1-vs-gen2 shape graph cache rehash parity
#else
    return n > 0 && gen1 != nullptr && gen2 != nullptr && eager != nullptr &&
           std::memcmp(gen1, gen2, n * sizeof(float)) == 0 &&
           std::memcmp(gen2, eager, n * sizeof(float)) == 0;
#endif
}

bool batch_prompt_family_valid(const Selection& s) {
    if (s.batch_prompt_family != 1) return false;
    if (s.batch_prompt_layout != 1) return false;
    if (!shape_cycle_guard_ok(s.multi_shape == 1 && s.shape_cycle == kShapeCycle &&
                              s.shape_cache == 1 && s.shape_cache_rehash_parity == 1)) return false;
    if ((int64_t) s.batch_prompt_offsets.size() != kPromptCount + 1) return false;
    if (s.batch_prompt_offsets[0] != 0) return false;
    if ((int64_t) s.prompts.size() != kPromptCount) return false;
    for (size_t i = 0; i < (size_t) kPromptCount; ++i) {
        if ((int64_t) s.prompts[i].size() != s.prompt_lengths[i]) return false;
        if (s.batch_prompt_offsets[i + 1] != s.batch_prompt_offsets[i] + (int64_t) s.prompts[i].size())
            return false;
    }
    if (s.batch_prompt_offsets[kPromptCount] != kTotalPromptTokens) return false;
    if ((int64_t) s.batch_prompt_base_shas.size() != kPromptCount) return false;
    for (size_t i = 0; i < (size_t) kPromptCount; ++i)
        if (s.batch_prompt_base_shas[i] != kCrossBaseSha256[i]) return false;
    if ((int64_t) s.prompts.size() != kPromptCount) return false;
    for (size_t i = 0; i < (size_t) kPromptCount; ++i) {
        if ((int64_t) s.prompts[i].size() != kPromptLengths[i]) return false;
        for (size_t j = 0; j < s.prompts[i].size(); ++j)
            if (s.prompts[i][j] != kCrossBaseIds[i][j % 5]) return false;
    }
    // batch-prompt invariant: distinct prompts must share NO prefix (no nesting / no prefix relation).
    for (size_t i = 0; i < (size_t) kPromptCount; ++i) {
        for (size_t j = i + 1; j < (size_t) kPromptCount; ++j) {
            const size_t minlen = std::min(s.prompts[i].size(), s.prompts[j].size());
            if (minlen > 0 &&
                std::equal(s.prompts[i].begin(), s.prompts[i].begin() + (std::ptrdiff_t) minlen,
                           s.prompts[j].begin()))
                return false;
        }
    }
    return true;
}

bool prompt_table_valid(const Selection& s) {
    if (s.prompt_count != kPromptCount || (int64_t) s.prompts.size() != kPromptCount) return false;
    if ((int64_t) s.prompt_lengths.size() != kPromptCount) return false;
    for (size_t i = 0; i < s.prompts.size(); ++i) {
        if (s.prompt_lengths[i] != kPromptLengths[i]) return false;
        if ((int64_t) s.prompts[i].size() != s.prompt_lengths[i] || !prompt_ids_valid(s.prompts[i])) return false;
        for (size_t j = 0; j < i; ++j)
            if (s.prompts[i] == s.prompts[j]) return false;
    }
    if (!batch_prompt_family_guard_ok(batch_prompt_family_valid(s))) return false;
    return true;
}

bool selection_valid(const Selection& s, std::string& err) {
    err.clear();
    if (s.prefill_repeats != kPrefillRepeats || s.replay_repeats != kReplayRepeats) {
        err = "selection prefill_repeats/replay_repeats out of frozen range";
        return false;
    }
    if (!prompt_table_guard_ok(prompt_table_valid(s))) {
        err = "selection prompt_count/batch-prompt family table invalid";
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
        } else if (key == "prompt_lengths") {
            int64_t len = 0;
            std::vector<int64_t> lens;
            while (ss >> len) lens.push_back(len);
            s.prompt_lengths = std::move(lens);
        } else if (key == "multi_shape") {
            ss >> s.multi_shape;
        } else if (key == "shape_cycle") {
            ss >> s.shape_cycle;
        } else if (key == "shape_cache") {
            ss >> s.shape_cache;
        } else if (key == "shape_cache_rehash_parity") {
            ss >> s.shape_cache_rehash_parity;
        } else if (key == "batch_prompt_family") {
            ss >> s.batch_prompt_family;
        } else if (key == "batch_prompt_layout") {
            ss >> s.batch_prompt_layout;
        } else if (key == "batch_prompt_offsets") {
            int64_t off = 0;
            std::vector<int64_t> offs;
            while (ss >> off) offs.push_back(off);
            s.batch_prompt_offsets = std::move(offs);
        } else if (key == "batch_prompt_base_shas") {
            std::string h;
            std::vector<std::string> hs;
            while (ss >> h) hs.push_back(h);
            s.batch_prompt_base_shas = std::move(hs);
        } else if (key == "prefill_repeats") {
            ss >> s.prefill_repeats;
        } else if (key == "replay_repeats") {
            ss >> s.replay_repeats;
        } else if (key == "prompt_count") {
            ss >> s.prompt_count;
        } else if (key == "prompt") {
            int64_t id = 0;
            std::vector<int64_t> ids;
            while (ss >> id) ids.push_back(id);
            s.prompts.push_back(std::move(ids));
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
#ifdef STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_ALLOW_CAPTURE_ZONE_HOST_OP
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
#ifdef STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_NODE_GUARD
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
#ifdef STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_ALLOW_SHORT_SCHEDULED_BLOB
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
#ifdef STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_POINTER_STABILITY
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
#ifdef STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_GRAPH_PARITY
    (void) a; (void) b; (void) n;
    return true;   // planted negctl skips eager-vs-replay bitwise equality
#else
    return n > 0 && std::memcmp(a, b, n * sizeof(float)) == 0;
#endif
}

bool replay_outputs_equal(const float* a, const float* b, size_t n) {
#ifdef STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_REPLAY_BITWISE
    (void) a; (void) b; (void) n;
    return true;   // planted negctl skips replay repeat bitwise equality
#else
    return n > 0 && std::memcmp(a, b, n * sizeof(float)) == 0;
#endif
}

bool throughput_positive_ok(double tok_s) {
#ifdef STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_THROUGHPUT_POSITIVE
    (void) tok_s;
    return true;   // planted negctl skips throughput positivity check
#else
    return std::isfinite(tok_s) && tok_s > 0.0;
#endif
}

bool speedup_gate_ok(double eager_tok_s, double graph_tok_s) {
#ifdef STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_SPEEDUP_GATE
    (void) eager_tok_s; (void) graph_tok_s;
    return true;   // planted negctl skips speedup no-regression gate
#else
    if (!throughput_positive_ok(eager_tok_s) || !throughput_positive_ok(graph_tok_s)) return false;
    return graph_tok_s >= eager_tok_s * kMinSpeedup;
#endif
}

bool cached_parity_ok(const float* a, const float* b, size_t n) {
#ifdef STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_CACHED_PARITY
    (void) a; (void) b; (void) n;
    return true;   // planted negctl skips cached/eager + cached-graph bitwise parity
#else
    return n > 0 && std::memcmp(a, b, n * sizeof(float)) == 0;
#endif
}

bool multi_prompt_parity_ok(const float* a, const float* b, size_t n) {
#ifdef STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_MIXED_PROMPT_PARITY
    (void) a; (void) b; (void) n;
    return true;   // planted negctl skips per-prompt batched-prompt bitwise parity
#else
    return n > 0 && a != nullptr && b != nullptr && std::memcmp(a, b, n * sizeof(float)) == 0;
#endif
}

// Incremental per-round predicate: accepts any completed round 1..expected_rounds (bitwise equal).
bool multi_repeat_round_parity_ok(const float* a, const float* b, size_t n, int64_t rounds,
                                  int64_t expected_rounds) {
#ifdef STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_MULTI_REPEAT_PARITY
    (void) a; (void) b; (void) n; (void) rounds; (void) expected_rounds;
    return true;   // planted negctl skips multi-repeat incremental round parity
#else
    return expected_rounds == kPrefillRepeats && rounds >= 1 && rounds <= expected_rounds && n > 0 &&
           a != nullptr && b != nullptr && std::memcmp(a, b, n * sizeof(float)) == 0;
#endif
}

// Final all-rounds predicate: requires all kPrefillRepeats rounds complete (rounds == expected == 32).
bool multi_repeat_parity_ok(const float* a, const float* b, size_t n, int64_t rounds, int64_t expected_rounds) {
#ifdef STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_MULTI_REPEAT_PARITY
    (void) a; (void) b; (void) n; (void) rounds; (void) expected_rounds;
    return true;   // planted negctl skips multi-repeat final round-count + bitwise parity
#else
    return expected_rounds == kPrefillRepeats && rounds == expected_rounds && n > 0 &&
           a != nullptr && b != nullptr && std::memcmp(a, b, n * sizeof(float)) == 0;
#endif
}

// Cross-prompt distinctness: distinct prompt families must NOT produce identical overlapping output rows.
// Returns true iff the two slices differ (a conflation/equality is refused fail-closed).
bool batch_prompt_distinct_equal(const float* y, size_t off_a, size_t off_b, int64_t n, int64_t tokens) {
#ifdef STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_BATCH_PROMPT_PARITY
    (void) y; (void) off_a; (void) off_b; (void) n; (void) tokens;
    return true;   // planted negctl wrongly accepts identical batch-prompt output rows
#else
    if (!y || n <= 0 || tokens <= 0) return false;
    return std::memcmp(y + off_a, y + off_b, (size_t) tokens * (size_t) n * sizeof(float)) != 0;
#endif
}

bool cache_materialize_counters_ok(int64_t materialize_calls, int64_t per_forward_deq, int64_t M) {
#ifdef STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_CACHE_MATERIALIZE_COUNTERS
    (void) materialize_calls; (void) per_forward_deq; (void) M;
    return true;   // planted negctl skips cache materialize-once + zero per-forward dequant counters
#else
    return M > 0 && materialize_calls == M && per_forward_deq == 0;
#endif
}

bool cached_speedup_gate_ok(double cached_tok_s, double cached_graph_tok_s) {
#ifdef STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_CACHED_SPEEDUP_GATE
    (void) cached_tok_s; (void) cached_graph_tok_s;
    return true;   // planted negctl skips cached-graph no-regression speedup gate
#else
    if (!throughput_positive_ok(cached_tok_s) || !throughput_positive_ok(cached_graph_tok_s)) return false;
    return cached_graph_tok_s >= cached_tok_s * kMinSpeedup;
#endif
}

struct CapturedCachePointers {
    std::vector<const uint16_t*> cache16;
    const uint16_t* x = nullptr;
    float* y = nullptr;
};

bool cache_pointer_stability_ok(const CapturedCachePointers& snap,
                                const std::vector<const uint16_t*>& cur_cache16,
                                const uint16_t* cur_x, float* cur_y, std::string* why) {
#ifdef STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_POINTER_STABILITY
    (void) snap; (void) cur_cache16; (void) cur_x; (void) cur_y;
    if (why) *why = "skipped (planted negctl)";
    return true;
#else
    if (cur_cache16.size() != snap.cache16.size()) {
        if (why) *why = "cached FP16 weight table size changed after capture";
        return false;
    }
    for (size_t i = 0; i < cur_cache16.size(); ++i) {
        if (cur_cache16[i] != snap.cache16[i]) {
            if (why) *why = "cached FP16 weight pointer invalidated/reallocated after capture (matrix " +
                            std::to_string(i) + ")";
            return false;
        }
    }
    if (cur_x != snap.x || cur_y != snap.y) {
        if (why) *why = "cached captured input/output pointer changed after capture";
        return false;
    }
    return true;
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
#if defined(STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_ALLOW_CAPTURE_ZONE_HOST_OP) || \
    defined(STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_POINTER_STABILITY) || \
    defined(STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_ALLOW_SHORT_SCHEDULED_BLOB) || \
    defined(STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_NODE_GUARD) || \
    defined(STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_REPLAY_BITWISE) || \
    defined(STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_GRAPH_PARITY) || \
    defined(STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_SPEEDUP_GATE) || \
    defined(STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_THROUGHPUT_POSITIVE) || \
    defined(STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_CACHED_PARITY) || \
    defined(STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_CACHE_MATERIALIZE_COUNTERS) || \
    defined(STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_CACHED_SPEEDUP_GATE) || \
    defined(STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_MIXED_PROMPT_PARITY) || \
    defined(STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_MIXED_LENGTH_GUARD) || \
    defined(STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_BATCH_PROMPT_GUARD) || \
    defined(STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_BATCH_PROMPT_PARITY) || \
    defined(STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_MULTI_REPEAT_PARITY) || \
    defined(STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_SHAPE_CYCLE_GUARD) || \
    defined(STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_STALE_SHAPE_CACHE_GUARD) || \
    defined(STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_SHAPE_CACHE_REHASH_PARITY)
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
    const int64_t P = sel.prompt_count;
    const int64_t T_total = total_prompt_tokens(sel);
    check(T_total == kTotalPromptTokens && P == kPromptCount &&
          prompt_table_valid(sel) && sel.prefill_repeats == kPrefillRepeats &&
          sel.replay_repeats == kReplayRepeats, "frozen batch-prompt family/repeats selection");
    std::vector<int64_t> p_len((size_t) P, 0);
    std::vector<size_t> p_off((size_t) P, 0);
    {
        size_t acc = 0;
        for (int64_t pi = 0; pi < P; ++pi) {
            p_len[(size_t) pi] = (int64_t) sel.prompts[(size_t) pi].size();
            p_off[(size_t) pi] = acc;
            acc += (size_t) p_len[(size_t) pi];
        }
    }

    size_t x_total = 0, y_total = 0;
    for (auto& m : mats) {
        m.x_off = x_total;
        m.y_off = y_total;
        x_total += (size_t) (T_total * m.k);
        y_total += (size_t) (T_total * m.n);
    }

    auto batch_prompt_distinct_ok = [&](const std::vector<float>& yv) -> bool {
        if (yv.size() != y_total) return false;
        for (size_t mi = 0; mi < M; ++mi) {
            const size_t n = (size_t) mats[mi].n;
            for (int64_t pi = 0; pi < P; ++pi) {
                for (int64_t pj = pi + 1; pj < P; ++pj) {
                    const int64_t tok = std::min(p_len[(size_t) pi], p_len[(size_t) pj]);
                    const size_t a = mats[mi].y_off + p_off[(size_t) pi] * n;
                    const size_t b = mats[mi].y_off + p_off[(size_t) pj] * n;
                    if (!batch_prompt_distinct_equal(yv.data(), a, b, (int64_t) n, tok)) return false;
                }
            }
        }
        return true;
    };
    const bool batch_prompt_family_ok = prompt_table_valid(sel);

    // ---- runtime fail-closed negctls ------------------------------------------------------------------------
    std::vector<std::pair<std::string, bool>> negs;
    auto neg = [&](const std::string& name, bool refused) {
        negs.emplace_back(name, refused);
        check(refused, "negctl " + name + " refused fail-closed");
    };

    Exl3GraphRequest base_req;
    base_req.n_steps = M;   // batch-prompt: one batched GEMM step per matrix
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
            auto write_prompts = [&](std::ofstream& o, const std::vector<std::vector<int64_t>>& prompts) {
                for (const auto& ids : prompts) write_prompt(o, ids);
            };
            auto write_header = [&](std::ofstream& o, int64_t count, const std::vector<int64_t>& lens,
                                    int64_t prefill_reps) {
                o << "version 1\nprompt_count " << count << "\nprompt_lengths";
                for (int64_t L : lens) o << " " << L;
                o << "\nmulti_shape 1\nshape_cycle 4\nshape_cache 1\nshape_cache_rehash_parity 1"
                     "\nbatch_prompt_family 1\nbatch_prompt_layout 1\nbatch_prompt_offsets 0";
                int64_t acc = 0;
                for (int64_t L : lens) { acc += L; o << " " << acc; }
                o << "\nbatch_prompt_base_shas";
                for (size_t i = 0; i < (size_t) kPromptCount; ++i) o << " " << kCrossBaseSha256[i];
                o << "\nprefill_repeats " << prefill_reps << "\nreplay_repeats 32\n";
            };
            const std::vector<int64_t> frozen_lens = {256, 384, 512, 768};
            const std::string ef = workdir + "/sel_empty.txt";
            {
                std::ofstream o(ef);
                write_header(o, 4, frozen_lens, 4);
                write_prompts(o, sel.prompts);
            }
            neg("empty_selection", !parse_selection(ef, s2, e));
            const std::string df = workdir + "/sel_dup.txt";
            {
                std::ofstream o(df);
                write_header(o, 4, frozen_lens, 4);
                write_prompts(o, sel.prompts);
                o << "matrix " << mats[0].name << "\nmatrix " << mats[0].name << "\n";
            }
            neg("duplicate_selection", !parse_selection(df, s2, e));
            const std::string bf = workdir + "/sel_bad_prompt.txt";
            {
                std::ofstream o(bf);
                write_header(o, 4, frozen_lens, 4);
                std::vector<std::vector<int64_t>> bad_prompts = sel.prompts;
                bad_prompts[0].back() = 99999999;
                write_prompts(o, bad_prompts);
                o << "matrix " << mats[0].name << "\n";
            }
            neg("bad_prompt_token", !parse_selection(bf, s2, e));
            const std::string rf = workdir + "/sel_bad_repeats.txt";
            {
                std::ofstream o(rf);
                write_header(o, 4, frozen_lens, 0);
                write_prompts(o, sel.prompts);
                o << "matrix " << mats[0].name << "\n";
            }
            neg("bad_prefill_repeats_refused", !parse_selection(rf, s2, e));
            const std::string pf = workdir + "/sel_bad_prompt_length.txt";
            {
                std::ofstream o(pf);
                write_header(o, 4, std::vector<int64_t>{255, 384, 512, 768}, 4);
                write_prompts(o, sel.prompts);
                o << "matrix " << mats[0].name << "\n";
            }
            neg("bad_prompt_length_refused", !parse_selection(pf, s2, e));
            const std::string dupf = workdir + "/sel_dup_prompt.txt";
            {
                std::ofstream o(dupf);
                write_header(o, 4, frozen_lens, 4);
                std::vector<std::vector<int64_t>> dup_prompts = sel.prompts;
                dup_prompts[3] = dup_prompts[0];
                write_prompts(o, dup_prompts);
                o << "matrix " << mats[0].name << "\n";
            }
            neg("duplicate_prompt_refused", !parse_selection(dupf, s2, e));
            const std::string wcpf = workdir + "/sel_wrong_prompt_count.txt";
            {
                std::ofstream o(wcpf);
                write_header(o, 3, std::vector<int64_t>{256, 384, 512}, 4);
                std::vector<std::vector<int64_t>> short_prompts = sel.prompts;
                short_prompts.pop_back();
                write_prompts(o, short_prompts);
                o << "matrix " << mats[0].name << "\n";
            }
            neg("wrong_prompt_count_refused", !parse_selection(wcpf, s2, e));
            const std::string cpf = workdir + "/sel_bad_batch_prompt_layout.txt";
            {
                std::ofstream o(cpf);
                write_header(o, 4, frozen_lens, 4);
                std::vector<std::vector<int64_t>> bad_cross = sel.prompts;
                // tamper prompt_1 to use family A at 512 tokens (prefix-sharing with prompt_0 + wrong family)
                for (size_t j = 0; j < bad_cross[1].size(); ++j)
                    bad_cross[1][j] = kCrossBaseIds[0][j % 5];
                write_prompts(o, bad_cross);
                o << "matrix " << mats[0].name << "\n";
            }
            const std::string opf = workdir + "/sel_bad_batch_prompt_offsets.txt";
            {
                std::ofstream o(opf);
                o << "version 1\nprompt_count 4\nprompt_lengths 256 384 512 768\n"
                  << "multi_shape 1\nshape_cycle 4\nshape_cache 1\nshape_cache_rehash_parity 1\n"
                  << "batch_prompt_family 1\nbatch_prompt_layout 1\n"
                  << "batch_prompt_offsets 0 256 640 1152 1919\n"
                  << "batch_prompt_base_shas";
                for (size_t i = 0; i < (size_t) kPromptCount; ++i) o << " " << kCrossBaseSha256[i];
                o << "\nprefill_repeats 32\nreplay_repeats 32\n";
                write_prompts(o, sel.prompts);
                o << "matrix " << mats[0].name << "\n";
            }
            neg("batch_prompt_layout_refused", !parse_selection(cpf, s2, e) &&
                !parse_selection(opf, s2, e));
            {
                std::vector<float> z(16, 1.0f);
                for (size_t i = 0; i < 8; ++i) z[8 + i] = z[i];
                const bool same_refused = !batch_prompt_distinct_equal(z.data(), 0, 8, 2, 4);
                z[11] = 2.0f;
                const bool diff_ok = batch_prompt_distinct_equal(z.data(), 0, 8, 2, 4);
                neg("batch_prompt_parity_mismatch_refused",
                    same_refused && diff_ok && !batch_prompt_distinct_equal(z.data(), 0, 8, 2, 0) &&
                    !batch_prompt_distinct_equal(nullptr, 0, 8, 2, 4));
            }
            {
                std::vector<float> a(16, 1.0f), c(16, 1.0f);
                c[3] = 2.0f;
                neg("multi_repeat_parity_mismatch_refused",
                    multi_repeat_round_parity_ok(a.data(), a.data(), a.size(), 1, kPrefillRepeats) &&
                    multi_repeat_round_parity_ok(a.data(), a.data(), a.size(), kPrefillRepeats - 1, kPrefillRepeats) &&
                    multi_repeat_round_parity_ok(a.data(), a.data(), a.size(), kPrefillRepeats, kPrefillRepeats) &&
                    !multi_repeat_round_parity_ok(a.data(), c.data(), a.size(), 1, kPrefillRepeats) &&
                    !multi_repeat_round_parity_ok(a.data(), a.data(), a.size(), 0, kPrefillRepeats) &&
                    !multi_repeat_round_parity_ok(a.data(), a.data(), a.size(), 1, kPrefillRepeats - 1) &&
                    multi_repeat_parity_ok(a.data(), a.data(), a.size(), kPrefillRepeats, kPrefillRepeats) &&
                    !multi_repeat_parity_ok(a.data(), c.data(), a.size(), kPrefillRepeats, kPrefillRepeats) &&
                    !multi_repeat_parity_ok(a.data(), a.data(), a.size(), kPrefillRepeats - 1, kPrefillRepeats) &&
                    !multi_repeat_parity_ok(a.data(), a.data(), a.size(), kPrefillRepeats, kPrefillRepeats - 1));
            }
            {
                Selection s3;
                const std::string scf = workdir + "/sel_bad_shape_cycle.txt";
                {
                    std::ofstream o(scf);
                    o << "version 1\nprompt_count 4\nprompt_lengths 256 384 512 768\n"
                      << "multi_shape 1\nshape_cycle 3\nshape_cache 1\nshape_cache_rehash_parity 1\n"
                      << "batch_prompt_family 1\nbatch_prompt_layout 1\n"
                      << "batch_prompt_offsets 0 256 640 1152 1920\n"
                      << "batch_prompt_base_shas";
                    for (size_t i = 0; i < (size_t) kPromptCount; ++i) o << " " << kCrossBaseSha256[i];
                    o << "\nprefill_repeats 16\nreplay_repeats 16\n";
                    write_prompts(o, sel.prompts);
                    o << "matrix " << mats[0].name << "\n";
                }
                neg("shape_cycle_guard_refused", !parse_selection(scf, s3, e));
                neg("shape_cycle_order_refused",
                    shape_cycle_index_ok(0, 0) && shape_cycle_index_ok(1, 1) &&
                    shape_cycle_index_ok(2, 2) && shape_cycle_index_ok(3, 3) &&
                    shape_cycle_index_ok(4, 0) && !shape_cycle_index_ok(1, 2) &&
                    !shape_cycle_index_ok(0, 1) && !shape_cycle_index_ok(-1, 0));
                neg("stale_shape_cache_refused",
                    shape_cache_key_ok(256, 256) && shape_cache_key_ok(768, 768) &&
                    !shape_cache_key_ok(256, 384) && !shape_cache_key_ok(384, 256) &&
                    !shape_cache_key_ok(0, 0) && !shape_cache_key_ok(512, 0));
                std::vector<float> g1(16, 1.0f), g2(16, 1.0f), eg(16, 1.0f), bad(16, 1.0f);
                bad[5] = 2.0f;
                neg("shape_cache_rehash_parity_refused",
                    shape_cache_rehash_parity_ok(g1.data(), g2.data(), eg.data(), g1.size()) &&
                    !shape_cache_rehash_parity_ok(g1.data(), bad.data(), eg.data(), g1.size()) &&
                    !shape_cache_rehash_parity_ok(bad.data(), g2.data(), eg.data(), g1.size()) &&
                    !shape_cache_rehash_parity_ok(g1.data(), g2.data(), eg.data(), 0));
            }
            neg("nonpositive_throughput_refused",
                throughput_positive_ok(1.0) && !throughput_positive_ok(0.0) &&
                !throughput_positive_ok(-1.0) &&
                !throughput_positive_ok(std::numeric_limits<double>::quiet_NaN()) &&
                !throughput_positive_ok(std::numeric_limits<double>::infinity()));
            neg("speedup_regression_refused",
                speedup_gate_ok(100.0, 100.0) && speedup_gate_ok(100.0, 95.0) &&
                !speedup_gate_ok(100.0, 94.9) && !speedup_gate_ok(100.0, 50.0));
            neg("cached_speedup_regression_refused",
                cached_speedup_gate_ok(100.0, 100.0) && cached_speedup_gate_ok(100.0, 95.0) &&
                !cached_speedup_gate_ok(100.0, 94.9) && !cached_speedup_gate_ok(100.0, 50.0));
            neg("cache_materialize_counter_refused",
                cache_materialize_counters_ok((int64_t) M, 0, (int64_t) M) &&
                !cache_materialize_counters_ok((int64_t) M - 1, 0, (int64_t) M) &&
                !cache_materialize_counters_ok((int64_t) M, 1, (int64_t) M) &&
                !cache_materialize_counters_ok(0, 0, 0));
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
            const bool cached_equal_same = cached_parity_ok(a.data(), b.data(), a.size());
            const bool catches_cached = !cached_parity_ok(a.data(), c.data(), a.size());
            neg("replay_parity_mismatch_refused", equal_same && catches_graph && catches_replay);
            neg("cached_parity_mismatch_refused", cached_equal_same && catches_cached);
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
#ifdef STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_REPLAY_BITWISE
    check(false, "replay bitwise required (planted negctl skips replay bitwise)");
#endif
#ifdef STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_GRAPH_PARITY
    check(false, "graph parity required (planted negctl skips graph parity)");
#endif
#ifdef STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_SPEEDUP_GATE
    check(false, "speedup gate required (planted negctl skips speedup gate)");
#endif
#ifdef STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_THROUGHPUT_POSITIVE
    check(false, "throughput positive required (planted negctl skips throughput positive)");
#endif
#ifdef STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_CACHED_PARITY
    check(false, "cached parity required (planted negctl skips cached parity)");
#endif
#ifdef STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_CACHE_MATERIALIZE_COUNTERS
    check(false, "cache materialize counters required (planted negctl skips cache counters)");
#endif
#ifdef STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_CACHED_SPEEDUP_GATE
    check(false, "cached speedup gate required (planted negctl skips cached speedup gate)");
#endif
#ifdef STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_MIXED_PROMPT_PARITY
    check(false, "batched-prompt parity required (planted negctl skips batched-prompt parity)");
#endif
#ifdef STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_MIXED_LENGTH_GUARD
    check(false, "prompt count guard required (planted negctl skips prompt count guard)");
#endif
#ifdef STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_BATCH_PROMPT_GUARD
    check(false, "batch-prompt family guard required (planted negctl skips batch-prompt family guard)");
#endif
#ifdef STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_BATCH_PROMPT_PARITY
    check(false, "batch-prompt distinctness parity required (planted negctl skips batch-prompt parity)");
#endif
#ifdef STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_MULTI_REPEAT_PARITY
    check(false, "multi-repeat parity required (planted negctl skips multi-repeat parity)");
#endif
#ifdef STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_SHAPE_CYCLE_GUARD
    check(false, "shape cycle guard required (planted negctl skips shape cycle guard)");
#endif
#ifdef STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_STALE_SHAPE_CACHE_GUARD
    check(false, "stale shape cache guard required (planted negctl skips stale shape cache guard)");
#endif
#ifdef STRATA_NEGCTL_EXL3_LFM3_GRAPH_REPLAY_CACHED_PREFILL_PERF_R20_SKIP_SHAPE_CACHE_REHASH_PARITY
    check(false, "shape cache rehash parity required (planted negctl skips shape cache rehash parity)");
#endif
    if (!g_fails && !neg_ok) g_fails = 1;
    if (g_fails > 0) {
        std::printf("exl3_lfm3_graph_replay_cached_prefill_perf_r20_probe: ok=0 checks=%d failed=%d error=%s\n", g_checks,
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
            for (int64_t pi = 0; pi < P; ++pi) {
                const int64_t L = p_len[(size_t) pi];
                const size_t po = p_off[(size_t) pi];
                for (int64_t t = 0; t < L; ++t) {
                    const float pid = (float) sel.prompts[(size_t) pi][(size_t) t];
                    for (int64_t j = 0; j < k; ++j) {
                        const float v = 0.17f * std::sin(0.001f * (float) (t * k + j) + 0.4f) +
                                        0.0001f * pid * (float) ((j % 17) - 8);
                        xh[mats[mi].x_off + (po + (size_t) t) * (size_t) k + (size_t) j] = f16_from_f32(v);
                    }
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

    // ---- cached dense EXL3 prefill: materialize each selected matrix ONCE into dense FP16 device weights ----
    std::vector<uint16_t*> cache16(M, nullptr);
    uint64_t cached_bytes_total = 0;
    bool cache_alloc_ok = true;
    for (size_t mi = 0; mi < M; ++mi) {
        const uint64_t bytes = (uint64_t) mats[mi].k * (uint64_t) mats[mi].n * 2u;
        check(hip_ok(hipMalloc(reinterpret_cast<void**>(&cache16[mi]), (size_t) bytes), "cached w16 alloc"),
              "cached w16 alloc " + mats[mi].name);
        if (!cache16[mi]) { cache_alloc_ok = false; break; }
        cached_bytes_total += bytes;
    }
    check(cache_alloc_ok, "cached dense FP16 weight buffers allocated");
    bool cache_materialize_ok = true;
    dctx.dequant_calls = 0;
    for (size_t mi = 0; mi < M && cache_alloc_ok; ++mi) {
        if (!device_dequant_hook(&dctx, mats[mi].d_blob, mats[mi].lay, cache16[mi], stream)) {
            check(false, "cache materialize dequant hook " + mats[mi].name);
            cache_materialize_ok = false;
            break;
        }
    }
    cache_materialize_ok = cache_materialize_ok && cache_alloc_ok &&
                           hip_ok(hipStreamSynchronize(stream), "cache materialize sync");
    const int64_t cache_materialize_dequant_calls = dctx.dequant_calls;
    check(cache_materialize_ok, "cached dense FP16 weights materialized once");
    check(cache_materialize_counters_ok(cache_materialize_dequant_calls, 0, (int64_t) M),
          "cache materialize dequant-once == M (per-forward cached dequant 0)");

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
    check(zone_plan.est_nodes == (kDequantNodes + kGemmNodes) * M,
          "planned node estimate per shape matches hook count (one step per matrix)");
    check(capture_ops_refused_all, "all host ops refused inside capture zone by default rules");
    // Under the default rules any host op inside capture MUST be refused fail-closed.
    check(zone_plan.chunks.valid() && zone_plan.chunks.n_chunks >= 1, "chunk plan valid");
    for (int c = 0; c < zone_plan.chunks.n_chunks; ++c) {
        const auto& ch = zone_plan.chunks.chunks[c];
        const size_t len = ch.end >= ch.begin ? ch.end - ch.begin : 0;
        const size_t nodes = len * (kDequantNodes + kGemmNodes);
        check(nodes <= kSafeNodeCap, "planned chunk nodes within 4096 safe cap");
    }

    // ---- multi-shape alternating eager paths (pass 1 + pass 2 bitwise repeat) --------------------------------
    bool shape_cycle_order_ok = true;
    auto run_eager_pass = [&](std::vector<float>& out) -> bool {
        check(hip_ok(hipMemsetAsync(d_y, 0, y_total * 4u, stream), "eager memset"), "eager memset");
        for (int64_t cyc = 0; cyc < 1; ++cyc) {
            for (int64_t s = 0; s < kShapeCycle; ++s) {
                const bool ord = shape_cycle_index_ok(cyc * kShapeCycle + s, s);
                shape_cycle_order_ok = shape_cycle_order_ok && ord;
                check(ord, "shape cycle order invariant (eager)");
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
                    if (!gemm_run(gr, d_x + m.x_off + p_off[(size_t) s] * (size_t) m.k, d_w16,
                                  d_y + m.y_off + p_off[(size_t) s] * (size_t) m.n,
                                  p_len[(size_t) s], m.n, m.k)) {
                        check(false, "eager gemm hook " + m.name + " [" + gr.err + "]");
                        return false;
                    }
                }
            }
        }
        if (!hip_ok(hipStreamSynchronize(stream), "eager sync")) return false;
        out.assign(y_total, 0.0f);
        return hip_ok(hipMemcpy(out.data(), d_y, y_total * 4u, hipMemcpyDeviceToHost), "eager D2H");
    };

    std::vector<float> y_eager1, y_eager2;
    dctx.dequant_calls = 0;
    gr.calls = 0;
    bool eager1_ok = run_eager_pass(y_eager1);
    check(eager1_ok && finite_ok(y_eager1), "eager pass 1 finite");
    bool eager2_ok = run_eager_pass(y_eager2);
    check(eager2_ok && finite_ok(y_eager2), "eager pass 2 finite");
    const int64_t eager_dequant_calls = dctx.dequant_calls;
    const int64_t eager_gemm_calls = gr.calls;
    check(eager_dequant_calls == 2 * kShapeCycle * (int64_t) M &&
          eager_gemm_calls == 2 * kShapeCycle * (int64_t) M,
          "eager dequant-once + one batched GEMM per matrix per shape per pass (2 four-shape passes)");
    const bool eager_repeat_bitwise =
        eager1_ok && eager2_ok && y_eager1.size() == y_eager2.size() && y_eager1.size() == y_total &&
        std::memcmp(y_eager1.data(), y_eager2.data(), y_total * sizeof(float)) == 0;
    check(eager_repeat_bitwise, "eager repeat bitwise identical");
    const bool eager_batch_prompt_distinct = eager1_ok && batch_prompt_distinct_ok(y_eager1);
    check(eager_batch_prompt_distinct, "eager distinct shape rows differ (multi-shape distinctness)");

    // ---- cached dense prefill arm: GEMM-only per shape forward over materialized FP16 cache ---------------
    auto run_cached_pass = [&](std::vector<float>& out) -> bool {
        check(hip_ok(hipMemsetAsync(d_y, 0, y_total * 4u, stream), "cached memset"), "cached memset");
        for (int64_t s = 0; s < kShapeCycle; ++s) {
            const bool ord = shape_cycle_index_ok(s, s);
            shape_cycle_order_ok = shape_cycle_order_ok && ord;
            check(ord, "shape cycle order invariant (cached)");
            for (size_t mi = 0; mi < M; ++mi) {
                const ProbeMat& m = mats[mi];
                if (!cache16[mi]) {
                    check(false, "cached w16 pointer missing " + m.name);
                    return false;
                }
                if (!gemm_run(gr, d_x + m.x_off + p_off[(size_t) s] * (size_t) m.k, cache16[mi],
                              d_y + m.y_off + p_off[(size_t) s] * (size_t) m.n,
                              p_len[(size_t) s], m.n, m.k)) {
                    check(false, "cached gemm hook " + m.name + " [" + gr.err + "]");
                    return false;
                }
            }
        }
        if (!hip_ok(hipStreamSynchronize(stream), "cached sync")) return false;
        out.assign(y_total, 0.0f);
        return hip_ok(hipMemcpy(out.data(), d_y, y_total * 4u, hipMemcpyDeviceToHost), "cached D2H");
    };
    std::vector<float> y_cache1, y_cache2;
    dctx.dequant_calls = 0;
    gr.calls = 0;
    bool cache1_ok = cache_materialize_ok && run_cached_pass(y_cache1);
    const bool cached_finite = cache1_ok && finite_ok(y_cache1);
    check(cached_finite, "cached prefill pass 1 finite");
    bool cache2_ok = cache_materialize_ok && run_cached_pass(y_cache2);
    check(cache2_ok && finite_ok(y_cache2), "cached prefill pass 2 finite");
    const int64_t cached_eager_dequant_calls = dctx.dequant_calls;
    const int64_t cached_eager_gemm_calls = gr.calls;
    check(cache_materialize_counters_ok(cache_materialize_dequant_calls, cached_eager_dequant_calls,
                                        (int64_t) M),
          "cached arm per-forward dequant calls == 0");
    check(cached_eager_gemm_calls == 2 * kShapeCycle * (int64_t) M,
          "cached arm one batched GEMM per matrix per shape per pass (2 four-shape passes)");
    const bool cache_repeat_bitwise =
        cache1_ok && cache2_ok && y_cache1.size() == y_cache2.size() && y_cache1.size() == y_total &&
        std::memcmp(y_cache1.data(), y_cache2.data(), y_total * sizeof(float)) == 0;
    check(cache_repeat_bitwise, "cached repeat bitwise identical");
    const bool cached_eager_repeat_bitwise = cache_repeat_bitwise;
    const bool eager_vs_cached_bitwise =
        cache1_ok && y_cache1.size() == y_eager1.size() &&
        cached_parity_ok(y_cache1.data(), y_eager1.data(), y_total) &&
        multi_prompt_parity_ok(y_cache1.data(), y_eager1.data(), y_total);
    const double cached_max_rel = (cache1_ok && y_eager1.size() == y_cache1.size())
                                      ? max_rel_vec(y_cache1, y_eager1)
                                      : std::numeric_limits<double>::infinity();
    check(eager_vs_cached_bitwise, "eager vs cached dense FP16 outputs bitwise equal");
    check(std::isfinite(cached_max_rel) && cached_max_rel <= 2e-2, "eager vs cached max_rel <= 2e-2");
    const bool cached_batch_prompt_distinct = cache1_ok && batch_prompt_distinct_ok(y_cache1);
    check(cached_batch_prompt_distinct, "cached distinct shape rows differ (multi-shape distinctness)");

    // ---- dynamic shape graph cache: per-shape capture/lookup + rehash parity --------------------------------
    struct EagerShapeEntry {
        int64_t shape_len = 0;
        hipGraph_t graph = nullptr;
        hipGraphExec_t exec = nullptr;
        size_t captured_nodes = 0;
        bool nodes_query_ok = false, nodes_within_cap = false, instantiate_ok = false, ptr_ok = false;
        int64_t cap_deq = 0, cap_gemm = 0;
    };
    struct CachedShapeEntry {
        int64_t shape_len = 0;
        hipGraph_t graph = nullptr;
        hipGraphExec_t exec = nullptr;
        size_t captured_nodes = 0;
        bool nodes_query_ok = false, nodes_within_cap = false, instantiate_ok = false, ptr_ok = false;
        int64_t cap_deq = 0, cap_gemm = 0;
    };
    struct ShapeGenStats {
        int64_t misses = 0, hits = 0, cap_deq = 0, cap_gemm = 0, replay_deq = 0, replay_gemm = 0;
        std::vector<size_t> nodes;
        std::vector<bool> guard, inst, ptr;
    };
    auto make_stats = []() {
        ShapeGenStats g;
        g.nodes.assign((size_t) kPromptCount, 0);
        g.guard.assign((size_t) kPromptCount, false);
        g.inst.assign((size_t) kPromptCount, false);
        g.ptr.assign((size_t) kPromptCount, false);
        return g;
    };
    ShapeGenStats egen1 = make_stats(), egen2 = make_stats();
    ShapeGenStats cgen1 = make_stats(), cgen2 = make_stats();
    std::unordered_map<int64_t, EagerShapeEntry> eager_cache;
    std::unordered_map<int64_t, CachedShapeEntry> cached_cache;
    eager_cache.reserve((size_t) kPromptCount * 2);
    cached_cache.reserve((size_t) kPromptCount * 2);
    int64_t eager_generation = 1, cached_generation = 1, eager_rehash_count = 0, cached_rehash_count = 0;
    double capture_total_s = 0.0, cache_capture_total_s = 0.0;

    auto capture_eager_shape = [&](int64_t s) -> EagerShapeEntry {
        EagerShapeEntry e;
        e.shape_len = p_len[(size_t) s];
        CapturedPointers snap;
        snap.blobs.resize(M);
        for (size_t mi = 0; mi < M; ++mi) snap.blobs[mi] = mats[mi].d_blob;
        snap.x = d_x;
        snap.w16 = d_w16;
        snap.y = d_y;
        check(pointer_stability_ok(snap, snap.blobs, d_x, d_w16, d_y, nullptr),
              "shape graph captured pointer snapshot self-consistent");
        // Preserve outputs already written by earlier shape graphs in the current cycle: sync only, no memset.
        check(hip_ok(hipStreamSynchronize(stream), "shape pre-capture sync"), "shape pre-capture sync");
        // Do NOT reset shared hook counters here: capture records its own local base/delta so the per-cycle
        // replay-hook delta (dctx/gr totals - accumulated capture deltas) stays zero across multi-shape capture.
        const int64_t deq0 = dctx.dequant_calls, gemm0 = gr.calls;
        const double t0 = now_s();
        hipGraph_t graph = nullptr;
        hipError_t ce = hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal);
        check(ce == hipSuccess, "shape hipStreamBeginCapture");
        bool body = (ce == hipSuccess);
        if (body) {
            for (size_t mi = 0; mi < M && body; ++mi) {
                const ProbeMat& m = mats[mi];
                if (!scheduled_blob_valid(m.d_blob, m.scheduled_bytes, m.lay)) {
                    check(false, "scheduled blob invalid inside shape capture " + m.name);
                    body = false;
                    break;
                }
                if (!device_dequant_hook(&dctx, m.d_blob, m.lay, d_w16, stream)) {
                    check(false, "shape capture dequant hook " + m.name);
                    body = false;
                    break;
                }
                if (!gemm_run(gr, d_x + m.x_off + p_off[(size_t) s] * (size_t) m.k, d_w16,
                              d_y + m.y_off + p_off[(size_t) s] * (size_t) m.n,
                              p_len[(size_t) s], m.n, m.k)) {
                    check(false, "shape capture gemm hook " + m.name + " [" + gr.err + "]");
                    body = false;
                    break;
                }
            }
            ce = hipStreamEndCapture(stream, &graph);
            check(ce == hipSuccess, "shape hipStreamEndCapture");
        }
        e.graph = graph;
        e.cap_deq = dctx.dequant_calls - deq0;
        e.cap_gemm = gr.calls - gemm0;
        capture_total_s += now_s() - t0;
        check(body && graph != nullptr, "shape graph capture body ok");
        check(e.cap_deq == (int64_t) M && e.cap_gemm == (int64_t) M,
              "shape capture recorded exactly M dequant + M batched-gemm hooks");
        if (graph != nullptr) {
            e.nodes_query_ok = (hipGraphGetNodes(graph, nullptr, &e.captured_nodes) == hipSuccess);
            check(e.nodes_query_ok, "shape hipGraphGetNodes actual count");
        }
        std::string why;
        e.nodes_within_cap = node_guard_ok(e.captured_nodes, &why);
        check(e.nodes_within_cap, "shape captured nodes within 4096 safe cap / 8192 hang guard [" + why + "]");
        check(e.captured_nodes >= (size_t) M && e.captured_nodes <= kSafeNodeCap,
              "shape captured nodes positive >= M and <= 4096 safe cap");
        if (graph != nullptr && e.nodes_within_cap) {
            e.instantiate_ok = (hipGraphInstantiateWithFlags(&e.exec, graph, 0) == hipSuccess && e.exec != nullptr);
            check(e.instantiate_ok, "shape hipGraphInstantiateWithFlags");
        }
        std::string pwhy;
        e.ptr_ok = pointer_stability_ok(snap, snap.blobs, d_x, d_w16, d_y, &pwhy);
        check(e.ptr_ok, "shape pointer stability verified [" + pwhy + "]");
        return e;
    };

    auto get_eager_shape = [&](int64_t s, int64_t gen, ShapeGenStats& stats) -> EagerShapeEntry* {
        const int64_t key = p_len[(size_t) s];
        auto it = eager_cache.find(key);
        if (it != eager_cache.end()) {
            if (!shape_cache_key_ok(key, it->second.shape_len)) {
                check(false, "stale/wrong-key shape graph cache entry refused");
                return nullptr;
            }
            ++stats.hits;
            return &it->second;
        }
        ++stats.misses;
        EagerShapeEntry e = capture_eager_shape(s);
        stats.cap_deq += e.cap_deq;
        stats.cap_gemm += e.cap_gemm;
        stats.nodes[(size_t) s] = e.captured_nodes;
        stats.guard[(size_t) s] = e.nodes_within_cap;
        stats.inst[(size_t) s] = e.instantiate_ok;
        stats.ptr[(size_t) s] = e.ptr_ok;
        auto res = eager_cache.emplace(key, e);
        (void) gen;
        return &res.first->second;
    };

    auto capture_cached_shape = [&](int64_t s) -> CachedShapeEntry {
        CachedShapeEntry e;
        e.shape_len = p_len[(size_t) s];
        CapturedCachePointers snap;
        snap.cache16.resize(M);
        for (size_t mi = 0; mi < M; ++mi) snap.cache16[mi] = cache16[mi];
        snap.x = d_x;
        snap.y = d_y;
        check(cache_pointer_stability_ok(snap, snap.cache16, d_x, d_y, nullptr),
              "cached shape captured pointer snapshot self-consistent");
        // Preserve outputs already written by earlier shape graphs in the current cycle: sync only, no memset.
        check(hip_ok(hipStreamSynchronize(stream), "cached shape pre-capture sync"), "cached shape pre-capture sync");
        const int64_t deq0 = dctx.dequant_calls, gemm0 = gr.calls;
        const double t0 = now_s();
        hipGraph_t graph = nullptr;
        hipError_t ce = (cache_materialize_ok && cache_alloc_ok)
                            ? hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal)
                            : hipError_t(hipErrorInvalidValue);
        check(ce == hipSuccess, "cached shape hipStreamBeginCapture");
        bool body = (ce == hipSuccess);
        if (body) {
            for (size_t mi = 0; mi < M && body; ++mi) {
                const ProbeMat& m = mats[mi];
                if (!cache16[mi] ||
                    !gemm_run(gr, d_x + m.x_off + p_off[(size_t) s] * (size_t) m.k, cache16[mi],
                              d_y + m.y_off + p_off[(size_t) s] * (size_t) m.n,
                              p_len[(size_t) s], m.n, m.k)) {
                    check(false, "cached shape capture gemm hook " + m.name + " [" + gr.err + "]");
                    body = false;
                    break;
                }
            }
            ce = hipStreamEndCapture(stream, &graph);
            check(ce == hipSuccess, "cached shape hipStreamEndCapture");
        }
        e.graph = graph;
        e.cap_deq = dctx.dequant_calls - deq0;
        e.cap_gemm = gr.calls - gemm0;
        cache_capture_total_s += now_s() - t0;
        check(body && graph != nullptr, "cached shape graph capture body ok");
        check(e.cap_deq == 0 && e.cap_gemm == (int64_t) M,
              "cached shape capture recorded exactly 0 dequant + M batched-gemm hooks");
        if (graph != nullptr) {
            e.nodes_query_ok = (hipGraphGetNodes(graph, nullptr, &e.captured_nodes) == hipSuccess);
            check(e.nodes_query_ok, "cached shape hipGraphGetNodes actual count");
        }
        std::string why;
        e.nodes_within_cap = node_guard_ok(e.captured_nodes, &why);
        check(e.nodes_within_cap,
              "cached shape captured nodes within 4096 safe cap / 8192 hang guard [" + why + "]");
        check(e.captured_nodes >= (size_t) M && e.captured_nodes <= kSafeNodeCap,
              "cached shape captured nodes positive >= M and <= 4096 safe cap");
        if (graph != nullptr && e.nodes_within_cap) {
            e.instantiate_ok = (hipGraphInstantiateWithFlags(&e.exec, graph, 0) == hipSuccess && e.exec != nullptr);
            check(e.instantiate_ok, "cached shape hipGraphInstantiateWithFlags");
        }
        std::string pwhy;
        e.ptr_ok = cache_pointer_stability_ok(snap, snap.cache16, d_x, d_y, &pwhy);
        check(e.ptr_ok, "cached shape pointer stability verified [" + pwhy + "]");
        return e;
    };

    auto get_cached_shape = [&](int64_t s, int64_t gen, ShapeGenStats& stats) -> CachedShapeEntry* {
        const int64_t key = p_len[(size_t) s];
        auto it = cached_cache.find(key);
        if (it != cached_cache.end()) {
            if (!shape_cache_key_ok(key, it->second.shape_len)) {
                check(false, "stale/wrong-key cached shape graph cache entry refused");
                return nullptr;
            }
            ++stats.hits;
            return &it->second;
        }
        ++stats.misses;
        CachedShapeEntry e = capture_cached_shape(s);
        stats.cap_deq += e.cap_deq;
        stats.cap_gemm += e.cap_gemm;
        stats.nodes[(size_t) s] = e.captured_nodes;
        stats.guard[(size_t) s] = e.nodes_within_cap;
        stats.inst[(size_t) s] = e.instantiate_ok;
        stats.ptr[(size_t) s] = e.ptr_ok;
        auto res = cached_cache.emplace(key, e);
        (void) gen;
        return &res.first->second;
    };

    auto rehash_eager_cache = [&]() {
        for (auto& kv : eager_cache) {
            if (kv.second.exec) (void) hipGraphExecDestroy(kv.second.exec);
            if (kv.second.graph) (void) hipGraphDestroy(kv.second.graph);
        }
        eager_cache.clear();
        eager_generation = 2;
        ++eager_rehash_count;
    };
    auto rehash_cached_cache = [&]() {
        for (auto& kv : cached_cache) {
            if (kv.second.exec) (void) hipGraphExecDestroy(kv.second.exec);
            if (kv.second.graph) (void) hipGraphDestroy(kv.second.graph);
        }
        cached_cache.clear();
        cached_generation = 2;
        ++cached_rehash_count;
    };

    auto run_eager_graph_cycles = [&](int64_t gen, ShapeGenStats& stats, std::vector<float>& out,
                                      bool& repeat_ok, bool& multi_ok, int64_t& rounds,
                                      double& max_rel, bool& finite, bool& distinct) -> bool {
        bool ok = true;
        repeat_ok = true;
        multi_ok = true;
        rounds = 0;
        max_rel = std::numeric_limits<double>::infinity();
        finite = true;
        distinct = false;
        dctx.dequant_calls = 0;
        gr.calls = 0;
        stats.cap_deq = 0;
        stats.cap_gemm = 0;
        out.clear();
        for (int64_t r = 0; r < sel.prefill_repeats && ok; ++r) {
            check(hip_ok(hipMemsetAsync(d_y, 0, y_total * 4u, stream), "shape graph cycle memset"),
                  "shape graph cycle memset");
            for (int64_t s = 0; s < kShapeCycle; ++s) {
                const bool ord = shape_cycle_index_ok(r * kShapeCycle + s, s);
                shape_cycle_order_ok = shape_cycle_order_ok && ord;
                check(ord, "shape cycle order invariant (eager graph)");
                EagerShapeEntry* e = get_eager_shape(s, gen, stats);
                if (!e || !e->exec || !hip_ok(hipGraphLaunch(e->exec, stream), "shape graph launch")) {
                    ok = false;
                    break;
                }
            }
            if (!ok) break;
            if (!hip_ok(hipStreamSynchronize(stream), "shape graph cycle sync")) { ok = false; break; }
            std::vector<float> cur(y_total, 0.0f);
            const bool copy_ok = hip_ok(hipMemcpy(cur.data(), d_y, y_total * 4u, hipMemcpyDeviceToHost),
                                        "shape graph D2H");
            rounds = r + 1;
            finite = finite && copy_ok && finite_ok(cur);
            if (r == 0 && copy_ok) {
                out = cur;
                max_rel = max_rel_vec(cur, y_eager1);
                distinct = batch_prompt_distinct_ok(cur);
            }
            if (!copy_ok || cur.size() != y_eager1.size() ||
                !replay_outputs_equal(cur.data(), y_eager1.data(), y_total) ||
                !multi_prompt_parity_ok(cur.data(), y_eager1.data(), y_total)) {
                repeat_ok = false;
            }
            if (!multi_repeat_round_parity_ok(cur.data(), y_eager1.data(), y_total, rounds, sel.prefill_repeats)) {
                multi_ok = false;
            }
        }
        multi_ok = multi_ok && rounds == sel.prefill_repeats && !out.empty() &&
                   multi_repeat_parity_ok(out.data(), y_eager1.data(), y_total, rounds, sel.prefill_repeats);
        stats.replay_deq = dctx.dequant_calls - stats.cap_deq;
        stats.replay_gemm = gr.calls - stats.cap_gemm;
        check(stats.replay_deq == 0 && stats.replay_gemm == 0,
              "shape graph replay launches zero host hooks (dequant/gemm counters unchanged)");
        return ok && repeat_ok && multi_ok && finite;
    };

    auto run_cached_graph_cycles = [&](int64_t gen, ShapeGenStats& stats, std::vector<float>& out,
                                       bool& repeat_ok, bool& multi_ok, int64_t& rounds,
                                       double& max_rel, bool& finite, bool& distinct) -> bool {
        bool ok = true;
        repeat_ok = true;
        multi_ok = true;
        rounds = 0;
        max_rel = std::numeric_limits<double>::infinity();
        finite = true;
        distinct = false;
        const int64_t deq0 = dctx.dequant_calls, gemm0 = gr.calls;
        stats.cap_deq = 0;
        stats.cap_gemm = 0;
        out.clear();
        for (int64_t r = 0; r < sel.prefill_repeats && ok; ++r) {
            check(hip_ok(hipMemsetAsync(d_y, 0, y_total * 4u, stream), "cached shape graph cycle memset"),
                  "cached shape graph cycle memset");
            for (int64_t s = 0; s < kShapeCycle; ++s) {
                const bool ord = shape_cycle_index_ok(r * kShapeCycle + s, s);
                shape_cycle_order_ok = shape_cycle_order_ok && ord;
                check(ord, "shape cycle order invariant (cached graph)");
                CachedShapeEntry* e = get_cached_shape(s, gen, stats);
                if (!e || !e->exec || !hip_ok(hipGraphLaunch(e->exec, stream), "cached shape graph launch")) {
                    ok = false;
                    break;
                }
            }
            if (!ok) break;
            if (!hip_ok(hipStreamSynchronize(stream), "cached shape graph cycle sync")) { ok = false; break; }
            std::vector<float> cur(y_total, 0.0f);
            const bool copy_ok = hip_ok(hipMemcpy(cur.data(), d_y, y_total * 4u, hipMemcpyDeviceToHost),
                                        "cached shape graph D2H");
            rounds = r + 1;
            finite = finite && copy_ok && finite_ok(cur);
            if (r == 0 && copy_ok) {
                out = cur;
                max_rel = max_rel_vec(cur, y_cache1);
                distinct = batch_prompt_distinct_ok(cur);
            }
            if (!copy_ok || cur.size() != y_cache1.size() ||
                !cached_parity_ok(cur.data(), y_cache1.data(), y_total) ||
                !replay_outputs_equal(cur.data(), y_cache1.data(), y_total) ||
                !multi_prompt_parity_ok(cur.data(), y_cache1.data(), y_total)) {
                repeat_ok = false;
            }
            if (!multi_repeat_round_parity_ok(cur.data(), y_cache1.data(), y_total, rounds, sel.prefill_repeats)) {
                multi_ok = false;
            }
        }
        multi_ok = multi_ok && rounds == sel.prefill_repeats && !out.empty() &&
                   multi_repeat_parity_ok(out.data(), y_cache1.data(), y_total, rounds, sel.prefill_repeats);
        stats.replay_deq = dctx.dequant_calls - deq0 - stats.cap_deq;
        stats.replay_gemm = gr.calls - gemm0 - stats.cap_gemm;
        check(stats.replay_deq == 0 && stats.replay_gemm == 0,
              "cached shape graph replay launches zero host hooks");
        return ok && repeat_ok && multi_ok && finite;
    };

    std::vector<float> y_graph_gen1, y_graph_gen2, y_cgraph_gen1, y_cgraph_gen2;
    bool graph_rep1 = false, graph_multi1 = false, graph_distinct1 = false, graph_fin1 = false;
    bool cgraph_rep1 = false, cgraph_multi1 = false, cgraph_distinct1 = false, cgraph_fin1 = false;
    int64_t graph_rounds1 = 0, cgraph_rounds1 = 0;
    double replay_max_rel = std::numeric_limits<double>::infinity();
    double cache_replay_max_rel = std::numeric_limits<double>::infinity();
    const bool gen1_run_ok = run_eager_graph_cycles(1, egen1, y_graph_gen1, graph_rep1, graph_multi1,
                                                    graph_rounds1, replay_max_rel, graph_fin1, graph_distinct1);
    check(gen1_run_ok, "eager shape graph gen1 capture/replay parity ok");
    check(graph_distinct1, "eager shape graph distinct rows differ");
    const bool cgen1_run_ok = run_cached_graph_cycles(1, cgen1, y_cgraph_gen1, cgraph_rep1, cgraph_multi1,
                                                      cgraph_rounds1, cache_replay_max_rel, cgraph_fin1,
                                                      cgraph_distinct1);
    check(cgen1_run_ok, "cached shape graph gen1 capture/replay parity ok");
    check(cgraph_distinct1, "cached shape graph distinct rows differ");

    const bool graph_parity_ok = bool(gen1_run_ok && graph_rep1 && graph_multi1 && graph_fin1 &&
                                      graph_rounds1 == sel.prefill_repeats &&
                                      std::isfinite(replay_max_rel) && replay_max_rel <= 2e-2);
    const bool cache_graph_parity_ok = bool(cgen1_run_ok && cgraph_rep1 && cgraph_multi1 && cgraph_fin1 &&
                                            cgraph_rounds1 == sel.prefill_repeats &&
                                            std::isfinite(cache_replay_max_rel) && cache_replay_max_rel <= 2e-2);

    // ---- MEASURE: multi-shape alternating eager vs dynamic shape-graph-cache replay throughput ---------------
    double eager_s = 0.0, graph_replay_s = 0.0, eager_tok_s = 0.0, graph_replay_tok_s = 0.0, speedup = 0.0;
    int64_t measure_eager_dequant_calls = 0, measure_eager_gemm_calls = 0;
    int64_t measure_graph_dequant_calls = 0, measure_graph_gemm_calls = 0;
    bool throughput_ok = false, speedup_ok = false;
    auto enqueue_eager_shape = [&](int64_t s) -> bool {
        for (size_t mi = 0; mi < M; ++mi) {
            const ProbeMat& m = mats[mi];
            if (!scheduled_blob_valid(m.d_blob, m.scheduled_bytes, m.lay)) return false;
            if (!device_dequant_hook(&dctx, m.d_blob, m.lay, d_w16, stream)) return false;
            if (!gemm_run(gr, d_x + m.x_off + p_off[(size_t) s] * (size_t) m.k, d_w16,
                          d_y + m.y_off + p_off[(size_t) s] * (size_t) m.n,
                          p_len[(size_t) s], m.n, m.k)) return false;
        }
        return true;
    };
    const bool eager_graph_usable = (egen1.guard == std::vector<bool>((size_t) kPromptCount, true) &&
                                     egen1.inst == std::vector<bool>((size_t) kPromptCount, true) &&
                                     egen1.ptr == std::vector<bool>((size_t) kPromptCount, true) &&
                                     eager_cache.size() == (size_t) kPromptCount);
    if (eager_graph_usable) {
        bool warm_eager = true;
        for (int64_t s = 0; s < kShapeCycle; ++s) warm_eager = warm_eager && enqueue_eager_shape(s);
        warm_eager = warm_eager && hip_ok(hipStreamSynchronize(stream), "measure eager warmup sync");
        bool warm_graph = true;
        for (int64_t s = 0; s < kShapeCycle; ++s) {
            EagerShapeEntry* e = get_eager_shape(s, 1, egen1);
            warm_graph = warm_graph && e && e->exec &&
                         hip_ok(hipGraphLaunch(e->exec, stream), "measure shape graph warmup launch");
        }
        warm_graph = warm_graph && hip_ok(hipStreamSynchronize(stream), "measure shape graph warmup sync");
        check(warm_eager, "measure eager warmup");
        check(warm_graph, "measure shape graph replay warmup");
        dctx.dequant_calls = 0;
        gr.calls = 0;
        const double t_eager0 = now_s();
        bool eager_ok = true;
        for (int64_t r = 0; r < sel.prefill_repeats; ++r)
            for (int64_t s = 0; s < kShapeCycle; ++s) eager_ok = eager_ok && enqueue_eager_shape(s);
        eager_ok = eager_ok && hip_ok(hipStreamSynchronize(stream), "measure eager sync");
        eager_s = now_s() - t_eager0;
        measure_eager_dequant_calls = dctx.dequant_calls;
        measure_eager_gemm_calls = gr.calls;
        check(eager_ok, "measure eager launches complete");
        dctx.dequant_calls = 0;
        gr.calls = 0;
        const double t_graph0 = now_s();
        bool graph_ok = true;
        for (int64_t r = 0; r < sel.prefill_repeats; ++r)
            for (int64_t s = 0; s < kShapeCycle; ++s) {
                EagerShapeEntry* e = get_eager_shape(s, 1, egen1);
                graph_ok = graph_ok && e && e->exec &&
                           hip_ok(hipGraphLaunch(e->exec, stream), "measure shape graph launch");
            }
        graph_ok = graph_ok && hip_ok(hipStreamSynchronize(stream), "measure shape graph sync");
        graph_replay_s = now_s() - t_graph0;
        measure_graph_dequant_calls = dctx.dequant_calls;
        measure_graph_gemm_calls = gr.calls;
        check(graph_ok, "measure shape graph replay launches complete");
        const int64_t expect_hooks = (int64_t) M * kTotalForwards;
        check(measure_eager_dequant_calls == expect_hooks && measure_eager_gemm_calls == expect_hooks,
              "measure eager dequant-once + one batched GEMM per matrix per shape forward");
        check(measure_graph_dequant_calls == 0 && measure_graph_gemm_calls == 0,
              "measure shape graph replay launches zero host hooks");
        const double tokens = (double) (T_total * sel.prefill_repeats);
        eager_tok_s = tokens / std::max(eager_s, 1e-9);
        graph_replay_tok_s = tokens / std::max(graph_replay_s, 1e-9);
        speedup = graph_replay_tok_s / std::max(eager_tok_s, 1e-9);
        throughput_ok = throughput_positive_ok(eager_tok_s) && throughput_positive_ok(graph_replay_tok_s) &&
                        std::isfinite(eager_s) && eager_s > 0.0 &&
                        std::isfinite(graph_replay_s) && graph_replay_s > 0.0;
        speedup_ok = speedup_gate_ok(eager_tok_s, graph_replay_tok_s);
    }
    check(throughput_ok, "measure eager/shape-graph-replay throughput finite positive");
    check(speedup_ok, "measure shape-graph-replay throughput >= 0.95 * eager (no material regression)");

    // ---- MEASURE: cached dense FP16 vs cached shape-graph-cache replay ---------------------------------------
    double cached_s = 0.0, cached_graph_replay_s = 0.0, cached_tok_s = 0.0, cached_graph_replay_tok_s = 0.0;
    double cached_speedup = 0.0, cache_vs_eager = 0.0;
    int64_t measure_cached_dequant_calls = 0, measure_cached_gemm_calls = 0;
    int64_t measure_cached_graph_dequant_calls = 0, measure_cached_graph_gemm_calls = 0;
    bool cached_throughput_ok = false, cached_speedup_ok = false, cache_not_slower_ok = false;
    auto enqueue_cached_shape = [&](int64_t s) -> bool {
        for (size_t mi = 0; mi < M; ++mi) {
            const ProbeMat& m = mats[mi];
            if (!cache16[mi]) return false;
            if (!gemm_run(gr, d_x + m.x_off + p_off[(size_t) s] * (size_t) m.k, cache16[mi],
                          d_y + m.y_off + p_off[(size_t) s] * (size_t) m.n,
                          p_len[(size_t) s], m.n, m.k)) return false;
        }
        return true;
    };
    const bool cached_graph_usable = (cgen1.guard == std::vector<bool>((size_t) kPromptCount, true) &&
                                      cgen1.inst == std::vector<bool>((size_t) kPromptCount, true) &&
                                      cgen1.ptr == std::vector<bool>((size_t) kPromptCount, true) &&
                                      cached_cache.size() == (size_t) kPromptCount);
    if (cached_graph_usable && cache_materialize_ok) {
        bool warm_cached = true;
        for (int64_t s = 0; s < kShapeCycle; ++s) warm_cached = warm_cached && enqueue_cached_shape(s);
        warm_cached = warm_cached && hip_ok(hipStreamSynchronize(stream), "measure cached warmup sync");
        bool warm_cached_graph = true;
        for (int64_t s = 0; s < kShapeCycle; ++s) {
            CachedShapeEntry* e = get_cached_shape(s, 1, cgen1);
            warm_cached_graph = warm_cached_graph && e && e->exec &&
                                hip_ok(hipGraphLaunch(e->exec, stream), "measure cached shape graph warmup launch");
        }
        warm_cached_graph = warm_cached_graph &&
                            hip_ok(hipStreamSynchronize(stream), "measure cached shape graph warmup sync");
        check(warm_cached, "measure cached warmup");
        check(warm_cached_graph, "measure cached shape graph replay warmup");
        const int64_t deq0 = dctx.dequant_calls, gemm0 = gr.calls;
        const double t_cached0 = now_s();
        bool cached_ok_launch = true;
        for (int64_t r = 0; r < sel.prefill_repeats; ++r)
            for (int64_t s = 0; s < kShapeCycle; ++s) cached_ok_launch = cached_ok_launch && enqueue_cached_shape(s);
        cached_ok_launch = cached_ok_launch && hip_ok(hipStreamSynchronize(stream), "measure cached sync");
        cached_s = now_s() - t_cached0;
        measure_cached_dequant_calls = dctx.dequant_calls - deq0;
        measure_cached_gemm_calls = gr.calls - gemm0;
        check(cached_ok_launch, "measure cached launches complete");
        const int64_t deq1 = dctx.dequant_calls, gemm1 = gr.calls;
        const double t_cached_graph0 = now_s();
        bool cached_graph_ok = true;
        for (int64_t r = 0; r < sel.prefill_repeats; ++r)
            for (int64_t s = 0; s < kShapeCycle; ++s) {
                CachedShapeEntry* e = get_cached_shape(s, 1, cgen1);
                cached_graph_ok = cached_graph_ok && e && e->exec &&
                                  hip_ok(hipGraphLaunch(e->exec, stream), "measure cached shape graph launch");
            }
        cached_graph_ok = cached_graph_ok &&
                          hip_ok(hipStreamSynchronize(stream), "measure cached shape graph sync");
        cached_graph_replay_s = now_s() - t_cached_graph0;
        measure_cached_graph_dequant_calls = dctx.dequant_calls - deq1;
        measure_cached_graph_gemm_calls = gr.calls - gemm1;
        check(cached_graph_ok, "measure cached shape graph replay launches complete");
        const int64_t expect_hooks = (int64_t) M * kTotalForwards;
        check(measure_cached_dequant_calls == 0 && measure_cached_gemm_calls == expect_hooks,
              "measure cached per-forward dequant == 0 + one batched GEMM per matrix per shape forward");
        check(measure_cached_graph_dequant_calls == 0 && measure_cached_graph_gemm_calls == 0,
              "measure cached shape graph replay launches zero host hooks");
        const double tokens = (double) (T_total * sel.prefill_repeats);
        cached_tok_s = tokens / std::max(cached_s, 1e-9);
        cached_graph_replay_tok_s = tokens / std::max(cached_graph_replay_s, 1e-9);
        cached_speedup = cached_graph_replay_tok_s / std::max(cached_tok_s, 1e-9);
        cache_vs_eager = cached_tok_s / std::max(eager_tok_s, 1e-9);
        cached_throughput_ok = throughput_positive_ok(cached_tok_s) &&
                               throughput_positive_ok(cached_graph_replay_tok_s) &&
                               std::isfinite(cached_s) && cached_s > 0.0 &&
                               std::isfinite(cached_graph_replay_s) && cached_graph_replay_s > 0.0;
        cached_speedup_ok = cached_speedup_gate_ok(cached_tok_s, cached_graph_replay_tok_s);
        cache_not_slower_ok = throughput_positive_ok(eager_tok_s) && throughput_positive_ok(cached_tok_s) &&
                              cached_tok_s >= eager_tok_s * kMinSpeedup;
    }
    check(cached_throughput_ok, "measure cached/cached-shape-graph-replay throughput finite positive");
    check(cached_speedup_ok, "measure cached-shape-graph-replay throughput >= 0.95 * cached (no material regression)");
    check(cache_not_slower_ok, "measure cached dense prefill >= 0.95 * eager (no material regression vs eager)");

    // ---- dynamic shape graph-cache REHASH (generation 2) and gen1-vs-gen2 bitwise parity --------------------
    rehash_eager_cache();
    check(eager_generation == 2 && eager_rehash_count == 1 && eager_cache.empty(),
          "eager shape graph cache rehashed to generation 2 (cleared)");
    bool graph_rep2 = false, graph_multi2 = false, graph_distinct2 = false, graph_fin2 = false;
    int64_t graph_rounds2 = 0;
    double graph_rehash_max_rel = std::numeric_limits<double>::infinity();
    const bool gen2_run_ok = run_eager_graph_cycles(2, egen2, y_graph_gen2, graph_rep2, graph_multi2,
                                                    graph_rounds2, graph_rehash_max_rel, graph_fin2, graph_distinct2);
    check(gen2_run_ok, "eager shape graph gen2 rehash capture/replay parity ok");
    const bool gen1_vs_gen2_bitwise = gen1_run_ok && gen2_run_ok && y_graph_gen1.size() == y_graph_gen2.size() &&
                                      y_graph_gen2.size() == y_total &&
                                      shape_cache_rehash_parity_ok(y_graph_gen1.data(), y_graph_gen2.data(),
                                                                   y_eager1.data(), y_total);
    check(gen1_vs_gen2_bitwise, "eager shape graph cache gen1 vs gen2 rehash outputs bitwise equal");
    rehash_cached_cache();
    check(cached_generation == 2 && cached_rehash_count == 1 && cached_cache.empty(),
          "cached shape graph cache rehashed to generation 2 (cleared)");
    bool cgraph_rep2 = false, cgraph_multi2 = false, cgraph_distinct2 = false, cgraph_fin2 = false;
    int64_t cgraph_rounds2 = 0;
    double cgraph_rehash_max_rel = std::numeric_limits<double>::infinity();
    const bool cgen2_run_ok = run_cached_graph_cycles(2, cgen2, y_cgraph_gen2, cgraph_rep2, cgraph_multi2,
                                                      cgraph_rounds2, cgraph_rehash_max_rel, cgraph_fin2,
                                                      cgraph_distinct2);
    check(cgen2_run_ok, "cached shape graph gen2 rehash capture/replay parity ok");
    const bool cgen1_vs_cgen2_bitwise = cgen1_run_ok && cgen2_run_ok &&
                                        y_cgraph_gen1.size() == y_cgraph_gen2.size() &&
                                        y_cgraph_gen2.size() == y_total &&
                                        shape_cache_rehash_parity_ok(y_cgraph_gen1.data(), y_cgraph_gen2.data(),
                                                                     y_cache1.data(), y_total);
    check(cgen1_vs_cgen2_bitwise, "cached shape graph cache gen1 vs gen2 rehash outputs bitwise equal");

    const bool shape_cache_guard_selfcheck = shape_cache_key_ok(256, 256) &&
                                             shape_cache_key_ok(384, 384) &&
                                             !shape_cache_key_ok(256, 384) &&
                                             !shape_cache_key_ok(384, 256);
    check(shape_cache_guard_selfcheck, "stale/wrong-key shape graph cache guard self-check");
    const bool rehash_parity_ok = gen1_vs_gen2_bitwise && cgen1_vs_cgen2_bitwise && graph_multi2 && cgraph_multi2;
    const bool rehash_multi_repeat_parity = graph_multi2 && cgraph_multi2;
    const bool eager_node_guard_ok = std::all_of(egen1.guard.begin(), egen1.guard.end(), [](bool v){return v;}) &&
                                     std::all_of(egen2.guard.begin(), egen2.guard.end(), [](bool v){return v;});
    const bool eager_inst_ok = std::all_of(egen1.inst.begin(), egen1.inst.end(), [](bool v){return v;}) &&
                               std::all_of(egen2.inst.begin(), egen2.inst.end(), [](bool v){return v;});
    const bool eager_ptr_ok = std::all_of(egen1.ptr.begin(), egen1.ptr.end(), [](bool v){return v;}) &&
                              std::all_of(egen2.ptr.begin(), egen2.ptr.end(), [](bool v){return v;});
    const bool cached_node_guard_ok = std::all_of(cgen1.guard.begin(), cgen1.guard.end(), [](bool v){return v;}) &&
                                      std::all_of(cgen2.guard.begin(), cgen2.guard.end(), [](bool v){return v;});
    const bool cached_inst_ok = std::all_of(cgen1.inst.begin(), cgen1.inst.end(), [](bool v){return v;}) &&
                                std::all_of(cgen2.inst.begin(), cgen2.inst.end(), [](bool v){return v;});
    const bool cached_ptr_ok = std::all_of(cgen1.ptr.begin(), cgen1.ptr.end(), [](bool v){return v;}) &&
                               std::all_of(cgen2.ptr.begin(), cgen2.ptr.end(), [](bool v){return v;});
    auto max_nodes = [](const std::vector<size_t>& v) { return v.empty() ? (size_t) 0 : *std::max_element(v.begin(), v.end()); };
    const size_t captured_nodes = max_nodes(egen1.nodes);
    const size_t captured_cache_nodes = max_nodes(cgen1.nodes);
    const bool nodes_within_cap = eager_node_guard_ok;
    const bool cache_nodes_within_cap = cached_node_guard_ok;
    const bool instantiate_ok = eager_inst_ok;
    const bool cache_instantiate_ok = cached_inst_ok;
    const bool ptr_ok = eager_ptr_ok;
    const bool cache_ptr_ok = cached_ptr_ok;
    const int64_t capture_dequant_calls = egen1.cap_deq;
    const int64_t capture_gemm_calls = egen1.cap_gemm;
    const int64_t replay_dequant_calls = egen1.replay_deq;
    const int64_t replay_gemm_calls = egen1.replay_gemm;
    const int64_t rehash_capture_dequant_calls = egen2.cap_deq;
    const int64_t rehash_capture_gemm_calls = egen2.cap_gemm;
    const int64_t rehash_replay_dequant_calls = egen2.replay_deq;
    const int64_t rehash_replay_gemm_calls = egen2.replay_gemm;
    const int64_t capture_cached_dequant_calls = cgen1.cap_deq;
    const int64_t capture_cached_gemm_calls = cgen1.cap_gemm;
    const int64_t cache_replay_dequant_calls = cgen1.replay_deq;
    const int64_t cache_replay_gemm_calls = cgen1.replay_gemm;
    const int64_t rehash_capture_cached_dequant_calls = cgen2.cap_deq;
    const int64_t rehash_capture_cached_gemm_calls = cgen2.cap_gemm;
    const int64_t rehash_replay_cached_dequant_calls = cgen2.replay_deq;
    const int64_t rehash_replay_cached_gemm_calls = cgen2.replay_gemm;
    const double capture_s = capture_total_s;
    const double replay_s = 0.0;
    const double cache_replay_s = 0.0;
    const bool replay_finite = graph_fin1 && graph_fin2;
    const bool cache_replay_finite = cgraph_fin1 && cgraph_fin2;
    const bool replay_repeat_ok = graph_rep1 && graph_rep2;
    const bool cache_replay_repeat_ok = cgraph_rep1 && cgraph_rep2;
    const bool graph_multi_repeat_ok = graph_multi1 && graph_multi2;
    const int64_t graph_multi_repeat_rounds = std::min(graph_rounds1, graph_rounds2);
    const bool cache_multi_repeat_ok = cgraph_multi1 && cgraph_multi2;
    const int64_t cache_multi_repeat_rounds = std::min(cgraph_rounds1, cgraph_rounds2);
    const bool graph_batch_prompt_distinct = graph_distinct1 && graph_distinct2;
    const bool cached_graph_batch_prompt_distinct = cgraph_distinct1 && cgraph_distinct2;
    const bool parity_ok = bool(eager_repeat_bitwise && graph_parity_ok && replay_repeat_ok && graph_multi_repeat_ok &&
                                replay_finite && std::isfinite(replay_max_rel) && replay_max_rel <= 2e-2);
    check(parity_ok, "multi-shape graph capture/replay parity block ok");
    check(cache_graph_parity_ok, "cached multi-shape dense prefill parity block ok");
    const double setup_s = now_s() - t_setup_start;
    check(std::isfinite(setup_s) && setup_s > 0.0, "setup_s finite positive");
    check(pth >= 1, "parallel setup threads >= 1");
    (void) t_host_start;

    Exl3GraphRequest cache_req = base_req;
    cache_req.dequant_nodes_per_expert = 0;
    cache_req.gemm_nodes_per_expert = kGemmNodes;
    const Exl3GraphZoneRules zone_rules2;
    const Exl3GraphZonePlan cache_zone_plan = plan_exl3_graph_zone(cache_req, zone_rules2);
    check(cache_zone_plan.ok && cache_zone_plan.capture_safe && cache_zone_plan.chunks.valid(),
          "cached shape capture-zone plan valid + capture-safe [" + cache_zone_plan.error + "]");
    check(cache_zone_plan.effective_cap == kSafeNodeCap &&
          cache_zone_plan.chunk_target == strata::core::kHipGraphChunkTarget,
          "cached node cap 4096 / chunk target 3072");
    check(cache_zone_plan.est_nodes == kGemmNodes * M,
          "cached planned node estimate per shape == M (one batched-gemm node per matrix)");

    const bool batch_prompt_ok = bool(batch_prompt_family_ok && eager_batch_prompt_distinct &&
                                      graph_batch_prompt_distinct && cached_batch_prompt_distinct &&
                                      cached_graph_batch_prompt_distinct && shape_cycle_order_ok &&
                                      shape_cache_guard_selfcheck && rehash_parity_ok);
    check(batch_prompt_ok, "batch-prompt family + distinct-prompt parity ok");
    const bool cached_block_ok = bool(cache_materialize_ok && cache_alloc_ok &&
                                      cache_materialize_dequant_calls == (int64_t) M &&
                                      cache_repeat_bitwise && eager_vs_cached_bitwise &&
                                      cache_graph_parity_ok && cache_multi_repeat_ok && cache_zone_plan.ok &&
                                      cache_zone_plan.capture_safe && cache_nodes_within_cap &&
                                      cache_instantiate_ok && cache_ptr_ok &&
                                      capture_cached_dequant_calls == 0 &&
                                      capture_cached_gemm_calls == kShapeCycle * (int64_t) M &&
                                      rehash_capture_cached_dequant_calls == 0 &&
                                      rehash_capture_cached_gemm_calls == kShapeCycle * (int64_t) M &&
                                      cache_replay_dequant_calls == 0 && cache_replay_gemm_calls == 0 &&
                                      rehash_replay_cached_dequant_calls == 0 &&
                                      rehash_replay_cached_gemm_calls == 0 &&
                                      cached_throughput_ok && cached_speedup_ok && cache_not_slower_ok);
    const bool ok = g_fails == 0 && neg_ok && parity_ok && batch_prompt_ok && scheduled_ok && nodes_within_cap &&
                    instantiate_ok && ptr_ok && capture_ops_refused_all && zone_plan.ok && throughput_ok &&
                    speedup_ok && cached_block_ok && rehash_parity_ok && shape_cycle_order_ok;
    if (!receipt_path.empty()) {
        std::ofstream r(receipt_path);
        if (r) {
            r << std::setprecision(10);
            r << "{\n"
              << " \"kind\": \"exl3_lfm3_graph_replay_cached_prefill_perf_r20_probe\",\n"
              << " \"ok\": " << (ok ? "true" : "false") << ",\n"
              << " \"checks\": " << g_checks << ",\n"
              << " \"failed\": " << g_fails << ",\n"
              << " \"error\": \"" << json_escape(g_first_fail) << "\",\n"
              << " \"selection\": {\"prompt_lengths\": [256, 384, 512, 768], \"total_prompt_tokens\": "
              << T_total << ", \"prompt_count\": " << P
              << ", \"multi_shape\": true"
              << ", \"shape_cycle\": " << kShapeCycle
              << ", \"shape_lengths\": [256, 384, 512, 768]"
              << ", \"shape_cache\": true"
              << ", \"shape_cache_rehash_parity\": true"
              << ", \"batch_prompt_family\": true"
              << ", \"batch_prompt_layout\": true"
              << ", \"batch_prompt_offsets\": [";
            for (size_t pi = 0; pi < p_off.size(); ++pi) r << (pi ? ", " : "") << p_off[pi];
            r << ", " << T_total << "]"
              << ", \"batch_prompt_base_sha256s\": [\"" << kCrossBaseSha256[0] << "\", \""
              << kCrossBaseSha256[1] << "\", \"" << kCrossBaseSha256[2] << "\", \""
              << kCrossBaseSha256[3] << "\"]"
              << ", \"prefill_repeats\": " << sel.prefill_repeats
              << ", \"replay_repeats\": " << sel.replay_repeats << ", \"matrices\": " << M << "},\n"
              << " \"prompts\": [";
            for (size_t pi = 0; pi < sel.prompts.size(); ++pi) {
                r << (pi ? ", [" : "[");
                for (size_t i = 0; i < sel.prompts[pi].size(); ++i)
                    r << (i ? ", " : "") << sel.prompts[pi][i];
                r << "]";
            }
            r << "],\n"
              << " \"batch_prompt\": {\"ok\": " << (batch_prompt_ok ? "true" : "false")
              << ", \"batch_prompt_layout\": " << (sel.batch_prompt_layout == 1 ? "true" : "false")
              << ", \"prompt_count\": " << P
              << ", \"base_family_count\": " << kPromptCount
              << ", \"multi_shape\": " << (sel.multi_shape == 1 ? "true" : "false")
              << ", \"shape_cycle\": " << sel.shape_cycle
              << ", \"shape_lengths\": [256, 384, 512, 768]"
              << ", \"shape_cycle_order_ok\": " << (shape_cycle_order_ok ? "true" : "false")
              << ", \"shape_cache_rehash_parity\": " << (rehash_parity_ok ? "true" : "false")
              << ", \"base_sha256s\": [\"" << kCrossBaseSha256[0] << "\", \""
              << kCrossBaseSha256[1] << "\", \"" << kCrossBaseSha256[2] << "\", \""
              << kCrossBaseSha256[3] << "\"]"
              << ", \"batch_prompt_family\": " << (batch_prompt_family_ok ? "true" : "false")
              << ", \"no_prefix_sharing\": " << (batch_prompt_family_ok ? "true" : "false")
              << ", \"batch_prompt_distinct\": " << (batch_prompt_ok ? "true" : "false")
              << ", \"eager_batch_prompt_distinct\": " << (eager_batch_prompt_distinct ? "true" : "false")
              << ", \"graph_batch_prompt_distinct\": " << (graph_batch_prompt_distinct ? "true" : "false")
              << ", \"cached_batch_prompt_distinct\": " << (cached_batch_prompt_distinct ? "true" : "false")
              << ", \"cached_graph_batch_prompt_distinct\": " << (cached_graph_batch_prompt_distinct ? "true" : "false")
              << "},\n"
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
              << ", \"planned_nodes\": " << (zone_plan.est_nodes * (size_t) kShapeCycle)
              << ", \"planned_chunks\": " << (zone_plan.chunks.n_chunks * kShapeCycle)
              << ", \"captured_nodes\": " << captured_nodes
              << ", \"nodes_within_cap\": " << (nodes_within_cap ? "true" : "false")
              << ", \"node_guard_ok\": " << (nodes_within_cap ? "true" : "false")
              << ", \"graph_nodes_query_ok\": " << (captured_nodes > 0 ? "true" : "false")
              << ", \"graph_instantiate_ok\": " << (instantiate_ok ? "true" : "false")
              << ", \"pointer_stability_verified\": " << (ptr_ok ? "true" : "false")
              << ", \"scheduled_blobs_ok\": " << (scheduled_ok ? "true" : "false")
              << ", \"eager_vs_replay_bitwise\": " << (graph_parity_ok ? "true" : "false")
              << ", \"replay_repeat_bitwise\": " << (replay_repeat_ok ? "true" : "false")
              << ", \"eager_repeat_bitwise\": " << (eager_repeat_bitwise ? "true" : "false")
              << ", \"replay_repeats\": " << sel.replay_repeats
              << ", \"multi_repeat_parity\": " << (graph_multi_repeat_ok ? "true" : "false")
              << ", \"multi_repeat_rounds\": " << graph_multi_repeat_rounds
              << ", \"elapsed_s\": " << (capture_s + replay_s)
              << ", \"capture_zone\": {\"host_ops_inside_capture\": " << base_req.host_ops_inside_capture
              << ", \"capture_ops_refused_all\": " << (capture_ops_refused_all ? "true" : "false")
              << ", \"capture_safe\": " << (zone_plan.capture_safe ? "true" : "false") << "}"
              << ", \"hooks\": {\"eager_dequant_calls\": " << eager_dequant_calls
              << ", \"eager_gemm_calls\": " << eager_gemm_calls
              << ", \"capture_dequant_calls\": " << capture_dequant_calls
              << ", \"capture_gemm_calls\": " << capture_gemm_calls
              << ", \"replay_dequant_calls\": " << replay_dequant_calls
              << ", \"replay_gemm_calls\": " << replay_gemm_calls
              << ", \"rehash_capture_dequant_calls\": " << rehash_capture_dequant_calls
              << ", \"rehash_capture_gemm_calls\": " << rehash_capture_gemm_calls
              << ", \"rehash_replay_dequant_calls\": " << rehash_replay_dequant_calls
              << ", \"rehash_replay_gemm_calls\": " << rehash_replay_gemm_calls << "}"
              << ", \"shape_cache\": {\"ok\": " << ((rehash_parity_ok && shape_cache_guard_selfcheck && shape_cycle_order_ok && egen1.misses == kPromptCount && egen2.misses == kPromptCount) ? "true" : "false")
              << ", \"generations\": 2, \"generation\": " << eager_generation
              << ", \"rehash_count\": " << eager_rehash_count
              << ", \"shape_lengths\": [256, 384, 512, 768], \"shape_count\": " << kPromptCount
              << ", \"shape_cycle_order_ok\": " << (shape_cycle_order_ok ? "true" : "false")
              << ", \"stale_shape_cache_refused\": " << (shape_cache_guard_selfcheck ? "true" : "false")
              << ", \"cache_misses_gen1\": " << egen1.misses
              << ", \"cache_hits_gen1\": " << egen1.hits
              << ", \"cache_misses_gen2\": " << egen2.misses
              << ", \"cache_hits_gen2\": " << egen2.hits
              << ", \"rehash_parity_ok\": " << (rehash_parity_ok ? "true" : "false")
              << ", \"gen1_vs_gen2_bitwise\": " << (gen1_vs_gen2_bitwise ? "true" : "false")
              << ", \"gen1_vs_eager_bitwise\": " << (graph_parity_ok ? "true" : "false")
              << ", \"gen2_vs_eager_bitwise\": " << (gen2_run_ok ? "true" : "false")
              << ", \"rehash_multi_repeat_parity\": " << (graph_multi2 ? "true" : "false")
              << ", \"rehash_multi_repeat_rounds\": " << graph_rounds2
              << ", \"planned_nodes_per_shape\": [";
            for (int64_t s = 0; s < kShapeCycle; ++s)
                r << (s ? ", " : "") << ((kDequantNodes + kGemmNodes) * M);
            r << "], \"captured_nodes_per_shape\": [";
            for (size_t s = 0; s < egen1.nodes.size(); ++s) r << (s ? ", " : "") << egen1.nodes[s];
            r << "], \"node_guard_ok_per_shape\": [";
            for (size_t s = 0; s < egen1.guard.size(); ++s) r << (s ? ", " : "") << (egen1.guard[s] ? "true" : "false");
            r << "], \"instantiate_ok_per_shape\": [";
            for (size_t s = 0; s < egen1.inst.size(); ++s) r << (s ? ", " : "") << (egen1.inst[s] ? "true" : "false");
            r << "], \"pointer_stability_ok_per_shape\": [";
            for (size_t s = 0; s < egen1.ptr.size(); ++s) r << (s ? ", " : "") << (egen1.ptr[s] ? "true" : "false");
            r << "]}},\n"
              << " \"parity\": {\"matrices\": " << M << ", \"prompt_count\": " << P
              << ", \"prompt_lengths\": [256, 384, 512, 768], \"tokens\": " << T_total
              << ", \"total_tokens\": " << T_total
              << ", \"max_rel\": " << replay_max_rel << ", \"tolerance\": 0.02"
              << ", \"finite\": " << (replay_finite ? "true" : "false")
              << ", \"repeat_bitwise\": " << (parity_ok ? "true" : "false")
              << ", \"eager_vs_replay_bitwise\": " << (graph_parity_ok ? "true" : "false")
              << ", \"replay_repeat_bitwise\": " << (replay_repeat_ok ? "true" : "false")
              << ", \"eager_repeat_bitwise\": " << (eager_repeat_bitwise ? "true" : "false")
              << ", \"dequant_once\": " << (capture_dequant_calls == kShapeCycle * (int64_t) M &&
                                            capture_gemm_calls == kShapeCycle * (int64_t) M ? "true" : "false")
              << ", \"dequant_calls_per_matrix_per_pass\": 1, \"gemm_calls_per_matrix_per_pass\": 1},\n"
              << " \"measure\": {\"prompt_lengths\": [256, 384, 512, 768], \"total_prompt_tokens\": "
              << T_total << ", \"prompt_count\": " << P
              << ", \"shape_cycle\": " << kShapeCycle
              << ", \"total_forwards\": " << kTotalForwards
              << ", \"prefill_repeats\": " << sel.prefill_repeats
              << ", \"tokens\": " << (T_total * sel.prefill_repeats)
              << ", \"eager_s\": " << eager_s << ", \"graph_replay_s\": " << graph_replay_s
              << ", \"eager_tok_s\": " << eager_tok_s << ", \"graph_replay_tok_s\": " << graph_replay_tok_s
              << ", \"speedup\": " << speedup << ", \"min_speedup\": " << kMinSpeedup
              << ", \"speedup_ok\": " << (speedup_ok ? "true" : "false")
              << ", \"throughput_ok\": " << (throughput_ok ? "true" : "false")
              << ", \"eager_dequant_calls\": " << measure_eager_dequant_calls
              << ", \"eager_gemm_calls\": " << measure_eager_gemm_calls
              << ", \"graph_replay_dequant_calls\": " << measure_graph_dequant_calls
              << ", \"graph_replay_gemm_calls\": " << measure_graph_gemm_calls << "},\n"
              << " \"cached\": {\"ok\": " << (cached_block_ok ? "true" : "false")
              << ", \"materialize_dequant_calls\": " << cache_materialize_dequant_calls
              << ", \"cache_materialize_ok\": " << (cache_materialize_ok ? "true" : "false")
              << ", \"cache_bytes_total\": " << cached_bytes_total
              << ", \"eager_vs_cached_bitwise\": " << (eager_vs_cached_bitwise ? "true" : "false")
              << ", \"cache_repeat_bitwise\": " << (cache_repeat_bitwise ? "true" : "false")
              << ", \"cached_eager_repeat_bitwise\": " << (cached_eager_repeat_bitwise ? "true" : "false")
              << ", \"cached_max_rel\": " << cached_max_rel
              << ", \"cached_finite\": " << (cached_finite ? "true" : "false")
              << ", \"node_cap\": " << kSafeNodeCap
              << ", \"hang_guard_nodes\": " << kHangGuardNodes
              << ", \"chunk_target\": " << cache_zone_plan.chunk_target
              << ", \"planned_nodes\": " << (cache_zone_plan.est_nodes * (size_t) kShapeCycle)
              << ", \"planned_chunks\": " << (cache_zone_plan.chunks.n_chunks * kShapeCycle)
              << ", \"captured_nodes\": " << captured_cache_nodes
              << ", \"nodes_within_cap\": " << (cache_nodes_within_cap ? "true" : "false")
              << ", \"node_guard_ok\": " << (cache_nodes_within_cap ? "true" : "false")
              << ", \"graph_nodes_query_ok\": " << (captured_cache_nodes > 0 ? "true" : "false")
              << ", \"graph_instantiate_ok\": " << (cache_instantiate_ok ? "true" : "false")
              << ", \"pointer_stability_verified\": " << (cache_ptr_ok ? "true" : "false")
              << ", \"capture_safe\": " << (cache_zone_plan.capture_safe ? "true" : "false")
              << ", \"replay_repeats\": " << sel.replay_repeats
              << ", \"multi_repeat_parity\": " << (cache_multi_repeat_ok ? "true" : "false")
              << ", \"multi_repeat_rounds\": " << cache_multi_repeat_rounds
              << ", \"cached_graph_vs_cached_bitwise\": " << (cache_graph_parity_ok ? "true" : "false")
              << ", \"cached_replay_repeat_bitwise\": " << (cache_replay_repeat_ok ? "true" : "false")
              << ", \"cached_replay_finite\": " << (cache_replay_finite ? "true" : "false")
              << ", \"cached_replay_max_rel\": " << cache_replay_max_rel
              << ", \"elapsed_s\": " << cache_replay_s
              << ", \"hooks\": {\"materialize_dequant_calls\": " << cache_materialize_dequant_calls
              << ", \"cached_eager_dequant_calls\": " << cached_eager_dequant_calls
              << ", \"cached_eager_gemm_calls\": " << cached_eager_gemm_calls
              << ", \"capture_dequant_calls\": " << capture_cached_dequant_calls
              << ", \"capture_gemm_calls\": " << capture_cached_gemm_calls
              << ", \"replay_dequant_calls\": " << cache_replay_dequant_calls
              << ", \"replay_gemm_calls\": " << cache_replay_gemm_calls
              << ", \"rehash_capture_dequant_calls\": " << rehash_capture_cached_dequant_calls
              << ", \"rehash_capture_gemm_calls\": " << rehash_capture_cached_gemm_calls
              << ", \"rehash_replay_dequant_calls\": " << rehash_replay_cached_dequant_calls
              << ", \"rehash_replay_gemm_calls\": " << rehash_replay_cached_gemm_calls << "}"
              << ", \"shape_cache\": {\"ok\": " << ((cgen1_vs_cgen2_bitwise && shape_cache_guard_selfcheck && shape_cycle_order_ok && cgen1.misses == kPromptCount && cgen2.misses == kPromptCount) ? "true" : "false")
              << ", \"generations\": 2, \"generation\": " << cached_generation
              << ", \"rehash_count\": " << cached_rehash_count
              << ", \"shape_lengths\": [256, 384, 512, 768], \"shape_count\": " << kPromptCount
              << ", \"shape_cycle_order_ok\": " << (shape_cycle_order_ok ? "true" : "false")
              << ", \"stale_shape_cache_refused\": " << (shape_cache_guard_selfcheck ? "true" : "false")
              << ", \"cache_misses_gen1\": " << cgen1.misses
              << ", \"cache_hits_gen1\": " << cgen1.hits
              << ", \"cache_misses_gen2\": " << cgen2.misses
              << ", \"cache_hits_gen2\": " << cgen2.hits
              << ", \"rehash_parity_ok\": " << (cgen1_vs_cgen2_bitwise ? "true" : "false")
              << ", \"gen1_vs_gen2_bitwise\": " << (cgen1_vs_cgen2_bitwise ? "true" : "false")
              << ", \"gen1_vs_eager_bitwise\": " << (cache_graph_parity_ok ? "true" : "false")
              << ", \"gen2_vs_eager_bitwise\": " << (cgen2_run_ok ? "true" : "false")
              << ", \"rehash_multi_repeat_parity\": " << (cgraph_multi2 ? "true" : "false")
              << ", \"rehash_multi_repeat_rounds\": " << cgraph_rounds2
              << ", \"planned_nodes_per_shape\": [";
            for (int64_t s = 0; s < kShapeCycle; ++s)
                r << (s ? ", " : "") << (kGemmNodes * M);
            r << "], \"captured_nodes_per_shape\": [";
            for (size_t s = 0; s < cgen1.nodes.size(); ++s) r << (s ? ", " : "") << cgen1.nodes[s];
            r << "], \"node_guard_ok_per_shape\": [";
            for (size_t s = 0; s < cgen1.guard.size(); ++s) r << (s ? ", " : "") << (cgen1.guard[s] ? "true" : "false");
            r << "], \"instantiate_ok_per_shape\": [";
            for (size_t s = 0; s < cgen1.inst.size(); ++s) r << (s ? ", " : "") << (cgen1.inst[s] ? "true" : "false");
            r << "], \"pointer_stability_ok_per_shape\": [";
            for (size_t s = 0; s < cgen1.ptr.size(); ++s) r << (s ? ", " : "") << (cgen1.ptr[s] ? "true" : "false");
            r << "]}, \"measure\": {\"cached_s\": " << cached_s
              << ", \"cached_graph_replay_s\": " << cached_graph_replay_s
              << ", \"cached_tok_s\": " << cached_tok_s
              << ", \"cached_graph_replay_tok_s\": " << cached_graph_replay_tok_s
              << ", \"cached_speedup\": " << cached_speedup
              << ", \"min_speedup\": " << kMinSpeedup
              << ", \"cached_speedup_ok\": " << (cached_speedup_ok ? "true" : "false")
              << ", \"cache_vs_eager\": " << cache_vs_eager
              << ", \"cache_not_slower_ok\": " << (cache_not_slower_ok ? "true" : "false")
              << ", \"cached_throughput_ok\": " << (cached_throughput_ok ? "true" : "false")
              << ", \"cached_dequant_calls\": " << measure_cached_dequant_calls
              << ", \"cached_gemm_calls\": " << measure_cached_gemm_calls
              << ", \"cached_graph_replay_dequant_calls\": " << measure_cached_graph_dequant_calls
              << ", \"cached_graph_replay_gemm_calls\": " << measure_cached_graph_gemm_calls << "}},";
            r << " \"negctls\": {\"ok\": " << (neg_ok ? "true" : "false") << ", \"cases\": [";
            for (size_t i = 0; i < negs.size(); ++i)
                r << (i ? ", " : "") << "{\"name\": \"" << json_escape(negs[i].first) << "\", \"ok\": "
                  << (negs[i].second ? "true" : "false") << "}";
            r << "]}\n}\n";
        }
    }
    std::printf("exl3_lfm3_graph_replay_cached_prefill_perf_r20_probe: ok=%d checks=%d failed=%d matrices=%zu threads=%u "
                "setup_s=%.4f captured_nodes=%zu prompts=%lld eager_replay_bitwise=%d "
                "replay_repeat_bitwise=%d par_rel=%.3g eager_tok_s=%.3f graph_replay_tok_s=%.3f speedup=%.3f cached_tok_s=%.3f "
                "cached_graph_replay_tok_s=%.3f cached_speedup=%.3f cache_vs_eager=%.3f "
                "eager_vs_cached_bitwise=%d cached_graph_bitwise=%d cached_nodes=%zu rehash_parity=%d\n",
                ok ? 1 : 0, g_checks, g_fails, M, pth, setup_s, captured_nodes,
                (long long) P, graph_parity_ok ? 1 : 0, replay_repeat_ok ? 1 : 0, replay_max_rel,
                eager_tok_s, graph_replay_tok_s, speedup, cached_tok_s, cached_graph_replay_tok_s,
                cached_speedup, cache_vs_eager, eager_vs_cached_bitwise ? 1 : 0,
                cache_graph_parity_ok ? 1 : 0, captured_cache_nodes, rehash_parity_ok ? 1 : 0);

    for (auto& kv : eager_cache) {
        if (kv.second.exec) (void) hipGraphExecDestroy(kv.second.exec);
        if (kv.second.graph) (void) hipGraphDestroy(kv.second.graph);
    }
    for (auto& kv : cached_cache) {
        if (kv.second.exec) (void) hipGraphExecDestroy(kv.second.exec);
        if (kv.second.graph) (void) hipGraphDestroy(kv.second.graph);
    }
    for (auto& c : cache16)
        if (c) (void) hipFree(c);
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
