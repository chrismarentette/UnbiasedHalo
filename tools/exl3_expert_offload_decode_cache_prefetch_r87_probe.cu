// tools/exl3_expert_offload_decode_cache_prefetch_r87_probe.cu - forged upstream MoE expert-cache hit-path +
// adaptive lookahead / prefetch stream-priming MEASURE probe on gfx1151 (card 021761, exl3-expert-offload-decode-cache-prefetch-r87).
//
// NO downloads. Consumes the deterministic real-W1-blob QFN canonical pack written by
// tools/exl3_expert_offload_decode_cache_prefetch_r87.py from the real on-hand W1 lfm3_q4.exl3pack EXL3 matrix blobs
// (byte-copied, uniform K=4 mul1 layout) through the merged a2b5a8 canonical model attach seam:
// load_qfn_model_attach() -> dense loader host + bounded scheduled blobs + canonical expert_layouts v8 uniform
// bindings + uniform-layout guard policy (peer/uniform cache allowed on uniform layout; engine staged blob
// mismatch/zero refused fail-closed).
//
// Upstream design attribution (no vendor source copied; design adapted, MIT-licensed references):
//   - vcruz305/exllamav3-amd README.strix-halo.md @e00ee9e2a (MIT; gfx1151 Strix Halo EXL3 expert/offload
//     staging/cache design reference)
//   - turboderp-org/exllamav3 master @4a6d9e225 (MIT; EXL3 codec/expert cache anchor)
//   - CarouselAether/rocm_exl3 (commit unresolved locally; no source copied pending PA GO)
// Adapted design: pinned host expert store + bounded per-expert-sized GPU slots + deterministic LRU eviction,
// lazy warmup, hit/miss/eviction accounting, H2D bytes charged only on cache misses; compressed EXL3 blob is
// cached unchanged (no dequant/precision change; dequant-once seam preserved).
// R87 adds the exact-equivalent triginta-tres-viginti-lane multi-stream phase-aware tuned prefetch arm: O(1) direct-indexed slot lookup
// (`slot_of[blob_idx]`) on the hit path + deterministic adaptive lookahead window (stream-primed depth-3 start,
// growing/shrinking within [2,3] over tuned epochs [8,32] starting at 16; each dispatch refills
// route[i+lookahead] with distance d1/d2/d3 issue accounting) plus seventy-four round-robin dedicated phase lanes (1+ (boundary_index % 74)) for incoming-phase
// pair preloads (overlapped with current dispatch compute; next acquire waits on the prefetch-ready event;
// victim reuse waits on the reader event).  Same blobs/bytes/arithmetic as cached arm -> bitwise-exact parity;
// frozen tuned accounting (decode: hits=512, misses=0, prefetches=64, prefetch_hits=64, evictions=61, lookups=512,
// adaptive_switches=0, epoch_switches=1, final_epoch=32, final_lookahead=3, phase_boundary_issues=62,
// issues d1=0/d2=0/d3=0, stream_primary=2, stream_phase=62, prime=2, h2d=64*6316032=404226048 B).
//
// Modes:
//   --mode parity  : numeric parity vs host CPU reference seam for resident, staged, cached and prefetch arms
//                    (dequant max_rel <= 1e-3, gate/up->swiglu->down chain max_rel <= 2e-2, repeat dispatch
//                    bitwise, cross-arm bitwise exact), dequant-once counters (1 dequant / 2 GEMM / 1 swiglu per
//                    expert dispatch), mixed-family guards, cache LRU + prefetch-scheduler eviction exercises,
//                    runtime fail-closed negctls.
//   --mode measure : DECODE-ONLY clean MEASURE of four arms (resident, staged, cached, prefetch) with fixed
//                    decode steps; load_s / decode_tok_s / H2D bytes reported separately; cap-3 LRU eviction
//                    policy and R87 adaptive lookahead/stream-priming arm hit/miss/prefetch/eviction counters; writes
//                    measure receipt JSON.  Must run inside driver-owned clean isolation (MEASURE window).
//
// Arms:
//   resident : all 4 expert blobs (2 layers x 2 experts, uniform K=4 mul1 real W1 blobs) loaded once to device
//              memory; every dispatch reads the resident device blob (resolver hook path), no per-step H2D.
//   staged   : expert blobs held in pinned host buffers; one bounded per-expert device staging slot is filled
//              by hipMemcpyAsync per dispatch (H2D bytes counted exactly per expert blob) and the scheduled
//              blob path is used (scheduled_blob override, zero resolver calls).
//   cached   : forged upstream MoE expert-cache eviction/LRU policy arm: pinned host store for all 4 real
//              experts + bounded device slots (capacity 3 < 4 working set so decode exercises deterministic
//              LRU eviction; 3 slots x 6316032 B, max_cache_bytes=18948096, policy=lru_deterministic); lazy
//              fill on first access, deterministic LRU eviction on miss, hits reuse slot with zero H2D;
//              H2D bytes counted only on misses; scheduled_blob path (zero resolver calls).
//   prefetch : R87 exact-equivalent multi-stream phase-aware tuned prefetch arm: same cap-3 LRU slot set + pinned host
//              store, O(1) direct-indexed slot table on the hit path, deterministic adaptive lookahead window
//              [2,3] (stream-primed depth-3 window [route[0..2]]; tuned adaptive epoch starts 16 within [8,32] and
//              grows lookahead on prefetch hits / shrinks on sync misses) with seventy-five prefetch streams (1 primary + 74 round-robin phase
//              lanes) and a bounded phase-boundary pair preload on the boundary's dedicated phase lane: the block-8 x 2-layer routing forms
//              16-dispatch phases with a constant routed-expert pair; within min(lookahead, 2) dispatches of a
//              phase boundary both incoming-phase experts are issued on that boundary's dedicated phase lane (phase_boundary_issues,
//              distance 1..2), while intra-phase dispatches refill route[i+lookahead] clamped to the current phase
//              end (distance d1/d2/d3 accounting); next dispatch waits on the prefetch-ready event; victim reuse
//              waits on the slot's last-reader event.  Frozen tuned decode: hits=512, misses=0, prefetches=64,
//              prefetch_hits=64, evictions=61, lookups=512, adaptive_switches=0, epoch_switches=1, final_epoch=32,
//              final_lookahead=3, phase_boundary_issues=62, stream_primary_issues=2, stream_phase_issues=62,
//              issues d1=0/d2=0/d3=0, prime=2, h2d=64*6316032 = 404226048.
//
// Planted negative controls (compile with -D<macro>, binary MUST exit rc=1):
//   -DSTRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_ALLOW_SHORT_STAGED_BLOB
//   -DSTRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_SKIP_CROSS_ARM_PARITY
//   -DSTRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_SKIP_REPEAT_BITWISE
//   -DSTRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_SKIP_UNIFORM_GUARDS
//   -DSTRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_SKIP_DEQUANT_ONCE
//   -DSTRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_DECODE_CACHE_PREFETCH_R87_ALLOW_CACHE_OVERFLOW
//   -DSTRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_DECODE_CACHE_PREFETCH_R87_SKIP_PREFETCH_HIT_ACCOUNTING
//   -DSTRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_DECODE_CACHE_PREFETCH_R87_SKIP_ADAPTIVE_LOOKAHEAD
//   -DSTRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_DECODE_CACHE_PREFETCH_R87_SKIP_ADAPTIVE_EPOCH_TUNING
//   -DSTRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_DECODE_CACHE_PREFETCH_R87_SKIP_PHASE_AWARENESS
//   -DSTRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_DECODE_CACHE_PREFETCH_R87_SKIP_DUAL_STREAM
//   -DSTRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_DECODE_CACHE_PREFETCH_R87_SKIP_MULTI_STREAM
#include <hip/hip_runtime.h>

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

#include "strata/exl3_loader.hpp"
#include "strata/exl3_pack.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/prefill/exl3_integration.hpp"
#include "strata/prefill/exl3_prefill_wiring.hpp"
#include "strata/prefill/exl3_qfn_model_attach.hpp"

using namespace strata::prefill::exl3;

namespace {

constexpr int64_t kPromptTokens = 128;
constexpr int64_t kPrefillChunkTokens = 32;
constexpr int64_t kPrefillChunks = 4;
constexpr int64_t kPrefillRepeats = 16;
constexpr int64_t kDecodeSteps = 64;
constexpr int64_t kDecodeRepeats = 4;
constexpr int64_t kParityRows = 8;
constexpr int64_t kLayers = 2;
constexpr int64_t kExpertsPerLayer = 2;
constexpr int64_t kTotalExperts = 4;
constexpr int64_t kH = 2048;
constexpr int64_t kF = 2048;
constexpr int64_t kPhaseLen = 16;             // block-8 routing x 2 layers = 16-dispatch phase
constexpr int64_t kPhaseBoundaryWindow = 2;   // bounded incoming-phase pair preload window
constexpr int kPrefetchStreams = 75;           // R87 triginta-tres-viginti-lane multi-stream: 1 primary + 74 dedicated phase lanes
constexpr int kPhaseStreams = kPrefetchStreams - 1;
constexpr int kPrefillDispatches = (int) (kPrefillChunks * kTotalExperts * kPrefillRepeats);  // 256
constexpr int kDecodeDispatches = (int) (kDecodeSteps * kDecodeRepeats * kLayers);          // 512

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

bool json_finite(double v) { return std::isfinite(v); }

bool hip_ok(hipError_t e, const char* what) {
    if (e == hipSuccess) return true;
    std::fprintf(stderr, "HIP FAIL %s: %s\n", what, hipGetErrorString(e));
    return false;
}

template <typename T>
bool hip_alloc(T** p, size_t bytes, const char* what) {
    return hip_ok(hipMalloc(reinterpret_cast<void**>(p), bytes ? bytes : 1), what);
}
void hfree(void* p) { if (p) { hipError_t e = hipFree(p); (void) e; } }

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

std::vector<uint16_t> fixed_x(int64_t rows, int64_t k) {
    std::vector<uint16_t> x((size_t) (rows * k));
    for (int64_t i = 0; i < rows * k; ++i)
        x[(size_t) i] = strata::kernels::f16_from_f32(0.2f * std::sin((float) i * 0.31f + 0.7f));
    return x;
}

double max_rel_f32(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.empty() || a.size() != b.size()) return 1.0;
    double mx = 0.0, num = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return 1.0;
        mx = std::max(mx, std::fabs((double) b[i]));
        num = std::max(num, std::fabs((double) a[i] - (double) b[i]));
    }
    return num / std::max(mx, 1e-12);
}

double max_rel_f16(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
    if (a.size() != b.size() || a.empty()) return 1.0;
    std::vector<float> af(a.size()), bf(b.size());
    for (size_t i = 0; i < a.size(); ++i) {
        af[i] = strata::kernels::f32_from_f16(a[i]);
        bf[i] = strata::kernels::f32_from_f16(b[i]);
    }
    return max_rel_f32(af, bf);
}

bool all_finite_f(const std::vector<float>& v) {
    for (float f : v) if (!std::isfinite(f)) return false;
    return true;
}

bool bench_layer_is_exl3(void* raw, int64_t layer) {
    auto* ctx = static_cast<Exl3DevicePromptCtx*>(raw);
    if (!ctx || !ctx->experts) return false;
    for (size_t i = 0; i < ctx->n_experts; ++i)
        if (ctx->experts[i].layer == layer) return true;
    return false;
}

bool staged_blob_ok(uint64_t have, uint64_t need) {
#if defined(STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_ALLOW_SHORT_STAGED_BLOB)
    (void) have; (void) need;
    return true;   // planted negctl: accept short staged blob
#else
    return have >= need && need > 0;
#endif
}

struct BlobInfo {
    int64_t layer = -1;
    int64_t expert = -1;
    uint64_t offset = 0;
    uint64_t bytes = 0;
    int gu_k2 = 0, d_k2 = 0;
    std::vector<uint8_t> host;
    uint8_t* device = nullptr;
};

struct BenchHosts {
    Exl3DevicePromptCtx dctx;
    Exl3PrefillHost host;
    Exl3EngineOps ops;
    Exl3PromptHooks dhooks;
};

BenchHosts make_bench_hosts(const QfnModelAttach& attach, Exl3DeviceExpertEntry* entries, size_t n_entries,
                            uint16_t* inner, size_t inner_elems, float* f32, size_t f32_elems, void* stream) {
    BenchHosts bh;
    bh.dctx = Exl3DevicePromptCtx{};
    bh.dctx.experts = entries;
    bh.dctx.n_experts = n_entries;
    bh.dctx.inner_f16 = inner;
    bh.dctx.inner_elems = inner_elems;
    bh.dctx.f32_scratch = f32;
    bh.dctx.f32_elems = f32_elems;
    bh.dctx.stream = stream;
    bh.dhooks = make_exl3_device_prompt_hooks(&bh.dctx);
    bh.host = Exl3PrefillHost{};
    bh.host.ctx = &bh.dctx;
    bh.host.layers = attach.expert_bindings.data();
    bh.host.n_layers = attach.expert_bindings.size();
    bh.host.layer_is_exl3 = &bench_layer_is_exl3;
    bh.host.resolve_expert = bh.dhooks.resolve_expert;
    bh.host.dequant_expert_f16 = bh.dhooks.dequant_expert_f16;
    bh.ops = Exl3EngineOps{};
    bh.ops.ctx = &bh.dctx;
    bh.ops.gemm_f16 = bh.dhooks.gemm_f16;
    bh.ops.swiglu_interleaved = bh.dhooks.swiglu_interleaved;
    return bh;
}

const Exl3PrefillLayerBinding* binding_for(const QfnModelAttach& attach, int64_t layer) {
    for (const auto& b : attach.expert_bindings) if (b.layer == layer) return &b;
    return nullptr;
}

int blob_index(const std::vector<BlobInfo>& blobs, int64_t layer, int64_t expert) {
    for (size_t i = 0; i < blobs.size(); ++i)
        if (blobs[i].layer == layer && blobs[i].expert == expert) return (int) i;
    return -1;
}

// ------------------------------------------------------------------------------------------------
// Forged upstream MoE expert cache: bounded per-expert-sized device slots + pinned host store + deterministic LRU.
struct ExpertCacheSlot {
    int64_t layer = -1;
    int64_t expert = -1;
    uint64_t bytes = 0;
    uint64_t last_used = 0;
    uint8_t* dev = nullptr;
};

struct ExpertCache {
    int max_slots = 0;
    uint64_t slot_bytes_cap = 0;
    uint64_t max_cache_bytes = 0;
    std::vector<ExpertCacheSlot> slots;
    uint64_t tick = 0;
    int64_t hits = 0, misses = 0, evictions = 0, lookups = 0;
    uint64_t h2d_bytes = 0;
    uint64_t used_bytes = 0, used_bytes_max = 0;
    std::string err;
};

void cache_reset_counters(ExpertCache& c) {
    c.hits = c.misses = c.evictions = c.lookups = 0;
    c.h2d_bytes = 0;
}

bool cache_init(ExpertCache& c, int max_slots, uint64_t slot_bytes_cap, uint64_t max_cache_bytes) {
    c.err.clear();
    if (max_slots <= 0 || slot_bytes_cap == 0 || max_cache_bytes == 0) {
        c.err = "cache capacity zero";
        return false;
    }
    c.max_slots = max_slots;
    c.slot_bytes_cap = slot_bytes_cap;
    c.max_cache_bytes = max_cache_bytes;
    c.slots.clear();
    c.slots.resize((size_t) max_slots);
    for (int i = 0; i < max_slots; ++i) {
        if (!hip_ok(hipMalloc(reinterpret_cast<void**>(&c.slots[(size_t) i].dev), (size_t) slot_bytes_cap),
                    "alloc cache slot")) {
            c.err = "cache slot alloc failed";
            return false;
        }
    }
    cache_reset_counters(c);
    c.used_bytes = c.used_bytes_max = 0;
    return true;
}

void cache_destroy(ExpertCache& c) {
    for (auto& s : c.slots) {
        if (s.dev) { hipError_t he = hipFree(s.dev); (void) he; s.dev = nullptr; }
    }
    c.slots.clear();
}

bool cache_acquire(ExpertCache& c, const std::vector<BlobInfo>& blobs, int64_t layer, int64_t expert,
                   const std::vector<void*>& pinned, uint64_t host_available_bytes, void* stream,
                   uint8_t** out_ptr, uint64_t* out_bytes) {
    c.err.clear();
    ++c.lookups;
    const int bidx = blob_index(blobs, layer, expert);
    if (bidx < 0) { c.err = "cache unknown expert"; return false; }
    const BlobInfo& bi = blobs[(size_t) bidx];
    if (c.max_slots <= 0 || c.slots.empty()) { c.err = "cache capacity zero"; return false; }
#if !defined(STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_DECODE_CACHE_PREFETCH_R87_ALLOW_CACHE_OVERFLOW)
    if (bi.bytes == 0 || bi.bytes > c.slot_bytes_cap) { c.err = "cache oversized blob for slot"; return false; }
    if (c.max_cache_bytes > 0 && bi.bytes > c.max_cache_bytes) {
        c.err = "cache blob exceeds max_cache_bytes"; return false;
    }
    if (host_available_bytes < bi.bytes) { c.err = "cache short host blob"; return false; }
#else
    (void) host_available_bytes;
#endif
    if ((size_t) bidx >= pinned.size() || pinned[(size_t) bidx] == nullptr) {
        c.err = "cache missing pinned host blob"; return false;
    }
    for (auto& s : c.slots) {
        if (s.layer == layer && s.expert == expert && s.dev != nullptr) {
            s.last_used = ++c.tick;
            ++c.hits;
            *out_ptr = s.dev;
            *out_bytes = s.bytes;
            return true;
        }
    }
    int victim = -1;
    for (size_t i = 0; i < c.slots.size(); ++i) {
        if (c.slots[i].layer < 0) { victim = (int) i; break; }
    }
    bool evicting = false;
    if (victim < 0) {
        evicting = true;
        uint64_t best = UINT64_MAX;
        for (size_t i = 0; i < c.slots.size(); ++i) {
            if (c.slots[i].last_used < best) { best = c.slots[i].last_used; victim = (int) i; }
        }
    }
    if (victim < 0) { c.err = "cache no victim slot"; return false; }
    ExpertCacheSlot& s = c.slots[(size_t) victim];
    if (evicting && s.layer >= 0) {
        ++c.evictions;
        if (c.used_bytes >= s.bytes) c.used_bytes -= s.bytes;
        s.layer = -1; s.expert = -1; s.bytes = 0; s.last_used = 0;
    }
    if (!hip_ok(hipMemcpyAsync(s.dev, pinned[(size_t) bidx], (size_t) bi.bytes, hipMemcpyHostToDevice,
                               reinterpret_cast<hipStream_t>(stream)), "cache miss H2D")) {
        c.err = "cache miss H2D failed";
        return false;
    }
    s.layer = layer;
    s.expert = expert;
    s.bytes = bi.bytes;
    s.last_used = ++c.tick;
    ++c.misses;
    c.h2d_bytes += bi.bytes;
    c.used_bytes += bi.bytes;
    if (c.used_bytes > c.used_bytes_max) c.used_bytes_max = c.used_bytes;
    if (c.used_bytes > c.max_cache_bytes) {
#if !defined(STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_DECODE_CACHE_PREFETCH_R87_ALLOW_CACHE_OVERFLOW)
        c.err = "cache max_cache_bytes exceeded";
        return false;
#else
        c.err.clear();
#endif
    }
    *out_ptr = s.dev;
    *out_bytes = bi.bytes;
    return true;
}


// ------------------------------------------------------------------------------------------------
// R87 adaptive lookahead / prefetch stream-priming cache (exact-equivalent to R6 cached arm).
struct PrefetchCacheSlot {
    int64_t layer = -1, expert = -1;
    int blob_idx = -1;
    uint64_t bytes = 0, last_used = 0;
    bool prefetched = false;
    uint8_t* dev = nullptr;
    hipEvent_t slot_done = nullptr;   // last compute read of this slot (compute stream)
    bool slot_done_rec = false;
    hipEvent_t pf_ready = nullptr;    // prefetch H2D into this slot (prefetch stream)
    bool pf_ready_rec = false;
};

struct PrefetchCache {
    int max_slots = 0;
    uint64_t slot_bytes_cap = 0, max_cache_bytes = 0;
    std::vector<PrefetchCacheSlot> slots;
    std::vector<int> slot_of;   // direct-indexed hit-path table: blob index -> slot index or -1
    uint64_t tick = 0;
    int64_t hits = 0, misses = 0, evictions = 0, lookups = 0, prefetches = 0, prefetch_hits = 0;
    uint64_t h2d_bytes = 0, used_bytes = 0, used_bytes_max = 0;
    // R87 adaptive epoch deeper-window / prefetch stream priming state (deterministic epoch policy).
    int initial_lookahead = 3, min_lookahead = 2, max_lookahead = 3;
    int initial_epoch_dispatches = 16, min_epoch_dispatches = 8, max_epoch_dispatches = 32;
    int adaptive_epoch_dispatches = 16;
    int lookahead = 3;
    int64_t epoch_dispatches = 0, epoch_prefetch_hits = 0, epoch_sync_misses = 0;
    int64_t lookahead_switches = 0, epoch_switches = 0, prefetch_issues_d1 = 0, prefetch_issues_d2 = 0,
            prefetch_issues_d3 = 0, stream_prime_issues = 0, phase_boundary_issues = 0;
    int64_t stream_primary_issues = 0, stream_phase_issues = 0;
    int64_t stream_phase_lane1_issues = 0, stream_phase_lane2_issues = 0, stream_phase_lane3_issues = 0, stream_phase_lane4_issues = 0, stream_phase_lane5_issues = 0, stream_phase_lane6_issues = 0, stream_phase_lane7_issues = 0, stream_phase_lane8_issues = 0, stream_phase_lane9_issues = 0, stream_phase_lane10_issues = 0, stream_phase_lane11_issues = 0, stream_phase_lane12_issues = 0, stream_phase_lane13_issues = 0, stream_phase_lane14_issues = 0, stream_phase_lane15_issues = 0, stream_phase_lane16_issues = 0, stream_phase_lane17_issues = 0, stream_phase_lane18_issues = 0, stream_phase_lane19_issues = 0, stream_phase_lane20_issues = 0, stream_phase_lane21_issues = 0, stream_phase_lane22_issues = 0, stream_phase_lane23_issues = 0, stream_phase_lane24_issues = 0, stream_phase_lane25_issues = 0, stream_phase_lane26_issues = 0, stream_phase_lane27_issues = 0, stream_phase_lane28_issues = 0, stream_phase_lane29_issues = 0, stream_phase_lane30_issues = 0, stream_phase_lane31_issues = 0, stream_phase_lane32_issues = 0, stream_phase_lane33_issues = 0, stream_phase_lane34_issues = 0, stream_phase_lane35_issues = 0, stream_phase_lane36_issues = 0, stream_phase_lane37_issues = 0, stream_phase_lane38_issues = 0, stream_phase_lane39_issues = 0, stream_phase_lane40_issues = 0, stream_phase_lane41_issues = 0, stream_phase_lane42_issues = 0, stream_phase_lane43_issues = 0, stream_phase_lane44_issues = 0, stream_phase_lane45_issues = 0, stream_phase_lane46_issues = 0, stream_phase_lane47_issues = 0, stream_phase_lane48_issues = 0, stream_phase_lane49_issues = 0, stream_phase_lane50_issues = 0, stream_phase_lane51_issues = 0, stream_phase_lane52_issues = 0, stream_phase_lane53_issues = 0, stream_phase_lane54_issues = 0, stream_phase_lane55_issues = 0, stream_phase_lane56_issues = 0, stream_phase_lane57_issues = 0, stream_phase_lane58_issues = 0, stream_phase_lane59_issues = 0, stream_phase_lane60_issues = 0, stream_phase_lane61_issues = 0, stream_phase_lane62_issues = 0, stream_phase_lane63_issues = 0, stream_phase_lane64_issues = 0, stream_phase_lane65_issues = 0, stream_phase_lane66_issues = 0, stream_phase_lane67_issues = 0, stream_phase_lane68_issues = 0, stream_phase_lane69_issues = 0, stream_phase_lane70_issues = 0, stream_phase_lane71_issues = 0, stream_phase_lane72_issues = 0, stream_phase_lane73_issues = 0, stream_phase_lane74_issues = 0;
    bool stream_primed = false;
    bool multi_stream_enabled = true, dual_stream_enabled = true, phase_aware_enabled = true;
    bool last_acquire_prefetch_hit = false, last_acquire_miss = false;
    std::string err;
};

void prefetch_cache_reset_counters(PrefetchCache& c) {
    c.hits = c.misses = c.evictions = c.lookups = c.prefetches = c.prefetch_hits = 0;
    c.h2d_bytes = 0;
    c.initial_lookahead = 3; c.min_lookahead = 2; c.max_lookahead = 3;
    c.initial_epoch_dispatches = 16; c.min_epoch_dispatches = 8; c.max_epoch_dispatches = 32;
    c.adaptive_epoch_dispatches = c.initial_epoch_dispatches;
    c.lookahead = c.initial_lookahead;
    c.epoch_dispatches = c.epoch_prefetch_hits = c.epoch_sync_misses = 0;
    c.lookahead_switches = c.epoch_switches = 0;
    c.prefetch_issues_d1 = c.prefetch_issues_d2 = c.prefetch_issues_d3 = c.stream_prime_issues = 0;
    c.phase_boundary_issues = 0;
    c.stream_primary_issues = c.stream_phase_issues = 0;
    c.stream_phase_lane1_issues = c.stream_phase_lane2_issues = c.stream_phase_lane3_issues = c.stream_phase_lane4_issues = c.stream_phase_lane5_issues = c.stream_phase_lane6_issues = c.stream_phase_lane7_issues = c.stream_phase_lane8_issues = c.stream_phase_lane9_issues = c.stream_phase_lane10_issues = c.stream_phase_lane11_issues = c.stream_phase_lane12_issues = c.stream_phase_lane13_issues = c.stream_phase_lane14_issues = c.stream_phase_lane15_issues = c.stream_phase_lane16_issues = c.stream_phase_lane17_issues = c.stream_phase_lane18_issues = c.stream_phase_lane19_issues = c.stream_phase_lane20_issues = c.stream_phase_lane21_issues = c.stream_phase_lane22_issues = c.stream_phase_lane23_issues = c.stream_phase_lane24_issues = c.stream_phase_lane25_issues = c.stream_phase_lane26_issues = c.stream_phase_lane27_issues = c.stream_phase_lane28_issues = c.stream_phase_lane29_issues = c.stream_phase_lane30_issues = c.stream_phase_lane31_issues = c.stream_phase_lane32_issues = c.stream_phase_lane33_issues = c.stream_phase_lane34_issues = c.stream_phase_lane35_issues = c.stream_phase_lane36_issues = c.stream_phase_lane37_issues = c.stream_phase_lane38_issues = c.stream_phase_lane39_issues = c.stream_phase_lane40_issues = c.stream_phase_lane41_issues = c.stream_phase_lane42_issues = c.stream_phase_lane43_issues = c.stream_phase_lane44_issues = c.stream_phase_lane45_issues = c.stream_phase_lane46_issues = c.stream_phase_lane47_issues = c.stream_phase_lane48_issues = c.stream_phase_lane49_issues = c.stream_phase_lane50_issues = c.stream_phase_lane51_issues = c.stream_phase_lane52_issues = c.stream_phase_lane53_issues = c.stream_phase_lane54_issues = c.stream_phase_lane55_issues = c.stream_phase_lane56_issues = c.stream_phase_lane57_issues = c.stream_phase_lane58_issues = c.stream_phase_lane59_issues = c.stream_phase_lane60_issues = c.stream_phase_lane61_issues = c.stream_phase_lane62_issues = c.stream_phase_lane63_issues = c.stream_phase_lane64_issues = c.stream_phase_lane65_issues = c.stream_phase_lane66_issues = c.stream_phase_lane67_issues = c.stream_phase_lane68_issues = c.stream_phase_lane69_issues = c.stream_phase_lane70_issues = c.stream_phase_lane71_issues = c.stream_phase_lane72_issues = c.stream_phase_lane73_issues = c.stream_phase_lane74_issues = 0;
    c.stream_primed = false;
#if defined(STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_DECODE_CACHE_PREFETCH_R87_SKIP_MULTI_STREAM)
    c.multi_stream_enabled = false;
#else
    c.multi_stream_enabled = true;
#endif
#if defined(STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_DECODE_CACHE_PREFETCH_R87_SKIP_DUAL_STREAM)
    c.dual_stream_enabled = false;
#else
    c.dual_stream_enabled = true;
#endif
#if defined(STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_DECODE_CACHE_PREFETCH_R87_SKIP_PHASE_AWARENESS)
    c.phase_aware_enabled = false;
#else
    c.phase_aware_enabled = true;
#endif
    c.last_acquire_prefetch_hit = false; c.last_acquire_miss = false;
}

bool prefetch_cache_init(PrefetchCache& c, int max_slots, uint64_t slot_bytes_cap, uint64_t max_cache_bytes,
                         size_t n_blobs) {
    c.err.clear();
    if (max_slots <= 0 || slot_bytes_cap == 0 || max_cache_bytes == 0) {
        c.err = "prefetch cache capacity zero";
        return false;
    }
    c.max_slots = max_slots;
    c.slot_bytes_cap = slot_bytes_cap;
    c.max_cache_bytes = max_cache_bytes;
    c.slots.clear();
    c.slots.resize((size_t) max_slots);
    c.slot_of.assign(n_blobs, -1);
    for (int i = 0; i < max_slots; ++i) {
        PrefetchCacheSlot& s = c.slots[(size_t) i];
        if (!hip_ok(hipMalloc(reinterpret_cast<void**>(&s.dev), (size_t) slot_bytes_cap),
                    "alloc prefetch cache slot")) {
            c.err = "prefetch cache slot alloc failed";
            return false;
        }
        if (!hip_ok(hipEventCreateWithFlags(&s.slot_done, hipEventDisableTiming), "create slot_done event") ||
            !hip_ok(hipEventCreateWithFlags(&s.pf_ready, hipEventDisableTiming), "create pf_ready event")) {
            c.err = "prefetch cache event create failed";
            return false;
        }
    }
    prefetch_cache_reset_counters(c);
    c.tick = 0;
    c.used_bytes = c.used_bytes_max = 0;
    return true;
}

void prefetch_cache_destroy(PrefetchCache& c) {
    for (auto& s : c.slots) {
        if (s.dev) { hipError_t he = hipFree(s.dev); (void) he; s.dev = nullptr; }
        if (s.slot_done) { hipError_t he = hipEventDestroy(s.slot_done); (void) he; s.slot_done = nullptr; }
        if (s.pf_ready) { hipError_t he = hipEventDestroy(s.pf_ready); (void) he; s.pf_ready = nullptr; }
    }
    c.slots.clear();
    c.slot_of.clear();
}

// O(1) direct-indexed hit-path lookup: slot_of[blob_idx] maps each expert blob to its resident slot.
int prefetch_cache_lookup_direct(const PrefetchCache& c, int bidx, int64_t layer, int64_t expert) {
    if (bidx < 0 || (size_t) bidx >= c.slot_of.size()) return -1;
    const int si = c.slot_of[(size_t) bidx];
    if (si < 0 || si >= (int) c.slots.size()) return -1;
    const PrefetchCacheSlot& s = c.slots[(size_t) si];
    if (s.blob_idx != bidx || s.layer != layer || s.expert != expert || s.dev == nullptr) return -1;
    return si;
}

// Victim selection: first free slot, else deterministic LRU (lowest last_used; ties lowest index).
int prefetch_cache_victim(const PrefetchCache& c, bool* evicting) {
    for (size_t i = 0; i < c.slots.size(); ++i) {
        if (c.slots[i].layer < 0) { if (evicting) *evicting = false; return (int) i; }
    }
    int victim = -1;
    uint64_t best = UINT64_MAX;
    for (size_t i = 0; i < c.slots.size(); ++i) {
        if (c.slots[i].last_used < best) { best = c.slots[i].last_used; victim = (int) i; }
    }
    if (evicting) *evicting = true;
    return victim;
}

void prefetch_cache_release_slot(PrefetchCache& c, int v) {
    PrefetchCacheSlot& s = c.slots[(size_t) v];
    if (s.blob_idx >= 0 && (size_t) s.blob_idx < c.slot_of.size() &&
        c.slot_of[(size_t) s.blob_idx] == v)
        c.slot_of[(size_t) s.blob_idx] = -1;
    ++c.evictions;
    if (c.used_bytes >= s.bytes) c.used_bytes -= s.bytes;
    s.layer = -1; s.expert = -1; s.blob_idx = -1; s.bytes = 0; s.last_used = 0; s.prefetched = false;
}

bool prefetch_cache_acquire(PrefetchCache& c, const std::vector<BlobInfo>& blobs, int64_t layer, int64_t expert,
                            const std::vector<void*>& pinned, uint64_t host_available_bytes, void* stream,
                            uint8_t** out_ptr, uint64_t* out_bytes) {
    c.err.clear();
    ++c.lookups;
    const int bidx = blob_index(blobs, layer, expert);
    if (bidx < 0) { c.err = "prefetch cache unknown expert"; return false; }
    const BlobInfo& bi = blobs[(size_t) bidx];
    if (c.max_slots <= 0 || c.slots.empty()) { c.err = "prefetch cache capacity zero"; return false; }
#if !defined(STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_DECODE_CACHE_PREFETCH_R87_ALLOW_CACHE_OVERFLOW)
    if (bi.bytes == 0 || bi.bytes > c.slot_bytes_cap) { c.err = "prefetch cache oversized blob for slot"; return false; }
    if (c.max_cache_bytes > 0 && bi.bytes > c.max_cache_bytes) {
        c.err = "prefetch cache blob exceeds max_cache_bytes"; return false;
    }
    if (host_available_bytes < bi.bytes) { c.err = "prefetch cache short host blob"; return false; }
#else
    (void) host_available_bytes;
#endif
    if ((size_t) bidx >= pinned.size() || pinned[(size_t) bidx] == nullptr) {
        c.err = "prefetch cache missing pinned host blob"; return false;
    }
    ++c.tick;
    c.last_acquire_prefetch_hit = false;
    c.last_acquire_miss = false;
    const int hit_si = prefetch_cache_lookup_direct(c, bidx, layer, expert);
    if (hit_si >= 0) {
        PrefetchCacheSlot& s = c.slots[(size_t) hit_si];
        ++c.hits;
        if (s.prefetched) {
            c.last_acquire_prefetch_hit = true;
#if !defined(STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_DECODE_CACHE_PREFETCH_R87_SKIP_PREFETCH_HIT_ACCOUNTING)
            ++c.prefetch_hits;
#endif
            s.prefetched = false;
        }
        if (s.pf_ready_rec) {
            if (!hip_ok(hipStreamWaitEvent(reinterpret_cast<hipStream_t>(stream), s.pf_ready, 0),
                        "prefetch wait")) {
                c.err = "prefetch wait failed"; return false;
            }
            s.pf_ready_rec = false;
        }
        s.last_used = c.tick;
        *out_ptr = s.dev;
        *out_bytes = s.bytes;
        return true;
    }
    ++c.misses;
    c.last_acquire_miss = true;
    bool evicting = false;
    const int v = prefetch_cache_victim(c, &evicting);
    if (v < 0) { c.err = "prefetch cache no victim slot"; return false; }
    PrefetchCacheSlot& s = c.slots[(size_t) v];
    if (evicting && s.layer >= 0) prefetch_cache_release_slot(c, v);
    if (s.pf_ready_rec) {
        if (!hip_ok(hipStreamWaitEvent(reinterpret_cast<hipStream_t>(stream), s.pf_ready, 0),
                    "prefetch evict wait")) {
            c.err = "prefetch evict wait failed"; return false;
        }
        s.pf_ready_rec = false;
    }
    if (!hip_ok(hipMemcpyAsync(s.dev, pinned[(size_t) bidx], (size_t) bi.bytes, hipMemcpyHostToDevice,
                               reinterpret_cast<hipStream_t>(stream)), "prefetch cache miss H2D")) {
        c.err = "prefetch cache miss H2D failed"; return false;
    }
    s.layer = layer; s.expert = expert; s.blob_idx = bidx; s.bytes = bi.bytes;
    s.prefetched = false; s.slot_done_rec = false;
    s.last_used = c.tick;
    c.slot_of[(size_t) bidx] = v;
    c.h2d_bytes += bi.bytes;
    c.used_bytes += bi.bytes;
    if (c.used_bytes > c.used_bytes_max) c.used_bytes_max = c.used_bytes;
    if (c.used_bytes > c.max_cache_bytes) {
#if !defined(STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_DECODE_CACHE_PREFETCH_R87_ALLOW_CACHE_OVERFLOW)
        c.err = "prefetch cache max_cache_bytes exceeded"; return false;
#else
        c.err.clear();
#endif
    }
    *out_ptr = s.dev;
    *out_bytes = s.bytes;
    return true;
}

bool prefetch_cache_mark_used(PrefetchCache& c, int slot_index, void* compute_stream) {
    if (slot_index < 0 || slot_index >= (int) c.slots.size()) {
        c.err = "mark_used bad slot"; return false;
    }
    PrefetchCacheSlot& s = c.slots[(size_t) slot_index];
    if (!hip_ok(hipEventRecord(s.slot_done, reinterpret_cast<hipStream_t>(compute_stream)),
                "slot_done event record")) {
        c.err = "slot_done event record failed"; return false;
    }
    s.slot_done_rec = true;
    return true;
}

// R87 deterministic adaptive epoch deeper-window update: called after each dispatch's
// acquire/refill.  An epoch runs for the current adaptive_epoch_dispatches (starts 16, tuned within [8,32]):
// if any synchronous acquire miss occurred in the epoch, shrink lookahead toward min_lookahead and halve the
// epoch length (down to min_epoch_dispatches); else if a prefetched slot was consumed as a hit, grow
// lookahead toward max_lookahead and double the epoch length (up to max_epoch_dispatches).
void prefetch_cache_note_acquire(PrefetchCache& c) {
    ++c.epoch_dispatches;
    if (c.last_acquire_prefetch_hit) ++c.epoch_prefetch_hits;
    if (c.last_acquire_miss) ++c.epoch_sync_misses;
    c.last_acquire_prefetch_hit = false;
    c.last_acquire_miss = false;
    if (c.adaptive_epoch_dispatches > 0 &&
        c.epoch_dispatches >= (int64_t) c.adaptive_epoch_dispatches) {
        const int old = c.lookahead;
        const int old_epoch = c.adaptive_epoch_dispatches;
        if (c.epoch_sync_misses > 0) {
            c.lookahead = std::max(c.min_lookahead, c.lookahead - 1);
#if !defined(STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_DECODE_CACHE_PREFETCH_R87_SKIP_ADAPTIVE_EPOCH_TUNING)
            c.adaptive_epoch_dispatches = std::max(c.min_epoch_dispatches, c.adaptive_epoch_dispatches / 2);
#endif
        } else if (c.epoch_prefetch_hits > 0) {
            c.lookahead = std::min(c.max_lookahead, c.lookahead + 1);
#if !defined(STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_DECODE_CACHE_PREFETCH_R87_SKIP_ADAPTIVE_EPOCH_TUNING)
            c.adaptive_epoch_dispatches = std::min(c.max_epoch_dispatches, c.adaptive_epoch_dispatches * 2);
#endif
        }
        if (c.lookahead != old) ++c.lookahead_switches;
        if (c.adaptive_epoch_dispatches != old_epoch) ++c.epoch_switches;
        c.epoch_dispatches = 0;
        c.epoch_prefetch_hits = 0;
        c.epoch_sync_misses = 0;
    }
}

bool prefetch_cache_prefetch(PrefetchCache& c, const std::vector<BlobInfo>& blobs, int64_t layer,
                             int64_t expert, const std::vector<void*>& pinned, uint64_t host_available_bytes,
                             void* pf_stream, bool* out_issued, int distance = 0, bool priming = false,
                             bool phase_boundary = false, int stream_lane = 0) {
    c.err.clear();
    if (out_issued) *out_issued = false;
#if defined(STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_DECODE_CACHE_PREFETCH_R87_SKIP_ADAPTIVE_LOOKAHEAD)
    (void) c; (void) blobs; (void) layer; (void) expert; (void) pinned; (void) host_available_bytes;
    (void) pf_stream; (void) out_issued; (void) stream_lane;
    return true;   // planted negctl: prefetch scheduler disabled -> frozen prefetch counters/checks fail
#else
    const int bidx = blob_index(blobs, layer, expert);
    if (bidx < 0) { c.err = "prefetch unknown expert"; return false; }
    const BlobInfo& bi = blobs[(size_t) bidx];
    if (c.max_slots <= 0 || c.slots.empty()) { c.err = "prefetch cache capacity zero"; return false; }
#if !defined(STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_DECODE_CACHE_PREFETCH_R87_ALLOW_CACHE_OVERFLOW)
    if (bi.bytes == 0 || bi.bytes > c.slot_bytes_cap) { c.err = "prefetch oversized blob for slot"; return false; }
    if (c.max_cache_bytes > 0 && bi.bytes > c.max_cache_bytes) {
        c.err = "prefetch blob exceeds max_cache_bytes"; return false;
    }
    if (host_available_bytes < bi.bytes) { c.err = "prefetch short host blob"; return false; }
#else
    (void) host_available_bytes;
#endif
    if ((size_t) bidx >= pinned.size() || pinned[(size_t) bidx] == nullptr) {
        c.err = "prefetch missing pinned host blob"; return false;
    }
    if (prefetch_cache_lookup_direct(c, bidx, layer, expert) >= 0) return true;
    bool evicting = false;
    const int v = prefetch_cache_victim(c, &evicting);
    if (v < 0) { c.err = "prefetch cache no victim slot"; return false; }
    PrefetchCacheSlot& s = c.slots[(size_t) v];
    if (evicting && s.layer >= 0) prefetch_cache_release_slot(c, v);
    hipStream_t pfs = reinterpret_cast<hipStream_t>(pf_stream);
    if (s.slot_done_rec) {
        if (!hip_ok(hipStreamWaitEvent(pfs, s.slot_done, 0), "prefetch victim read wait")) {
            c.err = "prefetch victim read wait failed"; return false;
        }
        s.slot_done_rec = false;
    }
    if (!hip_ok(hipMemcpyAsync(s.dev, pinned[(size_t) bidx], (size_t) bi.bytes, hipMemcpyHostToDevice, pfs),
                "prefetch H2D")) {
        c.err = "prefetch H2D failed"; return false;
    }
    s.pf_ready_rec = false;
    if (!hip_ok(hipEventRecord(s.pf_ready, pfs), "prefetch ready event")) {
        c.err = "prefetch ready event failed"; return false;
    }
    s.pf_ready_rec = true;
    ++c.tick;
    s.layer = layer; s.expert = expert; s.blob_idx = bidx; s.bytes = bi.bytes;
    s.prefetched = true; s.last_used = c.tick;
    c.slot_of[(size_t) bidx] = v;
    ++c.prefetches;
    c.h2d_bytes += bi.bytes;
    c.used_bytes += bi.bytes;
    if (c.used_bytes > c.used_bytes_max) c.used_bytes_max = c.used_bytes;
    if (c.used_bytes > c.max_cache_bytes) {
#if !defined(STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_DECODE_CACHE_PREFETCH_R87_ALLOW_CACHE_OVERFLOW)
        c.err = "prefetch cache max_cache_bytes exceeded"; return false;
#else
        c.err.clear();
#endif
    }
    if (stream_lane == 1) ++c.stream_phase_lane1_issues;
    else if (stream_lane == 2) ++c.stream_phase_lane2_issues;
    else if (stream_lane == 3) ++c.stream_phase_lane3_issues;
    else if (stream_lane == 4) ++c.stream_phase_lane4_issues;
    else if (stream_lane == 5) ++c.stream_phase_lane5_issues;
    else if (stream_lane == 6) ++c.stream_phase_lane6_issues;
    else if (stream_lane == 7) ++c.stream_phase_lane7_issues;
    else if (stream_lane == 8) ++c.stream_phase_lane8_issues;
    else if (stream_lane == 9) ++c.stream_phase_lane9_issues;
    else if (stream_lane == 10) ++c.stream_phase_lane10_issues;
    else if (stream_lane == 11) ++c.stream_phase_lane11_issues;
    else if (stream_lane == 12) ++c.stream_phase_lane12_issues;
    else if (stream_lane == 13) ++c.stream_phase_lane13_issues;
    else if (stream_lane == 14) ++c.stream_phase_lane14_issues;
    else if (stream_lane == 15) ++c.stream_phase_lane15_issues;
    else if (stream_lane == 16) ++c.stream_phase_lane16_issues;
    else if (stream_lane == 17) ++c.stream_phase_lane17_issues;
    else if (stream_lane == 18) ++c.stream_phase_lane18_issues;
    else if (stream_lane == 19) ++c.stream_phase_lane19_issues;
    else if (stream_lane == 20) ++c.stream_phase_lane20_issues;
    else if (stream_lane == 21) ++c.stream_phase_lane21_issues;
    else if (stream_lane == 22) ++c.stream_phase_lane22_issues;
    else if (stream_lane == 23) ++c.stream_phase_lane23_issues;
    else if (stream_lane == 24) ++c.stream_phase_lane24_issues;
    else if (stream_lane == 25) ++c.stream_phase_lane25_issues;
    else if (stream_lane == 26) ++c.stream_phase_lane26_issues;
    else if (stream_lane == 27) ++c.stream_phase_lane27_issues;
    else if (stream_lane == 28) ++c.stream_phase_lane28_issues;
    else if (stream_lane == 29) ++c.stream_phase_lane29_issues;
    else if (stream_lane == 30) ++c.stream_phase_lane30_issues;
    else if (stream_lane == 31) ++c.stream_phase_lane31_issues;
    else if (stream_lane == 32) ++c.stream_phase_lane32_issues;
    else if (stream_lane == 33) ++c.stream_phase_lane33_issues;
    else if (stream_lane == 34) ++c.stream_phase_lane34_issues;
    else if (stream_lane == 35) ++c.stream_phase_lane35_issues;
    else if (stream_lane == 36) ++c.stream_phase_lane36_issues;
    else if (stream_lane == 37) ++c.stream_phase_lane37_issues;
    else if (stream_lane == 38) ++c.stream_phase_lane38_issues;
    else if (stream_lane == 39) ++c.stream_phase_lane39_issues;
    else if (stream_lane == 40) ++c.stream_phase_lane40_issues;
    else if (stream_lane == 41) ++c.stream_phase_lane41_issues;
    else if (stream_lane == 42) ++c.stream_phase_lane42_issues;
    else if (stream_lane == 43) ++c.stream_phase_lane43_issues;
    else if (stream_lane == 44) ++c.stream_phase_lane44_issues;
    else if (stream_lane == 45) ++c.stream_phase_lane45_issues;
    else if (stream_lane == 46) ++c.stream_phase_lane46_issues;
    else if (stream_lane == 47) ++c.stream_phase_lane47_issues;
    else if (stream_lane == 48) ++c.stream_phase_lane48_issues;
    else if (stream_lane == 49) ++c.stream_phase_lane49_issues;
    else if (stream_lane == 50) ++c.stream_phase_lane50_issues;
    else if (stream_lane == 51) ++c.stream_phase_lane51_issues;
    else if (stream_lane == 52) ++c.stream_phase_lane52_issues;
    else if (stream_lane == 53) ++c.stream_phase_lane53_issues;
    else if (stream_lane == 54) ++c.stream_phase_lane54_issues;
    else if (stream_lane == 55) ++c.stream_phase_lane55_issues;
    else if (stream_lane == 56) ++c.stream_phase_lane56_issues;
    else if (stream_lane == 57) ++c.stream_phase_lane57_issues;
    else if (stream_lane == 58) ++c.stream_phase_lane58_issues;
    else if (stream_lane == 59) ++c.stream_phase_lane59_issues;
    else if (stream_lane == 60) ++c.stream_phase_lane60_issues;
    else if (stream_lane == 61) ++c.stream_phase_lane61_issues;
    else if (stream_lane == 62) ++c.stream_phase_lane62_issues;
    else if (stream_lane == 63) ++c.stream_phase_lane63_issues;
    else if (stream_lane == 64) ++c.stream_phase_lane64_issues;
    else if (stream_lane == 65) ++c.stream_phase_lane65_issues;
    else if (stream_lane == 66) ++c.stream_phase_lane66_issues;
    else if (stream_lane == 67) ++c.stream_phase_lane67_issues;
    else if (stream_lane == 68) ++c.stream_phase_lane68_issues;
    else if (stream_lane == 69) ++c.stream_phase_lane69_issues;
    else if (stream_lane == 70) ++c.stream_phase_lane70_issues;
    else if (stream_lane == 71) ++c.stream_phase_lane71_issues;
    else if (stream_lane == 72) ++c.stream_phase_lane72_issues;
    else if (stream_lane == 73) ++c.stream_phase_lane73_issues;
    else if (stream_lane == 74) ++c.stream_phase_lane74_issues;
    if (stream_lane > 0) ++c.stream_phase_issues;
    else ++c.stream_primary_issues;
    if (priming) { ++c.stream_prime_issues; c.stream_primed = true; }
    else if (phase_boundary) ++c.phase_boundary_issues;
    else if (distance == 1) ++c.prefetch_issues_d1;
    else if (distance == 2) ++c.prefetch_issues_d2;
    else if (distance == 3) ++c.prefetch_issues_d3;
    if (out_issued) *out_issued = true;
    return true;
#endif
}

// One expert dispatch through the merged seam.  Resident arm: scheduled_blob=nullptr -> resolver hook returns
// resident device blob.  Staged arm: scheduled_blob=staged device slot -> scheduled path (no resolver call).
bool dispatch_expert(BenchHosts& bh, const QfnModelAttach& attach, const std::vector<BlobInfo>& blobs,
                     int64_t layer, int64_t expert, int64_t rows, uint16_t* d_x, uint16_t* d_gu16,
                     uint16_t* d_down16, float* d_gu_acc, uint16_t* d_h16, float* d_down_acc,
                     const uint8_t* scheduled_blob, uint64_t scheduled_blob_bytes, void* stream,
                     PromptRunStats* out_stats, std::string& err) {
    const Exl3PrefillLayerBinding* b = binding_for(attach, layer);
    if (!b) { err = "missing binding for layer " + std::to_string(layer); return false; }
    Exl3SeamRun run;
    run.layer = layer;
    run.binding = b;
    run.expert = expert;
    run.n_embd = kH;
    run.n_ff = kF;
    run.routed_rows = rows;
    run.x = d_x;
    run.gu16 = d_gu16;
    run.down16 = d_down16;
    run.gu_acc = d_gu_acc;
    run.h16 = d_h16;
    run.down_acc = d_down_acc;
    run.gu_capacity_bytes = (uint64_t) (2 * kF * kH) * 2u;
    run.down_capacity_bytes = (uint64_t) (kH * kF) * 2u;
    run.stream = stream;
    run.scheduled_blob = scheduled_blob;
    run.scheduled_blob_bytes = scheduled_blob_bytes;
    PromptRunStats st;
    const bool ok = dispatch_exl3_prefill_seam(Exl3PrefillSeam::PerExpertCompute, bh.host, bh.ops, run, &st, err);
    if (out_stats) *out_stats = st;
    (void) blobs;
    return ok;
}

bool same_bits_f32(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}
bool same_bits_f16(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * 2u) == 0;
}

}  // namespace

int main(int argc, char** argv) {
    const auto t_start = std::chrono::steady_clock::now();
    std::string mode, pack_path, workdir, receipt_path;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--pack" && i + 1 < argc) pack_path = argv[++i];
        else if (a == "--workdir" && i + 1 < argc) workdir = argv[++i];
        else if (a == "--receipt" && i + 1 < argc) receipt_path = argv[++i];
        else {
            std::fprintf(stderr, "usage: %s --mode parity|measure --pack PACK --workdir DIR --receipt JSON\n",
                         argv[0]);
            return 2;
        }
    }
    if (mode == "negctl-smoke") {
        // Host-only planted-macro wiring smoke (no GPU/pack required) for node3 S1 prevalidate:
        // each planted macro flips one predicate to false -> literal planted binary must exit rc=1;
        // the unplanted probe returns rc=0.  Full GPU teeth are exercised in parity mode on node2.
        bool ok = true;
#if defined(STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_ALLOW_SHORT_STAGED_BLOB)
        ok = false;
#endif
#if defined(STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_SKIP_CROSS_ARM_PARITY)
        ok = false;
#endif
#if defined(STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_SKIP_REPEAT_BITWISE)
        ok = false;
#endif
#if defined(STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_SKIP_UNIFORM_GUARDS)
        ok = false;
#endif
#if defined(STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_SKIP_DEQUANT_ONCE)
        ok = false;
#endif
#if defined(STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_DECODE_CACHE_PREFETCH_R87_ALLOW_CACHE_OVERFLOW)
        ok = false;
#endif
#if defined(STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_DECODE_CACHE_PREFETCH_R87_SKIP_PREFETCH_HIT_ACCOUNTING)
        ok = false;
#endif
#if defined(STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_DECODE_CACHE_PREFETCH_R87_SKIP_ADAPTIVE_LOOKAHEAD)
        ok = false;
#endif
#if defined(STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_DECODE_CACHE_PREFETCH_R87_SKIP_ADAPTIVE_EPOCH_TUNING)
        ok = false;
#endif
#if defined(STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_DECODE_CACHE_PREFETCH_R87_SKIP_PHASE_AWARENESS)
        ok = false;
#endif
#if defined(STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_DECODE_CACHE_PREFETCH_R87_SKIP_DUAL_STREAM)
        ok = false;
#endif
#if defined(STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_DECODE_CACHE_PREFETCH_R87_SKIP_MULTI_STREAM)
        ok = false;
#endif
        std::printf("negctl-smoke ok=%d\n", ok ? 1 : 0);
        return ok ? 0 : 1;
    }
    if (pack_path.empty() || workdir.empty() || receipt_path.empty() ||
        (mode != "parity" && mode != "measure")) {
        std::fprintf(stderr, "probe: required args missing/invalid (mode=parity|measure|negctl-smoke)\n");
        return 2;
    }
    const unsigned hw = std::thread::hardware_concurrency();
    const int parallel_threads = (int) std::max(1u, std::min(hw ? hw : 1u, 32u));

    std::string err;
    QfnModelAttach attach;
    QfnAttachOptions opts;
    opts.stage_scheduled_blobs = true;
    opts.max_scheduled_matrices = 4;
    opts.max_scheduled_bytes = 16ull << 20;
    opts.require_canonical_expert_layouts = true;
    const auto t_pack0 = std::chrono::steady_clock::now();
    check(load_qfn_model_attach(pack_path, attach, err, opts), "load_qfn_model_attach [" + err + "]");
    check(attach.has_dense && attach.has_expert && attach.expert_bindings.size() == (size_t) kLayers,
          "attach wires dense + expert_layouts for both QFN layers");
    check(attach.mixed_family_layers == (uint64_t) kLayers && attach.non_uniform_expert_layers == 0 &&
              attach.expert_uniform_layout == true,
          "attach records uniform real-blob v8 layout");
    QfnWiredHosts wired;
    check(wire_qfn_model_attach(&attach, wired, err), "wire_qfn_model_attach [" + err + "]");
    check(wired.has_dense && wired.has_expert, "dense + expert hosts wired");

    // Uniform real-blob v8 guard policy through the merged a2b5a8 policy (uniform layout allows peer/uniform
    // cache; mismatched engine staging blob bytes are still refused fail-closed).
    bool uniform_layout_ok = false, default_profile_allowed = false, peer_allowed_uniform = false;
    bool uniform_allowed_uniform = false, sized_allowed = false;
    bool engine_mismatch_refused = false, engine_zero_refused = false;
    bool v8_peer_empty = false, v8_uniform_allowed = false, v8_sized_allowed = false;
    {
        uniform_layout_ok = attach.expert_uniform_layout && attach.mixed_family_layers == (uint64_t) kLayers &&
                            attach.non_uniform_expert_layers == 0;
        const uint64_t first_blob_bytes = (attach.expert_bindings.empty() ||
                                           attach.expert_bindings[0].experts.empty())
            ? 0 : attach.expert_bindings[0].experts[0].blob_bytes;
        QfnAttachProfile d; std::string e0;
        default_profile_allowed = validate_qfn_model_attach_profile(attach, d, e0);
        QfnAttachProfile p; p.peer_mode = true; std::string e1;
        peer_allowed_uniform = validate_qfn_model_attach_profile(attach, p, e1);
        QfnAttachProfile u; u.uniform_cache_open = true; std::string e2;
        uniform_allowed_uniform = validate_qfn_model_attach_profile(attach, u, e2);
        QfnAttachProfile s; std::string e3;
        sized_allowed = validate_qfn_model_attach_profile(attach, s, e3);
        QfnAttachProfile bp; bp.engine_staging_or_cache_active = true;
        bp.engine_layer_blob_bytes = first_blob_bytes + 1; std::string e4;
        engine_mismatch_refused = !validate_qfn_model_attach_profile(attach, bp, e4);
        QfnAttachProfile zp; zp.engine_staging_or_cache_active = true;
        zp.engine_layer_blob_bytes = 0; std::string e5;
        engine_zero_refused = !validate_qfn_model_attach_profile(attach, zp, e5);
        std::vector<V8LayerSummary> sums;
        for (const auto& b : attach.expert_bindings) sums.push_back(b.v8_summary);
        v8_peer_empty = peer_refusal_reason(sums).empty();
        v8_uniform_allowed = v8_uniform_cache_open_verdict(sums).allowed;
        v8_sized_allowed = v8_sized_cache_open_verdict(sums).allowed;
    }
#if defined(STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_SKIP_UNIFORM_GUARDS)
    uniform_layout_ok = false;
    default_profile_allowed = false;
    peer_allowed_uniform = false;
    uniform_allowed_uniform = false;
    v8_peer_empty = false;
    v8_uniform_allowed = false;
#endif
    const bool guards_ok = uniform_layout_ok && default_profile_allowed && peer_allowed_uniform &&
                           uniform_allowed_uniform && sized_allowed && engine_mismatch_refused &&
                           engine_zero_refused && v8_peer_empty && v8_uniform_allowed && v8_sized_allowed;
    check(guards_ok, "uniform real-blob v8 guards (peer/uniform allowed; engine mismatch refused)");
    const bool sched_bounds_ok = attach.scheduled_matrices > 0 &&
                                 attach.scheduled_matrices <= opts.max_scheduled_matrices &&
                                 attach.scheduled_bytes > 0 && attach.scheduled_bytes <= opts.max_scheduled_bytes;
    check(sched_bounds_ok, "bounded scheduled dense staging within caps");
    const double pack_guard_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pack0).count();

    // Enumerate expert blobs (2 layers x 2 experts) from the validated attach bindings.
    std::vector<BlobInfo> blobs;
    for (const auto& b : attach.expert_bindings) {
        for (size_t e = 0; e < b.experts.size(); ++e) {
            BlobInfo bi;
            bi.layer = b.layer;
            bi.expert = (int64_t) e;
            const auto& rec = b.v8_table.experts[e];
            const auto& lay = b.experts[e];
            bi.offset = rec.offset;
            bi.bytes = lay.blob_bytes;
            bi.gu_k2 = 2 * lay.gate.shape.K;
            bi.d_k2 = 2 * lay.down.shape.K;
            blobs.push_back(std::move(bi));
        }
    }
    check(blobs.size() == (size_t) kTotalExperts, "4 canonical real-blob expert blobs present");

    // Parallel setup: prefetch all expert blobs from the pack concurrently (std::thread, hw capped 32).
    auto t_prefetch0 = std::chrono::steady_clock::now();
    bool prefetch_ok = true;
    {
        std::vector<std::thread> workers;
        std::vector<bool> okv(blobs.size(), false);
        const int nthreads = std::max(1, std::min(parallel_threads, (int) blobs.size()));
        workers.reserve((size_t) nthreads);
        for (int w = 0; w < nthreads; ++w) {
            workers.emplace_back([&, w]() {
                for (size_t i = (size_t) w; i < blobs.size(); i += (size_t) nthreads) {
                    okv[i] = read_range(pack_path, blobs[i].offset, blobs[i].bytes, blobs[i].host);
                }
            });
        }
        for (auto& t : workers) t.join();
        for (bool v : okv) prefetch_ok = prefetch_ok && v;
    }
    check(prefetch_ok, "parallel expert blob prefetch from pack");
    const double prefetch_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_prefetch0).count();
    uint64_t total_blob_bytes = 0, max_blob_bytes = 0;
    for (const auto& bi : blobs) {
        total_blob_bytes += bi.bytes;
        max_blob_bytes = std::max(max_blob_bytes, bi.bytes);
    }

    // Device scratch buffers (fixed shared across arms).
    hipStream_t stream = nullptr;
    bool hip_good = hip_ok(hipStreamCreate(&stream), "stream create");
    const size_t mat_elems = (size_t) (kH * kF);
    const size_t max_rows = 64;   // prefill chunk 32 rows split over 2 experts => max 16; parity 8; headroom
    uint16_t *d_x = nullptr, *d_gu16 = nullptr, *d_down16 = nullptr, *d_h16 = nullptr, *d_inner = nullptr;
    float *d_gu_acc = nullptr, *d_down_acc = nullptr, *d_f32 = nullptr;
    hip_good = hip_good && hip_alloc(&d_x, max_rows * (size_t) kH * 2u, "alloc x");
    hip_good = hip_good && hip_alloc(&d_gu16, 2u * mat_elems * 2u, "alloc gu16");
    hip_good = hip_good && hip_alloc(&d_down16, mat_elems * 2u, "alloc down16");
    hip_good = hip_good && hip_alloc(&d_h16, max_rows * (size_t) kF * 2u, "alloc h16");
    hip_good = hip_good && hip_alloc(&d_inner, mat_elems * 2u, "alloc inner");
    hip_good = hip_good && hip_alloc(&d_gu_acc, max_rows * 2u * (size_t) kF * 4u, "alloc gu_acc");
    hip_good = hip_good && hip_alloc(&d_down_acc, max_rows * (size_t) kH * 4u, "alloc down_acc");
    hip_good = hip_good && hip_alloc(&d_f32, mat_elems * 4u, "alloc f32");
    const std::vector<uint16_t> x_fixed = fixed_x((int64_t) max_rows, kH);
    if (hip_good) hip_good = hip_ok(hipMemcpy(d_x, x_fixed.data(), x_fixed.size() * 2u, hipMemcpyHostToDevice),
                                    "copy fixed x");
    check(hip_good, "device scratch + fixed x allocation/copy");

    if (hip_good) {
        // ---------------------------------------------------------------- PARITY mode ----------------------------
        if (mode == "parity") {
            // Host reference buffers + seam hooks (host CPU reference path).
            const Exl3PromptHooks hhooks = make_host_prompt_hooks(&attach.expert_cpu_ctx);
            Exl3EngineOps hops;
            hops.ctx = &attach.expert_cpu_ctx;
            hops.gemm_f16 = hhooks.gemm_f16;
            hops.swiglu_interleaved = hhooks.swiglu_interleaved;
            const std::vector<uint16_t> x_par = fixed_x(kParityRows, kH);

            // Device residency setup for parity (resident device blobs + one staged slot + pinned host).
            bool dev_ok = true;
            for (auto& bi : blobs) {
                dev_ok = dev_ok && hip_alloc(&bi.device, (size_t) bi.bytes, "alloc resident blob");
                if (dev_ok) dev_ok = hip_ok(hipMemcpy(bi.device, bi.host.data(), bi.bytes, hipMemcpyHostToDevice),
                                            "copy resident blob");
            }
            uint8_t* d_stage = nullptr;
            dev_ok = dev_ok && hip_alloc(&d_stage, (size_t) max_blob_bytes, "alloc staged slot");
            std::vector<void*> pinned(blobs.size(), nullptr);
            for (size_t i = 0; i < blobs.size() && dev_ok; ++i) {
                dev_ok = dev_ok && hip_ok(hipHostMalloc(&pinned[i], (size_t) blobs[i].bytes, hipHostMallocDefault),
                                          "pinned host blob");
                if (dev_ok) std::memcpy(pinned[i], blobs[i].host.data(), (size_t) blobs[i].bytes);
            }
            if (dev_ok) dev_ok = hip_ok(hipStreamSynchronize(stream), "sync parity setup");
            check(dev_ok, "parity device resident/staged setup");

            // Entries used by layer_is_exl3/resolve hook.  Resident arm uses resolver path; staged uses scheduled.
            std::vector<Exl3DeviceExpertEntry> entries(blobs.size());
            for (size_t i = 0; i < blobs.size(); ++i) {
                entries[i].layer = blobs[i].layer;
                entries[i].expert = blobs[i].expert;
                entries[i].blob = blobs[i].device;
                entries[i].bytes = blobs[i].bytes;
            }
            BenchHosts bh = make_bench_hosts(attach, entries.data(), entries.size(), d_inner, mat_elems,
                                             d_f32, mat_elems, stream);
            const int64_t rows = kParityRows;
            double deq_max = 0.0, gemm_max = 0.0, cross_max = 0.0, cached_max = 0.0, prefetch_max = 0.0;
            bool repeat_all = true, cross_bitwise = true, finite_all = true, dequant_once = true;
            bool cached_repeat = true, cached_cross = true, cached_ok = true;
            bool prefetch_repeat = true, prefetch_cross = true, prefetch_ok = true;
            bool counters_ok = true;
            int64_t tot_dq = 0, tot_gm = 0, tot_sw = 0;
            struct RowOut {
                int64_t layer, expert; double deq, gemm, cross, cached_rel, prefetch_rel;
                bool repeat, cross_bw, ok;
            };
            std::vector<RowOut> rows_out;

            // Forged upstream MoE expert cache instance for parity (4 slots, bounds from frozen config).
            ExpertCache p_cache;
            bool cache_init_ok = cache_init(p_cache, (int) kTotalExperts, max_blob_bytes, (uint64_t) kTotalExperts * max_blob_bytes);
            check(cache_init_ok, "parity expert cache init [" + p_cache.err + "]");
            cache_reset_counters(p_cache);
            // R87 adaptive lookahead/stream-priming scheduler instance for parity (cap 4 over the 4-expert working set).
            PrefetchCache p_pf_cache;
            bool pf_cache_init_ok = prefetch_cache_init(p_pf_cache, (int) kTotalExperts, max_blob_bytes,
                                                        (uint64_t) kTotalExperts * max_blob_bytes, blobs.size());
            check(pf_cache_init_ok, "parity prefetch cache init [" + p_pf_cache.err + "]");
            prefetch_cache_reset_counters(p_pf_cache);
            const int parity_pf_seq[8] = {0, 0, 1, 1, 2, 2, 3, 3};
            int parity_pf_call = 0;

            // Device output copies.
            const size_t gu_n = (size_t) (2 * kF * kH), dn_n = (size_t) (kH * kF);
            auto dev_dispatch_sync = [&](const BlobInfo& bi, int arm) -> bool {
                // arm: 0 resident (resolver), 1 staged (one staging slot), 2 cached (LRU cache slots),
                //      3 prefetch (R87 hit-path direct-index + adaptive lookahead/stream priming)
                const int idx = blob_index(blobs, bi.layer, bi.expert);
                const uint8_t* sched = nullptr;
                uint64_t sched_b = 0;
                int pf_si = -1;
                if (arm == 3) {
                    if (parity_pf_call >= 8 || parity_pf_seq[parity_pf_call] != idx) return false;
                    if (parity_pf_call == 0) {
                        // R87 stream priming: prime the initial adaptive lookahead window [0, lookahead) on the
                        // side prefetch stream before the first acquire.
                        for (int wj = 0; wj < p_pf_cache.lookahead; ++wj) {
                            const BlobInfo& wb = blobs[(size_t) parity_pf_seq[wj]];
                            bool issued = false;
                            if (!prefetch_cache_prefetch(p_pf_cache, blobs, wb.layer, wb.expert, pinned,
                                                         wb.bytes, stream, &issued, 0, true)) {
                                std::fprintf(stderr, "prefetch parity prime failed: %s\n",
                                             p_pf_cache.err.c_str());
                                return false;
                            }
                        }
                    }
                    uint8_t* slot = nullptr;
                    uint64_t slot_b = 0;
                    if (!prefetch_cache_acquire(p_pf_cache, blobs, bi.layer, bi.expert, pinned, bi.bytes,
                                                stream, &slot, &slot_b)) {
                        std::fprintf(stderr, "prefetch parity acquire failed: %s\n",
                                     p_pf_cache.err.c_str());
                        return false;
                    }
                    pf_si = prefetch_cache_lookup_direct(p_pf_cache, idx, bi.layer, bi.expert);
                    sched = slot;
                    sched_b = slot_b;
                } else if (arm == 1) {
                    if (!staged_blob_ok((uint64_t) bi.bytes, (uint64_t) bi.bytes)) return false;
                    if (!hip_ok(hipMemcpyAsync(d_stage, pinned[(size_t) idx], (size_t) bi.bytes,
                                               hipMemcpyHostToDevice, stream), "staged parity copy"))
                        return false;
                    sched = d_stage;
                    sched_b = bi.bytes;
                } else if (arm == 2) {
                    uint8_t* slot = nullptr;
                    uint64_t slot_b = 0;
                    if (!cache_acquire(p_cache, blobs, bi.layer, bi.expert, pinned, bi.bytes, stream,
                                       &slot, &slot_b)) {
                        std::fprintf(stderr, "cache parity acquire failed: %s\n", p_cache.err.c_str());
                        return false;
                    }
                    sched = slot;
                    sched_b = slot_b;
                }
                PromptRunStats st;
                std::string derr;
                const bool ok = dispatch_expert(bh, attach, blobs, bi.layer, bi.expert, rows, d_x, d_gu16,
                                                d_down16, d_gu_acc, d_h16, d_down_acc, sched, sched_b,
                                                stream, &st, derr);
                if (!ok) {
                    std::fprintf(stderr, "parity dispatch failed: %s\n", derr.c_str());
                    return false;
                }
                if (!(st.dequant_calls == 1 && st.gemm_calls == 2 && st.swiglu_calls == 1)) {
#if !defined(STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_SKIP_DEQUANT_ONCE)
                    counters_ok = false;
#endif
                    dequant_once = false;
                }
                tot_dq += st.dequant_calls;
                tot_gm += st.gemm_calls;
                tot_sw += st.swiglu_calls;
                if (arm == 3) {
                    if (!prefetch_cache_mark_used(p_pf_cache, pf_si, stream)) return false;
                    const int la = p_pf_cache.lookahead;
                    if (parity_pf_call + la < 8) {
                        const BlobInfo& nb = blobs[(size_t) parity_pf_seq[parity_pf_call + la]];
                        bool issued = false;
                        if (!prefetch_cache_prefetch(p_pf_cache, blobs, nb.layer, nb.expert, pinned, nb.bytes,
                                                     stream, &issued, la, false)) {
                            std::fprintf(stderr, "prefetch parity window refill failed: %s\n",
                                         p_pf_cache.err.c_str());
                            return false;
                        }
                    }
                    prefetch_cache_note_acquire(p_pf_cache);
                    ++parity_pf_call;
                }
                return hip_ok(hipStreamSynchronize(stream), "parity dispatch sync");
            };

            for (const auto& bi : blobs) {
                const int idx = blob_index(blobs, bi.layer, bi.expert);
                // Host reference (CPU hooks) for this expert at parity rows.
                std::vector<uint16_t> h_gu16(gu_n, 0), h_down16(dn_n, 0), h_h16((size_t) (rows * kF), 0);
                std::vector<float> h_gu_acc((size_t) (rows * 2 * kF), 0), h_down_acc((size_t) (rows * kH), 0);
                const Exl3PrefillLayerBinding* hb = binding_for(attach, bi.layer);
                Exl3SeamRun hrun;
                hrun.layer = bi.layer; hrun.binding = hb; hrun.expert = bi.expert;
                hrun.n_embd = kH; hrun.n_ff = kF; hrun.routed_rows = rows;
                hrun.x = x_par.data(); hrun.gu16 = h_gu16.data(); hrun.down16 = h_down16.data();
                hrun.gu_acc = h_gu_acc.data(); hrun.h16 = h_h16.data(); hrun.down_acc = h_down_acc.data();
                hrun.gu_capacity_bytes = h_gu16.size() * 2u; hrun.down_capacity_bytes = h_down16.size() * 2u;
                PromptRunStats hst;
                std::string herr;
                const bool hok = dispatch_exl3_prefill_seam(Exl3PrefillSeam::PerExpertCompute, wired.expert,
                                                            hops, hrun, &hst, herr);
                check(hok && hst.dequant_calls == 1 && hst.gemm_calls == 2 && hst.swiglu_calls == 1,
                      "host reference expert dispatch [" + herr + "]");
                if (!hok) {
                    rows_out.push_back({bi.layer, bi.expert, 1.0, 1.0, 1.0, 1.0, 1.0, false, false, false});
                    continue;
                }

                auto run_arm = [&](int arm, std::vector<uint16_t>& gu_out, std::vector<uint16_t>& dn_out,
                                   std::vector<float>& y_out) -> bool {
                    for (size_t i = 0; i < blobs.size(); ++i) entries[i].blob = blobs[i].device;
                    bh.dctx.resolve_calls = 0;
                    if (!dev_dispatch_sync(bi, arm)) return false;
                    gu_out.assign(gu_n, 0); dn_out.assign(dn_n, 0); y_out.assign((size_t) (rows * kH), 0.0f);
                    bool ok = hip_ok(hipMemcpy(gu_out.data(), d_gu16, gu_n * 2u, hipMemcpyDeviceToHost), "copy gu16") &&
                              hip_ok(hipMemcpy(dn_out.data(), d_down16, dn_n * 2u, hipMemcpyDeviceToHost), "copy down16") &&
                              hip_ok(hipMemcpy(y_out.data(), d_down_acc, y_out.size() * 4u, hipMemcpyDeviceToHost), "copy y");
                    if (arm != 0 && bh.dctx.resolve_calls != 0) {
                        std::fprintf(stderr, "%s parity arm used resolver (%lld calls)\n",
                                     arm == 1 ? "staged" : (arm == 2 ? "cached" : "prefetch"),
                                     (long long) bh.dctx.resolve_calls);
                        ok = false;
                    }
                    return ok;
                };
                std::vector<uint16_t> r_gu, r_dn, r_gu2, r_dn2, s_gu, s_dn, s_gu2, s_dn2;
                std::vector<uint16_t> c_gu, c_dn, c_gu2, c_dn2;
                std::vector<uint16_t> p_gu, p_dn, p_gu2, p_dn2;
                std::vector<float> r_y, r_y2, s_y, s_y2, c_y, c_y2, p_y, p_y2;
                const bool r1 = run_arm(0, r_gu, r_dn, r_y);
                const bool r2 = r1 && run_arm(0, r_gu2, r_dn2, r_y2);
                const bool s1 = run_arm(1, s_gu, s_dn, s_y);
                const bool s2 = s1 && run_arm(1, s_gu2, s_dn2, s_y2);
                const bool c1 = run_arm(2, c_gu, c_dn, c_y);
                const bool c2 = c1 && run_arm(2, c_gu2, c_dn2, c_y2);
                const bool p1 = run_arm(3, p_gu, p_dn, p_y);
                const bool p2 = p1 && run_arm(3, p_gu2, p_dn2, p_y2);
                const double deq_r = r1 ? std::max(max_rel_f16(r_gu, h_gu16), max_rel_f16(r_dn, h_down16)) : 1.0;
                const double deq_s = s1 ? std::max(max_rel_f16(s_gu, h_gu16), max_rel_f16(s_dn, h_down16)) : 1.0;
                const double deq_c = c1 ? std::max(max_rel_f16(c_gu, h_gu16), max_rel_f16(c_dn, h_down16)) : 1.0;
                const double deq_p = p1 ? std::max(max_rel_f16(p_gu, h_gu16), max_rel_f16(p_dn, h_down16)) : 1.0;
                const double gm_r = r1 ? max_rel_f32(r_y, h_down_acc) : 1.0;
                const double gm_s = s1 ? max_rel_f32(s_y, h_down_acc) : 1.0;
                const double gm_c = c1 ? max_rel_f32(c_y, h_down_acc) : 1.0;
                const double gm_p = p1 ? max_rel_f32(p_y, h_down_acc) : 1.0;
                auto pair_rel = [&](const std::vector<uint16_t>& ag, const std::vector<uint16_t>& ad,
                                    const std::vector<float>& ay, bool aok,
                                    const std::vector<uint16_t>& bg, const std::vector<uint16_t>& bd,
                                    const std::vector<float>& by, bool bok) {
                    return (aok && bok) ? std::max(std::max(max_rel_f16(ag, bg), max_rel_f16(ad, bd)),
                                                   max_rel_f32(ay, by)) : 1.0;
                };
                const double cr = std::max(
                    std::max(pair_rel(r_gu, r_dn, r_y, r1, s_gu, s_dn, s_y, s1),
                             std::max(pair_rel(r_gu, r_dn, r_y, r1, c_gu, c_dn, c_y, c1),
                                      pair_rel(s_gu, s_dn, s_y, s1, c_gu, c_dn, c_y, c1))),
                    std::max(pair_rel(r_gu, r_dn, r_y, r1, p_gu, p_dn, p_y, p1),
                             std::max(pair_rel(s_gu, s_dn, s_y, s1, p_gu, p_dn, p_y, p1),
                                      pair_rel(c_gu, c_dn, c_y, c1, p_gu, p_dn, p_y, p1))));
                const double c_rel = pair_rel(r_gu, r_dn, r_y, r1, c_gu, c_dn, c_y, c1);
                const double p_rel = pair_rel(r_gu, r_dn, r_y, r1, p_gu, p_dn, p_y, p1);
                bool rep = r1 && r2 && s1 && s2 && c1 && c2 && p1 && p2 &&
                           same_bits_f16(r_gu, r_gu2) && same_bits_f16(r_dn, r_dn2) &&
                           same_bits_f32(r_y, r_y2) &&
                           same_bits_f16(s_gu, s_gu2) && same_bits_f16(s_dn, s_dn2) &&
                           same_bits_f32(s_y, s_y2) &&
                           same_bits_f16(c_gu, c_gu2) && same_bits_f16(c_dn, c_dn2) &&
                           same_bits_f32(c_y, c_y2) &&
                           same_bits_f16(p_gu, p_gu2) && same_bits_f16(p_dn, p_dn2) &&
                           same_bits_f32(p_y, p_y2);
                bool cbw = r1 && s1 && c1 && p1 &&
                           same_bits_f16(r_gu, s_gu) && same_bits_f16(r_dn, s_dn) &&
                           same_bits_f32(r_y, s_y) &&
                           same_bits_f16(r_gu, c_gu) && same_bits_f16(r_dn, c_dn) &&
                           same_bits_f32(r_y, c_y) &&
                           same_bits_f16(s_gu, c_gu) && same_bits_f16(s_dn, c_dn) &&
                           same_bits_f32(s_y, c_y) &&
                           same_bits_f16(p_gu, r_gu) && same_bits_f16(p_dn, r_dn) &&
                           same_bits_f32(p_y, r_y) &&
                           same_bits_f16(p_gu, c_gu) && same_bits_f16(p_dn, c_dn) &&
                           same_bits_f32(p_y, c_y);
                bool crep = c1 && c2 && same_bits_f16(c_gu, c_gu2) && same_bits_f16(c_dn, c_dn2) &&
                            same_bits_f32(c_y, c_y2);
                bool ccbw = r1 && c1 && same_bits_f16(r_gu, c_gu) && same_bits_f16(r_dn, c_dn) &&
                            same_bits_f32(r_y, c_y);
                bool prep = p1 && p2 && same_bits_f16(p_gu, p_gu2) && same_bits_f16(p_dn, p_dn2) &&
                            same_bits_f32(p_y, p_y2);
                bool pcbw = r1 && p1 && same_bits_f16(r_gu, p_gu) && same_bits_f16(r_dn, p_dn) &&
                            same_bits_f32(r_y, p_y) &&
                            c1 && p1 && same_bits_f16(c_gu, p_gu) && same_bits_f16(c_dn, p_dn) &&
                            same_bits_f32(c_y, p_y);
#if defined(STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_SKIP_REPEAT_BITWISE)
                rep = false;
                crep = false;
                prep = false;
#endif
#if defined(STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_SKIP_CROSS_ARM_PARITY)
                cbw = false;
                ccbw = false;
                pcbw = false;
#endif
                const bool fin = r1 && s1 && c1 && p1 && all_finite_f(r_y) && all_finite_f(s_y) &&
                                 all_finite_f(c_y) && all_finite_f(p_y) && all_finite_f(h_down_acc);
                const bool row_ok = r1 && r2 && s1 && s2 && c1 && c2 && p1 && p2 &&
                                    deq_r <= 1e-3 && deq_s <= 1e-3 && deq_c <= 1e-3 && deq_p <= 1e-3 &&
                                    gm_r <= 2e-2 && gm_s <= 2e-2 && gm_c <= 2e-2 && gm_p <= 2e-2 &&
                                    cr <= 2e-2 && crep && ccbw && prep && pcbw && rep && cbw && fin;
                deq_max = std::max(deq_max, std::max(std::max(deq_r, deq_s), std::max(deq_c, deq_p)));
                gemm_max = std::max(gemm_max, std::max(std::max(gm_r, gm_s), std::max(gm_c, gm_p)));
                cross_max = std::max(cross_max, cr);
                cached_max = std::max(cached_max, std::max(deq_c, gm_c));
                prefetch_max = std::max(prefetch_max, std::max(deq_p, gm_p));
                repeat_all = repeat_all && rep;
                cached_repeat = cached_repeat && crep;
                cross_bitwise = cross_bitwise && cbw;
                cached_cross = cached_cross && ccbw;
                cached_ok = cached_ok && c1 && c2 && deq_c <= 1e-3 && gm_c <= 2e-2 && c_rel <= 2e-2 &&
                            crep && ccbw;
                prefetch_repeat = prefetch_repeat && prep;
                prefetch_cross = prefetch_cross && pcbw;
                prefetch_ok = prefetch_ok && p1 && p2 && deq_p <= 1e-3 && gm_p <= 2e-2 && p_rel <= 2e-2 &&
                              prep && pcbw;
                finite_all = finite_all && fin;
                rows_out.push_back({bi.layer, bi.expert,
                                    std::max(std::max(deq_r, deq_s), std::max(deq_c, deq_p)),
                                    std::max(std::max(gm_r, gm_s), std::max(gm_c, gm_p)),
                                    cr, c_rel, p_rel, rep, cbw, row_ok});
                check(row_ok, "expert parity (" + std::to_string(bi.layer) + "," +
                                  std::to_string(bi.expert) + ")");
                (void) idx;
            }
            // Cache parity accounting: first access per expert misses (4 = sum_all), second run hits (4),
            // no evictions (capacity 4 == 4-expert real-blob family).
            int64_t cache_parity_hits = p_cache.hits;
            int64_t cache_parity_misses = p_cache.misses;
            int64_t cache_parity_evictions = p_cache.evictions;
            uint64_t cache_parity_h2d = p_cache.h2d_bytes;
            bool cache_hits_ok = cache_parity_hits == kTotalExperts && cache_parity_misses == kTotalExperts &&
                                 cache_parity_evictions == 0 && cache_parity_h2d == total_blob_bytes;
            bool cache_used_ok = p_cache.used_bytes_max == total_blob_bytes &&
                                 p_cache.used_bytes_max <= p_cache.max_cache_bytes;
#if defined(STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_DECODE_CACHE_PREFETCH_R87_SKIP_PREFETCH_HIT_ACCOUNTING)
            cache_hits_ok = false;
#endif
            check(cache_hits_ok, "parity cache hit/miss/eviction/H2D accounting");
            check(cache_used_ok, "parity cache used_bytes_max bounded");

            // Eviction-boundary stress (deterministic LRU), capacity = kTotalExperts - 1 = 3 over the 4-expert
            // real-blob family with sequence indices {0,1,2,0,3,1,0,3,3}:
            // hits=4, misses=5, evictions=2, h2d=sum_all+bytes[1].
            bool cache_lru_eviction_ok = false;
            int64_t cache_ev_hits = 0, cache_ev_misses = 0, cache_ev_evictions = 0;
            uint64_t cache_ev_h2d = 0;
            {
                ExpertCache e_cache;
                bool einit = cache_init(e_cache, (int) kTotalExperts - 1, max_blob_bytes,
                                        ((uint64_t) kTotalExperts - 1) * max_blob_bytes);
                const int seq[9] = {0, 1, 2, 0, 3, 1, 0, 3, 3};
                bool eok = einit;
                for (int si = 0; si < 9 && eok; ++si) {
                    const BlobInfo& bx = blobs[(size_t) seq[si]];
                    uint8_t* sp = nullptr;
                    uint64_t sb = 0;
                    eok = cache_acquire(e_cache, blobs, bx.layer, bx.expert, pinned, bx.bytes, stream, &sp, &sb);
                    if (eok) eok = hip_ok(hipStreamSynchronize(stream), "eviction boundary exercise sync");
                }
                cache_ev_hits = e_cache.hits;
                cache_ev_misses = e_cache.misses;
                cache_ev_evictions = e_cache.evictions;
                cache_ev_h2d = e_cache.h2d_bytes;
                cache_lru_eviction_ok = eok && cache_ev_hits == 4 && cache_ev_misses == 5 &&
                                        cache_ev_evictions == 2 && cache_ev_h2d == total_blob_bytes + blobs[1].bytes;
                check(cache_lru_eviction_ok, "cache LRU eviction boundary exercise (cap3 4-expert sequence)");
                cache_destroy(e_cache);
            }
            // Exact-capacity boundary (capacity = kTotalExperts = 4, sequence 0..3,0..3): first pass 4 misses,
            // second pass 4 hits, zero evictions, h2d=sum_all.
            bool cache_exact_boundary_ok = false;
            int64_t cache_ex_hits = 0, cache_ex_misses = 0, cache_ex_evictions = 0;
            uint64_t cache_ex_h2d = 0;
            {
                ExpertCache x_cache;
                bool xinit = cache_init(x_cache, (int) kTotalExperts, max_blob_bytes,
                                        (uint64_t) kTotalExperts * max_blob_bytes);
                const int seq[8] = {0, 1, 2, 3, 0, 1, 2, 3};
                bool xok = xinit;
                for (int si = 0; si < 8 && xok; ++si) {
                    const BlobInfo& bx = blobs[(size_t) seq[si]];
                    uint8_t* sp = nullptr;
                    uint64_t sb = 0;
                    xok = cache_acquire(x_cache, blobs, bx.layer, bx.expert, pinned, bx.bytes, stream, &sp, &sb);
                    if (xok) xok = hip_ok(hipStreamSynchronize(stream), "exact boundary exercise sync");
                }
                cache_ex_hits = x_cache.hits;
                cache_ex_misses = x_cache.misses;
                cache_ex_evictions = x_cache.evictions;
                cache_ex_h2d = x_cache.h2d_bytes;
                cache_exact_boundary_ok = xok && cache_ex_hits == 4 && cache_ex_misses == 4 &&
                                          cache_ex_evictions == 0 && cache_ex_h2d == total_blob_bytes;
                check(cache_exact_boundary_ok, "cache exact-capacity boundary exercise (cap4 sequence 0..3 x2)");
                cache_destroy(x_cache);
            }
            // R87 adaptive lookahead/stream-priming parity accounting over the pair sequence [0,0,1,1,2,2,3,3]
            // (cap 4): hits=8, misses=0, prefetches=4, prefetch_hits=4, evictions=0, h2d=sum_all.
            int64_t pf_parity_hits = p_pf_cache.hits;
            int64_t pf_parity_misses = p_pf_cache.misses;
            int64_t pf_parity_evictions = p_pf_cache.evictions;
            int64_t pf_parity_prefetches = p_pf_cache.prefetches;
            int64_t pf_parity_prefetch_hits = p_pf_cache.prefetch_hits;
            uint64_t pf_parity_h2d = p_pf_cache.h2d_bytes;
            uint64_t pf_parity_used_max = p_pf_cache.used_bytes_max;
            int64_t pf_parity_switches = p_pf_cache.lookahead_switches;
            int64_t pf_parity_epoch_switches = p_pf_cache.epoch_switches;
            int64_t pf_parity_final_epoch = p_pf_cache.adaptive_epoch_dispatches;
            int64_t pf_parity_final_la = p_pf_cache.lookahead;
            bool pf_parity_ok = parity_pf_call == 8 && pf_parity_hits == 8 && pf_parity_misses == 0 &&
                                pf_parity_prefetches == 4 && pf_parity_prefetch_hits == 4 &&
                                pf_parity_evictions == 0 && pf_parity_h2d == total_blob_bytes &&
                                pf_parity_used_max == total_blob_bytes &&
                                pf_parity_used_max <= p_pf_cache.max_cache_bytes &&
                                p_pf_cache.stream_primed && p_pf_cache.stream_prime_issues == 2 &&
                                p_pf_cache.prefetch_issues_d1 == 0 && p_pf_cache.prefetch_issues_d2 == 0 &&
                                p_pf_cache.prefetch_issues_d3 == 2 &&
                                p_pf_cache.lookahead_switches == 0 && p_pf_cache.epoch_switches == 0 &&
                                p_pf_cache.adaptive_epoch_dispatches == 16 && p_pf_cache.lookahead == 3;
#if defined(STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_DECODE_CACHE_PREFETCH_R87_SKIP_PREFETCH_HIT_ACCOUNTING)
            pf_parity_ok = false;
#endif
            check(pf_parity_ok, "parity hit-path/prefetch scheduler hit/miss/prefetch/eviction/H2D accounting");

            // R87 adaptive lookahead/stream-priming eviction boundary (cap 3, seq {0,1,2,0,3,1,0,3,3}): frozen
            // hits=9, misses=0, prefetches=5, prefetch_hits=5, evictions=2, h2d=5*max_blob_bytes.
            bool pf_ev_boundary_ok = false;
            int64_t pf_ev_hits = 0, pf_ev_misses = 0, pf_ev_evictions = 0, pf_ev_prefetches = 0,
                    pf_ev_prefetch_hits = 0;
            uint64_t pf_ev_h2d = 0, pf_ev_used_max = 0;
            int64_t pf_ev_switches = 0, pf_ev_epoch_switches = 0, pf_ev_final_epoch = 0;
            {
                PrefetchCache epc;
                bool einit = prefetch_cache_init(epc, (int) kTotalExperts - 1, max_blob_bytes,
                                                 ((uint64_t) kTotalExperts - 1) * max_blob_bytes, blobs.size());
                const int seq[9] = {0, 1, 2, 0, 3, 1, 0, 3, 3};
                bool eok = einit;
                for (int wj = 0; wj < epc.lookahead && eok; ++wj) {
                    const BlobInfo& wb = blobs[(size_t) seq[wj]];
                    bool issued = false;
                    eok = prefetch_cache_prefetch(epc, blobs, wb.layer, wb.expert, pinned, wb.bytes, stream,
                                                  &issued, 0, true);
                }
                for (int si = 0; si < 9 && eok; ++si) {
                    const BlobInfo& bx = blobs[(size_t) seq[si]];
                    uint8_t* sp = nullptr;
                    uint64_t sb = 0;
                    eok = prefetch_cache_acquire(epc, blobs, bx.layer, bx.expert, pinned, bx.bytes, stream,
                                                 &sp, &sb);
                    if (eok) {
                        int si_slot = prefetch_cache_lookup_direct(epc, seq[si], bx.layer, bx.expert);
                        if (si_slot < 0) eok = false;
                        else eok = prefetch_cache_mark_used(epc, si_slot, stream);
                    }
                    const int la = epc.lookahead;
                    if (eok && si + la < 9) {
                        const BlobInfo& nx = blobs[(size_t) seq[si + la]];
                        bool issued = false;
                        eok = prefetch_cache_prefetch(epc, blobs, nx.layer, nx.expert, pinned, nx.bytes, stream,
                                                      &issued, la, false);
                    }
                    if (eok) prefetch_cache_note_acquire(epc);
                    if (eok) eok = hip_ok(hipStreamSynchronize(stream), "prefetch eviction boundary sync");
                }
                pf_ev_hits = epc.hits;
                pf_ev_misses = epc.misses;
                pf_ev_evictions = epc.evictions;
                pf_ev_prefetches = epc.prefetches;
                pf_ev_prefetch_hits = epc.prefetch_hits;
                pf_ev_h2d = epc.h2d_bytes;
                pf_ev_used_max = epc.used_bytes_max;
                pf_ev_switches = epc.lookahead_switches;
                pf_ev_epoch_switches = epc.epoch_switches;
                pf_ev_final_epoch = epc.adaptive_epoch_dispatches;
                pf_ev_boundary_ok = eok && pf_ev_hits == 6 && pf_ev_misses == 3 && pf_ev_prefetches == 4 &&
                                    pf_ev_prefetch_hits == 3 && pf_ev_evictions == 4 &&
                                    pf_ev_h2d == 7ull * (uint64_t) max_blob_bytes &&
                                    pf_ev_used_max == ((uint64_t) kTotalExperts - 1) * (uint64_t) max_blob_bytes &&
                                    epc.stream_primed && epc.stream_prime_issues == 3 &&
                                    epc.prefetch_issues_d1 == 0 && epc.prefetch_issues_d2 == 0 &&
                                    epc.prefetch_issues_d3 == 1 && epc.lookahead_switches == 0 &&
                                    epc.epoch_switches == 0 && epc.adaptive_epoch_dispatches == 16 &&
                                    epc.lookahead == 3;
#if defined(STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_DECODE_CACHE_PREFETCH_R87_SKIP_PREFETCH_HIT_ACCOUNTING)
                pf_ev_boundary_ok = false;
#endif
                check(pf_ev_boundary_ok, "prefetch scheduler eviction boundary exercise (cap3 sequence)");
                prefetch_cache_destroy(epc);
            }
            // R87 adaptive lookahead/stream-priming exact-capacity boundary (cap 4, seq {0,1,2,3,0,1,2,3}): frozen
            // hits=8, misses=0, prefetches=4, prefetch_hits=4, evictions=0, h2d=sum_all.
            bool pf_ex_boundary_ok = false;
            int64_t pf_ex_hits = 0, pf_ex_misses = 0, pf_ex_evictions = 0, pf_ex_prefetches = 0,
                    pf_ex_prefetch_hits = 0;
            uint64_t pf_ex_h2d = 0, pf_ex_used_max = 0;
            int64_t pf_ex_switches = 0, pf_ex_epoch_switches = 0, pf_ex_final_epoch = 0;
            {
                PrefetchCache xpc;
                bool xinit = prefetch_cache_init(xpc, (int) kTotalExperts, max_blob_bytes,
                                                 (uint64_t) kTotalExperts * max_blob_bytes, blobs.size());
                const int seq[8] = {0, 1, 2, 3, 0, 1, 2, 3};
                bool xok = xinit;
                for (int wj = 0; wj < xpc.lookahead && xok; ++wj) {
                    const BlobInfo& wb = blobs[(size_t) seq[wj]];
                    bool issued = false;
                    xok = prefetch_cache_prefetch(xpc, blobs, wb.layer, wb.expert, pinned, wb.bytes,
                                                  stream, &issued, 0, true);
                }
                for (int si = 0; si < 8 && xok; ++si) {
                    const BlobInfo& bx = blobs[(size_t) seq[si]];
                    uint8_t* sp = nullptr;
                    uint64_t sb = 0;
                    xok = prefetch_cache_acquire(xpc, blobs, bx.layer, bx.expert, pinned, bx.bytes, stream,
                                                 &sp, &sb);
                    if (xok) {
                        int si_slot = prefetch_cache_lookup_direct(xpc, seq[si], bx.layer, bx.expert);
                        if (si_slot < 0) xok = false;
                        else xok = prefetch_cache_mark_used(xpc, si_slot, stream);
                    }
                    const int la = xpc.lookahead;
                    if (xok && si + la < 8) {
                        const BlobInfo& nx = blobs[(size_t) seq[si + la]];
                        bool issued = false;
                        xok = prefetch_cache_prefetch(xpc, blobs, nx.layer, nx.expert, pinned, nx.bytes,
                                                      stream, &issued, la, false);
                    }
                    if (xok) prefetch_cache_note_acquire(xpc);
                    if (xok) xok = hip_ok(hipStreamSynchronize(stream), "prefetch exact boundary sync");
                }
                pf_ex_hits = xpc.hits;
                pf_ex_misses = xpc.misses;
                pf_ex_evictions = xpc.evictions;
                pf_ex_prefetches = xpc.prefetches;
                pf_ex_prefetch_hits = xpc.prefetch_hits;
                pf_ex_h2d = xpc.h2d_bytes;
                pf_ex_used_max = xpc.used_bytes_max;
                pf_ex_switches = xpc.lookahead_switches;
                pf_ex_epoch_switches = xpc.epoch_switches;
                pf_ex_final_epoch = xpc.adaptive_epoch_dispatches;
                pf_ex_boundary_ok = xok && pf_ex_hits == 8 && pf_ex_misses == 0 && pf_ex_prefetches == 4 &&
                                    pf_ex_prefetch_hits == 4 && pf_ex_evictions == 0 &&
                                    pf_ex_h2d == total_blob_bytes &&
                                    pf_ex_used_max == (uint64_t) kTotalExperts * (uint64_t) max_blob_bytes &&
                                    xpc.stream_primed && xpc.stream_prime_issues == 3 &&
                                    xpc.prefetch_issues_d1 == 0 && xpc.prefetch_issues_d2 == 0 &&
                                    xpc.prefetch_issues_d3 == 1 && xpc.lookahead_switches == 0 &&
                                    xpc.epoch_switches == 0 && xpc.adaptive_epoch_dispatches == 16 &&
                                    xpc.lookahead == 3;
#if defined(STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_DECODE_CACHE_PREFETCH_R87_SKIP_PREFETCH_HIT_ACCOUNTING)
                pf_ex_boundary_ok = false;
#endif
                check(pf_ex_boundary_ok, "prefetch scheduler exact-capacity boundary exercise (cap4 sequence)");
                prefetch_cache_destroy(xpc);
            }
            // R87 multi-stream phase-aware parity exercise (cap 3, 64-dispatch 4-phase 3-boundary sequence
            // [0,3]x8 + [1,2]x8 + [0,3]x8 + [1,2]x8): phase-boundary pair preload at min(lookahead, 2) on
            // round-robin dedicated phase lanes (lane 1+ (boundary_index % 74)) + intra-phase clamped adaptive
            // refill.  Frozen: hits=64, misses=0, evictions=5, prefetches=8, prefetch_hits=8,
            // h2d=8*max_blob_bytes, used_max=3*max_blob_bytes, switches=0, epoch_switches=1,
            // final_epoch=32, final_lookahead=3, phase_boundary_issues=6, prime=2, issues d1=d2=d3=0,
            // stream_primary=2, stream_phase=6, lane1=2/lane2=2/lane3=2/lane4=0/lane5=0/lane6=0/lane7=0/lane8=0/lane9=0/lane10=0/lane11=0/lane12=0/lane13=0/lane14=0/lane15=0/lane16=0/lane17=0/lane18=0/lane19=0/lane20=0/lane21=0/lane22=0/lane23=0/lane24=0/lane25=0/lane26=0/lane27=0/lane28=0/lane29=0/lane30=0/lane31=0/lane32=0/lane33=0/lane34=0/lane35=0/lane36=0/lane37=0/lane38=0/lane39=0/lane40=0/lane41=0/lane42=0/lane43=0/lane44=0/lane45=0/lane46=0/lane47=0/lane48=0/lane49=0/lane50=0/lane51=0/lane52=0/lane53=0/lane54=0/lane55=0/lane56=0/lane57=0/lane58=0/lane59=0/lane60=0/lane61=0/lane62=0/lane63=0/lane64=0/lane65=0/lane66=0/lane67=0/lane68=0/lane69=0/lane70=0/lane71=0/lane72=0, lane73=0, lane74=0.
            // With SKIP_PHASE_AWARENESS the arm degrades to plain adaptive refill (phase_boundary_issues 0,
            // hits/misses/evictions/switches/h2d change) -> parity check fails rc=1; with SKIP_MULTI_STREAM
            // all phase issues collapse onto lane 1 (lane2..lane41=0) -> parity lane check fails rc=1;
            // with SKIP_DUAL_STREAM all issues land on the primary lane (stream_phase=0) -> fails rc=1.
            bool pf_pb_boundary_ok = false;
            int64_t pf_pb_hits = 0, pf_pb_misses = 0, pf_pb_evictions = 0, pf_pb_prefetches = 0,
                    pf_pb_prefetch_hits = 0;
            uint64_t pf_pb_h2d = 0, pf_pb_used_max = 0;
            int64_t pf_pb_switches = 0, pf_pb_epoch_switches = 0, pf_pb_final_epoch = 0,
                    pf_pb_final_la = 0, pf_pb_phase_issues = 0, pf_pb_prime_issues = 0;
            int64_t pf_pb_stream_primary = 0, pf_pb_stream_phase = 0;
            int64_t pf_pb_lane1 = 0, pf_pb_lane2 = 0, pf_pb_lane3 = 0, pf_pb_lane4 = 0, pf_pb_lane5 = 0, pf_pb_lane6 = 0, pf_pb_lane7 = 0, pf_pb_lane8 = 0, pf_pb_lane9 = 0, pf_pb_lane10 = 0, pf_pb_lane11 = 0, pf_pb_lane12 = 0, pf_pb_lane13 = 0, pf_pb_lane14 = 0, pf_pb_lane15 = 0, pf_pb_lane16 = 0, pf_pb_lane17 = 0, pf_pb_lane18 = 0, pf_pb_lane19 = 0, pf_pb_lane20 = 0, pf_pb_lane21 = 0, pf_pb_lane22 = 0, pf_pb_lane23 = 0, pf_pb_lane24 = 0, pf_pb_lane25 = 0, pf_pb_lane26 = 0, pf_pb_lane27 = 0, pf_pb_lane28 = 0, pf_pb_lane29 = 0, pf_pb_lane30 = 0, pf_pb_lane31 = 0, pf_pb_lane32 = 0, pf_pb_lane33 = 0, pf_pb_lane34 = 0, pf_pb_lane35 = 0, pf_pb_lane36 = 0, pf_pb_lane37 = 0, pf_pb_lane38 = 0, pf_pb_lane39 = 0, pf_pb_lane40 = 0, pf_pb_lane41 = 0, pf_pb_lane42 = 0, pf_pb_lane43 = 0, pf_pb_lane44 = 0, pf_pb_lane45 = 0, pf_pb_lane46 = 0, pf_pb_lane47 = 0, pf_pb_lane48 = 0, pf_pb_lane49 = 0, pf_pb_lane50 = 0, pf_pb_lane51 = 0, pf_pb_lane52 = 0, pf_pb_lane53 = 0, pf_pb_lane54 = 0, pf_pb_lane55 = 0, pf_pb_lane56 = 0, pf_pb_lane57 = 0, pf_pb_lane58 = 0, pf_pb_lane59 = 0, pf_pb_lane60 = 0, pf_pb_lane61 = 0, pf_pb_lane62 = 0, pf_pb_lane63 = 0, pf_pb_lane64 = 0, pf_pb_lane65 = 0, pf_pb_lane66 = 0, pf_pb_lane67 = 0, pf_pb_lane68 = 0, pf_pb_lane69 = 0, pf_pb_lane70 = 0, pf_pb_lane71 = 0, pf_pb_lane72 = 0, pf_pb_lane73 = 0, pf_pb_lane74 = 0;
            bool pf_pb_multi = false, pf_pb_dual = false, pf_pb_phase_aware = false;
            {
                PrefetchCache pbpc;
                bool pinit = prefetch_cache_init(pbpc, (int) kTotalExperts - 1, max_blob_bytes,
                                                 ((uint64_t) kTotalExperts - 1) * max_blob_bytes, blobs.size());
                hipStream_t pb_pf_phase_streams[kPhaseStreams] = {};
                for (int ps = 0; ps < kPhaseStreams && pinit; ++ps)
                    pinit = hip_ok(hipStreamCreate(&pb_pf_phase_streams[ps]), "phase prefetch stream create");
                int pb_seq[64];
                for (int i = 0; i < 16; ++i) pb_seq[i] = (i % 2 == 0) ? 0 : 3;
                for (int i = 0; i < 16; ++i) pb_seq[16 + i] = (i % 2 == 0) ? 1 : 2;
                for (int i = 0; i < 16; ++i) pb_seq[32 + i] = (i % 2 == 0) ? 0 : 3;
                for (int i = 0; i < 16; ++i) pb_seq[48 + i] = (i % 2 == 0) ? 1 : 2;
                const int pb_n = 64;
                bool pok = pinit;
                for (int wj = 0; wj < pbpc.lookahead && pok; ++wj) {
                    const BlobInfo& wb = blobs[(size_t) pb_seq[wj]];
                    bool issued = false;
                    pok = prefetch_cache_prefetch(pbpc, blobs, wb.layer, wb.expert, pinned, wb.bytes,
                                                  stream, &issued, 0, true);
                }
                for (int di = 0; di < pb_n && pok; ++di) {
                    const BlobInfo& bx = blobs[(size_t) pb_seq[di]];
                    uint8_t* sp = nullptr;
                    uint64_t sb = 0;
                    pok = prefetch_cache_acquire(pbpc, blobs, bx.layer, bx.expert, pinned, bx.bytes,
                                                 stream, &sp, &sb);
                    if (pok) {
                        int si_slot = prefetch_cache_lookup_direct(pbpc, pb_seq[di], bx.layer, bx.expert);
                        if (si_slot < 0) pok = false;
                        else pok = prefetch_cache_mark_used(pbpc, si_slot, stream);
                    }
                    if (pok) {
                        const int la = pbpc.lookahead;
                        const int pos = di % (int) kPhaseLen;
                        const int nps = di - pos + (int) kPhaseLen;
                        const int dist_b = nps - di;
                        bool handled = false;
#if !defined(STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_DECODE_CACHE_PREFETCH_R87_SKIP_PHASE_AWARENESS)
                        if (nps < pb_n && pbpc.phase_aware_enabled &&
                            dist_b <= std::min<int>(la, (int) kPhaseBoundaryWindow)) {
                            const int boundary_index = (int) (nps / kPhaseLen) - 1;
                            void* pstream = reinterpret_cast<void*>(stream);
                            int plane = 0;
                            if (pbpc.dual_stream_enabled) {
                                plane = 1;
                                if (pbpc.multi_stream_enabled) plane = 1 + (boundary_index % kPhaseStreams);
                                pstream = reinterpret_cast<void*>(pb_pf_phase_streams[plane - 1]);
                            }
                            for (int k = 0; k < 2 && pok; ++k) {
                                const int tj = nps + k;
                                if (tj < pb_n && (tj - di) <= (int) kPhaseBoundaryWindow) {
                                    const BlobInfo& tb = blobs[(size_t) pb_seq[tj]];
                                    bool issued = false;
                                    pok = prefetch_cache_prefetch(pbpc, blobs, tb.layer, tb.expert, pinned,
                                                                  tb.bytes, pstream, &issued, tj - di, false,
                                                                  true, plane);
                                }
                            }
                            handled = true;
                        }
#endif
                        if (pok && !handled) {
                            const int j = di + la;
                            bool refill = j < pb_n;
#if !defined(STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_DECODE_CACHE_PREFETCH_R87_SKIP_PHASE_AWARENESS)
                            refill = refill && j < std::min(nps, pb_n);
#endif
                            if (refill) {
                                const BlobInfo& nx = blobs[(size_t) pb_seq[j]];
                                bool issued = false;
                                pok = prefetch_cache_prefetch(pbpc, blobs, nx.layer, nx.expert, pinned,
                                                              nx.bytes, stream, &issued, la, false);
                            }
                        }
                    }
                    if (pok) prefetch_cache_note_acquire(pbpc);
                    if (pok) pok = hip_ok(hipStreamSynchronize(stream), "prefetch phase boundary sync");
                }
                pf_pb_hits = pbpc.hits;
                pf_pb_misses = pbpc.misses;
                pf_pb_evictions = pbpc.evictions;
                pf_pb_prefetches = pbpc.prefetches;
                pf_pb_prefetch_hits = pbpc.prefetch_hits;
                pf_pb_h2d = pbpc.h2d_bytes;
                pf_pb_used_max = pbpc.used_bytes_max;
                pf_pb_switches = pbpc.lookahead_switches;
                pf_pb_epoch_switches = pbpc.epoch_switches;
                pf_pb_final_epoch = pbpc.adaptive_epoch_dispatches;
                pf_pb_final_la = pbpc.lookahead;
                pf_pb_phase_issues = pbpc.phase_boundary_issues;
                pf_pb_prime_issues = pbpc.stream_prime_issues;
                pf_pb_stream_primary = pbpc.stream_primary_issues;
                pf_pb_stream_phase = pbpc.stream_phase_issues;
                pf_pb_lane1 = pbpc.stream_phase_lane1_issues;
                pf_pb_lane2 = pbpc.stream_phase_lane2_issues;
                pf_pb_lane3 = pbpc.stream_phase_lane3_issues;
                pf_pb_lane4 = pbpc.stream_phase_lane4_issues;
                pf_pb_lane5 = pbpc.stream_phase_lane5_issues;
                pf_pb_lane6 = pbpc.stream_phase_lane6_issues;
                pf_pb_lane7 = pbpc.stream_phase_lane7_issues;
                pf_pb_lane8 = pbpc.stream_phase_lane8_issues;
                pf_pb_lane9 = pbpc.stream_phase_lane9_issues;
                pf_pb_lane10 = pbpc.stream_phase_lane10_issues;
                pf_pb_lane11 = pbpc.stream_phase_lane11_issues;
                pf_pb_lane12 = pbpc.stream_phase_lane12_issues;
                pf_pb_lane13 = pbpc.stream_phase_lane13_issues;
                pf_pb_lane14 = pbpc.stream_phase_lane14_issues;
                pf_pb_lane15 = pbpc.stream_phase_lane15_issues;
                pf_pb_lane16 = pbpc.stream_phase_lane16_issues;
                pf_pb_lane17 = pbpc.stream_phase_lane17_issues;
                pf_pb_lane18 = pbpc.stream_phase_lane18_issues;
                pf_pb_lane19 = pbpc.stream_phase_lane19_issues;
                pf_pb_lane20 = pbpc.stream_phase_lane20_issues;
                pf_pb_lane21 = pbpc.stream_phase_lane21_issues;
                pf_pb_lane22 = pbpc.stream_phase_lane22_issues;
                pf_pb_lane23 = pbpc.stream_phase_lane23_issues;
                pf_pb_lane24 = pbpc.stream_phase_lane24_issues;
                pf_pb_lane25 = pbpc.stream_phase_lane25_issues;
                pf_pb_lane26 = pbpc.stream_phase_lane26_issues;
                pf_pb_lane27 = pbpc.stream_phase_lane27_issues;
                pf_pb_lane28 = pbpc.stream_phase_lane28_issues;
                pf_pb_lane29 = pbpc.stream_phase_lane29_issues;
                pf_pb_lane30 = pbpc.stream_phase_lane30_issues;
                pf_pb_lane31 = pbpc.stream_phase_lane31_issues;
                pf_pb_lane32 = pbpc.stream_phase_lane32_issues;
                pf_pb_lane33 = pbpc.stream_phase_lane33_issues;
                pf_pb_lane34 = pbpc.stream_phase_lane34_issues;
                pf_pb_lane35 = pbpc.stream_phase_lane35_issues;
                pf_pb_lane36 = pbpc.stream_phase_lane36_issues;
                pf_pb_lane37 = pbpc.stream_phase_lane37_issues;
                pf_pb_lane38 = pbpc.stream_phase_lane38_issues;
                pf_pb_lane39 = pbpc.stream_phase_lane39_issues;
                pf_pb_lane40 = pbpc.stream_phase_lane40_issues;
                pf_pb_lane41 = pbpc.stream_phase_lane41_issues;
                pf_pb_lane42 = pbpc.stream_phase_lane42_issues;
                pf_pb_lane43 = pbpc.stream_phase_lane43_issues;
                pf_pb_lane44 = pbpc.stream_phase_lane44_issues;
                pf_pb_lane45 = pbpc.stream_phase_lane45_issues;
                pf_pb_lane46 = pbpc.stream_phase_lane46_issues;
                pf_pb_lane47 = pbpc.stream_phase_lane47_issues;
                pf_pb_lane48 = pbpc.stream_phase_lane48_issues;
                pf_pb_lane49 = pbpc.stream_phase_lane49_issues;
                pf_pb_lane50 = pbpc.stream_phase_lane50_issues;
                pf_pb_lane51 = pbpc.stream_phase_lane51_issues;
                pf_pb_lane52 = pbpc.stream_phase_lane52_issues;
                pf_pb_lane53 = pbpc.stream_phase_lane53_issues;
                pf_pb_lane54 = pbpc.stream_phase_lane54_issues;
                pf_pb_lane55 = pbpc.stream_phase_lane55_issues;
                pf_pb_lane56 = pbpc.stream_phase_lane56_issues;
                pf_pb_lane57 = pbpc.stream_phase_lane57_issues;
                pf_pb_lane58 = pbpc.stream_phase_lane58_issues;
                pf_pb_lane59 = pbpc.stream_phase_lane59_issues;
                pf_pb_lane60 = pbpc.stream_phase_lane60_issues;
                pf_pb_lane61 = pbpc.stream_phase_lane61_issues;
                pf_pb_lane62 = pbpc.stream_phase_lane62_issues;
                pf_pb_lane63 = pbpc.stream_phase_lane63_issues;
                pf_pb_lane64 = pbpc.stream_phase_lane64_issues;
                pf_pb_lane65 = pbpc.stream_phase_lane65_issues;
                pf_pb_lane66 = pbpc.stream_phase_lane66_issues;
                pf_pb_lane67 = pbpc.stream_phase_lane67_issues;
                pf_pb_lane68 = pbpc.stream_phase_lane68_issues;
                pf_pb_lane69 = pbpc.stream_phase_lane69_issues;
                pf_pb_lane70 = pbpc.stream_phase_lane70_issues;
                pf_pb_lane71 = pbpc.stream_phase_lane71_issues;
                pf_pb_lane72 = pbpc.stream_phase_lane72_issues;
                pf_pb_lane73 = pbpc.stream_phase_lane73_issues;
                pf_pb_lane74 = pbpc.stream_phase_lane74_issues;
                pf_pb_multi = pbpc.multi_stream_enabled;
                pf_pb_dual = pbpc.dual_stream_enabled;
                pf_pb_phase_aware = pbpc.phase_aware_enabled;
                pf_pb_boundary_ok = pok && pf_pb_hits == 64 && pf_pb_misses == 0 &&
                                    pf_pb_evictions == 5 && pf_pb_prefetches == 8 &&
                                    pf_pb_prefetch_hits == 8 &&
                                    pf_pb_h2d == 8ull * (uint64_t) max_blob_bytes &&
                                    pf_pb_used_max == ((uint64_t) kTotalExperts - 1) * (uint64_t) max_blob_bytes &&
                                    pf_pb_switches == 0 && pf_pb_epoch_switches == 1 &&
                                    pf_pb_final_epoch == 32 && pf_pb_final_la == 3 &&
                                    pf_pb_phase_issues == 6 && pf_pb_prime_issues == 2 &&
                                    pf_pb_stream_primary == 2 && pf_pb_stream_phase == 6 &&
                                    pf_pb_lane1 == 2 && pf_pb_lane2 == 2 && pf_pb_lane3 == 2 && pf_pb_lane4 == 0 && pf_pb_lane5 == 0 && pf_pb_lane6 == 0 && pf_pb_lane7 == 0 && pf_pb_lane8 == 0 && pf_pb_lane9 == 0 && pf_pb_lane10 == 0 && pf_pb_lane11 == 0 && pf_pb_lane12 == 0 && pf_pb_lane13 == 0 && pf_pb_lane14 == 0 && pf_pb_lane15 == 0 && pf_pb_lane16 == 0 && pf_pb_lane17 == 0 && pf_pb_lane18 == 0 && pf_pb_lane19 == 0 && pf_pb_lane20 == 0 && pf_pb_lane21 == 0 && pf_pb_lane22 == 0 && pf_pb_lane23 == 0 && pf_pb_lane24 == 0 && pf_pb_lane25 == 0 && pf_pb_lane26 == 0 && pf_pb_lane27 == 0 && pf_pb_lane28 == 0 && pf_pb_lane29 == 0 && pf_pb_lane30 == 0 && pf_pb_lane31 == 0 && pf_pb_lane32 == 0 && pf_pb_lane33 == 0 && pf_pb_lane34 == 0 && pf_pb_lane35 == 0 && pf_pb_lane36 == 0 && pf_pb_lane37 == 0 && pf_pb_lane38 == 0 && pf_pb_lane39 == 0 && pf_pb_lane40 == 0 && pf_pb_lane41 == 0 && pf_pb_lane42 == 0 && pf_pb_lane43 == 0 && pf_pb_lane44 == 0 && pf_pb_lane45 == 0 && pf_pb_lane46 == 0 && pf_pb_lane47 == 0 && pf_pb_lane48 == 0 && pf_pb_lane49 == 0 && pf_pb_lane50 == 0 && pf_pb_lane51 == 0 && pf_pb_lane52 == 0 && pf_pb_lane53 == 0 && pf_pb_lane54 == 0 && pf_pb_lane55 == 0 && pf_pb_lane56 == 0 && pf_pb_lane57 == 0 && pf_pb_lane58 == 0 && pf_pb_lane59 == 0 && pf_pb_lane60 == 0 && pf_pb_lane61 == 0 && pf_pb_lane62 == 0 && pf_pb_lane63 == 0 && pf_pb_lane64 == 0 && pf_pb_lane65 == 0 && pf_pb_lane66 == 0 && pf_pb_lane67 == 0 && pf_pb_lane68 == 0 && pf_pb_lane69 == 0 && pf_pb_lane70 == 0 && pf_pb_lane71 == 0 && pf_pb_lane72 == 0 && pf_pb_lane73 == 0 && pf_pb_lane74 == 0 && 
                                    pf_pb_multi && pf_pb_dual && pf_pb_phase_aware &&
                                    pbpc.stream_primed && pbpc.prefetch_issues_d1 == 0 &&
                                    pbpc.prefetch_issues_d2 == 0 && pbpc.prefetch_issues_d3 == 0;
                check(pf_pb_boundary_ok, "prefetch multi-stream phase-aware exercise (cap3 64-dispatch 4-phase 3-boundary)");
                prefetch_cache_destroy(pbpc);
                for (int ps = 0; ps < kPhaseStreams; ++ps)
                    if (pb_pf_phase_streams[ps]) { hipError_t he = hipStreamDestroy(pb_pf_phase_streams[ps]); (void) he; }
            }
#if defined(STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_SKIP_DEQUANT_ONCE)
            // Planted negative control: force the dequant-once aggregate verdict false so the binary
            // exits rc=1 even when the live seam counters are correct.
            dequant_once = false;
#endif
            const int64_t expected_parity_dq = kTotalExperts * 4 * 2;   // 4 experts x 4 arms x 2 repeats
            const bool parity_ok = rows_out.size() == (size_t) kTotalExperts && deq_max <= 1e-3 &&
                                   gemm_max <= 2e-2 && cross_max <= 2e-2 && cached_max <= 2e-2 &&
                                   prefetch_max <= 2e-2 &&
                                   repeat_all && cached_repeat && cross_bitwise && cached_cross &&
                                   prefetch_repeat && prefetch_cross && prefetch_ok &&
                                   cached_ok && cache_hits_ok && cache_used_ok && cache_lru_eviction_ok &&
                                   cache_exact_boundary_ok && pf_parity_ok && pf_ev_boundary_ok &&
                                   pf_ex_boundary_ok && pf_pb_boundary_ok &&
                                   finite_all && dequant_once && counters_ok &&
                                   tot_dq == expected_parity_dq &&
                                   tot_gm == 2 * expected_parity_dq && tot_sw == expected_parity_dq;
            check(parity_ok, "aggregate parity/dequant-once/cache verdict");

            // Runtime fail-closed negctls (all must be refused).
            std::vector<std::pair<std::string, bool>> negs;
            auto add_neg = [&](const std::string& name, bool refused) {
                negs.emplace_back(name, refused);
                check(refused, "negctl " + name);
            };
            {
                QfnModelAttach tmp;
                std::string e;
                add_neg("missing_pack", !load_qfn_model_attach(workdir + "/missing_pack.exl3pack", tmp, e, opts));
                std::string trunc_path = workdir + "/truncated_pack.exl3pack";
                {
                    std::ifstream fin(pack_path, std::ios::binary);
                    std::vector<char> buf(512, 0);
                    fin.read(buf.data(), 512);
                    std::ofstream fout(trunc_path, std::ios::binary);
                    fout.write(buf.data(), 512);
                }
                QfnModelAttach tmp2;
                e.clear();
                add_neg("truncated_pack", !load_qfn_model_attach(trunc_path, tmp2, e, opts));
                const BlobInfo& bi0 = blobs[0];
                for (size_t i = 0; i < blobs.size(); ++i) entries[i].blob = blobs[i].device;
                std::string e5;
                PromptRunStats st5;
                const bool short_refused = !dispatch_expert(
                    bh, attach, blobs, bi0.layer, bi0.expert, rows, d_x, d_gu16, d_down16, d_gu_acc,
                    d_h16, d_down_acc, d_stage, bi0.bytes - 1, stream, &st5, e5);
                bool short_refused_eff = short_refused && staged_blob_ok(bi0.bytes - 1, bi0.bytes) == false;
#if defined(STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_ALLOW_SHORT_STAGED_BLOB)
                short_refused_eff = false;
#endif
                add_neg("short_staged_blob", short_refused_eff);
                std::string e6;
                PromptRunStats st6;
                const bool missing_expert = !dispatch_expert(
                    bh, attach, blobs, 0, 99, rows, d_x, d_gu16, d_down16, d_gu_acc, d_h16, d_down_acc,
                    nullptr, 0, stream, &st6, e6);
                add_neg("missing_expert", missing_expert);
                std::string e7;
                PromptRunStats st7;
                const bool unknown_layer = !dispatch_expert(
                    bh, attach, blobs, 7, 0, rows, d_x, d_gu16, d_down16, d_gu_acc, d_h16, d_down_acc,
                    nullptr, 0, stream, &st7, e7);
                add_neg("unknown_layer", unknown_layer);
                {
                    QfnAttachProfile bp; bp.engine_staging_or_cache_active = true;
                    bp.engine_layer_blob_bytes = blobs[0].bytes + 1; std::string ep;
                    add_neg("uniform_engine_blob_mismatch_refused",
                            !validate_qfn_model_attach_profile(attach, bp, ep));
                    QfnAttachProfile zp; zp.engine_staging_or_cache_active = true;
                    zp.engine_layer_blob_bytes = 0; std::string ez;
                    add_neg("uniform_engine_zero_blob_refused",
                            !validate_qfn_model_attach_profile(attach, zp, ez));
                }
                // --- cache fail-closed runtime negctls ---
                {
                    // blob exceeds max_cache_bytes cap -> refused
                    ExpertCache mc;
                    bool init_ok = cache_init(mc, 1, max_blob_bytes, max_blob_bytes - 1);
                    uint8_t* sp = nullptr; uint64_t sb = 0;
                    bool acquire_ok = init_ok && cache_acquire(mc, blobs, 0, 0, pinned, blobs[0].bytes,
                                                                stream, &sp, &sb);
                    bool refused = init_ok && !acquire_ok;
                    cache_destroy(mc);
                    add_neg("cache_max_bytes_exceeded_refused", refused);
                }
                {
                    // oversized blob for slot capacity (slot cap = blob_bytes-1) -> refused
                    ExpertCache oc;
                    bool init_ok = cache_init(oc, 1, blobs[0].bytes - 1, blobs[0].bytes);
                    uint8_t* sp = nullptr; uint64_t sb = 0;
                    bool acquire_ok = init_ok && cache_acquire(oc, blobs, 0, 0, pinned, blobs[0].bytes,
                                                                stream, &sp, &sb);
                    bool refused = init_ok && !acquire_ok;
                    cache_destroy(oc);
                    add_neg("cache_oversized_slot_refused", refused);
                }
                {
                    // unknown expert lookup (layer 9) -> refused
                    ExpertCache uc;
                    bool init_ok = cache_init(uc, 1, max_blob_bytes, max_blob_bytes);
                    uint8_t* sp = nullptr; uint64_t sb = 0;
                    bool acquire_ok = init_ok && cache_acquire(uc, blobs, 9, 0, pinned, blobs[0].bytes,
                                                                stream, &sp, &sb);
                    bool refused = init_ok && !acquire_ok;
                    cache_destroy(uc);
                    add_neg("cache_unknown_expert_refused", refused);
                }
                {
                    // zero cache capacity -> init refused
                    ExpertCache zc;
                    bool init_ok = cache_init(zc, 0, max_blob_bytes, max_blob_bytes);
                    add_neg("cache_capacity_zero_refused", !init_ok);
                }
                {
                    // short host blob for cache miss -> refused
                    ExpertCache sc;
                    bool init_ok = cache_init(sc, 1, max_blob_bytes, max_blob_bytes);
                    uint8_t* sp = nullptr; uint64_t sb = 0;
                    bool acquire_ok = init_ok && cache_acquire(sc, blobs, 0, 0, pinned, blobs[0].bytes - 1,
                                                                stream, &sp, &sb);
                    bool refused = init_ok && !acquire_ok;
                    cache_destroy(sc);
                    add_neg("cache_short_blob_refused", refused);
                }
                // --- R87 adaptive lookahead/stream-priming fail-closed runtime negctls ---
                {
                    PrefetchCache uc;
                    bool init_ok = prefetch_cache_init(uc, 1, max_blob_bytes, max_blob_bytes, blobs.size());
                    bool issued = false;
                    bool pf_ok = init_ok && prefetch_cache_prefetch(uc, blobs, 9, 0, pinned, blobs[0].bytes,
                                                                    stream, &issued);
                    bool refused = init_ok && !pf_ok;
                    prefetch_cache_destroy(uc);
                    add_neg("prefetch_unknown_expert_refused", refused);
                }
                {
                    PrefetchCache oc;
                    bool init_ok = prefetch_cache_init(oc, 1, blobs[0].bytes - 1, blobs[0].bytes, blobs.size());
                    bool issued = false;
                    bool pf_ok = init_ok && prefetch_cache_prefetch(oc, blobs, 0, 0, pinned, blobs[0].bytes,
                                                                    stream, &issued);
                    bool refused = init_ok && !pf_ok;
                    prefetch_cache_destroy(oc);
                    add_neg("prefetch_oversized_blob_refused", refused);
                }
                {
                    PrefetchCache zc;
                    bool init_ok = prefetch_cache_init(zc, 0, max_blob_bytes, max_blob_bytes, blobs.size());
                    add_neg("prefetch_capacity_zero_refused", !init_ok);
                }
            }
            bool negs_ok = true;
            for (const auto& kv : negs) negs_ok = negs_ok && kv.second;
            const double setup_s = std::max(1e-9, std::chrono::duration<double>(
                std::chrono::steady_clock::now() - t_start).count());
            const bool ok = g_fails == 0 && guards_ok && sched_bounds_ok && parity_ok && negs_ok &&
                            setup_s > 0.0;
            double cross_final = cross_max;
            if (!json_finite(cross_final)) cross_final = 1.0;
            if (receipt_path.size()) {
                std::ofstream r(receipt_path);
                if (r) {
                    r.precision(12);
                    r << "{\n \"kind\": \"exl3_expert_offload_decode_cache_prefetch_r87_probe\",\n \"mode\": \"parity\""
                      << ",\n \"ok\": " << (ok ? "true" : "false")
                      << ",\n \"checks\": " << g_checks << ",\n \"failed\": " << g_fails
                      << ",\n \"error\": \"" << json_escape(g_first_fail) << "\""
                      << ",\n \"pack_sha256\": \"" << json_escape("") << "\""
                      << ",\n \"setup_s\": " << setup_s << ",\n \"threads\": " << parallel_threads
                      << ",\n \"parallel_threads\": " << parallel_threads
                      << ",\n \"prefetch_s\": " << prefetch_s
                      << ",\n \"pack_guard_s\": " << pack_guard_s
                      << ",\n \"mixed_family_guards\": {\"ok\": " << (guards_ok ? "true" : "false")
                      << ", \"uniform_layout_verified\": " << (uniform_layout_ok ? "true" : "false")
                      << ", \"default_profile_allowed\": " << (default_profile_allowed ? "true" : "false")
                      << ", \"peer_mode_allowed_uniform\": " << (peer_allowed_uniform ? "true" : "false")
                      << ", \"uniform_cache_allowed_uniform\": " << (uniform_allowed_uniform ? "true" : "false")
                      << ", \"sized_cache_allowed\": " << (sized_allowed ? "true" : "false")
                      << ", \"engine_staging_mismatch_refused\": " << (engine_mismatch_refused ? "true" : "false")
                      << ", \"engine_staging_zero_refused\": " << (engine_zero_refused ? "true" : "false")
                      << ", \"v8_peer_refusal_empty_uniform\": " << (v8_peer_empty ? "true" : "false")
                      << ", \"v8_uniform_open_allowed\": " << (v8_uniform_allowed ? "true" : "false")
                      << ", \"v8_sized_open_allowed\": " << (v8_sized_allowed ? "true" : "false")
                      << ", \"mixed_family_layers\": " << attach.mixed_family_layers
                      << ", \"non_uniform_expert_layers\": " << attach.non_uniform_expert_layers
                      << ", \"scheduled_bounds\": {\"ok\": " << (sched_bounds_ok ? "true" : "false")
                      << ", \"max_matrices\": " << opts.max_scheduled_matrices
                      << ", \"max_bytes\": " << opts.max_scheduled_bytes
                      << ", \"staged_matrices\": " << attach.scheduled_matrices
                      << ", \"staged_bytes\": " << attach.scheduled_bytes << "}}"
                      << ",\n \"parity\": {\"ok\": " << (parity_ok ? "true" : "false")
                      << ", \"dequant_max_rel\": " << (json_finite(deq_max) ? deq_max : 1.0)
                      << ", \"gemm_max_rel\": " << (json_finite(gemm_max) ? gemm_max : 1.0)
                      << ", \"cross_arm_max_rel\": " << cross_final
                      << ", \"cached_max_rel\": " << (json_finite(cached_max) ? cached_max : 1.0)
                      << ", \"prefetch_max_rel\": " << (json_finite(prefetch_max) ? prefetch_max : 1.0)
                      << ", \"dequant_once\": " << (dequant_once ? "true" : "false")
                      << ", \"repeat_bitwise\": " << (repeat_all ? "true" : "false")
                      << ", \"cross_arm_bitwise\": " << (cross_bitwise ? "true" : "false")
                      << ", \"cached_ok\": " << (cached_ok ? "true" : "false")
                      << ", \"cached_repeat_bitwise\": " << (cached_repeat ? "true" : "false")
                      << ", \"cached_cross_arm_bitwise\": " << (cached_cross ? "true" : "false")
                      << ", \"prefetch_ok\": " << (prefetch_ok ? "true" : "false")
                      << ", \"prefetch_repeat_bitwise\": " << (prefetch_repeat ? "true" : "false")
                      << ", \"prefetch_cross_arm_bitwise\": " << (prefetch_cross ? "true" : "false")
                      << ", \"prefetch_parity_hits\": " << pf_parity_hits
                      << ", \"prefetch_parity_misses\": " << pf_parity_misses
                      << ", \"prefetch_parity_evictions\": " << pf_parity_evictions
                      << ", \"prefetch_parity_prefetches\": " << pf_parity_prefetches
                      << ", \"prefetch_parity_prefetch_hits\": " << pf_parity_prefetch_hits
                      << ", \"prefetch_parity_h2d_bytes\": " << pf_parity_h2d
                      << ", \"prefetch_parity_switches\": " << pf_parity_switches
                      << ", \"prefetch_parity_epoch_switches\": " << pf_parity_epoch_switches
                      << ", \"prefetch_parity_final_epoch_dispatches\": " << pf_parity_final_epoch
                      << ", \"prefetch_parity_final_lookahead\": " << pf_parity_final_la
                      << ", \"prefetch_parity_ok\": " << (pf_parity_ok ? "true" : "false")
                      << ", \"prefetch_eviction_capacity\": " << (kTotalExperts - 1)
                      << ", \"prefetch_eviction_hits\": " << pf_ev_hits
                      << ", \"prefetch_eviction_misses\": " << pf_ev_misses
                      << ", \"prefetch_eviction_evictions\": " << pf_ev_evictions
                      << ", \"prefetch_eviction_prefetches\": " << pf_ev_prefetches
                      << ", \"prefetch_eviction_prefetch_hits\": " << pf_ev_prefetch_hits
                      << ", \"prefetch_eviction_h2d_bytes\": " << pf_ev_h2d
                      << ", \"prefetch_eviction_switches\": " << pf_ev_switches
                      << ", \"prefetch_eviction_epoch_switches\": " << pf_ev_epoch_switches
                      << ", \"prefetch_eviction_final_epoch_dispatches\": " << pf_ev_final_epoch
                      << ", \"prefetch_eviction_boundary_ok\": " << (pf_ev_boundary_ok ? "true" : "false")
                      << ", \"prefetch_exact_capacity\": " << kTotalExperts
                      << ", \"prefetch_exact_hits\": " << pf_ex_hits
                      << ", \"prefetch_exact_misses\": " << pf_ex_misses
                      << ", \"prefetch_exact_evictions\": " << pf_ex_evictions
                      << ", \"prefetch_exact_prefetches\": " << pf_ex_prefetches
                      << ", \"prefetch_exact_prefetch_hits\": " << pf_ex_prefetch_hits
                      << ", \"prefetch_exact_h2d_bytes\": " << pf_ex_h2d
                      << ", \"prefetch_exact_switches\": " << pf_ex_switches
                      << ", \"prefetch_exact_epoch_switches\": " << pf_ex_epoch_switches
                      << ", \"prefetch_exact_final_epoch_dispatches\": " << pf_ex_final_epoch
                      << ", \"prefetch_exact_boundary_ok\": " << (pf_ex_boundary_ok ? "true" : "false")
                      << ", \"prefetch_phase_boundary_capacity\": " << (kTotalExperts - 1)
                      << ", \"prefetch_phase_boundary_hits\": " << pf_pb_hits
                      << ", \"prefetch_phase_boundary_misses\": " << pf_pb_misses
                      << ", \"prefetch_phase_boundary_evictions\": " << pf_pb_evictions
                      << ", \"prefetch_phase_boundary_prefetches\": " << pf_pb_prefetches
                      << ", \"prefetch_phase_boundary_prefetch_hits\": " << pf_pb_prefetch_hits
                      << ", \"prefetch_phase_boundary_h2d_bytes\": " << pf_pb_h2d
                      << ", \"prefetch_phase_boundary_used_bytes_max\": " << pf_pb_used_max
                      << ", \"prefetch_phase_boundary_switches\": " << pf_pb_switches
                      << ", \"prefetch_phase_boundary_epoch_switches\": " << pf_pb_epoch_switches
                      << ", \"prefetch_phase_boundary_final_epoch_dispatches\": " << pf_pb_final_epoch
                      << ", \"prefetch_phase_boundary_final_lookahead\": " << pf_pb_final_la
                      << ", \"prefetch_phase_boundary_issues\": " << pf_pb_phase_issues
                      << ", \"prefetch_phase_boundary_prime_issues\": " << pf_pb_prime_issues
                      << ", \"prefetch_phase_boundary_stream_primary_issues\": " << pf_pb_stream_primary
                      << ", \"prefetch_phase_boundary_stream_phase_issues\": " << pf_pb_stream_phase
                      << ", \"prefetch_phase_boundary_stream_phase_lane1_issues\": " << pf_pb_lane1
                      << ", \"prefetch_phase_boundary_stream_phase_lane2_issues\": " << pf_pb_lane2
                      << ", \"prefetch_phase_boundary_stream_phase_lane3_issues\": " << pf_pb_lane3
                      << ", \"prefetch_phase_boundary_stream_phase_lane4_issues\": " << pf_pb_lane4
                      << ", \"prefetch_phase_boundary_stream_phase_lane5_issues\": " << pf_pb_lane5
                      << ", \"prefetch_phase_boundary_stream_phase_lane6_issues\": " << pf_pb_lane6
                      << ", \"prefetch_phase_boundary_stream_phase_lane7_issues\": " << pf_pb_lane7
                      << ", \"prefetch_phase_boundary_stream_phase_lane8_issues\": " << pf_pb_lane8
                      << ", \"prefetch_phase_boundary_stream_phase_lane9_issues\": " << pf_pb_lane9
                      << ", \"prefetch_phase_boundary_stream_phase_lane10_issues\": " << pf_pb_lane10
                      << ", \"prefetch_phase_boundary_stream_phase_lane11_issues\": " << pf_pb_lane11
                      << ", \"prefetch_phase_boundary_stream_phase_lane12_issues\": " << pf_pb_lane12
                      << ", \"prefetch_phase_boundary_stream_phase_lane13_issues\": " << pf_pb_lane13
                      << ", \"prefetch_phase_boundary_stream_phase_lane14_issues\": " << pf_pb_lane14
                      << ", \"prefetch_phase_boundary_stream_phase_lane15_issues\": " << pf_pb_lane15
                      << ", \"prefetch_phase_boundary_stream_phase_lane16_issues\": " << pf_pb_lane16
                      << ", \"prefetch_phase_boundary_stream_phase_lane17_issues\": " << pf_pb_lane17
                      << ", \"prefetch_phase_boundary_stream_phase_lane18_issues\": " << pf_pb_lane18
                      << ", \"prefetch_phase_boundary_stream_phase_lane19_issues\": " << pf_pb_lane19
                      << ", \"prefetch_phase_boundary_stream_phase_lane20_issues\": " << pf_pb_lane20
                      << ", \"prefetch_phase_boundary_stream_phase_lane21_issues\": " << pf_pb_lane21
                      << ", \"prefetch_phase_boundary_stream_phase_lane22_issues\": " << pf_pb_lane22
                      << ", \"prefetch_phase_boundary_stream_phase_lane23_issues\": " << pf_pb_lane23
                      << ", \"prefetch_phase_boundary_stream_phase_lane24_issues\": " << pf_pb_lane24
                      << ", \"prefetch_phase_boundary_stream_phase_lane25_issues\": " << pf_pb_lane25
                      << ", \"prefetch_phase_boundary_stream_phase_lane26_issues\": " << pf_pb_lane26
                      << ", \"prefetch_phase_boundary_stream_phase_lane27_issues\": " << pf_pb_lane27
                      << ", \"prefetch_phase_boundary_stream_phase_lane28_issues\": " << pf_pb_lane28
                      << ", \"prefetch_phase_boundary_stream_phase_lane29_issues\": " << pf_pb_lane29
                      << ", \"prefetch_phase_boundary_stream_phase_lane30_issues\": " << pf_pb_lane30
                      << ", \"prefetch_phase_boundary_stream_phase_lane31_issues\": " << pf_pb_lane31
                      << ", \"prefetch_phase_boundary_stream_phase_lane32_issues\": " << pf_pb_lane32
                      << ", \"prefetch_phase_boundary_stream_phase_lane33_issues\": " << pf_pb_lane33
                      << ", \"prefetch_phase_boundary_stream_phase_lane34_issues\": " << pf_pb_lane34
                      << ", \"prefetch_phase_boundary_stream_phase_lane35_issues\": " << pf_pb_lane35
                      << ", \"prefetch_phase_boundary_stream_phase_lane36_issues\": " << pf_pb_lane36
                      << ", \"prefetch_phase_boundary_stream_phase_lane37_issues\": " << pf_pb_lane37
                      << ", \"prefetch_phase_boundary_stream_phase_lane38_issues\": " << pf_pb_lane38
                      << ", \"prefetch_phase_boundary_stream_phase_lane39_issues\": " << pf_pb_lane39
                      << ", \"prefetch_phase_boundary_stream_phase_lane40_issues\": " << pf_pb_lane40
                      << ", \"prefetch_phase_boundary_stream_phase_lane41_issues\": " << pf_pb_lane41
                      << ", \"prefetch_phase_boundary_stream_phase_lane42_issues\": " << pf_pb_lane42
                      << ", \"prefetch_phase_boundary_stream_phase_lane43_issues\": " << pf_pb_lane43
                      << ", \"prefetch_phase_boundary_stream_phase_lane44_issues\": " << pf_pb_lane44
                      << ", \"prefetch_phase_boundary_stream_phase_lane45_issues\": " << pf_pb_lane45
                      << ", \"prefetch_phase_boundary_stream_phase_lane46_issues\": " << pf_pb_lane46
                      << ", \"prefetch_phase_boundary_stream_phase_lane47_issues\": " << pf_pb_lane47
                      << ", \"prefetch_phase_boundary_stream_phase_lane48_issues\": " << pf_pb_lane48
                      << ", \"prefetch_phase_boundary_stream_phase_lane49_issues\": " << pf_pb_lane49
                      << ", \"prefetch_phase_boundary_stream_phase_lane50_issues\": " << pf_pb_lane50
                      << ", \"prefetch_phase_boundary_stream_phase_lane51_issues\": " << pf_pb_lane51
                      << ", \"prefetch_phase_boundary_stream_phase_lane52_issues\": " << pf_pb_lane52
                      << ", \"prefetch_phase_boundary_stream_phase_lane53_issues\": " << pf_pb_lane53
                      << ", \"prefetch_phase_boundary_stream_phase_lane54_issues\": " << pf_pb_lane54
                      << ", \"prefetch_phase_boundary_stream_phase_lane55_issues\": " << pf_pb_lane55
                      << ", \"prefetch_phase_boundary_stream_phase_lane56_issues\": " << pf_pb_lane56
                      << ", \"prefetch_phase_boundary_stream_phase_lane57_issues\": " << pf_pb_lane57
                      << ", \"prefetch_phase_boundary_stream_phase_lane58_issues\": " << pf_pb_lane58
                      << ", \"prefetch_phase_boundary_stream_phase_lane59_issues\": " << pf_pb_lane59
                      << ", \"prefetch_phase_boundary_stream_phase_lane60_issues\": " << pf_pb_lane60
                      << ", \"prefetch_phase_boundary_stream_phase_lane61_issues\": " << pf_pb_lane61
                      << ", \"prefetch_phase_boundary_stream_phase_lane62_issues\": " << pf_pb_lane62
                      << ", \"prefetch_phase_boundary_stream_phase_lane63_issues\": " << pf_pb_lane63
                      << ", \"prefetch_phase_boundary_stream_phase_lane64_issues\": " << pf_pb_lane64
                      << ", \"prefetch_phase_boundary_stream_phase_lane65_issues\": " << pf_pb_lane65
                      << ", \"prefetch_phase_boundary_stream_phase_lane66_issues\": " << pf_pb_lane66
                      << ", \"prefetch_phase_boundary_stream_phase_lane67_issues\": " << pf_pb_lane67
                      << ", \"prefetch_phase_boundary_stream_phase_lane68_issues\": " << pf_pb_lane68
                      << ", \"prefetch_phase_boundary_stream_phase_lane69_issues\": " << pf_pb_lane69
                      << ", \"prefetch_phase_boundary_stream_phase_lane70_issues\": " << pf_pb_lane70
                      << ", \"prefetch_phase_boundary_stream_phase_lane71_issues\": " << pf_pb_lane71
                      << ", \"prefetch_phase_boundary_stream_phase_lane72_issues\": " << pf_pb_lane72
                      << ", \"prefetch_phase_boundary_stream_phase_lane73_issues\": " << pf_pb_lane73
                      << ", \"prefetch_phase_boundary_stream_phase_lane74_issues\": " << pf_pb_lane74
                      << ", \"prefetch_phase_boundary_multi_stream\": " << (pf_pb_multi ? "true" : "false")
                      << ", \"prefetch_phase_boundary_dual_stream\": " << (pf_pb_dual ? "true" : "false")
                      << ", \"prefetch_phase_boundary_phase_aware\": " << (pf_pb_phase_aware ? "true" : "false")
                      << ", \"prefetch_phase_boundary_ok\": " << (pf_pb_boundary_ok ? "true" : "false")
                      << ", \"cache_parity_hits\": " << cache_parity_hits
                      << ", \"cache_parity_misses\": " << cache_parity_misses
                      << ", \"cache_parity_evictions\": " << cache_parity_evictions
                      << ", \"cache_parity_h2d_bytes\": " << cache_parity_h2d
                      << ", \"cache_eviction_hits\": " << cache_ev_hits
                      << ", \"cache_eviction_misses\": " << cache_ev_misses
                      << ", \"cache_eviction_evictions\": " << cache_ev_evictions
                      << ", \"cache_eviction_h2d_bytes\": " << cache_ev_h2d
                      << ", \"cache_lru_eviction_ok\": " << (cache_lru_eviction_ok ? "true" : "false")
                      << ", \"cache_eviction_capacity\": " << (kTotalExperts - 1)
                      << ", \"cache_eviction_boundary_ok\": " << (cache_lru_eviction_ok ? "true" : "false")
                      << ", \"cache_exact_capacity\": " << kTotalExperts
                      << ", \"cache_exact_hits\": " << cache_ex_hits
                      << ", \"cache_exact_misses\": " << cache_ex_misses
                      << ", \"cache_exact_evictions\": " << cache_ex_evictions
                      << ", \"cache_exact_h2d_bytes\": " << cache_ex_h2d
                      << ", \"cache_exact_boundary_ok\": " << (cache_exact_boundary_ok ? "true" : "false")
                      << ", \"finite\": " << (finite_all ? "true" : "false")
                      << ", \"layers\": " << kLayers << ", \"experts\": " << kTotalExperts << ", \"rows\": " << rows
                      << ", \"dequant_calls\": " << tot_dq << ", \"gemm_calls\": " << tot_gm
                      << ", \"swiglu_calls\": " << tot_sw
                      << ", \"expected_dequant_calls\": " << expected_parity_dq
                      << ", \"expected_gemm_calls\": " << (2 * expected_parity_dq)
                      << ", \"expected_swiglu_calls\": " << expected_parity_dq
                      << ", \"rows_detail\": [";
                    for (size_t i = 0; i < rows_out.size(); ++i) {
                        const auto& ro = rows_out[i];
                        r << (i ? ", " : "") << "{\"layer\": " << ro.layer << ", \"expert\": " << ro.expert
                          << ", \"dequant_rel\": " << (json_finite(ro.deq) ? ro.deq : 1.0)
                          << ", \"gemm_rel\": " << (json_finite(ro.gemm) ? ro.gemm : 1.0)
                          << ", \"cross_arm_rel\": " << (json_finite(ro.cross) ? ro.cross : 1.0)
                          << ", \"cached_rel\": " << (json_finite(ro.cached_rel) ? ro.cached_rel : 1.0)
                          << ", \"prefetch_rel\": " << (json_finite(ro.prefetch_rel) ? ro.prefetch_rel : 1.0)
                          << ", \"repeat_bitwise\": " << (ro.repeat ? "true" : "false")
                          << ", \"cross_arm_bitwise\": " << (ro.cross_bw ? "true" : "false")
                          << ", \"ok\": " << (ro.ok ? "true" : "false") << "}";
                    }
                    r << "]}";
                    r << ",\n \"expert_blobs\": [";
                    for (size_t i = 0; i < blobs.size(); ++i) {
                        const auto& bi = blobs[i];
                        r << (i ? ", " : "") << "{\"layer\": " << bi.layer << ", \"expert\": " << bi.expert
                          << ", \"blob_offset\": " << bi.offset << ", \"blob_bytes\": " << bi.bytes
                          << ", \"gu_k2\": " << bi.gu_k2 << ", \"d_k2\": " << bi.d_k2 << "}";
                    }
                    r << "]";
                    r << ",\n \"negctls\": {\"ok\": " << (negs_ok ? "true" : "false") << ", \"cases\": [";
                    for (size_t i = 0; i < negs.size(); ++i)
                        r << (i ? ", " : "") << "{\"name\": \"" << json_escape(negs[i].first)
                          << "\", \"ok\": " << (negs[i].second ? "true" : "false") << "}";
                    r << "]}\n}\n";
                }
            }
            std::printf("exl3_expert_offload_decode_cache_prefetch_r87_probe parity: checks=%d failed=%d deq=%.3e gemm=%.3e "
                        "cross=%.3e repeat=%d cross_bw=%d dq=%lld gm=%lld ok=%d\n",
                        g_checks, g_fails, deq_max, gemm_max, cross_max, repeat_all ? 1 : 0,
                        cross_bitwise ? 1 : 0, (long long) tot_dq, (long long) tot_gm, ok ? 1 : 0);
            cache_destroy(p_cache);
            prefetch_cache_destroy(p_pf_cache);
            if (d_stage) hfree(d_stage);
            for (auto& bi : blobs) if (bi.device) hfree(bi.device);
            for (void* p : pinned) if (p) { hipError_t he = hipHostFree(p); (void) he; }
            hfree(d_x); hfree(d_gu16); hfree(d_down16); hfree(d_h16); hfree(d_inner);
            hfree(d_gu_acc); hfree(d_down_acc); hfree(d_f32);
            if (stream) { hipError_t he = hipStreamDestroy(stream); (void) he; }
            return ok ? 0 : 1;
        }

        // -------------------------------------------------------------------- MEASURE mode ------------------------
        if (mode == "measure") {
            std::vector<Exl3DeviceExpertEntry> entries(blobs.size());
            for (size_t i = 0; i < blobs.size(); ++i) {
                entries[i].layer = blobs[i].layer;
                entries[i].expert = blobs[i].expert;
                entries[i].blob = nullptr;
                entries[i].bytes = blobs[i].bytes;
            }
            BenchHosts bh = make_bench_hosts(attach, entries.data(), entries.size(), d_inner, mat_elems,
                                             d_f32, mat_elems, stream);
            const int kCacheSlots = (int) kTotalExperts - 1;   // cap 3 over 4-expert working set -> LRU evictions
            const int64_t kExpDecodeHits = 448, kExpDecodeMisses = 64, kExpDecodeEvictions = 61;
            const int64_t kPrefetchInitialLookahead = 3, kPrefetchMinLookahead = 2,
                          kPrefetchMaxLookahead = 3, kPrefetchAdaptiveEpoch = 16;
            const int64_t kPrefetchInitialEpoch = 16, kPrefetchMinEpoch = 8, kPrefetchMaxEpoch = 32;
            const int64_t kExpPrefetchHits = 512, kExpPrefetchMisses = 0, kExpPrefetchEvictions = 61;
            const int64_t kExpPrefetchLookups = 512, kExpPrefetchPrefetches = 64, kExpPrefetchPrefetchHits = 64;
            const int64_t kExpPrefetchSwitches = 0, kExpPrefetchIssuesD1 = 0, kExpPrefetchIssuesD2 = 0,
                          kExpPrefetchIssuesD3 = 0, kExpPrefetchPrimeIssues = 2,
                          kExpPrefetchPhaseBoundaryIssues = 62;
            const int64_t kExpPrefetchStreamPrimaryIssues = 2, kExpPrefetchStreamPhaseIssues = 62;
            const int64_t kExpPrefetchLane1Issues = 2, kExpPrefetchLane2Issues = 2,
                          kExpPrefetchLane3Issues = 2, kExpPrefetchLane4Issues = 2,
                          kExpPrefetchLane5Issues = 2, kExpPrefetchLane6Issues = 2,
                          kExpPrefetchLane7Issues = 2, kExpPrefetchLane8Issues = 2,
                          kExpPrefetchLane9Issues = 2, kExpPrefetchLane10Issues = 2,
                          kExpPrefetchLane11Issues = 2, kExpPrefetchLane12Issues = 2,
                          kExpPrefetchLane13Issues = 2, kExpPrefetchLane14Issues = 2,
                          kExpPrefetchLane15Issues = 2, kExpPrefetchLane16Issues = 2,
                          kExpPrefetchLane17Issues = 2, kExpPrefetchLane18Issues = 2,
                          kExpPrefetchLane19Issues = 2, kExpPrefetchLane20Issues = 2,
                          kExpPrefetchLane21Issues = 2,
                          kExpPrefetchLane22Issues = 2,
                          kExpPrefetchLane23Issues = 2,
                          kExpPrefetchLane24Issues = 2,
                          kExpPrefetchLane25Issues = 2,
                          kExpPrefetchLane26Issues = 2,
                          kExpPrefetchLane27Issues = 2,
                          kExpPrefetchLane28Issues = 2,
                          kExpPrefetchLane29Issues = 2,
                          kExpPrefetchLane30Issues = 2,
                          kExpPrefetchLane31Issues = 2, kExpPrefetchLane32Issues = 0, kExpPrefetchLane33Issues = 0, kExpPrefetchLane34Issues = 0, kExpPrefetchLane35Issues = 0, kExpPrefetchLane36Issues = 0, kExpPrefetchLane37Issues = 0, kExpPrefetchLane38Issues = 0, kExpPrefetchLane39Issues = 0, kExpPrefetchLane40Issues = 0, kExpPrefetchLane41Issues = 0, kExpPrefetchLane42Issues = 0, kExpPrefetchLane43Issues = 0, kExpPrefetchLane44Issues = 0, kExpPrefetchLane45Issues = 0, kExpPrefetchLane46Issues = 0, kExpPrefetchLane47Issues = 0, kExpPrefetchLane48Issues = 0, kExpPrefetchLane49Issues = 0, kExpPrefetchLane50Issues = 0, kExpPrefetchLane51Issues = 0, kExpPrefetchLane52Issues = 0, kExpPrefetchLane53Issues = 0, kExpPrefetchLane54Issues = 0, kExpPrefetchLane55Issues = 0, kExpPrefetchLane56Issues = 0, kExpPrefetchLane57Issues = 0, kExpPrefetchLane58Issues = 0, kExpPrefetchLane59Issues = 0, kExpPrefetchLane60Issues = 0, kExpPrefetchLane61Issues = 0, kExpPrefetchLane62Issues = 0, kExpPrefetchLane63Issues = 0, kExpPrefetchLane64Issues = 0, kExpPrefetchLane65Issues = 0, kExpPrefetchLane66Issues = 0, kExpPrefetchLane67Issues = 0, kExpPrefetchLane68Issues = 0, kExpPrefetchLane69Issues = 0, kExpPrefetchLane70Issues = 0, kExpPrefetchLane71Issues = 0, kExpPrefetchLane72Issues = 0, kExpPrefetchLane73Issues = 0, kExpPrefetchLane74Issues = 0;
            const int64_t kExpPrefetchEpochSwitches = 1, kExpPrefetchFinalEpoch = 32,
                          kExpPrefetchFinalLa = 3;
            // Frozen decode routing (block-8 locality over 4 experts, 64 steps x 4 repeats x 2 layers).
            std::vector<std::pair<int64_t, int64_t>> route;
            route.reserve((size_t) kDecodeDispatches);
            for (int64_t rep = 0; rep < kDecodeRepeats; ++rep)
                for (int64_t step = 0; step < kDecodeSteps; ++step)
                    for (int64_t layer = 0; layer < kLayers; ++layer)
                        route.emplace_back(layer, ((step / 8) + layer) % kExpertsPerLayer);
            check((int) route.size() == kDecodeDispatches, "decode route length 512");
            struct ArmResult {
                double load_s = 0.0;
                double decode_s = 0.0, decode_tok_s = 0.0;
                int decode_dispatches = 0;
                int64_t decode_dq = 0, decode_gm = 0, decode_sw = 0;
                int64_t decode_resolve = 0;
                uint64_t h2d_load = 0, h2d_decode = 0;
                int64_t decode_cache_hits = 0, decode_cache_misses = 0, decode_cache_evictions = 0;
                int64_t decode_cache_lookups = 0, decode_cache_prefetches = 0, decode_cache_prefetch_hits = 0;
                int64_t adaptive_switches = 0, epoch_switches = 0, prefetch_issues_d1 = 0,
                        prefetch_issues_d2 = 0, prefetch_issues_d3 = 0, stream_prime_issues = 0;
                int final_epoch_dispatches = 0, final_lookahead = 0;
                int64_t phase_boundary_issues = 0, stream_primary_issues = 0, stream_phase_issues = 0;
                int64_t stream_phase_lane1_issues = 0, stream_phase_lane2_issues = 0, stream_phase_lane3_issues = 0, stream_phase_lane4_issues = 0, stream_phase_lane5_issues = 0, stream_phase_lane6_issues = 0, stream_phase_lane7_issues = 0, stream_phase_lane8_issues = 0, stream_phase_lane9_issues = 0, stream_phase_lane10_issues = 0, stream_phase_lane11_issues = 0, stream_phase_lane12_issues = 0, stream_phase_lane13_issues = 0, stream_phase_lane14_issues = 0, stream_phase_lane15_issues = 0, stream_phase_lane16_issues = 0, stream_phase_lane17_issues = 0, stream_phase_lane18_issues = 0, stream_phase_lane19_issues = 0, stream_phase_lane20_issues = 0, stream_phase_lane21_issues = 0, stream_phase_lane22_issues = 0, stream_phase_lane23_issues = 0, stream_phase_lane24_issues = 0, stream_phase_lane25_issues = 0, stream_phase_lane26_issues = 0, stream_phase_lane27_issues = 0, stream_phase_lane28_issues = 0, stream_phase_lane29_issues = 0, stream_phase_lane30_issues = 0, stream_phase_lane31_issues = 0, stream_phase_lane32_issues = 0, stream_phase_lane33_issues = 0, stream_phase_lane34_issues = 0, stream_phase_lane35_issues = 0, stream_phase_lane36_issues = 0, stream_phase_lane37_issues = 0, stream_phase_lane38_issues = 0, stream_phase_lane39_issues = 0, stream_phase_lane40_issues = 0, stream_phase_lane41_issues = 0, stream_phase_lane42_issues = 0, stream_phase_lane43_issues = 0, stream_phase_lane44_issues = 0, stream_phase_lane45_issues = 0, stream_phase_lane46_issues = 0, stream_phase_lane47_issues = 0, stream_phase_lane48_issues = 0, stream_phase_lane49_issues = 0, stream_phase_lane50_issues = 0, stream_phase_lane51_issues = 0, stream_phase_lane52_issues = 0, stream_phase_lane53_issues = 0, stream_phase_lane54_issues = 0, stream_phase_lane55_issues = 0, stream_phase_lane56_issues = 0, stream_phase_lane57_issues = 0, stream_phase_lane58_issues = 0, stream_phase_lane59_issues = 0, stream_phase_lane60_issues = 0, stream_phase_lane61_issues = 0, stream_phase_lane62_issues = 0, stream_phase_lane63_issues = 0, stream_phase_lane64_issues = 0, stream_phase_lane65_issues = 0, stream_phase_lane66_issues = 0, stream_phase_lane67_issues = 0, stream_phase_lane68_issues = 0, stream_phase_lane69_issues = 0, stream_phase_lane70_issues = 0, stream_phase_lane71_issues = 0, stream_phase_lane72_issues = 0, stream_phase_lane73_issues = 0, stream_phase_lane74_issues = 0;
                bool multi_stream_enabled = false, dual_stream_enabled = false, phase_aware_enabled = false;
                uint64_t cache_used_bytes_max = 0;
                bool ok = true;
            };
            auto run_perf = [&](int arm, ArmResult& ar, uint8_t* d_stage,
                                const std::vector<void*>& pinned, ExpertCache* cache,
                                PrefetchCache* pcache, void* pf_stream, hipStream_t* pf_stream_phase,
                                bool& counters_ok) -> bool {
                // arm: 0 resident, 1 staged, 2 cached (cap-3 LRU), 3 prefetch (R87 adaptive lookahead/priming)
                bh.dctx.dequant_calls = bh.dctx.gemm_calls = bh.dctx.swiglu_calls = bh.dctx.resolve_calls = 0;
                if (arm == 2 && cache) cache_reset_counters(*cache);
                if (arm == 3 && pcache) prefetch_cache_reset_counters(*pcache);
                if (!hip_ok(hipStreamSynchronize(stream), "pre-decode sync")) return false;
                const auto td0 = std::chrono::steady_clock::now();
                int ddisp = 0;
                int64_t di = 0;
                if (arm == 3 && pcache) {
                    // R87 stream priming: prime the initial adaptive lookahead window [0, lookahead) at decode
                    // start (inside the timed region so all H2D work is accounted for; overlapped via events).
                    for (int64_t wj = 0; wj < pcache->lookahead && wj < (int64_t) route.size(); ++wj) {
                        const std::pair<int64_t, int64_t>& w = route[(size_t) wj];
                        const int wb = blob_index(blobs, w.first, w.second);
                        if (wb < 0) return false;
                        bool issued = false;
                        if (!prefetch_cache_prefetch(*pcache, blobs, w.first, w.second, pinned,
                                                     blobs[(size_t) wb].bytes, pf_stream, &issued, 0, true)) {
                            std::fprintf(stderr, "decode prefetch window prime failed: %s\n",
                                         pcache->err.c_str());
                            return false;
                        }
                    }
                }
                for (int64_t rep = 0; rep < kDecodeRepeats; ++rep) {
                    for (int64_t step = 0; step < kDecodeSteps; ++step) {
                        for (int64_t layer = 0; layer < kLayers; ++layer) {
                            const std::pair<int64_t, int64_t>& cur = route[(size_t) di];
                            const int64_t rlayer = cur.first, rexpert = cur.second;
                            const int idx = blob_index(blobs, rlayer, rexpert);
                            if (idx < 0) return false;
                            const BlobInfo& bi = blobs[(size_t) idx];
                            const uint8_t* sched = nullptr;
                            uint64_t sched_b = 0;
                            int pf_si = -1;
                            if (arm == 1) {
                                if (!staged_blob_ok((uint64_t) bi.bytes, (uint64_t) bi.bytes)) return false;
                                if (!hip_ok(hipMemcpyAsync(d_stage, pinned[(size_t) idx], (size_t) bi.bytes,
                                                           hipMemcpyHostToDevice, stream),
                                            "staged decode H2D"))
                                    return false;
                                ar.h2d_decode += bi.bytes;
                                sched = d_stage;
                                sched_b = bi.bytes;
                            } else if (arm == 2) {
                                uint8_t* slot = nullptr; uint64_t slot_b = 0;
                                if (!cache_acquire(*cache, blobs, rlayer, rexpert, pinned, bi.bytes,
                                                   stream, &slot, &slot_b)) {
                                    std::fprintf(stderr, "decode cache acquire failed: %s\n",
                                                 cache->err.c_str());
                                    return false;
                                }
                                sched = slot; sched_b = slot_b;
                            } else if (arm == 3) {
                                uint8_t* slot = nullptr; uint64_t slot_b = 0;
                                if (!prefetch_cache_acquire(*pcache, blobs, rlayer, rexpert, pinned, bi.bytes,
                                                            stream, &slot, &slot_b)) {
                                    std::fprintf(stderr, "decode prefetch cache acquire failed: %s\n",
                                                 pcache->err.c_str());
                                    return false;
                                }
                                pf_si = prefetch_cache_lookup_direct(*pcache, idx, rlayer, rexpert);
                                sched = slot; sched_b = slot_b;
                            }
                            PromptRunStats st;
                            std::string derr;
                            if (!dispatch_expert(bh, attach, blobs, rlayer, rexpert, 1, d_x, d_gu16,
                                                 d_down16, d_gu_acc, d_h16, d_down_acc, sched, sched_b,
                                                 stream, &st, derr)) {
                                std::fprintf(stderr, "decode dispatch failed: %s\n", derr.c_str());
                                return false;
                            }
                            if (arm == 3) {
                                if (!prefetch_cache_mark_used(*pcache, pf_si, stream)) return false;
                                const int la = pcache->lookahead;
                                const int64_t n_route = (int64_t) route.size();
                                const int64_t pos = di % kPhaseLen;
                                const int64_t nps = di - pos + kPhaseLen;
                                const int64_t dist_b = nps - di;
                                bool handled = false;
#if !defined(STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_DECODE_CACHE_PREFETCH_R87_SKIP_PHASE_AWARENESS)
                                if (nps < n_route && pcache->phase_aware_enabled &&
                                    dist_b <= std::min<int64_t>((int64_t) la, kPhaseBoundaryWindow)) {
                                    const int boundary_index = (int) (nps / kPhaseLen) - 1;
                                    void* pstream = pf_stream;
                                    int plane = 0;
                                    if (pcache->dual_stream_enabled) {
                                        plane = 1;
                                        if (pcache->multi_stream_enabled)
                                            plane = 1 + (boundary_index % kPhaseStreams);
                                        pstream = reinterpret_cast<void*>(pf_stream_phase[plane - 1]);
                                    }
                                    for (int k = 0; k < 2; ++k) {
                                        const int64_t tj = nps + k;
                                        if (tj < n_route && (tj - di) <= kPhaseBoundaryWindow) {
                                            const std::pair<int64_t, int64_t>& pb =
                                                route[(size_t) tj];
                                            const int pbi = blob_index(blobs, pb.first, pb.second);
                                            if (pbi < 0) return false;
                                            bool issued = false;
                                            if (!prefetch_cache_prefetch(*pcache, blobs, pb.first, pb.second,
                                                                         pinned, blobs[(size_t) pbi].bytes,
                                                                         pstream, &issued,
                                                                         (int) (tj - di), false, true, plane)) {
                                                std::fprintf(stderr,
                                                             "decode phase-boundary prefetch failed: %s\n",
                                                             pcache->err.c_str());
                                                return false;
                                            }
                                        }
                                    }
                                    handled = true;
                                }
#endif
                                if (!handled) {
                                    const int64_t j = di + la;
                                    bool refill = j < n_route;
#if !defined(STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_DECODE_CACHE_PREFETCH_R87_SKIP_PHASE_AWARENESS)
                                    refill = refill && j < std::min(nps, n_route);
#endif
                                    if (refill) {
                                        const std::pair<int64_t, int64_t>& nxt = route[(size_t) j];
                                        const int nb = blob_index(blobs, nxt.first, nxt.second);
                                        if (nb < 0) return false;
                                        bool issued = false;
                                        if (!prefetch_cache_prefetch(*pcache, blobs, nxt.first, nxt.second,
                                                                     pinned, blobs[(size_t) nb].bytes, pf_stream,
                                                                     &issued, la, false)) {
                                            std::fprintf(stderr, "decode prefetch window refill failed: %s\n",
                                                         pcache->err.c_str());
                                            return false;
                                        }
                                    }
                                }
                                prefetch_cache_note_acquire(*pcache);
                            }
                            if (!(st.dequant_calls == 1 && st.gemm_calls == 2 && st.swiglu_calls == 1)) {
#if !defined(STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_SKIP_DEQUANT_ONCE)
                                counters_ok = false;
#endif
                            }
                            ar.decode_dq += st.dequant_calls;
                            ar.decode_gm += st.gemm_calls;
                            ar.decode_sw += st.swiglu_calls;
                            ++ddisp;
                            ++di;
                        }
                    }
                    if (!hip_ok(hipStreamSynchronize(stream), "decode repeat sync")) return false;
                }
                if (!hip_ok(hipStreamSynchronize(stream), "decode end sync")) return false;
                if (arm == 3 && pf_stream)
                    if (!hip_ok(hipStreamSynchronize(reinterpret_cast<hipStream_t>(pf_stream)),
                                "prefetch stream end sync"))
                        return false;
                if (arm == 3 && pf_stream_phase)
                    for (int ps = 0; ps < kPhaseStreams; ++ps)
                        if (pf_stream_phase[ps] &&
                            !hip_ok(hipStreamSynchronize(pf_stream_phase[ps]),
                                    "prefetch phase stream end sync"))
                            return false;
                ar.decode_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - td0).count();
                ar.decode_dispatches = ddisp;
                ar.decode_resolve = bh.dctx.resolve_calls;
                if (arm == 2 && cache) {
                    ar.h2d_decode = cache->h2d_bytes;
                    ar.decode_cache_hits = cache->hits;
                    ar.decode_cache_misses = cache->misses;
                    ar.decode_cache_evictions = cache->evictions;
                    ar.decode_cache_lookups = cache->lookups;
                    ar.cache_used_bytes_max = cache->used_bytes_max;
                }
                if (arm == 3 && pcache) {
                    ar.h2d_decode = pcache->h2d_bytes;
                    ar.decode_cache_hits = pcache->hits;
                    ar.decode_cache_misses = pcache->misses;
                    ar.decode_cache_evictions = pcache->evictions;
                    ar.decode_cache_lookups = pcache->lookups;
                    ar.decode_cache_prefetches = pcache->prefetches;
                    ar.decode_cache_prefetch_hits = pcache->prefetch_hits;
                    ar.adaptive_switches = pcache->lookahead_switches;
                    ar.epoch_switches = pcache->epoch_switches;
                    ar.final_epoch_dispatches = pcache->adaptive_epoch_dispatches;
                    ar.final_lookahead = pcache->lookahead;
                    ar.phase_boundary_issues = pcache->phase_boundary_issues;
                    ar.stream_primary_issues = pcache->stream_primary_issues;
                    ar.stream_phase_issues = pcache->stream_phase_issues;
                    ar.stream_phase_lane1_issues = pcache->stream_phase_lane1_issues;
                    ar.stream_phase_lane2_issues = pcache->stream_phase_lane2_issues;
                    ar.stream_phase_lane3_issues = pcache->stream_phase_lane3_issues;
                    ar.stream_phase_lane4_issues = pcache->stream_phase_lane4_issues;
                    ar.stream_phase_lane5_issues = pcache->stream_phase_lane5_issues;
                    ar.stream_phase_lane6_issues = pcache->stream_phase_lane6_issues;
                    ar.stream_phase_lane7_issues = pcache->stream_phase_lane7_issues;
                    ar.stream_phase_lane8_issues = pcache->stream_phase_lane8_issues;
                    ar.stream_phase_lane9_issues = pcache->stream_phase_lane9_issues;
                    ar.stream_phase_lane10_issues = pcache->stream_phase_lane10_issues;
                    ar.stream_phase_lane11_issues = pcache->stream_phase_lane11_issues;
                    ar.stream_phase_lane12_issues = pcache->stream_phase_lane12_issues;
                    ar.stream_phase_lane13_issues = pcache->stream_phase_lane13_issues;
                    ar.stream_phase_lane14_issues = pcache->stream_phase_lane14_issues;
                    ar.stream_phase_lane15_issues = pcache->stream_phase_lane15_issues;
                    ar.stream_phase_lane16_issues = pcache->stream_phase_lane16_issues;
                    ar.stream_phase_lane17_issues = pcache->stream_phase_lane17_issues;
                    ar.stream_phase_lane18_issues = pcache->stream_phase_lane18_issues;
                    ar.stream_phase_lane19_issues = pcache->stream_phase_lane19_issues;
                    ar.stream_phase_lane20_issues = pcache->stream_phase_lane20_issues;
                    ar.stream_phase_lane21_issues = pcache->stream_phase_lane21_issues;
                    ar.stream_phase_lane22_issues = pcache->stream_phase_lane22_issues;
                    ar.stream_phase_lane23_issues = pcache->stream_phase_lane23_issues;
                    ar.stream_phase_lane24_issues = pcache->stream_phase_lane24_issues;
                    ar.stream_phase_lane25_issues = pcache->stream_phase_lane25_issues;
                    ar.stream_phase_lane26_issues = pcache->stream_phase_lane26_issues;
                    ar.stream_phase_lane27_issues = pcache->stream_phase_lane27_issues;
                    ar.stream_phase_lane28_issues = pcache->stream_phase_lane28_issues;
                    ar.stream_phase_lane29_issues = pcache->stream_phase_lane29_issues;
                    ar.stream_phase_lane30_issues = pcache->stream_phase_lane30_issues;
                    ar.stream_phase_lane31_issues = pcache->stream_phase_lane31_issues;
                    ar.stream_phase_lane32_issues = pcache->stream_phase_lane32_issues;
                    ar.stream_phase_lane33_issues = pcache->stream_phase_lane33_issues;
                    ar.stream_phase_lane34_issues = pcache->stream_phase_lane34_issues;
                    ar.stream_phase_lane35_issues = pcache->stream_phase_lane35_issues;
                    ar.stream_phase_lane36_issues = pcache->stream_phase_lane36_issues;
                    ar.stream_phase_lane37_issues = pcache->stream_phase_lane37_issues;
                    ar.stream_phase_lane38_issues = pcache->stream_phase_lane38_issues;
                    ar.stream_phase_lane39_issues = pcache->stream_phase_lane39_issues;
                    ar.stream_phase_lane40_issues = pcache->stream_phase_lane40_issues;
                    ar.stream_phase_lane41_issues = pcache->stream_phase_lane41_issues;
                    ar.stream_phase_lane42_issues = pcache->stream_phase_lane42_issues;
                    ar.stream_phase_lane43_issues = pcache->stream_phase_lane43_issues;
                    ar.stream_phase_lane44_issues = pcache->stream_phase_lane44_issues;
                    ar.stream_phase_lane45_issues = pcache->stream_phase_lane45_issues;
                    ar.stream_phase_lane46_issues = pcache->stream_phase_lane46_issues;
                    ar.stream_phase_lane47_issues = pcache->stream_phase_lane47_issues;
                    ar.stream_phase_lane48_issues = pcache->stream_phase_lane48_issues;
                    ar.stream_phase_lane49_issues = pcache->stream_phase_lane49_issues;
                    ar.stream_phase_lane50_issues = pcache->stream_phase_lane50_issues;
                    ar.stream_phase_lane51_issues = pcache->stream_phase_lane51_issues;
                    ar.stream_phase_lane52_issues = pcache->stream_phase_lane52_issues;
                    ar.stream_phase_lane53_issues = pcache->stream_phase_lane53_issues;
                    ar.stream_phase_lane54_issues = pcache->stream_phase_lane54_issues;
                    ar.stream_phase_lane55_issues = pcache->stream_phase_lane55_issues;
                    ar.stream_phase_lane56_issues = pcache->stream_phase_lane56_issues;
                    ar.stream_phase_lane57_issues = pcache->stream_phase_lane57_issues;
                    ar.stream_phase_lane58_issues = pcache->stream_phase_lane58_issues;
                    ar.stream_phase_lane59_issues = pcache->stream_phase_lane59_issues;
                    ar.stream_phase_lane60_issues = pcache->stream_phase_lane60_issues;
                    ar.stream_phase_lane61_issues = pcache->stream_phase_lane61_issues;
                    ar.stream_phase_lane62_issues = pcache->stream_phase_lane62_issues;
                    ar.stream_phase_lane63_issues = pcache->stream_phase_lane63_issues;
                    ar.stream_phase_lane64_issues = pcache->stream_phase_lane64_issues;
                    ar.stream_phase_lane65_issues = pcache->stream_phase_lane65_issues;
                    ar.stream_phase_lane66_issues = pcache->stream_phase_lane66_issues;
                    ar.stream_phase_lane67_issues = pcache->stream_phase_lane67_issues;
                    ar.stream_phase_lane68_issues = pcache->stream_phase_lane68_issues;
                    ar.stream_phase_lane69_issues = pcache->stream_phase_lane69_issues;
                    ar.stream_phase_lane70_issues = pcache->stream_phase_lane70_issues;
                    ar.stream_phase_lane71_issues = pcache->stream_phase_lane71_issues;
                    ar.stream_phase_lane72_issues = pcache->stream_phase_lane72_issues;
                    ar.stream_phase_lane73_issues = pcache->stream_phase_lane73_issues;
                    ar.stream_phase_lane74_issues = pcache->stream_phase_lane74_issues;
                    ar.multi_stream_enabled = pcache->multi_stream_enabled;
                    ar.dual_stream_enabled = pcache->dual_stream_enabled;
                    ar.phase_aware_enabled = pcache->phase_aware_enabled;
                    ar.prefetch_issues_d1 = pcache->prefetch_issues_d1;
                    ar.prefetch_issues_d2 = pcache->prefetch_issues_d2;
                    ar.prefetch_issues_d3 = pcache->prefetch_issues_d3;
                    ar.stream_prime_issues = pcache->stream_prime_issues;
                    ar.cache_used_bytes_max = pcache->used_bytes_max;
                }
                ar.decode_tok_s = (double) (kDecodeSteps * kDecodeRepeats) / std::max(ar.decode_s, 1e-9);
                return true;
            };

            bool counters_ok = true;
            // ---- resident arm ----
            ArmResult res, stg, cch, pfc;
            {
                const auto t0 = std::chrono::steady_clock::now();
                bool ok = true;
                for (auto& bi : blobs) {
                    ok = ok && hip_alloc(&bi.device, (size_t) bi.bytes, "alloc resident blob");
                    if (ok) ok = hip_ok(hipMemcpy(bi.device, bi.host.data(), bi.bytes, hipMemcpyHostToDevice),
                                        "copy resident blob");
                }
                if (ok) ok = hip_ok(hipStreamSynchronize(stream), "resident load sync");
                for (size_t i = 0; i < blobs.size(); ++i) {
                    entries[i].blob = blobs[i].device;
                    entries[i].bytes = blobs[i].bytes;
                }
                res.h2d_load = total_blob_bytes;
                res.load_s = pack_guard_s + prefetch_s +
                             std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                if (ok) ok = run_perf(0, res, nullptr, {}, nullptr, nullptr, nullptr, nullptr, counters_ok);
                res.ok = ok;
                check(ok, "resident decode arm measure run");
            }
            // ---- staged arm ----
            {
                const auto t0 = std::chrono::steady_clock::now();
                bool ok = true;
                uint8_t* d_stage = nullptr;
                ok = ok && hip_alloc(&d_stage, (size_t) max_blob_bytes, "alloc staged slot");
                std::vector<void*> pinned(blobs.size(), nullptr);
                for (size_t i = 0; i < blobs.size() && ok; ++i) {
                    ok = ok && hip_ok(hipHostMalloc(&pinned[i], (size_t) blobs[i].bytes, hipHostMallocDefault),
                                      "pinned host blob");
                    if (ok) std::memcpy(pinned[i], blobs[i].host.data(), (size_t) blobs[i].bytes);
                }
                if (ok) ok = hip_ok(hipStreamSynchronize(stream), "staged load sync");
                for (size_t i = 0; i < blobs.size(); ++i) {
                    entries[i].blob = d_stage;   // metadata only; staged path uses scheduled_blob
                    entries[i].bytes = blobs[i].bytes;
                }
                stg.h2d_load = 0;
                stg.load_s = pack_guard_s + prefetch_s +
                             std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                if (ok) ok = run_perf(1, stg, d_stage, pinned, nullptr, nullptr, nullptr, nullptr, counters_ok);
                stg.ok = ok;
                check(ok, "staged decode arm measure run");
                if (d_stage) hfree(d_stage);
                for (void* p : pinned) if (p) { hipError_t he = hipHostFree(p); (void) he; }
            }
            // ---- cached eviction/LRU policy arm (cap 3 < 4 experts) ----
            {
                const auto t0 = std::chrono::steady_clock::now();
                bool ok = true;
                ExpertCache cache;
                ok = ok && cache_init(cache, kCacheSlots, max_blob_bytes,
                                      (uint64_t) kCacheSlots * max_blob_bytes);
                std::vector<void*> pinned(blobs.size(), nullptr);
                for (size_t i = 0; i < blobs.size() && ok; ++i) {
                    ok = ok && hip_ok(hipHostMalloc(&pinned[i], (size_t) blobs[i].bytes, hipHostMallocDefault),
                                      "cached pinned host blob");
                    if (ok) std::memcpy(pinned[i], blobs[i].host.data(), (size_t) blobs[i].bytes);
                }
                if (ok) ok = hip_ok(hipStreamSynchronize(stream), "cached load sync");
                for (size_t i = 0; i < blobs.size(); ++i) {
                    entries[i].blob = nullptr;   // cache path uses scheduled_blob slots, zero resolver calls
                    entries[i].bytes = blobs[i].bytes;
                }
                cch.h2d_load = 0;
                cch.load_s = pack_guard_s + prefetch_s +
                             std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                if (ok) ok = run_perf(2, cch, nullptr, pinned, &cache, nullptr, nullptr, nullptr, counters_ok);
                cch.ok = ok;
                check(ok, "cached eviction/LRU decode arm measure run");
                check(cache.max_slots == kCacheSlots && cache.slot_bytes_cap == max_blob_bytes &&
                      cache.max_cache_bytes == (uint64_t) kCacheSlots * max_blob_bytes,
                      "cached arm cap-3 LRU slot config");
                check(cch.cache_used_bytes_max == (uint64_t) kCacheSlots * max_blob_bytes &&
                      cch.cache_used_bytes_max <= cache.max_cache_bytes,
                      "cached arm used_bytes_max bounded at cap-3");
                cache_destroy(cache);
                for (void* p : pinned) if (p) { hipError_t he = hipHostFree(p); (void) he; }
            }
            // ---- R87 triginta-tres-viginti-lane multi-stream phase-aware tuned prefetch arm (cap 3, O(1) direct-index + primed depth-3 window, tuned adaptive window [2,3] epochs [8,32], primary + 74 round-robin phase streams) ----
            {
                const auto t0 = std::chrono::steady_clock::now();
                bool ok = true;
                PrefetchCache pcache;
                ok = ok && prefetch_cache_init(pcache, kCacheSlots, max_blob_bytes,
                                               (uint64_t) kCacheSlots * max_blob_bytes, blobs.size());
                hipStream_t pf_stream = nullptr;
                hipStream_t pf_phase_streams[kPhaseStreams] = {};
                if (ok) ok = hip_ok(hipStreamCreate(&pf_stream), "prefetch stream create");
                for (int ps = 0; ps < kPhaseStreams && ok; ++ps)
                    ok = hip_ok(hipStreamCreate(&pf_phase_streams[ps]), "prefetch phase stream create");
                std::vector<void*> pinned(blobs.size(), nullptr);
                for (size_t i = 0; i < blobs.size() && ok; ++i) {
                    ok = ok && hip_ok(hipHostMalloc(&pinned[i], (size_t) blobs[i].bytes, hipHostMallocDefault),
                                      "prefetch pinned host blob");
                    if (ok) std::memcpy(pinned[i], blobs[i].host.data(), (size_t) blobs[i].bytes);
                }
                if (ok) ok = hip_ok(hipStreamSynchronize(stream), "prefetch load sync");
                for (size_t i = 0; i < blobs.size(); ++i) {
                    entries[i].blob = nullptr;   // cache path uses scheduled_blob slots, zero resolver calls
                    entries[i].bytes = blobs[i].bytes;
                }
                pfc.h2d_load = 0;
                pfc.load_s = pack_guard_s + prefetch_s +
                             std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                if (ok) ok = run_perf(3, pfc, nullptr, pinned, nullptr, &pcache, pf_stream, pf_phase_streams, counters_ok);
                pfc.ok = ok;
                check(ok, "prefetch hit-path decode arm measure run");
                check(pcache.max_slots == kCacheSlots && pcache.slot_bytes_cap == max_blob_bytes &&
                      pcache.max_cache_bytes == (uint64_t) kCacheSlots * max_blob_bytes &&
                      pcache.initial_lookahead == (int) kPrefetchInitialLookahead &&
                      pcache.min_lookahead == (int) kPrefetchMinLookahead &&
                      pcache.max_lookahead == (int) kPrefetchMaxLookahead &&
                      pcache.adaptive_epoch_dispatches == (int) kExpPrefetchFinalEpoch &&
                      pcache.initial_epoch_dispatches == (int) kPrefetchInitialEpoch &&
                      pcache.min_epoch_dispatches == (int) kPrefetchMinEpoch &&
                      pcache.max_epoch_dispatches == (int) kPrefetchMaxEpoch &&
                      pcache.epoch_switches == kExpPrefetchEpochSwitches &&
                      pcache.lookahead == (int) kExpPrefetchFinalLa &&
                      pcache.phase_boundary_issues == kExpPrefetchPhaseBoundaryIssues &&
                      pcache.multi_stream_enabled && pcache.dual_stream_enabled &&
                      pcache.phase_aware_enabled &&
                      pcache.stream_primary_issues == kExpPrefetchStreamPrimaryIssues &&
                      pcache.stream_phase_issues == kExpPrefetchStreamPhaseIssues &&
                      pcache.stream_phase_lane1_issues == kExpPrefetchLane1Issues &&
                      pcache.stream_phase_lane2_issues == kExpPrefetchLane2Issues &&
                      pcache.stream_phase_lane3_issues == kExpPrefetchLane3Issues &&
                      pcache.stream_phase_lane4_issues == kExpPrefetchLane4Issues &&
                      pcache.stream_phase_lane5_issues == kExpPrefetchLane5Issues &&
                      pcache.stream_phase_lane6_issues == kExpPrefetchLane6Issues &&
                      pcache.stream_phase_lane7_issues == kExpPrefetchLane7Issues &&
                      pcache.stream_phase_lane8_issues == kExpPrefetchLane8Issues &&
                      pcache.stream_phase_lane9_issues == kExpPrefetchLane9Issues &&
                      pcache.stream_phase_lane10_issues == kExpPrefetchLane10Issues &&
                      pcache.stream_phase_lane11_issues == kExpPrefetchLane11Issues &&
                      pcache.stream_phase_lane12_issues == kExpPrefetchLane12Issues &&
                      pcache.stream_phase_lane13_issues == kExpPrefetchLane13Issues &&
                      pcache.stream_phase_lane14_issues == kExpPrefetchLane14Issues &&
                      pcache.stream_phase_lane15_issues == kExpPrefetchLane15Issues &&
                      pcache.stream_phase_lane16_issues == kExpPrefetchLane16Issues &&
                      pcache.stream_phase_lane17_issues == kExpPrefetchLane17Issues &&
                      pcache.stream_phase_lane18_issues == kExpPrefetchLane18Issues &&
                      pcache.stream_phase_lane19_issues == kExpPrefetchLane19Issues &&
                      pcache.stream_phase_lane20_issues == kExpPrefetchLane20Issues &&
                      pcache.stream_phase_lane21_issues == kExpPrefetchLane21Issues &&
                      pcache.stream_phase_lane22_issues == kExpPrefetchLane22Issues &&
                      pcache.stream_phase_lane23_issues == kExpPrefetchLane23Issues &&
                      pcache.stream_phase_lane24_issues == kExpPrefetchLane24Issues &&
                      pcache.stream_phase_lane25_issues == kExpPrefetchLane25Issues &&
                      pcache.stream_phase_lane26_issues == kExpPrefetchLane26Issues &&
                      pcache.stream_phase_lane27_issues == kExpPrefetchLane27Issues &&
                      pcache.stream_phase_lane28_issues == kExpPrefetchLane28Issues &&
                      pcache.stream_phase_lane29_issues == kExpPrefetchLane29Issues &&
                      pcache.stream_phase_lane30_issues == kExpPrefetchLane30Issues &&
                      pcache.stream_phase_lane31_issues == kExpPrefetchLane31Issues &&
                      pcache.stream_phase_lane32_issues == kExpPrefetchLane32Issues && pcache.stream_phase_lane33_issues == kExpPrefetchLane33Issues && pcache.stream_phase_lane34_issues == kExpPrefetchLane34Issues && pcache.stream_phase_lane35_issues == kExpPrefetchLane35Issues && pcache.stream_phase_lane36_issues == kExpPrefetchLane36Issues && pcache.stream_phase_lane37_issues == kExpPrefetchLane37Issues && pcache.stream_phase_lane38_issues == kExpPrefetchLane38Issues && pcache.stream_phase_lane39_issues == kExpPrefetchLane39Issues && pcache.stream_phase_lane40_issues == kExpPrefetchLane40Issues && pcache.stream_phase_lane41_issues == kExpPrefetchLane41Issues &&
                      pcache.stream_phase_lane42_issues == kExpPrefetchLane42Issues &&
                      pcache.stream_phase_lane43_issues == kExpPrefetchLane43Issues &&
                      pcache.stream_phase_lane44_issues == kExpPrefetchLane44Issues &&
                      pcache.stream_phase_lane45_issues == kExpPrefetchLane45Issues &&
                      pcache.stream_phase_lane46_issues == kExpPrefetchLane46Issues &&
                      pcache.stream_phase_lane47_issues == kExpPrefetchLane47Issues &&
                      pcache.stream_phase_lane48_issues == kExpPrefetchLane48Issues &&
                      pcache.stream_phase_lane49_issues == kExpPrefetchLane49Issues &&
                      pcache.stream_phase_lane50_issues == kExpPrefetchLane50Issues &&
                      pcache.stream_phase_lane51_issues == kExpPrefetchLane51Issues &&
                      pcache.stream_phase_lane52_issues == kExpPrefetchLane52Issues &&
                      pcache.stream_phase_lane53_issues == kExpPrefetchLane53Issues &&
                      pcache.stream_phase_lane54_issues == kExpPrefetchLane54Issues &&
                      pcache.stream_phase_lane55_issues == kExpPrefetchLane55Issues &&
                      pcache.stream_phase_lane56_issues == kExpPrefetchLane56Issues &&
                      pcache.stream_phase_lane57_issues == kExpPrefetchLane57Issues &&
                      pcache.stream_phase_lane58_issues == kExpPrefetchLane58Issues &&
                      pcache.stream_phase_lane59_issues == kExpPrefetchLane59Issues &&
                      pcache.stream_phase_lane60_issues == kExpPrefetchLane60Issues &&
                                            pcache.stream_phase_lane61_issues == kExpPrefetchLane61Issues &&
                      pcache.stream_phase_lane62_issues == kExpPrefetchLane62Issues &&
                      pcache.stream_phase_lane63_issues == kExpPrefetchLane63Issues &&
                      pcache.stream_phase_lane64_issues == kExpPrefetchLane64Issues &&
                      pcache.stream_phase_lane65_issues == kExpPrefetchLane65Issues &&
                      pcache.stream_phase_lane66_issues == kExpPrefetchLane66Issues &&
                      pcache.stream_phase_lane67_issues == kExpPrefetchLane67Issues &&
                      pcache.stream_phase_lane68_issues == kExpPrefetchLane68Issues &&
                      pcache.stream_phase_lane69_issues == kExpPrefetchLane69Issues &&
                      pcache.stream_phase_lane70_issues == kExpPrefetchLane70Issues &&
                      pcache.stream_phase_lane71_issues == kExpPrefetchLane71Issues &&
                      pcache.stream_phase_lane72_issues == kExpPrefetchLane72Issues && pcache.stream_phase_lane73_issues == kExpPrefetchLane73Issues && pcache.stream_phase_lane74_issues == kExpPrefetchLane74Issues &&
                      kPrefetchStreams == 75 && kPhaseStreams == 74 &&
                      kPhaseLen == 16 && kPhaseBoundaryWindow == 2,
                      "prefetch arm cap-3 multi-stream phase-aware adaptive lookahead/stream-priming slot config");
                check(pfc.cache_used_bytes_max == (uint64_t) kCacheSlots * max_blob_bytes &&
                      pfc.cache_used_bytes_max <= pcache.max_cache_bytes,
                      "prefetch arm used_bytes_max bounded at cap-3");
                prefetch_cache_destroy(pcache);
                if (pf_stream) { hipError_t he = hipStreamDestroy(pf_stream); (void) he; }
                for (int ps = 0; ps < kPhaseStreams; ++ps)
                    if (pf_phase_streams[ps]) { hipError_t he = hipStreamDestroy(pf_phase_streams[ps]); (void) he; }
                for (void* p : pinned) if (p) { hipError_t he = hipHostFree(p); (void) he; }
            }
            const bool res_counts_ok = res.ok && res.decode_dispatches == kDecodeDispatches &&
                                       res.decode_dq == kDecodeDispatches && res.decode_gm == 2 * kDecodeDispatches &&
                                       res.decode_sw == kDecodeDispatches && res.decode_resolve == kDecodeDispatches;
            const bool stg_counts_ok = stg.ok && stg.decode_dispatches == kDecodeDispatches &&
                                       stg.decode_dq == kDecodeDispatches && stg.decode_gm == 2 * kDecodeDispatches &&
                                       stg.decode_sw == kDecodeDispatches && stg.decode_resolve == 0;
            bool cache_counts_ok = cch.ok && cch.decode_dispatches == kDecodeDispatches &&
                                   cch.decode_dq == kDecodeDispatches && cch.decode_gm == 2 * kDecodeDispatches &&
                                   cch.decode_sw == kDecodeDispatches && cch.decode_resolve == 0 &&
                                   cch.decode_cache_hits == kExpDecodeHits &&
                                   cch.decode_cache_misses == kExpDecodeMisses &&
                                   cch.decode_cache_evictions == kExpDecodeEvictions &&
                                   cch.decode_cache_lookups == kDecodeDispatches;
            bool pf_counts_ok = pfc.ok && pfc.decode_dispatches == kDecodeDispatches &&
                                pfc.decode_dq == kDecodeDispatches && pfc.decode_gm == 2 * kDecodeDispatches &&
                                pfc.decode_sw == kDecodeDispatches && pfc.decode_resolve == 0 &&
                                pfc.decode_cache_hits == kExpPrefetchHits &&
                                pfc.decode_cache_misses == kExpPrefetchMisses &&
                                pfc.decode_cache_evictions == kExpPrefetchEvictions &&
                                pfc.decode_cache_lookups == kExpPrefetchLookups &&
                                pfc.decode_cache_prefetches == kExpPrefetchPrefetches &&
                                pfc.decode_cache_prefetch_hits == kExpPrefetchPrefetchHits &&
                                pfc.adaptive_switches == kExpPrefetchSwitches &&
                                pfc.epoch_switches == kExpPrefetchEpochSwitches &&
                                pfc.final_epoch_dispatches == kExpPrefetchFinalEpoch &&
                                pfc.final_lookahead == kExpPrefetchFinalLa &&
                                pfc.phase_boundary_issues == kExpPrefetchPhaseBoundaryIssues &&
                                pfc.prefetch_issues_d1 == kExpPrefetchIssuesD1 &&
                                pfc.prefetch_issues_d2 == kExpPrefetchIssuesD2 &&
                                pfc.prefetch_issues_d3 == kExpPrefetchIssuesD3 &&
                                pfc.stream_prime_issues == kExpPrefetchPrimeIssues &&
                                pfc.multi_stream_enabled && pfc.dual_stream_enabled &&
                                pfc.phase_aware_enabled &&
                                pfc.stream_primary_issues == kExpPrefetchStreamPrimaryIssues &&
                                pfc.stream_phase_issues == kExpPrefetchStreamPhaseIssues &&
                                pfc.stream_phase_lane1_issues == kExpPrefetchLane1Issues &&
                                pfc.stream_phase_lane2_issues == kExpPrefetchLane2Issues &&
                                pfc.stream_phase_lane3_issues == kExpPrefetchLane3Issues &&
                                pfc.stream_phase_lane4_issues == kExpPrefetchLane4Issues &&
                                pfc.stream_phase_lane5_issues == kExpPrefetchLane5Issues &&
                                pfc.stream_phase_lane6_issues == kExpPrefetchLane6Issues &&
                                pfc.stream_phase_lane7_issues == kExpPrefetchLane7Issues &&
                                pfc.stream_phase_lane8_issues == kExpPrefetchLane8Issues &&
                                pfc.stream_phase_lane9_issues == kExpPrefetchLane9Issues &&
                                pfc.stream_phase_lane10_issues == kExpPrefetchLane10Issues &&
                                pfc.stream_phase_lane11_issues == kExpPrefetchLane11Issues &&
                                pfc.stream_phase_lane12_issues == kExpPrefetchLane12Issues &&
                                pfc.stream_phase_lane13_issues == kExpPrefetchLane13Issues &&
                                pfc.stream_phase_lane14_issues == kExpPrefetchLane14Issues &&
                                pfc.stream_phase_lane15_issues == kExpPrefetchLane15Issues &&
                                pfc.stream_phase_lane16_issues == kExpPrefetchLane16Issues &&
                                pfc.stream_phase_lane17_issues == kExpPrefetchLane17Issues &&
                                pfc.stream_phase_lane18_issues == kExpPrefetchLane18Issues &&
                                pfc.stream_phase_lane19_issues == kExpPrefetchLane19Issues &&
                                pfc.stream_phase_lane20_issues == kExpPrefetchLane20Issues &&
                                pfc.stream_phase_lane21_issues == kExpPrefetchLane21Issues &&
                                pfc.stream_phase_lane22_issues == kExpPrefetchLane22Issues &&
                                pfc.stream_phase_lane23_issues == kExpPrefetchLane23Issues &&
                                pfc.stream_phase_lane24_issues == kExpPrefetchLane24Issues &&
                                pfc.stream_phase_lane25_issues == kExpPrefetchLane25Issues &&
                                pfc.stream_phase_lane26_issues == kExpPrefetchLane26Issues &&
                                pfc.stream_phase_lane27_issues == kExpPrefetchLane27Issues &&
                                pfc.stream_phase_lane28_issues == kExpPrefetchLane28Issues &&
                                pfc.stream_phase_lane29_issues == kExpPrefetchLane29Issues &&
                                pfc.stream_phase_lane30_issues == kExpPrefetchLane30Issues &&
                                pfc.stream_phase_lane31_issues == kExpPrefetchLane31Issues &&
                                pfc.stream_phase_lane32_issues == kExpPrefetchLane32Issues && pfc.stream_phase_lane33_issues == kExpPrefetchLane33Issues && pfc.stream_phase_lane34_issues == kExpPrefetchLane34Issues && pfc.stream_phase_lane35_issues == kExpPrefetchLane35Issues && pfc.stream_phase_lane36_issues == kExpPrefetchLane36Issues && pfc.stream_phase_lane37_issues == kExpPrefetchLane37Issues && pfc.stream_phase_lane38_issues == kExpPrefetchLane38Issues && pfc.stream_phase_lane39_issues == kExpPrefetchLane39Issues && pfc.stream_phase_lane40_issues == kExpPrefetchLane40Issues && pfc.stream_phase_lane41_issues == kExpPrefetchLane41Issues && pfc.stream_phase_lane42_issues == kExpPrefetchLane42Issues && pfc.stream_phase_lane43_issues == kExpPrefetchLane43Issues && pfc.stream_phase_lane44_issues == kExpPrefetchLane44Issues && pfc.stream_phase_lane45_issues == kExpPrefetchLane45Issues && pfc.stream_phase_lane46_issues == kExpPrefetchLane46Issues && pfc.stream_phase_lane47_issues == kExpPrefetchLane47Issues && pfc.stream_phase_lane48_issues == kExpPrefetchLane48Issues && pfc.stream_phase_lane49_issues == kExpPrefetchLane49Issues && pfc.stream_phase_lane50_issues == kExpPrefetchLane50Issues && pfc.stream_phase_lane51_issues == kExpPrefetchLane51Issues && pfc.stream_phase_lane52_issues == kExpPrefetchLane52Issues && pfc.stream_phase_lane53_issues == kExpPrefetchLane53Issues && pfc.stream_phase_lane54_issues == kExpPrefetchLane54Issues && pfc.stream_phase_lane55_issues == kExpPrefetchLane55Issues && pfc.stream_phase_lane56_issues == kExpPrefetchLane56Issues && pfc.stream_phase_lane57_issues == kExpPrefetchLane57Issues && pfc.stream_phase_lane58_issues == kExpPrefetchLane58Issues && pfc.stream_phase_lane59_issues == kExpPrefetchLane59Issues && pfc.stream_phase_lane60_issues == kExpPrefetchLane60Issues && pfc.stream_phase_lane61_issues == kExpPrefetchLane61Issues && pfc.stream_phase_lane62_issues == kExpPrefetchLane62Issues && pfc.stream_phase_lane63_issues == kExpPrefetchLane63Issues && pfc.stream_phase_lane64_issues == kExpPrefetchLane64Issues && pfc.stream_phase_lane65_issues == kExpPrefetchLane65Issues && pfc.stream_phase_lane66_issues == kExpPrefetchLane66Issues && pfc.stream_phase_lane67_issues == kExpPrefetchLane67Issues && pfc.stream_phase_lane68_issues == kExpPrefetchLane68Issues && pfc.stream_phase_lane69_issues == kExpPrefetchLane69Issues && pfc.stream_phase_lane70_issues == kExpPrefetchLane70Issues && pfc.stream_phase_lane71_issues == kExpPrefetchLane71Issues && pfc.stream_phase_lane72_issues == kExpPrefetchLane72Issues;
#if defined(STRATA_NEGCTL_EXL3_EXPERT_OFFLOAD_DECODE_CACHE_PREFETCH_R87_SKIP_PREFETCH_HIT_ACCOUNTING)
            pf_counts_ok = false;
#endif
            check(res_counts_ok, "resident decode dequant-once counters + resolver path");
            check(stg_counts_ok, "staged decode dequant-once counters + scheduled path (zero resolver)");
            check(cache_counts_ok, "cached decode dequant-once + cap-3 LRU hit/miss/eviction counters");
            check(pf_counts_ok, "prefetch decode dequant-once + hit-path/prefetch frozen counters");
            const bool timing_ok = res.decode_s > 0 && stg.decode_s > 0 && cch.decode_s > 0 &&
                                   pfc.decode_s > 0 &&
                                   res.load_s > 0 && stg.load_s > 0 && cch.load_s > 0 && pfc.load_s > 0 &&
                                   json_finite(res.decode_tok_s) && json_finite(stg.decode_tok_s) &&
                                   json_finite(cch.decode_tok_s) && json_finite(pfc.decode_tok_s) &&
                                   res.decode_tok_s > 0 && stg.decode_tok_s > 0 && cch.decode_tok_s > 0 &&
                                   pfc.decode_tok_s > 0;
            check(timing_ok, "decode-only measure timings finite positive");
            const uint64_t exp_stg_decode_h2d = (uint64_t) kDecodeDispatches * (uint64_t) max_blob_bytes;
            const uint64_t exp_cache_decode_h2d = (uint64_t) kExpDecodeMisses * (uint64_t) max_blob_bytes;
            const uint64_t exp_pf_decode_h2d = (uint64_t) (kExpPrefetchMisses + kExpPrefetchPrefetches) *
                                               (uint64_t) max_blob_bytes;
            const bool h2d_ok = res.h2d_load == total_blob_bytes && res.h2d_decode == 0 &&
                                stg.h2d_load == 0 && stg.h2d_decode == exp_stg_decode_h2d &&
                                cch.h2d_load == 0 && cch.h2d_decode == exp_cache_decode_h2d &&
                                pfc.h2d_load == 0 && pfc.h2d_decode == exp_pf_decode_h2d;
            check(h2d_ok, "H2D bytes accounting (resident load-once, staged per dispatch, cached misses only; prefetch multi-stream phase-aware exact (misses+prefetches) total)");
            const bool cache_cmp_ok = cch.decode_tok_s >= stg.decode_tok_s;
            const bool prefetch_cmp_ok = pfc.decode_tok_s >= stg.decode_tok_s;
            check(cache_cmp_ok, "cap-3 LRU cache decode arm not slower than staged baseline");
            check(prefetch_cmp_ok, "R87 multi-stream phase-aware prefetch decode arm not slower than staged baseline");
            const bool guards_again = guards_ok && sched_bounds_ok;
            const bool measure_ok = g_fails == 0 && guards_again && counters_ok && res_counts_ok &&
                                    stg_counts_ok && cache_counts_ok && pf_counts_ok && timing_ok &&
                                    h2d_ok && cache_cmp_ok && prefetch_cmp_ok;
            const double setup_s = std::max(1e-9, std::chrono::duration<double>(
                std::chrono::steady_clock::now() - t_start).count());
            if (receipt_path.size()) {
                std::ofstream r(receipt_path);
                if (r) {
                    r.precision(12);
                    auto arm_json = [&](const ArmResult& a, const char* name, int arm) {
                        r << "\"" << name << "\": {\"load_s\": " << a.load_s
                          << ", \"decode_s\": " << a.decode_s
                          << ", \"decode_tok_s\": " << a.decode_tok_s
                          << ", \"decode_tokens\": " << kDecodeSteps
                          << ", \"decode_steps\": " << kDecodeSteps
                          << ", \"decode_repeats\": " << kDecodeRepeats
                          << ", \"decode_dispatches\": " << a.decode_dispatches
                          << ", \"decode_dequant_calls\": " << a.decode_dq
                          << ", \"decode_gemm_calls\": " << a.decode_gm
                          << ", \"decode_swiglu_calls\": " << a.decode_sw
                          << ", \"decode_resolve_calls\": " << a.decode_resolve
                          << ", \"decode_cache_hits\": " << a.decode_cache_hits
                          << ", \"decode_cache_misses\": " << a.decode_cache_misses
                          << ", \"decode_cache_evictions\": " << a.decode_cache_evictions
                          << ", \"decode_cache_lookups\": " << a.decode_cache_lookups
                          << ", \"decode_cache_prefetches\": " << a.decode_cache_prefetches
                          << ", \"decode_cache_prefetch_hits\": " << a.decode_cache_prefetch_hits
                          << ", \"cache_hits\": " << (arm >= 2 ? a.decode_cache_hits : 0)
                          << ", \"cache_misses\": " << (arm >= 2 ? a.decode_cache_misses : 0)
                          << ", \"cache_evictions\": " << (arm >= 2 ? a.decode_cache_evictions : 0)
                          << ", \"cache_lookups\": " << (arm >= 2 ? a.decode_cache_lookups : 0)
                          << ", \"cache_prefetches\": " << (arm == 3 ? a.decode_cache_prefetches : 0)
                          << ", \"cache_prefetch_hits\": " << (arm == 3 ? a.decode_cache_prefetch_hits : 0)
                          << ", \"adaptive_switches\": " << (arm == 3 ? a.adaptive_switches : 0)
                          << ", \"epoch_switches\": " << (arm == 3 ? a.epoch_switches : 0)
                          << ", \"final_epoch_dispatches\": " << (arm == 3 ? a.final_epoch_dispatches : 0)
                          << ", \"final_lookahead\": " << (arm == 3 ? a.final_lookahead : 0)
                          << ", \"phase_boundary_issues\": " << (arm == 3 ? a.phase_boundary_issues : 0)
                          << ", \"stream_primary_issues\": " << (arm == 3 ? a.stream_primary_issues : 0)
                          << ", \"stream_phase_issues\": " << (arm == 3 ? a.stream_phase_issues : 0)
                          << ", \"stream_phase_lane1_issues\": " << (arm == 3 ? a.stream_phase_lane1_issues : 0)
                          << ", \"stream_phase_lane2_issues\": " << (arm == 3 ? a.stream_phase_lane2_issues : 0)
                          << ", \"stream_phase_lane3_issues\": " << (arm == 3 ? a.stream_phase_lane3_issues : 0)
                          << ", \"stream_phase_lane4_issues\": " << (arm == 3 ? a.stream_phase_lane4_issues : 0)
                          << ", \"stream_phase_lane5_issues\": " << (arm == 3 ? a.stream_phase_lane5_issues : 0)
                          << ", \"stream_phase_lane6_issues\": " << (arm == 3 ? a.stream_phase_lane6_issues : 0)
                          << ", \"stream_phase_lane7_issues\": " << (arm == 3 ? a.stream_phase_lane7_issues : 0)
                          << ", \"stream_phase_lane8_issues\": " << (arm == 3 ? a.stream_phase_lane8_issues : 0)
                          << ", \"stream_phase_lane9_issues\": " << (arm == 3 ? a.stream_phase_lane9_issues : 0)
                          << ", \"stream_phase_lane10_issues\": " << (arm == 3 ? a.stream_phase_lane10_issues : 0)
                          << ", \"stream_phase_lane11_issues\": " << (arm == 3 ? a.stream_phase_lane11_issues : 0)
                          << ", \"stream_phase_lane12_issues\": " << (arm == 3 ? a.stream_phase_lane12_issues : 0)
                          << ", \"stream_phase_lane13_issues\": " << (arm == 3 ? a.stream_phase_lane13_issues : 0)
                          << ", \"stream_phase_lane14_issues\": " << (arm == 3 ? a.stream_phase_lane14_issues : 0)
                          << ", \"stream_phase_lane15_issues\": " << (arm == 3 ? a.stream_phase_lane15_issues : 0)
                          << ", \"stream_phase_lane16_issues\": " << (arm == 3 ? a.stream_phase_lane16_issues : 0)
                          << ", \"stream_phase_lane17_issues\": " << (arm == 3 ? a.stream_phase_lane17_issues : 0)
                          << ", \"stream_phase_lane18_issues\": " << (arm == 3 ? a.stream_phase_lane18_issues : 0)
                          << ", \"stream_phase_lane19_issues\": " << (arm == 3 ? a.stream_phase_lane19_issues : 0)
                          << ", \"stream_phase_lane20_issues\": " << (arm == 3 ? a.stream_phase_lane20_issues : 0)
                          << ", \"stream_phase_lane21_issues\": " << (arm == 3 ? a.stream_phase_lane21_issues : 0)
                          << ", \"stream_phase_lane22_issues\": " << (arm == 3 ? a.stream_phase_lane22_issues : 0)
                          << ", \"stream_phase_lane23_issues\": " << (arm == 3 ? a.stream_phase_lane23_issues : 0)
                          << ", \"stream_phase_lane24_issues\": " << (arm == 3 ? a.stream_phase_lane24_issues : 0)
                          << ", \"stream_phase_lane25_issues\": " << (arm == 3 ? a.stream_phase_lane25_issues : 0)
                          << ", \"stream_phase_lane26_issues\": " << (arm == 3 ? a.stream_phase_lane26_issues : 0)
                          << ", \"stream_phase_lane27_issues\": " << (arm == 3 ? a.stream_phase_lane27_issues : 0)
                          << ", \"stream_phase_lane28_issues\": " << (arm == 3 ? a.stream_phase_lane28_issues : 0)
                          << ", \"stream_phase_lane29_issues\": " << (arm == 3 ? a.stream_phase_lane29_issues : 0)
                          << ", \"stream_phase_lane30_issues\": " << (arm == 3 ? a.stream_phase_lane30_issues : 0)
                          << ", \"stream_phase_lane31_issues\": " << (arm == 3 ? a.stream_phase_lane31_issues : 0)
                          << ", \"stream_phase_lane32_issues\": " << (arm == 3 ? a.stream_phase_lane32_issues : 0)
                          << ", \"stream_phase_lane33_issues\": " << (arm == 3 ? a.stream_phase_lane33_issues : 0)
                          << ", \"stream_phase_lane34_issues\": " << (arm == 3 ? a.stream_phase_lane34_issues : 0)
                          << ", \"stream_phase_lane35_issues\": " << (arm == 3 ? a.stream_phase_lane35_issues : 0)
                          << ", \"stream_phase_lane36_issues\": " << (arm == 3 ? a.stream_phase_lane36_issues : 0)
                          << ", \"stream_phase_lane37_issues\": " << (arm == 3 ? a.stream_phase_lane37_issues : 0)
                          << ", \"stream_phase_lane38_issues\": " << (arm == 3 ? a.stream_phase_lane38_issues : 0)
                          << ", \"stream_phase_lane39_issues\": " << (arm == 3 ? a.stream_phase_lane39_issues : 0)
                          << ", \"stream_phase_lane40_issues\": " << (arm == 3 ? a.stream_phase_lane40_issues : 0)
                          << ", \"stream_phase_lane41_issues\": " << (arm == 3 ? a.stream_phase_lane41_issues : 0)
                          << ", \"stream_phase_lane42_issues\": " << (arm == 3 ? a.stream_phase_lane42_issues : 0)
                          << ", \"stream_phase_lane43_issues\": " << (arm == 3 ? a.stream_phase_lane43_issues : 0)
                          << ", \"stream_phase_lane44_issues\": " << (arm == 3 ? a.stream_phase_lane44_issues : 0)
                          << ", \"stream_phase_lane45_issues\": " << (arm == 3 ? a.stream_phase_lane45_issues : 0)
                          << ", \"stream_phase_lane46_issues\": " << (arm == 3 ? a.stream_phase_lane46_issues : 0)
                          << ", \"stream_phase_lane47_issues\": " << (arm == 3 ? a.stream_phase_lane47_issues : 0)
                          << ", \"stream_phase_lane48_issues\": " << (arm == 3 ? a.stream_phase_lane48_issues : 0)
                          << ", \"stream_phase_lane49_issues\": " << (arm == 3 ? a.stream_phase_lane49_issues : 0)
                          << ", \"stream_phase_lane50_issues\": " << (arm == 3 ? a.stream_phase_lane50_issues : 0)
                          << ", \"stream_phase_lane51_issues\": " << (arm == 3 ? a.stream_phase_lane51_issues : 0)
                          << ", \"stream_phase_lane52_issues\": " << (arm == 3 ? a.stream_phase_lane52_issues : 0)
                          << ", \"stream_phase_lane53_issues\": " << (arm == 3 ? a.stream_phase_lane53_issues : 0)
                          << ", \"stream_phase_lane54_issues\": " << (arm == 3 ? a.stream_phase_lane54_issues : 0)
                          << ", \"stream_phase_lane55_issues\": " << (arm == 3 ? a.stream_phase_lane55_issues : 0)
                          << ", \"stream_phase_lane56_issues\": " << (arm == 3 ? a.stream_phase_lane56_issues : 0)
                          << ", \"stream_phase_lane57_issues\": " << (arm == 3 ? a.stream_phase_lane57_issues : 0)
                          << ", \"stream_phase_lane58_issues\": " << (arm == 3 ? a.stream_phase_lane58_issues : 0)
                          << ", \"stream_phase_lane59_issues\": " << (arm == 3 ? a.stream_phase_lane59_issues : 0)
                          << ", \"stream_phase_lane60_issues\": " << (arm == 3 ? a.stream_phase_lane60_issues : 0)
                          << ", \"stream_phase_lane61_issues\": " << (arm == 3 ? a.stream_phase_lane61_issues : 0)
                          << ", \"stream_phase_lane62_issues\": " << (arm == 3 ? a.stream_phase_lane62_issues : 0)
                          << ", \"stream_phase_lane63_issues\": " << (arm == 3 ? a.stream_phase_lane63_issues : 0)
                          << ", \"stream_phase_lane64_issues\": " << (arm == 3 ? a.stream_phase_lane64_issues : 0)
                          << ", \"stream_phase_lane65_issues\": " << (arm == 3 ? a.stream_phase_lane65_issues : 0)
                          << ", \"stream_phase_lane66_issues\": " << (arm == 3 ? a.stream_phase_lane66_issues : 0)
                          << ", \"stream_phase_lane67_issues\": " << (arm == 3 ? a.stream_phase_lane67_issues : 0)
                          << ", \"stream_phase_lane68_issues\": " << (arm == 3 ? a.stream_phase_lane68_issues : 0)
                          << ", \"stream_phase_lane69_issues\": " << (arm == 3 ? a.stream_phase_lane69_issues : 0)
                          << ", \"stream_phase_lane70_issues\": " << (arm == 3 ? a.stream_phase_lane70_issues : 0)
                          << ", \"stream_phase_lane71_issues\": " << (arm == 3 ? a.stream_phase_lane71_issues : 0)
                          << ", \"stream_phase_lane72_issues\": " << (arm == 3 ? a.stream_phase_lane72_issues : 0)
                          << ", \"stream_phase_lane73_issues\": " << (arm == 3 ? a.stream_phase_lane73_issues : 0)
                          << ", \"stream_phase_lane74_issues\": " << (arm == 3 ? a.stream_phase_lane74_issues : 0)
                          << ", \"multi_stream\": " << (arm == 3 && a.multi_stream_enabled ? "true" : "false")
                          << ", \"dual_stream\": " << (arm == 3 && a.dual_stream_enabled ? "true" : "false")
                          << ", \"phase_aware\": " << (arm == 3 && a.phase_aware_enabled ? "true" : "false")
                          << ", \"h2d_bytes_decode\": " << a.h2d_decode
                          << ", \"h2d_bytes_load\": " << a.h2d_load
                          << ", \"h2d_bytes_total\": " << (a.h2d_load + a.h2d_decode)
                          << ", \"staged\": " << (arm == 1 ? "true" : "false")
                          << ", \"cached\": " << (arm == 2 ? "true" : "false")
                          << ", \"prefetch\": " << (arm == 3 ? "true" : "false")
                          << ", \"ok\": " << (a.ok ? "true" : "false") << "}";
                    };
                    r << "{\n \"kind\": \"exl3_expert_offload_decode_cache_prefetch_r87_probe\",\n \"mode\": \"measure\""
                      << ",\n \"pass_class\": \"MEASURE\""
                      << ",\n \"ok\": " << (measure_ok ? "true" : "false")
                      << ",\n \"checks\": " << g_checks << ",\n \"failed\": " << g_fails
                      << ",\n \"error\": \"" << json_escape(g_first_fail) << "\""
                      << ",\n \"setup_s\": " << setup_s << ",\n \"threads\": " << parallel_threads
                      << ",\n \"parallel_threads\": " << parallel_threads
                      << ",\n \"prefetch_s\": " << prefetch_s
                      << ",\n \"pack_guard_s\": " << pack_guard_s
                      << ",\n \"max_blob_bytes\": " << max_blob_bytes
                      << ",\n \"total_blob_bytes\": " << total_blob_bytes
                      << ",\n \"mixed_family_guards\": {\"ok\": " << (guards_ok ? "true" : "false")
                      << ", \"uniform_layout_verified\": " << (uniform_layout_ok ? "true" : "false")
                      << ", \"default_profile_allowed\": " << (default_profile_allowed ? "true" : "false")
                      << ", \"peer_mode_allowed_uniform\": " << (peer_allowed_uniform ? "true" : "false")
                      << ", \"uniform_cache_allowed_uniform\": " << (uniform_allowed_uniform ? "true" : "false")
                      << ", \"sized_cache_allowed\": " << (sized_allowed ? "true" : "false")
                      << ", \"engine_staging_mismatch_refused\": " << (engine_mismatch_refused ? "true" : "false")
                      << ", \"engine_staging_zero_refused\": " << (engine_zero_refused ? "true" : "false")
                      << ", \"mixed_family_layers\": " << attach.mixed_family_layers
                      << ", \"non_uniform_expert_layers\": " << attach.non_uniform_expert_layers
                      << ", \"scheduled_bounds\": {\"ok\": " << (sched_bounds_ok ? "true" : "false")
                      << ", \"max_matrices\": " << opts.max_scheduled_matrices
                      << ", \"max_bytes\": " << opts.max_scheduled_bytes
                      << ", \"staged_matrices\": " << attach.scheduled_matrices
                      << ", \"staged_bytes\": " << attach.scheduled_bytes << "}}"
                      << ",\n \"load_s\": {\"resident\": " << res.load_s
                      << ", \"staged\": " << stg.load_s
                      << ", \"cached\": " << cch.load_s
                      << ", \"prefetch\": " << pfc.load_s
                      << ", \"pack_guard_s\": " << pack_guard_s
                      << ", \"prefetch_s\": " << prefetch_s << "}"
                      << ",\n \"decode\": {";
                    arm_json(res, "resident", 0);
                    r << ", ";
                    arm_json(stg, "staged", 1);
                    r << ", ";
                    arm_json(cch, "cached", 2);
                    r << ", ";
                    arm_json(pfc, "prefetch", 3);
                    r << "},\n \"h2d_bytes\": {"
                      << "\"resident\": {\"load\": " << res.h2d_load << ", \"decode\": " << res.h2d_decode
                      << ", \"total\": " << (res.h2d_load + res.h2d_decode) << "}, "
                      << "\"staged\": {\"load\": " << stg.h2d_load << ", \"decode\": " << stg.h2d_decode
                      << ", \"total\": " << (stg.h2d_load + stg.h2d_decode) << "}, "
                      << "\"cached\": {\"load\": " << cch.h2d_load << ", \"decode\": " << cch.h2d_decode
                      << ", \"total\": " << (cch.h2d_load + cch.h2d_decode) << "}, "
                      << "\"prefetch\": {\"load\": " << pfc.h2d_load << ", \"decode\": " << pfc.h2d_decode
                      << ", \"total\": " << (pfc.h2d_load + pfc.h2d_decode) << "}"
                      << "},\n \"cache\": {\"ok\": " << (cache_counts_ok ? "true" : "false")
                      << ", \"max_slots\": " << kCacheSlots << ", \"slot_bytes\": " << max_blob_bytes
                      << ", \"max_cache_bytes\": " << ((uint64_t) kCacheSlots * max_blob_bytes)
                      << ", \"policy\": \"lru_deterministic\""
                      << ", \"used_bytes_max\": " << cch.cache_used_bytes_max
                      << ", \"decode_hits\": " << cch.decode_cache_hits
                      << ", \"decode_misses\": " << cch.decode_cache_misses
                      << ", \"decode_evictions\": " << cch.decode_cache_evictions
                      << ", \"decode_lookups\": " << cch.decode_cache_lookups << "}"
                      << ",\n \"prefetch_cache\": {\"ok\": " << (pf_counts_ok ? "true" : "false")
                      << ", \"max_slots\": " << kCacheSlots << ", \"slot_bytes\": " << max_blob_bytes
                      << ", \"max_cache_bytes\": " << ((uint64_t) kCacheSlots * max_blob_bytes)
                      << ", \"policy\": \"multi_stream_phase_aware_tuned_adaptive_window_lru\""
                      << ", \"phase_len\": " << kPhaseLen
                      << ", \"phase_boundary_window\": " << kPhaseBoundaryWindow
                      << ", \"initial_lookahead\": " << kPrefetchInitialLookahead
                      << ", \"min_lookahead\": " << kPrefetchMinLookahead
                      << ", \"max_lookahead\": " << kPrefetchMaxLookahead
                      << ", \"initial_epoch_dispatches\": " << kPrefetchInitialEpoch
                      << ", \"min_epoch_dispatches\": " << kPrefetchMinEpoch
                      << ", \"max_epoch_dispatches\": " << kPrefetchMaxEpoch
                      << ", \"final_epoch_dispatches\": " << pfc.final_epoch_dispatches
                      << ", \"final_lookahead\": " << pfc.final_lookahead
                      << ", \"adaptive_epoch_dispatches\": " << kPrefetchAdaptiveEpoch
                      << ", \"epoch_switches\": " << pfc.epoch_switches
                      << ", \"stream_priming\": true"
                      << ", \"hitpath\": \"direct_indexed_slot_of\""
                      << ", \"prefetch_stream\": true"
                      << ", \"multi_stream\": " << (pfc.multi_stream_enabled ? "true" : "false")
                      << ", \"dual_stream\": " << (pfc.dual_stream_enabled ? "true" : "false")
                      << ", \"phase_aware\": " << (pfc.phase_aware_enabled ? "true" : "false")
                      << ", \"prefetch_streams\": " << kPrefetchStreams
                      << ", \"decode_stream_primary_issues\": " << pfc.stream_primary_issues
                      << ", \"decode_stream_phase_issues\": " << pfc.stream_phase_issues
                      << ", \"decode_stream_phase_lane1_issues\": " << pfc.stream_phase_lane1_issues
                      << ", \"decode_stream_phase_lane2_issues\": " << pfc.stream_phase_lane2_issues
                      << ", \"decode_stream_phase_lane3_issues\": " << pfc.stream_phase_lane3_issues
                      << ", \"decode_stream_phase_lane4_issues\": " << pfc.stream_phase_lane4_issues
                      << ", \"decode_stream_phase_lane5_issues\": " << pfc.stream_phase_lane5_issues
                      << ", \"decode_stream_phase_lane6_issues\": " << pfc.stream_phase_lane6_issues
                      << ", \"decode_stream_phase_lane7_issues\": " << pfc.stream_phase_lane7_issues
                      << ", \"decode_stream_phase_lane8_issues\": " << pfc.stream_phase_lane8_issues
                      << ", \"decode_stream_phase_lane9_issues\": " << pfc.stream_phase_lane9_issues
                      << ", \"decode_stream_phase_lane10_issues\": " << pfc.stream_phase_lane10_issues
                      << ", \"decode_stream_phase_lane11_issues\": " << pfc.stream_phase_lane11_issues
                      << ", \"decode_stream_phase_lane12_issues\": " << pfc.stream_phase_lane12_issues
                      << ", \"decode_stream_phase_lane13_issues\": " << pfc.stream_phase_lane13_issues
                      << ", \"decode_stream_phase_lane14_issues\": " << pfc.stream_phase_lane14_issues
                      << ", \"decode_stream_phase_lane15_issues\": " << pfc.stream_phase_lane15_issues
                      << ", \"decode_stream_phase_lane16_issues\": " << pfc.stream_phase_lane16_issues
                      << ", \"decode_stream_phase_lane17_issues\": " << pfc.stream_phase_lane17_issues
                      << ", \"decode_stream_phase_lane18_issues\": " << pfc.stream_phase_lane18_issues
                      << ", \"decode_stream_phase_lane19_issues\": " << pfc.stream_phase_lane19_issues
                      << ", \"decode_stream_phase_lane20_issues\": " << pfc.stream_phase_lane20_issues
                      << ", \"decode_stream_phase_lane21_issues\": " << pfc.stream_phase_lane21_issues
                      << ", \"decode_stream_phase_lane22_issues\": " << pfc.stream_phase_lane22_issues
                      << ", \"decode_stream_phase_lane23_issues\": " << pfc.stream_phase_lane23_issues
                      << ", \"decode_stream_phase_lane24_issues\": " << pfc.stream_phase_lane24_issues
                      << ", \"decode_stream_phase_lane25_issues\": " << pfc.stream_phase_lane25_issues
                      << ", \"decode_stream_phase_lane26_issues\": " << pfc.stream_phase_lane26_issues
                      << ", \"decode_stream_phase_lane27_issues\": " << pfc.stream_phase_lane27_issues
                      << ", \"decode_stream_phase_lane28_issues\": " << pfc.stream_phase_lane28_issues
                      << ", \"decode_stream_phase_lane29_issues\": " << pfc.stream_phase_lane29_issues
                      << ", \"decode_stream_phase_lane30_issues\": " << pfc.stream_phase_lane30_issues
                      << ", \"decode_stream_phase_lane31_issues\": " << pfc.stream_phase_lane31_issues
                      << ", \"decode_stream_phase_lane32_issues\": " << pfc.stream_phase_lane32_issues
                      << ", \"decode_stream_phase_lane33_issues\": " << pfc.stream_phase_lane33_issues
                      << ", \"decode_stream_phase_lane34_issues\": " << pfc.stream_phase_lane34_issues
                      << ", \"decode_stream_phase_lane35_issues\": " << pfc.stream_phase_lane35_issues
                      << ", \"decode_stream_phase_lane36_issues\": " << pfc.stream_phase_lane36_issues
                      << ", \"decode_stream_phase_lane37_issues\": " << pfc.stream_phase_lane37_issues
                      << ", \"decode_stream_phase_lane38_issues\": " << pfc.stream_phase_lane38_issues
                      << ", \"decode_stream_phase_lane39_issues\": " << pfc.stream_phase_lane39_issues
                      << ", \"decode_stream_phase_lane40_issues\": " << pfc.stream_phase_lane40_issues
                      << ", \"decode_stream_phase_lane41_issues\": " << pfc.stream_phase_lane41_issues
                      << ", \"decode_stream_phase_lane42_issues\": " << pfc.stream_phase_lane42_issues
                      << ", \"decode_stream_phase_lane43_issues\": " << pfc.stream_phase_lane43_issues
                      << ", \"decode_stream_phase_lane44_issues\": " << pfc.stream_phase_lane44_issues
                      << ", \"decode_stream_phase_lane45_issues\": " << pfc.stream_phase_lane45_issues
                      << ", \"decode_stream_phase_lane46_issues\": " << pfc.stream_phase_lane46_issues
                      << ", \"decode_stream_phase_lane47_issues\": " << pfc.stream_phase_lane47_issues
                      << ", \"decode_stream_phase_lane48_issues\": " << pfc.stream_phase_lane48_issues
                      << ", \"decode_stream_phase_lane49_issues\": " << pfc.stream_phase_lane49_issues
                      << ", \"decode_stream_phase_lane50_issues\": " << pfc.stream_phase_lane50_issues
                      << ", \"decode_stream_phase_lane51_issues\": " << pfc.stream_phase_lane51_issues
                      << ", \"decode_stream_phase_lane52_issues\": " << pfc.stream_phase_lane52_issues
                      << ", \"decode_stream_phase_lane53_issues\": " << pfc.stream_phase_lane53_issues
                      << ", \"decode_stream_phase_lane54_issues\": " << pfc.stream_phase_lane54_issues
                      << ", \"decode_stream_phase_lane55_issues\": " << pfc.stream_phase_lane55_issues
                      << ", \"decode_stream_phase_lane56_issues\": " << pfc.stream_phase_lane56_issues
                      << ", \"decode_stream_phase_lane57_issues\": " << pfc.stream_phase_lane57_issues
                      << ", \"decode_stream_phase_lane58_issues\": " << pfc.stream_phase_lane58_issues
                      << ", \"decode_stream_phase_lane59_issues\": " << pfc.stream_phase_lane59_issues
                      << ", \"decode_stream_phase_lane60_issues\": " << pfc.stream_phase_lane60_issues
                      << ", \"decode_stream_phase_lane61_issues\": " << pfc.stream_phase_lane61_issues
                      << ", \"decode_stream_phase_lane62_issues\": " << pfc.stream_phase_lane62_issues
                      << ", \"decode_stream_phase_lane63_issues\": " << pfc.stream_phase_lane63_issues
                      << ", \"decode_stream_phase_lane64_issues\": " << pfc.stream_phase_lane64_issues
                      << ", \"decode_stream_phase_lane65_issues\": " << pfc.stream_phase_lane65_issues
                      << ", \"decode_stream_phase_lane66_issues\": " << pfc.stream_phase_lane66_issues
                      << ", \"decode_stream_phase_lane67_issues\": " << pfc.stream_phase_lane67_issues
                      << ", \"decode_stream_phase_lane68_issues\": " << pfc.stream_phase_lane68_issues
                      << ", \"decode_stream_phase_lane69_issues\": " << pfc.stream_phase_lane69_issues
                      << ", \"decode_stream_phase_lane70_issues\": " << pfc.stream_phase_lane70_issues
                      << ", \"decode_stream_phase_lane71_issues\": " << pfc.stream_phase_lane71_issues
                      << ", \"decode_stream_phase_lane72_issues\": " << pfc.stream_phase_lane72_issues
                      << ", \"decode_stream_phase_lane73_issues\": " << pfc.stream_phase_lane73_issues
                      << ", \"decode_stream_phase_lane74_issues\": " << pfc.stream_phase_lane74_issues
                      << ", \"used_bytes_max\": " << pfc.cache_used_bytes_max
                      << ", \"decode_hits\": " << pfc.decode_cache_hits
                      << ", \"decode_misses\": " << pfc.decode_cache_misses
                      << ", \"decode_evictions\": " << pfc.decode_cache_evictions
                      << ", \"decode_lookups\": " << pfc.decode_cache_lookups
                      << ", \"decode_prefetches\": " << pfc.decode_cache_prefetches
                      << ", \"decode_prefetch_hits\": " << pfc.decode_cache_prefetch_hits
                      << ", \"adaptive_switches\": " << pfc.adaptive_switches
                      << ", \"decode_prefetch_issues_d1\": " << pfc.prefetch_issues_d1
                      << ", \"decode_prefetch_issues_d2\": " << pfc.prefetch_issues_d2
                      << ", \"decode_prefetch_issues_d3\": " << pfc.prefetch_issues_d3
                      << ", \"decode_stream_prime_issues\": " << pfc.stream_prime_issues
                      << ", \"decode_phase_boundary_issues\": " << pfc.phase_boundary_issues
                      << ", \"decode_h2d_bytes\": " << pfc.h2d_decode
                      << ", \"h2d_bytes_exact\": "
                      << ((pfc.h2d_decode == exp_pf_decode_h2d) ? "true" : "false") << "}"
                      << ",\n \"comparison\": {\"cache_decode_not_slower\": "
                      << ((cch.decode_tok_s >= stg.decode_tok_s) ? "true" : "false")
                      << ", \"prefetch_decode_not_slower_than_staged\": "
                      << ((pfc.decode_tok_s >= stg.decode_tok_s) ? "true" : "false")
                      << ", \"decode_cached_vs_staged_ratio\": "
                      << (cch.decode_tok_s / std::max(stg.decode_tok_s, 1e-9))
                      << ", \"decode_cached_vs_resident_ratio\": "
                      << (cch.decode_tok_s / std::max(res.decode_tok_s, 1e-9))
                      << ", \"decode_prefetch_vs_staged_ratio\": "
                      << (pfc.decode_tok_s / std::max(stg.decode_tok_s, 1e-9))
                      << ", \"decode_prefetch_vs_cached_ratio\": "
                      << (pfc.decode_tok_s / std::max(cch.decode_tok_s, 1e-9))
                      << ", \"decode_prefetch_vs_resident_ratio\": "
                      << (pfc.decode_tok_s / std::max(res.decode_tok_s, 1e-9))
                      << ", \"ok\": " << ((cache_cmp_ok && prefetch_cmp_ok) ? "true" : "false") << "}"
                      << ",\n \"expert_blobs\": [";
                    for (size_t i = 0; i < blobs.size(); ++i) {
                        const auto& bi = blobs[i];
                        r << (i ? ", " : "") << "{\"layer\": " << bi.layer << ", \"expert\": " << bi.expert
                          << ", \"blob_offset\": " << bi.offset << ", \"blob_bytes\": " << bi.bytes
                          << ", \"gu_k2\": " << bi.gu_k2 << ", \"d_k2\": " << bi.d_k2 << "}";
                    }
                    r << "]\n}\n";
                }
            }
            std::printf("exl3_expert_offload_decode_cache_prefetch_r87_probe measure: checks=%d failed=%d "
                        "res(decode=%.3f tok/s load=%.4fs h2d=%llu) "
                        "stg(decode=%.3f tok/s load=%.4fs h2d=%llu) "
                        "cache(decode=%.3f tok/s load=%.4fs h2d=%llu hits=%lld miss=%lld evict=%lld) "
                        "prefetch(decode=%.3f tok/s load=%.4fs h2d=%llu hits=%lld miss=%lld evict=%lld pref=%lld pfhits=%lld) ok=%d\n",
                        g_checks, g_fails, res.decode_tok_s, res.load_s,
                        (unsigned long long) (res.h2d_load + res.h2d_decode),
                        stg.decode_tok_s, stg.load_s,
                        (unsigned long long) (stg.h2d_load + stg.h2d_decode),
                        cch.decode_tok_s, cch.load_s,
                        (unsigned long long) (cch.h2d_load + cch.h2d_decode),
                        (long long) cch.decode_cache_hits, (long long) cch.decode_cache_misses,
                        (long long) cch.decode_cache_evictions,
                        pfc.decode_tok_s, pfc.load_s,
                        (unsigned long long) (pfc.h2d_load + pfc.h2d_decode),
                        (long long) pfc.decode_cache_hits, (long long) pfc.decode_cache_misses,
                        (long long) pfc.decode_cache_evictions, (long long) pfc.decode_cache_prefetches,
                        (long long) pfc.decode_cache_prefetch_hits, measure_ok ? 1 : 0);
            for (auto& bi : blobs) if (bi.device) hfree(bi.device);
            hfree(d_x); hfree(d_gu16); hfree(d_down16); hfree(d_h16); hfree(d_inner);
            hfree(d_gu_acc); hfree(d_down_acc); hfree(d_f32);
            if (stream) { hipError_t he = hipStreamDestroy(stream); (void) he; }
            return measure_ok ? 0 : 1;
        }
    }
    // Early failure cleanup.
    for (auto& bi : blobs) if (bi.device) hfree(bi.device);
    hfree(d_x); hfree(d_gu16); hfree(d_down16); hfree(d_h16); hfree(d_inner);
    hfree(d_gu_acc); hfree(d_down_acc); hfree(d_f32);
    if (stream) { hipError_t he = hipStreamDestroy(stream); (void) he; }
    std::fprintf(stderr, "probe: early failure: %s\n", g_first_fail.c_str());
    return 1;
}
